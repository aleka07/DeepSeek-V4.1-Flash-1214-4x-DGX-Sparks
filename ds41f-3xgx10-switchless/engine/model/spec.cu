// DSpark in the decode loop (spec.h, model.h, DESIGN.md decision 7, engine/dspark/README.md).
//
// A spec step is one graph: spec_in (the step's rows: the host's, or the ones the step before chose), a
// switch over the row count whose body R - 1 runs R rows through the model (main_hidden at the inputs
// of layers 37-39 on the way), the sampling (a verify step also judges each draft by the sample of the
// row before it), the draft module's accept of the step's final rows and its draft from the token after
// them, and spec_next, which picks the next step's drafts by the confidence head's survival and publishes
// the step. The device decides the next step's rows, tokens and positions, so the host queues it before
// this one ends; every rank decides the same from the same bits.
#include <cstddef>
#include "model/spec.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <ctime>

#include "model/nvtx.h"
#include "model/prefill.h"
#include "model/spec_batch.h"

namespace model {

using namespace detail;

namespace detail {

// wide64 (docs/wide64.md): DSGB10_WIDE=W (kDecodeRows < W <= kMaxRows) lets batch spec steps reach W rows through the
// wide bodies; unset or <= kDecodeRows: the steps stay within kDecodeRows (the build of before wide64).
int spec_wide_rows() {
  static const int w = [] {
    const char* e = getenv("DSGB10_WIDE");
    int v = e ? atoi(e) : 0;
    return v > kDecodeRows ? std::min(v, kMaxRows) : 0;
  }();
  return w;
}
int spec_row_cap() { return spec_wide_rows() ? spec_wide_rows() : kDecodeRows; }
// copy drafts (spec.h, server/copy.h): DSGB10_COPY=1
bool spec_copy_env() {
  static const bool on = [] {
    const char* e = getenv("DSGB10_COPY");
    return e && atoi(e) > 0;
  }();
  return on;
}
// wide64: DSGB10_DRAFT1=T (> dspark::kBatchEnts): batch steps of T or more entries draft them in one pass
int draft1_min() {
  static const int t = [] {
    const char* e = getenv("DSGB10_DRAFT1");
    const int v = e ? atoi(e) : 0;
    return v > 0 ? std::min(std::max(v, dspark::batch_ents() + 1), (int)dspark::kWideEnts) : 0;
  }();
  return t;
}

namespace {

constexpr int kSegs = dspark::kMaxGatherSegs;
struct GatherArgs {
  dspark::GatherSeg s[kSegs];
  uint32_t off[kSegs];  // the segment's bytes in a rank's block
  uint32_t total;       // a rank's block, rounded up to 16 bytes
  int n;
};

// this rank's rows of each segment into its block (4-byte words; zero-pads uneven tail [my_width, width))
__global__ void k_gather_pack(GatherArgs a, uint32_t* send) {
  for (int i = 0; i < a.n; ++i) {
    const dspark::GatherSeg& g = a.s[i];
    const int words = (int)(g.width / 4);
    const size_t my_w = g.my_width ? g.my_width : g.width;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < g.rows * words; t += gridDim.x * blockDim.x) {
      const int r = t / words, k = t % words;
      send[(a.off[i] + r * g.width) / 4 + k] =
          ((size_t)k * 4 < my_w)
              ? reinterpret_cast<const uint32_t*>(static_cast<const char*>(g.src) + r * g.src_ld)[k]
              : 0u;
    }
  }
}
// every rank's block into place: dst + r * dst_ld + q * width <- rank q's row r (clipped at dst_lim when uneven)
__global__ void k_gather_unpack(GatherArgs a, const uint32_t* recv) {
  for (int i = 0; i < a.n; ++i) {
    const dspark::GatherSeg& g = a.s[i];
    const int words = (int)(g.width / 4), per = g.rows * words;
    const size_t dst_lim = (g.rows == 1 && g.dst_ld == g.width) ? (size_t)kRanks * g.width : g.dst_ld;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < kRanks * per; t += gridDim.x * blockDim.x) {
      const int q = t / per, r = t % per / words, k = t % words;
      const size_t dst_col = (size_t)q * g.width + (size_t)k * 4;
      if (dst_col >= dst_lim) continue;
      *reinterpret_cast<uint32_t*>(static_cast<char*>(g.dst) + r * g.dst_ld + dst_col) =
          recv[(q * a.total + a.off[i] + r * g.width) / 4 + k];
    }
  }
}

__device__ __forceinline__ void st_release_sys_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

ops::StepSamp samp_of(const Sampling& s) { return ops::StepSamp{s.seed, s.temperature, s.top_p, s.top_k, s.n_top}; }

// Certified head eligibility per row: greedy (Mode 0), untruncated Gumbel-max (Mode 1), or truncated top-p on the
// Gumbel path (Mode 2), all without top logprobs.
__device__ __forceinline__ bool cert_row_ok(const ops::StepSamp& sp) {
  if (sp.n_top > 0) return false;
  if (!(sp.temperature > 0.f)) return true;  // Mode 0: greedy
  const int top_k = sp.top_k > 0 ? (sp.top_k & (ops::kSampGumbel - 1)) : 0;
  if (top_k > 0) return false;
  if (sp.top_p >= 1.f) return true;  // Mode 1: untruncated Gumbel-max
  return sp.top_k > 0 && (sp.top_k & ops::kSampGumbel) != 0;  // Mode 2: top-p on Gumbel path
}

// The step's input (as ops::step_in), a verify step's rows, tokens and positions from the spec state;
// then the body switch's value (rows - 1), the head switch's value (plain or certified), and fallback reset.
__global__ void k_spec_in(const ops::StepIn* ring, uint32_t* counter, const ops::SpecState* ss, ops::StepIn* d,
                          cudaGraphConditionalHandle h_body, cudaGraphConditionalHandle h_head,
                          cudaGraphConditionalHandle h_fb, int cert_bodies, uint32_t* cert_active,
                          uint32_t* cert_fb_flag) {
  constexpr int n = sizeof(ops::StepIn) / 4;
  static_assert(sizeof(ops::StepIn) % 4 == 0, "StepIn");
  const uint32_t slot = *counter % ops::kInSlots;
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    reinterpret_cast<uint32_t*>(d)[i] = reinterpret_cast<const volatile uint32_t*>(ring + slot)[i];
  __syncthreads();
  if (threadIdx.x == 0) {
    if (d->spec == ops::kSpecVerify) {
      const int R = ss->next_rows;
      d->rows = R;
      for (int r = 0; r < kMaxRows; ++r) {
        d->tokens[r] = r < R ? ss->next_tok[r] : 0;
        d->pos[r] = ss->next_pos0 + min(r, R - 1);
      }
    }
    *counter += 1;
    int cv = 0;
    if (cert_bodies > 0) {
      bool ok = d->rows >= 1 && d->rows <= cert_bodies;
      for (int r = 0; ok && r < d->rows; ++r)
        ok = cert_row_ok(d->samp[min(max(d->sess[r], 0), ops::kMaxSess - 1)]);
      if (ok) cv = cert_bodies;
      if (cert_active) *cert_active = ok ? 1u : 0u;
      if (cert_fb_flag) *cert_fb_flag = 0u;
      cudaGraphSetConditional(h_fb, 0u);
    }
    cudaGraphSetConditional(h_body, (unsigned)(d->rows - 1));
    cudaGraphSetConditional(h_head, (unsigned)(d->rows - 1 + cv));
  }
}

// stack4 (DSGB10_MH_DUMP, data collection only): the step's rows of main_hidden (the rejected rows' too) into the
// pinned ring's slot of this step, for the host to write out (cmd.cpp).
__global__ void k_mh_dump(const uint16_t* mh, const ops::StepIn* in, uint16_t* buf) {
  const int r = blockIdx.x;
  if (r >= in->rows) return;
  uint16_t* d = buf + ((size_t)(in->step % ops::kOutSlots) * kMaxSessRows + r) * dspark::kMainK;
  const uint16_t* s = mh + (size_t)r * dspark::kMainK;
  for (int i = threadIdx.x; i < dspark::kMainK; i += blockDim.x) d[i] = s[i];
}

// blk7 (DSGB10_DRAFT_DYN=L): which draft pass this step runs: the long block after a step that accepted at least L
// drafts (the text is being predicted well), else the model's own 5 rows.
__global__ void k_spec_dyn(ops::SpecState* ss, cudaGraphConditionalHandle h, int L, int lo_nd, int hi_nd) {
  if (threadIdx.x == 0) {
    const bool use_hi = ss->count - 1 >= L;
    ss->actual_nd = use_hi ? hi_nd : lo_nd;
    cudaGraphSetConditional(h, use_hi ? 1u : 0u);
  }
}

// After the draft pass: the drafts the next step verifies, by the gate (ops.h; at most max_drafts, its
// rows below pos_end); then the step is published.
__global__ void k_spec_next(const ops::StepIn* in, ops::SpecState* ss, const int* drafts, const float* surv,
                            ops::SampleOut* outs, const float* cf, const dspark::Cand2* gcand) {
  if (threadIdx.x != 0) return;
  ops::SampleOut& o = outs[in->step % ops::kOutSlots];
  const int P = ss->pos0 + ss->count;
  const int nd_cap = ss->actual_nd > 0 ? ss->actual_nd : ops::kDrafts;
  const int maxk = max(0, min(min(min(ops::kDrafts, in->max_drafts), nd_cap), in->pos_end - 1 - P));
  int k = 0;
  if (in->gate == ops::kGateRatio) {
    // a step emits 1 + its accepted drafts, and d_1 .. d_n are all accepted with probability survival[n - 1]
    float e = 1.f, best = 1.f / in->step_ms[0];
    for (int n = 1; n <= maxk; ++n) {
      e += surv[n - 1];
      const float r = e / in->step_ms[n];
      if (r > best) best = r, k = n;
    }
  } else if (in->gate == ops::kGateMarginal) {
    while (k < maxk && surv[k] >= in->thresh * (in->step_ms[k + 1] - in->step_ms[k])) ++k;
  } else if (in->gate == ops::kGateNet) {
    const float lam = in->thresh;
    float e = 1.f;
    float best_net = e - lam * in->step_ms[0];
    float prev_v = 1.f;
    for (int n = 1; n <= maxk; ++n) {
      float v = surv[n - 1];
      if (!(v >= 0.f)) v = 0.f;
      if (v > prev_v) v = prev_v;
      prev_v = v;
      e += v;
      const float net = e - lam * in->step_ms[n];
      if (net > best_net) best_net = net, k = n;
    }
  } else {
    while (k < maxk && surv[k] >= in->thresh) ++k;
  }
  ss->next_rows = 1 + k;
  ss->next_pos0 = P;
  ss->next_tok[0] = ss->bonus;
  for (int j = 1; j < kMaxRows; ++j) ss->next_tok[j] = j <= k ? drafts[j - 1] : 0;
  o.next_rows = 1 + k;
  o.next_pos0 = P;
  for (int j = 0; j < kMaxRows; ++j) o.next_tok[j] = ss->next_tok[j];
  for (int j = 0; j < ops::kDrafts; ++j) {
    o.drafts[j] = drafts[j], o.survival[j] = surv[j];
    if (gcand) {
      o.draft_c1[j] = gcand[j].id1, o.draft_c2[j] = gcand[j].id2;
      o.draft_v1[j] = gcand[j].v1, o.draft_v2[j] = gcand[j].v2;
    }
  }
  if (cf)
    for (int j = 0; j < 32; ++j) o.cf[j] = cf[j];
  __threadfence_system();
  st_release_sys_u32(&o.seq, in->step + 1);
}

// ---- B3: the batch spec step (docs/batching.md), drafts across sessions ----------------------------
// The batch step's input (as k_spec_in), its rows laid out on the device: the entries on (sess_on) in
// entry order, each its rows (a verify step: the rows the step before chose for it, its bonus token then
// its drafts; a given step: the host's one row per entry), with its slot in slot[] and its entry index
// in sess[]; row0[k] entry k's first row; stab the entries' slot tables (every entry of entry k's its
// slot); bent and pstab the draft passes' compact list and slot tables (spec_batch_passes); then the
// switch's value (the row count - 1), each entry's if (on or not), the passes' switch (the entries on - 1)
// and the check ifs' (--bgraph-check; as the entries').
struct IfHandles {
  cudaGraphConditionalHandle h[ops::kMaxSess];
  int n;  // entries with an if node (the batch graph's bents); the others' handles do not exist
};
__global__ void k_spec_in_batch(const ops::StepIn* ring, uint32_t* counter, const ops::SpecState* ss, ops::StepIn* d,
                                int* row0, int* stab, int* bent, int* pstab, cudaGraphConditionalHandle hsw,
                                cudaGraphConditionalHandle h_head, cudaGraphConditionalHandle h_fb, IfHandles hif,
                                cudaGraphConditionalHandle hpass, IfHandles hchk, int ndb, int xmask, int xbase,
                                int cgm, int cert_b, int cert_base, uint32_t* cert_active, uint32_t* cert_fb_flag) {
  constexpr int n = sizeof(ops::StepIn) / 4;
  const uint32_t slot = *counter % ops::kInSlots;
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    reinterpret_cast<uint32_t*>(d)[i] = reinterpret_cast<const volatile uint32_t*>(ring + slot)[i];
  __syncthreads();
  if (threadIdx.x == 0) {
    if (d->spec == ops::kSpecVerify) ops::spec_batch_layout(*d, ss, row0);  // spec_batch.h
    else ops::spec_batch_row0(*d, row0);  // a given step: the host's layout, one row per entry on
    for (int k = 0; k < ops::kMaxSess; ++k)
      for (int j = 0; j < dspark::kMaxAcc; ++j) stab[k * dspark::kMaxAcc + j] = d->sess_slot[k];
    const int S = ops::spec_batch_passes(*d, bent, pstab, ndb);
    *counter += 1;
    int body = ops::spec_body(d->rows);  // wide64: a bucket's body past kDecodeRows
    // copy drafts (DSGB10_EXACT_SOLO): a wide step of ONE entry's rows (a copy step) takes its bucket's exact body
    if (cgm) {  // the copy graph: bodies 0 .. xbase - 1 run 1 .. xbase rows, then the exact buckets of the mask
      if (d->rows <= xbase) {
        body = d->rows - 1;
      } else {  // the smallest exact bucket that holds the rows (the layout keeps a copy step to those: copy_fit)
        int bi = d->rows > kDecodeRows ? body - kDecodeRows : 0, top = 0;
        for (int i = 0; i < ops::kNumWideBuckets; ++i)
          if ((xmask >> i) & 1) top = i;
        while (bi < top && !((xmask >> bi) & 1)) ++bi;
        if (bi > top) bi = top;
        int j = 0;
        for (int i = 0; i < bi; ++i) j += (xmask >> i) & 1;
        body = xbase + j;
      }
    } else if (xmask && S == 1 && d->rows > kDecodeRows && ((xmask >> (body - kDecodeRows)) & 1)) {
      int j = 0;
      for (int i = 0; i < body - kDecodeRows; ++i) j += (xmask >> i) & 1;
      body = xbase + j;
    }
    if (cert_b > 0) {
      int head_body = body;
      bool ok = d->rows >= 1 && d->rows <= cert_b;
      for (int r = 0; ok && r < d->rows; ++r)
        ok = cert_row_ok(d->samp[min(max(d->sess[r], 0), ops::kMaxSess - 1)]);
      if (ok) head_body = cert_base + d->rows - 1;
      if (cert_active) *cert_active = ok ? 1u : 0u;
      if (cert_fb_flag) *cert_fb_flag = 0u;
      cudaGraphSetConditional(h_fb, 0u);
      cudaGraphSetConditional(h_head, (unsigned)head_body);
    }
    cudaGraphSetConditional(hsw, (unsigned)body);
    for (int k = 0; k < hif.n; ++k) cudaGraphSetConditional(hif.h[k], d->sess_on[k] ? 1u : 0u);
    cudaGraphSetConditional(hpass, (unsigned)(S - 1));
    for (int k = 0; k < hchk.n; ++k) cudaGraphSetConditional(hchk.h[k], d->sess_on[k] ? 1u : 0u);
  }
}

// Batched accept prep for spec_batch_graph (!copyt): updates bstart[k] for all active entries, compacts all
// accepted rows into ab_src/pos/slot, populates the first chunk (8 or 16 rows), and drives h_acc_sw / h_acc_wh.
__global__ void k_accept_batch_init(const ops::StepIn* in, const ops::SpecState* ss, const int* row0, int* bstart,
                                    int* ab_src, int* ab_pos, int* ab_slot, int* ab_csrc, int* ab_cpos, int* ab_cslot,
                                    int* ab_meta, cudaGraphConditionalHandle h_acc_sw,
                                    cudaGraphConditionalHandle h_acc_wh) {
  if (threadIdx.x != 0) return;
  int N = 0;
  for (int k = 0; k < ops::kMaxSess && k < in->nsess; ++k) {
    if (!in->sess_on[k]) continue;
    const int cnt = ss[k].count;
    const int p0 = ss[k].pos0;
    bstart[k] = p0 + cnt - 1;
    const int r0 = row0[k];
    const int sl = in->sess_slot[k];
    for (int j = 0; j < cnt; ++j) {
      ab_src[N] = r0 + j;
      ab_pos[N] = p0 + j;
      ab_slot[N] = sl;
      ++N;
    }
  }
  const int cap0 = N <= 8 ? 8 : 16;
  const int c0 = min(N, cap0);
  for (int i = 0; i < cap0; ++i) {
    ab_csrc[i] = i < c0 ? ab_src[i] : 0;
    ab_cpos[i] = i < c0 ? ab_pos[i] : -1;
    ab_cslot[i] = i < c0 ? ab_slot[i] : 0;
  }
  ab_meta[0] = N;
  ab_meta[1] = c0;
  ab_meta[2] = c0;
  cudaGraphSetConditional(h_acc_sw, N <= 8 ? 0u : 1u);
  cudaGraphSetConditional(h_acc_wh, c0 < N ? 1u : 0u);
}

__global__ void k_accept_batch_next(const int* ab_src, const int* ab_pos, const int* ab_slot, int* ab_csrc,
                                    int* ab_cpos, int* ab_cslot, int* ab_meta, cudaGraphConditionalHandle h_acc_wh) {
  if (threadIdx.x != 0) return;
  const int N = ab_meta[0], off = ab_meta[1];
  const int c = min(16, N - off);
  for (int i = 0; i < 16; ++i) {
    ab_csrc[i] = i < c ? ab_src[off + i] : 0;
    ab_cpos[i] = i < c ? ab_pos[off + i] : -1;
    ab_cslot[i] = i < c ? ab_slot[off + i] : 0;
  }
  ab_meta[1] = off + c;
  ab_meta[2] = c;
  cudaGraphSetConditional(h_acc_wh, off + c < N ? 1u : 0u);
}

// After the draft pass over the entries: each entry k on, the drafts its rows of the next step verify,
// by the gate (ops.h) under its own cap (scap[k]), position bound (spos_end[k]) and threshold
// (sthresh[k]): k_spec_next's choice, for its rows alone. Into its spec state (the next step's layout)
// and the step's SampleOut (next_s*[k]). A thread per entry; an entry off keeps its state (the host
// ignores it). tok0 / surv0: entry 0's drafts and survival in the draft module's batch results, entry
// k's a stride on.
__global__ void k_spec_gate_batch_all(const ops::StepIn* in, ops::SpecState* ss, const int* tok0, int tok_stride,
                                      const float* surv0, int surv_stride, ops::SampleOut* outs) {
  const int k = threadIdx.x;
  __shared__ int sn[ops::kMaxSess];
  __shared__ int smaxk[ops::kMaxSess];
  __shared__ float ssv[ops::kMaxSess][ops::kDrafts];
  __shared__ uint32_t svq[ops::kMaxSess][ops::kDrafts];
  const bool on = k < ops::kMaxSess && k < in->nsess && in->sess_on[k];
  int n = 0;
  int maxk = 0;
  if (on) {
    const float* surv = surv0 + k * surv_stride;
    const ops::SpecState& s = ss[k];
    const int P = s.pos0 + s.count;
    maxk = max(0, min(min(ops::kDrafts, in->scap[k]), in->spos_end[k] - 1 - P));
    const float thresh = in->sthresh[k];
    if (in->gate == ops::kGateRatio) {
      float e = 1.f, best = 1.f / in->step_ms[0];
      for (int j = 1; j <= maxk; ++j) {
        e += surv[j - 1];
        const float r = e / in->step_ms[j];
        if (r > best) best = r, n = j;
      }
    } else if (in->gate == ops::kGateMarginal) {
      while (n < maxk && surv[n] >= thresh * (in->step_ms[n + 1] - in->step_ms[n])) ++n;
    } else {
      while (n < maxk && surv[n] >= thresh) ++n;
    }
    uint32_t prev_q = 1000000u;
    bool bad = false;
    for (int j = 0; j < ops::kDrafts; ++j) {
      const float v = maxk > 0 ? surv[j] : 0.f;
      ssv[k][j] = v;
      if (bad || j >= maxk || !isfinite(v)) {
        bad = true;
        svq[k][j] = 0u;
      } else {
        const float vc = v < 0.f ? 0.f : (v > 1.f ? 1.f : v);
        uint32_t qv = (uint32_t)llrintf(vc * 1000000.f);
        if (qv > prev_q) qv = prev_q;  // enforce non-increasing survival prefix
        prev_q = qv;
        svq[k][j] = qv;
      }
    }
  } else if (k < ops::kMaxSess) {
    for (int j = 0; j < ops::kDrafts; ++j) svq[k][j] = 0u;
  }
  if (k < ops::kMaxSess) {
    sn[k] = on ? n : -1;
    smaxk[k] = on ? maxk : -1;
  }
  __syncthreads();
  // Unified nonlinear verification-row allocator across S=2..16 and R<=64 (Wide64).
  // Bypasses flat per-session sthresh pre-pruning and evaluates every feasible R in [act_c, min(rbudget, kMaxRows)]
  // via exact survival-ordered prefix merging, calibrated bucket costs batch_cost_us[spec_body(R)+1], and ITL cap mask.
  if (k == 0 && in->rbudget > 0) {
    int act_c = 0;
    for (int q = 0; q < ops::kMaxSess && q < in->nsess; ++q)
      if (smaxk[q] >= 0) ++act_c;
    const int gmode = in->batch_global_r16;
    const int b0 = act_c >= 1 ? (ops::spec_body(act_c) + 1) : 0;
    if (gmode > 0 && act_c >= 2 && b0 >= 1 && b0 < 25 && in->batch_cost_us[b0] > 0) {
      int cur[ops::kMaxSess], keep[ops::kMaxSess];
      for (int q = 0; q < ops::kMaxSess; ++q)
        cur[q] = keep[q] = (q < in->nsess && smaxk[q] >= 0) ? 0 : -1;
      int rows = act_c;
      const int rlim = min(in->rbudget, kMaxRows);
      uint64_t etok_q = (uint64_t)act_c * 1000000ULL;
      uint64_t best_etok_q = etok_q;
      uint32_t best_us = in->batch_cost_us[b0];
      const uint64_t lam_q = (uint64_t)in->batch_lambda_q;
      const uint32_t amask = in->batch_allowed_mask;
      int64_t best_net = (int64_t)(etok_q * 1000ULL) - (int64_t)(lam_q * (uint64_t)best_us);
      while (rows < rlim) {
        int bq = -1;
        uint32_t bsv = 0;
        for (int q = 0; q < ops::kMaxSess && q < in->nsess; ++q) {
          if (cur[q] >= 0 && cur[q] < smaxk[q]) {
            const uint32_t v = svq[q][cur[q]];
            if (bq < 0 || v > bsv) bsv = v, bq = q;  // deterministic tie-break: lower session index q wins
          }
        }
        if (bq < 0) break;
        ++cur[bq];
        ++rows;
        etok_q += (uint64_t)bsv;
        const int b = ops::spec_body(rows) + 1;
        if (b < 1 || b >= 25) continue;
        const uint32_t cur_us = in->batch_cost_us[b];
        if (cur_us == 0 || (amask != 0 && ((amask >> b) & 1u) == 0)) continue;
        bool better = false;
        if (gmode == 1) {
          better = etok_q * (uint64_t)best_us > best_etok_q * (uint64_t)cur_us;
        } else {
          const int64_t net = (int64_t)(etok_q * 1000ULL) - (int64_t)(lam_q * (uint64_t)cur_us);
          better = net > best_net;
          if (better) best_net = net;
        }
        if (better) {
          best_etok_q = etok_q;
          best_us = cur_us;
          for (int q = 0; q < ops::kMaxSess; ++q) keep[q] = cur[q];
        }
      }
      for (int q = 0; q < ops::kMaxSess; ++q) sn[q] = keep[q];
    } else {
      // night T2/T4: a row budget across the entries: while the rows exceed it, drop the draft with the least
      // survival among the entries' last kept drafts (survival falls along a session's drafts, so this keeps the
      // drafts with the most expected tokens). Ties: the higher entry. Every rank computes the same.
      int rows = 0;
      for (int q = 0; q < ops::kMaxSess && q < in->nsess; ++q)
        if (sn[q] >= 0) rows += 1 + sn[q];
      while (rows > in->rbudget) {
        int bq = -1;
        float bv = 2.f;
        for (int q = 0; q < ops::kMaxSess && q < in->nsess; ++q)
          if (sn[q] > 0 && ssv[q][sn[q] - 1] <= bv) bv = ssv[q][sn[q] - 1], bq = q;
        if (bq < 0) break;
        --sn[bq], --rows;
      }
      // wide64 (docs/wide64.md): past kDecodeRows rows the gate picks by expected tokens per ms (in->wcost's step
      // model, by the bucket's rows). It trims the lowest-survival last drafts one at a time (drafts below wsmin go
      // first, unconditionally) and keeps the best point of that order from the full step down to kDecodeRows rows,
      // so a step goes wide only when its drafts pay for the wide body. Lossless: only which drafts are verified.
      if (in->rbudget > kDecodeRows && rows > kDecodeRows) {
        auto cost = [&](int R) {
          return R <= kDecodeRows ? in->wcost[0] + in->wcost[1] * R
                                  : in->wcost[2] + in->wcost[3] * ops::spec_body_rows(R);
        };
        auto low = [&](float* v) {  // the entry whose last kept draft has the least survival (ties: the higher entry)
          int bq = -1;
          float bv = 2.f;
          for (int q = 0; q < ops::kMaxSess && q < in->nsess; ++q)
            if (sn[q] > 0 && ssv[q][sn[q] - 1] <= bv) bv = ssv[q][sn[q] - 1], bq = q;
          *v = bv;
          return bq;
        };
        float etok = 0.f;  // expected tokens: each entry's bonus, plus the survival of every kept draft
        for (int q = 0; q < ops::kMaxSess && q < in->nsess; ++q)
          if (sn[q] >= 0) {
            etok += 1.f;
            for (int j = 0; j < sn[q]; ++j) etok += ssv[q][j];
          }
        for (float v; rows > kDecodeRows;) {  // drafts below wsmin never take a row past 16
          const int q = low(&v);
          if (q < 0 || v >= in->wsmin) break;
          --sn[q], --rows, etok -= v;
        }
        int keep[ops::kMaxSess];
        for (int q = 0; q < ops::kMaxSess; ++q) keep[q] = sn[q];
        float best = etok / cost(rows);
        for (float v; rows > kDecodeRows;) {
          const int q = low(&v);
          if (q < 0) break;
          --sn[q], --rows, etok -= v;
          if (etok / cost(rows) > best) {
            best = etok / cost(rows);
            for (int k2 = 0; k2 < ops::kMaxSess; ++k2) keep[k2] = sn[k2];
          }
        }
        for (int q = 0; q < ops::kMaxSess; ++q) sn[q] = keep[q];
      }
    }
  }
  __syncthreads();
  if (!on) return;
  n = sn[k];
  const int* drafts = tok0 + k * tok_stride;
  ops::SampleOut& o = outs[in->step % ops::kOutSlots];
  ops::SpecState& s = ss[k];
  const int P = s.pos0 + s.count;
  s.next_rows = 1 + n;
  s.next_pos0 = P;
  s.next_tok[0] = s.bonus;
  for (int j = 1; j < kMaxRows; ++j) s.next_tok[j] = j <= n ? drafts[j - 1] : 0;
  o.next_srows[k] = 1 + n;
  o.next_spos0[k] = P;
  for (int j = 0; j < ops::kSessTok; ++j) o.next_stok[k][j] = s.next_tok[j];
  __threadfence_system();
}

// Select active sessions that can actually use draft proposals (maxk > 0) after accept updates SpecState.
// Populates compact bent/pstab tables and sets hpass = Sd (0 = empty no-draft body, 1..bents = draft passes).
__global__ void k_spec_draft_select(const ops::StepIn* in, const ops::SpecState* ss, int* bent, int* pstab,
                                    cudaGraphConditionalHandle hpass, int ndb, int skip_zero) {
  if (threadIdx.x != 0) return;
  const int ns = min(max(in->nsess, 1), ops::kMaxSess);
  int Sd = 0;
  for (int k = 0; k < ns; ++k) {
    if (!in->sess_on[k]) continue;
    if (skip_zero) {
      const int P = ss[k].pos0 + ss[k].count;
      const int maxk = max(0, min(min(ops::kDrafts, in->scap[k]), in->spos_end[k] - 1 - P));
      if (maxk <= 0) continue;
    }
    bent[Sd] = k;
    const int sl = in->sess_slot[k];
    for (int j = 0; j < ndb; ++j) pstab[Sd * ndb + j] = sl;
    ++Sd;
  }
  cudaGraphSetConditional(hpass, (unsigned)Sd);
}

// ---- copy drafts (spec.h) ------------------------------------------------------------------------------
// The next chunk of final rows the loop accepts into the draft module's windows: the entries on in order, each its
// final rows before its last dspark::kMaxAcc (those are its own accept's), kMaxAcc at a time, into lp (spec.h clp).
__device__ __forceinline__ bool copy_chunk(const ops::StepIn* in, const ops::SpecState* ss, const int* row0, int* lp) {
  int k = lp[4], done = lp[5];
  const int ns = min(max(in->nsess, 1), ops::kMaxSess);
  for (; k < ns; ++k, done = 0) {
    if (!in->sess_on[k]) continue;
    const int left = ss[k].count - dspark::kMaxAcc - done;
    if (left <= 0) continue;
    const int n = min(left, (int)dspark::kMaxAcc);
    lp[0] = n, lp[1] = ss[k].pos0 + done, lp[2] = row0[k] + done;
    for (int j = 0; j < dspark::kMaxAcc; ++j) lp[8 + j] = in->sess_slot[k];
    lp[4] = k, lp[5] = done + n;
    return true;
  }
  lp[4] = ns, lp[5] = 0;
  return false;
}
// After the verdicts: each entry's accept (acc: its last kMaxAcc final rows; an entry of at most kMaxAcc final rows:
// all of them, as before), and the loop's first chunk and condition.
__global__ void k_copy_acc(const ops::StepIn* in, const ops::SpecState* ss, const int* row0, int* acc, int* lp,
                           cudaGraphConditionalHandle hw) {
  if (threadIdx.x != 0) return;
  for (int k = 0; k < ops::kMaxSess; ++k) {
    const int c = ss[k].count, over = c > dspark::kMaxAcc ? c - dspark::kMaxAcc : 0;
    acc[k] = c - over, acc[ops::kMaxSess + k] = ss[k].pos0 + over, acc[2 * ops::kMaxSess + k] = row0[k] + over;
  }
  lp[4] = 0, lp[5] = 0;
  cudaGraphSetConditional(hw, copy_chunk(in, ss, row0, lp) ? 1u : 0u);
}
__global__ void k_copy_next(const ops::StepIn* in, const ops::SpecState* ss, const int* row0, int* lp,
                            cudaGraphConditionalHandle hw) {
  if (threadIdx.x != 0) return;
  cudaGraphSetConditional(hw, copy_chunk(in, ss, row0, lp) ? 1u : 0u);
}
// A wide body's rows' ratio-2 projections and scores (block r: row r) into save [2][kMaxRows][kHead].
__global__ void k_copy_save(const float* kv, const float* sc, float* save) {
  const int r = blockIdx.x;
  for (int c = threadIdx.x; c < kHead; c += blockDim.x) {
    save[(size_t)r * kHead + c] = kv[(size_t)r * kHead + c];
    save[((size_t)kMaxRows + r) * kHead + c] = sc[(size_t)r * kHead + c];
  }
}
// After the verdicts of a wide step: an entry with more than 16 rows left each ratio-2 carry holding its last 16
// rows by position (attn's carry_row), rejected ones among them; its last 16 final rows go back in, so that the
// next step's first row finds the projection of the position before it. Block (j, y): the entry's final row
// count - 1 - j, kv source y. carry: the three sources' kv and score, a unit `stride` floats.
struct CopyCarry {
  float* kv[3];
  float* sc[3];
  size_t stride;
};
__global__ void k_copy_repair(const ops::StepIn* in, const ops::SpecState* ss, const int* row0, const float* save,
                              CopyCarry carry) {
  const int j = blockIdx.x, y = blockIdx.y;
  const int ns = min(max(in->nsess, 1), ops::kMaxSess);
  if (in->rows <= kDecodeRows) return;
  for (int k = 0; k < ns; ++k) {
    if (!in->sess_on[k]) continue;
    int sr = 0;
    for (int r = row0[k]; r < in->rows && in->sess[r] == k; ++r) ++sr;
    if (sr <= 16) continue;
    const int q = ss[k].count - 1 - j;
    if (q < 0) continue;
    const int row = row0[k] + q, slot = (ss[k].pos0 + q) & 15;
    const float* s = save + (size_t)y * 2 * kMaxRows * kHead;
    float* dkv = carry.kv[y] + (size_t)in->sess_slot[k] * carry.stride + (size_t)slot * kHead;
    float* dsc = carry.sc[y] + (size_t)in->sess_slot[k] * carry.stride + (size_t)slot * kHead;
    for (int c = threadIdx.x; c < kHead; c += blockDim.x) {
      dkv[c] = s[(size_t)row * kHead + c];
      dsc[c] = s[((size_t)kMaxRows + row) * kHead + c];
    }
  }
}

// DIAGNOSTICS (Options::bgraph_check): one entry's drafts from the one-session draft() (a: ids [6], conf [5]
// and survival [5]) against the pass's (b), word by word; mism counts the words that differ.
__global__ void k_spec_draft_check(const int* a_ids, const float* a_conf, const int* b_ids, const float* b_conf,
                                   unsigned* mism) {
  const int t = threadIdx.x;
  bool bad = false;
  if (t < 6) bad = a_ids[t] != b_ids[t];
  else if (t < 11) bad = __float_as_int(a_conf[t - 6]) != __float_as_int(b_conf[t - 6]);
  else if (t < 16) bad = __float_as_int(a_conf[8 + t - 11]) != __float_as_int(b_conf[8 + t - 11]);
  if (bad) atomicAdd(mism, 1u);
}

// The batch step's publication, after every entry's draft pass.
__global__ void k_spec_publish_batch(const ops::StepIn* in, ops::SampleOut* outs) {
  if (threadIdx.x != 0) return;
  ops::SampleOut& o = outs[in->step % ops::kOutSlots];
  __threadfence_system();
  st_release_sys_u32(&o.seq, in->step + 1);
}

// EXPERIMENT (Options::tree_probe): the drafter's probe into the step's SampleOut, before k_spec_next
// publishes it.
__global__ void k_probe_out(const ops::StepIn* in, const dspark::ProbeOut* p, ops::SampleOut* outs) {
  static_assert(sizeof(dspark::ProbeOut) == sizeof(ops::SampleOut::probe), "ProbeOut");
  ops::SampleOut& o = outs[in->step % ops::kOutSlots];
  for (int i = threadIdx.x; i < ops::kProbeWords; i += blockDim.x) o.probe[i] = reinterpret_cast<const uint32_t*>(p)[i];
  __threadfence_system();
}

// The positions of a pass over [a, a + M) that enter the draft module's windows, in ranges in this order:
// - the 128 before each snapshot inside the pass (from its first row);
// - its last 256: every slot of the windows, what the main model's ring holds after the chunk. A
//   snapshot at a + M is taken after them.
// Snapshots outside (a, a + M] are not the pass's (CED: the encoder's, which hold no decoder state).
// They go to accept() in groups of up to 8 rows. A group stays within one rank's rows of the pass
// (prefill.h: rank r owns rows [r rq, r rq + rq)), so it is a run of rows in that rank's block.
struct PfGroup {
  int pos, rows, owner, row;  // row: the group's first in its owner's block
  int snap;                   // >= 0: the last group before this snapshot
};
std::vector<PfGroup> pf_groups(int a, int M, int rq, std::vector<int> snaps, int& per_rank) {
  std::sort(snaps.begin(), snaps.end());
  std::vector<std::array<int, 3>> ranges;  // [lo, hi), the snapshot after it (-1: none)
  for (int s : snaps)
    if (s > a && s < a + M) ranges.push_back({std::max(a, s - kSnapRows), s, s});
  const bool at_end = std::count(snaps.begin(), snaps.end(), a + M) > 0;
  ranges.push_back({std::max(a, a + M - kSpecPfRows), a + M, at_end ? a + M : -1});
  std::vector<PfGroup> g;
  int used[kRanks] = {};
  for (const auto& rg : ranges) {
    for (int p = rg[0]; p < rg[1];) {
      const int r = (p - a) / rq;
      const int n = std::min({dspark::kMaxAcc, rg[1] - p, a + (r + 1) * rq - p});
      g.push_back({p, n, r, used[r], -1});
      used[r] += n, p += n;
    }
    if (rg[1] > rg[0]) g.back().snap = rg[2];
  }
  per_rank = *std::max_element(used, used + kRanks);
  return g;
}

// ---- EXPERIMENT, measurement only (the draft pass study): host references of dspark::sim_fp4 and sim_fp8_l2 on
// one 32x32 block, so a run says whether the rounded weights are what the format would hold
float e4m3_host(uint8_t b) {
  const int e = (b >> 3) & 15, m = b & 7;
  const float v = e ? std::ldexp(1.0f + m / 8.0f, e - 7) : std::ldexp(m / 8.0f, -6);
  return (b >> 7) ? -v : v;
}
float round_pow2_host(float amax, float inv) {  // attn::fast_round_scale
  const float p = amax * inv;
  uint32_t b;
  std::memcpy(&b, &p, 4);
  return std::ldexp(1.0f, (int)((b >> 23) & 0xFF) - 127 + ((b & 0x7FFFFF) != 0));
}
float e2m1_host(float y) {  // attn::f_to_e2m1's thresholds, |y| <= 6
  const float a = std::fabs(y);
  float q = 0.f;
  if (a > 0.25f) q = 0.5f;
  if (a >= 0.75f) q = 1.f;
  if (a > 1.25f) q = 1.5f;
  if (a >= 1.75f) q = 2.f;
  if (a > 2.5f) q = 3.f;
  if (a >= 3.5f) q = 4.f;
  if (a > 5.0f) q = 6.f;
  return y < 0 ? -q : q;
}
float e4m3_round_host(float y) {  // round to nearest even e4m3, saturating
  const float a = std::fabs(y);
  if (a == 0.f) return 0.f;
  int e;
  std::frexp(a, &e);  // a in [2^(e-1), 2^e)
  const float step = a < 0x1p-6f ? 0x1p-9f : std::ldexp(1.0f, e - 4);
  const float r = std::min(448.f, std::nearbyint(a / step) * step);
  return y < 0 ? -r : r;
}
// block (rows 0-31, columns 0-31) of an e4m3 matrix [N][K] (L1 or natural), as host bytes
std::vector<uint8_t> e4m3_block0(const uint8_t* w, int K, bool l1) {
  std::vector<uint8_t> h(32 * 32);
  for (int n = 0; n < 32; ++n)
    CUDA_CHECK(cudaMemcpy(h.data() + n * 32, w + (l1 ? (size_t)(n / 8) * (K / 64) * 512 + (n % 8) * 64 : (size_t)n * K), 32,
                          cudaMemcpyDeviceToHost));
  return h;
}
// sim_fp4 on block 0: of 1024 values, how many hold MXFP4's (the e2m1 value under the group's scale) halved, as e4m3
// stores it (exact but in rows ~2^9 below the block's amax, whose halves fall below e4m3's range)
int check_fp4(const std::vector<uint8_t>& before, const std::vector<uint8_t>& after) {
  int ok = 0;
  for (int n = 0; n < 32; ++n) {
    float amax = 0.f;
    for (int k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(e4m3_host(before[n * 32 + k])));
    const float g = round_pow2_host(std::max(amax, 6.0f * 0x1p-126f), 1.0f / 6.0f);
    for (int k = 0; k < 32; ++k) {
      const float v = e4m3_host(before[n * 32 + k]);
      const float q = e2m1_host(std::min(6.f, std::max(-6.f, v / g))) * g;
      ok += e4m3_host(after[n * 32 + k]) == e4m3_round_host(q * 0.5f);
    }
  }
  return ok;
}
// bf16 L2 block 0 of [N][K]
std::vector<float> bf16_l2_block0(const uint8_t* w, int K) {
  std::vector<uint16_t> h(32 * 32);
  for (int n = 0; n < 32; ++n)
    CUDA_CHECK(cudaMemcpy(h.data() + n * 32, w + (size_t)(n / 8) * (2 * K / 64) * 512 + (n % 8) * 64, 64,
                          cudaMemcpyDeviceToHost));
  std::vector<float> f(32 * 32);
  for (int i = 0; i < 32 * 32; ++i) {
    const uint32_t u = (uint32_t)h[i] << 16;
    std::memcpy(&f[i], &u, 4);
  }
  return f;
}
int check_fp8(const std::vector<float>& before, const std::vector<float>& after) {
  float amax = 0.f;
  for (float v : before) amax = std::max(amax, std::fabs(v));
  const float sc = round_pow2_host(std::max(amax, 1e-4f), 1.0f / 448.0f);
  int ok = 0;
  for (int i = 0; i < 32 * 32; ++i) ok += after[i] == e4m3_round_host(before[i] / sc) * sc;
  return ok;
}

}  // namespace

// The draft module's collectives over the ring (dspark::Comm): a gather is one all-gather of a packed
// block per rank, the all-reduces engine/comm's (fp32 sums in rank order), argmax argmax_rows.
class RingComm final : public dspark::Comm {
 public:
  explicit RingComm(const comm::DevChannel& ch) : ch_(ch) {
    send_ = dalloc<uint32_t>(kBlock / 4);
    recv_ = dalloc<uint32_t>(kRanks * kBlock / 4);
    f32_ = dalloc<float>((size_t)dspark::kWideRows * dspark::kDim);  // a batch pass's rows at most (wide64: 80)
  }
  ~RingComm() override {
    cudaFree(send_);
    cudaFree(recv_);
    cudaFree(f32_);
  }
  void all_gather(const dspark::GatherSeg* segs, int n, cudaStream_t s) override {
    if (n < 1 || n > kSegs) die("spec: all_gather of %d segments", n);
    if (n == 1 && segs[0].rows == 1 && segs[0].width == segs[0].src_ld && segs[0].width == segs[0].dst_ld &&
        (segs[0].my_width == 0 || segs[0].my_width == segs[0].width) && (segs[0].width % 16 == 0)) {
      comm::allgather(ch_, segs[0].src, segs[0].dst, segs[0].width, s);
      return;
    }
    GatherArgs a{};
    uint32_t off = 0;
    int words = 0;
    for (int i = 0; i < n; ++i) {
      const dspark::GatherSeg& g = segs[i];
      if (g.width % 4 || g.src_ld % 4 || g.dst_ld % 4) die("spec: all_gather of width %zu", g.width);
      a.s[i] = g;
      a.off[i] = off;
      off += (uint32_t)(g.width * g.rows);
      words = std::max(words, (int)(g.rows * g.width / 4));
    }
    a.total = (off + 15) / 16 * 16;
    a.n = n;
    if (a.total > kBlock) die("spec: all_gather of %u bytes", a.total);
    const int blocks = std::max(1, std::min(16, (words + 255) / 256));
    k_gather_pack<<<blocks, 256, 0, s>>>(a, send_);
    comm::allgather(ch_, send_, recv_, a.total, s);
    k_gather_unpack<<<std::min(64, 4 * blocks), 256, 0, s>>>(a, recv_);
  }
  static int draft_ar_bulk_min(bool f32) {
    static int m[3] = {0, 32, 0};  // [0]=init, [1]=ffn(f32) default 32, [2]=attn(bf16) default 0 (fused hc faster)
    if (!m[0]) {
      if (const char* e = std::getenv("DSGB10_DRAFT_AR_BULK")) {
        int a = 0, b = 0;
        const int got = std::sscanf(e, "%d,%d", &a, &b);
        if (got == 1) b = a;
        if (got >= 1) {
          m[1] = a > 0 ? a : 0;
          m[2] = b > 0 ? b : 0;
        }
      }
      m[0] = 1;
    }
    return m[f32 ? 1 : 2];
  }
  bool use_draft_ar_bulk(int rows, bool f32) const {
    const int thr = draft_ar_bulk_min(f32);
    if (thr <= 0) return false;
    if (rows < thr || rows <= 16 || rows > model::kMaxRows) return false;
    const size_t bytes = (size_t)rows * dspark::kDim * (f32 ? 4u : 2u);
    if (bytes > ch_.cap) return false;
    if (bytes % 16u != 0) return false;
    return true;
  }
  void all_reduce(const void* src, bool f32, uint16_t* dst, size_t n, cudaStream_t s) override {
    if (n > (size_t)dspark::kWideRows * dspark::kDim) die("spec: all_reduce of %zu", n);
    if (n % dspark::kDim == 0) {
      const int rows = (int)(n / dspark::kDim);
      if (use_draft_ar_bulk(rows, f32)) {
        if (!f32) comm::allreduce_bulk_bf16(ch_, static_cast<const bf16*>(src), reinterpret_cast<bf16*>(dst), n, s);
        else comm::allreduce_bulk_f32_bf16(ch_, static_cast<const float*>(src), reinterpret_cast<bf16*>(dst), n, s);
        return;
      }
    }
    if (!f32) {
      comm::allreduce_bf16(ch_, static_cast<const bf16*>(src), reinterpret_cast<bf16*>(dst), n, s);
    } else {
      comm::allreduce_f32(ch_, static_cast<const float*>(src), f32_, n, s);
      ops::f32_to_bf16(f32_, reinterpret_cast<bf16*>(dst), (int)n, s);
    }
  }
  bool all_reduce_hc(const void* src, bool f32, int rows, const uint16_t* res, const float* post,
                     const float* comb, uint16_t* dst, uint16_t* sub, cudaStream_t s) override {
    if (use_draft_ar_bulk(rows, f32)) return false;
    if (rows < 1 || rows > model::kMaxRows) return false;
    const size_t bytes = (size_t)rows * dspark::kDim * (f32 ? 4 : 2);
    if (bytes > ch_.cap) return false;
    ops::allreduce_hc(ch_, src, f32, rows, reinterpret_cast<const bf16*>(res), post, comb, nullptr,
                      reinterpret_cast<bf16*>(dst), nullptr, reinterpret_cast<bf16*>(sub), s);
    return true;
  }
  // argmax_rows takes rows in pairs: the second is the candidate after src, whose result lands in dst[1]
  // (the draft's next argmax overwrites it, or it is past the five)
  void argmax(const dspark::Cand* src, dspark::Cand* dst, cudaStream_t s) override {
    static_assert(sizeof(dspark::Cand) == sizeof(comm::ArgMax), "Cand");
    comm::argmax_rows(ch_, reinterpret_cast<const comm::ArgMax*>(src), reinterpret_cast<comm::ArgMax*>(dst), 2, s);
  }
  // a batch pass's entries' candidates in one collective (an even count: argmax_rows's 16-byte posts)
  void argmax_rows(const dspark::Cand* src, dspark::Cand* dst, int rows, cudaStream_t s) override {
    if (rows < 1 || rows % 2) die("spec: argmax_rows of %d candidates", rows);
    comm::argmax_rows(ch_, reinterpret_cast<const comm::ArgMax*>(src), reinterpret_cast<comm::ArgMax*>(dst), rows, s);
  }
  void argmax2(const dspark::Cand2* src, dspark::Cand2* dst, cudaStream_t s, dspark::Cand2* raw4 = nullptr) override {
    static_assert(sizeof(dspark::Cand2) == sizeof(comm::ArgMax2), "Cand2");
    comm::argmax2_rows(ch_, reinterpret_cast<const comm::ArgMax2*>(src), reinterpret_cast<comm::ArgMax2*>(dst), 1, s,
                       reinterpret_cast<comm::ArgMax2*>(raw4));
  }
  void argmax2_rows(const dspark::Cand2* src, dspark::Cand2* dst, int rows, cudaStream_t s,
                    dspark::Cand2* raw4 = nullptr) override {
    if (rows < 1) die("spec: argmax2_rows of %d candidates", rows);
    comm::argmax2_rows(ch_, reinterpret_cast<const comm::ArgMax2*>(src), reinterpret_cast<comm::ArgMax2*>(dst), rows, s,
                       reinterpret_cast<comm::ArgMax2*>(raw4));
  }
  bool has_markov_pkt() const override { return true; }
  bool markov_reduce_rows(const dspark::MarkovPkt* src, dspark::Cand2* cand_dst, float* cf_grec_dst, int cf_nd,
                          int cf_step, int rows, cudaStream_t s) override {
    static_assert(sizeof(dspark::MarkovPkt) == sizeof(comm::MarkovPkt), "MarkovPkt");
    if (rows < 1) die("spec: markov_reduce_rows of %d candidates", rows);
    comm::markov_reduce_rows(ch_, reinterpret_cast<const comm::MarkovPkt*>(src),
                             reinterpret_cast<comm::ArgMax2*>(cand_dst), cf_grec_dst, cf_nd, cf_step, rows, kVocabPart,
                             s);
    return true;
  }
  // the draft pass's prefetch on the model's L2-prefetch stream (set_pf; without it, nothing)
  void set_pf(cudaStream_t side) {
    pf_s_ = side;
    CUDA_CHECK(cudaEventCreateWithFlags(&pf_fork_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&pf_join_, cudaEventDisableTiming));
  }
  void prefetch(int site, const void* const* p, const size_t* n, int count, cudaStream_t s) override {
    if (!pf_s_ || !dsk::l2pf_draft_on()) return;
    CUDA_CHECK(cudaEventRecord(pf_fork_, s));
    CUDA_CHECK(cudaStreamWaitEvent(pf_s_, pf_fork_, 0));
    dsk::l2pf_draft(p, n, count, site, pf_s_);
    pf_used_ = true;
  }
  void prefetch_join(cudaStream_t s) override {
    if (!pf_used_) return;
    CUDA_CHECK(cudaEventRecord(pf_join_, pf_s_));
    CUDA_CHECK(cudaStreamWaitEvent(s, pf_join_, 0));
    pf_used_ = false;
  }

 private:
  cudaStream_t pf_s_ = nullptr;
  cudaEvent_t pf_fork_ = nullptr, pf_join_ = nullptr;
  bool pf_used_ = false;
  static constexpr uint32_t kBlock = 262144;  // wide64: up to 112 rows of wq_a (448) + wkv (192) = 143 KB at TP=3
  comm::DevChannel ch_;
  uint32_t *send_, *recv_;
  float* f32_;
};

Spec::~Spec() {
  for (auto& g : graphs) cudaGraphExecDestroy(g.second);
  for (auto& g : bgraphs) cudaGraphExecDestroy(g.second);
  for (auto& g : cgraphs) cudaGraphExecDestroy(g.second);
  for (void* p : whole) cudaFree(p);
  cudaFree(rope);
  cudaFree(mh);
  cudaFree(ss);
  cudaFree(row0);
  cudaFree(stab);
  cudaFree(bent);
  cudaFree(pstab);
  cudaFree(mism);
  cudaFree(ab_src);
  cudaFree(ab_pos);
  cudaFree(ab_slot);
  cudaFree(ab_csrc);
  cudaFree(ab_cpos);
  cudaFree(ab_cslot);
  cudaFree(ab_meta);
  cudaFree(acc);
  cudaFree(clp);
  cudaFree(csave);
  cudaFree(pf_mh);
  cudaFree(pf_acc);
  cudaFreeHost(pf_acc_h);
}

}  // namespace detail

// ---- setup ------------------------------------------------------------------------------------------

void Model::Impl::bind_spec(dsw::WeightFile& wf, const dsw::WeightFile* draft) {
  if (!bound) die("model: bind_spec before bind");
  if (head_coded) die("model: bind_spec after code_head (the FP8 head is made from the raw head)");
  if (opt.first_layer != 0 || opt.n_layers != kLayers) die("model: DSpark needs the whole model");
  spec = std::make_unique<Spec>();
  Spec& sp = *spec;
  sp.comm = std::make_unique<RingComm>(ch);
  if (sc) sp.comm->set_pf(sc);  // DSGB10_L2PF "d:" budgets (default: nothing launched)
  sp.rope = dalloc<float2>((size_t)(opt.max_ctx + 8) * 32);
  attn::rope_table_build(sp.rope, opt.max_ctx + 8, false, st);
  // the drafter's mHC projections and router rows whole on every rank (dspark.h BlockW): 9 collectives fewer
  // in each draft, the same bits
  dspark::Weights dw = draft ? dspark::weights_from({draft, &wf}) : dspark::weights_from({&wf});
  double d_code_share = 0.0;
  size_t d_code_bytes = 0;
  static const bool d_sc_on = getenv("DSGB10_DSPARK_SC") && atoi(getenv("DSGB10_DSPARK_SC")) != 0;
  const int vn = vocab_n(rank);
  for (dspark::BlockW& b : dw.b) {
    for (int h = 0; h < 2; ++h) {
      float* all = dalloc<float>((size_t)kMix * kHcDim);
      // TP3 row shards concatenate in rank order. The 128-row router is already replicated.
      comm::allgather(ch, h ? b.ffn_fn : b.attn_fn, all, (size_t)hcfn_n(rank) * kHcDim * 4, st);
      (h ? b.ffn_fn_all : b.attn_fn_all) = all;
      sp.whole.push_back(all);
    }
    if (d_sc_on) {
      const size_t n13 = dsk::scale_code_words(dspark::kExperts, kInterPart, kDim / 32);
      const size_t n2 = dsk::scale_code_words(dspark::kExperts, kDim, kInterPart / 32);
      uint32_t* code = dalloc<uint32_t>(2 * n13 + n2);
      int b1, b3, b2;
      d_code_share += dsk::scale_code(b.moe.s1, dspark::kExperts, kInterPart, kDim / 32, code, &b1, st) / 3;
      d_code_share += dsk::scale_code(b.moe.s3, dspark::kExperts, kInterPart, kDim / 32, code + n13, &b3, st) / 3;
      d_code_share += dsk::scale_code(b.moe.s2, dspark::kExperts, kDim, kInterPart / 32, code + 2 * n13, &b2, st) / 3;
      b.moe.c1 = {code, (uint32_t)b1 * 0x01010101u};
      b.moe.c3 = {code + n13, (uint32_t)b3 * 0x01010101u};
      b.moe.c2 = {code + 2 * n13, (uint32_t)b2 * 0x01010101u};
      sp.whole.push_back(code);
      d_code_bytes += (2 * n13 + n2) * 4;
    }
  }
  if (d_sc_on && rank == 0)
    std::printf("dspark: the experts' scale codes, %.1f MiB: %.2f %% of their 32-scale groups coded\n",
                d_code_bytes / 1048576.0, 100.0 * d_code_share / dspark::kBlocks);
  if (opt.draft_fp8 || opt.draft_head4) {
    uint8_t* q = dalloc<uint8_t>((size_t)vn * kDim);
    uint8_t* s = dalloc<uint8_t>((size_t)vn * kDim / 1024);
    dspark::head_fp8(dw.head, q, s, st, vn);
    dw.head8 = q, dw.head8_s = s;
    static const bool force_head8 = getenv("DSGB10_DRAFT_HEAD8") && atoi(getenv("DSGB10_DRAFT_HEAD8")) != 0;
    if (opt.draft_head4 && !force_head8) {  // the MXFP4 head from it, then the FP8 copy goes
      uint8_t* q4 = dalloc<uint8_t>((size_t)vn * kDim / 2);
      uint8_t* s4 = dalloc<uint8_t>((size_t)vn * kDim / 32);
      const long moved = dspark::head_fp4(q, s, q4, s4, st, vn);
      if (rank == 0)
        std::printf("draft head as MXFP4: %ld of %d groups under a scale above sim_fp4's (its e4m3 rounding)\n",
                    moved, vn * kDim / 32);
      dw.head4 = q4, dw.head4_s = s4;
      cert_setup(dw.head, q, s, q4, s4);  // certified head bounds (FP8 + MXFP4), while head is still raw BF16
      // stack4: DSGB10_HEAD4_C1=1 keeps the FP8 copy for the batch passes (dspark.cu draft_batch_head): the MXFP4 head
      // then serves one-session drafts only, and steps of several sessions draft as without --draft-head4
      static const bool keep8 = getenv("DSGB10_HEAD4_C1") && atoi(getenv("DSGB10_HEAD4_C1")) != 0;
      if (keep8) {
        sp.whole.push_back(q), sp.whole.push_back(s);
        if (rank == 0) std::printf("draft head: MXFP4 for one-session drafts, the FP8 copy kept for batch passes\n");
      } else {
        if (cert.on) die("model: DSGB10_CERT needs the FP8 head copy kept (DSGB10_HEAD4_C1=1 with --draft-head4)");
        dw.head8 = dw.head8_s = nullptr;
        sync();
        CUDA_CHECK(cudaFree(q));
        CUDA_CHECK(cudaFree(s));
      }
      sp.whole.push_back(q4), sp.whole.push_back(s4);
    } else {
      cert_setup(dw.head, q, s);
      sp.whole.push_back(q), sp.whole.push_back(s);
    }
  }
  if (opt.draft_markov8) {
    uint8_t* q = dalloc<uint8_t>((size_t)vn * dspark::kMarkov);
    uint8_t* s = dalloc<uint8_t>((size_t)vn * dspark::kMarkov / 1024);
    dspark::markov_fp8(dw.markov_head, q, s, st, vn);
    dw.markov8 = q, dw.markov8_s = s;
    sp.whole.push_back(q), sp.whole.push_back(s);
  }
  // EXPERIMENT, measurement only (the draft pass study): DSPARK_SIM, a comma list of fp4blocks (the blocks' e4m3
  // matrices and main_proj), fp4head (the FP8 head copy) and fp8markov (the Markov head), rounds those weights of
  // the drafter in place to the cheaper format's values (dspark::sim_fp4, sim_fp8_l2). Drafts only: the tokens
  // cannot change.
  if (const char* sim = getenv("DSPARK_SIM")) {
    const std::string s = std::string(",") + sim + ",";
    auto has = [&](const char* k) { return s.find(std::string(",") + k + ",") != std::string::npos; };
    int n = 0;
    if (has("fp4blocks")) {
      std::vector<std::string> names = {"mtp.0.main_proj"};
      for (int i = 0; i < dspark::kBlocks; ++i) {
        const std::string p = "mtp." + std::to_string(i) + ".";
        for (const char* m : {"attn.wq_a", "attn.wkv", "attn.wq_b", "attn.wo_a", "attn.wo_b", "ffn.shared_experts.w1",
                              "ffn.shared_experts.w3", "ffn.shared_experts.w2"})
          names.push_back(p + m);
      }
      for (const std::string& nm : names) {
        const dsw::DeviceTensor *t = wf.find(nm + ".weight"), *ts = wf.find(nm + ".scale");
        if (!t || !ts || !t->data || !ts->data || t->dtype != dsw::DType::F8_E4M3 || t->ndim != 2 ||
            ts->layout != dsw::Layout::Natural ||
            (t->layout != dsw::Layout::L1 && t->layout != dsw::Layout::Natural) ||
            ts->bytes != (uint64_t)(t->shape[0] / 32) * (t->shape[1] / 32))
          die("DSPARK_SIM: %s is not an e4m3 matrix with ue8m0 32x32 scales", nm.c_str());
        const bool l1 = t->layout == dsw::Layout::L1;
        uint8_t* wp = static_cast<uint8_t*>(t->data);
        sync();
        const std::vector<uint8_t> before = e4m3_block0(wp, (int)t->shape[1], l1);
        dspark::sim_fp4(wp, static_cast<uint8_t*>(ts->data), (int)t->shape[0], (int)t->shape[1], l1, st);
        sync();
        const int ok = check_fp4(before, e4m3_block0(wp, (int)t->shape[1], l1));
        if (rank == 0 && n == 0) std::printf("DSPARK_SIM: %s block 0: %d of 1024 values MXFP4's\n", nm.c_str(), ok);
        if (ok < 1024) die("DSPARK_SIM: %s block 0: only %d of 1024 values MXFP4's", nm.c_str(), ok);
        ++n;
      }
    }
    if (has("fp4head")) {
      if (!dw.head8) die("DSPARK_SIM=fp4head needs --draft-fp8 (and not --draft-head4)");
      uint8_t* hp = const_cast<uint8_t*>(dw.head8);
      sync();
      const std::vector<uint8_t> before = e4m3_block0(hp, kDim, true);
      dspark::sim_fp4(hp, const_cast<uint8_t*>(dw.head8_s), vn, kDim, true, st);
      sync();
      const int ok = check_fp4(before, e4m3_block0(hp, kDim, true));
      if (rank == 0) std::printf("DSPARK_SIM: the FP8 head copy, block 0: %d of 1024 values MXFP4's\n", ok);
      if (ok < 1024) die("DSPARK_SIM: the head copy's block 0: only %d of 1024 values MXFP4's", ok);
      ++n;
    }
    if (has("fp8markov")) {
      if (dw.markov8) die("DSPARK_SIM=fp8markov with --draft-markov8: the pass reads the FP8 copy");
      uint8_t* mp = const_cast<uint8_t*>(dw.markov_head);
      sync();
      const std::vector<float> before = bf16_l2_block0(mp, dspark::kMarkov);
      dspark::sim_fp8_l2(mp, vn, dspark::kMarkov, st);
      sync();
      const int ok = check_fp8(before, bf16_l2_block0(mp, dspark::kMarkov));
      if (rank == 0) std::printf("DSPARK_SIM: the Markov head, block 0: %d of 1024 values e4m3's\n", ok);
      if (ok < 1024) die("DSPARK_SIM: the Markov head's block 0: only %d of 1024 values e4m3's", ok);
      ++n;
    }
    if (rank == 0) std::printf("DSPARK_SIM=%s: %d tensors rounded in place\n", sim, n);
  }
  sync();
  sp.draft = std::make_unique<dspark::Draft>(dw, rank, sp.comm.get(), sp.rope, nunits);
  sp.draft->use_slot(cur_unit);
  if (opt.tree_probe) sp.draft->enable_probe();
  // stack4: DSGB10_CF_MLP=FILE (dspark::kCfWords fp32 words; the same file on every rank, or the start dies) turns the
  // learned confidence gate of one-session drafts on; DSGB10_CF_DBG=1|2: measurement only (dspark.h enable_cf)
  if (const char* cf = getenv("DSGB10_CF_MLP"); cf && *cf) {
    std::string path = cf;
    if (path.rfind("~/", 0) == 0 && getenv("HOME")) path = std::string(getenv("HOME")) + path.substr(1);
    std::vector<float> w(dspark::kCfWords + 1);
    FILE* f = std::fopen(path.c_str(), "rb");
    const size_t n = f ? std::fread(w.data(), 4, w.size(), f) : 0;
    if (f) std::fclose(f);
    if (n != (size_t)dspark::kCfWords) die("spec: DSGB10_CF_MLP=%s: %zu words, not %d", path.c_str(), n, dspark::kCfWords);
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n * 4; ++i) h = (h ^ reinterpret_cast<const uint8_t*>(w.data())[i]) * 16777619u;
    const int dbg = getenv("DSGB10_CF_DBG") ? atoi(getenv("DSGB10_CF_DBG")) : 0;
    sp.draft->enable_cf(w.data(), dbg);
    std::fprintf(stderr, "spec: rank %d: confidence MLP %s (hash %08x, dbg %d) for one-session drafts\n", rank, path.c_str(), h, dbg);
  }
  // couple: DSGB10_GCOUPLE=Td[,Td2,..] (the drafter temperature factor per depth, the last one repeats; unset or 0: off):
  // sessions on the Gumbel path (DSGB10_GSAMPLE; ops::kSampGumbel) get Gumbel-coupled drafts (dspark.h)
  if (const char* e = getenv("DSGB10_GCOUPLE"); e && *e && atof(e) > 0.) {
    static_assert(sizeof(dspark::NoiseSamp) == sizeof(ops::StepSamp) && offsetof(dspark::NoiseSamp, seed) == offsetof(ops::StepSamp, seed) &&
                  offsetof(dspark::NoiseSamp, temperature) == offsetof(ops::StepSamp, temperature) &&
                  offsetof(dspark::NoiseSamp, top_k) == offsetof(ops::StepSamp, top_k) && dspark::kNoiseGumbel == ops::kSampGumbel,
                  "dspark::NoiseSamp is ops::StepSamp");
    float td[dspark::kDraft];
    int n = 0;
    for (const char* p = e; n < dspark::kDraft && *p;) {
      char* end = nullptr;
      const float v = std::strtof(p, &end);
      if (end == p || !(v > 0.f) || v > 4.f) die("spec: DSGB10_GCOUPLE=%s: Td[,Td2,..], each in (0, 4]", e);
      td[n++] = v;
      p = *end == ',' ? end + 1 : end;
      if (*end && *end != ',') die("spec: DSGB10_GCOUPLE=%s", e);
    }
    for (int j = n; j < dspark::kDraft; ++j) td[j] = td[n - 1];
    if (!in_d) die("spec: DSGB10_GCOUPLE before the step input exists");
    sp.draft->set_couple(reinterpret_cast<const dspark::NoiseSamp*>(in_d->samp), td);
    if (rank == 0)
      std::fprintf(stderr, "spec: coupled drafts for sessions on the Gumbel path (DSGB10_GCOUPLE): Td %.3g %.3g %.3g %.3g %.3g %.3g %.3g\n",
                   td[0], td[1], td[2], td[3], td[4], td[5], td[6]);
  }
  if (in_d) sp.draft->set_samp(reinterpret_cast<const dspark::NoiseSamp*>(in_d->samp));
  // Conditional exact-Gumbel top-2 draft switcher (DSGB10_TOP2=a95,b95,d95,a10,b10,d10; default off)
  if (const char* e = getenv("DSGB10_TOP2"); e && *e && strcmp(e, "0") != 0 && strcmp(e, "off") != 0) {
    dspark::Top2Cfg cfg{};
    cfg.on = 1;
    if (strcmp(e, "1") != 0) {
      const int got = std::sscanf(e, "%f,%f,%f,%f,%f,%f", &cfg.a_p95, &cfg.b_p95, &cfg.dmax_p95, &cfg.a_p10, &cfg.b_p10,
                                  &cfg.dmax_p10);
      if (got != 6) die("spec: DSGB10_TOP2=%s (0, 1, or a95,b95,d95,a10,b10,d10)", e);
    }
    if (!in_d) die("spec: DSGB10_TOP2 before step input exists");
    sp.draft->set_top2(reinterpret_cast<const dspark::NoiseSamp*>(in_d->samp), cfg);
    if (rank == 0)
      std::fprintf(stderr, "spec: exact-Gumbel top-2 draft switcher (DSGB10_TOP2): p95(%.2f,%.2f,%.2f) p10(%.2f,%.2f,%.2f)\n",
                   cfg.a_p95, cfg.b_p95, cfg.dmax_p95, cfg.a_p10, cfg.b_p10, cfg.dmax_p10);
  }
  static_assert(kDecodeRows <= dspark::kMaxHidden, "a batch spec step's rows fit the draft module's main_hidden tap");
  sp.mh = dalloc<uint16_t>((size_t)kMaxRows * dspark::kMainK);
  if (const char* e = getenv("DSGB10_MH_DUMP"); e && *e && rank == (getenv("DSGB10_MH_RANK") ? atoi(getenv("DSGB10_MH_RANK")) : (kRanks - 1)))
    sp.mhd = halloc<uint16_t>((size_t)ops::kOutSlots * kMaxSessRows * dspark::kMainK);
  sp.ss = dalloc<ops::SpecState>(ops::kMaxSess);  // [0] the one-session step's; B3's entries' [k]
  sp.bents = std::min({ops::kMaxSess, nslots, spec_wide_rows() ? ops::kMaxSess : kMaxSpecEnts});  // wide64: 16
  sp.row0 = dalloc<int>(ops::kMaxSess);
  sp.stab = dalloc<int>((size_t)ops::kMaxSess * dspark::kMaxAcc);
  // B3 phase 2a: the draft passes over the entries (spec_batch_passes' list and tables, the draft module's
  // batch buffers), with session slots only
  static_assert(ops::kMaxSess <= dspark::kMaxEnts, "every batch entry keeps an anchor and results in the draft module");
  static_assert(ops::kDrafts == dspark::kDraft, "a pass's rows per entry are the drafter's");
  sp.bent = dalloc<int>(ops::kMaxSess);
  sp.pstab = dalloc<int>((size_t)ops::kMaxSess * ops::kDrafts);
  sp.mism = dalloc<unsigned>(1);
  sp.ab_src = dalloc<int>(kMaxRows);
  sp.ab_pos = dalloc<int>(kMaxRows);
  sp.ab_slot = dalloc<int>(kMaxRows);
  sp.ab_csrc = dalloc<int>(16);
  sp.ab_cpos = dalloc<int>(16);
  sp.ab_cslot = dalloc<int>(16);
  sp.ab_meta = dalloc<int>(4);
  if (sp.bents >= 2) sp.draft->enable_batch();
  sp.copy = spec_copy_env() && sp.bents >= 2;  // copy drafts (spec.h)
  if (sp.copy) {
    sp.acc = dalloc<int>(3 * (size_t)ops::kMaxSess);
    sp.clp = dalloc<int>(16);
    sp.csave = dalloc<float>((size_t)3 * 2 * kMaxRows * kHead);
    CUDA_CHECK(cudaMemsetAsync(sp.clp, 0, 16 * sizeof(int), st));
    CUDA_CHECK(cudaMemsetAsync(sp.csave, 0, (size_t)3 * 2 * kMaxRows * kHead * sizeof(float), st));
    if (rank == 0)
      std::printf("spec: copy drafts on (DSGB10_COPY): batch spec steps take copy windows, up to %d rows a step\n",
                  spec_row_cap());
  }
  // the prefill's seed rows, sized for a 4096-row chunk with snapshots every 1024 (768 rows in 96
  // groups, 384 on the last rank), so that a prefill rarely has to grow them (which synchronises)
  sp.pf_rows = kSpecPfRows + 2 * kSnapRows, sp.pf_groups = 128;
  sp.pf_mh = dalloc<uint16_t>((size_t)kRanks * sp.pf_rows * dspark::kMainK);
  sp.pf_acc = dalloc<int>(2 * (size_t)sp.pf_groups);
  sp.pf_acc_h = halloc<int>(2 * (size_t)sp.pf_groups);
  sync();
}

void Model::Impl::spec_head_coded() {
  if (!spec->graphs.empty()) die("model: code_head after a spec step was captured");
  if (!opt.draft_fp8 && !opt.draft_head4) spec->draft->set_head_coded(head);  // dspark's Weights::head is this slot too
}

void Model::Impl::spec_copy_save(int k, int R, cudaStream_t s) {
  if (!spec || !spec->copy || k < 0 || k > 2) return;
  if (exact_solo() && !g_ctail) return;  // copy drafts: the copy graph's bodies only
  k_copy_save<<<R, 128, 0, s>>>(ckvf, cscf, spec->csave + (size_t)k * 2 * kMaxRows * kHead);
  CUDA_CHECK(cudaGetLastError());
}

void Model::Impl::spec_hidden(int L, int R) {
  dspark::main_hidden(U(x), R, L - kSpecLayer0, spec->mh, true, st);
}

// ---- prefill: the draft module's windows -------------------------------------------------------------

void Model::Impl::spec_prefill_hidden(int L, int a, int M, const std::vector<int>& snaps) {
  if (L < kSpecLayer0) return;
  NVTX_RANGE("spec_hidden L%02d", L);
  Spec& sp = *spec;
  const Prefill& p = *pf;
  int C;
  const auto gs = pf_groups(a, M, p.rq, snaps, C);
  if (C > sp.pf_rows || (int)gs.size() > sp.pf_groups) {  // more rows than room for
    sync();
    cudaFree(sp.pf_mh);
    cudaFree(sp.pf_acc);
    cudaFreeHost(sp.pf_acc_h);
    sp.pf_rows = std::max(sp.pf_rows, C), sp.pf_groups = std::max(sp.pf_groups, (int)gs.size());
    sp.pf_mh = dalloc<uint16_t>((size_t)kRanks * sp.pf_rows * dspark::kMainK);
    sp.pf_acc = dalloc<int>(2 * (size_t)sp.pf_groups);
    sp.pf_acc_h = halloc<int>(2 * (size_t)sp.pf_groups);
  }
  // this rank's rows (p.x row 0 is the chunk's row p.r0) into its block
  for (const PfGroup& g : gs)
    if (g.owner == rank)
      dspark::main_hidden(U(p.x) + (size_t)(g.pos - a - p.r0) * kHcDim, g.rows, L - kSpecLayer0,
                          sp.pf_mh + ((size_t)rank * C + g.row) * dspark::kMainK, false, st);
}

void Model::Impl::spec_prefill_accept(int a, int M, int handle, const std::vector<int>& snaps, bool ced,
                                      bool sampled) {
  NVTX_RANGE("spec_accept");
  if (ced) {  // the replay's rows (ced_replay: spec_prefill_hidden(L, P - 128, 128, {})), then a snapshot at P
    if (!sampled) return;
    const int P = a + M;
    std::vector<int> at_end;
    if (std::count(snaps.begin(), snaps.end(), P)) at_end.push_back(P);
    return spec_prefill_accept(P - kReplay, kReplay, handle, at_end, false, true);
  }
  Spec& sp = *spec;
  int C;
  const auto gs = pf_groups(a, M, pf->rq, snaps, C);
  const comm::AgSeg seg{sp.pf_mh + (size_t)rank * C * dspark::kMainK, sp.pf_mh, (size_t)C * dspark::kMainK * 2};
  comm::allgather_multi(ch, &seg, 1, st);
  for (size_t i = 0; i < gs.size(); ++i) sp.pf_acc_h[2 * i] = gs[i].rows, sp.pf_acc_h[2 * i + 1] = gs[i].pos;
  // pinned staging: the next chunk's prefill() drains before it is written again
  CUDA_CHECK(cudaMemcpyAsync(sp.pf_acc, sp.pf_acc_h, gs.size() * 8, cudaMemcpyHostToDevice, st));
  for (size_t i = 0; i < gs.size(); ++i) {
    const PfGroup& g = gs[i];
    sp.draft->accept(sp.pf_mh + ((size_t)g.owner * C + g.row) * dspark::kMainK, sp.pf_acc + 2 * i,
                     sp.pf_acc + 2 * i + 1, st);
    if (g.snap >= 0) state_snap_spec(handle, g.snap);  // a snapshot's windows
  }
}

// ---- the spec step -------------------------------------------------------------------------------------

cudaGraphExec_t Model::Impl::spec_graph(int ctx) {
  Spec& sp = *spec;
  const auto it = sp.graphs.find(ctx);
  if (it != sp.graphs.end()) return it->second;
  const clock_t t0 = clock();
  size_t free0 = 0, free1 = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free0, &total));
  const auto mode = cudaStreamCaptureModeThreadLocal;
  cudaGraph_t g, cap;
  CUDA_CHECK(cudaGraphCreate(&g, 0));
  cudaGraphConditionalHandle h, h_head, h_fb{}, h_exact{};
  CUDA_CHECK(cudaGraphConditionalHandleCreate(&h, g, 0, 0));
  CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_head, g, 0, 0));
  CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_exact, g, 0, cudaGraphCondAssignDefault));
  const int cert_bodies = cert.on && head_coded ? kMaxSessRows : 0;  // stack4 + neon (greedy + Gumbel + top-p)
  if (cert_bodies > 0) CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_fb, g, 0, 0));
  // the step's rows, and the body/head switches' values
  CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, nullptr, nullptr, 0, mode));
  k_spec_in<<<1, 128, 0, st>>>(in_h, in_ctr, sp.ss, in_d, h, h_head, h_fb, cert_bodies, cert.active, cert.fb_flag);
  CUDA_CHECK(cudaGetLastError());
  cudaStreamCaptureStatus cs;
  const cudaGraphNode_t* deps = nullptr;
  size_t nd = 0;
  CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
  const std::vector<cudaGraphNode_t> head(deps, deps + nd);
  CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  // 40-layer body switch (shared between plain and certified heads: saves ~0.24 GiB VRAM)
  constexpr int kBodies = kMaxSessRows;
  static_assert(kBodies <= ops::kLowRows && kBodies >= 1 + ops::kDrafts, "the spec switch's bodies");
  cudaGraphNodeParams cp{};
  cp.type = cudaGraphNodeTypeConditional;
  cp.conditional.handle = h;
  cp.conditional.type = cudaGraphCondTypeSwitch;
  cp.conditional.size = kBodies;
  cudaGraphNode_t sw;
  CUDA_CHECK(cudaGraphAddNode(&sw, g, head.data(), nullptr, head.size(), &cp));
  mh_on = true;
  for (int i = 0; i < kBodies; ++i) {
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, cp.conditional.phGraph_out[i], nullptr, nullptr, 0, mode));
    forward_body(i + 1, ctx, 0, nullptr, 0);
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  }
  mh_on = false;
  // LM head switch: 0..kBodies-1 plain head, kBodies..2*kBodies-1 certified head
  cudaGraphNodeParams hp{};
  hp.type = cudaGraphNodeTypeConditional;
  hp.conditional.handle = h_head;
  hp.conditional.type = cudaGraphCondTypeSwitch;
  hp.conditional.size = kBodies + cert_bodies;
  cudaGraphNode_t hsw_node;
  CUDA_CHECK(cudaGraphAddNode(&hsw_node, g, &sw, nullptr, 1, &hp));
  for (int i = 0; i < kBodies + cert_bodies; ++i) {
    const int R = i % kBodies + 1;
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, hp.conditional.phGraph_out[i], nullptr, nullptr, 0, mode));
    forward_head(R, i >= kBodies, 0, nullptr, 0);
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  }
  size_t nodes = 0;
  for (int i = 0; i < kBodies; ++i) {
    size_t k = 0;
    CUDA_CHECK(cudaGraphGetNodes(cp.conditional.phGraph_out[i], nullptr, &k));
    nodes += k;
  }
  for (int i = 0; i < kBodies + cert_bodies; ++i) {
    size_t k = 0;
    CUDA_CHECK(cudaGraphGetNodes(hp.conditional.phGraph_out[i], nullptr, &k));
    nodes += k;
  }
  sp.nodes = nodes;
  // the verdicts (with certified top-p tail check), optional exact fallback If node, exact recovery If node, then draft pass
  const int vbase = vocab_lo(rank), vn = vocab_n(rank);
  CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, &hsw_node, nullptr, 1, mode));
  ops::sample(ch, logits, vbase, in_d, ctl_h, out_h, fb, samp_ctr, st, sp.ss, ops::kLowRows,
              cert_bodies > 0 ? cert_sample_ctx(h_fb, true, false, dsk::kLowRows) : ops::CertSample{},
              exact_sample_ctx(h_exact, true));
  CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
  std::vector<cudaGraphNode_t> after_samp(deps, deps + nd);
  CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  if (cert_bodies > 0) {
    cudaGraphNodeParams fbp{};
    fbp.type = cudaGraphNodeTypeConditional;
    fbp.conditional.handle = h_fb;
    fbp.conditional.type = cudaGraphCondTypeIf;
    fbp.conditional.size = 1;
    cudaGraphNode_t fbnode;
    CUDA_CHECK(cudaGraphAddNode(&fbnode, g, after_samp.data(), nullptr, after_samp.size(), &fbp));
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, fbp.conditional.phGraph_out[0], nullptr, nullptr, 0, mode));
    static const bool reuse_hfin = !getenv("DSGB10_CERT_REUSE_HFIN") || atoi(getenv("DSGB10_CERT_REUSE_HFIN")) != 0;
    if (reuse_hfin)
      dsk::gemv_bf16x_masked(hfin, kMaxSessRows, this->head, vn, kDim, logits, chead, cert.mask, st, 1,
                             &in_d->rows, false);
    else
      dsk::gemv_bf16x_norm_masked(yraw, norm_w, kNormEps, kMaxSessRows, this->head, vn, kDim, logits, chead,
                                  cert.mask, st, 1, &in_d->rows, false);
    ops::sample(ch, logits, vbase, in_d, ctl_h, out_h, fb, samp_ctr, st, sp.ss, ops::kLowRows, {},
                exact_sample_ctx(h_exact, true));
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    after_samp.assign(1, fbnode);
  }
  const cudaGraphNode_t exact_node = add_exact_recover_node(g, after_samp, h_exact, sp.ss);
  CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, &exact_node, nullptr, 1, mode));
  if (sp.mhd) k_mh_dump<<<kMaxSessRows, 256, 0, st>>>(sp.mh, in_d, sp.mhd);  // stack4: data collection
  // the step's session's windows (every entry of its slot table holds its slot)
  const int* slot = nunits > 1 ? in_d->slot : nullptr;
  sp.draft->accept(sp.mh, &sp.ss->count, &sp.ss->pos0, st, slot);
  static const int dynL = getenv("DSGB10_DRAFT_DYN") ? atoi(getenv("DSGB10_DRAFT_DYN")) : 0;
  static const int draft_lo = getenv("DSGB10_DRAFT_LO") ? atoi(getenv("DSGB10_DRAFT_LO")) : dspark::kDraftModel;
  if (dynL > 0 && dspark::draft_rows() > draft_lo) {  // blk7: a switch over two draft passes (draft_lo / the long block)
    cudaGraphConditionalHandle hd;
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&hd, g, 0, 0));
    k_spec_dyn<<<1, 32, 0, st>>>(sp.ss, hd, dynL, draft_lo, dspark::draft_rows());
    CUDA_CHECK(cudaGetLastError());
    const cudaGraphNode_t* ddeps = nullptr;
    size_t dn = 0;
    CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &ddeps, nullptr, &dn));
    const std::vector<cudaGraphNode_t> dtail(ddeps, ddeps + dn);
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    cudaGraphNodeParams dp{};
    dp.type = cudaGraphNodeTypeConditional;
    dp.conditional.handle = hd;
    dp.conditional.type = cudaGraphCondTypeSwitch;
    dp.conditional.size = 2;
    cudaGraphNode_t dsw;
    CUDA_CHECK(cudaGraphAddNode(&dsw, g, dtail.data(), nullptr, dtail.size(), &dp));
    for (int b = 0; b < 2; ++b) {
      CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, dp.conditional.phGraph_out[b], nullptr, nullptr, 0, mode));
      sp.draft->draft(&sp.ss->bonus, st, slot, b ? dspark::draft_rows() : draft_lo);
      CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    }
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, &dsw, nullptr, 1, mode));
    if (rank == 0 && !sp.quiet) std::printf("spec: draft pass by step (DSGB10_DRAFT_DYN=%d): %d rows after %d accepted drafts, else %d\n", dynL, dspark::draft_rows(), dynL, draft_lo);
  } else {
    sp.draft->draft(&sp.ss->bonus, st, slot);
  }
  if (opt.tree_probe) {  // EXPERIMENT (docs/engine.md, "Draft trees")
    sp.draft->probe(in_d->probe, st);
    k_probe_out<<<1, 128, 0, st>>>(in_d, sp.draft->probe_out(), out_h);
  }
  k_spec_next<<<1, 32, 0, st>>>(in_d, sp.ss, sp.draft->tokens(), sp.draft->survival(), out_h, sp.draft->cf_raw(),
                               sp.draft->gcand());
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  cudaGraphExec_t e;
  CUDA_CHECK(cudaGraphInstantiate(&e, g, cudaGraphInstantiateFlagUseNodePriority));
  CUDA_CHECK(cudaGraphDestroy(g));
  sp.graphs.emplace(ctx, e);
  CUDA_CHECK(cudaMemGetInfo(&free1, &total));
  if (rank == 0 && !sp.quiet)
    std::printf("spec: the step graph of context %d (%zu nodes in its bodies) in %.2f s (CPU), %.1f MiB of device "
                "memory\n", ctx, nodes, (double)(clock() - t0) / CLOCKS_PER_SEC, ((double)free0 - (double)free1) / 1048576.0);
  return e;
}

// B3 (docs/batching.md): the batch spec step of a context bucket, drafts across sessions. The one-session
// step's shape, with the rows laid out on the device (k_spec_in_batch), the verdicts per entry (k_sample);
// then the accepts under if nodes, one per entry (from its rows (row0) into its slot's windows (its slot
// table), its anchor into the draft module's batch_start()[k]); then one draft pass over the entries on
// (phase 2a: a switch over their number S, body S - 1 running passes of at most dspark::kBatchEnts entries
// over the compact list, each pass draft_batch with the weights read once); then one gate kernel over the
// entries and the publication. The passes run one after the other (they share the draft module's batch
// buffers, and the ring's collectives run in one order on every rank). Captured only with Options::slots
// > 1; the one-session graph above is not touched.
cudaGraphExec_t Model::Impl::spec_batch_graph(int ctx, bool cg) {
  Spec& sp = *spec;
  // copy drafts: with DSGB10_EXACT_SOLO the batch step graph is the graph of a build without copy drafts, node for node, and
  // verify steps that carry a copy window (one entry on) run a graph of their own (cg): the bodies such a step can
  // take (1..kLowRows rows; the exact wide buckets) and the copy tail. Without the variable: one graph, as before.
  const bool two = sp.copy && exact_solo() != 0;
  if (!two) cg = false;
  const bool copyt = sp.copy && (!two || cg);  // this graph holds the copy tail
  auto& gmap = cg ? sp.cgraphs : sp.bgraphs;
  const auto it = gmap.find(ctx);
  if (it != gmap.end()) return it->second;
  if (sp.bents < 2) die("model: a batch spec step needs Options::slots > 1");
  const clock_t t0 = clock();
  size_t free0 = 0, free1 = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free0, &total));
  const auto mode = cudaStreamCaptureModeThreadLocal;
  cudaGraph_t g, cap;
  CUDA_CHECK(cudaGraphCreate(&g, 0));
  cudaGraphConditionalHandle hsw, h_head{}, h_fb{}, h_exact{}, hpass;
  CUDA_CHECK(cudaGraphConditionalHandleCreate(&hsw, g, 0, 0));
  CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_exact, g, 0, cudaGraphCondAssignDefault));
  CUDA_CHECK(cudaGraphConditionalHandleCreate(&hpass, g, 0, 0));
  // DIAGNOSTICS (the batch graph's first instantiation failed on the ring, 2026-10-13): --bgraph-bodies N
  // captures N switch bodies only; --bgraph-noif runs the entries' accepts without if nodes (every entry's,
  // on or not: a check of the graph's structure, not of the outputs); --bgraph-check runs every entry's
  // one-session draft after the pass and counts the words that differ (k_spec_draft_check)
  // wide64 (DSGB10_WIDE=W, W > kDecodeRows): after the bodies of 1..16 rows, one per wide bucket up to W rows
  const int wide = spec_wide_rows();
  const int nwide = wide > kDecodeRows ? ops::spec_body(wide) - kDecodeRows + 1 : 0;
  const int bodies = opt.bgraph_bodies > 0 ? std::min(kDecodeRows, opt.bgraph_bodies) : kDecodeRows + nwide;
  // copy drafts (DSGB10_EXACT_SOLO): after them, an exact body for each wide bucket of the mask (one-entry steps)
  const int xall = (1 << nwide) - 1;
  const int xmask = (opt.bgraph_bodies > 0 || nwide == 0 || (two && !cg)) ? 0 : (exact_solo() & xall);
  const int pb = cg ? (int)dsk::kLowRows : bodies;  // the bodies of exact row counts (the copy graph: 1..kLowRows rows)
  int xbodies = 0, xrows[ops::kNumWideBuckets] = {};
  for (int i = 0; i < ops::kNumWideBuckets; ++i)
    if ((xmask >> i) & 1) xrows[xbodies++] = ops::wide_bucket_rows(i);
  const int cert_b = (cert.on && head_coded && !cg) ? std::min(pb, kDecodeRows) : 0;
  const int cert_base = pb + xbodies;
  const bool split_head = cert_b > 0;
  if (split_head) {
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_head, g, 0, 0));
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_fb, g, 0, 0));
  }
  const bool noif = opt.bgraph_noif, check = opt.bgraph_check;
  const bool batch_acc = !copyt && !noif;  // neon: batched accept_batch() replaces 16 sequential If-node accepts
  IfHandles hif{}, hchk{};
  hif.n = (noif || batch_acc) ? 0 : sp.bents;  // a handle per if node, no more: a handle no node uses is an error at instantiate
  for (int k = 0; k < hif.n; ++k) CUDA_CHECK(cudaGraphConditionalHandleCreate(&hif.h[k], g, 0, 0));
  hchk.n = check ? sp.bents : 0;
  for (int k = 0; k < hchk.n; ++k) CUDA_CHECK(cudaGraphConditionalHandleCreate(&hchk.h[k], g, 0, 0));
  // the step's rows, the switches' values, the ifs' and the passes' switch's
  CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, nullptr, nullptr, 0, mode));
  k_spec_in_batch<<<1, 128, 0, st>>>(in_h, in_ctr, sp.ss, in_d, sp.row0, sp.stab, sp.bent, sp.pstab, hsw, h_head, h_fb,
                                     hif, hpass, hchk, dspark::draft_rows_batch(), xmask, pb, cg ? 1 : 0, cert_b,
                                     cert_base, cert.active, cert.fb_flag);
  CUDA_CHECK(cudaGetLastError());
  cudaStreamCaptureStatus cs;
  const cudaGraphNode_t* deps = nullptr;
  size_t nd = 0;
  CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
  const std::vector<cudaGraphNode_t> head_deps(deps, deps + nd);
  CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  // 40-layer body switch (shared between plain and certified heads)
  cudaGraphNodeParams cp{};
  cp.type = cudaGraphNodeTypeConditional;
  cp.conditional.handle = hsw;
  cp.conditional.type = cudaGraphCondTypeSwitch;
  cp.conditional.size = pb + xbodies;
  cudaGraphNode_t sw;
  CUDA_CHECK(cudaGraphAddNode(&sw, g, head_deps.data(), nullptr, head_deps.size(), &cp));
  const int vbase = vocab_lo(rank), vn = vocab_n(rank);
  mh_on = true;
  for (int b = 0; b < pb + xbodies; ++b) {
    const int R = b >= pb ? xrows[b - pb] : b < kDecodeRows ? b + 1 : ops::wide_bucket_rows(b - kDecodeRows);
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, cp.conditional.phGraph_out[b], nullptr, nullptr, 0, mode));
    g_xbody = b >= pb;  // copy drafts: the exact wide kernels in these bodies only (norm_nt)
    g_ctail = copyt;
    if (split_head) {
      forward_body(R, ctx, 0, nullptr, 0);
    } else {
      forward_rows(R, ctx, 0, nullptr, 0);
      ops::sample(ch, logits, vbase, in_d, ctl_h, out_h, fb, samp_ctr, st, sp.ss,
                  R > kDecodeRows ? kMaxRows : kDecodeRows, {}, exact_sample_ctx(h_exact, true));
    }
    g_xbody = false, g_ctail = false;
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  }
  mh_on = false;
  size_t nodes = 0;
  if (xbodies && rank == 0 && gmap.empty()) {
    std::fprintf(stderr, "model: DSGB10_EXACT_SOLO=%d: %d exact bodies (", xmask, xbodies);
    for (int i = 0; i < xbodies; ++i) std::fprintf(stderr, "%s%d", i ? ", " : "", xrows[i]);
    std::fprintf(stderr, " rows) for wide steps of one entry%s; every other step runs the bodies of before\n",
                 cg ? ", in the copy step graph (verify steps that carry a copy window)" : "");
  }
  for (int b = 0; b < pb + xbodies; ++b) {
    size_t k = 0;
    CUDA_CHECK(cudaGraphGetNodes(cp.conditional.phGraph_out[b], nullptr, &k));
    nodes += k;
  }
  std::vector<cudaGraphNode_t> tail(1, sw);
  if (split_head) {
    // LM head + sample switch: 0..pb+xbodies-1 plain/wide, cert_base..cert_base+cert_b-1 certified R=1..16
    cudaGraphNodeParams hp{};
    hp.type = cudaGraphNodeTypeConditional;
    hp.conditional.handle = h_head;
    hp.conditional.type = cudaGraphCondTypeSwitch;
    hp.conditional.size = pb + xbodies + cert_b;
    cudaGraphNode_t hsw_node;
    CUDA_CHECK(cudaGraphAddNode(&hsw_node, g, &sw, nullptr, 1, &hp));
    for (int b = 0; b < pb + xbodies + cert_b; ++b) {
      const bool is_cert = b >= cert_base;
      const int R = is_cert ? (b - cert_base + 1)
                            : (b >= pb ? xrows[b - pb] : b < kDecodeRows ? b + 1 : ops::wide_bucket_rows(b - kDecodeRows));
      CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, hp.conditional.phGraph_out[b], nullptr, nullptr, 0, mode));
      forward_head(R, is_cert, 0, nullptr, 0);
      ops::sample(ch, logits, vbase, in_d, ctl_h, out_h, fb, samp_ctr, st, sp.ss,
                  R > kDecodeRows ? kMaxRows : kDecodeRows,
                  is_cert ? cert_sample_ctx(h_fb, true, true, R) : ops::CertSample{},
                  exact_sample_ctx(h_exact, true));
      CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    }
    for (int b = 0; b < pb + xbodies + cert_b; ++b) {
      size_t k = 0;
      CUDA_CHECK(cudaGraphGetNodes(hp.conditional.phGraph_out[b], nullptr, &k));
      nodes += k;
    }
    tail.assign(1, hsw_node);
  }
  // Certified top-p fallback switch (0: skip, 1: R<=8 masked invert, 2: R=9..16 masked invert)
  if (cert_b > 0) {
    cudaGraphNodeParams fbp{};
    fbp.type = cudaGraphNodeTypeConditional;
    fbp.conditional.handle = h_fb;
    fbp.conditional.type = cudaGraphCondTypeSwitch;
    fbp.conditional.size = 3;
    cudaGraphNode_t fbnode;
    CUDA_CHECK(cudaGraphAddNode(&fbnode, g, tail.data(), nullptr, tail.size(), &fbp));
    // branch 0: empty (fast path)
    static const bool reuse_hfin = !getenv("DSGB10_CERT_REUSE_HFIN") || atoi(getenv("DSGB10_CERT_REUSE_HFIN")) != 0;
    // branch 1: R <= 8 exact fallback
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, fbp.conditional.phGraph_out[1], nullptr, nullptr, 0, mode));
    if (reuse_hfin)
      dsk::gemv_bf16x_masked(hfin, dsk::kLowRows, head, vn, kDim, logits, chead, cert.mask, st, 1, &in_d->rows,
                             false);
    else
      dsk::gemv_bf16x_norm_masked(yraw, norm_w, kNormEps, dsk::kLowRows, head, vn, kDim, logits, chead, cert.mask,
                                  st, 1, &in_d->rows, false);
    ops::sample(ch, logits, vbase, in_d, ctl_h, out_h, fb, samp_ctr, st, sp.ss, kDecodeRows, {},
                exact_sample_ctx(h_exact, true));
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    // branch 2: R = 9..16 exact fallback
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, fbp.conditional.phGraph_out[2], nullptr, nullptr, 0, mode));
    if (reuse_hfin)
      dsk::gemv_bf16x_masked(hfin, kDecodeRows, head, vn, kDim, logits, chead, cert.mask, st, 1, &in_d->rows,
                             true);
    else
      dsk::gemv_bf16x_norm_masked(yraw, norm_w, kNormEps, kDecodeRows, head, vn, kDim, logits, chead, cert.mask,
                                  st, 1, &in_d->rows, true);
    ops::sample(ch, logits, vbase, in_d, ctl_h, out_h, fb, samp_ctr, st, sp.ss, kDecodeRows, {},
                exact_sample_ctx(h_exact, true));
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    tail.assign(1, fbnode);
  }
  // Full-vocab exact 192-bit sampling recovery If node (runs only when any row fails single-exchange certification)
  tail.assign(1, add_exact_recover_node(g, tail, h_exact, sp.ss));
  // copy drafts (spec.h): the entries' accepts and the loop's first chunk; a wide step's carries
  cudaGraphConditionalHandle hw{};
  if (copyt) {
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&hw, g, 0, 0));
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, tail.data(), nullptr, tail.size(), mode));
    k_copy_acc<<<1, 32, 0, st>>>(in_d, sp.ss, sp.row0, sp.acc, sp.clp, hw);
    if (wide > kDecodeRows) {
      CopyCarry cc{};
      for (int y = 0; y < 3; ++y) cc.kv[y] = kvs0[y].carry_kv, cc.sc[y] = kvs0[y].carry_sc;
      cc.stride = KvSrc::kCarryStride;
      k_copy_repair<<<dim3(16, 3), 128, 0, st>>>(in_d, sp.ss, sp.row0, sp.csave, cc);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
    tail.assign(deps, deps + nd);
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  }
  // the entries' accepts: batched (1 pass for <=16 accepted rows) when !copyt && !noif, else per-entry If nodes
  std::vector<cudaGraph_t> ifbody;
  if (batch_acc) {
    cudaGraphConditionalHandle h_acc_sw, h_acc_wh;
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_acc_sw, g, 0, 0));
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_acc_wh, g, 0, 0));
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, tail.data(), nullptr, tail.size(), mode));
    k_accept_batch_init<<<1, 32, 0, st>>>(in_d, sp.ss, sp.row0, sp.draft->batch_start(), sp.ab_src, sp.ab_pos,
                                          sp.ab_slot, sp.ab_csrc, sp.ab_cpos, sp.ab_cslot, sp.ab_meta, h_acc_sw,
                                          h_acc_wh);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
    tail.assign(deps, deps + nd);
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    // First chunk: Switch(0: 8 rows when N<=8, 1: 16 rows when N>8)
    cudaGraphNodeParams ap{};
    ap.type = cudaGraphNodeTypeConditional;
    ap.conditional.handle = h_acc_sw;
    ap.conditional.type = cudaGraphCondTypeSwitch;
    ap.conditional.size = 2;
    cudaGraphNode_t asw;
    CUDA_CHECK(cudaGraphAddNode(&asw, g, tail.data(), nullptr, tail.size(), &ap));
    for (int m = 0; m < 2; ++m) {
      CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, ap.conditional.phGraph_out[m], nullptr, nullptr, 0, mode));
      sp.draft->accept_batch(sp.mh, sp.ab_csrc, sp.ab_cpos, sp.ab_cslot, sp.ab_meta + 2, m == 0 ? 8 : 16, st);
      CUDA_CHECK(cudaStreamEndCapture(st, &cap));
      size_t kn = 0;
      CUDA_CHECK(cudaGraphGetNodes(ap.conditional.phGraph_out[m], nullptr, &kn));
      nodes += kn;
    }
    tail.assign(1, asw);
    // Remaining chunks (only when N > 16, i.e., wide C=8/C=16 steps)
    cudaGraphNodeParams awp{};
    awp.type = cudaGraphNodeTypeConditional;
    awp.conditional.handle = h_acc_wh;
    awp.conditional.type = cudaGraphCondTypeWhile;
    awp.conditional.size = 1;
    cudaGraphNode_t awn;
    CUDA_CHECK(cudaGraphAddNode(&awn, g, tail.data(), nullptr, tail.size(), &awp));
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, awp.conditional.phGraph_out[0], nullptr, nullptr, 0, mode));
    k_accept_batch_next<<<1, 32, 0, st>>>(sp.ab_src, sp.ab_pos, sp.ab_slot, sp.ab_csrc, sp.ab_cpos, sp.ab_cslot,
                                          sp.ab_meta, h_acc_wh);
    CUDA_CHECK(cudaGetLastError());
    sp.draft->accept_batch(sp.mh, sp.ab_csrc, sp.ab_cpos, sp.ab_cslot, sp.ab_meta + 2, 16, st);
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    size_t kn = 0;
    CUDA_CHECK(cudaGraphGetNodes(awp.conditional.phGraph_out[0], nullptr, &kn));
    nodes += kn;
    tail.assign(1, awn);
  } else {
  for (int k = 0; k < sp.bents; ++k) {
    cudaGraph_t body = nullptr;
    cudaGraphNode_t node = nullptr;
    if (!noif) {
      cudaGraphNodeParams ip{};
      ip.type = cudaGraphNodeTypeConditional;
      ip.conditional.handle = hif.h[k];
      ip.conditional.type = cudaGraphCondTypeIf;
      ip.conditional.size = 1;
      CUDA_CHECK(cudaGraphAddNode(&node, g, tail.data(), nullptr, tail.size(), &ip));
      body = ip.conditional.phGraph_out[0];
      CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, body, nullptr, nullptr, 0, mode));
    } else {
      CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, tail.data(), nullptr, tail.size(), mode));
    }
    const int* slot = sp.stab + (size_t)k * dspark::kMaxAcc;
    if (copyt)  // its last kMaxAcc final rows (k_copy_acc); the anchor is the last final row either way
      sp.draft->accept(sp.mh, sp.acc + k, sp.acc + ops::kMaxSess + k, st, slot, sp.acc + 2 * ops::kMaxSess + k,
                       sp.draft->batch_start() + k);
    else
      sp.draft->accept(sp.mh, &sp.ss[k].count, &sp.ss[k].pos0, st, slot, sp.row0 + k, sp.draft->batch_start() + k);
    if (!noif) {
      CUDA_CHECK(cudaStreamEndCapture(st, &cap));
      size_t kn = 0;
      CUDA_CHECK(cudaGraphGetNodes(body, nullptr, &kn));
      nodes += kn;
      ifbody.push_back(body);
      tail.assign(1, node);
    } else {
      CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
      tail.assign(deps, deps + nd);
      CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    }
  }
  }
  // copy drafts: the loop over the final rows before the entries' last kMaxAcc, a chunk an iteration
  if (copyt) {
    cudaGraphNodeParams wp{};
    wp.type = cudaGraphNodeTypeConditional;
    wp.conditional.handle = hw;
    wp.conditional.type = cudaGraphCondTypeWhile;
    wp.conditional.size = 1;
    cudaGraphNode_t wn;
    CUDA_CHECK(cudaGraphAddNode(&wn, g, tail.data(), nullptr, tail.size(), &wp));
    cudaGraph_t body = wp.conditional.phGraph_out[0];
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, body, nullptr, nullptr, 0, mode));
    sp.draft->accept(sp.mh, sp.clp, sp.clp + 1, st, sp.clp + 8, sp.clp + 2, sp.clp + 3);
    k_copy_next<<<1, 32, 0, st>>>(in_d, sp.ss, sp.row0, sp.clp, hw);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    size_t kn = 0;
    CUDA_CHECK(cudaGraphGetNodes(body, nullptr, &kn));
    nodes += kn;
    tail.assign(1, wn);
  }
  // the draft passes over the entries that can use proposals, after the last accept: k_spec_draft_select
  // compacts sessions with maxk > 0 into (bent, pstab) and sets hpass = Sd (body 0 = no-draft empty body,
  // body S = passes over S entries), each entry's token its bonus in its SpecState
  {
    static const bool skip_zero =
        !std::getenv("DSGB10_DSPARK_SKIP_ZERO") || std::atoi(std::getenv("DSGB10_DSPARK_SKIP_ZERO")) != 0;
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, tail.data(), nullptr, tail.size(), mode));
    k_spec_draft_select<<<1, 32, 0, st>>>(in_d, sp.ss, sp.bent, sp.pstab, hpass, dspark::draft_rows_batch(),
                                          skip_zero ? 1 : 0);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
    tail.assign(deps, deps + nd);
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    cudaGraphNodeParams pp{};
    pp.type = cudaGraphNodeTypeConditional;
    pp.conditional.handle = hpass;
    pp.conditional.type = cudaGraphCondTypeSwitch;
    pp.conditional.size = sp.bents + 1;  // body 0: empty (Sd == 0, skip DSpark completely)
    cudaGraphNode_t psw;
    CUDA_CHECK(cudaGraphAddNode(&psw, g, tail.data(), nullptr, tail.size(), &pp));
    for (int S = 1; S <= sp.bents; ++S) {
      cudaGraph_t body = pp.conditional.phGraph_out[S];
      CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, body, nullptr, nullptr, 0, mode));
      // wide64: DSGB10_DRAFT1=T: T or more entries draft in one pass (Draft::draft_batch_wide), not passes of 3
      const int per = draft1_min() > 0 && S >= draft1_min() ? S : dspark::batch_ents();
      for (int c0 = 0; c0 < S; c0 += per) {
        dspark::Draft::BatchPass bp{};
        bp.ent = sp.bent + c0;
        bp.n = std::min(per, S - c0);
        bp.tok = &sp.ss[0].bonus;
        bp.tok_stride = (int)(sizeof(ops::SpecState) / sizeof(int32_t));
        bp.slot = sp.pstab + (size_t)c0 * dspark::draft_rows_batch();
        sp.draft->draft_batch(bp, st);
      }
      CUDA_CHECK(cudaStreamEndCapture(st, &cap));
      size_t kn = 0;
      CUDA_CHECK(cudaGraphGetNodes(body, nullptr, &kn));
      nodes += kn;
    }
    tail.assign(1, psw);
  }
  // DIAGNOSTICS (--bgraph-check): every entry's one-session draft after the pass, under its own if (its
  // accept once more, so that its anchor is in draft()'s buffer; the windows get the same values again),
  // and the words of its drafts and confidence that differ from the pass's, counted in sp.mism
  for (int k = 0; k < hchk.n; ++k) {
    cudaGraphNodeParams ip{};
    ip.type = cudaGraphNodeTypeConditional;
    ip.conditional.handle = hchk.h[k];
    ip.conditional.type = cudaGraphCondTypeIf;
    ip.conditional.size = 1;
    cudaGraphNode_t node = nullptr;
    CUDA_CHECK(cudaGraphAddNode(&node, g, tail.data(), nullptr, tail.size(), &ip));
    cudaGraph_t body = ip.conditional.phGraph_out[0];
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, body, nullptr, nullptr, 0, mode));
    const int* slot = sp.stab + (size_t)k * dspark::kMaxAcc;
    sp.draft->accept(sp.mh, &sp.ss[k].count, &sp.ss[k].pos0, st, slot, sp.row0 + k);
    sp.draft->draft(&sp.ss[k].bonus, st, slot);
    k_spec_draft_check<<<1, 32, 0, st>>>(sp.draft->ids(), sp.draft->confidence(), sp.draft->batch_ids(k),
                                         sp.draft->batch_confidence(k), sp.mism);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));
    size_t kn = 0;
    CUDA_CHECK(cudaGraphGetNodes(body, nullptr, &kn));
    nodes += kn;
    ifbody.push_back(body);
    tail.assign(1, node);
  }
  if (!cg) sp.bnodes = nodes;
  // the gates, one kernel over the entries on, then the publication
  CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, tail.data(), nullptr, tail.size(), mode));
  static_assert(ops::kMaxSess <= 32, "k_spec_gate_batch_all: a thread per entry");
  k_spec_gate_batch_all<<<1, 32, 0, st>>>(in_d, sp.ss, sp.draft->batch_tokens(0), 8, sp.draft->batch_survival(0), 16,
                                          out_h);
  k_spec_publish_batch<<<1, 32, 0, st>>>(in_d, out_h);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  cudaGraphExec_t e;
  const cudaError_t ie = cudaGraphInstantiate(&e, g, cudaGraphInstantiateFlagUseNodePriority);
  if (ie != cudaSuccess) {  // DIAGNOSTICS: what the graph holds, then the error
    size_t ng = 0;
    cudaGraphGetNodes(g, nullptr, &ng);
    std::fprintf(stderr, "spec batch graph: instantiate failed (%s): %zu top nodes, %d switch bodies, %d if bodies\n",
                 cudaGetErrorString(ie), ng, bodies, (int)ifbody.size());
    for (size_t b = 0; b < ifbody.size() && b < 1; ++b) {
      size_t kn = 0;
      cudaGraphGetNodes(ifbody[b], nullptr, &kn);
      std::vector<cudaGraphNode_t> nodes_(kn);
      cudaGraphGetNodes(ifbody[b], nodes_.data(), &kn);
      int types[16] = {};
      for (size_t i = 0; i < kn; ++i) {
        cudaGraphNodeType t;
        if (cudaGraphNodeGetType(nodes_[i], &t) == cudaSuccess && (int)t < 16) ++types[(int)t];
      }
      std::fprintf(stderr, "spec batch graph: if body %zu: %zu nodes; by type:", b, kn);
      for (int t = 0; t < 16; ++t)
        if (types[t]) std::fprintf(stderr, " %d:%d", t, types[t]);
      std::fprintf(stderr, "\n");
    }
    cudaGetLastError();
    CUDA_CHECK(ie);
  }
  CUDA_CHECK(cudaGraphDestroy(g));
  gmap.emplace(ctx, e);
  if (cg) sp.cnodes = nodes;
  CUDA_CHECK(cudaMemGetInfo(&free1, &total));
  if (rank == 0 && !sp.quiet)
    std::printf("spec: the batch step graph of context %d (%d entries, %zu nodes in its bodies) in %.2f s (CPU), %.1f "
                "MiB of device memory\n", ctx, sp.bents, nodes, (double)(clock() - t0) / CLOCKS_PER_SEC,
                ((double)free0 - (double)free1) / 1048576.0);
  return e;
}

// The step graphs of every context now (serve's startup): the device memory a graph takes (its conditional
// bodies live on the device) would otherwise have to be free in the middle of a session. One graph serves
// every context (scan_ctx), so the sweep captures one. With session slots, the batch step's graphs too.
void Model::Impl::spec_graphs() {
  if (!spec) die("model: spec_graphs without bind_spec");
  const clock_t t0 = clock();
  size_t free0 = 0, free1 = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free0, &total));
  spec->quiet = true;
  for (int p = 0; p < opt.max_ctx; p += kCtxBucket) spec_graph(scan_ctx(p));
  spec_graph(scan_ctx(opt.max_ctx - 1));
  spec->quiet = false;
  CUDA_CHECK(cudaMemGetInfo(&free1, &total));
  if (rank == 0)
    std::printf("spec: %zu step graph%s for contexts up to %d (%zu nodes in its bodies) in %.1f s (CPU), %.2f GiB of "
                "device memory\n", spec->graphs.size(), spec->graphs.size() == 1 ? "" : "s", opt.max_ctx, spec->nodes,
                (double)(clock() - t0) / CLOCKS_PER_SEC, ((double)free0 - (double)free1) / 1073741824.0);
  if (spec->bents < 2) return;
  const clock_t t1 = clock();
  size_t free2 = 0;
  spec->quiet = true;
  for (int p = 0; p < opt.max_ctx; p += kCtxBucket) spec_batch_graph(scan_ctx(p));
  spec_batch_graph(scan_ctx(opt.max_ctx - 1));
  CUDA_CHECK(cudaMemGetInfo(&free2, &total));
  if (spec->copy && exact_solo()) {  // copy drafts: the copy step graphs
    const clock_t t2 = clock();
    for (int p = 0; p < opt.max_ctx; p += kCtxBucket) spec_batch_graph(scan_ctx(p), true);
    spec_batch_graph(scan_ctx(opt.max_ctx - 1), true);
    size_t free3 = 0;
    CUDA_CHECK(cudaMemGetInfo(&free3, &total));
    if (rank == 0)
      std::printf("spec: %zu copy step graph%s (%zu nodes in its bodies) in %.1f s (CPU), %.2f GiB of device memory\n",
                  spec->cgraphs.size(), spec->cgraphs.size() == 1 ? "" : "s", spec->cnodes,
                  (double)(clock() - t2) / CLOCKS_PER_SEC, ((double)free2 - (double)free3) / 1073741824.0);
  }
  spec->quiet = false;
  if (rank == 0)
    std::printf("spec: %zu batch step graph%s of up to %d entries (%zu nodes in its bodies) in %.1f s (CPU), %.2f GiB "
                "of device memory\n", spec->bgraphs.size(), spec->bgraphs.size() == 1 ? "" : "s", spec->bents,
                spec->bnodes, (double)(clock() - t1) / CLOCKS_PER_SEC, ((double)free1 - (double)free2) / 1073741824.0);
}

void Model::Impl::spec_use_slot(int s) {
  if (spec && spec->draft) spec->draft->use_slot(s);
}

void Model::Impl::spec_fill(ops::StepIn& in, int mode, const SpecCfg& c) {
  in.spec = mode;
  in.thresh = c.thresh;
  in.max_drafts = std::max(0, std::min(dspark::draft_rows(), c.max_drafts));  // blk7: the one-session pass's rows
  in.pos_end = std::min(c.pos_end, opt.max_ctx);
  in.force = c.force;
  std::copy(c.probe, c.probe + ops::kDrafts, in.probe);
  in.gate = c.gate;
  std::copy(c.step_ms, c.step_ms + ops::kDrafts + 1, in.step_ms);
}

uint64_t Model::Impl::launch_spec(int R, int pos0, const int32_t* tokens, const Sampling& sp, const SpecCfg& c, bool verify) {
  dsk::l2pf_tune_tick();  // DSGB10_L2PF=@FILE
  if (!spec) die("model: launch_spec without bind_spec");
  const int pos_last = pos0 + R - 1;
  if (R < 1 || R > kMaxSessRows || pos0 < 0 || pos_last >= slot_ctx_[cur_slot])  // the switch has kMaxSessRows bodies
    die("model: bad spec step R=%d pos0=%d (at most %d rows: one session's)", R, pos0, kMaxSessRows);
  for (int r = 0; r < R; ++r)
    if (tokens[r] < 0) die("model: launch_spec takes the step's tokens");
  const uint64_t n = n_steps;
  if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);
  ops::StepIn& in = next_in(n, R, pos0, tokens, sp);
  spec_fill(in, verify ? ops::kSpecHostVerify : ops::kSpecGiven, c);
  if (store) {
    if (late.on) die("model: a step waits for its tokens");
    const uint64_t seq[2] = {e_seq + 1, e_seq + 2};
    e_seq += 2;
    in.e_wait[0] = seq[0], in.e_wait[1] = seq[1];
    if (n) wait_done(n - 1);  // the previous step has read the Engram buffers
    hist.resize(pos0);
    for (int r = 0; r < R; ++r) hist.push_back(tokens[r]);
    engram_prepare(pos0, R, seq);
  }
  const cudaGraphExec_t e = spec_graph(scan_ctx(pos_last));
  const int slot = (int)(n % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  CUDA_CHECK(cudaGraphLaunch(e, st));
  CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
  n_steps = n + 1;
  return n;
}

uint64_t Model::Impl::launch_verify(const Sampling& sp, const SpecCfg& c, int pos_bound) {
  dsk::l2pf_tune_tick();  // DSGB10_L2PF=@FILE
  if (!spec) die("model: launch_verify without bind_spec");
  if (pos_bound < 0) die("model: launch_verify(%d)", pos_bound);
  const uint64_t n = n_steps;
  if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);
  const int32_t none = 0;
  ops::StepIn& in = next_in(n, 1, 0, &none, sp);
  spec_fill(in, ops::kSpecVerify, c);
  if (store) {
    if (late.on) die("model: two steps wait for their tokens");
    const uint64_t seq[2] = {e_seq + 1, e_seq + 2};
    e_seq += 2;
    in.e_wait[0] = seq[0], in.e_wait[1] = seq[1];
    late.on = true, late.any = true, late.batch = false;
    late.pos0 = -1, late.R = 0, late.seq[0] = seq[0], late.seq[1] = seq[1];
  }
  const cudaGraphExec_t e = spec_graph(scan_ctx(std::min(pos_bound, opt.max_ctx - 1)));
  const int slot = (int)(n % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  CUDA_CHECK(cudaGraphLaunch(e, st));
  CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
  n_steps = n + 1;
  return n;
}

// ---- B3: batch spec steps ----------------------------------------------------------------------------

void Model::Impl::spec_fill_batch(ops::StepIn& in, int mode, const SpecBatch& b) {
  spec_fill(in, mode, b.cfg);
  in.sbatch = 1;
  for (int k = 0; k < ops::kMaxSess; ++k) {
    const bool has = k < b.n;
    in.sess_on[k] = has && b.on[k] ? 1 : 0;
    in.sess_slot[k] = has ? unit_of[b.slot[k]] : 0;
    in.scap[k] = has ? std::max(0, std::min(dspark::draft_rows_batch(), b.cap[k])) : 0;  // blk7: a batch pass's rows
    in.spos_end[k] = has ? std::min(b.pos_end[k], slot_ctx_[b.slot[k]]) : 0;
    in.sthresh[k] = has ? b.thresh[k] : 0.f;
  }
  in.rbudget = b.budget > 0 ? std::min(b.budget, spec_row_cap()) : 0;
  static const float wsmin = getenv("DSGB10_WIDE_SMIN") ? (float)atof(getenv("DSGB10_WIDE_SMIN")) : 0.f;
  in.wsmin = wsmin;
  static const std::array<float, 4> wc = [] {
    std::array<float, 4> c{26.f, 2.1f, 56.f, 1.6f};
    if (const char* e = getenv("DSGB10_WIDE_COST")) std::sscanf(e, "%f,%f,%f,%f", &c[0], &c[1], &c[2], &c[3]);
    return c;
  }();
  for (int i = 0; i < 4; ++i) in.wcost[i] = wc[i];
  // copy drafts: the host's windows, for a verify step of a graph captured with them
  in.copy_on = spec->copy && mode == ops::kSpecVerify && b.copy_on ? 1 : 0;
  if (in.copy_on) {  // copy drafts: a one-entry step's rows fit a body that is exact (spec_batch.h copy_fit)
    int S = 0;
    for (int k = 0; k < ops::kMaxSess; ++k) S += in.sess_on[k] ? 1 : 0;
    if (S == 1) in.copy_on |= exact_solo() << 8;
    else if (exact_solo()) in.copy_on = 0;  // the copy step graph holds one-entry bodies only: no window in a shared step
  }
  in.copy_cap = std::max(1, std::min(b.copy_cap, spec_row_cap()));
  if (in.copy_on) {
    std::copy(b.copy, b.copy + ops::kCopyWin, in.copy);
    std::copy(b.copy_tok, b.copy_tok + ops::kCopyTok, in.copy_tok);
  }
  in.batch_global_r16 = b.global_r16;
  in.batch_lambda_q = b.lambda_q;
  in.batch_allowed_mask = b.allowed_mask;
  std::memcpy(in.batch_cost_us, b.cost_us, sizeof(in.batch_cost_us));
}

// The checks a batch spec step needs (every rank passes the same): the entries on, each in a slot of its
// own, and their next rows (1 + cap each) within kMaxRows and a session's rows. Returns the entries on.
int Model::Impl::spec_batch_check(const SpecBatch& b, bool given) {
  if (!spec) die("model: batch spec step without bind_spec");
  if (spec->bents < 2) die("model: batch spec steps need Options::slots > 1");
  if (b.n < 1 || b.n > spec->bents) die("model: a batch spec step of %d entries (at most %d)", b.n, spec->bents);
  int S = 0, rows = 0;
  for (int k = 0; k < b.n; ++k) {
    if (!b.on[k]) continue;
    ++S;
    if (b.slot[k] < 0 || b.slot[k] >= nslots) die("model: batch spec entry %d in slot %d", k, b.slot[k]);
    for (int q = 0; q < k; ++q)
      if (b.on[q] && b.slot[q] == b.slot[k]) die("model: batch spec entries %d and %d share slot %d", q, k, b.slot[k]);
    if (b.cap[k] < 0 || b.cap[k] > ops::kDrafts || 1 + b.cap[k] > kMaxSessRows)
      die("model: batch spec entry %d with %d drafts", k, b.cap[k]);
    rows += 1 + b.cap[k];
    if (given) {
      const int nr = b.verify && b.rows[k] > 1 ? b.rows[k] : 1;
      if (nr > ops::kSessTok || b.pos0[k] < 0 || b.pos0[k] + nr - 1 >= slot_ctx_[b.slot[k]])
        die("model: batch spec entry %d: %d rows at %d", k, nr, b.pos0[k]);
      for (int j = 0; j < nr; ++j) {
        const int32_t tk = (b.verify && b.rows[k] > 1) ? b.rtok[k][j] : b.token[k];
        if (tk < 0) die("model: batch spec entry %d: token %d at %d", k, tk, b.pos0[k] + j);
      }
    }
  }
  if (S < 1) die("model: a batch spec step with no entry on");
  if (b.budget > 0 ? S > std::min(b.budget, spec_row_cap()) : rows > spec_row_cap())
    die("model: a batch spec step of %d entries whose next rows could reach %d (cap %d, budget %d)", S, rows, spec_row_cap(),
        b.budget);
  return S;
}

uint64_t Model::Impl::launch_spec_batch(const SpecBatch& b) {
  dsk::l2pf_tune_tick();  // DSGB10_L2PF=@FILE
  spec_batch_check(b, true);
  const uint64_t n = n_steps;
  if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);
  ops::StepIn& in = in_h[n % ops::kInSlots];
  int R = 0, pos_last = 0;
  for (int k = 0; k < b.n; ++k) {  // contiguous rows per entry on, in entry order
    if (!b.on[k]) continue;
    const int nr = b.verify && b.rows[k] > 1 ? b.rows[k] : 1;
    if (R + nr > spec_row_cap())
      die("model: batch spec host verify rows %d exceed cap %d", R + nr, spec_row_cap());
    for (int j = 0; j < nr; ++j) {
      in.tokens[R] = (b.verify && b.rows[k] > 1) ? b.rtok[k][j] : b.token[k];
      in.pos[R] = b.pos0[k] + j;
      in.slot[R] = unit_of[b.slot[k]];
      in.sess[R] = k;
      pos_last = std::max(pos_last, in.pos[R]);
      ++R;
    }
  }
  for (int r = R; r < kMaxRows; ++r) {  // replicate last real row (matching wide-bucket padding)
    in.tokens[r] = in.tokens[R - 1];
    in.pos[r] = in.pos[R - 1], in.slot[r] = in.slot[R - 1], in.sess[r] = in.sess[R - 1];
  }
  for (int k = 0; k < ops::kMaxSess; ++k) in.samp[k] = samp_of(b.sp[std::min(k, b.n - 1)]);
  in.rows = R;
  in.nsess = b.n;
  in.step = (uint32_t)n;
  spec_fill_batch(in, b.verify ? ops::kSpecHostVerify : ops::kSpecGiven, b);
  if (store) {
    if (late.on) die("model: a step waits for its tokens");
    const uint64_t seq[2] = {e_seq + 1, e_seq + 2};
    e_seq += 2;
    in.e_wait[0] = seq[0], in.e_wait[1] = seq[1];
    if (n) wait_done(n - 1);  // the previous step has read the Engram buffers
    engram_rows(R, in.tokens, in.pos, in.slot, seq, ops::spec_body_rows(R));
  }
  const cudaGraphExec_t e = spec_batch_graph(scan_ctx(pos_last));
  const int slot = (int)(n % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  CUDA_CHECK(cudaGraphLaunch(e, st));
  CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
  n_steps = n + 1;
  return n;
}

uint64_t Model::Impl::launch_verify_batch(const SpecBatch& b) {
  dsk::l2pf_tune_tick();  // DSGB10_L2PF=@FILE
  spec_batch_check(b, false);
  if (b.pos_bound < 0) die("model: launch_verify_batch(%d)", b.pos_bound);
  const uint64_t n = n_steps;
  if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);
  ops::StepIn& in = in_h[n % ops::kInSlots];
  int slot0 = 0;
  for (int k = 0; k < b.n; ++k)
    if (b.on[k]) {
      slot0 = unit_of[b.slot[k]];
      break;
    }
  for (int r = 0; r < kMaxRows; ++r) in.tokens[r] = 0, in.pos[r] = 0, in.slot[r] = slot0, in.sess[r] = 0;  // the device's
  for (int k = 0; k < ops::kMaxSess; ++k) in.samp[k] = samp_of(b.sp[std::min(k, b.n - 1)]);
  in.rows = 1;  // the device's
  in.nsess = b.n;
  in.step = (uint32_t)n;
  spec_fill_batch(in, ops::kSpecVerify, b);
  if (store) {
    if (late.on) die("model: two steps wait for their tokens");
    const uint64_t seq[2] = {e_seq + 1, e_seq + 2};
    e_seq += 2;
    in.e_wait[0] = seq[0], in.e_wait[1] = seq[1];
    late.on = true, late.any = true, late.batch = true;
    late.pos0 = -1, late.R = 0, late.seq[0] = seq[0], late.seq[1] = seq[1];
  }
  // copy drafts: a step that carries a copy window runs the copy step graph (DSGB10_EXACT_SOLO), every other the batch step graph
  const cudaGraphExec_t e = spec_batch_graph(scan_ctx(std::min(b.pos_bound, opt.max_ctx - 1)), in.copy_on != 0);
  const int slot = (int)(n % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  CUDA_CHECK(cudaGraphLaunch(e, st));
  CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
  n_steps = n + 1;
  return n;
}

// ---- Model ------------------------------------------------------------------------------------------
const uint16_t* Model::mh_dump(uint64_t n) const {
  return d_->spec && d_->spec->mhd ? d_->spec->mhd + (size_t)(n % ops::kOutSlots) * kMaxSessRows * dspark::kMainK : nullptr;
}

void Model::bind_spec(dsw::WeightFile& wf, const dsw::WeightFile* draft) { d_->bind_spec(wf, draft); }
int Model::spec_batch_entries() const { return d_->spec ? d_->spec->bents : 0; }
int Model::spec_batch_rows() const { return detail::spec_row_cap(); }
bool Model::spec_copy() const { return d_->spec && d_->spec->copy; }
int Model::spec_layout(uint64_t n, const ops::SpecState* ss, ops::StepIn* d, int* ncopy) const {
  if (n >= d_->n_steps || n + ops::kInSlots < d_->n_steps) die("model: spec_layout of step %llu", (unsigned long long)n);
  std::memcpy(d, &d_->in_h[n % ops::kInSlots], sizeof(ops::StepIn));
  if (!d->sbatch || d->spec != ops::kSpecVerify) die("model: spec_layout of a step that is no batch verify step");
  int row0[ops::kMaxSess];
  return ops::spec_batch_layout(*d, ss, row0, ncopy);
}
const std::vector<int32_t>& Model::history(int slot) const {
  if (slot < 0 || slot >= d_->nslots) die("model: history of slot %d", slot);
  return d_->hist_of(d_->unit_of[slot]);
}
unsigned Model::spec_batch_mismatches() const {
  if (!d_->spec || !d_->spec->mism) return 0;
  unsigned n = 0;
  CUDA_CHECK(cudaMemcpy(&n, d_->spec->mism, sizeof n, cudaMemcpyDeviceToHost));
  return n;
}
uint64_t Model::launch_spec_batch(const SpecBatch& b) { return d_->launch_spec_batch(b); }
uint64_t Model::launch_verify_batch(const SpecBatch& b) { return d_->launch_verify_batch(b); }
void Model::spec_graphs() { d_->spec_graphs(); }
float Model::gpu_ms(uint64_t n) const {
  if (n >= d_->n_steps || n + ops::kOutSlots < d_->n_steps) die("model: gpu_ms of step %llu", (unsigned long long)n);
  const int slot = (int)(n % ops::kOutSlots);
  CUDA_CHECK(cudaEventSynchronize(d_->ev_end[slot]));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, d_->ev_beg[slot], d_->ev_end[slot]));
  return ms;
}
bool Model::spec() const { return d_->spec != nullptr; }
uint64_t Model::launch_spec(int R, int pos0, const int32_t* tokens, const Sampling& sp, const SpecCfg& c, bool verify) {
  return d_->launch_spec(R, pos0, tokens, sp, c, verify);
}
uint64_t Model::launch_verify(const Sampling& sp, const SpecCfg& c, int pos_bound) {
  return d_->launch_verify(sp, c, pos_bound);
}

}  // namespace model
