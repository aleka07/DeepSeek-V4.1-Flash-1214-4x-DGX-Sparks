// The step's sampling fused with its collective (ops.h sample). One block per row: the producer half
// reduces this rank's logits of the row to a RowCand, the consumer half picks the token from the
// ranks' RowCands in rank order, so every rank picks the same one.
//
// K3 TP=3 exact sampling contract: uneven vocab shards (43136 / 43136 / 43008, dense row stride
// vocab_n(rank)), centered binary32 weights w_i = expf((l_i - M) * invT), outward-rounded
// single-exchange boundary certificate with formulaic TP=3 addition-tree depth (kDepthOrd=82,
// kDepthCert=83, gated on verified CUDA 13.0 sm_121a expf envelope), exact 192-bit integer top-k /
// uniform-CDF arithmetic, and conditional full-vocab exact recovery (sample_recover.cu) via lgath
// so zero kSampApprox rows are ever published.
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "attn/launch.h"
#include "comm/ring_dev.cuh"
#include "common/check.h"
#include "model/ops.h"
#include "model/sample_common.cuh"
#include "model/sample_exact.cuh"

namespace model::ops {
namespace {

using detail::better;
using detail::block_argmax;
using detail::block_max;
using detail::block_sum;
using detail::finalize_sample;
using detail::gumbel;
using detail::kSampThreads;
using detail::kSampVec;
using detail::mix64;
using detail::unit;

// Addition-tree depth for Z_hat reduction:
//   4 * ceil(kSampVec / kSampThreads) per-thread accumulators + 5 warp shuffles +
//   (kSampThreads/32 - 1) warp sums + (kRanks - 1) rank sums.
constexpr int kChunksPerThread = (kSampVec + kSampThreads - 1) / kSampThreads;
constexpr int kDepthOrd = 4 * kChunksPerThread + 5 + (kSampThreads / 32 - 1) + (kRanks - 1);
constexpr int kDepthCert = kDepthOrd + 1;  // +1 for outer scaling / tail combine in certified Mode 2
static_assert(kRanks != 3 || (kDepthOrd == 82 && kDepthCert == 83), "K3 partition_bounds depth");
static_assert(kRanks != 4 || (kDepthOrd == 71 && kDepthCert == 72), "TP4 partition_bounds depth");
static_assert(kRanks != 8 || (kDepthOrd == 59 && kDepthCert == 60), "TP8 partition_bounds depth");

// Exhaustively verified sm_121a nonpositive binary32 expf envelope (eps = 2^-20, eta = 2^-126) holds on CUDA 13.0.
// On other toolkits, skip the fast-path partition_bounds certificate and escalate truncated rows to exact 192-bit recovery.
#if defined(CUDART_VERSION)
constexpr bool kVerifiedExpfToolkit = (CUDART_VERSION == 13000);
#else
constexpr bool kVerifiedExpfToolkit = false;
#endif

struct RowCand {   // one rank's view of one row
  float m;         // max logit
  int32_t mi;      // its lowest id
  float z;         // sum of exp((l - m) / T') over the rank's logits (T' = T, or 1 when greedy)
  float gv;        // Gumbel winner: l / T + g
  int32_t gi;
  float gl;        // its logit
  float t;         // every logit left out of the candidates is <= t (-inf: none)
  int32_t n;       // candidates
  float v[kCand];  // their logits, descending (ties: ascending id)
  int32_t id[kCand];
  float dl;        // c1fast: the logit of row b + 1's draft when this rank holds its id (-inf: not here)
  float tlo;       // certified top-p: lower-bound pruned tail sum exp (scaled to M_lo)
  float thi;       // certified top-p: upper-bound pruned tail sum exp (scaled to M_lo)
  float tu;        // certified top-p: max pruned upper bound
};
static_assert(sizeof(RowCand) % 16 == 0, "RowCand");
struct CompactCand {  // compact per-row exchange when no row in the step needs candidates (!any_cand)
  float m;
  int32_t mi;
  float z;
  float gv;
  int32_t gi;
  float gl;
  float dl;
  int32_t pad_;
};
static_assert(sizeof(CompactCand) == 32, "CompactCand");
constexpr int kHdr = 16;  // rank 0's control word, padded
template <int RB>
constexpr uint32_t kBytes = kHdr + RB * sizeof(RowCand);
constexpr int kChunks = sizeof(RowCand) / 16;
constexpr int kCompactChunks = sizeof(CompactCand) / 16;

__device__ __forceinline__ void wait_prev() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

// Candidate bins: a logit l falls in bin floor((m - l) * 4) when that is in [0, 256).
// Rejects nonfinite inputs and negative differences (e.g. +INFINITY -> INT_MIN).
__device__ __forceinline__ int bin_of(float m, float l) {
  if (!isfinite(m) || !isfinite(l)) return 256;
  const float d = (m - l) * 4.f;
  if (!(d >= 0.f && d < 256.f)) return 256;
  return (int)d;
}

// Outward-rounded partition-sum bounds [Z_min, Z_max] for verified sm_121a expf contract
// (eps = 2^-20, eta = 2^-126, K = 1 + 90*2^-23, beta = 2^-46, depth d).
__device__ __forceinline__ void partition_bounds(float Z_hat, int depth, float& Z_min, float& Z_max) {
  constexpr float kU = 0x1p-24f;
  constexpr float kK = 1.0f + 90.0f * 0x1p-23f;  // exact binary32
  constexpr float kBeta = 0x1p-46f;
  constexpr float kEta = 0x1p-126f;
  const float B = __fmul_ru((float)kVocab, kBeta);
  const float A = __fmul_ru((float)(8 * kVocab), kEta);
  const float du = __fmul_ru((float)depth, kU);
  const float gamma_d = __fdiv_ru(du, __fsub_rd(1.0f, du));
  const float one_plus_gd = __fadd_ru(1.0f, gamma_d);
  const float one_minus_gd = __fsub_rd(1.0f, gamma_d);
  const float lo_num = __fsub_rd(__fdiv_rd(__fsub_rd(Z_hat, A), one_plus_gd), B);
  const float hi_num = __fadd_ru(__fdiv_ru(__fadd_ru(Z_hat, A), one_minus_gd), B);
  Z_min = fmaxf(0.0f, __fdiv_rd(lo_num, kK));
  Z_max = fminf((float)kVocab, __fmul_ru(kK, hi_num));
}

// Outward-rounded single-exchange top-p nucleus size certification over sorted candidates uv[0..K-1].
// Returns unique certified keep in [1..exact_cnt], or -1 if the boundary is ambiguous and must escalate.
__device__ __forceinline__ int certified_prefix_keep(const float* uv, int K, int exact_cnt, float M, float invT,
                                                     float top_p, float Z_min, float Z_max, bool pre_ok) {
  if (!pre_ok || !isfinite(Z_min) || !isfinite(Z_max)) return -1;
  const float p_Zmin_lo = __fmul_rd(top_p, Z_min);
  const float p_Zmax_hi = __fmul_ru(top_p, Z_max);
  float L_cum = 0.f, U_cum = 0.f;
  for (int i = 0; i < K; ++i) {
    const float w_i = expf((uv[i] - M) * invT);
    const float U_prev = U_cum;
    L_cum = __fadd_rd(L_cum, w_i);
    U_cum = __fadd_ru(U_cum, w_i);
    if (L_cum >= p_Zmax_hi) {
      return (i == 0 || U_prev < p_Zmin_lo) && (i + 1 <= exact_cnt) ? (i + 1) : -1;
    }
  }
  return -1;
}

template <int RB>
constexpr int sample_grid() { return RB < 16 ? RB : 16; }

template <int RB>
__global__ void __launch_bounds__(kSampThreads) k_sample(comm::DevChannel ch, const float* logits, int vocab0,
                                                         const StepIn* in, const uint32_t* ctl, SampleOut* outs,
                                                         int32_t* fb, uint32_t* counter, SpecState* ss, float relax,
                                                         float lpmin, CertSample cert, ExactSample exact) {
  __shared__ float sv[32];
  __shared__ int si[32];
  __shared__ int hist[257];
  __shared__ int s_n, s_b;
  __shared__ float s_gl;
  __shared__ float cv[kCand];
  __shared__ int ci[kCand];
  constexpr int G = sample_grid<RB>(), PER = RB / G;
  __shared__ __align__(16) RowCand all[PER][kRanks];
  __shared__ float uv[kRanks * kCand];
  __shared__ int ui[kRanks * kCand];
  __shared__ uint32_t s_ctl;

  wait_prev();
  const int t = threadIdx.x;
  const int R = in->rows;
  const int vlen = vocab_n(ch.rank);
  const int nvec = vlen / 4;
  const bool cert_on = cert.active != nullptr && (*cert.active != 0u);
  const bool exact_armed = exact.mask != nullptr && exact.has_hexact;
  // Reset exact recovery bitmap before the post_grid/wait_all/finish_grid full-grid barrier.
  if (blockIdx.x == 0 && t == 0 && exact.mask) *exact.mask = 0ull;
  // Check whether any active row needs candidate lists (same on all ranks).
  bool any_cand = false;
  for (int r = 0; r < R; ++r) {
    const StepSamp sp0 = in->samp[min(max(in->sess[r], 0), kMaxSess - 1)];
    const int tk0 = sp0.top_k > 0 ? (sp0.top_k & (kSampGumbel - 1)) : 0;
    const bool tr0 = (sp0.temperature > 0.f) && (tk0 > 0 || sp0.top_p < 1.f);
    if (tr0 || sp0.n_top > 0) {
      any_cand = true;
      break;
    }
  }
  const uint64_t s = comm::next_seq(ch);
  uint8_t* sb = comm::send_buf(ch, s);
  if (blockIdx.x == 0 && t == 0) {
    const uint32_t c = ch.rank == 0 ? *reinterpret_cast<const volatile uint32_t*>(ctl) : 0u;
    *reinterpret_cast<uint4*>(sb) = make_uint4(c, 0, 0, 0);
  }
#define ROW_PARAMS                                                                                              \
  const StepSamp sp = in->samp[min(max(b < R ? in->sess[b] : 0, 0), kMaxSess - 1)];                             \
  const float T = sp.temperature;                                                                               \
  const bool greedy = !(T > 0.f);                                                                               \
  const float invT = greedy ? 1.f : 1.f / T;                                                                    \
  const int raw_top_k = sp.top_k > 0 ? (sp.top_k & (kSampGumbel - 1)) : 0;                                      \
  const int top_k = raw_top_k >= kVocab ? 0 : raw_top_k;                                                        \
  const bool gum = !greedy && sp.top_k > 0 && (sp.top_k & kSampGumbel) != 0;                                    \
  const bool trunc = !greedy && (top_k > 0 || sp.top_p < 1.f);                                                  \
  const int n_top = min(max(sp.n_top, 0), kTopLogprobs);                                                        \
  const bool cand = trunc || n_top > 0;                                                                         \
  const int pos = in->pos[b];                                                                                   \
  const bool cert_mode2 = cert_on && !greedy && trunc && gum && top_k == 0;                                     \
  (void)n_top, (void)cand, (void)pos, (void)trunc, (void)gum, (void)top_k, (void)cert_mode2;
  for (int j = 0; j < PER; ++j) {
    const int b = blockIdx.x + j * G;
    ROW_PARAMS
    RowCand* mine = any_cand ? (reinterpret_cast<RowCand*>(sb + kHdr) + b) : nullptr;
    CompactCand* cmine = !any_cand ? (reinterpret_cast<CompactCand*>(sb + kHdr) + b) : nullptr;
    if (b < R) {
      const float4* l4 = reinterpret_cast<const float4*>(logits + (size_t)b * vlen);
      float m = -INFINITY;
      int mi = INT_MAX;
      uint32_t bad_local = 0;
      uint32_t range_local = 0;
      for (int i = t; i < nvec; i += kSampThreads) {
        if (cert_on && cert.mask[i >> 2] == 0) continue;
        const float4 q = l4[i];
        const float e[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          if (!isfinite(e[c]))
            bad_local = 1u;
          else {
            if (fabsf(e[c]) > 1e15f) range_local = 1u;
            if (e[c] > m) m = e[c], mi = vocab0 + 4 * i + c;
          }
        }
      }
      const bool row_bad = __syncthreads_or(bad_local) != 0;
      const bool range_unsafe = (__syncthreads_or(range_local) != 0) ||
                                (!greedy && (!isfinite(invT) || !(invT >= 1e-15f && invT <= 1e15f)));
      block_argmax(m, mi, sv, si);

      float tcut = -INFINITY;
      int nc = 0;
      if (cand && !row_bad) {
        for (int k = t; k < 257; k += kSampThreads) hist[k] = 0;
        if (t == 0) s_n = 0;
        __syncthreads();
        for (int i0 = 0; i0 < nvec; i0 += kSampThreads) {  // whole warps in step (__match_any_sync)
          const int i = i0 + t;
          const bool active_i = i < nvec && (!cert_on || cert.mask[i >> 2] != 0);
          const float4 q = active_i ? l4[i] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
          const float e[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            const int k = (active_i && isfinite(e[c])) ? bin_of(m, e[c]) : 256;
            const unsigned peers = __match_any_sync(0xffffffffu, k);
            if (k < 256 && (t & 31) == __ffs(peers) - 1) atomicAdd(&hist[k], __popc(peers));
          }
        }
        __syncthreads();
        if (t == 0) {
          int cum = 0, last = -1;
          for (int k = 0; k < 256 && cum + hist[k] <= kCand; ++k) cum += hist[k], last = k;
          s_b = last;
        }
        __syncthreads();
        const int last = s_b;
        float ex = -INFINITY;
        for (int i = t; i < nvec; i += kSampThreads) {
          if (cert_on && cert.mask[i >> 2] == 0) continue;
          const float4 q = l4[i];
          const float e[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            if (!isfinite(e[c])) continue;
            if (bin_of(m, e[c]) <= last) {
              const int k = atomicAdd(&s_n, 1);
              cv[k] = e[c];
              ci[k] = vocab0 + 4 * i + c;
            } else {
              ex = fmaxf(ex, e[c]);
            }
          }
        }
        tcut = block_max(ex, sv);
        if (range_unsafe) tcut = INFINITY;
        nc = s_n;
        if (t < nc) {
          const float v = cv[t];
          const int id = ci[t];
          int rk = 0;
          for (int k = 0; k < nc; ++k) rk += better(cv[k], ci[k], v, id);
          mine->v[rk] = v;
          mine->id[rk] = id;
        }
      } else if (cand && range_unsafe) {
        tcut = INFINITY;
      }

      float z = 1.f, gv = -INFINITY, gl = 0.f;
      float tlo = 0.f, thi = 0.f, tu = -INFINITY;
      int gi = INT_MAX;
      const bool need_gum = !greedy && !row_bad && (!trunc || (nc == 0 && !exact_armed));
      const bool need_z = !row_bad && (!greedy || n_top > 0 || relax > 0.f);
      if (need_z || need_gum || (cert_mode2 && !row_bad)) {
        z = 0.f;
        const uint64_t base = mix64(sp.seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull);
        const float4* c4 = cert_mode2 ? reinterpret_cast<const float4*>(cert.clog + (size_t)b * vlen) : nullptr;
        const float* B_use = (cert.B4 && R <= cert.fp4_max_r) ? cert.B4 : cert.B;
        const float4* b4 = cert_mode2 ? reinterpret_cast<const float4*>(B_use) : nullptr;
        const float xn_b = cert_mode2 ? cert.xn[b] : 0.f;
        const float M_lo = cert_mode2 ? cert.gcand[b].v : 0.f;
        for (int i = t; i < nvec; i += kSampThreads) {
          const bool pruned = cert_on && cert.mask[i >> 2] == 0;
          if (!pruned) {
            const float4 q = l4[i];
            const float e[4] = {q.x, q.y, q.z, q.w};
            if (need_z) {
#pragma unroll
              for (int c = 0; c < 4; ++c) z += expf((e[c] - m) * invT);
            }
            if (need_gum) {
#pragma unroll
              for (int c = 0; c < 4; ++c) {
                const int id = vocab0 + 4 * i + c;
                const float g = e[c] * invT + gumbel(mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull));
                if (better(g, id, gv, gi)) gv = g, gi = id, gl = e[c];
              }
            }
          } else if (cert_mode2) {
            const float4 cv4 = c4[i], bv4 = b4[i];
            const float cv_[4] = {cv4.x, cv4.y, cv4.z, cv4.w};
            const float bv_[4] = {bv4.x, bv4.y, bv4.z, bv4.w};
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              const float err = xn_b * bv_[c] + 1e-3f;
              const float lo = cv_[c] - err;
              const float hi = cv_[c] + err;
              tlo += expf((lo - M_lo) * invT);
              thi += expf((hi - M_lo) * invT);
              tu = fmaxf(tu, hi);
            }
          }
        }
        if (need_z) z = block_sum(z, sv);
        if (need_gum) {
          const int my = gi;
          const float myl = gl;
          if (t == 0) s_gl = 0.f;
          block_argmax(gv, gi, sv, si);
          if (gi != INT_MAX && my == gi) s_gl = myl;
        }
        if (cert_mode2) {
          tlo = block_sum(tlo, sv);
          thi = block_sum(thi, sv);
          tu = block_max(tu, sv);
        }
      }
      __syncthreads();
      if (t == 0) {
        float dl = -INFINITY;
        if (relax > 0.f && greedy && ss && in->spec == kSpecVerify && !in->sbatch && b + 1 < R) {
          const int d = in->tokens[b + 1];
          if (d >= vocab0 && d < vocab0 + vlen) dl = logits[(size_t)b * vlen + (d - vocab0)];
        }
        const float z_pub = row_bad ? -1.f : z;
        const bool gum_unsafe =
            need_gum && !trunc && (range_unsafe || !isfinite(gv) || gi < 0 || gi >= kVocab || fabsf(m) > 1e6f);
        const float gv_pub = gum_unsafe ? -INFINITY : gv;
        const int32_t gi_pub = gum_unsafe ? INT_MAX : gi;
        if (any_cand) {
          mine->dl = dl;
          mine->tlo = tlo, mine->thi = thi, mine->tu = tu;
          mine->m = m, mine->mi = mi, mine->z = z_pub;
          mine->gv = gv_pub, mine->gi = gi_pub, mine->gl = (need_gum && !gum_unsafe) ? s_gl : 0.f;
          mine->t = tcut, mine->n = nc;
        } else {
          cmine->m = m, cmine->mi = mi, cmine->z = z_pub;
          cmine->gv = gv_pub, cmine->gi = gi_pub, cmine->gl = (need_gum && !gum_unsafe) ? s_gl : 0.f;
          cmine->dl = dl, cmine->pad_ = row_bad ? 1 : 0;
        }
      }
    }
    if (PER > 1) __syncthreads();
  }
  const uint32_t post_bytes = kHdr + (uint32_t)R * (any_cand ? (uint32_t)sizeof(RowCand) : (uint32_t)sizeof(CompactCand));
  comm::post_grid(ch, s, post_bytes);
  comm::wait_all(ch, s);
  for (int j = 0; j < PER; ++j) {
    const int b = blockIdx.x + j * G;
    if (b < R) {
      if (any_cand) {
        for (int k = t; k < kRanks * kChunks; k += kSampThreads) {
          const int r = k / kChunks, c = k % kChunks;
          reinterpret_cast<uint4*>(&all[j][r])[c] =
              comm::ld_cv16(comm::src(ch, s, r) + kHdr + (size_t)b * sizeof(RowCand) + 16 * c);
        }
      } else if (t < kRanks * kCompactChunks) {
        const int r = t / kCompactChunks, c = t % kCompactChunks;
        const uint4 u = comm::ld_cv16(comm::src(ch, s, r) + kHdr + (size_t)b * sizeof(CompactCand) + 16 * c);
        if (c == 0) {
          reinterpret_cast<uint4*>(&all[j][r])[0] = u;
        } else {
          all[j][r].gi = (int32_t)u.x;
          all[j][r].gl = __uint_as_float(u.y);
          all[j][r].dl = __uint_as_float(u.z);
          all[j][r].t = -INFINITY;
          all[j][r].n = 0;
          all[j][r].tlo = 0.f, all[j][r].thi = 0.f, all[j][r].tu = -INFINITY;
        }
      }
    }
  }
  if (t == 0) s_ctl = comm::ld_cv16(comm::src(ch, s, 0)).x;
  comm::finish_grid(ch, s);

  SampleOut& o = outs[in->step % kOutSlots];
  for (int j = 0; j < PER; ++j) {
    const int b = blockIdx.x + j * G;
    ROW_PARAMS
    const RowCand* all_ = all[j];
    if (b < R) {
      int nu = 0;
      float tx = -INFINITY;
      if (cand) {
        int off[kRanks + 1];
        off[0] = 0;
        for (int r = 0; r < kRanks; ++r) off[r + 1] = off[r] + all_[r].n, tx = fmaxf(tx, all_[r].t);
        nu = off[kRanks];
        if (t < nu) {
          int r = 0;
          while (t >= off[r + 1]) ++r;
          const float v = all_[r].v[t - off[r]];
          const int id = all_[r].id[t - off[r]];
          int rk = 0;
          for (int q = 0; q < kRanks; ++q)
            for (int k = 0; k < all_[q].n; ++k) rk += better(all_[q].v[k], all_[q].id[k], v, id);
          uv[rk] = v;
          ui[rk] = id;
        }
        __syncthreads();
      }
      if (t == 0) {
        float M = -INFINITY;
        int Mi = INT_MAX;
        for (int r = 0; r < kRanks; ++r)
          if (better(all_[r].m, all_[r].mi, M, Mi)) M = all_[r].m, Mi = all_[r].mi;
        float Z = 0.f;
        bool num_bad = !isfinite(M) || (!greedy && (!isfinite(invT) || !(invT > 0.f)));
        for (int r = 0; r < kRanks; ++r) {
          if (all_[r].z < 0.f || !isfinite(all_[r].z))
            num_bad = true;
          else if (all_[r].z > 0.f)
            Z += all_[r].z * expf((all_[r].m - M) * invT);
        }
        if (!isfinite(Z) || !(Z > 0.f)) num_bad = true;
        const float log_z_rel = num_bad ? 0.f : (Z < 2.f ? log1pf(fmaxf(0.f, Z - 1.f)) : logf(Z));
        int tok = Mi;
        float val = M, lp = -log_z_rel;
        uint32_t fl = num_bad ? kSampNumerical : 0u;
        bool row_need_exact = false;

        if (!greedy && (!trunc || nu == 0)) {
          if (trunc) {
            if (cert_mode2) {
              if (cert.fb_flag) atomicOr(cert.fb_flag, 1u);
            } else if (!num_bad && exact_armed) {
              row_need_exact = true;
            } else {
              fl |= kSampApprox;
            }
          }
          if (!row_need_exact) {
            float g = -INFINITY, gl = 0.f;
            int gi = INT_MAX;
            bool any_gum_unsafe = false;
            for (int r = 0; r < kRanks; ++r) {
              if (all_[r].gi == INT_MAX && !isfinite(all_[r].gv)) any_gum_unsafe = true;
              if (better(all_[r].gv, all_[r].gi, g, gi)) g = all_[r].gv, gi = all_[r].gi, gl = all_[r].gl;
            }
            if (any_gum_unsafe || !isfinite(g) || gi < 0 || gi >= kVocab) {
              if (!num_bad && !cert_on && exact_armed) {
                row_need_exact = true;
              } else if (!num_bad && cert_on && cert.fb_flag) {
                atomicOr(cert.fb_flag, 1u);
              } else {
                num_bad = true;
                fl |= kSampNumerical;
              }
            } else {
              tok = gi, val = g, lp = (gl - M) * invT - log_z_rel;
            }
          }
        } else if (trunc) {
          int exact_cnt = 0;
          while (exact_cnt < nu && uv[exact_cnt] > tx) ++exact_cnt;
          int K = nu;
          if (top_k > 0 && top_k < K) K = top_k;
          bool exact_ok = !num_bad && (top_k == 0 || top_k <= exact_cnt) && (n_top <= exact_cnt);
          int keep = K;
          bool crossed = (sp.top_p >= 1.f);

          if (cert_mode2) {
            const float M_lo = cert.gcand[b].v;
            float tlo_s = 0.f, thi_s = 0.f, T_u = -INFINITY;
            for (int r = 0; r < kRanks; ++r) {
              tlo_s += all_[r].tlo;
              thi_s += all_[r].thi;
              T_u = fmaxf(T_u, all_[r].tu);
            }
            const bool m_ok = kVerifiedExpfToolkit && exact_ok && isfinite(M_lo) && (M_lo <= M) &&
                              isfinite(tlo_s) && isfinite(thi_s);
            const float sc = m_ok ? expf((M_lo - M) * invT) : INFINITY;
            float z_kept_lo = 0.f, z_kept_hi = 0.f, tail_lo = 0.f, tail_hi = 0.f, u0 = 0.f, u1 = 0.f;
            partition_bounds(Z, kDepthCert, z_kept_lo, z_kept_hi);
            partition_bounds(__fmul_rd(sc, tlo_s), kDepthCert, tail_lo, u0);
            partition_bounds(__fmul_ru(sc, thi_s), kDepthCert, u1, tail_hi);
            const float Z_min = fmaxf(1.0f, __fadd_rd(z_kept_lo, tail_lo));
            const float Z_max = fminf((float)kVocab, __fadd_ru(z_kept_hi, tail_hi));
            const bool tail_valid = (T_u == -INFINITY && tlo_s == 0.f && thi_s == 0.f) || isfinite(T_u);
            const int kf = certified_prefix_keep(uv, K, exact_cnt, M, invT, sp.top_p, Z_min, Z_max,
                                                 m_ok && tail_valid && (tx < INFINITY));
            if (kf > 0 && uv[kf - 1] > T_u) {
              keep = kf;
              crossed = true;
            } else {
              if (cert.fb_flag) atomicOr(cert.fb_flag, 1u);
              exact_ok = false;
              crossed = false;
            }
          } else if (top_k > 0) {
            if (exact_ok && sp.top_p < 1.f) {
              ExactSum192 Zk, cum;
              for (int i = 0; i < K; ++i) Zk.add_f32_unit(expf((uv[i] - M) * invT));
              crossed = false;
              for (int i = 0; i < K; ++i) {
                cum.add_f32_unit(expf((uv[i] - M) * invT));
                if (exact_ge(cum, sp.top_p, Zk)) {
                  keep = i + 1;
                  crossed = true;
                  break;
                }
              }
            }
          } else if (sp.top_p < 1.f) {
            float Z_min_raw = 0.f, Z_max = 0.f;
            partition_bounds(Z, kDepthOrd, Z_min_raw, Z_max);
            const int kf = certified_prefix_keep(uv, K, exact_cnt, M, invT, sp.top_p, fmaxf(1.0f, Z_min_raw), Z_max,
                                                 kVerifiedExpfToolkit && exact_ok && (tx < INFINITY));
            if (kf > 0) {
              keep = kf;
              crossed = true;
            } else {
              exact_ok = false;
              crossed = false;
            }
          }

          if (!exact_ok || !crossed || keep > exact_cnt) {
            if (!cert_mode2 && !cert_on && !num_bad && exact_armed) {
              row_need_exact = true;
            } else if (cert_on && !num_bad && cert.fb_flag) {
              atomicOr(cert.fb_flag, 1u);
            } else if (!num_bad) {
              fl |= kSampApprox;
            }
          }
          if (!row_need_exact) {
            int pick = keep > 0 ? keep - 1 : 0;
            if (gum) {
              const uint64_t base = mix64(sp.seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull);
              float bg = -INFINITY;
              int bid = INT_MAX;
              for (int i = 0; i < keep; ++i) {
                const float g = (uv[i] - M) * invT + gumbel(mix64(base + (uint64_t)ui[i] * 0xD1B54A32D192ED03ull));
                if (better(g, ui[i], bg, bid)) bg = g, bid = ui[i], pick = i;
              }
              if (!isfinite(bg) || bid < 0 || bid >= kVocab) {
                num_bad = true;
                fl |= kSampNumerical;
              }
            } else {
              ExactSum192 Z_nuc, acc;
              for (int i = 0; i < keep; ++i) Z_nuc.add_f32_unit(expf((uv[i] - M) * invT));
              const float u_rng = unit(mix64(mix64(sp.seed ^ 0x5851F42D4C957F2Dull) + (uint64_t)(uint32_t)pos));
              for (int i = 0; i < keep; ++i) {
                acc.add_f32_unit(expf((uv[i] - M) * invT));
                if (exact_gt(acc, u_rng, Z_nuc)) {
                  pick = i;
                  break;
                }
              }
            }
            tok = ui[pick], val = uv[pick], lp = (uv[pick] - M) * invT - log_z_rel;
          }
        }

        if (!trunc && n_top > 0 && !num_bad) {
          int exact_cnt = 0;
          while (exact_cnt < nu && uv[exact_cnt] > tx) ++exact_cnt;
          if (n_top > exact_cnt) {
            if (!cert_on && exact_armed) row_need_exact = true;
            else if (cert_on && cert.fb_flag) atomicOr(cert.fb_flag, 1u);
            else fl |= kSampApprox;
          }
        }

        // c1fast (DSGB10_RELAX, lossy, greedy one-session verify steps only)
        if (relax > 0.f && greedy && tok == Mi) {
          float D = -INFINITY;
          for (int r = 0; r < kRanks; ++r) D = fmaxf(D, all_[r].dl);
          if (D > -INFINITY && M - D <= relax && (D - M) * invT - log_z_rel >= lpmin) {
            const int d = in->tokens[b + 1];
            if (d != tok) tok = d, val = D, lp = (D - M) * invT - log_z_rel;
          }
        }

        if (num_bad || (!row_need_exact && (tok < 0 || tok >= kVocab))) {
          fl |= kSampNumerical;
          tok = 0;
          lp = 0.f;
        }
        o.row[b] = SampleRow{tok, lp, val, fl};
        fb[b] = tok;
        for (int i = 0; i < n_top; ++i) {
          o.top_id[b][i] = i < nu ? ui[i] : -1;
          o.top_lp[b][i] = i < nu ? ((uv[i] - M) * invT - log_z_rel) : -INFINITY;
        }
        if (row_need_exact) {
          atomicOr(reinterpret_cast<unsigned long long*>(exact.mask), 1ull << b);
        }
      }
    }
    if (PER > 1) __syncthreads();
  }
#undef ROW_PARAMS
  // the last block to finish publishes the step (or triggers h_fb / h_exact)
  __threadfence_system();
  __syncthreads();
  if (t == 0 && atomicAdd(counter, 1u) == gridDim.x - 1) {
    *counter = 0;
    __threadfence_system();
    if (cert.fb_flag) {
      const uint32_t raw_fb = atomicExch(cert.fb_flag, 0u);
      const uint32_t need_fb = cert_on ? raw_fb : 0u;
      if (cert.has_hfb) {
        const unsigned val = need_fb ? (cert.fb_switch ? (R <= kLowRows ? 1u : 2u) : 1u) : 0u;
        cudaGraphSetConditional(cert.h_fb, val);
      }
      if (need_fb) {
        if (exact.mask) *exact.mask = 0ull;
        if (exact.has_hexact) cudaGraphSetConditional(exact.h_exact, 0u);
        if (cert.stats) cert.stats[6] += 1u;
        return;
      }
    }
    if (exact_armed) {
      const uint64_t emask = *reinterpret_cast<volatile uint64_t*>(exact.mask);
      if (emask != 0ull) {
        if (exact.ctl_save) *exact.ctl_save = s_ctl;
        __threadfence();
        cudaGraphSetConditional(exact.h_exact, 1u);
        return;
      }
      cudaGraphSetConditional(exact.h_exact, 0u);
    }
    finalize_sample(in, s_ctl, outs, fb, ss);
  }
}

}  // namespace

void sample(const comm::DevChannel& ch, const float* logits, int vocab0, const StepIn* in, const uint32_t* ctl,
            SampleOut* outs, int32_t* fb, uint32_t* counter, cudaStream_t s, SpecState* ss, int max_rows,
            CertSample cert, ExactSample exact) {
  static const float lpmin = [] {
    const char* e = getenv("DSGB10_RELAX_P");
    return e && atof(e) > 0. ? (float)log(atof(e)) : -INFINITY;
  }();
  static const float relax = [] {
    const char* e = getenv("DSGB10_RELAX");
    float v = e ? (float)atof(e) : 0.f;
    if (!(v > 0.f) && lpmin > -INFINITY) v = INFINITY;
    if (v > 0.f)
      fprintf(stderr, "sample: DSGB10_RELAX=%g DSGB10_RELAX_P lp>=%g: greedy one-session drafts accepted near the max (lossy)\n",
              v, lpmin);
    return v;
  }();
  if (kBytes<kMaxRows> > ch.cap) die("sample: %u bytes exceed the channel's %u", kBytes<kMaxRows>, ch.cap);
  if (max_rows == kLowRows)
    attn::launch(k_sample<kLowRows>, dim3(kLowRows), dim3(kSampThreads), 0, s, true, ch, logits, vocab0, in, ctl, outs,
                 fb, counter, ss, relax, lpmin, cert, exact);
  else if (max_rows == kDecodeRows)
    attn::launch(k_sample<kDecodeRows>, dim3(kDecodeRows), dim3(kSampThreads), 0, s, true, ch, logits, vocab0, in, ctl,
                 outs, fb, counter, ss, relax, lpmin, cert, exact);
  else if (max_rows == kMaxRows)
    attn::launch(k_sample<kMaxRows>, dim3(sample_grid<kMaxRows>()), dim3(kSampThreads), 0, s, true, ch, logits, vocab0,
                 in, ctl, outs, fb, counter, ss, relax, lpmin, cert, exact);
  else
    die("sample: max_rows %d (%d, %d or %d)", max_rows, kLowRows, kDecodeRows, kMaxRows);
}

}  // namespace model::ops
