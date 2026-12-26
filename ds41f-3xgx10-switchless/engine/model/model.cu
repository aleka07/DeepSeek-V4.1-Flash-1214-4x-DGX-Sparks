// The TP=4 forward (model.h). Layer structure follows ref/inference/model.py (Block.forward with the
// single-pass mHC, Attention, Indexer, Compressor, MoE, Engram, ParallelHead); docs/engine.md has the
// per-step sequence and where each collective sits.
#include "model/model.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "attn/launch.h"
#include "model/impl.h"
#include "model/prefill.h"
#include "model/spec.h"
#include "model/state.h"
#include "model/spec_batch.h"

namespace model {

using namespace detail;

namespace {

// Bench only (Model::set_route_shift): row blockIdx.x's router logits [kExperts] rotated by
// shift * (row / group).
// DIAGNOSTICS (DSGB10_ROUTE_DUMP=FILE, rank 0): layer L's routed experts of every row into a ring by step,
// with the step's rows, slots and positions; the host appends each finished step to FILE (wait()).
__global__ void k_route_copy(const int* ridx, const ops::StepIn* in, int L, RouteRec* ring) {
  RouteRec& rr = ring[in->step % kRouteRing];
  const int R = in->rows < kMaxRows ? in->rows : kMaxRows;
  for (int i = threadIdx.x; i < R * kTopK; i += blockDim.x) rr.e[L][i / kTopK][i % kTopK] = (int16_t)ridx[i];
  if (L == 0 && threadIdx.x < kMaxRows) {
    rr.slot[threadIdx.x] = in->slot[threadIdx.x], rr.pos[threadIdx.x] = in->pos[threadIdx.x];
    if (threadIdx.x == 0) rr.R = R, rr.step = in->step;
  }
}

// DSGB10_GATE_SEP=1: a kernel that does nothing, launched without PDL between the router gate's GEMV and
// the MoE (model.cu ffn). At 2-4 rows the gate's 48 CTAs and moe_up's grid otherwise share the SMs while the gate
// streams its rows; with the gate ended first a tool step is 0.28 / 0.62 / 0.78 ms shorter at 2 / 3 / 4 rows.
__global__ void k_gate_sep(const float* gl, int* sink) {
  if (sink && gl[blockIdx.x * kExperts + threadIdx.x] > 3.0e38f) *sink = 1;
}

__global__ void route_rotate(float* gl, int shift, int group) {
  __shared__ float s[kExperts];
  float* g = gl + (size_t)blockIdx.x * kExperts;
  for (int i = threadIdx.x; i < kExperts; i += blockDim.x) s[i] = g[i];
  __syncthreads();
  for (int i = threadIdx.x; i < kExperts; i += blockDim.x) g[(i + shift * (blockIdx.x / group)) % kExperts] = s[i];
}

}  // namespace
// copy drafts (docs/copy.md): DSGB10_EXACT_SOLO=mask (bit i: the wide bucket ops::wide_bucket_rows(i)): the batch step graph
// gets a second body for each of those buckets, captured with DSGB10_NORM_EXACT / DSGB10_WIDE_EXACT in force
// (g_xbody), and a step takes it when all its rows are ONE entry's and it is wide (17+ rows): a copy step of a request
// that decodes alone (without copy drafts one entry never has more than kSessTok rows). Every other step (1..16
// rows, or two or more entries) runs the bodies and kernels of before, bit for bit; DSGB10_WIDE_EXACT then acts in the
// solo bodies only, and DSGB10_NORM_EXACT in the solo bodies and in steps of 9..16 rows (norm_nt). 0 / unset: no extra
// body, the two variables act as before.
namespace detail {
bool g_xbody = false;
bool g_ctail = false;
int exact_solo() {
  static const int v = [] {
    const char* e = getenv("DSGB10_EXACT_SOLO");
    const int m = e && *e ? atoi(e) & ((1 << ops::kNumWideBuckets) - 1) : 0;
    return m;
  }();
  return v;
}
}  // namespace detail
int gsample_mode() {
  static const int v = [] {
    const char* e = getenv("DSGB10_GSAMPLE");
    const int m = e && *e ? atoi(e) : 0;
    if (m < 0 || m > 2) die("DSGB10_GSAMPLE=%s: 0, 1 or 2", e);
    if (m) std::fprintf(stderr, "sample: DSGB10_GSAMPLE=%d: %s on the Gumbel path (top-p / top-k rows: Gumbel-max among the kept tokens)\n", m,
                        m == 1 ? "sampled requests without a client seed" : "every sampled request");
    return m;
  }();
  return v;
}
namespace {
ops::StepSamp samp_of(const Sampling& s) { return ops::StepSamp{s.seed, s.temperature, s.top_p, s.top_k, s.n_top}; }

// night (technique 5): at 9..16 rows the normed GEMVs' prologue (every CTA normalising all rows) made wq_b,
// wq_a+wkv and the gate run at 50-150 GB/s; one rmsnorm launch, then the plain r16 GEMVs, gives the same bits
// (test_kernels rows16 checks fused == unfused). DSGB10_FUSED16=1 restores the fused prologues.
// DSGB10_WIDE_SH=1: the wide step's shared expert (moe_prefill phase 2: its w1 + w3 SwiGLU GEMM and its
// w2 GEMM, 8.9 MB a layer) on the side stream sb from ffn_norm on, beside the gate GEMM (3 CTAs), router_topk (1 CTA) and
// the bucketing, which today run one after another with the shared expert (9 CTAs) between the router and the routed
// experts: ~225 us a layer before the routed experts start, with most SMs idle. It needs only the normed, quantised
// input, not the routes. The same kernels on the same inputs, so every output has the same bits.
bool wide_sh() {
  static const bool u = getenv("DSGB10_WIDE_SH") && atoi(getenv("DSGB10_WIDE_SH"));
  return u;
}

// DSGB10_WIDE_AR=1: a wide step's all-reduces move 1.31 MB (FFN, fp32) and 0.66 MB (attention, bf16) a
// rank; k_allreduce_hc_wide has every rank receive the other three's partials whole (3x the payload through its one
// 200G port: 250 and 150 us a call, 14 % of a 64-row step). comm::allreduce_bulk_* reduces each quarter on one rank and
// all-gathers the sums (1.5x the payload), then the separate kernels finish: the same sums in the same order and the
// same hc_post / hc_pre arithmetic (ops.h: allreduce_hc is bit-identical to this chain).
bool wide_ar() {
  static const bool u = getenv("DSGB10_WIDE_AR") && atoi(getenv("DSGB10_WIDE_AR"));
  return u;
}

// DSGB10_WIDE_AR=2: as 1, and the FFN's bulk all-reduce rounds each reduced quarter to bf16 on the rank
// that sums it, before the all-gather (comm::allreduce_bulk_f32_bf16): the all-gather carries half the bytes and the
// separate f32_to_bf16 kernel goes. The fp32 sums and the one rounding (__float2bfloat16_rn) are the same.
bool wide_ar2() {
  static const bool u = getenv("DSGB10_WIDE_AR") && atoi(getenv("DSGB10_WIDE_AR")) >= 2;
  return u;
}

// DSGB10_AR_BULK=F[,A] (needs DSGB10_WIDE_AR): rows from which the FFN (F) and the attention (A)
// all-reduce run as the bulk chain; unset: kDecodeRows + 1 for both (wide steps only, as before).
int ar_bulk_min(int attn) {
  static int m[3] = {0, kDecodeRows + 1, kDecodeRows + 1};
  if (!m[0]) {
    if (const char* e = getenv("DSGB10_AR_BULK")) {
      sscanf(e, "%d,%d", &m[1], &m[2]);
      for (int i = 1; i < 3; ++i) m[i] = m[i] < 2 ? 2 : m[i];
      fprintf(stderr, "wide_ar: bulk all-reduce chain from %d rows (FFN), %d rows (attention)\n", m[1], m[2]);
    }
    m[0] = 1;
  }
  return m[1 + attn];
}
// exact: DSGB10_WIDE_EXACT=bits runs parts of a wide step's body (17..64 rows) through the decode kernels in groups of
// kDecodeRows rows, each row computing what it computes in a 16-row step (the weights are read once per group):
// 1 wq_a + wkv and wq_b, 2 wo_a + wo_b, 4 the router gate, 8 the MoE, 16 the Engram's GEMV. 0 (default): the wide body.
// exact wide steps (docs/copy.md): bit 64 runs the families selected by bits 1..16 through the row-group kernels instead
// (dsk::gemv_fp8_rows, gemv_woa_rows, gemv_bf16_rows, moe_rows): the same bits, the weights read once for all the rows.
// 95 = the whole exact wide body, fast. DSGB10_WIDE_EXACT_GQ (0, 2, 4): moe_rows' groups a pass.
// copy drafts: with DSGB10_EXACT_SOLO (exact_solo(), below) only inside the solo bodies (g_xbody): every other step keeps
// the kernels of before.
bool batch_exact() {
  static const bool v = !getenv("DSGB10_BATCH_EXACT") || atoi(getenv("DSGB10_BATCH_EXACT")) != 0;
  return v;
}
int wide_exact() {
  static const int v = getenv("DSGB10_WIDE_EXACT") ? atoi(getenv("DSGB10_WIDE_EXACT")) : 0;
  return (!batch_exact() && exact_solo() && !g_xbody) ? 0 : v;
}
int down16_variant() {
  static const int variant = getenv("DSGB10_DOWN16") ? atoi(getenv("DSGB10_DOWN16")) : 2;
  return variant;
}

int wide_gq() {
  static const int v = getenv("DSGB10_WIDE_EXACT_GQ") ? atoi(getenv("DSGB10_WIDE_EXACT_GQ")) : 0;
  return v;
}
// exact wide: DSGB10_WIDE_EXACT_MT (1, 2): wo_b's row-group kernel's tiles of 8 weight rows per warp (the same bits; 2
// halves the activation reads per output: 64 rows of wo_b's input no longer fit L1)
int wide_mt() {
  static const int v = getenv("DSGB10_WIDE_EXACT_MT") ? atoi(getenv("DSGB10_WIDE_EXACT_MT")) : 1;
  return v == 2 ? 2 : 1;
}
// DSGB10_TARGET_MT2=bits (mask 227): geometry-specific mt=2 in Model::Impl::attention (all STACK:0, R<=32 guarded):
//   bit 1:   final wo_b (R=1..8, local copy of c8 with wk=16)
//   bit 2:   final fused q_norm + wq_b (R=2..8, local copy of c8k with wk=8)
//   bit 32:  unfused wq_b (R=9..16, gemv_fp8_r16_mt2, G=1 MT=2 wk=8)
//   bit 64:  wo_b (R=9..16, gemv_fp8_r16_mt2, G=1 MT=2 wk=16)
//   bit 128: exact-wide wq_b (R=17..32, gemv_fp8_rows G=2 MT=2 wk=8)
int target_mt2() {
  static const int v = getenv("DSGB10_TARGET_MT2") ? atoi(getenv("DSGB10_TARGET_MT2")) : 227;
  return v & 255;
}
// exact: DSGB10_NORM_EXACT=1: the separate RMSNorm launches of a 9..64-row step (attn_norm, q_norm, ffn_norm) add each
// row's squares in the order of the fused kernels a step of at most 8 rows runs (their thread count), so a row's normed
// input has the same bits in a step of any size. 0 / unset: D / 8 threads, as before (the 1/rms may differ in its last
// bit, which flips a bf16 rounding now and then: rows of a 9..16-row step are then not those of a 1..8-row step).
// Steps of 9..16 rows only, and wide steps when DSGB10_WIDE_EXACT is set: a plain wide step is not bit-equal whatever
// its norm, and the fused order costs it about 2 % (64 CTAs of 256 threads instead of 640).
int norm_nt(const dsk::GemvCfg& c, int R) {
  static const bool on = getenv("DSGB10_NORM_EXACT") && atoi(getenv("DSGB10_NORM_EXACT"));
  // copy drafts: a plain wide step keeps D / 8 (the solo bodies only); a 9..16-row step of several entries still takes
  // the fused order, or its rows differ from those of the same sessions alone (issue #18)
  if (!batch_exact() && exact_solo() && !g_xbody && R > kDecodeRows) return 0;
  return on && (R <= kDecodeRows || wide_exact()) ? 32 * c.wn * c.wk : 0;
}
// exact: DSGB10_R16_EXACT=bits runs parts of a 9..16-row step through the kernels of a step of at most 8 rows, in two
// groups (the weights are read once per group): 1 wq_a + wkv and wq_b, 2 wo_a + wo_b, 4 the router gate, 8 the MoE,
// 16 the Engram's GEMV, 32 the head. 0 (default): the 16-row kernels.
int r16_exact() {
  static const int v = getenv("DSGB10_R16_EXACT") ? atoi(getenv("DSGB10_R16_EXACT")) : 0;
  return v;
}
// exact: DSGB10_OEA's re-routing never touches a step of one session's rows (copy steps); DSGB10_OEA_SOLO=1: it does,
// as before (any step of MINROWS rows).
bool oea_solo() {
  static const bool v = getenv("DSGB10_OEA_SOLO") && atoi(getenv("DSGB10_OEA_SOLO"));
  return v;
}

bool unfused16() {
  static const bool u = !(getenv("DSGB10_FUSED16") && atoi(getenv("DSGB10_FUSED16")));
  return u;
}

}  // namespace

Model::Impl::Impl(int r, const Options& op) : rank(r), opt(op) {
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  // the side streams' few small kernels go ahead of the main stream's queued GEMV CTAs, or they wait
  // for whole GEMVs to drain (and their results, e.g. the mixes, end up on the critical path)
  int pri_lo = 0, pri_hi = 0;
  CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&pri_lo, &pri_hi));
  CUDA_CHECK(cudaStreamCreateWithPriority(&sa, cudaStreamNonBlocking, pri_hi));
  CUDA_CHECK(cudaStreamCreateWithPriority(&sb, cudaStreamNonBlocking, pri_hi));
  if (opt.l2pf) {
    CUDA_CHECK(cudaStreamCreateWithPriority(&sc, cudaStreamNonBlocking, pri_hi));
    l2s = dalloc<dsk::L2pfState>(1);
    dsk::l2pf_tune_env(rank);  // DSGB10_L2PF
  }
  CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
  for (auto& e : ev_join) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  c8k.tiled = c8.tiled = true;
  const int R = kMaxRows;
  if (opt.slots < 1 || opt.slots > kMaxSlots) die("model: %d session slots (1..%d)", opt.slots, kMaxSlots);
  nslots = opt.slots;
  // big slots (Options::big_slots): kUnitMul units each, the small ones one unit of max_ctx / kUnitMul
  const int nbig = opt.big_slots > 0 && opt.big_slots < nslots ? opt.big_slots : nslots;
  const int mul = opt.kv_blocks || nbig < nslots ? kUnitMul : 1;
  if (mul > 1 && opt.max_ctx % (2 * kUnitMul)) die("model: --max-ctx %d with big slots: a multiple of %d", opt.max_ctx, 2 * kUnitMul);
  const int unit_ctx = opt.max_ctx / mul;
  nunits = 0;
  for (int s = 0; s < nslots; ++s) {
    unit_of[s] = nunits;
    slot_ctx_[s] = s < nbig ? opt.max_ctx : unit_ctx;
    nunits += s < nbig ? mul : 1;
  }
  if (opt.kv_blocks) {
    if (opt.big_slots || opt.kv_blocks < std::max(nslots, kUnitMul) || opt.kv_blocks > kMaxUnits)
      die("model: invalid shared KV block geometry");
    nunits = opt.kv_blocks;
    for (int s = 0; s < nslots; ++s) unit_of[s] = s, slot_ctx_[s] = unit_ctx;
    if (!rank) std::printf("model: %d dynamic KV blocks of %d tokens for %d slots, max %d per session\n",
                           nunits, unit_ctx, nslots, opt.max_ctx);
  }
  if (nunits > kMaxUnits) die("model: %d session units (at most %d)", nunits, kMaxUnits);
  // per-layer window rings, and the kv sources' caches, keys and carries: one of each per unit
  for (int L = 0; L < kLayers; ++L) {
    ring_kv0[L] = dalloc<uint8_t>(nunits * kRingKvBytes);
    ring_sc0[L] = dalloc<uint8_t>(nunits * kRingScBytes);
  }
  for (int L : {2, 8, 14, 20}) {
    KvSrc& k = kvs0[kv_slot(L)];
    k.cap = unit_ctx / ratio_of(L) + 64;  // a big slot: kUnitMul of these end to end (>= max_ctx / ratio + 64)
    k.ckv = dalloc<uint8_t>(nunits * k.ckv_stride());
    k.csc = dalloc<uint8_t>(nunits * k.csc_stride());
    k.ik = dalloc<uint8_t>(nunits * k.ik_stride());
    k.iksc = dalloc<uint8_t>(nunits * k.iksc_stride());
    k.carry_kv = dalloc<float>(nunits * KvSrc::kCarryStride);
    k.carry_sc = dalloc<float>(nunits * KvSrc::kCarryStride);
  }
  if (rank == 0 && !opt.kv_blocks && nunits != nslots)
    std::printf("model: %d session slots, %d of %d positions and %d of %d (%d units)\n", nslots, nbig, opt.max_ctx,
                nslots - nbig, unit_ctx, nunits);
  use_slot(0);
  if (const char* e = getenv("DSGB10_GATE_SEP")) {
    if (std::sscanf(e, "%d,%d,%d", &gate_sep, &gate_sep_lo, &gate_sep_hi) < 1 || gate_sep < 0 || gate_sep > 1)
      die("model: DSGB10_GATE_SEP=%s (MODE[,LO,HI], MODE 0 or 1)", e);
    if (rank == 0 && gate_sep) std::printf("model: DSGB10_GATE_SEP=%d in steps of %d..%d rows\n", gate_sep, gate_sep_lo, gate_sep_hi);
  }
  if (const char* e = getenv("DSGB10_EXT_ROUTE")) {
    int lo = 0, hi = 0, pdl = 0;
    const int n = std::sscanf(e, "%d,%d,%d", &lo, &hi, &pdl);
    if (n == 1 && lo == 0) {
      ext_route_lo = 1 << 30, ext_route_hi = 0, ext_route_pdl = 0;
    } else if (n >= 2) {
      ext_route_lo = lo, ext_route_hi = hi, ext_route_pdl = n >= 3 ? pdl : 0;
    } else {
      die("model: DSGB10_EXT_ROUTE=%s (0 or LO,HI[,PDL])", e);
    }
    if (rank == 0)
      std::printf("model: DSGB10_EXT_ROUTE=%d..%d (pdl=%d)\n", ext_route_lo, ext_route_hi, ext_route_pdl);
  }
  if (const char* rd = getenv("DSGB10_ROUTE_DUMP"); rd && rank == 0) {
    route_ring = dalloc<RouteRec>(kRouteRing);
    route_f = fopen(rd, "wb");
    if (!route_f) die("model: DSGB10_ROUTE_DUMP %s", rd);
  }
  rope_plain = dalloc<float2>((size_t)opt.max_ctx * 32);
  rope_yarn = dalloc<float2>((size_t)opt.max_ctx * 32);
  attn::rope_table_build(rope_plain, opt.max_ctx, false, st);
  attn::rope_table_build(rope_yarn, opt.max_ctx, true, st);
  kstride = std::max(opt.max_ctx, kPoolBlocks * 8);
  kstride = (kstride + attn::kScoreAlign - 1) / attn::kScoreAlign * attn::kScoreAlign;

  x = dalloc<bf16>((size_t)R * kHcDim);
  mid = dalloc<bf16>((size_t)R * kHcDim);
  y = dalloc<bf16>((size_t)R * kDim);
  yraw = dalloc<bf16>((size_t)R * kDim);
  sub = dalloc<bf16>((size_t)R * kDim);
  part = dalloc<bf16>((size_t)R * kDim);
  qa = dalloc<bf16>((size_t)R * kQLora);
  kvx = dalloc<bf16>((size_t)R * kHead);
  q = dalloc<bf16>((size_t)R * kQ);
  iqpre = dalloc<bf16>((size_t)R * kIdxQ);
  o = dalloc<bf16>((size_t)R * kQ);
  hfin = dalloc<bf16>((size_t)R * kDim);
  for (auto& p : pm) p = dalloc<float>((size_t)R * kHc);
  a_pre = dalloc<float>((size_t)R * kHc);
  a_post = dalloc<float>((size_t)R * kHc);
  a_comb = dalloc<float>((size_t)R * kHc * kHc);
  f_post = dalloc<float>((size_t)R * kHc);
  f_comb = dalloc<float>((size_t)R * kHc * kHc);
  hc_chunks = dalloc<float>((size_t)attn::hc_chunks(0, kHcDim) * R * 25);
  amix = dalloc<float>((size_t)kRanks * R * ops::kMixStride);
  ckvf = dalloc<float>((size_t)R * kHead);
  cscf = dalloc<float>((size_t)R * kHead);
  wproj = dalloc<float>((size_t)R * kIdxHeads);
  dense_scratch = dalloc<uint32_t>(attn::index_dense_scratch() / sizeof(uint32_t));
  gl = dalloc<float>((size_t)R * kExperts);
  ridx = dalloc<int>((size_t)R * kTopK);
  rwts = dalloc<float>((size_t)R * kTopK);
  route_u = dalloc<dsk::RouteUnion>(1);
  ymoe = dalloc<float>((size_t)R * kDim);
  logits = dalloc<float>((size_t)R * kVocabPart);
  lgath = dalloc<float>((size_t)kRanks * R * kVocabPart);
  po = dalloc<float>((size_t)R * kMaxSplits * kHeads * kHead);
  pml = dalloc<float>((size_t)R * kMaxSplits * kHeads * 2);
  yq = dalloc<uint8_t>((size_t)R * kDim);
  ys = dalloc<uint8_t>((size_t)R * kDim / 32);
  oq = dalloc<uint8_t>((size_t)R * kOPart);
  os = dalloc<uint8_t>((size_t)R * kOPart / 32);
  pack = dalloc<uint8_t>(ops::attn_pack_bytes(R, 2));
  // the index scans' key buffers: one group of kDecodeRows rows (wide64 steps run the indexer in groups)
  keys = dalloc<uint16_t>((size_t)kDecodeRows * kstride);
  bkeys = dalloc<uint16_t>((size_t)kDecodeRows * kstride / 8);
  for (int i = 0; i < kIdxSlots; ++i) {
    topk[i] = dalloc<int>((size_t)R * kIdxTopk);
    topkey[i] = dalloc<uint16_t>((size_t)R * kIdxTopk);
  }
  pool = dalloc<int>((size_t)R * kPoolBlocks);
  poolkey = dalloc<uint16_t>((size_t)R * kPoolBlocks);
  moe_ws = dalloc<uint8_t>(dsk::moe_workspace_bytes());
  moe_pws = dalloc<uint8_t>(std::max(dsk::moe_prefill_workspace_bytes(kMaxRows, kExperts), dsk::moe_rows_workspace_bytes()));  // wide64: moe_prefill's (exact wide: moe_rows')
  in_h = halloc<ops::StepIn>(ops::kInSlots);
  in_d = dalloc<ops::StepIn>(1);
  tok_d = in_d->tokens;
  pos_d = in_d->pos;
  in_ctr = dalloc<uint32_t>(1);
  fb = dalloc<int32_t>(kMaxRows);
  out_h = halloc<ops::SampleOut>(ops::kOutSlots);
  ctl_h = halloc<uint32_t>(1);
  samp_ctr = dalloc<uint32_t>(1);
  exact_mask = dalloc<uint64_t>(1);
  exact_ctl = dalloc<uint32_t>(1);
  exact_stats = dalloc<uint64_t>(1);
  CUDA_CHECK(cudaMemsetAsync(exact_mask, 0, sizeof(uint64_t), st));
  CUDA_CHECK(cudaMemsetAsync(exact_ctl, 0, sizeof(uint32_t), st));
  CUDA_CHECK(cudaMemsetAsync(exact_stats, 0, sizeof(uint64_t), st));
  for (auto& e : ev_beg) CUDA_CHECK(cudaEventCreate(&e));
  for (auto& e : ev_end) CUDA_CHECK(cudaEventCreate(&e));
  for (auto& e : ev_pf) CUDA_CHECK(cudaEventCreate(&e));
  for (auto& e : ev_mark) CUDA_CHECK(cudaEventCreate(&e));

  for (int e = 0; e < 2; ++e) {
    e_send[e] = halloc<uint8_t>(kEngramSegMax);
    e_off[e] = halloc<uint32_t>((size_t)R * kEngramCols);
  }
  e_done = halloc<uint64_t>(2);
  e_gath = dalloc<uint8_t>(kRanks * kEngramSegMax);
  e_xq = dalloc<uint8_t>((size_t)R * kEngramK);
  e_xs = dalloc<uint8_t>((size_t)R * kEngramK / 32);
  e_kv = dalloc<bf16>((size_t)R * kEngramN);
  e_part = dalloc<uint8_t>((size_t)R * kEngramPartBytes);
  e_pgath = dalloc<uint8_t>((size_t)kRanks * R * kEngramPartBytes);
  ids.resize((size_t)R * 2 * kEngramCols);

  inj_h = halloc<uint8_t>((size_t)R * (kHcDim * 2 + kHc * 4));
  inj_g = dalloc<uint8_t>((size_t)kRanks * R * (kHcDim * 2 + kHc * 4));
  CUDA_CHECK(cudaStreamSynchronize(st));
}

Model::Impl::~Impl() {
  for (auto& g : graphs) cudaGraphExecDestroy(g.second);
  for (auto& g : sample_graphs) cudaGraphExecDestroy(g.second);
  if (exact_mask) cudaFree(exact_mask);
  if (exact_ctl) cudaFree(exact_ctl);
  if (exact_stats) cudaFree(exact_stats);
  for (auto& w : lw) {
    if (w.moe.c1.indexed_exceptions) cudaFree(const_cast<uint8_t*>(w.moe.s1));
    if (w.moe.c2.indexed_exceptions) cudaFree(const_cast<uint8_t*>(w.moe.s2));
    if (w.moe.c3.indexed_exceptions) cudaFree(const_cast<uint8_t*>(w.moe.s3));
  }
  cudaStreamDestroy(sa);
  cudaStreamDestroy(sb);
}

void Model::Impl::dump(Sink* sink, int L, const char* name, int pos0, int R, const void* dev, size_t row_bytes) {
  sync();
  dump_buf.resize(R * row_bytes);
  CUDA_CHECK(cudaMemcpy(dump_buf.data(), dev, R * row_bytes, cudaMemcpyDeviceToHost));
  sink->tensor(L, name, pos0, R, dump_buf.data(), row_bytes);
}

// golden injection: rank 0's Sink::fill, all-gathered so every rank takes the same rows
void Model::Impl::inject(Sink* sink, int L, const char* name, int pos0, int R, void* dev, size_t row_bytes) {
  sync();
  if (rank == 0) sink->fill(L, name, pos0, R, inj_h, row_bytes);
  comm::allgather(ch, inj_h, inj_g, (size_t)R * row_bytes, st);
  CUDA_CHECK(cudaMemcpyAsync(dev, inj_g, (size_t)R * row_bytes, cudaMemcpyDeviceToDevice, st));
}

// ---- weights ----------------------------------------------------------------------------------

void Model::Impl::bind(dsw::WeightFile& wf, comm::Ring& ring) {
  dsk::moe_init();
  ch = ring.dev();
  const auto mode = dsw::compact_scales();
  const bool compact = mode != dsw::ScaleMode::off;
  const bool down = mode == dsw::ScaleMode::all;
  const size_t up_bytes = (size_t)kExperts * kInterPart * (kDim / 32);
  const size_t raw_bytes = (size_t)(opt.n_layers - opt.first_layer) * (down ? 3 : 2) * up_bytes;
  if (compact != (wf.scale_bytes() != 0)) die("weights: compact scale loader and binder disagree");
  if (compact) {
    if (kRanks != 3 || wf.header().version != 3 || wf.header().world != kRanks ||
        !raw_bytes || wf.scale_bytes() != raw_bytes)
      die("weights: compact scales require the requested L3 scales of every selected K3 layer");
    if (down && down16_variant() != 1 && down16_variant() != 2)
      die("DSGB10_COMPACT_SCALES=1 requires DSGB10_DOWN16=1 or 2");
    if (wide_gq() & 16) die("DSGB10_COMPACT_SCALES conflicts with raw DSGB10_WIDE_EXACT_GQ bit 16");
    // Validate the entire temporary slab before any in-place coding. All selected
    // variants in the model use the coded builds. Dispatch also rejects raw
    // benchmark variants if reached through a non-model caller.
    for (int L = opt.first_layer; L < opt.n_layers; ++L)
      for (const char* suffix : {"w1.scale", "w2.scale", "w3.scale"}) {
        const bool w2 = suffix[1] == '2';
        if (w2 && !down) continue;
        const auto& t = wf["layers." + std::to_string(L) + ".ffn.experts." + suffix];
        if (!t.temporary_scale || t.bytes != up_bytes || t.layout != dsw::Layout::L3 ||
            t.dtype != dsw::DType::F8_E8M0 || t.ndim != 3 || t.shape[0] != kExperts ||
            t.shape[1] != (w2 ? kDim : kInterPart) || t.shape[2] != (w2 ? kInterPart : kDim) / 32)
          die("weights: invalid temporary up scale %s", t.name.c_str());
      }
  }
  size_t exception_bytes = 0;
  auto need = [&](const std::string& n, dsw::DType t, std::initializer_list<int64_t> shape,
                  int64_t slice_start = -1) -> uint8_t* {
    const dsw::DeviceTensor& d = wf[n];
    if (d.dtype != t || d.ndim != (int)shape.size())
      die("weights: %s has dtype %s ndim %d", n.c_str(), dsw::dtype_name(d.dtype), d.ndim);
    int i = 0;
    for (int64_t s : shape) {
      if (s >= 0 && d.shape[i] != s)
        die("weights: %s dim %d is %lld, expected %lld", n.c_str(), i, (long long)d.shape[i], (long long)s);
      ++i;
    }
    if (slice_start >= 0 && wf.header().version >= 3 && (int64_t)d.slice_start != slice_start)
      die("weights: %s slice_start is %u, expected %lld", n.c_str(), d.slice_start, (long long)slice_start);
    return static_cast<uint8_t*>(d.data);
  };
  using dsw::DType;
  using dsw::Layout;
  // The kernels read tiled layouts (engine/kernels/README.md); a file from before version 2 (or a tensor
  // the converter leaves natural, e.g. Engram's wkv) is re-laid here.
  auto grow = [&](size_t bytes) {
    if (bytes <= scratch_bytes) return;
    sync();
    if (scratch) CUDA_CHECK(cudaFree(scratch));
    scratch = dalloc<uint8_t>(bytes);
    scratch_bytes = bytes;
  };
  auto layout = [&](const std::string& n) { return wf[n].layout; };
  auto tile8 = [&](const std::string& n, uint8_t* p, int N, int Kb, Layout want) {
    const Layout l = layout(n);
    if (l == want) return;
    if (l != Layout::Natural) die("weights: %s is %s, expected %s", n.c_str(), dsw::layout_name(l), dsw::layout_name(want));
    grow((size_t)N * Kb);
    dsk::tile_fp8(p, scratch, N, Kb, st);
    CUDA_CHECK(cudaMemcpyAsync(p, scratch, (size_t)N * Kb, cudaMemcpyDeviceToDevice, st));
  };
  auto tile4 = [&](const std::string& n, uint8_t* w, uint8_t* s, int N, int K) {
    const Layout l = layout(n + ".weight");
    if (l != layout(n + ".scale")) die("weights: %s values and scales differ in layout", n.c_str());
    if (l == Layout::L3) return;
    if (l != Layout::Natural) die("weights: %s is %s, expected L3", n.c_str(), dsw::layout_name(l));
    const size_t wb = (size_t)N * K / 2, sb = (size_t)N * K / 32;
    grow(wb + sb);
    dsk::tile_fp4(w, s, scratch, scratch + wb, N, K, st);
    CUDA_CHECK(cudaMemcpyAsync(w, scratch, wb, cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(s, scratch + wb, sb, cudaMemcpyDeviceToDevice, st));
  };

  const int vn = vocab_n(rank), qan = qa_n(rank), kvn = kv_n(rank), cn = comp_n(rank);
  const int hn = heads_n(rank), qn = q_n(rank), opn = opart_n(rank), en = 5 * engram_n(rank);
  embed = reinterpret_cast<const bf16*>(need("embed.weight", DType::BF16, {kVocab, kDim}));
  norm_w = reinterpret_cast<const bf16*>(need("norm.weight", DType::BF16, {kDim}));
  {
    uint8_t* h = need("head.weight", DType::BF16, {vn, kDim}, vocab_lo(rank));
    tile8("head.weight", h, vn, kDim * 2, Layout::L2);
    head = h;
  }
  float* hc_local = nullptr;
  double code_share = 0;  // the experts' scale codes: the share of 32-scale groups coded, summed over layers
  size_t code_bytes = 0;
  for (int L = opt.first_layer; L < opt.n_layers; ++L) {
    LayerW& w = lw[L];
    const std::string p = "layers." + std::to_string(L) + ".";
    auto f8 = [&](const std::string& n, int N, int K, const uint8_t** W, const uint8_t** S, int64_t s0 = -1) {
      uint8_t* wp = need(p + n + ".weight", DType::F8_E4M3, {N, K}, s0);
      *S = need(p + n + ".scale", DType::F8_E8M0, {(N + 31) / 32, K / 32});
      tile8(p + n + ".weight", wp, N, K, Layout::L1);
      *W = wp;
    };
    f8("attn.wq_a", qan, kDim, &w.wqa, &w.sqa, qa_lo(rank));
    f8("attn.wkv", kvn, kDim, &w.wkv, &w.skv, kv_lo(rank));
    f8("attn.wq_b", qn, kQLora, &w.wqb, &w.sqb, q_lo(rank));
    f8("attn.wo_a", opn, kWoaK, &w.woa, &w.soa, opart_lo(rank));
    f8("attn.wo_b", kDim, opn, &w.wob, &w.sob, opart_lo(rank));
    w.q_norm = reinterpret_cast<const bf16*>(need(p + "attn.q_norm.weight", DType::BF16, {kQLora}));
    w.kv_norm = reinterpret_cast<const bf16*>(need(p + "attn.kv_norm.weight", DType::BF16, {kHead}));
    w.attn_norm = reinterpret_cast<const bf16*>(need(p + "attn_norm.weight", DType::BF16, {kDim}));
    w.ffn_norm = reinterpret_cast<const bf16*>(need(p + "ffn_norm.weight", DType::BF16, {kDim}));
    w.sink = reinterpret_cast<const float*>(need(p + "attn.attn_sink", DType::F32, {hn}, heads_lo(rank)));
    if (kv_src(L)) {
      const std::string c = p + "attn.compressor.";
      const dsw::DeviceTensor& t = wf[c + "wkv.weight"];
      const int64_t rows = t.shape[0];
      if (rows != kHead && rows != cn) die("weights: %swkv.weight has %lld rows (expected %d)", c.c_str(), (long long)rows, cn);
      const size_t off = rows == kHead ? (size_t)comp_lo(rank) * kDim : 0;
      w.c_wkv = reinterpret_cast<const bf16*>(need(c + "wkv.weight", DType::BF16, {rows, kDim}, rows == cn ? comp_lo(rank) : -1)) + off;
      if (ratio_of(L) > 1)
        w.c_wgate = reinterpret_cast<const bf16*>(need(c + "wgate.weight", DType::BF16, {rows, kDim}, rows == cn ? comp_lo(rank) : -1)) + off;
      w.c_norm = reinterpret_cast<const bf16*>(need(c + "norm.weight", DType::BF16, {kHead}));
      w.c_wk = reinterpret_cast<const bf16*>(need(p + "attn.indexer.wk.weight", DType::BF16, {kIdxDim, kHead}));
      w.c_knorm = reinterpret_cast<const bf16*>(need(p + "attn.indexer.k_norm.weight", DType::BF16, {kIdxDim}));
    }
    if (idx_src(L)) {
      f8("attn.indexer.wq_b", kIdxQ, kQLora, &w.ix_wqb, &w.ix_sqb);
      w.ix_wproj = reinterpret_cast<const bf16*>(need(p + "attn.indexer.weights_proj.weight", DType::BF16, {kIdxHeads, kDim}));
    }
    {
      // replicated: all 384 router logits on every rank cost 2.9 MB more reads per layer than this
      // rank's 96 rows, less than their all-gather on the critical path (the tiles of 8 rows concatenate)
      uint8_t* g = need(p + "ffn.gate.weight", DType::BF16, {kGatePart, kDim});
      tile8(p + "ffn.gate.weight", g, kGatePart, kDim * 2, Layout::L2);
      w.gate = dalloc<uint8_t>((size_t)kExperts * kDim * 2);
      comm::allgather(ch, g, w.gate, (size_t)kGatePart * kDim * 2, st);
      w.gate_bias = reinterpret_cast<const float*>(need(p + "ffn.gate.bias", DType::F32, {kExperts}));
      if (const dsw::DeviceTensor* vl = wf.find(p + "ffn.gate.bias_vl"))  // vision (prefill of image spans only)
        if (vl->dtype == DType::F32 && vl->ndim == 1 && vl->shape[0] == kExperts)
          w.gate_bias_vl = reinterpret_cast<const float*>(vl->data);
    }
    {
      dsk::MoeWeights& m = w.moe;
      const std::string e = p + "ffn.experts.";
      uint8_t* w1 = need(e + "w1.weight", DType::E2M1X2, {kExperts, kInterPart, kDim / 2});
      uint8_t* s1 = need(e + "w1.scale", DType::F8_E8M0, {kExperts, kInterPart, kDim / 32});
      uint8_t* w3 = need(e + "w3.weight", DType::E2M1X2, {kExperts, kInterPart, kDim / 2});
      uint8_t* s3 = need(e + "w3.scale", DType::F8_E8M0, {kExperts, kInterPart, kDim / 32});
      uint8_t* w2 = need(e + "w2.weight", DType::E2M1X2, {kExperts, kDim, kInterPart / 2});
      uint8_t* s2 = need(e + "w2.scale", DType::F8_E8M0, {kExperts, kDim, kInterPart / 32});
      tile4(e + "w1", w1, s1, kExperts * kInterPart, kDim);
      tile4(e + "w3", w3, s3, kExperts * kInterPart, kDim);
      tile4(e + "w2", w2, s2, kExperts * kDim, kInterPart);
      m.w1 = w1, m.s1 = s1, m.w3 = w3, m.s3 = s3, m.w2 = w2, m.s2 = s2;
      // The scales' 1-bit codes. A flagged group reads either the
      // original scale tensor or, in compact mode, its exact 32-byte copy.
      const size_t n13 = dsk::scale_code_words(kExperts, kInterPart, kDim / 32);
      const size_t n2 = dsk::scale_code_words(kExperts, kDim, kInterPart / 32);
      uint32_t* code = dalloc<uint32_t>(2 * n13 + n2);
      int b1, b3, b2;
      size_t nr1, nr2, nr3;
      code_share += dsk::scale_code(s1, kExperts, kInterPart, kDim / 32, code, &b1, st, &nr1) / 3;
      code_share += dsk::scale_code(s3, kExperts, kInterPart, kDim / 32, code + n13, &b3, st, &nr3) / 3;
      code_share += dsk::scale_code(s2, kExperts, kDim, kInterPart / 32, code + 2 * n13, &b2, st, &nr2) / 3;
      if (compact) {
        m.s1 = dsk::compact_scale(s1, kExperts, code, b1, nr1, st);
        m.s3 = dsk::compact_scale(s3, kExperts, code + n13, b3, nr3, st);
        exception_bytes += (std::max<size_t>(nr1, 1) + std::max<size_t>(nr3, 1)) * 32;
      }
      if (down) {
        m.s2 = dsk::compact_scale(s2, kExperts, code + 2 * n13, b2, nr2, st, dsk::ScaleMatrix::down);
        exception_bytes += std::max<size_t>(nr2, 1) * 32;
      }
      m.c1 = {code, (uint32_t)b1 * 0x01010101u, compact};
      m.c3 = {code + n13, (uint32_t)b3 * 0x01010101u, compact};
      m.c2 = {code + 2 * n13, (uint32_t)b2 * 0x01010101u, down};
      code_bytes += (2 * n13 + n2) * 4;
      f8("ffn.shared_experts.w1", kInterPart, kDim, &m.sh_w1, &m.sh_s1);
      f8("ffn.shared_experts.w3", kInterPart, kDim, &m.sh_w3, &m.sh_s3);
      f8("ffn.shared_experts.w2", kDim, kInterPart, &m.sh_w2, &m.sh_s2);
    }
    // mHC: version 1 splits hc_fn by rows (6 of 24), version 2 by columns (rank r: [5120r, +5120));
    // either way every rank gets the whole projection.
    for (int h = 0; h < 2; ++h) {
      const std::string n = p + (h ? "hc_ffn_" : "hc_attn_");
      const dsw::DeviceTensor& t = wf[n + "fn"];
      const bool by_rows = t.shape[0] == kMix / kRanks;
      const float* local = reinterpret_cast<const float*>(
          need(n + "fn", DType::F32, {by_rows ? kMix / kRanks : kMix, by_rows ? kHcDim : kDim}));
      w.hc_fn[h] = dalloc<float>((size_t)kMix * kHcDim);
      const size_t bytes = (size_t)kMix * kHcDim * 4 / kRanks;
      if (by_rows) {
        comm::allgather(ch, local, w.hc_fn[h], bytes, st);
      } else {
        if (!hc_local) hc_local = dalloc<float>((size_t)kMix * kHcDim);
        comm::allgather(ch, local, hc_local, bytes, st);
        for (int r = 0; r < kRanks; ++r)
          CUDA_CHECK(cudaMemcpy2DAsync(w.hc_fn[h] + (size_t)kDim * r, (size_t)kHcDim * 4, hc_local + (size_t)kMix * kDim * r,
                                       (size_t)kDim * 4, (size_t)kDim * 4, kMix, cudaMemcpyDeviceToDevice, st));
      }
      w.hc_base[h] = reinterpret_cast<const float*>(need(n + "base", DType::F32, {kMix}));
      w.hc_scale[h] = reinterpret_cast<const float*>(need(n + "scale", DType::F32, {3}));
    }
    if (engram_layer(L)) {
      uint8_t* ew = need(p + "engram.wkv.weight", DType::F8_E4M3, {en, kEngramK}, engram_lo(rank));
      w.e_skv = need(p + "engram.wkv.scale", DType::F8_E8M0, {en / 32, kEngramK / 32});
      tile8(p + "engram.wkv.weight", ew, en, kEngramK, Layout::L1);
      w.e_wkv = ew;
      const bf16* qw = reinterpret_cast<const bf16*>(need(p + "engram.q_weight", DType::BF16, {kHc, kDim}));
      const bf16* kw = reinterpret_cast<const bf16*>(need(p + "engram.k_weight", DType::BF16, {kHc, kDim}));
      w.e_w = dalloc<float>((size_t)kHc * kDim);
      ops::mul_bf16(qw, kw, w.e_w, kHc * kDim, st);
    }
  }
  sync();
  if (scratch) CUDA_CHECK(cudaFree(scratch));
  scratch = nullptr;
  scratch_bytes = 0;
  if (hc_local) CUDA_CHECK(cudaFree(hc_local));
  if (compact) {
    wf.release_scales(raw_bytes);
    std::printf("rank %d: compact scales verified %zu bytes, released %.2f MiB, exceptions %.2f MiB, net %.2f MiB\n",
                rank, raw_bytes, raw_bytes / 1048576., exception_bytes / 1048576.,
                (raw_bytes - exception_bytes) / 1048576.);
  }
  if (opt.n_layers > opt.first_layer)
    std::printf("moe: the experts' scale codes, %.1f MiB: %.2f %% of their 32-scale groups coded\n", code_bytes / 1048576.0,
                100 * code_share / (opt.n_layers - opt.first_layer));
  bound = true;
}

// The head's coding: made beside the head, decoded and compared with it in full, then copied over it (the
// weight file's arena cannot give back the rest of the slot). Every reader moves at once: the head GEMVs
// here and in prefill.cu by head_coded, DSpark's bf16 head by spec_head_coded (its FP8 copy, made in bind_spec, is
// not touched). No step graph may hold the raw head's GEMV yet.
size_t Model::Impl::code_head(int* raw_tiles) {
  if (!bound || head_coded) die("model: code_head before bind, or twice");
  if (!graphs.empty()) die("model: code_head after a step was captured");
  sync();
  const int vn = vocab_n(rank);
  size_t bytes = 0;
  int raw = 0;
  uint8_t* x = dsk::bf16x_encode(head, vn, kDim, &bytes, &raw, st);
  if (const uint64_t bad = dsk::bf16x_check(x, head, vn, kDim, st))
    die("model: the coded head decodes wrong in %llu places", (unsigned long long)bad);
  if (raw_tiles) *raw_tiles = raw;
  if (bytes < (size_t)vn * kDim * 2) {
    CUDA_CHECK(cudaMemcpyAsync(const_cast<uint8_t*>(head), x, bytes, cudaMemcpyDeviceToDevice, st));
    head_coded = true;
  }
  sync();
  CUDA_CHECK(cudaFree(x));
  if (head_coded && spec) spec_head_coded();
  return head_coded ? bytes : 0;
}

// ---- session slots ----------------------------------------------------------------------------

void Model::Impl::use_slot(int s) {
  if (s < 0 || s >= nslots) die("model: slot %d of %d", s, nslots);
  const int u = unit_of[s];
  if (u != cur_unit) hist.swap(hists[cur_unit]), hist.swap(hists[u]);  // Engram's history: slot s's
  cur_slot = s, cur_unit = u;
  for (int L = 0; L < kLayers; ++L) ring_kv[L] = ring_kv0[L] + u * kRingKvBytes, ring_sc[L] = ring_sc0[L] + u * kRingScBytes;
  for (int k = 0; k < kKvSlots; ++k) kvs[k] = kvs0[k].at(u);
  spec_use_slot(u);  // the draft module's windows, once bound
}

attn::Window Model::Impl::step_win(int L) const {
  attn::Window w{ring_kv0[L], ring_sc0[L]};
  if (nunits > 1) w.slot = in_d->slot, w.kv_stride = kRingKvBytes, w.sc_stride = kRingScBytes;
  return w;
}

attn::Compressed Model::Impl::step_ckv(int k) const {
  attn::Compressed c = kvs0[k].compressed();
  if (nunits > 1) c.slot = in_d->slot, c.kv_stride = kvs0[k].ckv_stride(), c.sc_stride = kvs0[k].csc_stride();
  return c;
}

attn::IndexKeys Model::Impl::step_keys(int k) const {
  attn::IndexKeys ik = kvs0[k].keys();
  if (nunits > 1) ik.slot = in_d->slot, ik.k_stride = kvs0[k].ik_stride(), ik.sc_stride = kvs0[k].iksc_stride();
  return ik;
}

attn::CompressorCarry Model::Impl::step_carry(int k) const {
  attn::CompressorCarry c{kvs0[k].carry_kv, kvs0[k].carry_sc};
  if (nunits > 1) c.slot = in_d->slot, c.stride = KvSrc::kCarryStride;
  return c;
}

// ---- Engram -----------------------------------------------------------------------------------

// Host side, once a step's tokens are known: hash the rows' n-grams and ask the store for this rank's
// records of both Engram layers (completion seqs seq[0], seq[1]); the GPU waits for them only when it
// reaches layer 1 / 14.
void Model::Impl::engram_prepare(int pos0, int R, const uint64_t seq[2]) {
  engram::hash_positions(*emap, hist.data(), nullptr, pos0, R, ids.data());
  engram_submit(R, seq);
}

void Model::Impl::engram_rows(int R, const int32_t* tok, const int32_t* pos, const int32_t* slot, const uint64_t seq[2],
                              int pad_to) {
  for (int r = 0; r < R; ++r) {
    std::vector<int32_t>& h = hist_of(slot[r]);
    if ((int)h.size() < pos[r]) die("model: slot %d's history ends at %zu, a row at %d", slot[r], h.size(), pos[r]);
    h.resize(pos[r]);
    h.push_back(tok[r]);
  }
  for (int r0 = 0, r1; r0 < R; r0 = r1) {  // a session's rows: consecutive positions of one slot
    for (r1 = r0 + 1; r1 < R && slot[r1] == slot[r0] && pos[r1] == pos[r1 - 1] + 1;) ++r1;
    engram::hash_positions(*emap, hist_of(slot[r0]).data(), nullptr, pos[r0], r1 - r0,
                           ids.data() + (size_t)r0 * 2 * kEngramCols);
  }
  // wide64: a wide bucket's pad rows look up row R - 1's n-grams again, so that the gathered segments and offsets
  // are the bucket's (the captured body's engram_seg) and the pad rows compute row R - 1's values
  for (int r = R; r < pad_to; ++r)
    std::copy(ids.begin() + (size_t)(R - 1) * 2 * kEngramCols, ids.begin() + (size_t)R * 2 * kEngramCols,
              ids.begin() + (size_t)r * 2 * kEngramCols);
  engram_submit(std::max(R, pad_to), seq);
}

void Model::Impl::engram_submit(int R, const uint64_t seq[2]) {
  for (int e = 0; e < 2; ++e) {
    engram::CellMap cm;
    cm.build(store->split(), e, ids.data(), R);
    for (int i = 0; i < R * kEngramCols; ++i)
      e_off[e][i] = (uint32_t)(cm.owner[i] * engram_seg(R) + (size_t)cm.index[i] * kEngramRow);
    engram::Request rq;
    rq.layer = e;
    rq.ids = ids.data();
    rq.n_pos = R;
    rq.out = e_send[e];
    rq.done = reinterpret_cast<std::atomic<uint64_t>*>(&e_done[e]);
    rq.seq = seq[e];
    store->submit(rq);
  }
}

void Model::Impl::engram_apply(int L, int R) {
  const int e = engram_index(L);
  const int en = 5 * engram_n(rank);
  const LayerW& w = lw[L];
  ops::wait_seq(&e_done[e], &in_d->e_wait[e], st);
  comm::allgather(ch, e_send[e], e_gath, engram_seg(R), st);
  ops::engram_pack(e_gath, e_off[e], R, e_xq, e_xs, st);
  const int eg = R > kDecodeRows ? ((wide_exact() & 16) ? kDecodeRows : 0) : R > dsk::kLowRows && (r16_exact() & 16) ? dsk::kLowRows : 0;
  if (eg && R > kDecodeRows && (wide_exact() & 64)) {  // exact wide: the decode GEMV's sums, one read of the weights
    const dsk::Fp8Seg es{w.e_wkv, w.e_skv, e_kv, en};
    dsk::gemv_fp8_rows(e_xq, e_xs, R, &es, 1, kEngramK, c8k, st);
  } else if (eg) {  // exact: the decode GEMV in groups
    for (int r0 = 0; r0 < R; r0 += eg)
      dsk::gemv_fp8(e_xq + (size_t)r0 * kEngramK, e_xs + (size_t)r0 * (kEngramK / 32), std::min(eg, R - r0),
                    w.e_wkv, w.e_skv, en, kEngramK, e_kv + (size_t)r0 * en, c8k, st);
  } else if (R > kDecodeRows) {  // wide64
    const dsk::Fp8Seg es{w.e_wkv, w.e_skv, e_kv, en};
    dsk::gemm_fp8_p(e_xq, e_xs, R, &es, 1, kEngramK, st);
  } else {
    dsk::gemv_fp8(e_xq, e_xs, R, w.e_wkv, w.e_skv, en, kEngramK, e_kv, c8k, st);
  }
  ops::engram_partial(x, e_kv, w.e_w, rank, R, e_part, st);
  comm::allgather(ch, e_part, e_pgath, (size_t)R * kEngramPartBytes, st);
  ops::engram_combine(x, e_pgath, R, x, st);
}

// ---- attention --------------------------------------------------------------------------------

// The index scores and top-k (layer 20: also the candidate pool) in one launch, from the indexer's
// wq_b output iqpre and head weights wproj (both made by attention()). Every rank scans everything: the
// dense scans with index_dense, the Reindex layers' (layer 20's pool) with index_dense_blocks.
// wide64: a step of more than kDecodeRows rows scans in groups of kDecodeRows rows, in row order (each row's
// selection is what it is in any call: attn.h).
void Model::Impl::indexer(int L, int R, int ctx) {
  const int ratio = ratio_of(L), slot = idx_slot(L);
  const attn::IndexKeys ik0 = step_keys(kv_slot(kv_source(L)));
  for (int r0 = 0; r0 < R; r0 += kDecodeRows) {
    const int m = std::min(kDecodeRows, R - r0);
    attn::IndexKeys ik = ik0;
    if (ik.slot) ik.slot += r0;
    const attn::IndexSel top{kIdxTopk, topk[slot] + (size_t)r0 * kIdxTopk, topkey[slot] + (size_t)r0 * kIdxTopk, kIdxTopk};
    const uint16_t* iq = U(iqpre) + (size_t)r0 * kIdxQ;
    const float* wp = wproj + (size_t)r0 * kIdxHeads;
    if (reindex(L)) {
      attn::index_dense_blocks(iq, wp, pos_d + r0, rope_yarn, m, ratio, ik, pool + (size_t)r0 * kPoolBlocks, kPoolBlocks,
                               keys, kstride, top, dense_scratch, true, st);
      continue;
    }
    const attn::IndexSel ps = L == 20 ? attn::IndexSel{kPoolBlocks, pool + (size_t)r0 * kPoolBlocks,
                                                       poolkey + (size_t)r0 * kPoolBlocks, kPoolBlocks}
                                      : attn::IndexSel{};
    attn::index_dense(iq, wp, pos_d + r0, rope_yarn, m, ratio, ik, ctx / ratio, keys, kstride, bkeys, kstride / 8, top, ps,
                      dense_scratch, true, st);
  }
}

// Local 4-copy mHC mixes on side stream sa (exact TP4 copy-sum order, zero collective needed).
void Model::Impl::project(const bf16* stream, int L, int h, int R) {
  fork(sa);
  attn::hc_project(U(stream), R, lw[L].hc_fn[h], 0, kHcDim, hc_chunks, false, sa);
}

// On entry yraw holds hc_pre(x, pre_mix) before attn_norm (the previous FFN's allreduce_hc made it).
void Model::Impl::attention(int L, int R, int ctx, bool dumps, bool sub_in, Sink* sink, int pos0) {
  const LayerW& w = lw[L];
  const int qan = qa_n(rank), kvn = kv_n(rank), cn = comp_n(rank);
  const int hn = heads_n(rank), qn = q_n(rank), opn = opart_n(rank);
  project(x, L, 0, R);
  ops::mix_local(hc_chunks, R, w.hc_scale[0], w.hc_base[0], a_pre, a_post, a_comb, sa);
  // attn_norm + wq_a + wkv of this rank in one launch (CTA 0 also writes the normed input y);
  // the compressor's slice, then all into the full rows by one fused all-gather
  const int ncomp = kv_src(L) ? (ratio_of(L) > 1 ? 2 : 1) : 0;
  bf16* pqa = reinterpret_cast<bf16*>(pack);
  bf16* pkv = pqa + (size_t)R * kQaPart;
  float* pck = reinterpret_cast<float*>(pkv + (size_t)R * kKvPart);
  float* pcs = pck + (size_t)R * kCompPart;
  const dsk::Fp8Seg seg[2] = {{w.wqa, w.sqa, pqa, qan}, {w.wkv, w.skv, pkv, kvn}};
  const bool wide = R > kDecodeRows;  // wide64 (docs/wide64.md): the prefill GEMMs
  const int wx = wide ? wide_exact() : 0;
  const int lx = R > dsk::kLowRows && !wide ? r16_exact() : 0;
  if (lx & 1) {  // exact: the fused kernels of a step of at most 8 rows, in two groups
    for (int r0 = 0; r0 < R; r0 += dsk::kLowRows) {
      const dsk::Fp8Seg g[2] = {{w.wqa, w.sqa, pqa + (size_t)r0 * qan, qan}, {w.wkv, w.skv, pkv + (size_t)r0 * kvn, kvn}};
      dsk::gemv_fp8_norm(yraw + (size_t)r0 * kDim, w.attn_norm, kNormEps, std::min<int>(dsk::kLowRows, R - r0), g, 2, kDim, c8k, st,
                         y + (size_t)r0 * kDim);
    }
  } else if ((wx & 65) == 65) {  // exact wide: the 16-row GEMV's sums, one read of the weights
    dsk::rmsnorm(yraw, w.attn_norm, R, kDim, kNormEps, y, yq, ys, st, norm_nt(c8k, R));
    dsk::gemv_fp8_rows(yq, ys, R, seg, 2, kDim, c8k, st);
  } else if (wx & 1) {  // exact: the 16-row GEMV in groups
    dsk::rmsnorm(yraw, w.attn_norm, R, kDim, kNormEps, y, yq, ys, st, norm_nt(c8k, R));
    for (int r0 = 0; r0 < R; r0 += kDecodeRows) {
      const dsk::Fp8Seg g[2] = {{w.wqa, w.sqa, pqa + (size_t)r0 * qan, qan}, {w.wkv, w.skv, pkv + (size_t)r0 * kvn, kvn}};
      dsk::gemv_fp8_multi(yq + (size_t)r0 * kDim, ys + (size_t)r0 * (kDim / 32), std::min(kDecodeRows, R - r0), g, 2, kDim, c8k, st);
    }
  } else if (wide) {
    dsk::rmsnorm(yraw, w.attn_norm, R, kDim, kNormEps, y, yq, ys, st, norm_nt(c8k, R));
    dsk::gemm_fp8_p(yq, ys, R, seg, 2, kDim, st);
  } else if (R > dsk::kLowRows && unfused16()) {  // night: 9..16 rows: norm once, then the plain r16 GEMV (same bits)
    dsk::rmsnorm(yraw, w.attn_norm, R, kDim, kNormEps, y, yq, ys, st, norm_nt(c8k, R));
    dsk::gemv_fp8_multi(yq, ys, R, seg, 2, kDim, c8k, st);  // c8k: the fused call's split-K, same bits
  } else {
    dsk::gemv_fp8_norm(yraw, w.attn_norm, kNormEps, R, seg, 2, kDim, c8k, st, y);
  }
  if (dumps) dump(sink, L, "attn_in", pos0, R, y, kDim * 2);
  if (ncomp) {  // this rank's rows of the compressor's wkv (and wgate)
    const attn::CompressorWeights cw{ratio_of(L), U(w.c_wkv), U(w.c_wgate), nullptr, nullptr, nullptr};
    for (int r0 = 0; r0 < R; r0 += kDecodeRows)  // attn's rows per call (wide64: groups)
      attn::compressor_project_rows(U(y) + (size_t)r0 * kDim, cw, 0, cn, pck + (size_t)r0 * cn,
                                    pcs + (size_t)r0 * cn, std::min(kDecodeRows, R - r0), true, st);
  }
  if (idx_src(L)) {  // the indexer's head weights need only y
    fork(sb);
    attn::gemv_bf16(U(y), R, kDim, U(w.ix_wproj), nullptr, kIdxHeads, kIdxHeads, wproj, nullptr, true, sb);
  }
  l2pf(2, L, R);
  ops::allgather_attn(ch, pack, R, ncomp, qa, kvx, ckvf, cscf, st);
  // window KV and compressed KV on the side; q_norm + wq_b (+ the indexer's wq_b) in one launch
  const float2* tab = L < 2 ? rope_plain : rope_yarn;
  const attn::Window win = step_win(L);
  fork(sb);
  attn::kv_write(U(kvx), U(w.kv_norm), pos_d, tab, win, nullptr, R, sb, R > kDecodeRows ? &in_d->rows : nullptr);
  if (ncomp) {
    const int k = kv_slot(L);
    const attn::CompressorWeights cw{ratio_of(L), nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
    // the carry keeps a call's last 16 rows: wide64 steps emit in groups of kDecodeRows rows, in row order (a
    // session split between two groups is two calls, as two steps)
    for (int r0 = 0; r0 < R; r0 += kDecodeRows) {
      attn::CompressorCarry ca = step_carry(k);
      attn::Compressed cc = step_ckv(k);
      attn::IndexKeys ck = step_keys(k);
      if (ca.slot) ca.slot += r0;
      if (cc.slot) cc.slot += r0;
      if (ck.slot) ck.slot += r0;
      attn::compressor_emit(ckvf + (size_t)r0 * kHead, cscf + (size_t)r0 * kHead, pos_d + r0, std::min(kDecodeRows, R - r0),
                            cw, ca, rope_yarn, cc, ck, nullptr, 0, sb, R > kDecodeRows ? &in_d->rows : nullptr, r0);
    }
    if (mh_on && ncomp == 2 && R > kDecodeRows) spec_copy_save(k, R, sb);  // copy drafts (spec.h): for the carries
  }
  const dsk::Fp8Seg qseg[2] = {{w.wqb, w.sqb, q, qn}, {w.ix_wqb, w.ix_sqb, iqpre, kIdxQ}};
  if (lx & 1) {
    for (int r0 = 0; r0 < R; r0 += dsk::kLowRows) {
      const dsk::Fp8Seg g[2] = {{w.wqb, w.sqb, q + (size_t)r0 * qn, qn}, {w.ix_wqb, w.ix_sqb, iqpre + (size_t)r0 * kIdxQ, kIdxQ}};
      dsk::gemv_fp8_norm(qa + (size_t)r0 * kQLora, w.q_norm, kNormEps, std::min<int>(dsk::kLowRows, R - r0), g, idx_src(L) ? 2 : 1,
                         kQLora, c8k, st);
    }
  } else if ((wx & 65) == 65) {  // exact wide
    dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, o, oq, os, st, norm_nt(c8k, R));
    dsk::GemvCfg cw = c8k;
    if ((target_mt2() & 128) && R > kDecodeRows && R <= 2 * kDecodeRows) cw.mt = 2;
    dsk::gemv_fp8_rows(oq, os, R, qseg, idx_src(L) ? 2 : 1, kQLora, cw, st);
  } else if (wx & 1) {
    dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, o, oq, os, st, norm_nt(c8k, R));
    for (int r0 = 0; r0 < R; r0 += kDecodeRows) {
      const dsk::Fp8Seg g[2] = {{w.wqb, w.sqb, q + (size_t)r0 * qn, qn}, {w.ix_wqb, w.ix_sqb, iqpre + (size_t)r0 * kIdxQ, kIdxQ}};
      dsk::gemv_fp8_multi(oq + (size_t)r0 * kQLora, os + (size_t)r0 * (kQLora / 32), std::min(kDecodeRows, R - r0), g,
                          idx_src(L) ? 2 : 1, kQLora, c8k, st);
    }
  } else if (wide) {
    dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, o, oq, os, st, norm_nt(c8k, R));
    dsk::gemm_fp8_p(oq, os, R, qseg, idx_src(L) ? 2 : 1, kQLora, st);
  } else if (R > dsk::kLowRows && unfused16()) {  // night: wq_b's input normed once (oq/os are free until wo_a)
    dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, o, oq, os, st, norm_nt(c8k, R));  // o: scratch for the bf16 copy
    if ((target_mt2() & 32) && R > dsk::kLowRows && R <= kDecodeRows)
      dsk::gemv_fp8_r16_mt2(oq, os, R, qseg, idx_src(L) ? 2 : 1, kQLora, c8k, st);
    else
      dsk::gemv_fp8_multi(oq, os, R, qseg, idx_src(L) ? 2 : 1, kQLora, c8k, st);
  } else {
    dsk::GemvCfg cq = c8k;
    if ((target_mt2() & 2) && R >= 2 && R <= dsk::kLowRows) cq.mt = 2;
    dsk::gemv_fp8_norm(qa, w.q_norm, kNormEps, R, qseg, idx_src(L) ? 2 : 1, kQLora, cq, st);
  }
  l2pf(3, L, R);
  join(sb);
  if (idx_src(L)) {
    indexer(L, R, ctx);
    if (dumps) dump(sink, L, "index_topk", pos0, R, topk[idx_slot(L)], kIdxTopk * 4);
    if (dumps && L == 20) dump(sink, L, "pool", pos0, R, pool, kPoolBlocks * 4);
  }
  // sparse attention over the window and the selected compressed entries
  const int kmax = L < 2 ? 0 : kIdxTopk;
  const int* tk = L < 2 ? nullptr : topk[idx_slot(index_source(L))];
  const attn::Compressed ckv = L < 2 ? attn::Compressed{nullptr, nullptr, 0} : step_ckv(kv_slot(kv_source(L)));
  attn::sparse_attn(U(q), pos_d, attn::WinBounds{}, R, tab, win, ckv, tk, kmax, w.sink, U(o), 2 + kmax / 64,
                    attn::AttnScratch{po, pml, kMaxSplits}, st, true, hn);
  // output projections; wo_b is row-parallel: partial sums, all-reduced in fp32 in rank order, then
  // hc_post into mid and the FFN's collapse (by attn_pre) in the same kernel
  if ((wx & 66) == 66) {  // exact wide: wo_a and wo_b with the 16-row kernels' sums, one read of the weights
    dsk::gemv_woa_rows(o, R, w.woa, w.soa, opn, kWoaK, kOGroupRows, nullptr, cwoa, st, oq, os);
    const dsk::Fp8Seg bseg{w.wob, w.sob, part, kDim};
    dsk::GemvCfg cb = c8;
    cb.mt = wide_mt();
    dsk::gemv_fp8_rows(oq, os, R, &bseg, 1, opn, cb, st);
  } else if ((wx | lx) & 2) {  // exact: wo_a and wo_b as the 16-row (wide) or 8-row (9..16 rows) step runs them, in groups
    const size_t ostride = (size_t)(opn / kOGroupRows) * kWoaK;
    const int kDecodeRows = wide ? model::kDecodeRows : dsk::kLowRows;  // the group
    for (int r0 = 0; r0 < R; r0 += kDecodeRows) {
      const int m = std::min(kDecodeRows, R - r0);
      dsk::gemv_woa(o + r0 * ostride, m, w.woa, w.soa, opn, kWoaK, kOGroupRows, nullptr, cwoa, false, st,
                    oq + (size_t)r0 * opn, os + (size_t)r0 * (opn / 32));
    }
    for (int r0 = 0; r0 < R; r0 += kDecodeRows)
      dsk::gemv_fp8(oq + (size_t)r0 * opn, os + (size_t)r0 * (opn / 32), std::min(kDecodeRows, R - r0), w.wob, w.sob,
                    kDim, opn, part + (size_t)r0 * kDim, c8, st);
  } else if (wide) {
    dsk::gemm_woa_p(o, R, w.woa, w.soa, opn, kWoaK, kOGroupRows, nullptr, oq, os, st);
    const dsk::Fp8Seg bseg{w.wob, w.sob, part, kDim};
    dsk::gemm_fp8_p(oq, os, R, &bseg, 1, opn, st);
  } else {
    dsk::gemv_woa(o, R, w.woa, w.soa, opn, kWoaK, kOGroupRows, nullptr, cwoa, false, st, oq, os);
    if ((target_mt2() & 64) && R > dsk::kLowRows && R <= kDecodeRows) {
      const dsk::Fp8Seg bseg{w.wob, w.sob, part, kDim};
      dsk::gemv_fp8_r16_mt2(oq, os, R, &bseg, 1, opn, c8, st);
    } else {
      dsk::GemvCfg cb = c8;
      if ((target_mt2() & 1) && R >= 1 && R <= dsk::kLowRows) cb.mt = 2;
      dsk::gemv_fp8(oq, os, R, w.wob, w.sob, kDim, opn, part, cb, st);
    }
  }
  l2pf(4, L, R);
  join(sa);
  if (wide_ar() && R >= ar_bulk_min(1)) {  // bulk all-reduce + the separate kernels (same bits)
    comm::allreduce_bulk_bf16(ch, part, sub, (size_t)R * kDim, st);
    attn::hc_post(U(sub), U(x), a_post, a_comb, R, U(mid), st);
    attn::hc_pre(U(mid), a_pre, R, nullptr, U(yraw), nullptr, st);
  } else {
    ops::allreduce_hc(ch, part, false, R, x, a_post, a_comb, a_pre, mid, yraw, dumps ? sub : nullptr, st);
  }
  if (dumps) {
    dump(sink, L, "attn_out", pos0, R, sub, kDim * 2);
    dump(sink, L, "mid", pos0, R, mid, kHcDim * 2);
    dump(sink, L, "hc_attn_pre", pos0, R, a_pre, kHc * 4);
    dump(sink, L, "hc_attn_post", pos0, R, a_post, kHc * 4);
    dump(sink, L, "hc_attn_comb", pos0, R, a_comb, kHc * kHc * 4);
  }
  if (sub_in) {  // the golden FFN input stream, collapsed again
    inject(sink, L, "mid", pos0, R, mid, kHcDim * 2);
    attn::hc_pre(U(mid), a_pre, R, nullptr, U(yraw), nullptr, st);
  }
}

// Options::l2pf (kernels/l2pf.cu): while the window's collective (1, 2, 4) or the attention (3) leaves DRAM idle, a
// paced prefetch into L2 of the weights layer L's step reads next, on sc. It writes nothing the model reads.
void Model::Impl::l2pf(int win, int L, int R) {
  if (!sc || L >= opt.n_layers) return;
  const LayerW& w = lw[L];
  const int qan = qa_n(rank), kvn = kv_n(rank), qn = q_n(rank), opn = opart_n(rank);
  auto s8 = [](int N, int K) { return (size_t)((N + 31) / 32) * (K / 32); };  // an f8 tensor's scales
  const size_t ix = idx_src(L) ? (size_t)kIdxQ * kQLora : 0;
  const dsk::L2pfTarget t[dsk::kL2pfTargets] = {
      {{w.wqa, w.sqa, w.wkv, w.skv},
       {(size_t)qan * kDim, s8(qan, kDim), (size_t)kvn * kDim, s8(kvn, kDim)}},
      {{w.wqb, w.sqb, w.ix_wqb, w.ix_sqb}, {(size_t)qn * kQLora, s8(qn, kQLora), ix, ix ? s8(kIdxQ, kQLora) : 0}},
      {{w.woa, w.soa}, {(size_t)opn * kWoaK, s8(opn, kWoaK)}},
      {{w.wob, w.sob}, {(size_t)kDim * opn, s8(kDim, opn)}},
      {{w.gate}, {(size_t)kExperts * kDim * 2}},
      // the shared expert (FP8, this rank's kInterPart intermediate columns); only a DSGB10_L2PF plan uses them
      {{w.moe.sh_w1, w.moe.sh_s1, w.moe.sh_w3, w.moe.sh_s3},
       {(size_t)kInterPart * kDim, s8(kInterPart, kDim), (size_t)kInterPart * kDim, s8(kInterPart, kDim)}},
      {{w.moe.sh_w2, w.moe.sh_s2}, {(size_t)kDim * kInterPart, s8(kDim, kInterPart)}}};
  fork(sc);
  const bool coll = win != 3;  // the attention's window has no collective to stop it
  dsk::l2pf_window(t, L, win, R, coll ? ch.ready : nullptr, coll ? ch.seq : nullptr, l2s, sc);
}

// ---- FFN ----------------------------------------------------------------------------------------

// On entry yraw holds hc_pre(mid, attn_pre) before ffn_norm.
void Model::Impl::ffn(int L, int R, bool dumps, Sink* sink, int pos0) {
  const LayerW& w = lw[L];
  float* next_pm = pm[(L + 1) & 1];
  project(mid, L, 1, R);
  ops::mix_local(hc_chunks, R, w.hc_scale[1], w.hc_base[1], next_pm, f_post, f_comb, sa);
  if (dumps) {
    dsk::rmsnorm(yraw, w.ffn_norm, R, kDim, kNormEps, y, nullptr, nullptr, st);
    dump(sink, L, "ffn_in", pos0, R, y, kDim * 2);
  }
  // ffn_norm + the router's 384 logits in one launch (CTA 0 also quantises the normed input for the
  // experts); the MoE runs the top-6 selection itself
  const bool wide = R > kDecodeRows;
  const int wx = wide ? wide_exact() : 0;
  const int* osess = oea_solo() ? nullptr : in_d->sess;  // exact: no re-routing of one session's rows
  const int lx = R > dsk::kLowRows && !wide ? r16_exact() : 0;
  // the wide step's shared expert beside the gate and the router (side stream sb), whenever the wide
  // MoE (moe_prefill) runs; not with DSGB10_WIDE_EXACT's decode MoE (bit 8), which computes the shared expert itself
  const bool wsh = wide && !(wx & 8) && wide_sh();
  auto shared_side = [&] {
    fork(sb);
    dsk::MoePCfg sh;
    sh.phases = 2;
    dsk::moe_prefill(yq, ys, R, ridx, rwts, kExperts, w.moe, moe_pws, ymoe, sb, sh);
  };
  if (lx & 4) {  // exact: the fused gate of a step of at most 8 rows, in two groups
    for (int r0 = 0; r0 < R; r0 += dsk::kLowRows)
      dsk::gemv_bf16_norm(yraw + (size_t)r0 * kDim, w.ffn_norm, kNormEps, std::min<int>(dsk::kLowRows, R - r0), w.gate, kExperts, kDim,
                          gl + (size_t)r0 * kExperts, nullptr, cgate, st, yq + (size_t)r0 * kDim, ys + (size_t)r0 * (kDim / 32));
  } else if (wx & 4) {  // exact: the gate's 16-row GEMV in groups
    dsk::rmsnorm(yraw, w.ffn_norm, R, kDim, kNormEps, y, yq, ys, st, norm_nt(cgate, R));
    if (wsh) shared_side();
    if (wx & 64) {  // exact wide: one read of the gate
      dsk::gemv_bf16_rows(y, R, w.gate, kExperts, kDim, gl, cgate, st);
    } else {
      for (int r0 = 0; r0 < R; r0 += kDecodeRows)
        dsk::gemv_bf16(y + (size_t)r0 * kDim, std::min(kDecodeRows, R - r0), w.gate, kExperts, kDim, gl + (size_t)r0 * kExperts,
                       nullptr, cgate, false, st);
    }
  } else if (wide) {  // wide64: the gate as a GEMM, then router_topk and the grouped prefill MoE (one read of the union)
    dsk::rmsnorm(yraw, w.ffn_norm, R, kDim, kNormEps, y, yq, ys, st, norm_nt(cgate, R));
    if (wsh) shared_side();
    dsk::gemm_bf16_p(y, R, w.gate, kExperts, kDim, gl, st);
  } else if (R > dsk::kLowRows && unfused16()) {  // night: the gate on the normed rows (y is free after the attention)
    dsk::rmsnorm(yraw, w.ffn_norm, R, kDim, kNormEps, y, yq, ys, st, norm_nt(cgate, R));
    dsk::gemv_bf16(y, R, w.gate, kExperts, kDim, gl, nullptr, cgate, false, st);
  } else {
    dsk::gemv_bf16_norm(yraw, w.ffn_norm, kNormEps, R, w.gate, kExperts, kDim, gl, nullptr, cgate, st, yq, ys);
  }
  static const bool has_oea = getenv("DSGB10_OEA") && *getenv("DSGB10_OEA");
  const bool use_ext_route = !wide && !((wx | lx) & 8) && !((wx & 72) == 72) && !has_oea && !route_shift &&
                             R >= ext_route_lo && R <= ext_route_hi;
  if (!wide && !use_ext_route && gate_sep == 1 && R >= gate_sep_lo && R <= gate_sep_hi)
    k_gate_sep<<<R, 128, 0, st>>>(gl, nullptr);  // WOA
  if (route_shift) route_rotate<<<R, 128, 0, st>>>(gl, route_shift, route_group);  // bench only
  if ((wx & 72) == 72) {  // exact wide: the decode MoE's sums over the whole step's union, every expert read once
    static const std::pair<int, int> oea = [] {  // the wide step's re-routing (lossy), as the plain wide body below
      int k0 = 0, kp = 0, mr = 0;
      if (const char* e = getenv("DSGB10_WIDE_OEA")) std::sscanf(e, "%d,%d", &k0, &kp);
      else if (const char* e2 = getenv("DSGB10_OEA")) std::sscanf(e2, "%d,%d,%d", &k0, &kp, &mr);
      return std::make_pair(k0, kp);
    }();
    if (oea.first > 0)
      dsk::router_topk_oea(gl, w.gate_bias, R, kExperts, ridx, rwts, kRouteScale, oea.first, oea.second, st, osess,
                           &in_d->rows);
    else
      dsk::router_topk(gl, w.gate_bias, R, kExperts, ridx, rwts, kRouteScale, st);
    dsk::moe_rows(yq, ys, R, ridx, rwts, w.moe, moe_pws, ymoe, st, wide_gq());
  } else if ((wx | lx) & 8) {  // exact: the decode MoE (its own top-6) in groups of 16 (wide) or 8 rows: each group reads its experts
    const int kDecodeRows = wide ? model::kDecodeRows : dsk::kLowRows;  // the group
    for (int r0 = 0; r0 < R; r0 += kDecodeRows) {
      const int m = std::min(kDecodeRows, R - r0);
      dsk::MoeCfg mc{};
      mc.down = 2;  // TP=3 kInter=768 (kP2=12): <4,1> has 0 spills vs <16,4> 88B spill; 0-ULP bit-identical
      dsk::moe_routed(yq + (size_t)r0 * kDim, ys + (size_t)r0 * (kDim / 32), m, gl + (size_t)r0 * kExperts, w.gate_bias, kExperts,
                      kRouteScale, w.moe, moe_ws, ymoe + (size_t)r0 * kDim, mc, st, ridx + (size_t)r0 * kTopK,
                      rwts + (size_t)r0 * kTopK, osess, &in_d->rows, r0);
    }
  } else if (wide) {
    // wide64: DSGB10_WIDE_OEA=K0,KP (default: DSGB10_OEA's K0,KP when that is set) re-routes the wide step's rows
    // toward the batch's core experts (lossy, as DSGB10_OEA in moe_routed)
    static const std::pair<int, int> oea = [] {
      int k0 = 0, kp = 0, mr = 0;
      if (const char* e = getenv("DSGB10_WIDE_OEA")) std::sscanf(e, "%d,%d", &k0, &kp);
      else if (const char* e2 = getenv("DSGB10_OEA")) std::sscanf(e2, "%d,%d,%d", &k0, &kp, &mr);
      return std::make_pair(k0, kp);
    }();
    if (oea.first > 0)
      dsk::router_topk_oea(gl, w.gate_bias, R, kExperts, ridx, rwts, kRouteScale, oea.first, oea.second, st, osess,
                           &in_d->rows);
    else
      dsk::router_topk(gl, w.gate_bias, R, kExperts, ridx, rwts, kRouteScale, st);
    if (wide_sh()) {  // bucketing + routed up, the shared expert's join, then down (+ combine)
      dsk::MoePCfg mc;
      mc.phases = 1 | 4;
      dsk::moe_prefill(yq, ys, R, ridx, rwts, kExperts, w.moe, moe_pws, ymoe, st, mc);
      join(sb);
      mc.phases = 8 | 16;
      dsk::moe_prefill(yq, ys, R, ridx, rwts, kExperts, w.moe, moe_pws, ymoe, st, mc);
    } else {
      dsk::moe_prefill(yq, ys, R, ridx, rwts, kExperts, w.moe, moe_pws, ymoe, st);
    }
  } else {
    static const bool use_compact = !getenv("DSGB10_MOE_COMPACT") || atoi(getenv("DSGB10_MOE_COMPACT")) != 0;
    static const bool use_union = getenv("DSGB10_ROUTER_UNION") && atoi(getenv("DSGB10_ROUTER_UNION")) != 0;
    dsk::MoeCfg mc{};
    mc.down = 2;  // TP=3 kInter=768 (kP2=12): <4,1> has 0 spills vs <16,4> 88B spill; 0-ULP bit-identical
    mc.down16 = down16_variant();
    if (use_ext_route) {
      mc.compact = use_compact;
      if (use_union && use_compact) {
        mc.route_u = route_u;
        dsk::router_topk_union(gl, w.gate_bias, R, kExperts, ridx, rwts, route_u, kRouteScale, st, ext_route_pdl != 0);
      } else {
        dsk::router_topk(gl, w.gate_bias, R, kExperts, ridx, rwts, kRouteScale, st, ext_route_pdl != 0);
      }
      dsk::moe(yq, ys, R, ridx, rwts, w.moe, moe_ws, ymoe, mc, st);
    } else {
      dsk::moe_routed(yq, ys, R, gl, w.gate_bias, kExperts, kRouteScale, w.moe, moe_ws, ymoe, mc, st, ridx, rwts, osess,
                      &in_d->rows);
    }
  }
  if (route_ring) k_route_copy<<<1, 128, 0, st>>>(ridx, in_d, L, route_ring);
  l2pf(1, L + 1, R);
  join(sa);  // the mixes
  // the experts' partial sums all-reduced, hc_post into the next block's input, and its collapse
  if (wide_ar() && R >= ar_bulk_min(0)) {  // bulk all-reduce + the separate kernels (same bits)
    if (wide_ar2()) {
      comm::allreduce_bulk_f32_bf16(ch, ymoe, sub, (size_t)R * kDim, st);
    } else {
      comm::allreduce_bulk_f32(ch, ymoe, ymoe, (size_t)R * kDim, st);
      ops::f32_to_bf16(ymoe, sub, R * kDim, st);
    }
    attn::hc_post(U(sub), U(mid), f_post, f_comb, R, U(x), st);
    attn::hc_pre(U(x), next_pm, R, nullptr, U(yraw), nullptr, st);
  } else {
    ops::allreduce_hc(ch, ymoe, true, R, mid, f_post, f_comb, next_pm, x, yraw, dumps ? sub : nullptr, st);
  }
  if (dumps) {
    dump(sink, L, "ffn_out", pos0, R, sub, kDim * 2);
    dump(sink, L, "route_idx", pos0, R, ridx, kTopK * 4);
    dump(sink, L, "route_w", pos0, R, rwts, kTopK * 4);
    dump(sink, L, "hc_ffn_pre", pos0, R, next_pm, kHc * 4);
    dump(sink, L, "hc_ffn_post", pos0, R, f_post, kHc * 4);
    dump(sink, L, "hc_ffn_comb", pos0, R, f_comb, kHc * kHc * 4);
    dump(sink, L, "out", pos0, R, x, kHcDim * 2);
    dump(sink, L, "pre_mix", pos0, R, next_pm, kHc * 4);
  }
}

// ---- the step -----------------------------------------------------------------------------------

ops::StepIn& Model::Impl::next_in(uint64_t n, int R, int pos0, const int32_t* tokens, const Sampling& sp) {
  if (R > kMaxSessRows)
    die("model: a step of %d rows of one session (at most %d: config.h kMaxSessRows; more rows need a batch of "
        "several sessions)", R, kMaxSessRows);
  ops::StepIn& in = in_h[n % ops::kInSlots];
  for (int r = 0; r < kMaxRows; ++r) {
    in.tokens[r] = r < R ? tokens[r] : 0;
    const int d = R - 1 - std::min(r, R - 1);  // rows after this one (bench: set_pos_stride)
    in.pos[r] = pos0 + R - 1 - d / pos_group * pos_stride - d % pos_group;
    in.slot[r] = cur_unit;
    in.sess[r] = 0;
  }
  for (ops::StepSamp& s : in.samp) s = samp_of(sp);
  in.rows = R;
  in.nsess = 1;
  in.step = (uint32_t)n;
  in.sbatch = 0;
  return in;
}

uint64_t Model::Impl::launch(int R, int pos0, const int32_t* tokens, const Sampling& sp, uint32_t flags, Sink* sink) {
  if (!bound) die("model: step before bind");
  const int pos_last = pos0 + R - 1;
  if (R < 1 || R > kMaxRows || pos0 < 0 || pos_last >= slot_ctx_[cur_slot] ||
      pos_last - (R - 1) / pos_group * pos_stride - (R - 1) % pos_group < 0)
    die("model: bad step R=%d pos0=%d", R, pos0);
  if (opt.first_layer > 0 && !(flags & kFlagInject) && (flags & (kFlagDump | kFlagLogits)))
    die("model: starting at layer %d needs golden injection", opt.first_layer);
  bool device_tokens = false;
  for (int r = 0; r < R; ++r) device_tokens |= tokens[r] < 0;
  if (device_tokens && (flags & ~kFlagProfile)) die("model: golden checks need the step's tokens");
  const uint64_t n = n_steps;
  if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);  // its StepIn slot has been read
  ops::StepIn& in = next_in(n, R, pos0, tokens, sp);
  if (store) {
    const uint64_t seq[2] = {e_seq + 1, e_seq + 2};
    e_seq += 2;
    in.e_wait[0] = seq[0], in.e_wait[1] = seq[1];
    if (device_tokens) {
      if (late.on) die("model: two steps wait for their tokens");
      late.on = true, late.any = false, late.batch = false;
      late.pos0 = pos0, late.R = R, late.seq[0] = seq[0], late.seq[1] = seq[1];
    } else {
      if (late.on) die("model: a step waits for its tokens");
      if (n) wait_done(n - 1);  // the previous step has read the Engram buffers
      hist.resize(pos0);
      for (int r = 0; r < R; ++r) hist.push_back(tokens[r]);
      engram_prepare(pos0, R, seq);
    }
  }
  return run_step(n, R, scan_ctx(pos_last), flags, sink, pos0);
}

uint64_t Model::Impl::launch_batch(const Batch& b) {
  if (!bound) die("model: step before bind");
  const int R = b.R;
  if (R < 1 || R > kMaxRows || b.nsess < 1 || b.nsess > ops::kMaxSess || b.sess[0] != 0 || b.sess[R - 1] != b.nsess - 1)
    die("model: a batch step of %d rows, %d sessions", R, b.nsess);
  if (opt.first_layer > 0 && !(b.flags & kFlagInject) && (b.flags & (kFlagDump | kFlagLogits)))
    die("model: starting at layer %d needs golden injection", opt.first_layer);
  bool device_tokens = false;
  int pos_last = 0;
  for (int r = 0; r < R; ++r) {
    const bool same = r > 0 && b.sess[r] == b.sess[r - 1];  // the session of the row before
    bool ok = b.slot[r] >= 0 && b.slot[r] < nslots && b.pos[r] >= 0 && b.pos[r] < slot_ctx_[b.slot[r]];
    if (r > 0 && !same) ok &= b.sess[r] == b.sess[r - 1] + 1;
    if (same) ok &= b.slot[r] == b.slot[r - 1] && b.pos[r] == b.pos[r - 1] + 1;
    int run = 1;  // the session's rows so far: at most kMaxSessRows (config.h: attn's race past it)
    while (run <= r && b.sess[r - run] == b.sess[r]) ++run;
    static const bool tf_sessrows = getenv("DSGB10_TF_SESSROWS") != nullptr;  // exact: batch-tf tests of long runs
    if (run > kMaxSessRows && !tf_sessrows)
      die("model: a batch step with %d rows of one session (at most %d: config.h kMaxSessRows)", run, kMaxSessRows);
    for (int q = 0; q < r; ++q) ok &= b.sess[q] == b.sess[r] || b.slot[q] != b.slot[r];  // a slot each
    if (!ok) die("model: batch row %d: position %d, slot %d, session %d", r, b.pos[r], b.slot[r], b.sess[r]);
    device_tokens |= b.tokens[r] < 0;
    pos_last = std::max(pos_last, b.pos[r]);
  }
  if (device_tokens && (b.flags & ~kFlagProfile)) die("model: golden checks need the batch step's tokens");
  const uint64_t n = n_steps;
  if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);  // its StepIn slot has been read
  ops::StepIn& in = in_h[n % ops::kInSlots];
  for (int r = 0; r < kMaxRows; ++r) {  // the entries past R repeat the last row's
    const int q = std::min(r, R - 1);
    in.tokens[r] = r < R ? b.tokens[r] : 0;
    in.pos[r] = b.pos[q], in.slot[r] = unit_of[b.slot[q]], in.sess[r] = b.sess[q];
  }
  for (int k = 0; k < ops::kMaxSess; ++k) in.samp[k] = samp_of(b.sp[std::min(k, b.nsess - 1)]);
  in.rows = R;
  in.nsess = b.nsess;
  in.step = (uint32_t)n;
  in.sbatch = 0;
  if (store) {
    const uint64_t seq[2] = {e_seq + 1, e_seq + 2};
    e_seq += 2;
    in.e_wait[0] = seq[0], in.e_wait[1] = seq[1];
    if (late.on) die("model: a step waits for its tokens");
    if (device_tokens) {
      late.on = true, late.any = false, late.batch = true;
      late.pos0 = b.pos[0], late.R = R, late.seq[0] = seq[0], late.seq[1] = seq[1];
      std::copy(b.pos, b.pos + kMaxRows, late.pos);
      std::copy(in.slot, in.slot + kMaxRows, late.slot);  // units
    } else {
      if (n) wait_done(n - 1);  // the previous step has read the Engram buffers
      engram_rows(R, b.tokens, b.pos, in.slot, seq);
    }
  }
  return run_step(n, R, scan_ctx(pos_last), b.flags, b.sink, b.pos[0]);
}

uint64_t Model::Impl::run_step(uint64_t n, int R, int ctx, uint32_t flags, Sink* sink, int pos0) {
  // Golden checks run eagerly. Rank 0's dumps add no collectives, so the other ranks may still replay.
  uint32_t eager = flags & (kFlagInject | kFlagInjectSub | kFlagLogits);
  if (rank == 0 && sink) eager |= flags & kFlagDump;
  const int slot = (int)(n % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  if (opt.graphs && !eager && warm[R]) {
    CUDA_CHECK(cudaGraphLaunch(graph(R, ctx), st));
  } else {
    forward(R, ctx, flags, sink, pos0);
    warm[R] = true;  // the kernels' one-time setup (smem attributes) has run outside a capture
  }
  CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
  n_steps = n + 1;
  return n;
}

void Model::Impl::engram_late(int pos0, int R, const int32_t* tokens) {
  if (!store) return;
  if (!late.on || late.batch || (!late.any && (late.pos0 != pos0 || late.R != R)))
    die("model: engram_late(%d, %d) for a step at %d, %d rows", pos0, R, late.on ? late.pos0 : -1, late.R);
  if (R < 1 || R > kMaxRows) die("model: engram_late(%d, %d)", pos0, R);
  if (n_steps >= 2) wait_done(n_steps - 2);  // the step before it has read the Engram buffers
  hist.resize(pos0);
  for (int r = 0; r < R; ++r) hist.push_back(tokens[r]);
  engram_prepare(pos0, R, late.seq);
  late.on = false;
}

void Model::Impl::engram_late_batch(const int32_t* tokens) {
  if (!store) return;
  if (!late.on || !late.batch || late.any) die("model: engram_late_batch with no batch step waiting for its tokens");
  if (n_steps >= 2) wait_done(n_steps - 2);  // the step before it has read the Engram buffers
  engram_rows(late.R, tokens, late.pos, late.slot, late.seq);
  late.on = false;
}

// B3: a batch verify step's rows, as the device lays them out (spec.cu k_spec_in_batch), from the host's
// copy of the step before's choices
void Model::Impl::engram_late_rows(int R, const int32_t* tok, const int32_t* pos, const int32_t* slot) {
  if (!store) return;
  if (!late.on || !late.batch || !late.any) die("model: engram_late_rows with no batch verify step waiting for its tokens");
  if (R < 1 || R > kMaxRows) die("model: engram_late_rows(%d)", R);
  if (n_steps >= 2) wait_done(n_steps - 2);  // the step before it has read the Engram buffers
  int32_t u[kMaxRows];  // the server's slots -> units
  for (int r = 0; r < R; ++r) u[r] = unit_of[slot[r]];
  engram_rows(R, tok, pos, u, late.seq, ops::spec_body_rows(R));  // wide64: the bucket's rows
  late.on = false;
}

const ops::SampleOut& Model::Impl::wait(uint64_t n) {
  if (n >= n_steps) die("model: wait for step %llu, %llu launched", (unsigned long long)n, (unsigned long long)n_steps);
  const ops::SampleOut& o = out_h[n % ops::kOutSlots];
  const uint32_t want = (uint32_t)n + 1;
  for (;;) {
    const uint32_t s = __atomic_load_n(&o.seq, __ATOMIC_ACQUIRE);
    if (s == want) break;
    if ((int32_t)(s - want) > 0) die("model: the sample of step %llu was overwritten", (unsigned long long)n);
  }
  n_done = std::max(n_done, n + 1);
  last_n = n;
  if (route_f) {
    RouteRec r;
    CUDA_CHECK(cudaMemcpy(&r, route_ring + n % kRouteRing, sizeof r, cudaMemcpyDeviceToHost));
    if (r.step == (uint32_t)n) fwrite(&r, sizeof r, 1, route_f), fflush(route_f);
  }
  return o;
}

cudaGraphNode_t Model::Impl::add_exact_recover_node(cudaGraph_t g, const std::vector<cudaGraphNode_t>& deps,
                                                    cudaGraphConditionalHandle h_exact, ops::SpecState* ss) {
  cudaGraphNodeParams ep{};
  ep.type = cudaGraphNodeTypeConditional;
  ep.conditional.handle = h_exact;
  ep.conditional.type = cudaGraphCondTypeIf;
  ep.conditional.size = 1;
  cudaGraphNode_t enode = nullptr;
  CUDA_CHECK(cudaGraphAddNode(&enode, g, deps.data(), nullptr, deps.size(), &ep));
  cudaGraph_t cap = nullptr;
  CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, ep.conditional.phGraph_out[0], nullptr, nullptr, 0,
                                           cudaStreamCaptureModeThreadLocal));
  ops::sample_exact_recover(ch, logits, lgath, in_d, out_h, fb, ss, exact_sample_ctx(h_exact, true), st);
  CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  return enode;
}

cudaGraphExec_t Model::Impl::ensure_sample_graph(int max_rows) {
  auto it = sample_graphs.find(max_rows);
  if (it != sample_graphs.end()) return it->second;
  cudaGraph_t g, cap;
  CUDA_CHECK(cudaGraphCreate(&g, 0));
  cudaGraphConditionalHandle h_exact{};
  CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_exact, g, 0, cudaGraphCondAssignDefault));
  CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
  ops::sample(ch, logits, vocab_lo(rank), in_d, ctl_h, out_h, fb, samp_ctr, st, nullptr, max_rows, {},
              exact_sample_ctx(h_exact, true));
  cudaStreamCaptureStatus cs;
  const cudaGraphNode_t* deps = nullptr;
  size_t nd = 0;
  CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
  const std::vector<cudaGraphNode_t> sdeps(deps, deps + nd);
  CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  add_exact_recover_node(g, sdeps, h_exact, nullptr);
  cudaGraphExec_t e;
  CUDA_CHECK(cudaGraphInstantiate(&e, g, cudaGraphInstantiateFlagUseNodePriority));
  CUDA_CHECK(cudaGraphDestroy(g));
  return sample_graphs.emplace(max_rows, e).first->second;
}

void Model::Impl::run_sample_eager(int max_rows) {
  CUDA_CHECK(cudaGraphLaunch(ensure_sample_graph(max_rows), st));
}

cudaGraphExec_t Model::Impl::graph(int R, int ctx) {
  const auto key = std::make_pair(R, ctx);
  const auto it = graphs.find(key);
  if (it != graphs.end()) return it->second;
  cudaGraph_t g, cap;
  CUDA_CHECK(cudaGraphCreate(&g, 0));
  cudaGraphConditionalHandle h_exact{};
  CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_exact, g, 0, cudaGraphCondAssignDefault));
  CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
  // copy drafts, test only (DSGB10_TF_SOLO=1 with DSGB10_EXACT_SOLO; the tool's teacher-forced runs of ONE session, --batch-tf with
  // DSGB10_TF_SESSROWS): a wide given step runs what the batch step graph's solo bodies run. Never set in serve.
  static const bool tf_solo = getenv("DSGB10_TF_SOLO") && atoi(getenv("DSGB10_TF_SOLO")) > 0;
  g_xbody = tf_solo && exact_solo() && R > kDecodeRows;
  ops::step_in(in_h, in_ctr, fb, in_d, st);
  forward_rows(R, ctx, 0, nullptr, 0);
  ops::sample(ch, logits, vocab_lo(rank), in_d, ctl_h, out_h, fb, samp_ctr, st, nullptr, ops::row_budget(R), {},
              exact_sample_ctx(h_exact, true));
  g_xbody = false;
  cudaStreamCaptureStatus cs;
  const cudaGraphNode_t* deps = nullptr;
  size_t nd = 0;
  CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
  const std::vector<cudaGraphNode_t> sdeps(deps, deps + nd);
  CUDA_CHECK(cudaStreamEndCapture(st, &cap));
  add_exact_recover_node(g, sdeps, h_exact, nullptr);
  cudaGraphExec_t e;
  CUDA_CHECK(cudaGraphInstantiate(&e, g, cudaGraphInstantiateFlagUseNodePriority));
  CUDA_CHECK(cudaGraphDestroy(g));
  graphs.emplace(key, e);
  return e;
}

void Model::Impl::forward(int R, int ctx, uint32_t flags, Sink* sink, int pos0) {
  ops::step_in(in_h, in_ctr, fb, in_d, st);
  forward_rows(R, ctx, flags, sink, pos0);
  // the sampler's grid by the row budget: a step of at most 8 rows launches what it did before B4
  run_sample_eager(ops::row_budget(R));
}

// ---- stack4 + neon: the certified head (greedy, untruncated Gumbel-max, and certified top-p; R <= 16) --------------
namespace {
constexpr int kCertRowsCta = 16;                       // the head GEMV's output rows per CTA (chead: mt 2, wn 1)
constexpr int kCertCtas = kVocabPart / kCertRowsCta;
constexpr int kCertMaskBytes = (kCertCtas + 3) / 4 * 4;  // 32-bit aligned for atomicOr in k_cert_mask
constexpr int kCertRows = kDecodeRows;                 // 16: supports C=1 (1..8) and batch (1..16)
static_assert(kVocabPart % kCertRowsCta == 0 && vocab_n(kRanks - 1) % kCertRowsCta == 0 &&
              kMaxSessRows <= kCertRows && (kCertRows % 2 == 0), "cert");

// Must stay bit-identical to sample.cu's mix64 / gumbel!
__device__ __forceinline__ uint64_t cert_mix64(uint64_t x) {
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  x *= 0x94D049BB133111EBull;
  x ^= x >> 32;
  return x;
}
__device__ __forceinline__ float cert_gumbel(uint64_t h) {
  const float x = fminf(((float)(h >> 32) + 0.5f) * 2.3283064365386963e-10f, 0.99999994f);
  return -logf(-log1pf(-x));
}

// Row b = blockIdx.x: xn[b] = an upper bound of ||x_b||_2 (x the normed final hidden); cand[b] = this rank's largest
// lower bound of a logit (Mode 0 greedy & Mode 2 top-p) or Gumbel-perturbed logit/T (Mode 1 untruncated Gumbel).
// Block 0 clears the CTA mask and counts the step.
__global__ void __launch_bounds__(1024) k_cert_lo(const float* C, const bf16* x, const float* B, const ops::StepIn* in,
                                                  int R, int vocab0, int vlen, float* xn, comm::ArgMax* cand,
                                                  uint8_t* mask, uint32_t* stats, float bscale) {
  __shared__ float sv[32];
  __shared__ int si[32];
  const int b = blockIdx.x, t = threadIdx.x, warp = t >> 5, lane = t & 31;
  if (b == 0) {
    for (int i = t; i < kCertCtas; i += 1024) mask[i] = 0;
    if (t == 0) stats[0] += 1;
  }
  if (b >= R) {
    if (t == 0) cand[b] = comm::ArgMax{-INFINITY, INT_MAX};
    return;
  }
  float s = 0.f;
  for (int i = t; i < kDim; i += 1024) {
    const float v = __bfloat162float(x[(size_t)b * kDim + i]);
    s = fmaf(v, v, s);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if (lane == 0) sv[warp] = s;
  __syncthreads();
  if (warp == 0) {
    float a = sv[lane];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if (lane == 0) {
      const float nv = sqrtf(a) * 1.001f * bscale;
      sv[0] = nv;
      xn[b] = nv;
    }
  }
  __syncthreads();
  const float n = sv[0];
  __syncthreads();
  const ops::StepSamp sp = in->samp[min(max(in->sess[b], 0), ops::kMaxSess - 1)];
  const float temp = sp.temperature;
  const bool greedy = !(temp > 0.f);
  const int top_k = sp.top_k > 0 ? (sp.top_k & (ops::kSampGumbel - 1)) : 0;
  const bool mode1 = !greedy && top_k == 0 && sp.top_p >= 1.f;
  const float invT = greedy ? 1.f : 1.f / temp;
  const uint64_t base = cert_mix64(sp.seed) ^ ((uint64_t)(uint32_t)in->pos[b] * 0x9E3779B97F4A7C15ull);
  const float* c = C + (size_t)b * vlen;
  float m = -INFINITY;
  int mi = INT_MAX;
  if (mode1) {
    for (int i = t; i < vlen; i += 1024) {
      const int id = vocab0 + i;
      const float g = cert_gumbel(cert_mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull));
      const float lo = (c[i] - n * B[i]) * invT + g;
      if (lo > m) m = lo, mi = id;
    }
  } else {
    for (int i = t; i < vlen; i += 1024) {
      const float lo = c[i] - n * B[i];
      if (lo > m) m = lo, mi = vocab0 + i;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float om = __shfl_xor_sync(0xffffffffu, m, o);
    const int omi = __shfl_xor_sync(0xffffffffu, mi, o);
    if (om > m || (om == m && omi < mi)) m = om, mi = omi;
  }
  if (lane == 0) sv[warp] = m, si[warp] = mi;
  __syncthreads();
  if (warp == 0) {
    m = sv[lane], mi = si[lane];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float om = __shfl_xor_sync(0xffffffffu, m, o);
      const int omi = __shfl_xor_sync(0xffffffffu, mi, o);
      if (om > m || (om == m && omi < mi)) m = om, mi = omi;
    }
    if (lane == 0) {
      const float slack = mode1 ? (1e-3f * invT + 1e-4f) : 1e-3f;
      cand[b] = comm::ArgMax{m - slack, mi};
    }
  }
}
// Row b: marks every 16-row CTA that may contribute to the certified exact winner (Mode 0 greedy, Mode 1 untruncated
// Gumbel-max, or Mode 2 top-p nucleus above M_lo - delta). Sets logits to -INFINITY for pruned CTAs.
__global__ void __launch_bounds__(1024) k_cert_mask(const float* C, const float* B, const float* xn,
                                                    const comm::ArgMax* g, const ops::StepIn* in, int R, int vocab0,
                                                    int vlen, float* logits, uint8_t* mask, uint32_t* stats, int force,
                                                    float delta_scale) {
  const int b = blockIdx.x, t = threadIdx.x;
  if (b >= R) return;
  const float T = g[b].v, n = xn[b];
  const bool forced = force > 0 && stats[0] % (uint32_t)force == 0;
  const bool all = forced || !(fabsf(T) < INFINITY) || !(n < INFINITY);
  if (b == 0 && t == 0 && forced) stats[6] += 1;
  const ops::StepSamp sp = in->samp[min(max(in->sess[b], 0), ops::kMaxSess - 1)];
  const float temp = sp.temperature;
  const bool greedy = !(temp > 0.f);
  const int top_k = sp.top_k > 0 ? (sp.top_k & (ops::kSampGumbel - 1)) : 0;
  const bool mode1 = !greedy && top_k == 0 && sp.top_p >= 1.f;
  const bool mode2 = !greedy && top_k == 0 && sp.top_p < 1.f;
  const float invT = greedy ? 1.f : 1.f / temp;
  const uint64_t base = cert_mix64(sp.seed) ^ ((uint64_t)(uint32_t)in->pos[b] * 0x9E3779B97F4A7C15ull);
  const float* c = C + (size_t)b * vlen;
  float* l = logits + (size_t)b * vlen;
  uint32_t* mask_u32 = reinterpret_cast<uint32_t*>(mask);
  const int lane = t & 31;
  const uint32_t half_mask = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
  if (mode1) {
    const float slack = 1e-3f * invT + 1e-4f;
    for (int i0 = 0; i0 < vlen; i0 += 1024) {
      const int i = i0 + t;
      const bool in_b = i < vlen;
      bool hit = false;
      if (in_b) {
        l[i] = -INFINITY;
        if (all) {
          hit = true;
        } else {
          const int id = vocab0 + i;
          const float gval = cert_gumbel(cert_mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull));
          hit = !((c[i] + n * B[i]) * invT + gval + slack < T);
        }
      }
      if (__any_sync(half_mask, hit) && (lane & 15) == 0 && in_b) {
        const int grp = i / kCertRowsCta;
        atomicOr(mask_u32 + (grp >> 2), 1u << (8 * (grp & 3)));
      }
    }
  } else {
    const float thresh = mode2 ? (T - fmaxf(7.5f, delta_scale * temp)) : T;
    for (int i0 = 0; i0 < vlen; i0 += 1024) {
      const int i = i0 + t;
      const bool in_b = i < vlen;
      bool hit = false;
      if (in_b) {
        l[i] = -INFINITY;
        hit = all || !(c[i] + n * B[i] + 1e-3f < thresh);
      }
      if (__any_sync(half_mask, hit) && (lane & 15) == 0 && in_b) {
        const int grp = i / kCertRowsCta;
        atomicOr(mask_u32 + (grp >> 2), 1u << (8 * (grp & 3)));
      }
    }
  }
}
__global__ void __launch_bounds__(1024) k_cert_check(const float* logits, const float* l2, const float* C, const float* B,
                                                     const float* xn, int R, int vlen, const uint8_t* mask,
                                                     uint32_t* stats, const comm::ArgMax* g) {
  __shared__ float sv[1024], sw[1024], sr[1024];
  __shared__ int si[1024], sj[1024];
  const int b = blockIdx.x, t = threadIdx.x;
  const int ctas = vlen / kCertRowsCta;
  if (b == 0) {
    int cnt = 0;
    for (int i = t; i < ctas; i += 1024) cnt += mask[i] != 0;
    si[t] = cnt;
    __syncthreads();
    if (t == 0) {
      int tot = 0;
      for (int i = 0; i < 1024; ++i) tot += si[i];
      stats[3] += (uint32_t)tot;
      if ((uint32_t)tot > stats[5]) stats[5] = (uint32_t)tot;
    }
    __syncthreads();
  }
  if (b >= R) return;
  const float* a = logits + (size_t)b * vlen;
  const float* e = l2 + (size_t)b * vlen;
  const float* c = C + (size_t)b * vlen;
  const float n = xn[b];
  float m1 = -INFINITY, m2 = -INFINITY, rt = 0.f;
  int i1 = INT_MAX, i2 = INT_MAX;
  for (int i = t; i < vlen; i += 1024) {
    if (a[i] > m1) m1 = a[i], i1 = i;
    if (e[i] > m2) m2 = e[i], i2 = i;
    rt = fmaxf(rt, fabsf(c[i] - e[i]) / (n * B[i]));
  }
  sv[t] = m1, si[t] = i1, sw[t] = m2, sj[t] = i2, sr[t] = rt;
  __syncthreads();
  if (t == 0) {
    for (int i = 1; i < 1024; ++i) {
      if (sv[i] > m1 || (sv[i] == m1 && si[i] < i1)) m1 = sv[i], i1 = si[i];
      if (sw[i] > m2 || (sw[i] == m2 && sj[i] < i2)) m2 = sw[i], i2 = sj[i];
      rt = fmaxf(rt, sr[i]);
    }
    atomicAdd(stats + 1, 1u);
    const bool same = __float_as_uint(m1) == __float_as_uint(m2) && i1 == i2;
    if (same) atomicAdd(stats + 7, 1u);
    else if (!(m2 < g[b].v)) atomicAdd(stats + 2, 1u);
    atomicMax(stats + 4, __float_as_uint(rt));
  }
}
}  // namespace

ops::CertSample Model::Impl::cert_sample_ctx(cudaGraphConditionalHandle h_fb, bool has_hfb, bool fb_switch,
                                             int /*max_r*/) const {
  ops::CertSample cs{};
  if (!cert.on) return cs;
  cs.active = cert.active;
  cs.clog = cert.clog;
  cs.B = cert.B;
  cs.B4 = cert.B4;
  cs.fp4_max_r = cert.fp4_max_r;
  cs.xn = cert.xn;
  cs.mask = cert.mask;
  cs.gcand = cert.gcand;
  cs.fb_flag = cert.fb_flag;
  cs.stats = cert.stats;
  cs.h_fb = h_fb;
  cs.has_hfb = has_hfb;
  cs.fb_switch = fb_switch;
  return cs;
}

void Model::Impl::cert_head(int R) {
  if (R > kCertRows) die("model: a certified body of %d rows", R);
  const int vn = vocab_n(rank), v0 = vocab_lo(rank);
  const int ncand = R <= dsk::kLowRows ? dsk::kLowRows : kCertRows;
  const bool fp4 = cert.h4 && cert.B4 && R <= cert.fp4_max_r;
  const float* Bptr = fp4 ? cert.B4 : cert.B;
  dsk::rmsnorm(yraw, norm_w, R, kDim, kNormEps, hfin, nullptr, nullptr, st, 32 * chead.wn * chead.wk);
  if (fp4)
    dsk::gemv_fp4w_f32(hfin, R, cert.h4, cert.h4s, vn, kDim, cert.clog, dsk::GemvCfg{2, 1, 8}, st);
  else
    dsk::gemv_fp8w_f32(hfin, R, cert.h8, cert.h8s, vn, kDim, cert.clog, dsk::GemvCfg{2, 1, 8}, st);
  attn::launch(k_cert_lo, dim3(ncand), dim3(1024), 0, st, false, (const float*)cert.clog, (const bf16*)hfin,
               (const float*)Bptr, (const ops::StepIn*)in_d, R, v0, vn, cert.xn, cert.cand, cert.mask,
               cert.stats, cert.bscale);
  comm::argmax_rows(ch, cert.cand, cert.gcand, ncand, st);  // COLLECTIVE: each row's threshold over the ranks
  attn::launch(k_cert_mask, dim3(ncand), dim3(1024), 0, st, false, (const float*)cert.clog, (const float*)Bptr,
               (const float*)cert.xn, (const comm::ArgMax*)cert.gcand, (const ops::StepIn*)in_d, R, v0, vn,
               logits, cert.mask, cert.stats, cert.force, cert.delta_scale);
  static const bool reuse_hfin = !getenv("DSGB10_CERT_REUSE_HFIN") || atoi(getenv("DSGB10_CERT_REUSE_HFIN")) != 0;
  if (reuse_hfin)
    dsk::gemv_bf16x_masked(hfin, R, head, vn, kDim, logits, chead, cert.mask, st);
  else
    dsk::gemv_bf16x_norm_masked(yraw, norm_w, kNormEps, R, head, vn, kDim, logits, chead, cert.mask, st);
  if (cert.check) {
    dsk::gemv_bf16x_norm(yraw, norm_w, kNormEps, R, head, vn, kDim, cert.logits2, nullptr, chead, st);
    attn::launch(k_cert_check, dim3(ncand), dim3(1024), 0, st, false, (const float*)logits, (const float*)cert.logits2,
                 (const float*)cert.clog, (const float*)Bptr, (const float*)cert.xn, R, vn, (const uint8_t*)cert.mask,
                 cert.stats, (const comm::ArgMax*)cert.gcand);
  }
}

void Model::Impl::cert_setup(const uint8_t* head_raw, const uint8_t* q, const uint8_t* s, const uint8_t* q4,
                             const uint8_t* s4) {
  const char* e = getenv("DSGB10_CERT");
  if (!e || atoi(e) == 0) return;
  if (getenv("DSGB10_RELAX") || getenv("DSGB10_RELAX_P")) die("model: DSGB10_CERT with a relaxed accept");
  const int vn = vocab_n(rank);
  double* acc = dalloc<double>((size_t)3 * vn);
  CUDA_CHECK(cudaMemsetAsync(acc, 0, (size_t)3 * vn * 8, st));
  dspark::head_fp8_bound(head_raw, q, s, acc, st, vn);
  sync();
  std::vector<double> h((size_t)3 * vn);
  CUDA_CHECK(cudaMemcpy(h.data(), acc, h.size() * 8, cudaMemcpyDeviceToHost));
  std::vector<float> B(vn);
  double sum = 0, mx = 0;
  for (int v = 0; v < vn; ++v) {
    const double b = 1.001 * (std::sqrt(h[3 * v]) + kDim * 0x1p-21 * (std::sqrt(h[3 * v + 1]) + std::sqrt(h[3 * v + 2])));
    B[v] = std::nextafter((float)b, INFINITY);
    sum += b, mx = std::max(mx, b);
  }
  cert.B = dalloc<float>(vn);
  CUDA_CHECK(cudaMemcpy(cert.B, B.data(), (size_t)vn * 4, cudaMemcpyHostToDevice));
  cert.h8 = q, cert.h8s = s;
  const int fp4_env = getenv("DSGB10_CERT_FP4") ? atoi(getenv("DSGB10_CERT_FP4")) : 0;
  double sum4 = 0, mx4 = 0;
  if (fp4_env > 0 && q4 && s4) {
    CUDA_CHECK(cudaMemsetAsync(acc, 0, (size_t)3 * vn * 8, st));
    dspark::head_fp4_bound(head_raw, q4, s4, acc, st, vn);
    sync();
    CUDA_CHECK(cudaMemcpy(h.data(), acc, h.size() * 8, cudaMemcpyDeviceToHost));
    for (int v = 0; v < vn; ++v) {
      const double b = 1.001 * (std::sqrt(h[3 * v]) + kDim * 0x1p-21 * (std::sqrt(h[3 * v + 1]) + std::sqrt(h[3 * v + 2])));
      B[v] = std::nextafter((float)b, INFINITY);
      sum4 += b, mx4 = std::max(mx4, b);
    }
    cert.B4 = dalloc<float>(vn);
    CUDA_CHECK(cudaMemcpy(cert.B4, B.data(), (size_t)vn * 4, cudaMemcpyHostToDevice));
    cert.h4 = q4, cert.h4s = s4;
    cert.fp4_max_r = std::min(fp4_env, kCertRows);
  }
  CUDA_CHECK(cudaFree(acc));
  cert.clog = dalloc<float>((size_t)kCertRows * kVocabPart);
  cert.xn = dalloc<float>(kCertRows);
  cert.cand = dalloc<comm::ArgMax>(kCertRows);
  cert.gcand = dalloc<comm::ArgMax>(kCertRows);
  cert.mask = dalloc<uint8_t>(kCertMaskBytes);
  CUDA_CHECK(cudaMemsetAsync(cert.mask, 0, kCertMaskBytes, st));
  cert.stats = dalloc<uint32_t>(8);
  cert.active = dalloc<uint32_t>(1);
  cert.fb_flag = dalloc<uint32_t>(1);
  CUDA_CHECK(cudaMemset(cert.stats, 0, 32));
  CUDA_CHECK(cudaMemset(cert.active, 0, 4));
  CUDA_CHECK(cudaMemset(cert.fb_flag, 0, 4));
  CUDA_CHECK(cudaMemset(cert.mask, 0, kCertCtas));
  cert.check = getenv("DSGB10_CERT_CHECK") && atoi(getenv("DSGB10_CERT_CHECK")) != 0;
  if (cert.check) cert.logits2 = dalloc<float>((size_t)kCertRows * kVocabPart);
  cert.force = getenv("DSGB10_CERT_FORCE") ? atoi(getenv("DSGB10_CERT_FORCE")) : 0;
  cert.bscale = getenv("DSGB10_CERT_BSCALE") ? (float)atof(getenv("DSGB10_CERT_BSCALE")) : 1.f;
  if (!(cert.bscale >= 1.f)) die("model: DSGB10_CERT_BSCALE below 1");
  cert.delta_scale = getenv("DSGB10_CERT_DELTA") ? (float)atof(getenv("DSGB10_CERT_DELTA")) : 10.5f;
  cert.on = true;
  std::fprintf(stderr, "cert: rank %d: certified head on (FP8 bound mean %.4f max %.4f; MXFP4 R<=%d bound mean %.4f max %.4f; delta %.1f; check %d force %d bscale %g)\n",
               rank, sum / vn, mx, cert.fp4_max_r, sum4 / vn, mx4, cert.delta_scale, (int)cert.check, cert.force, cert.bscale);
}

void Model::Impl::forward_body(int R, int ctx, uint32_t flags, Sink* sink, int pos0) {
  const bool lead = rank == 0 && sink;
  const bool inj = flags & kFlagInject, sub_in = flags & kFlagInjectSub, dumps = (flags & kFlagDump) && lead;
  ops::embed(embed, tok_d, R, x, pm[0], st);
  // Each sublayer starts from yraw, its input collapsed by the pre mix but not yet normed: the
  // all-reduce kernel ending the previous sublayer makes it; here only where the stream changed since.
  for (int L = opt.first_layer; L < opt.n_layers; ++L) {
    bool fresh = L == opt.first_layer;
    if (inj && L > 0) {  // golden block inputs
      inject(sink, L, "x", pos0, R, x, kHcDim * 2);
      inject(sink, L, "pre_mix", pos0, R, pm[L & 1], kHc * 4);
      fresh = true;
    }
    if (engram_layer(L) && store) {
      engram_apply(L, R);
      if (dumps) dump(sink, L, "engram_out", pos0, R, x, kHcDim * 2);
      fresh = true;
    }
    if (mh_on && L >= kSpecLayer0) spec_hidden(L, R);  // DSpark's main_hidden: the layer's input stream
    if (fresh) attn::hc_pre(U(x), pm[L & 1], R, nullptr, U(yraw), nullptr, st);
    attention(L, R, ctx, dumps, sub_in, sink, pos0);
    ffn(L, R, dumps, sink, pos0);
  }
  if (sc) join(sc);
}

void Model::Impl::forward_head(int R, bool use_cert, uint32_t flags, Sink* sink, int pos0) {
  const bool lead = rank == 0 && sink;
  const bool dumps = (flags & kFlagDump) && lead;
  // final norm (fused into the vocab-split head; yraw is the final collapse) and the sampling
  if (dumps) {
    dsk::rmsnorm(yraw, norm_w, R, kDim, kNormEps, hfin, nullptr, nullptr, st);
    dump(sink, -1, "final_pre_norm", pos0, R, yraw, kDim * 2);
    dump(sink, -1, "final_hidden", pos0, R, hfin, kDim * 2);
  }
  // wide64: DSGB10_HEADG (default on; 0: off) runs a wide step's head in one read of the weights (the coded-head
  // GEMM, dsk::gemv_bf16_norm_rows: the same bits as the 16-row groups below)
  const int vn = vocab_n(rank);
  static const bool headg = !getenv("DSGB10_HEADG") || atoi(getenv("DSGB10_HEADG")) != 0;
  if (use_cert) cert_head(R);  // certified head (greedy, untruncated Gumbel, certified top-p; R <= 16)
  else if (R > kDecodeRows && headg) {
    static const bool headpre = getenv("DSGB10_HEADG") && atoi(getenv("DSGB10_HEADG")) >= 2;
    // hfin [rows][kDim] is otherwise only the dumps' final_hidden
    dsk::gemv_bf16_norm_rows(yraw, norm_w, kNormEps, R, head, head_coded, vn, kDim, logits, chead, st,
                             headpre && !dumps ? hfin : nullptr);
  } else
  for (int r0 = 0, hg = R > dsk::kLowRows && R <= kDecodeRows && (r16_exact() & 32) ? dsk::kLowRows : kDecodeRows; r0 < R; r0 += hg) {  // wide64: the head GEMVs in groups of kDecodeRows rows (exact: of 8)
    const int m = std::min(hg, R - r0);
    const bf16* hin = yraw + (size_t)r0 * kDim;
    float* lo = logits + (size_t)r0 * vn;
    if (head_coded) dsk::gemv_bf16x_norm(hin, norm_w, kNormEps, m, head, vn, kDim, lo, nullptr, chead, st);
    else dsk::gemv_bf16_norm(hin, norm_w, kNormEps, m, head, vn, kDim, lo, nullptr, chead, st);
  }
  if (flags & kFlagLogits) {
    comm::allgather(ch, logits, lgath, (size_t)R * kVocabPart * 4, st);
    if (lead) {
      sync();
      std::vector<float> g((size_t)kRanks * R * kVocabPart), full((size_t)R * kVocab);
      CUDA_CHECK(cudaMemcpy(g.data(), lgath, g.size() * 4, cudaMemcpyDeviceToHost));
      for (int r = 0; r < kRanks; ++r) {
        const int rvn = vocab_n(r), rlo = vocab_lo(r);
        for (int p = 0; p < R; ++p)
          std::memcpy(&full[(size_t)p * kVocab + rlo], &g[(size_t)r * R * kVocabPart + (size_t)p * rvn],
                      (size_t)rvn * 4);
      }
      sink->logits(pos0, R, full.data());
    }
  }
}

void Model::Impl::forward_rows(int R, int ctx, uint32_t flags, Sink* sink, int pos0) {
  forward_body(R, ctx, flags, sink, pos0);
  forward_head(R, cert_cap, flags, sink, pos0);
}

// ---- Model ----------------------------------------------------------------------------------------

Model::Model(int rank, const Options& opt) : d_(std::make_unique<Impl>(rank, opt)) {}
Model::~Model() = default;
void Model::bind(dsw::WeightFile& wf, comm::Ring& ring) { d_->bind(wf, ring); }
void Model::bind_ring2(comm::Ring& ring) { d_->ch2 = ring.dev(), d_->has_ch2 = true; }
size_t Model::code_head(int* raw_tiles) { return d_->code_head(raw_tiles); }
void Model::use_slot(int s) { d_->use_slot(s); }
int Model::slot() const { return d_->cur_slot; }
int Model::slots() const { return d_->nslots; }
int Model::slot_ctx(int s) const { return d_->slot_ctx_[s]; }
void Model::set_engram(const engram::HashMap* map, engram::Store* store) {
  d_->emap = map;
  d_->store = store;
}
uint64_t Model::launch(int R, int pos0, const int32_t* tokens, const Sampling& sp, uint32_t flags, Sink* sink) {
  return d_->launch(R, pos0, tokens, sp, flags, sink);
}
void Model::engram_late(int pos0, int R, const int32_t* tokens) { d_->engram_late(pos0, R, tokens); }
uint64_t Model::launch_batch(const Batch& b) { return d_->launch_batch(b); }
void Model::engram_late_batch(const int32_t* tokens) { d_->engram_late_batch(tokens); }
void Model::engram_late_rows(int R, const int32_t* tokens, const int32_t* pos, const int32_t* slot) {
  d_->engram_late_rows(R, tokens, pos, slot);
}
const SampleOut& Model::wait(uint64_t n) { return d_->wait(n); }
void Model::set_ctl(uint32_t v) { __atomic_store_n(d_->ctl_h, v, __ATOMIC_RELEASE); }
void Model::step(const Ctl& c, int32_t* sampled, Sink* sink) {
  Sampling sp;
  sp.temperature = c.temperature;
  sp.seed = c.seed;
  const SampleOut& o = d_->wait(d_->launch(c.rows, c.pos0, c.tokens, sp, c.flags, sink));
  for (int r = 0; r < c.rows; ++r) sampled[r] = o.row[r].token;
}
void Model::reset() { d_->hist.clear(); }
void Model::set_images(int n, const int32_t* lo, const int32_t* hi, const uint16_t* rows) {
  Impl& I = *d_;
  I.img_span.clear(), I.img_row0.clear();
  size_t total = 0;
  for (int i = 0; i < n; ++i) {
    if (hi[i] <= lo[i] || lo[i] < 0 || (i && lo[i] < hi[i - 1])) die("model: image span %d [%d, %d)", i, lo[i], hi[i]);
    I.img_span.emplace_back(lo[i], hi[i]), I.img_row0.push_back(total), total += hi[i] - lo[i];
  }
  if (!n) return;
  if (total > I.img_cap) {
    I.drain();  // a chunk in flight may still read the old buffer
    if (I.img_rows) CUDA_CHECK(cudaFreeHost(I.img_rows));
    I.img_cap = std::max(total, (size_t)2048);
    I.img_rows = detail::halloc<uint16_t>(I.img_cap * kDim);
  }
  I.drain();
  std::memcpy(I.img_rows, rows, total * kDim * 2);
}
void Model::set_pos_stride(int stride, int group) {
  d_->pos_stride = std::max(1, stride);
  d_->pos_group = std::max(1, group);
}

void Model::set_route_shift(int shift, int group) {
  group = std::max(1, group);
  if (shift == d_->route_shift && group == d_->route_group) return;
  CUDA_CHECK(cudaDeviceSynchronize());
  for (auto& g : d_->graphs) CUDA_CHECK(cudaGraphExecDestroy(g.second));
  d_->graphs.clear();
  d_->route_shift = shift;
  d_->route_group = group;
}
float Model::last_gpu_ms() const {
  const int slot = (int)(d_->last_n % ops::kOutSlots);
  CUDA_CHECK(cudaEventSynchronize(d_->ev_end[slot]));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, d_->ev_beg[slot], d_->ev_end[slot]));
  return ms;
}
void Model::prefill_split(float ms[4]) const {
  CUDA_CHECK(cudaEventSynchronize(d_->ev_pf[4]));
  for (int i = 0; i < 4; ++i) CUDA_CHECK(cudaEventElapsedTime(&ms[i], d_->ev_pf[i], d_->ev_pf[i + 1]));
}
void Model::mark(int i) { CUDA_CHECK(cudaEventRecord(d_->ev_mark[i], d_->st)); }
float Model::mark_ms(int i, int j) const {
  CUDA_CHECK(cudaEventSynchronize(d_->ev_mark[j]));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, d_->ev_mark[i], d_->ev_mark[j]));
  return ms;
}
float Model::last_logit(int r) const { return d_->out_h[d_->last_n % ops::kOutSlots].row[r].value; }
int Model::graph_count() const { return (int)d_->graphs.size(); }
bool Model::cert_stats(uint32_t out[8]) const {
  if (!d_->cert.on) return false;
  CUDA_CHECK(cudaMemcpy(out, d_->cert.stats, 32, cudaMemcpyDeviceToHost));
  return true;
}
void Model::prepare_sample_graphs() {
  if (!d_->bound) return;
  d_->ensure_sample_graph(ops::kLowRows);
  d_->ensure_sample_graph(kDecodeRows);
  d_->ensure_sample_graph(kMaxRows);
}
int Model::rank() const { return d_->rank; }
cudaStream_t Model::stream() const { return d_->st; }

}  // namespace model
