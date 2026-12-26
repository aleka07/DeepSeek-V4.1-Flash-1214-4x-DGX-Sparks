// Single-GPU 3-rank device test for K3 TP=3 exact 192-bit sampling recovery (ops::sample +
// cudaGraphCondTypeIf(h_exact) + ops::sample_exact_recover) using comm::Ring loop mode.
// Verifies across ranks 0, 1, 2:
//   - Dense uneven logit row stride vocab_n(rank) = 43136 / 43136 / 43008 on multi-row R = 4.
//   - NaN-poisoned padding past R * vocab_n(rank) in logits and past kVocab in lgath is never read.
//   - Fast-path row (b=0 greedy, winner at 129279) + recovery rows (b=1 flat all-equal Gumbel,
//     b=2 top_k=600 top_p=0.80 uniform CDF + top_logprobs=5, b=3 M=2^24 2-tie straddling 43135 & 129279)
//     all resolve with flags == 0, exact_stats == 1, bit-identical SampleOut across all 3 ranks,
//     and exact match against an independent 192-bit CPU oracle.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "comm/ring.h"
#include "common/check.h"
#include "model/config.h"
#include "model/ops.h"
#include "model/sample_exact.cuh"

namespace {

using model::kMaxRows;
using model::kRanks;
using model::kVocab;
using model::kVocabPart;
using model::vocab_lo;
using model::vocab_n;
using namespace model::ops;

static uint64_t host_mix64(uint64_t x) {
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  x *= 0x94D049BB133111EBull;
  x ^= x >> 32;
  return x;
}
static float host_unit(uint64_t h) {
  return std::fmin(((float)(h >> 40) + 0.5f) * (1.0f / 16777216.0f), 0.99999994f);
}
static float host_gumbel(uint64_t h) {
  const float x = std::fmin(((float)(h >> 32) + 0.5f) * 2.3283064365386963e-10f, 0.99999994f);
  return -std::log(-std::log1p(-x));
}
static bool host_better(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }

struct OracleRes {
  int token = -1;
  float logprob = 0.f;
  int top_id[kTopLogprobs] = {};
  float top_lp[kTopLogprobs] = {};
};

static OracleRes cpu_oracle_row(const std::vector<float>& logits, const StepSamp& sp, int pos) {
  struct Tok {
    float v;
    uint32_t id;
  };
  std::vector<Tok> all(kVocab);
  float M = -INFINITY;
  int Mi = INT_MAX;
  for (int i = 0; i < kVocab; ++i) {
    all[i] = {logits[i], (uint32_t)i};
    if (host_better(logits[i], i, M, Mi)) M = logits[i], Mi = i;
  }
  std::sort(all.begin(), all.end(), [](const Tok& a, const Tok& b) {
    return a.v != b.v ? a.v > b.v : a.id < b.id;
  });
  const bool greedy = !(sp.temperature > 0.f);
  const float invT = greedy ? 1.f : 1.f / sp.temperature;
  const int raw_tk = sp.top_k > 0 ? (sp.top_k & (kSampGumbel - 1)) : 0;
  const int top_k = raw_tk >= kVocab ? 0 : raw_tk;
  const bool gum = !greedy && sp.top_k > 0 && (sp.top_k & kSampGumbel) != 0;
  const bool trunc = !greedy && (top_k > 0 || sp.top_p < 1.f);

  ExactSum192 Zfull{};
  for (int i = 0; i < kVocab; ++i) Zfull.add_f32_unit(std::exp((logits[i] - M) * invT));
  const double Zd = Zfull.to_double();
  const float log_z_rel = (float)(Zd < 2.0 ? std::log1p(std::fmax(0.0, Zd - 1.0)) : std::log(Zd));

  OracleRes res{};
  if (greedy) {
    res.token = Mi;
    res.logprob = -log_z_rel;
  } else if (trunc) {
    const int K = (top_k > 0) ? top_k : kVocab;
    ExactSum192 Zk{};
    for (int i = 0; i < K; ++i) Zk.add_f32_unit(std::exp((all[i].v - M) * invT));
    int keep = K;
    if (sp.top_p < 1.f) {
      if (!(sp.top_p > 0.f)) {
        keep = 1;
      } else {
        ExactSum192 cum{};
        for (int i = 0; i < K; ++i) {
          cum.add_f32_unit(std::exp((all[i].v - M) * invT));
          if (exact_ge(cum, sp.top_p, Zk)) {
            keep = i + 1;
            break;
          }
        }
      }
    }
    if (gum) {
      const uint64_t base = host_mix64(sp.seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull);
      float bg = -INFINITY;
      int bid = INT_MAX;
      for (int i = 0; i < keep; ++i) {
        const int id = (int)all[i].id;
        const float g = (all[i].v - M) * invT + host_gumbel(host_mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull));
        if (host_better(g, id, bg, bid)) bg = g, bid = id;
      }
      res.token = bid;
    } else {
      ExactSum192 Znuc{};
      for (int i = 0; i < keep; ++i) Znuc.add_f32_unit(std::exp((all[i].v - M) * invT));
      const float u_rng = host_unit(host_mix64(host_mix64(sp.seed ^ 0x5851F42D4C957F2Dull) + (uint64_t)(uint32_t)pos));
      ExactSum192 acc{};
      res.token = (int)all[keep - 1].id;
      for (int i = 0; i < keep; ++i) {
        acc.add_f32_unit(std::exp((all[i].v - M) * invT));
        if (exact_gt(acc, u_rng, Znuc)) {
          res.token = (int)all[i].id;
          break;
        }
      }
    }
    res.logprob = (logits[res.token] - M) * invT - log_z_rel;
  } else {
    const uint64_t base = host_mix64(sp.seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull);
    float bg = -INFINITY;
    int bid = INT_MAX;
    for (int i = 0; i < kVocab; ++i) {
      const float g = (logits[i] - M) * invT + host_gumbel(host_mix64(base + (uint64_t)i * 0xD1B54A32D192ED03ull));
      if (host_better(g, i, bg, bid)) bg = g, bid = i;
    }
    res.token = bid;
    res.logprob = (logits[bid] - M) * invT - log_z_rel;
  }
  const int nt = std::min(std::max(sp.n_top, 0), kTopLogprobs);
  for (int k = 0; k < nt; ++k) {
    res.top_id[k] = (int)all[k].id;
    res.top_lp[k] = (all[k].v - M) * invT - log_z_rel;
  }
  return res;
}

static uint64_t read_seq(const comm::DevChannel& ch) {
  unsigned long long s = 0;
  CUDA_CHECK(cudaMemcpy(&s, ch.seq, sizeof(s), cudaMemcpyDeviceToHost));
  return (uint64_t)s;
}

static std::vector<float> make_rank_logits_poisoned(const std::vector<std::vector<float>>& full_rows, int rank) {
  const int R = (int)full_rows.size();
  const int vn = vocab_n(rank);
  const int v0 = vocab_lo(rank);
  // Allocate R * kVocabPart (matches Model::Impl::logits) and poison all trailing elements past R * vn with NaN.
  std::vector<float> buf((size_t)R * kVocabPart, std::numeric_limits<float>::quiet_NaN());
  for (int b = 0; b < R; ++b) {
    std::memcpy(buf.data() + (size_t)b * vn, full_rows[b].data() + v0, (size_t)vn * sizeof(float));
  }
  return buf;
}

static std::vector<uint8_t> make_row_post_bytes(const std::vector<float>& full_row, int rank) {
  std::vector<float> padded(kVocabPart, -INFINITY);
  std::memcpy(padded.data(), full_row.data() + vocab_lo(rank), (size_t)vocab_n(rank) * sizeof(float));
  std::vector<uint8_t> bytes(padded.size() * sizeof(float));
  std::memcpy(bytes.data(), padded.data(), bytes.size());
  return bytes;
}

}  // namespace

int main() {
  static_assert(kRanks == 3, "K3 TP=3 test");
  constexpr int R = 4;
  constexpr uint32_t kCtlWord = 0x5a5au;

  // Build 4 adversarial full-vocab rows (129,280 floats each).
  std::vector<std::vector<float>> full_rows(R, std::vector<float>(kVocab, -20.f));
  // Row 0: greedy fast-path, winner at last real token 129279 on rank 2.
  full_rows[0][kVocab - 1] = 7.5f;
  // Row 1: flat all-equal logits (T=1.0, p=0.95, coupled Gumbel) -> forces exact recovery on b=1.
  std::fill(full_rows[1].begin(), full_rows[1].end(), 3.25f);
  // Row 2: top_k=600, top_p=0.80, uniform CDF, n_top=5, hot cluster on rank 2 ending at 129279 -> forces recovery on b=2.
  for (int j = 0; j < 700; ++j) full_rows[2][kVocab - 1 - j] = 6.0f - 0.001f * j;
  // Row 3: M=2^24 2-tie across rank 0 (43135) and rank 2 (129279), T=1.0, p=0.95, coupled Gumbel -> forces recovery on b=3.
  std::fill(full_rows[3].begin(), full_rows[3].end(), 0.f);
  full_rows[3][vocab_lo(1) - 1] = 16777216.0f;  // 43135
  full_rows[3][kVocab - 1] = 16777216.0f;       // 129279

  StepIn in{};
  in.step = 7;
  in.rows = R;
  in.nsess = R;
  in.spec = kSpecOff;
  for (int b = 0; b < R; ++b) {
    in.pos[b] = 100 + b;
    in.sess[b] = b;
  }
  in.samp[0] = StepSamp{111ull, 0.f, 1.0f, 0, 0};                       // greedy
  in.samp[1] = StepSamp{222ull, 1.0f, 0.95f, kSampGumbel, 0};          // flat + coupled Gumbel
  in.samp[2] = StepSamp{333ull, 1.0f, 0.80f, 600, 5};                  // K=600 + top_p=0.80 + CDF + n_top=5
  in.samp[3] = StepSamp{444ull, 1.0f, 0.95f, kSampGumbel, 0};          // M=2^24 2-tie + coupled Gumbel

  OracleRes oracle[R];
  for (int b = 0; b < R; ++b) oracle[b] = cpu_oracle_row(full_rows[b], in.samp[b], in.pos[b]);

  cudaStream_t st = nullptr;
  CUDA_CHECK(cudaStreamCreate(&st));

  StepIn* in_d = nullptr;
  CUDA_CHECK(cudaMalloc(&in_d, sizeof(StepIn)));
  CUDA_CHECK(cudaMemcpy(in_d, &in, sizeof(StepIn), cudaMemcpyHostToDevice));

  uint32_t* ctl_h = nullptr;
  SampleOut* out_h = nullptr;
  CUDA_CHECK(cudaMallocHost(&ctl_h, sizeof(uint32_t)));
  CUDA_CHECK(cudaMallocHost(&out_h, kOutSlots * sizeof(SampleOut)));
  *ctl_h = kCtlWord;

  int32_t* fb = nullptr;
  uint32_t* samp_ctr = nullptr;
  uint64_t* exact_mask = nullptr;
  uint32_t* exact_ctl = nullptr;
  uint64_t* exact_stats = nullptr;
  float* d_logits = nullptr;
  float* d_lgath = nullptr;
  CUDA_CHECK(cudaMalloc(&fb, kMaxRows * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&samp_ctr, sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&exact_mask, sizeof(uint64_t)));
  CUDA_CHECK(cudaMalloc(&exact_ctl, sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&exact_stats, sizeof(uint64_t)));
  CUDA_CHECK(cudaMalloc(&d_logits, (size_t)R * kVocabPart * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_lgath, (size_t)kRanks * kVocabPart * sizeof(float)));

  // Phase 1: Capture each rank's authentic RowCand send payload from k_sample in loop mode.
  std::vector<uint8_t> rank_cand_bytes[kRanks];
  constexpr size_t kRowCandBytes = 16 + R * 2048;  // upper bound; exact posted size is read from slot
  size_t cand_post_size = 0;
  for (int r = 0; r < kRanks; ++r) {
    comm::Options ro;
    ro.mode = comm::Options::kLoopProxy;
    ro.rank = r;
    ro.cap = 1 << 20;
    ro.proxy_cpu = -1;
    comm::Ring ring(ro);
    const comm::DevChannel ch = ring.dev();

    const auto h_logits = make_rank_logits_poisoned(full_rows, r);
    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(samp_ctr, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(exact_mask, 0, sizeof(uint64_t)));
    std::memset(out_h, 0, kOutSlots * sizeof(SampleOut));

    const uint64_t seq0 = read_seq(ch);
    const int slot = (int)((seq0 + 1) % comm::kSlots);
    // Zero peer slots so k_sample completes phase 1 cleanly (we only harvest this rank's send buffer).
    for (int p = 0; p < kRanks; ++p)
      if (p != r) std::memset(ch.src[slot][p], 0, std::min<size_t>(kRowCandBytes, ch.cap));

    sample(ch, d_logits, vocab_lo(r), in_d, ctl_h, out_h, fb, samp_ctr, st, nullptr, kLowRows);
    CUDA_CHECK(cudaStreamSynchronize(st));

    const uint32_t posted = ch.post[slot]->nbytes;
    if (r == 0) cand_post_size = posted;
    if (posted != cand_post_size) {
      std::fprintf(stderr, "FAIL: rank %d posted %u bytes != rank 0 %zu\n", r, posted, cand_post_size);
      return 1;
    }
    rank_cand_bytes[r].assign(ch.src[slot][r], ch.src[slot][r] + posted);
  }

  // Phase 2: For each rank r in {0, 1, 2}, build and launch the real CUDA graph:
  //   ops::sample(..., exact_sample_ctx(h_exact, true)) -> If(h_exact) -> ops::sample_exact_recover(...)
  // with peer RowCands primed in slot seq+1 and peer row logits primed in slots seq+2..seq+4 (rows b=1,2,3).
  SampleOut rank_outs[kRanks]{};
  int32_t rank_fbs[kRanks][R]{};
  const int flagged_rows[3] = {1, 2, 3};

  for (int r = 0; r < kRanks; ++r) {
    comm::Options ro;
    ro.mode = comm::Options::kLoopProxy;
    ro.rank = r;
    ro.cap = 1 << 20;
    ro.proxy_cpu = -1;
    comm::Ring ring(ro);
    const comm::DevChannel ch = ring.dev();

    const auto h_logits = make_rank_logits_poisoned(full_rows, r);
    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    // Poison entire lgath with NaN (in particular [kVocab..3*kVocabPart-1] stays NaN after unpack!).
    std::vector<float> nan_lgath((size_t)kRanks * kVocabPart, std::numeric_limits<float>::quiet_NaN());
    CUDA_CHECK(cudaMemcpy(d_lgath, nan_lgath.data(), nan_lgath.size() * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemset(samp_ctr, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(exact_mask, 0, sizeof(uint64_t)));
    CUDA_CHECK(cudaMemset(exact_ctl, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(exact_stats, 0, sizeof(uint64_t)));
    std::memset(out_h, 0, kOutSlots * sizeof(SampleOut));

    // Build real conditional CUDA graph matching Model::Impl::ensure_sample_graph().
    cudaGraph_t g = nullptr, cap = nullptr;
    CUDA_CHECK(cudaGraphCreate(&g, 0));
    cudaGraphConditionalHandle h_exact{};
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&h_exact, g, 0, cudaGraphCondAssignDefault));
    const ExactSample ex{exact_mask, exact_ctl, exact_stats, h_exact, true};
    const auto mode = cudaStreamCaptureModeThreadLocal;

    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, g, nullptr, nullptr, 0, mode));
    sample(ch, d_logits, vocab_lo(r), in_d, ctl_h, out_h, fb, samp_ctr, st, nullptr, kLowRows, {}, ex);
    cudaStreamCaptureStatus cs{};
    const cudaGraphNode_t* deps = nullptr;
    size_t nd = 0;
    CUDA_CHECK(cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, nullptr, &nd));
    const std::vector<cudaGraphNode_t> sdeps(deps, deps + nd);
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));

    cudaGraphNodeParams ep{};
    ep.type = cudaGraphNodeTypeConditional;
    ep.conditional.handle = h_exact;
    ep.conditional.type = cudaGraphCondTypeIf;
    ep.conditional.size = 1;
    cudaGraphNode_t enode = nullptr;
    CUDA_CHECK(cudaGraphAddNode(&enode, g, sdeps.data(), nullptr, sdeps.size(), &ep));
    CUDA_CHECK(cudaStreamBeginCaptureToGraph(st, ep.conditional.phGraph_out[0], nullptr, nullptr, 0, mode));
    sample_exact_recover(ch, d_logits, d_lgath, in_d, out_h, fb, nullptr, ex, st);
    CUDA_CHECK(cudaStreamEndCapture(st, &cap));

    cudaGraphExec_t ge = nullptr;
    CUDA_CHECK(cudaGraphInstantiate(&ge, g, cudaGraphInstantiateFlagUseNodePriority));
    CUDA_CHECK(cudaGraphDestroy(g));

    // Prime peer slots for k_sample (seq+1) and k_sample_exact_recover (seq+2, seq+3, seq+4 for b=1,2,3).
    const uint64_t seq0 = read_seq(ch);
    const int s_cand = (int)((seq0 + 1) % comm::kSlots);
    for (int p = 0; p < kRanks; ++p)
      if (p != r) std::memcpy(ch.src[s_cand][p], rank_cand_bytes[p].data(), rank_cand_bytes[p].size());
    for (int idx = 0; idx < 3; ++idx) {
      const int s_row = (int)((seq0 + 2 + idx) % comm::kSlots);
      for (int p = 0; p < kRanks; ++p) {
        if (p == r) continue;
        const auto row_bytes = make_row_post_bytes(full_rows[flagged_rows[idx]], p);
        std::memcpy(ch.src[s_row][p], row_bytes.data(), row_bytes.size());
      }
    }

    CUDA_CHECK(cudaGraphLaunch(ge, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    CUDA_CHECK(cudaGraphExecDestroy(ge));

    uint64_t got_stats = 0, got_mask = 0;
    CUDA_CHECK(cudaMemcpy(&got_stats, exact_stats, sizeof(got_stats), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&got_mask, exact_mask, sizeof(got_mask), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(rank_fbs[r], fb, R * sizeof(int32_t), cudaMemcpyDeviceToHost));
    const SampleOut& o = out_h[in.step % kOutSlots];
    rank_outs[r] = o;

    if (o.seq != in.step + 1 || o.ctl != kCtlWord || o.rows != R || got_stats != 1 || got_mask != 0) {
      std::fprintf(stderr, "FAIL rank %d meta: seq=%u ctl=0x%x rows=%d stats=%llu mask=0x%llx\n",
                   r, o.seq, o.ctl, o.rows, (unsigned long long)got_stats, (unsigned long long)got_mask);
      return 1;
    }

    // Verify padding in lgath[kVocab..3*kVocabPart-1] is untouched (still NaN).
    std::vector<float> tail_check(kRanks * kVocabPart - kVocab);
    CUDA_CHECK(cudaMemcpy(tail_check.data(), d_lgath + kVocab, tail_check.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < tail_check.size(); ++i) {
      if (!std::isnan(tail_check[i])) {
        std::fprintf(stderr, "FAIL rank %d: lgath padding [%zu] overwritten with %g\n", r, kVocab + i, tail_check[i]);
        return 1;
      }
    }

    // Verify each row against the independent 192-bit CPU oracle.
    for (int b = 0; b < R; ++b) {
      const SampleRow& sr = o.row[b];
      if (sr.flags != 0u) {
        std::fprintf(stderr, "FAIL rank %d row %d: unexpected flags=0x%x\n", r, b, sr.flags);
        return 1;
      }
      if (sr.token != oracle[b].token || rank_fbs[r][b] != oracle[b].token) {
        std::fprintf(stderr, "FAIL rank %d row %d: token=%d fb=%d expected=%d\n",
                     r, b, sr.token, rank_fbs[r][b], oracle[b].token);
        return 1;
      }
      if (std::fabs(sr.logprob - oracle[b].logprob) > 1e-5f) {
        std::fprintf(stderr, "FAIL rank %d row %d: logprob=%.7g expected=%.7g\n",
                     r, b, sr.logprob, oracle[b].logprob);
        return 1;
      }
      for (int k = 0; k < in.samp[b].n_top; ++k) {
        if (o.top_id[b][k] != oracle[b].top_id[k] || std::fabs(o.top_lp[b][k] - oracle[b].top_lp[k]) > 1e-5f) {
          std::fprintf(stderr, "FAIL rank %d row %d top[%d]: (%d, %.7g) expected (%d, %.7g)\n",
                       r, b, k, o.top_id[b][k], o.top_lp[b][k], oracle[b].top_id[k], oracle[b].top_lp[k]);
          return 1;
        }
      }
    }
    std::printf("[PASS] rank %d: 4/4 rows exact (stats=%llu, flags=0, tokens=%d,%d,%d,%d)\n",
                r, (unsigned long long)got_stats, o.row[0].token, o.row[1].token, o.row[2].token, o.row[3].token);
  }

  // Verify bit-identical SampleOut across all 3 ranks.
  for (int r = 1; r < kRanks; ++r) {
    for (int b = 0; b < R; ++b) {
      if (std::memcmp(&rank_outs[0].row[b], &rank_outs[r].row[b], sizeof(SampleRow)) != 0 ||
          rank_fbs[0][b] != rank_fbs[r][b]) {
        std::fprintf(stderr, "FAIL: rank %d differs from rank 0 on row %d\n", r, b);
        return 1;
      }
    }
  }
  std::printf("[PASS] cross-rank bit-exact parity across all %d ranks (0 kSampApprox, 0 padding reads)\n", kRanks);

  CUDA_CHECK(cudaFree(d_lgath));
  CUDA_CHECK(cudaFree(d_logits));
  CUDA_CHECK(cudaFree(exact_stats));
  CUDA_CHECK(cudaFree(exact_ctl));
  CUDA_CHECK(cudaFree(exact_mask));
  CUDA_CHECK(cudaFree(samp_ctr));
  CUDA_CHECK(cudaFree(fb));
  CUDA_CHECK(cudaFreeHost(out_h));
  CUDA_CHECK(cudaFreeHost(ctl_h));
  CUDA_CHECK(cudaFree(in_d));
  CUDA_CHECK(cudaStreamDestroy(st));
  return 0;
}
