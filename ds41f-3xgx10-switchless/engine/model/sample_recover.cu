// Single-CTA full-vocab exact 192-bit sampling recovery kernel for K3 TP=3 (executes inside h_exact IF branch).
// Gathers ONLY flagged rows in ascending order into lgath[0..kVocab-1] using each rank's dense
// vocab_n(rank) stride (43136/43136/43008) while posting uniform kVocabPart*4 bytes for K3 wait_all,
// resolves exact top-k / top-p / Gumbel / uniform-CDF / top-logprobs with 0 rounding ambiguity,
// clears exact.mask, and calls finalize_sample.
#include <climits>
#include <cmath>
#include <cstdint>

#include "comm/ring_dev.cuh"
#include "common/check.h"
#include "model/ops.h"
#include "model/sample_common.cuh"
#include "model/sample_exact.cuh"

namespace model::ops {
namespace {

using detail::better;
using detail::block_argmax;
using detail::finalize_sample;
using detail::gumbel;
using detail::kSampThreads;
using detail::kSampVec;
using detail::mix64;
using detail::unit;

__device__ __forceinline__ void atomic_add_192(ExactSum192* dst, const ExactSum192& v) {
  uint64_t c1 = 0, c2 = 0;
  if (v.w[0]) {
    const uint64_t old0 = atomicAdd(reinterpret_cast<unsigned long long*>(&dst->w[0]), (unsigned long long)v.w[0]);
    if (old0 + v.w[0] < old0) c1 = 1ull;
  }
  if (v.w[1]) {
    const uint64_t old1 = atomicAdd(reinterpret_cast<unsigned long long*>(&dst->w[1]), (unsigned long long)v.w[1]);
    if (old1 + v.w[1] < old1) c2 += 1ull;
  }
  if (c1) {
    const uint64_t old1 = atomicAdd(reinterpret_cast<unsigned long long*>(&dst->w[1]), 1ull);
    if (old1 + 1ull < old1) c2 += 1ull;
  }
  const uint64_t hi = v.w[2] + c2;
  if (hi) atomicAdd(reinterpret_cast<unsigned long long*>(&dst->w[2]), (unsigned long long)hi);
}

__device__ __forceinline__ void atomic_add_f32_unit(ExactSum192* dst, float x) {
  if (!(x > 0.f)) return;
  const uint32_t bits = __float_as_uint(x);
  const uint32_t exp = (bits >> 23) & 0xffu;
  const uint32_t frac = bits & 0x7fffffu;
  if (exp == 0xffu) return;
  const uint64_t mant = (exp == 0) ? (uint64_t)frac : ((1ull << 23) | (uint64_t)frac);
  const int shift = (exp == 0) ? 0 : ((int)exp - 1);
  if (shift < 0 || shift >= 192) return;
  const int idx = shift >> 6;
  const int off = shift & 63;
  const uint64_t lo = mant << off;
  const uint64_t hi = (off == 0) ? 0ull : (mant >> (64 - off));
  const uint64_t old = atomicAdd(reinterpret_cast<unsigned long long*>(&dst->w[idx]), (unsigned long long)lo);
  const uint64_t carry = (old + lo < old) ? 1ull : 0ull;
  if (idx + 1 < 3 && (hi | carry)) {
    uint64_t c1 = 0;
    if (hi) {
      const uint64_t old1 = atomicAdd(reinterpret_cast<unsigned long long*>(&dst->w[idx + 1]), (unsigned long long)hi);
      if (old1 + hi < old1) c1 += 1ull;
    }
    if (carry) {
      const uint64_t old2 = atomicAdd(reinterpret_cast<unsigned long long*>(&dst->w[idx + 1]), 1ull);
      if (old2 + 1ull < old2) c1 += 1ull;
    }
    if (idx + 2 < 3 && c1) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&dst->w[idx + 2]), (unsigned long long)c1);
    }
  }
}

// 8-pass MSB-first radix descent over descending 64-bit keys <= bound, selecting the exact boundary key
// where cumulative 192-bit mass satisfies exact_gt (kStrictGt=true, uniform CDF) or exact_ge (top_p).
template <bool kStrictGt>
__device__ void radix_mass_descent(const float* lgath, float M, float invT, uint64_t bound, float ratio,
                                   const ExactSum192& Z_ref, ExactSum192* bmass, uint32_t* bcnt,
                                   uint64_t& s_prefix, ExactSum192& s_acc, int& s_fail) {
  const int t = threadIdx.x;
  if (t == 0) s_prefix = 0ull, s_acc = ExactSum192{};
  __syncthreads();
  for (int pass = 7; pass >= 0; --pass) {
    const int shift = pass * 8;
    const uint64_t pmask = (pass == 7) ? 0ull : (~0ull << (shift + 8));
    const uint64_t pref = s_prefix;
    if (t < 256) bmass[t] = ExactSum192{}, bcnt[t] = 0u;
    __syncthreads();
    for (int i = t; i < kVocab; i += kSampThreads) {
      const uint64_t key = make_desc_key(lgath[i], (uint32_t)i);
      if (key <= bound && (key & pmask) == pref) {
        const int bin = (int)((key >> shift) & 0xffu);
        atomicAdd(&bcnt[bin], 1u);
        atomic_add_f32_unit(&bmass[bin], expf((lgath[i] - M) * invT));
      }
    }
    __syncthreads();
    if (t == 0) {
      ExactSum192 acc = s_acc;
      int chosen = -1;
      for (int bin = 0; bin < 256; ++bin) {
        if (bcnt[bin] == 0u) continue;
        ExactSum192 cand = acc;
        cand.add(bmass[bin]);
        const bool crossed = kStrictGt ? exact_gt(cand, ratio, Z_ref) : exact_ge(cand, ratio, Z_ref);
        if (crossed) {
          chosen = bin;
          break;
        }
        acc = cand;
      }
      if (chosen < 0) s_fail = 1, chosen = 0;
      s_acc = acc;
      s_prefix = pref | ((uint64_t)chosen << shift);
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(kSampThreads) k_sample_exact_recover(comm::DevChannel ch, const float* logits,
                                                                       float* lgath, const StepIn* in, SampleOut* outs,
                                                                       int32_t* fb, SpecState* ss, ExactSample exact) {
  __shared__ float sv[32];
  __shared__ int si[32];
  __shared__ ExactSum192 bmass[256];
  __shared__ uint32_t bcnt[256];
  __shared__ ExactSum192 s_z[32];
  __shared__ uint64_t s_mask;
  __shared__ uint64_t s_kbound, s_eff_bound, s_prefix, s_prev_key;
  __shared__ ExactSum192 s_acc, s_Zfull, s_Zk, s_Znuc;
  __shared__ uint32_t s_ctl;
  __shared__ int s_rem, s_fail;

  const int t = threadIdx.x;
  if (t == 0) {
    s_mask = exact.mask ? *reinterpret_cast<volatile uint64_t*>(exact.mask) : 0ull;
    s_ctl = exact.ctl_save ? *reinterpret_cast<volatile uint32_t*>(exact.ctl_save) : 0u;
  }
  __syncthreads();
  const uint64_t mask = s_mask;
  if (mask == 0ull) return;

  const int R = in->rows;
  const int my_vlen = vocab_n(ch.rank);
  const int my_nvec = my_vlen / 4;
  const uint32_t neg_inf_bits = __float_as_uint(-INFINITY);
  const uint4 pad4 = make_uint4(neg_inf_bits, neg_inf_bits, neg_inf_bits, neg_inf_bits);
  SampleOut& o = outs[in->step % kOutSlots];

  auto reduce_sum192 = [&](const ExactSum192& loc, ExactSum192& out_shared) {
    if (t < 32) s_z[t] = ExactSum192{};
    __syncthreads();
    atomic_add_192(&s_z[t & 31], loc);
    __syncthreads();
    if (t == 0) {
      ExactSum192 tot{};
      for (int k = 0; k < 32; ++k) tot.add(s_z[k]);
      out_shared = tot;
    }
    __syncthreads();
  };

  for (int b = 0; b < R; ++b) {
    if (!((mask >> b) & 1ull)) continue;

    // 1. All-gather row b's logits across all kRanks into contiguous lgath[0..kVocab-1].
    //    Rank r's logits are packed densely with stride vocab_n(r); pad tail to kVocabPart with -INF
    //    so every rank posts uniform kVocabPart*4 bytes (required by K3 comm::wait_all).
    const uint64_t s = comm::next_seq(ch);
    uint4* sb4 = reinterpret_cast<uint4*>(comm::send_buf(ch, s));
    const uint4* l4 = reinterpret_cast<const uint4*>(logits + (size_t)b * my_vlen);
    for (int i = t; i < kSampVec; i += kSampThreads) sb4[i] = (i < my_nvec) ? l4[i] : pad4;
    comm::post_grid(ch, s, (uint32_t)(kVocabPart * sizeof(float)));
    comm::wait_all(ch, s);
    for (int r = 0; r < kRanks; ++r) {
      const uint8_t* src_r = comm::src(ch, s, r);
      const int r_nvec = vocab_n(r) / 4;
      uint4* dst_r = reinterpret_cast<uint4*>(lgath + vocab_lo(r));
      for (int i = t; i < r_nvec; i += kSampThreads) dst_r[i] = comm::ld_cv16(src_r + (size_t)i * 16);
    }
    comm::finish_grid(ch, s);
    __syncthreads();

    const StepSamp sp = in->samp[min(max(in->sess[b], 0), kMaxSess - 1)];
    const float T = sp.temperature;
    const bool greedy = !(T > 0.f);
    const float invT = greedy ? 1.f : 1.f / T;
    const int raw_top_k = sp.top_k > 0 ? (sp.top_k & (kSampGumbel - 1)) : 0;
    const int top_k = raw_top_k >= kVocab ? 0 : raw_top_k;
    const bool gum = !greedy && sp.top_k > 0 && (sp.top_k & kSampGumbel) != 0;
    const bool trunc = !greedy && (top_k > 0 || sp.top_p < 1.f);
    const int n_top = min(max(sp.n_top, 0), kTopLogprobs);
    const int pos = in->pos[b];

    // 2. Global argmax (M, Mi) and finiteness check over all kVocab logits (excluding tail padding).
    float M = -INFINITY;
    int Mi = INT_MAX;
    uint32_t bad_loc = 0;
    for (int i = t; i < kVocab; i += kSampThreads) {
      const float v = lgath[i];
      if (!isfinite(v))
        bad_loc = 1u;
      else if (v > M)
        M = v, Mi = i;
    }
    const bool row_bad = (__syncthreads_or(bad_loc) != 0) || (!greedy && (!isfinite(invT) || !(invT > 0.f)));
    block_argmax(M, Mi, sv, si);
    if (row_bad || !isfinite(M)) {
      if (t == 0) {
        o.row[b] = SampleRow{0, 0.f, M, kSampNumerical};
        fb[b] = 0;
        for (int k = 0; k < n_top; ++k) o.top_id[b][k] = -1, o.top_lp[b][k] = -INFINITY;
      }
      __syncthreads();
      continue;
    }

    // 3. Exact 192-bit full-vocab partition sum Z_full.
    ExactSum192 z_loc{};
    for (int i = t; i < kVocab; i += kSampThreads) z_loc.add_f32_unit(expf((lgath[i] - M) * invT));
    reduce_sum192(z_loc, s_Zfull);
    const double Zd = s_Zfull.to_double();
    const float log_z_rel = (float)(Zd < 2.0 ? log1p(fmax(0.0, Zd - 1.0)) : log(Zd));

    // 4. Exact top-k / top-p truncation (or centered untruncated Gumbel) and winner selection.
    if (trunc) {
      if (t == 0) s_fail = 0, s_kbound = ~0ull, s_Zk = s_Zfull;
      __syncthreads();
      if (top_k > 0) {
        if (t == 0) s_prefix = 0ull, s_rem = top_k;
        __syncthreads();
        for (int pass = 7; pass >= 0; --pass) {
          const int shift = pass * 8;
          const uint64_t pmask = (pass == 7) ? 0ull : (~0ull << (shift + 8));
          const uint64_t pref = s_prefix;
          if (t < 256) bcnt[t] = 0u;
          __syncthreads();
          for (int i = t; i < kVocab; i += kSampThreads) {
            const uint64_t key = make_desc_key(lgath[i], (uint32_t)i);
            if ((key & pmask) == pref) atomicAdd(&bcnt[(key >> shift) & 0xffu], 1u);
          }
          __syncthreads();
          if (t == 0) {
            int rem = s_rem, chosen = -1;
            for (int bin = 0; bin < 256; ++bin) {
              if (rem <= (int)bcnt[bin]) {
                chosen = bin;
                break;
              }
              rem -= (int)bcnt[bin];
            }
            if (chosen < 0) s_fail = 1, chosen = 0;
            s_rem = rem;
            s_prefix = pref | ((uint64_t)chosen << shift);
          }
          __syncthreads();
        }
        if (t == 0) s_kbound = s_prefix;
        __syncthreads();
        if (sp.top_p < 1.f) {
          ExactSum192 zk_loc{};
          const uint64_t kb = s_kbound;
          for (int i = t; i < kVocab; i += kSampThreads) {
            if (make_desc_key(lgath[i], (uint32_t)i) <= kb) zk_loc.add_f32_unit(expf((lgath[i] - M) * invT));
          }
          reduce_sum192(zk_loc, s_Zk);
        }
      }

      if (t == 0) s_eff_bound = s_kbound;
      __syncthreads();
      if (sp.top_p < 1.f) {
        if (!(sp.top_p > 0.f)) {
          if (t == 0) s_eff_bound = make_desc_key(M, (uint32_t)Mi);
          __syncthreads();
        } else {
          radix_mass_descent<false>(lgath, M, invT, s_kbound, sp.top_p, s_Zk, bmass, bcnt, s_prefix, s_acc, s_fail);
          if (t == 0) s_eff_bound = s_prefix;
          __syncthreads();
        }
      }

      const uint64_t eb = s_eff_bound;
      int tok = -1;
      if (gum) {
        const uint64_t base = mix64(sp.seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull);
        float bg = -INFINITY;
        int bid = INT_MAX;
        for (int i = t; i < kVocab; i += kSampThreads) {
          if (make_desc_key(lgath[i], (uint32_t)i) <= eb) {
            const float g = (lgath[i] - M) * invT + gumbel(mix64(base + (uint64_t)i * 0xD1B54A32D192ED03ull));
            if (better(g, i, bg, bid)) bg = g, bid = i;
          }
        }
        block_argmax(bg, bid, sv, si);
        if (isfinite(bg) && bid >= 0 && bid < kVocab) tok = bid;
        else if (t == 0) s_fail = 1;
        __syncthreads();
      } else {
        ExactSum192 zn_loc{};
        for (int i = t; i < kVocab; i += kSampThreads) {
          if (make_desc_key(lgath[i], (uint32_t)i) <= eb) zn_loc.add_f32_unit(expf((lgath[i] - M) * invT));
        }
        reduce_sum192(zn_loc, s_Znuc);
        const float u_rng = unit(mix64(mix64(sp.seed ^ 0x5851F42D4C957F2Dull) + (uint64_t)(uint32_t)pos));
        if (t == 0 && !s_Znuc.nonzero()) s_fail = 1;
        __syncthreads();
        radix_mass_descent<true>(lgath, M, invT, eb, u_rng, s_Znuc, bmass, bcnt, s_prefix, s_acc, s_fail);
        tok = (int)(s_prefix & 0xffffffffull);
      }
      if (t == 0) {
        if (s_fail || tok < 0 || tok >= kVocab) {
          o.row[b] = SampleRow{0, 0.f, M, kSampNumerical};
          fb[b] = 0;
        } else {
          const float vtok = lgath[tok];
          o.row[b] = SampleRow{tok, (vtok - M) * invT - log_z_rel, vtok, 0u};
          fb[b] = tok;
        }
      }
      __syncthreads();
    } else if (!greedy) {
      // Untruncated Gumbel recovery (uncentered range overflow or n_top overflow): centered full-vocab Gumbel.
      const uint64_t base = mix64(sp.seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull);
      float bg = -INFINITY;
      int bid = INT_MAX;
      for (int i = t; i < kVocab; i += kSampThreads) {
        const float g = (lgath[i] - M) * invT + gumbel(mix64(base + (uint64_t)i * 0xD1B54A32D192ED03ull));
        if (better(g, i, bg, bid)) bg = g, bid = i;
      }
      block_argmax(bg, bid, sv, si);
      if (t == 0) {
        if (!isfinite(bg) || bid < 0 || bid >= kVocab) {
          o.row[b] = SampleRow{0, 0.f, M, kSampNumerical};
          fb[b] = 0;
        } else {
          o.row[b] = SampleRow{bid, (lgath[bid] - M) * invT - log_z_rel, bg, 0u};
          fb[b] = bid;
        }
      }
      __syncthreads();
    } else if (t == 0) {
      // Greedy row flagged solely for top_logprobs overflow: preserve winner, recompute consistent logprob.
      const int ptok = o.row[b].token;
      if (ptok < 0 || ptok >= kVocab) {
        o.row[b] = SampleRow{0, 0.f, M, kSampNumerical};
        fb[b] = 0;
      } else {
        o.row[b].logprob = (lgath[ptok] - M) * invT - log_z_rel;
        o.row[b].flags &= ~kSampApprox;
      }
    }

    // 5. Exact top-n_top logprobs if requested.
    if (n_top > 0) {
      if (t == 0) s_prev_key = 0ull;
      __syncthreads();
      for (int k = 0; k < n_top; ++k) {
        const bool has_prev = (k > 0);
        const uint64_t prev_k = s_prev_key;
        float bv = -INFINITY;
        int bi = INT_MAX;
        for (int i = t; i < kVocab; i += kSampThreads) {
          const float v = lgath[i];
          const uint64_t key = make_desc_key(v, (uint32_t)i);
          if (has_prev && key <= prev_k) continue;
          if (better(v, i, bv, bi)) bv = v, bi = i;
        }
        block_argmax(bv, bi, sv, si);
        if (t == 0) {
          o.top_id[b][k] = bi;
          o.top_lp[b][k] = (bv - M) * invT - log_z_rel;
          s_prev_key = make_desc_key(bv, (uint32_t)bi);
        }
        __syncthreads();
      }
    }
  }

  __threadfence_system();
  __syncthreads();
  if (t == 0) {
    if (exact.mask) *exact.mask = 0ull;
    if (exact.stats) exact.stats[0] += 1ull;
    finalize_sample(in, s_ctl, outs, fb, ss);
  }
}

}  // namespace

void sample_exact_recover(const comm::DevChannel& ch, const float* logits, float* lgath, const StepIn* in,
                          SampleOut* outs, int32_t* fb, SpecState* ss, ExactSample exact, cudaStream_t s) {
  if ((size_t)kVocabPart * sizeof(float) > ch.cap)
    die("sample_exact_recover: %zu bytes exceed the channel's %u", (size_t)kVocabPart * sizeof(float), ch.cap);
  k_sample_exact_recover<<<1, kSampThreads, 0, s>>>(ch, logits, lgath, in, outs, fb, ss, exact);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace model::ops
