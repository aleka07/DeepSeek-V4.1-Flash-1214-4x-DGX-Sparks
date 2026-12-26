// Adversarial unit test for ExactSum192 + exact 190-bit integer thresholds + 8-bit distributed radix
// selection over uneven TP=3 sharded ranks (129,280 vocab = 43,136 + 43,136 + 43,008) covering
// signed-zero canonicalization, M=2^24 cancellation, subnormal vs zero tails, shard boundary ties
// (43135/43136, 86271/86272, 129279), K > 512, and top_p edge cases.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "model/config.h"
#include "model/sample_exact.cuh"

using model::kRanks;
using model::kVocab;
using model::kVocabPart;
using model::vocab_lo;
using model::vocab_n;

static_assert(kRanks != 3 || (kVocabPart == 43136 && vocab_lo(0) == 0 && vocab_n(0) == 43136 &&
                              vocab_lo(1) == 43136 && vocab_n(1) == 43136 &&
                              vocab_lo(2) == 86272 && vocab_n(2) == 43008 &&
                              vocab_lo(2) + vocab_n(2) == kVocab),
              "TP=3 uneven vocab partition");

struct Tok {
  float logit;
  uint32_t id;
};

static bool tok_better(const Tok& a, const Tok& b) {
  if (a.logit != b.logit) return a.logit > b.logit;
  return a.id < b.id;
}

// Reference exact CPU oracle: sort by (descending logit, ascending id), compute ExactSum192 over top-K,
// find smallest prefix whose exact integer mass satisfies exact_ge(cum, top_p, Z_K).
static int oracle_nucleus_count(const std::vector<float>& logits, float T, int top_k, float top_p,
                                uint64_t& out_boundary_key) {
  std::vector<Tok> all(kVocab);
  float M = -INFINITY;
  for (int i = 0; i < kVocab; ++i) {
    all[i] = {logits[i], (uint32_t)i};
    if (logits[i] > M) M = logits[i];
  }
  std::sort(all.begin(), all.end(), tok_better);
  const int K = (top_k > 0 && top_k < kVocab) ? top_k : kVocab;
  const float invT = 1.f / T;
  model::ops::ExactSum192 Zk;
  for (int i = 0; i < K; ++i) Zk.add_f32_unit(expf((all[i].logit - M) * invT));
  if (top_p >= 1.f) {
    out_boundary_key = model::ops::make_desc_key(all[K - 1].logit, all[K - 1].id);
    return K;
  }
  if (!(top_p > 0.f)) {
    out_boundary_key = model::ops::make_desc_key(all[0].logit, all[0].id);
    return 1;
  }
  model::ops::ExactSum192 cum;
  for (int i = 0; i < K; ++i) {
    cum.add_f32_unit(expf((all[i].logit - M) * invT));
    if (model::ops::exact_ge(cum, top_p, Zk)) {
      out_boundary_key = model::ops::make_desc_key(all[i].logit, all[i].id);
      return i + 1;
    }
  }
  out_boundary_key = model::ops::make_desc_key(all[K - 1].logit, all[K - 1].id);
  return K;
}

// 8-bit distributed radix selector using exact 190-bit integer thresholds over uneven rank shards.
static int radix_nucleus_count(const std::vector<float>& logits, float T, int top_k, float top_p,
                               uint64_t& out_boundary_key) {
  float M = -INFINITY;
  int Mi = 0;
  for (int i = 0; i < kVocab; ++i)
    if (logits[i] > M) M = logits[i], Mi = i;
  const float invT = 1.f / T;

  uint64_t k_bound = ~0ull;
  const int K = (top_k > 0 && top_k < kVocab) ? top_k : kVocab;
  if (K < kVocab) {
    uint64_t prefix = 0;
    int rem = K;
    for (int pass = 7; pass >= 0; --pass) {
      const int shift = pass * 8;
      const uint64_t mask = (pass == 7) ? 0ull : (~0ull << (shift + 8));
      int hist[256] = {};
      for (int r = 0; r < kRanks; ++r) {
        const int base = vocab_lo(r), n = vocab_n(r);
        for (int j = 0; j < n; ++j) {
          const uint64_t key = model::ops::make_desc_key(logits[base + j], (uint32_t)(base + j));
          if ((key & mask) == prefix) hist[(key >> shift) & 0xffu]++;
        }
      }
      int chosen = 0;
      for (int b = 0; b < 256; ++b) {
        if (rem <= hist[b]) {
          chosen = b;
          break;
        }
        rem -= hist[b];
      }
      prefix |= ((uint64_t)chosen << shift);
    }
    k_bound = prefix;
  }

  model::ops::ExactSum192 Zk;
  for (int r = 0; r < kRanks; ++r) {
    model::ops::ExactSum192 local_z;
    const int base = vocab_lo(r), n = vocab_n(r);
    for (int j = 0; j < n; ++j) {
      const uint64_t key = model::ops::make_desc_key(logits[base + j], (uint32_t)(base + j));
      if (key <= k_bound) local_z.add_f32_unit(expf((logits[base + j] - M) * invT));
    }
    Zk.add(local_z);
  }
  if (top_p >= 1.f) {
    out_boundary_key = k_bound;
    return K;
  }
  if (!(top_p > 0.f)) {
    out_boundary_key = model::ops::make_desc_key(M, (uint32_t)Mi);
    return 1;
  }

  uint64_t prefix = 0;
  model::ops::ExactSum192 acc;
  int count = 0;
  for (int pass = 7; pass >= 0; --pass) {
    const int shift = pass * 8;
    const uint64_t mask = (pass == 7) ? 0ull : (~0ull << (shift + 8));
    model::ops::ExactSum192 bmass[256];
    int bcnt[256] = {};
    for (int r = 0; r < kRanks; ++r) {
      const int base = vocab_lo(r), n = vocab_n(r);
      for (int j = 0; j < n; ++j) {
        const uint64_t key = model::ops::make_desc_key(logits[base + j], (uint32_t)(base + j));
        if (key <= k_bound && (key & mask) == prefix) {
          const int bin = (int)((key >> shift) & 0xffu);
          bmass[bin].add_f32_unit(expf((logits[base + j] - M) * invT));
          bcnt[bin]++;
        }
      }
    }
    int chosen = -1, last_ne = 0;
    for (int b = 0; b < 256; ++b) {
      if (bcnt[b] == 0) continue;
      last_ne = b;
      model::ops::ExactSum192 cand = acc;
      cand.add(bmass[b]);
      if (model::ops::exact_ge(cand, top_p, Zk)) {
        chosen = b;
        break;
      }
      acc = cand;
      count += bcnt[b];
    }
    if (chosen < 0) chosen = last_ne;
    prefix |= ((uint64_t)chosen << shift);
  }
  out_boundary_key = prefix;
  return count + 1;
}

int main() {
  int fails = 0;

  // Test 1: -0.0f canonicalization matches better()
  {
    const uint64_t k_neg0 = model::ops::make_desc_key(-0.0f, 10u);
    const uint64_t k_pos0 = model::ops::make_desc_key(+0.0f, 20u);
    const bool ok = (k_neg0 < k_pos0) && (model::ops::f32_to_desc_u32(-0.0f) == model::ops::f32_to_desc_u32(+0.0f));
    printf("[%s] signed_zero_canon      k(-0,10)<k(+0,20)=%d\n", ok ? "PASS" : "FAIL", (int)ok);
    if (!ok) fails++;
  }

  // Test 2: Exact 190-bit integer tie / subnormal boundary
  {
    model::ops::ExactSum192 Z{}, C{};
    Z.add_f32_unit(1.0f);
    Z.add_f32_unit(1.0f);
    C.add_f32_unit(1.0f);
    const bool ok = model::ops::exact_ge(C, 0.5f, Z) && !model::ops::exact_gt(C, 0.5f, Z) &&
                    !model::ops::exact_ge(C, std::nextafter(0.5f, 1.0f), Z) &&
                    model::ops::exact_gt(C, std::nextafter(0.5f, 0.0f), Z);
    printf("[%s] exact190_half_boundary ok=%d\n", ok ? "PASS" : "FAIL", (int)ok);
    if (!ok) fails++;
  }

  struct Case {
    const char* name;
    float T;
    int K;
    float P;
  };
  Case cases[] = {
      {"flat_spikes_p95", 1.0f, 0, 0.95f},
      {"all_equal_p95", 1.0f, 0, 0.95f},
      {"tied_k257_p10", 0.7f, 257, 1.0f},
      {"tied_k4096_p90", 1.0f, 4096, 0.90f},
      {"single_rank_hot_p99", 0.7f, 512, 0.99f},
      {"last_real_row_win", 1.0f, 0, 0.50f},
      {"all_negative_p90", 0.8f, 0, 0.90f},
      {"shard_boundary_ties", 1.0f, 0, 0.75f},    // Ties straddling 43135/43136, 86271/86272, 129279
      {"large_M_2p24_2ties", 1.0f, 0, 0.95f},     // M=2^24 cancellation counterexample: must give nucleus=2
      {"signed_zero_70ties_sub", 1.0f, 0, 0.50f}, // -0.0f/+0.0f + subnormal tail (-100): exact 192-bit -> 36
      {"signed_zero_70ties_zero", 1.0f, 0, 0.50f},// -0.0f/+0.0f + zero tail (-1000): exact 192-bit -> 35
      {"k600_overflow_p80", 1.0f, 600, 0.80f},    // K > 512
  };

  for (int ci = 0; ci < (int)(sizeof(cases) / sizeof(cases[0])); ++ci) {
    std::vector<float> logits(kVocab, 0.f);
    if (ci == 0) {
      for (int r = 0; r < kRanks; ++r) logits[vocab_lo(r) + 7] = 1.0f;
    } else if (ci == 1) {
      std::fill(logits.begin(), logits.end(), 3.5f);
    } else if (ci == 2 || ci == 3) {
      for (int i = 0; i < kVocab; ++i) logits[i] = -0.001f * (i % 500);
    } else if (ci == 4) {
      for (int i = 0; i < kVocab; ++i) logits[i] = -5.f;
      for (int j = 0; j < 600; ++j) logits[vocab_lo(kRanks - 1) + j] = 2.0f - 0.003f * j;
    } else if (ci == 5) {
      for (int i = 0; i < kVocab; ++i) logits[i] = -10.f;
      logits[kVocab - 1] = 12.5f;  // last real row on rank 2 (129279)
    } else if (ci == 6) {
      for (int i = 0; i < kVocab; ++i) logits[i] = -100.f - 0.0001f * (i % 997);
      logits[kVocab - 1] = -2.5f;
      logits[vocab_lo(1) + 42] = -3.0f;
    } else if (ci == 7) {
      std::fill(logits.begin(), logits.end(), -50.f);
      logits[vocab_lo(1) - 1] = 2.0f;  // 43135
      logits[vocab_lo(1)] = 2.0f;      // 43136
      logits[vocab_lo(2) - 1] = 2.0f;  // 86271
      logits[vocab_lo(2)] = 2.0f;      // 86272
      logits[kVocab - 1] = 2.0f;       // 129279
    } else if (ci == 8) {
      std::fill(logits.begin(), logits.end(), 0.f);
      logits[13] = 16777216.0f;
      logits[kVocab - 1] = 16777216.0f;  // 2^24 tie across rank 0 and rank 2 last row
    } else if (ci == 9) {
      std::fill(logits.begin(), logits.end(), -100.f);
      for (int j = 0; j < 70; ++j) logits[j * 1000] = (j & 1) ? -0.0f : +0.0f;
    } else if (ci == 10) {
      std::fill(logits.begin(), logits.end(), -1000.f);
      for (int j = 0; j < 70; ++j) logits[j * 1000] = (j & 1) ? -0.0f : +0.0f;
    } else if (ci == 11) {
      for (int i = 0; i < kVocab; ++i) logits[i] = -20.f;
      for (int j = 0; j < 700; ++j) logits[j * 100] = 5.0f - 0.0005f * j;
    }
    uint64_t ok_key = 0, rk_key = 0;
    const int ok_n = oracle_nucleus_count(logits, cases[ci].T, cases[ci].K, cases[ci].P, ok_key);
    const int rk_n = radix_nucleus_count(logits, cases[ci].T, cases[ci].K, cases[ci].P, rk_key);
    bool pass = (ok_n == rk_n && ok_key == rk_key);
    if (ci == 7 && ok_n != 4) pass = false;  // 5 equal top logits at p=0.75 -> ceil(3.75) = 4
    if (ci == 8 && ok_n != 2) pass = false;  // M=2^24 2-tie MUST keep 2 tokens
    if (ci == 9 && ok_n != 36) pass = false; // 70 ties + 129,210 subnormals (-100) at p=0.50 -> 36
    if (ci == 10 && ok_n != 35) pass = false;// 70 ties + zero tail (-1000) at p=0.50 -> 35
    printf("[%s] %-23s K=%-5d P=%.2f -> oracle=%d radix=%d key_match=%d\n",
           pass ? "PASS" : "FAIL", cases[ci].name, cases[ci].K, cases[ci].P, ok_n, rk_n, (int)(ok_key == rk_key));
    if (!pass) fails++;
  }
  return fails == 0 ? 0 : 1;
}
