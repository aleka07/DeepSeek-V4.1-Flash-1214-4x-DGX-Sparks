#pragma once
// Clean-room exact top-k / top-p sampling primitives for K3 TP=3 (uneven vocab shards).
// Provides:
//   - ExactSum192: order-independent 192-bit fixed-point accumulator in units of 2^-149 for binary32
//     weights in [0, 1] (represents sums of up to 129,280 binary32 expf() values with 0 rounding error).
//   - exact_ge / exact_gt: exact 190-bit integer comparison of C >= p*Z and C > p*Z for binary32 p in [0, 1].
//   - SortKey64: descending logit (with -0.0f canonicalized to +0.0f) + ascending global token ID.
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define DSGB10_EXACT_HD __host__ __device__ __forceinline__
#else
#define DSGB10_EXACT_HD inline
#endif

namespace model::ops {

struct ExactSum192 {
  uint64_t w[3] = {0, 0, 0};  // little-endian 192-bit unsigned integer in units of 2^-149

  DSGB10_EXACT_HD void add_f32_unit(float x) {
    if (!(x > 0.f)) return;
    uint32_t bits;
#ifdef __CUDA_ARCH__
    bits = __float_as_uint(x);
#else
    std::memcpy(&bits, &x, sizeof(bits));
#endif
    const uint32_t exp = (bits >> 23) & 0xffu;
    const uint32_t frac = bits & 0x7fffffu;
    if (exp == 0xffu) return;  // ignore inf/nan
    uint64_t mant;
    int shift;  // bit position in units of 2^-149 (subnormal min = 2^-149 -> shift = 0)
    if (exp == 0) {
      mant = frac;
      shift = 0;
    } else {
      mant = (1ull << 23) | frac;
      shift = (int)exp - 1;  // value = mant * 2^(exp - 150); * 2^149 = mant << (exp - 1)
    }
    if (shift < 0 || shift >= 192) return;
    const int idx = shift >> 6;
    const int off = shift & 63;
    const uint64_t lo = mant << off;
    const uint64_t hi = (off == 0) ? 0ull : (mant >> (64 - off));
    uint64_t s = w[idx] + lo;
    uint64_t c = (s < w[idx]) ? 1ull : 0ull;
    w[idx] = s;
    if (idx + 1 < 3) {
      uint64_t s1 = w[idx + 1] + hi;
      uint64_t c1 = (s1 < w[idx + 1]) ? 1ull : 0ull;
      uint64_t s2 = s1 + c;
      c = c1 + ((s2 < s1) ? 1ull : 0ull);
      w[idx + 1] = s2;
    }
    if (idx + 2 < 3 && c) {
      w[idx + 2] += c;
    }
  }

  DSGB10_EXACT_HD void add(const ExactSum192& o) {
    uint64_t c = 0;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      uint64_t s1 = w[i] + o.w[i];
      uint64_t c1 = (s1 < w[i]) ? 1ull : 0ull;
      uint64_t s2 = s1 + c;
      c = c1 + ((s2 < s1) ? 1ull : 0ull);
      w[i] = s2;
    }
  }

  DSGB10_EXACT_HD bool nonzero() const { return (w[0] | w[1] | w[2]) != 0ull; }

  DSGB10_EXACT_HD double to_double() const {
    return ldexp((double)w[0], -149) + ldexp((double)w[1], -85) + ldexp((double)w[2], -21);
  }
};

DSGB10_EXACT_HD int cmp192(const ExactSum192& a, const ExactSum192& b) {
  if (a.w[2] != b.w[2]) return a.w[2] > b.w[2] ? 1 : -1;
  if (a.w[1] != b.w[1]) return a.w[1] > b.w[1] ? 1 : -1;
  if (a.w[0] != b.w[0]) return a.w[0] > b.w[0] ? 1 : -1;
  return 0;
}

DSGB10_EXACT_HD void mul64_wide(uint64_t a, uint64_t b, uint64_t& lo, uint64_t& hi) {
#ifdef __CUDA_ARCH__
  lo = a * b;
  hi = __umul64hi(a, b);
#else
  unsigned __int128 prod = (unsigned __int128)a * (unsigned __int128)b;
  lo = (uint64_t)prod;
  hi = (uint64_t)(prod >> 64);
#endif
}

// Compute floor(p * Z) and whether p * Z has a nonzero fractional part, for finite 0 < p < 1
// and Z < 2^166 (holds for sums of <= 129,280 binary32 values in [0, 1] scaled by 2^149).
DSGB10_EXACT_HD void mul_ratio_floor(float p, const ExactSum192& Z, ExactSum192& out_floor, bool& out_rem) {
  uint32_t bits;
#ifdef __CUDA_ARCH__
  bits = __float_as_uint(p);
#else
  std::memcpy(&bits, &p, sizeof(bits));
#endif
  const uint32_t exp = (bits >> 23) & 0xffu;
  const uint32_t frac = bits & 0x7fffffu;
  const uint64_t q = (exp == 0) ? (uint64_t)frac : ((1ull << 23) | (uint64_t)frac);
  const int s = (exp == 0) ? 149 : (150 - (int)exp);  // 24 <= s <= 149 for 0 < p < 1

  uint64_t p0, c0, t1, c1;
  mul64_wide(Z.w[0], q, p0, c0);
  mul64_wide(Z.w[1], q, t1, c1);
  const uint64_t p1 = t1 + c0;
  c1 += (p1 < t1) ? 1ull : 0ull;
  const uint64_t p2 = Z.w[2] * q + c1;  // Z.w[2] < 2^38, q < 2^24 -> < 2^62 (no overflow)

  const int ws = s >> 6;
  const int bs = s & 63;
  if (ws == 0) {
    out_rem = (bs > 0) && ((p0 & ((1ull << bs) - 1ull)) != 0ull);
    out_floor.w[0] = (bs == 0) ? p0 : ((p0 >> bs) | (p1 << (64 - bs)));
    out_floor.w[1] = (bs == 0) ? p1 : ((p1 >> bs) | (p2 << (64 - bs)));
    out_floor.w[2] = p2 >> bs;
  } else if (ws == 1) {
    out_rem = (p0 != 0ull) || ((bs > 0) && ((p1 & ((1ull << bs) - 1ull)) != 0ull));
    out_floor.w[0] = (bs == 0) ? p1 : ((p1 >> bs) | (p2 << (64 - bs)));
    out_floor.w[1] = (bs == 0) ? p2 : (p2 >> bs);
    out_floor.w[2] = 0ull;
  } else {
    out_rem = (p0 != 0ull) || (p1 != 0ull) || ((bs > 0) && ((p2 & ((1ull << bs) - 1ull)) != 0ull));
    out_floor.w[0] = (bs == 0) ? p2 : (p2 >> bs);
    out_floor.w[1] = 0ull;
    out_floor.w[2] = 0ull;
  }
}

// Exact integer test: C >= p * Z (for finite p in [0, 1], Z < 2^166).
DSGB10_EXACT_HD bool exact_ge(const ExactSum192& C, float p, const ExactSum192& Z) {
  if (!(p > 0.f)) return true;
  if (p >= 1.f) return cmp192(C, Z) >= 0;
  ExactSum192 a;
  bool rem = false;
  mul_ratio_floor(p, Z, a, rem);
  const int c = cmp192(C, a);
  return c > 0 || (c == 0 && !rem);
}

// Exact integer test: C > p * Z (for finite p in [0, 1], Z < 2^166).
DSGB10_EXACT_HD bool exact_gt(const ExactSum192& C, float p, const ExactSum192& Z) {
  if (!(p > 0.f)) return C.nonzero();
  if (p >= 1.f) return cmp192(C, Z) > 0;
  ExactSum192 a;
  bool rem = false;
  mul_ratio_floor(p, Z, a, rem);
  return cmp192(C, a) > 0;
}

// Map IEEE-754 float to uint32_t preserving strict ascending order, then invert for descending order.
// Canonicalizes -0.0f to +0.0f so ties match better(a, ia, b, ib).
DSGB10_EXACT_HD uint32_t f32_to_desc_u32(float v) {
  if (v == 0.0f) v = 0.0f;
  uint32_t u;
#ifdef __CUDA_ARCH__
  u = __float_as_uint(v);
#else
  std::memcpy(&u, &v, sizeof(u));
#endif
  const uint32_t asc = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
  return ~asc;
}

// 64-bit sortable key: high 32 bits = descending logit, low 32 bits = ascending global token ID.
DSGB10_EXACT_HD uint64_t make_desc_key(float logit, uint32_t global_id) {
  return ((uint64_t)f32_to_desc_u32(logit) << 32) | (uint64_t)global_id;
}

}  // namespace model::ops

namespace ops {
using model::ops::cmp192;
using model::ops::exact_ge;
using model::ops::exact_gt;
using model::ops::ExactSum192;
using model::ops::f32_to_desc_u32;
using model::ops::make_desc_key;
}  // namespace ops
