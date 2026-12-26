#pragma once
// Shared device primitives for K3 TP=3 sampling (sample.cu) and full-vocab 192-bit exact recovery
// (sample_recover.cu): RNG, block reductions, and single-authority step finalization.
#include <climits>
#include <cmath>
#include <cstdint>

#include "model/ops.h"
#include "model/spec_batch.h"

namespace model::ops::detail {

constexpr int kSampThreads = 1024;
constexpr int kSampVec = kVocabPart / 4;  // max float4 per rank row (43136 / 4 = 10784)
static_assert(kVocabPart % 4 == 0 && vocab_n(kRanks - 1) % 4 == 0, "vocab part");
static_assert(kMaxRows <= 64, "exact recovery mask fits in uint64_t");
static_assert(kRanks != 3 || (vocab_lo(0) == 0 && vocab_lo(1) == kVocabPart && vocab_lo(2) == 2 * kVocabPart &&
                              vocab_lo(2) + vocab_n(2) == kVocab),
              "K3 contiguous uneven vocab layout");

__device__ __forceinline__ void st_release_sys_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint64_t mix64(uint64_t x) {
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  x *= 0x94D049BB133111EBull;
  x ^= x >> 32;
  return x;
}

__device__ __forceinline__ float unit(uint64_t h) {
  return fminf(((float)(h >> 40) + 0.5f) * (1.0f / 16777216.0f), 0.99999994f);
}

__device__ __forceinline__ float gumbel(uint64_t h) {
  const float x = fminf(((float)(h >> 32) + 0.5f) * 2.3283064365386963e-10f, 0.99999994f);
  return -logf(-log1pf(-x));
}

__device__ __forceinline__ bool better(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }

// Block reductions (fixed order, result broadcast to every thread).
__device__ inline void block_argmax(float& v, int& i, float* sv, int* si) {
  for (int o = 16; o; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
    const int oi = __shfl_xor_sync(0xffffffffu, i, o);
    if (better(ov, oi, v, i)) v = ov, i = oi;
  }
  const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sv[w] = v, si[w] = i;
  __syncthreads();
  v = sv[0], i = si[0];
  for (int k = 1; k < nw; ++k)
    if (better(sv[k], si[k], v, i)) v = sv[k], i = si[k];
  __syncthreads();
}

__device__ inline float block_sum(float v, float* sv) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sv[w] = v;
  __syncthreads();
  float s = sv[0];
  for (int k = 1; k < nw; ++k) s += sv[k];
  __syncthreads();
  return s;
}

__device__ inline float block_max(float v, float* sv) {
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sv[w] = v;
  __syncthreads();
  float s = sv[0];
  for (int k = 1; k < nw; ++k) s = fmaxf(s, sv[k]);
  __syncthreads();
  return s;
}

// Single-authority step finalization: called by thread 0 of the last CTA in k_sample (fast path)
// OR by thread 0 of k_sample_exact_recover (after repairing flagged rows).
__device__ __forceinline__ void finalize_sample(const StepIn* in, uint32_t s_ctl, SampleOut* outs, int32_t* fb,
                                                SpecState* ss) {
  const int R = in->rows;
  SampleOut& o = outs[in->step % kOutSlots];
  o.ctl = s_ctl;
  int nt = 0;  // the most of any session's
  for (int i = 0; i < min(in->nsess, kMaxSess); ++i) nt = max(nt, min(max(in->samp[i].n_top, 0), kTopLogprobs));
  o.n_top = nt;
  const int spec = ss ? in->spec : kSpecOff;
  if (spec == kSpecOff) {
    o.rows = R;
    __threadfence_system();
    st_release_sys_u32(&o.seq, in->step + 1);
    return;
  }
  const volatile int32_t* vfb = fb;
  if (in->sbatch) {
    SpecVerdict v[kMaxSess];
    spec_batch_verdicts(*in, vfb, spec == kSpecVerify || spec == kSpecHostVerify, v);
    for (int k = 0; k < kMaxSess; ++k) {
      o.sess_row0[k] = v[k].row0, o.sess_step_rows[k] = v[k].step_rows, o.sess_rows[k] = v[k].rows;
      o.sess_pos0[k] = v[k].pos0;
      o.next_srows[k] = 0, o.next_spos0[k] = 0;
      if (!v[k].step_rows) continue;
      // Do not extend speculative acceptance past a numerically corrupt/uncertified row.
      int safe_rows = v[k].rows;
      for (int j = 0; j < v[k].rows; ++j) {
        if (o.row[v[k].row0 + j].flags & kSampBad) {
          safe_rows = j + 1;
          break;
        }
      }
      o.sess_rows[k] = safe_rows;
      ss[k].count = safe_rows;
      ss[k].pos0 = v[k].pos0;
      const int32_t raw_b = in->force >= 0 ? in->force : vfb[v[k].row0 + safe_rows - 1];
      ss[k].bonus = (raw_b >= 0 && raw_b < kVocab) ? raw_b : 0;
    }
    o.rows = R;
    o.pos0 = in->pos[0];
    o.step_rows = R;
    return;
  }
  int n = R - 1;
  if (spec == kSpecVerify || spec == kSpecHostVerify) {
    n = 0;
    while (n < R - 1 && !(o.row[n].flags & kSampBad) && vfb[n] == in->tokens[n + 1]) ++n;
  }
  o.rows = n + 1;
  o.pos0 = in->pos[0];
  o.step_rows = R;
  ss->count = n + 1;
  ss->pos0 = in->pos[0];
  const int32_t raw_b = in->force >= 0 ? in->force : vfb[n];
  ss->bonus = (raw_b >= 0 && raw_b < kVocab) ? raw_b : 0;
}

}  // namespace model::ops::detail
