// One attention layer of SO3LR (layers 1+: ev != 0) on the CPU, forward and backward, for
// so3lr/flash/cpu.py: OpenMP over unordered neighbour pairs (computed once from the lower atom).
//
// Two execution paths (identical per-pair arithmetic, selected via so3lr_attn_hybrid / SO3LR_CPU_ATTN):
// - gather (small/medium systems): forward streams per-pair filters to Wst [pairs, 2F] and scores
//   to S [slots, 2*NH]; backward runs B1 (per-atom score/u/v1 cotangents) -> B2 (batched pair
//   GEMM for dr/gcin) -> B3 (per-atom q/k/ev gather from Wst).
// - hybrid (large systems / >=16 threads): forward keeps only S (no Wst); backward runs B1 ->
//   B2+B3 fused per atom range using SCH2 halo rows (recomputing filters in 2W-packed 6x2 macro-
//   batches, writing remote-range partners to thread-local halo rows) -> halo reduction.
//
// Widths at compile time: -DVF (features), -DVNH (heads = degree entries), -DVM (equivariant
// components), -DVSH (the spherical filters' hidden units). The degree entry and the harmonic
// of each component (md, yc) and the degrees' weights (cdeg) at run time.
#include "omp_shim.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sys/mman.h>
#include <type_traits>
#include <utility>
#include <vector>

#include "dense.h"
#include "pin.h"
#include "sched.h"
#include "xla/ffi/api/ffi.h"
#if defined(__x86_64__) && defined(__AVX__)
#include <immintrin.h>
#define ATTN_NT 1                          // non-temporal stores (stream_row)
#elif defined(__aarch64__)
#include <arm_neon.h>
#define ATTN_NT_ARM64 1                    // ARM64 stnp non-temporal stores (stream_row)
#endif

namespace ffi = xla::ffi;

#ifndef VF
#define VF 128
#endif
#ifndef VNH
#define VNH 4
#endif
#ifndef VM
#define VM 24
#endif
#ifndef VSH
#define VSH 32
#endif
constexpr int F = VF, NH = VNH, M = VM, SH = VSH, G = F / NH;
constexpr int NY = 24;                     // real spherical harmonics, degrees 1-4
static_assert(F % NH == 0, "a head per degree entry, F / NH features each");

#include "ylm.h"                           // the real spherical harmonics (YC, ylm_s, ylm_vjp_s)

template <typename T>
struct Params {
  const int32_t *nbr, *rev, *pidx;        // rows (sorted), j's slot of i (-1: padding), the pair
  const T *ce, *rt, *u, *q1, *k1, *v1, *q2, *k2, *ev;
  const T *wa1, *ba1, *wb1, *bb1, *wa2, *ba2, *wb2, *bb2, *tab, *cdeg;   // tab [nodes, 4, F]: t1v t1d t2v t2d
  const T *wbt1, *wbt2;               // wb1, wb2 transposed: [F, SH]
  const int32_t *md, *yc;
  T spacing;
  int n, K, nodes, threads;
  // from md (finish_params): each degree entry's components a contiguous run [moff[e],
  // moff[e + 1]) (so3lr's layout; else the per-component loops)
  int moff[NH + 1];
  bool mrun = false;
};

template <typename T>
static void finish_params(Params<T>& p) {
  p.mrun = p.md[0] == 0;
  for (int m = 1; m < M; ++m) p.mrun = p.mrun && (p.md[m] == p.md[m - 1] || p.md[m] == p.md[m - 1] + 1);
  p.mrun = p.mrun && p.md[M - 1] == NH - 1;
  p.moff[0] = 0;
  for (int e = 0; e < NH; ++e) {
    int m = p.moff[e];
    while (p.mrun && m < M && p.md[m] == e) ++m;
    p.moff[e + 1] = m;
  }
}

// 32-byte vectors (dense.h): the filters' products with their sums in registers
template <typename T> using V = PV<T>;
template <typename T> constexpr int VW = W8<T>;
template <typename T>
static inline V<T> vload(const T* p) { return pload(p); }
template <typename T>
static inline void vstore(T* p, V<T> v) { pstore(p, v); }
template <typename T>
static inline V<T> vsplat(T x) { return V<T>{} + x; }
template <typename T>
static inline T hsum(V<T> v) {                 // the lanes' sum, in lane order
#if defined(__ARM_NEON)
  if constexpr (sizeof(T) == 4) {
    float32x4_t lo, hi;
    __builtin_memcpy(&lo, &v, 16);
    __builtin_memcpy(&hi, reinterpret_cast<const char*>(&v) + 16, 16);
    return vaddvq_f32(vaddq_f32(lo, hi));
  }
#endif
  T s = v[0];
  for (int k = 1; k < VW<T>; ++k) s += v[k];
  return s;
}
// the lane sums of four vectors (float32 with AVX or NEON)
template <typename T>
static inline void sum4(V<T> a, V<T> b, V<T> c, V<T> d, T* r) {
#if defined(__AVX__)
  if constexpr (sizeof(T) == 4) {
    const __m256 t = _mm256_hadd_ps(_mm256_hadd_ps((__m256)a, (__m256)b), _mm256_hadd_ps((__m256)c, (__m256)d));
    _mm_storeu_ps((float*)r, _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1)));
    return;
  }
#elif defined(__ARM_NEON)
  if constexpr (sizeof(T) == 4) {
    auto fold = [](V<float> v) {
      float32x4_t lo, hi;
      __builtin_memcpy(&lo, &v, 16);
      __builtin_memcpy(&hi, reinterpret_cast<const char*>(&v) + 16, 16);
      return vaddq_f32(lo, hi);
    };
    const float32x4_t ab = vpaddq_f32(fold(a), fold(b));
    const float32x4_t cd = vpaddq_f32(fold(c), fold(d));
    vst1q_f32((float*)r, vpaddq_f32(ab, cd));
    return;
  }
#endif
  r[0] = hsum<T>(a); r[1] = hsum<T>(b); r[2] = hsum<T>(c); r[3] = hsum<T>(d);
}

#if defined(DENSE_FAST_SIG)
#define ATTN_FAST_SIG 1
static inline void silu8(const float* pre, float* sg, float* h) {
  const __m256 z = _mm256_loadu_ps(pre);
  const __m256 s = psig8(z);
  _mm256_storeu_ps(sg, s);
  _mm256_storeu_ps(h, _mm256_mul_ps(z, s));
}
#endif

// float32 per-component sums over a slot's degree entries, 8 components at a time:
// acc[m] += g[md[m]] x[m] with g[md[m]] from a permutation of the NH g's (AVX2, M % 8 == 0,
// NH <= 8; else the scalar loops). The products and sums are the scalar loops' (in order).
#if defined(__AVX2__) && defined(__FMA__)
#define ATTN_PERM 1
static inline __m256 load_g(const float* g) {      // the NH g's in the low lanes (the rest unused)
  if constexpr (NH == 8) return _mm256_loadu_ps(g);
  if constexpr (NH == 4) return _mm256_castps128_ps256(_mm_loadu_ps(g));
  alignas(32) float t[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int e = 0; e < NH && e < 8; ++e) t[e] = g[e];
  return _mm256_load_ps(t);
}
static inline __m256 perm_g(__m256 g, const int32_t* md8) {
  return _mm256_permutevar8x32_ps(g, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(md8)));
}
#endif

// Panel-packed 2-vector column microkernel (64 B sequential stride, zero L1d power-of-2 set
// conflicts) with MR=6/4/1 register blocking (12 accum + 2 weight + 1 bcast = 15/16 AVX2 YMMs).
// gemm_packed is kept noinline so GCC dedicates all 16 YMMs to the GEMM with zero register spills.
template <typename T, int K, int MR, bool ADD, typename RowA, typename RowC>
static inline __attribute__((always_inline)) void gemm_panel_mr(RowA row_a, const T* wp0, RowC row_c, int q0, int cb) {
  constexpr int W = VW<T>, BLK = 2 * W;
  V<T> acc[MR][2];
  for (int m = 0; m < MR; ++m) {
    if constexpr (ADD) { acc[m][0] = vload(row_c(q0 + m) + cb); acc[m][1] = vload(row_c(q0 + m) + cb + W); }
    else               { acc[m][0] = V<T>{}; acc[m][1] = V<T>{}; }
  }
  const T* wp = wp0;
  for (int k = 0; k < K; ++k, wp += BLK) {
    V<T> w0 = vload(wp), w1 = vload(wp + W);
    pin_reg(w0); pin_reg(w1);
    for (int m = 0; m < MR; ++m) {
      const T a = row_a(q0 + m)[k];
      acc[m][0] += a * w0;
      acc[m][1] += a * w1;
    }
  }
  for (int m = 0; m < MR; ++m) {
    vstore(row_c(q0 + m) + cb, acc[m][0]);
    vstore(row_c(q0 + m) + cb + W, acc[m][1]);
  }
}

template <typename T, int K, int N, bool ADD, typename RowA, typename RowC>
static __attribute__((noinline)) void gemm_packed(RowA row_a, const T* wp_all, RowC row_c, int np) {
  constexpr int BLK = 2 * VW<T>;
  if constexpr (N % BLK == 0) {
    for (int cb = 0; cb < N; cb += BLK) {
      const T* const wp0 = wp_all + (size_t)cb * K;
      int q0 = 0;
      for (; q0 + 6 <= np; q0 += 6) gemm_panel_mr<T, K, 6, ADD>(row_a, wp0, row_c, q0, cb);
      if (q0 + 4 <= np) { gemm_panel_mr<T, K, 4, ADD>(row_a, wp0, row_c, q0, cb); q0 += 4; }
      for (; q0 < np; ++q0) gemm_panel_mr<T, K, 1, ADD>(row_a, wp0, row_c, q0, cb);
    }
    return;
  }
  for (int c = 0; c < N; ++c)
    for (int q = 0; q < np; ++q) {
      T a = ADD ? row_c(q)[c] : T(0);
      for (int k = 0; k < K; ++k) a += row_a(q)[k] * wp_all[(size_t)k * N + c];
      row_c(q)[c] = a;
    }
}

template <typename T>
static inline void gemm_h_wb_blk(const T (*h)[SH], const T* wb, T* const* w, int np) {
  gemm_packed<T, SH, F, true>([&](int q) { return h[q]; }, wb, [&](int q) { return w[q]; }, np);
}
template <typename T>
static inline void gemm_h_wb_pair(const T (*h1)[SH], const T (*h2)[SH], const T* wb1, const T* wb2,
                                  T* const* w1, T* const* w2, int np) {
#if defined(__ARM_FEATURE_SME2)
  if constexpr (std::is_same<T, float>::value
#if defined(SO3LR_SME2_F64)
                || std::is_same<T, double>::value
#endif
  ) {
    constexpr int S = sme2::Ops<T>::SVL;
    if constexpr (F % S == 0 && SH <= 256) {
      if (sme2::available<T>() && np <= 2 * S) {
        sme2::gemm_pair_ptrs_add<T>(&h1[0][0], &h2[0][0], SH, wb1, wb2, SH, F, w1, w2, np);
        return;
      }
    }
  }
#endif
  gemm_h_wb_blk<T>(h1, wb1, w1, np);
  gemm_h_wb_blk<T>(h2, wb2, w2, np);
}
template <typename T>
static inline void gemm_gt_wbt_blk(const T (*gt)[F], const T* wbt, T (*gh)[SH], int np) {
  gemm_packed<T, F, SH, false>([&](int q) { return gt[q]; }, wbt, [&](int q) { return gh[q]; }, np);
}
template <typename T>
static inline void gemm_gt_wbt_pair(const T (*gt1)[F], const T (*gt2)[F], const T* wbt1, const T* wbt2,
                                    T (*gh1)[SH], T (*gh2)[SH], int np) {
#if defined(__ARM_FEATURE_SME2)
  if constexpr (std::is_same<T, float>::value
#if defined(SO3LR_SME2_F64)
                || std::is_same<T, double>::value
#endif
  ) {
    constexpr int S = sme2::Ops<T>::SVL;
    if constexpr (SH % S == 0 && F <= 384) {
      if (sme2::available<T>() && np <= 2 * S) {
        sme2::gemm_pair_strided<T>(&gt1[0][0], &gt2[0][0], F, wbt1, wbt2, F, SH, &gh1[0][0], &gh2[0][0], SH, np);
        return;
      }
    }
  }
#endif
  gemm_gt_wbt_blk<T>(gt1, wbt1, gh1, np);
  gemm_gt_wbt_blk<T>(gt2, wbt2, gh2, np);
}

// Filter evaluation for up to BP pairs {i, j} (i < j): per-degree |ev_j - ev_i|^2,
// spherical MLP hidden layers (pre-activations + sigmoids kept), (W) w = h Wb + b + Hermite(rt),
// and (DERIV) radial Hermite d/d(rt).
template <typename T, bool W, bool DERIV, int BP>
struct Batch {
  static constexpr int CAP = BP;
  int np;
  int ii[BP], a[BP], b[BP], j[BP], pid[BP];   // the lower atom, its slot, j's slot of i, the partner, the pair
  T c[BP];
  alignas(64) T diff[BP][M];
  alignas(64) T pre1[BP][SH], pre2[BP][SH], sg1[BP][SH], sg2[BP][SH], h1[BP][SH], h2[BP][SH];
  T* wst = nullptr;                      // (W) the kept filters: pair p's w1 at wst + 2 F p, w2 after (null: in loc)
  bool stream = false;                   // (W) the filters in loc all the same, the caller streams them to wst
  T *w1[BP], *w2[BP];                    // (W) the batch's rows there
  alignas(64) T loc[W ? BP : 1][2 * F];  // (W) the filters in cache (no wst, or stream)
  alignas(64) T dr1[DERIV ? BP : 1][F], dr2[DERIV ? BP : 1][F];

  inline void run(const Params<T>& p) {
    const T h = p.spacing, inv_h = T(1) / h;
    int i0_a[BP];
    T uu_a[BP];
    // Phase 1: spherical hidden layers (vectorized ev_diff + batched wa/silu) & precompute table coords + prefetch
    alignas(64) T cin_a[BP][NH];
    for (int q = 0; q < np; ++q) {
      if constexpr (W || DERIV) {
        const T t = p.rt[a[q]] * inv_h;
        T i0f = std::floor(t);
        i0f = i0f < T(0) ? T(0) : (i0f > T(p.nodes - 2) ? T(p.nodes - 2) : i0f);
        const int i0 = (int)i0f;
        i0_a[q] = i0;
        uu_a[q] = t - i0f;
        if (q < 3) {
          const char* cp = reinterpret_cast<const char*>(p.tab + (size_t)i0 * 4 * F);
          for (size_t o = 0; o < sizeof(T) * 8 * F; o += cpupin::CACHE_LINE) __builtin_prefetch(cp + o);
        }
      }
      const T* evi = p.ev + (size_t)ii[q] * M;
      const T* evj = p.ev + (size_t)j[q] * M;
      if constexpr (W) {
        if (wst && !stream) { w1[q] = wst + (size_t)pid[q] * 2 * F; w2[q] = w1[q] + F; }
        else { w1[q] = loc[q]; w2[q] = loc[q] + F; }
      }
      T* cin = cin_a[q];
      if (p.mrun) {
        if constexpr (M % VW<T> == 0) {
          alignas(32) T sq[M];
          for (int m = 0; m < M; m += VW<T>) {
            const V<T> d = vload(evj + m) - vload(evi + m);
            vstore(diff[q] + m, d);
            vstore(sq + m, d * d);
          }
          for (int e = 0; e < NH; ++e) {
            T c2 = 0;
            for (int m = p.moff[e]; m < p.moff[e + 1]; ++m) c2 += sq[m];
            cin[e] = c2 * p.cdeg[e];
          }
        } else {
          for (int e = 0; e < NH; ++e) {
            T c2 = 0;
            for (int m = p.moff[e]; m < p.moff[e + 1]; ++m) {
              const T d = evj[m] - evi[m];
              diff[q][m] = d;
              c2 += d * d;
            }
            cin[e] = c2 * p.cdeg[e];
          }
        }
      } else {
        for (int e = 0; e < NH; ++e) cin[e] = 0;
        for (int m = 0; m < M; ++m) {
          diff[q][m] = evj[m] - evi[m];
          cin[p.md[m]] += diff[q][m] * diff[q][m];
        }
        for (int e = 0; e < NH; ++e) cin[e] *= p.cdeg[e];
      }
    }
#if defined(DENSE_NEON_SIG)
    if constexpr (std::is_same<T, float>::value && SH % 4 == 0) {
      int q = 0;
      for (; q + 4 <= np; q += 4) {
        for (int s = 0; s < SH; s += 4) {
          float32x4_t b1 = vld1q_f32(p.ba1 + s), b2 = vld1q_f32(p.ba2 + s);
          float32x4_t x0 = b1, x1 = b1, x2 = b1, x3 = b1;
          float32x4_t y0 = b2, y1 = b2, y2 = b2, y3 = b2;
          for (int e = 0; e < NH; ++e) {
            const float32x4_t w1v = vld1q_f32(p.wa1 + e * SH + s);
            const float32x4_t w2v = vld1q_f32(p.wa2 + e * SH + s);
            const float c0 = cin_a[q][e], c1 = cin_a[q + 1][e], c2 = cin_a[q + 2][e], c3 = cin_a[q + 3][e];
            x0 = vfmaq_n_f32(x0, w1v, c0); x1 = vfmaq_n_f32(x1, w1v, c1);
            x2 = vfmaq_n_f32(x2, w1v, c2); x3 = vfmaq_n_f32(x3, w1v, c3);
            y0 = vfmaq_n_f32(y0, w2v, c0); y1 = vfmaq_n_f32(y1, w2v, c1);
            y2 = vfmaq_n_f32(y2, w2v, c2); y3 = vfmaq_n_f32(y3, w2v, c3);
          }
          vst1q_f32(pre1[q] + s, x0); vst1q_f32(pre1[q + 1] + s, x1);
          vst1q_f32(pre1[q + 2] + s, x2); vst1q_f32(pre1[q + 3] + s, x3);
          const float32x4_t sx0 = psig4(x0), sx1 = psig4(x1), sx2 = psig4(x2), sx3 = psig4(x3);
          vst1q_f32(sg1[q] + s, sx0); vst1q_f32(sg1[q + 1] + s, sx1);
          vst1q_f32(sg1[q + 2] + s, sx2); vst1q_f32(sg1[q + 3] + s, sx3);
          vst1q_f32(h1[q] + s, vmulq_f32(x0, sx0)); vst1q_f32(h1[q + 1] + s, vmulq_f32(x1, sx1));
          vst1q_f32(h1[q + 2] + s, vmulq_f32(x2, sx2)); vst1q_f32(h1[q + 3] + s, vmulq_f32(x3, sx3));
          vst1q_f32(pre2[q] + s, y0); vst1q_f32(pre2[q + 1] + s, y1);
          vst1q_f32(pre2[q + 2] + s, y2); vst1q_f32(pre2[q + 3] + s, y3);
          const float32x4_t sy0 = psig4(y0), sy1 = psig4(y1), sy2 = psig4(y2), sy3 = psig4(y3);
          vst1q_f32(sg2[q] + s, sy0); vst1q_f32(sg2[q + 1] + s, sy1);
          vst1q_f32(sg2[q + 2] + s, sy2); vst1q_f32(sg2[q + 3] + s, sy3);
          vst1q_f32(h2[q] + s, vmulq_f32(y0, sy0)); vst1q_f32(h2[q + 1] + s, vmulq_f32(y1, sy1));
          vst1q_f32(h2[q + 2] + s, vmulq_f32(y2, sy2)); vst1q_f32(h2[q + 3] + s, vmulq_f32(y3, sy3));
        }
      }
      for (; q < np; ++q) {
        for (int s = 0; s < SH; s += 4) {
          float32x4_t x = vld1q_f32(p.ba1 + s), y = vld1q_f32(p.ba2 + s);
          for (int e = 0; e < NH; ++e) {
            x = vfmaq_n_f32(x, vld1q_f32(p.wa1 + e * SH + s), cin_a[q][e]);
            y = vfmaq_n_f32(y, vld1q_f32(p.wa2 + e * SH + s), cin_a[q][e]);
          }
          vst1q_f32(pre1[q] + s, x); vst1q_f32(pre2[q] + s, y);
          const float32x4_t sx = psig4(x), sy = psig4(y);
          vst1q_f32(sg1[q] + s, sx); vst1q_f32(sg2[q] + s, sy);
          vst1q_f32(h1[q] + s, vmulq_f32(x, sx)); vst1q_f32(h2[q] + s, vmulq_f32(y, sy));
        }
      }
    } else
#endif
    {
      for (int q = 0; q < np; ++q) {
        const T* cin = cin_a[q];
#pragma omp simd
        for (int s = 0; s < SH; ++s) {
          T x = p.ba1[s], y = p.ba2[s];
          for (int e = 0; e < NH; ++e) {
            x += cin[e] * p.wa1[e * SH + s];
            y += cin[e] * p.wa2[e * SH + s];
          }
          pre1[q][s] = x; pre2[q][s] = y;
        }
#if defined(ATTN_FAST_SIG)
        if constexpr (std::is_same<T, float>::value && SH % 8 == 0) {
          for (int s = 0; s < SH; s += 8) {
            silu8(pre1[q] + s, sg1[q] + s, h1[q] + s);
            silu8(pre2[q] + s, sg2[q] + s, h2[q] + s);
          }
        } else
#endif
        {
#pragma omp simd
          for (int s = 0; s < SH; ++s) {
            const T x = T(1) / (T(1) + pexp(-pre1[q][s])), y = T(1) / (T(1) + pexp(-pre2[q][s]));
            sg1[q][s] = x; sg2[q][s] = y;
            h1[q][s] = pre1[q][s] * x; h2[q][s] = pre2[q][s] * y;
          }
        }
      }
    }
    // Phase 2: radial Hermite interpolation (split Ch1 / Ch2 -> zero register spills, lookahead prefetch)
    if constexpr (W || DERIV) {
      for (int q = 0; q < np; ++q) {
        if (q + 3 < np) {
          const char* cp = reinterpret_cast<const char*>(p.tab + (size_t)i0_a[q + 3] * 4 * F);
          for (size_t o = 0; o < sizeof(T) * 8 * F; o += cpupin::CACHE_LINE) __builtin_prefetch(cp + o);
        }
        const int i0 = i0_a[q];
        const T uu = uu_a[q], u2 = uu * uu, u3 = u2 * uu;
        const T *a0 = p.tab + (size_t)i0 * 4 * F, *b0 = a0 + F, *e0 = a0 + 2 * F, *f0 = a0 + 3 * F;
        const T *a1 = a0 + 4 * F, *b1 = b0 + 4 * F, *e1 = e0 + 4 * F, *f1 = f0 + 4 * F;
        if constexpr (W && DERIV) {
          const T c0 = T(2) * u3 - T(3) * u2 + T(1), c1 = T(3) * u2 - T(2) * u3;
          const T c2 = h * (u3 - T(2) * u2 + uu), c3 = h * (u3 - u2);
          const T g0 = (T(6) * u2 - T(6) * uu) * inv_h;
          const T g2 = T(3) * u2 - T(4) * uu + T(1), g3 = T(3) * u2 - T(2) * uu;
          T *ow1 = w1[q], *od1 = dr1[q], *ow2 = w2[q], *od2 = dr2[q];
          const T *bb1 = p.bb1, *bb2 = p.bb2;
#pragma omp simd
          for (int f = 0; f < F; ++f) {
            const T x0 = a0[f], x1 = a1[f], y0 = b0[f], y1 = b1[f];
            ow1[f] = bb1[f] + (c0 * x0 + c1 * x1 + c2 * y0 + c3 * y1);
            od1[f] = g0 * (x0 - x1) + g2 * y0 + g3 * y1;
          }
#pragma omp simd
          for (int f = 0; f < F; ++f) {
            const T x0 = e0[f], x1 = e1[f], y0 = f0[f], y1 = f1[f];
            ow2[f] = bb2[f] + (c0 * x0 + c1 * x1 + c2 * y0 + c3 * y1);
            od2[f] = g0 * (x0 - x1) + g2 * y0 + g3 * y1;
          }
        } else if constexpr (W) {
          const T c0 = T(2) * u3 - T(3) * u2 + T(1), c1 = T(3) * u2 - T(2) * u3;
          const T c2 = h * (u3 - T(2) * u2 + uu), c3 = h * (u3 - u2);
          T *ow1 = w1[q], *ow2 = w2[q];
          const T *bb1 = p.bb1, *bb2 = p.bb2;
#pragma omp simd
          for (int f = 0; f < F; ++f) ow1[f] = bb1[f] + (c0 * a0[f] + c1 * a1[f] + c2 * b0[f] + c3 * b1[f]);
#pragma omp simd
          for (int f = 0; f < F; ++f) ow2[f] = bb2[f] + (c0 * e0[f] + c1 * e1[f] + c2 * f0[f] + c3 * f1[f]);
        } else if constexpr (DERIV) {
          const T g0 = (T(6) * u2 - T(6) * uu) * inv_h, g1 = -g0;
          const T g2 = T(3) * u2 - T(4) * uu + T(1), g3 = T(3) * u2 - T(2) * uu;
          T *od1 = dr1[q], *od2 = dr2[q];
#pragma omp simd
          for (int f = 0; f < F; ++f) od1[f] = g0 * a0[f] + g1 * a1[f] + g2 * b0[f] + g3 * b1[f];
#pragma omp simd
          for (int f = 0; f < F; ++f) od2[f] = g0 * e0[f] + g1 * e1[f] + g2 * f0[f] + g3 * f1[f];
        }
      }
    }
    // Phase 3: panel-packed GEMM over all np pairs
    if constexpr (W) {
      gemm_h_wb_pair<T>(h1, h2, p.wb1, p.wb2, w1, w2, np);
    }
  }
};

template <typename T>
static inline T dot3(const T* a, const T* b, const T* c) {
  T s = 0;
#pragma omp simd reduction(+ : s)
  for (int g = 0; g < G; ++g) s += a[g] * b[g] * c[g];
  return s;
}

template <typename T>
static inline T dot2(const T* a, const T* b) {
  T s = 0;
#pragma omp simd reduction(+ : s)
  for (int g = 0; g < G; ++g) s += a[g] * b[g];
  return s;
}

// The pairs {i, j > i} with ce != 0 of atoms i0 <= i < i1 in batches of P (across atoms: no
// partly filled batch per atom), f(batch) for each (after b.run). The slots an atom alone
// writes (j > i with ce = 0, padding: rev < 0) through zero(slot, rev).
#ifndef LOOKAHEAD
#define LOOKAHEAD 6                        // slots ahead the scattered rows are prefetched
#endif
constexpr int LA = LOOKAHEAD;

// the cache lines of `bytes` from p (a row a few slots ahead: L3/DRAM latency hidden)
static inline void prefetch_span(const void* p, size_t bytes) {
  const char* c = static_cast<const char*>(p);
  for (size_t o = 0; o < bytes; o += cpupin::CACHE_LINE) __builtin_prefetch(c + o);
}

struct NoPre { inline void operator()(size_t, int) const {} };

// Each unordered pair is evaluated once by its lower atom; pids maps slots to pair or halo-row IDs.
template <typename T, bool W, bool DERIV, int BP, typename Zero, typename Body, typename Pre = NoPre>
static inline void each_pair_batch(const Params<T>& p, int i0, int i1, Batch<T, W, DERIV, BP>& b, Zero zero, Body body,
                                   Pre pre = Pre(), const int32_t* pids = nullptr) {
  if (!pids) pids = p.pidx;                       // each pair's pid (the gather path: its index)
  b.np = 0;
  for (int i = i0; i < i1; ++i)
  for (int k = 0; k < p.K; ++k) {
    const size_t a = (size_t)i * p.K + k;
    // the scattered data of the partner's slot LA slots on (pre). Not its rows and the tables'
    // nodes too: with the stealing runs and the streamed Wst those prefetches cost more
    // instructions than they saved (one layer: 1.5k atoms on 1 core ~5% slower, 12k atoms on 32-48
    // cores ~3%)
    if (k + LA < p.K && p.nbr[a + LA] > i && p.rev[a + LA] >= 0) pre(a + LA, p.rev[a + LA]);
    const int r = p.rev[a], j = p.nbr[a];
    if (r < 0) { zero(a, -1); continue; }         // padding (rows are symmetric: no one-sided slot)
    if (j < i) continue;                          // the pair's lower atom j writes this slot
    const T c = p.ce[a];
    if (c == T(0)) { zero(a, r); continue; }
    b.ii[b.np] = i; b.a[b.np] = (int)a; b.b[b.np] = r; b.j[b.np] = j; b.pid[b.np] = pids[a]; b.c[b.np] = c;
    if (++b.np == BP) { b.run(p); body(b); b.np = 0; }
  }
  if (b.np) { b.run(p); body(b); b.np = 0; }
}

constexpr int CH = sched::RUN_CHUNK;       // atoms per chunk of the gather path's passes

struct alignas(cpupin::CACHE_LINE) DequeCursor { std::atomic<uint64_t> ht{0}; };

// Lock-free two-ended work-stealing runs over contiguous atom chunks (Hilbert-ordered for cache
// locality; owner claims from head, thieves steal from tail, same-socket runs first).
struct Runs {
  int nch, R;
  std::vector<DequeCursor> cur;
  std::vector<int> pkgs;                   // each run's socket (pin.h's team_pkgs; empty: one)
  const int* pkg = nullptr;
  void init_cur() {
    for (int u = 0; u < R; ++u) {
      const uint32_t len = (uint32_t)(first(u + 1) - first(u));
      cur[u].ht.store((uint64_t)len, std::memory_order_relaxed);   // head = 0 (hi32), tail = len (lo32)
    }
  }
  Runs(int n, int threads) : nch((n + CH - 1) / CH), R(1), cur(1) {
    R = std::max(1, std::min(threads, nch));
    cur = std::vector<DequeCursor>(R);
    init_cur();
    pkgs = cpupin::team_pkgs(R);
    pkg = pkgs.empty() ? nullptr : pkgs.data();
  }
  // runs of whole units (the halo path's atom ranges): unit c of nunits in run c R / nunits
  struct Units {};
  Runs(Units, int nunits, int threads)
      : nch(nunits), R(std::max(1, std::min(threads, nunits))), cur(R), pkgs(cpupin::team_pkgs(R)),
        pkg(pkgs.empty() ? nullptr : pkgs.data()) { init_cur(); }
  Runs(const Runs&) = delete;
  Runs& operator=(const Runs&) = delete;
  int first(int r) const { return (int)((int64_t)nch * r / R); }
  // Owner takes from head++ (largest ranges first); thieves steal from --tail (smallest tail ranges first)
  template <typename Fn>
  void claim(int t, Fn&& fn) {
    cpupin::steal_order(t, R, pkg, [&](int u) {
      const int lo = first(u), hi = first(u + 1);
      if (lo >= hi) return;
      std::atomic<uint64_t>& a = cur[u].ht;
      const bool own = (u == t);
      for (;;) {
        uint64_t v = a.load(std::memory_order_relaxed);
        uint32_t head = (uint32_t)(v >> 32), tail = (uint32_t)v;
        if (head >= tail) break;
        const uint64_t nv = own ? (((uint64_t)(head + 1) << 32) | tail)
                                : (((uint64_t)head << 32) | (tail - 1));
        if (a.compare_exchange_weak(v, nv, std::memory_order_relaxed, std::memory_order_relaxed)) {
          fn(lo + (int)(own ? head : (tail - 1)));
        }
      }
    });
  }
};

// Non-temporal stores for kept Wst rows (>= 16 MiB, 32-byte aligned) to avoid RFO.
static inline bool stream_ok(const void* w, size_t row_bytes, size_t rows) {
#if defined(ATTN_NT) || defined(ATTN_NT_ARM64)
  return ((uintptr_t)w & 31) == 0 && row_bytes % 32 == 0 && row_bytes * rows >= ((size_t)16 << 20);
#else
  (void)w; (void)row_bytes; (void)rows;
  return false;
#endif
}
template <typename T>
static inline void stream_row(T* dst, const T* src) {      // 2 F values (stream_ok)
#if defined(ATTN_NT)
  float* d = reinterpret_cast<float*>(dst);
  const float* s = reinterpret_cast<const float*>(src);
  for (size_t o = 0; o < sizeof(T) * 2 * F / sizeof(float); o += 8) _mm256_stream_ps(d + o, _mm256_load_ps(s + o));
#elif defined(ATTN_NT_ARM64)
  float* d = reinterpret_cast<float*>(dst);
  const float* s = reinterpret_cast<const float*>(src);
  for (size_t o = 0; o < sizeof(T) * 2 * F / sizeof(float); o += 8) {
    const float32x4_t a = vld1q_f32(s + o), b = vld1q_f32(s + o + 4);
    asm volatile("stnp %q0, %q1, [%2]" :: "w"(a), "w"(b), "r"(d + o) : "memory");
  }
#else
  std::memcpy(dst, src, sizeof(T) * 2 * F);
#endif
}

static inline void stream_fence() {
#if defined(ATTN_NT)
  _mm_sfence();
#elif defined(ATTN_NT_ARM64)
  asm volatile("dmb ishst" ::: "memory");
#endif
}

// Forward attention: KEEP_W=true (gather) streams filters to Wst; KEEP_W=false (hybrid) keeps only S.
template <typename T, bool KEEP_W>
static void forward(const Params<T>& p, T* mx, T* mev, T* Wst, T* S) {
  const YC<T> yk;
  constexpr int S2 = 2 * NH;
  const cpupin::Plan& pins = cpupin::plan(p.threads);
  Runs rp(p.n, p.threads), ra(p.n, p.threads);
  const bool stream = KEEP_W && stream_ok(Wst, sizeof(T) * 2 * F, (size_t)p.n * p.K / 2 + 1);
  cpupin::Barrier bar;
  par::run(p.threads, [&](int t, int nth) {
  cpupin::pin(pins);
#if defined(__ARM_FEATURE_SME2) && defined(SO3LR_SME2_F64)
  constexpr int BPG = sizeof(T) == 4 ? 32 : 16;
#elif defined(__ARM_FEATURE_SME2)
  constexpr int BPG = sizeof(T) == 4 ? 32 : 12;
#else
  constexpr int BPG = sizeof(T) == 4 ? 24 : 12;
#endif
  Batch<T, true, false, BPG> b;
  b.wst = KEEP_W ? Wst : nullptr;
  b.stream = stream;
  rp.claim(t, [&](int ch) {
    auto zero = [&](size_t a, int r) {
      for (int t = 0; t < S2; ++t) S[a * S2 + t] = 0;
      if (r >= 0) for (int t = 0; t < S2; ++t) S[(size_t)r * S2 + t] = 0;
    };
    each_pair_batch(p, ch * CH, std::min(p.n, ch * CH + CH), b, zero, [&](Batch<T, true, false, BPG>& bb) {
      for (int q = 0; q < bb.np; ++q) {
        const size_t fi = (size_t)bb.ii[q] * F;
        const T *q1i = p.q1 + fi, *k1i = p.k1 + fi, *q2i = p.q2 + fi, *k2i = p.k2 + fi;
        const size_t fj = (size_t)bb.j[q] * F;
        const T *q1j = p.q1 + fj, *k1j = p.k1 + fj, *q2j = p.q2 + fj, *k2j = p.k2 + fj;
        T* sa = S + (size_t)bb.a[q] * S2;
        T* sb = S + (size_t)bb.b[q] * S2;
        if constexpr (G % VW<T> == 0) {
          // a head's four dot products in one pass over its features (each w row loaded once),
          // in lanes, their four reductions together (sum4)
          const T *w1 = bb.w1[q], *w2 = bb.w2[q];
          for (int h = 0; h < NH; ++h) {
            V<T> a1{}, a2{}, b1{}, b2{};
            for (int g = 0; g < G; g += VW<T>) {
              const int f = h * G + g;
              const V<T> x1 = vload(w1 + f), x2 = vload(w2 + f);
              a1 += vload(q1i + f) * x1 * vload(k1j + f);
              a2 += vload(q2i + f) * x2 * vload(k2j + f);
              b1 += vload(q1j + f) * x1 * vload(k1i + f);
              b2 += vload(q2j + f) * x2 * vload(k2i + f);
            }
            T r[4];
            sum4<T>(a1, a2, b1, b2, r);
            sa[h] = r[0]; sa[NH + h] = r[1]; sb[h] = r[2]; sb[NH + h] = r[3];
          }
        } else {
          for (int h = 0; h < NH; ++h) {
            const int o = h * G;
            sa[h] = dot3(q1i + o, bb.w1[q] + o, k1j + o);
            sa[NH + h] = dot3(q2i + o, bb.w2[q] + o, k2j + o);
            sb[h] = dot3(q1j + o, bb.w1[q] + o, k1i + o);
            sb[NH + h] = dot3(q2j + o, bb.w2[q] + o, k2i + o);
          }
        }
        if (bb.stream) stream_row(Wst + (size_t)bb.pid[q] * 2 * F, bb.loc[q]);
      }
    }, [&](size_t, int r) {
      __builtin_prefetch(S + (size_t)r * S2, 1);
    }, KEEP_W ? p.pidx : p.rev);
    if (b.stream) stream_fence();         // the streamed filters visible before the backward
  });
  bar.wait(nth);
  ra.claim(t, [&](int ch) {
    constexpr int KB = 64;
    for (int i = ch * CH; i < std::min(p.n, ch * CH + CH); ++i) {
      alignas(64) T ax[F], aev[M], ux[KB], uy[KB], uz[KB], w2[NH][KB], Yc[NY][KB];
      cpupin::prefetchw_span(mx + (size_t)i * F, sizeof(T) * F);     // the outputs' lines (pin.h)
      cpupin::prefetchw_span(mev + (size_t)i * M, sizeof(T) * M);
      for (int f = 0; f < F; ++f) ax[f] = 0;
      for (int m = 0; m < M; ++m) aev[m] = 0;
      int nb = 0;
      auto flush = [&]() {
        ylm_s_batch<T, KB>(yk, ux, uy, uz, Yc, nb);
        for (int m = 0; m < M; ++m) {
          const T* w = w2[p.md[m]];
          const T* Yr = Yc[p.yc[m]];
          T acc = 0;
#pragma omp simd reduction(+ : acc)
          for (int tt = 0; tt < nb; ++tt) acc += w[tt] * Yr[tt];
          aev[m] += acc;
        }
        nb = 0;
      };
      for (int k = 0; k < p.K; ++k) {
        const size_t a = (size_t)i * p.K + k;
        if (k + LA < p.K) prefetch_span(p.v1 + (size_t)p.nbr[a + LA] * F, sizeof(T) * F);
        const T c = p.ce[a];
        if (c == T(0) || p.rev[a] < 0) continue;
        const T* s = S + a * S2;
        const T* v1j = p.v1 + (size_t)p.nbr[a] * F;
        for (int h = 0; h < NH; ++h) {
          const T A = c * s[h];
#pragma omp simd
          for (int g = 0; g < G; ++g) ax[h * G + g] += A * v1j[h * G + g];
        }
        const T* uv = p.u + 3 * a;
        ux[nb] = uv[0]; uy[nb] = uv[1]; uz[nb] = uv[2];
        for (int e = 0; e < NH; ++e) w2[e][nb] = c * s[NH + e];
        if (++nb == KB) flush();
      }
      if (nb) flush();
      std::memcpy(mx + (size_t)i * F, ax, sizeof(T) * F);
      std::memcpy(mev + (size_t)i * M, aev, sizeof(T) * M);
    }
  });
  });
}

// Shared Pass B1 atom body (gather & hybrid): score/ce/u/v1 cotangents from forward scores S.
template <typename T>
static inline void bwd_b1_atom(const Params<T>& p, const YC<T>& yk, const T* S, const T* gmx, const T* gmev,
                               int i, T* GA, T* gce, T* grt, T* gu, T* gv1) {
  constexpr int S2 = 2 * NH, KB = 64;
  alignas(64) T av1[F];
  {
    const size_t a0 = (size_t)i * p.K;
    cpupin::prefetchw_span(gv1 + (size_t)i * F, sizeof(T) * F);
    cpupin::prefetchw_span(GA + a0 * S2, sizeof(T) * p.K * S2);
    cpupin::prefetchw_span(gce + a0, sizeof(T) * p.K);
    cpupin::prefetchw_span(grt + a0, sizeof(T) * p.K);
    cpupin::prefetchw_span(gu + 3 * a0, sizeof(T) * 3 * p.K);
  }
  alignas(64) T ux[KB], uy[KB], uz[KB], cc[KB], s2[NH][KB], ga2[NH][KB], Yc[NY][KB], gYc[NY][KB], gx[KB], gy[KB], gz[KB];
  int slot[KB];
  for (int f = 0; f < F; ++f) av1[f] = 0;
  const size_t fi = (size_t)i * F;
  const T *gXi = gmx + fi, *gEi = gmev + (size_t)i * M;
  int nb = 0;
  auto flush = [&]() {
    ylm_s_batch<T, KB>(yk, ux, uy, uz, Yc, nb);
    for (int e = 0; e < NH; ++e)
      for (int tt = 0; tt < nb; ++tt) ga2[e][tt] = 0;
    for (int y = 0; y < NY; ++y)
      for (int tt = 0; tt < nb; ++tt) gYc[y][tt] = 0;
    for (int m = 0; m < M; ++m) {
      const int e = p.md[m], yc = p.yc[m];
      const T g = gEi[m];
#pragma omp simd
      for (int tt = 0; tt < nb; ++tt) {
        ga2[e][tt] += g * Yc[yc][tt];
        gYc[yc][tt] += cc[tt] * s2[e][tt] * g;
      }
    }
    ylm_vjp_s_batch<T, KB>(yk, ux, uy, uz, gYc, gx, gy, gz, nb);
    for (int tt = 0; tt < nb; ++tt) {
      const size_t a = (size_t)slot[tt];
      T* ga = GA + a * S2;
      const T* s = S + a * S2;
      T gcs = 0;
      for (int h = 0; h < NH; ++h) {
        ga[NH + h] = ga2[h][tt];
        gcs += ga[h] * s[h] + ga2[h][tt] * s[NH + h];
      }
      gce[a] = gcs;
      gu[3 * a] = gx[tt]; gu[3 * a + 1] = gy[tt]; gu[3 * a + 2] = gz[tt];
    }
    nb = 0;
  };
  for (int k = 0; k < p.K; ++k) {
    const size_t a = (size_t)i * p.K + k;
    if (k + LA < p.K) {
      const size_t fl = (size_t)p.nbr[a + LA] * F;
      prefetch_span(p.v1 + fl, sizeof(T) * F);
      prefetch_span(gmx + fl, sizeof(T) * F);
      if (p.rev[a + LA] >= 0) prefetch_span(S + (size_t)p.rev[a + LA] * S2, sizeof(T) * S2);
    }
    const T c = p.ce[a];
    const int r = p.rev[a];
    T* ga = GA + a * S2;
    if (c == T(0) || r < 0) {
      for (int tt = 0; tt < S2; ++tt) ga[tt] = 0;
      gce[a] = 0; grt[a] = 0; gu[3 * a] = gu[3 * a + 1] = gu[3 * a + 2] = 0;
      continue;
    }
    const size_t fj = (size_t)p.nbr[a] * F;
    const T *v1j = p.v1 + fj, *gXj = gmx + fj;
    const T* sr = S + (size_t)r * S2;
    const T cr = p.ce[r];
    if constexpr (G % VW<T> == 0 && NH % 4 == 0) {
      for (int h = 0; h < NH; h += 4) {
        V<T> d[4] = {};
        for (int e = 0; e < 4; ++e)
          for (int g = 0; g < G; g += VW<T>) {
            const int f = (h + e) * G + g;
            d[e] += vload(gXi + f) * vload(v1j + f);
          }
        sum4<T>(d[0], d[1], d[2], d[3], ga + h);
      }
    } else {
      for (int h = 0; h < NH; ++h) ga[h] = dot2(gXi + h * G, v1j + h * G);
    }
    for (int h = 0; h < NH; ++h) {
      const int o = h * G;
      const T A = cr * sr[h];
#pragma omp simd
      for (int g = 0; g < G; ++g) av1[o + g] += A * gXj[o + g];
    }
    const T* uv = p.u + 3 * a;
    const T* s = S + a * S2;
    slot[nb] = (int)a; ux[nb] = uv[0]; uy[nb] = uv[1]; uz[nb] = uv[2]; cc[nb] = c;
    for (int e = 0; e < NH; ++e) s2[e][nb] = s[NH + e];
    if (++nb == KB) flush();
  }
  if (nb) flush();
  std::memcpy(gv1 + fi, av1, sizeof(T) * F);
}

// Shared SiLU backward + per-degree gcin reduction (gather B2 & backward_hybrid).
template <typename T>
static inline __attribute__((always_inline)) void silu_gcin(const Params<T>& p, const T* pre1, const T* pre2,
                                                            const T* sg1, const T* sg2, T* gh1, T* gh2, T* gcin) {
  if constexpr (SH % VW<T> == 0) {
    constexpr int NV = SH / VW<T>;
#if defined(__ARM_NEON)
    if constexpr (NV > 4 && NH % 4 == 0) {
      for (int k = 0; k < NV; ++k) {
        const int sc = k * VW<T>;
        const V<T> sa = vload(sg1 + sc), sb = vload(sg2 + sc);
        vstore(gh1 + sc, vload(gh1 + sc) * (sa * (T(1) + vload(pre1 + sc) * (T(1) - sa))));
        vstore(gh2 + sc, vload(gh2 + sc) * (sb * (T(1) + vload(pre2 + sc) * (T(1) - sb))));
      }
      for (int e = 0; e < NH; e += 4) {
        V<T> x0{}, x1{}, x2{}, x3{};
        for (int k = 0; k < NV; ++k) {
          const int sc = k * VW<T>;
          const V<T> a = vload(gh1 + sc), b = vload(gh2 + sc);
          x0 += a * vload(p.wa1 + (e + 0) * SH + sc) + b * vload(p.wa2 + (e + 0) * SH + sc);
          x1 += a * vload(p.wa1 + (e + 1) * SH + sc) + b * vload(p.wa2 + (e + 1) * SH + sc);
          x2 += a * vload(p.wa1 + (e + 2) * SH + sc) + b * vload(p.wa2 + (e + 2) * SH + sc);
          x3 += a * vload(p.wa1 + (e + 3) * SH + sc) + b * vload(p.wa2 + (e + 3) * SH + sc);
        }
        T r[4];
        sum4<T>(x0, x1, x2, x3, r);
        for (int q = 0; q < 4; ++q) gcin[e + q] = T(2) * r[q] * p.cdeg[e + q];
      }
      return;
    }
#endif
    V<T> g1[NV], g2[NV];
    for (int k = 0; k < NV; ++k) {
      const int sc = k * VW<T>;
      const V<T> sa = vload(sg1 + sc), sb = vload(sg2 + sc);
      g1[k] = vload(gh1 + sc) * (sa * (T(1) + vload(pre1 + sc) * (T(1) - sa)));
      g2[k] = vload(gh2 + sc) * (sb * (T(1) + vload(pre2 + sc) * (T(1) - sb)));
    }
    for (int e = 0; e < NH; ++e) {
      V<T> x{};
      for (int k = 0; k < NV; ++k)
        x += g1[k] * vload(p.wa1 + e * SH + k * VW<T>) + g2[k] * vload(p.wa2 + e * SH + k * VW<T>);
      gcin[e] = T(2) * hsum<T>(x) * p.cdeg[e];
    }
  } else {
#pragma omp simd
    for (int sc = 0; sc < SH; ++sc) {
      const T sa = sg1[sc], sb = sg2[sc];
      gh1[sc] *= sa * (T(1) + pre1[sc] * (T(1) - sa));
      gh2[sc] *= sb * (T(1) + pre2[sc] * (T(1) - sb));
    }
    for (int e = 0; e < NH; ++e) {
      T x = 0;
      for (int sc = 0; sc < SH; ++sc) x += gh1[sc] * p.wa1[e * SH + sc] + gh2[sc] * p.wa2[e * SH + sc];
      gcin[e] = T(2) * x * p.cdeg[e];
    }
  }
}

// Gather backward (reads kept Wst from forward<T, true>): B1 per atom -> B2 per pair -> B3 per atom.
template <typename T>
static void backward_gather(const Params<T>& p, const T* Wst, const T* S, const T* gmx, const T* gmev,
                            T* gce, T* grt, T* gu, T* gq1, T* gk1, T* gv1, T* gq2, T* gk2, T* gev,
                            T* GA, T* Gp) {
  const YC<T> yk;
  constexpr int S2 = 2 * NH;
#if defined(__ARM_FEATURE_SME2) && defined(SO3LR_SME2_F64)
  constexpr int BPG = sizeof(T) == 4 ? 32 : 16;
#elif defined(__ARM_FEATURE_SME2)
  constexpr int BPG = sizeof(T) == 4 ? 32 : 12;
#else
  constexpr int BPG = sizeof(T) == 4 ? 24 : 12;
#endif
  const cpupin::Plan& pins = cpupin::plan(p.threads);
  Runs r1(p.n, p.threads), r2(p.n, p.threads), r3(p.n, p.threads);
  cpupin::Barrier bar;
  par::run(p.threads, [&](int tid, int nth) {
    cpupin::pin(pins);
    r1.claim(tid, [&](int ch) {
      for (int i = ch * CH; i < std::min(p.n, ch * CH + CH); ++i)
        bwd_b1_atom(p, yk, S, gmx, gmev, i, GA, gce, grt, gu, gv1);
    });
    bar.wait(nth);
    {
      using B2Batch = Batch<T, false, true, BPG>;
      B2Batch b;
      alignas(64) T gt1[BPG][F], gt2[BPG][F], gh1[BPG][SH], gh2[BPG][SH];
      r2.claim(tid, [&](int ch) {
        auto zero = [&](size_t a, int r) {
          if (r >= 0) {
            grt[a] = 0; grt[r] = 0;
            T* gp = Gp + (size_t)p.pidx[a] * NH;
            for (int e = 0; e < NH; ++e) gp[e] = 0;
          }
        };
        each_pair_batch(p, ch * CH, std::min(p.n, ch * CH + CH), b, zero, [&](B2Batch& bb) {
          for (int q = 0; q < bb.np; ++q) {
            const size_t fi = (size_t)bb.ii[q] * F, fj = (size_t)bb.j[q] * F;
            const T *q1i = p.q1 + fi, *k1i = p.k1 + fi, *q2i = p.q2 + fi, *k2i = p.k2 + fi;
            const T *q1j = p.q1 + fj, *k1j = p.k1 + fj, *q2j = p.q2 + fj, *k2j = p.k2 + fj;
            const T *ga = GA + (size_t)bb.a[q] * S2, *gb = GA + (size_t)bb.b[q] * S2;
            const T c = bb.c[q], cb = p.ce[bb.b[q]];
            T ra = 0, rb = 0;
            if constexpr (G % VW<T> == 0) {
              V<T> va1{}, va2{}, vb1{}, vb2{};
              for (int h = 0; h < NH; ++h) {
                const V<T> x1 = vsplat(c * ga[h]), x2 = vsplat(c * ga[NH + h]);
                const V<T> y1 = vsplat(cb * gb[h]), y2 = vsplat(cb * gb[NH + h]);
                for (int g = 0; g < G; g += VW<T>) {
                  const int f = h * G + g;
                  const V<T> o1 = x1 * vload(q1i + f) * vload(k1j + f), o2 = x2 * vload(q2i + f) * vload(k2j + f);
                  const V<T> p1 = y1 * vload(q1j + f) * vload(k1i + f), p2 = y2 * vload(q2j + f) * vload(k2i + f);
                  vstore(gt1[q] + f, o1 + p1);
                  vstore(gt2[q] + f, o2 + p2);
                  const V<T> d1 = vload(bb.dr1[q] + f), d2 = vload(bb.dr2[q] + f);
                  va1 += o1 * d1; va2 += o2 * d2;
                  vb1 += p1 * d1; vb2 += p2 * d2;
                }
              }
              T r[4];
              sum4<T>(va1, va2, vb1, vb2, r);
              ra = r[0] + r[1]; rb = r[2] + r[3];
            } else {
              for (int h = 0; h < NH; ++h) {
                const int o = h * G;
                const T x1 = c * ga[h], x2 = c * ga[NH + h], y1 = cb * gb[h], y2 = cb * gb[NH + h];
                T sa = 0, sb = 0;
#pragma omp simd reduction(+ : sa, sb)
                for (int g = 0; g < G; ++g) {
                  const int f = o + g;
                  const T o1 = x1 * q1i[f] * k1j[f], o2 = x2 * q2i[f] * k2j[f];
                  const T p1 = y1 * q1j[f] * k1i[f], p2 = y2 * q2j[f] * k2i[f];
                  gt1[q][f] = o1 + p1; gt2[q][f] = o2 + p2;
                  sa += o1 * bb.dr1[q][f] + o2 * bb.dr2[q][f];
                  sb += p1 * bb.dr1[q][f] + p2 * bb.dr2[q][f];
                }
                ra += sa; rb += sb;
              }
            }
            grt[bb.a[q]] = ra;
            grt[bb.b[q]] = rb;
          }
          gemm_gt_wbt_pair<T>(gt1, gt2, p.wbt1, p.wbt2, gh1, gh2, bb.np);
          for (int q = 0; q < bb.np; ++q)
            silu_gcin(p, bb.pre1[q], bb.pre2[q], bb.sg1[q], bb.sg2[q], gh1[q], gh2[q], Gp + (size_t)bb.pid[q] * NH);
        }, [&](size_t, int r) {
          __builtin_prefetch(GA + (size_t)r * S2);
          __builtin_prefetch(grt + r, 1);
          __builtin_prefetch(p.ce + r);
        });
      });
    }
    bar.wait(nth);
    r3.claim(tid, [&](int ch) {
      for (int i = ch * CH; i < std::min(p.n, ch * CH + CH); ++i) {
        alignas(64) T aq1[F], ak1[F], aq2[F], ak2[F], aev[M];
        const size_t fo = (size_t)i * F;
        cpupin::prefetchw_span(gq1 + fo, sizeof(T) * F); cpupin::prefetchw_span(gk1 + fo, sizeof(T) * F);
        cpupin::prefetchw_span(gq2 + fo, sizeof(T) * F); cpupin::prefetchw_span(gk2 + fo, sizeof(T) * F);
        cpupin::prefetchw_span(gev + (size_t)i * M, sizeof(T) * M);
        for (int f = 0; f < F; ++f) aq1[f] = ak1[f] = aq2[f] = ak2[f] = 0;
        for (int m = 0; m < M; ++m) aev[m] = 0;
        const T* evi = p.ev + (size_t)i * M;
#if defined(__ARM_NEON)
        if constexpr (G % VW<T> == 0) {
          constexpr int KB3 = (F <= 128) ? 8 : 4;
          const T *w1b[KB3], *w2b[KB3], *q1b[KB3], *k1b[KB3], *q2b[KB3], *k2b[KB3];
          T x1b[KB3][NH], x2b[KB3][NH], y1b[KB3][NH], y2b[KB3][NH];
          int nb3 = 0;
          auto flush_b3 = [&]() {
            for (int h = 0; h < NH; ++h) {
              const int o = h * G;
              for (int g = 0; g < G; g += VW<T>) {
                const int f = o + g;
                V<T> sq1 = vload(aq1 + f), sq2 = vload(aq2 + f), sk1 = vload(ak1 + f), sk2 = vload(ak2 + f);
                for (int u = 0; u < nb3; ++u) {
                  const V<T> w1v = vload(w1b[u] + f), w2v = vload(w2b[u] + f);
                  sq1 += vsplat(x1b[u][h]) * w1v * vload(k1b[u] + f);
                  sq2 += vsplat(x2b[u][h]) * w2v * vload(k2b[u] + f);
                  sk1 += vsplat(y1b[u][h]) * vload(q1b[u] + f) * w1v;
                  sk2 += vsplat(y2b[u][h]) * vload(q2b[u] + f) * w2v;
                }
                vstore(aq1 + f, sq1); vstore(aq2 + f, sq2); vstore(ak1 + f, sk1); vstore(ak2 + f, sk2);
              }
            }
            nb3 = 0;
          };
          for (int k = 0; k < p.K; ++k) {
            const size_t a = (size_t)i * p.K + k;
            if (k + LA < p.K && p.rev[a + LA] >= 0) {
              const size_t fl = (size_t)p.nbr[a + LA] * F;
              prefetch_span(p.q1 + fl, sizeof(T) * F); prefetch_span(p.k1 + fl, sizeof(T) * F);
              prefetch_span(p.q2 + fl, sizeof(T) * F); prefetch_span(p.k2 + fl, sizeof(T) * F);
              prefetch_span(GA + (size_t)p.rev[a + LA] * S2, sizeof(T) * S2);
              prefetch_span(Wst + (size_t)p.pidx[a + LA] * 2 * F, sizeof(T) * 2 * F);
            }
            const T c = p.ce[a];
            const int r = p.rev[a];
            if (c == T(0) || r < 0) continue;
            const int j = p.nbr[a], pid = p.pidx[a];
            const size_t fj = (size_t)j * F;
            const T *ga = GA + a * S2, *gr = GA + (size_t)r * S2;
            const T cr = p.ce[r];
            w1b[nb3] = Wst + (size_t)pid * 2 * F; w2b[nb3] = w1b[nb3] + F;
            q1b[nb3] = p.q1 + fj; k1b[nb3] = p.k1 + fj; q2b[nb3] = p.q2 + fj; k2b[nb3] = p.k2 + fj;
            for (int h = 0; h < NH; ++h) {
              x1b[nb3][h] = c * ga[h]; x2b[nb3][h] = c * ga[NH + h];
              y1b[nb3][h] = cr * gr[h]; y2b[nb3][h] = cr * gr[NH + h];
            }
            const T* gp = Gp + (size_t)pid * NH;
            const T* evj = p.ev + (size_t)j * M;
            if constexpr (std::is_same<T, float>::value && M % 4 == 0) {
              alignas(16) float gm[M];
              if (p.mrun) {
                for (int e = 0; e < NH; ++e)
                  for (int m = p.moff[e]; m < p.moff[e + 1]; ++m) gm[m] = gp[e];
              } else {
                for (int m = 0; m < M; ++m) gm[m] = gp[p.md[m]];
              }
              for (int m = 0; m < M; m += 4)
                vst1q_f32(aev + m, vfmaq_f32(vld1q_f32(aev + m), vld1q_f32(gm + m),
                                             vsubq_f32(vld1q_f32(evi + m), vld1q_f32(evj + m))));
            } else if (p.mrun) {
              for (int e = 0; e < NH; ++e) {
                const T g = gp[e];
                for (int m = p.moff[e]; m < p.moff[e + 1]; ++m) aev[m] += g * (evi[m] - evj[m]);
              }
            } else {
              for (int m = 0; m < M; ++m) aev[m] += gp[p.md[m]] * (evi[m] - evj[m]);
            }
            if (++nb3 == KB3) flush_b3();
          }
          if (nb3) flush_b3();
        } else
#endif
        for (int k = 0; k < p.K; ++k) {
          const size_t a = (size_t)i * p.K + k;
          if (k + LA < p.K && p.rev[a + LA] >= 0) {
            const size_t fl = (size_t)p.nbr[a + LA] * F;
            prefetch_span(p.q1 + fl, sizeof(T) * F); prefetch_span(p.k1 + fl, sizeof(T) * F);
            prefetch_span(p.q2 + fl, sizeof(T) * F); prefetch_span(p.k2 + fl, sizeof(T) * F);
            prefetch_span(GA + (size_t)p.rev[a + LA] * S2, sizeof(T) * S2);
            prefetch_span(Wst + (size_t)p.pidx[a + LA] * 2 * F, sizeof(T) * 2 * F);
          }
          const T c = p.ce[a];
          const int r = p.rev[a];
          if (c == T(0) || r < 0) continue;
          const int j = p.nbr[a], pid = p.pidx[a];
          const size_t fj = (size_t)j * F;
          const T *q1j = p.q1 + fj, *k1j = p.k1 + fj, *q2j = p.q2 + fj, *k2j = p.k2 + fj;
          const T *ga = GA + a * S2, *gr = GA + (size_t)r * S2;
          const T cr = p.ce[r];
          const T *w1 = Wst + (size_t)pid * 2 * F, *w2 = w1 + F;
          for (int h = 0; h < NH; ++h) {
            const int o = h * G;
            const T x1 = c * ga[h], x2 = c * ga[NH + h], y1 = cr * gr[h], y2 = cr * gr[NH + h];
#pragma omp simd
            for (int g = 0; g < G; ++g) {
              const int f = o + g;
              aq1[f] += x1 * w1[f] * k1j[f];
              aq2[f] += x2 * w2[f] * k2j[f];
              ak1[f] += y1 * q1j[f] * w1[f];
              ak2[f] += y2 * q2j[f] * w2[f];
            }
          }
          const T* gp = Gp + (size_t)pid * NH;
          const T* evj = p.ev + (size_t)j * M;
          if (p.mrun) {
            for (int e = 0; e < NH; ++e) {
              const T g = gp[e];
              for (int m = p.moff[e]; m < p.moff[e + 1]; ++m) aev[m] += g * (evi[m] - evj[m]);
            }
          } else {
            for (int m = 0; m < M; ++m) aev[m] += gp[p.md[m]] * (evi[m] - evj[m]);
          }
        }
        std::memcpy(gq1 + fo, aq1, sizeof(T) * F); std::memcpy(gk1 + fo, ak1, sizeof(T) * F);
        std::memcpy(gq2 + fo, aq2, sizeof(T) * F); std::memcpy(gk2 + fo, ak2, sizeof(T) * F);
        std::memcpy(gev + (size_t)i * M, aev, sizeof(T) * M);
      }
    });
  });
}

template <typename T>
static inline void ev_back(const Params<T>& p, const T* g, const T* diff, T* ei, T* ej) {
#ifdef ATTN_PERM
  if constexpr (std::is_same<T, float>::value && M % 8 == 0 && NH <= 8) {
    const __m256 g8 = load_g(g);
    for (int m = 0; m < M; m += 8) {
      const __m256 v = _mm256_mul_ps(perm_g(g8, p.md + m), _mm256_loadu_ps(diff + m));
      _mm256_storeu_ps(ei + m, _mm256_sub_ps(_mm256_loadu_ps(ei + m), v));
      _mm256_storeu_ps(ej + m, _mm256_add_ps(_mm256_loadu_ps(ej + m), v));
    }
    return;
  }
#elif defined(__ARM_NEON)
  if constexpr (std::is_same<T, float>::value) {
    if (p.mrun) {
      for (int e = 0; e < NH; ++e) {
        const float32x4_t gv = vdupq_n_f32(g[e]);
        int m = p.moff[e], m1 = p.moff[e + 1];
        for (; m + 4 <= m1; m += 4) {
          const float32x4_t v = vmulq_f32(gv, vld1q_f32(diff + m));
          vst1q_f32(ei + m, vsubq_f32(vld1q_f32(ei + m), v));
          vst1q_f32(ej + m, vaddq_f32(vld1q_f32(ej + m), v));
        }
        for (; m < m1; ++m) { const float v = g[e] * diff[m]; ei[m] -= v; ej[m] += v; }
      }
      return;
    }
  }
#endif
  for (int m = 0; m < M; ++m) {
    const T v = g[p.md[m]] * diff[m];
    ei[m] -= v;
    ej[m] += v;
  }
}

// Pooled mmap buffers for hybrid backward halo rows (grown on demand, kept across calls).
struct HaloPool {
  std::mutex mu;
  std::vector<std::pair<void*, size_t>> spare;
  void* take(size_t bytes, size_t& got) {
    std::lock_guard<std::mutex> lock(mu);
    size_t best = spare.size();
    for (size_t k = 0; k < spare.size(); ++k)
      if (spare[k].second >= bytes && (best == spare.size() || spare[k].second < spare[best].second)) best = k;
    if (best < spare.size()) {
      void* p = spare[best].first;
      got = spare[best].second;
      spare.erase(spare.begin() + (std::ptrdiff_t)best);
      return p;
    }
    for (auto& b : spare) munmap(b.first, b.second);    // all too small: the system grew
    spare.clear();
    got = std::max<size_t>(bytes + bytes / 4, (size_t)1 << 21);
    void* p = mmap(nullptr, got, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) { got = 0; return nullptr; }
    return p;
  }
  void give(void* p, size_t bytes) {
    std::lock_guard<std::mutex> lock(mu);
    spare.emplace_back(p, bytes);
  }
};
static HaloPool& halo_pool() { static HaloPool* pool = new HaloPool; return *pool; }

template <typename T>
struct HaloBuf {
  T* p = nullptr;
  size_t got = 0;
  explicit HaloBuf(size_t count) {
    if (count) p = static_cast<T*>(halo_pool().take(count * sizeof(T), got));
  }
  ~HaloBuf() { if (p) halo_pool().give(p, got); }
  bool ok(size_t count) const { return count == 0 || p != nullptr; }
};

struct HSched {
  int T = 1, H = 0, R = 1;                 // ranges, halo rows, ranges per thread's run
  const int32_t *hoff = nullptr, *inoff = nullptr, *rlo = nullptr, *hdest = nullptr, *inrow = nullptr, *inatom = nullptr;
  int lo(int r) const { return rlo[r]; }
};

static bool read_hsched(const int32_t* s, int64_t len, int n, int K, HSched& h) {
  if (len != sched::size(n, K) || s[0] != sched::MAGIC2) return false;
  h.T = s[1]; h.H = s[2]; h.R = s[5];
  if (h.T < 1 || h.T > sched::TMAX || h.T > std::max(n, 1) || h.H < 0 || (int64_t)h.H > (int64_t)n * K / 2 + 1 ||
      h.R < 1 || h.T % h.R != 0)
    return false;
  h.hoff = s + sched::hoff_at(); h.inoff = s + sched::inoff_at(); h.rlo = s + sched::rlo_at();
  h.hdest = s + sched::hdest_at(); h.inrow = s + sched::inrow_at(n, K); h.inatom = s + sched::inatom_at(n, K);
  return h.hoff[0] == 0 && h.hoff[h.T] == h.H && h.inoff[0] == 0 && h.inoff[h.T] == h.H && h.rlo[0] == 0 &&
         h.rlo[h.T] == n;
}

// Width of one hybrid backward halo row: gq1, gk1, gq2, gk2 (4*F) + gev (M).
constexpr int WB2 = 4 * F + M;

template <typename T>
static inline __attribute__((always_inline)) void b2_channel(const T* qi, const T* ki, const T* qj, const T* kj,
                                                             const T* w, const T* dr, const T* ga, const T* gb,
                                                             T ca, T cb, T* gt, T* iq, T* ik, T* bq, T* bk,
                                                             V<T>& va, V<T>& vb) {
  for (int hh = 0; hh < NH; ++hh) {
    const V<T> X = vsplat(ca * ga[hh]), Y = vsplat(cb * gb[hh]);
    for (int g = 0; g < G; g += VW<T>) {
      const int f = hh * G + g;
      const V<T> qa = vload(qi + f), kb = vload(kj + f), qb = vload(qj + f), ka = vload(ki + f);
      const V<T> u = vload(w + f), e = vload(dr + f);
      const V<T> o = X * qa * kb, pp = Y * qb * ka;
      vstore(gt + f, o + pp);
      va += o * e; vb += pp * e;
      const V<T> xu = X * u, yu = Y * u;
      vstore(iq + f, vload(iq + f) + xu * kb);
      vstore(ik + f, vload(ik + f) + yu * qb);
      vstore(bq + f, vload(bq + f) + yu * ka);
      vstore(bk + f, vload(bk + f) + xu * qa);
    }
  }
}

template <typename T>
static bool backward_hybrid(const Params<T>& p, const HSched& h, const T* S, const T* gmx, const T* gmev,
                            T* gce, T* grt, T* gu, T* gq1, T* gk1, T* gv1, T* gq2, T* gk2, T* gev, T* GA) {
  const YC<T> yk;
  constexpr int S2 = 2 * NH;
#if defined(__ARM_FEATURE_SME2) && defined(SO3LR_SME2_F64)
  constexpr int BPH = sizeof(T) == 4 ? 32 : 16;
#elif defined(__ARM_FEATURE_SME2)
  constexpr int BPH = sizeof(T) == 4 ? 32 : 12;
#else
  constexpr int BPH = sizeof(T) == 4 ? 24 : 12;
#endif
  HaloBuf<T> hb((size_t)h.H * WB2);
  if (!hb.ok((size_t)h.H * WB2)) return false;
  T* halo = hb.p;
  const int nthr = std::max(1, std::min(p.threads, h.T / h.R));
  const cpupin::Plan& pins = cpupin::plan(nthr);
  Runs r1(p.n, nthr);
  Runs rr(Runs::Units(), h.T, h.T / h.R), rs(Runs::Units(), h.T, h.T / h.R);
  cpupin::Barrier bar;
  par::run(nthr, [&](int t, int nth) {
    cpupin::pin(pins);
    r1.claim(t, [&](int ch) {
      for (int i = ch * CH; i < std::min(p.n, ch * CH + CH); ++i)
        bwd_b1_atom(p, yk, S, gmx, gmev, i, GA, gce, grt, gu, gv1);
    });
    bar.wait(nth);
    Batch<T, true, true, BPH> b;
    alignas(64) T gt1[BPH][F], gt2[BPH][F], gh1[BPH][SH], gh2[BPH][SH];
    alignas(64) T iq1[F], ik1[F], iq2[F], ik2[F];
    rr.claim(t, [&](int r) {
      const int i0 = h.lo(r), i1 = h.lo(r + 1);
      for (T* o : {gq1, gk1, gq2, gk2}) std::memset(o + (size_t)i0 * F, 0, sizeof(T) * F * (i1 - i0));
      std::memset(gev + (size_t)i0 * M, 0, sizeof(T) * M * (i1 - i0));
      T* hbase = halo + (size_t)h.hoff[r] * WB2;
      std::memset(hbase, 0, sizeof(T) * WB2 * (h.hoff[r + 1] - h.hoff[r]));
      int cur_i = -1;
      auto flush_i = [&]() {
        if (cur_i < 0) return;
        const size_t fi = (size_t)cur_i * F;
        T *o1 = gq1 + fi, *o2 = gk1 + fi, *o3 = gq2 + fi, *o4 = gk2 + fi;
        if constexpr (F % VW<T> == 0) {
          for (int f = 0; f < F; f += VW<T>) {
            vstore(o1 + f, vload(o1 + f) + vload(iq1 + f));
            vstore(o2 + f, vload(o2 + f) + vload(ik1 + f));
            vstore(o3 + f, vload(o3 + f) + vload(iq2 + f));
            vstore(o4 + f, vload(o4 + f) + vload(ik2 + f));
          }
        } else {
          for (int f = 0; f < F; ++f) { o1[f] += iq1[f]; o2[f] += ik1[f]; o3[f] += iq2[f]; o4[f] += ik2[f]; }
        }
        cur_i = -1;
      };
      auto zero = [&](size_t a, int rev) {
        if (rev >= 0) { grt[a] = 0; grt[rev] = 0; }
      };
      auto body = [&](Batch<T, true, true, BPH>& bb) {
        T* jev[BPH];
        for (int q = 0; q < bb.np; ++q) {
          const int i = bb.ii[q], j = bb.j[q], a = bb.a[q], rev = bb.b[q];
          if (i != cur_i) {
            flush_i();
            cur_i = i;
            std::memset(iq1, 0, sizeof(T) * F); std::memset(ik1, 0, sizeof(T) * F);
            std::memset(iq2, 0, sizeof(T) * F); std::memset(ik2, 0, sizeof(T) * F);
          }
          if (q + 1 < bb.np) {
            const size_t fn = (size_t)bb.j[q + 1] * F;
            prefetch_span(p.q1 + fn, sizeof(T) * F); prefetch_span(p.k1 + fn, sizeof(T) * F);
            prefetch_span(p.q2 + fn, sizeof(T) * F); prefetch_span(p.k2 + fn, sizeof(T) * F);
            if (bb.pid[q + 1] >= 0) {
              cpupin::prefetchw_span(hbase + (size_t)bb.pid[q + 1] * WB2, sizeof(T) * 4 * F);
            } else {
              cpupin::prefetchw_span(gq1 + fn, sizeof(T) * F); cpupin::prefetchw_span(gk1 + fn, sizeof(T) * F);
              cpupin::prefetchw_span(gq2 + fn, sizeof(T) * F); cpupin::prefetchw_span(gk2 + fn, sizeof(T) * F);
            }
          }
          const size_t fi = (size_t)i * F, fj = (size_t)j * F;
          const T *ga = GA + (size_t)a * S2, *gb = GA + (size_t)rev * S2;
          const T ca = bb.c[q], cb = p.ce[rev];
          T *bq1, *bk1, *bq2, *bk2;
          if (bb.pid[q] >= 0) {
            T* hr = hbase + (size_t)bb.pid[q] * WB2;
            bq1 = hr; bk1 = hr + F; bq2 = hr + 2 * F; bk2 = hr + 3 * F; jev[q] = hr + 4 * F;
          } else {
            bq1 = gq1 + fj; bk1 = gk1 + fj; bq2 = gq2 + fj; bk2 = gk2 + fj; jev[q] = gev + (size_t)j * M;
          }
          T ra = 0, rb = 0;
          if constexpr (G % VW<T> == 0) {
            V<T> va{}, vb{};
            b2_channel<T>(p.q1 + fi, p.k1 + fi, p.q1 + fj, p.k1 + fj, bb.w1[q], bb.dr1[q],
                          ga, gb, ca, cb, gt1[q], iq1, ik1, bq1, bk1, va, vb);
            b2_channel<T>(p.q2 + fi, p.k2 + fi, p.q2 + fj, p.k2 + fj, bb.w2[q], bb.dr2[q],
                          ga + NH, gb + NH, ca, cb, gt2[q], iq2, ik2, bq2, bk2, va, vb);
            ra = hsum<T>(va); rb = hsum<T>(vb);
          } else {
            const T *q1i = p.q1 + fi, *k1i = p.k1 + fi, *q2i = p.q2 + fi, *k2i = p.k2 + fi;
            const T *q1j = p.q1 + fj, *k1j = p.k1 + fj, *q2j = p.q2 + fj, *k2j = p.k2 + fj;
            const T *w1 = bb.w1[q], *w2 = bb.w2[q], *d1 = bb.dr1[q], *d2 = bb.dr2[q];
            for (int hh = 0; hh < NH; ++hh) {
              const int o0 = hh * G;
              const T x1 = ca * ga[hh], x2 = ca * ga[NH + hh], y1 = cb * gb[hh], y2 = cb * gb[NH + hh];
              T s1 = 0, s2 = 0;
              for (int g = 0; g < G; ++g) {
                const int f = o0 + g;
                const T o1 = x1 * q1i[f] * k1j[f], o2 = x2 * q2i[f] * k2j[f];
                const T p1 = y1 * q1j[f] * k1i[f], p2 = y2 * q2j[f] * k2i[f];
                gt1[q][f] = o1 + p1; gt2[q][f] = o2 + p2;
                s1 += o1 * d1[f] + o2 * d2[f]; s2 += p1 * d1[f] + p2 * d2[f];
                iq1[f] += x1 * w1[f] * k1j[f]; iq2[f] += x2 * w2[f] * k2j[f];
                ik1[f] += y1 * q1j[f] * w1[f]; ik2[f] += y2 * q2j[f] * w2[f];
                bq1[f] += y1 * w1[f] * k1i[f]; bq2[f] += y2 * w2[f] * k2i[f];
                bk1[f] += x1 * q1i[f] * w1[f]; bk2[f] += x2 * q2i[f] * w2[f];
              }
              ra += s1; rb += s2;
            }
          }
          grt[a] = ra;
          grt[rev] = rb;
        }
        gemm_gt_wbt_pair<T>(gt1, gt2, p.wbt1, p.wbt2, gh1, gh2, bb.np);
        for (int q = 0; q < bb.np; ++q) {
          T gcin[NH];
          silu_gcin(p, bb.pre1[q], bb.pre2[q], bb.sg1[q], bb.sg2[q], gh1[q], gh2[q], gcin);
          ev_back(p, gcin, bb.diff[q], gev + (size_t)bb.ii[q] * M, jev[q]);
        }
      };
      each_pair_batch(p, i0, i1, b, zero, body, [&](size_t, int rev) {
        __builtin_prefetch(GA + (size_t)rev * S2);
        __builtin_prefetch(grt + rev, 1);
        __builtin_prefetch(p.ce + rev);
      }, h.hdest);
      flush_i();
    });
    bar.wait(nth);
    T* const dst[4] = {gq1, gk1, gq2, gk2};
    rs.claim(t, [&](int r) {
      const int e1 = h.inoff[r + 1];
      for (int e = h.inoff[r]; e < e1; ++e) {
        if (e + 2 < e1) {
          prefetch_span(halo + (size_t)h.inrow[e + 2] * WB2, sizeof(T) * WB2);
          const size_t fn = (size_t)h.inatom[e + 2] * F;
          for (int k = 0; k < 4; ++k) cpupin::prefetchw_span(dst[k] + fn, sizeof(T) * F);
          cpupin::prefetchw_span(gev + (size_t)h.inatom[e + 2] * M, sizeof(T) * M);
        }
        const T* src = halo + (size_t)h.inrow[e] * WB2;
        const size_t fj = (size_t)h.inatom[e] * F;
        for (int k = 0; k < 4; ++k) {
          T* d = dst[k] + fj;
          const T* ss = src + (size_t)k * F;
#pragma omp simd
          for (int f = 0; f < F; ++f) d[f] += ss[f];
        }
        T* ev = gev + (size_t)h.inatom[e] * M;
#pragma omp simd
        for (int m = 0; m < M; ++m) ev[m] += src[4 * F + m];
      }
    });
  });
  return true;
}

constexpr int HALO_ATOMS = 32768;          // auto: hybrid from this many atoms on two sockets or more
constexpr int HYBRID_ATOMS = 8192;         // auto: hybrid on >=16 threads (all F, incl. T-L)
constexpr int HYBRID_PER_THREAD = 128;
extern "C" int so3lr_attn_hybrid(int threads, int n) {
  const int64_t halo_atoms = cpupin::env_int("SO3LR_ATTN_HALO_ATOMS", HALO_ATOMS);
  if (n >= halo_atoms && !cpupin::team_pkgs(threads).empty()) return 1;
  const int64_t hyb_atoms = cpupin::env_int("SO3LR_ATTN_HYBRID_ATOMS", HYBRID_ATOMS);
  const int64_t hyb_pt = cpupin::env_int("SO3LR_ATTN_HYBRID_PER_THREAD", HYBRID_PER_THREAD);
  const int min_thr =
#if defined(__ARM_FEATURE_SME2)
      8;
#else
      16;
#endif
  if (threads >= min_thr && n >= hyb_atoms && (int64_t)n >= hyb_pt * threads) return 1;
  return 0;
}

// ---- FFI ----------------------------------------------------------------------------------
template <ffi::DataType DT>
using B = ffi::Buffer<DT>;
template <ffi::DataType DT>
using RB = ffi::ResultBuffer<DT>;
using S32 = ffi::Buffer<ffi::S32>;

template <ffi::DataType DT>
static Params<ffi::NativeType<DT>> params(S32 nbr, S32 rev, S32 pidx, B<DT> ce, B<DT> rt, B<DT> u, B<DT> q1, B<DT> k1, B<DT> v1,
                                          B<DT> q2, B<DT> k2, B<DT> ev, B<DT> wa1, B<DT> ba1, B<DT> wb1, B<DT> bb1,
                                          B<DT> wa2, B<DT> ba2, B<DT> wb2, B<DT> bb2, B<DT> tab,
                                          B<DT> cdeg, S32 md, S32 yc, B<DT> scal,
                                          B<DT> wbt1, B<DT> wbt2, int64_t threads) {
  Params<ffi::NativeType<DT>> p;
  p.nbr = nbr.typed_data(); p.rev = rev.typed_data(); p.pidx = pidx.typed_data(); p.ce = ce.typed_data(); p.rt = rt.typed_data(); p.u = u.typed_data();
  p.q1 = q1.typed_data(); p.k1 = k1.typed_data(); p.v1 = v1.typed_data(); p.q2 = q2.typed_data();
  p.k2 = k2.typed_data(); p.ev = ev.typed_data();
  p.wa1 = wa1.typed_data(); p.ba1 = ba1.typed_data(); p.wb1 = wb1.typed_data(); p.bb1 = bb1.typed_data();
  p.wa2 = wa2.typed_data(); p.ba2 = ba2.typed_data(); p.wb2 = wb2.typed_data(); p.bb2 = bb2.typed_data();
  p.tab = tab.typed_data();
  p.cdeg = cdeg.typed_data(); p.md = md.typed_data(); p.yc = yc.typed_data();
  p.spacing = scal.typed_data()[0];
  p.wbt1 = wbt1.typed_data(); p.wbt2 = wbt2.typed_data();
  p.n = (int)nbr.dimensions()[0]; p.K = (int)nbr.dimensions()[1];
  p.nodes = (int)tab.dimensions()[0];
  p.threads = cpupin::nthreads(threads);
  finish_params(p);
  return p;
}

#define ATT_ARGS(DT)                                                                                           \
  S32 nbr, S32 rev, S32 pidx, B<DT> ce, B<DT> rt, B<DT> u, B<DT> q1, B<DT> k1, B<DT> v1, B<DT> q2, B<DT> k2, B<DT> ev, B<DT> wa1, \
      B<DT> ba1, B<DT> wb1, B<DT> bb1, B<DT> wa2, B<DT> ba2, B<DT> wb2, B<DT> bb2, B<DT> tab,                   \
      B<DT> cdeg, S32 md, S32 yc, B<DT> scal, B<DT> wbt1, B<DT> wbt2
#define ATT_PASS                                                                                              \
  nbr, rev, pidx, ce, rt, u, q1, k1, v1, q2, k2, ev, wa1, ba1, wb1, bb1, wa2, ba2, wb2, bb2, tab, cdeg, md, \
      yc, scal, wbt1, wbt2
#define ATT_BIND(DT)                                                                                   \
  ffi::Ffi::Bind()                                                                                     \
      .Arg<S32>().Arg<S32>().Arg<S32>().Arg<B<DT>>().Arg<B<DT>>().Arg<B<DT>>() /* nbr rev pidx ce rt u */ \
      .Arg<B<DT>>().Arg<B<DT>>().Arg<B<DT>>().Arg<B<DT>>().Arg<B<DT>>().Arg<B<DT>>() /* q1 k1 v1 q2 k2 ev */ \
      .Arg<B<DT>>().Arg<B<DT>>().Arg<B<DT>>().Arg<B<DT>>()                     /* filter 1 */          \
      .Arg<B<DT>>().Arg<B<DT>>().Arg<B<DT>>().Arg<B<DT>>()                     /* filter 2 */          \
      .Arg<B<DT>>()                                                            /* tables */            \
      .Arg<B<DT>>().Arg<S32>().Arg<S32>().Arg<B<DT>>()                         /* cdeg md yc scal */ \
      .Arg<B<DT>>().Arg<B<DT>>()                                               /* wbt1 wbt2 */

template <ffi::DataType DT>
static ffi::Error FwdImpl(ATT_ARGS(DT), RB<DT> mx, RB<DT> mev, RB<DT> Wst, RB<DT> S, int64_t threads) {
  using T = ffi::NativeType<DT>;
  auto p = params<DT>(ATT_PASS, threads);
  const size_t slots = (size_t)p.n * p.K;
  HSched h;
  if (read_hsched(pidx.typed_data(), (int64_t)pidx.element_count(), p.n, p.K, h) &&
      S->element_count() >= slots * 2 * NH) {
    forward<T, false>(p, mx->typed_data(), mev->typed_data(), nullptr, S->typed_data());
    return ffi::Error::Success();
  }
  if (pidx.element_count() == slots && Wst->element_count() >= (slots / 2 + 1) * 2 * F &&
      S->element_count() >= slots * 2 * NH) {
    forward<T, true>(p, mx->typed_data(), mev->typed_data(), Wst->typed_data(), S->typed_data());
    return ffi::Error::Success();
  }
  return ffi::Error(ffi::ErrorCode::kInvalidArgument, "attention: invalid schedule or keep buffers");
}

template <ffi::DataType DT>
static ffi::Error BwdImpl(ATT_ARGS(DT), B<DT> Wst, B<DT> S, B<DT> gmx, B<DT> gmev, RB<DT> gce, RB<DT> grt, RB<DT> gu,
                          RB<DT> gq1, RB<DT> gk1, RB<DT> gv1, RB<DT> gq2, RB<DT> gk2, RB<DT> gev, RB<DT> GA, RB<DT> Gp,
                          int64_t threads) {
  using T = ffi::NativeType<DT>;
  auto p = params<DT>(ATT_PASS, threads);
  const size_t slots = (size_t)p.n * p.K;
  HSched h;
  if (read_hsched(pidx.typed_data(), (int64_t)pidx.element_count(), p.n, p.K, h) &&
      S.element_count() >= slots * 2 * NH && GA->element_count() >= slots * 2 * NH) {
    if (!backward_hybrid<T>(p, h, S.typed_data(), gmx.typed_data(), gmev.typed_data(), gce->typed_data(),
                            grt->typed_data(), gu->typed_data(), gq1->typed_data(), gk1->typed_data(),
                            gv1->typed_data(), gq2->typed_data(), gk2->typed_data(), gev->typed_data(),
                            GA->typed_data()))
      return ffi::Error(ffi::ErrorCode::kResourceExhausted, "attention: no memory for the halo rows");
    return ffi::Error::Success();
  }
  if (pidx.element_count() == slots && Wst.element_count() >= (slots / 2 + 1) * 2 * F &&
      S.element_count() >= slots * 2 * NH && GA->element_count() >= slots * 2 * NH &&
      Gp->element_count() >= (slots / 2 + 1) * NH) {
    backward_gather<T>(p, Wst.typed_data(), S.typed_data(), gmx.typed_data(), gmev.typed_data(), gce->typed_data(),
                       grt->typed_data(), gu->typed_data(), gq1->typed_data(), gk1->typed_data(), gv1->typed_data(),
                       gq2->typed_data(), gk2->typed_data(), gev->typed_data(), GA->typed_data(), Gp->typed_data());
    return ffi::Error::Success();
  }
  return ffi::Error(ffi::ErrorCode::kInvalidArgument, "attention: invalid schedule or keep buffers");
}

#define DEFINE_FWD(NAME, DT) \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(NAME, FwdImpl<DT>, \
      ATT_BIND(DT).Ret<B<DT>>().Ret<B<DT>>().Ret<B<DT>>().Ret<B<DT>>().Attr<int64_t>("threads"));
#define DEFINE_BWD(NAME, DT) \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(NAME, BwdImpl<DT>, \
      ATT_BIND(DT).Arg<B<DT>>().Arg<B<DT>>().Arg<B<DT>>().Arg<B<DT>>()                    \
          .Ret<B<DT>>().Ret<B<DT>>().Ret<B<DT>>().Ret<B<DT>>().Ret<B<DT>>().Ret<B<DT>>()  \
          .Ret<B<DT>>().Ret<B<DT>>().Ret<B<DT>>().Ret<B<DT>>().Ret<B<DT>>().Attr<int64_t>("threads"));

DEFINE_FWD(AttnFwdF32, ffi::F32)
DEFINE_FWD(AttnFwdF64, ffi::F64)
DEFINE_BWD(AttnBwdF32, ffi::F32)
DEFINE_BWD(AttnBwdF64, ffi::F64)
