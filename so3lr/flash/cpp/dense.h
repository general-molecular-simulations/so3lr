// What the CPU engine's dense kernels (post.cc, headsblk.h, projblk.h, attn.cc) share: 256-bit
// vectors of T, a fast exp for float (Cephes' polynomial; double: std::exp), the logistic
// function, register pinning, shared block sizes, and dense layers over weights packed in
// 2-vector column panels.
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "sme2_gemm.h"

#ifndef POST_MR
#define POST_MR (sme2::enabled<float> ? 4 : 6)
#endif
#ifndef POST_NB
#define POST_NB 2
#endif
#ifndef POST_AB
#define POST_AB (sme2::enabled<float> ? 32 : 24)
#endif
constexpr int DENSE_MR = POST_MR, DENSE_NB = POST_NB, DENSE_AB = POST_AB;
template <typename T>
constexpr int DENSE_BP = sizeof(T) == 4 ? (sme2::enabled<float> ? 32 : 24) : (sme2::enabled<double> ? 16 : 12);

template <typename T> struct PVT;
template <> struct PVT<float> { typedef float type __attribute__((vector_size(32))); };
template <> struct PVT<double> { typedef double type __attribute__((vector_size(32))); };
template <typename T> using PV = typename PVT<T>::type;
template <typename T> constexpr int W8 = 32 / sizeof(T);                       // lanes
template <typename T>
static inline PV<T> pload(const T* p) { PV<T> v; __builtin_memcpy(&v, p, sizeof(v)); return v; }
template <typename T>
static inline void pstore(T* p, PV<T> v) { __builtin_memcpy(p, &v, sizeof(v)); }

// Keep a loaded weight vector in a register (prevent GCC folding the load into each FMA).
template <typename VV>
static inline void pin_reg(VV& v) {
#if defined(__AVX__)
  asm volatile("" : "+x"(v));
#else
  (void)v;
#endif
}

static inline float pexp(float x) {
  x = x < -87.0f ? -87.0f : (x > 88.0f ? 88.0f : x);
  const float n = std::floor(x * 1.44269504088896341f + 0.5f);
  float r = x - n * 0.693359375f;
  r = r - n * -2.12194440e-4f;
  float pz = 1.9875691500E-4f;
  pz = pz * r + 1.3981999507E-3f;
  pz = pz * r + 8.3334519073E-3f;
  pz = pz * r + 4.1665795894E-2f;
  pz = pz * r + 1.6666665459E-1f;
  pz = pz * r + 5.0000001201E-1f;
  return (pz * r * r + r + 1.0f) * __builtin_bit_cast(float, ((int32_t)n + 127) << 23);
}
static inline double pexp(double x) { return std::exp(x); }
template <typename T>
static inline T sigm(T z) { return T(1) / (T(1) + pexp(-z)); }

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define DENSE_FAST_SIG 1
static inline __m256 psig8(__m256 x) {
  __m256 t = _mm256_min_ps(_mm256_max_ps(_mm256_sub_ps(_mm256_setzero_ps(), x), _mm256_set1_ps(-87.0f)),
                           _mm256_set1_ps(88.0f));
  const __m256 n = _mm256_floor_ps(_mm256_fmadd_ps(t, _mm256_set1_ps(1.44269504088896341f), _mm256_set1_ps(0.5f)));
  __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), t);
  r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
  __m256 pz = _mm256_set1_ps(1.9875691500E-4f);
  pz = _mm256_fmadd_ps(pz, r, _mm256_set1_ps(1.3981999507E-3f));
  pz = _mm256_fmadd_ps(pz, r, _mm256_set1_ps(8.3334519073E-3f));
  pz = _mm256_fmadd_ps(pz, r, _mm256_set1_ps(4.1665795894E-2f));
  pz = _mm256_fmadd_ps(pz, r, _mm256_set1_ps(1.6666665459E-1f));
  pz = _mm256_fmadd_ps(pz, r, _mm256_set1_ps(5.0000001201E-1f));
  const __m256 y = _mm256_add_ps(_mm256_fmadd_ps(_mm256_mul_ps(pz, r), r, r), _mm256_set1_ps(1.0f));
  const __m256i e2 = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvttps_epi32(n), _mm256_set1_epi32(127)), 23);
  const __m256 d = _mm256_fmadd_ps(y, _mm256_castsi256_ps(e2), _mm256_set1_ps(1.0f));
  __m256 rc = _mm256_rcp_ps(d);
  return _mm256_mul_ps(rc, _mm256_fnmadd_ps(d, rc, _mm256_set1_ps(2.0f)));
}
#elif defined(__ARM_NEON)
#include <arm_neon.h>
static inline float32x4_t psig4(float32x4_t x) {
  float32x4_t t = vminq_f32(vmaxq_f32(vnegq_f32(x), vdupq_n_f32(-87.0f)), vdupq_n_f32(88.0f));
  const float32x4_t n = vrndmq_f32(vfmaq_f32(vdupq_n_f32(0.5f), t, vdupq_n_f32(1.44269504088896341f)));
  float32x4_t r = vfmsq_f32(t, n, vdupq_n_f32(0.693359375f));
  r = vfmsq_f32(r, n, vdupq_n_f32(-2.12194440e-4f));
  float32x4_t pz = vdupq_n_f32(1.9875691500E-4f);
  pz = vfmaq_f32(vdupq_n_f32(1.3981999507E-3f), pz, r);
  pz = vfmaq_f32(vdupq_n_f32(8.3334519073E-3f), pz, r);
  pz = vfmaq_f32(vdupq_n_f32(4.1665795894E-2f), pz, r);
  pz = vfmaq_f32(vdupq_n_f32(1.6666665459E-1f), pz, r);
  pz = vfmaq_f32(vdupq_n_f32(5.0000001201E-1f), pz, r);
  const float32x4_t y = vaddq_f32(vfmaq_f32(r, vmulq_f32(pz, r), r), vdupq_n_f32(1.0f));
  const int32x4_t e2 = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
  const float32x4_t d = vfmaq_f32(vdupq_n_f32(1.0f), y, vreinterpretq_f32_s32(e2));
  return vdivq_f32(vdupq_n_f32(1.0f), d);
}
#endif

// Vectorized 8-lane float32 sigmoid shared across AVX2 and NEON callers.
#if defined(DENSE_FAST_SIG) || defined(__ARM_NEON)
#define DENSE_VEC_SIG 1
static inline PV<float> psig(PV<float> x) {
#if defined(DENSE_FAST_SIG)
  __m256 v;
  __builtin_memcpy(&v, &x, sizeof(v));
  v = psig8(v);
  PV<float> out;
  __builtin_memcpy(&out, &v, sizeof(out));
  return out;
#else
  float32x4_t a, b;
  __builtin_memcpy(&a, &x, 16);
  __builtin_memcpy(&b, reinterpret_cast<const char*>(&x) + 16, 16);
  a = psig4(a);
  b = psig4(b);
  PV<float> out;
  __builtin_memcpy(&out, &a, 16);
  __builtin_memcpy(reinterpret_cast<char*>(&out) + 16, &b, 16);
  return out;
#endif
}
#endif

// out[b][c:c + V W8] = bias[c:c + V W8] (or 0) + in[b][0:K] W[0:K][c:c + V W8] for MR rows (in
// and out with row strides li, lo): V vectors of columns from the packed panels at P (panel c / W8
// first). The sizes at run time (headsblk.h / projblk.h).
template <typename T, int MR, int V>
static inline void tile_rt(const T* in, int li, const T* P, int K, const T* bias, T* out, int lo, int c) {
  constexpr int W = W8<T>;
  PV<T> acc[MR][V];
  for (int k = 0; k < V; ++k) {
    const PV<T> b0 = bias ? pload(bias + c + k * W) : PV<T>{};
    for (int b = 0; b < MR; ++b) acc[b][k] = b0;
  }
  for (int kk = 0; kk < K; ++kk) {
    PV<T> wv[V];
    for (int k = 0; k < V; ++k) {
      PV<T> w = pload(P + ((size_t)kk * V + k) * W);
      pin_reg(w);
      wv[k] = w;
    }
    for (int b = 0; b < MR; ++b) {
      const T a = in[(size_t)b * li + kk];
      for (int k = 0; k < V; ++k) acc[b][k] += a * wv[k];
    }
  }
  for (int b = 0; b < MR; ++b)
    for (int k = 0; k < V; ++k) pstore(out + (size_t)b * lo + c + k * W, acc[b][k]);
}

// out[a][0:N] = (bias or 0) + in[a][0:K] W for rows a < R (R a multiple of MR; N whole vectors)
template <typename T, int MR, int NB>
static inline void dense_rt(const T* in, int li, const T* Wp, int K, int N, const T* bias, T* out, int lo, int R) {
  if (NB == 2 && sme2::dense_rows(in, li, Wp, K, N, bias, out, lo, R)) return;
  constexpr int W = W8<T>, BLK = NB * W;
  const int nfull = N / BLK * BLK;
  for (int c = 0; c < nfull; c += BLK)
    for (int a = 0; a < R; a += MR)
      tile_rt<T, MR, NB>(in + (size_t)a * li, li, Wp + (size_t)K * c, K, bias, out + (size_t)a * lo, lo, c);
  for (int c = nfull; c < N; c += W)
    for (int a = 0; a < R; a += MR)
      tile_rt<T, MR, 1>(in + (size_t)a * li, li, Wp + (size_t)K * c, K, bias, out + (size_t)a * lo, lo, c);
}
