// What the CPU engine's per-atom kernels (post.cc, heads.cc) share: 256-bit vectors of T, a
// fast exp for float (Cephes' polynomial; double: std::exp), the logistic function, and dense
// layers over weights packed in column panels: W[K][N], its columns zero-padded to whole vectors
// (W8 lanes), panel p = W[0:K][p W8:(p+1) W8] row-major at offset p K W8 (CpuSO3LR._panels).
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>

template <typename T> struct PVT;
template <> struct PVT<float> { typedef float type __attribute__((vector_size(32))); };
template <> struct PVT<double> { typedef double type __attribute__((vector_size(32))); };
template <typename T> using PV = typename PVT<T>::type;
template <typename T> constexpr int W8 = 32 / sizeof(T);                       // lanes
template <typename T>
static inline PV<T> pload(const T* p) { PV<T> v; __builtin_memcpy(&v, p, sizeof(v)); return v; }
template <typename T>
static inline void pstore(T* p, PV<T> v) { __builtin_memcpy(p, &v, sizeof(v)); }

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

// out[b][c:c + V W8] = bias[c:c + V W8] (or 0) + in[b][0:K] W[0:K][c:c + V W8] for MR rows (in
// and out with row strides li, lo): V vectors of columns from the packed panels at P (panel c / W8
// first). The sizes at run time (heads.cc's: the heads' widths are the model's).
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
      PV<T> w = pload(P + ((size_t)k * K + kk) * W);
#if defined(__AVX__)
      __asm__("" : "+x"(w));             // in a register, not folded into every row's FMA (post.cc)
#endif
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
  constexpr int W = W8<T>, BLK = NB * W;
  const int nfull = N / BLK * BLK;
  for (int c = 0; c < nfull; c += BLK)
    for (int a = 0; a < R; a += MR)
      tile_rt<T, MR, NB>(in + (size_t)a * li, li, Wp + (size_t)K * c, K, bias, out + (size_t)a * lo, lo, c);
  for (int c = nfull; c < N; c += W)
    for (int a = 0; a < R; a += MR)
      tile_rt<T, MR, 1>(in + (size_t)a * li, li, Wp + (size_t)K * c, K, bias, out + (size_t)a * lo, lo, c);
}
