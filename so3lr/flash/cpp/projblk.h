// Layer per-head Q/K/V projections for one block of PB atoms, forward and backward, fused into
// post.cc's PostProj / ProjPost kernels so x stays in cache between post block and projections.
#pragma once
#include <cmath>
#include <cstddef>
#include <cstring>

#include "dense.h"
#include "pin.h"

#if !defined(VF) || !defined(VNH)
#error "VF and VNH must be defined"
#endif
constexpr int PF = VF, PNH = VNH, PG = VF / VNH, P5 = 5 * PG;
constexpr int PMR = DENSE_MR, PNB = DENSE_NB, PB = DENSE_AB;
static_assert(PB % PMR == 0, "a block is whole register tiles");
// the normed projections' slot in inv (q1 k1 . q2 k2 -> 0 1 . 2 3)
constexpr int QSLOT[5] = {0, 1, -1, 2, 3};

// Atoms [i0, i0 + nb) (nb <= PB), their rows of x from xr (row stride PF): q1 k1 v1 q2 k2 into
// out[p] (rows i, stride PF), and 1/rms of the normed ones into inv (null: not wanted). Wf: per head
// [G][5G] packed panels (row j: input j; column p G + i: W_p[h][i][j]); norm: q, k RMS-normed. xb,
// ob: the thread's scratch.
template <typename T>
static inline void proj_fwd_block(const T* xr, int i0, int nb, const T* Wf, int norm, T* const* out, T* inv,
                                  T (*xb)[PF], T (*ob)[P5]) {
  auto norm_write = [&](int h, int a, const T* oba) {
    const size_t i = (size_t)(i0 + a);
    // the four normed projections' sums of squares side by side, each in its order (k
    // ascending, as one at a time before: the same values): four independent chains of adds,
    // where one sum's chain had waited for the last's
    T ri[4] = {0, 0, 0, 0};
    if (norm) {
      const T *o0 = oba, *o1 = oba + PG, *o3 = oba + 3 * PG, *o4 = oba + 4 * PG;
      T m0 = 0, m1 = 0, m3 = 0, m4 = 0;
      if constexpr (PG % W8<T> == 0) {
        PV<T> v0{}, v1{}, v3{}, v4{};
        for (int k = 0; k < PG; k += W8<T>) {
          const PV<T> a0 = pload(o0 + k), a1 = pload(o1 + k), a3 = pload(o3 + k), a4 = pload(o4 + k);
          v0 += a0 * a0; v1 += a1 * a1; v3 += a3 * a3; v4 += a4 * a4;
        }
        for (int l = 0; l < W8<T>; ++l) { m0 += v0[l]; m1 += v1[l]; m3 += v3[l]; m4 += v4[l]; }
      } else {
        for (int k = 0; k < PG; ++k) {
          m0 += o0[k] * o0[k]; m1 += o1[k] * o1[k]; m3 += o3[k] * o3[k]; m4 += o4[k] * o4[k];
        }
      }
      ri[0] = T(1) / std::sqrt(m0 / T(PG) + T(1e-6));
      ri[1] = T(1) / std::sqrt(m1 / T(PG) + T(1e-6));
      ri[2] = T(1) / std::sqrt(m3 / T(PG) + T(1e-6));
      ri[3] = T(1) / std::sqrt(m4 / T(PG) + T(1e-6));
    }
    for (int p = 0; p < 5; ++p) {
      const T* o = oba + p * PG;
      T* dst = out[p] + i * PF + h * PG;
      if (norm && p != 2) {
        const T r = ri[QSLOT[p]];
#pragma omp simd
        for (int k = 0; k < PG; ++k) dst[k] = o[k] * r;
        if (inv) inv[(i * 4 + QSLOT[p]) * PNH + h] = r;
      } else {
        std::memcpy(dst, o, sizeof(T) * PG);
      }
    }
  };
  const int R = (PNB == 2 && sme2::can_dense<T>(P5)) ? nb : ((nb + PMR - 1) / PMR) * PMR;
  const T* xin = xr;
  if (nb < R) {                                     // the last block: zero rows past nb
    std::memcpy(xb, xr, sizeof(T) * nb * PF);
    std::memset(xb[nb], 0, sizeof(T) * (R - nb) * PF);
    xin = xb[0];
  }
  for (int h = 0; h < PNH; ++h) {
    // this head's output lines taken for writing while its dense layer runs (pin.h)
    for (int a = 0; a < nb; ++a)
      for (int p = 0; p < 5; ++p) cpupin::prefetchw_span(out[p] + (size_t)(i0 + a) * PF + h * PG, sizeof(T) * PG);
    dense_rt<T, PMR, PNB>(xin + h * PG, PF, Wf + (size_t)h * PG * P5, PG, P5, nullptr, ob[0], P5, R);
    for (int a = 0; a < nb; ++a) norm_write(h, a, ob[a]);
  }
}

// Atoms [i0, i0 + nb): dE/dx from the projections' cotangents g[5] (rows i, stride PF), into dst0
// (PB rows, stride PF; rows past nb are not read by post_backward). y[5]: the forward's outputs
// (the normed ones read only), inv their 1/rms; Wb: per head [5G][G] packed panels (row p G + i,
// column j: W_p[h][i][j]). go: the thread's scratch [PB][P5].
template <typename T>
static inline void proj_bwd_block(const T* const* y, const T* inv, const T* Wb, int i0, int nb, int norm,
                                  const T* const* g, T* dst0, T (*go)[P5]) {
  auto norm_bwd = [&](int h, int a, T* goa) {
    const size_t i = (size_t)(i0 + a);
    // the four normed projections' dot products side by side, each in its order (as
    // proj_fwd_block's sums: the same values, four independent chains)
    T mean[4] = {0, 0, 0, 0};
    if (norm) {
      const size_t o = i * PF + h * PG;
      const T *g0 = g[0] + o, *g1 = g[1] + o, *g3 = g[3] + o, *g4 = g[4] + o;
      const T *y0 = y[0] + o, *y1 = y[1] + o, *y3 = y[3] + o, *y4 = y[4] + o;
      T d0 = 0, d1 = 0, d3 = 0, d4 = 0;
      if constexpr (PG % W8<T> == 0) {
        PV<T> v0{}, v1{}, v3{}, v4{};
        for (int k = 0; k < PG; k += W8<T>) {
          v0 += pload(g0 + k) * pload(y0 + k);
          v1 += pload(g1 + k) * pload(y1 + k);
          v3 += pload(g3 + k) * pload(y3 + k);
          v4 += pload(g4 + k) * pload(y4 + k);
        }
        for (int l = 0; l < W8<T>; ++l) { d0 += v0[l]; d1 += v1[l]; d3 += v3[l]; d4 += v4[l]; }
      } else {
        for (int k = 0; k < PG; ++k) {
          d0 += g0[k] * y0[k]; d1 += g1[k] * y1[k]; d3 += g3[k] * y3[k]; d4 += g4[k] * y4[k];
        }
      }
      mean[0] = d0 / T(PG); mean[1] = d1 / T(PG); mean[2] = d3 / T(PG); mean[3] = d4 / T(PG);
    }
    for (int p = 0; p < 5; ++p) {
      const T* gy = g[p] + i * PF + h * PG;
      T* d = goa + p * PG;
      if (norm && p != 2) {
        const T* yy = y[p] + i * PF + h * PG;
        const T ri = inv[(i * 4 + QSLOT[p]) * PNH + h];
        const T mn = mean[QSLOT[p]];
#pragma omp simd
        for (int k = 0; k < PG; ++k) d[k] = ri * (gy[k] - yy[k] * mn);
      } else {
        std::memcpy(d, gy, sizeof(T) * PG);
      }
    }
  };
  const int R = (PNB == 2 && sme2::can_dense<T>(PG)) ? nb : ((nb + PMR - 1) / PMR) * PMR;
  if (nb < R) std::memset(go[nb], 0, sizeof(T) * (R - nb) * P5);
  for (int h = 0; h < PNH; ++h) {
    for (int a = 0; a < nb; ++a) norm_bwd(h, a, go[a]);
    dense_rt<T, PMR, PNB>(go[0], P5, Wb + (size_t)h * P5 * PG, P5, PG, nullptr, dst0 + h * PG, PF, R);
  }
}
