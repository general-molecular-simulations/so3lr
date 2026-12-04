// Tauri output heads for one block of HB atoms, forward and backward, fused into post.cc's
// PostHeads / HeadsPost kernels so x stays in cache between the last post block and the heads.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "dense.h"
#include "pin.h"

#ifndef VF
#define VF 128
#endif
constexpr int HF = VF;
#if defined(__ARM_FEATURE_SME2)
constexpr int HMR = 4, HNB = 2, HB = 32;            // post.cc's register tile and block (SME2)
#else
constexpr int HMR = 6, HNB = 2, HB = 24;            // post.cc's register tile and block
#endif
static_assert(HB % HMR == 0, "a block is whole register tiles");

template <typename T>
struct Heads {
  const T *x, *W1, *b1, *w2, *tab, *cst, *W1t;
  const int32_t* elem;
  int n, H, HP, he, hq, ha, threads;          // HP: H padded to whole vectors
  T* keep = nullptr;                          // forward: the hidden layer before silu [n][HP] kept here
  const T* kept = nullptr;                    // backward: the forward's (its hidden layer not again)
};

template <typename T>
static inline T dot(const T* a, const T* b, int n) {
  T s = 0;
#pragma omp simd reduction(+ : s)
  for (int u = 0; u < n; ++u) s += a[u] * b[u];
  return s;
}

// the block's hidden layer before silu: pre[HB][HP] (rows past nb zero)
template <typename T>
static inline void hidden(const Heads<T>& p, int i0, int nb, T* xb, T* pre) {
  std::memcpy(xb, p.x + (size_t)i0 * HF, sizeof(T) * nb * HF);
  std::memset(xb + (size_t)nb * HF, 0, sizeof(T) * (HB - nb) * HF);
  dense_rt<T, HMR, HNB>(xb, HF, p.W1, HF, p.HP, p.b1, pre, p.HP, HB);
}

// atoms [i0, i0 + nb) (rows of p.x): q (before the equilibration's shift), alpha, C6, w (null: not
// wanted), the hidden layer kept (p.keep); the block's sums of e and q (eb, qb). xb [HB HF], pre [HB
// HP]: the thread's scratch.
template <typename T>
static inline void heads_fwd_block(const Heads<T>& p, int i0, int nb, T* xb, T* pre, T* q, T* al, T* c6o, T* w,
                                   double& eb, double& qb) {
  const int qo = p.he, ao = p.he + p.hq, co = p.he + p.hq + p.ha, hc = p.H - co;
  const T bq = p.cst[0], ba = p.cst[1], bc = p.cst[2];
  if (p.keep) cpupin::prefetchw_span(p.keep + (size_t)i0 * p.HP, sizeof(T) * nb * p.HP);   // (pin.h)
  hidden(p, i0, nb, xb, pre);
  if (p.keep) std::memcpy(p.keep + (size_t)i0 * p.HP, pre, sizeof(T) * nb * p.HP);
  double se = 0, sq = 0;                              // (locals: es, qs are the team's, a line per 8 blocks)
  for (int a = 0; a < nb; ++a) {
    T* s = pre + (size_t)a * p.HP;
#ifdef DENSE_FAST_SIG
    if constexpr (std::is_same<T, float>::value) {
      int u = 0;
      for (; u + 8 <= p.H; u += 8) {
        const __m256 z = _mm256_loadu_ps(s + u);
        _mm256_storeu_ps(s + u, _mm256_mul_ps(z, psig8(z)));
      }
      for (; u < p.H; ++u) s[u] = s[u] * sigm(s[u]);
    } else
#elif defined(DENSE_NEON_SIG)
    if constexpr (std::is_same<T, float>::value) {
      int u = 0;
      for (; u + 4 <= p.H; u += 4) {
        const float32x4_t z = vld1q_f32(s + u);
        vst1q_f32(s + u, vmulq_f32(z, psig4(z)));
      }
      for (; u < p.H; ++u) s[u] = s[u] * sigm(s[u]);
    } else
#endif
    {
#pragma omp simd
      for (int u = 0; u < p.H; ++u) s[u] = s[u] * sigm(s[u]);
    }
    const int i = i0 + a;
    const T* t = p.tab + 8 * p.elem[i];
    const T e = dot(s, p.w2, p.he) * t[0] + t[1];
    const T qr = (dot(s + qo, p.w2 + qo, p.hq) + bq) + t[2];
    const T a0 = std::abs((dot(s + ao, p.w2 + ao, p.ha) + ba) + t[3]);
    const T c6 = std::abs((dot(s + co, p.w2 + co, hc) + bc) + t[4]);
    se += (double)e;
    sq += (double)qr;
    q[i] = qr;
    al[i] = t[5] * a0;
    const T C6 = t[6] * c6;
    c6o[i] = C6;
    if (w) w[i] = std::sqrt(C6 > T(0) ? C6 : T(0));
  }
  eb = se;
  qb = sq;
}

// after the blocks (es, qs: their sums): the equilibration's shift added to q, the energy as (hi, lo)
template <typename T>
static inline void heads_fwd_finish(const Heads<T>& p, const std::vector<double>& es, const std::vector<double>& qs,
                                    T* q, T* e2) {
  double et = 0, qt = 0;
  for (size_t b = 0; b < es.size(); ++b) { et += es[b]; qt += qs[b]; }
  const T shift = (T)(((double)p.cst[3] - qt) / p.n);
  for (int i = 0; i < p.n; ++i) q[i] += shift;        // (one thread: a region costs more than n adds)
  e2[0] = (T)et;
  e2[1] = (T)(et - (double)e2[0]);
}

// the equilibration's backward: dq_raw = dq - mean(dq), the mean by blocks in order
template <typename T>
static inline T heads_gmean(const Heads<T>& p, const T* gq1, const T* gq2) {
  const int nblk = (p.n + HB - 1) / HB;
  std::vector<double> gs(nblk);
  for (int blk = 0; blk < nblk; ++blk) {              // (one thread: a region costs more than n adds)
    const int i0 = blk * HB, i1 = p.n < i0 + HB ? p.n : i0 + HB;
    double s = 0;
    for (int i = i0; i < i1; ++i) s += (double)gq1[i] + (gq2 ? (double)gq2[i] : 0.0);
    gs[blk] = s;
  }
  double gt = 0;
  for (int b = 0; b < nblk; ++b) gt += gs[b];
  return (T)(gt / p.n);
}

// atoms [i0, i0 + nb): dE/dx into out [HB][HF] (rows past nb from zeros). xb [HB HF], pre [HB HP]:
// the thread's scratch.
template <typename T>
static inline void heads_bwd_block(const Heads<T>& p, int i0, int nb, T ge, const T* gq1, const T* gq2, const T* gal,
                                   const T* gc6, const T* gw, T gmean, T* xb, T* pre, T* out) {
  const int qo = p.he, ao = p.he + p.hq, co = p.he + p.hq + p.ha;
  const T ba = p.cst[1], bc = p.cst[2];
  if (p.kept)
    std::memcpy(pre, p.kept + (size_t)i0 * p.HP, sizeof(T) * nb * p.HP);
  else
    hidden(p, i0, nb, xb, pre);
  for (int a = 0; a < HB; ++a) {
    T* g = pre + (size_t)a * p.HP;                   // pre in, dE/dpre out
    if (a >= nb) { std::memset(g, 0, sizeof(T) * p.HP); continue; }
    const int i = i0 + a;
    const T* t = p.tab + 8 * p.elem[i];
    // the A and C heads' signs (|.|'s derivative) need their values: s . w again
    T* sgb = cpupin::scratch<T, struct HeadsSgB>((size_t)p.HP);
#ifdef DENSE_FAST_SIG
    if constexpr (std::is_same<T, float>::value) {
      int u = 0;
      for (; u + 8 <= p.H; u += 8) _mm256_storeu_ps(sgb + u, psig8(_mm256_loadu_ps(g + u)));
      for (; u < p.H; ++u) sgb[u] = sigm(g[u]);
    } else
#elif defined(DENSE_NEON_SIG)
    if constexpr (std::is_same<T, float>::value) {
      int u = 0;
      for (; u + 4 <= p.H; u += 4) vst1q_f32(sgb + u, psig4(vld1q_f32(g + u)));
      for (; u < p.H; ++u) sgb[u] = sigm(g[u]);
    } else
#endif
    {
      for (int u = 0; u < p.H; ++u) sgb[u] = sigm(g[u]);
    }
    T sa = 0, sc = 0;
#pragma omp simd reduction(+ : sa)
    for (int u = ao; u < co; ++u) sa += g[u] * sgb[u] * p.w2[u];
#pragma omp simd reduction(+ : sc)
    for (int u = co; u < p.H; ++u) sc += g[u] * sgb[u] * p.w2[u];
    const T pa = (sa + ba) + t[3], pc = (sc + bc) + t[4];
    const T C6 = t[6] * std::abs(pc);
    T gC6 = gc6[i];
    if (gw && C6 > T(0)) gC6 += gw[i] * T(0.5) / std::sqrt(C6);
    const T cE = ge * t[0];
    const T cQ = gq1[i] + (gq2 ? gq2[i] : T(0)) - gmean;
    const T cA = gal[i] * t[5] * (pa > T(0) ? T(1) : (pa < T(0) ? T(-1) : T(0)));
    const T cC = gC6 * t[6] * (pc > T(0) ? T(1) : (pc < T(0) ? T(-1) : T(0)));
    const int bounds[5] = {0, qo, ao, co, p.H};
    const T cs[4] = {cE, cQ, cA, cC};
    for (int seg = 0; seg < 4; ++seg) {
      const T c = cs[seg];
#pragma omp simd
      for (int u = bounds[seg]; u < bounds[seg + 1]; ++u) {
        const T z = g[u], sg = sgb[u];
        g[u] = c * p.w2[u] * (sg * (T(1) + z * (T(1) - sg)));
      }
    }
    for (int u = p.H; u < p.HP; ++u) g[u] = 0;
  }
  dense_rt<T, HMR, HNB>(pre, p.HP, p.W1t, p.HP, HF, nullptr, out, HF, HB);
}
