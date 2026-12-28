// A layer's per-atom block after the attention (engine._post for models with an RMS norm before
// the residual MLP and no second norm: so3lr-tauri-s/m/l), fused with the next layer's projections
// (PostProj / ProjPost via projblk.h) or the output heads (PostHeads / HeadsPost via headsblk.h),
// forward and backward, for the CPU engine. Atoms in blocks of AB, OpenMP over blocks; dense layers
// in register tiles of MR atoms by NB vectors of columns over 2W-packed cache-line panels (cpu.py).
//   xn = x1 / sqrt(mean(x1^2) + 1e-6);  x2 = xn + W2 silu(W1 silu(xn) + b1) + b2
//   up = We [x2, l0(ev1)] + be;  x = x2 + up[:F];  ev = ev1 (1 + up[F + deg(m)])
// with l0(ev)_e = sum over entry e's components of ev^2 / sqrt(2 l_e + 1).
#include "omp_shim.h"

#include <cmath>
#include <cstdint>
#include <cstring>

#include "dense.h"
#include "pin.h"
#include "headsblk.h"
#include "projblk.h"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

#if !defined(VF) || !defined(VNH) || !defined(VM)
#error "VF, VNH and VM must be defined"
#endif
constexpr int F = VF, NE = VNH, M = VM, FE = VF + VNH;
// A dense layer's register tile: MR atoms by NB vectors of columns, AB atoms per block. With AVX2
// (float32, F = 128): 6 x 2 (12 accumulators, 2 weight vectors and a broadcast in AVX2's 16
// registers), 5 x 2 and 4 x 2 ran the same, 4 x 3, 12 x 1 and 8 x 1 5-10% slower; blocks of 6 to
// 48 atoms the same, and dynamic scheduling no faster.
constexpr int MR = DENSE_MR, NB = DENSE_NB;
constexpr int AB = DENSE_AB;
static_assert(AB % MR == 0, "a block is whole register tiles");
static_assert(AB == PB && F == PF, "the folded projections' blocks are the post block's (projblk.h)");
static_assert(AB == HB && F == HF, "the folded heads' blocks are the post block's (headsblk.h)");
static_assert(F % 8 == 0, "features in whole vectors");

template <typename T> constexpr int FEP = (FE + W8<T> - 1) / W8<T> * W8<T>;   // the exchange's padded width

// sum of a[0:F] b[0:F] (vector partial sums: no serial chain)
template <typename T>
static inline T dotf(const T* a, const T* b) {
  constexpr int W = W8<T>;
  PV<T> acc[4] = {};
  for (int j = 0; j < F / W; ++j) acc[j & 3] += pload(a + j * W) * pload(b + j * W);
  const PV<T> s = (acc[0] + acc[1]) + (acc[2] + acc[3]);
  T t = 0;
  for (int k = 0; k < W; ++k) t += s[k];
  return t;
}

// out[b][c:c + V W8] = bias[c:c + V W8] (or 0) + in[b][0:K] W[0:K][c:c + V W8] for MR rows: V
// vectors of columns from the packed panels at P (panel c / W8 first)
template <typename T, int K, int V, int LI, int LO>
static inline void tile(const T (*in)[LI], const T* P, const T* bias, T (*out)[LO], int c) {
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
      const T a = in[b][kk];
      for (int k = 0; k < V; ++k) acc[b][k] += a * wv[k];
    }
  }
  for (int b = 0; b < MR; ++b)
    for (int k = 0; k < V; ++k) pstore(&out[b][c + k * W], acc[b][k]);
}

// out[a][0:N] = (bias or 0) + in[a][0:K] W for rows a < nb (SME2: exact nb rows; SIMD: rounded up
// to whole MR tiles, caller pads rows [nb, R) with zeros).
template <typename T, int K, int N, int LI, int LO>
static inline void dense(const T (*in)[LI], const T* Wp, const T* bias, T (*out)[LO], int nb) {
  if (NB == 2 && sme2::dense_rows(&in[0][0], LI, Wp, K, N, bias, &out[0][0], LO, nb)) return;
  constexpr int W = W8<T>, BLK = NB * W, NFULL = N / BLK * BLK;
  static_assert(N % W == 0, "the columns are padded to whole vectors");
  const int R = ((nb + MR - 1) / MR) * MR;
  for (int c = 0; c < NFULL; c += BLK)
    for (int a = 0; a < R; a += MR) tile<T, K, NB, LI, LO>(in + a, Wp + (size_t)K * c, bias, out + a, c);
  for (int c = NFULL; c < N; c += W)
    for (int a = 0; a < R; a += MR) tile<T, K, 1, LI, LO>(in + a, Wp + (size_t)K * c, bias, out + a, c);
}

template <typename T>
struct PostP {     // forward: weights packed; isn: 1/sqrt(2l+1) per entry; ev soft-cap params
  const T *W1, *b1, *W2, *b2, *We, *be, *isn;
  const int32_t* md;
  int n, threads;
  T r_pre, r_post, cap_w;
};

template <typename T>
struct PostBP {    // backward: the forward's sp = silu'(hp), upe = up[F:FE]; the transposes packed
  const T *x1, *ev1, *sp, *upe, *W1t, *W2t, *Wet, *isn;
  const int32_t* md;
  int n, threads;
  T r_pre, r_post, cap_w;
};

// C1-smooth radial soft-cap on a degree block's squared L2 norm s2: identity when r_on <= 0 or
// s2 <= r_on^2 (fast path: no sqrt/div); above r_on, f(r) = r_on + (r - r_on) / (1 + (r - r_on) / w).
template <typename T>
static inline bool ev_cap_eval(T s2, T r_on, T w, T& alpha, T& fp, T& r_cap_sq) {
  if (r_on > T(0) && s2 > r_on * r_on) {
    const T r = std::sqrt(s2);
    const T dr = r - r_on;
    const T inv_t = T(1) / (T(1) + dr / w);
    const T rc = r_on + dr * inv_t;
    alpha = rc / r;
    fp = inv_t * inv_t;
    r_cap_sq = rc * rc;
    return true;
  }
  alpha = T(1);
  fp = T(1);
  r_cap_sq = s2;
  return false;
}

// The edges the folded kernels (PostProj, PostHeads) take over from XLA: where x1 and ev1 come
// from, and what x is written as.
//   mode 1: x1 = xa + xb, ev1 = eva + evb (the layer input plus the attention's messages);
//   mode 2 (layer 0): x1 = tab0[elem] + sum_e pe[e, h] v1[e, h, :] (pe [ne, NE] per atom: layer
//   0's per-element score sums), ev1 = eva.
// x1k, ev1k: x1 and ev1 kept for the backward (null: not). tabx: x written as the next layer's
// input lr x + tabx[elem] (null: x); ev null: not written (the last layer's is not used).
template <typename T>
struct PostEdges {
  int mode = 1;
  const T *xa = nullptr, *xb = nullptr, *eva = nullptr, *evb = nullptr, *tab0 = nullptr, *v1 = nullptr;
  const T* tabx = nullptr;
  T lr = T(1);
  const int32_t* elem = nullptr;
  int ne = 0;
  T *x1k = nullptr, *ev1k = nullptr;
  // the next layer's projections of x (PostProj; pWf null: none): projblk.h's proj_fwd_block
  const T* pWf = nullptr;
  int pnorm = 0;
  T* pout[5] = {};
  T* pinv = nullptr;
  // the heads of x (PostHeads; hd null: none): headsblk.h's heads_fwd_block, the blocks' sums into
  // hes, hqs
  const Heads<T>* hd = nullptr;
  T *hq = nullptr, *hal = nullptr, *hc6 = nullptr, *hw = nullptr;
  double *hes = nullptr, *hqs = nullptr;
};

// atom i's x1 and ev1 rows (into x1r, ev1r), kept where asked
template <typename T>
static inline void edge_in(const PostEdges<T>& g, size_t i, T* x1r, T* ev1r) {
  constexpr int G = F / NE;
  if (g.mode == 1) {
#pragma omp simd
    for (int f = 0; f < F; ++f) x1r[f] = g.xa[i * F + f] + g.xb[i * F + f];
    for (int m = 0; m < M; ++m) ev1r[m] = g.eva[i * M + m] + g.evb[i * M + m];
  } else {
    const T* t0 = g.tab0 + (size_t)g.elem[i] * F;
    const T* pe = g.xa + i * g.ne * NE;
    for (int h = 0; h < NE; ++h) {
      T acc[G];
      for (int k = 0; k < G; ++k) acc[k] = 0;
      for (int e = 0; e < g.ne; ++e) {
        const T c = pe[e * NE + h];
        const T* v = g.v1 + ((size_t)e * NE + h) * G;
#pragma omp simd
        for (int k = 0; k < G; ++k) acc[k] += c * v[k];
      }
#pragma omp simd
      for (int k = 0; k < G; ++k) x1r[h * G + k] = t0[h * G + k] + acc[k];
    }
    std::memcpy(ev1r, g.eva + i * M, sizeof(T) * M);
  }
  if (g.x1k) std::memcpy(g.x1k + i * F, x1r, sizeof(T) * F);
  if (g.ev1k) std::memcpy(g.ev1k + i * M, ev1r, sizeof(T) * M);
}

// sp, upe: null, or where the backward's intermediates go
template <typename T>
static void post_forward(const PostP<T>& p, const PostEdges<T>& g, T* x, T* ev, T* sp, T* upe) {
  constexpr int FP = FEP<T>;
  const cpupin::Plan& pins = cpupin::plan(p.threads);
  cpupin::Steal st(p.n, AB, p.threads);    // (pin.h: the split, then stealing)
  par::run(p.threads, [&](int t, int) {
  cpupin::pin(pins, t);
  const size_t sf = cpupin::stagger_stride<T>((size_t)AB * F);
  const size_t sfp = cpupin::stagger_stride<T>((size_t)AB * FP);
  T* fbuf = cpupin::scratch<T, struct PostFwdBuf>(3 * sf + 2 * sfp);
  auto* xn = reinterpret_cast<T (*)[F]>(fbuf);
  auto* s = reinterpret_cast<T (*)[F]>(fbuf + sf);
  auto* hp = reinterpret_cast<T (*)[F]>(fbuf + 2 * sf);
  auto* feat = reinterpret_cast<T (*)[FP]>(fbuf + 3 * sf);
  auto* up = reinterpret_cast<T (*)[FP]>(fbuf + 3 * sf + sfp);
  auto* pxb = g.pWf ? reinterpret_cast<T (*)[PF]>(cpupin::scratch<T, struct PostProjXb>((size_t)PB * PF)) : nullptr;
  auto* pob = g.pWf ? reinterpret_cast<T (*)[P5]>(cpupin::scratch<T, struct PostProjOb>((size_t)PB * P5)) : nullptr;
  T* hxb = g.hd ? cpupin::scratch<T, struct PostHeadsXb>((size_t)HB * HF) : nullptr;
  T* hpre = g.hd ? cpupin::scratch<T, struct PostHeadsPre>((size_t)HB * g.hd->HP) : nullptr;
  st.claim(t, [&](int blk) {
    alignas(64) T x1r[F];
    T ev1[AB][M], a1[AB][NE], r1c2[AB][NE];
    const int i0 = blk * AB, nb = p.n - i0 < AB ? p.n - i0 : AB;
    const int R = (NB == 2 && sme2::can_dense<T>(F) && sme2::can_dense<T>(FP)) ? nb : ((nb + MR - 1) / MR) * MR;
    cpupin::prefetchw_span(x + (size_t)i0 * F, sizeof(T) * nb * F);          // the outputs' lines (pin.h)
    if (ev) cpupin::prefetchw_span(ev + (size_t)i0 * M, sizeof(T) * nb * M);
    for (int a = 0; a < nb; ++a) {
      edge_in(g, (size_t)(i0 + a), x1r, ev1[a]);
      const T ri = T(1) / std::sqrt(dotf(x1r, x1r) / T(F) + T(1e-6));
#ifdef DENSE_VEC_SIG
      if constexpr (F % W8<T> == 0) {
        for (int f = 0; f < F; f += W8<T>) {
          const PV<T> v = pload(x1r + f) * ri;
          pstore(&xn[a][f], v);
          pstore(&s[a][f], v * psig(v));
        }
      } else
#endif
      {
#pragma omp simd
        for (int f = 0; f < F; ++f) {
          const T v = x1r[f] * ri;
          xn[a][f] = v;
          s[a][f] = v * sigm(v);
        }
      }
    }
    if (nb < R) std::memset(s[nb], 0, sizeof(T) * (R - nb) * F);
    dense<T, F, F, F, F>(s, p.W1, p.b1, hp, nb);
    for (int a = 0; a < nb; ++a) {
      if (sp) {
        T* o = sp + (size_t)(i0 + a) * F;
#ifdef DENSE_VEC_SIG
        if constexpr (F % W8<T> == 0) {
          for (int f = 0; f < F; f += W8<T>) {
            const PV<T> z = pload(&hp[a][f]), gg = psig(z);
            pstore(&s[a][f], z * gg);
            pstore(o + f, gg * (T(1) + z * (T(1) - gg)));
          }
        } else
#endif
        {
#pragma omp simd
          for (int f = 0; f < F; ++f) {
            const T z = hp[a][f], gg = sigm(z);
            s[a][f] = z * gg;
            o[f] = gg * (T(1) + z * (T(1) - gg));
          }
        }
      } else {
#ifdef DENSE_VEC_SIG
        if constexpr (F % W8<T> == 0) {
          for (int f = 0; f < F; f += W8<T>) {
            const PV<T> z = pload(&hp[a][f]);
            pstore(&s[a][f], z * psig(z));
          }
        } else
#endif
        {
#pragma omp simd
          for (int f = 0; f < F; ++f) s[a][f] = hp[a][f] * sigm(hp[a][f]);
        }
      }
    }
    dense<T, F, F, F, FP>(s, p.W2, p.b2, feat, nb);
    for (int a = 0; a < nb; ++a) {
#pragma omp simd
      for (int f = 0; f < F; ++f) feat[a][f] += xn[a][f];
      for (int e = F; e < FP; ++e) feat[a][e] = 0;
      for (int m = 0; m < M; ++m) feat[a][F + p.md[m]] += ev1[a][m] * ev1[a][m];
      for (int e = 0; e < NE; ++e) {
        T al1, fp1, rc2;
        ev_cap_eval(feat[a][F + e], p.r_pre, p.cap_w, al1, fp1, rc2);
        a1[a][e] = al1;
        r1c2[a][e] = rc2;
        feat[a][F + e] = rc2 * p.isn[e];
      }
    }
    if (nb < R) std::memset(feat[nb], 0, sizeof(T) * (R - nb) * FP);
    dense<T, FE, FP, FP, FP>(feat, p.We, p.be, up, nb);
    for (int a = 0; a < nb; ++a) {
      const size_t i = (size_t)(i0 + a);
      if (g.tabx) {
        const T* tx = g.tabx + (size_t)g.elem[i] * F;
        const T lr = g.lr;
#pragma omp simd
        for (int f = 0; f < F; ++f) x[i * F + f] = lr * (feat[a][f] + up[a][f]) + tx[f];
      } else {
#pragma omp simd
        for (int f = 0; f < F; ++f) x[i * F + f] = feat[a][f] + up[a][f];
      }
      if (ev) {
        T geff[NE];
        for (int e = 0; e < NE; ++e) {
          const T gv = T(1) + up[a][F + e];
          T al2, fp2, rc2;
          ev_cap_eval(gv * gv * r1c2[a][e], p.r_post, p.cap_w, al2, fp2, rc2);
          geff[e] = a1[a][e] * gv * al2;
        }
        for (int m = 0; m < M; ++m) ev[i * M + m] = ev1[a][m] * geff[p.md[m]];
      }
      if (upe) std::memcpy(upe + i * NE, &up[a][F], sizeof(T) * NE);
    }
    if (g.pWf) proj_fwd_block(x + (size_t)i0 * F, i0, nb, g.pWf, g.pnorm, g.pout, g.pinv, pxb, pob);
    if (g.hd) heads_fwd_block(*g.hd, i0, nb, hxb, hpre, g.hq, g.hal, g.hc6, g.hw, g.hes[blk], g.hqs[blk]);
  });
  });
}

// The folded backward's edges: the outputs' cotangents (x's, two arrays that add, then times lr
// where x was written as the next layer's input; ev's likewise, or none), and for mode 2 the
// cotangent of pe (g_pe[e, h] = g_x1[h, :] . v1[e, h, :]) in place of x1's.
template <typename T>
struct PostBEdges {
  int mode = 1;
  const T *gxb = nullptr, *geva = nullptr, *gevb = nullptr, *v1 = nullptr;
  bool affine = false;
  T lr = T(1);
  int ne = 0;
  // dE/dx_a from the next layer's projections (ProjPost): projblk.h's proj_bwd_block's inputs
  bool proj = false;
  const T* py[5] = {};
  const T* pg[5] = {};
  const T *pinv = nullptr, *pWb = nullptr;
  int pnorm = 0;
  // dE/dx_a from the heads (HeadsPost; hd null: none): headsblk.h's heads_bwd_block's inputs
  const Heads<T>* hd = nullptr;
  T hge = T(0), hgmean = T(0);
  const T *hgq1 = nullptr, *hgq2 = nullptr, *hgal = nullptr, *hgc6 = nullptr, *hgw = nullptr;
};

template <typename T>
static void post_backward(const PostBP<T>& p, const PostBEdges<T>& g, T* gx1, T* gev1) {
  constexpr int FP = FEP<T>, G = F / NE;
  const cpupin::Plan& pins = cpupin::plan(p.threads);
  cpupin::Steal st(p.n, AB, p.threads);    // (pin.h: the split, then stealing)
  par::run(p.threads, [&](int t, int) {
  cpupin::pin(pins, t);
  const size_t sf = cpupin::stagger_stride<T>((size_t)AB * F);
  const size_t sfp = cpupin::stagger_stride<T>((size_t)AB * FP);
  T* bbuf = cpupin::scratch<T, struct PostBwdBuf>(4 * sf + 2 * sfp);
  auto* gxp = reinterpret_cast<T (*)[F]>(bbuf);
  auto* gx2 = reinterpret_cast<T (*)[F]>(bbuf + sf);
  auto* gh = reinterpret_cast<T (*)[F]>(bbuf + 2 * sf);
  auto* gs = reinterpret_cast<T (*)[F]>(bbuf + 3 * sf);
  auto* gup = reinterpret_cast<T (*)[FP]>(bbuf + 4 * sf);
  auto* gfeat = reinterpret_cast<T (*)[FP]>(bbuf + 4 * sf + sfp);
  auto* pgo = g.proj ? reinterpret_cast<T (*)[P5]>(cpupin::scratch<T, struct PostProjGo>((size_t)PB * P5)) : nullptr;
  T* hxb = g.hd ? cpupin::scratch<T, struct PostHeadsXb>((size_t)HB * HF) : nullptr;
  T* hpre = g.hd ? cpupin::scratch<T, struct PostHeadsPre>((size_t)HB * g.hd->HP) : nullptr;
  st.claim(t, [&](int blk) {
    T ev1[AB][M], gev1b[AB][M], c1_ev[AB][NE];
    const int i0 = blk * AB, nb = p.n - i0 < AB ? p.n - i0 : AB;
    const int R = (NB == 2 && sme2::can_dense<T>(F) && sme2::can_dense<T>(FP)) ? nb : ((nb + MR - 1) / MR) * MR;
    if (g.mode != 2) cpupin::prefetchw_span(gx1 + (size_t)i0 * F, sizeof(T) * nb * F);   // the outputs' lines (pin.h)
    cpupin::prefetchw_span(gev1 + (size_t)i0 * M, sizeof(T) * nb * M);
    if (g.proj) proj_bwd_block(g.py, g.pinv, g.pWb, i0, nb, g.pnorm, g.pg, gxp[0], pgo);
    if (g.hd) heads_bwd_block(*g.hd, i0, nb, g.hge, g.hgq1, g.hgq2, g.hgal, g.hgc6, g.hgw, g.hgmean, hxb, hpre, gxp[0]);
    const bool has_gev = (g.geva != nullptr || g.gevb != nullptr);
    for (int a = 0; a < nb; ++a) {
      const size_t i = (size_t)(i0 + a);
      const T* xa = gxp[a];
      if (g.gxb) {
#pragma omp simd
        for (int f = 0; f < F; ++f) gup[a][f] = xa[f] + g.gxb[i * F + f];
      } else {
        std::memcpy(gup[a], xa, sizeof(T) * F);
      }
      if (g.affine) {
#pragma omp simd
        for (int f = 0; f < F; ++f) gup[a][f] *= g.lr;
      }
      for (int e = F; e < FP; ++e) gup[a][e] = 0;
      T s0[NE] = {}, D[NE] = {}, gm_buf[M];
      for (int m = 0; m < M; ++m) {
        const T v = p.ev1[i * M + m];
        ev1[a][m] = v;
        const int e = p.md[m];
        s0[e] += v * v;
        if (has_gev) {
          const T gm = (g.geva ? g.geva[i * M + m] : T(0)) + (g.gevb ? g.gevb[i * M + m] : T(0));
          gm_buf[m] = gm;
          D[e] += gm * v;
        }
      }
      T a_ev[NE], b0_ev[NE];
      for (int e = 0; e < NE; ++e) {
        T al1, fp1, r1c2;
        const bool c1 = ev_cap_eval(s0[e], p.r_pre, p.cap_w, al1, fp1, r1c2);
        c1_ev[a][e] = T(2) * al1 * fp1;
        if (has_gev) {
          const T gv = T(1) + p.upe[i * NE + e];
          T al2, fp2, r2c2;
          const bool c2 = ev_cap_eval(gv * gv * r1c2, p.r_post, p.cap_w, al2, fp2, r2c2);
          gup[a][F + e] = al1 * fp2 * D[e];
          a_ev[e] = al1 * gv * al2;
          b0_ev[e] = ((c1 || c2) && s0[e] > T(0)) ? (gv * D[e] / s0[e]) * (fp1 * fp2 - al1 * al2) : T(0);
        } else {
          a_ev[e] = T(0);
          b0_ev[e] = T(0);
        }
      }
      if (has_gev) {
        for (int m = 0; m < M; ++m) {
          const int e = p.md[m];
          gev1b[a][m] = gm_buf[m] * a_ev[e] + ev1[a][m] * b0_ev[e];
        }
      } else {
        for (int m = 0; m < M; ++m) gev1b[a][m] = T(0);
      }
    }
    if (nb < R) std::memset(gup[nb], 0, sizeof(T) * (R - nb) * FP);
    dense<T, FE, FP, FP, FP>(gup, p.Wet, nullptr, gfeat, nb);           // g_feat = g_up We^T
    for (int a = 0; a < nb; ++a) {
#pragma omp simd
      for (int f = 0; f < F; ++f) gx2[a][f] = gup[a][f] + gfeat[a][f];
      for (int m = 0; m < M; ++m) {
        const int e = p.md[m];
        gev1b[a][m] += c1_ev[a][e] * ev1[a][m] * p.isn[e] * gfeat[a][F + e];
      }
    }
    if (nb < R) std::memset(gx2[nb], 0, sizeof(T) * (R - nb) * F);
    dense<T, F, F, F, F>(gx2, p.W2t, nullptr, gh, nb);                  // g_h = g_x2 W2^T
    for (int a = 0; a < nb; ++a) {
      const T* gg = p.sp + (size_t)(i0 + a) * F;
#pragma omp simd
      for (int f = 0; f < F; ++f) gh[a][f] *= gg[f];                    // g_hp
    }
    if (nb < R) std::memset(gh[nb], 0, sizeof(T) * (R - nb) * F);
    dense<T, F, F, F, F>(gh, p.W1t, nullptr, gs, nb);                   // g_s = g_hp W1^T
    for (int a = 0; a < nb; ++a) {
      const size_t i = (size_t)(i0 + a);
      const T* xr = p.x1 + i * F;
      const T ri = T(1) / std::sqrt(dotf(xr, xr) / T(F) + T(1e-6));
      alignas(64) T gxn[F], gxr[F];
      T dgx = 0;
#ifdef DENSE_VEC_SIG
      if constexpr (F % W8<T> == 0) {
        constexpr int W = W8<T>;
        PV<T> acc[4] = {};
        for (int f = 0; f < F; f += W) {
          const PV<T> xv = pload(xr + f), v = xv * ri, sg = psig(v);
          const PV<T> gxnv = pload(&gx2[a][f]) + pload(&gs[a][f]) * (sg * (T(1) + v * (T(1) - sg)));
          pstore(gxn + f, gxnv);
          acc[(f / W) & 3] += gxnv * xv;
        }
        const PV<T> ds = (acc[0] + acc[1]) + (acc[2] + acc[3]);
        for (int k = 0; k < W; ++k) dgx += ds[k];
      } else
#endif
      {
#pragma omp simd
        for (int f = 0; f < F; ++f) {
          const T v = xr[f] * ri, sg = sigm(v);
          gxn[f] = gx2[a][f] + gs[a][f] * (sg * (T(1) + v * (T(1) - sg)));
        }
        dgx = dotf(gxn, xr);
      }
      const T c = ri * ri * ri * dgx / T(F);
      T* out = g.mode == 2 ? gxr : gx1 + i * F;
#pragma omp simd
      for (int f = 0; f < F; ++f) out[f] = ri * gxn[f] - c * xr[f];
      if (g.mode == 2) {
        T* gpe = gx1 + i * g.ne * NE;
        for (int e = 0; e < g.ne; ++e)
          for (int h = 0; h < NE; ++h) {
            const T* v = g.v1 + ((size_t)e * NE + h) * G;
            T acc = 0;
#pragma omp simd reduction(+ : acc)
            for (int k = 0; k < G; ++k) acc += gxr[h * G + k] * v[k];
            gpe[e * NE + h] = acc;
          }
      }
      std::memcpy(gev1 + i * M, gev1b[a], sizeof(T) * M);
    }
  });
  });
}

template <ffi::DataType DT>
using PBf = ffi::Buffer<DT>;
template <ffi::DataType DT>
using PRB = ffi::ResultBuffer<DT>;

template <typename T>
static bool packed(size_t got, int K, int N) { return got == (size_t)K * ((N + W8<T> - 1) / W8<T> * W8<T>); }

// Post block with layer li + 1's projections folded in (PostEdges' pWf).
template <ffi::DataType DT>
static ffi::Error PostProjFwdImpl(PBf<DT> xa, PBf<DT> xb, PBf<DT> eva, PBf<DT> evb, PBf<DT> tab0, PBf<DT> v1,
                                  ffi::Buffer<ffi::S32> elem, PBf<DT> tabx, PBf<DT> lr, PBf<DT> W1, PBf<DT> b1,
                                  PBf<DT> W2, PBf<DT> b2, PBf<DT> We, PBf<DT> be, PBf<DT> isn, ffi::Buffer<ffi::S32> md,
                                  PBf<DT> PWf, PRB<DT> x, PRB<DT> ev, PRB<DT> sp, PRB<DT> upe, PRB<DT> x1k,
                                  PRB<DT> ev1k, PRB<DT> q1, PRB<DT> k1, PRB<DT> vv1, PRB<DT> q2, PRB<DT> k2,
                                  PRB<DT> inv, int64_t mode, int64_t norm, int64_t threads,
                                  double ev_cap_pre, double ev_cap_post, double ev_cap_w) {
  using T = ffi::NativeType<DT>;
  const int n = (int)x->dimensions()[0];
  if (!packed<T>(W1.element_count(), F, F) || !packed<T>(We.element_count(), FE, FE)
      || be.element_count() != (size_t)FEP<T> || PWf.element_count() != (size_t)PNH * PG * P5)
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "postproj: the weights are not packed for this build");
  const bool keep = sp->element_count() == (size_t)n * F && upe->element_count() == (size_t)n * NE
                    && x1k->element_count() == (size_t)n * F && ev1k->element_count() == (size_t)n * M;
  PostP<T> p{W1.typed_data(), b1.typed_data(), W2.typed_data(), b2.typed_data(), We.typed_data(),
             be.typed_data(), isn.typed_data(), md.typed_data(), n, cpupin::nthreads(threads),
             (T)ev_cap_pre, (T)ev_cap_post, (T)ev_cap_w};
  PostEdges<T> g;
  g.mode = (int)mode;
  g.xa = xa.typed_data(); g.xb = xb.typed_data(); g.eva = eva.typed_data(); g.evb = evb.typed_data();
  g.tab0 = tab0.typed_data(); g.v1 = v1.typed_data(); g.elem = elem.typed_data();
  g.ne = mode == 2 ? (int)(xa.element_count() / ((size_t)n * NE)) : 0;
  g.tabx = tabx.typed_data();
  g.lr = lr.typed_data()[0];
  if (keep) { g.x1k = x1k->typed_data(); g.ev1k = ev1k->typed_data(); }
  if ((mode != 1 && mode != 2) || tabx.element_count() == 0 || ev->element_count() != (size_t)n * M
      || (mode == 1 && (xb.element_count() != (size_t)n * F || evb.element_count() != (size_t)n * M))
      || (mode == 2 && (g.ne < 1 || v1.element_count() != (size_t)g.ne * F || tab0.element_count() != (size_t)g.ne * F)))
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "postproj: the folded inputs do not fit the mode");
  g.pWf = PWf.typed_data();
  g.pnorm = (int)norm;
  T* outs[5] = {q1->typed_data(), k1->typed_data(), vv1->typed_data(), q2->typed_data(), k2->typed_data()};
  for (int k = 0; k < 5; ++k) g.pout[k] = outs[k];
  g.pinv = norm && inv->element_count() == (size_t)n * 4 * PNH ? inv->typed_data() : nullptr;
  post_forward(p, g, x->typed_data(), ev->typed_data(), keep ? sp->typed_data() : nullptr,
               keep ? upe->typed_data() : nullptr);
  return ffi::Error::Success();
}

// Backward of PostProjFwdImpl: computes dE/dx from projection cotangents per block, then post bwd.
template <ffi::DataType DT>
static ffi::Error ProjPostBwdImpl(PBf<DT> x1k, PBf<DT> ev1k, PBf<DT> sp, PBf<DT> upe, PBf<DT> W1t, PBf<DT> W2t,
                                  PBf<DT> Wet, PBf<DT> isn, ffi::Buffer<ffi::S32> md, PBf<DT> v1, PBf<DT> tabx,
                                  PBf<DT> lr, PBf<DT> y1, PBf<DT> y2, PBf<DT> y4, PBf<DT> y5, PBf<DT> pinv, PBf<DT> PWb,
                                  PBf<DT> g1, PBf<DT> g2, PBf<DT> g3, PBf<DT> g4, PBf<DT> g5, PBf<DT> gxb,
                                  PBf<DT> geva, PBf<DT> gevb, PRB<DT> go1, PRB<DT> gev1, int64_t mode, int64_t norm,
                                  int64_t threads, double ev_cap_pre, double ev_cap_post, double ev_cap_w) {
  using T = ffi::NativeType<DT>;
  const int n = (int)x1k.dimensions()[0];
  if (!packed<T>(W1t.element_count(), F, F) || !packed<T>(Wet.element_count(), FE, FE)
      || sp.element_count() != (size_t)n * F || upe.element_count() != (size_t)n * NE
      || ev1k.element_count() != (size_t)n * M || PWb.element_count() != (size_t)PNH * PG * P5
      || g1.element_count() != (size_t)n * F || (norm && pinv.element_count() != (size_t)n * 4 * PNH))
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "projpost: the weights or the forward's intermediates do not fit");
  PostBP<T> p{x1k.typed_data(), ev1k.typed_data(), sp.typed_data(), upe.typed_data(), W1t.typed_data(),
              W2t.typed_data(), Wet.typed_data(), isn.typed_data(), md.typed_data(), n, cpupin::nthreads(threads),
              (T)ev_cap_pre, (T)ev_cap_post, (T)ev_cap_w};
  PostBEdges<T> g;
  g.mode = (int)mode;
  g.gxb = gxb.element_count() == (size_t)n * F ? gxb.typed_data() : nullptr;
  g.geva = geva.element_count() == (size_t)n * M ? geva.typed_data() : nullptr;
  g.gevb = gevb.element_count() == (size_t)n * M ? gevb.typed_data() : nullptr;
  g.affine = tabx.element_count() != 0;
  g.lr = lr.typed_data()[0];
  g.v1 = v1.typed_data();
  g.ne = mode == 2 ? (int)(go1->element_count() / ((size_t)n * NE)) : 0;
  if (mode == 2 && v1.element_count() != (size_t)g.ne * F)
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "projpost: layer 0's v1 does not fit pe");
  g.proj = true;
  const T* ys[5] = {y1.typed_data(), y2.typed_data(), nullptr, y4.typed_data(), y5.typed_data()};
  const T* gs[5] = {g1.typed_data(), g2.typed_data(), g3.typed_data(), g4.typed_data(), g5.typed_data()};
  for (int k = 0; k < 5; ++k) { g.py[k] = ys[k]; g.pg[k] = gs[k]; }
  g.pinv = pinv.typed_data();
  g.pWb = PWb.typed_data();
  g.pnorm = (int)norm;
  post_backward(p, g, go1->typed_data(), gev1->typed_data());
  return ffi::Error::Success();
}

// Validate and configure output head dimensions for headsblk.h.
template <typename T>
static bool heads_setup(Heads<T>& h, int n, size_t w1, size_t w1t, int64_t he, int64_t hq, int64_t ha, int64_t hc,
                        int threads) {
  h.n = n;
  h.he = (int)he; h.hq = (int)hq; h.ha = (int)ha;
  h.H = (int)(he + hq + ha + hc);
  h.HP = (h.H + W8<T> - 1) / W8<T> * W8<T>;
  h.threads = threads;
  return w1 == (size_t)HF * h.HP && (w1t == 0 || w1t == (size_t)h.HP * HF);
}

// Last layer's post block fused with Tauri output heads (headsblk.h).
template <ffi::DataType DT>
static ffi::Error PostHeadsFwdImpl(PBf<DT> xa, PBf<DT> xb, PBf<DT> eva, PBf<DT> evb, ffi::Buffer<ffi::S32> elem,
                                   PBf<DT> W1, PBf<DT> b1, PBf<DT> W2, PBf<DT> b2, PBf<DT> We, PBf<DT> be,
                                   PBf<DT> isn, ffi::Buffer<ffi::S32> md, PBf<DT> hW1, PBf<DT> hb1, PBf<DT> hw2,
                                   PBf<DT> htab, PBf<DT> hcst, PRB<DT> x, PRB<DT> ev, PRB<DT> sp, PRB<DT> upe,
                                   PRB<DT> x1k, PRB<DT> ev1k, PRB<DT> e2, PRB<DT> q, PRB<DT> al, PRB<DT> c6,
                                   PRB<DT> w, PRB<DT> keep, int64_t he, int64_t hq, int64_t ha, int64_t hc,
                                   int64_t threads, double ev_cap_pre, double ev_cap_post, double ev_cap_w) {
  using T = ffi::NativeType<DT>;
  const int n = (int)x->dimensions()[0];
  if (!packed<T>(W1.element_count(), F, F) || !packed<T>(We.element_count(), FE, FE)
      || be.element_count() != (size_t)FEP<T>)
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "postheads: the weights are not packed for this build");
  if (xb.element_count() != (size_t)n * F || evb.element_count() != (size_t)n * M)
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "postheads: the folded inputs do not fit");
  const bool kp = sp->element_count() == (size_t)n * F && upe->element_count() == (size_t)n * NE
                  && x1k->element_count() == (size_t)n * F && ev1k->element_count() == (size_t)n * M;
  PostP<T> p{W1.typed_data(), b1.typed_data(), W2.typed_data(), b2.typed_data(), We.typed_data(),
             be.typed_data(), isn.typed_data(), md.typed_data(), n, cpupin::nthreads(threads),
             (T)ev_cap_pre, (T)ev_cap_post, (T)ev_cap_w};
  PostEdges<T> g;
  g.mode = 1;
  g.xa = xa.typed_data(); g.xb = xb.typed_data(); g.eva = eva.typed_data(); g.evb = evb.typed_data();
  g.elem = elem.typed_data();
  if (kp) { g.x1k = x1k->typed_data(); g.ev1k = ev1k->typed_data(); }
  Heads<T> h{x->typed_data(), hW1.typed_data(), hb1.typed_data(), hw2.typed_data(), htab.typed_data(),
             hcst.typed_data(), nullptr, elem.typed_data()};
  if (!heads_setup(h, n, hW1.element_count(), 0, he, hq, ha, hc, p.threads))
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "postheads: the heads' weights are not packed for this build");
  if (keep->element_count() == (size_t)n * h.HP) h.keep = keep->typed_data();
  const int nblk = (n + HB - 1) / HB;
  std::vector<double> es(nblk), qs(nblk);
  g.hd = &h;
  g.hq = q->typed_data(); g.hal = al->typed_data(); g.hc6 = c6->typed_data();
  g.hw = w->element_count() == (size_t)n ? w->typed_data() : nullptr;
  g.hes = es.data(); g.hqs = qs.data();
  post_forward(p, g, x->typed_data(), ev->element_count() == (size_t)n * M ? ev->typed_data() : nullptr,
               kp ? sp->typed_data() : nullptr, kp ? upe->typed_data() : nullptr);
  heads_fwd_finish(h, es, qs, q->typed_data(), e2->typed_data());
  return ffi::Error::Success();
}

// Backward of PostHeadsFwdImpl: heads cotangents -> dE/dx -> post backward per block.
template <ffi::DataType DT>
static ffi::Error HeadsPostBwdImpl(PBf<DT> x1k, PBf<DT> ev1k, PBf<DT> sp, PBf<DT> upe, PBf<DT> W1t, PBf<DT> W2t,
                                   PBf<DT> Wet, PBf<DT> isn, ffi::Buffer<ffi::S32> md, ffi::Buffer<ffi::S32> elem,
                                   PBf<DT> hW1, PBf<DT> hb1, PBf<DT> hw2, PBf<DT> htab, PBf<DT> hcst, PBf<DT> hW1t,
                                   PBf<DT> kept, PBf<DT> ge, PBf<DT> gq1, PBf<DT> gq2, PBf<DT> gal, PBf<DT> gc6,
                                   PBf<DT> gw, PRB<DT> go1, PRB<DT> gev1, int64_t he, int64_t hq, int64_t ha,
                                   int64_t hc, int64_t threads,
                                   double ev_cap_pre, double ev_cap_post, double ev_cap_w) {
  using T = ffi::NativeType<DT>;
  const int n = (int)x1k.dimensions()[0];
  if (!packed<T>(W1t.element_count(), F, F) || !packed<T>(Wet.element_count(), FE, FE)
      || sp.element_count() != (size_t)n * F || upe.element_count() != (size_t)n * NE
      || ev1k.element_count() != (size_t)n * M)
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "headspost: the weights or the forward's intermediates do not fit");
  PostBP<T> p{x1k.typed_data(), ev1k.typed_data(), sp.typed_data(), upe.typed_data(), W1t.typed_data(),
              W2t.typed_data(), Wet.typed_data(), isn.typed_data(), md.typed_data(), n, cpupin::nthreads(threads),
              (T)ev_cap_pre, (T)ev_cap_post, (T)ev_cap_w};
  Heads<T> h{nullptr, hW1.typed_data(), hb1.typed_data(), hw2.typed_data(), htab.typed_data(), hcst.typed_data(),
             hW1t.typed_data(), elem.typed_data()};
  if (!heads_setup(h, n, hW1.element_count(), hW1t.element_count(), he, hq, ha, hc, p.threads)
      || kept.element_count() != (size_t)n * h.HP)
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "headspost: the heads' weights or hidden layer do not fit");
  h.kept = kept.typed_data();
  PostBEdges<T> g;
  g.mode = 1;
  g.hd = &h;
  g.hge = ge.typed_data()[0];
  g.hgq1 = gq1.typed_data();
  g.hgq2 = gq2.element_count() == (size_t)n ? gq2.typed_data() : nullptr;
  g.hgal = gal.typed_data(); g.hgc6 = gc6.typed_data();
  g.hgw = gw.element_count() == (size_t)n ? gw.typed_data() : nullptr;
  g.hgmean = heads_gmean(h, g.hgq1, g.hgq2);
  post_backward(p, g, go1->typed_data(), gev1->typed_data());
  return ffi::Error::Success();
}

#define PA_(DT) .Arg<PBf<DT>>()
#define DEFINE_POSTPROJ(SFX, DT)                                                                       \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(PostProjFwd##SFX, PostProjFwdImpl<DT>,                                 \
      ffi::Ffi::Bind() PA_(DT) PA_(DT) PA_(DT) PA_(DT) PA_(DT) PA_(DT) .Arg<ffi::Buffer<ffi::S32>>()   \
          PA_(DT) PA_(DT) PA_(DT) PA_(DT) PA_(DT) PA_(DT) PA_(DT) PA_(DT) PA_(DT)                      \
          .Arg<ffi::Buffer<ffi::S32>>() PA_(DT)                                                        \
          .Ret<PBf<DT>>().Ret<PBf<DT>>().Ret<PBf<DT>>().Ret<PBf<DT>>().Ret<PBf<DT>>().Ret<PBf<DT>>()   \
          .Ret<PBf<DT>>().Ret<PBf<DT>>().Ret<PBf<DT>>().Ret<PBf<DT>>().Ret<PBf<DT>>().Ret<PBf<DT>>()   \
          .Attr<int64_t>("mode").Attr<int64_t>("norm").Attr<int64_t>("threads")                        \
          .Attr<double>("ev_cap_pre").Attr<double>("ev_cap_post").Attr<double>("ev_cap_w"));           \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(ProjPostBwd##SFX, ProjPostBwdImpl<DT>,                                 \
      ffi::Ffi::Bind() PA_(DT) PA_(DT) PA_(DT) PA_(DT) PA_(DT) PA_(DT) PA_(DT) PA_(DT)                 \
          .Arg<ffi::Buffer<ffi::S32>>() PA_(DT) PA_(DT) PA_(DT)                                        \
          PA_(DT) PA_(DT) PA_(DT) PA_(DT) PA_(DT) PA_(DT)                                              \
          PA_(DT) PA_(DT) PA_(DT) PA_(DT) PA_(DT) PA_(DT) PA_(DT) PA_(DT)                              \
          .Ret<PBf<DT>>().Ret<PBf<DT>>().Attr<int64_t>("mode").Attr<int64_t>("norm")                   \
          .Attr<int64_t>("threads")                                                                    \
          .Attr<double>("ev_cap_pre").Attr<double>("ev_cap_post").Attr<double>("ev_cap_w"));
#define DEFINE_POSTHEADS(SFX, DT)                                                                      \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(PostHeadsFwd##SFX, PostHeadsFwdImpl<DT>,                               \
      ffi::Ffi::Bind() PA_(DT) PA_(DT) PA_(DT) PA_(DT) .Arg<ffi::Buffer<ffi::S32>>()                   \
          PA_(DT) PA_(DT) PA_(DT) PA_(DT) PA_(DT) PA_(DT) PA_(DT)                                      \
          .Arg<ffi::Buffer<ffi::S32>>() PA_(DT) PA_(DT) PA_(DT) PA_(DT) PA_(DT)                        \
          .Ret<PBf<DT>>().Ret<PBf<DT>>().Ret<PBf<DT>>().Ret<PBf<DT>>().Ret<PBf<DT>>().Ret<PBf<DT>>()   \
          .Ret<PBf<DT>>().Ret<PBf<DT>>().Ret<PBf<DT>>().Ret<PBf<DT>>().Ret<PBf<DT>>().Ret<PBf<DT>>()   \
          .Attr<int64_t>("he").Attr<int64_t>("hq").Attr<int64_t>("ha").Attr<int64_t>("hc")             \
          .Attr<int64_t>("threads")                                                                    \
          .Attr<double>("ev_cap_pre").Attr<double>("ev_cap_post").Attr<double>("ev_cap_w"));           \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(HeadsPostBwd##SFX, HeadsPostBwdImpl<DT>,                               \
      ffi::Ffi::Bind() PA_(DT) PA_(DT) PA_(DT) PA_(DT) PA_(DT) PA_(DT) PA_(DT) PA_(DT)                 \
          .Arg<ffi::Buffer<ffi::S32>>() .Arg<ffi::Buffer<ffi::S32>>()                                  \
          PA_(DT) PA_(DT) PA_(DT) PA_(DT) PA_(DT) PA_(DT) PA_(DT)                                      \
          PA_(DT) PA_(DT) PA_(DT) PA_(DT) PA_(DT) PA_(DT)                                              \
          .Ret<PBf<DT>>().Ret<PBf<DT>>().Attr<int64_t>("he").Attr<int64_t>("hq")                       \
          .Attr<int64_t>("ha").Attr<int64_t>("hc").Attr<int64_t>("threads")                            \
          .Attr<double>("ev_cap_pre").Attr<double>("ev_cap_post").Attr<double>("ev_cap_w"));
DEFINE_POSTPROJ(F32, ffi::F32)
DEFINE_POSTPROJ(F64, ffi::F64)
DEFINE_POSTHEADS(F32, ffi::F32)
DEFINE_POSTHEADS(F64, ffi::F64)
