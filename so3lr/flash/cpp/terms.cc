// The CPU engine's other per-pair terms as C++ (OpenMP over atoms; see attn.cc for the
// conventions): layer 0 on its element-pair tables, so3lr's short-range repulsion and the long
// range (tabulated electrostatics, the dispersion with its optional PME residual).
//
// Layer 0 sees ev = 0 and x0 per element, so each slot's two scores per head are functions of
// the element pair and rt only: s_c = ce (C_c[pair] + Hermite(P_c[pair], rt)). The forward
// returns pe[i, e, h] = sum over i's partners of element e of s_1, and mev_i[m] = sum s_2[deg m]
// Y_m(u); the backward the cotangents of ce, rt and u (each slot's own: nothing crosses atoms).
//
// The repulsion is a sum over slots of half a pair's energy each, returned with its gradient
// in the same pass (per slot d/dr, its half). The long range finds its own pairs (a cell grid of
// its own, cells half the cutoff wide), each once, and returns the energy with dE/dR,
// dE/d(strain) and per atom dE/dq, dE/dalpha, dE/dC6 (the partners' shares through per-thread
// buffers).
#include "omp_shim.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "cells.h"
#include "pin.h"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

#if !defined(VNH) || !defined(VM)
#error "VNH and VM must be defined"
#endif
constexpr int NH = VNH, M = VM, NY = 24;

#include "ylm.h"                           // the real spherical harmonics (YC, ylm_s, ylm_vjp_s)

// the interval of a table of `nodes` nodes and spacing h that t = r / h is in, and the offset
template <typename T>
static inline int interval(T r, T h, int nodes, T& uu) {
  const T t = r / h;
  const int i0 = floor_clamp(t, 0, nodes - 2);
  uu = t - (T)i0;
  return i0;
}

// so3lr's switching_fn(x, on, off) and its derivative
template <typename T>
static inline void switching(T x, T on, T off, T& f, T& df) {
  const T c = (x - on) / (off - on), pp = T(1) - c;
  const T sa = pp > T(0) ? std::exp(-T(1) / pp) : T(0), sb = c > T(0) ? std::exp(-T(1) / c) : T(0);
  const T da = (pp > T(0) ? -sa / (pp * pp) : T(0)) / (off - on);
  const T db = (c > T(0) ? sb / (c * c) : T(0)) / (off - on);
  const T den = sa + sb;
  const bool ok = den > T(0);
  const T ds = ok ? den : T(1);
  f = ok ? sa / ds : T(0);
  df = ok ? (da * sb - sa * db) / (ds * ds) : T(0);
}

// Quintic polynomial cutoff (1 - x)^3 (1 + 3x + 6x^2) and its scaled derivative
// -30 x^2 (1 - x)^2 * dscale in factored form (no float32 cancellation as x = r / rc -> 1).
template <typename T, bool NEED_CUT = true>
static inline void cutoff_poly(T x, T dscale, T& cut, T& dcut) {
  const T x2 = x * x, y = T(1) - x, y2 = y * y;
  if constexpr (NEED_CUT) cut = (y2 * y) * (T(1) + x * (T(3) + T(6) * x));
  dcut = (-T(30) * x2 * y2) * dscale;
}

// ===================================================================================== //
// layer 0
// ===================================================================================== //
template <typename T>
struct L0 {
  const int32_t *nbr, *elem, *md, *yc;
  const T *ce, *rt, *u, *C1, *P1v, *P1d, *C2, *P2v, *P2d;
  T spacing;
  int n, K, E, nodes, threads;     // E: elements (the tables' pairs E x E)
};

// the two scores' table parts (and d/drt) for a slot of element pair `pair`
template <typename T, bool DERIV>
static inline void l0_tables(const L0<T>& p, int pair, T rt, T* t1, T* t2, T* d1, T* d2) {
  T uu;
  const int i0 = interval(rt, p.spacing, p.nodes, uu);
  const T h = p.spacing, u2 = uu * uu, u3 = u2 * uu;
  const T c0 = T(2) * u3 - T(3) * u2 + T(1), c1 = T(3) * u2 - T(2) * u3;
  const T c2 = h * (u3 - T(2) * u2 + uu), c3 = h * (u3 - u2);
  const T g0 = (T(6) * u2 - T(6) * uu) / h, g1 = -g0, g2 = T(3) * u2 - T(4) * uu + T(1), g3 = T(3) * u2 - T(2) * uu;
  const size_t base = ((size_t)pair * p.nodes + i0) * NH;
  const T *a0 = p.P1v + base, *a1 = a0 + NH, *b0 = p.P1d + base, *b1 = b0 + NH;
  const T *e0 = p.P2v + base, *e1 = e0 + NH, *f0 = p.P2d + base, *f1 = f0 + NH;
  for (int hh = 0; hh < NH; ++hh) {
    t1[hh] = p.C1[pair * NH + hh] + (c0 * a0[hh] + c1 * a1[hh] + c2 * b0[hh] + c3 * b1[hh]);
    t2[hh] = p.C2[pair * NH + hh] + (c0 * e0[hh] + c1 * e1[hh] + c2 * f0[hh] + c3 * f1[hh]);
    if constexpr (DERIV) {
      d1[hh] = g0 * a0[hh] + g1 * a1[hh] + g2 * b0[hh] + g3 * b1[hh];
      d2[hh] = g0 * e0[hh] + g1 * e1[hh] + g2 * f0[hh] + g3 * f1[hh];
    }
  }
}

// Layer 0's atoms in blocks of L0B, claimed as the other per-atom kernels' (pin.h's Steal: the
// attention's split, then stealing). Before, an omp for (dynamic, 16), against which the static split
// alone had made the backward 30-50% slower (12k water on 78 cores 1.05 -> 1.57 ms, 98k on 39 7.9 ->
// 10.9): the cores are not equally fast (pin.h). Each atom's outputs are its own: the same bits
// whoever computes it. 12k water MD steps (T-M float32, 63-64 threads on two sockets), against the
// omp for: l0_fwd 0.53 -> 0.32 ms, l0_bwd 1.02 -> 0.82; 1.5k on 8 cores 0.29 -> 0.27, 0.60 -> 0.57.
constexpr int L0B = 8;

// atom i's pe and mev rows from its slots (l0_forward's, and geo_l0_forward's after the geometry)
template <typename T>
static inline void l0_atom_fwd(const L0<T>& p, const YC<T>& yk, int i, T* pe, T* mev) {
    constexpr int KB = 64;
    T* pei = pe + (size_t)i * p.E * NH;
    for (int t = 0; t < p.E * NH; ++t) pei[t] = 0;
    alignas(64) T ux[KB], uy[KB], uz[KB], w2[NH][KB], Yc[NY][KB];
    T aev[M], t1[NH], t2[NH];
    for (int m = 0; m < M; ++m) aev[m] = 0;
    const int ei = p.elem[i];
    int nb = 0;
    auto flush = [&]() {                  // the ev messages of a block of slots, vectorized over them
      ylm_s_batch<T, KB>(yk, ux, uy, uz, Yc, nb);
      for (int m = 0; m < M; ++m) {
        const T* w = w2[p.md[m]];
        const T* Yr = Yc[p.yc[m]];
        T acc = 0;
#pragma omp simd reduction(+ : acc)
        for (int t = 0; t < nb; ++t) acc += w[t] * Yr[t];
        aev[m] += acc;
      }
      nb = 0;
    };
    for (int k = 0; k < p.K; ++k) {
      const size_t slot = (size_t)i * p.K + k;
      const T c = p.ce[slot];
      if (c == T(0)) continue;
      const int eb = p.elem[p.nbr[slot]];
      l0_tables<T, false>(p, ei * p.E + eb, p.rt[slot], t1, t2, nullptr, nullptr);
      for (int hh = 0; hh < NH; ++hh) pei[eb * NH + hh] += c * t1[hh];
      const T* uv = p.u + 3 * slot;
      ux[nb] = uv[0]; uy[nb] = uv[1]; uz[nb] = uv[2];
      for (int hh = 0; hh < NH; ++hh) w2[hh][nb] = c * t2[hh];
      if (++nb == KB) flush();
    }
    if (nb) flush();
    std::memcpy(mev + (size_t)i * M, aev, sizeof(T) * M);
}

template <typename T>
static void l0_backward(const L0<T>& p, const T* gpe, const T* gmev, T* gce, T* grt, T* gu) {
  const YC<T> yk;
  bool yperm = false;
  if constexpr (M == NY) {
    uint32_t seen = 0;
    bool ok = true;
    for (int m = 0; m < M; ++m) {
      const int y = p.yc[m];
      if (y < 0 || y >= NY || (seen & (1u << y))) { ok = false; break; }
      seen |= (1u << y);
    }
    yperm = ok && seen == ((1u << NY) - 1u);
  }
  const cpupin::Plan& pins = cpupin::plan(p.threads);
  cpupin::Steal st(p.n, L0B, p.threads);      // (as l0_forward's)
  par::run(p.threads, [&](int t, int) {
  cpupin::pin(pins, t);
  st.claim(t, [&](int blk) {
  const int iend = std::min(p.n, (blk + 1) * L0B);
  for (int i = blk * L0B; i < iend; ++i) {
    constexpr int KB = 64;
    alignas(64) T ux[KB], uy[KB], uz[KB], cc[KB], t2c[NH][KB], cs2[NH][KB], g2[NH][KB], Yc[NY][KB], gYc[NY][KB];
    alignas(64) T gx[KB], gy[KB], gz[KB], aa[KB], bb[KB];
    T t1[NH], t2[NH], d1[NH], d2[NH];
    T d2c[NH][KB];
    int slots[KB];
    const int ei = p.elem[i];
    const T *gpei = gpe + (size_t)i * p.E * NH, *gEi = gmev + (size_t)i * M;
    int nb = 0;
    // a block of slots' harmonics part, vectorized over the slots
    auto flush = [&]() {
      ylm_s_batch<T, KB>(yk, ux, uy, uz, Yc, nb);
      for (int hh = 0; hh < NH; ++hh) {
#pragma omp simd
        for (int t = 0; t < nb; ++t) {
          g2[hh][t] = 0;
          cs2[hh][t] = cc[t] * t2c[hh][t];
        }
      }
      if (yperm) {
        for (int m = 0; m < M; ++m) {
          const int e = p.md[m], yc = p.yc[m];
          const T g = gEi[m];
#pragma omp simd
          for (int t = 0; t < nb; ++t) {
            g2[e][t] += g * Yc[yc][t];
            gYc[yc][t] = cs2[e][t] * g;
          }
        }
      } else {
        for (int y = 0; y < NY; ++y)
          for (int t = 0; t < nb; ++t) gYc[y][t] = 0;
        for (int m = 0; m < M; ++m) {
          const int e = p.md[m], yc = p.yc[m];
          const T g = gEi[m];
#pragma omp simd
          for (int t = 0; t < nb; ++t) {
            g2[e][t] += g * Yc[yc][t];
            gYc[yc][t] += cs2[e][t] * g;
          }
        }
      }
      ylm_vjp_s_batch<T, KB>(yk, ux, uy, uz, gYc, gx, gy, gz, nb);
      for (int t = 0; t < nb; ++t) {
        T a = aa[t], b = bb[t];
        for (int hh = 0; hh < NH; ++hh) { a += g2[hh][t] * t2c[hh][t]; b += g2[hh][t] * d2c[hh][t]; }
        const size_t slot = (size_t)slots[t];
        gce[slot] = a;
        grt[slot] = cc[t] * b;
        gu[3 * slot] = gx[t]; gu[3 * slot + 1] = gy[t]; gu[3 * slot + 2] = gz[t];
      }
      nb = 0;
    };
    for (int k = 0; k < p.K; ++k) {
      const size_t slot = (size_t)i * p.K + k;
      const T c = p.ce[slot];
      if (c == T(0)) {
        gce[slot] = 0; grt[slot] = 0; gu[3 * slot] = gu[3 * slot + 1] = gu[3 * slot + 2] = 0;
        continue;
      }
      const int eb = p.elem[p.nbr[slot]];
      l0_tables<T, true>(p, ei * p.E + eb, p.rt[slot], t1, t2, d1, d2);
      // channel 1's share now (its cotangents per element come in gpe); channel 2's in the block
      T a = 0, b = 0;
      for (int hh = 0; hh < NH; ++hh) {
        const T g1 = gpei[eb * NH + hh];
        a += g1 * t1[hh];
        b += g1 * d1[hh];
        t2c[hh][nb] = t2[hh];
        d2c[hh][nb] = d2[hh];
      }
      const T* uv = p.u + 3 * slot;
      slots[nb] = (int)slot; ux[nb] = uv[0]; uy[nb] = uv[1]; uz[nb] = uv[2]; cc[nb] = c; aa[nb] = a; bb[nb] = b;
      if (++nb == KB) flush();
    }
    if (nb) flush();
  }
  });
  });
}

// ===================================================================================== //
// short-range geometry: per slot the cutoff weight ce, the descriptor floor's distance rt, the
// unit vector u and r (0 on empty slots), from the positions; its backward to the positions and
// the box by each atom's own slots and their reverses (no scatter)
// ===================================================================================== //
// gm: cst = [rc, inv_nc, floor width]; rmin [zmax * zmax] (pair lo * zmax + hi, 1-based z)
template <typename PT, typename T>
struct Geo {
  const PT *R, *box;
  const int32_t *nbr, *cnt, *rev, *z;
  const T *rmin, *cst;
  int n, K, zmax, threads;
  bool tilted;                                // the box: a tilted cell's six numbers (cells.h), not three sides
};

template <typename PT, typename T>
struct Slot {
  T u[3], r, inv_r, ce, dce, rt, drt;
  PT img[3];
  bool ok;
};

// slot (i, k) of j: its geometry as cpu._geometry, _cut, _floor (img: the minimum image's shift)
// Precomputed inv_box/inv_rc/inv_rc_nc remove 5 divisions/slot; NEED_CE=false skips ce in geo_backward.
template <bool NEED_CE = true, typename PT, typename T>
static inline Slot<PT, T> slot_geometry(const Geo<PT, T>& p, int i, int j, bool valid,
                                        bool pbc, const PT* inv_box, T inv_rc, T inv_rc_nc) {
  Slot<PT, T> s;
  const T rc = p.cst[0], inv_nc = p.cst[1], W = p.cst[2];
  PT d[3];
  if (p.tilted) {                             // c off by z, b by y, a by x
    for (int a = 0; a < 3; ++a) d[a] = p.R[3 * j + a] - p.R[3 * i + a];
    const PT *L = p.box, xy = p.box[3], xz = p.box[4], yz = p.box[5];
    s.img[2] = std::floor(d[2] * inv_box[2] + PT(0.5));
    d[0] -= xz * s.img[2]; d[1] -= yz * s.img[2]; d[2] -= L[2] * s.img[2];
    s.img[1] = std::floor(d[1] * inv_box[1] + PT(0.5));
    d[0] -= xy * s.img[1]; d[1] -= L[1] * s.img[1];
    s.img[0] = std::floor(d[0] * inv_box[0] + PT(0.5));
    d[0] -= L[0] * s.img[0];
  } else {
    for (int a = 0; a < 3; ++a) {
      d[a] = p.R[3 * j + a] - p.R[3 * i + a];
      s.img[a] = pbc ? std::floor(d[a] * inv_box[a] + PT(0.5)) : PT(0);
      d[a] -= p.box[a] * s.img[a];
    }
  }
  const T dx = (T)d[0], dy = (T)d[1], dz = (T)d[2];
  const T r2 = dx * dx + dy * dy + dz * dz;
  s.ok = valid && r2 > T(0);
  s.r = s.ok ? std::sqrt(r2) : T(2) * rc;
  const T inv = T(1) / s.r;
  s.inv_r = inv;
  s.u[0] = dx * inv; s.u[1] = dy * inv; s.u[2] = dz * inv;
  const bool in = s.ok && s.r < rc;
  if (in) {
    cutoff_poly<T, NEED_CE>(s.r * inv_rc, inv_rc_nc, s.ce, s.dce);
    if constexpr (NEED_CE) s.ce *= inv_nc;
    else s.ce = T(0);
  } else {
    s.ce = T(0);
    s.dce = T(0);
  }
  const int za = p.z[i], zb = p.z[j];
  const int lo = (za < zb ? za : zb) - 1, hi = (za < zb ? zb : za) - 1;
  const T d_off = p.rmin[lo * p.zmax + hi] + W;
  if (s.r >= d_off) {
    s.rt = s.r;
    s.drt = T(1);
  } else {
    const T t = std::exp(-T(2) * std::max((d_off - s.r) / W, T(0)));
    const T th = (T(1) - t) / (T(1) + t);
    s.rt = d_off - W * th;
    s.drt = T(1) - th * th;
  }
  return s;
}

// The geometry's atoms in blocks of GB, claimed as the other per-atom kernels' (pin.h's Steal: the
// attention's split, then stealing; the static split alone before). The box's gradient by block,
// summed in block order (an OpenMP reduction before: the threads' sums in any order). With the
// floor's exp only below the floor (slot_geometry), 12k water MD steps (as layer 0's above): geo_fwd
// 0.60 -> 0.42 ms, geox_bwd 1.02 -> 0.85; 1.5k on 8 cores 0.34 -> 0.30, 0.47 -> 0.39.
constexpr int GB = 8;

// atom i's slots' geometry (geo_forward's, and geo_l0_forward's)
template <typename PT, typename T>
static inline void geo_atom_fwd(const Geo<PT, T>& p, int i, T* ce, T* rt, T* u, T* rr) {
  const bool pbc = p.box[0] > PT(0);
  const PT inv_box[3] = {pbc ? PT(1) / p.box[0] : PT(0), pbc ? PT(1) / p.box[1] : PT(0), pbc ? PT(1) / p.box[2] : PT(0)};
  const T rc = p.cst[0], inv_rc = T(1) / rc, inv_rc_nc = p.cst[1] * inv_rc;
  const int cnt = p.cnt[i];
  const size_t base = (size_t)i * p.K;
  for (int k = 0; k < cnt; ++k) {
    const size_t a = base + k;
    const Slot<PT, T> s = slot_geometry<true>(p, i, p.nbr[a], true, pbc, inv_box, inv_rc, inv_rc_nc);
    ce[a] = s.ce; rt[a] = s.rt; rr[a] = s.ok ? s.r : T(0);
    u[3 * a] = s.u[0]; u[3 * a + 1] = s.u[1]; u[3 * a + 2] = s.u[2];
  }
  const T rt_pad = T(2) * rc;
  for (int k = cnt; k < p.K; ++k) {
    const size_t a = base + k;
    ce[a] = T(0); rt[a] = rt_pad; rr[a] = T(0);
    u[3 * a] = T(0); u[3 * a + 1] = T(0); u[3 * a + 2] = T(0);
  }
}

template <typename PT, typename T>
static void geo_l0_forward(const Geo<PT, T>& p, const L0<T>& q, T* ce, T* rt, T* u, T* rr, T* pe, T* mev) {
  const YC<T> yk;
  const cpupin::Plan& pins = cpupin::plan(p.threads);
  cpupin::Steal st(p.n, GB, p.threads);
  par::run(p.threads, [&](int t, int) {
    cpupin::pin(pins, t);
    st.claim(t, [&](int blk) {
      const int i1 = std::min(p.n, (blk + 1) * GB);
      for (int i = blk * GB; i < i1; ++i) geo_atom_fwd(p, i, ce, rt, u, rr);
      for (int i = blk * GB; i < i1; ++i) l0_atom_fwd(q, yk, i, pe, mev);
    });
  });
}

// dE/dd of a slot from its cotangents (d = R_j - R_i in the slot's frame)
template <typename PT, typename T>
static inline void slot_gd(const Slot<PT, T>& s, T gce, T grt, const T* gu, T grr, T* gd) {
  if (!s.ok) { gd[0] = gd[1] = gd[2] = 0; return; }
  const T gr = gce * s.dce + grt * s.drt + grr;
  const T gdotu = gu[0] * s.u[0] + gu[1] * s.u[1] + gu[2] * s.u[2];
  for (int c = 0; c < 3; ++c) gd[c] = gr * s.u[c] + (gu[c] - gdotu * s.u[c]) * s.inv_r;
}

// a slot's cotangents summed over the consumers' copies (ce, rt, u go to layer 0 and to every
// attention layer; their cotangents arrive apart and add here, not in XLA)
template <typename T>
struct SlotCot {
  static constexpr int MAXC = 8;
  const T *ce[MAXC], *rt[MAXC], *u[MAXC];
  int nc = 0;
  inline void at(size_t a, T& gce, T& grt, T* gu) const {
    gce = ce[0][a]; grt = rt[0][a];
    for (int c = 0; c < 3; ++c) gu[c] = u[0][3 * a + c];
    for (int k = 1; k < nc; ++k) {
      gce += ce[k][a]; grt += rt[k][a];
      for (int c = 0; c < 3; ++c) gu[c] += u[k][3 * a + c];
    }
  }
};

template <typename PT, typename T>
static void geo_backward(const Geo<PT, T>& p, const SlotCot<T>& cot, const T* grr, T* gR, T* gL) {
  const int nblk = (p.n + GB - 1) / GB;
  const int nl = p.tilted ? 6 : 3;            // the box's numbers
  std::vector<double> lsum((size_t)nl * nblk);
  const cpupin::Plan& pins = cpupin::plan(p.threads);
  cpupin::Steal st(p.n, GB, p.threads);
  par::run(p.threads, [&](int t, int) {
  cpupin::pin(pins, t);
  st.claim(t, [&](int blk) {
  double l0 = 0, l1 = 0, l2 = 0, lxy = 0, lxz = 0, lyz = 0;
  const bool pbc = p.box[0] > PT(0);
  const PT inv_box[3] = {pbc ? PT(1) / p.box[0] : PT(0), pbc ? PT(1) / p.box[1] : PT(0), pbc ? PT(1) / p.box[2] : PT(0)};
  const T inv_rc = T(1) / p.cst[0], inv_rc_nc = p.cst[1] * inv_rc;
  const int iend = std::min(p.n, (blk + 1) * GB);
  for (int i = blk * GB; i < iend; ++i) {
    double f[3] = {0, 0, 0};
    for (int k = 0; k < p.cnt[i]; ++k) {
      const size_t a = (size_t)i * p.K + k;
      const int j = p.nbr[a];
      const Slot<PT, T> s = slot_geometry<false>(p, i, j, true, pbc, inv_box, inv_rc, inv_rc_nc);
      T gd[3], gce, grt, gu[3];
      cot.at(a, gce, grt, gu);
      slot_gd(s, gce, grt, gu, grr[a], gd);
      // the box: d = R_j - R_i - (img of its lattice vectors) (each slot once, as its own atom's)
      for (int c = 0; c < 3; ++c) f[c] -= gd[c];
      l0 -= (double)gd[0] * (double)s.img[0];
      l1 -= (double)gd[1] * (double)s.img[1];
      l2 -= (double)gd[2] * (double)s.img[2];
      if (p.tilted) {
        lxy -= (double)gd[0] * (double)s.img[1];
        lxz -= (double)gd[0] * (double)s.img[2];
        lyz -= (double)gd[1] * (double)s.img[2];
      }
      const int r = p.rev[a];
      if (r >= 0) {
        // j's slot of i: its d is -d (its geometry the same; u the opposite way)
        Slot<PT, T> sr = s;
        for (int c = 0; c < 3; ++c) sr.u[c] = -s.u[c];
        T gdr[3], rce, rrt, ru[3];
        cot.at((size_t)r, rce, rrt, ru);
        slot_gd(sr, rce, rrt, ru, grr[r], gdr);
        for (int c = 0; c < 3; ++c) f[c] += gdr[c];
      }
    }
    for (int c = 0; c < 3; ++c) gR[3 * i + c] = (T)f[c];
  }
  const double l[6] = {l0, l1, l2, lxy, lxz, lyz};
  std::copy(l, l + nl, lsum.data() + (size_t)nl * blk);
  });
  });
  double l[6] = {0, 0, 0, 0, 0, 0};
  for (int b = 0; b < nblk; ++b)
    for (int a = 0; a < nl; ++a) l[a] += lsum[(size_t)nl * b + a];
  for (int a = 0; a < nl; ++a) gL[a] = (T)l[a];
}

// ===================================================================================== //
// repulsion (short-range rows) and the long range (long-range rows)
// ===================================================================================== //
// rep: cst = [ke, rc]; tables rep_a, rep_b [zmax * zmax * nk] (pair lo * zmax + hi, 1-based z)
template <typename T>
static T repulsion(const int32_t* nbr, const T* r, const int32_t* z, const T* ra, const T* rb, const T* cst, int n,
                   int K, int zmax, int nk, int threads, T* gr) {
  const T ke = cst[0], rc = cst[1];
  // atoms in blocks of GB claimed as the geometry's (Steal), the energy by block, summed in block order
  const int nblk = (n + GB - 1) / GB;
  std::vector<double> esum(nblk);
  const cpupin::Plan& pins = cpupin::plan(threads);
  cpupin::Steal st(n, GB, threads);
  par::run(threads, [&](int t, int) {
  cpupin::pin(pins, t);
  st.claim(t, [&](int blk) {
  double etot = 0;
  const int iend = std::min(n, (blk + 1) * GB);
  for (int i = blk * GB; i < iend; ++i) {
    double ei = 0;
    for (int k = 0; k < K; ++k) {
      const size_t slot = (size_t)i * K + k;
      const T rr = r[slot];
      gr[slot] = 0;
      if (!(rr > T(0)) || rr >= T(1.5) || rr >= rc) continue;     // the switch is zero from 1.5 A
      const int za = z[i], zb = z[nbr[slot]];
      const int lo = (za < zb ? za : zb) - 1, hi = (za < zb ? zb : za) - 1;
      const T *a = ra + (size_t)(lo * zmax + hi) * nk, *b = rb + (size_t)(lo * zmax + hi) * nk;
      T scr = 0, dscr = 0;
      for (int q = 0; q < nk; ++q) {
        const T ex = a[q] * std::exp(-b[q] * rr);
        scr += ex;
        dscr -= b[q] * ex;
      }
      T sw, dsw;
      switching(rr, T(0), T(1.5), sw, dsw);
      T cut, dcut;
      cutoff_poly(rr / rc, T(1) / rc, cut, dcut);
      const T pref = ke * (T)(za * zb);
      const T e = sw * cut * pref / rr * scr;
      ei += 0.5 * (double)e;
      gr[slot] = T(0.5) * pref * ((dsw * cut + sw * dcut) * scr / rr - sw * cut * scr / (rr * rr) + sw * cut * dscr / rr);
    }
    etot += ei;
  }
  esum[blk] = etot;
  });
  });
  double etot = 0;
  for (int b = 0; b < nblk; ++b) etot += esum[b];
  return (T)etot;
}

// lr: from the positions R (PT: float64, or float32) in the box (three sides, or a tilted cell's six
// numbers, cells.h; box[0] = 0: free space), every pair within rc by its own cell list, the
// minimum image; cst = [rc, phs, ke,
// dstart, gsc, fs, hartree, bohr, r_tab]; flags: 1 electrostatics, 2 dispersion, 4 dispersion PME
// residual, 8 phi past its table in closed form. Returns the energy; dE/dR [n, 3] and dE/d(strain)
// per axis [3] (positions and box scaled together); per atom dE/dq, dE/dalpha, dE/dC6.
template <typename PT, typename T>
struct LR {
  const PT *R, *box;
  const T *q, *al, *c6, *phi_v, *phi_d, *c6lr_v, *c6lr_d, *cst;
  int n, nodes, threads, flags;
  bool tilted;
};

// ---- the long range's pairs a vector of W at a time (GCC/clang vector extensions: the same on
// either compiler, whatever its vectorizer decides) -----------------------------------------
template <typename T> struct LVT;
template <> struct LVT<float> {
  typedef float v __attribute__((vector_size(32)));
  typedef int32_t i __attribute__((vector_size(32)));
  static constexpr int W = 8;
};
template <> struct LVT<double> {
  typedef double v __attribute__((vector_size(32)));
  typedef int64_t i __attribute__((vector_size(32)));
  static constexpr int W = 4;
};
template <typename T> using LV = typename LVT<T>::v;
template <typename T> using LI = typename LVT<T>::i;

template <typename T> static inline LV<T> lsplat(T x) { return LV<T>{} + x; }
template <typename T> static inline LV<T> lsel(LI<T> m, LV<T> a, LV<T> b) {      // m ? a : b, lane-wise
  LI<T> ai, bi;
  __builtin_memcpy(&ai, &a, sizeof(a)); __builtin_memcpy(&bi, &b, sizeof(b));
  const LI<T> r = (ai & m) | (bi & ~m);
  LV<T> o;
  __builtin_memcpy(&o, &r, sizeof(o));
  return o;
}
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define LR_AVX2_SIMD 1
#elif defined(__ARM_NEON)
#include <arm_neon.h>
template <typename T> struct NeonHalf;
template <> struct NeonHalf<float> { using type = float32x4_t; };
template <> struct NeonHalf<double> { using type = float64x2_t; };
template <typename T, typename Fn>
static inline LV<T> halves(LV<T> x, Fn&& op) {
  using H = typename NeonHalf<T>::type;
  H a, b;
  __builtin_memcpy(&a, &x, 16);
  __builtin_memcpy(&b, reinterpret_cast<const char*>(&x) + 16, 16);
  a = op(a);
  b = op(b);
  LV<T> r;
  __builtin_memcpy(&r, &a, 16);
  __builtin_memcpy(reinterpret_cast<char*>(&r) + 16, &b, 16);
  return r;
}
#endif
template <typename T> static inline LV<T> lsqrt(LV<T> x) {
#ifdef LR_AVX2_SIMD
  if constexpr (std::is_same<T, float>::value) {
    __m256 v; __builtin_memcpy(&v, &x, sizeof(v));
    v = _mm256_sqrt_ps(v);
    LV<T> r; __builtin_memcpy(&r, &v, sizeof(r)); return r;
  } else if constexpr (std::is_same<T, double>::value) {
    __m256d v; __builtin_memcpy(&v, &x, sizeof(v));
    v = _mm256_sqrt_pd(v);
    LV<T> r; __builtin_memcpy(&r, &v, sizeof(r)); return r;
  }
#elif defined(__ARM_NEON)
  return halves<T>(x, [](auto v) {
    if constexpr (std::is_same<T, float>::value) return vsqrtq_f32(v);
    else return vsqrtq_f64(v);
  });
#endif
  LV<T> r;
  for (int l = 0; l < LVT<T>::W; ++l) r[l] = std::sqrt(x[l]);
  return r;
}
template <typename T> static inline LV<T> lfloor(LV<T> x) {
#ifdef LR_AVX2_SIMD
  if constexpr (std::is_same<T, float>::value) {
    __m256 v; __builtin_memcpy(&v, &x, sizeof(v));
    v = _mm256_floor_ps(v);
    LV<T> r; __builtin_memcpy(&r, &v, sizeof(r)); return r;
  } else if constexpr (std::is_same<T, double>::value) {
    __m256d v; __builtin_memcpy(&v, &x, sizeof(v));
    v = _mm256_floor_pd(v);
    LV<T> r; __builtin_memcpy(&r, &v, sizeof(r)); return r;
  }
#elif defined(__ARM_NEON)
  return halves<T>(x, [](auto v) {
    if constexpr (std::is_same<T, float>::value) return vrndmq_f32(v);
    else return vrndmq_f64(v);
  });
#endif
  LV<T> r;
  for (int l = 0; l < LVT<T>::W; ++l) r[l] = std::floor(x[l]);
  return r;
}
template <typename T> static inline LV<T> lrcp(LV<T> d) {
#ifdef LR_AVX2_SIMD
  if constexpr (std::is_same<T, float>::value) {
    __m256 v; __builtin_memcpy(&v, &d, sizeof(v));
    __m256 r = _mm256_rcp_ps(v);
    r = _mm256_mul_ps(r, _mm256_fnmadd_ps(v, r, _mm256_set1_ps(2.0f)));
    LV<T> out; __builtin_memcpy(&out, &r, sizeof(out)); return out;
  }
#endif
  return lsplat(T(1)) / d;
}
template <typename T> static inline void lsqrt_ir(LV<T> r2, LV<T>& r, LV<T>& ir) {
#ifdef LR_AVX2_SIMD
  if constexpr (std::is_same<T, float>::value) {
    __m256 x; __builtin_memcpy(&x, &r2, sizeof(x));
    if (__builtin_expect(_mm256_movemask_ps(_mm256_cmp_ps(x, _mm256_set1_ps(1e-30f), _CMP_LT_OQ)) != 0, 0)) {
      __m256 rv = _mm256_sqrt_ps(x);
      __m256 y = _mm256_div_ps(_mm256_set1_ps(1.0f), rv);
      __builtin_memcpy(&r, &rv, sizeof(r));
      __builtin_memcpy(&ir, &y, sizeof(ir));
      return;
    }
    __m256 y = _mm256_rsqrt_ps(x);
    __m256 half_x = _mm256_mul_ps(_mm256_set1_ps(0.5f), x);
    y = _mm256_mul_ps(y, _mm256_fnmadd_ps(half_x, _mm256_mul_ps(y, y), _mm256_set1_ps(1.5f)));
    __m256 rv = _mm256_mul_ps(x, y);
    __builtin_memcpy(&ir, &y, sizeof(ir));
    __builtin_memcpy(&r, &rv, sizeof(r));
    return;
  }
#endif
  r = lsqrt<T>(r2);
  ir = lsplat(T(1)) / r;
}
template <typename T> static inline bool lany(LI<T> m) {
#ifdef LR_AVX2_SIMD
  if constexpr (std::is_same<T, float>::value) {
    __m256 v; __builtin_memcpy(&v, &m, sizeof(v));
    return _mm256_movemask_ps(v) != 0;
  } else if constexpr (std::is_same<T, double>::value) {
    __m256d v; __builtin_memcpy(&v, &m, sizeof(v));
    return _mm256_movemask_pd(v) != 0;
  }
#elif defined(__ARM_NEON)
  uint32x4_t a, b;
  __builtin_memcpy(&a, &m, 16); __builtin_memcpy(&b, reinterpret_cast<const char*>(&m) + 16, 16);
  return vmaxvq_u32(vorrq_u32(a, b)) != 0;
#endif
  for (int l = 0; l < LVT<T>::W; ++l) if (m[l]) return true;
  return false;
}
static inline LV<float> lexp(LV<float> x) {                 // Cephes expf (Estrin eval, as vexp)
  x = lsel<float>(x < -87.0f, lsplat(-87.0f), x);
  x = lsel<float>(x > 88.0f, lsplat(88.0f), x);
  const LV<float> n = lfloor<float>(x * 1.44269504088896341f + 0.5f);
  LV<float> r = x - n * 0.693359375f;
  r = r - n * -2.12194440e-4f;
  const LV<float> r2 = r * r, r4 = r2 * r2;
  const LV<float> p03 = (1.0f + r) + (5.0000001201E-1f + 1.6666665459E-1f * r) * r2;
  const LV<float> p47 = (4.1665795894E-2f + 8.3334519073E-3f * r) + (1.3981999507E-3f + 1.9875691500E-4f * r) * r2;
  const LI<float> bits = (__builtin_convertvector(n, LI<float>) + 127) << 23;
  LV<float> sc;
  __builtin_memcpy(&sc, &bits, sizeof(sc));
  return (p03 + p47 * r4) * sc;
}
// Vectorized IEEE-754 double exp (Estrin deg-13 Cody-Waite + magic exponent shift, max rel err < 5e-16).
static inline LV<double> lexp(LV<double> x) {
  const LV<double> lo = lsplat(-708.0), hi = lsplat(709.0);
  const LV<double> t = lsel<double>(x > hi, hi, lsel<double>(x < lo, lo, x));
  const LV<double> n = lfloor<double>(t * 1.44269504088896340736 + 0.5);
  LV<double> r = t - n * 0.693147180369123816490;
  r = r - n * 1.90821492927058770002e-10;
  const LV<double> r2 = r * r, r4 = r2 * r2, r8 = r4 * r4;
  const LV<double> p03 = (1.0 + r) + (0.5 + (1.0 / 6.0) * r) * r2;
  const LV<double> p47 = ((1.0 / 24.0) + (1.0 / 120.0) * r) + ((1.0 / 720.0) + (1.0 / 5040.0) * r) * r2;
  const LV<double> p8b = ((1.0 / 40320.0) + (1.0 / 362880.0) * r) + ((1.0 / 3628800.0) + (1.0 / 39916800.0) * r) * r2;
  const LV<double> pcd = (1.0 / 479001600.0) + (1.0 / 6227020800.0) * r;
  const LV<double> y = (p03 + p47 * r4) + (p8b + pcd * r4) * r8;
  const LV<double> nm = n + 6755399441056767.0;
  typedef uint64_t LU64 __attribute__((vector_size(32)));
  LU64 bits;
  __builtin_memcpy(&bits, &nm, sizeof(bits));
  bits <<= 52;
  LV<double> sc;
  __builtin_memcpy(&sc, &bits, sizeof(sc));
  return lsel<double>(x < lo, LV<double>{}, y * sc);
}
static inline LV<float> llog(LV<float> x) {                 // Cephes logf, as vlog (x > 0, normal)
  LI<float> bits;
  __builtin_memcpy(&bits, &x, sizeof(x));
  LI<float> e = ((bits >> 23) & 0xff) - 126;
  const LI<float> mb = (bits & 0x007fffff) | 0x3f000000;
  LV<float> m;
  __builtin_memcpy(&m, &mb, sizeof(m));
  const LI<float> small = m < 0.707106781186547524f;          // -1 where true
  e = e + small;
  m = lsel<float>(small, m + m - 1.0f, m - 1.0f);
  const LV<float> z = m * m;
  LV<float> y = lsplat(7.0376836292E-2f);
  y = y * m - 1.1514610310E-1f;
  y = y * m + 1.1676998740E-1f;
  y = y * m - 1.2420140846E-1f;
  y = y * m + 1.4249322787E-1f;
  y = y * m - 1.6668057665E-1f;
  y = y * m + 2.0000714765E-1f;
  y = y * m - 2.4999993993E-1f;
  y = y * m + 3.3333331174E-1f;
  y = y * m * z;
  const LV<float> fe = __builtin_convertvector(e, LV<float>);
  y += -2.12194440e-4f * fe;
  y += -0.5f * z;
  return m + y + 0.693359375f * fe;
}
static inline LV<double> llog(LV<double> x) {
  LV<double> r;
  for (int l = 0; l < 4; ++l) r[l] = std::log(x[l]);
  return r;
}
// Direct IEEE-754 x^(1/7) for normal positive float32 (max 3 ULP over [1e-30, 1e30]):
// replaces lexp(llog(x) / 7) (~40 ops) with exponent div-7 + table lookup + degree-7 poly (~12 ops).
#if defined(LR_AVX2_SIMD) || defined(__ARM_NEON)
typedef float LV4F __attribute__((vector_size(16)));
typedef int32_t LI4 __attribute__((vector_size(16)));
static constexpr float lroot7_p2_tbl[8] = {1.0f, 1.1040895136738123f, 1.2190136542044754f, 1.3459001926323562f,
                                           1.4859942891369484f, 1.6406707120152759f, 1.8114473285278132f, 2.0f};
static inline LV4F lroot7_tbl4(LI4 rem) {
#ifdef LR_AVX2_SIMD
  __m128i rv;
  __builtin_memcpy(&rv, &rem, sizeof(rv));
  const __m128 res = _mm256_castps256_ps128(_mm256_permutevar8x32_ps(_mm256_loadu_ps(lroot7_p2_tbl),
                                                                     _mm256_castsi128_si256(rv)));
  LV4F out;
  __builtin_memcpy(&out, &res, sizeof(out));
  return out;
#else
  const uint8x16x2_t tbl_b = {vld1q_u8(reinterpret_cast<const uint8_t*>(lroot7_p2_tbl)),
                              vld1q_u8(reinterpret_cast<const uint8_t*>(lroot7_p2_tbl + 4))};
  const uint8x16_t byte_off = {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3};
  int32x4_t r;
  __builtin_memcpy(&r, &rem, 16);
  const uint32x4_t b4 = vmulq_u32(vreinterpretq_u32_s32(vshlq_n_s32(r, 2)), vdupq_n_u32(0x01010101u));
  const float32x4_t res = vreinterpretq_f32_u8(vqtbl2q_u8(tbl_b, vaddq_u8(vreinterpretq_u8_u32(b4), byte_off)));
  LV4F out;
  __builtin_memcpy(&out, &res, 16);
  return out;
#endif
}
static inline LV<float> lroot7_tbl(LI<float> rem) {
#ifdef LR_AVX2_SIMD
  __m256i rv;
  __builtin_memcpy(&rv, &rem, sizeof(rv));
  const __m256 res = _mm256_permutevar8x32_ps(_mm256_loadu_ps(lroot7_p2_tbl), rv);
  LV<float> out;
  __builtin_memcpy(&out, &res, sizeof(out));
  return out;
#else
  LI4 a, b;
  __builtin_memcpy(&a, &rem, 16);
  __builtin_memcpy(&b, reinterpret_cast<const char*>(&rem) + 16, 16);
  const LV4F ra = lroot7_tbl4(a), rb = lroot7_tbl4(b);
  LV<float> out;
  __builtin_memcpy(&out, &ra, 16);
  __builtin_memcpy(reinterpret_cast<char*>(&out) + 16, &rb, 16);
  return out;
#endif
}
static inline LV4F lroot7_f4(LV4F x) {
  LI4 bits;
  __builtin_memcpy(&bits, &x, sizeof(bits));
  const LI4 eu = ((bits >> 23) & 0xff) - 1;
  const LI4 qu = (eu * 9363) >> 16;
  const LI4 rem = eu - qu * 7;
  const LI4 sc_bits = (qu - 18 + 127) << 23;
  const LI4 mf_bits = (bits & 0x007fffff) | 0x3f800000;
  LV4F scale, mf;
  __builtin_memcpy(&scale, &sc_bits, sizeof(scale));
  __builtin_memcpy(&mf, &mf_bits, sizeof(mf));
  const LV4F p2r = lroot7_tbl4(rem);
  const LV4F u = mf - 1.5f, u2 = u * u, u4 = u2 * u2;
  const LV4F p03 = (1.0596340894699097f + 1.0091747343540192e-1f * u)
                   + (-2.8835944831371307e-2f + 1.1902211233973503e-2f * u) * u2;
  const LV4F p47 = (-5.620107986032963e-3f + 2.877038437873125e-3f * u)
                   + (-1.857404364272952e-3f + 1.066509517841041e-3f * u) * u2;
  return ((p03 + p47 * u4) * p2r) * scale;
}
#endif
template <typename T>
static inline LV<T> lroot7(LV<T> x) {
#if defined(LR_AVX2_SIMD) || defined(__ARM_NEON)
  if constexpr (std::is_same<T, float>::value) {
    LI<float> bits;
    __builtin_memcpy(&bits, &x, sizeof(bits));
    // eu = e + 126 in [0, 253] for normal positive float32; exact floor(eu / 7) = (eu * 9363) >> 16
    const LI<float> eu = ((bits >> 23) & 0xff) - 1;
    const LI<float> qu = (eu * 9363) >> 16;
    const LI<float> rem = eu - qu * 7;
    const LI<float> sc_bits = (qu - 18 + 127) << 23;
    const LI<float> mf_bits = (bits & 0x007fffff) | 0x3f800000;
    LV<float> scale, mf;
    __builtin_memcpy(&scale, &sc_bits, sizeof(scale));
    __builtin_memcpy(&mf, &mf_bits, sizeof(mf));
    const LV<float> p2r = lroot7_tbl(rem);
    const LV<float> u = mf - 1.5f, u2 = u * u, u4 = u2 * u2;
    const LV<float> p03 = (1.0596340894699097f + 1.0091747343540192e-1f * u)
                          + (-2.8835944831371307e-2f + 1.1902211233973503e-2f * u) * u2;
    const LV<float> p47 = (-5.620107986032963e-3f + 2.877038437873125e-3f * u)
                          + (-1.857404364272952e-3f + 1.066509517841041e-3f * u) * u2;
    return ((p03 + p47 * u4) * p2r) * scale;
  } else {
    // Full float64 precision via 4-lane float32 lroot7 initial guess (~2e-7) + 1 cubic Halley step (< 2e-15).
    if (!lany<double>((x < 1e-25) | (x > 1e25))) {
      const LV4F xf = __builtin_convertvector(x, LV4F);
      const LV<double> y = __builtin_convertvector(lroot7_f4(xf), LV<double>);
      const LV<double> y2 = y * y, y7 = y * y2 * (y2 * y2);
      return y * (3.0 * y7 + 4.0 * x) / (4.0 * y7 + 3.0 * x);
    }
  }
#endif
  return lexp(llog(x) * (T(1) / T(7)));
}
// switching_fn(x, on, off) and its derivative, lane-wise. With sa = exp(-1/(1 - c)) and
// sb = exp(-1/c) (c = (x - on) / (off - on)), f = sa / (sa + sb) = 1 / (1 + e), e = sb / sa =
// exp(1/(1 - c) - 1/c), and f' = -f (1 - f) (1/(1 - c)^2 + 1/c^2) / (off - on), 1 - f = e f:
// one exp and one division for both reciprocals (e's argument capped: f is then 0 to rounding)
template <typename T>
static inline void lswitch(LV<T> x, T on, T off, LV<T>& f, LV<T>& df) {
  const LI<T> pb = x > on;
  if (!lany<T>(pb)) { f = lsplat(T(1)); df = LV<T>{}; return; }
  const T inv = T(1) / (off - on);
  const LV<T> c = (x - on) * inv, pp = T(1) - c;
  const LI<T> pa = pp > T(0);
  if (!lany<T>(pa)) { f = LV<T>{}; df = LV<T>{}; return; }
  const LV<T> one = lsplat(T(1)), zero = LV<T>{};
  const LV<T> ppa = lsel<T>(pa, pp, one), cb = lsel<T>(pb, c, one);
  const LV<T> ipc = lrcp<T>(ppa * cb), ipp = cb * ipc, icb = ppa * ipc;
  const T cap = sizeof(T) == 4 ? T(80) : T(700);
  const LV<T> arg = ipp - icb;
  const LV<T> e = lexp(lsel<T>(arg > cap, lsplat(cap), arg)), fm = lrcp<T>(one + e);
  const LV<T> dfm = -inv * fm * (e * fm) * (ipp * ipp + icb * icb);
  f = lsel<T>(pb, lsel<T>(pa, fm, zero), one);
  df = lsel<T>(pa & pb, dfm, zero);
}

// ---- the long range's pairs: a cell grid of its own ----------------------------------------
// Atoms sorted by cell and their positions in that order (wrapped into the box on the periodic
// axes of several cells). A cell is at least rc / k wide along an axis and an atom's partners
// are within k cells of its own (k = LR_REACH, or less where the box has fewer than 2k + 1 such
// cells; a periodic axis of one cell takes the minimum image per pair, as the reference does).
// Each pair once: half of an atom's own cell (the next (c - 1) / 2 atoms after it, cyclically,
// and in a cell of even c the one c / 2 on from the first half's atoms: every atom the same
// share) and the atoms of the half shell of cells around it (the offsets after (0, 0, 0) in z,
// y, x order; a cell across a periodic edge shifted by the box), offsets whose cells are rc
// apart or more skipped. Candidates are tested LW at a time (the displacement in the positions'
// precision, r^2 in the model's, as before). A tilted cell's grid runs along its lattice vectors
// (cells.h: slices between its faces); an axis's cells are found in fractional coordinates, which
// the images along the other two do not change, so either kind of axis goes with any other.
#ifndef LR_REACH
#define LR_REACH 2
#endif
constexpr int LW = 8;

// An array the calling thread keeps between calls: mmap'd, grown only, never initialised (its
// pages placed where first written: each thread's partner buffer on its socket, and the same pages
// every call), for the long range's per-call arrays (LrBuf's too: the grid is kept with them).
// Before, they were malloc'd each call and freed (the team's partner buffers deliberately not kept:
// every thread that starts teams keeps its own set); the shape and the allocations took 0.04 ms of
// the call on 32 + 32 cores at 12k, now 0.006. Not malloc'd: kept heap blocks split XLA's freed
// scratch, and the heap then grows by most of a scratch (pin.h's MmapAlloc; with the grid's
// arrays on the heap, 12 GiB RSS against 6.8 at 98k on 32 + 32 cores in one of two runs). One set
// per thread that calls the kernel: on the kernel
// server one; called directly (small systems: under 4096 atoms) one per XLA thread that runs it,
// at ~50 bytes an atom a team thread (only the pages written: a run's window). (A fresh mmap each
// call would fault every page in again: 4.5 ms at 12k on 64 threads.)
template <typename X>
struct LrBuf {                                // an array left uninitialised (cpupin::KeptBuf: grown only)
  cpupin::KeptBuf k;
  X* p = nullptr;
  size_t size = 0;
  void alloc(size_t n) { if (n > size) { p = k.get<X>(n); size = n; } }
  X* get() const { return p; }
  X* data() const { return p; }
  X& operator[](size_t i) const { return p[i]; }
};

template <typename PT>
struct LrGrid {
  int n = 0, nc[3] = {1, 1, 1}, k[3] = {0, 0, 0}, ncell = 1;
  bool pbc = false, mi = false;               // mi: an axis by the minimum image
  bool tilted = false;
  PT L[3] = {0, 0, 0}, iL[3] = {0, 0, 0};     // the box; 1 / L on the minimum-image axes (else 0)
  PT xy = 0, xz = 0, yz = 0;                  // a tilted cell's tilts
  double lo[3] = {0, 0, 0}, ext[3] = {1, 1, 1}, cs[3] = {1, 1, 1};   // cs: cells per unit length
  cpupin::tvector<int> start;                 // each cell's first slot
  LrBuf<int> order, cell, cof;                // order: the atom at each slot; cell: each slot's
  LrBuf<PT> xbuf, pos;                        // positions by slot (staggered SoA); by atom
  PT* x[3] = {nullptr, nullptr, nullptr};     // per-axis slot pointers into xbuf (LW zeros past end)
  cpupin::tvector<int> offs;                  // the half shell: (x, y, z) offset triples

  // the cells, the reach and the half shell (one thread)
  void shape(const PT* R, int n_, const PT* box, bool tilt, double rc) {
    n = n_;
    pbc = box != nullptr && box[0] > PT(0);
    tilted = pbc && tilt;
    double w[3], across[3];                   // a cell's width; the box's, between its faces
    for (int a = 0; a < 3; ++a) {
      if (pbc) {
        lo[a] = 0.0; ext[a] = (double)box[a]; L[a] = box[a];
      } else {
        double mn = n ? (double)R[a] : 0.0, mx = mn;
        for (int i = 1; i < n; ++i) { mn = std::min(mn, (double)R[3 * i + a]); mx = std::max(mx, (double)R[3 * i + a]); }
        lo[a] = mn; ext[a] = std::max(mx - mn, 1e-9);
      }
      across[a] = ext[a];
    }
    if (tilted) {
      tilted_widths(box, across);
      xy = box[3]; xz = box[4]; yz = box[5];
    }
    // cells per axis: rc / k wide (a hair more: rounding never makes them narrower), at most
    // max(4096, 8n) of them (else k = 1, then fewer)
    const double rce = rc * (1.0 + 1e-9), limit = std::max(4096.0, 8.0 * n);
    for (int reach = LR_REACH; reach >= 1; --reach) {
      double total = 1.0;
      for (int a = 0; a < 3; ++a) {
        k[a] = 0; nc[a] = 1;
        for (int kk = reach; kk >= 1 && k[a] == 0; --kk) {
          const double v = std::floor(across[a] * kk / rce);
          if (!pbc || v >= 2 * kk + 1) { k[a] = kk; nc[a] = floor_clamp(v, 1, 1024); }
        }
        total *= nc[a];
      }
      if (total <= limit) break;
      if (reach == 1) {
        const int cap = std::max(3, (int)std::cbrt(limit));
        for (int a = 0; a < 3; ++a) nc[a] = std::min(nc[a], cap);
      }
    }
    mi = false;
    for (int a = 0; a < 3; ++a) {
      w[a] = across[a] / nc[a];
      cs[a] = nc[a] / ext[a];
      const bool by_image = pbc && k[a] == 0;
      iL[a] = by_image ? PT(1) / L[a] : PT(0);
      mi |= by_image;
      if (!pbc) k[a] = std::min(k[a], nc[a] - 1);
    }
    ncell = nc[0] * nc[1] * nc[2];
    start.assign(ncell + 1, 0);
    order.alloc(n); cell.alloc(n); cof.alloc(n); pos.alloc((size_t)3 * n);
    const size_t x_stride = cpupin::stagger_stride<PT>((size_t)n + LW);
    xbuf.alloc(3 * x_stride);
    for (int a = 0; a < 3; ++a) {
      x[a] = xbuf.get() + (size_t)a * x_stride;
      for (int l = 0; l < LW; ++l) x[a][n + l] = PT(0);
    }
    // the half shell, without the offsets whose cells are at least rc apart
    offs.clear();
    const double rc2 = rc * rc * (1.0 + 1e-6);
    for (int oz = -k[2]; oz <= k[2]; ++oz)
      for (int oy = -k[1]; oy <= k[1]; ++oy)
        for (int ox = -k[0]; ox <= k[0]; ++ox) {
          if (oz < 0 || (oz == 0 && (oy < 0 || (oy == 0 && ox <= 0)))) continue;
          const int o[3] = {ox, oy, oz};
          double g2 = 0.0;
          for (int a = 0; a < 3; ++a) {
            const double gap = std::max(std::abs(o[a]) - 1, 0) * w[a];
            // (between a tilted cell's slices the gaps are not at right angles: the largest)
            g2 = tilted ? std::max(g2, gap * gap) : g2 + gap * gap;
          }
          if (g2 > rc2) continue;
          offs.push_back(ox); offs.push_back(oy); offs.push_back(oz);
        }
  }

  // atom i's cell and position (wrapped on the periodic axes of several cells: any position
  // within its cell's rounding of it serves, the displacements are of the stored positions)
  void bin(const PT* R, int i) {
    int c[3];
    if (tilted) {
      const double r[3] = {(double)R[3 * i], (double)R[3 * i + 1], (double)R[3 * i + 2]};
      const double H[6] = {(double)L[0], (double)L[1], (double)L[2], (double)xy, (double)xz, (double)yz};
      double f[3], off[3];
      tilted_fractional(r, H, f, off);
      for (int a = 0; a < 3; ++a) {
        c[a] = floor_clamp(f[a] * nc[a], 0, nc[a] - 1);
        if (k[a] == 0) off[a] = 0.0;
      }
      PT* q = pos.get() + 3 * (size_t)i;
      q[0] = (PT)(r[0] - off[0] * H[0] - off[1] * H[3] - off[2] * H[4]);
      q[1] = (PT)(r[1] - off[1] * H[1] - off[2] * H[5]);
      q[2] = (PT)(r[2] - off[2] * H[2]);
      cof[i] = (c[2] * nc[1] + c[1]) * nc[0] + c[0];
      return;
    }
    for (int a = 0; a < 3; ++a) {
      PT v = R[3 * i + a];
      double u;
      if (pbc) {
        const double vd = (double)v, Ld = (double)L[a];
        double wd = vd - Ld * std::floor(vd / Ld);
        if (wd < 0.0) wd += Ld;
        if (wd >= Ld) wd -= Ld;
        PT vw = (PT)wd;
        if (vw >= L[a]) vw -= L[a];
        if (k[a] > 0) v = vw;
        u = (double)vw;
      } else {
        u = (double)v - lo[a];
      }
      c[a] = floor_clamp(u * cs[a], 0, nc[a] - 1);
      pos[3 * (size_t)i + a] = v;
    }
    cof[i] = (c[2] * nc[1] + c[1]) * nc[0] + c[0];
  }

  // the atoms by cell, stable (one thread)
  void sort() {
    for (int i = 0; i < n; ++i) ++start[cof[i] + 1];
    for (int c = 0; c < ncell; ++c) start[c + 1] += start[c];
    std::vector<int> fill(start.begin(), start.end() - 1);
    for (int i = 0; i < n; ++i) order[fill[cof[i]]++] = i;
  }

  // slot s's position and cell; any thread
  void place(int s) {
    const int i = order[s];
    cell[s] = cof[i];
    for (int a = 0; a < 3; ++a) x[a][s] = pos[3 * (size_t)i + a];
  }
};

// a slot's partners: their slots and per partner x, y, z (the displacement, model precision),
// r^2, q, alpha, C6, sqrt(C6), 1 / (2 sqrt(C6)) (0 where C6 is 0); the row's last partner
// copied W times past its end (a block's lanes past the row are copies, masked out)
constexpr int LRV = 9;
template <typename T>
struct LrHits {
  // Single mmap-backed buffer with odd-128B staggered stride between arrays so J and V[0..LRV-1]
  // never collide on the same L1D cache set (prevents 10-way thrashing on 8-way 4 KiB / 16 KiB caches).
  cpupin::KeptBuf buf;
  int* jp = nullptr;
  T* vp[LRV] = {};
  int cap = 0;
  __attribute__((noinline)) void grow(int need) {
    cap = (2 * need + 63) & ~63;
    const size_t t_stride = cpupin::stagger_stride<T>((size_t)cap);
    const size_t j_off = cpupin::stagger_stride<int>((size_t)cap) * sizeof(int);
    char* base = buf.get<char>(j_off + (size_t)LRV * t_stride * sizeof(T));
    jp = reinterpret_cast<int*>(base);
    T* tbase = reinterpret_cast<T*>(base + j_off);
    for (int k = 0; k < LRV; ++k) vp[k] = tbase + (size_t)k * t_stride;
  }
  void ensure(int need) {
    if (__builtin_expect(cap < need, 0)) grow(need);
  }
};

template <typename T> struct LrInt;
template <> struct LrInt<float> { typedef int32_t t; };
template <> struct LrInt<double> { typedef int64_t t; };

// LW candidates from slot s: their displacements from (xi, yi, zi) (the positions' precision,
// then the model's; the minimum image on the grid's axes that take it) and r^2 into o (x, y, z,
// r^2 by LW); the lanes within rc as bits
template <typename PT, typename T>
static inline unsigned lr_test(const LrGrid<PT>& g, int s, PT xi, PT yi, PT zi, T rc2, T* o) {
  unsigned bits = 0;
  for (int l = 0; l < LW; ++l) {
    PT d[3] = {g.x[0][s + l] - xi, g.x[1][s + l] - yi, g.x[2][s + l] - zi};
    if (g.mi)
      for (int a = 0; a < 3; ++a) d[a] -= g.L[a] * std::floor(d[a] * g.iL[a] + PT(0.5));
    const T tx = (T)d[0], ty = (T)d[1], tz = (T)d[2];
    const T r2 = tx * tx + ty * ty + tz * tz;
    o[l] = tx; o[LW + l] = ty; o[2 * LW + l] = tz; o[3 * LW + l] = r2;
    bits |= (unsigned)(r2 < rc2 && r2 > T(0)) << l;
  }
  return bits;
}

// lr_test in a tilted cell with an axis by the minimum image (cells.h's: c off by z, b by y, a by x;
// iL = 0 on the axes of several cells takes nothing off there): plain loops of LW, which the
// compiler turns into vectors on any CPU
template <typename PT, typename T>
static inline unsigned lr_test_tilted(const LrGrid<PT>& g, int s, PT xi, PT yi, PT zi, T rc2, T* o) {
  const PT *X = g.x[0] + s, *Y = g.x[1] + s, *Z = g.x[2] + s;
  const PT L0 = g.L[0], L1 = g.L[1], L2 = g.L[2], i0 = g.iL[0], i1 = g.iL[1], i2 = g.iL[2];
  const PT xy = g.xy, xz = g.xz, yz = g.yz, half = PT(0.5);
  alignas(64) PT x[LW], y[LW], z[LW];
  for (int l = 0; l < LW; ++l) {
    const PT dz = Z[l] - zi, kc = std::floor(dz * i2 + half);
    const PT dy = Y[l] - yi - kc * yz, kb = std::floor(dy * i1 + half);
    const PT dx = X[l] - xi - kc * xz - kb * xy;
    x[l] = dx - L0 * std::floor(dx * i0 + half);
    y[l] = dy - kb * L1;
    z[l] = dz - kc * L2;
  }
  for (int l = 0; l < LW; ++l) {
    const T tx = (T)x[l], ty = (T)y[l], tz = (T)z[l];
    o[l] = tx; o[LW + l] = ty; o[2 * LW + l] = tz; o[3 * LW + l] = tx * tx + ty * ty + tz * tz;
  }
  unsigned bits = 0;
  for (int l = 0; l < LW; ++l) bits |= (unsigned)(o[3 * LW + l] < rc2 && o[3 * LW + l] > T(0)) << l;
  return bits;
}

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define LR_AVX2 1
static inline __m256d lr_image(__m256d d, double L, double iL) {
  const __m256d k = _mm256_floor_pd(_mm256_add_pd(_mm256_mul_pd(d, _mm256_set1_pd(iL)), _mm256_set1_pd(0.5)));
  return _mm256_sub_pd(d, _mm256_mul_pd(_mm256_set1_pd(L), k));
}
static inline __m256 lr_image(__m256 d, float L, float iL) {
  const __m256 k = _mm256_floor_ps(_mm256_add_ps(_mm256_mul_ps(d, _mm256_set1_ps(iL)), _mm256_set1_ps(0.5f)));
  return _mm256_sub_ps(d, _mm256_mul_ps(_mm256_set1_ps(L), k));
}
// float64 positions, float32 model: each axis two halves of 4, converted
static inline unsigned lr_test(const LrGrid<double>& g, int s, double xi, double yi, double zi, float rc2, float* o) {
  const double c[3] = {xi, yi, zi};
  __m256 t[3];
  for (int a = 0; a < 3; ++a) {
    const double* P = g.x[a] + s;
    const __m256d ca = _mm256_set1_pd(c[a]);
    __m256d lo = _mm256_sub_pd(_mm256_loadu_pd(P), ca), hi = _mm256_sub_pd(_mm256_loadu_pd(P + 4), ca);
    if (g.mi) { lo = lr_image(lo, g.L[a], g.iL[a]); hi = lr_image(hi, g.L[a], g.iL[a]); }
    t[a] = _mm256_set_m128(_mm256_cvtpd_ps(hi), _mm256_cvtpd_ps(lo));
  }
  const __m256 r2 = _mm256_fmadd_ps(t[2], t[2], _mm256_fmadd_ps(t[0], t[0], _mm256_mul_ps(t[1], t[1])));
  _mm256_store_ps(o, t[0]); _mm256_store_ps(o + 8, t[1]); _mm256_store_ps(o + 16, t[2]); _mm256_store_ps(o + 24, r2);
  const __m256 ok = _mm256_and_ps(_mm256_cmp_ps(r2, _mm256_set1_ps(rc2), _CMP_LT_OQ),
                                  _mm256_cmp_ps(r2, _mm256_setzero_ps(), _CMP_GT_OQ));
  return (unsigned)_mm256_movemask_ps(ok);
}
// float64 throughout: two halves of 4
static inline unsigned lr_test(const LrGrid<double>& g, int s, double xi, double yi, double zi, double rc2, double* o) {
  const double c[3] = {xi, yi, zi};
  unsigned bits = 0;
  for (int h = 0; h < 2; ++h) {
    __m256d t[3];
    for (int a = 0; a < 3; ++a) {
      t[a] = _mm256_sub_pd(_mm256_loadu_pd(g.x[a] + s + 4 * h), _mm256_set1_pd(c[a]));
      if (g.mi) t[a] = lr_image(t[a], g.L[a], g.iL[a]);
    }
    const __m256d r2 = _mm256_fmadd_pd(t[2], t[2], _mm256_fmadd_pd(t[0], t[0], _mm256_mul_pd(t[1], t[1])));
    _mm256_store_pd(o + 4 * h, t[0]); _mm256_store_pd(o + 8 + 4 * h, t[1]); _mm256_store_pd(o + 16 + 4 * h, t[2]);
    _mm256_store_pd(o + 24 + 4 * h, r2);
    const __m256d ok = _mm256_and_pd(_mm256_cmp_pd(r2, _mm256_set1_pd(rc2), _CMP_LT_OQ),
                                     _mm256_cmp_pd(r2, _mm256_setzero_pd(), _CMP_GT_OQ));
    bits |= (unsigned)_mm256_movemask_pd(ok) << (4 * h);
  }
  return bits;
}
// float32 throughout
static inline unsigned lr_test(const LrGrid<float>& g, int s, float xi, float yi, float zi, float rc2, float* o) {
  const float c[3] = {xi, yi, zi};
  __m256 t[3];
  for (int a = 0; a < 3; ++a) {
    t[a] = _mm256_sub_ps(_mm256_loadu_ps(g.x[a] + s), _mm256_set1_ps(c[a]));
    if (g.mi) t[a] = lr_image(t[a], g.L[a], g.iL[a]);
  }
  const __m256 r2 = _mm256_fmadd_ps(t[2], t[2], _mm256_fmadd_ps(t[0], t[0], _mm256_mul_ps(t[1], t[1])));
  _mm256_store_ps(o, t[0]); _mm256_store_ps(o + 8, t[1]); _mm256_store_ps(o + 16, t[2]); _mm256_store_ps(o + 24, r2);
  const __m256 ok = _mm256_and_ps(_mm256_cmp_ps(r2, _mm256_set1_ps(rc2), _CMP_LT_OQ),
                                  _mm256_cmp_ps(r2, _mm256_setzero_ps(), _CMP_GT_OQ));
  return (unsigned)_mm256_movemask_ps(ok);
}
#elif defined(__ARM_NEON)
static inline float64x2_t lr_image_d(float64x2_t d, double L, double iL) {
  const float64x2_t k = vrndmq_f64(vfmaq_f64(vdupq_n_f64(0.5), d, vdupq_n_f64(iL)));
  return vfmsq_f64(d, vdupq_n_f64(L), k);
}
static inline float32x4_t lr_image_f(float32x4_t d, float L, float iL) {
  const float32x4_t k = vrndmq_f32(vfmaq_f32(vdupq_n_f32(0.5f), d, vdupq_n_f32(iL)));
  return vfmsq_f32(d, vdupq_n_f32(L), k);
}
template <bool MI>
static inline float32x4_t lr_disp4_p(const double* P, double c, [[maybe_unused]] double L, [[maybe_unused]] double iL) {
  const float64x2_t ca = vdupq_n_f64(c);
  float64x2_t lo = vsubq_f64(vld1q_f64(P), ca), hi = vsubq_f64(vld1q_f64(P + 2), ca);
  if constexpr (MI) { lo = lr_image_d(lo, L, iL); hi = lr_image_d(hi, L, iL); }
  return vcombine_f32(vcvt_f32_f64(lo), vcvt_f32_f64(hi));
}
template <bool MI>
static inline float32x4_t lr_disp4_p(const float* P, float c, [[maybe_unused]] float L, [[maybe_unused]] float iL) {
  float32x4_t t = vsubq_f32(vld1q_f32(P), vdupq_n_f32(c));
  if constexpr (MI) t = lr_image_f(t, L, iL);
  return t;
}
#endif

// the slots [s0, s1) within rc of (xi, yi, zi) (the cell's shift already in it) appended to J, V
// from m, with their per-slot values (by: NBY arrays by slot); the new count (caller pre-ensured
// cap). TILT: by lr_test_tilted (every CPU's way there), else lr_test
template <int NBY, bool TILT, typename PT, typename T>
static inline int lr_filter_any(const LrGrid<PT>& g, const T* const* by, int s0, int s1, PT xi, PT yi, PT zi, T rc2,
                                int* __restrict__ J, T* const* __restrict__ V, int m) {
  alignas(64) T o[4 * LW];
  for (int s = s0; s < s1; s += LW) {
    unsigned bits = TILT ? lr_test_tilted(g, s, xi, yi, zi, rc2, o) : lr_test(g, s, xi, yi, zi, rc2, o);
    if (s1 - s < LW) bits &= (1u << (s1 - s)) - 1u;
    while (bits) {
      const int l = __builtin_ctz(bits);
      bits &= bits - 1;
      J[m] = s + l;
      V[0][m] = o[l]; V[1][m] = o[LW + l]; V[2][m] = o[2 * LW + l]; V[3][m] = o[3 * LW + l];
      for (int k = 0; k < NBY; ++k) V[4 + k][m] = by[k][s + l];
      ++m;
    }
  }
  return m;
}
template <int NBY, typename PT, typename T>
static inline int lr_filter(const LrGrid<PT>& g, const T* const* by, int s0, int s1, PT xi, PT yi, PT zi, T rc2,
                            int* __restrict__ J, T* const* __restrict__ V, int m) {
  return lr_filter_any<NBY, false>(g, by, s0, s1, xi, yi, zi, rc2, J, V, m);
}

#ifdef LR_AVX2
// the lanes of each 8-bit mask, in order, first: a test's hits packed to the front of a vector
struct LrPack {
  alignas(32) int32_t idx[256][8];
  LrPack() {
    for (int b = 0; b < 256; ++b) {
      int k = 0;
      for (int l = 0; l < 8; ++l)
        if (b >> l & 1) idx[b][k++] = l;
      for (; k < 8; ++k) idx[b][k] = 0;
    }
  }
};
static const LrPack lr_pack;

// the float32 model's filter: each test's hits packed (one permutation) and stored 8 lanes at a
// time, the count advanced by their number; no branch per hit
template <int NBY, typename PT>
static inline int lr_filter(const LrGrid<PT>& g, const float* const* by, int s0, int s1, PT xi, PT yi, PT zi,
                            float rc2, int* __restrict__ J, float* const* __restrict__ V, int m) {
  alignas(32) float o[4 * LW];
  const __m256i lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  for (int s = s0; s < s1; s += LW) {
    unsigned bits = lr_test(g, s, xi, yi, zi, rc2, o);
    if (s1 - s < LW) bits &= (1u << (s1 - s)) - 1u;
    if (!bits) continue;
    const __m256i idx = _mm256_load_si256((const __m256i*)lr_pack.idx[bits]);
    _mm256_storeu_si256((__m256i*)(J + m), _mm256_permutevar8x32_epi32(_mm256_add_epi32(lane, _mm256_set1_epi32(s)), idx));
    for (int k = 0; k < 4; ++k) _mm256_storeu_ps(V[k] + m, _mm256_permutevar8x32_ps(_mm256_load_ps(o + 8 * k), idx));
    for (int k = 0; k < NBY; ++k)
      _mm256_storeu_ps(V[4 + k] + m, _mm256_permutevar8x32_ps(_mm256_loadu_ps(by[k] + s), idx));
    m += __builtin_popcount(bits);
  }
  return m;
}
#elif defined(__ARM_NEON)
struct LrPack4 {
  alignas(16) uint8_t m[16][16];
  uint8_t cnt[16];
  LrPack4() {
    for (int b = 0; b < 16; ++b) {
      int k = 0;
      for (int l = 0; l < 4; ++l)
        if (b >> l & 1) {
          for (int q = 0; q < 4; ++q) m[b][4 * k + q] = (uint8_t)(4 * l + q);
          ++k;
        }
      cnt[b] = (uint8_t)k;
      for (; k < 4; ++k)
        for (int q = 0; q < 4; ++q) m[b][4 * k + q] = 0;
    }
  }
};
static const LrPack4 lr_pack4;

template <int NBY>
static inline __attribute__((always_inline)) int lr_pack4_hits(
    int s, unsigned bh, float32x4_t tx, float32x4_t ty, float32x4_t tz, float32x4_t r2, int32x4_t vl,
    int* __restrict__ J, float* __restrict__ v0, float* __restrict__ v1, float* __restrict__ v2,
    float* __restrict__ v3, const float* const* b, float* const* vo, int m) {
  const int32x4_t jv = vaddq_s32(vl, vdupq_n_s32(s));
  const uint8x16_t tbl = vld1q_u8(lr_pack4.m[bh]);
  vst1q_s32(J + m, vreinterpretq_s32_u8(vqtbl1q_u8(vreinterpretq_u8_s32(jv), tbl)));
  vst1q_f32(v0 + m, vreinterpretq_f32_u8(vqtbl1q_u8(vreinterpretq_u8_f32(tx), tbl)));
  vst1q_f32(v1 + m, vreinterpretq_f32_u8(vqtbl1q_u8(vreinterpretq_u8_f32(ty), tbl)));
  vst1q_f32(v2 + m, vreinterpretq_f32_u8(vqtbl1q_u8(vreinterpretq_u8_f32(tz), tbl)));
  vst1q_f32(v3 + m, vreinterpretq_f32_u8(vqtbl1q_u8(vreinterpretq_u8_f32(r2), tbl)));
  for (int k = 0; k < NBY; ++k) {
    const uint8x16_t vv = vreinterpretq_u8_f32(vld1q_f32(b[k] + s));
    vst1q_f32(vo[k] + m, vreinterpretq_f32_u8(vqtbl1q_u8(vv, tbl)));
  }
  return m + lr_pack4.cnt[bh];
}

// Register-direct NEON filter: tests 8 float32 (2x4) or 4 float64 (2x2) candidates per iteration
// in registers without stack round-trips, hoisting grid/by pointers and g.mi out of the loop.
template <bool MI, int NBY, typename PT>
static inline int lr_filter_f32_mi(const LrGrid<PT>& g, const float* const* by, int s0, int s1, PT xi, PT yi, PT zi,
                                   float rc2, int* __restrict__ J, float* const* __restrict__ V, int m) {
  const PT* __restrict__ gx = g.x[0];
  const PT* __restrict__ gy = g.x[1];
  const PT* __restrict__ gz = g.x[2];
  float* __restrict__ v0 = V[0]; float* __restrict__ v1 = V[1];
  float* __restrict__ v2 = V[2]; float* __restrict__ v3 = V[3];
  const float* b[NBY];
  float* vo[NBY];
  for (int k = 0; k < NBY; ++k) { b[k] = by[k]; vo[k] = V[4 + k]; }
  static constexpr int32_t lane4[4] = {0, 1, 2, 3};
  static constexpr uint32_t bm0_a[4] = {1u, 2u, 4u, 8u}, bm1_a[4] = {16u, 32u, 64u, 128u};
  const int32x4_t vl = vld1q_s32(lane4);
  const uint32x4_t bm0 = vld1q_u32(bm0_a), bm1 = vld1q_u32(bm1_a);
  const float32x4_t vrc2 = vdupq_n_f32(rc2), vz = vdupq_n_f32(0.0f);
  const PT L0 = g.L[0], L1 = g.L[1], L2 = g.L[2], iL0 = g.iL[0], iL1 = g.iL[1], iL2 = g.iL[2];
  int s = s0;
  for (; s + 8 <= s1; s += 8) {
    const float32x4_t tx0 = lr_disp4_p<MI>(gx + s, xi, L0, iL0);
    const float32x4_t ty0 = lr_disp4_p<MI>(gy + s, yi, L1, iL1);
    const float32x4_t tz0 = lr_disp4_p<MI>(gz + s, zi, L2, iL2);
    const float32x4_t tx1 = lr_disp4_p<MI>(gx + s + 4, xi, L0, iL0);
    const float32x4_t ty1 = lr_disp4_p<MI>(gy + s + 4, yi, L1, iL1);
    const float32x4_t tz1 = lr_disp4_p<MI>(gz + s + 4, zi, L2, iL2);
    const float32x4_t r20 = vfmaq_f32(vfmaq_f32(vmulq_f32(ty0, ty0), tx0, tx0), tz0, tz0);
    const float32x4_t r21 = vfmaq_f32(vfmaq_f32(vmulq_f32(ty1, ty1), tx1, tx1), tz1, tz1);
    const uint32x4_t ok0 = vandq_u32(vcltq_f32(r20, vrc2), vcgtq_f32(r20, vz));
    const uint32x4_t ok1 = vandq_u32(vcltq_f32(r21, vrc2), vcgtq_f32(r21, vz));
    const unsigned bits = vaddvq_u32(vorrq_u32(vandq_u32(ok0, bm0), vandq_u32(ok1, bm1)));
    if (!bits) continue;
    if (bits & 15u) m = lr_pack4_hits<NBY>(s, bits & 15u, tx0, ty0, tz0, r20, vl, J, v0, v1, v2, v3, b, vo, m);
    if (bits >> 4) m = lr_pack4_hits<NBY>(s + 4, bits >> 4, tx1, ty1, tz1, r21, vl, J, v0, v1, v2, v3, b, vo, m);
  }
  for (; s < s1; s += 4) {
    const float32x4_t tx = lr_disp4_p<MI>(gx + s, xi, L0, iL0);
    const float32x4_t ty = lr_disp4_p<MI>(gy + s, yi, L1, iL1);
    const float32x4_t tz = lr_disp4_p<MI>(gz + s, zi, L2, iL2);
    const float32x4_t r2 = vfmaq_f32(vfmaq_f32(vmulq_f32(ty, ty), tx, tx), tz, tz);
    unsigned bh = vaddvq_u32(vandq_u32(vandq_u32(vcltq_f32(r2, vrc2), vcgtq_f32(r2, vz)), bm0));
    if (s1 - s < 4) bh &= (1u << (s1 - s)) - 1u;
    if (bh) m = lr_pack4_hits<NBY>(s, bh, tx, ty, tz, r2, vl, J, v0, v1, v2, v3, b, vo, m);
  }
  return m;
}
template <int NBY, typename PT>
static inline int lr_filter(const LrGrid<PT>& g, const float* const* by, int s0, int s1, PT xi, PT yi, PT zi,
                            float rc2, int* __restrict__ J, float* const* __restrict__ V, int m) {
  return g.mi ? lr_filter_f32_mi<true, NBY>(g, by, s0, s1, xi, yi, zi, rc2, J, V, m)
              : lr_filter_f32_mi<false, NBY>(g, by, s0, s1, xi, yi, zi, rc2, J, V, m);
}
template <int NBY>
static inline __attribute__((always_inline)) int lr_pack2_hits(
    int s, unsigned b2, float64x2_t tx, float64x2_t ty, float64x2_t tz, float64x2_t r2,
    int* __restrict__ J, double* __restrict__ v0, double* __restrict__ v1, double* __restrict__ v2,
    double* __restrict__ v3, const double* const* b, double* const* vo, int m) {
  if (b2 & 1u) {
    J[m] = s; J[m + 1] = s + 1;
    vst1q_f64(v0 + m, tx); vst1q_f64(v1 + m, ty); vst1q_f64(v2 + m, tz); vst1q_f64(v3 + m, r2);
    for (int k = 0; k < NBY; ++k) vst1q_f64(vo[k] + m, vld1q_f64(b[k] + s));
    return m + ((b2 == 3u) ? 2 : 1);
  }
  J[m] = s + 1;
  v0[m] = vgetq_lane_f64(tx, 1); v1[m] = vgetq_lane_f64(ty, 1);
  v2[m] = vgetq_lane_f64(tz, 1); v3[m] = vgetq_lane_f64(r2, 1);
  for (int k = 0; k < NBY; ++k) vo[k][m] = b[k][s + 1];
  return m + 1;
}
template <bool MI, int NBY>
static inline int lr_filter_f64_mi(const LrGrid<double>& g, const double* const* by, int s0, int s1, double xi,
                                   double yi, double zi, double rc2, int* __restrict__ J,
                                   double* const* __restrict__ V, int m) {
  const double* __restrict__ gx = g.x[0];
  const double* __restrict__ gy = g.x[1];
  const double* __restrict__ gz = g.x[2];
  double* __restrict__ v0 = V[0]; double* __restrict__ v1 = V[1];
  double* __restrict__ v2 = V[2]; double* __restrict__ v3 = V[3];
  const double* b[NBY];
  double* vo[NBY];
  for (int k = 0; k < NBY; ++k) { b[k] = by[k]; vo[k] = V[4 + k]; }
  static constexpr uint32_t bm0_a[4] = {1u, 2u, 4u, 8u};
  const uint32x4_t bm0 = vld1q_u32(bm0_a);
  const float64x2_t vxi = vdupq_n_f64(xi), vyi = vdupq_n_f64(yi), vzi = vdupq_n_f64(zi);
  const float64x2_t vrc2 = vdupq_n_f64(rc2), vz = vdupq_n_f64(0.0);
  [[maybe_unused]] const double L0 = g.L[0], L1 = g.L[1], L2 = g.L[2], iL0 = g.iL[0], iL1 = g.iL[1], iL2 = g.iL[2];
  int s = s0;
  for (; s + 4 <= s1; s += 4) {
    float64x2_t tx0 = vsubq_f64(vld1q_f64(gx + s), vxi);
    float64x2_t ty0 = vsubq_f64(vld1q_f64(gy + s), vyi);
    float64x2_t tz0 = vsubq_f64(vld1q_f64(gz + s), vzi);
    float64x2_t tx1 = vsubq_f64(vld1q_f64(gx + s + 2), vxi);
    float64x2_t ty1 = vsubq_f64(vld1q_f64(gy + s + 2), vyi);
    float64x2_t tz1 = vsubq_f64(vld1q_f64(gz + s + 2), vzi);
    if constexpr (MI) {
      tx0 = lr_image_d(tx0, L0, iL0); ty0 = lr_image_d(ty0, L1, iL1); tz0 = lr_image_d(tz0, L2, iL2);
      tx1 = lr_image_d(tx1, L0, iL0); ty1 = lr_image_d(ty1, L1, iL1); tz1 = lr_image_d(tz1, L2, iL2);
    }
    const float64x2_t r20 = vfmaq_f64(vfmaq_f64(vmulq_f64(ty0, ty0), tx0, tx0), tz0, tz0);
    const float64x2_t r21 = vfmaq_f64(vfmaq_f64(vmulq_f64(ty1, ty1), tx1, tx1), tz1, tz1);
    const uint64x2_t ok0 = vandq_u64(vcltq_f64(r20, vrc2), vcgtq_f64(r20, vz));
    const uint64x2_t ok1 = vandq_u64(vcltq_f64(r21, vrc2), vcgtq_f64(r21, vz));
    const uint32x4_t ok4 = vuzp1q_u32(vreinterpretq_u32_u64(ok0), vreinterpretq_u32_u64(ok1));
    const unsigned bits = vaddvq_u32(vandq_u32(ok4, bm0));
    if (!bits) continue;
    if (bits & 3u) m = lr_pack2_hits<NBY>(s, bits & 3u, tx0, ty0, tz0, r20, J, v0, v1, v2, v3, b, vo, m);
    if (bits >> 2) m = lr_pack2_hits<NBY>(s + 2, bits >> 2, tx1, ty1, tz1, r21, J, v0, v1, v2, v3, b, vo, m);
  }
  for (; s < s1; s += 2) {
    float64x2_t tx = vsubq_f64(vld1q_f64(gx + s), vxi);
    float64x2_t ty = vsubq_f64(vld1q_f64(gy + s), vyi);
    float64x2_t tz = vsubq_f64(vld1q_f64(gz + s), vzi);
    if constexpr (MI) {
      tx = lr_image_d(tx, L0, iL0); ty = lr_image_d(ty, L1, iL1); tz = lr_image_d(tz, L2, iL2);
    }
    const float64x2_t r2 = vfmaq_f64(vfmaq_f64(vmulq_f64(ty, ty), tx, tx), tz, tz);
    const uint64x2_t ok = vandq_u64(vcltq_f64(r2, vrc2), vcgtq_f64(r2, vz));
    unsigned b2 = (unsigned)(vgetq_lane_u64(ok, 0) & 1u) | ((unsigned)(vgetq_lane_u64(ok, 1) & 1u) << 1);
    if (s1 - s < 2) b2 &= 1u;
    if (b2) m = lr_pack2_hits<NBY>(s, b2, tx, ty, tz, r2, J, v0, v1, v2, v3, b, vo, m);
  }
  return m;
}
template <int NBY>
static inline int lr_filter(const LrGrid<double>& g, const double* const* by, int s0, int s1, double xi, double yi,
                            double zi, double rc2, int* __restrict__ J, double* const* __restrict__ V, int m) {
  return g.mi ? lr_filter_f64_mi<true, NBY>(g, by, s0, s1, xi, yi, zi, rc2, J, V, m)
              : lr_filter_f64_mi<false, NBY>(g, by, s0, s1, xi, yi, zi, rc2, J, V, m);
}
#endif

// the half shell of cell c as slot ranges, each with its shift: consecutive cells (along x) of
// one shift are one range; empty cells left out. Their number (at most the offsets').
template <typename PT>
struct LrRun {
  int s0, s1;
  PT sh[3];
};
template <typename PT>
static int lr_runs(const LrGrid<PT>& g, int c, LrRun<PT>* out) {
  const int cc[3] = {c % g.nc[0], (c / g.nc[0]) % g.nc[1], c / (g.nc[0] * g.nc[1])};
  const int no = (int)g.offs.size() / 3;
  int nr = 0;
  for (int o = 0; o < no; ++o) {
    int nb[3];
    PT sh[3];
    bool skip = false;
    for (int a = 0; a < 3; ++a) {
      int v = cc[a] + g.offs[3 * o + a];
      sh[a] = PT(0);
      if (v < 0) {
        if (!g.pbc) { skip = true; break; }
        v += g.nc[a]; sh[a] = -g.L[a];
      } else if (v >= g.nc[a]) {
        if (!g.pbc) { skip = true; break; }
        v -= g.nc[a]; sh[a] = g.L[a];
      }
      nb[a] = v;
    }
    if (skip) continue;
    if (g.tilted) {                           // sh: how far along x, y, z the lattice vectors crossed go
      if (sh[1] != PT(0)) sh[0] += sh[1] > PT(0) ? g.xy : -g.xy;
      if (sh[2] != PT(0)) {
        const PT up = sh[2] > PT(0) ? PT(1) : PT(-1);
        sh[0] += up * g.xz; sh[1] += up * g.yz;
      }
    }
    const int cn = (nb[2] * g.nc[1] + nb[1]) * g.nc[0] + nb[0];
    const int r0 = g.start[cn], r1 = g.start[cn + 1];
    if (r0 == r1) continue;
    if (nr > 0 && out[nr - 1].s1 == r0 && out[nr - 1].sh[0] == sh[0] && out[nr - 1].sh[1] == sh[1] &&
        out[nr - 1].sh[2] == sh[2]) {
      out[nr - 1].s1 = r1;
    } else {
      out[nr].s0 = r0; out[nr].s1 = r1;
      for (int a = 0; a < 3; ++a) out[nr].sh[a] = sh[a];
      ++nr;
    }
  }
  return nr;
}

// Gather 2 * NV values for each lane's interval [ti[l], ti[l] + 1]: NV = 4 for ELEC + DPME
// ({v0, d0, c0, e0, v1, d1, c1, e1}) and NV = 2 for ELEC without DPME ({v0, d0, v1, d1}).
template <int NV, typename T>
static inline void lr_rows(const T* tab, const int* ti, LV<T>* out) {
#ifdef LR_AVX2
  if constexpr (std::is_same<T, float>::value) {
    if constexpr (NV == 4) {
      __m256 r[8], t[8], u[8];
      for (int l = 0; l < 8; ++l) r[l] = _mm256_loadu_ps(tab + 4 * (size_t)ti[l]);
      for (int l = 0; l < 8; l += 2) { t[l] = _mm256_unpacklo_ps(r[l], r[l + 1]); t[l + 1] = _mm256_unpackhi_ps(r[l], r[l + 1]); }
      for (int b = 0; b < 8; b += 4) {
        u[b] = _mm256_shuffle_ps(t[b], t[b + 2], _MM_SHUFFLE(1, 0, 1, 0));
        u[b + 1] = _mm256_shuffle_ps(t[b], t[b + 2], _MM_SHUFFLE(3, 2, 3, 2));
        u[b + 2] = _mm256_shuffle_ps(t[b + 1], t[b + 3], _MM_SHUFFLE(1, 0, 1, 0));
        u[b + 3] = _mm256_shuffle_ps(t[b + 1], t[b + 3], _MM_SHUFFLE(3, 2, 3, 2));
      }
      for (int k = 0; k < 4; ++k) {
        const __m256 a = _mm256_permute2f128_ps(u[k], u[k + 4], 0x20), b = _mm256_permute2f128_ps(u[k], u[k + 4], 0x31);
        __builtin_memcpy(&out[k], &a, sizeof(a));
        __builtin_memcpy(&out[k + 4], &b, sizeof(b));
      }
      return;
    } else if constexpr (NV == 2) {
      auto tr4 = [](const float* p0, const float* p1, const float* p2, const float* p3, __m128& c0, __m128& c1,
                    __m128& c2, __m128& c3) {
        __m128 r0 = _mm_loadu_ps(p0), r1 = _mm_loadu_ps(p1), r2 = _mm_loadu_ps(p2), r3 = _mm_loadu_ps(p3);
        _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
        c0 = r0; c1 = r1; c2 = r2; c3 = r3;
      };
      __m128 lo[4], hi[4];
      tr4(tab + 2 * (size_t)ti[0], tab + 2 * (size_t)ti[1], tab + 2 * (size_t)ti[2], tab + 2 * (size_t)ti[3],
          lo[0], lo[1], lo[2], lo[3]);
      tr4(tab + 2 * (size_t)ti[4], tab + 2 * (size_t)ti[5], tab + 2 * (size_t)ti[6], tab + 2 * (size_t)ti[7],
          hi[0], hi[1], hi[2], hi[3]);
      for (int k = 0; k < 4; ++k) {
        const __m256 v = _mm256_set_m128(hi[k], lo[k]);
        __builtin_memcpy(&out[k], &v, sizeof(v));
      }
      return;
    }
  }
#elif defined(__ARM_NEON)
  if constexpr (std::is_same<T, float>::value) {
    auto tr4 = [](const float* p0, const float* p1, const float* p2, const float* p3,
                  float32x4_t& c0, float32x4_t& c1, float32x4_t& c2, float32x4_t& c3) {
      float32x4_t r0 = vld1q_f32(p0), r1 = vld1q_f32(p1), r2 = vld1q_f32(p2), r3 = vld1q_f32(p3);
      float32x4_t t0 = vtrn1q_f32(r0, r1), t1 = vtrn2q_f32(r0, r1);
      float32x4_t t2 = vtrn1q_f32(r2, r3), t3 = vtrn2q_f32(r2, r3);
      c0 = vcombine_f32(vget_low_f32(t0), vget_low_f32(t2));
      c1 = vcombine_f32(vget_low_f32(t1), vget_low_f32(t3));
      c2 = vcombine_f32(vget_high_f32(t0), vget_high_f32(t2));
      c3 = vcombine_f32(vget_high_f32(t1), vget_high_f32(t3));
    };
    const float *a0 = tab + NV * (size_t)ti[0], *a1 = tab + NV * (size_t)ti[1],
                *a2 = tab + NV * (size_t)ti[2], *a3 = tab + NV * (size_t)ti[3];
    const float *b0 = tab + NV * (size_t)ti[4], *b1 = tab + NV * (size_t)ti[5],
                *b2 = tab + NV * (size_t)ti[6], *b3 = tab + NV * (size_t)ti[7];
    float32x4_t lo[4], hi[4];
    for (int blk = 0; blk < 2 * NV; blk += 4) {
      tr4(a0 + blk, a1 + blk, a2 + blk, a3 + blk, lo[0], lo[1], lo[2], lo[3]);
      tr4(b0 + blk, b1 + blk, b2 + blk, b3 + blk, hi[0], hi[1], hi[2], hi[3]);
      for (int k = 0; k < 4; ++k) {
        __builtin_memcpy(&out[blk + k], &lo[k], 16);
        __builtin_memcpy((char*)&out[blk + k] + 16, &hi[k], 16);
      }
    }
    return;
  } else {
    const double *p0 = tab + NV * (size_t)ti[0], *p1 = tab + NV * (size_t)ti[1],
                 *p2 = tab + NV * (size_t)ti[2], *p3 = tab + NV * (size_t)ti[3];
    for (int blk = 0; blk < 2 * NV; blk += 2) {
      const float64x2_t a0 = vld1q_f64(p0 + blk), a1 = vld1q_f64(p1 + blk);
      const float64x2_t a2 = vld1q_f64(p2 + blk), a3 = vld1q_f64(p3 + blk);
      const float64x2_t lo0 = vtrn1q_f64(a0, a1), hi0 = vtrn1q_f64(a2, a3);
      const float64x2_t lo1 = vtrn2q_f64(a0, a1), hi1 = vtrn2q_f64(a2, a3);
      __builtin_memcpy(&out[blk], &lo0, 16);
      __builtin_memcpy((char*)&out[blk] + 16, &hi0, 16);
      __builtin_memcpy(&out[blk + 1], &lo1, 16);
      __builtin_memcpy((char*)&out[blk + 1] + 16, &hi1, 16);
    }
    return;
  }
#endif
  constexpr int W = LVT<T>::W;
  for (int l = 0; l < W; ++l) {
    const T* rec = tab + NV * (size_t)ti[l];
    for (int k = 0; k < 2 * NV; ++k) out[k][l] = rec[k];
  }
}

// Interleaved pair-store helper for partner gradient accumulation (2 values per partner).
template <typename T>
static inline void lr_store_pair(T* dst, LV<T> a, LV<T> b) {
#if defined(__ARM_NEON)
  if constexpr (std::is_same<T, float>::value) {
    float32x4_t a0, a1, b0, b1;
    __builtin_memcpy(&a0, &a, 16); __builtin_memcpy(&a1, (const char*)&a + 16, 16);
    __builtin_memcpy(&b0, &b, 16); __builtin_memcpy(&b1, (const char*)&b + 16, 16);
    const float32x4x2_t p0 = {{a0, b0}}, p1 = {{a1, b1}};
    vst2q_f32(dst, p0);
    vst2q_f32(dst + 8, p1);
    return;
  } else {
    float64x2_t a0, a1, b0, b1;
    __builtin_memcpy(&a0, &a, 16); __builtin_memcpy(&a1, (const char*)&a + 16, 16);
    __builtin_memcpy(&b0, &b, 16); __builtin_memcpy(&b1, (const char*)&b + 16, 16);
    const float64x2x2_t p0 = {{a0, b0}}, p1 = {{a1, b1}};
    vst2q_f64(dst, p0);
    vst2q_f64(dst + 4, p1);
    return;
  }
#endif
  constexpr int W = LVT<T>::W;
  for (int l = 0; l < W; ++l) { dst[2 * l] = a[l]; dst[2 * l + 1] = b[l]; }
}

// The pairs' schedule: each thread its run of the slots (pin.h's split), LR_SB slots at a time,
// then what is left of the other runs (pin.h's Steal: its socket's first). The slots are in cell
// order (z, y, x) and a slot's partners (the half shell) are in its own cell and the next k cell
// layers, so the blocks of its buffer a run writes to (zeroed, written, summed by the reduce) are a
// window of the next few layers. With the guided schedule before, each thread's chunks were spread
// over the box and it touched ~45% of all blocks (29 x n at 12k water on 32 + 32 cores; 9.6 x n on
// 16), and the reduce (dynamic, 4 blocks a chunk: 48 chunks for 64 threads) waited on the threads
// that had one: srv_lr 2.3-2.5 ms there against 4.7-4.9 on 16 cores, pairs 36-37 ns a pair a
// thread against 27. The runs: 14-15 x n touched, srv_lr 1.5 ms (with the prep's and the reduce's
// changes below). On 16 cores the pairs take ~2% longer than under guided, less than the reduce
// gains.
// slots a block of the per-thread buffers (a block zeroed where its thread first writes to it,
// summed in the reduce where its thread wrote to it): 16, the reduce's unit. 64 before: a run's
// window of partners is a few stretches of cells, and their ends rounded out to blocks of 64
// slots were ~25% of what was zeroed and summed (12k water on 32 + 32 cores: 19-20 x n slots
// touched against 15 with 16, the reduce 0.27 -> 0.23 ms)
#ifndef LR_LRB
#define LR_LRB 16
#endif
constexpr int LRB = LR_LRB;
// slots a block of the pairs' runs (claimed one at a time): 4, ~25 us at 12k on 64 threads. 16 left
// the last thread 0.07-0.09 ms after the mean; 2 and 8 no better (more pieces stolen: more blocks
// touched)
#ifndef LR_SB
#define LR_SB 4
#endif
#ifndef LR_RB
#define LR_RB 16                              // slots a unit of the reduce (divides LRB)
#endif
static_assert(LRB % LR_RB == 0, "LR_RB divides LRB");
#ifndef LR_PREP_PAR
#define LR_PREP_PAR 4096
#endif
static inline bool par_prep_n(int nt, int n) { return nt > 1 && n >= LR_PREP_PAR; }

template <typename PT, typename T, bool ELEC, bool DISP, bool DPME, bool FAR>
static T long_range_t(const LR<PT, T>& p, T* gR, T* gW, T* gq, T* gal, T* gc6) {
  const T rc = p.cst[0], phs = p.cst[1], ke = p.cst[2], dstart = p.cst[3], gsc = p.cst[4], fs = p.cst[5],
          hartree = p.cst[6], bohr = p.cst[7], rtab = p.cst[8];
  const T b0 = T(-0.00433008), b1 = T(0.24428889), b2 = T(0.04125273), b3 = T(-0.00078893), p0 = T(5.08);
  const T rc2 = rc * rc, hmax = T(p.nodes - 2), inv_phs = T(1) / phs, inv_bohr = T(1) / bohr;
  const int n = p.n, nt = p.threads;
  // (the kept ones are the calling thread's: the region's threads reach them through these
  // references and pointers, never by name, which in another thread is that thread's own)
  static thread_local LrGrid<PT> g_keep;      // (kept: its arrays grown only)
  static thread_local cpupin::KeptBuf k_by, k_own, k_eu, k_acc, k_tch;
  LrGrid<PT>& g = g_keep;
  g.shape(p.R, n, p.box, p.tilted, (double)rc);
  const bool tilt_mi = g.tilted && g.mi;
  // the atoms' q, alpha, C6, sqrt(C6), 1 / (2 sqrt(C6)) by slot (odd-128B staggered stride to avoid L1D aliasing)
  const size_t by_s = cpupin::stagger_stride<T>((size_t)n + LW);
  T *Q = k_by.get<T>(5 * by_s), *AL = Q + by_s, *C6 = AL + by_s, *SQ = C6 + by_s, *HQ = SQ + by_s;
  const T* const by[LRV - 4] = {Q, AL, C6, SQ, HQ};
  const int nodes = p.nodes;
  // the tables' nodes (lr_rows), kept by the calling thread between calls and rewritten only where
  // they differ from the tables (each thread its share, in the prep): the tables are the same every
  // call. Rows written anew every call (by one thread, in the omp single, before: 12k water, 16384
  // rows, their lines in every reader's cache from the call before, each write an invalidation)
  // kept the team waiting, most on two sockets, and each reader then fetched them all again from
  // the writer's cache: out of the single, the prep went 0.33-0.40 -> 0.26-0.28 ms on 32 + 32 cores
  // and 0.18-0.21 -> 0.17-0.18 on 16-32 (medians)
  constexpr int NBY = DPME ? 5 : (DISP ? 3 : 1);
  constexpr int NODE_W = DPME ? 4 : 2;
  struct Node { T v[NODE_W]; };
  static thread_local cpupin::KeptBuf nodes_keep;
  const int nrow = std::max(nodes, 0);
  Node* const rows = nodes_keep.get<Node>((size_t)nrow + 1);
  const T* tab = rows->v;
  // each pair once (from the slot that finds it): its own gradients (dE/dR, dE/dq, dE/dalpha,
  // dE/dC6) into own by slot, the partners' into the thread's buffer (by slot, a block of LRB slots
  // zeroed where the thread first writes to it), summed over the threads at the end.
  // The parallel prep's sort: per thread its count of atoms (in its share of the cells), padded
  struct alignas(cpupin::CACHE_LINE) LrCnt { int v; };
  static thread_local cpupin::tvector<LrCnt> cnt_keep;
  if ((int)cnt_keep.size() < nt) cnt_keep.resize(nt);
  LrCnt* const cnt_t = cnt_keep.data();
  const int nblk = (n + LRB - 1) / LRB;
  // own: per slot its 6 gradients, then its energy and virial (ei, wx, wy, wz), summed by the reduce
  // per unit in slot order (eu), the units' sums by the caller in unit order: the same bits whoever
  // computed a slot (an OpenMP reduction sums the threads' in any order)
  constexpr int OWN = 10;
  const int nunit = (n + LR_RB - 1) / LR_RB;
  double* const own = k_own.get<double>((size_t)OWN * n);
  double* const eu = k_eu.get<double>((size_t)4 * nunit + 4);
  // each thread's partner buffer and its blocks' touched flags: one array for the team, from this
  // thread (no malloc in the region, where the team would queue on the one malloc arena), kept
  const size_t accn = (size_t)6 * nblk * LRB;
  double* const acc_team = k_acc.get<double>(accn * nt);
  uint8_t* const tch_team = k_tch.get<uint8_t>((size_t)nblk * nt);
  static thread_local cpupin::tvector<double*> bufs_keep;   // (mmap'd, as every kept array here)
  static thread_local cpupin::tvector<uint8_t*> tch_keep;
  bufs_keep.assign(nt, nullptr);
  tch_keep.assign(nt, nullptr);
  double** const bufs = bufs_keep.data();
  uint8_t** const touched = tch_keep.data();
  const int no = (int)g.offs.size() / 3;
  double etot = 0, w0 = 0, w1 = 0, w2 = 0;
  auto place = [&](int s) {                   // slot s's position, cell and per-slot values
    g.place(s);
    const int i = g.order[s];
    Q[s] = p.q[i];
    if constexpr (DISP) {
      AL[s] = p.al[i]; C6[s] = p.c6[i];
      if constexpr (DPME) {
        const T sq = std::sqrt(C6[s] > T(0) ? C6[s] : T(0));
        SQ[s] = sq; HQ[s] = C6[s] > T(0) ? T(0.5) / sq : T(0);
      }
    }
  };
  auto table = [&](int i0, int i1) {          // nodes [i0, i1): rewritten where they differ (bits)
    if constexpr (DPME) {
      for (int i = i0; i < i1; ++i) {
        const T r[4] = {p.phi_v[i], p.phi_d[i], p.c6lr_v[i], p.c6lr_d[i]};
        if (std::memcmp(r, rows[i].v, sizeof(r)) != 0) std::memcpy(rows[i].v, r, sizeof(r));
      }
    } else if constexpr (ELEC) {
      for (int i = i0; i < i1; ++i) {
        const T r[2] = {p.phi_v[i], p.phi_d[i]};
        if (std::memcmp(r, rows[i].v, sizeof(r)) != 0) std::memcpy(rows[i].v, r, sizeof(r));
      }
    }
  };
  // the grid, the per-slot values and the tables' nodes: on the team from LR_PREP_PAR atoms, below
  // on one thread (where they cost less than the barriers)
  const bool par_prep = par_prep_n(nt, n);
  if (!par_prep) {
    for (int i = 0; i < n; ++i) g.bin(p.R, i);
    g.sort();
    for (int s = 0; s < n; ++s) place(s);
    table(0, nrow);
  }
  const cpupin::Plan& pins = cpupin::plan(nt);
  cpupin::Steal steal_red(n, LR_RB, nt);
  cpupin::Steal steal_pairs(n, LR_SB, nt);
  cpupin::Barrier lr_bar;
  par::run(nt, [&](int tid, int nth) {
    cpupin::pin(pins, tid);
    double* A = acc_team + accn * tid;
    uint8_t* tch = tch_team + (size_t)nblk * tid;
    std::memset(tch, 0, nblk);
    bufs[tid] = A;
    touched[tid] = tch;
    static thread_local LrHits<T> h;
    static thread_local cpupin::tvector<T> tgrad;
    static thread_local cpupin::tvector<LrRun<PT>> runs;
    if ((int)runs.size() < no + 1) runs.resize(no + 1);
    if (par_prep) {
      par::for_static_nowait(n, tid, nth, [&](int i) { g.bin(p.R, i); });
      {
        int i0, i1;
        cpupin::split(nrow, tid, nth, i0, i1);
        table(i0, i1);
      }
      par::barrier(lr_bar, nth);
      // the sort on the team: each thread takes a share of the cells (cells [c0, c1)), finds
      // their atoms in a pass over all atoms' cells (stable), and after one barrier places them.
      int c0, c1;
      cpupin::split(g.ncell, tid, nth, c0, c1);
      static thread_local cpupin::tvector<int> mine, ccnt;
      if ((int)mine.size() < n) mine.resize(n);
      if ((int)ccnt.size() < c1 - c0 + 1) ccnt.resize(c1 - c0 + 1);
      int* cc = ccnt.data();
      for (int c = 0; c < c1 - c0; ++c) cc[c] = 0;
      int nm = 0;
      {
        const int* cof = g.cof.get();
        int* mi_ = mine.data();
        for (int i = 0; i < n; ++i) {
          const unsigned d = (unsigned)(cof[i] - c0);
          if (d < (unsigned)(c1 - c0)) { mi_[nm++] = i; ++cc[d]; }
        }
      }
      cnt_t[tid].v = nm;
      par::barrier(lr_bar, nth);
      {
        int base = 0;
        for (int u = 0; u < tid; ++u) base += cnt_t[u].v;
        const int first = base;
        for (int c = c0; c < c1; ++c) {     // each cell's first slot; then its next free one
          const int k = cc[c - c0];
          g.start[c] = base;
          cc[c - c0] = base;
          base += k;
        }
        if (c1 == g.ncell) g.start[g.ncell] = n;
        const int* cof = g.cof.get();
        for (int k = 0; k < nm; ++k) {
          const int i = mine[k];
          g.order[cc[cof[i] - c0]++] = i;
        }
        for (int s = first; s < base; ++s) place(s);
      }
      par::barrier(lr_bar, nth);
    }
    int run_cell = -1, nrun = 0, run_cand = 0;
    constexpr int W = LVT<T>::W;
    LI<T> iota;
    for (int l = 0; l < W; ++l) iota[l] = l;
    auto slot = [&](int si) {
      const PT xi = g.x[0][si], yi = g.x[1][si], zi = g.x[2][si];
      const int c = g.cell[si];
      if (c != run_cell) {
        nrun = lr_runs(g, c, runs.data());
        run_cand = 0;
        for (int r = 0; r < nrun; ++r) run_cand += runs[r].s1 - runs[r].s0;
        run_cell = c;
      }
      // half of its own cell, cyclically from it
      const int c0 = g.start[c], c1 = g.start[c + 1], cnt = c1 - c0, ps = si - c0;
      const int half = (cnt - 1) / 2 + ((cnt % 2 == 0 && ps < cnt / 2) ? 1 : 0);
      h.ensure(half + run_cand + 2 * LW);
      int* __restrict__ J = h.jp;
      T* const* V = h.vp;
      auto filter = [&](int s0, int s1, PT x, PT y, PT z, int m) {
        return tilt_mi ? lr_filter_any<NBY, true>(g, by, s0, s1, x, y, z, rc2, J, V, m)
                       : lr_filter<NBY>(g, by, s0, s1, x, y, z, rc2, J, V, m);
      };
      int m = filter(si + 1, std::min(si + 1 + half, c1), xi, yi, zi, 0);
      if (si + 1 + half > c1) m = filter(c0, c0 + (si + 1 + half - c1), xi, yi, zi, m);
      for (int r = 0; r < nrun; ++r) {
        const LrRun<PT>& u = runs[r];
        m = filter(u.s0, u.s1, xi - u.sh[0], yi - u.sh[1], zi - u.sh[2], m);
      }
      if (m == 0) {
        double* ai = own + (size_t)si * OWN;
        for (int k = 0; k < OWN; ++k) ai[k] = 0.0;
        return;
      }
      for (int t = m; t < m + W; ++t) {       // the block past the row: copies of its last
        J[t] = J[m - 1];
        for (int k = 0; k < 4 + NBY; ++k) V[k][t] = V[k][m - 1];
      }
      const size_t stride = cpupin::stagger_stride<T>(2 * (size_t)(m + W)) / 2;
      if (tgrad.size() < 6 * stride) tgrad.resize(12 * stride);
      const T *X = V[0], *Yv = V[1], *Z = V[2], *R2 = V[3], *HQb = V[4];
      const T *HAL = DISP ? V[5] : nullptr, *HC6 = DISP ? V[6] : nullptr;
      const T *HSQ = DPME ? V[7] : nullptr, *HHQ = DPME ? V[8] : nullptr;
      T *G01 = tgrad.data(), *G23 = G01 + (size_t)2 * stride, *G45 = G23 + (size_t)2 * stride;
      const T qa = Q[si], al_a = DISP ? AL[si] : T(0), c6_a = DISP ? C6[si] : T(0),
              sq_a = DPME ? SQ[si] : T(0), hq_a = DPME ? HQ[si] : T(0);
      T ei = 0, aq = 0, aal = 0, ac6 = 0, fx = 0, fy = 0, fz = 0, wx = 0, wy = 0, wz = 0;
      LV<T> vei{}, vaq{}, vaal{}, vac6{}, vfx{}, vfy{}, vfz{}, vwx{}, vwy{}, vwz{};
      const LV<T> zero{}, one = lsplat(T(1));
      for (int t0 = 0; t0 < m; t0 += W) {
        // a block of W pairs (past m: copies of the last pair, their contributions masked out)
        LV<T> x, y, z, r2, qb{}, alb{}, c6b{}, sqb{}, hqb{};
        __builtin_memcpy(&x, X + t0, sizeof(x)); __builtin_memcpy(&y, Yv + t0, sizeof(y));
        __builtin_memcpy(&z, Z + t0, sizeof(z)); __builtin_memcpy(&r2, R2 + t0, sizeof(r2));
        if constexpr (ELEC) __builtin_memcpy(&qb, HQb + t0, sizeof(qb));
        if constexpr (DISP) {
          __builtin_memcpy(&alb, HAL + t0, sizeof(alb)); __builtin_memcpy(&c6b, HC6 + t0, sizeof(c6b));
          if constexpr (DPME) {
            __builtin_memcpy(&sqb, HSQ + t0, sizeof(sqb)); __builtin_memcpy(&hqb, HHQ + t0, sizeof(hqb));
          }
        }
        const LV<T> valid = lsel<T>(iota < (typename LrInt<T>::t)(m - t0), one, zero);
        LV<T> r, ir; lsqrt_ir<T>(r2, r, ir);
        const LV<T> rt = FAR ? lsel<T>(r > rtab, lsplat(rtab), r) : r;
        LV<T> fi = lfloor<T>(rt * inv_phs);
        fi = lsel<T>(fi >= T(0), fi, zero);
        fi = lsel<T>(fi <= hmax, fi, lsplat(hmax));
        const LV<T> uu = rt * inv_phs - fi, u2 = uu * uu, u3 = u2 * uu;
        const LV<T> h01 = T(3) * u2 - T(2) * u3;
        const LV<T> h10 = phs * (u3 - T(2) * u2 + uu), h11 = phs * (u3 - u2);
        const LV<T> g00 = (T(6) * u2 - T(6) * uu) * inv_phs, g10 = T(3) * u2 - T(4) * uu + T(1),
                    g11 = T(3) * u2 - T(2) * uu;
        alignas(32) int ti[W];
        if constexpr (std::is_same<T, float>::value) {
          const LI<float> tii = __builtin_convertvector(fi, LI<float>);
          __builtin_memcpy(ti, &tii, sizeof(ti));
        } else {
          for (int l = 0; l < W; ++l) ti[l] = (int)fi[l];
        }
        LV<T> tr[2 * NODE_W];
        if constexpr (ELEC || DPME) lr_rows<NODE_W, T>(tab, ti, tr);
        LV<T> de{}, e2{}, gqb{}, galb{}, gc6b{};
        if constexpr (ELEC) {
          const LV<T> f0 = tr[0], df = f0 - tr[DPME ? 4 : 2], d0 = tr[1], d1 = tr[DPME ? 5 : 3];
          LV<T> phi = f0 - h01 * df + h10 * d0 + h11 * d1;
          LV<T> dphi = g00 * df + g10 * d0 + g11 * d1;
          if constexpr (FAR) {
            const T fc = -T(1) / (rc * rc);
            LV<T> f, df_s;
            lswitch<T>(r, T(0.45) * rc, rc, f, df_s);
            const LV<T> phf = ir - T(1) / rc - (T(1) - f) * fc * (r - rc);
            const LV<T> dpf = -ir * ir - (T(1) - f) * fc + df_s * fc * (r - rc);
            const LI<T> far = r > rtab;
            phi = lsel<T>(far, phf, phi);
            dphi = lsel<T>(far, dpf, dphi);
          }
          e2 += ke * qa * qb * phi;
          vaq += valid * (ke * qb * phi);
          gqb = ke * qa * phi;
          de += ke * qa * qb * dphi;
        }
        if constexpr (DISP) {
          const LV<T> ua = al_a * al_a * c6b, ub = alb * alb * c6_a;
          const LV<T> iden = lrcp<T>(ua + ub);
          const LV<T> pa = (al_a * c6b) * iden, pb = (alb * c6_a) * iden;
          const LV<T> a2b2 = T(2) * al_a * alb, ba = (ub - ua) * iden;
          const LV<T> c6p = (T(2) * c6_a * alb) * pa;
          const LV<T> dc6_dala = (T(2) * c6b * pb) * ba;
          const LV<T> dc6_dalb = -(T(2) * c6_a * pa) * ba;
          const LV<T> dc6_dc6a = a2b2 * (pa * pa);
          const LV<T> dc6_dc6b = a2b2 * (pb * pb);
          const LV<T> alp = T(0.5) * (al_a + alb), i7alp = lrcp<T>(T(7) * alp);
          const LV<T> a17 = lroot7<T>(alp);
          const LV<T> rv = fs * a17;
          const LV<T> sg = ((b3 * rv + b2) * rv + b1) * rv + b0;
          const LV<T> ig = T(2) * sg * sg;
          const LV<T> dig = T(4) * sg * ((T(3) * b3 * rv + T(2) * b2) * rv + b1) * rv * i7alp;
          const LV<T> pp = gsc * p0 * a17, dp = pp * i7alp;
          const LV<T> Rb = r * inv_bohr, Rq = Rb * Rb, R6 = Rq * Rq * Rq;
          const LV<T> p2 = pp * pp, p6 = p2 * p2 * p2;
          const LV<T> d6 = R6 + p6, d8 = R6 * Rq + p6 * p2, d10 = R6 * Rq * Rq + p6 * p2 * p2;
          LV<T> i6, i8, i10;
          if constexpr (std::is_same<T, float>::value) {
            i6 = lrcp<T>(d6); i8 = lrcp<T>(d8); i10 = lrcp<T>(d10);
          } else {
            const LV<T> d68 = d6 * d8, inv6810 = one / (d68 * d10), inv68 = d10 * inv6810;
            i10 = d68 * inv6810; i6 = d8 * inv68; i8 = d6 * inv68;
          }
          const LV<T> ig5 = T(5) * ig, ig2 = (T(245) / T(8)) * ig * ig;
          const LV<T> c8 = ig5 * c6p, c10 = ig2 * c6p;
          const LV<T> dv_c6 = -i6 - ig5 * i8 - ig2 * i10;
          LV<T> v = c6p * dv_c6;
          const LV<T> s6 = c6p * (i6 * i6), s8 = c8 * (i8 * i8), s10 = c10 * (i10 * i10);
          LV<T> dvr = Rb * (T(6) * (Rq * Rq) * s6 + R6 * (T(8) * s8 + T(10) * Rq * s10)) * inv_bohr;
          const LV<T> dv_ig = -T(5) * c6p * i8 - T(2) * (T(245) / T(8)) * ig * c6p * i10;
          const LV<T> dv_p = pp * (T(6) * (p2 * p2) * s6 + p6 * (T(8) * s8 + T(10) * p2 * s10));
          LV<T> w, dw;
          lswitch<T>(r, dstart, rc, w, dw);
          const LV<T> hw = hartree * w;
          const LV<T> shared = T(0.5) * (dv_ig * dig + dv_p * dp);
          LV<T> g6a = hw * dv_c6 * dc6_dc6a, g6b = hw * dv_c6 * dc6_dc6b;
          if constexpr (DPME) {
            const LV<T> f0 = tr[2], df = f0 - tr[6], d0 = tr[3], d1 = tr[7];
            const LV<T> c6g = sq_a * sqb;                  // sqrt(C6_a C6_b)
            const LV<T> lr6 = f0 - h01 * df + h10 * d0 + h11 * d1;
            const LV<T> dlr6 = g00 * df + g10 * d0 + g11 * d1;
            v += c6g * lr6;
            dvr += c6g * dlr6;
            g6a += hw * lr6 * sqb * hq_a;                   // its d/dC6: sqrt(C6_b) / (2 sqrt(C6_a))
            g6b += hw * lr6 * sq_a * hqb;
          }
          e2 += hw * v;
          vaal += valid * (hw * (dv_c6 * dc6_dala + shared));
          galb = hw * (dv_c6 * dc6_dalb + shared);
          vac6 += valid * g6a;
          gc6b = g6b;
          de += hartree * (w * dvr + dw * v);
        }
        vei += valid * e2;                       // the pair's energy (once)
        const LV<T> g = valid * de * ir;
        const LV<T> gx = g * x, gy = g * y, gz = g * z;
        vfx -= gx; vfy -= gy; vfz -= gz;
        vwx += gx * x; vwy += gy * y; vwz += gz * z;
        lr_store_pair(G01 + 2 * t0, gx, gy);
        lr_store_pair(G23 + 2 * t0, gz, gqb);
        lr_store_pair(G45 + 2 * t0, galb, gc6b);
      }
      for (int l = 0; l < W; ++l) {
        ei += vei[l]; aq += vaq[l]; aal += vaal[l]; ac6 += vac6[l];
        fx += vfx[l]; fy += vfy[l]; fz += vfz[l]; wx += vwx[l]; wy += vwy[l]; wz += vwz[l];
      }
      unsigned prev_bj = ~0u;
      for (int t = 0; t < m; ++t) {
        const unsigned bj = (unsigned)J[t] / LRB;
        if (__builtin_expect(bj != prev_bj, 0)) {
          prev_bj = bj;
          if (__builtin_expect(!tch[bj], 0)) {
            tch[bj] = 1;
            std::memset(A + (size_t)bj * LRB * 6, 0, sizeof(double) * LRB * 6);
          }
        }
      }
      double* __restrict__ Al = A;
      const int* __restrict__ Jl = J;
      const T* __restrict__ g01 = G01;
      const T* __restrict__ g23 = G23;
      const T* __restrict__ g45 = G45;
      for (int t = 0; t < m; ++t) {         // the partners' shares (each once per row)
        double* aj = Al + (size_t)Jl[t] * 6;
        aj[0] += (double)g01[2 * t]; aj[1] += (double)g01[2 * t + 1];
        aj[2] += (double)g23[2 * t]; aj[3] += (double)g23[2 * t + 1];
        aj[4] += (double)g45[2 * t]; aj[5] += (double)g45[2 * t + 1];
      }
      double* ai = own + (size_t)si * OWN;
      ai[0] = fx; ai[1] = fy; ai[2] = fz; ai[3] = aq; ai[4] = aal; ai[5] = ac6;
      ai[6] = (double)ei; ai[7] = (double)wx; ai[8] = (double)wy; ai[9] = (double)wz;
    };
    // each thread its run of the slots (pin.h's split: a compact slab of cells, whose partners, in
    // the half shell ahead, are the next few cell layers: the buffer's blocks it touches are few),
    // LR_SB at a time, then what is left of the other runs (its socket's first)
    steal_pairs.claim(tid, [&](int b) {
      const int e = std::min(n, (b + 1) * LR_SB);
      for (int si = b * LR_SB; si < e; ++si) slot(si);
    });
    par::barrier(lr_bar, nth);
    // units of LR_RB slots (the split, then stealing): own, then each thread's buffer that has the
    // unit's block, one buffer's span at a time (contiguous: streamed, not one line of each of the
    // buffers per slot); the slots' sums in the same order as before (own, then threads 0, 1, ...).
    // The unit's energy and virial: its slots' in order
    steal_red.claim(tid, [&](int u) {
      const int s0 = u * LR_RB, s1 = std::min(n, s0 + LR_RB), b = s0 / LRB, len = 6 * (s1 - s0);
      alignas(64) double sum[6 * LR_RB];
      double e4[4] = {0, 0, 0, 0};
      for (int t = 0; t < nth; ++t) {
        if (!touched[t][b]) continue;
        const char* q = (const char*)(bufs[t] + (size_t)s0 * 6);
        for (int o = 0; o < len * 8; o += (int)cpupin::CACHE_LINE) __builtin_prefetch(q + o, 0, 3);
      }
      for (int s = s0; s < s1; ++s) {
        const double* ow = own + (size_t)s * OWN;
        double* d = sum + 6 * (s - s0);
        for (int k = 0; k < 6; ++k) d[k] = ow[k];
        for (int k = 0; k < 4; ++k) e4[k] += ow[6 + k];
      }
      for (int k = 0; k < 4; ++k) eu[(size_t)4 * u + k] = e4[k];
      for (int t = 0; t < nth; ++t) {
        if (!touched[t][b]) continue;
        const double* bt = bufs[t] + (size_t)s0 * 6;
        for (int k = 0; k < len; ++k) sum[k] += bt[k];
      }
      for (int s = s0; s < s1; ++s) {
        const double* v = sum + 6 * (s - s0);
        const int i = g.order[s];
        gR[3 * i] = (T)v[0]; gR[3 * i + 1] = (T)v[1]; gR[3 * i + 2] = (T)v[2];
        gq[i] = (T)v[3]; gal[i] = (T)v[4]; gc6[i] = (T)v[5];
      }
    });
  });
  for (int u = 0; u < nunit; ++u) {
    etot += eu[(size_t)4 * u]; w0 += eu[(size_t)4 * u + 1]; w1 += eu[(size_t)4 * u + 2]; w2 += eu[(size_t)4 * u + 3];
  }
  gW[0] = (T)w0; gW[1] = (T)w1; gW[2] = (T)w2;
  return (T)etot;
}

// long_range_t for valid flag combos (1 elec, 2 disp, 4 disp-PME residual, 8 far field);
// impossible combos (FL=0, DPME without DISP, DPME with FAR, FAR without ELEC|DISP) are not instantiated.
template <typename PT, typename T, int FL>
static T lr_dispatch(const LR<PT, T>& p, T* gR, T* gW, T* gq, T* gal, T* gc6) {
  if constexpr (FL == 16) {
    return T(0);
  } else if constexpr (((FL & 3) == 0) || ((FL & 4) && !(FL & 2)) || ((FL & 4) && (FL & 8))) {
    return lr_dispatch<PT, T, FL + 1>(p, gR, gW, gq, gal, gc6);
  } else {
    if (p.flags == FL)
      return long_range_t<PT, T, (FL & 1) != 0, (FL & 2) != 0, (FL & 4) != 0, (FL & 8) != 0>(p, gR, gW, gq, gal, gc6);
    return lr_dispatch<PT, T, FL + 1>(p, gR, gW, gq, gal, gc6);
  }
}

template <typename PT, typename T>
static T long_range(const LR<PT, T>& p, T* gR, T* gW, T* gq, T* gal, T* gc6) {
  return lr_dispatch<PT, T, 0>(p, gR, gW, gq, gal, gc6);
}

// ---- FFI ----------------------------------------------------------------------------------
template <ffi::DataType DT>
using B = ffi::Buffer<DT>;
template <ffi::DataType DT>
using RB = ffi::ResultBuffer<DT>;
using S32 = ffi::Buffer<ffi::S32>;

template <ffi::DataType DT>
static L0<ffi::NativeType<DT>> l0_params(S32 nbr, B<DT> ce, B<DT> rt, B<DT> u, S32 elem, B<DT> C1, B<DT> P1v,
                                         B<DT> P1d, B<DT> C2, B<DT> P2v, B<DT> P2d, S32 md, S32 yc, B<DT> scal,
                                         int64_t threads) {
  L0<ffi::NativeType<DT>> p;
  p.nbr = nbr.typed_data(); p.ce = ce.typed_data(); p.rt = rt.typed_data(); p.u = u.typed_data();
  p.elem = elem.typed_data(); p.C1 = C1.typed_data(); p.P1v = P1v.typed_data(); p.P1d = P1d.typed_data();
  p.C2 = C2.typed_data(); p.P2v = P2v.typed_data(); p.P2d = P2d.typed_data();
  p.md = md.typed_data(); p.yc = yc.typed_data(); p.spacing = scal.typed_data()[0];
  p.n = (int)nbr.dimensions()[0]; p.K = (int)nbr.dimensions()[1];
  p.nodes = (int)P1v.dimensions()[1];
  int E = 1;
  while (E * E < (int)C1.dimensions()[0]) ++E;
  p.E = E;
  p.threads = cpupin::nthreads(threads);
  return p;
}

#define L0_ARGS(DT) S32 nbr, B<DT> ce, B<DT> rt, B<DT> u, S32 elem, B<DT> C1, B<DT> P1v, B<DT> P1d, B<DT> C2, \
                    B<DT> P2v, B<DT> P2d, S32 md, S32 yc, B<DT> scal
#define L0_PASS nbr, ce, rt, u, elem, C1, P1v, P1d, C2, P2v, P2d, md, yc, scal
#define L0_BIND(DT) ffi::Ffi::Bind().Arg<S32>().Arg<B<DT>>().Arg<B<DT>>().Arg<B<DT>>().Arg<S32>()          \
                    .Arg<B<DT>>().Arg<B<DT>>().Arg<B<DT>>().Arg<B<DT>>().Arg<B<DT>>().Arg<B<DT>>() \
                    .Arg<S32>().Arg<S32>().Arg<B<DT>>()

template <ffi::DataType DT>
static ffi::Error L0BwdImpl(L0_ARGS(DT), B<DT> gpe, B<DT> gmev, RB<DT> gce, RB<DT> grt, RB<DT> gu, int64_t threads) {
  l0_backward(l0_params<DT>(L0_PASS, threads), gpe.typed_data(), gmev.typed_data(), gce->typed_data(),
              grt->typed_data(), gu->typed_data());
  return ffi::Error::Success();
}

template <ffi::DataType DT>
static ffi::Error RepImpl(S32 nbr, B<DT> r, S32 z, B<DT> ra, B<DT> rb, B<DT> cst, RB<DT> e, RB<DT> gr,
                          int64_t zmax, int64_t threads) {
  const int n = (int)nbr.dimensions()[0], K = (int)nbr.dimensions()[1];
  const int nk = (int)(ra.element_count() / (zmax * zmax));
  e->typed_data()[0] = repulsion(nbr.typed_data(), r.typed_data(), z.typed_data(), ra.typed_data(), rb.typed_data(),
                                 cst.typed_data(), n, K, (int)zmax, nk, cpupin::nthreads(threads), gr->typed_data());
  return ffi::Error::Success();
}

template <ffi::DataType PD, ffi::DataType DT>
static ffi::Error LrImpl(B<PD> R, B<PD> box, B<DT> q, B<DT> al, B<DT> c6, B<DT> phi_v, B<DT> phi_d,
                         B<DT> c6lr_v, B<DT> c6lr_d, B<DT> cst, RB<DT> e, RB<DT> gR, RB<DT> gW, RB<DT> gq, RB<DT> gal,
                         RB<DT> gc6, int64_t flags, int64_t threads) {
  using T = ffi::NativeType<DT>;
  const int n = (int)q.dimensions()[0];
  const int f = (int)flags;
  if ((f & 3) == 0 || n <= 0) {
    e->typed_data()[0] = T(0);
    std::fill_n(gW->typed_data(), 3, T(0));
    if (n > 0) {
      std::fill_n(gR->typed_data(), (size_t)3 * n, T(0));
      std::fill_n(gq->typed_data(), (size_t)n, T(0));
      std::fill_n(gal->typed_data(), (size_t)n, T(0));
      std::fill_n(gc6->typed_data(), (size_t)n, T(0));
    }
    return ffi::Error::Success();
  }
  LR<ffi::NativeType<PD>, T> p;
  p.R = R.typed_data(); p.box = box.typed_data(); p.tilted = box.element_count() == 6;
  p.q = q.typed_data(); p.al = al.typed_data(); p.c6 = c6.typed_data();
  p.phi_v = phi_v.typed_data(); p.phi_d = phi_d.typed_data(); p.c6lr_v = c6lr_v.typed_data();
  p.c6lr_d = c6lr_d.typed_data(); p.cst = cst.typed_data();
  p.n = n;
  p.nodes = (int)phi_v.dimensions()[0]; p.flags = f;
  p.threads = cpupin::nthreads(threads);
  e->typed_data()[0] = long_range(p, gR->typed_data(), gW->typed_data(), gq->typed_data(), gal->typed_data(),
                                  gc6->typed_data());
  return ffi::Error::Success();
}

#define DEFINE_LR(NAME, PD, DT)                                                                        \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(NAME, (LrImpl<PD, DT>),                                                \
      ffi::Ffi::Bind().Arg<B<PD>>().Arg<B<PD>>().Arg<B<DT>>().Arg<B<DT>>()                             \
          .Arg<B<DT>>().Arg<B<DT>>().Arg<B<DT>>().Arg<B<DT>>().Arg<B<DT>>().Arg<B<DT>>()               \
          .Ret<B<DT>>().Ret<B<DT>>().Ret<B<DT>>().Ret<B<DT>>().Ret<B<DT>>().Ret<B<DT>>()               \
          .Attr<int64_t>("flags").Attr<int64_t>("threads"));
DEFINE_LR(LrF32, ffi::F32, ffi::F32)
DEFINE_LR(LrF64, ffi::F64, ffi::F64)
DEFINE_LR(LrD32, ffi::F64, ffi::F32)

#define DEFINE_TERMS(SFX, DT)                                                                          \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(L0Bwd##SFX, L0BwdImpl<DT>,                                             \
      L0_BIND(DT).Arg<B<DT>>().Arg<B<DT>>().Ret<B<DT>>().Ret<B<DT>>().Ret<B<DT>>()                     \
          .Attr<int64_t>("threads"));                                                                   \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(Rep##SFX, RepImpl<DT>,                                                 \
      ffi::Ffi::Bind().Arg<S32>().Arg<B<DT>>().Arg<S32>().Arg<B<DT>>().Arg<B<DT>>().Arg<B<DT>>()       \
          .Ret<B<DT>>().Ret<B<DT>>().Attr<int64_t>("zmax").Attr<int64_t>("threads"));

DEFINE_TERMS(F32, ffi::F32)
DEFINE_TERMS(F64, ffi::F64)

template <ffi::DataType PD, ffi::DataType DT>
static Geo<ffi::NativeType<PD>, ffi::NativeType<DT>> geo_params(B<PD> R, B<PD> box, S32 nbr, S32 cnt, S32 rev,
                                                               S32 z, B<DT> rmin, B<DT> cst, int64_t zmax,
                                                               int64_t threads) {
  Geo<ffi::NativeType<PD>, ffi::NativeType<DT>> p;
  p.R = R.typed_data(); p.box = box.typed_data(); p.nbr = nbr.typed_data(); p.cnt = cnt.typed_data();
  p.rev = rev.typed_data(); p.z = z.typed_data(); p.rmin = rmin.typed_data(); p.cst = cst.typed_data();
  p.n = (int)nbr.dimensions()[0]; p.K = (int)nbr.dimensions()[1]; p.zmax = (int)zmax;
  p.tilted = box.element_count() == 6;
  p.threads = cpupin::nthreads(threads);
  return p;
}

template <ffi::DataType PD, ffi::DataType DT>
static ffi::Error GeoXBwdImpl(B<PD> R, B<PD> box, S32 nbr, S32 cnt, S32 rev, S32 z, B<DT> rmin, B<DT> cst, B<DT> grr,
                              ffi::RemainingArgs sets, RB<DT> gR, RB<DT> gL, int64_t zmax, int64_t threads) {
  using T = ffi::NativeType<DT>;
  SlotCot<T> cot;
  const size_t m = sets.size();
  if (m == 0 || m % 3 || m / 3 > (size_t)SlotCot<T>::MAXC)
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "geo: 1 to 8 sets of (ce, rt, u) cotangents");
  const size_t slots = nbr.element_count();
  for (size_t k = 0; k < m; ++k) {
    auto b = sets.get<B<DT>>(k);
    if (b.has_error()) return b.error();
    if (b->element_count() != (k % 3 == 2 ? 3 * slots : slots))
      return ffi::Error(ffi::ErrorCode::kInvalidArgument, "geo: a cotangent does not fit the rows");
    const T* d = b->typed_data();
    (k % 3 == 0 ? cot.ce : k % 3 == 1 ? cot.rt : cot.u)[k / 3] = d;
  }
  cot.nc = (int)(m / 3);
  geo_backward(geo_params<PD, DT>(R, box, nbr, cnt, rev, z, rmin, cst, zmax, threads), cot, grr.typed_data(),
               gR->typed_data(), gL->typed_data());
  return ffi::Error::Success();
}

template <ffi::DataType PD, ffi::DataType DT>
static ffi::Error GeoL0FwdImpl(B<PD> R, B<PD> box, S32 nbr, S32 cnt, S32 rev, S32 z, B<DT> rmin, B<DT> cst, S32 elem,
                               B<DT> C1, B<DT> P1v, B<DT> P1d, B<DT> C2, B<DT> P2v, B<DT> P2d, S32 md, S32 yc,
                               B<DT> scal, RB<DT> ce, RB<DT> rt, RB<DT> u, RB<DT> rr, RB<DT> pe, RB<DT> mev,
                               int64_t zmax, int64_t threads) {
  const auto gp = geo_params<PD, DT>(R, box, nbr, cnt, rev, z, rmin, cst, zmax, threads);
  // layer 0 reads the geometry's outputs (l0_params takes buffers: its ce, rt, u set after)
  auto q = l0_params<DT>(nbr, B<DT>(*ce), B<DT>(*rt), B<DT>(*u), elem, C1, P1v, P1d, C2, P2v, P2d, md, yc, scal,
                         threads);
  if ((size_t)q.E * q.E != C1.dimensions()[0] || pe->element_count() != (size_t)q.n * q.E * NH)
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "geol0: the tables do not fit");
  geo_l0_forward(gp, q, ce->typed_data(), rt->typed_data(), u->typed_data(), rr->typed_data(), pe->typed_data(),
                 mev->typed_data());
  return ffi::Error::Success();
}

#define GEO_BIND(PD, DT) ffi::Ffi::Bind().Arg<B<PD>>().Arg<B<PD>>().Arg<S32>().Arg<S32>().Arg<S32>().Arg<S32>() \
                             .Arg<B<DT>>().Arg<B<DT>>()
#define DEFINE_GEO(SFX, PD, DT)                                                                        \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(GeoXBwd##SFX, (GeoXBwdImpl<PD, DT>), GEO_BIND(PD, DT)                  \
      .Arg<B<DT>>().RemainingArgs().Ret<B<DT>>().Ret<B<DT>>()                                         \
      .Attr<int64_t>("zmax").Attr<int64_t>("threads"));                                                \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(GeoL0Fwd##SFX, (GeoL0FwdImpl<PD, DT>), GEO_BIND(PD, DT)                \
      .Arg<S32>().Arg<B<DT>>().Arg<B<DT>>().Arg<B<DT>>().Arg<B<DT>>().Arg<B<DT>>().Arg<B<DT>>()        \
      .Arg<S32>().Arg<S32>().Arg<B<DT>>()                                                              \
      .Ret<B<DT>>().Ret<B<DT>>().Ret<B<DT>>().Ret<B<DT>>().Ret<B<DT>>().Ret<B<DT>>()                   \
      .Attr<int64_t>("zmax").Attr<int64_t>("threads"));
DEFINE_GEO(F32, ffi::F32, ffi::F32)
DEFINE_GEO(F64, ffi::F64, ffi::F64)
DEFINE_GEO(D32, ffi::F64, ffi::F32)
