// PME/P3M particle-mesh steps for the CPU engine (engine._pme_mesh's spread and gather, jaxpme's
// 4-point Lagrange PME or 4-node cardinal cubic B-spline P3M interpolation): the weights w spread
// onto the mesh (OpenMP over slabs of x planes, each thread writing its own), and at each atom
// the mesh potential and its gradient gathered (OpenMP over atoms). Positions (PT) in the box's
// unit; the mesh periodic, positions need not be wrapped. The box: three sides, or a tilted cell's
// six numbers (cells.h). There the mesh runs along the lattice vectors, so the atoms are spread
// from their positions with the tilt taken out (fractional coordinates times the three sides, a
// shear: the volume the same), and the gradient gathered there is turned back (Shear).
#include "omp_shim.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "fft.h"
#include "pin.h"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

// v mod n in [0, n) (n > 0): a mask for n a power of two (the meshes' sides), else one remainder:
// not lagrange4's 12 64-bit remainders an atom (and the spread's one an atom per slab). 12k water,
// both meshes, medians of 3: 1.67 -> 1.63 ms on 32 cores, 1.85 -> 1.73 on 32 + 32
static inline int wrap_mod(long v, int n) {
  if ((n & (n - 1)) == 0) return (int)(v & (long)(n - 1));
  const long r = v % n;
  return (int)(r < 0 ? r + n : r);
}

// mesh indices and weights (and d/du) along one axis at mesh coordinate u (engine._lagrange4 / _bspline4)
template <bool BSPLINE, typename PT, typename T>
static inline void interp4(PT u, int n, int* idx, T* w, T* dw) {
  const PT i0 = BSPLINE ? std::floor(u + PT(0.5)) : std::floor(u);
  const T x = (T)(BSPLINE ? (u - i0) : (u - (i0 + PT(0.5))));
  const T x2 = x * x, x3 = x2 * x;
  if constexpr (BSPLINE) {
    w[0] = (T(1) - T(6) * x + T(12) * x2 - T(8) * x3) / T(48);
    w[1] = (T(23) - T(30) * x - T(12) * x2 + T(24) * x3) / T(48);
    w[2] = (T(23) + T(30) * x - T(12) * x2 - T(24) * x3) / T(48);
    w[3] = (T(1) + T(6) * x + T(12) * x2 + T(8) * x3) / T(48);
    if (dw) {
      dw[0] = (T(-6) + T(24) * x - T(24) * x2) / T(48);
      dw[1] = (T(-30) - T(24) * x + T(72) * x2) / T(48);
      dw[2] = (T(30) - T(24) * x - T(72) * x2) / T(48);
      dw[3] = (T(6) + T(24) * x + T(24) * x2) / T(48);
    }
  } else {
    w[0] = (T(-3) + T(2) * x + T(12) * x2 - T(8) * x3) / T(48);
    w[1] = (T(27) - T(54) * x - T(12) * x2 + T(24) * x3) / T(48);
    w[2] = (T(27) + T(54) * x - T(12) * x2 - T(24) * x3) / T(48);
    w[3] = (T(-3) - T(2) * x + T(12) * x2 + T(8) * x3) / T(48);
    if (dw) {
      dw[0] = (T(2) + T(24) * x - T(24) * x2) / T(48);
      dw[1] = (T(-54) - T(24) * x + T(72) * x2) / T(48);
      dw[2] = (T(54) - T(24) * x - T(72) * x2) / T(48);
      dw[3] = (T(-2) + T(24) * x + T(24) * x2) / T(48);
    }
  }
  const int b = wrap_mod((long)i0 - (BSPLINE ? 2 : 1), n);
  for (int t = 0; t < 4; ++t) idx[t] = wrap_mod((long)b + t, n);
}

#ifndef PME_SERIAL
#define PME_SERIAL 2048                       // fewer atoms: one thread, no parallel region
#endif

// the threads for n atoms: all of them, or (under PME_SERIAL atoms, where waking them costs
// more than the work) none but this one. Never a count in between: a smaller team than the
// other kernels' makes the OpenMP runtime end its other threads and start them again after.
static inline int pme_threads(int64_t threads, int n) {
  return n < PME_SERIAL ? 1 : cpupin::nthreads(threads);
}

template <ffi::DataType DT>
using B = ffi::Buffer<DT>;
template <ffi::DataType DT>
using RB = ffi::ResultBuffer<DT>;

// the weights spread onto the mesh, its x planes in slabs, a slab per thread: each thread
// zeroes its planes and adds the atoms whose 4 planes reach into them, into its own planes only,
// so no two threads write a point (each atom's first x plane found once, before). Every point's
// sum runs over the atoms in their order, whatever the number of threads.
template <typename PT>
static inline int first_plane(const PT* r, int i, PT sc0, int n0, PT shift, long off) {
  return wrap_mod((long)std::floor(r[3 * i] * sc0 + shift) - off, n0);
}

template <typename T> struct V4T;
template <> struct V4T<float> { typedef float v __attribute__((vector_size(16))); };
template <> struct V4T<double> { typedef double v __attribute__((vector_size(32))); };
template <typename T> using V4 = typename V4T<T>::v;

template <bool BSPLINE, typename PT, typename T>
static void spread_slab(const PT* pos, const T* wt, const PT* sc, const int* N,
                        const int* poff, const int* pord, T* rho, int t, int nth) {
  const int ns = std::max(1, std::min(nth, N[0]));
  if (t >= ns) return;
  const size_t plane = (size_t)N[1] * N[2];
  const int p0 = (int)((long)t * N[0] / ns), p1 = (int)((long)(t + 1) * N[0] / ns), th = p1 - p0;
  std::memset(rho + (size_t)p0 * plane, 0, sizeof(T) * plane * th);
  const int lo_p = ((p0 - 3) % N[0] + N[0]) % N[0], npl = std::min(th + 3, N[0]);
  for (int d = 0; d < npl; ++d) {
    const int fp = (lo_p + d) % N[0];
    for (int q_ = poff[fp]; q_ < poff[fp + 1]; ++q_) {
      const int i = pord[q_];
      int ix[4], iy[4], iz[4];
      T wx[4], wy[4], wz[4];
      interp4<BSPLINE, PT, T>(pos[3 * i] * sc[0], N[0], ix, wx, nullptr);
      interp4<BSPLINE, PT, T>(pos[3 * i + 1] * sc[1], N[1], iy, wy, nullptr);
      interp4<BSPLINE, PT, T>(pos[3 * i + 2] * sc[2], N[2], iz, wz, nullptr);
      const T qv = wt[i];
      const bool zrun = iz[0] + 3 < N[2];
      V4<T> vwz;
      __builtin_memcpy(&vwz, wz, sizeof(vwz));
      for (int a = 0; a < 4; ++a) {
        if ((unsigned)(ix[a] - p0) >= (unsigned)th) continue;
        T* pl = rho + (size_t)ix[a] * plane;
        const T qa = qv * wx[a];
        for (int b = 0; b < 4; ++b) {
          const T qab = qa * wy[b];
          T* row = pl + (size_t)iy[b] * N[2];
          if (zrun) {
            T* rz = row + iz[0];
            V4<T> cur;
            __builtin_memcpy(&cur, rz, sizeof(cur));
            cur += qab * vwz;
            __builtin_memcpy(rz, &cur, sizeof(cur));
          } else {
            for (int c_ = 0; c_ < 4; ++c_) row[iz[c_]] += qab * wz[c_];
          }
        }
      }
    }
  }
}

template <bool BSPLINE, typename PT, typename T>
static inline void gather_one(const PT* r, const T* m, const PT* sc, const int* N, T inv_v, int i,
                              T& o, T& ox, T& oy, T& oz) {
  int ix[4], iy[4], iz[4];
  T wx[4], wy[4], wz[4], dx[4], dy[4], dz[4];
  interp4<BSPLINE, PT, T>(r[3 * i] * sc[0], N[0], ix, wx, dx);
  interp4<BSPLINE, PT, T>(r[3 * i + 1] * sc[1], N[1], iy, wy, dy);
  interp4<BSPLINE, PT, T>(r[3 * i + 2] * sc[2], N[2], iz, wz, dz);
  const bool zrun = iz[0] + 3 < N[2];
  V4<T> S{}, Sx{}, Sy{};
  for (int a = 0; a < 4; ++a)
    for (int b = 0; b < 4; ++b) {
      const T* row = m + ((size_t)ix[a] * N[1] + iy[b]) * N[2];
      V4<T> g;
      if (zrun) {
        __builtin_memcpy(&g, row + iz[0], sizeof(g));
      } else {
        for (int c = 0; c < 4; ++c) g[c] = row[iz[c]];
      }
      S += (wx[a] * wy[b]) * g;
      Sx += (dx[a] * wy[b]) * g;
      Sy += (wx[a] * dy[b]) * g;
    }
  T s = 0, sx = 0, sy = 0, sz = 0;
  for (int c = 0; c < 4; ++c) {
    s += wz[c] * S[c];
    sx += wz[c] * Sx[c];
    sy += wz[c] * Sy[c];
    sz += dz[c] * S[c];
  }
  o = s * inv_v;
  ox = sx * (T)sc[0] * inv_v;
  oy = sy * (T)sc[1] * inv_v;
  oz = sz * (T)sc[2] * inv_v;
}

// a tilted cell's xy / Ly, xz / Lz and yz / Lz (all 0 in an orthorhombic box, never used there)
template <typename PT>
struct Shear {
  bool on = false;
  PT xy = 0, xz = 0, yz = 0;
  // the position with the tilt taken out
  inline void out(PT* r) const {
    r[1] -= yz * r[2];
    r[0] -= xy * r[1] + xz * r[2];
  }
  // a gradient by those positions as one by the atom's
  template <typename T>
  inline void back(T& gx, T& gy, T& gz) const {
    gy -= (T)xy * gx;
    gz -= (T)yz * gy + (T)xz * gx;
  }
};

template <bool BSPLINE, typename PT, typename T>
static void gather_blocks(const PT* pos, const T* pot, const PT* sc, const int* N, T inv_v, const Shear<PT>& shear,
                          const T* wt, T self, T bgw, T half_sign, T sign, T neg_sign,
                          T* og, T* of, double* esum, int n, int blk, int lo, int hi) {
  for (int b = lo; b < hi; ++b) {
    double se = 0;
    for (int i = b * blk; i < std::min(n, (b + 1) * blk); ++i) {
      T ph, gxi, gyi, gzi;
      gather_one<BSPLINE, PT, T>(pos, pot, sc, N, inv_v, i, ph, gxi, gyi, gzi);
      const T p2 = ph - self * wt[i] - bgw;
      se += (double)(half_sign * wt[i] * p2);
      og[i] = sign * p2;
      if (shear.on) shear.back(gxi, gyi, gzi);
      const T sw = neg_sign * wt[i];
      of[3 * i] = sw * gxi; of[3 * i + 1] = sw * gyi; of[3 * i + 2] = sw * gzi;
    }
    esum[b] = se;
  }
}
#ifndef PME_FFT_SERIAL
#define PME_FFT_SERIAL 32768
#endif
// the FFTs on one thread for meshes under PME_FFT_SERIAL points ($SO3LR_PME_FFT_SERIAL), where
// waking the team costs more than it saves
static inline int64_t pme_fft_serial() {
  static const int64_t v = cpupin::env_int("SO3LR_PME_FFT_SERIAL", PME_FFT_SERIAL);
  return v;
}
// The mesh and the half spectrum use cpupin::KeptBuf (pin.h): per-thread mmap buffers kept and
// grown across calls so nothing allocates per call and pages stay on their first-touch NUMA nodes.
// The twiddles of a length-n transform, the calling thread's (made once per length):
template <typename T>
static inline const Tw<T>& tw_kept(int n) {
  static thread_local std::vector<std::unique_ptr<Tw<T>>> kept;
  static thread_local std::vector<int> lens;
  for (size_t q = 0; q < lens.size(); ++q)
    if (lens[q] == n) return *kept[q];
  lens.push_back(n);
  kept.emplace_back(new Tw<T>(n));
  return *kept.back();
}

template <ffi::DataType PD, ffi::DataType DT>
static ffi::Error PmeMeshImpl(B<PD> R, B<PD> eps, B<PD> L0, B<DT> w, B<DT> K, B<DT> dK, B<PD> cst, RB<DT> e2,
                              RB<DT> gw, RB<DT> frc, RB<DT> ds, int64_t n0, int64_t n1, int64_t n2, int64_t threads,
                              int64_t strain, int64_t bspline) {
  const bool use_bspline = bspline != 0;
  using PT = ffi::NativeType<PD>;
  using T = ffi::NativeType<DT>;
  using V = typename FV<T>::v;
  const PT fp_shift = use_bspline ? PT(0.5) : PT(0);
  const long fp_off = use_bspline ? 2 : 1;
  constexpr int FW = FV<T>::W;
  const int n = (int)w.dimensions()[0], m2 = (int)n2 / 2 + 1;
  // the half spectrum's rows padded to whole vectors of lanes (m2p values, zeros past m2), on cache
  // lines' starts: an axis pass's block of FW lines is then one cache line per value along the
  // line (with rows of m2 = 65 values most blocks spanned two), loaded and stored with fft.h's
  // Deint. 12k water, both meshes, medians of 3: 1.88 -> 1.67 ms on 32 cores, 2.05 -> 1.85 on
  // 32 + 32
  const int m2p = (m2 + FW - 1) / FW * FW;
  const size_t nh = (size_t)n0 * n1 * m2, nm = (size_t)n0 * n1 * n2, nhp = (size_t)n0 * n1 * m2p;
  if (K.element_count() != nh || (strain && dK.element_count() != nh) || cst.element_count() != 7)
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "pme: the kernel does not fit the mesh");
  // the team: one thread for few atoms on a small mesh, else all of them; the FFTs' threads: the
  // team (the threads the region has), or for meshes under pme_fft_serial points its first one (a
  // mesh of that size has its FFTs threaded at any atom count, as before)
  const bool small_mesh = (int64_t)nm < pme_fft_serial();
  const int nt = small_mesh ? pme_threads(threads, n) : cpupin::nthreads(threads);
  const int N[3] = {(int)n0, (int)n1, (int)n2};
  const PT* c = cst.typed_data();
  const PT* e = eps.typed_data();
  PT L[3], Lk[3];
  for (int a = 0; a < 3; ++a) {
    L[a] = L0.typed_data()[a] * (PT(1) + e[a]);
    Lk[a] = L[a] / c[6];
  }
  // a tilted cell (strained: x components by 1 + e[0], y by 1 + e[1])
  Shear<PT> shear;
  T txy = 0, txz = 0, tyz = 0;                 // its tilts in the kernel's unit
  if (L0.element_count() == 6) {
    const PT* t = L0.typed_data() + 3;
    const PT xy = t[0] * (PT(1) + e[0]), xz = t[1] * (PT(1) + e[0]), yz = t[2] * (PT(1) + e[1]);
    shear.on = true;
    shear.xy = xy / L[1]; shear.xz = xz / L[2]; shear.yz = yz / L[2];
    txy = (T)(xy / c[6]); txz = (T)(xz / c[6]); tyz = (T)(yz / c[6]);
  }
  const PT sc[3] = {PT(n0) / L[0], PT(n1) / L[1], PT(n2) / L[2]};
  const T inv_v = (T)(PT(1) / (Lk[0] * Lk[1] * Lk[2]));
  const PT* r = R.typed_data();
  const T* wt = w.typed_data();
  static thread_local cpupin::KeptBuf mesh_buf, spec_buf, pos_buf, first_buf, pord_buf, poff_buf, phist_buf;
  PT* const pos = pos_buf.get<PT>(3 * (size_t)std::max(n, 1));
  int* const first = first_buf.get<int>((size_t)std::max(n, 1));
  int* const pord = pord_buf.get<int>((size_t)std::max(n, 1));
  int* const poff = poff_buf.get<int>((size_t)n0 + 1);
  int* const phist = phist_buf.get<int>((size_t)nt * (size_t)n0);
  T* const mesh_p = mesh_buf.get<T>(nm);         // the charges, then the potential
  T* const spec_p = spec_buf.get<T>(2 * nhp);    // the half spectrum
  T* rho = mesh_p;
  T* pot = rho;                               // (the charges are spent by then)
  std::complex<T>* X = reinterpret_cast<std::complex<T>*>(spec_p);
  const Tw<T>&w0 = tw_kept<T>((int)n0), &w1 = tw_kept<T>((int)n1), &wh = tw_kept<T>((int)n2 / 2),
              &wn = tw_kept<T>((int)n2);
  const T* Kp = K.typed_data();
  const T* dKp = dK.typed_data();
  auto wave = [](int i, int nn) {                   // numpy's fftfreq(nn) nn, times 2 pi, in T
    return (T)(2.0 * M_PI * (i < (nn + 1) / 2 ? i : i - nn));
  };
  auto freq = [&](int i, int nn, PT lk) {
    const T k = wave(i, nn) / (T)lk;
    return k * k;
  };
  const int lines0 = (int)(n1 * m2p);
  const size_t st0 = (size_t)n1 * m2p;
  const int nblk0 = (lines0 + FW - 1) / FW;
  static thread_local cpupin::KeptBuf part_buf, wsum_buf, esum_buf;
  double* const part = strain ? part_buf.get<double>((size_t)std::max(nblk0, 1) * 4) : nullptr;
  // the per-atom terms' sums by fixed blocks of atoms (the same sums on any threads)
  constexpr int BLK = 256;
  const int nb = (n + BLK - 1) / BLK;
  double* const wsum = wsum_buf.get<double>((size_t)std::max(nb, 1));
  double* const esum = esum_buf.get<double>((size_t)std::max(nb, 1));
  const T half_sign = (T)c[0], sign = (T)c[1], neg_sign = (T)c[2], self = (T)c[3], two_bg = (T)c[4];
  T* og = gw->typed_data();
  T* of = frc->typed_data();
  // the team's barrier (its waits spin a while: under pme_fft_serial points the others wait for the
  // one thread's FFTs, ~0.1-1 ms).
  constexpr int PME_SPIN = cpupin::PME_BARRIER_SPIN;
  cpupin::Barrier all;
  // the FFT passes' claim cursors (fft.h's Team: 5 passes) and the team's sockets
  static thread_local std::unique_ptr<FftCur[]> fcur_kept;
  static thread_local size_t fcur_cap = 0;
  const size_t nfcur = nt > 1 ? (size_t)5 * nt : 0;
  if (nfcur > fcur_cap) { fcur_kept.reset(new FftCur[nfcur]); fcur_cap = nfcur; }
  FftCur* const fcur = fcur_kept.get();
  for (size_t q = 0; q < nfcur; ++q) fcur[q].v.store(0, std::memory_order_relaxed);
  const std::vector<int> fpkg = cpupin::team_pkgs(nt);
  // thread t of a team of nth (nth 1: no region, no barriers)
  auto mesh_all = [&](int t, int nth) {
    int lo, hi;
    cpupin::run_atoms(n, t, nth, lo, hi);          // (pin.h: the attention's split)
    int* const myh = phist + (size_t)t * N[0];
    std::memset(myh, 0, sizeof(int) * N[0]);
    for (int i = lo; i < hi; ++i) {
      for (int a = 0; a < 3; ++a) pos[3 * i + a] = r[3 * i + a] * (PT(1) + e[a]);
      if (shear.on) shear.out(pos + 3 * (size_t)i);
      const int fp = first_plane(pos, i, sc[0], N[0], fp_shift, fp_off);
      first[i] = fp;
      ++myh[fp];
    }
    cpupin::run_blocks(n, BLK, t, nth, lo, hi);
    for (int b = lo; b < hi; ++b) {
      double s = 0;
      for (int i = b * BLK; i < std::min(n, (b + 1) * BLK); ++i) s += (double)wt[i];
      wsum[b] = s;
    }
    all.wait(nth, PME_SPIN);
    if (t == 0) {
      int acc = 0;
      for (int pl = 0; pl < N[0]; ++pl) {
        poff[pl] = acc;
        for (int u = 0; u < nth; ++u) {
          int& h = phist[(size_t)u * N[0] + pl];
          const int c_ = h;
          h = acc;
          acc += c_;
        }
      }
      poff[N[0]] = n;
    }
    all.wait(nth, PME_SPIN);
    cpupin::run_atoms(n, t, nth, lo, hi);
    for (int i = lo; i < hi; ++i) pord[myh[first[i]]++] = i;
    all.wait(nth, PME_SPIN);
    {                                         // bucketed spread: only atoms reaching slab t (in order per plane)
      (use_bspline ? spread_slab<true, PT, T> : spread_slab<false, PT, T>)(
          pos, wt, sc, N, poff, pord, rho, t, nth);
      all.wait(nth, PME_SPIN);
    }
    const int fk = small_mesh ? 1 : nth;
    Team tm{t, fk, &all, fk > 1 ? fcur : nullptr, fpkg.empty() ? nullptr : fpkg.data()};
    auto first1 = [&](int q) { return axis1_first(q, (int)n1, m2p); };
    // planes: the last axis and axis 1 one plane at a time (a task: its lines along the last axis,
    // then its columns, the plane in the thread's L2 between them), not two passes over the mesh
    // apart by a barrier; the same back (axis 1, then the last axis). 12k water, both meshes:
    // 2.19-2.23 -> 2.14-2.16 ms on 16 cores, 1.57 -> 1.53 on 32, 1.47 -> 1.44 on 32 + 32
    const bool planes = fk > 1 && (int)n1 % FW == 0;
    auto none = []() -> int& { static thread_local int d; return d; };
    if (planes) {
      tm.run((int)n0, 1, none, [&](int&, int i0) {
        rfft_last<T>(rho, X, (int)n0, (int)n1, (int)n2, Range{i0 * (int)n1, (i0 + 1) * (int)n1}, wh, wn, m2p);
        axis_pass<T>(X, (int)n1, (size_t)m2p, (int)(n0 * m2p), first1, w1, false, Range{i0 * m2p, (i0 + 1) * m2p});
      });
    } else {
      rfft_last<T>(rho, X, (int)n0, (int)n1, (int)n2, tm, wh, wn, m2p);
      axis_pass<T>(X, (int)n1, (size_t)m2p, (int)(n0 * m2p), first1, w1, false, tm);
    }
    // axis 0's lines (i1, k2) = c (k2 < m2p: the padded rows), FW a block (one i1, k2 from k20;
    // its first nv lanes' k2 below m2, the rest padding, zeros): forward, then per point the half
    // spectrum's s2 = wz |X|^2 with its sums (dK k_a^2 and K; strain only) and X *= K (K, dK: rows
    // of m2), then back
    tm.run(lines0, FW, [&]() -> Lanes<T>& { return lanes<T>((int)n0); }, [&](Lanes<T>& s, int c0) {
      V* re = s.re.data();
      V* im = s.im.data();
      const int nl = lines0 - c0 < FW ? lines0 - c0 : FW;
      const int ib1 = c0 / m2p, k20 = c0 % m2p, nv = std::min(nl, m2 - k20);
      size_t base[FW];
      for (int l = 0; l < FW; ++l) base[l] = (size_t)(c0 + (l < nl ? l : 0));
      lines_load<T>(X, base, nl, (int)n0, st0, re, im);
      fft_lanes<T>(re, im, (int)n0, w0, false);
      if (strain) {
        T ky2[FW], kz2[FW], wz[FW];
        for (int l = 0; l < nv; ++l) {
          const int i1 = ib1, k2 = k20 + l;
          ky2[l] = freq(i1, (int)n1, Lk[1]);
          const T kz = (T)(2.0 * M_PI * k2) / (T)Lk[2];
          kz2[l] = kz * kz;
          wz[l] = (k2 == 0 || 2 * k2 == (int)n2) ? T(1) : T(2);
        }
        double ax = 0, ay = 0, az = 0, ak = 0;
        for (int i0 = 0; i0 < (int)n0; ++i0) {
          if (shear.on) {                     // ky with kx's index too, kz with all three (engine._k2_axes)
            const T kx = wave(i0, (int)n0) / (T)Lk[0], ky = (wave(ib1, (int)n1) - txy * kx) / (T)Lk[1];
            for (int l = 0; l < nv; ++l) {
              const T kz = ((T)(2.0 * M_PI * (k20 + l)) - txz * kx - tyz * ky) / (T)Lk[2];
              ky2[l] = ky * ky; kz2[l] = kz * kz;
            }
          }
          const T kx2 = freq(i0, (int)n0, Lk[0]);
          const size_t row = ((size_t)i0 * n1 + ib1) * m2 + k20;
          for (int l = 0; l < nv; ++l) {
            const T xr = re[i0][l], xi = im[i0][l];
            const T s2 = wz[l] * (xr * xr + xi * xi);
            const T kd = Kp[row + l], dk = dKp[row + l];
            const T sd = s2 * dk;
            ax += (double)(sd * kx2); ay += (double)(sd * ky2[l]); az += (double)(sd * kz2[l]); ak += (double)(s2 * kd);
            re[i0][l] = xr * kd; im[i0][l] = xi * kd;
          }
        }
        double* pp = part + (size_t)(c0 / FW) * 4;
        pp[0] = ax; pp[1] = ay; pp[2] = az; pp[3] = ak;
      } else if (nv == FW) {                  // a whole vector of K a value (the same products)
        for (int i0 = 0; i0 < (int)n0; ++i0) {
          V kd;
          std::memcpy(&kd, Kp + ((size_t)i0 * n1 + ib1) * m2 + k20, sizeof(V));
          re[i0] = re[i0] * kd; im[i0] = im[i0] * kd;
        }
      } else {
        for (int i0 = 0; i0 < (int)n0; ++i0) {
          const size_t row = ((size_t)i0 * n1 + ib1) * m2 + k20;
          for (int l = 0; l < nv; ++l) {
            const T kd = Kp[row + l];
            re[i0][l] = re[i0][l] * kd; im[i0][l] = im[i0][l] * kd;
          }
        }
      }
      fft_lanes<T>(re, im, (int)n0, w0, true);
      lines_store<T>(X, base, nl, (int)n0, st0, re, im);
    });
    if (planes) {
      tm.run((int)n0, 1, none, [&](int&, int i0) {
        axis_pass<T>(X, (int)n1, (size_t)m2p, (int)(n0 * m2p), first1, w1, true, Range{i0 * m2p, (i0 + 1) * m2p});
        irfft_last<T>(X, pot, (int)n0, (int)n1, (int)n2, Range{i0 * (int)n1, (i0 + 1) * (int)n1}, wh, wn, m2p);
      });
    } else {
      axis_pass<T>(X, (int)n1, (size_t)m2p, (int)(n0 * m2p), first1, w1, true, tm);
      irfft_last<T>(X, pot, (int)n0, (int)n1, (int)n2, tm, wh, wn, m2p);
    }
    if (fk < nth) all.wait(nth, PME_SPIN);      // the potential whole (fk = nth: the pass's barrier was the team's)
    // fused gather + per-atom terms (wsum already complete from phase 1; no pg buffer or extra barrier)
    double Wd = 0;
    for (int b = 0; b < nb; ++b) Wd += wsum[b];
    const T W = (T)Wd;
    const T bgw = two_bg * W * inv_v;
    cpupin::run_blocks(n, BLK, t, nth, lo, hi);
    (use_bspline ? gather_blocks<true, PT, T> : gather_blocks<false, PT, T>)(
        pos, pot, sc, N, inv_v, shear, wt, self, bgw, half_sign, sign, neg_sign, og, of, esum, n, BLK, lo, hi);
  };
  if (nt == 1) {
    mesh_all(0, 1);
  } else {
    const cpupin::Plan& pins = cpupin::plan(nt);
    par::run(nt, [&](int t, int nth) {
      cpupin::pin(pins, t);
      mesh_all(t, nth);
    });
  }
  double Wd = 0, Ed = 0;
  for (int b = 0; b < nb; ++b) { Wd += wsum[b]; Ed += esum[b]; }
  e2->typed_data()[0] = (T)Ed;
  e2->typed_data()[1] = (T)(Ed - (double)(T)Ed);
  double sx = 0, sy = 0, sz = 0, sk = 0;
  for (int b = 0; strain && b < nblk0; ++b) {
    sx += part[4 * b]; sy += part[4 * b + 1]; sz += part[4 * b + 2]; sk += part[4 * b + 3];
  }
  const T W = (T)Wd, sign_bg = (T)c[5];
  const T vk = (T)sk, va[3] = {(T)sx, (T)sy, (T)sz};
  const T bgs = sign_bg * W * W * inv_v;
  for (int a = 0; a < 3; ++a) {
    const T vir = (T(-2) * va[a] - vk) * inv_v;
    ds->typed_data()[a] = strain ? half_sign * vir + bgs : T(0);
  }
  return ffi::Error::Success();
}

#define DEFINE_PME(SFX, PD, DT)                                                                        \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(PmeMesh##SFX, (PmeMeshImpl<PD, DT>),                                   \
      ffi::Ffi::Bind().Arg<B<PD>>().Arg<B<PD>>().Arg<B<PD>>().Arg<B<DT>>().Arg<B<DT>>().Arg<B<DT>>()   \
          .Arg<B<PD>>().Ret<B<DT>>().Ret<B<DT>>().Ret<B<DT>>().Ret<B<DT>>()                            \
          .Attr<int64_t>("n0").Attr<int64_t>("n1").Attr<int64_t>("n2").Attr<int64_t>("threads")        \
          .Attr<int64_t>("strain").Attr<int64_t>("bspline"));
DEFINE_PME(F32, ffi::F32, ffi::F32)
DEFINE_PME(F64, ffi::F64, ffi::F64)
DEFINE_PME(D32, ffi::F64, ffi::F32)
