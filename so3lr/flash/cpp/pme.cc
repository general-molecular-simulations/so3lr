// PME's particle-mesh steps for the CPU engine (engine._pme_mesh's spread and gather, jaxpme's
// 4-point Lagrange interpolation): the weights w spread onto the mesh (OpenMP over slabs of x
// planes, each thread writing its own), and at each atom the mesh potential and its gradient
// gathered (OpenMP over atoms). Positions (PT) in the box's unit; the mesh periodic, positions
// need not be wrapped.
#include "omp_shim.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <memory>
#include <sys/mman.h>
#include <new>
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

// mesh indices and weights (and d/du) along one axis at mesh coordinate u (engine._lagrange4)
template <typename PT, typename T>
static inline void lagrange4(PT u, int n, int* idx, T* w, T* dw) {
  const PT i0 = std::floor(u);
  const T x = (T)(u - (i0 + PT(0.5)));
  const T x2 = x * x, x3 = x2 * x;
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
  const int b = wrap_mod((long)i0 - 1, n);
  for (int t = 0; t < 4; ++t) idx[t] = b + t < n ? b + t : b + t - n;
}

#ifndef PME_SERIAL
#define PME_SERIAL 2048                       // fewer atoms: one thread, no parallel region
#endif

// the threads for n atoms: all of them, or (under PME_SERIAL atoms, where waking them costs
// more than the work) none but this one. Never a count in between: a smaller team than the
// other kernels' makes the OpenMP runtime end its other threads and start them again after.
static inline int pme_threads(int64_t threads, int n) {
  return n < PME_SERIAL ? 1 : (threads > 0 ? (int)threads : omp_get_max_threads());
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
static inline int first_plane(const PT* r, int i, PT sc0, int n0) {
  return wrap_mod((long)std::floor(r[3 * i] * sc0) - 1, n0);
}

// slab sl of ns: its planes zeroed, then the atoms that reach into them added
template <typename PT, typename T>
static void spread_slab(const PT* r, const T* wt, const PT* sc, const int* first, T* m, int n, const int* N, int sl,
                        int ns) {
  const size_t plane = (size_t)N[1] * N[2];
  const int p0 = (int)((long)sl * N[0] / ns), p1 = (int)((long)(sl + 1) * N[0] / ns), th = p1 - p0;
  std::memset(m + (size_t)p0 * plane, 0, sizeof(T) * plane * th);
  const int lo = ((p0 - 3) % N[0] + N[0]) % N[0], nb = std::min(th + 3, N[0]);   // the first planes that reach it
  for (int i = 0; i < n; ++i) {
    int d = first[i] - lo;
    if (d < 0) d += N[0];
    if (d >= nb) continue;
    int ix[4], iy[4], iz[4];
    T wx[4], wy[4], wz[4];
    lagrange4<PT, T>(r[3 * i] * sc[0], N[0], ix, wx, nullptr);
    lagrange4<PT, T>(r[3 * i + 1] * sc[1], N[1], iy, wy, nullptr);
    lagrange4<PT, T>(r[3 * i + 2] * sc[2], N[2], iz, wz, nullptr);
    const T q = wt[i];
    const bool zrun = iz[0] + 3 < N[2];
    for (int a = 0; a < 4; ++a) {
      if ((unsigned)(ix[a] - p0) >= (unsigned)th) continue;
      T* pl = m + (size_t)ix[a] * plane;
      for (int b = 0; b < 4; ++b) {
        const T qab = q * wx[a] * wy[b];
        T* row = pl + (size_t)iy[b] * N[2];
        if (zrun) {
          T* rz = row + iz[0];
          for (int c = 0; c < 4; ++c) rz[c] += qab * wz[c];
        } else {
          for (int c = 0; c < 4; ++c) row[iz[c]] += qab * wz[c];
        }
      }
    }
  }
}

template <typename PT, typename T>
static void spread(const PT* r, const T* wt, const PT* box, T* m, int n, int n0, int n1, int n2, int64_t threads) {
  const int N[3] = {n0, n1, n2};
  const PT sc[3] = {PT(n0) / box[0], PT(n1) / box[1], PT(n2) / box[2]};
  const int nt = pme_threads(threads, n);
  const int ns = std::max(1, std::min(nt, N[0]));      // (more slabs than threads: slower)
  std::unique_ptr<int[]> first(new int[n]);
  if (nt == 1) {
    for (int i = 0; i < n; ++i) first[i] = first_plane(r, i, sc[0], N[0]);
    spread_slab(r, wt, sc, first.get(), m, n, N, 0, 1);
    return;
  }
  const cpupin::Plan& pins = cpupin::plan(nt);
#pragma omp parallel num_threads(nt)
  {
    cpupin::pin(pins);
#pragma omp for schedule(dynamic, 1024)
    for (int i = 0; i < n; ++i) first[i] = first_plane(r, i, sc[0], N[0]);
#pragma omp for schedule(dynamic, 1)
    for (int sl = 0; sl < ns; ++sl) spread_slab(r, wt, sc, first.get(), m, n, N, sl, ns);
  }
}

template <ffi::DataType PD, ffi::DataType DT>
static ffi::Error SpreadImpl(B<PD> R, B<DT> w, B<PD> L, RB<DT> rho, int64_t n0, int64_t n1, int64_t n2,
                             int64_t threads) {
  spread(R.typed_data(), w.typed_data(), L.typed_data(), rho->typed_data(), (int)w.dimensions()[0], (int)n0,
         (int)n1, (int)n2, threads);
  return ffi::Error::Success();
}

// phi_i = sum W pot / V and d phi / d r_i (scale_a / V sum dW_a pot); scal = [1 / V]. Per atom
// the 4 z values of each of its 16 rows as a vector: S = sum_ab wx_a wy_b g_ab (and with dx_a,
// dy_b), then the z weights' dot products
template <typename T> struct V4T;
template <> struct V4T<float> { typedef float v __attribute__((vector_size(16))); };
template <> struct V4T<double> { typedef double v __attribute__((vector_size(32))); };
template <typename T> using V4 = typename V4T<T>::v;

template <typename PT, typename T>
static inline void gather_atom(const PT* r, const T* m, const PT* sc, const int* N, T inv_v, int i, T* o, T* ox, T* oy,
                               T* oz) {
  int ix[4], iy[4], iz[4];
  T wx[4], wy[4], wz[4], dx[4], dy[4], dz[4];
  lagrange4<PT, T>(r[3 * i] * sc[0], N[0], ix, wx, dx);
  lagrange4<PT, T>(r[3 * i + 1] * sc[1], N[1], iy, wy, dy);
  lagrange4<PT, T>(r[3 * i + 2] * sc[2], N[2], iz, wz, dz);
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
  o[i] = s * inv_v;
  ox[i] = sx * (T)sc[0] * inv_v;
  oy[i] = sy * (T)sc[1] * inv_v;
  oz[i] = sz * (T)sc[2] * inv_v;
}

template <typename PT, typename T>
static void gather(const PT* r, const T* m, const PT* box, T inv_v, int n, int n0, int n1, int n2, int64_t threads,
                   T* o, T* ox, T* oy, T* oz) {
  const int N[3] = {n0, n1, n2};
  const PT sc[3] = {PT(n0) / box[0], PT(n1) / box[1], PT(n2) / box[2]};
  const int nt = pme_threads(threads, n);
  if (nt == 1) {
    for (int i = 0; i < n; ++i) gather_atom(r, m, sc, N, inv_v, i, o, ox, oy, oz);
    return;
  }
  const cpupin::Plan& pins = cpupin::plan(nt);
#pragma omp parallel num_threads(nt)
  {
    cpupin::pin(pins);
#pragma omp for schedule(dynamic, 128)
    for (int i = 0; i < n; ++i) gather_atom(r, m, sc, N, inv_v, i, o, ox, oy, oz);
  }
}

template <ffi::DataType PD, ffi::DataType DT>
static ffi::Error GatherImpl(B<PD> R, B<DT> pot, B<PD> L, B<DT> scal, RB<DT> phi, RB<DT> gx, RB<DT> gy, RB<DT> gz,
                             int64_t n0, int64_t n1, int64_t n2, int64_t threads) {
  gather(R.typed_data(), pot.typed_data(), L.typed_data(), scal.typed_data()[0], (int)phi->dimensions()[0],
         (int)n0, (int)n1, (int)n2, threads, phi->typed_data(), gx->typed_data(), gy->typed_data(),
         gz->typed_data());
  return ffi::Error::Success();
}

// One PME mesh whole (CpuSO3LR._pme_part_cpp: the spread, rfftn, the k-space products and sums,
// irfftn, the gather and the per-atom terms after, which XLA ran as ~20 small ops between the
// kernels). Positions R and the box L0 scaled by 1 + eps here; Lk = L / kdiv the box in the
// potential's unit (k-vectors, volume), K and dK/dk^2 on the half spectrum (the box's). cst (as
// so3lr's Python numbers, rounded to T where XLA's ops did): 0.5 sign, sign, -sign, self
// correction, 2 bg, sign bg, kdiv. Out: E = sum 0.5 sign w pot2 as (hi, lo) (summed in double),
// dE/dw = sign pot2, the forces -sign w dphi/dR [n, 3], dE/d(strain) per axis (strain 0: not
// wanted, zeros: no virial sums, dK not read).
// The mesh's buffers are left uninitialised (every point is written before it is read: the
// spread's slabs zero their planes, each pass writes its lines), the potential in the charge
// mesh's place; the k-space product and its sums inside the axis-0 pass, between its forward and
// inverse FFTs (one pass over the spectrum, not three).
// One parallel region for the whole mesh, its phases (positions, first planes and weights' sums;
// the spread; each FFT pass; the gather; the per-atom terms) apart by barriers, not a region per
// phase: ~9 regions' fork and join a mesh, each also a team woken onto both sockets, had made PME
// slower on two sockets than on one (12k water, both meshes: 3.2 ms on 41 cores, 5.2 on 82; in one
// region 2.1 on 82; 98k: 16.4 -> 10.5 ms). The FFTs on fewer threads (the first k of the team,
// one socket) were slower still on both meshes at 12k and 98k.
// 32768 points (32^3): set when every FFT pass had a parallel region of its own (262144 then). In
// the one region the team is awake anyway, and threaded FFTs win from the smallest meshes tried:
// both meshes' calls a step, serial vs threaded (the CLI's default dispersion spacing: its mesh
// under 262144 points at 1.5k-6k water), 1.5k water on 8 cores 0.70 -> 0.48 ms, on
// 32 0.60 -> 0.32; 6k on 32 cores 2.2 -> 0.86, on 34 + 34 2.57 -> 0.89 (the step 27.7 -> 25.2 ms);
// threshold 32768 and 0 the same within noise (alternating, 2 rounds)
#ifndef PME_FFT_SERIAL
#define PME_FFT_SERIAL 32768
#endif
static inline int64_t env_int(const char* name, int64_t dflt) {
  const char* e = std::getenv(name);
  return e && *e ? (int64_t)std::atoll(e) : dflt;
}
// the FFTs on one thread for meshes under PME_FFT_SERIAL points ($SO3LR_PME_FFT_SERIAL), where
// waking the team costs more than it saves
static inline int64_t pme_fft_serial() {
  static const int64_t v = env_int("SO3LR_PME_FFT_SERIAL", PME_FFT_SERIAL);
  return v;
}
template <typename T>
struct Raw {                                  // an array left uninitialised
  std::unique_ptr<T[]> p;
  explicit Raw(size_t n) : p(new T[n > 0 ? n : 1]) {}
  T* get() const { return p.get(); }
};
// The mesh and the half spectrum: the calling thread's own buffers (kept, grown, never shrunk;
// contents left from the last call; mmap's pages, on cache lines' starts), not new ones a call
// from the heap: nothing allocated in a call, and the pages stay where the threads that first
// wrote them put them. With the twiddles kept too (tw_kept), 12k water, both meshes, medians of 3:
// 1.67 -> 1.57 ms on 32 cores, 1.82 -> 1.48 on 32 + 32 (which of the three gains how much: not
// measured). (Tried: MADV_HUGEPAGE on them, for the axis-0 pass's lines a page apart: no
// faster.) The server's thread runs every mesh: one pair of buffers
// (two meshes share them, one call after the other).
struct KeptBuf {
  void* p = nullptr;
  size_t cap = 0;
  KeptBuf() = default;
  KeptBuf(const KeptBuf&) = delete;
  KeptBuf& operator=(const KeptBuf&) = delete;
  ~KeptBuf() { if (p) munmap(p, cap); }
  void* get(size_t bytes) {
    if (bytes <= cap) return p;
    if (p) munmap(p, cap);
    p = nullptr;
    cap = 0;
    void* q = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (q == MAP_FAILED) throw std::bad_alloc();
    p = q;
    cap = bytes;
    return p;
  }
};
// the twiddles of a length-n transform, the calling thread's (made once per length)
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
                              int64_t strain) {
  using PT = ffi::NativeType<PD>;
  using T = ffi::NativeType<DT>;
  using V = typename FV<T>::v;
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
  const int nt = small_mesh ? pme_threads(threads, n) : (threads > 0 ? (int)threads : omp_get_max_threads());
  const int N[3] = {(int)n0, (int)n1, (int)n2};
  const PT* c = cst.typed_data();
  const PT* e = eps.typed_data();
  PT L[3], Lk[3];
  for (int a = 0; a < 3; ++a) {
    L[a] = L0.typed_data()[a] * (PT(1) + e[a]);
    Lk[a] = L[a] / c[6];
  }
  const PT sc[3] = {PT(n0) / L[0], PT(n1) / L[1], PT(n2) / L[2]};
  const T inv_v = (T)(PT(1) / (Lk[0] * Lk[1] * Lk[2]));
  const PT* r = R.typed_data();
  const T* wt = w.typed_data();
  Raw<PT> posb((size_t)3 * n);                // the positions scaled with the box (the mesh coordinates stay)
  Raw<int> firstb(n);
  static thread_local KeptBuf mesh_buf, spec_buf;
  T* const mesh_p = static_cast<T*>(mesh_buf.get(sizeof(T) * nm));     // the charges, then the potential
  T* const spec_p = static_cast<T*>(spec_buf.get(sizeof(T) * 2 * nhp)); // the half spectrum
  Raw<T> pg((size_t)4 * n);
  PT* pos = posb.get();
  int* first = firstb.get();
  T* rho = mesh_p;
  T* pot = rho;                               // (the charges are spent by then)
  std::complex<T>* X = reinterpret_cast<std::complex<T>*>(spec_p);
  T *phi = pg.get(), *gx = phi + n, *gy = gx + n, *gz = gy + n;
  const Tw<T>&w0 = tw_kept<T>((int)n0), &w1 = tw_kept<T>((int)n1), &wh = tw_kept<T>((int)n2 / 2),
              &wn = tw_kept<T>((int)n2);
  const T* Kp = K.typed_data();
  const T* dKp = dK.typed_data();
  auto freq = [](int i, int nn, PT lk) {            // numpy's fftfreq(nn) nn, 2 pi / Lk, in T
    const int mm = i < (nn + 1) / 2 ? i : i - nn;
    const T k = (T)(2.0 * M_PI * mm) / (T)lk;
    return k * k;
  };
  const int lines0 = (int)(n1 * m2p);
  const size_t st0 = (size_t)n1 * m2p;
  const int nblk0 = (lines0 + FW - 1) / FW;
  std::vector<double> part(strain ? (size_t)nblk0 * 4 : 0);
  // the per-atom terms' sums by fixed blocks of atoms (the same sums on any threads)
  constexpr int BLK = 256;
  const int nb = (n + BLK - 1) / BLK;
  std::vector<double> wsum(nb), esum(nb);
  const T half_sign = (T)c[0], sign = (T)c[1], neg_sign = (T)c[2], self = (T)c[3], two_bg = (T)c[4];
  T* og = gw->typed_data();
  T* of = frc->typed_data();
  // the team's barrier (its waits spin a while: under pme_fft_serial points the others wait for the
  // one thread's FFTs, ~0.1-1 ms)
  cpupin::Barrier all;
  // the FFT passes' claim cursors (fft.h's Team: 5 passes) and the team's sockets
  std::vector<FftCur> fcur(nt > 1 ? (size_t)5 * nt : 0);
  const std::vector<int> fpkg = cpupin::team_pkgs(nt);
  // thread t of a team of nth (nth 1: no region, no barriers)
  auto mesh_all = [&](int t, int nth) {
    int lo, hi;
    cpupin::run_atoms(n, t, nth, lo, hi);          // (pin.h: the attention's split)
    for (int i = lo; i < hi; ++i) {
      for (int a = 0; a < 3; ++a) pos[3 * i + a] = r[3 * i + a] * (PT(1) + e[a]);
      first[i] = first_plane(pos, i, sc[0], N[0]);
    }
    cpupin::run_blocks(n, BLK, t, nth, lo, hi);
    for (int b = lo; b < hi; ++b) {
      double s = 0;
      for (int i = b * BLK; i < std::min(n, (b + 1) * BLK); ++i) s += (double)wt[i];
      wsum[b] = s;
    }
    all.wait(nth, 100000);
    {                                         // the spread: a slab of x planes per thread
      const int ns = std::max(1, std::min(nth, N[0]));
      if (t < ns) spread_slab(pos, wt, sc, first, rho, n, N, t, ns);
      all.wait(nth, 100000);
    }
    const int fk = small_mesh ? 1 : nth;
    Team tm{t, fk, &all, fk > 1 ? fcur.data() : nullptr, fpkg.empty() ? nullptr : fpkg.data()};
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
        double* pp = part.data() + (size_t)(c0 / FW) * 4;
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
    if (fk < nth) all.wait(nth, 100000);      // the potential whole (fk = nth: the pass's barrier was the team's)
    cpupin::run_atoms(n, t, nth, lo, hi);          // (pin.h: the attention's split)
    for (int i = lo; i < hi; ++i) gather_atom(pos, pot, sc, N, inv_v, i, phi, gx, gy, gz);
    all.wait(nth, 100000);
    // the per-atom terms (W = sum w first, by its blocks in order: the same in every thread)
    double Wd = 0;
    for (int b = 0; b < nb; ++b) Wd += wsum[b];
    const T W = (T)Wd;
    const T bgw = two_bg * W * inv_v;
    cpupin::run_blocks(n, BLK, t, nth, lo, hi);
    for (int b = lo; b < hi; ++b) {
      double se = 0;
      for (int i = b * BLK; i < std::min(n, (b + 1) * BLK); ++i) {
        const T p2 = phi[i] - self * wt[i] - bgw;
        se += (double)(half_sign * wt[i] * p2);
        og[i] = sign * p2;
        const T sw = neg_sign * wt[i];
        of[3 * i] = sw * gx[i]; of[3 * i + 1] = sw * gy[i]; of[3 * i + 2] = sw * gz[i];
      }
      esum[b] = se;
    }
  };
  if (nt == 1) {
    mesh_all(0, 1);
  } else {
    const cpupin::Plan& pins = cpupin::plan(nt);
#pragma omp parallel num_threads(nt)
    {
      cpupin::pin(pins);
      mesh_all(omp_get_thread_num(), omp_get_num_threads());
    }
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
          .Attr<int64_t>("strain"));                                                                   \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(PmeSpread##SFX, (SpreadImpl<PD, DT>),                                  \
      ffi::Ffi::Bind().Arg<B<PD>>().Arg<B<DT>>().Arg<B<PD>>().Ret<B<DT>>()                             \
          .Attr<int64_t>("n0").Attr<int64_t>("n1").Attr<int64_t>("n2").Attr<int64_t>("threads"));      \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(PmeGather##SFX, (GatherImpl<PD, DT>),                                  \
      ffi::Ffi::Bind().Arg<B<PD>>().Arg<B<DT>>().Arg<B<PD>>().Arg<B<DT>>()                             \
          .Ret<B<DT>>().Ret<B<DT>>().Ret<B<DT>>().Ret<B<DT>>()                                         \
          .Attr<int64_t>("n0").Attr<int64_t>("n1").Attr<int64_t>("n2").Attr<int64_t>("threads"));
DEFINE_PME(F32, ffi::F32, ffi::F32)
DEFINE_PME(F64, ffi::F64, ffi::F64)
DEFINE_PME(D32, ffi::F64, ffi::F32)
