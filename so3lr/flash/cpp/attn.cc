// One attention layer of SO3LR (layers 1 on: ev != 0) on the CPU, forward and backward, for
// the CPU engine (so3lr/flash/cpu.py): OpenMP over the pairs of the neighbour rows.
//
// The geometry stays in JAX: per slot (i <- j = nbr[i, k]) the kernels take the cutoff weight
// ce (zero where the slot is empty or past the cutoff; 1/avg_nc folded in), the distance the
// radial tables see rt (so3lr's descriptor floor applied) and the unit vector u = (R_j - R_i)/r;
// per atom q1 k1 v1 q2 k2 [F] and ev [M]. The forward returns the messages
//   mx_i = sum_j a1_ij v1_j,  a1_ij[h] = ce sum_g q1_i w1_ij k1_j   (head h: features h G .. h G + G)
//   mev_i[m] = sum_j a2_ij[deg m] Y_m(u_ij)
// with the filters w_ij = MLP(per-degree |ev_j - ev_i|^2) + Hermite table of rt, which are the
// same for i <- j and j <- i (computed once per pair, from the lower atom's slot). The backward
// returns the cotangents of every input but nbr.
//
// Three paths, the same arithmetic per pair (only the order of the sums differs), chosen per
// engine (so3lr_attn_colour below; $SO3LR_CPU_ATTN in cpu.py):
// - gather (the default on one socket): each pair's filters once, kept (Wst [pairs, 2F],
//   streamed: stream_ok) with both slots' scores (S [slots, 2 NH]); then per atom, the messages.
//   The backward in three passes: the scores' cotangents per slot (GA); per pair dE/dw of both
//   directions, its product with Wb^T, the silus' backward and the per-degree input cotangents
//   gcin (NH a pair: Gp); per atom the gathers of q and k (from Wst, GA) and of ev (gcin[deg]
//   (ev_self - ev_partner)). The passes take the atoms in contiguous runs, one per thread, with
//   stealing (Runs). When the team spans two sockets the filters are not kept (so3lr_attn_keep):
//   B2 builds each pair's filters too and, after each chunk of atoms, gathers the chunk's q and k
//   sums (B3's) from a thread's ring of its recent builds or builds them again (b3_qk_chunk, the
//   same bits); B3 is then the ev sums alone.
// - halo (the default from 32k atoms on two sockets; SO3LR_CPU_ATTN=halo): each pair once, by
//   its lower atom, in the thread that has that atom's range (sched.h's SCH2 schedule), with the
//   colour path's bodies: both directions' sums straight to both atoms' rows, the partner's to a
//   halo row of the range when it lies in another range, those added up after one barrier. The
//   backward computes the filters again. Nothing per pair or per slot goes through memory.
// - colour (on request, SO3LR_CPU_ATTN=colour): each pair once, from the spatial block of its
//   midpoint (rows.cc's schedule, sched.h). Blocks of one colour share no atom, so the threads
//   take a colour's blocks at once and write both atoms' sums directly (no atomics), with a
//   barrier between colours: 27 colours, each touching nearly all of a thread's region (blocks
//   cut / 2 wide, each writing atoms within cut / 2 of it), so each pass reads a thread's atoms'
//   rows ~25 times over. Slower than both others everywhere measured.
// All pin their teams (pin_plan): unpinned, none scaled past ~16 cores where measured (the woken
// threads share cores).
//
// Where the bytes go (T-M float32, F = 128, K = 56 slots a row, ~19 pairs an atom; per unordered
// pair and layer). Gather: Wst 1 KB written (non-temporal) and read twice in B3 (once per slot),
// S, GA 32 B a slot each written once and read 1-3 times, Gp 16 B: ~3.5 KB a pair through memory
// unless B3's second read of a Wst row hits the caches (where none is kept, so3lr_attn_keep: ~0.5 KB
// a pair, B2 building each pair's filters once more and b3_qk_chunk those of the upper slots its
// thread's ring has lost). Halo: the halo rows (a range's partners in
// other ranges: 0.6-2.5 rows an atom, (5F + M) floats each in the backward, written, then read
// once) ~0.2-0.6 KB a pair, the slots' own outputs as gather. On one socket (98k atoms, 37
// cores; standalone harness on dumped layer-1 inputs, PMU data-cache fills from DRAM, which miss
// the non-temporal Wst stores) B3 reads 2.2 KB a pair from DRAM in 26 ns: ~85% of the socket's
// STREAM triad, the forward's pairs pass ~0.3 KB besides its 1 KB of streamed Wst in 19 ns, B1
// 0.4 KB, B2 0.2 KB (IPC 2.3: arithmetic); the halo backward 0.8 KB in 50 ns. Per pair the halo
// backward costs more cycles (98k atoms, 8 cores: 4,650 against 3,610 for B1 + B2 + B3: the
// filters again, both directions' scores again, both atoms' rows written per pair); on one socket
// the two paths are within 3% (harness, 12k-98k atoms) and in the full call the gather path is 2-8%
// faster. Across sockets the halo path scales and the gather path barely does: in the call (98k
// atoms, two layers) the gather path's attention 247 ms on 37 cores and 220 on 74, the halo path's
// 250 and 155. (The harness's two-socket figures are not the engine's: its buffers are first
// touched by an unpinned loop, and it put half of B3's DRAM reads on another NUMA node; where
// XLA's buffers sit in the engine was not measured.) Full calls decide the rule (so3lr_attn_colour).
// The filters run for P pairs at a time (their weight loads shared, the sums in registers). A
// pair whose lower atom's slot has ce = 0 is skipped (its cotangents are zero: the energy's
// derivative never reaches it, ce being zero with its derivative there).
//
// Where a layer's cycles go (T-M float32, 1.5k water on 1 core, cycles per unordered pair,
// forward + backward; a standalone harness on dumped inputs): ~4.5k, the forward's pairs 1,530,
// messages 160, B1 380, B2 1,460, B3 810. The filter product's 1,024 FMAs a pair run at ~80% of
// the two FMA ports, so larger pair panels have little to win.
// The radial tables take ~250 a pass (cubic coefficients would read as many bytes). At 12k atoms
// on 32-48 cores every pass but B2 waits on memory (IPC 0.3-1.7): there the runs, the streamed Wst
// and the smaller per-pair scratch count, the arithmetic less.
//
// What the timing-only ablations showed (each input of B3 or the forward's pairs from a
// same-thread stand-in, its prefetches off; a layer's wall time): B3's time is mostly the
// kept filters' reads. Without them B3 went 1.68 -> 0.84 ms at 1.5k on 6 cores of one chiplet,
// 4.41 -> 1.34 at 12k on one socket's 38 cores, 6.32 -> 1.36 on 24 + 24 (the call 52.5 -> 45.8
// ms, 57.9 -> 47.4); the partners' rows 0.36-0.50, ev, GA[r], gcin within 0.4. The forward's
// pairs: its partners' rows 0.49 (one socket) / 1.02 ms (two), the streamed Wst stores 0.45 /
// 1.73. 12k atoms: ~232k pairs, Wst ~232 MB a layer, B3 reads each row twice (~464 MB); without
// those reads B3 was 3.07 ms faster on one socket (above the socket's STREAM triad if all were
// DRAM reads: some second reads hit the caches) and 4.96 on two (the PMU counted no fill from
// another NUMA node's DRAM in the VM measured: the counters had missed most of this traffic).
// Switches: -DNO_STREAM, -DNO_FAST_SIG, -DNO_PREFETCH, -DNO_PREFETCH_REV, -DNO_PIN (each turns
// one optimisation off), -DPAIRS=n, -DLOOKAHEAD=n.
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
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "pin.h"
#include "sched.h"
#include "shro.h"
#include "xla/ffi/api/ffi.h"
#include <cstdio>
#include <mutex>
#if defined(__linux__)
#include <climits>
#include <pthread.h>
#include <sched.h>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#include <sys/mman.h>
#if defined(__x86_64__) && defined(__AVX__)
#include <immintrin.h>
#define ATTN_NT 1                          // non-temporal stores (stream_row)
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

#include "ylm.h"                           // the real spherical harmonics (YC, ylm, ylm_vjp, ylm_s, ylm_vjp_s)

// the harmonics' parity (-1)^l
static inline int parity(int c) { return (c < 3 || (c >= 8 && c < 15)) ? -1 : 1; }

template <typename T>
struct Params {
  const int32_t *nbr, *rev, *pidx;        // rows (sorted), j's slot of i (-1: padding), the pair
  const T *ce, *rt, *u, *q1, *k1, *v1, *q2, *k2, *ev;
  const T *wa1, *ba1, *wb1, *bb1, *wa2, *ba2, *wb2, *bb2, *tab, *cdeg;   // tab [nodes, 4, F]: t1v t1d t2v t2d
  const T *wbt1, *wbt2;               // wb1, wb2 transposed: [F, SH]
  const int32_t *md, *yc;
  T spacing;
  int n, K, nodes, threads;
  // from md, yc (finish_params): each degree entry's components a contiguous run [moff[e],
  // moff[e + 1]) (so3lr's layout; else the per-component loops), the harmonic of component m m
  int moff[NH + 1];
  bool mrun = false, yid = false;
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
  p.yid = true;
  for (int m = 0; m < M; ++m) p.yid = p.yid && p.yc[m] == m;
}
#define ATTN_PREP(p) finish_params(p)

// 32-byte vectors (GCC vector extensions): the filters' products with their sums in registers
template <typename T> struct VT;
template <> struct VT<float> { typedef float type __attribute__((vector_size(32))); };
template <> struct VT<double> { typedef double type __attribute__((vector_size(32))); };
template <typename T> using V = typename VT<T>::type;
template <typename T>
static inline V<T> vload(const T* p) { V<T> v; __builtin_memcpy(&v, p, sizeof(v)); return v; }
template <typename T>
static inline void vstore(T* p, V<T> v) { __builtin_memcpy(p, &v, sizeof(v)); }
template <typename T>
static inline V<T> vsplat(T x) { return V<T>{} + x; }
template <typename T>
static inline T hsum(V<T> v) {                 // the lanes' sum, in lane order
  T s = v[0];
  for (int k = 1; k < (int)(sizeof(V<T>) / sizeof(T)); ++k) s += v[k];
  return s;
}
template <typename T> constexpr int VW = (int)(32 / sizeof(T));   // lanes
// the lane sums of four vectors (float32 with AVX: three horizontal adds and one across the
// halves instead of four reductions)
template <typename T>
static inline void sum4(V<T> a, V<T> b, V<T> c, V<T> d, T* r) {
#if defined(__AVX__)
  if constexpr (sizeof(T) == 4) {
    const __m256 t = _mm256_hadd_ps(_mm256_hadd_ps((__m256)a, (__m256)b), _mm256_hadd_ps((__m256)c, (__m256)d));
    _mm_storeu_ps((float*)r, _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1)));
    return;
  }
#endif
  r[0] = hsum<T>(a); r[1] = hsum<T>(b); r[2] = hsum<T>(c); r[3] = hsum<T>(d);
}

// exp: float32 a polynomial the compiler vectorizes (Cephes expf, ~1 ulp), float64 libm's
static inline float exp_any(float x) {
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
  const float y = pz * r * r + r + 1.0f;
  return y * __builtin_bit_cast(float, ((int32_t)n + 127) << 23);
}
static inline double exp_any(double x) { return std::exp(x); }

// float32's silu parts for 8 hidden units: sg = 1 / (1 + exp(-x)), h = x sg. exp_any's
// polynomial with min/max for its clamp (GCC made compares and five blends of it) and the
// reciprocal from rcp and a Newton step (~1 ulp; vdivps' latency off the chain).
// -DNO_FAST_SIG: the generic loop.
#if defined(__AVX2__) && defined(__FMA__) && !defined(NO_FAST_SIG)
#define ATTN_FAST_SIG 1
static inline void silu8(const float* pre, float* sg, float* h) {
  const __m256 x = _mm256_loadu_ps(pre);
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
  const __m256 d = _mm256_fmadd_ps(y, _mm256_castsi256_ps(e2), _mm256_set1_ps(1.0f));   // 1 + exp(-x)
  __m256 rc = _mm256_rcp_ps(d);
  rc = _mm256_mul_ps(rc, _mm256_fnmadd_ps(d, rc, _mm256_set1_ps(2.0f)));
  _mm256_storeu_ps(sg, rc);
  _mm256_storeu_ps(h, _mm256_mul_ps(x, rc));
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

#ifndef PAIRS                              // pairs per batch (their filter products share weight loads):
#if defined(__aarch64__) || defined(__AVX512F__)
#define PAIRS 8                            // 32 vector registers
#else
#define PAIRS 4                            // AVX2's 16
#endif
#endif
constexpr int P = PAIRS;

// keep a loaded weight vector in a register (GCC otherwise folds the load into every FMA that
// uses it: one load per pair of the tile instead of one; -DNO_PIN: off)
template <typename VV>
static inline void pin_reg(VV& v) {
#if !defined(NO_PIN) && defined(__x86_64__) && defined(__AVX__)
  asm volatile("" : "+x"(v));
#endif
}

// w[q] += h[q] Wb for P pairs: columns in blocks of two vectors, all pairs' sums in registers
template <typename T>
static inline void gemm_h_wb(T (*h)[SH], const T* wb, T* const* w) {   // w: P rows
  constexpr int W = 32 / sizeof(T), NB = 2, BLK = W * NB, NFULL = F / BLK * BLK;
  for (int fb = 0; fb < NFULL; fb += BLK) {
    V<T> acc[P][NB];
    for (int q = 0; q < P; ++q)
      for (int k = 0; k < NB; ++k) acc[q][k] = vload(w[q] + fb + k * W);
    for (int s = 0; s < SH; ++s) {
      V<T> wv[NB];
      for (int k = 0; k < NB; ++k) { wv[k] = vload(wb + (size_t)s * F + fb + k * W); pin_reg(wv[k]); }
      for (int q = 0; q < P; ++q) {
        const T hq = h[q][s];
        for (int k = 0; k < NB; ++k) acc[q][k] += hq * wv[k];
      }
    }
    for (int q = 0; q < P; ++q)
      for (int k = 0; k < NB; ++k) vstore(w[q] + fb + k * W, acc[q][k]);
  }
  for (int f = NFULL; f < F; ++f)
    for (int q = 0; q < P; ++q) {
      T a = w[q][f];
      for (int s = 0; s < SH; ++s) a += h[q][s] * wb[(size_t)s * F + f];
      w[q][f] = a;
    }
}

// gh[q] = gt[q] Wb^T for P pairs, from the transposed weights wbt [F, SH]
template <typename T>
static inline void gemm_gt_wbt(T (*gt)[F], const T* wbt, T (*gh)[SH]) {
  constexpr int W = 32 / sizeof(T), NB = 2, BLK = W * NB, SFULL = SH / BLK * BLK;
  for (int sb = 0; sb < SFULL; sb += BLK) {
    V<T> acc[P][NB];
    for (int q = 0; q < P; ++q)
      for (int k = 0; k < NB; ++k) acc[q][k] = V<T>{} ;
    for (int f = 0; f < F; ++f) {
      V<T> wv[NB];
      for (int k = 0; k < NB; ++k) { wv[k] = vload(wbt + (size_t)f * SH + sb + k * W); pin_reg(wv[k]); }
      for (int q = 0; q < P; ++q) {
        const T g = gt[q][f];
        for (int k = 0; k < NB; ++k) acc[q][k] += g * wv[k];
      }
    }
    for (int q = 0; q < P; ++q)
      for (int k = 0; k < NB; ++k) vstore(&gh[q][sb + k * W], acc[q][k]);
  }
  for (int s = SFULL; s < SH; ++s)
    for (int q = 0; q < P; ++q) {
      T a = 0;
      for (int f = 0; f < F; ++f) a += gt[q][f] * wbt[(size_t)f * SH + s];
      gh[q][s] = a;
    }
}

// The two filters' parts of up to P pairs {i, j} (i < j, of consecutive atoms i): per-degree |ev_j - ev_i|^2 (diff
// kept), the hidden layers (pre-activations and sigmoids kept), (W) w = h Wb + b + Hermite(rt),
// and (DERIV) the tables' d/d(rt). Unused pairs of a batch have h = 0.
// SPLIT (W and DERIV): w and d/d(rt) from the rows by the W-only and the DERIV-only loops, their
// coefficients from inputs the compiler cannot share between the two (opaque): B2 of B23 gets the
// forward's filters and B2's d/d(rt) bit for bit (with the coefficients' common subexpressions shared,
// GCC contracted d/d(rt)'s differently: rt's cotangents 1 ulp off). Not the one loop that does both
// (the colour and halo backward).
template <typename T>
static inline void opaque(T& v) {
#if defined(__x86_64__) || defined(__i386__)
  asm volatile("" : "+x"(v));
#elif defined(__aarch64__)
  asm volatile("" : "+w"(v));
#else
  volatile T t = v;
  v = t;
#endif
}
template <typename T, bool W, bool DERIV, bool SPLIT = false>
struct Batch {
  int np;
  int ii[P], a[P], b[P], j[P], pid[P];   // the lower atom, its slot, j's slot of i, the partner, the pair
  T c[P];
  alignas(64) T diff[P][M];
  alignas(64) T pre1[P][SH], pre2[P][SH], sg1[P][SH], sg2[P][SH], h1[P][SH], h2[P][SH];
  T* wst = nullptr;                      // (W) the kept filters: pair p's w1 at wst + 2 F p, w2 after (null: in loc)
  bool stream = false;                   // (W) the filters in loc all the same, the caller streams them to wst
  T *w1[P], *w2[P];                      // (W) the batch's rows there (unused pairs: spare)
  alignas(64) T spare[W ? 2 : 1][F];
  alignas(64) T loc[W ? P : 1][2 * F];   // (W) the filters in cache (no wst, or stream)
  alignas(64) T dr1[DERIV ? P : 1][F], dr2[DERIV ? P : 1][F];

  inline void run(const Params<T>& p) {
    // The forward that streams its filters to Wst asks for the batch's table rows (8 F a pair,
    // contiguous) first and interpolates them after the batch's hidden layers, which hide their
    // latency: its streamed stores otherwise slow the table's reads (1.5k atoms on 8 cores,
    // cycles a pair: the tables 545 against 283 in the forward that streams none). Elsewhere it
    // was slower (12k atoms on two sockets, the backward +0.35 ms a step). -DNO_TAB_PREFETCH:
    // never; -DTAB_PREFETCH: every batch.
#if defined(NO_TAB_PREFETCH)
    constexpr bool pf = false;
#elif defined(TAB_PREFETCH)
    constexpr bool pf = true;
#else
    const bool pf = W && !DERIV && stream;
#endif
    if (pf)
      for (int q = 0; q < np; ++q) {
        T tq = p.rt[a[q]] / p.spacing;
        tq = tq < T(0) ? T(0) : (tq > T(p.nodes - 2) ? T(p.nodes - 2) : tq);
        const char* c = reinterpret_cast<const char*>(p.tab + (size_t)(int)tq * 4 * F);
        for (size_t o = 0; o < sizeof(T) * 8 * F; o += 64) __builtin_prefetch(c + o);
      }
    // the radial tables' part of pair q: w's Hermite term (W) and d/d(rt) (DERIV)
    auto radial = [&](int q) {
        // the radial tables: interval and offset as cpu._interval
        const T h = p.spacing, t = p.rt[a[q]] / h;
        T i0f = std::floor(t);
        i0f = i0f < T(0) ? T(0) : (i0f > T(p.nodes - 2) ? T(p.nodes - 2) : i0f);
        const int i0 = (int)i0f;
        const T uu = t - i0f, u2 = uu * uu, u3 = u2 * uu;
        // the node's four rows (both channels' values and d/dr) and the next node's: 8 F contiguous
        const T *a0 = p.tab + (size_t)i0 * 4 * F, *b0 = a0 + F, *e0 = a0 + 2 * F, *f0 = a0 + 3 * F;
        const T *a1 = a0 + 4 * F, *b1 = b0 + 4 * F, *e1 = e0 + 4 * F, *f1 = f0 + 4 * F;
        if constexpr (W && DERIV && !SPLIT) {  // (the colour and halo backward) both from one pass over the rows
          const T c0 = T(2) * u3 - T(3) * u2 + T(1), c1 = T(3) * u2 - T(2) * u3;
          const T c2 = h * (u3 - T(2) * u2 + uu), c3 = h * (u3 - u2);
          const T g0 = (T(6) * u2 - T(6) * uu) / h, g1 = (T(6) * uu - T(6) * u2) / h;
          const T g2 = T(3) * u2 - T(4) * uu + T(1), g3 = T(3) * u2 - T(2) * uu;
#pragma omp simd
          for (int f = 0; f < F; ++f) {
            w1[q][f] = p.bb1[f] + (c0 * a0[f] + c1 * a1[f] + c2 * b0[f] + c3 * b1[f]);
            w2[q][f] = p.bb2[f] + (c0 * e0[f] + c1 * e1[f] + c2 * f0[f] + c3 * f1[f]);
            dr1[q][f] = g0 * a0[f] + g1 * a1[f] + g2 * b0[f] + g3 * b1[f];
            dr2[q][f] = g0 * e0[f] + g1 * e1[f] + g2 * f0[f] + g3 * f1[f];
          }
          return;
        }
        if constexpr (W) {
          T vu = uu, vu2 = u2, vu3 = u3, vh = h;
          if constexpr (SPLIT) { opaque(vu); opaque(vu2); opaque(vu3); opaque(vh); }
          const T c0 = T(2) * vu3 - T(3) * vu2 + T(1), c1 = T(3) * vu2 - T(2) * vu3;
          const T c2 = vh * (vu3 - T(2) * vu2 + vu), c3 = vh * (vu3 - vu2);
#pragma omp simd
          for (int f = 0; f < F; ++f) {
            w1[q][f] = p.bb1[f] + (c0 * a0[f] + c1 * a1[f] + c2 * b0[f] + c3 * b1[f]);
            w2[q][f] = p.bb2[f] + (c0 * e0[f] + c1 * e1[f] + c2 * f0[f] + c3 * f1[f]);
          }
        }
        if constexpr (DERIV) {
          T vu = uu, vu2 = u2, vh = h;
          if constexpr (SPLIT) { opaque(vu); opaque(vu2); opaque(vh); }
          const T g0 = (T(6) * vu2 - T(6) * vu) / vh, g1 = (T(6) * vu - T(6) * vu2) / vh;
          const T g2 = T(3) * vu2 - T(4) * vu + T(1), g3 = T(3) * vu2 - T(2) * vu;
#pragma omp simd
          for (int f = 0; f < F; ++f) {
            dr1[q][f] = g0 * a0[f] + g1 * a1[f] + g2 * b0[f] + g3 * b1[f];
            dr2[q][f] = g0 * e0[f] + g1 * e1[f] + g2 * f0[f] + g3 * f1[f];
          }
        }
    };
    for (int q = 0; q < P; ++q) {
      if (q >= np) {
        for (int s = 0; s < SH; ++s) h1[q][s] = h2[q][s] = pre1[q][s] = pre2[q][s] = sg1[q][s] = sg2[q][s] = 0;
        if constexpr (W) {
          w1[q] = spare[0]; w2[q] = spare[W ? 1 : 0];
          for (int f = 0; f < F; ++f) w1[q][f] = w2[q][f] = 0;
        }
        continue;
      }
      const T* evi = p.ev + (size_t)ii[q] * M;
      const T* evj = p.ev + (size_t)j[q] * M;
      if constexpr (W) {
        if (wst && !stream) { w1[q] = wst + (size_t)pid[q] * 2 * F; w2[q] = w1[q] + F; }
        else { w1[q] = loc[q]; w2[q] = loc[q] + F; }
      }
      {
      T cin[NH];
      if (p.mrun) {                          // per degree entry its run of components (the same sums)
        for (int e = 0; e < NH; ++e) {
          T c2 = 0;
          for (int m = p.moff[e]; m < p.moff[e + 1]; ++m) {
            const T d = evj[m] - evi[m];
            diff[q][m] = d;
            c2 += d * d;
          }
          cin[e] = c2 * p.cdeg[e];
        }
      } else {
        for (int e = 0; e < NH; ++e) cin[e] = 0;
        for (int m = 0; m < M; ++m) {
          diff[q][m] = evj[m] - evi[m];
          cin[p.md[m]] += diff[q][m] * diff[q][m];
        }
        for (int e = 0; e < NH; ++e) cin[e] *= p.cdeg[e];
      }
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
          const T x = T(1) / (T(1) + exp_any(-pre1[q][s])), y = T(1) / (T(1) + exp_any(-pre2[q][s]));
          sg1[q][s] = x; sg2[q][s] = y;
          h1[q][s] = pre1[q][s] * x; h2[q][s] = pre2[q][s] * y;
        }
      }
      }
      if constexpr (W || DERIV) if (!pf) radial(q);
    }
    if constexpr (W || DERIV) if (pf) for (int q = 0; q < np; ++q) radial(q);
    if constexpr (W) {
      gemm_h_wb<T>(h1, p.wb1, w1);
      gemm_h_wb<T>(h2, p.wb2, w2);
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
#ifndef NO_PREFETCH
  const char* c = static_cast<const char*>(p);
  for (size_t o = 0; o < bytes; o += 64) __builtin_prefetch(c + o);
#endif
}

struct NoPre { inline void operator()(size_t, int) const {} };

// Each pair is computed by its lower atom (its slot the filters' canonical one, read by the forward
// and the backward alike), in every path. (Tried for the halo path and dropped: the lower atom if
// i + j is even, else the upper one, which balances fixed ranges' pairs but gives each range halo
// rows on both sides, 1.8x as many: 98k atoms on 28 cores, mean work a layer 152 ms against 131;
// with ranges taken from the others' runs the balance comes from stealing anyway.)
// pids: each slot's pid (the gather path's pair indices; the halo path's halo rows).
template <typename T, bool W, bool DERIV, bool SPLIT, typename Zero, typename Body, typename Pre = NoPre>
static inline void each_pair_batch(const Params<T>& p, int i0, int i1, Batch<T, W, DERIV, SPLIT>& b, Zero zero, Body body,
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
    if (++b.np == P) { b.run(p); body(b); b.np = 0; }
  }
  if (b.np) { b.run(p); body(b); b.np = 0; }
}

// Each kernel's team pinned: the worker threads (not the master, XLA's thread) each to a CPU of
// the master's affinity mask (not the master's own), one per physical core first, nearby cores in
// a row. A team that was asleep (OMP_WAIT_POLICY=PASSIVE) is woken onto CPUs near the waker, often
// two threads on a core while others idle, for longer than a call: unpinned, both paths stop
// scaling past ~16 cores (12k atoms, 48 cores: the gather path 41.1 -> 25.4 ms a layer pinned;
// the colour path's barriers ~4 ms each unpinned). A team smaller than
// the mask's cores is pinned to its first cores where the engine sized it (cpupin::compact), else
// left to the scheduler (several engines or processes sharing the CPUs). The pins stay with the
// pool's threads (they run only OpenMP work). SO3LR_CPU_PIN=0: off.
// The plan is pin.h's (cpupin::plan, shared with the other kernels: one order, one cache of the
// threads' pins, and the engine's capped teams pinned to its first cores, cpupin::compact).
using PinPlan = cpupin::Plan;

// The sockets (packages) a team of `threads` spans: the first `threads` CPUs of the caller's
// affinity mask in the plans' order (pin.h's ordered_cpus).
static int team_packages(int threads) {
#if defined(__linux__) && defined(_OPENMP)
  cpu_set_t set;
  CPU_ZERO(&set);
  if (threads <= 1 || sched_getaffinity(0, sizeof(set), &set) != 0) return 1;
  int cores = 0;
  std::vector<int> cpus;
  cpupin::ordered_cpus(set, cpus, cores);
  std::vector<int> pk;
  for (size_t k = 0; k < cpus.size() && k < (size_t)threads; ++k) {
    const int p = cpupin::sysfs_int(cpus[k], "physical_package_id");
    if (std::find(pk.begin(), pk.end(), p) == pk.end()) pk.push_back(p);
  }
  return std::max<int>(1, (int)pk.size());
#else
  (void)threads;
  return 1;
#endif
}

// by the master, before the region
static PinPlan pin_plan(int threads) { return cpupin::plan(threads); }

// by each thread t of the team, first thing in the region
static inline void pin_self(const PinPlan& pl, int t) {
  (void)t;
  cpupin::pin(pl);
}

constexpr int CH = sched::RUN_CHUNK;       // atoms per chunk of the gather path's passes

struct alignas(64) Cursor { std::atomic<int> v{0}; };

// The gather path's five passes, each over the atoms in chunks of CH (a pair pass: the pairs of
// the chunk's atoms as the lower atom): the chunks in contiguous runs, run t thread t's, claimed
// chunk by chunk; a thread done with its run takes what is left of the others' (the runs' work
// differs: e.g. the pairs of the first atoms reach far more atoms above them than the last's;
// and cores are shared with other jobs). In a run, a thread's atoms are neighbours (Morton
// order), their partners mostly too: their rows stay in its core's caches, its chiplet's L3 and
// (first touched there, pinned) its NUMA node's memory, across the passes. Not schedule(dynamic)
// (tried): it spread the chunks over all the cores, every chiplet's L3 then holding rows of the
// whole system (12k atoms, one layer in the engine: 16 cores 30.8 -> 28.4 ms with the runs, 32
// cores 23.2 -> 20.0, 48 cores 21.3 -> 15.5; 8 cores level). Not schedule(static) either: the
// runs' imbalance cost B2 more than locality saved (B2 8.8 -> 9.9 ms on 32 cores; 16 cores 41.9 ->
// 46.3 ms in all). Run t is atoms [sched::run_lo(n, R, t),
// sched::run_lo(n, R, t + 1)), R = min(threads, chunks): the halo path's threads start from the
// same runs (its ranges split them), so other kernels can align with one partition.
struct Runs {
  int nch, R;
  std::vector<Cursor> cur;
  std::vector<int> pkgs;                   // each run's socket (pin.h's team_pkgs; empty: one)
  const int* pkg = nullptr;
  Runs(int n, int threads) : nch((n + CH - 1) / CH), R(1), cur(1) {
    R = std::max(1, std::min(threads, nch));
    cur = std::vector<Cursor>(R);
    pkgs = cpupin::team_pkgs(R);
    pkg = pkgs.empty() ? nullptr : pkgs.data();
  }
  // runs of whole units (the halo path's atom ranges): unit c of nunits in run c R / nunits
  struct Units {};
  Runs(Units, int nunits, int threads)
      : nch(nunits), R(std::max(1, std::min(threads, nunits))), cur(R), pkgs(cpupin::team_pkgs(R)),
        pkg(pkgs.empty() ? nullptr : pkgs.data()) {}
  Runs(const Runs&) = delete;
  Runs& operator=(const Runs&) = delete;
  int first(int r) const { return (int)((int64_t)nch * r / R); }
  // fn(chunk) for the chunks thread t takes: its run's, then what is left of the others' (its
  // socket's first: pin.h's steal_order)
  template <typename Fn>
  void claim(int t, Fn&& fn) {
    cpupin::steal_order(t, R, pkg, [&](int u) {
      const int lo = first(u), hi = first(u + 1);
      if (lo >= hi) return;
      std::atomic<int>& v = cur[u].v;
      if (u != t && v.load(std::memory_order_relaxed) >= hi - lo) return;
      for (;;) {
        const int c = lo + v.fetch_add(1, std::memory_order_relaxed);
        if (c >= hi) break;
        fn(c);
      }
    });
  }
};

// The kept filters' rows (Wst) written with non-temporal stores: no read-for-ownership of their
// lines (1 KB a pair float32, read back only in the backward's B3; 12k atoms: fwd pairs 8.4 ->
// 6.2 ms on 32 cores, 6.4 -> 5.1 on 48; one layer in the engine 21.5 -> 19.9 ms on 32 cores, 30.5
// -> 28.4 on 16; 1.5k atoms on 1 core 2% faster). Only where they
// would not stay in the caches anyway (rows for 16 MiB and more: the stores bypass them, and B3
// would read them back from memory), x86 with AVX, Wst and the rows 32-byte aligned (XLA's
// buffers are); else written in place. -DNO_STREAM: off.
static inline bool stream_ok(const void* w, size_t row_bytes, size_t rows) {
#if defined(ATTN_NT) && !defined(NO_STREAM)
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
#else
  std::memcpy(dst, src, sizeof(T) * 2 * F);
#endif
}

// What the gather path keeps per pair for the backward's B3, by the keep buffer's size (cpu.py
// sizes it by so3lr_attn_keep): the filters (KEEP_W: [pairs, 2F]) or nothing (KEEP_NONE: [1]; B3
// builds the filters again, by the forward's code: the same bits), or either by the call's
// run-time team (KEEP_RUN: [pairs 2F + KEEP_SPARE], the forward's choice recorded after the rows
// for the backward: keep_at_run_time).
enum { KEEP_W = 0, KEEP_NONE = 1, KEEP_RUN = 2 };
constexpr int KEEP_SPARE = 16;
static inline int keep_mode(size_t nkeep, size_t rows) {
  if (nkeep == rows * 2 * F) return KEEP_W;
  if (nkeep == rows * 2 * F + KEEP_SPARE) return KEEP_RUN;
  if (nkeep == 1) return KEEP_NONE;
  return -1;
}
static inline void stream_fence() {
#if defined(ATTN_NT)
  _mm_sfence();
#endif
}

// A thread's ring of recent filters (KEEP_NONE): rows of 2F direct-mapped by pair index, tagged with
// the call (no row of an earlier call or layer matches). B2 puts each pair's filters there
// (b3_qk_chunk reads them for the chunk's own slots and, while they last, for the upper slots of
// the thread's later chunks); with -DNO_B23, B3 builds the filters of a pair whose upper atom is
// within win atoms in the thread's own run once, at the lower atom's slot. A row is the build's
// bits whoever made it (Batch::run from the canonical slot), so a miss (evicted, a chunk another
// thread took) only costs a build. SO3LR_B3_RING_KB: the ring's size (default 512, at least a
// chunk's pairs; 0: off), SO3LR_B3_WIN: (-DNO_B23) the window in atoms (default rows / 32).
// (12k water on two sockets, keep none: 512 KB 36.4 ms a step, 1, 2, 4 MB 36.9-37.5; T-M float32:
// 512 rows, a core's L2.)
// The ring's memory is mmap's, not malloc's (made in a call, kept: pin.h's MmapAlloc).
template <typename T>
struct FiltRing {
  uint64_t* tag = nullptr;                // [rows]: call << 32 | pair index of the row's filters
  T* w = nullptr;                         // [rows, 2F]
  int rows = 0;
  size_t bytes = 0;
  void ensure(int r) {
    if (rows == r) return;
    if (tag) munmap(tag, bytes);
    tag = nullptr; w = nullptr; rows = 0; bytes = 0;
    if (r <= 0) return;
    const size_t b = sizeof(uint64_t) * (size_t)r + sizeof(T) * 2 * F * (size_t)r;
    void* m = mmap(nullptr, b, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) return;
    tag = static_cast<uint64_t*>(m);
    w = reinterpret_cast<T*>(tag + r);     // 64-byte aligned: r is a power of two >= 64
    for (int k = 0; k < r; ++k) tag[k] = ~(uint64_t)0;
    rows = r;
    bytes = b;
  }
};
template <typename T>
static FiltRing<T>& filt_ring() { static thread_local FiltRing<T> r; return r; }
static std::atomic<uint32_t> g_ring_call{0};
template <typename T>
static void ring_size(int K, int& rows, int& win) {
  static const long kb = [] { const char* v = std::getenv("SO3LR_B3_RING_KB"); return v && *v ? std::atol(v) : 512L; }();
  static const long w = [] { const char* v = std::getenv("SO3LR_B3_WIN"); return v && *v ? std::atol(v) : -1L; }();
  rows = 0;
  if (kb > 0) {
    const size_t fit = (size_t)kb * 1024 / (sizeof(T) * 2 * F), need = (size_t)CH * (K / 2 + 1);
    rows = 64;
    while ((size_t)rows * 2 <= fit || (size_t)rows < need) rows *= 2;
  }
  win = w >= 0 ? (int)w : rows / 32;
}

// B3's q and k sums of chunk ch's atoms, in B2's pass right after B2 has built the chunk's pairs'
// filters (KEEP_NONE, kB23): every slot's filters from the thread's ring (FiltRing; the chunk's own
// pairs just put there, an upper slot's from an earlier chunk of the thread's), the others built
// again (Batch::run from the canonical slot: the same bits); each atom's sums in slot order, as B3's.
// The ev sums wait for every pair's gcin: B3, after the barrier. -DNO_B23: B3 does both (the ring
// then keeps only its own builds). Against B3 building each slot's filters (T-M float32, 12k water
// MD on 48 + 15 cores, keep none): the backward 17.1-17.4 -> 15.2-15.4 ms a step, the step
// 38.4-38.9 -> 36.6-37.3. Per pair a build in B2 (its hidden layers and table rows shared with
// d/d(rt)) replaces B3's build at the lower atom's slot, and B3's partner rows are still in the
// caches; at 12k on two sockets the tables' reads had cost as much as the filters' products
// (ablations, a layer: the tables 0.8 ms in each of the forward's pairs and B2, 1.2 in B3).
#ifdef NO_B23
constexpr bool kB23 = false;
#else
constexpr bool kB23 = true;
#endif
template <typename T>
static void b3_qk_chunk(const Params<T>& p, int ch, const FiltRing<T>& ring, uint64_t ctag, const T* GA, T* gq1,
                        T* gk1, T* gq2, T* gk2) {
  constexpr int S2 = 2 * NH;
  const int rmask = ring.rows - 1;
  Batch<T, true, false> bw;
  static thread_local cpupin::tvector<int> qv;   // (mmap's: pin.h's MmapAlloc)
  qv.resize(2 * (size_t)p.K + 2 * P);
  int* const qs = qv.data();
  for (int i = ch * CH; i < std::min(p.n, ch * CH + CH); ++i) {
    alignas(64) T aq1[F], ak1[F], aq2[F], ak2[F];
    {
      const size_t fo = (size_t)i * F;
      cpupin::prefetchw_span(gq1 + fo, sizeof(T) * F); cpupin::prefetchw_span(gk1 + fo, sizeof(T) * F);
      cpupin::prefetchw_span(gq2 + fo, sizeof(T) * F); cpupin::prefetchw_span(gk2 + fo, sizeof(T) * F);
    }
    for (int f = 0; f < F; ++f) aq1[f] = ak1[f] = aq2[f] = ak2[f] = 0;
    auto qk = [&](size_t a, const T* w1, const T* w2) {       // B3's loop
      const int r = p.rev[a];
      const T c = p.ce[a];
      const size_t fj = (size_t)p.nbr[a] * F;
      const T *q1j = p.q1 + fj, *k1j = p.k1 + fj, *q2j = p.q2 + fj, *k2j = p.k2 + fj;
      const T *ga = GA + a * S2, *gr = GA + (size_t)r * S2;
      const T cr = p.ce[r];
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
    };
    int nq = 0;
    auto flush = [&]() {                   // the misses built, every waiting slot's sums in slot order
      if (bw.np) bw.run(p);
      for (int e = 0; e < nq; ++e) {
        const int src = qs[2 * e + 1];
        if (src >= 0) qk((size_t)qs[2 * e], bw.w1[src], bw.w2[src]);
        else { const T* w = ring.w + (size_t)~src * 2 * F; qk((size_t)qs[2 * e], w, w + F); }
      }
      bw.np = 0;
      nq = 0;
    };
    bw.np = 0;
    for (int k = 0; k < p.K; ++k) {
      const size_t a = (size_t)i * p.K + k;
      if (k + LA < p.K && p.rev[a + LA] >= 0) {
        const size_t fl = (size_t)p.nbr[a + LA] * F;
        prefetch_span(p.q1 + fl, sizeof(T) * F); prefetch_span(p.k1 + fl, sizeof(T) * F);
        prefetch_span(p.q2 + fl, sizeof(T) * F); prefetch_span(p.k2 + fl, sizeof(T) * F);
        prefetch_span(GA + (size_t)p.rev[a + LA] * S2, sizeof(T) * S2);
      }
      const int r = p.rev[a];
      if (r < 0) continue;
      const T c = p.ce[a];
      if (c == T(0)) continue;
      const int j = p.nbr[a], pid = p.pidx[a];
      qs[2 * nq] = (int)a;
      if (ring.rows) {
        const int x = pid & rmask;
        if (ring.tag[x] == (ctag | (uint32_t)pid)) { qs[2 * nq + 1] = ~x; ++nq; continue; }
      }
      const int q = bw.np;
      if (j > i) { bw.ii[q] = i; bw.j[q] = j; bw.a[q] = (int)a; }
      else { bw.ii[q] = j; bw.j[q] = i; bw.a[q] = r; }
      bw.pid[q] = pid;
      qs[2 * nq + 1] = q;
      ++nq;
      if (++bw.np == P) flush();
    }
    if (nq) flush();
    const size_t fi = (size_t)i * F;
    std::memcpy(gq1 + fi, aq1, sizeof(T) * F);
    std::memcpy(gk1 + fi, ak1, sizeof(T) * F);
    std::memcpy(gq2 + fi, aq2, sizeof(T) * F);
    std::memcpy(gk2 + fi, ak2, sizeof(T) * F);
  }
}

// Forward. Phase 1, each pair once (its lower atom's thread): the filters (kept in Wst [pairs,
// 2F]) and both directed slots' scores s (S [slots, 2 NH], ce not applied). Phase 2, per atom:
// the messages from its slots' scores.
template <typename T, int KEEP>
static void forward(const Params<T>& p, T* mx, T* mev, T* Wst, T* S) {
  const YC<T> yk;
  constexpr int S2 = 2 * NH;
  const PinPlan pins = pin_plan(p.threads);
  Runs rp(p.n, p.threads), ra(p.n, p.threads);
  const bool stream = KEEP == KEEP_W && stream_ok(Wst, sizeof(T) * 2 * F, (size_t)p.n * p.K / 2 + 1);
#pragma omp parallel num_threads(p.threads)
  {
  const int t = omp_get_thread_num();
  pin_self(pins, t);
  Batch<T, true, false> b;
  b.wst = KEEP == KEEP_W ? Wst : nullptr;      // (KEEP_NONE: the filters in loc only)
  b.stream = stream;
  rp.claim(t, [&](int ch) {
    auto zero = [&](size_t a, int r) {
      for (int t = 0; t < S2; ++t) S[a * S2 + t] = 0;
      if (r >= 0) for (int t = 0; t < S2; ++t) S[(size_t)r * S2 + t] = 0;
    };
    each_pair_batch(p, ch * CH, std::min(p.n, ch * CH + CH), b, zero, [&](Batch<T, true, false>& bb) {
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
#if !defined(NO_PREFETCH_REV)
      __builtin_prefetch(S + (size_t)r * S2, 1);
#else
      (void)r;
#endif
    });
    if (b.stream) stream_fence();         // the streamed filters visible before the backward
  });
  }
#pragma omp parallel num_threads(p.threads)
  {
  ra.claim(omp_get_thread_num(), [&](int ch) {
  for (int i = ch * CH; i < std::min(p.n, ch * CH + CH); ++i) {
    alignas(64) T ax[F], aev[M], Y[NY];
    cpupin::prefetchw_span(mx + (size_t)i * F, sizeof(T) * F);     // the outputs' lines (pin.h)
    cpupin::prefetchw_span(mev + (size_t)i * M, sizeof(T) * M);
    for (int f = 0; f < F; ++f) ax[f] = 0;
    for (int m = 0; m < M; ++m) aev[m] = 0;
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
      ylm(yk, uv[0], uv[1], uv[2], Y);
      if (p.mrun && p.yid) {                 // each degree entry's run of components (no gathers)
#ifdef ATTN_PERM
        if constexpr (std::is_same<T, float>::value && M % 8 == 0 && NH <= 8 && M <= NY) {
          // 8 components at a time, c s[NH + deg m] permuted into place (1.5k atoms, 1 core: 158 vs
          // 212 cycles a pair for this pass)
          const __m256 A2 = _mm256_mul_ps(_mm256_set1_ps(c), load_g(s + NH));
          for (int m = 0; m < M; m += 8)
            _mm256_storeu_ps(aev + m, _mm256_fmadd_ps(perm_g(A2, p.md + m), _mm256_loadu_ps(Y + m),
                                                      _mm256_loadu_ps(aev + m)));
        } else
#endif
        for (int e = 0; e < NH; ++e) {
          const T A2 = c * s[NH + e];
          for (int m = p.moff[e]; m < p.moff[e + 1]; ++m) aev[m] += A2 * Y[m];
        }
      } else {
        for (int m = 0; m < M; ++m) aev[m] += c * s[NH + p.md[m]] * Y[p.yc[m]];
      }
    }
    std::memcpy(mx + (size_t)i * F, ax, sizeof(T) * F);
    std::memcpy(mev + (size_t)i * M, aev, sizeof(T) * M);
  }
  });
  }
}

// Backward. B1, per atom: each slot's score cotangents GA (of A = ce s), its ce and u cotangents,
// and v1's (as sender). B2, each pair once: dE/dw of both directions, the slots' rt cotangents,
// the filters' backward to the per-degree input cotangents gcin per pair (Gp).
// B3 forms each atom's ev cotangent from them.
// B3, per atom: q and k (from the kept w; KEEP_NONE: gathered in B2's chunks instead, b3_qk_chunk)
// and ev cotangents gathered from its slots.
template <typename T, int KEEP>
static void backward(const Params<T>& p, const T* Wst, const T* S, const T* gmx, const T* gmev, T* gce, T* grt,
                     T* gu, T* gq1, T* gk1, T* gv1, T* gq2, T* gk2, T* gev, T* GA_, T* Gp) {
  // GA [slots, 2 NH], Gp [pairs, NH] (B2's gcin per pair): scratch (XLA's buffers), every element
  // read written first
  const YC<T> yk;
  constexpr int S2 = 2 * NH;
  struct Buf { T* p; T* data() const { return p; } T& operator[](size_t k) const { return p[k]; } };
  const Buf GA{GA_};
  const PinPlan pins = pin_plan(p.threads);
  Runs r1(p.n, p.threads), r2(p.n, p.threads), r3(p.n, p.threads);
  // the filters' ring (KEEP_NONE: FiltRing), its tag this call's
  [[maybe_unused]] int ring_rows = 0, ring_win = 0;
  [[maybe_unused]] uint64_t ctag = 0;
  if constexpr (KEEP != KEEP_W) {
    ring_size<T>(p.K, ring_rows, ring_win);
    ctag = (uint64_t)(g_ring_call.fetch_add(1, std::memory_order_relaxed) + 1) << 32;
  }
  constexpr bool b23 = KEEP != KEEP_W && kB23;   // (KEEP_NONE) B3's q, k sums in B2's chunks
#pragma omp parallel num_threads(p.threads)
  {
  const int t = omp_get_thread_num();
  pin_self(pins, t);
  r1.claim(t, [&](int ch) {
  for (int i = ch * CH; i < std::min(p.n, ch * CH + CH); ++i) {
    constexpr int KB = 64;                 // slots per block of the harmonics' vector pass
    alignas(64) T av1[F];
    {                                      // the outputs' lines (pin.h): gv1's row, the slots' GA, gce, grt, gu
      const size_t a0 = (size_t)i * p.K;
      cpupin::prefetchw_span(gv1 + (size_t)i * F, sizeof(T) * F);
      cpupin::prefetchw_span(GA.data() + a0 * S2, sizeof(T) * p.K * S2);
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
    // the harmonics' part of a block of slots, vectorized over the slots: channel 2's score
    // cotangents, u's cotangents, ce's
    auto flush = [&]() {
#pragma omp simd
      for (int t = 0; t < nb; ++t) ylm_s(yk, ux[t], uy[t], uz[t], &Yc[0][t], KB);
      for (int e = 0; e < NH; ++e)
        for (int t = 0; t < nb; ++t) ga2[e][t] = 0;
      for (int y = 0; y < NY; ++y)
        for (int t = 0; t < nb; ++t) gYc[y][t] = 0;
      for (int m = 0; m < M; ++m) {
        const int e = p.md[m], yc = p.yc[m];
        const T g = gEi[m];
#pragma omp simd
        for (int t = 0; t < nb; ++t) {
          ga2[e][t] += g * Yc[yc][t];
          gYc[yc][t] += cc[t] * s2[e][t] * g;
        }
      }
#pragma omp simd
      for (int t = 0; t < nb; ++t) ylm_vjp_s(yk, ux[t], uy[t], uz[t], &gYc[0][t], KB, gx[t], gy[t], gz[t]);
      for (int t = 0; t < nb; ++t) {
        const size_t a = (size_t)slot[t];
        T* ga = GA.data() + a * S2;
        const T* s = S + a * S2;
        T gcs = 0;
        for (int h = 0; h < NH; ++h) {
          ga[NH + h] = ga2[h][t];
          gcs += ga[h] * s[h] + ga2[h][t] * s[NH + h];
        }
        gce[a] = gcs;
        gu[3 * a] = gx[t]; gu[3 * a + 1] = gy[t]; gu[3 * a + 2] = gz[t];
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
      T* ga = GA.data() + a * S2;
      if (c == T(0) || r < 0) {
        for (int t = 0; t < S2; ++t) ga[t] = 0;
        gce[a] = 0; grt[a] = 0; gu[3 * a] = gu[3 * a + 1] = gu[3 * a + 2] = 0;
        continue;
      }
      const size_t fj = (size_t)p.nbr[a] * F;
      const T *v1j = p.v1 + fj, *gXj = gmx + fj;
      const T* sr = S + (size_t)r * S2;
      const T cr = p.ce[r];
      if constexpr (G % VW<T> == 0 && NH % 4 == 0) {   // four heads' dot products reduced together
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
  });
  }
#pragma omp parallel num_threads(p.threads)
  {
    using B2Batch = Batch<T, b23, true, b23>;  // (b23: the filters too, from the same table rows)
    B2Batch b;
    [[maybe_unused]] FiltRing<T>* ring = nullptr;
    if constexpr (b23) { ring = &filt_ring<T>(); ring->ensure(ring_rows); }
    alignas(64) T gt1[P][F], gt2[P][F], gh1[P][SH], gh2[P][SH];
    r2.claim(omp_get_thread_num(), [&](int ch) {
    auto zero = [&](size_t a, int r) {
      if (r >= 0) {           // a pair past the cutoff: both slots' rt cotangents and its gcin are zero
        grt[a] = 0; grt[r] = 0;
        T* gp = Gp + (size_t)p.pidx[a] * NH;
        for (int e = 0; e < NH; ++e) gp[e] = 0;
      }
    };
    each_pair_batch(p, ch * CH, std::min(p.n, ch * CH + CH), b, zero, [&](B2Batch& bb) {
      for (int q = 0; q < P; ++q) {
        if (q >= bb.np) {
          for (int f = 0; f < F; ++f) gt1[q][f] = gt2[q][f] = 0;
          continue;
        }
        const size_t fi = (size_t)bb.ii[q] * F;
        const T *q1i = p.q1 + fi, *k1i = p.k1 + fi, *q2i = p.q2 + fi, *k2i = p.k2 + fi;
        const size_t fj = (size_t)bb.j[q] * F;
        const T *q1j = p.q1 + fj, *k1j = p.k1 + fj, *q2j = p.q2 + fj, *k2j = p.k2 + fj;
        const T *ga = GA.data() + (size_t)bb.a[q] * S2, *gb = GA.data() + (size_t)bb.b[q] * S2;
        const T c = bb.c[q], cb = p.ce[bb.b[q]];
        T ra = 0, rb = 0;
        if constexpr (G % VW<T> == 0) {
          // explicit vectors (GCC 11 left the simd-pragma form of this loop scalar: ~3.4k
          // instructions a pair), the rt sums kept in lanes across the heads, reduced once
          V<T> va{}, vb{};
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
              va += o1 * d1 + o2 * d2;
              vb += p1 * d1 + p2 * d2;
            }
          }
          ra = hsum<T>(va); rb = hsum<T>(vb);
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
              gt1[q][f] = o1 + p1;
              gt2[q][f] = o2 + p2;
              sa += o1 * bb.dr1[q][f] + o2 * bb.dr2[q][f];
              sb += p1 * bb.dr1[q][f] + p2 * bb.dr2[q][f];
            }
            ra += sa; rb += sb;
          }
        }
        grt[bb.a[q]] = ra;
        grt[bb.b[q]] = rb;
      }
      gemm_gt_wbt<T>(gt1, p.wbt1, gh1);
      gemm_gt_wbt<T>(gt2, p.wbt2, gh2);
      // the silu's backward and the per-degree inputs' cotangents gcin, once per pair at pidx
      // (B3 forms each atom's ev cotangent gcin[deg] (ev_self - ev_partner) from them)
      for (int q = 0; q < bb.np; ++q) {
        T* gp = Gp + (size_t)bb.pid[q] * NH;
        if constexpr (SH % VW<T> == 0) {
          constexpr int NV = SH / VW<T>;
          V<T> g1[NV], g2[NV];
          for (int k = 0; k < NV; ++k) {
            const int s = k * VW<T>;
            const V<T> sa = vload(bb.sg1[q] + s), sb = vload(bb.sg2[q] + s);
            g1[k] = vload(gh1[q] + s) * (sa * (T(1) + vload(bb.pre1[q] + s) * (T(1) - sa)));
            g2[k] = vload(gh2[q] + s) * (sb * (T(1) + vload(bb.pre2[q] + s) * (T(1) - sb)));
          }
          for (int e = 0; e < NH; ++e) {
            V<T> x{};
            for (int k = 0; k < NV; ++k)
              x += g1[k] * vload(p.wa1 + e * SH + k * VW<T>) + g2[k] * vload(p.wa2 + e * SH + k * VW<T>);
            gp[e] = T(2) * hsum<T>(x) * p.cdeg[e];
          }
        } else {
#pragma omp simd
          for (int s = 0; s < SH; ++s) {
            const T sa = bb.sg1[q][s], sb = bb.sg2[q][s];
            gh1[q][s] *= sa * (T(1) + bb.pre1[q][s] * (T(1) - sa));
            gh2[q][s] *= sb * (T(1) + bb.pre2[q][s] * (T(1) - sb));
          }
          for (int e = 0; e < NH; ++e) {
            T x = 0;
            for (int s = 0; s < SH; ++s) x += gh1[q][s] * p.wa1[e * SH + s] + gh2[q][s] * p.wa2[e * SH + s];
            gp[e] = T(2) * x * p.cdeg[e];
          }
        }
      }
      if constexpr (b23)                   // the batch's filters to the ring (B3's q, k sums below)
        if (ring->rows)
          for (int q = 0; q < bb.np; ++q) {
            const int x = bb.pid[q] & (ring->rows - 1);
            std::memcpy(ring->w + (size_t)x * 2 * F, bb.loc[q], sizeof(T) * 2 * F);
            ring->tag[x] = ctag | (uint32_t)bb.pid[q];
          }
    }, [&](size_t, int r) {
#ifndef NO_PREFETCH_REV
      __builtin_prefetch(GA.data() + (size_t)r * S2);
      __builtin_prefetch(grt + r, 1);
      __builtin_prefetch(p.ce + r);
#endif
    });
    if constexpr (b23) b3_qk_chunk<T>(p, ch, *ring, ctag, GA.data(), gq1, gk1, gq2, gk2);
    });
  }
  if constexpr (KEEP == KEEP_W) {          // the kept filters
#pragma omp parallel num_threads(p.threads)
  {
  r3.claim(omp_get_thread_num(), [&](int ch) {
  for (int i = ch * CH; i < std::min(p.n, ch * CH + CH); ++i) {
    alignas(64) T aq1[F], ak1[F], aq2[F], ak2[F], aev[M];
    {                                      // the outputs' lines (pin.h), written after the slots
      const size_t fo = (size_t)i * F;
      cpupin::prefetchw_span(gq1 + fo, sizeof(T) * F); cpupin::prefetchw_span(gk1 + fo, sizeof(T) * F);
      cpupin::prefetchw_span(gq2 + fo, sizeof(T) * F); cpupin::prefetchw_span(gk2 + fo, sizeof(T) * F);
      cpupin::prefetchw_span(gev + (size_t)i * M, sizeof(T) * M);
    }
    for (int f = 0; f < F; ++f) aq1[f] = ak1[f] = aq2[f] = ak2[f] = 0;
    for (int m = 0; m < M; ++m) aev[m] = 0;
    const T* evi = p.ev + (size_t)i * M;
    for (int k = 0; k < p.K; ++k) {
      const size_t a = (size_t)i * p.K + k;
      if (k + LA < p.K && p.rev[a + LA] >= 0) {
        const size_t fl = (size_t)p.nbr[a + LA] * F;
        prefetch_span(p.q1 + fl, sizeof(T) * F); prefetch_span(p.k1 + fl, sizeof(T) * F);
        prefetch_span(p.q2 + fl, sizeof(T) * F); prefetch_span(p.k2 + fl, sizeof(T) * F);
        prefetch_span(p.ev + (size_t)p.nbr[a + LA] * M, sizeof(T) * M);
        if (p.pidx[a + LA] >= 0) {
          prefetch_span(Wst + (size_t)p.pidx[a + LA] * 2 * F, sizeof(T) * 2 * F);
          __builtin_prefetch(Gp + (size_t)p.pidx[a + LA] * NH);
        }
        prefetch_span(GA.data() + (size_t)p.rev[a + LA] * S2, sizeof(T) * S2);
      }
      const int r = p.rev[a];
      if (r < 0) continue;
      // the ev cotangent: B2's gcin of the pair (zero past the cutoff), each atom's own share
      // gcin[deg] (ev_self - ev_partner) (as B2's -/+ gcin (ev_upper - ev_lower), bit for bit)
      {
        const T* gp = Gp + (size_t)p.pidx[a] * NH;
        const T* evj = p.ev + (size_t)p.nbr[a] * M;
#ifdef ATTN_PERM
        if constexpr (std::is_same<T, float>::value && M % 8 == 0 && NH <= 8) {
          const __m256 g8 = load_g(gp);
          for (int m = 0; m < M; m += 8) {
            const __m256 g = perm_g(g8, p.md + m);
            const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(evi + m), _mm256_loadu_ps(evj + m));
            _mm256_storeu_ps(aev + m, _mm256_fmadd_ps(g, d, _mm256_loadu_ps(aev + m)));
          }
        } else
#endif
        if (p.mrun) {
          for (int e = 0; e < NH; ++e) {
            const T g = gp[e];
            for (int m = p.moff[e]; m < p.moff[e + 1]; ++m) aev[m] += g * (evi[m] - evj[m]);
          }
        } else {
          for (int m = 0; m < M; ++m) aev[m] += gp[p.md[m]] * (evi[m] - evj[m]);
        }
      }
      const T c = p.ce[a];
      if (c == T(0)) continue;
      const size_t fj = (size_t)p.nbr[a] * F;
      const T *q1j = p.q1 + fj, *k1j = p.k1 + fj, *q2j = p.q2 + fj, *k2j = p.k2 + fj;
      const T* w1 = Wst + (size_t)p.pidx[a] * 2 * F;
      const T* w2 = w1 + F;
      const T *ga = GA.data() + a * S2, *gr = GA.data() + (size_t)r * S2;
      const T cr = p.ce[r];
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
    }
    const size_t fi = (size_t)i * F;
    std::memcpy(gq1 + fi, aq1, sizeof(T) * F);
    std::memcpy(gk1 + fi, ak1, sizeof(T) * F);
    std::memcpy(gq2 + fi, aq2, sizeof(T) * F);
    std::memcpy(gk2 + fi, ak2, sizeof(T) * F);
    std::memcpy(gev + (size_t)i * M, aev, sizeof(T) * M);
  }
  });
  }
  } else {                                 // (KEEP_NONE) the filters built again
#pragma omp parallel num_threads(p.threads)
  {
  if constexpr (b23) {                     // the q, k sums done in B2's chunks: the ev sums
    r3.claim(omp_get_thread_num(), [&](int ch) {
    for (int i = ch * CH; i < std::min(p.n, ch * CH + CH); ++i) {
      alignas(64) T aev[M];
      cpupin::prefetchw_span(gev + (size_t)i * M, sizeof(T) * M);
      for (int m = 0; m < M; ++m) aev[m] = 0;
      const T* evi = p.ev + (size_t)i * M;
      for (int k = 0; k < p.K; ++k) {
        const size_t a = (size_t)i * p.K + k;
        if (k + LA < p.K && p.rev[a + LA] >= 0) {
          prefetch_span(p.ev + (size_t)p.nbr[a + LA] * M, sizeof(T) * M);
          if (p.pidx[a + LA] >= 0) __builtin_prefetch(Gp + (size_t)p.pidx[a + LA] * NH);
        }
        if (p.rev[a] < 0) continue;
        // B2's gcin of the pair (zero past the cutoff), each atom's own share gcin[deg] (ev_self -
        // ev_partner): B3's sums, in its order
        const T* gp = Gp + (size_t)p.pidx[a] * NH;
        const T* evj = p.ev + (size_t)p.nbr[a] * M;
#ifdef ATTN_PERM
        if constexpr (std::is_same<T, float>::value && M % 8 == 0 && NH <= 8) {
          const __m256 g8 = load_g(gp);
          for (int m = 0; m < M; m += 8) {
            const __m256 g = perm_g(g8, p.md + m);
            const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(evi + m), _mm256_loadu_ps(evj + m));
            _mm256_storeu_ps(aev + m, _mm256_fmadd_ps(g, d, _mm256_loadu_ps(aev + m)));
          }
        } else
#endif
        if (p.mrun) {
          for (int e = 0; e < NH; ++e) {
            const T g = gp[e];
            for (int m = p.moff[e]; m < p.moff[e + 1]; ++m) aev[m] += g * (evi[m] - evj[m]);
          }
        } else {
          for (int m = 0; m < M; ++m) aev[m] += gp[p.md[m]] * (evi[m] - evj[m]);
        }
      }
      std::memcpy(gev + (size_t)i * M, aev, sizeof(T) * M);
    }
    });
  } else {
  // the filters of P slots at a time built again by the forward's code (Batch::run) from each
  // pair's canonical slot (its lower atom's: rt there, diff = ev_upper - ev_lower): the forward's
  // filters bit for bit; each slot's sums then in slot order, as KEEP_W's (the same arithmetic),
  // the rows of a ring hit (FiltRing) in their place among the built ones
  const int t = omp_get_thread_num();
  FiltRing<T>& ring = filt_ring<T>();
  ring.ensure(ring_rows);
  const int rmask = ring.rows - 1;
  const int own_lo = t < r3.R ? std::min(p.n, r3.first(t) * CH) : 0;
  const int own_hi = t < r3.R ? std::min(p.n, r3.first(t + 1) * CH) : 0;
  Batch<T, true, false> bw;
  int bring[P];                            // a batch entry's ring row to keep it in (-1: none)
  static thread_local cpupin::tvector<int> qv;  // the atom's slots waiting for their sums, in slot order:
  qv.resize(2 * (size_t)p.K + 2 * P);      // (slot, batch entry >= 0 or ~ring row)
  int* const qs = qv.data();
  r3.claim(t, [&](int ch) {
  for (int i = ch * CH; i < std::min(p.n, ch * CH + CH); ++i) {
    alignas(64) T aq1[F], ak1[F], aq2[F], ak2[F], aev[M];
    {                                      // the outputs' lines (pin.h), written after the slots
      const size_t fo = (size_t)i * F;
      cpupin::prefetchw_span(gq1 + fo, sizeof(T) * F); cpupin::prefetchw_span(gk1 + fo, sizeof(T) * F);
      cpupin::prefetchw_span(gq2 + fo, sizeof(T) * F); cpupin::prefetchw_span(gk2 + fo, sizeof(T) * F);
      cpupin::prefetchw_span(gev + (size_t)i * M, sizeof(T) * M);
    }
    for (int f = 0; f < F; ++f) aq1[f] = ak1[f] = aq2[f] = ak2[f] = 0;
    for (int m = 0; m < M; ++m) aev[m] = 0;
    const T* evi = p.ev + (size_t)i * M;
    // slot a's q and k sums from its pair's filters w1, w2 (KEEP_W's loop)
    auto qk = [&](size_t a, const T* w1, const T* w2) {
      const int r = p.rev[a];
      const T c = p.ce[a];
      const size_t fj = (size_t)p.nbr[a] * F;
      const T *q1j = p.q1 + fj, *k1j = p.k1 + fj, *q2j = p.q2 + fj, *k2j = p.k2 + fj;
      const T *ga = GA.data() + a * S2, *gr = GA.data() + (size_t)r * S2;
      const T cr = p.ce[r];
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
    };
    int nq = 0;
    // the batch's filters built, every waiting slot's sums in slot order, then the batch's rows the
    // ring keeps (after the sums: a waiting hit's row may be the one a new row replaces)
    auto flush = [&]() {
      if (bw.np) bw.run(p);
      for (int e = 0; e < nq; ++e) {
        const int src = qs[2 * e + 1];
        if (src >= 0) qk((size_t)qs[2 * e], bw.w1[src], bw.w2[src]);
        else { const T* w = ring.w + (size_t)~src * 2 * F; qk((size_t)qs[2 * e], w, w + F); }
      }
      for (int q = 0; q < bw.np; ++q)
        if (bring[q] >= 0) {
          std::memcpy(ring.w + (size_t)bring[q] * 2 * F, bw.loc[q], sizeof(T) * 2 * F);
          ring.tag[bring[q]] = ctag | (uint32_t)bw.pid[q];
        }
      bw.np = 0;
      nq = 0;
    };
    bw.np = 0;
    for (int k = 0; k < p.K; ++k) {
      const size_t a = (size_t)i * p.K + k;
      if (k + LA < p.K && p.rev[a + LA] >= 0) {
        const size_t fl = (size_t)p.nbr[a + LA] * F;
        prefetch_span(p.q1 + fl, sizeof(T) * F); prefetch_span(p.k1 + fl, sizeof(T) * F);
        prefetch_span(p.q2 + fl, sizeof(T) * F); prefetch_span(p.k2 + fl, sizeof(T) * F);
        prefetch_span(p.ev + (size_t)p.nbr[a + LA] * M, sizeof(T) * M);
        if (p.pidx[a + LA] >= 0) __builtin_prefetch(Gp + (size_t)p.pidx[a + LA] * NH);
        if (p.nbr[a + LA] < i) __builtin_prefetch(p.rt + p.rev[a + LA]);   // the canonical slot's rt
        prefetch_span(GA.data() + (size_t)p.rev[a + LA] * S2, sizeof(T) * S2);
      }
      const int r = p.rev[a];
      if (r < 0) continue;
      // the ev cotangent: B2's gcin of the pair (zero past the cutoff), each atom's own share
      // gcin[deg] (ev_self - ev_partner) (as B2's -/+ gcin (ev_upper - ev_lower), bit for bit)
      {
        const T* gp = Gp + (size_t)p.pidx[a] * NH;
        const T* evj = p.ev + (size_t)p.nbr[a] * M;
#ifdef ATTN_PERM
        if constexpr (std::is_same<T, float>::value && M % 8 == 0 && NH <= 8) {
          const __m256 g8 = load_g(gp);
          for (int m = 0; m < M; m += 8) {
            const __m256 g = perm_g(g8, p.md + m);
            const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(evi + m), _mm256_loadu_ps(evj + m));
            _mm256_storeu_ps(aev + m, _mm256_fmadd_ps(g, d, _mm256_loadu_ps(aev + m)));
          }
        } else
#endif
        if (p.mrun) {
          for (int e = 0; e < NH; ++e) {
            const T g = gp[e];
            for (int m = p.moff[e]; m < p.moff[e + 1]; ++m) aev[m] += g * (evi[m] - evj[m]);
          }
        } else {
          for (int m = 0; m < M; ++m) aev[m] += gp[p.md[m]] * (evi[m] - evj[m]);
        }
      }
      const T c = p.ce[a];
      if (c == T(0)) continue;
      const int j = p.nbr[a], q = bw.np, pid = p.pidx[a];
      qs[2 * nq] = (int)a;
      if (j < i && ring.rows) {             // the upper slot: the lower atom's build may be in the ring
        const int x = pid & rmask;
        if (ring.tag[x] == (ctag | (uint32_t)pid)) { qs[2 * nq + 1] = ~x; ++nq; continue; }
      }
      if (j > i) { bw.ii[q] = i; bw.j[q] = j; bw.a[q] = (int)a; }
      else { bw.ii[q] = j; bw.j[q] = i; bw.a[q] = r; }
      bw.pid[q] = pid;
      bring[q] = ring.rows && j > i && i >= own_lo && j < own_hi && j - i <= ring_win ? (pid & rmask) : -1;
      qs[2 * nq + 1] = q;
      ++nq;
      if (++bw.np == P) flush();
    }
    if (nq) flush();
    const size_t fi = (size_t)i * F;
    std::memcpy(gq1 + fi, aq1, sizeof(T) * F);
    std::memcpy(gk1 + fi, ak1, sizeof(T) * F);
    std::memcpy(gq2 + fi, aq2, sizeof(T) * F);
    std::memcpy(gk2 + fi, ak2, sizeof(T) * F);
    std::memcpy(gev + (size_t)i * M, aev, sizeof(T) * M);
  }
  });
  }                                        // (b23)
  }
  }
}

// both slots' unit vectors of a batch's pairs (slot a at q, slot b at P + q; unused: 0)
template <typename T, bool W, bool DERIV>
static inline void batch_u(const Params<T>& p, const Batch<T, W, DERIV>& bb, T* ux, T* uy, T* uz) {
  for (int q = 0; q < P; ++q) {
    if (q < bb.np) {
      const T *ua = p.u + 3 * (size_t)bb.a[q], *ub = p.u + 3 * (size_t)bb.b[q];
      ux[q] = ua[0]; uy[q] = ua[1]; uz[q] = ua[2];
      ux[P + q] = ub[0]; uy[P + q] = ub[1]; uz[P + q] = ub[2];
    } else {
      ux[q] = uy[q] = uz[q] = ux[P + q] = uy[P + q] = uz[P + q] = T(0);
    }
  }
}

// ---- each pair whole: the bodies of the colour and halo paths ----------------------------
// A pair {i, j} (i its computing atom, Own) at a time with both directions' sums written to both
// atoms: i's straight into its rows, j's into its rows or (the halo path: j outside i's thread's
// range, pid >= 0) into row pid of the halo rows. The per-pair arithmetic is the gather path's
// (the same vector forms: the scores' dot products, B1's, B2's dE/dw and silu, the harmonics'
// sums by degree run); only the order the sums take differs.
constexpr int WF = F + M;                  // a halo row: the forward's mx | mev
constexpr int WB = 5 * F + M;              // the backward's gq1 | gk1 | gq2 | gk2 | gv1 | gev

template <typename T>
struct FwdOut { T *mx, *mev, *halo; };
template <typename T>
struct BwdOut { T *gq1, *gk1, *gq2, *gk2, *gv1, *gev, *gce, *grt, *gu, *halo; };

// both directions' scores of a pair: sa (i <- j) = q_i w k_j, sb (j <- i) = q_j w k_i per head,
// channel 1 then 2 (the gather forward's forms)
template <typename T>
static inline void pair_scores(const T* q1i, const T* k1i, const T* q2i, const T* k2i, const T* q1j, const T* k1j,
                               const T* q2j, const T* k2j, const T* w1, const T* w2, T* sa, T* sb) {
  if constexpr (G % VW<T> == 0) {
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
      sa[h] = dot3(q1i + o, w1 + o, k1j + o);
      sa[NH + h] = dot3(q2i + o, w2 + o, k2j + o);
      sb[h] = dot3(q1j + o, w1 + o, k1i + o);
      sb[NH + h] = dot3(q2j + o, w2 + o, k2i + o);
    }
  }
}

// d[h] = x_h . y_h per head (B1's form)
template <typename T>
static inline void head_dots(const T* x, const T* y, T* d) {
  if constexpr (G % VW<T> == 0 && NH % 4 == 0) {
    for (int h = 0; h < NH; h += 4) {
      V<T> s[4] = {};
      for (int e = 0; e < 4; ++e)
        for (int g = 0; g < G; g += VW<T>) {
          const int f = (h + e) * G + g;
          s[e] += vload(x + f) * vload(y + f);
        }
      sum4<T>(s[0], s[1], s[2], s[3], d + h);
    }
  } else {
    for (int h = 0; h < NH; ++h) d[h] = dot2(x + h * G, y + h * G);
  }
}

// out[h G + g] += (c s[h]) v[h G + g]
template <typename T>
static inline void axpy_heads(T* out, T c, const T* s, const T* v) {
  for (int h = 0; h < NH; ++h) {
    const T A = c * s[h];
    if constexpr (G % VW<T> == 0) {
      const V<T> Av = vsplat(A);
      for (int g = 0; g < G; g += VW<T>) {
        const int f = h * G + g;
        vstore(out + f, vload(out + f) + Av * vload(v + f));
      }
    } else {
      for (int g = 0; g < G; ++g) out[h * G + g] += A * v[h * G + g];
    }
  }
}

// out[m] += c s2[deg m] Y[yc m] (the gather forward's message forms)
template <typename T>
static inline void ev_msg(const Params<T>& p, T c, const T* s2, const T* Y, T* out) {
  if (p.mrun && p.yid) {
#ifdef ATTN_PERM
    if constexpr (std::is_same<T, float>::value && M % 8 == 0 && NH <= 8 && M <= NY) {
      const __m256 A2 = _mm256_mul_ps(_mm256_set1_ps(c), load_g(s2));
      for (int m = 0; m < M; m += 8)
        _mm256_storeu_ps(out + m, _mm256_fmadd_ps(perm_g(A2, p.md + m), _mm256_loadu_ps(Y + m), _mm256_loadu_ps(out + m)));
      return;
    }
#endif
    for (int e = 0; e < NH; ++e) {
      const T A2 = c * s2[e];
      for (int m = p.moff[e]; m < p.moff[e + 1]; ++m) out[m] += A2 * Y[m];
    }
  } else {
    for (int m = 0; m < M; ++m) out[m] += c * s2[p.md[m]] * Y[p.yc[m]];
  }
}

// ei[m] -= g[deg m] diff[m], ej[m] += g[deg m] diff[m] (diff = ev_j - ev_i)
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
#endif
  for (int m = 0; m < M; ++m) {
    const T v = g[p.md[m]] * diff[m];
    ei[m] -= v;
    ej[m] += v;
  }
}

// the forward of a batch: both directions' scores, both atoms' messages
template <typename T>
static inline void pair_fwd(const Params<T>& p, const YC<T>& yk, Batch<T, true, false>& bb, const FwdOut<T>& o) {
  alignas(64) T ux[2 * P], uy[2 * P], uz[2 * P], Ys[NY][2 * P];
  batch_u(p, bb, ux, uy, uz);
#pragma omp simd
  for (int t = 0; t < 2 * P; ++t) ylm_s(yk, ux[t], uy[t], uz[t], &Ys[0][t], 2 * P);
  for (int q = 0; q < bb.np; ++q) {
    const int i = bb.ii[q], j = bb.j[q];
    const T ca = bb.c[q], cb = p.ce[bb.b[q]];
    const size_t fi = (size_t)i * F, fj = (size_t)j * F;
    const T *q1i = p.q1 + fi, *k1i = p.k1 + fi, *q2i = p.q2 + fi, *k2i = p.k2 + fi, *v1i = p.v1 + fi;
    const T *q1j = p.q1 + fj, *k1j = p.k1 + fj, *q2j = p.q2 + fj, *k2j = p.k2 + fj, *v1j = p.v1 + fj;
    T sa[2 * NH], sb[2 * NH];
    pair_scores(q1i, k1i, q2i, k2i, q1j, k1j, q2j, k2j, bb.w1[q], bb.w2[q], sa, sb);
    alignas(32) T Ya[NY], Yb[NY];
    for (int y = 0; y < NY; ++y) { Ya[y] = Ys[y][q]; Yb[y] = Ys[y][P + q]; }
    axpy_heads(o.mx + fi, ca, sa, v1j);
    ev_msg(p, ca, sa + NH, Ya, o.mev + (size_t)i * M);
    if (cb == T(0)) continue;
    T *xj, *ej;
    if (bb.pid[q] >= 0) { xj = o.halo + (size_t)bb.pid[q] * WF; ej = xj + F; }
    else { xj = o.mx + fj; ej = o.mev + (size_t)j * M; }
    axpy_heads(xj, cb, sb, v1i);
    ev_msg(p, cb, sb + NH, Yb, ej);
  }
}

// the backward of a batch: per pair both directions' score cotangents, the ce, u, rt cotangents of
// both slots (written whole, zero where a slot's ce is), v's (as sender), q's and k's of both atoms
// (from the batch's recomputed filters), the filters' backward to both atoms' ev
template <typename T>
static inline void pair_bwd(const Params<T>& p, const YC<T>& yk, Batch<T, true, true>& bb, const T* gmx, const T* gmev,
                            const BwdOut<T>& o, T (*gt1)[F], T (*gt2)[F], T (*gh1)[SH], T (*gh2)[SH]) {
  alignas(64) T ux[2 * P], uy[2 * P], uz[2 * P], Ys[NY][2 * P], gYs[NY][2 * P], gx[2 * P], gy[2 * P], gz[2 * P];
  batch_u(p, bb, ux, uy, uz);
#pragma omp simd
  for (int t = 0; t < 2 * P; ++t) ylm_s(yk, ux[t], uy[t], uz[t], &Ys[0][t], 2 * P);
  for (int y = 0; y < NY; ++y)
    for (int t = 0; t < 2 * P; ++t) gYs[y][t] = T(0);
  T* jrow[P][6];                           // the partners' rows (or halo rows): q1 k1 q2 k2 v1 ev
  for (int q = 0; q < P; ++q) {
    if (q >= bb.np) {
      for (int f = 0; f < F; ++f) gt1[q][f] = gt2[q][f] = T(0);
      continue;
    }
    const int i = bb.ii[q], j = bb.j[q], a = bb.a[q], r = bb.b[q];
    const T ca = bb.c[q], cb = p.ce[r];
    const size_t fi = (size_t)i * F, fj = (size_t)j * F;
    const T *q1i = p.q1 + fi, *k1i = p.k1 + fi, *q2i = p.q2 + fi, *k2i = p.k2 + fi, *v1i = p.v1 + fi;
    const T *q1j = p.q1 + fj, *k1j = p.k1 + fj, *q2j = p.q2 + fj, *k2j = p.k2 + fj, *v1j = p.v1 + fj;
    const T *gXi = gmx + fi, *gXj = gmx + fj, *gEi = gmev + (size_t)i * M, *gEj = gmev + (size_t)j * M;
    const T *w1 = bb.w1[q], *w2 = bb.w2[q], *d1 = bb.dr1[q], *d2 = bb.dr2[q];
    T** jr = jrow[q];
    if (bb.pid[q] >= 0) {
      T* h = o.halo + (size_t)bb.pid[q] * WB;
      for (int k = 0; k < 6; ++k) jr[k] = h + (size_t)k * F;
    } else {
      jr[0] = o.gq1 + fj; jr[1] = o.gk1 + fj; jr[2] = o.gq2 + fj; jr[3] = o.gk2 + fj; jr[4] = o.gv1 + fj;
      jr[5] = o.gev + (size_t)j * M;
    }
    // the scores' cotangents of slot a (i <- j) and slot b (j <- i; zero if its ce is)
    T ga[2 * NH], gb[2 * NH], sa[2 * NH], sb[2 * NH];
    head_dots(gXi, v1j, ga);
    for (int e = 0; e < NH; ++e) ga[NH + e] = gb[NH + e] = T(0);
    for (int m = 0; m < M; ++m) ga[NH + p.md[m]] += gEi[m] * Ys[p.yc[m]][q];
    if (cb != T(0)) {
      head_dots(gXj, v1i, gb);
      for (int m = 0; m < M; ++m) gb[NH + p.md[m]] += gEj[m] * Ys[p.yc[m]][P + q];
    } else {
      for (int h = 0; h < NH; ++h) gb[h] = T(0);
    }
    pair_scores(q1i, k1i, q2i, k2i, q1j, k1j, q2j, k2j, w1, w2, sa, sb);
    // ce's, u's (the harmonics' part, vectorized below), v's
    {
      T g = 0, gr = 0;
      for (int h = 0; h < NH; ++h) {
        g += ga[h] * sa[h] + ga[NH + h] * sa[NH + h];
        gr += gb[h] * sb[h] + gb[NH + h] * sb[NH + h];
      }
      o.gce[a] = g;
      o.gce[r] = gr;
      for (int m = 0; m < M; ++m) {
        gYs[p.yc[m]][q] += ca * sa[NH + p.md[m]] * gEi[m];
        gYs[p.yc[m]][P + q] += cb * sb[NH + p.md[m]] * gEj[m];
      }
      axpy_heads(jr[4], ca, sa, gXi);
      if (cb != T(0)) axpy_heads(o.gv1 + fi, cb, sb, gXj);
    }
    // dE/dw of both directions (gt), rt's of both slots, q's and k's of both atoms
    T *aq1 = o.gq1 + fi, *ak1 = o.gk1 + fi, *aq2 = o.gq2 + fi, *ak2 = o.gk2 + fi;
    T *bq1 = jr[0], *bk1 = jr[1], *bq2 = jr[2], *bk2 = jr[3];
    T ra = 0, rb = 0;
    if constexpr (G % VW<T> == 0) {
      V<T> va{}, vb{};
      for (int h = 0; h < NH; ++h) {
        const T x1 = ca * ga[h], x2 = ca * ga[NH + h], y1 = cb * gb[h], y2 = cb * gb[NH + h];
        const V<T> X1 = vsplat(x1), X2 = vsplat(x2), Y1 = vsplat(y1), Y2 = vsplat(y2);
        for (int g = 0; g < G; g += VW<T>) {
          const int f = h * G + g;
          const V<T> o1 = X1 * vload(q1i + f) * vload(k1j + f), o2 = X2 * vload(q2i + f) * vload(k2j + f);
          const V<T> p1 = Y1 * vload(q1j + f) * vload(k1i + f), p2 = Y2 * vload(q2j + f) * vload(k2i + f);
          vstore(gt1[q] + f, o1 + p1);
          vstore(gt2[q] + f, o2 + p2);
          const V<T> e1 = vload(d1 + f), e2 = vload(d2 + f);
          va += o1 * e1 + o2 * e2;
          vb += p1 * e1 + p2 * e2;
        }
        for (int g = 0; g < G; g += VW<T>) {
          const int f = h * G + g;
          const V<T> u1 = vload(w1 + f), u2 = vload(w2 + f);
          vstore(aq1 + f, vload(aq1 + f) + X1 * u1 * vload(k1j + f));
          vstore(aq2 + f, vload(aq2 + f) + X2 * u2 * vload(k2j + f));
          vstore(ak1 + f, vload(ak1 + f) + Y1 * vload(q1j + f) * u1);
          vstore(ak2 + f, vload(ak2 + f) + Y2 * vload(q2j + f) * u2);
        }
        for (int g = 0; g < G; g += VW<T>) {
          const int f = h * G + g;
          const V<T> u1 = vload(w1 + f), u2 = vload(w2 + f);
          vstore(bq1 + f, vload(bq1 + f) + Y1 * u1 * vload(k1i + f));
          vstore(bq2 + f, vload(bq2 + f) + Y2 * u2 * vload(k2i + f));
          vstore(bk1 + f, vload(bk1 + f) + X1 * vload(q1i + f) * u1);
          vstore(bk2 + f, vload(bk2 + f) + X2 * vload(q2i + f) * u2);
        }
      }
      ra = hsum<T>(va); rb = hsum<T>(vb);
    } else {
      for (int h = 0; h < NH; ++h) {
        const int o0 = h * G;
        const T x1 = ca * ga[h], x2 = ca * ga[NH + h], y1 = cb * gb[h], y2 = cb * gb[NH + h];
        T s1 = 0, s2 = 0;
        for (int g = 0; g < G; ++g) {
          const int f = o0 + g;
          const T o1 = x1 * q1i[f] * k1j[f], o2 = x2 * q2i[f] * k2j[f];
          const T p1 = y1 * q1j[f] * k1i[f], p2 = y2 * q2j[f] * k2i[f];
          gt1[q][f] = o1 + p1;
          gt2[q][f] = o2 + p2;
          s1 += o1 * d1[f] + o2 * d2[f];
          s2 += p1 * d1[f] + p2 * d2[f];
        }
        ra += s1; rb += s2;
        for (int g = 0; g < G; ++g) {
          const int f = o0 + g;
          aq1[f] += x1 * w1[f] * k1j[f];
          aq2[f] += x2 * w2[f] * k2j[f];
          ak1[f] += y1 * q1j[f] * w1[f];
          ak2[f] += y2 * q2j[f] * w2[f];
          bq1[f] += y1 * w1[f] * k1i[f];
          bq2[f] += y2 * w2[f] * k2i[f];
          bk1[f] += x1 * q1i[f] * w1[f];
          bk2[f] += x2 * q2i[f] * w2[f];
        }
      }
    }
    o.grt[a] = ra;
    o.grt[r] = rb;
  }
#pragma omp simd
  for (int t = 0; t < 2 * P; ++t) ylm_vjp_s(yk, ux[t], uy[t], uz[t], &gYs[0][t], 2 * P, gx[t], gy[t], gz[t]);
  for (int q = 0; q < bb.np; ++q) {
    T* ga3 = o.gu + 3 * (size_t)bb.a[q];
    ga3[0] = gx[q]; ga3[1] = gy[q]; ga3[2] = gz[q];
    T* gb3 = o.gu + 3 * (size_t)bb.b[q];
    gb3[0] = gx[P + q]; gb3[1] = gy[P + q]; gb3[2] = gz[P + q];
  }
  // the filters' backward: to the hidden units, the per-degree inputs, both atoms' ev (B2's forms)
  gemm_gt_wbt<T>(gt1, p.wbt1, gh1);
  gemm_gt_wbt<T>(gt2, p.wbt2, gh2);
  for (int q = 0; q < bb.np; ++q) {
    T gcin[NH];
    if constexpr (SH % VW<T> == 0) {
      constexpr int NV = SH / VW<T>;
      V<T> g1[NV], g2[NV];
      for (int k = 0; k < NV; ++k) {
        const int s = k * VW<T>;
        const V<T> sa = vload(bb.sg1[q] + s), sb = vload(bb.sg2[q] + s);
        g1[k] = vload(gh1[q] + s) * (sa * (T(1) + vload(bb.pre1[q] + s) * (T(1) - sa)));
        g2[k] = vload(gh2[q] + s) * (sb * (T(1) + vload(bb.pre2[q] + s) * (T(1) - sb)));
      }
      for (int e = 0; e < NH; ++e) {
        V<T> x{};
        for (int k = 0; k < NV; ++k)
          x += g1[k] * vload(p.wa1 + e * SH + k * VW<T>) + g2[k] * vload(p.wa2 + e * SH + k * VW<T>);
        gcin[e] = T(2) * hsum<T>(x) * p.cdeg[e];
      }
    } else {
      for (int s = 0; s < SH; ++s) {
        const T sa = bb.sg1[q][s], sb = bb.sg2[q][s];
        gh1[q][s] *= sa * (T(1) + bb.pre1[q][s] * (T(1) - sa));
        gh2[q][s] *= sb * (T(1) + bb.pre2[q][s] * (T(1) - sb));
      }
      for (int e = 0; e < NH; ++e) {
        T x = 0;
        for (int s = 0; s < SH; ++s) x += gh1[q][s] * p.wa1[e * SH + s] + gh2[q][s] * p.wa2[e * SH + s];
        gcin[e] = T(2) * x * p.cdeg[e];
      }
    }
    ev_back(p, gcin, bb.diff[q], o.gev + (size_t)bb.ii[q] * M, jrow[q][5]);
  }
}

// ---- the colour path (on request: SO3LR_CPU_ATTN=colour; the gather path above by default) ---
// Each pair {i < j} once, from the spatial block of its midpoint (rows.cc's schedule, sched.h),
// its contributions written straight to both atoms: the blocks of one colour share no atom, so the
// threads take a colour's blocks at once and meet at a barrier before the next colour. Nothing per
// pair or per slot is kept between the passes: the forward accumulates both atoms' messages, the
// backward recomputes the filters (one more product with Wb per pair) and writes every cotangent
// of both atoms and of both slots in one pass. The per-pair arithmetic is the gather path's; only
// the order the sums take differs (and with it the last bits, also between thread counts: the
// schedule's colours depend on them).
//
// Each thread takes its own share of a colour's blocks first (a run of them in Morton order: a
// region of the box, the same in every colour, so the atoms' rows stay in its caches), then what
// is left of the others'. A schedule of k = 1 (one colour, made for one thread) runs on one.

static inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  asm volatile("yield");
#endif
}

static inline int team_size() {
#ifdef _OPENMP
  return omp_get_num_threads();
#else
  return 1;
#endif
}

// A barrier of the team's nt threads: spins a little (a colour takes tens to hundreds of
// microseconds), then sleeps (Linux: futex; else yields). Not OpenMP's: under
// OMP_WAIT_POLICY=PASSIVE it sleeps at once. Not a long spin either: the threads of a team that
// was asleep are often woken onto fewer cores than threads (the scheduler places them near the
// waker), and a spinning thread then holds its core for a whole time slice against a teammate
// that has not arrived (~4 ms a barrier at 48 threads where measured).
#if defined(__linux__)
static inline void futex_wait(std::atomic<int>* a, int v) {
  syscall(SYS_futex, reinterpret_cast<int*>(a), FUTEX_WAIT_PRIVATE, v, nullptr, nullptr, 0);
}
static inline void futex_wake(std::atomic<int>* a) {
  syscall(SYS_futex, reinterpret_cast<int*>(a), FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}
#endif

struct alignas(64) Barrier {
  std::atomic<int> count{0};
  alignas(64) std::atomic<int> gen{0};
  void wait(int nt, int spin) {
    if (nt <= 1) return;
    const int g = gen.load(std::memory_order_acquire);
    if (count.fetch_add(1, std::memory_order_acq_rel) == nt - 1) {
      count.store(0, std::memory_order_relaxed);
      gen.store(g + 1, std::memory_order_release);
#if defined(__linux__)
      futex_wake(&gen);                    // a syscall even with no sleeper: ~1 us, once a colour
#endif
      return;
    }
    for (int s = 0; s < spin; ++s) {
      if (gen.load(std::memory_order_acquire) != g) return;
      cpu_relax();
    }
    while (gen.load(std::memory_order_acquire) == g) {
#if defined(__linux__)
      futex_wait(&gen, g);                 // returns at once if gen has moved on
#else
      std::this_thread::yield();
#endif
    }
  }
};

struct Sched {
  int C = 0, B = 0, NP = 0, k = 0;
  const int32_t *coff = nullptr, *boff = nullptr, *pair = nullptr;
};

static bool read_sched(const int32_t* s, int64_t len, int n, int K, Sched& out) {
  if (len != sched::size(n, K) || s[0] != sched::MAGIC) return false;
  out.C = s[1]; out.B = s[2]; out.NP = s[3]; out.k = s[4];
  if (out.C < 1 || out.C > sched::CMAX || out.B < 0 || out.B > sched::bmax(n) || out.NP < 0 ||
      (int64_t)out.NP > (int64_t)n * K / 2)
    return false;
  out.coff = s + sched::coff_at(); out.boff = s + sched::boff_at(); out.pair = s + sched::pair_at(n);
  return out.coff[0] == 0 && out.coff[out.C] == out.B && out.boff[0] == 0 && out.boff[out.B] == out.NP;
}

// fn(block) for the blocks of colour c thread t (of nt) claims: its share (the colour's blocks
// split into nt runs of about equal pairs), then the other runs' leftovers; returns how many of
// those it took
template <typename Fn>
static inline int claim_blocks(const Sched& s, int c, int t, int nt, Cursor* cur, Fn&& fn) {
  const int b0 = s.coff[c], b1 = s.coff[c + 1];
  if (b0 == b1) return 0;
  const int64_t w0 = s.boff[b0], w = (int64_t)s.boff[b1] - w0;
  auto first = [&](int u) -> int {
    if (u <= 0) return b0;
    if (u >= nt) return b1;
    return (int)(std::lower_bound(s.boff + b0, s.boff + b1, (int32_t)(w0 + w * u / nt)) - s.boff);
  };
  int stolen = 0;
  for (int d = 0; d < nt; ++d) {
    const int u = (t + d) % nt, lo = first(u), hi = first(u + 1);
    if (lo >= hi) continue;
    std::atomic<int>& v = cur[(size_t)c * nt + u].v;
    if (d > 0 && v.load(std::memory_order_relaxed) >= hi - lo) continue;
    for (;;) {
      const int b = lo + v.fetch_add(1, std::memory_order_relaxed);
      if (b >= hi) break;
      fn(b);
      stolen += d > 0;
    }
  }
  return stolen;
}

// spins at a barrier before sleeping (SO3LR_ATTN_SPIN; ~2000: tens of microseconds)
static int barrier_spin() {
  const char* v = std::getenv("SO3LR_ATTN_SPIN");
  return v && *v ? std::atoi(v) : 2000;
}

// the rows of the pair LA entries on in a block (both atoms: either may be the cold one)
template <typename T>
static inline void prefetch_pair(const Params<T>& p, int a, bool bwd, const T* gmx) {
#ifndef NO_PREFETCH
  const int i = a / p.K, j = p.nbr[a];
  for (int at : {i, j}) {
    const size_t f = (size_t)at * F;
    prefetch_span(p.q1 + f, sizeof(T) * F); prefetch_span(p.k1 + f, sizeof(T) * F);
    prefetch_span(p.q2 + f, sizeof(T) * F); prefetch_span(p.k2 + f, sizeof(T) * F);
    prefetch_span(p.v1 + f, sizeof(T) * F);
    if (bwd) prefetch_span(gmx + f, sizeof(T) * F);
    prefetch_span(p.ev + (size_t)at * M, sizeof(T) * M);
  }
  T t = p.rt[a] / p.spacing;
  t = t < T(0) ? T(0) : (t > T(p.nodes - 2) ? T(p.nodes - 2) : t);
  prefetch_span(p.tab + (size_t)(int)t * 4 * F, sizeof(T) * 8 * F);
#endif
}

// fill b from the claimed blocks of colour c (batches across blocks), body(b) per full batch;
// the last partial batch is the caller's (flushed before the colour's barrier)
template <typename T, bool W, bool DERIV, typename Body>
static inline void sweep_block(const Params<T>& p, const Sched& s, int blk, Batch<T, W, DERIV>& b, Body& body,
                               const T* gmx) {
  const int e0 = s.boff[blk], e1 = s.boff[blk + 1];
  for (int e = e0; e < e1; ++e) {
    if (e + LA < e1) prefetch_pair(p, s.pair[e + LA], DERIV, gmx);
    const int a = s.pair[e];
    const T c = p.ce[a];
    if (c == T(0)) continue;               // past the cutoff: the pair is absent (both slots' cotangents zero)
    b.ii[b.np] = a / p.K; b.a[b.np] = a; b.b[b.np] = p.rev[a]; b.j[b.np] = p.nbr[a]; b.pid[b.np] = -1; b.c[b.np] = c;
    if (++b.np == P) { b.run(p); body(b); b.np = 0; }
  }
}

// Forward: the messages of both atoms of each pair, straight into mx [n, F], mev [n, M].
template <typename T>
static void forward_colour(const Params<T>& p, const Sched& s, T* mx, T* mev) {
  const YC<T> yk;
  std::vector<Cursor> cur((size_t)s.C * p.threads);
  Barrier bar;
  const int spin = barrier_spin();
  const PinPlan pins = pin_plan(s.k > 1 ? p.threads : 1);
#pragma omp parallel num_threads(s.k > 1 ? p.threads : 1)
  {
    const int nt = team_size(), t = omp_get_thread_num();
    pin_self(pins, t);
    const int i0 = (int)((int64_t)p.n * t / nt), i1 = (int)((int64_t)p.n * (t + 1) / nt);
    std::memset(mx + (size_t)i0 * F, 0, sizeof(T) * F * (i1 - i0));
    std::memset(mev + (size_t)i0 * M, 0, sizeof(T) * M * (i1 - i0));
    bar.wait(nt, spin);
    Batch<T, true, false> b;
    b.np = 0;
    const FwdOut<T> out{mx, mev, nullptr};
    auto body = [&](Batch<T, true, false>& bb) { pair_fwd(p, yk, bb, out); };
    for (int c = 0; c < s.C; ++c) {
      const int st = claim_blocks(s, c, t, nt, cur.data(), [&](int blk) {
        sweep_block(p, s, blk, b, body, (const T*)nullptr);
      });
      if (b.np) { b.run(p); body(b); b.np = 0; }
      (void)st;
      bar.wait(nt, spin);
    }
  }
}

// Backward: per pair, both directions' score cotangents, the ce, u, rt cotangents of both slots,
// v's (as sender), q's and k's of both atoms (the recomputed filters), the filters' backward to
// both atoms' ev; every output zeroed first (empty slots, ce = 0 slots and pairs: zero).
template <typename T>
static void backward_colour(const Params<T>& p, const Sched& s, const T* gmx, const T* gmev, T* gce, T* grt, T* gu,
                            T* gq1, T* gk1, T* gv1, T* gq2, T* gk2, T* gev) {
  const YC<T> yk;
  std::vector<Cursor> cur((size_t)s.C * p.threads);
  Barrier bar;
  const int spin = barrier_spin();
  const PinPlan pins = pin_plan(s.k > 1 ? p.threads : 1);
#pragma omp parallel num_threads(s.k > 1 ? p.threads : 1)
  {
    const int nt = team_size(), t = omp_get_thread_num();
    pin_self(pins, t);
    const int i0 = (int)((int64_t)p.n * t / nt), i1 = (int)((int64_t)p.n * (t + 1) / nt);
    for (T* o : {gq1, gk1, gv1, gq2, gk2}) std::memset(o + (size_t)i0 * F, 0, sizeof(T) * F * (i1 - i0));
    std::memset(gev + (size_t)i0 * M, 0, sizeof(T) * M * (i1 - i0));
    std::memset(gce + (size_t)i0 * p.K, 0, sizeof(T) * p.K * (i1 - i0));
    std::memset(grt + (size_t)i0 * p.K, 0, sizeof(T) * p.K * (i1 - i0));
    std::memset(gu + (size_t)i0 * p.K * 3, 0, sizeof(T) * p.K * 3 * (i1 - i0));
    bar.wait(nt, spin);
    Batch<T, true, true> b;
    b.np = 0;
    alignas(64) T gt1[P][F], gt2[P][F], gh1[P][SH], gh2[P][SH];
    const BwdOut<T> out{gq1, gk1, gq2, gk2, gv1, gev, gce, grt, gu, nullptr};
    auto body = [&](Batch<T, true, true>& bb) { pair_bwd(p, yk, bb, gmx, gmev, out, gt1, gt2, gh1, gh2); };
    for (int c = 0; c < s.C; ++c) {
      const int st = claim_blocks(s, c, t, nt, cur.data(), [&](int blk) {
        sweep_block(p, s, blk, b, body, gmx);
      });
      if (b.np) { b.run(p); body(b); b.np = 0; }
      (void)st;
      bar.wait(nt, spin);
    }
  }
}

// ---- the halo path (sched.h's SCH2) ---------------------------------------------------------
// Each pair once, in the thread of the atom range of the atom that computes it (sched.h), with
// the colour path's bodies: that atom's sums straight to its rows, the partner's to its rows if it
// is in the same range, else to the range's halo row for it; after one barrier each range adds its
// atoms' halo rows. One pass over each thread's region, per pair the filters once (the backward:
// once more), nothing per pair or per slot through memory but the slots' own outputs; per pass
// the halo rows (a range's surface: 0.6-2.5 rows an atom, ~0.2-0.6 KB a pair, against the gather
// path's ~3.5 KB) and one barrier. A thread takes its run of ranges (its equal share of the atoms)
// in order, then what is left of the others' runs (Runs over ranges; the runs' last ranges the
// smallest). With one range a thread and no stealing the slowest thread's work was 1.2-1.5x the
// mean (12k-98k atoms, 28-82 cores). Each range writes only its own halo
// rows, so a range taken by another thread changes nothing in the sums.

// The halo rows: kept between calls (mmap'd, never shrunk), one buffer per call in flight (XLA
// may run two kernels at once), taken at a call's start and given back at its end; each range
// zeroes (and so first touches) its own rows.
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
  int lo(int, int r) const { return rlo[r]; }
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

// the pairs atoms [i0, i1) compute, their pids the halo rows
template <typename T, bool W, bool DERIV, typename Zero, typename Body>
static inline void halo_pairs(const Params<T>& p, const HSched& h, int i0, int i1, Batch<T, W, DERIV>& b, Zero& zero,
                              Body& body) {
  each_pair_batch(p, i0, i1, b, zero, body, NoPre(), h.hdest);
}

template <typename T>
static bool forward_halo(const Params<T>& p, const HSched& h, T* mx, T* mev) {
  const YC<T> yk;
  HaloBuf<T> hb((size_t)h.H * WF);
  if (!hb.ok((size_t)h.H * WF)) return false;
  T* halo = hb.p;
  const int nthr = std::max(1, std::min(p.threads, h.T / h.R));
  const PinPlan pins = pin_plan(nthr);
  Runs rr(Runs::Units(), h.T, h.T / h.R), rs(Runs::Units(), h.T, h.T / h.R);
#pragma omp parallel num_threads(nthr)
  {
    const int t = omp_get_thread_num();
    pin_self(pins, t);
    Batch<T, true, false> b;
    FwdOut<T> out{mx, mev, halo};
    auto zero = [](size_t, int) {};
    auto body = [&](Batch<T, true, false>& bb) { pair_fwd(p, yk, bb, out); };
    rr.claim(t, [&](int r) {                 // a range's rows (its atoms', its halo rows) zeroed, then its pairs
      const int i0 = h.lo(p.n, r), i1 = h.lo(p.n, r + 1);
      std::memset(mx + (size_t)i0 * F, 0, sizeof(T) * F * (i1 - i0));
      std::memset(mev + (size_t)i0 * M, 0, sizeof(T) * M * (i1 - i0));
      out.halo = halo + (size_t)h.hoff[r] * WF;    // the schedule's halo rows are the range's own
      std::memset(out.halo, 0, sizeof(T) * WF * (h.hoff[r + 1] - h.hoff[r]));
      halo_pairs(p, h, i0, i1, b, zero, body);
    });
#pragma omp barrier
    rs.claim(t, [&](int r) {
      for (int e = h.inoff[r]; e < h.inoff[r + 1]; ++e) {
        const T* src = halo + (size_t)h.inrow[e] * WF;
        T *x = mx + (size_t)h.inatom[e] * F, *ev = mev + (size_t)h.inatom[e] * M;
        for (int f = 0; f < F; ++f) x[f] += src[f];
        for (int m = 0; m < M; ++m) ev[m] += src[F + m];
      }
    });
  }
  return true;
}

template <typename T>
static bool backward_halo(const Params<T>& p, const HSched& h, const T* gmx, const T* gmev, T* gce, T* grt, T* gu,
                          T* gq1, T* gk1, T* gv1, T* gq2, T* gk2, T* gev) {
  const YC<T> yk;
  HaloBuf<T> hb((size_t)h.H * WB);
  if (!hb.ok((size_t)h.H * WB)) return false;
  T* halo = hb.p;
  const int nthr = std::max(1, std::min(p.threads, h.T / h.R));
  const PinPlan pins = pin_plan(nthr);
  Runs rr(Runs::Units(), h.T, h.T / h.R), rs(Runs::Units(), h.T, h.T / h.R);
#pragma omp parallel num_threads(nthr)
  {
    const int t = omp_get_thread_num();
    pin_self(pins, t);
    Batch<T, true, true> b;
    alignas(64) T gt1[P][F], gt2[P][F], gh1[P][SH], gh2[P][SH];
    BwdOut<T> out{gq1, gk1, gq2, gk2, gv1, gev, gce, grt, gu, halo};
    auto zero = [&](size_t a, int r) {        // a padding slot (r < 0), or both slots of a pair past the cutoff
      gce[a] = 0; grt[a] = 0; gu[3 * a] = gu[3 * a + 1] = gu[3 * a + 2] = 0;
      if (r >= 0) { gce[r] = 0; grt[r] = 0; gu[3 * (size_t)r] = gu[3 * (size_t)r + 1] = gu[3 * (size_t)r + 2] = 0; }
    };
    auto body = [&](Batch<T, true, true>& bb) { pair_bwd(p, yk, bb, gmx, gmev, out, gt1, gt2, gh1, gh2); };
    rr.claim(t, [&](int r) {
      const int i0 = h.lo(p.n, r), i1 = h.lo(p.n, r + 1);
      for (T* o : {gq1, gk1, gv1, gq2, gk2}) std::memset(o + (size_t)i0 * F, 0, sizeof(T) * F * (i1 - i0));
      std::memset(gev + (size_t)i0 * M, 0, sizeof(T) * M * (i1 - i0));
      out.halo = halo + (size_t)h.hoff[r] * WB;    // the schedule's halo rows are the range's own
      std::memset(out.halo, 0, sizeof(T) * WB * (h.hoff[r + 1] - h.hoff[r]));
      halo_pairs(p, h, i0, i1, b, zero, body);
    });
#pragma omp barrier
    T* const dst[5] = {gq1, gk1, gq2, gk2, gv1};
    rs.claim(t, [&](int r) {
      for (int e = h.inoff[r]; e < h.inoff[r + 1]; ++e) {
        const T* src = halo + (size_t)h.inrow[e] * WB;
        const size_t fj = (size_t)h.inatom[e] * F;
        for (int k = 0; k < 5; ++k) {
          T* d = dst[k] + fj;
          const T* s = src + (size_t)k * F;
          for (int f = 0; f < F; ++f) d[f] += s[f];
        }
        T* ev = gev + (size_t)h.inatom[e] * M;
        for (int m = 0; m < M; ++m) ev[m] += src[5 * F + m];
      }
    });
  }
  return true;
}

#if defined(ATTN_KEEP_NONE_TU)
// (attn_none.cc) The gather path's kernels that keep no filters, in a translation unit of their own:
// compiled into this one, they changed GCC's inlining in the others (the filters-kept backward at
// 1.5k atoms on 8 cores 6.83-6.95 ms a step without them, 7.16-7.28 with; B1's flush inlined
// then, but forcing it out did not help).
template <typename T>
void attn_forward_none(const Params<T>& p, T* mx, T* mev, T* S) { forward<T, KEEP_NONE>(p, mx, mev, nullptr, S); }
template <typename T>
void attn_backward_none(const Params<T>& p, const T* S, const T* gmx, const T* gmev, T* gce, T* grt, T* gu, T* gq1,
                        T* gk1, T* gv1, T* gq2, T* gk2, T* gev, T* GA, T* Gp) {
  backward<T, KEEP_NONE>(p, nullptr, S, gmx, gmev, gce, grt, gu, gq1, gk1, gv1, gq2, gk2, gev, GA, Gp);
}
template void attn_forward_none<float>(const Params<float>&, float*, float*, float*);
template void attn_forward_none<double>(const Params<double>&, double*, double*, double*);
template void attn_backward_none<float>(const Params<float>&, const float*, const float*, const float*, float*, float*,
                                        float*, float*, float*, float*, float*, float*, float*, float*, float*);
template void attn_backward_none<double>(const Params<double>&, const double*, const double*, const double*, double*,
                                         double*, double*, double*, double*, double*, double*, double*, double*,
                                         double*, double*);
#else
template <typename T>
void attn_forward_none(const Params<T>& p, T* mx, T* mev, T* S);          // attn_none.cc
template <typename T>
void attn_backward_none(const Params<T>& p, const T* S, const T* gmx, const T* gmev, T* gce, T* grt, T* gu, T* gq1,
                        T* gk1, T* gv1, T* gq2, T* gk2, T* gev, T* GA, T* Gp);

// Auto's choice: 2 (the gather path) or 1 (the halo path); the colour path on request (cpu.py's
// SO3LR_CPU_ATTN). Each call takes the path its third array is for. Auto takes the halo path from
// HALO_ATOMS atoms (SO3LR_ATTN_HALO_ATOMS) when the team spans two sockets or more (team_packages),
// else the gather path. Per pair the gather path's arithmetic is the cheaper (the halo path's
// second filter product per pair costs more than the gather path's ~3.5 KB a pair of buffers): on
// one socket the halo path is the slower at every size (full calls, T-M float32, PME, Morton order;
// a process's fastest of 8-12 calls, averaged over 2-4 processes, halo vs gather: 37-42 cores 98k
// atoms +2%, 27k +3%, 12k +8%; 8 cores 12k +12%). With the per-atom kernels' stealing and the
// socket-first steal order (pin.h) the gather path scales across the sockets too: MD steps on two
// sockets, gather and halo, are level within a few per cent at 41k and 98k atoms. The halo path
// loses its cheaper pairs (no Wst) to imbalance: a pair is its lower atom's (owned pairs per thread
// max/mean 1.35 at 12k on 74 threads) and its ranges are stolen whole, the gather path's in 8-atom
// chunks; finer ranges balance it but double the halo rows. Full calls on 72 cores: 27k atoms
// gather ~6% faster, 41k halo ~2% faster, so the crossover is ~32-40k atoms; above it the two are
// level within noise and the halo path's peak RSS is the smaller (27k 1.7 GiB against 3.1; 98k
// 3.0-3.3 against 8.1-8.4, Wst alone 1.9 GB a layer). Where the gather path keeps no filters for
// every team an engine may run on (two sockets: the [1] keep buffer, so3lr_attn_keep), its RSS is
// the halo path's (27k 1.67 against 1.66 GiB, 41k 1.94 against 1.93; not with the run-time keep
// buffer, which is full size) and the two still tie at 41k: the threshold stays.
// Small systems take the gather path (42 atoms on 3 cores, 192 on 12, 1.5k on 1, 32 and 74
// cores). The colour path (the halo path's bodies) is slower than both everywhere measured (full
// call: ~1.3x the gather path's time at 12k atoms on 8 cores, one socket and two; 98k ~1.3-1.4x):
// its 27 colours each sweep nearly all of a thread's region. The forward keeping no filters and B2
// keeping the ones it builds for B3 is no faster either: level on two sockets, slower on one
// socket and at 27k atoms.
constexpr int HALO_ATOMS = 32768;          // auto: the halo path from this many atoms on two sockets or more
extern "C" int so3lr_attn_colour(int threads, int n) {
  const char* v = std::getenv("SO3LR_ATTN_HALO_ATOMS");
  const long atoms = v && *v ? std::atol(v) : HALO_ATOMS;
  return n >= atoms && team_packages(threads) >= 2 ? 1 : 2;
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
  p.tab = shro::share(tab.typed_data(), (size_t)tab.element_count());   // one copy a node under so3lr many (shro.h)
  p.cdeg = cdeg.typed_data(); p.md = md.typed_data(); p.yc = yc.typed_data();
  p.spacing = scal.typed_data()[0];
  p.wbt1 = wbt1.typed_data(); p.wbt2 = wbt2.typed_data();
  p.n = (int)nbr.dimensions()[0]; p.K = (int)nbr.dimensions()[1];
  p.nodes = (int)tab.dimensions()[0];
  p.threads = threads > 0 ? (int)threads : omp_get_max_threads();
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

// pidx: the rows' pair schedule (sched.h: the colour and halo paths; Wst S GA Gp not used, any
// shape) or the pair indices [n, K] (the gather path; Wst the keep buffer, [n K / 2 + 1, 2F], [1] or
// [(n K / 2 + 1) 2F + KEEP_SPARE] (keep_mode), S and GA [n, K, 2 NH], Gp [n K / 2 + 1, NH]). The gather
// path's keep mode, -1 where the buffers do not fit it.
template <typename T>
static int gather_keep(const Params<T>& p, size_t npidx, size_t nwst, size_t ns) {
  const size_t slots = (size_t)p.n * p.K;
  return npidx == slots && ns >= slots * 2 * NH ? keep_mode(nwst, slots / 2 + 1) : -1;
}

// What the gather path keeps per pair for B3 with a team of `threads` (cpu.py's _keep_plan asks for
// each team an engine's calls may run on: the keep buffer's width a pair, 0: none): nothing when the
// team spans two sockets or more (team_packages) or has KEEP_NONE_THREADS threads or more (below, F = 128),
// else the filters. (The figures up to the next rule are from before b3_qk_chunk.) Not
// kept, the forward streams no Wst (1 KB a pair, ~350 MB a layer at 12k atoms) and B3 builds each
// slot's filters again (the forward's Batch::run on the pair's canonical slot: float32 energies
// and forces the same bits as with the kept filters), twice a pair, ~1.2k cycles a slot (1.5k
// atoms on 8 cores: B3 1.38 -> 3.37 ms a layer). MD steps (T-M float32, PME, Morton order;
// alternating fresh processes, medians of 3), filters kept -> none:
//   two sockets: 1.5k atoms -13%, 3k -18%, 6k -15% (28 + 28 cores); 12k -7%, 27k -3%, 41k (gather
//     forced) +1%, within the noise (36 + 36 cores);
//   one socket: 12k +2% on 38 cores, +3% on 32, +7% on 16; 1.5k on 8 cores +17%.
// With this rule (none on two sockets, the filters on one), against keeping them everywhere: 12k on
// two sockets -8% (38 + 36 cores), -11% (30 + 30), a tie on 16 + 16; 6k -12%, 27k -4%; one socket
// unchanged. With the run-time teams (48 + 15 cores, all / one socket): 12k -4% / -1%, 6k -11% /
// -1%, 1.5k -7% / -1%, 1.5k on 8 cores level. Peak RSS falls where every team keeps nothing (12k
// 1.79 -> 1.42 GiB, 6k 2.11 -> 1.21), not with the run-time buffer (full size).
// The gain is the forward's (no Wst stores), the backward pays for the second filter products: in
// MD (per-kernel times, both layers) at 12k on two sockets the forward 7.7-8.2 -> 5.7-6.4 ms, the
// backward 14.4-14.7 -> 15.2-16.2; 27k 16.1-17.2 -> 12.3-12.4 and 29.0-30.1 -> 32.6; on one
// socket (38 cores) 10.8-10.9 -> 8.9-9.1 and 20.7-20.8 -> 24.0-24.3. Peak RSS of the MD runs:
// 12k 1.8-2.5 -> 1.3-1.6 GiB, 41k 5.7 -> 1.9 (the halo path's).
// Keeping the filters' hidden units instead (2 SH a pair, 256 B) for B3 to build the filters from
// is slower than keeping nothing wherever either pays: their streamed stores cost the forward
// ~0.85 ms a layer at 12k.
// Since B2 builds the filters for B3's q and k sums in its own chunks (b3_qk_chunk), keeping none
// also wins on one socket from 16 threads (MD steps, T-M float32, PME; filters -> none, 48 cores of
// one socket: 12k atoms 42.4-42.8 -> 41.4-41.8 ms on 48 cores, 53.6-53.9 -> 51.3-51.8 on 32, 84.8-85.1
// -> 83.9-84.7 on 16; 6k on 24 34.0 -> 31.7; 1.5k on 32 9.2-9.3 -> 8.9, on 16 12.0-12.2 -> 12.0-12.2,
// on 8 18.5 -> 20.2): none from KEEP_NONE_THREADS threads, where cpu.py's tuner (_keep_plan) times
// the filters against it too. Only at T-M's and T-S's width (F = 128): with T-L's (F = 256, 12k on 40
// cores of one socket) the tuner took the filters, none at least its margin slower; T-S 12k on 40:
// none 30.4-31.0 ms against the filters' 30.0-30.7 (within the margin, the tuner keeps none).
// SO3LR_ATTN_KEEP=filters|none: forced.
constexpr int KEEP_NONE_THREADS = F <= 128 ? 16 : 1 << 30;
extern "C" int so3lr_attn_keep(int threads, int n) {
  (void)n;
  const char* v = std::getenv("SO3LR_ATTN_KEEP");
  if (v && !std::strcmp(v, "filters")) return 2 * F;
  if (v && !std::strcmp(v, "none")) return 0;
  return threads >= KEEP_NONE_THREADS || team_packages(threads) >= 2 ? 0 : 2 * F;
}

// The keep choice at run time (KEEP_RUN buffers: an engine whose teams, serial.cc's run-time one and
// the one cpu.py's _tune times against it, differ in so3lr_attn_keep): by the call's team
// (p.threads) from a table cpu.py fills for those teams (so3lr_attn_keep_team; a team not in it
// keeps the filters). The forward writes its choice after the rows, the backward reads it there
// (never derives it again). Forward calls per keep mode: so3lr_attn_keep_calls.
constexpr int NKEEPT = 4096;
static std::atomic<int> g_keep_none[NKEEPT];
static std::atomic<long long> g_keep_calls[2];
extern "C" void so3lr_attn_keep_team(int threads, int none) {
  if (threads > 0 && threads < NKEEPT) g_keep_none[threads].store(none ? 1 : 0, std::memory_order_relaxed);
}
extern "C" long long so3lr_attn_keep_calls(int mode) {
  return mode == KEEP_W || mode == KEEP_NONE ? g_keep_calls[mode].load(std::memory_order_relaxed) : -1;
}
template <typename T>
static int keep_at_run_time(const Params<T>& p, T* keep) {      // the forward's, recorded
  const int t = p.threads, k = t > 0 && t < NKEEPT && g_keep_none[t].load(std::memory_order_relaxed) ? KEEP_NONE : KEEP_W;
  keep[((size_t)p.n * p.K / 2 + 1) * 2 * F] = T(k);
  return k;
}
template <typename T>
static int keep_recorded(const Params<T>& p, const T* keep) {   // the backward's: the forward's choice
  const T k = keep[((size_t)p.n * p.K / 2 + 1) * 2 * F];
  return k == T(KEEP_W) ? KEEP_W : (k == T(KEEP_NONE) ? KEEP_NONE : -1);
}

template <ffi::DataType DT>
static ffi::Error FwdImpl(ATT_ARGS(DT), RB<DT> mx, RB<DT> mev, RB<DT> Wst, RB<DT> S, int64_t threads) {
  auto p = params<DT>(ATT_PASS, threads);
  Sched s;
  HSched h;
  if (read_sched(pidx.typed_data(), (int64_t)pidx.element_count(), p.n, p.K, s)) {
    forward_colour(p, s, mx->typed_data(), mev->typed_data());
  } else if (read_hsched(pidx.typed_data(), (int64_t)pidx.element_count(), p.n, p.K, h)) {
    if (!forward_halo(p, h, mx->typed_data(), mev->typed_data()))
      return ffi::Error(ffi::ErrorCode::kResourceExhausted, "attention: no memory for the halo rows");
  } else if (const int k0 = gather_keep(p, pidx.element_count(), Wst->element_count(), S->element_count());
             k0 >= 0) {
    const int keep = k0 == KEEP_RUN ? keep_at_run_time(p, Wst->typed_data()) : k0;
    g_keep_calls[keep].fetch_add(1, std::memory_order_relaxed);
    if (keep == KEEP_NONE)
      attn_forward_none<ffi::NativeType<DT>>(p, mx->typed_data(), mev->typed_data(), S->typed_data());
    else
      forward<ffi::NativeType<DT>, KEEP_W>(p, mx->typed_data(), mev->typed_data(), Wst->typed_data(), S->typed_data());
  } else {
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "attention: neither a pair schedule nor pair indices with room for the filters");
  }
  return ffi::Error::Success();
}

template <ffi::DataType DT>
static ffi::Error BwdImpl(ATT_ARGS(DT), B<DT> Wst, B<DT> S, B<DT> gmx, B<DT> gmev, RB<DT> gce, RB<DT> grt, RB<DT> gu, RB<DT> gq1,
                          RB<DT> gk1, RB<DT> gv1, RB<DT> gq2, RB<DT> gk2, RB<DT> gev, RB<DT> GA, RB<DT> Gp, int64_t threads) {
  auto p = params<DT>(ATT_PASS, threads);
  Sched s;
  HSched h;
  if (read_sched(pidx.typed_data(), (int64_t)pidx.element_count(), p.n, p.K, s)) {
    backward_colour(p, s, gmx.typed_data(), gmev.typed_data(), gce->typed_data(), grt->typed_data(), gu->typed_data(),
                    gq1->typed_data(), gk1->typed_data(), gv1->typed_data(), gq2->typed_data(), gk2->typed_data(),
                    gev->typed_data());
  } else if (read_hsched(pidx.typed_data(), (int64_t)pidx.element_count(), p.n, p.K, h)) {
    if (!backward_halo(p, h, gmx.typed_data(), gmev.typed_data(), gce->typed_data(), grt->typed_data(), gu->typed_data(),
                       gq1->typed_data(), gk1->typed_data(), gv1->typed_data(), gq2->typed_data(), gk2->typed_data(),
                       gev->typed_data()))
      return ffi::Error(ffi::ErrorCode::kResourceExhausted, "attention: no memory for the halo rows");
  } else if (const int k0 = gather_keep(p, pidx.element_count(), Wst.element_count(), S.element_count());
             k0 >= 0 && GA->element_count() >= (size_t)p.n * p.K * 2 * NH &&
             Gp->element_count() >= ((size_t)p.n * p.K / 2 + 1) * NH) {
    const int keep = k0 == KEEP_RUN ? keep_recorded(p, Wst.typed_data()) : k0;
    if (keep < 0) return ffi::Error(ffi::ErrorCode::kInvalidArgument, "attention: no keep choice recorded by the forward");
    if (keep == KEEP_NONE)
      attn_backward_none<ffi::NativeType<DT>>(p, S.typed_data(), gmx.typed_data(), gmev.typed_data(), gce->typed_data(),
          grt->typed_data(), gu->typed_data(), gq1->typed_data(), gk1->typed_data(), gv1->typed_data(), gq2->typed_data(),
          gk2->typed_data(), gev->typed_data(), GA->typed_data(), Gp->typed_data());
    else
      backward<ffi::NativeType<DT>, KEEP_W>(p, Wst.typed_data(), S.typed_data(), gmx.typed_data(), gmev.typed_data(),
          gce->typed_data(), grt->typed_data(), gu->typed_data(), gq1->typed_data(), gk1->typed_data(), gv1->typed_data(),
          gq2->typed_data(), gk2->typed_data(), gev->typed_data(), GA->typed_data(), Gp->typed_data());
  } else {
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "attention: neither a pair schedule nor pair indices with room for the scratch");
  }
  return ffi::Error::Success();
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
#endif  // ATTN_KEEP_NONE_TU
