// Neighbour rows for the CPU engine (FFI and ctypes): each atom's partners within a cutoff via a
// threaded cell list, sorted ascending with counts, optional reverse slots / pair indices, and
// optional SCH2 halo schedule (sched.h). Periodic: a box (cells.h: three sides, or a tilted cell's
// six numbers) at least 2*cut wide; free space: box null.
#include "omp_shim.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "cells.h"
#include "pin.h"
#include "sched.h"

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define ROWS_AVX2 1
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace rowsk {
struct CellOfTag; struct SoaTag; struct JsTag; struct LbTag; struct OffTag; struct BsumTag; struct StartTag;
struct HistTag; struct TotTag; struct CandTag;

#ifdef ROWS_AVX2
// pshufb masks that pack the int32 lanes of a 4-bit mask to the front
struct PackLut {
  alignas(16) uint8_t m[16][16];
  PackLut() {
    for (int b = 0; b < 16; ++b) {
      int o = 0;
      for (int l = 0; l < 4; ++l)
        if (b >> l & 1) {
          for (int q = 0; q < 4; ++q) m[b][4 * o + q] = (uint8_t)(4 * l + q);
          ++o;
        }
      for (; o < 4; ++o)
        for (int q = 0; q < 4; ++q) m[b][4 * o + q] = 0x80;
    }
  }
};
static const PackLut pack_lut;
#endif

// Partners j of atom i among the cell-ordered atoms [a, b) (positions xs, ys, zs; indices js):
// r^2 < cut2, r^2 > 0 (j = i has r^2 = 0), appended to cand at min(m, cap) (cand holds cap + 4),
// their count m. The arithmetic is the old per-pair loop's as GCC compiled it (-march=native:
// dx - box floor(dx / box + 0.5) one fused multiply-add, r^2 = fma(dz, dz, fma(dx, dx, dy dy))),
// so the rows are the same. AVX2: four candidates a step, floor(dx / box + 0.5) as floor(dx (1 /
// box) + 0.5), the same integer unless dx / box is within rounding of a half-integer: never for a
// partner in a cell next to i's along an axis of 5 cells or more (|dx| < 2 / 5 of the box, the
// minimum image, so dx / box + 0.5 is 0.1 or more from an integer). GUARD (an axis of fewer
// cells): steps with a lane within 1e-7 of an integer divide instead. The lanes found are packed
// to the front (pshufb) and stored four at a time, no branch per partner.
// TILT: a tilted cell's minimum image (cells.h; bx, ib: the sides, then bx[3..5] the tilts).
template <bool PBC, bool GUARD, bool TILT = false>
static inline int scan(const double* xs, const double* ys, const double* zs, const int* js, int a, int b, double xi,
                       double yi, double zi, const double* bx, const double* ib, double cut2, int i, int32_t* cand,
                       int m, int cap) {
#ifdef ROWS_AVX2
  (void)i;
  const __m256d vxi = _mm256_set1_pd(xi), vyi = _mm256_set1_pd(yi), vzi = _mm256_set1_pd(zi);
  const __m256d vc2 = _mm256_set1_pd(cut2), zero = _mm256_setzero_pd(), half = _mm256_set1_pd(0.5);
  const __m256d iota = _mm256_setr_pd(0.0, 1.0, 2.0, 3.0);
  __m256d vb[3], vib[3], vt[3];
  if (PBC)
    for (int q = 0; q < 3; ++q) { vb[q] = _mm256_set1_pd(bx[q]); vib[q] = _mm256_set1_pd(ib[q]); }
  if (TILT)
    for (int q = 0; q < 3; ++q) vt[q] = _mm256_set1_pd(bx[3 + q]);
  for (int s = a; s < b; s += 4) {
    const __m256d valid = _mm256_cmp_pd(iota, _mm256_set1_pd((double)(b - s)), _CMP_LT_OQ);
    __m256d d[3] = {_mm256_sub_pd(_mm256_loadu_pd(xs + s), vxi), _mm256_sub_pd(_mm256_loadu_pd(ys + s), vyi),
                    _mm256_sub_pd(_mm256_loadu_pd(zs + s), vzi)};
    if (TILT) {
      __m256d k = _mm256_floor_pd(_mm256_fmadd_pd(d[2], vib[2], half));
      d[0] = _mm256_fnmadd_pd(vt[1], k, d[0]);
      d[1] = _mm256_fnmadd_pd(vt[2], k, d[1]);
      d[2] = _mm256_fnmadd_pd(vb[2], k, d[2]);
      k = _mm256_floor_pd(_mm256_fmadd_pd(d[1], vib[1], half));
      d[0] = _mm256_fnmadd_pd(vt[0], k, d[0]);
      d[1] = _mm256_fnmadd_pd(vb[1], k, d[1]);
      k = _mm256_floor_pd(_mm256_fmadd_pd(d[0], vib[0], half));
      d[0] = _mm256_fnmadd_pd(vb[0], k, d[0]);
    } else if (PBC)
      for (int q = 0; q < 3; ++q) {
        const __m256d v = _mm256_add_pd(_mm256_mul_pd(d[q], vib[q]), half);
        __m256d f = _mm256_floor_pd(v);
        if (GUARD) {
          const __m256d fr = _mm256_sub_pd(v, f);
          const __m256d near = _mm256_and_pd(_mm256_or_pd(_mm256_cmp_pd(fr, _mm256_set1_pd(1e-7), _CMP_LT_OQ),
                                                          _mm256_cmp_pd(fr, _mm256_set1_pd(1.0 - 1e-7), _CMP_GT_OQ)),
                                             valid);
          if (_mm256_movemask_pd(near)) f = _mm256_floor_pd(_mm256_add_pd(_mm256_div_pd(d[q], vb[q]), half));
        }
        d[q] = _mm256_fnmadd_pd(vb[q], f, d[q]);
      }
    const __m256d r2 = _mm256_fmadd_pd(d[2], d[2], _mm256_fmadd_pd(d[0], d[0], _mm256_mul_pd(d[1], d[1])));
    const __m256d ok = _mm256_and_pd(_mm256_and_pd(_mm256_cmp_pd(r2, vc2, _CMP_LT_OQ), _mm256_cmp_pd(r2, zero, _CMP_GT_OQ)),
                                     valid);
    const int bits = _mm256_movemask_pd(ok);
    const __m128i jv = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(js + s)),
                                        _mm_load_si128((const __m128i*)pack_lut.m[bits]));
    _mm_storeu_si128((__m128i*)(cand + std::min(m, cap)), jv);
    m += __builtin_popcount((unsigned)bits);
  }
  return m;
#else
  int s = a;
#if defined(__ARM_NEON)
  const float64x2_t vxi = vdupq_n_f64(xi), vyi = vdupq_n_f64(yi), vzi = vdupq_n_f64(zi);
  const float64x2_t vc2 = vdupq_n_f64(cut2), zero = vdupq_n_f64(0.0), half = vdupq_n_f64(0.5);
  float64x2_t vb[3], vib[3], vt[3];
  if (PBC)
    for (int q = 0; q < 3; ++q) { vb[q] = vdupq_n_f64(bx[q]); vib[q] = vdupq_n_f64(ib[q]); }
  if (TILT)
    for (int q = 0; q < 3; ++q) vt[q] = vdupq_n_f64(bx[3 + q]);
  for (; s + 2 <= b; s += 2) {
    float64x2_t d[3] = {vsubq_f64(vld1q_f64(xs + s), vxi), vsubq_f64(vld1q_f64(ys + s), vyi),
                        vsubq_f64(vld1q_f64(zs + s), vzi)};
    if (TILT) {
      float64x2_t k = vrndmq_f64(vfmaq_f64(half, d[2], vib[2]));
      d[0] = vfmsq_f64(d[0], vt[1], k);
      d[1] = vfmsq_f64(d[1], vt[2], k);
      d[2] = vfmsq_f64(d[2], vb[2], k);
      k = vrndmq_f64(vfmaq_f64(half, d[1], vib[1]));
      d[0] = vfmsq_f64(d[0], vt[0], k);
      d[1] = vfmsq_f64(d[1], vb[1], k);
      k = vrndmq_f64(vfmaq_f64(half, d[0], vib[0]));
      d[0] = vfmsq_f64(d[0], vb[0], k);
    } else if (PBC)
      for (int q = 0; q < 3; ++q) {
        const float64x2_t v = vfmaq_f64(half, d[q], vib[q]);
        float64x2_t f = vrndmq_f64(v);
        if (GUARD) {
          const float64x2_t fr = vsubq_f64(v, f);
          const uint64x2_t near = vorrq_u64(vcltq_f64(fr, vdupq_n_f64(1e-7)), vcgtq_f64(fr, vdupq_n_f64(1.0 - 1e-7)));
          if (vgetq_lane_u64(near, 0) | vgetq_lane_u64(near, 1))
            f = vrndmq_f64(vaddq_f64(vdivq_f64(d[q], vb[q]), half));
        }
        d[q] = vfmsq_f64(d[q], vb[q], f);
      }
    const float64x2_t r2 = vfmaq_f64(vfmaq_f64(vmulq_f64(d[1], d[1]), d[0], d[0]), d[2], d[2]);
    const uint64x2_t ok = vandq_u64(vcltq_f64(r2, vc2), vcgtq_f64(r2, zero));
    // Branchless pack (cand has cap + 4 slots): eliminates mispredicted branches on ~15% hit rate.
    const int ok0 = (int)(vgetq_lane_u64(ok, 0) & 1u);
    const int ok1 = (int)(vgetq_lane_u64(ok, 1) & 1u);
    cand[std::min(m, cap)] = js[s];
    m += ok0;
    cand[std::min(m, cap)] = js[s + 1];
    m += ok1;
  }
#else
  (void)ib;
#endif
  for (; s < b; ++s) {
    const int j = js[s];
    double dx = xs[s] - xi, dy = ys[s] - yi, dz = zs[s] - zi;
    if (TILT) {
      double k = std::floor(dz * ib[2] + 0.5);
      dx -= k * bx[4]; dy -= k * bx[5]; dz -= k * bx[2];
      k = std::floor(dy * ib[1] + 0.5);
      dx -= k * bx[3]; dy -= k * bx[1];
      dx -= bx[0] * std::floor(dx * ib[0] + 0.5);
    } else if (PBC) {
      dx -= bx[0] * std::floor(dx / bx[0] + 0.5);
      dy -= bx[1] * std::floor(dy / bx[1] + 0.5);
      dz -= bx[2] * std::floor(dz / bx[2] + 0.5);
    }
    const double r2 = dx * dx + dy * dy + dz * dz;
    if (r2 < cut2 && r2 > 0.0 && j != i) {
      if (m < cap) cand[m] = j;
      ++m;
    }
  }
  return m;
#endif
}

// row[0, c) = cand[0, c) sorted (distinct values), and the number of them below v. AVX2, c <= 64:
// each one's rank (how many are below it) counted by compares against all of them at once, no
// branch (std::sort of ~40 indices costs ~2000 cycles, mostly mispredicted branches).
static inline int sort_into(int32_t* cand, int c, int32_t* row, int32_t v) {
#ifdef ROWS_AVX2
  if (c <= 64) {
    const int nv = (c + 7) / 8;
    for (int k = c; k < 8 * nv; ++k) cand[k] = INT32_MAX;
    __m256i x[8];
    for (int q = 0; q < nv; ++q) x[q] = _mm256_loadu_si256((const __m256i*)(cand + 8 * q));
    auto rank = [&](int32_t e) {
      const __m256i ve = _mm256_set1_epi32(e);
      int r = 0;
      for (int q = 0; q < nv; ++q)
        r += __builtin_popcount((unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(ve, x[q]))));
      return r;
    };
    for (int k = 0; k < c; ++k) row[rank(cand[k])] = cand[k];
    return rank(v);
  }
#elif defined(__ARM_NEON)
  if (c <= 64) {
    const int nv = (c + 3) / 4;
    for (int k = c; k < 4 * nv; ++k) cand[k] = INT32_MAX;
    int32x4_t x[16];
    for (int q = 0; q < nv; ++q) x[q] = vld1q_s32(cand + 4 * q);
    auto rank = [&](int32_t e) {
      const int32x4_t ve = vdupq_n_s32(e);
      int32x4_t acc = vdupq_n_s32(0);
      for (int q = 0; q < nv; ++q) acc = vsubq_s32(acc, vreinterpretq_s32_u32(vcgtq_s32(ve, x[q])));
      return vaddvq_s32(acc);
    };
    for (int k = 0; k < c; ++k) row[rank(cand[k])] = cand[k];
    return rank(v);
  }
#endif
  std::copy(cand, cand + c, row);
  std::sort(row, row + c);
  return (int)(std::lower_bound(row, row + c, v) - row);
}

// how many of row[0, K) are below v, where row[0, c) is sorted and row[c, K) zeros (the rows'
// padding): lower_bound's position in row[0, c). AVX2: the whole row compared at once, no branch.
static inline int count_below(const int32_t* row, int c, int K, int32_t v) {
#ifdef ROWS_AVX2
  if (v <= 0) return 0;
  const __m256i vv = _mm256_set1_epi32(v);
  int k = 0, p = 0;
  for (; k + 8 <= K; k += 8)
    p += __builtin_popcount(
        (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(vv, _mm256_loadu_si256((const __m256i*)(row + k))))));
  for (; k < K; ++k) p += row[k] < v;
  return p - (K - c);
#elif defined(__ARM_NEON)
  if (v <= 0) return 0;
  const int32x4_t vv = vdupq_n_s32(v);
  int32x4_t acc = vdupq_n_s32(0);
  int k = 0;
  for (; k + 4 <= K; k += 4) acc = vsubq_s32(acc, vreinterpretq_s32_u32(vcgtq_s32(vv, vld1q_s32(row + k))));
  int p = vaddvq_s32(acc);
  for (; k < K; ++k) p += row[k] < v;
  return p - (K - c);
#else
  (void)K;
  return (int)(std::lower_bound(row, row + c, v) - row);
#endif
}
}  // namespace rowsk

// Fused cell-list neighbour rows, reverse slots, and pair indices in a single OpenMP parallel
// region (deterministic across thread counts; returns max neighbour count so caller can widen K).
template <typename PT>
static int rows_fused(const PT* R, int n, const PT* box, bool tilted, double cut, int K, int threads, int32_t* nbr,
                      int32_t* cnt, int32_t* rev, int32_t* pidx) {
  using namespace rowsk;
  if (n <= 0) return 0;
  CellList cl;
  cl.shape(R, n, box, tilted, cut);
  const bool pbc = cl.pbc;
  const bool guard = pbc && std::min({cl.nc[0], cl.nc[1], cl.nc[2]}) < 5;
  const int ncell = cl.cells();
  const int nt = std::max(1, threads);
  constexpr int B = sched::RUN_CHUNK;          // the rows' blocks: the team's split is whole blocks
  const int nblk = (n + B - 1) / B;
  // the counts per thread and cell, or (more of them than 32 n) thread 0 alone counts (12k water
  // on 64 threads: 85k counts, 7 per atom; thread 0 alone took 0.35 ms on two sockets)
  const bool tsort = (int64_t)nt * ncell <= 32 * (int64_t)n;
  int* cell_of = cpupin::scratch<int, CellOfTag>(n);
  int* start = cpupin::scratch<int, StartTag>((size_t)ncell + 1);
  int* hist = cpupin::scratch<int, HistTag>(tsort ? (size_t)nt * ncell : 1);
  int* tot = cpupin::scratch<int, TotTag>((size_t)ncell);
  double* xs = cpupin::scratch<double, SoaTag>((size_t)3 * (n + 4));
  double *ys = xs + (n + 4), *zs = ys + (n + 4);
  int* js = cpupin::scratch<int, JsTag>((size_t)n + 4);
  int* lb = cpupin::scratch<int, LbTag>(n);
  int* offa = cpupin::scratch<int, OffTag>(n);
  int* bsum = cpupin::scratch<int, BsumTag>(nblk);
  for (int q = n; q < n + 4; ++q) { xs[q] = ys[q] = zs[q] = 0.0; js[q] = -1; }
  const double cut2 = cut * cut;
  double bx[6] = {1, 1, 1, 0, 0, 0}, ib[3] = {1, 1, 1};
  if (pbc)
    for (int a = 0; a < 3; ++a) { bx[a] = (double)box[a]; ib[a] = 1.0 / bx[a]; }
  if (cl.tilted)
    for (int a = 3; a < 6; ++a) bx[a] = (double)box[a];
  constexpr size_t MOST_STRIDE = cpupin::CACHE_LINE / sizeof(int);
  std::vector<int> most_t((size_t)nt * MOST_STRIDE, 0);
  cpupin::Barrier bar;
  cpupin::Steal st(n, B, nt);
  auto body = [&](int t, int nth) {
    int lo, hi;
    cpupin::run_atoms(n, t, nth, lo, hi);
    if (tsort) {
      int* h = hist + (size_t)t * ncell;
      std::fill(h, h + ncell, 0);
      for (int i = lo; i < hi; ++i) ++h[cell_of[i] = cl.cell(R, i)];
      bar.wait(nth);
      int c0, c1;
      cpupin::split(ncell, t, nth, c0, c1);
      for (int c = c0; c < c1; ++c) {
        int s = 0;
        for (int u = 0; u < nth; ++u) s += hist[(size_t)u * ncell + c];
        tot[c] = s;
      }
      bar.wait(nth);
      int base = 0;
      for (int c = 0; c < c0; ++c) base += tot[c];
      for (int c = c0; c < c1; ++c) {          // cell c's start; thread u's first place in it
        start[c] = base;
        for (int u = 0; u < nth; ++u) {
          int& hu = hist[(size_t)u * ncell + c];
          const int o = hu;
          hu = base;
          base += o;
        }
      }
      if (t == nth - 1) start[ncell] = n;
      bar.wait(nth);
      for (int i = lo; i < hi; ++i) {
        const int q = h[cell_of[i]]++;
        xs[q] = (double)R[3 * i]; ys[q] = (double)R[3 * i + 1]; zs[q] = (double)R[3 * i + 2];
        js[q] = i;
      }
    } else {
      for (int i = lo; i < hi; ++i) cell_of[i] = cl.cell(R, i);
      bar.wait(nth);
      if (t == 0) {
        std::fill(start, start + ncell + 1, 0);
        for (int i = 0; i < n; ++i) ++start[cell_of[i] + 1];
        for (int c = 0; c < ncell; ++c) start[c + 1] += start[c];
        std::copy(start, start + ncell, tot);
        for (int i = 0; i < n; ++i) {
          const int q = tot[cell_of[i]]++;
          xs[q] = (double)R[3 * i]; ys[q] = (double)R[3 * i + 1]; zs[q] = (double)R[3 * i + 2];
          js[q] = i;
        }
      }
    }
    bar.wait(nth);
    int most = 0;
    int32_t* cand = cpupin::scratch<int32_t, CandTag>((size_t)K + 72);
    st.claim(t, [&](int b) {
      int sum = 0;
      for (int i = b * B; i < std::min(n, (b + 1) * B); ++i) {
        const int c = cell_of[i];
        const int cc[3] = {c % cl.nc[0], (c / cl.nc[0]) % cl.nc[1], c / (cl.nc[0] * cl.nc[1])};
        int ax[3][3], na[3];
        for (int a = 0; a < 3; ++a) na[a] = cl.axis_around(a, cc[a], ax[a]);
        std::sort(ax[0], ax[0] + na[0]);       // x: runs of consecutive cells (contiguous atoms)
        int run0[3], run1[3], nr = 0;
        for (int q = 0; q < na[0]; ++q) {
          if (nr && ax[0][q] == run1[nr - 1] + 1) run1[nr - 1] = ax[0][q];
          else { run0[nr] = run1[nr] = ax[0][q]; ++nr; }
        }
        const double xi = (double)R[3 * i], yi = (double)R[3 * i + 1], zi = (double)R[3 * i + 2];
        int m = 0;
        for (int t2 = 0; t2 < na[2]; ++t2)
          for (int t1 = 0; t1 < na[1]; ++t1) {
            const int base = (ax[2][t2] * cl.nc[1] + ax[1][t1]) * cl.nc[0];
            for (int r = 0; r < nr; ++r) {
              const int a0 = start[base + run0[r]], a1 = start[base + run1[r] + 1];
              m = !pbc ? scan<false, false>(xs, ys, zs, js, a0, a1, xi, yi, zi, bx, ib, cut2, i, cand, m, K)
                  : cl.tilted ? scan<true, false, true>(xs, ys, zs, js, a0, a1, xi, yi, zi, bx, ib, cut2, i, cand, m, K)
                  : guard ? scan<true, true>(xs, ys, zs, js, a0, a1, xi, yi, zi, bx, ib, cut2, i, cand, m, K)
                          : scan<true, false>(xs, ys, zs, js, a0, a1, xi, yi, zi, bx, ib, cut2, i, cand, m, K);
            }
          }
        const int kept = std::min(m, K);
        int32_t* row = nbr + (size_t)i * K;
        lb[i] = sort_into(cand, kept, row, i);    // the first partner above i
        for (int k = kept; k < K; ++k) row[k] = 0;
        cnt[i] = kept;
        sum += kept - lb[i];
        most = std::max(most, m);
      }
      bsum[b] = sum;
    });
    most_t[(size_t)t * MOST_STRIDE] = most;
    if (!rev) { return; }
    bar.wait(nth);
    // the reverses; the upper slots' pair indices (pairs numbered by lower atom, then slot)
    int off = 0;
    for (int b = 0; b < lo / B; ++b) off += bsum[b];
    for (int i = lo; i < hi; ++i) {
      const int32_t* row = nbr + (size_t)i * K;
      int32_t* rv = rev + (size_t)i * K;
      const int c = cnt[i];
      for (int k = 0; k < c; ++k) {
        const int j = row[k];
        const int32_t* rj = nbr + (size_t)j * K;
        const int p = count_below(rj, cnt[j], K, i);
        rv[k] = p < cnt[j] && rj[p] == i ? (int32_t)((size_t)j * K + p) : -1;
      }
      for (int k = c; k < K; ++k) rv[k] = -1;
      if (pidx) {
        int32_t* pr = pidx + (size_t)i * K;
        for (int k = lb[i]; k < c; ++k) pr[k] = off + (k - lb[i]);
        for (int k = c; k < K; ++k) pr[k] = -1;
        offa[i] = off;
        off += c - lb[i];
      }
    }
    if (!pidx) { return; }
    bar.wait(nth);
    for (int i = lo; i < hi; ++i) {              // the lower slots: their pair's, by its lower atom j
      const int32_t* row = nbr + (size_t)i * K;
      const int32_t* rv = rev + (size_t)i * K;
      int32_t* pr = pidx + (size_t)i * K;
      for (int k = 0; k < lb[i]; ++k) {
        const int j = row[k], r = rv[k];
        pr[k] = r >= 0 ? offa[j] + (r - (int)((size_t)j * K) - lb[j]) : -1;
      }
    }
  };
  if (nt == 1) {
    body(0, 1);
  } else {
    const cpupin::Plan& pins = cpupin::plan(nt);
    par::run(nt, [&](int t, int nth) {
      cpupin::pin(pins, t);
      body(t, nth);
    });
  }
  int most = 0;
  for (int t = 0; t < nt; ++t) most = std::max(most, most_t[(size_t)t * MOST_STRIDE]);
  return most;
}

// box: null, or six numbers (cells.h; an orthorhombic box's tilts zero)
extern "C" int so3lr_rows(const double* R, int n, const double* box, double cut, int K, int threads, int32_t* nbr,
                          int32_t* cnt, int32_t* rev, int32_t* pidx) {
  const bool tilted = box && (box[3] != 0.0 || box[4] != 0.0 || box[5] != 0.0);
  return rows_fused(R, n, box, tilted, cut, K, threads, nbr, cnt, rev, pidx);
}

// ---- the attention's pair schedule (sched.h) ------------------------------------------------
// The halo schedule (sched.h, SCH2) of the rows nbr/cnt/rev into out [len]: per thread a run of
// R ranges, together its run of the atoms (sched::run_lo), sized R, R - 1, .., 1 (the last, which other
// threads take first when done with their own runs, the smallest: a fine tail); R from
// SO3LR_ATTN_RPT, default one range per 64 atoms of the share, 1 to 8. Or SO3LR_ATTN_RANGES
// ranges, one a run (forced, e.g. many on one thread in a test). Each pair computed by its lower
// atom. Returns the number of pairs, -1 if out is too small. One pass over each range's slots (its computed slots' partners outside it, sorted
// and made unique: its halo rows, each slot's row by a binary search), then each halo row's
// destination range and the entries by destination (in source range, then partner order: the
// same order every time). One parallel region.
static int64_t hsched_impl(int n, const int32_t* nbr, const int32_t* cnt, const int32_t* rev, int K, int threads,
                           int32_t* out, int64_t len) {
  if (len < sched::size(n, K)) return -1;
  const int max_t = std::max(1, std::min(std::max(n, 1), sched::TMAX));
  threads = std::max(1, std::min({threads, (n + sched::RUN_CHUNK - 1) / sched::RUN_CHUNK, max_t}));
  int T = (int)cpupin::env_int("SO3LR_ATTN_RANGES", 0), rpt = 1;
  if (T < 1) {
    rpt = (int)cpupin::env_int("SO3LR_ATTN_RPT", 0);
    if (rpt < 1) rpt = std::max(1, std::min(8, n / (64 * threads)));
    rpt = std::max(1, std::min(rpt, max_t / threads));
    T = threads * rpt;
  } else {
    T = std::max(1, std::min({T, (n + sched::RUN_CHUNK - 1) / sched::RUN_CHUNK, max_t}));
  }
  int32_t *hoff = out + sched::hoff_at(), *inoff = out + sched::inoff_at(), *hdest = out + sched::hdest_at();
  int32_t *rlo = out + sched::rlo_at();
  int32_t *inrow = out + sched::inrow_at(n, K), *inatom = out + sched::inatom_at(n, K);
  {
    const int runs = T / rpt, wsum = rpt * (rpt + 1) / 2;
    for (int t = 0; t < runs; ++t) {
      const int64_t a0 = sched::run_lo(n, runs, t), a1 = sched::run_lo(n, runs, t + 1);
      int w = 0;
      for (int k = 0; k < rpt; ++k) {
        rlo[t * rpt + k] = (int32_t)(a0 + (a1 - a0) * w / wsum);
        w += rpt - k;
      }
    }
    rlo[T] = n;
  }
  // range r's partners outside it at part[rlo[r] K ..] (no more than its slots), its unique ones first
  struct HPartTag;
  int* const part_p = cpupin::scratch<int, HPartTag>((size_t)n * K + 1);
  static thread_local cpupin::tvector<int> dest_buf;
  auto& dest_vec = dest_buf;
  int* dest_p = nullptr;                         // each halo row's destination range
  std::vector<int> uniq(T, 0), cntu(T + 1, 0);
  std::atomic<int64_t> pairs_a{0};
  std::atomic<int> cur1{0}, cur2{0};
  cpupin::Barrier bar;
  int H = 0;
  const cpupin::Plan& pins = cpupin::plan(threads);
  par::run(threads, [&](int tid, int nth) {
    cpupin::pin(pins, tid);
    int64_t lp = 0;
    par::for_dynamic<1>(T, cur1, bar, nth, [&](int r) {
      const int i0 = rlo[r], i1 = rlo[r + 1];
      int* b = part_p + (size_t)i0 * K;
      int m = 0;
      for (int i = i0; i < i1; ++i)
        for (int k = 0; k < cnt[i]; ++k) {
          const size_t a = (size_t)i * K + k;
          const int j = nbr[a];
          if (rev[a] < 0) continue;
          lp += j > i;
          if (j > i && (j < i0 || j >= i1)) b[m++] = j;
        }
      std::sort(b, b + m);
      const int u = (int)(std::unique(b, b + m) - b);
      uniq[r] = u;
      for (int i = i0; i < i1; ++i)
        for (int k = 0; k < K; ++k) {
          const size_t a = (size_t)i * K + k;
          int d = -1;
          if (k < cnt[i] && rev[a] >= 0) {
            const int j = nbr[a];
            if (j > i && (j < i0 || j >= i1)) d = (int)(std::lower_bound(b, b + u, j) - b);
          }
          hdest[a] = d;                          // the range's own halo row (attn.cc adds hoff[r])
        }
    });
    pairs_a.fetch_add(lp, std::memory_order_relaxed);
    par::single(tid, bar, nth, [&] {
      hoff[0] = 0;
      for (int r = 0; r < T; ++r) hoff[r + 1] = hoff[r] + uniq[r];
      H = hoff[T];
      if (dest_vec.size() < (size_t)H + 1) dest_vec.resize((size_t)H + 1);
      dest_p = dest_vec.data();
    });
    par::for_dynamic<4>(T, cur2, bar, nth, [&](int r) {
      if (uniq[r] == 0) return;
      const int* b = part_p + (size_t)rlo[r] * K;
      int u = (int)(std::upper_bound(rlo, rlo + T + 1, b[0]) - rlo) - 1;
      for (int l = 0; l < uniq[r]; ++l) {
        while (rlo[u + 1] <= b[l]) ++u;          // b sorted: the owning range only moves on
        dest_p[hoff[r] + l] = u;
      }
    });
    par::single(tid, bar, nth, [&] {
      for (int g = 0; g < H; ++g) ++cntu[dest_p[g] + 1];
      inoff[0] = 0;
      for (int u = 0; u < T; ++u) inoff[u + 1] = inoff[u] + cntu[u + 1];
      for (int u = 0; u < T; ++u) cntu[u] = inoff[u];
      for (int r = 0; r < T; ++r) {
        const int* b = part_p + (size_t)rlo[r] * K;
        for (int l = 0; l < uniq[r]; ++l) {
          const int g = hoff[r] + l, e = cntu[dest_p[g]]++;
          inrow[e] = g;
          inatom[e] = b[l];
        }
      }
    });
  });
  const int64_t pairs = pairs_a.load();
  out[0] = sched::MAGIC2; out[1] = T; out[2] = H; out[3] = 0; out[4] = (int32_t)pairs; out[5] = rpt;
  for (int q = 6; q < sched::HDR; ++q) out[q] = 0;
  return pairs;
}

extern "C" int64_t so3lr_sched_size(int64_t n, int64_t K) { return sched::size(n, K); }

extern "C" int64_t so3lr_sched(const double*, int n, const double*, double, const int32_t* nbr,
                               const int32_t* cnt, const int32_t* rev, int K, int threads, int32_t* out, int64_t len) {
  return hsched_impl(n, nbr, cnt, rev, K, threads, out, len);
}

// The halo schedule's: every pair with both slots once, from the atom that computes it (by the
// header's rule), its halo row (partner outside the range) one of that range's and the entry of
// that row the partner's, in the partner's range; every halo row in exactly one entry.
static int64_t hsched_check(const int32_t* s, int n, int K, const int32_t* nbr, const int32_t* cnt, const int32_t* rev) {
  const int T = s[1], H = s[2];
  if (T < 1 || T > sched::TMAX || T > n || H < 0 || (int64_t)H > (int64_t)n * K / 2 + 1) return -1;
  const int32_t *hoff = s + sched::hoff_at(), *inoff = s + sched::inoff_at(), *hdest = s + sched::hdest_at();
  const int32_t *rlo = s + sched::rlo_at();
  const int32_t *inrow = s + sched::inrow_at(n, K), *inatom = s + sched::inatom_at(n, K);
  if (hoff[0] != 0 || hoff[T] != H || inoff[0] != 0 || inoff[T] != H || rlo[0] != 0 || rlo[T] != n) return -1;
  if (s[5] < 1 || T % s[5] != 0) return -1;
  auto lo = [&](int r) { return (int)rlo[r]; };
  int64_t bad = 0;
  for (int r = 0; r < T; ++r) bad += rlo[r + 1] < rlo[r];
  for (int t = 0; t < T / s[5]; ++t)            // each run its thread's (sched::run_lo)
    bad += rlo[t * s[5]] != (int32_t)sched::run_lo(n, T / s[5], t);
  std::vector<int> atom_of(H, -1);
  for (int u = 0; u < T; ++u)
    for (int e = inoff[u]; e < inoff[u + 1]; ++e) {
      const int g = inrow[e], j = inatom[e];
      if (g < 0 || g >= H || atom_of[g] >= 0 || j < lo(u) || j >= lo(u + 1)) { ++bad; continue; }
      atom_of[g] = j;
    }
  for (int r = 0; r < T; ++r)
    for (int i = lo(r); i < lo(r + 1); ++i)
      for (int k = 0; k < cnt[i]; ++k) {
        const size_t a = (size_t)i * K + k;
        const int j = nbr[a];
        if (rev[a] < 0) continue;
        if (j < i) continue;                       // the lower atom's
        const bool inside = j >= lo(r) && j < lo(r + 1);
        const int g = hdest[a];
        if (inside ? g != -1 : (g < 0 || g >= hoff[r + 1] - hoff[r] || atom_of[hoff[r] + g] != j)) ++bad;
      }
  return bad;
}

// Validate an SCH2 halo schedule against its rows (0 = sound, -1 = invalid header).
extern "C" int64_t so3lr_sched_check(const int32_t* s, int64_t len, int n, int K, const int32_t* nbr,
                                     const int32_t* cnt, const int32_t* rev) {
  if (len < sched::size(n, K) || s[0] != sched::MAGIC2) return -1;
  return hsched_check(s, n, K, nbr, cnt, rev);
}

// XLA FFI entry point: builds rows, reverse slots, and either pair indices [n, K] (gather) or
// SCH2 halo schedule [sched::size(n, K)] (hybrid), plus max neighbour count.
#include "xla/ffi/api/ffi.h"
namespace ffi = xla::ffi;

template <ffi::DataType PD>
static ffi::Error RowsImpl(ffi::Buffer<PD> R, ffi::Buffer<PD> box, ffi::ResultBuffer<ffi::S32> nbr,
                           ffi::ResultBuffer<ffi::S32> cnt, ffi::ResultBuffer<ffi::S32> rev,
                           ffi::ResultBuffer<ffi::S32> pidx, ffi::ResultBuffer<ffi::S32> most, double cut,
                           int64_t threads) {
  const int n = (int)R.dimensions()[0], K = (int)nbr->dimensions()[1];
  const int nt = cpupin::nthreads(threads);
  const auto* b = box.typed_data();
  const bool full = pidx->element_count() == (size_t)n * K;     // the pair indices, else a schedule
  if (!full && (int64_t)pidx->element_count() != sched::size(n, K))
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "rows: the third output is neither [n, K] nor a schedule's size");
  const int m = rows_fused(R.typed_data(), n, b[0] > 0 ? b : nullptr, box.element_count() == 6, cut, K, nt,
                           nbr->typed_data(), cnt->typed_data(), rev->typed_data(),
                           full ? pidx->typed_data() : nullptr);
  if (m > K) {
    // Row overflow: clear rows so downstream XLA ops do zero pair work before cpu.py widens K;
    // hybrid mode falls through to hsched_impl to emit a valid empty SCH2 schedule.
    const size_t slots = (size_t)n * K;
    std::fill_n(nbr->typed_data(), slots, 0);
    std::fill_n(cnt->typed_data(), n, 0);
    std::fill_n(rev->typed_data(), slots, -1);
    if (full) std::fill_n(pidx->typed_data(), slots, -1);
  }
  if (!full && hsched_impl(n, nbr->typed_data(), cnt->typed_data(), rev->typed_data(), K, nt,
                           pidx->typed_data(), (int64_t)pidx->element_count()) < 0)
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "rows: the schedule's buffer is too small");
  most->typed_data()[0] = m;
  return ffi::Error::Success();
}

#define DEFINE_ROWS(NAME, PD)                                                                          \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(NAME, RowsImpl<PD>,                                                    \
      ffi::Ffi::Bind().Arg<ffi::Buffer<PD>>().Arg<ffi::Buffer<PD>>().Ret<ffi::Buffer<ffi::S32>>()      \
          .Ret<ffi::Buffer<ffi::S32>>().Ret<ffi::Buffer<ffi::S32>>().Ret<ffi::Buffer<ffi::S32>>()      \
          .Ret<ffi::Buffer<ffi::S32>>().Attr<double>("cut").Attr<int64_t>("threads"));
DEFINE_ROWS(RowsF32, ffi::F32)
DEFINE_ROWS(RowsF64, ffi::F64)
