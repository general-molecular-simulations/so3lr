// Neighbour rows for the CPU engine (host, ctypes): each atom's partners within a cutoff, by a
// cell list (OpenMP over atoms), as rows of up to K indices (sorted ascending) and the counts;
// so3lr_pairs then gives each slot its reverse (j's slot of i) and its pair's index, so3lr_sched
// the attention's pair schedule (sched.h).
// Periodic: an orthorhombic box at least twice the cutoff across (the minimum image); free
// space: box null.
#include "omp_shim.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "cells.h"
#include "pin.h"
#include "sched.h"

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define ROWS_AVX2 1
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
template <bool PBC, bool GUARD>
static inline int scan(const double* xs, const double* ys, const double* zs, const int* js, int a, int b, double xi,
                       double yi, double zi, const double* bx, const double* ib, double cut2, int i, int32_t* cand,
                       int m, int cap) {
#ifdef ROWS_AVX2
  (void)i;
  const __m256d vxi = _mm256_set1_pd(xi), vyi = _mm256_set1_pd(yi), vzi = _mm256_set1_pd(zi);
  const __m256d vc2 = _mm256_set1_pd(cut2), zero = _mm256_setzero_pd(), half = _mm256_set1_pd(0.5);
  const __m256d iota = _mm256_setr_pd(0.0, 1.0, 2.0, 3.0);
  __m256d vb[3], vib[3];
  if (PBC)
    for (int q = 0; q < 3; ++q) { vb[q] = _mm256_set1_pd(bx[q]); vib[q] = _mm256_set1_pd(ib[q]); }
  for (int s = a; s < b; s += 4) {
    const __m256d valid = _mm256_cmp_pd(iota, _mm256_set1_pd((double)(b - s)), _CMP_LT_OQ);
    __m256d d[3] = {_mm256_sub_pd(_mm256_loadu_pd(xs + s), vxi), _mm256_sub_pd(_mm256_loadu_pd(ys + s), vyi),
                    _mm256_sub_pd(_mm256_loadu_pd(zs + s), vzi)};
    if (PBC)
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
#else
  for (int s = a; s < b; ++s) {
    const int j = js[s];
    double dx = xs[s] - xi, dy = ys[s] - yi, dz = zs[s] - zi;
    if (PBC) {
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
  (void)ib;
#endif
  return m;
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
#else
  (void)K;
  return (int)(std::lower_bound(row, row + c, v) - row);
#endif
}
}  // namespace rowsk

// The rows (and with rev their reverses, with pidx the pair indices: so3lr_pairs') in one pinned
// region. The atoms ordered by cell (a stable counting sort, as the serial cell list's) by the team: each thread
// its atoms' cells and their count per cell, the cells' starts and each thread's offset in each
// cell (threads over cells), then each thread its atoms' places and their positions there (a
// thread's atoms in their order: the same order as the serial sort). Each atom's row from the
// cells around it, a run of three cells along x at a time (blocks of RUN_CHUNK atoms, pin.h's
// Steal: the team's split first), sorted by rank. With the rows whole, the reverses and the upper
// slots' pair indices (so3lr_pairs' numbering) of the team's split; after another barrier the
// lower slots' (from their lower atom's numbering). Rows of more than K partners are cut short
// (the first K found, sorted): the caller sees `most` > K and builds again with a larger K. The
// reverses and pair indices are so3lr_pairs' on the same rows, and no output depends on the team
// (the same digests on 8, 32 and 32 + 32 threads: periodic, unwrapped images, a free-space
// droplet). The cell sort, the rows and the pairs share the one region, apart by barriers (a
// region's start costs more than a barrier): 12k water on 32 cores 0.55-0.6 ms in all (per thread:
// region wake 0.03, cells 0.03, rows 0.26, reverses 0.19-0.22, lower slots 0.02).
template <typename PT>
static int rows_fused(const PT* R, int n, const PT* box, double cut, int K, int threads, int32_t* nbr, int32_t* cnt,
                      int32_t* rev, int32_t* pidx) {
  using namespace rowsk;
  if (n <= 0) return 0;
  CellList cl;
  cl.shape(R, n, box, cut);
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
  double bx[3] = {1, 1, 1}, ib[3] = {1, 1, 1};
  if (pbc)
    for (int a = 0; a < 3; ++a) { bx[a] = (double)box[a]; ib[a] = 1.0 / bx[a]; }
  std::vector<int> most_t((size_t)nt * 16, 0);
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
    st.claim([&](int b) {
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
    most_t[(size_t)t * 16] = most;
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
#pragma omp parallel num_threads(nt)
    {
      cpupin::pin(pins);
      body(omp_get_thread_num(), omp_get_num_threads());
    }
  }
  int most = 0;
  for (int t = 0; t < nt; ++t) most = std::max(most, most_t[(size_t)t * 16]);
  return most;
}

extern "C" int so3lr_rows(const double* R, int n, const double* box, double cut, int K, int threads, int32_t* nbr,
                          int32_t* cnt) {
  return rows_fused(R, n, box, cut, K, threads, nbr, cnt, nullptr, nullptr);
}

// For rows sorted ascending (so3lr_rows): rev[i, k] = the flat slot j K + k' of i in row j (-1 if
// j's row lacks i), pidx[i, k] = the index of the pair {i, j}, numbered by its lower atom's
// slots (-1 if none; pidx null: rev only). Returns the number of pairs. One pinned region, its
// passes apart by barriers (not three regions: a region's start costs more than a barrier).
extern "C" int so3lr_pairs(const int32_t* nbr, const int32_t* cnt, int n, int K, int threads, int32_t* rev,
                           int32_t* pidx) {
  std::vector<int> lb(n), off(n + 1, 0);
  const cpupin::Plan& pins = cpupin::plan(threads);
#pragma omp parallel num_threads(threads)
  {
    cpupin::pin(pins);
#pragma omp for schedule(static)
    for (int i = 0; i < n; ++i) {
      const int32_t* row = nbr + (size_t)i * K;
      lb[i] = (int)(std::lower_bound(row, row + cnt[i], i) - row);       // the first partner above i
      for (int k = 0; k < K; ++k) {
        int r = -1;
        if (k < cnt[i]) {
          const int j = row[k];
          const int32_t* rj = nbr + (size_t)j * K;
          const int32_t* hit = std::lower_bound(rj, rj + cnt[j], i);
          if (hit < rj + cnt[j] && *hit == i) r = (int)((size_t)j * K + (hit - rj));
        }
        rev[(size_t)i * K + k] = r;
      }
    }
    if (pidx) {
#pragma omp single
      for (int i = 0; i < n; ++i) off[i + 1] = off[i] + (cnt[i] - lb[i]);
#pragma omp for schedule(static)
      for (int i = 0; i < n; ++i)
        for (int k = 0; k < K; ++k) pidx[(size_t)i * K + k] = k >= lb[i] && k < cnt[i] ? off[i] + (k - lb[i]) : -1;
#pragma omp for schedule(static)
      for (int i = 0; i < n; ++i)
        for (int k = 0; k < lb[i]; ++k) {
          const int r = rev[(size_t)i * K + k];
          pidx[(size_t)i * K + k] = r >= 0 ? pidx[r] : -1;
        }
    }
  }
  if (!pidx)
    for (int i = 0; i < n; ++i) off[i + 1] = off[i] + (cnt[i] - lb[i]);
  return off[n];
}

// ---- the attention's pair schedule (sched.h) ------------------------------------------------
static inline uint32_t spread10(uint32_t v) {      // 10 bits -> every third of 30
  v = (v | (v << 16)) & 0x030000FF;
  v = (v | (v << 8)) & 0x0300F00F;
  v = (v | (v << 4)) & 0x030C30C3;
  return (v | (v << 2)) & 0x09249249;
}

// Blocks per axis for k colours per axis (k = 1: one colour), their number capped at cap: at least
// cut / (k - 1) wide (k = 1: cut / 2), periodic axes a multiple of k blocks or at most k.
static int64_t sched_grid(bool pbc, const double* ext, double cut, int k, int64_t cap, int* nc) {
  const double bmin = (k > 1 ? cut / (k - 1) : 0.5 * cut) * (1.0 + 1e-6) + 1e-9;
  for (int a = 0; a < 3; ++a) {
    nc[a] = (int)std::min(1024.0, std::max(1.0, std::floor(ext[a] / bmin)));
    if (pbc && k > 1 && nc[a] > k) nc[a] -= nc[a] % k;
  }
  for (;;) {
    const int64_t nb = (int64_t)nc[0] * nc[1] * nc[2];
    if (nb <= cap) return nb;
    const int a = nc[0] >= nc[1] && nc[0] >= nc[2] ? 0 : (nc[1] >= nc[2] ? 1 : 2);
    nc[a] = pbc && k > 1 && nc[a] > 2 * k ? nc[a] - k : (pbc && k > 1 && nc[a] > k ? k : nc[a] - 1);
  }
}

static int env_int(const char* name, int dflt) {
  const char* v = std::getenv(name);
  return v && *v ? std::atoi(v) : dflt;
}

// The halo schedule (sched.h, SCH2) of the rows nbr/cnt/rev into out [len]: per thread a run of
// R ranges, together its run of the atoms (sched::run_lo), sized R, R - 1, .., 1 (the last, which other
// threads take first when done with their own runs, the smallest: a fine tail); R from
// SO3LR_ATTN_RPT, default one range per 96 atoms of the share, 1 to 6. Or SO3LR_ATTN_RANGES
// ranges, one a run (forced, e.g. many on one thread in a test). Each pair computed by its lower
// atom. Returns the number of pairs, -1 if out is too small. One pass over each range's slots (its computed slots' partners outside it, sorted
// and made unique: its halo rows, each slot's row by a binary search), then each halo row's
// destination range and the entries by destination (in source range, then partner order: the
// same order every time). One parallel region.
static int64_t hsched_impl(int n, const int32_t* nbr, const int32_t* cnt, const int32_t* rev, int K, int threads,
                           int32_t* out, int64_t len) {
  if (len < sched::size(n, K)) return -1;
  threads = std::max(1, std::min(threads, (n + sched::RUN_CHUNK - 1) / sched::RUN_CHUNK));
  int T = env_int("SO3LR_ATTN_RANGES", 0), rpt = 1;
  if (T < 1) {
    rpt = env_int("SO3LR_ATTN_RPT", 0);
    if (rpt < 1) rpt = std::max(1, std::min(6, n / (96 * threads)));
    rpt = std::max(1, std::min(rpt, sched::TMAX / threads));
    T = threads * rpt;
  } else {
    T = std::max(1, std::min({T, (n + sched::RUN_CHUNK - 1) / sched::RUN_CHUNK, sched::TMAX}));
  }
  auto own = [](int i, int j) { return j > i; };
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
  std::unique_ptr<int[]> part(new int[(size_t)n * K + 1]);
  std::unique_ptr<int[]> dest;                   // each halo row's destination range
  std::vector<int> uniq(T, 0), cntu(T + 1, 0);
  int64_t pairs = 0;
  int H = 0;
  const cpupin::Plan& pins = cpupin::plan(threads);
#pragma omp parallel num_threads(threads) reduction(+ : pairs)
  {
    cpupin::pin(pins);
#pragma omp for schedule(dynamic, 1)
    for (int r = 0; r < T; ++r) {
      const int i0 = rlo[r], i1 = rlo[r + 1];
      int* b = part.get() + (size_t)i0 * K;
      int m = 0;
      for (int i = i0; i < i1; ++i)
        for (int k = 0; k < cnt[i]; ++k) {
          const size_t a = (size_t)i * K + k;
          const int j = nbr[a];
          if (rev[a] < 0) continue;
          pairs += j > i;
          if (own(i, j) && (j < i0 || j >= i1)) b[m++] = j;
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
            if (own(i, j) && (j < i0 || j >= i1)) d = (int)(std::lower_bound(b, b + u, j) - b);
          }
          hdest[a] = d;                          // the range's own halo row (attn.cc adds hoff[r])
        }
    }
#pragma omp single
    {
      hoff[0] = 0;
      for (int r = 0; r < T; ++r) hoff[r + 1] = hoff[r] + uniq[r];
      H = hoff[T];
      dest.reset(new int[(size_t)H + 1]);
    }
#pragma omp for schedule(dynamic, 4)
    for (int r = 0; r < T; ++r) {
      if (uniq[r] == 0) continue;
      const int* b = part.get() + (size_t)rlo[r] * K;
      int u = (int)(std::upper_bound(rlo, rlo + T + 1, b[0]) - rlo) - 1;
      for (int l = 0; l < uniq[r]; ++l) {
        while (rlo[u + 1] <= b[l]) ++u;          // b sorted: the owning range only moves on
        dest[hoff[r] + l] = u;
      }
    }
#pragma omp single
    {
      for (int g = 0; g < H; ++g) ++cntu[dest[g] + 1];
      inoff[0] = 0;
      for (int u = 0; u < T; ++u) inoff[u + 1] = inoff[u] + cntu[u + 1];
      for (int u = 0; u < T; ++u) cntu[u] = inoff[u];
      for (int r = 0; r < T; ++r) {
        const int* b = part.get() + (size_t)rlo[r] * K;
        for (int l = 0; l < uniq[r]; ++l) {
          const int g = hoff[r] + l, e = cntu[dest[g]]++;
          inrow[e] = g;
          inatom[e] = b[l];
        }
      }
    }
  }
  out[0] = sched::MAGIC2; out[1] = T; out[2] = H; out[3] = 0; out[4] = (int32_t)pairs; out[5] = rpt;
  for (int q = 6; q < sched::HDR; ++q) out[q] = 0;
  return pairs;
}

static bool colour_requested() {
  const char* v = std::getenv("SO3LR_CPU_ATTN");
  return v && std::string(v) == "colour";
}

// The schedule (sched.h) of the rows nbr/cnt/rev at positions R (box null: free space) into out
// [len]: the halo schedule (hsched_impl), or with SO3LR_CPU_ATTN=colour the colour schedule.
// Colours per axis k (SO3LR_ATTN_K: forced) by a cost model in pairs' work: k = 1 (one
// thread) costs NP; k > 1 costs per colour the larger of its pairs over the threads and one block
// (a block is one thread's), plus half a block (the tail) and SO3LR_ATTN_BETA (8) pairs (the
// barrier, the last partial batch). Few pairs per colour and thread (small systems): k = 1.
// Returns the number of pairs, -1 if out is too small.
template <typename PT>
static int64_t sched_impl(const PT* R, int n, const PT* box, double cut, const int32_t* nbr, const int32_t* cnt,
                          const int32_t* rev, int K, int threads, int32_t* out, int64_t len) {
  if (len < sched::size(n, K)) return -1;
  if (!colour_requested()) return hsched_impl(n, nbr, cnt, rev, K, threads, out, len);
  const bool pbc = box != nullptr && box[0] > PT(0);
  double lo[3], ext[3];
  for (int a = 0; a < 3; ++a) {
    if (pbc) {
      lo[a] = 0.0; ext[a] = (double)box[a];
    } else {
      double mn = n ? (double)R[a] : 0.0, mx = mn;
      for (int i = 1; i < n; ++i) { mn = std::min(mn, (double)R[3 * i + a]); mx = std::max(mx, (double)R[3 * i + a]); }
      lo[a] = mn; ext[a] = std::max(mx - mn, 1e-9);
    }
  }
  // the pairs {i < j} with both slots, numbered by their lower atom
  std::vector<int> poff(n + 1, 0);
#pragma omp parallel for schedule(static) num_threads(threads)
  for (int i = 0; i < n; ++i) {
    int m = 0;
    for (int s = 0; s < cnt[i]; ++s) m += nbr[(size_t)i * K + s] > i && rev[(size_t)i * K + s] >= 0;
    poff[i + 1] = m;
  }
  for (int i = 0; i < n; ++i) poff[i + 1] += poff[i];
  const int np = poff[n];
  const int64_t cap = sched::bmax(n);
  int k = env_int("SO3LR_ATTN_K", 0), nc[3];
  if (k < 1 || k > sched::KMAX) {
    k = 1;
    if (threads > 1) {
      const double beta = env_int("SO3LR_ATTN_BETA", 8);
      double best = (double)np;
      for (int kk = 2; kk <= sched::KMAX; ++kk) {
        const int64_t nb = sched_grid(pbc, ext, cut, kk, cap, nc);
        const double C = (double)std::min(kk, nc[0]) * std::min(kk, nc[1]) * std::min(kk, nc[2]);
        const double blk = (double)np / (double)nb, per = (double)np / C;
        const double est = C * (std::max(per / threads, blk) + 0.5 * blk + beta);
        if (est < best) { best = est; k = kk; }
      }
    }
  }
  const int64_t nb = sched_grid(pbc, ext, cut, k, cap, nc);
  const int kc[3] = {std::min(k, nc[0]), std::min(k, nc[1]), std::min(k, nc[2])};
  const int C = kc[0] * kc[1] * kc[2];
  // the blocks by colour, then Morton order
  std::vector<int64_t> key(nb);
  std::vector<int> order(nb), rank(nb);
  for (int64_t b = 0; b < nb; ++b) {
    const int x = (int)(b % nc[0]), y = (int)((b / nc[0]) % nc[1]), z = (int)(b / ((int64_t)nc[0] * nc[1]));
    const int col = x % kc[0] + kc[0] * (y % kc[1] + kc[1] * (z % kc[2]));
    key[b] = ((int64_t)col << 32) | (spread10(x) | (spread10(y) << 1) | (spread10(z) << 2));
    order[b] = (int)b;
  }
  std::sort(order.begin(), order.end(), [&](int u, int v) { return key[u] < key[v]; });
  int32_t* coff = out + sched::coff_at();
  int32_t* boff = out + sched::boff_at();
  int32_t* pair = out + sched::pair_at(n);
  for (int c = 0; c <= C; ++c) coff[c] = 0;
  for (int64_t r = 0; r < nb; ++r) { rank[order[r]] = (int)r; ++coff[(key[order[r]] >> 32) + 1]; }
  for (int c = 0; c < C; ++c) coff[c + 1] += coff[c];
  // each pair to the block of its midpoint (minimum image, wrapped)
  std::vector<int> pr(np), ps(np);
#pragma omp parallel for schedule(dynamic, 64) num_threads(threads)
  for (int i = 0; i < n; ++i) {
    int e = poff[i];
    for (int s = 0; s < cnt[i]; ++s) {
      const size_t a = (size_t)i * K + s;
      const int j = nbr[a];
      if (j <= i || rev[a] < 0) continue;
      int cc[3];
      for (int ax = 0; ax < 3; ++ax) {
        double d = (double)R[3 * j + ax] - (double)R[3 * i + ax];
        if (pbc) d -= ext[ax] * std::floor(d / ext[ax] + 0.5);
        double x = (double)R[3 * i + ax] + 0.5 * d - lo[ax];
        if (pbc) x -= ext[ax] * std::floor(x / ext[ax]);
        cc[ax] = std::min(std::max((int)std::floor(x / ext[ax] * nc[ax]), 0), nc[ax] - 1);
      }
      pr[e] = rank[((int64_t)cc[2] * nc[1] + cc[1]) * nc[0] + cc[0]];
      ps[e] = (int)a;
      ++e;
    }
  }
  for (int64_t r = 0; r <= nb; ++r) boff[r] = 0;
  for (int e = 0; e < np; ++e) ++boff[pr[e] + 1];
  for (int64_t r = 0; r < nb; ++r) boff[r + 1] += boff[r];
  std::vector<int> fill(boff, boff + nb);
  for (int e = 0; e < np; ++e) pair[fill[pr[e]]++] = ps[e];
  out[0] = sched::MAGIC; out[1] = C; out[2] = (int32_t)nb; out[3] = np; out[4] = k;
  out[5] = nc[0]; out[6] = nc[1]; out[7] = nc[2];
  return np;
}

extern "C" int64_t so3lr_sched_size(int64_t n, int64_t K) { return sched::size(n, K); }

extern "C" int64_t so3lr_sched(const double* R, int n, const double* box, double cut, const int32_t* nbr,
                               const int32_t* cnt, const int32_t* rev, int K, int threads, int32_t* out, int64_t len) {
  return sched_impl(R, n, box, cut, nbr, cnt, rev, K, threads, out, len);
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

// Checks a schedule against its rows. Colour: every pair {i < j} with both slots exactly once, as
// its lower atom's slot, and (k > 1: for many threads) no atom written by two blocks of one colour.
// Halo: hsched_check. Returns the number of violations (0: sound), -1 if the header is not a
// schedule's.
extern "C" int64_t so3lr_sched_check(const int32_t* s, int64_t len, int n, int K, const int32_t* nbr,
                                     const int32_t* cnt, const int32_t* rev) {
  if (len >= sched::size(n, K) && s[0] == sched::MAGIC2) return hsched_check(s, n, K, nbr, cnt, rev);
  if (len < sched::size(n, K) || s[0] != sched::MAGIC) return -1;
  const int C = s[1], nb = s[2], np = s[3], k = s[4];
  if (C < 1 || C > sched::CMAX || nb < 0 || nb > sched::bmax(n) || np < 0 || (int64_t)np > (int64_t)n * K / 2) return -1;
  const int32_t *coff = s + sched::coff_at(), *boff = s + sched::boff_at(), *pair = s + sched::pair_at(n);
  int64_t bad = 0;
  if (coff[0] != 0 || coff[C] != nb || boff[0] != 0 || boff[nb] != np) return -1;
  std::vector<char> seen((size_t)n * K, 0);
  std::vector<int64_t> owner(n, -1);                 // colour * (nb + 1) + block of the last write
  for (int c = 0; c < C; ++c)
    for (int b = coff[c]; b < coff[c + 1]; ++b)
      for (int e = boff[b]; e < boff[b + 1]; ++e) {
        const int a = pair[e];
        if (a < 0 || (int64_t)a >= (int64_t)n * K) { ++bad; continue; }
        const int i = a / K, j = nbr[a];
        if (a % K >= cnt[i] || j <= i || rev[a] < 0 || seen[a]) { ++bad; continue; }
        seen[a] = 1;
        const int64_t tag = (int64_t)c * (nb + 1) + b;
        for (int at : {i, j}) {
          if (k > 1 && owner[at] >= 0 && owner[at] / (nb + 1) == c && owner[at] != tag) ++bad;
          owner[at] = tag;
        }
      }
  for (int i = 0; i < n; ++i)
    for (int k = 0; k < cnt[i]; ++k) {
      const size_t a = (size_t)i * K + k;
      if (nbr[a] > i && rev[a] >= 0 && !seen[a]) ++bad;
    }
  return bad;
}

// The same as an FFI call (in a jitted program): rows of K at cutoff `cut` (attribute, in the
// positions' unit) for positions R in the box (zeros: free space), their reverses, the pair
// indices [n, K] (the gather attention's) or the pair schedule [sched::size(n, K)] (the colour
// attention's, sched.h; by the buffer's size), and the most partners any atom has (more than K:
// the rows were cut short).
#include "xla/ffi/api/ffi.h"
namespace ffi = xla::ffi;

template <ffi::DataType PD>
static ffi::Error RowsImpl(ffi::Buffer<PD> R, ffi::Buffer<PD> box, ffi::ResultBuffer<ffi::S32> nbr,
                           ffi::ResultBuffer<ffi::S32> cnt, ffi::ResultBuffer<ffi::S32> rev,
                           ffi::ResultBuffer<ffi::S32> pidx, ffi::ResultBuffer<ffi::S32> most, double cut,
                           int64_t threads) {
  const int n = (int)R.dimensions()[0], K = (int)nbr->dimensions()[1];
  const int nt = threads > 0 ? (int)threads : omp_get_max_threads();
  const auto* b = box.typed_data();
  const bool full = pidx->element_count() == (size_t)n * K;     // the pair indices, else a schedule
  if (!full && (int64_t)pidx->element_count() != sched::size(n, K))
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "rows: the third output is neither [n, K] nor a schedule's size");
  const int m = rows_fused(R.typed_data(), n, b[0] > 0 ? b : nullptr, cut, K, nt, nbr->typed_data(), cnt->typed_data(),
                           rev->typed_data(), full ? pidx->typed_data() : nullptr);
  if (!full && sched_impl(R.typed_data(), n, b[0] > 0 ? b : nullptr, cut, nbr->typed_data(), cnt->typed_data(),
                          rev->typed_data(), K, nt, pidx->typed_data(), (int64_t)pidx->element_count()) < 0)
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
