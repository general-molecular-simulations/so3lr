// The attention kernels' pair schedules (rows.cc builds them from the rows, attn.cc reads them),
// in one int32 buffer of size(n, K) entries; which one by its first entry.
//
// Colour (SCH1, SO3LR_CPU_ATTN=colour): each pair {i < j} of the rows (both slots present) goes to
// the spatial block that holds its midpoint. A pair writes only to its two atoms, each within
// cut / 2 of the midpoint, so a block's pairs write only to atoms within cut / 2 of the block. With
// k colours per axis (blocks at least cut / (k - 1) wide; periodic axes a multiple of k blocks, or
// at most k of them) two blocks of one colour are at least cut apart along some axis: their pairs
// share no atom, and the pairs of one colour can be written straight to both atoms from many
// threads at once, with no atomics and no per-slot buffers. k = 1 (one thread): one colour, the
// blocks in Morton order (locality only).
//   [0] MAGIC  [1] colours C  [2] blocks B  [3] pairs NP  [4] k  [5..7] blocks per axis
//   coff [CMAX + 1] at HDR:              colour c's blocks are [coff[c], coff[c + 1])
//   boff [bmax(n) + 1] after it:         block b's pairs are [boff[b], boff[b + 1]); blocks by
//                                        colour, then Morton order (a colour's blocks in a row
//                                        are a compact region of the box)
//   pair [n K / 2 + 1] after it:         each pair's slot of its lower atom (i K + k), by block,
//                                        then slot
//
// Halo (SCH2, the other schedule paths): the atoms (in Morton order) in T ranges, range r = atoms
// [rlo[r], rlo[r + 1]): per thread t a run of R ranges (ranges [t R, (t + 1) R)) that together are
// thread t's run of the atoms, [run_lo(n, T / R, t), run_lo(n, T / R, t + 1)) (below: whole chunks
// of RUN_CHUNK atoms, the same initial partition as the gather path's passes, attn.cc's Runs; other
// kernels can align with it), smaller towards the run's end (the thread takes its run's ranges in
// order, threads done with theirs take what is left of the others': the small last ones). Each pair
// is computed by its lower atom, in the thread that has its range, which writes that atom's sums
// straight to its rows, and the partner's to its rows too if it is in the same range, else to a
// halo row of the range (one per partner outside it). After a barrier each range adds the halo
// rows of its atoms (in a fixed order: the sums are the same bits on every run, whoever takes a
// range).
//   [0] MAGIC2  [1] ranges T  [2] halo rows H  [3] 0  [4] pairs (both slots present)
//   [5] ranges per run R
//   hoff [TMAX + 1] at HDR:              range r's halo rows are [hoff[r], hoff[r + 1])
//   inoff [TMAX + 1] after it:           the halo rows range r adds up: entries [inoff[r], inoff[r + 1])
//   rlo [TMAX + 1] after it:             range r's atoms are [rlo[r], rlo[r + 1])
//   hdest [n K] at hdest_at():           a computed slot's halo row among its range's (partner in
//                                        another range: row hoff[r] + hdest), else -1
//   inrow, inatom [n K / 2 + 1] each:    the entries (halo row, the atom it adds to), by destination
//                                        range, then source range and partner
#pragma once
#include <cstdint>

namespace sched {
constexpr int32_t MAGIC = 0x53434831;     // "SCH1"
constexpr int32_t MAGIC2 = 0x53434832;    // "SCH2"
constexpr int HDR = 8, CMAX = 64, KMAX = 4, TMAX = 1024;
inline int64_t bmax(int64_t n) { return n > 512 ? n : 512; }
inline int64_t coff_at() { return HDR; }
inline int64_t boff_at() { return HDR + CMAX + 1; }
inline int64_t pair_at(int64_t n) { return boff_at() + bmax(n) + 1; }
inline int64_t hoff_at() { return HDR; }
inline int64_t inoff_at() { return HDR + TMAX + 1; }
inline int64_t rlo_at() { return HDR + 2 * (TMAX + 1); }
inline int64_t hdest_at() { return HDR + 3 * (TMAX + 1); }
inline int64_t inrow_at(int64_t n, int64_t K) { return hdest_at() + n * K; }
inline int64_t inatom_at(int64_t n, int64_t K) { return inrow_at(n, K) + n * K / 2 + 1; }
inline int64_t size(int64_t n, int64_t K) {
  const int64_t colour = pair_at(n) + n * K / 2 + 1, halo = inatom_at(n, K) + n * K / 2 + 1;
  return colour > halo ? colour : halo;
}
// thread t's run of R: atoms [run_lo(n, R, t), run_lo(n, R, t + 1)), whole chunks of RUN_CHUNK atoms
// (the chunks split into R runs as evenly as they go; R <= the chunks)
constexpr int RUN_CHUNK = 8;
inline int64_t run_lo(int64_t n, int64_t R, int64_t t) {
  const int64_t a = RUN_CHUNK * ((n + RUN_CHUNK - 1) / RUN_CHUNK * t / R);
  return a < n ? a : n;
}

}  // namespace sched
