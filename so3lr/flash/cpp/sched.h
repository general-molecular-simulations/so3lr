// Hybrid attention's halo schedule (SCH2): rows.cc builds it from the neighbor rows,
// attn.cc reads it. Atoms (in Hilbert order) are partitioned into T ranges (R ranges per thread,
// aligned to sched::run_lo). Each pair {i < j} is owned by its lower atom i; partner j writes
// directly if in the same range, else into a per-range halo row reduced in fixed order after a barrier.
//   [0] MAGIC2  [1] ranges T  [2] halo rows H  [3] 0  [4] pairs  [5] ranges per run R
//   hoff[TMAX+1], inoff[TMAX+1], rlo[TMAX+1], hdest[n*K], inrow[n*K/2+1], inatom[n*K/2+1]
#pragma once
#include <cstdint>

namespace sched {
constexpr int32_t MAGIC2 = 0x53434832;    // "SCH2"
constexpr int HDR = 8, TMAX = 1024;
inline int64_t hoff_at() { return HDR; }
inline int64_t inoff_at() { return HDR + TMAX + 1; }
inline int64_t rlo_at() { return HDR + 2 * (TMAX + 1); }
inline int64_t hdest_at() { return HDR + 3 * (TMAX + 1); }
inline int64_t inrow_at(int64_t n, int64_t K) { return hdest_at() + n * K; }
inline int64_t inatom_at(int64_t n, int64_t K) { return inrow_at(n, K) + n * K / 2 + 1; }
inline int64_t size(int64_t n, int64_t K) { return inatom_at(n, K) + n * K / 2 + 1; }

constexpr int RUN_CHUNK = 8;
inline int64_t run_lo(int64_t n, int64_t R, int64_t t) {
  const int64_t a = RUN_CHUNK * ((n + RUN_CHUNK - 1) / RUN_CHUNK * t / R);
  return a < n ? a : n;
}
}  // namespace sched
