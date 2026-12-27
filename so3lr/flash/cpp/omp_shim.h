// OpenMP where the compiler has it (g++ -fopenmp); otherwise (Apple clang, where no libomp is
// shipped) a persistent native C++ thread pool in serial.cc executes par:: regions across all
// physical cores with zero external dependencies.
#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <type_traits>

#ifdef _OPENMP
#include <omp.h>

namespace par {

template <typename Fn>
static inline void run(int nt, Fn&& fn) {
  if (nt <= 1) {
    fn(0, 1);
    return;
  }
#pragma omp parallel num_threads(nt)
  { fn(omp_get_thread_num(), omp_get_num_threads()); }
}

template <typename Bar>
static inline void barrier(Bar& bar, int nth) {
  (void)bar; (void)nth;
#pragma omp barrier
}

template <typename Bar, typename Fn>
static inline void single(int tid, Bar& bar, int nth, Fn&& fn) {
  (void)tid; (void)bar; (void)nth;
#pragma omp single
  { fn(); }
}

template <typename Fn>
static inline void for_static_nowait(int n, int tid, int nth, Fn&& fn) {
  (void)tid; (void)nth;
#pragma omp for schedule(static) nowait
  for (int i = 0; i < n; ++i) fn(i);
}

template <int CHUNK, typename Bar, typename Fn>
static inline void for_dynamic(int n, std::atomic<int>& cur, Bar& bar, int nth, Fn&& fn) {
  (void)cur; (void)bar; (void)nth;
#pragma omp for schedule(dynamic, CHUNK)
  for (int i = 0; i < n; ++i) fn(i);
}

}  // namespace par
#else
#include <thread>

extern "C" void so3lr_par_run(int nt, void (*fn)(void*, int, int), void* ctx);

static inline int omp_get_max_threads() {
  static const int n = std::max(1, (int)std::thread::hardware_concurrency());
  return n;
}

namespace par {

template <typename Fn>
static inline void run(int nt, Fn&& fn) {
  if (nt <= 1) {
    fn(0, 1);
    return;
  }
  using F = std::remove_reference_t<Fn>;
  auto tramp = [](void* p, int t, int n) { (*static_cast<F*>(p))(t, n); };
  so3lr_par_run(nt, tramp, &fn);
}

template <typename Bar>
static inline void barrier(Bar& bar, int nth) { bar.wait(nth); }

template <typename Bar, typename Fn>
static inline void single(int tid, Bar& bar, int nth, Fn&& fn) {
  if (tid == 0) fn();
  bar.wait(nth);
}

template <typename Fn>
static inline void for_static_nowait(int n, int tid, int nth, Fn&& fn) {
  const int i0 = (int)((int64_t)n * tid / nth);
  const int i1 = (int)((int64_t)n * (tid + 1) / nth);
  for (int i = i0; i < i1; ++i) fn(i);
}

template <int CHUNK, typename Bar, typename Fn>
static inline void for_dynamic(int n, std::atomic<int>& cur, Bar& bar, int nth, Fn&& fn) {
  for (;;) {
    const int r0 = cur.fetch_add(CHUNK, std::memory_order_relaxed);
    if (r0 >= n) break;
    const int r1 = std::min(n, r0 + CHUNK);
    for (int i = r0; i < r1; ++i) fn(i);
  }
  bar.wait(nth);
}

}  // namespace par
#endif
