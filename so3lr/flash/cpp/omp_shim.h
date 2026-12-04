// OpenMP where the compiler has it (g++ -fopenmp); otherwise (Apple clang, where no libomp is
// shipped) a persistent native C++ thread pool in serial.cc executes par::run regions across all
// physical cores with zero external dependencies.
#pragma once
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
}  // namespace par
#else
#include <algorithm>
#include <thread>

extern "C" int so3lr_omp_tid();
extern "C" int so3lr_omp_nt();
extern "C" void so3lr_par_run(int nt, void (*fn)(void*, int, int), void* ctx);

static inline int omp_get_max_threads() {
  static const int n = std::max(1, (int)std::thread::hardware_concurrency());
  return n;
}
static inline int omp_get_thread_num() { return so3lr_omp_tid(); }
static inline int omp_get_num_threads() { return so3lr_omp_nt(); }

namespace par {
template <typename Fn>
static inline void run(int nt, Fn&& fn) {
  if (nt <= 1) {
    fn(0, 1);
    return;
  }
  auto tramp = [](void* p, int t, int n) { (*static_cast<Fn*>(p))(t, n); };
  so3lr_par_run(nt, tramp, &fn);
}
}  // namespace par
#endif
