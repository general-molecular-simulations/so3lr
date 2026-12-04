// OpenMP where the compiler has it (g++ -fopenmp); otherwise (Apple clang) the kernels run on one
// thread: the pragmas are ignored and omp_get_max_threads is 1.
#pragma once
#ifdef _OPENMP
#include <omp.h>
#else
static inline int omp_get_max_threads() { return 1; }
static inline int omp_get_thread_num() { return 0; }
static inline int omp_get_num_threads() { return 1; }
#endif
