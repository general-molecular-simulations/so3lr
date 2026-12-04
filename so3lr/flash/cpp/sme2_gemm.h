// Apple Silicon / ARMv9 SME2 panel-packed GEMM microkernels (FP32 SVL=16, FP64 SVL=8).
// Consumes the exact 2-vector (SVL-wide) column panels + optional 1-vector (SVL/2-wide) tail
// produced by CpuSO3LR._panels / _panels_nb: zero extra weight packing, bit-exact to FMA.
#pragma once
#if defined(__ARM_FEATURE_SME2)
#include <arm_sme.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace sme2 {

template <typename T>
struct Ops;

#define SME2_INLINE static inline __attribute__((always_inline))

template <>
struct Ops<float> {
  static constexpr int SVL = 16;
  static constexpr int TAIL = 8;
  using Vec = svfloat32_t;
  static inline bool ok() {
    static const bool v = (svcntsw() == 16);
    return v;
  }
  SME2_INLINE svbool_t pt() __arm_streaming { return svptrue_b32(); }
  SME2_INLINE svbool_t whilelt(int a, int b) __arm_streaming { return svwhilelt_b32(a, b); }
  SME2_INLINE Vec ld1(svbool_t p, const float* q) __arm_streaming { return svld1_f32(p, q); }
  SME2_INLINE void st1(svbool_t p, float* q, Vec v) __arm_streaming { svst1_f32(p, q, v); }
  SME2_INLINE Vec add(svbool_t p, Vec a, Vec b) __arm_streaming { return svadd_f32_x(p, a, b); }
  template <uint64_t Z>
  SME2_INLINE void ld_hor(int r, svbool_t p, const float* q) __arm_streaming __arm_inout("za") {
    svld1_hor_za32(Z, r, p, q);
  }
  template <uint64_t Z>
  SME2_INLINE void st_hor(int r, svbool_t p, float* q) __arm_streaming __arm_inout("za") {
    svst1_hor_za32(Z, r, p, q);
  }
  template <uint64_t Z>
  SME2_INLINE void st_ver(int c, svbool_t p, float* q) __arm_streaming __arm_inout("za") {
    svst1_ver_za32(Z, c, p, q);
  }
  template <uint64_t Z>
  SME2_INLINE Vec rd_hor(int r, svbool_t p) __arm_streaming __arm_inout("za") {
    return svread_hor_za32_f32_m(svundef_f32(), p, Z, r);
  }
  template <uint64_t Z>
  SME2_INLINE void mopa(svbool_t pn, svbool_t pm, Vec a, Vec b) __arm_streaming __arm_inout("za") {
    svmopa_za32_f32_m(Z, pn, pm, a, b);
  }
};

#if defined(SO3LR_SME2_F64)
template <>
struct Ops<double> {
  static constexpr int SVL = 8;
  static constexpr int TAIL = 4;
  using Vec = svfloat64_t;
  static inline bool ok() {
    static const bool v = (svcntsd() == 8);
    return v;
  }
  SME2_INLINE svbool_t pt() __arm_streaming { return svptrue_b64(); }
  SME2_INLINE svbool_t whilelt(int a, int b) __arm_streaming { return svwhilelt_b64(a, b); }
  SME2_INLINE Vec ld1(svbool_t p, const double* q) __arm_streaming { return svld1_f64(p, q); }
  SME2_INLINE void st1(svbool_t p, double* q, Vec v) __arm_streaming { svst1_f64(p, q, v); }
  SME2_INLINE Vec add(svbool_t p, Vec a, Vec b) __arm_streaming { return svadd_f64_x(p, a, b); }
  template <uint64_t Z>
  SME2_INLINE void ld_hor(int r, svbool_t p, const double* q) __arm_streaming __arm_inout("za") {
    svld1_hor_za64(Z, r, p, q);
  }
  template <uint64_t Z>
  SME2_INLINE void st_hor(int r, svbool_t p, double* q) __arm_streaming __arm_inout("za") {
    svst1_hor_za64(Z, r, p, q);
  }
  template <uint64_t Z>
  SME2_INLINE void st_ver(int c, svbool_t p, double* q) __arm_streaming __arm_inout("za") {
    svst1_ver_za64(Z, c, p, q);
  }
  template <uint64_t Z>
  SME2_INLINE Vec rd_hor(int r, svbool_t p) __arm_streaming __arm_inout("za") {
    return svread_hor_za64_f64_m(svundef_f64(), p, Z, r);
  }
  template <uint64_t Z>
  SME2_INLINE void mopa(svbool_t pn, svbool_t pm, Vec a, Vec b) __arm_streaming __arm_inout("za") {
    svmopa_za64_f64_m(Z, pn, pm, a, b);
  }
};
#endif

template <typename T>
static inline bool available() { return Ops<T>::ok(); }

template <typename T>
struct StridedC {
  T* base;
  int lo;
  inline __attribute__((always_inline)) T* operator()(int r) const __arm_streaming { return base + (size_t)r * lo; }
};

template <typename T>
struct PtrsC {
  T* const* rows;
  inline __attribute__((always_inline)) T* operator()(int r) const __arm_streaming { return rows[r]; }
};

// Store ZA tile Z rows [0, mr) to row_c(row_off + r) + cb, optionally adding bias vector b.
template <typename T, uint64_t Z, typename RowC>
SME2_INLINE void store_tile(RowC row_c, int row_off, int mr, int cb, svbool_t pm, const T* bias)
    __arm_streaming __arm_inout("za") {
  using O = Ops<T>;
  if (bias) {
    const typename O::Vec bv = O::ld1(pm, bias + cb);
    for (int r = 0; r < mr; ++r) O::st1(pm, row_c(row_off + r) + cb, O::add(pm, O::template rd_hor<Z>(r, pm), bv));
  } else {
    for (int r = 0; r < mr; ++r) O::template st_hor<Z>(r, pm, row_c(row_off + r) + cb);
  }
}

// Core streaming panel-GEMM: C[0..np-1][0..N-1] (+= or = bias +) A[0..np-1][0..K-1] * Wp.
// Wp holds nfull = (N / SVL) * SVL in SVL-col panels [K][SVL] + optional trailing TAIL-col panel [K][TAIL].
// np <= 2 * SVL, N % TAIL == 0.
template <typename T, bool ADD, typename RowC>
SME2_INLINE void gemm_body(const T* A, int li, const T* Wp, int K, int N, const T* bias, RowC row_c, int np,
                           T* At0, T* At1) __arm_streaming __arm_inout("za") {
  using O = Ops<T>;
  constexpr int S = O::SVL, H = O::TAIL;
  const svbool_t pt = O::pt();
  const int mr0 = np < S ? np : S;
  const int mr1 = np > S ? (np - S) : 0;

  // Transpose A[0..np-1][0..K-1] into At0[K][S] (and At1[K][S] if mr1 > 0) using ZA tile 0.
  for (int k0 = 0; k0 < K; k0 += S) {
    const svbool_t pk = O::whilelt(k0, K);
    const int klen = (K - k0) < S ? (K - k0) : S;
    if (mr0 < S) svzero_mask_za(1);
    for (int r = 0; r < mr0; ++r) O::template ld_hor<0>(r, pk, A + (size_t)r * li + k0);
    for (int c = 0; c < klen; ++c) O::template st_ver<0>(c, pt, At0 + (size_t)(k0 + c) * S);
    if (mr1 > 0) {
      if (mr1 < S) svzero_mask_za(1);
      for (int r = 0; r < mr1; ++r) O::template ld_hor<0>(r, pk, A + (size_t)(S + r) * li + k0);
      for (int c = 0; c < klen; ++c) O::template st_ver<0>(c, pt, At1 + (size_t)(k0 + c) * S);
    }
  }

  const int nfull = (N / S) * S;
  int cb = 0;
  if (mr1 > 0) {
    for (; cb + 2 * S <= nfull; cb += 2 * S) {
      const T *wp0 = Wp + (size_t)cb * K, *wp1 = Wp + (size_t)(cb + S) * K;
      if constexpr (ADD) {
        for (int r = 0; r < mr0; ++r) {
          O::template ld_hor<0>(r, pt, row_c(r) + cb);
          O::template ld_hor<1>(r, pt, row_c(r) + cb + S);
        }
        for (int r = 0; r < mr1; ++r) {
          O::template ld_hor<2>(r, pt, row_c(S + r) + cb);
          O::template ld_hor<3>(r, pt, row_c(S + r) + cb + S);
        }
      } else {
        svzero_za();
      }
      int k = 0;
      for (; k + 2 <= K; k += 2) {
        const auto a0_0 = O::ld1(pt, At0 + (size_t)k * S), a1_0 = O::ld1(pt, At1 + (size_t)k * S);
        const auto w0_0 = O::ld1(pt, wp0 + (size_t)k * S), w1_0 = O::ld1(pt, wp1 + (size_t)k * S);
        O::template mopa<0>(pt, pt, a0_0, w0_0); O::template mopa<1>(pt, pt, a0_0, w1_0);
        O::template mopa<2>(pt, pt, a1_0, w0_0); O::template mopa<3>(pt, pt, a1_0, w1_0);
        const auto a0_1 = O::ld1(pt, At0 + (size_t)(k + 1) * S), a1_1 = O::ld1(pt, At1 + (size_t)(k + 1) * S);
        const auto w0_1 = O::ld1(pt, wp0 + (size_t)(k + 1) * S), w1_1 = O::ld1(pt, wp1 + (size_t)(k + 1) * S);
        O::template mopa<0>(pt, pt, a0_1, w0_1); O::template mopa<1>(pt, pt, a0_1, w1_1);
        O::template mopa<2>(pt, pt, a1_1, w0_1); O::template mopa<3>(pt, pt, a1_1, w1_1);
      }
      for (; k < K; ++k) {
        const auto a0 = O::ld1(pt, At0 + (size_t)k * S), a1 = O::ld1(pt, At1 + (size_t)k * S);
        const auto w0 = O::ld1(pt, wp0 + (size_t)k * S), w1 = O::ld1(pt, wp1 + (size_t)k * S);
        O::template mopa<0>(pt, pt, a0, w0); O::template mopa<1>(pt, pt, a0, w1);
        O::template mopa<2>(pt, pt, a1, w0); O::template mopa<3>(pt, pt, a1, w1);
      }
      store_tile<T, 0>(row_c, 0, mr0, cb, pt, bias);
      store_tile<T, 1>(row_c, 0, mr0, cb + S, pt, bias);
      store_tile<T, 2>(row_c, S, mr1, cb, pt, bias);
      store_tile<T, 3>(row_c, S, mr1, cb + S, pt, bias);
    }
    for (; cb < nfull; cb += S) {
      const T* wp0 = Wp + (size_t)cb * K;
      if constexpr (ADD) {
        for (int r = 0; r < mr0; ++r) O::template ld_hor<0>(r, pt, row_c(r) + cb);
        for (int r = 0; r < mr1; ++r) O::template ld_hor<2>(r, pt, row_c(S + r) + cb);
      } else {
        svzero_za();
      }
      for (int k = 0; k < K; ++k) {
        const auto a0 = O::ld1(pt, At0 + (size_t)k * S), a1 = O::ld1(pt, At1 + (size_t)k * S);
        const auto w0 = O::ld1(pt, wp0 + (size_t)k * S);
        O::template mopa<0>(pt, pt, a0, w0); O::template mopa<2>(pt, pt, a1, w0);
      }
      store_tile<T, 0>(row_c, 0, mr0, cb, pt, bias);
      store_tile<T, 2>(row_c, S, mr1, cb, pt, bias);
    }
    if (cb < N) {
      const svbool_t ph = O::whilelt(0, N - cb);
      const T* wp0 = Wp + (size_t)cb * K;
      if constexpr (ADD) {
        for (int r = 0; r < mr0; ++r) O::template ld_hor<0>(r, ph, row_c(r) + cb);
        for (int r = 0; r < mr1; ++r) O::template ld_hor<2>(r, ph, row_c(S + r) + cb);
      } else {
        svzero_za();
      }
      for (int k = 0; k < K; ++k) {
        const auto a0 = O::ld1(pt, At0 + (size_t)k * S), a1 = O::ld1(pt, At1 + (size_t)k * S);
        const auto w0 = O::ld1(ph, wp0 + (size_t)k * H);
        O::template mopa<0>(pt, ph, a0, w0); O::template mopa<2>(pt, ph, a1, w0);
      }
      store_tile<T, 0>(row_c, 0, mr0, cb, ph, bias);
      store_tile<T, 2>(row_c, S, mr1, cb, ph, bias);
    }
  } else {
    for (; cb + 4 * S <= nfull; cb += 4 * S) {
      const T *wp0 = Wp + (size_t)cb * K, *wp1 = Wp + (size_t)(cb + S) * K;
      const T *wp2 = Wp + (size_t)(cb + 2 * S) * K, *wp3 = Wp + (size_t)(cb + 3 * S) * K;
      if constexpr (ADD) {
        for (int r = 0; r < mr0; ++r) {
          O::template ld_hor<0>(r, pt, row_c(r) + cb);
          O::template ld_hor<1>(r, pt, row_c(r) + cb + S);
          O::template ld_hor<2>(r, pt, row_c(r) + cb + 2 * S);
          O::template ld_hor<3>(r, pt, row_c(r) + cb + 3 * S);
        }
      } else {
        svzero_za();
      }
      for (int k = 0; k < K; ++k) {
        const auto a0 = O::ld1(pt, At0 + (size_t)k * S);
        O::template mopa<0>(pt, pt, a0, O::ld1(pt, wp0 + (size_t)k * S));
        O::template mopa<1>(pt, pt, a0, O::ld1(pt, wp1 + (size_t)k * S));
        O::template mopa<2>(pt, pt, a0, O::ld1(pt, wp2 + (size_t)k * S));
        O::template mopa<3>(pt, pt, a0, O::ld1(pt, wp3 + (size_t)k * S));
      }
      store_tile<T, 0>(row_c, 0, mr0, cb, pt, bias);
      store_tile<T, 1>(row_c, 0, mr0, cb + S, pt, bias);
      store_tile<T, 2>(row_c, 0, mr0, cb + 2 * S, pt, bias);
      store_tile<T, 3>(row_c, 0, mr0, cb + 3 * S, pt, bias);
    }
    for (; cb + 2 * S <= nfull; cb += 2 * S) {
      const T *wp0 = Wp + (size_t)cb * K, *wp1 = Wp + (size_t)(cb + S) * K;
      if constexpr (ADD) {
        for (int r = 0; r < mr0; ++r) {
          O::template ld_hor<0>(r, pt, row_c(r) + cb);
          O::template ld_hor<1>(r, pt, row_c(r) + cb + S);
        }
      } else {
        svzero_za();
      }
      for (int k = 0; k < K; ++k) {
        const auto a0 = O::ld1(pt, At0 + (size_t)k * S);
        O::template mopa<0>(pt, pt, a0, O::ld1(pt, wp0 + (size_t)k * S));
        O::template mopa<1>(pt, pt, a0, O::ld1(pt, wp1 + (size_t)k * S));
      }
      store_tile<T, 0>(row_c, 0, mr0, cb, pt, bias);
      store_tile<T, 1>(row_c, 0, mr0, cb + S, pt, bias);
    }
    for (; cb < nfull; cb += S) {
      const T* wp0 = Wp + (size_t)cb * K;
      if constexpr (ADD) {
        for (int r = 0; r < mr0; ++r) O::template ld_hor<0>(r, pt, row_c(r) + cb);
      } else {
        svzero_za();
      }
      for (int k = 0; k < K; ++k)
        O::template mopa<0>(pt, pt, O::ld1(pt, At0 + (size_t)k * S), O::ld1(pt, wp0 + (size_t)k * S));
      store_tile<T, 0>(row_c, 0, mr0, cb, pt, bias);
    }
    if (cb < N) {
      const svbool_t ph = O::whilelt(0, N - cb);
      const T* wp0 = Wp + (size_t)cb * K;
      if constexpr (ADD) {
        for (int r = 0; r < mr0; ++r) O::template ld_hor<0>(r, ph, row_c(r) + cb);
      } else {
        svzero_za();
      }
      for (int k = 0; k < K; ++k)
        O::template mopa<0>(pt, ph, O::ld1(pt, At0 + (size_t)k * S), O::ld1(ph, wp0 + (size_t)k * H));
      store_tile<T, 0>(row_c, 0, mr0, cb, ph, bias);
    }
  }
}

template <typename T, bool ADD>
__arm_locally_streaming __arm_new("za")
static __attribute__((noinline)) void gemm_strided_entry(const T* A, int li, const T* Wp, int K, int N,
                                                         const T* bias, T* C, int lo, int np, T* At0, T* At1) {
  gemm_body<T, ADD>(A, li, Wp, K, N, bias, StridedC<T>{C, lo}, np, At0, At1);
}

template <typename T, bool ADD>
static __attribute__((noinline)) void gemm_strided(const T* A, int li, const T* Wp, int K, int N,
                                                   const T* bias, T* C, int lo, int np) {
  constexpr int S = Ops<T>::SVL, STACK_K = 384;
  if (K <= STACK_K) {
    alignas(64) T At0[STACK_K * S];
    alignas(64) T At1[STACK_K * S];
    gemm_strided_entry<T, ADD>(A, li, Wp, K, N, bias, C, lo, np, At0, At1);
  } else {
    static thread_local std::vector<T> buf;
    if (buf.size() < (size_t)K * 2 * S) buf.resize((size_t)K * 2 * S);
    gemm_strided_entry<T, ADD>(A, li, Wp, K, N, bias, C, lo, np, buf.data(), buf.data() + (size_t)K * S);
  }
}

// Paired pointer-output ADD GEMM for attn.cc Phase 3: both channels in one streaming entry.
template <typename T>
__arm_locally_streaming __arm_new("za")
static __attribute__((noinline)) void gemm_pair_ptrs_add(const T* A1, const T* A2, int li, const T* Wp1,
                                                         const T* Wp2, int K, int N, T* const* C1, T* const* C2,
                                                         int np) {
  constexpr int S = Ops<T>::SVL;
  alignas(64) T At0[256 * S];
  alignas(64) T At1[256 * S];
  gemm_body<T, true>(A1, li, Wp1, K, N, nullptr, PtrsC<T>{C1}, np, At0, At1);
  gemm_body<T, true>(A2, li, Wp2, K, N, nullptr, PtrsC<T>{C2}, np, At0, At1);
}

// Paired strided GEMM for attn.cc B2 backward: both channels in one streaming entry.
template <typename T>
__arm_locally_streaming __arm_new("za")
static __attribute__((noinline)) void gemm_pair_strided(const T* A1, const T* A2, int li, const T* Wp1,
                                                        const T* Wp2, int K, int N, T* C1, T* C2, int lo, int np) {
  constexpr int S = Ops<T>::SVL;
  alignas(64) T At0[384 * S];
  alignas(64) T At1[384 * S];
  gemm_body<T, false>(A1, li, Wp1, K, N, nullptr, StridedC<T>{C1, lo}, np, At0, At1);
  gemm_body<T, false>(A2, li, Wp2, K, N, nullptr, StridedC<T>{C2, lo}, np, At0, At1);
}

#undef SME2_INLINE

}  // namespace sme2
#endif
