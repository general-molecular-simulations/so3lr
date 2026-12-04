// Apple Silicon / ARMv9 SME2 panel-packed GEMM microkernels (FP32 SVL=16, FP64 SVL=8).
// Consumes the exact 2-vector (SVL-wide) column panels + optional 1-vector (SVL/2-wide) tail
// produced by CpuSO3LR._panels / _panels_nb with zero extra weight packing, matching FMA within
// FP rounding (identical K-order without bias; bias is added after the ZA tile reduction).
#pragma once
#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(__ARM_FEATURE_SME2)
#include <arm_sme.h>

#include <vector>

namespace sme2 {

template <typename T>
constexpr bool enabled = std::is_same<T, float>::value
#if defined(SO3LR_SME2_F64)
                         || std::is_same<T, double>::value
#endif
    ;

constexpr int MAX_PAIR_K = 384;

template <typename T>
struct Ops;

#define SME2_INLINE static inline __attribute__((always_inline))

template <>
struct Ops<float> {
  static constexpr int SVL = 16;
  static constexpr int TAIL = 8;
  static constexpr uint64_t ZERO_TILE0 = 0x11;  // ZA0.S occupies 64-bit slices 0 and 4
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
  static constexpr uint64_t ZERO_TILE0 = 0x01;  // ZA0.D occupies 64-bit slice 0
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

// One K-step outer-product accumulation across NR (1 or 2) row blocks and NC (1, 2, or 4) col panels.
template <typename T, int NR, int NC, bool TAIL>
SME2_INLINE void mopa_step(int k, svbool_t pt, svbool_t pm, const T* At0, const T* At1, const T* wp0, const T* wp1,
                           const T* wp2, const T* wp3) __arm_streaming __arm_inout("za") {
  using O = Ops<T>;
  constexpr int S = O::SVL, WS = TAIL ? O::TAIL : O::SVL;
  const auto a0 = O::ld1(pt, At0 + (size_t)k * S);
  const auto w0 = O::ld1(pm, wp0 + (size_t)k * WS);
  if constexpr (NR == 2 && NC == 2) {
    const auto a1 = O::ld1(pt, At1 + (size_t)k * S);
    const auto w1 = O::ld1(pm, wp1 + (size_t)k * S);
    O::template mopa<0>(pt, pm, a0, w0);
    O::template mopa<1>(pt, pm, a0, w1);
    O::template mopa<2>(pt, pm, a1, w0);
    O::template mopa<3>(pt, pm, a1, w1);
  } else if constexpr (NR == 2 && NC == 1) {
    const auto a1 = O::ld1(pt, At1 + (size_t)k * S);
    O::template mopa<0>(pt, pm, a0, w0);
    O::template mopa<2>(pt, pm, a1, w0);
  } else {
    O::template mopa<0>(pt, pm, a0, w0);
    if constexpr (NC >= 2) O::template mopa<1>(pt, pm, a0, O::ld1(pm, wp1 + (size_t)k * S));
    if constexpr (NC == 4) {
      O::template mopa<2>(pt, pm, a0, O::ld1(pm, wp2 + (size_t)k * S));
      O::template mopa<3>(pt, pm, a0, O::ld1(pm, wp3 + (size_t)k * S));
    }
  }
}

// Tile pass over NR (1 or 2) row blocks by NC (1, 2, or 4) column panels starting at column cb.
template <typename T, bool ADD, int NR, int NC, bool TAIL, typename RowC>
SME2_INLINE void pass(const T* At0, const T* At1, const T* Wp, int K, int N, const T* bias, RowC row_c, int mr0,
                      int mr1, int cb, svbool_t pt) __arm_streaming __arm_inout("za") {
  using O = Ops<T>;
  constexpr int S = O::SVL;
  const svbool_t pm = TAIL ? O::whilelt(0, N - cb) : pt;
  const T* wp0 = Wp + (size_t)cb * K;
  const T* wp1 = NC >= 2 ? Wp + (size_t)(cb + S) * K : nullptr;
  const T* wp2 = NC == 4 ? Wp + (size_t)(cb + 2 * S) * K : nullptr;
  const T* wp3 = NC == 4 ? Wp + (size_t)(cb + 3 * S) * K : nullptr;
  if constexpr (ADD) {
    for (int r = 0; r < mr0; ++r) {
      O::template ld_hor<0>(r, pm, row_c(r) + cb);
      if constexpr (NC >= 2) O::template ld_hor<1>(r, pm, row_c(r) + cb + S);
      if constexpr (NC == 4) {
        O::template ld_hor<2>(r, pm, row_c(r) + cb + 2 * S);
        O::template ld_hor<3>(r, pm, row_c(r) + cb + 3 * S);
      }
    }
    if constexpr (NR == 2) {
      for (int r = 0; r < mr1; ++r) {
        O::template ld_hor<2>(r, pm, row_c(S + r) + cb);
        if constexpr (NC >= 2) O::template ld_hor<3>(r, pm, row_c(S + r) + cb + S);
      }
    }
  } else {
    svzero_za();
  }
  int k = 0;
  if constexpr (NR == 2 && NC == 2) {
    for (; k + 2 <= K; k += 2) {
      mopa_step<T, NR, NC, TAIL>(k, pt, pm, At0, At1, wp0, wp1, wp2, wp3);
      mopa_step<T, NR, NC, TAIL>(k + 1, pt, pm, At0, At1, wp0, wp1, wp2, wp3);
    }
  }
  for (; k < K; ++k) mopa_step<T, NR, NC, TAIL>(k, pt, pm, At0, At1, wp0, wp1, wp2, wp3);
  store_tile<T, 0>(row_c, 0, mr0, cb, pm, bias);
  if constexpr (NC >= 2) store_tile<T, 1>(row_c, 0, mr0, cb + S, pm, bias);
  if constexpr (NC == 4) {
    store_tile<T, 2>(row_c, 0, mr0, cb + 2 * S, pm, bias);
    store_tile<T, 3>(row_c, 0, mr0, cb + 3 * S, pm, bias);
  }
  if constexpr (NR == 2) {
    store_tile<T, 2>(row_c, S, mr1, cb, pm, bias);
    if constexpr (NC >= 2) store_tile<T, 3>(row_c, S, mr1, cb + S, pm, bias);
  }
}

// Core streaming panel-GEMM: C[0..np-1][0..N-1] (+= or = bias +) A[0..np-1][0..K-1] * Wp.
// Wp holds nfull = (N / SVL) * SVL in SVL-col panels [K][SVL] + optional trailing TAIL-col panel [K][TAIL].
// np <= 2 * SVL, N % TAIL == 0.
template <typename T, bool ADD, typename RowC>
SME2_INLINE void gemm_body(const T* A, int li, const T* Wp, int K, int N, const T* bias, RowC row_c, int np,
                           T* At0, T* At1) __arm_streaming __arm_inout("za") {
  using O = Ops<T>;
  constexpr int S = O::SVL;
  const svbool_t pt = O::pt();
  const int mr0 = np < S ? np : S;
  const int mr1 = np > S ? (np - S) : 0;

  // Transpose A[0..np-1][0..K-1] into At0[K][S] (and At1[K][S] if mr1 > 0) using ZA tile 0.
  for (int k0 = 0; k0 < K; k0 += S) {
    const svbool_t pk = O::whilelt(k0, K);
    const int klen = (K - k0) < S ? (K - k0) : S;
    if (mr0 < S) svzero_mask_za(O::ZERO_TILE0);
    for (int r = 0; r < mr0; ++r) O::template ld_hor<0>(r, pk, A + (size_t)r * li + k0);
    for (int c = 0; c < klen; ++c) O::template st_ver<0>(c, pt, At0 + (size_t)(k0 + c) * S);
    if (mr1 > 0) {
      if (mr1 < S) svzero_mask_za(O::ZERO_TILE0);
      for (int r = 0; r < mr1; ++r) O::template ld_hor<0>(r, pk, A + (size_t)(S + r) * li + k0);
      for (int c = 0; c < klen; ++c) O::template st_ver<0>(c, pt, At1 + (size_t)(k0 + c) * S);
    }
  }

  const int nfull = (N / S) * S;
  int cb = 0;
  if (mr1 > 0) {
    for (; cb + 2 * S <= nfull; cb += 2 * S)
      pass<T, ADD, 2, 2, false>(At0, At1, Wp, K, N, bias, row_c, mr0, mr1, cb, pt);
    for (; cb < nfull; cb += S)
      pass<T, ADD, 2, 1, false>(At0, At1, Wp, K, N, bias, row_c, mr0, mr1, cb, pt);
    if (cb < N)
      pass<T, ADD, 2, 1, true>(At0, At1, Wp, K, N, bias, row_c, mr0, mr1, cb, pt);
  } else {
    for (; cb + 4 * S <= nfull; cb += 4 * S)
      pass<T, ADD, 1, 4, false>(At0, At1, Wp, K, N, bias, row_c, mr0, 0, cb, pt);
    for (; cb + 2 * S <= nfull; cb += 2 * S)
      pass<T, ADD, 1, 2, false>(At0, At1, Wp, K, N, bias, row_c, mr0, 0, cb, pt);
    for (; cb < nfull; cb += S)
      pass<T, ADD, 1, 1, false>(At0, At1, Wp, K, N, bias, row_c, mr0, 0, cb, pt);
    if (cb < N)
      pass<T, ADD, 1, 1, true>(At0, At1, Wp, K, N, bias, row_c, mr0, 0, cb, pt);
  }
}

template <typename T>
__arm_locally_streaming __arm_new("za")
static __attribute__((noinline)) void gemm_strided_entry(const T* A, int li, const T* Wp, int K, int N,
                                                         const T* bias, T* C, int lo, int np, T* At0, T* At1) {
  gemm_body<T, false>(A, li, Wp, K, N, bias, StridedC<T>{C, lo}, np, At0, At1);
}

template <typename T>
static __attribute__((noinline)) void gemm_strided(const T* A, int li, const T* Wp, int K, int N,
                                                   const T* bias, T* C, int lo, int np) {
  constexpr int S = Ops<T>::SVL;
  if (K <= MAX_PAIR_K) {
    alignas(64) T At0[MAX_PAIR_K * S];
    alignas(64) T At1[MAX_PAIR_K * S];
    gemm_strided_entry<T>(A, li, Wp, K, N, bias, C, lo, np, At0, At1);
  } else {
    static thread_local std::vector<T> buf;
    if (buf.size() < (size_t)K * 2 * S) buf.resize((size_t)K * 2 * S);
    gemm_strided_entry<T>(A, li, Wp, K, N, bias, C, lo, np, buf.data(), buf.data() + (size_t)K * S);
  }
}

// Paired GEMM (two channels in one streaming entry) for attn.cc Phase 3 (ADD=true, PtrsC) and B2 (ADD=false, StridedC).
template <typename T, bool ADD, typename RowC>
__arm_locally_streaming __arm_new("za")
static __attribute__((noinline)) void gemm_pair_entry(const T* A1, const T* A2, int li, const T* Wp1, const T* Wp2,
                                                      int K, int N, RowC c1, RowC c2, int np) {
  constexpr int S = Ops<T>::SVL;
  alignas(64) T At0[MAX_PAIR_K * S];
  alignas(64) T At1[MAX_PAIR_K * S];
  gemm_body<T, ADD>(A1, li, Wp1, K, N, nullptr, c1, np, At0, At1);
  gemm_body<T, ADD>(A2, li, Wp2, K, N, nullptr, c2, np, At0, At1);
}

// Unified callers' dispatchers: return true if SME2 handled the GEMM, false to fall back to SIMD.
template <typename T>
static inline bool dense_rows(const T* in, int li, const T* Wp, int K, int N, const T* bias, T* out, int lo, int R) {
  if constexpr (enabled<T>) {
    constexpr int S2 = 2 * Ops<T>::SVL, TL = Ops<T>::TAIL;
    if (available<T>() && (N % TL == 0)) {
      for (int a = 0; a < R; a += S2) {
        const int mr = (R - a) < S2 ? (R - a) : S2;
        gemm_strided<T>(in + (size_t)a * li, li, Wp, K, N, bias, out + (size_t)a * lo, lo, mr);
      }
      return true;
    }
  }
  return false;
}

template <typename T, bool ADD, typename RowC>
static inline bool pair_gemm(const T* A1, const T* A2, int li, const T* Wp1, const T* Wp2, int K, int N,
                             RowC c1, RowC c2, int np) {
  if constexpr (enabled<T>) {
    constexpr int S = Ops<T>::SVL;
    if (available<T>() && (N % S == 0) && K <= MAX_PAIR_K && np <= 2 * S) {
      gemm_pair_entry<T, ADD>(A1, A2, li, Wp1, Wp2, K, N, c1, c2, np);
      return true;
    }
  }
  return false;
}

#undef SME2_INLINE

}  // namespace sme2
#else
namespace sme2 {
template <typename T>
constexpr bool enabled = false;
template <typename T>
struct StridedC {
  T* base;
  int lo;
};
template <typename T>
struct PtrsC {
  T* const* rows;
};
template <typename T>
static inline bool dense_rows(const T*, int, const T*, int, int, const T*, T*, int, int) { return false; }
template <typename T, bool ADD, typename RowC>
static inline bool pair_gemm(const T*, const T*, int, const T*, const T*, int, int, RowC, RowC, int) { return false; }
}  // namespace sme2
#endif
