// 3-D real FFTs for pme.cc's fused PME mesh kernel: unnormalized rfftn and irfftn ("forward")
// for power-of-two sides (radix-4 SIMD lanes with 8x8/4x4 shuffle transposes). The passes
// (rfft_last, axis_pass, irfft_last) stay split so pme.cc fuses k-space products inside axis-0.
// threads 1: no parallel region at all (a smaller team than the other kernels' makes the OpenMP
// runtime end its other threads and start them again after).
#pragma once
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <vector>

#include "omp_shim.h"
#include "pin.h"

template <typename T> struct FV;
template <> struct FV<float> { typedef float v __attribute__((vector_size(32))); static constexpr int W = 8; };
template <> struct FV<double> { typedef double v __attribute__((vector_size(32))); static constexpr int W = 4; };

// twiddles of a length-n transform: exp(-2 pi i k / n), k < n / 2 (double, then T)
template <typename T>
struct Tw {
  std::vector<T> re, im;
  explicit Tw(int n) : re(n / 2 > 0 ? n / 2 : 1), im(n / 2 > 0 ? n / 2 : 1) {
    for (int k = 0; k < n / 2; ++k) {
      const double a = -2.0 * M_PI * k / n;
      re[k] = (T)std::cos(a); im[k] = (T)std::sin(a);
    }
  }
};

struct alignas(cpupin::CACHE_LINE) FftCur { std::atomic<int> v{0}; };
struct Team {
  int t, k;
  cpupin::Barrier* bar;
  FftCur* cur = nullptr;                  // [passes][k] (null: the static split)
  const int* pkg = nullptr;               // each thread's socket (null: one)
  int pass = 0;
  template <typename Get, typename Body>
  void run(int count, int step, Get get, Body body) {
    if (t >= k) return;
    const int nb = (count + step - 1) / step;
    if (cur) {
      FftCur* c = cur + (size_t)pass * k;
      ++pass;
      cpupin::steal_order(t, k, pkg, [&](int u) {
        int b0, b1;
        cpupin::split(nb, u, k, b0, b1);
        if (b0 >= b1) return;
        std::atomic<int>& v = c[u].v;
        if (u != t && v.load(std::memory_order_relaxed) >= b1 - b0) return;
        for (;;) {
          const int b = b0 + v.fetch_add(1, std::memory_order_relaxed);
          if (b >= b1) break;
          body(get(), b * step);
        }
      });
    } else {
      int b0, b1;
      cpupin::split(nb, t, k, b0, b1);
      if (b0 < b1) {
        auto& s = get();
        for (int b = b0; b < b1; ++b) body(s, b * step);
      }
    }
    bar->wait(k);
  }
};

// W lines' radix-4 (with 1 leading radix-2 stage for odd log2(n)) complex FFTs of length n
// (power of two) at once, in place; inverse: conjugate twiddles, unnormalized. Halves passes
// over re/im and cuts complex twiddle muls by 25% vs pure radix-2.
template <typename T>
static void fft_lanes(typename FV<T>::v* re, typename FV<T>::v* im, int n, const Tw<T>& w, bool inverse) {
  using V = typename FV<T>::v;
  if (n <= 1) return;
  for (int i = 1, j = 0; i < n; ++i) {
    int bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { std::swap(re[i], re[j]); std::swap(im[i], im[j]); }
  }
  const T sgn = inverse ? T(-1) : T(1);
  auto r4_bfly = [&](int j0, int q_, V b0r, V b0i, V b1r, V b1i, V b2r, V b2i, V b3r, V b3i) {
    const V p0r = b0r + b1r, p0i = b0i + b1i, p1r = b0r - b1r, p1i = b0i - b1i;
    const V p2r = b2r + b3r, p2i = b2i + b3i, p3r = b2r - b3r, p3i = b2i - b3i;
    re[j0]          = p0r + p2r;       im[j0]          = p0i + p2i;
    re[j0 + 2 * q_] = p0r - p2r;       im[j0 + 2 * q_] = p0i - p2i;
    re[j0 + q_]     = p1r + sgn * p3i; im[j0 + q_]     = p1i - sgn * p3r;
    re[j0 + 3 * q_] = p1r - sgn * p3i; im[j0 + 3 * q_] = p1i + sgn * p3r;
  };
  int q = 1;
  if (__builtin_ctz((unsigned)n) & 1) {
    for (int s = 0; s < n; s += 2) {
      const V ar = re[s], ai = im[s], br = re[s + 1], bi = im[s + 1];
      re[s] = ar + br; im[s] = ai + bi;
      re[s + 1] = ar - br; im[s + 1] = ai - bi;
    }
    q = 2;
  }
  const int half_n = n >> 1;
  for (; 4 * q <= n; q <<= 2) {
    const int len = 4 * q, step2 = n / len, step1 = 2 * step2;
    for (int s = 0; s < n; s += len)
      r4_bfly(s, q, re[s], im[s], re[s + q], im[s + q], re[s + 2 * q], im[s + 2 * q], re[s + 3 * q], im[s + 3 * q]);
    for (int k = 1; k < q; ++k) {
      const int i1 = k * step1, i2 = k * step2, i3 = 3 * k * step2;
      const T w1r = w.re[i1], w1i = sgn * w.im[i1], w2r = w.re[i2], w2i = sgn * w.im[i2];
      const T w3r = i3 < half_n ? w.re[i3] : -w.re[i3 - half_n];
      const T w3i = i3 < half_n ? sgn * w.im[i3] : -sgn * w.im[i3 - half_n];
      for (int s = 0; s < n; s += len) {
        const int j0 = s + k, j1 = j0 + q, j2 = j0 + 2 * q, j3 = j0 + 3 * q;
        r4_bfly(j0, q, re[j0], im[j0],
                re[j1] * w1r - im[j1] * w1i, re[j1] * w1i + im[j1] * w1r,
                re[j2] * w2r - im[j2] * w2i, re[j2] * w2i + im[j2] * w2r,
                re[j3] * w3r - im[j3] * w3i, re[j3] * w3i + im[j3] * w3r);
      }
    }
  }
}

// a block's re/im scratch: two arrays of at least n vectors, the calling thread's own (kept)
template <typename T>
struct Lanes {
  cpupin::tvector<typename FV<T>::v> re, im;
};
template <typename T>
static inline Lanes<T>& lanes(int n) {
  static thread_local Lanes<T> s;
  if ((int)s.re.size() < n) { s.re.resize(n); s.im.resize(n); }
  return s;
}

// W complex values at p (contiguous) as their real and imaginary parts in W lanes, and back
// (two vector loads or stores and two shuffles, not 2 W scalar moves)
#if defined(__clang__)
#define FFT_SHUF(I, a, b, ...) __builtin_shufflevector(a, b, __VA_ARGS__)
#else
#define FFT_SHUF(I, a, b, ...) __builtin_shuffle(a, b, I{__VA_ARGS__})
#endif
template <typename T> struct Deint;
template <> struct Deint<float> {
  typedef FV<float>::v V;
  typedef int I __attribute__((vector_size(32)));
  static inline void load_t(const float* p, V& re, V& im) {
    V a, b;
    std::memcpy(&a, p, sizeof(V));
    std::memcpy(&b, p + 8, sizeof(V));
    re = FFT_SHUF(I, a, b, 0, 2, 4, 6, 8, 10, 12, 14);
    im = FFT_SHUF(I, a, b, 1, 3, 5, 7, 9, 11, 13, 15);
  }
  static inline void store_t(float* p, const V& re, const V& im) {
    const V a = FFT_SHUF(I, re, im, 0, 8, 1, 9, 2, 10, 3, 11), b = FFT_SHUF(I, re, im, 4, 12, 5, 13, 6, 14, 7, 15);
    std::memcpy(p, &a, sizeof(V));
    std::memcpy(p + 8, &b, sizeof(V));
  }
  static inline void load(const std::complex<float>* p, V& re, V& im) {
    V a, b;
    std::memcpy(&a, p, sizeof(V));
    std::memcpy(&b, p + 4, sizeof(V));
    re = FFT_SHUF(I, a, b, 0, 2, 4, 6, 8, 10, 12, 14);
    im = FFT_SHUF(I, a, b, 1, 3, 5, 7, 9, 11, 13, 15);
  }
  static inline void store(std::complex<float>* p, const V& re, const V& im) {
    const V a = FFT_SHUF(I, re, im, 0, 8, 1, 9, 2, 10, 3, 11), b = FFT_SHUF(I, re, im, 4, 12, 5, 13, 6, 14, 7, 15);
    std::memcpy(static_cast<void*>(p), &a, sizeof(V));
    std::memcpy(static_cast<void*>(p + 4), &b, sizeof(V));
  }
  static inline V rev(const V& x) { return FFT_SHUF(I, x, x, 7, 6, 5, 4, 3, 2, 1, 0); }
  static inline void transpose(V r[8]) {
    const V t0 = FFT_SHUF(I, r[0], r[1], 0, 8, 1, 9, 4, 12, 5, 13);
    const V t1 = FFT_SHUF(I, r[0], r[1], 2, 10, 3, 11, 6, 14, 7, 15);
    const V t2 = FFT_SHUF(I, r[2], r[3], 0, 8, 1, 9, 4, 12, 5, 13);
    const V t3 = FFT_SHUF(I, r[2], r[3], 2, 10, 3, 11, 6, 14, 7, 15);
    const V t4 = FFT_SHUF(I, r[4], r[5], 0, 8, 1, 9, 4, 12, 5, 13);
    const V t5 = FFT_SHUF(I, r[4], r[5], 2, 10, 3, 11, 6, 14, 7, 15);
    const V t6 = FFT_SHUF(I, r[6], r[7], 0, 8, 1, 9, 4, 12, 5, 13);
    const V t7 = FFT_SHUF(I, r[6], r[7], 2, 10, 3, 11, 6, 14, 7, 15);
    const V s0 = FFT_SHUF(I, t0, t2, 0, 1, 8, 9, 4, 5, 12, 13);
    const V s1 = FFT_SHUF(I, t0, t2, 2, 3, 10, 11, 6, 7, 14, 15);
    const V s2 = FFT_SHUF(I, t1, t3, 0, 1, 8, 9, 4, 5, 12, 13);
    const V s3 = FFT_SHUF(I, t1, t3, 2, 3, 10, 11, 6, 7, 14, 15);
    const V s4 = FFT_SHUF(I, t4, t6, 0, 1, 8, 9, 4, 5, 12, 13);
    const V s5 = FFT_SHUF(I, t4, t6, 2, 3, 10, 11, 6, 7, 14, 15);
    const V s6 = FFT_SHUF(I, t5, t7, 0, 1, 8, 9, 4, 5, 12, 13);
    const V s7 = FFT_SHUF(I, t5, t7, 2, 3, 10, 11, 6, 7, 14, 15);
    r[0] = FFT_SHUF(I, s0, s4, 0, 1, 2, 3, 8, 9, 10, 11);
    r[1] = FFT_SHUF(I, s1, s5, 0, 1, 2, 3, 8, 9, 10, 11);
    r[2] = FFT_SHUF(I, s2, s6, 0, 1, 2, 3, 8, 9, 10, 11);
    r[3] = FFT_SHUF(I, s3, s7, 0, 1, 2, 3, 8, 9, 10, 11);
    r[4] = FFT_SHUF(I, s0, s4, 4, 5, 6, 7, 12, 13, 14, 15);
    r[5] = FFT_SHUF(I, s1, s5, 4, 5, 6, 7, 12, 13, 14, 15);
    r[6] = FFT_SHUF(I, s2, s6, 4, 5, 6, 7, 12, 13, 14, 15);
    r[7] = FFT_SHUF(I, s3, s7, 4, 5, 6, 7, 12, 13, 14, 15);
  }
};
template <> struct Deint<double> {
  typedef FV<double>::v V;
  typedef long long I __attribute__((vector_size(32)));
  static inline void load_t(const double* p, V& re, V& im) {
    V a, b;
    std::memcpy(&a, p, sizeof(V));
    std::memcpy(&b, p + 4, sizeof(V));
    re = FFT_SHUF(I, a, b, 0, 2, 4, 6);
    im = FFT_SHUF(I, a, b, 1, 3, 5, 7);
  }
  static inline void store_t(double* p, const V& re, const V& im) {
    const V a = FFT_SHUF(I, re, im, 0, 4, 1, 5), b = FFT_SHUF(I, re, im, 2, 6, 3, 7);
    std::memcpy(p, &a, sizeof(V));
    std::memcpy(p + 4, &b, sizeof(V));
  }
  static inline void load(const std::complex<double>* p, V& re, V& im) {
    V a, b;
    std::memcpy(&a, p, sizeof(V));
    std::memcpy(&b, p + 2, sizeof(V));
    re = FFT_SHUF(I, a, b, 0, 2, 4, 6);
    im = FFT_SHUF(I, a, b, 1, 3, 5, 7);
  }
  static inline void store(std::complex<double>* p, const V& re, const V& im) {
    const V a = FFT_SHUF(I, re, im, 0, 4, 1, 5), b = FFT_SHUF(I, re, im, 2, 6, 3, 7);
    std::memcpy(static_cast<void*>(p), &a, sizeof(V));
    std::memcpy(static_cast<void*>(p + 2), &b, sizeof(V));
  }
  static inline V rev(const V& x) { return FFT_SHUF(I, x, x, 3, 2, 1, 0); }
  static inline void transpose(V r[4]) {
    const V t0 = FFT_SHUF(I, r[0], r[1], 0, 4, 2, 6);
    const V t1 = FFT_SHUF(I, r[0], r[1], 1, 5, 3, 7);
    const V t2 = FFT_SHUF(I, r[2], r[3], 0, 4, 2, 6);
    const V t3 = FFT_SHUF(I, r[2], r[3], 1, 5, 3, 7);
    r[0] = FFT_SHUF(I, t0, t2, 0, 1, 4, 5);
    r[1] = FFT_SHUF(I, t1, t3, 0, 1, 4, 5);
    r[2] = FFT_SHUF(I, t0, t2, 2, 3, 6, 7);
    r[3] = FFT_SHUF(I, t1, t3, 2, 3, 6, 7);
  }
};

// the blocks [lo, hi) of a pass on the calling thread, no barrier: one plane's lines of a pass, in
// a Team's task (pme.cc: a plane's last-axis transforms and then its axis-1 ones, one task)
struct Range {
  int lo, hi;
  template <typename Get, typename Body>
  void run(int count, int step, Get get, Body body) const {
    const int e = hi < count ? hi : count;
    if (lo >= e) return;
    auto& s = get();
    for (int c = lo; c < e; c += step) body(s, c);
  }
};

// W lines of length n at stride `stride` from starts base[0..nl) into re/im (lanes past nl: the
// first line again) and back; W lines with consecutive starts (a block of lines next to each
// other, the axis passes' blocks) through Deint
template <typename T>
static inline void lines_load(const std::complex<T>* data, const size_t* base, int nl, int n, size_t stride,
                              typename FV<T>::v* re, typename FV<T>::v* im) {
  constexpr int W = FV<T>::W;
  if (nl == W && base[W - 1] == base[0] + (W - 1)) {
    const std::complex<T>* p = data + base[0];
    for (int k = 0; k < n; ++k) Deint<T>::load(p + k * stride, re[k], im[k]);
    return;
  }
  for (int k = 0; k < n; ++k)
    for (int l = 0; l < W; ++l) {
      const std::complex<T> v = data[base[l < nl ? l : 0] + k * stride];
      re[k][l] = v.real(); im[k][l] = v.imag();
    }
}
template <typename T>
static inline void lines_store(std::complex<T>* data, const size_t* base, int nl, int n, size_t stride,
                               const typename FV<T>::v* re, const typename FV<T>::v* im) {
  constexpr int W = FV<T>::W;
  if (nl == W && base[W - 1] == base[0] + (W - 1)) {
    std::complex<T>* p = data + base[0];
    for (int k = 0; k < n; ++k) Deint<T>::store(p + k * stride, re[k], im[k]);
    return;
  }
  for (int k = 0; k < n; ++k)
    for (int l = 0; l < nl; ++l) data[base[l] + k * stride] = std::complex<T>(re[k][l], im[k][l]);
}

// a pass over one axis of a complex mesh: lines of length n at stride `stride`, the lines'
// starts `first(c)` for c < count, W consecutive lines (contiguous starts) a block
template <typename T, typename First, typename Ex>
static void axis_pass(std::complex<T>* data, int n, size_t stride, int count, First first, const Tw<T>& w,
                      bool inverse, Ex&& ex) {
  constexpr int W = FV<T>::W;
  ex.run(count, W, [&]() -> Lanes<T>& { return lanes<T>(n); }, [&](Lanes<T>& s, int c0) {
    const int nl = count - c0 < W ? count - c0 : W;
    size_t base[W];
    for (int l = 0; l < W; ++l) base[l] = first(c0 + (l < nl ? l : 0));
    lines_load<T>(data, base, nl, n, stride, s.re.data(), s.im.data());
    fft_lanes<T>(s.re.data(), s.im.data(), n, w, inverse);
    lines_store<T>(data, base, nl, n, stride, s.re.data(), s.im.data());
  });
}

// the last axis: W real lines a block, through half-length complex FFTs (in [n0 n1][n2] ->
// out [n0 n1][ms], ms >= n2 / 2 + 1 (default: that), the row's values past n2 / 2 zeros)
template <typename T, typename Ex>
static void rfft_last(const T* in, std::complex<T>* out, int n0, int n1, int n2, Ex&& ex, const Tw<T>& wh,
                      const Tw<T>& wn, int ms = 0) {
  using V = typename FV<T>::v;
  constexpr int W = FV<T>::W;
  const int h2 = n2 / 2, m2 = h2 + 1, lines = n0 * n1;
  if (ms < m2) ms = m2;
  ex.run(lines, W, [&]() -> Lanes<T>& { return lanes<T>(h2); }, [&](Lanes<T>& s, int l0) {
    V* zr = s.re.data();
    V* zi = s.im.data();
    const int nl = lines - l0 < W ? lines - l0 : W;
    if (nl == W && h2 >= W) {
      // Vectorized WxW register transpose load: contiguous 64-byte reads per line
      for (int k0 = 0; k0 < h2; k0 += W) {
        V ev[W], od[W];
        for (int l = 0; l < W; ++l) Deint<T>::load_t(in + (size_t)(l0 + l) * n2 + 2 * k0, ev[l], od[l]);
        Deint<T>::transpose(ev);
        Deint<T>::transpose(od);
        for (int j = 0; j < W; ++j) { zr[k0 + j] = ev[j]; zi[k0 + j] = od[j]; }
      }
      fft_lanes<T>(zr, zi, h2, wh, false);
      // Vectorized WxW register transpose store: contiguous 64-byte writes per line
      for (int k0 = 0; k0 < h2; k0 += W) {
        V xr[W], xi[W];
        for (int j = 0; j < W; ++j) {
          const int k = k0 + j;
          const int b = k == 0 ? 0 : h2 - k;
          const V er = (zr[k] + zr[b]) * T(0.5), ei = (zi[k] - zi[b]) * T(0.5);
          const V orr = (zi[k] + zi[b]) * T(0.5), oi = (zr[b] - zr[k]) * T(0.5);
          const T cr = wn.re[k], ci = wn.im[k];
          xr[j] = er + orr * cr - oi * ci;
          xi[j] = ei + orr * ci + oi * cr;
        }
        Deint<T>::transpose(xr);
        Deint<T>::transpose(xi);
        for (int l = 0; l < W; ++l) Deint<T>::store(out + (size_t)(l0 + l) * ms + k0, xr[l], xi[l]);
      }
      // Nyquist bin k = h2 and zero padding [m2, ms)
      const V xnyq = zr[0] - zi[0];
      for (int l = 0; l < W; ++l) {
        std::complex<T>* row = out + (size_t)(l0 + l) * ms;
        row[h2] = std::complex<T>(xnyq[l], T(0));
        for (int k = m2; k < ms; ++k) row[k] = std::complex<T>(T(0), T(0));
      }
      return;
    }
    for (int k = 0; k < h2; ++k)
      for (int l = 0; l < W; ++l) {
        const T* x = in + (size_t)(l0 + (l < nl ? l : 0)) * n2;
        zr[k][l] = x[2 * k]; zi[k][l] = x[2 * k + 1];
      }
    fft_lanes<T>(zr, zi, h2, wh, false);
    for (int k = 0; k <= h2; ++k) {
      const int a = k % h2, b = (h2 - k) % h2;
      const V er = (zr[a] + zr[b]) * T(0.5), ei = (zi[a] - zi[b]) * T(0.5);
      const V orr = (zi[a] + zi[b]) * T(0.5), oi = (zr[b] - zr[a]) * T(0.5);
      const T cr = k < h2 ? wn.re[k] : T(-1), ci = k < h2 ? wn.im[k] : T(0);
      const V xr = er + orr * cr - oi * ci, xi = ei + orr * ci + oi * cr;
      for (int l = 0; l < nl; ++l) out[(size_t)(l0 + l) * ms + k] = std::complex<T>(xr[l], xi[l]);
    }
    for (int l = 0; l < nl; ++l)
      for (int k = m2; k < ms; ++k) out[(size_t)(l0 + l) * ms + k] = std::complex<T>(T(0), T(0));
  });
}

// the last axis back: the half spectrum (rows of ms >= n2 / 2 + 1, default that) to real lines
// (x even + i x odd from one complex FFT)
template <typename T, typename Ex>
static void irfft_last(const std::complex<T>* in, T* out, int n0, int n1, int n2, Ex&& ex, const Tw<T>& wh,
                       const Tw<T>& wn, int ms = 0) {
  using V = typename FV<T>::v;
  constexpr int W = FV<T>::W;
  const int h2 = n2 / 2, m2 = h2 + 1, lines = n0 * n1;
  if (ms < m2) ms = m2;
  ex.run(lines, W, [&]() -> Lanes<T>& { return lanes<T>(h2); }, [&](Lanes<T>& s, int l0) {
    V* zr = s.re.data();
    V* zi = s.im.data();
    const int nl = lines - l0 < W ? lines - l0 : W;
    if (nl == W && h2 >= W) {
      // Vectorized WxW register transpose load + lane-reversed conjugate load
      for (int k0 = 0; k0 < h2; k0 += W) {
        V ar[W], ai[W], br[W], bi[W];
        const int b0 = h2 - k0 - W + 1;
        for (int l = 0; l < W; ++l) {
          const std::complex<T>* X = in + (size_t)(l0 + l) * ms;
          Deint<T>::load(X + k0, ar[l], ai[l]);
          V tr, ti;
          Deint<T>::load(X + b0, tr, ti);
          br[l] = Deint<T>::rev(tr);
          bi[l] = -Deint<T>::rev(ti);
        }
        Deint<T>::transpose(ar);
        Deint<T>::transpose(ai);
        Deint<T>::transpose(br);
        Deint<T>::transpose(bi);
        for (int j = 0; j < W; ++j) {
          const int k = k0 + j;
          const V er = ar[j] + br[j], ei = ai[j] + bi[j], dr = ar[j] - br[j], di = ai[j] - bi[j];
          const T cr = wn.re[k], ci = -wn.im[k];
          const V orr = dr * cr - di * ci, oi = dr * ci + di * cr;
          zr[k] = er - oi; zi[k] = ei + orr;
        }
      }
      fft_lanes<T>(zr, zi, h2, wh, true);
      // Vectorized WxW register transpose store: contiguous 64-byte writes per line
      for (int k0 = 0; k0 < h2; k0 += W) {
        V ev[W], od[W];
        for (int j = 0; j < W; ++j) { ev[j] = zr[k0 + j]; od[j] = zi[k0 + j]; }
        Deint<T>::transpose(ev);
        Deint<T>::transpose(od);
        for (int l = 0; l < W; ++l) Deint<T>::store_t(out + (size_t)(l0 + l) * n2 + 2 * k0, ev[l], od[l]);
      }
      return;
    }
    for (int k = 0; k < h2; ++k) {
      V ar, ai, br, bi;
      for (int l = 0; l < W; ++l) {
        const std::complex<T>* X = in + (size_t)(l0 + (l < nl ? l : 0)) * ms;
        ar[l] = X[k].real(); ai[l] = X[k].imag(); br[l] = X[h2 - k].real(); bi[l] = -X[h2 - k].imag();
      }
      const V er = ar + br, ei = ai + bi, dr = ar - br, di = ai - bi;
      const T cr = wn.re[k], ci = -wn.im[k];
      const V orr = dr * cr - di * ci, oi = dr * ci + di * cr;
      zr[k] = er - oi; zi[k] = ei + orr;
    }
    fft_lanes<T>(zr, zi, h2, wh, true);
    for (int k = 0; k < h2; ++k)
      for (int l = 0; l < nl; ++l) {
        T* x = out + (size_t)(l0 + l) * n2;
        x[2 * k] = zr[k][l]; x[2 * k + 1] = zi[k][l];
      }
  });
}

// axis 1's lines: (i0, k2), stride m2; axis 0's: (i1, k2), stride n1 m2
static inline size_t axis1_first(int c, int n1, int m2) { return (size_t)(c / m2) * n1 * m2 + c % m2; }
