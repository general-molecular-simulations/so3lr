// The PME meshes' 3-D real FFTs (fft.cc's, and pme.cc's whole-mesh kernel's): rfftn
// (unnormalized) and irfftn with norm "forward" (unnormalized inverse) of meshes whose sides
// are powers of two (jaxpme's). Radix-2 complex FFTs along each axis, W lines at a time in
// vector lanes (real and imaginary parts apart), OpenMP over the blocks of lines; the last
// axis's real transform through a half-length complex one. The passes apart (rfft_last,
// axis_pass, irfft_last), so that pme.cc can do its k-space product inside the axis-0 pass.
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

// body(scratch, i) for i = 0, step, 2 step, ... < count: on this thread (threads 1: no region), or
// OpenMP's static schedule over a pinned team, each thread with its own scratch (get(): a
// reference to the thread's own, thread_local: no malloc in the region, where the threads would
// queue on the one malloc arena)
template <typename Get, typename Body>
static inline void fft_for(int threads, int count, int step, Get get, Body body) {
  if (threads <= 1) {
    auto& s = get();
    for (int i = 0; i < count; i += step) body(s, i);
    return;
  }
  const cpupin::Plan& pins = cpupin::plan(threads);
#pragma omp parallel num_threads(threads)
  {
    cpupin::pin(pins);
    auto& s = get();
#pragma omp for schedule(static)
    for (int i = 0; i < count; i += step) body(s, i);
  }
}

// Who runs a pass's blocks: Pool, a parallel region of its own per pass (fft_for); Team, inside
// the caller's region, its first k threads (thread t of the region: t < k takes a static
// contiguous share of the blocks, as OpenMP's static schedule would), then their barrier. The
// lines are transformed independently: the same results either way, on any number of threads.
struct Pool {
  int threads;
  template <typename Get, typename Body>
  void run(int count, int step, Get get, Body body) const { fft_for(threads, count, step, get, body); }
};
// With cursors (cur: a pass's k claim cursors after the last's, each thread's Team counting its
// passes), a thread takes its own share's blocks one at a time, then what is left of the others'
// (cpupin::steal_order: its socket's first), as pin.h's Steal. With the static split the slowest
// thread's share of every pass was 1.6-1.8x the mean (12k water, the 128^3 mesh on 32 cores) and
// held the team at the pass's barrier. Both meshes, steal vs -DNO_FFT_STEAL: 2.14-2.18 vs
// 2.22-2.92 ms on 16 cores, 1.51-1.58 vs 1.64-1.84
// on 32, 1.38-1.50 vs 1.43-1.52 on 32 + 32. A block's lines are the same bits whoever transforms
// them. -DNO_FFT_STEAL: the static split.
struct alignas(64) FftCur { std::atomic<int> v{0}; };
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
#ifndef NO_FFT_STEAL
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
    } else
#endif
    {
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

// W lines' radix-2 complex FFTs of length n (power of two) at once, in place; inverse:
// conjugate twiddles, unnormalized
template <typename T>
static void fft_lanes(typename FV<T>::v* re, typename FV<T>::v* im, int n, const Tw<T>& w, bool inverse) {
  for (int i = 1, j = 0; i < n; ++i) {
    int bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { std::swap(re[i], re[j]); std::swap(im[i], im[j]); }
  }
  const T sgn = inverse ? T(-1) : T(1);
  for (int len = 2; len <= n; len <<= 1) {
    const int half = len >> 1, step = n / len;
    for (int s = 0; s < n; s += len)
      for (int k = 0; k < half; ++k) {
        const T tr = w.re[k * step], ti = sgn * w.im[k * step];
        const auto vr = re[s + k + half] * tr - im[s + k + half] * ti;
        const auto vi = re[s + k + half] * ti + im[s + k + half] * tr;
        const auto ur = re[s + k], ui = im[s + k];
        re[s + k] = ur + vr; im[s + k] = ui + vi;
        re[s + k + half] = ur - vr; im[s + k + half] = ui - vi;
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
};
template <> struct Deint<double> {
  typedef FV<double>::v V;
  typedef long long I __attribute__((vector_size(32)));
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
    for (int k = 0; k < h2; ++k)
      for (int l = 0; l < W; ++l) {
        const T* x = in + (size_t)(l0 + (l < nl ? l : 0)) * n2;
        zr[k][l] = x[2 * k]; zi[k][l] = x[2 * k + 1];
      }
    fft_lanes<T>(zr, zi, h2, wh, false);
    for (int k = 0; k <= h2; ++k) {
      const int a = k % h2, b = (h2 - k) % h2;
      // E = (Z[k] + conj Z[-k]) / 2, O = (Z[k] - conj Z[-k]) / 2i, X = E + w^k O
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
    for (int k = 0; k < h2; ++k) {
      V ar, ai, br, bi;
      for (int l = 0; l < W; ++l) {
        const std::complex<T>* X = in + (size_t)(l0 + (l < nl ? l : 0)) * ms;
        ar[l] = X[k].real(); ai[l] = X[k].imag(); br[l] = X[h2 - k].real(); bi[l] = -X[h2 - k].imag();
      }
      // 2E = a + conj(X[h2-k]), 2O = (a - conj(X[h2-k])) w^-k, z = 2E + i 2O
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

template <typename T>
static void rfft3(const T* in, std::complex<T>* out, int n0, int n1, int n2, int threads) {
  const int m2 = n2 / 2 + 1;
  const Tw<T> w1(n1), w0(n0), wh(n2 / 2), wn(n2);
  const Pool ex{threads};
  rfft_last<T>(in, out, n0, n1, n2, ex, wh, wn);
  axis_pass<T>(out, n1, (size_t)m2, n0 * m2, [&](int c) { return axis1_first(c, n1, m2); }, w1, false, ex);
  axis_pass<T>(out, n0, (size_t)n1 * m2, n1 * m2, [&](int c) { return (size_t)c; }, w0, false, ex);
}

// irfftn of `in` (kept: a copy is transformed)
template <typename T>
static void irfft3(const std::complex<T>* in, T* out, int n0, int n1, int n2, int threads) {
  const int m2 = n2 / 2 + 1;
  const Tw<T> w1(n1), w0(n0), wh(n2 / 2), wn(n2);
  const Pool ex{threads};
  std::vector<std::complex<T>> tmp((size_t)n0 * n1 * m2);
  std::memcpy(tmp.data(), in, sizeof(std::complex<T>) * tmp.size());
  axis_pass<T>(tmp.data(), n0, (size_t)n1 * m2, n1 * m2, [&](int c) { return (size_t)c; }, w0, true, ex);
  axis_pass<T>(tmp.data(), n1, (size_t)m2, n0 * m2, [&](int c) { return axis1_first(c, n1, m2); }, w1, true, ex);
  irfft_last<T>(tmp.data(), out, n0, n1, n2, ex, wh, wn);
}
