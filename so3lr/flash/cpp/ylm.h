// The real spherical harmonics of so3lr (engine._ylm_components), degrees 1-4 (24 components),
// and their vector-Jacobian products, for the CPU engine's kernels (attn.cc, terms.cc).
#pragma once
#include <cmath>

template <typename T>
struct YC {
  T c1, a2, b2, c2, d0, d1, d2, d3, d5, e0, e1, e2, e3, e4, e6, e8;
  YC() {
    const double pi = M_PI;
    c1 = (T)std::sqrt(3.0 / (4.0 * pi)); a2 = (T)(0.5 * std::sqrt(15.0 / pi));
    b2 = (T)(0.25 * std::sqrt(5.0 / pi)); c2 = (T)(0.25 * std::sqrt(15.0 / pi));
    d0 = (T)(0.25 * std::sqrt(35.0 / (2.0 * pi))); d1 = (T)(0.5 * std::sqrt(105.0 / pi));
    d2 = (T)(0.25 * std::sqrt(21.0 / (2.0 * pi))); d3 = (T)(0.25 * std::sqrt(7.0 / pi));
    d5 = (T)(0.25 * std::sqrt(105.0 / pi)); e0 = (T)(0.75 * std::sqrt(35.0 / pi));
    e1 = (T)(0.75 * std::sqrt(35.0 / (2.0 * pi))); e2 = (T)(0.75 * std::sqrt(5.0 / pi));
    e3 = (T)(0.75 * std::sqrt(5.0 / (2.0 * pi))); e4 = (T)(3.0 / 16.0 * std::sqrt(1.0 / pi));
    e6 = (T)(0.375 * std::sqrt(5.0 / pi)); e8 = (T)(3.0 / 16.0 * std::sqrt(35.0 / pi));
  }
};

// Shared scalar/vector evaluation of all 24 real spherical harmonics (degrees 1-4).
template <typename Val, typename T, typename Put>
static inline void ylm_eval(const YC<T>& k, Val x, Val y, Val z, Put&& put) {
  const Val xx = x * x, yy = y * y, zz = z * z, zzz = zz * z;
  const Val xy = x * y, xz = x * z, yz = y * z;
  const Val x2my2 = xx - yy, t3x2my2 = T(3) * xx - yy, x2m3y2 = xx - T(3) * yy;
  const Val z5 = T(5) * zz - T(1), z7 = T(7) * zz - T(1), z7z3 = T(7) * zzz - T(3) * z;
  put(0, k.c1 * y);
  put(1, k.c1 * z);
  put(2, k.c1 * x);
  put(3, k.a2 * xy);
  put(4, k.a2 * yz);
  put(5, k.b2 * (T(3) * zz - T(1)));
  put(6, k.a2 * xz);
  put(7, k.c2 * x2my2);
  put(8, k.d0 * y * t3x2my2);
  put(9, k.d1 * xy * z);
  put(10, k.d2 * y * z5);
  put(11, k.d3 * (T(5) * zzz - T(3) * z));
  put(12, k.d2 * x * z5);
  put(13, k.d5 * x2my2 * z);
  put(14, k.d0 * x * x2m3y2);
  put(15, k.e0 * xy * x2my2);
  put(16, k.e1 * y * t3x2my2 * z);
  put(17, k.e2 * xy * z7);
  put(18, k.e3 * y * z7z3);
  put(19, k.e4 * (T(35) * zz * zz - T(30) * zz + T(3)));
  put(20, k.e3 * x * z7z3);
  put(21, k.e6 * x2my2 * z7);
  put(22, k.e1 * x * x2m3y2 * z);
  put(23, k.e8 * (xx * x2m3y2 - yy * t3x2my2));
}

// Shared scalar/vector VJP of all 24 real spherical harmonics.
template <typename Val, typename T, typename Get>
static inline void ylm_vjp_eval(const YC<T>& k, Val x, Val y, Val z, Get&& g, Val& gx, Val& gy, Val& gz) {
  const Val xx = x * x, yy = y * y, zz = z * z, zzz = zz * z;
  const Val xy = x * y, xz = x * z, yz = y * z, xyz = xy * z;
  const Val x2my2 = xx - yy, t3x2my2 = T(3) * xx - T(3) * yy;
  const Val t3x2y = T(3) * xx * y - yy * y, x3m3xy2 = xx * x - T(3) * x * yy;
  const Val z5 = T(5) * zz - T(1), z7 = T(7) * zz - T(1);
  const Val z7z3 = T(7) * zzz - T(3) * z, z21m3 = T(21) * zz - T(3);
  Val ax = g(2) * k.c1, ay = g(0) * k.c1, az = g(1) * k.c1;
  { const Val c = g(3) * k.a2; ax += c * y; ay += c * x; }
  { const Val c = g(4) * k.a2; ay += c * z; az += c * y; }
  az += g(5) * (T(6) * k.b2) * z;
  { const Val c = g(6) * k.a2; ax += c * z; az += c * x; }
  { const Val c = g(7) * (T(2) * k.c2); ax += c * x; ay -= c * y; }
  { const Val c = g(8) * k.d0; ax += c * (T(6) * xy); ay += c * t3x2my2; }
  { const Val c = g(9) * k.d1; ax += c * yz; ay += c * xz; az += c * xy; }
  { const Val c = g(10) * k.d2; ay += c * z5; az += c * (T(10) * yz); }
  az += g(11) * k.d3 * (T(15) * zz - T(3));
  { const Val c = g(12) * k.d2; ax += c * z5; az += c * (T(10) * xz); }
  { const Val c = g(13) * k.d5; ax += c * (T(2) * xz); ay -= c * (T(2) * yz); az += c * x2my2; }
  { const Val c = g(14) * k.d0; ax += c * t3x2my2; ay -= c * (T(6) * xy); }
  { const Val c = g(15) * k.e0; ax += c * t3x2y; ay += c * x3m3xy2; }
  { const Val c = g(16) * k.e1; ax += c * (T(6) * xyz); ay += c * (t3x2my2 * z); az += c * t3x2y; }
  { const Val c = g(17) * k.e2; ax += c * (y * z7); ay += c * (x * z7); az += c * (T(14) * xyz); }
  { const Val c = g(18) * k.e3; ay += c * z7z3; az += c * (y * z21m3); }
  az += g(19) * k.e4 * (T(140) * zzz - T(60) * z);
  { const Val c = g(20) * k.e3; ax += c * z7z3; az += c * (x * z21m3); }
  { const Val c = g(21) * k.e6; const Val c2 = c * T(2); ax += c2 * (x * z7); ay -= c2 * (y * z7); az += c * (T(14) * z * x2my2); }
  { const Val c = g(22) * k.e1; ax += c * (t3x2my2 * z); ay -= c * (T(6) * xyz); az += c * x3m3xy2; }
  { const Val c = g(23) * (T(4) * k.e8); ax += c * x3m3xy2; ay -= c * t3x2y; }
  gx = ax; gy = ay; gz = az;
}

// structure-of-arrays variants: component c at [c * ld]
template <typename T>
static inline void ylm_s(const YC<T>& k, T x, T y, T z, T* Y, int ld) {
  ylm_eval<T>(k, x, y, z, [&](int c, T v) { Y[c * ld] = v; });
}

template <typename T>
static inline void ylm_vjp_s(const YC<T>& k, T x, T y, T z, const T* g, int ld, T& gx, T& gy, T& gz) {
  ylm_vjp_eval<T>(k, x, y, z, [&](int c) { return g[c * ld]; }, gx, gy, gz);
}

#if defined(__ARM_NEON)
template <typename T> struct YV;
template <> struct YV<float> { typedef float type __attribute__((vector_size(16))); static constexpr int W = 4; };
template <> struct YV<double> { typedef double type __attribute__((vector_size(16))); static constexpr int W = 2; };

// Explicit NEON SoA spherical harmonics (works around Apple clang failing to auto-vectorize ylm_s).
template <typename T, int KB>
static inline void ylm_s_batch(const YC<T>& k, T* ux, T* uy, T* uz, T (*Yc)[KB], int nb) {
  using V = typename YV<T>::type;
  constexpr int W = YV<T>::W;
  auto ld = [](const T* p) { V v; __builtin_memcpy(&v, p, sizeof(v)); return v; };
  auto st = [](T* p, V v) { __builtin_memcpy(p, &v, sizeof(v)); };
  const int nbp = (nb + W - 1) / W * W;
  for (int t = nb; t < nbp; ++t) ux[t] = uy[t] = uz[t] = T(0);
  for (int t = 0; t < nbp; t += W) {
    ylm_eval<V>(k, ld(ux + t), ld(uy + t), ld(uz + t), [&](int c, V v) { st(&Yc[c][t], v); });
  }
}

template <typename T, int KB>
static inline void ylm_vjp_s_batch(const YC<T>& k, const T* ux, const T* uy, const T* uz, T (*gYc)[KB],
                                   T* gx, T* gy, T* gz, int nb) {
  using V = typename YV<T>::type;
  constexpr int W = YV<T>::W;
  auto ld = [](const T* p) { V v; __builtin_memcpy(&v, p, sizeof(v)); return v; };
  auto st = [](T* p, V v) { __builtin_memcpy(p, &v, sizeof(v)); };
  int t = 0;
  for (; t + W <= nb; t += W) {
    V ax, ay, az;
    ylm_vjp_eval<V>(k, ld(ux + t), ld(uy + t), ld(uz + t), [&](int c) { return ld(&gYc[c][t]); }, ax, ay, az);
    st(gx + t, ax); st(gy + t, ay); st(gz + t, az);
  }
  for (; t < nb; ++t) ylm_vjp_s(k, ux[t], uy[t], uz[t], &gYc[0][t], KB, gx[t], gy[t], gz[t]);
}
#else
template <typename T, int KB>
static inline void ylm_s_batch(const YC<T>& k, T* ux, T* uy, T* uz, T (*Yc)[KB], int nb) {
#pragma omp simd
  for (int tt = 0; tt < nb; ++tt) ylm_s(k, ux[tt], uy[tt], uz[tt], &Yc[0][tt], KB);
}
template <typename T, int KB>
static inline void ylm_vjp_s_batch(const YC<T>& k, const T* ux, const T* uy, const T* uz, T (*gYc)[KB],
                                   T* gx, T* gy, T* gz, int nb) {
#pragma omp simd
  for (int tt = 0; tt < nb; ++tt) ylm_vjp_s(k, ux[tt], uy[tt], uz[tt], &gYc[0][tt], KB, gx[tt], gy[tt], gz[tt]);
}
#endif
