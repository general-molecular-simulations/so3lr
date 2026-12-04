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

// structure-of-arrays variants: component c at [c * ld]
template <typename T>
static inline void ylm_s(const YC<T>& k, T x, T y, T z, T* Y, int ld) {
  Y[0 * ld] = k.c1 * y; Y[1 * ld] = k.c1 * z; Y[2 * ld] = k.c1 * x;
  Y[3 * ld] = k.a2 * x * y; Y[4 * ld] = k.a2 * y * z; Y[5 * ld] = k.b2 * (T(3) * z * z - T(1)); Y[6 * ld] = k.a2 * x * z;
  Y[7 * ld] = k.c2 * (x * x - y * y);
  Y[8 * ld] = k.d0 * y * (T(3) * x * x - y * y); Y[9 * ld] = k.d1 * x * y * z; Y[10 * ld] = k.d2 * y * (T(5) * z * z - T(1));
  Y[11 * ld] = k.d3 * (T(5) * z * z * z - T(3) * z); Y[12 * ld] = k.d2 * x * (T(5) * z * z - T(1));
  Y[13 * ld] = k.d5 * (x * x - y * y) * z; Y[14 * ld] = k.d0 * x * (x * x - T(3) * y * y);
  Y[15 * ld] = k.e0 * x * y * (x * x - y * y); Y[16 * ld] = k.e1 * y * (T(3) * x * x - y * y) * z;
  Y[17 * ld] = k.e2 * x * y * (T(7) * z * z - T(1)); Y[18 * ld] = k.e3 * y * (T(7) * z * z * z - T(3) * z);
  Y[19 * ld] = k.e4 * (T(35) * z * z * z * z - T(30) * z * z + T(3)); Y[20 * ld] = k.e3 * x * (T(7) * z * z * z - T(3) * z);
  Y[21 * ld] = k.e6 * (x * x - y * y) * (T(7) * z * z - T(1)); Y[22 * ld] = k.e1 * x * (x * x - T(3) * y * y) * z;
  Y[23 * ld] = k.e8 * (x * x * (x * x - T(3) * y * y) - y * y * (T(3) * x * x - y * y));
}

// the same with component c at [c * ld] (vectorized over slots)
template <typename T>
static inline void ylm_vjp_s(const YC<T>& k, T x, T y, T z, const T* g, int ld, T& gx, T& gy, T& gz) {
  const T xx = x * x, yy = y * y, zz = z * z;
  T ax = 0, ay = 0, az = 0;
  ay += g[0 * ld] * k.c1; az += g[1 * ld] * k.c1; ax += g[2 * ld] * k.c1;
  ax += g[3 * ld] * k.a2 * y; ay += g[3 * ld] * k.a2 * x;
  ay += g[4 * ld] * k.a2 * z; az += g[4 * ld] * k.a2 * y;
  az += g[5 * ld] * T(6) * k.b2 * z;
  ax += g[6 * ld] * k.a2 * z; az += g[6 * ld] * k.a2 * x;
  ax += g[7 * ld] * T(2) * k.c2 * x; ay -= g[7 * ld] * T(2) * k.c2 * y;
  ax += g[8 * ld] * T(6) * k.d0 * x * y; ay += g[8 * ld] * k.d0 * (T(3) * xx - T(3) * yy);
  ax += g[9 * ld] * k.d1 * y * z; ay += g[9 * ld] * k.d1 * x * z; az += g[9 * ld] * k.d1 * x * y;
  ay += g[10 * ld] * k.d2 * (T(5) * zz - T(1)); az += g[10 * ld] * T(10) * k.d2 * y * z;
  az += g[11 * ld] * k.d3 * (T(15) * zz - T(3));
  ax += g[12 * ld] * k.d2 * (T(5) * zz - T(1)); az += g[12 * ld] * T(10) * k.d2 * x * z;
  ax += g[13 * ld] * T(2) * k.d5 * x * z; ay -= g[13 * ld] * T(2) * k.d5 * y * z; az += g[13 * ld] * k.d5 * (xx - yy);
  ax += g[14 * ld] * k.d0 * (T(3) * xx - T(3) * yy); ay -= g[14 * ld] * T(6) * k.d0 * x * y;
  ax += g[15 * ld] * k.e0 * (T(3) * xx * y - yy * y); ay += g[15 * ld] * k.e0 * (xx * x - T(3) * x * yy);
  ax += g[16 * ld] * T(6) * k.e1 * x * y * z; ay += g[16 * ld] * k.e1 * (T(3) * xx * z - T(3) * yy * z);
  az += g[16 * ld] * k.e1 * (T(3) * xx * y - yy * y);
  ax += g[17 * ld] * k.e2 * y * (T(7) * zz - T(1)); ay += g[17 * ld] * k.e2 * x * (T(7) * zz - T(1));
  az += g[17 * ld] * T(14) * k.e2 * x * y * z;
  ay += g[18 * ld] * k.e3 * (T(7) * zz * z - T(3) * z); az += g[18 * ld] * k.e3 * y * (T(21) * zz - T(3));
  az += g[19 * ld] * k.e4 * (T(140) * zz * z - T(60) * z);
  ax += g[20 * ld] * k.e3 * (T(7) * zz * z - T(3) * z); az += g[20 * ld] * k.e3 * x * (T(21) * zz - T(3));
  ax += g[21 * ld] * T(2) * k.e6 * x * (T(7) * zz - T(1)); ay -= g[21 * ld] * T(2) * k.e6 * y * (T(7) * zz - T(1));
  az += g[21 * ld] * T(14) * k.e6 * z * (xx - yy);
  ax += g[22 * ld] * k.e1 * (T(3) * xx * z - T(3) * yy * z); ay -= g[22 * ld] * T(6) * k.e1 * x * y * z;
  az += g[22 * ld] * k.e1 * (xx * x - T(3) * x * yy);
  ax += g[23 * ld] * k.e8 * (T(4) * xx * x - T(12) * x * yy); ay += g[23 * ld] * k.e8 * (T(4) * yy * y - T(12) * xx * y);
  gx = ax; gy = ay; gz = az;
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
    const V x = ld(ux + t), y = ld(uy + t), z = ld(uz + t);
    const V xx = x * x, yy = y * y, zz = z * z;
    const V xy = x * y, xz = x * z, yz = y * z, xyz = xy * z;
    const V x2my2 = xx - yy, t3x2my2 = T(3) * xx - yy, x2m3y2 = xx - T(3) * yy;
    const V z5 = T(5) * zz - T(1), z7 = T(7) * zz - T(1);
    const V z7z3 = (T(7) * zz - T(3)) * z;
    st(&Yc[0][t], k.c1 * y);
    st(&Yc[1][t], k.c1 * z);
    st(&Yc[2][t], k.c1 * x);
    st(&Yc[3][t], k.a2 * xy);
    st(&Yc[4][t], k.a2 * yz);
    st(&Yc[5][t], k.b2 * (T(3) * zz - T(1)));
    st(&Yc[6][t], k.a2 * xz);
    st(&Yc[7][t], k.c2 * x2my2);
    st(&Yc[8][t], k.d0 * y * t3x2my2);
    st(&Yc[9][t], k.d1 * xyz);
    st(&Yc[10][t], k.d2 * y * z5);
    st(&Yc[11][t], k.d3 * (T(5) * zz - T(3)) * z);
    st(&Yc[12][t], k.d2 * x * z5);
    st(&Yc[13][t], k.d5 * x2my2 * z);
    st(&Yc[14][t], k.d0 * x * x2m3y2);
    st(&Yc[15][t], k.e0 * xy * x2my2);
    st(&Yc[16][t], k.e1 * yz * t3x2my2);
    st(&Yc[17][t], k.e2 * xy * z7);
    st(&Yc[18][t], k.e3 * y * z7z3);
    st(&Yc[19][t], k.e4 * ((T(35) * zz - T(30)) * zz + T(3)));
    st(&Yc[20][t], k.e3 * x * z7z3);
    st(&Yc[21][t], k.e6 * x2my2 * z7);
    st(&Yc[22][t], k.e1 * xz * x2m3y2);
    st(&Yc[23][t], k.e8 * (xx * x2m3y2 - yy * t3x2my2));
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
    const V x = ld(ux + t), y = ld(uy + t), z = ld(uz + t);
    const V xx = x * x, yy = y * y, zz = z * z;
    const V xy = x * y, xz = x * z, yz = y * z, xyz = xy * z;
    const V x2my2 = xx - yy, t3x2my2 = T(3) * x2my2;
    const V x3m3xy2 = x * (xx - T(3) * yy), t3x2ym3y = y * (T(3) * xx - yy);
    const V z5 = T(5) * zz - T(1), z7 = T(7) * zz - T(1);
    const V z7z3 = (T(7) * zz - T(3)) * z, z21m3 = T(21) * zz - T(3);
    V ax = ld(&gYc[2][t]) * k.c1;
    V ay = ld(&gYc[0][t]) * k.c1;
    V az = ld(&gYc[1][t]) * k.c1;
    { const V g = ld(&gYc[3][t]) * k.a2; ax += g * y; ay += g * x; }
    { const V g = ld(&gYc[4][t]) * k.a2; ay += g * z; az += g * y; }
    az += ld(&gYc[5][t]) * (T(6) * k.b2) * z;
    { const V g = ld(&gYc[6][t]) * k.a2; ax += g * z; az += g * x; }
    { const V g = ld(&gYc[7][t]) * (T(2) * k.c2); ax += g * x; ay -= g * y; }
    { const V g = ld(&gYc[8][t]) * k.d0; ax += g * (T(6) * xy); ay += g * t3x2my2; }
    { const V g = ld(&gYc[9][t]) * k.d1; ax += g * yz; ay += g * xz; az += g * xy; }
    { const V g = ld(&gYc[10][t]) * k.d2; ay += g * z5; az += g * (T(10) * yz); }
    az += ld(&gYc[11][t]) * k.d3 * (T(15) * zz - T(3));
    { const V g = ld(&gYc[12][t]) * k.d2; ax += g * z5; az += g * (T(10) * xz); }
    { const V g = ld(&gYc[13][t]) * k.d5; ax += g * (T(2) * xz); ay -= g * (T(2) * yz); az += g * x2my2; }
    { const V g = ld(&gYc[14][t]) * k.d0; ax += g * t3x2my2; ay -= g * (T(6) * xy); }
    { const V g = ld(&gYc[15][t]) * k.e0; ax += g * t3x2ym3y; ay += g * x3m3xy2; }
    { const V g = ld(&gYc[16][t]) * k.e1; ax += g * (T(6) * xyz); ay += g * (t3x2my2 * z); az += g * t3x2ym3y; }
    { const V g = ld(&gYc[17][t]) * k.e2; ax += g * (y * z7); ay += g * (x * z7); az += g * (T(14) * xyz); }
    { const V g = ld(&gYc[18][t]) * k.e3; ay += g * z7z3; az += g * (y * z21m3); }
    az += ld(&gYc[19][t]) * k.e4 * ((T(140) * zz - T(60)) * z);
    { const V g = ld(&gYc[20][t]) * k.e3; ax += g * z7z3; az += g * (x * z21m3); }
    { const V g = ld(&gYc[21][t]) * k.e6; const V g2 = g * T(2); ax += g2 * (x * z7); ay -= g2 * (y * z7); az += g * (T(14) * z * x2my2); }
    { const V g = ld(&gYc[22][t]) * k.e1; ax += g * (t3x2my2 * z); ay -= g * (T(6) * xyz); az += g * x3m3xy2; }
    { const V g = ld(&gYc[23][t]) * (T(4) * k.e8); ax += g * x3m3xy2; ay -= g * t3x2ym3y; }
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
