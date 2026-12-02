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

template <typename T>
static inline void ylm(const YC<T>& k, T x, T y, T z, T* Y) {
  Y[0] = k.c1 * y; Y[1] = k.c1 * z; Y[2] = k.c1 * x;
  Y[3] = k.a2 * x * y; Y[4] = k.a2 * y * z; Y[5] = k.b2 * (T(3) * z * z - T(1)); Y[6] = k.a2 * x * z;
  Y[7] = k.c2 * (x * x - y * y);
  Y[8] = k.d0 * y * (T(3) * x * x - y * y); Y[9] = k.d1 * x * y * z; Y[10] = k.d2 * y * (T(5) * z * z - T(1));
  Y[11] = k.d3 * (T(5) * z * z * z - T(3) * z); Y[12] = k.d2 * x * (T(5) * z * z - T(1));
  Y[13] = k.d5 * (x * x - y * y) * z; Y[14] = k.d0 * x * (x * x - T(3) * y * y);
  Y[15] = k.e0 * x * y * (x * x - y * y); Y[16] = k.e1 * y * (T(3) * x * x - y * y) * z;
  Y[17] = k.e2 * x * y * (T(7) * z * z - T(1)); Y[18] = k.e3 * y * (T(7) * z * z * z - T(3) * z);
  Y[19] = k.e4 * (T(35) * z * z * z * z - T(30) * z * z + T(3)); Y[20] = k.e3 * x * (T(7) * z * z * z - T(3) * z);
  Y[21] = k.e6 * (x * x - y * y) * (T(7) * z * z - T(1)); Y[22] = k.e1 * x * (x * x - T(3) * y * y) * z;
  Y[23] = k.e8 * (x * x * (x * x - T(3) * y * y) - y * y * (T(3) * x * x - y * y));
}

// sum_c gY[c] dY_c/d(x, y, z)
template <typename T>
static inline void ylm_vjp(const YC<T>& k, T x, T y, T z, const T* g, T& gx, T& gy, T& gz) {
  const T xx = x * x, yy = y * y, zz = z * z;
  T ax = 0, ay = 0, az = 0;
  ay += g[0] * k.c1; az += g[1] * k.c1; ax += g[2] * k.c1;
  ax += g[3] * k.a2 * y; ay += g[3] * k.a2 * x;
  ay += g[4] * k.a2 * z; az += g[4] * k.a2 * y;
  az += g[5] * T(6) * k.b2 * z;
  ax += g[6] * k.a2 * z; az += g[6] * k.a2 * x;
  ax += g[7] * T(2) * k.c2 * x; ay -= g[7] * T(2) * k.c2 * y;
  ax += g[8] * T(6) * k.d0 * x * y; ay += g[8] * k.d0 * (T(3) * xx - T(3) * yy);
  ax += g[9] * k.d1 * y * z; ay += g[9] * k.d1 * x * z; az += g[9] * k.d1 * x * y;
  ay += g[10] * k.d2 * (T(5) * zz - T(1)); az += g[10] * T(10) * k.d2 * y * z;
  az += g[11] * k.d3 * (T(15) * zz - T(3));
  ax += g[12] * k.d2 * (T(5) * zz - T(1)); az += g[12] * T(10) * k.d2 * x * z;
  ax += g[13] * T(2) * k.d5 * x * z; ay -= g[13] * T(2) * k.d5 * y * z; az += g[13] * k.d5 * (xx - yy);
  ax += g[14] * k.d0 * (T(3) * xx - T(3) * yy); ay -= g[14] * T(6) * k.d0 * x * y;
  ax += g[15] * k.e0 * (T(3) * xx * y - yy * y); ay += g[15] * k.e0 * (xx * x - T(3) * x * yy);
  ax += g[16] * T(6) * k.e1 * x * y * z; ay += g[16] * k.e1 * (T(3) * xx * z - T(3) * yy * z);
  az += g[16] * k.e1 * (T(3) * xx * y - yy * y);
  ax += g[17] * k.e2 * y * (T(7) * zz - T(1)); ay += g[17] * k.e2 * x * (T(7) * zz - T(1));
  az += g[17] * T(14) * k.e2 * x * y * z;
  ay += g[18] * k.e3 * (T(7) * zz * z - T(3) * z); az += g[18] * k.e3 * y * (T(21) * zz - T(3));
  az += g[19] * k.e4 * (T(140) * zz * z - T(60) * z);
  ax += g[20] * k.e3 * (T(7) * zz * z - T(3) * z); az += g[20] * k.e3 * x * (T(21) * zz - T(3));
  ax += g[21] * T(2) * k.e6 * x * (T(7) * zz - T(1)); ay -= g[21] * T(2) * k.e6 * y * (T(7) * zz - T(1));
  az += g[21] * T(14) * k.e6 * z * (xx - yy);
  ax += g[22] * k.e1 * (T(3) * xx * z - T(3) * yy * z); ay -= g[22] * T(6) * k.e1 * x * y * z;
  az += g[22] * k.e1 * (xx * x - T(3) * x * yy);
  ax += g[23] * k.e8 * (T(4) * xx * x - T(12) * x * yy); ay += g[23] * k.e8 * (T(4) * yy * y - T(12) * xx * y);
  gx = ax; gy = ay; gz = az;
}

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
