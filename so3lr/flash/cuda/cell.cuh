// The periodic box as the CUDA kernels take it: the three sides (Lx, Ly, Lz) of an orthorhombic
// one, or, in the libraries built with SO3LR_TRICLINIC (build.py), the six numbers (Lx, Ly, Lz,
// xy, xz, yz) of a cell in standard form (so3lr/flash/cell.py), its lattice vectors
// a = (Lx, 0, 0), b = (xy, Ly, 0), c = (xz, yz, Lz).
#pragma once
#include <cuda_runtime.h>

// Canonical strict wrap into [0, L), checking < 0 before >= L so negative subnormals wrap to 0.0.
__device__ __forceinline__ double wrap_box(double x, double L) {
  double w = x - L * floor(x / L);
  if (w < 0.0) w += L;
  if (w >= L) w -= L;
  return w;
}

struct Cell {
  double Lx, Ly, Lz;
#ifdef SO3LR_TRICLINIC
  static constexpr int NUMBERS = 6;
  double xy, xz, yz;
  // fractional: this far outside the cell still counts as inside (engine._wrap_tol), so a position
  // wrapped before never moves again, whatever the rounding
  static constexpr double TOL = 1e-9;
#else
  static constexpr int NUMBERS = 3;
#endif

  __device__ __forceinline__ explicit Cell(const double* L) : Lx(L[0]), Ly(L[1]), Lz(L[2]) {
#ifdef SO3LR_TRICLINIC
    xy = L[3]; xz = L[4]; yz = L[5];
#endif
  }

  // one cell of an NX x NY x NZ grid over the box: shift_x(cx, cy, cz) .. is then where cell
  // (cx, cy, cz) starts
  __device__ __forceinline__ Cell grid(int NX, int NY, int NZ) const {
    Cell g = *this;
    g.Lx /= (double)NX; g.Ly /= (double)NY; g.Lz /= (double)NZ;
#ifdef SO3LR_TRICLINIC
    g.xy /= (double)NY; g.xz /= (double)NZ; g.yz /= (double)NZ;
#endif
    return g;
  }

  // the components of i a + j b + k c
  __device__ __forceinline__ double shift_x(int i, int j, int k) const {
#ifdef SO3LR_TRICLINIC
    return (double)i * Lx + (double)j * xy + (double)k * xz;
#else
    return (double)i * Lx;
#endif
  }
  __device__ __forceinline__ double shift_y(int j, int k) const {
#ifdef SO3LR_TRICLINIC
    return (double)j * Ly + (double)k * yz;
#else
    return (double)j * Ly;
#endif
  }
  __device__ __forceinline__ double shift_z(int k) const { return (double)k * Lz; }

#ifdef SO3LR_TRICLINIC
  // (x, y, z) in units of the lattice vectors
  __device__ __forceinline__ void fractional(double x, double y, double z, double& a, double& b, double& c) const {
    c = z / Lz;
    b = (y - c * yz) / Ly;
    a = (x - b * xy - c * xz) / Lx;
  }
#endif

  // (x, y, z) moved into the box
  __device__ __forceinline__ void wrap(double& x, double& y, double& z) const {
#ifdef SO3LR_TRICLINIC
    double a, b, c;
    fractional(x, y, z, a, b, c);
    auto boxes = [](double f) { return (f >= -TOL && f <= 1.0 + TOL) ? 0.0 : -floor(f); };
    const double i = boxes(a), j = boxes(b), k = boxes(c);
    x += i * Lx + j * xy + k * xz;
    y += j * Ly + k * yz;
    z += k * Lz;
#else
    x = wrap_box(x, Lx);
    y = wrap_box(y, Ly);
    z = wrap_box(z, Lz);
#endif
  }

  // the cell (cx, cy, cz) of an NX x NY x NZ grid that a wrapped position lies in
  __device__ __forceinline__ void grid_cell(double x, double y, double z, int NX, int NY, int NZ, int& cx, int& cy,
                                            int& cz) const {
#ifdef SO3LR_TRICLINIC
    double a, b, c;
    fractional(x, y, z, a, b, c);
    a *= (double)NX; b *= (double)NY; c *= (double)NZ;
#else
    const double a = x * ((double)NX / Lx), b = y * ((double)NY / Ly), c = z * ((double)NZ / Lz);
#endif
    cx = min(max((int)floor(a), 0), NX - 1);
    cy = min(max((int)floor(b), 0), NY - 1);
    cz = min(max((int)floor(c), 0), NZ - 1);
  }

  // a displacement's minimum image, given 1 / Lx, 1 / Ly, 1 / Lz. In a tilted cell c comes off
  // by z, then b by y, then a by x: exact below half of every width of the cell
  __device__ __forceinline__ void min_image(double iLx, double iLy, double iLz, double& x, double& y,
                                            double& z) const {
#ifdef SO3LR_TRICLINIC
    const double k = floor(z * iLz + 0.5);
    x -= k * xz; y -= k * yz; z -= k * Lz;
    const double j = floor(y * iLy + 0.5);
    x -= j * xy; y -= j * Ly;
    x -= Lx * floor(x * iLx + 0.5);
#else
    x -= Lx * floor(x * iLx + 0.5);
    y -= Ly * floor(y * iLy + 0.5);
    z -= Lz * floor(z * iLz + 0.5);
#endif
  }

  // how far (x, y, z) is from where the box's strain since the box ref moved the point (x0, y0, z0)
  // to, to the nearest image
  __device__ __forceinline__ double moved(const Cell& ref, double x, double y, double z, double x0, double y0,
                                          double z0) const {
#ifdef SO3LR_TRICLINIC
    double a, b, c, a0, b0, c0;
    fractional(x, y, z, a, b, c);
    ref.fractional(x0, y0, z0, a0, b0, c0);
    a -= a0; b -= b0; c -= c0;
    a -= floor(a + 0.5); b -= floor(b + 0.5); c -= floor(c + 0.5);
    const double dx = a * Lx + b * xy + c * xz, dy = b * Ly + c * yz, dz = c * Lz;
#else
    double a = x / Lx - x0 / ref.Lx, b = y / Ly - y0 / ref.Ly, c = z / Lz - z0 / ref.Lz;
    a -= floor(a + 0.5);
    b -= floor(b + 0.5);
    c -= floor(c + 0.5);
    const double dx = a * Lx, dy = b * Ly, dz = c * Lz;
#endif
    return sqrt(dx * dx + dy * dy + dz * dz);
  }

  // the most that the strain since the box ref changed any length by, relative to it. A tilted
  // cell's: the norm of the strain is at most sqrt(its largest row sum x its largest column sum)
  __device__ __forceinline__ double strain(const Cell& ref) const {
    const double exx = Lx / ref.Lx - 1.0, eyy = Ly / ref.Ly - 1.0, ezz = Lz / ref.Lz - 1.0;
#ifdef SO3LR_TRICLINIC
    const double exy = fabs((xy - (exx + 1.0) * ref.xy) / ref.Ly), eyz = fabs((yz - (eyy + 1.0) * ref.yz) / ref.Lz);
    const double exz = fabs((xz - (exx + 1.0) * ref.xz - (xy - (exx + 1.0) * ref.xy) / ref.Ly * ref.yz) / ref.Lz);
    return sqrt(fmax(fabs(exx) + exy + exz, fmax(fabs(eyy) + eyz, fabs(ezz))) *
                fmax(fabs(exx), fmax(exy + fabs(eyy), exz + eyz + fabs(ezz))));
#else
    return fmax(fabs(exx), fmax(fabs(eyy), fabs(ezz)));
#endif
  }
};
