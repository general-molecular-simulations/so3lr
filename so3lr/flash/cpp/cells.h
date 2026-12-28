// The cell grid of the CPU engine's neighbour rows (rows.cc): cells at least `cut` wide
// (periodic box: wrapped, the minimum image; free space: the positions' bounding box), so each
// atom's partners within cut are in its cell and the 26 around it (the distinct ones: an axis of
// fewer than three cells is one cell). rows.cc orders the atoms by cell with the team.
//
// A box is its three sides, or for a tilted cell cell.py's six numbers (Lx, Ly, Lz, xy, xz, yz):
// a = (Lx, 0, 0), b = (xy, Ly, 0), c = (xz, yz, Lz). Its cells are slices between the faces, in
// fractional coordinates, as wide as the box is between those faces (tilted_widths). A partner's
// minimum image takes c off by z, then b by y, then a by x: with every width at least twice the
// cutoff each step has one answer for a partner within the cutoff.
#pragma once
#include <algorithm>
#include <cmath>

// NaN- and overflow-safe floor(x) clamped to [lo, hi] before converting to int.
template <typename T>
inline int floor_clamp(T x, int lo, int hi) {
  const T f = std::floor(x);
  return !(f >= (T)lo) ? lo : (f >= (T)hi ? hi : (int)f);
}

// the distances between a tilted cell's opposite faces (cell.py's widths)
template <typename PT>
inline void tilted_widths(const PT* box, double* w) {
  const double Lx = box[0], Ly = box[1], Lz = box[2], xy = box[3], xz = box[4], yz = box[5];
  const double b = yz / (Ly * Lz), c = (xy * yz - xz * Ly) / (Lx * Ly * Lz), t = xy / (Lx * Ly);
  w[0] = 1.0 / std::sqrt(1.0 / (Lx * Lx) + t * t + c * c);
  w[1] = 1.0 / std::sqrt(1.0 / (Ly * Ly) + b * b);
  w[2] = Lz;
}

// a position's fractional coordinates in a tilted cell, in [0, 1); `off`: the whole lattice
// vectors taken off
template <typename PT>
inline void tilted_fractional(const PT* r, const PT* box, double* f, double* off) {
  f[2] = (double)r[2] / (double)box[2];
  f[1] = ((double)r[1] - f[2] * (double)box[5]) / (double)box[1];
  f[0] = ((double)r[0] - f[1] * (double)box[3] - f[2] * (double)box[4]) / (double)box[0];
  for (int a = 0; a < 3; ++a) {
    off[a] = std::floor(f[a]);
    f[a] -= off[a];
    if (f[a] >= 1.0) { f[a] = 0.0; off[a] += 1.0; }        // (a tiny negative one rounds to 1)
  }
}

struct CellList {
  bool pbc = false, tilted = false;
  double H[6] = {1, 1, 1, 0, 0, 0};           // a tilted cell's numbers
  double lo[3] = {0, 0, 0}, ext[3] = {1, 1, 1};
  int nc[3] = {1, 1, 1};

  // the grid: periodic (box; six numbers if tilt), or free space for positions R (their bounding box)
  template <typename PT>
  void shape(const PT* R, int n, const PT* box, bool tilt, double cut) {
    pbc = box != nullptr && box[0] > PT(0);
    tilted = pbc && tilt;
    double w[3];
    if (tilted) {
      for (int a = 0; a < 6; ++a) H[a] = (double)box[a];
      tilted_widths(H, w);
      for (double& v : w) v *= 1.0 - 1e-9;    // (rounding never makes a cell narrower than cut)
    }
    for (int a = 0; a < 3; ++a) {
      if (pbc) {
        lo[a] = 0.0; ext[a] = (double)box[a];
      } else {
        double mn = n ? (double)R[a] : 0.0, mx = mn;
        for (int i = 1; i < n; ++i) { mn = std::min(mn, (double)R[3 * i + a]); mx = std::max(mx, (double)R[3 * i + a]); }
        lo[a] = mn; ext[a] = std::max(mx - mn, 1e-9);
      }
      nc[a] = floor_clamp((tilted ? w[a] : ext[a]) / cut, 1, 512);
      if (pbc && nc[a] < 3) nc[a] = 1;
    }
    // Cap total cells at max(4096, 8n) (as LrGrid::shape) so sparse free-space systems or
    // huge boxes never allocate millions of empty cells; wider cells remain exact.
    const double limit = std::max(4096.0, 8.0 * (double)n);
    const double total = (double)nc[0] * (double)nc[1] * (double)nc[2];
    if (total > limit) {
      const double scale = std::cbrt(limit / total);
      for (int a = 0; a < 3; ++a) {
        nc[a] = std::max(1, (int)std::floor(nc[a] * scale));
        if (pbc && nc[a] < 3) nc[a] = 1;
      }
      while ((double)nc[0] * (double)nc[1] * (double)nc[2] > limit) {
        int hi = 0;
        if (nc[1] > nc[hi]) hi = 1;
        if (nc[2] > nc[hi]) hi = 2;
        if (nc[hi] <= 1) break;
        --nc[hi];
        if (pbc && nc[hi] < 3) nc[hi] = 1;
      }
    }
  }
  int cells() const { return nc[0] * nc[1] * nc[2]; }

  // atom i's cell
  template <typename PT>
  int cell(const PT* R, int i) const {
    int c[3];
    if (tilted) {
      const double r[3] = {(double)R[3 * i], (double)R[3 * i + 1], (double)R[3 * i + 2]};
      double f[3], off[3];
      tilted_fractional(r, H, f, off);
      for (int a = 0; a < 3; ++a) c[a] = floor_clamp(f[a] * nc[a], 0, nc[a] - 1);
      return (c[2] * nc[1] + c[1]) * nc[0] + c[0];
    }
    for (int a = 0; a < 3; ++a) {
      double x = (double)R[3 * i + a] - lo[a];
      if (pbc) {
        x -= ext[a] * std::floor(x / ext[a]);
        if (x < 0.0) x += ext[a];
        if (x >= ext[a]) x -= ext[a];
      }
      c[a] = floor_clamp(x / ext[a] * nc[a], 0, nc[a] - 1);
    }
    return (c[2] * nc[1] + c[1]) * nc[0] + c[0];
  }

  // the distinct coordinates around cell coordinate v along axis a (itself included) into out[3];
  // their number
  int axis_around(int a, int v, int* out) const {
    int m = 0;
    for (int o = -1; o <= 1; ++o) {
      int w = v + o;
      if (pbc) w = (w + nc[a]) % nc[a];
      else if (w < 0 || w >= nc[a]) continue;
      bool dup = false;
      for (int t = 0; t < m; ++t) dup |= out[t] == w;
      if (!dup) out[m++] = w;
    }
    return m;
  }
};
