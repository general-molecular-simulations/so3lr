// The cell grid of the CPU engine's neighbour rows (rows.cc): cells at least `cut` wide
// (orthorhombic box: wrapped, the minimum image; free space: the positions' bounding box), so each
// atom's partners within cut are in its cell and the 26 around it (the distinct ones: an axis of
// fewer than three cells is one cell). rows.cc orders the atoms by cell with the team.
#pragma once
#include <algorithm>
#include <cmath>

// NaN- and overflow-safe floor(x) clamped to [lo, hi] before converting to int.
template <typename T>
inline int floor_clamp(T x, int lo, int hi) {
  const T f = std::floor(x);
  return !(f >= (T)lo) ? lo : (f >= (T)hi ? hi : (int)f);
}

struct CellList {
  bool pbc = false;
  double lo[3] = {0, 0, 0}, ext[3] = {1, 1, 1};
  int nc[3] = {1, 1, 1};

  // the grid: periodic (box), or free space for positions R (their bounding box)
  template <typename PT>
  void shape(const PT* R, int n, const PT* box, double cut) {
    pbc = box != nullptr && box[0] > PT(0);
    for (int a = 0; a < 3; ++a) {
      if (pbc) {
        lo[a] = 0.0; ext[a] = (double)box[a];
      } else {
        double mn = n ? (double)R[a] : 0.0, mx = mn;
        for (int i = 1; i < n; ++i) { mn = std::min(mn, (double)R[3 * i + a]); mx = std::max(mx, (double)R[3 * i + a]); }
        lo[a] = mn; ext[a] = std::max(mx - mn, 1e-9);
      }
      nc[a] = floor_clamp(ext[a] / cut, 1, 512);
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
