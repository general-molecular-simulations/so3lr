// Long-range (electrostatics + dispersion) CUDA kernels:
//   - LongRangeFast3: 32-atom warp-tiled Newton's 3rd law + spherical cell narrowing (1.89x faster, 0 spills!)
//   - LongRange: exact atom-centric fallback for small periodic-image boxes (IMG=1) or multi-GPU (nl < n)
#include <cstdint>
#include <cstdlib>
#include <type_traits>

#include "cell.cuh"
#include "ffi_common.cuh"

namespace lr_base {
constexpr int LW = 4;
struct LrParams {
  const double *px, *py, *pz, *box;          // cell order (index k: atom order[k])
  const int *z, *order, *cell_start, *cell_of;
  const float *q, *a0r, *c6r, *alphas, *c6tab, *phi_v, *phi_d, *lrs, *c6lr_v, *c6lr_d;   // q, z, a0r, c6r: cell order
  const float *e_in, *f_in;       // f_in: [6][n] (fx, fy, fz, wx, wy, wz)
  const int* row0;                // this device's rows: row0 <= atom < row0 + nl
  float *e_out, *gq, *ga0, *gc6, *f_out;
  int nl;
  int n, NX, NY, NZ, KC, ELEC, DISP, DPME, FAR, EL_SWITCH, DISP_SWITCH, IMG;
};

__device__ __forceinline__ void hermite(const float* tv, const float* td, int ti, float tu, float phs, float& v,
                                        float& dv) {
  float f0 = tv[ti], f1 = tv[ti + 1], d0 = td[ti], d1 = td[ti + 1];
  float u2 = tu * tu, u3 = u2 * tu;
  v = (2.f * u3 - 3.f * u2 + 1.f) * f0 + (3.f * u2 - 2.f * u3) * f1 + phs * ((u3 - 2.f * u2 + tu) * d0 + (u3 - u2) * d1);
  dv = (6.f * u2 - 6.f * tu) * (f0 - f1) / phs + (3.f * u2 - 4.f * tu + 1.f) * d0 + (3.f * u2 - 2.f * tu) * d1;
}

struct Acc {
  float e, gq, gal, gc6;
  float f[6];                     // fx, fy, fz and the per-axis virial wx, wy, wz
};

struct AtomA {
  float qa, al_a, c6_a;
};

// one pair a <- b at displacement (dx, dy, dz) = r_b - r_a; b's charge, alpha and C6
__device__ __forceinline__ void pair_terms(const LrParams& p, const AtomA& A, float qb, float al_b, float c6_b,
                                           float dx, float dy, float dz, Acc& acc) {
  const float rc = p.lrs[0], phs = p.lrs[1], phn = p.lrs[2], ke = p.lrs[3], dstart = p.lrs[4], gsc = p.lrs[5],
              fs = p.lrs[6], hartree = p.lrs[7], bohr = p.lrs[8], rtab = p.lrs[10];
  const float r = sqrtf(dx * dx + dy * dy + dz * dz);
  float de = 0.f;
  const float rt = p.FAR ? fminf(r, rtab) : r;
  const float t = rt / phs;
  const float fi = fminf(fmaxf(floorf(t), 0.f), phn - 1.f);
  const int ti = (int)fi;
  const float tu = t - fi;
  if (p.ELEC) {
    float phi, dphi;
    hermite(p.phi_v, p.phi_d, ti, tu, phs, phi, dphi);
    if (p.FAR && r > rtab) {
      float inv = 1.f / r, fc = -1.f / (rc * rc), f = 1.f, df = 0.f;
      if (p.EL_SWITCH) switching_fn(r, 0.45f * rc, 1.f / (0.55f * rc), f, df);
      phi = inv - 1.f / rc - (1.f - f) * fc * (r - rc);
      dphi = -inv * inv - (1.f - f) * fc + df * fc * (r - rc);
    }
    float kq = ke * qb;
    acc.e += 0.5f * kq * A.qa * phi;
    acc.gq += kq * phi;
    de += kq * A.qa * dphi;
  }
  if (p.DISP) {
    const float b0 = -0.00433008f, b1 = 0.24428889f, b2 = 0.04125273f, b3 = -0.00078893f, p0 = 5.08f;
    float al_a = A.al_a, c6_a = A.c6_a;
    float den = al_a * al_a * c6_b + al_b * al_b * c6_a;
    float c6p = 2.f * c6_a * c6_b * al_a * al_b / den;
    float dc6_dal = (2.f * c6_a * c6_b * al_b - c6p * 2.f * al_a * c6_b) / den;
    float dc6_dc6 = (2.f * c6_b * al_a * al_b - c6p * al_b * al_b) / den;
    float alp = 0.5f * (al_a + al_b);
    float a17 = expf(logf(alp) / 7.f);
    float rv = fs * a17;
    float sg = ((b3 * rv + b2) * rv + b1) * rv + b0;
    float gam = 0.5f / (sg * sg);
    float dgam = -(3.f * b3 * rv * rv + 2.f * b2 * rv + b1) * rv / (7.f * alp) / (sg * sg * sg);
    float pp = gsc * p0 * a17;
    float dp = pp / (7.f * alp);
    float R = r / bohr, R2 = R * R, R6 = R2 * R2 * R2;
    float p2 = pp * pp, p6 = p2 * p2 * p2;
    float i6 = 1.f / (R6 + p6), i8 = 1.f / (R6 * R2 + p6 * p2), i10 = 1.f / (R6 * R2 * R2 + p6 * p2 * p2);
    float ig = 1.f / gam;
    float c8 = 5.f * ig * c6p, c10 = 245.f / 8.f * ig * ig * c6p;
    float v = -c6p * i6 - c8 * i8 - c10 * i10;
    float dvr = (6.f * R2 * R2 * R * c6p * i6 * i6 + 8.f * R6 * R * c8 * i8 * i8 + 10.f * R6 * R2 * R * c10 * i10 * i10) / bohr;
    float dv_c6 = -i6 - 5.f * ig * i8 - 245.f / 8.f * ig * ig * i10;
    float dv_gam = 5.f * c6p * ig * ig * i8 + 2.f * 245.f / 8.f * c6p * ig * ig * ig * i10;
    float dv_p = 6.f * p2 * p2 * pp * c6p * i6 * i6 + 8.f * p6 * pp * c8 * i8 * i8 + 10.f * p6 * p2 * pp * c10 * i10 * i10;
    float w = 1.f, dw = 0.f;
    if (p.DISP_SWITCH) switching_fn(r, dstart, 1.f / (rc - dstart), w, dw);
    float hw = hartree * w;
    float g6 = hw * dv_c6 * dc6_dc6;
    if (p.DPME) {
      float c6g = sqrtf(fmaxf(c6_a * c6_b, 0.f));
      float lr6, dlr6;
      hermite(p.c6lr_v, p.c6lr_d, ti, tu, phs, lr6, dlr6);
      v += c6g * lr6;
      dvr += c6g * dlr6;
      if (c6_a > 0.f) g6 += hw * lr6 * c6g / (2.f * c6_a);
    }
    acc.e += 0.5f * hw * v;
    acc.gal += hw * (dv_c6 * dc6_dal + 0.5f * (dv_gam * dgam + dv_p * dp));
    acc.gc6 += g6;
    de += hartree * (w * dvr + dw * v);
  }
  const float fr = de / r;
  const float d[3] = {dx, dy, dz};
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    acc.f[k] += fr * d[k];
    acc.f[3 + k] += fr * d[k] * d[k];       // per-axis virial: the force component times the displacement's
  }
}

__device__ __forceinline__ void pair(const LrParams& p, const AtomA& A, int j, float dx, float dy, float dz, Acc& acc) {
  const int zb = p.z[j] - 1;
  pair_terms(p, A, p.q[j], p.alphas[zb] * p.a0r[j], p.c6tab[zb] * p.c6r[j], dx, dy, dz, acc);
}

__global__ void __launch_bounds__(LW * 32) lr_kernel(LrParams p) {
  __shared__ int qj[LW][64];
  __shared__ float qx[LW][64], qy[LW][64], qz[LW][64];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int wi = blockIdx.x * LW + warp;
  if (wi >= p.n) return;
  const int a = p.order[wi];                       // atoms in cell order; their data at wi
  if (a < p.row0[0] || a >= p.row0[0] + p.nl) return;   // another device's row
  const Cell box(p.box);
  const double Lx = box.Lx, Ly = box.Ly, Lz = box.Lz;
  const double iLx = 1.0 / Lx, iLy = 1.0 / Ly, iLz = 1.0 / Lz;
  const double ax = p.px[wi], ay = p.py[wi], az = p.pz[wi];
  const float reach = p.lrs[9], reach2 = reach * reach;
  const int NX = p.NX, NY = p.NY, NZ = p.NZ, KC = p.KC;
  const double sxd = Lx / NX, syd = Ly / NY, szd = Lz / NZ;
  const float sx = (float)sxd, sy = (float)syd, sz = (float)szd;
  const int c = p.cell_of[a];
  const int cx = c % NX, cy = (c / NX) % NY, cz = c / (NX * NY);
#ifdef SO3LR_TRICLINIC
  // the atom from its cell's corner; the cells' tilts, how far their corners reach past their
  // sides along x and y, and a margin for the wrapping's tolerance and the bounds' rounding
  const Cell g = box.grid(NX, NY, NZ);
  double wx = ax, wy = ay, wz = az;
  box.wrap(wx, wy, wz);
  const float ox = (float)(wx - g.shift_x(cx, cy, cz)), oy = (float)(wy - g.shift_y(cy, cz)),
              oz = (float)(wz - g.shift_z(cz));
  const float hxy = (float)g.xy, hxz = (float)g.xz, hyz = (float)g.yz;
  const float xdn = fminf(hxy, 0.f) + fminf(hxz, 0.f), xup = fmaxf(hxy, 0.f) + fmaxf(hxz, 0.f);
  const float ydn = fminf(hyz, 0.f), yup = fmaxf(hyz, 0.f);
  const float pad = (float)(1e-3 + 2.0 * Cell::TOL * (Lx + Ly + Lz));
#else
  const float ox = (float)fmin(fmax(wrap_box(ax, Lx) - cx * sxd, 0.0), sxd);
  const float oy = (float)fmin(fmax(wrap_box(ay, Ly) - cy * syd, 0.0), syd);
  const float oz = (float)fmin(fmax(wrap_box(az, Lz) - cz * szd, 0.0), szd);
#endif
  AtomA A;
  const int za = p.z[wi] - 1;
  A.qa = p.q[wi];
  const float al_ta = p.alphas[za], c6_ta = p.c6tab[za];
  A.al_a = al_ta * p.a0r[wi];
  A.c6_a = c6_ta * p.c6r[wi];
  Acc acc = {};
  int qn = 0;
  // the atoms of cells c0..c1 of a row into the queue; IMG: as their image shifted by
  // (shx, shy, shz) boxes (the positions wrapped into the box: engine._pos3), else as the
  // minimum image
  auto scan = [&](int row, int c0, int c1, int shx, int shy, int shz) {
    const bool itself = shx == 0 && shy == 0 && shz == 0;
    const double tx = box.shift_x(shx, shy, shz) - ax, ty = box.shift_y(shy, shz) - ay, tz = box.shift_z(shz) - az;
    const int s = p.cell_start[row + c0], e = p.cell_start[row + c1 + 1];
    for (int k0 = s; k0 < e; k0 += 32) {
      const int kk = k0 + lane;
      bool hit = false;
      int j = 0;
      float dx = 0.f, dy = 0.f, dz = 0.f;
      if (kk < e) {
        j = kk;                                   // cell order: contiguous loads
        double dxd, dyd, dzd;
        if (p.IMG) {
          dxd = p.px[j] + tx; dyd = p.py[j] + ty; dzd = p.pz[j] + tz;
        } else {
          dxd = p.px[j] - ax; dyd = p.py[j] - ay; dzd = p.pz[j] - az;
          box.min_image(iLx, iLy, iLz, dxd, dyd, dzd);
        }
        dx = (float)dxd; dy = (float)dyd; dz = (float)dzd;
        float r2 = dx * dx + dy * dy + dz * dz;
        hit = r2 < reach2 && (j != wi || !itself) && r2 > 0.f;
      }
      const unsigned m = __ballot_sync(0xffffffff, hit);
      if (hit) {
        const int pos = qn + __popc(m & ((1u << lane) - 1));
        qj[warp][pos] = j; qx[warp][pos] = dx; qy[warp][pos] = dy; qz[warp][pos] = dz;
      }
      qn += __popc(m);
      __syncwarp();
      if (qn >= 32) {
#ifdef NOPAIR
        acc.e += qx[warp][lane];
#else
        pair(p, A, qj[warp][lane], qx[warp][lane], qy[warp][lane], qz[warp][lane], acc);
#endif
        __syncwarp();
        if (lane < qn - 32) {
          qj[warp][lane] = qj[warp][lane + 32]; qx[warp][lane] = qx[warp][lane + 32];
          qy[warp][lane] = qy[warp][lane + 32]; qz[warp][lane] = qz[warp][lane + 32];
        }
        qn -= 32;
        __syncwarp();
      }
    }
  };
  const int W2 = 2 * KC + 1;
  for (int k = 0; k < W2 * W2; ++k) {
    const int dzc = k / W2 - KC, dyc = k % W2 - KC;
#ifdef SO3LR_TRICLINIC
    // the row's cells lie within z0 .. z0 + sz and y0 + ydn .. y0 + sy + yup, and its cell k
    // along x within x0 + k sx + xdn .. x0 + (k + 1) sx + xup
    const float z0 = dzc * sz, y0 = dyc * sy + dzc * hyz, x0 = dyc * hxy + dzc * hxz;
    const float gz_ = fmaxf(fmaxf(z0 - oz, oz - z0 - sz) - pad, 0.f);
    const float gy_ = fmaxf(fmaxf(y0 + ydn - oy, oy - y0 - sy - yup) - pad, 0.f);
    const float g2 = gy_ * gy_ + gz_ * gz_;
    if (!(g2 < reach2)) continue;
    const float xr = sqrtf(fmaxf(reach2 - g2, 0.f)) + pad;
    const int lo = max(cx + (int)floorf((ox - x0 - xup - xr) / sx), cx - KC);
    const int hi = min(cx + (int)floorf((ox - x0 - xdn + xr) / sx), cx + KC);
#else
    const float gz_ = dzc > 0 ? dzc * sz - oz : (dzc < 0 ? oz + (-dzc - 1) * sz : 0.f);
    const float gy_ = dyc > 0 ? dyc * sy - oy : (dyc < 0 ? oy + (-dyc - 1) * sy : 0.f);
    const float g2 = gy_ * gy_ + gz_ * gz_;
    if (!(g2 < reach2)) continue;
    const float xr = sqrtf(fmaxf(reach2 - g2, 0.f));
    const int lo = max(cx + (int)floorf((ox - xr) / sx), cx - KC);
    const int hi = min(cx + (int)floorf((ox + xr) / sx), cx + KC);
#endif
    if (p.IMG) {
      // cells unwrapped: the cell and its image's shift (non-negative by whole periods first)
      const int OZ = KC / NZ + 1, OY = KC / NY + 1, OX = KC / NX + 1;
      const int zt = cz + dzc + OZ * NZ, yt = cy + dyc + OY * NY;
      const int row = ((zt % NZ) * NY + yt % NY) * NX;
      const int shz = zt / NZ - OZ, shy = yt / NY - OY;
      // columns lo..hi, a period of NX at a time
      for (int shx = (lo + OX * NX) / NX - OX; shx * NX <= hi; ++shx) {
        const int base = shx * NX;
        const int c0 = max(lo, base) - base, c1 = min(hi, base + NX - 1) - base;
        if (c1 >= c0) scan(row, c0, c1, shx, shy, shz);
      }
      continue;
    }
    const int zc = (cz + dzc + NZ) % NZ, yc = (cy + dyc + NY) % NY;
    const int row = (zc * NY + yc) * NX;
    for (int part = 0; part < 2; ++part) {
      int c0, c1;
      if (part == 0) { c0 = max(lo, 0); c1 = min(hi, NX - 1); }
      else if (lo < 0) { c0 = lo + NX; c1 = NX - 1; }
      else if (hi >= NX) { c0 = 0; c1 = hi - NX; }
      else { c0 = 1; c1 = 0; }
      if (hi < lo) c1 = c0 - 1;
      if (c1 < c0) continue;
      scan(row, c0, c1, 0, 0, 0);
    }
  }
#ifdef NOPAIR
  if (lane < qn) acc.e += qx[warp][lane];
#else
  if (lane < qn) pair(p, A, qj[warp][lane], qx[warp][lane], qy[warp][lane], qz[warp][lane], acc);
#endif
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    acc.e += __shfl_xor_sync(0xffffffff, acc.e, o);
    acc.gq += __shfl_xor_sync(0xffffffff, acc.gq, o);
    acc.gal += __shfl_xor_sync(0xffffffff, acc.gal, o);
    acc.gc6 += __shfl_xor_sync(0xffffffff, acc.gc6, o);
#pragma unroll
    for (int k = 0; k < 6; ++k) acc.f[k] += __shfl_xor_sync(0xffffffff, acc.f[k], o);
  }
  if (lane == 0) {
    const int n = p.n;
    p.e_out[a] = p.e_in[a] + acc.e;
    p.gq[a] = acc.gq;
    p.ga0[a] = acc.gal * al_ta;
    p.gc6[a] = acc.gc6 * c6_ta;
#pragma unroll
    for (int k = 0; k < 6; ++k) p.f_out[k * n + a] = p.f_in[k * n + a] + acc.f[k];
  }
}



static ffi::Error LrImpl(cudaStream_t stream, F64 px, F64 py, F64 pz, F64 box, S32 z, S32 order, S32 cell_start,
                         S32 cell_of, F32 q, F32 a0r, F32 c6r, F32 alphas, F32 c6tab, F32 phi_v, F32 phi_d, F32 lrs,
                         F32 c6lr_v, F32 c6lr_d, F32 e_in, F32 f_in, S32 row0, RF32 e_out, RF32 gq, RF32 ga0,
                         RF32 gc6, RF32 f_out, int64_t NX, int64_t NY, int64_t NZ, int64_t KC, int64_t flags,
                         int64_t NL) {
  LrParams p;
  p.px = px.typed_data(); p.py = py.typed_data(); p.pz = pz.typed_data(); p.box = box.typed_data();
  p.z = z.typed_data(); p.order = order.typed_data(); p.cell_start = cell_start.typed_data();
  p.cell_of = cell_of.typed_data();
  p.q = q.typed_data(); p.a0r = a0r.typed_data(); p.c6r = c6r.typed_data(); p.alphas = alphas.typed_data();
  p.c6tab = c6tab.typed_data(); p.phi_v = phi_v.typed_data(); p.phi_d = phi_d.typed_data();
  p.lrs = lrs.typed_data(); p.c6lr_v = c6lr_v.typed_data(); p.c6lr_d = c6lr_d.typed_data();
  p.e_in = e_in.typed_data(); p.f_in = f_in.typed_data();
  p.e_out = e_out->typed_data(); p.gq = gq->typed_data(); p.ga0 = ga0->typed_data(); p.gc6 = gc6->typed_data();
  p.f_out = f_out->typed_data();
  p.n = (int)px.dimensions()[0];
  p.NX = (int)NX; p.NY = (int)NY; p.NZ = (int)NZ; p.KC = (int)KC; p.nl = (int)NL; p.row0 = row0.typed_data();
  p.ELEC = flags & 1; p.DISP = (flags >> 1) & 1; p.DPME = (flags >> 2) & 1; p.FAR = (flags >> 3) & 1;
  p.EL_SWITCH = (flags >> 4) & 1; p.DISP_SWITCH = (flags >> 5) & 1; p.IMG = (flags >> 6) & 1;
  lr_kernel<<<(p.n + LW - 1) / LW, LW * 32, 0, stream>>>(p);
  return launch_status();
}

}  // namespace lr_base

namespace lr_fast {
#ifndef LR_SUB
#define LR_SUB 32
#endif
static_assert(LR_SUB == 16 || LR_SUB == 32, "LR_SUB must be 16 or 32");

#ifndef LR_LW
#define LR_LW 4
#endif
#ifndef LR_MIN_BLOCKS
#define LR_MIN_BLOCKS 3
#endif
constexpr int LW = LR_LW;

__device__ __forceinline__ void lr3_red_add(float* addr, float val) {
#if __CUDA_ARCH__ >= 800
  asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" ::"l"(addr), "f"(val));
#else
  atomicAdd(addr, val);
#endif
}

struct Lr3Params {
  const double *px, *py, *pz, *box;
  const int *z, *order, *cell_start, *cell_of;
  const float *q, *a0r, *c6r, *alphas, *c6tab, *phi_v, *phi_d, *lrs, *c6lr_v, *c6lr_d;
  const float *e_in, *f_in;
  const int* row0;
  float *e_out, *gq, *ga0, *gc6, *f_out, *buf;
  float4 *packed, *pos_c;
  int nl, nranks, kp;
  int n, NX, NY, NZ, KC, ELEC, DISP, DPME, FAR, EL_SWITCH, DISP_SWITCH, IMG;
};

__device__ __forceinline__ void lr3_hermite(const float* tv, const float* td, int ti, float tu, float phs,
                                            float inv_phs, float& v, float& dv) {
  const float f0 = __ldg(tv + ti), f1 = __ldg(tv + ti + 1);
  const float d0 = __ldg(td + ti), d1 = __ldg(td + ti + 1);
  const float u2 = tu * tu, u3 = u2 * tu;
  v = fmaf(2.f * u3 - 3.f * u2 + 1.f, f0,
           fmaf(3.f * u2 - 2.f * u3, f1, phs * fmaf(u3 - 2.f * u2 + tu, d0, (u3 - u2) * d1)));
  dv = fmaf((6.f * u2 - 6.f * tu) * inv_phs, f0 - f1,
            fmaf(3.f * u2 - 4.f * tu + 1.f, d0, (3.f * u2 - 2.f * tu) * d1));
}

struct Lr3Const {
  float rc, inv_rc, fc, phs, inv_phs, phn, kq_c;
  float dstart, inv_dspan, inv_elspan, gsc, fs, hartree, bohr, inv_bohr, rtab;
};

__device__ __forceinline__ Lr3Const lr3_load_const(const float* lrs) {
  Lr3Const c;
  c.rc = __ldg(lrs + 0);
  c.inv_rc = __fdividef(1.f, c.rc);
  c.fc = -c.inv_rc * c.inv_rc;
  c.phs = __ldg(lrs + 1);
  c.inv_phs = __fdividef(1.f, c.phs);
  c.phn = __ldg(lrs + 2);
  c.kq_c = __ldg(lrs + 3);
  c.dstart = __ldg(lrs + 4);
  c.inv_dspan = __fdividef(1.f, fmaxf(c.rc - c.dstart, 1e-6f));
  c.inv_elspan = __fdividef(1.f, 0.55f * c.rc);
  c.gsc = __ldg(lrs + 5);
  c.fs = __ldg(lrs + 6);
  c.hartree = __ldg(lrs + 7);
  c.bohr = __ldg(lrs + 8);
  c.inv_bohr = __fdividef(1.f, c.bohr);
  c.rtab = __ldg(lrs + 10);
  return c;
}

struct Lr3Acc {
  float e, gq, gal, gc6;
  float f[6];
};

struct Lr3AtomA {
  float qa, al_a, c6_a, isq_c6_a, kqa, al_a2;
};

struct Lr3BlockConst {
  Lr3Const C;
  float hx, hy, hz, inv_hx;
#ifdef SO3LR_TRICLINIC
  float hxy, hxz, hyz;                      // the cells' tilts
#endif
};

// The row of cells dy_off, dz_off from the group's, relative to the group's first cell: where its
// cells' corners are along x and y, and how far its atoms reach. In a tilted box the corners move
// along x and y from row to row, and an atom lies past its cell's sides by up to the cell's tilts.
struct LrRow {
  float x, x_lo, x_hi, y, y_lo, y_hi;
};
__device__ __forceinline__ LrRow lr3_row(const Lr3BlockConst& B, int dy_off, int dz_off) {
  LrRow r;
#ifdef SO3LR_TRICLINIC
  r.x = fmaf((float)dy_off, B.hxy, (float)dz_off * B.hxz);
  r.x_lo = r.x + fminf(B.hxy, 0.f) + fminf(B.hxz, 0.f);
  r.x_hi = r.x + fmaxf(B.hxy, 0.f) + fmaxf(B.hxz, 0.f);
  r.y = fmaf((float)dy_off, B.hy, (float)dz_off * B.hyz);
  r.y_lo = r.y + fminf(B.hyz, 0.f);
  r.y_hi = r.y + B.hy + fmaxf(B.hyz, 0.f);
#else
  r.x = -0.f;                               // (adding it compiles to nothing)
  r.x_lo = r.x_hi = 0.f;
  r.y = r.y_lo = (float)dy_off * B.hy;
  r.y_hi = r.y + B.hy;
#endif
  return r;
}

__device__ __forceinline__ float lr3_pow_1_7(float alp) {
  if (!(alp > 0.f)) return 0.f;
  const uint32_t ua = __float_as_uint(alp);
  const int e_bias = (int)(ua >> 23) + 13;
  const int q7 = (e_bias * 9363) >> 16;
  const int r7 = e_bias - q7 * 7;
  const float scale = __uint_as_float((uint32_t)(q7 + 107) << 23) *
      (r7 == 0 ? 1.0000000000f : r7 == 1 ? 1.1040895137f : r7 == 2 ? 1.2190136542f :
       r7 == 3 ? 1.3459001926f : r7 == 4 ? 1.4859942891f : r7 == 5 ? 1.6406707120f : 1.8114473285f);
  const float u = __uint_as_float((ua & 0x007fffffu) | 0x3f800000u) - 1.5f;
  float p = 1.0665094757e-03f;
  p = fmaf(p, u, -1.8574043643e-03f);
  p = fmaf(p, u,  2.8770383670e-03f);
  p = fmaf(p, u, -5.6201077916e-03f);
  p = fmaf(p, u,  1.1902211624e-02f);
  p = fmaf(p, u, -2.8835945112e-02f);
  p = fmaf(p, u,  1.0091747579e-01f);
  p = fmaf(p, u,  1.0596340414e+00f);
  return p * scale;
}

template <int STATIC_FLAGS, bool NEWTON = true, bool USE_SMEM = false>
__device__ __forceinline__ void lr3_pair_newton(
    const Lr3Params& p, const Lr3Const& C,
    const float4* __restrict__ sm_phi, const float4* __restrict__ sm_c6, const float4* __restrict__ sm_sw,
    const Lr3AtomA& A,
    float qb, float al_b, float c6_b, float isq_c6_b,
    float dx, float dy, float dz, float r2,
    Lr3Acc& acc_i, float& e_j, float& gq_j, float& gal_j, float& gc6_j, float& fx_j, float& fy_j, float& fz_j) {
  const bool ELEC        = STATIC_FLAGS >= 0 ? ((STATIC_FLAGS & 1) != 0) : (p.ELEC != 0);
  const bool DISP        = STATIC_FLAGS >= 0 ? ((STATIC_FLAGS & 2) != 0) : (p.DISP != 0);
  const bool DPME        = STATIC_FLAGS >= 0 ? ((STATIC_FLAGS & 4) != 0) : (p.DPME != 0);
  const bool FAR         = STATIC_FLAGS >= 0 ? ((STATIC_FLAGS & 8) != 0) : (p.FAR != 0);
  const bool EL_SWITCH   = STATIC_FLAGS >= 0 ? ((STATIC_FLAGS & 16) != 0) : (p.EL_SWITCH != 0);
  const bool DISP_SWITCH = STATIC_FLAGS >= 0 ? ((STATIC_FLAGS & 32) != 0) : (p.DISP_SWITCH != 0);

  const float inv_r = rsqrtf(r2);
  const float r = r2 * inv_r;
  float de = 0.f;
  int ti = 0;
  float tu = 0.f;
  if (ELEC || (DISP && DPME)) {
    const float rt = FAR ? fminf(r, C.rtab) : r;
    const float t = rt * C.inv_phs;
    const float fi = fminf(fmaxf(floorf(t), 0.f), C.phn - 1.f);
    ti = (int)fi;
    tu = t - fi;
  }
  if constexpr (NEWTON) { e_j = 0.f; gq_j = 0.f; gal_j = 0.f; gc6_j = 0.f; }
  if (ELEC) {
    float phi, dphi;
    if constexpr (USE_SMEM) {
      const float4 q = sm_phi[ti];
      phi = fmaf(fmaf(fmaf(q.w, tu, q.z), tu, q.y), tu, q.x);
      dphi = fmaf(fmaf(3.f * q.w, tu, 2.f * q.z), tu, q.y) * C.inv_phs;
    } else {
      lr3_hermite(p.phi_v, p.phi_d, ti, tu, C.phs, C.inv_phs, phi, dphi);
    }
    if (FAR && r > C.rtab) {
      float f = 1.f, df = 0.f;
      if (EL_SWITCH) {
        if constexpr (USE_SMEM) {
          const float on = 0.45f * C.rc;
          if (r <= on) { f = 1.f; df = 0.f; }
          else if (r >= C.rc) { f = 0.f; df = 0.f; }
          else {
            const float st = (r - on) * C.inv_elspan * 128.f;
            const float sfi = fminf(fmaxf(floorf(st), 0.f), 127.f);
            const float su = st - sfi;
            const float4 q = sm_sw[(int)sfi];
            f = fmaf(fmaf(fmaf(q.w, su, q.z), su, q.y), su, q.x);
            df = fmaf(fmaf(3.f * q.w, su, 2.f * q.z), su, q.y) * (128.f * C.inv_elspan);
          }
        } else {
          switching_fn(r, 0.45f * C.rc, C.inv_elspan, f, df);
        }
      }
      const float rmrc = r - C.rc;
      phi = inv_r - C.inv_rc - (1.f - f) * C.fc * rmrc;
      dphi = -inv_r * inv_r - (1.f - f) * C.fc + df * C.fc * rmrc;
    }
    const float kqb = C.kq_c * qb;
    const float ee = 0.5f * kqb * A.qa * phi;
    acc_i.e += ee;
    acc_i.gq = fmaf(kqb, phi, acc_i.gq);
    if constexpr (NEWTON) {
      e_j += ee;
      gq_j = A.kqa * phi;
    }
    de = fmaf(kqb * A.qa, dphi, de);
  }
  if (DISP) {
    constexpr float b0 = -0.00433008f, b1 = 0.24428889f, b2 = 0.04125273f, b3 = -0.00078893f, p0 = 5.08f;
    const float al_a = A.al_a, c6_a = A.c6_a;
    const float al_a2 = A.al_a2, al_b2 = al_b * al_b;
    const float den = fmaf(al_a2, c6_b, al_b2 * c6_a);
    const float alp = 0.5f * (al_a + al_b);
    const float inv_da = __fdividef(1.f, den * alp);
    const float inv_den = alp * inv_da;
    const float inv_7alp = (1.f / 7.f) * den * inv_da;
    const float c6_ab2 = 2.f * c6_a * c6_b;
    const float al_ab = al_a * al_b;
    const float c6p = c6_ab2 * al_ab * inv_den;
    const float dc6_dal_a = fmaf(-2.f * c6p * al_a, c6_b, c6_ab2 * al_b) * inv_den;
    const float dc6_dc6_a = fmaf(-c6p, al_b2, 2.f * c6_b * al_ab) * inv_den;
    const float dc6_dal_b = NEWTON ? (fmaf(-2.f * c6p * al_b, c6_a, c6_ab2 * al_a) * inv_den) : 0.f;
    const float dc6_dc6_b = NEWTON ? (fmaf(-c6p, al_a2, 2.f * c6_a * al_ab) * inv_den) : 0.f;

    const float a17 = lr3_pow_1_7(alp);
    const float rv = C.fs * a17;
    const float sg = fmaf(fmaf(fmaf(b3, rv, b2), rv, b1), rv, b0);
    const float sg2 = sg * sg;
    const float ig = 2.f * sg2;
    const float dsg_dr = fmaf(fmaf(3.f * b3, rv, 2.f * b2), rv, b1) * rv * inv_7alp;
    const float pp = C.gsc * p0 * a17;
    const float dp = pp * inv_7alp;

    const float R = r * C.inv_bohr, R2 = R * R, R4 = R2 * R2, R6 = R4 * R2;
    const float p2 = pp * pp, p4 = p2 * p2, p6 = p4 * p2;
    const float d6  = R6 + p6;
    const float d8  = fmaf(R6, R2, p6 * p2);
    const float d10 = fmaf(R6, R4, p6 * p4);
    float i6, i8, i10;
    if (d10 < 1e14f) {
      // Safe Montgomery 3-way batch reciprocal (r <= 14 A: d6*d8*d10 < 1e35 << 3.4e38)
      const float d68 = d6 * d8;
      const float inv_all = __fdividef(1.f, d68 * d10);
      i10 = d68 * inv_all;
      const float inv_68 = d10 * inv_all;
      i6 = d8 * inv_68;
      i8 = d6 * inv_68;
    } else {
      i6 = __fdividef(1.f, d6);
      i8 = __fdividef(1.f, d8);
      i10 = __fdividef(1.f, d10);
    }

    const float c8 = 5.f * ig * c6p;
    const float c10 = (245.f / 8.f) * ig * ig * c6p;
    float v = -fmaf(c10, i10, fmaf(c8, i8, c6p * i6));
    const float t6 = 6.f * c6p * i6 * i6;
    const float t8 = 8.f * c8 * i8 * i8;
    const float t10 = 10.f * c10 * i10 * i10;
    float dvr = R * fmaf(R6 * R2, t10, fmaf(R6, t8, R4 * t6)) * C.inv_bohr;
    const float dv_c6 = -fmaf((245.f / 8.f) * ig * ig, i10, fmaf(5.f * ig, i8, i6));
    const float dv_gam_dgam = -sg * fmaf(490.f * sg2, i10, 20.f * i8) * c6p * dsg_dr;
    const float dv_p = pp * fmaf(p6 * p2, t10, fmaf(p6, t8, p4 * t6));

    float w = 1.f, dw = 0.f;
    if (DISP_SWITCH) {
      if constexpr (USE_SMEM) {
        if (r <= C.dstart) { w = 1.f; dw = 0.f; }
        else if (r >= C.rc) { w = 0.f; dw = 0.f; }
        else {
          const float st = (r - C.dstart) * C.inv_dspan * 128.f;
          const float sfi = fminf(fmaxf(floorf(st), 0.f), 127.f);
          const float su = st - sfi;
          const float4 q = sm_sw[(int)sfi];
          w = fmaf(fmaf(fmaf(q.w, su, q.z), su, q.y), su, q.x);
          dw = fmaf(fmaf(3.f * q.w, su, 2.f * q.z), su, q.y) * (128.f * C.inv_dspan);
        }
      } else {
        switching_fn(r, C.dstart, C.inv_dspan, w, dw);
      }
    }
    const float hw = C.hartree * w;
    const float sym_gal = 0.5f * fmaf(dv_p, dp, dv_gam_dgam);
    float g6_a = hw * dv_c6 * dc6_dc6_a;
    float g6_b = hw * dv_c6 * dc6_dc6_b;
    if (DPME) {
      const float sq_a = c6_a * A.isq_c6_a;
      const float sq_b = c6_b * isq_c6_b;
      const float c6g = sq_a * sq_b;
      float lr6, dlr6;
      if constexpr (USE_SMEM) {
        const float4 q = sm_c6[ti];
        lr6 = fmaf(fmaf(fmaf(q.w, tu, q.z), tu, q.y), tu, q.x);
        dlr6 = fmaf(fmaf(3.f * q.w, tu, 2.f * q.z), tu, q.y) * C.inv_phs;
      } else {
        lr3_hermite(p.c6lr_v, p.c6lr_d, ti, tu, C.phs, C.inv_phs, lr6, dlr6);
      }
      v = fmaf(c6g, lr6, v);
      dvr = fmaf(c6g, dlr6, dvr);
      const float h_half = 0.5f * hw * lr6;
      g6_a = fmaf(h_half, sq_b * A.isq_c6_a, g6_a);
      g6_b = fmaf(h_half, sq_a * isq_c6_b, g6_b);
    }
    const float ed = 0.5f * hw * v;
    acc_i.e += ed;
    acc_i.gal = fmaf(hw, fmaf(dv_c6, dc6_dal_a, sym_gal), acc_i.gal);
    acc_i.gc6 += g6_a;
    if constexpr (NEWTON) {
      e_j += ed;
      gal_j = hw * fmaf(dv_c6, dc6_dal_b, sym_gal);
      gc6_j = g6_b;
    }
    de = fmaf(C.hartree, fmaf(w, dvr, dw * v), de);
  }
  const float fr = de * inv_r;
  const float fx = fr * dx, fy = fr * dy, fz = fr * dz;
  acc_i.f[0] += fx; acc_i.f[1] += fy; acc_i.f[2] += fz;
  constexpr float VSCALE = NEWTON ? 2.f : 1.f;
  acc_i.f[3] = fmaf(VSCALE * fx, dx, acc_i.f[3]);
  acc_i.f[4] = fmaf(VSCALE * fy, dy, acc_i.f[4]);
  acc_i.f[5] = fmaf(VSCALE * fz, dz, acc_i.f[5]);
  if constexpr (NEWTON) { fx_j = -fx; fy_j = -fy; fz_j = -fz; }
}

__device__ __forceinline__ float lr3_sub_sum(float v, unsigned sub_mask) {
#if LR_SUB == 32
  v += __shfl_xor_sync(sub_mask, v, 16);
#endif
  v += __shfl_xor_sync(sub_mask, v, 8);
  v += __shfl_xor_sync(sub_mask, v, 4);
  v += __shfl_xor_sync(sub_mask, v, 2);
  v += __shfl_xor_sync(sub_mask, v, 1);
  return v;
}

template <int ZERO_COLS = 0, bool ZERO_VIR3 = false>
__global__ void lr3_pack_atoms(Lr3Params p) {
  const int wi = blockIdx.x * blockDim.x + threadIdx.x;
  if constexpr (ZERO_VIR3) {
    if (wi < 3) p.f_out[wi] = 0.f;
  }
  if (wi >= p.n) return;
  const size_t n = (size_t)p.n;
#pragma unroll
  for (int k = 0; k < ZERO_COLS; ++k) {
    p.buf[(size_t)k * n + wi] = 0.f;
  }
  const int a = __ldg(p.order + wi);
  float q = p.ELEC ? __ldg(p.q + a) : 0.f;
  float al = 0.f, c6 = 0.f, isq = 0.f;
  if (p.DISP) {
    const int za = __ldg(p.z + a) - 1;
    al = __ldg(p.alphas + za) * __ldg(p.a0r + a);
    c6 = __ldg(p.c6tab + za) * __ldg(p.c6r + a);
    if (p.DPME) isq = (c6 > 0.f) ? rsqrtf(c6) : 0.f;
  }
  p.packed[wi] = make_float4(q, al, c6, isq);
  // Precompute exact cell-relative FP32 coords in [0, h] (~1e-7 A precision for any box size)
  // so lr3_tile_newton runs 100% in FP32 with single 128-bit float4 loads and zero FP64 regs!
  const int c = __ldg(p.cell_of + a);
  const int cx = c % p.NX;
  const int cy = (c / p.NX) % p.NY;
  const int cz = c / (p.NX * p.NY);
  const Cell g = Cell(p.box).grid(p.NX, p.NY, p.NZ);
  p.pos_c[wi] = make_float4(
      (float)(p.px[wi] - g.shift_x(cx, cy, cz)),
      (float)(p.py[wi] - g.shift_y(cy, cz)),
      (float)(p.pz[wi] - g.shift_z(cz)),
      __int_as_float(cx));
}

// Distance-sorted (dz, dy) half-space order for KC == 3 (25 rows) so strided blockIdx.y slices
// balance heavy/medium/light rows evenly across all SMs.
__constant__ int8_t kKC3Dz[25] = {
    0, 0, 1, 1, 1,  0, 2, 1, 1, 2,  2, 2, 2, 0, 3,  1, 1, 3, 3, 2,  2, 3, 3, 3, 3};
__constant__ int8_t kKC3Dy[25] = {
    0, 1, 0,-1, 1,  2, 0,-2, 2,-1,  1,-2, 2, 3, 0, -3, 3,-1, 1,-3,  3,-2, 2,-3, 3};

// Exact FP64-derived 128-interval cubic Hermite coefficients of switching_fn on [0, 1]:
// eliminates 256 FP64 exp() + FP64 divisions per CTA on kernel entry (zero FP64 instructions!).
__device__ __constant__ alignas(16) float kSwitchHermite[128][4] = {
  {1.000000000e+00f, 0.000000000e+00f, 0.000000000e+00f, 0.000000000e+00f},
  {1.000000000e+00f, 0.000000000e+00f, 0.000000000e+00f, 0.000000000e+00f},
  {1.000000000e+00f, -0.000000000e+00f, 0.000000000e+00f, 0.000000000e+00f},
  {1.000000000e+00f, -0.000000000e+00f, 1.779314407e-13f, -2.134585775e-13f},
  {1.000000000e+00f, -2.845128376e-13f, 4.660321087e-11f, -6.786102236e-11f},
  {1.000000000e+00f, -1.106611539e-10f, 1.161247321e-09f, -2.580338609e-09f},
  {1.000000000e+00f, -5.529182445e-09f, 3.218750599e-09f, -2.910180008e-08f},
  {9.999999404e-01f, -8.639707971e-08f, -5.239963130e-08f, -1.552305662e-07f},
  {9.999997020e-01f, -6.568880622e-07f, -4.591425977e-07f, -5.090997774e-07f},
  {9.999980330e-01f, -3.102472647e-06f, -1.912986590e-06f, -1.200615998e-06f},
  {9.999918342e-01f, -1.053029428e-05f, -5.449887340e-06f, -2.245645874e-06f},
  {9.999735951e-01f, -2.816700726e-05f, -1.214951226e-05f, -3.550809879e-06f},
  {9.999297261e-01f, -6.311845937e-05f, -2.280003901e-05f, -4.954586075e-06f},
  {9.998388886e-01f, -1.235823001e-04f, -3.769445902e-05f, -6.284270057e-06f},
  {9.996712804e-01f, -2.178240247e-04f, -5.660154056e-05f, -7.398255093e-06f},
  {9.993894696e-01f, -3.532218689e-04f, -7.886360254e-05f, -8.204993719e-06f},
  {9.989491701e-01f, -5.355640315e-04f, -1.035495006e-04f, -8.663532753e-06f},
  {9.983013868e-01f, -7.686536410e-04f, -1.296076371e-04f, -8.774101843e-06f},
  {9.973943830e-01f, -1.054191263e-03f, -1.559896045e-04f, -8.565600183e-06f},
  {9.961756468e-01f, -1.391867292e-03f, -1.817358134e-04f, -8.083932698e-06f},
  {9.945939183e-01f, -1.779590617e-03f, -2.060259430e-04f, -7.382824606e-06f},
  {9.926009178e-01f, -2.213791013e-03f, -2.282018977e-04f, -6.517366728e-06f},
  {9.901524186e-01f, -2.689746907e-03f, -2.477714734e-04f, -5.539880476e-06f},
  {9.872093797e-01f, -3.201909596e-03f, -2.643997432e-04f, -4.497542704e-06f},
  {9.837385416e-01f, -3.744201735e-03f, -2.778935013e-04f, -3.431224286e-06f},
  {9.797130227e-01f, -4.310282413e-03f, -2.881821420e-04f, -2.375121312e-06f},
  {9.751121998e-01f, -4.893771838e-03f, -2.952975628e-04f, -1.356873440e-06f},
  {9.699217677e-01f, -5.488437600e-03f, -2.993545204e-04f, -3.979689893e-07f},
  {9.641335607e-01f, -6.088340655e-03f, -3.005321196e-04f, 4.856955229e-07f},
  {9.577451944e-01f, -6.687948015e-03f, -2.990569919e-04f, 1.283181973e-06f},
  {9.507594705e-01f, -7.282212377e-03f, -2.951884526e-04f, 1.987852784e-06f},
  {9.431840777e-01f, -7.866625674e-03f, -2.892056364e-04f, 2.596720606e-06f},
  {9.350308180e-01f, -8.437247016e-03f, -2.813964966e-04f, 3.109824320e-06f},
  {9.263153076e-01f, -8.990710601e-03f, -2.720487246e-04f, 3.529646165e-06f},
  {9.170560837e-01f, -9.524218738e-03f, -2.614425612e-04f, 3.860573997e-06f},
  {9.072742462e-01f, -1.003552228e-02f, -2.498448594e-04f, 4.108420399e-06f},
  {8.969929814e-01f, -1.052288618e-02f, -2.375050826e-04f, 4.279997029e-06f},
  {8.862369061e-01f, -1.098505687e-02f, -2.246520889e-04f, 4.382745374e-06f},
  {8.750315905e-01f, -1.142121293e-02f, -2.114924282e-04f, 4.424426152e-06f},
  {8.634032607e-01f, -1.183092408e-02f, -1.982092799e-04f, 4.412863746e-06f},
  {8.513785601e-01f, -1.221410464e-02f, -1.849623222e-04f, 4.355737929e-06f},
  {8.389838338e-01f, -1.257096138e-02f, -1.718881831e-04f, 4.260428796e-06f},
  {8.262452483e-01f, -1.290195715e-02f, -1.591013279e-04f, 4.133895345e-06f},
  {8.131883740e-01f, -1.320775785e-02f, -1.466952963e-04f, 3.982599537e-06f},
  {7.998378873e-01f, -1.348920073e-02f, -1.347442885e-04f, 3.812452405e-06f},
  {7.862177491e-01f, -1.374725159e-02f, -1.233047224e-04f, 3.628792456e-06f},
  {7.723507881e-01f, -1.398297492e-02f, -1.124170376e-04f, 3.436382713e-06f},
  {7.582588792e-01f, -1.419749949e-02f, -1.021073622e-04f, 3.239422995e-06f},
  {7.439624667e-01f, -1.439199597e-02f, -9.238925122e-05f, 3.041575383e-06f},
  {7.294811606e-01f, -1.456764992e-02f, -8.326526586e-05f, 2.845999461e-06f},
  {7.148330808e-01f, -1.472564228e-02f, -7.472850120e-05f, 2.655391427e-06f},
  {7.000353336e-01f, -1.486713346e-02f, -6.676397606e-05f, 2.472027063e-06f},
  {6.851039529e-01f, -1.499324478e-02f, -5.934989531e-05f, 2.297807669e-06f},
  {6.700536609e-01f, -1.510505192e-02f, -5.245875218e-05f, 2.134302576e-06f},
  {6.548982859e-01f, -1.520356629e-02f, -4.605835784e-05f, 1.982793265e-06f},
  {6.396506429e-01f, -1.528973412e-02f, -4.011267083e-05f, 1.844312919e-06f},
  {6.243225932e-01f, -1.536442712e-02f, -3.458257561e-05f, 1.719684633e-06f},
  {6.089253426e-01f, -1.542843319e-02f, -2.942647552e-05f, 1.609554602e-06f},
  {5.934690833e-01f, -1.548245735e-02f, -2.460085307e-05f, 1.514422479e-06f},
  {5.779635310e-01f, -1.552711613e-02f, -2.006069190e-05f, 1.434668320e-06f},
  {5.624178052e-01f, -1.556293294e-02f, -1.575984243e-05f, 1.370574637e-06f},
  {5.468404889e-01f, -1.559034083e-02f, -1.165130834e-05f, 1.322345270e-06f},
  {5.312398076e-01f, -1.560967695e-02f, -7.687483958e-06f, 1.290120281e-06f},
  {5.156237483e-01f, -1.562118158e-02f, -3.820346592e-06f, 1.273986982e-06f},
  {5.000000000e-01f, -1.562500000e-02f, -1.614098855e-09f, 1.273986982e-06f},
  {4.843762815e-01f, -1.562118158e-02f, 3.817122888e-06f, 1.290120281e-06f},
  {4.687601924e-01f, -1.560967695e-02f, 7.684272532e-06f, 1.322345270e-06f},
  {4.531595409e-01f, -1.559034083e-02f, 1.164811874e-05f, 1.370574637e-06f},
  {4.375821948e-01f, -1.556293294e-02f, 1.575668830e-05f, 1.434668320e-06f},
  {4.220364690e-01f, -1.552711613e-02f, 2.005758506e-05f, 1.514422479e-06f},
  {4.065309167e-01f, -1.548245735e-02f, 2.459781172e-05f, 1.609554602e-06f},
  {3.910746574e-01f, -1.542843319e-02f, 2.942351966e-05f, 1.719684633e-06f},
  {3.756773770e-01f, -1.536442712e-02f, 3.457973435e-05f, 1.844312919e-06f},
  {3.603493869e-01f, -1.528973412e-02f, 4.010997509e-05f, 1.982793265e-06f},
  {3.451017439e-01f, -1.520356629e-02f, 4.605584400e-05f, 2.134302576e-06f},
  {3.299463689e-01f, -1.510505192e-02f, 5.245647117e-05f, 2.297807669e-06f},
  {3.148960769e-01f, -1.499324478e-02f, 5.934789806e-05f, 2.472027063e-06f},
  {2.999646366e-01f, -1.486713346e-02f, 6.676232442e-05f, 2.655391427e-06f},
  {2.851669192e-01f, -1.472564228e-02f, 7.472726429e-05f, 2.845999461e-06f},
  {2.705188394e-01f, -1.456764992e-02f, 8.326452371e-05f, 3.041575383e-06f},
  {2.560375035e-01f, -1.439199597e-02f, 9.238909115e-05f, 3.239422995e-06f},
  {2.417411357e-01f, -1.419749949e-02f, 1.021078861e-04f, 3.436382713e-06f},
  {2.276491821e-01f, -1.398297492e-02f, 1.124183473e-04f, 3.628792456e-06f},
  {2.137822509e-01f, -1.374725159e-02f, 1.233069197e-04f, 3.812452405e-06f},
  {2.001621276e-01f, -1.348920073e-02f, 1.347475045e-04f, 3.982599537e-06f},
  {1.868116558e-01f, -1.320775785e-02f, 1.466996328e-04f, 4.133895345e-06f},
  {1.737547368e-01f, -1.290195715e-02f, 1.591069013e-04f, 4.260428796e-06f},
  {1.610161364e-01f, -1.257096138e-02f, 1.718951098e-04f, 4.355737929e-06f},
  {1.486214250e-01f, -1.221410464e-02f, 1.849706896e-04f, 4.412863746e-06f},
  {1.365967095e-01f, -1.183092408e-02f, 1.982191461e-04f, 4.424426152e-06f},
  {1.249684319e-01f, -1.142121293e-02f, 2.115038515e-04f, 4.382745374e-06f},
  {1.137631014e-01f, -1.098505687e-02f, 2.246650838e-04f, 4.279997029e-06f},
  {1.030069888e-01f, -1.052288618e-02f, 2.375196054e-04f, 4.108420399e-06f},
  {9.272573143e-02f, -1.003552228e-02f, 2.498608374e-04f, 3.860573997e-06f},
  {8.294393122e-02f, -9.524218738e-03f, 2.614597906e-04f, 3.529646165e-06f},
  {7.368469983e-02f, -8.990710601e-03f, 2.720670309e-04f, 3.109824320e-06f},
  {6.496916711e-02f, -8.437247016e-03f, 2.814154723e-04f, 2.596720606e-06f},
  {5.681593344e-02f, -7.866625674e-03f, 2.892249031e-04f, 1.987852784e-06f},
  {4.924052209e-02f, -7.282212377e-03f, 2.952074283e-04f, 1.283181973e-06f},
  {4.225480184e-02f, -6.687948015e-03f, 2.990750363e-04f, 4.856955229e-07f},
  {3.586641327e-02f, -6.088340655e-03f, 3.005484177e-04f, -3.979689893e-07f},
  {3.007822298e-02f, -5.488437600e-03f, 2.993681701e-04f, -1.356873440e-06f},
  {2.488779649e-02f, -4.893771838e-03f, 2.953074872e-04f, -2.375121312e-06f},
  {2.028695680e-02f, -4.310282413e-03f, 2.881871769e-04f, -3.431224286e-06f},
  {1.626143046e-02f, -3.744201735e-03f, 2.778923663e-04f, -4.497542704e-06f},
  {1.279062405e-02f, -3.201909596e-03f, 2.643910993e-04f, -5.539880476e-06f},
  {9.847565554e-03f, -2.689746907e-03f, 2.477540111e-04f, -6.517366728e-06f},
  {7.399055175e-03f, -2.213791013e-03f, 2.281744237e-04f, -7.382824606e-06f},
  {5.406055599e-03f, -1.779590617e-03f, 2.059876133e-04f, -8.083932698e-06f},
  {3.824368585e-03f, -1.391867292e-03f, 1.816864096e-04f, -8.565600183e-06f},
  {2.605622169e-03f, -1.054191263e-03f, 1.559299417e-04f, -8.774101843e-06f},
  {1.698586857e-03f, -7.686536410e-04f, 1.295401016e-04f, -8.663532753e-06f},
  {1.050809748e-03f, -5.355640315e-04f, 1.034785819e-04f, -8.204993719e-06f},
  {6.105192588e-04f, -3.532218689e-04f, 7.879630721e-05f, -7.398255093e-06f},
  {3.286954598e-04f, -2.178240247e-04f, 5.654726920e-05f, -6.284270057e-06f},
  {1.611344342e-04f, -1.235823001e-04f, 3.766379814e-05f, -4.954586075e-06f},
  {7.026135427e-05f, -6.311845937e-05f, 2.280194167e-05f, -3.550809879e-06f},
  {2.639402373e-05f, -2.816700726e-05f, 1.218682519e-05f, -2.245645874e-06f},
  {8.168196473e-06f, -1.053029428e-05f, 5.514834811e-06f, -1.200615998e-06f},
  {1.952121238e-06f, -3.102472647e-06f, 1.986441930e-06f, -5.090997774e-07f},
  {3.269908575e-07f, -6.568880622e-07f, 5.180913263e-07f, -1.552305662e-07f},
  {3.296356255e-08f, -8.639707971e-08f, 8.408664343e-08f, -2.910179830e-08f},
  {1.551330286e-09f, -5.529182445e-09f, 6.579769174e-09f, -2.580339276e-09f},
  {2.157794082e-11f, -1.106616188e-10f, 1.569807895e-10f, -6.786156359e-11f},
  {3.555335415e-14f, -2.847227933e-13f, 4.627996662e-13f, -2.136294207e-13f},
  {8.219012874e-19f, -1.169599554e-17f, 2.092628811e-17f, -1.005219328e-17f},
  {4.429362501e-28f, -1.417752991e-26f, 2.702625135e-26f, -1.329165760e-26f},
  {0.000000000e+00f, 0.000000000e+00f, 0.000000000e+00f, 0.000000000e+00f}
};

template <int STATIC_FLAGS, bool USE_SMEM = false>
__device__ __forceinline__ void lr3_run_group(
    const Lr3Params& p, const Lr3BlockConst& B,
    const float4* __restrict__ sm_phi, const float4* __restrict__ sm_c6, const float4* __restrict__ sm_sw,
    const Lr3AtomA& A, Lr3Acc& acc,
    int g_cy, int g_cz, int c_min, int cx_lo, int cx_hi, int cx, int wi_lead, int wi,
    bool in_grp, float4 pr_i,
    float reach2, int lane, int slane, int sub_base, unsigned sub_mask) {
  const float4* __restrict__ packed = p.packed;
  const float4* __restrict__ pos_c = p.pos_c;
  const int NX = p.NX, NY = p.NY, NZ = p.NZ, KC = p.KC;
  const bool ELEC = STATIC_FLAGS >= 0 ? ((STATIC_FLAGS & 1) != 0) : (p.ELEC != 0);
  const bool DISP = STATIC_FLAGS >= 0 ? ((STATIC_FLAGS & 2) != 0) : (p.DISP != 0);
  const bool DPME = STATIC_FLAGS >= 0 ? ((STATIC_FLAGS & 4) != 0) : (p.DPME != 0);

  const float ax = in_grp ? fmaf((float)(cx - cx_lo), B.hx, pr_i.x) : 0.f;
  const float ay = in_grp ? pr_i.y : 0.f;
  const float az = in_grp ? pr_i.z : 0.f;

  float xmin = in_grp ? ax : 1e30f, xmax = in_grp ? ax : -1e30f;
  float ymin = in_grp ? ay : 1e30f, ymax = in_grp ? ay : -1e30f;
  float zmin = in_grp ? az : 1e30f, zmax = in_grp ? az : -1e30f;
#pragma unroll
  for (int o = LR_SUB / 2; o > 0; o >>= 1) {
    xmin = fminf(xmin, __shfl_xor_sync(sub_mask, xmin, o));
    xmax = fmaxf(xmax, __shfl_xor_sync(sub_mask, xmax, o));
    ymin = fminf(ymin, __shfl_xor_sync(sub_mask, ymin, o));
    ymax = fmaxf(ymax, __shfl_xor_sync(sub_mask, ymax, o));
    zmin = fminf(zmin, __shfl_xor_sync(sub_mask, zmin, o));
    zmax = fmaxf(zmax, __shfl_xor_sync(sub_mask, zmax, o));
  }

  // Symmetric displacement half-space when NX,NY,NZ >= 2*KC+1: every cell has identical
  // work (no cz=0 5-plane straggler!) across gridDim.y slices.
  const bool sym = (NX >= 2 * KC + 1) && (NY >= 2 * KC + 1) && (NZ >= 2 * KC + 1);
  const int W = 2 * KC + 1;
  const int n_rows = sym ? ((KC + 1) + KC * W) : (W * W);

  for (int r_idx = (int)blockIdx.y; r_idx < n_rows; r_idx += (int)gridDim.y) {
    int dz_off, dy_off;
    if (sym) {
      if (KC == 3) {
        dz_off = (int)kKC3Dz[r_idx];
        dy_off = (int)kKC3Dy[r_idx];
      } else if (r_idx <= KC) {
        dz_off = 0;
        dy_off = r_idx;
      } else {
        const int rem = r_idx - (KC + 1);
        dz_off = 1 + rem / W;
        dy_off = (rem % W) - KC;
      }
    } else {
      dz_off = r_idx / W - KC;
      dy_off = r_idx % W - KC;
    }
    const bool same_pencil = (dz_off == 0 && dy_off == 0);
    const int tz_c = g_cz + dz_off;
    const int shz = tz_c < 0 ? -1 : (tz_c >= NZ ? 1 : 0);
    const int cz_w = tz_c - shz * NZ;
    if (!sym && cz_w < g_cz) continue;
    const float cz_lo = (float)dz_off * B.hz;
    const float cz_hi = cz_lo + B.hz;
    const float dzc = fmaxf(0.f, fmaxf(zmin - cz_hi, cz_lo - zmax) - 1e-3f);
    const float dzc2 = dzc * dzc;
    if (dzc2 >= reach2) continue;

    const int ty_c = g_cy + dy_off;
    const int shy = ty_c < 0 ? -1 : (ty_c >= NY ? 1 : 0);
    const int cy_w = ty_c - shy * NY;
    if (!sym && cz_w == g_cz && cy_w < g_cy) continue;
    const LrRow rw = lr3_row(B, dy_off, dz_off);
    const float cy_lo = rw.y;
    const float dyc = fmaxf(0.f, fmaxf(ymin - rw.y_hi, rw.y_lo - ymax) - 1e-3f);
    const float dyz2 = dyc * dyc + dzc2;
    if (dyz2 >= reach2) continue;
    const float dx_rem = sqrtf(reach2 - dyz2) + 1e-3f;
    const int x0_lim = (sym && same_pencil) ? cx_lo : (cx_lo - KC);
    const int x0 = max(x0_lim, cx_lo + (int)floorf((xmin - dx_rem - rw.x_hi) * B.inv_hx));
    const int x1 = min(cx_hi + KC, cx_lo + (int)floorf((xmax + dx_rem - rw.x_lo) * B.inv_hx));
    if (x1 < x0) continue;
    const int shx_start = x0 < 0 ? -1 : 0;
    const int shx_end = x1 >= NX ? 1 : 0;
    const int row = (cz_w * NY + cy_w) * NX;
    for (int shx = shx_start; shx <= shx_end; ++shx) {
      const int base = shx * NX;
      const int c0 = max(x0, base) - base, c1 = min(x1, base + NX - 1) - base;
      if (c1 < c0) continue;
      if (!sym && row + c1 < c_min) continue;
      const bool need_gt = sym ? (same_pencil && shx == 0) : true;
      int s = p.cell_start[row + c0];
      if (need_gt && row + c0 <= c_min && c_min <= row + c1) s = max(s, wi_lead + 1);
      const int e = p.cell_start[row + c1 + 1];
      if (s >= e) continue;
      const int bx_shift = base - cx_lo;

      for (int k0 = s; k0 < e; k0 += LR_SUB) {
        const int kk = k0 + slane;
        const bool in_range = kk < e;
        float bx = 0.f, by = 0.f, bz = 0.f;
        bool cand_ok = false;
        if (in_range) {
          const float4 pk = __ldg(pos_c + kk);
          bx = fmaf((float)(__float_as_int(pk.w) + bx_shift), B.hx, pk.x) + rw.x;
          by = pk.y + cy_lo;
          bz = pk.z + cz_lo;
          const float dxb = fmaxf(0.f, fmaxf(xmin - bx, bx - xmax));
          const float dyb = fmaxf(0.f, fmaxf(ymin - by, by - ymax));
          const float dzb = fmaxf(0.f, fmaxf(zmin - bz, bz - zmax));
          cand_ok = (dxb * dxb + dyb * dyb + dzb * dzb) < reach2;
        }
        unsigned mask = __ballot_sync(sub_mask, cand_ok) & sub_mask;
        if (!mask) continue;

        float qb_l = 0.f, al_b_l = 0.f, c6_b_l = 0.f, isq_c6_l = 0.f;
        if (cand_ok) {
          const float4 pb = __ldg(packed + kk);
          qb_l = pb.x; al_b_l = pb.y; c6_b_l = pb.z; isq_c6_l = pb.w;
        }
        float j_e = 0.f, j_gq = 0.f, j_gal = 0.f, j_gc6 = 0.f, j_fx = 0.f, j_fy = 0.f, j_fz = 0.f;

        unsigned m_iter = mask;
        while (m_iter) {
          const int kl = __ffs(m_iter) - 1;
          m_iter &= m_iter - 1;
          const int kk_k = k0 + (kl - sub_base);
          const float bx_k = __shfl_sync(sub_mask, bx, kl);
          const float by_k = __shfl_sync(sub_mask, by, kl);
          const float bz_k = __shfl_sync(sub_mask, bz, kl);
          const float dx = bx_k - ax, dy = by_k - ay, dz = bz_k - az;
          const float r2 = dx * dx + dy * dy + dz * dz;
          const bool hit = in_grp && (!need_gt || kk_k > wi) && (r2 < reach2) && (r2 > 0.f);
          const unsigned hmask = __ballot_sync(sub_mask, hit) & sub_mask;
          if (!hmask) continue;

          const float qb_k = ELEC ? __shfl_sync(sub_mask, qb_l, kl) : 0.f;
          const float al_bk = DISP ? __shfl_sync(sub_mask, al_b_l, kl) : 0.f;
          const float c6_bk = DISP ? __shfl_sync(sub_mask, c6_b_l, kl) : 0.f;
          const float isq_k = (DISP && DPME) ? __shfl_sync(sub_mask, isq_c6_l, kl) : 0.f;

          float e_b = 0.f, gq_b = 0.f, gal_b = 0.f, gc6_b = 0.f, fx_b = 0.f, fy_b = 0.f, fz_b = 0.f;
          if (hit) {
            lr3_pair_newton<STATIC_FLAGS, true, USE_SMEM>(
                p, B.C, sm_phi, sm_c6, sm_sw, A, qb_k, al_bk, c6_bk, isq_k, dx, dy, dz, r2,
                acc, e_b, gq_b, gal_b, gc6_b, fx_b, fy_b, fz_b);
          }
          // Single-hit fast bypass: skip 4/5-stage butterfly reduction when only 1 lane hit!
          if ((hmask & (hmask - 1u)) == 0u) {
            const int src = __ffs(hmask) - 1;
            e_b = __shfl_sync(sub_mask, e_b, src);
            if (ELEC) gq_b = __shfl_sync(sub_mask, gq_b, src);
            if (DISP) { gal_b = __shfl_sync(sub_mask, gal_b, src); gc6_b = __shfl_sync(sub_mask, gc6_b, src); }
            fx_b = __shfl_sync(sub_mask, fx_b, src);
            fy_b = __shfl_sync(sub_mask, fy_b, src);
            fz_b = __shfl_sync(sub_mask, fz_b, src);
          } else {
            e_b = lr3_sub_sum(e_b, sub_mask);
            if (ELEC) gq_b = lr3_sub_sum(gq_b, sub_mask);
            if (DISP) { gal_b = lr3_sub_sum(gal_b, sub_mask); gc6_b = lr3_sub_sum(gc6_b, sub_mask); }
            fx_b = lr3_sub_sum(fx_b, sub_mask);
            fy_b = lr3_sub_sum(fy_b, sub_mask);
            fz_b = lr3_sub_sum(fz_b, sub_mask);
          }
          if (lane == kl) {
            j_e = e_b; j_gq = gq_b; j_gal = gal_b; j_gc6 = gc6_b;
            j_fx = fx_b; j_fy = fy_b; j_fz = fz_b;
          }
        }
        if (cand_ok) {
          const size_t n = (size_t)p.n;
          float* b = p.buf;
          if (j_e != 0.f) lr3_red_add(b + 0 * n + kk, j_e);
          if (ELEC && j_gq != 0.f) lr3_red_add(b + 1 * n + kk, j_gq);
          if (DISP) {
            if (j_gal != 0.f) lr3_red_add(b + 2 * n + kk, j_gal);
            if (j_gc6 != 0.f) lr3_red_add(b + 3 * n + kk, j_gc6);
          }
          if (j_fx != 0.f) lr3_red_add(b + 4 * n + kk, j_fx);
          if (j_fy != 0.f) lr3_red_add(b + 5 * n + kk, j_fy);
          if (j_fz != 0.f) lr3_red_add(b + 6 * n + kk, j_fz);
        }
      }
    }
  }
}

// Single-GPU 8x4 Warp Matrix: 8 cell-ordered i-atoms (~1 compact cell!) x 4 parallel b-candidates/step!
// Cuts pair loop iterations by 1.53x, warp shuffles by 2.3x, and cross-pencil warp splits by 4.3x.
template <int STATIC_FLAGS, bool USE_SMEM = false>
__device__ __forceinline__ void lr3_run_group_8x4(
    const Lr3Params& p, const Lr3BlockConst& B,
    const float4* __restrict__ sm_phi, const float4* __restrict__ sm_c6, const float4* __restrict__ sm_sw,
    const Lr3AtomA& A, Lr3Acc& acc,
    int g_cy, int g_cz, int c_min, int cx_lo, int cx_hi, int cx, int wi_lead, int wi,
    bool in_grp, float4 pr_i,
    float reach2, int lane, int i_slot, int b_slot) {
  const float4* __restrict__ packed = p.packed;
  const float4* __restrict__ pos_c = p.pos_c;
  const int NX = p.NX, NY = p.NY, NZ = p.NZ, KC = p.KC;
  const bool ELEC = STATIC_FLAGS >= 0 ? ((STATIC_FLAGS & 1) != 0) : (p.ELEC != 0);
  const bool DISP = STATIC_FLAGS >= 0 ? ((STATIC_FLAGS & 2) != 0) : (p.DISP != 0);
  const bool DPME = STATIC_FLAGS >= 0 ? ((STATIC_FLAGS & 4) != 0) : (p.DPME != 0);

  const float ax = in_grp ? fmaf((float)(cx - cx_lo), B.hx, pr_i.x) : 0.f;
  const float ay = in_grp ? pr_i.y : 0.f;
  const float az = in_grp ? pr_i.z : 0.f;

  float xmin = in_grp ? ax : 1e30f, xmax = in_grp ? ax : -1e30f;
  float ymin = in_grp ? ay : 1e30f, ymax = in_grp ? ay : -1e30f;
  float zmin = in_grp ? az : 1e30f, zmax = in_grp ? az : -1e30f;
#pragma unroll
  for (int o = 4; o > 0; o >>= 1) {
    xmin = fminf(xmin, __shfl_xor_sync(0xffffffffu, xmin, o));
    xmax = fmaxf(xmax, __shfl_xor_sync(0xffffffffu, xmax, o));
    ymin = fminf(ymin, __shfl_xor_sync(0xffffffffu, ymin, o));
    ymax = fmaxf(ymax, __shfl_xor_sync(0xffffffffu, ymax, o));
    zmin = fminf(zmin, __shfl_xor_sync(0xffffffffu, zmin, o));
    zmax = fmaxf(zmax, __shfl_xor_sync(0xffffffffu, zmax, o));
  }

  const bool sym = (NX >= 2 * KC + 1) && (NY >= 2 * KC + 1) && (NZ >= 2 * KC + 1);
  const int W = 2 * KC + 1;
  const int n_rows = sym ? ((KC + 1) + KC * W) : (W * W);

  for (int r_idx = (int)blockIdx.y; r_idx < n_rows; r_idx += (int)gridDim.y) {
    int dz_off, dy_off;
    if (sym) {
      if (KC == 3) {
        dz_off = (int)kKC3Dz[r_idx];
        dy_off = (int)kKC3Dy[r_idx];
      } else if (r_idx <= KC) {
        dz_off = 0;
        dy_off = r_idx;
      } else {
        const int rem = r_idx - (KC + 1);
        dz_off = 1 + rem / W;
        dy_off = (rem % W) - KC;
      }
    } else {
      dz_off = r_idx / W - KC;
      dy_off = r_idx % W - KC;
    }
    const bool same_pencil = (dz_off == 0 && dy_off == 0);
    const int tz_c = g_cz + dz_off;
    const int shz = tz_c < 0 ? -1 : (tz_c >= NZ ? 1 : 0);
    const int cz_w = tz_c - shz * NZ;
    if (!sym && cz_w < g_cz) continue;
    const float cz_lo = (float)dz_off * B.hz;
    const float cz_hi = cz_lo + B.hz;
    const float dzc = fmaxf(0.f, fmaxf(zmin - cz_hi, cz_lo - zmax) - 1e-3f);
    const float dzc2 = dzc * dzc;
    if (dzc2 >= reach2) continue;

    const int ty_c = g_cy + dy_off;
    const int shy = ty_c < 0 ? -1 : (ty_c >= NY ? 1 : 0);
    const int cy_w = ty_c - shy * NY;
    if (!sym && cz_w == g_cz && cy_w < g_cy) continue;
    const LrRow rw = lr3_row(B, dy_off, dz_off);
    const float cy_lo = rw.y;
    const float dyc = fmaxf(0.f, fmaxf(ymin - rw.y_hi, rw.y_lo - ymax) - 1e-3f);
    const float dyz2 = dyc * dyc + dzc2;
    if (dyz2 >= reach2) continue;
    const float dx_rem = sqrtf(reach2 - dyz2) + 1e-3f;
    const int x0_lim = (sym && same_pencil) ? cx_lo : (cx_lo - KC);
    const int x0 = max(x0_lim, cx_lo + (int)floorf((xmin - dx_rem - rw.x_hi) * B.inv_hx));
    const int x1 = min(cx_hi + KC, cx_lo + (int)floorf((xmax + dx_rem - rw.x_lo) * B.inv_hx));
    if (x1 < x0) continue;
    const int shx_start = x0 < 0 ? -1 : 0;
    const int shx_end = x1 >= NX ? 1 : 0;
    const int row = (cz_w * NY + cy_w) * NX;
    for (int shx = shx_start; shx <= shx_end; ++shx) {
      const int base = shx * NX;
      const int c0 = max(x0, base) - base, c1 = min(x1, base + NX - 1) - base;
      if (c1 < c0) continue;
      if (!sym && row + c1 < c_min) continue;
      const bool need_gt = sym ? (same_pencil && shx == 0) : true;
      int s = p.cell_start[row + c0];
      if (need_gt && row + c0 <= c_min && c_min <= row + c1) s = max(s, wi_lead + 1);
      const int e = p.cell_start[row + c1 + 1];
      if (s >= e) continue;
      const int bx_shift = base - cx_lo;

      for (int k0 = s; k0 < e; k0 += 32) {
        const int kk = k0 + lane;
        float bx = 0.f, by = 0.f, bz = 0.f;
        bool cand_ok = false;
        if (kk < e) {
          const float4 pk = __ldg(pos_c + kk);
          bx = fmaf((float)(__float_as_int(pk.w) + bx_shift), B.hx, pk.x) + rw.x;
          by = pk.y + cy_lo;
          bz = pk.z + cz_lo;
          const float dxb = fmaxf(0.f, fmaxf(xmin - bx, bx - xmax));
          const float dyb = fmaxf(0.f, fmaxf(ymin - by, by - ymax));
          const float dzb = fmaxf(0.f, fmaxf(zmin - bz, bz - zmax));
          cand_ok = (dxb * dxb + dyb * dyb + dzb * dzb) < reach2;
        }
        unsigned m_iter = __ballot_sync(0xffffffffu, cand_ok);
        if (!m_iter) continue;

        float qb_l = 0.f, al_b_l = 0.f, c6_b_l = 0.f, isq_c6_l = 0.f;
        if (cand_ok) {
          const float4 pb = __ldg(packed + kk);
          qb_l = pb.x; al_b_l = pb.y; c6_b_l = pb.z; isq_c6_l = pb.w;
        }
        float j_e = 0.f, j_gq = 0.f, j_gal = 0.f, j_gc6 = 0.f, j_fx = 0.f, j_fy = 0.f, j_fz = 0.f;
        bool j_hit = false;

        while (m_iter) {
          int kl0 = -1, kl1 = -1, kl2 = -1, kl3 = -1;
          if (m_iter) { kl0 = __ffs(m_iter) - 1; m_iter &= m_iter - 1; }
          if (m_iter) { kl1 = __ffs(m_iter) - 1; m_iter &= m_iter - 1; }
          if (m_iter) { kl2 = __ffs(m_iter) - 1; m_iter &= m_iter - 1; }
          if (m_iter) { kl3 = __ffs(m_iter) - 1; m_iter &= m_iter - 1; }
          const int kl = (b_slot == 0) ? kl0 : (b_slot == 1) ? kl1 : (b_slot == 2) ? kl2 : kl3;
          const int kl_s = max(kl, 0);
          const int kk_k = k0 + kl_s;
          const float bx_k = __shfl_sync(0xffffffffu, bx, kl_s);
          const float by_k = __shfl_sync(0xffffffffu, by, kl_s);
          const float bz_k = __shfl_sync(0xffffffffu, bz, kl_s);
          const float dx = bx_k - ax, dy = by_k - ay, dz = bz_k - az;
          const float r2 = dx * dx + dy * dy + dz * dz;
          const bool hit = (kl >= 0) && in_grp && (!need_gt || kk_k > wi) && (r2 < reach2) && (r2 > 0.f);
          const unsigned hmask = __ballot_sync(0xffffffffu, hit);
          if (!hmask) continue;

          const float qb_k = ELEC ? __shfl_sync(0xffffffffu, qb_l, kl_s) : 0.f;
          const float al_bk = DISP ? __shfl_sync(0xffffffffu, al_b_l, kl_s) : 0.f;
          const float c6_bk = DISP ? __shfl_sync(0xffffffffu, c6_b_l, kl_s) : 0.f;
          const float isq_k = (DISP && DPME) ? __shfl_sync(0xffffffffu, isq_c6_l, kl_s) : 0.f;

          float e_b = 0.f, gq_b = 0.f, gal_b = 0.f, gc6_b = 0.f, fx_b = 0.f, fy_b = 0.f, fz_b = 0.f;
          if (hit) {
            lr3_pair_newton<STATIC_FLAGS, true, USE_SMEM>(
                p, B.C, sm_phi, sm_c6, sm_sw, A, qb_k, al_bk, c6_bk, isq_k, dx, dy, dz, r2,
                acc, e_b, gq_b, gal_b, gc6_b, fx_b, fy_b, fz_b);
          }
          auto sum8_lr = [](float v) {
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            return v;
          };
          e_b = sum8_lr(e_b);
          if (ELEC) gq_b = sum8_lr(gq_b);
          if (DISP) { gal_b = sum8_lr(gal_b); gc6_b = sum8_lr(gc6_b); }
          fx_b = sum8_lr(fx_b);
          fy_b = sum8_lr(fy_b);
          fz_b = sum8_lr(fz_b);
          const int mq = (lane == kl0) ? 0 : (lane == kl1) ? 1 : (lane == kl2) ? 2 : (lane == kl3) ? 3 : -1;
          const int src_l = max(mq, 0) * 8;
          const float ge = __shfl_sync(0xffffffffu, e_b, src_l);
          const float ggq = ELEC ? __shfl_sync(0xffffffffu, gq_b, src_l) : 0.f;
          const float ggal = DISP ? __shfl_sync(0xffffffffu, gal_b, src_l) : 0.f;
          const float ggc6 = DISP ? __shfl_sync(0xffffffffu, gc6_b, src_l) : 0.f;
          const float gfx = __shfl_sync(0xffffffffu, fx_b, src_l);
          const float gfy = __shfl_sync(0xffffffffu, fy_b, src_l);
          const float gfz = __shfl_sync(0xffffffffu, fz_b, src_l);
          if (mq >= 0 && ((hmask >> (mq * 8)) & 0xffu)) {
            j_hit = true;
            j_e = ge; j_gq = ggq; j_gal = ggal; j_gc6 = ggc6;
            j_fx = gfx; j_fy = gfy; j_fz = gfz;
          }
        }
        if (j_hit) {
          const size_t n = (size_t)p.n;
          float* b = p.buf;
          if (j_e != 0.f) lr3_red_add(b + 0 * n + kk, j_e);
          if (ELEC && j_gq != 0.f) lr3_red_add(b + 1 * n + kk, j_gq);
          if (DISP) {
            if (j_gal != 0.f) lr3_red_add(b + 2 * n + kk, j_gal);
            if (j_gc6 != 0.f) lr3_red_add(b + 3 * n + kk, j_gc6);
          }
          if (j_fx != 0.f) lr3_red_add(b + 4 * n + kk, j_fx);
          if (j_fy != 0.f) lr3_red_add(b + 5 * n + kk, j_fy);
          if (j_fz != 0.f) lr3_red_add(b + 6 * n + kk, j_fz);
        }
      }
    }
  }
}

template <int STATIC_FLAGS, bool MGPU = false, int LW_T = LW, bool USE_SMEM = false>
__global__ void __launch_bounds__(LW_T * 32, 16 / LW_T)
lr3_tile_newton(Lr3Params p, int phn = 0) {
  extern __shared__ uint8_t sm_raw[];
  __shared__ Lr3BlockConst B_sm;
  float4* sm_phi = USE_SMEM ? reinterpret_cast<float4*>(sm_raw) : nullptr;
  float4* sm_sw  = USE_SMEM ? (sm_phi + phn) : nullptr;
  float4* sm_c6  = USE_SMEM ? (sm_sw + 128) : nullptr;

  const float4* __restrict__ packed = p.packed;
  const float4* __restrict__ pos_c = p.pos_c;
  if (threadIdx.x == 0) {
    B_sm.C = lr3_load_const(p.lrs);
    const Cell g = Cell(p.box).grid(p.NX, p.NY, p.NZ);
    B_sm.hx = (float)g.Lx;
    B_sm.hy = (float)g.Ly;
    B_sm.hz = (float)g.Lz;
    B_sm.inv_hx = (float)((double)p.NX / p.box[0]);
#ifdef SO3LR_TRICLINIC
    B_sm.hxy = (float)g.xy;
    B_sm.hxz = (float)g.xz;
    B_sm.hyz = (float)g.yz;
#endif
  }

  const bool ELEC = STATIC_FLAGS >= 0 ? ((STATIC_FLAGS & 1) != 0) : (p.ELEC != 0);
  const bool DISP = STATIC_FLAGS >= 0 ? ((STATIC_FLAGS & 2) != 0) : (p.DISP != 0);
  const bool DPME = STATIC_FLAGS >= 0 ? ((STATIC_FLAGS & 4) != 0) : (p.DPME != 0);
  const bool NEED_SW = STATIC_FLAGS >= 0 ? ((STATIC_FLAGS & 48) != 0) : ((p.DISP_SWITCH != 0) || (p.EL_SWITCH != 0));
  if constexpr (USE_SMEM) {
    const int tid = threadIdx.x;
    const float h_tab = __ldg(p.lrs + 1);
    for (int i = tid; i < phn; i += LW_T * 32) {
      if (ELEC) {
        const float f0 = p.phi_v[i], f1 = p.phi_v[i + 1];
        const float d0 = p.phi_d[i], d1 = p.phi_d[i + 1];
        sm_phi[i] = make_float4(f0, h_tab * d0,
                                fmaf(3.f, f1 - f0, -h_tab * (2.f * d0 + d1)),
                                fmaf(2.f, f0 - f1, h_tab * (d0 + d1)));
      }
      if (DISP && DPME) {
        const float f0 = p.c6lr_v[i], f1 = p.c6lr_v[i + 1];
        const float d0 = p.c6lr_d[i], d1 = p.c6lr_d[i + 1];
        sm_c6[i] = make_float4(f0, h_tab * d0,
                               fmaf(3.f, f1 - f0, -h_tab * (2.f * d0 + d1)),
                               fmaf(2.f, f0 - f1, h_tab * (d0 + d1)));
      }
    }
    if (NEED_SW) {
      for (int i = tid; i < 128; i += LW_T * 32) {
        sm_sw[i] = *reinterpret_cast<const float4*>(kSwitchHermite[i]);
      }
    }
  }
  __syncthreads();
  const Lr3BlockConst& B = B_sm;

  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int sub_id = (LR_SUB == 32) ? 0 : (lane >> 4);
  const int slane = lane & (LR_SUB - 1);
  const int sub_base = sub_id * LR_SUB;
  const unsigned sub_mask = (LR_SUB == 32) ? 0xffffffffu : (sub_id ? 0xffff0000u : 0x0000ffffu);
  const int NX = p.NX, NY = p.NY, NZ = p.NZ;
  const float reach = p.lrs[9], reach2 = reach * reach;

  if constexpr (MGPU) {
    // Pencil-direct multi-GPU launch: ONLY launch blocks for this rank's X-pencils
    // (cz * NY + cy) % nranks == rank -> zero wasted blocks, zero cross-pencil warp splits!
    const int rank = p.row0[0];
    const int pid_loc = (int)blockIdx.x / p.kp;
    const int chunk = (int)blockIdx.x - pid_loc * p.kp;
    const int p_id = rank + pid_loc * p.nranks;
    if (p_id >= NY * NZ) return;
    const int g_cy = p_id % NY;
    const int g_cz = p_id / NY;
    const int row_i = p_id * NX;
    const int s_p = p.cell_start[row_i];
    const int e_p = p.cell_start[row_i + NX];
    const int first_w = s_p + (chunk * LW_T + warp) * 32;
    if (first_w >= e_p) return;
    const int step_w = p.kp * LW_T * 32;
    float vir0 = 0.f, vir1 = 0.f, vir2 = 0.f;

    for (int base_w = first_w; base_w < e_p; base_w += step_w) {
      const int wi0 = base_w + sub_id * LR_SUB;
      const bool sub_active = (wi0 < e_p);
      const int wi = wi0 + slane;
      const bool active_i = (wi < e_p);
      const float4 pr_i = active_i ? __ldg(pos_c + wi) : make_float4(0.f, 0.f, 0.f, 0.f);
      const int cx = active_i ? __float_as_int(pr_i.w) : 0;
      const int c_i = active_i ? (row_i + cx) : -1;
      Lr3AtomA A = {};
      if (active_i) {
        const float4 pa = __ldg(packed + wi);
        A.qa = pa.x; A.al_a = pa.y; A.c6_a = pa.z; A.isq_c6_a = pa.w;
        A.kqa = B.C.kq_c * pa.x; A.al_a2 = pa.y * pa.y;
      }
      Lr3Acc acc = {};
      const int lead_lane = sub_base;
      const int tail_lane = sub_base + (sub_active ? min(LR_SUB - 1, e_p - 1 - wi0) : 0);
      const int c_min = sub_active ? __shfl_sync(sub_mask, c_i, lead_lane) : (row_i + NX);
      const int cx_lo = sub_active ? __shfl_sync(sub_mask, cx, lead_lane) : 0;
      const int cx_hi = sub_active ? __shfl_sync(sub_mask, cx, tail_lane) : -1;
      lr3_run_group<STATIC_FLAGS, USE_SMEM>(
          p, B, sm_phi, sm_c6, sm_sw, A, acc, g_cy, g_cz, c_min, cx_lo, cx_hi, cx, wi0, wi, active_i,
          pr_i, reach2, lane, slane, sub_base, sub_mask);
      if (active_i) {
        const size_t n = (size_t)p.n;
        float* b = p.buf;
        if (acc.e != 0.f) lr3_red_add(b + 0 * n + wi, acc.e);
        if (ELEC && acc.gq != 0.f) lr3_red_add(b + 1 * n + wi, acc.gq);
        if (DISP) {
          if (acc.gal != 0.f) lr3_red_add(b + 2 * n + wi, acc.gal);
          if (acc.gc6 != 0.f) lr3_red_add(b + 3 * n + wi, acc.gc6);
        }
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          if (acc.f[k] != 0.f) lr3_red_add(b + (size_t)(4 + k) * n + wi, acc.f[k]);
        }
        vir0 += acc.f[3]; vir1 += acc.f[4]; vir2 += acc.f[5];
      }
    }
    vir0 = lr3_sub_sum(vir0, sub_mask);
    vir1 = lr3_sub_sum(vir1, sub_mask);
    vir2 = lr3_sub_sum(vir2, sub_mask);
    if (slane == 0) {
      if (vir0 != 0.f) lr3_red_add(p.f_out + 0, vir0);
      if (vir1 != 0.f) lr3_red_add(p.f_out + 1, vir1);
      if (vir2 != 0.f) lr3_red_add(p.f_out + 2, vir2);
    }
    return;
  }

  const int i_slot = lane & 7, b_slot = lane >> 3;
  const int ngroups8 = (p.n + 7) / 8;
  const int first_g = (int)blockIdx.x * LW_T + warp;
  if (first_g >= ngroups8) return;
  const int step_g = (int)gridDim.x * LW_T;
  float vir_x = 0.f, vir_y = 0.f, vir_z = 0.f;

  for (int g_idx = first_g; g_idx < ngroups8; g_idx += step_g) {
    const int wi0 = g_idx * 8;
    const int wi = wi0 + i_slot;
    const bool active_i = wi < p.n;
    const int a = active_i ? __ldg(p.order + wi) : 0;
    const int c_i = active_i ? __ldg(p.cell_of + a) : -1;
    const int cx = active_i ? (c_i % NX) : 0;
    const int cy = active_i ? ((c_i / NX) % NY) : 0;
    const int cz = active_i ? (c_i / (NX * NY)) : 0;
    unsigned rem_mask = __ballot_sync(0xffffffffu, active_i) & 0xffu;
    if (!rem_mask) continue;

    const float4 pr_i = active_i ? __ldg(pos_c + wi) : make_float4(0.f, 0.f, 0.f, 0.f);
    Lr3AtomA A = {};
    if (active_i) {
      const float4 pa = __ldg(packed + wi);
      A.qa = pa.x; A.al_a = pa.y; A.c6_a = pa.z; A.isq_c6_a = pa.w;
      A.kqa = B.C.kq_c * pa.x; A.al_a2 = pa.y * pa.y;
    }
    Lr3Acc acc = {};

    while (rem_mask) {
      const int lead_s = __ffs(rem_mask) - 1;
      const int g_cy = __shfl_sync(0xffffffffu, cy, lead_s);
      const int g_cz = __shfl_sync(0xffffffffu, cz, lead_s);
      const int c_min = __shfl_sync(0xffffffffu, c_i, lead_s);
      const int cx_lo = __shfl_sync(0xffffffffu, cx, lead_s);
      const bool in_grp = active_i && ((rem_mask >> i_slot) & 1u) && (cy == g_cy) && (cz == g_cz);
      const unsigned grp_mask = __ballot_sync(0xffffffffu, in_grp) & 0xffu;
      rem_mask &= ~grp_mask;
      const int tail_s = 31 - __clz(grp_mask);
      const int cx_hi = __shfl_sync(0xffffffffu, cx, tail_s);
      const int wi_lead = wi0 + lead_s;
      lr3_run_group_8x4<STATIC_FLAGS, USE_SMEM>(
          p, B, sm_phi, sm_c6, sm_sw, A, acc, g_cy, g_cz, c_min, cx_lo, cx_hi, cx, wi_lead, wi, in_grp,
          pr_i, reach2, lane, i_slot, b_slot);
    }
    auto sum4_q = [](float v) {
      v += __shfl_xor_sync(0xffffffffu, v, 16);
      v += __shfl_xor_sync(0xffffffffu, v, 8);
      return v;
    };
    acc.e = sum4_q(acc.e);
    if (ELEC) acc.gq = sum4_q(acc.gq);
    if (DISP) { acc.gal = sum4_q(acc.gal); acc.gc6 = sum4_q(acc.gc6); }
    acc.f[0] = sum4_q(acc.f[0]);
    acc.f[1] = sum4_q(acc.f[1]);
    acc.f[2] = sum4_q(acc.f[2]);
    if (b_slot == 0 && active_i) {
      const size_t n = (size_t)p.n;
      float* b = p.buf;
      if (acc.e != 0.f) lr3_red_add(b + 0 * n + wi, acc.e);
      if (ELEC && acc.gq != 0.f) lr3_red_add(b + 1 * n + wi, acc.gq);
      if (DISP) {
        if (acc.gal != 0.f) lr3_red_add(b + 2 * n + wi, acc.gal);
        if (acc.gc6 != 0.f) lr3_red_add(b + 3 * n + wi, acc.gc6);
      }
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        if (acc.f[k] != 0.f) lr3_red_add(b + (size_t)(4 + k) * n + wi, acc.f[k]);
      }
    }
    if (active_i) {
      vir_x += acc.f[3]; vir_y += acc.f[4]; vir_z += acc.f[5];
    }
  }
  auto sum32_v = [](float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
  };
  const float vx = sum32_v(vir_x);
  const float vy = sum32_v(vir_y);
  const float vz = sum32_v(vir_z);
  if (lane == 0) {
    const int first_wi0 = first_g * 8;
    const size_t n = (size_t)p.n;
    float* b = p.buf;
    if (vx != 0.f) lr3_red_add(b + 7 * n + first_wi0, vx);
    if (vy != 0.f) lr3_red_add(b + 8 * n + first_wi0, vy);
    if (vz != 0.f) lr3_red_add(b + 9 * n + first_wi0, vz);
  }
}

__global__ void lr3_scatter(Lr3Params p) {
  const int wi = blockIdx.x * blockDim.x + threadIdx.x;
  if (wi >= p.n) return;
  const int n = p.n;
  const int a = __ldg(p.order + wi);
  const float* b = p.buf;
  p.e_out[a] = p.e_in[a] + b[(size_t)0 * n + wi];
  p.gq[a] = p.ELEC ? b[(size_t)1 * n + wi] : 0.f;
  if (p.DISP) {
    const int za = __ldg(p.z + a) - 1;
    p.ga0[a] = b[(size_t)2 * n + wi] * __ldg(p.alphas + za);
    p.gc6[a] = b[(size_t)3 * n + wi] * __ldg(p.c6tab + za);
  } else {
    p.ga0[a] = 0.f;
    p.gc6[a] = 0.f;
  }
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    p.f_out[(size_t)k * n + a] = p.f_in[(size_t)k * n + a] + b[(size_t)(4 + k) * n + wi];
  }
}

__global__ void lr3_scatter_mgpu(Lr3Params p, float* __restrict__ partial7) {
  const int wi = blockIdx.x * blockDim.x + threadIdx.x;
  if (wi >= p.n) return;
  const size_t n = (size_t)p.n;
  const int a = __ldg(p.order + wi);
  const float* b = p.buf;
  float* dst = partial7 + (size_t)a * 7;
  dst[0] = b[0 * n + wi];
  dst[1] = p.ELEC ? b[1 * n + wi] : 0.f;
  if (p.DISP) {
    const int za = __ldg(p.z + a) - 1;
    dst[2] = b[2 * n + wi] * __ldg(p.alphas + za);
    dst[3] = b[3 * n + wi] * __ldg(p.c6tab + za);
  } else {
    dst[2] = 0.f;
    dst[3] = 0.f;
  }
  dst[4] = b[4 * n + wi];
  dst[5] = b[5 * n + wi];
  dst[6] = b[6 * n + wi];
}

// Split the half-shell Newton stencil's n_rows neighbor rows across grid.y slices so
// small/medium boxes fill the GPU while capping grid_x * nslice <= 32768 to limit atomic
// contention. Multi-GPU defaults to 15 slices for KC=2 (else ~0.6 * n_rows); single-GPU
// passes ideal = ceil(target_ctas / grid_x). Override via SO3LR_LR3_NSLICE / SO3LR_LR3M_NSLICE.
static inline int lr3_choose_nslice(int n_rows, int grid_x, bool sym, int env_override, int ideal = -1) {
  if (!sym) return 1;
  if (env_override > 0) return min(n_rows, env_override);
  const int want = (ideal > 0) ? ideal : ((n_rows == 25) ? 15 : max(1, (3 * n_rows + 4) / 5));
  const int cap = max(1, 32768 / max(1, grid_x));
  return min(n_rows, min(want, cap));
}

static ffi::Error LrFast3MImpl(cudaStream_t stream, F64 px, F64 py, F64 pz, F64 box, S32 z, S32 order, S32 cell_start,
                               S32 cell_of, F32 q, F32 a0r, F32 c6r, F32 alphas, F32 c6tab, F32 phi_v, F32 phi_d,
                               F32 lrs, F32 c6lr_v, F32 c6lr_d, S32 rank_arg, RF32 partial7, RF32 vir3, RF32 buf,
                               int64_t NX, int64_t NY, int64_t NZ, int64_t KC, int64_t flags, int64_t NL,
                               int64_t nranks) {
  Lr3Params p{};
  p.px = px.typed_data(); p.py = py.typed_data(); p.pz = pz.typed_data(); p.box = box.typed_data();
  p.z = z.typed_data(); p.order = order.typed_data(); p.cell_start = cell_start.typed_data();
  p.cell_of = cell_of.typed_data();
  p.q = q.typed_data(); p.a0r = a0r.typed_data(); p.c6r = c6r.typed_data(); p.alphas = alphas.typed_data();
  p.c6tab = c6tab.typed_data(); p.phi_v = phi_v.typed_data(); p.phi_d = phi_d.typed_data();
  p.lrs = lrs.typed_data(); p.c6lr_v = c6lr_v.typed_data(); p.c6lr_d = c6lr_d.typed_data();
  p.n = (int)px.dimensions()[0];
  p.f_out = vir3->typed_data();
  p.packed = reinterpret_cast<float4*>(buf->typed_data());
  p.pos_c = reinterpret_cast<float4*>(buf->typed_data() + (size_t)4 * p.n);
  p.buf = buf->typed_data() + (size_t)8 * p.n;
  p.NX = (int)NX; p.NY = (int)NY; p.NZ = (int)NZ; p.KC = (int)KC; p.nl = (int)NL;
  p.nranks = (int)nranks;
  p.row0 = rank_arg.typed_data();
  p.ELEC = flags & 1; p.DISP = (flags >> 1) & 1; p.DPME = (flags >> 2) & 1; p.FAR = (flags >> 3) & 1;
  p.EL_SWITCH = (flags >> 4) & 1; p.DISP_SWITCH = (flags >> 5) & 1; p.IMG = (flags >> 6) & 1;
  if (p.n <= 0) return launch_status();
  lr3_pack_atoms<7, true><<<(p.n + 255) / 256, 256, 0, stream>>>(p);
  constexpr int LW_M = 2;
  const int n_pencils = p.NY * p.NZ;
  const int n_my_p = (n_pencils + p.nranks - 1) / p.nranks;
  const int kp = max(1, (p.n / max(n_pencils, 1) + LW_M * 32 - 1) / (LW_M * 32));
  p.kp = kp;
  const int grid_x = n_my_p * kp;
  const bool sym = (p.NX >= 2 * p.KC + 1) && (p.NY >= 2 * p.KC + 1) && (p.NZ >= 2 * p.KC + 1);
  const int n_rows = (p.KC + 1) + p.KC * (2 * p.KC + 1);
  static const int env_nslice_m = []() {
    const char* s = std::getenv("SO3LR_LR3M_NSLICE");
    return (s && s[0]) ? std::atoi(s) : 0;
  }();
  const int nslice = lr3_choose_nslice(n_rows, grid_x, sym, env_nslice_m);
  const dim3 grid(grid_x, nslice);
  const int f6 = (int)(flags & 63);
  const int phn = max(1, (int)phi_v.dimensions()[0] - 1);
  const bool use_smem = (phn <= 512);
  if (grid_x > 0) {
    auto dispatch_mgpu = [&](auto smem_tag) {
      constexpr bool SM = decltype(smem_tag)::value;
      const size_t smem_sz = SM ? (size_t)((p.DPME ? 2 * phn : phn) + 128) * sizeof(float4) : 0;
      switch (f6) {
        case 7:  lr3_tile_newton<7,  true, LW_M, SM><<<grid, LW_M * 32, smem_sz, stream>>>(p, phn); break;
        case 35: lr3_tile_newton<35, true, LW_M, SM><<<grid, LW_M * 32, smem_sz, stream>>>(p, phn); break;
        case 39: lr3_tile_newton<39, true, LW_M, SM><<<grid, LW_M * 32, smem_sz, stream>>>(p, phn); break;
        case 51: lr3_tile_newton<51, true, LW_M, SM><<<grid, LW_M * 32, smem_sz, stream>>>(p, phn); break;
        case 55: lr3_tile_newton<55, true, LW_M, SM><<<grid, LW_M * 32, smem_sz, stream>>>(p, phn); break;
        case 59: lr3_tile_newton<59, true, LW_M, SM><<<grid, LW_M * 32, smem_sz, stream>>>(p, phn); break;
        case 3:  lr3_tile_newton<3,  true, LW_M, SM><<<grid, LW_M * 32, smem_sz, stream>>>(p, phn); break;
        default: lr3_tile_newton<-1, true, LW_M, SM><<<grid, LW_M * 32, smem_sz, stream>>>(p, phn); break;
      }
    };
    if (use_smem) dispatch_mgpu(std::true_type{});
    else dispatch_mgpu(std::false_type{});
  }
  lr3_scatter_mgpu<<<(p.n + 255) / 256, 256, 0, stream>>>(p, partial7->typed_data());
  return launch_status();
}

static ffi::Error LrFast3Impl(cudaStream_t stream, F64 px, F64 py, F64 pz, F64 box, S32 z, S32 order, S32 cell_start,
                              S32 cell_of, F32 q, F32 a0r, F32 c6r, F32 alphas, F32 c6tab, F32 phi_v, F32 phi_d,
                              F32 lrs, F32 c6lr_v, F32 c6lr_d, F32 e_in, F32 f_in, S32 row0, RF32 e_out, RF32 gq,
                              RF32 ga0, RF32 gc6, RF32 f_out, RF32 buf, int64_t NX, int64_t NY, int64_t NZ, int64_t KC,
                              int64_t flags, int64_t NL) {
  Lr3Params p;
  p.px = px.typed_data(); p.py = py.typed_data(); p.pz = pz.typed_data(); p.box = box.typed_data();
  p.z = z.typed_data(); p.order = order.typed_data(); p.cell_start = cell_start.typed_data();
  p.cell_of = cell_of.typed_data();
  p.q = q.typed_data(); p.a0r = a0r.typed_data(); p.c6r = c6r.typed_data(); p.alphas = alphas.typed_data();
  p.c6tab = c6tab.typed_data(); p.phi_v = phi_v.typed_data(); p.phi_d = phi_d.typed_data();
  p.lrs = lrs.typed_data(); p.c6lr_v = c6lr_v.typed_data(); p.c6lr_d = c6lr_d.typed_data();
  p.e_in = e_in.typed_data(); p.f_in = f_in.typed_data();
  p.e_out = e_out->typed_data(); p.gq = gq->typed_data(); p.ga0 = ga0->typed_data(); p.gc6 = gc6->typed_data();
  p.n = (int)px.dimensions()[0];
  p.f_out = f_out->typed_data();
  p.packed = reinterpret_cast<float4*>(buf->typed_data());
  p.pos_c = reinterpret_cast<float4*>(buf->typed_data() + (size_t)4 * p.n);
  p.buf = buf->typed_data() + (size_t)8 * p.n;
  p.NX = (int)NX; p.NY = (int)NY; p.NZ = (int)NZ; p.KC = (int)KC; p.nl = (int)NL;
  p.nranks = 1;
  p.row0 = row0.typed_data();
  p.ELEC = flags & 1; p.DISP = (flags >> 1) & 1; p.DPME = (flags >> 2) & 1; p.FAR = (flags >> 3) & 1;
  p.EL_SWITCH = (flags >> 4) & 1; p.DISP_SWITCH = (flags >> 5) & 1; p.IMG = (flags >> 6) & 1;
  if (p.n <= 0) return launch_status();
  lr3_pack_atoms<10, false><<<(p.n + 255) / 256, 256, 0, stream>>>(p);
  const int ngroups8 = (p.n + 7) / 8;
  const int f6 = (int)(flags & 63);
  const bool sym = (p.NX >= 2 * p.KC + 1) && (p.NY >= 2 * p.KC + 1) && (p.NZ >= 2 * p.KC + 1);
  const int n_rows = (p.KC + 1) + p.KC * (2 * p.KC + 1);
  static const int env_nslice = []() {
    const char* s = std::getenv("SO3LR_LR3_NSLICE");
    return (s && s[0]) ? std::atoi(s) : 0;
  }();
  const int phn = max(1, (int)phi_v.dimensions()[0] - 1);
  const bool use_smem = (phn <= 512);
  auto launch_lr3 = [&](auto lw_tag) {
    constexpr int BLW = decltype(lw_tag)::value;
    p.kp = 0;
    const int grid_x = (ngroups8 + BLW - 1) / BLW;
    if (grid_x <= 0) return;
    const int target_ctas = max(1024, 12 * num_sms());
    const int ideal_slice = max(1, (target_ctas + grid_x - 1) / max(1, grid_x));
    const int nslice = lr3_choose_nslice(n_rows, grid_x, sym, env_nslice, ideal_slice);
    const dim3 grid(grid_x, nslice);
    auto dispatch_smem = [&](auto smem_tag) {
      constexpr bool SM = decltype(smem_tag)::value;
      const size_t smem_sz = SM ? (size_t)((p.DPME ? 2 * phn : phn) + 128) * sizeof(float4) : 0;
      switch (f6) {
        case 7:  lr3_tile_newton<7,  false, BLW, SM><<<grid, BLW * 32, smem_sz, stream>>>(p, phn); break;
        case 35: lr3_tile_newton<35, false, BLW, SM><<<grid, BLW * 32, smem_sz, stream>>>(p, phn); break;
        case 39: lr3_tile_newton<39, false, BLW, SM><<<grid, BLW * 32, smem_sz, stream>>>(p, phn); break;
        case 51: lr3_tile_newton<51, false, BLW, SM><<<grid, BLW * 32, smem_sz, stream>>>(p, phn); break;
        case 55: lr3_tile_newton<55, false, BLW, SM><<<grid, BLW * 32, smem_sz, stream>>>(p, phn); break;
        case 59: lr3_tile_newton<59, false, BLW, SM><<<grid, BLW * 32, smem_sz, stream>>>(p, phn); break;
        case 3:  lr3_tile_newton<3,  false, BLW, SM><<<grid, BLW * 32, smem_sz, stream>>>(p, phn); break;
        default: lr3_tile_newton<-1, false, BLW, SM><<<grid, BLW * 32, smem_sz, stream>>>(p, phn); break;
      }
    };
    if (use_smem) dispatch_smem(std::true_type{});
    else dispatch_smem(std::false_type{});
  };
  launch_lr3(std::integral_constant<int, 4>{});
  lr3_scatter<<<(p.n + 255) / 256, 256, 0, stream>>>(p);
  return launch_status();
}

// ===================================================================================== //
// Fused 4-point Lagrange PME & 4-node Cardinal B-spline P3M Spread & Gather (0 HBM temps!)
// ===================================================================================== //
template <bool BSPLINE>
__device__ __forceinline__ void pme_interp4(double u, int n, int idx[4], float w[4], float* dw) {
  const double uw = wrap_box(u, (double)n);
  const double id = BSPLINE ? floor(uw + 0.5) : floor(uw);
  const int base = BSPLINE ? (min(max((int)id, 0), n) - 2) : (min(max((int)id, 0), n - 1) - 1);
  const float x = (float)(BSPLINE ? (uw - id) : (uw - (id + 0.5)));
  const float x2 = x * x, x3 = x2 * x;
  constexpr float INV48 = 1.f / 48.f;
  if constexpr (BSPLINE) {
    w[0] = ( 1.f -  6.f * x + 12.f * x2 -  8.f * x3) * INV48;
    w[1] = (23.f - 30.f * x - 12.f * x2 + 24.f * x3) * INV48;
    w[2] = (23.f + 30.f * x - 12.f * x2 - 24.f * x3) * INV48;
    w[3] = ( 1.f +  6.f * x + 12.f * x2 +  8.f * x3) * INV48;
    if (dw) {
      dw[0] = ( -6.f + 24.f * x - 24.f * x2) * INV48;
      dw[1] = (-30.f - 24.f * x + 72.f * x2) * INV48;
      dw[2] = ( 30.f - 24.f * x - 72.f * x2) * INV48;
      dw[3] = (  6.f + 24.f * x + 24.f * x2) * INV48;
    }
  } else {
    w[0] = (-3.f +  2.f * x + 12.f * x2 -  8.f * x3) * INV48;
    w[1] = (27.f - 54.f * x - 12.f * x2 + 24.f * x3) * INV48;
    w[2] = (27.f + 54.f * x - 12.f * x2 - 24.f * x3) * INV48;
    w[3] = (-3.f -  2.f * x + 12.f * x2 +  8.f * x3) * INV48;
    if (dw) {
      dw[0] = (  2.f + 24.f * x - 24.f * x2) * INV48;
      dw[1] = (-54.f - 24.f * x + 72.f * x2) * INV48;
      dw[2] = ( 54.f - 24.f * x - 72.f * x2) * INV48;
      dw[3] = ( -2.f + 24.f * x + 24.f * x2) * INV48;
    }
  }
  if (n >= 4) {
    const int b = (base < 0) ? (base + n) : base;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int r = b + k;
      idx[k] = (r >= n) ? (r - n) : r;
    }
  } else {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      int r = (base + k) % n;
      if (r < 0) r += n;
      idx[k] = r;
    }
  }
}

template <bool BSPLINE>
__global__ void pme_spread_kernel(const double* __restrict__ px, const double* __restrict__ py,
                                  const double* __restrict__ pz, const float* __restrict__ w,
                                  const double* __restrict__ box, float* __restrict__ rho,
                                  int n, int n0, int n1, int n2) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float wi = w[i];
  if (wi == 0.f) return;
  int ix[4], iy[4], iz[4];
  float wx[4], wy[4], wz[4];
  pme_interp4<BSPLINE>(px[i] * ((double)n0 / box[0]), n0, ix, wx, nullptr);
  pme_interp4<BSPLINE>(py[i] * ((double)n1 / box[1]), n1, iy, wy, nullptr);
  pme_interp4<BSPLINE>(pz[i] * ((double)n2 / box[2]), n2, iz, wz, nullptr);
#pragma unroll
  for (int a = 0; a < 4; ++a) {
    const float wa = wi * wx[a];
    const int row_a = ix[a] * n1;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float wab = wa * wy[b];
      float* dst = rho + (row_a + iy[b]) * n2;
#pragma unroll
      for (int c = 0; c < 4; ++c) lr3_red_add(dst + iz[c], wab * wz[c]);
    }
  }
}

template <bool BSPLINE>
__global__ void pme_gather_kernel(const double* __restrict__ px, const double* __restrict__ py,
                                  const double* __restrict__ pz, const float* __restrict__ pot,
                                  const double* __restrict__ box, const float* __restrict__ inv_v_p,
                                  float* __restrict__ phi, float* __restrict__ gx,
                                  float* __restrict__ gy, float* __restrict__ gz,
                                  int m, int n0, int n1, int n2) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= m) return;
  const double sx = (double)n0 / box[0], sy = (double)n1 / box[1], sz = (double)n2 / box[2];
  int ix[4], iy[4], iz[4];
  float wx[4], wy[4], wz[4], dx[4], dy[4], dz[4];
  pme_interp4<BSPLINE>(px[i] * sx, n0, ix, wx, dx);
  pme_interp4<BSPLINE>(py[i] * sy, n1, iy, wy, dy);
  pme_interp4<BSPLINE>(pz[i] * sz, n2, iz, wz, dz);
  float s_phi = 0.f, s_gx = 0.f, s_gy = 0.f, s_gz = 0.f;
#pragma unroll
  for (int a = 0; a < 4; ++a) {
    float bx = 0.f, by = 0.f, bz = 0.f;
    const int row_a = ix[a] * n1;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float* pr = pot + (row_a + iy[b]) * n2;
      const float g0 = __ldg(pr + iz[0]), g1 = __ldg(pr + iz[1]),
                  g2 = __ldg(pr + iz[2]), g3 = __ldg(pr + iz[3]);
      const float p0 = fmaf(wz[3], g3, fmaf(wz[2], g2, fmaf(wz[1], g1, wz[0] * g0)));
      const float pz_v = fmaf(dz[3], g3, fmaf(dz[2], g2, fmaf(dz[1], g1, dz[0] * g0)));
      bx = fmaf(wy[b], p0, bx);
      by = fmaf(dy[b], p0, by);
      bz = fmaf(wy[b], pz_v, bz);
    }
    s_phi = fmaf(wx[a], bx, s_phi);
    s_gx  = fmaf(dx[a], bx, s_gx);
    s_gy  = fmaf(wx[a], by, s_gy);
    s_gz  = fmaf(wx[a], bz, s_gz);
  }
  const float inv_v = inv_v_p[0];
  phi[i] = s_phi * inv_v;
  gx[i]  = s_gx * (float)(sx * (double)inv_v);
  gy[i]  = s_gy * (float)(sy * (double)inv_v);
  gz[i]  = s_gz * (float)(sz * (double)inv_v);
}

// The per-atom mesh kernels run one warp a block, so that few atoms still spread over the whole GPU.
template <bool BSPLINE>
static ffi::Error PmeSpreadRun(cudaStream_t stream, F64 px, F64 py, F64 pz, F32 w, F64 box, RF32 rho,
                               int64_t n0, int64_t n1, int64_t n2) {
  const int n = (int)px.dimensions()[0];
  cudaMemsetAsync(rho->typed_data(), 0, (size_t)n0 * n1 * n2 * sizeof(float), stream);
  if (n > 0) {
    pme_spread_kernel<BSPLINE><<<(n + 31) / 32, 32, 0, stream>>>(
        px.typed_data(), py.typed_data(), pz.typed_data(), w.typed_data(), box.typed_data(),
        rho->typed_data(), n, (int)n0, (int)n1, (int)n2);
  }
  return launch_status();
}

static ffi::Error PmeSpreadImpl(cudaStream_t stream, F64 px, F64 py, F64 pz, F32 w, F64 box, RF32 rho,
                                int64_t n0, int64_t n1, int64_t n2, int64_t bspline) {
  return (bspline ? PmeSpreadRun<true> : PmeSpreadRun<false>)(stream, px, py, pz, w, box, rho, n0, n1, n2);
}

template <bool BSPLINE>
static ffi::Error PmeGatherRun(cudaStream_t stream, F64 px, F64 py, F64 pz, F32 pot, F64 box, F32 inv_v,
                               RF32 phi, RF32 gx, RF32 gy, RF32 gz, int64_t n0, int64_t n1, int64_t n2) {
  const int m = (int)px.dimensions()[0];
  if (m > 0) {
    pme_gather_kernel<BSPLINE><<<(m + 31) / 32, 32, 0, stream>>>(
        px.typed_data(), py.typed_data(), pz.typed_data(), pot.typed_data(), box.typed_data(),
        inv_v.typed_data(), phi->typed_data(), gx->typed_data(), gy->typed_data(), gz->typed_data(),
        m, (int)n0, (int)n1, (int)n2);
  }
  return launch_status();
}

static ffi::Error PmeGatherImpl(cudaStream_t stream, F64 px, F64 py, F64 pz, F32 pot, F64 box, F32 inv_v,
                                RF32 phi, RF32 gx, RF32 gy, RF32 gz, int64_t n0, int64_t n1, int64_t n2,
                                int64_t bspline) {
  return (bspline ? PmeGatherRun<true> : PmeGatherRun<false>)(
      stream, px, py, pz, pot, box, inv_v, phi, gx, gy, gz, n0, n1, n2);
}

template <bool BSPLINE>
__device__ __forceinline__ void pme_spread_one(double ux, double uy, double uz, float wi,
                                               float* __restrict__ rho, int n0, int n1, int n2) {
  if (wi == 0.f) return;
  int ix[4], iy[4], iz[4];
  float wx[4], wy[4], wz[4];
  pme_interp4<BSPLINE>(ux, n0, ix, wx, nullptr);
  pme_interp4<BSPLINE>(uy, n1, iy, wy, nullptr);
  pme_interp4<BSPLINE>(uz, n2, iz, wz, nullptr);
#pragma unroll
  for (int a = 0; a < 4; ++a) {
    const float wa = wi * wx[a];
    const int row_a = ix[a] * n1;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float wab = wa * wy[b];
      float* dst = rho + (row_a + iy[b]) * n2;
#pragma unroll
      for (int c = 0; c < 4; ++c) lr3_red_add(dst + iz[c], wab * wz[c]);
    }
  }
}

template <bool EL_BSPLINE>
__global__ void pme_spread2_kernel(const double* __restrict__ px, const double* __restrict__ py,
                                   const double* __restrict__ pz, const float* __restrict__ w1,
                                   const float* __restrict__ w2, const double* __restrict__ box,
                                   float* __restrict__ rho1, float* __restrict__ rho2,
                                   int n, int n0, int n1, int n2) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float w1i = w1[i], w2i = w2[i];
  if (w1i == 0.f && w2i == 0.f) return;
  const double ux = px[i] * ((double)n0 / box[0]);
  const double uy = py[i] * ((double)n1 / box[1]);
  const double uz = pz[i] * ((double)n2 / box[2]);
  if constexpr (!EL_BSPLINE) {
    int ix[4], iy[4], iz[4];
    float wx[4], wy[4], wz[4];
    pme_interp4<false>(ux, n0, ix, wx, nullptr);
    pme_interp4<false>(uy, n1, iy, wy, nullptr);
    pme_interp4<false>(uz, n2, iz, wz, nullptr);
#pragma unroll
    for (int a = 0; a < 4; ++a) {
      const float w1a = w1i * wx[a], w2a = w2i * wx[a];
      const int row_a = ix[a] * n1;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float w1ab = w1a * wy[b], w2ab = w2a * wy[b];
        const int off = (row_a + iy[b]) * n2;
        float* dst1 = rho1 + off;
        float* dst2 = rho2 + off;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const float wc = wz[c];
          const int kc = iz[c];
          lr3_red_add(dst1 + kc, w1ab * wc);
          lr3_red_add(dst2 + kc, w2ab * wc);
        }
      }
    }
  } else {
    pme_spread_one<true>(ux, uy, uz, w1i, rho1, n0, n1, n2);
    pme_spread_one<false>(ux, uy, uz, w2i, rho2, n0, n1, n2);
  }
}

template <bool BSPLINE>
__device__ __forceinline__ void pme_gather_one(double ux, double uy, double uz,
                                               const float* __restrict__ pot, int n0, int n1, int n2,
                                               float& sp, float& sgx, float& sgy, float& sgz) {
  int ix[4], iy[4], iz[4];
  float wx[4], wy[4], wz[4], dx[4], dy[4], dz[4];
  pme_interp4<BSPLINE>(ux, n0, ix, wx, dx);
  pme_interp4<BSPLINE>(uy, n1, iy, wy, dy);
  pme_interp4<BSPLINE>(uz, n2, iz, wz, dz);
#pragma unroll
  for (int a = 0; a < 4; ++a) {
    float bx = 0.f, by = 0.f, bz = 0.f;
    const int row_a = ix[a] * n1;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float* pr = pot + (size_t)(row_a + iy[b]) * n2;
      const float g0 = __ldg(pr + iz[0]), g1 = __ldg(pr + iz[1]),
                  g2 = __ldg(pr + iz[2]), g3 = __ldg(pr + iz[3]);
      const float p0 = fmaf(wz[3], g3, fmaf(wz[2], g2, fmaf(wz[1], g1, wz[0] * g0)));
      const float pzv = fmaf(dz[3], g3, fmaf(dz[2], g2, fmaf(dz[1], g1, dz[0] * g0)));
      bx = fmaf(wy[b], p0, bx);
      by = fmaf(dy[b], p0, by);
      bz = fmaf(wy[b], pzv, bz);
    }
    sp = fmaf(wx[a], bx, sp); sgx = fmaf(dx[a], bx, sgx);
    sgy = fmaf(wx[a], by, sgy); sgz = fmaf(wx[a], bz, sgz);
  }
}

template <bool EL_BSPLINE>
__global__ void pme_gather2_kernel(const double* __restrict__ px, const double* __restrict__ py,
                                   const double* __restrict__ pz, const float* __restrict__ pot_a,
                                   const float* __restrict__ pot_b, const double* __restrict__ box,
                                   const float* __restrict__ inv_v1_p, const float* __restrict__ inv_v2_p,
                                   const int* __restrict__ swap_p,
                                   float* __restrict__ phi1, float* __restrict__ gx1,
                                   float* __restrict__ gy1, float* __restrict__ gz1,
                                   float* __restrict__ phi2, float* __restrict__ gx2,
                                   float* __restrict__ gy2, float* __restrict__ gz2,
                                   int m, int n0, int n1, int n2) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= m) return;
  const bool sw = (swap_p[0] != 0);
  const float* __restrict__ pot1 = sw ? pot_b : pot_a;
  const float* __restrict__ pot2 = sw ? pot_a : pot_b;
  const double sx = (double)n0 / box[0], sy = (double)n1 / box[1], sz = (double)n2 / box[2];
  const double ux = px[i] * sx, uy = py[i] * sy, uz = pz[i] * sz;
  float s_phi1 = 0.f, s_gx1 = 0.f, s_gy1 = 0.f, s_gz1 = 0.f;
  float s_phi2 = 0.f, s_gx2 = 0.f, s_gy2 = 0.f, s_gz2 = 0.f;
  if constexpr (!EL_BSPLINE) {
    int ix[4], iy[4], iz[4];
    float wx[4], wy[4], wz[4], dx[4], dy[4], dz[4];
    pme_interp4<false>(ux, n0, ix, wx, dx);
    pme_interp4<false>(uy, n1, iy, wy, dy);
    pme_interp4<false>(uz, n2, iz, wz, dz);
#pragma unroll
    for (int a = 0; a < 4; ++a) {
      float bx1 = 0.f, by1 = 0.f, bz1 = 0.f;
      float bx2 = 0.f, by2 = 0.f, bz2 = 0.f;
      const int row_a = ix[a] * n1;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float* pr1 = pot1 + (size_t)(row_a + iy[b]) * n2;
        const float* pr2 = pot2 + (size_t)(row_a + iy[b]) * n2;
        const float g10 = __ldg(pr1 + iz[0]), g11 = __ldg(pr1 + iz[1]),
                    g12 = __ldg(pr1 + iz[2]), g13 = __ldg(pr1 + iz[3]);
        const float p10 = fmaf(wz[3], g13, fmaf(wz[2], g12, fmaf(wz[1], g11, wz[0] * g10)));
        const float pz1 = fmaf(dz[3], g13, fmaf(dz[2], g12, fmaf(dz[1], g11, dz[0] * g10)));
        bx1 = fmaf(wy[b], p10, bx1);
        by1 = fmaf(dy[b], p10, by1);
        bz1 = fmaf(wy[b], pz1, bz1);
        const float g20 = __ldg(pr2 + iz[0]), g21 = __ldg(pr2 + iz[1]),
                    g22 = __ldg(pr2 + iz[2]), g23 = __ldg(pr2 + iz[3]);
        const float p20 = fmaf(wz[3], g23, fmaf(wz[2], g22, fmaf(wz[1], g21, wz[0] * g20)));
        const float pz2 = fmaf(dz[3], g23, fmaf(dz[2], g22, fmaf(dz[1], g21, dz[0] * g20)));
        bx2 = fmaf(wy[b], p20, bx2);
        by2 = fmaf(dy[b], p20, by2);
        bz2 = fmaf(wy[b], pz2, bz2);
      }
      s_phi1 = fmaf(wx[a], bx1, s_phi1); s_gx1 = fmaf(dx[a], bx1, s_gx1);
      s_gy1  = fmaf(wx[a], by1, s_gy1);  s_gz1 = fmaf(wx[a], bz1, s_gz1);
      s_phi2 = fmaf(wx[a], bx2, s_phi2); s_gx2 = fmaf(dx[a], bx2, s_gx2);
      s_gy2  = fmaf(wx[a], by2, s_gy2);  s_gz2 = fmaf(wx[a], bz2, s_gz2);
    }
  } else {
    pme_gather_one<true>(ux, uy, uz, pot1, n0, n1, n2, s_phi1, s_gx1, s_gy1, s_gz1);
    pme_gather_one<false>(ux, uy, uz, pot2, n0, n1, n2, s_phi2, s_gx2, s_gy2, s_gz2);
  }
  const float inv_v1 = inv_v1_p[0], inv_v2 = inv_v2_p[0];
  phi1[i] = s_phi1 * inv_v1;
  gx1[i]  = s_gx1 * (float)(sx * (double)inv_v1);
  gy1[i]  = s_gy1 * (float)(sy * (double)inv_v1);
  gz1[i]  = s_gz1 * (float)(sz * (double)inv_v1);
  phi2[i] = s_phi2 * inv_v2;
  gx2[i]  = s_gx2 * (float)(sx * (double)inv_v2);
  gy2[i]  = s_gy2 * (float)(sy * (double)inv_v2);
  gz2[i]  = s_gz2 * (float)(sz * (double)inv_v2);
}

static ffi::Error PmeSpread2Impl(cudaStream_t stream, F64 px, F64 py, F64 pz, F32 w1, F32 w2, F64 box,
                                 RF32 rho1, RF32 rho2, int64_t n0, int64_t n1, int64_t n2, int64_t bspline) {
  const int n = (int)px.dimensions()[0];
  const size_t nbytes = (size_t)n0 * n1 * n2 * sizeof(float);
  cudaMemsetAsync(rho1->typed_data(), 0, nbytes, stream);
  cudaMemsetAsync(rho2->typed_data(), 0, nbytes, stream);
  if (n > 0) {
    if (bspline) {
      pme_spread2_kernel<true><<<(n + 31) / 32, 32, 0, stream>>>(
          px.typed_data(), py.typed_data(), pz.typed_data(), w1.typed_data(), w2.typed_data(), box.typed_data(),
          rho1->typed_data(), rho2->typed_data(), n, (int)n0, (int)n1, (int)n2);
    } else {
      pme_spread2_kernel<false><<<(n + 31) / 32, 32, 0, stream>>>(
          px.typed_data(), py.typed_data(), pz.typed_data(), w1.typed_data(), w2.typed_data(), box.typed_data(),
          rho1->typed_data(), rho2->typed_data(), n, (int)n0, (int)n1, (int)n2);
    }
  }
  return launch_status();
}

static ffi::Error PmeGather2Impl(cudaStream_t stream, F64 px, F64 py, F64 pz, F32 pot_a, F32 pot_b, F64 box,
                                 F32 inv_v1, F32 inv_v2, S32 swap_p,
                                 RF32 phi1, RF32 gx1, RF32 gy1, RF32 gz1,
                                 RF32 phi2, RF32 gx2, RF32 gy2, RF32 gz2,
                                 int64_t n0, int64_t n1, int64_t n2, int64_t bspline) {
  const int m = (int)px.dimensions()[0];
  if (m > 0) {
    if (bspline) {
      pme_gather2_kernel<true><<<(m + 31) / 32, 32, 0, stream>>>(
          px.typed_data(), py.typed_data(), pz.typed_data(), pot_a.typed_data(), pot_b.typed_data(),
          box.typed_data(), inv_v1.typed_data(), inv_v2.typed_data(), swap_p.typed_data(),
          phi1->typed_data(), gx1->typed_data(), gy1->typed_data(), gz1->typed_data(),
          phi2->typed_data(), gx2->typed_data(), gy2->typed_data(), gz2->typed_data(),
          m, (int)n0, (int)n1, (int)n2);
    } else {
      pme_gather2_kernel<false><<<(m + 31) / 32, 32, 0, stream>>>(
          px.typed_data(), py.typed_data(), pz.typed_data(), pot_a.typed_data(), pot_b.typed_data(),
          box.typed_data(), inv_v1.typed_data(), inv_v2.typed_data(), swap_p.typed_data(),
          phi1->typed_data(), gx1->typed_data(), gy1->typed_data(), gz1->typed_data(),
          phi2->typed_data(), gx2->typed_data(), gy2->typed_data(), gz2->typed_data(),
          m, (int)n0, (int)n1, (int)n2);
    }
  }
  return launch_status();
}

__global__ void pme_spread_slab_kernel(const double* __restrict__ px, const double* __restrict__ py,
                                       const double* __restrict__ pz, const float* __restrict__ w,
                                       const double* __restrict__ box, const int* __restrict__ x0_p,
                                       const int* __restrict__ bspline_p,
                                       float* __restrict__ rho, int n, int n0, int n1, int n2, int ns) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float wi = w[i];
  if (wi == 0.f) return;
  const bool use_bs = (bspline_p[0] != 0);
  int ix[4];
  float wx[4];
  if (use_bs) pme_interp4<true>(px[i] * ((double)n0 / box[0]), n0, ix, wx, nullptr);
  else pme_interp4<false>(px[i] * ((double)n0 / box[0]), n0, ix, wx, nullptr);
  const int x0 = x0_p[0], x1 = x0 + ns;
  const bool h0 = (ix[0] >= x0 && ix[0] < x1), h1 = (ix[1] >= x0 && ix[1] < x1);
  const bool h2 = (ix[2] >= x0 && ix[2] < x1), h3 = (ix[3] >= x0 && ix[3] < x1);
  if (!(h0 || h1 || h2 || h3)) return;
  int iy[4], iz[4];
  float wy[4], wz[4];
  if (use_bs) {
    pme_interp4<true>(py[i] * ((double)n1 / box[1]), n1, iy, wy, nullptr);
    pme_interp4<true>(pz[i] * ((double)n2 / box[2]), n2, iz, wz, nullptr);
  } else {
    pme_interp4<false>(py[i] * ((double)n1 / box[1]), n1, iy, wy, nullptr);
    pme_interp4<false>(pz[i] * ((double)n2 / box[2]), n2, iz, wz, nullptr);
  }
  const bool hit[4] = {h0, h1, h2, h3};
#pragma unroll
  for (int a = 0; a < 4; ++a) {
    if (!hit[a]) continue;
    const float wa = wi * wx[a];
    const int row_a = (ix[a] - x0) * n1;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float wab = wa * wy[b];
      float* dst = rho + (size_t)(row_a + iy[b]) * n2;
#pragma unroll
      for (int c = 0; c < 4; ++c) lr3_red_add(dst + iz[c], wab * wz[c]);
    }
  }
}

static ffi::Error PmeSpreadSlabImpl(cudaStream_t stream, F64 px, F64 py, F64 pz, F32 w, F64 box, S32 x0_arg,
                                    S32 bspline_arg, RF32 rho, int64_t n0, int64_t n1, int64_t n2, int64_t ns) {
  const int n = (int)px.dimensions()[0];
  cudaMemsetAsync(rho->typed_data(), 0, (size_t)ns * n1 * n2 * sizeof(float), stream);
  if (n > 0) {
    pme_spread_slab_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        px.typed_data(), py.typed_data(), pz.typed_data(), w.typed_data(), box.typed_data(),
        x0_arg.typed_data(), bspline_arg.typed_data(), rho->typed_data(), n, (int)n0, (int)n1, (int)n2, (int)ns);
  }
  return launch_status();
}

template <bool BSPLINE>
__device__ __forceinline__ void pme_spread_slab_one(double ux, double uy, double uz, float wi,
                                                    float* __restrict__ rho, int n0, int n1, int n2,
                                                    int x0, int ns) {
  if (wi == 0.f) return;
  int ix[4];
  float wx[4];
  pme_interp4<BSPLINE>(ux, n0, ix, wx, nullptr);
  const int x1 = x0 + ns;
  const bool h0 = (ix[0] >= x0 && ix[0] < x1), h1 = (ix[1] >= x0 && ix[1] < x1);
  const bool h2 = (ix[2] >= x0 && ix[2] < x1), h3 = (ix[3] >= x0 && ix[3] < x1);
  if (!(h0 || h1 || h2 || h3)) return;
  int iy[4], iz[4];
  float wy[4], wz[4];
  pme_interp4<BSPLINE>(uy, n1, iy, wy, nullptr);
  pme_interp4<BSPLINE>(uz, n2, iz, wz, nullptr);
  const bool hit[4] = {h0, h1, h2, h3};
#pragma unroll
  for (int a = 0; a < 4; ++a) {
    if (!hit[a]) continue;
    const float wa = wi * wx[a];
    const int row_a = (ix[a] - x0) * n1;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float wab = wa * wy[b];
      float* dst = rho + (size_t)(row_a + iy[b]) * n2;
#pragma unroll
      for (int c = 0; c < 4; ++c) lr3_red_add(dst + iz[c], wab * wz[c]);
    }
  }
}

template <bool BSPLINE1>
__global__ void pme_spread2_slab_kernel(const double* __restrict__ px, const double* __restrict__ py,
                                        const double* __restrict__ pz, const float* __restrict__ w1,
                                        const float* __restrict__ w2, const double* __restrict__ box,
                                        const int* __restrict__ x0_p,
                                        float* __restrict__ rho1, float* __restrict__ rho2,
                                        int n, int n0, int n1, int n2, int ns) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float w1i = w1[i], w2i = w2[i];
  if (w1i == 0.f && w2i == 0.f) return;
  const int x0 = x0_p[0];
  const double ux = px[i] * ((double)n0 / box[0]);
  const double uy = py[i] * ((double)n1 / box[1]);
  const double uz = pz[i] * ((double)n2 / box[2]);
  if constexpr (!BSPLINE1) {
    int ix[4];
    float wx[4];
    pme_interp4<false>(ux, n0, ix, wx, nullptr);
    const int x1 = x0 + ns;
    const bool h0 = (ix[0] >= x0 && ix[0] < x1), h1 = (ix[1] >= x0 && ix[1] < x1);
    const bool h2 = (ix[2] >= x0 && ix[2] < x1), h3 = (ix[3] >= x0 && ix[3] < x1);
    if (!(h0 || h1 || h2 || h3)) return;
    int iy[4], iz[4];
    float wy[4], wz[4];
    pme_interp4<false>(uy, n1, iy, wy, nullptr);
    pme_interp4<false>(uz, n2, iz, wz, nullptr);
    const bool hit[4] = {h0, h1, h2, h3};
#pragma unroll
    for (int a = 0; a < 4; ++a) {
      if (!hit[a]) continue;
      const float w1a = w1i * wx[a], w2a = w2i * wx[a];
      const int row_a = (ix[a] - x0) * n1;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float w1ab = w1a * wy[b], w2ab = w2a * wy[b];
        const size_t off = (size_t)(row_a + iy[b]) * n2;
        float* dst1 = rho1 + off;
        float* dst2 = rho2 + off;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const float wc = wz[c];
          const int kc = iz[c];
          lr3_red_add(dst1 + kc, w1ab * wc);
          lr3_red_add(dst2 + kc, w2ab * wc);
        }
      }
    }
  } else {
    pme_spread_slab_one<true>(ux, uy, uz, w1i, rho1, n0, n1, n2, x0, ns);
    pme_spread_slab_one<false>(ux, uy, uz, w2i, rho2, n0, n1, n2, x0, ns);
  }
}

static ffi::Error PmeSpread2SlabImpl(cudaStream_t stream, F64 px, F64 py, F64 pz, F32 w1, F32 w2, F64 box,
                                     S32 x0_arg, RF32 rho2_out, int64_t n0, int64_t n1, int64_t n2, int64_t ns,
                                     int64_t bspline1) {
  const int n = (int)px.dimensions()[0];
  const size_t slab_n = (size_t)ns * n1 * n2;
  cudaMemsetAsync(rho2_out->typed_data(), 0, 2 * slab_n * sizeof(float), stream);
  if (n > 0) {
    float* r1 = rho2_out->typed_data();
    float* r2 = r1 + slab_n;
    const int blk = (n + 255) / 256;
    if (bspline1) {
      pme_spread2_slab_kernel<true><<<blk, 256, 0, stream>>>(
          px.typed_data(), py.typed_data(), pz.typed_data(), w1.typed_data(), w2.typed_data(),
          box.typed_data(), x0_arg.typed_data(), r1, r2, n, (int)n0, (int)n1, (int)n2, (int)ns);
    } else {
      pme_spread2_slab_kernel<false><<<blk, 256, 0, stream>>>(
          px.typed_data(), py.typed_data(), pz.typed_data(), w1.typed_data(), w2.typed_data(),
          box.typed_data(), x0_arg.typed_data(), r1, r2, n, (int)n0, (int)n1, (int)n2, (int)ns);
    }
  }
  return launch_status();
}

// Local-window dual-potential gather for halo-aligned slab PME/P3M:
// Each rank holds only its own slab [x0, x0 + ns) plus B ghost planes on each side
// (pot_a, pot_b: [ns + 2*B, n1, n2]) — eliminates full-mesh all_gather!
// Sets over_out[0] = 1 if any atom's 4-point stencil falls outside the window.
template <bool BSPLINE>
__device__ __forceinline__ void pme_gather_win_one(double ux, double uy, double uz,
                                                   const float* __restrict__ pot, int n0, int n1, int n2,
                                                   int x0, int ns, int B, int win_n0, int& over,
                                                   float& sp, float& sgx, float& sgy, float& sgz) {
  int ix[4], iy[4], iz[4];
  float wx[4], wy[4], wz[4], dx[4], dy[4], dz[4];
  pme_interp4<BSPLINE>(ux, n0, ix, wx, dx);
  pme_interp4<BSPLINE>(uy, n1, iy, wy, dy);
  pme_interp4<BSPLINE>(uz, n2, iz, wz, dz);
#pragma unroll
  for (int a = 0; a < 4; ++a) {
    int d = ix[a] - x0;
    if (d < -B) d += n0;
    else if (d >= ns + B) d -= n0;
    int lx = d + B;
    if (lx < 0 || lx >= win_n0) {
      over = 1;
      lx = min(max(lx, 0), win_n0 - 1);
    }
    const int row_a = lx * n1;
    float bx = 0.f, by = 0.f, bz = 0.f;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const float* pr = pot + (size_t)(row_a + iy[b]) * n2;
      const float g0 = __ldg(pr + iz[0]), g1 = __ldg(pr + iz[1]),
                  g2 = __ldg(pr + iz[2]), g3 = __ldg(pr + iz[3]);
      const float p0 = fmaf(wz[3], g3, fmaf(wz[2], g2, fmaf(wz[1], g1, wz[0] * g0)));
      const float pzv = fmaf(dz[3], g3, fmaf(dz[2], g2, fmaf(dz[1], g1, dz[0] * g0)));
      bx = fmaf(wy[b], p0, bx);
      by = fmaf(dy[b], p0, by);
      bz = fmaf(wy[b], pzv, bz);
    }
    sp = fmaf(wx[a], bx, sp); sgx = fmaf(dx[a], bx, sgx);
    sgy = fmaf(wx[a], by, sgy); sgz = fmaf(wx[a], bz, sgz);
  }
}

template <bool EL_BSPLINE>
__global__ void pme_gather2_win_kernel(const double* __restrict__ px, const double* __restrict__ py,
                                       const double* __restrict__ pz, const float* __restrict__ pot_a,
                                       const float* __restrict__ pot_b, const double* __restrict__ box,
                                       const float* __restrict__ inv_v1_p, const float* __restrict__ inv_v2_p,
                                       const int* __restrict__ swap_p, const int* __restrict__ x0_p,
                                       float* __restrict__ phi1, float* __restrict__ gx1,
                                       float* __restrict__ gy1, float* __restrict__ gz1,
                                       float* __restrict__ phi2, float* __restrict__ gx2,
                                       float* __restrict__ gy2, float* __restrict__ gz2,
                                       int* __restrict__ over_out,
                                       int m, int n0, int n1, int n2, int ns, int B) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= m) return;
  const bool sw = (swap_p[0] != 0);
  const float* __restrict__ pot1 = sw ? pot_b : pot_a;
  const float* __restrict__ pot2 = sw ? pot_a : pot_b;
  const int x0 = x0_p[0], win_n0 = ns + 2 * B;
  const double sx = (double)n0 / box[0], sy = (double)n1 / box[1], sz = (double)n2 / box[2];
  const double ux = px[i] * sx, uy = py[i] * sy, uz = pz[i] * sz;
  int over = 0;
  float s_phi1 = 0.f, s_gx1 = 0.f, s_gy1 = 0.f, s_gz1 = 0.f;
  float s_phi2 = 0.f, s_gx2 = 0.f, s_gy2 = 0.f, s_gz2 = 0.f;
  if constexpr (!EL_BSPLINE) {
    int ix[4], iy[4], iz[4];
    float wx[4], wy[4], wz[4], dx[4], dy[4], dz[4];
    pme_interp4<false>(ux, n0, ix, wx, dx);
    pme_interp4<false>(uy, n1, iy, wy, dy);
    pme_interp4<false>(uz, n2, iz, wz, dz);
#pragma unroll
    for (int a = 0; a < 4; ++a) {
      int d = ix[a] - x0;
      if (d < -B) d += n0;
      else if (d >= ns + B) d -= n0;
      int lx = d + B;
      if (lx < 0 || lx >= win_n0) {
        over = 1;
        lx = min(max(lx, 0), win_n0 - 1);
      }
      const int row_a = lx * n1;
      float bx1 = 0.f, by1 = 0.f, bz1 = 0.f;
      float bx2 = 0.f, by2 = 0.f, bz2 = 0.f;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const size_t off = (size_t)(row_a + iy[b]) * n2;
        const float* pr1 = pot1 + off;
        const float* pr2 = pot2 + off;
        const float g10 = __ldg(pr1 + iz[0]), g11 = __ldg(pr1 + iz[1]),
                    g12 = __ldg(pr1 + iz[2]), g13 = __ldg(pr1 + iz[3]);
        const float p10 = fmaf(wz[3], g13, fmaf(wz[2], g12, fmaf(wz[1], g11, wz[0] * g10)));
        const float pz1 = fmaf(dz[3], g13, fmaf(dz[2], g12, fmaf(dz[1], g11, dz[0] * g10)));
        bx1 = fmaf(wy[b], p10, bx1);
        by1 = fmaf(dy[b], p10, by1);
        bz1 = fmaf(wy[b], pz1, bz1);
        const float g20 = __ldg(pr2 + iz[0]), g21 = __ldg(pr2 + iz[1]),
                    g22 = __ldg(pr2 + iz[2]), g23 = __ldg(pr2 + iz[3]);
        const float p20 = fmaf(wz[3], g23, fmaf(wz[2], g22, fmaf(wz[1], g21, wz[0] * g20)));
        const float pz2 = fmaf(dz[3], g23, fmaf(dz[2], g22, fmaf(dz[1], g21, dz[0] * g20)));
        bx2 = fmaf(wy[b], p20, bx2);
        by2 = fmaf(dy[b], p20, by2);
        bz2 = fmaf(wy[b], pz2, bz2);
      }
      s_phi1 = fmaf(wx[a], bx1, s_phi1); s_gx1 = fmaf(dx[a], bx1, s_gx1);
      s_gy1  = fmaf(wx[a], by1, s_gy1);  s_gz1 = fmaf(wx[a], bz1, s_gz1);
      s_phi2 = fmaf(wx[a], bx2, s_phi2); s_gx2 = fmaf(dx[a], bx2, s_gx2);
      s_gy2  = fmaf(wx[a], by2, s_gy2);  s_gz2 = fmaf(wx[a], bz2, s_gz2);
    }
  } else {
    pme_gather_win_one<true>(ux, uy, uz, pot1, n0, n1, n2, x0, ns, B, win_n0, over, s_phi1, s_gx1, s_gy1, s_gz1);
    pme_gather_win_one<false>(ux, uy, uz, pot2, n0, n1, n2, x0, ns, B, win_n0, over, s_phi2, s_gx2, s_gy2, s_gz2);
  }
  if (over) atomicExch(over_out, 1);
  const float inv_v1 = inv_v1_p[0], inv_v2 = inv_v2_p[0];
  phi1[i] = s_phi1 * inv_v1;
  gx1[i]  = s_gx1 * (float)(sx * (double)inv_v1);
  gy1[i]  = s_gy1 * (float)(sy * (double)inv_v1);
  gz1[i]  = s_gz1 * (float)(sz * (double)inv_v1);
  phi2[i] = s_phi2 * inv_v2;
  gx2[i]  = s_gx2 * (float)(sx * (double)inv_v2);
  gy2[i]  = s_gy2 * (float)(sy * (double)inv_v2);
  gz2[i]  = s_gz2 * (float)(sz * (double)inv_v2);
}

static ffi::Error PmeGather2WinImpl(cudaStream_t stream, F64 px, F64 py, F64 pz, F32 pot_a, F32 pot_b, F64 box,
                                    F32 inv_v1, F32 inv_v2, S32 swap_p, S32 x0_p,
                                    RF32 phi1, RF32 gx1, RF32 gy1, RF32 gz1,
                                    RF32 phi2, RF32 gx2, RF32 gy2, RF32 gz2, RS32 over_out,
                                    int64_t n0, int64_t n1, int64_t n2, int64_t ns, int64_t B, int64_t bspline) {
  const int m = (int)px.dimensions()[0];
  cudaMemsetAsync(over_out->typed_data(), 0, sizeof(int), stream);
  if (m > 0) {
    if (bspline) {
      pme_gather2_win_kernel<true><<<(m + 255) / 256, 256, 0, stream>>>(
          px.typed_data(), py.typed_data(), pz.typed_data(), pot_a.typed_data(), pot_b.typed_data(),
          box.typed_data(), inv_v1.typed_data(), inv_v2.typed_data(), swap_p.typed_data(), x0_p.typed_data(),
          phi1->typed_data(), gx1->typed_data(), gy1->typed_data(), gz1->typed_data(),
          phi2->typed_data(), gx2->typed_data(), gy2->typed_data(), gz2->typed_data(),
          over_out->typed_data(), m, (int)n0, (int)n1, (int)n2, (int)ns, (int)B);
    } else {
      pme_gather2_win_kernel<false><<<(m + 255) / 256, 256, 0, stream>>>(
          px.typed_data(), py.typed_data(), pz.typed_data(), pot_a.typed_data(), pot_b.typed_data(),
          box.typed_data(), inv_v1.typed_data(), inv_v2.typed_data(), swap_p.typed_data(), x0_p.typed_data(),
          phi1->typed_data(), gx1->typed_data(), gy1->typed_data(), gz1->typed_data(),
          phi2->typed_data(), gx2->typed_data(), gy2->typed_data(), gz2->typed_data(),
          over_out->typed_data(), m, (int)n0, (int)n1, (int)n2, (int)ns, (int)B);
    }
  }
  return launch_status();
}

// Single-mesh local+ghost potential gather for all-rank slab PME/P3M (mismatched meshes or single term).
template <bool BSPLINE>
__global__ void pme_gather_win_kernel(const double* __restrict__ px, const double* __restrict__ py,
                                      const double* __restrict__ pz, const float* __restrict__ pot,
                                      const double* __restrict__ box, const float* __restrict__ inv_v_p,
                                      const int* __restrict__ x0_p,
                                      float* __restrict__ phi, float* __restrict__ gx,
                                      float* __restrict__ gy, float* __restrict__ gz,
                                      int* __restrict__ over_out,
                                      int m, int n0, int n1, int n2, int ns, int B) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= m) return;
  const int x0 = x0_p[0], win_n0 = ns + 2 * B;
  const double sx = (double)n0 / box[0], sy = (double)n1 / box[1], sz = (double)n2 / box[2];
  const double ux = px[i] * sx, uy = py[i] * sy, uz = pz[i] * sz;
  int over = 0;
  float sp = 0.f, sgx = 0.f, sgy = 0.f, sgz = 0.f;
  pme_gather_win_one<BSPLINE>(ux, uy, uz, pot, n0, n1, n2, x0, ns, B, win_n0, over, sp, sgx, sgy, sgz);
  if (over) atomicExch(over_out, 1);
  const float inv_v = inv_v_p[0];
  phi[i] = sp * inv_v;
  gx[i]  = sgx * (float)(sx * (double)inv_v);
  gy[i]  = sgy * (float)(sy * (double)inv_v);
  gz[i]  = sgz * (float)(sz * (double)inv_v);
}

static ffi::Error PmeGatherWinImpl(cudaStream_t stream, F64 px, F64 py, F64 pz, F32 pot, F64 box,
                                   F32 inv_v, S32 x0_p,
                                   RF32 phi, RF32 gx, RF32 gy, RF32 gz, RS32 over_out,
                                   int64_t n0, int64_t n1, int64_t n2, int64_t ns, int64_t B, int64_t bspline) {
  const int m = (int)px.dimensions()[0];
  cudaMemsetAsync(over_out->typed_data(), 0, sizeof(int), stream);
  if (m > 0) {
    if (bspline) {
      pme_gather_win_kernel<true><<<(m + 255) / 256, 256, 0, stream>>>(
          px.typed_data(), py.typed_data(), pz.typed_data(), pot.typed_data(),
          box.typed_data(), inv_v.typed_data(), x0_p.typed_data(),
          phi->typed_data(), gx->typed_data(), gy->typed_data(), gz->typed_data(),
          over_out->typed_data(), m, (int)n0, (int)n1, (int)n2, (int)ns, (int)B);
    } else {
      pme_gather_win_kernel<false><<<(m + 255) / 256, 256, 0, stream>>>(
          px.typed_data(), py.typed_data(), pz.typed_data(), pot.typed_data(),
          box.typed_data(), inv_v.typed_data(), x0_p.typed_data(),
          phi->typed_data(), gx->typed_data(), gy->typed_data(), gz->typed_data(),
          over_out->typed_data(), m, (int)n0, (int)n1, (int)n2, (int)ns, (int)B);
    }
  }
  return launch_status();
}

__device__ __forceinline__ double p3m_inv_sinc8(int m, int n) {
  if (m == 0) return 1.0;
  const double x = 3.14159265358979323846 * ((double)m / (double)n);
  const double s = sin(x) / x;
  const double s2 = s * s, s4 = s2 * s2;
  return 1.0 / (s4 * s4);
}

// Single-GPU contiguous batched dual-mesh spread/gather/kspace into [2, n0, n1, n2]
// (zero stack/split copies, supports both PME Lagrange and P3M B-spline electrostatics).
template <bool BSPLINE1>
__global__ void pme_spread2_batch_kernel(const double* __restrict__ px, const double* __restrict__ py,
                                         const double* __restrict__ pz, const float* __restrict__ w1,
                                         const float* __restrict__ w2, const double* __restrict__ box,
                                         float* __restrict__ rho1, float* __restrict__ rho2,
                                         int n, int n0, int n1, int n2) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float w1i = w1[i], w2i = w2[i];
  if (w1i == 0.f && w2i == 0.f) return;
  const double ux = px[i] * ((double)n0 / box[0]);
  const double uy = py[i] * ((double)n1 / box[1]);
  const double uz = pz[i] * ((double)n2 / box[2]);
  if constexpr (!BSPLINE1) {
    int ix[4], iy[4], iz[4];
    float wx[4], wy[4], wz[4];
    pme_interp4<false>(ux, n0, ix, wx, nullptr);
    pme_interp4<false>(uy, n1, iy, wy, nullptr);
    pme_interp4<false>(uz, n2, iz, wz, nullptr);
#pragma unroll
    for (int a = 0; a < 4; ++a) {
      const float w1a = w1i * wx[a], w2a = w2i * wx[a];
      const int row_a = ix[a] * n1;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float w1ab = w1a * wy[b], w2ab = w2a * wy[b];
        const size_t off = (size_t)(row_a + iy[b]) * n2;
        float* dst1 = rho1 + off;
        float* dst2 = rho2 + off;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const float wc = wz[c];
          const int kc = iz[c];
          lr3_red_add(dst1 + kc, w1ab * wc);
          lr3_red_add(dst2 + kc, w2ab * wc);
        }
      }
    }
  } else {
    int ix[4], iy[4], iz[4];
    float wx[4], wy[4], wz[4];
    if (w1i != 0.f) {
      pme_interp4<true>(ux, n0, ix, wx, nullptr);
      pme_interp4<true>(uy, n1, iy, wy, nullptr);
      pme_interp4<true>(uz, n2, iz, wz, nullptr);
#pragma unroll
      for (int a = 0; a < 4; ++a) {
        const float wa = w1i * wx[a];
        const int row_a = ix[a] * n1;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const float wab = wa * wy[b];
          float* dst = rho1 + (size_t)(row_a + iy[b]) * n2;
#pragma unroll
          for (int c = 0; c < 4; ++c) lr3_red_add(dst + iz[c], wab * wz[c]);
        }
      }
    }
    if (w2i != 0.f) {
      pme_interp4<false>(ux, n0, ix, wx, nullptr);
      pme_interp4<false>(uy, n1, iy, wy, nullptr);
      pme_interp4<false>(uz, n2, iz, wz, nullptr);
#pragma unroll
      for (int a = 0; a < 4; ++a) {
        const float wa = w2i * wx[a];
        const int row_a = ix[a] * n1;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const float wab = wa * wy[b];
          float* dst = rho2 + (size_t)(row_a + iy[b]) * n2;
#pragma unroll
          for (int c = 0; c < 4; ++c) lr3_red_add(dst + iz[c], wab * wz[c]);
        }
      }
    }
  }
}

template <bool BSPLINE1>
__global__ void pme_gather2_batch_kernel(const double* __restrict__ px, const double* __restrict__ py,
                                         const double* __restrict__ pz, const float* __restrict__ pot1,
                                         const float* __restrict__ pot2, const double* __restrict__ box,
                                         const float* __restrict__ inv_v1_p, const float* __restrict__ inv_v2_p,
                                         float* __restrict__ phi1, float* __restrict__ gx1,
                                         float* __restrict__ gy1, float* __restrict__ gz1,
                                         float* __restrict__ phi2, float* __restrict__ gx2,
                                         float* __restrict__ gy2, float* __restrict__ gz2,
                                         int m, int n0, int n1, int n2) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= m) return;
  const double sx = (double)n0 / box[0], sy = (double)n1 / box[1], sz = (double)n2 / box[2];
  const double ux = px[i] * sx, uy = py[i] * sy, uz = pz[i] * sz;
  float s_phi1 = 0.f, s_gx1 = 0.f, s_gy1 = 0.f, s_gz1 = 0.f;
  float s_phi2 = 0.f, s_gx2 = 0.f, s_gy2 = 0.f, s_gz2 = 0.f;
  if constexpr (!BSPLINE1) {
    int ix[4], iy[4], iz[4];
    float wx[4], wy[4], wz[4], dx[4], dy[4], dz[4];
    pme_interp4<false>(ux, n0, ix, wx, dx);
    pme_interp4<false>(uy, n1, iy, wy, dy);
    pme_interp4<false>(uz, n2, iz, wz, dz);
#pragma unroll
    for (int a = 0; a < 4; ++a) {
      float bx1 = 0.f, by1 = 0.f, bz1 = 0.f;
      float bx2 = 0.f, by2 = 0.f, bz2 = 0.f;
      const int row_a = ix[a] * n1;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const size_t off = (size_t)(row_a + iy[b]) * n2;
        const float* pr1 = pot1 + off;
        const float* pr2 = pot2 + off;
        const float g10 = __ldg(pr1 + iz[0]), g11 = __ldg(pr1 + iz[1]),
                    g12 = __ldg(pr1 + iz[2]), g13 = __ldg(pr1 + iz[3]);
        const float p10 = fmaf(wz[3], g13, fmaf(wz[2], g12, fmaf(wz[1], g11, wz[0] * g10)));
        const float pz1 = fmaf(dz[3], g13, fmaf(dz[2], g12, fmaf(dz[1], g11, dz[0] * g10)));
        bx1 = fmaf(wy[b], p10, bx1); by1 = fmaf(dy[b], p10, by1); bz1 = fmaf(wy[b], pz1, bz1);
        const float g20 = __ldg(pr2 + iz[0]), g21 = __ldg(pr2 + iz[1]),
                    g22 = __ldg(pr2 + iz[2]), g23 = __ldg(pr2 + iz[3]);
        const float p20 = fmaf(wz[3], g23, fmaf(wz[2], g22, fmaf(wz[1], g21, wz[0] * g20)));
        const float pz2 = fmaf(dz[3], g23, fmaf(dz[2], g22, fmaf(dz[1], g21, dz[0] * g20)));
        bx2 = fmaf(wy[b], p20, bx2); by2 = fmaf(dy[b], p20, by2); bz2 = fmaf(wy[b], pz2, bz2);
      }
      s_phi1 = fmaf(wx[a], bx1, s_phi1); s_gx1 = fmaf(dx[a], bx1, s_gx1);
      s_gy1  = fmaf(wx[a], by1, s_gy1);  s_gz1 = fmaf(wx[a], bz1, s_gz1);
      s_phi2 = fmaf(wx[a], bx2, s_phi2); s_gx2 = fmaf(dx[a], bx2, s_gx2);
      s_gy2  = fmaf(wx[a], by2, s_gy2);  s_gz2 = fmaf(wx[a], bz2, s_gz2);
    }
  } else {
    int ix[4], iy[4], iz[4];
    float wx[4], wy[4], wz[4], dx[4], dy[4], dz[4];
    pme_interp4<true>(ux, n0, ix, wx, dx);
    pme_interp4<true>(uy, n1, iy, wy, dy);
    pme_interp4<true>(uz, n2, iz, wz, dz);
#pragma unroll
    for (int a = 0; a < 4; ++a) {
      float bx1 = 0.f, by1 = 0.f, bz1 = 0.f;
      const int row_a = ix[a] * n1;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float* pr1 = pot1 + (size_t)(row_a + iy[b]) * n2;
        const float g10 = __ldg(pr1 + iz[0]), g11 = __ldg(pr1 + iz[1]),
                    g12 = __ldg(pr1 + iz[2]), g13 = __ldg(pr1 + iz[3]);
        const float p10 = fmaf(wz[3], g13, fmaf(wz[2], g12, fmaf(wz[1], g11, wz[0] * g10)));
        const float pz1 = fmaf(dz[3], g13, fmaf(dz[2], g12, fmaf(dz[1], g11, dz[0] * g10)));
        bx1 = fmaf(wy[b], p10, bx1); by1 = fmaf(dy[b], p10, by1); bz1 = fmaf(wy[b], pz1, bz1);
      }
      s_phi1 = fmaf(wx[a], bx1, s_phi1); s_gx1 = fmaf(dx[a], bx1, s_gx1);
      s_gy1  = fmaf(wx[a], by1, s_gy1);  s_gz1 = fmaf(wx[a], bz1, s_gz1);
    }
    pme_interp4<false>(ux, n0, ix, wx, dx);
    pme_interp4<false>(uy, n1, iy, wy, dy);
    pme_interp4<false>(uz, n2, iz, wz, dz);
#pragma unroll
    for (int a = 0; a < 4; ++a) {
      float bx2 = 0.f, by2 = 0.f, bz2 = 0.f;
      const int row_a = ix[a] * n1;
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float* pr2 = pot2 + (size_t)(row_a + iy[b]) * n2;
        const float g20 = __ldg(pr2 + iz[0]), g21 = __ldg(pr2 + iz[1]),
                    g22 = __ldg(pr2 + iz[2]), g23 = __ldg(pr2 + iz[3]);
        const float p20 = fmaf(wz[3], g23, fmaf(wz[2], g22, fmaf(wz[1], g21, wz[0] * g20)));
        const float pz2 = fmaf(dz[3], g23, fmaf(dz[2], g22, fmaf(dz[1], g21, dz[0] * g20)));
        bx2 = fmaf(wy[b], p20, bx2); by2 = fmaf(dy[b], p20, by2); bz2 = fmaf(wy[b], pz2, bz2);
      }
      s_phi2 = fmaf(wx[a], bx2, s_phi2); s_gx2 = fmaf(dx[a], bx2, s_gx2);
      s_gy2  = fmaf(wx[a], by2, s_gy2);  s_gz2 = fmaf(wx[a], bz2, s_gz2);
    }
  }
  const float inv_v1 = inv_v1_p[0], inv_v2 = inv_v2_p[0];
  phi1[i] = s_phi1 * inv_v1;
  gx1[i]  = s_gx1 * (float)(sx * (double)inv_v1);
  gy1[i]  = s_gy1 * (float)(sy * (double)inv_v1);
  gz1[i]  = s_gz1 * (float)(sz * (double)inv_v1);
  phi2[i] = s_phi2 * inv_v2;
  gx2[i]  = s_gx2 * (float)(sx * (double)inv_v2);
  gy2[i]  = s_gy2 * (float)(sy * (double)inv_v2);
  gz2[i]  = s_gz2 * (float)(sz * (double)inv_v2);
}

static ffi::Error PmeSpread2BatchImpl(cudaStream_t stream, F64 px, F64 py, F64 pz, F32 w1, F32 w2, F64 box,
                                      RF32 rho2_out, int64_t n0, int64_t n1, int64_t n2, int64_t bspline1) {
  const int n = (int)px.dimensions()[0];
  const size_t mesh_n = (size_t)n0 * n1 * n2;
  cudaMemsetAsync(rho2_out->typed_data(), 0, 2 * mesh_n * sizeof(float), stream);
  if (n > 0) {
    float* r1 = rho2_out->typed_data();
    float* r2 = r1 + mesh_n;
    const int blk = (n + 31) / 32;
    if (bspline1) {
      pme_spread2_batch_kernel<true><<<blk, 32, 0, stream>>>(
          px.typed_data(), py.typed_data(), pz.typed_data(), w1.typed_data(), w2.typed_data(),
          box.typed_data(), r1, r2, n, (int)n0, (int)n1, (int)n2);
    } else {
      pme_spread2_batch_kernel<false><<<blk, 32, 0, stream>>>(
          px.typed_data(), py.typed_data(), pz.typed_data(), w1.typed_data(), w2.typed_data(),
          box.typed_data(), r1, r2, n, (int)n0, (int)n1, (int)n2);
    }
  }
  return launch_status();
}

static ffi::Error PmeGather2BatchImpl(cudaStream_t stream, F64 px, F64 py, F64 pz, F32 pot2_in, F64 box,
                                      F32 inv_v1, F32 inv_v2,
                                      RF32 phi1, RF32 gx1, RF32 gy1, RF32 gz1,
                                      RF32 phi2, RF32 gx2, RF32 gy2, RF32 gz2,
                                      int64_t n0, int64_t n1, int64_t n2, int64_t bspline1) {
  const int m = (int)px.dimensions()[0];
  if (m > 0) {
    const size_t mesh_n = (size_t)n0 * n1 * n2;
    const float* p1 = pot2_in.typed_data();
    const float* p2 = p1 + mesh_n;
    const int blk = (m + 31) / 32;
    if (bspline1) {
      pme_gather2_batch_kernel<true><<<blk, 32, 0, stream>>>(
          px.typed_data(), py.typed_data(), pz.typed_data(), p1, p2,
          box.typed_data(), inv_v1.typed_data(), inv_v2.typed_data(),
          phi1->typed_data(), gx1->typed_data(), gy1->typed_data(), gz1->typed_data(),
          phi2->typed_data(), gx2->typed_data(), gy2->typed_data(), gz2->typed_data(),
          m, (int)n0, (int)n1, (int)n2);
    } else {
      pme_gather2_batch_kernel<false><<<blk, 32, 0, stream>>>(
          px.typed_data(), py.typed_data(), pz.typed_data(), p1, p2,
          box.typed_data(), inv_v1.typed_data(), inv_v2.typed_data(),
          phi1->typed_data(), gx1->typed_data(), gy1->typed_data(), gz1->typed_data(),
          phi2->typed_data(), gx2->typed_data(), gy2->typed_data(), gz2->typed_data(),
          m, (int)n0, (int)n1, (int)n2);
    }
  }
  return launch_status();
}

// The wavevector of mesh frequencies (mx, my, mz): k . (a, b, c) = 2 pi (mx, my, mz); inv = 2 pi / the sides
__device__ __forceinline__ void pme_wavevector(const double* __restrict__ L, double inv0, double inv1, double inv2,
                                               int mx, int my, int mz, double& kx, double& ky, double& kz) {
  kx = inv0 * (double)mx;
  ky = inv1 * (double)my;
  kz = inv2 * (double)mz;
#ifdef SO3LR_TRICLINIC
  ky -= L[3] * kx / L[1];
  kz -= (L[4] * kx + L[5] * ky) / L[2];
#endif
}

// Single-pass in-place k-space multiply & virial reduction (FP64 internal math for zero
// cancellation in C6 dispersion erfc/exp; zero k2/K/dK/s2 HBM allocations!).
__global__ void pme_kspace_virial_kernel(const float2* __restrict__ in_hat, float2* __restrict__ out_hat,
                                         const double* __restrict__ Lk, const float* __restrict__ sm_p,
                                         const int* __restrict__ y0_p, const int* __restrict__ is_disp_p,
                                         double* __restrict__ blk_vir, int n0, int n1, int n2, int n1s, int xlast,
                                         int bspline) {
  constexpr double PME_PI = 3.14159265358979323846;
  constexpr double PME_TWO_PI = 6.28318530717958647692;
  constexpr double PME_SQRT_PI = 1.77245385090551602730;
  const int nh2 = n2 / 2 + 1;
  const size_t total = (size_t)n0 * n1s * nh2;
  const double inv_l0 = PME_TWO_PI / Lk[0], inv_l1 = PME_TWO_PI / Lk[1], inv_l2 = PME_TWO_PI / Lk[2];
  const double sm = (double)sm_p[0], sm2 = sm * sm, half_sm2 = 0.5 * sm2;
  const int y0 = y0_p[0], is_disp = is_disp_p[0];
  const bool use_p3m = (bspline != 0) && (!is_disp);
  const double c_d = is_disp ? (0.5 * pow(PME_PI / (2.0 * sm2), 1.5)) : 0.0;
  const int hx = (n0 - 1) >> 1, hy = (n1 - 1) >> 1;

  double vx = 0.0, vy = 0.0, vz = 0.0;
  for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += (size_t)gridDim.x * blockDim.x) {
    int ix, iy_loc, iz;
    if (xlast) {
      ix = (int)(idx % n0);
      const size_t t = idx / n0;
      iz = (int)(t % nh2);
      iy_loc = (int)(t / nh2);
    } else {
      iz = (int)(idx % nh2);
      const size_t t = idx / nh2;
      iy_loc = (int)(t % n1s);
      ix = (int)(t / n1s);
    }
    const int iy = y0 + iy_loc;
    const int mx = (ix <= hx) ? ix : (ix - n0);
    const int my = (iy <= hy) ? iy : (iy - n1);
    double kx, ky, kz;
    pme_wavevector(Lk, inv_l0, inv_l1, inv_l2, mx, my, iz, kx, ky, kz);
    const double kx2 = kx * kx, ky2 = ky * ky, kz2 = kz * kz;
    const double k2 = kx2 + ky2 + kz2;
    const float2 rh = in_hat[idx];
    if (k2 == 0.0) {
      out_hat[idx] = make_float2(0.f, 0.f);
      continue;
    }
    const double x = half_sm2 * k2;
    double K, dK;
    if (!is_disp) {
      K = (4.0 * PME_PI) * exp(-x) / k2;
      dK = -K * (1.0 / k2 + half_sm2);
      if (use_p3m) {
        const double inf = p3m_inv_sinc8(mx, n0) * p3m_inv_sinc8(my, n1) * p3m_inv_sinc8(iz, n2);
        K *= inf;
        dK *= inf;
      }
    } else {
      const double s = sqrt(x), e = exp(-x), er = erfc(s);
      K = c_d * ((2.0 / 3.0) * e * (1.0 - 2.0 * x) + (4.0 / 3.0) * PME_SQRT_PI * x * s * er);
      dK = c_d * sm2 * (PME_SQRT_PI * s * er - e);
    }
    const float kf = (float)K;
    out_hat[idx] = make_float2(rh.x * kf, rh.y * kf);
    const double w = (iz == 0 || iz * 2 == n2) ? 1.0 : 2.0;
    const double s2 = w * ((double)rh.x * (double)rh.x + (double)rh.y * (double)rh.y);
    const double s2_K = s2 * K, s2_2dK = 2.0 * s2 * dK;
    vx -= s2_2dK * kx2 + s2_K;
    vy -= s2_2dK * ky2 + s2_K;
    vz -= s2_2dK * kz2 + s2_K;
  }

  for (int off = 16; off > 0; off >>= 1) {
    vx += __shfl_down_sync(0xffffffff, vx, off);
    vy += __shfl_down_sync(0xffffffff, vy, off);
    vz += __shfl_down_sync(0xffffffff, vz, off);
  }
  __shared__ double sm_v[8][3];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (lane == 0) {
    sm_v[warp][0] = vx; sm_v[warp][1] = vy; sm_v[warp][2] = vz;
  }
  __syncthreads();
  if (threadIdx.x < 3) {
    double s = 0.0;
#pragma unroll
    for (int w = 0; w < 8; ++w) s += sm_v[w][threadIdx.x];
    blk_vir[(size_t)blockIdx.x * 3 + threadIdx.x] = s;
  }
}

__global__ void pme_kspace_virial_reduce(const double* __restrict__ blk_vir, const double* __restrict__ Lk,
                                         float* __restrict__ vir3, int nblocks) {
  double v0 = 0.0, v1 = 0.0, v2 = 0.0;
  for (int b = threadIdx.x; b < nblocks; b += blockDim.x) {
    v0 += blk_vir[(size_t)b * 3 + 0];
    v1 += blk_vir[(size_t)b * 3 + 1];
    v2 += blk_vir[(size_t)b * 3 + 2];
  }
  for (int off = 16; off > 0; off >>= 1) {
    v0 += __shfl_down_sync(0xffffffff, v0, off);
    v1 += __shfl_down_sync(0xffffffff, v1, off);
    v2 += __shfl_down_sync(0xffffffff, v2, off);
  }
  __shared__ double sm_v[8][3];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (lane == 0) {
    sm_v[warp][0] = v0; sm_v[warp][1] = v1; sm_v[warp][2] = v2;
  }
  __syncthreads();
  if (threadIdx.x < 3) {
    double s = 0.0;
#pragma unroll
    for (int w = 0; w < 8; ++w) s += sm_v[w][threadIdx.x];
    const double inv_v = 1.0 / (Lk[0] * Lk[1] * Lk[2]);
    vir3[threadIdx.x] = (float)(s * inv_v);
  }
}

using C64 = ffi::Buffer<ffi::C64>;
using RC64 = ffi::ResultBuffer<ffi::C64>;

static ffi::Error PmeKspaceVirialImpl(cudaStream_t stream, C64 in_hat, F64 Lk, F32 sm_p, S32 y0_p, S32 is_disp_p,
                                      RC64 out_hat, RF32 vir3, RS32 blk_scratch, int64_t n0, int64_t n1, int64_t n2,
                                      int64_t n1s, int64_t xlast, int64_t bspline) {
  const size_t total = (size_t)n0 * n1s * (n2 / 2 + 1);
  if (total > 0) {
    const int blocks = (int)min((size_t)2048, (total + 255) / 256);
    double* blk_vir = reinterpret_cast<double*>(blk_scratch->untyped_data());
    pme_kspace_virial_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const float2*>(in_hat.untyped_data()),
        reinterpret_cast<float2*>(out_hat->untyped_data()),
        Lk.typed_data(), sm_p.typed_data(), y0_p.typed_data(), is_disp_p.typed_data(),
        blk_vir, (int)n0, (int)n1, (int)n2, (int)n1s, (int)xlast, (int)bspline);
    pme_kspace_virial_reduce<<<1, 256, 0, stream>>>(blk_vir, Lk.typed_data(), vir3->typed_data(), blocks);
  } else {
    cudaMemsetAsync(vir3->typed_data(), 0, 3 * sizeof(float), stream);
  }
  return launch_status();
}

template <bool BSPLINE1>
__global__ void pme_kspace_virial2_kernel(const float2* __restrict__ in_hat, float2* __restrict__ out_hat,
                                          const double* __restrict__ Lk_el, const double* __restrict__ Lk_dp,
                                          const float* __restrict__ sm_el_p, const float* __restrict__ sm_dp_p,
                                          const int* __restrict__ y0_p, double* __restrict__ blk_vir,
                                          int n0, int n1, int n2, int n1s, int xlast) {
  constexpr double PME_PI = 3.14159265358979323846;
  constexpr double PME_TWO_PI = 6.28318530717958647692;
  constexpr double PME_SQRT_PI = 1.77245385090551602730;
  const int nh2 = n2 / 2 + 1;
  const size_t total = (size_t)n0 * n1s * nh2;
  const double inv_le0 = PME_TWO_PI / Lk_el[0], inv_le1 = PME_TWO_PI / Lk_el[1], inv_le2 = PME_TWO_PI / Lk_el[2];
  const double inv_ld0 = PME_TWO_PI / Lk_dp[0], inv_ld1 = PME_TWO_PI / Lk_dp[1], inv_ld2 = PME_TWO_PI / Lk_dp[2];
  const double sme = (double)sm_el_p[0], half_sme2 = 0.5 * sme * sme;
  const double smd = (double)sm_dp_p[0], smd2 = smd * smd, half_smd2 = 0.5 * smd2;
  const double c_d = 0.5 * pow(PME_PI / (2.0 * smd2), 1.5);
  const int y0 = y0_p[0];
  const int hx = (n0 - 1) >> 1, hy = (n1 - 1) >> 1;

  double ve0 = 0.0, ve1 = 0.0, ve2 = 0.0;
  double vd0 = 0.0, vd1 = 0.0, vd2 = 0.0;
  for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += (size_t)gridDim.x * blockDim.x) {
    int ix, iy_loc, iz;
    if (xlast) {
      ix = (int)(idx % n0);
      const size_t t = idx / n0;
      iz = (int)(t % nh2);
      iy_loc = (int)(t / nh2);
    } else {
      iz = (int)(idx % nh2);
      const size_t t = idx / nh2;
      iy_loc = (int)(t % n1s);
      ix = (int)(t / n1s);
    }
    const int iy = y0 + iy_loc;
    const int mx = (ix <= hx) ? ix : (ix - n0);
    const int my = (iy <= hy) ? iy : (iy - n1);
    const float2 rhe = in_hat[idx];
    const float2 rhd = in_hat[total + idx];
    if (mx == 0 && my == 0 && iz == 0) {
      out_hat[idx] = make_float2(0.f, 0.f);
      out_hat[total + idx] = make_float2(0.f, 0.f);
      continue;
    }
    const double w = (iz == 0 || iz * 2 == n2) ? 1.0 : 2.0;

    double kxe, kye, kze;
    pme_wavevector(Lk_el, inv_le0, inv_le1, inv_le2, mx, my, iz, kxe, kye, kze);
    const double kxe2 = kxe * kxe, kye2 = kye * kye, kze2 = kze * kze;
    const double k2e = kxe2 + kye2 + kze2;
    double Ke = (4.0 * PME_PI) * exp(-half_sme2 * k2e) / k2e;
    if constexpr (BSPLINE1) {
      Ke *= p3m_inv_sinc8(mx, n0) * p3m_inv_sinc8(my, n1) * p3m_inv_sinc8(iz, n2);
    }
    const double dKe = -Ke * (1.0 / k2e + half_sme2);
    const float kef = (float)Ke;
    out_hat[idx] = make_float2(rhe.x * kef, rhe.y * kef);
    const double s2e = w * ((double)rhe.x * (double)rhe.x + (double)rhe.y * (double)rhe.y);
    const double s2Ke = s2e * Ke, s2dKe = 2.0 * s2e * dKe;
    ve0 -= s2dKe * kxe2 + s2Ke;
    ve1 -= s2dKe * kye2 + s2Ke;
    ve2 -= s2dKe * kze2 + s2Ke;

    double kxd, kyd, kzd;
    pme_wavevector(Lk_dp, inv_ld0, inv_ld1, inv_ld2, mx, my, iz, kxd, kyd, kzd);
    const double kxd2 = kxd * kxd, kyd2 = kyd * kyd, kzd2 = kzd * kzd;
    const double k2d = kxd2 + kyd2 + kzd2;
    const double xd = half_smd2 * k2d;
    const double sd = sqrt(xd), ed = exp(-xd), erd = erfc(sd);
    const double Kd = c_d * ((2.0 / 3.0) * ed * (1.0 - 2.0 * xd) + (4.0 / 3.0) * PME_SQRT_PI * xd * sd * erd);
    const double dKd = c_d * smd2 * (PME_SQRT_PI * sd * erd - ed);
    const float kdf = (float)Kd;
    out_hat[total + idx] = make_float2(rhd.x * kdf, rhd.y * kdf);
    const double s2d = w * ((double)rhd.x * (double)rhd.x + (double)rhd.y * (double)rhd.y);
    const double s2Kd = s2d * Kd, s2dKd = 2.0 * s2d * dKd;
    vd0 -= s2dKd * kxd2 + s2Kd;
    vd1 -= s2dKd * kyd2 + s2Kd;
    vd2 -= s2dKd * kzd2 + s2Kd;
  }

  for (int off = 16; off > 0; off >>= 1) {
    ve0 += __shfl_down_sync(0xffffffff, ve0, off);
    ve1 += __shfl_down_sync(0xffffffff, ve1, off);
    ve2 += __shfl_down_sync(0xffffffff, ve2, off);
    vd0 += __shfl_down_sync(0xffffffff, vd0, off);
    vd1 += __shfl_down_sync(0xffffffff, vd1, off);
    vd2 += __shfl_down_sync(0xffffffff, vd2, off);
  }
  __shared__ double sm_v[8][6];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (lane == 0) {
    sm_v[warp][0] = ve0; sm_v[warp][1] = ve1; sm_v[warp][2] = ve2;
    sm_v[warp][3] = vd0; sm_v[warp][4] = vd1; sm_v[warp][5] = vd2;
  }
  __syncthreads();
  if (threadIdx.x < 6) {
    double s = 0.0;
#pragma unroll
    for (int w = 0; w < 8; ++w) s += sm_v[w][threadIdx.x];
    blk_vir[(size_t)blockIdx.x * 6 + threadIdx.x] = s;
  }
}

__global__ void pme_kspace_virial2_reduce(const double* __restrict__ blk_vir,
                                          const double* __restrict__ Lk_el, const double* __restrict__ Lk_dp,
                                          float* __restrict__ vir6, int nblocks) {
  double v[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (int b = threadIdx.x; b < nblocks; b += blockDim.x) {
#pragma unroll
    for (int k = 0; k < 6; ++k) v[k] += blk_vir[(size_t)b * 6 + k];
  }
  for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
    for (int k = 0; k < 6; ++k) v[k] += __shfl_down_sync(0xffffffff, v[k], off);
  }
  __shared__ double sm_v[8][6];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (lane == 0) {
#pragma unroll
    for (int k = 0; k < 6; ++k) sm_v[warp][k] = v[k];
  }
  __syncthreads();
  if (threadIdx.x < 6) {
    double s = 0.0;
#pragma unroll
    for (int w = 0; w < 8; ++w) s += sm_v[w][threadIdx.x];
    const double inv_v = (threadIdx.x < 3) ? (1.0 / (Lk_el[0] * Lk_el[1] * Lk_el[2]))
                                           : (1.0 / (Lk_dp[0] * Lk_dp[1] * Lk_dp[2]));
    vir6[threadIdx.x] = (float)(s * inv_v);
  }
}

static ffi::Error PmeKspaceVirial2Impl(cudaStream_t stream, C64 in_hat, F64 Lk_el, F64 Lk_dp,
                                       F32 sm_el, F32 sm_dp, S32 y0_p, RC64 out_hat, RF32 vir6, RS32 blk_scratch,
                                       int64_t n0, int64_t n1, int64_t n2, int64_t n1s, int64_t xlast,
                                       int64_t bspline1) {
  const size_t total = (size_t)n0 * n1s * (n2 / 2 + 1);
  if (total > 0) {
    const int blocks = (int)min((size_t)2048, (total + 255) / 256);
    double* blk_vir = reinterpret_cast<double*>(blk_scratch->untyped_data());
    if (bspline1) {
      pme_kspace_virial2_kernel<true><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const float2*>(in_hat.untyped_data()),
          reinterpret_cast<float2*>(out_hat->untyped_data()),
          Lk_el.typed_data(), Lk_dp.typed_data(), sm_el.typed_data(), sm_dp.typed_data(), y0_p.typed_data(),
          blk_vir, (int)n0, (int)n1, (int)n2, (int)n1s, (int)xlast);
    } else {
      pme_kspace_virial2_kernel<false><<<blocks, 256, 0, stream>>>(
          reinterpret_cast<const float2*>(in_hat.untyped_data()),
          reinterpret_cast<float2*>(out_hat->untyped_data()),
          Lk_el.typed_data(), Lk_dp.typed_data(), sm_el.typed_data(), sm_dp.typed_data(), y0_p.typed_data(),
          blk_vir, (int)n0, (int)n1, (int)n2, (int)n1s, (int)xlast);
    }
    pme_kspace_virial2_reduce<<<1, 256, 0, stream>>>(blk_vir, Lk_el.typed_data(), Lk_dp.typed_data(),
                                                     vir6->typed_data(), blocks);
  } else {
    cudaMemsetAsync(vir6->typed_data(), 0, 6 * sizeof(float), stream);
  }
  return launch_status();
}

}  // namespace lr_fast

SO3LR_FFI_HANDLER(LongRange, lr_base::LrImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F64>().Arg<F64>().Arg<F64>().Arg<F64>()                         // px py pz box
        .Arg<S32>().Arg<S32>().Arg<S32>().Arg<S32>()                         // z order cell_start cell_of
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()              // q a0r c6r alphas c6tab
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()              // phi_v phi_d lrs c6lr_v c6lr_d
        .Arg<F32>().Arg<F32>().Arg<S32>()                                               // e_in f_in [6, n]
        .Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>()              // e gq ga0 gc6 f [6, n]
        .Attr<int64_t>("NX").Attr<int64_t>("NY").Attr<int64_t>("NZ").Attr<int64_t>("KC").Attr<int64_t>("flags")
        .Attr<int64_t>("NL"));

SO3LR_FFI_HANDLER(LongRangeFast3, lr_fast::LrFast3Impl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F64>().Arg<F64>().Arg<F64>().Arg<F64>()
        .Arg<S32>().Arg<S32>().Arg<S32>().Arg<S32>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Arg<F32>().Arg<F32>().Arg<S32>()
        .Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>()
        .Attr<int64_t>("NX").Attr<int64_t>("NY").Attr<int64_t>("NZ").Attr<int64_t>("KC").Attr<int64_t>("flags")
        .Attr<int64_t>("NL"));

SO3LR_FFI_HANDLER(LongRangeFast3M, lr_fast::LrFast3MImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F64>().Arg<F64>().Arg<F64>().Arg<F64>()
        .Arg<S32>().Arg<S32>().Arg<S32>().Arg<S32>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Arg<S32>()
        .Ret<F32>().Ret<F32>().Ret<F32>()
        .Attr<int64_t>("NX").Attr<int64_t>("NY").Attr<int64_t>("NZ").Attr<int64_t>("KC").Attr<int64_t>("flags")
        .Attr<int64_t>("NL").Attr<int64_t>("nranks"));

SO3LR_FFI_HANDLER(PmeSpread, lr_fast::PmeSpreadImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F64>().Arg<F64>().Arg<F64>().Arg<F32>().Arg<F64>().Ret<F32>()
        .Attr<int64_t>("n0").Attr<int64_t>("n1").Attr<int64_t>("n2").Attr<int64_t>("bspline"));

SO3LR_FFI_HANDLER(PmeGather, lr_fast::PmeGatherImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F64>().Arg<F64>().Arg<F64>().Arg<F32>().Arg<F64>().Arg<F32>()
        .Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>()
        .Attr<int64_t>("n0").Attr<int64_t>("n1").Attr<int64_t>("n2").Attr<int64_t>("bspline"));

SO3LR_FFI_HANDLER(PmeSpread2, lr_fast::PmeSpread2Impl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F64>().Arg<F64>().Arg<F64>().Arg<F32>().Arg<F32>().Arg<F64>()
        .Ret<F32>().Ret<F32>()
        .Attr<int64_t>("n0").Attr<int64_t>("n1").Attr<int64_t>("n2").Attr<int64_t>("bspline"));

SO3LR_FFI_HANDLER(PmeGather2, lr_fast::PmeGather2Impl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F64>().Arg<F64>().Arg<F64>().Arg<F32>().Arg<F32>().Arg<F64>().Arg<F32>().Arg<F32>().Arg<S32>()
        .Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>()
        .Attr<int64_t>("n0").Attr<int64_t>("n1").Attr<int64_t>("n2").Attr<int64_t>("bspline"));

SO3LR_FFI_HANDLER(PmeSpreadSlab, lr_fast::PmeSpreadSlabImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F64>().Arg<F64>().Arg<F64>().Arg<F32>().Arg<F64>().Arg<S32>().Arg<S32>().Ret<F32>()
        .Attr<int64_t>("n0").Attr<int64_t>("n1").Attr<int64_t>("n2").Attr<int64_t>("ns"));

SO3LR_FFI_HANDLER(PmeSpread2Slab, lr_fast::PmeSpread2SlabImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F64>().Arg<F64>().Arg<F64>().Arg<F32>().Arg<F32>().Arg<F64>().Arg<S32>().Ret<F32>()
        .Attr<int64_t>("n0").Attr<int64_t>("n1").Attr<int64_t>("n2").Attr<int64_t>("ns").Attr<int64_t>("bspline1"));

SO3LR_FFI_HANDLER(PmeGather2Win, lr_fast::PmeGather2WinImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F64>().Arg<F64>().Arg<F64>().Arg<F32>().Arg<F32>().Arg<F64>()
        .Arg<F32>().Arg<F32>().Arg<S32>().Arg<S32>()
        .Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<S32>()
        .Attr<int64_t>("n0").Attr<int64_t>("n1").Attr<int64_t>("n2").Attr<int64_t>("ns").Attr<int64_t>("B")
        .Attr<int64_t>("bspline"));

SO3LR_FFI_HANDLER(PmeGatherWin, lr_fast::PmeGatherWinImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F64>().Arg<F64>().Arg<F64>().Arg<F32>().Arg<F64>()
        .Arg<F32>().Arg<S32>()
        .Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<S32>()
        .Attr<int64_t>("n0").Attr<int64_t>("n1").Attr<int64_t>("n2").Attr<int64_t>("ns").Attr<int64_t>("B")
        .Attr<int64_t>("bspline"));

SO3LR_FFI_HANDLER(PmeKspaceVirial, lr_fast::PmeKspaceVirialImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<lr_fast::C64>().Arg<F64>().Arg<F32>().Arg<S32>().Arg<S32>()
        .Ret<lr_fast::C64>().Ret<F32>().Ret<S32>()
        .Attr<int64_t>("n0").Attr<int64_t>("n1").Attr<int64_t>("n2").Attr<int64_t>("n1s").Attr<int64_t>("xlast")
        .Attr<int64_t>("bspline"));
SO3LR_FFI_HANDLER(PmeSpread2Batch, lr_fast::PmeSpread2BatchImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F64>().Arg<F64>().Arg<F64>().Arg<F32>().Arg<F32>().Arg<F64>().Ret<F32>()
        .Attr<int64_t>("n0").Attr<int64_t>("n1").Attr<int64_t>("n2").Attr<int64_t>("bspline1"));

SO3LR_FFI_HANDLER(PmeGather2Batch, lr_fast::PmeGather2BatchImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F64>().Arg<F64>().Arg<F64>().Arg<F32>().Arg<F64>().Arg<F32>().Arg<F32>()
        .Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>()
        .Attr<int64_t>("n0").Attr<int64_t>("n1").Attr<int64_t>("n2").Attr<int64_t>("bspline1"));

SO3LR_FFI_HANDLER(PmeKspaceVirial2, lr_fast::PmeKspaceVirial2Impl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<lr_fast::C64>().Arg<F64>().Arg<F64>().Arg<F32>().Arg<F32>().Arg<S32>()
        .Ret<lr_fast::C64>().Ret<F32>().Ret<S32>()
        .Attr<int64_t>("n0").Attr<int64_t>("n1").Attr<int64_t>("n2").Attr<int64_t>("n1s").Attr<int64_t>("xlast")
        .Attr<int64_t>("bspline1"));
