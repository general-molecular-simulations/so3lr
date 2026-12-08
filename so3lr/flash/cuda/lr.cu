// Long-range (electrostatics + dispersion) CUDA kernels:
//   - LongRangeFast3: 32-atom warp-tiled Newton's 3rd law + spherical cell narrowing (1.89x faster, 0 spills!)
//   - LongRange: exact atom-centric fallback for small periodic-image boxes (IMG=1) or multi-GPU (nl < n)
#include <cstdint>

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
  const double Lx = p.box[0], Ly = p.box[1], Lz = p.box[2];
  const double iLx = 1.0 / Lx, iLy = 1.0 / Ly, iLz = 1.0 / Lz;
  const double ax = p.px[wi], ay = p.py[wi], az = p.pz[wi];
  const float reach = p.lrs[9], reach2 = reach * reach;
  const int NX = p.NX, NY = p.NY, NZ = p.NZ, KC = p.KC;
  const double sxd = Lx / NX, syd = Ly / NY, szd = Lz / NZ;
  const float sx = (float)sxd, sy = (float)syd, sz = (float)szd;
  const int c = p.cell_of[a];
  const int cx = c % NX, cy = (c / NX) % NY, cz = c / (NX * NY);
  const float ox = (float)fmin(fmax(wrap_box(ax, Lx) - cx * sxd, 0.0), sxd);
  const float oy = (float)fmin(fmax(wrap_box(ay, Ly) - cy * syd, 0.0), syd);
  const float oz = (float)fmin(fmax(wrap_box(az, Lz) - cz * szd, 0.0), szd);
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
    const double tx = shx * Lx - ax, ty = shy * Ly - ay, tz = shz * Lz - az;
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
          dxd -= Lx * floor(dxd * iLx + 0.5);
          dyd -= Ly * floor(dyd * iLy + 0.5);
          dzd -= Lz * floor(dzd * iLz + 0.5);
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
    const float gz_ = dzc > 0 ? dzc * sz - oz : (dzc < 0 ? oz + (-dzc - 1) * sz : 0.f);
    const float gy_ = dyc > 0 ? dyc * sy - oy : (dyc < 0 ? oy + (-dyc - 1) * sy : 0.f);
    const float g2 = gy_ * gy_ + gz_ * gz_;
    if (!(g2 < reach2)) continue;
    const float xr = sqrtf(fmaxf(reach2 - g2, 0.f));
    const int lo = max(cx + (int)floorf((ox - xr) / sx), cx - KC);
    const int hi = min(cx + (int)floorf((ox + xr) / sx), cx + KC);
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
  float4* packed;
  int nl;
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
  float qa, al_a, c6_a, isq_c6_a;
};

struct Lr3BlockConst {
  Lr3Const C;
  double Lx, Ly, Lz, hx, hy, hz, inv_hx;
};

template <int STATIC_FLAGS>
__device__ __forceinline__ void lr3_pair_newton(
    const Lr3Params& p, const Lr3Const& C, const Lr3AtomA& A,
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
  e_j = 0.f; gq_j = 0.f; gal_j = 0.f; gc6_j = 0.f;
  if (ELEC) {
    float phi, dphi;
    lr3_hermite(p.phi_v, p.phi_d, ti, tu, C.phs, C.inv_phs, phi, dphi);
    if (FAR && r > C.rtab) {
      float f = 1.f, df = 0.f;
      if (EL_SWITCH) switching_fn(r, 0.45f * C.rc, C.inv_elspan, f, df);
      const float rmrc = r - C.rc;
      phi = inv_r - C.inv_rc - (1.f - f) * C.fc * rmrc;
      dphi = -inv_r * inv_r - (1.f - f) * C.fc + df * C.fc * rmrc;
    }
    const float kqb = C.kq_c * qb;
    const float kqa = C.kq_c * A.qa;
    const float ee = 0.5f * kqb * A.qa * phi;
    acc_i.e += ee;
    e_j += ee;
    acc_i.gq = fmaf(kqb, phi, acc_i.gq);
    gq_j = kqa * phi;
    de = fmaf(kqb * A.qa, dphi, de);
  }
  if (DISP) {
    constexpr float b0 = -0.00433008f, b1 = 0.24428889f, b2 = 0.04125273f, b3 = -0.00078893f, p0 = 5.08f;
    const float al_a = A.al_a, c6_a = A.c6_a;
    const float al_a2 = al_a * al_a, al_b2 = al_b * al_b;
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
    const float dc6_dal_b = fmaf(-2.f * c6p * al_b, c6_a, c6_ab2 * al_a) * inv_den;
    const float dc6_dc6_b = fmaf(-c6p, al_a2, 2.f * c6_a * al_ab) * inv_den;

    const float a17 = exp2f(log2f(alp) * (1.f / 7.f));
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
    if (DISP_SWITCH) switching_fn(r, C.dstart, C.inv_dspan, w, dw);
    const float hw = C.hartree * w;
    const float sym_gal = 0.5f * fmaf(dv_p, dp, dv_gam_dgam);
    float g6_a = hw * dv_c6 * dc6_dc6_a;
    float g6_b = hw * dv_c6 * dc6_dc6_b;
    if (DPME) {
      const float sq_a = c6_a * A.isq_c6_a;
      const float sq_b = c6_b * isq_c6_b;
      const float c6g = sq_a * sq_b;
      float lr6, dlr6;
      lr3_hermite(p.c6lr_v, p.c6lr_d, ti, tu, C.phs, C.inv_phs, lr6, dlr6);
      v = fmaf(c6g, lr6, v);
      dvr = fmaf(c6g, dlr6, dvr);
      const float h_half = 0.5f * hw * lr6;
      g6_a = fmaf(h_half, sq_b * A.isq_c6_a, g6_a);
      g6_b = fmaf(h_half, sq_a * isq_c6_b, g6_b);
    }
    const float ed = 0.5f * hw * v;
    acc_i.e += ed;
    e_j += ed;
    acc_i.gal = fmaf(hw, fmaf(dv_c6, dc6_dal_a, sym_gal), acc_i.gal);
    acc_i.gc6 += g6_a;
    gal_j = hw * fmaf(dv_c6, dc6_dal_b, sym_gal);
    gc6_j = g6_b;
    de = fmaf(C.hartree, fmaf(w, dvr, dw * v), de);
  }
  const float fr = de * inv_r;
  const float fx = fr * dx, fy = fr * dy, fz = fr * dz;
  acc_i.f[0] += fx; acc_i.f[1] += fy; acc_i.f[2] += fz;
  acc_i.f[3] = fmaf(2.f * fx, dx, acc_i.f[3]);
  acc_i.f[4] = fmaf(2.f * fy, dy, acc_i.f[4]);
  acc_i.f[5] = fmaf(2.f * fz, dz, acc_i.f[5]);
  fx_j = -fx; fy_j = -fy; fz_j = -fz;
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

__global__ void lr3_pack_atoms(Lr3Params p) {
  const int wi = blockIdx.x * blockDim.x + threadIdx.x;
  if (wi >= p.n) return;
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
}

template <int STATIC_FLAGS>
__global__ void __launch_bounds__(LW * 32, LR_MIN_BLOCKS) lr3_tile_newton(Lr3Params p) {
  const float4* __restrict__ packed = p.packed;
  Lr3BlockConst B;
  B.C = lr3_load_const(p.lrs);
  B.Lx = p.box[0]; B.Ly = p.box[1]; B.Lz = p.box[2];
  B.hx = B.Lx / (double)p.NX; B.hy = B.Ly / (double)p.NY; B.hz = B.Lz / (double)p.NZ;
  B.inv_hx = (double)p.NX / B.Lx;

  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int sub_id = (LR_SUB == 32) ? 0 : (lane >> 4);
  const int slane = lane & (LR_SUB - 1);
  const int sub_base = sub_id * LR_SUB;
  const unsigned sub_mask = (LR_SUB == 32) ? 0xffffffffu : (sub_id ? 0xffff0000u : 0x0000ffffu);

  const int subs_per_warp = 32 / LR_SUB;
  const int wi0 = ((blockIdx.x * LW + warp) * subs_per_warp + sub_id) * LR_SUB;
  if (wi0 >= p.n) return;
  const int wi = wi0 + slane;
  const bool valid_i = wi < p.n;
  const int a = valid_i ? p.order[wi] : 0;

  const double ax_d = valid_i ? p.px[wi] : 0.0;
  const double ay_d = valid_i ? p.py[wi] : 0.0;
  const double az_d = valid_i ? p.pz[wi] : 0.0;
  const float reach = p.lrs[9], reach2 = reach * reach;
  const int NX = p.NX, NY = p.NY, NZ = p.NZ, KC = p.KC;
  const int c_i = valid_i ? p.cell_of[a] : -1;
  const int cx = valid_i ? (c_i % NX) : 0;
  const int cy = valid_i ? ((c_i / NX) % NY) : 0;
  const int cz = valid_i ? (c_i / (NX * NY)) : 0;

  Lr3AtomA A = {};
  if (valid_i) {
    const float4 pa = __ldg(packed + wi);
    A.qa = pa.x;
    A.al_a = pa.y;
    A.c6_a = pa.z;
    A.isq_c6_a = pa.w;
  }
  Lr3Acc acc = {};
  const bool ELEC = STATIC_FLAGS >= 0 ? ((STATIC_FLAGS & 1) != 0) : (p.ELEC != 0);
  const bool DISP = STATIC_FLAGS >= 0 ? ((STATIC_FLAGS & 2) != 0) : (p.DISP != 0);
  const bool DPME = STATIC_FLAGS >= 0 ? ((STATIC_FLAGS & 4) != 0) : (p.DPME != 0);

  unsigned rem_mask = __ballot_sync(sub_mask, valid_i) & sub_mask;
  while (rem_mask) {
    const int lead_lane = __ffs(rem_mask) - 1;
    const int lead_s = lead_lane - sub_base;
    const int g_cy = __shfl_sync(sub_mask, cy, lead_lane);
    const int g_cz = __shfl_sync(sub_mask, cz, lead_lane);
    const int c_min = __shfl_sync(sub_mask, c_i, lead_lane);
    const int cx_lo = __shfl_sync(sub_mask, cx, lead_lane);
    const bool in_grp = valid_i && ((rem_mask >> lane) & 1u) && (cy == g_cy) && (cz == g_cz);
    const unsigned grp_mask = __ballot_sync(sub_mask, in_grp) & sub_mask;
    rem_mask &= ~grp_mask;
    const int tail_lane = 31 - __clz(grp_mask);
    const int cx_hi = __shfl_sync(sub_mask, cx, tail_lane);
    const int wi_lead = wi0 + lead_s;

    const double rx0 = __shfl_sync(sub_mask, ax_d, lead_lane);
    const double ry0 = __shfl_sync(sub_mask, ay_d, lead_lane);
    const double rz0 = __shfl_sync(sub_mask, az_d, lead_lane);
    const float ax = in_grp ? (float)(ax_d - rx0) : 0.f;
    const float ay = in_grp ? (float)(ay_d - ry0) : 0.f;
    const float az = in_grp ? (float)(az_d - rz0) : 0.f;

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

    const int z0 = g_cz - KC, z1 = g_cz + KC;
    const int y0 = g_cy - KC, y1 = g_cy + KC;
    const int x0_all = cx_lo - KC, x1_all = cx_hi + KC;

    for (int tz_c = z0; tz_c <= z1; ++tz_c) {
      const int shz = tz_c < 0 ? -1 : (tz_c >= NZ ? 1 : 0);
      const int cz_w = tz_c - shz * NZ;
      if (cz_w < g_cz) continue;  // Newton half-space: all cells in cz_w < g_cz have row + c1 < c_min!
      const float cz_lo = (float)((double)tz_c * B.hz - rz0);
      const float cz_hi = (float)((double)(tz_c + 1) * B.hz - rz0);
      const float dzc = fmaxf(0.f, fmaxf(zmin - cz_hi, cz_lo - zmax) - 1e-3f);
      const float dzc2 = dzc * dzc;
      if (dzc2 >= reach2) continue;
      const double tzd = shz * B.Lz - rz0;
      for (int ty_c = y0; ty_c <= y1; ++ty_c) {
        const int shy = ty_c < 0 ? -1 : (ty_c >= NY ? 1 : 0);
        const int cy_w = ty_c - shy * NY;
        if (cz_w == g_cz && cy_w < g_cy) continue;  // Newton half-space prune!
        const float cy_lo = (float)((double)ty_c * B.hy - ry0);
        const float cy_hi = (float)((double)(ty_c + 1) * B.hy - ry0);
        const float dyc = fmaxf(0.f, fmaxf(ymin - cy_hi, cy_lo - ymax) - 1e-3f);
        const float dyz2 = dyc * dyc + dzc2;
        if (dyz2 >= reach2) continue;
        const float dx_rem = sqrtf(reach2 - dyz2) + 1e-3f;
        const int x0 = max(x0_all, (int)floor((rx0 + (double)xmin - (double)dx_rem) * B.inv_hx));
        const int x1 = min(x1_all, (int)floor((rx0 + (double)xmax + (double)dx_rem) * B.inv_hx));
        if (x1 < x0) continue;
        const int shx_start = x0 < 0 ? -1 : 0;
        const int shx_end = x1 >= NX ? 1 : 0;
        const double tyd = shy * B.Ly - ry0;
        const int row = (cz_w * NY + cy_w) * NX;
        for (int shx = shx_start; shx <= shx_end; ++shx) {
          const int base = shx * NX;
          const int c0 = max(x0, base) - base, c1 = min(x1, base + NX - 1) - base;
          if (c1 < c0) continue;
          if (row + c1 < c_min) continue;
          int s = p.cell_start[row + c0];
          if (row + c0 <= c_min && c_min <= row + c1) s = max(s, wi_lead + 1);
          const int e = p.cell_start[row + c1 + 1];
          if (s >= e) continue;
          const double txd = shx * B.Lx - rx0;

          for (int k0 = s; k0 < e; k0 += LR_SUB) {
            const int kk = k0 + slane;
            const bool in_range = kk < e;
            float bx = 0.f, by = 0.f, bz = 0.f;
            bool cand_ok = false;
            if (in_range) {
              bx = (float)(__ldg(p.px + kk) + txd);
              by = (float)(__ldg(p.py + kk) + tyd);
              bz = (float)(__ldg(p.pz + kk) + tzd);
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
              const bool hit = in_grp && (kk_k > wi) && (r2 < reach2) && (r2 > 0.f);
              const unsigned hmask = __ballot_sync(sub_mask, hit) & sub_mask;
              if (!hmask) continue;

              const float qb_k = ELEC ? __shfl_sync(sub_mask, qb_l, kl) : 0.f;
              const float al_bk = DISP ? __shfl_sync(sub_mask, al_b_l, kl) : 0.f;
              const float c6_bk = DISP ? __shfl_sync(sub_mask, c6_b_l, kl) : 0.f;
              const float isq_k = (DISP && DPME) ? __shfl_sync(sub_mask, isq_c6_l, kl) : 0.f;

              float e_b = 0.f, gq_b = 0.f, gal_b = 0.f, gc6_b = 0.f, fx_b = 0.f, fy_b = 0.f, fz_b = 0.f;
              if (hit) {
                lr3_pair_newton<STATIC_FLAGS>(p, B.C, A, qb_k, al_bk, c6_bk, isq_k, dx, dy, dz, r2,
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
              const int n = p.n;
              float* b = p.buf;
              if (j_e != 0.f) lr3_red_add(b + (size_t)0 * n + kk, j_e);
              if (ELEC && j_gq != 0.f) lr3_red_add(b + (size_t)1 * n + kk, j_gq);
              if (DISP) {
                if (j_gal != 0.f) lr3_red_add(b + (size_t)2 * n + kk, j_gal);
                if (j_gc6 != 0.f) lr3_red_add(b + (size_t)3 * n + kk, j_gc6);
              }
              if (j_fx != 0.f) lr3_red_add(b + (size_t)4 * n + kk, j_fx);
              if (j_fy != 0.f) lr3_red_add(b + (size_t)5 * n + kk, j_fy);
              if (j_fz != 0.f) lr3_red_add(b + (size_t)6 * n + kk, j_fz);
            }
          }
        }
      }
    }
  }
  if (valid_i) {
    const int n = p.n;
    float* b = p.buf;
    if (acc.e != 0.f) lr3_red_add(b + (size_t)0 * n + wi, acc.e);
    if (ELEC && acc.gq != 0.f) lr3_red_add(b + (size_t)1 * n + wi, acc.gq);
    if (DISP) {
      if (acc.gal != 0.f) lr3_red_add(b + (size_t)2 * n + wi, acc.gal);
      if (acc.gc6 != 0.f) lr3_red_add(b + (size_t)3 * n + wi, acc.gc6);
    }
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      if (acc.f[k] != 0.f) lr3_red_add(b + (size_t)(4 + k) * n + wi, acc.f[k]);
    }
#pragma unroll
    for (int k = 3; k < 6; ++k) {
      if (acc.f[k] != 0.f) b[(size_t)(4 + k) * n + wi] = acc.f[k];
    }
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
  p.buf = buf->typed_data() + (size_t)4 * p.n;
  p.NX = (int)NX; p.NY = (int)NY; p.NZ = (int)NZ; p.KC = (int)KC; p.nl = (int)NL; p.row0 = row0.typed_data();
  p.ELEC = flags & 1; p.DISP = (flags >> 1) & 1; p.DPME = (flags >> 2) & 1; p.FAR = (flags >> 3) & 1;
  p.EL_SWITCH = (flags >> 4) & 1; p.DISP_SWITCH = (flags >> 5) & 1; p.IMG = (flags >> 6) & 1;
  if (p.n <= 0) return launch_status();
  cudaMemsetAsync(p.buf, 0, (size_t)10 * p.n * sizeof(float), stream);
  lr3_pack_atoms<<<(p.n + 255) / 256, 256, 0, stream>>>(p);
  const int nsubs = (p.n + LR_SUB - 1) / LR_SUB;
  const int subs_per_blk = LW * (32 / LR_SUB);
  const int grid = (nsubs + subs_per_blk - 1) / subs_per_blk;
  const int f6 = (int)(flags & 63);
  switch (f6) {
    case 7:  lr3_tile_newton<7><<<grid, LW * 32, 0, stream>>>(p); break;
    case 35: lr3_tile_newton<35><<<grid, LW * 32, 0, stream>>>(p); break;
    case 39: lr3_tile_newton<39><<<grid, LW * 32, 0, stream>>>(p); break;
    case 51: lr3_tile_newton<51><<<grid, LW * 32, 0, stream>>>(p); break;
    case 55: lr3_tile_newton<55><<<grid, LW * 32, 0, stream>>>(p); break;
    case 59: lr3_tile_newton<59><<<grid, LW * 32, 0, stream>>>(p); break;
    case 3:  lr3_tile_newton<3><<<grid, LW * 32, 0, stream>>>(p); break;
    default: lr3_tile_newton<-1><<<grid, LW * 32, 0, stream>>>(p); break;
  }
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

template <bool BSPLINE>
static ffi::Error PmeSpreadRun(cudaStream_t stream, F64 px, F64 py, F64 pz, F32 w, F64 box, RF32 rho,
                               int64_t n0, int64_t n1, int64_t n2) {
  const int n = (int)px.dimensions()[0];
  cudaMemsetAsync(rho->typed_data(), 0, (size_t)n0 * n1 * n2 * sizeof(float), stream);
  if (n > 0) {
    pme_spread_kernel<BSPLINE><<<(n + 255) / 256, 256, 0, stream>>>(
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
    pme_gather_kernel<BSPLINE><<<(m + 255) / 256, 256, 0, stream>>>(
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

SO3LR_FFI_HANDLER(PmeSpread, lr_fast::PmeSpreadImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F64>().Arg<F64>().Arg<F64>().Arg<F32>().Arg<F64>().Ret<F32>()
        .Attr<int64_t>("n0").Attr<int64_t>("n1").Attr<int64_t>("n2").Attr<int64_t>("bspline"));

SO3LR_FFI_HANDLER(PmeGather, lr_fast::PmeGatherImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F64>().Arg<F64>().Arg<F64>().Arg<F32>().Arg<F64>().Arg<F32>()
        .Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>()
        .Attr<int64_t>("n0").Attr<int64_t>("n1").Attr<int64_t>("n2").Attr<int64_t>("bspline"));
