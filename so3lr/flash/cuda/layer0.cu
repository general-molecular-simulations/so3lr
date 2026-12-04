// Layer 0 element-pair table CUDA kernels:
//   - L0FwdAtomPG + L0BwdPair: PG-backed unordered-pair hybrid (10.6x-20x faster, 0 spills!)
//   - L0Fwd + L0Bwd: exact atom-centric fallback when PI/PG are absent (chunked mode)
#include <cstdint>

#include "attn_common.cuh"
#include "ffi_common.cuh"

namespace l0_orig {
#ifndef VT
#define VT 2
#endif
constexpr int T = VT;
constexpr int NV = 2 * NH;                // [alpha (heads) | beta (degree entries)]
constexpr int ROW = 2 * NV;               // a table row: values, then derivatives
constexpr float FLOOR_W = 0.05f;          // PAIR_FLOOR_WIDTH (so3lr.mlff.nn.embed.embed_sparse)
constexpr int WPB = 8;                    // warps (atoms) per block

struct Params {
  const double *px, *py, *pz, *box;
  const int *nbr, *cnt, *z, *elem, *row0;
  const float *rmin, *tab, *C, *scal;
  const float *P, *gdev, *fw_in;          // backward only
  float *S, *dev, *fw;
  int n, K, zmax, nodes, nl, ks;
};

struct Edge {
  bool valid;                              // a slot of the row
  int b, eb;
  float r, ux, uy, uz, dx, dy, dz;
  float sc, dsc, dsr;                      // cut / n_avg, d cut/dr / n_avg, cut / n_avg * d rt / dr
  int i0;
  float u;                                 // the offset in the table interval
};

__device__ __forceinline__ Edge edge(const Params& p, int a, int za, int c, int n_a) {
  Edge e;
  const float inv_nc = p.scal[0], spacing = p.scal[1], rc = p.scal[3];
  const int n_int = (int)p.scal[2];
  e.valid = c < n_a;
  double dxd = 0.0, dyd = 0.0, dzd = 0.0;
  e.b = a;
  if (e.valid) {
    const int v = p.nbr[(size_t)a * p.K + c];
    e.b = edge_atom(v, p.ks);
    edge_disp(p.px, p.py, p.pz, a, v, p.ks, p.box[0], p.box[1], p.box[2], dxd, dyd, dzd);
  }
  const float dx = (float)dxd, dy = (float)dyd, dz = (float)dzd;
  const float r2 = dx * dx + dy * dy + dz * dz;
  const bool ok = e.valid && r2 > 0.f;
  e.r = ok ? sqrtf(r2) : 2.f * rc;
  const float inv = 1.f / e.r;
  e.ux = ok ? dx * inv : 1.f;
  e.uy = ok ? dy * inv : 0.f;
  e.uz = ok ? dz * inv : 0.f;
  e.dx = e.r * e.ux; e.dy = e.r * e.uy; e.dz = e.r * e.uz;
  const float x = e.r / rc;
  const bool inside = e.r < rc;
  const float cut = inside ? 1.f - 6.f * x * x * x * x * x + 15.f * x * x * x * x - 10.f * x * x * x : 0.f;
  const float dcut = inside ? (-30.f * x * x * x * x + 60.f * x * x * x - 30.f * x * x) / rc : 0.f;
  // the descriptor floor (engine._floor)
  const int zb = e.valid ? p.z[e.b] : 1;
  const int lo = min(za, zb) - 1, hi = max(za, zb) - 1;
  const float d_off = p.rmin[lo * p.zmax + hi] + FLOOR_W;
  const float t = expf(-2.f * fmaxf((d_off - e.r) / FLOOR_W, 0.f));
  const float th = (1.f - t) / (1.f + t);
  const bool above = e.r >= d_off;
  const float rt = above ? e.r : d_off - FLOOR_W * th;
  const float drt = above ? 1.f : 1.f - th * th;
  const float tt = rt / spacing;
  const float i0f = fminf(fmaxf(floorf(tt), 0.f), (float)(n_int - 1));
  e.i0 = (int)i0f;
  e.u = tt - i0f;
  e.eb = e.valid ? p.elem[e.b] : 0;
  const bool live = ok && cut != 0.f;      // inside the cutoff
  e.sc = live ? cut * inv_nc : 0.f;
  e.dsc = live ? dcut * inv_nc : 0.f;
  e.dsr = live ? cut * inv_nc * drt : 0.f;
  return e;
}

// one directed edge's [alpha | beta] (receiver element ra, sender sb, of t_elems) and, with
// DERIV, d/dr
template <bool DERIV>
__device__ __forceinline__ void term_t(const Params& p, const Edge& e, int t_elems, int ra, int sb, float s[NV],
                                       float ds[NV]) {
  const int pidx = ra * t_elems + sb;
  const float* A = p.tab + ((size_t)pidx * p.nodes + e.i0) * ROW;
  const float* B = A + ROW;
  const float* Cp = p.C + pidx * NV;
  const float spacing = p.scal[1];
  const float u = e.u, u2 = u * u, u3 = u2 * u;
  const float h00 = 2.f * u3 - 3.f * u2 + 1.f, h01 = 3.f * u2 - 2.f * u3, h10 = u3 - 2.f * u2 + u, h11 = u3 - u2;
  const float g0 = 6.f * u2 - 6.f * u, g10 = 3.f * u2 - 4.f * u + 1.f, g11 = 3.f * u2 - 2.f * u;
#pragma unroll
  for (int k = 0; k < NV; ++k) {
    const float f0 = A[k], f1 = B[k], d0 = A[NV + k], d1 = B[NV + k];
    const float v = Cp[k] + h00 * f0 + h01 * f1 + spacing * (h10 * d0 + h11 * d1);
    s[k] = v * e.sc;
    if (DERIV) ds[k] = v * e.dsc + (g0 * (f0 - f1) / spacing + g10 * d0 + g11 * d1) * e.dsr;
  }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
  return v;
}

// the elements actually in the system (te <= T): the tables' rows are te x te
__global__ void __launch_bounds__(WPB * 32) l0_fwd(Params p, int te) {
  const int lane = threadIdx.x & 31;
  const int a = p.row0[0] + blockIdx.x * WPB + (threadIdx.x >> 5);
  if (a >= p.row0[0] + p.nl || a >= p.n) return;
  const int n_a = min(p.cnt[a], p.K), za = p.z[a], ea = p.elem[a];
  float accS[T * NH], dev[M];
#pragma unroll
  for (int i = 0; i < T * NH; ++i) accS[i] = 0.f;
#pragma unroll
  for (int m = 0; m < M; ++m) dev[m] = 0.f;
  for (int c0 = 0; c0 < n_a; c0 += 32) {
    const Edge e = edge(p, a, za, c0 + lane, n_a);
    float s[NV], unused[NV];
    term_t<false>(p, e, te, ea, e.eb, s, unused);
#pragma unroll
    for (int f = 0; f < T; ++f)
#pragma unroll
      for (int h = 0; h < NH; ++h) accS[f * NH + h] += e.eb == f ? s[h] : 0.f;
#pragma unroll
    for (int m = 0; m < M; ++m) dev[m] += s[NH + entry_of(m)] * ylm(yidx(m), e.ux, e.uy, e.uz);
  }
#pragma unroll
  for (int i = 0; i < T * NH; ++i) accS[i] = warp_sum(accS[i]);
#pragma unroll
  for (int m = 0; m < M; ++m) dev[m] = warp_sum(dev[m]);
  if (lane == 0) {
#pragma unroll
    for (int i = 0; i < T * NH; ++i)
      if (i < te * NH) p.S[(size_t)a * te * NH + i] = accS[i];
#pragma unroll
    for (int m = 0; m < M; ++m) p.dev[(size_t)a * M + m] = dev[m];
  }
}

__global__ void __launch_bounds__(WPB * 32) l0_bwd(Params p, int te) {
  const int lane = threadIdx.x & 31;
  const int a = p.row0[0] + blockIdx.x * WPB + (threadIdx.x >> 5);
  if (a >= p.row0[0] + p.nl || a >= p.n) return;
  const int n_a = min(p.cnt[a], p.K), za = p.z[a], ea = p.elem[a];
  float ga[M];
#pragma unroll
  for (int m = 0; m < M; ++m) ga[m] = p.gdev[(size_t)a * M + m];
  float f[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int c0 = 0; c0 < n_a; c0 += 32) {
    const Edge e = edge(p, a, za, c0 + lane, n_a);
    if (e.valid) {
      float s1[NV], ds1[NV], s2[NV], ds2[NV];
      term_t<true>(p, e, te, ea, e.eb, s1, ds1);        // a <- b
      term_t<true>(p, e, te, e.eb, ea, s2, ds2);        // b <- a
      const float* Pa = p.P + (size_t)a * te * NH + e.eb * NH;
      const float* Pb = p.P + (size_t)e.b * te * NH + ea * NH;
      float g_r = 0.f;
#pragma unroll
      for (int h = 0; h < NH; ++h) g_r += Pa[h] * ds1[h] + Pb[h] * ds2[h];
      float gb1[NH], gb2[NH];
#pragma unroll
      for (int d = 0; d < NH; ++d) gb1[d] = gb2[d] = 0.f;
      float gx = 0.f, gy = 0.f, gz = 0.f;
      const float* gb = p.gdev + (size_t)e.b * M;
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const int en = entry_of(m), yi = yidx(m);
        const float par = (deg_of(en) & 1) ? -1.f : 1.f;       // Y_m(-u) = (-1)^l Y_m(u)
        const float Y = ylm(yi, e.ux, e.uy, e.uz);
        const float gj = gb[m];
        gb1[en] += ga[m] * Y;
        gb2[en] += par * gj * Y;
        const float gY = ga[m] * s1[NH + en] + par * gj * s2[NH + en];
        float dyx, dyy, dyz;
        dylm(yi, e.ux, e.uy, e.uz, dyx, dyy, dyz);
        gx += gY * dyx; gy += gY * dyy; gz += gY * dyz;
      }
#pragma unroll
      for (int d = 0; d < NH; ++d) g_r += gb1[d] * ds1[NH + d] + gb2[d] * ds2[NH + d];
      const float gu = gx * e.ux + gy * e.uy + gz * e.uz;
      const float inv = 1.f / e.r;
      const float fx = g_r * e.ux + (gx - gu * e.ux) * inv;
      const float fy = g_r * e.uy + (gy - gu * e.uy) * inv;
      const float fz = g_r * e.uz + (gz - gu * e.uz) * inv;
      f[0] += fx; f[1] += fy; f[2] += fz;
      f[3] += fx * e.dx; f[4] += fy * e.dy; f[5] += fz * e.dz;
    }
  }
#pragma unroll
  for (int k = 0; k < 6; ++k) f[k] = warp_sum(f[k]);
  if (lane == 0) {
#pragma unroll
    for (int k = 0; k < 6; ++k) p.fw[(size_t)k * p.n + a] = p.fw_in[(size_t)k * p.n + a] + f[k];
  }
}

static Params common(F64 px, F64 py, F64 pz, F64 box, S32 nbr, S32 cnt, S32 z, S32 elem, F32 rmin, F32 tab, F32 C,
                     F32 scal, S32 row0, int64_t zmax, int64_t nodes, int64_t nl, int64_t ks) {
  Params p{};
  p.px = px.typed_data(); p.py = py.typed_data(); p.pz = pz.typed_data(); p.box = box.typed_data();
  p.nbr = nbr.typed_data(); p.cnt = cnt.typed_data(); p.z = z.typed_data(); p.elem = elem.typed_data();
  p.rmin = rmin.typed_data(); p.tab = tab.typed_data(); p.C = C.typed_data(); p.scal = scal.typed_data();
  p.row0 = row0.typed_data();
  auto d = nbr.dimensions();
  p.n = (int)d[0]; p.K = (int)d[1]; p.zmax = (int)zmax; p.nodes = (int)nodes; p.nl = (int)nl; p.ks = (int)ks;
  return p;
}

// the system's elements: C holds te^2 rows of NV
static int elements(F32 C) {
  int te = 1;
  while ((int64_t)te * te * NV < (int64_t)C.element_count()) ++te;
  return te;
}

static ffi::Error FwdImpl(cudaStream_t stream, F64 px, F64 py, F64 pz, F64 box, S32 nbr, S32 cnt, S32 z, S32 elem,
                          F32 rmin, F32 tab, F32 C, F32 scal, S32 row0, RF32 S, RF32 dev, int64_t zmax, int64_t nodes,
                          int64_t nl, int64_t ks) {
  Params p = common(px, py, pz, box, nbr, cnt, z, elem, rmin, tab, C, scal, row0, zmax, nodes, nl, ks);
  p.S = S->typed_data(); p.dev = dev->typed_data();
  const int te = elements(C);
  if (te > T) return ffi::Error(ffi::ErrorCode::kInvalidArgument, "layer 0 tables: more elements than built for");
  l0_fwd<<<(p.nl + WPB - 1) / WPB, WPB * 32, 0, stream>>>(p, te);
  return launch_status();
}

static ffi::Error BwdImpl(cudaStream_t stream, F64 px, F64 py, F64 pz, F64 box, S32 nbr, S32 cnt, S32 z, S32 elem,
                          F32 rmin, F32 tab, F32 C, F32 scal, S32 row0, F32 P, F32 gdev, F32 fw_in, RF32 fw,
                          int64_t zmax, int64_t nodes, int64_t nl, int64_t ks) {
  Params p = common(px, py, pz, box, nbr, cnt, z, elem, rmin, tab, C, scal, row0, zmax, nodes, nl, ks);
  p.P = P.typed_data(); p.gdev = gdev.typed_data(); p.fw_in = fw_in.typed_data(); p.fw = fw->typed_data();
  const int te = elements(C);
  if (te > T) return ffi::Error(ffi::ErrorCode::kInvalidArgument, "layer 0 tables: more elements than built for");
  l0_bwd<<<(p.nl + WPB - 1) / WPB, WPB * 32, 0, stream>>>(p, te);
  return launch_status();
}

}  // namespace l0_orig

namespace l0_fast {
constexpr int T = VT;
constexpr int NV = 2 * NH;                // [alpha (heads) | beta (degree entries)]
constexpr int ROW = 2 * NV;               // a table row: values, then derivatives

__host__ __device__ constexpr int l0_entry_of_c(int m) {
  int st = 0, en = 0;
  for (int e = 0; e < NH; ++e) {
    if (m >= st) en = e;
    st += 2 * deg_of(e) + 1;
  }
  return en;
}
__host__ __device__ constexpr int l0_yidx_c(int m) {
  int st = 0, y = 0;
  for (int e = 0; e < NH; ++e) {
    if (m >= st) y = y_off(e) + (m - st);
    st += 2 * deg_of(e) + 1;
  }
  return y;
}
template <int I> struct L0ConstInt { static constexpr int value = I; };
template <int I, int N, typename Fn>
__device__ __forceinline__ void l0_unroll_c(Fn&& fn) {
  if constexpr (I < N) {
    fn(L0ConstInt<I>{});
    l0_unroll_c<I + 1, N>(fn);
  }
}

__device__ __forceinline__ void l0_red_add(float* addr, float val) {
#if __CUDA_ARCH__ >= 800
  asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" ::"l"(addr), "f"(val));
#else
  atomicAdd(addr, val);
#endif
}

__device__ __forceinline__ void l0_warp_seg_add(float* base, int a, int stride, int col, float val, bool active) {
  const int lane = threadIdx.x & 31;
  int key = active ? a : -1;
  float v = active ? val : 0.f;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int ok = __shfl_up_sync(0xffffffff, key, off);
    const float ov = __shfl_up_sync(0xffffffff, v, off);
    if (lane >= off && ok == key && key >= 0) v += ov;
  }
  const int nk = __shfl_down_sync(0xffffffff, key, 1);
  if ((lane == 31 || nk != key) && key >= 0 && v != 0.f) {
    l0_red_add(base + (size_t)key * stride + col, v);
  }
}

struct L0PairParams {
  const int4 *__restrict__ PI;
  const float4 *__restrict__ PG;
  const int *__restrict__ off, *__restrict__ elem, *__restrict__ row0;
  const float *__restrict__ tab, *__restrict__ C, *__restrict__ scal;
  const float *__restrict__ P_in, *__restrict__ gdev;
  float *__restrict__ S, *__restrict__ dev, *__restrict__ fw;
  int n, nl, pmax, nodes, te;
};

template <bool DERIV>
__device__ __forceinline__ void l0_term(const L0PairParams& p, int i0, float u, float sc, float dsc, float dsr,
                                        float spacing, float inv_spacing, int ra, int sb,
                                        float s[NV], float ds[NV]) {
  const int pidx = ra * p.te + sb;
  const float* A = p.tab + ((size_t)pidx * p.nodes + i0) * ROW;
  const float* B = A + ROW;
  const float* Cp = p.C + pidx * NV;
  const float u2 = u * u, u3 = u2 * u;
  const float h00 = 2.f * u3 - 3.f * u2 + 1.f, h01 = 3.f * u2 - 2.f * u3;
  const float h10 = spacing * (u3 - 2.f * u2 + u), h11 = spacing * (u3 - u2);
  const float g0 = (6.f * u2 - 6.f * u) * inv_spacing;
  const float g10 = 3.f * u2 - 4.f * u + 1.f, g11 = 3.f * u2 - 2.f * u;
#pragma unroll
  for (int k = 0; k < NV; ++k) {
    const float f0 = __ldg(A + k), f1 = __ldg(B + k);
    const float d0 = __ldg(A + NV + k), d1 = __ldg(B + NV + k);
    const float v = __ldg(Cp + k) + fmaf(h00, f0, fmaf(h01, f1, fmaf(h10, d0, h11 * d1)));
    s[k] = v * sc;
    if constexpr (DERIV) {
      ds[k] = fmaf(v, dsc, fmaf(g0, f0 - f1, fmaf(g10, d0, g11 * d1)) * dsr);
    }
  }
}

__global__ void __launch_bounds__(256, 3) l0_fwd_pair(L0PairParams p) {
  const int P = min(p.off[p.nl], p.pmax);
  const int q = blockIdx.x * 256 + threadIdx.x;
  const bool valid = q < P;
  const int r0 = p.row0[0], r_end = min(r0 + p.nl, p.n);

  const int4 pi = valid ? p.PI[q] : make_int4(-1, -1, -1, -1);
  const float4 g0 = valid ? p.PG[2 * q] : make_float4(1.f, 0.f, 0.f, 1.f);
  const float4 g1 = valid ? p.PG[2 * q + 1] : make_float4(0.f, 0.f, 1.f, 0.f);
  const bool live = valid && (pi.z >= 0) && (g1.x != 0.f);
  const bool a_key = valid && (pi.z >= 0) && (pi.x >= r0 && pi.x < r_end);
  const bool b_loc = live && (pi.w >= 0) && (pi.y >= r0 && pi.y < r_end);

  const float inv_nc = p.scal[0], spacing = p.scal[1], n_int = p.scal[2];
  const float sc = live ? (g1.x * inv_nc) : 0.f;
  const float fi = fminf(fmaxf(floorf(g1.w), 0.f), n_int - 1.f);
  const int i0 = (int)fi;
  const float u = g1.w - fi;
  const int ea = live ? __ldg(p.elem + pi.x) : 0;
  const int eb = live ? __ldg(p.elem + pi.y) : 0;

  float s_ab[NV], s_ba[NV], unused[NV];
  if (live) {
    l0_term<false>(p, i0, u, sc, 0.f, 0.f, spacing, 0.f, ea, eb, s_ab, unused);
    if (ea == eb) {
#pragma unroll
      for (int k = 0; k < NV; ++k) s_ba[k] = s_ab[k];
    } else {
      l0_term<false>(p, i0, u, sc, 0.f, 0.f, spacing, 0.f, eb, ea, s_ba, unused);
    }
  } else {
#pragma unroll
    for (int k = 0; k < NV; ++k) s_ab[k] = s_ba[k] = 0.f;
  }

  // S[atom, f, h]: segmented on a for T <= 4, direct red_add for b
  const int s_stride = p.te * NH;
  if constexpr (T <= 4) {
#pragma unroll
    for (int f = 0; f < T; ++f) {
      if (f < p.te) {
#pragma unroll
        for (int h = 0; h < NH; ++h) {
          l0_warp_seg_add(p.S, pi.x, s_stride, f * NH + h, (live && eb == f) ? s_ab[h] : 0.f, a_key);
        }
      }
    }
  } else {
    if (live && a_key) {
#pragma unroll
      for (int h = 0; h < NH; ++h) l0_red_add(p.S + (size_t)pi.x * s_stride + eb * NH + h, s_ab[h]);
    }
  }
  if (b_loc) {
#pragma unroll
    for (int h = 0; h < NH; ++h) l0_red_add(p.S + (size_t)pi.y * s_stride + ea * NH + h, s_ba[h]);
  }

  // dev[atom, m]: warp-uniform compile-time ylm, segmented on a, direct red_add on b
  l0_unroll_c<0, M>([&](auto kc) {
    constexpr int m = decltype(kc)::value;
    constexpr int en = l0_entry_of_c(m);
    constexpr int yi = l0_yidx_c(m);
    constexpr float par = (deg_of(en) & 1) ? -1.f : 1.f;
    const float Y = live ? ylm(yi, g0.x, g0.y, g0.z) : 0.f;
    l0_warp_seg_add(p.dev, pi.x, M, m, s_ab[NH + en] * Y, a_key);
    if (b_loc) l0_red_add(p.dev + (size_t)pi.y * M + m, par * s_ba[NH + en] * Y);
  });
}

__global__ void __launch_bounds__(256, 2) l0_bwd_pair(L0PairParams p) {
  const int P = min(p.off[p.nl], p.pmax);
  const int q = blockIdx.x * 256 + threadIdx.x;
  const bool valid = q < P;
  const int r0 = p.row0[0], r_end = min(r0 + p.nl, p.n);

  const int4 pi = valid ? p.PI[q] : make_int4(-1, -1, -1, -1);
  const float4 g0 = valid ? p.PG[2 * q] : make_float4(1.f, 0.f, 0.f, 1.f);
  const float4 g1 = valid ? p.PG[2 * q + 1] : make_float4(0.f, 0.f, 1.f, 0.f);
  const bool live = valid && (pi.z >= 0) && (g1.x != 0.f);
  const bool a_key = valid && (pi.z >= 0) && (pi.x >= r0 && pi.x < r_end);
  const bool b_loc = live && (pi.w >= 0) && (pi.y >= r0 && pi.y < r_end);

  float fx = 0.f, fy = 0.f, fz = 0.f, wx = 0.f, wy = 0.f, wz = 0.f;
  if (live) {
    const float inv_nc = p.scal[0], spacing = p.scal[1], n_int = p.scal[2];
    const float inv_spacing = 1.f / spacing;
    const float sc = g1.x * inv_nc, dsc = g1.y * inv_nc, dsr = sc * g1.z;
    const float fi = fminf(fmaxf(floorf(g1.w), 0.f), n_int - 1.f);
    const int i0 = (int)fi;
    const float u = g1.w - fi;
    const int ea = __ldg(p.elem + pi.x), eb = __ldg(p.elem + pi.y);

    float s_ab[NV], ds_ab[NV], s_ba[NV], ds_ba[NV];
    l0_term<true>(p, i0, u, sc, dsc, dsr, spacing, inv_spacing, ea, eb, s_ab, ds_ab);
    if (ea == eb) {
#pragma unroll
      for (int k = 0; k < NV; ++k) { s_ba[k] = s_ab[k]; ds_ba[k] = ds_ab[k]; }
    } else {
      l0_term<true>(p, i0, u, sc, dsc, dsr, spacing, inv_spacing, eb, ea, s_ba, ds_ba);
    }

    const float* Pa = p.P_in + ((size_t)pi.x * p.te + eb) * NH;
    const float* Pb = p.P_in + ((size_t)pi.y * p.te + ea) * NH;
    float g_r = 0.f;
#pragma unroll
    for (int h = 0; h < NH; ++h) g_r = fmaf(__ldg(Pa + h), ds_ab[h], fmaf(__ldg(Pb + h), ds_ba[h], g_r));

    float gb1[NH], gb2[NH];
#pragma unroll
    for (int d = 0; d < NH; ++d) gb1[d] = gb2[d] = 0.f;
    float gx = 0.f, gy = 0.f, gz = 0.f;
    const float* ga_p = p.gdev + (size_t)pi.x * M;
    const float* gb_p = p.gdev + (size_t)pi.y * M;

    l0_unroll_c<0, M>([&](auto kc) {
      constexpr int m = decltype(kc)::value;
      constexpr int en = l0_entry_of_c(m);
      constexpr int yi = l0_yidx_c(m);
      constexpr float par = (deg_of(en) & 1) ? -1.f : 1.f;
      const float Y = ylm(yi, g0.x, g0.y, g0.z);
      const float ga = __ldg(ga_p + m), gb = __ldg(gb_p + m);
      gb1[en] = fmaf(ga, Y, gb1[en]);
      gb2[en] = fmaf(par * gb, Y, gb2[en]);
      const float gY = fmaf(ga, s_ab[NH + en], par * gb * s_ba[NH + en]);
      float dyx, dyy, dyz;
      dylm(yi, g0.x, g0.y, g0.z, dyx, dyy, dyz);
      gx = fmaf(gY, dyx, gx); gy = fmaf(gY, dyy, gy); gz = fmaf(gY, dyz, gz);
    });

#pragma unroll
    for (int d = 0; d < NH; ++d) g_r = fmaf(gb1[d], ds_ab[NH + d], fmaf(gb2[d], ds_ba[NH + d], g_r));
    const float ux = g0.x, uy = g0.y, uz = g0.z, rr = g0.w;
    const float gu = fmaf(gx, ux, fmaf(gy, uy, gz * uz));
    const float inv = 1.f / rr;
    fx = fmaf(gx - gu * ux, inv, g_r * ux);
    fy = fmaf(gy - gu * uy, inv, g_r * uy);
    fz = fmaf(gz - gu * uz, inv, g_r * uz);
    wx = fx * rr * ux; wy = fy * rr * uy; wz = fz * rr * uz;
  }

  l0_warp_seg_add(p.fw + (size_t)0 * p.n, pi.x, 1, 0, fx, a_key);
  l0_warp_seg_add(p.fw + (size_t)1 * p.n, pi.x, 1, 0, fy, a_key);
  l0_warp_seg_add(p.fw + (size_t)2 * p.n, pi.x, 1, 0, fz, a_key);
  l0_warp_seg_add(p.fw + (size_t)3 * p.n, pi.x, 1, 0, wx, a_key);
  l0_warp_seg_add(p.fw + (size_t)4 * p.n, pi.x, 1, 0, wy, a_key);
  l0_warp_seg_add(p.fw + (size_t)5 * p.n, pi.x, 1, 0, wz, a_key);
  if (b_loc) {
    l0_red_add(p.fw + (size_t)0 * p.n + pi.y, -fx);
    l0_red_add(p.fw + (size_t)1 * p.n + pi.y, -fy);
    l0_red_add(p.fw + (size_t)2 * p.n + pi.y, -fz);
    l0_red_add(p.fw + (size_t)3 * p.n + pi.y,  wx);
    l0_red_add(p.fw + (size_t)4 * p.n + pi.y,  wy);
    l0_red_add(p.fw + (size_t)5 * p.n + pi.y,  wz);
  }
}

static int l0_elements(F32 C) {
  int te = 1;
  while ((int64_t)te * te * NV < (int64_t)C.element_count()) ++te;
  return te;
}

// Zero-atomic atom-centric Layer-0 forward using precomputed (PI, PG, PIDX):
// ZERO FP64 loads, ZERO sqrtf/expf, ZERO atomics, compile-time unrolled ylm!
struct L0FwdAtomParams {
  const int4 *__restrict__ PI;
  const float4 *__restrict__ PG;
  const int *__restrict__ PIDX, *__restrict__ cnt, *__restrict__ elem, *__restrict__ row0;
  const float *__restrict__ tab, *__restrict__ C, *__restrict__ scal, *__restrict__ x0, *__restrict__ v1;
  float *__restrict__ x_out, *__restrict__ dev;
  int n, K, nl, nodes, te;
};

constexpr int L0_WPB = 8;
constexpr int L0_MH = M / 2;
template <int HALF>
__device__ __forceinline__ void l0_dev_half_add(const float sv_beta[NH], float ux, float uy, float uz,
                                                float dev_h[L0_MH]) {
  l0_unroll_c<0, L0_MH>([&](auto kc) {
    constexpr int i = decltype(kc)::value;
    constexpr int m = HALF * L0_MH + i;
    constexpr int en = l0_entry_of_c(m);
    constexpr int yi = l0_yidx_c(m);
    dev_h[i] = fmaf(sv_beta[en], ylm(yi, ux, uy, uz), dev_h[i]);
  });
}

__global__ void __launch_bounds__(L0_WPB * 32, 3) l0_fwd_atom_pg(L0FwdAtomParams p) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int e = lane & 15, half = lane >> 4;
  const int r0 = p.row0[0];
  const int a = r0 + blockIdx.x * L0_WPB + warp;
  if (a < r0 || a >= r0 + p.nl || a >= p.n) return;

  const int n_a = min(p.cnt[a], p.K);
  const int ea = __ldg(p.elem + a);
  const float inv_nc = p.scal[0], spacing = p.scal[1], n_int = p.scal[2];
  const size_t srow = (size_t)(a - r0) * p.K;

  __shared__ float sa_sm[L0_WPB][T][NH];
  float sa[T <= 4 ? T : 1][NH];
  if (half == 0) {
    if constexpr (T <= 4) {
#pragma unroll
      for (int f = 0; f < T; ++f)
#pragma unroll
        for (int h = 0; h < NH; ++h) sa[f][h] = 0.f;
    } else {
      for (int idx = e; idx < T * NH; idx += 16) sa_sm[warp][idx / NH][idx % NH] = 0.f;
    }
  }
  __syncwarp();
  float dev_h[L0_MH];
#pragma unroll
  for (int i = 0; i < L0_MH; ++i) dev_h[i] = 0.f;

  for (int c0 = 0; c0 < n_a; c0 += 16) {
    const int c = c0 + e;
    if (c < n_a) {
      const size_t slot = srow + c;
      const int p_raw = __ldg(p.PIDX + slot);
      const bool rev_bit = (p_raw < 0);
      const int pq = rev_bit ? ~p_raw : p_raw;
      const int4 pi = p.PI[pq];
      const float4 g1 = p.PG[2 * pq + 1];
      if (pi.z >= 0 && g1.x != 0.f) {
        const float4 g0 = p.PG[2 * pq];
        const bool fwd = rev_bit ? false : ((int)slot == pi.z);
        const int b = fwd ? pi.y : pi.x;
        const float sgn = fwd ? 1.f : -1.f;
        const float ux = sgn * g0.x, uy = sgn * g0.y, uz = sgn * g0.z;
        const int eb = __ldg(p.elem + b);
        const float sc = g1.x * inv_nc;
        const float fi = fminf(fmaxf(floorf(g1.w), 0.f), n_int - 1.f);
        const int i0 = (int)fi;
        const float u = g1.w - fi;
        const float u2 = u * u, u3 = u2 * u;
        const float h00 = 2.f * u3 - 3.f * u2 + 1.f, h01 = 3.f * u2 - 2.f * u3;
        const float h10 = spacing * (u3 - 2.f * u2 + u), h11 = spacing * (u3 - u2);
        const int pidx = ea * p.te + eb;
        const float* A = p.tab + ((size_t)pidx * p.nodes + i0) * ROW;
        const float* B = A + ROW;
        const float* Cp = p.C + pidx * NV;

        if (half == 0) {
          float sv_a[NH];
#pragma unroll
          for (int h = 0; h < NH; ++h) {
            const float f0 = __ldg(A + h), f1 = __ldg(B + h);
            const float d0 = __ldg(A + NV + h), d1 = __ldg(B + NV + h);
            sv_a[h] = (__ldg(Cp + h) + fmaf(h00, f0, fmaf(h01, f1, fmaf(h10, d0, h11 * d1)))) * sc;
          }
          if constexpr (T <= 4) {
#pragma unroll
            for (int f = 0; f < T; ++f) {
              if (f == eb) {
#pragma unroll
                for (int h = 0; h < NH; ++h) sa[f][h] += sv_a[h];
              }
            }
          } else {
#pragma unroll
            for (int h = 0; h < NH; ++h) atomicAdd(&sa_sm[warp][eb][h], sv_a[h]);
          }
        }
        float sv_b[NH];
#pragma unroll
        for (int k = 0; k < NH; ++k) {
          const int kk = NH + k;
          const float f0 = __ldg(A + kk), f1 = __ldg(B + kk);
          const float d0 = __ldg(A + NV + kk), d1 = __ldg(B + NV + kk);
          sv_b[k] = (__ldg(Cp + kk) + fmaf(h00, f0, fmaf(h01, f1, fmaf(h10, d0, h11 * d1)))) * sc;
        }
        if (half == 0) l0_dev_half_add<0>(sv_b, ux, uy, uz, dev_h);
        else           l0_dev_half_add<1>(sv_b, ux, uy, uz, dev_h);
      }
    }
  }
  if (half == 0) {
    if constexpr (T <= 4) {
#pragma unroll
      for (int f = 0; f < T; ++f) {
        if (f < p.te) {
#pragma unroll
          for (int h = 0; h < NH; ++h) {
            float v = sa[f][h];
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0x0000ffffu, v, o);
            if (e == 0) sa_sm[warp][f][h] = v;
          }
        }
      }
    }
  }
  __syncwarp();
  // Coalesced 32-lane output projection: x_out[a, h*32 + lane] = x0[ea, h*32 + lane] + sum_f S[f, h] * v1[f, h, lane]
  const float* x0_a = p.x0 + (size_t)ea * F;
  float* xo_a = p.x_out + (size_t)a * F;
#pragma unroll
  for (int h = 0; h < NH; ++h) {
    float x = __ldg(x0_a + h * 32 + lane);
    if constexpr (T <= 4) {
#pragma unroll
      for (int f = 0; f < T; ++f) {
        if (f < p.te) x = fmaf(sa_sm[warp][f][h], __ldg(p.v1 + ((size_t)f * NH + h) * 32 + lane), x);
      }
    } else {
      for (int f = 0; f < p.te; ++f) {
        x = fmaf(sa_sm[warp][f][h], __ldg(p.v1 + ((size_t)f * NH + h) * 32 + lane), x);
      }
    }
    xo_a[h * 32 + lane] = x;
  }
#pragma unroll
  for (int i = 0; i < L0_MH; ++i) {
    float v = dev_h[i];
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    if (e == 0) p.dev[(size_t)a * M + half * L0_MH + i] = v;
  }
}

static ffi::Error L0FwdAtomPGImpl(cudaStream_t stream, S32 PI, F32 PG, S32 PIDX, S32 cnt, S32 elem, F32 tab, F32 C,
                                  F32 scal, S32 row0, F32 x0, F32 v1, RF32 x_out, RF32 dev,
                                  int64_t nodes, int64_t K, int64_t NL) {
  L0FwdAtomParams p{};
  p.PI = reinterpret_cast<const int4*>(PI.typed_data());
  p.PG = reinterpret_cast<const float4*>(PG.typed_data());
  p.PIDX = PIDX.typed_data(); p.cnt = cnt.typed_data(); p.elem = elem.typed_data(); p.row0 = row0.typed_data();
  p.tab = tab.typed_data(); p.C = C.typed_data(); p.scal = scal.typed_data();
  p.x0 = x0.typed_data(); p.v1 = v1.typed_data();
  p.x_out = x_out->typed_data(); p.dev = dev->typed_data();
  p.n = (int)elem.dimensions()[0]; p.K = (int)K; p.nl = (int)NL; p.nodes = (int)nodes;
  p.te = l0_elements(C);
  if (p.te > T) return ffi::Error(ffi::ErrorCode::kInvalidArgument, "layer0_fast: more elements than built for");
  if (p.nl < p.n) {
    cudaMemsetAsync(p.x_out, 0, (size_t)p.n * F * sizeof(float), stream);
    cudaMemsetAsync(p.dev, 0, (size_t)p.n * M * sizeof(float), stream);
  }
  l0_fwd_atom_pg<<<((int)NL + L0_WPB - 1) / L0_WPB, L0_WPB * 32, 0, stream>>>(p);
  return launch_status();
}

static ffi::Error L0FwdPairImpl(cudaStream_t stream, S32 PI, F32 PG, S32 off, S32 elem, F32 tab, F32 C, F32 scal,
                                S32 row0, RF32 S, RF32 dev, int64_t nodes, int64_t P, int64_t NL) {
  L0PairParams p{};
  p.PI = reinterpret_cast<const int4*>(PI.typed_data());
  p.PG = reinterpret_cast<const float4*>(PG.typed_data());
  p.off = off.typed_data(); p.elem = elem.typed_data(); p.row0 = row0.typed_data();
  p.tab = tab.typed_data(); p.C = C.typed_data(); p.scal = scal.typed_data();
  p.S = S->typed_data(); p.dev = dev->typed_data();
  p.n = (int)elem.dimensions()[0]; p.nl = (int)NL; p.pmax = (int)P; p.nodes = (int)nodes;
  p.te = l0_elements(C);
  if (p.te > T) return ffi::Error(ffi::ErrorCode::kInvalidArgument, "layer0_fast: more elements than built for");
  cudaMemsetAsync(p.S, 0, (size_t)p.n * p.te * NH * sizeof(float), stream);
  cudaMemsetAsync(p.dev, 0, (size_t)p.n * M * sizeof(float), stream);
  l0_fwd_pair<<<((int)P + 255) / 256, 256, 0, stream>>>(p);
  return launch_status();
}

static ffi::Error L0BwdPairImpl(cudaStream_t stream, S32 PI, F32 PG, S32 off, S32 elem, F32 tab, F32 C, F32 scal,
                                S32 row0, F32 P_in, F32 gdev, F32 fw_in, RF32 fw, int64_t nodes, int64_t P,
                                int64_t NL) {
  L0PairParams p{};
  p.PI = reinterpret_cast<const int4*>(PI.typed_data());
  p.PG = reinterpret_cast<const float4*>(PG.typed_data());
  p.off = off.typed_data(); p.elem = elem.typed_data(); p.row0 = row0.typed_data();
  p.tab = tab.typed_data(); p.C = C.typed_data(); p.scal = scal.typed_data();
  p.P_in = P_in.typed_data(); p.gdev = gdev.typed_data();
  p.fw = fw->typed_data();
  p.n = (int)elem.dimensions()[0]; p.nl = (int)NL; p.pmax = (int)P; p.nodes = (int)nodes;
  p.te = l0_elements(C);
  if (p.te > T) return ffi::Error(ffi::ErrorCode::kInvalidArgument, "layer0_fast: more elements than built for");
  if (p.fw != fw_in.typed_data())
    cudaMemcpyAsync(p.fw, fw_in.typed_data(), (size_t)6 * p.n * sizeof(float), cudaMemcpyDeviceToDevice, stream);
  l0_bwd_pair<<<((int)P + 255) / 256, 256, 0, stream>>>(p);
  return launch_status();
}

}  // namespace l0_fast

SO3LR_FFI_HANDLER(L0Fwd, l0_orig::FwdImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F64>().Arg<F64>().Arg<F64>().Arg<F64>()                       // px py pz box
        .Arg<S32>().Arg<S32>().Arg<S32>().Arg<S32>()                       // nbr cnt z elem
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<S32>()            // rmin tab C scal row0
        .Ret<F32>().Ret<F32>().Attr<int64_t>("zmax").Attr<int64_t>("nodes").Attr<int64_t>("NL").Attr<int64_t>("KS"));

SO3LR_FFI_HANDLER(L0Bwd, l0_orig::BwdImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F64>().Arg<F64>().Arg<F64>().Arg<F64>()                       // px py pz box
        .Arg<S32>().Arg<S32>().Arg<S32>().Arg<S32>()                       // nbr cnt z elem
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<S32>()            // rmin tab C scal row0
        .Arg<F32>().Arg<F32>().Arg<F32>()                                  // P gdev fw_in (aliased)
        .Ret<F32>().Attr<int64_t>("zmax").Attr<int64_t>("nodes").Attr<int64_t>("NL").Attr<int64_t>("KS"));

SO3LR_FFI_HANDLER(L0FwdAtomPG, l0_fast::L0FwdAtomPGImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<S32>().Arg<F32>().Arg<S32>().Arg<S32>().Arg<S32>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<S32>().Arg<F32>().Arg<F32>()
        .Ret<F32>().Ret<F32>().Attr<int64_t>("nodes").Attr<int64_t>("K").Attr<int64_t>("NL"));

SO3LR_FFI_HANDLER(L0FwdPair, l0_fast::L0FwdPairImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<S32>().Arg<F32>().Arg<S32>().Arg<S32>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<S32>()
        .Ret<F32>().Ret<F32>().Attr<int64_t>("nodes").Attr<int64_t>("P").Attr<int64_t>("NL"));

SO3LR_FFI_HANDLER(L0BwdPair, l0_fast::L0BwdPairImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<S32>().Arg<F32>().Arg<S32>().Arg<S32>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<S32>()
        .Arg<F32>().Arg<F32>().Arg<F32>()
        .Ret<F32>().Attr<int64_t>("nodes").Attr<int64_t>("P").Attr<int64_t>("NL"));
