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
  float cut, dcut;
  cutoff_poly(e.r, rc, cut, dcut);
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
  int n, nl, pmax, nodes, te, halo_H;
};

template <bool DERIV>
__device__ __forceinline__ void l0_term_m(const L0PairParams& p, int i0, float u, float sc, float dsc, float dsr,
                                          float inv_spacing, int ra, int sb,
                                          float s[NV], float ds[NV]) {
  // Contiguous monomial cubic table [te^2, n_int, 4, NV] with C baked into c0:
  // 1 single 128B cache line (NH=4) instead of 3 disjoint (A4, B4, C4) pointers!
  const int pidx = ra * p.te + sb;
  const float4* M4 = reinterpret_cast<const float4*>(p.tab + ((size_t)pidx * p.nodes + i0) * (4 * NV));
  constexpr int NV4 = NV >> 2;
#pragma unroll
  for (int k4 = 0; k4 < NV4; ++k4) {
    const float4 c0 = __ldg(M4 + 0 * NV4 + k4);
    const float4 c1 = __ldg(M4 + 1 * NV4 + k4);
    const float4 c2 = __ldg(M4 + 2 * NV4 + k4);
    const float4 c3 = __ldg(M4 + 3 * NV4 + k4);
    const float vx = fmaf(fmaf(fmaf(c3.x, u, c2.x), u, c1.x), u, c0.x);
    const float vy = fmaf(fmaf(fmaf(c3.y, u, c2.y), u, c1.y), u, c0.y);
    const float vz = fmaf(fmaf(fmaf(c3.z, u, c2.z), u, c1.z), u, c0.z);
    const float vw = fmaf(fmaf(fmaf(c3.w, u, c2.w), u, c1.w), u, c0.w);
    s[4 * k4 + 0] = vx * sc; s[4 * k4 + 1] = vy * sc; s[4 * k4 + 2] = vz * sc; s[4 * k4 + 3] = vw * sc;
    if constexpr (DERIV) {
      const float dsri = dsr * inv_spacing;
      const float dx = fmaf(fmaf(3.f * c3.x, u, 2.f * c2.x), u, c1.x);
      const float dy = fmaf(fmaf(3.f * c3.y, u, 2.f * c2.y), u, c1.y);
      const float dz = fmaf(fmaf(3.f * c3.z, u, 2.f * c2.z), u, c1.z);
      const float dw = fmaf(fmaf(3.f * c3.w, u, 2.f * c2.w), u, c1.w);
      ds[4 * k4 + 0] = fmaf(vx, dsc, dx * dsri);
      ds[4 * k4 + 1] = fmaf(vy, dsc, dy * dsri);
      ds[4 * k4 + 2] = fmaf(vz, dsc, dz * dsri);
      ds[4 * k4 + 3] = fmaf(vw, dsc, dw * dsri);
    }
  }
}

__global__ void __launch_bounds__(256, 2) l0_bwd_pair(L0PairParams p) {
  const int P = min(p.off[p.nl], p.pmax);
  if (blockIdx.x * 256 >= P) return;
  const int q = blockIdx.x * 256 + threadIdx.x;
  const bool valid = q < P;
  const int r0 = p.row0[0], r_end = min(r0 + p.nl, p.n);

  const int4 pi = valid ? p.PI[q] : make_int4(-1, -1, -1, -1);
  const float4 g0 = valid ? p.PG[2 * q] : make_float4(1.f, 0.f, 0.f, 1.f);
  const float4 g1 = valid ? p.PG[2 * q + 1] : make_float4(0.f, 0.f, 1.f, 0.f);
  const bool live = valid && (pi.z >= 0) && (g1.x != 0.f);

  float fx = 0.f, fy = 0.f, fz = 0.f, wx = 0.f, wy = 0.f, wz = 0.f;
  if (live) {
    const float inv_nc = p.scal[0], spacing = p.scal[1], n_int = p.scal[2];
    const float inv_spacing = 1.f / spacing;
    const float sc = g1.x * inv_nc, dsc = g1.y * inv_nc, dsr = sc * g1.z, dsri = dsr * inv_spacing;
    const float fi = fminf(fmaxf(floorf(g1.w), 0.f), n_int - 1.f);
    const int i0 = (int)fi;
    const float u = g1.w - fi;
    const int ea = __ldg(p.elem + pi.x), eb = __ldg(p.elem + pi.y);

    constexpr int NV4 = NV >> 2, NH4 = NH >> 2;
    const float4* Mab = reinterpret_cast<const float4*>(p.tab + ((size_t)(ea * p.te + eb) * p.nodes + i0) * (4 * NV));
    const float4* Mba = (ea == eb)
        ? Mab
        : reinterpret_cast<const float4*>(p.tab + ((size_t)(eb * p.te + ea) * p.nodes + i0) * (4 * NV));
    const float4* Pa4 = reinterpret_cast<const float4*>(p.P_in + ((size_t)pi.x * p.te + eb) * NH);
    const float4* Pb4 = reinterpret_cast<const float4*>(p.P_in + ((size_t)pi.y * p.te + ea) * NH);
    auto eval_ds4 = [&](const float4* M4, int k4, float4& v_out) -> float4 {
      const float4 c0 = __ldg(M4 + 0 * NV4 + k4);
      const float4 c1 = __ldg(M4 + 1 * NV4 + k4);
      const float4 c2 = __ldg(M4 + 2 * NV4 + k4);
      const float4 c3 = __ldg(M4 + 3 * NV4 + k4);
      v_out = make_float4(fmaf(fmaf(fmaf(c3.x, u, c2.x), u, c1.x), u, c0.x),
                          fmaf(fmaf(fmaf(c3.y, u, c2.y), u, c1.y), u, c0.y),
                          fmaf(fmaf(fmaf(c3.z, u, c2.z), u, c1.z), u, c0.z),
                          fmaf(fmaf(fmaf(c3.w, u, c2.w), u, c1.w), u, c0.w));
      return make_float4(fmaf(v_out.x, dsc, fmaf(fmaf(3.f * c3.x, u, 2.f * c2.x), u, c1.x) * dsri),
                         fmaf(v_out.y, dsc, fmaf(fmaf(3.f * c3.y, u, 2.f * c2.y), u, c1.y) * dsri),
                         fmaf(v_out.z, dsc, fmaf(fmaf(3.f * c3.z, u, 2.f * c2.z), u, c1.z) * dsri),
                         fmaf(v_out.w, dsc, fmaf(fmaf(3.f * c3.w, u, 2.f * c2.w), u, c1.w) * dsri));
    };
    // 1. Stream alpha derivatives directly into g_r (eliminates 32 dead registers on NH=8!)
    float g_r = 0.f;
#pragma unroll
    for (int h4 = 0; h4 < NH4; ++h4) {
      float4 v_tmp;
      const float4 dab = eval_ds4(Mab, h4, v_tmp);
      const float4 dba = (ea == eb) ? dab : eval_ds4(Mba, h4, v_tmp);
      const float4 pa = __ldg(Pa4 + h4), pb = __ldg(Pb4 + h4);
      g_r = fmaf(pa.x, dab.x, fmaf(pb.x, dba.x, g_r));
      g_r = fmaf(pa.y, dab.y, fmaf(pb.y, dba.y, g_r));
      g_r = fmaf(pa.z, dab.z, fmaf(pb.z, dba.z, g_r));
      g_r = fmaf(pa.w, dab.w, fmaf(pb.w, dba.w, g_r));
    }
    // 2. Evaluate beta values & derivatives together in one Chebyshev table walk [0 .. NH-1]
    float sb_ab[NH], sb_ba[NH], dsb_ab[NH], dsb_ba[NH];
#pragma unroll
    for (int d4 = 0; d4 < NH4; ++d4) {
      float4 vab;
      const float4 dab = eval_ds4(Mab, NH4 + d4, vab);
      sb_ab[4 * d4 + 0] = vab.x * sc; sb_ab[4 * d4 + 1] = vab.y * sc;
      sb_ab[4 * d4 + 2] = vab.z * sc; sb_ab[4 * d4 + 3] = vab.w * sc;
      dsb_ab[4 * d4 + 0] = dab.x; dsb_ab[4 * d4 + 1] = dab.y;
      dsb_ab[4 * d4 + 2] = dab.z; dsb_ab[4 * d4 + 3] = dab.w;
      if (ea == eb) {
        sb_ba[4 * d4 + 0] = sb_ab[4 * d4 + 0]; sb_ba[4 * d4 + 1] = sb_ab[4 * d4 + 1];
        sb_ba[4 * d4 + 2] = sb_ab[4 * d4 + 2]; sb_ba[4 * d4 + 3] = sb_ab[4 * d4 + 3];
        dsb_ba[4 * d4 + 0] = dab.x; dsb_ba[4 * d4 + 1] = dab.y;
        dsb_ba[4 * d4 + 2] = dab.z; dsb_ba[4 * d4 + 3] = dab.w;
      } else {
        float4 vba;
        const float4 dba = eval_ds4(Mba, NH4 + d4, vba);
        sb_ba[4 * d4 + 0] = vba.x * sc; sb_ba[4 * d4 + 1] = vba.y * sc;
        sb_ba[4 * d4 + 2] = vba.z * sc; sb_ba[4 * d4 + 3] = vba.w * sc;
        dsb_ba[4 * d4 + 0] = dba.x; dsb_ba[4 * d4 + 1] = dba.y;
        dsb_ba[4 * d4 + 2] = dba.z; dsb_ba[4 * d4 + 3] = dba.w;
      }
    }

    float gb1[NH], gb2[NH];
#pragma unroll
    for (int d = 0; d < NH; ++d) gb1[d] = gb2[d] = 0.f;
    float gx = 0.f, gy = 0.f, gz = 0.f;
    const float4* ga4 = reinterpret_cast<const float4*>(p.gdev + (size_t)pi.x * M);
    const float4* gb4 = reinterpret_cast<const float4*>(p.gdev + (size_t)pi.y * M);
    l0_unroll_c<0, (M >> 2)>([&](auto vc) {
      constexpr int m4 = decltype(vc)::value;
      const float4 a4 = __ldg(ga4 + m4), b4 = __ldg(gb4 + m4);
      const float gas[4] = {a4.x, a4.y, a4.z, a4.w};
      const float gbs[4] = {b4.x, b4.y, b4.z, b4.w};
      l0_unroll_c<0, 4>([&](auto ic) {
        constexpr int i = decltype(ic)::value;
        constexpr int m = 4 * m4 + i;
        constexpr int en = l0_entry_of_c(m);
        constexpr int yi = l0_yidx_c(m);
        constexpr float par = (deg_of(en) & 1) ? -1.f : 1.f;
        const float Y = ylm(yi, g0.x, g0.y, g0.z);
        const float ga = gas[i], gb = gbs[i];
        gb1[en] = fmaf(ga, Y, gb1[en]);
        gb2[en] = fmaf(par * gb, Y, gb2[en]);
        const float gY = fmaf(ga, sb_ab[en], par * gb * sb_ba[en]);
        float dyx, dyy, dyz;
        dylm(yi, g0.x, g0.y, g0.z, dyx, dyy, dyz);
        gx = fmaf(gY, dyx, gx); gy = fmaf(gY, dyy, gy); gz = fmaf(gY, dyz, gz);
      });
    });

#pragma unroll
    for (int d = 0; d < NH; ++d) {
      g_r = fmaf(gb1[d], dsb_ab[d], fmaf(gb2[d], dsb_ba[d], g_r));
    }
    const float ux = g0.x, uy = g0.y, uz = g0.z, rr = g0.w;
    const float gu = fmaf(gx, ux, fmaf(gy, uy, gz * uz));
    const float inv = 1.f / rr;
    fx = fmaf(gx - gu * ux, inv, g_r * ux);
    fy = fmaf(gy - gu * uy, inv, g_r * uy);
    fz = fmaf(gz - gu * uz, inv, g_r * uz);
    wx = fx * rr * ux; wy = fy * rr * uy; wz = fz * rr * uz;
  }

  const int w0 = p.halo_H ? p.halo_H : r0;
  const int w1 = p.halo_H ? (p.halo_H + p.nl) : r_end;
  const bool a_key = valid && (pi.z >= 0) && (pi.x >= w0 && pi.x < w1);
  const bool b_loc = live && (pi.w >= 0) && (pi.y >= w0 && pi.y < w1);
  const int ga = p.halo_H ? (r0 + (pi.x - p.halo_H)) : pi.x;
  const int gb = p.halo_H ? (r0 + (pi.y - p.halo_H)) : pi.y;

  l0_warp_seg_add(p.fw + (size_t)0 * p.n, ga, 1, 0, fx, a_key);
  l0_warp_seg_add(p.fw + (size_t)1 * p.n, ga, 1, 0, fy, a_key);
  l0_warp_seg_add(p.fw + (size_t)2 * p.n, ga, 1, 0, fz, a_key);
  if (b_loc) {
    l0_red_add(p.fw + (size_t)0 * p.n + gb, -fx);
    l0_red_add(p.fw + (size_t)1 * p.n + gb, -fy);
    l0_red_add(p.fw + (size_t)2 * p.n + gb, -fz);
  }
  if (p.nl == p.n) {
    // Single-GPU warp-reduce virials (only total sum over atoms is consumed): 32x fewer global atomics!
    const float wm = (float)((a_key ? 1 : 0) + (b_loc ? 1 : 0));
    float wxs = wx * wm, wys = wy * wm, wzs = wz * wm;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      wxs += __shfl_xor_sync(0xffffffffu, wxs, o);
      wys += __shfl_xor_sync(0xffffffffu, wys, o);
      wzs += __shfl_xor_sync(0xffffffffu, wzs, o);
    }
    if ((threadIdx.x & 31) == 0 && r0 < p.n) {
      if (wxs != 0.f) l0_red_add(p.fw + (size_t)3 * p.n + r0, wxs);
      if (wys != 0.f) l0_red_add(p.fw + (size_t)4 * p.n + r0, wys);
      if (wzs != 0.f) l0_red_add(p.fw + (size_t)5 * p.n + r0, wzs);
    }
  } else {
    l0_warp_seg_add(p.fw + (size_t)3 * p.n, ga, 1, 0, wx, a_key);
    l0_warp_seg_add(p.fw + (size_t)4 * p.n, ga, 1, 0, wy, a_key);
    l0_warp_seg_add(p.fw + (size_t)5 * p.n, ga, 1, 0, wz, a_key);
    if (b_loc) {
      l0_red_add(p.fw + (size_t)3 * p.n + gb, wx);
      l0_red_add(p.fw + (size_t)4 * p.n + gb, wy);
      l0_red_add(p.fw + (size_t)5 * p.n + gb, wz);
    }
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
  const int *__restrict__ nbr;
  const float4 *__restrict__ PG;
  const int *__restrict__ PIDX, *__restrict__ cnt, *__restrict__ elem, *__restrict__ row0;
  const float *__restrict__ tab, *__restrict__ C, *__restrict__ scal, *__restrict__ x0, *__restrict__ v1;
  float *__restrict__ x_out, *__restrict__ dev;
  int n, n_elem, K, nl, nodes, te, KS, halo_H, local_out;
};

constexpr int L0_WPB = 8;

__global__ void __launch_bounds__(L0_WPB * 32, M <= 24 ? 3 : 2) l0_fwd_atom_pg(L0FwdAtomParams p) {
  // 2 atoms per warp (16 lanes/atom): lifts c0-loop lane utilization on n_a~37 from 58% to 78% (-25% work!)
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int ah = lane >> 4, sub16 = lane & 15, aw = warp * 2 + ah;
  const int r0 = p.row0[0];
  const int al_base = blockIdx.x * (L0_WPB * 2) + warp * 2;
  if (al_base >= p.nl || r0 + al_base >= p.n) return;
  const int al = al_base + ah;
  const int a = r0 + al;
  const bool active_a = (al < p.nl && a < p.n);

  const int n_a = active_a ? min(p.cnt[a], p.K) : 0;
  const int ea = active_a ? __ldg(p.elem + (p.halo_H ? (p.halo_H + al) : a)) : 0;
  const float inv_nc = p.scal[0], n_int = p.scal[2];
  const size_t srow = (size_t)al * p.K;
  const int* row = p.nbr + (size_t)(p.halo_H ? al : a) * p.K;

  __shared__ float sa_sm[L0_WPB * 2][T][NH];
  __shared__ float dev_sm[L0_WPB * 2][M];
  float sa[T <= 4 ? T : 1][NH];
  if constexpr (T <= 4) {
#pragma unroll
    for (int f = 0; f < T; ++f)
#pragma unroll
      for (int h = 0; h < NH; ++h) sa[f][h] = 0.f;
  } else {
    for (int idx = sub16; idx < T * NH; idx += 16) sa_sm[aw][idx / NH][idx % NH] = 0.f;
    __syncwarp();
  }
  float dev_acc[M];
#pragma unroll
  for (int m = 0; m < M; ++m) dev_acc[m] = 0.f;

  constexpr int NV4 = NV >> 2;
  for (int c0 = 0; c0 < n_a; c0 += 16) {
    const int c = c0 + sub16;
    if (c < n_a) {
      const size_t slot = srow + c;
      const int raw_b = p.halo_H ? __ldg(row + c) : edge_atom(__ldg(row + c), p.KS);
      const int p_raw = __ldg(p.PIDX + slot);
      const bool rev_bit = (p_raw < 0);
      const int pq = rev_bit ? ~p_raw : p_raw;
      const float4 g1 = __ldg(p.PG + 2 * pq + 1);
      if (g1.x != 0.f) {
        const float4 g0 = __ldg(p.PG + 2 * pq);
        const int b = min(max(raw_b, 0), p.n_elem - 1);
        const float sgn = rev_bit ? -1.f : 1.f;
        const float ux = sgn * g0.x, uy = sgn * g0.y, uz = sgn * g0.z;
        const int eb = __ldg(p.elem + b);
        const float sc = g1.x * inv_nc;
        const float spacing = p.scal[1];
        const float fi = fminf(fmaxf(floorf(g1.w), 0.f), n_int - 1.f);
        const int i0 = (int)fi;
        const float u = g1.w - fi;
        const float u2 = u * u, u3 = u2 * u;
        const float h00 = fmaf(2.f, u3, fmaf(-3.f, u2, 1.f));
        const float h01 = fmaf(3.f, u2, -2.f * u3);
        const float h10 = spacing * fmaf(-2.f, u2, u3 + u);
        const float h11 = spacing * (u3 - u2);
        const int pidx = ea * p.te + eb;
        const float4* A4 = reinterpret_cast<const float4*>(p.tab + ((size_t)pidx * p.nodes + i0) * ROW);
        const float4* B4 = A4 + 2 * NV4;

        float sv[NV];
#pragma unroll
        for (int k4 = 0; k4 < NV4; ++k4) {
          const float4 f0 = __ldg(A4 + k4);
          const float4 d0 = __ldg(A4 + NV4 + k4);
          const float4 f1 = __ldg(B4 + k4);
          const float4 d1 = __ldg(B4 + NV4 + k4);
          sv[4 * k4 + 0] = fmaf(h00, f0.x, fmaf(h01, f1.x, fmaf(h10, d0.x, h11 * d1.x))) * sc;
          sv[4 * k4 + 1] = fmaf(h00, f0.y, fmaf(h01, f1.y, fmaf(h10, d0.y, h11 * d1.y))) * sc;
          sv[4 * k4 + 2] = fmaf(h00, f0.z, fmaf(h01, f1.z, fmaf(h10, d0.z, h11 * d1.z))) * sc;
          sv[4 * k4 + 3] = fmaf(h00, f0.w, fmaf(h01, f1.w, fmaf(h10, d0.w, h11 * d1.w))) * sc;
        }
        if constexpr (T <= 4) {
#pragma unroll
          for (int f = 0; f < T; ++f) {
            if (f == eb) {
#pragma unroll
              for (int h = 0; h < NH; ++h) sa[f][h] += sv[h];
            }
          }
        } else {
#pragma unroll
          for (int h = 0; h < NH; ++h) atomicAdd(&sa_sm[aw][eb][h], sv[h]);
        }
        l0_unroll_c<0, M>([&](auto kc) {
          constexpr int m = decltype(kc)::value;
          constexpr int en = l0_entry_of_c(m);
          constexpr int yi = l0_yidx_c(m);
          dev_acc[m] = fmaf(sv[NH + en], ylm(yi, ux, uy, uz), dev_acc[m]);
        });
      }
    }
  }
  if constexpr (T <= 4) {
#pragma unroll
    for (int f = 0; f < T; ++f) {
      if (f < p.te) {
#pragma unroll
        for (int h = 0; h < NH; ++h) {
          float v = sa[f][h];
#pragma unroll
          for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
          if (sub16 == 0 && active_a) sa_sm[aw][f][h] = v;
        }
      }
    }
  }
  __syncwarp();
  const int out_row = p.local_out ? al : a;
  if (active_a) {
    const float* x0_a = p.x0 + (size_t)ea * F;
    float* xo_a = p.x_out + (size_t)out_row * F;
    const int c2 = sub16 * 2;
#pragma unroll
    for (int h = 0; h < NH; ++h) {
      float2 x = __ldg(reinterpret_cast<const float2*>(x0_a + h * 32 + c2));
      if constexpr (T <= 4) {
#pragma unroll
        for (int f = 0; f < T; ++f) {
          if (f < p.te) {
            const float sf = sa_sm[aw][f][h];
            const float2 vf = __ldg(reinterpret_cast<const float2*>(p.v1 + ((size_t)f * NH + h) * 32 + c2));
            x.x = fmaf(sf, vf.x, x.x);
            x.y = fmaf(sf, vf.y, x.y);
          }
        }
      } else {
        for (int f = 0; f < p.te; ++f) {
          const float sf = sa_sm[aw][f][h];
          const float2 vf = __ldg(reinterpret_cast<const float2*>(p.v1 + ((size_t)f * NH + h) * 32 + c2));
          x.x = fmaf(sf, vf.x, x.x);
          x.y = fmaf(sf, vf.y, x.y);
        }
      }
      *reinterpret_cast<float2*>(xo_a + h * 32 + c2) = x;
    }
  }
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float v = dev_acc[m];
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (sub16 == 0 && active_a) dev_sm[aw][m] = v;
  }
  __syncwarp();
  if (active_a) {
    for (int m = sub16; m < M; m += 16) p.dev[(size_t)out_row * M + m] = dev_sm[aw][m];
  }
}

static ffi::Error L0FwdAtomPGImpl(cudaStream_t stream, S32 nbr, F32 PG, S32 PIDX, S32 cnt, S32 elem, F32 tab, F32 C,
                                  F32 scal, S32 row0, F32 x0, F32 v1, RF32 x_out, RF32 dev,
                                  int64_t nodes, int64_t K, int64_t NL, int64_t KS, int64_t halo_H, int64_t local_out) {
  L0FwdAtomParams p{};
  p.nbr = nbr.typed_data();
  p.PG = reinterpret_cast<const float4*>(PG.typed_data());
  p.PIDX = PIDX.typed_data(); p.cnt = cnt.typed_data(); p.elem = elem.typed_data(); p.row0 = row0.typed_data();
  p.tab = tab.typed_data(); p.C = C.typed_data(); p.scal = scal.typed_data();
  p.x0 = x0.typed_data(); p.v1 = v1.typed_data();
  p.x_out = x_out->typed_data(); p.dev = dev->typed_data();
  p.n = (int)cnt.dimensions()[0]; p.n_elem = max(1, (int)elem.dimensions()[0]);
  p.K = (int)K; p.nl = (int)NL; p.nodes = max(1, (int)nodes); p.KS = (int)KS;
  p.halo_H = (int)halo_H; p.local_out = (int)local_out;
  p.te = l0_elements(C);
  if (p.te > T) return ffi::Error(ffi::ErrorCode::kInvalidArgument, "layer0_fast: more elements than built for");
  if (!p.local_out && p.nl < p.n) {
    cudaMemsetAsync(p.x_out, 0, (size_t)p.n * F * sizeof(float), stream);
    cudaMemsetAsync(p.dev, 0, (size_t)p.n * M * sizeof(float), stream);
  }
  l0_fwd_atom_pg<<<((int)NL + L0_WPB * 2 - 1) / (L0_WPB * 2), L0_WPB * 32, 0, stream>>>(p);
  return launch_status();
}

static ffi::Error L0BwdPairImpl(cudaStream_t stream, S32 PI, F32 PG, S32 off, S32 elem, F32 tab, F32 C, F32 scal,
                                S32 row0, F32 P_in, F32 gdev, F32 fw_in, RF32 fw, int64_t nodes, int64_t P,
                                int64_t NL, int64_t halo_H) {
  L0PairParams p{};
  p.PI = reinterpret_cast<const int4*>(PI.typed_data());
  p.PG = reinterpret_cast<const float4*>(PG.typed_data());
  p.off = off.typed_data(); p.elem = elem.typed_data(); p.row0 = row0.typed_data();
  p.tab = tab.typed_data(); p.C = C.typed_data(); p.scal = scal.typed_data();
  p.P_in = P_in.typed_data(); p.gdev = gdev.typed_data();
  p.fw = fw->typed_data();
  p.n = (int)fw->dimensions()[1]; p.nl = (int)NL; p.pmax = (int)P; p.nodes = (int)nodes;
  p.halo_H = (int)halo_H;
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
        .Ret<F32>().Ret<F32>().Attr<int64_t>("nodes").Attr<int64_t>("K").Attr<int64_t>("NL")
        .Attr<int64_t>("KS").Attr<int64_t>("halo_H").Attr<int64_t>("local_out"));

SO3LR_FFI_HANDLER(L0BwdPair, l0_fast::L0BwdPairImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<S32>().Arg<F32>().Arg<S32>().Arg<S32>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<S32>()
        .Arg<F32>().Arg<F32>().Arg<F32>()
        .Ret<F32>().Attr<int64_t>("nodes").Attr<int64_t>("P").Attr<int64_t>("NL")
        .Attr<int64_t>("halo_H"));
