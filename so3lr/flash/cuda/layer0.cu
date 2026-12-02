// Layer 0 of SO3LR on element-pair tables (layer0.py): one warp per atom, its neighbour row
// 32 slots at a time, every sum a warp shuffle reduction in a fixed order (deterministic).
//   forward:  S[a, f, h] = sum_{j of element f} alpha_h(a, j),  dev[a, m] = sum_j beta_{e(m)}(a, j) Y_m(u_aj)
//   backward: per atom both directed edges of each of its pairs (a <- j, j <- a), gather-only,
//             from P[a, f, h] = sum_g dE/dx1[a, h, g] v1[f, h, g] and dE/dev1: forces and per-axis virial.
// The rows [row0, row0 + NL) (a device's); KS: the rows over the periodic images (edge_disp).
// Built per model variant (-DVF ...) and -DVT, the elements rounded up to a power of two.
#include <cstdint>

#include "attn_common.cuh"
#include "ffi_common.cuh"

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

XLA_FFI_DEFINE_HANDLER_SYMBOL(L0Fwd, FwdImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F64>().Arg<F64>().Arg<F64>().Arg<F64>()                       // px py pz box
        .Arg<S32>().Arg<S32>().Arg<S32>().Arg<S32>()                       // nbr cnt z elem
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<S32>()            // rmin tab C scal row0
        .Ret<F32>().Ret<F32>().Attr<int64_t>("zmax").Attr<int64_t>("nodes").Attr<int64_t>("NL").Attr<int64_t>("KS"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(L0Bwd, BwdImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F64>().Arg<F64>().Arg<F64>().Arg<F64>()                       // px py pz box
        .Arg<S32>().Arg<S32>().Arg<S32>().Arg<S32>()                       // nbr cnt z elem
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<S32>()            // rmin tab C scal row0
        .Arg<F32>().Arg<F32>().Arg<F32>()                                  // P gdev fw_in (aliased)
        .Ret<F32>().Attr<int64_t>("zmax").Attr<int64_t>("nodes").Attr<int64_t>("NL").Attr<int64_t>("KS"));
