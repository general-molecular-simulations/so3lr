// Fused Tensor-Core per-atom kernels for FlashSO3LR (sm_80+):
//   1. FusedPostFwd/Bwd (F=128, fast mode, FP16x3 = 22-bit mantissa on m16n8k16.f16):
//      W1_hi, W2_hi, Wxs_hi pinned once per CTA in SMEM; W_lo pre-packed into coalesced uint4 bursts.
//   2. FusedProjectFwd/Bwd (NH=4 or NH=8, TF32x3, F32 output, both strict and fast): fuses 5x per-head
//      projections + 4x QK RMSNorm + interleaved (q,k) FP32 packing with full FP32 precision.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>

#include "ffi_common.cuh"

// VF: the model's features (build.kernel_flags); the blocks and heads of the other width
// (128 or 256) are left out of the build

namespace post_proj {

__host__ __device__ static constexpr size_t align128(size_t x) { return (x + 127) & ~size_t(127); }

static std::atomic<int> g_max_smem_optin[64];
static int max_smem_optin() {
  int dev = 0, v = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) dev = 0;
  if (dev < 64 && (v = g_max_smem_optin[dev].load(std::memory_order_relaxed)) > 0) return v;
  if (cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess && v > 0) {
    if (dev < 64) g_max_smem_optin[dev].store(v, std::memory_order_relaxed);
    return v;
  }
  return 49152;
}

template <bool FROM_SMEM>
__device__ __forceinline__ uint4 load_w_u4(const uint4* p) {
  if constexpr (FROM_SMEM) return *p;
  else return __ldg(p);
}

template <int NTH>
__device__ __forceinline__ void copy_w_smem_nosync(
    uint8_t* dst, const void* src_hi, size_t hi_bytes, const void* src_lo, size_t lo_bytes, int tid) {
  uint4* d_hi = reinterpret_cast<uint4*>(dst);
  const uint4* s_hi = reinterpret_cast<const uint4*>(src_hi);
  const int n_hi = (int)(hi_bytes / sizeof(uint4));
  for (int i = tid; i < n_hi; i += NTH) d_hi[i] = __ldg(s_hi + i);
  if (lo_bytes > 0) {
    uint4* d_lo = d_hi + n_hi;
    const uint4* s_lo = reinterpret_cast<const uint4*>(src_lo);
    const int n_lo = (int)(lo_bytes / sizeof(uint4));
    for (int i = tid; i < n_lo; i += NTH) d_lo[i] = __ldg(s_lo + i);
  }
}

constexpr float EPS = 1.0e-6f;
constexpr float LO_SCALE = 2048.f;
constexpr float INV_LO_SCALE = 1.f / 2048.f;

__device__ __forceinline__ void split_f16x2(float a, float b, uint32_t& hi, uint32_t& lo) {
  // Never clamp silently: values outside FP16 range (+/-65504) become +/-inf -> NaN and are caught.
  const __half2 h = __floats2half2_rn(a, b);
  const float2 hf = __half22float2(h);
  const __half2 l = __floats2half2_rn((a - hf.x) * LO_SCALE, (b - hf.y) * LO_SCALE);
  hi = *reinterpret_cast<const uint32_t*>(&h);
  lo = *reinterpret_cast<const uint32_t*>(&l);
}

__device__ __forceinline__ float2 unsplit_f16x2(uint32_t hi, uint32_t lo) {
  const float2 hf = __half22float2(*reinterpret_cast<const __half2*>(&hi));
  const float2 lf = __half22float2(*reinterpret_cast<const __half2*>(&lo));
  return make_float2(fmaf(lf.x, INV_LO_SCALE, hf.x), fmaf(lf.y, INV_LO_SCALE, hf.y));
}

__device__ __forceinline__ float2 ldg_f2(const float* p, bool ok) {
  return ok ? __ldg(reinterpret_cast<const float2*>(p)) : make_float2(0.f, 0.f);
}

__device__ __forceinline__ float silu_f(float x) { return __fdividef(x, 1.f + __expf(-x)); }
__device__ __forceinline__ float dsilu_f(float x) {
  const float s = __fdividef(1.f, 1.f + __expf(-x));
  return s * (1.f + x * (1.f - s));
}

// C1-smooth radial soft-cap on a degree head's squared L2 norm s2 (exact identity when r_on <= 0
// or s2 <= r_on^2: fast path takes zero sqrt/div on in-distribution chemistry).
__device__ __forceinline__ bool ev_cap_eval_f(
    float s2, float r_on, float w, float& alpha, float& fp, float& r_cap_sq) {
  if (r_on > 0.f && s2 > r_on * r_on) {
    const float r = sqrtf(s2);
    const float dr = r - r_on;
    const float inv_t = 1.f / (1.f + dr / w);
    const float rc = fmaf(dr, inv_t, r_on);
    alpha = rc / r;
    fp = inv_t * inv_t;
    r_cap_sq = rc * rc;
    return true;
  }
  alpha = 1.f;
  fp = 1.f;
  r_cap_sq = s2;
  return false;
}

__device__ __forceinline__ float ev_cap_post_eff_f(
    float eu, float a1, float r1c2, float cap_post, float cap_w) {
  const float gv = 1.f + eu;
  float al2, fp2, r2c2;
  ev_cap_eval_f(gv * gv * r1c2, cap_post, cap_w, al2, fp2, r2c2);
  return a1 * gv * al2;
}

__device__ __forceinline__ void ev_cap_bwd_f(
    float s0, float D, float eu, float cap_pre, float cap_post, float cap_w,
    float& geu_out, float& a_ev, float& b0_ev, float& c1_ev) {
  float al1, fp1, r1c2;
  const bool c1 = ev_cap_eval_f(s0, cap_pre, cap_w, al1, fp1, r1c2);
  const float gv = 1.f + eu;
  float al2, fp2, r2c2;
  const bool c2 = ev_cap_eval_f(gv * gv * r1c2, cap_post, cap_w, al2, fp2, r2c2);
  geu_out = al1 * fp2 * D;
  a_ev = al1 * gv * al2;
  c1_ev = 2.f * al1 * fp1;
  b0_ev = ((c1 || c2) && s0 > 0.f) ? (gv * D / s0) * (fp1 * fp2 - al1 * al2) : 0.f;
}

__device__ __forceinline__ float sum4(float v) {
  v += __shfl_xor_sync(0xffffffff, v, 1);
  v += __shfl_xor_sync(0xffffffff, v, 2);
  return v;
}

// ---- FP16 m16n8k16 & TF32 m16n8k8 Tensor Core primitives ------------------------------
__device__ __forceinline__ void mma_f16_4(float4& d, const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldm_a4_f16(uint32_t a[4], const __half* base, int stride, int lane) {
  const uint32_t addr = __cvta_generic_to_shared(base + (lane & 15) * stride + ((lane >= 16) ? 8 : 0));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
}

__device__ __forceinline__ void ldm_b4_f16(uint32_t b[4], const __half* base, int stride, int lane) {
  const int r = (lane & 7) + ((lane >= 16) ? 8 : 0), c = ((lane >> 3) & 1) * 8;
  const uint32_t addr = __cvta_generic_to_shared(base + r * stride + c);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(addr));
}

__device__ __forceinline__ void ldm_b4_f16_trans(uint32_t b[4], const __half* base, int stride, int lane) {
  const uint32_t addr = __cvta_generic_to_shared(base + (lane & 15) * stride + ((lane >= 16) ? 8 : 0));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(addr));
}

__device__ __forceinline__ uint32_t tf32(float x) { return (__float_as_uint(x) + 0x1000u) & 0xFFFFE000u; }
__device__ __forceinline__ uint32_t tlo(float x) { return tf32(x); }

__device__ __forceinline__ void mma_tf32(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldm_a_f32(uint32_t a[4], const float* base, int stride, int lane) {
  const float* p = base + ((lane & 7) + ((lane >> 4) << 3)) * stride + ((lane >> 3) & 1) * 4;
  uint32_t r0, r1, r2, r3;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"((uint32_t)__cvta_generic_to_shared(p)));
  a[0] = r0; a[1] = r2; a[2] = r1; a[3] = r3;
}

__device__ __forceinline__ void ldm_b2_f32(uint32_t b[2][2], const float* bt, int stride, int lane) {
  const float* p = bt + ((lane & 7) + ((lane >> 4) << 3)) * stride + ((lane >> 3) & 1) * 4;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(b[0][0]), "=r"(b[0][1]), "=r"(b[1][0]), "=r"(b[1][1])
               : "r"((uint32_t)__cvta_generic_to_shared(p)));
}

template <bool TF32_X3>
__device__ __forceinline__ void mma_pair_b2(
    float c0[4], float c1[4], const uint32_t ahi[4], const uint32_t alo[4], const uint32_t b[2][2]) {
  if constexpr (!TF32_X3) {
    mma_tf32(c0, ahi, b[0][0], b[0][1]);
    mma_tf32(c1, ahi, b[1][0], b[1][1]);
  } else {
    auto step = [&](float c[4], uint32_t r0, uint32_t r1) {
      const float f0 = __uint_as_float(r0), f1 = __uint_as_float(r1);
      const uint32_t bh0 = tf32(f0), bl0 = tlo(f0 - __uint_as_float(bh0));
      const uint32_t bh1 = tf32(f1), bl1 = tlo(f1 - __uint_as_float(bh1));
      mma_tf32(c, ahi, bh0, bh1);
      mma_tf32(c, ahi, bl0, bl1);
      mma_tf32(c, alo, bh0, bh1);
    };
    step(c0, b[0][0], b[0][1]);
    step(c1, b[1][0], b[1][1]);
  }
}

// ===================================================================================== //
// 1. FusedPostFwd & FusedPostBwd for F=128, ND=4, M=24 (WARP-INDEPENDENT FP16x3!)
// ===================================================================================== //
struct Acc16 {
  float4 v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15;
};

template <typename Fn>
__device__ __forceinline__ void for_acc16(Acc16& c, Fn&& fn) {
  fn(0, c.v0);   fn(1, c.v1);   fn(2, c.v2);   fn(3, c.v3);
  fn(4, c.v4);   fn(5, c.v5);   fn(6, c.v6);   fn(7, c.v7);
  fn(8, c.v8);   fn(9, c.v9);   fn(10, c.v10); fn(11, c.v11);
  fn(12, c.v12); fn(13, c.v13); fn(14, c.v14); fn(15, c.v15);
}

template <typename Fn>
__device__ __forceinline__ void for_acc16(const Acc16& c, Fn&& fn) {
  fn(0, c.v0);   fn(1, c.v1);   fn(2, c.v2);   fn(3, c.v3);
  fn(4, c.v4);   fn(5, c.v5);   fn(6, c.v6);   fn(7, c.v7);
  fn(8, c.v8);   fn(9, c.v9);   fn(10, c.v10); fn(11, c.v11);
  fn(12, c.v12); fn(13, c.v13); fn(14, c.v14); fn(15, c.v15);
}

template <typename Fn>
__device__ __forceinline__ void for_acc16_2(Acc16& a, const Acc16& b, Fn&& fn) {
  fn(0, a.v0, b.v0);   fn(1, a.v1, b.v1);   fn(2, a.v2, b.v2);   fn(3, a.v3, b.v3);
  fn(4, a.v4, b.v4);   fn(5, a.v5, b.v5);   fn(6, a.v6, b.v6);   fn(7, a.v7, b.v7);
  fn(8, a.v8, b.v8);   fn(9, a.v9, b.v9);   fn(10, a.v10, b.v10); fn(11, a.v11, b.v11);
  fn(12, a.v12, b.v12); fn(13, a.v13, b.v13); fn(14, a.v14, b.v14); fn(15, a.v15, b.v15);
}

template <typename Fn>
__device__ __forceinline__ void for_acc16_2_mut(Acc16& a, Acc16& b, Fn&& fn) {
  fn(0, a.v0, b.v0);   fn(1, a.v1, b.v1);   fn(2, a.v2, b.v2);   fn(3, a.v3, b.v3);
  fn(4, a.v4, b.v4);   fn(5, a.v5, b.v5);   fn(6, a.v6, b.v6);   fn(7, a.v7, b.v7);
  fn(8, a.v8, b.v8);   fn(9, a.v9, b.v9);   fn(10, a.v10, b.v10); fn(11, a.v11, b.v11);
  fn(12, a.v12, b.v12); fn(13, a.v13, b.v13); fn(14, a.v14, b.v14); fn(15, a.v15, b.v15);
}

template <typename Fn>
__device__ __forceinline__ void for_acc16_pair(Acc16& c, Fn&& fn) {
  fn(0, c.v0, c.v1);   fn(2, c.v2, c.v3);   fn(4, c.v4, c.v5);     fn(6, c.v6, c.v7);
  fn(8, c.v8, c.v9);   fn(10, c.v10, c.v11); fn(12, c.v12, c.v13); fn(14, c.v14, c.v15);
}

struct PostParams {
  const float *__restrict__ x1, *__restrict__ ev1;
  const float *__restrict__ gx_out, *__restrict__ gev_out;
  const __half *__restrict__ W_hi, *__restrict__ W_lo;
  const float *__restrict__ b1, *__restrict__ b2;
  const float *__restrict__ Wex, *__restrict__ bex;
  const float *__restrict__ ln1_s, *__restrict__ ln1_b;
  const float *__restrict__ ln2_s, *__restrict__ ln2_b;
  const int *__restrict__ mdeg;
  const float *__restrict__ cdeg;
  float *__restrict__ y_x, *__restrict__ y_ev;
  int n, ln1, ln2, rms_norm;
  float cap_pre, cap_post, cap_w;
};

constexpr int PF = 128;
constexpr int PF_STR = PF + 4;   // 132 floats (16B aligned, avoids 8-way SMEM bank conflicts on sm_z1)
constexpr int PKT = PF / 16;     // 8 K-tiles (m16n8k16)
constexpr int PSTR = PF + 8;     // 136 halfs (272 B -> 16B aligned, bank-conflict-free)
constexpr int PND = 4;
constexpr int PM = 24;
constexpr int PNW_F = 8;            // legacy post_fwd (8 warps = 128 rows/tile)
constexpr int PBT_F = PNW_F * 16;
constexpr int PNW_B = 6;         // 6 warps = 96 rows/tile -> ~217 KB SMEM
constexpr int PBT_B = PNW_B * 16;
constexpr float INV_PF = 1.f / (float)PF;

union alignas(16) WarpBuf128 {
  struct {
    __half hi[16][PSTR];
    __half lo[16][PSTR];
  };
  float f[16][PSTR];  // 16 * 136 * 4 = 8,704 B == sizeof(hi)+sizeof(lo), 0 bank conflicts!
};

struct PostFwdSmem {
  __half W1_T[PF][PSTR], W2_T[PF][PSTR], Wxs_T[PF][PSTR];
  WarpBuf128 wb[PNW_F];
  float ev[PBT_F][PM], l0[PBT_F][PND], eu[PBT_F][PND], a1[PBT_F][PND];
  float b1[PF], b2[PF], bs[PF];
  float Wes[PND][PF], Wxe[PF][PND], Wee[PND][PND], be[PND];
  float ln1_s[PF], ln1_b[PF], ln2_s[PF], ln2_b[PF], cdeg[PND];
  int mdeg[PM];
};

struct PostBwdSmem {
  __half W1_T[PF][PSTR], W2_T[PF][PSTR], Wxs_T[PF][PSTR];
  WarpBuf128 wb[PNW_B];
  float sm_z1[PBT_B][PF_STR], l0[PBT_B][PND], geu[PBT_B][PND], eu[PBT_B][PND], gl0[PBT_B][PND], s0[PBT_B][PND];
  float b1[PF], b2[PF], bs[PF];
  float Wes[PND][PF], Wxe[PF][PND], Wee[PND][PND], be[PND];
  float ln1_s[PF], ln1_b[PF], ln2_s[PF], ln2_b[PF], cdeg[PND];
  int mdeg[PM];
};

template <int NTH, typename SmT>
__device__ __forceinline__ void load_post_once(SmT& sm, const PostParams& p, int tid) {
  const __half *w0 = p.W_hi, *w1 = w0 + PF * PF, *w2 = w1 + PF * PF;
  for (int i = tid; i < PF * (PF >> 3); i += NTH) {
    const int r = i >> 4, c8 = (i & 15) << 3;
    *reinterpret_cast<uint4*>(&sm.W1_T[r][c8]) = *reinterpret_cast<const uint4*>(w0 + r * PF + c8);
    *reinterpret_cast<uint4*>(&sm.W2_T[r][c8]) = *reinterpret_cast<const uint4*>(w1 + r * PF + c8);
    *reinterpret_cast<uint4*>(&sm.Wxs_T[r][c8]) = *reinterpret_cast<const uint4*>(w2 + r * PF + c8);
  }
  for (int i = tid; i < PF; i += NTH) {
    sm.b1[i] = p.b1[i]; sm.b2[i] = p.b2[i]; sm.bs[i] = p.bex[i];
    sm.ln1_s[i] = p.ln1_s[i]; sm.ln1_b[i] = p.ln1_b[i];
    sm.ln2_s[i] = p.ln2_s[i]; sm.ln2_b[i] = p.ln2_b[i];
    for (int d = 0; d < PND; ++d) {
      sm.Wes[d][i] = p.Wex[(PF + d) * (PF + PND) + i];
      sm.Wxe[i][d] = p.Wex[i * (PF + PND) + PF + d];
    }
  }
  if (tid < PND) {
    sm.be[tid] = p.bex[PF + tid];
    sm.cdeg[tid] = p.cdeg[tid];
    for (int d = 0; d < PND; ++d) sm.Wee[tid][d] = p.Wex[(PF + tid) * (PF + PND) + PF + d];
  }
  if (tid < PM) sm.mdeg[tid] = p.mdeg[tid];
  __syncthreads();
}

__device__ __forceinline__ void load_acc_f2(Acc16& c, const float* r0, const float* r1, bool v0, bool v1) {
  for_acc16(c, [&](int nt, float4& v) {
    const float2 f0 = ldg_f2(r0 + nt * 8, v0), f1 = ldg_f2(r1 + nt * 8, v1);
    v = make_float4(f0.x, f0.y, f1.x, f1.y);
  });
}

__device__ __forceinline__ void store_acc_f2(const Acc16& c, float* r0, float* r1, bool v0, bool v1) {
  for_acc16(c, [&](int nt, const float4& v) {
    if (v0) *reinterpret_cast<float2*>(r0 + nt * 8) = make_float2(v.x, v.y);
    if (v1) *reinterpret_cast<float2*>(r1 + nt * 8) = make_float2(v.z, v.w);
  });
}

// Coalesced 128B float4 staging through wb.f[16][PSTR] (0 extra SMEM, 0 bank conflicts!)
__device__ __forceinline__ void stage_f4_to_wb(
    WarpBuf128& wb, const float* __restrict__ src, int base_row, int n, int lane, int row_stride = PF) {
  const int c4 = lane << 2;
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    const int gr = base_row + r;
    *reinterpret_cast<float4*>(&wb.f[r][c4]) =
        (gr < n) ? __ldg(reinterpret_cast<const float4*>(src + (size_t)gr * row_stride + c4))
                 : make_float4(0.f, 0.f, 0.f, 0.f);
  }
  __syncwarp();
}

__device__ __forceinline__ void load_acc_coalesced(
    Acc16& c, WarpBuf128& wb, const float* __restrict__ src, int base_row, int n, int lane, int g, int tig) {
  stage_f4_to_wb(wb, src, base_row, n, lane);
  for_acc16(c, [&](int nt, float4& v) {
    const int col = nt * 8 + 2 * tig;
    const float2 f0 = *reinterpret_cast<const float2*>(&wb.f[g][col]);
    const float2 f1 = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
    v = make_float4(f0.x, f0.y, f1.x, f1.y);
  });
  __syncwarp();
}

template <bool STREAM = false>
__device__ __forceinline__ void store_acc_coalesced(
    const Acc16& c, WarpBuf128& wb, float* __restrict__ dst, int base_row, int n, int lane, int g, int tig,
    int row_stride = PF) {
  for_acc16(c, [&](int nt, const float4& v) {
    const int col = nt * 8 + 2 * tig;
    *reinterpret_cast<float2*>(&wb.f[g][col]) = make_float2(v.x, v.y);
    *reinterpret_cast<float2*>(&wb.f[g + 8][col]) = make_float2(v.z, v.w);
  });
  __syncwarp();
  const int c4 = lane << 2;
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    const int gr = base_row + r;
    if (gr < n) {
      const float4 v = *reinterpret_cast<const float4*>(&wb.f[r][c4]);
      if constexpr (STREAM) __stcs(reinterpret_cast<float4*>(dst + (size_t)gr * row_stride + c4), v);
      else *reinterpret_cast<float4*>(dst + (size_t)gr * row_stride + c4) = v;
    }
  }
  __syncwarp();
}

template <bool WRITE_F16>
__device__ __forceinline__ void store_acc_coalesced_dual(
    const Acc16& c, WarpBuf128& wb, float* __restrict__ dst, __half* __restrict__ dst16,
    int base_row, int n, int lane, int g, int tig) {
  for_acc16(c, [&](int nt, const float4& v) {
    const int col = nt * 8 + 2 * tig;
    *reinterpret_cast<float2*>(&wb.f[g][col]) = make_float2(v.x, v.y);
    *reinterpret_cast<float2*>(&wb.f[g + 8][col]) = make_float2(v.z, v.w);
  });
  __syncwarp();
  const int c4 = lane << 2;
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    const int gr = base_row + r;
    if (gr < n) {
      const float4 v = *reinterpret_cast<const float4*>(&wb.f[r][c4]);
      *reinterpret_cast<float4*>(dst + (size_t)gr * PF + c4) = v;
      if constexpr (WRITE_F16) {
        const __half2 h0 = __floats2half2_rn(v.x, v.y);
        const __half2 h1 = __floats2half2_rn(v.z, v.w);
        *reinterpret_cast<uint2*>(dst16 + (size_t)gr * PF + c4) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
      }
    }
  }
  __syncwarp();
}

template <bool USE_X3>
__device__ __forceinline__ void store_acc_wb(WarpBuf128& wb, int g, int tig, const Acc16& c) {
  for_acc16(c, [&](int nt, const float4& v) {
    const int col = nt * 8 + 2 * tig;
    if constexpr (USE_X3) {
      uint32_t h0, l0, h1, l1;
      split_f16x2(v.x, v.y, h0, l0);
      split_f16x2(v.z, v.w, h1, l1);
      *reinterpret_cast<uint32_t*>(&wb.hi[g][col]) = h0;
      *reinterpret_cast<uint32_t*>(&wb.lo[g][col]) = l0;
      *reinterpret_cast<uint32_t*>(&wb.hi[g + 8][col]) = h1;
      *reinterpret_cast<uint32_t*>(&wb.lo[g + 8][col]) = l1;
    } else {
      __half2 p0 = __floats2half2_rn(v.x, v.y), p1 = __floats2half2_rn(v.z, v.w);
      *reinterpret_cast<uint32_t*>(&wb.hi[g][col]) = *reinterpret_cast<const uint32_t*>(&p0);
      *reinterpret_cast<uint32_t*>(&wb.hi[g + 8][col]) = *reinterpret_cast<const uint32_t*>(&p1);
    }
  });
  __syncwarp();
}

template <bool USE_X3>
__device__ __forceinline__ float2 read_wb_pair(const WarpBuf128& wb, int row, int col) {
  if constexpr (USE_X3) {
    return unsplit_f16x2(*reinterpret_cast<const uint32_t*>(&wb.hi[row][col]),
                         *reinterpret_cast<const uint32_t*>(&wb.lo[row][col]));
  } else {
    return __half22float2(*reinterpret_cast<const __half2*>(&wb.hi[row][col]));
  }
}

// Single-pass N-split FP16x3 GEMM (FULL_CLO=false -> +32 regs, 96 ldmatrix vs 144, -33% SMEM loads!)
// or full single-pass (FULL_CLO=true -> +64 regs, 80 ldmatrix vs 144, -44% SMEM loads!), exact LO_SCALE=2048!
template <bool USE_X3, bool TRANS, bool FULL_CLO = false, bool ACCUM = false>
__device__ __forceinline__ void mm_wb_f128(
    Acc16& out, const WarpBuf128& wb, const __half W_hi[PF][PSTR],
    const __half* __restrict__ W_lo_ptr, int lane) {
  if constexpr (!ACCUM) {
    for_acc16(out, [&](int, float4& v) { v = make_float4(0.f, 0.f, 0.f, 0.f); });
  }
  if constexpr (!USE_X3) {
#pragma unroll 1
    for (int kt = 0; kt < PKT; ++kt) {
      uint32_t ahi[4];
      ldm_a4_f16(ahi, &wb.hi[0][kt * 16], PSTR, lane);
      for_acc16_pair(out, [&](int nt2, float4& v0, float4& v1) {
        uint32_t bhi[4];
        if constexpr (!TRANS) ldm_b4_f16(bhi, &W_hi[nt2 * 8][kt * 16], PSTR, lane);
        else ldm_b4_f16_trans(bhi, &W_hi[kt * 16][nt2 * 8], PSTR, lane);
        mma_f16_4(v0, ahi, bhi[0], bhi[1]);
        mma_f16_4(v1, ahi, bhi[2], bhi[3]);
      });
    }
    return;
  }
  const uint4* wlo_base = reinterpret_cast<const uint4*>(W_lo_ptr);
  if constexpr (FULL_CLO) {
    Acc16 clo;
    for_acc16(clo, [&](int, float4& v) { v = make_float4(0.f, 0.f, 0.f, 0.f); });
#pragma unroll 1
    for (int kt = 0; kt < PKT; ++kt) {
      uint32_t ahi[4], alo[4];
      ldm_a4_f16(ahi, &wb.hi[0][kt * 16], PSTR, lane);
      ldm_a4_f16(alo, &wb.lo[0][kt * 16], PSTR, lane);
      const uint4* wlo_kt = wlo_base + kt * (8 * 32) + lane;
      uint4 bl_cur = __ldg(wlo_kt);
      auto step_pair = [&](int nt2, float4& o0, float4& o1, float4& c0, float4& c1) {
        const int j = nt2 >> 1;
        uint4 bl_nxt = (j + 1 < 8) ? __ldg(wlo_kt + (j + 1) * 32) : bl_cur;
        uint32_t bhi[4];
        if constexpr (!TRANS) ldm_b4_f16(bhi, &W_hi[nt2 * 8][kt * 16], PSTR, lane);
        else ldm_b4_f16_trans(bhi, &W_hi[kt * 16][nt2 * 8], PSTR, lane);
        mma_f16_4(o0, ahi, bhi[0], bhi[1]);     mma_f16_4(o1, ahi, bhi[2], bhi[3]);
        mma_f16_4(c0, alo, bhi[0], bhi[1]);     mma_f16_4(c1, alo, bhi[2], bhi[3]);
        mma_f16_4(c0, ahi, bl_cur.x, bl_cur.y); mma_f16_4(c1, ahi, bl_cur.z, bl_cur.w);
        bl_cur = bl_nxt;
      };
      step_pair(0,  out.v0,  out.v1,  clo.v0,  clo.v1);
      step_pair(2,  out.v2,  out.v3,  clo.v2,  clo.v3);
      step_pair(4,  out.v4,  out.v5,  clo.v4,  clo.v5);
      step_pair(6,  out.v6,  out.v7,  clo.v6,  clo.v7);
      step_pair(8,  out.v8,  out.v9,  clo.v8,  clo.v9);
      step_pair(10, out.v10, out.v11, clo.v10, clo.v11);
      step_pair(12, out.v12, out.v13, clo.v12, clo.v13);
      step_pair(14, out.v14, out.v15, clo.v14, clo.v15);
    }
    for_acc16_2(out, clo, [&](int, float4& o, const float4& c) {
      o.x = fmaf(c.x, INV_LO_SCALE, o.x); o.y = fmaf(c.y, INV_LO_SCALE, o.y);
      o.z = fmaf(c.z, INV_LO_SCALE, o.z); o.w = fmaf(c.w, INV_LO_SCALE, o.w);
    });
  } else {
    // 2-half N-split: loads each W_hi block ONCE (64 ldmatrix total vs 128!), only +32 regs!
    auto run_half = [&](int h_off, float4& o0, float4& o1, float4& o2, float4& o3,
                        float4& o4, float4& o5, float4& o6, float4& o7) {
      float4 c0 = make_float4(0.f, 0.f, 0.f, 0.f), c1 = make_float4(0.f, 0.f, 0.f, 0.f);
      float4 c2 = make_float4(0.f, 0.f, 0.f, 0.f), c3 = make_float4(0.f, 0.f, 0.f, 0.f);
      float4 c4 = make_float4(0.f, 0.f, 0.f, 0.f), c5 = make_float4(0.f, 0.f, 0.f, 0.f);
      float4 c6 = make_float4(0.f, 0.f, 0.f, 0.f), c7 = make_float4(0.f, 0.f, 0.f, 0.f);
      const int j0 = h_off >> 1;
#pragma unroll 1
      for (int kt = 0; kt < PKT; ++kt) {
        uint32_t ahi[4], alo[4];
        ldm_a4_f16(ahi, &wb.hi[0][kt * 16], PSTR, lane);
        ldm_a4_f16(alo, &wb.lo[0][kt * 16], PSTR, lane);
        const uint4* wlo_kt = wlo_base + kt * (8 * 32) + j0 * 32 + lane;
        uint4 bl_cur = __ldg(wlo_kt);
        auto sp = [&](int jj, float4& oa, float4& ob, float4& ca, float4& cb) {
          const int nt2 = h_off + jj * 2;
          uint4 bl_nxt = (jj + 1 < 4) ? __ldg(wlo_kt + (jj + 1) * 32) : bl_cur;
          uint32_t bhi[4];
          if constexpr (!TRANS) ldm_b4_f16(bhi, &W_hi[nt2 * 8][kt * 16], PSTR, lane);
          else ldm_b4_f16_trans(bhi, &W_hi[kt * 16][nt2 * 8], PSTR, lane);
          mma_f16_4(oa, ahi, bhi[0], bhi[1]);     mma_f16_4(ob, ahi, bhi[2], bhi[3]);
          mma_f16_4(ca, alo, bhi[0], bhi[1]);     mma_f16_4(cb, alo, bhi[2], bhi[3]);
          mma_f16_4(ca, ahi, bl_cur.x, bl_cur.y); mma_f16_4(cb, ahi, bl_cur.z, bl_cur.w);
          bl_cur = bl_nxt;
        };
        sp(0, o0, o1, c0, c1);
        sp(1, o2, o3, c2, c3);
        sp(2, o4, o5, c4, c5);
        sp(3, o6, o7, c6, c7);
      }
      auto fold = [](float4& o, const float4& c) {
        o.x = fmaf(c.x, INV_LO_SCALE, o.x); o.y = fmaf(c.y, INV_LO_SCALE, o.y);
        o.z = fmaf(c.z, INV_LO_SCALE, o.z); o.w = fmaf(c.w, INV_LO_SCALE, o.w);
      };
      fold(o0, c0); fold(o1, c1); fold(o2, c2); fold(o3, c3);
      fold(o4, c4); fold(o5, c5); fold(o6, c6); fold(o7, c7);
    };
    run_half(0, out.v0, out.v1, out.v2, out.v3, out.v4, out.v5, out.v6, out.v7);
    run_half(8, out.v8, out.v9, out.v10, out.v11, out.v12, out.v13, out.v14, out.v15);
  }
}

template <bool TAURI_FAST, bool DO_SILU>
__device__ __forceinline__ void apply_norm_fwd(
    Acc16& c, const float* ln_s, const float* ln_b, int do_ln, int rms, int tig,
    float& ir0, float& ir1, float& m0, float& m1) {
  ir0 = 1.f; ir1 = 1.f; m0 = 0.f; m1 = 0.f;
  auto act = [](float x) { if constexpr (DO_SILU) return silu_f(x); else return x; };
  if constexpr (TAURI_FAST) {
    float s0 = 0.f, s1 = 0.f;
    for_acc16(c, [&](int, const float4& v) {
      s0 = fmaf(v.x, v.x, fmaf(v.y, v.y, s0));
      s1 = fmaf(v.z, v.z, fmaf(v.w, v.w, s1));
    });
    ir0 = rsqrtf(sum4(s0) * INV_PF + EPS);
    ir1 = rsqrtf(sum4(s1) * INV_PF + EPS);
    for_acc16(c, [&](int, float4& v) {
      v = make_float4(act(v.x * ir0), act(v.y * ir0), act(v.z * ir1), act(v.w * ir1));
    });
  } else if (do_ln) {
    float s0 = 0.f, s1 = 0.f;
    for_acc16(c, [&](int, const float4& v) {
      s0 = fmaf(v.x, v.x, fmaf(v.y, v.y, s0));
      s1 = fmaf(v.z, v.z, fmaf(v.w, v.w, s1));
      if (!rms) { m0 += v.x + v.y; m1 += v.z + v.w; }
    });
    s0 = sum4(s0) * INV_PF; s1 = sum4(s1) * INV_PF;
    if (rms) {
      ir0 = rsqrtf(s0 + EPS); ir1 = rsqrtf(s1 + EPS);
      for_acc16(c, [&](int, float4& v) {
        v = make_float4(act(v.x * ir0), act(v.y * ir0), act(v.z * ir1), act(v.w * ir1));
      });
    } else {
      m0 = sum4(m0) * INV_PF; m1 = sum4(m1) * INV_PF;
      ir0 = rsqrtf(fmaxf(s0 - m0 * m0, 0.f) + EPS);
      ir1 = rsqrtf(fmaxf(s1 - m1 * m1, 0.f) + EPS);
      for_acc16(c, [&](int nt, float4& v) {
        const int col = nt * 8 + 2 * tig;
        const float2 sc = *reinterpret_cast<const float2*>(&ln_s[col]);
        const float2 bi = *reinterpret_cast<const float2*>(&ln_b[col]);
        v = make_float4(act(fmaf((v.x - m0) * ir0, sc.x, bi.x)), act(fmaf((v.y - m0) * ir0, sc.y, bi.y)),
                        act(fmaf((v.z - m1) * ir1, sc.x, bi.x)), act(fmaf((v.w - m1) * ir1, sc.y, bi.y)));
      });
    }
  } else if constexpr (DO_SILU) {
    for_acc16(c, [&](int, float4& v) { v = make_float4(silu_f(v.x), silu_f(v.y), silu_f(v.z), silu_f(v.w)); });
  }
}

template <bool TAURI_FAST>
__device__ __forceinline__ void eval_xn1(
    float2& x0, float2& x1, const float* ln_s, const float* ln_b, int do_ln, int rms, int col,
    float ir0, float ir1, float m0, float m1) {
  if constexpr (TAURI_FAST) {
    x0.x *= ir0; x0.y *= ir0; x1.x *= ir1; x1.y *= ir1;
  } else if (do_ln) {
    if (rms) {
      x0.x *= ir0; x0.y *= ir0; x1.x *= ir1; x1.y *= ir1;
    } else {
      const float2 sc = *reinterpret_cast<const float2*>(&ln_s[col]);
      const float2 bi = *reinterpret_cast<const float2*>(&ln_b[col]);
      x0.x = fmaf((x0.x - m0) * ir0, sc.x, bi.x); x0.y = fmaf((x0.y - m0) * ir0, sc.y, bi.y);
      x1.x = fmaf((x1.x - m1) * ir1, sc.x, bi.x); x1.y = fmaf((x1.y - m1) * ir1, sc.y, bi.y);
    }
  }
}

template <typename SmT>
__device__ __forceinline__ void compute_eu(const Acc16& c, SmT& sm, int lr0, int lr1, int tig) {
#pragma unroll
  for (int d = 0; d < PND; ++d) {
    float acc0 = 0.f, acc1 = 0.f;
    for_acc16(c, [&](int nt, const float4& v) {
      const int col = nt * 8 + 2 * tig;
      acc0 = fmaf(v.x, sm.Wxe[col][d], fmaf(v.y, sm.Wxe[col + 1][d], acc0));
      acc1 = fmaf(v.z, sm.Wxe[col][d], fmaf(v.w, sm.Wxe[col + 1][d], acc1));
    });
    acc0 = sum4(acc0) + sm.be[d];
    acc1 = sum4(acc1) + sm.be[d];
#pragma unroll
    for (int k = 0; k < PND; ++k) {
      acc0 = fmaf(sm.l0[lr0][k], sm.Wee[k][d], acc0);
      acc1 = fmaf(sm.l0[lr1][k], sm.Wee[k][d], acc1);
    }
    if (tig == 0) { sm.eu[lr0][d] = acc0; sm.eu[lr1][d] = acc1; }
  }
}

template <bool USE_X3, typename SmT>
__device__ __forceinline__ void add_exchange_s(
    Acc16& c, const WarpBuf128& wb, const SmT& sm, int lr0, int lr1, int g, int tig) {
  const float l0_00 = sm.l0[lr0][0], l0_01 = sm.l0[lr0][1], l0_02 = sm.l0[lr0][2], l0_03 = sm.l0[lr0][3];
  const float l0_10 = sm.l0[lr1][0], l0_11 = sm.l0[lr1][1], l0_12 = sm.l0[lr1][2], l0_13 = sm.l0[lr1][3];
  for_acc16(c, [&](int nt, float4& v) {
    const int col = nt * 8 + 2 * tig;
    const float2 b = *reinterpret_cast<const float2*>(&sm.bs[col]);
    const float2 xm0 = read_wb_pair<USE_X3>(wb, g, col);
    const float2 xm1 = read_wb_pair<USE_X3>(wb, g + 8, col);
    const float2 w0 = *reinterpret_cast<const float2*>(&sm.Wes[0][col]);
    const float2 w1 = *reinterpret_cast<const float2*>(&sm.Wes[1][col]);
    const float2 w2 = *reinterpret_cast<const float2*>(&sm.Wes[2][col]);
    const float2 w3 = *reinterpret_cast<const float2*>(&sm.Wes[3][col]);
    v = make_float4(
        fmaf(l0_03, w3.x, fmaf(l0_02, w2.x, fmaf(l0_01, w1.x, fmaf(l0_00, w0.x, v.x + b.x + xm0.x)))),
        fmaf(l0_03, w3.y, fmaf(l0_02, w2.y, fmaf(l0_01, w1.y, fmaf(l0_00, w0.y, v.y + b.y + xm0.y)))),
        fmaf(l0_13, w3.x, fmaf(l0_12, w2.x, fmaf(l0_11, w1.x, fmaf(l0_10, w0.x, v.z + b.x + xm1.x)))),
        fmaf(l0_13, w3.y, fmaf(l0_12, w2.y, fmaf(l0_11, w1.y, fmaf(l0_10, w0.y, v.w + b.y + xm1.y)))));
  });
}

template <bool USE_X3, bool TAURI_FAST>
__global__ void __launch_bounds__(PNW_F * 32, 1) fused_post_fwd_f128(PostParams p) {
  extern __shared__ uint8_t raw[];
  auto& sm = *reinterpret_cast<PostFwdSmem*>(raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  load_post_once<PNW_F * 32>(sm, p, tid);

  const int total_tiles = (p.n + PBT_F - 1) / PBT_F;
  WarpBuf128& wb = sm.wb[warp];
  const __half *W1_lo = p.W_lo, *W2_lo = W1_lo + PF * PF, *Wxs_lo = W2_lo + PF * PF;

  for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const int base_row = tile * PBT_F + warp * 16;
    const int r0 = base_row + g, r1 = r0 + 8, lr0 = warp * 16 + g, lr1 = lr0 + 8;
    const bool v0 = r0 < p.n, v1 = r1 < p.n;
    const float *x1_r0 = p.x1 + (size_t)r0 * PF + 2 * tig, *x1_r1 = p.x1 + (size_t)r1 * PF + 2 * tig;

    {
      // 4-way parallel float2 ev load -> SMEM cache + 4-way norm across tig=0..3
      float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
      const int m_base = tig * 6;
#pragma unroll
      for (int k2 = 0; k2 < 6; k2 += 2) {
        const int m = m_base + k2;
        const float2 e0_2 = ldg_f2(p.ev1 + (size_t)r0 * PM + m, v0);
        const float2 e1_2 = ldg_f2(p.ev1 + (size_t)r1 * PM + m, v1);
        *reinterpret_cast<float2*>(&sm.ev[lr0][m]) = e0_2;
        *reinterpret_cast<float2*>(&sm.ev[lr1][m]) = e1_2;
        const float e0s[2] = {e0_2.x, e0_2.y}, e1s[2] = {e1_2.x, e1_2.y};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int d = sm.mdeg[m + i];
          const float e0 = e0s[i], e1 = e1s[i];
          if (d == 0) { a0 = fmaf(e0, e0, a0); b0 = fmaf(e1, e1, b0); }
          else if (d == 1) { a1 = fmaf(e0, e0, a1); b1 = fmaf(e1, e1, b1); }
          else if (d == 2) { a2 = fmaf(e0, e0, a2); b2 = fmaf(e1, e1, b2); }
          else { a3 = fmaf(e0, e0, a3); b3 = fmaf(e1, e1, b3); }
        }
      }
      a0 = sum4(a0); a1 = sum4(a1); a2 = sum4(a2); a3 = sum4(a3);
      b0 = sum4(b0); b1 = sum4(b1); b2 = sum4(b2); b3 = sum4(b3);
      if (tig == 0) {
        const float sa[4] = {a0, a1, a2, a3}, sb[4] = {b0, b1, b2, b3};
#pragma unroll
        for (int d = 0; d < PND; ++d) {
          float al0, fp0, rc0, al1, fp1, rc1;
          ev_cap_eval_f(sa[d], p.cap_pre, p.cap_w, al0, fp0, rc0);
          ev_cap_eval_f(sb[d], p.cap_pre, p.cap_w, al1, fp1, rc1);
          sm.l0[lr0][d] = rc0 * sm.cdeg[d]; sm.a1[lr0][d] = al0;
          sm.l0[lr1][d] = rc1 * sm.cdeg[d]; sm.a1[lr1][d] = al1;
        }
      }
    }
    __syncwarp();

    Acc16 c;
    float ln1_ir0, ln1_ir1, ln1_m0, ln1_m1;
    load_acc_coalesced(c, wb, p.x1, base_row, p.n, lane, g, tig);
    apply_norm_fwd<TAURI_FAST, true>(c, sm.ln1_s, sm.ln1_b, p.ln1, p.rms_norm, tig, ln1_ir0, ln1_ir1, ln1_m0, ln1_m1);
    store_acc_wb<USE_X3>(wb, g, tig, c);

    // 1. h1 = silu(h0 @ W1 + b1)
    mm_wb_f128<USE_X3, false>(c, wb, sm.W1_T, W1_lo, lane);
    for_acc16(c, [&](int nt, float4& v) {
      const float2 b = *reinterpret_cast<const float2*>(&sm.b1[nt * 8 + 2 * tig]);
      v = make_float4(silu_f(v.x + b.x), silu_f(v.y + b.y), silu_f(v.z + b.x), silu_f(v.w + b.y));
    });
    store_acc_wb<USE_X3>(wb, g, tig, c);

    // 2. x_mlp = h1 @ W2 + b2 + x_n1
    mm_wb_f128<USE_X3, false>(c, wb, sm.W2_T, W2_lo, lane);
    for_acc16(c, [&](int nt, float4& v) {
      const int col = nt * 8 + 2 * tig;
      const float2 b = *reinterpret_cast<const float2*>(&sm.b2[col]);
      float2 x0 = ldg_f2(x1_r0 + nt * 8, v0), x1 = ldg_f2(x1_r1 + nt * 8, v1);
      eval_xn1<TAURI_FAST>(x0, x1, sm.ln1_s, sm.ln1_b, p.ln1, p.rms_norm, col, ln1_ir0, ln1_ir1, ln1_m0, ln1_m1);
      v.x += b.x + x0.x; v.y += b.y + x0.y; v.z += b.x + x1.x; v.w += b.y + x1.y;
    });

    // 3. Exchange eu -> y_ev (4-way parallel float2 across tig=0..3)
    compute_eu(c, sm, lr0, lr1, tig);
    if (tig == 0) {
#pragma unroll
      for (int d = 0; d < PND; ++d) {
        const float ic = 1.f / sm.cdeg[d];
        sm.eu[lr0][d] = ev_cap_post_eff_f(sm.eu[lr0][d], sm.a1[lr0][d], sm.l0[lr0][d] * ic, p.cap_post, p.cap_w);
        sm.eu[lr1][d] = ev_cap_post_eff_f(sm.eu[lr1][d], sm.a1[lr1][d], sm.l0[lr1][d] * ic, p.cap_post, p.cap_w);
      }
    }
    __syncwarp();
    {
      const int m_base = tig * 6;
      auto write_ev_fwd = [&](int r, int lr) {
        float* dst = p.y_ev + (size_t)r * PM;
#pragma unroll
        for (int k2 = 0; k2 < 6; k2 += 2) {
          const int m = m_base + k2;
          const float2 ev = *reinterpret_cast<const float2*>(&sm.ev[lr][m]);
          *reinterpret_cast<float2*>(dst + m) = make_float2(
              ev.x * sm.eu[lr][sm.mdeg[m]], ev.y * sm.eu[lr][sm.mdeg[m + 1]]);
        }
      };
      if (v0) write_ev_fwd(r0, lr0);
      if (v1) write_ev_fwd(r1, lr1);
    }

    // 4. x_out = x_mlp + x_mlp @ Wxs + bs + l0 @ Wes -> LN2 -> y_x
    store_acc_wb<USE_X3>(wb, g, tig, c);
    mm_wb_f128<USE_X3, false>(c, wb, sm.Wxs_T, Wxs_lo, lane);
    add_exchange_s<USE_X3>(c, wb, sm, lr0, lr1, g, tig);
    if constexpr (!TAURI_FAST) {
      float dummy0, dummy1, dm0, dm1;
      apply_norm_fwd<false, false>(c, sm.ln2_s, sm.ln2_b, p.ln2, p.rms_norm, tig, dummy0, dummy1, dm0, dm1);
    }
    __syncwarp();
    store_acc_coalesced(c, wb, p.y_x, base_row, p.n, lane, g, tig);
  }
}

template <bool USE_X3, bool TAURI_FAST>
__global__ void __launch_bounds__(PNW_B * 32, 1) fused_post_bwd_f128(PostParams p) {
  extern __shared__ uint8_t raw[];
  auto& sm = *reinterpret_cast<PostBwdSmem*>(raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  load_post_once<PNW_B * 32>(sm, p, tid);

  const int total_tiles = (p.n + PBT_B - 1) / PBT_B;
  WarpBuf128& wb = sm.wb[warp];
  float (*z1_w)[PF_STR] = &sm.sm_z1[warp * 16];
  const __half *W1_lo = p.W_lo + 0 * PF * PF, *W2_lo = p.W_lo + 1 * PF * PF, *Wxs_lo = p.W_lo + 2 * PF * PF;
  const __half *W1T_lo = p.W_lo + 3 * PF * PF, *W2T_lo = p.W_lo + 4 * PF * PF, *WxsT_lo = p.W_lo + 5 * PF * PF;

  for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const int base_row = tile * PBT_B + warp * 16;
    const int r0 = base_row + g, r1 = r0 + 8, lr0 = warp * 16 + g, lr1 = lr0 + 8;
    const bool v0 = r0 < p.n, v1 = r1 < p.n;
    const float *x1_r0 = p.x1 + (size_t)r0 * PF + 2 * tig, *x1_r1 = p.x1 + (size_t)r1 * PF + 2 * tig;
    const float *gx_r0 = p.gx_out + (size_t)r0 * PF + 2 * tig, *gx_r1 = p.gx_out + (size_t)r1 * PF + 2 * tig;

    {
      // 4-way parallel float2 loads across tig=0..3 (4x faster than serial tig==0!)
      float la0 = 0.f, la1 = 0.f, la2 = 0.f, la3 = 0.f, lb0 = 0.f, lb1 = 0.f, lb2 = 0.f, lb3 = 0.f;
      float ga0 = 0.f, ga1 = 0.f, ga2 = 0.f, ga3 = 0.f, gb0 = 0.f, gb1 = 0.f, gb2 = 0.f, gb3 = 0.f;
      const int m_base = tig * 6;
#pragma unroll
      for (int k2 = 0; k2 < 6; k2 += 2) {
        const int m = m_base + k2;
        const float2 e0_2 = ldg_f2(p.ev1 + (size_t)r0 * PM + m, v0);
        const float2 e1_2 = ldg_f2(p.ev1 + (size_t)r1 * PM + m, v1);
        const float2 g0_2 = ldg_f2(p.gev_out + (size_t)r0 * PM + m, v0);
        const float2 g1_2 = ldg_f2(p.gev_out + (size_t)r1 * PM + m, v1);
        const float e0s[2] = {e0_2.x, e0_2.y}, e1s[2] = {e1_2.x, e1_2.y};
        const float g0s[2] = {g0_2.x, g0_2.y}, g1s[2] = {g1_2.x, g1_2.y};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int d = sm.mdeg[m + i];
          const float e0 = e0s[i], e1 = e1s[i], g0 = g0s[i], g1 = g1s[i];
          if (d == 0) { la0 = fmaf(e0, e0, la0); lb0 = fmaf(e1, e1, lb0); ga0 = fmaf(g0, e0, ga0); gb0 = fmaf(g1, e1, gb0); }
          else if (d == 1) { la1 = fmaf(e0, e0, la1); lb1 = fmaf(e1, e1, lb1); ga1 = fmaf(g0, e0, ga1); gb1 = fmaf(g1, e1, gb1); }
          else if (d == 2) { la2 = fmaf(e0, e0, la2); lb2 = fmaf(e1, e1, lb2); ga2 = fmaf(g0, e0, ga2); gb2 = fmaf(g1, e1, gb2); }
          else { la3 = fmaf(e0, e0, la3); lb3 = fmaf(e1, e1, lb3); ga3 = fmaf(g0, e0, ga3); gb3 = fmaf(g1, e1, gb3); }
        }
      }
      la0 = sum4(la0); la1 = sum4(la1); la2 = sum4(la2); la3 = sum4(la3);
      lb0 = sum4(lb0); lb1 = sum4(lb1); lb2 = sum4(lb2); lb3 = sum4(lb3);
      ga0 = sum4(ga0); ga1 = sum4(ga1); ga2 = sum4(ga2); ga3 = sum4(ga3);
      gb0 = sum4(gb0); gb1 = sum4(gb1); gb2 = sum4(gb2); gb3 = sum4(gb3);
      if (tig == 0) {
        const float sa[4] = {la0, la1, la2, la3}, sb[4] = {lb0, lb1, lb2, lb3};
#pragma unroll
        for (int d = 0; d < PND; ++d) {
          float al0, fp0, rc0, al1, fp1, rc1;
          ev_cap_eval_f(sa[d], p.cap_pre, p.cap_w, al0, fp0, rc0);
          ev_cap_eval_f(sb[d], p.cap_pre, p.cap_w, al1, fp1, rc1);
          sm.s0[lr0][d] = sa[d]; sm.l0[lr0][d] = rc0 * sm.cdeg[d];
          sm.s0[lr1][d] = sb[d]; sm.l0[lr1][d] = rc1 * sm.cdeg[d];
        }
        sm.geu[lr0][0] = ga0; sm.geu[lr1][0] = gb0; sm.geu[lr0][1] = ga1; sm.geu[lr1][1] = gb1;
        sm.geu[lr0][2] = ga2; sm.geu[lr1][2] = gb2; sm.geu[lr0][3] = ga3; sm.geu[lr1][3] = gb3;
      }
    }

    Acc16 c;
    float ln1_ir0, ln1_ir1, ln1_m0, ln1_m1;
    load_acc_coalesced(c, wb, p.x1, base_row, p.n, lane, g, tig);
    apply_norm_fwd<TAURI_FAST, true>(c, sm.ln1_s, sm.ln1_b, p.ln1, p.rms_norm, tig, ln1_ir0, ln1_ir1, ln1_m0, ln1_m1);
    store_acc_wb<USE_X3>(wb, g, tig, c);

    // 1. z1 = h0 @ W1 + b1 -> z1_w, h1 = silu(z1) -> wb
    mm_wb_f128<USE_X3, false>(c, wb, sm.W1_T, W1_lo, lane);
    for_acc16(c, [&](int nt, float4& v) {
      const int col = nt * 8 + 2 * tig;
      const float2 b = *reinterpret_cast<const float2*>(&sm.b1[col]);
      const float z00 = v.x + b.x, z01 = v.y + b.y, z10 = v.z + b.x, z11 = v.w + b.y;
      *reinterpret_cast<float2*>(&z1_w[g][col]) = make_float2(z00, z01);
      *reinterpret_cast<float2*>(&z1_w[g + 8][col]) = make_float2(z10, z11);
      v = make_float4(silu_f(z00), silu_f(z01), silu_f(z10), silu_f(z11));
    });
    store_acc_wb<USE_X3>(wb, g, tig, c);

    // 2. x_mlp = x_n1 + h1 @ W2 + b2, compute eu
    mm_wb_f128<USE_X3, false>(c, wb, sm.W2_T, W2_lo, lane);
    for_acc16(c, [&](int nt, float4& v) {
      const int col = nt * 8 + 2 * tig;
      const float2 b = *reinterpret_cast<const float2*>(&sm.b2[col]);
      float2 x0 = ldg_f2(x1_r0 + nt * 8, v0), x1 = ldg_f2(x1_r1 + nt * 8, v1);
      eval_xn1<TAURI_FAST>(x0, x1, sm.ln1_s, sm.ln1_b, p.ln1, p.rms_norm, col, ln1_ir0, ln1_ir1, ln1_m0, ln1_m1);
      v.x += b.x + x0.x; v.y += b.y + x0.y; v.z += b.x + x1.x; v.w += b.y + x1.y;
    });
    compute_eu(c, sm, lr0, lr1, tig);

    // 3. gx_pre2 (TAURI_FAST skips Wxs fwd completely because ln2=False)
    if constexpr (TAURI_FAST) {
      __syncwarp();
      load_acc_coalesced(c, wb, p.gx_out, base_row, p.n, lane, g, tig);
    } else if (p.ln2) {
      store_acc_wb<USE_X3>(wb, g, tig, c);
      mm_wb_f128<USE_X3, false>(c, wb, sm.Wxs_T, Wxs_lo, lane);
      add_exchange_s<USE_X3>(c, wb, sm, lr0, lr1, g, tig);
      float s0 = 0.f, s1 = 0.f, m0 = 0.f, m1 = 0.f;
      for_acc16(c, [&](int, const float4& v) {
        s0 = fmaf(v.x, v.x, fmaf(v.y, v.y, s0)); s1 = fmaf(v.z, v.z, fmaf(v.w, v.w, s1));
        if (!p.rms_norm) { m0 += v.x + v.y; m1 += v.z + v.w; }
      });
      s0 = sum4(s0) * INV_PF; s1 = sum4(s1) * INV_PF;
      __syncwarp();
      stage_f4_to_wb(wb, p.gx_out, base_row, p.n, lane);
      if (p.rms_norm) {
        const float ir0 = rsqrtf(s0 + EPS), ir1 = rsqrtf(s1 + EPS);
        float d0 = 0.f, d1 = 0.f;
        for_acc16(c, [&](int nt, const float4& v) {
          const int col = nt * 8 + 2 * tig;
          const float2 g0 = *reinterpret_cast<const float2*>(&wb.f[g][col]);
          const float2 g1 = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
          d0 = fmaf(g0.x, v.x, fmaf(g0.y, v.y, d0)); d1 = fmaf(g1.x, v.z, fmaf(g1.y, v.w, d1));
        });
        const float k0 = sum4(d0) * INV_PF * ir0 * ir0, k1 = sum4(d1) * INV_PF * ir1 * ir1;
        for_acc16(c, [&](int nt, float4& v) {
          const int col = nt * 8 + 2 * tig;
          const float2 g0 = *reinterpret_cast<const float2*>(&wb.f[g][col]);
          const float2 g1 = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
          v = make_float4(ir0 * (g0.x - v.x * k0), ir0 * (g0.y - v.y * k0),
                          ir1 * (g1.x - v.z * k1), ir1 * (g1.y - v.w * k1));
        });
      } else {
        m0 = sum4(m0) * INV_PF; m1 = sum4(m1) * INV_PF;
        const float ir0 = rsqrtf(fmaxf(s0 - m0 * m0, 0.f) + EPS), ir1 = rsqrtf(fmaxf(s1 - m1 * m1, 0.f) + EPS);
        float dm0 = 0.f, dm1 = 0.f, dv0 = 0.f, dv1 = 0.f;
        for_acc16(c, [&](int nt, const float4& v) {
          const int col = nt * 8 + 2 * tig;
          const float2 sc = *reinterpret_cast<const float2*>(&sm.ln2_s[col]);
          const float2 g0 = *reinterpret_cast<const float2*>(&wb.f[g][col]);
          const float2 g1 = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
          const float a0x = g0.x * sc.x, a0y = g0.y * sc.y, a1x = g1.x * sc.x, a1y = g1.y * sc.y;
          dm0 += a0x + a0y; dm1 += a1x + a1y;
          dv0 = fmaf(a0x, v.x - m0, fmaf(a0y, v.y - m0, dv0));
          dv1 = fmaf(a1x, v.z - m1, fmaf(a1y, v.w - m1, dv1));
        });
        dm0 = sum4(dm0) * INV_PF; dm1 = sum4(dm1) * INV_PF;
        dv0 = sum4(dv0) * INV_PF * ir0 * ir0; dv1 = sum4(dv1) * INV_PF * ir1 * ir1;
        for_acc16(c, [&](int nt, float4& v) {
          const int col = nt * 8 + 2 * tig;
          const float2 sc = *reinterpret_cast<const float2*>(&sm.ln2_s[col]);
          const float2 g0 = *reinterpret_cast<const float2*>(&wb.f[g][col]);
          const float2 g1 = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
          v = make_float4(ir0 * (g0.x * sc.x - dm0 - (v.x - m0) * dv0), ir0 * (g0.y * sc.y - dm0 - (v.y - m0) * dv0),
                          ir1 * (g1.x * sc.x - dm1 - (v.z - m1) * dv1), ir1 * (g1.y * sc.y - dm1 - (v.w - m1) * dv1));
        });
      }
    } else {
      __syncwarp();
      load_acc_coalesced(c, wb, p.gx_out, base_row, p.n, lane, g, tig);
    }

    // Exchange bwd: ev-cap chain rule -> gl0 -> y_ev (sm.l0 is dead after LN2 recompute above)
    if (tig == 0) {
#pragma unroll
      for (int d = 0; d < PND; ++d) {
        float g0, a0, b0, c10, g1, a1, b1, c11;
        ev_cap_bwd_f(sm.s0[lr0][d], sm.geu[lr0][d], sm.eu[lr0][d], p.cap_pre, p.cap_post, p.cap_w, g0, a0, b0, c10);
        ev_cap_bwd_f(sm.s0[lr1][d], sm.geu[lr1][d], sm.eu[lr1][d], p.cap_pre, p.cap_post, p.cap_w, g1, a1, b1, c11);
        sm.geu[lr0][d] = g0; sm.eu[lr0][d] = a0; sm.s0[lr0][d] = b0; sm.l0[lr0][d] = c10;
        sm.geu[lr1][d] = g1; sm.eu[lr1][d] = a1; sm.s0[lr1][d] = b1; sm.l0[lr1][d] = c11;
      }
    }
    __syncwarp();
#pragma unroll
    for (int k = 0; k < PND; ++k) {
      float acc0 = 0.f, acc1 = 0.f;
      for_acc16(c, [&](int nt, const float4& v) {
        const float2 w = *reinterpret_cast<const float2*>(&sm.Wes[k][nt * 8 + 2 * tig]);
        acc0 = fmaf(v.x, w.x, fmaf(v.y, w.y, acc0)); acc1 = fmaf(v.z, w.x, fmaf(v.w, w.y, acc1));
      });
      acc0 = sum4(acc0); acc1 = sum4(acc1);
#pragma unroll
      for (int d = 0; d < PND; ++d) {
        acc0 = fmaf(sm.geu[lr0][d], sm.Wee[k][d], acc0);
        acc1 = fmaf(sm.geu[lr1][d], sm.Wee[k][d], acc1);
      }
      if (tig == 0) {
        sm.gl0[lr0][k] = fmaf(sm.l0[lr0][k], acc0 * sm.cdeg[k], sm.s0[lr0][k]);
        sm.gl0[lr1][k] = fmaf(sm.l0[lr1][k], acc1 * sm.cdeg[k], sm.s0[lr1][k]);
      }
    }
    __syncwarp();
    {
      // 4-way parallel float2 y_ev write across tig=0..3
      const int m_base = tig * 6;
      auto write_ev = [&](int r, int lr) {
        float* dst = p.y_ev + (size_t)r * PM;
#pragma unroll
        for (int k2 = 0; k2 < 6; k2 += 2) {
          const int m = m_base + k2;
          const int d0 = sm.mdeg[m], d1 = sm.mdeg[m + 1];
          const float2 gv = __ldg(reinterpret_cast<const float2*>(p.gev_out + (size_t)r * PM + m));
          const float2 ev = __ldg(reinterpret_cast<const float2*>(p.ev1 + (size_t)r * PM + m));
          const float o0 = fmaf(gv.x, sm.eu[lr][d0], ev.x * sm.gl0[lr][d0]);
          const float o1 = fmaf(gv.y, sm.eu[lr][d1], ev.y * sm.gl0[lr][d1]);
          *reinterpret_cast<float2*>(dst + m) = make_float2(o0, o1);
        }
      };
      if (v0) write_ev(r0, lr0);
      if (v1) write_ev(r1, lr1);
    }

    // 4. g_x_mlp = gx_pre2 + gx_pre2 @ Wxs.T + geu @ Wxe.T
    store_acc_wb<USE_X3>(wb, g, tig, c);
    mm_wb_f128<USE_X3, true>(c, wb, sm.Wxs_T, WxsT_lo, lane);
    const float ge00 = sm.geu[lr0][0], ge01 = sm.geu[lr0][1], ge02 = sm.geu[lr0][2], ge03 = sm.geu[lr0][3];
    const float ge10 = sm.geu[lr1][0], ge11 = sm.geu[lr1][1], ge12 = sm.geu[lr1][2], ge13 = sm.geu[lr1][3];
    for_acc16(c, [&](int nt, float4& v) {
      const int col = nt * 8 + 2 * tig;
      const float2 gp0 = read_wb_pair<USE_X3>(wb, g, col), gp1 = read_wb_pair<USE_X3>(wb, g + 8, col);
      v = make_float4(
          fmaf(ge03, sm.Wxe[col][3], fmaf(ge02, sm.Wxe[col][2], fmaf(ge01, sm.Wxe[col][1], fmaf(ge00, sm.Wxe[col][0], v.x + gp0.x)))),
          fmaf(ge03, sm.Wxe[col + 1][3], fmaf(ge02, sm.Wxe[col + 1][2], fmaf(ge01, sm.Wxe[col + 1][1], fmaf(ge00, sm.Wxe[col + 1][0], v.y + gp0.y)))),
          fmaf(ge13, sm.Wxe[col][3], fmaf(ge12, sm.Wxe[col][2], fmaf(ge11, sm.Wxe[col][1], fmaf(ge10, sm.Wxe[col][0], v.z + gp1.x)))),
          fmaf(ge13, sm.Wxe[col + 1][3], fmaf(ge12, sm.Wxe[col + 1][2], fmaf(ge11, sm.Wxe[col + 1][1], fmaf(ge10, sm.Wxe[col + 1][0], v.w + gp1.y)))));
    });

    // 5. g_z1 = (g_x_mlp @ W2.T) * dsilu(z1); save g_x_mlp -> z1_w
    store_acc_wb<USE_X3>(wb, g, tig, c);
    mm_wb_f128<USE_X3, true>(c, wb, sm.W2_T, W2T_lo, lane);
    for_acc16(c, [&](int nt, float4& v) {
      const int col = nt * 8 + 2 * tig;
      const float2 z0 = *reinterpret_cast<const float2*>(&z1_w[g][col]);
      const float2 z1 = *reinterpret_cast<const float2*>(&z1_w[g + 8][col]);
      *reinterpret_cast<float2*>(&z1_w[g][col]) = read_wb_pair<USE_X3>(wb, g, col);
      *reinterpret_cast<float2*>(&z1_w[g + 8][col]) = read_wb_pair<USE_X3>(wb, g + 8, col);
      v = make_float4(v.x * dsilu_f(z0.x), v.y * dsilu_f(z0.y), v.z * dsilu_f(z1.x), v.w * dsilu_f(z1.y));
    });
    store_acc_wb<USE_X3>(wb, g, tig, c);

    // 6. g_x_n1 = g_x_mlp + (g_z1 @ W1.T) * dsilu(x_n1) -> LN1 bwd -> y_x
    mm_wb_f128<USE_X3, true>(c, wb, sm.W1_T, W1T_lo, lane);
    __syncwarp();
    stage_f4_to_wb(wb, p.x1, base_row, p.n, lane);
    float dot0_fused = 0.f, dot1_fused = 0.f;
    for_acc16(c, [&](int nt, float4& v) {
      const int col = nt * 8 + 2 * tig;
      const float2 xm0 = *reinterpret_cast<const float2*>(&z1_w[g][col]);
      const float2 xm1 = *reinterpret_cast<const float2*>(&z1_w[g + 8][col]);
      const float2 x0_raw = *reinterpret_cast<const float2*>(&wb.f[g][col]);
      const float2 x1_raw = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
      float2 x0 = x0_raw, x1 = x1_raw;
      eval_xn1<TAURI_FAST>(x0, x1, sm.ln1_s, sm.ln1_b, p.ln1, p.rms_norm, col, ln1_ir0, ln1_ir1, ln1_m0, ln1_m1);
      v = make_float4(xm0.x + v.x * dsilu_f(x0.x), xm0.y + v.y * dsilu_f(x0.y),
                      xm1.x + v.z * dsilu_f(x1.x), xm1.y + v.w * dsilu_f(x1.y));
      if (TAURI_FAST || (p.ln1 && p.rms_norm)) {
        dot0_fused = fmaf(v.x, x0_raw.x, fmaf(v.y, x0_raw.y, dot0_fused));
        dot1_fused = fmaf(v.z, x1_raw.x, fmaf(v.w, x1_raw.y, dot1_fused));
      }
    });
    if (TAURI_FAST || (p.ln1 && p.rms_norm)) {
      const float k0 = sum4(dot0_fused) * INV_PF * ln1_ir0 * ln1_ir0, k1 = sum4(dot1_fused) * INV_PF * ln1_ir1 * ln1_ir1;
      for_acc16(c, [&](int nt, float4& v) {
        const int col = nt * 8 + 2 * tig;
        const float2 x0 = *reinterpret_cast<const float2*>(&wb.f[g][col]);
        const float2 x1 = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
        v = make_float4(ln1_ir0 * (v.x - x0.x * k0), ln1_ir0 * (v.y - x0.y * k0),
                        ln1_ir1 * (v.z - x1.x * k1), ln1_ir1 * (v.w - x1.y * k1));
      });
    } else if (p.ln1) {
      float dm0 = 0.f, dm1 = 0.f, dv0 = 0.f, dv1 = 0.f;
      for_acc16(c, [&](int nt, const float4& v) {
        const int col = nt * 8 + 2 * tig;
        const float2 sc = *reinterpret_cast<const float2*>(&sm.ln1_s[col]);
        const float2 x0 = *reinterpret_cast<const float2*>(&wb.f[g][col]);
        const float2 x1 = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
        const float a0x = v.x * sc.x, a0y = v.y * sc.y, a1x = v.z * sc.x, a1y = v.w * sc.y;
        dm0 += a0x + a0y; dm1 += a1x + a1y;
        dv0 = fmaf(a0x, x0.x - ln1_m0, fmaf(a0y, x0.y - ln1_m0, dv0));
        dv1 = fmaf(a1x, x1.x - ln1_m1, fmaf(a1y, x1.y - ln1_m1, dv1));
      });
      dm0 = sum4(dm0) * INV_PF; dm1 = sum4(dm1) * INV_PF;
      dv0 = sum4(dv0) * INV_PF * ln1_ir0 * ln1_ir0; dv1 = sum4(dv1) * INV_PF * ln1_ir1 * ln1_ir1;
      for_acc16(c, [&](int nt, float4& v) {
        const int col = nt * 8 + 2 * tig;
        const float2 sc = *reinterpret_cast<const float2*>(&sm.ln1_s[col]);
        const float2 x0 = *reinterpret_cast<const float2*>(&wb.f[g][col]);
        const float2 x1 = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
        v = make_float4(ln1_ir0 * (v.x * sc.x - dm0 - (x0.x - ln1_m0) * dv0),
                        ln1_ir0 * (v.y * sc.y - dm0 - (x0.y - ln1_m0) * dv0),
                        ln1_ir1 * (v.z * sc.x - dm1 - (x1.x - ln1_m1) * dv1),
                        ln1_ir1 * (v.w * sc.y - dm1 - (x1.y - ln1_m1) * dv1));
      });
    }
    __syncwarp();
    store_acc_coalesced(c, wb, p.y_x, base_row, p.n, lane, g, tig);
  }
}

using F16Buf = ffi::Buffer<ffi::F16>;

template <bool USE_X3>
static ffi::Error FusedPostFwdImpl(
    cudaStream_t stream, F32 x1, F32 ev1, F16Buf W_hi, F16Buf W_lo, F32 b1, F32 b2, F32 Wex, F32 bex,
    F32 ln1_s, F32 ln1_b, F32 ln2_s, F32 ln2_b, S32 mdeg, F32 cdeg,
    RF32 y_x, RF32 y_ev, int64_t ln1, int64_t ln2, int64_t rms_norm,
    double ev_cap_pre, double ev_cap_post, double ev_cap_w) {
  PostParams p{x1.typed_data(), ev1.typed_data(), nullptr, nullptr,
               reinterpret_cast<const __half*>(W_hi.typed_data()),
               reinterpret_cast<const __half*>(W_lo.typed_data()),
               b1.typed_data(), b2.typed_data(), Wex.typed_data(), bex.typed_data(),
               ln1_s.typed_data(), ln1_b.typed_data(), ln2_s.typed_data(), ln2_b.typed_data(),
               mdeg.typed_data(), cdeg.typed_data(), y_x->typed_data(), y_ev->typed_data(),
               (int)x1.dimensions()[0], (int)ln1, (int)ln2, (int)rms_norm,
               (float)ev_cap_pre, (float)ev_cap_post, (float)ev_cap_w};
  if (p.n <= 0) return ffi::Error::Success();
  constexpr size_t smem = sizeof(PostFwdSmem);
  const int grid = min(num_sms(), (p.n + PBT_F - 1) / PBT_F);
  if (ln1 && !ln2 && rms_norm) fused_post_fwd_f128<USE_X3, true><<<grid, PNW_F * 32, smem, stream>>>(p);
  else fused_post_fwd_f128<USE_X3, false><<<grid, PNW_F * 32, smem, stream>>>(p);
  return launch_status();
}

template <bool USE_X3>
static ffi::Error FusedPostBwdImpl(
    cudaStream_t stream, F32 x1, F32 ev1, F32 gx_out, F32 gev_out,
    F16Buf W_hi, F16Buf W_lo, F32 b1, F32 b2, F32 Wex, F32 bex,
    F32 ln1_s, F32 ln1_b, F32 ln2_s, F32 ln2_b, S32 mdeg, F32 cdeg,
    RF32 y_x, RF32 y_ev, int64_t ln1, int64_t ln2, int64_t rms_norm,
    double ev_cap_pre, double ev_cap_post, double ev_cap_w) {
  PostParams p{x1.typed_data(), ev1.typed_data(), gx_out.typed_data(), gev_out.typed_data(),
               reinterpret_cast<const __half*>(W_hi.typed_data()),
               reinterpret_cast<const __half*>(W_lo.typed_data()),
               b1.typed_data(), b2.typed_data(), Wex.typed_data(), bex.typed_data(),
               ln1_s.typed_data(), ln1_b.typed_data(), ln2_s.typed_data(), ln2_b.typed_data(),
               mdeg.typed_data(), cdeg.typed_data(), y_x->typed_data(), y_ev->typed_data(),
               (int)x1.dimensions()[0], (int)ln1, (int)ln2, (int)rms_norm,
               (float)ev_cap_pre, (float)ev_cap_post, (float)ev_cap_w};
  if (p.n <= 0) return ffi::Error::Success();
  constexpr size_t smem = sizeof(PostBwdSmem);
  const int grid = min(num_sms(), (p.n + PBT_B - 1) / PBT_B);
  if (ln1 && !ln2 && rms_norm) fused_post_bwd_f128<USE_X3, true><<<grid, PNW_B * 32, smem, stream>>>(p);
  else fused_post_bwd_f128<USE_X3, false><<<grid, PNW_B * 32, smem, stream>>>(p);
  return launch_status();
}

struct PostSavedParams {
  PostParams base;
  float *__restrict__ z1_out, *__restrict__ x_pre2_out, *__restrict__ st_out;
  const float *__restrict__ z1_in, *__restrict__ x_pre2_in, *__restrict__ st_in;
  __half *__restrict__ y_x16;
};

struct PostBwdSavedSmem {
  __half W1_T[PF][PSTR], W2_T[PF][PSTR], Wxs_T[PF][PSTR];
  WarpBuf128 wb[PNW_B];
  float res[PNW_B][16][PSTR];
  float geu[PBT_B][PND], gl0[PBT_B][PND], ev_a[PBT_B][PND];
  float b1[PF], b2[PF], bs[PF];
  float Wes[PND][PF], Wxe[PF][PND], Wee[PND][PND], be[PND];
  float ln1_s[PF], ln1_b[PF], ln2_s[PF], ln2_b[PF], cdeg[PND];
  int mdeg[PM];
};

template <bool USE_X3>
__global__ void __launch_bounds__(PNW_F * 32, 1) fused_post_fwd_saved_f128(PostSavedParams sp) {
  const PostParams& p = sp.base;
  extern __shared__ uint8_t raw[];
  auto& sm = *reinterpret_cast<PostFwdSmem*>(raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  load_post_once<PNW_F * 32>(sm, p, tid);

  const int total_tiles = (p.n + PBT_F - 1) / PBT_F;
  WarpBuf128& wb = sm.wb[warp];
  const __half *W1_lo = p.W_lo, *W2_lo = W1_lo + PF * PF, *Wxs_lo = W2_lo + PF * PF;

  for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const int base_row = tile * PBT_F + warp * 16;
    const int r0 = base_row + g, r1 = r0 + 8, lr0 = warp * 16 + g, lr1 = lr0 + 8;
    const bool v0 = r0 < p.n, v1 = r1 < p.n;

    {
      float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
      const int m_base = tig * 6;
#pragma unroll
      for (int k2 = 0; k2 < 6; k2 += 2) {
        const int m = m_base + k2;
        const float2 e0_2 = ldg_f2(p.ev1 + (size_t)r0 * PM + m, v0);
        const float2 e1_2 = ldg_f2(p.ev1 + (size_t)r1 * PM + m, v1);
        *reinterpret_cast<float2*>(&sm.ev[lr0][m]) = e0_2;
        *reinterpret_cast<float2*>(&sm.ev[lr1][m]) = e1_2;
        const float e0s[2] = {e0_2.x, e0_2.y}, e1s[2] = {e1_2.x, e1_2.y};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int d = sm.mdeg[m + i];
          const float e0 = e0s[i], e1 = e1s[i];
          if (d == 0) { a0 = fmaf(e0, e0, a0); b0 = fmaf(e1, e1, b0); }
          else if (d == 1) { a1 = fmaf(e0, e0, a1); b1 = fmaf(e1, e1, b1); }
          else if (d == 2) { a2 = fmaf(e0, e0, a2); b2 = fmaf(e1, e1, b2); }
          else { a3 = fmaf(e0, e0, a3); b3 = fmaf(e1, e1, b3); }
        }
      }
      a0 = sum4(a0); a1 = sum4(a1); a2 = sum4(a2); a3 = sum4(a3);
      b0 = sum4(b0); b1 = sum4(b1); b2 = sum4(b2); b3 = sum4(b3);
      if (tig == 0) {
        const float sa[4] = {a0, a1, a2, a3}, sb[4] = {b0, b1, b2, b3};
#pragma unroll
        for (int d = 0; d < PND; ++d) {
          float al0, fp0, rc0, al1, fp1, rc1;
          ev_cap_eval_f(sa[d], p.cap_pre, p.cap_w, al0, fp0, rc0);
          ev_cap_eval_f(sb[d], p.cap_pre, p.cap_w, al1, fp1, rc1);
          sm.l0[lr0][d] = rc0 * sm.cdeg[d]; sm.a1[lr0][d] = al0;
          sm.l0[lr1][d] = rc1 * sm.cdeg[d]; sm.a1[lr1][d] = al1;
        }
      }
    }
    __syncwarp();

    Acc16 c, xn_acc;
    float ln1_ir0, ln1_ir1, ln1_m0, ln1_m1;
    load_acc_coalesced(xn_acc, wb, p.x1, base_row, p.n, lane, g, tig);
    apply_norm_fwd<false, false>(xn_acc, sm.ln1_s, sm.ln1_b, p.ln1, p.rms_norm, tig, ln1_ir0, ln1_ir1, ln1_m0, ln1_m1);
    for_acc16_2_mut(c, xn_acc, [&](int, float4& v, float4& xn) {
      v = make_float4(silu_f(xn.x), silu_f(xn.y), silu_f(xn.z), silu_f(xn.w));
    });
    store_acc_wb<USE_X3>(wb, g, tig, c);

    // 1. z1 = h0 @ W1 + b1 -> save z1, h1 = silu(z1)
    mm_wb_f128<USE_X3, false>(c, wb, sm.W1_T, W1_lo, lane);
    for_acc16(c, [&](int nt, float4& v) {
      const float2 b = *reinterpret_cast<const float2*>(&sm.b1[nt * 8 + 2 * tig]);
      v = make_float4(v.x + b.x, v.y + b.y, v.z + b.x, v.w + b.y);
    });
    store_acc_coalesced<true>(c, wb, sp.z1_out, base_row, p.n, lane, g, tig);
    for_acc16(c, [&](int, float4& v) {
      v = make_float4(silu_f(v.x), silu_f(v.y), silu_f(v.z), silu_f(v.w));
    });
    store_acc_wb<USE_X3>(wb, g, tig, c);

    // 2. x_mlp = h1 @ W2 + b2 + x_n1
    mm_wb_f128<USE_X3, false>(c, wb, sm.W2_T, W2_lo, lane);
    for_acc16_2(c, xn_acc, [&](int nt, float4& v, const float4& xn) {
      const float2 b = *reinterpret_cast<const float2*>(&sm.b2[nt * 8 + 2 * tig]);
      v.x += b.x + xn.x; v.y += b.y + xn.y; v.z += b.x + xn.z; v.w += b.y + xn.w;
    });

    // 3. Exchange eu -> save raw eu -> y_ev
    compute_eu(c, sm, lr0, lr1, tig);
    if (tig == 0) {
      if (v0) *reinterpret_cast<float4*>(sp.st_out + (size_t)r0 * 8 + 4) =
          make_float4(sm.eu[lr0][0], sm.eu[lr0][1], sm.eu[lr0][2], sm.eu[lr0][3]);
      if (v1) *reinterpret_cast<float4*>(sp.st_out + (size_t)r1 * 8 + 4) =
          make_float4(sm.eu[lr1][0], sm.eu[lr1][1], sm.eu[lr1][2], sm.eu[lr1][3]);
#pragma unroll
      for (int d = 0; d < PND; ++d) {
        const float ic = 1.f / sm.cdeg[d];
        sm.eu[lr0][d] = ev_cap_post_eff_f(sm.eu[lr0][d], sm.a1[lr0][d], sm.l0[lr0][d] * ic, p.cap_post, p.cap_w);
        sm.eu[lr1][d] = ev_cap_post_eff_f(sm.eu[lr1][d], sm.a1[lr1][d], sm.l0[lr1][d] * ic, p.cap_post, p.cap_w);
      }
    }
    __syncwarp();
    {
      const int m_base = tig * 6;
      auto write_ev_fwd = [&](int r, int lr) {
        float* dst = p.y_ev + (size_t)r * PM;
#pragma unroll
        for (int k2 = 0; k2 < 6; k2 += 2) {
          const int m = m_base + k2;
          const float2 ev = *reinterpret_cast<const float2*>(&sm.ev[lr][m]);
          *reinterpret_cast<float2*>(dst + m) = make_float2(
              ev.x * sm.eu[lr][sm.mdeg[m]], ev.y * sm.eu[lr][sm.mdeg[m + 1]]);
        }
      };
      if (v0) write_ev_fwd(r0, lr0);
      if (v1) write_ev_fwd(r1, lr1);
    }

    // 4. x_pre2 = x_mlp + x_mlp @ Wxs + bs + l0 @ Wes -> save x_pre2 -> LN2 -> y_x
    store_acc_wb<USE_X3>(wb, g, tig, c);
    mm_wb_f128<USE_X3, false>(c, wb, sm.Wxs_T, Wxs_lo, lane);
    add_exchange_s<USE_X3>(c, wb, sm, lr0, lr1, g, tig);
    __syncwarp();
    float ln2_ir0 = 1.f, ln2_ir1 = 1.f, ln2_m0 = 0.f, ln2_m1 = 0.f;
    if (p.ln2) {
      store_acc_coalesced<true>(c, wb, sp.x_pre2_out, base_row, p.n, lane, g, tig);
      apply_norm_fwd<false, false>(c, sm.ln2_s, sm.ln2_b, p.ln2, p.rms_norm, tig, ln2_ir0, ln2_ir1, ln2_m0, ln2_m1);
    }
    if (tig == 0) {
      if (v0) *reinterpret_cast<float4*>(sp.st_out + (size_t)r0 * 8 + 0) = make_float4(ln1_ir0, ln1_m0, ln2_ir0, ln2_m0);
      if (v1) *reinterpret_cast<float4*>(sp.st_out + (size_t)r1 * 8 + 0) = make_float4(ln1_ir1, ln1_m1, ln2_ir1, ln2_m1);
    }
    __syncwarp();
    store_acc_coalesced(c, wb, p.y_x, base_row, p.n, lane, g, tig);
  }
}

template <bool USE_X3, bool G16_OUT>
__global__ void __launch_bounds__(PNW_B * 32, 1) fused_post_bwd_saved_f128(PostSavedParams sp) {
  const PostParams& p = sp.base;
  extern __shared__ uint8_t raw[];
  auto& sm = *reinterpret_cast<PostBwdSavedSmem*>(raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  load_post_once<PNW_B * 32>(sm, p, tid);

  const int total_tiles = (p.n + PBT_B - 1) / PBT_B;
  WarpBuf128& wb = sm.wb[warp];
  float (*res_w)[PSTR] = sm.res[warp];
  const __half *W1T_lo = p.W_lo + 3 * PF * PF, *W2T_lo = p.W_lo + 4 * PF * PF, *WxsT_lo = p.W_lo + 5 * PF * PF;

  for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const int base_row = tile * PBT_B + warp * 16;
    const int r0 = base_row + g, r1 = r0 + 8, lr0 = warp * 16 + g, lr1 = lr0 + 8;
    const bool v0 = r0 < p.n, v1 = r1 < p.n;

    float2 ev0_r[3], ev1_r[3], gv0_r[3], gv1_r[3];
    float b0_0[PND], b0_1[PND], c1_0[PND], c1_1[PND];
    {
      float la0 = 0.f, la1 = 0.f, la2 = 0.f, la3 = 0.f, lb0 = 0.f, lb1 = 0.f, lb2 = 0.f, lb3 = 0.f;
      float ga0 = 0.f, ga1 = 0.f, ga2 = 0.f, ga3 = 0.f, gb0 = 0.f, gb1 = 0.f, gb2 = 0.f, gb3 = 0.f;
      const int m_base = tig * 6;
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const int m = m_base + k * 2;
        const float2 e0_2 = ldg_f2(p.ev1 + (size_t)r0 * PM + m, v0);
        const float2 e1_2 = ldg_f2(p.ev1 + (size_t)r1 * PM + m, v1);
        const float2 g0_2 = ldg_f2(p.gev_out + (size_t)r0 * PM + m, v0);
        const float2 g1_2 = ldg_f2(p.gev_out + (size_t)r1 * PM + m, v1);
        ev0_r[k] = e0_2; ev1_r[k] = e1_2; gv0_r[k] = g0_2; gv1_r[k] = g1_2;
        const float e0s[2] = {e0_2.x, e0_2.y}, e1s[2] = {e1_2.x, e1_2.y};
        const float g0s[2] = {g0_2.x, g0_2.y}, g1s[2] = {g1_2.x, g1_2.y};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int d = sm.mdeg[m + i];
          const float e0 = e0s[i], e1 = e1s[i], g0 = g0s[i], g1 = g1s[i];
          if (d == 0) { la0 = fmaf(e0, e0, la0); lb0 = fmaf(e1, e1, lb0); ga0 = fmaf(g0, e0, ga0); gb0 = fmaf(g1, e1, gb0); }
          else if (d == 1) { la1 = fmaf(e0, e0, la1); lb1 = fmaf(e1, e1, lb1); ga1 = fmaf(g0, e0, ga1); gb1 = fmaf(g1, e1, gb1); }
          else if (d == 2) { la2 = fmaf(e0, e0, la2); lb2 = fmaf(e1, e1, lb2); ga2 = fmaf(g0, e0, ga2); gb2 = fmaf(g1, e1, gb2); }
          else { la3 = fmaf(e0, e0, la3); lb3 = fmaf(e1, e1, lb3); ga3 = fmaf(g0, e0, ga3); gb3 = fmaf(g1, e1, gb3); }
        }
      }
      la0 = sum4(la0); la1 = sum4(la1); la2 = sum4(la2); la3 = sum4(la3);
      lb0 = sum4(lb0); lb1 = sum4(lb1); lb2 = sum4(lb2); lb3 = sum4(lb3);
      ga0 = sum4(ga0); ga1 = sum4(ga1); ga2 = sum4(ga2); ga3 = sum4(ga3);
      gb0 = sum4(gb0); gb1 = sum4(gb1); gb2 = sum4(gb2); gb3 = sum4(gb3);
      if (tig == 0) {
        const float4 st0b = v0 ? __ldg(reinterpret_cast<const float4*>(sp.st_in + (size_t)r0 * 8 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 st1b = v1 ? __ldg(reinterpret_cast<const float4*>(sp.st_in + (size_t)r1 * 8 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float sa[4] = {la0, la1, la2, la3}, sb[4] = {lb0, lb1, lb2, lb3};
        const float da[4] = {ga0, ga1, ga2, ga3}, db[4] = {gb0, gb1, gb2, gb3};
        const float eu0[4] = {st0b.x, st0b.y, st0b.z, st0b.w}, eu1[4] = {st1b.x, st1b.y, st1b.z, st1b.w};
#pragma unroll
        for (int d = 0; d < PND; ++d) {
          ev_cap_bwd_f(sa[d], da[d], eu0[d], p.cap_pre, p.cap_post, p.cap_w, sm.geu[lr0][d], sm.ev_a[lr0][d], b0_0[d], c1_0[d]);
          ev_cap_bwd_f(sb[d], db[d], eu1[d], p.cap_pre, p.cap_post, p.cap_w, sm.geu[lr1][d], sm.ev_a[lr1][d], b0_1[d], c1_1[d]);
        }
      }
    }
    __syncwarp();

    Acc16 c;
    if (p.ln2) {
      const float2 ln2_0 = v0 ? __ldg(reinterpret_cast<const float2*>(sp.st_in + (size_t)r0 * 8 + 2)) : make_float2(1.f, 0.f);
      const float2 ln2_1 = v1 ? __ldg(reinterpret_cast<const float2*>(sp.st_in + (size_t)r1 * 8 + 2)) : make_float2(1.f, 0.f);
      const float ln2_ir0 = ln2_0.x, ln2_m0 = ln2_0.y, ln2_ir1 = ln2_1.x, ln2_m1 = ln2_1.y;
      load_acc_coalesced(c, wb, sp.x_pre2_in, base_row, p.n, lane, g, tig);
      stage_f4_to_wb(wb, p.gx_out, base_row, p.n, lane);
      if (p.rms_norm) {
        float d0 = 0.f, d1 = 0.f;
        for_acc16(c, [&](int nt, const float4& v) {
          const int col = nt * 8 + 2 * tig;
          const float2 g0 = *reinterpret_cast<const float2*>(&wb.f[g][col]);
          const float2 g1 = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
          d0 = fmaf(g0.x, v.x, fmaf(g0.y, v.y, d0)); d1 = fmaf(g1.x, v.z, fmaf(g1.y, v.w, d1));
        });
        const float k0 = sum4(d0) * INV_PF * ln2_ir0 * ln2_ir0, k1 = sum4(d1) * INV_PF * ln2_ir1 * ln2_ir1;
        for_acc16(c, [&](int nt, float4& v) {
          const int col = nt * 8 + 2 * tig;
          const float2 g0 = *reinterpret_cast<const float2*>(&wb.f[g][col]);
          const float2 g1 = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
          v = make_float4(ln2_ir0 * (g0.x - v.x * k0), ln2_ir0 * (g0.y - v.y * k0),
                          ln2_ir1 * (g1.x - v.z * k1), ln2_ir1 * (g1.y - v.w * k1));
        });
      } else {
        float dm0 = 0.f, dm1 = 0.f, dv0 = 0.f, dv1 = 0.f;
        for_acc16(c, [&](int nt, const float4& v) {
          const int col = nt * 8 + 2 * tig;
          const float2 sc = *reinterpret_cast<const float2*>(&sm.ln2_s[col]);
          const float2 g0 = *reinterpret_cast<const float2*>(&wb.f[g][col]);
          const float2 g1 = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
          const float a0x = g0.x * sc.x, a0y = g0.y * sc.y, a1x = g1.x * sc.x, a1y = g1.y * sc.y;
          dm0 += a0x + a0y; dm1 += a1x + a1y;
          dv0 = fmaf(a0x, v.x - ln2_m0, fmaf(a0y, v.y - ln2_m0, dv0));
          dv1 = fmaf(a1x, v.z - ln2_m1, fmaf(a1y, v.w - ln2_m1, dv1));
        });
        dm0 = sum4(dm0) * INV_PF; dm1 = sum4(dm1) * INV_PF;
        dv0 = sum4(dv0) * INV_PF * ln2_ir0 * ln2_ir0; dv1 = sum4(dv1) * INV_PF * ln2_ir1 * ln2_ir1;
        for_acc16(c, [&](int nt, float4& v) {
          const int col = nt * 8 + 2 * tig;
          const float2 sc = *reinterpret_cast<const float2*>(&sm.ln2_s[col]);
          const float2 g0 = *reinterpret_cast<const float2*>(&wb.f[g][col]);
          const float2 g1 = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
          v = make_float4(ln2_ir0 * (g0.x * sc.x - dm0 - (v.x - ln2_m0) * dv0),
                          ln2_ir0 * (g0.y * sc.y - dm0 - (v.y - ln2_m0) * dv0),
                          ln2_ir1 * (g1.x * sc.x - dm1 - (v.z - ln2_m1) * dv1),
                          ln2_ir1 * (g1.y * sc.y - dm1 - (v.w - ln2_m1) * dv1));
        });
      }
      __syncwarp();
    } else {
      load_acc_coalesced(c, wb, p.gx_out, base_row, p.n, lane, g, tig);
    }

    // Exchange bwd: gl0 -> y_ev
#pragma unroll
    for (int k = 0; k < PND; ++k) {
      float acc0 = 0.f, acc1 = 0.f;
      for_acc16(c, [&](int nt, const float4& v) {
        const float2 w = *reinterpret_cast<const float2*>(&sm.Wes[k][nt * 8 + 2 * tig]);
        acc0 = fmaf(v.x, w.x, fmaf(v.y, w.y, acc0)); acc1 = fmaf(v.z, w.x, fmaf(v.w, w.y, acc1));
      });
      acc0 = sum4(acc0); acc1 = sum4(acc1);
#pragma unroll
      for (int d = 0; d < PND; ++d) {
        acc0 = fmaf(sm.geu[lr0][d], sm.Wee[k][d], acc0);
        acc1 = fmaf(sm.geu[lr1][d], sm.Wee[k][d], acc1);
      }
      if (tig == 0) {
        sm.gl0[lr0][k] = fmaf(c1_0[k], acc0 * sm.cdeg[k], b0_0[k]);
        sm.gl0[lr1][k] = fmaf(c1_1[k], acc1 * sm.cdeg[k], b0_1[k]);
      }
    }
    __syncwarp();
    {
      const int m_base = tig * 6;
      if (v0) {
        float* dst = p.y_ev + (size_t)r0 * PM;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          const int m = m_base + k * 2;
          const int d0 = sm.mdeg[m], d1 = sm.mdeg[m + 1];
          *reinterpret_cast<float2*>(dst + m) = make_float2(
              fmaf(gv0_r[k].x, sm.ev_a[lr0][d0], ev0_r[k].x * sm.gl0[lr0][d0]),
              fmaf(gv0_r[k].y, sm.ev_a[lr0][d1], ev0_r[k].y * sm.gl0[lr0][d1]));
        }
      }
      if (v1) {
        float* dst = p.y_ev + (size_t)r1 * PM;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          const int m = m_base + k * 2;
          const int d0 = sm.mdeg[m], d1 = sm.mdeg[m + 1];
          *reinterpret_cast<float2*>(dst + m) = make_float2(
              fmaf(gv1_r[k].x, sm.ev_a[lr1][d0], ev1_r[k].x * sm.gl0[lr1][d0]),
              fmaf(gv1_r[k].y, sm.ev_a[lr1][d1], ev1_r[k].y * sm.gl0[lr1][d1]));
        }
      }
    }

    // 1. g_x_mlp = gx_pre2 + gx_pre2 @ Wxs.T + geu @ Wxe.T
    for_acc16(c, [&](int nt, const float4& v) {
      const int col = nt * 8 + 2 * tig;
      *reinterpret_cast<float2*>(&res_w[g][col])     = make_float2(v.x, v.y);
      *reinterpret_cast<float2*>(&res_w[g + 8][col]) = make_float2(v.z, v.w);
    });
    store_acc_wb<USE_X3>(wb, g, tig, c);
    mm_wb_f128<USE_X3, true>(c, wb, sm.Wxs_T, WxsT_lo, lane);
    const float ge00 = sm.geu[lr0][0], ge01 = sm.geu[lr0][1], ge02 = sm.geu[lr0][2], ge03 = sm.geu[lr0][3];
    const float ge10 = sm.geu[lr1][0], ge11 = sm.geu[lr1][1], ge12 = sm.geu[lr1][2], ge13 = sm.geu[lr1][3];
    for_acc16(c, [&](int nt, float4& v) {
      const int col = nt * 8 + 2 * tig;
      const float2 gp0 = *reinterpret_cast<const float2*>(&res_w[g][col]);
      const float2 gp1 = *reinterpret_cast<const float2*>(&res_w[g + 8][col]);
      v = make_float4(
          fmaf(ge03, sm.Wxe[col][3], fmaf(ge02, sm.Wxe[col][2], fmaf(ge01, sm.Wxe[col][1], fmaf(ge00, sm.Wxe[col][0], v.x + gp0.x)))),
          fmaf(ge03, sm.Wxe[col + 1][3], fmaf(ge02, sm.Wxe[col + 1][2], fmaf(ge01, sm.Wxe[col + 1][1], fmaf(ge00, sm.Wxe[col + 1][0], v.y + gp0.y)))),
          fmaf(ge13, sm.Wxe[col][3], fmaf(ge12, sm.Wxe[col][2], fmaf(ge11, sm.Wxe[col][1], fmaf(ge10, sm.Wxe[col][0], v.z + gp1.x)))),
          fmaf(ge13, sm.Wxe[col + 1][3], fmaf(ge12, sm.Wxe[col + 1][2], fmaf(ge11, sm.Wxe[col + 1][1], fmaf(ge10, sm.Wxe[col + 1][0], v.w + gp1.y)))));
      *reinterpret_cast<float2*>(&res_w[g][col])     = make_float2(v.x, v.y);
      *reinterpret_cast<float2*>(&res_w[g + 8][col]) = make_float2(v.z, v.w);
    });

    // 2. g_z1 = (g_x_mlp @ W2.T) * dsilu(z1_in)
    store_acc_wb<USE_X3>(wb, g, tig, c);
    mm_wb_f128<USE_X3, true>(c, wb, sm.W2_T, W2T_lo, lane);
    __syncwarp();
    stage_f4_to_wb(wb, sp.z1_in, base_row, p.n, lane);
    for_acc16(c, [&](int nt, float4& v) {
      const int col = nt * 8 + 2 * tig;
      const float2 z0 = *reinterpret_cast<const float2*>(&wb.f[g][col]);
      const float2 z1 = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
      v = make_float4(v.x * dsilu_f(z0.x), v.y * dsilu_f(z0.y), v.z * dsilu_f(z1.x), v.w * dsilu_f(z1.y));
    });
    __syncwarp();
    store_acc_wb<USE_X3>(wb, g, tig, c);

    // 3. g_x_n1 = g_x_mlp + (g_z1 @ W1.T) * dsilu(x_n1) -> LN1 bwd -> y_x (+ optional y_x16)
    mm_wb_f128<USE_X3, true>(c, wb, sm.W1_T, W1T_lo, lane);
    __syncwarp();
    stage_f4_to_wb(wb, p.x1, base_row, p.n, lane);
    const float2 ln1_0 = v0 ? __ldg(reinterpret_cast<const float2*>(sp.st_in + (size_t)r0 * 8 + 0)) : make_float2(1.f, 0.f);
    const float2 ln1_1 = v1 ? __ldg(reinterpret_cast<const float2*>(sp.st_in + (size_t)r1 * 8 + 0)) : make_float2(1.f, 0.f);
    const float ln1_ir0 = ln1_0.x, ln1_m0 = ln1_0.y, ln1_ir1 = ln1_1.x, ln1_m1 = ln1_1.y;
    float dot0_fused = 0.f, dot1_fused = 0.f;
    for_acc16(c, [&](int nt, float4& v) {
      const int col = nt * 8 + 2 * tig;
      const float2 xm0 = *reinterpret_cast<const float2*>(&res_w[g][col]);
      const float2 xm1 = *reinterpret_cast<const float2*>(&res_w[g + 8][col]);
      const float2 x0_raw = *reinterpret_cast<const float2*>(&wb.f[g][col]);
      const float2 x1_raw = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
      float2 x0 = x0_raw, x1 = x1_raw;
      eval_xn1<false>(x0, x1, sm.ln1_s, sm.ln1_b, p.ln1, p.rms_norm, col, ln1_ir0, ln1_ir1, ln1_m0, ln1_m1);
      v = make_float4(xm0.x + v.x * dsilu_f(x0.x), xm0.y + v.y * dsilu_f(x0.y),
                      xm1.x + v.z * dsilu_f(x1.x), xm1.y + v.w * dsilu_f(x1.y));
      if (p.ln1 && p.rms_norm) {
        dot0_fused = fmaf(v.x, x0_raw.x, fmaf(v.y, x0_raw.y, dot0_fused));
        dot1_fused = fmaf(v.z, x1_raw.x, fmaf(v.w, x1_raw.y, dot1_fused));
      }
    });
    if (p.ln1 && p.rms_norm) {
      const float k0 = sum4(dot0_fused) * INV_PF * ln1_ir0 * ln1_ir0, k1 = sum4(dot1_fused) * INV_PF * ln1_ir1 * ln1_ir1;
      for_acc16(c, [&](int nt, float4& v) {
        const int col = nt * 8 + 2 * tig;
        const float2 x0 = *reinterpret_cast<const float2*>(&wb.f[g][col]);
        const float2 x1 = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
        v = make_float4(ln1_ir0 * (v.x - x0.x * k0), ln1_ir0 * (v.y - x0.y * k0),
                        ln1_ir1 * (v.z - x1.x * k1), ln1_ir1 * (v.w - x1.y * k1));
      });
    } else if (p.ln1) {
      float dm0 = 0.f, dm1 = 0.f, dv0 = 0.f, dv1 = 0.f;
      for_acc16(c, [&](int nt, const float4& v) {
        const int col = nt * 8 + 2 * tig;
        const float2 sc = *reinterpret_cast<const float2*>(&sm.ln1_s[col]);
        const float2 x0 = *reinterpret_cast<const float2*>(&wb.f[g][col]);
        const float2 x1 = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
        const float a0x = v.x * sc.x, a0y = v.y * sc.y, a1x = v.z * sc.x, a1y = v.w * sc.y;
        dm0 += a0x + a0y; dm1 += a1x + a1y;
        dv0 = fmaf(a0x, x0.x - ln1_m0, fmaf(a0y, x0.y - ln1_m0, dv0));
        dv1 = fmaf(a1x, x1.x - ln1_m1, fmaf(a1y, x1.y - ln1_m1, dv1));
      });
      dm0 = sum4(dm0) * INV_PF; dm1 = sum4(dm1) * INV_PF;
      dv0 = sum4(dv0) * INV_PF * ln1_ir0 * ln1_ir0; dv1 = sum4(dv1) * INV_PF * ln1_ir1 * ln1_ir1;
      for_acc16(c, [&](int nt, float4& v) {
        const int col = nt * 8 + 2 * tig;
        const float2 sc = *reinterpret_cast<const float2*>(&sm.ln1_s[col]);
        const float2 x0 = *reinterpret_cast<const float2*>(&wb.f[g][col]);
        const float2 x1 = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
        v = make_float4(ln1_ir0 * (v.x * sc.x - dm0 - (x0.x - ln1_m0) * dv0),
                        ln1_ir0 * (v.y * sc.y - dm0 - (x0.y - ln1_m0) * dv0),
                        ln1_ir1 * (v.z * sc.x - dm1 - (x1.x - ln1_m1) * dv1),
                        ln1_ir1 * (v.w * sc.y - dm1 - (x1.y - ln1_m1) * dv1));
      });
    }
    __syncwarp();
    store_acc_coalesced_dual<G16_OUT>(c, wb, p.y_x, sp.y_x16, base_row, p.n, lane, g, tig);
  }
}

template <bool USE_X3>
static ffi::Error FusedPostFwdSavedImpl(
    cudaStream_t stream, F32 x1, F32 ev1, F16Buf W_hi, F16Buf W_lo, F32 b1, F32 b2, F32 Wex, F32 bex,
    F32 ln1_s, F32 ln1_b, F32 ln2_s, F32 ln2_b, S32 mdeg, F32 cdeg,
    RF32 y_x, RF32 y_ev, RF32 z1_out, RF32 x_pre2_out, RF32 st_out,
    int64_t ln1, int64_t ln2, int64_t rms_norm,
    double ev_cap_pre, double ev_cap_post, double ev_cap_w) {
  PostParams base{x1.typed_data(), ev1.typed_data(), nullptr, nullptr,
                  reinterpret_cast<const __half*>(W_hi.typed_data()),
                  reinterpret_cast<const __half*>(W_lo.typed_data()),
                  b1.typed_data(), b2.typed_data(), Wex.typed_data(), bex.typed_data(),
                  ln1_s.typed_data(), ln1_b.typed_data(), ln2_s.typed_data(), ln2_b.typed_data(),
                  mdeg.typed_data(), cdeg.typed_data(), y_x->typed_data(), y_ev->typed_data(),
                  (int)x1.dimensions()[0], (int)ln1, (int)ln2, (int)rms_norm,
                  (float)ev_cap_pre, (float)ev_cap_post, (float)ev_cap_w};
  if (base.n <= 0) return ffi::Error::Success();
  PostSavedParams sp{base, z1_out->typed_data(), x_pre2_out->typed_data(), st_out->typed_data(),
                     nullptr, nullptr, nullptr, nullptr};
  constexpr size_t smem = sizeof(PostFwdSmem);
  const int grid = min(num_sms(), (base.n + PBT_F - 1) / PBT_F);
  fused_post_fwd_saved_f128<USE_X3><<<grid, PNW_F * 32, smem, stream>>>(sp);
  return launch_status();
}

template <bool USE_X3>
static ffi::Error FusedPostBwdSavedImpl(
    cudaStream_t stream, F32 x1, F32 ev1, F32 gx_out, F32 gev_out,
    F32 z1_in, F32 x_pre2_in, F32 st_in,
    F16Buf W_hi, F16Buf W_lo, F32 b1, F32 b2, F32 Wex, F32 bex,
    F32 ln1_s, F32 ln1_b, F32 ln2_s, F32 ln2_b, S32 mdeg, F32 cdeg,
    RF32 y_x, RF32 y_ev, int64_t ln1, int64_t ln2, int64_t rms_norm,
    double ev_cap_pre, double ev_cap_post, double ev_cap_w) {
  PostParams base{x1.typed_data(), ev1.typed_data(), gx_out.typed_data(), gev_out.typed_data(),
                  reinterpret_cast<const __half*>(W_hi.typed_data()),
                  reinterpret_cast<const __half*>(W_lo.typed_data()),
                  b1.typed_data(), b2.typed_data(), Wex.typed_data(), bex.typed_data(),
                  ln1_s.typed_data(), ln1_b.typed_data(), ln2_s.typed_data(), ln2_b.typed_data(),
                  mdeg.typed_data(), cdeg.typed_data(), y_x->typed_data(), y_ev->typed_data(),
                  (int)x1.dimensions()[0], (int)ln1, (int)ln2, (int)rms_norm,
                  (float)ev_cap_pre, (float)ev_cap_post, (float)ev_cap_w};
  if (base.n <= 0) return ffi::Error::Success();
  PostSavedParams sp{base, nullptr, nullptr, nullptr,
                     z1_in.typed_data(), x_pre2_in.typed_data(), st_in.typed_data(), nullptr};
  constexpr size_t smem = sizeof(PostBwdSavedSmem);
  const int grid = min(num_sms(), (base.n + PBT_B - 1) / PBT_B);
  fused_post_bwd_saved_f128<USE_X3, false><<<grid, PNW_B * 32, smem, stream>>>(sp);
  return launch_status();
}

template <bool USE_X3>
static ffi::Error FusedPostBwdSavedG16Impl(
    cudaStream_t stream, F32 x1, F32 ev1, F32 gx_out, F32 gev_out,
    F32 z1_in, F32 x_pre2_in, F32 st_in,
    F16Buf W_hi, F16Buf W_lo, F32 b1, F32 b2, F32 Wex, F32 bex,
    F32 ln1_s, F32 ln1_b, F32 ln2_s, F32 ln2_b, S32 mdeg, F32 cdeg,
    RF32 y_x, ffi::ResultBuffer<ffi::F16> y_x16, RF32 y_ev,
    int64_t ln1, int64_t ln2, int64_t rms_norm,
    double ev_cap_pre, double ev_cap_post, double ev_cap_w) {
  PostParams base{x1.typed_data(), ev1.typed_data(), gx_out.typed_data(), gev_out.typed_data(),
                  reinterpret_cast<const __half*>(W_hi.typed_data()),
                  reinterpret_cast<const __half*>(W_lo.typed_data()),
                  b1.typed_data(), b2.typed_data(), Wex.typed_data(), bex.typed_data(),
                  ln1_s.typed_data(), ln1_b.typed_data(), ln2_s.typed_data(), ln2_b.typed_data(),
                  mdeg.typed_data(), cdeg.typed_data(), y_x->typed_data(), y_ev->typed_data(),
                  (int)x1.dimensions()[0], (int)ln1, (int)ln2, (int)rms_norm,
                  (float)ev_cap_pre, (float)ev_cap_post, (float)ev_cap_w};
  if (base.n <= 0) return ffi::Error::Success();
  PostSavedParams sp{base, nullptr, nullptr, nullptr,
                     z1_in.typed_data(), x_pre2_in.typed_data(), st_in.typed_data(),
                     reinterpret_cast<__half*>(y_x16->typed_data())};
  constexpr size_t smem = sizeof(PostBwdSavedSmem);
  const int grid = min(num_sms(), (base.n + PBT_B - 1) / PBT_B);
  fused_post_bwd_saved_f128<USE_X3, true><<<grid, PNW_B * 32, smem, stream>>>(sp);
  return launch_status();
}

// ===================================================================================== //
// 1b. L1/SMEM FusedPostFwdV2 / FusedPostBwdV2 & FusedHeadsFwd / FusedHeadsBwd (F=128, FP16x3)
//     Both W_hi and W_lo are pre-packed into coalesced MMA-native [kt, nt_pair, 32, uint4]
//     and streamed from L1/L2 (or SMEM-pinned for n > 2048 where shared memory allows).
// ===================================================================================== //
template <bool FULL_CLO = false, bool ACCUM = false, bool SMEM_HI = false, bool SMEM_LO = false>
__device__ __forceinline__ void mm_l1_f128(
    Acc16& out, const WarpBuf128& wb, const void* __restrict__ W_hi_ptr,
    const void* __restrict__ W_lo_ptr, int lane) {
  if constexpr (!ACCUM) {
    for_acc16(out, [&](int, float4& v) { v = make_float4(0.f, 0.f, 0.f, 0.f); });
  }
  const uint4* whi_base = reinterpret_cast<const uint4*>(W_hi_ptr) + lane;
  const uint4* wlo_base = reinterpret_cast<const uint4*>(W_lo_ptr) + lane;
  if constexpr (FULL_CLO) {
    Acc16 clo;
    for_acc16(clo, [&](int, float4& v) { v = make_float4(0.f, 0.f, 0.f, 0.f); });
#pragma unroll 1
    for (int kt = 0; kt < PKT; ++kt) {
      uint32_t ahi[4], alo[4];
      ldm_a4_f16(ahi, &wb.hi[0][kt * 16], PSTR, lane);
      ldm_a4_f16(alo, &wb.lo[0][kt * 16], PSTR, lane);
      const uint4* whi_kt = whi_base + kt * (8 * 32);
      const uint4* wlo_kt = wlo_base + kt * (8 * 32);
      uint4 bh_cur = load_w_u4<SMEM_HI>(whi_kt), bl_cur = load_w_u4<SMEM_LO>(wlo_kt);
      auto sp = [&](int j, float4& o0, float4& o1, float4& c0, float4& c1) {
        const uint4 bh_nxt = (j + 1 < 8) ? load_w_u4<SMEM_HI>(whi_kt + (j + 1) * 32) : bh_cur;
        const uint4 bl_nxt = (j + 1 < 8) ? load_w_u4<SMEM_LO>(wlo_kt + (j + 1) * 32) : bl_cur;
        mma_f16_4(o0, ahi, bh_cur.x, bh_cur.y); mma_f16_4(o1, ahi, bh_cur.z, bh_cur.w);
        mma_f16_4(c0, alo, bh_cur.x, bh_cur.y); mma_f16_4(c1, alo, bh_cur.z, bh_cur.w);
        mma_f16_4(c0, ahi, bl_cur.x, bl_cur.y); mma_f16_4(c1, ahi, bl_cur.z, bl_cur.w);
        bh_cur = bh_nxt; bl_cur = bl_nxt;
      };
      sp(0, out.v0,  out.v1,  clo.v0,  clo.v1);
      sp(1, out.v2,  out.v3,  clo.v2,  clo.v3);
      sp(2, out.v4,  out.v5,  clo.v4,  clo.v5);
      sp(3, out.v6,  out.v7,  clo.v6,  clo.v7);
      sp(4, out.v8,  out.v9,  clo.v8,  clo.v9);
      sp(5, out.v10, out.v11, clo.v10, clo.v11);
      sp(6, out.v12, out.v13, clo.v12, clo.v13);
      sp(7, out.v14, out.v15, clo.v14, clo.v15);
    }
    for_acc16_2(out, clo, [&](int, float4& o, const float4& c) {
      o.x = fmaf(c.x, INV_LO_SCALE, o.x); o.y = fmaf(c.y, INV_LO_SCALE, o.y);
      o.z = fmaf(c.z, INV_LO_SCALE, o.z); o.w = fmaf(c.w, INV_LO_SCALE, o.w);
    });
  } else {
#pragma unroll 1
    for (int kt = 0; kt < PKT; ++kt) {
      uint32_t ahi[4], alo[4];
      ldm_a4_f16(ahi, &wb.hi[0][kt * 16], PSTR, lane);
      ldm_a4_f16(alo, &wb.lo[0][kt * 16], PSTR, lane);
      const uint4* whi_kt = whi_base + kt * (8 * 32);
      const uint4* wlo_kt = wlo_base + kt * (8 * 32);
      uint4 bh_cur = load_w_u4<SMEM_HI>(whi_kt), bl_cur = load_w_u4<SMEM_LO>(wlo_kt);
      auto sp = [&](int j, float4& o0, float4& o1) {
        const uint4 bh_nxt = (j + 1 < 8) ? load_w_u4<SMEM_HI>(whi_kt + (j + 1) * 32) : bh_cur;
        const uint4 bl_nxt = (j + 1 < 8) ? load_w_u4<SMEM_LO>(wlo_kt + (j + 1) * 32) : bl_cur;
        float4 c0 = make_float4(0.f, 0.f, 0.f, 0.f), c1 = make_float4(0.f, 0.f, 0.f, 0.f);
        mma_f16_4(o0, ahi, bh_cur.x, bh_cur.y); mma_f16_4(o1, ahi, bh_cur.z, bh_cur.w);
        mma_f16_4(c0, alo, bh_cur.x, bh_cur.y); mma_f16_4(c1, alo, bh_cur.z, bh_cur.w);
        mma_f16_4(c0, ahi, bl_cur.x, bl_cur.y); mma_f16_4(c1, ahi, bl_cur.z, bl_cur.w);
        o0.x = fmaf(c0.x, INV_LO_SCALE, o0.x); o0.y = fmaf(c0.y, INV_LO_SCALE, o0.y);
        o0.z = fmaf(c0.z, INV_LO_SCALE, o0.z); o0.w = fmaf(c0.w, INV_LO_SCALE, o0.w);
        o1.x = fmaf(c1.x, INV_LO_SCALE, o1.x); o1.y = fmaf(c1.y, INV_LO_SCALE, o1.y);
        o1.z = fmaf(c1.z, INV_LO_SCALE, o1.z); o1.w = fmaf(c1.w, INV_LO_SCALE, o1.w);
        bh_cur = bh_nxt; bl_cur = bl_nxt;
      };
      sp(0, out.v0,  out.v1);  sp(1, out.v2,  out.v3);
      sp(2, out.v4,  out.v5);  sp(3, out.v6,  out.v7);
      sp(4, out.v8,  out.v9);  sp(5, out.v10, out.v11);
      sp(6, out.v12, out.v13); sp(7, out.v14, out.v15);
    }
  }
}

struct PostV2Params {
  const float *__restrict__ x1, *__restrict__ ev1;
  const float *__restrict__ gx_out, *__restrict__ gev_out;  // bwd: gev_out or g_l0 when SKIP_WXS
  const float *__restrict__ z1_in;
  const float *__restrict__ eu_in, *__restrict__ ir_in;
  const void *__restrict__ W_hi, *__restrict__ W_lo;
  const float *__restrict__ b1, *__restrict__ b2;
  const float *__restrict__ Wex, *__restrict__ bex;
  const int *__restrict__ mdeg;
  const float *__restrict__ cdeg;
  const int *__restrict__ elem;
  const float *__restrict__ x0_tab;
  float *__restrict__ y_x, *__restrict__ y_ev;
  __half *__restrict__ y_x16;
  float *__restrict__ z1_out;
  float *__restrict__ eu_out, *__restrict__ l0_out, *__restrict__ ir_out;
  int n;
  float res_lam, x0_lam;
  float cap_pre, cap_post, cap_w;
};

template <int PNW = 4>
struct PostFwdV2SmemT {
  static constexpr int PBT = PNW * 16;
  WarpBuf128 wb[PNW];
  float l0[PBT][PND], eu[PBT][PND], a1[PBT][PND];
  float b1[PF], b2[PF], bs[PF];
  float Wes[PND][PF], Wxe[PF][PND], Wee[PND][PND], be[PND], cdeg[PND];
  int mdeg[PM];
};

template <int PNW = 4>
struct PostBwdV2SmemT {
  static constexpr int PBT = PNW * 16;
  WarpBuf128 wb[PNW];
  float geu[PBT][PND], eu[PBT][PND], gl0[PBT][PND];
  float Wes[PND][PF], Wxe[PF][PND], Wee[PND][PND], cdeg[PND];
  int mdeg[PM];
};

template <int NTH, bool LOAD_FWD_BIAS, bool SKIP_WXS, typename SmT>
__device__ __forceinline__ void load_post_v2_once(SmT& sm, const PostV2Params& p, int tid) {
  for (int i = tid; i < PF; i += NTH) {
    if constexpr (LOAD_FWD_BIAS) {
      sm.b1[i] = p.b1[i]; sm.b2[i] = p.b2[i];
      if constexpr (!SKIP_WXS) sm.bs[i] = p.bex[i];
    }
    if constexpr (!SKIP_WXS) {
      for (int d = 0; d < PND; ++d) {
        sm.Wes[d][i] = p.Wex[(PF + d) * (PF + PND) + i];
        sm.Wxe[i][d] = p.Wex[i * (PF + PND) + PF + d];
      }
    }
  }
  if (tid < PND) {
    sm.cdeg[tid] = p.cdeg[tid];
    if constexpr (!SKIP_WXS) {
      if constexpr (LOAD_FWD_BIAS) sm.be[tid] = p.bex[PF + tid];
      for (int d = 0; d < PND; ++d) sm.Wee[tid][d] = p.Wex[(PF + tid) * (PF + PND) + PF + d];
    }
  }
  if (tid < PM) sm.mdeg[tid] = p.mdeg[tid];
  __syncthreads();
}

template <bool SKIP_WXS, bool FUSE_XIN, int PNW = 4, bool SMEM_W = false>
__global__ void __launch_bounds__(PNW * 32, SMEM_W ? 1 : (PNW == 2 ? 4 : 2)) fused_post_fwd_v2_f128(PostV2Params p) {
  constexpr int PBT = PNW * 16;
  constexpr size_t MAT_B = (size_t)PF * PF * sizeof(__half);
  constexpr size_t W_OFF = align128(sizeof(PostFwdV2SmemT<PNW>));
  constexpr int N_HI = SKIP_WXS ? 2 : 3;
  extern __shared__ uint8_t raw[];
  auto& sm = *reinterpret_cast<PostFwdV2SmemT<PNW>*>(raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  if constexpr (SMEM_W) {
    copy_w_smem_nosync<PNW * 32>(raw + W_OFF, p.W_hi, N_HI * MAT_B, p.W_lo, 2 * MAT_B, tid);
  }
  load_post_v2_once<PNW * 32, true, SKIP_WXS>(sm, p, tid);

  const int total_tiles = (p.n + PBT - 1) / PBT;
  WarpBuf128& wb = sm.wb[warp];
  const uint8_t *whi_g = static_cast<const uint8_t*>(p.W_hi), *wlo_g = static_cast<const uint8_t*>(p.W_lo);
  const uint8_t *whi = SMEM_W ? (raw + W_OFF) : whi_g;
  const uint8_t *wlo = SMEM_W ? (raw + W_OFF + N_HI * MAT_B) : wlo_g;

  for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const int base_row = tile * PBT + warp * 16;
    const int r0 = base_row + g, r1 = r0 + 8, lr0 = warp * 16 + g, lr1 = lr0 + 8;
    const bool v0 = r0 < p.n, v1 = r1 < p.n;

    {
      float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
      const int m_base = tig * 6;
#pragma unroll
      for (int k2 = 0; k2 < 6; k2 += 2) {
        const int m = m_base + k2;
        const float2 e0_2 = ldg_f2(p.ev1 + (size_t)r0 * PM + m, v0);
        const float2 e1_2 = ldg_f2(p.ev1 + (size_t)r1 * PM + m, v1);
        const float e0s[2] = {e0_2.x, e0_2.y}, e1s[2] = {e1_2.x, e1_2.y};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int d = sm.mdeg[m + i];
          const float e0 = e0s[i], e1 = e1s[i];
          if (d == 0) { a0 = fmaf(e0, e0, a0); b0 = fmaf(e1, e1, b0); }
          else if (d == 1) { a1 = fmaf(e0, e0, a1); b1 = fmaf(e1, e1, b1); }
          else if (d == 2) { a2 = fmaf(e0, e0, a2); b2 = fmaf(e1, e1, b2); }
          else { a3 = fmaf(e0, e0, a3); b3 = fmaf(e1, e1, b3); }
        }
      }
      a0 = sum4(a0); a1 = sum4(a1); a2 = sum4(a2); a3 = sum4(a3);
      b0 = sum4(b0); b1 = sum4(b1); b2 = sum4(b2); b3 = sum4(b3);
      if (tig == 0) {
        const float sa[4] = {a0, a1, a2, a3}, sb[4] = {b0, b1, b2, b3};
        float o0[4], o1[4];
#pragma unroll
        for (int d = 0; d < PND; ++d) {
          float al0, fp0, rc0, al1, fp1, rc1;
          ev_cap_eval_f(sa[d], p.cap_pre, p.cap_w, al0, fp0, rc0);
          ev_cap_eval_f(sb[d], p.cap_pre, p.cap_w, al1, fp1, rc1);
          o0[d] = rc0 * sm.cdeg[d]; o1[d] = rc1 * sm.cdeg[d];
          if constexpr (!SKIP_WXS) {
            sm.l0[lr0][d] = o0[d]; sm.a1[lr0][d] = al0;
            sm.l0[lr1][d] = o1[d]; sm.a1[lr1][d] = al1;
          }
        }
        if constexpr (SKIP_WXS) {
          if (v0) *reinterpret_cast<float4*>(p.l0_out + (size_t)r0 * PND) = make_float4(o0[0], o0[1], o0[2], o0[3]);
          if (v1) *reinterpret_cast<float4*>(p.l0_out + (size_t)r1 * PND) = make_float4(o1[0], o1[1], o1[2], o1[3]);
        }
      }
    }

    Acc16 c, res_acc;
    float ln1_ir0, ln1_ir1;
    load_acc_coalesced(c, wb, p.x1, base_row, p.n, lane, g, tig);
    {
      float s0 = 0.f, s1 = 0.f;
      for_acc16(c, [&](int, const float4& v) {
        s0 = fmaf(v.x, v.x, fmaf(v.y, v.y, s0));
        s1 = fmaf(v.z, v.z, fmaf(v.w, v.w, s1));
      });
      ln1_ir0 = rsqrtf(sum4(s0) * INV_PF + EPS);
      ln1_ir1 = rsqrtf(sum4(s1) * INV_PF + EPS);
      for_acc16_2_mut(c, res_acc, [&](int, float4& v, float4& xn) {
        xn = make_float4(v.x * ln1_ir0, v.y * ln1_ir0, v.z * ln1_ir1, v.w * ln1_ir1);
        v = make_float4(silu_f(xn.x), silu_f(xn.y), silu_f(xn.z), silu_f(xn.w));
      });
    }
    if (tig == 0) {
      if (v0) p.ir_out[r0] = ln1_ir0;
      if (v1) p.ir_out[r1] = ln1_ir1;
    }
    store_acc_wb<true>(wb, g, tig, c);

    // 1. z1 = h0 @ W1 + b1 -> coalesced FP32 z1_out (__stcs), h1 = silu(z1) -> wb
    mm_l1_f128<false, false, SMEM_W, SMEM_W>(c, wb, whi + 0 * MAT_B, wlo + 0 * MAT_B, lane);
    for_acc16(c, [&](int nt, float4& v) {
      const float2 b = *reinterpret_cast<const float2*>(&sm.b1[nt * 8 + 2 * tig]);
      v = make_float4(v.x + b.x, v.y + b.y, v.z + b.x, v.w + b.y);
    });
    store_acc_coalesced<true>(c, wb, p.z1_out, base_row, p.n, lane, g, tig);
    for_acc16(c, [&](int, float4& v) {
      v = make_float4(silu_f(v.x), silu_f(v.y), silu_f(v.z), silu_f(v.w));
    });
    store_acc_wb<true>(wb, g, tig, c);

    // 2. x_mlp = h1 @ W2 + b2 + x_n1
    mm_l1_f128<false, false, SMEM_W, SMEM_W>(c, wb, whi + 1 * MAT_B, wlo + 1 * MAT_B, lane);
    for_acc16_2_mut(c, res_acc, [&](int nt, float4& v, float4& xn) {
      const float2 b = *reinterpret_cast<const float2*>(&sm.b2[nt * 8 + 2 * tig]);
      v.x += b.x + xn.x; v.y += b.y + xn.y;
      v.z += b.x + xn.z; v.w += b.y + xn.w;
      xn = v;
    });

    if constexpr (SKIP_WXS) {
      store_acc_coalesced(c, wb, p.y_x, base_row, p.n, lane, g, tig);
    } else {
      compute_eu(c, sm, lr0, lr1, tig);
      if (tig == 0) {
        if (v0) *reinterpret_cast<float4*>(p.eu_out + (size_t)r0 * PND) =
                    make_float4(sm.eu[lr0][0], sm.eu[lr0][1], sm.eu[lr0][2], sm.eu[lr0][3]);
        if (v1) *reinterpret_cast<float4*>(p.eu_out + (size_t)r1 * PND) =
                    make_float4(sm.eu[lr1][0], sm.eu[lr1][1], sm.eu[lr1][2], sm.eu[lr1][3]);
#pragma unroll
        for (int d = 0; d < PND; ++d) {
          const float ic = 1.f / sm.cdeg[d];
          sm.eu[lr0][d] = ev_cap_post_eff_f(sm.eu[lr0][d], sm.a1[lr0][d], sm.l0[lr0][d] * ic, p.cap_post, p.cap_w);
          sm.eu[lr1][d] = ev_cap_post_eff_f(sm.eu[lr1][d], sm.a1[lr1][d], sm.l0[lr1][d] * ic, p.cap_post, p.cap_w);
        }
      }
      __syncwarp();
      {
        const int m_base = tig * 6;
        auto write_ev = [&](int r, int lr) {
          float* dst = p.y_ev + (size_t)r * PM;
#pragma unroll
          for (int k2 = 0; k2 < 6; k2 += 2) {
            const int m = m_base + k2;
            const float2 ev = __ldg(reinterpret_cast<const float2*>(p.ev1 + (size_t)r * PM + m));
            const float o0 = ev.x * sm.eu[lr][sm.mdeg[m]];
            const float o1 = ev.y * sm.eu[lr][sm.mdeg[m + 1]];
            *reinterpret_cast<float2*>(dst + m) = make_float2(o0, o1);
          }
        };
        if (v0) write_ev(r0, lr0);
        if (v1) write_ev(r1, lr1);
      }

      store_acc_wb<true>(wb, g, tig, c);
      mm_l1_f128<false, false, SMEM_W, false>(c, wb, whi + 2 * MAT_B, wlo_g + 2 * MAT_B, lane);
      {
        const float l0_00 = sm.l0[lr0][0], l0_01 = sm.l0[lr0][1], l0_02 = sm.l0[lr0][2], l0_03 = sm.l0[lr0][3];
        const float l0_10 = sm.l0[lr1][0], l0_11 = sm.l0[lr1][1], l0_12 = sm.l0[lr1][2], l0_13 = sm.l0[lr1][3];
        for_acc16_2(c, res_acc, [&](int nt, float4& v, const float4& xm) {
          const int col = nt * 8 + 2 * tig;
          const float2 b = *reinterpret_cast<const float2*>(&sm.bs[col]);
          const float2 w0 = *reinterpret_cast<const float2*>(&sm.Wes[0][col]);
          const float2 w1 = *reinterpret_cast<const float2*>(&sm.Wes[1][col]);
          const float2 w2 = *reinterpret_cast<const float2*>(&sm.Wes[2][col]);
          const float2 w3 = *reinterpret_cast<const float2*>(&sm.Wes[3][col]);
          v = make_float4(
              fmaf(l0_03, w3.x, fmaf(l0_02, w2.x, fmaf(l0_01, w1.x, fmaf(l0_00, w0.x, v.x + b.x + xm.x)))),
              fmaf(l0_03, w3.y, fmaf(l0_02, w2.y, fmaf(l0_01, w1.y, fmaf(l0_00, w0.y, v.y + b.y + xm.y)))),
              fmaf(l0_13, w3.x, fmaf(l0_12, w2.x, fmaf(l0_11, w1.x, fmaf(l0_10, w0.x, v.z + b.x + xm.z)))),
              fmaf(l0_13, w3.y, fmaf(l0_12, w2.y, fmaf(l0_11, w1.y, fmaf(l0_10, w0.y, v.w + b.y + xm.w)))));
        });
      }
      if constexpr (FUSE_XIN) {
        const int e0 = v0 ? __ldg(p.elem + r0) : 0, e1 = v1 ? __ldg(p.elem + r1) : 0;
        const float *t0 = p.x0_tab + (size_t)e0 * PF + 2 * tig, *t1 = p.x0_tab + (size_t)e1 * PF + 2 * tig;
        const float rl = p.res_lam, xl = p.x0_lam;
        for_acc16(c, [&](int nt, float4& v) {
          const float2 b0 = ldg_f2(t0 + nt * 8, v0), b1 = ldg_f2(t1 + nt * 8, v1);
          v = make_float4(fmaf(rl, v.x, xl * b0.x), fmaf(rl, v.y, xl * b0.y),
                          fmaf(rl, v.z, xl * b1.x), fmaf(rl, v.w, xl * b1.y));
        });
      }
      __syncwarp();
      store_acc_coalesced(c, wb, p.y_x, base_row, p.n, lane, g, tig);
    }
  }
}

template <bool SKIP_WXS, bool G16_OUT = false, int PNW = 4, bool SMEM_W = false>
__global__ void __launch_bounds__(PNW * 32, SMEM_W ? 1 : (PNW == 2 ? 4 : 2)) fused_post_bwd_v2_f128(PostV2Params p) {
  constexpr int PBT = PNW * 16;
  constexpr size_t MAT_B = (size_t)PF * PF * sizeof(__half);
  constexpr size_t W_OFF = align128(sizeof(PostBwdV2SmemT<PNW>));
  constexpr int N_HI = SKIP_WXS ? 2 : 3;
  extern __shared__ uint8_t raw[];
  auto& sm = *reinterpret_cast<PostBwdV2SmemT<PNW>*>(raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const uint8_t *whi_bg = static_cast<const uint8_t*>(p.W_hi) + 3 * MAT_B;
  const uint8_t *wlo_bg = static_cast<const uint8_t*>(p.W_lo) + 3 * MAT_B;
  if constexpr (SMEM_W) {
    copy_w_smem_nosync<PNW * 32>(raw + W_OFF, whi_bg, N_HI * MAT_B, wlo_bg, 2 * MAT_B, tid);
  }
  load_post_v2_once<PNW * 32, false, SKIP_WXS>(sm, p, tid);

  const int total_tiles = (p.n + PBT - 1) / PBT;
  WarpBuf128& wb = sm.wb[warp];
  const uint8_t *whi_b = SMEM_W ? (raw + W_OFF) : whi_bg;
  const uint8_t *wlo_b = SMEM_W ? (raw + W_OFF + N_HI * MAT_B) : wlo_bg;

  for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const int base_row = tile * PBT + warp * 16;
    const int r0 = base_row + g, r1 = r0 + 8, lr0 = warp * 16 + g, lr1 = lr0 + 8;
    const bool v0 = r0 < p.n, v1 = r1 < p.n;

    Acc16 c, xm_acc;
    if constexpr (SKIP_WXS) {
      float2 ev0_r[3], ev1_r[3];
      float la0 = 0.f, la1 = 0.f, la2 = 0.f, la3 = 0.f, lb0 = 0.f, lb1 = 0.f, lb2 = 0.f, lb3 = 0.f;
      const int m_base = tig * 6;
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const int m = m_base + k * 2;
        const float2 e0_2 = ldg_f2(p.ev1 + (size_t)r0 * PM + m, v0);
        const float2 e1_2 = ldg_f2(p.ev1 + (size_t)r1 * PM + m, v1);
        ev0_r[k] = e0_2; ev1_r[k] = e1_2;
        const float e0s[2] = {e0_2.x, e0_2.y}, e1s[2] = {e1_2.x, e1_2.y};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int d = sm.mdeg[m + i];
          const float e0 = e0s[i], e1 = e1s[i];
          if (d == 0) { la0 = fmaf(e0, e0, la0); lb0 = fmaf(e1, e1, lb0); }
          else if (d == 1) { la1 = fmaf(e0, e0, la1); lb1 = fmaf(e1, e1, lb1); }
          else if (d == 2) { la2 = fmaf(e0, e0, la2); lb2 = fmaf(e1, e1, lb2); }
          else { la3 = fmaf(e0, e0, la3); lb3 = fmaf(e1, e1, lb3); }
        }
      }
      la0 = sum4(la0); la1 = sum4(la1); la2 = sum4(la2); la3 = sum4(la3);
      lb0 = sum4(lb0); lb1 = sum4(lb1); lb2 = sum4(lb2); lb3 = sum4(lb3);
      if (tig == 0) {
        const float4 g0 = v0 ? __ldg(reinterpret_cast<const float4*>(p.gev_out + (size_t)r0 * PND)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 g1 = v1 ? __ldg(reinterpret_cast<const float4*>(p.gev_out + (size_t)r1 * PND)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float sa[4] = {la0, la1, la2, la3}, sb[4] = {lb0, lb1, lb2, lb3};
        const float g0v[4] = {g0.x, g0.y, g0.z, g0.w}, g1v[4] = {g1.x, g1.y, g1.z, g1.w};
#pragma unroll
        for (int d = 0; d < PND; ++d) {
          float al0, fp0, rc0, al1, fp1, rc1;
          ev_cap_eval_f(sa[d], p.cap_pre, p.cap_w, al0, fp0, rc0);
          ev_cap_eval_f(sb[d], p.cap_pre, p.cap_w, al1, fp1, rc1);
          sm.gl0[lr0][d] = 2.f * al0 * fp0 * g0v[d] * sm.cdeg[d];
          sm.gl0[lr1][d] = 2.f * al1 * fp1 * g1v[d] * sm.cdeg[d];
        }
      }
      __syncwarp();
      {
        if (v0) {
          float* dst = p.y_ev + (size_t)r0 * PM;
#pragma unroll
          for (int k = 0; k < 3; ++k) {
            const int m = m_base + k * 2;
            *reinterpret_cast<float2*>(dst + m) = make_float2(
                ev0_r[k].x * sm.gl0[lr0][sm.mdeg[m]], ev0_r[k].y * sm.gl0[lr0][sm.mdeg[m + 1]]);
          }
        }
        if (v1) {
          float* dst = p.y_ev + (size_t)r1 * PM;
#pragma unroll
          for (int k = 0; k < 3; ++k) {
            const int m = m_base + k * 2;
            *reinterpret_cast<float2*>(dst + m) = make_float2(
                ev1_r[k].x * sm.gl0[lr1][sm.mdeg[m]], ev1_r[k].y * sm.gl0[lr1][sm.mdeg[m + 1]]);
          }
        }
      }
      load_acc_coalesced(c, wb, p.gx_out, base_row, p.n, lane, g, tig);
      xm_acc = c;
      store_acc_wb<true>(wb, g, tig, c);
    } else {
      float2 ev0_r[3], ev1_r[3], gv0_r[3], gv1_r[3];
      float b0_0[PND], b0_1[PND], c1_0[PND], c1_1[PND];
      {
        float la0 = 0.f, la1 = 0.f, la2 = 0.f, la3 = 0.f, lb0 = 0.f, lb1 = 0.f, lb2 = 0.f, lb3 = 0.f;
        float ga0 = 0.f, ga1 = 0.f, ga2 = 0.f, ga3 = 0.f, gb0 = 0.f, gb1 = 0.f, gb2 = 0.f, gb3 = 0.f;
        const int m_base = tig * 6;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          const int m = m_base + k * 2;
          const float2 e0_2 = ldg_f2(p.ev1 + (size_t)r0 * PM + m, v0);
          const float2 e1_2 = ldg_f2(p.ev1 + (size_t)r1 * PM + m, v1);
          const float2 g0_2 = ldg_f2(p.gev_out + (size_t)r0 * PM + m, v0);
          const float2 g1_2 = ldg_f2(p.gev_out + (size_t)r1 * PM + m, v1);
          ev0_r[k] = e0_2; ev1_r[k] = e1_2; gv0_r[k] = g0_2; gv1_r[k] = g1_2;
          const float e0s[2] = {e0_2.x, e0_2.y}, e1s[2] = {e1_2.x, e1_2.y};
          const float g0s[2] = {g0_2.x, g0_2.y}, g1s[2] = {g1_2.x, g1_2.y};
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int d = sm.mdeg[m + i];
            const float e0 = e0s[i], e1 = e1s[i], g0 = g0s[i], g1 = g1s[i];
            if (d == 0) { la0 = fmaf(e0, e0, la0); lb0 = fmaf(e1, e1, lb0); ga0 = fmaf(g0, e0, ga0); gb0 = fmaf(g1, e1, gb0); }
            else if (d == 1) { la1 = fmaf(e0, e0, la1); lb1 = fmaf(e1, e1, lb1); ga1 = fmaf(g0, e0, ga1); gb1 = fmaf(g1, e1, gb1); }
            else if (d == 2) { la2 = fmaf(e0, e0, la2); lb2 = fmaf(e1, e1, lb2); ga2 = fmaf(g0, e0, ga2); gb2 = fmaf(g1, e1, gb2); }
            else { la3 = fmaf(e0, e0, la3); lb3 = fmaf(e1, e1, lb3); ga3 = fmaf(g0, e0, ga3); gb3 = fmaf(g1, e1, gb3); }
          }
        }
        la0 = sum4(la0); la1 = sum4(la1); la2 = sum4(la2); la3 = sum4(la3);
        lb0 = sum4(lb0); lb1 = sum4(lb1); lb2 = sum4(lb2); lb3 = sum4(lb3);
        ga0 = sum4(ga0); ga1 = sum4(ga1); ga2 = sum4(ga2); ga3 = sum4(ga3);
        gb0 = sum4(gb0); gb1 = sum4(gb1); gb2 = sum4(gb2); gb3 = sum4(gb3);
        if (tig == 0) {
          const float4 e0 = v0 ? __ldg(reinterpret_cast<const float4*>(p.eu_in + (size_t)r0 * PND)) : make_float4(0.f, 0.f, 0.f, 0.f);
          const float4 e1 = v1 ? __ldg(reinterpret_cast<const float4*>(p.eu_in + (size_t)r1 * PND)) : make_float4(0.f, 0.f, 0.f, 0.f);
          const float sa[4] = {la0, la1, la2, la3}, sb[4] = {lb0, lb1, lb2, lb3};
          const float da[4] = {ga0, ga1, ga2, ga3}, db[4] = {gb0, gb1, gb2, gb3};
          const float eu0[4] = {e0.x, e0.y, e0.z, e0.w}, eu1[4] = {e1.x, e1.y, e1.z, e1.w};
#pragma unroll
          for (int d = 0; d < PND; ++d) {
            ev_cap_bwd_f(sa[d], da[d], eu0[d], p.cap_pre, p.cap_post, p.cap_w, sm.geu[lr0][d], sm.eu[lr0][d], b0_0[d], c1_0[d]);
            ev_cap_bwd_f(sb[d], db[d], eu1[d], p.cap_pre, p.cap_post, p.cap_w, sm.geu[lr1][d], sm.eu[lr1][d], b0_1[d], c1_1[d]);
          }
        }
      }

      load_acc_coalesced(c, wb, p.gx_out, base_row, p.n, lane, g, tig);
      const float rs = p.res_lam;
      if (rs != 1.f) {
        for_acc16(c, [&](int, float4& v) { v.x *= rs; v.y *= rs; v.z *= rs; v.w *= rs; });
      }
      __syncwarp();

#pragma unroll
      for (int k = 0; k < PND; ++k) {
        float acc0 = 0.f, acc1 = 0.f;
        for_acc16(c, [&](int nt, const float4& v) {
          const float2 w = *reinterpret_cast<const float2*>(&sm.Wes[k][nt * 8 + 2 * tig]);
          acc0 = fmaf(v.x, w.x, fmaf(v.y, w.y, acc0)); acc1 = fmaf(v.z, w.x, fmaf(v.w, w.y, acc1));
        });
        acc0 = sum4(acc0); acc1 = sum4(acc1);
#pragma unroll
        for (int d = 0; d < PND; ++d) {
          acc0 = fmaf(sm.geu[lr0][d], sm.Wee[k][d], acc0);
          acc1 = fmaf(sm.geu[lr1][d], sm.Wee[k][d], acc1);
        }
        if (tig == 0) {
          sm.gl0[lr0][k] = fmaf(c1_0[k], acc0 * sm.cdeg[k], b0_0[k]);
          sm.gl0[lr1][k] = fmaf(c1_1[k], acc1 * sm.cdeg[k], b0_1[k]);
        }
      }
      __syncwarp();
      {
        const int m_base = tig * 6;
        if (v0) {
          float* dst = p.y_ev + (size_t)r0 * PM;
#pragma unroll
          for (int k = 0; k < 3; ++k) {
            const int m = m_base + k * 2;
            const int d0 = sm.mdeg[m], d1 = sm.mdeg[m + 1];
            *reinterpret_cast<float2*>(dst + m) = make_float2(
                fmaf(gv0_r[k].x, sm.eu[lr0][d0], ev0_r[k].x * sm.gl0[lr0][d0]),
                fmaf(gv0_r[k].y, sm.eu[lr0][d1], ev0_r[k].y * sm.gl0[lr0][d1]));
          }
        }
        if (v1) {
          float* dst = p.y_ev + (size_t)r1 * PM;
#pragma unroll
          for (int k = 0; k < 3; ++k) {
            const int m = m_base + k * 2;
            const int d0 = sm.mdeg[m], d1 = sm.mdeg[m + 1];
            *reinterpret_cast<float2*>(dst + m) = make_float2(
                fmaf(gv1_r[k].x, sm.eu[lr1][d0], ev1_r[k].x * sm.gl0[lr1][d0]),
                fmaf(gv1_r[k].y, sm.eu[lr1][d1], ev1_r[k].y * sm.gl0[lr1][d1]));
          }
        }
      }

      xm_acc = c;
      store_acc_wb<true>(wb, g, tig, c);
      mm_l1_f128<false, false, SMEM_W, false>(c, wb, whi_b + 2 * MAT_B, wlo_bg + 2 * MAT_B, lane);
      const float ge00 = sm.geu[lr0][0], ge01 = sm.geu[lr0][1], ge02 = sm.geu[lr0][2], ge03 = sm.geu[lr0][3];
      const float ge10 = sm.geu[lr1][0], ge11 = sm.geu[lr1][1], ge12 = sm.geu[lr1][2], ge13 = sm.geu[lr1][3];
      for_acc16_2(c, xm_acc, [&](int nt, float4& v, const float4& gp) {
        const int col = nt * 8 + 2 * tig;
        v = make_float4(
            fmaf(ge03, sm.Wxe[col][3], fmaf(ge02, sm.Wxe[col][2], fmaf(ge01, sm.Wxe[col][1], fmaf(ge00, sm.Wxe[col][0], v.x + gp.x)))),
            fmaf(ge03, sm.Wxe[col + 1][3], fmaf(ge02, sm.Wxe[col + 1][2], fmaf(ge01, sm.Wxe[col + 1][1], fmaf(ge00, sm.Wxe[col + 1][0], v.y + gp.y)))),
            fmaf(ge13, sm.Wxe[col][3], fmaf(ge12, sm.Wxe[col][2], fmaf(ge11, sm.Wxe[col][1], fmaf(ge10, sm.Wxe[col][0], v.z + gp.z)))),
            fmaf(ge13, sm.Wxe[col + 1][3], fmaf(ge12, sm.Wxe[col + 1][2], fmaf(ge11, sm.Wxe[col + 1][1], fmaf(ge10, sm.Wxe[col + 1][0], v.w + gp.w)))));
      });
      xm_acc = c;
      __syncwarp();
      store_acc_wb<true>(wb, g, tig, c);
    }
    // 2. g_z1 = (g_x_mlp @ W2.T) * dsilu(z1_in)
    mm_l1_f128<false, false, SMEM_W, SMEM_W>(c, wb, whi_b + 1 * MAT_B, wlo_b + 1 * MAT_B, lane);
    stage_f4_to_wb(wb, p.z1_in, base_row, p.n, lane);
    for_acc16(c, [&](int nt, float4& v) {
      const int col = nt * 8 + 2 * tig;
      const float2 z0 = *reinterpret_cast<const float2*>(&wb.f[g][col]);
      const float2 z1 = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
      v = make_float4(v.x * dsilu_f(z0.x), v.y * dsilu_f(z0.y), v.z * dsilu_f(z1.x), v.w * dsilu_f(z1.y));
    });
    __syncwarp();
    store_acc_wb<true>(wb, g, tig, c);

    // 3. g_x_n1 = g_x_mlp + (g_z1 @ W1.T) * dsilu(x1 * ir) -> RMSNorm bwd -> coalesced y_x (+ optional y_x16)
    mm_l1_f128<false, false, SMEM_W, SMEM_W>(c, wb, whi_b + 0 * MAT_B, wlo_b + 0 * MAT_B, lane);
    stage_f4_to_wb(wb, p.x1, base_row, p.n, lane);
    const float ln1_ir0 = v0 ? __ldg(p.ir_in + r0) : 1.f;
    const float ln1_ir1 = v1 ? __ldg(p.ir_in + r1) : 1.f;
    float dot0 = 0.f, dot1 = 0.f;
    for_acc16_2(c, xm_acc, [&](int nt, float4& v, const float4& xm) {
      const int col = nt * 8 + 2 * tig;
      const float2 x0_raw = *reinterpret_cast<const float2*>(&wb.f[g][col]);
      const float2 x1_raw = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
      v = make_float4(xm.x + v.x * dsilu_f(x0_raw.x * ln1_ir0), xm.y + v.y * dsilu_f(x0_raw.y * ln1_ir0),
                      xm.z + v.z * dsilu_f(x1_raw.x * ln1_ir1), xm.w + v.w * dsilu_f(x1_raw.y * ln1_ir1));
      dot0 = fmaf(v.x, x0_raw.x, fmaf(v.y, x0_raw.y, dot0));
      dot1 = fmaf(v.z, x1_raw.x, fmaf(v.w, x1_raw.y, dot1));
    });
    const float k0 = sum4(dot0) * INV_PF * ln1_ir0 * ln1_ir0, k1 = sum4(dot1) * INV_PF * ln1_ir1 * ln1_ir1;
    for_acc16(c, [&](int nt, float4& v) {
      const int col = nt * 8 + 2 * tig;
      const float2 x0 = *reinterpret_cast<const float2*>(&wb.f[g][col]);
      const float2 x1 = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
      v = make_float4(ln1_ir0 * (v.x - x0.x * k0), ln1_ir0 * (v.y - x0.y * k0),
                      ln1_ir1 * (v.z - x1.x * k1), ln1_ir1 * (v.w - x1.y * k1));
    });
    __syncwarp();
    store_acc_coalesced_dual<G16_OUT>(c, wb, p.y_x, p.y_x16, base_row, p.n, lane, g, tig);
  }
}

template <int PNW = 4>
struct HeadsSmemT {
  WarpBuf128 wb[PNW];
  float We_l0[PND][3 * PF];
  float b1[3 * PF];
  float w2[3 * PF];
};

template <int PNW = 4>
struct HeadsFwdSmemT : HeadsSmemT<PNW> {
  float sm_hp[PNW][8][PSTR];
};

struct HeadsFwdParams {
  const float *__restrict__ x_mlp, *__restrict__ l0;
  const int *__restrict__ z;
  const void *__restrict__ W_hi, *__restrict__ W_lo;
  const float *__restrict__ We_l0, *__restrict__ b1, *__restrict__ w2;
  const float *__restrict__ e_sc, *__restrict__ e_off;
  const float *__restrict__ q_sh, *__restrict__ a_sh, *__restrict__ c_sh;
  float *__restrict__ e_loc, *__restrict__ raw_q, *__restrict__ a0, *__restrict__ c6;
  float *__restrict__ h_pre;
  float *__restrict__ s_ac;
  int n;
};

struct HeadsBwdParams {
  const float *__restrict__ h_pre;
  const float *__restrict__ s_ac;
  const int *__restrict__ z;
  const float *__restrict__ g_e, *__restrict__ g_q, *__restrict__ g_a0, *__restrict__ g_c6;
  const void *__restrict__ W_hi, *__restrict__ W_lo;
  const float *__restrict__ We_l0, *__restrict__ w2, *__restrict__ e_sc;
  float *__restrict__ gx_mlp, *__restrict__ g_l0;
  int n, do_disp;
};

template <int NTH, typename SmT>
__device__ __forceinline__ void load_heads_once(
    SmT& sm, const float* We_l0, const float* b1, const float* w2, int tid) {
  for (int i = tid; i < 3 * PF; i += NTH) {
    if (b1) sm.b1[i] = b1[i];
    sm.w2[i] = w2[i];
    for (int d = 0; d < PND; ++d) sm.We_l0[d][i] = We_l0[d * (3 * PF) + i];
  }
  __syncthreads();
}

template <int PNW = 4, bool SMEM_W = false>
__global__ void __launch_bounds__(PNW * 32, SMEM_W ? 1 : (PNW == 2 ? 4 : 2)) fused_heads_fwd_f128(HeadsFwdParams p) {
  constexpr int PBT = PNW * 16;
  constexpr size_t MAT_B = (size_t)PF * PF * sizeof(__half);
  constexpr size_t W_OFF = align128(sizeof(HeadsFwdSmemT<PNW>));
  extern __shared__ uint8_t raw[];
  auto& sm = *reinterpret_cast<HeadsFwdSmemT<PNW>*>(raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  if constexpr (SMEM_W) {
    copy_w_smem_nosync<PNW * 32>(raw + W_OFF, p.W_hi, 3 * MAT_B, p.W_lo, 2 * MAT_B, tid);
  }
  load_heads_once<PNW * 32>(sm, p.We_l0, p.b1, p.w2, tid);

  const int total_tiles = (p.n + PBT - 1) / PBT;
  WarpBuf128& wb = sm.wb[warp];
  float (*hp_w)[PSTR] = sm.sm_hp[warp];
  const uint8_t *whi_g = static_cast<const uint8_t*>(p.W_hi), *wlo_g = static_cast<const uint8_t*>(p.W_lo);
  const uint8_t *whi = SMEM_W ? (raw + W_OFF) : whi_g;
  const uint8_t *wlo = SMEM_W ? (raw + W_OFF + 3 * MAT_B) : wlo_g;
  const int c4 = lane << 2;

  for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const int base_row = tile * PBT + warp * 16;
    const int r0 = base_row + g, r1 = r0 + 8;
    const bool v0 = r0 < p.n, v1 = r1 < p.n;
    const int z0 = v0 ? __ldg(p.z + r0) : 0, z1 = v1 ? __ldg(p.z + r1) : 0;
    const float4 l0_0 = v0 ? __ldg(reinterpret_cast<const float4*>(p.l0 + (size_t)r0 * PND)) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 l0_1 = v1 ? __ldg(reinterpret_cast<const float4*>(p.l0 + (size_t)r1 * PND)) : make_float4(0.f, 0.f, 0.f, 0.f);

#pragma unroll
    for (int r = 0; r < 16; ++r) {
      const int gr = base_row + r;
      const float4 v = (gr < p.n) ? __ldg(reinterpret_cast<const float4*>(p.x_mlp + (size_t)gr * PF + c4))
                                  : make_float4(0.f, 0.f, 0.f, 0.f);
      uint32_t h0, l0, h1, l1;
      split_f16x2(v.x, v.y, h0, l0);
      split_f16x2(v.z, v.w, h1, l1);
      *reinterpret_cast<uint2*>(&wb.hi[r][c4]) = make_uint2(h0, h1);
      *reinterpret_cast<uint2*>(&wb.lo[r][c4]) = make_uint2(l0, l1);
    }
    __syncwarp();

    auto flush_hp8 = [&](int blk, int row_off) {
      const int blk_off = blk * PF;
      __syncwarp();
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int gr = base_row + row_off + r;
        if (gr < p.n)
          __stcs(reinterpret_cast<float4*>(p.h_pre + (size_t)gr * (3 * PF) + blk_off + c4),
                 *reinterpret_cast<const float4*>(&hp_w[r][c4]));
      }
      __syncwarp();
    };

    Acc16 c;
    // Block 0: Energy head (128) — FULL_CLO=true (0 spills!)
    mm_l1_f128<true, false, SMEM_W, SMEM_W>(c, wb, whi + 0 * MAT_B, wlo + 0 * MAT_B, lane);
    float ae0 = 0.f, ae1 = 0.f;
    for_acc16(c, [&](int nt, float4& v) {
      const int col_l = nt * 8 + 2 * tig, col = col_l;
      const float2 b = *reinterpret_cast<const float2*>(&sm.b1[col]);
      const float2 w = *reinterpret_cast<const float2*>(&sm.w2[col]);
      const float2 e0 = *reinterpret_cast<const float2*>(&sm.We_l0[0][col]);
      const float2 e1 = *reinterpret_cast<const float2*>(&sm.We_l0[1][col]);
      const float2 e2 = *reinterpret_cast<const float2*>(&sm.We_l0[2][col]);
      const float2 e3 = *reinterpret_cast<const float2*>(&sm.We_l0[3][col]);
      const float h00 = fmaf(l0_0.w, e3.x, fmaf(l0_0.z, e2.x, fmaf(l0_0.y, e1.x, fmaf(l0_0.x, e0.x, v.x + b.x))));
      const float h01 = fmaf(l0_0.w, e3.y, fmaf(l0_0.z, e2.y, fmaf(l0_0.y, e1.y, fmaf(l0_0.x, e0.y, v.y + b.y))));
      const float h10 = fmaf(l0_1.w, e3.x, fmaf(l0_1.z, e2.x, fmaf(l0_1.y, e1.x, fmaf(l0_1.x, e0.x, v.z + b.x))));
      const float h11 = fmaf(l0_1.w, e3.y, fmaf(l0_1.z, e2.y, fmaf(l0_1.y, e1.y, fmaf(l0_1.x, e0.y, v.w + b.y))));
      *reinterpret_cast<float2*>(&hp_w[g][col_l]) = make_float2(h00, h01);
      v.z = h10; v.w = h11;
      ae0 = fmaf(silu_f(h00), w.x, fmaf(silu_f(h01), w.y, ae0));
      ae1 = fmaf(silu_f(h10), w.x, fmaf(silu_f(h11), w.y, ae1));
    });
    flush_hp8(0, 0);
    for_acc16(c, [&](int nt, const float4& v) {
      *reinterpret_cast<float2*>(&hp_w[g][nt * 8 + 2 * tig]) = make_float2(v.z, v.w);
    });
    flush_hp8(0, 8);
    ae0 = sum4(ae0); ae1 = sum4(ae1);
    if (tig == 0) {
      if (v0) p.e_loc[r0] = fmaf(ae0, __ldg(p.e_sc + z0), __ldg(p.e_off + z0));
      if (v1) p.e_loc[r1] = fmaf(ae1, __ldg(p.e_sc + z1), __ldg(p.e_off + z1));
    }

    // Block 1: Charge head (128)
    mm_l1_f128<true, false, SMEM_W, SMEM_W>(c, wb, whi + 1 * MAT_B, wlo + 1 * MAT_B, lane);
    float aq0 = 0.f, aq1 = 0.f;
    for_acc16(c, [&](int nt, float4& v) {
      const int col_l = nt * 8 + 2 * tig, col = PF + col_l;
      const float2 b = *reinterpret_cast<const float2*>(&sm.b1[col]);
      const float2 w = *reinterpret_cast<const float2*>(&sm.w2[col]);
      const float2 e0 = *reinterpret_cast<const float2*>(&sm.We_l0[0][col]);
      const float2 e1 = *reinterpret_cast<const float2*>(&sm.We_l0[1][col]);
      const float2 e2 = *reinterpret_cast<const float2*>(&sm.We_l0[2][col]);
      const float2 e3 = *reinterpret_cast<const float2*>(&sm.We_l0[3][col]);
      const float h00 = fmaf(l0_0.w, e3.x, fmaf(l0_0.z, e2.x, fmaf(l0_0.y, e1.x, fmaf(l0_0.x, e0.x, v.x + b.x))));
      const float h01 = fmaf(l0_0.w, e3.y, fmaf(l0_0.z, e2.y, fmaf(l0_0.y, e1.y, fmaf(l0_0.x, e0.y, v.y + b.y))));
      const float h10 = fmaf(l0_1.w, e3.x, fmaf(l0_1.z, e2.x, fmaf(l0_1.y, e1.x, fmaf(l0_1.x, e0.x, v.z + b.x))));
      const float h11 = fmaf(l0_1.w, e3.y, fmaf(l0_1.z, e2.y, fmaf(l0_1.y, e1.y, fmaf(l0_1.x, e0.y, v.w + b.y))));
      *reinterpret_cast<float2*>(&hp_w[g][col_l]) = make_float2(h00, h01);
      v.z = h10; v.w = h11;
      aq0 = fmaf(silu_f(h00), w.x, fmaf(silu_f(h01), w.y, aq0));
      aq1 = fmaf(silu_f(h10), w.x, fmaf(silu_f(h11), w.y, aq1));
    });
    flush_hp8(1, 0);
    for_acc16(c, [&](int nt, const float4& v) {
      *reinterpret_cast<float2*>(&hp_w[g][nt * 8 + 2 * tig]) = make_float2(v.z, v.w);
    });
    flush_hp8(1, 8);
    aq0 = sum4(aq0); aq1 = sum4(aq1);
    if (tig == 0) {
      if (v0) p.raw_q[r0] = aq0 + __ldg(p.q_sh + z0);
      if (v1) p.raw_q[r1] = aq1 + __ldg(p.q_sh + z1);
    }

    // Block 2: Hirshfeld a0 (64) + c6 (64)
    mm_l1_f128<true, false, SMEM_W, false>(c, wb, whi + 2 * MAT_B, wlo_g + 2 * MAT_B, lane);
    float aa0 = 0.f, aa1 = 0.f, ac0 = 0.f, ac1 = 0.f;
    for_acc16(c, [&](int nt, float4& v) {
      const int col_l = nt * 8 + 2 * tig, col = 2 * PF + col_l;
      const float2 b = *reinterpret_cast<const float2*>(&sm.b1[col]);
      const float2 w = *reinterpret_cast<const float2*>(&sm.w2[col]);
      const float2 e0 = *reinterpret_cast<const float2*>(&sm.We_l0[0][col]);
      const float2 e1 = *reinterpret_cast<const float2*>(&sm.We_l0[1][col]);
      const float2 e2 = *reinterpret_cast<const float2*>(&sm.We_l0[2][col]);
      const float2 e3 = *reinterpret_cast<const float2*>(&sm.We_l0[3][col]);
      const float h00 = fmaf(l0_0.w, e3.x, fmaf(l0_0.z, e2.x, fmaf(l0_0.y, e1.x, fmaf(l0_0.x, e0.x, v.x + b.x))));
      const float h01 = fmaf(l0_0.w, e3.y, fmaf(l0_0.z, e2.y, fmaf(l0_0.y, e1.y, fmaf(l0_0.x, e0.y, v.y + b.y))));
      const float h10 = fmaf(l0_1.w, e3.x, fmaf(l0_1.z, e2.x, fmaf(l0_1.y, e1.x, fmaf(l0_1.x, e0.x, v.z + b.x))));
      const float h11 = fmaf(l0_1.w, e3.y, fmaf(l0_1.z, e2.y, fmaf(l0_1.y, e1.y, fmaf(l0_1.x, e0.y, v.w + b.y))));
      *reinterpret_cast<float2*>(&hp_w[g][col_l]) = make_float2(h00, h01);
      v.z = h10; v.w = h11;
      const float t0 = fmaf(silu_f(h00), w.x, silu_f(h01) * w.y);
      const float t1 = fmaf(silu_f(h10), w.x, silu_f(h11) * w.y);
      if (nt < 8) { aa0 += t0; aa1 += t1; } else { ac0 += t0; ac1 += t1; }
    });
    flush_hp8(2, 0);
    for_acc16(c, [&](int nt, const float4& v) {
      *reinterpret_cast<float2*>(&hp_w[g][nt * 8 + 2 * tig]) = make_float2(v.z, v.w);
    });
    flush_hp8(2, 8);
    aa0 = sum4(aa0); aa1 = sum4(aa1); ac0 = sum4(ac0); ac1 = sum4(ac1);
    if (tig == 0) {
      auto sgn = [](float u) { return (u > 0.f) ? 1.f : ((u < 0.f) ? -1.f : 0.f); };
      if (v0) {
        const float ua = aa0 + __ldg(p.a_sh + z0), uc = ac0 + __ldg(p.c_sh + z0);
        p.a0[r0] = fabsf(ua); p.c6[r0] = fabsf(uc);
        *reinterpret_cast<float2*>(p.s_ac + (size_t)r0 * 2) = make_float2(sgn(ua), sgn(uc));
      }
      if (v1) {
        const float ua = aa1 + __ldg(p.a_sh + z1), uc = ac1 + __ldg(p.c_sh + z1);
        p.a0[r1] = fabsf(ua); p.c6[r1] = fabsf(uc);
        *reinterpret_cast<float2*>(p.s_ac + (size_t)r1 * 2) = make_float2(sgn(ua), sgn(uc));
      }
    }
  }
}

template <int PNW = 4, bool SMEM_W = false>
__global__ void __launch_bounds__(PNW * 32, SMEM_W ? 1 : (PNW == 2 ? 4 : 2)) fused_heads_bwd_f128(HeadsBwdParams p) {
  constexpr int PBT = PNW * 16;
  constexpr size_t MAT_B = (size_t)PF * PF * sizeof(__half);
  constexpr size_t W_OFF = align128(sizeof(HeadsSmemT<PNW>));
  extern __shared__ uint8_t raw[];
  auto& sm = *reinterpret_cast<HeadsSmemT<PNW>*>(raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const uint8_t *whi_bg = static_cast<const uint8_t*>(p.W_hi) + 3 * MAT_B;
  const uint8_t *wlo_bg = static_cast<const uint8_t*>(p.W_lo) + 3 * MAT_B;
  if constexpr (SMEM_W) {
    copy_w_smem_nosync<PNW * 32>(raw + W_OFF, whi_bg, 3 * MAT_B, wlo_bg, 2 * MAT_B, tid);
  }
  load_heads_once<PNW * 32>(sm, p.We_l0, nullptr, p.w2, tid);

  const int total_tiles = (p.n + PBT - 1) / PBT;
  WarpBuf128& wb = sm.wb[warp];
  const uint8_t *whi_b = SMEM_W ? (raw + W_OFF) : whi_bg;
  const uint8_t *wlo_b = SMEM_W ? (raw + W_OFF + 3 * MAT_B) : wlo_bg;

  for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const int base_row = tile * PBT + warp * 16;
    const int r0 = base_row + g, r1 = r0 + 8;
    const bool v0 = r0 < p.n, v1 = r1 < p.n;
    const int z0 = v0 ? __ldg(p.z + r0) : 0, z1 = v1 ? __ldg(p.z + r1) : 0;
    const float me0 = v0 ? __ldg(p.g_e + r0) * __ldg(p.e_sc + z0) : 0.f;
    const float me1 = v1 ? __ldg(p.g_e + r1) * __ldg(p.e_sc + z1) : 0.f;
    const float mq0 = v0 ? __ldg(p.g_q + r0) : 0.f, mq1 = v1 ? __ldg(p.g_q + r1) : 0.f;
    float ma0 = 0.f, ma1 = 0.f, mc0 = 0.f, mc1 = 0.f;
    if (p.do_disp) {
      const float2 s0 = v0 ? __ldg(reinterpret_cast<const float2*>(p.s_ac + (size_t)r0 * 2)) : make_float2(0.f, 0.f);
      const float2 s1 = v1 ? __ldg(reinterpret_cast<const float2*>(p.s_ac + (size_t)r1 * 2)) : make_float2(0.f, 0.f);
      ma0 = v0 ? __ldg(p.g_a0 + r0) * s0.x : 0.f; ma1 = v1 ? __ldg(p.g_a0 + r1) * s1.x : 0.f;
      mc0 = v0 ? __ldg(p.g_c6 + r0) * s0.y : 0.f; mc1 = v1 ? __ldg(p.g_c6 + r1) * s1.y : 0.f;
    }

    float gl0[4] = {0.f, 0.f, 0.f, 0.f}, gl1[4] = {0.f, 0.f, 0.f, 0.f};

    auto prep_block = [&](int blk, float m0_lo, float m1_lo, float m0_hi, float m1_hi) {
      const int off = blk * PF;
      stage_f4_to_wb(wb, p.h_pre + off, base_row, p.n, lane, 3 * PF);
      float4 gbuf[16];
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        const int col_l = nt * 8 + 2 * tig, col = off + col_l;
        const float2 h0 = *reinterpret_cast<const float2*>(&wb.f[g][col_l]);
        const float2 h1 = *reinterpret_cast<const float2*>(&wb.f[g + 8][col_l]);
        const float2 w = *reinterpret_cast<const float2*>(&sm.w2[col]);
        const float m0 = (nt < 8) ? m0_lo : m0_hi, m1 = (nt < 8) ? m1_lo : m1_hi;
        const float g00 = m0 * w.x * dsilu_f(h0.x), g01 = m0 * w.y * dsilu_f(h0.y);
        const float g10 = m1 * w.x * dsilu_f(h1.x), g11 = m1 * w.y * dsilu_f(h1.y);
        gbuf[nt] = make_float4(g00, g01, g10, g11);
#pragma unroll
        for (int d = 0; d < PND; ++d) {
          const float2 e = *reinterpret_cast<const float2*>(&sm.We_l0[d][col]);
          gl0[d] = fmaf(g00, e.x, fmaf(g01, e.y, gl0[d]));
          gl1[d] = fmaf(g10, e.x, fmaf(g11, e.y, gl1[d]));
        }
      }
      __syncwarp();
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        const int col_l = nt * 8 + 2 * tig;
        const float4 v = gbuf[nt];
        uint32_t h0, l0, h1, l1;
        split_f16x2(v.x, v.y, h0, l0);
        split_f16x2(v.z, v.w, h1, l1);
        *reinterpret_cast<uint32_t*>(&wb.hi[g][col_l]) = h0;
        *reinterpret_cast<uint32_t*>(&wb.lo[g][col_l]) = l0;
        *reinterpret_cast<uint32_t*>(&wb.hi[g + 8][col_l]) = h1;
        *reinterpret_cast<uint32_t*>(&wb.lo[g + 8][col_l]) = l1;
      }
      __syncwarp();
    };

    Acc16 gx_acc;
    prep_block(0, me0, me1, me0, me1);
    mm_l1_f128<true, false, SMEM_W, SMEM_W>(gx_acc, wb, whi_b + 0 * MAT_B, wlo_b + 0 * MAT_B, lane);

    prep_block(1, mq0, mq1, mq0, mq1);
    mm_l1_f128<true, true, SMEM_W, SMEM_W>(gx_acc, wb, whi_b + 1 * MAT_B, wlo_b + 1 * MAT_B, lane);

    if (p.do_disp) {
      prep_block(2, ma0, ma1, mc0, mc1);
      mm_l1_f128<true, true, SMEM_W, false>(gx_acc, wb, whi_b + 2 * MAT_B, wlo_bg + 2 * MAT_B, lane);
    }
    store_acc_coalesced(gx_acc, wb, p.gx_mlp, base_row, p.n, lane, g, tig);

#pragma unroll
    for (int d = 0; d < PND; ++d) { gl0[d] = sum4(gl0[d]); gl1[d] = sum4(gl1[d]); }
    if (tig == 0) {
      if (v0) *reinterpret_cast<float4*>(p.g_l0 + (size_t)r0 * PND) = make_float4(gl0[0], gl0[1], gl0[2], gl0[3]);
      if (v1) *reinterpret_cast<float4*>(p.g_l0 + (size_t)r1 * PND) = make_float4(gl1[0], gl1[1], gl1[2], gl1[3]);
    }
  }
}

#if VF == 128
static ffi::Error FusedPostFwdV2Impl(
    cudaStream_t stream, F32 x1, F32 ev1, F16Buf W_hi, F16Buf W_lo, F32 b1, F32 b2, F32 Wex, F32 bex,
    S32 mdeg, F32 cdeg, S32 elem, F32 x0_tab,
    RF32 y_x, RF32 y_ev, RF32 z1_out, RF32 eu_out, RF32 l0_out, RF32 ir_out,
    int64_t skip_wxs, int64_t fuse_xin, double res_lam, double x0_lam,
    double ev_cap_pre, double ev_cap_post, double ev_cap_w) {
  PostV2Params p{x1.typed_data(), ev1.typed_data(), nullptr, nullptr,
                 nullptr, nullptr, nullptr,
                 W_hi.typed_data(), W_lo.typed_data(),
                 b1.typed_data(), b2.typed_data(), Wex.typed_data(), bex.typed_data(),
                 mdeg.typed_data(), cdeg.typed_data(), elem.typed_data(), x0_tab.typed_data(),
                 y_x->typed_data(), y_ev->typed_data(), nullptr,
                 z1_out->typed_data(), eu_out->typed_data(),
                 l0_out->typed_data(), ir_out->typed_data(),
                 (int)x1.dimensions()[0], (float)res_lam, (float)x0_lam,
                 (float)ev_cap_pre, (float)ev_cap_post, (float)ev_cap_w};
  if (p.n <= 0) return ffi::Error::Success();
  const int nsm = num_sms();
  const size_t smem_w = align128(sizeof(PostFwdV2SmemT<6>)) + (size_t)(skip_wxs ? 4 : 5) * PF * PF * sizeof(__half);
  if (p.n > 2048 && (size_t)max_smem_optin() >= smem_w) {
    const int grid = min(nsm, (p.n + 95) / 96);
    if (skip_wxs) fused_post_fwd_v2_f128<true, false, 6, true><<<grid, 6 * 32, smem_w, stream>>>(p);
    else if (fuse_xin) fused_post_fwd_v2_f128<false, true, 6, true><<<grid, 6 * 32, smem_w, stream>>>(p);
    else fused_post_fwd_v2_f128<false, false, 6, true><<<grid, 6 * 32, smem_w, stream>>>(p);
    return launch_status();
  }
  if (p.n <= 8192) {
    constexpr size_t smem = sizeof(PostFwdV2SmemT<2>);
    const int grid = min(4 * nsm, (p.n + 31) / 32);
    if (skip_wxs) fused_post_fwd_v2_f128<true, false, 2><<<grid, 2 * 32, smem, stream>>>(p);
    else if (fuse_xin) fused_post_fwd_v2_f128<false, true, 2><<<grid, 2 * 32, smem, stream>>>(p);
    else fused_post_fwd_v2_f128<false, false, 2><<<grid, 2 * 32, smem, stream>>>(p);
  } else {
    constexpr size_t smem = sizeof(PostFwdV2SmemT<4>);
    const int grid = min(2 * nsm, (p.n + 63) / 64);
    if (skip_wxs) fused_post_fwd_v2_f128<true, false, 4><<<grid, 4 * 32, smem, stream>>>(p);
    else if (fuse_xin) fused_post_fwd_v2_f128<false, true, 4><<<grid, 4 * 32, smem, stream>>>(p);
    else fused_post_fwd_v2_f128<false, false, 4><<<grid, 4 * 32, smem, stream>>>(p);
  }
  return launch_status();
}

static ffi::Error FusedPostBwdV2Impl(
    cudaStream_t stream, F32 x1, F32 ev1, F32 gx_out, F32 gev_out, F32 z1_in, F32 eu_in, F32 ir_in,
    F16Buf W_hi, F16Buf W_lo, F32 Wex, S32 mdeg, F32 cdeg,
    RF32 y_x, RF32 y_ev, int64_t skip_wxs, double res_scale,
    double ev_cap_pre, double ev_cap_post, double ev_cap_w) {
  PostV2Params p{x1.typed_data(), ev1.typed_data(), gx_out.typed_data(), gev_out.typed_data(),
                 z1_in.typed_data(), eu_in.typed_data(), ir_in.typed_data(),
                 W_hi.typed_data(), W_lo.typed_data(),
                 nullptr, nullptr, Wex.typed_data(), nullptr,
                 mdeg.typed_data(), cdeg.typed_data(), nullptr, nullptr,
                 y_x->typed_data(), y_ev->typed_data(), nullptr, nullptr, nullptr, nullptr, nullptr,
                 (int)x1.dimensions()[0], (float)res_scale, 0.f,
                 (float)ev_cap_pre, (float)ev_cap_post, (float)ev_cap_w};
  if (p.n <= 0) return ffi::Error::Success();
  const int nsm = num_sms();
  const size_t smem_w = align128(sizeof(PostBwdV2SmemT<6>)) + (size_t)(skip_wxs ? 4 : 5) * PF * PF * sizeof(__half);
  if (p.n > 2048 && (size_t)max_smem_optin() >= smem_w) {
    const int grid = min(nsm, (p.n + 95) / 96);
    if (skip_wxs) fused_post_bwd_v2_f128<true, false, 6, true><<<grid, 6 * 32, smem_w, stream>>>(p);
    else fused_post_bwd_v2_f128<false, false, 6, true><<<grid, 6 * 32, smem_w, stream>>>(p);
    return launch_status();
  }
  if (p.n <= 8192) {
    constexpr size_t smem = sizeof(PostBwdV2SmemT<2>);
    const int grid = min(4 * nsm, (p.n + 31) / 32);
    if (skip_wxs) fused_post_bwd_v2_f128<true, false, 2><<<grid, 2 * 32, smem, stream>>>(p);
    else fused_post_bwd_v2_f128<false, false, 2><<<grid, 2 * 32, smem, stream>>>(p);
  } else {
    constexpr size_t smem = sizeof(PostBwdV2SmemT<4>);
    const int grid = min(2 * nsm, (p.n + 63) / 64);
    if (skip_wxs) fused_post_bwd_v2_f128<true, false, 4><<<grid, 4 * 32, smem, stream>>>(p);
    else fused_post_bwd_v2_f128<false, false, 4><<<grid, 4 * 32, smem, stream>>>(p);
  }
  return launch_status();
}

static ffi::Error FusedPostBwdV2G16Impl(
    cudaStream_t stream, F32 x1, F32 ev1, F32 gx_out, F32 gev_out, F32 z1_in, F32 eu_in, F32 ir_in,
    F16Buf W_hi, F16Buf W_lo, F32 Wex, S32 mdeg, F32 cdeg,
    RF32 y_x, ffi::ResultBuffer<ffi::F16> y_x16, RF32 y_ev, int64_t skip_wxs, double res_scale,
    double ev_cap_pre, double ev_cap_post, double ev_cap_w) {
  PostV2Params p{x1.typed_data(), ev1.typed_data(), gx_out.typed_data(), gev_out.typed_data(),
                 z1_in.typed_data(), eu_in.typed_data(), ir_in.typed_data(),
                 W_hi.typed_data(), W_lo.typed_data(),
                 nullptr, nullptr, Wex.typed_data(), nullptr,
                 mdeg.typed_data(), cdeg.typed_data(), nullptr, nullptr,
                 y_x->typed_data(), y_ev->typed_data(), reinterpret_cast<__half*>(y_x16->typed_data()),
                 nullptr, nullptr, nullptr, nullptr,
                 (int)x1.dimensions()[0], (float)res_scale, 0.f,
                 (float)ev_cap_pre, (float)ev_cap_post, (float)ev_cap_w};
  if (p.n <= 0) return ffi::Error::Success();
  const int nsm = num_sms();
  const size_t smem_w = align128(sizeof(PostBwdV2SmemT<6>)) + (size_t)(skip_wxs ? 4 : 5) * PF * PF * sizeof(__half);
  if (p.n > 2048 && (size_t)max_smem_optin() >= smem_w) {
    const int grid = min(nsm, (p.n + 95) / 96);
    if (skip_wxs) fused_post_bwd_v2_f128<true, true, 6, true><<<grid, 6 * 32, smem_w, stream>>>(p);
    else fused_post_bwd_v2_f128<false, true, 6, true><<<grid, 6 * 32, smem_w, stream>>>(p);
    return launch_status();
  }
  if (p.n <= 8192) {
    constexpr size_t smem = sizeof(PostBwdV2SmemT<2>);
    const int grid = min(4 * nsm, (p.n + 31) / 32);
    if (skip_wxs) fused_post_bwd_v2_f128<true, true, 2><<<grid, 2 * 32, smem, stream>>>(p);
    else fused_post_bwd_v2_f128<false, true, 2><<<grid, 2 * 32, smem, stream>>>(p);
  } else {
    constexpr size_t smem = sizeof(PostBwdV2SmemT<4>);
    const int grid = min(2 * nsm, (p.n + 63) / 64);
    if (skip_wxs) fused_post_bwd_v2_f128<true, true, 4><<<grid, 4 * 32, smem, stream>>>(p);
    else fused_post_bwd_v2_f128<false, true, 4><<<grid, 4 * 32, smem, stream>>>(p);
  }
  return launch_status();
}

static ffi::Error FusedHeadsFwdImpl(
    cudaStream_t stream, F32 x_mlp, F32 l0, S32 z, F16Buf W_hi, F16Buf W_lo,
    F32 We_l0, F32 b1, F32 w2, F32 e_sc, F32 e_off, F32 q_sh, F32 a_sh, F32 c_sh,
    RF32 e_loc, RF32 raw_q, RF32 a0, RF32 c6, RF32 h_pre, RF32 s_ac) {
  HeadsFwdParams p{x_mlp.typed_data(), l0.typed_data(), z.typed_data(),
                   W_hi.typed_data(), W_lo.typed_data(),
                   We_l0.typed_data(), b1.typed_data(), w2.typed_data(),
                   e_sc.typed_data(), e_off.typed_data(), q_sh.typed_data(), a_sh.typed_data(), c_sh.typed_data(),
                   e_loc->typed_data(), raw_q->typed_data(), a0->typed_data(), c6->typed_data(),
                   h_pre->typed_data(), s_ac->typed_data(), (int)x_mlp.dimensions()[0]};
  if (p.n <= 0) return ffi::Error::Success();
  const int nsm = num_sms();
  constexpr size_t smem_w = align128(sizeof(HeadsFwdSmemT<4>)) + (size_t)5 * PF * PF * sizeof(__half);
  if (p.n > 2048 && (size_t)max_smem_optin() >= smem_w) {
    const int grid = min(nsm, (p.n + 63) / 64);
    fused_heads_fwd_f128<4, true><<<grid, 4 * 32, smem_w, stream>>>(p);
    return launch_status();
  }
  if (p.n <= 8192) {
    constexpr size_t smem = sizeof(HeadsFwdSmemT<2>);
    const int grid = min(4 * nsm, (p.n + 31) / 32);
    fused_heads_fwd_f128<2><<<grid, 2 * 32, smem, stream>>>(p);
  } else {
    constexpr size_t smem = sizeof(HeadsFwdSmemT<4>);
    const int grid = min(2 * nsm, (p.n + 63) / 64);
    fused_heads_fwd_f128<4><<<grid, 4 * 32, smem, stream>>>(p);
  }
  return launch_status();
}

static ffi::Error FusedHeadsBwdImpl(
    cudaStream_t stream, F32 h_pre, F32 s_ac, S32 z, F32 g_e, F32 g_q, F32 g_a0, F32 g_c6,
    F16Buf W_hi, F16Buf W_lo, F32 We_l0, F32 w2, F32 e_sc,
    RF32 gx_mlp, RF32 g_l0, int64_t do_disp) {
  HeadsBwdParams p{h_pre.typed_data(), s_ac.typed_data(), z.typed_data(),
                   g_e.typed_data(), g_q.typed_data(), g_a0.typed_data(), g_c6.typed_data(),
                   W_hi.typed_data(), W_lo.typed_data(),
                   We_l0.typed_data(), w2.typed_data(), e_sc.typed_data(),
                   gx_mlp->typed_data(), g_l0->typed_data(), (int)h_pre.dimensions()[0], (int)do_disp};
  if (p.n <= 0) return ffi::Error::Success();
  const int nsm = num_sms();
  constexpr size_t smem_w = align128(sizeof(HeadsSmemT<6>)) + (size_t)5 * PF * PF * sizeof(__half);
  if (p.n > 2048 && (size_t)max_smem_optin() >= smem_w) {
    const int grid = min(nsm, (p.n + 95) / 96);
    fused_heads_bwd_f128<6, true><<<grid, 6 * 32, smem_w, stream>>>(p);
    return launch_status();
  }
  if (p.n <= 8192) {
    constexpr size_t smem = sizeof(HeadsSmemT<2>);
    const int grid = min(4 * nsm, (p.n + 31) / 32);
    fused_heads_bwd_f128<2><<<grid, 2 * 32, smem, stream>>>(p);
  } else {
    constexpr size_t smem = sizeof(HeadsSmemT<4>);
    const int grid = min(2 * nsm, (p.n + 63) / 64);
    fused_heads_bwd_f128<4><<<grid, 4 * 32, smem, stream>>>(p);
  }
  return launch_status();
}
#endif

// ===================================================================================== //
// 1b. Weight-Stationary 3-Stage FusedPostFwd & FusedPostBwd for F=256, ND=8, M=48 (Tauri-L)
//     Each stage pins its 256x256 FP16 W_hi ONCE in SMEM (132 KB, ZERO weight reloads!)
//     with warp-pair-local 64-thread barriers (bar.sync wp+1, 64 — ZERO __syncthreads() in loop!)
//     and 22-bit FP16x3 Tensor Cores; backward reuses saved (z1, l0_eu, ln1_st) -> ONLY 3 GEMMs!
// ===================================================================================== //
constexpr int PF2 = 256;
constexpr int PKT2 = PF2 / 16;   // 16 K-tiles
constexpr int PSTR2 = PF2 + 8;   // 264 halfs (528 B -> 16B aligned, bank-conflict-free)
constexpr int PND2 = 8;
constexpr int PM2 = 48;
constexpr int PWP2 = 4;          // 4 warp-pairs = 8 warps = 256 threads = 64 rows/tile
constexpr int PNW2 = PWP2 * 2;
constexpr int PBT2 = PWP2 * 16;
constexpr int PWP2_B3 = 3;       // Stage 3 Bwd: 3 warp-pairs = 6 warps = 192 threads -> 208 KB SMEM
constexpr int PNW2_B3 = PWP2_B3 * 2;
constexpr int PBT2_B3 = PWP2_B3 * 16;
constexpr float INV_PF2 = 1.f / (float)PF2;

union alignas(16) WarpBuf256 {
  struct {
    __half hi[16][PSTR2];
    __half lo[16][PSTR2];
  };
  float f[16][PSTR2];  // 16 * 264 * 4 = 16,896 B == sizeof(hi)+sizeof(lo), 0 bank conflicts!
};

__device__ __forceinline__ void bar_wp(int wp) {
  const int bid = wp + 1;
  asm volatile("bar.sync %0, 64;" :: "r"(bid) : "memory");
}

template <int NTH>
__device__ __forceinline__ void load_whi256(__half dst[PF2][PSTR2], const __half* __restrict__ src, int tid) {
  for (int i = tid; i < PF2 * (PF2 >> 3); i += NTH) {
    const int r = i >> 5, c8 = (i & 31) << 3;
    *reinterpret_cast<uint4*>(&dst[r][c8]) = *reinterpret_cast<const uint4*>(src + r * PF2 + c8);
  }
}

__device__ __forceinline__ void stage_f4_to_wb256_half(
    WarpBuf256& wb, const float* __restrict__ src, int base_row, int col_off, int n, int lane,
    int row_stride = PF2) {
  const int c4 = col_off + (lane << 2);
#pragma unroll 4
  for (int r = 0; r < 16; ++r) {
    const int gr = base_row + r;
    *reinterpret_cast<float4*>(&wb.f[r][c4]) =
        (gr < n) ? __ldg(reinterpret_cast<const float4*>(src + (size_t)gr * row_stride + c4))
                 : make_float4(0.f, 0.f, 0.f, 0.f);
  }
  __syncwarp();
}

__device__ __forceinline__ void load_acc256_half_coalesced(
    Acc16& c, WarpBuf256& wb, const float* __restrict__ src, int base_row, int col_off,
    int n, int lane, int g, int tig) {
  stage_f4_to_wb256_half(wb, src, base_row, col_off, n, lane);
  for_acc16(c, [&](int nt, float4& v) {
    const int col = col_off + nt * 8 + 2 * tig;
    const float2 f0 = *reinterpret_cast<const float2*>(&wb.f[g][col]);
    const float2 f1 = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
    v = make_float4(f0.x, f0.y, f1.x, f1.y);
  });
  __syncwarp();
}

template <bool STREAM = false>
__device__ __forceinline__ void store_acc256_half_coalesced(
    const Acc16& c, WarpBuf256& wb, float* __restrict__ dst, int base_row, int col_off,
    int n, int lane, int g, int tig) {
  for_acc16(c, [&](int nt, const float4& v) {
    const int col = col_off + nt * 8 + 2 * tig;
    *reinterpret_cast<float2*>(&wb.f[g][col]) = make_float2(v.x, v.y);
    *reinterpret_cast<float2*>(&wb.f[g + 8][col]) = make_float2(v.z, v.w);
  });
  __syncwarp();
  const int c4 = col_off + (lane << 2);
#pragma unroll 4
  for (int r = 0; r < 16; ++r) {
    const int gr = base_row + r;
    if (gr < n) {
      const float4 v = *reinterpret_cast<const float4*>(&wb.f[r][c4]);
      if constexpr (STREAM) __stcs(reinterpret_cast<float4*>(dst + (size_t)gr * PF2 + c4), v);
      else *reinterpret_cast<float4*>(dst + (size_t)gr * PF2 + c4) = v;
    }
  }
  __syncwarp();
}

template <bool WRITE_F16>
__device__ __forceinline__ void store_acc256_half_coalesced_dual(
    const Acc16& c, WarpBuf256& wb, float* __restrict__ dst, __half* __restrict__ dst16,
    int base_row, int col_off, int n, int lane, int g, int tig) {
  for_acc16(c, [&](int nt, const float4& v) {
    const int col = col_off + nt * 8 + 2 * tig;
    *reinterpret_cast<float2*>(&wb.f[g][col]) = make_float2(v.x, v.y);
    *reinterpret_cast<float2*>(&wb.f[g + 8][col]) = make_float2(v.z, v.w);
  });
  __syncwarp();
  const int c4 = col_off + (lane << 2);
#pragma unroll 4
  for (int r = 0; r < 16; ++r) {
    const int gr = base_row + r;
    if (gr < n) {
      const float4 v = *reinterpret_cast<const float4*>(&wb.f[r][c4]);
      *reinterpret_cast<float4*>(dst + (size_t)gr * PF2 + c4) = v;
      if constexpr (WRITE_F16) {
        const __half2 h0 = __floats2half2_rn(v.x, v.y);
        const __half2 h1 = __floats2half2_rn(v.z, v.w);
        *reinterpret_cast<uint2*>(dst16 + (size_t)gr * PF2 + c4) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
      }
    }
  }
  __syncwarp();
}

__device__ __forceinline__ void store_acc_wb256(WarpBuf256& wb, int wp, int g, int tig, int col_off, const Acc16& c) {
  bar_wp(wp);
  for_acc16(c, [&](int nt, const float4& v) {
    const int col = col_off + nt * 8 + 2 * tig;
    uint32_t h0, l0, h1, l1;
    split_f16x2(v.x, v.y, h0, l0);
    split_f16x2(v.z, v.w, h1, l1);
    *reinterpret_cast<uint32_t*>(&wb.hi[g][col]) = h0;
    *reinterpret_cast<uint32_t*>(&wb.lo[g][col]) = l0;
    *reinterpret_cast<uint32_t*>(&wb.hi[g + 8][col]) = h1;
    *reinterpret_cast<uint32_t*>(&wb.lo[g + 8][col]) = l1;
  });
}

template <bool TRANS>
__device__ __forceinline__ void mm_ws_f256(
    Acc16& out, const WarpBuf256& wb, const __half W_hi[PF2][PSTR2],
    const __half* __restrict__ W_lo_mat, int wp, int wh, int lane) {
  const int col_off = wh * 128;
  for_acc16(out, [&](int, float4& v) { v = make_float4(0.f, 0.f, 0.f, 0.f); });
  const uint4* wlo_base = reinterpret_cast<const uint4*>(W_lo_mat) + (wh * 8) * 32 + lane;

  auto run_half = [&](int h_off, float4& o0, float4& o1, float4& o2, float4& o3,
                      float4& o4, float4& o5, float4& o6, float4& o7) {
    float4 c0 = make_float4(0.f, 0.f, 0.f, 0.f), c1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 c2 = make_float4(0.f, 0.f, 0.f, 0.f), c3 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 c4 = make_float4(0.f, 0.f, 0.f, 0.f), c5 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 c6 = make_float4(0.f, 0.f, 0.f, 0.f), c7 = make_float4(0.f, 0.f, 0.f, 0.f);
    const int j0 = h_off >> 1;
#pragma unroll 1
    for (int kt = 0; kt < PKT2; ++kt) {
      uint32_t ahi[4], alo[4];
      ldm_a4_f16(ahi, &wb.hi[0][kt * 16], PSTR2, lane);
      ldm_a4_f16(alo, &wb.lo[0][kt * 16], PSTR2, lane);
      const uint4* wlo_kt = wlo_base + kt * (16 * 32) + j0 * 32;
      uint4 bl_cur = __ldg(wlo_kt);
      auto sp = [&](int jj, float4& oa, float4& ob, float4& ca, float4& cb) {
        const int nt2 = h_off + jj * 2;
        const uint4 bl_nxt = (jj + 1 < 4) ? __ldg(wlo_kt + (jj + 1) * 32) : bl_cur;
        uint32_t bhi[4];
        if constexpr (!TRANS) ldm_b4_f16(bhi, &W_hi[col_off + nt2 * 8][kt * 16], PSTR2, lane);
        else ldm_b4_f16_trans(bhi, &W_hi[kt * 16][col_off + nt2 * 8], PSTR2, lane);
        mma_f16_4(oa, ahi, bhi[0], bhi[1]);     mma_f16_4(ob, ahi, bhi[2], bhi[3]);
        mma_f16_4(ca, alo, bhi[0], bhi[1]);     mma_f16_4(cb, alo, bhi[2], bhi[3]);
        mma_f16_4(ca, ahi, bl_cur.x, bl_cur.y); mma_f16_4(cb, ahi, bl_cur.z, bl_cur.w);
        bl_cur = bl_nxt;
      };
      sp(0, o0, o1, c0, c1);
      sp(1, o2, o3, c2, c3);
      sp(2, o4, o5, c4, c5);
      sp(3, o6, o7, c6, c7);
    }
    auto fold = [](float4& o, const float4& c) {
      o.x = fmaf(c.x, INV_LO_SCALE, o.x); o.y = fmaf(c.y, INV_LO_SCALE, o.y);
      o.z = fmaf(c.z, INV_LO_SCALE, o.z); o.w = fmaf(c.w, INV_LO_SCALE, o.w);
    };
    fold(o0, c0); fold(o1, c1); fold(o2, c2); fold(o3, c3);
    fold(o4, c4); fold(o5, c5); fold(o6, c6); fold(o7, c7);
  };
  run_half(0, out.v0, out.v1, out.v2, out.v3, out.v4, out.v5, out.v6, out.v7);
  run_half(8, out.v8, out.v9, out.v10, out.v11, out.v12, out.v13, out.v14, out.v15);
  bar_wp(wp);
}

template <typename RedT>
__device__ __forceinline__ void red_wp2(RedT& red, int wp, int wh, int g, int tig, float& a0, float& a1) {
  a0 = sum4(a0); a1 = sum4(a1);
  if (tig == 0) { red[wp][wh][g][0] = a0; red[wp][wh][g + 8][0] = a1; }
  bar_wp(wp);
  a0 = red[wp][0][g][0] + red[wp][1][g][0];
  a1 = red[wp][0][g + 8][0] + red[wp][1][g + 8][0];
  bar_wp(wp);
}

template <typename RedT>
__device__ __forceinline__ void red_wp4(
    RedT& red, int wp, int wh, int g, int tig, float& a0, float& a1, float& b0, float& b1) {
  a0 = sum4(a0); a1 = sum4(a1); b0 = sum4(b0); b1 = sum4(b1);
  if (tig == 0) {
    red[wp][wh][g][0] = a0; red[wp][wh][g + 8][0] = a1;
    red[wp][wh][g][1] = b0; red[wp][wh][g + 8][1] = b1;
  }
  bar_wp(wp);
  a0 = red[wp][0][g][0] + red[wp][1][g][0];
  a1 = red[wp][0][g + 8][0] + red[wp][1][g + 8][0];
  b0 = red[wp][0][g][1] + red[wp][1][g][1];
  b1 = red[wp][0][g + 8][1] + red[wp][1][g + 8][1];
  bar_wp(wp);
}

// ---- Stage 1 Fwd: LN1 + SiLU + W1 + b1 -> z1 [N, 256], ln1_st [N, 2] -----------------
struct Post256S1Smem {
  __half W_hi[PF2][PSTR2];
  WarpBuf256 wb[PWP2];
  float red[PWP2][2][16][2];
  float b1[PF2], ln1_s[PF2], ln1_b[PF2];
};

template <bool TAURI_FAST>
__global__ void __launch_bounds__(PNW2 * 32, 1) post256_fwd_s1(
    const float* __restrict__ x1, const __half* __restrict__ W1_hi, const __half* __restrict__ W1_lo,
    const float* __restrict__ b1, const float* __restrict__ ln1_s, const float* __restrict__ ln1_b,
    float* __restrict__ z1_out, float* __restrict__ ln1_st, int n, int ln1, int rms_norm) {
  extern __shared__ uint8_t raw[];
  auto& sm = *reinterpret_cast<Post256S1Smem*>(raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wp = warp >> 1, wh = warp & 1, col_off = wh * 128;
  load_whi256<PNW2 * 32>(sm.W_hi, W1_hi, tid);
  sm.b1[tid] = b1[tid]; sm.ln1_s[tid] = ln1_s[tid]; sm.ln1_b[tid] = ln1_b[tid];
  __syncthreads();

  const int total_tiles = (n + PBT2 - 1) / PBT2;
  WarpBuf256& wb = sm.wb[wp];
  for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const int base_row = tile * PBT2 + wp * 16, r0 = base_row + g, r1 = r0 + 8;
    const bool v0 = r0 < n, v1 = r1 < n;
    Acc16 c;
    load_acc256_half_coalesced(c, wb, x1, base_row, col_off, n, lane, g, tig);

    float ir0 = 1.f, ir1 = 1.f, m0 = 0.f, m1 = 0.f;
    if constexpr (TAURI_FAST) {
      float s0 = 0.f, s1 = 0.f;
      for_acc16(c, [&](int, const float4& v) {
        s0 = fmaf(v.x, v.x, fmaf(v.y, v.y, s0)); s1 = fmaf(v.z, v.z, fmaf(v.w, v.w, s1));
      });
      red_wp2(sm.red, wp, wh, g, tig, s0, s1);
      ir0 = rsqrtf(s0 * INV_PF2 + EPS); ir1 = rsqrtf(s1 * INV_PF2 + EPS);
      for_acc16(c, [&](int, float4& v) {
        v = make_float4(silu_f(v.x * ir0), silu_f(v.y * ir0), silu_f(v.z * ir1), silu_f(v.w * ir1));
      });
    } else if (ln1) {
      float s0 = 0.f, s1 = 0.f;
      for_acc16(c, [&](int, const float4& v) {
        s0 = fmaf(v.x, v.x, fmaf(v.y, v.y, s0)); s1 = fmaf(v.z, v.z, fmaf(v.w, v.w, s1));
        if (!rms_norm) { m0 += v.x + v.y; m1 += v.z + v.w; }
      });
      if (rms_norm) {
        red_wp2(sm.red, wp, wh, g, tig, s0, s1);
        ir0 = rsqrtf(s0 * INV_PF2 + EPS); ir1 = rsqrtf(s1 * INV_PF2 + EPS);
        for_acc16(c, [&](int, float4& v) {
          v = make_float4(silu_f(v.x * ir0), silu_f(v.y * ir0), silu_f(v.z * ir1), silu_f(v.w * ir1));
        });
      } else {
        red_wp4(sm.red, wp, wh, g, tig, s0, s1, m0, m1);
        s0 *= INV_PF2; s1 *= INV_PF2; m0 *= INV_PF2; m1 *= INV_PF2;
        ir0 = rsqrtf(fmaxf(s0 - m0 * m0, 0.f) + EPS); ir1 = rsqrtf(fmaxf(s1 - m1 * m1, 0.f) + EPS);
        for_acc16(c, [&](int nt, float4& v) {
          const int col = col_off + nt * 8 + 2 * tig;
          const float2 sc = *reinterpret_cast<const float2*>(&sm.ln1_s[col]);
          const float2 bi = *reinterpret_cast<const float2*>(&sm.ln1_b[col]);
          v = make_float4(silu_f(fmaf((v.x - m0) * ir0, sc.x, bi.x)), silu_f(fmaf((v.y - m0) * ir0, sc.y, bi.y)),
                          silu_f(fmaf((v.z - m1) * ir1, sc.x, bi.x)), silu_f(fmaf((v.w - m1) * ir1, sc.y, bi.y)));
        });
      }
    } else {
      for_acc16(c, [&](int, float4& v) { v = make_float4(silu_f(v.x), silu_f(v.y), silu_f(v.z), silu_f(v.w)); });
    }
    if (wh == 0 && tig == 0) {
      if (v0) *reinterpret_cast<float2*>(ln1_st + (size_t)r0 * 2) = make_float2(ir0, m0);
      if (v1) *reinterpret_cast<float2*>(ln1_st + (size_t)r1 * 2) = make_float2(ir1, m1);
    }

    store_acc_wb256(wb, wp, g, tig, col_off, c);
    bar_wp(wp);
    mm_ws_f256<false>(c, wb, sm.W_hi, W1_lo, wp, wh, lane);
    for_acc16(c, [&](int nt, float4& v) {
      const float2 b = *reinterpret_cast<const float2*>(&sm.b1[col_off + nt * 8 + 2 * tig]);
      v.x += b.x; v.y += b.y; v.z += b.x; v.w += b.y;
    });
    store_acc256_half_coalesced(c, wb, z1_out, base_row, col_off, n, lane, g, tig);
  }
}

// ---- Stage 2 Fwd: silu(z1) @ W2 + b2 + x_n1 -> x_mlp; l0, eu -> l0_eu, y_ev ----------
struct Post256S2FwdSmem {
  __half W_hi[PF2][PSTR2];
  WarpBuf256 wb[PWP2];
  float red[PWP2][2][16][PND2];
  float l0[PBT2][PND2], eu[PBT2][PND2], a1[PBT2][PND2];
  float b2[PF2], ln1_s[PF2], ln1_b[PF2];
  float Wxe[PF2][PND2], Wee[PND2][PND2], be[PND2], cdeg[PND2];
  int mdeg[PM2];
};

template <bool TAURI_FAST>
__global__ void __launch_bounds__(PNW2 * 32, 1) post256_fwd_s2(
    const float* __restrict__ z1, const float* __restrict__ x1, const float* __restrict__ ev1,
    const float* __restrict__ ln1_st, const __half* __restrict__ W2_hi, const __half* __restrict__ W2_lo,
    const float* __restrict__ b2, const float* __restrict__ Wex, const float* __restrict__ bex,
    const float* __restrict__ ln1_s, const float* __restrict__ ln1_b,
    const int* __restrict__ mdeg, const float* __restrict__ cdeg,
    float* __restrict__ x_mlp_out, float* __restrict__ y_ev, float* __restrict__ l0_eu,
    int n, int ln1, int rms_norm, float cap_pre, float cap_post, float cap_w) {
  extern __shared__ uint8_t raw[];
  auto& sm = *reinterpret_cast<Post256S2FwdSmem*>(raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wp = warp >> 1, wh = warp & 1, col_off = wh * 128;
  load_whi256<PNW2 * 32>(sm.W_hi, W2_hi, tid);
  sm.b2[tid] = b2[tid]; sm.ln1_s[tid] = ln1_s[tid]; sm.ln1_b[tid] = ln1_b[tid];
  for (int d = 0; d < PND2; ++d) sm.Wxe[tid][d] = Wex[tid * (PF2 + PND2) + PF2 + d];
  if (tid < PND2) {
    sm.be[tid] = bex[PF2 + tid]; sm.cdeg[tid] = cdeg[tid];
    for (int d = 0; d < PND2; ++d) sm.Wee[tid][d] = Wex[(PF2 + tid) * (PF2 + PND2) + PF2 + d];
  }
  if (tid < PM2) sm.mdeg[tid] = mdeg[tid];
  __syncthreads();

  const int total_tiles = (n + PBT2 - 1) / PBT2;
  WarpBuf256& wb = sm.wb[wp];
  for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const int base_row = tile * PBT2 + wp * 16, r0 = base_row + g, r1 = r0 + 8;
    const int lr0 = wp * 16 + g, lr1 = lr0 + 8;
    const bool v0 = r0 < n, v1 = r1 < n;
    const float *x1_r0 = x1 + (size_t)r0 * PF2 + col_off + 2 * tig;
    const float *x1_r1 = x1 + (size_t)r1 * PF2 + col_off + 2 * tig;
    const float2 st0 = ldg_f2(ln1_st + (size_t)r0 * 2, v0);
    const float2 st1 = ldg_f2(ln1_st + (size_t)r1 * 2, v1);

    // 8-way parallel l0 across (wh, tig) over PM2=48 components
    {
      float la[PND2], lb[PND2];
#pragma unroll
      for (int d = 0; d < PND2; ++d) la[d] = lb[d] = 0.f;
      const int m_base = (wh * 4 + tig) * 6;
#pragma unroll
      for (int k2 = 0; k2 < 6; k2 += 2) {
        const int m = m_base + k2;
        const float2 e0 = ldg_f2(ev1 + (size_t)r0 * PM2 + m, v0);
        const float2 e1 = ldg_f2(ev1 + (size_t)r1 * PM2 + m, v1);
        const int d0 = sm.mdeg[m], d1 = sm.mdeg[m + 1];
        la[d0] = fmaf(e0.x, e0.x, la[d0]); lb[d0] = fmaf(e1.x, e1.x, lb[d0]);
        la[d1] = fmaf(e0.y, e0.y, la[d1]); lb[d1] = fmaf(e1.y, e1.y, lb[d1]);
      }
#pragma unroll
      for (int d = 0; d < PND2; ++d) {
        la[d] = sum4(la[d]); lb[d] = sum4(lb[d]);
        if (tig == 0) { sm.red[wp][wh][g][d] = la[d]; sm.red[wp][wh][g + 8][d] = lb[d]; }
      }
    }

    Acc16 c;
    load_acc256_half_coalesced(c, wb, z1, base_row, col_off, n, lane, g, tig);
    for_acc16(c, [&](int, float4& v) { v = make_float4(silu_f(v.x), silu_f(v.y), silu_f(v.z), silu_f(v.w)); });
    store_acc_wb256(wb, wp, g, tig, col_off, c);
    bar_wp(wp);  // syncs both wb AND sm.red for l0!

    if (wh == 0 && tig == 0) {
#pragma unroll
      for (int d = 0; d < PND2; ++d) {
        const float s0_0 = sm.red[wp][0][g][d] + sm.red[wp][1][g][d];
        const float s0_1 = sm.red[wp][0][g + 8][d] + sm.red[wp][1][g + 8][d];
        float al0, fp0, rc0, al1, fp1, rc1;
        ev_cap_eval_f(s0_0, cap_pre, cap_w, al0, fp0, rc0);
        ev_cap_eval_f(s0_1, cap_pre, cap_w, al1, fp1, rc1);
        sm.l0[lr0][d] = rc0 * sm.cdeg[d]; sm.a1[lr0][d] = al0;
        sm.l0[lr1][d] = rc1 * sm.cdeg[d]; sm.a1[lr1][d] = al1;
      }
    }

    mm_ws_f256<false>(c, wb, sm.W_hi, W2_lo, wp, wh, lane);
    stage_f4_to_wb256_half(wb, x1, base_row, col_off, n, lane);
    for_acc16(c, [&](int nt, float4& v) {
      const int col = col_off + nt * 8 + 2 * tig;
      const float2 b = *reinterpret_cast<const float2*>(&sm.b2[col]);
      float2 x0 = *reinterpret_cast<const float2*>(&wb.f[g][col]);
      float2 x1v = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
      eval_xn1<TAURI_FAST>(x0, x1v, sm.ln1_s, sm.ln1_b, ln1, rms_norm, col, st0.x, st1.x, st0.y, st1.y);
      v.x += b.x + x0.x; v.y += b.y + x0.y; v.z += b.x + x1v.x; v.w += b.y + x1v.y;
    });
    __syncwarp();
    store_acc256_half_coalesced(c, wb, x_mlp_out, base_row, col_off, n, lane, g, tig);

    // eu = x_mlp @ Wxe + l0 @ Wee + be -> l0_eu & y_ev
    bar_wp(wp);  // ensures sm.red from l0 was consumed before overwrite
#pragma unroll
    for (int d = 0; d < PND2; ++d) {
      float acc0 = 0.f, acc1 = 0.f;
      for_acc16(c, [&](int nt, const float4& v) {
        const int col = col_off + nt * 8 + 2 * tig;
        acc0 = fmaf(v.x, sm.Wxe[col][d], fmaf(v.y, sm.Wxe[col + 1][d], acc0));
        acc1 = fmaf(v.z, sm.Wxe[col][d], fmaf(v.w, sm.Wxe[col + 1][d], acc1));
      });
      acc0 = sum4(acc0); acc1 = sum4(acc1);
      if (tig == 0) { sm.red[wp][wh][g][d] = acc0; sm.red[wp][wh][g + 8][d] = acc1; }
    }
    bar_wp(wp);
    if (wh == 0 && tig == 0) {
#pragma unroll
      for (int d = 0; d < PND2; ++d) {
        float acc0 = sm.red[wp][0][g][d] + sm.red[wp][1][g][d] + sm.be[d];
        float acc1 = sm.red[wp][0][g + 8][d] + sm.red[wp][1][g + 8][d] + sm.be[d];
#pragma unroll
        for (int k = 0; k < PND2; ++k) {
          acc0 = fmaf(sm.l0[lr0][k], sm.Wee[k][d], acc0);
          acc1 = fmaf(sm.l0[lr1][k], sm.Wee[k][d], acc1);
        }
        sm.eu[lr0][d] = acc0; sm.eu[lr1][d] = acc1;
      }
      if (v0) {
        *reinterpret_cast<float4*>(l0_eu + (size_t)r0 * 16 + 0)  = make_float4(sm.l0[lr0][0], sm.l0[lr0][1], sm.l0[lr0][2], sm.l0[lr0][3]);
        *reinterpret_cast<float4*>(l0_eu + (size_t)r0 * 16 + 4)  = make_float4(sm.l0[lr0][4], sm.l0[lr0][5], sm.l0[lr0][6], sm.l0[lr0][7]);
        *reinterpret_cast<float4*>(l0_eu + (size_t)r0 * 16 + 8)  = make_float4(sm.eu[lr0][0], sm.eu[lr0][1], sm.eu[lr0][2], sm.eu[lr0][3]);
        *reinterpret_cast<float4*>(l0_eu + (size_t)r0 * 16 + 12) = make_float4(sm.eu[lr0][4], sm.eu[lr0][5], sm.eu[lr0][6], sm.eu[lr0][7]);
      }
      if (v1) {
        *reinterpret_cast<float4*>(l0_eu + (size_t)r1 * 16 + 0)  = make_float4(sm.l0[lr1][0], sm.l0[lr1][1], sm.l0[lr1][2], sm.l0[lr1][3]);
        *reinterpret_cast<float4*>(l0_eu + (size_t)r1 * 16 + 4)  = make_float4(sm.l0[lr1][4], sm.l0[lr1][5], sm.l0[lr1][6], sm.l0[lr1][7]);
        *reinterpret_cast<float4*>(l0_eu + (size_t)r1 * 16 + 8)  = make_float4(sm.eu[lr1][0], sm.eu[lr1][1], sm.eu[lr1][2], sm.eu[lr1][3]);
        *reinterpret_cast<float4*>(l0_eu + (size_t)r1 * 16 + 12) = make_float4(sm.eu[lr1][4], sm.eu[lr1][5], sm.eu[lr1][6], sm.eu[lr1][7]);
      }
#pragma unroll
      for (int d = 0; d < PND2; ++d) {
        const float ic = 1.f / sm.cdeg[d];
        sm.eu[lr0][d] = ev_cap_post_eff_f(sm.eu[lr0][d], sm.a1[lr0][d], sm.l0[lr0][d] * ic, cap_post, cap_w);
        sm.eu[lr1][d] = ev_cap_post_eff_f(sm.eu[lr1][d], sm.a1[lr1][d], sm.l0[lr1][d] * ic, cap_post, cap_w);
      }
    }
    bar_wp(wp);
    {
      const int m_base = (wh * 4 + tig) * 6;
      auto write_ev = [&](int r, int lr) {
        float* dst = y_ev + (size_t)r * PM2;
#pragma unroll
        for (int k2 = 0; k2 < 6; k2 += 2) {
          const int m = m_base + k2;
          const float2 ev = __ldg(reinterpret_cast<const float2*>(ev1 + (size_t)r * PM2 + m));
          *reinterpret_cast<float2*>(dst + m) = make_float2(
              ev.x * sm.eu[lr][sm.mdeg[m]], ev.y * sm.eu[lr][sm.mdeg[m + 1]]);
        }
      };
      if (v0) write_ev(r0, lr0);
      if (v1) write_ev(r1, lr1);
    }
    bar_wp(wp);
  }
}

// ---- Stage 3 Fwd: x_mlp + x_mlp @ Wxs + bs + l0 @ Wes -> y_x -------------------------
struct Post256S3FwdSmem {
  __half W_hi[PF2][PSTR2];
  WarpBuf256 wb[PWP2];
  float bs[PF2];
  float Wes[PND2][PF2];
};

#if VF == 256
__global__ void __launch_bounds__(PNW2 * 32, 1) post256_fwd_s3(
    const float* __restrict__ x_mlp, const float* __restrict__ l0_eu,
    const __half* __restrict__ Wxs_hi, const __half* __restrict__ Wxs_lo,
    const float* __restrict__ Wex, const float* __restrict__ bex,
    float* __restrict__ y_x, int n) {
  extern __shared__ uint8_t raw[];
  auto& sm = *reinterpret_cast<Post256S3FwdSmem*>(raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wp = warp >> 1, wh = warp & 1, col_off = wh * 128;
  load_whi256<PNW2 * 32>(sm.W_hi, Wxs_hi, tid);
  sm.bs[tid] = bex[tid];
  for (int d = 0; d < PND2; ++d) sm.Wes[d][tid] = Wex[(PF2 + d) * (PF2 + PND2) + tid];
  __syncthreads();

  const int total_tiles = (n + PBT2 - 1) / PBT2;
  WarpBuf256& wb = sm.wb[wp];
  for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const int base_row = tile * PBT2 + wp * 16, r0 = base_row + g, r1 = r0 + 8;
    const bool v0 = r0 < n, v1 = r1 < n;
    Acc16 c, xm_acc;
    load_acc256_half_coalesced(c, wb, x_mlp, base_row, col_off, n, lane, g, tig);
    xm_acc = c;
    store_acc_wb256(wb, wp, g, tig, col_off, c);
    bar_wp(wp);
    mm_ws_f256<false>(c, wb, sm.W_hi, Wxs_lo, wp, wh, lane);

    const float4 l0_0a = v0 ? __ldg(reinterpret_cast<const float4*>(l0_eu + (size_t)r0 * 16 + 0)) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 l0_0b = v0 ? __ldg(reinterpret_cast<const float4*>(l0_eu + (size_t)r0 * 16 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 l0_1a = v1 ? __ldg(reinterpret_cast<const float4*>(l0_eu + (size_t)r1 * 16 + 0)) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 l0_1b = v1 ? __ldg(reinterpret_cast<const float4*>(l0_eu + (size_t)r1 * 16 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float l0_0[PND2] = {l0_0a.x, l0_0a.y, l0_0a.z, l0_0a.w, l0_0b.x, l0_0b.y, l0_0b.z, l0_0b.w};
    const float l0_1[PND2] = {l0_1a.x, l0_1a.y, l0_1a.z, l0_1a.w, l0_1b.x, l0_1b.y, l0_1b.z, l0_1b.w};
    for_acc16_2(c, xm_acc, [&](int nt, float4& v, const float4& xm) {
      const int col = col_off + nt * 8 + 2 * tig;
      const float2 b = *reinterpret_cast<const float2*>(&sm.bs[col]);
      float s0x = v.x + b.x + xm.x, s0y = v.y + b.y + xm.y;
      float s1x = v.z + b.x + xm.z, s1y = v.w + b.y + xm.w;
#pragma unroll
      for (int d = 0; d < PND2; ++d) {
        const float2 w = *reinterpret_cast<const float2*>(&sm.Wes[d][col]);
        s0x = fmaf(l0_0[d], w.x, s0x); s0y = fmaf(l0_0[d], w.y, s0y);
        s1x = fmaf(l0_1[d], w.x, s1x); s1y = fmaf(l0_1[d], w.y, s1y);
      }
      v = make_float4(s0x, s0y, s1x, s1y);
    });
    store_acc256_half_coalesced(c, wb, y_x, base_row, col_off, n, lane, g, tig);
  }
}
#endif

// ---- Stage 3 Bwd: y_ev + g_x_mlp = gx + gx @ Wxs^T + geu @ Wxe^T ---------------------
struct Post256S3BwdSmem {
  __half W_hi[PF2][PSTR2];
  WarpBuf256 wb[PWP2_B3];
  float red[PWP2_B3][2][16][PND2], red2[PWP2_B3][2][16][PND2];
  float geu[PBT2_B3][PND2], gl0[PBT2_B3][PND2], ev_a[PBT2_B3][PND2];
  float Wes[PND2][PF2], Wxe[PF2][PND2], Wee[PND2][PND2], cdeg[PND2];
  int mdeg[PM2];
};

#if VF == 256
__global__ void __launch_bounds__(PNW2_B3 * 32, 1) post256_bwd_s3(
    const float* __restrict__ ev1, const float* __restrict__ gx_out, const float* __restrict__ gev_out,
    const float* __restrict__ l0_eu, const __half* __restrict__ Wxs_hi, const __half* __restrict__ WxsT_lo,
    const float* __restrict__ Wex, const int* __restrict__ mdeg, const float* __restrict__ cdeg,
    float* __restrict__ g_x_mlp_out, float* __restrict__ y_ev, int n,
    float cap_pre, float cap_post, float cap_w) {
  extern __shared__ uint8_t raw[];
  auto& sm = *reinterpret_cast<Post256S3BwdSmem*>(raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wp = warp >> 1, wh = warp & 1, col_off = wh * 128;
  load_whi256<PNW2_B3 * 32>(sm.W_hi, Wxs_hi, tid);
  for (int i = tid; i < PF2; i += PNW2_B3 * 32) {
    for (int d = 0; d < PND2; ++d) {
      sm.Wes[d][i] = Wex[(PF2 + d) * (PF2 + PND2) + i];
      sm.Wxe[i][d] = Wex[i * (PF2 + PND2) + PF2 + d];
    }
  }
  if (tid < PND2) {
    sm.cdeg[tid] = cdeg[tid];
    for (int d = 0; d < PND2; ++d) sm.Wee[tid][d] = Wex[(PF2 + tid) * (PF2 + PND2) + PF2 + d];
  }
  if (tid < PM2) sm.mdeg[tid] = mdeg[tid];
  __syncthreads();

  const int total_tiles = (n + PBT2_B3 - 1) / PBT2_B3;
  WarpBuf256& wb = sm.wb[wp];
  for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const int base_row = tile * PBT2_B3 + wp * 16, r0 = base_row + g, r1 = r0 + 8;
    const int lr0 = wp * 16 + g, lr1 = lr0 + 8;
    const bool v0 = r0 < n, v1 = r1 < n;

    // 1. s0 & D across (wh, tig)
    {
      float la[PND2], lb[PND2], ga[PND2], gb[PND2];
#pragma unroll
      for (int d = 0; d < PND2; ++d) la[d] = lb[d] = ga[d] = gb[d] = 0.f;
      const int m_base = (wh * 4 + tig) * 6;
#pragma unroll
      for (int k2 = 0; k2 < 6; k2 += 2) {
        const int m = m_base + k2;
        const float2 e0 = ldg_f2(ev1 + (size_t)r0 * PM2 + m, v0);
        const float2 e1 = ldg_f2(ev1 + (size_t)r1 * PM2 + m, v1);
        const float2 g0 = ldg_f2(gev_out + (size_t)r0 * PM2 + m, v0);
        const float2 g1 = ldg_f2(gev_out + (size_t)r1 * PM2 + m, v1);
        const int d0 = sm.mdeg[m], d1 = sm.mdeg[m + 1];
        la[d0] = fmaf(e0.x, e0.x, la[d0]); lb[d0] = fmaf(e1.x, e1.x, lb[d0]);
        la[d1] = fmaf(e0.y, e0.y, la[d1]); lb[d1] = fmaf(e1.y, e1.y, lb[d1]);
        ga[d0] = fmaf(g0.x, e0.x, ga[d0]); gb[d0] = fmaf(g1.x, e1.x, gb[d0]);
        ga[d1] = fmaf(g0.y, e0.y, ga[d1]); gb[d1] = fmaf(g1.y, e1.y, gb[d1]);
      }
#pragma unroll
      for (int d = 0; d < PND2; ++d) {
        la[d] = sum4(la[d]); lb[d] = sum4(lb[d]);
        ga[d] = sum4(ga[d]); gb[d] = sum4(gb[d]);
        if (tig == 0) {
          sm.red2[wp][wh][g][d] = la[d]; sm.red2[wp][wh][g + 8][d] = lb[d];
          sm.red[wp][wh][g][d] = ga[d];  sm.red[wp][wh][g + 8][d] = gb[d];
        }
      }
    }

    Acc16 c, gp_acc;
    load_acc256_half_coalesced(c, wb, gx_out, base_row, col_off, n, lane, g, tig);
    gp_acc = c;
    store_acc_wb256(wb, wp, g, tig, col_off, c);
    bar_wp(wp);  // syncs wb, sm.red(D), and sm.red2(s0)

    float b0_0[PND2], b0_1[PND2], c1_0[PND2], c1_1[PND2];
    if (wh == 0 && tig == 0) {
      const float4 eu0a = v0 ? __ldg(reinterpret_cast<const float4*>(l0_eu + (size_t)r0 * 16 + 8))  : make_float4(0.f, 0.f, 0.f, 0.f);
      const float4 eu0b = v0 ? __ldg(reinterpret_cast<const float4*>(l0_eu + (size_t)r0 * 16 + 12)) : make_float4(0.f, 0.f, 0.f, 0.f);
      const float4 eu1a = v1 ? __ldg(reinterpret_cast<const float4*>(l0_eu + (size_t)r1 * 16 + 8))  : make_float4(0.f, 0.f, 0.f, 0.f);
      const float4 eu1b = v1 ? __ldg(reinterpret_cast<const float4*>(l0_eu + (size_t)r1 * 16 + 12)) : make_float4(0.f, 0.f, 0.f, 0.f);
      const float eu0[PND2] = {eu0a.x, eu0a.y, eu0a.z, eu0a.w, eu0b.x, eu0b.y, eu0b.z, eu0b.w};
      const float eu1[PND2] = {eu1a.x, eu1a.y, eu1a.z, eu1a.w, eu1b.x, eu1b.y, eu1b.z, eu1b.w};
#pragma unroll
      for (int d = 0; d < PND2; ++d) {
        const float s0_0 = sm.red2[wp][0][g][d] + sm.red2[wp][1][g][d];
        const float s0_1 = sm.red2[wp][0][g + 8][d] + sm.red2[wp][1][g + 8][d];
        const float d_0 = sm.red[wp][0][g][d] + sm.red[wp][1][g][d];
        const float d_1 = sm.red[wp][0][g + 8][d] + sm.red[wp][1][g + 8][d];
        ev_cap_bwd_f(s0_0, d_0, eu0[d], cap_pre, cap_post, cap_w, sm.geu[lr0][d], sm.ev_a[lr0][d], b0_0[d], c1_0[d]);
        ev_cap_bwd_f(s0_1, d_1, eu1[d], cap_pre, cap_post, cap_w, sm.geu[lr1][d], sm.ev_a[lr1][d], b0_1[d], c1_1[d]);
      }
    }
    bar_wp(wp);

    // 2. gl0 = (gx_out @ Wes^T + geu @ Wee^T) * cdeg -> y_ev
#pragma unroll
    for (int k = 0; k < PND2; ++k) {
      float acc0 = 0.f, acc1 = 0.f;
      for_acc16(c, [&](int nt, const float4& v) {
        const float2 w = *reinterpret_cast<const float2*>(&sm.Wes[k][col_off + nt * 8 + 2 * tig]);
        acc0 = fmaf(v.x, w.x, fmaf(v.y, w.y, acc0)); acc1 = fmaf(v.z, w.x, fmaf(v.w, w.y, acc1));
      });
      acc0 = sum4(acc0); acc1 = sum4(acc1);
      if (tig == 0) { sm.red[wp][wh][g][k] = acc0; sm.red[wp][wh][g + 8][k] = acc1; }
    }
    bar_wp(wp);
    if (wh == 0 && tig == 0) {
#pragma unroll
      for (int k = 0; k < PND2; ++k) {
        float acc0 = sm.red[wp][0][g][k] + sm.red[wp][1][g][k];
        float acc1 = sm.red[wp][0][g + 8][k] + sm.red[wp][1][g + 8][k];
#pragma unroll
        for (int d = 0; d < PND2; ++d) {
          acc0 = fmaf(sm.geu[lr0][d], sm.Wee[k][d], acc0);
          acc1 = fmaf(sm.geu[lr1][d], sm.Wee[k][d], acc1);
        }
        sm.gl0[lr0][k] = fmaf(c1_0[k], acc0 * sm.cdeg[k], b0_0[k]);
        sm.gl0[lr1][k] = fmaf(c1_1[k], acc1 * sm.cdeg[k], b0_1[k]);
      }
    }
    bar_wp(wp);
    {
      const int m_base = (wh * 4 + tig) * 6;
      auto write_ev = [&](int r, int lr) {
        float* dst = y_ev + (size_t)r * PM2;
#pragma unroll
        for (int k2 = 0; k2 < 6; k2 += 2) {
          const int m = m_base + k2;
          const int d0 = sm.mdeg[m], d1 = sm.mdeg[m + 1];
          const float2 gv = __ldg(reinterpret_cast<const float2*>(gev_out + (size_t)r * PM2 + m));
          const float2 ev = __ldg(reinterpret_cast<const float2*>(ev1 + (size_t)r * PM2 + m));
          *reinterpret_cast<float2*>(dst + m) = make_float2(
              fmaf(gv.x, sm.ev_a[lr][d0], ev.x * sm.gl0[lr][d0]),
              fmaf(gv.y, sm.ev_a[lr][d1], ev.y * sm.gl0[lr][d1]));
        }
      };
      if (v0) write_ev(r0, lr0);
      if (v1) write_ev(r1, lr1);
    }

    // 3. g_x_mlp = gx_out + gx_out @ Wxs^T + geu @ Wxe^T
    mm_ws_f256<true>(c, wb, sm.W_hi, WxsT_lo, wp, wh, lane);
    float ge0[PND2], ge1[PND2];
#pragma unroll
    for (int d = 0; d < PND2; ++d) { ge0[d] = sm.geu[lr0][d]; ge1[d] = sm.geu[lr1][d]; }
    for_acc16_2(c, gp_acc, [&](int nt, float4& v, const float4& gp) {
      const int col = col_off + nt * 8 + 2 * tig;
      float s0x = v.x + gp.x, s0y = v.y + gp.y, s1x = v.z + gp.z, s1y = v.w + gp.w;
#pragma unroll
      for (int d = 0; d < PND2; ++d) {
        const float w0 = sm.Wxe[col][d], w1 = sm.Wxe[col + 1][d];
        s0x = fmaf(ge0[d], w0, s0x); s0y = fmaf(ge0[d], w1, s0y);
        s1x = fmaf(ge1[d], w0, s1x); s1y = fmaf(ge1[d], w1, s1y);
      }
      v = make_float4(s0x, s0y, s1x, s1y);
    });
    store_acc256_half_coalesced(c, wb, g_x_mlp_out, base_row, col_off, n, lane, g, tig);
  }
}
#endif

// ---- Stage 2 Bwd: g_z1 = (g_x_mlp @ W2^T) * dsilu(z1) --------------------------------
struct Post256S2BwdSmem {
  __half W_hi[PF2][PSTR2];
  WarpBuf256 wb[PWP2];
};

#if VF == 256
__global__ void __launch_bounds__(PNW2 * 32, 1) post256_bwd_s2(
    const float* __restrict__ g_x_mlp, const float* __restrict__ z1,
    const __half* __restrict__ W2_hi, const __half* __restrict__ W2T_lo,
    float* __restrict__ g_z1_out, int n) {
  extern __shared__ uint8_t raw[];
  auto& sm = *reinterpret_cast<Post256S2BwdSmem*>(raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wp = warp >> 1, wh = warp & 1, col_off = wh * 128;
  load_whi256<PNW2 * 32>(sm.W_hi, W2_hi, tid);
  __syncthreads();

  const int total_tiles = (n + PBT2 - 1) / PBT2;
  WarpBuf256& wb = sm.wb[wp];
  for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const int base_row = tile * PBT2 + wp * 16;
    Acc16 c;
    load_acc256_half_coalesced(c, wb, g_x_mlp, base_row, col_off, n, lane, g, tig);
    store_acc_wb256(wb, wp, g, tig, col_off, c);
    bar_wp(wp);
    mm_ws_f256<true>(c, wb, sm.W_hi, W2T_lo, wp, wh, lane);
    stage_f4_to_wb256_half(wb, z1, base_row, col_off, n, lane);
    for_acc16(c, [&](int nt, float4& v) {
      const int col = col_off + nt * 8 + 2 * tig;
      const float2 z0 = *reinterpret_cast<const float2*>(&wb.f[g][col]);
      const float2 z1v = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
      v = make_float4(v.x * dsilu_f(z0.x), v.y * dsilu_f(z0.y), v.z * dsilu_f(z1v.x), v.w * dsilu_f(z1v.y));
    });
    __syncwarp();
    store_acc256_half_coalesced(c, wb, g_z1_out, base_row, col_off, n, lane, g, tig);
  }
}

// ---- Stage 1 Bwd: g_x_n1 = g_x_mlp + (g_z1 @ W1^T) * dsilu(x_n1) -> LN1 bwd -> y_x ---
template <bool TAURI_FAST>
__global__ void __launch_bounds__(PNW2 * 32, 1) post256_bwd_s1(
    const float* __restrict__ g_z1, const float* __restrict__ g_x_mlp,
    const float* __restrict__ x1, const float* __restrict__ ln1_st,
    const __half* __restrict__ W1_hi, const __half* __restrict__ W1T_lo,
    const float* __restrict__ ln1_s, const float* __restrict__ ln1_b,
    float* __restrict__ y_x, int n, int ln1, int rms_norm) {
  extern __shared__ uint8_t raw[];
  auto& sm = *reinterpret_cast<Post256S1Smem*>(raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wp = warp >> 1, wh = warp & 1, col_off = wh * 128;
  load_whi256<PNW2 * 32>(sm.W_hi, W1_hi, tid);
  sm.ln1_s[tid] = ln1_s[tid]; sm.ln1_b[tid] = ln1_b[tid];
  __syncthreads();

  const int total_tiles = (n + PBT2 - 1) / PBT2;
  WarpBuf256& wb = sm.wb[wp];
  for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const int base_row = tile * PBT2 + wp * 16, r0 = base_row + g, r1 = r0 + 8;
    const bool v0 = r0 < n, v1 = r1 < n;
    Acc16 c, xm_acc;
    load_acc256_half_coalesced(c, wb, g_z1, base_row, col_off, n, lane, g, tig);
    store_acc_wb256(wb, wp, g, tig, col_off, c);
    bar_wp(wp);
    mm_ws_f256<true>(c, wb, sm.W_hi, W1T_lo, wp, wh, lane);

    load_acc256_half_coalesced(xm_acc, wb, g_x_mlp, base_row, col_off, n, lane, g, tig);
    stage_f4_to_wb256_half(wb, x1, base_row, col_off, n, lane);
    const float2 st0 = ldg_f2(ln1_st + (size_t)r0 * 2, v0);
    const float2 st1 = ldg_f2(ln1_st + (size_t)r1 * 2, v1);

    float dot0 = 0.f, dot1 = 0.f;
    for_acc16_2(c, xm_acc, [&](int nt, float4& v, const float4& xm) {
      const int col = col_off + nt * 8 + 2 * tig;
      const float2 x0_raw = *reinterpret_cast<const float2*>(&wb.f[g][col]);
      const float2 x1_raw = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
      float2 x0 = x0_raw, x1v = x1_raw;
      eval_xn1<TAURI_FAST>(x0, x1v, sm.ln1_s, sm.ln1_b, ln1, rms_norm, col, st0.x, st1.x, st0.y, st1.y);
      v = make_float4(xm.x + v.x * dsilu_f(x0.x), xm.y + v.y * dsilu_f(x0.y),
                      xm.z + v.z * dsilu_f(x1v.x), xm.w + v.w * dsilu_f(x1v.y));
      if (TAURI_FAST || (ln1 && rms_norm)) {
        dot0 = fmaf(v.x, x0_raw.x, fmaf(v.y, x0_raw.y, dot0));
        dot1 = fmaf(v.z, x1_raw.x, fmaf(v.w, x1_raw.y, dot1));
      }
    });
    if (TAURI_FAST || (ln1 && rms_norm)) {
      red_wp2(sm.red, wp, wh, g, tig, dot0, dot1);
      const float k0 = dot0 * INV_PF2 * st0.x * st0.x, k1 = dot1 * INV_PF2 * st1.x * st1.x;
      for_acc16(c, [&](int nt, float4& v) {
        const int col = col_off + nt * 8 + 2 * tig;
        const float2 x0 = *reinterpret_cast<const float2*>(&wb.f[g][col]);
        const float2 x1v = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
        v = make_float4(st0.x * (v.x - x0.x * k0), st0.x * (v.y - x0.y * k0),
                        st1.x * (v.z - x1v.x * k1), st1.x * (v.w - x1v.y * k1));
      });
    } else if (ln1) {
      float dm0 = 0.f, dm1 = 0.f, dv0 = 0.f, dv1 = 0.f;
      for_acc16(c, [&](int nt, const float4& v) {
        const int col = col_off + nt * 8 + 2 * tig;
        const float2 sc = *reinterpret_cast<const float2*>(&sm.ln1_s[col]);
        const float2 x0 = *reinterpret_cast<const float2*>(&wb.f[g][col]);
        const float2 x1v = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
        const float a0x = v.x * sc.x, a0y = v.y * sc.y, a1x = v.z * sc.x, a1y = v.w * sc.y;
        dm0 += a0x + a0y; dm1 += a1x + a1y;
        dv0 = fmaf(a0x, x0.x - st0.y, fmaf(a0y, x0.y - st0.y, dv0));
        dv1 = fmaf(a1x, x1v.x - st1.y, fmaf(a1y, x1v.y - st1.y, dv1));
      });
      red_wp4(sm.red, wp, wh, g, tig, dm0, dm1, dv0, dv1);
      dm0 *= INV_PF2; dm1 *= INV_PF2; dv0 *= INV_PF2 * st0.x * st0.x; dv1 *= INV_PF2 * st1.x * st1.x;
      for_acc16(c, [&](int nt, float4& v) {
        const int col = col_off + nt * 8 + 2 * tig;
        const float2 sc = *reinterpret_cast<const float2*>(&sm.ln1_s[col]);
        const float2 x0 = *reinterpret_cast<const float2*>(&wb.f[g][col]);
        const float2 x1v = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
        v = make_float4(st0.x * (v.x * sc.x - dm0 - (x0.x - st0.y) * dv0),
                        st0.x * (v.y * sc.y - dm0 - (x0.y - st0.y) * dv0),
                        st1.x * (v.z * sc.x - dm1 - (x1v.x - st1.y) * dv1),
                        st1.x * (v.w * sc.y - dm1 - (x1v.y - st1.y) * dv1));
      });
    }
    __syncwarp();
    store_acc256_half_coalesced(c, wb, y_x, base_row, col_off, n, lane, g, tig);
  }
}

static ffi::Error FusedPostFwd256Impl(
    cudaStream_t stream, F32 x1, F32 ev1, F16Buf W_hi, F16Buf W_lo, F32 b1, F32 b2, F32 Wex, F32 bex,
    F32 ln1_s, F32 ln1_b, F32 ln2_s, F32 ln2_b, S32 mdeg, F32 cdeg,
    RF32 y_x, RF32 y_ev, RF32 z1_out, RF32 x_mlp_out, RF32 l0_eu_out, RF32 ln1_st_out,
    int64_t ln1, int64_t ln2, int64_t rms_norm,
    double ev_cap_pre, double ev_cap_post, double ev_cap_w) {
  (void)ln2_s; (void)ln2_b; (void)ln2;
  const int n = (int)x1.dimensions()[0];
  if (n <= 0) return ffi::Error::Success();
  constexpr size_t MAT_SZ = (size_t)PF2 * PF2;
  const __half* whi = reinterpret_cast<const __half*>(W_hi.typed_data());
  const __half* wlo = reinterpret_cast<const __half*>(W_lo.typed_data());
  const int grid = min(num_sms(), (n + PBT2 - 1) / PBT2);
  const bool fast_ln = (ln1 && rms_norm);
  if (fast_ln) {
    post256_fwd_s1<true><<<grid, PNW2 * 32, sizeof(Post256S1Smem), stream>>>(
        x1.typed_data(), whi + 0 * MAT_SZ, wlo + 0 * MAT_SZ, b1.typed_data(),
        ln1_s.typed_data(), ln1_b.typed_data(), z1_out->typed_data(), ln1_st_out->typed_data(),
        n, (int)ln1, (int)rms_norm);
    post256_fwd_s2<true><<<grid, PNW2 * 32, sizeof(Post256S2FwdSmem), stream>>>(
        z1_out->typed_data(), x1.typed_data(), ev1.typed_data(), ln1_st_out->typed_data(),
        whi + 1 * MAT_SZ, wlo + 1 * MAT_SZ, b2.typed_data(), Wex.typed_data(), bex.typed_data(),
        ln1_s.typed_data(), ln1_b.typed_data(), mdeg.typed_data(), cdeg.typed_data(),
        x_mlp_out->typed_data(), y_ev->typed_data(), l0_eu_out->typed_data(),
        n, (int)ln1, (int)rms_norm, (float)ev_cap_pre, (float)ev_cap_post, (float)ev_cap_w);
  } else {
    post256_fwd_s1<false><<<grid, PNW2 * 32, sizeof(Post256S1Smem), stream>>>(
        x1.typed_data(), whi + 0 * MAT_SZ, wlo + 0 * MAT_SZ, b1.typed_data(),
        ln1_s.typed_data(), ln1_b.typed_data(), z1_out->typed_data(), ln1_st_out->typed_data(),
        n, (int)ln1, (int)rms_norm);
    post256_fwd_s2<false><<<grid, PNW2 * 32, sizeof(Post256S2FwdSmem), stream>>>(
        z1_out->typed_data(), x1.typed_data(), ev1.typed_data(), ln1_st_out->typed_data(),
        whi + 1 * MAT_SZ, wlo + 1 * MAT_SZ, b2.typed_data(), Wex.typed_data(), bex.typed_data(),
        ln1_s.typed_data(), ln1_b.typed_data(), mdeg.typed_data(), cdeg.typed_data(),
        x_mlp_out->typed_data(), y_ev->typed_data(), l0_eu_out->typed_data(),
        n, (int)ln1, (int)rms_norm, (float)ev_cap_pre, (float)ev_cap_post, (float)ev_cap_w);
  }
  post256_fwd_s3<<<grid, PNW2 * 32, sizeof(Post256S3FwdSmem), stream>>>(
      x_mlp_out->typed_data(), l0_eu_out->typed_data(),
      whi + 2 * MAT_SZ, wlo + 2 * MAT_SZ, Wex.typed_data(), bex.typed_data(),
      y_x->typed_data(), n);
  return launch_status();
}

static ffi::Error FusedPostBwd256Impl(
    cudaStream_t stream, F32 x1, F32 ev1, F32 gx_out, F32 gev_out, F32 z1, F32 l0_eu, F32 ln1_st,
    F16Buf W_hi, F16Buf W_lo, F32 b1, F32 b2, F32 Wex, F32 bex,
    F32 ln1_s, F32 ln1_b, F32 ln2_s, F32 ln2_b, S32 mdeg, F32 cdeg,
    RF32 y_x, RF32 y_ev, RF32 tmp_gxmlp, RF32 tmp_gz1,
    int64_t ln1, int64_t ln2, int64_t rms_norm,
    double ev_cap_pre, double ev_cap_post, double ev_cap_w) {
  (void)b1; (void)b2; (void)bex; (void)ln2_s; (void)ln2_b; (void)ln2;
  const int n = (int)x1.dimensions()[0];
  if (n <= 0) return ffi::Error::Success();
  constexpr size_t MAT_SZ = (size_t)PF2 * PF2;
  const __half* whi = reinterpret_cast<const __half*>(W_hi.typed_data());
  const __half* wlo = reinterpret_cast<const __half*>(W_lo.typed_data());
  const int grid = min(num_sms(), (n + PBT2 - 1) / PBT2);
  const int grid_b3 = min(num_sms(), (n + PBT2_B3 - 1) / PBT2_B3);
  post256_bwd_s3<<<grid_b3, PNW2_B3 * 32, sizeof(Post256S3BwdSmem), stream>>>(
      ev1.typed_data(), gx_out.typed_data(), gev_out.typed_data(), l0_eu.typed_data(),
      whi + 2 * MAT_SZ, wlo + 5 * MAT_SZ, Wex.typed_data(), mdeg.typed_data(), cdeg.typed_data(),
      tmp_gxmlp->typed_data(), y_ev->typed_data(), n, (float)ev_cap_pre, (float)ev_cap_post, (float)ev_cap_w);
  post256_bwd_s2<<<grid, PNW2 * 32, sizeof(Post256S2BwdSmem), stream>>>(
      tmp_gxmlp->typed_data(), z1.typed_data(),
      whi + 1 * MAT_SZ, wlo + 4 * MAT_SZ, tmp_gz1->typed_data(), n);
  if (ln1 && rms_norm) {
    post256_bwd_s1<true><<<grid, PNW2 * 32, sizeof(Post256S1Smem), stream>>>(
        tmp_gz1->typed_data(), tmp_gxmlp->typed_data(), x1.typed_data(), ln1_st.typed_data(),
        whi + 0 * MAT_SZ, wlo + 3 * MAT_SZ, ln1_s.typed_data(), ln1_b.typed_data(),
        y_x->typed_data(), n, (int)ln1, (int)rms_norm);
  } else {
    post256_bwd_s1<false><<<grid, PNW2 * 32, sizeof(Post256S1Smem), stream>>>(
        tmp_gz1->typed_data(), tmp_gxmlp->typed_data(), x1.typed_data(), ln1_st.typed_data(),
        whi + 0 * MAT_SZ, wlo + 3 * MAT_SZ, ln1_s.typed_data(), ln1_b.typed_data(),
        y_x->typed_data(), n, (int)ln1, (int)rms_norm);
  }
  return launch_status();
}
#endif

// ===================================================================================== //
// 1b-256. Single-Launch L1/SMEM-Panel FusedPostFwdV2_256 / BwdV2_256 & FoldedHeads_256 (FP16x3)
//         Replaces 28 kernel launches/step on F=256 with 8 high-occupancy launches.
// ===================================================================================== //
__device__ __forceinline__ void mm_l1_f256_half(
    Acc16& out, const WarpBuf256& wb, const void* __restrict__ W_hi_ptr,
    const void* __restrict__ W_lo_ptr, int wp, int wh, int lane) {
  const uint4* whi_base = reinterpret_cast<const uint4*>(W_hi_ptr) + (wh * 8) * 32 + lane;
  const uint4* wlo_base = reinterpret_cast<const uint4*>(W_lo_ptr) + (wh * 8) * 32 + lane;
  auto fold = [](float4& o, const float4& c) {
    o.x = fmaf(c.x, INV_LO_SCALE, o.x); o.y = fmaf(c.y, INV_LO_SCALE, o.y);
    o.z = fmaf(c.z, INV_LO_SCALE, o.z); o.w = fmaf(c.w, INV_LO_SCALE, o.w);
  };
  auto run_half = [&](int j0, float4& o0, float4& o1, float4& o2, float4& o3,
                      float4& o4, float4& o5, float4& o6, float4& o7) {
    o0 = make_float4(0.f, 0.f, 0.f, 0.f); o1 = make_float4(0.f, 0.f, 0.f, 0.f);
    o2 = make_float4(0.f, 0.f, 0.f, 0.f); o3 = make_float4(0.f, 0.f, 0.f, 0.f);
    o4 = make_float4(0.f, 0.f, 0.f, 0.f); o5 = make_float4(0.f, 0.f, 0.f, 0.f);
    o6 = make_float4(0.f, 0.f, 0.f, 0.f); o7 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 c0 = make_float4(0.f, 0.f, 0.f, 0.f), c1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 c2 = make_float4(0.f, 0.f, 0.f, 0.f), c3 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 c4 = make_float4(0.f, 0.f, 0.f, 0.f), c5 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 c6 = make_float4(0.f, 0.f, 0.f, 0.f), c7 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
    for (int kt = 0; kt < PKT2; ++kt) {
      uint32_t ahi[4], alo[4];
      ldm_a4_f16(ahi, &wb.hi[0][kt * 16], PSTR2, lane);
      ldm_a4_f16(alo, &wb.lo[0][kt * 16], PSTR2, lane);
      const uint4* whi_kt = whi_base + kt * (16 * 32) + j0 * 32;
      const uint4* wlo_kt = wlo_base + kt * (16 * 32) + j0 * 32;
      auto sp = [&](const uint4& bh, const uint4& bl, float4& oa, float4& ob, float4& ca, float4& cb) {
        mma_f16_4(oa, ahi, bh.x, bh.y); mma_f16_4(ob, ahi, bh.z, bh.w);
        mma_f16_4(ca, alo, bh.x, bh.y); mma_f16_4(cb, alo, bh.z, bh.w);
        mma_f16_4(ca, ahi, bl.x, bl.y); mma_f16_4(cb, ahi, bl.z, bl.w);
      };
      {
        const uint4 bh0 = __ldg(whi_kt + 0 * 32), bl0 = __ldg(wlo_kt + 0 * 32);
        const uint4 bh1 = __ldg(whi_kt + 1 * 32), bl1 = __ldg(wlo_kt + 1 * 32);
        sp(bh0, bl0, o0, o1, c0, c1); sp(bh1, bl1, o2, o3, c2, c3);
      }
      {
        const uint4 bh2 = __ldg(whi_kt + 2 * 32), bl2 = __ldg(wlo_kt + 2 * 32);
        const uint4 bh3 = __ldg(whi_kt + 3 * 32), bl3 = __ldg(wlo_kt + 3 * 32);
        sp(bh2, bl2, o4, o5, c4, c5); sp(bh3, bl3, o6, o7, c6, c7);
      }
    }
    fold(o0, c0); fold(o1, c1); fold(o2, c2); fold(o3, c3);
    fold(o4, c4); fold(o5, c5); fold(o6, c6); fold(o7, c7);
  };
  auto run_qtr = [&](int j0, float4& o0, float4& o1, float4& o2, float4& o3) {
    o0 = make_float4(0.f, 0.f, 0.f, 0.f); o1 = make_float4(0.f, 0.f, 0.f, 0.f);
    o2 = make_float4(0.f, 0.f, 0.f, 0.f); o3 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 c0 = make_float4(0.f, 0.f, 0.f, 0.f), c1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 c2 = make_float4(0.f, 0.f, 0.f, 0.f), c3 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
    for (int kt = 0; kt < PKT2; ++kt) {
      uint32_t ahi[4], alo[4];
      ldm_a4_f16(ahi, &wb.hi[0][kt * 16], PSTR2, lane);
      ldm_a4_f16(alo, &wb.lo[0][kt * 16], PSTR2, lane);
      const uint4* whi_kt = whi_base + kt * (16 * 32) + j0 * 32;
      const uint4* wlo_kt = wlo_base + kt * (16 * 32) + j0 * 32;
      const uint4 bh0 = __ldg(whi_kt + 0 * 32), bl0 = __ldg(wlo_kt + 0 * 32);
      const uint4 bh1 = __ldg(whi_kt + 1 * 32), bl1 = __ldg(wlo_kt + 1 * 32);
      mma_f16_4(o0, ahi, bh0.x, bh0.y); mma_f16_4(o1, ahi, bh0.z, bh0.w);
      mma_f16_4(c0, alo, bh0.x, bh0.y); mma_f16_4(c1, alo, bh0.z, bh0.w);
      mma_f16_4(c0, ahi, bl0.x, bl0.y); mma_f16_4(c1, ahi, bl0.z, bl0.w);
      mma_f16_4(o2, ahi, bh1.x, bh1.y); mma_f16_4(o3, ahi, bh1.z, bh1.w);
      mma_f16_4(c2, alo, bh1.x, bh1.y); mma_f16_4(c3, alo, bh1.z, bh1.w);
      mma_f16_4(c2, ahi, bl1.x, bl1.y); mma_f16_4(c3, ahi, bl1.z, bl1.w);
    }
    fold(o0, c0); fold(o1, c1); fold(o2, c2); fold(o3, c3);
  };
  run_half(0, out.v0, out.v1, out.v2, out.v3, out.v4, out.v5, out.v6, out.v7);
  run_qtr(4, out.v8, out.v9, out.v10, out.v11);
  run_qtr(6, out.v12, out.v13, out.v14, out.v15);
  bar_wp(wp);
}

__device__ __forceinline__ void mm_l1_256x128(
    Acc16& out, const WarpBuf256& wb, const void* __restrict__ W_hi_ptr,
    const void* __restrict__ W_lo_ptr, int lane) {
  for_acc16(out, [&](int, float4& v) { v = make_float4(0.f, 0.f, 0.f, 0.f); });
  const uint4* whi_base = reinterpret_cast<const uint4*>(W_hi_ptr) + lane;
  const uint4* wlo_base = reinterpret_cast<const uint4*>(W_lo_ptr) + lane;
  Acc16 clo;
  for_acc16(clo, [&](int, float4& v) { v = make_float4(0.f, 0.f, 0.f, 0.f); });
#pragma unroll 1
  for (int kt = 0; kt < PKT2; ++kt) {
    uint32_t ahi[4], alo[4];
    ldm_a4_f16(ahi, &wb.hi[0][kt * 16], PSTR2, lane);
    ldm_a4_f16(alo, &wb.lo[0][kt * 16], PSTR2, lane);
    const uint4* whi_kt = whi_base + kt * (8 * 32);
    const uint4* wlo_kt = wlo_base + kt * (8 * 32);
    uint4 bh_cur = __ldg(whi_kt), bl_cur = __ldg(wlo_kt);
    auto sp = [&](int j, float4& o0, float4& o1, float4& c0, float4& c1) {
      const uint4 bh_nxt = (j + 1 < 8) ? __ldg(whi_kt + (j + 1) * 32) : bh_cur;
      const uint4 bl_nxt = (j + 1 < 8) ? __ldg(wlo_kt + (j + 1) * 32) : bl_cur;
      mma_f16_4(o0, ahi, bh_cur.x, bh_cur.y); mma_f16_4(o1, ahi, bh_cur.z, bh_cur.w);
      mma_f16_4(c0, alo, bh_cur.x, bh_cur.y); mma_f16_4(c1, alo, bh_cur.z, bh_cur.w);
      mma_f16_4(c0, ahi, bl_cur.x, bl_cur.y); mma_f16_4(c1, ahi, bl_cur.z, bl_cur.w);
      bh_cur = bh_nxt; bl_cur = bl_nxt;
    };
    sp(0, out.v0,  out.v1,  clo.v0,  clo.v1);
    sp(1, out.v2,  out.v3,  clo.v2,  clo.v3);
    sp(2, out.v4,  out.v5,  clo.v4,  clo.v5);
    sp(3, out.v6,  out.v7,  clo.v6,  clo.v7);
    sp(4, out.v8,  out.v9,  clo.v8,  clo.v9);
    sp(5, out.v10, out.v11, clo.v10, clo.v11);
    sp(6, out.v12, out.v13, clo.v12, clo.v13);
    sp(7, out.v14, out.v15, clo.v14, clo.v15);
  }
  for_acc16_2(out, clo, [&](int, float4& o, const float4& c) {
    o.x = fmaf(c.x, INV_LO_SCALE, o.x); o.y = fmaf(c.y, INV_LO_SCALE, o.y);
    o.z = fmaf(c.z, INV_LO_SCALE, o.z); o.w = fmaf(c.w, INV_LO_SCALE, o.w);
  });
}

template <int PWP = 2>
struct PostFwdV2_256SmemT {
  static constexpr int PBT = PWP * 16;
  WarpBuf256 wb[PWP];
  float red[PWP][2][16][PND2];
  float l0[PBT][PND2], eu[PBT][PND2], a1[PBT][PND2];
  float b1[PF2], b2[PF2], bs[PF2];
  float Wes[PND2][PF2], Wxe[PF2][PND2], Wee[PND2][PND2], be[PND2], cdeg[PND2];
  int mdeg[PM2];
};

template <int PWP = 2>
struct PostBwdV2_256SmemT {
  static constexpr int PBT = PWP * 16;
  WarpBuf256 wb[PWP];
  float red[PWP][2][16][PND2], red2[PWP][2][16][PND2];
  float geu[PBT][PND2], eu[PBT][PND2], gl0[PBT][PND2];
  float Wes[PND2][PF2], Wxe[PF2][PND2], Wee[PND2][PND2], cdeg[PND2];
  int mdeg[PM2];
};

template <int NTH, bool LOAD_FWD_BIAS, bool SKIP_WXS, typename SmT>
__device__ __forceinline__ void load_post_v2_256_once(SmT& sm, const PostV2Params& p, int tid) {
  for (int i = tid; i < PF2; i += NTH) {
    if constexpr (LOAD_FWD_BIAS) {
      sm.b1[i] = p.b1[i]; sm.b2[i] = p.b2[i];
      if constexpr (!SKIP_WXS) sm.bs[i] = p.bex[i];
    }
    if constexpr (!SKIP_WXS) {
      for (int d = 0; d < PND2; ++d) {
        sm.Wes[d][i] = p.Wex[(PF2 + d) * (PF2 + PND2) + i];
        sm.Wxe[i][d] = p.Wex[i * (PF2 + PND2) + PF2 + d];
      }
    }
  }
  if (tid < PND2) {
    sm.cdeg[tid] = p.cdeg[tid];
    if constexpr (!SKIP_WXS) {
      if constexpr (LOAD_FWD_BIAS) sm.be[tid] = p.bex[PF2 + tid];
      for (int d = 0; d < PND2; ++d) sm.Wee[tid][d] = p.Wex[(PF2 + tid) * (PF2 + PND2) + PF2 + d];
    }
  }
  if (tid < PM2) sm.mdeg[tid] = p.mdeg[tid];
  __syncthreads();
}

template <bool SKIP_WXS, bool FUSE_XIN, int PWP = 2>
__global__ void __launch_bounds__(PWP * 64, PWP == 1 ? 4 : 2) fused_post_fwd_v2_f256(PostV2Params p) {
  constexpr int PBT = PWP * 16;
  constexpr size_t MAT_B = (size_t)PF2 * PF2 * sizeof(__half);
  extern __shared__ uint8_t raw[];
  auto& sm = *reinterpret_cast<PostFwdV2_256SmemT<PWP>*>(raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wp = warp >> 1, wh = warp & 1, col_off = wh * 128;
  load_post_v2_256_once<PWP * 64, true, SKIP_WXS>(sm, p, tid);

  const int total_tiles = (p.n + PBT - 1) / PBT;
  WarpBuf256& wb = sm.wb[wp];
  const uint8_t *whi = static_cast<const uint8_t*>(p.W_hi), *wlo = static_cast<const uint8_t*>(p.W_lo);

  for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const int base_row = tile * PBT + wp * 16;
    const int r0 = base_row + g, r1 = r0 + 8, lr0 = wp * 16 + g, lr1 = lr0 + 8;
    const bool v0 = r0 < p.n, v1 = r1 < p.n;

    // 1. 8-way parallel l0 across (wh, tig) over PM2=48 components
    {
      float la[PND2], lb[PND2];
#pragma unroll
      for (int d = 0; d < PND2; ++d) la[d] = lb[d] = 0.f;
      const int m_base = (wh * 4 + tig) * 6;
#pragma unroll
      for (int k2 = 0; k2 < 6; k2 += 2) {
        const int m = m_base + k2;
        const float2 e0 = ldg_f2(p.ev1 + (size_t)r0 * PM2 + m, v0);
        const float2 e1 = ldg_f2(p.ev1 + (size_t)r1 * PM2 + m, v1);
        const int d0 = sm.mdeg[m], d1 = sm.mdeg[m + 1];
        la[d0] = fmaf(e0.x, e0.x, la[d0]); lb[d0] = fmaf(e1.x, e1.x, lb[d0]);
        la[d1] = fmaf(e0.y, e0.y, la[d1]); lb[d1] = fmaf(e1.y, e1.y, lb[d1]);
      }
#pragma unroll
      for (int d = 0; d < PND2; ++d) {
        la[d] = sum4(la[d]); lb[d] = sum4(lb[d]);
        if (tig == 0) { sm.red[wp][wh][g][d] = la[d]; sm.red[wp][wh][g + 8][d] = lb[d]; }
      }
      bar_wp(wp);
      if (wh == 0 && tig == 0) {
        float o0[PND2], o1[PND2];
#pragma unroll
        for (int d = 0; d < PND2; ++d) {
          const float s0_0 = sm.red[wp][0][g][d] + sm.red[wp][1][g][d];
          const float s0_1 = sm.red[wp][0][g + 8][d] + sm.red[wp][1][g + 8][d];
          float al0, fp0, rc0, al1, fp1, rc1;
          ev_cap_eval_f(s0_0, p.cap_pre, p.cap_w, al0, fp0, rc0);
          ev_cap_eval_f(s0_1, p.cap_pre, p.cap_w, al1, fp1, rc1);
          o0[d] = rc0 * sm.cdeg[d]; o1[d] = rc1 * sm.cdeg[d];
          if constexpr (!SKIP_WXS) {
            sm.l0[lr0][d] = o0[d]; sm.a1[lr0][d] = al0;
            sm.l0[lr1][d] = o1[d]; sm.a1[lr1][d] = al1;
          }
        }
        if constexpr (SKIP_WXS) {
          if (v0) {
            *reinterpret_cast<float4*>(p.l0_out + (size_t)r0 * PND2 + 0) = make_float4(o0[0], o0[1], o0[2], o0[3]);
            *reinterpret_cast<float4*>(p.l0_out + (size_t)r0 * PND2 + 4) = make_float4(o0[4], o0[5], o0[6], o0[7]);
          }
          if (v1) {
            *reinterpret_cast<float4*>(p.l0_out + (size_t)r1 * PND2 + 0) = make_float4(o1[0], o1[1], o1[2], o1[3]);
            *reinterpret_cast<float4*>(p.l0_out + (size_t)r1 * PND2 + 4) = make_float4(o1[4], o1[5], o1[6], o1[7]);
          }
        }
      }
      bar_wp(wp);
    }

    // 2. Coalesced x1 load + RMSNorm + cache exact FP32 x_n1 in res_acc
    Acc16 c, res_acc;
    load_acc256_half_coalesced(c, wb, p.x1, base_row, col_off, p.n, lane, g, tig);
    float s0 = 0.f, s1 = 0.f;
    for_acc16(c, [&](int, const float4& v) {
      s0 = fmaf(v.x, v.x, fmaf(v.y, v.y, s0));
      s1 = fmaf(v.z, v.z, fmaf(v.w, v.w, s1));
    });
    red_wp2(sm.red, wp, wh, g, tig, s0, s1);
    const float ln1_ir0 = rsqrtf(s0 * INV_PF2 + EPS);
    const float ln1_ir1 = rsqrtf(s1 * INV_PF2 + EPS);
    for_acc16_2_mut(c, res_acc, [&](int, float4& v, float4& xn) {
      xn = make_float4(v.x * ln1_ir0, v.y * ln1_ir0, v.z * ln1_ir1, v.w * ln1_ir1);
      v = make_float4(silu_f(xn.x), silu_f(xn.y), silu_f(xn.z), silu_f(xn.w));
    });
    if (wh == 0 && tig == 0) {
      if (v0) p.ir_out[r0] = ln1_ir0;
      if (v1) p.ir_out[r1] = ln1_ir1;
    }
    store_acc_wb256(wb, wp, g, tig, col_off, c);
    bar_wp(wp);

    // 3. z1 = h0 @ W1 + b1 -> coalesced __stcs z1_out, h1 = silu(z1) -> wb
    mm_l1_f256_half(c, wb, whi + 0 * MAT_B, wlo + 0 * MAT_B, wp, wh, lane);
    for_acc16(c, [&](int nt, float4& v) {
      const float2 b = *reinterpret_cast<const float2*>(&sm.b1[col_off + nt * 8 + 2 * tig]);
      v = make_float4(v.x + b.x, v.y + b.y, v.z + b.x, v.w + b.y);
    });
    store_acc256_half_coalesced<true>(c, wb, p.z1_out, base_row, col_off, p.n, lane, g, tig);
    for_acc16(c, [&](int, float4& v) {
      v = make_float4(silu_f(v.x), silu_f(v.y), silu_f(v.z), silu_f(v.w));
    });
    store_acc_wb256(wb, wp, g, tig, col_off, c);
    bar_wp(wp);

    // 4. x_mlp = h1 @ W2 + b2 + x_n1
    mm_l1_f256_half(c, wb, whi + 1 * MAT_B, wlo + 1 * MAT_B, wp, wh, lane);
    for_acc16_2_mut(c, res_acc, [&](int nt, float4& v, float4& xn) {
      const float2 b = *reinterpret_cast<const float2*>(&sm.b2[col_off + nt * 8 + 2 * tig]);
      v.x += b.x + xn.x; v.y += b.y + xn.y;
      v.z += b.x + xn.z; v.w += b.y + xn.w;
      xn = v;
    });

    if constexpr (SKIP_WXS) {
      store_acc256_half_coalesced(c, wb, p.y_x, base_row, col_off, p.n, lane, g, tig);
    } else {
      // 5. eu = x_mlp @ Wxe + l0 @ Wee + be -> eu_out & y_ev
#pragma unroll
      for (int d = 0; d < PND2; ++d) {
        float acc0 = 0.f, acc1 = 0.f;
        for_acc16(c, [&](int nt, const float4& v) {
          const int col = col_off + nt * 8 + 2 * tig;
          acc0 = fmaf(v.x, sm.Wxe[col][d], fmaf(v.y, sm.Wxe[col + 1][d], acc0));
          acc1 = fmaf(v.z, sm.Wxe[col][d], fmaf(v.w, sm.Wxe[col + 1][d], acc1));
        });
        acc0 = sum4(acc0); acc1 = sum4(acc1);
        if (tig == 0) { sm.red[wp][wh][g][d] = acc0; sm.red[wp][wh][g + 8][d] = acc1; }
      }
      store_acc_wb256(wb, wp, g, tig, col_off, c);
      bar_wp(wp);  // syncs both wb AND sm.red(eu)!
      if (wh == 0 && tig == 0) {
#pragma unroll
        for (int d = 0; d < PND2; ++d) {
          float acc0 = sm.red[wp][0][g][d] + sm.red[wp][1][g][d] + sm.be[d];
          float acc1 = sm.red[wp][0][g + 8][d] + sm.red[wp][1][g + 8][d] + sm.be[d];
#pragma unroll
          for (int k = 0; k < PND2; ++k) {
            acc0 = fmaf(sm.l0[lr0][k], sm.Wee[k][d], acc0);
            acc1 = fmaf(sm.l0[lr1][k], sm.Wee[k][d], acc1);
          }
          sm.eu[lr0][d] = acc0; sm.eu[lr1][d] = acc1;
        }
        if (v0) {
          *reinterpret_cast<float4*>(p.eu_out + (size_t)r0 * PND2 + 0) =
              make_float4(sm.eu[lr0][0], sm.eu[lr0][1], sm.eu[lr0][2], sm.eu[lr0][3]);
          *reinterpret_cast<float4*>(p.eu_out + (size_t)r0 * PND2 + 4) =
              make_float4(sm.eu[lr0][4], sm.eu[lr0][5], sm.eu[lr0][6], sm.eu[lr0][7]);
        }
        if (v1) {
          *reinterpret_cast<float4*>(p.eu_out + (size_t)r1 * PND2 + 0) =
              make_float4(sm.eu[lr1][0], sm.eu[lr1][1], sm.eu[lr1][2], sm.eu[lr1][3]);
          *reinterpret_cast<float4*>(p.eu_out + (size_t)r1 * PND2 + 4) =
              make_float4(sm.eu[lr1][4], sm.eu[lr1][5], sm.eu[lr1][6], sm.eu[lr1][7]);
        }
#pragma unroll
        for (int d = 0; d < PND2; ++d) {
          const float ic = 1.f / sm.cdeg[d];
          sm.eu[lr0][d] = ev_cap_post_eff_f(sm.eu[lr0][d], sm.a1[lr0][d], sm.l0[lr0][d] * ic, p.cap_post, p.cap_w);
          sm.eu[lr1][d] = ev_cap_post_eff_f(sm.eu[lr1][d], sm.a1[lr1][d], sm.l0[lr1][d] * ic, p.cap_post, p.cap_w);
        }
      }
      bar_wp(wp);
      {
        const int m_base = (wh * 4 + tig) * 6;
        auto write_ev = [&](int r, int lr) {
          float* dst = p.y_ev + (size_t)r * PM2;
#pragma unroll
          for (int k2 = 0; k2 < 6; k2 += 2) {
            const int m = m_base + k2;
            const float2 ev = __ldg(reinterpret_cast<const float2*>(p.ev1 + (size_t)r * PM2 + m));
            *reinterpret_cast<float2*>(dst + m) = make_float2(
                ev.x * sm.eu[lr][sm.mdeg[m]], ev.y * sm.eu[lr][sm.mdeg[m + 1]]);
          }
        };
        if (v0) write_ev(r0, lr0);
        if (v1) write_ev(r1, lr1);
      }

      // 6. x_out = x_mlp + x_mlp @ Wxs + bs + l0 @ Wes -> optional fused _x_in -> coalesced y_x
      mm_l1_f256_half(c, wb, whi + 2 * MAT_B, wlo + 2 * MAT_B, wp, wh, lane);
      float l0_0[PND2], l0_1[PND2];
#pragma unroll
      for (int d = 0; d < PND2; ++d) { l0_0[d] = sm.l0[lr0][d]; l0_1[d] = sm.l0[lr1][d]; }
      for_acc16_2(c, res_acc, [&](int nt, float4& v, const float4& xm) {
        const int col = col_off + nt * 8 + 2 * tig;
        const float2 b = *reinterpret_cast<const float2*>(&sm.bs[col]);
        float s0x = v.x + b.x + xm.x, s0y = v.y + b.y + xm.y;
        float s1x = v.z + b.x + xm.z, s1y = v.w + b.y + xm.w;
#pragma unroll
        for (int d = 0; d < PND2; ++d) {
          const float2 w = *reinterpret_cast<const float2*>(&sm.Wes[d][col]);
          s0x = fmaf(l0_0[d], w.x, s0x); s0y = fmaf(l0_0[d], w.y, s0y);
          s1x = fmaf(l0_1[d], w.x, s1x); s1y = fmaf(l0_1[d], w.y, s1y);
        }
        v = make_float4(s0x, s0y, s1x, s1y);
      });
      if constexpr (FUSE_XIN) {
        const int e0 = v0 ? __ldg(p.elem + r0) : 0, e1 = v1 ? __ldg(p.elem + r1) : 0;
        const float *t0 = p.x0_tab + (size_t)e0 * PF2 + col_off + 2 * tig;
        const float *t1 = p.x0_tab + (size_t)e1 * PF2 + col_off + 2 * tig;
        const float rl = p.res_lam, xl = p.x0_lam;
        for_acc16(c, [&](int nt, float4& v) {
          const float2 b0 = ldg_f2(t0 + nt * 8, v0), b1 = ldg_f2(t1 + nt * 8, v1);
          v = make_float4(fmaf(rl, v.x, xl * b0.x), fmaf(rl, v.y, xl * b0.y),
                          fmaf(rl, v.z, xl * b1.x), fmaf(rl, v.w, xl * b1.y));
        });
      }
      store_acc256_half_coalesced(c, wb, p.y_x, base_row, col_off, p.n, lane, g, tig);
    }
  }
}

template <bool SKIP_WXS, bool G16_OUT = false, int PWP = 2>
__global__ void __launch_bounds__(PWP * 64, PWP == 1 ? 4 : 2) fused_post_bwd_v2_f256(PostV2Params p) {
  constexpr int PBT = PWP * 16;
  constexpr size_t MAT_B = (size_t)PF2 * PF2 * sizeof(__half);
  extern __shared__ uint8_t raw[];
  auto& sm = *reinterpret_cast<PostBwdV2_256SmemT<PWP>*>(raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wp = warp >> 1, wh = warp & 1, col_off = wh * 128;
  const uint8_t *whi_b = static_cast<const uint8_t*>(p.W_hi) + 3 * MAT_B;
  const uint8_t *wlo_b = static_cast<const uint8_t*>(p.W_lo) + 3 * MAT_B;
  load_post_v2_256_once<PWP * 64, false, SKIP_WXS>(sm, p, tid);

  const int total_tiles = (p.n + PBT - 1) / PBT;
  WarpBuf256& wb = sm.wb[wp];

  for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const int base_row = tile * PBT + wp * 16;
    const int r0 = base_row + g, r1 = r0 + 8, lr0 = wp * 16 + g, lr1 = lr0 + 8;
    const bool v0 = r0 < p.n, v1 = r1 < p.n;

    Acc16 c, xm_acc;
    if constexpr (SKIP_WXS) {
      float2 ev0_r[3], ev1_r[3];
      {
        float la[PND2], lb[PND2];
#pragma unroll
        for (int d = 0; d < PND2; ++d) la[d] = lb[d] = 0.f;
        const int m_base = (wh * 4 + tig) * 6;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          const int m = m_base + k * 2;
          const float2 e0 = ldg_f2(p.ev1 + (size_t)r0 * PM2 + m, v0);
          const float2 e1 = ldg_f2(p.ev1 + (size_t)r1 * PM2 + m, v1);
          ev0_r[k] = e0; ev1_r[k] = e1;
          const int d0 = sm.mdeg[m], d1 = sm.mdeg[m + 1];
          la[d0] = fmaf(e0.x, e0.x, la[d0]); lb[d0] = fmaf(e1.x, e1.x, lb[d0]);
          la[d1] = fmaf(e0.y, e0.y, la[d1]); lb[d1] = fmaf(e1.y, e1.y, lb[d1]);
        }
#pragma unroll
        for (int d = 0; d < PND2; ++d) {
          la[d] = sum4(la[d]); lb[d] = sum4(lb[d]);
          if (tig == 0) { sm.red[wp][wh][g][d] = la[d]; sm.red[wp][wh][g + 8][d] = lb[d]; }
        }
      }
      load_acc256_half_coalesced(c, wb, p.gx_out, base_row, col_off, p.n, lane, g, tig);
      xm_acc = c;
      store_acc_wb256(wb, wp, g, tig, col_off, c);
      bar_wp(wp);  // syncs both sm.red(s0) and wb!
      if (wh == 0 && tig == 0) {
        const float4 g0a = v0 ? __ldg(reinterpret_cast<const float4*>(p.gev_out + (size_t)r0 * PND2 + 0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 g0b = v0 ? __ldg(reinterpret_cast<const float4*>(p.gev_out + (size_t)r0 * PND2 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 g1a = v1 ? __ldg(reinterpret_cast<const float4*>(p.gev_out + (size_t)r1 * PND2 + 0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 g1b = v1 ? __ldg(reinterpret_cast<const float4*>(p.gev_out + (size_t)r1 * PND2 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float g0v[PND2] = {g0a.x, g0a.y, g0a.z, g0a.w, g0b.x, g0b.y, g0b.z, g0b.w};
        const float g1v[PND2] = {g1a.x, g1a.y, g1a.z, g1a.w, g1b.x, g1b.y, g1b.z, g1b.w};
#pragma unroll
        for (int d = 0; d < PND2; ++d) {
          const float s0_0 = sm.red[wp][0][g][d] + sm.red[wp][1][g][d];
          const float s0_1 = sm.red[wp][0][g + 8][d] + sm.red[wp][1][g + 8][d];
          float al0, fp0, rc0, al1, fp1, rc1;
          ev_cap_eval_f(s0_0, p.cap_pre, p.cap_w, al0, fp0, rc0);
          ev_cap_eval_f(s0_1, p.cap_pre, p.cap_w, al1, fp1, rc1);
          sm.gl0[lr0][d] = 2.f * al0 * fp0 * g0v[d] * sm.cdeg[d];
          sm.gl0[lr1][d] = 2.f * al1 * fp1 * g1v[d] * sm.cdeg[d];
        }
      }
      bar_wp(wp);
      {
        const int m_base = (wh * 4 + tig) * 6;
        if (v0) {
          float* dst = p.y_ev + (size_t)r0 * PM2;
#pragma unroll
          for (int k = 0; k < 3; ++k) {
            const int m = m_base + k * 2;
            *reinterpret_cast<float2*>(dst + m) = make_float2(
                ev0_r[k].x * sm.gl0[lr0][sm.mdeg[m]], ev0_r[k].y * sm.gl0[lr0][sm.mdeg[m + 1]]);
          }
        }
        if (v1) {
          float* dst = p.y_ev + (size_t)r1 * PM2;
#pragma unroll
          for (int k = 0; k < 3; ++k) {
            const int m = m_base + k * 2;
            *reinterpret_cast<float2*>(dst + m) = make_float2(
                ev1_r[k].x * sm.gl0[lr1][sm.mdeg[m]], ev1_r[k].y * sm.gl0[lr1][sm.mdeg[m + 1]]);
          }
        }
      }
    } else {
      float2 ev0_r[3], ev1_r[3], gv0_r[3], gv1_r[3];
      {
        float la[PND2], lb[PND2], ga[PND2], gb[PND2];
#pragma unroll
        for (int d = 0; d < PND2; ++d) la[d] = lb[d] = ga[d] = gb[d] = 0.f;
        const int m_base = (wh * 4 + tig) * 6;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          const int m = m_base + k * 2;
          const float2 e0 = ldg_f2(p.ev1 + (size_t)r0 * PM2 + m, v0);
          const float2 e1 = ldg_f2(p.ev1 + (size_t)r1 * PM2 + m, v1);
          const float2 g0 = ldg_f2(p.gev_out + (size_t)r0 * PM2 + m, v0);
          const float2 g1 = ldg_f2(p.gev_out + (size_t)r1 * PM2 + m, v1);
          ev0_r[k] = e0; ev1_r[k] = e1; gv0_r[k] = g0; gv1_r[k] = g1;
          const int d0 = sm.mdeg[m], d1 = sm.mdeg[m + 1];
          la[d0] = fmaf(e0.x, e0.x, la[d0]); lb[d0] = fmaf(e1.x, e1.x, lb[d0]);
          la[d1] = fmaf(e0.y, e0.y, la[d1]); lb[d1] = fmaf(e1.y, e1.y, lb[d1]);
          ga[d0] = fmaf(g0.x, e0.x, ga[d0]); gb[d0] = fmaf(g1.x, e1.x, gb[d0]);
          ga[d1] = fmaf(g0.y, e0.y, ga[d1]); gb[d1] = fmaf(g1.y, e1.y, gb[d1]);
        }
#pragma unroll
        for (int d = 0; d < PND2; ++d) {
          la[d] = sum4(la[d]); lb[d] = sum4(lb[d]);
          ga[d] = sum4(ga[d]); gb[d] = sum4(gb[d]);
          if (tig == 0) {
            sm.red2[wp][wh][g][d] = la[d]; sm.red2[wp][wh][g + 8][d] = lb[d];
            sm.red[wp][wh][g][d] = ga[d];  sm.red[wp][wh][g + 8][d] = gb[d];
          }
        }
      }

      load_acc256_half_coalesced(c, wb, p.gx_out, base_row, col_off, p.n, lane, g, tig);
      const float rs = p.res_lam;
      if (rs != 1.f) {
        for_acc16(c, [&](int, float4& v) { v.x *= rs; v.y *= rs; v.z *= rs; v.w *= rs; });
      }
      xm_acc = c;
      store_acc_wb256(wb, wp, g, tig, col_off, c);
      bar_wp(wp);  // syncs sm.red(D), sm.red2(s0), and wb!

      float b0_0[PND2], b0_1[PND2], c1_0[PND2], c1_1[PND2];
      if (wh == 0 && tig == 0) {
        const float4 e0a = v0 ? __ldg(reinterpret_cast<const float4*>(p.eu_in + (size_t)r0 * PND2 + 0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 e0b = v0 ? __ldg(reinterpret_cast<const float4*>(p.eu_in + (size_t)r0 * PND2 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 e1a = v1 ? __ldg(reinterpret_cast<const float4*>(p.eu_in + (size_t)r1 * PND2 + 0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 e1b = v1 ? __ldg(reinterpret_cast<const float4*>(p.eu_in + (size_t)r1 * PND2 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float eu0[PND2] = {e0a.x, e0a.y, e0a.z, e0a.w, e0b.x, e0b.y, e0b.z, e0b.w};
        const float eu1[PND2] = {e1a.x, e1a.y, e1a.z, e1a.w, e1b.x, e1b.y, e1b.z, e1b.w};
#pragma unroll
        for (int d = 0; d < PND2; ++d) {
          const float s0_0 = sm.red2[wp][0][g][d] + sm.red2[wp][1][g][d];
          const float s0_1 = sm.red2[wp][0][g + 8][d] + sm.red2[wp][1][g + 8][d];
          const float d_0 = sm.red[wp][0][g][d] + sm.red[wp][1][g][d];
          const float d_1 = sm.red[wp][0][g + 8][d] + sm.red[wp][1][g + 8][d];
          ev_cap_bwd_f(s0_0, d_0, eu0[d], p.cap_pre, p.cap_post, p.cap_w,
                       sm.geu[lr0][d], sm.eu[lr0][d], b0_0[d], c1_0[d]);
          ev_cap_bwd_f(s0_1, d_1, eu1[d], p.cap_pre, p.cap_post, p.cap_w,
                       sm.geu[lr1][d], sm.eu[lr1][d], b0_1[d], c1_1[d]);
        }
      }
      bar_wp(wp);

#pragma unroll
      for (int k = 0; k < PND2; ++k) {
        float acc0 = 0.f, acc1 = 0.f;
        for_acc16(c, [&](int nt, const float4& v) {
          const float2 w = *reinterpret_cast<const float2*>(&sm.Wes[k][col_off + nt * 8 + 2 * tig]);
          acc0 = fmaf(v.x, w.x, fmaf(v.y, w.y, acc0)); acc1 = fmaf(v.z, w.x, fmaf(v.w, w.y, acc1));
        });
        acc0 = sum4(acc0); acc1 = sum4(acc1);
        if (tig == 0) { sm.red[wp][wh][g][k] = acc0; sm.red[wp][wh][g + 8][k] = acc1; }
      }
      bar_wp(wp);
      if (wh == 0 && tig == 0) {
#pragma unroll
        for (int k = 0; k < PND2; ++k) {
          float acc0 = sm.red[wp][0][g][k] + sm.red[wp][1][g][k];
          float acc1 = sm.red[wp][0][g + 8][k] + sm.red[wp][1][g + 8][k];
#pragma unroll
          for (int d = 0; d < PND2; ++d) {
            acc0 = fmaf(sm.geu[lr0][d], sm.Wee[k][d], acc0);
            acc1 = fmaf(sm.geu[lr1][d], sm.Wee[k][d], acc1);
          }
          sm.gl0[lr0][k] = fmaf(c1_0[k], acc0 * sm.cdeg[k], b0_0[k]);
          sm.gl0[lr1][k] = fmaf(c1_1[k], acc1 * sm.cdeg[k], b0_1[k]);
        }
      }
      bar_wp(wp);
      {
        const int m_base = (wh * 4 + tig) * 6;
        if (v0) {
          float* dst = p.y_ev + (size_t)r0 * PM2;
#pragma unroll
          for (int k = 0; k < 3; ++k) {
            const int m = m_base + k * 2;
            const int d0 = sm.mdeg[m], d1 = sm.mdeg[m + 1];
            *reinterpret_cast<float2*>(dst + m) = make_float2(
                fmaf(gv0_r[k].x, sm.eu[lr0][d0], ev0_r[k].x * sm.gl0[lr0][d0]),
                fmaf(gv0_r[k].y, sm.eu[lr0][d1], ev0_r[k].y * sm.gl0[lr0][d1]));
          }
        }
        if (v1) {
          float* dst = p.y_ev + (size_t)r1 * PM2;
#pragma unroll
          for (int k = 0; k < 3; ++k) {
            const int m = m_base + k * 2;
            const int d0 = sm.mdeg[m], d1 = sm.mdeg[m + 1];
            *reinterpret_cast<float2*>(dst + m) = make_float2(
                fmaf(gv1_r[k].x, sm.eu[lr1][d0], ev1_r[k].x * sm.gl0[lr1][d0]),
                fmaf(gv1_r[k].y, sm.eu[lr1][d1], ev1_r[k].y * sm.gl0[lr1][d1]));
          }
        }
      }

      // 1. g_x_mlp = gx_scaled + gx_scaled @ Wxs^T + geu @ Wxe^T
      mm_l1_f256_half(c, wb, whi_b + 2 * MAT_B, wlo_b + 2 * MAT_B, wp, wh, lane);
      float ge0[PND2], ge1[PND2];
#pragma unroll
      for (int d = 0; d < PND2; ++d) { ge0[d] = sm.geu[lr0][d]; ge1[d] = sm.geu[lr1][d]; }
      for_acc16_2(c, xm_acc, [&](int nt, float4& v, const float4& gp) {
        const int col = col_off + nt * 8 + 2 * tig;
        float s0x = v.x + gp.x, s0y = v.y + gp.y, s1x = v.z + gp.z, s1y = v.w + gp.w;
#pragma unroll
        for (int d = 0; d < PND2; ++d) {
          const float w0 = sm.Wxe[col][d], w1 = sm.Wxe[col + 1][d];
          s0x = fmaf(ge0[d], w0, s0x); s0y = fmaf(ge0[d], w1, s0y);
          s1x = fmaf(ge1[d], w0, s1x); s1y = fmaf(ge1[d], w1, s1y);
        }
        v = make_float4(s0x, s0y, s1x, s1y);
      });
      xm_acc = c;
      store_acc_wb256(wb, wp, g, tig, col_off, c);
      bar_wp(wp);
    }

    // 2. g_z1 = (g_x_mlp @ W2^T) * dsilu(z1_in)
    mm_l1_f256_half(c, wb, whi_b + 1 * MAT_B, wlo_b + 1 * MAT_B, wp, wh, lane);
    stage_f4_to_wb256_half(wb, p.z1_in, base_row, col_off, p.n, lane);
    for_acc16(c, [&](int nt, float4& v) {
      const int col = col_off + nt * 8 + 2 * tig;
      const float2 z0 = *reinterpret_cast<const float2*>(&wb.f[g][col]);
      const float2 z1 = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
      v = make_float4(v.x * dsilu_f(z0.x), v.y * dsilu_f(z0.y), v.z * dsilu_f(z1.x), v.w * dsilu_f(z1.y));
    });
    __syncwarp();
    store_acc_wb256(wb, wp, g, tig, col_off, c);
    bar_wp(wp);

    // 3. g_x_n1 = g_x_mlp + (g_z1 @ W1^T) * dsilu(x1 * ir) -> RMSNorm bwd -> coalesced y_x (+ optional y_x16)
    mm_l1_f256_half(c, wb, whi_b + 0 * MAT_B, wlo_b + 0 * MAT_B, wp, wh, lane);
    stage_f4_to_wb256_half(wb, p.x1, base_row, col_off, p.n, lane);
    const float ln1_ir0 = v0 ? __ldg(p.ir_in + r0) : 1.f;
    const float ln1_ir1 = v1 ? __ldg(p.ir_in + r1) : 1.f;
    float dot0 = 0.f, dot1 = 0.f;
    for_acc16_2(c, xm_acc, [&](int nt, float4& v, const float4& xm) {
      const int col = col_off + nt * 8 + 2 * tig;
      const float2 x0_raw = *reinterpret_cast<const float2*>(&wb.f[g][col]);
      const float2 x1_raw = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
      v = make_float4(xm.x + v.x * dsilu_f(x0_raw.x * ln1_ir0), xm.y + v.y * dsilu_f(x0_raw.y * ln1_ir0),
                      xm.z + v.z * dsilu_f(x1_raw.x * ln1_ir1), xm.w + v.w * dsilu_f(x1_raw.y * ln1_ir1));
      dot0 = fmaf(v.x, x0_raw.x, fmaf(v.y, x0_raw.y, dot0));
      dot1 = fmaf(v.z, x1_raw.x, fmaf(v.w, x1_raw.y, dot1));
    });
    red_wp2(sm.red, wp, wh, g, tig, dot0, dot1);
    const float k0 = dot0 * INV_PF2 * ln1_ir0 * ln1_ir0, k1 = dot1 * INV_PF2 * ln1_ir1 * ln1_ir1;
    for_acc16(c, [&](int nt, float4& v) {
      const int col = col_off + nt * 8 + 2 * tig;
      const float2 x0 = *reinterpret_cast<const float2*>(&wb.f[g][col]);
      const float2 x1 = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
      v = make_float4(ln1_ir0 * (v.x - x0.x * k0), ln1_ir0 * (v.y - x0.y * k0),
                      ln1_ir1 * (v.z - x1.x * k1), ln1_ir1 * (v.w - x1.y * k1));
    });
    __syncwarp();
    store_acc256_half_coalesced_dual<G16_OUT>(c, wb, p.y_x, p.y_x16, base_row, col_off, p.n, lane, g, tig);
  }
}

template <int PNW = 2>
struct HeadsFwd256V2SmemT {
  WarpBuf256 wb[PNW];
  float sm_hp[PNW][8][PSTR];
  float We_l0[PND2][3 * PF];
  float b1[3 * PF];
  float w2[3 * PF];
};

template <int PWP = 2>
struct HeadsBwd256V2SmemT {
  WarpBuf128 wb[PWP * 2];
  float red[PWP][2][16][PND2];
  float We_l0[PND2][3 * PF];
  float w2[3 * PF];
};

// ---- Shared SMEM K-Panel variants for F=256 (PWP=4 / PNW=4 = 64 atoms/CTA, 4x less L2 weight traffic, 0 spills!) ----
struct PostFwdV2_256PanelSmem : PostFwdV2_256SmemT<4> {
  float res[8][16][PSTR];
  alignas(16) uint4 w_panel[2][1024];
};

struct PostBwdV2_256PanelSmem : PostBwdV2_256SmemT<4> {
  float res[8][16][PSTR];
  alignas(16) uint4 w_panel[2][1024];
};

__device__ __forceinline__ void save_res128_smem(float res_w[16][PSTR], const Acc16& c, int g, int tig) {
  for_acc16(c, [&](int nt, const float4& v) {
    const int col_l = nt * 8 + 2 * tig;
    *reinterpret_cast<float2*>(&res_w[g][col_l])     = make_float2(v.x, v.y);
    *reinterpret_cast<float2*>(&res_w[g + 8][col_l]) = make_float2(v.z, v.w);
  });
}

__device__ __forceinline__ void mm_panel_f256_half(
    Acc16& out, const WarpBuf256& wb, uint4 w_panel[2][1024],
    const void* __restrict__ W_hi_ptr, const void* __restrict__ W_lo_ptr,
    int tid, int wh, int lane) {
  for_acc16(out, [&](int, float4& v) { v = make_float4(0.f, 0.f, 0.f, 0.f); });
  Acc16 clo;
  for_acc16(clo, [&](int, float4& v) { v = make_float4(0.f, 0.f, 0.f, 0.f); });
  const uint4* whi_g = reinterpret_cast<const uint4*>(W_hi_ptr);
  const uint4* wlo_g = reinterpret_cast<const uint4*>(W_lo_ptr);
#pragma unroll 1
  for (int kt0 = 0; kt0 < PKT2; kt0 += 2) {
    const uint4* whi_s = whi_g + kt0 * 512;
    const uint4* wlo_s = wlo_g + kt0 * 512;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int idx = u * 256 + tid;
      w_panel[0][idx] = __ldg(whi_s + idx);
      w_panel[1][idx] = __ldg(wlo_s + idx);
    }
    __syncthreads();
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int kt = kt0 + ks;
      uint32_t ahi[4], alo[4];
      ldm_a4_f16(ahi, &wb.hi[0][kt * 16], PSTR2, lane);
      ldm_a4_f16(alo, &wb.lo[0][kt * 16], PSTR2, lane);
      const int p_off = ks * 512 + (wh * 8) * 32 + lane;
      auto sp = [&](int j, float4& oa, float4& ob, float4& ca, float4& cb) {
        const uint4 bh = w_panel[0][p_off + j * 32];
        const uint4 bl = w_panel[1][p_off + j * 32];
        mma_f16_4(oa, ahi, bh.x, bh.y); mma_f16_4(ob, ahi, bh.z, bh.w);
        mma_f16_4(ca, alo, bh.x, bh.y); mma_f16_4(cb, alo, bh.z, bh.w);
        mma_f16_4(ca, ahi, bl.x, bl.y); mma_f16_4(cb, ahi, bl.z, bl.w);
      };
      sp(0, out.v0,  out.v1,  clo.v0,  clo.v1);
      sp(1, out.v2,  out.v3,  clo.v2,  clo.v3);
      sp(2, out.v4,  out.v5,  clo.v4,  clo.v5);
      sp(3, out.v6,  out.v7,  clo.v6,  clo.v7);
      sp(4, out.v8,  out.v9,  clo.v8,  clo.v9);
      sp(5, out.v10, out.v11, clo.v10, clo.v11);
      sp(6, out.v12, out.v13, clo.v12, clo.v13);
      sp(7, out.v14, out.v15, clo.v14, clo.v15);
    }
    __syncthreads();
  }
  for_acc16_2(out, clo, [&](int, float4& o, const float4& c) {
    o.x = fmaf(c.x, INV_LO_SCALE, o.x); o.y = fmaf(c.y, INV_LO_SCALE, o.y);
    o.z = fmaf(c.z, INV_LO_SCALE, o.z); o.w = fmaf(c.w, INV_LO_SCALE, o.w);
  });
}

template <bool SKIP_WXS, bool FUSE_XIN>
__global__ void __launch_bounds__(256, 1) fused_post_fwd_v2_f256_panel(PostV2Params p) {
  constexpr int PWP = 4, PBT = PWP * 16;
  constexpr size_t MAT_B = (size_t)PF2 * PF2 * sizeof(__half);
  extern __shared__ uint8_t raw[];
  auto& sm = *reinterpret_cast<PostFwdV2_256PanelSmem*>(raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wp = warp >> 1, wh = warp & 1, col_off = wh * 128;
  load_post_v2_256_once<256, true, SKIP_WXS>(sm, p, tid);

  const int total_tiles = (p.n + PBT - 1) / PBT;
  WarpBuf256& wb = sm.wb[wp];
  float (*res_w)[PSTR] = sm.res[warp];
  const uint8_t *whi = static_cast<const uint8_t*>(p.W_hi), *wlo = static_cast<const uint8_t*>(p.W_lo);

  for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const int base_row = tile * PBT + wp * 16;
    const int r0 = base_row + g, r1 = r0 + 8, lr0 = wp * 16 + g, lr1 = lr0 + 8;
    const bool v0 = r0 < p.n, v1 = r1 < p.n;

    {
      float la[PND2], lb[PND2];
#pragma unroll
      for (int d = 0; d < PND2; ++d) la[d] = lb[d] = 0.f;
      const int m_base = (wh * 4 + tig) * 6;
#pragma unroll
      for (int k2 = 0; k2 < 6; k2 += 2) {
        const int m = m_base + k2;
        const float2 e0 = ldg_f2(p.ev1 + (size_t)r0 * PM2 + m, v0);
        const float2 e1 = ldg_f2(p.ev1 + (size_t)r1 * PM2 + m, v1);
        const int d0 = sm.mdeg[m], d1 = sm.mdeg[m + 1];
        la[d0] = fmaf(e0.x, e0.x, la[d0]); lb[d0] = fmaf(e1.x, e1.x, lb[d0]);
        la[d1] = fmaf(e0.y, e0.y, la[d1]); lb[d1] = fmaf(e1.y, e1.y, lb[d1]);
      }
#pragma unroll
      for (int d = 0; d < PND2; ++d) {
        la[d] = sum4(la[d]); lb[d] = sum4(lb[d]);
        if (tig == 0) { sm.red[wp][wh][g][d] = la[d]; sm.red[wp][wh][g + 8][d] = lb[d]; }
      }
      bar_wp(wp);
      if (wh == 0 && tig == 0) {
        float o0[PND2], o1[PND2];
#pragma unroll
        for (int d = 0; d < PND2; ++d) {
          const float s0_0 = sm.red[wp][0][g][d] + sm.red[wp][1][g][d];
          const float s0_1 = sm.red[wp][0][g + 8][d] + sm.red[wp][1][g + 8][d];
          float al0, fp0, rc0, al1, fp1, rc1;
          ev_cap_eval_f(s0_0, p.cap_pre, p.cap_w, al0, fp0, rc0);
          ev_cap_eval_f(s0_1, p.cap_pre, p.cap_w, al1, fp1, rc1);
          o0[d] = rc0 * sm.cdeg[d]; o1[d] = rc1 * sm.cdeg[d];
          if constexpr (!SKIP_WXS) {
            sm.l0[lr0][d] = o0[d]; sm.a1[lr0][d] = al0;
            sm.l0[lr1][d] = o1[d]; sm.a1[lr1][d] = al1;
          }
        }
        if constexpr (SKIP_WXS) {
          if (v0) {
            *reinterpret_cast<float4*>(p.l0_out + (size_t)r0 * PND2 + 0) = make_float4(o0[0], o0[1], o0[2], o0[3]);
            *reinterpret_cast<float4*>(p.l0_out + (size_t)r0 * PND2 + 4) = make_float4(o0[4], o0[5], o0[6], o0[7]);
          }
          if (v1) {
            *reinterpret_cast<float4*>(p.l0_out + (size_t)r1 * PND2 + 0) = make_float4(o1[0], o1[1], o1[2], o1[3]);
            *reinterpret_cast<float4*>(p.l0_out + (size_t)r1 * PND2 + 4) = make_float4(o1[4], o1[5], o1[6], o1[7]);
          }
        }
      }
      bar_wp(wp);
    }

    Acc16 c;
    load_acc256_half_coalesced(c, wb, p.x1, base_row, col_off, p.n, lane, g, tig);
    float s0 = 0.f, s1 = 0.f;
    for_acc16(c, [&](int, const float4& v) {
      s0 = fmaf(v.x, v.x, fmaf(v.y, v.y, s0));
      s1 = fmaf(v.z, v.z, fmaf(v.w, v.w, s1));
    });
    red_wp2(sm.red, wp, wh, g, tig, s0, s1);
    const float ln1_ir0 = rsqrtf(s0 * INV_PF2 + EPS);
    const float ln1_ir1 = rsqrtf(s1 * INV_PF2 + EPS);
    for_acc16(c, [&](int nt, float4& v) {
      const int col_l = nt * 8 + 2 * tig;
      const float4 xn = make_float4(v.x * ln1_ir0, v.y * ln1_ir0, v.z * ln1_ir1, v.w * ln1_ir1);
      *reinterpret_cast<float2*>(&res_w[g][col_l])     = make_float2(xn.x, xn.y);
      *reinterpret_cast<float2*>(&res_w[g + 8][col_l]) = make_float2(xn.z, xn.w);
      v = make_float4(silu_f(xn.x), silu_f(xn.y), silu_f(xn.z), silu_f(xn.w));
    });
    if (wh == 0 && tig == 0) {
      if (v0) p.ir_out[r0] = ln1_ir0;
      if (v1) p.ir_out[r1] = ln1_ir1;
    }
    store_acc_wb256(wb, wp, g, tig, col_off, c);
    bar_wp(wp);

    mm_panel_f256_half(c, wb, sm.w_panel, whi + 0 * MAT_B, wlo + 0 * MAT_B, tid, wh, lane);
    for_acc16(c, [&](int nt, float4& v) {
      const float2 b = *reinterpret_cast<const float2*>(&sm.b1[col_off + nt * 8 + 2 * tig]);
      v = make_float4(v.x + b.x, v.y + b.y, v.z + b.x, v.w + b.y);
    });
    store_acc256_half_coalesced<true>(c, wb, p.z1_out, base_row, col_off, p.n, lane, g, tig);
    for_acc16(c, [&](int, float4& v) {
      v = make_float4(silu_f(v.x), silu_f(v.y), silu_f(v.z), silu_f(v.w));
    });
    store_acc_wb256(wb, wp, g, tig, col_off, c);
    bar_wp(wp);

    mm_panel_f256_half(c, wb, sm.w_panel, whi + 1 * MAT_B, wlo + 1 * MAT_B, tid, wh, lane);
    for_acc16(c, [&](int nt, float4& v) {
      const int col_l = nt * 8 + 2 * tig;
      const float2 b = *reinterpret_cast<const float2*>(&sm.b2[col_off + col_l]);
      const float2 xn0 = *reinterpret_cast<const float2*>(&res_w[g][col_l]);
      const float2 xn1 = *reinterpret_cast<const float2*>(&res_w[g + 8][col_l]);
      v.x += b.x + xn0.x; v.y += b.y + xn0.y;
      v.z += b.x + xn1.x; v.w += b.y + xn1.y;
      if constexpr (!SKIP_WXS) {
        *reinterpret_cast<float2*>(&res_w[g][col_l])     = make_float2(v.x, v.y);
        *reinterpret_cast<float2*>(&res_w[g + 8][col_l]) = make_float2(v.z, v.w);
      }
    });

    if constexpr (SKIP_WXS) {
      store_acc256_half_coalesced(c, wb, p.y_x, base_row, col_off, p.n, lane, g, tig);
    } else {
#pragma unroll
      for (int d = 0; d < PND2; ++d) {
        float acc0 = 0.f, acc1 = 0.f;
        for_acc16(c, [&](int nt, const float4& v) {
          const int col = col_off + nt * 8 + 2 * tig;
          acc0 = fmaf(v.x, sm.Wxe[col][d], fmaf(v.y, sm.Wxe[col + 1][d], acc0));
          acc1 = fmaf(v.z, sm.Wxe[col][d], fmaf(v.w, sm.Wxe[col + 1][d], acc1));
        });
        acc0 = sum4(acc0); acc1 = sum4(acc1);
        if (tig == 0) { sm.red[wp][wh][g][d] = acc0; sm.red[wp][wh][g + 8][d] = acc1; }
      }
      store_acc_wb256(wb, wp, g, tig, col_off, c);
      bar_wp(wp);
      if (wh == 0 && tig == 0) {
#pragma unroll
        for (int d = 0; d < PND2; ++d) {
          float acc0 = sm.red[wp][0][g][d] + sm.red[wp][1][g][d] + sm.be[d];
          float acc1 = sm.red[wp][0][g + 8][d] + sm.red[wp][1][g + 8][d] + sm.be[d];
#pragma unroll
          for (int k = 0; k < PND2; ++k) {
            acc0 = fmaf(sm.l0[lr0][k], sm.Wee[k][d], acc0);
            acc1 = fmaf(sm.l0[lr1][k], sm.Wee[k][d], acc1);
          }
          sm.eu[lr0][d] = acc0; sm.eu[lr1][d] = acc1;
        }
        if (v0) {
          *reinterpret_cast<float4*>(p.eu_out + (size_t)r0 * PND2 + 0) =
              make_float4(sm.eu[lr0][0], sm.eu[lr0][1], sm.eu[lr0][2], sm.eu[lr0][3]);
          *reinterpret_cast<float4*>(p.eu_out + (size_t)r0 * PND2 + 4) =
              make_float4(sm.eu[lr0][4], sm.eu[lr0][5], sm.eu[lr0][6], sm.eu[lr0][7]);
        }
        if (v1) {
          *reinterpret_cast<float4*>(p.eu_out + (size_t)r1 * PND2 + 0) =
              make_float4(sm.eu[lr1][0], sm.eu[lr1][1], sm.eu[lr1][2], sm.eu[lr1][3]);
          *reinterpret_cast<float4*>(p.eu_out + (size_t)r1 * PND2 + 4) =
              make_float4(sm.eu[lr1][4], sm.eu[lr1][5], sm.eu[lr1][6], sm.eu[lr1][7]);
        }
#pragma unroll
        for (int d = 0; d < PND2; ++d) {
          const float ic = 1.f / sm.cdeg[d];
          sm.eu[lr0][d] = ev_cap_post_eff_f(sm.eu[lr0][d], sm.a1[lr0][d], sm.l0[lr0][d] * ic, p.cap_post, p.cap_w);
          sm.eu[lr1][d] = ev_cap_post_eff_f(sm.eu[lr1][d], sm.a1[lr1][d], sm.l0[lr1][d] * ic, p.cap_post, p.cap_w);
        }
      }
      bar_wp(wp);
      {
        const int m_base = (wh * 4 + tig) * 6;
        auto write_ev = [&](int r, int lr) {
          float* dst = p.y_ev + (size_t)r * PM2;
#pragma unroll
          for (int k2 = 0; k2 < 6; k2 += 2) {
            const int m = m_base + k2;
            const float2 ev = __ldg(reinterpret_cast<const float2*>(p.ev1 + (size_t)r * PM2 + m));
            *reinterpret_cast<float2*>(dst + m) = make_float2(
                ev.x * sm.eu[lr][sm.mdeg[m]], ev.y * sm.eu[lr][sm.mdeg[m + 1]]);
          }
        };
        if (v0) write_ev(r0, lr0);
        if (v1) write_ev(r1, lr1);
      }

      mm_panel_f256_half(c, wb, sm.w_panel, whi + 2 * MAT_B, wlo + 2 * MAT_B, tid, wh, lane);
      float l0_0[PND2], l0_1[PND2];
#pragma unroll
      for (int d = 0; d < PND2; ++d) { l0_0[d] = sm.l0[lr0][d]; l0_1[d] = sm.l0[lr1][d]; }
      for_acc16(c, [&](int nt, float4& v) {
        const int col_l = nt * 8 + 2 * tig, col = col_off + col_l;
        const float2 b = *reinterpret_cast<const float2*>(&sm.bs[col]);
        const float2 xm0 = *reinterpret_cast<const float2*>(&res_w[g][col_l]);
        const float2 xm1 = *reinterpret_cast<const float2*>(&res_w[g + 8][col_l]);
        float s0x = v.x + b.x + xm0.x, s0y = v.y + b.y + xm0.y;
        float s1x = v.z + b.x + xm1.x, s1y = v.w + b.y + xm1.y;
#pragma unroll
        for (int d = 0; d < PND2; ++d) {
          const float2 w = *reinterpret_cast<const float2*>(&sm.Wes[d][col]);
          s0x = fmaf(l0_0[d], w.x, s0x); s0y = fmaf(l0_0[d], w.y, s0y);
          s1x = fmaf(l0_1[d], w.x, s1x); s1y = fmaf(l0_1[d], w.y, s1y);
        }
        v = make_float4(s0x, s0y, s1x, s1y);
      });
      if constexpr (FUSE_XIN) {
        const int e0 = v0 ? __ldg(p.elem + r0) : 0, e1 = v1 ? __ldg(p.elem + r1) : 0;
        const float *t0 = p.x0_tab + (size_t)e0 * PF2 + col_off + 2 * tig;
        const float *t1 = p.x0_tab + (size_t)e1 * PF2 + col_off + 2 * tig;
        const float rl = p.res_lam, xl = p.x0_lam;
        for_acc16(c, [&](int nt, float4& v) {
          const float2 b0 = ldg_f2(t0 + nt * 8, v0), b1 = ldg_f2(t1 + nt * 8, v1);
          v = make_float4(fmaf(rl, v.x, xl * b0.x), fmaf(rl, v.y, xl * b0.y),
                          fmaf(rl, v.z, xl * b1.x), fmaf(rl, v.w, xl * b1.y));
        });
      }
      store_acc256_half_coalesced(c, wb, p.y_x, base_row, col_off, p.n, lane, g, tig);
    }
  }
}

template <bool SKIP_WXS, bool G16_OUT>
__global__ void __launch_bounds__(256, 1) fused_post_bwd_v2_f256_panel(PostV2Params p) {
  constexpr int PWP = 4, PBT = PWP * 16;
  constexpr size_t MAT_B = (size_t)PF2 * PF2 * sizeof(__half);
  extern __shared__ uint8_t raw[];
  auto& sm = *reinterpret_cast<PostBwdV2_256PanelSmem*>(raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wp = warp >> 1, wh = warp & 1, col_off = wh * 128;
  load_post_v2_256_once<256, false, SKIP_WXS>(sm, p, tid);

  const int total_tiles = (p.n + PBT - 1) / PBT;
  WarpBuf256& wb = sm.wb[wp];
  float (*res_w)[PSTR] = sm.res[warp];
  const uint8_t *whi_b = static_cast<const uint8_t*>(p.W_hi) + 3 * MAT_B;
  const uint8_t *wlo_b = static_cast<const uint8_t*>(p.W_lo) + 3 * MAT_B;

  for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const int base_row = tile * PBT + wp * 16;
    const int r0 = base_row + g, r1 = r0 + 8, lr0 = wp * 16 + g, lr1 = lr0 + 8;
    const bool v0 = r0 < p.n, v1 = r1 < p.n;

    Acc16 c;
    if constexpr (SKIP_WXS) {
      float2 ev0_r[3], ev1_r[3];
      {
        float la[PND2], lb[PND2];
#pragma unroll
        for (int d = 0; d < PND2; ++d) la[d] = lb[d] = 0.f;
        const int m_base = (wh * 4 + tig) * 6;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          const int m = m_base + k * 2;
          const float2 e0 = ldg_f2(p.ev1 + (size_t)r0 * PM2 + m, v0);
          const float2 e1 = ldg_f2(p.ev1 + (size_t)r1 * PM2 + m, v1);
          ev0_r[k] = e0; ev1_r[k] = e1;
          const int d0 = sm.mdeg[m], d1 = sm.mdeg[m + 1];
          la[d0] = fmaf(e0.x, e0.x, la[d0]); lb[d0] = fmaf(e1.x, e1.x, lb[d0]);
          la[d1] = fmaf(e0.y, e0.y, la[d1]); lb[d1] = fmaf(e1.y, e1.y, lb[d1]);
        }
#pragma unroll
        for (int d = 0; d < PND2; ++d) {
          la[d] = sum4(la[d]); lb[d] = sum4(lb[d]);
          if (tig == 0) { sm.red[wp][wh][g][d] = la[d]; sm.red[wp][wh][g + 8][d] = lb[d]; }
        }
      }
      load_acc256_half_coalesced(c, wb, p.gx_out, base_row, col_off, p.n, lane, g, tig);
      save_res128_smem(res_w, c, g, tig);
      store_acc_wb256(wb, wp, g, tig, col_off, c);
      bar_wp(wp);
      if (wh == 0 && tig == 0) {
        const float4 g0a = v0 ? __ldg(reinterpret_cast<const float4*>(p.gev_out + (size_t)r0 * PND2 + 0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 g0b = v0 ? __ldg(reinterpret_cast<const float4*>(p.gev_out + (size_t)r0 * PND2 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 g1a = v1 ? __ldg(reinterpret_cast<const float4*>(p.gev_out + (size_t)r1 * PND2 + 0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 g1b = v1 ? __ldg(reinterpret_cast<const float4*>(p.gev_out + (size_t)r1 * PND2 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float g0v[PND2] = {g0a.x, g0a.y, g0a.z, g0a.w, g0b.x, g0b.y, g0b.z, g0b.w};
        const float g1v[PND2] = {g1a.x, g1a.y, g1a.z, g1a.w, g1b.x, g1b.y, g1b.z, g1b.w};
#pragma unroll
        for (int d = 0; d < PND2; ++d) {
          const float s0_0 = sm.red[wp][0][g][d] + sm.red[wp][1][g][d];
          const float s0_1 = sm.red[wp][0][g + 8][d] + sm.red[wp][1][g + 8][d];
          float al0, fp0, rc0, al1, fp1, rc1;
          ev_cap_eval_f(s0_0, p.cap_pre, p.cap_w, al0, fp0, rc0);
          ev_cap_eval_f(s0_1, p.cap_pre, p.cap_w, al1, fp1, rc1);
          sm.gl0[lr0][d] = 2.f * al0 * fp0 * g0v[d] * sm.cdeg[d];
          sm.gl0[lr1][d] = 2.f * al1 * fp1 * g1v[d] * sm.cdeg[d];
        }
      }
      bar_wp(wp);
      {
        const int m_base = (wh * 4 + tig) * 6;
        if (v0) {
          float* dst = p.y_ev + (size_t)r0 * PM2;
#pragma unroll
          for (int k = 0; k < 3; ++k) {
            const int m = m_base + k * 2;
            *reinterpret_cast<float2*>(dst + m) = make_float2(
                ev0_r[k].x * sm.gl0[lr0][sm.mdeg[m]], ev0_r[k].y * sm.gl0[lr0][sm.mdeg[m + 1]]);
          }
        }
        if (v1) {
          float* dst = p.y_ev + (size_t)r1 * PM2;
#pragma unroll
          for (int k = 0; k < 3; ++k) {
            const int m = m_base + k * 2;
            *reinterpret_cast<float2*>(dst + m) = make_float2(
                ev1_r[k].x * sm.gl0[lr1][sm.mdeg[m]], ev1_r[k].y * sm.gl0[lr1][sm.mdeg[m + 1]]);
          }
        }
      }
    } else {
      float2 ev0_r[3], ev1_r[3], gv0_r[3], gv1_r[3];
      {
        float la[PND2], lb[PND2], ga[PND2], gb[PND2];
#pragma unroll
        for (int d = 0; d < PND2; ++d) la[d] = lb[d] = ga[d] = gb[d] = 0.f;
        const int m_base = (wh * 4 + tig) * 6;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          const int m = m_base + k * 2;
          const float2 e0 = ldg_f2(p.ev1 + (size_t)r0 * PM2 + m, v0);
          const float2 e1 = ldg_f2(p.ev1 + (size_t)r1 * PM2 + m, v1);
          const float2 g0 = ldg_f2(p.gev_out + (size_t)r0 * PM2 + m, v0);
          const float2 g1 = ldg_f2(p.gev_out + (size_t)r1 * PM2 + m, v1);
          ev0_r[k] = e0; ev1_r[k] = e1; gv0_r[k] = g0; gv1_r[k] = g1;
          const int d0 = sm.mdeg[m], d1 = sm.mdeg[m + 1];
          la[d0] = fmaf(e0.x, e0.x, la[d0]); lb[d0] = fmaf(e1.x, e1.x, lb[d0]);
          la[d1] = fmaf(e0.y, e0.y, la[d1]); lb[d1] = fmaf(e1.y, e1.y, lb[d1]);
          ga[d0] = fmaf(g0.x, e0.x, ga[d0]); gb[d0] = fmaf(g1.x, e1.x, gb[d0]);
          ga[d1] = fmaf(g0.y, e0.y, ga[d1]); gb[d1] = fmaf(g1.y, e1.y, gb[d1]);
        }
#pragma unroll
        for (int d = 0; d < PND2; ++d) {
          la[d] = sum4(la[d]); lb[d] = sum4(lb[d]);
          ga[d] = sum4(ga[d]); gb[d] = sum4(gb[d]);
          if (tig == 0) {
            sm.red2[wp][wh][g][d] = la[d]; sm.red2[wp][wh][g + 8][d] = lb[d];
            sm.red[wp][wh][g][d] = ga[d];  sm.red[wp][wh][g + 8][d] = gb[d];
          }
        }
      }

      load_acc256_half_coalesced(c, wb, p.gx_out, base_row, col_off, p.n, lane, g, tig);
      const float rs = p.res_lam;
      if (rs != 1.f) {
        for_acc16(c, [&](int, float4& v) { v.x *= rs; v.y *= rs; v.z *= rs; v.w *= rs; });
      }
      save_res128_smem(res_w, c, g, tig);
      store_acc_wb256(wb, wp, g, tig, col_off, c);
      bar_wp(wp);

      float b0_0[PND2], b0_1[PND2], c1_0[PND2], c1_1[PND2];
      if (wh == 0 && tig == 0) {
        const float4 e0a = v0 ? __ldg(reinterpret_cast<const float4*>(p.eu_in + (size_t)r0 * PND2 + 0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 e0b = v0 ? __ldg(reinterpret_cast<const float4*>(p.eu_in + (size_t)r0 * PND2 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 e1a = v1 ? __ldg(reinterpret_cast<const float4*>(p.eu_in + (size_t)r1 * PND2 + 0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 e1b = v1 ? __ldg(reinterpret_cast<const float4*>(p.eu_in + (size_t)r1 * PND2 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float eu0[PND2] = {e0a.x, e0a.y, e0a.z, e0a.w, e0b.x, e0b.y, e0b.z, e0b.w};
        const float eu1[PND2] = {e1a.x, e1a.y, e1a.z, e1a.w, e1b.x, e1b.y, e1b.z, e1b.w};
#pragma unroll
        for (int d = 0; d < PND2; ++d) {
          const float s0_0 = sm.red2[wp][0][g][d] + sm.red2[wp][1][g][d];
          const float s0_1 = sm.red2[wp][0][g + 8][d] + sm.red2[wp][1][g + 8][d];
          const float d_0 = sm.red[wp][0][g][d] + sm.red[wp][1][g][d];
          const float d_1 = sm.red[wp][0][g + 8][d] + sm.red[wp][1][g + 8][d];
          ev_cap_bwd_f(s0_0, d_0, eu0[d], p.cap_pre, p.cap_post, p.cap_w,
                       sm.geu[lr0][d], sm.eu[lr0][d], b0_0[d], c1_0[d]);
          ev_cap_bwd_f(s0_1, d_1, eu1[d], p.cap_pre, p.cap_post, p.cap_w,
                       sm.geu[lr1][d], sm.eu[lr1][d], b0_1[d], c1_1[d]);
        }
      }
      bar_wp(wp);

#pragma unroll
      for (int k = 0; k < PND2; ++k) {
        float acc0 = 0.f, acc1 = 0.f;
        for_acc16(c, [&](int nt, const float4& v) {
          const float2 w = *reinterpret_cast<const float2*>(&sm.Wes[k][col_off + nt * 8 + 2 * tig]);
          acc0 = fmaf(v.x, w.x, fmaf(v.y, w.y, acc0)); acc1 = fmaf(v.z, w.x, fmaf(v.w, w.y, acc1));
        });
        acc0 = sum4(acc0); acc1 = sum4(acc1);
        if (tig == 0) { sm.red[wp][wh][g][k] = acc0; sm.red[wp][wh][g + 8][k] = acc1; }
      }
      bar_wp(wp);
      if (wh == 0 && tig == 0) {
#pragma unroll
        for (int k = 0; k < PND2; ++k) {
          float acc0 = sm.red[wp][0][g][k] + sm.red[wp][1][g][k];
          float acc1 = sm.red[wp][0][g + 8][k] + sm.red[wp][1][g + 8][k];
#pragma unroll
          for (int d = 0; d < PND2; ++d) {
            acc0 = fmaf(sm.geu[lr0][d], sm.Wee[k][d], acc0);
            acc1 = fmaf(sm.geu[lr1][d], sm.Wee[k][d], acc1);
          }
          sm.gl0[lr0][k] = fmaf(c1_0[k], acc0 * sm.cdeg[k], b0_0[k]);
          sm.gl0[lr1][k] = fmaf(c1_1[k], acc1 * sm.cdeg[k], b0_1[k]);
        }
      }
      bar_wp(wp);
      {
        const int m_base = (wh * 4 + tig) * 6;
        if (v0) {
          float* dst = p.y_ev + (size_t)r0 * PM2;
#pragma unroll
          for (int k = 0; k < 3; ++k) {
            const int m = m_base + k * 2;
            const int d0 = sm.mdeg[m], d1 = sm.mdeg[m + 1];
            *reinterpret_cast<float2*>(dst + m) = make_float2(
                fmaf(gv0_r[k].x, sm.eu[lr0][d0], ev0_r[k].x * sm.gl0[lr0][d0]),
                fmaf(gv0_r[k].y, sm.eu[lr0][d1], ev0_r[k].y * sm.gl0[lr0][d1]));
          }
        }
        if (v1) {
          float* dst = p.y_ev + (size_t)r1 * PM2;
#pragma unroll
          for (int k = 0; k < 3; ++k) {
            const int m = m_base + k * 2;
            const int d0 = sm.mdeg[m], d1 = sm.mdeg[m + 1];
            *reinterpret_cast<float2*>(dst + m) = make_float2(
                fmaf(gv1_r[k].x, sm.eu[lr1][d0], ev1_r[k].x * sm.gl0[lr1][d0]),
                fmaf(gv1_r[k].y, sm.eu[lr1][d1], ev1_r[k].y * sm.gl0[lr1][d1]));
          }
        }
      }

      mm_panel_f256_half(c, wb, sm.w_panel, whi_b + 2 * MAT_B, wlo_b + 2 * MAT_B, tid, wh, lane);
      float ge0[PND2], ge1[PND2];
#pragma unroll
      for (int d = 0; d < PND2; ++d) { ge0[d] = sm.geu[lr0][d]; ge1[d] = sm.geu[lr1][d]; }
      for_acc16(c, [&](int nt, float4& v) {
        const int col_l = nt * 8 + 2 * tig, col = col_off + col_l;
        const float2 gp0 = *reinterpret_cast<const float2*>(&res_w[g][col_l]);
        const float2 gp1 = *reinterpret_cast<const float2*>(&res_w[g + 8][col_l]);
        float s0x = v.x + gp0.x, s0y = v.y + gp0.y, s1x = v.z + gp1.x, s1y = v.w + gp1.y;
#pragma unroll
        for (int d = 0; d < PND2; ++d) {
          const float w0 = sm.Wxe[col][d], w1 = sm.Wxe[col + 1][d];
          s0x = fmaf(ge0[d], w0, s0x); s0y = fmaf(ge0[d], w1, s0y);
          s1x = fmaf(ge1[d], w0, s1x); s1y = fmaf(ge1[d], w1, s1y);
        }
        v = make_float4(s0x, s0y, s1x, s1y);
      });
      save_res128_smem(res_w, c, g, tig);
      store_acc_wb256(wb, wp, g, tig, col_off, c);
      bar_wp(wp);
    }

    mm_panel_f256_half(c, wb, sm.w_panel, whi_b + 1 * MAT_B, wlo_b + 1 * MAT_B, tid, wh, lane);
    stage_f4_to_wb256_half(wb, p.z1_in, base_row, col_off, p.n, lane);
    for_acc16(c, [&](int nt, float4& v) {
      const int col = col_off + nt * 8 + 2 * tig;
      const float2 z0 = *reinterpret_cast<const float2*>(&wb.f[g][col]);
      const float2 z1 = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
      v = make_float4(v.x * dsilu_f(z0.x), v.y * dsilu_f(z0.y), v.z * dsilu_f(z1.x), v.w * dsilu_f(z1.y));
    });
    __syncwarp();
    store_acc_wb256(wb, wp, g, tig, col_off, c);
    bar_wp(wp);

    mm_panel_f256_half(c, wb, sm.w_panel, whi_b + 0 * MAT_B, wlo_b + 0 * MAT_B, tid, wh, lane);
    stage_f4_to_wb256_half(wb, p.x1, base_row, col_off, p.n, lane);
    const float ln1_ir0 = v0 ? __ldg(p.ir_in + r0) : 1.f;
    const float ln1_ir1 = v1 ? __ldg(p.ir_in + r1) : 1.f;
    float dot0 = 0.f, dot1 = 0.f;
    for_acc16(c, [&](int nt, float4& v) {
      const int col_l = nt * 8 + 2 * tig, col = col_off + col_l;
      const float2 xm0 = *reinterpret_cast<const float2*>(&res_w[g][col_l]);
      const float2 xm1 = *reinterpret_cast<const float2*>(&res_w[g + 8][col_l]);
      const float2 x0_raw = *reinterpret_cast<const float2*>(&wb.f[g][col]);
      const float2 x1_raw = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
      v = make_float4(xm0.x + v.x * dsilu_f(x0_raw.x * ln1_ir0), xm0.y + v.y * dsilu_f(x0_raw.y * ln1_ir0),
                      xm1.x + v.z * dsilu_f(x1_raw.x * ln1_ir1), xm1.y + v.w * dsilu_f(x1_raw.y * ln1_ir1));
      dot0 = fmaf(v.x, x0_raw.x, fmaf(v.y, x0_raw.y, dot0));
      dot1 = fmaf(v.z, x1_raw.x, fmaf(v.w, x1_raw.y, dot1));
    });
    red_wp2(sm.red, wp, wh, g, tig, dot0, dot1);
    const float k0 = dot0 * INV_PF2 * ln1_ir0 * ln1_ir0, k1 = dot1 * INV_PF2 * ln1_ir1 * ln1_ir1;
    for_acc16(c, [&](int nt, float4& v) {
      const int col = col_off + nt * 8 + 2 * tig;
      const float2 x0 = *reinterpret_cast<const float2*>(&wb.f[g][col]);
      const float2 x1 = *reinterpret_cast<const float2*>(&wb.f[g + 8][col]);
      v = make_float4(ln1_ir0 * (v.x - x0.x * k0), ln1_ir0 * (v.y - x0.y * k0),
                      ln1_ir1 * (v.z - x1.x * k1), ln1_ir1 * (v.w - x1.y * k1));
    });
    __syncwarp();
    store_acc256_half_coalesced_dual<G16_OUT>(c, wb, p.y_x, p.y_x16, base_row, col_off, p.n, lane, g, tig);
  }
}

template <int PNW = 2>
__global__ void __launch_bounds__(PNW * 32, 4) fused_heads_fwd_v2_f256(HeadsFwdParams p) {
  constexpr int PBT = PNW * 16;
  constexpr size_t MAT_B = (size_t)PF2 * PF * sizeof(__half);
  extern __shared__ uint8_t raw[];
  auto& sm = *reinterpret_cast<HeadsFwd256V2SmemT<PNW>*>(raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  for (int i = tid; i < 3 * PF; i += PNW * 32) {
    sm.b1[i] = p.b1[i];
    sm.w2[i] = p.w2[i];
    for (int d = 0; d < PND2; ++d) sm.We_l0[d][i] = p.We_l0[d * (3 * PF) + i];
  }
  __syncthreads();

  const int total_tiles = (p.n + PBT - 1) / PBT;
  WarpBuf256& wb = sm.wb[warp];
  float (*hp_w)[PSTR] = sm.sm_hp[warp];
  const uint8_t *whi = static_cast<const uint8_t*>(p.W_hi), *wlo = static_cast<const uint8_t*>(p.W_lo);
  const int c4 = lane << 2;

  for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const int base_row = tile * PBT + warp * 16;
    const int r0 = base_row + g, r1 = r0 + 8;
    const bool v0 = r0 < p.n, v1 = r1 < p.n;
    const int z0 = v0 ? __ldg(p.z + r0) : 0, z1 = v1 ? __ldg(p.z + r1) : 0;
    const float4 l0_0a = v0 ? __ldg(reinterpret_cast<const float4*>(p.l0 + (size_t)r0 * PND2 + 0)) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 l0_0b = v0 ? __ldg(reinterpret_cast<const float4*>(p.l0 + (size_t)r0 * PND2 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 l0_1a = v1 ? __ldg(reinterpret_cast<const float4*>(p.l0 + (size_t)r1 * PND2 + 0)) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 l0_1b = v1 ? __ldg(reinterpret_cast<const float4*>(p.l0 + (size_t)r1 * PND2 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float l0_0[PND2] = {l0_0a.x, l0_0a.y, l0_0a.z, l0_0a.w, l0_0b.x, l0_0b.y, l0_0b.z, l0_0b.w};
    const float l0_1[PND2] = {l0_1a.x, l0_1a.y, l0_1a.z, l0_1a.w, l0_1b.x, l0_1b.y, l0_1b.z, l0_1b.w};

#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int cc = half * 128 + c4;
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        const int gr = base_row + r;
        const float4 v = (gr < p.n) ? __ldg(reinterpret_cast<const float4*>(p.x_mlp + (size_t)gr * PF2 + cc))
                                    : make_float4(0.f, 0.f, 0.f, 0.f);
        uint32_t h0, l0, h1, l1;
        split_f16x2(v.x, v.y, h0, l0);
        split_f16x2(v.z, v.w, h1, l1);
        *reinterpret_cast<uint2*>(&wb.hi[r][cc]) = make_uint2(h0, h1);
        *reinterpret_cast<uint2*>(&wb.lo[r][cc]) = make_uint2(l0, l1);
      }
    }
    __syncwarp();

    auto flush_hp8 = [&](int blk, int row_off) {
      const int blk_off = blk * PF;
      __syncwarp();
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int gr = base_row + row_off + r;
        if (gr < p.n)
          __stcs(reinterpret_cast<float4*>(p.h_pre + (size_t)gr * (3 * PF) + blk_off + c4),
                 *reinterpret_cast<const float4*>(&hp_w[r][c4]));
      }
      __syncwarp();
    };

    auto eval_h = [&](Acc16& c, int blk_off, float& a_lo0, float& a_lo1, float& a_hi0, float& a_hi1, bool split_hi) {
      for_acc16(c, [&](int nt, float4& v) {
        const int col_l = nt * 8 + 2 * tig, col = blk_off + col_l;
        const float2 b = *reinterpret_cast<const float2*>(&sm.b1[col]);
        const float2 w = *reinterpret_cast<const float2*>(&sm.w2[col]);
        float h00 = v.x + b.x, h01 = v.y + b.y, h10 = v.z + b.x, h11 = v.w + b.y;
#pragma unroll
        for (int d = 0; d < PND2; ++d) {
          const float2 e = *reinterpret_cast<const float2*>(&sm.We_l0[d][col]);
          h00 = fmaf(l0_0[d], e.x, h00); h01 = fmaf(l0_0[d], e.y, h01);
          h10 = fmaf(l0_1[d], e.x, h10); h11 = fmaf(l0_1[d], e.y, h11);
        }
        *reinterpret_cast<float2*>(&hp_w[g][col_l]) = make_float2(h00, h01);
        v.z = h10; v.w = h11;
        const float t0 = fmaf(silu_f(h00), w.x, silu_f(h01) * w.y);
        const float t1 = fmaf(silu_f(h10), w.x, silu_f(h11) * w.y);
        if (!split_hi || nt < 8) { a_lo0 += t0; a_lo1 += t1; }
        else                     { a_hi0 += t0; a_hi1 += t1; }
      });
    };

    Acc16 c;
    float dm0 = 0.f, dm1 = 0.f;
    // Block 0: Energy
    mm_l1_256x128(c, wb, whi + 0 * MAT_B, wlo + 0 * MAT_B, lane);
    float ae0 = 0.f, ae1 = 0.f;
    eval_h(c, 0, ae0, ae1, dm0, dm1, false);
    flush_hp8(0, 0);
    for_acc16(c, [&](int nt, const float4& v) {
      *reinterpret_cast<float2*>(&hp_w[g][nt * 8 + 2 * tig]) = make_float2(v.z, v.w);
    });
    flush_hp8(0, 8);
    ae0 = sum4(ae0); ae1 = sum4(ae1);
    if (tig == 0) {
      if (v0) p.e_loc[r0] = fmaf(ae0, __ldg(p.e_sc + z0), __ldg(p.e_off + z0));
      if (v1) p.e_loc[r1] = fmaf(ae1, __ldg(p.e_sc + z1), __ldg(p.e_off + z1));
    }

    // Block 1: Charge
    mm_l1_256x128(c, wb, whi + 1 * MAT_B, wlo + 1 * MAT_B, lane);
    float aq0 = 0.f, aq1 = 0.f;
    eval_h(c, PF, aq0, aq1, dm0, dm1, false);
    flush_hp8(1, 0);
    for_acc16(c, [&](int nt, const float4& v) {
      *reinterpret_cast<float2*>(&hp_w[g][nt * 8 + 2 * tig]) = make_float2(v.z, v.w);
    });
    flush_hp8(1, 8);
    aq0 = sum4(aq0); aq1 = sum4(aq1);
    if (tig == 0) {
      if (v0) p.raw_q[r0] = aq0 + __ldg(p.q_sh + z0);
      if (v1) p.raw_q[r1] = aq1 + __ldg(p.q_sh + z1);
    }

    // Block 2: Hirshfeld a0 (64) + c6 (64)
    mm_l1_256x128(c, wb, whi + 2 * MAT_B, wlo + 2 * MAT_B, lane);
    float aa0 = 0.f, aa1 = 0.f, ac0 = 0.f, ac1 = 0.f;
    eval_h(c, 2 * PF, aa0, aa1, ac0, ac1, true);
    flush_hp8(2, 0);
    for_acc16(c, [&](int nt, const float4& v) {
      *reinterpret_cast<float2*>(&hp_w[g][nt * 8 + 2 * tig]) = make_float2(v.z, v.w);
    });
    flush_hp8(2, 8);
    aa0 = sum4(aa0); aa1 = sum4(aa1); ac0 = sum4(ac0); ac1 = sum4(ac1);
    if (tig == 0) {
      auto sgn = [](float u) { return (u > 0.f) ? 1.f : ((u < 0.f) ? -1.f : 0.f); };
      if (v0) {
        const float ua = aa0 + __ldg(p.a_sh + z0), uc = ac0 + __ldg(p.c_sh + z0);
        p.a0[r0] = fabsf(ua); p.c6[r0] = fabsf(uc);
        *reinterpret_cast<float2*>(p.s_ac + (size_t)r0 * 2) = make_float2(sgn(ua), sgn(uc));
      }
      if (v1) {
        const float ua = aa1 + __ldg(p.a_sh + z1), uc = ac1 + __ldg(p.c_sh + z1);
        p.a0[r1] = fabsf(ua); p.c6[r1] = fabsf(uc);
        *reinterpret_cast<float2*>(p.s_ac + (size_t)r1 * 2) = make_float2(sgn(ua), sgn(uc));
      }
    }
  }
}

template <int PWP = 2>
__global__ void __launch_bounds__(PWP * 64, PWP == 1 ? 4 : 2) fused_heads_bwd_v2_f256(HeadsBwdParams p) {
  constexpr int PBT = PWP * 16;
  constexpr size_t MAT128_B = (size_t)PF * PF * sizeof(__half);
  extern __shared__ uint8_t raw[];
  auto& sm = *reinterpret_cast<HeadsBwd256V2SmemT<PWP>*>(raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wp = warp >> 1, wh = warp & 1;
  for (int i = tid; i < 3 * PF; i += PWP * 64) {
    sm.w2[i] = p.w2[i];
    for (int d = 0; d < PND2; ++d) sm.We_l0[d][i] = p.We_l0[d * (3 * PF) + i];
  }
  __syncthreads();

  const int total_tiles = (p.n + PBT - 1) / PBT;
  WarpBuf128& wb_gh = sm.wb[wp * 2];
  WarpBuf128& wb_out = sm.wb[wp * 2 + wh];
  // Backward 6 x (128x128) matrices start immediately after the 3 x (256x128) = 6 x (128x128) forward matrices.
  const uint8_t *whi_b = static_cast<const uint8_t*>(p.W_hi) + 6 * MAT128_B;
  const uint8_t *wlo_b = static_cast<const uint8_t*>(p.W_lo) + 6 * MAT128_B;
  const int c4 = lane << 2;

  for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const int base_row = tile * PBT + wp * 16;
    const int r0 = base_row + g, r1 = r0 + 8;
    const bool v0 = r0 < p.n, v1 = r1 < p.n;
    const int z0 = v0 ? __ldg(p.z + r0) : 0, z1 = v1 ? __ldg(p.z + r1) : 0;
    const float me0 = v0 ? __ldg(p.g_e + r0) * __ldg(p.e_sc + z0) : 0.f;
    const float me1 = v1 ? __ldg(p.g_e + r1) * __ldg(p.e_sc + z1) : 0.f;
    const float mq0 = v0 ? __ldg(p.g_q + r0) : 0.f, mq1 = v1 ? __ldg(p.g_q + r1) : 0.f;
    float ma0 = 0.f, ma1 = 0.f, mc0 = 0.f, mc1 = 0.f;
    if (p.do_disp) {
      const float2 s0 = v0 ? __ldg(reinterpret_cast<const float2*>(p.s_ac + (size_t)r0 * 2)) : make_float2(0.f, 0.f);
      const float2 s1 = v1 ? __ldg(reinterpret_cast<const float2*>(p.s_ac + (size_t)r1 * 2)) : make_float2(0.f, 0.f);
      ma0 = v0 ? __ldg(p.g_a0 + r0) * s0.x : 0.f; ma1 = v1 ? __ldg(p.g_a0 + r1) * s1.x : 0.f;
      mc0 = v0 ? __ldg(p.g_c6 + r0) * s0.y : 0.f; mc1 = v1 ? __ldg(p.g_c6 + r1) * s1.y : 0.f;
    }

    float gl0[PND2], gl1[PND2];
#pragma unroll
    for (int d = 0; d < PND2; ++d) gl0[d] = gl1[d] = 0.f;

    auto prep_block = [&](int blk, float m0, float m1) {
      const int off = blk * PF;
      const int r_base = wh * 8;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int lr = r_base + r, gr = base_row + lr;
        *reinterpret_cast<float4*>(&wb_gh.f[lr][c4]) =
            (gr < p.n) ? __ldg(reinterpret_cast<const float4*>(p.h_pre + (size_t)gr * (3 * PF) + off + c4))
                       : make_float4(0.f, 0.f, 0.f, 0.f);
      }
      bar_wp(wp);
      float4 gbuf[8];
      const int nt_base = wh * 8;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int col_l = (nt_base + k) * 8 + 2 * tig, col = off + col_l;
        const float2 h0 = *reinterpret_cast<const float2*>(&wb_gh.f[g][col_l]);
        const float2 h1 = *reinterpret_cast<const float2*>(&wb_gh.f[g + 8][col_l]);
        const float2 w = *reinterpret_cast<const float2*>(&sm.w2[col]);
        const float g00 = m0 * w.x * dsilu_f(h0.x), g01 = m0 * w.y * dsilu_f(h0.y);
        const float g10 = m1 * w.x * dsilu_f(h1.x), g11 = m1 * w.y * dsilu_f(h1.y);
        gbuf[k] = make_float4(g00, g01, g10, g11);
#pragma unroll
        for (int d = 0; d < PND2; ++d) {
          const float2 e = *reinterpret_cast<const float2*>(&sm.We_l0[d][col]);
          gl0[d] = fmaf(g00, e.x, fmaf(g01, e.y, gl0[d]));
          gl1[d] = fmaf(g10, e.x, fmaf(g11, e.y, gl1[d]));
        }
      }
      bar_wp(wp);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int col_l = (nt_base + k) * 8 + 2 * tig;
        const float4 v = gbuf[k];
        uint32_t h0, l0, h1, l1;
        split_f16x2(v.x, v.y, h0, l0);
        split_f16x2(v.z, v.w, h1, l1);
        *reinterpret_cast<uint32_t*>(&wb_gh.hi[g][col_l]) = h0;
        *reinterpret_cast<uint32_t*>(&wb_gh.lo[g][col_l]) = l0;
        *reinterpret_cast<uint32_t*>(&wb_gh.hi[g + 8][col_l]) = h1;
        *reinterpret_cast<uint32_t*>(&wb_gh.lo[g + 8][col_l]) = l1;
      }
      bar_wp(wp);
    };

    Acc16 gx_acc;
    prep_block(0, me0, me1);
    mm_l1_f128<true, false>(
        gx_acc, wb_gh, whi_b + (0 + wh) * MAT128_B, wlo_b + (0 + wh) * MAT128_B, lane);
    bar_wp(wp);

    prep_block(1, mq0, mq1);
    mm_l1_f128<true, true>(
        gx_acc, wb_gh, whi_b + (2 + wh) * MAT128_B, wlo_b + (2 + wh) * MAT128_B, lane);
    bar_wp(wp);

    if (p.do_disp) {
      prep_block(2, wh == 0 ? ma0 : mc0, wh == 0 ? ma1 : mc1);
      mm_l1_f128<true, true>(
          gx_acc, wb_gh, whi_b + (4 + wh) * MAT128_B, wlo_b + (4 + wh) * MAT128_B, lane);
      bar_wp(wp);
    }
    store_acc_coalesced(gx_acc, wb_out, p.gx_mlp + wh * 128, base_row, p.n, lane, g, tig, PF2);

#pragma unroll
    for (int d = 0; d < PND2; ++d) {
      gl0[d] = sum4(gl0[d]); gl1[d] = sum4(gl1[d]);
      if (tig == 0) { sm.red[wp][wh][g][d] = gl0[d]; sm.red[wp][wh][g + 8][d] = gl1[d]; }
    }
    bar_wp(wp);
    if (wh == 0 && tig == 0) {
      float o0[PND2], o1[PND2];
#pragma unroll
      for (int d = 0; d < PND2; ++d) {
        o0[d] = sm.red[wp][0][g][d] + sm.red[wp][1][g][d];
        o1[d] = sm.red[wp][0][g + 8][d] + sm.red[wp][1][g + 8][d];
      }
      if (v0) {
        *reinterpret_cast<float4*>(p.g_l0 + (size_t)r0 * PND2 + 0) = make_float4(o0[0], o0[1], o0[2], o0[3]);
        *reinterpret_cast<float4*>(p.g_l0 + (size_t)r0 * PND2 + 4) = make_float4(o0[4], o0[5], o0[6], o0[7]);
      }
      if (v1) {
        *reinterpret_cast<float4*>(p.g_l0 + (size_t)r1 * PND2 + 0) = make_float4(o1[0], o1[1], o1[2], o1[3]);
        *reinterpret_cast<float4*>(p.g_l0 + (size_t)r1 * PND2 + 4) = make_float4(o1[4], o1[5], o1[6], o1[7]);
      }
    }
    bar_wp(wp);
  }
}

#if VF == 256
static ffi::Error FusedPostFwdV2_256Impl(
    cudaStream_t stream, F32 x1, F32 ev1, F16Buf W_hi, F16Buf W_lo, F32 b1, F32 b2, F32 Wex, F32 bex,
    S32 mdeg, F32 cdeg, S32 elem, F32 x0_tab,
    RF32 y_x, RF32 y_ev, RF32 z1_out, RF32 eu_out, RF32 l0_out, RF32 ir_out,
    int64_t skip_wxs, int64_t fuse_xin, double res_lam, double x0_lam,
    double ev_cap_pre, double ev_cap_post, double ev_cap_w) {
  PostV2Params p{x1.typed_data(), ev1.typed_data(), nullptr, nullptr,
                 nullptr, nullptr, nullptr,
                 W_hi.typed_data(), W_lo.typed_data(),
                 b1.typed_data(), b2.typed_data(), Wex.typed_data(), bex.typed_data(),
                 mdeg.typed_data(), cdeg.typed_data(), elem.typed_data(), x0_tab.typed_data(),
                 y_x->typed_data(), y_ev->typed_data(), nullptr,
                 z1_out->typed_data(), eu_out->typed_data(),
                 l0_out->typed_data(), ir_out->typed_data(),
                 (int)x1.dimensions()[0], (float)res_lam, (float)x0_lam,
                 (float)ev_cap_pre, (float)ev_cap_post, (float)ev_cap_w};
  if (p.n <= 0) return ffi::Error::Success();
  const int nsm = num_sms();
  constexpr size_t smem_p = sizeof(PostFwdV2_256PanelSmem);
  if (p.n > 2048 && (size_t)max_smem_optin() >= smem_p) {
    const int grid = min(2 * nsm, (p.n + 63) / 64);
    if (skip_wxs) fused_post_fwd_v2_f256_panel<true, false><<<grid, 256, smem_p, stream>>>(p);
    else if (fuse_xin) fused_post_fwd_v2_f256_panel<false, true><<<grid, 256, smem_p, stream>>>(p);
    else fused_post_fwd_v2_f256_panel<false, false><<<grid, 256, smem_p, stream>>>(p);
    return launch_status();
  }
  if (p.n <= 2048) {
    constexpr size_t smem = sizeof(PostFwdV2_256SmemT<1>);
    const int grid = min(4 * nsm, (p.n + 15) / 16);
    if (skip_wxs) fused_post_fwd_v2_f256<true, false, 1><<<grid, 64, smem, stream>>>(p);
    else if (fuse_xin) fused_post_fwd_v2_f256<false, true, 1><<<grid, 64, smem, stream>>>(p);
    else fused_post_fwd_v2_f256<false, false, 1><<<grid, 64, smem, stream>>>(p);
  } else {
    constexpr size_t smem = sizeof(PostFwdV2_256SmemT<2>);
    const int grid = min(2 * nsm, (p.n + 31) / 32);
    if (skip_wxs) fused_post_fwd_v2_f256<true, false, 2><<<grid, 128, smem, stream>>>(p);
    else if (fuse_xin) fused_post_fwd_v2_f256<false, true, 2><<<grid, 128, smem, stream>>>(p);
    else fused_post_fwd_v2_f256<false, false, 2><<<grid, 128, smem, stream>>>(p);
  }
  return launch_status();
}

static ffi::Error FusedPostBwdV2_256Impl(
    cudaStream_t stream, F32 x1, F32 ev1, F32 gx_out, F32 gev_out, F32 z1_in, F32 eu_in, F32 ir_in,
    F16Buf W_hi, F16Buf W_lo, F32 Wex, S32 mdeg, F32 cdeg,
    RF32 y_x, RF32 y_ev, int64_t skip_wxs, double res_scale,
    double ev_cap_pre, double ev_cap_post, double ev_cap_w) {
  PostV2Params p{x1.typed_data(), ev1.typed_data(), gx_out.typed_data(), gev_out.typed_data(),
                 z1_in.typed_data(), eu_in.typed_data(), ir_in.typed_data(),
                 W_hi.typed_data(), W_lo.typed_data(),
                 nullptr, nullptr, Wex.typed_data(), nullptr,
                 mdeg.typed_data(), cdeg.typed_data(), nullptr, nullptr,
                 y_x->typed_data(), y_ev->typed_data(), nullptr, nullptr, nullptr, nullptr, nullptr,
                 (int)x1.dimensions()[0], (float)res_scale, 0.f,
                 (float)ev_cap_pre, (float)ev_cap_post, (float)ev_cap_w};
  if (p.n <= 0) return ffi::Error::Success();
  const int nsm = num_sms();
  constexpr size_t smem_p = sizeof(PostBwdV2_256PanelSmem);
  if (p.n > 2048 && (size_t)max_smem_optin() >= smem_p) {
    const int grid = min(2 * nsm, (p.n + 63) / 64);
    if (skip_wxs) fused_post_bwd_v2_f256_panel<true, false><<<grid, 256, smem_p, stream>>>(p);
    else fused_post_bwd_v2_f256_panel<false, false><<<grid, 256, smem_p, stream>>>(p);
    return launch_status();
  }
  if (p.n <= 2048) {
    constexpr size_t smem = sizeof(PostBwdV2_256SmemT<1>);
    const int grid = min(4 * nsm, (p.n + 15) / 16);
    if (skip_wxs) fused_post_bwd_v2_f256<true, false, 1><<<grid, 64, smem, stream>>>(p);
    else fused_post_bwd_v2_f256<false, false, 1><<<grid, 64, smem, stream>>>(p);
  } else {
    constexpr size_t smem = sizeof(PostBwdV2_256SmemT<2>);
    const int grid = min(2 * nsm, (p.n + 31) / 32);
    if (skip_wxs) fused_post_bwd_v2_f256<true, false, 2><<<grid, 128, smem, stream>>>(p);
    else fused_post_bwd_v2_f256<false, false, 2><<<grid, 128, smem, stream>>>(p);
  }
  return launch_status();
}

static ffi::Error FusedPostBwdV2_256G16Impl(
    cudaStream_t stream, F32 x1, F32 ev1, F32 gx_out, F32 gev_out, F32 z1_in, F32 eu_in, F32 ir_in,
    F16Buf W_hi, F16Buf W_lo, F32 Wex, S32 mdeg, F32 cdeg,
    RF32 y_x, ffi::ResultBuffer<ffi::F16> y_x16, RF32 y_ev, int64_t skip_wxs, double res_scale,
    double ev_cap_pre, double ev_cap_post, double ev_cap_w) {
  PostV2Params p{x1.typed_data(), ev1.typed_data(), gx_out.typed_data(), gev_out.typed_data(),
                 z1_in.typed_data(), eu_in.typed_data(), ir_in.typed_data(),
                 W_hi.typed_data(), W_lo.typed_data(),
                 nullptr, nullptr, Wex.typed_data(), nullptr,
                 mdeg.typed_data(), cdeg.typed_data(), nullptr, nullptr,
                 y_x->typed_data(), y_ev->typed_data(), reinterpret_cast<__half*>(y_x16->typed_data()),
                 nullptr, nullptr, nullptr, nullptr,
                 (int)x1.dimensions()[0], (float)res_scale, 0.f,
                 (float)ev_cap_pre, (float)ev_cap_post, (float)ev_cap_w};
  if (p.n <= 0) return ffi::Error::Success();
  const int nsm = num_sms();
  constexpr size_t smem_p = sizeof(PostBwdV2_256PanelSmem);
  if (p.n > 2048 && (size_t)max_smem_optin() >= smem_p) {
    const int grid = min(2 * nsm, (p.n + 63) / 64);
    if (skip_wxs) fused_post_bwd_v2_f256_panel<true, true><<<grid, 256, smem_p, stream>>>(p);
    else fused_post_bwd_v2_f256_panel<false, true><<<grid, 256, smem_p, stream>>>(p);
    return launch_status();
  }
  if (p.n <= 2048) {
    constexpr size_t smem = sizeof(PostBwdV2_256SmemT<1>);
    const int grid = min(4 * nsm, (p.n + 15) / 16);
    if (skip_wxs) fused_post_bwd_v2_f256<true, true, 1><<<grid, 64, smem, stream>>>(p);
    else fused_post_bwd_v2_f256<false, true, 1><<<grid, 64, smem, stream>>>(p);
  } else {
    constexpr size_t smem = sizeof(PostBwdV2_256SmemT<2>);
    const int grid = min(2 * nsm, (p.n + 31) / 32);
    if (skip_wxs) fused_post_bwd_v2_f256<true, true, 2><<<grid, 128, smem, stream>>>(p);
    else fused_post_bwd_v2_f256<false, true, 2><<<grid, 128, smem, stream>>>(p);
  }
  return launch_status();
}

static ffi::Error FusedHeadsFwdV2_256Impl(
    cudaStream_t stream, F32 x_mlp, F32 l0, S32 z, F16Buf W_hi, F16Buf W_lo,
    F32 We_l0, F32 b1, F32 w2, F32 e_sc, F32 e_off, F32 q_sh, F32 a_sh, F32 c_sh,
    RF32 e_loc, RF32 raw_q, RF32 a0, RF32 c6, RF32 h_pre, RF32 s_ac) {
  HeadsFwdParams p{x_mlp.typed_data(), l0.typed_data(), z.typed_data(),
                   W_hi.typed_data(), W_lo.typed_data(),
                   We_l0.typed_data(), b1.typed_data(), w2.typed_data(),
                   e_sc.typed_data(), e_off.typed_data(), q_sh.typed_data(), a_sh.typed_data(), c_sh.typed_data(),
                   e_loc->typed_data(), raw_q->typed_data(), a0->typed_data(), c6->typed_data(),
                   h_pre->typed_data(), s_ac->typed_data(), (int)x_mlp.dimensions()[0]};
  if (p.n <= 0) return ffi::Error::Success();
  constexpr size_t smem = sizeof(HeadsFwd256V2SmemT<2>);
  const int grid = min(4 * num_sms(), (p.n + 31) / 32);
  fused_heads_fwd_v2_f256<2><<<grid, 64, smem, stream>>>(p);
  return launch_status();
}

static ffi::Error FusedHeadsBwdV2_256Impl(
    cudaStream_t stream, F32 h_pre, F32 s_ac, S32 z, F32 g_e, F32 g_q, F32 g_a0, F32 g_c6,
    F16Buf W_hi, F16Buf W_lo, F32 We_l0, F32 w2, F32 e_sc,
    RF32 gx_mlp, RF32 g_l0, int64_t do_disp) {
  HeadsBwdParams p{h_pre.typed_data(), s_ac.typed_data(), z.typed_data(),
                   g_e.typed_data(), g_q.typed_data(), g_a0.typed_data(), g_c6.typed_data(),
                   W_hi.typed_data(), W_lo.typed_data(),
                   We_l0.typed_data(), w2.typed_data(), e_sc.typed_data(),
                   gx_mlp->typed_data(), g_l0->typed_data(), (int)h_pre.dimensions()[0], (int)do_disp};
  if (p.n <= 0) return ffi::Error::Success();
  const int nsm = num_sms();
  if (p.n <= 4096) {
    constexpr size_t smem = sizeof(HeadsBwd256V2SmemT<1>);
    const int grid = min(4 * nsm, (p.n + 15) / 16);
    fused_heads_bwd_v2_f256<1><<<grid, 64, smem, stream>>>(p);
  } else {
    constexpr size_t smem = sizeof(HeadsBwd256V2SmemT<2>);
    const int grid = min(2 * nsm, (p.n + 31) / 32);
    fused_heads_bwd_v2_f256<2><<<grid, 128, smem, stream>>>(p);
  }
  return launch_status();
}
#endif



// ===================================================================================== //
// 1c. FusedHeadsFwd256 & FusedHeadsBwd256 (F=256, H=384, 3 chunks of 128 cols, FP16x3)
// ===================================================================================== //
constexpr int H_ZLEN = 128;
constexpr int H_NW_F128 = 8;
constexpr int H_BT_F128 = H_NW_F128 * 16;   // 128 rows/CTA
constexpr int H_NW_B128 = 6;
constexpr int H_BT_B128 = H_NW_B128 * 16;   // 96 rows/CTA
constexpr int H_NW_F256 = 8;
constexpr int H_BT_F256 = H_NW_F256 * 16;   // 128 rows/CTA
constexpr int H_WP_B256 = 4;
constexpr int H_NW_B256 = H_WP_B256 * 2;    // 8 warps = 4 warp-pairs = 64 rows/CTA
constexpr int H_BT_B256 = H_WP_B256 * 16;

struct Acc8 {
  float4 v0, v1, v2, v3, v4, v5, v6, v7;
};

template <typename Fn>
__device__ __forceinline__ void for_acc8(Acc8& c, Fn&& fn) {
  fn(0, c.v0); fn(1, c.v1); fn(2, c.v2); fn(3, c.v3);
  fn(4, c.v4); fn(5, c.v5); fn(6, c.v6); fn(7, c.v7);
}

template <typename Fn>
__device__ __forceinline__ void for_acc8_pair(Acc8& c, Fn&& fn) {
  fn(0, c.v0, c.v1); fn(2, c.v2, c.v3); fn(4, c.v4, c.v5); fn(6, c.v6, c.v7);
}

__device__ __forceinline__ void load_x_wb256_half(
    WarpBuf256& wb, const float* r0, const float* r1, bool v0, bool v1, int g, int tig, int col_off) {
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    const int col = col_off + nt * 8 + 2 * tig;
    const float2 f0 = ldg_f2(r0 + nt * 8, v0), f1 = ldg_f2(r1 + nt * 8, v1);
    uint32_t h0, l0, h1, l1;
    split_f16x2(f0.x, f0.y, h0, l0);
    split_f16x2(f1.x, f1.y, h1, l1);
    *reinterpret_cast<uint32_t*>(&wb.hi[g][col]) = h0;
    *reinterpret_cast<uint32_t*>(&wb.lo[g][col]) = l0;
    *reinterpret_cast<uint32_t*>(&wb.hi[g + 8][col]) = h1;
    *reinterpret_cast<uint32_t*>(&wb.lo[g + 8][col]) = l1;
  }
}

__device__ __forceinline__ void mm_wb_256x128(
    Acc16& out, const WarpBuf256& wb, const __half W_hi[PF][PSTR2],
    const __half* __restrict__ W_lo_ptr, int lane) {
  for_acc16(out, [&](int, float4& v) { v = make_float4(0.f, 0.f, 0.f, 0.f); });
  const uint4* wlo_base = reinterpret_cast<const uint4*>(W_lo_ptr) + lane;
  auto run_half = [&](int h_off, float4& o0, float4& o1, float4& o2, float4& o3,
                      float4& o4, float4& o5, float4& o6, float4& o7) {
    float4 c0 = make_float4(0.f, 0.f, 0.f, 0.f), c1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 c2 = make_float4(0.f, 0.f, 0.f, 0.f), c3 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 c4 = make_float4(0.f, 0.f, 0.f, 0.f), c5 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 c6 = make_float4(0.f, 0.f, 0.f, 0.f), c7 = make_float4(0.f, 0.f, 0.f, 0.f);
    const int j0 = h_off >> 1;
#pragma unroll 1
    for (int kt = 0; kt < PKT2; ++kt) {
      uint32_t ahi[4], alo[4];
      ldm_a4_f16(ahi, &wb.hi[0][kt * 16], PSTR2, lane);
      ldm_a4_f16(alo, &wb.lo[0][kt * 16], PSTR2, lane);
      const uint4* wlo_kt = wlo_base + kt * (8 * 32) + j0 * 32;
      uint4 bl_cur = __ldg(wlo_kt);
      auto sp = [&](int jj, float4& oa, float4& ob, float4& ca, float4& cb) {
        const int nt2 = h_off + jj * 2;
        const uint4 bl_nxt = (jj + 1 < 4) ? __ldg(wlo_kt + (jj + 1) * 32) : bl_cur;
        uint32_t bhi[4];
        ldm_b4_f16(bhi, &W_hi[nt2 * 8][kt * 16], PSTR2, lane);
        mma_f16_4(oa, ahi, bhi[0], bhi[1]);     mma_f16_4(ob, ahi, bhi[2], bhi[3]);
        mma_f16_4(ca, alo, bhi[0], bhi[1]);     mma_f16_4(cb, alo, bhi[2], bhi[3]);
        mma_f16_4(ca, ahi, bl_cur.x, bl_cur.y); mma_f16_4(cb, ahi, bl_cur.z, bl_cur.w);
        bl_cur = bl_nxt;
      };
      sp(0, o0, o1, c0, c1); sp(1, o2, o3, c2, c3);
      sp(2, o4, o5, c4, c5); sp(3, o6, o7, c6, c7);
    }
    auto fold = [](float4& o, const float4& c) {
      o.x = fmaf(c.x, INV_LO_SCALE, o.x); o.y = fmaf(c.y, INV_LO_SCALE, o.y);
      o.z = fmaf(c.z, INV_LO_SCALE, o.z); o.w = fmaf(c.w, INV_LO_SCALE, o.w);
    };
    fold(o0, c0); fold(o1, c1); fold(o2, c2); fold(o3, c3);
    fold(o4, c4); fold(o5, c5); fold(o6, c6); fold(o7, c7);
  };
  run_half(0, out.v0, out.v1, out.v2, out.v3, out.v4, out.v5, out.v6, out.v7);
  run_half(8, out.v8, out.v9, out.v10, out.v11, out.v12, out.v13, out.v14, out.v15);
}

__device__ __forceinline__ void mm_wb_256x64(
    Acc8& out, const WarpBuf256& wb, const __half W_hi[PF][PSTR2],
    const __half* __restrict__ W_lo_ptr, int wh, int lane) {
  const int n_off = wh * 64;
  for_acc8(out, [&](int, float4& v) { v = make_float4(0.f, 0.f, 0.f, 0.f); });
  Acc8 clo;
  for_acc8(clo, [&](int, float4& v) { v = make_float4(0.f, 0.f, 0.f, 0.f); });
  const uint4* wlo_base = reinterpret_cast<const uint4*>(W_lo_ptr) + (wh * 4) * 32 + lane;
#pragma unroll 1
  for (int kt = 0; kt < PKT2; ++kt) {
    uint32_t ahi[4], alo[4];
    ldm_a4_f16(ahi, &wb.hi[0][kt * 16], PSTR2, lane);
    ldm_a4_f16(alo, &wb.lo[0][kt * 16], PSTR2, lane);
    const uint4* wlo_kt = wlo_base + kt * (8 * 32);
    uint4 bl_cur = __ldg(wlo_kt);
    auto sp = [&](int jj, float4& oa, float4& ob, float4& ca, float4& cb) {
      const int nt2 = jj * 2;
      const uint4 bl_nxt = (jj + 1 < 4) ? __ldg(wlo_kt + (jj + 1) * 32) : bl_cur;
      uint32_t bhi[4];
      ldm_b4_f16(bhi, &W_hi[n_off + nt2 * 8][kt * 16], PSTR2, lane);
      mma_f16_4(oa, ahi, bhi[0], bhi[1]);     mma_f16_4(ob, ahi, bhi[2], bhi[3]);
      mma_f16_4(ca, alo, bhi[0], bhi[1]);     mma_f16_4(cb, alo, bhi[2], bhi[3]);
      mma_f16_4(ca, ahi, bl_cur.x, bl_cur.y); mma_f16_4(cb, ahi, bl_cur.z, bl_cur.w);
      bl_cur = bl_nxt;
    };
    sp(0, out.v0, out.v1, clo.v0, clo.v1);
    sp(1, out.v2, out.v3, clo.v2, clo.v3);
    sp(2, out.v4, out.v5, clo.v4, clo.v5);
    sp(3, out.v6, out.v7, clo.v6, clo.v7);
  }
  auto fold = [](float4& o, const float4& c) {
    o.x = fmaf(c.x, INV_LO_SCALE, o.x); o.y = fmaf(c.y, INV_LO_SCALE, o.y);
    o.z = fmaf(c.z, INV_LO_SCALE, o.z); o.w = fmaf(c.w, INV_LO_SCALE, o.w);
  };
  fold(out.v0, clo.v0); fold(out.v1, clo.v1); fold(out.v2, clo.v2); fold(out.v3, clo.v3);
  fold(out.v4, clo.v4); fold(out.v5, clo.v5); fold(out.v6, clo.v6); fold(out.v7, clo.v7);
}

__device__ __forceinline__ void mm_wb_128x128_trans_f256(
    Acc16& out, const WarpBuf128& wb, const __half W_hi[PF][PSTR2],
    const __half* __restrict__ W_lo_bwd, int wh, int lane) {
  const int col_off = wh * 128;
  for_acc16(out, [&](int, float4& v) { v = make_float4(0.f, 0.f, 0.f, 0.f); });
  const uint4* wlo_base = reinterpret_cast<const uint4*>(W_lo_bwd) + (wh * 8) * 32 + lane;
  auto run_half = [&](int h_off, float4& o0, float4& o1, float4& o2, float4& o3,
                      float4& o4, float4& o5, float4& o6, float4& o7) {
    float4 c0 = make_float4(0.f, 0.f, 0.f, 0.f), c1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 c2 = make_float4(0.f, 0.f, 0.f, 0.f), c3 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 c4 = make_float4(0.f, 0.f, 0.f, 0.f), c5 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 c6 = make_float4(0.f, 0.f, 0.f, 0.f), c7 = make_float4(0.f, 0.f, 0.f, 0.f);
    const int j0 = h_off >> 1;
#pragma unroll 1
    for (int kt = 0; kt < PKT; ++kt) {
      uint32_t ahi[4], alo[4];
      ldm_a4_f16(ahi, &wb.hi[0][kt * 16], PSTR, lane);
      ldm_a4_f16(alo, &wb.lo[0][kt * 16], PSTR, lane);
      const uint4* wlo_kt = wlo_base + kt * (16 * 32) + j0 * 32;
      uint4 bl_cur = __ldg(wlo_kt);
      auto sp = [&](int jj, float4& oa, float4& ob, float4& ca, float4& cb) {
        const int nt2 = h_off + jj * 2;
        const uint4 bl_nxt = (jj + 1 < 4) ? __ldg(wlo_kt + (jj + 1) * 32) : bl_cur;
        uint32_t bhi[4];
        ldm_b4_f16_trans(bhi, &W_hi[kt * 16][col_off + nt2 * 8], PSTR2, lane);
        mma_f16_4(oa, ahi, bhi[0], bhi[1]);     mma_f16_4(ob, ahi, bhi[2], bhi[3]);
        mma_f16_4(ca, alo, bhi[0], bhi[1]);     mma_f16_4(cb, alo, bhi[2], bhi[3]);
        mma_f16_4(ca, ahi, bl_cur.x, bl_cur.y); mma_f16_4(cb, ahi, bl_cur.z, bl_cur.w);
        bl_cur = bl_nxt;
      };
      sp(0, o0, o1, c0, c1); sp(1, o2, o3, c2, c3);
      sp(2, o4, o5, c4, c5); sp(3, o6, o7, c6, c7);
    }
    auto fold = [](float4& o, const float4& c) {
      o.x = fmaf(c.x, INV_LO_SCALE, o.x); o.y = fmaf(c.y, INV_LO_SCALE, o.y);
      o.z = fmaf(c.z, INV_LO_SCALE, o.z); o.w = fmaf(c.w, INV_LO_SCALE, o.w);
    };
    fold(o0, c0); fold(o1, c1); fold(o2, c2); fold(o3, c3);
    fold(o4, c4); fold(o5, c5); fold(o6, c6); fold(o7, c7);
  };
  run_half(0, out.v0, out.v1, out.v2, out.v3, out.v4, out.v5, out.v6, out.v7);
  run_half(8, out.v8, out.v9, out.v10, out.v11, out.v12, out.v13, out.v14, out.v15);
}

__device__ __forceinline__ int clamp_z(int zv) { return (zv >= 0 && zv < H_ZLEN) ? zv : 0; }

__device__ __forceinline__ void load_x_wb128(
    WarpBuf128& wb, const float* r0, const float* r1, bool v0, bool v1, int g, int tig) {
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    const int col = nt * 8 + 2 * tig;
    const float2 f0 = ldg_f2(r0 + nt * 8, v0), f1 = ldg_f2(r1 + nt * 8, v1);
    uint32_t h0, l0, h1, l1;
    split_f16x2(f0.x, f0.y, h0, l0);
    split_f16x2(f1.x, f1.y, h1, l1);
    *reinterpret_cast<uint32_t*>(&wb.hi[g][col]) = h0;
    *reinterpret_cast<uint32_t*>(&wb.lo[g][col]) = l0;
    *reinterpret_cast<uint32_t*>(&wb.hi[g + 8][col]) = h1;
    *reinterpret_cast<uint32_t*>(&wb.lo[g + 8][col]) = l1;
  }
  __syncwarp();
}

// ---- Standalone F=128 FusedHeadsFwd & FusedHeadsBwd (multi-GPU / direct heads) --------
struct Heads128FwdSmem {
  __half W_hi[3][PF][PSTR];
  WarpBuf128 wb[H_NW_F128];
  float b1[384], w2[384], b2[4], ztab[5][H_ZLEN];
};

struct Heads128BwdSmem {
  __half W_hi[3][PF][PSTR];
  WarpBuf128 wb_x[H_NW_B128];
  WarpBuf128 wb_gh[H_NW_B128];
  float b1[384], w2[384], b2[4], ztab[5][H_ZLEN];
};

template <int NTH, typename SmT>
__device__ __forceinline__ void load_heads128_once(
    SmT& sm, const __half* __restrict__ W_hi, const float* __restrict__ b1,
    const float* __restrict__ w2, const float* __restrict__ b2, const float* __restrict__ ztab, int tid) {
  for (int i = tid; i < 3 * PF * (PF >> 3); i += NTH) {
    const int c = i >> 11, rem = i & 2047, r = rem >> 4, c8 = (rem & 15) << 3;
    *reinterpret_cast<uint4*>(&sm.W_hi[c][r][c8]) =
        *reinterpret_cast<const uint4*>(W_hi + ((size_t)c * PF + r) * PF + c8);
  }
  for (int i = tid; i < 384; i += NTH) { sm.b1[i] = b1[i]; sm.w2[i] = w2[i]; }
  if (tid < 4) sm.b2[tid] = b2[tid];
  for (int i = tid; i < 5 * H_ZLEN; i += NTH) sm.ztab[i / H_ZLEN][i % H_ZLEN] = ztab[i];
  __syncthreads();
}

#if VF == 128
__global__ void __launch_bounds__(H_NW_F128 * 32, 1) heads128_fwd(
    const float* __restrict__ x, const int* __restrict__ z,
    const __half* __restrict__ W_hi, const __half* __restrict__ W_lo_fwd,
    const float* __restrict__ b1, const float* __restrict__ w2, const float* __restrict__ b2,
    const float* __restrict__ ztab,
    float* __restrict__ e_out, float* __restrict__ q_out, float* __restrict__ a0_out, float* __restrict__ c6_out,
    int n) {
  extern __shared__ uint8_t raw[];
  auto& sm = *reinterpret_cast<Heads128FwdSmem*>(raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  load_heads128_once<H_NW_F128 * 32>(sm, W_hi, b1, w2, b2, ztab, tid);

  const int total_tiles = (n + H_BT_F128 - 1) / H_BT_F128;
  WarpBuf128& wb = sm.wb[warp];
  for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const int base_row = tile * H_BT_F128 + warp * 16, r0 = base_row + g, r1 = r0 + 8;
    const bool v0 = r0 < n, v1 = r1 < n;
    load_x_wb128(wb, x + (size_t)r0 * PF + 2 * tig, x + (size_t)r1 * PF + 2 * tig, v0, v1, g, tig);
    const int z0 = v0 ? clamp_z(z[r0]) : 0, z1v = v1 ? clamp_z(z[r1]) : 0;

    Acc16 c;
    mm_wb_f128<true, false>(c, wb, sm.W_hi[0], W_lo_fwd + 0 * PF * PF, lane);
    float s0 = 0.f, s1 = 0.f;
    for_acc16(c, [&](int nt, const float4& v) {
      const int col = nt * 8 + 2 * tig;
      const float2 b = *reinterpret_cast<const float2*>(&sm.b1[col]);
      const float2 w = *reinterpret_cast<const float2*>(&sm.w2[col]);
      s0 = fmaf(silu_f(v.x + b.x), w.x, fmaf(silu_f(v.y + b.y), w.y, s0));
      s1 = fmaf(silu_f(v.z + b.x), w.x, fmaf(silu_f(v.w + b.y), w.y, s1));
    });
    s0 = sum4(s0); s1 = sum4(s1);
    if (tig == 0) {
      if (v0) e_out[r0] = fmaf(s0 + sm.b2[0], sm.ztab[0][z0], sm.ztab[1][z0]);
      if (v1) e_out[r1] = fmaf(s1 + sm.b2[0], sm.ztab[0][z1v], sm.ztab[1][z1v]);
    }

    mm_wb_f128<true, false>(c, wb, sm.W_hi[1], W_lo_fwd + 1 * PF * PF, lane);
    s0 = 0.f; s1 = 0.f;
    for_acc16(c, [&](int nt, const float4& v) {
      const int col = 128 + nt * 8 + 2 * tig;
      const float2 b = *reinterpret_cast<const float2*>(&sm.b1[col]);
      const float2 w = *reinterpret_cast<const float2*>(&sm.w2[col]);
      s0 = fmaf(silu_f(v.x + b.x), w.x, fmaf(silu_f(v.y + b.y), w.y, s0));
      s1 = fmaf(silu_f(v.z + b.x), w.x, fmaf(silu_f(v.w + b.y), w.y, s1));
    });
    s0 = sum4(s0); s1 = sum4(s1);
    if (tig == 0) {
      if (v0) q_out[r0] = s0 + sm.b2[1] + sm.ztab[2][z0];
      if (v1) q_out[r1] = s1 + sm.b2[1] + sm.ztab[2][z1v];
    }

    mm_wb_f128<true, false>(c, wb, sm.W_hi[2], W_lo_fwd + 2 * PF * PF, lane);
    float sa0 = 0.f, sa1 = 0.f, sc0 = 0.f, sc1 = 0.f;
    for_acc16(c, [&](int nt, const float4& v) {
      const int col = 256 + nt * 8 + 2 * tig;
      const float2 b = *reinterpret_cast<const float2*>(&sm.b1[col]);
      const float2 w = *reinterpret_cast<const float2*>(&sm.w2[col]);
      const float t0 = fmaf(silu_f(v.x + b.x), w.x, silu_f(v.y + b.y) * w.y);
      const float t1 = fmaf(silu_f(v.z + b.x), w.x, silu_f(v.w + b.y) * w.y);
      if (nt < 8) { sa0 += t0; sa1 += t1; } else { sc0 += t0; sc1 += t1; }
    });
    sa0 = sum4(sa0); sa1 = sum4(sa1); sc0 = sum4(sc0); sc1 = sum4(sc1);
    if (tig == 0) {
      if (v0) {
        a0_out[r0] = fabsf(sa0 + sm.b2[2] + sm.ztab[3][z0]);
        c6_out[r0] = fabsf(sc0 + sm.b2[3] + sm.ztab[4][z0]);
      }
      if (v1) {
        a0_out[r1] = fabsf(sa1 + sm.b2[2] + sm.ztab[3][z1v]);
        c6_out[r1] = fabsf(sc1 + sm.b2[3] + sm.ztab[4][z1v]);
      }
    }
  }
}

__global__ void __launch_bounds__(H_NW_B128 * 32, 1) heads128_bwd(
    const float* __restrict__ x, const int* __restrict__ z,
    const float* __restrict__ ge, const float* __restrict__ gq,
    const float* __restrict__ ga, const float* __restrict__ gc,
    const __half* __restrict__ W_hi, const __half* __restrict__ W_lo,
    const float* __restrict__ b1, const float* __restrict__ w2, const float* __restrict__ b2,
    const float* __restrict__ ztab, float* __restrict__ gx_out, int n) {
  extern __shared__ uint8_t raw[];
  auto& sm = *reinterpret_cast<Heads128BwdSmem*>(raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  load_heads128_once<H_NW_B128 * 32>(sm, W_hi, b1, w2, b2, ztab, tid);

  const __half* W_lo_fwd = W_lo;
  const __half* W_lo_bwd = W_lo + 3 * PF * PF;
  const int total_tiles = (n + H_BT_B128 - 1) / H_BT_B128;
  WarpBuf128& wb_x = sm.wb_x[warp];
  WarpBuf128& wb_gh = sm.wb_gh[warp];
  for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const int base_row = tile * H_BT_B128 + warp * 16, r0 = base_row + g, r1 = r0 + 8;
    const bool v0 = r0 < n, v1 = r1 < n;
    load_x_wb128(wb_x, x + (size_t)r0 * PF + 2 * tig, x + (size_t)r1 * PF + 2 * tig, v0, v1, g, tig);
    const int z0 = v0 ? clamp_z(z[r0]) : 0, z1v = v1 ? clamp_z(z[r1]) : 0;

    float *dst0 = gx_out + (size_t)r0 * PF + 2 * tig;
    float *dst1 = gx_out + (size_t)r1 * PF + 2 * tig;
    Acc16 tmp;
    const float se0 = v0 ? ge[r0] * sm.ztab[0][z0] : 0.f;
    const float se1 = v1 ? ge[r1] * sm.ztab[0][z1v] : 0.f;
    mm_wb_f128<true, false>(tmp, wb_x, sm.W_hi[0], W_lo_fwd + 0 * PF * PF, lane);
    for_acc16(tmp, [&](int nt, float4& v) {
      const int col = nt * 8 + 2 * tig;
      const float2 b = *reinterpret_cast<const float2*>(&sm.b1[col]);
      const float2 w = *reinterpret_cast<const float2*>(&sm.w2[col]);
      v = make_float4(dsilu_f(v.x + b.x) * w.x, dsilu_f(v.y + b.y) * w.y,
                      dsilu_f(v.z + b.x) * w.x, dsilu_f(v.w + b.y) * w.y);
    });
    store_acc_wb<true>(wb_gh, g, tig, tmp);
    mm_wb_f128<true, true>(tmp, wb_gh, sm.W_hi[0], W_lo_bwd + 0 * PF * PF, lane);
    for_acc16(tmp, [&](int, float4& v) {
      v = make_float4(v.x * se0, v.y * se0, v.z * se1, v.w * se1);
    });
    store_acc_f2(tmp, dst0, dst1, v0, v1);

    const float sq0 = v0 ? gq[r0] : 0.f;
    const float sq1 = v1 ? gq[r1] : 0.f;
    mm_wb_f128<true, false>(tmp, wb_x, sm.W_hi[1], W_lo_fwd + 1 * PF * PF, lane);
    for_acc16(tmp, [&](int nt, float4& v) {
      const int col = 128 + nt * 8 + 2 * tig;
      const float2 b = *reinterpret_cast<const float2*>(&sm.b1[col]);
      const float2 w = *reinterpret_cast<const float2*>(&sm.w2[col]);
      v = make_float4(dsilu_f(v.x + b.x) * w.x, dsilu_f(v.y + b.y) * w.y,
                      dsilu_f(v.z + b.x) * w.x, dsilu_f(v.w + b.y) * w.y);
    });
    store_acc_wb<true>(wb_gh, g, tig, tmp);
    mm_wb_f128<true, true>(tmp, wb_gh, sm.W_hi[1], W_lo_bwd + 1 * PF * PF, lane);
    for_acc16(tmp, [&](int nt, float4& v) {
      const float2 p0 = ldg_f2(dst0 + nt * 8, v0), p1 = ldg_f2(dst1 + nt * 8, v1);
      v = make_float4(fmaf(sq0, v.x, p0.x), fmaf(sq0, v.y, p0.y),
                      fmaf(sq1, v.z, p1.x), fmaf(sq1, v.w, p1.y));
    });
    store_acc_f2(tmp, dst0, dst1, v0, v1);

    mm_wb_f128<true, false>(tmp, wb_x, sm.W_hi[2], W_lo_fwd + 2 * PF * PF, lane);
    float ua0 = 0.f, ua1 = 0.f, uc0 = 0.f, uc1 = 0.f;
    for_acc16(tmp, [&](int nt, const float4& v) {
      const int col = 256 + nt * 8 + 2 * tig;
      const float2 b = *reinterpret_cast<const float2*>(&sm.b1[col]);
      const float2 w = *reinterpret_cast<const float2*>(&sm.w2[col]);
      const float t0 = fmaf(silu_f(v.x + b.x), w.x, silu_f(v.y + b.y) * w.y);
      const float t1 = fmaf(silu_f(v.z + b.x), w.x, silu_f(v.w + b.y) * w.y);
      if (nt < 8) { ua0 += t0; ua1 += t1; } else { uc0 += t0; uc1 += t1; }
    });
    ua0 = sum4(ua0) + sm.b2[2] + sm.ztab[3][z0];
    ua1 = sum4(ua1) + sm.b2[2] + sm.ztab[3][z1v];
    uc0 = sum4(uc0) + sm.b2[3] + sm.ztab[4][z0];
    uc1 = sum4(uc1) + sm.b2[3] + sm.ztab[4][z1v];
    const float sa0 = v0 ? ga[r0] * (ua0 < 0.f ? -1.f : 1.f) : 0.f;
    const float sa1 = v1 ? ga[r1] * (ua1 < 0.f ? -1.f : 1.f) : 0.f;
    const float sc0 = v0 ? gc[r0] * (uc0 < 0.f ? -1.f : 1.f) : 0.f;
    const float sc1 = v1 ? gc[r1] * (uc1 < 0.f ? -1.f : 1.f) : 0.f;
    const float sm0 = fmaxf(fabsf(sa0), fabsf(sc0));
    const float sm1 = fmaxf(fabsf(sa1), fabsf(sc1));
    const float inv0 = (sm0 > 0.f) ? __fdividef(1.f, sm0) : 0.f;
    const float inv1 = (sm1 > 0.f) ? __fdividef(1.f, sm1) : 0.f;
    const float na0 = sa0 * inv0, na1 = sa1 * inv1, nc0 = sc0 * inv0, nc1 = sc1 * inv1;
    for_acc16(tmp, [&](int nt, float4& v) {
      const int col = 256 + nt * 8 + 2 * tig;
      const float2 b = *reinterpret_cast<const float2*>(&sm.b1[col]);
      const float2 w = *reinterpret_cast<const float2*>(&sm.w2[col]);
      const float k0 = (nt < 8) ? na0 : nc0, k1 = (nt < 8) ? na1 : nc1;
      v = make_float4(k0 * dsilu_f(v.x + b.x) * w.x, k0 * dsilu_f(v.y + b.y) * w.y,
                      k1 * dsilu_f(v.z + b.x) * w.x, k1 * dsilu_f(v.w + b.y) * w.y);
    });
    store_acc_wb<true>(wb_gh, g, tig, tmp);
    mm_wb_f128<true, true>(tmp, wb_gh, sm.W_hi[2], W_lo_bwd + 2 * PF * PF, lane);
    for_acc16(tmp, [&](int nt, float4& v) {
      const float2 p0 = ldg_f2(dst0 + nt * 8, v0), p1 = ldg_f2(dst1 + nt * 8, v1);
      v = make_float4(fmaf(sm0, v.x, p0.x), fmaf(sm0, v.y, p0.y),
                      fmaf(sm1, v.z, p1.x), fmaf(sm1, v.w, p1.y));
    });
    store_acc_f2(tmp, dst0, dst1, v0, v1);
  }
}

static ffi::Error FusedHeadsFwd128Impl(
    cudaStream_t stream, F32 x, S32 z, F16Buf W_hi, F16Buf W_lo, F32 b1, F32 w2, F32 b2, F32 ztab,
    RF32 e_out, RF32 q_out, RF32 a0_out, RF32 c6_out) {
  const int n = (int)x.dimensions()[0];
  if (n <= 0) return ffi::Error::Success();
  const int grid = min(num_sms(), (n + H_BT_F128 - 1) / H_BT_F128);
  heads128_fwd<<<grid, H_NW_F128 * 32, sizeof(Heads128FwdSmem), stream>>>(
      x.typed_data(), z.typed_data(),
      reinterpret_cast<const __half*>(W_hi.typed_data()),
      reinterpret_cast<const __half*>(W_lo.typed_data()),
      b1.typed_data(), w2.typed_data(), b2.typed_data(), ztab.typed_data(),
      e_out->typed_data(), q_out->typed_data(), a0_out->typed_data(), c6_out->typed_data(), n);
  return launch_status();
}

static ffi::Error FusedHeadsBwd128Impl(
    cudaStream_t stream, F32 x, S32 z, F32 ge, F32 gq, F32 ga, F32 gc,
    F16Buf W_hi, F16Buf W_lo, F32 b1, F32 w2, F32 b2, F32 ztab, RF32 gx_out) {
  const int n = (int)x.dimensions()[0];
  if (n <= 0) return ffi::Error::Success();
  const int grid = min(num_sms(), (n + H_BT_B128 - 1) / H_BT_B128);
  heads128_bwd<<<grid, H_NW_B128 * 32, sizeof(Heads128BwdSmem), stream>>>(
      x.typed_data(), z.typed_data(), ge.typed_data(), gq.typed_data(), ga.typed_data(), gc.typed_data(),
      reinterpret_cast<const __half*>(W_hi.typed_data()),
      reinterpret_cast<const __half*>(W_lo.typed_data()),
      b1.typed_data(), w2.typed_data(), b2.typed_data(), ztab.typed_data(), gx_out->typed_data(), n);
  return launch_status();
}
#endif


// ---- F=256 FusedHeadsFwd & FusedHeadsBwd (3 chunks of 128 cols) -----------------------
struct Heads256FwdSmem {
  __half W_hi[PF][PSTR2];
  WarpBuf256 wb[H_NW_F256];
  float b1[PF], w2[PF], b2[4], ztab[5][H_ZLEN];
};

struct Heads256BwdSmem {
  __half W_hi[PF][PSTR2];
  WarpBuf256 wb_x[H_WP_B256];
  WarpBuf128 wb_gh[H_WP_B256];
  float sc_pair[H_WP_B256][2][16];
  float b1[PF], w2[PF], b2[4], ztab[5][H_ZLEN];
};

template <int NTH, typename SmT>
__device__ __forceinline__ void load_heads256_chunk(
    SmT& sm, const __half* __restrict__ W_hi_c, const float* __restrict__ b1_c,
    const float* __restrict__ w2_c, const float* __restrict__ b2, const float* __restrict__ ztab, int tid) {
  for (int i = tid; i < PF * (PF2 >> 3); i += NTH) {
    const int r = i >> 5, c8 = (i & 31) << 3;
    *reinterpret_cast<uint4*>(&sm.W_hi[r][c8]) = *reinterpret_cast<const uint4*>(W_hi_c + (size_t)r * PF2 + c8);
  }
  for (int i = tid; i < PF; i += NTH) { sm.b1[i] = b1_c[i]; sm.w2[i] = w2_c[i]; }
  if (tid < 4) sm.b2[tid] = b2[tid];
  for (int i = tid; i < 5 * H_ZLEN; i += NTH) sm.ztab[i / H_ZLEN][i % H_ZLEN] = ztab[i];
  __syncthreads();
}

#if VF == 256
__global__ void __launch_bounds__(H_NW_F256 * 32, 1) heads256_fwd(
    const float* __restrict__ x, const int* __restrict__ z,
    const __half* __restrict__ W_hi, const __half* __restrict__ W_lo_fwd,
    const float* __restrict__ b1, const float* __restrict__ w2, const float* __restrict__ b2,
    const float* __restrict__ ztab,
    float* __restrict__ e_out, float* __restrict__ q_out, float* __restrict__ a0_out, float* __restrict__ c6_out,
    int n) {
  extern __shared__ uint8_t raw[];
  auto& sm = *reinterpret_cast<Heads256FwdSmem*>(raw);
  const int chunk = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t c_off = (size_t)chunk * PF * PF2;
  load_heads256_chunk<H_NW_F256 * 32>(sm, W_hi + c_off, b1 + chunk * PF, w2 + chunk * PF, b2, ztab, tid);

  const int total_tiles = (n + H_BT_F256 - 1) / H_BT_F256;
  WarpBuf256& wb = sm.wb[warp];
  for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const int base_row = tile * H_BT_F256 + warp * 16, r0 = base_row + g, r1 = r0 + 8;
    const bool v0 = r0 < n, v1 = r1 < n;
    load_x_wb256_half(wb, x + (size_t)r0 * PF2 + 2 * tig, x + (size_t)r1 * PF2 + 2 * tig, v0, v1, g, tig, 0);
    load_x_wb256_half(wb, x + (size_t)r0 * PF2 + 128 + 2 * tig, x + (size_t)r1 * PF2 + 128 + 2 * tig, v0, v1, g, tig, 128);
    __syncwarp();
    const int z0 = v0 ? clamp_z(z[r0]) : 0, z1v = v1 ? clamp_z(z[r1]) : 0;

    Acc16 c;
    mm_wb_256x128(c, wb, sm.W_hi, W_lo_fwd + c_off, lane);
    if (chunk < 2) {
      float s0 = 0.f, s1 = 0.f;
      for_acc16(c, [&](int nt, const float4& v) {
        const int col = nt * 8 + 2 * tig;
        const float2 b = *reinterpret_cast<const float2*>(&sm.b1[col]);
        const float2 w = *reinterpret_cast<const float2*>(&sm.w2[col]);
        s0 = fmaf(silu_f(v.x + b.x), w.x, fmaf(silu_f(v.y + b.y), w.y, s0));
        s1 = fmaf(silu_f(v.z + b.x), w.x, fmaf(silu_f(v.w + b.y), w.y, s1));
      });
      s0 = sum4(s0); s1 = sum4(s1);
      if (tig == 0) {
        if (chunk == 0) {
          if (v0) e_out[r0] = fmaf(s0 + sm.b2[0], sm.ztab[0][z0], sm.ztab[1][z0]);
          if (v1) e_out[r1] = fmaf(s1 + sm.b2[0], sm.ztab[0][z1v], sm.ztab[1][z1v]);
        } else {
          if (v0) q_out[r0] = s0 + sm.b2[1] + sm.ztab[2][z0];
          if (v1) q_out[r1] = s1 + sm.b2[1] + sm.ztab[2][z1v];
        }
      }
    } else {
      float sa0 = 0.f, sa1 = 0.f, sc0 = 0.f, sc1 = 0.f;
      for_acc16(c, [&](int nt, const float4& v) {
        const int col = nt * 8 + 2 * tig;
        const float2 b = *reinterpret_cast<const float2*>(&sm.b1[col]);
        const float2 w = *reinterpret_cast<const float2*>(&sm.w2[col]);
        const float t0 = fmaf(silu_f(v.x + b.x), w.x, silu_f(v.y + b.y) * w.y);
        const float t1 = fmaf(silu_f(v.z + b.x), w.x, silu_f(v.w + b.y) * w.y);
        if (nt < 8) { sa0 += t0; sa1 += t1; } else { sc0 += t0; sc1 += t1; }
      });
      sa0 = sum4(sa0); sa1 = sum4(sa1); sc0 = sum4(sc0); sc1 = sum4(sc1);
      if (tig == 0) {
        if (v0) {
          a0_out[r0] = fabsf(sa0 + sm.b2[2] + sm.ztab[3][z0]);
          c6_out[r0] = fabsf(sc0 + sm.b2[3] + sm.ztab[4][z0]);
        }
        if (v1) {
          a0_out[r1] = fabsf(sa1 + sm.b2[2] + sm.ztab[3][z1v]);
          c6_out[r1] = fabsf(sc1 + sm.b2[3] + sm.ztab[4][z1v]);
        }
      }
    }
  }
}

template <int CHUNK>
__global__ void __launch_bounds__(H_NW_B256 * 32, 1) heads256_bwd_stage(
    const float* __restrict__ x, const int* __restrict__ z,
    const float* __restrict__ g0_ptr, const float* __restrict__ g1_ptr,
    const __half* __restrict__ W_hi_c, const __half* __restrict__ W_lo_fwd_c, const __half* __restrict__ W_lo_bwd_c,
    const float* __restrict__ b1_c, const float* __restrict__ w2_c, const float* __restrict__ b2,
    const float* __restrict__ ztab, float* __restrict__ gx_out, int n) {
  extern __shared__ uint8_t raw[];
  auto& sm = *reinterpret_cast<Heads256BwdSmem*>(raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wp = warp >> 1, wh = warp & 1, col_off = wh * 128, n_off = wh * 64;
  load_heads256_chunk<H_NW_B256 * 32>(sm, W_hi_c, b1_c, w2_c, b2, ztab, tid);

  const int total_tiles = (n + H_BT_B256 - 1) / H_BT_B256;
  WarpBuf256& wb_x = sm.wb_x[wp];
  WarpBuf128& wb_gh = sm.wb_gh[wp];
  for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const int base_row = tile * H_BT_B256 + wp * 16, r0 = base_row + g, r1 = r0 + 8;
    const bool v0 = r0 < n, v1 = r1 < n;
    load_x_wb256_half(wb_x, x + (size_t)r0 * PF2 + col_off + 2 * tig,
                      x + (size_t)r1 * PF2 + col_off + 2 * tig, v0, v1, g, tig, col_off);
    bar_wp(wp);
    const int z0 = v0 ? clamp_z(z[r0]) : 0, z1v = v1 ? clamp_z(z[r1]) : 0;

    Acc8 z1;
    mm_wb_256x64(z1, wb_x, sm.W_hi, W_lo_fwd_c, wh, lane);
    float s_row0, s_row1;
    if constexpr (CHUNK < 2) {
      s_row0 = v0 ? (CHUNK == 0 ? g0_ptr[r0] * sm.ztab[0][z0] : g0_ptr[r0]) : 0.f;
      s_row1 = v1 ? (CHUNK == 0 ? g0_ptr[r1] * sm.ztab[0][z1v] : g0_ptr[r1]) : 0.f;
      for_acc8(z1, [&](int nt, const float4& v) {
        const int col = n_off + nt * 8 + 2 * tig;
        const float2 b = *reinterpret_cast<const float2*>(&sm.b1[col]);
        const float2 w = *reinterpret_cast<const float2*>(&sm.w2[col]);
        uint32_t h0, l0, h1, l1;
        split_f16x2(dsilu_f(v.x + b.x) * w.x, dsilu_f(v.y + b.y) * w.y, h0, l0);
        split_f16x2(dsilu_f(v.z + b.x) * w.x, dsilu_f(v.w + b.y) * w.y, h1, l1);
        *reinterpret_cast<uint32_t*>(&wb_gh.hi[g][col]) = h0;
        *reinterpret_cast<uint32_t*>(&wb_gh.lo[g][col]) = l0;
        *reinterpret_cast<uint32_t*>(&wb_gh.hi[g + 8][col]) = h1;
        *reinterpret_cast<uint32_t*>(&wb_gh.lo[g + 8][col]) = l1;
      });
      bar_wp(wp);
    } else {
      float u0 = 0.f, u1 = 0.f;
      for_acc8(z1, [&](int nt, const float4& v) {
        const int col = n_off + nt * 8 + 2 * tig;
        const float2 b = *reinterpret_cast<const float2*>(&sm.b1[col]);
        const float2 w = *reinterpret_cast<const float2*>(&sm.w2[col]);
        u0 = fmaf(silu_f(v.x + b.x), w.x, fmaf(silu_f(v.y + b.y), w.y, u0));
        u1 = fmaf(silu_f(v.z + b.x), w.x, fmaf(silu_f(v.w + b.y), w.y, u1));
      });
      u0 = sum4(u0) + sm.b2[2 + wh] + sm.ztab[3 + wh][z0];
      u1 = sum4(u1) + sm.b2[2 + wh] + sm.ztab[3 + wh][z1v];
      const float* gp = (wh == 0) ? g0_ptr : g1_ptr;
      const float sv0 = v0 ? gp[r0] * (u0 < 0.f ? -1.f : 1.f) : 0.f;
      const float sv1 = v1 ? gp[r1] * (u1 < 0.f ? -1.f : 1.f) : 0.f;
      if (tig == 0) { sm.sc_pair[wp][wh][g] = sv0; sm.sc_pair[wp][wh][g + 8] = sv1; }
      bar_wp(wp);
      s_row0 = fmaxf(fabsf(sm.sc_pair[wp][0][g]), fabsf(sm.sc_pair[wp][1][g]));
      s_row1 = fmaxf(fabsf(sm.sc_pair[wp][0][g + 8]), fabsf(sm.sc_pair[wp][1][g + 8]));
      const float k0 = (s_row0 > 0.f) ? __fdividef(sv0, s_row0) : 0.f;
      const float k1 = (s_row1 > 0.f) ? __fdividef(sv1, s_row1) : 0.f;
      for_acc8(z1, [&](int nt, const float4& v) {
        const int col = n_off + nt * 8 + 2 * tig;
        const float2 b = *reinterpret_cast<const float2*>(&sm.b1[col]);
        const float2 w = *reinterpret_cast<const float2*>(&sm.w2[col]);
        uint32_t h0, l0, h1, l1;
        split_f16x2(k0 * dsilu_f(v.x + b.x) * w.x, k0 * dsilu_f(v.y + b.y) * w.y, h0, l0);
        split_f16x2(k1 * dsilu_f(v.z + b.x) * w.x, k1 * dsilu_f(v.w + b.y) * w.y, h1, l1);
        *reinterpret_cast<uint32_t*>(&wb_gh.hi[g][col]) = h0;
        *reinterpret_cast<uint32_t*>(&wb_gh.lo[g][col]) = l0;
        *reinterpret_cast<uint32_t*>(&wb_gh.hi[g + 8][col]) = h1;
        *reinterpret_cast<uint32_t*>(&wb_gh.lo[g + 8][col]) = l1;
      });
      bar_wp(wp);
    }

    Acc16 gx;
    mm_wb_128x128_trans_f256(gx, wb_gh, sm.W_hi, W_lo_bwd_c, wh, lane);
    float *dst0 = gx_out + (size_t)r0 * PF2 + col_off + 2 * tig;
    float *dst1 = gx_out + (size_t)r1 * PF2 + col_off + 2 * tig;
    if constexpr (CHUNK == 0) {
      for_acc16(gx, [&](int, float4& v) {
        v = make_float4(v.x * s_row0, v.y * s_row0, v.z * s_row1, v.w * s_row1);
      });
    } else {
      for_acc16(gx, [&](int nt, float4& v) {
        const float2 p0 = ldg_f2(dst0 + nt * 8, v0), p1 = ldg_f2(dst1 + nt * 8, v1);
        v = make_float4(fmaf(s_row0, v.x, p0.x), fmaf(s_row0, v.y, p0.y),
                        fmaf(s_row1, v.z, p1.x), fmaf(s_row1, v.w, p1.y));
      });
    }
    store_acc_f2(gx, dst0, dst1, v0, v1);
    bar_wp(wp);
  }
}

static ffi::Error FusedHeadsFwd256Impl(
    cudaStream_t stream, F32 x, S32 z, F16Buf W_hi, F16Buf W_lo, F32 b1, F32 w2, F32 b2, F32 ztab,
    RF32 e_out, RF32 q_out, RF32 a0_out, RF32 c6_out) {
  const int n = (int)x.dimensions()[0];
  if (n <= 0) return ffi::Error::Success();
  const int gx = min(max(1, num_sms() / 3), (n + H_BT_F256 - 1) / H_BT_F256);
  heads256_fwd<<<dim3(gx, 3), H_NW_F256 * 32, sizeof(Heads256FwdSmem), stream>>>(
      x.typed_data(), z.typed_data(),
      reinterpret_cast<const __half*>(W_hi.typed_data()),
      reinterpret_cast<const __half*>(W_lo.typed_data()),
      b1.typed_data(), w2.typed_data(), b2.typed_data(), ztab.typed_data(),
      e_out->typed_data(), q_out->typed_data(), a0_out->typed_data(), c6_out->typed_data(), n);
  return launch_status();
}


static ffi::Error FusedHeadsBwd256Impl(
    cudaStream_t stream, F32 x, S32 z, F32 ge, F32 gq, F32 ga, F32 gc,
    F16Buf W_hi, F16Buf W_lo, F32 b1, F32 w2, F32 b2, F32 ztab, RF32 gx_out, int64_t do_disp) {
  const int n = (int)x.dimensions()[0];
  if (n <= 0) return ffi::Error::Success();
  const int grid = min(num_sms(), (n + H_BT_B256 - 1) / H_BT_B256);
  constexpr size_t CSZ = (size_t)PF * PF2;
  const __half* whi = reinterpret_cast<const __half*>(W_hi.typed_data());
  const __half* wlo_f = reinterpret_cast<const __half*>(W_lo.typed_data());
  const __half* wlo_b = wlo_f + 3 * CSZ;
  heads256_bwd_stage<0><<<grid, H_NW_B256 * 32, sizeof(Heads256BwdSmem), stream>>>(
      x.typed_data(), z.typed_data(), ge.typed_data(), nullptr,
      whi + 0 * CSZ, wlo_f + 0 * CSZ, wlo_b + 0 * CSZ,
      b1.typed_data() + 0 * PF, w2.typed_data() + 0 * PF, b2.typed_data(), ztab.typed_data(), gx_out->typed_data(), n);
  heads256_bwd_stage<1><<<grid, H_NW_B256 * 32, sizeof(Heads256BwdSmem), stream>>>(
      x.typed_data(), z.typed_data(), gq.typed_data(), nullptr,
      whi + 1 * CSZ, wlo_f + 1 * CSZ, wlo_b + 1 * CSZ,
      b1.typed_data() + 1 * PF, w2.typed_data() + 1 * PF, b2.typed_data(), ztab.typed_data(), gx_out->typed_data(), n);
  if (do_disp) {
    heads256_bwd_stage<2><<<grid, H_NW_B256 * 32, sizeof(Heads256BwdSmem), stream>>>(
        x.typed_data(), z.typed_data(), ga.typed_data(), gc.typed_data(),
        whi + 2 * CSZ, wlo_f + 2 * CSZ, wlo_b + 2 * CSZ,
        b1.typed_data() + 2 * PF, w2.typed_data() + 2 * PF, b2.typed_data(), ztab.typed_data(), gx_out->typed_data(), n);
  }
  return launch_status();
}
#endif

// ===================================================================================== //
// 2. Per-Head 2D-Grid FusedProjectFwd & FusedProjectBwd (ANY NH, 0B stack, 3-4x occ!)
// ===================================================================================== //
constexpr int JSTR = 36, JSTR_QK = 68, JNW = 8, JBT = JNW * 16;
constexpr float INV_32 = 1.f / 32.f;

template <bool TF32_X3>
__device__ __forceinline__ void proj_mm32_fwd(
    float out[4][4], const uint32_t ahi[4][4], const uint32_t alo[4][4], const float* W_base, int lane) {
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) out[nt][0] = out[nt][1] = out[nt][2] = out[nt][3] = 0.f;
#pragma unroll
  for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
    for (int nt2 = 0; nt2 < 4; nt2 += 2) {
      uint32_t b[2][2];
      ldm_b2_f32(b, W_base + (nt2 * 8) * JSTR + kt * 8, JSTR, lane);
      mma_pair_b2<TF32_X3>(out[nt2], out[nt2 + 1], ahi[kt], alo[kt], b);
    }
  }
}

template <bool TF32_X3>
__device__ __forceinline__ void proj_mm32_bwd_acc(
    float out[4][4], const uint32_t ahi[4][4], const uint32_t alo[4][4], const float* W_T_base, int lane) {
#pragma unroll
  for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
    for (int nt2 = 0; nt2 < 4; nt2 += 2) {
      uint32_t b[2][2];
      ldm_b2_f32(b, W_T_base + (nt2 * 8) * JSTR + kt * 8, JSTR, lane);
      mma_pair_b2<TF32_X3>(out[nt2], out[nt2 + 1], ahi[kt], alo[kt], b);
    }
  }
}

__device__ __forceinline__ void rmsnorm32_fwd(float c[4][4], float& ir0, float& ir1, int do_norm) {
  if (!do_norm) { ir0 = ir1 = 1.f; return; }
  float s0 = 0.f, s1 = 0.f;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    s0 = fmaf(c[nt][0], c[nt][0], fmaf(c[nt][1], c[nt][1], s0));
    s1 = fmaf(c[nt][2], c[nt][2], fmaf(c[nt][3], c[nt][3], s1));
  }
  ir0 = rsqrtf(sum4(s0) * INV_32 + EPS);
  ir1 = rsqrtf(sum4(s1) * INV_32 + EPS);
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) { c[nt][0] *= ir0; c[nt][1] *= ir0; c[nt][2] *= ir1; c[nt][3] *= ir1; }
}

__device__ __forceinline__ void load_head32_f4(
    float sm_row[16][JSTR], const float* __restrict__ src, int base_row, int n, int F, int h, int lane) {
  const int rr0 = lane >> 3, c4 = (lane & 7) << 2;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int rr = k * 4 + rr0, gr = base_row + rr;
    *reinterpret_cast<float4*>(&sm_row[rr][c4]) =
        (gr < n) ? *reinterpret_cast<const float4*>(src + (size_t)gr * F + h * 32 + c4)
                 : make_float4(0.f, 0.f, 0.f, 0.f);
  }
  __syncwarp();
}

template <bool TF32_X3>
__device__ __forceinline__ void load_a_tf32(
    uint32_t ahi[4][4], uint32_t alo[4][4], const float sm_row[16][JSTR], int lane) {
#pragma unroll
  for (int kt = 0; kt < 4; ++kt) {
    uint32_t araw[4];
    ldm_a_f32(araw, &sm_row[0][kt * 8], JSTR, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float f = __uint_as_float(araw[i]);
      ahi[kt][i] = tf32(f);
      if constexpr (TF32_X3) alo[kt][i] = tlo(f - __uint_as_float(ahi[kt][i]));
    }
  }
}

__device__ __forceinline__ void store_qk_f32(
    float sm_io[16][JSTR], float* __restrict__ qk, const float q[4][4], const float k[4][4],
    int base_row, int n, int F, int h, int lane, int g, int tig) {
  const int rr0 = lane >> 3, c4 = (lane & 7) << 2;
#pragma unroll
  for (int half = 0; half < 2; ++half) {
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int nti = half * 2 + nt;
      const int c = nt * 16 + 4 * tig;
      *reinterpret_cast<float4*>(&sm_io[g][c])     = make_float4(q[nti][0], k[nti][0], q[nti][1], k[nti][1]);
      *reinterpret_cast<float4*>(&sm_io[g + 8][c]) = make_float4(q[nti][2], k[nti][2], q[nti][3], k[nti][3]);
    }
    __syncwarp();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const int rr = kk * 4 + rr0, gr = base_row + rr;
      if (gr < n)
        *reinterpret_cast<float4*>(qk + ((size_t)gr * F + h * 32) * 2 + half * 32 + c4) =
            *reinterpret_cast<const float4*>(&sm_io[rr][c4]);
    }
    __syncwarp();
  }
}

__device__ __forceinline__ uint32_t pack_h2_proj(float a, float b) {
  const __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void store_qk_f16(
    float sm_io[16][JSTR], __half* __restrict__ qk, const float q[4][4], const float k[4][4],
    int base_row, int n, int F, int h, int lane, int g, int tig) {
  // Coalesced MMA-native layout per atom-head (64 halfs = 128B):
  //   [2 (half_g: nt=0..1 vs 2..3)][4 (tig)][2 (q vs k)][4 (2*(nt&1) + sub2)]
  // tig=0..3 reads 64 contiguous bytes (2 sectors, 0 gaps) per half in att_pair_v3 & bwd7_v4,
  // ZERO transpose_4x4 shuffles, AND single 128-bit uint4 loads in bwd_gather!
  uint4* sm_u4 = reinterpret_cast<uint4*>(&sm_io[0][0]);
  constexpr int U4_STR = JSTR / 4;  // JSTR=36 -> 9 uint4s/row (odd stride -> 0 bank conflicts)
  sm_u4[g * U4_STR + 0 + tig] = make_uint4(
      pack_h2_proj(q[0][0], q[0][1]), pack_h2_proj(q[1][0], q[1][1]),
      pack_h2_proj(k[0][0], k[0][1]), pack_h2_proj(k[1][0], k[1][1]));
  sm_u4[g * U4_STR + 4 + tig] = make_uint4(
      pack_h2_proj(q[2][0], q[2][1]), pack_h2_proj(q[3][0], q[3][1]),
      pack_h2_proj(k[2][0], k[2][1]), pack_h2_proj(k[3][0], k[3][1]));
  sm_u4[(g + 8) * U4_STR + 0 + tig] = make_uint4(
      pack_h2_proj(q[0][2], q[0][3]), pack_h2_proj(q[1][2], q[1][3]),
      pack_h2_proj(k[0][2], k[0][3]), pack_h2_proj(k[1][2], k[1][3]));
  sm_u4[(g + 8) * U4_STR + 4 + tig] = make_uint4(
      pack_h2_proj(q[2][2], q[2][3]), pack_h2_proj(q[3][2], q[3][3]),
      pack_h2_proj(k[2][2], k[2][3]), pack_h2_proj(k[3][2], k[3][3]));
  __syncwarp();
  const int rr0 = lane >> 3, c8 = lane & 7;
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const int rr = kk * 4 + rr0, gr = base_row + rr;
    if (gr < n)
      *reinterpret_cast<uint4*>(qk + ((size_t)gr * F + h * 32) * 2 + c8 * 8) = sm_u4[rr * U4_STR + c8];
  }
  __syncwarp();
}

template <bool TF32_X3, bool QK_F16 = false>
__global__ void __launch_bounds__(JNW * 32, 2) fused_project_fwd_f32(
    const float *__restrict__ xt, const float *__restrict__ W_qkv,
    void *__restrict__ qk1_v, float *__restrict__ v1, void *__restrict__ qk2_v,
    float *__restrict__ inv_rms, int n, int nh, int do_norm) {
  extern __shared__ uint8_t raw[];
  float* smW = reinterpret_cast<float*>(raw);  // [160, JSTR] for single head h = blockIdx.y (22.5 KB!)
  auto sm_io = reinterpret_cast<float(*)[16][JSTR]>(smW + (size_t)160 * JSTR);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int h = (int)blockIdx.y, F = nh * 32;

  const float* Wh_glb = W_qkv + (size_t)h * 160 * 32;
  for (int idx = tid; idx < 160 * 32; idx += JNW * 32) {
    const int i = idx & 31, k = idx >> 5;
    const float v = Wh_glb[idx];
    smW[k * JSTR + i] = TF32_X3 ? v : __uint_as_float(tf32(v));
  }
  __syncthreads();

  const int total_tiles = (n + JBT - 1) / JBT;
  for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const int base_row = tile * JBT + warp * 16, r0 = base_row + g, r1 = r0 + 8;
    const bool v0 = r0 < n, v1_ok = r1 < n;
    load_head32_f4(sm_io[warp], xt, base_row, n, F, h, lane);
    uint32_t ahi[4][4], alo[4][4];
    load_a_tf32<TF32_X3>(ahi, alo, sm_io[warp], lane);

    float q[4][4], k[4][4], ir0_0, ir0_1, ir1_0, ir1_1, ir2_0, ir2_1, ir3_0, ir3_1;
    proj_mm32_fwd<TF32_X3>(q, ahi, alo, smW + 0 * JSTR, lane);  rmsnorm32_fwd(q, ir0_0, ir0_1, do_norm);
    proj_mm32_fwd<TF32_X3>(k, ahi, alo, smW + 32 * JSTR, lane); rmsnorm32_fwd(k, ir1_0, ir1_1, do_norm);
    if constexpr (QK_F16) store_qk_f16(sm_io[warp], reinterpret_cast<__half*>(qk1_v), q, k, base_row, n, F, h, lane, g, tig);
    else                  store_qk_f32(sm_io[warp], reinterpret_cast<float*>(qk1_v),  q, k, base_row, n, F, h, lane, g, tig);

    proj_mm32_fwd<TF32_X3>(q, ahi, alo, smW + 64 * JSTR, lane);
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c = nt * 8 + 2 * tig;
      *reinterpret_cast<float2*>(&sm_io[warp][g][c])     = make_float2(q[nt][0], q[nt][1]);
      *reinterpret_cast<float2*>(&sm_io[warp][g + 8][c]) = make_float2(q[nt][2], q[nt][3]);
    }
    __syncwarp();
    const int rr0 = lane >> 3, c4 = (lane & 7) << 2;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const int rr = kk * 4 + rr0, gr = base_row + rr;
      if (gr < n)
        *reinterpret_cast<float4*>(v1 + (size_t)gr * F + h * 32 + c4) =
            *reinterpret_cast<const float4*>(&sm_io[warp][rr][c4]);
    }
    __syncwarp();

    proj_mm32_fwd<TF32_X3>(q, ahi, alo, smW + 96 * JSTR, lane);  rmsnorm32_fwd(q, ir2_0, ir2_1, do_norm);
    proj_mm32_fwd<TF32_X3>(k, ahi, alo, smW + 128 * JSTR, lane); rmsnorm32_fwd(k, ir3_0, ir3_1, do_norm);
    if constexpr (QK_F16) store_qk_f16(sm_io[warp], reinterpret_cast<__half*>(qk2_v), q, k, base_row, n, F, h, lane, g, tig);
    else                  store_qk_f32(sm_io[warp], reinterpret_cast<float*>(qk2_v),  q, k, base_row, n, F, h, lane, g, tig);

    if (tig == 0) {
      if (v0) *reinterpret_cast<float4*>(inv_rms + ((size_t)r0 * nh + h) * 4) = make_float4(ir0_0, ir1_0, ir2_0, ir3_0);
      if (v1_ok) *reinterpret_cast<float4*>(inv_rms + ((size_t)r1 * nh + h) * 4) = make_float4(ir0_1, ir1_1, ir2_1, ir3_1);
    }
  }
}

__device__ __forceinline__ void load_qk_f32_smem(
    float sm_qk[16][JSTR_QK], const float* __restrict__ qk_src, int base_row, int n, int F, int h, int lane) {
  const int rr0 = lane >> 4, c4 = (lane & 15) << 2;
#pragma unroll
  for (int kk = 0; kk < 8; ++kk) {
    const int rr = kk * 2 + rr0, gr = base_row + rr;
    *reinterpret_cast<float4*>(&sm_qk[rr][c4]) =
        (gr < n) ? __ldg(reinterpret_cast<const float4*>(qk_src + ((size_t)gr * F + h * 32) * 2 + c4))
                 : make_float4(0.f, 0.f, 0.f, 0.f);
  }
  __syncwarp();
}

constexpr int JSTR_QK_H = 72;  // 72 halfs = 144B (16B aligned, bank-conflict-free)

__device__ __forceinline__ void load_qk_f16_smem(
    __half sm_qk[16][JSTR_QK_H], const __half* __restrict__ qk_src, int base_row, int n, int F, int h, int lane) {
  const int rr0 = lane >> 3, c8 = (lane & 7) << 3;
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const int rr = kk * 4 + rr0, gr = base_row + rr;
    *reinterpret_cast<uint4*>(&sm_qk[rr][c8]) =
        (gr < n) ? __ldg(reinterpret_cast<const uint4*>(qk_src + ((size_t)gr * F + h * 32) * 2 + c8))
                 : make_uint4(0u, 0u, 0u, 0u);
  }
  __syncwarp();
}

template <bool TF32_X3, bool DO_NORM_M, bool TAKE_K, bool QK_F16 = false>
__device__ __forceinline__ void proj_bwd_step_f32(
    float gx[4][4], float sm_io[16][JSTR], const void* sm_qk_v,
    const float* __restrict__ g_ptr, const float* smW_m,
    float ir0, float ir1, int base_row, int n, int F, int h, int lane, int g, int tig, int do_norm) {
  load_head32_f4(sm_io, g_ptr, base_row, n, F, h, lane);
  if constexpr (DO_NORM_M) {
    if (do_norm) {
      float gm[4][4], um[4][4];
      float d0 = 0.f, d1 = 0.f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c = nt * 8 + 2 * tig;
        const float2 f0 = *reinterpret_cast<const float2*>(&sm_io[g][c]);
        const float2 f1 = *reinterpret_cast<const float2*>(&sm_io[g + 8][c]);
        gm[nt][0] = f0.x; gm[nt][1] = f0.y; gm[nt][2] = f1.x; gm[nt][3] = f1.y;
        float u00, u01, u10, u11;
        if constexpr (QK_F16) {
          const auto sm_qkh = reinterpret_cast<const __half(*)[JSTR_QK_H]>(sm_qk_v);
          const int qk_off = (nt >> 1) * 32 + tig * 8 + (TAKE_K ? 4 : 0) + (nt & 1) * 2;
          const float2 q0 = __half22float2(*reinterpret_cast<const __half2*>(&sm_qkh[g][qk_off]));
          const float2 q1 = __half22float2(*reinterpret_cast<const __half2*>(&sm_qkh[g + 8][qk_off]));
          u00 = q0.x; u01 = q0.y;
          u10 = q1.x; u11 = q1.y;
        } else {
          const auto sm_qkf = reinterpret_cast<const float(*)[JSTR_QK]>(sm_qk_v);
          const float4 q0 = *reinterpret_cast<const float4*>(&sm_qkf[g][2 * c]);
          const float4 q1 = *reinterpret_cast<const float4*>(&sm_qkf[g + 8][2 * c]);
          u00 = TAKE_K ? q0.y : q0.x; u01 = TAKE_K ? q0.w : q0.z;
          u10 = TAKE_K ? q1.y : q1.x; u11 = TAKE_K ? q1.w : q1.z;
        }
        um[nt][0] = u00; um[nt][1] = u01; um[nt][2] = u10; um[nt][3] = u11;
        d0 = fmaf(f0.x, u00, fmaf(f0.y, u01, d0));
        d1 = fmaf(f1.x, u10, fmaf(f1.y, u11, d1));
      }
      const float k0 = sum4(d0) * INV_32, k1 = sum4(d1) * INV_32;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c = nt * 8 + 2 * tig;
        *reinterpret_cast<float2*>(&sm_io[g][c]) =
            make_float2(ir0 * (gm[nt][0] - um[nt][0] * k0), ir0 * (gm[nt][1] - um[nt][1] * k0));
        *reinterpret_cast<float2*>(&sm_io[g + 8][c]) =
            make_float2(ir1 * (gm[nt][2] - um[nt][2] * k1), ir1 * (gm[nt][3] - um[nt][3] * k1));
      }
      __syncwarp();
    }
  }
  uint32_t ag_hi[4][4], ag_lo[4][4];
  load_a_tf32<TF32_X3>(ag_hi, ag_lo, sm_io, lane);
  proj_mm32_bwd_acc<TF32_X3>(gx, ag_hi, ag_lo, smW_m, lane);
}

template <bool TF32_X3, bool QK_F16 = false>
__global__ void __launch_bounds__(JNW * 32, 2) fused_project_bwd_f32(
    const void *__restrict__ qk1_v, const void *__restrict__ qk2_v, const float *__restrict__ inv_rms,
    const float *__restrict__ gq1, const float *__restrict__ gk1, const float *__restrict__ gv1,
    const float *__restrict__ gq2, const float *__restrict__ gk2,
    const float *__restrict__ W_qkv, const float *__restrict__ gdx_add, float *__restrict__ gx_out,
    int n, int nh, int do_norm) {
  extern __shared__ uint8_t raw[];
  float* smW = reinterpret_cast<float*>(raw);
  auto sm_io = reinterpret_cast<float(*)[16][JSTR]>(smW + (size_t)160 * JSTR);
  void* sm_qk_base = reinterpret_cast<void*>(sm_io + JNW);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int h = (int)blockIdx.y, F = nh * 32;

  const float* Wh_glb = W_qkv + (size_t)h * 160 * 32;
  for (int idx = tid; idx < 160 * 32; idx += JNW * 32) {
    const int i = idx & 31, k = idx >> 5, m = k >> 5, kl = k & 31;
    const float v = Wh_glb[idx];
    smW[(m * 32 + i) * JSTR + kl] = TF32_X3 ? v : __uint_as_float(tf32(v));
  }
  __syncthreads();

  const int total_tiles = (n + JBT - 1) / JBT;
  for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const int base_row = tile * JBT + warp * 16, r0 = base_row + g, r1 = r0 + 8;
    const bool v0 = r0 < n, v1_ok = r1 < n;
    const float4 ir0_v = v0 ? __ldg(reinterpret_cast<const float4*>(inv_rms + ((size_t)r0 * nh + h) * 4)) : make_float4(1.f, 1.f, 1.f, 1.f);
    const float4 ir1_v = v1_ok ? __ldg(reinterpret_cast<const float4*>(inv_rms + ((size_t)r1 * nh + h) * 4)) : make_float4(1.f, 1.f, 1.f, 1.f);

    float gx[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) gx[nt][0] = gx[nt][1] = gx[nt][2] = gx[nt][3] = 0.f;

    void* sm_qk_w = QK_F16 ? static_cast<void*>(reinterpret_cast<__half(*)[16][JSTR_QK_H]>(sm_qk_base)[warp])
                           : static_cast<void*>(reinterpret_cast<float(*)[16][JSTR_QK]>(sm_qk_base)[warp]);
    if (do_norm) {
      if constexpr (QK_F16) load_qk_f16_smem(reinterpret_cast<__half(*)[16][JSTR_QK_H]>(sm_qk_base)[warp], reinterpret_cast<const __half*>(qk1_v), base_row, n, F, h, lane);
      else                  load_qk_f32_smem(reinterpret_cast<float(*)[16][JSTR_QK]>(sm_qk_base)[warp],    reinterpret_cast<const float*>(qk1_v),  base_row, n, F, h, lane);
    }
    proj_bwd_step_f32<TF32_X3, true, false, QK_F16>(gx, sm_io[warp], sm_qk_w, gq1, smW + 0 * JSTR,  ir0_v.x, ir1_v.x, base_row, n, F, h, lane, g, tig, do_norm);
    proj_bwd_step_f32<TF32_X3, true, true,  QK_F16>(gx, sm_io[warp], sm_qk_w, gk1, smW + 32 * JSTR, ir0_v.y, ir1_v.y, base_row, n, F, h, lane, g, tig, do_norm);
    proj_bwd_step_f32<TF32_X3, false, false, QK_F16>(gx, sm_io[warp], sm_qk_w, gv1, smW + 64 * JSTR, 1.f,     1.f,     base_row, n, F, h, lane, g, tig, do_norm);
    if (do_norm) {
      if constexpr (QK_F16) load_qk_f16_smem(reinterpret_cast<__half(*)[16][JSTR_QK_H]>(sm_qk_base)[warp], reinterpret_cast<const __half*>(qk2_v), base_row, n, F, h, lane);
      else                  load_qk_f32_smem(reinterpret_cast<float(*)[16][JSTR_QK]>(sm_qk_base)[warp],    reinterpret_cast<const float*>(qk2_v),  base_row, n, F, h, lane);
    }
    proj_bwd_step_f32<TF32_X3, true, false, QK_F16>(gx, sm_io[warp], sm_qk_w, gq2, smW + 96 * JSTR, ir0_v.z, ir1_v.z, base_row, n, F, h, lane, g, tig, do_norm);
    proj_bwd_step_f32<TF32_X3, true, true,  QK_F16>(gx, sm_io[warp], sm_qk_w, gk2, smW + 128 * JSTR,ir0_v.w, ir1_v.w, base_row, n, F, h, lane, g, tig, do_norm);

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c = nt * 8 + 2 * tig;
      *reinterpret_cast<float2*>(&sm_io[warp][g][c]) = make_float2(gx[nt][0], gx[nt][1]);
      *reinterpret_cast<float2*>(&sm_io[warp][g + 8][c]) = make_float2(gx[nt][2], gx[nt][3]);
    }
    __syncwarp();
    const int rr0 = lane >> 3, c4 = (lane & 7) << 2;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const int rr = kk * 4 + rr0, gr = base_row + rr;
      if (gr < n) {
        const size_t off = (size_t)gr * F + h * 32 + c4;
        const float4 s = *reinterpret_cast<const float4*>(&sm_io[warp][rr][c4]);
        const float4 d = __ldg(reinterpret_cast<const float4*>(gdx_add + off));
        *reinterpret_cast<float4*>(gx_out + off) = make_float4(s.x + d.x, s.y + d.y, s.z + d.z, s.w + d.w);
      }
    }
    __syncwarp();
  }
}

template <bool TF32_X3>
static ffi::Error FusedProjectFwdF32Impl(
    cudaStream_t stream, F32 xt, F32 W_qkv,
    RF32 qk1, RF32 v1, RF32 qk2, RF32 inv_rms, int64_t nh, int64_t do_norm) {
  const int n = (int)xt.dimensions()[0];
  if (n <= 0) return ffi::Error::Success();
  const size_t smem = ((size_t)160 * JSTR + (size_t)JNW * 16 * JSTR) * sizeof(float);
  const int total_tiles = (n + JBT - 1) / JBT;
  const int gx = min(max(1, 2 * num_sms() / (int)nh), total_tiles);
  fused_project_fwd_f32<TF32_X3, false><<<dim3(gx, (unsigned)nh), JNW * 32, smem, stream>>>(
      xt.typed_data(), W_qkv.typed_data(),
      qk1->typed_data(), v1->typed_data(), qk2->typed_data(),
      inv_rms->typed_data(), n, (int)nh, (int)do_norm);
  return launch_status();
}

template <bool TF32_X3>
static ffi::Error FusedProjectBwdF32Impl(
    cudaStream_t stream, F32 qk1, F32 qk2, F32 inv_rms, F32 gq1, F32 gk1, F32 gv1, F32 gq2, F32 gk2, F32 W_qkv,
    F32 gdx_add, RF32 gx_out, int64_t nh, int64_t do_norm) {
  const int n = (int)gq1.dimensions()[0];
  if (n <= 0) return ffi::Error::Success();
  const size_t smem = ((size_t)160 * JSTR + (size_t)JNW * 16 * (JSTR + JSTR_QK)) * sizeof(float);
  const int total_tiles = (n + JBT - 1) / JBT;
  const int gx = min(max(1, 2 * num_sms() / (int)nh), total_tiles);
  fused_project_bwd_f32<TF32_X3, false><<<dim3(gx, (unsigned)nh), JNW * 32, smem, stream>>>(
      qk1.typed_data(), qk2.typed_data(),
      inv_rms.typed_data(), gq1.typed_data(), gk1.typed_data(), gv1.typed_data(),
      gq2.typed_data(), gk2.typed_data(), W_qkv.typed_data(), gdx_add.typed_data(), gx_out->typed_data(), n, (int)nh, (int)do_norm);
  return launch_status();
}

// ---- FP16x3 (22-bit) & pure FP16 (m16n8k16.f16) FusedProjectFwd & FusedProjectBwd (fast mode) ----
constexpr int JSTR_H = 40;  // 40 halfs = 80B (16B aligned, bank-conflict-free)
union alignas(16) ProjWarpBuf {
  struct {
    __half hi[16][JSTR_H];
    __half lo[16][JSTR_H];
  } h;
  float f[16][JSTR];
};

template <bool USE_X3>
__device__ __forceinline__ void load_head32_split_f16(
    ProjWarpBuf& wb, const float* __restrict__ src, int base_row, int n, int F, int h, int lane) {
  const int rr0 = lane >> 3, c4 = (lane & 7) << 2;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int rr = k * 4 + rr0, gr = base_row + rr;
    const float4 v = (gr < n) ? __ldg(reinterpret_cast<const float4*>(src + (size_t)gr * F + h * 32 + c4))
                              : make_float4(0.f, 0.f, 0.f, 0.f);
    if constexpr (USE_X3) {
      uint32_t h0, l0, h1, l1;
      split_f16x2(v.x, v.y, h0, l0);
      split_f16x2(v.z, v.w, h1, l1);
      *reinterpret_cast<uint2*>(&wb.h.hi[rr][c4]) = make_uint2(h0, h1);
      *reinterpret_cast<uint2*>(&wb.h.lo[rr][c4]) = make_uint2(l0, l1);
    } else {
      const __half2 h0 = __floats2half2_rn(v.x, v.y), h1 = __floats2half2_rn(v.z, v.w);
      *reinterpret_cast<uint2*>(&wb.h.hi[rr][c4]) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
  }
  __syncwarp();
}

template <bool USE_X3>
__device__ __forceinline__ void proj_load_a_f16(
    uint32_t ahi[2][4], uint32_t alo[2][4], const ProjWarpBuf& wb, int lane) {
#pragma unroll
  for (int kt = 0; kt < 2; ++kt) {
    ldm_a4_f16(ahi[kt], &wb.h.hi[0][kt * 16], JSTR_H, lane);
    if constexpr (USE_X3) ldm_a4_f16(alo[kt], &wb.h.lo[0][kt * 16], JSTR_H, lane);
  }
}

template <bool USE_X3>
__device__ __forceinline__ void proj_mm32_f16_fwd(
    float out[4][4], const uint32_t ahi[2][4], const uint32_t alo[2][4],
    const __half* Whi_base, const __half* Wlo_base, int lane) {
  float4 chi[4], clo[4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    chi[nt] = make_float4(0.f, 0.f, 0.f, 0.f);
    if constexpr (USE_X3) clo[nt] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
#pragma unroll
  for (int kt = 0; kt < 2; ++kt) {
#pragma unroll
    for (int nt2 = 0; nt2 < 4; nt2 += 2) {
      uint32_t bhi[4], blo[4];
      ldm_b4_f16(bhi, Whi_base + (nt2 * 8) * JSTR_H + kt * 16, JSTR_H, lane);
      mma_f16_4(chi[nt2],     ahi[kt], bhi[0], bhi[1]);
      mma_f16_4(chi[nt2 + 1], ahi[kt], bhi[2], bhi[3]);
      if constexpr (USE_X3) {
        ldm_b4_f16(blo, Wlo_base + (nt2 * 8) * JSTR_H + kt * 16, JSTR_H, lane);
        mma_f16_4(clo[nt2],     alo[kt], bhi[0], bhi[1]);
        mma_f16_4(clo[nt2 + 1], alo[kt], bhi[2], bhi[3]);
        mma_f16_4(clo[nt2],     ahi[kt], blo[0], blo[1]);
        mma_f16_4(clo[nt2 + 1], ahi[kt], blo[2], blo[3]);
      }
    }
  }
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    if constexpr (USE_X3) {
      out[nt][0] = fmaf(clo[nt].x, INV_LO_SCALE, chi[nt].x);
      out[nt][1] = fmaf(clo[nt].y, INV_LO_SCALE, chi[nt].y);
      out[nt][2] = fmaf(clo[nt].z, INV_LO_SCALE, chi[nt].z);
      out[nt][3] = fmaf(clo[nt].w, INV_LO_SCALE, chi[nt].w);
    } else {
      out[nt][0] = chi[nt].x; out[nt][1] = chi[nt].y;
      out[nt][2] = chi[nt].z; out[nt][3] = chi[nt].w;
    }
  }
}

template <bool USE_X3>
__device__ __forceinline__ void proj_mm32_f16_bwd_acc(
    float4 chi[4], float4 clo[4], const uint32_t ahi[2][4], const uint32_t alo[2][4],
    const __half* Whi_T_base, const __half* Wlo_T_base, int lane) {
#pragma unroll
  for (int kt = 0; kt < 2; ++kt) {
#pragma unroll
    for (int nt2 = 0; nt2 < 4; nt2 += 2) {
      uint32_t bhi[4], blo[4];
      ldm_b4_f16(bhi, Whi_T_base + (nt2 * 8) * JSTR_H + kt * 16, JSTR_H, lane);
      mma_f16_4(chi[nt2],     ahi[kt], bhi[0], bhi[1]);
      mma_f16_4(chi[nt2 + 1], ahi[kt], bhi[2], bhi[3]);
      if constexpr (USE_X3) {
        ldm_b4_f16(blo, Wlo_T_base + (nt2 * 8) * JSTR_H + kt * 16, JSTR_H, lane);
        mma_f16_4(clo[nt2],     alo[kt], bhi[0], bhi[1]);
        mma_f16_4(clo[nt2 + 1], alo[kt], bhi[2], bhi[3]);
        mma_f16_4(clo[nt2],     ahi[kt], blo[0], blo[1]);
        mma_f16_4(clo[nt2 + 1], ahi[kt], blo[2], blo[3]);
      }
    }
  }
}

template <bool USE_X3, bool QK_F16 = false, bool V_F16 = false>
__global__ void __launch_bounds__(JNW * 32, USE_X3 ? 2 : 3) fused_project_fwd_f16(
    const float *__restrict__ xt, const float *__restrict__ W_qkv,
    void *__restrict__ qk1_v, void *__restrict__ v1_v, void *__restrict__ qk2_v,
    float *__restrict__ inv_rms, int n, int nh, int do_norm) {
  extern __shared__ uint8_t raw[];
  __half* smW_hi = reinterpret_cast<__half*>(raw);
  __half* smW_lo = USE_X3 ? (smW_hi + (size_t)160 * JSTR_H) : smW_hi;
  ProjWarpBuf* wbs = reinterpret_cast<ProjWarpBuf*>(smW_hi + (size_t)(USE_X3 ? 2 : 1) * 160 * JSTR_H);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int h = (int)blockIdx.y, F = nh * 32;

  const float* Wh_glb = W_qkv + (size_t)h * 160 * 32;
  for (int idx2 = tid; idx2 < 160 * 16; idx2 += JNW * 32) {
    const int k = idx2 >> 4, i2 = (idx2 & 15) << 1;
    const float2 v = *reinterpret_cast<const float2*>(Wh_glb + k * 32 + i2);
    if constexpr (USE_X3) {
      uint32_t hi, lo;
      split_f16x2(v.x, v.y, hi, lo);
      *reinterpret_cast<uint32_t*>(&smW_hi[k * JSTR_H + i2]) = hi;
      *reinterpret_cast<uint32_t*>(&smW_lo[k * JSTR_H + i2]) = lo;
    } else {
      const __half2 hi = __floats2half2_rn(v.x, v.y);
      *reinterpret_cast<uint32_t*>(&smW_hi[k * JSTR_H + i2]) = *reinterpret_cast<const uint32_t*>(&hi);
    }
  }
  __syncthreads();

  ProjWarpBuf& wb = wbs[warp];
  const int total_tiles = (n + JBT - 1) / JBT;
  for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const int base_row = tile * JBT + warp * 16, r0 = base_row + g, r1 = r0 + 8;
    const bool v0 = r0 < n, v1_ok = r1 < n;
    load_head32_split_f16<USE_X3>(wb, xt, base_row, n, F, h, lane);
    uint32_t ahi[2][4], alo[2][4];
    proj_load_a_f16<USE_X3>(ahi, alo, wb, lane);

    float q[4][4], k[4][4], ir0_0, ir0_1, ir1_0, ir1_1, ir2_0, ir2_1, ir3_0, ir3_1;
    proj_mm32_f16_fwd<USE_X3>(q, ahi, alo, smW_hi + 0 * JSTR_H,  smW_lo + 0 * JSTR_H,  lane); rmsnorm32_fwd(q, ir0_0, ir0_1, do_norm);
    proj_mm32_f16_fwd<USE_X3>(k, ahi, alo, smW_hi + 32 * JSTR_H, smW_lo + 32 * JSTR_H, lane); rmsnorm32_fwd(k, ir1_0, ir1_1, do_norm);
    if constexpr (QK_F16) store_qk_f16(wb.f, reinterpret_cast<__half*>(qk1_v), q, k, base_row, n, F, h, lane, g, tig);
    else                  store_qk_f32(wb.f, reinterpret_cast<float*>(qk1_v),  q, k, base_row, n, F, h, lane, g, tig);

    proj_mm32_f16_fwd<USE_X3>(q, ahi, alo, smW_hi + 64 * JSTR_H, smW_lo + 64 * JSTR_H, lane);
    if constexpr (V_F16) {
      __half* v1_h = reinterpret_cast<__half*>(v1_v);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c = nt * 8 + 2 * tig;
        *reinterpret_cast<uint32_t*>(&wb.h.hi[g][c])     = pack_h2_proj(q[nt][0], q[nt][1]);
        *reinterpret_cast<uint32_t*>(&wb.h.hi[g + 8][c]) = pack_h2_proj(q[nt][2], q[nt][3]);
      }
      __syncwarp();
      const int rr0 = lane >> 2, c8 = (lane & 3) << 3;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int rr = kk * 8 + rr0, gr = base_row + rr;
        if (gr < n)
          *reinterpret_cast<uint4*>(v1_h + (size_t)gr * F + h * 32 + c8) =
              *reinterpret_cast<const uint4*>(&wb.h.hi[rr][c8]);
      }
      __syncwarp();
    } else {
      float* v1_f = reinterpret_cast<float*>(v1_v);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c = nt * 8 + 2 * tig;
        *reinterpret_cast<float2*>(&wb.f[g][c])     = make_float2(q[nt][0], q[nt][1]);
        *reinterpret_cast<float2*>(&wb.f[g + 8][c]) = make_float2(q[nt][2], q[nt][3]);
      }
      __syncwarp();
      const int rr0 = lane >> 3, c4 = (lane & 7) << 2;
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const int rr = kk * 4 + rr0, gr = base_row + rr;
        if (gr < n)
          *reinterpret_cast<float4*>(v1_f + (size_t)gr * F + h * 32 + c4) =
              *reinterpret_cast<const float4*>(&wb.f[rr][c4]);
      }
      __syncwarp();
    }

    proj_mm32_f16_fwd<USE_X3>(q, ahi, alo, smW_hi + 96 * JSTR_H,  smW_lo + 96 * JSTR_H,  lane); rmsnorm32_fwd(q, ir2_0, ir2_1, do_norm);
    proj_mm32_f16_fwd<USE_X3>(k, ahi, alo, smW_hi + 128 * JSTR_H, smW_lo + 128 * JSTR_H, lane); rmsnorm32_fwd(k, ir3_0, ir3_1, do_norm);
    if constexpr (QK_F16) store_qk_f16(wb.f, reinterpret_cast<__half*>(qk2_v), q, k, base_row, n, F, h, lane, g, tig);
    else                  store_qk_f32(wb.f, reinterpret_cast<float*>(qk2_v),  q, k, base_row, n, F, h, lane, g, tig);

    if (tig == 0) {
      if (v0) *reinterpret_cast<float4*>(inv_rms + ((size_t)r0 * nh + h) * 4) = make_float4(ir0_0, ir1_0, ir2_0, ir3_0);
      if (v1_ok) *reinterpret_cast<float4*>(inv_rms + ((size_t)r1 * nh + h) * 4) = make_float4(ir0_1, ir1_1, ir2_1, ir3_1);
    }
  }
}

template <bool USE_X3, bool DO_NORM_M, bool TAKE_K, bool QK_F16 = true>
__device__ __forceinline__ void proj_bwd_step_f16(
    float4 chi[4], float4 clo[4], ProjWarpBuf& wb, const void* sm_qk_v,
    const float* __restrict__ g_ptr, const __half* smW_hi_m, const __half* smW_lo_m,
    float ir0, float ir1, int base_row, int n, int F, int h, int lane, int g, int tig, int do_norm) {
  if constexpr (DO_NORM_M) {
    if (do_norm) {
      load_head32_f4(wb.f, g_ptr, base_row, n, F, h, lane);
      float gm[4][4], um[4][4];
      float d0 = 0.f, d1 = 0.f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c = nt * 8 + 2 * tig;
        const float2 f0 = *reinterpret_cast<const float2*>(&wb.f[g][c]);
        const float2 f1 = *reinterpret_cast<const float2*>(&wb.f[g + 8][c]);
        gm[nt][0] = f0.x; gm[nt][1] = f0.y; gm[nt][2] = f1.x; gm[nt][3] = f1.y;
        float u00, u01, u10, u11;
        if constexpr (QK_F16) {
          const auto sm_qkh = reinterpret_cast<const __half(*)[JSTR_QK_H]>(sm_qk_v);
          const int qk_off = (nt >> 1) * 32 + tig * 8 + (TAKE_K ? 4 : 0) + (nt & 1) * 2;
          const float2 q0 = __half22float2(*reinterpret_cast<const __half2*>(&sm_qkh[g][qk_off]));
          const float2 q1 = __half22float2(*reinterpret_cast<const __half2*>(&sm_qkh[g + 8][qk_off]));
          u00 = q0.x; u01 = q0.y; u10 = q1.x; u11 = q1.y;
        } else {
          const auto sm_qkf = reinterpret_cast<const float(*)[JSTR_QK]>(sm_qk_v);
          const float4 q0 = *reinterpret_cast<const float4*>(&sm_qkf[g][2 * c]);
          const float4 q1 = *reinterpret_cast<const float4*>(&sm_qkf[g + 8][2 * c]);
          u00 = TAKE_K ? q0.y : q0.x; u01 = TAKE_K ? q0.w : q0.z;
          u10 = TAKE_K ? q1.y : q1.x; u11 = TAKE_K ? q1.w : q1.z;
        }
        um[nt][0] = u00; um[nt][1] = u01; um[nt][2] = u10; um[nt][3] = u11;
        d0 = fmaf(f0.x, u00, fmaf(f0.y, u01, d0));
        d1 = fmaf(f1.x, u10, fmaf(f1.y, u11, d1));
      }
      const float k0 = sum4(d0) * INV_32, k1 = sum4(d1) * INV_32;
      __syncwarp();
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c = nt * 8 + 2 * tig;
        const float a00 = ir0 * (gm[nt][0] - um[nt][0] * k0), a01 = ir0 * (gm[nt][1] - um[nt][1] * k0);
        const float a10 = ir1 * (gm[nt][2] - um[nt][2] * k1), a11 = ir1 * (gm[nt][3] - um[nt][3] * k1);
        if constexpr (USE_X3) {
          uint32_t h0, l0, h1, l1;
          split_f16x2(a00, a01, h0, l0);
          split_f16x2(a10, a11, h1, l1);
          *reinterpret_cast<uint32_t*>(&wb.h.hi[g][c]) = h0;
          *reinterpret_cast<uint32_t*>(&wb.h.lo[g][c]) = l0;
          *reinterpret_cast<uint32_t*>(&wb.h.hi[g + 8][c]) = h1;
          *reinterpret_cast<uint32_t*>(&wb.h.lo[g + 8][c]) = l1;
        } else {
          const __half2 h0 = __floats2half2_rn(a00, a01), h1 = __floats2half2_rn(a10, a11);
          *reinterpret_cast<uint32_t*>(&wb.h.hi[g][c]) = *reinterpret_cast<const uint32_t*>(&h0);
          *reinterpret_cast<uint32_t*>(&wb.h.hi[g + 8][c]) = *reinterpret_cast<const uint32_t*>(&h1);
        }
      }
      __syncwarp();
    } else {
      load_head32_split_f16<USE_X3>(wb, g_ptr, base_row, n, F, h, lane);
    }
  } else {
    load_head32_split_f16<USE_X3>(wb, g_ptr, base_row, n, F, h, lane);
  }
  uint32_t ahi[2][4], alo[2][4];
  proj_load_a_f16<USE_X3>(ahi, alo, wb, lane);
  proj_mm32_f16_bwd_acc<USE_X3>(chi, clo, ahi, alo, smW_hi_m, smW_lo_m, lane);
}

template <bool USE_X3, bool QK_F16 = true>
__global__ void __launch_bounds__(JNW * 32, 2) fused_project_bwd_f16(
    const void *__restrict__ qk1_v, const void *__restrict__ qk2_v, const float *__restrict__ inv_rms,
    const float *__restrict__ gq1, const float *__restrict__ gk1, const float *__restrict__ gv1,
    const float *__restrict__ gq2, const float *__restrict__ gk2,
    const float *__restrict__ W_qkv, const float *__restrict__ gdx_add, float *__restrict__ gx_out,
    int n, int nh, int do_norm) {
  extern __shared__ uint8_t raw[];
  __half* smW_hi = reinterpret_cast<__half*>(raw);
  __half* smW_lo = USE_X3 ? (smW_hi + (size_t)160 * JSTR_H) : smW_hi;
  ProjWarpBuf* wbs = reinterpret_cast<ProjWarpBuf*>(smW_hi + (size_t)(USE_X3 ? 2 : 1) * 160 * JSTR_H);
  void* sm_qk_base = reinterpret_cast<void*>(wbs + JNW);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int h = (int)blockIdx.y, F = nh * 32;

  const float* Wh_glb = W_qkv + (size_t)h * 160 * 32;
  for (int idx = tid; idx < 160 * 32; idx += JNW * 32) {
    const int i = idx & 31, k = idx >> 5, m = k >> 5, kl = k & 31;
    const float v = Wh_glb[idx];
    const __half vh = __float2half_rn(v);
    smW_hi[(m * 32 + i) * JSTR_H + kl] = vh;
    if constexpr (USE_X3)
      smW_lo[(m * 32 + i) * JSTR_H + kl] = __float2half_rn((v - __half2float(vh)) * LO_SCALE);
  }
  __syncthreads();

  ProjWarpBuf& wb = wbs[warp];
  const int total_tiles = (n + JBT - 1) / JBT;
  for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const int base_row = tile * JBT + warp * 16, r0 = base_row + g, r1 = r0 + 8;
    const bool v0 = r0 < n, v1_ok = r1 < n;
    const float4 ir0_v = v0 ? __ldg(reinterpret_cast<const float4*>(inv_rms + ((size_t)r0 * nh + h) * 4)) : make_float4(1.f, 1.f, 1.f, 1.f);
    const float4 ir1_v = v1_ok ? __ldg(reinterpret_cast<const float4*>(inv_rms + ((size_t)r1 * nh + h) * 4)) : make_float4(1.f, 1.f, 1.f, 1.f);

    float4 chi[4], clo[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      chi[nt] = make_float4(0.f, 0.f, 0.f, 0.f);
      if constexpr (USE_X3) clo[nt] = make_float4(0.f, 0.f, 0.f, 0.f);
    }

    void* sm_qk_w = QK_F16 ? static_cast<void*>(reinterpret_cast<__half(*)[16][JSTR_QK_H]>(sm_qk_base)[warp])
                           : static_cast<void*>(reinterpret_cast<float(*)[16][JSTR_QK]>(sm_qk_base)[warp]);
    if (do_norm) {
      if constexpr (QK_F16) load_qk_f16_smem(reinterpret_cast<__half(*)[16][JSTR_QK_H]>(sm_qk_base)[warp], reinterpret_cast<const __half*>(qk1_v), base_row, n, F, h, lane);
      else                  load_qk_f32_smem(reinterpret_cast<float(*)[16][JSTR_QK]>(sm_qk_base)[warp],    reinterpret_cast<const float*>(qk1_v),  base_row, n, F, h, lane);
    }
    proj_bwd_step_f16<USE_X3, true,  false, QK_F16>(chi, clo, wb, sm_qk_w, gq1, smW_hi + 0 * JSTR_H,   smW_lo + 0 * JSTR_H,   ir0_v.x, ir1_v.x, base_row, n, F, h, lane, g, tig, do_norm);
    proj_bwd_step_f16<USE_X3, true,  true,  QK_F16>(chi, clo, wb, sm_qk_w, gk1, smW_hi + 32 * JSTR_H,  smW_lo + 32 * JSTR_H,  ir0_v.y, ir1_v.y, base_row, n, F, h, lane, g, tig, do_norm);
    proj_bwd_step_f16<USE_X3, false, false, QK_F16>(chi, clo, wb, sm_qk_w, gv1, smW_hi + 64 * JSTR_H,  smW_lo + 64 * JSTR_H,  1.f,     1.f,     base_row, n, F, h, lane, g, tig, do_norm);
    if (do_norm) {
      if constexpr (QK_F16) load_qk_f16_smem(reinterpret_cast<__half(*)[16][JSTR_QK_H]>(sm_qk_base)[warp], reinterpret_cast<const __half*>(qk2_v), base_row, n, F, h, lane);
      else                  load_qk_f32_smem(reinterpret_cast<float(*)[16][JSTR_QK]>(sm_qk_base)[warp],    reinterpret_cast<const float*>(qk2_v),  base_row, n, F, h, lane);
    }
    proj_bwd_step_f16<USE_X3, true,  false, QK_F16>(chi, clo, wb, sm_qk_w, gq2, smW_hi + 96 * JSTR_H,  smW_lo + 96 * JSTR_H,  ir0_v.z, ir1_v.z, base_row, n, F, h, lane, g, tig, do_norm);
    proj_bwd_step_f16<USE_X3, true,  true,  QK_F16>(chi, clo, wb, sm_qk_w, gk2, smW_hi + 128 * JSTR_H, smW_lo + 128 * JSTR_H, ir0_v.w, ir1_v.w, base_row, n, F, h, lane, g, tig, do_norm);

    __syncwarp();
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int c = nt * 8 + 2 * tig;
      if constexpr (USE_X3) {
        *reinterpret_cast<float2*>(&wb.f[g][c]) = make_float2(
            fmaf(clo[nt].x, INV_LO_SCALE, chi[nt].x), fmaf(clo[nt].y, INV_LO_SCALE, chi[nt].y));
        *reinterpret_cast<float2*>(&wb.f[g + 8][c]) = make_float2(
            fmaf(clo[nt].z, INV_LO_SCALE, chi[nt].z), fmaf(clo[nt].w, INV_LO_SCALE, chi[nt].w));
      } else {
        *reinterpret_cast<float2*>(&wb.f[g][c]) = make_float2(chi[nt].x, chi[nt].y);
        *reinterpret_cast<float2*>(&wb.f[g + 8][c]) = make_float2(chi[nt].z, chi[nt].w);
      }
    }
    __syncwarp();
    const int rr0 = lane >> 3, c4 = (lane & 7) << 2;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const int rr = kk * 4 + rr0, gr = base_row + rr;
      if (gr < n) {
        const size_t off = (size_t)gr * F + h * 32 + c4;
        const float4 s = *reinterpret_cast<const float4*>(&wb.f[rr][c4]);
        const float4 d = __ldg(reinterpret_cast<const float4*>(gdx_add + off));
        *reinterpret_cast<float4*>(gx_out + off) = make_float4(s.x + d.x, s.y + d.y, s.z + d.z, s.w + d.w);
      }
    }
    __syncwarp();
  }
}

template <bool USE_X3>
static ffi::Error FusedProjectFwdFP16QK16V16Impl(
    cudaStream_t stream, F32 xt, F32 W_qkv,
    ffi::ResultBuffer<ffi::F16> qk1, ffi::ResultBuffer<ffi::F16> v1, ffi::ResultBuffer<ffi::F16> qk2,
    RF32 inv_rms, int64_t nh, int64_t do_norm) {
  const int n = (int)xt.dimensions()[0];
  if (n <= 0) return ffi::Error::Success();
  const size_t smem = (size_t)(USE_X3 ? 2 : 1) * 160 * JSTR_H * sizeof(__half) + (size_t)JNW * sizeof(ProjWarpBuf);
  const int total_tiles = (n + JBT - 1) / JBT;
  const int gx = min(max(1, (USE_X3 ? 2 : 3) * num_sms() / (int)nh), total_tiles);
  fused_project_fwd_f16<USE_X3, true, true><<<dim3(gx, (unsigned)nh), JNW * 32, smem, stream>>>(
      xt.typed_data(), W_qkv.typed_data(),
      qk1->typed_data(), v1->typed_data(), qk2->typed_data(),
      inv_rms->typed_data(), n, (int)nh, (int)do_norm);
  return launch_status();
}

template <bool USE_X3>
static ffi::Error FusedProjectBwdFP16QK16Impl(
    cudaStream_t stream, F16Buf qk1, F16Buf qk2, F32 inv_rms, F32 gq1, F32 gk1, F32 gv1, F32 gq2, F32 gk2, F32 W_qkv,
    F32 gdx_add, RF32 gx_out, int64_t nh, int64_t do_norm) {
  const int n = (int)gq1.dimensions()[0];
  if (n <= 0) return ffi::Error::Success();
  const size_t smem = (size_t)(USE_X3 ? 2 : 1) * 160 * JSTR_H * sizeof(__half)
                    + (size_t)JNW * sizeof(ProjWarpBuf)
                    + (size_t)JNW * 16 * JSTR_QK_H * sizeof(__half);
  const int total_tiles = (n + JBT - 1) / JBT;
  const int gx = min(max(1, 2 * num_sms() / (int)nh), total_tiles);
  fused_project_bwd_f16<USE_X3, true><<<dim3(gx, (unsigned)nh), JNW * 32, smem, stream>>>(
      qk1.typed_data(), qk2.typed_data(),
      inv_rms.typed_data(), gq1.typed_data(), gk1.typed_data(), gv1.typed_data(),
      gq2.typed_data(), gk2.typed_data(), W_qkv.typed_data(), gdx_add.typed_data(), gx_out->typed_data(),
      n, (int)nh, (int)do_norm);
  return launch_status();
}

template <bool USE_X3>
static ffi::Error FusedProjectFwdFP16QK32V16Impl(
    cudaStream_t stream, F32 xt, F32 W_qkv,
    RF32 qk1, ffi::ResultBuffer<ffi::F16> v1, RF32 qk2,
    RF32 inv_rms, int64_t nh, int64_t do_norm) {
  const int n = (int)xt.dimensions()[0];
  if (n <= 0) return ffi::Error::Success();
  const size_t smem = (size_t)(USE_X3 ? 2 : 1) * 160 * JSTR_H * sizeof(__half) + (size_t)JNW * sizeof(ProjWarpBuf);
  const int total_tiles = (n + JBT - 1) / JBT;
  const int gx = min(max(1, (USE_X3 ? 2 : 3) * num_sms() / (int)nh), total_tiles);
  fused_project_fwd_f16<USE_X3, false, true><<<dim3(gx, (unsigned)nh), JNW * 32, smem, stream>>>(
      xt.typed_data(), W_qkv.typed_data(),
      qk1->typed_data(), v1->typed_data(), qk2->typed_data(),
      inv_rms->typed_data(), n, (int)nh, (int)do_norm);
  return launch_status();
}

template <bool USE_X3>
static ffi::Error FusedProjectBwdFP16QK32Impl(
    cudaStream_t stream, F32 qk1, F32 qk2, F32 inv_rms, F32 gq1, F32 gk1, F32 gv1, F32 gq2, F32 gk2, F32 W_qkv,
    F32 gdx_add, RF32 gx_out, int64_t nh, int64_t do_norm) {
  const int n = (int)gq1.dimensions()[0];
  if (n <= 0) return ffi::Error::Success();
  const size_t smem = (size_t)(USE_X3 ? 2 : 1) * 160 * JSTR_H * sizeof(__half)
                    + (size_t)JNW * sizeof(ProjWarpBuf)
                    + (size_t)JNW * 16 * JSTR_QK * sizeof(float);
  const int total_tiles = (n + JBT - 1) / JBT;
  const int gx = min(max(1, 2 * num_sms() / (int)nh), total_tiles);
  fused_project_bwd_f16<USE_X3, false><<<dim3(gx, (unsigned)nh), JNW * 32, smem, stream>>>(
      qk1.typed_data(), qk2.typed_data(),
      inv_rms.typed_data(), gq1.typed_data(), gk1.typed_data(), gv1.typed_data(),
      gq2.typed_data(), gk2.typed_data(), W_qkv.typed_data(), gdx_add.typed_data(), gx_out->typed_data(),
      n, (int)nh, (int)do_norm);
  return launch_status();
}

}  // namespace post_proj

extern "C" void PostSmemSizes(int* out) {
  using namespace post_proj;
  auto mx = [](int a, int b) { return a > b ? a : b; };
  const int pjf = (int)((160 * JSTR + JNW * 16 * JSTR) * sizeof(float));
  const int pjb = (int)((160 * JSTR + JNW * 16 * (JSTR + JSTR_QK)) * sizeof(float));
  const int pjb16_x3 = (int)(2 * 160 * JSTR_H * sizeof(__half) + JNW * sizeof(ProjWarpBuf) + JNW * 16 * JSTR_QK_H * sizeof(__half));
  const int pjb16_qk32 = (int)(2 * 160 * JSTR_H * sizeof(__half) + JNW * sizeof(ProjWarpBuf) + JNW * 16 * JSTR_QK * sizeof(float));
  const int p128 = mx((int)sizeof(PostFwdSmem), mx((int)sizeof(PostBwdSmem), (int)sizeof(PostBwdSavedSmem)));
  int p256 = mx((int)sizeof(Post256S1Smem), (int)sizeof(Post256S2FwdSmem));
  p256 = mx(p256, mx((int)sizeof(Post256S3FwdSmem), (int)sizeof(Post256S3BwdSmem)));
  p256 = mx(p256, (int)sizeof(Post256S2BwdSmem));
  const int h128 = mx((int)sizeof(Heads128FwdSmem), (int)sizeof(Heads128BwdSmem));
  const int h256 = mx((int)sizeof(Heads256FwdSmem), (int)sizeof(Heads256BwdSmem));
  int pv2 = mx((int)sizeof(PostFwdV2SmemT<4>), (int)sizeof(PostBwdV2SmemT<4>));
  pv2 = mx(pv2, mx((int)sizeof(HeadsFwdSmemT<4>), (int)sizeof(HeadsSmemT<4>)));
  pv2 = mx(pv2, mx((int)sizeof(PostFwdV2_256SmemT<2>), (int)sizeof(PostBwdV2_256SmemT<2>)));
  pv2 = mx(pv2, mx((int)sizeof(HeadsFwd256V2SmemT<2>), (int)sizeof(HeadsBwd256V2SmemT<2>)));
  out[0] = mx(mx(pjf, pjb), mx(pjb16_x3, pjb16_qk32));
  out[1] = p128;
  out[2] = p256;
  out[3] = h128;
  out[4] = h256;
  out[5] = pv2;
}

extern "C" int InitPostSmem(int dev) {
  using namespace post_proj;
  DeviceGuard guard(dev);
  if (guard.err != cudaSuccess) return (int)guard.err;
  cudaError_t err = cudaSuccess;
  const int pf_smem = (int)sizeof(PostFwdSmem);
  const int pb_smem = (int)sizeof(PostBwdSmem);
  const int pfv2_4 = (int)sizeof(PostFwdV2SmemT<4>);
  const int pbv2_4 = (int)sizeof(PostBwdV2SmemT<4>);
  const int hdf_4 = (int)sizeof(HeadsFwdSmemT<4>);
  const int hd_4 = (int)sizeof(HeadsSmemT<4>);
  const int pfv2_256 = (int)sizeof(PostFwdV2_256SmemT<2>);
  const int pbv2_256 = (int)sizeof(PostBwdV2_256SmemT<2>);
  const int hdf_256 = (int)sizeof(HeadsFwd256V2SmemT<2>);
  const int hdb_256 = (int)sizeof(HeadsBwd256V2SmemT<2>);
  const int hf128_smem = (int)sizeof(Heads128FwdSmem);
  const int hb128_smem = (int)sizeof(Heads128BwdSmem);
  const int p2s1_smem = (int)sizeof(Post256S1Smem);
  const int p2s2f_smem = (int)sizeof(Post256S2FwdSmem);
  const int p2s3f_smem = (int)sizeof(Post256S3FwdSmem);
  const int p2s3b_smem = (int)sizeof(Post256S3BwdSmem);
  const int p2s2b_smem = (int)sizeof(Post256S2BwdSmem);
  const int hf256_smem = (int)sizeof(Heads256FwdSmem);
  const int hb256_smem = (int)sizeof(Heads256BwdSmem);
  const int pjf_smem = (int)((160 * JSTR + JNW * 16 * JSTR) * sizeof(float));
  const int pjb_smem = (int)((160 * JSTR + JNW * 16 * (JSTR + JSTR_QK)) * sizeof(float));
  const int pjf16_x3_smem = (int)(2 * 160 * JSTR_H * sizeof(__half) + JNW * sizeof(ProjWarpBuf));
  const int pjb16_x3_smem = (int)(2 * 160 * JSTR_H * sizeof(__half) + JNW * sizeof(ProjWarpBuf) + JNW * 16 * JSTR_QK_H * sizeof(__half));
  const int pjb16_qk32_smem = (int)(2 * 160 * JSTR_H * sizeof(__half) + JNW * sizeof(ProjWarpBuf) + JNW * 16 * JSTR_QK * sizeof(float));
  const int pb_saved_smem = (int)sizeof(PostBwdSavedSmem);
  const int pfv2_256_panel = (int)sizeof(PostFwdV2_256PanelSmem);
  const int pbv2_256_panel = (int)sizeof(PostBwdV2_256PanelSmem);
  int max_optin = 0;
  cudaError_t e = cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, guard.target);
  if (e != cudaSuccess) return (int)e;
  if (guard.target >= 0 && guard.target < 64)
    g_max_smem_optin[guard.target].store(max_optin, std::memory_order_relaxed);
  const int pfv2_w4 = (int)(align128(sizeof(PostFwdV2SmemT<6>)) + (size_t)4 * PF * PF * sizeof(__half));
  const int pfv2_w5 = (int)(align128(sizeof(PostFwdV2SmemT<6>)) + (size_t)5 * PF * PF * sizeof(__half));
  const int pbv2_w4 = (int)(align128(sizeof(PostBwdV2SmemT<6>)) + (size_t)4 * PF * PF * sizeof(__half));
  const int pbv2_w5 = (int)(align128(sizeof(PostBwdV2SmemT<6>)) + (size_t)5 * PF * PF * sizeof(__half));
  const int hdf_w5  = (int)(align128(sizeof(HeadsFwdSmemT<4>))  + (size_t)5 * PF * PF * sizeof(__half));
  const int hdb_w5  = (int)(align128(sizeof(HeadsSmemT<6>))     + (size_t)5 * PF * PF * sizeof(__half));
  struct Entry { const void* fn; int req; };
  const Entry entries[] = {
      {(const void*)fused_project_fwd_f32<true, false>,          pjf_smem},
      {(const void*)fused_project_bwd_f32<true, false>,          pjb_smem},
      {(const void*)fused_project_fwd_f16<true, true, true>,     pjf16_x3_smem},
      {(const void*)fused_project_bwd_f16<true, true>,           pjb16_x3_smem},
      {(const void*)fused_project_fwd_f16<true, false, true>,    pjf16_x3_smem},
      {(const void*)fused_project_bwd_f16<true, false>,          pjb16_qk32_smem},
#if VF == 128
      {(const void*)fused_post_fwd_f128<true,  true>,            pf_smem},
      {(const void*)fused_post_fwd_f128<true,  false>,           pf_smem},
      {(const void*)fused_post_bwd_f128<true,  true>,            pb_smem},
      {(const void*)fused_post_bwd_f128<true,  false>,           pb_smem},
      {(const void*)fused_post_fwd_v2_f128<true,  false, 6, true>, pfv2_w4},
      {(const void*)fused_post_fwd_v2_f128<false, true,  6, true>, pfv2_w5},
      {(const void*)fused_post_fwd_v2_f128<false, false, 6, true>, pfv2_w5},
      {(const void*)fused_post_bwd_v2_f128<true,  false, 6, true>, pbv2_w4},
      {(const void*)fused_post_bwd_v2_f128<false, false, 6, true>, pbv2_w5},
      {(const void*)fused_post_bwd_v2_f128<true,  true,  6, true>, pbv2_w4},
      {(const void*)fused_post_bwd_v2_f128<false, true,  6, true>, pbv2_w5},
      {(const void*)fused_heads_fwd_f128<4, true>,               hdf_w5},
      {(const void*)fused_heads_bwd_f128<6, true>,               hdb_w5},
      {(const void*)fused_post_fwd_v2_f128<true,  false, 4>,     pfv2_4},
      {(const void*)fused_post_fwd_v2_f128<false, true,  4>,     pfv2_4},
      {(const void*)fused_post_fwd_v2_f128<false, false, 4>,     pfv2_4},
      {(const void*)fused_post_bwd_v2_f128<true,  false, 4>,     pbv2_4},
      {(const void*)fused_post_bwd_v2_f128<false, false, 4>,     pbv2_4},
      {(const void*)fused_post_bwd_v2_f128<true,  true,  4>,     pbv2_4},
      {(const void*)fused_post_bwd_v2_f128<false, true,  4>,     pbv2_4},
      {(const void*)fused_heads_fwd_f128<4>,                     hdf_4},
      {(const void*)fused_heads_bwd_f128<4>,                     hd_4},
      {(const void*)heads128_fwd,                                hf128_smem},
      {(const void*)heads128_bwd,                                hb128_smem},
      {(const void*)fused_post_fwd_saved_f128<true>,             pf_smem},
      {(const void*)fused_post_bwd_saved_f128<true, false>,      pb_saved_smem},
      {(const void*)fused_post_bwd_saved_f128<true, true>,       pb_saved_smem},
#endif
#if VF == 256
      {(const void*)fused_post_fwd_v2_f256<true,  false, 2>,     pfv2_256},
      {(const void*)fused_post_fwd_v2_f256<false, true,  2>,     pfv2_256},
      {(const void*)fused_post_fwd_v2_f256<false, false, 2>,     pfv2_256},
      {(const void*)fused_post_bwd_v2_f256<true,  false, 2>,     pbv2_256},
      {(const void*)fused_post_bwd_v2_f256<false, false, 2>,     pbv2_256},
      {(const void*)fused_post_bwd_v2_f256<true,  true,  2>,     pbv2_256},
      {(const void*)fused_post_bwd_v2_f256<false, true,  2>,     pbv2_256},
      {(const void*)fused_heads_fwd_v2_f256<2>,                  hdf_256},
      {(const void*)fused_heads_bwd_v2_f256<2>,                  hdb_256},
      {(const void*)post256_fwd_s1<true>,                        p2s1_smem},
      {(const void*)post256_fwd_s1<false>,                       p2s1_smem},
      {(const void*)post256_fwd_s2<true>,                        p2s2f_smem},
      {(const void*)post256_fwd_s2<false>,                       p2s2f_smem},
      {(const void*)post256_fwd_s3,                              p2s3f_smem},
      {(const void*)post256_bwd_s3,                              p2s3b_smem},
      {(const void*)post256_bwd_s2,                              p2s2b_smem},
      {(const void*)post256_bwd_s1<true>,                        p2s1_smem},
      {(const void*)post256_bwd_s1<false>,                       p2s1_smem},
      {(const void*)heads256_fwd,                                hf256_smem},
      {(const void*)heads256_bwd_stage<0>,                       hb256_smem},
      {(const void*)heads256_bwd_stage<1>,                       hb256_smem},
      {(const void*)heads256_bwd_stage<2>,                       hb256_smem},
      {(const void*)fused_post_fwd_v2_f256_panel<true,  false>,  pfv2_256_panel},
      {(const void*)fused_post_fwd_v2_f256_panel<false, true>,   pfv2_256_panel},
      {(const void*)fused_post_fwd_v2_f256_panel<false, false>,  pfv2_256_panel},
      {(const void*)fused_post_bwd_v2_f256_panel<true,  false>,  pbv2_256_panel},
      {(const void*)fused_post_bwd_v2_f256_panel<false, false>,  pbv2_256_panel},
      {(const void*)fused_post_bwd_v2_f256_panel<true,  true>,   pbv2_256_panel},
      {(const void*)fused_post_bwd_v2_f256_panel<false, true>,   pbv2_256_panel},
#endif
  };
  for (const auto& en : entries) {
    if (en.req > 49152 && en.req <= max_optin) {
      cudaError_t r = cudaFuncSetAttribute(en.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, en.req);
      if (err == cudaSuccess && r != cudaSuccess) err = r;
    }
  }
  return (int)err;
}

using F16Arg = ffi::Buffer<ffi::F16>;

#define POST_FWD_BIND()                                                                                   \
  ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()                                               \
      .Arg<F32>().Arg<F32>().Arg<F16Arg>().Arg<F16Arg>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()      \
      .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<S32>().Arg<F32>().Ret<F32>().Ret<F32>()            \
      .Attr<int64_t>("ln1").Attr<int64_t>("ln2").Attr<int64_t>("rms_norm")                                \
      .Attr<double>("ev_cap_pre").Attr<double>("ev_cap_post").Attr<double>("ev_cap_w")

#define POST_BWD_BIND()                                                                                   \
  ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()                                               \
      .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F16Arg>().Arg<F16Arg>().Arg<F32>().Arg<F32>()      \
      .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<S32>().Arg<F32>()            \
      .Ret<F32>().Ret<F32>().Attr<int64_t>("ln1").Attr<int64_t>("ln2").Attr<int64_t>("rms_norm")          \
      .Attr<double>("ev_cap_pre").Attr<double>("ev_cap_post").Attr<double>("ev_cap_w")

#define POST_FWD_V2_BIND()                                                                                \
  ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()                                               \
      .Arg<F32>().Arg<F32>().Arg<F16Arg>().Arg<F16Arg>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()      \
      .Arg<S32>().Arg<F32>().Arg<S32>().Arg<F32>()                                                        \
      .Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>()                                  \
      .Attr<int64_t>("skip_wxs").Attr<int64_t>("fuse_xin").Attr<double>("res_lam").Attr<double>("x0_lam") \
      .Attr<double>("ev_cap_pre").Attr<double>("ev_cap_post").Attr<double>("ev_cap_w")

#define POST_BWD_V2_BIND()                                                                                \
  ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()                                               \
      .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()                       \
      .Arg<F16Arg>().Arg<F16Arg>().Arg<F32>().Arg<S32>().Arg<F32>()                                       \
      .Ret<F32>().Ret<F32>().Attr<int64_t>("skip_wxs").Attr<double>("res_scale")                          \
      .Attr<double>("ev_cap_pre").Attr<double>("ev_cap_post").Attr<double>("ev_cap_w")

#define POST_BWD_V2_G16_BIND()                                                                            \
  ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()                                               \
      .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()                       \
      .Arg<F16Arg>().Arg<F16Arg>().Arg<F32>().Arg<S32>().Arg<F32>()                                       \
      .Ret<F32>().Ret<F16Arg>().Ret<F32>().Attr<int64_t>("skip_wxs").Attr<double>("res_scale")            \
      .Attr<double>("ev_cap_pre").Attr<double>("ev_cap_post").Attr<double>("ev_cap_w")

#define HEADS_FWD_BIND()                                                                                  \
  ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()                                               \
      .Arg<F32>().Arg<F32>().Arg<S32>().Arg<F16Arg>().Arg<F16Arg>()                                       \
      .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()            \
      .Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>()

#define HEADS_BWD_BIND()                                                                                  \
  ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()                                               \
      .Arg<F32>().Arg<F32>().Arg<S32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()                       \
      .Arg<F16Arg>().Arg<F16Arg>().Arg<F32>().Arg<F32>().Arg<F32>()                                       \
      .Ret<F32>().Ret<F32>().Attr<int64_t>("do_disp")

#define PROJ_FWD_QK16_V16_BIND()                                                                          \
  ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<F32>().Arg<F32>()                         \
      .Ret<F16Arg>().Ret<F16Arg>().Ret<F16Arg>().Ret<F32>().Attr<int64_t>("nh").Attr<int64_t>("do_norm")

#define PROJ_BWD_QK16_BIND()                                                                              \
  ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()                                               \
      .Arg<F16Arg>().Arg<F16Arg>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>() \
      .Ret<F32>().Attr<int64_t>("nh").Attr<int64_t>("do_norm")

#if VF == 128
SO3LR_FFI_HANDLER(FusedPostFwdFP16X3, post_proj::FusedPostFwdImpl<true>, POST_FWD_BIND());
SO3LR_FFI_HANDLER(FusedPostBwdFP16X3, post_proj::FusedPostBwdImpl<true>, POST_BWD_BIND());
SO3LR_FFI_HANDLER(FusedPostFwdSavedFP16X3, post_proj::FusedPostFwdSavedImpl<true>,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F32>().Arg<F32>().Arg<F16Arg>().Arg<F16Arg>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<S32>().Arg<F32>()
        .Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>()
        .Attr<int64_t>("ln1").Attr<int64_t>("ln2").Attr<int64_t>("rms_norm")
        .Attr<double>("ev_cap_pre").Attr<double>("ev_cap_post").Attr<double>("ev_cap_w"));
SO3LR_FFI_HANDLER(FusedPostBwdSavedFP16X3, post_proj::FusedPostBwdSavedImpl<true>,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Arg<F16Arg>().Arg<F16Arg>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<S32>().Arg<F32>()
        .Ret<F32>().Ret<F32>()
        .Attr<int64_t>("ln1").Attr<int64_t>("ln2").Attr<int64_t>("rms_norm")
        .Attr<double>("ev_cap_pre").Attr<double>("ev_cap_post").Attr<double>("ev_cap_w"));
SO3LR_FFI_HANDLER(FusedPostBwdSavedFP16X3_G16, post_proj::FusedPostBwdSavedG16Impl<true>,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Arg<F16Arg>().Arg<F16Arg>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<S32>().Arg<F32>()
        .Ret<F32>().Ret<F16Arg>().Ret<F32>()
        .Attr<int64_t>("ln1").Attr<int64_t>("ln2").Attr<int64_t>("rms_norm")
        .Attr<double>("ev_cap_pre").Attr<double>("ev_cap_post").Attr<double>("ev_cap_w"));

SO3LR_FFI_HANDLER(FusedPostFwdV2FP16X3, post_proj::FusedPostFwdV2Impl, POST_FWD_V2_BIND());
SO3LR_FFI_HANDLER(FusedPostBwdV2FP16X3, post_proj::FusedPostBwdV2Impl, POST_BWD_V2_BIND());
SO3LR_FFI_HANDLER(FusedPostBwdV2FP16X3_G16, post_proj::FusedPostBwdV2G16Impl, POST_BWD_V2_G16_BIND());
SO3LR_FFI_HANDLER(FusedHeadsFwdFP16X3, post_proj::FusedHeadsFwdImpl, HEADS_FWD_BIND());
SO3LR_FFI_HANDLER(FusedHeadsBwdFP16X3, post_proj::FusedHeadsBwdImpl, HEADS_BWD_BIND());
SO3LR_FFI_HANDLER(FusedHeadsFwd128, post_proj::FusedHeadsFwd128Impl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F32>().Arg<S32>().Arg<F16Arg>().Arg<F16Arg>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>());
SO3LR_FFI_HANDLER(FusedHeadsBwd128, post_proj::FusedHeadsBwd128Impl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F32>().Arg<S32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Arg<F16Arg>().Arg<F16Arg>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Ret<F32>());
#endif

#if VF == 256
SO3LR_FFI_HANDLER(FusedPostFwdV2_256_FP16X3, post_proj::FusedPostFwdV2_256Impl, POST_FWD_V2_BIND());
SO3LR_FFI_HANDLER(FusedPostBwdV2_256_FP16X3, post_proj::FusedPostBwdV2_256Impl, POST_BWD_V2_BIND());
SO3LR_FFI_HANDLER(FusedPostBwdV2_256_FP16X3_G16, post_proj::FusedPostBwdV2_256G16Impl, POST_BWD_V2_G16_BIND());
SO3LR_FFI_HANDLER(FusedHeadsFwdV2_256_FP16X3, post_proj::FusedHeadsFwdV2_256Impl, HEADS_FWD_BIND());
SO3LR_FFI_HANDLER(FusedHeadsBwdV2_256_FP16X3, post_proj::FusedHeadsBwdV2_256Impl, HEADS_BWD_BIND());

SO3LR_FFI_HANDLER(FusedPostFwd256, post_proj::FusedPostFwd256Impl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F32>().Arg<F32>().Arg<F16Arg>().Arg<F16Arg>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<S32>().Arg<F32>()
        .Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>()
        .Attr<int64_t>("ln1").Attr<int64_t>("ln2").Attr<int64_t>("rms_norm")
        .Attr<double>("ev_cap_pre").Attr<double>("ev_cap_post").Attr<double>("ev_cap_w"));
SO3LR_FFI_HANDLER(FusedPostBwd256, post_proj::FusedPostBwd256Impl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Arg<F16Arg>().Arg<F16Arg>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<S32>().Arg<F32>()
        .Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>()
        .Attr<int64_t>("ln1").Attr<int64_t>("ln2").Attr<int64_t>("rms_norm")
        .Attr<double>("ev_cap_pre").Attr<double>("ev_cap_post").Attr<double>("ev_cap_w"));
SO3LR_FFI_HANDLER(FusedHeadsFwd256, post_proj::FusedHeadsFwd256Impl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F32>().Arg<S32>().Arg<F16Arg>().Arg<F16Arg>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>());
SO3LR_FFI_HANDLER(FusedHeadsBwd256, post_proj::FusedHeadsBwd256Impl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F32>().Arg<S32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Arg<F16Arg>().Arg<F16Arg>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Ret<F32>().Attr<int64_t>("do_disp"));
#endif

SO3LR_FFI_HANDLER(FusedProjectFwdTF32X3_F32, post_proj::FusedProjectFwdF32Impl<true>,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<F32>().Arg<F32>()
        .Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>()
        .Attr<int64_t>("nh").Attr<int64_t>("do_norm"));

SO3LR_FFI_HANDLER(FusedProjectBwdTF32X3_F32, post_proj::FusedProjectBwdF32Impl<true>,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Ret<F32>().Attr<int64_t>("nh").Attr<int64_t>("do_norm"));

SO3LR_FFI_HANDLER(FusedProjectFwdFP16X3_QK16_V16, post_proj::FusedProjectFwdFP16QK16V16Impl<true>, PROJ_FWD_QK16_V16_BIND());
SO3LR_FFI_HANDLER(FusedProjectBwdFP16X3_QK16, post_proj::FusedProjectBwdFP16QK16Impl<true>, PROJ_BWD_QK16_BIND());
SO3LR_FFI_HANDLER(FusedProjectFwdFP16X3_QK32_V16, post_proj::FusedProjectFwdFP16QK32V16Impl<true>,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<F32>().Arg<F32>()
        .Ret<F32>().Ret<F16Arg>().Ret<F32>().Ret<F32>().Attr<int64_t>("nh").Attr<int64_t>("do_norm"));
SO3LR_FFI_HANDLER(FusedProjectBwdFP16X3_QK32, post_proj::FusedProjectBwdFP16QK32Impl<true>,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Ret<F32>().Attr<int64_t>("nh").Attr<int64_t>("do_norm"));
