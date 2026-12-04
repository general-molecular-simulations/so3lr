// Fused Tensor-Core per-atom kernels for FlashSO3LR (sm_90a / sm_80+):
//   1. FusedPostFwd/Bwd (F=128, FP16x3 = 22-bit mantissa on 989 TFLOP/s m16n8k16.f16):
//      W1_hi, W2_hi, Wxs_hi pinned once per CTA in SMEM (0 weight reloads, 0 __syncthreads() in loop);
//      W_lo pre-packed into coalesced uint4 L1 bursts; Acc16 named scalar accumulators -> 0 B stack/spills!
//   2. FusedProjectFwd/Bwd (NH=4 or NH=8, TF32 / TF32x3, F16 output): fuses 5x per-head
//      projections + 4x QK RMSNorm + interleaved (q,k) FP16 packing with full FP32 dynamic range.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "ffi_common.cuh"

namespace post_proj {

constexpr float EPS = 1.0e-6f;
constexpr float LO_SCALE = 2048.f;
constexpr float INV_LO_SCALE = 1.f / 2048.f;

__device__ __forceinline__ void split_f16x2(float a, float b, uint32_t& hi, uint32_t& lo) {
  const float ac = fminf(fmaxf(a, -65504.f), 65504.f);
  const float bc = fminf(fmaxf(b, -65504.f), 65504.f);
  const __half2 h = __floats2half2_rn(ac, bc);
  const float2 hf = __half22float2(h);
  const __half2 l = __floats2half2_rn((ac - hf.x) * LO_SCALE, (bc - hf.y) * LO_SCALE);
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
__device__ __forceinline__ uint32_t tlo(float x) { return __float_as_uint(x); }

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
};

constexpr int PF = 128;
constexpr int PKT = PF / 16;     // 8 K-tiles (m16n8k16)
constexpr int PSTR = PF + 8;     // 136 halfs (272 B -> 16B aligned, bank-conflict-free)
constexpr int PND = 4;
constexpr int PM = 24;
constexpr int PNW_F = 8;         // 8 warps = 128 rows/tile -> ~196 KB SMEM
constexpr int PBT_F = PNW_F * 16;
constexpr int PNW_B = 6;         // 6 warps = 96 rows/tile -> ~217 KB SMEM
constexpr int PBT_B = PNW_B * 16;
constexpr float INV_PF = 1.f / (float)PF;

struct alignas(16) WarpBuf128 {
  __half hi[16][PSTR];
  __half lo[16][PSTR];
};

struct PostFwdSmem {
  __half W1_T[PF][PSTR], W2_T[PF][PSTR], Wxs_T[PF][PSTR];
  WarpBuf128 wb[PNW_F];
  float ev[PBT_F][PM], l0[PBT_F][PND], eu[PBT_F][PND];
  float b1[PF], b2[PF], bs[PF];
  float Wes[PND][PF], Wxe[PF][PND], Wee[PND][PND], be[PND];
  float ln1_s[PF], ln1_b[PF], ln2_s[PF], ln2_b[PF], cdeg[PND];
  int mdeg[PM];
};

struct PostBwdSmem {
  __half W1_T[PF][PSTR], W2_T[PF][PSTR], Wxs_T[PF][PSTR];
  WarpBuf128 wb[PNW_B];
  float sm_z1[PBT_B][PF], l0[PBT_B][PND], geu[PBT_B][PND], eu[PBT_B][PND], gl0[PBT_B][PND];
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

template <bool USE_X3, bool TRANS>
__device__ __forceinline__ void mm_wb_f128(
    Acc16& out, const WarpBuf128& wb, const __half W_hi[PF][PSTR],
    const __half* __restrict__ W_lo_ptr, int lane) {
  for_acc16(out, [&](int, float4& v) { v = make_float4(0.f, 0.f, 0.f, 0.f); });
  if constexpr (USE_X3) {
    const uint4* wlo_base = reinterpret_cast<const uint4*>(W_lo_ptr);
#pragma unroll 1
    for (int kt = 0; kt < PKT; ++kt) {
      uint32_t ahi[4], alo[4];
      ldm_a4_f16(ahi, &wb.hi[0][kt * 16], PSTR, lane);
      ldm_a4_f16(alo, &wb.lo[0][kt * 16], PSTR, lane);
      const uint4* wlo_kt = wlo_base + kt * (8 * 32) + lane;
      for_acc16_pair(out, [&](int nt2, float4& v0, float4& v1) {
        uint32_t bhi[4];
        if constexpr (!TRANS) ldm_b4_f16(bhi, &W_hi[nt2 * 8][kt * 16], PSTR, lane);
        else ldm_b4_f16_trans(bhi, &W_hi[kt * 16][nt2 * 8], PSTR, lane);
        const uint4 bl = __ldg(wlo_kt + (nt2 >> 1) * 32);
        mma_f16_4(v0, alo, bhi[0], bhi[1]); mma_f16_4(v1, alo, bhi[2], bhi[3]);
        mma_f16_4(v0, ahi, bl.x, bl.y);     mma_f16_4(v1, ahi, bl.z, bl.w);
      });
    }
    for_acc16(out, [&](int, float4& v) {
      v.x *= INV_LO_SCALE; v.y *= INV_LO_SCALE; v.z *= INV_LO_SCALE; v.w *= INV_LO_SCALE;
    });
  }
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

    for (int i = lane; i < 16 * PM; i += 32) {
      const int rr = i / PM, mm = i % PM, gr = base_row + rr;
      sm.ev[warp * 16 + rr][mm] = (gr < p.n) ? __ldg(p.ev1 + (size_t)gr * PM + mm) : 0.f;
    }
    __syncwarp();
    if (tig == 0) {
      float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
      for (int m = 0; m < PM; ++m) {
        const int d = sm.mdeg[m];
        const float e0s = sm.ev[lr0][m] * sm.ev[lr0][m], e1s = sm.ev[lr1][m] * sm.ev[lr1][m];
        if (d == 0) { a0 += e0s; b0 += e1s; } else if (d == 1) { a1 += e0s; b1 += e1s; }
        else if (d == 2) { a2 += e0s; b2 += e1s; } else { a3 += e0s; b3 += e1s; }
      }
      sm.l0[lr0][0] = a0 * sm.cdeg[0]; sm.l0[lr1][0] = b0 * sm.cdeg[0];
      sm.l0[lr0][1] = a1 * sm.cdeg[1]; sm.l0[lr1][1] = b1 * sm.cdeg[1];
      sm.l0[lr0][2] = a2 * sm.cdeg[2]; sm.l0[lr1][2] = b2 * sm.cdeg[2];
      sm.l0[lr0][3] = a3 * sm.cdeg[3]; sm.l0[lr1][3] = b3 * sm.cdeg[3];
    }

    Acc16 c;
    float ln1_ir0, ln1_ir1, ln1_m0, ln1_m1;
    load_acc_f2(c, x1_r0, x1_r1, v0, v1);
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

    // 3. Exchange eu -> y_ev
    compute_eu(c, sm, lr0, lr1, tig);
    if (tig == 0) {
      if (v0) {
        float* dst = p.y_ev + (size_t)r0 * PM;
        for (int m = 0; m < PM; ++m) dst[m] = sm.ev[lr0][m] * (1.f + sm.eu[lr0][sm.mdeg[m]]);
      }
      if (v1) {
        float* dst = p.y_ev + (size_t)r1 * PM;
        for (int m = 0; m < PM; ++m) dst[m] = sm.ev[lr1][m] * (1.f + sm.eu[lr1][sm.mdeg[m]]);
      }
    }

    // 4. x_out = x_mlp + x_mlp @ Wxs + bs + l0 @ Wes -> LN2 -> y_x
    store_acc_wb<USE_X3>(wb, g, tig, c);
    mm_wb_f128<USE_X3, false>(c, wb, sm.Wxs_T, Wxs_lo, lane);
    add_exchange_s<USE_X3>(c, wb, sm, lr0, lr1, g, tig);
    if constexpr (!TAURI_FAST) {
      float dummy0, dummy1, dm0, dm1;
      apply_norm_fwd<false, false>(c, sm.ln2_s, sm.ln2_b, p.ln2, p.rms_norm, tig, dummy0, dummy1, dm0, dm1);
    }
    store_acc_f2(c, p.y_x + (size_t)r0 * PF + 2 * tig, p.y_x + (size_t)r1 * PF + 2 * tig, v0, v1);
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
  float (*z1_w)[PF] = &sm.sm_z1[warp * 16];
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
        sm.l0[lr0][0] = la0 * sm.cdeg[0]; sm.l0[lr1][0] = lb0 * sm.cdeg[0];
        sm.l0[lr0][1] = la1 * sm.cdeg[1]; sm.l0[lr1][1] = lb1 * sm.cdeg[1];
        sm.l0[lr0][2] = la2 * sm.cdeg[2]; sm.l0[lr1][2] = lb2 * sm.cdeg[2];
        sm.l0[lr0][3] = la3 * sm.cdeg[3]; sm.l0[lr1][3] = lb3 * sm.cdeg[3];
        sm.geu[lr0][0] = ga0; sm.geu[lr1][0] = gb0; sm.geu[lr0][1] = ga1; sm.geu[lr1][1] = gb1;
        sm.geu[lr0][2] = ga2; sm.geu[lr1][2] = gb2; sm.geu[lr0][3] = ga3; sm.geu[lr1][3] = gb3;
      }
    }

    Acc16 c;
    float ln1_ir0, ln1_ir1, ln1_m0, ln1_m1;
    load_acc_f2(c, x1_r0, x1_r1, v0, v1);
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
      load_acc_f2(c, gx_r0, gx_r1, v0, v1);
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
      if (p.rms_norm) {
        const float ir0 = rsqrtf(s0 + EPS), ir1 = rsqrtf(s1 + EPS);
        float d0 = 0.f, d1 = 0.f;
        for_acc16(c, [&](int nt, const float4& v) {
          const float2 g0 = ldg_f2(gx_r0 + nt * 8, v0), g1 = ldg_f2(gx_r1 + nt * 8, v1);
          d0 = fmaf(g0.x, v.x, fmaf(g0.y, v.y, d0)); d1 = fmaf(g1.x, v.z, fmaf(g1.y, v.w, d1));
        });
        const float k0 = sum4(d0) * INV_PF * ir0 * ir0, k1 = sum4(d1) * INV_PF * ir1 * ir1;
        for_acc16(c, [&](int nt, float4& v) {
          const float2 g0 = ldg_f2(gx_r0 + nt * 8, v0), g1 = ldg_f2(gx_r1 + nt * 8, v1);
          v = make_float4(ir0 * (g0.x - v.x * k0), ir0 * (g0.y - v.y * k0),
                          ir1 * (g1.x - v.z * k1), ir1 * (g1.y - v.w * k1));
        });
      } else {
        m0 = sum4(m0) * INV_PF; m1 = sum4(m1) * INV_PF;
        const float ir0 = rsqrtf(fmaxf(s0 - m0 * m0, 0.f) + EPS), ir1 = rsqrtf(fmaxf(s1 - m1 * m1, 0.f) + EPS);
        float dm0 = 0.f, dm1 = 0.f, dv0 = 0.f, dv1 = 0.f;
        for_acc16(c, [&](int nt, const float4& v) {
          const float2 sc = *reinterpret_cast<const float2*>(&sm.ln2_s[nt * 8 + 2 * tig]);
          const float2 g0 = ldg_f2(gx_r0 + nt * 8, v0), g1 = ldg_f2(gx_r1 + nt * 8, v1);
          const float a0x = g0.x * sc.x, a0y = g0.y * sc.y, a1x = g1.x * sc.x, a1y = g1.y * sc.y;
          dm0 += a0x + a0y; dm1 += a1x + a1y;
          dv0 = fmaf(a0x, v.x - m0, fmaf(a0y, v.y - m0, dv0));
          dv1 = fmaf(a1x, v.z - m1, fmaf(a1y, v.w - m1, dv1));
        });
        dm0 = sum4(dm0) * INV_PF; dm1 = sum4(dm1) * INV_PF;
        dv0 = sum4(dv0) * INV_PF * ir0 * ir0; dv1 = sum4(dv1) * INV_PF * ir1 * ir1;
        for_acc16(c, [&](int nt, float4& v) {
          const float2 sc = *reinterpret_cast<const float2*>(&sm.ln2_s[nt * 8 + 2 * tig]);
          const float2 g0 = ldg_f2(gx_r0 + nt * 8, v0), g1 = ldg_f2(gx_r1 + nt * 8, v1);
          v = make_float4(ir0 * (g0.x * sc.x - dm0 - (v.x - m0) * dv0), ir0 * (g0.y * sc.y - dm0 - (v.y - m0) * dv0),
                          ir1 * (g1.x * sc.x - dm1 - (v.z - m1) * dv1), ir1 * (g1.y * sc.y - dm1 - (v.w - m1) * dv1));
        });
      }
    } else {
      load_acc_f2(c, gx_r0, gx_r1, v0, v1);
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
      if (tig == 0) { sm.gl0[lr0][k] = acc0 * sm.cdeg[k]; sm.gl0[lr1][k] = acc1 * sm.cdeg[k]; }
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
          const float o0 = fmaf(gv.x, 1.f + sm.eu[lr][d0], 2.f * ev.x * sm.gl0[lr][d0]);
          const float o1 = fmaf(gv.y, 1.f + sm.eu[lr][d1], 2.f * ev.y * sm.gl0[lr][d1]);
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
    float dot0_fused = 0.f, dot1_fused = 0.f;
    for_acc16(c, [&](int nt, float4& v) {
      const int col = nt * 8 + 2 * tig;
      const float2 xm0 = *reinterpret_cast<const float2*>(&z1_w[g][col]);
      const float2 xm1 = *reinterpret_cast<const float2*>(&z1_w[g + 8][col]);
      const float2 x0_raw = ldg_f2(x1_r0 + nt * 8, v0), x1_raw = ldg_f2(x1_r1 + nt * 8, v1);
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
        const float2 x0 = ldg_f2(x1_r0 + nt * 8, v0), x1 = ldg_f2(x1_r1 + nt * 8, v1);
        v = make_float4(ln1_ir0 * (v.x - x0.x * k0), ln1_ir0 * (v.y - x0.y * k0),
                        ln1_ir1 * (v.z - x1.x * k1), ln1_ir1 * (v.w - x1.y * k1));
      });
    } else if (p.ln1) {
      float dm0 = 0.f, dm1 = 0.f, dv0 = 0.f, dv1 = 0.f;
      for_acc16(c, [&](int nt, const float4& v) {
        const float2 sc = *reinterpret_cast<const float2*>(&sm.ln1_s[nt * 8 + 2 * tig]);
        const float2 x0 = ldg_f2(x1_r0 + nt * 8, v0), x1 = ldg_f2(x1_r1 + nt * 8, v1);
        const float a0x = v.x * sc.x, a0y = v.y * sc.y, a1x = v.z * sc.x, a1y = v.w * sc.y;
        dm0 += a0x + a0y; dm1 += a1x + a1y;
        dv0 = fmaf(a0x, x0.x - ln1_m0, fmaf(a0y, x0.y - ln1_m0, dv0));
        dv1 = fmaf(a1x, x1.x - ln1_m1, fmaf(a1y, x1.y - ln1_m1, dv1));
      });
      dm0 = sum4(dm0) * INV_PF; dm1 = sum4(dm1) * INV_PF;
      dv0 = sum4(dv0) * INV_PF * ln1_ir0 * ln1_ir0; dv1 = sum4(dv1) * INV_PF * ln1_ir1 * ln1_ir1;
      for_acc16(c, [&](int nt, float4& v) {
        const float2 sc = *reinterpret_cast<const float2*>(&sm.ln1_s[nt * 8 + 2 * tig]);
        const float2 x0 = ldg_f2(x1_r0 + nt * 8, v0), x1 = ldg_f2(x1_r1 + nt * 8, v1);
        v = make_float4(ln1_ir0 * (v.x * sc.x - dm0 - (x0.x - ln1_m0) * dv0),
                        ln1_ir0 * (v.y * sc.y - dm0 - (x0.y - ln1_m0) * dv0),
                        ln1_ir1 * (v.z * sc.x - dm1 - (x1.x - ln1_m1) * dv1),
                        ln1_ir1 * (v.w * sc.y - dm1 - (x1.y - ln1_m1) * dv1));
      });
    }
    store_acc_f2(c, p.y_x + (size_t)r0 * PF + 2 * tig, p.y_x + (size_t)r1 * PF + 2 * tig, v0, v1);
  }
}

using F16Buf = ffi::Buffer<ffi::F16>;

template <bool USE_X3>
static ffi::Error FusedPostFwdImpl(
    cudaStream_t stream, F32 x1, F32 ev1, F16Buf W_hi, F16Buf W_lo, F32 b1, F32 b2, F32 Wex, F32 bex,
    F32 ln1_s, F32 ln1_b, F32 ln2_s, F32 ln2_b, S32 mdeg, F32 cdeg,
    RF32 y_x, RF32 y_ev, int64_t ln1, int64_t ln2, int64_t rms_norm) {
  PostParams p{x1.typed_data(), ev1.typed_data(), nullptr, nullptr,
               reinterpret_cast<const __half*>(W_hi.typed_data()),
               reinterpret_cast<const __half*>(W_lo.typed_data()),
               b1.typed_data(), b2.typed_data(), Wex.typed_data(), bex.typed_data(),
               ln1_s.typed_data(), ln1_b.typed_data(), ln2_s.typed_data(), ln2_b.typed_data(),
               mdeg.typed_data(), cdeg.typed_data(), y_x->typed_data(), y_ev->typed_data(),
               (int)x1.dimensions()[0], (int)ln1, (int)ln2, (int)rms_norm};
  constexpr size_t smem = sizeof(PostFwdSmem);
  const int grid = min(132, (p.n + PBT_F - 1) / PBT_F);
  if (ln1 && !ln2 && rms_norm) fused_post_fwd_f128<USE_X3, true><<<grid, PNW_F * 32, smem, stream>>>(p);
  else fused_post_fwd_f128<USE_X3, false><<<grid, PNW_F * 32, smem, stream>>>(p);
  return launch_status();
}

template <bool USE_X3>
static ffi::Error FusedPostBwdImpl(
    cudaStream_t stream, F32 x1, F32 ev1, F32 gx_out, F32 gev_out,
    F16Buf W_hi, F16Buf W_lo, F32 b1, F32 b2, F32 Wex, F32 bex,
    F32 ln1_s, F32 ln1_b, F32 ln2_s, F32 ln2_b, S32 mdeg, F32 cdeg,
    RF32 y_x, RF32 y_ev, int64_t ln1, int64_t ln2, int64_t rms_norm) {
  PostParams p{x1.typed_data(), ev1.typed_data(), gx_out.typed_data(), gev_out.typed_data(),
               reinterpret_cast<const __half*>(W_hi.typed_data()),
               reinterpret_cast<const __half*>(W_lo.typed_data()),
               b1.typed_data(), b2.typed_data(), Wex.typed_data(), bex.typed_data(),
               ln1_s.typed_data(), ln1_b.typed_data(), ln2_s.typed_data(), ln2_b.typed_data(),
               mdeg.typed_data(), cdeg.typed_data(), y_x->typed_data(), y_ev->typed_data(),
               (int)x1.dimensions()[0], (int)ln1, (int)ln2, (int)rms_norm};
  constexpr size_t smem = sizeof(PostBwdSmem);
  const int grid = min(132, (p.n + PBT_B - 1) / PBT_B);
  if (ln1 && !ln2 && rms_norm) fused_post_bwd_f128<USE_X3, true><<<grid, PNW_B * 32, smem, stream>>>(p);
  else fused_post_bwd_f128<USE_X3, false><<<grid, PNW_B * 32, smem, stream>>>(p);
  return launch_status();
}

// ===================================================================================== //
// 2. Per-Head 2D-Grid FusedProjectFwd & FusedProjectBwd (ANY NH, 0B stack, 3-4x occ!)
// ===================================================================================== //
constexpr int JSTR = 36, JNW = 8, JBT = JNW * 16;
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

__device__ __forceinline__ void store_qk_f16(
    float sm_io[16][JSTR], __half* __restrict__ qk, const float q[4][4], const float k[4][4],
    int base_row, int n, int F, int h, int lane, int g, int tig) {
  auto sm_qk = reinterpret_cast<uint32_t(*)[36]>(&sm_io[0][0]);
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int c = nt * 8 + 2 * tig;
    __half2 p00 = __floats2half2_rn(q[nt][0], k[nt][0]), p01 = __floats2half2_rn(q[nt][1], k[nt][1]);
    __half2 p10 = __floats2half2_rn(q[nt][2], k[nt][2]), p11 = __floats2half2_rn(q[nt][3], k[nt][3]);
    sm_qk[g][c] = *reinterpret_cast<uint32_t*>(&p00);     sm_qk[g][c + 1] = *reinterpret_cast<uint32_t*>(&p01);
    sm_qk[g + 8][c] = *reinterpret_cast<uint32_t*>(&p10); sm_qk[g + 8][c + 1] = *reinterpret_cast<uint32_t*>(&p11);
  }
  __syncwarp();
  const int rr0 = lane >> 3, c4 = (lane & 7) << 2;
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const int rr = kk * 4 + rr0, gr = base_row + rr;
    if (gr < n)
      *reinterpret_cast<uint4*>(qk + ((size_t)gr * F + h * 32 + c4) * 2) = *reinterpret_cast<const uint4*>(&sm_qk[rr][c4]);
  }
  __syncwarp();
}

template <bool TF32_X3>
__global__ void __launch_bounds__(JNW * 32, 2) fused_project_fwd_f16(
    const float *__restrict__ xt, const float *__restrict__ W_qkv,
    __half *__restrict__ qk1, __half *__restrict__ v1, __half *__restrict__ qk2,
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
    store_qk_f16(sm_io[warp], qk1, q, k, base_row, n, F, h, lane, g, tig);

    proj_mm32_fwd<TF32_X3>(q, ahi, alo, smW + 64 * JSTR, lane);
    auto sm_v = reinterpret_cast<__half2(*)[16]>(&sm_io[warp][0][0]);
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      sm_v[g][nt * 4 + tig] = __floats2half2_rn(q[nt][0], q[nt][1]);
      sm_v[g + 8][nt * 4 + tig] = __floats2half2_rn(q[nt][2], q[nt][3]);
    }
    __syncwarp();
    const int rv0 = lane >> 2, cv4 = (lane & 3) << 2;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int rr = kk * 8 + rv0, gr = base_row + rr;
      if (gr < n)
        *reinterpret_cast<uint4*>(v1 + (size_t)gr * F + h * 32 + cv4 * 2) = *reinterpret_cast<const uint4*>(&sm_v[rr][cv4]);
    }
    __syncwarp();

    proj_mm32_fwd<TF32_X3>(q, ahi, alo, smW + 96 * JSTR, lane);  rmsnorm32_fwd(q, ir2_0, ir2_1, do_norm);
    proj_mm32_fwd<TF32_X3>(k, ahi, alo, smW + 128 * JSTR, lane); rmsnorm32_fwd(k, ir3_0, ir3_1, do_norm);
    store_qk_f16(sm_io[warp], qk2, q, k, base_row, n, F, h, lane, g, tig);

    if (tig == 0) {
      if (v0) *reinterpret_cast<float4*>(inv_rms + ((size_t)r0 * nh + h) * 4) = make_float4(ir0_0, ir1_0, ir2_0, ir3_0);
      if (v1_ok) *reinterpret_cast<float4*>(inv_rms + ((size_t)r1 * nh + h) * 4) = make_float4(ir0_1, ir1_1, ir2_1, ir3_1);
    }
  }
}

__device__ __forceinline__ void load_qk_f16_smem(
    uint32_t sm_qk[16][JSTR], const __half* __restrict__ qk_src, int base_row, int n, int F, int h, int lane) {
  const int rr0 = lane >> 3, c4 = (lane & 7) << 2;
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const int rr = kk * 4 + rr0, gr = base_row + rr;
    *reinterpret_cast<uint4*>(&sm_qk[rr][c4]) =
        (gr < n) ? __ldg(reinterpret_cast<const uint4*>(qk_src + ((size_t)gr * F + h * 32 + c4) * 2))
                 : make_uint4(0u, 0u, 0u, 0u);
  }
  __syncwarp();
}

template <bool TF32_X3, bool DO_NORM_M, bool TAKE_K>
__device__ __forceinline__ void proj_bwd_step(
    float gx[4][4], float sm_io[16][JSTR], const uint32_t sm_qk[16][JSTR],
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
        const uint2 q0 = *reinterpret_cast<const uint2*>(&sm_qk[g][c]);
        const uint2 q1 = *reinterpret_cast<const uint2*>(&sm_qk[g + 8][c]);
        const float2 p00 = __half22float2(*reinterpret_cast<const __half2*>(&q0.x));
        const float2 p01 = __half22float2(*reinterpret_cast<const __half2*>(&q0.y));
        const float2 p10 = __half22float2(*reinterpret_cast<const __half2*>(&q1.x));
        const float2 p11 = __half22float2(*reinterpret_cast<const __half2*>(&q1.y));
        const float u00 = TAKE_K ? p00.y : p00.x, u01 = TAKE_K ? p01.y : p01.x;
        const float u10 = TAKE_K ? p10.y : p10.x, u11 = TAKE_K ? p11.y : p11.x;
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

template <bool TF32_X3>
__global__ void __launch_bounds__(JNW * 32, 2) fused_project_bwd(
    const __half *__restrict__ qk1, const __half *__restrict__ qk2, const float *__restrict__ inv_rms,
    const float *__restrict__ gq1, const float *__restrict__ gk1, const float *__restrict__ gv1,
    const float *__restrict__ gq2, const float *__restrict__ gk2,
    const float *__restrict__ W_qkv, float *__restrict__ gx_out, int n, int nh, int do_norm) {
  extern __shared__ uint8_t raw[];
  float* smW = reinterpret_cast<float*>(raw);
  auto sm_io = reinterpret_cast<float(*)[16][JSTR]>(smW + (size_t)160 * JSTR);
  auto sm_qk = reinterpret_cast<uint32_t(*)[16][JSTR]>(sm_io + JNW);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int h = (int)blockIdx.y, F = nh * 32;

  // Store each 32x32 block of head h transposed -> bank-conflict-free ldm_b2_f32!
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

    if (do_norm) load_qk_f16_smem(sm_qk[warp], qk1, base_row, n, F, h, lane);
    proj_bwd_step<TF32_X3, true, false>(gx, sm_io[warp], sm_qk[warp], gq1, smW + 0 * JSTR,  ir0_v.x, ir1_v.x, base_row, n, F, h, lane, g, tig, do_norm);
    proj_bwd_step<TF32_X3, true, true> (gx, sm_io[warp], sm_qk[warp], gk1, smW + 32 * JSTR, ir0_v.y, ir1_v.y, base_row, n, F, h, lane, g, tig, do_norm);
    proj_bwd_step<TF32_X3, false, false>(gx, sm_io[warp], sm_qk[warp], gv1, smW + 64 * JSTR, 1.f,     1.f,     base_row, n, F, h, lane, g, tig, do_norm);
    if (do_norm) load_qk_f16_smem(sm_qk[warp], qk2, base_row, n, F, h, lane);
    proj_bwd_step<TF32_X3, true, false>(gx, sm_io[warp], sm_qk[warp], gq2, smW + 96 * JSTR, ir0_v.z, ir1_v.z, base_row, n, F, h, lane, g, tig, do_norm);
    proj_bwd_step<TF32_X3, true, true> (gx, sm_io[warp], sm_qk[warp], gk2, smW + 128 * JSTR,ir0_v.w, ir1_v.w, base_row, n, F, h, lane, g, tig, do_norm);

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
      if (gr < n)
        *reinterpret_cast<float4*>(gx_out + (size_t)gr * F + h * 32 + c4) = *reinterpret_cast<const float4*>(&sm_io[warp][rr][c4]);
    }
    __syncwarp();
  }
}

template <bool TF32_X3>
static ffi::Error FusedProjectFwdF16Impl(
    cudaStream_t stream, F32 xt, F32 W_qkv,
    ffi::ResultBuffer<ffi::F16> qk1, ffi::ResultBuffer<ffi::F16> v1, ffi::ResultBuffer<ffi::F16> qk2,
    RF32 inv_rms, int64_t nh, int64_t do_norm) {
  const int n = (int)xt.dimensions()[0];
  const size_t smem = ((size_t)160 * JSTR + (size_t)JNW * 16 * JSTR) * sizeof(float);
  const int total_tiles = (n + JBT - 1) / JBT;
  const int gx = min(max(1, 264 / (int)nh), total_tiles);
  fused_project_fwd_f16<TF32_X3><<<dim3(gx, (unsigned)nh), JNW * 32, smem, stream>>>(
      xt.typed_data(), W_qkv.typed_data(),
      reinterpret_cast<__half*>(qk1->typed_data()), reinterpret_cast<__half*>(v1->typed_data()),
      reinterpret_cast<__half*>(qk2->typed_data()), inv_rms->typed_data(), n, (int)nh, (int)do_norm);
  return launch_status();
}

template <bool TF32_X3>
static ffi::Error FusedProjectBwdImpl(
    cudaStream_t stream, F16Buf qk1, F16Buf qk2, F32 inv_rms, F32 gq1, F32 gk1, F32 gv1, F32 gq2, F32 gk2, F32 W_qkv,
    RF32 gx_out, int64_t nh, int64_t do_norm) {
  const int n = (int)gq1.dimensions()[0];
  const size_t smem = ((size_t)160 * JSTR + (size_t)2 * JNW * 16 * JSTR) * sizeof(float);
  const int total_tiles = (n + JBT - 1) / JBT;
  const int gx = min(max(1, 264 / (int)nh), total_tiles);
  fused_project_bwd<TF32_X3><<<dim3(gx, (unsigned)nh), JNW * 32, smem, stream>>>(
      reinterpret_cast<const __half*>(qk1.typed_data()), reinterpret_cast<const __half*>(qk2.typed_data()),
      inv_rms.typed_data(), gq1.typed_data(), gk1.typed_data(), gv1.typed_data(),
      gq2.typed_data(), gk2.typed_data(), W_qkv.typed_data(), gx_out->typed_data(), n, (int)nh, (int)do_norm);
  return launch_status();
}

}  // namespace post_proj

extern "C" int InitPostSmem() {
  using namespace post_proj;
  int orig = 0, ndev = 0;
  cudaError_t e = cudaGetDevice(&orig);
  if (e != cudaSuccess) return (int)e;
  if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) ndev = 1;
  const int pf_smem = (int)sizeof(PostFwdSmem);
  const int pb_smem = (int)sizeof(PostBwdSmem);
  const int pjf_smem = (int)((160 * JSTR + JNW * 16 * JSTR) * sizeof(float));
  const int pjb_smem = (int)((160 * JSTR + 2 * JNW * 16 * JSTR) * sizeof(float));
  cudaError_t err = cudaSuccess;
  for (int dev = 0; dev < ndev; ++dev) {
    if (cudaSetDevice(dev) != cudaSuccess) continue;
    int max_optin = 0;
    if ((e = cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev)) != cudaSuccess) {
      if (err == cudaSuccess) err = e;
      continue;
    }
    auto opt = [&](auto fn, int req) -> cudaError_t {
      return (req <= max_optin) ? cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, req) : cudaSuccess;
    };
    auto check = [&](cudaError_t r) { if (err == cudaSuccess && r != cudaSuccess) err = r; };
    check(opt(fused_post_fwd_f128<false, true>,  pf_smem));
    check(opt(fused_post_fwd_f128<false, false>, pf_smem));
    check(opt(fused_post_fwd_f128<true,  true>,  pf_smem));
    check(opt(fused_post_fwd_f128<true,  false>, pf_smem));
    check(opt(fused_post_bwd_f128<false, true>,  pb_smem));
    check(opt(fused_post_bwd_f128<false, false>, pb_smem));
    check(opt(fused_post_bwd_f128<true,  true>,  pb_smem));
    check(opt(fused_post_bwd_f128<true,  false>, pb_smem));
    check(opt(fused_project_fwd_f16<false>, pjf_smem));
    check(opt(fused_project_fwd_f16<true>,  pjf_smem));
    check(opt(fused_project_bwd<false>,     pjb_smem));
    check(opt(fused_project_bwd<true>,      pjb_smem));
  }
  cudaSetDevice(orig);
  return (int)err;
}

using F16Arg = ffi::Buffer<ffi::F16>;

#define POST_FWD_BIND()                                                                                   \
  ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()                                               \
      .Arg<F32>().Arg<F32>().Arg<F16Arg>().Arg<F16Arg>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()      \
      .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<S32>().Arg<F32>().Ret<F32>().Ret<F32>()            \
      .Attr<int64_t>("ln1").Attr<int64_t>("ln2").Attr<int64_t>("rms_norm")

#define POST_BWD_BIND()                                                                                   \
  ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()                                               \
      .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F16Arg>().Arg<F16Arg>().Arg<F32>().Arg<F32>()      \
      .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<S32>().Arg<F32>()            \
      .Ret<F32>().Ret<F32>().Attr<int64_t>("ln1").Attr<int64_t>("ln2").Attr<int64_t>("rms_norm")

SO3LR_FFI_HANDLER(FusedPostFwdFP16, post_proj::FusedPostFwdImpl<false>, POST_FWD_BIND());
SO3LR_FFI_HANDLER(FusedPostBwdFP16, post_proj::FusedPostBwdImpl<false>, POST_BWD_BIND());
SO3LR_FFI_HANDLER(FusedPostFwdFP16X3, post_proj::FusedPostFwdImpl<true>, POST_FWD_BIND());
SO3LR_FFI_HANDLER(FusedPostBwdFP16X3, post_proj::FusedPostBwdImpl<true>, POST_BWD_BIND());

SO3LR_FFI_HANDLER(FusedProjectFwdTF32_F16, post_proj::FusedProjectFwdF16Impl<false>,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<F32>().Arg<F32>()
        .Ret<ffi::Buffer<ffi::F16>>().Ret<ffi::Buffer<ffi::F16>>().Ret<ffi::Buffer<ffi::F16>>().Ret<F32>()
        .Attr<int64_t>("nh").Attr<int64_t>("do_norm"));

SO3LR_FFI_HANDLER(FusedProjectFwdTF32X3_F16, post_proj::FusedProjectFwdF16Impl<true>,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<F32>().Arg<F32>()
        .Ret<ffi::Buffer<ffi::F16>>().Ret<ffi::Buffer<ffi::F16>>().Ret<ffi::Buffer<ffi::F16>>().Ret<F32>()
        .Attr<int64_t>("nh").Attr<int64_t>("do_norm"));

SO3LR_FFI_HANDLER(FusedProjectBwdTF32, post_proj::FusedProjectBwdImpl<false>,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F16Arg>().Arg<F16Arg>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Ret<F32>().Attr<int64_t>("nh").Attr<int64_t>("do_norm"));

SO3LR_FFI_HANDLER(FusedProjectBwdTF32X3, post_proj::FusedProjectBwdImpl<true>,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F16Arg>().Arg<F16Arg>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Ret<F32>().Attr<int64_t>("nh").Attr<int64_t>("do_norm"));
