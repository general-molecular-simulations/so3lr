// Fused Tensor-Core per-atom kernels for FlashSO3LR (sm_80+):
//   1. FusedPostFwd/Bwd (F=128, fast mode, FP16x3 = 22-bit mantissa on m16n8k16.f16):
//      W1_hi, W2_hi, Wxs_hi pinned once per CTA in SMEM; W_lo pre-packed into coalesced uint4 bursts.
//   2. FusedProjectFwd/Bwd (NH=4 or NH=8, TF32x3, F32 output, both strict and fast): fuses 5x per-head
//      projections + 4x QK RMSNorm + interleaved (q,k) FP32 packing with full FP32 precision.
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
  float *__restrict__ z1_buf, *__restrict__ eu_buf, *__restrict__ ln1_ir_buf;
  int n, ln1, ln2, rms_norm;
};

constexpr int PF = 128;
constexpr int PF_STR = PF + 4;   // 132 floats (16B aligned, avoids 8-way SMEM bank conflicts on sm_z1)
constexpr int PKT = PF / 16;     // 8 K-tiles (m16n8k16)
constexpr int PSTR = PF + 8;     // 136 halfs (272 B -> 16B aligned, bank-conflict-free)
constexpr int PND = 4;
constexpr int PM = 24;
constexpr int PNW_F = 8;         // 8 warps = 128 rows/tile -> ~196 KB SMEM
constexpr int PBT_F = PNW_F * 16;
constexpr int PNW_B = 6;         // 6 warps = 96 rows/tile -> ~221 KB SMEM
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
  float sm_z1[PBT_B][PF_STR], l0[PBT_B][PND], geu[PBT_B][PND], eu[PBT_B][PND], gl0[PBT_B][PND];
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

template <bool USE_X3, bool TAURI_FAST, bool SAVE_BWD = false>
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
        sm.l0[lr0][0] = a0 * sm.cdeg[0]; sm.l0[lr1][0] = b0 * sm.cdeg[0];
        sm.l0[lr0][1] = a1 * sm.cdeg[1]; sm.l0[lr1][1] = b1 * sm.cdeg[1];
        sm.l0[lr0][2] = a2 * sm.cdeg[2]; sm.l0[lr1][2] = b2 * sm.cdeg[2];
        sm.l0[lr0][3] = a3 * sm.cdeg[3]; sm.l0[lr1][3] = b3 * sm.cdeg[3];
      }
    }
    __syncwarp();

    Acc16 c;
    float ln1_ir0, ln1_ir1, ln1_m0, ln1_m1;
    load_acc_f2(c, x1_r0, x1_r1, v0, v1);
    apply_norm_fwd<TAURI_FAST, true>(c, sm.ln1_s, sm.ln1_b, p.ln1, p.rms_norm, tig, ln1_ir0, ln1_ir1, ln1_m0, ln1_m1);
    if constexpr (SAVE_BWD) {
      if (tig == 0) {
        if (v0) p.ln1_ir_buf[r0] = ln1_ir0;
        if (v1) p.ln1_ir_buf[r1] = ln1_ir1;
      }
    }
    store_acc_wb<USE_X3>(wb, g, tig, c);

    // 1. h1 = silu(h0 @ W1 + b1)
    mm_wb_f128<USE_X3, false>(c, wb, sm.W1_T, W1_lo, lane);
    for_acc16(c, [&](int nt, float4& v) {
      const int col = nt * 8 + 2 * tig;
      const float2 b = *reinterpret_cast<const float2*>(&sm.b1[col]);
      const float z00 = v.x + b.x, z01 = v.y + b.y, z10 = v.z + b.x, z11 = v.w + b.y;
      if constexpr (SAVE_BWD) {
        if (v0) *reinterpret_cast<float2*>(p.z1_buf + (size_t)r0 * PF + col) = make_float2(z00, z01);
        if (v1) *reinterpret_cast<float2*>(p.z1_buf + (size_t)r1 * PF + col) = make_float2(z10, z11);
      }
      v = make_float4(silu_f(z00), silu_f(z01), silu_f(z10), silu_f(z11));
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
    __syncwarp();
    if constexpr (SAVE_BWD) {
      if (tig == 0) {
        if (v0) {
          *reinterpret_cast<float4*>(p.eu_buf + (size_t)r0 * PND) =
              make_float4(sm.eu[lr0][0], sm.eu[lr0][1], sm.eu[lr0][2], sm.eu[lr0][3]);
        }
        if (v1) {
          *reinterpret_cast<float4*>(p.eu_buf + (size_t)r1 * PND) =
              make_float4(sm.eu[lr1][0], sm.eu[lr1][1], sm.eu[lr1][2], sm.eu[lr1][3]);
        }
      }
    }
    {
      const int m_base = tig * 6;
      auto write_ev_fwd = [&](int r, int lr) {
        float* dst = p.y_ev + (size_t)r * PM;
#pragma unroll
        for (int k2 = 0; k2 < 6; k2 += 2) {
          const int m = m_base + k2;
          const float2 ev = *reinterpret_cast<const float2*>(&sm.ev[lr][m]);
          *reinterpret_cast<float2*>(dst + m) = make_float2(
              ev.x * (1.f + sm.eu[lr][sm.mdeg[m]]), ev.y * (1.f + sm.eu[lr][sm.mdeg[m + 1]]));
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

// 3-GEMM backward reusing saved (z1, eu, ln1_ir) from forward (TAURI_FAST: ln1=1, ln2=0, rms_norm=1):
// skips W1+W2 forward recompute completely (40% fewer GEMMs, bit-exact to 5-GEMM path)!
__global__ void __launch_bounds__(PNW_B * 32, 1) fused_post_bwd_f128_saved(PostParams p) {
  extern __shared__ uint8_t raw[];
  auto& sm = *reinterpret_cast<PostBwdSmem*>(raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  load_post_once<PNW_B * 32>(sm, p, tid);

  const int total_tiles = (p.n + PBT_B - 1) / PBT_B;
  WarpBuf128& wb = sm.wb[warp];
  float (*gxmlp_w)[PF_STR] = &sm.sm_z1[warp * 16];
  const __half *W1T_lo = p.W_lo + 3 * PF * PF, *W2T_lo = p.W_lo + 4 * PF * PF, *WxsT_lo = p.W_lo + 5 * PF * PF;

  for (int tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
    const int base_row = tile * PBT_B + warp * 16;
    const int r0 = base_row + g, r1 = r0 + 8, lr0 = warp * 16 + g, lr1 = lr0 + 8;
    const bool v0 = r0 < p.n, v1 = r1 < p.n;
    const float *x1_r0 = p.x1 + (size_t)r0 * PF + 2 * tig, *x1_r1 = p.x1 + (size_t)r1 * PF + 2 * tig;
    const float *gx_r0 = p.gx_out + (size_t)r0 * PF + 2 * tig, *gx_r1 = p.gx_out + (size_t)r1 * PF + 2 * tig;
    const float *z1_r0 = p.z1_buf + (size_t)r0 * PF + 2 * tig, *z1_r1 = p.z1_buf + (size_t)r1 * PF + 2 * tig;

    {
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
          if (d == 0) { ga0 = fmaf(g0, e0, ga0); gb0 = fmaf(g1, e1, gb0); }
          else if (d == 1) { ga1 = fmaf(g0, e0, ga1); gb1 = fmaf(g1, e1, gb1); }
          else if (d == 2) { ga2 = fmaf(g0, e0, ga2); gb2 = fmaf(g1, e1, gb2); }
          else { ga3 = fmaf(g0, e0, ga3); gb3 = fmaf(g1, e1, gb3); }
        }
      }
      ga0 = sum4(ga0); ga1 = sum4(ga1); ga2 = sum4(ga2); ga3 = sum4(ga3);
      gb0 = sum4(gb0); gb1 = sum4(gb1); gb2 = sum4(gb2); gb3 = sum4(gb3);
      if (tig == 0) {
        sm.geu[lr0][0] = ga0; sm.geu[lr1][0] = gb0; sm.geu[lr0][1] = ga1; sm.geu[lr1][1] = gb1;
        sm.geu[lr0][2] = ga2; sm.geu[lr1][2] = gb2; sm.geu[lr0][3] = ga3; sm.geu[lr1][3] = gb3;
        const float4 eu0 = v0 ? __ldg(reinterpret_cast<const float4*>(p.eu_buf + (size_t)r0 * PND))
                              : make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 eu1 = v1 ? __ldg(reinterpret_cast<const float4*>(p.eu_buf + (size_t)r1 * PND))
                              : make_float4(0.f, 0.f, 0.f, 0.f);
        sm.eu[lr0][0] = eu0.x; sm.eu[lr0][1] = eu0.y; sm.eu[lr0][2] = eu0.z; sm.eu[lr0][3] = eu0.w;
        sm.eu[lr1][0] = eu1.x; sm.eu[lr1][1] = eu1.y; sm.eu[lr1][2] = eu1.z; sm.eu[lr1][3] = eu1.w;
      }
    }

    Acc16 c;
    load_acc_f2(c, gx_r0, gx_r1, v0, v1);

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

    // 1. g_x_mlp = gx_pre2 + gx_pre2 @ Wxs.T + geu @ Wxe.T
    store_acc_wb<true>(wb, g, tig, c);
    mm_wb_f128<true, true>(c, wb, sm.Wxs_T, WxsT_lo, lane);
    const float ge00 = sm.geu[lr0][0], ge01 = sm.geu[lr0][1], ge02 = sm.geu[lr0][2], ge03 = sm.geu[lr0][3];
    const float ge10 = sm.geu[lr1][0], ge11 = sm.geu[lr1][1], ge12 = sm.geu[lr1][2], ge13 = sm.geu[lr1][3];
    for_acc16(c, [&](int nt, float4& v) {
      const int col = nt * 8 + 2 * tig;
      const float2 gp0 = read_wb_pair<true>(wb, g, col), gp1 = read_wb_pair<true>(wb, g + 8, col);
      v = make_float4(
          fmaf(ge03, sm.Wxe[col][3], fmaf(ge02, sm.Wxe[col][2], fmaf(ge01, sm.Wxe[col][1], fmaf(ge00, sm.Wxe[col][0], v.x + gp0.x)))),
          fmaf(ge03, sm.Wxe[col + 1][3], fmaf(ge02, sm.Wxe[col + 1][2], fmaf(ge01, sm.Wxe[col + 1][1], fmaf(ge00, sm.Wxe[col + 1][0], v.y + gp0.y)))),
          fmaf(ge13, sm.Wxe[col][3], fmaf(ge12, sm.Wxe[col][2], fmaf(ge11, sm.Wxe[col][1], fmaf(ge10, sm.Wxe[col][0], v.z + gp1.x)))),
          fmaf(ge13, sm.Wxe[col + 1][3], fmaf(ge12, sm.Wxe[col + 1][2], fmaf(ge11, sm.Wxe[col + 1][1], fmaf(ge10, sm.Wxe[col + 1][0], v.w + gp1.y)))));
      *reinterpret_cast<float2*>(&gxmlp_w[g][col]) = make_float2(v.x, v.y);
      *reinterpret_cast<float2*>(&gxmlp_w[g + 8][col]) = make_float2(v.z, v.w);
    });

    // 2. g_z1 = (g_x_mlp @ W2.T) * dsilu(z1_saved)
    store_acc_wb<true>(wb, g, tig, c);
    mm_wb_f128<true, true>(c, wb, sm.W2_T, W2T_lo, lane);
    for_acc16(c, [&](int nt, float4& v) {
      const float2 z0 = ldg_f2(z1_r0 + nt * 8, v0), z1 = ldg_f2(z1_r1 + nt * 8, v1);
      v = make_float4(v.x * dsilu_f(z0.x), v.y * dsilu_f(z0.y), v.z * dsilu_f(z1.x), v.w * dsilu_f(z1.y));
    });
    store_acc_wb<true>(wb, g, tig, c);

    // 3. g_x_n1 = g_x_mlp + (g_z1 @ W1.T) * dsilu(x_n1) -> RMSNorm bwd -> y_x
    mm_wb_f128<true, true>(c, wb, sm.W1_T, W1T_lo, lane);
    const float ln1_ir0 = v0 ? __ldg(p.ln1_ir_buf + r0) : 1.f;
    const float ln1_ir1 = v1 ? __ldg(p.ln1_ir_buf + r1) : 1.f;
    float dot0_fused = 0.f, dot1_fused = 0.f;
    for_acc16(c, [&](int nt, float4& v) {
      const int col = nt * 8 + 2 * tig;
      const float2 xm0 = *reinterpret_cast<const float2*>(&gxmlp_w[g][col]);
      const float2 xm1 = *reinterpret_cast<const float2*>(&gxmlp_w[g + 8][col]);
      const float2 x0_raw = ldg_f2(x1_r0 + nt * 8, v0), x1_raw = ldg_f2(x1_r1 + nt * 8, v1);
      v = make_float4(xm0.x + v.x * dsilu_f(x0_raw.x * ln1_ir0), xm0.y + v.y * dsilu_f(x0_raw.y * ln1_ir0),
                      xm1.x + v.z * dsilu_f(x1_raw.x * ln1_ir1), xm1.y + v.w * dsilu_f(x1_raw.y * ln1_ir1));
      dot0_fused = fmaf(v.x, x0_raw.x, fmaf(v.y, x0_raw.y, dot0_fused));
      dot1_fused = fmaf(v.z, x1_raw.x, fmaf(v.w, x1_raw.y, dot1_fused));
    });
    const float k0 = sum4(dot0_fused) * INV_PF * ln1_ir0 * ln1_ir0;
    const float k1 = sum4(dot1_fused) * INV_PF * ln1_ir1 * ln1_ir1;
    for_acc16(c, [&](int nt, float4& v) {
      const float2 x0 = ldg_f2(x1_r0 + nt * 8, v0), x1 = ldg_f2(x1_r1 + nt * 8, v1);
      v = make_float4(ln1_ir0 * (v.x - x0.x * k0), ln1_ir0 * (v.y - x0.y * k0),
                      ln1_ir1 * (v.z - x1.x * k1), ln1_ir1 * (v.w - x1.y * k1));
    });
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
               nullptr, nullptr, nullptr,
               (int)x1.dimensions()[0], (int)ln1, (int)ln2, (int)rms_norm};
  if (p.n <= 0) return launch_status();
  constexpr size_t smem = sizeof(PostFwdSmem);
  const int grid = min(num_sms(), (p.n + PBT_F - 1) / PBT_F);
  if (ln1 && !ln2 && rms_norm) fused_post_fwd_f128<USE_X3, true, false><<<grid, PNW_F * 32, smem, stream>>>(p);
  else fused_post_fwd_f128<USE_X3, false, false><<<grid, PNW_F * 32, smem, stream>>>(p);
  return launch_status();
}

static ffi::Error FusedPostFwdSavedImpl(
    cudaStream_t stream, F32 x1, F32 ev1, F16Buf W_hi, F16Buf W_lo, F32 b1, F32 b2, F32 Wex, F32 bex,
    F32 ln1_s, F32 ln1_b, F32 ln2_s, F32 ln2_b, S32 mdeg, F32 cdeg,
    RF32 y_x, RF32 y_ev, RF32 z1_out, RF32 eu_out, RF32 ln1_ir_out, int64_t ln1, int64_t ln2, int64_t rms_norm) {
  PostParams p{x1.typed_data(), ev1.typed_data(), nullptr, nullptr,
               reinterpret_cast<const __half*>(W_hi.typed_data()),
               reinterpret_cast<const __half*>(W_lo.typed_data()),
               b1.typed_data(), b2.typed_data(), Wex.typed_data(), bex.typed_data(),
               ln1_s.typed_data(), ln1_b.typed_data(), ln2_s.typed_data(), ln2_b.typed_data(),
               mdeg.typed_data(), cdeg.typed_data(), y_x->typed_data(), y_ev->typed_data(),
               z1_out->typed_data(), eu_out->typed_data(), ln1_ir_out->typed_data(),
               (int)x1.dimensions()[0], (int)ln1, (int)ln2, (int)rms_norm};
  if (p.n <= 0) return launch_status();
  constexpr size_t smem = sizeof(PostFwdSmem);
  const int grid = min(num_sms(), (p.n + PBT_F - 1) / PBT_F);
  fused_post_fwd_f128<true, true, true><<<grid, PNW_F * 32, smem, stream>>>(p);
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
               nullptr, nullptr, nullptr,
               (int)x1.dimensions()[0], (int)ln1, (int)ln2, (int)rms_norm};
  if (p.n <= 0) return launch_status();
  constexpr size_t smem = sizeof(PostBwdSmem);
  const int grid = min(num_sms(), (p.n + PBT_B - 1) / PBT_B);
  if (ln1 && !ln2 && rms_norm) fused_post_bwd_f128<USE_X3, true><<<grid, PNW_B * 32, smem, stream>>>(p);
  else fused_post_bwd_f128<USE_X3, false><<<grid, PNW_B * 32, smem, stream>>>(p);
  return launch_status();
}

static ffi::Error FusedPostBwdSavedImpl(
    cudaStream_t stream, F32 x1, F32 ev1, F32 gx_out, F32 gev_out,
    F32 z1_in, F32 eu_in, F32 ln1_ir_in,
    F16Buf W_hi, F16Buf W_lo, F32 b1, F32 b2, F32 Wex, F32 bex,
    F32 ln1_s, F32 ln1_b, F32 ln2_s, F32 ln2_b, S32 mdeg, F32 cdeg,
    RF32 y_x, RF32 y_ev, int64_t ln1, int64_t ln2, int64_t rms_norm) {
  PostParams p{x1.typed_data(), ev1.typed_data(), gx_out.typed_data(), gev_out.typed_data(),
               reinterpret_cast<const __half*>(W_hi.typed_data()),
               reinterpret_cast<const __half*>(W_lo.typed_data()),
               b1.typed_data(), b2.typed_data(), Wex.typed_data(), bex.typed_data(),
               ln1_s.typed_data(), ln1_b.typed_data(), ln2_s.typed_data(), ln2_b.typed_data(),
               mdeg.typed_data(), cdeg.typed_data(), y_x->typed_data(), y_ev->typed_data(),
               const_cast<float*>(z1_in.typed_data()), const_cast<float*>(eu_in.typed_data()),
               const_cast<float*>(ln1_ir_in.typed_data()),
               (int)x1.dimensions()[0], (int)ln1, (int)ln2, (int)rms_norm};
  if (p.n <= 0) return launch_status();
  constexpr size_t smem = sizeof(PostBwdSmem);
  const int grid = min(num_sms(), (p.n + PBT_B - 1) / PBT_B);
  fused_post_bwd_f128_saved<<<grid, PNW_B * 32, smem, stream>>>(p);
  return launch_status();
}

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

struct alignas(16) WarpBuf256 {
  __half hi[16][PSTR2];
  __half lo[16][PSTR2];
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

__device__ __forceinline__ void store_acc_wb256(WarpBuf256& wb, int g, int tig, int col_off, const Acc16& c) {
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

__device__ __forceinline__ float2 read_wb256_pair(const WarpBuf256& wb, int row, int col) {
  return unsplit_f16x2(*reinterpret_cast<const uint32_t*>(&wb.hi[row][col]),
                       *reinterpret_cast<const uint32_t*>(&wb.lo[row][col]));
}

template <bool TRANS>
__device__ __forceinline__ void mm_ws_f256(
    Acc16& out, const WarpBuf256& wb, const __half W_hi[PF2][PSTR2],
    const __half* __restrict__ W_lo_mat, int wh, int lane) {
  const int col_off = wh * 128;
  for_acc16(out, [&](int, float4& v) { v = make_float4(0.f, 0.f, 0.f, 0.f); });
  const uint4* wlo_base = reinterpret_cast<const uint4*>(W_lo_mat) + (wh * 8) * 32 + lane;

#pragma unroll 1
  for (int kt = 0; kt < PKT2; ++kt) {
    uint32_t ahi[4], alo[4];
    ldm_a4_f16(ahi, &wb.hi[0][kt * 16], PSTR2, lane);
    ldm_a4_f16(alo, &wb.lo[0][kt * 16], PSTR2, lane);
    const uint4* wlo_kt = wlo_base + kt * (16 * 32);
    for_acc16_pair(out, [&](int nt2, float4& v0, float4& v1) {
      uint32_t bhi[4];
      if constexpr (!TRANS) ldm_b4_f16(bhi, &W_hi[col_off + nt2 * 8][kt * 16], PSTR2, lane);
      else ldm_b4_f16_trans(bhi, &W_hi[kt * 16][col_off + nt2 * 8], PSTR2, lane);
      const uint4 bl = __ldg(wlo_kt + (nt2 >> 1) * 32);
      mma_f16_4(v0, alo, bhi[0], bhi[1]); mma_f16_4(v1, alo, bhi[2], bhi[3]);
      mma_f16_4(v0, ahi, bl.x, bl.y);     mma_f16_4(v1, ahi, bl.z, bl.w);
    });
  }
  for_acc16(out, [&](int, float4& v) {
    v.x *= INV_LO_SCALE; v.y *= INV_LO_SCALE; v.z *= INV_LO_SCALE; v.w *= INV_LO_SCALE;
  });

#pragma unroll 1
  for (int kt = 0; kt < PKT2; ++kt) {
    uint32_t ahi[4];
    ldm_a4_f16(ahi, &wb.hi[0][kt * 16], PSTR2, lane);
    for_acc16_pair(out, [&](int nt2, float4& v0, float4& v1) {
      uint32_t bhi[4];
      if constexpr (!TRANS) ldm_b4_f16(bhi, &W_hi[col_off + nt2 * 8][kt * 16], PSTR2, lane);
      else ldm_b4_f16_trans(bhi, &W_hi[kt * 16][col_off + nt2 * 8], PSTR2, lane);
      mma_f16_4(v0, ahi, bhi[0], bhi[1]);
      mma_f16_4(v1, ahi, bhi[2], bhi[3]);
    });
  }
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
    load_acc_f2(c, x1 + (size_t)r0 * PF2 + col_off + 2 * tig, x1 + (size_t)r1 * PF2 + col_off + 2 * tig, v0, v1);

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

    store_acc_wb256(wb, g, tig, col_off, c);
    bar_wp(wp);
    mm_ws_f256<false>(c, wb, sm.W_hi, W1_lo, wh, lane);
    for_acc16(c, [&](int nt, float4& v) {
      const float2 b = *reinterpret_cast<const float2*>(&sm.b1[col_off + nt * 8 + 2 * tig]);
      v.x += b.x; v.y += b.y; v.z += b.x; v.w += b.y;
    });
    store_acc_f2(c, z1_out + (size_t)r0 * PF2 + col_off + 2 * tig,
                 z1_out + (size_t)r1 * PF2 + col_off + 2 * tig, v0, v1);
    bar_wp(wp);
  }
}

// ---- Stage 2 Fwd: silu(z1) @ W2 + b2 + x_n1 -> x_mlp; l0, eu -> l0_eu, y_ev ----------
struct Post256S2FwdSmem {
  __half W_hi[PF2][PSTR2];
  WarpBuf256 wb[PWP2];
  float red[PWP2][2][16][PND2];
  float l0[PBT2][PND2], eu[PBT2][PND2];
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
    int n, int ln1, int rms_norm) {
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
    load_acc_f2(c, z1 + (size_t)r0 * PF2 + col_off + 2 * tig, z1 + (size_t)r1 * PF2 + col_off + 2 * tig, v0, v1);
    for_acc16(c, [&](int, float4& v) { v = make_float4(silu_f(v.x), silu_f(v.y), silu_f(v.z), silu_f(v.w)); });
    store_acc_wb256(wb, g, tig, col_off, c);
    bar_wp(wp);  // syncs both wb AND sm.red for l0!

    if (wh == 0 && tig == 0) {
#pragma unroll
      for (int d = 0; d < PND2; ++d) {
        sm.l0[lr0][d] = (sm.red[wp][0][g][d] + sm.red[wp][1][g][d]) * sm.cdeg[d];
        sm.l0[lr1][d] = (sm.red[wp][0][g + 8][d] + sm.red[wp][1][g + 8][d]) * sm.cdeg[d];
      }
    }

    mm_ws_f256<false>(c, wb, sm.W_hi, W2_lo, wh, lane);
    for_acc16(c, [&](int nt, float4& v) {
      const int col = col_off + nt * 8 + 2 * tig;
      const float2 b = *reinterpret_cast<const float2*>(&sm.b2[col]);
      float2 x0 = ldg_f2(x1_r0 + nt * 8, v0), x1v = ldg_f2(x1_r1 + nt * 8, v1);
      eval_xn1<TAURI_FAST>(x0, x1v, sm.ln1_s, sm.ln1_b, ln1, rms_norm, col, st0.x, st1.x, st0.y, st1.y);
      v.x += b.x + x0.x; v.y += b.y + x0.y; v.z += b.x + x1v.x; v.w += b.y + x1v.y;
    });
    store_acc_f2(c, x_mlp_out + (size_t)r0 * PF2 + col_off + 2 * tig,
                 x_mlp_out + (size_t)r1 * PF2 + col_off + 2 * tig, v0, v1);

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
              ev.x * (1.f + sm.eu[lr][sm.mdeg[m]]), ev.y * (1.f + sm.eu[lr][sm.mdeg[m + 1]]));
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
    Acc16 c;
    load_acc_f2(c, x_mlp + (size_t)r0 * PF2 + col_off + 2 * tig, x_mlp + (size_t)r1 * PF2 + col_off + 2 * tig, v0, v1);
    store_acc_wb256(wb, g, tig, col_off, c);
    bar_wp(wp);
    mm_ws_f256<false>(c, wb, sm.W_hi, Wxs_lo, wh, lane);

    const float4 l0_0a = v0 ? __ldg(reinterpret_cast<const float4*>(l0_eu + (size_t)r0 * 16 + 0)) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 l0_0b = v0 ? __ldg(reinterpret_cast<const float4*>(l0_eu + (size_t)r0 * 16 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 l0_1a = v1 ? __ldg(reinterpret_cast<const float4*>(l0_eu + (size_t)r1 * 16 + 0)) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 l0_1b = v1 ? __ldg(reinterpret_cast<const float4*>(l0_eu + (size_t)r1 * 16 + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
    const float l0_0[PND2] = {l0_0a.x, l0_0a.y, l0_0a.z, l0_0a.w, l0_0b.x, l0_0b.y, l0_0b.z, l0_0b.w};
    const float l0_1[PND2] = {l0_1a.x, l0_1a.y, l0_1a.z, l0_1a.w, l0_1b.x, l0_1b.y, l0_1b.z, l0_1b.w};
    for_acc16(c, [&](int nt, float4& v) {
      const int col = col_off + nt * 8 + 2 * tig;
      const float2 b = *reinterpret_cast<const float2*>(&sm.bs[col]);
      const float2 xm0 = read_wb256_pair(wb, g, col), xm1 = read_wb256_pair(wb, g + 8, col);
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
    store_acc_f2(c, y_x + (size_t)r0 * PF2 + col_off + 2 * tig,
                 y_x + (size_t)r1 * PF2 + col_off + 2 * tig, v0, v1);
    bar_wp(wp);
  }
}

// ---- Stage 3 Bwd: y_ev + g_x_mlp = gx + gx @ Wxs^T + geu @ Wxe^T ---------------------
struct Post256S3BwdSmem {
  __half W_hi[PF2][PSTR2];
  WarpBuf256 wb[PWP2_B3];
  float red[PWP2_B3][2][16][PND2];
  float geu[PBT2_B3][PND2], gl0[PBT2_B3][PND2];
  float Wes[PND2][PF2], Wxe[PF2][PND2], Wee[PND2][PND2], cdeg[PND2];
  int mdeg[PM2];
};

__global__ void __launch_bounds__(PNW2_B3 * 32, 1) post256_bwd_s3(
    const float* __restrict__ ev1, const float* __restrict__ gx_out, const float* __restrict__ gev_out,
    const float* __restrict__ l0_eu, const __half* __restrict__ Wxs_hi, const __half* __restrict__ WxsT_lo,
    const float* __restrict__ Wex, const int* __restrict__ mdeg, const float* __restrict__ cdeg,
    float* __restrict__ g_x_mlp_out, float* __restrict__ y_ev, int n) {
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

    // 1. geu across (wh, tig)
    {
      float ga[PND2], gb[PND2];
#pragma unroll
      for (int d = 0; d < PND2; ++d) ga[d] = gb[d] = 0.f;
      const int m_base = (wh * 4 + tig) * 6;
#pragma unroll
      for (int k2 = 0; k2 < 6; k2 += 2) {
        const int m = m_base + k2;
        const float2 e0 = ldg_f2(ev1 + (size_t)r0 * PM2 + m, v0);
        const float2 e1 = ldg_f2(ev1 + (size_t)r1 * PM2 + m, v1);
        const float2 g0 = ldg_f2(gev_out + (size_t)r0 * PM2 + m, v0);
        const float2 g1 = ldg_f2(gev_out + (size_t)r1 * PM2 + m, v1);
        const int d0 = sm.mdeg[m], d1 = sm.mdeg[m + 1];
        ga[d0] = fmaf(g0.x, e0.x, ga[d0]); gb[d0] = fmaf(g1.x, e1.x, gb[d0]);
        ga[d1] = fmaf(g0.y, e0.y, ga[d1]); gb[d1] = fmaf(g1.y, e1.y, gb[d1]);
      }
#pragma unroll
      for (int d = 0; d < PND2; ++d) {
        ga[d] = sum4(ga[d]); gb[d] = sum4(gb[d]);
        if (tig == 0) { sm.red[wp][wh][g][d] = ga[d]; sm.red[wp][wh][g + 8][d] = gb[d]; }
      }
    }

    Acc16 c;
    load_acc_f2(c, gx_out + (size_t)r0 * PF2 + col_off + 2 * tig, gx_out + (size_t)r1 * PF2 + col_off + 2 * tig, v0, v1);
    store_acc_wb256(wb, g, tig, col_off, c);
    bar_wp(wp);  // syncs both wb and sm.red(geu)

    if (wh == 0 && tig == 0) {
#pragma unroll
      for (int d = 0; d < PND2; ++d) {
        sm.geu[lr0][d] = sm.red[wp][0][g][d] + sm.red[wp][1][g][d];
        sm.geu[lr1][d] = sm.red[wp][0][g + 8][d] + sm.red[wp][1][g + 8][d];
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
        sm.gl0[lr0][k] = acc0 * sm.cdeg[k]; sm.gl0[lr1][k] = acc1 * sm.cdeg[k];
      }
    }
    bar_wp(wp);
    {
      const float4 eu0a = v0 ? __ldg(reinterpret_cast<const float4*>(l0_eu + (size_t)r0 * 16 + 8))  : make_float4(0.f, 0.f, 0.f, 0.f);
      const float4 eu0b = v0 ? __ldg(reinterpret_cast<const float4*>(l0_eu + (size_t)r0 * 16 + 12)) : make_float4(0.f, 0.f, 0.f, 0.f);
      const float4 eu1a = v1 ? __ldg(reinterpret_cast<const float4*>(l0_eu + (size_t)r1 * 16 + 8))  : make_float4(0.f, 0.f, 0.f, 0.f);
      const float4 eu1b = v1 ? __ldg(reinterpret_cast<const float4*>(l0_eu + (size_t)r1 * 16 + 12)) : make_float4(0.f, 0.f, 0.f, 0.f);
      const float eu0[PND2] = {eu0a.x, eu0a.y, eu0a.z, eu0a.w, eu0b.x, eu0b.y, eu0b.z, eu0b.w};
      const float eu1[PND2] = {eu1a.x, eu1a.y, eu1a.z, eu1a.w, eu1b.x, eu1b.y, eu1b.z, eu1b.w};
      const int m_base = (wh * 4 + tig) * 6;
      auto write_ev = [&](int r, int lr, const float eu_r[PND2]) {
        float* dst = y_ev + (size_t)r * PM2;
#pragma unroll
        for (int k2 = 0; k2 < 6; k2 += 2) {
          const int m = m_base + k2;
          const int d0 = sm.mdeg[m], d1 = sm.mdeg[m + 1];
          const float2 gv = __ldg(reinterpret_cast<const float2*>(gev_out + (size_t)r * PM2 + m));
          const float2 ev = __ldg(reinterpret_cast<const float2*>(ev1 + (size_t)r * PM2 + m));
          *reinterpret_cast<float2*>(dst + m) = make_float2(
              fmaf(gv.x, 1.f + eu_r[d0], 2.f * ev.x * sm.gl0[lr][d0]),
              fmaf(gv.y, 1.f + eu_r[d1], 2.f * ev.y * sm.gl0[lr][d1]));
        }
      };
      if (v0) write_ev(r0, lr0, eu0);
      if (v1) write_ev(r1, lr1, eu1);
    }

    // 3. g_x_mlp = gx_out + gx_out @ Wxs^T + geu @ Wxe^T
    mm_ws_f256<true>(c, wb, sm.W_hi, WxsT_lo, wh, lane);
    float ge0[PND2], ge1[PND2];
#pragma unroll
    for (int d = 0; d < PND2; ++d) { ge0[d] = sm.geu[lr0][d]; ge1[d] = sm.geu[lr1][d]; }
    for_acc16(c, [&](int nt, float4& v) {
      const int col = col_off + nt * 8 + 2 * tig;
      const float2 gp0 = read_wb256_pair(wb, g, col), gp1 = read_wb256_pair(wb, g + 8, col);
      float s0x = v.x + gp0.x, s0y = v.y + gp0.y, s1x = v.z + gp1.x, s1y = v.w + gp1.y;
#pragma unroll
      for (int d = 0; d < PND2; ++d) {
        const float w0 = sm.Wxe[col][d], w1 = sm.Wxe[col + 1][d];
        s0x = fmaf(ge0[d], w0, s0x); s0y = fmaf(ge0[d], w1, s0y);
        s1x = fmaf(ge1[d], w0, s1x); s1y = fmaf(ge1[d], w1, s1y);
      }
      v = make_float4(s0x, s0y, s1x, s1y);
    });
    store_acc_f2(c, g_x_mlp_out + (size_t)r0 * PF2 + col_off + 2 * tig,
                 g_x_mlp_out + (size_t)r1 * PF2 + col_off + 2 * tig, v0, v1);
    bar_wp(wp);
  }
}

// ---- Stage 2 Bwd: g_z1 = (g_x_mlp @ W2^T) * dsilu(z1) --------------------------------
struct Post256S2BwdSmem {
  __half W_hi[PF2][PSTR2];
  WarpBuf256 wb[PWP2];
};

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
    const int base_row = tile * PBT2 + wp * 16, r0 = base_row + g, r1 = r0 + 8;
    const bool v0 = r0 < n, v1 = r1 < n;
    Acc16 c;
    load_acc_f2(c, g_x_mlp + (size_t)r0 * PF2 + col_off + 2 * tig, g_x_mlp + (size_t)r1 * PF2 + col_off + 2 * tig, v0, v1);
    store_acc_wb256(wb, g, tig, col_off, c);
    bar_wp(wp);
    mm_ws_f256<true>(c, wb, sm.W_hi, W2T_lo, wh, lane);
    const float *z1_r0 = z1 + (size_t)r0 * PF2 + col_off + 2 * tig;
    const float *z1_r1 = z1 + (size_t)r1 * PF2 + col_off + 2 * tig;
    for_acc16(c, [&](int nt, float4& v) {
      const float2 z0 = ldg_f2(z1_r0 + nt * 8, v0), z1v = ldg_f2(z1_r1 + nt * 8, v1);
      v = make_float4(v.x * dsilu_f(z0.x), v.y * dsilu_f(z0.y), v.z * dsilu_f(z1v.x), v.w * dsilu_f(z1v.y));
    });
    store_acc_f2(c, g_z1_out + (size_t)r0 * PF2 + col_off + 2 * tig,
                 g_z1_out + (size_t)r1 * PF2 + col_off + 2 * tig, v0, v1);
    bar_wp(wp);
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
    Acc16 c;
    load_acc_f2(c, g_z1 + (size_t)r0 * PF2 + col_off + 2 * tig, g_z1 + (size_t)r1 * PF2 + col_off + 2 * tig, v0, v1);
    store_acc_wb256(wb, g, tig, col_off, c);
    bar_wp(wp);
    mm_ws_f256<true>(c, wb, sm.W_hi, W1T_lo, wh, lane);

    const float *x1_r0 = x1 + (size_t)r0 * PF2 + col_off + 2 * tig;
    const float *x1_r1 = x1 + (size_t)r1 * PF2 + col_off + 2 * tig;
    const float *gm_r0 = g_x_mlp + (size_t)r0 * PF2 + col_off + 2 * tig;
    const float *gm_r1 = g_x_mlp + (size_t)r1 * PF2 + col_off + 2 * tig;
    const float2 st0 = ldg_f2(ln1_st + (size_t)r0 * 2, v0);
    const float2 st1 = ldg_f2(ln1_st + (size_t)r1 * 2, v1);

    float dot0 = 0.f, dot1 = 0.f;
    for_acc16(c, [&](int nt, float4& v) {
      const int col = col_off + nt * 8 + 2 * tig;
      const float2 xm0 = ldg_f2(gm_r0 + nt * 8, v0), xm1 = ldg_f2(gm_r1 + nt * 8, v1);
      const float2 x0_raw = ldg_f2(x1_r0 + nt * 8, v0), x1_raw = ldg_f2(x1_r1 + nt * 8, v1);
      float2 x0 = x0_raw, x1v = x1_raw;
      eval_xn1<TAURI_FAST>(x0, x1v, sm.ln1_s, sm.ln1_b, ln1, rms_norm, col, st0.x, st1.x, st0.y, st1.y);
      v = make_float4(xm0.x + v.x * dsilu_f(x0.x), xm0.y + v.y * dsilu_f(x0.y),
                      xm1.x + v.z * dsilu_f(x1v.x), xm1.y + v.w * dsilu_f(x1v.y));
      if (TAURI_FAST || (ln1 && rms_norm)) {
        dot0 = fmaf(v.x, x0_raw.x, fmaf(v.y, x0_raw.y, dot0));
        dot1 = fmaf(v.z, x1_raw.x, fmaf(v.w, x1_raw.y, dot1));
      }
    });
    if (TAURI_FAST || (ln1 && rms_norm)) {
      red_wp2(sm.red, wp, wh, g, tig, dot0, dot1);
      const float k0 = dot0 * INV_PF2 * st0.x * st0.x, k1 = dot1 * INV_PF2 * st1.x * st1.x;
      for_acc16(c, [&](int nt, float4& v) {
        const float2 x0 = ldg_f2(x1_r0 + nt * 8, v0), x1v = ldg_f2(x1_r1 + nt * 8, v1);
        v = make_float4(st0.x * (v.x - x0.x * k0), st0.x * (v.y - x0.y * k0),
                        st1.x * (v.z - x1v.x * k1), st1.x * (v.w - x1v.y * k1));
      });
    } else if (ln1) {
      float dm0 = 0.f, dm1 = 0.f, dv0 = 0.f, dv1 = 0.f;
      for_acc16(c, [&](int nt, const float4& v) {
        const float2 sc = *reinterpret_cast<const float2*>(&sm.ln1_s[col_off + nt * 8 + 2 * tig]);
        const float2 x0 = ldg_f2(x1_r0 + nt * 8, v0), x1v = ldg_f2(x1_r1 + nt * 8, v1);
        const float a0x = v.x * sc.x, a0y = v.y * sc.y, a1x = v.z * sc.x, a1y = v.w * sc.y;
        dm0 += a0x + a0y; dm1 += a1x + a1y;
        dv0 = fmaf(a0x, x0.x - st0.y, fmaf(a0y, x0.y - st0.y, dv0));
        dv1 = fmaf(a1x, x1v.x - st1.y, fmaf(a1y, x1v.y - st1.y, dv1));
      });
      red_wp4(sm.red, wp, wh, g, tig, dm0, dm1, dv0, dv1);
      dm0 *= INV_PF2; dm1 *= INV_PF2; dv0 *= INV_PF2 * st0.x * st0.x; dv1 *= INV_PF2 * st1.x * st1.x;
      for_acc16(c, [&](int nt, float4& v) {
        const float2 sc = *reinterpret_cast<const float2*>(&sm.ln1_s[col_off + nt * 8 + 2 * tig]);
        const float2 x0 = ldg_f2(x1_r0 + nt * 8, v0), x1v = ldg_f2(x1_r1 + nt * 8, v1);
        v = make_float4(st0.x * (v.x * sc.x - dm0 - (x0.x - st0.y) * dv0),
                        st0.x * (v.y * sc.y - dm0 - (x0.y - st0.y) * dv0),
                        st1.x * (v.z * sc.x - dm1 - (x1v.x - st1.y) * dv1),
                        st1.x * (v.w * sc.y - dm1 - (x1v.y - st1.y) * dv1));
      });
    }
    store_acc_f2(c, y_x + (size_t)r0 * PF2 + col_off + 2 * tig,
                 y_x + (size_t)r1 * PF2 + col_off + 2 * tig, v0, v1);
    bar_wp(wp);
  }
}

static ffi::Error FusedPostFwd256Impl(
    cudaStream_t stream, F32 x1, F32 ev1, F16Buf W_hi, F16Buf W_lo, F32 b1, F32 b2, F32 Wex, F32 bex,
    F32 ln1_s, F32 ln1_b, F32 ln2_s, F32 ln2_b, S32 mdeg, F32 cdeg,
    RF32 y_x, RF32 y_ev, RF32 z1_out, RF32 x_mlp_out, RF32 l0_eu_out, RF32 ln1_st_out,
    int64_t ln1, int64_t ln2, int64_t rms_norm) {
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
        n, (int)ln1, (int)rms_norm);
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
        n, (int)ln1, (int)rms_norm);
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
    int64_t ln1, int64_t ln2, int64_t rms_norm) {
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
      tmp_gxmlp->typed_data(), y_ev->typed_data(), n);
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

template <bool TF32_X3>
__global__ void __launch_bounds__(JNW * 32, 2) fused_project_fwd_f32(
    const float *__restrict__ xt, const float *__restrict__ W_qkv,
    float *__restrict__ qk1, float *__restrict__ v1, float *__restrict__ qk2,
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
    store_qk_f32(sm_io[warp], qk1, q, k, base_row, n, F, h, lane, g, tig);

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
    store_qk_f32(sm_io[warp], qk2, q, k, base_row, n, F, h, lane, g, tig);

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

template <bool TF32_X3, bool DO_NORM_M, bool TAKE_K>
__device__ __forceinline__ void proj_bwd_step_f32(
    float gx[4][4], float sm_io[16][JSTR], const float sm_qk[16][JSTR_QK],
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
        const float4 q0 = *reinterpret_cast<const float4*>(&sm_qk[g][2 * c]);
        const float4 q1 = *reinterpret_cast<const float4*>(&sm_qk[g + 8][2 * c]);
        const float u00 = TAKE_K ? q0.y : q0.x, u01 = TAKE_K ? q0.w : q0.z;
        const float u10 = TAKE_K ? q1.y : q1.x, u11 = TAKE_K ? q1.w : q1.z;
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
__global__ void __launch_bounds__(JNW * 32, 2) fused_project_bwd_f32(
    const float *__restrict__ qk1, const float *__restrict__ qk2, const float *__restrict__ inv_rms,
    const float *__restrict__ gq1, const float *__restrict__ gk1, const float *__restrict__ gv1,
    const float *__restrict__ gq2, const float *__restrict__ gk2,
    const float *__restrict__ W_qkv, float *__restrict__ gx_out, int n, int nh, int do_norm) {
  extern __shared__ uint8_t raw[];
  float* smW = reinterpret_cast<float*>(raw);
  auto sm_io = reinterpret_cast<float(*)[16][JSTR]>(smW + (size_t)160 * JSTR);
  auto sm_qk = reinterpret_cast<float(*)[16][JSTR_QK]>(sm_io + JNW);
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

    if (do_norm) load_qk_f32_smem(sm_qk[warp], qk1, base_row, n, F, h, lane);
    proj_bwd_step_f32<TF32_X3, true, false>(gx, sm_io[warp], sm_qk[warp], gq1, smW + 0 * JSTR,  ir0_v.x, ir1_v.x, base_row, n, F, h, lane, g, tig, do_norm);
    proj_bwd_step_f32<TF32_X3, true, true> (gx, sm_io[warp], sm_qk[warp], gk1, smW + 32 * JSTR, ir0_v.y, ir1_v.y, base_row, n, F, h, lane, g, tig, do_norm);
    proj_bwd_step_f32<TF32_X3, false, false>(gx, sm_io[warp], sm_qk[warp], gv1, smW + 64 * JSTR, 1.f,     1.f,     base_row, n, F, h, lane, g, tig, do_norm);
    if (do_norm) load_qk_f32_smem(sm_qk[warp], qk2, base_row, n, F, h, lane);
    proj_bwd_step_f32<TF32_X3, true, false>(gx, sm_io[warp], sm_qk[warp], gq2, smW + 96 * JSTR, ir0_v.z, ir1_v.z, base_row, n, F, h, lane, g, tig, do_norm);
    proj_bwd_step_f32<TF32_X3, true, true> (gx, sm_io[warp], sm_qk[warp], gk2, smW + 128 * JSTR,ir0_v.w, ir1_v.w, base_row, n, F, h, lane, g, tig, do_norm);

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
static ffi::Error FusedProjectFwdF32Impl(
    cudaStream_t stream, F32 xt, F32 W_qkv,
    RF32 qk1, RF32 v1, RF32 qk2, RF32 inv_rms, int64_t nh, int64_t do_norm) {
  const int n = (int)xt.dimensions()[0];
  if (n <= 0) return launch_status();
  const size_t smem = ((size_t)160 * JSTR + (size_t)JNW * 16 * JSTR) * sizeof(float);
  const int total_tiles = (n + JBT - 1) / JBT;
  const int gx = min(max(1, (2 * num_sms()) / (int)nh), total_tiles);
  fused_project_fwd_f32<TF32_X3><<<dim3(gx, (unsigned)nh), JNW * 32, smem, stream>>>(
      xt.typed_data(), W_qkv.typed_data(),
      qk1->typed_data(), v1->typed_data(), qk2->typed_data(),
      inv_rms->typed_data(), n, (int)nh, (int)do_norm);
  return launch_status();
}

template <bool TF32_X3>
static ffi::Error FusedProjectBwdF32Impl(
    cudaStream_t stream, F32 qk1, F32 qk2, F32 inv_rms, F32 gq1, F32 gk1, F32 gv1, F32 gq2, F32 gk2, F32 W_qkv,
    RF32 gx_out, int64_t nh, int64_t do_norm) {
  const int n = (int)gq1.dimensions()[0];
  if (n <= 0) return launch_status();
  const size_t smem = ((size_t)160 * JSTR + (size_t)JNW * 16 * (JSTR + JSTR_QK)) * sizeof(float);
  const int total_tiles = (n + JBT - 1) / JBT;
  const int gx = min(max(1, (2 * num_sms()) / (int)nh), total_tiles);
  fused_project_bwd_f32<TF32_X3><<<dim3(gx, (unsigned)nh), JNW * 32, smem, stream>>>(
      qk1.typed_data(), qk2.typed_data(),
      inv_rms.typed_data(), gq1.typed_data(), gk1.typed_data(), gv1.typed_data(),
      gq2.typed_data(), gk2.typed_data(), W_qkv.typed_data(), gx_out->typed_data(), n, (int)nh, (int)do_norm);
  return launch_status();
}

// ===================================================================================== //
// 4. FusedHeadsFwd & FusedHeadsBwd for F=128 & F=256, H=384 (splits=(128, 256, 320))
//    Warp-independent FP16x3 (22-bit mantissa) with per-row scale factoring in backward
//    (full FP32 dynamic range, zero h_all HBM traffic, zero saved activations).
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
#pragma unroll 1
  for (int kt = 0; kt < PKT2; ++kt) {
    uint32_t ahi[4], alo[4];
    ldm_a4_f16(ahi, &wb.hi[0][kt * 16], PSTR2, lane);
    ldm_a4_f16(alo, &wb.lo[0][kt * 16], PSTR2, lane);
    const uint4* wlo_kt = wlo_base + kt * (8 * 32);
    for_acc16_pair(out, [&](int nt2, float4& v0, float4& v1) {
      uint32_t bhi[4];
      ldm_b4_f16(bhi, &W_hi[nt2 * 8][kt * 16], PSTR2, lane);
      const uint4 bl = __ldg(wlo_kt + (nt2 >> 1) * 32);
      mma_f16_4(v0, alo, bhi[0], bhi[1]); mma_f16_4(v1, alo, bhi[2], bhi[3]);
      mma_f16_4(v0, ahi, bl.x, bl.y);     mma_f16_4(v1, ahi, bl.z, bl.w);
    });
  }
  for_acc16(out, [&](int, float4& v) {
    v.x *= INV_LO_SCALE; v.y *= INV_LO_SCALE; v.z *= INV_LO_SCALE; v.w *= INV_LO_SCALE;
  });
#pragma unroll 1
  for (int kt = 0; kt < PKT2; ++kt) {
    uint32_t ahi[4];
    ldm_a4_f16(ahi, &wb.hi[0][kt * 16], PSTR2, lane);
    for_acc16_pair(out, [&](int nt2, float4& v0, float4& v1) {
      uint32_t bhi[4];
      ldm_b4_f16(bhi, &W_hi[nt2 * 8][kt * 16], PSTR2, lane);
      mma_f16_4(v0, ahi, bhi[0], bhi[1]);
      mma_f16_4(v1, ahi, bhi[2], bhi[3]);
    });
  }
}

__device__ __forceinline__ void mm_wb_256x64(
    Acc8& out, const WarpBuf256& wb, const __half W_hi[PF][PSTR2],
    const __half* __restrict__ W_lo_ptr, int wh, int lane) {
  const int n_off = wh * 64;
  for_acc8(out, [&](int, float4& v) { v = make_float4(0.f, 0.f, 0.f, 0.f); });
  const uint4* wlo_base = reinterpret_cast<const uint4*>(W_lo_ptr) + (wh * 4) * 32 + lane;
#pragma unroll 1
  for (int kt = 0; kt < PKT2; ++kt) {
    uint32_t ahi[4], alo[4];
    ldm_a4_f16(ahi, &wb.hi[0][kt * 16], PSTR2, lane);
    ldm_a4_f16(alo, &wb.lo[0][kt * 16], PSTR2, lane);
    const uint4* wlo_kt = wlo_base + kt * (8 * 32);
    for_acc8_pair(out, [&](int nt2, float4& v0, float4& v1) {
      uint32_t bhi[4];
      ldm_b4_f16(bhi, &W_hi[n_off + nt2 * 8][kt * 16], PSTR2, lane);
      const uint4 bl = __ldg(wlo_kt + (nt2 >> 1) * 32);
      mma_f16_4(v0, alo, bhi[0], bhi[1]); mma_f16_4(v1, alo, bhi[2], bhi[3]);
      mma_f16_4(v0, ahi, bl.x, bl.y);     mma_f16_4(v1, ahi, bl.z, bl.w);
    });
  }
  for_acc8(out, [&](int, float4& v) {
    v.x *= INV_LO_SCALE; v.y *= INV_LO_SCALE; v.z *= INV_LO_SCALE; v.w *= INV_LO_SCALE;
  });
#pragma unroll 1
  for (int kt = 0; kt < PKT2; ++kt) {
    uint32_t ahi[4];
    ldm_a4_f16(ahi, &wb.hi[0][kt * 16], PSTR2, lane);
    for_acc8_pair(out, [&](int nt2, float4& v0, float4& v1) {
      uint32_t bhi[4];
      ldm_b4_f16(bhi, &W_hi[n_off + nt2 * 8][kt * 16], PSTR2, lane);
      mma_f16_4(v0, ahi, bhi[0], bhi[1]);
      mma_f16_4(v1, ahi, bhi[2], bhi[3]);
    });
  }
}

__device__ __forceinline__ void mm_wb_128x128_trans_f256(
    Acc16& out, const WarpBuf128& wb, const __half W_hi[PF][PSTR2],
    const __half* __restrict__ W_lo_bwd, int wh, int lane) {
  const int col_off = wh * 128;
  for_acc16(out, [&](int, float4& v) { v = make_float4(0.f, 0.f, 0.f, 0.f); });
  const uint4* wlo_base = reinterpret_cast<const uint4*>(W_lo_bwd) + (wh * 8) * 32 + lane;
#pragma unroll 1
  for (int kt = 0; kt < PKT; ++kt) {
    uint32_t ahi[4], alo[4];
    ldm_a4_f16(ahi, &wb.hi[0][kt * 16], PSTR, lane);
    ldm_a4_f16(alo, &wb.lo[0][kt * 16], PSTR, lane);
    const uint4* wlo_kt = wlo_base + kt * (16 * 32);
    for_acc16_pair(out, [&](int nt2, float4& v0, float4& v1) {
      uint32_t bhi[4];
      ldm_b4_f16_trans(bhi, &W_hi[kt * 16][col_off + nt2 * 8], PSTR2, lane);
      const uint4 bl = __ldg(wlo_kt + (nt2 >> 1) * 32);
      mma_f16_4(v0, alo, bhi[0], bhi[1]); mma_f16_4(v1, alo, bhi[2], bhi[3]);
      mma_f16_4(v0, ahi, bl.x, bl.y);     mma_f16_4(v1, ahi, bl.z, bl.w);
    });
  }
  for_acc16(out, [&](int, float4& v) {
    v.x *= INV_LO_SCALE; v.y *= INV_LO_SCALE; v.z *= INV_LO_SCALE; v.w *= INV_LO_SCALE;
  });
#pragma unroll 1
  for (int kt = 0; kt < PKT; ++kt) {
    uint32_t ahi[4];
    ldm_a4_f16(ahi, &wb.hi[0][kt * 16], PSTR, lane);
    for_acc16_pair(out, [&](int nt2, float4& v0, float4& v1) {
      uint32_t bhi[4];
      ldm_b4_f16_trans(bhi, &W_hi[kt * 16][col_off + nt2 * 8], PSTR2, lane);
      mma_f16_4(v0, ahi, bhi[0], bhi[1]);
      mma_f16_4(v1, ahi, bhi[2], bhi[3]);
    });
  }
}

__device__ __forceinline__ int clamp_z(int zv) { return (zv >= 0 && zv < H_ZLEN) ? zv : 0; }

// ---- F=128 FusedHeadsFwd & FusedHeadsBwd ----------------------------------------------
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
    // Chunk 0: energy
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

    // Chunk 1: charge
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

    // Chunk 2: a0 (0..63) and c6 (64..127)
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
    // Chunk 0: energy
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

    // Chunk 1: charge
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

    // Chunk 2: a0 (0..63) and c6 (64..127)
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
    F16Buf W_hi, F16Buf W_lo, F32 b1, F32 w2, F32 b2, F32 ztab, RF32 gx_out) {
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
  heads256_bwd_stage<2><<<grid, H_NW_B256 * 32, sizeof(Heads256BwdSmem), stream>>>(
      x.typed_data(), z.typed_data(), ga.typed_data(), gc.typed_data(),
      whi + 2 * CSZ, wlo_f + 2 * CSZ, wlo_b + 2 * CSZ,
      b1.typed_data() + 2 * PF, w2.typed_data() + 2 * PF, b2.typed_data(), ztab.typed_data(), gx_out->typed_data(), n);
  return launch_status();
}


}  // namespace post_proj

extern "C" void PostSmemSizes(int* out) {
  using namespace post_proj;
  auto mx = [](int a, int b) { return a > b ? a : b; };
  const int pjf = (int)((160 * JSTR + JNW * 16 * JSTR) * sizeof(float));
  const int pjb = (int)((160 * JSTR + JNW * 16 * (JSTR + JSTR_QK)) * sizeof(float));
  const int p128 = mx((int)sizeof(PostFwdSmem), (int)sizeof(PostBwdSmem));
  int p256 = mx((int)sizeof(Post256S1Smem), (int)sizeof(Post256S2FwdSmem));
  p256 = mx(p256, mx((int)sizeof(Post256S3FwdSmem), (int)sizeof(Post256S3BwdSmem)));
  p256 = mx(p256, (int)sizeof(Post256S2BwdSmem));
  const int h128 = mx((int)sizeof(Heads128FwdSmem), (int)sizeof(Heads128BwdSmem));
  const int h256 = mx((int)sizeof(Heads256FwdSmem), (int)sizeof(Heads256BwdSmem));
  out[0] = mx(pjf, pjb);
  out[1] = p128;
  out[2] = p256;
  out[3] = h128;
  out[4] = h256;
}

extern "C" int InitPostSmem(int dev) {
  using namespace post_proj;
  DeviceGuard guard(dev);
  if (guard.err != cudaSuccess) return (int)guard.err;
  const int pf_smem = (int)sizeof(PostFwdSmem);
  const int pb_smem = (int)sizeof(PostBwdSmem);
  const int p2s1_smem = (int)sizeof(Post256S1Smem);
  const int p2s2f_smem = (int)sizeof(Post256S2FwdSmem);
  const int p2s3f_smem = (int)sizeof(Post256S3FwdSmem);
  const int p2s3b_smem = (int)sizeof(Post256S3BwdSmem);
  const int p2s2b_smem = (int)sizeof(Post256S2BwdSmem);
  const int hf128_smem = (int)sizeof(Heads128FwdSmem);
  const int hb128_smem = (int)sizeof(Heads128BwdSmem);
  const int hf256_smem = (int)sizeof(Heads256FwdSmem);
  const int hb256_smem = (int)sizeof(Heads256BwdSmem);
  const int pjf_smem = (int)((160 * JSTR + JNW * 16 * JSTR) * sizeof(float));
  const int pjb_smem = (int)((160 * JSTR + JNW * 16 * (JSTR + JSTR_QK)) * sizeof(float));
  int max_optin = 0;
  cudaError_t e = cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, guard.target);
  if (e != cudaSuccess) return (int)e;
  cudaError_t err = cudaSuccess;
  auto opt = [&](auto fn, int req) -> cudaError_t {
    return (req <= max_optin) ? cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, req) : cudaSuccess;
  };
  auto check = [&](cudaError_t r) { if (err == cudaSuccess && r != cudaSuccess) err = r; };
  check(opt(fused_post_fwd_f128<true,  true,  false>, pf_smem));
  check(opt(fused_post_fwd_f128<true,  true,  true>,  pf_smem));
  check(opt(fused_post_fwd_f128<true,  false, false>, pf_smem));
  check(opt(fused_post_bwd_f128<true,  true>,         pb_smem));
  check(opt(fused_post_bwd_f128<true,  false>,        pb_smem));
  check(opt(fused_post_bwd_f128_saved,                pb_smem));
  check(opt(post256_fwd_s1<true>,              p2s1_smem));
  check(opt(post256_fwd_s1<false>,             p2s1_smem));
  check(opt(post256_fwd_s2<true>,              p2s2f_smem));
  check(opt(post256_fwd_s2<false>,             p2s2f_smem));
  check(opt(post256_fwd_s3,                    p2s3f_smem));
  check(opt(post256_bwd_s3,                    p2s3b_smem));
  check(opt(post256_bwd_s2,                    p2s2b_smem));
  check(opt(post256_bwd_s1<true>,              p2s1_smem));
  check(opt(post256_bwd_s1<false>,             p2s1_smem));
  check(opt(heads128_fwd,                      hf128_smem));
  check(opt(heads128_bwd,                      hb128_smem));
  check(opt(heads256_fwd,                      hf256_smem));
  check(opt(heads256_bwd_stage<0>,             hb256_smem));
  check(opt(heads256_bwd_stage<1>,             hb256_smem));
  check(opt(heads256_bwd_stage<2>,             hb256_smem));
  check(opt(fused_project_fwd_f32<true>, pjf_smem));
  check(opt(fused_project_bwd_f32<true>, pjb_smem));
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

#define HEADS_FWD_BIND()                                                                                  \
  ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()                                               \
      .Arg<F32>().Arg<S32>().Arg<F16Arg>().Arg<F16Arg>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()      \
      .Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>()

#define HEADS_BWD_BIND()                                                                                  \
  ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()                                               \
      .Arg<F32>().Arg<S32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()                                  \
      .Arg<F16Arg>().Arg<F16Arg>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Ret<F32>()

SO3LR_FFI_HANDLER(FusedPostFwdFP16X3, post_proj::FusedPostFwdImpl<true>, POST_FWD_BIND());
SO3LR_FFI_HANDLER(FusedPostBwdFP16X3, post_proj::FusedPostBwdImpl<true>, POST_BWD_BIND());
SO3LR_FFI_HANDLER(FusedPostFwdFP16X3Saved, post_proj::FusedPostFwdSavedImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F32>().Arg<F32>().Arg<F16Arg>().Arg<F16Arg>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<S32>().Arg<F32>()
        .Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>()
        .Attr<int64_t>("ln1").Attr<int64_t>("ln2").Attr<int64_t>("rms_norm"));
SO3LR_FFI_HANDLER(FusedPostBwdFP16X3Saved, post_proj::FusedPostBwdSavedImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Arg<F16Arg>().Arg<F16Arg>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<S32>().Arg<F32>()
        .Ret<F32>().Ret<F32>().Attr<int64_t>("ln1").Attr<int64_t>("ln2").Attr<int64_t>("rms_norm"));
SO3LR_FFI_HANDLER(FusedPostFwd256, post_proj::FusedPostFwd256Impl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F32>().Arg<F32>().Arg<F16Arg>().Arg<F16Arg>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<S32>().Arg<F32>()
        .Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>()
        .Attr<int64_t>("ln1").Attr<int64_t>("ln2").Attr<int64_t>("rms_norm"));
SO3LR_FFI_HANDLER(FusedPostBwd256, post_proj::FusedPostBwd256Impl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Arg<F16Arg>().Arg<F16Arg>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<S32>().Arg<F32>()
        .Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>()
        .Attr<int64_t>("ln1").Attr<int64_t>("ln2").Attr<int64_t>("rms_norm"));

SO3LR_FFI_HANDLER(FusedHeadsFwd128, post_proj::FusedHeadsFwd128Impl, HEADS_FWD_BIND());
SO3LR_FFI_HANDLER(FusedHeadsBwd128, post_proj::FusedHeadsBwd128Impl, HEADS_BWD_BIND());
SO3LR_FFI_HANDLER(FusedHeadsFwd256, post_proj::FusedHeadsFwd256Impl, HEADS_FWD_BIND());
SO3LR_FFI_HANDLER(FusedHeadsBwd256, post_proj::FusedHeadsBwd256Impl, HEADS_BWD_BIND());

SO3LR_FFI_HANDLER(FusedProjectFwdTF32X3_F32, post_proj::FusedProjectFwdF32Impl<true>,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<F32>().Arg<F32>()
        .Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>()
        .Attr<int64_t>("nh").Attr<int64_t>("do_norm"));

SO3LR_FFI_HANDLER(FusedProjectBwdTF32X3_F32, post_proj::FusedProjectBwdF32Impl<true>,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Ret<F32>().Attr<int64_t>("nh").Attr<int64_t>("do_norm"));
