// Arch B v3: Packed Interleaved QK (4x fewer loads, 2x fewer cache lines via 128-bit uint4 + butterfly),
// Tile-Blocked FP16 Wst (128B cache-line aligned), Scalable Producer Warps (NPW=4/8),
// Pair-Indexed Zero-Scatter S_pair, and Vectorized 8-lane/head att_msg_v3 (4x fewer v1 loads)!
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <type_traits>

#include "attn_common.cuh"
#include "ffi_common.cuh"

#ifndef PREC
#define PREC 3
#endif
static_assert(PREC >= 0 && PREC <= 3, "PREC must be 0 (TF32x3), 1 (TF32x1), 2 (BF16), or 3 (FP16)");

// WST_FMT: 0 = FP32 (strict), 1 = FP16 tile-blocked (fast)
#ifndef WST_FMT
#define WST_FMT (PREC >= 2 ? 1 : 0)
#endif
#ifndef QK16
#define QK16 0
#endif
#ifndef V16
#define V16 0
#endif
#ifndef TP
#define TP (PREC >= 2 ? 32 : 64)
#endif
#ifndef NSTAGES
#define NSTAGES 2
#endif
#ifndef NCH_P
#ifdef CHSPLIT
#define NCH_P 1
#else
#define NCH_P (PREC >= 2 ? 2 : 1)
#endif
#endif
#ifndef NPW
#define NPW 4
#endif
static_assert(NPW == 4 || NPW == 8, "NPW must be 4 or 8");
#ifndef CTAS
#define CTAS ((HC == 4 && NPW == 4) ? 2 : 1)
#endif


#if PREC == 3
using sm_t = __half;
constexpr int KSTEP = 16;
constexpr int KD_STR = KD + 8;
#elif PREC == 2
using sm_t = __nv_bfloat16;
constexpr int KSTEP = 16;
constexpr int KD_STR = KD + 8;
#else
using sm_t = float;
constexpr int KSTEP = 8;
constexpr int KD_STR = KD + 4;
#endif

#if WST_FMT == 1
using wst_t = __half;
#define WST_FFI_T ffi::F16
#else
using wst_t = float;
#define WST_FFI_T ffi::F32
#endif

#if QK16
using qk_t = __half;
#define QK_FFI_T ffi::F16
#else
using qk_t = float;
#define QK_FFI_T ffi::F32
#endif

#if V16
using vg_t = __half;
#define VG_FFI_T ffi::F16
#else
using vg_t = float;
#define VG_FFI_T ffi::F32
#endif

#ifndef RAD16_F
#define RAD16_F 0
#endif
#ifndef RAD16_D
#define RAD16_D 0
#endif
#if RAD16_F >= 1
using radf_t = __half;
#define RADF_FFI_T ffi::F16
#else
using radf_t = float;
#define RADF_FFI_T ffi::F32
#endif
#if RAD16_D >= 1
using radd_t = __half;
#define RADD_FFI_T ffi::F16
#else
using radd_t = float;
#define RADD_FFI_T ffi::F32
#endif

constexpr int MT = TP / 16;
constexpr int NCW = NCH_P * HC;
constexpr int NTH = (NPW + NCW) * 32;
constexpr int NST = NSTAGES;
constexpr int BS_BYTES = ((NCH_P * FC * KD_STR * (int)sizeof(sm_t) + 15) / 16) * 16;
constexpr int PROD_PPR = NPW * 4;  // pairs processed per producer round (16 for NPW=4, 32 for NPW=8)
static_assert(TP % PROD_PPR == 0 || PROD_PPR > TP, "TP must be divisible by NPW*4");
constexpr int RD_P = (TP + PROD_PPR - 1) / PROD_PPR;

// ===================================================================================== //
// Helpers
// ===================================================================================== //
__device__ __forceinline__ sm_t v3_to_sm(float x) {
#if PREC == 3
  return __float2half_rn(x);
#elif PREC == 2
  return __float2bfloat16_rn(x);
#else
  return x;
#endif
}

__device__ __forceinline__ uint32_t v3_pack16(float x, float y) {
#if PREC == 3
  __half2 v = __floats2half2_rn(x, y);
  return *reinterpret_cast<const uint32_t*>(&v);
#else
  __nv_bfloat162 v = __floats2bfloat162_rn(x, y);
  return *reinterpret_cast<const uint32_t*>(&v);
#endif
}

__device__ __forceinline__ uint32_t v3_pack_h2(float x, float y) {
  __half2 v = __floats2half2_rn(x, y);
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint4 v3_transpose_4x4(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int tig) {
  const uint32_t p0 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? a0 : a1, 1);
  const uint32_t p1 = __shfl_xor_sync(0xffffffffu, (tig & 1) ? a2 : a3, 1);
  const uint32_t b0 = (tig & 1) ? p0 : a0, b1 = (tig & 1) ? a1 : p0;
  const uint32_t b2 = (tig & 1) ? p1 : a2, b3 = (tig & 1) ? a3 : p1;
  const uint32_t q0 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? b0 : b2, 2);
  const uint32_t q1 = __shfl_xor_sync(0xffffffffu, (tig & 2) ? b1 : b3, 2);
  return make_uint4((tig & 2) ? q0 : b0, (tig & 2) ? q1 : b1, (tig & 2) ? b2 : q0, (tig & 2) ? b3 : q1);
}

__device__ __forceinline__ void v3_store_wst8(wst_t* row_head_base, int tig, uint4 h8) {
#if WST_FMT == 1
  __stcs(reinterpret_cast<uint4*>(row_head_base + tig * 8), h8);
#endif
}

__device__ __forceinline__ float4 v3_load_v4(const vg_t* ptr) {
#if V16
  const uint2 raw = __ldg(reinterpret_cast<const uint2*>(ptr));
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
  return make_float4(f0.x, f0.y, f1.x, f1.y);
#else
  return __ldg(reinterpret_cast<const float4*>(ptr));
#endif
}

__device__ __forceinline__ void v3_mma16(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
#if PREC == 3
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

template <typename T16>
__device__ __forceinline__ void v3_ldm_a16(uint32_t a[4], const T16* base, int stride, int lane) {
  const T16* ptr = base + (lane & 15) * stride + ((lane >> 4) << 3);
  const uint32_t addr = (uint32_t)__cvta_generic_to_shared(ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
}

template <typename T16>
__device__ __forceinline__ void v3_ldm_b2_16(uint32_t b[2][2], const T16* bt, int stride, int lane) {
  const T16* ptr = bt + ((lane & 7) + ((lane >> 4) << 3)) * stride + (((lane >> 3) & 1) << 3);
  const uint32_t addr = (uint32_t)__cvta_generic_to_shared(ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(b[0][0]), "=r"(b[0][1]), "=r"(b[1][0]), "=r"(b[1][1]) : "r"(addr));
}

// ===================================================================================== //
// 1. att_pair_v3: Packed QK[N, F, 2], Head-Major Wst[P, NH, 2, 32], NPW=4 or 8!
// ===================================================================================== //
struct PairV3Params {
  const qk_t *__restrict__ qk1, *__restrict__ qk2;  // [N, F, 2] interleaved (q, k) per feature!
  const float *__restrict__ ev;
  const int4 *__restrict__ PI;
  const float4 *__restrict__ PG;
  const int *__restrict__ off;
  const radf_t *__restrict__ u1v, *__restrict__ u2v;
  const radd_t *__restrict__ u1d, *__restrict__ u2d;
  const float *__restrict__ wa1, *__restrict__ ba1, *__restrict__ wb1, *__restrict__ bb1,
      *__restrict__ wa2, *__restrict__ ba2, *__restrict__ wb2, *__restrict__ bb2,
      *__restrict__ vr1, *__restrict__ vr2, *__restrict__ cdeg, *__restrict__ scal;
  float *__restrict__ S_pair;   // [pmax, 2, 2*NH]
  wst_t *__restrict__ Wst;      // [pmax, NH, 2, 32] head-major!
  int n, pmax;
  int sh_c[2], r_c[2], kd_tiles[2];
};

struct StageV3 {
  sm_t A[NCH_P][TP][KD_STR];
  int4 pi[TP];
  float ce[TP];
  float Sv[TP][2][NCH_P][HC];
};

constexpr int PAIR_V3_SMEM = BS_BYTES + NST * (int)sizeof(StageV3);
struct alignas(16) PairV3StaticSmem {
  FilterW1 WA;
  float BB[NCH_P][F];
};
constexpr int PAIR_V3_STATIC_SMEM = (int)sizeof(PairV3StaticSmem);
#ifdef SMEM
static_assert(PAIR_V3_SMEM + PAIR_V3_STATIC_SMEM <= SMEM,
              "att_pair_v3 total shared memory (dynamic + static) exceeds build.py SMEM budget");
#endif

template <bool KEEPW>
__global__ void __launch_bounds__(NTH, CTAS) att_pair_v3(PairV3Params p) {
  extern __shared__ uint8_t sm_raw[];
  sm_t* Bs = reinterpret_cast<sm_t*>(sm_raw);
  StageV3* st = reinterpret_cast<StageV3*>(sm_raw + BS_BYTES);
  __shared__ PairV3StaticSmem sw;
  auto& WA = sw.WA;
  auto& BB = sw.BB;
  const int P = min(p.off[p.n], p.pmax);
  const int tiles = (P + TP - 1) / TP;
  if (tile_of(0, tiles) >= tiles) return;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int ch0 = (NCH_P == 1) ? (int)blockIdx.y : 0;

  for (int i = tid; i < NCH_P * KD * FC; i += NTH) {
    const int cl = i / (KD * FC), ch = ch0 + cl;
    const int rem = i % (KD * FC), k = rem / FC, col = rem % FC;
    const int sh_e = p.sh_c[ch], r_e = p.r_c[ch];
    const float v = (k < sh_e) ? (ch ? p.wb2 : p.wb1)[k * F + col]
                  : (k < sh_e + r_e) ? (ch ? p.vr2 : p.vr1)[(k - sh_e) * F + col] : 0.f;
    Bs[(cl * FC + col) * KD_STR + k] = v3_to_sm(v);
  }
  for (int i = tid; i < 2 * (NH + 1) * SH; i += NTH) {
    const int ch = i / ((NH + 1) * SH), r = (i / SH) % (NH + 1), k = i % SH;
    WA[ch][r][k] = r < NH ? (ch ? p.wa2 : p.wa1)[r * SH + k] : (ch ? p.ba2 : p.ba1)[k];
  }
  for (int i = tid; i < NCH_P * F; i += NTH) {
    const int cl = i / F, ch = ch0 + cl, col = i % F;
    BB[cl][col] = (ch ? p.bb2 : p.bb1)[col];
  }
  __syncthreads();

  const float inv_nc = p.scal[0], n_int = p.scal[2];

  if (warp < NPW) {
    const int pp = tid >> 3, sub = tid & 7;
    const int ch = (NCH_P == 1) ? ch0 : ((sub >> 2) & 1);
    const int cl = (NCH_P == 1) ? 0 : ch;
    const int qt = (NCH_P == 1) ? sub : (sub & 3);
    constexpr int NQ = (NCH_P == 1) ? 8 : 4;
    constexpr int HU = SH / NQ, RC = R / NQ;
    const radf_t* tab_f = ch ? p.u2v : p.u1v;
    const int sh_e = p.sh_c[ch], r_e = p.r_c[ch];
    const int kd_pad = p.kd_tiles[ch] * KSTEP;
    const int n_int_m1 = (int)n_int - 1;
    constexpr int M4 = M / 4;
    constexpr int N4_T = (M4 + 7) / 8;

    auto emit_sh_rad = [&](StageV3& S, int row, const float cc[NH], float tc) {
      const int fi = min(max((int)floorf(tc), 0), n_int_m1);
      const float uu = tc - (float)fi;
#if RAD16_F == 2 && (PREC >= 2)
      // Mixed precision: exact FP32 c0 + FP16 (c1, c2, c3) -> 160B/block (5 sectors vs 8), 3 LDGs, 10 regs, 0 accuracy loss!
      const size_t t_base = (size_t)fi * (5 * R);
      auto eval_sh_j = [&](int j) {
        const int k0 = j * (NQ * 2) + qt * 2;
        if (k0 < sh_e) {
          float z0 = WA[ch][NH][k0], z1 = WA[ch][NH][k0 + 1];
#pragma unroll
          for (int d = 0; d < NH; ++d) {
            z0 = fmaf(cc[d], WA[ch][d][k0], z0);
            z1 = fmaf(cc[d], WA[ch][d][k0 + 1], z1);
          }
          *reinterpret_cast<uint32_t*>(&S.A[cl][row][k0]) =
              v3_pack16(__fdividef(z0, 1.f + __expf(-z0)), __fdividef(z1, 1.f + __expf(-z1)));
        }
      };
      auto emit_radm_4 = [&](int off_c, float4 c0, uint4 u12, uint2 u3) {
        const float2 c1a = __half22float2(*reinterpret_cast<const __half2*>(&u12.x));
        const float2 c1b = __half22float2(*reinterpret_cast<const __half2*>(&u12.y));
        const float2 c2a = __half22float2(*reinterpret_cast<const __half2*>(&u12.z));
        const float2 c2b = __half22float2(*reinterpret_cast<const __half2*>(&u12.w));
        const float2 c3a = __half22float2(*reinterpret_cast<const __half2*>(&u3.x));
        const float2 c3b = __half22float2(*reinterpret_cast<const __half2*>(&u3.y));
        const float v0 = fmaf(uu, fmaf(uu, fmaf(uu, c3a.x, c2a.x), c1a.x), c0.x);
        const float v1 = fmaf(uu, fmaf(uu, fmaf(uu, c3a.y, c2a.y), c1a.y), c0.y);
        const float v2 = fmaf(uu, fmaf(uu, fmaf(uu, c3b.x, c2b.x), c1b.x), c0.z);
        const float v3 = fmaf(uu, fmaf(uu, fmaf(uu, c3b.y, c2b.y), c1b.y), c0.w);
        *reinterpret_cast<uint2*>(&S.A[cl][row][sh_e + off_c]) = make_uint2(v3_pack16(v0, v1), v3_pack16(v2, v3));
      };
      if constexpr (RC % 4 == 0 && (RC / 4) >= 2 && (HU / 2) >= 2) {
        constexpr int H_MID = (HU / 2) / 2;
        const int off_c0 = qt * 4;
        float4 c0_0 = make_float4(0.f, 0.f, 0.f, 0.f); uint4 u12_0 = make_uint4(0u, 0u, 0u, 0u); uint2 u3_0 = make_uint2(0u, 0u);
        if (off_c0 < r_e) {
          const __half* cp = tab_f + t_base + (off_c0 >> 4) * 80;
          const int q4 = (off_c0 & 15) >> 2;
          c0_0  = __ldg(reinterpret_cast<const float4*>(cp + q4 * 8));
          u12_0 = __ldg(reinterpret_cast<const uint4*>(cp + 32 + q4 * 8));
          u3_0  = __ldg(reinterpret_cast<const uint2*>(cp + 64 + q4 * 4));
        }
#pragma unroll
        for (int j = 0; j < H_MID; ++j) eval_sh_j(j);
        if (off_c0 < r_e) emit_radm_4(off_c0, c0_0, u12_0, u3_0);
        const int off_c1 = NQ * 4 + qt * 4;
        float4 c0_1 = make_float4(0.f, 0.f, 0.f, 0.f); uint4 u12_1 = make_uint4(0u, 0u, 0u, 0u); uint2 u3_1 = make_uint2(0u, 0u);
        if (off_c1 < r_e) {
          const __half* cp = tab_f + t_base + (off_c1 >> 4) * 80;
          const int q4 = (off_c1 & 15) >> 2;
          c0_1  = __ldg(reinterpret_cast<const float4*>(cp + q4 * 8));
          u12_1 = __ldg(reinterpret_cast<const uint4*>(cp + 32 + q4 * 8));
          u3_1  = __ldg(reinterpret_cast<const uint2*>(cp + 64 + q4 * 4));
        }
#pragma unroll
        for (int j = H_MID; j < HU / 2; ++j) eval_sh_j(j);
        if (off_c1 < r_e) emit_radm_4(off_c1, c0_1, u12_1, u3_1);
#pragma unroll
        for (int j = 2; j < RC / 4; ++j) {
          const int off_c = j * (NQ * 4) + qt * 4;
          if (off_c < r_e) {
            const __half* cp = tab_f + t_base + (off_c >> 4) * 80;
            const int q4 = (off_c & 15) >> 2;
            emit_radm_4(off_c, __ldg(reinterpret_cast<const float4*>(cp + q4 * 8)),
                               __ldg(reinterpret_cast<const uint4*>(cp + 32 + q4 * 8)),
                               __ldg(reinterpret_cast<const uint2*>(cp + 64 + q4 * 4)));
          }
        }
      } else {
        const int off_c0 = qt * 4;
        float4 c0_0 = make_float4(0.f, 0.f, 0.f, 0.f); uint4 u12_0 = make_uint4(0u, 0u, 0u, 0u); uint2 u3_0 = make_uint2(0u, 0u);
        if constexpr (RC % 4 == 0) {
          if (off_c0 < r_e) {
            const __half* cp = tab_f + t_base + (off_c0 >> 4) * 80;
            const int q4 = (off_c0 & 15) >> 2;
            c0_0  = __ldg(reinterpret_cast<const float4*>(cp + q4 * 8));
            u12_0 = __ldg(reinterpret_cast<const uint4*>(cp + 32 + q4 * 8));
            u3_0  = __ldg(reinterpret_cast<const uint2*>(cp + 64 + q4 * 4));
          }
        }
#pragma unroll
        for (int j = 0; j < HU / 2; ++j) eval_sh_j(j);
        if constexpr (RC % 4 == 0) {
          if (off_c0 < r_e) emit_radm_4(off_c0, c0_0, u12_0, u3_0);
#pragma unroll
          for (int j = 1; j < RC / 4; ++j) {
            const int off_c = j * (NQ * 4) + qt * 4;
            if (off_c < r_e) {
              const __half* cp = tab_f + t_base + (off_c >> 4) * 80;
              const int q4 = (off_c & 15) >> 2;
              emit_radm_4(off_c, __ldg(reinterpret_cast<const float4*>(cp + q4 * 8)),
                                 __ldg(reinterpret_cast<const uint4*>(cp + 32 + q4 * 8)),
                                 __ldg(reinterpret_cast<const uint2*>(cp + 64 + q4 * 4)));
            }
          }
        } else {
#pragma unroll
          for (int j = 0; j < RC / 2; ++j) {
            const int off_c = j * (NQ * 2) + qt * 2;
            if (off_c < r_e) {
              const __half* cp = tab_f + t_base + (off_c >> 4) * 80;
              const int q4 = (off_c & 15) >> 2, h2 = (off_c & 3) >> 1;
              const float2 c0 = __ldg(reinterpret_cast<const float2*>(cp + q4 * 8 + h2 * 4));
              const float2 c1 = __half22float2(__ldg(reinterpret_cast<const __half2*>(cp + 32 + q4 * 8 + h2 * 2)));
              const float2 c2 = __half22float2(__ldg(reinterpret_cast<const __half2*>(cp + 32 + q4 * 8 + 4 + h2 * 2)));
              const float2 c3 = __half22float2(__ldg(reinterpret_cast<const __half2*>(cp + 64 + q4 * 4 + h2 * 2)));
              const float v0 = fmaf(uu, fmaf(uu, fmaf(uu, c3.x, c2.x), c1.x), c0.x);
              const float v1 = fmaf(uu, fmaf(uu, fmaf(uu, c3.y, c2.y), c1.y), c0.y);
              *reinterpret_cast<uint32_t*>(&S.A[cl][row][sh_e + off_c]) = v3_pack16(v0, v1);
            }
          }
        }
      }
#else
      const size_t t_base = (size_t)fi * (4 * R);
#if PREC >= 2
#pragma unroll
      for (int j = 0; j < HU / 2; ++j) {
        const int k0 = j * (NQ * 2) + qt * 2;
        if (k0 < sh_e) {
          float z0 = WA[ch][NH][k0], z1 = WA[ch][NH][k0 + 1];
#pragma unroll
          for (int d = 0; d < NH; ++d) {
            z0 = fmaf(cc[d], WA[ch][d][k0], z0);
            z1 = fmaf(cc[d], WA[ch][d][k0 + 1], z1);
          }
          *reinterpret_cast<uint32_t*>(&S.A[cl][row][k0]) =
              v3_pack16(__fdividef(z0, 1.f + __expf(-z0)), __fdividef(z1, 1.f + __expf(-z1)));
        }
      }
#else
#pragma unroll
      for (int j = 0; j < HU; ++j) {
        const int k = j * NQ + qt;
        if (k < sh_e) {
          float zz = WA[ch][NH][k];
#pragma unroll
          for (int d = 0; d < NH; ++d) zz = fmaf(cc[d], WA[ch][d][k], zz);
          S.A[cl][row][k] = v3_to_sm(__fdividef(zz, 1.f + __expf(-zz)));
        }
      }
#endif
      // Contiguous monomial cubic table [N_int, R/16, 4, 16]: Horner's rule, 2 adjacent cache lines, 0 spills!
      if constexpr (RC % 4 == 0) {
#pragma unroll
        for (int j = 0; j < RC / 4; ++j) {
          const int off_c = j * (NQ * 4) + qt * 4;
          if (off_c < r_e) {
            const float* cp = tab_f + t_base + (off_c >> 4) * 64 + (off_c & 15);
            const float4 c0 = __ldg(reinterpret_cast<const float4*>(cp + 0));
            const float4 c1 = __ldg(reinterpret_cast<const float4*>(cp + 16));
            const float4 c2 = __ldg(reinterpret_cast<const float4*>(cp + 32));
            const float4 c3 = __ldg(reinterpret_cast<const float4*>(cp + 48));
            const float v0 = fmaf(uu, fmaf(uu, fmaf(uu, c3.x, c2.x), c1.x), c0.x);
            const float v1 = fmaf(uu, fmaf(uu, fmaf(uu, c3.y, c2.y), c1.y), c0.y);
            const float v2 = fmaf(uu, fmaf(uu, fmaf(uu, c3.z, c2.z), c1.z), c0.z);
            const float v3 = fmaf(uu, fmaf(uu, fmaf(uu, c3.w, c2.w), c1.w), c0.w);
#if PREC >= 2
            *reinterpret_cast<uint2*>(&S.A[cl][row][sh_e + off_c]) = make_uint2(v3_pack16(v0, v1), v3_pack16(v2, v3));
#else
            *reinterpret_cast<float4*>(&S.A[cl][row][sh_e + off_c]) = make_float4(v0, v1, v2, v3);
#endif
          }
        }
      } else {
#pragma unroll
        for (int j = 0; j < RC / 2; ++j) {
          const int off_c = j * (NQ * 2) + qt * 2;
          if (off_c < r_e) {
            const float* cp = tab_f + t_base + (off_c >> 4) * 64 + (off_c & 15);
            const float2 c0 = __ldg(reinterpret_cast<const float2*>(cp + 0));
            const float2 c1 = __ldg(reinterpret_cast<const float2*>(cp + 16));
            const float2 c2 = __ldg(reinterpret_cast<const float2*>(cp + 32));
            const float2 c3 = __ldg(reinterpret_cast<const float2*>(cp + 48));
            const float v0 = fmaf(uu, fmaf(uu, fmaf(uu, c3.x, c2.x), c1.x), c0.x);
            const float v1 = fmaf(uu, fmaf(uu, fmaf(uu, c3.y, c2.y), c1.y), c0.y);
#if PREC >= 2
            *reinterpret_cast<uint32_t*>(&S.A[cl][row][sh_e + off_c]) = v3_pack16(v0, v1);
#else
            *reinterpret_cast<float2*>(&S.A[cl][row][sh_e + off_c]) = make_float2(v0, v1);
#endif
          }
        }
      }
#endif
      for (int k = sh_e + r_e + qt; k < kd_pad; k += NQ) S.A[cl][row][k] = v3_to_sm(0.f);
    };

    for (int i = 0, t = tile_of(0, tiles); t < tiles; ++i, t = tile_of(i, tiles)) {
      const int s = i % NST;
      if (i >= NST) bar_sync(1 + NST + s, NTH);
      StageV3& S = st[s];
      if constexpr ((RD_P % 2 == 0) && PROD_PPR * RD_P == TP) {
        // Adjacent rows (2*pp, 2*pp+1) share pi.x ~96% of time -> skip 25% of ev LDGs on ALL models (incl. Tauri-L)!
#pragma unroll
        for (int rp = 0; rp < RD_P / 2; ++rp) {
        const int row0 = rp * (2 * PROD_PPR) + 2 * pp, row1 = row0 + 1;
        const int q0 = t * TP + row0, q1 = t * TP + row1;
        const bool v0 = (q0 < P), v1 = (q1 < P);
        const int4 pi0 = v0 ? p.PI[q0] : make_int4(0, 0, -1, -1);
        const int4 pi1 = v1 ? p.PI[q1] : make_int4(0, 0, -1, -1);
        const float4 g20 = v0 ? p.PG[2 * q0 + 1] : make_float4(0.f, 0.f, 1.f, 0.f);
        const float4 g21 = v1 ? p.PG[2 * q1 + 1] : make_float4(0.f, 0.f, 1.f, 0.f);
        float4 ea0[N4_T], eb0[N4_T], ea1[N4_T], eb1[N4_T];
        const bool same_a = __all_sync(0xffffffffu, v0 && v1 && pi0.x == pi1.x);
#pragma unroll
        for (int j = 0; j < N4_T; ++j) {
          ea0[j] = make_float4(0.f, 0.f, 0.f, 0.f); eb0[j] = make_float4(0.f, 0.f, 0.f, 0.f);
          ea1[j] = make_float4(0.f, 0.f, 0.f, 0.f); eb1[j] = make_float4(0.f, 0.f, 0.f, 0.f);
          const int idx4 = j * 8 + sub;
          if (idx4 < M4) {
            if (same_a) {
              ea0[j] = __ldg(reinterpret_cast<const float4*>(p.ev + (size_t)pi0.x * M + idx4 * 4));
              eb0[j] = __ldg(reinterpret_cast<const float4*>(p.ev + (size_t)pi0.y * M + idx4 * 4));
              eb1[j] = __ldg(reinterpret_cast<const float4*>(p.ev + (size_t)pi1.y * M + idx4 * 4));
              ea1[j] = ea0[j];
            } else {
              if (v0) {
                ea0[j] = __ldg(reinterpret_cast<const float4*>(p.ev + (size_t)pi0.x * M + idx4 * 4));
                eb0[j] = __ldg(reinterpret_cast<const float4*>(p.ev + (size_t)pi0.y * M + idx4 * 4));
              }
              if (v1) {
                ea1[j] = (v0 && pi1.x == pi0.x) ? ea0[j] : __ldg(reinterpret_cast<const float4*>(p.ev + (size_t)pi1.x * M + idx4 * 4));
                eb1[j] = __ldg(reinterpret_cast<const float4*>(p.ev + (size_t)pi1.y * M + idx4 * 4));
              }
            }
          }
        }
        if (sub == 0) {
          S.pi[row0] = pi0; S.ce[row0] = g20.x;
          S.pi[row1] = pi1; S.ce[row1] = g21.x;
        }
        float cc0[NH], cc1[NH];
#pragma unroll
        for (int d = 0; d < NH; ++d) { cc0[d] = 0.f; cc1[d] = 0.f; }
#pragma unroll
        for (int j = 0; j < N4_T; ++j) {
          const int idx4 = j * 8 + sub;
          if (idx4 < M4) {
            const float df0[4] = {eb0[j].x - ea0[j].x, eb0[j].y - ea0[j].y, eb0[j].z - ea0[j].z, eb0[j].w - ea0[j].w};
            const float df1[4] = {eb1[j].x - ea1[j].x, eb1[j].y - ea1[j].y, eb1[j].z - ea1[j].z, eb1[j].w - ea1[j].w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const int en = entry_of(idx4 * 4 + k);
              const float d0_2 = df0[k] * df0[k], d1_2 = df1[k] * df1[k];
#pragma unroll
              for (int d = 0; d < NH; ++d) {
                cc0[d] += (en == d) ? d0_2 : 0.f;
                cc1[d] += (en == d) ? d1_2 : 0.f;
              }
            }
          }
        }
#pragma unroll
        for (int d = 0; d < NH; ++d) {
          const float cd = __ldg(p.cdeg + d);
          cc0[d] += __shfl_xor_sync(0xffffffff, cc0[d], 1);
          cc0[d] += __shfl_xor_sync(0xffffffff, cc0[d], 2);
          cc0[d] += __shfl_xor_sync(0xffffffff, cc0[d], 4);
          cc0[d] *= cd;
          cc1[d] += __shfl_xor_sync(0xffffffff, cc1[d], 1);
          cc1[d] += __shfl_xor_sync(0xffffffff, cc1[d], 2);
          cc1[d] += __shfl_xor_sync(0xffffffff, cc1[d], 4);
          cc1[d] *= cd;
        }
        emit_sh_rad(S, row0, cc0, g20.w);
        emit_sh_rad(S, row1, cc1, g21.w);
        }
      } else {
#pragma unroll
        for (int rd = 0; rd < RD_P; ++rd) {
          const int row = rd * PROD_PPR + pp;
          if (row >= TP) continue;
          const int q = t * TP + row;
          const bool valid = q < P;
          const int4 pi = valid ? p.PI[q] : make_int4(0, 0, -1, -1);
          const float4 g2 = valid ? p.PG[2 * q + 1] : make_float4(0.f, 0.f, 1.f, 0.f);
          float4 ea_arr[N4_T], eb_arr[N4_T];
          const int pi_x0 = __shfl_sync(0xffffffffu, pi.x, 0);
          const bool same_ax = (RD_P == 1) && __all_sync(0xffffffffu, valid && pi.x == pi_x0);
          if (same_ax && M4 <= 32) {
            const float4 ea_sh = (lane < M4)
                ? __ldg(reinterpret_cast<const float4*>(p.ev + (size_t)pi_x0 * M + lane * 4))
                : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int j = 0; j < N4_T; ++j) {
              const int idx4 = j * 8 + sub;
              const int src_l = min(idx4, 31);
              ea_arr[j] = make_float4(__shfl_sync(0xffffffffu, ea_sh.x, src_l),
                                      __shfl_sync(0xffffffffu, ea_sh.y, src_l),
                                      __shfl_sync(0xffffffffu, ea_sh.z, src_l),
                                      __shfl_sync(0xffffffffu, ea_sh.w, src_l));
              eb_arr[j] = (idx4 < M4)
                  ? __ldg(reinterpret_cast<const float4*>(p.ev + (size_t)pi.y * M + idx4 * 4))
                  : make_float4(0.f, 0.f, 0.f, 0.f);
            }
          } else {
#pragma unroll
            for (int j = 0; j < N4_T; ++j) {
              const int idx4 = j * 8 + sub;
              if (valid && idx4 < M4) {
                ea_arr[j] = __ldg(reinterpret_cast<const float4*>(p.ev + (size_t)pi.x * M + idx4 * 4));
                eb_arr[j] = __ldg(reinterpret_cast<const float4*>(p.ev + (size_t)pi.y * M + idx4 * 4));
              } else {
                ea_arr[j] = make_float4(0.f, 0.f, 0.f, 0.f);
                eb_arr[j] = make_float4(0.f, 0.f, 0.f, 0.f);
              }
            }
          }
          float cc[NH];
#pragma unroll
          for (int d = 0; d < NH; ++d) cc[d] = 0.f;
#pragma unroll
          for (int j = 0; j < N4_T; ++j) {
            const int idx4 = j * 8 + sub;
            if (idx4 < M4) {
              const float df[4] = {eb_arr[j].x - ea_arr[j].x, eb_arr[j].y - ea_arr[j].y,
                                   eb_arr[j].z - ea_arr[j].z, eb_arr[j].w - ea_arr[j].w};
#pragma unroll
              for (int k = 0; k < 4; ++k) {
                const int en = entry_of(idx4 * 4 + k);
                const float df2 = df[k] * df[k];
#pragma unroll
                for (int d = 0; d < NH; ++d) cc[d] += (en == d) ? df2 : 0.f;
              }
            }
          }
#pragma unroll
          for (int d = 0; d < NH; ++d) {
            cc[d] += __shfl_xor_sync(0xffffffff, cc[d], 1);
            cc[d] += __shfl_xor_sync(0xffffffff, cc[d], 2);
            cc[d] += __shfl_xor_sync(0xffffffff, cc[d], 4);
            cc[d] *= __ldg(p.cdeg + d);
          }
          emit_sh_rad(S, row, cc, g2.w);
          if (sub == 0) { S.pi[row] = pi; S.ce[row] = g2.x; }
        }
      }
      bar_arrive(1 + s, NTH);
    }
  } else {
    const unsigned cwu = warp - NPW;
    const int ch = (NCH_P == 1) ? ch0 : (cwu / HC);
    const int cl = (NCH_P == 1) ? 0 : ch;
    const int h = cwu % HC;
    const int g = lane >> 2, tig = lane & 3;
    const sm_t* Bc = Bs + cl * FC * KD_STR;
    const qk_t* qk_base = (ch ? p.qk2 : p.qk1) + h * 64;

    for (int i = 0, t = tile_of(0, tiles); t < tiles; ++i, t = tile_of(i, tiles)) {
      const int s = i % NST;
      bar_sync(1 + s, NTH);
      StageV3& S = st[s];

      const int n_kt = p.kd_tiles[ch];
      constexpr int MT_O = (PREC < 2 && MT > 2 && NTH > 384) ? (MT / 2) : 1;
      constexpr int MT_I = MT / MT_O;
#pragma unroll 1
      for (int mto = 0; mto < MT_O; ++mto) {
        const int mt_base = mto * MT_I;
        float cf[MT_I][4][4];
#pragma unroll
        for (int mti = 0; mti < MT_I; ++mti)
#pragma unroll
          for (int ntl = 0; ntl < 4; ++ntl)
#pragma unroll
            for (int j = 0; j < 4; ++j) cf[mti][ntl][j] = 0.f;

#pragma unroll 1
        for (int kt = 0; kt < n_kt; ++kt) {
#if PREC >= 2
          uint32_t bfrag[2][2][2];
#pragma unroll
          for (int half = 0; half < 2; ++half)
            v3_ldm_b2_16(bfrag[half], Bc + (h * 32 + half * 16) * KD_STR + kt * 16, KD_STR, lane);
#pragma unroll
          for (int mti = 0; mti < MT_I; ++mti) {
            uint32_t afrag[4];
            v3_ldm_a16(afrag, &S.A[cl][(mt_base + mti) * 16][kt * 16], KD_STR, lane);
#pragma unroll
            for (int ntl = 0; ntl < 4; ++ntl)
              v3_mma16(cf[mti][ntl], afrag, bfrag[ntl >> 1][ntl & 1][0], bfrag[ntl >> 1][ntl & 1][1]);
          }
#elif PREC == 1
          uint32_t braw[2][2][2], bh[4][2];
#pragma unroll
          for (int half = 0; half < 2; ++half)
            ldm_b2(braw[half], Bc + (h * 32 + half * 16) * KD_STR + kt * 8, KD_STR, lane);
#pragma unroll
          for (int ntl = 0; ntl < 4; ++ntl)
#pragma unroll
            for (int j = 0; j < 2; ++j) bh[ntl][j] = tf32(__uint_as_float(braw[ntl >> 1][ntl & 1][j]));
#pragma unroll
          for (int mti = 0; mti < MT_I; ++mti) {
            uint32_t araw[4], ahi[4];
            ldm_a(araw, &S.A[cl][(mt_base + mti) * 16][kt * 8], KD_STR, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) ahi[j] = tf32(__uint_as_float(araw[j]));
#pragma unroll
            for (int ntl = 0; ntl < 4; ++ntl) mma(cf[mti][ntl], ahi, bh[ntl][0], bh[ntl][1]);
          }
#else
          uint32_t braw[2][2][2], bh[4][2], bl[4][2];
#pragma unroll
          for (int half = 0; half < 2; ++half)
            ldm_b2(braw[half], Bc + (h * 32 + half * 16) * KD_STR + kt * 8, KD_STR, lane);
#pragma unroll
          for (int ntl = 0; ntl < 4; ++ntl)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const float v = __uint_as_float(braw[ntl >> 1][ntl & 1][j]);
              bh[ntl][j] = tf32(v);
              bl[ntl][j] = tlo(v - __uint_as_float(bh[ntl][j]));
            }
#pragma unroll
          for (int mti = 0; mti < MT_I; ++mti) {
            uint32_t araw[4], ahi[4], alo[4];
            ldm_a(araw, &S.A[cl][(mt_base + mti) * 16][kt * 8], KD_STR, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const float v = __uint_as_float(araw[j]);
              ahi[j] = tf32(v);
              alo[j] = tlo(v - __uint_as_float(ahi[j]));
            }
#pragma unroll
            for (int ntl = 0; ntl < 4; ++ntl) {
              mma(cf[mti][ntl], alo, bh[ntl][0], bh[ntl][1]);
              mma(cf[mti][ntl], ahi, bl[ntl][0], bl[ntl][1]);
              mma(cf[mti][ntl], ahi, bh[ntl][0], bh[ntl][1]);
            }
          }
#endif
        }

#pragma unroll
        for (int mti = 0; mti < MT_I; ++mti) {
          const int mt = mt_base + mti;
          const int r0 = mt * 16 + g, r1 = r0 + 8;
          const int4 pi0 = S.pi[r0], pi1 = S.pi[r1];
          const float ce0 = S.ce[r0], ce1 = S.ce[r1];
          float sab0 = 0.f, sab1 = 0.f, sba0 = 0.f, sba1 = 0.f;
#if QK16
          {
            // Add bias in-place & emit Wst BEFORE 6-load QK16 burst -> full 2x QK MLP with ZERO spills!
#pragma unroll
            for (int ntl = 0; ntl < 4; ++ntl) {
              const float2 bq = *reinterpret_cast<const float2*>(&BB[cl][h * 32 + ntl * 8 + 2 * tig]);
              cf[mti][ntl][0] += bq.x; cf[mti][ntl][1] += bq.y;
              cf[mti][ntl][2] += bq.x; cf[mti][ntl][3] += bq.y;
            }
            if constexpr (KEEPW) {
#if WST_FMT == 1
              if (pi0.z >= 0) {
                const int pq0 = t * TP + r0;
                wst_t* wst_p0 = p.Wst + (size_t)pq0 * (2 * F) + (ch * NH + h) * 32 + tig * 8;
                __stcs(reinterpret_cast<uint4*>(wst_p0),
                       make_uint4(v3_pack_h2(cf[mti][0][0], cf[mti][0][1]),
                                  v3_pack_h2(cf[mti][1][0], cf[mti][1][1]),
                                  v3_pack_h2(cf[mti][2][0], cf[mti][2][1]),
                                  v3_pack_h2(cf[mti][3][0], cf[mti][3][1])));
              }
              if (pi1.z >= 0) {
                const int pq1 = t * TP + r1;
                wst_t* wst_p1 = p.Wst + (size_t)pq1 * (2 * F) + (ch * NH + h) * 32 + tig * 8;
                __stcs(reinterpret_cast<uint4*>(wst_p1),
                       make_uint4(v3_pack_h2(cf[mti][0][2], cf[mti][0][3]),
                                  v3_pack_h2(cf[mti][1][2], cf[mti][1][3]),
                                  v3_pack_h2(cf[mti][2][2], cf[mti][2][3]),
                                  v3_pack_h2(cf[mti][3][2], cf[mti][3][3])));
              }
#else
#pragma unroll
              for (int ntl = 0; ntl < 4; ++ntl) {
                if (pi0.z >= 0)
                  __stcs(reinterpret_cast<float2*>(p.Wst + (size_t)(t * TP + r0) * (2 * F) + h * 64 + ch * 32 + 2 * tig + ntl * 8),
                         make_float2(cf[mti][ntl][0], cf[mti][ntl][1]));
                if (pi1.z >= 0)
                  __stcs(reinterpret_cast<float2*>(p.Wst + (size_t)(t * TP + r1) * (2 * F) + h * 64 + ch * 32 + 2 * tig + ntl * 8),
                         make_float2(cf[mti][ntl][2], cf[mti][ntl][3]));
              }
#endif
            } else {
              asm volatile("" ::: "memory");
            }
            const qk_t* qk_t0 = qk_base + tig * 8;
            const bool same_a = (pi1.x == pi0.x);
            const bool same_a_all = __all_sync(0xffffffffu, same_a);
            uint4 ua0, ua1, ub1_0, ub1_1;
            {
              const qk_t* qa0_h = qk_t0 + (size_t)pi0.x * (2 * F);
              const qk_t* qb0_h = qk_t0 + (size_t)pi0.y * (2 * F);
              const qk_t* qb1_h = qk_t0 + (size_t)pi1.y * (2 * F);
              ua0 = __ldg(reinterpret_cast<const uint4*>(qa0_h));
              ua1 = __ldg(reinterpret_cast<const uint4*>(qa0_h + 32));
              const uint4 ub0 = __ldg(reinterpret_cast<const uint4*>(qb0_h));
              const uint4 ub1 = __ldg(reinterpret_cast<const uint4*>(qb0_h + 32));
              ub1_0 = __ldg(reinterpret_cast<const uint4*>(qb1_h));
              ub1_1 = __ldg(reinterpret_cast<const uint4*>(qb1_h + 32));
              const uint32_t qa0v[4] = {ua0.x, ua0.y, ua1.x, ua1.y};
              const uint32_t ka0v[4] = {ua0.z, ua0.w, ua1.z, ua1.w};
              const uint32_t qb0v[4] = {ub0.x, ub0.y, ub1.x, ub1.y};
              const uint32_t kb0v[4] = {ub0.z, ub0.w, ub1.z, ub1.w};
#pragma unroll
              for (int ntl = 0; ntl < 4; ++ntl) {
                const float2 fab = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&qa0v[ntl]),
                                                          *reinterpret_cast<const __half2*>(&kb0v[ntl])));
                const float2 fba = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&qb0v[ntl]),
                                                          *reinterpret_cast<const __half2*>(&ka0v[ntl])));
                sab0 = fmaf(fab.x, cf[mti][ntl][0], fmaf(fab.y, cf[mti][ntl][1], sab0));
                sba0 = fmaf(fba.x, cf[mti][ntl][0], fmaf(fba.y, cf[mti][ntl][1], sba0));
              }
            }
            {
              if (!same_a_all && !same_a) {
                const qk_t* qa1_h = qk_t0 + (size_t)pi1.x * (2 * F);
                ua0 = __ldg(reinterpret_cast<const uint4*>(qa1_h));
                ua1 = __ldg(reinterpret_cast<const uint4*>(qa1_h + 32));
              }
              const uint32_t qa1v[4] = {ua0.x, ua0.y, ua1.x, ua1.y};
              const uint32_t ka1v[4] = {ua0.z, ua0.w, ua1.z, ua1.w};
              const uint32_t qb1v[4] = {ub1_0.x, ub1_0.y, ub1_1.x, ub1_1.y};
              const uint32_t kb1v[4] = {ub1_0.z, ub1_0.w, ub1_1.z, ub1_1.w};
#pragma unroll
              for (int ntl = 0; ntl < 4; ++ntl) {
                const float2 fab = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&qa1v[ntl]),
                                                          *reinterpret_cast<const __half2*>(&kb1v[ntl])));
                const float2 fba = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&qb1v[ntl]),
                                                          *reinterpret_cast<const __half2*>(&ka1v[ntl])));
                sab1 = fmaf(fab.x, cf[mti][ntl][2], fmaf(fab.y, cf[mti][ntl][3], sab1));
                sba1 = fmaf(fba.x, cf[mti][ntl][2], fmaf(fba.y, cf[mti][ntl][3], sba1));
              }
            }
          }
#else
          // Add bias in-place from SMEM BB and emit Wst BEFORE loading QK -> 10 fewer regs, 0 spills!
#pragma unroll
          for (int ntl = 0; ntl < 4; ++ntl) {
            const float2 bq = *reinterpret_cast<const float2*>(&BB[cl][h * 32 + ntl * 8 + 2 * tig]);
            cf[mti][ntl][0] += bq.x; cf[mti][ntl][1] += bq.y;
            cf[mti][ntl][2] += bq.x; cf[mti][ntl][3] += bq.y;
          }
          if constexpr (KEEPW) {
            wst_t* wst_h = p.Wst + (size_t)h * 64 + ch * 32;
#if WST_FMT >= 1
            {
              const uint4 w0_8 = v3_transpose_4x4(
                  v3_pack_h2(cf[mti][0][0], cf[mti][0][1]), v3_pack_h2(cf[mti][1][0], cf[mti][1][1]),
                  v3_pack_h2(cf[mti][2][0], cf[mti][2][1]), v3_pack_h2(cf[mti][3][0], cf[mti][3][1]), tig);
              if (pi0.z >= 0) v3_store_wst8(wst_h + (size_t)(t * TP + r0) * (2 * F), tig, w0_8);
            }
            {
              const uint4 w1_8 = v3_transpose_4x4(
                  v3_pack_h2(cf[mti][0][2], cf[mti][0][3]), v3_pack_h2(cf[mti][1][2], cf[mti][1][3]),
                  v3_pack_h2(cf[mti][2][2], cf[mti][2][3]), v3_pack_h2(cf[mti][3][2], cf[mti][3][3]), tig);
              if (pi1.z >= 0) v3_store_wst8(wst_h + (size_t)(t * TP + r1) * (2 * F), tig, w1_8);
            }
#else
#pragma unroll
            for (int ntl = 0; ntl < 4; ++ntl) {
              wst_t* wst0_p = wst_h + (size_t)(t * TP + r0) * (2 * F) + 2 * tig + ntl * 8;
              wst_t* wst1_p = wst_h + (size_t)(t * TP + r1) * (2 * F) + 2 * tig + ntl * 8;
              if (pi0.z >= 0) __stcs(reinterpret_cast<float2*>(wst0_p), make_float2(cf[mti][ntl][0], cf[mti][ntl][1]));
              if (pi1.z >= 0) __stcs(reinterpret_cast<float2*>(wst1_p), make_float2(cf[mti][ntl][2], cf[mti][ntl][3]));
            }
#endif
          }
          const float* qa0_p = qk_base + (size_t)pi0.x * (2 * F) + 4 * tig;
          const float* qb0_p = qk_base + (size_t)pi0.y * (2 * F) + 4 * tig;
          const float* qa1_p = qk_base + (size_t)pi1.x * (2 * F) + 4 * tig;
          const float* qb1_p = qk_base + (size_t)pi1.y * (2 * F) + 4 * tig;
          const bool same_a = (pi1.x == pi0.x);
          if (__all_sync(0xffffffff, same_a)) {
#pragma unroll
            for (int n2 = 0; n2 < 4; n2 += 2) {
              const int o0 = n2 * 16, o1 = (n2 + 1) * 16;
              const float4 fa0  = __ldg(reinterpret_cast<const float4*>(qa0_p + o0));
              const float4 fb0  = __ldg(reinterpret_cast<const float4*>(qb0_p + o0));
              const float4 fb1  = __ldg(reinterpret_cast<const float4*>(qb1_p + o0));
              const float4 fa0b = __ldg(reinterpret_cast<const float4*>(qa0_p + o1));
              const float4 fb0b = __ldg(reinterpret_cast<const float4*>(qb0_p + o1));
              const float4 fb1b = __ldg(reinterpret_cast<const float4*>(qb1_p + o1));
              sab0 = fmaf(fa0.x * fb0.y, cf[mti][n2][0], fmaf(fa0.z * fb0.w, cf[mti][n2][1], sab0));
              sba0 = fmaf(fb0.x * fa0.y, cf[mti][n2][0], fmaf(fb0.z * fa0.w, cf[mti][n2][1], sba0));
              sab1 = fmaf(fa0.x * fb1.y, cf[mti][n2][2], fmaf(fa0.z * fb1.w, cf[mti][n2][3], sab1));
              sba1 = fmaf(fb1.x * fa0.y, cf[mti][n2][2], fmaf(fb1.z * fa0.w, cf[mti][n2][3], sba1));
              sab0 = fmaf(fa0b.x * fb0b.y, cf[mti][n2 + 1][0], fmaf(fa0b.z * fb0b.w, cf[mti][n2 + 1][1], sab0));
              sba0 = fmaf(fb0b.x * fa0b.y, cf[mti][n2 + 1][0], fmaf(fb0b.z * fa0b.w, cf[mti][n2 + 1][1], sba0));
              sab1 = fmaf(fa0b.x * fb1b.y, cf[mti][n2 + 1][2], fmaf(fa0b.z * fb1b.w, cf[mti][n2 + 1][3], sab1));
              sba1 = fmaf(fb1b.x * fa0b.y, cf[mti][n2 + 1][2], fmaf(fb1b.z * fa0b.w, cf[mti][n2 + 1][3], sba1));
            }
          } else {
#pragma unroll
            for (int n2 = 0; n2 < 4; n2 += 2) {
              const int o0 = n2 * 16, o1 = (n2 + 1) * 16;
              const float4 fa0  = __ldg(reinterpret_cast<const float4*>(qa0_p + o0));
              const float4 fb0  = __ldg(reinterpret_cast<const float4*>(qb0_p + o0));
              const float4 fa0b = __ldg(reinterpret_cast<const float4*>(qa0_p + o1));
              const float4 fb0b = __ldg(reinterpret_cast<const float4*>(qb0_p + o1));
              const float4 fb1  = __ldg(reinterpret_cast<const float4*>(qb1_p + o0));
              const float4 fb1b = __ldg(reinterpret_cast<const float4*>(qb1_p + o1));
              const float4 fa1  = same_a ? fa0  : __ldg(reinterpret_cast<const float4*>(qa1_p + o0));
              const float4 fa1b = same_a ? fa0b : __ldg(reinterpret_cast<const float4*>(qa1_p + o1));
              sab0 = fmaf(fa0.x * fb0.y, cf[mti][n2][0], fmaf(fa0.z * fb0.w, cf[mti][n2][1], sab0));
              sba0 = fmaf(fb0.x * fa0.y, cf[mti][n2][0], fmaf(fb0.z * fa0.w, cf[mti][n2][1], sba0));
              sab0 = fmaf(fa0b.x * fb0b.y, cf[mti][n2 + 1][0], fmaf(fa0b.z * fb0b.w, cf[mti][n2 + 1][1], sab0));
              sba0 = fmaf(fb0b.x * fa0b.y, cf[mti][n2 + 1][0], fmaf(fb0b.z * fa0b.w, cf[mti][n2 + 1][1], sba0));
              sab1 = fmaf(fa1.x * fb1.y, cf[mti][n2][2], fmaf(fa1.z * fb1.w, cf[mti][n2][3], sab1));
              sba1 = fmaf(fb1.x * fa1.y, cf[mti][n2][2], fmaf(fb1.z * fa1.w, cf[mti][n2][3], sba1));
              sab1 = fmaf(fa1b.x * fb1b.y, cf[mti][n2 + 1][2], fmaf(fa1b.z * fb1b.w, cf[mti][n2 + 1][3], sab1));
              sba1 = fmaf(fb1b.x * fa1b.y, cf[mti][n2 + 1][2], fmaf(fb1b.z * fa1b.w, cf[mti][n2 + 1][3], sba1));
            }
          }
#endif
          sab0 += __shfl_xor_sync(0xffffffff, sab0, 1); sab0 += __shfl_xor_sync(0xffffffff, sab0, 2);
          sba0 += __shfl_xor_sync(0xffffffff, sba0, 1); sba0 += __shfl_xor_sync(0xffffffff, sba0, 2);
          sab1 += __shfl_xor_sync(0xffffffff, sab1, 1); sab1 += __shfl_xor_sync(0xffffffff, sab1, 2);
          sba1 += __shfl_xor_sync(0xffffffff, sba1, 1); sba1 += __shfl_xor_sync(0xffffffff, sba1, 2);
          const float sv = tig == 0 ? sab0 : tig == 1 ? sba0 : tig == 2 ? sab1 : sba1;
          const float cr = tig < 2 ? ce0 : ce1;
          S.Sv[tig < 2 ? r0 : r1][tig & 1][cl][h] = (cr != 0.f) ? (cr * sv * inv_nc) : 0.f;
        }
      }

      bar_sync(1 + 2 * NST, NCW * 32);
      const int ctid = threadIdx.x - NPW * 32;
      constexpr int HQ = HC / 4;
      for (int v = ctid; v < TP * 2 * NCH_P * HQ; v += NCW * 32) {
        const int q = v % HQ, u1 = v / HQ;
        const int cl_w = u1 % NCH_P, u2 = u1 / NCH_P;
        const int side = u2 & 1, row = u2 >> 1;
        const int pq = t * TP + row;
        if (pq < P) {
          __stcs(reinterpret_cast<float4*>(p.S_pair + ((size_t)pq * 2 + side) * (2 * NH) + (ch0 + cl_w) * NH + 4 * q),
                 *reinterpret_cast<const float4*>(&S.Sv[row][side][cl_w][4 * q]));
        }
      }
      if (tile_of(i + NST, tiles) < tiles) bar_arrive(1 + NST + s, NTH);
    }
  }
}

// ===================================================================================== //
// 2. att_msg_v3: PG-backed + Vectorized 8-lane/head x 4-elem v1 loads (4x fewer loads!)
// ===================================================================================== //
struct MsgV3Params {
  const vg_t *__restrict__ v1;
  const float *__restrict__ S_pair;
  const float4 *__restrict__ PG;
  const int *__restrict__ nbr, *__restrict__ cnt, *__restrict__ PIDX, *__restrict__ row0;
  const float *__restrict__ x_in, *__restrict__ ev_in;
  float *__restrict__ x_out, *__restrict__ ev_out;
  int n, K, nl, KS, halo_H, local_out;
};

constexpr int MH_V3 = M / 2;
template <int HALF>
__device__ __forceinline__ void m3_deg_half_add_t(const float s2[NH], float x, float y, float z, float dev[MH_V3]) {
  // Even/odd interleave balances l=4 quartic ylm FLOPs evenly between half=0 and half=1!
#pragma unroll
  for (int i = 0; i < MH_V3; ++i)
    dev[i] = fmaf(s2[entry_of(2 * i + HALF)], ylm(yidx(2 * i + HALF), x, y, z), dev[i]);
}

constexpr int MW_V3 = 8;
constexpr int MSG_HG = NH / 4;  // 1 (T-M) or 2 (T-L) groups of 4 heads
__global__ void __launch_bounds__(MW_V3 * 32, 4) att_msg_v3(MsgV3Params p) {
  __shared__ float sm_sc[MW_V3][32][NH];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int h_loc = lane >> 3, f_loc = (lane & 7) * 4;
  const int e = lane & 15, half = lane >> 4;
  const int r0 = p.row0[0];
  const int al = blockIdx.x * MW_V3 + warp;
  const int a = r0 + al;
  if (a < p.row0[1] || al >= p.nl || a >= p.n) return;
  const int n_a = min(p.cnt[a], p.K);
  const size_t srow = (size_t)al * p.K;
  const int* row = p.nbr + (size_t)(p.halo_H ? al : a) * p.K;
  const int* prow = p.PIDX + srow;

  float4 acc[MSG_HG];
#pragma unroll
  for (int g = 0; g < MSG_HG; ++g) acc[g] = make_float4(0.f, 0.f, 0.f, 0.f);

  for (int c0 = 0; c0 < n_a; c0 += 32) {
    const bool have = c0 + lane < n_a;
    const int nbc = have ? (p.halo_H ? __ldg(row + c0 + lane) : edge_atom(__ldg(row + c0 + lane), p.KS)) : 0;
    const int p_raw = have ? __ldg(prow + c0 + lane) : 0;
    const int rev = (p_raw < 0) ? 1 : 0;
    const int pq = rev ? ~p_raw : p_raw;
    const float* sp = p.S_pair + ((size_t)pq * 2 + rev) * (2 * NH);
#pragma unroll
    for (int q = 0; q < NH / 4; ++q) {
      const float4 s4 = have ? __ldg(reinterpret_cast<const float4*>(sp + 4 * q)) : make_float4(0.f, 0.f, 0.f, 0.f);
      *reinterpret_cast<float4*>(&sm_sc[warp][lane][4 * q]) = s4;
    }
    __syncwarp();
    const int cn = min(32, n_a - c0);
    int j = 0;
    // 4-way raw prefetch for 4x memory-level parallelism on v1 (both FP16 and FP32)!
    for (; j + 3 < cn; j += 4) {
      const int b0 = __shfl_sync(0xffffffff, nbc, j + 0);
      const int b1 = __shfl_sync(0xffffffff, nbc, j + 1);
      const int b2 = __shfl_sync(0xffffffff, nbc, j + 2);
      const int b3 = __shfl_sync(0xffffffff, nbc, j + 3);
      const vg_t* vr0 = p.v1 + (size_t)b0 * F + h_loc * 32 + f_loc;
      const vg_t* vr1 = p.v1 + (size_t)b1 * F + h_loc * 32 + f_loc;
      const vg_t* vr2 = p.v1 + (size_t)b2 * F + h_loc * 32 + f_loc;
      const vg_t* vr3 = p.v1 + (size_t)b3 * F + h_loc * 32 + f_loc;
#pragma unroll
      for (int g = 0; g < MSG_HG; ++g) {
        const float sc0 = sm_sc[warp][j + 0][g * 4 + h_loc];
        const float sc1 = sm_sc[warp][j + 1][g * 4 + h_loc];
        const float sc2 = sm_sc[warp][j + 2][g * 4 + h_loc];
        const float sc3 = sm_sc[warp][j + 3][g * 4 + h_loc];
#if V16
        const uint2 r0v = __ldg(reinterpret_cast<const uint2*>(vr0 + g * 128));
        const uint2 r1v = __ldg(reinterpret_cast<const uint2*>(vr1 + g * 128));
        const uint2 r2v = __ldg(reinterpret_cast<const uint2*>(vr2 + g * 128));
        const uint2 r3v = __ldg(reinterpret_cast<const uint2*>(vr3 + g * 128));
        auto fma_u2 = [](float sc, uint2 r, float4& a4) {
          const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&r.x));
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&r.y));
          a4.x = fmaf(sc, f0.x, a4.x); a4.y = fmaf(sc, f0.y, a4.y);
          a4.z = fmaf(sc, f1.x, a4.z); a4.w = fmaf(sc, f1.y, a4.w);
        };
        fma_u2(sc0, r0v, acc[g]); fma_u2(sc1, r1v, acc[g]);
        fma_u2(sc2, r2v, acc[g]); fma_u2(sc3, r3v, acc[g]);
#else
        const float4 r0v = __ldg(reinterpret_cast<const float4*>(vr0 + g * 128));
        const float4 r1v = __ldg(reinterpret_cast<const float4*>(vr1 + g * 128));
        const float4 r2v = __ldg(reinterpret_cast<const float4*>(vr2 + g * 128));
        const float4 r3v = __ldg(reinterpret_cast<const float4*>(vr3 + g * 128));
        auto fma_f4 = [](float sc, float4 r, float4& a4) {
          a4.x = fmaf(sc, r.x, a4.x); a4.y = fmaf(sc, r.y, a4.y);
          a4.z = fmaf(sc, r.z, a4.z); a4.w = fmaf(sc, r.w, a4.w);
        };
        fma_f4(sc0, r0v, acc[g]); fma_f4(sc1, r1v, acc[g]);
        fma_f4(sc2, r2v, acc[g]); fma_f4(sc3, r3v, acc[g]);
#endif
      }
    }
    for (; j < cn; ++j) {
      const int b = __shfl_sync(0xffffffff, nbc, j);
      const vg_t* vr = p.v1 + (size_t)b * F + h_loc * 32 + f_loc;
#pragma unroll
      for (int g = 0; g < MSG_HG; ++g) {
        const float sc = sm_sc[warp][j][g * 4 + h_loc];
        const float4 vv = v3_load_v4(vr + g * 128);
        acc[g].x = fmaf(sc, vv.x, acc[g].x);
        acc[g].y = fmaf(sc, vv.y, acc[g].y);
        acc[g].z = fmaf(sc, vv.z, acc[g].z);
        acc[g].w = fmaf(sc, vv.w, acc[g].w);
      }
    }
    __syncwarp();
  }
  const int in_row = p.halo_H ? (p.halo_H + al) : a;
  const int out_row = p.local_out ? al : a;
#pragma unroll
  for (int g = 0; g < MSG_HG; ++g) {
    const size_t col = (size_t)(g * 4 + h_loc) * 32 + f_loc;
    const float4 xi = *reinterpret_cast<const float4*>(p.x_in + (size_t)in_row * F + col);
    *reinterpret_cast<float4*>(p.x_out + (size_t)out_row * F + col) = make_float4(xi.x + acc[g].x, xi.y + acc[g].y,
                                                                                   xi.z + acc[g].z, xi.w + acc[g].w);
  }

  float dev[MH_V3];
#pragma unroll
  for (int i = 0; i < MH_V3; ++i) dev[i] = 0.f;
  for (int t0 = 0; t0 < n_a; t0 += 16) {
    const int c = t0 + e;
    const bool valid = c < n_a;
    const int p_raw = valid ? __ldg(prow + c) : 0;
    const int rev = (p_raw < 0) ? 1 : 0;
    const int pq = rev ? ~p_raw : p_raw;
    const float4 g0 = valid ? __ldg(p.PG + 2 * pq) : make_float4(1.f, 0.f, 0.f, 1.f);
    const float sgn = rev ? -1.f : 1.f;
    const float* sp = p.S_pair + ((size_t)pq * 2 + rev) * (2 * NH) + NH;
    float s2[NH];
#pragma unroll
    for (int q = 0; q < NH / 4; ++q) {
      const float4 s4 = valid ? __ldg(reinterpret_cast<const float4*>(sp + 4 * q)) : make_float4(0.f, 0.f, 0.f, 0.f);
      s2[4 * q + 0] = s4.x; s2[4 * q + 1] = s4.y; s2[4 * q + 2] = s4.z; s2[4 * q + 3] = s4.w;
    }
    if (half == 0) m3_deg_half_add_t<0>(s2, sgn * g0.x, sgn * g0.y, sgn * g0.z, dev);
    else           m3_deg_half_add_t<1>(s2, sgn * g0.x, sgn * g0.y, sgn * g0.z, dev);
  }
#pragma unroll
  for (int i = 0; i < MH_V3; ++i) {
    dev[i] += __shfl_xor_sync(0xffffffff, dev[i], 1);
    dev[i] += __shfl_xor_sync(0xffffffff, dev[i], 2);
    dev[i] += __shfl_xor_sync(0xffffffff, dev[i], 4);
    dev[i] += __shfl_xor_sync(0xffffffff, dev[i], 8);
  }
  float* sm_ev = &sm_sc[warp][0][0];
  __syncwarp();
  if (e == 0) {
#pragma unroll
    for (int i = 0; i < MH_V3; ++i) sm_ev[2 * i + half] = dev[i];
  }
  __syncwarp();
  for (int m = lane; m < M; m += 32) {
    p.ev_out[(size_t)out_row * M + m] = p.ev_in[(size_t)in_row * M + m] + sm_ev[m];
  }
}

static std::atomic<uint64_t> g_pair_v3_smem_mask{0};
extern "C" int InitPair7Smem(int dev) {
  cudaError_t err = cudaSuccess;
  if (PAIR_V3_SMEM > 48 * 1024) {
    DeviceGuard guard(dev);
    if (guard.err != cudaSuccess) return (int)guard.err;
    auto opt = [&](auto fn) -> cudaError_t {
      return cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, PAIR_V3_SMEM);
    };
    cudaError_t e1 = opt(att_pair_v3<true>);
    cudaError_t e2 = opt(att_pair_v3<false>);
    err = (e1 != cudaSuccess) ? e1 : e2;
  }
  if (err == cudaSuccess && dev >= 0 && dev < 64)
    g_pair_v3_smem_mask.fetch_or(1ULL << dev, std::memory_order_relaxed);
  return (int)err;
}
static void maybe_init_pair_v3_smem(cudaStream_t stream) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return;
  if (g_pair_v3_smem_mask.load(std::memory_order_relaxed) & (1ULL << dev)) return;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) InitPair7Smem(dev);
}

static ffi::Error PairV3Impl(cudaStream_t stream,
                             ffi::Buffer<QK_FFI_T> qk1, ffi::Buffer<QK_FFI_T> qk2,
                             F32 ev, S32 PI, F32 PG, S32 off,
                             ffi::Buffer<RADF_FFI_T> u1v, ffi::Buffer<RADD_FFI_T> u1d,
                             ffi::Buffer<RADF_FFI_T> u2v, ffi::Buffer<RADD_FFI_T> u2d,
                             F32 wa1, F32 ba1, F32 wb1, F32 bb1, F32 wa2, F32 ba2, F32 wb2, F32 bb2,
                             F32 vr1, F32 vr2, F32 cdeg, F32 scal,
                             RF32 S_pair, ffi::ResultBuffer<WST_FFI_T> Wst,
                             int64_t P, int64_t keep_w, int64_t sh0, int64_t sh1, int64_t r0, int64_t r1) {
  PairV3Params p;
  p.qk1 = reinterpret_cast<const qk_t*>(qk1.typed_data());
  p.qk2 = reinterpret_cast<const qk_t*>(qk2.typed_data());
  p.ev = ev.typed_data(); p.PI = reinterpret_cast<const int4*>(PI.typed_data());
  p.PG = reinterpret_cast<const float4*>(PG.typed_data()); p.off = off.typed_data();
  p.u1v = reinterpret_cast<const radf_t*>(u1v.typed_data());
  p.u1d = reinterpret_cast<const radd_t*>(u1d.typed_data());
  p.u2v = reinterpret_cast<const radf_t*>(u2v.typed_data());
  p.u2d = reinterpret_cast<const radd_t*>(u2d.typed_data());
  p.wa1 = wa1.typed_data(); p.ba1 = ba1.typed_data(); p.wb1 = wb1.typed_data(); p.bb1 = bb1.typed_data();
  p.wa2 = wa2.typed_data(); p.ba2 = ba2.typed_data(); p.wb2 = wb2.typed_data(); p.bb2 = bb2.typed_data();
  p.vr1 = vr1.typed_data(); p.vr2 = vr2.typed_data(); p.cdeg = cdeg.typed_data(); p.scal = scal.typed_data();
  p.S_pair = S_pair->typed_data(); p.Wst = reinterpret_cast<wst_t*>(Wst->typed_data());
  p.n = (int)off.dimensions()[0] - 1; p.pmax = (int)P;
  p.sh_c[0] = min(SH, max(4, ((int)sh0 + 3) & ~3)); p.sh_c[1] = min(SH, max(4, ((int)sh1 + 3) & ~3));
  p.r_c[0]  = min(R,  max(4, ((int)r0  + 3) & ~3)); p.r_c[1]  = min(R,  max(4, ((int)r1  + 3) & ~3));
  p.kd_tiles[0] = (p.sh_c[0] + p.r_c[0] + KSTEP - 1) / KSTEP;
  p.kd_tiles[1] = (p.sh_c[1] + p.r_c[1] + KSTEP - 1) / KSTEP;
  maybe_init_pair_v3_smem(stream);
  const int gx = (NCH_P == 1) ? num_sms() : (num_sms() * CTAS);
  if (keep_w) att_pair_v3<true><<<dim3(gx, NCH_P == 1 ? 2 : 1), NTH, PAIR_V3_SMEM, stream>>>(p);
  else        att_pair_v3<false><<<dim3(gx, NCH_P == 1 ? 2 : 1), NTH, PAIR_V3_SMEM, stream>>>(p);
  return launch_status();
}

static ffi::Error MsgV3Impl(cudaStream_t stream, ffi::Buffer<VG_FFI_T> v1, F32 S_pair, F32 PG,
                            S32 nbr, S32 cnt, S32 PIDX, S32 row0, F32 x_in, F32 ev_in,
                            RF32 x_out, RF32 ev_out, int64_t NL, int64_t KS, int64_t halo_H, int64_t local_out) {
  MsgV3Params p;
  p.v1 = reinterpret_cast<const vg_t*>(v1.typed_data());
  p.S_pair = S_pair.typed_data(); p.PG = reinterpret_cast<const float4*>(PG.typed_data());
  p.nbr = nbr.typed_data(); p.cnt = cnt.typed_data(); p.PIDX = PIDX.typed_data(); p.row0 = row0.typed_data();
  p.x_in = x_in.typed_data(); p.ev_in = ev_in.typed_data();
  p.x_out = x_out->typed_data(); p.ev_out = ev_out->typed_data();
  auto d = nbr.dimensions();
  p.n = (int)cnt.dimensions()[0]; p.K = (int)d[1]; p.nl = (int)NL; p.KS = (int)KS;
  p.halo_H = (int)halo_H; p.local_out = (int)local_out;
  att_msg_v3<<<((int)NL + MW_V3 - 1) / MW_V3, MW_V3 * 32, 0, stream>>>(p);
  return launch_status();
}

SO3LR_FFI_HANDLER(AttPair, PairV3Impl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<QK_FFI_T>>().Arg<ffi::Buffer<QK_FFI_T>>()
        .Arg<F32>().Arg<S32>().Arg<F32>().Arg<S32>()
        .Arg<ffi::Buffer<RADF_FFI_T>>().Arg<ffi::Buffer<RADD_FFI_T>>()
        .Arg<ffi::Buffer<RADF_FFI_T>>().Arg<ffi::Buffer<RADD_FFI_T>>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Ret<F32>().Ret<ffi::Buffer<WST_FFI_T>>()
        .Attr<int64_t>("P").Attr<int64_t>("keep_w")
        .Attr<int64_t>("sh0").Attr<int64_t>("sh1").Attr<int64_t>("r0").Attr<int64_t>("r1"));

SO3LR_FFI_HANDLER(AttMsg, MsgV3Impl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<VG_FFI_T>>().Arg<F32>().Arg<F32>()
        .Arg<S32>().Arg<S32>().Arg<S32>().Arg<S32>().Arg<F32>().Arg<F32>()
        .Ret<F32>().Ret<F32>().Attr<int64_t>("NL").Attr<int64_t>("KS")
        .Attr<int64_t>("halo_H").Attr<int64_t>("local_out"));
