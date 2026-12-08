// Arch B v3: Packed Interleaved QK (4x fewer loads, 2x fewer cache lines via 128-bit uint4 + butterfly),
// Head-Major Wst[P, NH, 2, 32] (FP16/FP8 E4M3, 128B cache-line aligned), Scalable Producer Warps (NPW=4/8),
// Pair-Indexed Zero-Scatter S_pair, and Vectorized 8-lane/head att_msg_v3 (4x fewer v1 loads)!
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

#include "attn_common.cuh"
#include "ffi_common.cuh"

#ifndef PREC
#define PREC 3
#endif
static_assert(PREC >= 0 && PREC <= 3, "PREC must be 0 (TF32x3), 1 (TF32x1), 2 (BF16), or 3 (FP16)");

// WST_FMT: 0 = FP32, 1 = FP16, 2 = FP8 E4M3
#ifndef WST_FMT
#define WST_FMT (PREC >= 2 ? 1 : 0)
#endif
#ifndef QKV16
#define QKV16 0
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

#if QKV16
using qkv_t = __half;
#define QKV_FFI_T ffi::F16
#else
using qkv_t = float;
#define QKV_FFI_T ffi::F32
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
  const uint32_t p0 = __shfl_xor_sync(0xffffffff, (tig & 1) ? a0 : a1, 1);
  const uint32_t p1 = __shfl_xor_sync(0xffffffff, (tig & 1) ? a2 : a3, 1);
  const uint32_t b0 = (tig & 1) ? p0 : a0;
  const uint32_t b1 = (tig & 1) ? a1 : p0;
  const uint32_t b2 = (tig & 1) ? p1 : a2;
  const uint32_t b3 = (tig & 1) ? a3 : p1;
  const uint32_t q0 = __shfl_xor_sync(0xffffffff, (tig & 2) ? b0 : b2, 2);
  const uint32_t q1 = __shfl_xor_sync(0xffffffff, (tig & 2) ? b1 : b3, 2);
  return make_uint4((tig & 2) ? q0 : b0, (tig & 2) ? q1 : b1,
                    (tig & 2) ? b2 : q0, (tig & 2) ? b3 : q1);
}

// Cooperative 4-thread 128-bit load of packed QK[atom, h, 0..31, (q,k)] (128B = 1 L2 cache line in FP16!):
// Returns even_qk[4] = (q[ntl*8+2*tig+0], k[ntl*8+2*tig+0]) and odd_qk[4] = (q[ntl*8+2*tig+1], k[ntl*8+2*tig+1]).
#if QKV16
__device__ __forceinline__ void v3_load_qk_head_f16(const __half* qk_atom_h, int tig,
                                                    uint32_t even_qk[4], uint32_t odd_qk[4]) {
  const uint4 u0 = __ldg(reinterpret_cast<const uint4*>(qk_atom_h + tig * 16));
  const uint4 u1 = __ldg(reinterpret_cast<const uint4*>(qk_atom_h + tig * 16 + 8));
  const uint4 pe = v3_transpose_4x4(u0.x, u0.z, u1.x, u1.z, tig);
  const uint4 po = v3_transpose_4x4(u0.y, u0.w, u1.y, u1.w, tig);
  even_qk[0] = pe.x; even_qk[1] = pe.y; even_qk[2] = pe.z; even_qk[3] = pe.w;
  odd_qk[0]  = po.x; odd_qk[1]  = po.y; odd_qk[2]  = po.z; odd_qk[3]  = po.w;
}

__device__ __forceinline__ void v3_load_qk_pair_f16(const __half* qa_h, const __half* qb_h, int tig,
                                                    uint32_t ae[4], uint32_t ao[4],
                                                    uint32_t be[4], uint32_t bo[4]) {
  const uint4 ua0 = __ldg(reinterpret_cast<const uint4*>(qa_h + tig * 16));
  const uint4 ua1 = __ldg(reinterpret_cast<const uint4*>(qa_h + tig * 16 + 8));
  const uint4 ub0 = __ldg(reinterpret_cast<const uint4*>(qb_h + tig * 16));
  const uint4 ub1 = __ldg(reinterpret_cast<const uint4*>(qb_h + tig * 16 + 8));
  const uint4 pae = v3_transpose_4x4(ua0.x, ua0.z, ua1.x, ua1.z, tig);
  const uint4 pao = v3_transpose_4x4(ua0.y, ua0.w, ua1.y, ua1.w, tig);
  const uint4 pbe = v3_transpose_4x4(ub0.x, ub0.z, ub1.x, ub1.z, tig);
  const uint4 pbo = v3_transpose_4x4(ub0.y, ub0.w, ub1.y, ub1.w, tig);
  ae[0] = pae.x; ae[1] = pae.y; ae[2] = pae.z; ae[3] = pae.w;
  ao[0] = pao.x; ao[1] = pao.y; ao[2] = pao.z; ao[3] = pao.w;
  be[0] = pbe.x; be[1] = pbe.y; be[2] = pbe.z; be[3] = pbe.w;
  bo[0] = pbo.x; bo[1] = pbo.y; bo[2] = pbo.z; bo[3] = pbo.w;
}
#endif

__device__ __forceinline__ void v3_store_wst8(wst_t* row_head_base, int tig, uint4 h8) {
#if WST_FMT == 1
  __stcs(reinterpret_cast<uint4*>(row_head_base + tig * 8), h8);
#endif
}

__device__ __forceinline__ float4 v3_load_v4(const qkv_t* ptr) {
#if QKV16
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
  const qkv_t *__restrict__ qk1, *__restrict__ qk2;  // [N, F, 2] interleaved (q, k) per feature!
  const float *__restrict__ ev;
  const int4 *__restrict__ PI;
  const float4 *__restrict__ PG;
  const int *__restrict__ off;
  const float *__restrict__ u1v, *__restrict__ u1d, *__restrict__ u2v, *__restrict__ u2d;
  const float *__restrict__ wa1, *__restrict__ ba1, *__restrict__ wb1, *__restrict__ bb1,
      *__restrict__ wa2, *__restrict__ ba2, *__restrict__ wb2, *__restrict__ bb2,
      *__restrict__ vr1, *__restrict__ vr2, *__restrict__ cdeg, *__restrict__ scal;
  float *__restrict__ S_pair;   // [pmax, 2, 2*NH]
  wst_t *__restrict__ Wst;      // [pmax, NH, 2, 32] head-major!
  int n, pmax;
};

struct StageV3 {
  sm_t A[NCH_P][TP][KD_STR];
  int4 pi[TP];
  float ce[TP];
  float Sv[TP][2][NCH_P][HC];
};

constexpr int PAIR_V3_SMEM = BS_BYTES + NST * (int)sizeof(StageV3);
#ifdef SMEM
static_assert(PAIR_V3_SMEM + (int)sizeof(FilterW1) <= SMEM,
              "att_pair_v3 total shared memory (dynamic + static) exceeds build.py SMEM budget");
#endif

template <bool KEEPW>
__global__ void __launch_bounds__(NTH, CTAS) att_pair_v3(PairV3Params p) {
  extern __shared__ uint8_t sm_raw[];
  sm_t* Bs = reinterpret_cast<sm_t*>(sm_raw);
  StageV3* st = reinterpret_cast<StageV3*>(sm_raw + BS_BYTES);
  __shared__ FilterW1 WA;
  const int P = min(p.off[p.n], p.pmax);
  const int tiles = (P + TP - 1) / TP;
  if (tile_of(0) >= tiles) return;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int ch0 = (NCH_P == 1) ? (int)blockIdx.y : 0;

  for (int i = tid; i < NCH_P * KD * FC; i += NTH) {
    const int cl = i / (KD * FC), ch = ch0 + cl;
    const int rem = i % (KD * FC), k = rem / FC, col = rem % FC;
    const float v = k < SH ? (ch ? p.wb2 : p.wb1)[k * F + col]
                           : (ch ? p.vr2 : p.vr1)[(k - SH) * F + col];
    Bs[(cl * FC + col) * KD_STR + k] = v3_to_sm(v);
  }
  for (int i = tid; i < 2 * (NH + 1) * SH; i += NTH) {
    const int ch = i / ((NH + 1) * SH), r = (i / SH) % (NH + 1), k = i % SH;
    WA[ch][r][k] = r < NH ? (ch ? p.wa2 : p.wa1)[r * SH + k] : (ch ? p.ba2 : p.ba1)[k];
  }
  __syncthreads();

  const float inv_nc = p.scal[0], spacing = p.scal[1], n_int = p.scal[2];

  if (warp < NPW) {
    const int pp = tid >> 3, sub = tid & 7;
    const int ch = (NCH_P == 1) ? ch0 : ((sub >> 2) & 1);
    const int cl = (NCH_P == 1) ? 0 : ch;
    const int qt = (NCH_P == 1) ? sub : (sub & 3);
    constexpr int NQ = (NCH_P == 1) ? 8 : 4;
    constexpr int HU = SH / NQ, RC = R / NQ;
    const float* uv = ch ? p.u2v : p.u1v;
    const float* ud = ch ? p.u2d : p.u1d;
    float cdeg_r[NH];
#pragma unroll
    for (int d = 0; d < NH; ++d) cdeg_r[d] = p.cdeg[d];
    int en_m[MC];
#pragma unroll
    for (int k = 0; k < MC; ++k) en_m[k] = entry_of(k * 8 + sub);

    for (int i = 0, t = tile_of(0); t < tiles; ++i, t = tile_of(i)) {
      const int s = i % NST;
      if (i >= NST) bar_sync(1 + NST + s, NTH);
      StageV3& S = st[s];
#pragma unroll 1
      for (int rd = 0; rd < RD_P; ++rd) {
        const int row = rd * PROD_PPR + pp;
        if (row >= TP) continue;
        const int q = t * TP + row;
        const bool valid = q < P;
        const int4 pi = valid ? p.PI[q] : make_int4(0, 0, -1, -1);
        const float4 g2 = valid ? p.PG[2 * q + 1] : make_float4(0.f, 0.f, 1.f, 0.f);
        float ea[MC], eb[MC];
#pragma unroll
        for (int k = 0; k < MC; ++k) {
          const int m = k * 8 + sub;
          ea[k] = __ldg(p.ev + (size_t)pi.x * M + m);
          eb[k] = __ldg(p.ev + (size_t)pi.y * M + m);
        }
        const float tc = g2.w;
        const float fi = fminf(fmaxf(floorf(tc), 0.f), n_int - 1.f);
        const size_t base0 = (size_t)fi * R, base1 = base0 + R;
        const float uu = tc - fi, u2 = uu * uu, u3 = u2 * uu;
        const float h00 = 2.f * u3 - 3.f * u2 + 1.f, h01 = 3.f * u2 - 2.f * u3;
        const float h10 = spacing * (u3 - 2.f * u2 + uu), h11 = spacing * (u3 - u2);

        float cc[NH];
#pragma unroll
        for (int d = 0; d < NH; ++d) cc[d] = 0.f;
#pragma unroll
        for (int k = 0; k < MC; ++k) {
          const float df = valid ? eb[k] - ea[k] : 0.f;
          const float df2 = df * df;
          const int en = en_m[k];
#pragma unroll
          for (int d = 0; d < NH; ++d) cc[d] += (en == d) ? df2 : 0.f;
        }
#pragma unroll
        for (int d = 0; d < NH; ++d) {
          cc[d] += __shfl_xor_sync(0xffffffff, cc[d], 1);
          cc[d] += __shfl_xor_sync(0xffffffff, cc[d], 2);
          cc[d] += __shfl_xor_sync(0xffffffff, cc[d], 4);
          cc[d] *= cdeg_r[d];
        }
#pragma unroll
        for (int j = 0; j < HU; ++j) {
          const int k = j * NQ + qt;
          float zz = WA[ch][NH][k];
#pragma unroll
          for (int d = 0; d < NH; ++d) zz = fmaf(cc[d], WA[ch][d][k], zz);
          S.A[cl][row][k] = v3_to_sm(__fdividef(zz, 1.f + __expf(-zz)));
        }
        if constexpr (RC % 4 == 0) {
#pragma unroll
          for (int j = 0; j < RC / 4; ++j) {
            const int off_c = j * (NQ * 4) + qt * 4;
            const float4 f0 = __ldg(reinterpret_cast<const float4*>(uv + base0 + off_c));
            const float4 f1 = __ldg(reinterpret_cast<const float4*>(uv + base1 + off_c));
            const float4 d0 = __ldg(reinterpret_cast<const float4*>(ud + base0 + off_c));
            const float4 d1 = __ldg(reinterpret_cast<const float4*>(ud + base1 + off_c));
            const float v0 = fmaf(h00, f0.x, fmaf(h01, f1.x, fmaf(h10, d0.x, h11 * d1.x)));
            const float v1 = fmaf(h00, f0.y, fmaf(h01, f1.y, fmaf(h10, d0.y, h11 * d1.y)));
            const float v2 = fmaf(h00, f0.z, fmaf(h01, f1.z, fmaf(h10, d0.z, h11 * d1.z)));
            const float v3 = fmaf(h00, f0.w, fmaf(h01, f1.w, fmaf(h10, d0.w, h11 * d1.w)));
#if PREC >= 2
            *reinterpret_cast<uint2*>(&S.A[cl][row][SH + off_c]) = make_uint2(v3_pack16(v0, v1), v3_pack16(v2, v3));
#else
            *reinterpret_cast<float4*>(&S.A[cl][row][SH + off_c]) = make_float4(v0, v1, v2, v3);
#endif
          }
        } else {
#pragma unroll
          for (int j = 0; j < RC / 2; ++j) {
            const int off_c = j * (NQ * 2) + qt * 2;
            const float2 f0 = __ldg(reinterpret_cast<const float2*>(uv + base0 + off_c));
            const float2 f1 = __ldg(reinterpret_cast<const float2*>(uv + base1 + off_c));
            const float2 d0 = __ldg(reinterpret_cast<const float2*>(ud + base0 + off_c));
            const float2 d1 = __ldg(reinterpret_cast<const float2*>(ud + base1 + off_c));
            const float v0 = fmaf(h00, f0.x, fmaf(h01, f1.x, fmaf(h10, d0.x, h11 * d1.x)));
            const float v1 = fmaf(h00, f0.y, fmaf(h01, f1.y, fmaf(h10, d0.y, h11 * d1.y)));
#if PREC >= 2
            *reinterpret_cast<uint32_t*>(&S.A[cl][row][SH + off_c]) = v3_pack16(v0, v1);
#else
            *reinterpret_cast<float2*>(&S.A[cl][row][SH + off_c]) = make_float2(v0, v1);
#endif
          }
        }
        if (sub == 0) { S.pi[row] = pi; S.ce[row] = g2.x; }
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
    const float* bb = ch ? p.bb2 : p.bb1;
    const qkv_t* qk_base = (ch ? p.qk2 : p.qk1) + h * 64;
    // Head-major Wst[pq, h, ch, 0..31]: W1[h] and W2[h] share the EXACT same 128B L2 cache line!
    wst_t* wst_head = p.Wst + (size_t)h * 64 + ch * 32;
    float2 bias[4];
#pragma unroll
    for (int ntl = 0; ntl < 4; ++ntl) bias[ntl] = *reinterpret_cast<const float2*>(bb + h * 32 + ntl * 8 + 2 * tig);

    for (int i = 0, t = tile_of(0); t < tiles; ++i, t = tile_of(i)) {
      const int s = i % NST;
      bar_sync(1 + s, NTH);
      StageV3& S = st[s];

      float cf[MT][4][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int ntl = 0; ntl < 4; ++ntl)
#pragma unroll
          for (int j = 0; j < 4; ++j) cf[mt][ntl][j] = 0.f;

#pragma unroll 1
      for (int kt = 0; kt < KD / KSTEP; ++kt) {
#if PREC >= 2
        uint32_t bfrag[2][2][2];
#pragma unroll
        for (int half = 0; half < 2; ++half)
          v3_ldm_b2_16(bfrag[half], Bc + (h * 32 + half * 16) * KD_STR + kt * 16, KD_STR, lane);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          uint32_t afrag[4];
          v3_ldm_a16(afrag, &S.A[cl][mt * 16][kt * 16], KD_STR, lane);
#pragma unroll
          for (int ntl = 0; ntl < 4; ++ntl)
            v3_mma16(cf[mt][ntl], afrag, bfrag[ntl >> 1][ntl & 1][0], bfrag[ntl >> 1][ntl & 1][1]);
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
        for (int mt = 0; mt < MT; ++mt) {
          uint32_t araw[4], ahi[4];
          ldm_a(araw, &S.A[cl][mt * 16][kt * 8], KD_STR, lane);
#pragma unroll
          for (int j = 0; j < 4; ++j) ahi[j] = tf32(__uint_as_float(araw[j]));
#pragma unroll
          for (int ntl = 0; ntl < 4; ++ntl) mma(cf[mt][ntl], ahi, bh[ntl][0], bh[ntl][1]);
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
        for (int mt = 0; mt < MT; ++mt) {
          uint32_t araw[4], ahi[4], alo[4];
          ldm_a(araw, &S.A[cl][mt * 16][kt * 8], KD_STR, lane);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float v = __uint_as_float(araw[j]);
            ahi[j] = tf32(v);
            alo[j] = tlo(v - __uint_as_float(ahi[j]));
          }
#pragma unroll
          for (int ntl = 0; ntl < 4; ++ntl) {
            mma(cf[mt][ntl], alo, bh[ntl][0], bh[ntl][1]);
            mma(cf[mt][ntl], ahi, bl[ntl][0], bl[ntl][1]);
            mma(cf[mt][ntl], ahi, bh[ntl][0], bh[ntl][1]);
          }
        }
#endif
      }

#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int r0 = mt * 16 + g, r1 = r0 + 8;
        const int4 pi0 = S.pi[r0], pi1 = S.pi[r1];
        const float ce0 = S.ce[r0], ce1 = S.ce[r1];
        float sab0 = 0.f, sab1 = 0.f, sba0 = 0.f, sba1 = 0.f;
#if QKV16
#if WST_FMT >= 1
        uint32_t h0_pk[4], h1_pk[4];
#endif
        // Process r0 then r1 sequentially to reuse the 16 QK registers -> ZERO register spills!
        {
          uint32_t ae[4], ao[4], be[4], bo[4];
          v3_load_qk_pair_f16(qk_base + (size_t)pi0.x * (2 * F),
                              qk_base + (size_t)pi0.y * (2 * F), tig, ae, ao, be, bo);
#pragma unroll
          for (int ntl = 0; ntl < 4; ++ntl) {
            const float2 bq = bias[ntl];
            const float w00 = cf[mt][ntl][0] + bq.x, w01 = cf[mt][ntl][1] + bq.y;
            const float2 fae = __half22float2(*reinterpret_cast<const __half2*>(&ae[ntl]));
            const float2 fao = __half22float2(*reinterpret_cast<const __half2*>(&ao[ntl]));
            const float2 fbe = __half22float2(*reinterpret_cast<const __half2*>(&be[ntl]));
            const float2 fbo = __half22float2(*reinterpret_cast<const __half2*>(&bo[ntl]));
            sab0 = fmaf(fae.x * fbe.y, w00, fmaf(fao.x * fbo.y, w01, sab0));
            sba0 = fmaf(fbe.x * fae.y, w00, fmaf(fbo.x * fao.y, w01, sba0));
            if constexpr (KEEPW) {
#if WST_FMT >= 1
              h0_pk[ntl] = v3_pack_h2(w00, w01);
#else
              wst_t* wst0_p = wst_head + (size_t)(t * TP + r0) * (2 * F) + 2 * tig + ntl * 8;
              if (pi0.z >= 0) __stcs(reinterpret_cast<float2*>(wst0_p), make_float2(w00, w01));
#endif
            }
          }
          if (__all_sync(0xffffffff, pi1.x == pi0.x)) {
            v3_load_qk_head_f16(qk_base + (size_t)pi1.y * (2 * F), tig, be, bo);
          } else {
            v3_load_qk_pair_f16(qk_base + (size_t)pi1.x * (2 * F),
                                qk_base + (size_t)pi1.y * (2 * F), tig, ae, ao, be, bo);
          }
#pragma unroll
          for (int ntl = 0; ntl < 4; ++ntl) {
            const float2 bq = bias[ntl];
            const float w10 = cf[mt][ntl][2] + bq.x, w11 = cf[mt][ntl][3] + bq.y;
            const float2 fae = __half22float2(*reinterpret_cast<const __half2*>(&ae[ntl]));
            const float2 fao = __half22float2(*reinterpret_cast<const __half2*>(&ao[ntl]));
            const float2 fbe = __half22float2(*reinterpret_cast<const __half2*>(&be[ntl]));
            const float2 fbo = __half22float2(*reinterpret_cast<const __half2*>(&bo[ntl]));
            sab1 = fmaf(fae.x * fbe.y, w10, fmaf(fao.x * fbo.y, w11, sab1));
            sba1 = fmaf(fbe.x * fae.y, w10, fmaf(fbo.x * fao.y, w11, sba1));
            if constexpr (KEEPW) {
#if WST_FMT >= 1
              h1_pk[ntl] = v3_pack_h2(w10, w11);
#else
              wst_t* wst1_p = wst_head + (size_t)(t * TP + r1) * (2 * F) + 2 * tig + ntl * 8;
              if (pi1.z >= 0) __stcs(reinterpret_cast<float2*>(wst1_p), make_float2(w10, w11));
#endif
            }
          }
        }
#if WST_FMT >= 1
        if constexpr (KEEPW) {
          const uint4 w0_8 = v3_transpose_4x4(h0_pk[0], h0_pk[1], h0_pk[2], h0_pk[3], tig);
          const uint4 w1_8 = v3_transpose_4x4(h1_pk[0], h1_pk[1], h1_pk[2], h1_pk[3], tig);
          if (pi0.z >= 0) v3_store_wst8(wst_head + (size_t)(t * TP + r0) * (2 * F), tig, w0_8);
          if (pi1.z >= 0) v3_store_wst8(wst_head + (size_t)(t * TP + r1) * (2 * F), tig, w1_8);
        }
#endif
#else
        // Add bias in-place and emit Wst BEFORE loading QK -> zero reg overlap with QK loads!
#pragma unroll
        for (int ntl = 0; ntl < 4; ++ntl) {
          const float2 bq = bias[ntl];
          cf[mt][ntl][0] += bq.x; cf[mt][ntl][1] += bq.y;
          cf[mt][ntl][2] += bq.x; cf[mt][ntl][3] += bq.y;
        }
        if constexpr (KEEPW) {
#if WST_FMT >= 1
          {
            const uint4 w0_8 = v3_transpose_4x4(
                v3_pack_h2(cf[mt][0][0], cf[mt][0][1]), v3_pack_h2(cf[mt][1][0], cf[mt][1][1]),
                v3_pack_h2(cf[mt][2][0], cf[mt][2][1]), v3_pack_h2(cf[mt][3][0], cf[mt][3][1]), tig);
            if (pi0.z >= 0) v3_store_wst8(wst_head + (size_t)(t * TP + r0) * (2 * F), tig, w0_8);
          }
          {
            const uint4 w1_8 = v3_transpose_4x4(
                v3_pack_h2(cf[mt][0][2], cf[mt][0][3]), v3_pack_h2(cf[mt][1][2], cf[mt][1][3]),
                v3_pack_h2(cf[mt][2][2], cf[mt][2][3]), v3_pack_h2(cf[mt][3][2], cf[mt][3][3]), tig);
            if (pi1.z >= 0) v3_store_wst8(wst_head + (size_t)(t * TP + r1) * (2 * F), tig, w1_8);
          }
#else
#pragma unroll
          for (int ntl = 0; ntl < 4; ++ntl) {
            wst_t* wst0_p = wst_head + (size_t)(t * TP + r0) * (2 * F) + 2 * tig + ntl * 8;
            wst_t* wst1_p = wst_head + (size_t)(t * TP + r1) * (2 * F) + 2 * tig + ntl * 8;
            if (pi0.z >= 0) __stcs(reinterpret_cast<float2*>(wst0_p), make_float2(cf[mt][ntl][0], cf[mt][ntl][1]));
            if (pi1.z >= 0) __stcs(reinterpret_cast<float2*>(wst1_p), make_float2(cf[mt][ntl][2], cf[mt][ntl][3]));
          }
#endif
        }
        const float* qa0_p = qk_base + (size_t)pi0.x * (2 * F) + 4 * tig;
        const float* qb0_p = qk_base + (size_t)pi0.y * (2 * F) + 4 * tig;
        const float* qb1_p = qk_base + (size_t)pi1.y * (2 * F) + 4 * tig;
        if (__all_sync(0xffffffff, pi1.x == pi0.x)) {
#pragma unroll
          for (int ntl = 0; ntl < 4; ++ntl) {
            const int off_f = ntl * 16;
            const float4 fa0 = __ldg(reinterpret_cast<const float4*>(qa0_p + off_f));
            const float4 fb0 = __ldg(reinterpret_cast<const float4*>(qb0_p + off_f));
            const float4 fb1 = __ldg(reinterpret_cast<const float4*>(qb1_p + off_f));
            sab0 = fmaf(fa0.x * fb0.y, cf[mt][ntl][0], fmaf(fa0.z * fb0.w, cf[mt][ntl][1], sab0));
            sba0 = fmaf(fb0.x * fa0.y, cf[mt][ntl][0], fmaf(fb0.z * fa0.w, cf[mt][ntl][1], sba0));
            sab1 = fmaf(fa0.x * fb1.y, cf[mt][ntl][2], fmaf(fa0.z * fb1.w, cf[mt][ntl][3], sab1));
            sba1 = fmaf(fb1.x * fa0.y, cf[mt][ntl][2], fmaf(fb1.z * fa0.w, cf[mt][ntl][3], sba1));
          }
        } else {
          const float* qa1_p = qk_base + (size_t)pi1.x * (2 * F) + 4 * tig;
#pragma unroll
          for (int ntl = 0; ntl < 4; ++ntl) {
            const int off_f = ntl * 16;
            const float4 fa0 = __ldg(reinterpret_cast<const float4*>(qa0_p + off_f));
            const float4 fb0 = __ldg(reinterpret_cast<const float4*>(qb0_p + off_f));
            sab0 = fmaf(fa0.x * fb0.y, cf[mt][ntl][0], fmaf(fa0.z * fb0.w, cf[mt][ntl][1], sab0));
            sba0 = fmaf(fb0.x * fa0.y, cf[mt][ntl][0], fmaf(fb0.z * fa0.w, cf[mt][ntl][1], sba0));
          }
#pragma unroll
          for (int ntl = 0; ntl < 4; ++ntl) {
            const int off_f = ntl * 16;
            const float4 fa1 = __ldg(reinterpret_cast<const float4*>(qa1_p + off_f));
            const float4 fb1 = __ldg(reinterpret_cast<const float4*>(qb1_p + off_f));
            sab1 = fmaf(fa1.x * fb1.y, cf[mt][ntl][2], fmaf(fa1.z * fb1.w, cf[mt][ntl][3], sab1));
            sba1 = fmaf(fb1.x * fa1.y, cf[mt][ntl][2], fmaf(fb1.z * fa1.w, cf[mt][ntl][3], sba1));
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

      bar_sync(1 + 2 * NST, NCW * 32);
      constexpr int HQ = HC / 4;
      for (int v = threadIdx.x - NPW * 32; v < TP * 2 * NCH_P * HQ; v += NCW * 32) {
        const int q = v % HQ, u1 = v / HQ;
        const int cl_w = u1 % NCH_P, u2 = u1 / NCH_P;
        const int side = u2 & 1, row = u2 >> 1;
        const int pq = t * TP + row;
        if (pq < P) {
          __stcs(reinterpret_cast<float4*>(p.S_pair + ((size_t)pq * 2 + side) * (2 * NH) + (ch0 + cl_w) * NH + 4 * q),
                 *reinterpret_cast<const float4*>(&S.Sv[row][side][cl_w][4 * q]));
        }
      }
      if (tile_of(i + NST) < tiles) bar_arrive(1 + NST + s, NTH);
    }
  }
}

// ===================================================================================== //
// 2. att_msg_v3: PG-backed + Vectorized 8-lane/head x 4-elem v1 loads (4x fewer loads!)
// ===================================================================================== //
struct MsgV3Params {
  const qkv_t *__restrict__ v1;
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
#pragma unroll
  for (int i = 0; i < MH_V3; ++i)
    dev[i] = fmaf(s2[entry_of(HALF * MH_V3 + i)], ylm(yidx(HALF * MH_V3 + i), x, y, z), dev[i]);
}

constexpr int MW_V3 = 8;
constexpr int MSG_HG = NH / 4;  // 1 (T-M) or 2 (T-L) groups of 4 heads
__global__ void __launch_bounds__(MW_V3 * 32, 3) att_msg_v3(MsgV3Params p) {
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
      const qkv_t* vr0 = p.v1 + (size_t)b0 * F + h_loc * 32 + f_loc;
      const qkv_t* vr1 = p.v1 + (size_t)b1 * F + h_loc * 32 + f_loc;
      const qkv_t* vr2 = p.v1 + (size_t)b2 * F + h_loc * 32 + f_loc;
      const qkv_t* vr3 = p.v1 + (size_t)b3 * F + h_loc * 32 + f_loc;
#pragma unroll
      for (int g = 0; g < MSG_HG; ++g) {
        const float sc0 = sm_sc[warp][j + 0][g * 4 + h_loc];
        const float sc1 = sm_sc[warp][j + 1][g * 4 + h_loc];
        const float sc2 = sm_sc[warp][j + 2][g * 4 + h_loc];
        const float sc3 = sm_sc[warp][j + 3][g * 4 + h_loc];
#if QKV16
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
      const qkv_t* vr = p.v1 + (size_t)b * F + h_loc * 32 + f_loc;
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
    const int p_raw = valid ? prow[c] : 0;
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
  if (e == 0) {
#pragma unroll
    for (int i = 0; i < MH_V3; ++i) {
      const int col = half * MH_V3 + i;
      p.ev_out[(size_t)out_row * M + col] = p.ev_in[(size_t)in_row * M + col] + dev[i];
    }
  }
}

static std::atomic<uint64_t> g_pair_v3_smem_mask{0};
extern "C" int InitPair7Smem(int dev) {
  cudaError_t err = cudaSuccess;
  if (PAIR_V3_SMEM > 48 * 1024) {
    DeviceGuard guard(dev);
    if (guard.err != cudaSuccess) return (int)guard.err;
    cudaError_t e1 = cudaFuncSetAttribute(att_pair_v3<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, PAIR_V3_SMEM);
    cudaError_t e2 = cudaFuncSetAttribute(att_pair_v3<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, PAIR_V3_SMEM);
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
                             ffi::Buffer<QKV_FFI_T> qk1, ffi::Buffer<QKV_FFI_T> qk2,
                             F32 ev, S32 PI, F32 PG, S32 off,
                             F32 u1v, F32 u1d, F32 u2v, F32 u2d,
                             F32 wa1, F32 ba1, F32 wb1, F32 bb1, F32 wa2, F32 ba2, F32 wb2, F32 bb2,
                             F32 vr1, F32 vr2, F32 cdeg, F32 scal,
                             RF32 S_pair, ffi::ResultBuffer<WST_FFI_T> Wst, int64_t P, int64_t keep_w) {
  PairV3Params p;
  p.qk1 = reinterpret_cast<const qkv_t*>(qk1.typed_data());
  p.qk2 = reinterpret_cast<const qkv_t*>(qk2.typed_data());
  p.ev = ev.typed_data(); p.PI = reinterpret_cast<const int4*>(PI.typed_data());
  p.PG = reinterpret_cast<const float4*>(PG.typed_data()); p.off = off.typed_data();
  p.u1v = u1v.typed_data(); p.u1d = u1d.typed_data(); p.u2v = u2v.typed_data(); p.u2d = u2d.typed_data();
  p.wa1 = wa1.typed_data(); p.ba1 = ba1.typed_data(); p.wb1 = wb1.typed_data(); p.bb1 = bb1.typed_data();
  p.wa2 = wa2.typed_data(); p.ba2 = ba2.typed_data(); p.wb2 = wb2.typed_data(); p.bb2 = bb2.typed_data();
  p.vr1 = vr1.typed_data(); p.vr2 = vr2.typed_data(); p.cdeg = cdeg.typed_data(); p.scal = scal.typed_data();
  p.S_pair = S_pair->typed_data(); p.Wst = reinterpret_cast<wst_t*>(Wst->typed_data());
  p.n = (int)off.dimensions()[0] - 1; p.pmax = (int)P;
  maybe_init_pair_v3_smem(stream);
  const int gx = (NCH_P == 1) ? num_sms() : (num_sms() * CTAS);
  if (keep_w) att_pair_v3<true><<<dim3(gx, NCH_P == 1 ? 2 : 1), NTH, PAIR_V3_SMEM, stream>>>(p);
  else        att_pair_v3<false><<<dim3(gx, NCH_P == 1 ? 2 : 1), NTH, PAIR_V3_SMEM, stream>>>(p);
  return launch_status();
}

static ffi::Error MsgV3Impl(cudaStream_t stream, ffi::Buffer<QKV_FFI_T> v1, F32 S_pair, F32 PG,
                            S32 nbr, S32 cnt, S32 PIDX, S32 row0, F32 x_in, F32 ev_in,
                            RF32 x_out, RF32 ev_out, int64_t NL, int64_t KS, int64_t halo_H, int64_t local_out) {
  MsgV3Params p;
  p.v1 = reinterpret_cast<const qkv_t*>(v1.typed_data());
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
        .Arg<ffi::Buffer<QKV_FFI_T>>().Arg<ffi::Buffer<QKV_FFI_T>>()
        .Arg<F32>().Arg<S32>().Arg<F32>().Arg<S32>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Ret<F32>().Ret<ffi::Buffer<WST_FFI_T>>().Attr<int64_t>("P").Attr<int64_t>("keep_w"));

SO3LR_FFI_HANDLER(AttMsg, MsgV3Impl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<QKV_FFI_T>>().Arg<F32>().Arg<F32>()
        .Arg<S32>().Arg<S32>().Arg<S32>().Arg<S32>().Arg<F32>().Arg<F32>()
        .Ret<F32>().Ret<F32>().Attr<int64_t>("NL").Attr<int64_t>("KS")
        .Attr<int64_t>("halo_H").Attr<int64_t>("local_out"));
