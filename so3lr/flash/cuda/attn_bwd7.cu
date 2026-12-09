// Attention backward CUDA kernels (Arch B v3/v4):
//   - USE_BWD_V4=1 (NH=4 Fast FP16): Zero-Global-Read SMEM Epilogue bwd7_v4 + shared bwd_gather
//   - USE_BWD_V4=0 (NH=8 Fast, ALL Strict TF32x3, CHSPLIT): Tensor-Core WA^T bwd7_v3 + shared bwd_gather
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

#include "attn_common.cuh"
#include "ffi_common.cuh"

#ifndef PREC
#define PREC 3
#endif
static_assert(PREC >= 0 && PREC <= 3, "PREC must be 0 (TF32x3), 1 (TF32x1), 2 (BF16), or 3 (FP16)");
#ifdef USE_BWD_V4
static_assert(PREC == 3 && TP == 32, "bwd7_v4 targets FP16 (PREC=3, TP=32)");
#endif

#ifndef WST_FMT
#define WST_FMT (PREC >= 2 ? 1 : 0)
#endif
#ifndef SC16
#define SC16 0
#endif
#ifndef GFV16
#define GFV16 0
#endif
#ifndef QKV16
#define QKV16 0
#endif
#ifndef TP
#define TP 32
#endif
#ifndef NSTAGES
#define NSTAGES 2
#endif
#ifndef NCH_B
#ifdef CHSPLIT
#define NCH_B 1
#else
#define NCH_B (PREC >= 2 ? 2 : (HC == 4 ? 2 : 1))
#endif
#endif
#ifndef NPW
#define NPW 4
#endif
static_assert(NPW == 4 || NPW == 8, "NPW must be 4 or 8");
#ifndef CTAS
#define CTAS (NCH_B == 2 && HC == 4 && PREC >= 2 && NPW == 4 ? 2 : (NCH_B == 1 && HC == 4 ? 2 : 1))
#endif

#if PREC == 3
using sm_t = __half;
constexpr int KD_STR = KD + 8;
constexpr float GWR_SCALE = 16.0f, INV_GWR_SCALE = 1.0f / 16.0f;
#elif PREC == 2
using sm_t = __nv_bfloat16;
constexpr int KD_STR = KD + 8;
constexpr float GWR_SCALE = 1.0f, INV_GWR_SCALE = 1.0f;
#else
using sm_t = float;
constexpr int KD_STR = KD + 4;
constexpr float GWR_SCALE = 1.0f, INV_GWR_SCALE = 1.0f;
#endif

#if WST_FMT == 1
using wst_t = __half;
#define WST_FFI_T ffi::F16
#else
using wst_t = float;
#define WST_FFI_T ffi::F32
#endif

#if SC16
using sc_t = __half;
#define SC_FFI_T ffi::F16
constexpr float SC_SCALE = 16.0f, INV_SC_SCALE = 1.0f / 16.0f;
#else
using sc_t = float;
#define SC_FFI_T ffi::F32
constexpr float SC_SCALE = 1.0f, INV_SC_SCALE = 1.0f;
#endif

#if GFV16
using gfv_t = __half;
#define GFV_FFI_T ffi::F16
constexpr float GEV_SCALE = 16.0f, INV_GEV_SCALE = 1.0f / 16.0f;
#else
using gfv_t = float;
#define GFV_FFI_T ffi::F32
constexpr float GEV_SCALE = 1.0f, INV_GEV_SCALE = 1.0f;
#endif

#if QKV16
using qkv_t = __half;
#define QKV_FFI_T ffi::F16
#else
using qkv_t = float;
#define QKV_FFI_T ffi::F32
#endif

constexpr int NSCP = 8 * NH;
constexpr int NFW = 6;
constexpr int GFVS = ((M + NFW + 31) / 32) * 32;
constexpr int GFV_STR = GFVS + (16 / (int)sizeof(gfv_t));   // 16B-aligned stride avoiding 32-way bank conflicts
constexpr int GMS = GFVS / 32;
constexpr int MT = TP / 16;
constexpr int NCW = NCH_B * HC;
constexpr int NTH = (NPW + NCW) * 32;
constexpr int NST = NSTAGES;
constexpr int BSW = FC + 4;
constexpr int BVW = R + 4;
constexpr int PROD_PPR = NPW * 4;
constexpr int RD_P = TP / PROD_PPR;
constexpr int EPI_PARTS = (NCW == 16 && M % 16 == 0) ? 16 : 8;
constexpr int EPI_M = M / EPI_PARTS;

__host__ __device__ constexpr int b_entry_of_c(int m) {
  int st = 0, en = 0;
  for (int e = 0; e < NH; ++e) { if (m >= st) en = e; st += 2 * deg_of(e) + 1; }
  return en;
}
__host__ __device__ constexpr int b_yidx_c(int m) {
  int st = 0, y = 0;
  for (int e = 0; e < NH; ++e) { if (m >= st) y = y_off(e) + (m - st); st += 2 * deg_of(e) + 1; }
  return y;
}
__host__ __device__ constexpr uint32_t b_deg_mask(int m0, int cnt) {
  uint32_t mask = 0;
  for (int m = m0; m < m0 + cnt; ++m) mask |= (1u << b_entry_of_c(m));
  return mask;
}
template <int I> struct BConstInt { static constexpr int value = I; };
template <int I, int N, typename Fn>
__device__ __forceinline__ void b_unroll_c(Fn&& fn) {
  if constexpr (I < N) { fn(BConstInt<I>{}); b_unroll_c<I + 1, N>(fn); }
}

__device__ __forceinline__ sm_t b_to_sm(float x) {
#if PREC == 3
  return __float2half_rn(x);
#elif PREC == 2
  return __float2bfloat16_rn(x);
#else
  return x;
#endif
}

__device__ __forceinline__ uint32_t b_pack16(float x, float y) {
#if PREC == 3
  // Clamp to FP16 finite max to prevent high-force GWR_SCALE=16 transients from producing Inf->NaN.
  x = fminf(fmaxf(x, -65504.f), 65504.f);
  y = fminf(fmaxf(y, -65504.f), 65504.f);
  __half2 v = __floats2half2_rn(x, y);
  return *reinterpret_cast<const uint32_t*>(&v);
#else
  __nv_bfloat162 v = __floats2bfloat162_rn(x, y);
  return *reinterpret_cast<const uint32_t*>(&v);
#endif
}

__device__ __forceinline__ uint4 b_transpose_4x4(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int tig) {
  const uint32_t p0 = __shfl_xor_sync(0xffffffff, (tig & 1) ? a0 : a1, 1);
  const uint32_t p1 = __shfl_xor_sync(0xffffffff, (tig & 1) ? a2 : a3, 1);
  const uint32_t b0 = (tig & 1) ? p0 : a0, b1 = (tig & 1) ? a1 : p0;
  const uint32_t b2 = (tig & 1) ? p1 : a2, b3 = (tig & 1) ? a3 : p1;
  const uint32_t q0 = __shfl_xor_sync(0xffffffff, (tig & 2) ? b0 : b2, 2);
  const uint32_t q1 = __shfl_xor_sync(0xffffffff, (tig & 2) ? b1 : b3, 2);
  return make_uint4((tig & 2) ? q0 : b0, (tig & 2) ? q1 : b1, (tig & 2) ? b2 : q0, (tig & 2) ? b3 : q1);
}

#if QKV16
__device__ __forceinline__ void b_load_qk_head_f16(const __half* qk_atom_h, int tig,
                                                   uint32_t even_qk[4], uint32_t odd_qk[4]) {
  const uint4 u0 = __ldg(reinterpret_cast<const uint4*>(qk_atom_h + tig * 16));
  const uint4 u1 = __ldg(reinterpret_cast<const uint4*>(qk_atom_h + tig * 16 + 8));
  const uint4 pe = b_transpose_4x4(u0.x, u0.z, u1.x, u1.z, tig);
  const uint4 po = b_transpose_4x4(u0.y, u0.w, u1.y, u1.w, tig);
  even_qk[0] = pe.x; even_qk[1] = pe.y; even_qk[2] = pe.z; even_qk[3] = pe.w;
  odd_qk[0]  = po.x; odd_qk[1]  = po.y; odd_qk[2]  = po.z; odd_qk[3]  = po.w;
}

__device__ __forceinline__ void b_load_qk_pair_f16(const __half* qa_h, const __half* qb_h, int tig,
                                                   uint32_t ae[4], uint32_t ao[4],
                                                   uint32_t be[4], uint32_t bo[4]) {
  const uint4 ua0 = __ldg(reinterpret_cast<const uint4*>(qa_h + tig * 16));
  const uint4 ua1 = __ldg(reinterpret_cast<const uint4*>(qa_h + tig * 16 + 8));
  const uint4 ub0 = __ldg(reinterpret_cast<const uint4*>(qb_h + tig * 16));
  const uint4 ub1 = __ldg(reinterpret_cast<const uint4*>(qb_h + tig * 16 + 8));
  const uint4 pae = b_transpose_4x4(ua0.x, ua0.z, ua1.x, ua1.z, tig);
  const uint4 pao = b_transpose_4x4(ua0.y, ua0.w, ua1.y, ua1.w, tig);
  const uint4 pbe = b_transpose_4x4(ub0.x, ub0.z, ub1.x, ub1.z, tig);
  const uint4 pbo = b_transpose_4x4(ub0.y, ub0.w, ub1.y, ub1.w, tig);
  ae[0] = pae.x; ae[1] = pae.y; ae[2] = pae.z; ae[3] = pae.w;
  ao[0] = pao.x; ao[1] = pao.y; ao[2] = pao.z; ao[3] = pao.w;
  be[0] = pbe.x; be[1] = pbe.y; be[2] = pbe.z; be[3] = pbe.w;
  bo[0] = pbo.x; bo[1] = pbo.y; bo[2] = pbo.z; bo[3] = pbo.w;
}
#endif

__device__ __forceinline__ void b_load_qkv8(const qkv_t* ptr, float out[8]) {
#if QKV16
  const uint4 raw = __ldg(reinterpret_cast<const uint4*>(ptr));
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
  const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
  const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
  out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
  out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
#else
  const float4 f0 = __ldg(reinterpret_cast<const float4*>(ptr));
  const float4 f1 = __ldg(reinterpret_cast<const float4*>(ptr + 4));
  out[0] = f0.x; out[1] = f0.y; out[2] = f0.z; out[3] = f0.w;
  out[4] = f1.x; out[5] = f1.y; out[6] = f1.z; out[7] = f1.w;
#endif
}

__device__ __forceinline__ float4 b_load_qkv4(const qkv_t* ptr) {
#if QKV16
  const uint2 raw = __ldg(reinterpret_cast<const uint2*>(ptr));
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
  return make_float4(f0.x, f0.y, f1.x, f1.y);
#else
  return __ldg(reinterpret_cast<const float4*>(ptr));
#endif
}

__device__ __forceinline__ void b_load_qk4(const qkv_t* ptr, float q[4], float k[4]) {
#if QKV16
  const uint4 raw = __ldg(reinterpret_cast<const uint4*>(ptr));
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
  const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
  const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
  q[0] = f0.x; k[0] = f0.y; q[1] = f1.x; k[1] = f1.y;
  q[2] = f2.x; k[2] = f2.y; q[3] = f3.x; k[3] = f3.y;
#else
  const float4 f0 = __ldg(reinterpret_cast<const float4*>(ptr));
  const float4 f1 = __ldg(reinterpret_cast<const float4*>(ptr + 4));
  q[0] = f0.x; k[0] = f0.y; q[1] = f0.z; k[1] = f0.w;
  q[2] = f1.x; k[2] = f1.y; q[3] = f1.z; k[3] = f1.w;
#endif
}

__device__ __forceinline__ float4 b_load_wst4(const wst_t* ptr) {
#if WST_FMT == 1
  const uint2 raw = __ldg(reinterpret_cast<const uint2*>(ptr));
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
  return make_float4(f0.x, f0.y, f1.x, f1.y);
#else
  return __ldg(reinterpret_cast<const float4*>(ptr));
#endif
}

__device__ __forceinline__ float b_load_sc1(const sc_t* ptr) {
#if SC16
  uint16_t raw = __ldcs(reinterpret_cast<const uint16_t*>(ptr));
  return __half2float(*reinterpret_cast<const __half*>(&raw)) * INV_SC_SCALE;
#else
  return __ldcs(ptr);
#endif
}

__device__ __forceinline__ float b_load_gfv1(const gfv_t* ptr) {
#if GFV16
  uint16_t raw = __ldcs(reinterpret_cast<const uint16_t*>(ptr));
  return __half2float(*reinterpret_cast<const __half*>(&raw));
#else
  return __ldcs(ptr);
#endif
}

__device__ __forceinline__ void b_mma16(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
#if PREC == 3
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

template <typename T16>
__device__ __forceinline__ void b_ldm_b1_16(uint32_t& b0, uint32_t& b1, const T16* bt, int stride, int lane) {
  const uint32_t addr = (uint32_t)__cvta_generic_to_shared(bt + (lane & 7) * stride + (((lane >> 3) & 1) << 3));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(addr));
}

template <typename T16>
__device__ __forceinline__ void b_ldm_b2_16_trans(uint32_t b[2][2], const T16* b_orig, int stride, int lane) {
  const uint32_t addr = (uint32_t)__cvta_generic_to_shared(b_orig + (lane & 15) * stride + ((lane >> 4) << 3));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(b[0][0]), "=r"(b[0][1]), "=r"(b[1][0]), "=r"(b[1][1]) : "r"(addr));
}

struct B7Params {
  const qkv_t *__restrict__ qk1, *__restrict__ v1, *__restrict__ qk2, *__restrict__ gdx;
  const float *__restrict__ ev, *__restrict__ gdev;
  const int4 *__restrict__ PI;
  const float4 *__restrict__ PG;
  const int *__restrict__ off;
  const float *__restrict__ u1d, *__restrict__ u1v, *__restrict__ u2d, *__restrict__ u2v;
  const float *__restrict__ wa1, *__restrict__ ba1, *__restrict__ wb1, *__restrict__ wa2, *__restrict__ ba2,
      *__restrict__ wb2, *__restrict__ vr1, *__restrict__ vr2, *__restrict__ cdeg, *__restrict__ scal,
      *__restrict__ par;
  const float *__restrict__ S_pair;
  sc_t *__restrict__ SC_pair;
  gfv_t *__restrict__ GFV_pair;
  int n, pmax;
};

#ifdef USE_BWD_V4
constexpr int MQ_B4 = M / 4;
constexpr int DF_STR = M + 4;
constexpr int GANG_STR = (MQ_B4 % 4 == 0) ? (M + 4) : (M + 2);

struct B7V4Stage {
  sm_t DZ[NCH_B][TP][SH + 8];
  float DU[NCH_B][TP][R + 4];
  float ga2[TP][NH], gar2[TP][NH];
  float ga1[TP][HC], gar1[TP][HC];
  int4 pi[TP];
  float4 g0[TP], g1[TP];
  float sf[TP][2][2 * NH];
  __half DF[TP][DF_STR];      // ev[b] - ev[a] cached ONCE in SMEM (bank-padded, 8B-aligned)
  float GANG[TP][GANG_STR];   // al2*gdev[a] + par*alr2*gdev[b] cached ONCE (bank-padded)
};

struct B7V4Epi {
  float GCD[NCW][TP][NH];
  float GRR[TP][NCW], GCE[TP][NCW];
  float SCP[TP][NH][8];
  gfv_t GFV_SM[TP][GFV_STR];
};

static_assert(sizeof(B7V4Stage::DU) >= (size_t)4 * TP * NH * sizeof(float), "S.DU holds scr_cc");
static_assert(sizeof(B7V4Stage::DZ) + sizeof(B7V4Stage::DU) >= (size_t)3 * 4 * TP * NH * sizeof(float),
              "S.DU + S.DZ holds scr_cc + scr_ga + scr_gr");
static_assert(TP * NH * 8 >= EPI_PARTS * TP * 3, "E.SCP holds epilogue angular partials");

struct alignas(16) B7V4StaticSmem {
  FilterW1 WA;
  sm_t WA_sm[2][8][SH + 8];
};

constexpr int B4_W_BYTES = ((NCH_B * FC * KD_STR * (int)sizeof(sm_t) + 15) / 16) * 16;
constexpr int B7_V4_SMEM = B4_W_BYTES + NST * (int)sizeof(B7V4Stage) + (int)sizeof(B7V4Epi);
constexpr int B7_V4_STATIC_SMEM = (int)sizeof(B7V4StaticSmem);
#ifdef SMEM
static_assert(B7_V4_SMEM + B7_V4_STATIC_SMEM <= SMEM,
              "bwd7_v4 total shared memory (dynamic + static) exceeds build.py SMEM budget");
#endif

template <int W>
__device__ __forceinline__ void b4_prod_ev_quarter(const B7Params& p, B7V4Stage& S, bool rvalid, int4 pi,
                                                   float4 g0, float* scr_cc, float* scr_ga, float* scr_gr, int row) {
  constexpr int m0 = W * MQ_B4;
  constexpr uint32_t mask = b_deg_mask(m0, MQ_B4);
  float cc[NH], ga[NH], gr[NH];
#pragma unroll
  for (int d = 0; d < NH; ++d) { cc[d] = 0.f; ga[d] = 0.f; gr[d] = 0.f; }
  const float* sf = &S.sf[row][0][0];
  const float* eva_p = p.ev + (size_t)pi.x * M + m0;
  const float* evb_p = p.ev + (size_t)pi.y * M + m0;
  const float* gda_p = p.gdev + (size_t)pi.x * M + m0;
  const float* gdb_p = p.gdev + (size_t)pi.y * M + m0;
  if constexpr (MQ_B4 % 4 == 0) {
    b_unroll_c<0, MQ_B4 / 4>([&](auto vc) {
      constexpr int k4 = decltype(vc)::value * 4;
      const float4 ea = rvalid ? __ldg(reinterpret_cast<const float4*>(eva_p + k4)) : make_float4(0.f, 0.f, 0.f, 0.f);
      const float4 eb = rvalid ? __ldg(reinterpret_cast<const float4*>(evb_p + k4)) : make_float4(0.f, 0.f, 0.f, 0.f);
      const float4 ga4 = rvalid ? __ldg(reinterpret_cast<const float4*>(gda_p + k4)) : make_float4(0.f, 0.f, 0.f, 0.f);
      const float4 gb4 = rvalid ? __ldg(reinterpret_cast<const float4*>(gdb_p + k4)) : make_float4(0.f, 0.f, 0.f, 0.f);
      const float dfs[4] = {eb.x - ea.x, eb.y - ea.y, eb.z - ea.z, eb.w - ea.w};
      const float gas[4] = {ga4.x, ga4.y, ga4.z, ga4.w};
      const float gbs[4] = {gb4.x, gb4.y, gb4.z, gb4.w};
      // Store DF[row][m0+k4..+3] as uint2 (4 halfs) and GANG[row][m0+k4..+3] as float4!
      *reinterpret_cast<uint2*>(&S.DF[row][m0 + k4]) = make_uint2(b_pack16(dfs[0], dfs[1]), b_pack16(dfs[2], dfs[3]));
      float gang4[4];
      b_unroll_c<0, 4>([&](auto ic) {
        constexpr int idx = decltype(ic)::value;
        constexpr int m = m0 + k4 + idx;
        constexpr int en = b_entry_of_c(m);
        constexpr int yi = b_yidx_c(m);
        cc[en] = fmaf(dfs[idx], dfs[idx], cc[en]);
        const float y = ylm(yi, g0.x, g0.y, g0.z);
        constexpr float par = (deg_of(en) & 1) ? -1.f : 1.f;
        ga[en] = fmaf(gas[idx], y, ga[en]);
        gr[en] = fmaf(gbs[idx] * par, y, gr[en]);
        gang4[idx] = fmaf(sf[NH + en], gas[idx], par * sf[3 * NH + en] * gbs[idx]);
      });
      *reinterpret_cast<float4*>(&S.GANG[row][m0 + k4]) = make_float4(gang4[0], gang4[1], gang4[2], gang4[3]);
    });
  } else if constexpr (MQ_B4 == 6) {
    // Split ev and gdev passes (16B-aligned float4 + float2 loads) to cut peak live regs!
    {
      float df_v[6];
      if constexpr ((m0 & 3) == 0) {
        const float4 ea0 = rvalid ? __ldg(reinterpret_cast<const float4*>(eva_p + 0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float2 ea1 = rvalid ? __ldg(reinterpret_cast<const float2*>(eva_p + 4)) : make_float2(0.f, 0.f);
        const float4 eb0 = rvalid ? __ldg(reinterpret_cast<const float4*>(evb_p + 0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float2 eb1 = rvalid ? __ldg(reinterpret_cast<const float2*>(evb_p + 4)) : make_float2(0.f, 0.f);
        df_v[0] = eb0.x - ea0.x; df_v[1] = eb0.y - ea0.y; df_v[2] = eb0.z - ea0.z;
        df_v[3] = eb0.w - ea0.w; df_v[4] = eb1.x - ea1.x; df_v[5] = eb1.y - ea1.y;
      } else {
        const float2 ea0 = rvalid ? __ldg(reinterpret_cast<const float2*>(eva_p + 0)) : make_float2(0.f, 0.f);
        const float4 ea1 = rvalid ? __ldg(reinterpret_cast<const float4*>(eva_p + 2)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float2 eb0 = rvalid ? __ldg(reinterpret_cast<const float2*>(evb_p + 0)) : make_float2(0.f, 0.f);
        const float4 eb1 = rvalid ? __ldg(reinterpret_cast<const float4*>(evb_p + 2)) : make_float4(0.f, 0.f, 0.f, 0.f);
        df_v[0] = eb0.x - ea0.x; df_v[1] = eb0.y - ea0.y; df_v[2] = eb1.x - ea1.x;
        df_v[3] = eb1.y - ea1.y; df_v[4] = eb1.z - ea1.z; df_v[5] = eb1.w - ea1.w;
      }
      b_unroll_c<0, 3>([&](auto vc) {
        constexpr int k2 = decltype(vc)::value * 2;
        *reinterpret_cast<uint32_t*>(&S.DF[row][m0 + k2]) = b_pack16(df_v[k2], df_v[k2 + 1]);
        b_unroll_c<0, 2>([&](auto ic) {
          constexpr int idx = decltype(ic)::value;
          constexpr int en = b_entry_of_c(m0 + k2 + idx);
          cc[en] = fmaf(df_v[k2 + idx], df_v[k2 + idx], cc[en]);
        });
      });
    }
    {
      float ga_v[6], gb_v[6];
      if constexpr ((m0 & 3) == 0) {
        const float4 ga0 = rvalid ? __ldg(reinterpret_cast<const float4*>(gda_p + 0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float2 ga1 = rvalid ? __ldg(reinterpret_cast<const float2*>(gda_p + 4)) : make_float2(0.f, 0.f);
        const float4 gb0 = rvalid ? __ldg(reinterpret_cast<const float4*>(gdb_p + 0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float2 gb1 = rvalid ? __ldg(reinterpret_cast<const float2*>(gdb_p + 4)) : make_float2(0.f, 0.f);
        ga_v[0] = ga0.x; ga_v[1] = ga0.y; ga_v[2] = ga0.z; ga_v[3] = ga0.w; ga_v[4] = ga1.x; ga_v[5] = ga1.y;
        gb_v[0] = gb0.x; gb_v[1] = gb0.y; gb_v[2] = gb0.z; gb_v[3] = gb0.w; gb_v[4] = gb1.x; gb_v[5] = gb1.y;
      } else {
        const float2 ga0 = rvalid ? __ldg(reinterpret_cast<const float2*>(gda_p + 0)) : make_float2(0.f, 0.f);
        const float4 ga1 = rvalid ? __ldg(reinterpret_cast<const float4*>(gda_p + 2)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float2 gb0 = rvalid ? __ldg(reinterpret_cast<const float2*>(gdb_p + 0)) : make_float2(0.f, 0.f);
        const float4 gb1 = rvalid ? __ldg(reinterpret_cast<const float4*>(gdb_p + 2)) : make_float4(0.f, 0.f, 0.f, 0.f);
        ga_v[0] = ga0.x; ga_v[1] = ga0.y; ga_v[2] = ga1.x; ga_v[3] = ga1.y; ga_v[4] = ga1.z; ga_v[5] = ga1.w;
        gb_v[0] = gb0.x; gb_v[1] = gb0.y; gb_v[2] = gb1.x; gb_v[3] = gb1.y; gb_v[4] = gb1.z; gb_v[5] = gb1.w;
      }
      b_unroll_c<0, 3>([&](auto vc) {
        constexpr int k2 = decltype(vc)::value * 2;
        float gang2[2];
        b_unroll_c<0, 2>([&](auto ic) {
          constexpr int idx = decltype(ic)::value;
          constexpr int m = m0 + k2 + idx;
          constexpr int en = b_entry_of_c(m);
          constexpr int yi = b_yidx_c(m);
          const float y = ylm(yi, g0.x, g0.y, g0.z);
          constexpr float par = (deg_of(en) & 1) ? -1.f : 1.f;
          ga[en] = fmaf(ga_v[k2 + idx], y, ga[en]);
          gr[en] = fmaf(gb_v[k2 + idx] * par, y, gr[en]);
          gang2[idx] = fmaf(sf[NH + en], ga_v[k2 + idx], par * sf[3 * NH + en] * gb_v[k2 + idx]);
        });
        *reinterpret_cast<float2*>(&S.GANG[row][m0 + k2]) = make_float2(gang2[0], gang2[1]);
      });
    }
  } else {
    b_unroll_c<0, MQ_B4 / 2>([&](auto vc) {
      constexpr int k2 = decltype(vc)::value * 2;
      const float2 ea = rvalid ? __ldg(reinterpret_cast<const float2*>(eva_p + k2)) : make_float2(0.f, 0.f);
      const float2 eb = rvalid ? __ldg(reinterpret_cast<const float2*>(evb_p + k2)) : make_float2(0.f, 0.f);
      const float2 ga2 = rvalid ? __ldg(reinterpret_cast<const float2*>(gda_p + k2)) : make_float2(0.f, 0.f);
      const float2 gb2 = rvalid ? __ldg(reinterpret_cast<const float2*>(gdb_p + k2)) : make_float2(0.f, 0.f);
      const float dfs[2] = {eb.x - ea.x, eb.y - ea.y};
      const float gas[2] = {ga2.x, ga2.y};
      const float gbs[2] = {gb2.x, gb2.y};
      *reinterpret_cast<uint32_t*>(&S.DF[row][m0 + k2]) = b_pack16(dfs[0], dfs[1]);
      float gang2[2];
      b_unroll_c<0, 2>([&](auto ic) {
        constexpr int idx = decltype(ic)::value;
        constexpr int m = m0 + k2 + idx;
        constexpr int en = b_entry_of_c(m);
        constexpr int yi = b_yidx_c(m);
        cc[en] = fmaf(dfs[idx], dfs[idx], cc[en]);
        const float y = ylm(yi, g0.x, g0.y, g0.z);
        constexpr float par = (deg_of(en) & 1) ? -1.f : 1.f;
        ga[en] = fmaf(gas[idx], y, ga[en]);
        gr[en] = fmaf(gbs[idx] * par, y, gr[en]);
        gang2[idx] = fmaf(sf[NH + en], gas[idx], par * sf[3 * NH + en] * gbs[idx]);
      });
      *reinterpret_cast<float2*>(&S.GANG[row][m0 + k2]) = make_float2(gang2[0], gang2[1]);
    });
  }
  const int base = (W * TP + row) * NH;
  b_unroll_c<0, NH>([&](auto dc) {
    constexpr int d = decltype(dc)::value;
    if constexpr ((mask >> d) & 1u) {
      scr_cc[base + d] = cc[d];
      scr_ga[base + d] = ga[d];
      scr_gr[base + d] = gr[d];
    } else {
      scr_cc[base + d] = 0.f;
      scr_ga[base + d] = 0.f;
      scr_gr[base + d] = 0.f;
    }
  });
}

__host__ __device__ constexpr int b_oct_slot(int W, int d) {
  int s = 0;
  for (int w = 0; w < W; ++w)
    if ((b_deg_mask(w * MC, MC) >> d) & 1u) ++s;
  return s;
}
__host__ __device__ constexpr int b_oct_cnt(int d) {
  int s = 0;
  for (int w = 0; w < 8; ++w)
    if ((b_deg_mask(w * MC, MC) >> d) & 1u) ++s;
  return s;
}
__host__ __device__ constexpr int b_oct_max_slots() {
  int mx = 0;
  for (int d = 0; d < NH; ++d) {
    int c = b_oct_cnt(d);
    if (c > mx) mx = c;
  }
  return mx;
}
static_assert(NPW == 4 || b_oct_max_slots() <= 4, "octant slot count fits in 4-slot scratch");

// Zero-divergence NPW=8 producer: each warp W=0..7 handles all 32 rows (row=lane) for octant W!
template <int W>
__device__ __forceinline__ void b4_prod_ev_octant(const B7Params& p, B7V4Stage& S, bool rvalid, int4 pi,
                                                  float4 g0, float* scr_cc, float* scr_ga, float* scr_gr,
                                                  int row) {
  constexpr int m0 = W * MC;
  constexpr uint32_t mask = b_deg_mask(m0, MC);
  float cc[NH], ga[NH], gr[NH];
#pragma unroll
  for (int d = 0; d < NH; ++d) { cc[d] = 0.f; ga[d] = 0.f; gr[d] = 0.f; }
  const float* sf = &S.sf[row][0][0];
  const float* eva_p = p.ev + (size_t)pi.x * M + m0;
  const float* evb_p = p.ev + (size_t)pi.y * M + m0;
  const float* gda_p = p.gdev + (size_t)pi.x * M + m0;
  const float* gdb_p = p.gdev + (size_t)pi.y * M + m0;
  if constexpr (MC == 6) {
    // Pass 1 (ev -> df -> S.DF + cc)
    {
      float df_v[6];
      if constexpr ((m0 & 3) == 0) {
        const float4 ea0 = rvalid ? __ldg(reinterpret_cast<const float4*>(eva_p + 0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float2 ea1 = rvalid ? __ldg(reinterpret_cast<const float2*>(eva_p + 4)) : make_float2(0.f, 0.f);
        const float4 eb0 = rvalid ? __ldg(reinterpret_cast<const float4*>(evb_p + 0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float2 eb1 = rvalid ? __ldg(reinterpret_cast<const float2*>(evb_p + 4)) : make_float2(0.f, 0.f);
        df_v[0] = eb0.x - ea0.x; df_v[1] = eb0.y - ea0.y; df_v[2] = eb0.z - ea0.z;
        df_v[3] = eb0.w - ea0.w; df_v[4] = eb1.x - ea1.x; df_v[5] = eb1.y - ea1.y;
      } else {
        const float2 ea0 = rvalid ? __ldg(reinterpret_cast<const float2*>(eva_p + 0)) : make_float2(0.f, 0.f);
        const float4 ea1 = rvalid ? __ldg(reinterpret_cast<const float4*>(eva_p + 2)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float2 eb0 = rvalid ? __ldg(reinterpret_cast<const float2*>(evb_p + 0)) : make_float2(0.f, 0.f);
        const float4 eb1 = rvalid ? __ldg(reinterpret_cast<const float4*>(evb_p + 2)) : make_float4(0.f, 0.f, 0.f, 0.f);
        df_v[0] = eb0.x - ea0.x; df_v[1] = eb0.y - ea0.y; df_v[2] = eb1.x - ea1.x;
        df_v[3] = eb1.y - ea1.y; df_v[4] = eb1.z - ea1.z; df_v[5] = eb1.w - ea1.w;
      }
      b_unroll_c<0, 3>([&](auto vc) {
        constexpr int k2 = decltype(vc)::value * 2;
        *reinterpret_cast<uint32_t*>(&S.DF[row][m0 + k2]) = b_pack16(df_v[k2], df_v[k2 + 1]);
        b_unroll_c<0, 2>([&](auto ic) {
          constexpr int idx = decltype(ic)::value;
          constexpr int en = b_entry_of_c(m0 + k2 + idx);
          cc[en] = fmaf(df_v[k2 + idx], df_v[k2 + idx], cc[en]);
        });
      });
    }
    // Pass 2 (gdev -> ga/gr + S.GANG; ev regs already dead!)
    {
      float ga_v[6], gb_v[6];
      if constexpr ((m0 & 3) == 0) {
        const float4 ga0 = rvalid ? __ldg(reinterpret_cast<const float4*>(gda_p + 0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float2 ga1 = rvalid ? __ldg(reinterpret_cast<const float2*>(gda_p + 4)) : make_float2(0.f, 0.f);
        const float4 gb0 = rvalid ? __ldg(reinterpret_cast<const float4*>(gdb_p + 0)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float2 gb1 = rvalid ? __ldg(reinterpret_cast<const float2*>(gdb_p + 4)) : make_float2(0.f, 0.f);
        ga_v[0] = ga0.x; ga_v[1] = ga0.y; ga_v[2] = ga0.z; ga_v[3] = ga0.w; ga_v[4] = ga1.x; ga_v[5] = ga1.y;
        gb_v[0] = gb0.x; gb_v[1] = gb0.y; gb_v[2] = gb0.z; gb_v[3] = gb0.w; gb_v[4] = gb1.x; gb_v[5] = gb1.y;
      } else {
        const float2 ga0 = rvalid ? __ldg(reinterpret_cast<const float2*>(gda_p + 0)) : make_float2(0.f, 0.f);
        const float4 ga1 = rvalid ? __ldg(reinterpret_cast<const float4*>(gda_p + 2)) : make_float4(0.f, 0.f, 0.f, 0.f);
        const float2 gb0 = rvalid ? __ldg(reinterpret_cast<const float2*>(gdb_p + 0)) : make_float2(0.f, 0.f);
        const float4 gb1 = rvalid ? __ldg(reinterpret_cast<const float4*>(gdb_p + 2)) : make_float4(0.f, 0.f, 0.f, 0.f);
        ga_v[0] = ga0.x; ga_v[1] = ga0.y; ga_v[2] = ga1.x; ga_v[3] = ga1.y; ga_v[4] = ga1.z; ga_v[5] = ga1.w;
        gb_v[0] = gb0.x; gb_v[1] = gb0.y; gb_v[2] = gb1.x; gb_v[3] = gb1.y; gb_v[4] = gb1.z; gb_v[5] = gb1.w;
      }
      b_unroll_c<0, 3>([&](auto vc) {
        constexpr int k2 = decltype(vc)::value * 2;
        float gang2[2];
        b_unroll_c<0, 2>([&](auto ic) {
          constexpr int idx = decltype(ic)::value;
          constexpr int m = m0 + k2 + idx;
          constexpr int en = b_entry_of_c(m);
          constexpr int yi = b_yidx_c(m);
          constexpr float par = (deg_of(en) & 1) ? -1.f : 1.f;
          const float y = ylm(yi, g0.x, g0.y, g0.z);
          ga[en] = fmaf(ga_v[k2 + idx], y, ga[en]);
          gr[en] = fmaf(gb_v[k2 + idx] * par, y, gr[en]);
          gang2[idx] = fmaf(sf[NH + en], ga_v[k2 + idx], par * sf[3 * NH + en] * gb_v[k2 + idx]);
        });
        *reinterpret_cast<float2*>(&S.GANG[row][m0 + k2]) = make_float2(gang2[0], gang2[1]);
      });
    }
  } else if constexpr (MC % 2 == 0) {
    b_unroll_c<0, MC / 2>([&](auto vc) {
      constexpr int k2 = decltype(vc)::value * 2;
      const float2 ea = rvalid ? __ldg(reinterpret_cast<const float2*>(eva_p + k2)) : make_float2(0.f, 0.f);
      const float2 eb = rvalid ? __ldg(reinterpret_cast<const float2*>(evb_p + k2)) : make_float2(0.f, 0.f);
      const float2 ga2 = rvalid ? __ldg(reinterpret_cast<const float2*>(gda_p + k2)) : make_float2(0.f, 0.f);
      const float2 gb2 = rvalid ? __ldg(reinterpret_cast<const float2*>(gdb_p + k2)) : make_float2(0.f, 0.f);
      const float dfs[2] = {eb.x - ea.x, eb.y - ea.y};
      const float gas[2] = {ga2.x, ga2.y};
      const float gbs[2] = {gb2.x, gb2.y};
      *reinterpret_cast<uint32_t*>(&S.DF[row][m0 + k2]) = b_pack16(dfs[0], dfs[1]);
      float gang2[2];
      b_unroll_c<0, 2>([&](auto ic) {
        constexpr int idx = decltype(ic)::value;
        constexpr int m = m0 + k2 + idx;
        constexpr int en = b_entry_of_c(m);
        constexpr int yi = b_yidx_c(m);
        constexpr float par = (deg_of(en) & 1) ? -1.f : 1.f;
        cc[en] = fmaf(dfs[idx], dfs[idx], cc[en]);
        const float y = ylm(yi, g0.x, g0.y, g0.z);
        ga[en] = fmaf(gas[idx], y, ga[en]);
        gr[en] = fmaf(gbs[idx] * par, y, gr[en]);
        gang2[idx] = fmaf(sf[NH + en], gas[idx], par * sf[3 * NH + en] * gbs[idx]);
      });
      *reinterpret_cast<float2*>(&S.GANG[row][m0 + k2]) = make_float2(gang2[0], gang2[1]);
    });
  } else {
    b_unroll_c<0, MC>([&](auto kc) {
      constexpr int m = m0 + decltype(kc)::value;
      constexpr int en = b_entry_of_c(m);
      constexpr int yi = b_yidx_c(m);
      constexpr float par = (deg_of(en) & 1) ? -1.f : 1.f;
      const float df = rvalid ? __ldg(p.ev + (size_t)pi.y * M + m) - __ldg(p.ev + (size_t)pi.x * M + m) : 0.f;
      const float gda = rvalid ? __ldg(p.gdev + (size_t)pi.x * M + m) : 0.f;
      const float gdb = rvalid ? __ldg(p.gdev + (size_t)pi.y * M + m) : 0.f;
      S.DF[row][m] = __float2half_rn(df);
      S.GANG[row][m] = fmaf(sf[NH + en], gda, par * sf[3 * NH + en] * gdb);
      cc[en] = fmaf(df, df, cc[en]);
      const float y = ylm(yi, g0.x, g0.y, g0.z);
      ga[en] = fmaf(gda, y, ga[en]);
      gr[en] = fmaf(gdb * par, y, gr[en]);
    });
  }
  b_unroll_c<0, NH>([&](auto dc) {
    constexpr int d = decltype(dc)::value;
    if constexpr ((mask >> d) & 1u) {
      constexpr int sl = b_oct_slot(W, d);
      const int idx = (sl * TP + row) * NH + d;
      scr_cc[idx] = cc[d];
      scr_ga[idx] = ga[d];
      scr_gr[idx] = gr[d];
    }
  });
}

// ZERO GLOBAL MEMORY READS in Epilogue Step 2! Reads S.DF & S.GANG straight from SMEM!
template <int P>
__device__ __forceinline__ void b4_epi_part_t(const B7Params& p, const B7V4Stage& S, B7V4Epi& E,
                                              int row, float& gx, float& gy, float& gzv) {
  gx = 0.f; gy = 0.f; gzv = 0.f;
  const int4 pi = S.pi[row];
  if (pi.z < 0) return;
  const float4 g0 = S.g0[row];
  constexpr int m0 = P * EPI_M;
  constexpr uint32_t mask = b_deg_mask(m0, EPI_M);
  float gcd[NH];
  b_unroll_c<0, NH>([&](auto dc) {
    constexpr int d = decltype(dc)::value;
    float s = 0.f;
    if constexpr ((mask >> d) & 1u) {
#pragma unroll
      for (int w = 0; w < NCW; ++w) s += E.GCD[w][row][d];
    }
    gcd[d] = s;
  });
  b_unroll_c<0, EPI_M>([&](auto kc) {
    constexpr int m = m0 + decltype(kc)::value;
    constexpr int en = b_entry_of_c(m);
    constexpr int yi = b_yidx_c(m);
    const float df = __half2float(S.DF[row][m]);
    const float sg = -2.f * gcd[en] * p.cdeg[en] * df * GEV_SCALE;
#if GFV16
    E.GFV_SM[row][m] = __float2half_rn(sg);
#else
    E.GFV_SM[row][m] = sg;
#endif
    float ax, ay, az;
    dylm(yi, g0.x, g0.y, g0.z, ax, ay, az);
    const float G = S.GANG[row][m];
    gx = fmaf(G, ax, gx); gy = fmaf(G, ay, gy); gzv = fmaf(G, az, gzv);
  });
}

__device__ __forceinline__ void b4_epi_part(int part, const B7Params& p, const B7V4Stage& S, B7V4Epi& E,
                                            int row, float& gx, float& gy, float& gzv) {
  if constexpr (EPI_PARTS == 16) {
    switch (part) {
      case 0:  b4_epi_part_t<0>(p, S, E, row, gx, gy, gzv); break;
      case 1:  b4_epi_part_t<1>(p, S, E, row, gx, gy, gzv); break;
      case 2:  b4_epi_part_t<2>(p, S, E, row, gx, gy, gzv); break;
      case 3:  b4_epi_part_t<3>(p, S, E, row, gx, gy, gzv); break;
      case 4:  b4_epi_part_t<4>(p, S, E, row, gx, gy, gzv); break;
      case 5:  b4_epi_part_t<5>(p, S, E, row, gx, gy, gzv); break;
      case 6:  b4_epi_part_t<6>(p, S, E, row, gx, gy, gzv); break;
      case 7:  b4_epi_part_t<7>(p, S, E, row, gx, gy, gzv); break;
      case 8:  b4_epi_part_t<8>(p, S, E, row, gx, gy, gzv); break;
      case 9:  b4_epi_part_t<9>(p, S, E, row, gx, gy, gzv); break;
      case 10: b4_epi_part_t<10>(p, S, E, row, gx, gy, gzv); break;
      case 11: b4_epi_part_t<11>(p, S, E, row, gx, gy, gzv); break;
      case 12: b4_epi_part_t<12>(p, S, E, row, gx, gy, gzv); break;
      case 13: b4_epi_part_t<13>(p, S, E, row, gx, gy, gzv); break;
      case 14: b4_epi_part_t<14>(p, S, E, row, gx, gy, gzv); break;
      default: b4_epi_part_t<15>(p, S, E, row, gx, gy, gzv); break;
    }
  } else {
    switch (part) {
      case 0: b4_epi_part_t<0>(p, S, E, row, gx, gy, gzv); break;
      case 1: b4_epi_part_t<1>(p, S, E, row, gx, gy, gzv); break;
      case 2: b4_epi_part_t<2>(p, S, E, row, gx, gy, gzv); break;
      case 3: b4_epi_part_t<3>(p, S, E, row, gx, gy, gzv); break;
      case 4: b4_epi_part_t<4>(p, S, E, row, gx, gy, gzv); break;
      case 5: b4_epi_part_t<5>(p, S, E, row, gx, gy, gzv); break;
      case 6: b4_epi_part_t<6>(p, S, E, row, gx, gy, gzv); break;
      default: b4_epi_part_t<7>(p, S, E, row, gx, gy, gzv); break;
    }
  }
}

__device__ __forceinline__ void b4_epilogue(const B7Params& p, const B7V4Stage& S, B7V4Epi& E,
                                            int t, int P_tot, int cw, int lane,
                                            bool release_stage, int release_bar) {
  const int ctid = cw * 32 + lane;
  const int n_valid = min(TP, P_tot - t * TP);
  const int total_heads = max(0, n_valid) * NH;
  for (int v = ctid; v < total_heads; v += NCW * 32) {
    const int row = v / NH, h = v % NH;
    const int pq = t * TP + row;
    const float* sp = &E.SCP[row][h][0];
    sc_t* dst = p.SC_pair + ((size_t)pq * NH + h) * 8;
#if SC16
    const __half2 h0 = __floats2half2_rn(sp[0] * SC_SCALE, sp[1] * SC_SCALE);
    const __half2 h1 = __floats2half2_rn(sp[2] * SC_SCALE, sp[3] * SC_SCALE);
    const __half2 h2 = __floats2half2_rn(sp[4] * SC_SCALE, sp[5] * SC_SCALE);
    __stcs(reinterpret_cast<uint4*>(dst),
           make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                      *reinterpret_cast<const uint32_t*>(&h2), 0u));
#else
    __stcs(reinterpret_cast<float4*>(dst), make_float4(sp[0], sp[1], sp[2], sp[3]));
    __stcs(reinterpret_cast<float4*>(dst + 4), make_float4(sp[4], sp[5], 0.f, 0.f));
#endif
  }

  float gx0 = 0.f, gy0 = 0.f, gz0 = 0.f;
  if (cw < EPI_PARTS) b4_epi_part(cw, p, S, E, lane, gx0, gy0, gz0);

  float* ang_buf = &E.SCP[0][0][0];
  bar_sync(6, NCW * 32);
  if (cw < EPI_PARTS) {
    ang_buf[(cw * TP + lane) * 3 + 0] = gx0;
    ang_buf[(cw * TP + lane) * 3 + 1] = gy0;
    ang_buf[(cw * TP + lane) * 3 + 2] = gz0;
  }
  bar_sync(6, NCW * 32);

  if (cw == 0) {
    const int row = lane;
    const int4 pi = S.pi[row];
    if (pi.z >= 0) {
      float grr = 0.f, gce = 0.f;
#pragma unroll
      for (int w = 0; w < NCW; ++w) { grr += E.GRR[row][w]; gce += E.GCE[row][w]; }
      float gx = 0.f, gy = 0.f, gzv = 0.f;
#pragma unroll
      for (int pt = 0; pt < EPI_PARTS; ++pt) {
        gx  += ang_buf[(pt * TP + row) * 3 + 0];
        gy  += ang_buf[(pt * TP + row) * 3 + 1];
        gzv += ang_buf[(pt * TP + row) * 3 + 2];
      }
      const float4 g0 = S.g0[row], g1 = S.g1[row];
      const float rr = g0.w, ux = g0.x, uy = g0.y, uz = g0.z;
      const float fr = fmaf(grr, g1.z, gce * g1.y);
      const float proj = fmaf(gx, ux, fmaf(gy, uy, gzv * uz));
      const float inv_r = __fdividef(1.f, rr);
      const float fx = fmaf(gx - proj * ux, inv_r, fr * ux);
      const float fy = fmaf(gy - proj * uy, inv_r, fr * uy);
      const float fz = fmaf(gzv - proj * uz, inv_r, fr * uz);
      const float wx = fx * rr * ux, wy = fy * rr * uy, wz = fz * rr * uz;
#if GFV16
      E.GFV_SM[row][M + 0] = __float2half_rn(fx); E.GFV_SM[row][M + 1] = __float2half_rn(fy);
      E.GFV_SM[row][M + 2] = __float2half_rn(fz); E.GFV_SM[row][M + 3] = __float2half_rn(wx);
      E.GFV_SM[row][M + 4] = __float2half_rn(wy); E.GFV_SM[row][M + 5] = __float2half_rn(wz);
#else
      E.GFV_SM[row][M + 0] = fx; E.GFV_SM[row][M + 1] = fy; E.GFV_SM[row][M + 2] = fz;
      E.GFV_SM[row][M + 3] = wx; E.GFV_SM[row][M + 4] = wy; E.GFV_SM[row][M + 5] = wz;
#endif
    }
  }

  bar_sync(6, NCW * 32);
  if (release_stage) bar_arrive(release_bar, NTH);
  constexpr int VEC_ELEMS = 16 / (int)sizeof(gfv_t);
  constexpr int VECS_PER_ROW = GFVS / VEC_ELEMS;
  const int total_vecs = max(0, n_valid) * VECS_PER_ROW;
  uint4* dst_u4 = reinterpret_cast<uint4*>(p.GFV_pair + (size_t)(t * TP) * GFVS);
  for (int v = ctid; v < total_vecs; v += NCW * 32) {
    const int row = v / VECS_PER_ROW, col = v % VECS_PER_ROW;
    const uint4* row_src = reinterpret_cast<const uint4*>(&E.GFV_SM[row][0]);
    __stcs(dst_u4 + v, row_src[col]);
  }
}

__global__ void __launch_bounds__(NTH, CTAS) bwd7_v4(B7Params p) {
  extern __shared__ uint8_t sm_raw[];
  sm_t* B = reinterpret_cast<sm_t*>(sm_raw);
  B7V4Stage* st = reinterpret_cast<B7V4Stage*>(sm_raw + B4_W_BYTES);
  B7V4Epi* Es = reinterpret_cast<B7V4Epi*>(st + NST);
  __shared__ B7V4StaticSmem sw;
  auto& WA = sw.WA;
  auto& WA_sm = sw.WA_sm;

  const int P = min(p.off[p.n], p.pmax);
  const int tiles = (P + TP - 1) / TP;
  if (tile_of(0) >= tiles) return;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  for (int i = tid; i < NCH_B * KD * FC; i += NTH) {
    const int cl = i / (KD * FC);
    const int rem = i % (KD * FC), k = rem / FC, col = rem % FC;
    const float v = k < SH ? (cl ? p.wb2 : p.wb1)[k * F + col]
                           : (cl ? p.vr2 : p.vr1)[(k - SH) * F + col];
    B[(cl * FC + col) * KD_STR + k] = b_to_sm(v);
  }
  for (int i = tid; i < 2 * 8 * SH; i += NTH) {
    const int ch = i / (8 * SH), d = (i / SH) % 8, k = i % SH;
    WA_sm[ch][d][k] = b_to_sm(d < NH ? (ch ? p.wa2 : p.wa1)[d * SH + k] : 0.f);
  }
  for (int i = tid; i < 2 * (NH + 1) * SH; i += NTH) {
    const int ch = i / ((NH + 1) * SH), r = (i / SH) % (NH + 1), k = i % SH;
    WA[ch][r][k] = r < NH ? (ch ? p.wa2 : p.wa1)[r * SH + k] : (ch ? p.ba2 : p.ba1)[k];
  }
  __syncthreads();

  const float inv_nc = p.scal[0], spacing = p.scal[1], n_int = p.scal[2];
  const float inv_spacing = 1.f / spacing;

  if (warp < NPW) {
    const int pp = tid >> 3, sub = tid & 7;
    const int ch = (sub >> 2) & 1;
    const int qt = sub & 3;
    constexpr int NQ = 4;
    constexpr int HU = SH / NQ, RC = R / NQ;
    const float* uv = ch ? p.u2v : p.u1v;
    const float* ud = ch ? p.u2d : p.u1d;

    for (int i = 0, t = tile_of(0); t < tiles; ++i, t = tile_of(i)) {
      const int s = i % NST;
      if (i >= NST) bar_sync(1 + NST + s, NTH);
      B7V4Stage& S = st[s];

      // Prefetch S_pair FIRST so b4_prod_ev can compute GANG in a SINGLE pass over gdev!
      constexpr int SF_F4 = TP * 2 * (2 * NH / 4);
      const float4* sp_tile = reinterpret_cast<const float4*>(p.S_pair + (size_t)(t * TP) * (4 * NH));
      float4* sf_dst = reinterpret_cast<float4*>(&S.sf[0][0][0]);
      const int valid_f4 = max(0, min(TP, P - t * TP)) * 2 * (2 * NH / 4);
      for (int v = tid; v < SF_F4; v += NPW * 32) {
        sf_dst[v] = (v < valid_f4) ? __ldcs(sp_tile + v) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
      bar_sync(7, NPW * 32);

      float* scr_base = reinterpret_cast<float*>(&S.DU[0][0][0]);
      float* scr_cc = scr_base;
      float* scr_ga = scr_base + 4 * TP * NH;
      float* scr_gr = reinterpret_cast<float*>(&S.DZ[0][0][0]);
      if constexpr (sizeof(B7V4Stage::DU) < (size_t)2 * 4 * TP * NH * sizeof(float)) {
        scr_ga = reinterpret_cast<float*>(&S.DZ[0][0][0]);
        scr_gr = scr_ga + 4 * TP * NH;
      }

      const int q_l = t * TP + lane;
      const bool rvalid = (q_l < P);
      const int4 pi_l = rvalid ? p.PI[q_l] : make_int4(0, 0, -1, -1);
      const float4 g0_l = rvalid ? p.PG[2 * q_l] : make_float4(1.f, 0.f, 0.f, 1.f);
      if (warp == 0) {
        S.pi[lane] = pi_l;
        S.g0[lane] = g0_l;
        S.g1[lane] = rvalid ? p.PG[2 * q_l + 1] : make_float4(0.f, 0.f, 1.f, 0.f);
      }
      if constexpr (NPW == 4) {
        switch (warp) {
          case 0: b4_prod_ev_quarter<0>(p, S, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, lane); break;
          case 1: b4_prod_ev_quarter<1>(p, S, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, lane); break;
          case 2: b4_prod_ev_quarter<2>(p, S, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, lane); break;
          default: b4_prod_ev_quarter<3>(p, S, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, lane); break;
        }
      } else {
        switch (warp) {
          case 0: b4_prod_ev_octant<0>(p, S, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, lane); break;
          case 1: b4_prod_ev_octant<1>(p, S, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, lane); break;
          case 2: b4_prod_ev_octant<2>(p, S, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, lane); break;
          case 3: b4_prod_ev_octant<3>(p, S, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, lane); break;
          case 4: b4_prod_ev_octant<4>(p, S, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, lane); break;
          case 5: b4_prod_ev_octant<5>(p, S, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, lane); break;
          case 6: b4_prod_ev_octant<6>(p, S, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, lane); break;
          default: b4_prod_ev_octant<7>(p, S, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, lane); break;
        }
      }
      bar_sync(7, NPW * 32);

      float cc_rd[RD_P][NH];
#pragma unroll
      for (int rd = 0; rd < RD_P; ++rd) {
        const int row = rd * PROD_PPR + pp;
        if constexpr (NPW == 8) {
          b_unroll_c<0, NH>([&](auto dc) {
            constexpr int d = decltype(dc)::value;
            constexpr int cnt = b_oct_cnt(d);
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < cnt; ++w) sum += scr_cc[(w * TP + row) * NH + d];
            cc_rd[rd][d] = sum * p.cdeg[d];
          });
        } else {
#pragma unroll
          for (int d = 0; d < NH; ++d) {
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < 4; ++w) sum += scr_cc[(w * TP + row) * NH + d];
            cc_rd[rd][d] = sum * p.cdeg[d];
          }
        }
      }
      if constexpr (NPW == 8) {
        if (warp < 4) {
          b_unroll_c<0, NH>([&](auto dc) {
            constexpr int d = decltype(dc)::value;
            if ((d >> 1) == warp) {
              constexpr int cnt = b_oct_cnt(d);
              float sum = 0.f;
#pragma unroll
              for (int w = 0; w < cnt; ++w) sum += scr_ga[(w * TP + lane) * NH + d];
              S.ga2[lane][d] = sum;
            }
          });
        } else {
          b_unroll_c<0, NH>([&](auto dc) {
            constexpr int d = decltype(dc)::value;
            if ((d >> 1) == (warp - 4)) {
              constexpr int cnt = b_oct_cnt(d);
              float sum = 0.f;
#pragma unroll
              for (int w = 0; w < cnt; ++w) sum += scr_gr[(w * TP + lane) * NH + d];
              S.gar2[lane][d] = sum;
            }
          });
        }
      } else if (warp == 0) {
#pragma unroll
        for (int d = 0; d < NH; ++d) {
          float sum = 0.f;
#pragma unroll
          for (int w = 0; w < 4; ++w) sum += scr_ga[(w * TP + lane) * NH + d];
          S.ga2[lane][d] = sum;
        }
      } else if (warp == 1) {
#pragma unroll
        for (int d = 0; d < NH; ++d) {
          float sum = 0.f;
#pragma unroll
          for (int w = 0; w < 4; ++w) sum += scr_gr[(w * TP + lane) * NH + d];
          S.gar2[lane][d] = sum;
        }
      }
      bar_sync(7, NPW * 32);

#pragma unroll 1
      for (int rd = 0; rd < RD_P; ++rd) {
        const int row = rd * PROD_PPR + pp;
        const int4 pi = S.pi[row];
        const bool valid = pi.z >= 0;
#if QKV16
        {
          constexpr int FPT = FC / 8, TPH = 32 / FPT;
          const int head = sub / TPH, sub_h = sub % TPH;
          float da = 0.f, db = 0.f;
          if (valid) {
            const qkv_t* gxa = p.gdx + (size_t)pi.x * F + head * 32 + sub_h * 8;
            const qkv_t* gxb = p.gdx + (size_t)pi.y * F + head * 32 + sub_h * 8;
            const qkv_t* va = p.v1 + (size_t)pi.x * F + head * 32 + sub_h * 8;
            const qkv_t* vb = p.v1 + (size_t)pi.y * F + head * 32 + sub_h * 8;
            constexpr int NJ = FPT / 8;
            auto dot8 = [](uint4 a, uint4 b, float& acc) {
              const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&a.x));
              const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&b.x));
              const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&a.y));
              const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&b.y));
              const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&a.z));
              const float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&b.z));
              const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&a.w));
              const float2 b3 = __half22float2(*reinterpret_cast<const __half2*>(&b.w));
              acc = fmaf(a0.x, b0.x, fmaf(a0.y, b0.y, fmaf(a1.x, b1.x, fmaf(a1.y, b1.y, acc))));
              acc = fmaf(a2.x, b2.x, fmaf(a2.y, b2.y, fmaf(a3.x, b3.x, fmaf(a3.y, b3.y, acc))));
            };
#pragma unroll
            for (int j0 = 0; j0 < NJ; j0 += 2) {
              const int o0 = j0 * (TPH * 8), o1 = (j0 + 1) * (TPH * 8);
              const uint4 ga0 = __ldg(reinterpret_cast<const uint4*>(gxa + o0));
              const uint4 vb0 = __ldg(reinterpret_cast<const uint4*>(vb  + o0));
              const uint4 gb0 = __ldg(reinterpret_cast<const uint4*>(gxb + o0));
              const uint4 va0 = __ldg(reinterpret_cast<const uint4*>(va  + o0));
              const uint4 ga1 = __ldg(reinterpret_cast<const uint4*>(gxa + o1));
              const uint4 vb1 = __ldg(reinterpret_cast<const uint4*>(vb  + o1));
              const uint4 gb1 = __ldg(reinterpret_cast<const uint4*>(gxb + o1));
              const uint4 va1 = __ldg(reinterpret_cast<const uint4*>(va  + o1));
              dot8(ga0, vb0, da); dot8(gb0, va0, db);
              dot8(ga1, vb1, da); dot8(gb1, va1, db);
            }
          }
          if constexpr (TPH == 2) {
            da += __shfl_xor_sync(0xffffffff, da, 1);
            db += __shfl_xor_sync(0xffffffff, db, 1);
          }
          if (sub_h == 0) { S.ga1[row][head] = da; S.gar1[row][head] = db; }
        }
#else
        // Coalesced 8-lane/head FP32 dot product: sub=0..7 loads 1 contiguous 128B cache line per head!
        {
          const float* gxa_r = p.gdx + (size_t)pi.x * F + sub * 4;
          const float* gxb_r = p.gdx + (size_t)pi.y * F + sub * 4;
          const float* va_r  = p.v1  + (size_t)pi.x * F + sub * 4;
          const float* vb_r  = p.v1  + (size_t)pi.y * F + sub * 4;
#pragma unroll 1
          for (int head = 0; head < HC; ++head) {
            float da = 0.f, db = 0.f;
            if (valid) {
              const int off = head * 32;
              const float4 ga_ = __ldg(reinterpret_cast<const float4*>(gxa_r + off));
              const float4 vb_ = __ldg(reinterpret_cast<const float4*>(vb_r  + off));
              const float4 gb_ = __ldg(reinterpret_cast<const float4*>(gxb_r + off));
              const float4 va_ = __ldg(reinterpret_cast<const float4*>(va_r  + off));
              da = fmaf(ga_.x, vb_.x, fmaf(ga_.y, vb_.y, fmaf(ga_.z, vb_.z, ga_.w * vb_.w)));
              db = fmaf(gb_.x, va_.x, fmaf(gb_.y, va_.y, fmaf(gb_.z, va_.z, gb_.w * va_.w)));
            }
            da += __shfl_xor_sync(0xffffffff, da, 1);
            da += __shfl_xor_sync(0xffffffff, da, 2);
            da += __shfl_xor_sync(0xffffffff, da, 4);
            db += __shfl_xor_sync(0xffffffff, db, 1);
            db += __shfl_xor_sync(0xffffffff, db, 2);
            db += __shfl_xor_sync(0xffffffff, db, 4);
            if (sub == 0) { S.ga1[row][head] = da; S.gar1[row][head] = db; }
          }
        }
#endif
        // Run WA@cc + __expf BEFORE radial table loads so 32 Hermite float4 regs don't overlap!
#pragma unroll
        for (int j = 0; j < HU; ++j) {
          const int k = j * NQ + qt;
          float zz = WA[ch][NH][k];
#pragma unroll
          for (int d = 0; d < NH; ++d) zz = fmaf(cc_rd[rd][d], WA[ch][d][k], zz);
          const float sg = __fdividef(1.f, 1.f + __expf(-zz));
          S.DZ[ch][row][k] = b_to_sm(sg * (1.f + zz * (1.f - sg)));
        }
        const float tc = S.g1[row].w;
        const float fi = fminf(fmaxf(floorf(tc), 0.f), n_int - 1.f);
        const size_t base0 = (size_t)fi * R, base1 = base0 + R;
        const float uu = tc - fi, u2 = uu * uu;
        const float c_0 = (6.f * u2 - 6.f * uu) * inv_spacing;
        const float c_1 = 3.f * u2 - 4.f * uu + 1.f, c_2 = 3.f * u2 - 2.f * uu;
#pragma unroll
        for (int j = 0; j < RC / 4; ++j) {
          const int off_c = j * (NQ * 4) + qt * 4;
          const float4 f0 = __ldg(reinterpret_cast<const float4*>(uv + base0 + off_c));
          const float4 f1 = __ldg(reinterpret_cast<const float4*>(uv + base1 + off_c));
          const float4 d0 = __ldg(reinterpret_cast<const float4*>(ud + base0 + off_c));
          const float4 d1 = __ldg(reinterpret_cast<const float4*>(ud + base1 + off_c));
          float4 out;
          out.x = fmaf(c_0, f0.x - f1.x, fmaf(c_1, d0.x, c_2 * d1.x));
          out.y = fmaf(c_0, f0.y - f1.y, fmaf(c_1, d0.y, c_2 * d1.y));
          out.z = fmaf(c_0, f0.z - f1.z, fmaf(c_1, d0.z, c_2 * d1.z));
          out.w = fmaf(c_0, f0.w - f1.w, fmaf(c_1, d0.w, c_2 * d1.w));
          *reinterpret_cast<float4*>(&S.DU[ch][row][off_c]) = out;
        }
      }
      bar_arrive(1 + s, NTH);
    }
  } else {
    const int cw = warp - NPW;
    const int ch = cw / HC;
    const int h = cw % HC;
    const int g = lane >> 2, tig = lane & 3;
    const sm_t* Bc = B + ch * FC * KD_STR;
    const qkv_t* qk_base = (ch ? p.qk2 : p.qk1) + h * 64;

    for (int i = 0, t = tile_of(0); t < tiles; ++i, t = tile_of(i)) {
      const int s = i % NST;
      bar_sync(1 + s, NTH);
      const B7V4Stage& S = st[s];
      B7V4Epi& E = Es[0];

      uint32_t vld_mask = 0u;
      float gs_m[MT][2], gr_m[MT][2];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int r0 = mt * 16 + g, r1 = r0 + 8;
        const int4 pi0 = S.pi[r0], pi1 = S.pi[r1];
        const bool v0 = (pi0.z >= 0), v1 = (pi1.z >= 0);
        if (v0) vld_mask |= (1u << (mt * 2 + 0));
        if (v1) vld_mask |= (1u << (mt * 2 + 1));
        const float ce0 = S.g1[r0].x, ce1 = S.g1[r1].x;
        float s0 = 0.f, s1 = 0.f, sr0 = 0.f, sr1 = 0.f;
        if (v0 && ce0 != 0.f) {
          const float r = __fdividef(1.f, ce0 * inv_nc);
          s0 = S.sf[r0][0][ch * NH + h] * r; sr0 = S.sf[r0][1][ch * NH + h] * r;
        }
        if (v1 && ce1 != 0.f) {
          const float r = __fdividef(1.f, ce1 * inv_nc);
          s1 = S.sf[r1][0][ch * NH + h] * r; sr1 = S.sf[r1][1][ch * NH + h] * r;
        }
        const float ga0 = (ch == 1) ? S.ga2[r0][h] : S.ga1[r0][h];
        const float ga1 = (ch == 1) ? S.ga2[r1][h] : S.ga1[r1][h];
        const float gb0 = (ch == 1) ? S.gar2[r0][h] : S.gar1[r0][h];
        const float gb1 = (ch == 1) ? S.gar2[r1][h] : S.gar1[r1][h];
        gs_m[mt][0] = ga0 * ce0 * inv_nc; gs_m[mt][1] = ga1 * ce1 * inv_nc;
        gr_m[mt][0] = gb0 * ce0 * inv_nc; gr_m[mt][1] = gb1 * ce1 * inv_nc;
        if (tig == 0) {
#pragma unroll
          for (int rw = 0; rw < 2; ++rw) {
            const bool vld = rw ? v1 : v0;
            const int row = rw ? r1 : r0;
            const float gs = gs_m[mt][rw], gr = gr_m[mt][rw], ce = rw ? ce1 : ce0;
            const float sv = rw ? s1 : s0, svr = rw ? sr1 : sr0, ga = rw ? ga1 : ga0, gb = rw ? gb1 : gb0;
            if (vld) {
              float* P_ = &E.SCP[row][h][0];
              if (ch == 0) {
                P_[0] = gs; P_[1] = gr;
                P_[2] = ce * svr * inv_nc; P_[3] = ce * sv * inv_nc;
              } else {
                P_[4] = gs; P_[5] = gr;
              }
            }
            E.GCE[row][cw] = vld ? (ga * sv + gb * svr) * inv_nc : 0.f;
          }
        }
      }

      uint32_t ga_pk[MT][2][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int r0 = mt * 16 + g, r1 = r0 + 8;
        const int4 pi0 = S.pi[r0], pi1 = S.pi[r1];
        const float gs0 = gs_m[mt][0], gr0 = gr_m[mt][0];
        const float gs1 = gs_m[mt][1], gr1 = gr_m[mt][1];
#if QKV16
        uint32_t ae[4], ao[4], be[4], bo[4];
        b_load_qk_pair_f16(qk_base + (size_t)pi0.x * (2 * F),
                           qk_base + (size_t)pi0.y * (2 * F), tig, ae, ao, be, bo);
#pragma unroll
        for (int ntl = 0; ntl < 4; ++ntl) {
          const float2 fae = __half22float2(*reinterpret_cast<const __half2*>(&ae[ntl]));
          const float2 fao = __half22float2(*reinterpret_cast<const __half2*>(&ao[ntl]));
          const float2 fbe = __half22float2(*reinterpret_cast<const __half2*>(&be[ntl]));
          const float2 fbo = __half22float2(*reinterpret_cast<const __half2*>(&bo[ntl]));
          const float gw00 = fmaf(gs0, fae.x * fbe.y, gr0 * fbe.x * fae.y);
          const float gw01 = fmaf(gs0, fao.x * fbo.y, gr0 * fbo.x * fao.y);
          ga_pk[mt][ntl >> 1][(ntl & 1) * 2 + 0] = b_pack16(gw00 * GWR_SCALE, gw01 * GWR_SCALE);
        }
        if (__all_sync(0xffffffff, pi1.x == pi0.x)) {
          b_load_qk_head_f16(qk_base + (size_t)pi1.y * (2 * F), tig, be, bo);
        } else {
          b_load_qk_pair_f16(qk_base + (size_t)pi1.x * (2 * F),
                             qk_base + (size_t)pi1.y * (2 * F), tig, ae, ao, be, bo);
        }
#pragma unroll
        for (int ntl = 0; ntl < 4; ++ntl) {
          const float2 fae = __half22float2(*reinterpret_cast<const __half2*>(&ae[ntl]));
          const float2 fao = __half22float2(*reinterpret_cast<const __half2*>(&ao[ntl]));
          const float2 fbe = __half22float2(*reinterpret_cast<const __half2*>(&be[ntl]));
          const float2 fbo = __half22float2(*reinterpret_cast<const __half2*>(&bo[ntl]));
          const float gw10 = fmaf(gs1, fae.x * fbe.y, gr1 * fbe.x * fae.y);
          const float gw11 = fmaf(gs1, fao.x * fbo.y, gr1 * fbo.x * fao.y);
          ga_pk[mt][ntl >> 1][(ntl & 1) * 2 + 1] = b_pack16(gw10 * GWR_SCALE, gw11 * GWR_SCALE);
        }
#else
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
            const float gw00 = fmaf(gs0, fa0.x * fb0.y, gr0 * fb0.x * fa0.y);
            const float gw01 = fmaf(gs0, fa0.z * fb0.w, gr0 * fb0.z * fa0.w);
            ga_pk[mt][ntl >> 1][(ntl & 1) * 2 + 0] = b_pack16(gw00 * GWR_SCALE, gw01 * GWR_SCALE);
            const float gw10 = fmaf(gs1, fa0.x * fb1.y, gr1 * fb1.x * fa0.y);
            const float gw11 = fmaf(gs1, fa0.z * fb1.w, gr1 * fb1.z * fa0.w);
            ga_pk[mt][ntl >> 1][(ntl & 1) * 2 + 1] = b_pack16(gw10 * GWR_SCALE, gw11 * GWR_SCALE);
          }
        } else {
          const float* qa1_p = qk_base + (size_t)pi1.x * (2 * F) + 4 * tig;
#pragma unroll
          for (int ntl = 0; ntl < 4; ++ntl) {
            const int off_f = ntl * 16;
            const float4 fa0 = __ldg(reinterpret_cast<const float4*>(qa0_p + off_f));
            const float4 fb0 = __ldg(reinterpret_cast<const float4*>(qb0_p + off_f));
            const float gw00 = fmaf(gs0, fa0.x * fb0.y, gr0 * fb0.x * fa0.y);
            const float gw01 = fmaf(gs0, fa0.z * fb0.w, gr0 * fb0.z * fa0.w);
            ga_pk[mt][ntl >> 1][(ntl & 1) * 2 + 0] = b_pack16(gw00 * GWR_SCALE, gw01 * GWR_SCALE);
          }
#pragma unroll
          for (int ntl = 0; ntl < 4; ++ntl) {
            const int off_f = ntl * 16;
            const float4 fa1 = __ldg(reinterpret_cast<const float4*>(qa1_p + off_f));
            const float4 fb1 = __ldg(reinterpret_cast<const float4*>(qb1_p + off_f));
            const float gw10 = fmaf(gs1, fa1.x * fb1.y, gr1 * fb1.x * fa1.y);
            const float gw11 = fmaf(gs1, fa1.z * fb1.w, gr1 * fb1.z * fa1.w);
            ga_pk[mt][ntl >> 1][(ntl & 1) * 2 + 1] = b_pack16(gw10 * GWR_SCALE, gw11 * GWR_SCALE);
          }
        }
#endif
      }

      float gc_acc[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int j = 0; j < 4; ++j) gc_acc[mt][j] = 0.f;
#pragma unroll 1
      for (int nh0 = 0; nh0 < SH; nh0 += 16) {
        float gz[MT][2][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int j = 0; j < 4; ++j) gz[mt][nt][j] = 0.f;
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
          uint32_t bfrag[2][2];
          b_ldm_b2_16_trans(bfrag, Bc + (h * 32 + kt * 16) * KD_STR + nh0, KD_STR, lane);
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            b_mma16(gz[mt][0], ga_pk[mt][kt], bfrag[0][0], bfrag[0][1]);
            b_mma16(gz[mt][1], ga_pk[mt][kt], bfrag[1][0], bfrag[1][1]);
          }
        }
        uint32_t wb0, wb1;
        b_ldm_b1_16(wb0, wb1, &WA_sm[ch][0][nh0], SH + 8, lane);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int r0 = mt * 16 + g, r1 = r0 + 8;
          const int k0 = nh0 + 2 * tig, k1 = nh0 + 8 + 2 * tig;
          uint32_t va[4];
          {
            const float2 z00 = __half22float2(*reinterpret_cast<const __half2*>(&S.DZ[ch][r0][k0]));
            const float2 z10 = __half22float2(*reinterpret_cast<const __half2*>(&S.DZ[ch][r1][k0]));
            va[0] = b_pack16(gz[mt][0][0] * z00.x, gz[mt][0][1] * z00.y);
            va[1] = b_pack16(gz[mt][0][2] * z10.x, gz[mt][0][3] * z10.y);
          }
          {
            const float2 z01 = __half22float2(*reinterpret_cast<const __half2*>(&S.DZ[ch][r0][k1]));
            const float2 z11 = __half22float2(*reinterpret_cast<const __half2*>(&S.DZ[ch][r1][k1]));
            va[2] = b_pack16(gz[mt][1][0] * z01.x, gz[mt][1][1] * z01.y);
            va[3] = b_pack16(gz[mt][1][2] * z11.x, gz[mt][1][3] * z11.y);
          }
          b_mma16(gc_acc[mt], va, wb0, wb1);
        }
      }
      // Emit E.GCD immediately so gc_acc (8 regs) is dead before the r_off loop!
      if (2 * tig < NH) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int r0 = mt * 16 + g, r1 = r0 + 8;
          *reinterpret_cast<float2*>(&E.GCD[cw][r0][2 * tig]) =
              make_float2(gc_acc[mt][0] * INV_GWR_SCALE, gc_acc[mt][1] * INV_GWR_SCALE);
          *reinterpret_cast<float2*>(&E.GCD[cw][r1][2 * tig]) =
              make_float2(gc_acc[mt][2] * INV_GWR_SCALE, gc_acc[mt][3] * INV_GWR_SCALE);
        }
      }

      float grr[MT][2];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) { grr[mt][0] = 0.f; grr[mt][1] = 0.f; }
#pragma unroll 1
      for (int r_off = 0; r_off < R; r_off += 16) {
        float gu[MT][2][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int j = 0; j < 4; ++j) gu[mt][nt][j] = 0.f;
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
          uint32_t bfrag[2][2];
          b_ldm_b2_16_trans(bfrag, Bc + (h * 32 + kt * 16) * KD_STR + SH + r_off, KD_STR, lane);
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            b_mma16(gu[mt][0], ga_pk[mt][kt], bfrag[0][0], bfrag[0][1]);
            b_mma16(gu[mt][1], ga_pk[mt][kt], bfrag[1][0], bfrag[1][1]);
          }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int r0 = mt * 16 + g, r1 = r0 + 8;
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
            const int rc_i = r_off + nt * 8 + 2 * tig;
            const float2 du0 = *reinterpret_cast<const float2*>(&S.DU[ch][r0][rc_i]);
            const float2 du1 = *reinterpret_cast<const float2*>(&S.DU[ch][r1][rc_i]);
            grr[mt][0] = fmaf(gu[mt][nt][0], du0.x, fmaf(gu[mt][nt][1], du0.y, grr[mt][0]));
            grr[mt][1] = fmaf(gu[mt][nt][2], du1.x, fmaf(gu[mt][nt][3], du1.y, grr[mt][1]));
          }
        }
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int r0 = mt * 16 + g, r1 = r0 + 8;
        grr[mt][0] += __shfl_xor_sync(0xffffffff, grr[mt][0], 1);
        grr[mt][0] += __shfl_xor_sync(0xffffffff, grr[mt][0], 2);
        grr[mt][1] += __shfl_xor_sync(0xffffffff, grr[mt][1], 1);
        grr[mt][1] += __shfl_xor_sync(0xffffffff, grr[mt][1], 2);
        if (tig == 0) {
          E.GRR[r0][cw] = ((vld_mask >> (mt * 2 + 0)) & 1u) ? (grr[mt][0] * INV_GWR_SCALE) : 0.f;
          E.GRR[r1][cw] = ((vld_mask >> (mt * 2 + 1)) & 1u) ? (grr[mt][1] * INV_GWR_SCALE) : 0.f;
        }
      }

      bar_sync(6, NCW * 32);
      b4_epilogue(p, S, E, t, P, cw, lane, tile_of(i + NST) < tiles, 1 + NST + s);
      bar_sync(6, NCW * 32);
    }
  }
}

// ===================================================================================== //

#else
struct B7V3Stage {
#if PREC >= 2 && NCH_B == 2
  sm_t DZ[NCH_B][TP][SH + 8];
#else
  float DZ[NCH_B][TP][SH + 8];
#endif
  float DU[NCH_B][TP][R + 4];
  float ga2[TP][NH], gar2[TP][NH];
  float ga1[TP][HC], gar1[TP][HC];
  int4 pi[TP];
  float4 g0[TP], g1[TP];
  float sf[TP][2][2 * NH];
};

struct B7V3Epi {
  float GCD[NCW][TP][NH];
  float GRR[TP][NCW], GCE[TP][NCW];
  float SCP[TP][NH][8];        // Head-major [row, h, 8]: 128-bit uint4 stores!
  gfv_t GFV_SM[TP][GFV_STR];
};

static_assert(sizeof(B7V3Stage::DU) >= (size_t)4 * TP * NH * sizeof(float), "S.DU holds scr_cc");
static_assert(sizeof(B7V3Stage::DZ) + sizeof(B7V3Stage::DU) >= (size_t)3 * 4 * TP * NH * sizeof(float),
              "S.DU + S.DZ holds scr_cc + scr_ga + scr_gr");
static_assert(TP * NH * 8 >= 8 * TP * 3, "E.SCP holds epilogue angular partials");

#if PREC >= 2
constexpr int B3_W_BYTES = ((NCH_B * FC * KD_STR * (int)sizeof(sm_t) + 15) / 16) * 16;
#else
constexpr int B3_BV_BYTES = NCH_B * FC * BVW * (int)sizeof(float);
constexpr int B3_BW_BYTES = NCH_B * SH * BSW * (int)sizeof(float);
constexpr int B3_W_BYTES = B3_BV_BYTES + B3_BW_BYTES;
#endif
struct alignas(16) B7V3StaticSmem {
  float WA[NCH_B][NH + 1][SH];
#if PREC >= 2
  sm_t WA_sm[NCH_B][8][SH + 8];
#endif
};

constexpr int B7_V3_SMEM = B3_W_BYTES + NST * (int)sizeof(B7V3Stage) + (int)sizeof(B7V3Epi);
constexpr int B7_V3_STATIC_SMEM = (int)sizeof(B7V3StaticSmem);
#ifdef SMEM
static_assert(B7_V3_SMEM + B7_V3_STATIC_SMEM <= SMEM,
              "bwd7_v3 total shared memory (dynamic + static) exceeds build.py SMEM budget");
#endif

// NPW=4: 4 warps x 32 lanes (1 quarter per warp, 1 row per lane) with vectorized float4/float2 ev & gdev loads!
constexpr int MQ_B3 = M / 4;
template <int W>
__device__ __forceinline__ void b3_prod_ev_quarter(const B7Params& p, bool need_deg, bool rvalid, int4 pi,
                                                   float4 g0, float* scr_cc, float* scr_ga, float* scr_gr, int row) {
  constexpr int m0 = W * MQ_B3;
  constexpr uint32_t mask = b_deg_mask(m0, MQ_B3);
  float cc[NH], ga[NH], gr[NH];
#pragma unroll
  for (int d = 0; d < NH; ++d) { cc[d] = 0.f; ga[d] = 0.f; gr[d] = 0.f; }
  const float* eva_p = p.ev + (size_t)pi.x * M + m0;
  const float* evb_p = p.ev + (size_t)pi.y * M + m0;
  const float* gda_p = p.gdev + (size_t)pi.x * M + m0;
  const float* gdb_p = p.gdev + (size_t)pi.y * M + m0;
  if constexpr (MQ_B3 % 4 == 0) {
    // 128-bit float4 loads (4x fewer uncoalesced scatter loads on T-L!)
    b_unroll_c<0, MQ_B3 / 4>([&](auto vc) {
      constexpr int k4 = decltype(vc)::value * 4;
      const float4 ea = rvalid ? __ldg(reinterpret_cast<const float4*>(eva_p + k4)) : make_float4(0.f, 0.f, 0.f, 0.f);
      const float4 eb = rvalid ? __ldg(reinterpret_cast<const float4*>(evb_p + k4)) : make_float4(0.f, 0.f, 0.f, 0.f);
      float4 ga4 = make_float4(0.f, 0.f, 0.f, 0.f), gb4 = make_float4(0.f, 0.f, 0.f, 0.f);
      if (need_deg && rvalid) {
        ga4 = __ldg(reinterpret_cast<const float4*>(gda_p + k4));
        gb4 = __ldg(reinterpret_cast<const float4*>(gdb_p + k4));
      }
      const float dfs[4] = {eb.x - ea.x, eb.y - ea.y, eb.z - ea.z, eb.w - ea.w};
      const float gas[4] = {ga4.x, ga4.y, ga4.z, ga4.w};
      const float gbs[4] = {gb4.x, gb4.y, gb4.z, gb4.w};
      b_unroll_c<0, 4>([&](auto ic) {
        constexpr int idx = decltype(ic)::value;
        constexpr int m = m0 + k4 + idx;
        constexpr int en = b_entry_of_c(m);
        constexpr int yi = b_yidx_c(m);
        cc[en] = fmaf(dfs[idx], dfs[idx], cc[en]);
        if (need_deg) {
          const float y = ylm(yi, g0.x, g0.y, g0.z);
          constexpr float par = (deg_of(en) & 1) ? -1.f : 1.f;
          ga[en] = fmaf(gas[idx], y, ga[en]);
          gr[en] = fmaf(gbs[idx] * par, y, gr[en]);
        }
      });
    });
  } else {
    // 64-bit float2 loads (2x fewer uncoalesced scatter loads on T-M!)
    b_unroll_c<0, MQ_B3 / 2>([&](auto vc) {
      constexpr int k2 = decltype(vc)::value * 2;
      const float2 ea = rvalid ? __ldg(reinterpret_cast<const float2*>(eva_p + k2)) : make_float2(0.f, 0.f);
      const float2 eb = rvalid ? __ldg(reinterpret_cast<const float2*>(evb_p + k2)) : make_float2(0.f, 0.f);
      float2 ga2 = make_float2(0.f, 0.f), gb2 = make_float2(0.f, 0.f);
      if (need_deg && rvalid) {
        ga2 = __ldg(reinterpret_cast<const float2*>(gda_p + k2));
        gb2 = __ldg(reinterpret_cast<const float2*>(gdb_p + k2));
      }
      const float dfs[2] = {eb.x - ea.x, eb.y - ea.y};
      const float gas[2] = {ga2.x, ga2.y};
      const float gbs[2] = {gb2.x, gb2.y};
      b_unroll_c<0, 2>([&](auto ic) {
        constexpr int idx = decltype(ic)::value;
        constexpr int m = m0 + k2 + idx;
        constexpr int en = b_entry_of_c(m);
        constexpr int yi = b_yidx_c(m);
        cc[en] = fmaf(dfs[idx], dfs[idx], cc[en]);
        if (need_deg) {
          const float y = ylm(yi, g0.x, g0.y, g0.z);
          constexpr float par = (deg_of(en) & 1) ? -1.f : 1.f;
          ga[en] = fmaf(gas[idx], y, ga[en]);
          gr[en] = fmaf(gbs[idx] * par, y, gr[en]);
        }
      });
    });
  }
  const int base = (W * TP + row) * NH;
  b_unroll_c<0, NH>([&](auto dc) {
    constexpr int d = decltype(dc)::value;
    if constexpr ((mask >> d) & 1u) {
      scr_cc[base + d] = cc[d];
      if (need_deg) { scr_ga[base + d] = ga[d]; scr_gr[base + d] = gr[d]; }
    } else {
      scr_cc[base + d] = 0.f;
      if (need_deg) { scr_ga[base + d] = 0.f; scr_gr[base + d] = 0.f; }
    }
  });
}

// NPW=8: 8 warps split into (row_half = warp>>2, q = warp&3), lane 0..15 handles octant 2q,
// lane 16..31 handles octant 2q+1, then 1 __shfl_xor_sync(16) folds into the exact same 4*TP*NH SMEM!
template <int Q>
__device__ __forceinline__ void b3_prod_ev_octant_pair(const B7Params& p, bool need_deg, bool rvalid, int4 pi,
                                                       float4 g0, float* scr_cc, float* scr_ga, float* scr_gr,
                                                       int row, int lane) {
  constexpr int m0_a = (2 * Q) * MC;
  constexpr int m0_b = (2 * Q + 1) * MC;
  constexpr uint32_t mask = b_deg_mask(m0_a, 2 * MC);
  float cc[NH], ga[NH], gr[NH];
#pragma unroll
  for (int d = 0; d < NH; ++d) { cc[d] = 0.f; ga[d] = 0.f; gr[d] = 0.f; }
  if (lane < 16) {
    b_unroll_c<0, MC>([&](auto kc) {
      constexpr int m = m0_a + decltype(kc)::value;
      constexpr int en = b_entry_of_c(m);
      constexpr int yi = b_yidx_c(m);
      const float df = rvalid ? __ldg(p.ev + (size_t)pi.y * M + m) - __ldg(p.ev + (size_t)pi.x * M + m) : 0.f;
      cc[en] = fmaf(df, df, cc[en]);
      if (need_deg) {
        const float y = ylm(yi, g0.x, g0.y, g0.z);
        const float gda = rvalid ? __ldg(p.gdev + (size_t)pi.x * M + m) : 0.f;
        const float gdb = rvalid ? __ldg(p.gdev + (size_t)pi.y * M + m) : 0.f;
        ga[en] = fmaf(gda, y, ga[en]);
        gr[en] = fmaf(gdb * __ldg(p.par + en), y, gr[en]);
      }
    });
  } else {
    b_unroll_c<0, MC>([&](auto kc) {
      constexpr int m = m0_b + decltype(kc)::value;
      constexpr int en = b_entry_of_c(m);
      constexpr int yi = b_yidx_c(m);
      const float df = rvalid ? __ldg(p.ev + (size_t)pi.y * M + m) - __ldg(p.ev + (size_t)pi.x * M + m) : 0.f;
      cc[en] = fmaf(df, df, cc[en]);
      if (need_deg) {
        const float y = ylm(yi, g0.x, g0.y, g0.z);
        const float gda = rvalid ? __ldg(p.gdev + (size_t)pi.x * M + m) : 0.f;
        const float gdb = rvalid ? __ldg(p.gdev + (size_t)pi.y * M + m) : 0.f;
        ga[en] = fmaf(gda, y, ga[en]);
        gr[en] = fmaf(gdb * __ldg(p.par + en), y, gr[en]);
      }
    });
  }
  const int base = (Q * TP + row) * NH;
  b_unroll_c<0, NH>([&](auto dc) {
    constexpr int d = decltype(dc)::value;
    if constexpr ((mask >> d) & 1u) {
      const float ccs = cc[d] + __shfl_xor_sync(0xffffffff, cc[d], 16);
      const float gas = need_deg ? (ga[d] + __shfl_xor_sync(0xffffffff, ga[d], 16)) : 0.f;
      const float grs = need_deg ? (gr[d] + __shfl_xor_sync(0xffffffff, gr[d], 16)) : 0.f;
      if (lane < 16) {
        scr_cc[base + d] = ccs;
        if (need_deg) { scr_ga[base + d] = gas; scr_gr[base + d] = grs; }
      }
    } else if (lane < 16) {
      scr_cc[base + d] = 0.f;
      if (need_deg) { scr_ga[base + d] = 0.f; scr_gr[base + d] = 0.f; }
    }
  });
}

template <int P>
__device__ __forceinline__ void b3_epi_part_t(const B7Params& p, const B7V3Stage& S, B7V3Epi& E,
                                              bool angular, int row, float& gx, float& gy, float& gzv) {
  gx = 0.f; gy = 0.f; gzv = 0.f;
  if (row >= TP) return;
  const int4 pi = S.pi[row];
  if (pi.z < 0) return;
  const float4 g0 = S.g0[row];
  constexpr int m0 = P * MC;
  constexpr uint32_t mask = b_deg_mask(m0, MC);
  float gcd[NH];
  b_unroll_c<0, NH>([&](auto dc) {
    constexpr int d = decltype(dc)::value;
    float s = 0.f;
    if constexpr ((mask >> d) & 1u) {
#pragma unroll
      for (int w = 0; w < NCW; ++w) s += E.GCD[w][row][d];
    }
    gcd[d] = s;
  });
  const float* sf = &S.sf[row][0][0];
  const float* eva_p = p.ev + (size_t)pi.x * M + m0;
  const float* evb_p = p.ev + (size_t)pi.y * M + m0;
  const float* gda_p = p.gdev + (size_t)pi.x * M + m0;
  const float* gdb_p = p.gdev + (size_t)pi.y * M + m0;
  if constexpr (MC % 2 == 0) {
    // 64-bit float2 loads on T-L (MC=6 -> 3x float2 instead of 6 scalar loads!)
    b_unroll_c<0, MC / 2>([&](auto vc) {
      constexpr int k2 = decltype(vc)::value * 2;
      const float2 ea = __ldg(reinterpret_cast<const float2*>(eva_p + k2));
      const float2 eb = __ldg(reinterpret_cast<const float2*>(evb_p + k2));
      float2 ga2 = make_float2(0.f, 0.f), gb2 = make_float2(0.f, 0.f);
      if (angular) {
        ga2 = __ldg(reinterpret_cast<const float2*>(gda_p + k2));
        gb2 = __ldg(reinterpret_cast<const float2*>(gdb_p + k2));
      }
      const float dfs[2] = {eb.x - ea.x, eb.y - ea.y};
      const float gas[2] = {ga2.x, ga2.y};
      const float gbs[2] = {gb2.x, gb2.y};
      b_unroll_c<0, 2>([&](auto ic) {
        constexpr int idx = decltype(ic)::value;
        constexpr int m = m0 + k2 + idx;
        constexpr int en = b_entry_of_c(m);
        constexpr int yi = b_yidx_c(m);
        const float sg = -2.f * gcd[en] * p.cdeg[en] * dfs[idx] * GEV_SCALE;
#if GFV16
        E.GFV_SM[row][m] = __float2half_rn(sg);
#else
        E.GFV_SM[row][m] = sg;
#endif
        if (angular) {
          float ax, ay, az;
          dylm(yi, g0.x, g0.y, g0.z, ax, ay, az);
          constexpr float par = (deg_of(en) & 1) ? -1.f : 1.f;
          const float al2 = sf[NH + en], alr2 = sf[3 * NH + en];
          const float G = fmaf(al2, gas[idx], par * alr2 * gbs[idx]);
          gx = fmaf(G, ax, gx); gy = fmaf(G, ay, gy); gzv = fmaf(G, az, gzv);
        }
      });
    });
  } else {
    b_unroll_c<0, MC>([&](auto kc) {
      constexpr int m = m0 + decltype(kc)::value;
      constexpr int en = b_entry_of_c(m);
      constexpr int yi = b_yidx_c(m);
      const float df = __ldg(p.ev + (size_t)pi.y * M + m) - __ldg(p.ev + (size_t)pi.x * M + m);
      const float sg = -2.f * gcd[en] * p.cdeg[en] * df * GEV_SCALE;
#if GFV16
      E.GFV_SM[row][m] = __float2half_rn(sg);
#else
      E.GFV_SM[row][m] = sg;
#endif
      if (angular) {
        float ax, ay, az;
        dylm(yi, g0.x, g0.y, g0.z, ax, ay, az);
        constexpr float par = (deg_of(en) & 1) ? -1.f : 1.f;
        const float al2 = sf[NH + en], alr2 = sf[3 * NH + en];
        const float G = fmaf(al2, __ldg(p.gdev + (size_t)pi.x * M + m),
                             par * alr2 * __ldg(p.gdev + (size_t)pi.y * M + m));
        gx = fmaf(G, ax, gx); gy = fmaf(G, ay, gy); gzv = fmaf(G, az, gzv);
      }
    });
  }
}

__device__ __forceinline__ void b3_epi_part(int part, const B7Params& p, const B7V3Stage& S, B7V3Epi& E,
                                            bool angular, int row, float& gx, float& gy, float& gzv) {
  switch (part) {
    case 0: b3_epi_part_t<0>(p, S, E, angular, row, gx, gy, gzv); break;
    case 1: b3_epi_part_t<1>(p, S, E, angular, row, gx, gy, gzv); break;
    case 2: b3_epi_part_t<2>(p, S, E, angular, row, gx, gy, gzv); break;
    case 3: b3_epi_part_t<3>(p, S, E, angular, row, gx, gy, gzv); break;
    case 4: b3_epi_part_t<4>(p, S, E, angular, row, gx, gy, gzv); break;
    case 5: b3_epi_part_t<5>(p, S, E, angular, row, gx, gy, gzv); break;
    case 6: b3_epi_part_t<6>(p, S, E, angular, row, gx, gy, gzv); break;
    default: b3_epi_part_t<7>(p, S, E, angular, row, gx, gy, gzv); break;
  }
}

__device__ __forceinline__ void b3_epilogue(const B7Params& p, const B7V3Stage& S, B7V3Epi& E,
                                            int t, int P_tot, int cw, int lane, int ch,
                                            bool release_stage, int release_bar) {
  gfv_t* GFV = p.GFV_pair + (NCH_B == 1 ? (size_t)ch * p.pmax * GFVS : 0);
  const bool angular = (NCH_B == 2) || (ch == 1);
  const int ctid = cw * 32 + lane;

  // Step 1: 100% coalesced 128-bit streaming stores of head-major SC_pair[pq, h, 0..7]!
  if constexpr (NCH_B == 2) {
    const int n_valid = min(TP, P_tot - t * TP);
    const int total_heads = max(0, n_valid) * NH;
    for (int v = ctid; v < total_heads; v += NCW * 32) {
      const int row = v / NH, h = v % NH;
      const int pq = t * TP + row;
      const float* sp = &E.SCP[row][h][0];
      sc_t* dst = p.SC_pair + ((size_t)pq * NH + h) * 8;
#if SC16
      const __half2 h0 = __floats2half2_rn(sp[0] * SC_SCALE, sp[1] * SC_SCALE);
      const __half2 h1 = __floats2half2_rn(sp[2] * SC_SCALE, sp[3] * SC_SCALE);
      const __half2 h2 = __floats2half2_rn(sp[4] * SC_SCALE, sp[5] * SC_SCALE);
      __stcs(reinterpret_cast<uint4*>(dst),
             make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                        *reinterpret_cast<const uint32_t*>(&h2), 0u));
#else
      __stcs(reinterpret_cast<float4*>(dst), make_float4(sp[0], sp[1], sp[2], sp[3]));
      __stcs(reinterpret_cast<float4*>(dst + 4), make_float4(sp[4], sp[5], 0.f, 0.f));
#endif
    }
  } else {
    // Split-channel fallback (TF32 on T-L): ch=0 writes [0..3], ch=1 writes [4..5]
    const int n_valid = min(TP, P_tot - t * TP);
    const int total_heads = max(0, n_valid) * NH;
    for (int v = ctid; v < total_heads; v += NCW * 32) {
      const int row = v / NH, h = v % NH;
      const int pq = t * TP + row;
      const float* sp = &E.SCP[row][h][0];
      sc_t* dst = p.SC_pair + ((size_t)pq * NH + h) * 8;
      if (ch == 0) {
#if SC16
        const __half2 h0 = __floats2half2_rn(sp[0] * SC_SCALE, sp[1] * SC_SCALE);
        const __half2 h1 = __floats2half2_rn(sp[2] * SC_SCALE, sp[3] * SC_SCALE);
        __stcs(reinterpret_cast<uint2*>(dst),
               make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1)));
#else
        __stcs(reinterpret_cast<float4*>(dst), make_float4(sp[0], sp[1], sp[2], sp[3]));
#endif
      } else {
#if SC16
        const __half2 h2 = __floats2half2_rn(sp[4] * SC_SCALE, sp[5] * SC_SCALE);
        __stcs(reinterpret_cast<uint2*>(dst + 4), make_uint2(*reinterpret_cast<const uint32_t*>(&h2), 0u));
#else
        __stcs(reinterpret_cast<float4*>(dst + 4), make_float4(sp[4], sp[5], 0.f, 0.f));
#endif
      }
    }
  }

  // Step 2: warp-uniform GEV -> E.GFV_SM + angular force partials
  // Note: when NCW == 16 (T-L), split the 32 rows across 2 warps per part (cw=0..7 -> row 0..15, cw=8..15 -> row 16..31)
  // so ALL 16 warps work in parallel! Wait: lane < 32 already fits 1 warp; splitting row 0..15 / 16..31 makes
  // 16 warps active at half-warp width instead of 8 full warps — keeping 8 full warps avoids half-warp waste!
  float gx0 = 0.f, gy0 = 0.f, gz0 = 0.f;
  float gx1 = 0.f, gy1 = 0.f, gz1 = 0.f;
  if (cw < 8) b3_epi_part(cw, p, S, E, angular, lane, gx0, gy0, gz0);
  if constexpr (NCW == 4) b3_epi_part(cw + 4, p, S, E, angular, lane, gx1, gy1, gz1);

  float* ang_buf = &E.SCP[0][0][0];
  if (angular) {
    bar_sync(6, NCW * 32);
    if (cw < 8 && lane < TP) {
      ang_buf[(cw * TP + lane) * 3 + 0] = gx0;
      ang_buf[(cw * TP + lane) * 3 + 1] = gy0;
      ang_buf[(cw * TP + lane) * 3 + 2] = gz0;
      if constexpr (NCW == 4) {
        ang_buf[((cw + 4) * TP + lane) * 3 + 0] = gx1;
        ang_buf[((cw + 4) * TP + lane) * 3 + 1] = gy1;
        ang_buf[((cw + 4) * TP + lane) * 3 + 2] = gz1;
      }
    }
    bar_sync(6, NCW * 32);
  }

  if (cw == 0 && lane < TP) {
    const int row = lane;
    const int4 pi = S.pi[row];
    if (pi.z >= 0) {
      float grr = 0.f, gce = 0.f;
#pragma unroll
      for (int w = 0; w < NCW; ++w) { grr += E.GRR[row][w]; gce += E.GCE[row][w]; }
      float gx = 0.f, gy = 0.f, gzv = 0.f;
      if (angular) {
#pragma unroll
        for (int pt = 0; pt < 8; ++pt) {
          gx  += ang_buf[(pt * TP + row) * 3 + 0];
          gy  += ang_buf[(pt * TP + row) * 3 + 1];
          gzv += ang_buf[(pt * TP + row) * 3 + 2];
        }
      }
      const float4 g0 = S.g0[row], g1 = S.g1[row];
      const float rr = g0.w, ux = g0.x, uy = g0.y, uz = g0.z;
      const float fr = fmaf(grr, g1.z, gce * g1.y);
      float fx = fr * ux, fy = fr * uy, fz = fr * uz;
      if (angular) {
        const float proj = fmaf(gx, ux, fmaf(gy, uy, gzv * uz));
        const float inv_r = __fdividef(1.f, rr);
        fx = fmaf(gx - proj * ux, inv_r, fx);
        fy = fmaf(gy - proj * uy, inv_r, fy);
        fz = fmaf(gzv - proj * uz, inv_r, fz);
      }
      const float wx = fx * rr * ux, wy = fy * rr * uy, wz = fz * rr * uz;
#if GFV16
      E.GFV_SM[row][M + 0] = __float2half_rn(fx); E.GFV_SM[row][M + 1] = __float2half_rn(fy);
      E.GFV_SM[row][M + 2] = __float2half_rn(fz); E.GFV_SM[row][M + 3] = __float2half_rn(wx);
      E.GFV_SM[row][M + 4] = __float2half_rn(wy); E.GFV_SM[row][M + 5] = __float2half_rn(wz);
#else
      E.GFV_SM[row][M + 0] = fx; E.GFV_SM[row][M + 1] = fy; E.GFV_SM[row][M + 2] = fz;
      E.GFV_SM[row][M + 3] = wx; E.GFV_SM[row][M + 4] = wy; E.GFV_SM[row][M + 5] = wz;
#endif
    }
  }

  bar_sync(6, NCW * 32);
  if (release_stage) bar_arrive(release_bar, NTH);
  constexpr int VEC_ELEMS = 16 / (int)sizeof(gfv_t);
  constexpr int VECS_PER_ROW = GFVS / VEC_ELEMS;
  const int n_valid = min(TP, P_tot - t * TP);
  const int total_vecs = max(0, n_valid) * VECS_PER_ROW;
  uint4* dst_u4 = reinterpret_cast<uint4*>(GFV + (size_t)(t * TP) * GFVS);
  for (int v = ctid; v < total_vecs; v += NCW * 32) {
    const int row = v / VECS_PER_ROW, col = v % VECS_PER_ROW;
    const uint4* row_src = reinterpret_cast<const uint4*>(&E.GFV_SM[row][0]);
    __stcs(dst_u4 + v, row_src[col]);
  }
}

__global__ void __launch_bounds__(NTH, CTAS) bwd7_v3(B7Params p) {
  extern __shared__ uint8_t sm_raw[];
#if PREC >= 2
  sm_t* B = reinterpret_cast<sm_t*>(sm_raw);
#else
  float* Bv = reinterpret_cast<float*>(sm_raw);
  float* Bw = reinterpret_cast<float*>(sm_raw + B3_BV_BYTES);
#endif
  B7V3Stage* st = reinterpret_cast<B7V3Stage*>(sm_raw + B3_W_BYTES);
  B7V3Epi* Es = reinterpret_cast<B7V3Epi*>(st + NST);
  __shared__ B7V3StaticSmem sw;
  auto& WA = sw.WA;
#if PREC >= 2
  auto& WA_sm = sw.WA_sm;
#endif

  const int P = min(p.off[p.n], p.pmax);
  const int tiles = (P + TP - 1) / TP;
  if (tile_of(0) >= tiles) return;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int ch0 = (NCH_B == 1) ? (int)blockIdx.y : 0;

#if PREC >= 2
  for (int i = tid; i < NCH_B * KD * FC; i += NTH) {
    const int cl = i / (KD * FC), ch = ch0 + cl;
    const int rem = i % (KD * FC), k = rem / FC, col = rem % FC;
    const float v = k < SH ? (ch ? p.wb2 : p.wb1)[k * F + col]
                           : (ch ? p.vr2 : p.vr1)[(k - SH) * F + col];
    B[(cl * FC + col) * KD_STR + k] = b_to_sm(v);
  }
  for (int i = tid; i < NCH_B * 8 * SH; i += NTH) {
    const int cl = i / (8 * SH), ch = ch0 + cl, d = (i / SH) % 8, k = i % SH;
    WA_sm[cl][d][k] = b_to_sm(d < NH ? (ch ? p.wa2 : p.wa1)[d * SH + k] : 0.f);
  }
#else
  for (int i = tid; i < NCH_B * R * FC; i += NTH) {
    const int cl = i / (R * FC), ch = ch0 + cl, k = (i / FC) % R, col = i % FC;
    Bv[(cl * FC + col) * BVW + k] = (ch ? p.vr2 : p.vr1)[k * F + col];
  }
  for (int i = tid; i < NCH_B * SH * FC; i += NTH) {
    const int cl = i / (SH * FC), ch = ch0 + cl, k = (i / FC) % SH, col = i % FC;
    Bw[(cl * SH + k) * BSW + col] = (ch ? p.wb2 : p.wb1)[k * F + col];
  }
#endif
  for (int i = tid; i < NCH_B * (NH + 1) * SH; i += NTH) {
    const int cl = i / ((NH + 1) * SH), ch = ch0 + cl, r = (i / SH) % (NH + 1), k = i % SH;
    WA[cl][r][k] = r < NH ? (ch ? p.wa2 : p.wa1)[r * SH + k] : (ch ? p.ba2 : p.ba1)[k];
  }
  __syncthreads();

  const float inv_nc = p.scal[0], spacing = p.scal[1], n_int = p.scal[2];
  const float inv_spacing = 1.f / spacing;

  if (warp < NPW) {
    const int pp = tid >> 3, sub = tid & 7;
    const int ch = (NCH_B == 1) ? ch0 : ((sub >> 2) & 1);
    const int cl = (NCH_B == 1) ? 0 : ch;
    const int qt = (NCH_B == 1) ? sub : (sub & 3);
    const bool need_deg = (NCH_B == 2) || (ch0 == 1);
    const float* uv = ch ? p.u2v : p.u1v;
    const float* ud = ch ? p.u2d : p.u1d;
    constexpr int NQ = (NCH_B == 1) ? 8 : 4;
    constexpr int HU = SH / NQ, RC = R / NQ;

    for (int i = 0, t = tile_of(0); t < tiles; ++i, t = tile_of(i)) {
      const int s = i % NST;
      if (i >= NST) bar_sync(1 + NST + s, NTH);
      B7V3Stage& S = st[s];

      float* scr_base = reinterpret_cast<float*>(&S.DU[0][0][0]);
      float* scr_cc = scr_base;
      float* scr_ga = scr_base + 4 * TP * NH;
      float* scr_gr = reinterpret_cast<float*>(&S.DZ[0][0][0]);
      if constexpr (sizeof(B7V3Stage::DU) < (size_t)2 * 4 * TP * NH * sizeof(float)) {
        scr_ga = reinterpret_cast<float*>(&S.DZ[0][0][0]);
        scr_gr = scr_ga + 4 * TP * NH;
      }

      if constexpr (NPW == 4) {
        const int q_l = t * TP + lane;
        const bool rvalid = (lane < TP) && (q_l < P);
        const int4 pi_l = rvalid ? p.PI[q_l] : make_int4(0, 0, -1, -1);
        const float4 g0_l = rvalid ? p.PG[2 * q_l] : make_float4(1.f, 0.f, 0.f, 1.f);
        if (warp == 0 && lane < TP) {
          S.pi[lane] = pi_l;
          S.g0[lane] = g0_l;
          S.g1[lane] = rvalid ? p.PG[2 * q_l + 1] : make_float4(0.f, 0.f, 1.f, 0.f);
        }
        if (lane < TP) switch (warp) {
          case 0: b3_prod_ev_quarter<0>(p, need_deg, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, lane); break;
          case 1: b3_prod_ev_quarter<1>(p, need_deg, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, lane); break;
          case 2: b3_prod_ev_quarter<2>(p, need_deg, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, lane); break;
          default: b3_prod_ev_quarter<3>(p, need_deg, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, lane); break;
        }
      } else {
        // NPW == 8: 2x producer parallelism with ZERO extra SMEM!
        const int row_l = (warp >> 2) * 16 + (lane & 15);
        const int q_l = t * TP + row_l;
        const bool rvalid = (q_l < P);
        const int4 pi_l = rvalid ? p.PI[q_l] : make_int4(0, 0, -1, -1);
        const float4 g0_l = rvalid ? p.PG[2 * q_l] : make_float4(1.f, 0.f, 0.f, 1.f);
        if ((warp & 3) == 0 && lane < 16) {
          S.pi[row_l] = pi_l;
          S.g0[row_l] = g0_l;
          S.g1[row_l] = rvalid ? p.PG[2 * q_l + 1] : make_float4(0.f, 0.f, 1.f, 0.f);
        }
        switch (warp & 3) {
          case 0: b3_prod_ev_octant_pair<0>(p, need_deg, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, row_l, lane); break;
          case 1: b3_prod_ev_octant_pair<1>(p, need_deg, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, row_l, lane); break;
          case 2: b3_prod_ev_octant_pair<2>(p, need_deg, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, row_l, lane); break;
          default: b3_prod_ev_octant_pair<3>(p, need_deg, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, row_l, lane); break;
        }
      }
      bar_sync(7, NPW * 32);

      float cc_rd[RD_P][NH];
#pragma unroll
      for (int rd = 0; rd < RD_P; ++rd) {
        const int row = rd * PROD_PPR + pp;
        if (row >= TP) continue;
#pragma unroll
        for (int d = 0; d < NH; ++d) {
          float sum = 0.f;
#pragma unroll
          for (int w = 0; w < 4; ++w) sum += scr_cc[(w * TP + row) * NH + d];
          cc_rd[rd][d] = sum * p.cdeg[d];
        }
      }
      if (need_deg) {
        if (warp == 0 && lane < TP) {
#pragma unroll
          for (int d = 0; d < NH; ++d) {
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < 4; ++w) sum += scr_ga[(w * TP + lane) * NH + d];
            S.ga2[lane][d] = sum;
          }
        } else if (warp == 1 && lane < TP) {
#pragma unroll
          for (int d = 0; d < NH; ++d) {
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < 4; ++w) sum += scr_gr[(w * TP + lane) * NH + d];
            S.gar2[lane][d] = sum;
          }
        }
      }
      constexpr int SF_F4 = TP * 2 * (2 * NH / 4);
      const float4* sp_tile = reinterpret_cast<const float4*>(p.S_pair + (size_t)(t * TP) * (4 * NH));
      float4* sf_dst = reinterpret_cast<float4*>(&S.sf[0][0][0]);
      const int valid_f4 = max(0, min(TP, P - t * TP)) * 2 * (2 * NH / 4);
      for (int v = tid; v < SF_F4; v += NPW * 32) {
        sf_dst[v] = (v < valid_f4) ? __ldcs(sp_tile + v) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
      bar_sync(7, NPW * 32);

#pragma unroll 1
      for (int rd = 0; rd < RD_P; ++rd) {
        const int row = rd * PROD_PPR + pp;
        if (row >= TP) continue;
        const int4 pi = S.pi[row];
        const bool valid = pi.z >= 0;
        if (NCH_B == 2 || ch0 == 0) {
#if QKV16
          constexpr int FPT = FC / 8, TPH = 32 / FPT;
          const int head = sub / TPH, sub_h = sub % TPH;
          float da = 0.f, db = 0.f;
          if (valid) {
            const qkv_t* gxa = p.gdx + (size_t)pi.x * F + head * 32 + sub_h * 8;
            const qkv_t* gxb = p.gdx + (size_t)pi.y * F + head * 32 + sub_h * 8;
            const qkv_t* va = p.v1 + (size_t)pi.x * F + head * 32 + sub_h * 8;
            const qkv_t* vb = p.v1 + (size_t)pi.y * F + head * 32 + sub_h * 8;
#pragma unroll
            for (int j = 0; j < FPT / 8; ++j) {
              const int off_f = j * (TPH * 8);
              const uint4 r_gxa = __ldg(reinterpret_cast<const uint4*>(gxa + off_f));
              const uint4 r_vb  = __ldg(reinterpret_cast<const uint4*>(vb  + off_f));
              const uint4 r_gxb = __ldg(reinterpret_cast<const uint4*>(gxb + off_f));
              const uint4 r_va  = __ldg(reinterpret_cast<const uint4*>(va  + off_f));
              auto dot8 = [](uint4 a, uint4 b, float& acc) {
                const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&a.x));
                const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&b.x));
                const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&a.y));
                const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&b.y));
                const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&a.z));
                const float2 b2 = __half22float2(*reinterpret_cast<const __half2*>(&b.z));
                const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&a.w));
                const float2 b3 = __half22float2(*reinterpret_cast<const __half2*>(&b.w));
                acc = fmaf(a0.x, b0.x, fmaf(a0.y, b0.y, fmaf(a1.x, b1.x, fmaf(a1.y, b1.y, acc))));
                acc = fmaf(a2.x, b2.x, fmaf(a2.y, b2.y, fmaf(a3.x, b3.x, fmaf(a3.y, b3.y, acc))));
              };
              dot8(r_gxa, r_vb, da);
              dot8(r_gxb, r_va, db);
            }
          }
          if constexpr (TPH == 2) {
            da += __shfl_xor_sync(0xffffffff, da, 1);
            db += __shfl_xor_sync(0xffffffff, db, 1);
          }
          if (sub_h == 0) { S.ga1[row][head] = da; S.gar1[row][head] = db; }
#else
          // Coalesced 8-lane/head FP32 dot product (1 contiguous 128B cache line per head).
          const float* gxa_r = p.gdx + (size_t)pi.x * F + sub * 4;
          const float* gxb_r = p.gdx + (size_t)pi.y * F + sub * 4;
          const float* va_r  = p.v1  + (size_t)pi.x * F + sub * 4;
          const float* vb_r  = p.v1  + (size_t)pi.y * F + sub * 4;
#pragma unroll 1
          for (int head = 0; head < HC; ++head) {
            float da = 0.f, db = 0.f;
            if (valid) {
              const int off = head * 32;
              const float4 ga_ = __ldg(reinterpret_cast<const float4*>(gxa_r + off));
              const float4 vb_ = __ldg(reinterpret_cast<const float4*>(vb_r  + off));
              const float4 gb_ = __ldg(reinterpret_cast<const float4*>(gxb_r + off));
              const float4 va_ = __ldg(reinterpret_cast<const float4*>(va_r  + off));
              da = fmaf(ga_.x, vb_.x, fmaf(ga_.y, vb_.y, fmaf(ga_.z, vb_.z, ga_.w * vb_.w)));
              db = fmaf(gb_.x, va_.x, fmaf(gb_.y, va_.y, fmaf(gb_.z, va_.z, gb_.w * va_.w)));
            }
            da += __shfl_xor_sync(0xffffffff, da, 1);
            da += __shfl_xor_sync(0xffffffff, da, 2);
            da += __shfl_xor_sync(0xffffffff, da, 4);
            db += __shfl_xor_sync(0xffffffff, db, 1);
            db += __shfl_xor_sync(0xffffffff, db, 2);
            db += __shfl_xor_sync(0xffffffff, db, 4);
            if (sub == 0) { S.ga1[row][head] = da; S.gar1[row][head] = db; }
          }
#endif
        }
#pragma unroll
        for (int j = 0; j < HU; ++j) {
          const int k = j * NQ + qt;
          float zz = WA[cl][NH][k];
#pragma unroll
          for (int d = 0; d < NH; ++d) zz = fmaf(cc_rd[rd][d], WA[cl][d][k], zz);
          const float sg = __fdividef(1.f, 1.f + __expf(-zz));
#if PREC >= 2 && NCH_B == 2
          S.DZ[cl][row][k] = b_to_sm(sg * (1.f + zz * (1.f - sg)));
#else
          S.DZ[cl][row][k] = sg * (1.f + zz * (1.f - sg));
#endif
        }
        const float tc = S.g1[row].w;
        const float fi = fminf(fmaxf(floorf(tc), 0.f), n_int - 1.f);
        const float uu = tc - fi, u2 = uu * uu;
        const float c_0 = (6.f * u2 - 6.f * uu) * inv_spacing;
        const float c_1 = 3.f * u2 - 4.f * uu + 1.f, c_2 = 3.f * u2 - 2.f * uu;
        const size_t base0 = (size_t)fi * R, base1 = base0 + R;
        if constexpr (RC % 4 == 0) {
#pragma unroll
          for (int j = 0; j < RC / 4; ++j) {
            const int off_c = j * (NQ * 4) + qt * 4;
            const float4 f0 = __ldg(reinterpret_cast<const float4*>(uv + base0 + off_c));
            const float4 f1 = __ldg(reinterpret_cast<const float4*>(uv + base1 + off_c));
            const float4 d0 = __ldg(reinterpret_cast<const float4*>(ud + base0 + off_c));
            const float4 d1 = __ldg(reinterpret_cast<const float4*>(ud + base1 + off_c));
            float4 out;
            out.x = fmaf(c_0, f0.x - f1.x, fmaf(c_1, d0.x, c_2 * d1.x));
            out.y = fmaf(c_0, f0.y - f1.y, fmaf(c_1, d0.y, c_2 * d1.y));
            out.z = fmaf(c_0, f0.z - f1.z, fmaf(c_1, d0.z, c_2 * d1.z));
            out.w = fmaf(c_0, f0.w - f1.w, fmaf(c_1, d0.w, c_2 * d1.w));
            *reinterpret_cast<float4*>(&S.DU[cl][row][off_c]) = out;
          }
        } else {
#pragma unroll
          for (int j = 0; j < RC / 2; ++j) {
            const int off_c = j * (NQ * 2) + qt * 2;
            const float2 f0 = __ldg(reinterpret_cast<const float2*>(uv + base0 + off_c));
            const float2 f1 = __ldg(reinterpret_cast<const float2*>(uv + base1 + off_c));
            const float2 d0 = __ldg(reinterpret_cast<const float2*>(ud + base0 + off_c));
            const float2 d1 = __ldg(reinterpret_cast<const float2*>(ud + base1 + off_c));
            float2 out;
            out.x = fmaf(c_0, f0.x - f1.x, fmaf(c_1, d0.x, c_2 * d1.x));
            out.y = fmaf(c_0, f0.y - f1.y, fmaf(c_1, d0.y, c_2 * d1.y));
            *reinterpret_cast<float2*>(&S.DU[cl][row][off_c]) = out;
          }
        }
      }
      bar_arrive(1 + s, NTH);
    }
  } else {
    const int cw = warp - NPW;
    const int ch = (NCH_B == 1) ? ch0 : (cw / HC);
    const int cl = (NCH_B == 1) ? 0 : ch;
    const int h = cw % HC;
    const int g = lane >> 2, tig = lane & 3;
#if PREC >= 2
    const sm_t* Bc = B + cl * FC * KD_STR;
#else
    const float* Bvc = Bv + cl * FC * BVW;
    const float* Bwc = Bw + cl * SH * BSW;
    const int src0 = (lane & ~3) | (tig >> 1), src1 = (lane & ~3) | (2 + (tig >> 1));
#endif
    const qkv_t* qk_base = (ch ? p.qk2 : p.qk1) + h * 64;

    for (int i = 0, t = tile_of(0); t < tiles; ++i, t = tile_of(i)) {
      const int s = i % NST;
      bar_sync(1 + s, NTH);
      const B7V3Stage& S = st[s];
      B7V3Epi& E = Es[0];

      uint32_t vld_mask = 0u;
      float gs_m[MT][2], gr_m[MT][2];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int r0 = mt * 16 + g, r1 = r0 + 8;
        const int4 pi0 = S.pi[r0], pi1 = S.pi[r1];
        const bool v0 = (pi0.z >= 0), v1 = (pi1.z >= 0);
        if (v0) vld_mask |= (1u << (mt * 2 + 0));
        if (v1) vld_mask |= (1u << (mt * 2 + 1));
        const float ce0 = S.g1[r0].x, ce1 = S.g1[r1].x;
        float s0 = 0.f, s1 = 0.f, sr0 = 0.f, sr1 = 0.f;
        if (v0 && ce0 != 0.f) {
          const float r = __fdividef(1.f, ce0 * inv_nc);
          s0 = S.sf[r0][0][ch * NH + h] * r; sr0 = S.sf[r0][1][ch * NH + h] * r;
        }
        if (v1 && ce1 != 0.f) {
          const float r = __fdividef(1.f, ce1 * inv_nc);
          s1 = S.sf[r1][0][ch * NH + h] * r; sr1 = S.sf[r1][1][ch * NH + h] * r;
        }
        const float ga0 = (ch == 1) ? S.ga2[r0][h] : S.ga1[r0][h];
        const float ga1 = (ch == 1) ? S.ga2[r1][h] : S.ga1[r1][h];
        const float gb0 = (ch == 1) ? S.gar2[r0][h] : S.gar1[r0][h];
        const float gb1 = (ch == 1) ? S.gar2[r1][h] : S.gar1[r1][h];
        gs_m[mt][0] = ga0 * ce0 * inv_nc; gs_m[mt][1] = ga1 * ce1 * inv_nc;
        gr_m[mt][0] = gb0 * ce0 * inv_nc; gr_m[mt][1] = gb1 * ce1 * inv_nc;
        if (tig == 0) {
#pragma unroll
          for (int rw = 0; rw < 2; ++rw) {
            const bool vld = rw ? v1 : v0;
            const int row = rw ? r1 : r0;
            const float gs = gs_m[mt][rw], gr = gr_m[mt][rw], ce = rw ? ce1 : ce0;
            const float sv = rw ? s1 : s0, svr = rw ? sr1 : sr0, ga = rw ? ga1 : ga0, gb = rw ? gb1 : gb0;
            if (vld) {
              float* P_ = &E.SCP[row][h][0];
              if (ch == 0) {
                P_[0] = gs;
                P_[1] = gr;
                P_[2] = ce * svr * inv_nc;
                P_[3] = ce * sv  * inv_nc;
              } else {
                P_[4] = gs;
                P_[5] = gr;
              }
            }
            E.GCE[row][cw] = vld ? (ga * sv + gb * svr) * inv_nc : 0.f;
          }
        }
      }

#if PREC >= 2
      uint32_t ga_pk[MT][2][4];
#else
      float GWr[MT][4][2][2];
#endif
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int r0 = mt * 16 + g, r1 = r0 + 8;
        const int4 pi0 = S.pi[r0], pi1 = S.pi[r1];
        const float gs0 = gs_m[mt][0], gr0 = gr_m[mt][0];
        const float gs1 = gs_m[mt][1], gr1 = gr_m[mt][1];
#if QKV16
        {
          uint32_t ae[4], ao[4], be[4], bo[4];
          b_load_qk_pair_f16(qk_base + (size_t)pi0.x * (2 * F),
                             qk_base + (size_t)pi0.y * (2 * F), tig, ae, ao, be, bo);
#pragma unroll
          for (int ntl = 0; ntl < 4; ++ntl) {
            const float2 fae = __half22float2(*reinterpret_cast<const __half2*>(&ae[ntl]));
            const float2 fao = __half22float2(*reinterpret_cast<const __half2*>(&ao[ntl]));
            const float2 fbe = __half22float2(*reinterpret_cast<const __half2*>(&be[ntl]));
            const float2 fbo = __half22float2(*reinterpret_cast<const __half2*>(&bo[ntl]));
            const float gw00 = fmaf(gs0, fae.x * fbe.y, gr0 * fbe.x * fae.y);
            const float gw01 = fmaf(gs0, fao.x * fbo.y, gr0 * fbo.x * fao.y);
#if PREC >= 2
            ga_pk[mt][ntl >> 1][(ntl & 1) * 2 + 0] = b_pack16(gw00 * GWR_SCALE, gw01 * GWR_SCALE);
#else
            GWr[mt][ntl][0][0] = gw00; GWr[mt][ntl][0][1] = gw01;
#endif
          }
          if (__all_sync(0xffffffff, pi1.x == pi0.x)) {
            b_load_qk_head_f16(qk_base + (size_t)pi1.y * (2 * F), tig, be, bo);
          } else {
            b_load_qk_pair_f16(qk_base + (size_t)pi1.x * (2 * F),
                               qk_base + (size_t)pi1.y * (2 * F), tig, ae, ao, be, bo);
          }
#pragma unroll
          for (int ntl = 0; ntl < 4; ++ntl) {
            const float2 fae = __half22float2(*reinterpret_cast<const __half2*>(&ae[ntl]));
            const float2 fao = __half22float2(*reinterpret_cast<const __half2*>(&ao[ntl]));
            const float2 fbe = __half22float2(*reinterpret_cast<const __half2*>(&be[ntl]));
            const float2 fbo = __half22float2(*reinterpret_cast<const __half2*>(&bo[ntl]));
            const float gw10 = fmaf(gs1, fae.x * fbe.y, gr1 * fbe.x * fae.y);
            const float gw11 = fmaf(gs1, fao.x * fbo.y, gr1 * fbo.x * fao.y);
#if PREC >= 2
            ga_pk[mt][ntl >> 1][(ntl & 1) * 2 + 1] = b_pack16(gw10 * GWR_SCALE, gw11 * GWR_SCALE);
#else
            GWr[mt][ntl][1][0] = gw10; GWr[mt][ntl][1][1] = gw11;
#endif
          }
        }
#else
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
            const float gw00 = fmaf(gs0, fa0.x * fb0.y, gr0 * fb0.x * fa0.y);
            const float gw01 = fmaf(gs0, fa0.z * fb0.w, gr0 * fb0.z * fa0.w);
            const float gw10 = fmaf(gs1, fa0.x * fb1.y, gr1 * fb1.x * fa0.y);
            const float gw11 = fmaf(gs1, fa0.z * fb1.w, gr1 * fb1.z * fa0.w);
#if PREC >= 2
            ga_pk[mt][ntl >> 1][(ntl & 1) * 2 + 0] = b_pack16(gw00 * GWR_SCALE, gw01 * GWR_SCALE);
            ga_pk[mt][ntl >> 1][(ntl & 1) * 2 + 1] = b_pack16(gw10 * GWR_SCALE, gw11 * GWR_SCALE);
#else
            GWr[mt][ntl][0][0] = gw00; GWr[mt][ntl][0][1] = gw01;
            GWr[mt][ntl][1][0] = gw10; GWr[mt][ntl][1][1] = gw11;
#endif
          }
        } else {
          const float* qa1_p = qk_base + (size_t)pi1.x * (2 * F) + 4 * tig;
#pragma unroll
          for (int ntl = 0; ntl < 4; ++ntl) {
            const int off_f = ntl * 16;
            const float4 fa0 = __ldg(reinterpret_cast<const float4*>(qa0_p + off_f));
            const float4 fb0 = __ldg(reinterpret_cast<const float4*>(qb0_p + off_f));
            const float gw00 = fmaf(gs0, fa0.x * fb0.y, gr0 * fb0.x * fa0.y);
            const float gw01 = fmaf(gs0, fa0.z * fb0.w, gr0 * fb0.z * fa0.w);
#if PREC >= 2
            ga_pk[mt][ntl >> 1][(ntl & 1) * 2 + 0] = b_pack16(gw00 * GWR_SCALE, gw01 * GWR_SCALE);
#else
            GWr[mt][ntl][0][0] = gw00; GWr[mt][ntl][0][1] = gw01;
#endif
          }
#pragma unroll
          for (int ntl = 0; ntl < 4; ++ntl) {
            const int off_f = ntl * 16;
            const float4 fa1 = __ldg(reinterpret_cast<const float4*>(qa1_p + off_f));
            const float4 fb1 = __ldg(reinterpret_cast<const float4*>(qb1_p + off_f));
            const float gw10 = fmaf(gs1, fa1.x * fb1.y, gr1 * fb1.x * fa1.y);
            const float gw11 = fmaf(gs1, fa1.z * fb1.w, gr1 * fb1.z * fa1.w);
#if PREC >= 2
            ga_pk[mt][ntl >> 1][(ntl & 1) * 2 + 1] = b_pack16(gw10 * GWR_SCALE, gw11 * GWR_SCALE);
#else
            GWr[mt][ntl][1][0] = gw10; GWr[mt][ntl][1][1] = gw11;
#endif
          }
        }
#endif
      }

#if PREC >= 2
      // Tensor-Core WA^T contraction: replaces 512 WA SMEM loads + 1024 FMAs + 32 shfl_xor
      // AND cuts register pressure by 24 regs (gc_acc[MT][4] = 8 regs vs gc[MT][2][8] = 32 regs)!
      float gc_acc[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int j = 0; j < 4; ++j) gc_acc[mt][j] = 0.f;
#pragma unroll 1
      for (int nh0 = 0; nh0 < SH; nh0 += 16) {
        float gz[MT][2][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int j = 0; j < 4; ++j) gz[mt][nt][j] = 0.f;
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
          uint32_t bfrag[2][2];
          b_ldm_b2_16_trans(bfrag, Bc + (h * 32 + kt * 16) * KD_STR + nh0, KD_STR, lane);
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            b_mma16(gz[mt][0], ga_pk[mt][kt], bfrag[0][0], bfrag[0][1]);
            b_mma16(gz[mt][1], ga_pk[mt][kt], bfrag[1][0], bfrag[1][1]);
          }
        }
        uint32_t wb0, wb1;
        b_ldm_b1_16(wb0, wb1, &WA_sm[cl][0][nh0], SH + 8, lane);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int r0 = mt * 16 + g, r1 = r0 + 8;
          const int k0 = nh0 + 2 * tig, k1 = nh0 + 8 + 2 * tig;
#if PREC == 3 && NCH_B == 2
          const float2 z00 = __half22float2(*reinterpret_cast<const __half2*>(&S.DZ[cl][r0][k0]));
          const float2 z10 = __half22float2(*reinterpret_cast<const __half2*>(&S.DZ[cl][r1][k0]));
          const float2 z01 = __half22float2(*reinterpret_cast<const __half2*>(&S.DZ[cl][r0][k1]));
          const float2 z11 = __half22float2(*reinterpret_cast<const __half2*>(&S.DZ[cl][r1][k1]));
#elif PREC == 2 && NCH_B == 2
          const float2 z00 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&S.DZ[cl][r0][k0]));
          const float2 z10 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&S.DZ[cl][r1][k0]));
          const float2 z01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&S.DZ[cl][r0][k1]));
          const float2 z11 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&S.DZ[cl][r1][k1]));
#else
          const float2 z00 = *reinterpret_cast<const float2*>(&S.DZ[cl][r0][k0]);
          const float2 z10 = *reinterpret_cast<const float2*>(&S.DZ[cl][r1][k0]);
          const float2 z01 = *reinterpret_cast<const float2*>(&S.DZ[cl][r0][k1]);
          const float2 z11 = *reinterpret_cast<const float2*>(&S.DZ[cl][r1][k1]);
#endif
          uint32_t va[4];
          va[0] = b_pack16(gz[mt][0][0] * z00.x, gz[mt][0][1] * z00.y);
          va[1] = b_pack16(gz[mt][0][2] * z10.x, gz[mt][0][3] * z10.y);
          va[2] = b_pack16(gz[mt][1][0] * z01.x, gz[mt][1][1] * z01.y);
          va[3] = b_pack16(gz[mt][1][2] * z11.x, gz[mt][1][3] * z11.y);
          b_mma16(gc_acc[mt], va, wb0, wb1);
        }
      }

      float grr[MT][2];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) { grr[mt][0] = 0.f; grr[mt][1] = 0.f; }
#pragma unroll 1
      for (int r_off = 0; r_off < R; r_off += 16) {
        float gu[MT][2][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int j = 0; j < 4; ++j) gu[mt][nt][j] = 0.f;
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
          uint32_t bfrag[2][2];
          b_ldm_b2_16_trans(bfrag, Bc + (h * 32 + kt * 16) * KD_STR + SH + r_off, KD_STR, lane);
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            b_mma16(gu[mt][0], ga_pk[mt][kt], bfrag[0][0], bfrag[0][1]);
            b_mma16(gu[mt][1], ga_pk[mt][kt], bfrag[1][0], bfrag[1][1]);
          }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int r0 = mt * 16 + g, r1 = r0 + 8;
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
            const int rc_i = r_off + nt * 8 + 2 * tig;
            const float2 du0 = *reinterpret_cast<const float2*>(&S.DU[cl][r0][rc_i]);
            const float2 du1 = *reinterpret_cast<const float2*>(&S.DU[cl][r1][rc_i]);
            grr[mt][0] = fmaf(gu[mt][nt][0], du0.x, fmaf(gu[mt][nt][1], du0.y, grr[mt][0]));
            grr[mt][1] = fmaf(gu[mt][nt][2], du1.x, fmaf(gu[mt][nt][3], du1.y, grr[mt][1]));
          }
        }
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int r0 = mt * 16 + g, r1 = r0 + 8;
        grr[mt][0] += __shfl_xor_sync(0xffffffff, grr[mt][0], 1);
        grr[mt][0] += __shfl_xor_sync(0xffffffff, grr[mt][0], 2);
        grr[mt][1] += __shfl_xor_sync(0xffffffff, grr[mt][1], 1);
        grr[mt][1] += __shfl_xor_sync(0xffffffff, grr[mt][1], 2);
        if (tig == 0) {
          E.GRR[r0][cw] = ((vld_mask >> (mt * 2 + 0)) & 1u) ? (grr[mt][0] * INV_GWR_SCALE) : 0.f;
          E.GRR[r1][cw] = ((vld_mask >> (mt * 2 + 1)) & 1u) ? (grr[mt][1] * INV_GWR_SCALE) : 0.f;
        }
        if (2 * tig < NH) {
          *reinterpret_cast<float2*>(&E.GCD[cw][r0][2 * tig]) =
              make_float2(gc_acc[mt][0] * INV_GWR_SCALE, gc_acc[mt][1] * INV_GWR_SCALE);
          *reinterpret_cast<float2*>(&E.GCD[cw][r1][2 * tig]) =
              make_float2(gc_acc[mt][2] * INV_GWR_SCALE, gc_acc[mt][3] * INV_GWR_SCALE);
        }
      }
#else
      // TF32 path (PREC=0/1)
      {
        float dcf[MT][4][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int ntl = 0; ntl < 4; ++ntl)
#pragma unroll
            for (int j = 0; j < 4; ++j) dcf[mt][ntl][j] = 0.f;
#pragma unroll 1
        for (int kt = 0; kt < R / 8; ++kt) {
          uint32_t braw[2][2][2], bh[4][2];
#if PREC == 0
          uint32_t bl[4][2];
#endif
#pragma unroll
          for (int half = 0; half < 2; ++half)
            ldm_b2(braw[half], Bvc + (h * 32 + half * 16) * BVW + kt * 8, BVW, lane);
#pragma unroll
          for (int ntl = 0; ntl < 4; ++ntl)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const float v = __uint_as_float(braw[ntl >> 1][ntl & 1][j]);
              bh[ntl][j] = tf32(v);
#if PREC == 0
              bl[ntl][j] = tlo(v - __uint_as_float(bh[ntl][j]));
#endif
            }
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            uint32_t araw[4], ahi[4];
#if PREC == 0
            uint32_t alo[4];
#endif
            ldm_a(araw, &S.DU[cl][mt * 16][kt * 8], R + 4, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const float v = __uint_as_float(araw[j]);
              ahi[j] = tf32(v);
#if PREC == 0
              alo[j] = tlo(v - __uint_as_float(ahi[j]));
#endif
            }
#pragma unroll
            for (int ntl = 0; ntl < 4; ++ntl) {
#if PREC == 0
              mma(dcf[mt][ntl], alo, bh[ntl][0], bh[ntl][1]);
              mma(dcf[mt][ntl], ahi, bl[ntl][0], bl[ntl][1]);
#endif
              mma(dcf[mt][ntl], ahi, bh[ntl][0], bh[ntl][1]);
            }
          }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int r0 = mt * 16 + g, r1 = r0 + 8;
          float gq0 = 0.f, gq1 = 0.f;
#pragma unroll
          for (int ntl = 0; ntl < 4; ++ntl) {
            gq0 = fmaf(GWr[mt][ntl][0][0], dcf[mt][ntl][0], fmaf(GWr[mt][ntl][0][1], dcf[mt][ntl][1], gq0));
            gq1 = fmaf(GWr[mt][ntl][1][0], dcf[mt][ntl][2], fmaf(GWr[mt][ntl][1][1], dcf[mt][ntl][3], gq1));
          }
          gq0 += __shfl_xor_sync(0xffffffff, gq0, 1); gq0 += __shfl_xor_sync(0xffffffff, gq0, 2);
          gq1 += __shfl_xor_sync(0xffffffff, gq1, 1); gq1 += __shfl_xor_sync(0xffffffff, gq1, 2);
          if (tig == 0) {
            E.GRR[r0][cw] = ((vld_mask >> (mt * 2 + 0)) & 1u) ? gq0 : 0.f;
            E.GRR[r1][cw] = ((vld_mask >> (mt * 2 + 1)) & 1u) ? gq1 : 0.f;
          }
        }
      }
      float gc[MT][2][NH];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int d = 0; d < NH; ++d) { gc[mt][0][d] = 0.f; gc[mt][1][d] = 0.f; }
#pragma unroll 1
      for (int nh0 = 0; nh0 < SH; nh0 += 32) {
        float gz[MT][4][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int j = 0; j < 4; ++j) gz[mt][nt][j] = 0.f;
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
          uint32_t wraw[2][2][2], bh[4][2];
#if PREC == 0
          uint32_t bl[4][2];
#endif
#pragma unroll
          for (int half = 0; half < 2; ++half)
            ldm_b2(wraw[half], Bwc + (nh0 + half * 16) * BSW + h * 32 + kt * 8, BSW, lane);
#pragma unroll
          for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const float v = __uint_as_float(wraw[nt >> 1][nt & 1][j]);
              bh[nt][j] = tf32(v);
#if PREC == 0
              bl[nt][j] = tlo(v - __uint_as_float(bh[nt][j]));
#endif
            }
          const bool odd = tig & 1;
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const float x00 = __shfl_sync(0xffffffff, GWr[mt][kt][0][0], src0);
            const float x01 = __shfl_sync(0xffffffff, GWr[mt][kt][0][1], src0);
            const float x10 = __shfl_sync(0xffffffff, GWr[mt][kt][1][0], src0);
            const float x11 = __shfl_sync(0xffffffff, GWr[mt][kt][1][1], src0);
            const float y00 = __shfl_sync(0xffffffff, GWr[mt][kt][0][0], src1);
            const float y01 = __shfl_sync(0xffffffff, GWr[mt][kt][0][1], src1);
            const float y10 = __shfl_sync(0xffffffff, GWr[mt][kt][1][0], src1);
            const float y11 = __shfl_sync(0xffffffff, GWr[mt][kt][1][1], src1);
            const float av[4] = {odd ? x01 : x00, odd ? x11 : x10, odd ? y01 : y00, odd ? y11 : y10};
            uint32_t ahi[4];
#if PREC == 0
            uint32_t alo[4];
#endif
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              ahi[j] = tf32(av[j]);
#if PREC == 0
              alo[j] = tlo(av[j] - __uint_as_float(ahi[j]));
#endif
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
#if PREC == 0
              mma(gz[mt][nt], alo, bh[nt][0], bh[nt][1]);
              mma(gz[mt][nt], ahi, bl[nt][0], bl[nt][1]);
#endif
              mma(gz[mt][nt], ahi, bh[nt][0], bh[nt][1]);
            }
          }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int r0 = mt * 16 + g, r1 = r0 + 8;
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const int k = nh0 + nt * 8 + 2 * tig;
            const float2 z0 = *reinterpret_cast<const float2*>(&S.DZ[cl][r0][k]);
            const float2 z1 = *reinterpret_cast<const float2*>(&S.DZ[cl][r1][k]);
            const float v00 = gz[mt][nt][0] * z0.x, v01 = gz[mt][nt][1] * z0.y;
            const float v10 = gz[mt][nt][2] * z1.x, v11 = gz[mt][nt][3] * z1.y;
#pragma unroll
            for (int d = 0; d < NH; ++d) {
              gc[mt][0][d] = fmaf(v00, WA[cl][d][k], fmaf(v01, WA[cl][d][k + 1], gc[mt][0][d]));
              gc[mt][1][d] = fmaf(v10, WA[cl][d][k], fmaf(v11, WA[cl][d][k + 1], gc[mt][1][d]));
            }
          }
        }
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int r0 = mt * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int d = 0; d < NH; ++d) {
          gc[mt][0][d] += __shfl_xor_sync(0xffffffff, gc[mt][0][d], 1);
          gc[mt][0][d] += __shfl_xor_sync(0xffffffff, gc[mt][0][d], 2);
          gc[mt][1][d] += __shfl_xor_sync(0xffffffff, gc[mt][1][d], 1);
          gc[mt][1][d] += __shfl_xor_sync(0xffffffff, gc[mt][1][d], 2);
        }
        if (tig == 0) {
#pragma unroll
          for (int d = 0; d < NH; d += 4) {
            *reinterpret_cast<float4*>(&E.GCD[cw][r0][d]) = make_float4(
                gc[mt][0][d], gc[mt][0][d + 1], gc[mt][0][d + 2], gc[mt][0][d + 3]);
            *reinterpret_cast<float4*>(&E.GCD[cw][r1][d]) = make_float4(
                gc[mt][1][d], gc[mt][1][d + 1], gc[mt][1][d + 2], gc[mt][1][d + 3]);
          }
        }
      }
#endif

      bar_sync(6, NCW * 32);
      b3_epilogue(p, S, E, t, P, cw, lane, ch0, tile_of(i + NST) < tiles, 1 + NST + s);
      bar_sync(6, NCW * 32);
    }
  }
}

// ===================================================================================== //
// 2. bwd_gather_v3: 8-lanes/head x 4-elem vectorized loads!

#endif

// ===================================================================================== //
// Shared Vectorized BwdGather + FFI Handlers
// ===================================================================================== //
struct GatherParams {
  const qkv_t *__restrict__ qk1, *__restrict__ qk2, *__restrict__ gdx;
  const wst_t *__restrict__ Wst;
  const sc_t *__restrict__ SC_pair;
  const gfv_t *__restrict__ GFV_pair;
  const float *__restrict__ gev_in, *__restrict__ f_in;
  const int *__restrict__ nbr, *__restrict__ cnt, *__restrict__ PIDX, *__restrict__ row0;
  float *__restrict__ gq1, *__restrict__ gk1, *__restrict__ gv1, *__restrict__ gq2, *__restrict__ gk2;
  float *__restrict__ gev_out, *__restrict__ f_out;
  int n, K, nl, pmax, local, KS, halo_H, local_ev;
};

constexpr int GW_BWD = 8;
#ifndef GSPLIT
#define GSPLIT 2
#endif
constexpr int HSPLIT_B = NH / 4;
constexpr int WPA_B = GSPLIT * HSPLIT_B;
static_assert(GW_BWD % WPA_B == 0, "whole atoms per block");
#ifndef GUNROLL
#define GUNROLL 2
#endif
#ifndef GMINBLK
#define GMINBLK 2
#endif

__global__ void __launch_bounds__(GW_BWD * 32, GMINBLK) bwd_gather(GatherParams p) {
  // Single-barrier reduction buffer (GSPLIT==2: only part==1 writes -> 10.75 KB SMEM, 1 __syncthreads!)
  __shared__ float red[GSPLIT == 2 ? (GW_BWD / 2) : GW_BWD][GSPLIT == 2 ? 5 : 1][32][4];
  __shared__ float reds[GSPLIT == 2 ? (GW_BWD / 2) : GW_BWD][32];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int part = warp % GSPLIT, hw = (warp / GSPLIT) % HSPLIT_B;
  const int h_loc = lane >> 3, f_loc = (lane & 7) * 4, sc_g = lane & 7;
  const int h = hw * 4 + h_loc, f_base = h * 32 + f_loc;
  const int r0 = p.row0[0], al = (blockIdx.x * GW_BWD + warp) / WPA_B, a = r0 + al;
  const bool live = a >= p.row0[1] && al < p.nl && a < p.n;
  const int n_a = live ? min(p.cnt[a], p.K) : 0;

  if (p.local && part == 0 && a < p.row0[1]) {
    const size_t o = (size_t)al * F + f_base;
    const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
    *reinterpret_cast<float4*>(p.gq1 + o) = z4; *reinterpret_cast<float4*>(p.gk1 + o) = z4;
    *reinterpret_cast<float4*>(p.gv1 + o) = z4; *reinterpret_cast<float4*>(p.gq2 + o) = z4;
    *reinterpret_cast<float4*>(p.gk2 + o) = z4;
  }

  float acc[5][4];
#pragma unroll
  for (int i = 0; i < 5; ++i)
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[i][k] = 0.f;
  static_assert(GMS == HSPLIT_B, "GMS == HSPLIT_B (1 for NH=4, 2 for NH=8)");
  const int my_m = hw * 32 + lane;
  const bool my_m_valid = (my_m < M + NFW);
  float sv = 0.f;

  const size_t nrow = (size_t)(p.halo_H ? al : a) * p.K, srow = (size_t)al * p.K;
  const int sc_off = h * 8 + sc_g, sh_base = h_loc * 8;

  auto step_slot = [&](int b, int pq, bool rev, float sc_l) {
    const wst_t* wh = p.Wst + (size_t)pq * (2 * F) + h * 64 + f_loc;
    const float4 w1 = b_load_wst4(wh), w2 = b_load_wst4(wh + 32);
    float q1[4], k1[4], q2[4], k2[4];
    b_load_qk4(p.qk1 + (size_t)b * (2 * F) + f_base * 2, q1, k1);
    b_load_qk4(p.qk2 + (size_t)b * (2 * F) + f_base * 2, q2, k2);
    const float4 gx = b_load_qkv4(p.gdx + (size_t)b * F + f_base);
    float gfv_v = 0.f;
    if (my_m_valid) {
      const gfv_t* gp0 = p.GFV_pair + (size_t)pq * GFVS + my_m;
      gfv_v = b_load_gfv1(gp0);
      if constexpr (NCH_B == 1) gfv_v += b_load_gfv1(gp0 + (size_t)p.pmax * GFVS);
    }
    const float gs1 = __shfl_sync(0xffffffff, sc_l, sh_base + 0);
    const float gr1 = __shfl_sync(0xffffffff, sc_l, sh_base + 1);
    const float svr = __shfl_sync(0xffffffff, sc_l, sh_base + 2);
    const float svf = __shfl_sync(0xffffffff, sc_l, sh_base + 3);
    const float gs2 = __shfl_sync(0xffffffff, sc_l, sh_base + 4);
    const float gr2 = __shfl_sync(0xffffffff, sc_l, sh_base + 5);
    const float s0 = rev ? gr1 : gs1, s1 = rev ? gs1 : gr1, s2 = rev ? svf : svr;
    const float s3 = rev ? gr2 : gs2, s4 = rev ? gs2 : gr2;
    const float sw1[4] = {w1.x, w1.y, w1.z, w1.w}, sw2[4] = {w2.x, w2.y, w2.z, w2.w};
    const float sgx[4] = {gx.x, gx.y, gx.z, gx.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[0][i] = fmaf(s0 * sw1[i], k1[i], acc[0][i]);
      acc[1][i] = fmaf(s1 * sw1[i], q1[i], acc[1][i]);
      acc[2][i] = fmaf(s2,          sgx[i], acc[2][i]);
      acc[3][i] = fmaf(s3 * sw2[i], k2[i], acc[3][i]);
      acc[4][i] = fmaf(s4 * sw2[i], q2[i], acc[4][i]);
    }
    if (my_m_valid) sv = fmaf((rev && my_m < M + 3) ? -1.f : 1.f, gfv_v, sv);
  };

#if QKV16 && (WST_FMT == 1)
  struct GatherRaw {
    uint2 w1, w2, gx;
    uint4 qk1, qk2;
    float gfv;
  };
  auto load_raw = [&](int b, int pq, GatherRaw& r) {
    const wst_t* wh = p.Wst + (size_t)pq * (2 * F) + h * 64 + f_loc;
#ifdef GATHER_LDCS
    r.w1 = __ldcs(reinterpret_cast<const uint2*>(wh));
    r.w2 = __ldcs(reinterpret_cast<const uint2*>(wh + 32));
#else
    r.w1 = __ldg(reinterpret_cast<const uint2*>(wh));
    r.w2 = __ldg(reinterpret_cast<const uint2*>(wh + 32));
#endif
    r.qk1 = __ldg(reinterpret_cast<const uint4*>(p.qk1 + (size_t)b * (2 * F) + f_base * 2));
    r.qk2 = __ldg(reinterpret_cast<const uint4*>(p.qk2 + (size_t)b * (2 * F) + f_base * 2));
    r.gx  = __ldg(reinterpret_cast<const uint2*>(p.gdx + (size_t)b * F + f_base));
    r.gfv = 0.f;
    if (my_m_valid) {
      const gfv_t* gp0 = p.GFV_pair + (size_t)pq * GFVS + my_m;
#ifdef GATHER_LDCS
      r.gfv = __ldcs(gp0);
      if constexpr (NCH_B == 1) r.gfv += __ldcs(gp0 + (size_t)p.pmax * GFVS);
#else
      r.gfv = b_load_gfv1(gp0);
      if constexpr (NCH_B == 1) r.gfv += b_load_gfv1(gp0 + (size_t)p.pmax * GFVS);
#endif
    }
  };
  auto fma_raw = [&](const GatherRaw& r, bool rev, float sc_l) {
    const float gs1 = __shfl_sync(0xffffffff, sc_l, sh_base + 0);
    const float gr1 = __shfl_sync(0xffffffff, sc_l, sh_base + 1);
    const float svr = __shfl_sync(0xffffffff, sc_l, sh_base + 2);
    const float svf = __shfl_sync(0xffffffff, sc_l, sh_base + 3);
    const float gs2 = __shfl_sync(0xffffffff, sc_l, sh_base + 4);
    const float gr2 = __shfl_sync(0xffffffff, sc_l, sh_base + 5);
    const float s0 = rev ? gr1 : gs1, s1 = rev ? gs1 : gr1, s2 = rev ? svf : svr;
    const float s3 = rev ? gr2 : gs2, s4 = rev ? gs2 : gr2;
    {
      const float2 w10 = __half22float2(*reinterpret_cast<const __half2*>(&r.w1.x));
      const float2 w11 = __half22float2(*reinterpret_cast<const __half2*>(&r.w1.y));
      const float2 qk10 = __half22float2(*reinterpret_cast<const __half2*>(&r.qk1.x));
      const float2 qk11 = __half22float2(*reinterpret_cast<const __half2*>(&r.qk1.y));
      const float2 qk12 = __half22float2(*reinterpret_cast<const __half2*>(&r.qk1.z));
      const float2 qk13 = __half22float2(*reinterpret_cast<const __half2*>(&r.qk1.w));
      acc[0][0] = fmaf(s0 * w10.x, qk10.y, acc[0][0]); acc[1][0] = fmaf(s1 * w10.x, qk10.x, acc[1][0]);
      acc[0][1] = fmaf(s0 * w10.y, qk11.y, acc[0][1]); acc[1][1] = fmaf(s1 * w10.y, qk11.x, acc[1][1]);
      acc[0][2] = fmaf(s0 * w11.x, qk12.y, acc[0][2]); acc[1][2] = fmaf(s1 * w11.x, qk12.x, acc[1][2]);
      acc[0][3] = fmaf(s0 * w11.y, qk13.y, acc[0][3]); acc[1][3] = fmaf(s1 * w11.y, qk13.x, acc[1][3]);
    }
    {
      const float2 gx0 = __half22float2(*reinterpret_cast<const __half2*>(&r.gx.x));
      const float2 gx1 = __half22float2(*reinterpret_cast<const __half2*>(&r.gx.y));
      acc[2][0] = fmaf(s2, gx0.x, acc[2][0]); acc[2][1] = fmaf(s2, gx0.y, acc[2][1]);
      acc[2][2] = fmaf(s2, gx1.x, acc[2][2]); acc[2][3] = fmaf(s2, gx1.y, acc[2][3]);
    }
    {
      const float2 w20 = __half22float2(*reinterpret_cast<const __half2*>(&r.w2.x));
      const float2 w21 = __half22float2(*reinterpret_cast<const __half2*>(&r.w2.y));
      const float2 qk20 = __half22float2(*reinterpret_cast<const __half2*>(&r.qk2.x));
      const float2 qk21 = __half22float2(*reinterpret_cast<const __half2*>(&r.qk2.y));
      const float2 qk22 = __half22float2(*reinterpret_cast<const __half2*>(&r.qk2.z));
      const float2 qk23 = __half22float2(*reinterpret_cast<const __half2*>(&r.qk2.w));
      acc[3][0] = fmaf(s3 * w20.x, qk20.y, acc[3][0]); acc[4][0] = fmaf(s4 * w20.x, qk20.x, acc[4][0]);
      acc[3][1] = fmaf(s3 * w20.y, qk21.y, acc[3][1]); acc[4][1] = fmaf(s4 * w20.y, qk21.x, acc[4][1]);
      acc[3][2] = fmaf(s3 * w21.x, qk22.y, acc[3][2]); acc[4][2] = fmaf(s4 * w21.x, qk22.x, acc[4][2]);
      acc[3][3] = fmaf(s3 * w21.y, qk23.y, acc[3][3]); acc[4][3] = fmaf(s4 * w21.y, qk23.x, acc[4][3]);
    }
    if (my_m_valid) sv = fmaf((rev && my_m < M + 3) ? -1.f : 1.f, r.gfv, sv);
  };
#endif

  int c = part;
#pragma unroll 1
  for (; c + (GUNROLL - 1) * GSPLIT < n_a; c += GUNROLL * GSPLIT) {
    const size_t slot0 = srow + c;
    int b[GUNROLL], pq[GUNROLL];
    bool rev[GUNROLL];
    float sc_l[GUNROLL];
#pragma unroll
    for (int u = 0; u < GUNROLL; ++u) {
      const size_t slu = slot0 + u * GSPLIT;
      b[u] = p.halo_H ? __ldg(p.nbr + nrow + c + u * GSPLIT) : edge_atom(__ldg(p.nbr + nrow + c + u * GSPLIT), p.KS);
      const int p_raw = __ldg(p.PIDX + slu);
      rev[u] = (p_raw < 0); pq[u] = rev[u] ? ~p_raw : p_raw;
      sc_l[u] = (sc_g < 6) ? b_load_sc1(p.SC_pair + (size_t)pq[u] * NSCP + sc_off) : 0.f;
    }
#if QKV16 && (WST_FMT == 1)
    GatherRaw raw[GUNROLL];
#pragma unroll
    for (int u = 0; u < GUNROLL; ++u) load_raw(b[u], pq[u], raw[u]);
#pragma unroll
    for (int u = 0; u < GUNROLL; ++u) fma_raw(raw[u], rev[u], sc_l[u]);
#elif !QKV16
    // 3-phase split (ch1 -> gx -> ch2+gfv) with streaming __ldcs on Wst/SC/GFV:
    // keeps peak live regs <= 80 (ZERO register spills at GMINBLK=3) and keeps qk1/qk2/gdx hot in L2!
    {
#if WST_FMT == 1
      uint2 w1r[GUNROLL];
#else
      float4 w1r[GUNROLL];
#endif
      float4 qk1a[GUNROLL], qk1b[GUNROLL];
#pragma unroll
      for (int u = 0; u < GUNROLL; ++u) {
        const wst_t* wh = p.Wst + (size_t)pq[u] * (2 * F) + h * 64 + f_loc;
#if WST_FMT == 1
        w1r[u] = __ldcs(reinterpret_cast<const uint2*>(wh));
#else
        w1r[u] = __ldcs(reinterpret_cast<const float4*>(wh));
#endif
        const float* p1 = p.qk1 + (size_t)b[u] * (2 * F) + f_base * 2;
        qk1a[u] = __ldg(reinterpret_cast<const float4*>(p1));
        qk1b[u] = __ldg(reinterpret_cast<const float4*>(p1 + 4));
      }
#pragma unroll
      for (int u = 0; u < GUNROLL; ++u) {
        const float gs1 = __shfl_sync(0xffffffff, sc_l[u], sh_base + 0);
        const float gr1 = __shfl_sync(0xffffffff, sc_l[u], sh_base + 1);
        const float s0 = rev[u] ? gr1 : gs1, s1 = rev[u] ? gs1 : gr1;
#if WST_FMT == 1
        const float2 w10 = __half22float2(*reinterpret_cast<const __half2*>(&w1r[u].x));
        const float2 w11 = __half22float2(*reinterpret_cast<const __half2*>(&w1r[u].y));
#else
        const float2 w10 = make_float2(w1r[u].x, w1r[u].y), w11 = make_float2(w1r[u].z, w1r[u].w);
#endif
        acc[0][0] = fmaf(s0 * w10.x, qk1a[u].y, acc[0][0]); acc[1][0] = fmaf(s1 * w10.x, qk1a[u].x, acc[1][0]);
        acc[0][1] = fmaf(s0 * w10.y, qk1a[u].w, acc[0][1]); acc[1][1] = fmaf(s1 * w10.y, qk1a[u].z, acc[1][1]);
        acc[0][2] = fmaf(s0 * w11.x, qk1b[u].y, acc[0][2]); acc[1][2] = fmaf(s1 * w11.x, qk1b[u].x, acc[1][2]);
        acc[0][3] = fmaf(s0 * w11.y, qk1b[u].w, acc[0][3]); acc[1][3] = fmaf(s1 * w11.y, qk1b[u].z, acc[1][3]);
      }
    }
    {
      float4 gxr[GUNROLL];
#pragma unroll
      for (int u = 0; u < GUNROLL; ++u) {
        gxr[u] = __ldg(reinterpret_cast<const float4*>(p.gdx + (size_t)b[u] * F + f_base));
      }
#pragma unroll
      for (int u = 0; u < GUNROLL; ++u) {
        const float svr = __shfl_sync(0xffffffff, sc_l[u], sh_base + 2);
        const float svf = __shfl_sync(0xffffffff, sc_l[u], sh_base + 3);
        const float s2 = rev[u] ? svf : svr;
        acc[2][0] = fmaf(s2, gxr[u].x, acc[2][0]); acc[2][1] = fmaf(s2, gxr[u].y, acc[2][1]);
        acc[2][2] = fmaf(s2, gxr[u].z, acc[2][2]); acc[2][3] = fmaf(s2, gxr[u].w, acc[2][3]);
      }
    }
    {
#if WST_FMT == 1
      uint2 w2r[GUNROLL];
#else
      float4 w2r[GUNROLL];
#endif
      float4 qk2a[GUNROLL], qk2b[GUNROLL];
      float gfvr[GUNROLL];
#pragma unroll
      for (int u = 0; u < GUNROLL; ++u) {
        const wst_t* wh = p.Wst + (size_t)pq[u] * (2 * F) + h * 64 + f_loc;
#if WST_FMT == 1
        w2r[u] = __ldcs(reinterpret_cast<const uint2*>(wh + 32));
#else
        w2r[u] = __ldcs(reinterpret_cast<const float4*>(wh + 32));
#endif
        const float* p2 = p.qk2 + (size_t)b[u] * (2 * F) + f_base * 2;
        qk2a[u] = __ldg(reinterpret_cast<const float4*>(p2));
        qk2b[u] = __ldg(reinterpret_cast<const float4*>(p2 + 4));
        float gv = 0.f;
        if (my_m_valid) {
          const gfv_t* gp0 = p.GFV_pair + (size_t)pq[u] * GFVS + my_m;
          gv = b_load_gfv1(gp0);
          if constexpr (NCH_B == 1) gv += b_load_gfv1(gp0 + (size_t)p.pmax * GFVS);
        }
        gfvr[u] = gv;
      }
#pragma unroll
      for (int u = 0; u < GUNROLL; ++u) {
        const float gs2 = __shfl_sync(0xffffffff, sc_l[u], sh_base + 4);
        const float gr2 = __shfl_sync(0xffffffff, sc_l[u], sh_base + 5);
        const float s3 = rev[u] ? gr2 : gs2, s4 = rev[u] ? gs2 : gr2;
#if WST_FMT == 1
        const float2 w20 = __half22float2(*reinterpret_cast<const __half2*>(&w2r[u].x));
        const float2 w21 = __half22float2(*reinterpret_cast<const __half2*>(&w2r[u].y));
#else
        const float2 w20 = make_float2(w2r[u].x, w2r[u].y), w21 = make_float2(w2r[u].z, w2r[u].w);
#endif
        acc[3][0] = fmaf(s3 * w20.x, qk2a[u].y, acc[3][0]); acc[4][0] = fmaf(s4 * w20.x, qk2a[u].x, acc[4][0]);
        acc[3][1] = fmaf(s3 * w20.y, qk2a[u].w, acc[3][1]); acc[4][1] = fmaf(s4 * w20.y, qk2a[u].z, acc[4][1]);
        acc[3][2] = fmaf(s3 * w21.x, qk2b[u].y, acc[3][2]); acc[4][2] = fmaf(s4 * w21.x, qk2b[u].x, acc[4][2]);
        acc[3][3] = fmaf(s3 * w21.y, qk2b[u].w, acc[3][3]); acc[4][3] = fmaf(s4 * w21.y, qk2b[u].z, acc[4][3]);
        if (my_m_valid) sv = fmaf((rev[u] && my_m < M + 3) ? -1.f : 1.f, gfvr[u], sv);
      }
    }
#else
#pragma unroll
    for (int u = 0; u < GUNROLL; ++u) step_slot(b[u], pq[u], rev[u], sc_l[u]);
#endif
  }
#pragma unroll 1
  for (; c < n_a; c += GSPLIT) {
    const int b = p.halo_H ? __ldg(p.nbr + nrow + c) : edge_atom(__ldg(p.nbr + nrow + c), p.KS);
    const int p_raw = __ldg(p.PIDX + srow + c);
    const bool rev = (p_raw < 0);
    const int pq = rev ? ~p_raw : p_raw;
    const float sc_l = (sc_g < 6) ? b_load_sc1(p.SC_pair + (size_t)pq * NSCP + sc_off) : 0.f;
    step_slot(b, pq, rev, sc_l);
  }

  float* outs[5] = {p.gq1, p.gk1, p.gv1, p.gq2, p.gk2};
  const size_t out_o = (size_t)(p.local ? a - r0 : a) * F + f_base;
  if constexpr (GSPLIT == 2) {
    const int aw = warp >> 1;
    if (part == 1) {
#pragma unroll
      for (int i = 0; i < 5; ++i)
        *reinterpret_cast<float4*>(&red[aw][i][lane][0]) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
      reds[aw][lane] = sv;
    }
    __syncthreads();
    if (part != 0 || !live) return;
#pragma unroll
    for (int i = 0; i < 5; ++i) {
      const float4 r = *reinterpret_cast<const float4*>(&red[aw][i][lane][0]);
      *reinterpret_cast<float4*>(outs[i] + out_o) = make_float4(acc[i][0] + r.x, acc[i][1] + r.y, acc[i][2] + r.z, acc[i][3] + r.w);
    }
    sv += reds[aw][lane];
  } else {
#pragma unroll
    for (int i = 0; i < 5; ++i) {
      *reinterpret_cast<float4*>(&red[warp][0][lane][0]) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
      __syncthreads();
      if (part == 0 && live) {
        float4 s = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
#pragma unroll
        for (int k = 1; k < GSPLIT; ++k) {
          const float4 r = *reinterpret_cast<const float4*>(&red[warp + k][0][lane][0]);
          s.x += r.x; s.y += r.y; s.z += r.z; s.w += r.w;
        }
        *reinterpret_cast<float4*>(outs[i] + out_o) = s;
      }
      __syncthreads();
    }
    reds[warp][lane] = sv;
    __syncthreads();
    if (part != 0 || !live) return;
#pragma unroll
    for (int k = 1; k < GSPLIT; ++k) sv += reds[warp + k][lane];
  }
  const int gev_in_row = p.halo_H ? (p.halo_H + al) : a;
  const int gev_out_row = p.local_ev ? al : a;
  if (my_m < M) p.gev_out[(size_t)gev_out_row * M + my_m] = p.gev_in[(size_t)gev_in_row * M + my_m] + sv * INV_GEV_SCALE;
  else if (my_m < M + NFW) p.f_out[(size_t)(my_m - M) * p.n + a] = p.f_in[(size_t)(my_m - M) * p.n + a] + sv;
}

static std::atomic<uint64_t> g_bwd_smem_mask{0};
extern "C" int InitBwd7Smem(int dev) {
  DeviceGuard guard(dev);
  if (guard.err != cudaSuccess) return (int)guard.err;
  cudaError_t err = cudaSuccess;
#ifdef USE_BWD_V4
  if (B7_V4_SMEM > 48 * 1024) err = cudaFuncSetAttribute(bwd7_v4, cudaFuncAttributeMaxDynamicSharedMemorySize, B7_V4_SMEM);
#else
  if (B7_V3_SMEM > 48 * 1024) err = cudaFuncSetAttribute(bwd7_v3, cudaFuncAttributeMaxDynamicSharedMemorySize, B7_V3_SMEM);
#endif
  if (err == cudaSuccess && dev >= 0 && dev < 64)
    g_bwd_smem_mask.fetch_or(1ULL << dev, std::memory_order_relaxed);
  return (int)err;
}
static void maybe_init_bwd_smem(cudaStream_t stream) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return;
  if (g_bwd_smem_mask.load(std::memory_order_relaxed) & (1ULL << dev)) return;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) InitBwd7Smem(dev);
}

static ffi::Error B7Impl(cudaStream_t stream,
                         ffi::Buffer<QKV_FFI_T> qk1, ffi::Buffer<QKV_FFI_T> v1,
                         ffi::Buffer<QKV_FFI_T> qk2, F32 ev, ffi::Buffer<QKV_FFI_T> gdx, F32 gdev,
                         S32 PI, F32 PG, S32 off, F32 u1v, F32 u1d, F32 u2v, F32 u2d,
                         F32 wa1, F32 ba1, F32 wb1, F32 wa2, F32 ba2, F32 wb2,
                         F32 vr1, F32 vr2, F32 cdeg, F32 scal, F32 par, F32 S_pair,
                         ffi::ResultBuffer<SC_FFI_T> SC_pair, ffi::ResultBuffer<GFV_FFI_T> GFV_pair, int64_t P) {
  B7Params p{reinterpret_cast<const qkv_t*>(qk1.typed_data()), reinterpret_cast<const qkv_t*>(v1.typed_data()),
             reinterpret_cast<const qkv_t*>(qk2.typed_data()), reinterpret_cast<const qkv_t*>(gdx.typed_data()),
             ev.typed_data(), gdev.typed_data(),
             reinterpret_cast<const int4*>(PI.typed_data()), reinterpret_cast<const float4*>(PG.typed_data()),
             off.typed_data(), u1d.typed_data(), u1v.typed_data(), u2d.typed_data(), u2v.typed_data(),
             wa1.typed_data(), ba1.typed_data(), wb1.typed_data(), wa2.typed_data(), ba2.typed_data(),
             wb2.typed_data(), vr1.typed_data(), vr2.typed_data(), cdeg.typed_data(), scal.typed_data(),
             par.typed_data(), S_pair.typed_data(),
             reinterpret_cast<sc_t*>(SC_pair->typed_data()), reinterpret_cast<gfv_t*>(GFV_pair->typed_data()),
             (int)off.dimensions()[0] - 1, (int)P};
  maybe_init_bwd_smem(stream);
#ifdef USE_BWD_V4
  bwd7_v4<<<num_sms() * CTAS, NTH, B7_V4_SMEM, stream>>>(p);
#else
  const int gx = (NCH_B == 1) ? num_sms() : (num_sms() * CTAS);
  bwd7_v3<<<dim3(gx, NCH_B == 1 ? 2 : 1), NTH, B7_V3_SMEM, stream>>>(p);
#endif
  return launch_status();
}

static ffi::Error GatherImpl(cudaStream_t stream,
                             ffi::Buffer<QKV_FFI_T> qk1, ffi::Buffer<QKV_FFI_T> qk2, ffi::Buffer<QKV_FFI_T> gdx,
                             ffi::Buffer<WST_FFI_T> Wst, ffi::Buffer<SC_FFI_T> SC_pair, ffi::Buffer<GFV_FFI_T> GFV_pair,
                             F32 gev_in, F32 f_in, S32 nbr, S32 cnt, S32 PIDX, S32 row0,
                             RF32 gq1, RF32 gk1, RF32 gv1, RF32 gq2, RF32 gk2, RF32 gev_out, RF32 f_out,
                             int64_t P, int64_t NL, int64_t local, int64_t KS, int64_t halo_H, int64_t local_ev) {
  auto d = nbr.dimensions();
  GatherParams p{reinterpret_cast<const qkv_t*>(qk1.typed_data()), reinterpret_cast<const qkv_t*>(qk2.typed_data()),
                 reinterpret_cast<const qkv_t*>(gdx.typed_data()), reinterpret_cast<const wst_t*>(Wst.typed_data()),
                 reinterpret_cast<const sc_t*>(SC_pair.typed_data()), reinterpret_cast<const gfv_t*>(GFV_pair.typed_data()),
                 gev_in.typed_data(), f_in.typed_data(), nbr.typed_data(), cnt.typed_data(), PIDX.typed_data(),
                 row0.typed_data(), gq1->typed_data(), gk1->typed_data(), gv1->typed_data(), gq2->typed_data(),
                 gk2->typed_data(), gev_out->typed_data(), f_out->typed_data(),
                 (int)cnt.dimensions()[0], (int)d[1], (int)NL, (int)P, (int)local, (int)KS,
                 (int)halo_H, (int)local_ev};
  bwd_gather<<<(p.nl * WPA_B + GW_BWD - 1) / GW_BWD, GW_BWD * 32, 0, stream>>>(p);
  return launch_status();
}

SO3LR_FFI_HANDLER(BwdPair7, B7Impl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<QKV_FFI_T>>().Arg<ffi::Buffer<QKV_FFI_T>>().Arg<ffi::Buffer<QKV_FFI_T>>()
        .Arg<F32>().Arg<ffi::Buffer<QKV_FFI_T>>().Arg<F32>().Arg<S32>().Arg<F32>().Arg<S32>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Ret<ffi::Buffer<SC_FFI_T>>().Ret<ffi::Buffer<GFV_FFI_T>>().Attr<int64_t>("P"));

SO3LR_FFI_HANDLER(BwdGather, GatherImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<QKV_FFI_T>>().Arg<ffi::Buffer<QKV_FFI_T>>().Arg<ffi::Buffer<QKV_FFI_T>>()
        .Arg<ffi::Buffer<WST_FFI_T>>().Arg<ffi::Buffer<SC_FFI_T>>().Arg<ffi::Buffer<GFV_FFI_T>>()
        .Arg<F32>().Arg<F32>().Arg<S32>().Arg<S32>().Arg<S32>().Arg<S32>()
        .Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>()
        .Attr<int64_t>("P").Attr<int64_t>("NL").Attr<int64_t>("local").Attr<int64_t>("KS")
        .Attr<int64_t>("halo_H").Attr<int64_t>("local_ev"));
