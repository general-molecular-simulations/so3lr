// Attention backward CUDA kernels (Arch B v3/v4):
//   - USE_BWD_V4=1 (NH=4 Fast FP16): Zero-Global-Read SMEM Epilogue bwd7_v4 + shared bwd_gather
//   - USE_BWD_V4=0 (NH=8 Fast, ALL Strict TF32x3, CHSPLIT): Tensor-Core WA^T bwd7_v3 + shared bwd_gather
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
#ifdef USE_BWD_V4
static_assert(PREC == 3 && TP == 32, "bwd7_v4 targets FP16 (PREC=3, TP=32)");
#endif

#ifndef WST_FMT
#define WST_FMT (PREC >= 2 ? 1 : 0)
#endif
static_assert(WST_FMT == 0 || WST_FMT == 1, "WST_FMT must be 0 (FP32) or 1 (FP16)");
#ifndef QK16
#define QK16 0
#endif
#ifndef V16
#define V16 0
#endif
#ifndef G16
#define G16 0
#endif
#ifndef BWD_DU16
#define BWD_DU16 1
#endif
static_assert(V16 == G16, "V16 and G16 must match");
static_assert(!QK16 || (V16 && G16 && WST_FMT == 1), "QK16 requires V16=1, G16=1, WST_FMT=1");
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

#if QK16
using qk_t = __half;
#define QK_FFI_T ffi::F16
#else
using qk_t = float;
#define QK_FFI_T ffi::F32
#endif

#if V16
using v1_t = __half;
#define V1_FFI_T ffi::F16
#else
using v1_t = float;
#define V1_FFI_T ffi::F32
#endif

#if G16
using gx_t = __half;
#define GX_FFI_T ffi::F16
#else
using gx_t = float;
#define GX_FFI_T ffi::F32
#endif

#ifndef RAD16_F
#define RAD16_F 0
#endif
#ifndef RAD16_D
#define RAD16_D 0
#endif
#if RAD16_F
using radf_t = __half;
#define RADF_FFI_T ffi::F16
#else
using radf_t = float;
#define RADF_FFI_T ffi::F32
#endif
#if RAD16_D
using radd_t = __half;
#define RADD_FFI_T ffi::F16
#else
using radd_t = float;
#define RADD_FFI_T ffi::F32
#endif

constexpr int SC_STR = 6;
constexpr int NSCP = SC_STR * NH;
static_assert(NSCP % 4 == 0, "compact SC_pair requires NSCP % 4 == 0");
constexpr int NFW = 6;
constexpr int GFVS = ((M + NFW + 31) / 32) * 32;
constexpr int GMS = GFVS / 32;
constexpr int MT = TP / 16;
constexpr int NCW = NCH_B * HC;
constexpr int NTH = (NPW + NCW) * 32;
constexpr int NST = NSTAGES;
constexpr int BAR_C = 1 + 2 * NST;
constexpr int BAR_P = 2 + 2 * NST;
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
__host__ __device__ constexpr uint32_t b_deg_mask_strided(int m0, int stride, int cnt) {
  uint32_t mask = 0;
  for (int k = 0; k < cnt; ++k) mask |= (1u << b_entry_of_c(m0 + k * stride));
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

__device__ __forceinline__ uint32_t b_pack16_clamp(float x, float y) {
#if PREC == 3
  x = fminf(fmaxf(x, -65504.f), 65504.f);
  y = fminf(fmaxf(y, -65504.f), 65504.f);
  __half2 v = __floats2half2_rn(x, y);
  return *reinterpret_cast<const uint32_t*>(&v);
#else
  __nv_bfloat162 v = __floats2bfloat162_rn(x, y);
  return *reinterpret_cast<const uint32_t*>(&v);
#endif
}

template <typename T>
__device__ __forceinline__ void b_load_f8(const T* ptr, float out[8]) {
  if constexpr (std::is_same_v<T, __half>) {
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(ptr));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
  } else {
    const float4 f0 = __ldg(reinterpret_cast<const float4*>(ptr));
    const float4 f1 = __ldg(reinterpret_cast<const float4*>(ptr + 4));
    out[0] = f0.x; out[1] = f0.y; out[2] = f0.z; out[3] = f0.w;
    out[4] = f1.x; out[5] = f1.y; out[6] = f1.z; out[7] = f1.w;
  }
}

__device__ __forceinline__ float4 b_load_gx4(const gx_t* ptr) {
#if G16
  const uint2 raw = __ldg(reinterpret_cast<const uint2*>(ptr));
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
  return make_float4(f0.x, f0.y, f1.x, f1.y);
#else
  return __ldg(reinterpret_cast<const float4*>(ptr));
#endif
}

__device__ __forceinline__ void b_load_qk4(const qk_t* ptr, float q[4], float k[4]) {
#if QK16
  // MMA-native QK16 layout: [4(tig)][2(half)][2(q/k)][4] -> single uint4 has (q0,q1,q2,q3, k0,k1,k2,k3)!
  const uint4 raw = __ldg(reinterpret_cast<const uint4*>(ptr));
  const float2 q0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
  const float2 q1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
  const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
  const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
  q[0] = q0.x; q[1] = q0.y; q[2] = q1.x; q[3] = q1.y;
  k[0] = k0.x; k[1] = k0.y; k[2] = k1.x; k[3] = k1.y;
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
  const qk_t *__restrict__ qk1;
  const v1_t *__restrict__ v1;
  const qk_t *__restrict__ qk2;
  const gx_t *__restrict__ gdx;
  const float *__restrict__ ev, *__restrict__ gdev;
  const int4 *__restrict__ PI;
  const float4 *__restrict__ PG;
  const int *__restrict__ off;
  const radd_t *__restrict__ u1d, *__restrict__ u2d;
  const radf_t *__restrict__ u1v, *__restrict__ u2v;
  const float *__restrict__ wa1, *__restrict__ ba1, *__restrict__ wb1, *__restrict__ wa2, *__restrict__ ba2,
      *__restrict__ wb2, *__restrict__ vr1, *__restrict__ vr2, *__restrict__ cdeg, *__restrict__ scal,
      *__restrict__ par;
  const float *__restrict__ S_pair;
  float *__restrict__ SC_pair;
  float *__restrict__ GFV_pair;
  const int *__restrict__ row0;
  float *__restrict__ gev_out;
  float *__restrict__ f_out;
  int n, pmax;
  int sh_c[2], r_c[2];
};

__device__ __forceinline__ __half b_half16_clamp(float x) {
  return __float2half_rn(fminf(fmaxf(x, -65504.f), 65504.f));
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

#ifdef USE_BWD_V4
constexpr int MQ_B4 = M / 4;
#if BWD_DU16
using du_t = __half;
constexpr int DU_PAD = 8;
#else
using du_t = float;
constexpr int DU_PAD = 4;
#endif

constexpr int TP_STR = TP + 1;
constexpr int SCR_SZ = 4 * NH * TP_STR;

template <int R_EFF>
struct alignas(16) B7V4StageT {
  sm_t DZ[NCH_B][TP][SH + 8];
  du_t DU[NCH_B][TP][R_EFF + DU_PAD];
  float ga2[NH][TP_STR], gar2[NH][TP_STR];
  float ga1[HC][TP_STR], gar1[HC][TP_STR];
  int4 pi[TP];
  float4 g0[TP], g1[TP];
  float sf[4 * NH][TP_STR];
  __half DF[M][TP];           // ev[b] - ev[a] cached ONCE in SMEM (coalesced [M][lane], 0 bank conflicts!)
  float GANG[M][TP];          // al2*gdev[a] + par*alr2*gdev[b] cached ONCE (coalesced [M][lane], 0 bank conflicts!)
};

struct alignas(16) B7V4Epi {
  float GCD[NCW][NH][TP_STR];
  float GRR[NCW][TP_STR], GCE[NCW][TP_STR];
  alignas(16) float SCP[TP][NH][SC_STR];
  float ANG[EPI_PARTS][3][TP_STR];
  float GFV_SM[GFVS][TP_STR];
};

template <int R_EFF>
constexpr int B4_KD_STR_T = (SH + R_EFF) + 8;
template <int R_EFF>
constexpr int B4_W_BYTES_T = ((NCH_B * FC * B4_KD_STR_T<R_EFF> * (int)sizeof(sm_t) + 15) / 16) * 16;
template <int R_EFF>
constexpr int B7_V4_SMEM_T = B4_W_BYTES_T<R_EFF> + NST * (int)sizeof(B7V4StageT<R_EFF>) + (int)sizeof(B7V4Epi);

struct alignas(16) B7V4StaticSmem {
  FilterW1 WA;
  sm_t WA_sm[2][8][SH + 8];
};
constexpr int B7_V4_STATIC_SMEM = (int)sizeof(B7V4StaticSmem);
#ifdef SMEM
static_assert(B7_V4_SMEM_T<R> + B7_V4_STATIC_SMEM <= SMEM,
              "bwd7_v4 total shared memory (dynamic + static) exceeds build.py SMEM budget");
#endif

template <int W, int R_EFF>
__device__ __forceinline__ void b4_prod_ev_quarter(const B7Params& p, B7V4StageT<R_EFF>& S, bool rvalid, int4 pi,
                                                   float4 g0, float* scr_cc, float* scr_ga, float* scr_gr, int row) {
  constexpr int m0 = W * MQ_B4;
  constexpr uint32_t mask = b_deg_mask(m0, MQ_B4);
  float cc[NH], ga[NH], gr[NH];
#pragma unroll
  for (int d = 0; d < NH; ++d) { cc[d] = 0.f; ga[d] = 0.f; gr[d] = 0.f; }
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
      b_unroll_c<0, 4>([&](auto ic) {
        constexpr int idx = decltype(ic)::value;
        constexpr int m = m0 + k4 + idx;
        constexpr int en = b_entry_of_c(m);
        constexpr int yi = b_yidx_c(m);
        S.DF[m][row] = b_half16_clamp(dfs[idx]);
        cc[en] = fmaf(dfs[idx], dfs[idx], cc[en]);
        const float y = ylm(yi, g0.x, g0.y, g0.z);
        constexpr float par = (deg_of(en) & 1) ? -1.f : 1.f;
        ga[en] = fmaf(gas[idx], y, ga[en]);
        gr[en] = fmaf(gbs[idx] * par, y, gr[en]);
        S.GANG[m][row] = fmaf(S.sf[NH + en][row], gas[idx], par * S.sf[3 * NH + en][row] * gbs[idx]);
      });
    });
  } else if constexpr (MQ_B4 == 6) {
    // 16B-aligned float4 + float2 loads (33% fewer scatter loads + all 8 loads hoisted before ylm!)
    float ea_v[6], eb_v[6], ga_v[6], gb_v[6];
    if constexpr ((m0 & 3) == 0) {
      const float4 ea0 = rvalid ? __ldg(reinterpret_cast<const float4*>(eva_p + 0)) : make_float4(0.f, 0.f, 0.f, 0.f);
      const float2 ea1 = rvalid ? __ldg(reinterpret_cast<const float2*>(eva_p + 4)) : make_float2(0.f, 0.f);
      const float4 eb0 = rvalid ? __ldg(reinterpret_cast<const float4*>(evb_p + 0)) : make_float4(0.f, 0.f, 0.f, 0.f);
      const float2 eb1 = rvalid ? __ldg(reinterpret_cast<const float2*>(evb_p + 4)) : make_float2(0.f, 0.f);
      const float4 ga0 = rvalid ? __ldg(reinterpret_cast<const float4*>(gda_p + 0)) : make_float4(0.f, 0.f, 0.f, 0.f);
      const float2 ga1 = rvalid ? __ldg(reinterpret_cast<const float2*>(gda_p + 4)) : make_float2(0.f, 0.f);
      const float4 gb0 = rvalid ? __ldg(reinterpret_cast<const float4*>(gdb_p + 0)) : make_float4(0.f, 0.f, 0.f, 0.f);
      const float2 gb1 = rvalid ? __ldg(reinterpret_cast<const float2*>(gdb_p + 4)) : make_float2(0.f, 0.f);
      ea_v[0] = ea0.x; ea_v[1] = ea0.y; ea_v[2] = ea0.z; ea_v[3] = ea0.w; ea_v[4] = ea1.x; ea_v[5] = ea1.y;
      eb_v[0] = eb0.x; eb_v[1] = eb0.y; eb_v[2] = eb0.z; eb_v[3] = eb0.w; eb_v[4] = eb1.x; eb_v[5] = eb1.y;
      ga_v[0] = ga0.x; ga_v[1] = ga0.y; ga_v[2] = ga0.z; ga_v[3] = ga0.w; ga_v[4] = ga1.x; ga_v[5] = ga1.y;
      gb_v[0] = gb0.x; gb_v[1] = gb0.y; gb_v[2] = gb0.z; gb_v[3] = gb0.w; gb_v[4] = gb1.x; gb_v[5] = gb1.y;
    } else {
      const float2 ea0 = rvalid ? __ldg(reinterpret_cast<const float2*>(eva_p + 0)) : make_float2(0.f, 0.f);
      const float4 ea1 = rvalid ? __ldg(reinterpret_cast<const float4*>(eva_p + 2)) : make_float4(0.f, 0.f, 0.f, 0.f);
      const float2 eb0 = rvalid ? __ldg(reinterpret_cast<const float2*>(evb_p + 0)) : make_float2(0.f, 0.f);
      const float4 eb1 = rvalid ? __ldg(reinterpret_cast<const float4*>(evb_p + 2)) : make_float4(0.f, 0.f, 0.f, 0.f);
      const float2 ga0 = rvalid ? __ldg(reinterpret_cast<const float2*>(gda_p + 0)) : make_float2(0.f, 0.f);
      const float4 ga1 = rvalid ? __ldg(reinterpret_cast<const float4*>(gda_p + 2)) : make_float4(0.f, 0.f, 0.f, 0.f);
      const float2 gb0 = rvalid ? __ldg(reinterpret_cast<const float2*>(gdb_p + 0)) : make_float2(0.f, 0.f);
      const float4 gb1 = rvalid ? __ldg(reinterpret_cast<const float4*>(gdb_p + 2)) : make_float4(0.f, 0.f, 0.f, 0.f);
      ea_v[0] = ea0.x; ea_v[1] = ea0.y; ea_v[2] = ea1.x; ea_v[3] = ea1.y; ea_v[4] = ea1.z; ea_v[5] = ea1.w;
      eb_v[0] = eb0.x; eb_v[1] = eb0.y; eb_v[2] = eb1.x; eb_v[3] = eb1.y; eb_v[4] = eb1.z; eb_v[5] = eb1.w;
      ga_v[0] = ga0.x; ga_v[1] = ga0.y; ga_v[2] = ga1.x; ga_v[3] = ga1.y; ga_v[4] = ga1.z; ga_v[5] = ga1.w;
      gb_v[0] = gb0.x; gb_v[1] = gb0.y; gb_v[2] = gb1.x; gb_v[3] = gb1.y; gb_v[4] = gb1.z; gb_v[5] = gb1.w;
    }
    b_unroll_c<0, 3>([&](auto vc) {
      constexpr int k2 = decltype(vc)::value * 2;
      const float dfs[2] = {eb_v[k2] - ea_v[k2], eb_v[k2 + 1] - ea_v[k2 + 1]};
      b_unroll_c<0, 2>([&](auto ic) {
        constexpr int idx = decltype(ic)::value;
        constexpr int m = m0 + k2 + idx;
        constexpr int en = b_entry_of_c(m);
        constexpr int yi = b_yidx_c(m);
        S.DF[m][row] = b_half16_clamp(dfs[idx]);
        cc[en] = fmaf(dfs[idx], dfs[idx], cc[en]);
        const float y = ylm(yi, g0.x, g0.y, g0.z);
        constexpr float par = (deg_of(en) & 1) ? -1.f : 1.f;
        ga[en] = fmaf(ga_v[k2 + idx], y, ga[en]);
        gr[en] = fmaf(gb_v[k2 + idx] * par, y, gr[en]);
        S.GANG[m][row] = fmaf(S.sf[NH + en][row], ga_v[k2 + idx], par * S.sf[3 * NH + en][row] * gb_v[k2 + idx]);
      });
    });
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
      b_unroll_c<0, 2>([&](auto ic) {
        constexpr int idx = decltype(ic)::value;
        constexpr int m = m0 + k2 + idx;
        constexpr int en = b_entry_of_c(m);
        constexpr int yi = b_yidx_c(m);
        S.DF[m][row] = b_half16_clamp(dfs[idx]);
        cc[en] = fmaf(dfs[idx], dfs[idx], cc[en]);
        const float y = ylm(yi, g0.x, g0.y, g0.z);
        constexpr float par = (deg_of(en) & 1) ? -1.f : 1.f;
        ga[en] = fmaf(gas[idx], y, ga[en]);
        gr[en] = fmaf(gbs[idx] * par, y, gr[en]);
        S.GANG[m][row] = fmaf(S.sf[NH + en][row], gas[idx], par * S.sf[3 * NH + en][row] * gbs[idx]);
      });
    });
  }
  b_unroll_c<0, NH>([&](auto dc) {
    constexpr int d = decltype(dc)::value;
    if constexpr ((mask >> d) & 1u) {
      const int idx = (W * NH + d) * TP_STR + row;
      scr_cc[idx] = cc[d];
      scr_ga[idx] = ga[d];
      scr_gr[idx] = gr[d];
    }
  });
}

// Split 6-component ev+ylm (part 1) and S.GANG (part 2) for both NPW=4 (M=24) and NPW=8 (M=48)
// so S_pair HBM fetch overlaps with ev/gdev+ylm and merges two producer barriers into ONE!
template <int W, int R_EFF>
__device__ __forceinline__ void b4_prod_ev_q6_p1(const B7Params& p, B7V4StageT<R_EFF>& S, bool rvalid, int4 pi,
                                                 float4 g0, float* scr_cc, float* scr_ga, float* scr_gr,
                                                 float ga_v[6], float gb_v[6], int row) {
  constexpr int m0 = W * 6;
  constexpr uint32_t mask = b_deg_mask(m0, 6);
  float cc[NH], ga[NH], gr[NH];
#pragma unroll
  for (int d = 0; d < NH; ++d) { cc[d] = 0.f; ga[d] = 0.f; gr[d] = 0.f; }
  const float* eva_p = p.ev + (size_t)pi.x * M + m0;
  const float* evb_p = p.ev + (size_t)pi.y * M + m0;
  const float* gda_p = p.gdev + (size_t)pi.x * M + m0;
  const float* gdb_p = p.gdev + (size_t)pi.y * M + m0;
  float df_v[6];
  if constexpr (NPW == 4) {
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
      b_unroll_c<0, 2>([&](auto ic) {
        constexpr int idx = decltype(ic)::value;
        constexpr int m = m0 + k2 + idx;
        constexpr int en = b_entry_of_c(m);
        S.DF[m][row] = b_half16_clamp(df_v[k2 + idx]);
        cc[en] = fmaf(df_v[k2 + idx], df_v[k2 + idx], cc[en]);
      });
    });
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
  } else {
    if constexpr ((m0 & 3) == 0) {
      float4 ea0 = make_float4(0.f, 0.f, 0.f, 0.f), eb0 = make_float4(0.f, 0.f, 0.f, 0.f);
      float4 ga0 = make_float4(0.f, 0.f, 0.f, 0.f), gb0 = make_float4(0.f, 0.f, 0.f, 0.f);
      float2 ea1 = make_float2(0.f, 0.f), eb1 = make_float2(0.f, 0.f);
      float2 ga1 = make_float2(0.f, 0.f), gb1 = make_float2(0.f, 0.f);
      if (rvalid) {
        ea0 = __ldg(reinterpret_cast<const float4*>(eva_p + 0));
        ea1 = __ldg(reinterpret_cast<const float2*>(eva_p + 4));
        eb0 = __ldg(reinterpret_cast<const float4*>(evb_p + 0));
        eb1 = __ldg(reinterpret_cast<const float2*>(evb_p + 4));
        ga0 = __ldg(reinterpret_cast<const float4*>(gda_p + 0));
        ga1 = __ldg(reinterpret_cast<const float2*>(gda_p + 4));
        gb0 = __ldg(reinterpret_cast<const float4*>(gdb_p + 0));
        gb1 = __ldg(reinterpret_cast<const float2*>(gdb_p + 4));
      }
      df_v[0] = eb0.x - ea0.x; df_v[1] = eb0.y - ea0.y; df_v[2] = eb0.z - ea0.z;
      df_v[3] = eb0.w - ea0.w; df_v[4] = eb1.x - ea1.x; df_v[5] = eb1.y - ea1.y;
      ga_v[0] = ga0.x; ga_v[1] = ga0.y; ga_v[2] = ga0.z; ga_v[3] = ga0.w; ga_v[4] = ga1.x; ga_v[5] = ga1.y;
      gb_v[0] = gb0.x; gb_v[1] = gb0.y; gb_v[2] = gb0.z; gb_v[3] = gb0.w; gb_v[4] = gb1.x; gb_v[5] = gb1.y;
    } else {
      float2 ea0 = make_float2(0.f, 0.f), eb0 = make_float2(0.f, 0.f);
      float2 ga0 = make_float2(0.f, 0.f), gb0 = make_float2(0.f, 0.f);
      float4 ea1 = make_float4(0.f, 0.f, 0.f, 0.f), eb1 = make_float4(0.f, 0.f, 0.f, 0.f);
      float4 ga1 = make_float4(0.f, 0.f, 0.f, 0.f), gb1 = make_float4(0.f, 0.f, 0.f, 0.f);
      if (rvalid) {
        ea0 = __ldg(reinterpret_cast<const float2*>(eva_p + 0));
        ea1 = __ldg(reinterpret_cast<const float4*>(eva_p + 2));
        eb0 = __ldg(reinterpret_cast<const float2*>(evb_p + 0));
        eb1 = __ldg(reinterpret_cast<const float4*>(evb_p + 2));
        ga0 = __ldg(reinterpret_cast<const float2*>(gda_p + 0));
        ga1 = __ldg(reinterpret_cast<const float4*>(gda_p + 2));
        gb0 = __ldg(reinterpret_cast<const float2*>(gdb_p + 0));
        gb1 = __ldg(reinterpret_cast<const float4*>(gdb_p + 2));
      }
      df_v[0] = eb0.x - ea0.x; df_v[1] = eb0.y - ea0.y; df_v[2] = eb1.x - ea1.x;
      df_v[3] = eb1.y - ea1.y; df_v[4] = eb1.z - ea1.z; df_v[5] = eb1.w - ea1.w;
      ga_v[0] = ga0.x; ga_v[1] = ga0.y; ga_v[2] = ga1.x; ga_v[3] = ga1.y; ga_v[4] = ga1.z; ga_v[5] = ga1.w;
      gb_v[0] = gb0.x; gb_v[1] = gb0.y; gb_v[2] = gb1.x; gb_v[3] = gb1.y; gb_v[4] = gb1.z; gb_v[5] = gb1.w;
    }
    b_unroll_c<0, 3>([&](auto vc) {
      constexpr int k2 = decltype(vc)::value * 2;
      b_unroll_c<0, 2>([&](auto ic) {
        constexpr int idx = decltype(ic)::value;
        constexpr int m = m0 + k2 + idx;
        constexpr int en = b_entry_of_c(m);
        S.DF[m][row] = b_half16_clamp(df_v[k2 + idx]);
        cc[en] = fmaf(df_v[k2 + idx], df_v[k2 + idx], cc[en]);
      });
    });
  }
  b_unroll_c<0, 6>([&](auto kc) {
    constexpr int k = decltype(kc)::value;
    constexpr int m = m0 + k;
    constexpr int en = b_entry_of_c(m);
    constexpr int yi = b_yidx_c(m);
    const float y = ylm(yi, g0.x, g0.y, g0.z);
    constexpr float par = (deg_of(en) & 1) ? -1.f : 1.f;
    ga[en] = fmaf(ga_v[k], y, ga[en]);
    gr[en] = fmaf(gb_v[k] * par, y, gr[en]);
  });
  b_unroll_c<0, NH>([&](auto dc) {
    constexpr int d = decltype(dc)::value;
    if constexpr ((mask >> d) & 1u) {
      constexpr int sl = (NPW == 8) ? b_oct_slot(W, d) : W;
      const int idx = (sl * NH + d) * TP_STR + row;
      scr_cc[idx] = cc[d];
      scr_ga[idx] = ga[d];
      scr_gr[idx] = gr[d];
    }
  });
}

template <int W, int R_EFF>
__device__ __forceinline__ void b4_prod_ev_q6_p2(B7V4StageT<R_EFF>& S, const float ga_v[6], const float gb_v[6], int row) {
  constexpr int m0 = W * 6;
  b_unroll_c<0, 6>([&](auto kc) {
    constexpr int k = decltype(kc)::value;
    constexpr int m = m0 + k;
    constexpr int en = b_entry_of_c(m);
    constexpr float par = (deg_of(en) & 1) ? -1.f : 1.f;
    S.GANG[m][row] = fmaf(S.sf[NH + en][row], ga_v[k], par * S.sf[3 * NH + en][row] * gb_v[k]);
  });
}

// Zero-divergence NPW=8 producer: each warp W=0..7 handles all 32 rows (row=lane) for octant W!
template <int W, int R_EFF>
__device__ __forceinline__ void b4_prod_ev_octant(const B7Params& p, B7V4StageT<R_EFF>& S, bool rvalid, int4 pi,
                                                  float4 g0, float* scr_cc, float* scr_ga, float* scr_gr,
                                                  int row) {
  constexpr int m0 = W * MC;
  constexpr uint32_t mask = b_deg_mask(m0, MC);
  float cc[NH], ga[NH], gr[NH];
#pragma unroll
  for (int d = 0; d < NH; ++d) { cc[d] = 0.f; ga[d] = 0.f; gr[d] = 0.f; }
  const float* eva_p = p.ev + (size_t)pi.x * M + m0;
  const float* evb_p = p.ev + (size_t)pi.y * M + m0;
  const float* gda_p = p.gdev + (size_t)pi.x * M + m0;
  const float* gdb_p = p.gdev + (size_t)pi.y * M + m0;
  if constexpr (MC == 6) {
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
        b_unroll_c<0, 2>([&](auto ic) {
          constexpr int idx = decltype(ic)::value;
          constexpr int m = m0 + k2 + idx;
          constexpr int en = b_entry_of_c(m);
          S.DF[m][row] = b_half16_clamp(df_v[k2 + idx]);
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
        b_unroll_c<0, 2>([&](auto ic) {
          constexpr int idx = decltype(ic)::value;
          constexpr int m = m0 + k2 + idx;
          constexpr int en = b_entry_of_c(m);
          constexpr int yi = b_yidx_c(m);
          constexpr float par = (deg_of(en) & 1) ? -1.f : 1.f;
          const float y = ylm(yi, g0.x, g0.y, g0.z);
          ga[en] = fmaf(ga_v[k2 + idx], y, ga[en]);
          gr[en] = fmaf(gb_v[k2 + idx] * par, y, gr[en]);
          S.GANG[m][row] = fmaf(S.sf[NH + en][row], ga_v[k2 + idx], par * S.sf[3 * NH + en][row] * gb_v[k2 + idx]);
        });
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
      b_unroll_c<0, 2>([&](auto ic) {
        constexpr int idx = decltype(ic)::value;
        constexpr int m = m0 + k2 + idx;
        constexpr int en = b_entry_of_c(m);
        constexpr int yi = b_yidx_c(m);
        constexpr float par = (deg_of(en) & 1) ? -1.f : 1.f;
        S.DF[m][row] = b_half16_clamp(dfs[idx]);
        cc[en] = fmaf(dfs[idx], dfs[idx], cc[en]);
        const float y = ylm(yi, g0.x, g0.y, g0.z);
        ga[en] = fmaf(gas[idx], y, ga[en]);
        gr[en] = fmaf(gbs[idx] * par, y, gr[en]);
        S.GANG[m][row] = fmaf(S.sf[NH + en][row], gas[idx], par * S.sf[3 * NH + en][row] * gbs[idx]);
      });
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
      S.DF[m][row] = b_half16_clamp(df);
      S.GANG[m][row] = fmaf(S.sf[NH + en][row], gda, par * S.sf[3 * NH + en][row] * gdb);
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
      const int idx = (sl * NH + d) * TP_STR + row;
      scr_cc[idx] = cc[d];
      scr_ga[idx] = ga[d];
      scr_gr[idx] = gr[d];
    }
  });
}

// ZERO GLOBAL MEMORY READS in Epilogue Step 2! Reads S.DF & S.GANG straight from SMEM (0 bank conflicts)!
// Strided m = P + kc * EPI_PARTS balances l=4 quartic dylm FLOPs evenly across all EPI_PARTS warps!
template <int P, int R_EFF>
__device__ __forceinline__ void b4_epi_part_t(const B7Params& p, const B7V4StageT<R_EFF>& S, B7V4Epi& E,
                                              int row, float& gx, float& gy, float& gzv) {
  gx = 0.f; gy = 0.f; gzv = 0.f;
  const int4 pi = S.pi[row];
  if (pi.z < 0) return;
  const float4 g0 = S.g0[row];
  constexpr uint32_t mask = b_deg_mask_strided(P, EPI_PARTS, EPI_M);
  float gcd[NH];
  b_unroll_c<0, NH>([&](auto dc) {
    constexpr int d = decltype(dc)::value;
    float s = 0.f;
    if constexpr ((mask >> d) & 1u) {
#pragma unroll
      for (int w = 0; w < NCW; ++w) s += E.GCD[w][d][row];
    }
    gcd[d] = s;
  });
  b_unroll_c<0, EPI_M>([&](auto kc) {
    constexpr int m = P + decltype(kc)::value * EPI_PARTS;
    constexpr int en = b_entry_of_c(m);
    constexpr int yi = b_yidx_c(m);
    const float df = __half2float(S.DF[m][row]);
    E.GFV_SM[m][row] = -2.f * gcd[en] * p.cdeg[en] * df;
    float ax, ay, az;
    dylm(yi, g0.x, g0.y, g0.z, ax, ay, az);
    const float G = S.GANG[m][row];
    gx = fmaf(G, ax, gx); gy = fmaf(G, ay, gy); gzv = fmaf(G, az, gzv);
  });
}

template <int R_EFF>
__device__ __forceinline__ void b4_epi_part(int part, const B7Params& p, const B7V4StageT<R_EFF>& S, B7V4Epi& E,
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

template <int R_EFF>
__device__ __forceinline__ void b4_epilogue(const B7Params& p, const B7V4StageT<R_EFF>& S, B7V4Epi& E,
                                            int t, int P_tot, int cw, int lane,
                                            bool release_stage, int release_bar) {
  const int ctid = cw * 32 + lane;
  const int n_valid = min(TP, P_tot - t * TP);
  // Coalesced compact SC_pair write (6*NH floats/pair = 25% less HBM, 1 float4/thread!)
  const int total_f4 = max(0, n_valid) * (NSCP / 4);
  const float4* src_sc = reinterpret_cast<const float4*>(&E.SCP[0][0][0]);
  float4* dst_sc = reinterpret_cast<float4*>(p.SC_pair + (size_t)(t * TP) * NSCP);
  for (int v = ctid; v < total_f4; v += NCW * 32) __stcs(dst_sc + v, src_sc[v]);

  // Write angular partials directly into separate bank-conflict-free E.ANG (3 barriers/tile total!)
  if (cw < EPI_PARTS) {
    float gx0 = 0.f, gy0 = 0.f, gz0 = 0.f;
    b4_epi_part(cw, p, S, E, lane, gx0, gy0, gz0);
    E.ANG[cw][0][lane] = gx0;
    E.ANG[cw][1][lane] = gy0;
    E.ANG[cw][2][lane] = gz0;
  }
  const int ep_row = (cw << 2) | (lane >> 3), ep_tig = lane & 7;
  bool valid_f = false;
  float4 g0_f = make_float4(1.f, 0.f, 0.f, 1.f);
  float2 g1_yz = make_float2(0.f, 1.f);
  if (cw < 8 && ep_tig == 0) {
    valid_f = (S.pi[ep_row].z >= 0);
    if (valid_f) {
      g0_f = S.g0[ep_row];
      const float4 g1_t = S.g1[ep_row];
      g1_yz = make_float2(g1_t.y, g1_t.z);
    }
  }
  bar_sync(BAR_C, NCW * 32);
  // All consumer warps have finished reading S -> release producer stage EARLY before forces & GFV_pair!
  if (release_stage) bar_arrive(release_bar, NTH);

  if (cw < 8) {
    float grr = 0.f, gce = 0.f;
#pragma unroll
    for (int w = ep_tig; w < NCW; w += 8) { grr += E.GRR[w][ep_row]; gce += E.GCE[w][ep_row]; }
    float gx = 0.f, gy = 0.f, gzv = 0.f;
#pragma unroll
    for (int pt = ep_tig; pt < EPI_PARTS; pt += 8) {
      gx  += E.ANG[pt][0][ep_row];
      gy  += E.ANG[pt][1][ep_row];
      gzv += E.ANG[pt][2][ep_row];
    }
    auto sum8_ep = [](float v) {
      v += __shfl_xor_sync(0xffffffffu, v, 1);
      v += __shfl_xor_sync(0xffffffffu, v, 2);
      v += __shfl_xor_sync(0xffffffffu, v, 4);
      return v;
    };
    grr = sum8_ep(grr); gce = sum8_ep(gce);
    gx  = sum8_ep(gx);  gy  = sum8_ep(gy); gzv = sum8_ep(gzv);
    if (ep_tig == 0) {
      if (valid_f) {
        const float rr = g0_f.w, ux = g0_f.x, uy = g0_f.y, uz = g0_f.z;
        const float fr = fmaf(grr, g1_yz.y, gce * g1_yz.x);
        const float proj = fmaf(gx, ux, fmaf(gy, uy, gzv * uz));
        const float inv_r = __fdividef(1.f, rr);
        const float fx = fmaf(gx - proj * ux, inv_r, fr * ux);
        const float fy = fmaf(gy - proj * uy, inv_r, fr * uy);
        const float fz = fmaf(gzv - proj * uz, inv_r, fr * uz);
        E.GFV_SM[M + 0][ep_row] = fx;           E.GFV_SM[M + 1][ep_row] = fy;           E.GFV_SM[M + 2][ep_row] = fz;
        E.GFV_SM[M + 3][ep_row] = fx * rr * ux; E.GFV_SM[M + 4][ep_row] = fy * rr * uy; E.GFV_SM[M + 5][ep_row] = fz * rr * uz;
      } else {
        E.GFV_SM[M + 0][ep_row] = 0.f; E.GFV_SM[M + 1][ep_row] = 0.f; E.GFV_SM[M + 2][ep_row] = 0.f;
        E.GFV_SM[M + 3][ep_row] = 0.f; E.GFV_SM[M + 4][ep_row] = 0.f; E.GFV_SM[M + 5][ep_row] = 0.f;
      }
    }
  }

  bar_sync(BAR_C, NCW * 32);
  constexpr int VECS_PER_ROW = GFVS / 4;
  const int total_vecs = max(0, n_valid) * VECS_PER_ROW;
  float4* dst_f4 = reinterpret_cast<float4*>(p.GFV_pair + (size_t)(t * TP) * GFVS);
  for (int v = ctid; v < total_vecs; v += NCW * 32) {
    const int row = v / VECS_PER_ROW, c4 = (v % VECS_PER_ROW) * 4;
    __stcs(dst_f4 + v, make_float4(E.GFV_SM[c4 + 0][row], E.GFV_SM[c4 + 1][row],
                                   E.GFV_SM[c4 + 2][row], E.GFV_SM[c4 + 3][row]));
  }
}

template <int R_EFF = R>
__global__ void __launch_bounds__(NTH, CTAS) bwd7_v4(B7Params p) {
  static_assert(R_EFF <= R && (R_EFF % 16 == 0), "R_EFF must be a multiple of 16 <= R");
  using Stage_t = B7V4StageT<R_EFF>;
  static_assert(sizeof(Stage_t::DU) >= (size_t)SCR_SZ * sizeof(float), "S.DU holds scr_cc");
  static_assert(sizeof(Stage_t::DZ) + sizeof(Stage_t::DU) >= (size_t)3 * SCR_SZ * sizeof(float),
                "S.DU + S.DZ holds scr_cc + scr_ga + scr_gr");
  constexpr int KD_EFF = SH + R_EFF;
  constexpr int KD_STR_E = B4_KD_STR_T<R_EFF>;
  extern __shared__ uint8_t sm_raw[];
  sm_t* B = reinterpret_cast<sm_t*>(sm_raw);
  Stage_t* st = reinterpret_cast<Stage_t*>(sm_raw + B4_W_BYTES_T<R_EFF>);
  B7V4Epi* Es = reinterpret_cast<B7V4Epi*>(st + NST);
  __shared__ B7V4StaticSmem sw;
  auto& WA = sw.WA;
  auto& WA_sm = sw.WA_sm;

  const int P = min(p.off[p.n], p.pmax);
  const int tiles = (P + TP - 1) / TP;
  if (tile_of(0, tiles) >= tiles) return;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  for (int i = tid; i < NCH_B * KD_EFF * FC; i += NTH) {
    const int cl = i / (KD_EFF * FC);
    const int rem = i % (KD_EFF * FC), k = rem / FC, col = rem % FC;
    const float v = k < SH ? (cl ? p.wb2 : p.wb1)[k * F + col]
                           : (cl ? p.vr2 : p.vr1)[(k - SH) * F + col];
    B[(cl * FC + col) * KD_STR_E + k] = b_to_sm(v);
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

  const float inv_nc = p.scal[0], n_int = p.scal[2];

  if (warp < NPW) {
    const int pp = tid >> 3, sub = tid & 7;
    const int ch = (sub >> 2) & 1;
    const int qt = sub & 3;
    constexpr int NQ = 4;
    constexpr int HU = SH / NQ, RC = R_EFF / NQ;
    const radd_t* tab_d = ch ? p.u2d : p.u1d;
    const int r_e = p.r_c[ch];
    const int r_lim_p = ((r_e + 15) / 16) * 16;
    const int n_int_m1 = (int)n_int - 1;

    for (int i = 0, t = tile_of(0, tiles); t < tiles; ++i, t = tile_of(i, tiles)) {
      const int s = i % NST;
      if (i >= NST) bar_sync(1 + NST + s, NTH);
      Stage_t& S = st[s];

      // Overlap S_pair HBM fetch with PI/PG/ev/gdev+ylm and merge both producer barriers into ONE!
      constexpr int SF_F4 = TP * NH;
      const float4* sp_tile = reinterpret_cast<const float4*>(p.S_pair + (size_t)(t * TP) * (4 * NH));
      const int valid_f4 = max(0, min(TP, P - t * TP)) * NH;
      float* scr_base = reinterpret_cast<float*>(&S.DU[0][0][0]);
      float* scr_cc = scr_base;
      float* scr_ga = scr_base + SCR_SZ;
      float* scr_gr = reinterpret_cast<float*>(&S.DZ[0][0][0]);
      if constexpr (sizeof(Stage_t::DU) < (size_t)2 * SCR_SZ * sizeof(float)) {
        scr_ga = reinterpret_cast<float*>(&S.DZ[0][0][0]);
        scr_gr = scr_ga + SCR_SZ;
      }

      if constexpr ((M / NPW) == 6 && (M % NPW) == 0 && SF_F4 == NPW * 32) {
        const float4 sf_x = (tid < valid_f4) ? __ldcs(sp_tile + tid) : make_float4(0.f, 0.f, 0.f, 0.f);
        const int q_l = t * TP + lane;
        const bool rvalid = (q_l < P);
        const int4 pi_l = rvalid ? p.PI[q_l] : make_int4(0, 0, -1, -1);
        const float4 g0_l = rvalid ? p.PG[2 * q_l] : make_float4(1.f, 0.f, 0.f, 1.f);
        const float4 g1_l = (warp == 0 && rvalid) ? p.PG[2 * q_l + 1] : make_float4(0.f, 0.f, 1.f, 0.f);
        if (warp == 0) {
          S.pi[lane] = pi_l;
          S.g0[lane] = g0_l;
          S.g1[lane] = g1_l;
        }
        float ga_v[6], gb_v[6];
        if constexpr (NPW == 4) {
          switch (warp) {
            case 0: b4_prod_ev_q6_p1<0>(p, S, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, ga_v, gb_v, lane); break;
            case 1: b4_prod_ev_q6_p1<1>(p, S, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, ga_v, gb_v, lane); break;
            case 2: b4_prod_ev_q6_p1<2>(p, S, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, ga_v, gb_v, lane); break;
            default: b4_prod_ev_q6_p1<3>(p, S, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, ga_v, gb_v, lane); break;
          }
        } else {
          switch (warp) {
            case 0: b4_prod_ev_q6_p1<0>(p, S, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, ga_v, gb_v, lane); break;
            case 1: b4_prod_ev_q6_p1<1>(p, S, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, ga_v, gb_v, lane); break;
            case 2: b4_prod_ev_q6_p1<2>(p, S, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, ga_v, gb_v, lane); break;
            case 3: b4_prod_ev_q6_p1<3>(p, S, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, ga_v, gb_v, lane); break;
            case 4: b4_prod_ev_q6_p1<4>(p, S, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, ga_v, gb_v, lane); break;
            case 5: b4_prod_ev_q6_p1<5>(p, S, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, ga_v, gb_v, lane); break;
            case 6: b4_prod_ev_q6_p1<6>(p, S, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, ga_v, gb_v, lane); break;
            default: b4_prod_ev_q6_p1<7>(p, S, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, ga_v, gb_v, lane); break;
          }
        }
        const int row_s = tid / NH, q4 = (tid % NH) * 4;
        S.sf[q4 + 0][row_s] = sf_x.x; S.sf[q4 + 1][row_s] = sf_x.y;
        S.sf[q4 + 2][row_s] = sf_x.z; S.sf[q4 + 3][row_s] = sf_x.w;
        bar_sync(BAR_P, NPW * 32);
        if constexpr (NPW == 4) {
          switch (warp) {
            case 0: b4_prod_ev_q6_p2<0>(S, ga_v, gb_v, lane); break;
            case 1: b4_prod_ev_q6_p2<1>(S, ga_v, gb_v, lane); break;
            case 2: b4_prod_ev_q6_p2<2>(S, ga_v, gb_v, lane); break;
            default: b4_prod_ev_q6_p2<3>(S, ga_v, gb_v, lane); break;
          }
        } else {
          switch (warp) {
            case 0: b4_prod_ev_q6_p2<0>(S, ga_v, gb_v, lane); break;
            case 1: b4_prod_ev_q6_p2<1>(S, ga_v, gb_v, lane); break;
            case 2: b4_prod_ev_q6_p2<2>(S, ga_v, gb_v, lane); break;
            case 3: b4_prod_ev_q6_p2<3>(S, ga_v, gb_v, lane); break;
            case 4: b4_prod_ev_q6_p2<4>(S, ga_v, gb_v, lane); break;
            case 5: b4_prod_ev_q6_p2<5>(S, ga_v, gb_v, lane); break;
            case 6: b4_prod_ev_q6_p2<6>(S, ga_v, gb_v, lane); break;
            default: b4_prod_ev_q6_p2<7>(S, ga_v, gb_v, lane); break;
          }
        }
      } else {
        for (int v = tid; v < SF_F4; v += NPW * 32) {
          const float4 x = (v < valid_f4) ? __ldcs(sp_tile + v) : make_float4(0.f, 0.f, 0.f, 0.f);
          const int row_s = v / NH, q4 = (v % NH) * 4;
          S.sf[q4 + 0][row_s] = x.x; S.sf[q4 + 1][row_s] = x.y;
          S.sf[q4 + 2][row_s] = x.z; S.sf[q4 + 3][row_s] = x.w;
        }
        bar_sync(BAR_P, NPW * 32);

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
        bar_sync(BAR_P, NPW * 32);
      }

      // Overlapped producer-side ga1/gar1 BEFORE cc_rd -> keeps gdx/v1 global loads 100% off consumer warps!
      auto dot_h8_h8 = [](uint4 a, uint4 b, float& acc) {
        const float2 p0 = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&a.x), *reinterpret_cast<const __half2*>(&b.x)));
        const float2 p1 = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&a.y), *reinterpret_cast<const __half2*>(&b.y)));
        const float2 p2 = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&a.z), *reinterpret_cast<const __half2*>(&b.z)));
        const float2 p3 = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&a.w), *reinterpret_cast<const __half2*>(&b.w)));
        acc += (p0.x + p0.y) + (p1.x + p1.y) + (p2.x + p2.y) + (p3.x + p3.y);
      };
      if constexpr (RD_P == 2) {
        {
          constexpr int FPT = FC / 8, TPH = 32 / FPT, NJ = FPT / 8;
          const int head = sub / TPH, sub_h = sub % TPH, h_off = head * 32 + sub_h * 8;
          const int row0 = 2 * pp, row1 = row0 + 1;
          const int4 pi0 = S.pi[row0], pi1 = S.pi[row1];
          const bool v0 = (pi0.z >= 0), v1 = (pi1.z >= 0);
          float da0 = 0.f, db0 = 0.f, da1 = 0.f, db1 = 0.f;
          if (__all_sync(0xffffffff, v0 && v1 && pi0.x == pi1.x)) {
            const gx_t* gxa  = p.gdx + (size_t)pi0.x * F + h_off;
            const v1_t* va   = p.v1  + (size_t)pi0.x * F + h_off;
            const gx_t* gxb0 = p.gdx + (size_t)pi0.y * F + h_off;
            const v1_t* vb0  = p.v1  + (size_t)pi0.y * F + h_off;
            const gx_t* gxb1 = p.gdx + (size_t)pi1.y * F + h_off;
            const v1_t* vb1  = p.v1  + (size_t)pi1.y * F + h_off;
#if V16 && G16
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
              const int o0 = j * (TPH * 8);
              const uint4 ga   = __ldg(reinterpret_cast<const uint4*>(gxa  + o0));
              const uint4 v_a  = __ldg(reinterpret_cast<const uint4*>(va   + o0));
              const uint4 vb_0 = __ldg(reinterpret_cast<const uint4*>(vb0  + o0));
              const uint4 gb_0 = __ldg(reinterpret_cast<const uint4*>(gxb0 + o0));
              const uint4 vb_1 = __ldg(reinterpret_cast<const uint4*>(vb1  + o0));
              const uint4 gb_1 = __ldg(reinterpret_cast<const uint4*>(gxb1 + o0));
              dot_h8_h8(ga, vb_0, da0); dot_h8_h8(gb_0, v_a, db0);
              dot_h8_h8(ga, vb_1, da1); dot_h8_h8(gb_1, v_a, db1);
            }
#else
#pragma unroll 1
            for (int j = 0; j < NJ; ++j) {
              const int o0 = j * (TPH * 8);
              float g8[8], v8[8];
              b_load_f8(gxa + o0, g8); b_load_f8(vb0 + o0, v8);
#pragma unroll
              for (int k = 0; k < 8; ++k) da0 = fmaf(g8[k], v8[k], da0);
              b_load_f8(gxa + o0, g8); b_load_f8(vb1 + o0, v8);
#pragma unroll
              for (int k = 0; k < 8; ++k) da1 = fmaf(g8[k], v8[k], da1);
              b_load_f8(gxb0 + o0, g8); b_load_f8(va + o0, v8);
#pragma unroll
              for (int k = 0; k < 8; ++k) db0 = fmaf(g8[k], v8[k], db0);
              b_load_f8(gxb1 + o0, g8); b_load_f8(va + o0, v8);
#pragma unroll
              for (int k = 0; k < 8; ++k) db1 = fmaf(g8[k], v8[k], db1);
            }
#endif
          } else {
            auto do_one = [&](int4 pi, float& da, float& db) {
              const gx_t* gxa = p.gdx + (size_t)pi.x * F + h_off;
              const gx_t* gxb = p.gdx + (size_t)pi.y * F + h_off;
              const v1_t* va  = p.v1  + (size_t)pi.x * F + h_off;
              const v1_t* vb  = p.v1  + (size_t)pi.y * F + h_off;
#if V16 && G16
#pragma unroll
              for (int j = 0; j < NJ; ++j) {
                const int o0 = j * (TPH * 8);
                dot_h8_h8(__ldg(reinterpret_cast<const uint4*>(gxa + o0)), __ldg(reinterpret_cast<const uint4*>(vb + o0)), da);
                dot_h8_h8(__ldg(reinterpret_cast<const uint4*>(gxb + o0)), __ldg(reinterpret_cast<const uint4*>(va + o0)), db);
              }
#else
#pragma unroll 1
              for (int j = 0; j < NJ; ++j) {
                const int o0 = j * (TPH * 8);
                float g8[8], v8[8];
                b_load_f8(gxa + o0, g8); b_load_f8(vb + o0, v8);
#pragma unroll
                for (int k = 0; k < 8; ++k) da = fmaf(g8[k], v8[k], da);
                b_load_f8(gxb + o0, g8); b_load_f8(va + o0, v8);
#pragma unroll
                for (int k = 0; k < 8; ++k) db = fmaf(g8[k], v8[k], db);
              }
#endif
            };
            if (v0) do_one(pi0, da0, db0);
            if (v1) do_one(pi1, da1, db1);
          }
          if constexpr (TPH == 2) {
            da0 += __shfl_xor_sync(0xffffffff, da0, 1); db0 += __shfl_xor_sync(0xffffffff, db0, 1);
            da1 += __shfl_xor_sync(0xffffffff, da1, 1); db1 += __shfl_xor_sync(0xffffffff, db1, 1);
          }
          if (sub_h == 0) {
            S.ga1[head][row0] = da0; S.gar1[head][row0] = db0;
            S.ga1[head][row1] = da1; S.gar1[head][row1] = db1;
          }
        }
      } else {
        // RD_P == 1 (NPW == 8, NH == 8): 8 threads/pair load 2 head-groups (4 heads = 256B) per burst (2x MLP!)
        const int row = pp;
        const int4 pi = S.pi[row];
        const bool valid = (pi.z >= 0);
        const int sub_h = sub & 3;
        const int pi_x0 = __shfl_sync(0xffffffffu, pi.x, 0);
        const bool same_ax = __all_sync(0xffffffffu, valid && pi.x == pi_x0);
#if V16 && G16
        if constexpr ((HC / 2) % 2 == 0) {
#pragma unroll
          for (int hg0 = 0; hg0 < HC / 2; hg0 += 2) {
            const int hd0 = 2 * hg0 + (sub >> 2), hd1 = hd0 + 2;
            const int ho0 = hd0 * 32 + sub_h * 8, ho1 = hd1 * 32 + sub_h * 8;
            float da0 = 0.f, db0 = 0.f, da1 = 0.f, db1 = 0.f;
            if (same_ax) {
              uint4 ga0 = (lane < 8) ? __ldg(reinterpret_cast<const uint4*>(p.gdx + (size_t)pi_x0 * F + ho0)) : make_uint4(0u, 0u, 0u, 0u);
              uint4 va0 = (lane < 8) ? __ldg(reinterpret_cast<const uint4*>(p.v1  + (size_t)pi_x0 * F + ho0)) : make_uint4(0u, 0u, 0u, 0u);
              uint4 ga1 = (lane < 8) ? __ldg(reinterpret_cast<const uint4*>(p.gdx + (size_t)pi_x0 * F + ho1)) : make_uint4(0u, 0u, 0u, 0u);
              uint4 va1 = (lane < 8) ? __ldg(reinterpret_cast<const uint4*>(p.v1  + (size_t)pi_x0 * F + ho1)) : make_uint4(0u, 0u, 0u, 0u);
              const uint4 vb0 = __ldg(reinterpret_cast<const uint4*>(p.v1  + (size_t)pi.y * F + ho0));
              const uint4 gb0 = __ldg(reinterpret_cast<const uint4*>(p.gdx + (size_t)pi.y * F + ho0));
              const uint4 vb1 = __ldg(reinterpret_cast<const uint4*>(p.v1  + (size_t)pi.y * F + ho1));
              const uint4 gb1 = __ldg(reinterpret_cast<const uint4*>(p.gdx + (size_t)pi.y * F + ho1));
              ga0.x = __shfl_sync(0xffffffffu, ga0.x, sub); ga0.y = __shfl_sync(0xffffffffu, ga0.y, sub);
              ga0.z = __shfl_sync(0xffffffffu, ga0.z, sub); ga0.w = __shfl_sync(0xffffffffu, ga0.w, sub);
              va0.x = __shfl_sync(0xffffffffu, va0.x, sub); va0.y = __shfl_sync(0xffffffffu, va0.y, sub);
              va0.z = __shfl_sync(0xffffffffu, va0.z, sub); va0.w = __shfl_sync(0xffffffffu, va0.w, sub);
              ga1.x = __shfl_sync(0xffffffffu, ga1.x, sub); ga1.y = __shfl_sync(0xffffffffu, ga1.y, sub);
              ga1.z = __shfl_sync(0xffffffffu, ga1.z, sub); ga1.w = __shfl_sync(0xffffffffu, ga1.w, sub);
              va1.x = __shfl_sync(0xffffffffu, va1.x, sub); va1.y = __shfl_sync(0xffffffffu, va1.y, sub);
              va1.z = __shfl_sync(0xffffffffu, va1.z, sub); va1.w = __shfl_sync(0xffffffffu, va1.w, sub);
              dot_h8_h8(ga0, vb0, da0); dot_h8_h8(gb0, va0, db0);
              dot_h8_h8(ga1, vb1, da1); dot_h8_h8(gb1, va1, db1);
            } else if (valid) {
              const uint4 ga0 = __ldg(reinterpret_cast<const uint4*>(p.gdx + (size_t)pi.x * F + ho0));
              const uint4 vb0 = __ldg(reinterpret_cast<const uint4*>(p.v1  + (size_t)pi.y * F + ho0));
              const uint4 gb0 = __ldg(reinterpret_cast<const uint4*>(p.gdx + (size_t)pi.y * F + ho0));
              const uint4 va0 = __ldg(reinterpret_cast<const uint4*>(p.v1  + (size_t)pi.x * F + ho0));
              const uint4 ga1 = __ldg(reinterpret_cast<const uint4*>(p.gdx + (size_t)pi.x * F + ho1));
              const uint4 vb1 = __ldg(reinterpret_cast<const uint4*>(p.v1  + (size_t)pi.y * F + ho1));
              const uint4 gb1 = __ldg(reinterpret_cast<const uint4*>(p.gdx + (size_t)pi.y * F + ho1));
              const uint4 va1 = __ldg(reinterpret_cast<const uint4*>(p.v1  + (size_t)pi.x * F + ho1));
              dot_h8_h8(ga0, vb0, da0); dot_h8_h8(gb0, va0, db0);
              dot_h8_h8(ga1, vb1, da1); dot_h8_h8(gb1, va1, db1);
            }
            da0 += __shfl_xor_sync(0xffffffffu, da0, 1); da0 += __shfl_xor_sync(0xffffffffu, da0, 2);
            db0 += __shfl_xor_sync(0xffffffffu, db0, 1); db0 += __shfl_xor_sync(0xffffffffu, db0, 2);
            da1 += __shfl_xor_sync(0xffffffffu, da1, 1); da1 += __shfl_xor_sync(0xffffffffu, da1, 2);
            db1 += __shfl_xor_sync(0xffffffffu, db1, 1); db1 += __shfl_xor_sync(0xffffffffu, db1, 2);
            if (sub_h == 0) {
              S.ga1[hd0][row] = da0; S.gar1[hd0][row] = db0;
              S.ga1[hd1][row] = da1; S.gar1[hd1][row] = db1;
            }
          }
        } else
#endif
        {
#pragma unroll
          for (int hg = 0; hg < HC / 2; ++hg) {
            const int head = 2 * hg + (sub >> 2), h_off = head * 32 + sub_h * 8;
            float da = 0.f, db = 0.f;
            if (valid) {
              const gx_t* gxa = p.gdx + (size_t)pi.x * F + h_off;
              const gx_t* gxb = p.gdx + (size_t)pi.y * F + h_off;
              const v1_t* va  = p.v1  + (size_t)pi.x * F + h_off;
              const v1_t* vb  = p.v1  + (size_t)pi.y * F + h_off;
              float g8[8], v8[8];
              b_load_f8(gxa, g8); b_load_f8(vb, v8);
#pragma unroll
              for (int k = 0; k < 8; ++k) da = fmaf(g8[k], v8[k], da);
              b_load_f8(gxb, g8); b_load_f8(va, v8);
#pragma unroll
              for (int k = 0; k < 8; ++k) db = fmaf(g8[k], v8[k], db);
            }
            da += __shfl_xor_sync(0xffffffffu, da, 1); da += __shfl_xor_sync(0xffffffffu, da, 2);
            db += __shfl_xor_sync(0xffffffffu, db, 1); db += __shfl_xor_sync(0xffffffffu, db, 2);
            if (sub_h == 0) { S.ga1[head][row] = da; S.gar1[head][row] = db; }
          }
        }
      }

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
            for (int w = 0; w < cnt; ++w) sum += scr_cc[(w * NH + d) * TP_STR + row];
            cc_rd[rd][d] = sum * p.cdeg[d];
          });
        } else {
          b_unroll_c<0, NH>([&](auto dc) {
            constexpr int d = decltype(dc)::value;
            float sum = 0.f;
            b_unroll_c<0, 4>([&](auto wc) {
              constexpr int w = decltype(wc)::value;
              if constexpr ((b_deg_mask(w * MQ_B4, MQ_B4) >> d) & 1u)
                sum += scr_cc[(w * NH + d) * TP_STR + row];
            });
            cc_rd[rd][d] = sum * p.cdeg[d];
          });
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
              for (int w = 0; w < cnt; ++w) sum += scr_ga[(w * NH + d) * TP_STR + lane];
              S.ga2[d][lane] = sum;
            }
          });
        } else {
          b_unroll_c<0, NH>([&](auto dc) {
            constexpr int d = decltype(dc)::value;
            if ((d >> 1) == (warp - 4)) {
              constexpr int cnt = b_oct_cnt(d);
              float sum = 0.f;
#pragma unroll
              for (int w = 0; w < cnt; ++w) sum += scr_gr[(w * NH + d) * TP_STR + lane];
              S.gar2[d][lane] = sum;
            }
          });
        }
      } else if constexpr (NH == 4) {
        // All 4 producer warps participate (1 degree/warp -> zero idle warps, skip untouched warps!)
        b_unroll_c<0, 4>([&](auto dc) {
          constexpr int d = decltype(dc)::value;
          if (warp == d) {
            float sa = 0.f, sr = 0.f;
            b_unroll_c<0, 4>([&](auto wc) {
              constexpr int w = decltype(wc)::value;
              if constexpr ((b_deg_mask(w * MQ_B4, MQ_B4) >> d) & 1u) {
                sa += scr_ga[(w * NH + d) * TP_STR + lane];
                sr += scr_gr[(w * NH + d) * TP_STR + lane];
              }
            });
            S.ga2[d][lane] = sa;
            S.gar2[d][lane] = sr;
          }
        });
      } else if (warp == 0) {
        b_unroll_c<0, NH>([&](auto dc) {
          constexpr int d = decltype(dc)::value;
          float sum = 0.f;
          b_unroll_c<0, 4>([&](auto wc) {
            constexpr int w = decltype(wc)::value;
            if constexpr ((b_deg_mask(w * MQ_B4, MQ_B4) >> d) & 1u)
              sum += scr_ga[(w * NH + d) * TP_STR + lane];
          });
          S.ga2[d][lane] = sum;
        });
      } else if (warp == 1) {
        b_unroll_c<0, NH>([&](auto dc) {
          constexpr int d = decltype(dc)::value;
          float sum = 0.f;
          b_unroll_c<0, 4>([&](auto wc) {
            constexpr int w = decltype(wc)::value;
            if constexpr ((b_deg_mask(w * MQ_B4, MQ_B4) >> d) & 1u)
              sum += scr_gr[(w * NH + d) * TP_STR + lane];
          });
          S.gar2[d][lane] = sum;
        });
      }
      bar_sync(BAR_P, NPW * 32);
#pragma unroll 1
      for (int rd = 0; rd < RD_P; ++rd) {
        const int row = rd * PROD_PPR + pp;
        // Interleave j_r=0,1 monomial loads with WA@cc + dsilu -> hides 100% of radial table latency with only 12 regs!
        const int sh_e = p.sh_c[ch];
        const float tc = S.g1[row].w;
        const int fi = min(max((int)floorf(tc), 0), n_int_m1);
#if RAD16_D == 2
        const size_t t_base = (size_t)fi * (4 * R);
#else
        const size_t t_base = (size_t)fi * (3 * R);
#endif
        const float uu = tc - (float)fi;
        auto eval_sh_j = [&](int j) {
          const int k0 = j * (NQ * 2) + qt * 2;
          if (k0 < sh_e) {
            float z0 = WA[ch][NH][k0], z1 = WA[ch][NH][k0 + 1];
#pragma unroll
            for (int d = 0; d < NH; ++d) {
              z0 = fmaf(cc_rd[rd][d], WA[ch][d][k0], z0);
              z1 = fmaf(cc_rd[rd][d], WA[ch][d][k0 + 1], z1);
            }
            const float sg0 = __fdividef(1.f, 1.f + __expf(-z0));
            const float sg1 = __fdividef(1.f, 1.f + __expf(-z1));
            *reinterpret_cast<uint32_t*>(&S.DZ[ch][row][k0]) =
                b_pack16(sg0 * (1.f + z0 * (1.f - sg0)), sg1 * (1.f + z1 * (1.f - sg1)));
          } else {
            *reinterpret_cast<uint32_t*>(&S.DZ[ch][row][k0]) = 0u;
          }
        };
        auto store_du4 = [&](int off_c, float v0, float v1, float v2, float v3) {
#if BWD_DU16
          *reinterpret_cast<uint2*>(&S.DU[ch][row][off_c]) =
              make_uint2(b_pack16_clamp(v0, v1), b_pack16_clamp(v2, v3));
#else
          *reinterpret_cast<float4*>(&S.DU[ch][row][off_c]) = make_float4(v0, v1, v2, v3);
#endif
        };
        auto zero_du4 = [&](int off_c) {
#if BWD_DU16
          *reinterpret_cast<uint2*>(&S.DU[ch][row][off_c]) = make_uint2(0u, 0u);
#else
          *reinterpret_cast<float4*>(&S.DU[ch][row][off_c]) = make_float4(0.f, 0.f, 0.f, 0.f);
#endif
        };
        if constexpr ((RC / 4) >= 2 && (HU / 2) >= 2) {
          constexpr int H_MID = (HU / 2) / 2;
#if RAD16_D == 2
          // Mixed precision: exact FP32 d0 + FP16 (d1, d2) -> 128B (exact 1 cache line!), 2 LDGs, 8 regs!
          auto emit_radm_d4 = [&](int off_c, float4 d0, uint4 u12) {
            const float2 d1a = __half22float2(*reinterpret_cast<const __half2*>(&u12.x));
            const float2 d1b = __half22float2(*reinterpret_cast<const __half2*>(&u12.y));
            const float2 d2a = __half22float2(*reinterpret_cast<const __half2*>(&u12.z));
            const float2 d2b = __half22float2(*reinterpret_cast<const __half2*>(&u12.w));
            store_du4(off_c, fmaf(uu, fmaf(uu, d2a.x, d1a.x), d0.x), fmaf(uu, fmaf(uu, d2a.y, d1a.y), d0.y),
                             fmaf(uu, fmaf(uu, d2b.x, d1b.x), d0.z), fmaf(uu, fmaf(uu, d2b.y, d1b.y), d0.w));
          };
          const int off_c0 = qt * 4;
          float4 d0_0 = make_float4(0.f, 0.f, 0.f, 0.f); uint4 u12_0 = make_uint4(0u, 0u, 0u, 0u);
          if (off_c0 < r_e) {
            const __half* dp = tab_d + t_base + (off_c0 >> 4) * 64;
            const int q4 = (off_c0 & 15) >> 2;
            d0_0  = __ldg(reinterpret_cast<const float4*>(dp + q4 * 8));
            u12_0 = __ldg(reinterpret_cast<const uint4*>(dp + 32 + q4 * 8));
          }
#pragma unroll
          for (int j = 0; j < H_MID; ++j) eval_sh_j(j);
          if (off_c0 < r_e) emit_radm_d4(off_c0, d0_0, u12_0);
          else if (off_c0 < r_lim_p) zero_du4(off_c0);
          const int off_c1 = NQ * 4 + qt * 4;
          float4 d0_1 = make_float4(0.f, 0.f, 0.f, 0.f); uint4 u12_1 = make_uint4(0u, 0u, 0u, 0u);
          if (off_c1 < r_e) {
            const __half* dp = tab_d + t_base + (off_c1 >> 4) * 64;
            const int q4 = (off_c1 & 15) >> 2;
            d0_1  = __ldg(reinterpret_cast<const float4*>(dp + q4 * 8));
            u12_1 = __ldg(reinterpret_cast<const uint4*>(dp + 32 + q4 * 8));
          }
#pragma unroll
          for (int j = H_MID; j < HU / 2; ++j) eval_sh_j(j);
          if (off_c1 < r_e) emit_radm_d4(off_c1, d0_1, u12_1);
          else if (off_c1 < r_lim_p) zero_du4(off_c1);
#pragma unroll
          for (int j = 2; j < RC / 4; ++j) {
            const int off_c = j * (NQ * 4) + qt * 4;
            if (off_c < r_e) {
              const __half* dp = tab_d + t_base + (off_c >> 4) * 64;
              const int q4 = (off_c & 15) >> 2;
              emit_radm_d4(off_c, __ldg(reinterpret_cast<const float4*>(dp + q4 * 8)),
                                  __ldg(reinterpret_cast<const uint4*>(dp + 32 + q4 * 8)));
            } else if (off_c < r_lim_p) {
              zero_du4(off_c);
            }
          }
#else
          const int off_c0 = qt * 4;
          float4 d0_0, d1_0, d2_0;
          if (off_c0 < r_e) {
            const float* dp = tab_d + t_base + off_c0;
            d0_0 = __ldg(reinterpret_cast<const float4*>(dp + 0));
            d1_0 = __ldg(reinterpret_cast<const float4*>(dp + 16));
            d2_0 = __ldg(reinterpret_cast<const float4*>(dp + 32));
          }
#pragma unroll
          for (int j = 0; j < H_MID; ++j) eval_sh_j(j);
          if (off_c0 < r_e) {
            store_du4(off_c0, fmaf(uu, fmaf(uu, d2_0.x, d1_0.x), d0_0.x), fmaf(uu, fmaf(uu, d2_0.y, d1_0.y), d0_0.y),
                              fmaf(uu, fmaf(uu, d2_0.z, d1_0.z), d0_0.z), fmaf(uu, fmaf(uu, d2_0.w, d1_0.w), d0_0.w));
          } else if (off_c0 < r_lim_p) {
            zero_du4(off_c0);
          }
          const int off_c1 = NQ * 4 + qt * 4;
          float4 d0_1, d1_1, d2_1;
          if (off_c1 < r_e) {
            const float* dp = tab_d + t_base + (off_c1 >> 4) * 48 + (off_c1 & 15);
            d0_1 = __ldg(reinterpret_cast<const float4*>(dp + 0));
            d1_1 = __ldg(reinterpret_cast<const float4*>(dp + 16));
            d2_1 = __ldg(reinterpret_cast<const float4*>(dp + 32));
          }
#pragma unroll
          for (int j = H_MID; j < HU / 2; ++j) eval_sh_j(j);
          if (off_c1 < r_e) {
            store_du4(off_c1, fmaf(uu, fmaf(uu, d2_1.x, d1_1.x), d0_1.x), fmaf(uu, fmaf(uu, d2_1.y, d1_1.y), d0_1.y),
                              fmaf(uu, fmaf(uu, d2_1.z, d1_1.z), d0_1.z), fmaf(uu, fmaf(uu, d2_1.w, d1_1.w), d0_1.w));
          } else if (off_c1 < r_lim_p) {
            zero_du4(off_c1);
          }
#pragma unroll
          for (int j = 2; j < RC / 4; ++j) {
            const int off_c = j * (NQ * 4) + qt * 4;
            if (off_c < r_e) {
              const float* dp = tab_d + t_base + (off_c >> 4) * 48 + (off_c & 15);
              const float4 d0 = __ldg(reinterpret_cast<const float4*>(dp + 0));
              const float4 d1 = __ldg(reinterpret_cast<const float4*>(dp + 16));
              const float4 d2 = __ldg(reinterpret_cast<const float4*>(dp + 32));
              store_du4(off_c, fmaf(uu, fmaf(uu, d2.x, d1.x), d0.x), fmaf(uu, fmaf(uu, d2.y, d1.y), d0.y),
                               fmaf(uu, fmaf(uu, d2.z, d1.z), d0.z), fmaf(uu, fmaf(uu, d2.w, d1.w), d0.w));
            } else if (off_c < r_lim_p) {
              zero_du4(off_c);
            }
          }
#endif
        } else {
#pragma unroll
          for (int j = 0; j < HU / 2; ++j) eval_sh_j(j);
#pragma unroll
          for (int j = 0; j < RC / 4; ++j) {
            const int off_c = j * (NQ * 4) + qt * 4;
            if (off_c < r_e) {
#if RAD16_D == 2
              const __half* dp = tab_d + t_base + (off_c >> 4) * 64;
              const int q4 = (off_c & 15) >> 2;
              const float4 d0 = __ldg(reinterpret_cast<const float4*>(dp + q4 * 8));
              const uint4 u12 = __ldg(reinterpret_cast<const uint4*>(dp + 32 + q4 * 8));
              const float2 d1a = __half22float2(*reinterpret_cast<const __half2*>(&u12.x));
              const float2 d1b = __half22float2(*reinterpret_cast<const __half2*>(&u12.y));
              const float2 d2a = __half22float2(*reinterpret_cast<const __half2*>(&u12.z));
              const float2 d2b = __half22float2(*reinterpret_cast<const __half2*>(&u12.w));
              store_du4(off_c, fmaf(uu, fmaf(uu, d2a.x, d1a.x), d0.x), fmaf(uu, fmaf(uu, d2a.y, d1a.y), d0.y),
                               fmaf(uu, fmaf(uu, d2b.x, d1b.x), d0.z), fmaf(uu, fmaf(uu, d2b.y, d1b.y), d0.w));
#else
              const float* dp = tab_d + t_base + (off_c >> 4) * 48 + (off_c & 15);
              const float4 d0 = __ldg(reinterpret_cast<const float4*>(dp + 0));
              const float4 d1 = __ldg(reinterpret_cast<const float4*>(dp + 16));
              const float4 d2 = __ldg(reinterpret_cast<const float4*>(dp + 32));
              store_du4(off_c, fmaf(uu, fmaf(uu, d2.x, d1.x), d0.x), fmaf(uu, fmaf(uu, d2.y, d1.y), d0.y),
                               fmaf(uu, fmaf(uu, d2.z, d1.z), d0.z), fmaf(uu, fmaf(uu, d2.w, d1.w), d0.w));
#endif
            } else if (off_c < r_lim_p) {
              zero_du4(off_c);
            }
          }
        }
      }
      bar_arrive(1 + s, NTH);
    }
  } else {
    const int cw = warp - NPW;
    const int ch = cw / HC;
    const int h = cw % HC;
    const int g = lane >> 2, tig = lane & 3;
    const sm_t* Bc = B + ch * FC * KD_STR_E;
    const qk_t* qk_base = (ch ? p.qk2 : p.qk1) + h * 64;

    for (int i = 0, t = tile_of(0, tiles); t < tiles; ++i, t = tile_of(i, tiles)) {
      const int s = i % NST;
      bar_sync(1 + s, NTH);
      const Stage_t& S = st[s];
      B7V4Epi& E = Es[0];

      uint32_t vld_mask = 0u;
      uint32_t ga_pk[MT][2][4];
#if QK16 && (NPW == 4)
#pragma unroll
#else
#pragma unroll 1
#endif
      for (int mt = 0; mt < MT; ++mt) {
        const int r0 = mt * 16 + g, r1 = r0 + 8;
        const int4 pi0 = S.pi[r0], pi1 = S.pi[r1];
        const bool v0 = (pi0.z >= 0), v1 = (pi1.z >= 0);
        if (v0) vld_mask |= (1u << (mt * 2 + 0));
        if (v1) vld_mask |= (1u << (mt * 2 + 1));
        const float ce0 = S.g1[r0].x, ce1 = S.g1[r1].x;
        const float ga0 = (ch == 1) ? S.ga2[h][r0] : S.ga1[h][r0];
        const float ga1 = (ch == 1) ? S.ga2[h][r1] : S.ga1[h][r1];
        const float gb0 = (ch == 1) ? S.gar2[h][r0] : S.gar1[h][r0];
        const float gb1 = (ch == 1) ? S.gar2[h][r1] : S.gar1[h][r1];
        const float ce0_n = ce0 * inv_nc, ce1_n = ce1 * inv_nc;
        const float gs0 = ga0 * ce0_n, gs1 = ga1 * ce1_n;
        const float gr0 = gb0 * ce0_n, gr1 = gb1 * ce1_n;
        if (tig == 0) {
          if (v0) {
            float* P0 = &E.SCP[r0][h][0];
            if (ch == 0) {
              P0[0] = gs0; P0[1] = gr0;
              P0[2] = (ce0 != 0.f) ? S.sf[1 * (2 * NH) + h][r0] : 0.f;
              P0[3] = (ce0 != 0.f) ? S.sf[0 * (2 * NH) + h][r0] : 0.f;
            } else {
              P0[4] = gs0; P0[5] = gr0;
            }
          }
          if (v1) {
            float* P1 = &E.SCP[r1][h][0];
            if (ch == 0) {
              P1[0] = gs1; P1[1] = gr1;
              P1[2] = (ce1 != 0.f) ? S.sf[1 * (2 * NH) + h][r1] : 0.f;
              P1[3] = (ce1 != 0.f) ? S.sf[0 * (2 * NH) + h][r1] : 0.f;
            } else {
              P1[4] = gs1; P1[5] = gr1;
            }
          }
          const float sf00 = (v0 && ce0 != 0.f) ? S.sf[0 * (2 * NH) + ch * NH + h][r0] : 0.f;
          const float sf01 = (v0 && ce0 != 0.f) ? S.sf[1 * (2 * NH) + ch * NH + h][r0] : 0.f;
          const float sf10 = (v1 && ce1 != 0.f) ? S.sf[0 * (2 * NH) + ch * NH + h][r1] : 0.f;
          const float sf11 = (v1 && ce1 != 0.f) ? S.sf[1 * (2 * NH) + ch * NH + h][r1] : 0.f;
          E.GCE[cw][r0] = (v0 && ce0 != 0.f) ? __fdividef(fmaf(ga0, sf00, gb0 * sf01), ce0) : 0.f;
          E.GCE[cw][r1] = (v1 && ce1 != 0.f) ? __fdividef(fmaf(ga1, sf10, gb1 * sf11), ce1) : 0.f;
        }
#if QK16
        // Coalesced MMA-native QK16 [2(half)][4(tig)][2(q/k)][4]: 4-LDG burst per row (2x MLP, 1 branch, 0 spills!)
        const bool same_a = (pi1.x == pi0.x);
        const bool same_a_all = __all_sync(0xffffffffu, same_a);
        const qk_t* qk_t0 = qk_base + tig * 8;
        auto pack_gw = [](uint32_t qa_u, uint32_t ka_u, uint32_t qb_u, uint32_t kb_u,
                          float gss, float grs) -> uint32_t {
          const float2 fab = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&qa_u),
                                                    *reinterpret_cast<const __half2*>(&kb_u)));
          const float2 fba = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&qb_u),
                                                    *reinterpret_cast<const __half2*>(&ka_u)));
          return b_pack16_clamp(fmaf(gss, fab.x, grs * fba.x), fmaf(gss, fab.y, grs * fba.y));
        };
        uint4 ua0, ua1, ub1_0, ub1_1;
        {
          const qk_t* qa0_h = qk_t0 + (size_t)pi0.x * (2 * F);
          const qk_t* qb0_h = qk_t0 + (size_t)pi0.y * (2 * F);
          const qk_t* qb1_h = qk_t0 + (size_t)pi1.y * (2 * F);
          ua0 = __ldg(reinterpret_cast<const uint4*>(qa0_h));
          ua1 = __ldg(reinterpret_cast<const uint4*>(qa0_h + 32));
          const uint4 ub0_0 = __ldg(reinterpret_cast<const uint4*>(qb0_h));
          const uint4 ub0_1 = __ldg(reinterpret_cast<const uint4*>(qb0_h + 32));
          ub1_0 = __ldg(reinterpret_cast<const uint4*>(qb1_h));
          ub1_1 = __ldg(reinterpret_cast<const uint4*>(qb1_h + 32));
          const float gs0_s = gs0 * GWR_SCALE, gr0_s = gr0 * GWR_SCALE;
          ga_pk[mt][0][0] = pack_gw(ua0.x, ua0.z, ub0_0.x, ub0_0.z, gs0_s, gr0_s);
          ga_pk[mt][0][2] = pack_gw(ua0.y, ua0.w, ub0_0.y, ub0_0.w, gs0_s, gr0_s);
          ga_pk[mt][1][0] = pack_gw(ua1.x, ua1.z, ub0_1.x, ub0_1.z, gs0_s, gr0_s);
          ga_pk[mt][1][2] = pack_gw(ua1.y, ua1.w, ub0_1.y, ub0_1.w, gs0_s, gr0_s);
        }
        {
          if (!same_a_all && !same_a) {
            const qk_t* qa1_h = qk_t0 + (size_t)pi1.x * (2 * F);
            ua0 = __ldg(reinterpret_cast<const uint4*>(qa1_h));
            ua1 = __ldg(reinterpret_cast<const uint4*>(qa1_h + 32));
          }
          const float gs1_s = gs1 * GWR_SCALE, gr1_s = gr1 * GWR_SCALE;
          ga_pk[mt][0][1] = pack_gw(ua0.x, ua0.z, ub1_0.x, ub1_0.z, gs1_s, gr1_s);
          ga_pk[mt][0][3] = pack_gw(ua0.y, ua0.w, ub1_0.y, ub1_0.w, gs1_s, gr1_s);
          ga_pk[mt][1][1] = pack_gw(ua1.x, ua1.z, ub1_1.x, ub1_1.z, gs1_s, gr1_s);
          ga_pk[mt][1][3] = pack_gw(ua1.y, ua1.w, ub1_1.y, ub1_1.w, gs1_s, gr1_s);
        }
#else
        const float* qa0_p = qk_base + (size_t)pi0.x * (2 * F) + 4 * tig;
        const float* qb0_p = qk_base + (size_t)pi0.y * (2 * F) + 4 * tig;
        const float* qa1_p = qk_base + (size_t)pi1.x * (2 * F) + 4 * tig;
        const float* qb1_p = qk_base + (size_t)pi1.y * (2 * F) + 4 * tig;
        const bool same_a = (pi1.x == pi0.x);
        if (__all_sync(0xffffffff, same_a)) {
#pragma unroll
          for (int n2 = 0; n2 < 4; n2 += 2) {
            const int o0 = n2 * 16, o1 = (n2 + 1) * 16;
            const float4 fa0 = __ldg(reinterpret_cast<const float4*>(qa0_p + o0));
            const float4 fb0 = __ldg(reinterpret_cast<const float4*>(qb0_p + o0));
            const float4 fb1 = __ldg(reinterpret_cast<const float4*>(qb1_p + o0));
            const float4 fa0b = __ldg(reinterpret_cast<const float4*>(qa0_p + o1));
            const float4 fb0b = __ldg(reinterpret_cast<const float4*>(qb0_p + o1));
            const float4 fb1b = __ldg(reinterpret_cast<const float4*>(qb1_p + o1));
            ga_pk[mt][n2 >> 1][0] = b_pack16_clamp(fmaf(gs0, fa0.x * fb0.y, gr0 * fb0.x * fa0.y) * GWR_SCALE,
                                                   fmaf(gs0, fa0.z * fb0.w, gr0 * fb0.z * fa0.w) * GWR_SCALE);
            ga_pk[mt][n2 >> 1][1] = b_pack16_clamp(fmaf(gs1, fa0.x * fb1.y, gr1 * fb1.x * fa0.y) * GWR_SCALE,
                                                   fmaf(gs1, fa0.z * fb1.w, gr1 * fb1.z * fa0.w) * GWR_SCALE);
            ga_pk[mt][n2 >> 1][2] = b_pack16_clamp(fmaf(gs0, fa0b.x * fb0b.y, gr0 * fb0b.x * fa0b.y) * GWR_SCALE,
                                                   fmaf(gs0, fa0b.z * fb0b.w, gr0 * fb0b.z * fa0b.w) * GWR_SCALE);
            ga_pk[mt][n2 >> 1][3] = b_pack16_clamp(fmaf(gs1, fa0b.x * fb1b.y, gr1 * fb1b.x * fa0b.y) * GWR_SCALE,
                                                   fmaf(gs1, fa0b.z * fb1b.w, gr1 * fb1b.z * fa0b.w) * GWR_SCALE);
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
            ga_pk[mt][n2 >> 1][0] = b_pack16_clamp(fmaf(gs0, fa0.x * fb0.y, gr0 * fb0.x * fa0.y) * GWR_SCALE,
                                                   fmaf(gs0, fa0.z * fb0.w, gr0 * fb0.z * fa0.w) * GWR_SCALE);
            ga_pk[mt][n2 >> 1][2] = b_pack16_clamp(fmaf(gs0, fa0b.x * fb0b.y, gr0 * fb0b.x * fa0b.y) * GWR_SCALE,
                                                   fmaf(gs0, fa0b.z * fb0b.w, gr0 * fb0b.z * fa0b.w) * GWR_SCALE);
            ga_pk[mt][n2 >> 1][1] = b_pack16_clamp(fmaf(gs1, fa1.x * fb1.y, gr1 * fb1.x * fa1.y) * GWR_SCALE,
                                                   fmaf(gs1, fa1.z * fb1.w, gr1 * fb1.z * fa1.w) * GWR_SCALE);
            ga_pk[mt][n2 >> 1][3] = b_pack16_clamp(fmaf(gs1, fa1b.x * fb1b.y, gr1 * fb1b.x * fa1b.y) * GWR_SCALE,
                                                   fmaf(gs1, fa1b.z * fb1b.w, gr1 * fb1b.z * fa1b.w) * GWR_SCALE);
          }
        }
#endif
      }

      {
        float gc_acc[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int j = 0; j < 4; ++j) gc_acc[mt][j] = 0.f;
        const int sh_e_c = p.sh_c[ch];
        const int sh_lim = ((sh_e_c + 15) / 16) * 16;
#pragma unroll 1
        for (int nh0 = 0; nh0 < sh_lim; nh0 += 16) {
          const bool has_hi_sh = (nh0 + 8 < sh_e_c);
          uint32_t bf0[2][2], bf1[2][2];
          b_ldm_b2_16_trans(bf0, Bc + (h * 32 + 0)  * KD_STR_E + nh0, KD_STR_E, lane);
          b_ldm_b2_16_trans(bf1, Bc + (h * 32 + 16) * KD_STR_E + nh0, KD_STR_E, lane);
          uint32_t wb0, wb1;
          b_ldm_b1_16(wb0, wb1, &WA_sm[ch][0][nh0], SH + 8, lane);
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const int r0 = mt * 16 + g, r1 = r0 + 8;
            uint32_t va[4];
            {
              float gz0[4] = {0.f, 0.f, 0.f, 0.f};
              b_mma16(gz0, ga_pk[mt][0], bf0[0][0], bf0[0][1]);
              b_mma16(gz0, ga_pk[mt][1], bf1[0][0], bf1[0][1]);
              const int k0 = nh0 + 2 * tig;
              const float2 z00 = __half22float2(*reinterpret_cast<const __half2*>(&S.DZ[ch][r0][k0]));
              const float2 z10 = __half22float2(*reinterpret_cast<const __half2*>(&S.DZ[ch][r1][k0]));
              va[0] = b_pack16_clamp(gz0[0] * z00.x, gz0[1] * z00.y);
              va[1] = b_pack16_clamp(gz0[2] * z10.x, gz0[3] * z10.y);
            }
            if (has_hi_sh) {
              float gz1[4] = {0.f, 0.f, 0.f, 0.f};
              b_mma16(gz1, ga_pk[mt][0], bf0[1][0], bf0[1][1]);
              b_mma16(gz1, ga_pk[mt][1], bf1[1][0], bf1[1][1]);
              const int k1 = nh0 + 8 + 2 * tig;
              const float2 z01 = __half22float2(*reinterpret_cast<const __half2*>(&S.DZ[ch][r0][k1]));
              const float2 z11 = __half22float2(*reinterpret_cast<const __half2*>(&S.DZ[ch][r1][k1]));
              va[2] = b_pack16_clamp(gz1[0] * z01.x, gz1[1] * z01.y);
              va[3] = b_pack16_clamp(gz1[2] * z11.x, gz1[3] * z11.y);
            } else {
              va[2] = 0u; va[3] = 0u;
            }
            b_mma16(gc_acc[mt], va, wb0, wb1);
          }
        }
        // Flush E.GCD immediately so gc_acc (8 regs) is dead before the r_off loop!
        if (2 * tig < NH) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const int r0 = mt * 16 + g, r1 = r0 + 8;
            E.GCD[cw][2 * tig + 0][r0] = gc_acc[mt][0] * INV_GWR_SCALE;
            E.GCD[cw][2 * tig + 1][r0] = gc_acc[mt][1] * INV_GWR_SCALE;
            E.GCD[cw][2 * tig + 0][r1] = gc_acc[mt][2] * INV_GWR_SCALE;
            E.GCD[cw][2 * tig + 1][r1] = gc_acc[mt][3] * INV_GWR_SCALE;
          }
        }
      }

      float grr[MT][2];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) { grr[mt][0] = 0.f; grr[mt][1] = 0.f; }
      const int r_e_c = p.r_c[ch];
      const int r_lim = min(R_EFF, ((r_e_c + 15) / 16) * 16);
#pragma unroll 1
      for (int r_off = 0; r_off < r_lim; r_off += 16) {
        const bool has_hi_r = (r_off + 8 < r_e_c);
        uint32_t bf0[2][2], bf1[2][2];
        b_ldm_b2_16_trans(bf0, Bc + (h * 32 + 0)  * KD_STR_E + SH + r_off, KD_STR_E, lane);
        b_ldm_b2_16_trans(bf1, Bc + (h * 32 + 16) * KD_STR_E + SH + r_off, KD_STR_E, lane);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int r0 = mt * 16 + g, r1 = r0 + 8;
          {
            float gu0[4] = {0.f, 0.f, 0.f, 0.f};
            b_mma16(gu0, ga_pk[mt][0], bf0[0][0], bf0[0][1]);
            b_mma16(gu0, ga_pk[mt][1], bf1[0][0], bf1[0][1]);
            const int rc_i = r_off + 2 * tig;
#if BWD_DU16
            const float2 du0 = __half22float2(*reinterpret_cast<const __half2*>(&S.DU[ch][r0][rc_i]));
            const float2 du1 = __half22float2(*reinterpret_cast<const __half2*>(&S.DU[ch][r1][rc_i]));
#else
            const float2 du0 = *reinterpret_cast<const float2*>(&S.DU[ch][r0][rc_i]);
            const float2 du1 = *reinterpret_cast<const float2*>(&S.DU[ch][r1][rc_i]);
#endif
            grr[mt][0] = fmaf(gu0[0], du0.x, fmaf(gu0[1], du0.y, grr[mt][0]));
            grr[mt][1] = fmaf(gu0[2], du1.x, fmaf(gu0[3], du1.y, grr[mt][1]));
          }
          if (has_hi_r) {
            float gu1[4] = {0.f, 0.f, 0.f, 0.f};
            b_mma16(gu1, ga_pk[mt][0], bf0[1][0], bf0[1][1]);
            b_mma16(gu1, ga_pk[mt][1], bf1[1][0], bf1[1][1]);
            const int rc_i = r_off + 8 + 2 * tig;
#if BWD_DU16
            const float2 du0 = __half22float2(*reinterpret_cast<const __half2*>(&S.DU[ch][r0][rc_i]));
            const float2 du1 = __half22float2(*reinterpret_cast<const __half2*>(&S.DU[ch][r1][rc_i]));
#else
            const float2 du0 = *reinterpret_cast<const float2*>(&S.DU[ch][r0][rc_i]);
            const float2 du1 = *reinterpret_cast<const float2*>(&S.DU[ch][r1][rc_i]);
#endif
            grr[mt][0] = fmaf(gu1[0], du0.x, fmaf(gu1[1], du0.y, grr[mt][0]));
            grr[mt][1] = fmaf(gu1[2], du1.x, fmaf(gu1[3], du1.y, grr[mt][1]));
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
          E.GRR[cw][r0] = ((vld_mask >> (mt * 2 + 0)) & 1u) ? (grr[mt][0] * INV_GWR_SCALE) : 0.f;
          E.GRR[cw][r1] = ((vld_mask >> (mt * 2 + 1)) & 1u) ? (grr[mt][1] * INV_GWR_SCALE) : 0.f;
        }
      }

      bar_sync(BAR_C, NCW * 32);
      b4_epilogue(p, S, E, t, P, cw, lane, tile_of(i + NST, tiles) < tiles, 1 + NST + s);
    }
  }
}

// ===================================================================================== //

#else
#ifndef B3_CACHE_DF
#define B3_CACHE_DF 0
#endif

struct B7V3Stage {
#if PREC >= 2 && NCH_B == 2
  sm_t DZ[NCH_B][TP][SH + 8];
#else
  float DZ[NCH_B][TP][SH + 8];
#endif
  float DU[NCH_B][TP][R + 4];
  float ga2[NH][TP], gar2[NH][TP];
  float ga1[HC][TP], gar1[HC][TP];
  int4 pi[TP];
  float4 g0[TP], g1[TP];
  float sf[TP][2][2 * NH];
#if B3_CACHE_DF >= 1
  float DF[M][TP];
#endif
#if B3_CACHE_DF >= 2
  float GANG[M][TP];
#endif
};

struct alignas(16) B7V3Epi {
  float GCD[NCW][NH][TP];
  float GRR[NCW][TP], GCE[NCW][TP];
  alignas(16) float SCP[TP][NH][SC_STR];
  float GFV_SM[GFVS][TP];
};

static_assert(sizeof(B7V3Stage::DU) >= (size_t)4 * TP * NH * sizeof(float), "S.DU holds scr_cc");
static_assert(sizeof(B7V3Stage::DZ) + sizeof(B7V3Stage::DU) >= (size_t)3 * 4 * TP * NH * sizeof(float),
              "S.DU + S.DZ holds scr_cc + scr_ga + scr_gr");
static_assert(TP * NH * SC_STR >= EPI_PARTS * TP * 3, "E.SCP holds epilogue angular partials");

__device__ __forceinline__ int b3_gfv_col(int m, int row) {
  constexpr int VPR = GFVS / 4;
  constexpr int SHIFT = (32 / VPR >= 1) ? (32 / VPR) : 1;
  return row ^ (((m >> 2) * SHIFT) & (TP - 1));
}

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
#if defined(B3_SMEM_LIM) && (B3_CACHE_DF > 0)
static_assert(B7_V3_SMEM + B7_V3_STATIC_SMEM <= B3_SMEM_LIM,
              "bwd7_v3 total shared memory (dynamic + static) with B3_CACHE_DF exceeds SMEM limit");
#elif defined(SMEM)
static_assert(B7_V3_SMEM + B7_V3_STATIC_SMEM <= SMEM,
              "bwd7_v3 total shared memory (dynamic + static) exceeds build.py SMEM budget");
#endif

// NPW=4: 4 warps x 32 lanes (1 quarter per warp, 1 row per lane) with vectorized float4/float2 ev & gdev loads!
constexpr int MQ_B3 = M / 4;
template <int W>
__device__ __forceinline__ void b3_prod_ev_quarter(const B7Params& p, B7V3Stage& S, bool need_deg, bool rvalid, int4 pi,
                                                   float4 g0, float* scr_cc, float* scr_ga, float* scr_gr,
                                                   float ga_out[MQ_B3], float gb_out[MQ_B3], int row) {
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
#if B3_CACHE_DF >= 1
        S.DF[m][row] = dfs[idx];
#endif
        ga_out[k4 + idx] = gas[idx];
        gb_out[k4 + idx] = gbs[idx];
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
#if B3_CACHE_DF >= 1
        S.DF[m][row] = dfs[idx];
#endif
        ga_out[k2 + idx] = gas[idx];
        gb_out[k2 + idx] = gbs[idx];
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
  b_unroll_c<0, NH>([&](auto dc) {
    constexpr int d = decltype(dc)::value;
    if constexpr ((mask >> d) & 1u) {
      const int idx = (W * NH + d) * TP + row;
      scr_cc[idx] = cc[d];
      if (need_deg) { scr_ga[idx] = ga[d]; scr_gr[idx] = gr[d]; }
    }
  });
}

#if B3_CACHE_DF >= 2
template <int W, int CNT>
__device__ __forceinline__ void b3_prod_ev_gang(B7V3Stage& S, const float ga_in[CNT],
                                                const float gb_in[CNT], int row) {
  constexpr int m0 = W * CNT;
  const float* sf = &S.sf[row][0][0];
  b_unroll_c<0, CNT>([&](auto kc) {
    constexpr int k = decltype(kc)::value;
    constexpr int m = m0 + k;
    constexpr int en = b_entry_of_c(m);
    constexpr float par = (deg_of(en) & 1) ? -1.f : 1.f;
    S.GANG[m][row] = fmaf(sf[NH + en], ga_in[k], par * sf[3 * NH + en] * gb_in[k]);
  });
}
#endif

// Zero-divergence NPW=8 producer: each warp W=0..7 handles all TP=32 rows (row=lane) for octant W!
template <int W>
__device__ __forceinline__ void b3_prod_ev_octant(const B7Params& p, B7V3Stage& S, bool need_deg, bool rvalid, int4 pi,
                                                  float4 g0, float* scr_cc, float* scr_ga, float* scr_gr,
                                                  float ga_out[MC], float gb_out[MC], int row) {
  constexpr int m0 = W * MC;
  constexpr uint32_t mask = b_deg_mask(m0, MC);
  float cc[NH], ga[NH], gr[NH];
#pragma unroll
  for (int d = 0; d < NH; ++d) { cc[d] = 0.f; ga[d] = 0.f; gr[d] = 0.f; }
  const float* eva_p = p.ev + (size_t)pi.x * M + m0;
  const float* evb_p = p.ev + (size_t)pi.y * M + m0;
  const float* gda_p = p.gdev + (size_t)pi.x * M + m0;
  const float* gdb_p = p.gdev + (size_t)pi.y * M + m0;
  if constexpr (MC == 6) {
    float df_v[6];
    if constexpr ((m0 & 3) == 0) {
      const float4 ea0 = rvalid ? __ldg(reinterpret_cast<const float4*>(eva_p + 0)) : make_float4(0.f, 0.f, 0.f, 0.f);
      const float2 ea1 = rvalid ? __ldg(reinterpret_cast<const float2*>(eva_p + 4)) : make_float2(0.f, 0.f);
      const float4 eb0 = rvalid ? __ldg(reinterpret_cast<const float4*>(evb_p + 0)) : make_float4(0.f, 0.f, 0.f, 0.f);
      const float2 eb1 = rvalid ? __ldg(reinterpret_cast<const float2*>(evb_p + 4)) : make_float2(0.f, 0.f);
      df_v[0] = eb0.x - ea0.x; df_v[1] = eb0.y - ea0.y; df_v[2] = eb0.z - ea0.z;
      df_v[3] = eb0.w - ea0.w; df_v[4] = eb1.x - ea1.x; df_v[5] = eb1.y - ea1.y;
      if (need_deg && rvalid) {
        const float4 ga0 = __ldg(reinterpret_cast<const float4*>(gda_p + 0));
        const float2 ga1 = __ldg(reinterpret_cast<const float2*>(gda_p + 4));
        const float4 gb0 = __ldg(reinterpret_cast<const float4*>(gdb_p + 0));
        const float2 gb1 = __ldg(reinterpret_cast<const float2*>(gdb_p + 4));
        ga_out[0] = ga0.x; ga_out[1] = ga0.y; ga_out[2] = ga0.z; ga_out[3] = ga0.w; ga_out[4] = ga1.x; ga_out[5] = ga1.y;
        gb_out[0] = gb0.x; gb_out[1] = gb0.y; gb_out[2] = gb0.z; gb_out[3] = gb0.w; gb_out[4] = gb1.x; gb_out[5] = gb1.y;
      } else {
#pragma unroll
        for (int k = 0; k < 6; ++k) { ga_out[k] = 0.f; gb_out[k] = 0.f; }
      }
    } else {
      const float2 ea0 = rvalid ? __ldg(reinterpret_cast<const float2*>(eva_p + 0)) : make_float2(0.f, 0.f);
      const float4 ea1 = rvalid ? __ldg(reinterpret_cast<const float4*>(eva_p + 2)) : make_float4(0.f, 0.f, 0.f, 0.f);
      const float2 eb0 = rvalid ? __ldg(reinterpret_cast<const float2*>(evb_p + 0)) : make_float2(0.f, 0.f);
      const float4 eb1 = rvalid ? __ldg(reinterpret_cast<const float4*>(evb_p + 2)) : make_float4(0.f, 0.f, 0.f, 0.f);
      df_v[0] = eb0.x - ea0.x; df_v[1] = eb0.y - ea0.y; df_v[2] = eb1.x - ea1.x;
      df_v[3] = eb1.y - ea1.y; df_v[4] = eb1.z - ea1.z; df_v[5] = eb1.w - ea1.w;
      if (need_deg && rvalid) {
        const float2 ga0 = __ldg(reinterpret_cast<const float2*>(gda_p + 0));
        const float4 ga1 = __ldg(reinterpret_cast<const float4*>(gda_p + 2));
        const float2 gb0 = __ldg(reinterpret_cast<const float2*>(gdb_p + 0));
        const float4 gb1 = __ldg(reinterpret_cast<const float4*>(gdb_p + 2));
        ga_out[0] = ga0.x; ga_out[1] = ga0.y; ga_out[2] = ga1.x; ga_out[3] = ga1.y; ga_out[4] = ga1.z; ga_out[5] = ga1.w;
        gb_out[0] = gb0.x; gb_out[1] = gb0.y; gb_out[2] = gb1.x; gb_out[3] = gb1.y; gb_out[4] = gb1.z; gb_out[5] = gb1.w;
      } else {
#pragma unroll
        for (int k = 0; k < 6; ++k) { ga_out[k] = 0.f; gb_out[k] = 0.f; }
      }
    }
    b_unroll_c<0, 6>([&](auto kc) {
      constexpr int k = decltype(kc)::value;
      constexpr int m = m0 + k;
      constexpr int en = b_entry_of_c(m);
      constexpr int yi = b_yidx_c(m);
#if B3_CACHE_DF >= 1
      S.DF[m][row] = df_v[k];
#endif
      cc[en] = fmaf(df_v[k], df_v[k], cc[en]);
      if (need_deg) {
        const float y = ylm(yi, g0.x, g0.y, g0.z);
        constexpr float par = (deg_of(en) & 1) ? -1.f : 1.f;
        ga[en] = fmaf(ga_out[k], y, ga[en]);
        gr[en] = fmaf(gb_out[k] * par, y, gr[en]);
      }
    });
  } else {
    b_unroll_c<0, MC>([&](auto kc) {
      constexpr int k = decltype(kc)::value;
      constexpr int m = m0 + k;
      constexpr int en = b_entry_of_c(m);
      constexpr int yi = b_yidx_c(m);
      const float df = rvalid ? __ldg(p.ev + (size_t)pi.y * M + m) - __ldg(p.ev + (size_t)pi.x * M + m) : 0.f;
#if B3_CACHE_DF >= 1
      S.DF[m][row] = df;
#endif
      cc[en] = fmaf(df, df, cc[en]);
      const float gda = (need_deg && rvalid) ? __ldg(p.gdev + (size_t)pi.x * M + m) : 0.f;
      const float gdb = (need_deg && rvalid) ? __ldg(p.gdev + (size_t)pi.y * M + m) : 0.f;
      ga_out[k] = gda;
      gb_out[k] = gdb;
      if (need_deg) {
        const float y = ylm(yi, g0.x, g0.y, g0.z);
        constexpr float par = (deg_of(en) & 1) ? -1.f : 1.f;
        ga[en] = fmaf(gda, y, ga[en]);
        gr[en] = fmaf(gdb * par, y, gr[en]);
      }
    });
  }
  b_unroll_c<0, NH>([&](auto dc) {
    constexpr int d = decltype(dc)::value;
    if constexpr ((mask >> d) & 1u) {
      constexpr int sl = b_oct_slot(W, d);
      const int idx = (sl * NH + d) * TP + row;
      scr_cc[idx] = cc[d];
      if (need_deg) { scr_ga[idx] = ga[d]; scr_gr[idx] = gr[d]; }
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
  constexpr uint32_t mask = b_deg_mask_strided(P, EPI_PARTS, EPI_M);
  float gcd[NH];
  b_unroll_c<0, NH>([&](auto dc) {
    constexpr int d = decltype(dc)::value;
    float s = 0.f;
    if constexpr ((mask >> d) & 1u) {
#pragma unroll
      for (int w = 0; w < NCW; ++w) s += E.GCD[w][d][row];
    }
    gcd[d] = s;
  });
#if B3_CACHE_DF >= 2
  b_unroll_c<0, EPI_M>([&](auto kc) {
    constexpr int m = P + decltype(kc)::value * EPI_PARTS;
    constexpr int en = b_entry_of_c(m);
    constexpr int yi = b_yidx_c(m);
    E.GFV_SM[m][b3_gfv_col(m, row)] = -2.f * gcd[en] * p.cdeg[en] * S.DF[m][row];
    if (angular) {
      float ax, ay, az;
      dylm(yi, g0.x, g0.y, g0.z, ax, ay, az);
      const float G = S.GANG[m][row];
      gx = fmaf(G, ax, gx); gy = fmaf(G, ay, gy); gzv = fmaf(G, az, gzv);
    }
  });
#else
  const float* sf = &S.sf[row][0][0];
  b_unroll_c<0, EPI_M>([&](auto kc) {
    constexpr int m = P + decltype(kc)::value * EPI_PARTS;
    constexpr int en = b_entry_of_c(m);
    constexpr int yi = b_yidx_c(m);
#if B3_CACHE_DF >= 1
    const float df = S.DF[m][row];
#else
    const float df = __ldg(p.ev + (size_t)pi.y * M + m) - __ldg(p.ev + (size_t)pi.x * M + m);
#endif
    E.GFV_SM[m][b3_gfv_col(m, row)] = -2.f * gcd[en] * p.cdeg[en] * df;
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
#endif
}

__device__ __forceinline__ void b3_epi_part(int part, const B7Params& p, const B7V3Stage& S, B7V3Epi& E,
                                            bool angular, int row, float& gx, float& gy, float& gzv) {
  if constexpr (EPI_PARTS == 16) {
    switch (part) {
      case 0:  b3_epi_part_t<0>(p, S, E, angular, row, gx, gy, gzv); break;
      case 1:  b3_epi_part_t<1>(p, S, E, angular, row, gx, gy, gzv); break;
      case 2:  b3_epi_part_t<2>(p, S, E, angular, row, gx, gy, gzv); break;
      case 3:  b3_epi_part_t<3>(p, S, E, angular, row, gx, gy, gzv); break;
      case 4:  b3_epi_part_t<4>(p, S, E, angular, row, gx, gy, gzv); break;
      case 5:  b3_epi_part_t<5>(p, S, E, angular, row, gx, gy, gzv); break;
      case 6:  b3_epi_part_t<6>(p, S, E, angular, row, gx, gy, gzv); break;
      case 7:  b3_epi_part_t<7>(p, S, E, angular, row, gx, gy, gzv); break;
      case 8:  b3_epi_part_t<8>(p, S, E, angular, row, gx, gy, gzv); break;
      case 9:  b3_epi_part_t<9>(p, S, E, angular, row, gx, gy, gzv); break;
      case 10: b3_epi_part_t<10>(p, S, E, angular, row, gx, gy, gzv); break;
      case 11: b3_epi_part_t<11>(p, S, E, angular, row, gx, gy, gzv); break;
      case 12: b3_epi_part_t<12>(p, S, E, angular, row, gx, gy, gzv); break;
      case 13: b3_epi_part_t<13>(p, S, E, angular, row, gx, gy, gzv); break;
      case 14: b3_epi_part_t<14>(p, S, E, angular, row, gx, gy, gzv); break;
      default: b3_epi_part_t<15>(p, S, E, angular, row, gx, gy, gzv); break;
    }
  } else {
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
}

__device__ __forceinline__ void b3_epilogue(const B7Params& p, const B7V3Stage& S, B7V3Epi& E,
                                            int t, int P_tot, int cw, int lane, int ch,
                                            bool release_stage, int release_bar) {
  float* GFV = p.GFV_pair + (NCH_B == 1 ? (size_t)ch * p.pmax * GFVS : 0);
  const bool angular = (NCH_B == 2) || (ch == 1);
  const int ctid = cw * 32 + lane;
  const int n_valid = min(TP, P_tot - t * TP);

  // Step 1: 100% coalesced streaming stores of compact SC_pair[pq, h, 0..5] (25% less HBM!)
  if constexpr (NCH_B == 2) {
    const int total_f4 = max(0, n_valid) * (NSCP / 4);
    const float4* src_sc = reinterpret_cast<const float4*>(&E.SCP[0][0][0]);
    float4* dst_sc = reinterpret_cast<float4*>(p.SC_pair + (size_t)(t * TP) * NSCP);
    for (int v = ctid; v < total_f4; v += NCW * 32) __stcs(dst_sc + v, src_sc[v]);
  } else {
    const int total_heads = max(0, n_valid) * NH;
    for (int v = ctid; v < total_heads; v += NCW * 32) {
      const int row = v / NH, h = v % NH;
      const int pq = t * TP + row;
      const float* sp = &E.SCP[row][h][0];
      float* dst = p.SC_pair + ((size_t)pq * NH + h) * SC_STR;
      if (ch == 0) {
        __stcs(reinterpret_cast<float2*>(dst + 0), make_float2(sp[0], sp[1]));
        __stcs(reinterpret_cast<float2*>(dst + 2), make_float2(sp[2], sp[3]));
      } else {
        __stcs(reinterpret_cast<float2*>(dst + 4), make_float2(sp[4], sp[5]));
      }
    }
  }

  // Step 2: strided warp-balanced GEV -> E.GFV_SM + angular force partials
  float gx0 = 0.f, gy0 = 0.f, gz0 = 0.f;
  float gx1 = 0.f, gy1 = 0.f, gz1 = 0.f;
  if (cw < EPI_PARTS) b3_epi_part(cw, p, S, E, angular, lane, gx0, gy0, gz0);
  if constexpr (NCW == 4) b3_epi_part(cw + 4, p, S, E, angular, lane, gx1, gy1, gz1);

  constexpr int FW_WARPS = (NCW >= 8 && TP == 32) ? 8 : 1;
  const int ep_row = (FW_WARPS == 8) ? ((cw << 2) | (lane >> 3)) : lane;
  const int ep_tig = (FW_WARPS == 8) ? (lane & 7) : 0;
  int4 pi_f = make_int4(0, 0, -1, -1);
  float4 g0_f = make_float4(1.f, 0.f, 0.f, 1.f), g1_f = make_float4(0.f, 0.f, 1.f, 0.f);
  if (cw < FW_WARPS && ep_row < TP) {
    pi_f = S.pi[ep_row];
    g0_f = S.g0[ep_row];
    g1_f = S.g1[ep_row];
  }

  bar_sync(BAR_C, NCW * 32);
  // All consumer warps have finished reading S and E.SCP -> release producer stage EARLY!
  if (release_stage) bar_arrive(release_bar, NTH);

  float* ang_buf = &E.SCP[0][0][0];
  if (angular) {
    if (cw < EPI_PARTS && lane < TP) {
      ang_buf[(cw * 3 + 0) * TP + lane] = gx0;
      ang_buf[(cw * 3 + 1) * TP + lane] = gy0;
      ang_buf[(cw * 3 + 2) * TP + lane] = gz0;
      if constexpr (NCW == 4) {
        ang_buf[((cw + 4) * 3 + 0) * TP + lane] = gx1;
        ang_buf[((cw + 4) * 3 + 1) * TP + lane] = gy1;
        ang_buf[((cw + 4) * 3 + 2) * TP + lane] = gz1;
      }
    }
    bar_sync(BAR_C, NCW * 32);
  }

  if (cw < FW_WARPS && ep_row < TP) {
    float grr = 0.f, gce = 0.f;
#pragma unroll
    for (int w = ep_tig; w < NCW; w += FW_WARPS) { grr += E.GRR[w][ep_row]; gce += E.GCE[w][ep_row]; }
    float gx = 0.f, gy = 0.f, gzv = 0.f;
    if (angular) {
#pragma unroll
      for (int pt = ep_tig; pt < EPI_PARTS; pt += FW_WARPS) {
        gx  += ang_buf[(pt * 3 + 0) * TP + ep_row];
        gy  += ang_buf[(pt * 3 + 1) * TP + ep_row];
        gzv += ang_buf[(pt * 3 + 2) * TP + ep_row];
      }
    }
    if constexpr (FW_WARPS == 8) {
      auto sum8_ep = [](float v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        return v;
      };
      grr = sum8_ep(grr); gce = sum8_ep(gce);
      if (angular) { gx = sum8_ep(gx); gy = sum8_ep(gy); gzv = sum8_ep(gzv); }
    }
    if (ep_tig == 0) {
      if (pi_f.z >= 0) {
        const float rr = g0_f.w, ux = g0_f.x, uy = g0_f.y, uz = g0_f.z;
        const float fr = fmaf(grr, g1_f.z, gce * g1_f.y);
        float fx = fr * ux, fy = fr * uy, fz = fr * uz;
        if (angular) {
          const float proj = fmaf(gx, ux, fmaf(gy, uy, gzv * uz));
          const float inv_r = __fdividef(1.f, rr);
          fx = fmaf(gx - proj * ux, inv_r, fx);
          fy = fmaf(gy - proj * uy, inv_r, fy);
          fz = fmaf(gzv - proj * uz, inv_r, fz);
        }
        E.GFV_SM[M + 0][b3_gfv_col(M + 0, ep_row)] = fx;           E.GFV_SM[M + 1][b3_gfv_col(M + 1, ep_row)] = fy;           E.GFV_SM[M + 2][b3_gfv_col(M + 2, ep_row)] = fz;
        E.GFV_SM[M + 3][b3_gfv_col(M + 3, ep_row)] = fx * rr * ux; E.GFV_SM[M + 4][b3_gfv_col(M + 4, ep_row)] = fy * rr * uy; E.GFV_SM[M + 5][b3_gfv_col(M + 5, ep_row)] = fz * rr * uz;
      } else {
        E.GFV_SM[M + 0][b3_gfv_col(M + 0, ep_row)] = 0.f; E.GFV_SM[M + 1][b3_gfv_col(M + 1, ep_row)] = 0.f; E.GFV_SM[M + 2][b3_gfv_col(M + 2, ep_row)] = 0.f;
        E.GFV_SM[M + 3][b3_gfv_col(M + 3, ep_row)] = 0.f; E.GFV_SM[M + 4][b3_gfv_col(M + 4, ep_row)] = 0.f; E.GFV_SM[M + 5][b3_gfv_col(M + 5, ep_row)] = 0.f;
      }
    }
  }

  bar_sync(BAR_C, NCW * 32);
  constexpr int VECS_PER_ROW = GFVS / 4;
  const int total_vecs = max(0, n_valid) * VECS_PER_ROW;
  float4* dst_f4 = reinterpret_cast<float4*>(GFV + (size_t)(t * TP) * GFVS);
  for (int v = ctid; v < total_vecs; v += NCW * 32) {
    const int row = v / VECS_PER_ROW, c4 = (v % VECS_PER_ROW) * 4;
    const int col = b3_gfv_col(c4, row);
    __stcs(dst_f4 + v, make_float4(E.GFV_SM[c4 + 0][col], E.GFV_SM[c4 + 1][col],
                                   E.GFV_SM[c4 + 2][col], E.GFV_SM[c4 + 3][col]));
  }
}

template <bool CH0_HALF = false, int R_KT_T = (R / 8)>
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
  if (tile_of(0, tiles) >= tiles) return;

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

  const float inv_nc = p.scal[0], n_int = p.scal[2];

  if (warp < NPW) {
    const int pp = tid >> 3, sub = tid & 7;
    const int ch = (NCH_B == 1) ? ch0 : ((sub >> 2) & 1);
    const int cl = (NCH_B == 1) ? 0 : ch;
    const int qt = (NCH_B == 1) ? sub : (sub & 3);
    const bool need_deg = (NCH_B == 2) || (ch0 == 1);
    const radf_t* uv = ch ? p.u2v : p.u1v;
    const radd_t* ud = ch ? p.u2d : p.u1d;
    constexpr int NQ = (NCH_B == 1) ? 8 : 4;
    constexpr int HU = SH / NQ, RC = R / NQ;

    for (int i = 0, t = tile_of(0, tiles); t < tiles; ++i, t = tile_of(i, tiles)) {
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

      constexpr int SF_F4 = TP * 2 * (2 * NH / 4);
      const float4* sp_tile = reinterpret_cast<const float4*>(p.S_pair + (size_t)(t * TP) * (4 * NH));
      float4* sf_dst = reinterpret_cast<float4*>(&S.sf[0][0][0]);
      const int valid_f4 = max(0, min(TP, P - t * TP)) * 2 * (2 * NH / 4);
      for (int v = tid; v < SF_F4; v += NPW * 32) {
        sf_dst[v] = (v < valid_f4) ? __ldcs(sp_tile + v) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
      constexpr int PROD_M = M / NPW;
      float ga_q[PROD_M], gb_q[PROD_M];
      const int q_l = t * TP + lane;
      const bool rvalid = (lane < TP) && (q_l < P);
      const int4 pi_l = rvalid ? p.PI[q_l] : make_int4(0, 0, -1, -1);
      const float4 g0_l = rvalid ? p.PG[2 * q_l] : make_float4(1.f, 0.f, 0.f, 1.f);
      if (warp == 0 && lane < TP) {
        S.pi[lane] = pi_l;
        S.g0[lane] = g0_l;
        S.g1[lane] = rvalid ? p.PG[2 * q_l + 1] : make_float4(0.f, 0.f, 1.f, 0.f);
      }
      if constexpr (NPW == 4) {
        if (lane < TP) switch (warp) {
          case 0: b3_prod_ev_quarter<0>(p, S, need_deg, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, ga_q, gb_q, lane); break;
          case 1: b3_prod_ev_quarter<1>(p, S, need_deg, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, ga_q, gb_q, lane); break;
          case 2: b3_prod_ev_quarter<2>(p, S, need_deg, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, ga_q, gb_q, lane); break;
          default: b3_prod_ev_quarter<3>(p, S, need_deg, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, ga_q, gb_q, lane); break;
        }
      } else {
        if (lane < TP) switch (warp) {
          case 0: b3_prod_ev_octant<0>(p, S, need_deg, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, ga_q, gb_q, lane); break;
          case 1: b3_prod_ev_octant<1>(p, S, need_deg, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, ga_q, gb_q, lane); break;
          case 2: b3_prod_ev_octant<2>(p, S, need_deg, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, ga_q, gb_q, lane); break;
          case 3: b3_prod_ev_octant<3>(p, S, need_deg, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, ga_q, gb_q, lane); break;
          case 4: b3_prod_ev_octant<4>(p, S, need_deg, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, ga_q, gb_q, lane); break;
          case 5: b3_prod_ev_octant<5>(p, S, need_deg, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, ga_q, gb_q, lane); break;
          case 6: b3_prod_ev_octant<6>(p, S, need_deg, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, ga_q, gb_q, lane); break;
          default: b3_prod_ev_octant<7>(p, S, need_deg, rvalid, pi_l, g0_l, scr_cc, scr_ga, scr_gr, ga_q, gb_q, lane); break;
        }
      }
      bar_sync(BAR_P, NPW * 32);
#if B3_CACHE_DF >= 2
      if (need_deg && lane < TP) {
        if constexpr (NPW == 4) {
          switch (warp) {
            case 0: b3_prod_ev_gang<0, PROD_M>(S, ga_q, gb_q, lane); break;
            case 1: b3_prod_ev_gang<1, PROD_M>(S, ga_q, gb_q, lane); break;
            case 2: b3_prod_ev_gang<2, PROD_M>(S, ga_q, gb_q, lane); break;
            default: b3_prod_ev_gang<3, PROD_M>(S, ga_q, gb_q, lane); break;
          }
        } else {
          switch (warp) {
            case 0: b3_prod_ev_gang<0, PROD_M>(S, ga_q, gb_q, lane); break;
            case 1: b3_prod_ev_gang<1, PROD_M>(S, ga_q, gb_q, lane); break;
            case 2: b3_prod_ev_gang<2, PROD_M>(S, ga_q, gb_q, lane); break;
            case 3: b3_prod_ev_gang<3, PROD_M>(S, ga_q, gb_q, lane); break;
            case 4: b3_prod_ev_gang<4, PROD_M>(S, ga_q, gb_q, lane); break;
            case 5: b3_prod_ev_gang<5, PROD_M>(S, ga_q, gb_q, lane); break;
            case 6: b3_prod_ev_gang<6, PROD_M>(S, ga_q, gb_q, lane); break;
            default: b3_prod_ev_gang<7, PROD_M>(S, ga_q, gb_q, lane); break;
          }
        }
      }
#endif

      float cc_rd[RD_P][NH];
#pragma unroll
      for (int rd = 0; rd < RD_P; ++rd) {
        const int row = rd * PROD_PPR + pp;
        if (row >= TP) continue;
        if constexpr (NPW == 8) {
          b_unroll_c<0, NH>([&](auto dc) {
            constexpr int d = decltype(dc)::value;
            constexpr int cnt = b_oct_cnt(d);
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < cnt; ++w) sum += scr_cc[(w * NH + d) * TP + row];
            cc_rd[rd][d] = sum * p.cdeg[d];
          });
        } else {
          b_unroll_c<0, NH>([&](auto dc) {
            constexpr int d = decltype(dc)::value;
            float sum = 0.f;
            b_unroll_c<0, 4>([&](auto wc) {
              constexpr int w = decltype(wc)::value;
              if constexpr ((b_deg_mask(w * MQ_B3, MQ_B3) >> d) & 1u)
                sum += scr_cc[(w * NH + d) * TP + row];
            });
            cc_rd[rd][d] = sum * p.cdeg[d];
          });
        }
      }
      if (need_deg) {
        if constexpr (NPW == 8) {
          if (lane < TP) {
            if (warp < 4) {
              b_unroll_c<0, NH>([&](auto dc) {
                constexpr int d = decltype(dc)::value;
                if ((d >> 1) == warp) {
                  constexpr int cnt = b_oct_cnt(d);
                  float sum = 0.f;
#pragma unroll
                  for (int w = 0; w < cnt; ++w) sum += scr_ga[(w * NH + d) * TP + lane];
                  S.ga2[d][lane] = sum;
                }
              });
            } else {
              b_unroll_c<0, NH>([&](auto dc) {
                constexpr int d = decltype(dc)::value;
                if ((d >> 1) == (warp - 4)) {
                  constexpr int cnt = b_oct_cnt(d);
                  float sum = 0.f;
#pragma unroll
                  for (int w = 0; w < cnt; ++w) sum += scr_gr[(w * NH + d) * TP + lane];
                  S.gar2[d][lane] = sum;
                }
              });
            }
          }
        } else if (warp == 0 && lane < TP) {
          b_unroll_c<0, NH>([&](auto dc) {
            constexpr int d = decltype(dc)::value;
            float sum = 0.f;
            b_unroll_c<0, 4>([&](auto wc) {
              constexpr int w = decltype(wc)::value;
              if constexpr ((b_deg_mask(w * MQ_B3, MQ_B3) >> d) & 1u)
                sum += scr_ga[(w * NH + d) * TP + lane];
            });
            S.ga2[d][lane] = sum;
          });
        } else if (warp == 1 && lane < TP) {
          b_unroll_c<0, NH>([&](auto dc) {
            constexpr int d = decltype(dc)::value;
            float sum = 0.f;
            b_unroll_c<0, 4>([&](auto wc) {
              constexpr int w = decltype(wc)::value;
              if constexpr ((b_deg_mask(w * MQ_B3, MQ_B3) >> d) & 1u)
                sum += scr_gr[(w * NH + d) * TP + lane];
            });
            S.gar2[d][lane] = sum;
          });
        }
      }
      bar_sync(BAR_P, NPW * 32);

#pragma unroll 1
      for (int rd = 0; rd < RD_P; ++rd) {
        const int row = rd * PROD_PPR + pp;
        if (row >= TP) continue;
        const int4 pi = S.pi[row];
        const bool valid = pi.z >= 0;
        if (NCH_B == 2 || ch0 == 0) {
          if constexpr (HC == 8 && RD_P == 1) {
            // 256B-coalesced 2-heads/step across sub=0..7 + 4-way pi.x warp broadcast (-75% gxa/va loads!)
            const int sub_h = sub & 3;
            const int pi_x0 = __shfl_sync(0xffffffffu, pi.x, 0);
            const bool same_ax = __all_sync(0xffffffffu, valid && pi.x == pi_x0);
#pragma unroll
            for (int hg = 0; hg < 4; ++hg) {
              const int head = 2 * hg + (sub >> 2), h_off = head * 32 + sub_h * 8;
              float da = 0.f, db = 0.f;
              if (same_ax) {
                float ga8[8] = {}, va8[8] = {}, y[8];
                if (lane < 8) {
                  b_load_f8(p.gdx + (size_t)pi_x0 * F + h_off, ga8);
                  b_load_f8(p.v1  + (size_t)pi_x0 * F + h_off, va8);
                }
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                  ga8[k] = __shfl_sync(0xffffffffu, ga8[k], sub);
                  va8[k] = __shfl_sync(0xffffffffu, va8[k], sub);
                }
                b_load_f8(p.v1 + (size_t)pi.y * F + h_off, y);
#pragma unroll
                for (int k = 0; k < 8; ++k) da = fmaf(ga8[k], y[k], da);
                b_load_f8(p.gdx + (size_t)pi.y * F + h_off, y);
#pragma unroll
                for (int k = 0; k < 8; ++k) db = fmaf(y[k], va8[k], db);
              } else if (valid) {
                float x[8], y[8];
                b_load_f8(p.gdx + (size_t)pi.x * F + h_off, x);
                b_load_f8(p.v1  + (size_t)pi.y * F + h_off, y);
#pragma unroll
                for (int k = 0; k < 8; ++k) da = fmaf(x[k], y[k], da);
                b_load_f8(p.gdx + (size_t)pi.y * F + h_off, x);
                b_load_f8(p.v1  + (size_t)pi.x * F + h_off, y);
#pragma unroll
                for (int k = 0; k < 8; ++k) db = fmaf(x[k], y[k], db);
              }
              da += __shfl_xor_sync(0xffffffffu, da, 1); da += __shfl_xor_sync(0xffffffffu, da, 2);
              db += __shfl_xor_sync(0xffffffffu, db, 1); db += __shfl_xor_sync(0xffffffffu, db, 2);
              if (sub_h == 0) { S.ga1[head][row] = da; S.gar1[head][row] = db; }
            }
          } else {
            constexpr int FPT = FC / 8, TPH = 32 / FPT;
            const int head = sub / TPH, sub_h = sub % TPH;
            float da = 0.f, db = 0.f;
            if (valid) {
              const gx_t* gxa = p.gdx + (size_t)pi.x * F + head * 32 + sub_h * 8;
              const gx_t* gxb = p.gdx + (size_t)pi.y * F + head * 32 + sub_h * 8;
              const v1_t* va = p.v1 + (size_t)pi.x * F + head * 32 + sub_h * 8;
              const v1_t* vb = p.v1 + (size_t)pi.y * F + head * 32 + sub_h * 8;
#pragma unroll
              for (int j = 0; j < FPT / 8; ++j) {
                const int off_f = j * (TPH * 8);
                float x[8], y[8];
                b_load_f8(gxa + off_f, x);
                b_load_f8(vb + off_f, y);
#pragma unroll
                for (int k = 0; k < 8; ++k) da = fmaf(x[k], y[k], da);
                b_load_f8(gxb + off_f, x);
                b_load_f8(va + off_f, y);
#pragma unroll
                for (int k = 0; k < 8; ++k) db = fmaf(x[k], y[k], db);
              }
            }
            if constexpr (TPH == 2) {
              da += __shfl_xor_sync(0xffffffff, da, 1);
              db += __shfl_xor_sync(0xffffffff, db, 1);
            }
            if (sub_h == 0) { S.ga1[head][row] = da; S.gar1[head][row] = db; }
          }
        }
        constexpr int r_lim_c = (PREC < 2) ? (R_KT_T * 8) : R;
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
        const int fi = min(max((int)floorf(tc), 0), (int)n_int - 1);
        const float uu = tc - (float)fi;
#if RAD16_D == 2
        const size_t t_base = (size_t)fi * (4 * R);
#else
        const size_t t_base = (size_t)fi * (3 * R);
#endif
        const radd_t* tab_d = ud;
        if constexpr (RC % 4 == 0) {
#pragma unroll
          for (int j = 0; j < RC / 4; ++j) {
            const int off_c = j * (NQ * 4) + qt * 4;
            if (off_c < r_lim_c) {
#if RAD16_D == 2
              const __half* dp = tab_d + t_base + (off_c >> 4) * 64;
              const int q4 = (off_c & 15) >> 2;
              const float4 d0 = __ldg(reinterpret_cast<const float4*>(dp + q4 * 8));
              const uint4 u12 = __ldg(reinterpret_cast<const uint4*>(dp + 32 + q4 * 8));
              const float2 d1a = __half22float2(*reinterpret_cast<const __half2*>(&u12.x));
              const float2 d1b = __half22float2(*reinterpret_cast<const __half2*>(&u12.y));
              const float2 d2a = __half22float2(*reinterpret_cast<const __half2*>(&u12.z));
              const float2 d2b = __half22float2(*reinterpret_cast<const __half2*>(&u12.w));
              *reinterpret_cast<float4*>(&S.DU[cl][row][off_c]) = make_float4(
                  fmaf(uu, fmaf(uu, d2a.x, d1a.x), d0.x), fmaf(uu, fmaf(uu, d2a.y, d1a.y), d0.y),
                  fmaf(uu, fmaf(uu, d2b.x, d1b.x), d0.z), fmaf(uu, fmaf(uu, d2b.y, d1b.y), d0.w));
#else
              const float* dp = tab_d + t_base + (off_c >> 4) * 48 + (off_c & 15);
              const float4 d0 = __ldg(reinterpret_cast<const float4*>(dp + 0));
              const float4 d1 = __ldg(reinterpret_cast<const float4*>(dp + 16));
              const float4 d2 = __ldg(reinterpret_cast<const float4*>(dp + 32));
              float4 out;
              out.x = fmaf(uu, fmaf(uu, d2.x, d1.x), d0.x);
              out.y = fmaf(uu, fmaf(uu, d2.y, d1.y), d0.y);
              out.z = fmaf(uu, fmaf(uu, d2.z, d1.z), d0.z);
              out.w = fmaf(uu, fmaf(uu, d2.w, d1.w), d0.w);
              *reinterpret_cast<float4*>(&S.DU[cl][row][off_c]) = out;
#endif
            }
          }
        } else {
#pragma unroll
          for (int j = 0; j < RC / 2; ++j) {
            const int off_c = j * (NQ * 2) + qt * 2;
            if (off_c < r_lim_c) {
#if RAD16_D == 2
              const __half* dp = tab_d + t_base + (off_c >> 4) * 64;
              const int q4 = (off_c & 15) >> 2, h2 = (off_c & 3) >> 1;
              const float2 d0 = __ldg(reinterpret_cast<const float2*>(dp + q4 * 8 + h2 * 4));
              const float2 d1 = __half22float2(__ldg(reinterpret_cast<const __half2*>(dp + 32 + q4 * 8 + h2 * 2)));
              const float2 d2 = __half22float2(__ldg(reinterpret_cast<const __half2*>(dp + 32 + q4 * 8 + 4 + h2 * 2)));
              *reinterpret_cast<float2*>(&S.DU[cl][row][off_c]) = make_float2(
                  fmaf(uu, fmaf(uu, d2.x, d1.x), d0.x), fmaf(uu, fmaf(uu, d2.y, d1.y), d0.y));
#else
              const float* dp = tab_d + t_base + (off_c >> 4) * 48 + (off_c & 15);
              const float2 d0 = __ldg(reinterpret_cast<const float2*>(dp + 0));
              const float2 d1 = __ldg(reinterpret_cast<const float2*>(dp + 16));
              const float2 d2 = __ldg(reinterpret_cast<const float2*>(dp + 32));
              float2 out;
              out.x = fmaf(uu, fmaf(uu, d2.x, d1.x), d0.x);
              out.y = fmaf(uu, fmaf(uu, d2.y, d1.y), d0.y);
              *reinterpret_cast<float2*>(&S.DU[cl][row][off_c]) = out;
#endif
            }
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
    const qk_t* qk_base = (ch ? p.qk2 : p.qk1) + h * 64;

    for (int i = 0, t = tile_of(0, tiles); t < tiles; ++i, t = tile_of(i, tiles)) {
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
        const float ga0 = (ch == 1) ? S.ga2[h][r0] : S.ga1[h][r0];
        const float ga1 = (ch == 1) ? S.ga2[h][r1] : S.ga1[h][r1];
        const float gb0 = (ch == 1) ? S.gar2[h][r0] : S.gar1[h][r0];
        const float gb1 = (ch == 1) ? S.gar2[h][r1] : S.gar1[h][r1];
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
            E.GCE[cw][row] = vld ? (ga * sv + gb * svr) * inv_nc : 0.f;
          }
        }
      }

      const int sh_e_c = p.sh_c[ch];
      const int sh_lim_t = (CH0_HALF && ch == 0 && SH >= 64) ? min(SH / 2, ((sh_e_c + 15) / 16) * 16)
                                                            : (((sh_e_c + 15) / 16) * 16);
      constexpr int MT_O = (PREC < 2 && NTH > 384) ? MT : 1;
      constexpr int MT_I = MT / MT_O;
#pragma unroll 1
      for (int mto = 0; mto < MT_O; ++mto) {
        const int mt_base = mto * MT_I;
#if PREC >= 2
        uint32_t ga_pk[MT_I][2][4];
#else
        float GWr[MT_I][4][2][2];
#endif
#pragma unroll
        for (int mti = 0; mti < MT_I; ++mti) {
          const int mt = mt_base + mti;
          const int r0 = mt * 16 + g, r1 = r0 + 8;
          const int4 pi0 = S.pi[r0], pi1 = S.pi[r1];
          const float gs0 = gs_m[mt][0], gr0 = gr_m[mt][0];
          const float gs1 = gs_m[mt][1], gr1 = gr_m[mt][1];
#if QK16
          {
            const qk_t* qa0_h = qk_base + (size_t)pi0.x * (2 * F) + tig * 8;
            const qk_t* qb0_h = qk_base + (size_t)pi0.y * (2 * F) + tig * 8;
            const uint4 ua0 = __ldg(reinterpret_cast<const uint4*>(qa0_h));
            const uint4 ua1 = __ldg(reinterpret_cast<const uint4*>(qa0_h + 32));
            const uint4 ub0 = __ldg(reinterpret_cast<const uint4*>(qb0_h));
            const uint4 ub1 = __ldg(reinterpret_cast<const uint4*>(qb0_h + 32));
            uint32_t qa[4] = {ua0.x, ua0.y, ua1.x, ua1.y};
            uint32_t ka[4] = {ua0.z, ua0.w, ua1.z, ua1.w};
            uint32_t qb[4] = {ub0.x, ub0.y, ub1.x, ub1.y};
            uint32_t kb[4] = {ub0.z, ub0.w, ub1.z, ub1.w};
#pragma unroll
            for (int ntl = 0; ntl < 4; ++ntl) {
              const __half2 pab = __hmul2(*reinterpret_cast<const __half2*>(&qa[ntl]),
                                          *reinterpret_cast<const __half2*>(&kb[ntl]));
              const __half2 pba = __hmul2(*reinterpret_cast<const __half2*>(&qb[ntl]),
                                          *reinterpret_cast<const __half2*>(&ka[ntl]));
              const float2 fab = __half22float2(pab);
              const float2 fba = __half22float2(pba);
              const float gw00 = fmaf(gs0, fab.x, gr0 * fba.x);
              const float gw01 = fmaf(gs0, fab.y, gr0 * fba.y);
#if PREC >= 2
              ga_pk[mti][ntl >> 1][(ntl & 1) * 2 + 0] = b_pack16_clamp(gw00 * GWR_SCALE, gw01 * GWR_SCALE);
#else
              GWr[mti][ntl][0][0] = gw00; GWr[mti][ntl][0][1] = gw01;
#endif
            }
            if (pi1.x != pi0.x) {
              const qk_t* qa1_h = qk_base + (size_t)pi1.x * (2 * F) + tig * 8;
              const uint4 u1a0 = __ldg(reinterpret_cast<const uint4*>(qa1_h));
              const uint4 u1a1 = __ldg(reinterpret_cast<const uint4*>(qa1_h + 32));
              qa[0] = u1a0.x; qa[1] = u1a0.y; qa[2] = u1a1.x; qa[3] = u1a1.y;
              ka[0] = u1a0.z; ka[1] = u1a0.w; ka[2] = u1a1.z; ka[3] = u1a1.w;
            }
            const qk_t* qb1_h = qk_base + (size_t)pi1.y * (2 * F) + tig * 8;
            const uint4 u1b0 = __ldg(reinterpret_cast<const uint4*>(qb1_h));
            const uint4 u1b1 = __ldg(reinterpret_cast<const uint4*>(qb1_h + 32));
            qb[0] = u1b0.x; qb[1] = u1b0.y; qb[2] = u1b1.x; qb[3] = u1b1.y;
            kb[0] = u1b0.z; kb[1] = u1b0.w; kb[2] = u1b1.z; kb[3] = u1b1.w;
#pragma unroll
            for (int ntl = 0; ntl < 4; ++ntl) {
              const __half2 pab = __hmul2(*reinterpret_cast<const __half2*>(&qa[ntl]),
                                          *reinterpret_cast<const __half2*>(&kb[ntl]));
              const __half2 pba = __hmul2(*reinterpret_cast<const __half2*>(&qb[ntl]),
                                          *reinterpret_cast<const __half2*>(&ka[ntl]));
              const float2 fab = __half22float2(pab);
              const float2 fba = __half22float2(pba);
              const float gw10 = fmaf(gs1, fab.x, gr1 * fba.x);
              const float gw11 = fmaf(gs1, fab.y, gr1 * fba.y);
#if PREC >= 2
              ga_pk[mti][ntl >> 1][(ntl & 1) * 2 + 1] = b_pack16_clamp(gw10 * GWR_SCALE, gw11 * GWR_SCALE);
#else
              GWr[mti][ntl][1][0] = gw10; GWr[mti][ntl][1][1] = gw11;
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
              ga_pk[mti][ntl >> 1][(ntl & 1) * 2 + 0] = b_pack16(gw00 * GWR_SCALE, gw01 * GWR_SCALE);
              ga_pk[mti][ntl >> 1][(ntl & 1) * 2 + 1] = b_pack16(gw10 * GWR_SCALE, gw11 * GWR_SCALE);
#else
              GWr[mti][ntl][0][0] = gw00; GWr[mti][ntl][0][1] = gw01;
              GWr[mti][ntl][1][0] = gw10; GWr[mti][ntl][1][1] = gw11;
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
              ga_pk[mti][ntl >> 1][(ntl & 1) * 2 + 0] = b_pack16(gw00 * GWR_SCALE, gw01 * GWR_SCALE);
#else
              GWr[mti][ntl][0][0] = gw00; GWr[mti][ntl][0][1] = gw01;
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
              ga_pk[mti][ntl >> 1][(ntl & 1) * 2 + 1] = b_pack16(gw10 * GWR_SCALE, gw11 * GWR_SCALE);
#else
              GWr[mti][ntl][1][0] = gw10; GWr[mti][ntl][1][1] = gw11;
#endif
            }
          }
#endif
        }

#if PREC >= 2
        // Tensor-Core WA^T contraction: replaces 512 WA SMEM loads + 1024 FMAs + 32 shfl_xor
        // AND cuts register pressure by 24 regs (gc_acc[MT][4] = 8 regs vs gc[MT][2][8] = 32 regs)!
        float gc_acc[MT_I][4];
#pragma unroll
        for (int mti = 0; mti < MT_I; ++mti)
#pragma unroll
          for (int j = 0; j < 4; ++j) gc_acc[mti][j] = 0.f;
        const int sh_lim = (CH0_HALF && ch == 0) ? (SH / 2) : SH;
#pragma unroll 1
        for (int nh0 = 0; nh0 < sh_lim; nh0 += 16) {
          float gz[MT_I][2][4];
#pragma unroll
          for (int mti = 0; mti < MT_I; ++mti)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
              for (int j = 0; j < 4; ++j) gz[mti][nt][j] = 0.f;
#pragma unroll
          for (int kt = 0; kt < 2; ++kt) {
            uint32_t bfrag[2][2];
            b_ldm_b2_16_trans(bfrag, Bc + (h * 32 + kt * 16) * KD_STR + nh0, KD_STR, lane);
#pragma unroll
            for (int mti = 0; mti < MT_I; ++mti) {
              b_mma16(gz[mti][0], ga_pk[mti][kt], bfrag[0][0], bfrag[0][1]);
              b_mma16(gz[mti][1], ga_pk[mti][kt], bfrag[1][0], bfrag[1][1]);
            }
          }
          uint32_t wb0, wb1;
          b_ldm_b1_16(wb0, wb1, &WA_sm[cl][0][nh0], SH + 8, lane);
#pragma unroll
          for (int mti = 0; mti < MT_I; ++mti) {
            const int mt = mt_base + mti;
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
            va[0] = b_pack16(gz[mti][0][0] * z00.x, gz[mti][0][1] * z00.y);
            va[1] = b_pack16(gz[mti][0][2] * z10.x, gz[mti][0][3] * z10.y);
            va[2] = b_pack16(gz[mti][1][0] * z01.x, gz[mti][1][1] * z01.y);
            va[3] = b_pack16(gz[mti][1][2] * z11.x, gz[mti][1][3] * z11.y);
            b_mma16(gc_acc[mti], va, wb0, wb1);
          }
        }

        float grr[MT_I][2];
#pragma unroll
        for (int mti = 0; mti < MT_I; ++mti) { grr[mti][0] = 0.f; grr[mti][1] = 0.f; }
#pragma unroll 1
        for (int r_off = 0; r_off < R; r_off += 16) {
          float gu[MT_I][2][4];
#pragma unroll
          for (int mti = 0; mti < MT_I; ++mti)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
              for (int j = 0; j < 4; ++j) gu[mti][nt][j] = 0.f;
#pragma unroll
          for (int kt = 0; kt < 2; ++kt) {
            uint32_t bfrag[2][2];
            b_ldm_b2_16_trans(bfrag, Bc + (h * 32 + kt * 16) * KD_STR + SH + r_off, KD_STR, lane);
#pragma unroll
            for (int mti = 0; mti < MT_I; ++mti) {
              b_mma16(gu[mti][0], ga_pk[mti][kt], bfrag[0][0], bfrag[0][1]);
              b_mma16(gu[mti][1], ga_pk[mti][kt], bfrag[1][0], bfrag[1][1]);
            }
          }
#pragma unroll
          for (int mti = 0; mti < MT_I; ++mti) {
            const int mt = mt_base + mti;
            const int r0 = mt * 16 + g, r1 = r0 + 8;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
              const int rc_i = r_off + nt * 8 + 2 * tig;
              const float2 du0 = *reinterpret_cast<const float2*>(&S.DU[cl][r0][rc_i]);
              const float2 du1 = *reinterpret_cast<const float2*>(&S.DU[cl][r1][rc_i]);
              grr[mti][0] = fmaf(gu[mti][nt][0], du0.x, fmaf(gu[mti][nt][1], du0.y, grr[mti][0]));
              grr[mti][1] = fmaf(gu[mti][nt][2], du1.x, fmaf(gu[mti][nt][3], du1.y, grr[mti][1]));
            }
          }
        }
#pragma unroll
        for (int mti = 0; mti < MT_I; ++mti) {
          const int mt = mt_base + mti;
          const int r0 = mt * 16 + g, r1 = r0 + 8;
          grr[mti][0] += __shfl_xor_sync(0xffffffff, grr[mti][0], 1);
          grr[mti][0] += __shfl_xor_sync(0xffffffff, grr[mti][0], 2);
          grr[mti][1] += __shfl_xor_sync(0xffffffff, grr[mti][1], 1);
          grr[mti][1] += __shfl_xor_sync(0xffffffff, grr[mti][1], 2);
          if (tig == 0) {
            E.GRR[cw][r0] = ((vld_mask >> (mt * 2 + 0)) & 1u) ? (grr[mti][0] * INV_GWR_SCALE) : 0.f;
            E.GRR[cw][r1] = ((vld_mask >> (mt * 2 + 1)) & 1u) ? (grr[mti][1] * INV_GWR_SCALE) : 0.f;
          }
          if (2 * tig < NH) {
            E.GCD[cw][2 * tig + 0][r0] = gc_acc[mti][0] * INV_GWR_SCALE;
            E.GCD[cw][2 * tig + 1][r0] = gc_acc[mti][1] * INV_GWR_SCALE;
            E.GCD[cw][2 * tig + 0][r1] = gc_acc[mti][2] * INV_GWR_SCALE;
            E.GCD[cw][2 * tig + 1][r1] = gc_acc[mti][3] * INV_GWR_SCALE;
          }
        }
#else
        // TF32 path (PREC=0/1): MT_O split for NTH > 384 (NH=8) + nh0 += 16 -> ZERO register spills!
        {
          float dcf[MT_I][4][4];
#pragma unroll
          for (int mti = 0; mti < MT_I; ++mti)
#pragma unroll
            for (int ntl = 0; ntl < 4; ++ntl)
#pragma unroll
              for (int j = 0; j < 4; ++j) dcf[mti][ntl][j] = 0.f;
#pragma unroll 1
          for (int kt = 0; kt < R_KT_T; ++kt) {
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
            for (int mti = 0; mti < MT_I; ++mti) {
              const int mt = mt_base + mti;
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
                mma(dcf[mti][ntl], alo, bh[ntl][0], bh[ntl][1]);
                mma(dcf[mti][ntl], ahi, bl[ntl][0], bl[ntl][1]);
#endif
                mma(dcf[mti][ntl], ahi, bh[ntl][0], bh[ntl][1]);
              }
            }
          }
#pragma unroll
          for (int mti = 0; mti < MT_I; ++mti) {
            const int mt = mt_base + mti;
            const int r0 = mt * 16 + g, r1 = r0 + 8;
            float gq0 = 0.f, gq1 = 0.f;
#pragma unroll
            for (int ntl = 0; ntl < 4; ++ntl) {
              gq0 = fmaf(GWr[mti][ntl][0][0], dcf[mti][ntl][0], fmaf(GWr[mti][ntl][0][1], dcf[mti][ntl][1], gq0));
              gq1 = fmaf(GWr[mti][ntl][1][0], dcf[mti][ntl][2], fmaf(GWr[mti][ntl][1][1], dcf[mti][ntl][3], gq1));
            }
            gq0 += __shfl_xor_sync(0xffffffff, gq0, 1); gq0 += __shfl_xor_sync(0xffffffff, gq0, 2);
            gq1 += __shfl_xor_sync(0xffffffff, gq1, 1); gq1 += __shfl_xor_sync(0xffffffff, gq1, 2);
            if (tig == 0) {
              E.GRR[cw][r0] = ((vld_mask >> (mt * 2 + 0)) & 1u) ? gq0 : 0.f;
              E.GRR[cw][r1] = ((vld_mask >> (mt * 2 + 1)) & 1u) ? gq1 : 0.f;
            }
          }
        }
        float gc[MT_I][2][NH];
#pragma unroll
        for (int mti = 0; mti < MT_I; ++mti)
#pragma unroll
          for (int d = 0; d < NH; ++d) { gc[mti][0][d] = 0.f; gc[mti][1][d] = 0.f; }
        uint32_t gwhi[MT_I][4][4];
#if PREC == 0
        uint32_t gwlo[MT_I][4][4];
#endif
        {
          const bool odd = tig & 1;
#pragma unroll
          for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
            for (int mti = 0; mti < MT_I; ++mti) {
              const float x00 = __shfl_sync(0xffffffff, GWr[mti][kt][0][0], src0);
              const float x01 = __shfl_sync(0xffffffff, GWr[mti][kt][0][1], src0);
              const float x10 = __shfl_sync(0xffffffff, GWr[mti][kt][1][0], src0);
              const float x11 = __shfl_sync(0xffffffff, GWr[mti][kt][1][1], src0);
              const float y00 = __shfl_sync(0xffffffff, GWr[mti][kt][0][0], src1);
              const float y01 = __shfl_sync(0xffffffff, GWr[mti][kt][0][1], src1);
              const float y10 = __shfl_sync(0xffffffff, GWr[mti][kt][1][0], src1);
              const float y11 = __shfl_sync(0xffffffff, GWr[mti][kt][1][1], src1);
              const float av[4] = {odd ? x01 : x00, odd ? x11 : x10, odd ? y01 : y00, odd ? y11 : y10};
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                gwhi[mti][kt][j] = tf32(av[j]);
#if PREC == 0
                gwlo[mti][kt][j] = tlo(av[j] - __uint_as_float(gwhi[mti][kt][j]));
#endif
              }
            }
          }
        }
#pragma unroll 1
        for (int nh0 = 0; nh0 < sh_lim_t; nh0 += 16) {
          float gz[MT_I][2][4];
#pragma unroll
          for (int mti = 0; mti < MT_I; ++mti)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
              for (int j = 0; j < 4; ++j) gz[mti][nt][j] = 0.f;
#pragma unroll
          for (int kt = 0; kt < 4; ++kt) {
            uint32_t wraw[2][2], bh[2][2];
#if PREC == 0
            uint32_t bl[2][2];
#endif
            ldm_b2(wraw, Bwc + nh0 * BSW + h * 32 + kt * 8, BSW, lane);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
              for (int j = 0; j < 2; ++j) {
                const float v = __uint_as_float(wraw[nt][j]);
                bh[nt][j] = tf32(v);
#if PREC == 0
                bl[nt][j] = tlo(v - __uint_as_float(bh[nt][j]));
#endif
              }
#pragma unroll
            for (int mti = 0; mti < MT_I; ++mti) {
#pragma unroll
              for (int nt = 0; nt < 2; ++nt) {
#if PREC == 0
                mma(gz[mti][nt], gwlo[mti][kt], bh[nt][0], bh[nt][1]);
                mma(gz[mti][nt], gwhi[mti][kt], bl[nt][0], bl[nt][1]);
#endif
                mma(gz[mti][nt], gwhi[mti][kt], bh[nt][0], bh[nt][1]);
              }
            }
          }
#pragma unroll
          for (int mti = 0; mti < MT_I; ++mti) {
            const int mt = mt_base + mti;
            const int r0 = mt * 16 + g, r1 = r0 + 8;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
              const int k = nh0 + nt * 8 + 2 * tig;
              const float2 z0 = *reinterpret_cast<const float2*>(&S.DZ[cl][r0][k]);
              const float2 z1 = *reinterpret_cast<const float2*>(&S.DZ[cl][r1][k]);
              const float v00 = gz[mti][nt][0] * z0.x, v01 = gz[mti][nt][1] * z0.y;
              const float v10 = gz[mti][nt][2] * z1.x, v11 = gz[mti][nt][3] * z1.y;
#pragma unroll
              for (int d = 0; d < NH; ++d) {
                gc[mti][0][d] = fmaf(v00, WA[cl][d][k], fmaf(v01, WA[cl][d][k + 1], gc[mti][0][d]));
                gc[mti][1][d] = fmaf(v10, WA[cl][d][k], fmaf(v11, WA[cl][d][k + 1], gc[mti][1][d]));
              }
            }
          }
        }
#pragma unroll
        for (int mti = 0; mti < MT_I; ++mti) {
          const int mt = mt_base + mti;
          const int r0 = mt * 16 + g, r1 = r0 + 8;
#pragma unroll
          for (int d = 0; d < NH; ++d) {
            gc[mti][0][d] += __shfl_xor_sync(0xffffffff, gc[mti][0][d], 1);
            gc[mti][0][d] += __shfl_xor_sync(0xffffffff, gc[mti][0][d], 2);
            gc[mti][1][d] += __shfl_xor_sync(0xffffffff, gc[mti][1][d], 1);
            gc[mti][1][d] += __shfl_xor_sync(0xffffffff, gc[mti][1][d], 2);
          }
          if (tig == 0) {
#pragma unroll
            for (int d = 0; d < NH; ++d) {
              E.GCD[cw][d][r0] = gc[mti][0][d];
              E.GCD[cw][d][r1] = gc[mti][1][d];
            }
          }
        }
#endif
      }

      bar_sync(BAR_C, NCW * 32);
      b3_epilogue(p, S, E, t, P, cw, lane, ch0, tile_of(i + NST, tiles) < tiles, 1 + NST + s);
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
  const qk_t *__restrict__ qk1, *__restrict__ qk2;
  const gx_t *__restrict__ gdx;
  const wst_t *__restrict__ Wst;
  const float *__restrict__ SC_pair;
  const float *__restrict__ GFV_pair;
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
#if GSPLIT > 1
  // Single-barrier reduction buffer (GSPLIT==2: only part==1 writes -> 10.75 KB SMEM, 1 __syncthreads!)
  __shared__ float red[GSPLIT == 2 ? (GW_BWD / 2) : GW_BWD][GSPLIT == 2 ? 5 : 1][32][4];
  __shared__ float reds[GSPLIT == 2 ? (GW_BWD / 2) : GW_BWD][32];
#endif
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
  const int sc_off = h * SC_STR + sc_g, sh_base = h_loc * 8;
  const int sub8 = lane & 7;
#if QK16 && (WST_FMT == 1)
  const int wst_lane_off = (sub8 & 3) * 8 + (sub8 >> 2) * 4;
#endif
  auto wst_ptrs = [&](int pq, const wst_t*& w1p, const wst_t*& w2p) {
#if QK16 && (WST_FMT == 1)
    w1p = p.Wst + (size_t)pq * (2 * F) + h * 32 + wst_lane_off;
    w2p = w1p + F;
#else
    w1p = p.Wst + (size_t)pq * (2 * F) + h * 64 + f_loc;
    w2p = w1p + 32;
#endif
  };

  auto step_slot = [&](int b, int pq, bool rev, float sc_l) {
    const wst_t *w1p, *w2p;
    wst_ptrs(pq, w1p, w2p);
    const float4 w1 = b_load_wst4(w1p), w2 = b_load_wst4(w2p);
    float q1[4], k1[4], q2[4], k2[4];
    b_load_qk4(p.qk1 + (size_t)b * (2 * F) + f_base * 2, q1, k1);
    b_load_qk4(p.qk2 + (size_t)b * (2 * F) + f_base * 2, q2, k2);
    const float4 gx = b_load_gx4(p.gdx + (size_t)b * F + f_base);
    float gfv_v = 0.f;
    if (my_m_valid) {
      const float* gp0 = p.GFV_pair + (size_t)pq * GFVS + my_m;
      gfv_v = __ldg(gp0);
      if constexpr (NCH_B == 1) gfv_v += __ldg(gp0 + (size_t)p.pmax * GFVS);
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

#if QK16 && G16 && (WST_FMT == 1)
  struct GatherRaw {
    uint2 w1, w2;
    uint2 gx;
    uint4 qk1, qk2;
    float gfv;
  };
  auto load_raw = [&](int b, int pq, GatherRaw& r) {
    const wst_t *w1p, *w2p;
    wst_ptrs(pq, w1p, w2p);
    r.w1 = __ldg(reinterpret_cast<const uint2*>(w1p));
    r.w2 = __ldg(reinterpret_cast<const uint2*>(w2p));
    r.qk1 = __ldg(reinterpret_cast<const uint4*>(p.qk1 + (size_t)b * (2 * F) + f_base * 2));
    r.qk2 = __ldg(reinterpret_cast<const uint4*>(p.qk2 + (size_t)b * (2 * F) + f_base * 2));
    r.gx  = __ldg(reinterpret_cast<const uint2*>(p.gdx + (size_t)b * F + f_base));
    r.gfv = 0.f;
    if (my_m_valid) {
      const float* gp0 = p.GFV_pair + (size_t)pq * GFVS + my_m;
      r.gfv = __ldg(gp0);
      if constexpr (NCH_B == 1) r.gfv += __ldg(gp0 + (size_t)p.pmax * GFVS);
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
      const float2 q10 = __half22float2(*reinterpret_cast<const __half2*>(&r.qk1.x));
      const float2 q11 = __half22float2(*reinterpret_cast<const __half2*>(&r.qk1.y));
      const float2 k10 = __half22float2(*reinterpret_cast<const __half2*>(&r.qk1.z));
      const float2 k11 = __half22float2(*reinterpret_cast<const __half2*>(&r.qk1.w));
      acc[0][0] = fmaf(s0 * w10.x, k10.x, acc[0][0]); acc[1][0] = fmaf(s1 * w10.x, q10.x, acc[1][0]);
      acc[0][1] = fmaf(s0 * w10.y, k10.y, acc[0][1]); acc[1][1] = fmaf(s1 * w10.y, q10.y, acc[1][1]);
      acc[0][2] = fmaf(s0 * w11.x, k11.x, acc[0][2]); acc[1][2] = fmaf(s1 * w11.x, q11.x, acc[1][2]);
      acc[0][3] = fmaf(s0 * w11.y, k11.y, acc[0][3]); acc[1][3] = fmaf(s1 * w11.y, q11.y, acc[1][3]);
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
      const float2 q20 = __half22float2(*reinterpret_cast<const __half2*>(&r.qk2.x));
      const float2 q21 = __half22float2(*reinterpret_cast<const __half2*>(&r.qk2.y));
      const float2 k20 = __half22float2(*reinterpret_cast<const __half2*>(&r.qk2.z));
      const float2 k21 = __half22float2(*reinterpret_cast<const __half2*>(&r.qk2.w));
      acc[3][0] = fmaf(s3 * w20.x, k20.x, acc[3][0]); acc[4][0] = fmaf(s4 * w20.x, q20.x, acc[4][0]);
      acc[3][1] = fmaf(s3 * w20.y, k20.y, acc[3][1]); acc[4][1] = fmaf(s4 * w20.y, q20.y, acc[4][1]);
      acc[3][2] = fmaf(s3 * w21.x, k21.x, acc[3][2]); acc[4][2] = fmaf(s4 * w21.x, q21.x, acc[4][2]);
      acc[3][3] = fmaf(s3 * w21.y, k21.y, acc[3][3]); acc[4][3] = fmaf(s4 * w21.y, q21.y, acc[4][3]);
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
      sc_l[u] = (sc_g < 6) ? __ldg(p.SC_pair + (size_t)pq[u] * NSCP + sc_off) : 0.f;
    }
#if QK16 && G16 && (WST_FMT == 1)
    GatherRaw raw[GUNROLL];
#pragma unroll
    for (int u = 0; u < GUNROLL; ++u) load_raw(b[u], pq[u], raw[u]);
#pragma unroll
    for (int u = 0; u < GUNROLL; ++u) fma_raw(raw[u], rev[u], sc_l[u]);
#elif !QK16 && !G16
    // Split ch1, then gdx, then ch2+gfv across GUNROLL=2 -> full 2x MLP with ZERO register spills!
    float4 w1r[GUNROLL];
    float4 qk1a[GUNROLL], qk1b[GUNROLL], gxr[GUNROLL];
#pragma unroll
    for (int u = 0; u < GUNROLL; ++u) {
      const wst_t* wh = p.Wst + (size_t)pq[u] * (2 * F) + h * 64 + f_loc;
      w1r[u] = b_load_wst4(wh);
      const float* p1 = p.qk1 + (size_t)b[u] * (2 * F) + f_base * 2;
      qk1a[u] = __ldg(reinterpret_cast<const float4*>(p1));
      qk1b[u] = __ldg(reinterpret_cast<const float4*>(p1 + 4));
      gxr[u]  = __ldg(reinterpret_cast<const float4*>(p.gdx + (size_t)b[u] * F + f_base));
    }
#pragma unroll
    for (int u = 0; u < GUNROLL; ++u) {
      const float gs1 = __shfl_sync(0xffffffff, sc_l[u], sh_base + 0);
      const float gr1 = __shfl_sync(0xffffffff, sc_l[u], sh_base + 1);
      const float svr = __shfl_sync(0xffffffff, sc_l[u], sh_base + 2);
      const float svf = __shfl_sync(0xffffffff, sc_l[u], sh_base + 3);
      const float s0 = rev[u] ? gr1 : gs1, s1 = rev[u] ? gs1 : gr1, s2 = rev[u] ? svf : svr;
      acc[0][0] = fmaf(s0 * w1r[u].x, qk1a[u].y, acc[0][0]); acc[1][0] = fmaf(s1 * w1r[u].x, qk1a[u].x, acc[1][0]);
      acc[0][1] = fmaf(s0 * w1r[u].y, qk1a[u].w, acc[0][1]); acc[1][1] = fmaf(s1 * w1r[u].y, qk1a[u].z, acc[1][1]);
      acc[0][2] = fmaf(s0 * w1r[u].z, qk1b[u].y, acc[0][2]); acc[1][2] = fmaf(s1 * w1r[u].z, qk1b[u].x, acc[1][2]);
      acc[0][3] = fmaf(s0 * w1r[u].w, qk1b[u].w, acc[0][3]); acc[1][3] = fmaf(s1 * w1r[u].w, qk1b[u].z, acc[1][3]);
      acc[2][0] = fmaf(s2, gxr[u].x, acc[2][0]); acc[2][1] = fmaf(s2, gxr[u].y, acc[2][1]);
      acc[2][2] = fmaf(s2, gxr[u].z, acc[2][2]); acc[2][3] = fmaf(s2, gxr[u].w, acc[2][3]);
    }
    float4 w2r[GUNROLL];
    float4 qk2a[GUNROLL], qk2b[GUNROLL];
    float gfvr[GUNROLL];
#pragma unroll
    for (int u = 0; u < GUNROLL; ++u) {
      const wst_t* wh = p.Wst + (size_t)pq[u] * (2 * F) + h * 64 + f_loc;
      w2r[u] = b_load_wst4(wh + 32);
      const float* p2 = p.qk2 + (size_t)b[u] * (2 * F) + f_base * 2;
      qk2a[u] = __ldg(reinterpret_cast<const float4*>(p2));
      qk2b[u] = __ldg(reinterpret_cast<const float4*>(p2 + 4));
      float gv = 0.f;
      if (my_m_valid) {
        const float* gp0 = p.GFV_pair + (size_t)pq[u] * GFVS + my_m;
        gv = __ldg(gp0);
        if constexpr (NCH_B == 1) gv += __ldg(gp0 + (size_t)p.pmax * GFVS);
      }
      gfvr[u] = gv;
    }
#pragma unroll
    for (int u = 0; u < GUNROLL; ++u) {
      const float gs2 = __shfl_sync(0xffffffff, sc_l[u], sh_base + 4);
      const float gr2 = __shfl_sync(0xffffffff, sc_l[u], sh_base + 5);
      const float s3 = rev[u] ? gr2 : gs2, s4 = rev[u] ? gs2 : gr2;
      acc[3][0] = fmaf(s3 * w2r[u].x, qk2a[u].y, acc[3][0]); acc[4][0] = fmaf(s4 * w2r[u].x, qk2a[u].x, acc[4][0]);
      acc[3][1] = fmaf(s3 * w2r[u].y, qk2a[u].w, acc[3][1]); acc[4][1] = fmaf(s4 * w2r[u].y, qk2a[u].z, acc[4][1]);
      acc[3][2] = fmaf(s3 * w2r[u].z, qk2b[u].y, acc[3][2]); acc[4][2] = fmaf(s4 * w2r[u].z, qk2b[u].x, acc[4][2]);
      acc[3][3] = fmaf(s3 * w2r[u].w, qk2b[u].w, acc[3][3]); acc[4][3] = fmaf(s4 * w2r[u].w, qk2b[u].z, acc[4][3]);
      if (my_m_valid) sv = fmaf((rev[u] && my_m < M + 3) ? -1.f : 1.f, gfvr[u], sv);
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
    const float sc_l = (sc_g < 6) ? __ldg(p.SC_pair + (size_t)pq * NSCP + sc_off) : 0.f;
    step_slot(b, pq, rev, sc_l);
  }

  float* outs[5] = {p.gq1, p.gk1, p.gv1, p.gq2, p.gk2};
  const size_t row_out_base = (size_t)(p.local ? a - r0 : a) * F + h * 32;
  const size_t out_o = row_out_base + f_loc;
  auto store_out4 = [&](int i, float v0, float v1, float v2, float v3) {
#if QK16 && (WST_FMT == 1)
    if (i != 2) {
      // Un-permute coalesced MMA-native (half_g=sub8>>2, tig_g=sub8&3) -> linear coalesced float4!
      const bool hi_t = (sub8 & 1) != 0;
      const float p0 = __shfl_xor_sync(0xffffffff, hi_t ? v0 : v2, 1);
      const float p1 = __shfl_xor_sync(0xffffffff, hi_t ? v1 : v3, 1);
      const float4 out4 = hi_t ? make_float4(p0, p1, v2, v3) : make_float4(v0, v1, p0, p1);
      const int f_lin = (sub8 >> 2) * 16 + (sub8 & 1) * 8 + ((sub8 >> 1) & 1) * 4;
      *reinterpret_cast<float4*>(outs[i] + row_out_base + f_lin) = out4;
      return;
    }
#endif
    *reinterpret_cast<float4*>(outs[i] + out_o) = make_float4(v0, v1, v2, v3);
  };
#if GSPLIT == 1
  if (!live) return;
#pragma unroll
  for (int i = 0; i < 5; ++i) store_out4(i, acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
#elif GSPLIT == 2
  {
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
      store_out4(i, acc[i][0] + r.x, acc[i][1] + r.y, acc[i][2] + r.z, acc[i][3] + r.w);
    }
    sv += reds[aw][lane];
  }
#else
  {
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
        store_out4(i, s.x, s.y, s.z, s.w);
      }
      __syncthreads();
    }
    reds[warp][lane] = sv;
    __syncthreads();
    if (part != 0 || !live) return;
#pragma unroll
    for (int k = 1; k < GSPLIT; ++k) sv += reds[warp + k][lane];
  }
#endif
  const int gev_in_row = p.halo_H ? (p.halo_H + al) : a;
  const int gev_out_row = p.local_ev ? al : a;
  if (my_m < M) p.gev_out[(size_t)gev_out_row * M + my_m] = p.gev_in[(size_t)gev_in_row * M + my_m] + sv;
  else if (my_m < M + NFW) p.f_out[(size_t)(my_m - M) * p.n + a] = p.f_in[(size_t)(my_m - M) * p.n + a] + sv;
}

#if (WST_FMT == 1) && G16
constexpr ffi::DataType WBWD_FFI_T = ffi::F16;
#else
constexpr ffi::DataType WBWD_FFI_T = ffi::F32;
#endif

#if (VNH == 4 || VNH == 8) && (((WST_FMT == 1) && G16) || (!QK16 && !G16 && (WST_FMT == 0)))
// Fused BwdGather + RMSNormBwd + (FP16x3 or TF32x3) ProjectBwd + gdx_add for NH=4 (F=128) & NH=8 (F=256)
struct GatherProjParams {
  const qk_t *__restrict__ qk1, *__restrict__ qk2;
  const gx_t *__restrict__ gdx;
  const wst_t *__restrict__ Wst;
  const float *__restrict__ SC_pair, *__restrict__ GFV_pair;
  const float *__restrict__ gev_in, *__restrict__ f_in;
  const int *__restrict__ nbr, *__restrict__ cnt, *__restrict__ PIDX, *__restrict__ row0;
  const float *__restrict__ inv_rms;
  const void *__restrict__ W_bwd_hi, *__restrict__ W_bwd_lo;
  const float *__restrict__ gdx_add;
  float *__restrict__ gx_out, *__restrict__ gev_out, *__restrict__ f_out;
  int n, K, nl, pmax, KS, halo_H, local_ev, local_out, do_norm;
};

constexpr int ATOMS_GP = (NH == 8) ? 4 : 8;
constexpr int GP_STR_H = 40;
constexpr int GP_STR_F = 36;
constexpr int GP_OUT_STR = F + 4;
// 25.0 KB (FP16x3) / 45.0 KB (VNH=8 TF32x3) / 9.0 KB (VNH=4 TF32x3 -> max 224 KB L1!) static SMEM
union alignas(16) BwdGatherProjSmem {
#if (WST_FMT == 1) && G16
  struct {
    __half hi[5][NH][ATOMS_GP][GP_STR_H];
    __half lo[5][NH][ATOMS_GP][GP_STR_H];
  } a;
#elif VNH == 8
  struct {
    uint32_t hi[5][NH][ATOMS_GP][GP_STR_F];
    uint32_t lo[5][NH][ATOMS_GP][GP_STR_F];
  } af;
#else
  struct {
    uint32_t hi[NH][ATOMS_GP][GP_STR_F];
    uint32_t lo[NH][ATOMS_GP][GP_STR_F];
  } af1;
#endif
  float out[ATOMS_GP][GP_OUT_STR];
};

__device__ __forceinline__ void gp_split_f16x2(float x, float y, uint32_t& hi, uint32_t& lo) {
  constexpr float LO_SCALE = 2048.f;
  const __half2 h = __floats2half2_rn(x, y);
  const float2 hf = __half22float2(h);
  const __half2 l = __floats2half2_rn((x - hf.x) * LO_SCALE, (y - hf.y) * LO_SCALE);
  hi = *reinterpret_cast<const uint32_t*>(&h);
  lo = *reinterpret_cast<const uint32_t*>(&l);
}

__device__ __forceinline__ uint32_t gp_tf32(float x) {
  return (__float_as_uint(x) + 0x1000u) & 0xFFFFE000u;
}

__device__ __forceinline__ float gp_sum8(float v) {
  v += __shfl_xor_sync(0xffffffff, v, 1);
  v += __shfl_xor_sync(0xffffffff, v, 2);
  v += __shfl_xor_sync(0xffffffff, v, 4);
  return v;
}

__device__ __forceinline__ void gp_ldm_a4_n(uint32_t a[4], const __half* base, int stride, int lane) {
  constexpr int RMASK = ATOMS_GP - 1;
  const uint32_t addr = __cvta_generic_to_shared(base + (lane & RMASK) * stride + ((lane >= 16) ? 8 : 0));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
}

__device__ __forceinline__ void gp_ldm_a4_f32(uint32_t a[4], const uint32_t* base, int stride, int lane) {
  constexpr int RMASK = ATOMS_GP - 1;
  const uint32_t addr = __cvta_generic_to_shared(base + (lane & RMASK) * stride + ((lane >> 3) & 1) * 4);
  uint32_t r0, r1, r2, r3;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
  a[0] = r0; a[1] = r2; a[2] = r1; a[3] = r3;
}

__device__ __forceinline__ void gp_mma_f16(float4& d, const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void gp_mma_tf32(float4& d, const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(GW_BWD * 32, GMINBLK) bwd_gather_proj(GatherProjParams p) {
  static_assert((F == 128 || F == 256) && GW_BWD == 8, "bwd_gather_proj targets NH=4/8 with 8 warps/CTA");
  static_assert(M + NFW <= 32 * (NH / 4), "GFV_pair columns fit in 1 float/lane across NH/4 warps");
  __shared__ BwdGatherProjSmem sm;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int h_grp = (NH == 8) ? (warp >> 2) : 0;
  const int atom_slot = (NH == 8) ? (warp & 3) : warp;
  const int r0 = p.row0[0];
  const int al = (int)blockIdx.x * ATOMS_GP + atom_slot;
  const int a = r0 + al;
  const bool live = (al < p.nl && a < p.n);
  const int n_a = live ? min(p.cnt[a], p.K) : 0;
  const size_t nrow = (size_t)(p.halo_H ? al : a) * p.K;
  const size_t srow = (size_t)al * p.K;
  const int h_loc = lane >> 3, sub8 = lane & 7;
  const int h = h_grp * 4 + h_loc, f_loc = sub8 * 4, f_base = h * 32 + f_loc;
  const int sc_off = h * SC_STR + sub8, sh_base = h_loc * 8;
#if QK16 && (WST_FMT == 1)
  const int wst_lane_off = (sub8 & 3) * 8 + (sub8 >> 2) * 4;
#endif
  const int my_m = h_grp * 32 + lane;
  const bool my_m_valid = (my_m < M + NFW);

  float acc[5][4];
#pragma unroll
  for (int i = 0; i < 5; ++i)
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[i][k] = 0.f;
  float sv = 0.f;

  auto wst_ptrs = [&](int pq, const wst_t*& w1p, const wst_t*& w2p) {
#if QK16 && (WST_FMT == 1)
    w1p = p.Wst + (size_t)pq * (2 * F) + h * 32 + wst_lane_off;
    w2p = w1p + F;
#else
    w1p = p.Wst + (size_t)pq * (2 * F) + h * 64 + f_loc;
    w2p = w1p + 32;
#endif
  };

  for (int c0 = 0; c0 < n_a; c0 += 32) {
    const bool have = (c0 + lane < n_a);
    const int nb_raw = have ? __ldg(p.nbr + nrow + c0 + lane) : 0;
    const int nb_l = have ? (p.halo_H ? nb_raw : edge_atom(nb_raw, p.KS)) : 0;
    const int px_l = have ? __ldg(p.PIDX + srow + c0 + lane) : 0;
    const int cn = min(32, n_a - c0);
#pragma unroll 1
    for (int j = 0; j + 1 < cn; j += 2) {
      int b[2], pq[2];
      bool rev[2];
      float sc_l[2];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        b[u] = __shfl_sync(0xffffffffu, nb_l, j + u);
        const int p_raw = __shfl_sync(0xffffffffu, px_l, j + u);
        rev[u] = (p_raw < 0); pq[u] = rev[u] ? ~p_raw : p_raw;
        sc_l[u] = (sub8 < 6) ? __ldg(p.SC_pair + (size_t)pq[u] * NSCP + sc_off) : 0.f;
      }
#if QK16 && G16
      {
        // Issue ALL 12 ch1+ch2 loads upfront across u=0..1 -> 2x Memory-Level Parallelism, 0 spills!
        uint2 w1r[2], w2r[2], gxr[2];
        uint4 qk1r[2], qk2r[2];
        float gfvr[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const wst_t *w1p, *w2p;
          wst_ptrs(pq[u], w1p, w2p);
          w1r[u]  = __ldg(reinterpret_cast<const uint2*>(w1p));
          w2r[u]  = __ldg(reinterpret_cast<const uint2*>(w2p));
          qk1r[u] = __ldg(reinterpret_cast<const uint4*>(p.qk1 + (size_t)b[u] * (2 * F) + f_base * 2));
          qk2r[u] = __ldg(reinterpret_cast<const uint4*>(p.qk2 + (size_t)b[u] * (2 * F) + f_base * 2));
          gxr[u]  = __ldg(reinterpret_cast<const uint2*>(p.gdx + (size_t)b[u] * F + f_base));
          float gv = 0.f;
          if (my_m_valid) {
            const float* gp0 = p.GFV_pair + (size_t)pq[u] * GFVS + my_m;
            gv = __ldg(gp0);
            if constexpr (NCH_B == 1) gv += __ldg(gp0 + (size_t)p.pmax * GFVS);
          }
          gfvr[u] = gv;
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const float gs1 = __shfl_sync(0xffffffffu, sc_l[u], sh_base + 0);
          const float gr1 = __shfl_sync(0xffffffffu, sc_l[u], sh_base + 1);
          const float svr = __shfl_sync(0xffffffffu, sc_l[u], sh_base + 2);
          const float svf = __shfl_sync(0xffffffffu, sc_l[u], sh_base + 3);
          const float gs2 = __shfl_sync(0xffffffffu, sc_l[u], sh_base + 4);
          const float gr2 = __shfl_sync(0xffffffffu, sc_l[u], sh_base + 5);
          const float s0 = rev[u] ? gr1 : gs1, s1 = rev[u] ? gs1 : gr1, s2 = rev[u] ? svf : svr;
          const float s3 = rev[u] ? gr2 : gs2, s4 = rev[u] ? gs2 : gr2;
          const float2 w10 = __half22float2(*reinterpret_cast<const __half2*>(&w1r[u].x));
          const float2 w11 = __half22float2(*reinterpret_cast<const __half2*>(&w1r[u].y));
          const float2 q10 = __half22float2(*reinterpret_cast<const __half2*>(&qk1r[u].x));
          const float2 q11 = __half22float2(*reinterpret_cast<const __half2*>(&qk1r[u].y));
          const float2 k10 = __half22float2(*reinterpret_cast<const __half2*>(&qk1r[u].z));
          const float2 k11 = __half22float2(*reinterpret_cast<const __half2*>(&qk1r[u].w));
          acc[0][0] = fmaf(s0 * w10.x, k10.x, acc[0][0]); acc[1][0] = fmaf(s1 * w10.x, q10.x, acc[1][0]);
          acc[0][1] = fmaf(s0 * w10.y, k10.y, acc[0][1]); acc[1][1] = fmaf(s1 * w10.y, q10.y, acc[1][1]);
          acc[0][2] = fmaf(s0 * w11.x, k11.x, acc[0][2]); acc[1][2] = fmaf(s1 * w11.x, q11.x, acc[1][2]);
          acc[0][3] = fmaf(s0 * w11.y, k11.y, acc[0][3]); acc[1][3] = fmaf(s1 * w11.y, q11.y, acc[1][3]);
          const float2 gx0 = __half22float2(*reinterpret_cast<const __half2*>(&gxr[u].x));
          const float2 gx1 = __half22float2(*reinterpret_cast<const __half2*>(&gxr[u].y));
          acc[2][0] = fmaf(s2, gx0.x, acc[2][0]); acc[2][1] = fmaf(s2, gx0.y, acc[2][1]);
          acc[2][2] = fmaf(s2, gx1.x, acc[2][2]); acc[2][3] = fmaf(s2, gx1.y, acc[2][3]);
          const float2 w20 = __half22float2(*reinterpret_cast<const __half2*>(&w2r[u].x));
          const float2 w21 = __half22float2(*reinterpret_cast<const __half2*>(&w2r[u].y));
          const float2 q20 = __half22float2(*reinterpret_cast<const __half2*>(&qk2r[u].x));
          const float2 q21 = __half22float2(*reinterpret_cast<const __half2*>(&qk2r[u].y));
          const float2 k20 = __half22float2(*reinterpret_cast<const __half2*>(&qk2r[u].z));
          const float2 k21 = __half22float2(*reinterpret_cast<const __half2*>(&qk2r[u].w));
          acc[3][0] = fmaf(s3 * w20.x, k20.x, acc[3][0]); acc[4][0] = fmaf(s4 * w20.x, q20.x, acc[4][0]);
          acc[3][1] = fmaf(s3 * w20.y, k20.y, acc[3][1]); acc[4][1] = fmaf(s4 * w20.y, q20.y, acc[4][1]);
          acc[3][2] = fmaf(s3 * w21.x, k21.x, acc[3][2]); acc[4][2] = fmaf(s4 * w21.x, q21.x, acc[4][2]);
          acc[3][3] = fmaf(s3 * w21.y, k21.y, acc[3][3]); acc[4][3] = fmaf(s4 * w21.y, q21.y, acc[4][3]);
          if (my_m_valid) sv = fmaf((rev[u] && my_m < M + 3) ? -1.f : 1.f, gfvr[u], sv);
        }
      }
#else
      {
        // Split ch1+gdx (8 float4 loads = 32 regs) then ch2+gfv (6 float4 + 2 float = 26 regs): 2x MLP, 0 spills!
        {
          float4 w1r[2], qk1a[2], qk1b[2], gxr[2];
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            const wst_t *w1p, *w2p_unused;
            wst_ptrs(pq[u], w1p, w2p_unused);
            w1r[u]  = b_load_wst4(w1p);
            const float* p1 = p.qk1 + (size_t)b[u] * (2 * F) + f_base * 2;
            qk1a[u] = __ldg(reinterpret_cast<const float4*>(p1));
            qk1b[u] = __ldg(reinterpret_cast<const float4*>(p1 + 4));
            gxr[u]  = b_load_gx4(p.gdx + (size_t)b[u] * F + f_base);
          }
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            const float gs1 = __shfl_sync(0xffffffffu, sc_l[u], sh_base + 0);
            const float gr1 = __shfl_sync(0xffffffffu, sc_l[u], sh_base + 1);
            const float svr = __shfl_sync(0xffffffffu, sc_l[u], sh_base + 2);
            const float svf = __shfl_sync(0xffffffffu, sc_l[u], sh_base + 3);
            const float s0 = rev[u] ? gr1 : gs1, s1 = rev[u] ? gs1 : gr1, s2 = rev[u] ? svf : svr;
            acc[0][0] = fmaf(s0 * w1r[u].x, qk1a[u].y, acc[0][0]); acc[1][0] = fmaf(s1 * w1r[u].x, qk1a[u].x, acc[1][0]);
            acc[0][1] = fmaf(s0 * w1r[u].y, qk1a[u].w, acc[0][1]); acc[1][1] = fmaf(s1 * w1r[u].y, qk1a[u].z, acc[1][1]);
            acc[0][2] = fmaf(s0 * w1r[u].z, qk1b[u].y, acc[0][2]); acc[1][2] = fmaf(s1 * w1r[u].z, qk1b[u].x, acc[1][2]);
            acc[0][3] = fmaf(s0 * w1r[u].w, qk1b[u].w, acc[0][3]); acc[1][3] = fmaf(s1 * w1r[u].w, qk1b[u].z, acc[1][3]);
            acc[2][0] = fmaf(s2, gxr[u].x, acc[2][0]); acc[2][1] = fmaf(s2, gxr[u].y, acc[2][1]);
            acc[2][2] = fmaf(s2, gxr[u].z, acc[2][2]); acc[2][3] = fmaf(s2, gxr[u].w, acc[2][3]);
          }
        }
        {
          float4 w2r[2], qk2a[2], qk2b[2];
          float gfvr[2];
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            const wst_t *w1p_unused, *w2p;
            wst_ptrs(pq[u], w1p_unused, w2p);
            w2r[u]  = b_load_wst4(w2p);
            const float* p2 = p.qk2 + (size_t)b[u] * (2 * F) + f_base * 2;
            qk2a[u] = __ldg(reinterpret_cast<const float4*>(p2));
            qk2b[u] = __ldg(reinterpret_cast<const float4*>(p2 + 4));
            float gv = 0.f;
            if (my_m_valid) {
              const float* gp0 = p.GFV_pair + (size_t)pq[u] * GFVS + my_m;
              gv = __ldg(gp0);
              if constexpr (NCH_B == 1) gv += __ldg(gp0 + (size_t)p.pmax * GFVS);
            }
            gfvr[u] = gv;
          }
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            const float gs2 = __shfl_sync(0xffffffffu, sc_l[u], sh_base + 4);
            const float gr2 = __shfl_sync(0xffffffffu, sc_l[u], sh_base + 5);
            const float s3 = rev[u] ? gr2 : gs2, s4 = rev[u] ? gs2 : gr2;
            acc[3][0] = fmaf(s3 * w2r[u].x, qk2a[u].y, acc[3][0]); acc[4][0] = fmaf(s4 * w2r[u].x, qk2a[u].x, acc[4][0]);
            acc[3][1] = fmaf(s3 * w2r[u].y, qk2a[u].w, acc[3][1]); acc[4][1] = fmaf(s4 * w2r[u].y, qk2a[u].z, acc[4][1]);
            acc[3][2] = fmaf(s3 * w2r[u].z, qk2b[u].y, acc[3][2]); acc[4][2] = fmaf(s4 * w2r[u].z, qk2b[u].x, acc[4][2]);
            acc[3][3] = fmaf(s3 * w2r[u].w, qk2b[u].w, acc[3][3]); acc[4][3] = fmaf(s4 * w2r[u].w, qk2b[u].z, acc[4][3]);
            if (my_m_valid) sv = fmaf((rev[u] && my_m < M + 3) ? -1.f : 1.f, gfvr[u], sv);
          }
        }
      }
#endif
    }
    if (cn & 1) {
      const int j = cn - 1;
      const int b = __shfl_sync(0xffffffffu, nb_l, j);
      const int p_raw = __shfl_sync(0xffffffffu, px_l, j);
      const bool rev = (p_raw < 0);
      const int pq = rev ? ~p_raw : p_raw;
      const float sc_l = (sub8 < 6) ? __ldg(p.SC_pair + (size_t)pq * NSCP + sc_off) : 0.f;
      const wst_t *w1p, *w2p;
      wst_ptrs(pq, w1p, w2p);
#if QK16 && G16
      const uint2 w1r  = __ldg(reinterpret_cast<const uint2*>(w1p));
      const uint2 w2r  = __ldg(reinterpret_cast<const uint2*>(w2p));
      const uint4 qk1r = __ldg(reinterpret_cast<const uint4*>(p.qk1 + (size_t)b * (2 * F) + f_base * 2));
      const uint4 qk2r = __ldg(reinterpret_cast<const uint4*>(p.qk2 + (size_t)b * (2 * F) + f_base * 2));
      const uint2 gxr  = __ldg(reinterpret_cast<const uint2*>(p.gdx + (size_t)b * F + f_base));
      float gv = 0.f;
      if (my_m_valid) {
        const float* gp0 = p.GFV_pair + (size_t)pq * GFVS + my_m;
        gv = __ldg(gp0);
        if constexpr (NCH_B == 1) gv += __ldg(gp0 + (size_t)p.pmax * GFVS);
      }
      const float gs1 = __shfl_sync(0xffffffffu, sc_l, sh_base + 0);
      const float gr1 = __shfl_sync(0xffffffffu, sc_l, sh_base + 1);
      const float svr = __shfl_sync(0xffffffffu, sc_l, sh_base + 2);
      const float svf = __shfl_sync(0xffffffffu, sc_l, sh_base + 3);
      const float gs2 = __shfl_sync(0xffffffffu, sc_l, sh_base + 4);
      const float gr2 = __shfl_sync(0xffffffffu, sc_l, sh_base + 5);
      const float s0 = rev ? gr1 : gs1, s1 = rev ? gs1 : gr1, s2 = rev ? svf : svr;
      const float s3 = rev ? gr2 : gs2, s4 = rev ? gs2 : gr2;
      const float2 w10 = __half22float2(*reinterpret_cast<const __half2*>(&w1r.x));
      const float2 w11 = __half22float2(*reinterpret_cast<const __half2*>(&w1r.y));
      const float2 q10 = __half22float2(*reinterpret_cast<const __half2*>(&qk1r.x));
      const float2 q11 = __half22float2(*reinterpret_cast<const __half2*>(&qk1r.y));
      const float2 k10 = __half22float2(*reinterpret_cast<const __half2*>(&qk1r.z));
      const float2 k11 = __half22float2(*reinterpret_cast<const __half2*>(&qk1r.w));
      acc[0][0] = fmaf(s0 * w10.x, k10.x, acc[0][0]); acc[1][0] = fmaf(s1 * w10.x, q10.x, acc[1][0]);
      acc[0][1] = fmaf(s0 * w10.y, k10.y, acc[0][1]); acc[1][1] = fmaf(s1 * w10.y, q10.y, acc[1][1]);
      acc[0][2] = fmaf(s0 * w11.x, k11.x, acc[0][2]); acc[1][2] = fmaf(s1 * w11.x, q11.x, acc[1][2]);
      acc[0][3] = fmaf(s0 * w11.y, k11.y, acc[0][3]); acc[1][3] = fmaf(s1 * w11.y, q11.y, acc[1][3]);
      const float2 gx0 = __half22float2(*reinterpret_cast<const __half2*>(&gxr.x));
      const float2 gx1 = __half22float2(*reinterpret_cast<const __half2*>(&gxr.y));
      acc[2][0] = fmaf(s2, gx0.x, acc[2][0]); acc[2][1] = fmaf(s2, gx0.y, acc[2][1]);
      acc[2][2] = fmaf(s2, gx1.x, acc[2][2]); acc[2][3] = fmaf(s2, gx1.y, acc[2][3]);
      const float2 w20 = __half22float2(*reinterpret_cast<const __half2*>(&w2r.x));
      const float2 w21 = __half22float2(*reinterpret_cast<const __half2*>(&w2r.y));
      const float2 q20 = __half22float2(*reinterpret_cast<const __half2*>(&qk2r.x));
      const float2 q21 = __half22float2(*reinterpret_cast<const __half2*>(&qk2r.y));
      const float2 k20 = __half22float2(*reinterpret_cast<const __half2*>(&qk2r.z));
      const float2 k21 = __half22float2(*reinterpret_cast<const __half2*>(&qk2r.w));
      acc[3][0] = fmaf(s3 * w20.x, k20.x, acc[3][0]); acc[4][0] = fmaf(s4 * w20.x, q20.x, acc[4][0]);
      acc[3][1] = fmaf(s3 * w20.y, k20.y, acc[3][1]); acc[4][1] = fmaf(s4 * w20.y, q20.y, acc[4][1]);
      acc[3][2] = fmaf(s3 * w21.x, k21.x, acc[3][2]); acc[4][2] = fmaf(s4 * w21.x, q21.x, acc[4][2]);
      acc[3][3] = fmaf(s3 * w21.y, k21.y, acc[3][3]); acc[4][3] = fmaf(s4 * w21.y, q21.y, acc[4][3]);
      if (my_m_valid) sv = fmaf((rev && my_m < M + 3) ? -1.f : 1.f, gv, sv);
#else
      const float4 w1 = b_load_wst4(w1p), w2 = b_load_wst4(w2p);
      float q1[4], k1[4], q2[4], k2[4];
      b_load_qk4(p.qk1 + (size_t)b * (2 * F) + f_base * 2, q1, k1);
      b_load_qk4(p.qk2 + (size_t)b * (2 * F) + f_base * 2, q2, k2);
      const float4 gx = b_load_gx4(p.gdx + (size_t)b * F + f_base);
      float gv = 0.f;
      if (my_m_valid) {
        const float* gp0 = p.GFV_pair + (size_t)pq * GFVS + my_m;
        gv = __ldg(gp0);
        if constexpr (NCH_B == 1) gv += __ldg(gp0 + (size_t)p.pmax * GFVS);
      }
      const float gs1 = __shfl_sync(0xffffffffu, sc_l, sh_base + 0);
      const float gr1 = __shfl_sync(0xffffffffu, sc_l, sh_base + 1);
      const float svr = __shfl_sync(0xffffffffu, sc_l, sh_base + 2);
      const float svf = __shfl_sync(0xffffffffu, sc_l, sh_base + 3);
      const float gs2 = __shfl_sync(0xffffffffu, sc_l, sh_base + 4);
      const float gr2 = __shfl_sync(0xffffffffu, sc_l, sh_base + 5);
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
      if (my_m_valid) sv = fmaf((rev && my_m < M + 3) ? -1.f : 1.f, gv, sv);
#endif
    }
  }

  if (live) {
    const int gev_in_row = p.halo_H ? (p.halo_H + al) : a;
    const int gev_out_row = p.local_ev ? al : a;
    if (my_m < M) p.gev_out[(size_t)gev_out_row * M + my_m] = p.gev_in[(size_t)gev_in_row * M + my_m] + sv;
    else if (my_m < M + NFW) p.f_out[(size_t)(my_m - M) * p.n + a] = p.f_in[(size_t)(my_m - M) * p.n + a] + sv;
  }

  // Phase 2: Pre-stage normalized m=0..4 (FP16x3) or stream m=0..4 (TF32x3) -> 128+ KB L1 preserved!
  constexpr int NHALVES_W = (NH == 8) ? 2 : 1;
  const int mh = (NH == 8) ? warp : (warp >> 1);
  const int nh0 = (NH == 8) ? 0 : (warp & 1);
  const int g = lane >> 2, tig = lane & 3;
  const int a_w = p.halo_H ? (p.halo_H + al) : a;
  const float4 ir_v = (live && p.do_norm)
      ? __ldg(reinterpret_cast<const float4*>(p.inv_rms + ((size_t)a_w * NH + h) * 4))
      : make_float4(1.f, 1.f, 1.f, 1.f);

#if (WST_FMT == 1) && G16
  // Pre-stage all 5 normalized matrices into sm.a so acc[5][4] (20 regs) dies before MMA,
  // nh=0..NHALVES_W-1 uses only 16 acc regs (ZERO spills at 3 CTAs/SM!), and 10 barriers drop to 2!
  const int c0_v = sub8 * 4, c1_v = c0_v + 2;
  auto stage_m = [&](int m, float g0, float g1, float g2, float g3, int c0, int c1) {
    uint32_t h0, l0, h1, l1;
    gp_split_f16x2(g0, g1, h0, l0);
    gp_split_f16x2(g2, g3, h1, l1);
    *reinterpret_cast<uint32_t*>(&sm.a.hi[m][h][atom_slot][c0]) = h0;
    *reinterpret_cast<uint32_t*>(&sm.a.lo[m][h][atom_slot][c0]) = l0;
    *reinterpret_cast<uint32_t*>(&sm.a.hi[m][h][atom_slot][c1]) = h1;
    *reinterpret_cast<uint32_t*>(&sm.a.lo[m][h][atom_slot][c1]) = l1;
  };
#if QK16
  const int c0_qk = (sub8 >> 2) * 16 + (sub8 & 3) * 2, c1_qk = c0_qk + 8;
  auto stage_qk_m = [&](int m, uint32_t u01_h, uint32_t u23_h, float ir) {
    float g0 = acc[m][0], g1 = acc[m][1], g2 = acc[m][2], g3 = acc[m][3];
    if (p.do_norm) {
      const float2 u01 = __half22float2(*reinterpret_cast<const __half2*>(&u01_h));
      const float2 u23 = __half22float2(*reinterpret_cast<const __half2*>(&u23_h));
      const float d = fmaf(g0, u01.x, fmaf(g1, u01.y, fmaf(g2, u23.x, g3 * u23.y)));
      const float k = gp_sum8(d) * (1.f / 32.f);
      g0 = ir * (g0 - u01.x * k); g1 = ir * (g1 - u01.y * k);
      g2 = ir * (g2 - u23.x * k); g3 = ir * (g3 - u23.y * k);
    }
    stage_m(m, g0, g1, g2, g3, c0_qk, c1_qk);
  };
  {
    const uint4 qk1_a = (live && p.do_norm)
        ? __ldg(reinterpret_cast<const uint4*>(p.qk1 + (size_t)a_w * (2 * F) + f_base * 2))
        : make_uint4(0u, 0u, 0u, 0u);
    stage_qk_m(0, qk1_a.x, qk1_a.y, ir_v.x);
    stage_qk_m(1, qk1_a.z, qk1_a.w, ir_v.y);
  }
  stage_m(2, acc[2][0], acc[2][1], acc[2][2], acc[2][3], c0_v, c1_v);
  {
    const uint4 qk2_a = (live && p.do_norm)
        ? __ldg(reinterpret_cast<const uint4*>(p.qk2 + (size_t)a_w * (2 * F) + f_base * 2))
        : make_uint4(0u, 0u, 0u, 0u);
    stage_qk_m(3, qk2_a.x, qk2_a.y, ir_v.z);
    stage_qk_m(4, qk2_a.z, qk2_a.w, ir_v.w);
  }
#else
  auto stage_qk_m_f32 = [&](int m, float u0, float u1, float u2, float u3, float ir) {
    float g0 = acc[m][0], g1 = acc[m][1], g2 = acc[m][2], g3 = acc[m][3];
    if (p.do_norm) {
      const float d = fmaf(g0, u0, fmaf(g1, u1, fmaf(g2, u2, g3 * u3)));
      const float k = gp_sum8(d) * (1.f / 32.f);
      g0 = ir * (g0 - u0 * k); g1 = ir * (g1 - u1 * k);
      g2 = ir * (g2 - u2 * k); g3 = ir * (g3 - u3 * k);
    }
    stage_m(m, g0, g1, g2, g3, c0_v, c1_v);
  };
  {
    float4 qk1_0 = make_float4(0.f, 0.f, 0.f, 0.f), qk1_1 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (live && p.do_norm) {
      const float* p1 = p.qk1 + (size_t)a_w * (2 * F) + f_base * 2;
      qk1_0 = __ldg(reinterpret_cast<const float4*>(p1));
      qk1_1 = __ldg(reinterpret_cast<const float4*>(p1 + 4));
    }
    stage_qk_m_f32(0, qk1_0.x, qk1_0.z, qk1_1.x, qk1_1.z, ir_v.x);
    stage_qk_m_f32(1, qk1_0.y, qk1_0.w, qk1_1.y, qk1_1.w, ir_v.y);
  }
  stage_m(2, acc[2][0], acc[2][1], acc[2][2], acc[2][3], c0_v, c1_v);
  {
    float4 qk2_0 = make_float4(0.f, 0.f, 0.f, 0.f), qk2_1 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (live && p.do_norm) {
      const float* p2 = p.qk2 + (size_t)a_w * (2 * F) + f_base * 2;
      qk2_0 = __ldg(reinterpret_cast<const float4*>(p2));
      qk2_1 = __ldg(reinterpret_cast<const float4*>(p2 + 4));
    }
    stage_qk_m_f32(3, qk2_0.x, qk2_0.z, qk2_1.x, qk2_1.z, ir_v.z);
    stage_qk_m_f32(4, qk2_0.y, qk2_0.w, qk2_1.y, qk2_1.w, ir_v.w);
  }
#endif
  __syncthreads();

  constexpr float INV_LO_SCALE = 1.f / 2048.f;
  float4 res_nh[NHALVES_W];
#pragma unroll 1
  for (int nh = 0; nh < NHALVES_W; ++nh) {
    const int nhalf = nh0 + nh;
    float4 chi0 = make_float4(0.f, 0.f, 0.f, 0.f), chi1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 clo0 = make_float4(0.f, 0.f, 0.f, 0.f), clo1 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int m = 0; m < 5; ++m) {
#pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        uint32_t ahi[4], alo[4];
        gp_ldm_a4_n(ahi, &sm.a.hi[m][mh][0][kt * 16], GP_STR_H, lane);
        gp_ldm_a4_n(alo, &sm.a.lo[m][mh][0][kt * 16], GP_STR_H, lane);
        const size_t w_off = ((size_t)(mh * 2 + nhalf) * 10 + (m * 2 + kt)) * 32 + lane;
        const uint4 bhi = __ldg(reinterpret_cast<const uint4*>(p.W_bwd_hi) + w_off);
        const uint4 blo = __ldg(reinterpret_cast<const uint4*>(p.W_bwd_lo) + w_off);
        gp_mma_f16(chi0, ahi, bhi.x, bhi.y); gp_mma_f16(chi1, ahi, bhi.z, bhi.w);
        gp_mma_f16(clo0, alo, bhi.x, bhi.y); gp_mma_f16(clo1, alo, bhi.z, bhi.w);
        gp_mma_f16(clo0, ahi, blo.x, blo.y); gp_mma_f16(clo1, ahi, blo.z, blo.w);
      }
    }
    res_nh[nh] = make_float4(
        fmaf(clo0.x, INV_LO_SCALE, chi0.x), fmaf(clo0.y, INV_LO_SCALE, chi0.y),
        fmaf(clo1.x, INV_LO_SCALE, chi1.x), fmaf(clo1.y, INV_LO_SCALE, chi1.y));
  }
  __syncthreads();
  if (g < ATOMS_GP) {
#pragma unroll
    for (int nh = 0; nh < NHALVES_W; ++nh) {
      const int nhalf = nh0 + nh;
      const int c0_o = mh * 32 + nhalf * 16 + 2 * tig, c1_o = c0_o + 8;
      *reinterpret_cast<float2*>(&sm.out[g][c0_o]) = make_float2(res_nh[nh].x, res_nh[nh].y);
      *reinterpret_cast<float2*>(&sm.out[g][c1_o]) = make_float2(res_nh[nh].z, res_nh[nh].w);
    }
  }
#elif VNH == 8
  auto stage_m_tf32 = [&](int m, float g0, float g1, float g2, float g3) {
    const uint32_t h0 = gp_tf32(g0), h1 = gp_tf32(g1), h2 = gp_tf32(g2), h3 = gp_tf32(g3);
    const uint32_t l0 = gp_tf32(g0 - __uint_as_float(h0));
    const uint32_t l1 = gp_tf32(g1 - __uint_as_float(h1));
    const uint32_t l2 = gp_tf32(g2 - __uint_as_float(h2));
    const uint32_t l3 = gp_tf32(g3 - __uint_as_float(h3));
    *reinterpret_cast<uint4*>(&sm.af.hi[m][h][atom_slot][f_loc]) = make_uint4(h0, h1, h2, h3);
    *reinterpret_cast<uint4*>(&sm.af.lo[m][h][atom_slot][f_loc]) = make_uint4(l0, l1, l2, l3);
  };
  auto stage_qk_m_tf32 = [&](int m, float u0, float u1, float u2, float u3, float ir) {
    float g0 = acc[m][0], g1 = acc[m][1], g2 = acc[m][2], g3 = acc[m][3];
    if (p.do_norm) {
      const float d = fmaf(g0, u0, fmaf(g1, u1, fmaf(g2, u2, g3 * u3)));
      const float k = gp_sum8(d) * (1.f / 32.f);
      g0 = ir * (g0 - u0 * k); g1 = ir * (g1 - u1 * k);
      g2 = ir * (g2 - u2 * k); g3 = ir * (g3 - u3 * k);
    }
    stage_m_tf32(m, g0, g1, g2, g3);
  };
  {
    float4 qk1_0 = make_float4(0.f, 0.f, 0.f, 0.f), qk1_1 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (live && p.do_norm) {
      const float* p1 = p.qk1 + (size_t)a_w * (2 * F) + f_base * 2;
      qk1_0 = __ldg(reinterpret_cast<const float4*>(p1));
      qk1_1 = __ldg(reinterpret_cast<const float4*>(p1 + 4));
    }
    stage_qk_m_tf32(0, qk1_0.x, qk1_0.z, qk1_1.x, qk1_1.z, ir_v.x);
    stage_qk_m_tf32(1, qk1_0.y, qk1_0.w, qk1_1.y, qk1_1.w, ir_v.y);
  }
  stage_m_tf32(2, acc[2][0], acc[2][1], acc[2][2], acc[2][3]);
  {
    float4 qk2_0 = make_float4(0.f, 0.f, 0.f, 0.f), qk2_1 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (live && p.do_norm) {
      const float* p2 = p.qk2 + (size_t)a_w * (2 * F) + f_base * 2;
      qk2_0 = __ldg(reinterpret_cast<const float4*>(p2));
      qk2_1 = __ldg(reinterpret_cast<const float4*>(p2 + 4));
    }
    stage_qk_m_tf32(3, qk2_0.x, qk2_0.z, qk2_1.x, qk2_1.z, ir_v.z);
    stage_qk_m_tf32(4, qk2_0.y, qk2_0.w, qk2_1.y, qk2_1.w, ir_v.w);
  }
  __syncthreads();

  float4 res_nh[NHALVES_W];
#pragma unroll 1
  for (int nh = 0; nh < NHALVES_W; ++nh) {
    const int nhalf = nh0 + nh;
    float4 chi0 = make_float4(0.f, 0.f, 0.f, 0.f), chi1 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
    for (int m = 0; m < 5; ++m) {
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        uint32_t ahi[4], alo[4];
        gp_ldm_a4_f32(ahi, &sm.af.hi[m][mh][0][kt * 8], GP_STR_F, lane);
        gp_ldm_a4_f32(alo, &sm.af.lo[m][mh][0][kt * 8], GP_STR_F, lane);
        const size_t w_off = ((size_t)(mh * 2 + nhalf) * 20 + (m * 4 + kt)) * 32 + lane;
        const uint4 bhi = __ldg(reinterpret_cast<const uint4*>(p.W_bwd_hi) + w_off);
        const uint4 blo = __ldg(reinterpret_cast<const uint4*>(p.W_bwd_lo) + w_off);
        gp_mma_tf32(chi0, ahi, bhi.x, bhi.y); gp_mma_tf32(chi1, ahi, bhi.z, bhi.w);
        gp_mma_tf32(chi0, ahi, blo.x, blo.y); gp_mma_tf32(chi1, ahi, blo.z, blo.w);
        gp_mma_tf32(chi0, alo, bhi.x, bhi.y); gp_mma_tf32(chi1, alo, bhi.z, bhi.w);
      }
    }
    res_nh[nh] = make_float4(chi0.x, chi0.y, chi1.x, chi1.y);
  }
  __syncthreads();
  if (g < ATOMS_GP) {
#pragma unroll
    for (int nh = 0; nh < NHALVES_W; ++nh) {
      const int nhalf = nh0 + nh;
      const int c0_o = mh * 32 + nhalf * 16 + 2 * tig, c1_o = c0_o + 8;
      *reinterpret_cast<float2*>(&sm.out[g][c0_o]) = make_float2(res_nh[nh].x, res_nh[nh].y);
      *reinterpret_cast<float2*>(&sm.out[g][c1_o]) = make_float2(res_nh[nh].z, res_nh[nh].w);
    }
  }
#else
  float4 chi0 = make_float4(0.f, 0.f, 0.f, 0.f), chi1 = make_float4(0.f, 0.f, 0.f, 0.f);
  auto run_m_tf32 = [&](int m, float g0, float g1, float g2, float g3,
                        float u0, float u1, float u2, float u3, float ir, bool is_qk) {
    if (is_qk && p.do_norm) {
      const float d = fmaf(g0, u0, fmaf(g1, u1, fmaf(g2, u2, g3 * u3)));
      const float k = gp_sum8(d) * (1.f / 32.f);
      g0 = ir * (g0 - u0 * k); g1 = ir * (g1 - u1 * k);
      g2 = ir * (g2 - u2 * k); g3 = ir * (g3 - u3 * k);
    }
    const uint32_t h0 = gp_tf32(g0), h1 = gp_tf32(g1), h2 = gp_tf32(g2), h3 = gp_tf32(g3);
    const uint32_t l0 = gp_tf32(g0 - __uint_as_float(h0));
    const uint32_t l1 = gp_tf32(g1 - __uint_as_float(h1));
    const uint32_t l2 = gp_tf32(g2 - __uint_as_float(h2));
    const uint32_t l3 = gp_tf32(g3 - __uint_as_float(h3));
    *reinterpret_cast<uint4*>(&sm.af1.hi[h][atom_slot][f_loc]) = make_uint4(h0, h1, h2, h3);
    *reinterpret_cast<uint4*>(&sm.af1.lo[h][atom_slot][f_loc]) = make_uint4(l0, l1, l2, l3);
    __syncthreads();
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      uint32_t ahi[4], alo[4];
      gp_ldm_a4_f32(ahi, &sm.af1.hi[mh][0][kt * 8], GP_STR_F, lane);
      gp_ldm_a4_f32(alo, &sm.af1.lo[mh][0][kt * 8], GP_STR_F, lane);
      const size_t w_off = ((size_t)(mh * 2 + nh0) * 20 + (m * 4 + kt)) * 32 + lane;
      const uint4 bhi = __ldg(reinterpret_cast<const uint4*>(p.W_bwd_hi) + w_off);
      const uint4 blo = __ldg(reinterpret_cast<const uint4*>(p.W_bwd_lo) + w_off);
      gp_mma_tf32(chi0, ahi, bhi.x, bhi.y); gp_mma_tf32(chi1, ahi, bhi.z, bhi.w);
      gp_mma_tf32(chi0, ahi, blo.x, blo.y); gp_mma_tf32(chi1, ahi, blo.z, blo.w);
      gp_mma_tf32(chi0, alo, bhi.x, bhi.y); gp_mma_tf32(chi1, alo, bhi.z, bhi.w);
    }
    __syncthreads();
  };
  {
    float4 qk1_0 = make_float4(0.f, 0.f, 0.f, 0.f), qk1_1 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (live && p.do_norm) {
      const float* p1 = p.qk1 + (size_t)a_w * (2 * F) + f_base * 2;
      qk1_0 = __ldg(reinterpret_cast<const float4*>(p1));
      qk1_1 = __ldg(reinterpret_cast<const float4*>(p1 + 4));
    }
    run_m_tf32(0, acc[0][0], acc[0][1], acc[0][2], acc[0][3], qk1_0.x, qk1_0.z, qk1_1.x, qk1_1.z, ir_v.x, true);
    run_m_tf32(1, acc[1][0], acc[1][1], acc[1][2], acc[1][3], qk1_0.y, qk1_0.w, qk1_1.y, qk1_1.w, ir_v.y, true);
  }
  run_m_tf32(2, acc[2][0], acc[2][1], acc[2][2], acc[2][3], 0.f, 0.f, 0.f, 0.f, 1.f, false);
  {
    float4 qk2_0 = make_float4(0.f, 0.f, 0.f, 0.f), qk2_1 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (live && p.do_norm) {
      const float* p2 = p.qk2 + (size_t)a_w * (2 * F) + f_base * 2;
      qk2_0 = __ldg(reinterpret_cast<const float4*>(p2));
      qk2_1 = __ldg(reinterpret_cast<const float4*>(p2 + 4));
    }
    run_m_tf32(3, acc[3][0], acc[3][1], acc[3][2], acc[3][3], qk2_0.x, qk2_0.z, qk2_1.x, qk2_1.z, ir_v.z, true);
    run_m_tf32(4, acc[4][0], acc[4][1], acc[4][2], acc[4][3], qk2_0.y, qk2_0.w, qk2_1.y, qk2_1.w, ir_v.w, true);
  }
  if (g < ATOMS_GP) {
    const int c0_o = mh * 32 + nh0 * 16 + 2 * tig, c1_o = c0_o + 8;
    *reinterpret_cast<float2*>(&sm.out[g][c0_o]) = make_float2(chi0.x, chi0.y);
    *reinterpret_cast<float2*>(&sm.out[g][c1_o]) = make_float2(chi1.x, chi1.y);
  }
#endif
  __syncthreads();

  if (live) {
    const int c4 = h_grp * 128 + (lane << 2);
    const int out_row = p.local_out ? al : a;
    const size_t off = (size_t)out_row * F + c4;
    const float4 s = *reinterpret_cast<const float4*>(&sm.out[atom_slot][c4]);
    const float4 d = __ldg(reinterpret_cast<const float4*>(p.gdx_add + off));
    *reinterpret_cast<float4*>(p.gx_out + off) = make_float4(s.x + d.x, s.y + d.y, s.z + d.z, s.w + d.w);
  }
}
#endif

static std::atomic<uint64_t> g_bwd_smem_mask{0};
extern "C" int InitBwd7Smem(int dev) {
  DeviceGuard guard(dev);
  if (guard.err != cudaSuccess) return (int)guard.err;
  cudaError_t err = cudaSuccess;
#ifdef USE_BWD_V4
  auto opt_v4 = [&](auto fn, int smem) -> cudaError_t {
    return (smem > 48 * 1024) ? cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) : cudaSuccess;
  };
  err = opt_v4(bwd7_v4<R>, B7_V4_SMEM_T<R>);
  if constexpr (R >= 48 && (R % 16 == 0)) {
    cudaError_t e1 = opt_v4(bwd7_v4<32>, B7_V4_SMEM_T<32>);
    if (err == cudaSuccess) err = e1;
  }
  if constexpr (R >= 64 && (R % 16 == 0)) {
    cudaError_t e2 = opt_v4(bwd7_v4<48>, B7_V4_SMEM_T<48>);
    if (err == cudaSuccess) err = e2;
  }
#if (VNH == 4 || VNH == 8) && QK16 && (WST_FMT == 1)
  {
    cudaError_t e_gp = opt_v4(bwd_gather_proj, (int)sizeof(BwdGatherProjSmem));
    if (err == cudaSuccess) err = e_gp;
  }
#endif
#else
  if (B7_V3_SMEM > 48 * 1024) {
    constexpr int RKT_FULL = R / 8;
    auto opt = [&](auto fn) -> cudaError_t {
      return cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, B7_V3_SMEM);
    };
    cudaError_t e1 = opt(bwd7_v3<false, RKT_FULL>);
    cudaError_t e2 = opt(bwd7_v3<true,  RKT_FULL>);
    err = (e1 != cudaSuccess) ? e1 : e2;
    if constexpr (PREC < 2 && RKT_FULL >= 6) {
      cudaError_t e3 = opt(bwd7_v3<false, RKT_FULL - 1>);
      cudaError_t e4 = opt(bwd7_v3<true,  RKT_FULL - 1>);
      cudaError_t e5 = opt(bwd7_v3<false, RKT_FULL - 2>);
      cudaError_t e6 = opt(bwd7_v3<true,  RKT_FULL - 2>);
      if (err == cudaSuccess) err = (e3 != cudaSuccess) ? e3 : (e4 != cudaSuccess) ? e4 : (e5 != cudaSuccess) ? e5 : e6;
    }
  }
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

#ifdef USE_BWD_V4
static ffi::Error B7Impl(cudaStream_t stream,
                         ffi::Buffer<QK_FFI_T> qk1, ffi::Buffer<V1_FFI_T> v1,
                         ffi::Buffer<QK_FFI_T> qk2, F32 ev, ffi::Buffer<GX_FFI_T> gdx, F32 gdev,
                         S32 PI, F32 PG, S32 off,
                         ffi::Buffer<RADF_FFI_T> u1v, ffi::Buffer<RADD_FFI_T> u1d,
                         ffi::Buffer<RADF_FFI_T> u2v, ffi::Buffer<RADD_FFI_T> u2d,
                         F32 wa1, F32 ba1, F32 wb1, F32 wa2, F32 ba2, F32 wb2,
                         F32 vr1, F32 vr2, F32 cdeg, F32 scal, F32 par, F32 S_pair,
                         RF32 SC_pair, RF32 GFV_pair,
                         int64_t P, int64_t sh0, int64_t sh1, int64_t r0, int64_t r1) {
  B7Params p{reinterpret_cast<const qk_t*>(qk1.typed_data()), reinterpret_cast<const v1_t*>(v1.typed_data()),
             reinterpret_cast<const qk_t*>(qk2.typed_data()), reinterpret_cast<const gx_t*>(gdx.typed_data()),
             ev.typed_data(), gdev.typed_data(),
             reinterpret_cast<const int4*>(PI.typed_data()), reinterpret_cast<const float4*>(PG.typed_data()),
             off.typed_data(),
             reinterpret_cast<const radd_t*>(u1d.typed_data()), reinterpret_cast<const radd_t*>(u2d.typed_data()),
             reinterpret_cast<const radf_t*>(u1v.typed_data()), reinterpret_cast<const radf_t*>(u2v.typed_data()),
             wa1.typed_data(), ba1.typed_data(), wb1.typed_data(), wa2.typed_data(), ba2.typed_data(),
             wb2.typed_data(), vr1.typed_data(), vr2.typed_data(), cdeg.typed_data(), scal.typed_data(),
             par.typed_data(), S_pair.typed_data(),
             SC_pair->typed_data(), GFV_pair->typed_data(), nullptr, nullptr, nullptr,
             (int)off.dimensions()[0] - 1, (int)P,
             {min(SH, max(4, ((int)sh0 + 3) & ~3)), min(SH, max(4, ((int)sh1 + 3) & ~3))},
             {min(R,  max(4, ((int)r0  + 3) & ~3)), min(R,  max(4, ((int)r1  + 3) & ~3))}};
  maybe_init_bwd_smem(stream);
  const int req_r = max(p.r_c[0], p.r_c[1]);
  if constexpr (R >= 64 && (R % 16 == 0)) {
    if (req_r <= 32)      bwd7_v4<32><<<num_sms() * CTAS, NTH, B7_V4_SMEM_T<32>, stream>>>(p);
    else if (req_r <= 48) bwd7_v4<48><<<num_sms() * CTAS, NTH, B7_V4_SMEM_T<48>, stream>>>(p);
    else                  bwd7_v4<R> <<<num_sms() * CTAS, NTH, B7_V4_SMEM_T<R>,  stream>>>(p);
  } else if constexpr (R >= 48 && (R % 16 == 0)) {
    if (req_r <= 32)      bwd7_v4<32><<<num_sms() * CTAS, NTH, B7_V4_SMEM_T<32>, stream>>>(p);
    else                  bwd7_v4<R> <<<num_sms() * CTAS, NTH, B7_V4_SMEM_T<R>,  stream>>>(p);
  } else {
    bwd7_v4<R><<<num_sms() * CTAS, NTH, B7_V4_SMEM_T<R>, stream>>>(p);
  }
  return launch_status();
}

SO3LR_FFI_HANDLER(BwdPair7, B7Impl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<QK_FFI_T>>().Arg<ffi::Buffer<V1_FFI_T>>().Arg<ffi::Buffer<QK_FFI_T>>()
        .Arg<F32>().Arg<ffi::Buffer<GX_FFI_T>>().Arg<F32>().Arg<S32>().Arg<F32>().Arg<S32>()
        .Arg<ffi::Buffer<RADF_FFI_T>>().Arg<ffi::Buffer<RADD_FFI_T>>()
        .Arg<ffi::Buffer<RADF_FFI_T>>().Arg<ffi::Buffer<RADD_FFI_T>>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Ret<F32>().Ret<F32>().Attr<int64_t>("P")
        .Attr<int64_t>("sh0").Attr<int64_t>("sh1").Attr<int64_t>("r0").Attr<int64_t>("r1"));
#else
static ffi::Error B7Impl(cudaStream_t stream,
                         ffi::Buffer<QK_FFI_T> qk1, ffi::Buffer<V1_FFI_T> v1,
                         ffi::Buffer<QK_FFI_T> qk2, F32 ev, ffi::Buffer<GX_FFI_T> gdx, F32 gdev,
                         S32 PI, F32 PG, S32 off,
                         ffi::Buffer<RADF_FFI_T> u1v, ffi::Buffer<RADD_FFI_T> u1d,
                         ffi::Buffer<RADF_FFI_T> u2v, ffi::Buffer<RADD_FFI_T> u2d,
                         F32 wa1, F32 ba1, F32 wb1, F32 wa2, F32 ba2, F32 wb2,
                         F32 vr1, F32 vr2, F32 cdeg, F32 scal, F32 par, F32 S_pair,
                         RF32 SC_pair, RF32 GFV_pair,
                         int64_t P, int64_t sh0, int64_t sh1, int64_t r0, int64_t r1) {
  B7Params p{reinterpret_cast<const qk_t*>(qk1.typed_data()), reinterpret_cast<const v1_t*>(v1.typed_data()),
             reinterpret_cast<const qk_t*>(qk2.typed_data()), reinterpret_cast<const gx_t*>(gdx.typed_data()),
             ev.typed_data(), gdev.typed_data(),
             reinterpret_cast<const int4*>(PI.typed_data()), reinterpret_cast<const float4*>(PG.typed_data()),
             off.typed_data(),
             reinterpret_cast<const radd_t*>(u1d.typed_data()), reinterpret_cast<const radd_t*>(u2d.typed_data()),
             reinterpret_cast<const radf_t*>(u1v.typed_data()), reinterpret_cast<const radf_t*>(u2v.typed_data()),
             wa1.typed_data(), ba1.typed_data(), wb1.typed_data(), wa2.typed_data(), ba2.typed_data(),
             wb2.typed_data(), vr1.typed_data(), vr2.typed_data(), cdeg.typed_data(), scal.typed_data(),
             par.typed_data(), S_pair.typed_data(),
             SC_pair->typed_data(), GFV_pair->typed_data(), nullptr, nullptr, nullptr,
             (int)off.dimensions()[0] - 1, (int)P,
             {min(SH, max(4, ((int)sh0 + 3) & ~3)), min(SH, max(4, ((int)sh1 + 3) & ~3))},
             {min(R,  max(4, ((int)r0  + 3) & ~3)), min(R,  max(4, ((int)r1  + 3) & ~3))}};
  maybe_init_bwd_smem(stream);
  const int gx = (NCH_B == 1) ? num_sms() : (num_sms() * CTAS);
  const bool ch0_half = (p.sh_c[0] <= SH / 2);
  constexpr int RKT_FULL = R / 8;
  const int req_rkt = (max(p.r_c[0], p.r_c[1]) + 7) / 8;
  if constexpr (PREC < 2 && RKT_FULL >= 6) {
    if (req_rkt <= RKT_FULL - 2) {
      if (ch0_half) bwd7_v3<true,  RKT_FULL - 2><<<dim3(gx, NCH_B == 1 ? 2 : 1), NTH, B7_V3_SMEM, stream>>>(p);
      else          bwd7_v3<false, RKT_FULL - 2><<<dim3(gx, NCH_B == 1 ? 2 : 1), NTH, B7_V3_SMEM, stream>>>(p);
    } else if (req_rkt <= RKT_FULL - 1) {
      if (ch0_half) bwd7_v3<true,  RKT_FULL - 1><<<dim3(gx, NCH_B == 1 ? 2 : 1), NTH, B7_V3_SMEM, stream>>>(p);
      else          bwd7_v3<false, RKT_FULL - 1><<<dim3(gx, NCH_B == 1 ? 2 : 1), NTH, B7_V3_SMEM, stream>>>(p);
    } else {
      if (ch0_half) bwd7_v3<true,  RKT_FULL><<<dim3(gx, NCH_B == 1 ? 2 : 1), NTH, B7_V3_SMEM, stream>>>(p);
      else          bwd7_v3<false, RKT_FULL><<<dim3(gx, NCH_B == 1 ? 2 : 1), NTH, B7_V3_SMEM, stream>>>(p);
    }
  } else {
    if (ch0_half) bwd7_v3<true,  RKT_FULL><<<dim3(gx, NCH_B == 1 ? 2 : 1), NTH, B7_V3_SMEM, stream>>>(p);
    else          bwd7_v3<false, RKT_FULL><<<dim3(gx, NCH_B == 1 ? 2 : 1), NTH, B7_V3_SMEM, stream>>>(p);
  }
  return launch_status();
}

SO3LR_FFI_HANDLER(BwdPair7, B7Impl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<QK_FFI_T>>().Arg<ffi::Buffer<V1_FFI_T>>().Arg<ffi::Buffer<QK_FFI_T>>()
        .Arg<F32>().Arg<ffi::Buffer<GX_FFI_T>>().Arg<F32>().Arg<S32>().Arg<F32>().Arg<S32>()
        .Arg<ffi::Buffer<RADF_FFI_T>>().Arg<ffi::Buffer<RADD_FFI_T>>()
        .Arg<ffi::Buffer<RADF_FFI_T>>().Arg<ffi::Buffer<RADD_FFI_T>>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Ret<F32>().Ret<F32>().Attr<int64_t>("P")
        .Attr<int64_t>("sh0").Attr<int64_t>("sh1").Attr<int64_t>("r0").Attr<int64_t>("r1"));
#endif

static ffi::Error GatherImpl(cudaStream_t stream,
                             ffi::Buffer<QK_FFI_T> qk1, ffi::Buffer<QK_FFI_T> qk2, ffi::Buffer<GX_FFI_T> gdx,
                             ffi::Buffer<WST_FFI_T> Wst,
                             F32 SC_pair, F32 GFV_pair,
                             F32 gev_in, F32 f_in, S32 nbr, S32 cnt, S32 PIDX, S32 row0,
                             RF32 gq1, RF32 gk1, RF32 gv1, RF32 gq2, RF32 gk2, RF32 gev_out, RF32 f_out,
                             int64_t P, int64_t NL, int64_t local, int64_t KS, int64_t halo_H, int64_t local_ev) {
  auto d = nbr.dimensions();
  GatherParams p{reinterpret_cast<const qk_t*>(qk1.typed_data()), reinterpret_cast<const qk_t*>(qk2.typed_data()),
                 reinterpret_cast<const gx_t*>(gdx.typed_data()), reinterpret_cast<const wst_t*>(Wst.typed_data()),
                 SC_pair.typed_data(), GFV_pair.typed_data(),
                 gev_in.typed_data(), f_in.typed_data(), nbr.typed_data(), cnt.typed_data(), PIDX.typed_data(),
                 row0.typed_data(), gq1->typed_data(), gk1->typed_data(), gv1->typed_data(), gq2->typed_data(),
                 gk2->typed_data(), gev_out->typed_data(), f_out->typed_data(),
                 (int)cnt.dimensions()[0], (int)d[1], (int)NL, (int)P, (int)local, (int)KS,
                 (int)halo_H, (int)local_ev};
  bwd_gather<<<(p.nl * WPA_B + GW_BWD - 1) / GW_BWD, GW_BWD * 32, 0, stream>>>(p);
  return launch_status();
}

SO3LR_FFI_HANDLER(BwdGather, GatherImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<QK_FFI_T>>().Arg<ffi::Buffer<QK_FFI_T>>().Arg<ffi::Buffer<GX_FFI_T>>()
        .Arg<ffi::Buffer<WST_FFI_T>>()
        .Arg<F32>().Arg<F32>()
        .Arg<F32>().Arg<F32>().Arg<S32>().Arg<S32>().Arg<S32>().Arg<S32>()
        .Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>()
        .Attr<int64_t>("P").Attr<int64_t>("NL").Attr<int64_t>("local").Attr<int64_t>("KS")
        .Attr<int64_t>("halo_H").Attr<int64_t>("local_ev"));

// Layer-0 GFV-only gather (when layer 0 has no _l0 table, e.g. legacy so3lr: dE/dx_in is unused ->
// skips 100% of Wst, SC_pair, qk1, qk2, gdx loads and gq1..gk2 stores!)
struct GatherGFVParams {
  const float *__restrict__ GFV_pair, *__restrict__ gev_in, *__restrict__ f_in;
  const int *__restrict__ cnt, *__restrict__ PIDX, *__restrict__ row0;
  float *__restrict__ gev_out, *__restrict__ f_out;
  int n, K, nl, pmax, halo_H, local_ev;
};

__global__ void __launch_bounds__(GW_BWD * 32, 4) bwd_gather_gfv(GatherGFVParams p) {
#if GSPLIT > 1
  __shared__ float reds[GW_BWD][32];
#endif
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int part = warp % GSPLIT, hw = (warp / GSPLIT) % HSPLIT_B;
  const int r0 = p.row0[0], al = (blockIdx.x * GW_BWD + warp) / WPA_B, a = r0 + al;
  const bool live = a >= p.row0[1] && al < p.nl && a < p.n;
  const int n_a = live ? min(p.cnt[a], p.K) : 0;
  const int my_m = hw * 32 + lane;
  const bool my_m_valid = (my_m < M + NFW);
  const size_t srow = (size_t)al * p.K;
  float sv = 0.f;

  int c = part;
#pragma unroll 1
  for (; c + 3 * GSPLIT < n_a; c += 4 * GSPLIT) {
    int p_raw[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) p_raw[u] = __ldg(p.PIDX + srow + c + u * GSPLIT);
    float gv[4] = {0.f, 0.f, 0.f, 0.f};
    if (my_m_valid) {
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int pq = (p_raw[u] < 0) ? ~p_raw[u] : p_raw[u];
        const float* gp0 = p.GFV_pair + (size_t)pq * GFVS + my_m;
        gv[u] = __ldg(gp0);
        if constexpr (NCH_B == 1) gv[u] += __ldg(gp0 + (size_t)p.pmax * GFVS);
      }
#pragma unroll
      for (int u = 0; u < 4; ++u)
        sv = fmaf(((p_raw[u] < 0) && my_m < M + 3) ? -1.f : 1.f, gv[u], sv);
    }
  }
#pragma unroll 1
  for (; c < n_a; c += GSPLIT) {
    const int p_raw = __ldg(p.PIDX + srow + c);
    if (my_m_valid) {
      const bool rev = (p_raw < 0);
      const int pq = rev ? ~p_raw : p_raw;
      const float* gp0 = p.GFV_pair + (size_t)pq * GFVS + my_m;
      float gv = __ldg(gp0);
      if constexpr (NCH_B == 1) gv += __ldg(gp0 + (size_t)p.pmax * GFVS);
      sv = fmaf((rev && my_m < M + 3) ? -1.f : 1.f, gv, sv);
    }
  }
#if GSPLIT == 1
  if (!live) return;
#elif GSPLIT == 2
  if (part == 1) reds[warp][lane] = sv;
  __syncthreads();
  if (part != 0 || !live) return;
  sv += reds[warp + 1][lane];
#else
  reds[warp][lane] = sv;
  __syncthreads();
  if (part != 0 || !live) return;
#pragma unroll
  for (int k = 1; k < GSPLIT; ++k) sv += reds[warp + k][lane];
#endif
  const int gev_in_row = p.halo_H ? (p.halo_H + al) : a;
  const int gev_out_row = p.local_ev ? al : a;
  if (my_m < M) p.gev_out[(size_t)gev_out_row * M + my_m] = p.gev_in[(size_t)gev_in_row * M + my_m] + sv;
  else if (my_m < M + NFW) p.f_out[(size_t)(my_m - M) * p.n + a] = p.f_in[(size_t)(my_m - M) * p.n + a] + sv;
}

static ffi::Error GatherGFVImpl(cudaStream_t stream, F32 GFV_pair, F32 gev_in, F32 f_in,
                                S32 cnt, S32 PIDX, S32 row0, RF32 gev_out, RF32 f_out,
                                int64_t P, int64_t K, int64_t NL, int64_t halo_H, int64_t local_ev) {
  GatherGFVParams p{GFV_pair.typed_data(), gev_in.typed_data(), f_in.typed_data(),
                    cnt.typed_data(), PIDX.typed_data(), row0.typed_data(),
                    gev_out->typed_data(), f_out->typed_data(),
                    (int)cnt.dimensions()[0], (int)K, (int)NL, (int)P, (int)halo_H, (int)local_ev};
  bwd_gather_gfv<<<(p.nl * WPA_B + GW_BWD - 1) / GW_BWD, GW_BWD * 32, 0, stream>>>(p);
  return launch_status();
}

SO3LR_FFI_HANDLER(BwdGatherGFV, GatherGFVImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F32>().Arg<F32>().Arg<F32>()
        .Arg<S32>().Arg<S32>().Arg<S32>()
        .Ret<F32>().Ret<F32>()
        .Attr<int64_t>("P").Attr<int64_t>("K").Attr<int64_t>("NL")
        .Attr<int64_t>("halo_H").Attr<int64_t>("local_ev"));

static ffi::Error GatherProjImpl(
    cudaStream_t stream,
    ffi::Buffer<QK_FFI_T> qk1, ffi::Buffer<QK_FFI_T> qk2, ffi::Buffer<GX_FFI_T> gdx,
    ffi::Buffer<WST_FFI_T> Wst, F32 SC_pair, F32 GFV_pair,
    F32 gev_in, F32 f_in, S32 nbr, S32 cnt, S32 PIDX, S32 row0,
    F32 inv_rms, ffi::Buffer<WBWD_FFI_T> W_bwd_hi, ffi::Buffer<WBWD_FFI_T> W_bwd_lo, F32 gdx_add,
    RF32 gx_out, RF32 gev_out, RF32 f_out,
    int64_t P, int64_t NL, int64_t KS, int64_t halo_H, int64_t local_ev, int64_t local_out, int64_t do_norm) {
#if (VNH == 4 || VNH == 8) && (((WST_FMT == 1) && G16) || (!QK16 && !G16 && (WST_FMT == 0)))
  auto d = nbr.dimensions();
  GatherProjParams p{reinterpret_cast<const qk_t*>(qk1.typed_data()),
                     reinterpret_cast<const qk_t*>(qk2.typed_data()),
                     reinterpret_cast<const gx_t*>(gdx.typed_data()),
                     reinterpret_cast<const wst_t*>(Wst.typed_data()),
                     SC_pair.typed_data(), GFV_pair.typed_data(),
                     gev_in.typed_data(), f_in.typed_data(),
                     nbr.typed_data(), cnt.typed_data(), PIDX.typed_data(), row0.typed_data(),
                     inv_rms.typed_data(),
                     W_bwd_hi.typed_data(),
                     W_bwd_lo.typed_data(),
                     gdx_add.typed_data(),
                     gx_out->typed_data(), gev_out->typed_data(), f_out->typed_data(),
                     (int)cnt.dimensions()[0], (int)d[1], (int)NL, (int)P, (int)KS,
                     (int)halo_H, (int)local_ev, (int)local_out, (int)do_norm};
  maybe_init_bwd_smem(stream);
  bwd_gather_proj<<<(p.nl + ATOMS_GP - 1) / ATOMS_GP, GW_BWD * 32, 0, stream>>>(p);
  return launch_status();
#else
  (void)stream; (void)qk1; (void)qk2; (void)gdx; (void)Wst; (void)SC_pair; (void)GFV_pair;
  (void)gev_in; (void)f_in; (void)nbr; (void)cnt; (void)PIDX; (void)row0; (void)inv_rms;
  (void)W_bwd_hi; (void)W_bwd_lo; (void)gdx_add; (void)gx_out; (void)gev_out; (void)f_out;
  (void)P; (void)NL; (void)KS; (void)halo_H; (void)local_ev; (void)local_out; (void)do_norm;
  return ffi::Error::InvalidArgument("BwdGatherProj requires NH=4/8");
#endif
}

SO3LR_FFI_HANDLER(BwdGatherProj, GatherProjImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<QK_FFI_T>>().Arg<ffi::Buffer<QK_FFI_T>>().Arg<ffi::Buffer<GX_FFI_T>>()
        .Arg<ffi::Buffer<WST_FFI_T>>().Arg<F32>().Arg<F32>()
        .Arg<F32>().Arg<F32>().Arg<S32>().Arg<S32>().Arg<S32>().Arg<S32>()
        .Arg<F32>().Arg<ffi::Buffer<WBWD_FFI_T>>().Arg<ffi::Buffer<WBWD_FFI_T>>().Arg<F32>()
        .Ret<F32>().Ret<F32>().Ret<F32>()
        .Attr<int64_t>("P").Attr<int64_t>("NL").Attr<int64_t>("KS").Attr<int64_t>("halo_H")
        .Attr<int64_t>("local_ev").Attr<int64_t>("local_out").Attr<int64_t>("do_norm"));
