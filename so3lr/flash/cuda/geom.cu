// Shared geometry & short-range CUDA kernels (model-independent, compiled once per GPU):
//   - BuildGridFast: 3-pass CUDA counting sort -> (order, cell_start, cell_of, px_o, py_o, pz_o)
//   - EllSort: coalesced 3-cell X-span neighbor search + in-SMEM bitonic sort + fused lo/hi
//   - PairPrepV2: unordered pair records (PI, PG) + 1-bit signed PIDX (no shadow slots!)
//   - SrPair: unordered-pair ZBL/NLH repulsion with r >= 1.5 A early-exit
#include <climits>
#include <cstdint>
#include <cuda_fp16.h>

#include "attn_common.cuh"
#include "ffi_common.cuh"

using RF64 = ffi::ResultBuffer<ffi::F64>;

constexpr float FLOOR_W_GEOM = 0.05f;

__device__ __forceinline__ void geom_red_add(float* addr, float val) {
#if __CUDA_ARCH__ >= 800
  asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" ::"l"(addr), "f"(val));
#else
  atomicAdd(addr, val);
#endif
}

// ===================================================================================== //
// 1. BuildGridFast: CUDA counting sort for arbitrary cell counts (< 0.1 ms for 98k atoms)
// ===================================================================================== //
__global__ void bg_count_cells(const double* __restrict__ px, const double* __restrict__ py,
                               const double* __restrict__ pz, const double* __restrict__ box,
                               int* __restrict__ cell_of, int* __restrict__ cell_cnt,
                               int n, int NX, int NY, int NZ,
                               const int* __restrict__ do_run = nullptr) {
  if (do_run && *do_run == 0) return;
  const int a = blockIdx.x * 256 + threadIdx.x;
  if (a >= n) return;
  const double Lx = box[0], Ly = box[1], Lz = box[2];
  const double wx = wrap_box(__ldg(px + a), Lx);
  const double wy = wrap_box(__ldg(py + a), Ly);
  const double wz = wrap_box(__ldg(pz + a), Lz);
  const int cx = min(max((int)floor(wx * ((double)NX / Lx)), 0), NX - 1);
  const int cy = min(max((int)floor(wy * ((double)NY / Ly)), 0), NY - 1);
  const int cz = min(max((int)floor(wz * ((double)NZ / Lz)), 0), NZ - 1);
  const int c = (cz * NY + cy) * NX + cx;
  cell_of[a] = c;
  atomicAdd(cell_cnt + c, 1);
}

__global__ void bg_scan_blocks(const int* __restrict__ in, int* __restrict__ out,
                               int* __restrict__ blk_sums, int ncells,
                               const int* __restrict__ do_run = nullptr) {
  if (do_run && *do_run == 0) return;
  const int tid = threadIdx.x, i = blockIdx.x * 256 + tid;
  const int orig = (i < ncells) ? in[i] : 0;
  int v = orig;
  const int lane = tid & 31, warp = tid >> 5;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    int t = __shfl_up_sync(0xffffffff, v, d);
    if (lane >= d) v += t;
  }
  __shared__ int wsum[8];
  if (lane == 31) wsum[warp] = v;
  __syncthreads();
  if (warp == 0) {
    int ws = (lane < 8) ? wsum[lane] : 0;
#pragma unroll
    for (int d = 1; d < 8; d <<= 1) {
      int t = __shfl_up_sync(0xffffffff, ws, d);
      if (lane >= d) ws += t;
    }
    if (lane < 8) wsum[lane] = ws;
  }
  __syncthreads();
  const int inc = v + ((warp > 0) ? wsum[warp - 1] : 0);
  if (i < ncells) out[i] = inc - orig;
  if (tid == 255) blk_sums[blockIdx.x] = inc;
}

__global__ void bg_scan_top(int* __restrict__ blk_sums, int* __restrict__ cell_start_end, int nblks,
                            const int* __restrict__ do_run = nullptr) {
  if (do_run && *do_run == 0) return;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ int wsum[8];
  __shared__ int chunk_tot;
  int running = 0;
  for (int base = 0; base < nblks; base += 256) {
    const int i = base + tid;
    const int orig = (i < nblks) ? blk_sums[i] : 0;
    int v = orig;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int t = __shfl_up_sync(0xffffffff, v, d);
      if (lane >= d) v += t;
    }
    if (lane == 31) wsum[warp] = v;
    __syncthreads();
    if (warp == 0) {
      int ws = (lane < 8) ? wsum[lane] : 0;
#pragma unroll
      for (int d = 1; d < 8; d <<= 1) {
        int t = __shfl_up_sync(0xffffffff, ws, d);
        if (lane >= d) ws += t;
      }
      if (lane < 8) wsum[lane] = ws;
    }
    __syncthreads();
    const int inc = v + ((warp > 0) ? wsum[warp - 1] : 0);
    if (i < nblks) blk_sums[i] = running + (inc - orig);
    if (tid == 255) chunk_tot = inc;
    __syncthreads();
    running += chunk_tot;
    __syncthreads();
  }
  if (tid == 0) cell_start_end[0] = running;
}

__global__ void __launch_bounds__(1024) bg_scan_1cta(
    const int* __restrict__ cnt, int* __restrict__ start, int* __restrict__ cur, int ncells,
    const int* __restrict__ do_run = nullptr) {
  if (do_run && *do_run == 0) return;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ int wsum[32];
  __shared__ int chunk_tot;
  int running = 0;
  for (int base = 0; base < ncells; base += 1024) {
    const int i = base + tid;
    const int orig = (i < ncells) ? cnt[i] : 0;
    int v = orig;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int t = __shfl_up_sync(0xffffffff, v, d);
      if (lane >= d) v += t;
    }
    if (lane == 31) wsum[warp] = v;
    __syncthreads();
    if (warp == 0) {
      int ws = wsum[lane];
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        int t = __shfl_up_sync(0xffffffff, ws, d);
        if (lane >= d) ws += t;
      }
      wsum[lane] = ws;
    }
    __syncthreads();
    const int inc = v + ((warp > 0) ? wsum[warp - 1] : 0);
    if (i < ncells) {
      const int exc = running + (inc - orig);
      start[i] = exc;
      cur[i] = exc;
    }
    if (tid == 1023) chunk_tot = inc;
    __syncthreads();
    running += chunk_tot;
    __syncthreads();
  }
  if (tid == 0) start[ncells] = running;
}

__global__ void bg_add_offsets(int* __restrict__ cell_start, int* __restrict__ cell_cur,
                               const int* __restrict__ blk_sums, int ncells,
                               const int* __restrict__ do_run = nullptr) {
  if (do_run && *do_run == 0) return;
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= ncells) return;
  const int s = cell_start[i] + blk_sums[blockIdx.x];
  cell_start[i] = s;
  cell_cur[i] = s;
}

__global__ void bg_scatter_atoms(const double* __restrict__ px, const double* __restrict__ py,
                                 const double* __restrict__ pz, const double* __restrict__ box,
                                 const int* __restrict__ cell_of, int* __restrict__ cell_cur,
                                 int* __restrict__ order,
                                 double* __restrict__ px_o, double* __restrict__ py_o, double* __restrict__ pz_o,
                                 float4* __restrict__ pos_o, int n,
                                 const int* __restrict__ do_run = nullptr) {
  if (do_run && *do_run == 0) return;
  const int a = blockIdx.x * 256 + threadIdx.x;
  if (a >= n) return;
  const int c = cell_of[a];
  const int slot = atomicAdd(cell_cur + c, 1);
  const double wx = wrap_box(__ldg(px + a), box[0]);
  const double wy = wrap_box(__ldg(py + a), box[1]);
  const double wz = wrap_box(__ldg(pz + a), box[2]);
  order[slot] = a;
  px_o[slot] = wx;
  py_o[slot] = wy;
  pz_o[slot] = wz;
  pos_o[slot] = make_float4((float)wx, (float)wy, (float)wz, __int_as_float(a));
}

static ffi::Error BuildGridFastImpl(cudaStream_t stream,
                                    F64 px, F64 py, F64 pz, F64 box,
                                    RS32 order, RS32 cell_start, RS32 cell_of,
                                    RF64 px_o, RF64 py_o, RF64 pz_o, RF32 pos_o, RS32 scratch,
                                    int64_t NX, int64_t NY, int64_t NZ) {
  const int n = (int)px.dimensions()[0];
  const int ncells = (int)(NX * NY * NZ);
  const int nblks = (ncells + 255) / 256;
  int* cell_cnt = scratch->typed_data();
  int* cell_cur = cell_cnt + ncells;
  int* blk_sums = cell_cur + ncells;

  cudaMemsetAsync(cell_cnt, 0, (size_t)ncells * sizeof(int), stream);
  const int blk_n = (n + 255) / 256;
  bg_count_cells<<<blk_n, 256, 0, stream>>>(
      px.typed_data(), py.typed_data(), pz.typed_data(), box.typed_data(),
      cell_of->typed_data(), cell_cnt, n, (int)NX, (int)NY, (int)NZ);
  if (ncells <= 65536) {
    bg_scan_1cta<<<1, 1024, 0, stream>>>(cell_cnt, cell_start->typed_data(), cell_cur, ncells);
  } else {
    bg_scan_blocks<<<nblks, 256, 0, stream>>>(cell_cnt, cell_start->typed_data(), blk_sums, ncells);
    bg_scan_top<<<1, 256, 0, stream>>>(blk_sums, cell_start->typed_data() + ncells, nblks);
    bg_add_offsets<<<nblks, 256, 0, stream>>>(cell_start->typed_data(), cell_cur, blk_sums, ncells);
  }
  bg_scatter_atoms<<<blk_n, 256, 0, stream>>>(
      px.typed_data(), py.typed_data(), pz.typed_data(), box.typed_data(),
      cell_of->typed_data(), cell_cur, order->typed_data(),
      px_o->typed_data(), py_o->typed_data(), pz_o->typed_data(),
      reinterpret_cast<float4*>(pos_o->typed_data()), n);
  return launch_status();
}

// ===================================================================================== //
// 2. EllSort: coalesced 3-cell X-span + float4 fast scan + in-SMEM bitonic sort + lo/hi
// ===================================================================================== //
constexpr int ELL_WPB = 8;

struct EllSortParams {
  const double *px, *py, *pz, *px_o, *py_o, *pz_o, *box;
  const float4 *pos_o;
  const int *order, *cell_start, *cell_of, *row0, *do_run;
  int *nbr, *cnt, *lo, *hi;
  double rc2;
  int n, nl, K, Kpow, NX, NY, NZ, KS, local_out;
};

__device__ __forceinline__ int ell_unwrap(int c, int n, int KS, int& sh) {
  const int t = c + (KS / n + 1) * n;
  sh = t / n - (KS / n + 1);
  return t % n;
}

__device__ __forceinline__ int ell_pack(int shx, int shy, int shz, int KS) {
  const int W = 2 * KS + 1;
  return (shx + KS) + W * ((shy + KS) + W * (shz + KS));
}

__global__ void __launch_bounds__(ELL_WPB * 32, 4) ell_sort_kernel(EllSortParams p) {
  if (p.do_run && *p.do_run == 0) return;
  extern __shared__ int sm_nbr[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int r0 = p.row0 ? p.row0[0] : 0;
  const int al = blockIdx.x * ELL_WPB + warp;
  if (al >= p.nl) return;
  const int a = r0 + al;
  if (a >= p.n) {
    if (lane == 0) { p.lo[al] = 0; p.hi[al] = 0; }
    return;
  }

  const double Lx = p.box[0], Ly = p.box[1], Lz = p.box[2];
  const double inv_Lx = 1.0 / Lx, inv_Ly = 1.0 / Ly, inv_Lz = 1.0 / Lz;
  const double ax = wrap_box(p.px[a], Lx);
  const double ay = wrap_box(p.py[a], Ly);
  const double az = wrap_box(p.pz[a], Lz);
  const double rc2 = p.rc2;
  const float ax_f = (float)ax;
  const float rc2_lo = (float)(rc2 - 2e-2), rc2_hi = (float)(rc2 + 2e-2);

  const int NX = p.NX, NY = p.NY, NZ = p.NZ, KS = p.KS, K = p.K, Kpow = p.Kpow;
  const bool no_wrap = (!KS && NX >= 4 && NY >= 4 && NZ >= 4);
  const int c = p.cell_of[a];
  const int cx = c % NX, cy = (c / NX) % NY, cz = c / (NX * NY);

  int* srow = sm_nbr + warp * Kpow;
  for (int i = lane; i < Kpow; i += 32) srow[i] = INT_MAX;
  __syncwarp();

  const int W = KS ? (2 * KS + 1) : 3;
  const int hw = W >> 1;
  const int W3 = W * W * W;
  const int C0 = (W3 - 1) >> 1;

  int n_found = 0;
  for (int dz = -hw; dz <= hw; ++dz) {
    if (!KS && ((NZ == 1 && dz != 0) || (NZ == 2 && dz == 1))) continue;
    int shz = 0, zc = 0;
    if (KS) {
      zc = ell_unwrap(cz + dz, NZ, KS, shz);
    } else if (no_wrap) {
      const int tz = cz + dz;
      shz = (tz < 0) ? -1 : ((tz >= NZ) ? 1 : 0);
      zc = tz - shz * NZ;
    } else {
      zc = (cz + dz + NZ) % NZ;
    }
    const double sz_off = (KS || no_wrap) ? ((double)shz * Lz - az) : -az;

    for (int dy = -hw; dy <= hw; ++dy) {
      if (!KS && ((NY == 1 && dy != 0) || (NY == 2 && dy == 1))) continue;
      int shy = 0, yc = 0;
      if (KS) {
        yc = ell_unwrap(cy + dy, NY, KS, shy);
      } else if (no_wrap) {
        const int ty = cy + dy;
        shy = (ty < 0) ? -1 : ((ty >= NY) ? 1 : 0);
        yc = ty - shy * NY;
      } else {
        yc = (cy + dy + NY) % NY;
      }
      const double sy_off = (KS || no_wrap) ? ((double)shy * Ly - ay) : -ay;
      const int row_yz = (zc * NY + yc) * NX;

      if (!KS && NX >= 3 && cx > 0 && cx < NX - 1) {
        const int s = p.cell_start[row_yz + cx - 1];
        const int e = p.cell_start[row_yz + cx + 2];
        if (no_wrap) {
          const float sy_off_f = (float)sy_off, sz_off_f = (float)sz_off;
          for (int k0 = s; k0 < e; k0 += 32) {
            const int kk = k0 + lane;
            bool hit = false;
            int v = INT_MAX;
            if (kk < e) {
              const float4 po = __ldg(p.pos_o + kk);
              const float fx = po.x - ax_f;
              const float fy = po.y + sy_off_f;
              const float fz = po.z + sz_off_f;
              const float r2f = fmaf(fx, fx, fmaf(fy, fy, fz * fz));
              bool in = (r2f < rc2_lo);
              if (!in && r2f < rc2_hi) {
                const double ddx = __ldg(p.px_o + kk) - ax;
                const double ddy = __ldg(p.py_o + kk) + sy_off;
                const double ddz = __ldg(p.pz_o + kk) + sz_off;
                in = (ddx * ddx + ddy * ddy + ddz * ddz < rc2);
              }
              if (in) {
                const int j = __float_as_int(po.w);
                if (j != a) { hit = true; v = j; }
              }
            }
            const unsigned mask = __ballot_sync(0xffffffff, hit);
            if (mask) {
              const int slot = n_found + __popc(mask & ((1u << lane) - 1u));
              if (hit && slot < K) srow[slot] = v;
              n_found += __popc(mask);
            }
          }
        } else {
          for (int k0 = s; k0 < e; k0 += 32) {
            const int kk = k0 + lane;
            bool hit = false;
            int v = INT_MAX;
            if (kk < e) {
              double ddx = __ldg(p.px_o + kk) - ax;
              double ddy = __ldg(p.py_o + kk) + sy_off;
              double ddz = __ldg(p.pz_o + kk) + sz_off;
              ddx -= Lx * floor(ddx * inv_Lx + 0.5);
              ddy -= Ly * floor(ddy * inv_Ly + 0.5);
              ddz -= Lz * floor(ddz * inv_Lz + 0.5);
              const double r2 = ddx * ddx + ddy * ddy + ddz * ddz;
              if (r2 < rc2) {
                const int j = __ldg(p.order + kk);
                if (j != a) { hit = true; v = j; }
              }
            }
            const unsigned mask = __ballot_sync(0xffffffff, hit);
            if (mask) {
              const int slot = n_found + __popc(mask & ((1u << lane) - 1u));
              if (hit && slot < K) srow[slot] = v;
              n_found += __popc(mask);
            }
          }
        }
      } else {
        for (int dx = -hw; dx <= hw; ++dx) {
          if (!KS && ((NX == 1 && dx != 0) || (NX == 2 && dx == 1))) continue;
          int shx = 0, xc = 0;
          if (KS) {
            xc = ell_unwrap(cx + dx, NX, KS, shx);
          } else if (no_wrap) {
            const int tx = cx + dx;
            shx = (tx < 0) ? -1 : ((tx >= NX) ? 1 : 0);
            xc = tx - shx * NX;
          } else {
            xc = (cx + dx + NX) % NX;
          }
          const double sx_off = (KS || no_wrap) ? ((double)shx * Lx - ax) : -ax;
          const int cc = row_yz + xc;
          const int s = p.cell_start[cc];
          const int e = p.cell_start[cc + 1];
          if (s >= e) continue;
          const int code = KS ? ell_pack(shx, shy, shz, KS) : 0;

          for (int k0 = s; k0 < e; k0 += 32) {
            const int kk = k0 + lane;
            bool hit = false;
            int v = INT_MAX;
            if (kk < e) {
              double ddx = __ldg(p.px_o + kk) + sx_off;
              double ddy = __ldg(p.py_o + kk) + sy_off;
              double ddz = __ldg(p.pz_o + kk) + sz_off;
              if (!KS && !no_wrap) {
                ddx -= Lx * floor(ddx * inv_Lx + 0.5);
                ddy -= Ly * floor(ddy * inv_Ly + 0.5);
                ddz -= Lz * floor(ddz * inv_Lz + 0.5);
              }
              const double r2 = ddx * ddx + ddy * ddy + ddz * ddz;
              if (r2 < rc2) {
                const int j = __ldg(p.order + kk);
                const bool self = KS ? (j == a && code == C0) : (j == a);
                if (!self) {
                  hit = true;
                  v = KS ? (j * W3 + code) : j;
                }
              }
            }
            const unsigned mask = __ballot_sync(0xffffffff, hit);
            if (mask) {
              const int slot = n_found + __popc(mask & ((1u << lane) - 1u));
              if (hit && slot < K) srow[slot] = v;
              n_found += __popc(mask);
            }
          }
        }
      }
    }
  }
  __syncwarp();

  for (int size = 2; size <= Kpow; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      for (int idx = lane; idx < (Kpow >> 1); idx += 32) {
        const int pos = (idx / stride) * (stride << 1) + (idx & (stride - 1));
        const int i = pos, j = pos + stride;
        const bool asc = ((pos & size) == 0);
        const int vi = srow[i], vj = srow[j];
        if ((vi > vj) == asc) { srow[i] = vj; srow[j] = vi; }
      }
      __syncwarp();
    }
  }

  const int C = KS ? W3 : 1;
  const int lo_thr = r0 * C;
  const int hi_thr = a * C + (KS ? C0 : 0);
  int lo_c = 0, hi_c = 0;
  const int out_row = p.local_out ? al : a;
  int* dst = p.nbr + (size_t)out_row * K;
  for (int i = lane; i < K; i += 32) {
    const int v = srow[i];
    dst[i] = v;
    if (v < lo_thr) ++lo_c;
    if (v < hi_thr) ++hi_c;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    lo_c += __shfl_xor_sync(0xffffffff, lo_c, o);
    hi_c += __shfl_xor_sync(0xffffffff, hi_c, o);
  }
  if (lane == 0) {
    p.cnt[out_row] = n_found;
    p.lo[al] = lo_c;
    p.hi[al] = hi_c;
  }
}

static ffi::Error EllSortImpl(cudaStream_t stream,
                              F64 px, F64 py, F64 pz, F64 px_o, F64 py_o, F64 pz_o, F32 pos_o, F64 box,
                              S32 order, S32 cell_start, S32 cell_of, S32 row0,
                              RS32 nbr, RS32 cnt, RS32 lo, RS32 hi,
                              double rc2, int64_t NX, int64_t NY, int64_t NZ, int64_t K, int64_t NL, int64_t KS,
                              int64_t local_out) {
  EllSortParams p{};
  p.px = px.typed_data(); p.py = py.typed_data(); p.pz = pz.typed_data();
  p.px_o = px_o.typed_data(); p.py_o = py_o.typed_data(); p.pz_o = pz_o.typed_data();
  p.pos_o = reinterpret_cast<const float4*>(pos_o.typed_data());
  p.box = box.typed_data();
  p.order = order.typed_data(); p.cell_start = cell_start.typed_data(); p.cell_of = cell_of.typed_data();
  p.row0 = row0.typed_data();
  p.nbr = nbr->typed_data(); p.cnt = cnt->typed_data(); p.lo = lo->typed_data(); p.hi = hi->typed_data();
  p.rc2 = rc2;
  p.n = (int)px.dimensions()[0]; p.nl = (int)NL; p.K = (int)K;
  int kp = 32;
  while (kp < p.K) kp <<= 1;
  p.Kpow = kp;
  p.NX = (int)NX; p.NY = (int)NY; p.NZ = (int)NZ; p.KS = (int)KS;
  p.local_out = (int)local_out;
  if (!p.local_out && p.nl < p.n) cudaMemsetAsync(p.cnt, 0, (size_t)p.n * sizeof(int), stream);
  const int grid = (p.nl + ELL_WPB - 1) / ELL_WPB;
  const size_t smem = (size_t)ELL_WPB * p.Kpow * sizeof(int);
  ell_sort_kernel<<<grid, ELL_WPB * 32, smem, stream>>>(p);
  return launch_status();
}

// ===================================================================================== //
// 2b. EllFilter: exact Verlet skin compaction (float4 fast scan, 0 SMEM, 0 sort!)
// ===================================================================================== //
__global__ void ef_wrap_pos_f4(const double* __restrict__ px, const double* __restrict__ py,
                               const double* __restrict__ pz, const double* __restrict__ box,
                               float4* __restrict__ pos_w, int n) {
  const int a = blockIdx.x * 256 + threadIdx.x;
  if (a >= n) return;
  pos_w[a] = make_float4((float)wrap_box(__ldg(px + a), box[0]),
                         (float)wrap_box(__ldg(py + a), box[1]),
                         (float)wrap_box(__ldg(pz + a), box[2]), 0.f);
}

struct EllFilterParams {
  const double *px, *py, *pz, *box;
  const float4 *pos_w;
  const int *nbr_skin, *cnt_skin, *row0;
  int *nbr, *cnt, *lo, *hi;
  double rc2;
  int n, nl, K_skin, K, local_skin;
};

__global__ void __launch_bounds__(ELL_WPB * 32, 4) ell_filter_kernel(EllFilterParams p) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int r0 = p.row0[0];
  const int al = blockIdx.x * ELL_WPB + warp;
  if (al >= p.nl) return;
  const int a = r0 + al;
  if (a >= p.n) return;

  const double Lx = p.box[0], Ly = p.box[1], Lz = p.box[2];
  const double inv_Lx = 1.0 / Lx, inv_Ly = 1.0 / Ly, inv_Lz = 1.0 / Lz;
  const float Lxf = (float)Lx, Lyf = (float)Ly, Lzf = (float)Lz;
  const float hLxf = 0.5f * Lxf, hLyf = 0.5f * Lyf, hLzf = 0.5f * Lzf;
  const float4 pa = __ldg(p.pos_w + a);
  const double rc2 = p.rc2;
  const float rc2_lo = (float)(rc2 - 2e-2), rc2_hi = (float)(rc2 + 2e-2);
  const int K = p.K, K_skin = p.K_skin;
  const int skin_row = p.local_skin ? al : a;
  const int n_skin = min(p.cnt_skin[skin_row], K_skin);

  const int* src = p.nbr_skin + (size_t)skin_row * K_skin;
  int* dst = p.nbr + (size_t)a * K;
  int n_found = 0, lo_c = 0, hi_c = 0;

  for (int k0 = 0; k0 < n_skin; k0 += 32) {
    const int kk = k0 + lane;
    bool hit = false;
    int v = INT_MAX;
    if (kk < n_skin) {
      v = __ldg(src + kk);
      if (v < INT_MAX) {
        const float4 pb = __ldg(p.pos_w + v);
        float fx = pb.x - pa.x, fy = pb.y - pa.y, fz = pb.z - pa.z;
        fx -= (fx > hLxf) ? Lxf : ((fx < -hLxf) ? -Lxf : 0.f);
        fy -= (fy > hLyf) ? Lyf : ((fy < -hLyf) ? -Lyf : 0.f);
        fz -= (fz > hLzf) ? Lzf : ((fz < -hLzf) ? -Lzf : 0.f);
        const float r2f = fmaf(fx, fx, fmaf(fy, fy, fz * fz));
        hit = (r2f < rc2_lo);
        if (!hit && r2f < rc2_hi) {
          double ddx = __ldg(p.px + v) - __ldg(p.px + a); ddx -= Lx * floor(ddx * inv_Lx + 0.5);
          double ddy = __ldg(p.py + v) - __ldg(p.py + a); ddy -= Ly * floor(ddy * inv_Ly + 0.5);
          double ddz = __ldg(p.pz + v) - __ldg(p.pz + a); ddz -= Lz * floor(ddz * inv_Lz + 0.5);
          hit = (ddx * ddx + ddy * ddy + ddz * ddz < rc2);
        }
      }
    }
    const unsigned mask = __ballot_sync(0xffffffff, hit);
    if (mask) {
      const int slot = n_found + __popc(mask & ((1u << lane) - 1u));
      if (hit && slot < K) {
        dst[slot] = v;
        if (v < r0) ++lo_c;
        if (v < a) ++hi_c;
      }
      n_found += __popc(mask);
    }
  }
  const int nf = min(n_found, K);
  for (int i = nf + lane; i < K; i += 32) dst[i] = INT_MAX;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    lo_c += __shfl_xor_sync(0xffffffff, lo_c, o);
    hi_c += __shfl_xor_sync(0xffffffff, hi_c, o);
  }
  if (lane == 0) {
    p.cnt[a] = n_found;
    p.lo[al] = lo_c;
    p.hi[al] = hi_c;
  }
}

static ffi::Error EllFilterImpl(cudaStream_t stream,
                                F64 px, F64 py, F64 pz, F64 box,
                                S32 nbr_skin, S32 cnt_skin, S32 row0,
                                RS32 nbr, RS32 cnt, RS32 lo, RS32 hi, RF32 pos_w,
                                double rc2, int64_t K_skin, int64_t K, int64_t NL, int64_t local_skin) {
  EllFilterParams p{};
  p.px = px.typed_data(); p.py = py.typed_data(); p.pz = pz.typed_data(); p.box = box.typed_data();
  p.pos_w = reinterpret_cast<const float4*>(pos_w->typed_data());
  p.nbr_skin = nbr_skin.typed_data(); p.cnt_skin = cnt_skin.typed_data(); p.row0 = row0.typed_data();
  p.nbr = nbr->typed_data(); p.cnt = cnt->typed_data(); p.lo = lo->typed_data(); p.hi = hi->typed_data();
  p.rc2 = rc2;
  p.n = (int)px.dimensions()[0]; p.nl = (int)NL;
  p.K_skin = (int)K_skin; p.K = (int)K; p.local_skin = (int)local_skin;
  if (p.n <= 0 || p.nl <= 0) return launch_status();
  ef_wrap_pos_f4<<<(p.n + 255) / 256, 256, 0, stream>>>(
      p.px, p.py, p.pz, p.box, reinterpret_cast<float4*>(pos_w->typed_data()), p.n);
  if (p.nl < p.n) cudaMemsetAsync(p.cnt, 0, (size_t)p.n * sizeof(int), stream);
  const int grid = (p.nl + ELL_WPB - 1) / ELL_WPB;
  ell_filter_kernel<<<grid, ELL_WPB * 32, 0, stream>>>(p);
  return launch_status();
}

// ===================================================================================== //
// 3. PairPrepV2: unordered pair records (PI, PG) + 1-bit signed PIDX + fused ZBL/NLH repulsion!
// ===================================================================================== //
struct PrepV2Params {
  const double *px, *py, *pz, *box;
  const int *nbr, *cnt, *z, *off, *lo, *hi, *tile_atom, *row0;
  const float *rmin, *scal, *rep_a, *rep_b, *sr_scal;
  int4* PI;    // (a, b, slot_ab, slot_ba or -1 if b outside chunk / overflowed)
  float4* PG;  // [2*q]: (ux, uy, uz, r), [2*q+1]: (ce, dce, drt, rt / spacing)
  int* PIDX;   // directed slot -> q (forward) or ~q (reverse, negative!)
  float *energy, *fw;
  int *nbr_w, *halo_over;
  int n, K, zmax, nk, nl, pmax, KS, do_sr, halo_H;
};

__global__ void pair_prep_v2(PrepV2Params p) {
  const int P = min(p.off[p.nl], p.pmax);
  const int q = blockIdx.x * blockDim.x + threadIdx.x;
  if (q >= P) return;
  const float spacing = p.scal[1], rc = p.scal[3];
  const int r0 = p.row0[0];
  int al = p.tile_atom[q >> 4];
  while (p.off[al + 1] <= q) ++al;
  const int a = r0 + al;
  const int j = q - p.off[al], la = p.lo[al], ha = p.hi[al];
  const int c = j < la ? j : j + (ha - la);
  const int v = p.nbr[(size_t)a * p.K + c];
  const int b = edge_atom(v, p.KS);
  const int W = 2 * p.KS + 1, C = W * W * W;
  const int back = a * C + (C - 1 - (v - b * C));
  const bool b_local = b >= r0 && b < r0 + p.nl;
  const int cm = b_local ? min(p.cnt[b], p.K) : 0;
  int lo = 0, hi = cm;
  const int* row = p.nbr + (size_t)b * p.K;
  while (lo < hi) {
    int mid = (lo + hi) >> 1;
    if (row[mid] < back) lo = mid + 1; else hi = mid;
  }
  const bool found = lo < cm && row[lo] == back;
  const int sba = found ? (b - r0) * p.K + lo : -1;
  double dxd, dyd, dzd;
  edge_disp(p.px, p.py, p.pz, a, v, p.KS, p.box[0], p.box[1], p.box[2], dxd, dyd, dzd);
  float dx = (float)dxd, dy = (float)dyd, dz = (float)dzd;
  float r2 = dx * dx + dy * dy + dz * dz;
  bool ok = r2 > 0.f;
  float rr = ok ? sqrtf(r2) : 2.f * rc;
  float inv = 1.f / rr;
  bool inside = rr < rc;
  float ce, dce;
  cutoff_poly(rr, rc, ce, dce);
  int za = p.z[a], zb = p.z[b];
  int l0 = min(za, zb) - 1, h0 = max(za, zb) - 1;
  float d_off = p.rmin[l0 * p.zmax + h0] + FLOOR_W_GEOM;
  float tt = __expf(-2.f * fmaxf((d_off - rr) / FLOOR_W_GEOM, 0.f));
  float th = (1.f - tt) / (1.f + tt);
  bool above = rr >= d_off;
  float rt = above ? rr : d_off - FLOOR_W_GEOM * th;
  float drt = above ? 1.f : 1.f - th * th;
  const float ux = ok ? dx * inv : 1.f, uy = ok ? dy * inv : 0.f, uz = ok ? dz * inv : 0.f;
  if (p.halo_H > 0) {
    const int nw = p.nl + 2 * p.halo_H;
    const int wa = p.halo_H + al;
    int wb = (b - r0 + p.halo_H) % p.n;
    if (wb < 0) wb += p.n;
    if (wb >= nw) {
      atomicExch(p.halo_over, 1);
      wb = 0;
    }
    p.PI[q] = make_int4(wa, wb, al * p.K + c, sba);
    p.nbr_w[al * p.K + c] = wb;
    if (found) p.nbr_w[(b - r0) * p.K + lo] = wa;
  } else {
    p.PI[q] = make_int4(a, b, al * p.K + c, sba);
  }
  p.PIDX[al * p.K + c] = q;
  if (found) p.PIDX[(b - r0) * p.K + lo] = ~q;
  p.PG[2 * q] = make_float4(ux, uy, uz, rr);
  p.PG[2 * q + 1] = make_float4(ce, dce, drt, rt / spacing);

  // Fused short-range ZBL/NLH repulsion (< 1% of pairs have rr < 1.5 A; zero extra HBM reload!)
  if (p.do_sr && ok && inside && rr < 1.5f) {
    const int r_end = min(r0 + p.nl, p.n);
    const bool a_loc = (a >= r0 && a < r_end);
    const bool b_loc = (sba >= 0) && (b >= r0 && b < r_end);
    if (a_loc || b_loc) {
      const int base = (l0 * p.zmax + h0) * p.nk;
      float yv = 0.f, dyv = 0.f;
      for (int k = 0; k < p.nk; ++k) {
        const float ca = __ldg(p.rep_a + base + k);
        const float cb = __ldg(p.rep_b + base + k);
        const float ex = ca * expf(-cb * rr);
        yv += ex;
        dyv -= cb * ex;
      }
      float w, dw;
      switching_fn(rr, 0.f, 1.f / 1.5f, w, dw);
      const float xk = p.sr_scal[0] * (float)(za * zb) * inv;
      const float e_half = 0.5f * w * ce * xk * yv;
      const float de = dw * ce * xk * yv + w * dce * xk * yv - w * ce * xk * inv * yv + w * ce * xk * dyv;
      const float fx = de * ux, fy = de * uy, fz = de * uz;
      const float wx = fx * rr * ux, wy = fy * rr * uy, wz = fz * rr * uz;
      const size_t n = (size_t)p.n;
      if (a_loc) {
        geom_red_add(p.energy + a, e_half);
        geom_red_add(p.fw + 0 * n + a, fx); geom_red_add(p.fw + 1 * n + a, fy); geom_red_add(p.fw + 2 * n + a, fz);
        geom_red_add(p.fw + 3 * n + a, wx); geom_red_add(p.fw + 4 * n + a, wy); geom_red_add(p.fw + 5 * n + a, wz);
      }
      if (b_loc) {
        geom_red_add(p.energy + b, e_half);
        geom_red_add(p.fw + 0 * n + b, -fx); geom_red_add(p.fw + 1 * n + b, -fy); geom_red_add(p.fw + 2 * n + b, -fz);
        geom_red_add(p.fw + 3 * n + b, wx);  geom_red_add(p.fw + 4 * n + b, wy);  geom_red_add(p.fw + 5 * n + b, wz);
      }
    }
  }
}

__global__ void prep_scan_blocks(const int* __restrict__ cnt, const int* __restrict__ lo,
                                 const int* __restrict__ hi, const int* __restrict__ row0,
                                 int* __restrict__ off, int* __restrict__ blk_sums, int n, int nl, int K) {
  const int tid = threadIdx.x, al = blockIdx.x * 256 + tid;
  const int r0 = row0[0];
  const int orig = (al < nl && r0 + al < n) ? (min(cnt[r0 + al], K) - (hi[al] - lo[al])) : 0;
  int v = orig;
  const int lane = tid & 31, warp = tid >> 5;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    int t = __shfl_up_sync(0xffffffff, v, d);
    if (lane >= d) v += t;
  }
  __shared__ int wsum[8];
  if (lane == 31) wsum[warp] = v;
  __syncthreads();
  if (warp == 0) {
    int ws = (lane < 8) ? wsum[lane] : 0;
#pragma unroll
    for (int d = 1; d < 8; d <<= 1) {
      int t = __shfl_up_sync(0xffffffff, ws, d);
      if (lane >= d) ws += t;
    }
    if (lane < 8) wsum[lane] = ws;
  }
  __syncthreads();
  const int inc = v + ((warp > 0) ? wsum[warp - 1] : 0);
  if (al < nl) off[al] = inc - orig;
  if (tid == 255) blk_sums[blockIdx.x] = inc;
}

__global__ void prep_add_off(int* __restrict__ off, const int* __restrict__ blk_sums, int nl) {
  const int al = blockIdx.x * 256 + threadIdx.x;
  if (al < nl) off[al] += blk_sums[blockIdx.x];
}

__global__ void prep_tile_atom(const int* __restrict__ off, int* __restrict__ tile_atom,
                               int nl, int pmax, int tiles16) {
  const int P = min(off[nl], pmax);
  const int nt = min((P + 15) >> 4, tiles16);
  const int t = blockIdx.x * 256 + threadIdx.x;
  if (t >= nt) return;
  const int key = t << 4;
  int lo = 0, hi = nl + 1;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (off[mid] <= key) lo = mid + 1; else hi = mid;
  }
  tile_atom[t] = min(max(lo - 1, 0), nl - 1);
}

static ffi::Error PairPrepV2Impl(cudaStream_t stream,
                                 F64 px, F64 py, F64 pz, F64 box,
                                 S32 nbr, S32 cnt, S32 z, S32 lo, S32 hi, S32 row0,
                                 F32 rmin, F32 scal, S32 pidx_in, F32 rep_a, F32 rep_b, F32 sr_scal,
                                 RS32 PI, RF32 PG, RS32 PIDX, RS32 off_out, RF32 energy, RF32 fw,
                                 RS32 nbr_w, RS32 halo_over, RS32 scratch,
                                 int64_t zmax, int64_t nk, int64_t P, int64_t NL, int64_t KS, int64_t do_sr,
                                 int64_t halo_H) {
  PrepV2Params p{};
  p.px = px.typed_data(); p.py = py.typed_data(); p.pz = pz.typed_data(); p.box = box.typed_data();
  p.nbr = nbr.typed_data(); p.cnt = cnt.typed_data(); p.z = z.typed_data();
  p.lo = lo.typed_data(); p.hi = hi.typed_data();
  p.row0 = row0.typed_data();
  p.rmin = rmin.typed_data(); p.scal = scal.typed_data();
  p.rep_a = rep_a.typed_data(); p.rep_b = rep_b.typed_data(); p.sr_scal = sr_scal.typed_data();
  p.PI = reinterpret_cast<int4*>(PI->typed_data());
  p.PG = reinterpret_cast<float4*>(PG->typed_data());
  p.PIDX = PIDX->typed_data();
  p.energy = energy->typed_data(); p.fw = fw->typed_data();
  p.nbr_w = nbr_w->typed_data(); p.halo_over = halo_over->typed_data();
  auto d = nbr.dimensions();
  p.n = (int)d[0]; p.K = (int)d[1]; p.zmax = (int)zmax; p.nk = (int)nk; p.nl = (int)NL;
  p.pmax = (int)P; p.KS = (int)KS; p.do_sr = (int)do_sr; p.halo_H = (int)halo_H;
  const int nblks_nl = (p.nl + 255) / 256;
  const int tiles16 = (p.pmax + 15) / 16;
  int* off_p = off_out->typed_data();
  int* blk_sums = scratch->typed_data();
  int* tile_atom_p = blk_sums + nblks_nl;
  p.off = off_p;
  p.tile_atom = tile_atom_p;
  if (p.nl > 0) {
    prep_scan_blocks<<<nblks_nl, 256, 0, stream>>>(p.cnt, p.lo, p.hi, p.row0, off_p, blk_sums, p.n, p.nl, p.K);
    bg_scan_top<<<1, 256, 0, stream>>>(blk_sums, off_p + p.nl, nblks_nl);
    prep_add_off<<<nblks_nl, 256, 0, stream>>>(off_p, blk_sums, p.nl);
    if (tiles16 > 0) {
      prep_tile_atom<<<(tiles16 + 255) / 256, 256, 0, stream>>>(off_p, tile_atom_p, p.nl, p.pmax, tiles16);
    }
  } else {
    cudaMemsetAsync(off_p, 0, sizeof(int), stream);
  }
  if (p.PIDX != pidx_in.typed_data())
    cudaMemcpyAsync(p.PIDX, pidx_in.typed_data(), (size_t)p.nl * p.K * sizeof(int), cudaMemcpyDeviceToDevice, stream);
  if (p.do_sr) {
    cudaMemsetAsync(p.energy, 0, (size_t)p.n * sizeof(float), stream);
    cudaMemsetAsync(p.fw, 0, (size_t)6 * p.n * sizeof(float), stream);
  }
  cudaMemsetAsync(p.halo_over, 0, sizeof(int), stream);
  if (p.halo_H > 0) {
    cudaMemsetAsync(p.nbr_w, 0, (size_t)p.nl * p.K * sizeof(int), stream);
  }
  if (p.pmax > 0) pair_prep_v2<<<(p.pmax + 255) / 256, 256, 0, stream>>>(p);
  return launch_status();
}

// ===================================================================================== //
// 4. Deterministic 65536-bin Slab/Morton Sort + Coalesced Force Unsort (< 0.06 ms!)
// ===================================================================================== //
__device__ __forceinline__ int ss_spread2_4(int v) {
  v = (v | (v << 2)) & 0x33;
  return (v | (v << 1)) & 0x55;
}

__device__ __forceinline__ int ss_spread3_5(int v) {
  v = (v | (v << 8)) & 0x100F;
  v = (v | (v << 4)) & 0x10C3;
  return (v | (v << 2)) & 0x1249;
}

__global__ void ss_count_bins(const double* __restrict__ R, const double* __restrict__ L,
                              int* __restrict__ bin_of, int* __restrict__ bin_cnt, int n, int axis,
                              const int* __restrict__ do_run = nullptr) {
  if (do_run && *do_run == 0) return;
  const int a = blockIdx.x * 256 + threadIdx.x;
  if (a >= n) return;
  const double inv_Lx = 1.0 / L[0], inv_Ly = 1.0 / L[1], inv_Lz = 1.0 / L[2];
  double fx = __ldg(R + (size_t)a * 3 + 0) * inv_Lx; fx -= floor(fx); if (fx >= 1.0) fx -= 1.0;
  double fy = __ldg(R + (size_t)a * 3 + 1) * inv_Ly; fy -= floor(fy); if (fy >= 1.0) fy -= 1.0;
  double fz = __ldg(R + (size_t)a * 3 + 2) * inv_Lz; fz -= floor(fz); if (fz >= 1.0) fz -= 1.0;
  int bin;
  if (axis < 0) {
    const int bx = min(max((int)floor(fx * 64.0), 0), 63);
    const int by = min(max((int)floor(fy * 32.0), 0), 31);
    const int bz = min(max((int)floor(fz * 32.0), 0), 31);
    bin = ((bx >> 5) << 15) | ss_spread3_5(bx & 31) | (ss_spread3_5(by) << 1) | (ss_spread3_5(bz) << 2);
  } else {
    const double f0 = (axis == 0) ? fx : ((axis == 1) ? fy : fz);
    const double f1 = (axis == 0) ? fy : ((axis == 1) ? fz : fx);
    const double f2 = (axis == 0) ? fz : ((axis == 1) ? fx : fy);
    const int b0 = min(max((int)floor(f0 * 256.0), 0), 255);
    const int b1 = min(max((int)floor(f1 * 16.0), 0), 15);
    const int b2 = min(max((int)floor(f2 * 16.0), 0), 15);
    bin = (b0 << 8) | ss_spread2_4(b1) | (ss_spread2_4(b2) << 1);
  }
  bin_of[a] = bin;
  atomicAdd(bin_cnt + bin, 1);
}

__global__ void ss_scatter_perm(const int* __restrict__ bin_of, int* __restrict__ bin_cur,
                                int* __restrict__ perm, int n,
                                const int* __restrict__ do_run = nullptr) {
  if (do_run && *do_run == 0) return;
  const int a = blockIdx.x * 256 + threadIdx.x;
  if (a >= n) return;
  const int slot = atomicAdd(bin_cur + bin_of[a], 1);
  perm[slot] = a;
}

__global__ void ss_sort_bins(const int* __restrict__ bin_start, int* __restrict__ perm,
                             const int* __restrict__ do_run = nullptr) {
  if (do_run && *do_run == 0) return;
  const int b = blockIdx.x * 256 + threadIdx.x;
  if (b >= 65536) return;
  const int s = bin_start[b], e = bin_start[b + 1], len = e - s;
  if (len <= 1) return;
  int* arr = perm + s;
  if (len <= 32) {
    for (int i = 1; i < len; ++i) {
      const int v = arr[i];
      int j = i;
      while (j > 0 && arr[j - 1] > v) {
        arr[j] = arr[j - 1];
        --j;
      }
      arr[j] = v;
    }
    return;
  }
  // In-place O(m log m) heapsort for clustered/non-uniform boxes where a single bin holds many atoms.
  auto sift_down = [arr](int root, int end) {
    while (true) {
      int child = 2 * root + 1;
      if (child >= end) break;
      if (child + 1 < end && arr[child] < arr[child + 1]) ++child;
      if (arr[root] < arr[child]) {
        const int tmp = arr[root]; arr[root] = arr[child]; arr[child] = tmp;
        root = child;
      } else {
        break;
      }
    }
  };
  for (int start = (len - 2) >> 1; start >= 0; --start) sift_down(start, len);
  for (int end = len - 1; end > 0; --end) {
    const int tmp = arr[0]; arr[0] = arr[end]; arr[end] = tmp;
    sift_down(0, end);
  }
}

__global__ void ss_gather_atoms(const double* __restrict__ R, const int* __restrict__ z,
                                const int* __restrict__ elem, const int* __restrict__ perm,
                                double* __restrict__ Rs, int* __restrict__ zs, int* __restrict__ elems, int n,
                                const int* __restrict__ do_run = nullptr) {
  if (do_run && *do_run == 0) return;
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= n) return;
  const int a = perm[i];
  Rs[(size_t)i * 3 + 0] = __ldg(R + (size_t)a * 3 + 0);
  Rs[(size_t)i * 3 + 1] = __ldg(R + (size_t)a * 3 + 1);
  Rs[(size_t)i * 3 + 2] = __ldg(R + (size_t)a * 3 + 2);
  zs[i] = __ldg(z + a);
  elems[i] = __ldg(elem + a);
}

static ffi::Error SlabSortImpl(cudaStream_t stream,
                               F64 R, F64 L, S32 z, S32 elem,
                               RS32 perm, RF64 Rs, RS32 zs, RS32 elems, RS32 scratch,
                               int64_t axis) {
  const int n = (int)z.dimensions()[0];
  if (n <= 0) return launch_status();
  constexpr int NBINS = 65536;
  constexpr int NBLKS = NBINS / 256;
  int* bin_cnt = scratch->typed_data();
  int* bin_start = bin_cnt + NBINS;
  int* bin_cur = bin_start + (NBINS + 1);
  int* blk_sums = bin_cur + NBINS;
  int* bin_of = blk_sums + NBLKS;
  cudaMemsetAsync(bin_cnt, 0, (size_t)NBINS * sizeof(int), stream);
  const int blk_n = (n + 255) / 256;
  ss_count_bins<<<blk_n, 256, 0, stream>>>(R.typed_data(), L.typed_data(), bin_of, bin_cnt, n, (int)axis);
  bg_scan_1cta<<<1, 1024, 0, stream>>>(bin_cnt, bin_start, bin_cur, NBINS);
  ss_scatter_perm<<<blk_n, 256, 0, stream>>>(bin_of, bin_cur, perm->typed_data(), n);
  ss_sort_bins<<<NBLKS, 256, 0, stream>>>(bin_start, perm->typed_data());
  ss_gather_atoms<<<blk_n, 256, 0, stream>>>(
      R.typed_data(), z.typed_data(), elem.typed_data(), perm->typed_data(),
      Rs->typed_data(), zs->typed_data(), elems->typed_data(), n);
  return launch_status();
}

__global__ void unsort_f3_kernel(const float* __restrict__ f_in, const int* __restrict__ perm,
                                 const float* __restrict__ mean_f, float* __restrict__ f_out,
                                 int n, int sub_mean) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= n) return;
  const int a = perm[i];
  const float m0 = sub_mean ? mean_f[0] : 0.f;
  const float m1 = sub_mean ? mean_f[1] : 0.f;
  const float m2 = sub_mean ? mean_f[2] : 0.f;
  f_out[(size_t)a * 3 + 0] = f_in[(size_t)i * 3 + 0] - m0;
  f_out[(size_t)a * 3 + 1] = f_in[(size_t)i * 3 + 1] - m1;
  f_out[(size_t)a * 3 + 2] = f_in[(size_t)i * 3 + 2] - m2;
}

static ffi::Error UnsortF3Impl(cudaStream_t stream, F32 f_in, S32 perm, F32 mean_f, RF32 f_out, int64_t sub_mean) {
  const int n = (int)perm.dimensions()[0];
  if (n <= 0) return launch_status();
  unsort_f3_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
      f_in.typed_data(), perm.typed_data(), mean_f.typed_data(), f_out->typed_data(), n, (int)sub_mean);
  return launch_status();
}

// ===================================================================================== //
// 4b. VerletStep: Zero-host-sync device-predicated Verlet skin check + in-place rebuild
//     Eliminates per-step lax.cond host sync (~35 us) and carry D2D copies (~32 us)!
// ===================================================================================== //
__global__ void vl_clear_flag(int* __restrict__ do_run) {
  if (threadIdx.x == 0) *do_run = 0;
}

__global__ void vl_gather_check(const double* __restrict__ R, const double* __restrict__ L,
                                const double* __restrict__ R_ref_s, const double* __restrict__ L_ref,
                                const int* __restrict__ perm, double* __restrict__ Rs_out,
                                int* __restrict__ do_run, double rc_skin, double skin,
                                int n, int sort_atoms) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  bool need = false;
  if (i < n) {
    const int a = sort_atoms ? __ldg(perm + i) : i;
    const double rx = __ldg(R + (size_t)a * 3 + 0);
    const double ry = __ldg(R + (size_t)a * 3 + 1);
    const double rz = __ldg(R + (size_t)a * 3 + 2);
    Rs_out[(size_t)i * 3 + 0] = rx;
    Rs_out[(size_t)i * 3 + 1] = ry;
    Rs_out[(size_t)i * 3 + 2] = rz;

    const double L0 = L[0], L1 = L[1], L2 = L[2];
    const double Lr0 = L_ref[0], Lr1 = L_ref[1], Lr2 = L_ref[2];
    double ds0 = rx / L0 - __ldg(R_ref_s + (size_t)i * 3 + 0) / Lr0;
    double ds1 = ry / L1 - __ldg(R_ref_s + (size_t)i * 3 + 1) / Lr1;
    double ds2 = rz / L2 - __ldg(R_ref_s + (size_t)i * 3 + 2) / Lr2;
    ds0 -= floor(ds0 + 0.5);
    ds1 -= floor(ds1 + 0.5);
    ds2 -= floor(ds2 + 0.5);
    const double dx = ds0 * L0, dy = ds1 * L1, dz = ds2 * L2;
    const double dr = sqrt(dx * dx + dy * dy + dz * dz);
    const double bd = rc_skin * fmax(fabs(L0 / Lr0 - 1.0), fmax(fabs(L1 / Lr1 - 1.0), fabs(L2 / Lr2 - 1.0)));
    need = !((2.0 * dr + bd) < skin);
  }
  if (__any_sync(0xffffffff, need)) {
    if ((threadIdx.x & 31) == 0) *do_run = 1;
  }
}

__global__ void vl_zero_ints(const int* __restrict__ do_run, int* __restrict__ buf, int count) {
  if (*do_run == 0) return;
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < count) buf[i] = 0;
}

__global__ void vl_prepare_rebuild(const int* __restrict__ do_run,
                                   const double* __restrict__ Rs, const double* __restrict__ L,
                                   double* __restrict__ R_ref_s, double* __restrict__ L_ref,
                                   double* __restrict__ px, double* __restrict__ py, double* __restrict__ pz,
                                   int* __restrict__ cell_cnt, int n, int ncells) {
  if (*do_run == 0) return;
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < ncells) cell_cnt[i] = 0;
  if (i < n) {
    const double rx = Rs[(size_t)i * 3 + 0];
    const double ry = Rs[(size_t)i * 3 + 1];
    const double rz = Rs[(size_t)i * 3 + 2];
    R_ref_s[(size_t)i * 3 + 0] = rx;
    R_ref_s[(size_t)i * 3 + 1] = ry;
    R_ref_s[(size_t)i * 3 + 2] = rz;
    px[i] = rx;
    py[i] = ry;
    pz[i] = rz;
  }
  if (i < 3) L_ref[i] = L[i];
}

static inline size_t verlet_scratch_ints(int n, int ncells) {
  auto align4 = [](size_t x) -> size_t { return (x + 3) & ~size_t(3); };
  constexpr size_t NBINS = 65536;
  constexpr size_t NBLKS_SS = NBINS / 256;
  const size_t nblks_c = (size_t)((ncells + 255) / 256);
  size_t off = 4;  // do_run
  off += NBINS + align4(NBINS + 1) + NBINS + NBLKS_SS + align4((size_t)n);
  off += align4((size_t)ncells) + align4((size_t)ncells) + align4(nblks_c) + align4((size_t)(ncells + 1));
  off += 4 * align4((size_t)n) + (size_t)4 * n + 6 * align4((size_t)2 * n);
  return off;
}

extern "C" int64_t VerletScratchInts(int n, int ncells) {
  return (int64_t)verlet_scratch_ints(n, ncells);
}

static ffi::Error VerletStepImpl(
    cudaStream_t stream,
    F64 R, F64 L, S32 z_orig, S32 elem_orig,
    F64 R_ref_in, S32 perm_in, S32 z_s_in, S32 elem_s_in, S32 nbr_in, S32 cnt_in, F64 L_ref_in,
    RF64 Rs_out, RF64 R_ref_out, RS32 perm_out, RS32 z_s_out, RS32 elem_s_out,
    RS32 nbr_out, RS32 cnt_out, RF64 L_ref_out, RS32 scratch,
    double rc_skin, double skin, int64_t NX, int64_t NY, int64_t NZ, int64_t K_skin, int64_t sort_atoms) {
  const int n = (int)z_orig.dimensions()[0];
  if (n <= 0) return ffi::Error::Success();

  auto ensure_alias = [&](void* dst, const void* src, size_t bytes) {
    if (dst != src) cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream);
  };
  ensure_alias(R_ref_out->typed_data(), R_ref_in.typed_data(), (size_t)n * 3 * sizeof(double));
  ensure_alias(perm_out->typed_data(), perm_in.typed_data(), (size_t)n * sizeof(int));
  ensure_alias(z_s_out->typed_data(), z_s_in.typed_data(), (size_t)n * sizeof(int));
  ensure_alias(elem_s_out->typed_data(), elem_s_in.typed_data(), (size_t)n * sizeof(int));
  ensure_alias(nbr_out->typed_data(), nbr_in.typed_data(), (size_t)n * (size_t)K_skin * sizeof(int));
  ensure_alias(cnt_out->typed_data(), cnt_in.typed_data(), (size_t)n * sizeof(int));
  ensure_alias(L_ref_out->typed_data(), L_ref_in.typed_data(), 3 * sizeof(double));

  auto align4 = [](size_t x) -> size_t { return (x + 3) & ~size_t(3); };
  int* sc = scratch->typed_data();
  size_t off = 0;
  int* do_run = sc + off; off += 4;

  constexpr int NBINS = 65536;
  constexpr int NBLKS_SS = NBINS / 256;
  int* bin_cnt   = sc + off; off += NBINS;
  int* bin_start = sc + off; off += align4(NBINS + 1);
  int* bin_cur   = sc + off; off += NBINS;
  int* blk_ss    = sc + off; off += NBLKS_SS;
  int* bin_of    = sc + off; off += align4((size_t)n);

  const int ncells = (int)(NX * NY * NZ);
  const int nblks_c = (ncells + 255) / 256;
  int* cell_cnt   = sc + off; off += align4((size_t)ncells);
  int* cell_cur   = sc + off; off += align4((size_t)ncells);
  int* blk_bg     = sc + off; off += align4((size_t)nblks_c);
  int* cell_start = sc + off; off += align4((size_t)(ncells + 1));
  int* cell_of    = sc + off; off += align4((size_t)n);
  int* order      = sc + off; off += align4((size_t)n);
  int* lo_tmp     = sc + off; off += align4((size_t)n);
  int* hi_tmp     = sc + off; off += align4((size_t)n);
  float4* pos_o   = reinterpret_cast<float4*>(sc + off); off += (size_t)4 * n;
  double* px_s    = reinterpret_cast<double*>(sc + off); off += align4((size_t)2 * n);
  double* py_s    = reinterpret_cast<double*>(sc + off); off += align4((size_t)2 * n);
  double* pz_s    = reinterpret_cast<double*>(sc + off); off += align4((size_t)2 * n);
  double* px_o    = reinterpret_cast<double*>(sc + off); off += align4((size_t)2 * n);
  double* py_o    = reinterpret_cast<double*>(sc + off); off += align4((size_t)2 * n);
  double* pz_o    = reinterpret_cast<double*>(sc + off); off += align4((size_t)2 * n);
  if ((size_t)scratch->dimensions()[0] < off || off != verlet_scratch_ints(n, ncells)) {
    return ffi::Error::Internal("VerletStep scratch buffer size mismatch");
  }

  const int blk_n = (n + 255) / 256;
  vl_clear_flag<<<1, 1, 0, stream>>>(do_run);
  vl_gather_check<<<blk_n, 256, 0, stream>>>(
      R.typed_data(), L.typed_data(), R_ref_out->typed_data(), L_ref_out->typed_data(),
      perm_out->typed_data(), Rs_out->typed_data(), do_run, rc_skin, skin, n, (int)sort_atoms);

  if (sort_atoms) {
    vl_zero_ints<<<NBLKS_SS, 256, 0, stream>>>(do_run, bin_cnt, NBINS);
    ss_count_bins<<<blk_n, 256, 0, stream>>>(R.typed_data(), L.typed_data(), bin_of, bin_cnt, n, -1, do_run);
    bg_scan_1cta<<<1, 1024, 0, stream>>>(bin_cnt, bin_start, bin_cur, NBINS, do_run);
    ss_scatter_perm<<<blk_n, 256, 0, stream>>>(bin_of, bin_cur, perm_out->typed_data(), n, do_run);
    ss_sort_bins<<<NBLKS_SS, 256, 0, stream>>>(bin_start, perm_out->typed_data(), do_run);
    ss_gather_atoms<<<blk_n, 256, 0, stream>>>(
        R.typed_data(), z_orig.typed_data(), elem_orig.typed_data(), perm_out->typed_data(),
        Rs_out->typed_data(), z_s_out->typed_data(), elem_s_out->typed_data(), n, do_run);
  }

  const int blk_prep = max(blk_n, nblks_c);
  vl_prepare_rebuild<<<blk_prep, 256, 0, stream>>>(
      do_run, Rs_out->typed_data(), L.typed_data(), R_ref_out->typed_data(), L_ref_out->typed_data(),
      px_s, py_s, pz_s, cell_cnt, n, ncells);

  bg_count_cells<<<blk_n, 256, 0, stream>>>(
      px_s, py_s, pz_s, L.typed_data(), cell_of, cell_cnt, n, (int)NX, (int)NY, (int)NZ, do_run);
  if (ncells <= 65536) {
    bg_scan_1cta<<<1, 1024, 0, stream>>>(cell_cnt, cell_start, cell_cur, ncells, do_run);
  } else {
    bg_scan_blocks<<<nblks_c, 256, 0, stream>>>(cell_cnt, cell_start, blk_bg, ncells, do_run);
    bg_scan_top<<<1, 256, 0, stream>>>(blk_bg, cell_start + ncells, nblks_c, do_run);
    bg_add_offsets<<<nblks_c, 256, 0, stream>>>(cell_start, cell_cur, blk_bg, ncells, do_run);
  }
  bg_scatter_atoms<<<blk_n, 256, 0, stream>>>(
      px_s, py_s, pz_s, L.typed_data(), cell_of, cell_cur, order, px_o, py_o, pz_o, pos_o, n, do_run);

  EllSortParams ep{};
  ep.px = px_s; ep.py = py_s; ep.pz = pz_s;
  ep.px_o = px_o; ep.py_o = py_o; ep.pz_o = pz_o;
  ep.pos_o = pos_o;
  ep.box = L.typed_data();
  ep.order = order; ep.cell_start = cell_start; ep.cell_of = cell_of;
  ep.row0 = nullptr; ep.do_run = do_run;
  ep.nbr = nbr_out->typed_data(); ep.cnt = cnt_out->typed_data();
  ep.lo = lo_tmp; ep.hi = hi_tmp;
  ep.rc2 = rc_skin * rc_skin;
  ep.n = n; ep.nl = n; ep.K = (int)K_skin;
  int kp = 32;
  while (kp < ep.K) kp <<= 1;
  ep.Kpow = kp;
  ep.NX = (int)NX; ep.NY = (int)NY; ep.NZ = (int)NZ; ep.KS = 0;
  const int grid_ell = (n + ELL_WPB - 1) / ELL_WPB;
  const size_t smem_ell = (size_t)ELL_WPB * ep.Kpow * sizeof(int);
  ell_sort_kernel<<<grid_ell, ELL_WPB * 32, smem_ell, stream>>>(ep);
  return launch_status();
}

SO3LR_FFI_HANDLER(BuildGridFast, BuildGridFastImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F64>().Arg<F64>().Arg<F64>().Arg<F64>()
        .Ret<S32>().Ret<S32>().Ret<S32>()
        .Ret<F64>().Ret<F64>().Ret<F64>().Ret<F32>().Ret<S32>()
        .Attr<int64_t>("NX").Attr<int64_t>("NY").Attr<int64_t>("NZ"));

SO3LR_FFI_HANDLER(EllSort, EllSortImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F64>().Arg<F64>().Arg<F64>().Arg<F64>().Arg<F64>().Arg<F64>().Arg<F32>().Arg<F64>()
        .Arg<S32>().Arg<S32>().Arg<S32>().Arg<S32>()
        .Ret<S32>().Ret<S32>().Ret<S32>().Ret<S32>()
        .Attr<double>("rc2").Attr<int64_t>("NX").Attr<int64_t>("NY").Attr<int64_t>("NZ")
        .Attr<int64_t>("K").Attr<int64_t>("NL").Attr<int64_t>("KS").Attr<int64_t>("local_out"));

SO3LR_FFI_HANDLER(EllFilter, EllFilterImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F64>().Arg<F64>().Arg<F64>().Arg<F64>()
        .Arg<S32>().Arg<S32>().Arg<S32>()
        .Ret<S32>().Ret<S32>().Ret<S32>().Ret<S32>().Ret<F32>()
        .Attr<double>("rc2").Attr<int64_t>("K_skin").Attr<int64_t>("K")
        .Attr<int64_t>("NL").Attr<int64_t>("local_skin"));

SO3LR_FFI_HANDLER(PairPrepV2, PairPrepV2Impl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F64>().Arg<F64>().Arg<F64>().Arg<F64>()
        .Arg<S32>().Arg<S32>().Arg<S32>().Arg<S32>().Arg<S32>().Arg<S32>()
        .Arg<F32>().Arg<F32>().Arg<S32>().Arg<F32>().Arg<F32>().Arg<F32>()
        .Ret<S32>().Ret<F32>().Ret<S32>().Ret<S32>().Ret<F32>().Ret<F32>().Ret<S32>().Ret<S32>().Ret<S32>()
        .Attr<int64_t>("zmax").Attr<int64_t>("nk").Attr<int64_t>("P").Attr<int64_t>("NL")
        .Attr<int64_t>("KS").Attr<int64_t>("do_sr").Attr<int64_t>("halo_H"));

SO3LR_FFI_HANDLER(SlabSort, SlabSortImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F64>().Arg<F64>().Arg<S32>().Arg<S32>()
        .Ret<S32>().Ret<F64>().Ret<S32>().Ret<S32>().Ret<S32>()
        .Attr<int64_t>("axis"));

SO3LR_FFI_HANDLER(UnsortF3, UnsortF3Impl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F32>().Arg<S32>().Arg<F32>().Ret<F32>()
        .Attr<int64_t>("sub_mean"));

SO3LR_FFI_HANDLER(VerletStep, VerletStepImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F64>().Arg<F64>().Arg<S32>().Arg<S32>()
        .Arg<F64>().Arg<S32>().Arg<S32>().Arg<S32>().Arg<S32>().Arg<S32>().Arg<F64>()
        .Ret<F64>().Ret<F64>().Ret<S32>().Ret<S32>().Ret<S32>().Ret<S32>().Ret<S32>().Ret<F64>().Ret<S32>()
        .Attr<double>("rc_skin").Attr<double>("skin")
        .Attr<int64_t>("NX").Attr<int64_t>("NY").Attr<int64_t>("NZ")
        .Attr<int64_t>("K_skin").Attr<int64_t>("sort_atoms"));

// ===================================================================================== //
// 5. FusedQKNormPack (F16 / F32) & FusedQKNormBwd:
//    Fuses 4x per-head RMS-norm + split + interleaved (q,k) packing (1.8x faster than XLA)
// ===================================================================================== //
namespace fused_qk {

constexpr float EPS = 1.0e-6f;
constexpr float INV_32 = 1.0f / 32.0f;

__device__ __forceinline__ float warp_sum32(float v) {
  v += __shfl_xor_sync(0xffffffff, v, 16);
  v += __shfl_xor_sync(0xffffffff, v, 8);
  v += __shfl_xor_sync(0xffffffff, v, 4);
  v += __shfl_xor_sync(0xffffffff, v, 2);
  v += __shfl_xor_sync(0xffffffff, v, 1);
  return v;
}

template <bool TO_F16, typename OutT>
__global__ void __launch_bounds__(256) qk_norm_pack(
    const float *__restrict__ y,
    OutT *__restrict__ qk1, OutT *__restrict__ v1, OutT *__restrict__ qk2,
    float *__restrict__ inv_rms, int n, int nh, int do_norm) {
  const int lane = threadIdx.x & 31;
  const int wid = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (wid >= n * nh) return;
  const float* base = y + (size_t)wid * 160 + lane;
  float q1 = base[0], k1 = base[32];
  const float vv = base[64];
  float q2 = base[96], k2 = base[128];
  float ir0 = 1.f, ir1 = 1.f, ir2 = 1.f, ir3 = 1.f;
  if (do_norm) {
    ir0 = 1.f / sqrtf(warp_sum32(q1 * q1) * INV_32 + EPS);
    ir1 = 1.f / sqrtf(warp_sum32(k1 * k1) * INV_32 + EPS);
    ir2 = 1.f / sqrtf(warp_sum32(q2 * q2) * INV_32 + EPS);
    ir3 = 1.f / sqrtf(warp_sum32(k2 * k2) * INV_32 + EPS);
    q1 *= ir0; k1 *= ir1; q2 *= ir2; k2 *= ir3;
  }
  if (lane == 0) *reinterpret_cast<float4*>(inv_rms + (size_t)wid * 4) = make_float4(ir0, ir1, ir2, ir3);
  const size_t f_idx = (size_t)wid * 32 + lane;
  if constexpr (TO_F16) {
    *reinterpret_cast<__half2*>(qk1 + f_idx * 2) = __floats2half2_rn(q1, k1);
    v1[f_idx] = __float2half_rn(vv);
    *reinterpret_cast<__half2*>(qk2 + f_idx * 2) = __floats2half2_rn(q2, k2);
  } else {
    *reinterpret_cast<float2*>(qk1 + f_idx * 2) = make_float2(q1, k1);
    v1[f_idx] = vv;
    *reinterpret_cast<float2*>(qk2 + f_idx * 2) = make_float2(q2, k2);
  }
}

__global__ void __launch_bounds__(256) qk_norm_bwd(
    const float *__restrict__ y, const float *__restrict__ inv_rms,
    const float *__restrict__ gq1, const float *__restrict__ gk1, const float *__restrict__ gv1,
    const float *__restrict__ gq2, const float *__restrict__ gk2,
    float *__restrict__ gy, int n, int nh, int do_norm) {
  const int lane = threadIdx.x & 31;
  const int wid = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (wid >= n * nh) return;
  const size_t f_idx = (size_t)wid * 32 + lane;
  float dq1 = gq1[f_idx], dk1 = gk1[f_idx];
  const float dv1 = gv1[f_idx];
  float dq2 = gq2[f_idx], dk2 = gk2[f_idx];
  if (do_norm) {
    const float* yb = y + (size_t)wid * 160 + lane;
    const float4 ir = *reinterpret_cast<const float4*>(inv_rms + (size_t)wid * 4);
    const float q1 = yb[0], k1 = yb[32], q2 = yb[96], k2 = yb[128];
    const float c0 = warp_sum32(dq1 * q1) * INV_32 * (ir.x * ir.x);
    const float c1 = warp_sum32(dk1 * k1) * INV_32 * (ir.y * ir.y);
    const float c2 = warp_sum32(dq2 * q2) * INV_32 * (ir.z * ir.z);
    const float c3 = warp_sum32(dk2 * k2) * INV_32 * (ir.w * ir.w);
    dq1 = ir.x * (dq1 - q1 * c0);
    dk1 = ir.y * (dk1 - k1 * c1);
    dq2 = ir.z * (dq2 - q2 * c2);
    dk2 = ir.w * (dk2 - k2 * c3);
  }
  float* ob = gy + (size_t)wid * 160 + lane;
  ob[0] = dq1; ob[32] = dk1; ob[64] = dv1; ob[96] = dq2; ob[128] = dk2;
}

static ffi::Error PackF16Impl(cudaStream_t stream, F32 y,
                              ffi::ResultBuffer<ffi::F16> qk1, ffi::ResultBuffer<ffi::F16> v1,
                              ffi::ResultBuffer<ffi::F16> qk2, RF32 inv_rms, int64_t nh, int64_t do_norm) {
  const int n = (int)y.dimensions()[0];
  qk_norm_pack<true, __half><<<(n * (int)nh + 7) / 8, 256, 0, stream>>>(
      y.typed_data(), reinterpret_cast<__half*>(qk1->typed_data()), reinterpret_cast<__half*>(v1->typed_data()),
      reinterpret_cast<__half*>(qk2->typed_data()), inv_rms->typed_data(), n, (int)nh, (int)do_norm);
  return launch_status();
}

static ffi::Error PackF32Impl(cudaStream_t stream, F32 y,
                              RF32 qk1, RF32 v1, RF32 qk2, RF32 inv_rms, int64_t nh, int64_t do_norm) {
  const int n = (int)y.dimensions()[0];
  qk_norm_pack<false, float><<<(n * (int)nh + 7) / 8, 256, 0, stream>>>(
      y.typed_data(), qk1->typed_data(), v1->typed_data(), qk2->typed_data(),
      inv_rms->typed_data(), n, (int)nh, (int)do_norm);
  return launch_status();
}

static ffi::Error BwdImpl(cudaStream_t stream, F32 y, F32 inv_rms,
                          F32 gq1, F32 gk1, F32 gv1, F32 gq2, F32 gk2, RF32 gy, int64_t nh, int64_t do_norm) {
  const int n = (int)y.dimensions()[0];
  qk_norm_bwd<<<(n * (int)nh + 7) / 8, 256, 0, stream>>>(
      y.typed_data(), inv_rms.typed_data(), gq1.typed_data(), gk1.typed_data(), gv1.typed_data(),
      gq2.typed_data(), gk2.typed_data(), gy->typed_data(), n, (int)nh, (int)do_norm);
  return launch_status();
}

}  // namespace fused_qk

SO3LR_FFI_HANDLER(FusedQKNormPackF16, fused_qk::PackF16Impl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F32>()
        .Ret<ffi::Buffer<ffi::F16>>().Ret<ffi::Buffer<ffi::F16>>().Ret<ffi::Buffer<ffi::F16>>().Ret<F32>()
        .Attr<int64_t>("nh").Attr<int64_t>("do_norm"));

SO3LR_FFI_HANDLER(FusedQKNormPackF32, fused_qk::PackF32Impl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F32>().Ret<F32>().Ret<F32>().Ret<F32>().Ret<F32>()
        .Attr<int64_t>("nh").Attr<int64_t>("do_norm"));

SO3LR_FFI_HANDLER(FusedQKNormBwd, fused_qk::BwdImpl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Arg<F32>().Ret<F32>()
        .Attr<int64_t>("nh").Attr<int64_t>("do_norm"));
