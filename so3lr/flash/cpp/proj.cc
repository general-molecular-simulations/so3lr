// A layer's per-head projections (engine._project) for the CPU engine, forward and backward:
// q1 k1 v1 q2 k2 = W_p[h] x[h] per head h (G features each), q and k RMS-normed over a head's
// features (qk_norm). Atoms in blocks of PB, OpenMP over blocks; per head the five projections as
// one dense layer [G, 5G] (dense.h's register tiles over packed panels, CpuSO3LR._make_cpp_project):
// each weight load shared by a tile of atoms, where one atom at a time streamed all 5 NH G G
// weights from L2 per atom.
// The forward also gives each normed projection's 1/rms per atom and head (inv [n, 4 NH], rows 0:
// not wanted), so that the backward needs no projection again: for y = o / rms(o),
//   dE/do = inv (g - y mean(g y))
// with y the forward's (normed) output, and dE/dx[h] = sum_p W_p[h]^T dE/do_p as one dense layer
// [5G, G] per head.
// The forward's stores cost more than its arithmetic once the team spans chiplets: the rows it
// writes were read in the last step by the partners' threads, ~30-40% of them on other chiplets at
// 12k atoms on 48 cores, and each line must be taken back from their caches first. 12k water, 48
// cores of one socket: 0.51 ms a call, 0.23 with the rows written to a thread's own
// scratch (a timing-only ablation), 0.21 at 1.5k atoms on 6 cores of one chiplet. Non-temporal stores (no read for ownership) gave 0.44 ms, and the attention's passes then
// read the thread's own rows from DRAM (no faster in all: dropped); the lines are now taken for
// writing a head ahead (pin.h's prefetchw_span).
#include <cmath>
#include <cstdint>
#include <cstring>

#include "dense.h"
#include "omp_shim.h"
#include "pin.h"
#include "projblk.h"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

// the per-block bodies (and the sizes PF, PNH, PG, P5, PB): projblk.h, shared with post.cc's folded
// kernels. Their norms' sums side by side (projblk.h): proj_bwd 0.79 -> 0.69 ms a step at 12k water
// on two sockets (63 threads), 0.51 -> 0.40 at 1.5k on 8 cores; proj_fwd within noise.

// Wf: per head [G][5G] packed panels (projblk.h); norm: q, k RMS-normed; inv: null, or [n][4][NH]
template <typename T>
static void proj_forward(const T* x, const T* Wf, int n, int norm, int threads, T* out[5], T* inv) {
  const cpupin::Plan& pins = cpupin::plan(threads);
  cpupin::Steal st(n, PB, threads);    // (pin.h: the split, then stealing)
#pragma omp parallel num_threads(threads)
  {
    cpupin::pin(pins);
    alignas(64) T xb[PB][PF], ob[PB][P5];
    st.claim([&](int blk) {
      const int i0 = blk * PB, nb = n - i0 < PB ? n - i0 : PB;
      proj_fwd_block(x + (size_t)i0 * PF, i0, nb, Wf, norm, out, inv, xb, ob);
    });
  }
}

// Wb: per head [5G][G] packed panels (projblk.h); y[5]: the forward's outputs (the normed ones read
// only); g[5] their cotangents
template <typename T>
static void proj_backward(const T* const* y, const T* inv, const T* Wb, int n, int norm, int threads,
                          const T* const* g, T* gx) {
  const cpupin::Plan& pins = cpupin::plan(threads);
  cpupin::Steal st(n, PB, threads);    // (pin.h: the split, then stealing)
#pragma omp parallel num_threads(threads)
  {
    cpupin::pin(pins);
    alignas(64) T go[PB][P5], gb[PB][PG];
    st.claim([&](int blk) {
      const int i0 = blk * PB, nb = n - i0 < PB ? n - i0 : PB;
      proj_bwd_block(y, inv, Wb, i0, nb, norm, g, gx + (size_t)i0 * PF, PF, false, true, go, gb);
    });
  }
}

template <ffi::DataType DT>
using QB = ffi::Buffer<DT>;
template <ffi::DataType DT>
using QRB = ffi::ResultBuffer<DT>;

static int nthreads(int64_t threads) { return threads > 0 ? (int)threads : omp_get_max_threads(); }

template <ffi::DataType DT>
static ffi::Error ProjFwdImpl(QB<DT> x, QB<DT> Wf, QRB<DT> q1, QRB<DT> k1, QRB<DT> v1, QRB<DT> q2, QRB<DT> k2,
                              QRB<DT> inv, int64_t norm, int64_t threads) {
  using T = ffi::NativeType<DT>;
  const int n = (int)x.dimensions()[0];
  if (Wf.element_count() != (size_t)PNH * PG * P5)
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "proj: the packed weights do not fit");
  T* out[5] = {q1->typed_data(), k1->typed_data(), v1->typed_data(), q2->typed_data(), k2->typed_data()};
  T* iv = norm && inv->element_count() == (size_t)n * 4 * PNH ? inv->typed_data() : nullptr;
  proj_forward(x.typed_data(), Wf.typed_data(), n, (int)norm, nthreads(threads), out, iv);
  return ffi::Error::Success();
}

template <ffi::DataType DT>
static ffi::Error ProjBwdImpl(QB<DT> y1, QB<DT> y2, QB<DT> y4, QB<DT> y5, QB<DT> inv, QB<DT> Wb, QB<DT> g1, QB<DT> g2,
                              QB<DT> g3, QB<DT> g4, QB<DT> g5, QRB<DT> gx, int64_t norm, int64_t threads) {
  using T = ffi::NativeType<DT>;
  const int n = (int)gx->dimensions()[0];
  if (Wb.element_count() != (size_t)PNH * PG * P5 || (norm && inv.element_count() != (size_t)n * 4 * PNH))
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "proj: the packed weights or the norms do not fit");
  const T* y[5] = {y1.typed_data(), y2.typed_data(), nullptr, y4.typed_data(), y5.typed_data()};
  const T* g[5] = {g1.typed_data(), g2.typed_data(), g3.typed_data(), g4.typed_data(), g5.typed_data()};
  proj_backward(y, inv.typed_data(), Wb.typed_data(), n, (int)norm, nthreads(threads), g, gx->typed_data());
  return ffi::Error::Success();
}

#define DEFINE_PROJ(SFX, DT)                                                                           \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(ProjFwd##SFX, ProjFwdImpl<DT>,                                         \
      ffi::Ffi::Bind().Arg<QB<DT>>().Arg<QB<DT>>().Ret<QB<DT>>().Ret<QB<DT>>()                         \
          .Ret<QB<DT>>().Ret<QB<DT>>().Ret<QB<DT>>().Ret<QB<DT>>().Attr<int64_t>("norm")               \
          .Attr<int64_t>("threads"));                                                                  \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(ProjBwd##SFX, ProjBwdImpl<DT>,                                         \
      ffi::Ffi::Bind().Arg<QB<DT>>().Arg<QB<DT>>().Arg<QB<DT>>().Arg<QB<DT>>().Arg<QB<DT>>()           \
          .Arg<QB<DT>>().Arg<QB<DT>>().Arg<QB<DT>>().Arg<QB<DT>>().Arg<QB<DT>>().Arg<QB<DT>>()         \
          .Ret<QB<DT>>().Attr<int64_t>("norm").Attr<int64_t>("threads"));
DEFINE_PROJ(F32, ffi::F32)
DEFINE_PROJ(F64, ffi::F64)
