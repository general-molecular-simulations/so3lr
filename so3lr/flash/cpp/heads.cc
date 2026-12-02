// The per-atom heads of so3lr-tauri-s/m/l (engine._heads: the energy, charge, alpha- and
// C6-ratio MLPs) with the charge equilibration (engine._equilibrated) and the long range's
// per-atom inputs, forward and backward, for the CPU engine: one kernel each way where XLA ran
// ~30 small ops. Atoms in blocks of HB, OpenMP over blocks; the four hidden layers as one dense
// layer [F, H] (H = HE + HQ + HA + HC, zero-padded to whole vectors; dense.h's panels):
//   s = silu(x W1 + b1);  e = (s_E . w_E) scale_z + offset_z
//   q_raw = (s_Q . w_Q + b_Q) + emb_Q(z);  a0 = |(s_A . w_A + b_A) + emb_A(z)|;  c6 likewise
//   q = q_raw + (Q - sum q_raw) / n;  alpha = alpha_z a0;  C6 = C6_z c6;  w = sqrt(max(C6, 0))
// The forward gives sum e as (hi, lo) in T (summed in double, the atoms' values rounded to T
// first, as XLA's sum in float64 of float32 values: hi + lo is that sum to ~1e-14), q, alpha, C6
// and w (rows 0: not wanted). The backward takes dE (either entry), dq (one array, or two that
// add: the long range's and PME's), dalpha, dC6 and dw (rows 0: none), computes the hidden layer
// again and gives dx. The block sums run in a fixed order: the same result on any number of
// threads.
// tab [T x 8] per element: scale, offset, emb_Q, emb_A, emb_C, alpha_z, C6_z, 0; cst: b_Q, b_A,
// b_C, Q.
#include "omp_shim.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "dense.h"
#include "pin.h"
#include "headsblk.h"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

// the per-block bodies (and Heads, HF, HB): headsblk.h, shared with post.cc's folded kernels

template <typename T>
static void heads_forward(const Heads<T>& p, T* e2, T* q, T* al, T* c6o, T* w) {
  const int nblk = (p.n + HB - 1) / HB;
  std::vector<double> es(nblk), qs(nblk);
  const cpupin::Plan& pins = cpupin::plan(p.threads);
  cpupin::Steal st(p.n, HB, p.threads);    // (pin.h: the split, then stealing)
#pragma omp parallel num_threads(p.threads)
  {
    cpupin::pin(pins);
    T* xb = cpupin::scratch<T, struct HeadsXb>((size_t)HB * HF);
    T* pre = cpupin::scratch<T, struct HeadsPre>((size_t)HB * p.HP);
    st.claim([&](int blk) {
      const int i0 = blk * HB, nb = p.n - i0 < HB ? p.n - i0 : HB;
      heads_fwd_block(p, i0, nb, xb, pre, q, al, c6o, w, es[blk], qs[blk]);
    });
  }
  heads_fwd_finish(p, es, qs, q, e2);
}

template <typename T>
static void heads_backward(const Heads<T>& p, T ge, const T* gq1, const T* gq2, const T* gal, const T* gc6,
                           const T* gw, T* gx) {
  const T gmean = heads_gmean(p, gq1, gq2);
  const cpupin::Plan& pins = cpupin::plan(p.threads);
  cpupin::Steal st(p.n, HB, p.threads);    // (pin.h: the split, then stealing)
#pragma omp parallel num_threads(p.threads)
  {
    cpupin::pin(pins);
    T* xb = cpupin::scratch<T, struct HeadsXb>((size_t)HB * HF);
    T* pre = cpupin::scratch<T, struct HeadsPre>((size_t)HB * p.HP);
    T* out = cpupin::scratch<T, struct HeadsOut>((size_t)HB * HF);
    st.claim([&](int blk) {
      const int i0 = blk * HB, nb = p.n - i0 < HB ? p.n - i0 : HB;
      cpupin::prefetchw_span(gx + (size_t)i0 * HF, sizeof(T) * nb * HF);    // the outputs' lines (pin.h)
      heads_bwd_block(p, i0, nb, ge, gq1, gq2, gal, gc6, gw, gmean, xb, pre, out);
      std::memcpy(gx + (size_t)i0 * HF, out, sizeof(T) * nb * HF);
    });
  }
}

template <ffi::DataType DT>
using HB_ = ffi::Buffer<DT>;
template <ffi::DataType DT>
using HRB = ffi::ResultBuffer<DT>;

template <typename T>
static ffi::Error heads_params(Heads<T>& p, size_t xn, size_t w1, size_t w1t, int64_t he, int64_t hq, int64_t ha,
                               int64_t hc, int64_t threads) {
  p.n = (int)(xn / HF);
  p.he = (int)he; p.hq = (int)hq; p.ha = (int)ha;
  p.H = (int)(he + hq + ha + hc);
  p.HP = (p.H + W8<T> - 1) / W8<T> * W8<T>;
  p.threads = threads > 0 ? (int)threads : omp_get_max_threads();
  if (w1 != (size_t)HF * p.HP || (w1t != 0 && w1t != (size_t)p.HP * HF))
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "heads: the weights are not packed for this build");
  return ffi::Error::Success();
}

template <ffi::DataType DT>
static ffi::Error HeadsFwdImpl(HB_<DT> x, ffi::Buffer<ffi::S32> elem, HB_<DT> W1, HB_<DT> b1, HB_<DT> w2, HB_<DT> tab,
                               HB_<DT> cst, HRB<DT> e2, HRB<DT> q, HRB<DT> al, HRB<DT> c6, HRB<DT> w, HRB<DT> keep,
                               int64_t he, int64_t hq, int64_t ha, int64_t hc, int64_t threads) {
  using T = ffi::NativeType<DT>;
  Heads<T> p{x.typed_data(), W1.typed_data(), b1.typed_data(), w2.typed_data(), tab.typed_data(), cst.typed_data(),
             nullptr, elem.typed_data()};
  ffi::Error err = heads_params(p, x.element_count(), W1.element_count(), 0, he, hq, ha, hc, threads);
  if (!err.success()) return err;
  if (keep->element_count() == (size_t)p.n * p.HP) p.keep = keep->typed_data();
  heads_forward(p, e2->typed_data(), q->typed_data(), al->typed_data(), c6->typed_data(),
                w->element_count() == (size_t)p.n ? w->typed_data() : nullptr);
  return ffi::Error::Success();
}

template <ffi::DataType DT>
static ffi::Error HeadsBwdImpl(HB_<DT> x, ffi::Buffer<ffi::S32> elem, HB_<DT> W1, HB_<DT> b1, HB_<DT> w2, HB_<DT> tab,
                               HB_<DT> cst, HB_<DT> W1t, HB_<DT> kept, HB_<DT> ge, HB_<DT> gq1, HB_<DT> gq2,
                               HB_<DT> gal, HB_<DT> gc6, HB_<DT> gw, HRB<DT> gx, int64_t he, int64_t hq, int64_t ha,
                               int64_t hc, int64_t threads) {
  using T = ffi::NativeType<DT>;
  Heads<T> p{x.typed_data(), W1.typed_data(), b1.typed_data(), w2.typed_data(), tab.typed_data(), cst.typed_data(),
             W1t.typed_data(), elem.typed_data()};
  ffi::Error err = heads_params(p, x.element_count(), W1.element_count(), W1t.element_count(), he, hq, ha, hc,
                                threads);
  if (!err.success()) return err;
  if (kept.element_count() == (size_t)p.n * p.HP) p.kept = kept.typed_data();
  heads_backward(p, ge.typed_data()[0], gq1.typed_data(),
                 gq2.element_count() == (size_t)p.n ? gq2.typed_data() : nullptr, gal.typed_data(),
                 gc6.typed_data(), gw.element_count() == (size_t)p.n ? gw.typed_data() : nullptr,
                 gx->typed_data());
  return ffi::Error::Success();
}

#define HA_(DT) .Arg<HB_<DT>>()
#define HEADS_ATTRS .Attr<int64_t>("he").Attr<int64_t>("hq").Attr<int64_t>("ha").Attr<int64_t>("hc") \
                    .Attr<int64_t>("threads")
#define DEFINE_HEADS(SFX, DT)                                                                          \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(HeadsFwd##SFX, HeadsFwdImpl<DT>,                                       \
      ffi::Ffi::Bind() HA_(DT).Arg<ffi::Buffer<ffi::S32>>() HA_(DT) HA_(DT) HA_(DT) HA_(DT) HA_(DT)    \
          .Ret<HB_<DT>>().Ret<HB_<DT>>().Ret<HB_<DT>>().Ret<HB_<DT>>().Ret<HB_<DT>>().Ret<HB_<DT>>()   \
          HEADS_ATTRS);                                                                                \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(HeadsBwd##SFX, HeadsBwdImpl<DT>,                                       \
      ffi::Ffi::Bind() HA_(DT).Arg<ffi::Buffer<ffi::S32>>() HA_(DT) HA_(DT) HA_(DT) HA_(DT) HA_(DT)    \
          HA_(DT) HA_(DT) HA_(DT) HA_(DT) HA_(DT) HA_(DT) HA_(DT) HA_(DT) .Ret<HB_<DT>>() HEADS_ATTRS);
DEFINE_HEADS(F32, ffi::F32)
DEFINE_HEADS(F64, ffi::F64)
