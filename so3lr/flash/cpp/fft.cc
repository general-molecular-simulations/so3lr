// The PME meshes' 3-D real FFTs for the CPU engine, multi-threaded and vectorized (XLA's CPU
// FFT and a host callback both run on one thread inside a jitted program): fft.h's transforms
// as FFI calls.
#include "fft.h"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

template <ffi::DataType RT, ffi::DataType CT>
static ffi::Error RfftImpl(ffi::Buffer<RT> x, ffi::ResultBuffer<CT> X, int64_t threads) {
  const auto d = x.dimensions();
  rfft3(x.typed_data(), X->typed_data(), (int)d[0], (int)d[1], (int)d[2],
        threads > 0 ? (int)threads : omp_get_max_threads());
  return ffi::Error::Success();
}

template <ffi::DataType RT, ffi::DataType CT>
static ffi::Error IrfftImpl(ffi::Buffer<CT> X, ffi::ResultBuffer<RT> x, int64_t threads) {
  const auto d = x->dimensions();
  irfft3(X.typed_data(), x->typed_data(), (int)d[0], (int)d[1], (int)d[2],
         threads > 0 ? (int)threads : omp_get_max_threads());
  return ffi::Error::Success();
}

#define DEFINE_FFT(SFX, RT, CT)                                                                        \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(Rfft3##SFX, (RfftImpl<RT, CT>),                                        \
      ffi::Ffi::Bind().Arg<ffi::Buffer<RT>>().Ret<ffi::Buffer<CT>>().Attr<int64_t>("threads"));        \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(Irfft3##SFX, (IrfftImpl<RT, CT>),                                      \
      ffi::Ffi::Bind().Arg<ffi::Buffer<CT>>().Ret<ffi::Buffer<RT>>().Attr<int64_t>("threads"));
DEFINE_FFT(F32, ffi::F32, ffi::C64)
DEFINE_FFT(F64, ffi::F64, ffi::C128)
