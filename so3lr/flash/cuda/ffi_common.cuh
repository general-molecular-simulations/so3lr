// Shared by the SO3LR-Flash CUDA libraries' FFI handlers: the buffer types, the device's SM
// count, RAII device switching, a kernel's dynamic shared-memory limit set once per device,
// canonical periodic wrapping, smooth switching, and a launch's status.
#pragma once
#include <atomic>
#include <cstdint>
#include <cuda_runtime.h>
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
using F32 = ffi::Buffer<ffi::F32>;
using F64 = ffi::Buffer<ffi::F64>;
using S32 = ffi::Buffer<ffi::S32>;
using RF32 = ffi::ResultBuffer<ffi::F32>;
using RS32 = ffi::ResultBuffer<ffi::S32>;

// a handler XLA may record into its command buffers (CUDA graphs): each launches on the
// stream it is given and reads nothing from the host at run time
#define SO3LR_FFI_HANDLER(fn, impl, binding) \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(fn, impl, binding, {xla::ffi::Traits::kCmdBufferCompatible})

// Canonical strict wrap into [0, L), checking < 0 before >= L so negative subnormals wrap to 0.0.
__device__ __forceinline__ double wrap_box(double x, double L) {
  double w = x - L * floor(x / L);
  if (w < 0.0) w += L;
  if (w >= L) w -= L;
  return w;
}

// Smooth C^inf logistic switching from 1 (x <= on) to 0 (x >= off) using a single expf.
// Outside [SWITCH_DEADBAND, 1 - SWITCH_DEADBAND], |1/(1-c) - 1/c| > 85.9 so f is 1 or 0
// to float32 precision and clamping avoids expf overflow (> 88.7) in float32.
constexpr float SWITCH_DEADBAND = 0.0115f;

__device__ __forceinline__ void switching_fn(float x, float on, float inv_span, float& f, float& df) {
  const float c = (x - on) * inv_span;
  if (c <= SWITCH_DEADBAND) { f = 1.f; df = 0.f; return; }
  if (c >= 1.f - SWITCH_DEADBAND) { f = 0.f; df = 0.f; return; }
  const float pp = 1.f - c;
  const float inv_pc = 1.f / (pp * c);
  const float inv_p = c * inv_pc;
  const float inv_c = pp * inv_pc;
  const float e = expf(inv_p - inv_c);
  const float fm = 1.f / (1.f + e);
  f = fm;
  df = -inv_span * fm * (e * fm) * fmaf(inv_p, inv_p, inv_c * inv_c);
}

// RAII CUDA device switcher: restores the caller's device on scope exit when switched.
struct DeviceGuard {
  int orig = -1;
  int target = 0;
  bool restore = false;
  cudaError_t err = cudaSuccess;

  explicit DeviceGuard(int dev) {
    const bool have_orig = (cudaGetDevice(&orig) == cudaSuccess);
    target = dev >= 0 ? dev : (have_orig ? orig : 0);
    if (dev >= 0 && (!have_orig || orig != dev)) {
      err = cudaSetDevice(dev);
      restore = (err == cudaSuccess && have_orig);
    }
  }
  ~DeviceGuard() {
    if (restore) cudaSetDevice(orig);
  }
  DeviceGuard(const DeviceGuard&) = delete;
  DeviceGuard& operator=(const DeviceGuard&) = delete;
};

static int num_sms() {
  static std::atomic<int> cached[64];
  int dev = 0, v = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) dev = 0;
  if (dev < 64 && (v = cached[dev].load(std::memory_order_relaxed)) > 0) return v;
  if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && v > 0) {
    if (dev < 64) cached[dev].store(v, std::memory_order_relaxed);
    return v;
  }
  return 1;
}

// the kernel's dynamic shared memory limit: the attribute is per device, set once on each
template <auto kernel>
static void set_max_smem(int bytes) {
  static std::atomic<uint64_t> mask{0};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return;
  const uint64_t bit = 1ULL << dev;
  if (mask.load(std::memory_order_relaxed) & bit) return;
  if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess)
    mask.fetch_or(bit, std::memory_order_relaxed);
}

static ffi::Error launch_status() {
  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) return ffi::Error(ffi::ErrorCode::kInternal, cudaGetErrorString(err));
  return ffi::Error::Success();
}
