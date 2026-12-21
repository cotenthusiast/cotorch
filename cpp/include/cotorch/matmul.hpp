#pragma once

#include <cstdint>

namespace cotorch {
using index_t = std::int64_t;
} // namespace cotorch

namespace cotorch::kernels {

// ---------- kernel registry ----------

// Generated from kernels.def: one enumerator per registered kernel.
enum class Kernel {
#define COTORCH_KERNEL(name, function) name,
#include "cotorch/kernels.def"
#undef COTORCH_KERNEL
};

// Tuning knobs shared by every kernel. Kernels ignore fields they don't use.
struct KernelOptions {
  index_t block_size = 64;
};

// Every kernel has this signature. a, b and x must be contiguous, row-major
// and already offset to their first element; x must be zero-filled.
using KernelFn = void (*)(const float *a, const float *b, float *x, index_t M,
                          index_t K, index_t N, const KernelOptions &opts);

namespace internal {

// Look up a kernel once, then call it many times (e.g. once per batch).
KernelFn resolve(Kernel kernel);

// Convenience for a single call: resolve + call.
void dispatch(Kernel kernel, const float *a, const float *b, float *x,
              index_t M, index_t K, index_t N, const KernelOptions &opts);

} // namespace internal

} // namespace cotorch::kernels
