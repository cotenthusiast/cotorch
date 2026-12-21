#include "cotorch/matmul.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace cotorch::kernels {

// Helpers and kernels are private to this file.
namespace {

// ---------- kernels ----------

// Contract for all kernels: a, b and x are contiguous, row-major and already
// offset to their first element. a is M x K, b is K x N, x is M x N and
// zero-filled.

void naive(const float *a, const float *b, float *x, std::size_t M,
           std::size_t K, std::size_t N, const KernelOptions &opts) {
  (void)opts;
  for (std::size_t i = 0; i < M; i++) {
    for (std::size_t j = 0; j < N; j++) {
      float sum = 0.0f;
      for (std::size_t k = 0; k < K; k++) {
        sum += a[i * K + k] * b[k * N + j];
      }
      x[i * N + j] += sum;
    }
  }
}

void ikj(const float *a, const float *b, float *x, std::size_t M, std::size_t K,
         std::size_t N, const KernelOptions &opts) {
  (void)opts;
  for (std::size_t i = 0; i < M; i++) {
    for (std::size_t k = 0; k < K; k++) {
      const float a_ik = a[i * K + k];
      for (std::size_t j = 0; j < N; j++) {
        x[i * N + j] += a_ik * b[k * N + j];
      }
    }
  }
}

void tiling_kernel(const float *a, const float *b, float *x, std::size_t K,
                   std::size_t N, std::size_t i_end, std::size_t k_end,
                   std::size_t j_end, std::size_t ii, std::size_t kk,
                   std::size_t jj) {
  for (std::size_t i = ii; i < i_end; i++) {
    for (std::size_t k = kk; k < k_end; k++) {
      const float a_ik = a[i * K + k];
      for (std::size_t j = jj; j < j_end; j++) {
        x[i * N + j] += a_ik * b[k * N + j];
      }
    }
  }
}

void cache_blocking(const float *a, const float *b, float *x, std::size_t M,
                    std::size_t K, std::size_t N, const KernelOptions &opts) {
  const std::size_t bs = opts.block_size;
  if (bs == 0) {
    throw std::invalid_argument("Block size must be positive");
  }
  for (std::size_t ii = 0; ii < M; ii += bs) {
    const std::size_t i_end = std::min(M, ii + bs);
    for (std::size_t kk = 0; kk < K; kk += bs) {
      const std::size_t k_end = std::min(K, kk + bs);
      for (std::size_t jj = 0; jj < N; jj += bs) {
        const std::size_t j_end = std::min(N, jj + bs);
        tiling_kernel(a, b, x, K, N, i_end, k_end, j_end, ii, kk, jj);
      }
    }
  }
}

} // namespace

// ---------- kernel lookup ----------

namespace internal {

KernelFn resolve(Kernel kernel) {
  // One case per line of kernels.def.
  switch (kernel) {
#define COTORCH_KERNEL(name, function)                                         \
  case Kernel::name:                                                           \
    return &function;
#include "cotorch/kernels.def"
#undef COTORCH_KERNEL
  default:
    throw std::invalid_argument("Unknown Kernel");
  }
}

void dispatch(Kernel kernel, const float *a, const float *b, float *x,
              std::size_t M, std::size_t K, std::size_t N,
              const KernelOptions &opts) {
  resolve(kernel)(a, b, x, M, K, N, opts);
}

} // namespace internal

} // namespace cotorch::kernels
