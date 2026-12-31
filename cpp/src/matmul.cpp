#ifdef COTORCH_USE_OPENBLAS
#include <cblas.h>
#endif

#include "cotorch/matmul.hpp"

#include <algorithm>
#include <stdexcept>

namespace cotorch::kernels {

// Helpers and kernels are private to this file.
namespace {

// ---------- kernels ----------

// Contract for all kernels: a, b and x are contiguous, row-major and already
// offset to their first element. a is M x K, b is K x N, x is M x N and
// zero-filled.

#ifdef COTORCH_USE_OPENBLAS
void openBLAS(const float *a, const float *b, float *x, index_t M, index_t K,
              index_t N, const KernelOptions &opts) {
  (void)opts;
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, 1, a, K, b, N,
              0, x, N);
}
#endif

void naive(const float *a, const float *b, float *x, index_t M, index_t K,
           index_t N, const KernelOptions &opts) {
  (void)opts;
  for (index_t i = 0; i < M; i++) {
    for (index_t j = 0; j < N; j++) {
      float sum = 0.0f;
      for (index_t k = 0; k < K; k++) {
        sum += a[i * K + k] * b[k * N + j];
      }
      x[i * N + j] += sum;
    }
  }
}

void ikj(const float *a, const float *b, float *x, index_t M, index_t K,
         index_t N, const KernelOptions &opts) {
  (void)opts;
  for (index_t i = 0; i < M; i++) {
    for (index_t k = 0; k < K; k++) {
      const float a_ik = a[i * K + k];
      for (index_t j = 0; j < N; j++) {
        x[i * N + j] += a_ik * b[k * N + j];
      }
    }
  }
}

void tiling_kernel(const float *a, const float *b, float *x, index_t K,
                   index_t N, index_t i_end, index_t k_end, index_t j_end,
                   index_t ii, index_t kk, index_t jj) {
  for (index_t i = ii; i < i_end; i++) {
    for (index_t k = kk; k < k_end; k++) {
      const float a_ik = a[i * K + k];
      for (index_t j = jj; j < j_end; j++) {
        x[i * N + j] += a_ik * b[k * N + j];
      }
    }
  }
}

void cache_blocking(const float *a, const float *b, float *x, index_t M,
                    index_t K, index_t N, const KernelOptions &opts) {
  const index_t bs = opts.block_size;
  if (bs <= 0) {
    throw std::invalid_argument("Block size must be positive");
  }
  if (M == 0 || K == 0 || N == 0) {
    return;
  }
  for (index_t ii = 0; ii < M; ii += bs) {
    const index_t i_end = std::min(M, ii + bs);
    for (index_t kk = 0; kk < K; kk += bs) {
      const index_t k_end = std::min(K, kk + bs);
      for (index_t jj = 0; jj < N; jj += bs) {
        const index_t j_end = std::min(N, jj + bs);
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
              index_t M, index_t K, index_t N, const KernelOptions &opts) {
  resolve(kernel)(a, b, x, M, K, N, opts);
}

} // namespace internal

} // namespace cotorch::kernels
