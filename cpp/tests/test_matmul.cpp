#include "cotorch/matmul.hpp"

#include <cmath>
#include <cinttypes>
#include <iterator>
#include <cstdio>
#include <stdexcept>
#include <vector>

using cotorch::index_t;
using cotorch::kernels::Kernel;
using cotorch::kernels::internal::dispatch;

struct KernelCase {
  Kernel kernel;
  const char *name;
};

static constexpr KernelCase kernels[] = {
#define COTORCH_KERNEL(name, function) {Kernel::name, #name},
#include "cotorch/kernels.def"
#undef COTORCH_KERNEL
};

static bool test_product(const std::vector<float> &a,
                         const std::vector<float> &b, index_t M, index_t K,
                         index_t N) {
  // Compute each reference dot product independently in double precision.
  std::vector<double> expected(M * N);
  for (index_t i = 0; i < M; i++) {
    for (index_t j = 0; j < N; j++) {
      for (index_t k = 0; k < K; k++) {
        expected[i * N + j] += static_cast<double>(a[i * K + k]) * b[k * N + j];
      }
    }
  }

  for (const auto &[kernel, name] : kernels) {
    std::vector<float> actual(M * N, 0.0f);
    dispatch(kernel, a.data(), b.data(), actual.data(), M, K, N,
             {.block_size = 4});
    for (index_t i = 0; i < std::ssize(actual); i++) {
      if (!std::isfinite(actual[i]) ||
          std::fabs(actual[i] - expected[i]) >
              1e-6 + 1e-5 * std::fabs(expected[i])) {
        std::fprintf(stderr,
                     "%s (%" PRId64 "x%" PRId64 " * %" PRId64 "x%" PRId64
                     ") element %" PRId64 ": got %g, expected %g\n",
                     name, M, K, K, N, i, actual[i], expected[i]);
        return false;
      }
    }
  }
  return true;
}

static bool test_partial_blocks() {
  // Each axis spans a full block of four and a different remainder.
  std::vector<float> a(5 * 6), b(6 * 7);
  for (index_t i = 0; i < std::ssize(a); i++)
    a[i] = static_cast<float>(i % 11) - 5.0f;
  for (index_t i = 0; i < std::ssize(b); i++)
    b[i] = static_cast<float>(i % 13) - 6.0f;
  return test_product(a, b, 5, 6, 7);
}

static bool rejects_options(Kernel kernel, index_t block_size) {
  float a = 1, b = 1, x = 0;
  try {
    dispatch(kernel, &a, &b, &x, 1, 1, 1, {.block_size = block_size});
  } catch (const std::invalid_argument &) {
    return true;
  }
  std::fprintf(stderr,
               "Expected invalid_argument for kernel %d, block size %" PRId64
               "\n",
               static_cast<int>(kernel), block_size);
  return false;
}

int main() {
  const std::vector<float> m = {1.5f, -2, 3, 4.25f};
  const std::vector<float> identity = {1, 0, 0, 1};
  const bool passed =
      test_product({1, 2, 3, 4, 5, 6}, {7, 8, 9, 10, 11, 12}, 2, 3, 2) &&
      test_product(m, identity, 2, 2, 2) &&
      test_product(identity, m, 2, 2, 2) &&
      test_product(m, {0, 0, 0, 0}, 2, 2, 2) &&
      test_product({0.1f, 0.2f}, {0.3f, 0.4f}, 1, 2, 1) &&
      test_product({1, 2, 3}, {4, 5}, 3, 1, 2) && test_partial_blocks() &&
      rejects_options(Kernel::Blocked, 0) &&
      rejects_options(Kernel::Blocked, -1) &&
      rejects_options(static_cast<Kernel>(-1), 4);
  return passed ? 0 : 1;
}
