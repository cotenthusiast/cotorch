#include "cotorch/matmul.hpp"
#include "cotorch/tensor.hpp"
#include <chrono>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace cotorch {

// ---------- linear algebra ----------

Tensor Tensor::matmul(const Tensor &b) const {
  validate_matmul((*this), b);
  auto [p, q, x] = prepare_matmul(*this, b);
  batch_loop(p, q, x);

  record(x, {*this, b}, Op::MatMul);

  return x;
}

std::tuple<Tensor, std::unordered_map<std::string, double>>
Tensor::benchmark_matmul(const Tensor &other, Kernel kernel,
                         const KernelOptions &opts) const {
  using clock = std::chrono::steady_clock;
  using ms = std::chrono::duration<double, std::milli>;

  std::unordered_map<std::string, double> times;

  validate_matmul(*this, other);

  auto start = clock::now();
  auto [p, q, x] = prepare_matmul(*this, other);
  auto end = clock::now();
  times["prepare"] = ms(end - start).count();

  start = clock::now();
  batch_loop(p, q, x, kernel, opts);
  end = clock::now();
  times["kernel"] = ms(end - start).count();

  return {x, times};
}

// --------- matmul helpers -----

void Tensor::validate_matmul(const Tensor &a, const Tensor &b) {
  if (a.ndim() < 2 || b.ndim() < 2) {
    throw std::invalid_argument(
        "matmul: both tensors need at least 2 dimensions (got " +
        std::to_string(a.ndim()) + "D and " + std::to_string(b.ndim()) + "D)");
  }
  const index_t a_inner = a.shape()[a.ndim() - 1];
  const index_t b_inner = b.shape()[b.ndim() - 2];
  if (a_inner != b_inner) {
    throw std::invalid_argument(
        "matmul: inner dimensions don't match (a's last dim is " +
        std::to_string(a_inner) + ", b's second-to-last is " +
        std::to_string(b_inner) + ")");
  }
}

std::tuple<Tensor, Tensor, Tensor> Tensor::prepare_matmul(const Tensor &a,
                                                          const Tensor &b) {
  Tensor p = a.contiguous();
  Tensor q = b.contiguous();

  std::vector<index_t> a_shape = a.shape();
  std::vector<index_t> b_shape = b.shape();

  std::vector<index_t> a_batch(a_shape.begin(), a_shape.end() - 2);
  std::vector<index_t> b_batch(b_shape.begin(), b_shape.end() - 2);

  std::vector<index_t> common_batch = broadcast_shape(a_batch, b_batch);

  std::vector<index_t> a_target = common_batch;
  std::vector<index_t> b_target = common_batch;

  a_target.push_back(a.shape()[a.ndim() - 2]);
  a_target.push_back(a.shape()[a.ndim() - 1]);

  b_target.push_back(b.shape()[b.ndim() - 2]);
  b_target.push_back(b.shape()[b.ndim() - 1]);

  p = p.expand(a_target);
  q = q.expand(b_target);

  std::vector<index_t> x_shape = common_batch;

  x_shape.push_back(a.shape()[a.ndim() - 2]);
  x_shape.push_back(b.shape()[b.ndim() - 1]);

  cotorch::Tensor x = zeros(x_shape);

  return std::tuple(p, q, x);
}

void Tensor::batch_loop(const Tensor &a, const Tensor &b, Tensor &x,
                        Kernel kernel, const KernelOptions &opts) {
  kernels::KernelFn fn = kernels::internal::resolve(kernel);

  std::vector<index_t> tmp = a.shape();
  std::vector<index_t> batch(tmp.begin(), tmp.end() - 2);

  std::vector<index_t> a_strides = a.stride();
  std::vector<index_t> b_strides = b.stride();

  float *a_base = a.memory_->data() + a.offset_;
  float *b_base = b.memory_->data() + b.offset_;
  float *x_base = x.memory_->data();

  index_t M = a.shape()[a.ndim() - 2];
  index_t N = b.shape()[b.ndim() - 1];
  index_t K = a.shape()[a.ndim() - 1];
  index_t batch_ndim = static_cast<index_t>(batch.size());

  index_t num_batches = a.numel(batch);
  for (index_t i = 0; i < num_batches; i++) {
    std::vector<index_t> idx = unravel(i, batch);
    index_t a_off = 0, b_off = 0;
    for (index_t d = 0; d < batch_ndim; d++) {
      a_off += idx[d] * a_strides[d];
      b_off += idx[d] * b_strides[d];
    }

    fn(a_base + a_off, b_base + b_off, x_base + i * M * N, M, K, N, opts);
  }
}

} // namespace cotorch
