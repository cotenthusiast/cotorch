#pragma once

#include "cotorch/matmul.hpp"
#include <iostream>
#include <memory>
#include <ostream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>
namespace cotorch {

using kernels::Kernel;
using kernels::KernelOptions;

enum class Op {
  None,
  // elementwise
  Add,
  Sub,
  Mul,
  Div,
  // unary
  Neg,
  Exp,
  Log,
  Sqrt,
  Abs,
  Relu,
  // reductions
  Sum,
  SumDim,
  Max,
  MaxDim,
  // linear algebra
  MatMul,
  // views and layout
  Transpose,
  Permute,
  Unsqueeze,
  Squeeze,
  Narrow,
  View,
  Expand,
  Contiguous,
};

struct AutogradInfo;
class Tensor {
public:
  // ---------- construction ----------
  Tensor(std::vector<index_t> dims);

  // ---------- factories ----------
  static Tensor zeros(std::vector<index_t> shape);
  static Tensor ones(std::vector<index_t> shape);
  static Tensor full(std::vector<index_t> shape, float value);
  static Tensor arange(index_t n);
  static Tensor from_data(std::vector<float> values,
                          std::vector<index_t> shape);

  // ---------- random factories ----------
  static void manual_seed(unsigned int seed);
  static Tensor rand(std::vector<index_t> shape, float low = 0.0f,
                     float high = 1.0f);
  static Tensor randn(std::vector<index_t> shape, float mean = 0.0f,
                      float stddev = 1.0f);

  // ---------- views ----------
  Tensor transpose(index_t dim1 = -1, index_t dim2 = -2) const;
  Tensor unsqueeze(index_t dim) const;
  Tensor squeeze(index_t dim) const;
  Tensor squeeze() const; // removes all size-1 dims
  Tensor narrow(index_t dim, index_t start, index_t length) const;
  Tensor select(index_t dim, index_t index) const;
  Tensor permute(std::vector<index_t> dims) const;
  Tensor view(std::vector<index_t> new_shape)
      const; // contiguous only, throws otherwise
  Tensor reshape(std::vector<index_t> new_shape)
      const; // copies via contiguous() if needed
  Tensor flatten() const;
  Tensor expand(std::vector<index_t> new_shape)
      const; // size-1 dims broadcast via stride 0

  // ---------- layout ----------
  Tensor contiguous() const;
  bool is_contiguous() const;
  float *data() { return numel() == 0 ? nullptr : memory_->data() + offset_; }

  // ---------- size ----------
  index_t numel() const;
  static index_t numel(std::vector<index_t> dims);

  // ---------- element access ----------
  float operator()(std::vector<index_t> idx) const; // read
  float &operator()(std::vector<index_t> idx);      // write
  Tensor &fill(float value);
  Tensor &operator-=(const Tensor &other);
  float item() const; // value of a single-element tensor, throws otherwise

  // --------- elementwise (broadcasting) ---------
  Tensor add(const Tensor &other) const;
  Tensor sub(const Tensor &other) const;
  Tensor mul(const Tensor &other) const;
  Tensor div(const Tensor &other) const;

  Tensor add(float value) const;
  Tensor sub(float value) const;
  Tensor mul(float value) const;
  Tensor div(float value) const;

  Tensor operator+(const Tensor &other) const;
  Tensor operator-(const Tensor &other) const;
  Tensor operator*(const Tensor &other) const; // elementwise, not matmul
  Tensor operator/(const Tensor &other) const;

  Tensor operator+(float value) const;
  Tensor operator-(float value) const;
  Tensor operator*(float value) const;
  Tensor operator/(float value) const;

  Tensor operator-() const; // negation

  // --------- unary ---------
  Tensor neg() const;
  Tensor exp() const;
  Tensor log() const;
  Tensor sqrt() const;
  Tensor abs() const;
  Tensor relu() const;

  // --------- reductions ---------
  Tensor sum() const; // all elements, returns a 0-D tensor
  Tensor sum(index_t dim, bool keepdim = false) const;
  Tensor mean() const;
  Tensor mean(index_t dim, bool keepdim = false) const;
  Tensor max() const;
  Tensor max(index_t dim, bool keepdim = false) const;
  Tensor argmax() const;
  Tensor argmax(index_t dim, bool keepdim = false) const; // for accuracy later

  // --------- linear algebra ---------
  Tensor matmul(const Tensor &other) const;
  // Same as matmul, but also returns per-phase timings in milliseconds.
  std::tuple<Tensor, std::unordered_map<std::string, double>>
  benchmark_matmul(const Tensor &other, Kernel kernel,
                   const KernelOptions &opts = {}) const;

  // ---------- getters ----------
  std::vector<index_t> shape() const;
  std::vector<index_t> stride() const;
  index_t offset() const;
  index_t ndim() const;

  // ---------- display ----------
  friend std::ostream &operator<<(std::ostream &os, const Tensor &t);
  void print() const;

  // ---------- autograd ----------
  Tensor grad() const;
  bool requires_grad() const;
  void set_requires_grad(bool flag);
  void zero_grad();
  void backward();
  Tensor detach() const;

private:
  // ---------- data ----------
  std::shared_ptr<std::vector<float>> memory_;
  std::shared_ptr<AutogradInfo> autograd_;
  std::vector<index_t> shape_;
  std::vector<index_t> stride_;
  index_t offset_;

  // ---------- view constructor ----------
  Tensor(std::shared_ptr<std::vector<float>> memory, std::vector<index_t> shape,
         std::vector<index_t> stride, index_t offset = 0);

  // ---------- helpers ----------
  std::vector<index_t> ideal_strides() const;
  static std::vector<index_t> ideal_strides(std::vector<index_t> dims);
  std::vector<index_t> unravel(index_t pos) const;
  static std::vector<index_t> unravel(index_t pos,
                                      const std::vector<index_t> &dims);
  index_t flat_index(std::vector<index_t> idx) const;
  index_t normalize_dim(index_t dim, index_t range) const;
  void print_recursive(std::ostream &os, std::vector<index_t> &idx) const;
  void check_index(const std::vector<index_t> &idx) const;

  // --------- op helpers ---------
  static std::vector<index_t> broadcast_shape(const std::vector<index_t> &a,
                                              const std::vector<index_t> &b);
  Tensor binary_op(const Tensor &other, float (*op)(float, float)) const;
  Tensor unary_op(float (*op)(float)) const;

  // --------- matmul helpers -----

  // one place to change when your benchmarks pick a winner
  static constexpr cotorch::Kernel kDefaultKernel = cotorch::Kernel::IKJ;

  static void validate_matmul(const Tensor &a, const Tensor &b);
  static std::tuple<Tensor, Tensor, Tensor> prepare_matmul(const Tensor &a,
                                                           const Tensor &b);
  static void batch_loop(const Tensor &a, const Tensor &b, Tensor &x,
                         Kernel kernel = kDefaultKernel,
                         const KernelOptions &opts = {});

  // ---------- autograd helpers ----------
  void topo(std::vector<Tensor> &path,
            std::unordered_set<AutogradInfo *> &seen);
  void propagate();
  static void record(Tensor result, std::vector<Tensor> parents, Op op,
                     std::vector<index_t> args = {});
  static void accumulate(Tensor &parent, const Tensor &grad);
};

Tensor operator+(float value, const Tensor &t);
Tensor operator-(float value, const Tensor &t);
Tensor operator*(float value, const Tensor &t);
Tensor operator/(float value, const Tensor &t);

struct AutogradInfo {
  std::shared_ptr<Tensor> grad;
  std::vector<Tensor> parents;
  Op op = Op::None;
  bool requires_grad = false;
  std::vector<index_t> args;
  bool used = false;
};

struct NoGrad {
  NoGrad();
  ~NoGrad();
  bool previous_state;
};

} // namespace cotorch
