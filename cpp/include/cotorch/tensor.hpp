#pragma once

#include "cotorch/matmul.hpp"
#include <iostream>
#include <memory>
#include <ostream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>
namespace cotorch {

using kernels::Kernel;
using kernels::KernelOptions;

class Tensor {
public:
  // ---------- construction ----------
  Tensor(std::vector<int> dims);

  // ---------- factories ----------
  static Tensor zeros(std::vector<int> shape);
  static Tensor ones(std::vector<int> shape);
  static Tensor full(std::vector<int> shape, float value);
  static Tensor arange(int n);
  static Tensor from_data(std::vector<float> values, std::vector<int> shape);

  // ---------- random factories ----------
  static void manual_seed(unsigned int seed);
  static Tensor rand(std::vector<int> shape, float low = 0.0f,
                     float high = 1.0f);
  static Tensor randn(std::vector<int> shape, float mean = 0.0f,
                      float stddev = 1.0f);

  // ---------- views ----------
  Tensor transpose(int dim1 = -1, int dim2 = -2) const;
  Tensor unsqueeze(int dim) const;
  Tensor squeeze(int dim) const;
  Tensor squeeze() const; // removes all size-1 dims
  Tensor narrow(int dim, int start, int length) const;
  Tensor select(int dim, int index) const;
  Tensor permute(std::vector<int> dims) const;
  Tensor
  view(std::vector<int> new_shape) const; // contiguous only, throws otherwise
  Tensor reshape(
      std::vector<int> new_shape) const; // copies via contiguous() if needed
  Tensor flatten() const;
  Tensor expand(
      std::vector<int> new_shape) const; // size-1 dims broadcast via stride 0

  // ---------- layout ----------
  Tensor contiguous() const;
  bool is_contiguous() const;

  // ---------- size ----------
  int numel() const;
  static int numel(std::vector<int> dims);

  // ---------- element access ----------
  float operator()(std::vector<int> idx) const; // read
  float &operator()(std::vector<int> idx);      // write
  Tensor &fill(float value);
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
  Tensor sum(int dim, bool keepdim = false) const;
  Tensor mean() const;
  Tensor mean(int dim, bool keepdim = false) const;
  Tensor max() const;
  Tensor max(int dim, bool keepdim = false) const;
  Tensor argmax(int dim, bool keepdim = false) const; // for accuracy later

  // --------- linear algebra ---------
  Tensor matmul(const Tensor &other) const;
  // Same as matmul, but also returns per-phase timings in milliseconds.
  std::tuple<Tensor, std::unordered_map<std::string, double>>
  benchmark_matmul(const Tensor &other, Kernel kernel,
                   const KernelOptions &opts = {}) const;

  // ---------- getters ----------
  std::vector<int> shape() const;
  std::vector<int> stride() const;
  int offset() const;
  int ndim() const;

  // ---------- display ----------
  friend std::ostream &operator<<(std::ostream &os, const Tensor &t);
  void print() const;

private:
  // ---------- data ----------
  std::shared_ptr<std::vector<float>> memory_;
  std::vector<int> shape_;
  std::vector<int> stride_;
  int offset_;

  // ---------- view constructor ----------
  Tensor(std::shared_ptr<std::vector<float>> memory, std::vector<int> shape,
         std::vector<int> stride, int offset = 0);

  // ---------- helpers ----------
  std::vector<int> ideal_strides() const;
  static std::vector<int> ideal_strides(std::vector<int> dims);
  std::vector<int> unravel(int pos) const;
  static std::vector<int> unravel(int pos, const std::vector<int> &dims);
  int flat_index(std::vector<int> idx) const;
  int normalize_dim(int dim, int range) const;
  void print_recursive(std::ostream &os, std::vector<int> &idx) const;
  void check_index(const std::vector<int> &idx) const;

  // --------- op helpers ---------
  static std::vector<int> broadcast_shape(const std::vector<int> &a,
                                          const std::vector<int> &b);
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
};

Tensor operator+(float value, const Tensor &t);
Tensor operator-(float value, const Tensor &t);
Tensor operator*(float value, const Tensor &t);
Tensor operator/(float value, const Tensor &t);

} // namespace cotorch
