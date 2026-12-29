#include "cotorch/tensor.hpp"
#include "tensor_internal.hpp"
#include <cstddef>
#include <iostream>
#include <limits>
#include <memory>
#include <ostream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cotorch {

index_t checked_product(index_t a, index_t b) {
  if (b != 0 && a > std::numeric_limits<index_t>::max() / b) {
    throw std::overflow_error("shape product exceeds index range");
  }
  return a * b;
}

// ---------- construction ----------
Tensor::Tensor(std::vector<index_t> dims) {
  index_t size = numel(dims);
  memory_ =
      std::make_shared<std::vector<float>>(static_cast<std::size_t>(size));
  shape_ = dims;
  stride_ = ideal_strides(dims);
  offset_ = 0;
  autograd_ = std::make_shared<AutogradInfo>();
}

Tensor::Tensor(std::shared_ptr<std::vector<float>> memory,
               std::vector<index_t> shape, std::vector<index_t> stride,
               index_t offset)
    : memory_(memory), autograd_(std::make_shared<AutogradInfo>()),
      shape_(shape), stride_(stride), offset_(offset) {}

// ---------- factories ----------
Tensor Tensor::zeros(std::vector<index_t> shape) { return Tensor(shape); }
Tensor Tensor::ones(std::vector<index_t> shape) { return full(shape, 1); }
Tensor Tensor::full(std::vector<index_t> shape, float value) {
  Tensor T = Tensor(shape);
  T.fill(value);
  return T;
}
Tensor Tensor::arange(index_t n) {
  Tensor T = Tensor({n});
  for (index_t i = 0; i < n; i++) {
    T({i}) = static_cast<float>(i);
  }
  return T;
}
// TODO add arange override for more specific requirements like start/end etc
Tensor Tensor::from_data(std::vector<float> values,
                         std::vector<index_t> shape) {
  if (static_cast<index_t>(std::size(values)) != Tensor::numel(shape)) {
    throw std::invalid_argument(
        "from_data: got " + std::to_string(std::size(values)) +
        " values for shape with " + std::to_string(Tensor::numel(shape)) +
        " elements");
  }
  auto storage = std::make_shared<std::vector<float>>(std::move(values));
  Tensor T = Tensor(storage, shape, ideal_strides(shape));
  return T;
}

// ---------- random factories ----------
// One shared generator for the whole library. The anonymous namespace
// means it's only visible inside this file.
namespace {
std::mt19937
    gen(42); // fixed default seed, like PyTorch: reproducible out of the box
}

void Tensor::manual_seed(unsigned int seed) { gen.seed(seed); }

Tensor Tensor::rand(std::vector<index_t> shape, float low, float high) {
  Tensor T = Tensor(shape);
  std::uniform_real_distribution<float> dist(low, high); // [low, high)
  for (float &x : *T.memory_) {
    x = dist(gen);
  }
  return T;
}

Tensor Tensor::randn(std::vector<index_t> shape, float mean, float stddev) {
  Tensor T = Tensor(shape);
  std::normal_distribution<float> dist(mean, stddev);
  for (float &x : *T.memory_) {
    x = dist(gen);
  }
  return T;
}

// ---------- size ----------
index_t Tensor::numel() const { return numel(shape_); }

index_t Tensor::numel(std::vector<index_t> dims) {
  index_t size = 1;
  for (auto &dim : dims) {
    if (dim < 0) {
      throw std::invalid_argument("dimensions must be nonnegative");
    }
    size = checked_product(size, dim);
  }
  return size;
}

// ---------- element access ----------
float Tensor::operator()(std::vector<index_t> idx) const {
  check_index(idx);
  return (*memory_)[static_cast<std::size_t>(flat_index(idx) + offset_)];
}

float &Tensor::operator()(std::vector<index_t> idx) {
  check_index(idx);
  return (*memory_)[static_cast<std::size_t>(flat_index(idx) + offset_)];
}

Tensor &Tensor::fill(float value) {
  index_t size = numel();
  index_t pos = offset_;
  std::vector<index_t> idx(ndim());
  for (index_t i = 0; i < size; i++) {
    (*memory_)[pos] = value;

    advance(idx, pos, shape_, stride_);
  }
  return *this;
}

Tensor &Tensor::operator-=(const Tensor &other) {
  if (shape_ != other.shape_) {
    throw std::invalid_argument("operator-=: shapes must match");
  }
  index_t size = numel();
  index_t pos = offset_;
  index_t other_pos = other.offset_;
  std::vector<index_t> idx(ndim());
  std::vector<index_t> other_idx(ndim());
  for (index_t i = 0; i < size; i++) {
    (*memory_)[pos] -= (*other.memory_)[other_pos];
    advance(idx, pos, shape_, stride_);
    advance(other_idx, other_pos, other.shape_, other.stride_);
  }
  return *this;
}

float Tensor::item() const {
  if (numel() != 1) {
    throw std::runtime_error("item: tensor has " + std::to_string(numel()) +
                             " elements, expected exactly 1");
  }
  return (*memory_)[static_cast<std::size_t>(offset_)];
}

// ---------- getters ----------
std::vector<index_t> Tensor::shape() const { return shape_; }
std::vector<index_t> Tensor::stride() const { return stride_; }
index_t Tensor::offset() const { return offset_; }
index_t Tensor::ndim() const { return static_cast<index_t>(shape_.size()); }

// ---------- display ----------
std::ostream &operator<<(std::ostream &os, const Tensor &t) {
  std::vector<index_t> idx = {};
  t.print_recursive(os, idx);
  return os;
}
void Tensor::print() const { std::cout << *this << '\n'; }

// ---------- helpers ----------
std::vector<index_t> Tensor::ideal_strides() const {
  return ideal_strides(shape_);
}

std::vector<index_t> Tensor::ideal_strides(std::vector<index_t> dims) {
  if (dims.size() == 0) {
    return {};
  }
  std::vector<index_t> ideal_stride = std::vector<index_t>(std::size(dims));
  ideal_stride[std::size(dims) - 1] = 1;
  for (index_t i = std::ssize(dims) - 2; i >= 0; i--) {
    ideal_stride[i] = checked_product(ideal_stride[i + 1], dims[i + 1]);
  }
  return ideal_stride;
}

std::vector<index_t> Tensor::unravel(index_t pos) const {
  std::vector<index_t> idx = std::vector<index_t>(std::size(stride_));
  std::vector<index_t> ideal = ideal_strides();
  for (index_t i = 0; i < std::ssize(ideal); i++) {
    idx[i] = pos / ideal[i];
    pos %= ideal[i];
  }

  return idx;
}

std::vector<index_t> Tensor::unravel(index_t pos,
                                     const std::vector<index_t> &dims) {
  std::vector<index_t> idx = std::vector<index_t>(std::size(dims));
  std::vector<index_t> ideal = ideal_strides(dims);
  for (index_t i = 0; i < std::ssize(ideal); i++) {
    idx[i] = pos / ideal[i];
    pos %= ideal[i];
  }

  return idx;
}

index_t Tensor::flat_index(std::vector<index_t> idx) const {
  index_t pos = 0;

  for (index_t i = 0; i < std::ssize(idx); i++) {
    pos += stride_[i] * idx[i];
  }

  return pos;
}

index_t Tensor::normalize_dim(index_t dim, index_t range) const {
  index_t original = dim;
  if (dim < 0) {
    dim = dim + range;
  }
  if (dim >= 0 && dim <= range - 1) {
    return dim;
  }
  throw std::out_of_range("index " + std::to_string(original) +
                          " out of range for size " + std::to_string(range));
}

void Tensor::print_recursive(std::ostream &os,
                             std::vector<index_t> &idx) const {
  if (static_cast<index_t>(std::size(idx)) == ndim()) {
    os << (*this)(idx);
    return;
  }
  os << "[";
  for (index_t i = 0; i < shape_[std::size(idx)]; i++) {
    if (i > 0) {
      os << ", ";
    }
    idx.push_back(i);
    print_recursive(os, idx);
    idx.pop_back();
  }
  os << "]";
}

void Tensor::check_index(const std::vector<index_t> &idx) const {
  if (static_cast<index_t>(idx.size()) != ndim()) {
    throw std::invalid_argument("index: expected " + std::to_string(ndim()) +
                                " indices, got " + std::to_string(idx.size()));
  }
  for (index_t k = 0; k < ndim(); k++) {
    if (idx[k] < 0 || idx[k] >= shape_[k]) {
      throw std::out_of_range("index: " + std::to_string(idx[k]) +
                              " is out of range for dim " + std::to_string(k) +
                              " with size " + std::to_string(shape_[k]));
    }
  }
}

} // namespace cotorch
