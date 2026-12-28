#include "cotorch/tensor.hpp"
#include "cotorch/matmul.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <memory>
#include <ostream>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cotorch {

namespace {
index_t checked_product(index_t a, index_t b) {
  if (b != 0 && a > std::numeric_limits<index_t>::max() / b) {
    throw std::overflow_error("shape product exceeds index range");
  }
  return a * b;
}

void advance(std::vector<index_t> &idx, index_t &pos,
             const std::vector<index_t> &shape,
             const std::vector<index_t> &stride) {
  if (shape.empty())
    return;
  index_t d = std::ssize(shape) - 1;
  idx[d]++;
  pos += stride[d];
  while (d >= 0 && idx[d] == shape[d]) {
    idx[d] = 0;
    pos -= shape[d] * stride[d];
    d--;
    if (d >= 0) {
      idx[d]++;
      pos += stride[d];
    }
  }
}
} // namespace

namespace {
bool recording = true;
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

// ---------- views ----------
Tensor Tensor::transpose(index_t dim1, index_t dim2) const {
  dim1 = normalize_dim(dim1, ndim());
  dim2 = normalize_dim(dim2, ndim());
  std::vector<index_t> new_shape = shape_;
  std::vector<index_t> new_stride = stride_;
  std::swap(new_shape[dim1], new_shape[dim2]);
  std::swap(new_stride[dim1], new_stride[dim2]);
  Tensor tensor = Tensor(memory_, new_shape, new_stride, offset_);
  return tensor;
}

Tensor Tensor::unsqueeze(index_t dim) const {
  std::vector<index_t> new_shape = shape_; // copy
  dim = normalize_dim(dim, ndim() + 1);
  new_shape.insert(new_shape.begin() + dim,
                   1); // put a 1 at position dim, shift the rest right

  std::vector<index_t> new_stride = stride_;
  if (dim < ndim()) {
    new_stride.insert(new_stride.begin() + dim,
                      checked_product(shape_[dim], stride_[dim]));
  } else {
    new_stride.insert(new_stride.begin() + dim, 1);
  }

  return Tensor(memory_, new_shape, new_stride, offset_);
}

Tensor Tensor::squeeze(index_t dim) const {
  dim = normalize_dim(dim, ndim());
  if (shape_[dim] != 1) {
    return *this;
  }
  std::vector<index_t> new_shape = shape_;
  new_shape.erase(
      new_shape.begin() +
      dim); // removes the element at position dim, shifts the rest left

  std::vector<index_t> new_stride = stride_;
  new_stride.erase(
      new_stride.begin() +
      dim); // removes the element at position dim, shifts the rest left

  return Tensor(memory_, new_shape, new_stride, offset_);
}

Tensor Tensor::squeeze() const {
  std::vector<index_t> new_shape;
  std::vector<index_t> new_stride;
  for (index_t i = 0; i < ndim(); i++) {
    if (shape_[i] != 1) {
      new_shape.push_back(shape_[i]);
      new_stride.push_back(stride_[i]);
    }
  }
  return Tensor(memory_, new_shape, new_stride, offset_);
}

Tensor Tensor::narrow(index_t dim, index_t start, index_t length) const {
  dim = normalize_dim(dim, ndim());
  if (!(start >= 0 && length >= 0 && length <= shape_[dim] - start)) {
    throw std::out_of_range("narrow: start (" + std::to_string(start) +
                            ") + length (" + std::to_string(length) +
                            ") exceeds size " + std::to_string(shape_[dim]) +
                            " of dim " + std::to_string(dim));
  }
  std::vector<index_t> new_shape = shape_;
  new_shape[dim] = length;
  if (start > 0 &&
      stride_[dim] > (std::numeric_limits<index_t>::max() - offset_) / start) {
    throw std::overflow_error("narrow: offset exceeds index range");
  }
  index_t new_offset = offset_ + stride_[dim] * start;
  return Tensor(memory_, new_shape, stride_, new_offset);
}

Tensor Tensor::select(index_t dim, index_t index) const {
  dim = normalize_dim(dim, ndim());
  index = normalize_dim(index, shape_[dim]);
  return narrow(dim, index, 1).squeeze(dim);
}

Tensor Tensor::permute(std::vector<index_t> dims) const {
  if (static_cast<index_t>(dims.size()) != ndim()) {
    throw std::invalid_argument("permute: expected " + std::to_string(ndim()) +
                                " dims, got " + std::to_string(dims.size()));
  }
  for (index_t &d : dims)
    d = normalize_dim(d, ndim()); // normalise all first

  if (std::set<index_t>(dims.begin(), dims.end()).size() != dims.size()) {
    throw std::invalid_argument("permute: dims contain a repeat");
  }

  std::vector<index_t> new_shape;
  std::vector<index_t> new_stride;
  for (index_t i = 0; i < ndim(); i++) {
    new_shape.push_back(shape_[dims[i]]);
    new_stride.push_back(stride_[dims[i]]);
  }
  return Tensor(memory_, new_shape, new_stride, offset_);
}

Tensor Tensor::view(std::vector<index_t> new_shape) const {
  if (!is_contiguous()) {
    throw std::runtime_error(
        "view: tensor is not contiguous, use reshape() instead");
  }
  if (numel(new_shape) != numel()) {
    throw std::invalid_argument("view: cannot view " + std::to_string(numel()) +
                                " elements as shape with " +
                                std::to_string(numel(new_shape)));
  }
  return Tensor(memory_, new_shape, ideal_strides(new_shape), offset_);
}

Tensor Tensor::reshape(std::vector<index_t> new_shape) const {
  if (!is_contiguous()) {
    return contiguous().view(new_shape);
  }
  return view(new_shape);
}

Tensor Tensor::flatten() const { return reshape({numel()}); }

Tensor Tensor::expand(std::vector<index_t> new_shape) const {
  numel(new_shape); // Validate dimensions and the logical element count.
  if (!(static_cast<index_t>(new_shape.size()) >= ndim())) {
    throw std::invalid_argument(
        "expand: new shape has " + std::to_string(new_shape.size()) +
        " dims, but tensor has " + std::to_string(ndim()) +
        " (expand can add dims, not remove them)");
  }
  std::vector<index_t> new_stride(std::size(new_shape));
  index_t offset = static_cast<index_t>(std::size(new_shape)) - ndim();
  for (index_t i = 0; i < ndim(); i++) {
    if (!(shape_[i] == 1 or shape_[i] == new_shape[offset + i])) {
      throw std::invalid_argument("expand: cannot expand dim " +
                                  std::to_string(i) + " of size " +
                                  std::to_string(shape_[i]) + " to size " +
                                  std::to_string(new_shape[offset + i]) +
                                  " (only size-1 dims can be expanded)");
    } else {
      if (shape_[i] == new_shape[offset + i]) {
        new_stride[offset + i] = stride_[i];
      }
    }
  }
  return Tensor(memory_, new_shape, new_stride, offset_);
}

// ---------- layout ----------
Tensor Tensor::contiguous() const {
  if (is_contiguous())
    return *this;
  index_t new_size = numel();
  std::vector<float> buf(static_cast<std::size_t>(new_size));
  index_t pos = offset_;
  std::vector<index_t> idx(ndim());
  for (index_t i = 0; i < new_size; i++) {
    buf[i] = (*memory_)[pos];
    advance(idx, pos, shape_, stride_);
  }
  auto storage = std::make_shared<std::vector<float>>(std::move(buf));
  Tensor tensor = Tensor(storage, shape_, ideal_strides(shape_), 0);
  return tensor;
}

bool Tensor::is_contiguous() const { return ideal_strides() == stride_; }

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

// ---------- elementwise (broadcasting) ----------

Tensor Tensor::add(const Tensor &other) const {
  Tensor result = binary_op(other, [](float x, float y) { return x + y; });
  record(result, {*this, other}, Op::Add);
  return result;
}
Tensor Tensor::sub(const Tensor &other) const {
  Tensor result = binary_op(other, [](float x, float y) { return x - y; });
  record(result, {*this, other}, Op::Sub);
  return result;
}
Tensor Tensor::mul(const Tensor &other) const {
  Tensor result = binary_op(other, [](float x, float y) { return x * y; });
  record(result, {*this, other}, Op::Mul);
  return result;
}
Tensor Tensor::div(const Tensor &other) const {
  Tensor result = binary_op(other, [](float x, float y) { return x / y; });
  record(result, {*this, other}, Op::Div);
  return result;
}

Tensor Tensor::add(float value) const { return add(Tensor::full({}, value)); }
Tensor Tensor::sub(float value) const { return sub(Tensor::full({}, value)); }
Tensor Tensor::mul(float value) const { return mul(Tensor::full({}, value)); }
Tensor Tensor::div(float value) const { return div(Tensor::full({}, value)); }

Tensor Tensor::operator+(const Tensor &other) const { return add(other); }
Tensor Tensor::operator-(const Tensor &other) const { return sub(other); }
Tensor Tensor::operator*(const Tensor &other) const { return mul(other); }
Tensor Tensor::operator/(const Tensor &other) const { return div(other); }

Tensor Tensor::operator+(float value) const { return add(value); }
Tensor Tensor::operator-(float value) const { return sub(value); }
Tensor Tensor::operator*(float value) const { return mul(value); }
Tensor Tensor::operator/(float value) const { return div(value); }

Tensor Tensor::operator-() const { return neg(); } // negation

// ---------- unary ----------

Tensor Tensor::neg() const {
  return unary_op([](float x) { return -x; });
}
Tensor Tensor::exp() const {
  return unary_op([](float x) { return std::exp(x); });
}
Tensor Tensor::log() const {
  return unary_op([](float x) { return std::log(x); });
}
Tensor Tensor::sqrt() const {
  return unary_op([](float x) { return std::sqrt(x); });
}
Tensor Tensor::abs() const {
  return unary_op([](float x) { return std::abs(x); });
}
Tensor Tensor::relu() const {
  Tensor result = unary_op([](float x) { return x > 0 ? x : 0.0f; });
  record(result, {*this}, Op::Relu);
  return result;
}

// ---------- reductions ----------

Tensor Tensor::sum() const {
  float sum = 0.0f;
  index_t size = numel();
  index_t pos = offset_;
  std::vector<index_t> idx(ndim());
  for (index_t i = 0; i < size; i++) {
    sum += (*memory_)[pos];
    advance(idx, pos, shape_, stride_);
  }
  Tensor result = Tensor::full({}, sum);
  record(result, {*this}, Op::Sum);
  return result;
}

Tensor Tensor::sum(index_t dim, bool keepdim) const {
  dim = normalize_dim(dim, ndim());

  std::vector<index_t> new_shape = shape_;
  new_shape.erase(new_shape.begin() + dim);

  std::vector<index_t> new_stride = stride_;
  new_stride.erase(new_stride.begin() + dim);

  std::vector<index_t> idx(ndim() - 1);

  Tensor out = Tensor::zeros(new_shape);

  index_t pos = offset_;
  for (index_t i = 0; i < out.numel(); i++) {
    float total = 0.0f;
    index_t inner = pos;
    for (index_t k = 0; k < shape_[dim]; k++) {
      total += (*memory_)[inner];
      inner += stride_[dim];
    }
    (*out.memory_)[i] = total;
    advance(idx, pos, new_shape, new_stride);
  }

  if (keepdim) {
    out = out.unsqueeze(dim);
  }

  return out;
}

Tensor Tensor::mean() const { return sum().div(numel()); }
Tensor Tensor::mean(index_t dim, bool keepdim) const {
  dim = normalize_dim(dim, ndim());
  return sum(dim, keepdim) / shape_[dim];
}
Tensor Tensor::max() const {
  if (numel() == 0) {
    throw std::invalid_argument("max: cannot reduce an empty tensor");
  }
  index_t size = numel();
  index_t pos = offset_;
  std::vector<index_t> idx(ndim());
  float max = (*memory_)[pos];
  for (index_t i = 1; i < size; i++) {
    advance(idx, pos, shape_, stride_);
    max = std::max(max, (*memory_)[pos]);
  }
  return Tensor::full({}, max);
}
Tensor Tensor::max(index_t dim, bool keepdim) const {
  if (shape_[dim] == 0) {
    throw std::invalid_argument("max: cannot reduce an empty dimension");
  }
  dim = normalize_dim(dim, ndim());

  std::vector<index_t> new_shape = shape_;
  new_shape.erase(new_shape.begin() + dim);

  std::vector<index_t> new_stride = stride_;
  new_stride.erase(new_stride.begin() + dim);

  std::vector<index_t> idx(ndim() - 1);

  Tensor out = Tensor::zeros(new_shape);

  index_t pos = offset_;
  for (index_t i = 0; i < out.numel(); i++) {
    index_t inner = pos;
    float max = (*memory_)[inner];
    inner += stride_[dim];
    for (index_t k = 1; k < shape_[dim]; k++) {
      max = std::max(max, (*memory_)[inner]);
      inner += stride_[dim];
    }
    (*out.memory_)[i] = max;
    advance(idx, pos, new_shape, new_stride);
  }

  if (keepdim) {
    out = out.unsqueeze(dim);
  }

  return out;
}
Tensor Tensor::argmax() const { return flatten().argmax(0); }
Tensor Tensor::argmax(index_t dim, bool keepdim) const {
  if (shape_[dim] == 0) {
    throw std::invalid_argument("argmax: cannot reduce an empty dimension");
  }
  dim = normalize_dim(dim, ndim());

  std::vector<index_t> new_shape = shape_;
  new_shape.erase(new_shape.begin() + dim);

  std::vector<index_t> new_stride = stride_;
  new_stride.erase(new_stride.begin() + dim);

  std::vector<index_t> idx(ndim() - 1);

  Tensor out = Tensor::zeros(new_shape);

  index_t pos = offset_;
  for (index_t i = 0; i < out.numel(); i++) {
    index_t inner = pos;
    float max = (*memory_)[inner];
    index_t max_index = 0;
    inner += stride_[dim];
    for (index_t k = 1; k < shape_[dim]; k++) {
      if (max != std::max(max, (*memory_)[inner])) {
        max_index = k;
        max = (*memory_)[inner];
      }
      inner += stride_[dim];
    }
    (*out.memory_)[i] = max_index;
    advance(idx, pos, new_shape, new_stride);
  }

  if (keepdim) {
    out = out.unsqueeze(dim);
  }

  return out;
}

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

// ---------- autograd ----------

Tensor Tensor::grad() const {
  if (!autograd_->grad)
    throw std::runtime_error("no gradient yet, call backward() first");
  return *autograd_->grad;
}

bool Tensor::requires_grad() const { return autograd_->requires_grad; }
void Tensor::set_requires_grad(bool flag) { autograd_->requires_grad = flag; }
void Tensor::zero_grad() { autograd_->grad = nullptr; }
void Tensor::backward() {
  // TODO: throw if this graph has already been used
  // TODO: turn recording back on if something throws
  recording = false;

  autograd_->grad = std::make_shared<Tensor>(Tensor::ones(shape_));

  std::vector<Tensor> path;
  std::unordered_set<AutogradInfo *> seen;

  topo(path, seen);

  std::reverse(path.begin(), path.end());

  for (auto &t : path) {
    t.propagate();
  }

  recording = true;
}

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

// ---------- op helpers ----------

/*
- right align both shapes, if they dont match, broadcast the smaller one to the
larger one (only if its 1), otherwise raise
- if theyre different sizes, take the remaining from the bigger shape
*/

std::vector<index_t> Tensor::broadcast_shape(const std::vector<index_t> &a,
                                             const std::vector<index_t> &b) {

  const std::vector<index_t> &longer = a.size() >= b.size() ? a : b;
  const std::vector<index_t> &shorter = a.size() >= b.size() ? b : a;

  index_t max_size = static_cast<index_t>(std::max(a.size(), b.size()));
  index_t min_size = static_cast<index_t>(std::min(a.size(), b.size()));
  index_t offset = max_size - min_size;

  std::vector<index_t> new_shape(static_cast<std::size_t>(max_size));

  for (index_t i = max_size - 1; i >= offset; i--) {
    index_t max = std::max(longer[i], shorter[i - offset]);
    index_t min = std::min(longer[i], shorter[i - offset]);
    if (min != max) {
      if (min != 1 && max != 1) {
        throw std::invalid_argument(
            "broadcast_shape: cannot broadcast dim " + std::to_string(i) +
            ": sizes " + std::to_string(longer[i]) + " and " +
            std::to_string(shorter[i - offset]) + " differ and neither is 1");
      }
    }
    new_shape[i] = (longer[i] == 1) ? shorter[i - offset] : longer[i];
  }
  for (index_t i = offset - 1; i >= 0; i--) {
    new_shape[i] = longer[i];
  }

  return new_shape;
}

Tensor Tensor::binary_op(const Tensor &other, float (*op)(float, float)) const {
  std::vector<index_t> new_shape = broadcast_shape(shape_, other.shape());

  Tensor t1 = expand(new_shape);
  Tensor t2 = other.expand(new_shape);

  Tensor t3 = Tensor::zeros(new_shape);

  index_t size = numel(new_shape);
  index_t pos1 = t1.offset_;
  index_t pos2 = t2.offset_;
  index_t pos3 = t3.offset_;
  std::vector<index_t> idx1(new_shape.size());
  std::vector<index_t> idx2(new_shape.size());
  std::vector<index_t> idx3(new_shape.size());
  for (index_t i = 0; i < size; i++) {
    (*t3.memory_)[pos3] = op((*t1.memory_)[pos1], (*t2.memory_)[pos2]);
    advance(idx1, pos1, t1.shape_, t1.stride_);
    advance(idx2, pos2, t2.shape_, t2.stride_);
    advance(idx3, pos3, t3.shape_, t3.stride_);
  }

  return t3;
}

Tensor Tensor::unary_op(float (*op)(float)) const {
  Tensor t2 = Tensor::zeros(shape_);

  index_t size = numel();
  index_t pos = offset_;
  index_t t2_pos = t2.offset_;
  std::vector<index_t> idx(ndim());
  std::vector<index_t> t2_idx(ndim());
  for (index_t i = 0; i < size; i++) {
    (*t2.memory_)[t2_pos] = op((*memory_)[pos]);
    advance(idx, pos, shape_, stride_);
    advance(t2_idx, t2_pos, t2.shape_, t2.stride_);
  }

  return t2;
}

Tensor operator+(float value, const Tensor &t) { return t + value; }
Tensor operator*(float value, const Tensor &t) { return t * value; }
Tensor operator-(float value, const Tensor &t) {
  return Tensor::full({}, value) - t;
}
Tensor operator/(float value, const Tensor &t) {
  return Tensor::full({}, value) / t;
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

// ---------- autograd helpers ----------

void Tensor::topo(std::vector<Tensor> &path,
                  std::unordered_set<AutogradInfo *> &seen) {
  if (!seen.contains(autograd_.get())) {
    for (auto &p : autograd_->parents) {
      p.topo(path, seen);
    }
    path.push_back(*this);
    seen.insert(autograd_.get());
  }
}

void Tensor::propagate() {
  switch (autograd_->op) {
  case Op::None: {
    break;
  }
  case Op::Add: {
    accumulate(autograd_->parents[0], (*autograd_->grad));
    accumulate(autograd_->parents[1], (*autograd_->grad));
    break;
  }
  case Op::Sub: {
    accumulate(autograd_->parents[0], *autograd_->grad);
    accumulate(autograd_->parents[1], -(*autograd_->grad));
    break;
  }
  case Op::Mul: {
    accumulate(autograd_->parents[0],
               (*autograd_->grad) * autograd_->parents[1]);
    accumulate(autograd_->parents[1],
               (*autograd_->grad) * autograd_->parents[0]);
    break;
  }
  case Op::Div: {
    accumulate(autograd_->parents[0],
               (*autograd_->grad) / autograd_->parents[1]);
    accumulate(autograd_->parents[1],
               -(*autograd_->grad * autograd_->parents[0]) /
                   (autograd_->parents[1] * autograd_->parents[1]));
    break;
  }
  case Op::Neg: {
    // TODO
    break;
  }
  case Op::Exp: {
    // TODO
    break;
  }
  case Op::Log: {
    // TODO
    break;
  }
  case Op::Sqrt: {
    // TODO
    break;
  }
  case Op::Abs: {
    // TODO
    break;
  }
  case Op::Relu: {
    Tensor mask = autograd_->parents[0].unary_op(
        [](float x) { return x > 0 ? 1.0f : 0.0f; });
    accumulate(autograd_->parents[0], *autograd_->grad * mask);
    break;
  }
  case Op::Sum: {
    accumulate(autograd_->parents[0],
               (*autograd_->grad).expand(autograd_->parents[0].shape()));
    break;
  }
  case Op::SumDim: {
    // TODO
    break;
  }
  case Op::Max: {
    // TODO
    break;
  }
  case Op::MaxDim: {
    // TODO
    break;
  }
  case Op::MatMul: {
    accumulate(autograd_->parents[0],
               autograd_->grad->matmul(autograd_->parents[1].transpose()));
    accumulate(autograd_->parents[1],
               autograd_->parents[0].transpose().matmul(*autograd_->grad));
    break;
  }
  case Op::Transpose: {
    // TODO
    break;
  }
  case Op::Permute: {
    // TODO
    break;
  }
  case Op::Unsqueeze: {
    // TODO
    break;
  }
  case Op::Squeeze: {
    // TODO
    break;
  }
  case Op::Narrow: {
    // TODO
    break;
  }
  case Op::View: {
    // TODO
    break;
  }
  case Op::Expand: {
    // TODO
    break;
  }
  case Op::Contiguous: {
    // TODO
    break;
  }
  }
}

void Tensor::record(Tensor result, std::vector<Tensor> parents, Op op) {
  if (!recording) {
    return;
  }
  for (auto &p : parents) {
    if (p.autograd_->requires_grad) {
      result.autograd_->parents = parents;
      result.autograd_->op = op;
      result.autograd_->requires_grad = true;
    }
  }
}

void Tensor::accumulate(Tensor &parent, const Tensor &arriving) {
  Tensor g = arriving;

  // g has more dims than the parent: add the front one away
  while (g.ndim() > parent.ndim()) {
    g = g.sum(0);
  }

  // the parent has a 1 where g has more: add that dim up into a 1
  for (index_t i = 0; i < parent.ndim(); i++) {
    if (parent.shape_[i] == 1 && g.shape_[i] > 1) {
      g = g.sum(i, true);
    }
  }

  // same shape now, so store it, or add it to what's already there
  if (parent.autograd_->grad) {
    parent.autograd_->grad =
        std::make_shared<Tensor>(*parent.autograd_->grad + g);
  } else {
    parent.autograd_->grad = std::make_shared<Tensor>(g);
  }
}

} // namespace cotorch
