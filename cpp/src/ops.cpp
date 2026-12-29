#include "cotorch/tensor.hpp"
#include "tensor_internal.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace cotorch {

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
  Tensor result = unary_op([](float x) { return -x; });
  record(result, {*this}, Op::Neg);
  return result;
}
Tensor Tensor::exp() const {
  Tensor result = unary_op([](float x) { return std::exp(x); });
  record(result, {*this}, Op::Exp);
  return result;
}
Tensor Tensor::log() const {
  Tensor result = unary_op([](float x) { return std::log(x); });
  record(result, {*this}, Op::Log);
  return result;
}
Tensor Tensor::sqrt() const {
  Tensor result = unary_op([](float x) { return std::sqrt(x); });
  record(result, {*this}, Op::Sqrt);
  return result;
}
Tensor Tensor::abs() const {
  Tensor result = unary_op([](float x) { return std::abs(x); });
  record(result, {*this}, Op::Abs);
  return result;
}
Tensor Tensor::relu() const {
  Tensor result = unary_op([](float x) { return x <= 0 ? 0.0f : x; });
  record(result, {*this}, Op::Relu);
  return result;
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
  std::vector<index_t> idx1(new_shape.size());
  std::vector<index_t> idx2(new_shape.size());
  for (index_t i = 0; i < size; i++) {
    (*t3.memory_)[i] = op((*t1.memory_)[pos1], (*t2.memory_)[pos2]);
    advance(idx1, pos1, t1.shape_, t1.stride_);
    advance(idx2, pos2, t2.shape_, t2.stride_);
  }

  return t3;
}

Tensor Tensor::unary_op(float (*op)(float)) const {
  Tensor t2 = Tensor::zeros(shape_);

  index_t size = numel();
  index_t pos = offset_;
  std::vector<index_t> idx(ndim());
  for (index_t i = 0; i < size; i++) {
    (*t2.memory_)[i] = op((*memory_)[pos]);
    advance(idx, pos, shape_, stride_);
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

} // namespace cotorch
