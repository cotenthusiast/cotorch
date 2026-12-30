#include "cotorch/tensor.hpp"
#include "tensor_internal.hpp"
#include <cmath>
#include <stdexcept>
#include <vector>

namespace cotorch {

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
  index_t size = out.numel();
  index_t pos = offset_;
  for (index_t i = 0; i < size; i++) {
    float total = 0.0f;
    index_t inner = pos;
    for (index_t k = 0; k < shape_[dim]; k++) {
      total += (*memory_)[inner];
      inner += stride_[dim];
    }
    (*out.memory_)[i] = total;
    advance(idx, pos, new_shape, new_stride);
  }
  record(out, {*this}, Op::SumDim, {dim});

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
    float value = (*memory_)[pos];
    if (value > max || std::isnan(value)) {
      max = value;
    }
  }
  Tensor result = Tensor::full({}, max);
  record(result, {*this}, Op::Max);
  return result;
}
Tensor Tensor::max(index_t dim, bool keepdim) const {
  dim = normalize_dim(dim, ndim());
  if (shape_[dim] == 0) {
    throw std::invalid_argument("max: cannot reduce an empty dimension");
  }

  std::vector<index_t> new_shape = shape_;
  new_shape.erase(new_shape.begin() + dim);

  std::vector<index_t> new_stride = stride_;
  new_stride.erase(new_stride.begin() + dim);

  std::vector<index_t> idx(ndim() - 1);

  Tensor out = Tensor::zeros(new_shape);
  index_t size = out.numel();
  index_t pos = offset_;
  for (index_t i = 0; i < size; i++) {
    index_t inner = pos;
    float max = (*memory_)[inner];
    inner += stride_[dim];
    for (index_t k = 1; k < shape_[dim]; k++) {
      float value = (*memory_)[inner];
      if (value > max || std::isnan(value)) {
        max = value;
      }
      inner += stride_[dim];
    }
    (*out.memory_)[i] = max;
    advance(idx, pos, new_shape, new_stride);
  }

  record(out, {*this}, Op::MaxDim, {dim});

  if (keepdim) {
    out = out.unsqueeze(dim);
  }

  return out;
}
Tensor Tensor::argmax() const { return flatten().argmax(0); }
Tensor Tensor::argmax(index_t dim, bool keepdim) const {
  dim = normalize_dim(dim, ndim());
  if (shape_[dim] == 0) {
    throw std::invalid_argument("argmax: cannot reduce an empty dimension");
  }

  std::vector<index_t> new_shape = shape_;
  new_shape.erase(new_shape.begin() + dim);

  std::vector<index_t> new_stride = stride_;
  new_stride.erase(new_stride.begin() + dim);

  std::vector<index_t> idx(ndim() - 1);

  Tensor out = Tensor::zeros(new_shape);
  index_t size = out.numel();
  index_t pos = offset_;
  for (index_t i = 0; i < size; i++) {
    index_t inner = pos;
    float max = (*memory_)[inner];
    index_t max_index = 0;
    inner += stride_[dim];
    for (index_t k = 1; k < shape_[dim]; k++) {
      float value = (*memory_)[inner];
      if (value > max || (std::isnan(value) && !std::isnan(max))) {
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

} // namespace cotorch
