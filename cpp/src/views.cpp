#include "cotorch/tensor.hpp"
#include "tensor_internal.hpp"
#include <cstddef>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cotorch {

// ---------- views ----------
Tensor Tensor::transpose(index_t dim1, index_t dim2) const {
  dim1 = normalize_dim(dim1, ndim());
  dim2 = normalize_dim(dim2, ndim());
  std::vector<index_t> new_shape = shape_;
  std::vector<index_t> new_stride = stride_;
  std::swap(new_shape[dim1], new_shape[dim2]);
  std::swap(new_stride[dim1], new_stride[dim2]);
  Tensor tensor = Tensor(memory_, new_shape, new_stride, offset_);
  record(tensor, {*this}, Op::Transpose, {dim1, dim2});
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
  Tensor result = Tensor(memory_, new_shape, new_stride, offset_);
  record(result, {*this}, Op::Unsqueeze, shape_);
  return result;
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

  Tensor result = Tensor(memory_, new_shape, new_stride, offset_);
  record(result, {*this}, Op::Squeeze, shape_);
  return result;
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
  Tensor result = Tensor(memory_, new_shape, new_stride, offset_);
  record(result, {*this}, Op::Squeeze, shape_);
  return result;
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
  Tensor result = Tensor(memory_, new_shape, stride_, new_offset);
  record(result, {*this}, Op::Narrow, {dim, start, length});
  return result;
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
  std::vector<index_t> undo(ndim());
  for (index_t i = 0; i < ndim(); i++) {
    new_shape.push_back(shape_[dims[i]]);
    new_stride.push_back(stride_[dims[i]]);
    undo[dims[i]] = i;
  }
  Tensor result = Tensor(memory_, new_shape, new_stride, offset_);
  record(result, {*this}, Op::Permute, undo);
  return result;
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
  Tensor result = Tensor(memory_, new_shape, ideal_strides(new_shape), offset_);
  record(result, {*this}, Op::View, shape_);
  return result;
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
  Tensor result = Tensor(memory_, new_shape, new_stride, offset_);
  record(result, {*this}, Op::Expand);
  return result;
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
  record(tensor, {*this}, Op::Contiguous);
  return tensor;
}

bool Tensor::is_contiguous() const { return ideal_strides() == stride_; }

} // namespace cotorch
