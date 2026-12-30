#include "cotorch/matmul.hpp"
#include "cotorch/tensor.hpp"
#include <algorithm>
#include <memory>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace cotorch {

namespace {
bool recording = true;
}

// ---------- autograd ----------

NoGrad::NoGrad() {
  previous_state = recording;
  recording = false;
}
NoGrad::~NoGrad() { recording = true; }

Tensor Tensor::grad() const {
  if (!autograd_->grad)
    throw std::runtime_error("no gradient yet, call backward() first");
  return *autograd_->grad;
}

bool Tensor::requires_grad() const { return autograd_->requires_grad; }
void Tensor::set_requires_grad(bool flag) { autograd_->requires_grad = flag; }
void Tensor::zero_grad() { autograd_->grad = nullptr; }
void Tensor::backward() {
  std::vector<Tensor> path;
  std::unordered_set<AutogradInfo *> seen;

  topo(path, seen);

  std::reverse(path.begin(), path.end());

  for (auto &t : path) {
    if (t.autograd_->op != Op::None && t.autograd_->used) {
      throw std::runtime_error(
          "backward: this graph has already been used, run "
          "the forward pass again");
    }
  }

  autograd_->grad = std::make_shared<Tensor>(Tensor::ones(shape_));
  recording = false;

  for (auto &t : path) {
    if (t.autograd_->op != Op::None) {
      t.autograd_->used = true;
    }
    try {
      t.propagate();
    } catch (...) {
      recording = true;
      throw;
    }
  }

  recording = true;
}

Tensor Tensor::detach() const {
  return Tensor(memory_, shape_, stride_, offset_);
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
    if (autograd_->parents[0].requires_grad()) {
      accumulate(autograd_->parents[0], (*autograd_->grad));
    }
    if (autograd_->parents[1].requires_grad()) {
      accumulate(autograd_->parents[1], (*autograd_->grad));
    }
    break;
  }
  case Op::Sub: {
    if (autograd_->parents[0].requires_grad()) {
      accumulate(autograd_->parents[0], *autograd_->grad);
    }
    if (autograd_->parents[1].requires_grad()) {
      accumulate(autograd_->parents[1], -(*autograd_->grad));
    }
    break;
  }
  case Op::Mul: {
    if (autograd_->parents[0].requires_grad()) {
      accumulate(autograd_->parents[0],
                 (*autograd_->grad) * autograd_->parents[1]);
    }
    if (autograd_->parents[1].requires_grad()) {
      accumulate(autograd_->parents[1],
                 (*autograd_->grad) * autograd_->parents[0]);
    }
    break;
  }
  case Op::Div: {
    if (autograd_->parents[0].requires_grad()) {
      accumulate(autograd_->parents[0],
                 (*autograd_->grad) / autograd_->parents[1]);
    }
    if (autograd_->parents[1].requires_grad()) {
      accumulate(autograd_->parents[1],
                 -(*autograd_->grad * autograd_->parents[0]) /
                     (autograd_->parents[1] * autograd_->parents[1]));
    }
    break;
  }
  case Op::Neg: {
    accumulate(autograd_->parents[0], -(*autograd_->grad));
    break;
  }
  case Op::Exp: {
    accumulate(autograd_->parents[0], *autograd_->grad * (*this));
    break;
  }
  case Op::Log: {
    accumulate(autograd_->parents[0], *autograd_->grad / autograd_->parents[0]);
    break;
  }
  case Op::Sqrt: {
    accumulate(autograd_->parents[0], *autograd_->grad / (*this * 2.0f));
    break;
  }
  case Op::Abs: {
    Tensor mask = autograd_->parents[0].unary_op([](float x) {
      if (x > 0) {
        return 1.0f;
      } else if (x < 0) {
        return -1.0f;
      }
      return 0.0f;
    });
    accumulate(autograd_->parents[0], *autograd_->grad * mask);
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
    accumulate(autograd_->parents[0],
               (autograd_->grad->unsqueeze(autograd_->args[0])
                    .expand(autograd_->parents[0].shape())));
    break;
  }
  case Op::Max: {
    Tensor mask = autograd_->parents[0].binary_op(
        *this, [](float x, float y) { return x == y ? 1.0f : 0.0f; });
    mask = mask / mask.sum();
    accumulate(autograd_->parents[0], *autograd_->grad * mask);
    break;
  }
  case Op::MaxDim: {
    Tensor temp = (*this)
                      .unsqueeze(autograd_->args[0])
                      .expand(autograd_->parents[0].shape());
    Tensor mask = autograd_->parents[0].binary_op(
        temp, [](float x, float y) { return x == y ? 1.0f : 0.0f; });
    mask = mask / mask.sum(autograd_->args[0], true);
    accumulate(autograd_->parents[0],
               autograd_->grad->unsqueeze(autograd_->args[0])
                       .expand(autograd_->parents[0].shape()) *
                   mask);
    break;
  }
  case Op::MatMul: {
    if (autograd_->parents[0].requires_grad()) {
      accumulate(autograd_->parents[0],
                 autograd_->grad->matmul(autograd_->parents[1].transpose()));
    }
    if (autograd_->parents[1].requires_grad()) {
      accumulate(autograd_->parents[1],
                 autograd_->parents[0].transpose().matmul(*autograd_->grad));
    }
    break;
  }
  case Op::Transpose: {
    accumulate(
        autograd_->parents[0],
        autograd_->grad->transpose(autograd_->args[0], autograd_->args[1]));
    break;
  }
  case Op::Permute: {
    accumulate(autograd_->parents[0],
               autograd_->grad->permute(autograd_->args));
    break;
  }
  case Op::Unsqueeze: {
    accumulate(autograd_->parents[0],
               autograd_->grad->reshape(autograd_->args));
    break;
  }
  case Op::Squeeze: {
    accumulate(autograd_->parents[0],
               autograd_->grad->reshape(autograd_->args));
    break;
  }
  case Op::Narrow: {
    Tensor zeroes = Tensor::zeros(autograd_->parents[0].shape());
    Tensor window = zeroes.narrow(autograd_->args[0], autograd_->args[1],
                                  autograd_->args[2]);
    window -= -(*autograd_->grad);
    accumulate(autograd_->parents[0], zeroes);
    break;
  }
  case Op::View: {
    accumulate(autograd_->parents[0],
               autograd_->grad->reshape(autograd_->args));
    break;
  }
  case Op::Expand: {
    accumulate(autograd_->parents[0], *autograd_->grad);
    break;
  }
  case Op::Contiguous: {
    accumulate(autograd_->parents[0], *autograd_->grad);
    break;
  }
  }
}

void Tensor::record(Tensor result, std::vector<Tensor> parents, Op op,
                    std::vector<index_t> args) {
  if (!recording) {
    return;
  }
  for (auto &p : parents) {
    if (p.autograd_->requires_grad) {
      result.autograd_->parents = parents;
      result.autograd_->op = op;
      result.autograd_->requires_grad = true;
      result.autograd_->args = args;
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
