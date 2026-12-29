#pragma once

#include "cotorch/matmul.hpp"
#include <vector>

namespace cotorch {

index_t checked_product(index_t a, index_t b);

inline void advance(std::vector<index_t> &idx, index_t &pos,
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

} // namespace cotorch
