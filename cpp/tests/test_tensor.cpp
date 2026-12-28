// Tests for cotorch::Tensor. Plain executable, no framework: exit non-zero on
// failure.
#include <cmath>
#include <cstdio>
#include <exception>
#include <limits>
#include <stdexcept>
#include <vector>

#include "cotorch/tensor.hpp"

using cotorch::index_t;
using cotorch::Kernel;
using cotorch::Tensor;

// 0. Helpers

static bool check_value(Tensor t, float value) {
  Tensor flattened = t.flatten();
  for (index_t i = 0; i < flattened.numel(); i++) {
    if (flattened({i}) != value) {
      return false;
    }
  }
  return true;
}

static bool check_zeros(Tensor t) { return check_value(t, 0); }

static bool check_values(Tensor t, std::vector<float> expected) {
  Tensor flattened = t.flatten();
  if (flattened.numel() != static_cast<index_t>(expected.size())) {
    return false;
  }
  for (index_t i = 0; i < flattened.numel(); i++) {
    if (flattened({i}) != expected[i]) {
      return false;
    }
  }
  return true;
}

/*
1. Construction (a {2, 3} tensor)

numel() == 6
shape() == {2, 3}
strides() == {3, 1}
offset() == 0
ndim() == 2
every element is 0
*/

static bool test_construction() {
  std::vector<index_t> expected_shape = {2, 3};
  std::vector<index_t> expected_stride = {3, 1};
  Tensor t = Tensor({2, 3});
  if (t.numel() != 6) {
    return false;
  }
  if (t.shape() != expected_shape) {
    return false;
  }
  if (t.stride() != expected_stride) {
    return false;
  }
  if (t.offset() != 0) {
    return false;
  }
  if (t.ndim() != 2) {
    return false;
  }
  return check_zeros(t);
}

/*
2. Factories

zeros({2, 3}): every element is 0
ones({2, 3}): every element is 1
full({2, 2}, 2.5f): every element is 2.5
arange(5): shape {5}, values 0, 1, 2, 3, 4
from_data({1, 2, 3, 4, 5, 6}, {2, 3}): t({0, 0}) == 1, t({0, 2}) == 3, t({1, 0})
== 4, t({1, 2}) == 6 from_data with 5 values for shape {2, 3} throws (use
try/catch, and fail if nothing was thrown)
*/
static bool test_factories() {
  std::vector<index_t> shape = {2, 3};
  std::vector<index_t> arange_shape = {5};
  Tensor zeros = Tensor::zeros(shape);
  Tensor ones = Tensor::ones(shape);
  Tensor full = Tensor::full(shape, 2.5f);
  Tensor arange = Tensor::arange(5);
  Tensor from_data = Tensor::from_data({1, 2, 3, 4, 5, 6}, shape);

  if (!(check_zeros(zeros))) {
    return false;
  }
  if (!(check_value(ones, 1))) {
    return false;
  }
  if (!(check_value(full, 2.5f))) {
    return false;
  }
  for (index_t i = 0; i < 5; i++) {
    if (arange({i}) != i) {
      return false;
    }
  }
  if (arange.shape() != arange_shape) {
    return false;
  }
  for (index_t i = 0; i < 2; i++) {
    for (index_t j = 0; j < 3; j++) {
      if (from_data({i, j}) != (i * 3 + j + 1)) {
        return false;
      }
    }
  }

  // from_data with 5 values for shape {2, 3} throws
  try {
    Tensor::from_data({1, 2, 3, 4, 5}, shape);
    return false;
  } catch (const std::invalid_argument &e) {
  } catch (const std::exception &e) {
    return false;
  }

  return true;
}

/*
3. Element access

write t({1, 2}) = 5.0f, then read back 5
*/
static bool test_element_access() {
  Tensor t = Tensor({2, 3});
  t({1, 2}) = 5.0f;
  if (t({1, 2}) != 5) {
    return false;
  }
  for (index_t i = 0; i < 2; i++) {
    for (index_t j = 0; j < 3; j++) {
      if (!(i == 1 && j == 2) && t({i, j}) != 0) {
        return false;
      }
    }
  }
  return true;
}

/*
4. Transpose

a {2, 3} tensor transposed has shape {3, 2} and strides {1, 3}
transpose() with the defaults gives the same shape and strides as transpose(0,
1) on a 2-D tensor shared memory: write through the transposed tensor at {2, 1},
then check the original at {1, 2} has the same value
*/
static bool test_transposition() {
  std::vector<index_t> expected_shape = {3, 2};
  std::vector<index_t> expected_stride = {1, 3};

  Tensor t = Tensor({2, 3});
  Tensor transposed = t.transpose();
  if (transposed.shape() != expected_shape) {
    return false;
  }
  if (transposed.stride() != expected_stride) {
    return false;
  }
  transposed({2, 1}) = 5.0f;
  if (t({1, 2}) != 5.0f) {
    return false;
  }
  if (t.transpose().shape() != t.transpose(0, 1).shape()) {
    return false;
  }
  return true;
}

/*
5. Contiguous

the transposed tensor's is_contiguous() is false
after contiguous(), is_contiguous() is true and the strides are {2, 1}
starting from from_data({1, …, 6}, {2, 3}), transpose then contiguous() reads 1,
4, 2, 5, 3, 6 in logical order it's a copy: writing to the contiguous result
doesn't change the original
*/

static bool test_contiguous() {
  Tensor t = Tensor::from_data({1, 2, 3, 4, 5, 6}, {2, 3});
  std::vector<float> new_order = {1, 4, 2, 5, 3, 6};
  Tensor transposed = t.transpose();
  if (transposed.is_contiguous()) {
    return false;
  }
  Tensor contiguous = transposed.contiguous();
  if (!contiguous.is_contiguous()) {
    return false;
  }
  if (contiguous.stride() != std::vector<index_t>{2, 1}) {
    return false;
  }

  for (index_t i = 0; i < 3; i++) {
    for (index_t j = 0; j < 2; j++) {
      if (contiguous({i, j}) != new_order[i * 2 + j]) {
        return false;
      }
    }
  }

  contiguous({2, 1}) = 7.0f;
  if (t({1, 2}) == 7.0f) {
    return false;
  }
  return true;
}

/*
6. fill

t.fill(2.0f) sets every element to 2
fill returns the same tensor (chaining works, e.g. t.fill(1.0f) then reading
through the returned reference)
*/
static bool test_fill() {
  Tensor t = Tensor({2, 3});
  if (!check_zeros(t)) {
    return false;
  }
  Tensor &ref = t.fill(2.0f);
  if (!check_value(t, 2.0f)) {
    return false;
  }
  if (&ref != &t) {
    return false;
  }
  return true;
}

// ======== random factories
// ===========================================================

/*
7. Random factories

same seed gives identical values (rand and randn)
different seeds give different values (rand and randn)
rand({.}, 2, 5): every value in [2, 5)
randn on 10,000 elements: mean within 0.1 of 0
*/
static bool same_values(const Tensor &a, const Tensor &b, index_t rows,
                        index_t cols) {
  for (index_t i = 0; i < rows; i++) {
    for (index_t j = 0; j < cols; j++) {
      if (a({i, j}) != b({i, j})) {
        return false;
      }
    }
  }
  return true;
}

static bool test_random_same_seed() {
  Tensor::manual_seed(0);
  Tensor r1 = Tensor::rand({2, 3});
  Tensor::manual_seed(0);
  Tensor r2 = Tensor::rand({2, 3});
  if (!same_values(r1, r2, 2, 3)) {
    return false;
  }
  Tensor::manual_seed(0);
  Tensor n1 = Tensor::randn({2, 3});
  Tensor::manual_seed(0);
  Tensor n2 = Tensor::randn({2, 3});
  return same_values(n1, n2, 2, 3);
}

static bool test_random_different_seed() {
  Tensor::manual_seed(0);
  Tensor r1 = Tensor::rand({2, 3});
  Tensor::manual_seed(1);
  Tensor r2 = Tensor::rand({2, 3});
  if (same_values(r1, r2, 2, 3)) {
    return false;
  }
  Tensor::manual_seed(0);
  Tensor n1 = Tensor::randn({2, 3});
  Tensor::manual_seed(1);
  Tensor n2 = Tensor::randn({2, 3});
  return !same_values(n1, n2, 2, 3);
}

static bool test_rand_range() {
  Tensor::manual_seed(0);
  Tensor t = Tensor::rand({100, 100}, 2.0f, 5.0f);
  for (index_t i = 0; i < 100; i++) {
    for (index_t j = 0; j < 100; j++) {
      float v = t({i, j});
      if (v < 2.0f || v >= 5.0f) {
        return false;
      }
    }
  }
  return true;
}

static bool test_randn_mean() {
  Tensor::manual_seed(0);
  Tensor t = Tensor::randn({100, 100});
  double sum = 0.0;
  for (index_t i = 0; i < 100; i++) {
    for (index_t j = 0; j < 100; j++) {
      sum += t({i, j});
    }
  }
  return std::fabs(sum / 10000.0) <= 0.1;
}

// ======== views
// ======================================================================

/*
8. unsqueeze / squeeze

{2, 3} unsqueeze(0): shape {1, 2, 3}
{2, 3} unsqueeze(-1): shape {2, 3, 1}  (negative dim, end position)
{1, 2, 3} squeeze(0): shape {2, 3}, strides {3, 1}
{2, 3} squeeze(0): unchanged (dim isn't size 1)
{1, 2, 1, 3} squeeze(): shape {2, 3}
unsqueeze(5) on a 2-D tensor throws
*/

static bool test_squeeze_unsqueeze() {
  std::vector<index_t> shape = {2, 3};
  std::vector<index_t> expected_strides = {3, 1};
  std::vector<index_t> unsqueeze_shape_positive_dim = {1, 2, 3};
  std::vector<index_t> unsqueeze_shape_negative_dim = {2, 3, 1};

  // {2, 3} unsqueeze(0): shape {1, 2, 3}
  Tensor t = Tensor::ones(shape);
  Tensor added_front = t.unsqueeze(0);
  if (added_front.shape() != unsqueeze_shape_positive_dim) {
    return false;
  }

  // {2, 3} unsqueeze(-1): shape {2, 3, 1}  (negative dim, end position)
  Tensor added_end = t.unsqueeze(-1);
  if (added_end.shape() != unsqueeze_shape_negative_dim) {
    return false;
  }

  // {1, 2, 3} squeeze(0): shape {2, 3}, strides {3, 1}
  Tensor removed_front = added_front.squeeze(0);
  if (removed_front.shape() != shape ||
      removed_front.stride() != expected_strides) {
    return false;
  }

  // {2, 3} squeeze(0): unchanged (dim isn't size 1)
  Tensor unchanged = t.squeeze(0);
  if (unchanged.shape() != shape) {
    return false;
  }

  // {1, 2, 1, 3} squeeze(): shape {2, 3}
  std::vector<index_t> shape2 = {1, 2, 1, 3};
  Tensor t2 = Tensor::ones(shape2);
  Tensor all_removed = t2.squeeze();
  if (all_removed.shape() != shape) {
    return false;
  }

  // unsqueeze(5) on a 2-D tensor throws
  try {
    t.unsqueeze(5);
    return false;
  } catch (const std::out_of_range &e) {
  } catch (const std::exception &e) {
    return false;
  }

  return true;
}

/*
9. narrow

from_data(0..11, {3, 4}) narrow(0, 1, 2): shape {2, 4}, offset 4, values 4..11
narrow(1, 1, 2): shape {3, 2}, values {1,2},{5,6},{9,10}
narrow(0, 2, 3) throws (start + length > size)
shared memory: write through the narrowed tensor, see it in the original
*/

static bool test_narrow() {
  std::vector<float> base_values = {0.0, 1.0, 2.0, 3.0, 4.0,  5.0,
                                    6.0, 7.0, 8.0, 9.0, 10.0, 11.0};
  std::vector<index_t> base_shape = {3, 4};
  Tensor base_tensor = Tensor::from_data(base_values, base_shape);

  // narrow(0, 1, 2): shape {2, 4}, offset 4, values 4..11

  std::vector<float> expected_values_1 = {4, 5, 6, 7, 8, 9, 10, 11};
  std::vector<index_t> expected_shape_1 = {2, 4};

  Tensor n1 = base_tensor.narrow(0, 1, 2);

  if (!(n1.shape() == expected_shape_1 && check_values(n1, expected_values_1) &&
        n1.offset() == 4)) {
    return false;
  }

  // narrow(1, 1, 2): shape {3, 2}, values {1,2},{5,6},{9,10}

  std::vector<float> expected_values_2 = {1, 2, 5, 6, 9, 10};
  std::vector<index_t> expected_shape_2 = {3, 2};

  Tensor n2 = base_tensor.narrow(1, 1, 2);

  if (!(n2.shape() == expected_shape_2 &&
        check_values(n2, expected_values_2))) {
    return false;
  }

  // narrow(0, 2, 3) throws (start + length > size)

  try {
    base_tensor.narrow(0, 2, 3);
    return false;
  } catch (const std::out_of_range &e) {
  } catch (const std::exception &e) {
    return false;
  }

  // shared memory: write through the narrowed tensor, see it in the original

  n1({0, 0}) = 99;
  if (base_tensor({1, 0}) != 99) {
    return false;
  }

  return true;
}

/*
10. select

from_data(0..11, {3, 4}) select(0, 1): shape {4}, values 4, 5, 6, 7
select(1, 2): shape {3}, strides {4}, values 2, 6, 10
select(0, -1): last row, 8..11
select(0, 3) throws
select on a 1-D tensor gives a 0-D tensor (ndim 0, numel 1, readable with {})
*/

static bool test_select() {

  std::vector<float> base_values = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  std::vector<index_t> base_shape = {3, 4};

  Tensor base_tensor = Tensor::from_data(base_values, base_shape);

  // select(0, 1): shape {4}, values 4, 5, 6, 7

  Tensor s1 = base_tensor.select(0, 1);

  std::vector<float> expected_values_1 = {4, 5, 6, 7};
  std::vector<index_t> expected_shape_1 = {4};

  if (!(check_values(s1, expected_values_1) &&
        s1.shape() == expected_shape_1)) {
    return false;
  }

  // select(1, 2): shape {3}, strides {4}, values 2, 6, 10

  Tensor s2 = base_tensor.select(1, 2);

  std::vector<float> expected_values_2 = {2, 6, 10};
  std::vector<index_t> expected_shape_2 = {3};
  std::vector<index_t> expected_strides_2 = {4};

  if (!(check_values(s2, expected_values_2) && s2.shape() == expected_shape_2 &&
        s2.stride() == expected_strides_2)) {
    return false;
  }

  // select(0, -1): last row, 8..11

  Tensor s3 = base_tensor.select(0, -1);

  std::vector<float> expected_values_3 = {8, 9, 10, 11};

  if (!check_values(s3, expected_values_3)) {
    return false;
  }

  // select(0, 3) throws

  try {
    base_tensor.select(0, 3);
    return false;
  } catch (const std::out_of_range &e) {
  } catch (const std::exception &e) {
    return false;
  }

  // select on a 1-D tensor gives a 0-D tensor (ndim 0, numel 1, readable with
  // {})

  Tensor t = Tensor::arange(5);
  Tensor s5 = t.select(0, 1);

  if (!(s5.ndim() == 0 && s5.numel() == 1 && s5({}) == 1)) {
    return false;
  }

  return true;
}

/*
11. permute

{2, 3, 4} permute({2, 0, 1}): shape {4, 2, 3}, strides {1, 12, 4}
permute({-1, 0, 1}) gives the same as {2, 0, 1}
permute({0, 1}) on 3-D throws (wrong length)
permute({0, 0, 1}) throws (repeat)
*/

static bool test_permute() {

  Tensor base_tensor = Tensor::zeros({2, 3, 4});

  // {2, 3, 4} permute({2, 0, 1}): shape {4, 2, 3}, strides {1, 12, 4}

  Tensor p1 = base_tensor.permute({2, 0, 1});

  std::vector<index_t> expected_shape_1 = {4, 2, 3};
  std::vector<index_t> expected_strides_1 = {1, 12, 4};

  if (!(p1.shape() == expected_shape_1 && p1.stride() == expected_strides_1)) {
    return false;
  }

  // permute({-1, 0, 1}) gives the same as {2, 0, 1}

  Tensor p2 = base_tensor.permute({-1, 0, 1});

  if (!(p2.shape() == expected_shape_1 && p2.stride() == expected_strides_1)) {
    return false;
  }

  // permute({0, 1}) on 3-D throws (wrong length)

  try {
    base_tensor.permute({0, 1});
    return false;
  } catch (const std::invalid_argument &e) {
  } catch (const std::exception &e) {
    return false;
  }

  // permute({0, 0, 1}) throws (repeat)

  try {
    base_tensor.permute({0, 0, 1});
    return false;
  } catch (const std::invalid_argument &e) {
  } catch (const std::exception &e) {
    return false;
  }

  return true;
}

/*
12. view / reshape / flatten

{2, 3} view({3, 2}): strides {2, 1}, values in the same memory order
view({5}) on 6 elements throws
transposed tensor: view throws
from_data({1..6}, {2, 3}) transpose then reshape({6}): reads 1, 4, 2, 5, 3, 6
contiguous tensor: reshape shares memory (write through it, see it in the
original) flatten on {2, 3}: shape {6}
*/

static bool test_view() {

  Tensor base_tensor = Tensor::from_data({1, 2, 3, 4, 5, 6}, {2, 3});

  // {2, 3} view({3, 2}): strides {2, 1}, values in the same memory order

  Tensor viewed = base_tensor.view({3, 2});

  std::vector<index_t> expected_shape = {3, 2};
  std::vector<index_t> expected_strides = {2, 1};
  std::vector<float> expected_values = {1, 2, 3, 4, 5, 6};

  if (!(viewed.shape() == expected_shape &&
        viewed.stride() == expected_strides &&
        check_values(viewed, expected_values))) {
    return false;
  }

  // view({5}) on 6 elements throws

  try {
    base_tensor.view({5});
    return false;
  } catch (const std::invalid_argument &e) {
  } catch (const std::exception &e) {
    return false;
  }

  // transposed tensor: view throws

  try {
    base_tensor.transpose().view({3, 2});
    return false;
  } catch (const std::runtime_error &e) {
  } catch (const std::exception &e) {
    return false;
  }

  return true;
}

static bool test_reshape() {

  Tensor base_tensor = Tensor::from_data({1, 2, 3, 4, 5, 6}, {2, 3});

  // transpose then reshape({6}): reads 1, 4, 2, 5, 3, 6

  Tensor reshaped = base_tensor.transpose().reshape({6});

  std::vector<float> expected_values = {1, 4, 2, 5, 3, 6};

  if (!check_values(reshaped, expected_values)) {
    return false;
  }

  // non-contiguous input: reshape copies, so writes don't reach the original

  reshaped({0}) = 42;
  if (base_tensor({0, 0}) == 42) {
    return false;
  }

  // contiguous tensor: reshape shares memory (write through it, see it in the
  // original)

  Tensor shared = base_tensor.reshape({3, 2});
  shared({2, 1}) = 99;

  if (base_tensor({1, 2}) != 99) {
    return false;
  }

  return true;
}

static bool test_flatten() {

  Tensor base_tensor = Tensor::from_data({1, 2, 3, 4, 5, 6}, {2, 3});

  // flatten on {2, 3}: shape {6}

  Tensor flattened = base_tensor.flatten();

  std::vector<index_t> expected_shape = {6};
  std::vector<float> expected_values = {1, 2, 3, 4, 5, 6};

  if (!(flattened.shape() == expected_shape &&
        check_values(flattened, expected_values))) {
    return false;
  }

  return true;
}

/*
13. expand

{3} expand({4, 3}): shape {4, 3}, strides {0, 1}, every row reads 1, 2, 3
expanded tensor is not contiguous
shared memory: write to the original, see it in every row of the expanded tensor
{4, 1} expand({4, 10}): strides {1, 0}, element {2, 7} reads 3
{4} unsqueeze(1) then expand({4, 10}): element {3, 9} reads 4
{4} expand({4, 10}) throws (shapes line up from the right, 4 vs 10)
{3, 2} expand({3, 4}) throws (dim isn't size 1)
{3, 2} expand({6}) throws (fewer dims)
*/

static bool test_expand() {

  Tensor bias = Tensor::from_data({1, 2, 3}, {3});

  // {3} expand({4, 3}): shape {4, 3}, strides {0, 1}, every row reads 1, 2, 3

  Tensor expanded = bias.expand({4, 3});

  std::vector<index_t> expected_shape = {4, 3};
  std::vector<index_t> expected_strides = {0, 1};
  std::vector<float> expected_values = {1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3};

  if (!(expanded.shape() == expected_shape &&
        expanded.stride() == expected_strides &&
        check_values(expanded, expected_values))) {
    return false;
  }

  // expanded tensor is not contiguous

  if (expanded.is_contiguous()) {
    return false;
  }

  // shared memory: write to the original, see it in every row of the expanded
  // tensor

  bias({1}) = 99;
  for (index_t i = 0; i < 4; i++) {
    if (expanded({i, 1}) != 99) {
      return false;
    }
  }

  // {4, 1} expand({4, 10}): strides {1, 0}, element {2, 7} reads 3

  Tensor column = Tensor::from_data({1, 2, 3, 4}, {4, 1});
  Tensor expanded_column = column.expand({4, 10});

  std::vector<index_t> expected_strides_column = {1, 0};

  if (!(expanded_column.stride() == expected_strides_column &&
        expanded_column({2, 7}) == 3)) {
    return false;
  }

  // {4} unsqueeze(1) then expand({4, 10}): element {3, 9} reads 4

  Tensor v = Tensor::from_data({1, 2, 3, 4}, {4});
  Tensor unsqueezed = v.unsqueeze(1).expand({4, 10});

  if (unsqueezed({3, 9}) != 4) {
    return false;
  }

  // {4} expand({4, 10}) throws (shapes line up from the right, 4 vs 10)

  try {
    v.expand({4, 10});
    return false;
  } catch (const std::invalid_argument &e) {
  } catch (const std::exception &e) {
    return false;
  }

  // {3, 2} expand({3, 4}) throws (dim isn't size 1)

  Tensor m = Tensor::from_data({1, 2, 3, 4, 5, 6}, {3, 2});

  try {
    m.expand({3, 4});
    return false;
  } catch (const std::invalid_argument &e) {
  } catch (const std::exception &e) {
    return false;
  }

  // {3, 2} expand({6}) throws (fewer dims)

  try {
    m.expand({6});
    return false;
  } catch (const std::invalid_argument &e) {
  } catch (const std::exception &e) {
    return false;
  }

  return true;
}

/*
14. item

{1} tensor: item() returns its value
{1, 1} tensor: item() returns its value
0-D tensor from select: item() returns its value
single element reached through narrow (non-zero offset): reads 6
{3, 4} item() throws (more than one element)
*/

static bool test_item() {

  // {1} tensor: item() returns its value

  if (Tensor::from_data({7}, {1}).item() != 7) {
    return false;
  }

  // {1, 1} tensor: item() returns its value

  if (Tensor::from_data({5}, {1, 1}).item() != 5) {
    return false;
  }

  // 0-D tensor from select: item() returns its value

  if (Tensor::arange(5).select(0, 1).item() != 1) {
    return false;
  }

  // single element reached through narrow (non-zero offset): reads 6

  Tensor base_tensor = Tensor::from_data({1, 2, 3, 4, 5, 6}, {2, 3});
  Tensor single = base_tensor.narrow(0, 1, 1).narrow(1, 2, 1);

  if (single.item() != 6) {
    return false;
  }

  // {3, 4} item() throws (more than one element)

  try {
    Tensor::zeros({3, 4}).item();
    return false;
  } catch (const std::runtime_error &e) {
  } catch (const std::exception &e) {
    return false;
  }

  return true;
}

/*
15. Broadcasting

{4, 3} + {3} (bias): shape {4, 3} and values
{4, 3} + {4, 1} (column): shape {4, 3} and values
{4, 1} + {1, 5}: shape {4, 5} and values
{4, 3} ones + 2: shape {4, 3}, every element is 3
{2, 4, 8, 8} + {3, 8} throws std::invalid_argument
*/

static bool test_broadcasting() {
  std::vector<index_t> expected_shape = {4, 3};
  std::vector<float> base_values = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  Tensor base_tensor = Tensor::from_data(base_values, expected_shape);
  Tensor bias = Tensor::from_data({1, 2, 3}, {3});
  Tensor column = Tensor::from_data({1, 2, 3, 4}, {4, 1});

  // {4, 3} + {3} (bias): shape {4, 3} and values
  Tensor added_bias = base_tensor.add(bias);
  std::vector<float> expected_bias = {1, 3, 5, 4, 6, 8, 7, 9, 11, 10, 12, 14};
  if (!(added_bias.shape() == expected_shape &&
        check_values(added_bias, expected_bias))) {
    return false;
  }

  // {4, 3} + {4, 1} (column): shape {4, 3} and values
  Tensor added_column = base_tensor.add(column);
  std::vector<float> expected_column = {1, 2,  3,  5,  6,  7,
                                        9, 10, 11, 13, 14, 15};
  if (!(added_column.shape() == expected_shape &&
        check_values(added_column, expected_column))) {
    return false;
  }

  // {4, 1} + {1, 5}: shape {4, 5} and values
  Tensor row = Tensor::from_data({10, 20, 30, 40, 50}, {1, 5});
  Tensor added_row = column.add(row);
  std::vector<index_t> expected_row_shape = {4, 5};
  std::vector<float> expected_row = {11, 21, 31, 41, 51, 12, 22, 32, 42, 52,
                                     13, 23, 33, 43, 53, 14, 24, 34, 44, 54};
  if (!(added_row.shape() == expected_row_shape &&
        check_values(added_row, expected_row))) {
    return false;
  }

  // {4, 3} ones + 2: shape {4, 3}, every element is 3
  Tensor added_scalar = Tensor::ones(expected_shape).add(2.0f);
  if (!(added_scalar.shape() == expected_shape &&
        check_value(added_scalar, 3))) {
    return false;
  }

  // {2, 4, 8, 8} + {3, 8} throws std::invalid_argument
  try {
    Tensor::zeros({2, 4, 8, 8}).add(Tensor::zeros({3, 8}));
    return false;
  } catch (const std::invalid_argument &e) {
  } catch (const std::exception &e) {
    return false;
  }

  return true;
}

/*
16. Binary operations and arithmetic operators

a.sub(b): values 6, 3
a.mul(b): values 16, 18
a.div(b): values 4, 2
a + b: values 10, 9
a - b: values 6, 3
a * b: values 16, 18
a / b: values 4, 2
-a: values -8, -6
*/

static bool test_arithmetic() {
  Tensor a = Tensor::from_data({8, 6}, {2});
  Tensor b = Tensor::from_data({2, 3}, {2});
  std::vector<float> expected_sub = {6, 3};
  std::vector<float> expected_mul = {16, 18};
  std::vector<float> expected_div = {4, 2};
  std::vector<float> expected_add = {10, 9};
  std::vector<float> expected_neg = {-8, -6};

  // a.sub(b): values 6, 3
  if (!check_values(a.sub(b), expected_sub)) {
    return false;
  }

  // a.mul(b): values 16, 18
  if (!check_values(a.mul(b), expected_mul)) {
    return false;
  }

  // a.div(b): values 4, 2
  if (!check_values(a.div(b), expected_div)) {
    return false;
  }

  // a + b: values 10, 9
  if (!check_values(a + b, expected_add)) {
    return false;
  }

  // a - b: values 6, 3
  if (!check_values(a - b, expected_sub)) {
    return false;
  }

  // a * b: values 16, 18
  if (!check_values(a * b, expected_mul)) {
    return false;
  }

  // a / b: values 4, 2
  if (!check_values(a / b, expected_div)) {
    return false;
  }

  // -a: values -8, -6
  return check_values(-a, expected_neg);
}

/*
17. Unary operations

neg on {-2, 3}: values 2, -3
exp on {0, 1}: values 1, exp(1.0f)
log on {1, 2}: values 0, log(2.0f)
sqrt on {4, 9}: values 2, 3
abs on {-2, 3}: values 2, 3
relu on {-2, 3}: values 0, 3
*/

static bool test_unary() {
  Tensor t = Tensor::from_data({-2, 3}, {2});

  // neg on {-2, 3}: values 2, -3
  std::vector<float> expected_neg = {2, -3};
  if (!check_values(t.neg(), expected_neg)) {
    return false;
  }

  // exp on {0, 1}: values 1, exp(1.0f)
  std::vector<float> expected_exp = {1, std::exp(1.0f)};
  if (!check_values(Tensor::from_data({0, 1}, {2}).exp(), expected_exp)) {
    return false;
  }

  // log on {1, 2}: values 0, log(2.0f)
  std::vector<float> expected_log = {0, std::log(2.0f)};
  if (!check_values(Tensor::from_data({1, 2}, {2}).log(), expected_log)) {
    return false;
  }

  // sqrt on {4, 9}: values 2, 3
  std::vector<float> expected_positive = {2, 3};
  if (!check_values(Tensor::from_data({4, 9}, {2}).sqrt(), expected_positive)) {
    return false;
  }

  // abs on {-2, 3}: values 2, 3
  if (!check_values(t.abs(), expected_positive)) {
    return false;
  }

  // relu on {-2, 3}: values 0, 3
  std::vector<float> expected_relu = {0, 3};
  return check_values(t.relu(), expected_relu);
}

/*
18. Reductions

sum() == 21
sum(1): values 6, 15
sum(0): values 5, 7, 9
sum(1, true): shape {2, 1}
mean() == 3.5
max() == 6
max(0): values 4, 5, 6
argmax(1): values 2, 2
*/

static bool test_max_empty_tensor() {
  auto rejects_empty = [](auto reduce) {
    try {
      reduce();
    } catch (const std::invalid_argument &) {
      return true;
    }
    return false;
  };
  Tensor t = Tensor::zeros({2, 0});
  return rejects_empty([&] { t.max(); }) &&
         rejects_empty([&] { t.argmax(); }) &&
         rejects_empty([&] { t.max(-1); }) &&
         rejects_empty([&] { t.argmax(1, true); }) && t.max(0).numel() == 0 &&
         t.argmax(0).numel() == 0;
}

static bool test_reductions() {
  Tensor t = Tensor::from_data({1, 2, 3, 4, 5, 6}, {2, 3});

  // sum() == 21
  if (t.sum().item() != 21) {
    return false;
  }

  // sum(1): values 6, 15
  std::vector<float> expected_sum_1 = {6, 15};
  if (!check_values(t.sum(1), expected_sum_1)) {
    return false;
  }

  // sum(0): values 5, 7, 9
  std::vector<float> expected_sum_0 = {5, 7, 9};
  if (!check_values(t.sum(0), expected_sum_0)) {
    return false;
  }

  // sum(1, true): shape {2, 1}
  std::vector<index_t> expected_shape = {2, 1};
  if (t.sum(1, true).shape() != expected_shape) {
    return false;
  }

  // mean() == 3.5
  if (t.mean().item() != 3.5f) {
    return false;
  }

  // max() == 6
  if (t.max().item() != 6) {
    return false;
  }

  // max(0): values 4, 5, 6
  std::vector<float> expected_max = {4, 5, 6};
  if (!check_values(t.max(0), expected_max)) {
    return false;
  }

  // argmax(1): values 2, 2
  std::vector<float> expected_argmax = {2, 2};
  return check_values(t.argmax(1), expected_argmax);
}

// 19. matmul

static bool check_matmul(const Tensor &a, const Tensor &b,
                         const std::vector<index_t> &shape,
                         const std::vector<float> &values) {
  auto matches = [&](const Tensor &result) {
    return result.shape() == shape && check_values(result, values);
  };
  if (!matches(a.matmul(b))) {
    return false;
  }
  for (Kernel kernel : {Kernel::Naive, Kernel::IKJ, Kernel::Blocked}) {
    auto [result, timings] = a.benchmark_matmul(b, kernel);
    if (!matches(result)) {
      return false;
    }
  }
  return true;
}

static bool test_narrow_large_length() {
  try {
    Tensor::zeros({2}).narrow(0, 1, std::numeric_limits<index_t>::max());
  } catch (const std::out_of_range &) {
    return true;
  }
  return false;
}

static bool test_negative_dimensions() {
  try {
    Tensor::zeros({-2, -3});
    return false;
  } catch (const std::invalid_argument &) {
  }
  try {
    Tensor::ones({1}).expand({-1});
  } catch (const std::invalid_argument &) {
    return true;
  }
  return false;
}

static bool test_empty_blocked_matmul() {
  const auto limit = std::numeric_limits<index_t>::max();
  Tensor a = Tensor::zeros({limit, 0});
  Tensor b = Tensor::zeros({0, 0});
  auto [result, times] =
      a.benchmark_matmul(b, Kernel::Blocked, {.block_size = limit - 1});
  return result.shape() == std::vector<index_t>{limit, 0};
}

static bool test_empty_slice_offset_overflow() {
  const auto limit = std::numeric_limits<index_t>::max();
  Tensor t = Tensor::zeros({0, limit, 1}).narrow(1, limit, 0);
  try {
    t.narrow(2, 1, 0);
  } catch (const std::overflow_error &) {
    return true;
  }
  return false;
}

static bool test_global_argmax() {
  Tensor t = Tensor::from_data({1, 9, 9, 2, 3, 4}, {2, 3});
  return t.argmax().ndim() == 0 && t.argmax().item() == 1 &&
         t.transpose().argmax().item() == 2;
}

static bool test_shape_product_overflow() {
  const index_t large = index_t{1} << 32;
  auto rejects = [](auto operation) {
    try {
      operation();
    } catch (const std::overflow_error &) {
      return true;
    }
    return false;
  };
  return rejects([&] { Tensor::zeros({large, large}); }) &&
         rejects([&] { Tensor::ones({}).expand({large, large}); }) &&
         rejects([&] { Tensor::zeros({0, large, large}); });
}

static bool test_large_numel() {
  return Tensor::numel({100000, 100000}) == 10000000000LL;
}

static bool test_contiguous_shares_storage() {
  Tensor a = Tensor::zeros({2, 1, 3});
  Tensor b = a.contiguous();
  b({1, 0, 2}) = 7;
  return a({1, 0, 2}) == 7 && Tensor::zeros({0, 3}).is_contiguous();
}

static bool test_matmul_contiguous_offsets() {
  Tensor a = Tensor::arange(6).reshape({3, 2}).narrow(0, 1, 2);
  Tensor b = Tensor::arange(8).reshape({2, 2, 2}).select(0, 1);
  return a.is_contiguous() && a.offset() == 2 && b.is_contiguous() &&
         b.offset() == 4 && check_matmul(a, b, {2, 2}, {26, 31, 46, 55});
}

static bool test_matmul_empty_batch_broadcast() {
  Tensor a = Tensor::zeros({0, 2, 3});
  Tensor b = Tensor::ones({1, 3, 4});
  return check_matmul(a, b, {0, 2, 4}, {});
}

static bool test_matmul_2d_all_kernels() {
  Tensor a = Tensor::from_data({1, 2, 3, 4}, {2, 2});
  Tensor b = Tensor::from_data({5, 6, 7, 8}, {2, 2});
  return check_matmul(a, b, {2, 2}, {19, 22, 43, 50});
}

static bool test_matmul_non_square() {
  Tensor a = Tensor::from_data({1, 2, 3, 4, 5, 6}, {2, 3});
  Tensor b = Tensor::arange(12).reshape({3, 4});
  return check_matmul(a, b, {2, 4}, {32, 38, 44, 50, 68, 83, 98, 113});
}

static bool test_matmul_batched() {
  Tensor a = Tensor::arange(8).reshape({2, 2, 2});
  Tensor b = Tensor::from_data({1, 2, 3, 4}, {2, 2, 1});
  return check_matmul(a, b, {2, 2, 1}, {2, 8, 32, 46});
}

static bool test_matmul_broadcast_batches() {
  Tensor a = Tensor::from_data({1, 2, 3, 4}, {2, 1, 1, 2});
  Tensor b = Tensor::from_data({1, 0, 0, 1, 2, -1}, {1, 3, 2, 1});
  return check_matmul(a, b, {2, 3, 1, 1}, {1, 2, 0, 3, 4, 2});
}

static bool test_matmul_singleton() {
  return check_matmul(Tensor::full({1, 1}, -3), Tensor::full({1, 1}, 2), {1, 1},
                      {-6});
}

static bool test_matmul_outer_product() {
  Tensor a = Tensor::from_data({2, -3}, {2, 1});
  Tensor b = Tensor::from_data({4, 5}, {1, 2});
  return check_matmul(a, b, {2, 2}, {8, 10, -12, -15});
}

static bool test_matmul_non_contiguous() {
  Tensor a = Tensor::arange(6).reshape({3, 2}).transpose();
  Tensor b = Tensor::arange(9).reshape({3, 3}).narrow(1, 1, 2);
  return !a.is_contiguous() && !b.is_contiguous() &&
         check_matmul(a, b, {2, 2}, {36, 42, 48, 57});
}

static bool rejects_matmul(const Tensor &a, const Tensor &b) {
  try {
    a.matmul(b);
  } catch (const std::invalid_argument &) {
    return true;
  }
  return false;
}

static bool test_matmul_mismatched_shapes() {
  return rejects_matmul(Tensor({2, 3}), Tensor({4, 2})) &&
         rejects_matmul(Tensor({2, 3, 4}), Tensor({3, 4, 2})) &&
         rejects_matmul(Tensor({2}), Tensor({2, 2})) &&
         rejects_matmul(Tensor({2, 2}), Tensor({2}));
}

// 20. elementwise walks over strided, offset, empty and broadcast inputs

// Reads through select/item, so the checks don't depend on contiguous().
static void read_values(const Tensor &t, std::vector<float> &out) {
  if (t.ndim() == 0) {
    out.push_back(t.item());
    return;
  }
  for (index_t i = 0; i < t.shape()[0]; i++) {
    read_values(t.select(0, i), out);
  }
}

static bool reads(const Tensor &t, const std::vector<index_t> &shape,
                  const std::vector<float> &expected) {
  std::vector<float> values;
  read_values(t, values);
  return t.shape() == shape && values == expected;
}

static bool test_walk_scalar() {
  Tensor t = Tensor::arange(5).select(0, 3); // 0-D, offset 3
  return reads(t.contiguous(), {}, {3}) && reads(t.sum(), {}, {3}) &&
         reads(t.max(), {}, {3}) && reads(t.neg(), {}, {-3}) &&
         reads(t.add(t), {}, {6});
}

static bool test_walk_transposed() {
  Tensor t = Tensor::from_data({1, 2, 3, 4, 5, 6}, {2, 3}).transpose();
  // float addition is order dependent: logical order gives 1, memory order 2
  Tensor order = Tensor::from_data({1e8f, -1e8f, 1, 1}, {2, 2}).transpose();
  return reads(t.contiguous(), {3, 2}, {1, 4, 2, 5, 3, 6}) &&
         reads(t.sum(), {}, {21}) && reads(order.sum(), {}, {1}) &&
         reads(t.max(), {}, {6}) &&
         reads(t.neg(), {3, 2}, {-1, -4, -2, -5, -3, -6}) &&
         reads(t.add(t), {3, 2}, {2, 8, 4, 10, 6, 12});
}

static bool test_walk_narrowed() {
  // large values outside the slice show up if the offset is ignored
  Tensor base = Tensor::from_data(
      {100, 100, 100, 100, 100, -4, -3, 100, 100, -2, -1, 100}, {3, 4});
  Tensor t = base.narrow(0, 1, 2).narrow(1, 1, 2); // offset 5
  return reads(t.contiguous(), {2, 2}, {-4, -3, -2, -1}) &&
         reads(t.sum(), {}, {-10}) && reads(t.max(), {}, {-1}) &&
         reads(t.neg(), {2, 2}, {4, 3, 2, 1}) &&
         reads(t.add(t), {2, 2}, {-8, -6, -4, -2});
}

static bool test_walk_empty() {
  // offset 6 is one past the end of the storage
  Tensor t = Tensor::zeros({2, 3}).narrow(0, 2, 0);
  Tensor u = Tensor::zeros({2, 3}).narrow(1, 3, 0); // not contiguous
  try {
    t.max();
    return false;
  } catch (const std::invalid_argument &) {
  }
  return reads(t.contiguous(), {0, 3}, {}) && reads(t.sum(), {}, {0}) &&
         reads(t.neg(), {0, 3}, {}) && reads(t.add(t), {0, 3}, {}) &&
         reads(u.contiguous(), {2, 0}, {}) && reads(u.sum(), {}, {0}) &&
         reads(u.neg(), {2, 0}, {}) && reads(u.add(u), {2, 0}, {});
}

static bool test_walk_broadcast() {
  Tensor base = Tensor::arange(6).reshape({2, 3});
  Tensor column = base.narrow(1, 1, 1);           // {2, 1}: 1, 4
  Tensor row = base.narrow(0, 1, 1);              // {1, 3}: 3, 4, 5
  Tensor wide = column.expand({2, 3});            // 1 1 1 4 4 4
  Tensor scalar = Tensor::arange(5).select(0, 2); // 0-D, offset 2
  return reads(column.add(row), {2, 3}, {4, 5, 6, 7, 8, 9}) &&
         reads(row.sub(column), {2, 3}, {2, 3, 4, -1, 0, 1}) &&
         reads(base.transpose().mul(scalar), {3, 2}, {0, 6, 2, 8, 4, 10}) &&
         reads(wide.contiguous(), {2, 3}, {1, 1, 1, 4, 4, 4}) &&
         reads(wide.sum(), {}, {15}) && reads(wide.max(), {}, {4}) &&
         reads(wide.neg(), {2, 3}, {-1, -1, -1, -4, -4, -4});
}

// main
int main() {
  // Run the individual tests
  struct Test {
    const char *name;
    bool (*run)();
  };

  const Test tests[] = {
      {"test_construction", test_construction},
      {"test_factories", test_factories},
      {"test_element_access", test_element_access},
      {"test_transposition", test_transposition},
      {"test_contiguous", test_contiguous},
      {"test_fill", test_fill},
      {"test_random_same_seed", test_random_same_seed},
      {"test_random_different_seed", test_random_different_seed},
      {"test_rand_range", test_rand_range},
      {"test_randn_mean", test_randn_mean},
      {"test_squeeze_unsqueeze", test_squeeze_unsqueeze},
      {"test_narrow", test_narrow},
      {"test_select", test_select},
      {"test_permute", test_permute},
      {"test_view", test_view},
      {"test_reshape", test_reshape},
      {"test_flatten", test_flatten},
      {"test_expand", test_expand},
      {"test_item", test_item},
      {"test_broadcasting", test_broadcasting},
      {"test_arithmetic", test_arithmetic},
      {"test_unary", test_unary},
      {"test_reductions", test_reductions},
      {"test_max_empty_tensor", test_max_empty_tensor},
      {"test_narrow_large_length", test_narrow_large_length},
      {"test_negative_dimensions", test_negative_dimensions},
      {"test_empty_blocked_matmul", test_empty_blocked_matmul},
      {"test_empty_slice_offset_overflow", test_empty_slice_offset_overflow},
      {"test_global_argmax", test_global_argmax},
      {"test_shape_product_overflow", test_shape_product_overflow},
      {"test_large_numel", test_large_numel},
      {"test_contiguous_shares_storage", test_contiguous_shares_storage},
      {"test_matmul_contiguous_offsets", test_matmul_contiguous_offsets},
      {"test_matmul_empty_batch_broadcast", test_matmul_empty_batch_broadcast},
      {"test_matmul_2d_all_kernels", test_matmul_2d_all_kernels},
      {"test_matmul_non_square", test_matmul_non_square},
      {"test_matmul_batched", test_matmul_batched},
      {"test_matmul_broadcast_batches", test_matmul_broadcast_batches},
      {"test_matmul_singleton", test_matmul_singleton},
      {"test_matmul_outer_product", test_matmul_outer_product},
      {"test_matmul_non_contiguous", test_matmul_non_contiguous},
      {"test_matmul_mismatched_shapes", test_matmul_mismatched_shapes},
      {"test_walk_scalar", test_walk_scalar},
      {"test_walk_transposed", test_walk_transposed},
      {"test_walk_narrowed", test_walk_narrowed},
      {"test_walk_empty", test_walk_empty},
      {"test_walk_broadcast", test_walk_broadcast}};

  int failures = 0;
  for (const Test &test : tests) {
    bool passed = false;
    try {
      passed = test.run();
    } catch (const std::exception &e) {
      std::fprintf(stderr, "%s threw unexpectedly: %s\n", test.name, e.what());
    }
    std::printf("%s: %s\n", test.name, passed ? "PASS" : "FAIL");
    if (!passed)
      failures++;
  }

  // Return 1 if any failed
  // Otherwise return 0
  return failures == 0 ? 0 : 1;
}
