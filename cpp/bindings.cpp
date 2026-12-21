#include "cotorch/matmul.hpp"
#include <pybind11/pybind11.h>

namespace py = pybind11;

PYBIND11_MODULE(_core, m) {
  // One .value() per line of kernels.def.
  py::enum_<cotorch::kernels::Kernel> kernel(m, "Kernel");
#define COTORCH_KERNEL(name, function) \
  kernel.value(#name, cotorch::kernels::Kernel::name);
#include "cotorch/kernels.def"
#undef COTORCH_KERNEL

  // Lets Python record the block size it ran with, without hard-coding 64.
  m.attr("DEFAULT_BLOCK_SIZE") = cotorch::kernels::KernelOptions{}.block_size;
}
