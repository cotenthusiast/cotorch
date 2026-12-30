#include "cotorch/tensor.hpp"
#include <limits>
#include <list>
#include <pybind11/operators.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <sstream>

namespace py = pybind11;
using namespace pybind11::literals;
using cotorch::index_t;
using cotorch::Kernel;
using cotorch::KernelOptions;
using cotorch::NoGrad;
using cotorch::Tensor;
using Shape = std::vector<index_t>;

namespace {
Shape tuple_index(const py::tuple &idx) {
  try {
    return idx.cast<Shape>();
  } catch (const py::cast_error &) {
    throw py::type_error("expected a tuple of integer indices");
  }
}

py::buffer_info export_buffer(Tensor &t) {
  constexpr index_t max_elements =
      std::numeric_limits<py::ssize_t>::max() / index_t(sizeof(float));
  if (t.numel() > max_elements)
    throw std::overflow_error("byte length exceeds buffer range");
  auto shape = t.shape();
  auto strides = t.stride();
  for (auto &stride : strides) {
    if (stride > max_elements)
      throw std::overflow_error("byte stride exceeds buffer range");
    stride *= sizeof(float);
  }
  // A buffer holds its exporter, and the exporting Tensor owns shared storage.
  // Empty buffers still need a non-null address for some consumers.
  static float empty;
  return py::buffer_info(t.numel() ? t.data() : &empty, shape, strides);
}

Tensor from_buffer(py::buffer source) {
  auto view = py::memoryview(source);
  Py_buffer *buffer = PyMemoryView_GET_BUFFER(view.ptr());
  Shape shape;
  for (index_t i = 0; i < buffer->ndim; ++i)
    shape.push_back(buffer->shape[i]);
  std::string format(buffer->format);
  if (format == "f" || format == "@f" || format == "=f") {
    Tensor result = Tensor::zeros(shape);
    if (buffer->len &&
        PyBuffer_ToContiguous(result.data(), buffer, buffer->len, 'C') < 0)
      throw py::error_already_set();
    return result;
  }

  // Native long double has no corresponding Python struct format.
  if ((format == "g" || format == "@g") &&
      buffer->itemsize == sizeof(long double)) {
    std::vector<long double> data(
        static_cast<std::size_t>(Tensor::numel(shape)));
    if (buffer->len &&
        PyBuffer_ToContiguous(data.data(), buffer, buffer->len, 'C') < 0)
      throw py::error_already_set();
    return Tensor::from_data(std::vector<float>(data.begin(), data.end()),
                             shape);
  }

  // struct handles byte order and unaligned real numeric data without NumPy.
  const auto code = format.find_first_not_of("@=<>!");
  if (code == std::string::npos || code + 1 != format.size() ||
      std::string("?bBhHiIlLqQnNefd").find(format[code]) == std::string::npos)
    throw py::type_error("from_buffer expects real numeric elements");
  auto unpack = py::module_::import("struct").attr("iter_unpack");
  std::vector<float> values;
  values.reserve(static_cast<std::size_t>(Tensor::numel(shape)));
  for (auto row : unpack(format, view.attr("tobytes")()))
    values.push_back(py::cast<float>(row[py::int_(0)]));
  return Tensor::from_data(std::move(values), shape);
}

auto benchmark(const Tensor &a, const Tensor &b, Kernel kernel,
               index_t block_size) {
  return a.benchmark_matmul(b, kernel, KernelOptions{block_size});
}

// Python's `with` needs a guard it can start and stop. The list lets one object
// be entered again while it is already active.
struct PyNoGrad {
  std::list<NoGrad> guards;
};
} // namespace

PYBIND11_MODULE(_core, m) {
  py::enum_<Kernel> kernel(m, "Kernel");
#define COTORCH_KERNEL(name, function) kernel.value(#name, Kernel::name);
#include "cotorch/kernels.def"
#undef COTORCH_KERNEL

  constexpr auto block_size = KernelOptions{}.block_size;
  m.attr("DEFAULT_BLOCK_SIZE") = block_size;

  py::class_<Tensor> t(m, "Tensor", py::buffer_protocol());
  t.def_buffer(export_buffer)
      .def(py::init<Shape>(), "shape"_a)
      .def_property_readonly("shape", &Tensor::shape)
      .def_property_readonly("stride", &Tensor::stride)
      .def_property_readonly("offset", &Tensor::offset)
      .def_property_readonly("ndim", &Tensor::ndim)
      .def_property_readonly("numel",
                             py::overload_cast<>(&Tensor::numel, py::const_))
      .def("transpose", &Tensor::transpose, "dim1"_a = -1, "dim2"_a = -2)
      .def("unsqueeze", &Tensor::unsqueeze, "dim"_a)
      .def("squeeze", py::overload_cast<>(&Tensor::squeeze, py::const_))
      .def("squeeze", py::overload_cast<index_t>(&Tensor::squeeze, py::const_),
           "dim"_a)
      .def("narrow", &Tensor::narrow, "dim"_a, "start"_a, "length"_a)
      .def("select", &Tensor::select, "dim"_a, "index"_a)
      .def("permute", &Tensor::permute, "dims"_a)
      .def("view", &Tensor::view, "shape"_a)
      .def("reshape", &Tensor::reshape, "shape"_a)
      .def("flatten", &Tensor::flatten)
      .def("expand", &Tensor::expand, "shape"_a)
      .def("contiguous", &Tensor::contiguous)
      .def("is_contiguous", &Tensor::is_contiguous)
      .def("__getitem__",
           [](const Tensor &x, py::tuple idx) { return x(tuple_index(idx)); })
      .def("__setitem__",
           [](Tensor &x, py::tuple idx, float v) { x(tuple_index(idx)) = v; })
      .def("fill", &Tensor::fill, "value"_a,
           py::return_value_policy::reference_internal)
      .def("item", &Tensor::item)
      .def("__repr__", [](const Tensor &x) {
        std::ostringstream out;
        out << x;
        return out.str();
      });

  t.def("add", py::overload_cast<const Tensor &>(&Tensor::add, py::const_))
      .def("add", py::overload_cast<float>(&Tensor::add, py::const_))
      .def("sub", py::overload_cast<const Tensor &>(&Tensor::sub, py::const_))
      .def("sub", py::overload_cast<float>(&Tensor::sub, py::const_))
      .def("mul", py::overload_cast<const Tensor &>(&Tensor::mul, py::const_))
      .def("mul", py::overload_cast<float>(&Tensor::mul, py::const_))
      .def("div", py::overload_cast<const Tensor &>(&Tensor::div, py::const_))
      .def("div", py::overload_cast<float>(&Tensor::div, py::const_))
      .def(py::self + py::self)
      .def(py::self + float())
      .def(float() + py::self)
      .def(py::self - py::self)
      .def(py::self -= py::self)
      .def(py::self - float())
      .def(float() - py::self)
      .def(py::self * py::self)
      .def(py::self * float())
      .def(float() * py::self)
      .def(py::self / py::self)
      .def(py::self / float())
      .def(float() / py::self)
      .def(-py::self)
      .def("neg", &Tensor::neg)
      .def("exp", &Tensor::exp)
      .def("log", &Tensor::log)
      .def("sqrt", &Tensor::sqrt)
      .def("abs", &Tensor::abs)
      .def("relu", &Tensor::relu);

  t.def("sum", py::overload_cast<>(&Tensor::sum, py::const_))
      .def("sum", py::overload_cast<index_t, bool>(&Tensor::sum, py::const_),
           "dim"_a, "keepdim"_a = false)
      .def("mean", py::overload_cast<>(&Tensor::mean, py::const_))
      .def("mean", py::overload_cast<index_t, bool>(&Tensor::mean, py::const_),
           "dim"_a, "keepdim"_a = false)
      .def("max", py::overload_cast<>(&Tensor::max, py::const_))
      .def("max", py::overload_cast<index_t, bool>(&Tensor::max, py::const_),
           "dim"_a, "keepdim"_a = false)
      .def("argmax", py::overload_cast<>(&Tensor::argmax, py::const_))
      .def("argmax",
           py::overload_cast<index_t, bool>(&Tensor::argmax, py::const_),
           "dim"_a, "keepdim"_a = false)
      .def("matmul", &Tensor::matmul, "other"_a)
      .def("__matmul__", &Tensor::matmul, py::is_operator())
      .def_property("requires_grad", &Tensor::requires_grad,
                    &Tensor::set_requires_grad)
      .def_property_readonly("grad", &Tensor::grad)
      .def("backward", &Tensor::backward)
      .def("zero_grad", &Tensor::zero_grad)
      .def("detach", &Tensor::detach)
      .def("benchmark_matmul", benchmark, "other"_a, "kernel"_a,
           "block_size"_a = block_size);

  py::class_<PyNoGrad>(m, "no_grad")
      .def(py::init<>())
      .def("__enter__", [](PyNoGrad &self) { self.guards.emplace_back(); })
      .def("__exit__", [](PyNoGrad &self, const py::args &) {
        if (!self.guards.empty())
          self.guards.pop_back();
      });

  m.def("zeros", &Tensor::zeros, "shape"_a);
  m.def("ones", &Tensor::ones, "shape"_a);
  m.def("full", &Tensor::full, "shape"_a, "value"_a);
  m.def("arange", &Tensor::arange, "n"_a);
  m.def("from_data", &Tensor::from_data, "values"_a, "shape"_a);
  m.def("from_buffer", from_buffer, "source"_a);
  m.def("rand", &Tensor::rand, "shape"_a, "low"_a = 0.f, "high"_a = 1.f);
  m.def("randn", &Tensor::randn, "shape"_a, "mean"_a = 0.f, "stddev"_a = 1.f);
  m.def("manual_seed", &Tensor::manual_seed, "seed"_a);
  m.def(
      "matmul", [](const Tensor &a, const Tensor &b) { return a.matmul(b); },
      "a"_a, "b"_a);
  m.def("benchmark_matmul", benchmark, "a"_a, "b"_a, "kernel"_a,
        "block_size"_a = block_size);
}
