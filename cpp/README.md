# Native code

The C++ tensor, autograd and matmul code lives here and builds independently of Python.

- `CMakeLists.txt`: the native build; sets the C++ standard, warnings and a Release default.
- `include/cotorch/` and `src/`: headers and sources.
- `bindings.cpp`: the pybind11 Python bindings, built by the top-level `CMakeLists.txt`.
- `tests/`: plain executables run through CTest. `toolchain_smoke` only checks the toolchain.

Build and test:

    cmake -S cpp -B cpp/build
    cmake --build cpp/build
    ctest --test-dir cpp/build --output-on-failure

Kernels take raw pointers and integers, never Python objects.
