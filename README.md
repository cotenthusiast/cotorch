# CoTorch

CoTorch is an experimental machine learning framework with a C++ core
and Python bindings, built from scratch.

Having trained a transformer in PyTorch, I wanted to understand what it
would take to build the machinery underneath it. The longer-term goal is
to reproduce Amadeus (https://github.com/cotenthusiast/amadeus-counterpoint),
my 77.8M-parameter chess transformer, using this framework.

## Status

Float32 tensors support views, broadcasting, elementwise operations, reductions
and matrix multiplication. Use `cotorch.from_buffer(array)` to copy data from
NumPy and `numpy.asarray(tensor)` to view tensor data.

Next steps are reverse-mode autograd, then training a small neural network.

## Build and test

Use Python 3.12 or later in a virtual environment, CMake 3.20 or later and a
C++20 compiler. Run from the repository root.

```sh
cmake -S cpp -B cpp/build
cmake --build cpp/build -j4
ctest --test-dir cpp/build --output-on-failure
python -m pip install ".[dev]"
python -m pytest -v
```

The default build is Release without `-march=native`. To rebuild the Python
extension with the benchmark flags on GCC, run the following after installation.

```sh
python -m pip install --force-reinstall --no-deps \
  -Ccmake.define.CMAKE_CXX_FLAGS_RELEASE="-O3 -march=native -DNDEBUG" \
  -Cbuild-dir=build/native .
python -m pytest -q
```

## Matrix multiplication

Single-threaded float32 on an AMD Ryzen AI 7 350 with `-march=native`.
Throughput ratios use pooled medians from two passes.

| Square matrix size | IKJ vs naïve | IKJ as % of NumPy |
|---:|---:|---:|
| 256 | 12.99× | 27.30% |
| 512 | 22.98× | 29.62% |
| 1024 | 68.03× | 26.98% |
| 2048 | 69.69× | 19.85% |

At 1024, IKJ reaches 38.3 GFLOP/s (pooled median). A cache-blocked kernel
is also included, but it's currently slower than IKJ at every size tested.

At 1024, IKJ ran 80.06× and 59.08× faster than naïve in the two passes.
CoTorch excludes output allocation from timing. NumPy includes it.
See the [benchmark method and results](benchmarks/results/cv-20261222/SUMMARY.md).

## License

[MIT](LICENSE)
