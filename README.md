# CoTorch

CoTorch is an experimental machine learning framework with a C++ core
and Python bindings, built from scratch.

Having trained a transformer in PyTorch, I wanted to understand what it
would take to build the machinery underneath it. The longer-term goal is
to reproduce Amadeus (https://github.com/cotenthusiast/amadeus-counterpoint),
my 77.8M-parameter chess transformer, using this framework.

## Install

```sh
pip install cotorch
```

PyPI only has the source, so this compiles CoTorch on your machine. You need
Python 3.12 or later and a C++20 compiler.

For faster matrix multiplication, build for your own CPU. This build may not
run on a different CPU.

```sh
CXXFLAGS="-march=native" pip install --no-cache-dir --force-reinstall cotorch
```

## OpenBLAS

There is an optional matmul kernel that calls OpenBLAS, for comparison with
CoTorch's own. It is off by default. To include it, build with OpenBLAS and its
headers already on your machine.

```sh
sudo dnf install openblas-devel        # Fedora
sudo apt-get install libopenblas-dev   # Ubuntu

pip install --no-cache-dir --force-reinstall cotorch \
  -C cmake.define.COTORCH_USE_OPENBLAS=ON
```

Choose the kernel with `benchmark_matmul`, which returns the product and the
times in milliseconds. `@` and `matmul` still use CoTorch's default kernel.

```python
import cotorch as ct

a = ct.rand([1024, 1024])
b = ct.rand([1024, 1024])
x, times = ct.benchmark_matmul(a, b, ct.Kernel.OpenBLAS)
print(times["kernel"])
```

CoTorch's kernels are single-threaded, so for a fair comparison set
`OPENBLAS_NUM_THREADS=1` before Python starts.

```sh
OPENBLAS_NUM_THREADS=1 python your_script.py
```

The build links `libopenblas`. On Fedora that is the serial build, which only
ever uses one thread. On Ubuntu it is usually multithreaded.

## Autograd

```python
import cotorch as ct

x = ct.from_data([1.0, -2.0, 3.0], [3])
x.requires_grad = True

y = (x * x).sum()
y.backward()

print(y.item())  # 14.0
print(x.grad)  # [2, -4, 6]
```

## Status

Float32 tensors support views, broadcasting, elementwise operations, reductions
and matrix multiplication. Use `cotorch.from_buffer(array)` to copy data from
NumPy and `numpy.asarray(tensor)` to view tensor data.

Reverse-mode autograd works for these operations:

- `+`, `-`, `*` and `/`, between tensors (with broadcasting) or with a number
- negation, `exp()`, `log()`, `sqrt()`, `abs()` and `relu()`
- `sum()`, `mean()` and `max()`, over all elements or along a dimension
- matrix multiplication (`@` or `matmul`), including batches
- `transpose`, `permute`, `reshape`, `view`, `flatten`, `squeeze`,
  `unsqueeze`, `narrow`, `select`, `expand` and `contiguous`

Gradients add up until you call `zero_grad()`. Calling `backward()` twice on the
same graph raises an error, so run the forward pass again first. In-place
changes (`-=`, `fill` and item assignment) are not tracked.

`with cotorch.no_grad():` turns recording off, and `x.detach()` returns a tensor
that shares the data of `x` but passes no gradient back.

## Training

`cotorch.functional` has `softmax` and `cross_entropy`, which takes one-hot
targets. `cotorch.optim` has `Adam` and `SGD`. This learns XOR:

```python
import cotorch as ct
from cotorch.functional import cross_entropy
from cotorch.optim import Adam

ct.manual_seed(0)
x = ct.from_data([0, 0, 0, 1, 1, 0, 1, 1], [4, 2])  # XOR inputs
y = ct.from_data([1, 0, 0, 1, 0, 1, 1, 0], [4, 2])  # one-hot targets

w1, b1 = ct.randn([2, 8]), ct.zeros([1, 8])
w2, b2 = ct.randn([8, 2]), ct.zeros([1, 2])
weights = [w1, b1, w2, b2]
for w in weights:
    w.requires_grad = True

optimizer = Adam(weights, lr=0.05)
for step in range(201):
    optimizer.zero_grad()
    loss = cross_entropy((x @ w1 + b1).relu() @ w2 + b2, y)
    loss.backward()
    optimizer.step()
    if step % 100 == 0:
        print(step, loss.item())

with ct.no_grad():
    logits = (x @ w1 + b1).relu() @ w2 + b2
print(logits.argmax(1))
```

The last line prints `[0, 1, 1, 0]`.

[corollary](https://github.com/cotenthusiast/corollary) uses CoTorch to train a
784-128-10 network on Fashion-MNIST to 89.0% validation accuracy.

The next step is a small transformer in corollary.

## Training speed

One training step of a 784-128-10 network (batch 32, squared error, SGD) on
random data of the same shape as Fashion-MNIST:

| Version | Time per step |
|---|---:|
| 0.1.0 | 24.70 ms |
| 0.2.0 | 0.94 ms |

That is about 26× faster, with the same final loss. Each time is the median of
3 runs of 300 steps on a laptop with an AMD Ryzen AI 7 350, pinned to one core,
using the default build (no `-march=native`), GCC 15.3.1 and Python 3.14.7 on
Fedora 43.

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

To include the OpenBLAS kernel, add `-DCOTORCH_USE_OPENBLAS=ON` to the first
`cmake` command and `-C cmake.define.COTORCH_USE_OPENBLAS=ON` to `pip install`.

The default build is Release without `-march=native`. To rebuild the Python
extension with the benchmark flags on GCC, run the following after installation.

```sh
CXXFLAGS="-march=native" python -m pip install --no-cache-dir \
  --force-reinstall --no-deps .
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
See the [benchmark method and results](https://github.com/cotenthusiast/cotorch/blob/main/benchmarks/results/cv-20261222/SUMMARY.md).

## License

[MIT](https://github.com/cotenthusiast/cotorch/blob/main/LICENSE)
