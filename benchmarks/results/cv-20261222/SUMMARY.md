# Matmul benchmark, 22 December 2026

At 1024 × 1024, IKJ reached **38.28 GFLOP/s**, **68.03×** the throughput of naïve
matmul. The two passes gave 80.06× and 59.08×. Blocked was slower than IKJ at
every size in both passes.

The [25 November results](../2026-11-25/SUMMARY.md) used the older nested-vector
implementation, so the two runs aren't directly comparable.

## Machine and build

- CoTorch `05b590ac3613de42aa4983bd769f150dae25c8af`, GCC 15.3.1 (Red Hat 15.3.1-1).
- Fedora 43 Workstation, Linux 7.2.8-100.fc43.x86_64, 15,444,228 KiB usable RAM.
- AMD Ryzen AI 7 350, four performance and four compact cores, 16 hardware threads.
  Each core has 48 KiB L1 data, 32 KiB L1 instruction and 1 MiB L2. Shared L3 is 16 MiB.
- AC power, performance profile and governor, turbo on. Pinned to CPU 2 with
  `taskset -c 2`, SMT sibling 10 offline. Peak sampled CPU temperature was 85.1°C.
- NumPy 2.5.4 with OpenBLAS 0.3.34.106.0.

All three kernels used the same flags within each build. The full passes used native Release.

| Build | Kernel compiler flags |
|---|---|
| Release | `-O3 -DNDEBUG -std=c++20 -fPIC -Wall -Wextra -Wpedantic` |
| Native Release | `-O3 -march=native -DNDEBUG -std=c++20 -fPIC -Wall -Wextra -Wpedantic` |

## Method

Single-threaded square float32 matrices, seed 42, block size 64.
OMP, OpenBLAS, MKL and BLIS thread counts were set to one before importing NumPy.
Every result passed NumPy `allclose` with `rtol=1e-4` and `atol=1e-6`.
CoTorch timings include batch dispatch and exclude Python bindings and output
preparation. NumPy timings include output allocation.

Kernel order was shuffled. Each group started after at least 3 seconds of rest
and cooling to 55°C or below. Up to 512, each pass used 10 warm-ups and 51 timed
calls per kernel. At 1024 it used 3 and 15. At 2048 it used 1 and 11, except
naïve with 1 and 3 because each call took over 41 seconds.

Raw timings weren't kept for this run.

## Median seconds by pass

| Pass | Size | Naïve | IKJ | Blocked | NumPy |
|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 0.00101872 | 0.00012078 | 0.00017392 | 0.00003135 |
| 1 | 256 | 0.01084195 | 0.00083750 | 0.00135299 | 0.00022819 |
| 1 | 512 | 0.13472729 | 0.00679502 | 0.01066664 | 0.00187117 |
| 1 | 1024 | 3.80874676 | 0.04757476 | 0.09712184 | 0.01497065 |
| 1 | 2048 | 42.16620538 | 0.59798382 | 0.79290637 | 0.12042474 |
| 2 | 128 | 0.00100140 | 0.00012168 | 0.00016327 | 0.00003120 |
| 2 | 256 | 0.01101631 | 0.00084032 | 0.00136392 | 0.00022961 |
| 2 | 512 | 0.15616990 | 0.00494692 | 0.00863670 | 0.00187702 |
| 2 | 1024 | 3.82117414 | 0.06467897 | 0.09827034 | 0.01524281 |
| 2 | 2048 | 41.93288534 | 0.60606771 | 0.80317206 | 0.11918843 |

## Pooled results

Each ratio uses the median time per kernel across both full passes, excluding
build selection and follow-up runs. At 1024 the pooled medians were 3.81676342 s
for naïve, 0.05610510 s for IKJ, 0.09714902 s for blocked and 0.01513852 s for
NumPy. Throughput is `2 × n³ / median seconds` FLOP/s.

| Size | IKJ vs naïve | Blocked vs naïve | IKJ as % of NumPy |
|---:|---:|---:|---:|
| 128 | 8.31× | 6.18× | 25.75% |
| 256 | 12.99× | 8.03× | 27.30% |
| 512 | 22.98× | 13.62× | 29.62% |
| 1024 | 68.03× | 39.29× | 26.98% |
| 2048 | 69.69× | 52.95× | 19.85% |

Five of 20 medians differed by over 5% between passes. Follow-up runs showed
that output alignment affected some timings. The slower 1024 IKJ and 512 naïve
results remain unexplained. Both passes count equally.
