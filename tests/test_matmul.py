import math

import numpy as np
import pytest

import cotorch

ATOL = 1e-6
RTOL = 1e-5

params = [
    pytest.param(kernel, id=name) for name, kernel in cotorch.Kernel.__members__.items()
]
if "OpenBLAS" not in cotorch.Kernel.__members__:
    skip = pytest.mark.skip(reason="built without COTORCH_USE_OPENBLAS")
    params.append(pytest.param(None, id="OpenBLAS", marks=skip))
KERNELS = pytest.mark.parametrize("kernel", params)


def random_matrix(rows, cols, seed):
    rng = np.random.default_rng(seed)
    return rng.random((rows, cols), dtype=np.float32)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        pytest.param(
            [[1, 1, 1], [1, 1, 1]],
            [[1, 1, 1, 1]] * 3,
            id="2x3-by-3x4",
        ),
        pytest.param(
            [[1, 1, 1]],
            [[1], [1], [1]],
            id="1x3-by-3x1",
        ),
        pytest.param(
            [[1], [1], [1]],
            [[1, 1]],
            id="3x1-by-1x2",
        ),
        pytest.param(
            [[1, 2, 3], [4, 5, 6]],
            [[7, 8], [9, 10], [11, 12]],
            id="ordinary",
        ),
        pytest.param(
            [[1.5, -2], [3, 4.25]],
            [[1, 0], [0, 1]],
            id="right-identity",
        ),
        pytest.param(
            [[1, 0], [0, 1]],
            [[1.5, -2], [3, 4.25]],
            id="left-identity",
        ),
        pytest.param(
            [[1.5, -2], [3, 4.25]],
            [[0, 0], [0, 0]],
            id="zero",
        ),
        pytest.param(
            [[0.1, 0.2]],
            [[0.3], [0.4]],
            id="fractional",
        ),
        # Larger than the default block size (64), so tiling and the
        # partial edge tiles are exercised.
        pytest.param(
            random_matrix(65, 65, seed=1),
            random_matrix(65, 65, seed=2),
            id="65x65-by-65x65",
        ),
        pytest.param(
            random_matrix(129, 129, seed=3),
            random_matrix(129, 129, seed=4),
            id="129x129-by-129x129",
        ),
        pytest.param(
            random_matrix(65, 129, seed=5),
            random_matrix(129, 7, seed=6),
            id="65x129-by-129x7",
        ),
    ],
)
@KERNELS
def test_matmul_matches_numpy(a, b, kernel):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    actual, times = cotorch.benchmark_matmul(
        cotorch.from_buffer(a), cotorch.from_buffer(b), kernel
    )
    assert isinstance(actual, cotorch.Tensor)
    np.testing.assert_allclose(np.asarray(actual), a @ b, atol=ATOL, rtol=RTOL)
    assert times.keys() == {"prepare", "kernel"}
    assert all(math.isfinite(ms) and ms >= 0 for ms in times.values())


@KERNELS
def test_known_result(kernel):
    a = cotorch.from_data([1, 2, 3, 4, 5, 6], [2, 3])
    b = cotorch.from_data([7, 8, 9, 10, 11, 12], [3, 2])
    actual, times = a.benchmark_matmul(b, kernel, block_size=2)
    assert times.keys() == {"prepare", "kernel"}
    np.testing.assert_array_equal(np.asarray(actual), [[58, 64], [139, 154]])


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ((3, 2), (4, 3)),
        ((5, 3, 2), (5, 4, 3)),
        ((2, 1, 3, 2), (1, 5, 4, 3)),
        ((3, 2), (5, 4, 3)),
    ],
)
def test_matmul_transposed_inputs(left, right):
    a = np.arange(math.prod(left), dtype=np.float32).reshape(left)
    b = np.arange(math.prod(right), dtype=np.float32).reshape(right)
    x = cotorch.from_buffer(a).transpose()
    y = cotorch.from_buffer(b).transpose()
    expected = a.swapaxes(-1, -2) @ b.swapaxes(-1, -2)
    for result in (x @ y, x.matmul(y), cotorch.matmul(x, y)):
        np.testing.assert_array_equal(np.asarray(result), expected)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ((5, 3, 2), (5, 2, 4)),
        ((2, 1, 3, 2), (1, 5, 2, 4)),
        ((3, 2), (5, 2, 4)),
        # Empty: no rows, no inner dimension, no columns, no batches.
        ((0, 3), (3, 2)),
        ((2, 0), (0, 3)),
        ((2, 3), (3, 0)),
        ((0, 2, 3), (0, 3, 4)),
    ],
)
@KERNELS
def test_matmul_batched_and_empty(left, right, kernel):
    a = np.arange(math.prod(left), dtype=np.float32).reshape(left)
    b = np.arange(math.prod(right), dtype=np.float32).reshape(right)
    actual, _ = cotorch.benchmark_matmul(
        cotorch.from_buffer(a), cotorch.from_buffer(b), kernel
    )
    np.testing.assert_array_equal(np.asarray(actual), a @ b)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ((2, 3), (2, 2)),
        ((2, 3), (2, 3)),
        ((2,), (2, 2)),
        ((2, 2), (2,)),
        ((2, 3, 4), (3, 4, 5)),
    ],
)
def test_invalid_shapes(left, right):
    a, b = cotorch.ones(left), cotorch.ones(right)
    with pytest.raises(ValueError):
        cotorch.matmul(a, b)
    with pytest.raises(ValueError):
        a.benchmark_matmul(b, cotorch.Kernel.IKJ)


def test_invalid_block_size():
    a = cotorch.ones([2, 2])
    with pytest.raises(ValueError):
        cotorch.benchmark_matmul(a, a, cotorch.Kernel.Blocked, block_size=0)
