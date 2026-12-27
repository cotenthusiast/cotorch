"""backward() against central finite differences, for every op with a gradient."""

import numpy as np
import pytest

import cotorch as ct

# Cotorch computes in float32. With inputs of magnitude 1 to 2 and this step,
# the finite-difference error stays well inside the tolerances.
STEP = 1e-2
RTOL = ATOL = 1e-3


def sample(rng, *shape):
    """Values of both signs, away from relu's kink and division by zero."""
    values = np.asarray(rng.uniform(1, 2, shape), dtype=np.float32)
    values.flat[1::2] *= -1
    return values


def check(fn, *shapes):
    rng = np.random.default_rng(0)
    arrays = [sample(rng, *shape) for shape in shapes]
    tensors = [ct.from_buffer(a) for a in arrays]
    for t in tensors:
        t.requires_grad = True

    out = fn(*tensors)
    # A different weight per output, so a gradient that is ignored or put in
    # the wrong place can't pass.
    weights = sample(rng, *out.shape)
    (out * ct.from_buffer(weights)).sum().backward()

    def loss():
        result = np.asarray(fn(*[ct.from_buffer(a) for a in arrays]))
        return np.sum(result.astype(np.float64) * weights)

    for array, tensor in zip(arrays, tensors, strict=True):
        expected = np.zeros(array.shape)
        for i in np.ndindex(array.shape):
            old = array[i]
            array[i] = old + STEP
            high, up = loss(), float(array[i])
            array[i] = old - STEP
            low, down = loss(), float(array[i])
            array[i] = old
            expected[i] = (high - low) / (up - down)

        grad = np.asarray(tensor.grad)
        assert grad.shape == array.shape
        np.testing.assert_allclose(grad, expected, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize(
    "fn",
    [
        lambda a, b: a + b,
        lambda a, b: a - b,
        lambda a, b: a * b,
        lambda a, b: a / b,
    ],
    ids=["add", "sub", "mul", "div"],
)
@pytest.mark.parametrize(
    "shapes",
    [
        [(2, 3), (2, 3)],
        [(2, 3), (3,)],
        [(3,), (2, 3)],
        [(2, 1), (1, 3)],
        [(2, 3), ()],
    ],
)
def test_binary_ops(fn, shapes):
    check(fn, *shapes)


@pytest.mark.parametrize(
    "fn",
    [
        lambda x: x + 2.0,
        lambda x: x - 2.0,
        lambda x: x * 2.0,
        lambda x: x / 2.0,
        lambda x: 2.0 + x,
        lambda x: 2.0 - x,
        lambda x: 2.0 * x,
        lambda x: 2.0 / x,
        lambda x: x * x,
        lambda x: x.relu(),
        lambda x: x.sum(),
        lambda x: x.mean(),
    ],
    ids=[
        "x+2",
        "x-2",
        "x*2",
        "x/2",
        "2+x",
        "2-x",
        "2*x",
        "2/x",
        "x*x",
        "relu",
        "sum",
        "mean",
    ],
)
def test_single_input_ops(fn):
    check(fn, (2, 3))


@pytest.mark.parametrize(
    "shapes",
    [
        [(2, 3), (3, 4)],
        [(2, 2, 3), (2, 3, 4)],
        [(2, 2, 3), (3, 4)],
        [(2, 3), (2, 3, 4)],
        [(2, 1, 2, 3), (3, 3, 4)],
    ],
)
def test_matmul(shapes):
    check(lambda a, b: a @ b, *shapes)


def test_two_layer_network():
    def loss(x, w1, b1, w2, b2):
        hidden = (x @ w1 + b1).relu()
        error = hidden @ w2 + b2 - 1.0
        return (error * error).mean()

    check(loss, (4, 3), (3, 5), (5,), (5, 2), (2,))
