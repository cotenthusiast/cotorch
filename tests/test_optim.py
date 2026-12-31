"""Adam and SGD against NumPy."""

import numpy as np
import pytest

import cotorch as ct
from cotorch.optim import SGD, Adam


def random_array(rng, *shape):
    return np.asarray(rng.standard_normal(shape), dtype=np.float32)


def parameter(values):
    w = ct.from_buffer(np.asarray(values, dtype=np.float32))
    w.requires_grad = True
    return w


def backward(w, grad):
    """Give w exactly this gradient."""
    (w * ct.from_buffer(np.asarray(grad, dtype=np.float32))).sum().backward()


def run(optimizer, grads):
    """One step for each entry of grads, which holds one array per weight."""
    for step_grads in grads:
        optimizer.zero_grad()
        for w, g in zip(optimizer.weights, step_grads, strict=True):
            backward(w, g)
        optimizer.step()


def test_adam_matches_numpy():
    rng = np.random.default_rng(0)
    w = parameter(random_array(rng, 3, 4))
    expected = np.array(w, dtype=np.float64)
    m = np.zeros_like(expected)
    v = np.zeros_like(expected)
    optimizer = Adam([w], lr=0.01)

    for t in range(1, 201):
        g = random_array(rng, 3, 4) * np.float32(rng.uniform(0.1, 10))
        run(optimizer, [[g]])

        g = g.astype(np.float64)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g**2
        m_hat = m / (1 - 0.9**t)
        v_hat = v / (1 - 0.999**t)
        expected -= 0.01 * m_hat / (np.sqrt(v_hat) + 1e-8)
        np.testing.assert_allclose(np.asarray(w), expected, rtol=1e-5, atol=1e-5)


def test_adam_first_step_moves_by_lr():
    grad = np.array([1e-4, -1e-2, 1, -1e2, 1e4], dtype=np.float32)
    w = parameter(np.zeros(5))
    run(Adam([w], lr=0.1), [[grad]])
    np.testing.assert_allclose(np.asarray(w), -0.1 * np.sign(grad), rtol=1e-3)


def test_adam_zero_gradient():
    w = parameter([0.3, 0.3])
    start = np.array(w)
    run(Adam([w], lr=0.1), [[[0, 1]]] * 100)
    assert np.isfinite(np.asarray(w)).all()
    assert np.asarray(w)[0] == start[0]
    assert np.asarray(w)[1] != start[1]


def test_adam_several_weights():
    rng = np.random.default_rng(0)
    shapes = [(2, 3), (4,), (2, 1, 2)]
    starts = [random_array(rng, *shape) for shape in shapes]
    grads = [[random_array(rng, *shape) for shape in shapes] for _ in range(20)]

    together = [parameter(start) for start in starts]
    run(Adam(together, lr=0.01), grads)

    for i, start in enumerate(starts):
        alone = parameter(start)
        run(Adam([alone], lr=0.01), [[step_grads[i]] for step_grads in grads])
        np.testing.assert_array_equal(np.asarray(together[i]), np.asarray(alone))


def test_sgd_matches_numpy():
    rng = np.random.default_rng(0)
    w = parameter(random_array(rng, 3, 4))
    expected = np.array(w, dtype=np.float64)
    optimizer = SGD([w], lr=0.1)

    for _ in range(20):
        g = random_array(rng, 3, 4)
        run(optimizer, [[g]])
        expected -= 0.1 * g
        np.testing.assert_allclose(np.asarray(w), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("optimizer_class", [Adam, SGD])
def test_step_and_zero_grad(optimizer_class):
    weights = [parameter([1, 2]), parameter([[3]])]
    starts = [np.array(w) for w in weights]
    optimizer = optimizer_class(weights)
    for w in weights:
        backward(w, np.ones(w.shape))

    optimizer.step()
    for w, start in zip(weights, starts, strict=True):
        assert (np.asarray(w) < start).all()

    optimizer.zero_grad()
    for w in weights:
        with pytest.raises(RuntimeError, match="no gradient"):
            _ = w.grad
