"""softmax and cross_entropy against NumPy."""

import numpy as np
import pytest

import cotorch as ct
from cotorch.functional import cross_entropy, softmax


def np_log_softmax(x):
    z = x.astype(np.float64)
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def np_cross_entropy(logits, y):
    return -(np_log_softmax(logits) * y).sum(axis=1).mean()


def random_batch():
    rng = np.random.default_rng(0)
    logits = np.asarray(rng.standard_normal((8, 5)), dtype=np.float32)
    y = np.eye(5, dtype=np.float32)[rng.integers(0, 5, 8)]
    return logits, y


def test_softmax_matches_numpy():
    logits, _ = random_batch()
    probs = np.asarray(softmax(ct.from_buffer(logits), 1))
    np.testing.assert_allclose(probs.sum(axis=1), 1, rtol=1e-6)
    np.testing.assert_allclose(probs, np.exp(np_log_softmax(logits)), rtol=1e-5)


def test_cross_entropy_known_value():
    logits = np.array([[2, 1, 0], [0, 3, 1]], dtype=np.float32)
    y = np.array([[1, 0, 0], [0, 0, 1]], dtype=np.float32)
    loss = cross_entropy(ct.from_buffer(logits), ct.from_buffer(y))
    assert np.asarray(loss).item() == pytest.approx(1.2887, abs=1e-4)


def test_cross_entropy_matches_numpy():
    logits, y = random_batch()
    loss = cross_entropy(ct.from_buffer(logits), ct.from_buffer(y))
    assert np.asarray(loss).item() == pytest.approx(
        np_cross_entropy(logits, y), rel=1e-5
    )


def test_cross_entropy_gradient():
    logits, y = random_batch()
    x = ct.from_buffer(logits)
    x.requires_grad = True
    cross_entropy(x, ct.from_buffer(y)).backward()
    expected = (np.exp(np_log_softmax(logits)) - y) / len(logits)
    np.testing.assert_allclose(np.asarray(x.grad), expected, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize(
    "row, target",
    [
        ([100, 0, 0], 0),  # exp overflows float32
        ([200, 0, 0], 1),
        ([20, -90, 0], 1),  # target probability underflows to 0
    ],
)
def test_large_logits(row, target):
    logits = np.array([row], dtype=np.float32)
    y = np.eye(3, dtype=np.float32)[[target]]
    x = ct.from_buffer(logits)
    x.requires_grad = True

    probs = np.asarray(softmax(x, 1))
    np.testing.assert_allclose(probs, np.exp(np_log_softmax(logits)), atol=1e-6)

    loss = cross_entropy(x, ct.from_buffer(y))
    assert np.asarray(loss).item() == pytest.approx(np_cross_entropy(logits, y))
    loss.backward()
    expected = np.exp(np_log_softmax(logits)) - y
    np.testing.assert_allclose(np.asarray(x.grad), expected, atol=1e-6)
