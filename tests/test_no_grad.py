"""no_grad and detach()."""

import numpy as np
import pytest

import cotorch as ct


def leaf():
    x = ct.from_data([1.0, 2.0, 3.0], [3])
    x.requires_grad = True
    return x


def test_nested_no_grad():
    x = leaf()
    guard = ct.no_grad()
    with guard:
        with ct.no_grad():
            pass
        assert not (x * 2.0).requires_grad
        with guard:
            pass
        assert not (x * 2.0).requires_grad
    assert (x * 2.0).requires_grad


def test_exception_inside_no_grad():
    x = leaf()
    with pytest.raises(RuntimeError, match="boom"):
        with ct.no_grad():
            raise RuntimeError("boom")
    assert (x * 2.0).requires_grad


def test_backward_inside_no_grad_leaves_recording_off():
    x = leaf()
    loss = (x * 2.0).sum()
    with ct.no_grad():
        loss.backward()
        assert not (x * 2.0).requires_grad


def test_detach_shares_memory_but_passes_no_gradient_back():
    x = leaf()
    d = x.detach()
    assert not d.requires_grad
    (x * d).sum().backward()
    # With d treated as a constant the gradient is x, not 2x.
    np.testing.assert_array_equal(np.asarray(x.grad), [1.0, 2.0, 3.0])
    d[(0,)] = 10.0
    assert x[(0,)] == 10.0
