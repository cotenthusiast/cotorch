import operator

import numpy as np
import pytest

import cotorch as ct


def test_factories_and_metadata():
    t = ct.Tensor([2, 3])
    assert t.shape == [2, 3]
    assert t.stride == [3, 1]
    assert t.ndim == 2 and t.numel == 6 and t.offset == 0
    assert t.is_contiguous()
    np.testing.assert_array_equal(np.asarray(t), np.zeros((2, 3)))
    np.testing.assert_array_equal(np.asarray(ct.zeros([2])), [0, 0])
    np.testing.assert_array_equal(np.asarray(ct.ones([2])), [1, 1])
    assert ct.full([], 2.5).item() == 2.5
    assert "[[1, 2], [3, 4]]" in repr(ct.from_data([1, 2, 3, 4], [2, 2]))


def test_random_factories_replay_after_seeding():
    def sample():
        ct.manual_seed(37)
        return (
            np.asarray(ct.rand([8], low=3, high=5)),
            np.asarray(ct.randn([8], mean=-20, stddev=0.1)),
        )

    uniform, normal = sample()
    np.testing.assert_array_equal(sample(), (uniform, normal))
    assert uniform.shape == normal.shape == (8,)
    assert np.all((3 <= uniform) & (uniform < 5))
    assert np.all(np.abs(normal + 20) < 1)


def test_tuple_indexing_and_shared_views():
    t = ct.arange(12).view([3, 4])
    view = t.narrow(0, 1, 2).transpose()
    assert view.offset == 4 and view.stride == [1, 4]
    assert view[2, 1] == 10
    view[2, 1] = -1
    assert t[2, 2] == -1
    row = t.select(0, -1)
    assert row.fill(42) is row
    assert view[0, 1] == 42
    scalar = row.select(0, 0)
    scalar[()] = 5
    assert scalar[()] == t[2, 0] == 5


def test_noncontiguous_layout():
    t = ct.arange(6).view([2, 3]).transpose(0, 1)
    assert not t.is_contiguous()
    with pytest.raises(RuntimeError):
        t.view([6])
    copy = t.contiguous()
    assert copy.is_contiguous()
    flat = t.flatten()
    reshaped = t.reshape([2, 3])
    t.fill(0)
    np.testing.assert_array_equal(np.asarray(copy), [[0, 3], [1, 4], [2, 5]])
    np.testing.assert_array_equal(np.asarray(flat), [0, 3, 1, 4, 2, 5])
    np.testing.assert_array_equal(np.asarray(reshaped), [[0, 3, 1], [4, 2, 5]])


def test_singleton_dimensions_and_expansion():
    t = ct.arange(3).unsqueeze(0).unsqueeze(-1)
    assert t.squeeze(0).shape == [3, 1]
    assert t.squeeze().shape == [3]
    view = t.permute([0, 2, 1]).expand([2, 4, 3])
    assert view.stride == [0, 0, 1]
    view[1, 3, 0] = 7
    assert t[0, 0, 0] == view[0, 0, 0] == 7


def test_native_errors():
    t = ct.ones([2, 3])
    with pytest.raises(ValueError):
        ct.zeros([-1])
    with pytest.raises(ValueError):
        ct.from_data([1], [2])
    with pytest.raises(ValueError):
        _ = t[0,]
    with pytest.raises(IndexError):
        _ = t[0, -1]
    with pytest.raises(IndexError):
        t[2, 0] = 1
    with pytest.raises(RuntimeError):
        t.item()
    with pytest.raises(ValueError):
        t.add(ct.ones([2]))


@pytest.mark.parametrize(
    ("name", "op"),
    [
        ("add", operator.add),
        ("sub", operator.sub),
        ("mul", operator.mul),
        ("div", operator.truediv),
    ],
)
def test_binary_operations(name, op):
    a = np.array([[1], [4]], dtype=np.float32)
    b = np.array([2, 3, 5], dtype=np.float32)
    x, y = ct.from_buffer(a), ct.from_buffer(b)
    method = getattr(x, name)
    for operand, expected in ((y, b), (3, 3)):
        for result in (method(operand), op(x, operand)):
            np.testing.assert_allclose(np.asarray(result), op(a, expected))
    np.testing.assert_allclose(np.asarray(op(3, x)), op(3, a))


def test_unary_operations():
    a = np.array([-2, 0, 3], dtype=np.float32)
    t = ct.from_buffer(a)
    for result, expected in (
        (-t, -a),
        (t.neg(), -a),
        (t.abs(), np.abs(a)),
        (t.relu(), np.maximum(a, 0)),
        (t.exp(), np.exp(a)),
        (t.exp().log(), a),
        (t.abs().sqrt(), np.sqrt(np.abs(a))),
    ):
        np.testing.assert_allclose(np.asarray(result), expected, atol=1e-6)


@pytest.mark.parametrize("name", ["sum", "mean", "max", "argmax"])
def test_reductions_in_logical_order(name):
    a = np.array([[1, 0, 9], [9, -1, 5]], dtype=np.float32)
    reduce = getattr(ct.from_buffer(a).transpose(), name)
    reference = getattr(a.T, name)
    result = reduce()
    assert result.shape == []
    assert result.item() == pytest.approx(reference())
    np.testing.assert_allclose(np.asarray(reduce(0)), reference(axis=0))
    np.testing.assert_allclose(
        np.asarray(reduce(-1, keepdim=True)), reference(axis=-1, keepdims=True)
    )


# NaN in the middle (twice), first, last, and one row without any.
NAN_ROWS = np.array(
    [[1, np.nan, 9, np.nan], [np.nan, 2, 3, 4], [5, 1, 2, np.nan], [3, 7, 7, 2]],
    dtype=np.float32,
)


@pytest.mark.parametrize("name", ["max", "argmax"])
def test_reductions_with_nan(name):
    result = getattr(ct.from_buffer(NAN_ROWS), name)
    reference = getattr(NAN_ROWS, name)
    np.testing.assert_array_equal(result().item(), reference())
    for dim in (0, 1):
        np.testing.assert_array_equal(np.asarray(result(dim)), reference(axis=dim))


def test_relu_keeps_nan():
    a = np.array([np.nan, -2, 0, 3], dtype=np.float32)
    np.testing.assert_array_equal(
        np.asarray(ct.from_buffer(a).relu()), np.maximum(a, 0)
    )


@pytest.mark.parametrize("name", ["max", "argmax"])
def test_empty_reductions(name):
    reduce = getattr(ct.zeros([0, 2]), name)
    with pytest.raises(ValueError):
        reduce()
    with pytest.raises(ValueError):
        reduce(0)
    assert reduce(1).shape == [0]


@pytest.mark.parametrize("key", [(1.5,), (slice(None),), ("1",)])
def test_invalid_tuple_index_types(key):
    t = ct.ones([3])
    with pytest.raises(TypeError):
        _ = t[key]
    with pytest.raises(TypeError):
        t[key] = 1
