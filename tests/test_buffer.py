import gc
from array import array

import numpy as np
import pytest

import cotorch as ct


def test_view_export_keeps_offset_strides_and_storage_alive():
    base = ct.arange(12).reshape([4, 3])
    view = base.narrow(0, 1, 2).transpose()
    a = np.asarray(view)
    assert a.dtype == np.float32
    assert a.strides == (4, 12)
    np.testing.assert_array_equal(a, [[3, 6], [4, 7], [5, 8]])
    a[1, 1] = -1
    assert base[2, 1] == -1
    base[1, 2] = 42
    del base, view
    gc.collect()
    assert a[2, 0] == 42
    a[0, 0] = 8


def test_expanded_export_aliases_rows():
    a = np.asarray(ct.arange(3).expand([2, 3]))
    assert a.strides == (0, 4)
    a[1, 2] = 12
    assert a[0, 2] == 12


@pytest.mark.parametrize(
    "dtype", ["float32", ">f8", "int16", "uint64", "float16", np.longdouble]
)
def test_copy_strided_buffer(dtype):
    source = np.arange(12).astype(dtype).reshape(3, 4).T[::-1]
    t = ct.from_buffer(source)
    assert t.is_contiguous()
    np.testing.assert_array_equal(np.asarray(t), source)
    source[:] = 0
    assert t[0, 0] == 3


def test_python_buffers():
    source = array("d", [1.25, 2.5])
    t = ct.from_buffer(memoryview(source))
    t.fill(0)
    assert source[0] == 1.25
    assert memoryview(t).format == "f"
    assert memoryview(ct.from_buffer(b"abc")).tolist() == [97, 98, 99]


@pytest.mark.parametrize("shape", [(), (2, 0), (0, 3)])
def test_buffer_shape(shape):
    a = np.zeros(shape, dtype=np.float32)
    assert np.asarray(ct.from_buffer(a)).shape == shape


@pytest.mark.parametrize("source", [[1], np.array([1j]), np.array([object()])])
def test_invalid_buffer(source):
    with pytest.raises(TypeError):
        ct.from_buffer(source)


def test_buffer_size_must_fit_python():
    t = ct.ones([1]).expand([2**61])
    assert t.numel == 2**61
    with pytest.raises(BufferError):
        memoryview(t)
