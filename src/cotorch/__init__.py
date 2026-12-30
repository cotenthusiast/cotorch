"""CoTorch: an experimental, early-stage machine learning framework."""

from importlib.metadata import version

from ._core import (
    DEFAULT_BLOCK_SIZE,
    Kernel,
    Tensor,
    arange,
    benchmark_matmul,
    from_buffer,
    from_data,
    full,
    manual_seed,
    matmul,
    no_grad,
    ones,
    rand,
    randn,
    zeros,
)

__version__ = version("cotorch")

__all__ = [
    "__version__",
    "Tensor",
    "zeros",
    "ones",
    "full",
    "arange",
    "from_data",
    "from_buffer",
    "rand",
    "randn",
    "manual_seed",
    "matmul",
    "no_grad",
    "benchmark_matmul",
    "Kernel",
    "DEFAULT_BLOCK_SIZE",
]
