"""Contains shared validation utilities and canonical array type aliases."""

from collections.abc import Callable
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

IntArray: TypeAlias = NDArray[np.int64]
UIntArray: TypeAlias = NDArray[np.uint64]


def ensure(condition: bool, msg: str) -> None:
    """Validate a boolean precondition and raise a ValueError on failure.

    Args:
        condition: Precondition expression to check.
        msg: Error message raised when the condition is false.
    """
    if not condition:
        raise ValueError(msg)


def rank_1d_or_2d(
    items: ArrayLike,
    scalar_fn: Callable[[list[int]], int],
) -> int | NDArray[np.uint64]:
    """Evaluate a scalar sequence-ranking kernel on a 1D item or a 2D `(m, k)` batch.

    Args:
        items: 1D array-like of shape `(k,)` or 2D batch of shape `(m, k)`.
        scalar_fn: Kernel mapping a single 1D `list[int]` to its integer rank.

    Returns:
        Python `int` for a 1D input, or a 1D `uint64` array of length `m` for a 2D batch.
    """
    arr = np.asarray(items, dtype=np.int64)
    if arr.ndim <= 1:
        return int(scalar_fn(arr.ravel().tolist()))
    ensure(arr.ndim == 2, "input array must be 1D (k,) or 2D (m, k)")
    return np.array([scalar_fn(row.tolist()) for row in arr], dtype=np.uint64)


def unrank_scalar_or_1d(
    ranks: ArrayLike,
    width: int,
    scalar_fn: Callable[[int], NDArray[np.int64]],
) -> NDArray[np.int64]:
    """Evaluate a scalar unranking kernel on a scalar rank or a 1D array of `m` ranks.

    Args:
        ranks: Scalar integer rank or 1D array-like of `m` integer ranks.
        width: Output tuple width `k` per rank.
        scalar_fn: Kernel mapping a single integer rank to a 1D `(width,)` `int64` array.

    Returns:
        1D `int64` array of shape `(width,)` for a scalar rank, or 2D `(m, width)` for a 1D batch.
    """
    if np.ndim(ranks) == 0:
        return scalar_fn(int(np.asarray(ranks).item()))
    r_arr = np.asarray(ranks, dtype=np.int64).ravel()
    if r_arr.size == 0:
        return np.empty((0, width), dtype=np.int64)
    return np.vstack([scalar_fn(int(r)) for r in r_arr])
