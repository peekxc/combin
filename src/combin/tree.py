"""Contains functions for enumerating, ranking, unranking, and checking 0-based labeled trees and Prüfer sequences."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _core
from .utility import rank_1d_or_2d, unrank_scalar_or_1d


def pruefer_check(p: ArrayLike) -> bool:
    """Check whether a sequence is a valid 0-based Prüfer code for `n >= 3`.

    This function verifies that `n = len(p) + 2 >= 3` and every node label lies in `{0, 1, ..., n - 1}`.

    Args:
        p: Array of shape `(n - 2,)` with 0-based node labels in `0..n-1`.

    Returns:
        True if valid, False otherwise.
    """
    arr = np.asarray(p, dtype=np.int64).ravel()
    return _core.pruefer_check(arr.tolist())


def pruefer_enum(n: int) -> int:
    r"""Return the number of labeled trees on `n` nodes via Prüfer sequences.

    This function evaluates $n^{n-2}$ for $n \ge 3$ (`1` for $n = 2$, `0` for $n < 2$).

    Args:
        n: Number of nodes.

    Returns:
        Integer count of Prüfer sequences (`n^(n-2)` for `n >= 3`).
    """
    return int(_core.pruefer_enum(int(n)))


def pruefer_rank(p: ArrayLike) -> int | NDArray[np.uint64]:
    """Compute the 0-based lexicographic rank of one or more 0-based Prüfer sequences.

    This function evaluates the base-`n` integer represented by each Prüfer sequence `p`.

    Args:
        p: Array of shape `(n - 2,)` or 2D batch `(m, n - 2)` with 0-based node labels in `0..n-1`.

    Returns:
        Integer rank in `[0, n**(n-2))` for a 1D sequence, or a 1D `uint64` array for a 2D batch.
    """
    return rank_1d_or_2d(p, _core.pruefer_rank)


def pruefer_to_tree(p: ArrayLike) -> NDArray[np.int64]:
    """Convert a 0-based Prüfer sequence to its corresponding tree as an edge list.

    This function decodes a Prüfer sequence of length `n - 2` into an `(n - 1, 2)` array of 0-based edges.

    Args:
        p: Array of shape `(n - 2,)` with 0-based node labels in `0..n-1`.

    Returns:
        Array of shape `(n - 1, 2)` with 0-based edges representing the tree.
    """
    arr = np.asarray(p, dtype=np.int64).ravel()
    return _core.pruefer_to_tree(arr.tolist())


def tree_to_pruefer(t: ArrayLike) -> NDArray[np.int64]:
    """Convert a valid `(n - 1, 2)` 0-based tree edge array (`n >= 3`) to its 0-based Prüfer sequence.

    This function iteratively peels the largest-index leaf to construct the length `n - 2` Prüfer code.

    Args:
        t: Array of shape `(n - 1, 2)` with 0-based node labels in `0..n-1`.

    Returns:
        Array of shape `(n - 2,)` containing the 0-based Prüfer sequence.
    """
    arr = np.ascontiguousarray(np.asarray(t, dtype=np.int64))
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("tree edge array must have shape (n - 1, 2)")
    return _core.tree_to_pruefer(arr)


def pruefer_successor(p: ArrayLike, rank: int) -> tuple[NDArray[np.int64], int]:
    """Return the next 0-based Prüfer sequence in lexicographic order and its rank.

    This function increments the base-`n` Prüfer sequence, or initializes `p` to all zeros at
    rank `0` if `rank == -1`.

    Args:
        p: Array of shape `(n - 2,)` with 0-based node labels in `0..n-1`.
        rank: Current rank, or `-1` to initialize.

    Returns:
        Tuple of `(next Prüfer sequence array, next rank)`.
    """
    arr = np.asarray(p, dtype=np.int64).ravel()
    next_arr, next_rank = _core.pruefer_successor(arr.tolist(), int(rank))
    return next_arr, int(next_rank)


def pruefer_unrank(rank: ArrayLike, n: int) -> NDArray[np.int64] | None:
    """Return the 0-based Prüfer sequence corresponding to one or more 0-based lexicographic ranks.

    This function extracts the base-`n` digits of each rank into an `(n - 2,)` array of node labels in `0..n-1`.

    Args:
        rank: Scalar integer or 1D array of ranks, `0 <= rank < n**(n-2)` for `n >= 3`.
        n: Number of nodes.

    Returns:
        Array of shape `(n - 2,)` for a scalar rank or `(m, n - 2)` for `m` ranks, or `None` if `n < 3`.
    """
    n_val = int(n)
    if n_val < 3:
        return None

    def _scalar(r: int) -> NDArray[np.int64]:
        out = _core.pruefer_unrank(r, n_val)
        return np.empty(0, dtype=np.int64) if out is None else out

    return unrank_scalar_or_1d(rank, n_val - 2, _scalar)


def tree_check(t: ArrayLike) -> bool:
    """Check whether an `(n - 1, 2)` edge array represents a valid tree on `n` 0-based nodes.

    This function validates node bounds `0 <= u, v < n` and verifies acyclicity and connectivity by
    iteratively pruning leaves.

    Args:
        t: Array of shape `(n - 1, 2)` with 0-based node labels in `0..n-1`.

    Returns:
        Whether `t` encodes a valid tree.
    """
    arr = np.asarray(t, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        return False
    return _core.tree_check(arr.ravel().tolist(), int(arr.shape[0]))


def tree_enum(n: int) -> int:
    r"""Return the number of labeled trees on `n` nodes.

    This function evaluates Cayley's formula $n^{n-2}$ for $n \ge 3$ (`1` for $n \in \{1, 2\}$, `0` for $n < 1$).

    Args:
        n: Number of nodes.

    Returns:
        Integer count.
    """
    return int(_core.tree_enum(int(n)))
