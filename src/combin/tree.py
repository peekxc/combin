"""Contains functions for counting, enumerating, ranking, unranking, and checking 0-based labeled trees and Prüfer sequences."""

from collections.abc import Iterator

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _core
from .utility import (
    _IndexedArrayView,
    ensure,
    enum_ranks,
    rank_1d_or_2d,
    unrank_scalar_or_1d,
)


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


def pruefer_count(n: int) -> int:
    r"""Return the number of labeled trees on `n` nodes via Prüfer sequences.

    This function evaluates $n^{n-2}$ for $n \ge 3$ (`1` for $n = 2$, `0` for $n < 2$).

    Args:
        n: Number of nodes.

    Returns:
        Integer count of Prüfer sequences (`n^(n-2)` for `n >= 3`).
    """
    return _core.pruefer_count(n)


def pruefer_rank(p: ArrayLike) -> int | NDArray[np.uint64]:
    """Compute the 0-based lexicographic rank of one or more 0-based Prüfer sequences.

    This function evaluates the base-`n` integer represented by each Prüfer sequence `p`.

    Args:
        p: Array of shape `(n - 2,)` or 2D batch `(m, n - 2)` with 0-based node labels in `0..n-1`.

    Returns:
        Integer rank in `[0, n**(n-2))` for a 1D sequence, or a 1D `uint64` array for a 2D batch.
    """
    return rank_1d_or_2d(p, _core.pruefer_rank_batch)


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


def pruefer_successor(p: ArrayLike, rank: int = 0) -> tuple[NDArray[np.int64], int]:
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
    return _core.pruefer_successor(arr.tolist(), rank)


def pruefer_unrank(rank: ArrayLike, n: int) -> NDArray[np.int64] | None:
    """Return the 0-based Prüfer sequence corresponding to one or more 0-based lexicographic ranks.

    This function extracts the base-`n` digits of each rank into an `(n - 2,)` array of node labels in `0..n-1`.

    Args:
        rank: Scalar integer or 1D array of ranks, `0 <= rank < n**(n-2)` for `n >= 3`.
        n: Number of nodes.

    Returns:
        Array of shape `(n - 2,)` for a scalar rank or `(m, n - 2)` for `m` ranks, or `None` if `n < 3`.
    """
    if n < 3:
        return None

    def _batch(r: NDArray[np.uint64]) -> NDArray[np.int64]:
        out = _core.pruefer_unrank_batch(r, n)
        return np.empty((0, n - 2), dtype=np.int64) if out is None else out

    return unrank_scalar_or_1d(rank, _batch)


def pruefers(n: int) -> NDArray[np.int64]:
    """Generate all `n^(n - 2)` 0-based Prüfer sequences on `n` vertices as a 2D array.

    Args:
        n: Number of vertices (`n >= 3`).

    Returns:
        Array of shape `(n^(n - 2), n - 2)` in lexicographical order.
    """
    return _core.pruefers(n)


def pruefer_enum(n: int) -> Iterator[NDArray[np.int64]]:
    """Enumerate all `n^(n - 2)` Prüfer sequences on `n` vertices lazily as a generator.

    Args:
        n: Number of vertices (`n >= 3`).

    Yields:
        1D `int64` arrays of shape `(n - 2,)`.
    """
    if n < 3:
        return iter(())

    def _unrank(r: int) -> NDArray[np.int64]:
        out = pruefer_unrank(r, n=n)
        return np.empty(0, dtype=np.int64) if out is None else out

    return enum_ranks(pruefer_count(n), _unrank)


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


def tree_count(n: int) -> int:
    r"""Return the number of labeled trees on `n` nodes.

    This function evaluates Cayley's formula $n^{n-2}$ for $n \ge 3$ (`1` for $n \in \{1, 2\}$, `0` for $n < 1$).

    Args:
        n: Number of nodes.

    Returns:
        Integer count.
    """
    return _core.tree_count(n)


class PrueferSequences(_IndexedArrayView):
    """Lazy indexed view over 0-based Prüfer sequences on `n` labeled vertices.

    This class represents all $n^{n - 2}$ Prüfer codes of length `n - 2` in lexicographical order,
    implementing [IndexedFamily][combin.utility.IndexedFamily], with `tree(rank)` decoding any
    rank directly into its `(n - 1, 2)` edge array.

    Args:
        n: Number of labeled vertices (`n >= 3`).
        batch_size: Default number of sequences yielded per chunk in `.batched()`.
    """

    def __init__(self, n: int, batch_size: int = 1024):
        ensure(n >= 3, "PrueferSequences requires n >= 3 vertices")
        self.n = n
        self._init_view(
            total=pruefer_count(n),
            width=n - 2,
            batch_size=batch_size,
            is_index_space=True,
        )

    def __repr__(self) -> str:
        return f"PrueferSequences(n={self.n})"

    def _all_indices(self) -> NDArray[np.int64]:
        return pruefers(self.n)

    def _unrank_indices(self, ranks: NDArray[np.uint64]) -> NDArray[np.int64]:
        out = pruefer_unrank(ranks, n=self.n)
        return np.empty((0, self._width), dtype=np.int64) if out is None else out

    def _rank_indices(self, idx_2d: NDArray[np.int64]) -> NDArray[np.uint64]:
        return np.atleast_1d(np.asarray(pruefer_rank(idx_2d), dtype=np.uint64))

    def _check_indices(self, idx_2d: NDArray[np.int64]) -> bool:
        return bool(np.all(idx_2d >= 0) and np.all(idx_2d < self.n))

    def tree(self, rank: int) -> NDArray[np.int64]:
        """Decode the Prüfer sequence at `rank` into an `(n - 1, 2)` tree edge array."""
        return pruefer_to_tree(self[rank])
