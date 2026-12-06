"""Contains functions for counting, enumerating, ranking, unranking, and checking balanced bracket sequences."""

# https://cp-algorithms.com/combinatorics/bracket_sequences.html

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


def mountain(n: int, x: int, y: int) -> int:
    """Return the number of Dyck path extensions from lattice point `(x, y)` to `(2n, 0)`.

    This function evaluates the ballot reflection formula used for ranking and unranking balanced sequences.

    Args:
        n: Half-length of the balanced sequence (number of pairs).
        x: Horizontal step coordinate in `0 <= x <= 2n`.
        y: Vertical height coordinate in `0 <= y <= n`.

    Returns:
        Number of valid path completions from `(x, y)` to `(2n, 0)`.
    """
    return _core.mountain(n, x, y)


def bal_seq_check(t: ArrayLike, n: int | None = None) -> bool:
    """Check whether a binary sequence represents a valid balanced bracket sequence of order `n`.

    This function verifies that `t` has length `2n`, entries in `{0, 1}` (`0` = open, `1` = close),
    equal counts of zeros and ones, and non-negative prefix height throughout.

    Args:
        t: Sequence of binary values in `{0, 1}`.
        n: Optional number of pairs (`len(t) // 2` if omitted).

    Returns:
        True if `t` is a valid balanced sequence, False otherwise.
    """
    arr = np.asarray(t, dtype=np.int64).ravel()
    if n is None:
        if arr.size < 2 or arr.size % 2 != 0:
            return False
        n_val = arr.size // 2
    else:
        n_val = n
    return _core.bal_seq_check(arr.tolist(), n_val)


def bal_seq_count(n: int) -> int:
    r"""Return the number of balanced sequences of order `n` (the `n`-th Catalan number).

    This function computes $C_n = \frac{1}{n + 1}\binom{2n}{n}$.

    Args:
        n: Number of bracket pairs.

    Returns:
        Integer Catalan count $C_n$.
    """
    return _core.bal_seq_count(n)


def bal_seq_rank(t: ArrayLike, n: int | None = None) -> int | NDArray[np.uint64]:
    """Compute the 0-based lexicographical rank of one or more balanced sequences of order `n`.

    This function ranks balanced sequences in `{0, ..., C_n - 1}` using the `mountain` lattice counts.

    Args:
        t: Balanced binary sequence of shape `(2n,)` or 2D batch `(m, 2n)`.
        n: Optional number of pairs (`t.shape[-1] // 2` if omitted).

    Returns:
        Integer rank in `[0, C_n)` for a 1D sequence, or a 1D `uint64` array for a 2D batch.
    """
    arr = np.asarray(t, dtype=np.int64)
    width = arr.size if arr.ndim <= 1 else arr.shape[1]
    n_val = width // 2 if n is None else n
    return rank_1d_or_2d(arr, lambda batch: _core.bal_seq_rank_batch(batch, n_val))


def bal_seq_unrank(rank: ArrayLike, n: int) -> NDArray[np.int64]:
    """Unrank one or more 0-based lexicographical ranks into balanced binary sequences of length `2n`.

    This function reconstructs the unique balanced sequence in `{0, 1}^{2n}` at each lexicographical index.

    Args:
        rank: Scalar integer or 1D array of ranks in `0 <= rank < C_n`.
        n: Number of bracket pairs.

    Returns:
        Array of shape `(2n,)` for a scalar rank or `(m, 2n)` for a 1D array of `m` ranks.
    """
    return unrank_scalar_or_1d(rank, lambda r: _core.bal_seq_unrank_batch(r, n))


def bal_seq_successor(
    t: ArrayLike, rank: int = 0, n: int | None = None
) -> tuple[NDArray[np.int64], int]:
    """Compute the lexicographical successor of a balanced sequence of order `n` and its rank.

    This function advances `t` to the next balanced sequence in lexicographical order, or initializes
    to `[0, ..., 0, 1, ..., 1]` at rank `0` when `rank == -1`.

    Args:
        t: Current balanced binary sequence of length `2n`.
        rank: Current rank, or `-1` to initialize.
        n: Optional number of bracket pairs (`len(t) // 2` if omitted).

    Returns:
        Tuple `(next_sequence, next_rank)`.
    """
    arr = np.asarray(t, dtype=np.int64).ravel()
    n_val = arr.size // 2 if n is None else n
    return _core.bal_seq_successor(arr.tolist(), n_val, rank)


def bal_seqs(n: int) -> NDArray[np.int64]:
    """Generate all `C_n` balanced binary sequences of order `n` as a `(C_n, 2n)` array.

    Args:
        n: Number of bracket pairs.

    Returns:
        Array of shape `(C_n, 2n)` in lexicographical order.
    """
    return _core.bal_seqs(n)


def bal_seq_enum(n: int) -> Iterator[NDArray[np.int64]]:
    """Enumerate all `C_n` balanced binary sequences of order `n` lazily as a generator.

    Args:
        n: Number of bracket pairs.

    Yields:
        1D `int64` arrays of shape `(2n,)`.
    """
    return enum_ranks(bal_seq_count(n), lambda r: bal_seq_unrank(r, n=n))


class BalancedSequences(_IndexedArrayView):
    """Lazy indexed view over balanced binary (Dyck-path) sequences of order `n`.

    This class represents all $C_n = \\frac{1}{n + 1}\\binom{2n}{n}$ balanced binary sequences of
    length `2n` in lexicographical order, implementing
    [IndexedFamily][combin.utility.IndexedFamily].

    Args:
        n: Number of bracket pairs (`n >= 1`).
        batch_size: Default number of sequences yielded per chunk in `.batched()`.
    """

    def __init__(self, n: int, batch_size: int = 1024):
        ensure(n >= 1, "n must be at least 1")
        self.n = n
        self._init_view(
            total=bal_seq_count(n),
            width=2 * n,
            batch_size=batch_size,
            is_index_space=True,
        )

    def __repr__(self) -> str:
        return f"BalancedSequences(n={self.n})"

    def _all_indices(self) -> NDArray[np.int64]:
        return bal_seqs(self.n)

    def _unrank_indices(self, ranks: NDArray[np.uint64]) -> NDArray[np.int64]:
        return bal_seq_unrank(ranks, n=self.n)

    def _rank_indices(self, idx_2d: NDArray[np.int64]) -> NDArray[np.uint64]:
        return np.atleast_1d(
            np.asarray(bal_seq_rank(idx_2d, n=self.n), dtype=np.uint64)
        )

    def _check_indices(self, idx_2d: NDArray[np.int64]) -> bool:
        binary = bool(np.all((idx_2d == 0) | (idx_2d == 1)))
        if not binary:
            return False
        heights = np.cumsum(1 - 2 * idx_2d, axis=1)
        return bool(np.all(heights >= 0) and np.all(heights[:, -1] == 0))
