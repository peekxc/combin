"""Contains functions for enumerating, ranking, unranking, and checking balanced bracket sequences."""

# https://cp-algorithms.com/combinatorics/bracket_sequences.html

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _core
from .utility import rank_1d_or_2d, unrank_scalar_or_1d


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
    return int(_core.mountain(int(n), int(x), int(y)))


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
        n = int(arr.size // 2)
    return _core.bal_seq_check(arr.tolist(), int(n))


def bal_seq_enum(n: int) -> int:
    r"""Return the number of balanced sequences of order `n` (the `n`-th Catalan number).

    This function computes $C_n = \frac{1}{n + 1}\binom{2n}{n}$.

    Args:
        n: Number of bracket pairs.

    Returns:
        Integer Catalan count $C_n$.
    """
    return int(_core.bal_seq_enum(int(n)))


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
    n_val = int(width // 2) if n is None else int(n)
    return rank_1d_or_2d(arr, lambda row: _core.bal_seq_rank(row, n_val))


def bal_seq_unrank(rank: ArrayLike, n: int) -> NDArray[np.int64]:
    """Unrank one or more 0-based lexicographical ranks into balanced binary sequences of length `2n`.

    This function reconstructs the unique balanced sequence in `{0, 1}^{2n}` at each lexicographical index.

    Args:
        rank: Scalar integer or 1D array of ranks in `0 <= rank < C_n`.
        n: Number of bracket pairs.

    Returns:
        Array of shape `(2n,)` for a scalar rank or `(m, 2n)` for a 1D array of `m` ranks.
    """
    n_val = int(n)
    return unrank_scalar_or_1d(
        rank, 2 * n_val, lambda r: _core.bal_seq_unrank(r, n_val)
    )


def bal_seq_successor(
    t: ArrayLike, rank: int, n: int | None = None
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
    n_val = int(arr.size // 2) if n is None else int(n)
    next_arr, next_rank = _core.bal_seq_successor(arr.tolist(), n_val, int(rank))
    return next_arr, int(next_rank)
