"""Contains functions for counting, ranking, unranking, and validating restricted integer partitions."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _core
from .utility import rank_1d_or_2d, unrank_scalar_or_1d


def npart_table(n: int, npart: int) -> NDArray[np.int64]:
    r"""Return table of restricted partition counts P(i,j).

    This function returns a table $P$ where $P(i,j)$ equals the number of ways to partition $i$ objects
    into $j$ nonempty parts. The resulting table satisfies the recurrence:
    $$
    P(i,0)=\mathbf{1}_{\{i=0\}}, \qquad
    P(i,j)=
    \begin{cases}
        0, & i < j, \\
        P(i-1,j-1), & j \le i < 2j, \\
        P(i-1,j-1) + P(i-j,j), & i \ge 2j .
    \end{cases}
    $$

    Args:
        n: Maximum total size.
        npart: Maximum number of parts.

    Returns:
        Integer array `T` with shape `(n+1, npart+1)` where `T[i,j] = P(i,j)`.

    Raises:
        ValueError: If `n < 0` or `npart < 0`.
    """
    return _core.npart_table(int(n), int(npart))


def npart_count(n: int, npart: int) -> int:
    r"""Return the number of partitions of $n$ into $n_{\text{part}}$ nonempty parts.

    This function returns the value $P(n,n_{\text{part}})$ from the recurrence:
    $$
    P(i,0)=\mathbf{1}_{\{i=0\}}, \qquad
    P(i,j)=
    \begin{cases}
        0, & i < j, \\
        P(i-1,j-1), & j \le i < 2j, \\
        P(i-1,j-1)+P(i-j,j), & i \ge 2j .
    \end{cases}
    $$

    Args:
        n: Size of the integer to partition.
        npart: Number of positive parts.

    Returns:
        Integer count $P(n,n_{\text{part}})$.
    """
    return int(_core.npart_count(int(n), int(npart)))


def npart_rsf_check(a: ArrayLike, n: int, npart: int) -> bool:
    """Check whether `a` is a valid restricted standard-form partition of `n` into `npart` parts.

    This function verifies that `1 <= a[0] <= a[1] <= ... <= a[npart - 1]` and `sum(a) == n`.

    Args:
        a: Candidate partition vector.
        n: Total sum.
        npart: Number of positive parts.

    Returns:
        True if `a` is a valid restricted standard-form partition, False otherwise.
    """
    arr = np.asarray(a, dtype=np.int64).ravel()
    return _core.npart_rsf_check(arr.tolist(), int(n), int(npart))


def npart_rsf_lex_rank(a: ArrayLike, n: int, npart: int) -> int | NDArray[np.uint64]:
    """Compute the 0-based lexicographical rank of one or more restricted standard-form partitions.

    This function maps non-decreasing positive partitions `a` of `n` into `npart` parts to their
    lexicographical ranks in `{0, ..., P(n, npart) - 1}`.

    Args:
        a: Partition array of shape `(npart,)` or 2D batch `(m, npart)` in restricted standard form.
        n: Total sum.
        npart: Number of parts.

    Returns:
        Integer rank in `[0, P(n, npart))` for a 1D partition, or a 1D `uint64` array for a 2D batch.
    """
    n_val, k_val = int(n), int(npart)
    return rank_1d_or_2d(a, lambda row: _core.npart_rsf_lex_rank(row, n_val, k_val))


def npart_rsf_lex_unrank(rank: ArrayLike, n: int, npart: int) -> NDArray[np.int64]:
    r"""Unrank one or more lexicographic restricted standard-form partitions.

    This function returns the unique vector $a \in \mathbb{N}^{n_{\text{part}}}$ for each rank such that:

    1) $\sum_i a_i = n$
    2) $1 \le a_1 \le a_2 \le \cdots \le a_{n_{\text{part}}}$
    3) $a$ is the partition with the given lexicographic rank (0-based).

    The ranking is consistent with the recurrence for $P(i,j)$ (partitions of $i$ into $j$ nonempty parts):
    $$
    P(i,0)=\mathbf{1}_{\{i=0\}}, \qquad
    P(i,j)=
    \begin{cases}
        0, & i < j, \\
        P(i-1,j-1), & j \le i < 2j, \\
        P(i-1,j-1)+P(i-j,j), & i \ge 2j .
    \end{cases}
    $$

    Args:
        rank: Scalar integer or 1D array of ranks with $0 \le \text{rank} < P(n,n_{\text{part}})$.
        n: Total sum.
        npart: Number of parts.

    Returns:
        Array of shape `(npart,)` for a scalar rank or `(m, npart)` for a 1D array of `m` ranks.

    Raises:
        ValueError: If inputs are illegal.
    """
    n_val, k_val = int(n), int(npart)
    return unrank_scalar_or_1d(
        rank, k_val, lambda r: _core.npart_rsf_lex_unrank(r, n_val, k_val)
    )


def npart_rsf_lex_successor(
    a: ArrayLike, n: int, npart: int, rank: int
) -> tuple[NDArray[np.int64], int]:
    """Compute the lexicographical successor of a restricted standard-form partition.

    This function advances a partition of `n` into `npart` parts to its next lexicographical state,
    or initializes to `[1, 1, ..., 1, n - npart + 1]` at rank `0` when `rank == -1`.

    Args:
        a: Current partition array of shape `(npart,)`.
        n: Total sum.
        npart: Number of parts.
        rank: Current rank, or `-1` to initialize.

    Returns:
        Tuple `(next_partition, next_rank)`.
    """
    arr = np.asarray(a, dtype=np.int64).ravel()
    next_arr, next_rank = _core.npart_rsf_lex_successor(
        arr.tolist(), int(n), int(npart), int(rank)
    )
    return next_arr, int(next_rank)
