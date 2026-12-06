"""Contains functions for counting, enumerating, ranking, unranking, and checking restricted integer partitions."""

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
    return _core.npart_table(n, npart)


def npart_count(n: int, npart: int) -> int:
    r"""Return the number of partitions of $n$ into $n_{\text{part}}$ nonempty parts.

    This function evaluates $P(n, n_{\text{part}})$ from the restricted partition recurrence.

    Args:
        n: Size of the integer to partition.
        npart: Number of positive parts.

    Returns:
        Integer count $P(n,n_{\text{part}})$.
    """
    return _core.npart_count(n, npart)


def npart_check(a: ArrayLike, n: int, npart: int) -> bool:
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
    return _core.npart_check(arr.tolist(), n, npart)


def npart_rank(a: ArrayLike, n: int, npart: int) -> int | NDArray[np.uint64]:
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
    return rank_1d_or_2d(a, lambda batch: _core.npart_rank_batch(batch, n, npart))


def npart_unrank(rank: ArrayLike, n: int, npart: int) -> NDArray[np.int64]:
    r"""Unrank one or more lexicographic restricted standard-form partitions.

    This function returns the unique vector $a \in \mathbb{N}^{n_{\text{part}}}$ for each rank
    satisfying $\sum_i a_i = n$ and $1 \le a_0 \le a_1 \le \dots \le a_{n_{\text{part}} - 1}$.

    Args:
        rank: Scalar integer or 1D array of ranks with $0 \le \text{rank} < P(n,n_{\text{part}})$.
        n: Total sum.
        npart: Number of parts.

    Returns:
        Array of shape `(npart,)` for a scalar rank or `(m, npart)` for a 1D array of `m` ranks.

    Raises:
        ValueError: If inputs are illegal.
    """
    return unrank_scalar_or_1d(rank, lambda r: _core.npart_unrank_batch(r, n, npart))


def npart_successor(
    a: ArrayLike, n: int, npart: int, rank: int = 0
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
    return _core.npart_successor(arr.tolist(), n, npart, rank)


def nparts(n: int, npart: int) -> NDArray[np.int64]:
    """Generate all `P(n, npart)` restricted standard-form partitions as a 2D array.

    Args:
        n: Total sum.
        npart: Number of positive parts.

    Returns:
        Array of shape `(P(n, npart), npart)` in lexicographical order.
    """
    return _core.nparts(n, npart)


def npart_enum(n: int, npart: int) -> Iterator[NDArray[np.int64]]:
    """Enumerate all `P(n, npart)` restricted partitions lazily as a generator.

    Args:
        n: Total sum.
        npart: Number of positive parts.

    Yields:
        1D `int64` arrays of shape `(npart,)`.
    """
    return enum_ranks(
        npart_count(n, npart), lambda r: npart_unrank(r, n=n, npart=npart)
    )


class Partitions(_IndexedArrayView):
    """Lazy indexed view over restricted integer partitions of `n` into `k` positive parts.

    This class represents all $P(n, k)$ partitions in Restricted Standard Form
    ($1 \\le a_0 \\le \\dots \\le a_{k-1}$, $\\sum_i a_i = n$) in lexicographical order,
    implementing [IndexedFamily][combin.utility.IndexedFamily].

    Args:
        n: Total integer sum (`n >= 0`).
        k: Number of positive parts (`k >= 0`).
        batch_size: Default number of partitions yielded per chunk in `.batched()`.
    """

    def __init__(self, n: int, k: int, batch_size: int = 1024):
        ensure(n >= 0 and k >= 0, "n and k must be non-negative")
        self.n = n
        self.k = k
        self._init_view(
            total=npart_count(n, k),
            width=k,
            batch_size=batch_size,
            is_index_space=True,
        )

    def __repr__(self) -> str:
        return f"Partitions(n={self.n}, k={self.k})"

    def _all_indices(self) -> NDArray[np.int64]:
        return nparts(self.n, self.k)

    def _unrank_indices(self, ranks: NDArray[np.uint64]) -> NDArray[np.int64]:
        return npart_unrank(ranks, n=self.n, npart=self.k)

    def _rank_indices(self, idx_2d: NDArray[np.int64]) -> NDArray[np.uint64]:
        return np.atleast_1d(
            np.asarray(npart_rank(idx_2d, n=self.n, npart=self.k), dtype=np.uint64)
        )

    def _check_indices(self, idx_2d: NDArray[np.int64]) -> bool:
        positive = bool(np.all(idx_2d >= 1))
        ordered = self.k <= 1 or bool(np.all(np.diff(idx_2d, axis=1) >= 0))
        matches_sum = bool(np.all(idx_2d.sum(axis=1) == self.n))
        return positive and ordered and matches_sum
