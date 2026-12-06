"""Contains functions for counting, enumerating, ranking, unranking, and checking integer compositions."""

from collections.abc import Iterator
from typing import Literal, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _core
from .utility import _IndexedArrayView, ensure, enum_ranks

CompOrder: TypeAlias = Literal["lex", "colex"]


def comp_count(n: int, k: int) -> int:
    r"""Return the number of weak compositions of `n` into `k` non-negative integer parts.

    This function evaluates $\binom{n + k - 1}{k - 1}$ via the stars-and-bars bijection.

    Args:
        n: Total integer sum (`n >= 0`).
        k: Number of parts (`k >= 1`).

    Returns:
        Integer cardinality $\binom{n + k - 1}{k - 1}$.
    """
    return _core.comp_count(n, k)


def comp_check(a: ArrayLike, n: int, k: int | None = None) -> bool:
    """Check whether a vector is a valid weak composition of `n` into `k` non-negative parts.

    This function verifies that all entries satisfy `a_i >= 0` and `sum(a) == n`.

    Args:
        a: Candidate composition vector.
        n: Target integer sum.
        k: Expected number of parts (`len(a)` if omitted).

    Returns:
        True if `a` is a valid weak composition of `n` into `k` parts, False otherwise.
    """
    arr = np.asarray(a, dtype=np.int64).ravel()
    k_val = int(arr.size) if k is None else k
    return _core.comp_check(arr.tolist(), n, k_val)


def comps(n: int, k: int, order: CompOrder = "lex") -> NDArray[np.int64]:
    """Generate all weak compositions of `n` into `k` non-negative parts.

    This function returns the `(C(n + k - 1, k - 1), k)` matrix of compositions under `"lex"`
    or `"colex"` divider order.

    Args:
        n: Total integer sum.
        k: Number of parts.
        order: Canonical ordering, `"lex"` or `"colex"`.

    Returns:
        Array of shape `(C(n + k - 1, k - 1), k)` containing all compositions.
    """
    ensure(order in ("lex", "colex"), f"Unknown order: {order!r}")
    return _core.comps(n, k, order == "lex")


def comp_rank(comps: ArrayLike, n: int, order: CompOrder = "lex") -> NDArray[np.uint64]:
    r"""Rank weak compositions of `n` into `k` parts under `"lex"` or `"colex"` divider order.

    This function maps each composition $a = (a_0, \dots, a_{k-1})$ to its $(k - 1)$ stars-and-bars
    divider combination $c_j = \sum_{m=0}^j a_m + j \in \{0, \dots, n + k - 2\}$ and ranks it.

    Args:
        comps: Single composition `(k,)` or 2D batch `(m, k)` summing to `n`.
        n: Total integer sum.
        order: Canonical ordering, `"lex"` or `"colex"`.

    Returns:
        1D `uint64` array of integer ranks in `[0, C(n + k - 1, k - 1))`.
    """
    ensure(order in ("lex", "colex"), f"Unknown order: {order!r}")
    c_arr = np.ascontiguousarray(np.atleast_2d(comps), dtype=np.int64)
    return _core.comp_rank(c_arr, n, order == "lex")


def comp_unrank(
    ranks: ArrayLike, n: int, k: int, order: CompOrder = "lex"
) -> NDArray[np.int64]:
    """Unrank integer ranks into weak compositions of `n` into `k` parts under `"lex"` or `"colex"` order.

    This function unranks the `(k - 1)` divider combination in `{0, ..., n + k - 2}` and recovers
    consecutive part sizes via first differences.

    Args:
        ranks: Scalar or 1D array of integer ranks in `[0, C(n + k - 1, k - 1))`.
        n: Total integer sum.
        k: Number of parts.
        order: Canonical ordering, `"lex"` or `"colex"`.

    Returns:
        Array of shape `(k,)` for a scalar rank or `(m, k)` for `m` ranks.
    """
    ensure(order in ("lex", "colex"), f"Unknown order: {order!r}")
    r_arr = np.ascontiguousarray(np.atleast_1d(ranks), dtype=np.uint64)
    out = _core.comp_unrank(r_arr, n, k, order == "lex")
    return out.ravel() if r_arr.size == 1 and np.ndim(ranks) == 0 else out


def comp_successor(
    a: ArrayLike, n: int, k: int | None = None, rank: int = 0
) -> tuple[NDArray[np.int64], int]:
    """Compute the lexicographical successor of a weak composition of `n` into `k` parts.

    This function advances `a` to the next composition in lexicographical order, or initializes
    to `[0, ..., 0, n]` at rank `0` when `rank == -1`.

    Args:
        a: Current weak composition of length `k` summing to `n`.
        n: Total integer sum.
        k: Optional number of parts (`len(a)` if omitted).
        rank: Current rank, or `-1` to initialize.

    Returns:
        Tuple `(next_composition, next_rank)`.
    """
    arr = np.asarray(a, dtype=np.int64).ravel()
    k_val = int(arr.size) if k is None else k
    return _core.comp_lex_successor(arr.tolist(), n, k_val, rank)


def comp_enum(n: int, k: int, order: CompOrder = "lex") -> Iterator[NDArray[np.int64]]:
    """Enumerate all weak compositions of `n` into `k` parts lazily as a generator.

    Args:
        n: Total integer sum.
        k: Number of parts.
        order: Canonical ordering, `"lex"` or `"colex"`.

    Yields:
        1D `int64` arrays of shape `(k,)`.
    """
    return enum_ranks(comp_count(n, k), lambda r: comp_unrank(r, n=n, k=k, order=order))


class Compositions(_IndexedArrayView):
    """Lazy indexed view over weak compositions of `n` into `k` non-negative parts.

    This class represents all $\\binom{n + k - 1}{k - 1}$ non-negative integer tuples summing to `n`
    under `"lex"` or `"colex"` divider order, implementing
    [IndexedFamily][combin.utility.IndexedFamily].

    Args:
        n: Total integer sum (`n >= 0`).
        k: Number of parts (`k >= 1`).
        batch_size: Default number of compositions yielded per chunk in `.batched()`.
        order: Canonical ordering, `"lex"` or `"colex"`.
    """

    def __init__(
        self,
        n: int,
        k: int,
        batch_size: int = 1024,
        order: CompOrder = "lex",
    ):
        ensure(order in ("lex", "colex"), f"Unknown order: {order!r}")
        ensure(n >= 0 and k >= 1, "n must be non-negative and k must be at least 1")
        self.n = n
        self.k = k
        self.order: CompOrder = order
        self._init_view(
            total=comp_count(n, k),
            width=k,
            batch_size=batch_size,
            is_index_space=True,
        )

    def __repr__(self) -> str:
        return f"Compositions(n={self.n}, k={self.k}, order={self.order!r})"

    def _all_indices(self) -> NDArray[np.int64]:
        return comps(self.n, self.k, order=self.order)

    def _unrank_indices(self, ranks: NDArray[np.uint64]) -> NDArray[np.int64]:
        return comp_unrank(ranks, n=self.n, k=self.k, order=self.order)

    def _rank_indices(self, idx_2d: NDArray[np.int64]) -> NDArray[np.uint64]:
        return comp_rank(idx_2d, n=self.n, order=self.order)

    def _check_indices(self, idx_2d: NDArray[np.int64]) -> bool:
        return bool(np.all(idx_2d >= 0) and np.all(idx_2d.sum(axis=1) == self.n))
