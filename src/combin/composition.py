"""Contains functions for enumerating, ranking, unranking, and checking integer compositions."""

from typing import Literal, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _core
from .utility import ensure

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
    return int(_core.comp_count(int(n), int(k)))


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
    k_val = int(arr.size) if k is None else int(k)
    return _core.comp_check(arr.tolist(), int(n), k_val)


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
    return _core.comps(int(n), int(k), order == "lex")


def comp_rank_lex(comps: ArrayLike, n: int) -> NDArray[np.uint64]:
    r"""Rank weak compositions of `n` into `k` parts in lexicographical order.

    This function maps each composition $a = (a_0, \dots, a_{k-1})$ to its $(k - 1)$ stars-and-bars
    divider combination $c_j = \sum_{m=0}^j a_m + j \in \{0, \dots, n + k - 2\}$ and ranks $c$
    lexicographically.

    Args:
        comps: Single composition `(k,)` or 2D batch `(m, k)` summing to `n`.
        n: Total integer sum.

    Returns:
        1D `uint64` array of lexicographical ranks in `[0, C(n + k - 1, k - 1))`.
    """
    c_arr = np.ascontiguousarray(np.atleast_2d(comps), dtype=np.int64)
    return _core.comp_rank(c_arr, int(n), True)


def comp_rank_colex(comps: ArrayLike, n: int) -> NDArray[np.uint64]:
    """Rank weak compositions of `n` into `k` parts in colexicographical divider order.

    This function maps each composition to its `(k - 1)` divider combination and evaluates its
    colexicographical rank.

    Args:
        comps: Single composition `(k,)` or 2D batch `(m, k)` summing to `n`.
        n: Total integer sum.

    Returns:
        1D `uint64` array of colexicographical divider ranks.
    """
    c_arr = np.ascontiguousarray(np.atleast_2d(comps), dtype=np.int64)
    return _core.comp_rank(c_arr, int(n), False)


def comp_unrank_lex(ranks: ArrayLike, n: int, k: int) -> NDArray[np.int64]:
    """Unrank integer ranks into weak compositions of `n` into `k` parts in lexicographical order.

    This function unranks the `(k - 1)` divider combination in `{0, ..., n + k - 2}` and recovers
    consecutive part sizes via first differences.

    Args:
        ranks: Scalar or 1D array of integer ranks in `[0, C(n + k - 1, k - 1))`.
        n: Total integer sum.
        k: Number of parts.

    Returns:
        Array of shape `(k,)` for a scalar rank or `(m, k)` for `m` ranks.
    """
    r_arr = np.ascontiguousarray(np.atleast_1d(ranks), dtype=np.uint64)
    out = _core.comp_unrank(r_arr, int(n), int(k), True)
    return out.ravel() if r_arr.size == 1 and np.ndim(ranks) == 0 else out


def comp_unrank_colex(ranks: ArrayLike, n: int, k: int) -> NDArray[np.int64]:
    """Unrank integer ranks into weak compositions of `n` into `k` parts in colexicographical divider order.

    This function unranks the `(k - 1)` divider combination in colexicographical order and converts
    divider spacings into `k` non-negative summands summing to `n`.

    Args:
        ranks: Scalar or 1D array of integer ranks in `[0, C(n + k - 1, k - 1))`.
        n: Total integer sum.
        k: Number of parts.

    Returns:
        Array of shape `(k,)` for a scalar rank or `(m, k)` for `m` ranks.
    """
    r_arr = np.ascontiguousarray(np.atleast_1d(ranks), dtype=np.uint64)
    out = _core.comp_unrank(r_arr, int(n), int(k), False)
    return out.ravel() if r_arr.size == 1 and np.ndim(ranks) == 0 else out


def comp_to_rank(
    comps: ArrayLike, n: int, order: CompOrder = "lex"
) -> NDArray[np.uint64]:
    """Rank weak compositions of `n` into `k` parts under `"lex"` or `"colex"` order.

    This function dispatches to `comp_rank_lex` or `comp_rank_colex`.

    Args:
        comps: Single composition `(k,)` or 2D batch `(m, k)`.
        n: Total integer sum.
        order: Canonical ordering, `"lex"` or `"colex"`.

    Returns:
        1D `uint64` array of integer ranks.
    """
    if order == "lex":
        return comp_rank_lex(comps, n=n)
    if order == "colex":
        return comp_rank_colex(comps, n=n)
    msg = f"Unknown order: {order!r} (expected 'lex' or 'colex')"
    raise ValueError(msg)


def rank_to_comp(
    ranks: ArrayLike, n: int, k: int, order: CompOrder = "lex"
) -> NDArray[np.int64]:
    """Unrank integer ranks into weak compositions of `n` into `k` parts under `"lex"` or `"colex"` order.

    This function dispatches to `comp_unrank_lex` or `comp_unrank_colex`.

    Args:
        ranks: Scalar or 1D array of integer ranks.
        n: Total integer sum.
        k: Number of parts.
        order: Canonical ordering, `"lex"` or `"colex"`.

    Returns:
        Array of shape `(k,)` for a scalar rank or `(m, k)` for `m` ranks.
    """
    if order == "lex":
        return comp_unrank_lex(ranks, n=n, k=k)
    if order == "colex":
        return comp_unrank_colex(ranks, n=n, k=k)
    msg = f"Unknown order: {order!r} (expected 'lex' or 'colex')"
    raise ValueError(msg)


def comp_lex_successor(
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
    k_val = int(arr.size) if k is None else int(k)
    next_arr, next_rank = _core.comp_lex_successor(
        arr.tolist(), int(n), k_val, int(rank)
    )
    return next_arr, int(next_rank)
