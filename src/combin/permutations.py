"""Contains functions for enumerating, ranking, sampling, and checking 0-based permutations."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _core
from .utility import ensure, rank_1d_or_2d, unrank_scalar_or_1d


def perm_check(p: ArrayLike) -> bool:
    """Check whether a vector is a valid 0-based permutation of `0..n-1`.

    This function verifies that `p` is non-empty and contains each integer in `{0, 1, ..., n - 1}`
    exactly once.

    Args:
        p: Iterable or array of integers.

    Returns:
        True if `p` contains each integer `0..n-1` exactly once, False otherwise.
    """
    a = np.asarray(p, dtype=np.int64).ravel()
    return _core.perm_check(a.tolist())


def perm_count(n: int) -> int:
    """Return the number of permutations of `n` elements (`n!`).

    This function computes the factorial cardinality of the symmetric group $S_n$.

    Args:
        n: Number of elements.

    Returns:
        `n` factorial (`n!`).
    """
    return int(_core.perm_count(int(n)))


def perm_inv(p: ArrayLike) -> NDArray[np.int64]:
    r"""Compute the group inverse of one or more 0-based permutations.

    This function returns the inverse permutation $p^{-1}$ satisfying $p[p^{-1}[i]] = i$ for all $0 \le i < n$.

    Args:
        p: 1D permutation of shape `(n,)` or 2D batch of shape `(m, n)` over `0..n-1`.

    Returns:
        Array of shape `(n,)` for a single permutation or `(m, n)` for a 2D batch.
    """
    arr = np.asarray(p, dtype=np.int64)
    if arr.ndim <= 1:
        return _core.perm_inv(arr.ravel().tolist())
    ensure(arr.ndim == 2, "p must be 1D (n,) or 2D (m, n)")
    if arr.shape[0] == 0:
        return np.empty((0, arr.shape[1]), dtype=np.int64)
    return np.vstack([_core.perm_inv(row.tolist()) for row in arr])


def perm_lex_rank(p: ArrayLike) -> int | NDArray[np.uint64]:
    """Compute the 0-based lexicographical rank of one or more 0-based permutations.

    This function computes the Lehmer-code rank of a permutation of `{0, 1, ..., n - 1}` in `{0, ..., n! - 1}`.

    Args:
        p: 1D permutation of shape `(n,)` or 2D batch of shape `(m, n)` over `0..n-1`.

    Returns:
        Integer rank in `[0, n!)` for a 1D permutation, or a 1D `uint64` array of length `m` for a 2D batch.
    """
    return rank_1d_or_2d(p, _core.perm_lex_rank)


def perm_lex_unrank(rank: ArrayLike, n: int) -> NDArray[np.int64]:
    """Unrank one or more 0-based lexicographical ranks into 0-based permutations of `0..n-1`.

    This function reconstructs the unique permutation of `{0, 1, ..., n - 1}` at each lexicographical index.

    Args:
        rank: Scalar integer rank or 1D array of ranks in `0 <= rank < n!`.
        n: Number of elements in each permutation.

    Returns:
        Array of shape `(n,)` for a scalar rank or `(m, n)` for a 1D array of `m` ranks.
    """
    n_val = int(n)
    return unrank_scalar_or_1d(rank, n_val, lambda r: _core.perm_lex_unrank(r, n_val))


def perm_lex_successor(p: ArrayLike, rank: int) -> tuple[NDArray[np.int64], int]:
    """Compute the lexicographical successor of a 0-based permutation of `0..n-1`.

    This function advances to the next permutation in lexicographical order, or initializes to the
    identity permutation `[0, 1, ..., n - 1]` at rank `0` when `rank == -1`.

    Args:
        p: Current permutation of `{0, 1, ..., n - 1}`.
        rank: Current rank, or `-1` to initialize.

    Returns:
        Tuple `(next_permutation, next_rank)`.
    """
    a = np.asarray(p, dtype=np.int64).ravel()
    next_arr, next_rank = _core.perm_lex_successor(a.tolist(), int(rank))
    return next_arr, int(next_rank)


def arrangement_count(n: int, k: int) -> int:
    r"""Return the number of `k`-permutations (`k`-arrangements) of `n` elements.

    This function evaluates the falling factorial $(n)_k = \frac{n!}{(n - k)!} = \binom{n}{k} k!$.

    Args:
        n: Number of elements in the underlying set.
        k: Length of each arrangement.

    Returns:
        Integer count $(n)_k$.
    """
    return int(_core.arrangement_count(int(n), int(k)))


def arrangement_check(a: ArrayLike, n: int, k: int | None = None) -> bool:
    """Check whether a vector is a valid 0-based `k`-arrangement of distinct elements from `0..n-1`.

    This function verifies that all entries lie in `{0, ..., n - 1}` without repetition.

    Args:
        a: Candidate arrangement vector of length `k`.
        n: Number of elements in the underlying set.
        k: Expected arrangement length (`len(a)` if omitted).

    Returns:
        True if `a` is a valid `k`-arrangement of `{0, ..., n - 1}`, False otherwise.
    """
    arr = np.asarray(a, dtype=np.int64).ravel()
    k_val = int(arr.size) if k is None else int(k)
    return _core.arrangement_check(arr.tolist(), int(n), k_val)


def arrangement_rank_lex(arrs: ArrayLike, n: int) -> NDArray[np.uint64]:
    r"""Rank 0-based `k`-arrangements of `{0, ..., n - 1}` in lexicographical order.

    This function evaluates the truncated Lehmer code in mixed radix $(n, n - 1, \dots, n - k + 1)$:

    $$ \operatorname{rank}_{\text{lex}}(a) = \sum_{j=0}^{k-1} c_j \frac{(n - 1 - j)!}{(n - k)!} $$

    Args:
        arrs: Single `k`-arrangement `(k,)` or 2D batch `(m, k)`.
        n: Number of elements in the underlying set.

    Returns:
        1D `uint64` array of lexicographical ranks in `[0, P(n, k))`.
    """
    arr_2d = np.ascontiguousarray(np.atleast_2d(arrs), dtype=np.int64)
    return _core.arrangement_rank_lex(arr_2d, int(n))


def arrangement_unrank_lex(ranks: ArrayLike, n: int, k: int) -> NDArray[np.int64]:
    """Unrank integer ranks into 0-based `k`-arrangements of `{0, ..., n - 1}` in lexicographical order.

    This function extracts the mixed-radix factorial digits in bases `(n, n - 1, ..., n - k + 1)`
    to reconstruct each `k`-tuple of distinct elements.

    Args:
        ranks: Scalar or 1D array of integer ranks in `[0, P(n, k))`.
        n: Number of elements in the underlying set.
        k: Length of each arrangement.

    Returns:
        Array of shape `(k,)` for a scalar rank or `(m, k)` for `m` ranks.
    """
    r_arr = np.ascontiguousarray(np.atleast_1d(ranks), dtype=np.uint64)
    out = _core.arrangement_unrank_lex(r_arr, int(n), int(k))
    return out.ravel() if r_arr.size == 1 and np.ndim(ranks) == 0 else out


def arrangement_lex_successor(
    a: ArrayLike, n: int, k: int | None = None, rank: int = 0
) -> tuple[NDArray[np.int64], int]:
    """Compute the lexicographical successor of a 0-based `k`-arrangement of `0..n-1`.

    This function advances `a` to the next `k`-arrangement in lexicographical order, or initializes
    to `[0, 1, ..., k - 1]` at rank `0` when `rank == -1`.

    Args:
        a: Current `k`-arrangement of `{0, ..., n - 1}`.
        n: Number of elements in the underlying set.
        k: Optional arrangement length (`len(a)` if omitted).
        rank: Current rank, or `-1` to initialize.

    Returns:
        Tuple `(next_arrangement, next_rank)`.
    """
    arr = np.asarray(a, dtype=np.int64).ravel()
    k_val = int(arr.size) if k is None else int(k)
    next_arr, next_rank = _core.arrangement_lex_successor(
        arr.tolist(), int(n), k_val, int(rank)
    )
    return next_arr, int(next_rank)
