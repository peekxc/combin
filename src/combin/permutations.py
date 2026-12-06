"""Contains functions for enumerating, ranking, unranking, and checking 0-based permutations and k-arrangements."""

from collections.abc import Iterator, Sequence
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _core
from .utility import (
    IndexedFamily,
    _IndexedArrayView,
    ensure,
    enum_ranks,
    normalize_ground_set,
)

PermOrder: TypeAlias = Literal["lex", "gray"]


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
    return _core.perm_count(n)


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
    return _core.perm_inv_batch(np.ascontiguousarray(arr, dtype=np.int64))


def perm_rank(p: ArrayLike, order: PermOrder = "lex") -> int | NDArray[np.uint64]:
    """Compute the 0-based rank of one or more 0-based permutations in `"lex"` or `"gray"` order.

    This function computes Lehmer-code ranks for `"lex"` order or Steinhaus-Johnson-Trotter
    adjacent-transposition ranks for `"gray"` order.

    Args:
        p: 1D permutation of shape `(n,)` or 2D batch of shape `(m, n)` over `0..n-1`.
        order: Canonical ordering, `"lex"` (Lehmer code) or `"gray"` (Steinhaus-Johnson-Trotter).

    Returns:
        Integer rank in `[0, n!)` for a 1D permutation, or a 1D `uint64` array of length `m` for a 2D batch.
    """
    ensure(order in ("lex", "gray"), f"Unknown order: {order!r}")
    arr = np.asarray(p, dtype=np.int64)
    arr_2d = np.ascontiguousarray(np.atleast_2d(arr), dtype=np.int64)
    out = _core.perm_rank(arr_2d, order == "gray")
    return int(out[0]) if arr.ndim <= 1 else out


def perm_unrank(rank: ArrayLike, n: int, order: PermOrder = "lex") -> NDArray[np.int64]:
    """Unrank one or more 0-based ranks into 0-based permutations of `0..n-1`.

    This function reconstructs permutations under `"lex"` (factorial Lehmer code) or `"gray"`
    (Steinhaus-Johnson-Trotter) ordering.

    Args:
        rank: Scalar integer rank or 1D array of ranks in `0 <= rank < n!`.
        n: Number of elements in each permutation.
        order: Canonical ordering, `"lex"` or `"gray"`.

    Returns:
        Array of shape `(n,)` for a scalar rank or `(m, n)` for a 1D array of `m` ranks.
    """
    ensure(order in ("lex", "gray"), f"Unknown order: {order!r}")
    r_arr = np.ascontiguousarray(np.atleast_1d(rank), dtype=np.uint64)
    out = _core.perm_unrank(r_arr, n, order == "gray")
    return out.ravel() if r_arr.size == 1 and np.ndim(rank) == 0 else out


def perm_successor(
    p: ArrayLike, rank: int = 0, order: PermOrder = "lex"
) -> tuple[NDArray[np.int64], int]:
    """Compute the successor of a 0-based permutation in `"lex"` or `"gray"` order.

    This function advances to the next permutation in the chosen order, or initializes to the
    identity permutation `[0, 1, ..., n - 1]` at rank `0` when `rank == -1`.

    Args:
        p: Current permutation of `{0, 1, ..., n - 1}`.
        rank: Current rank, or `-1` to initialize.
        order: Canonical ordering, `"lex"` or `"gray"`.

    Returns:
        Tuple `(next_permutation, next_rank)`.
    """
    ensure(order in ("lex", "gray"), f"Unknown order: {order!r}")
    a = np.asarray(p, dtype=np.int64).ravel()
    return _core.perm_successor(a.tolist(), rank, order == "gray")


def perms(n: int, order: PermOrder = "lex") -> NDArray[np.int64]:
    """Generate all `n!` permutations of `{0, ..., n - 1}` as an `(n!, n)` array.

    Args:
        n: Number of elements.
        order: Canonical ordering, `"lex"` or `"gray"`.

    Returns:
        Array of shape `(n!, n)` containing all permutations.
    """
    ensure(order in ("lex", "gray"), f"Unknown order: {order!r}")
    return _core.perms(n, order == "gray")


def perm_enum(n: int, order: PermOrder = "lex") -> Iterator[NDArray[np.int64]]:
    """Enumerate all `n!` permutations of `{0, ..., n - 1}` lazily as a generator.

    Args:
        n: Number of elements.
        order: Canonical ordering, `"lex"` or `"gray"`.

    Yields:
        1D `int64` arrays of shape `(n,)`.
    """
    return enum_ranks(perm_count(n), lambda r: perm_unrank(r, n=n, order=order))


class Permutations(_IndexedArrayView):
    """Lazy indexed view over all `n!` permutations of a sequence.

    This class represents all permutations of an `n`-element sequence implicitly without
    materializing them in memory, implementing [IndexedFamily][combin.utility.IndexedFamily]
    under `"lex"` (Lehmer code) or `"gray"` (Steinhaus-Johnson-Trotter) order.

    Args:
        seq: Integer ground-set size `n` (for `{0, ..., n - 1}`), 1D sequence of `n` elements, or an `IndexedFamily` view.
        batch_size: Default number of permutations yielded per chunk in `.batched()`.
        order: Canonical ordering, `"lex"` or `"gray"`.
    """

    def __init__(
        self,
        seq: int | Sequence[Any] | NDArray[Any] | IndexedFamily,
        batch_size: int = 1024,
        order: PermOrder = "lex",
    ):
        ensure(order in ("lex", "gray"), f"Unknown order: {order!r}")
        source, n, is_index_space = normalize_ground_set(seq)
        self.seq = source
        self.n = n
        self.order: PermOrder = order
        self._init_view(
            total=perm_count(self.n),
            width=self.n,
            batch_size=batch_size,
            seq=source,
            is_index_space=is_index_space,
        )

    def __repr__(self) -> str:
        return f"Permutations(n={self.n}, order={self.order!r})"

    def _all_indices(self) -> NDArray[np.int64]:
        return perms(self.n, order=self.order)

    def _unrank_indices(self, ranks: NDArray[np.uint64]) -> NDArray[np.int64]:
        return perm_unrank(ranks, n=self.n, order=self.order)

    def _rank_indices(self, idx_2d: NDArray[np.int64]) -> NDArray[np.uint64]:
        return np.atleast_1d(
            np.asarray(perm_rank(idx_2d, order=self.order), dtype=np.uint64)
        )

    def _check_indices(self, idx_2d: NDArray[np.int64]) -> bool:
        expected = np.broadcast_to(np.arange(self.n, dtype=np.int64), idx_2d.shape)
        return np.array_equal(np.sort(idx_2d, axis=1), expected)


def arrangement_count(n: int, k: int) -> int:
    r"""Return the number of `k`-permutations (`k`-arrangements) of `n` elements.

    This function evaluates the falling factorial $(n)_k = \frac{n!}{(n - k)!} = \binom{n}{k} k!$.

    Args:
        n: Number of elements in the underlying set.
        k: Length of each arrangement.

    Returns:
        Integer count $(n)_k$.
    """
    return _core.arrangement_count(n, k)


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
    k_val = int(arr.size) if k is None else k
    return _core.arrangement_check(arr.tolist(), n, k_val)


def arrangement_rank(arrs: ArrayLike, n: int) -> NDArray[np.uint64]:
    r"""Rank 0-based `k`-arrangements of `{0, ..., n - 1}` in lexicographical order.

    This function evaluates the truncated Lehmer code in mixed radix $(n, n - 1, \dots, n - k + 1)$:

    $$ \operatorname{rank}_{\text{lex}}(a) = \sum_{j=0}^{k-1} l_j \frac{(n - 1 - j)!}{(n - k)!} $$

    Args:
        arrs: Single `k`-arrangement `(k,)` or 2D batch `(m, k)`.
        n: Number of elements in the underlying set.

    Returns:
        1D `uint64` array of lexicographical ranks in `[0, P(n, k))`.
    """
    arr_2d = np.ascontiguousarray(np.atleast_2d(arrs), dtype=np.int64)
    return _core.arrangement_rank_lex(arr_2d, n)


def arrangement_unrank(ranks: ArrayLike, n: int, k: int) -> NDArray[np.int64]:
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
    out = _core.arrangement_unrank_lex(r_arr, n, k)
    return out.ravel() if r_arr.size == 1 and np.ndim(ranks) == 0 else out


def arrangement_successor(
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
    k_val = int(arr.size) if k is None else k
    return _core.arrangement_lex_successor(arr.tolist(), n, k_val, rank)


def arrangements(n: int, k: int) -> NDArray[np.int64]:
    """Generate all `(n)_k` `k`-arrangements of `{0, ..., n - 1}` in lexicographical order.

    Args:
        n: Number of elements in the underlying set.
        k: Length of each arrangement.

    Returns:
        Array of shape `(P(n, k), k)` containing all `k`-arrangements.
    """
    return _core.arrangements(n, k)


def arrangement_enum(n: int, k: int) -> Iterator[NDArray[np.int64]]:
    """Enumerate all `k`-arrangements of `{0, ..., n - 1}` lazily as a generator.

    Args:
        n: Number of elements in the underlying set.
        k: Length of each arrangement.

    Yields:
        1D `int64` arrays of shape `(k,)`.
    """
    return enum_ranks(
        arrangement_count(n, k), lambda r: arrangement_unrank(r, n=n, k=k)
    )


class Arrangements(_IndexedArrayView):
    """Lazy indexed view over all `k`-arrangements (ordered `k`-tuples without replacement).

    This class represents all $(n)_k = \\frac{n!}{(n - k)!}$ distinct `k`-tuples of an `n`-element
    sequence implicitly in lexicographical order, implementing
    [IndexedFamily][combin.utility.IndexedFamily].

    Args:
        seq: Integer ground-set size `n` (for `{0, ..., n - 1}`), 1D sequence of `n` elements, or an `IndexedFamily` view.
        k: Length of each arrangement.
        batch_size: Default number of arrangements yielded per chunk in `.batched()`.
    """

    def __init__(
        self,
        seq: int | Sequence[Any] | NDArray[Any] | IndexedFamily,
        k: int,
        batch_size: int = 1024,
    ):
        ensure(k >= 0, "k must be non-negative")
        source, n, is_index_space = normalize_ground_set(seq)
        self.seq = source
        self.n = n
        self.k = k
        self._init_view(
            total=arrangement_count(self.n, k),
            width=k,
            batch_size=batch_size,
            seq=source,
            is_index_space=is_index_space,
        )

    def __repr__(self) -> str:
        return f"Arrangements(n={self.n}, k={self.k})"

    def _all_indices(self) -> NDArray[np.int64]:
        return arrangements(self.n, self.k)

    def _unrank_indices(self, ranks: NDArray[np.uint64]) -> NDArray[np.int64]:
        return arrangement_unrank(ranks, n=self.n, k=self.k)

    def _rank_indices(self, idx_2d: NDArray[np.int64]) -> NDArray[np.uint64]:
        return arrangement_rank(idx_2d, n=self.n)

    def _check_indices(self, idx_2d: NDArray[np.int64]) -> bool:
        in_bounds = bool(np.all(idx_2d >= 0) and np.all(idx_2d < self.n))
        distinct = self.k <= 1 or bool(
            np.all(np.diff(np.sort(idx_2d, axis=1), axis=1) > 0)
        )
        return in_bounds and distinct
