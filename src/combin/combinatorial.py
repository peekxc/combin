"""Contains functions and lazy views for enumerating, ranking, unranking, and checking combinations, multisets, and simplicial faces."""

from collections.abc import Iterable, Iterator, Sequence
from math import comb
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

CombOrder: TypeAlias = Literal["lex", "colex", "gray"]
MultisetOrder: TypeAlias = Literal["lex", "colex"]


def comb_count(n: int, k: int) -> int:
    r"""Return the number of `k`-combinations of an `n`-element set.

    This function evaluates the binomial cardinality $\binom{n}{k}$.

    Args:
        n: Number of elements in the underlying set.
        k: Size of each combination.

    Returns:
        Integer count $\binom{n}{k}$.
    """
    if n < 0 or k < 0 or k > n:
        return 0
    return comb(n, k)


def comb_check(c: ArrayLike, n: int) -> bool:
    """Check whether a vector is a valid strictly increasing 0-based k-combination from `{0, ..., n - 1}`.

    This function verifies that all entries lie in `0 <= c[0] < c[1] < ... < c[k - 1] < n`.

    Args:
        c: Sequence of integer combination indices.
        n: Number of elements in the underlying set.

    Returns:
        True if `c` is a valid strictly increasing 0-based combination, False otherwise.
    """
    arr = np.asarray(c, dtype=np.int64).ravel()
    return _core.comb_check(arr.tolist(), n)


# https://stackoverflow.com/questions/42138681/faster-numpy-solution-instead-of-itertools-combinations
def combs(
    n: int,
    k: int,
    order: Literal["lex", "colex", "gray", "C", "F"] = "lex",
    layout: Literal["C", "F"] = "C",
) -> NDArray[np.int64]:
    """Generate all C(n,k) 0-based combinations of the standard index set in `"lex"`, `"colex"`, or `"gray"` order.

    This function constructs the `(C(n, k), k)` matrix of 0-based combinations from `{0, ..., n - 1}`.

    Args:
        n: Number of elements in the underlying set.
        k: Size of each combination.
        order: Canonical ordering (`"lex"`, `"colex"`, or `"gray"` revolving-door), or NumPy memory layout (`"C"` or `"F"`, implying `"lex"`).
        layout: Memory layout of the returned 2D array, either `"C"` (row-major) or `"F"` (column-major / Fortran).

    Returns:
        Array of shape `(C(n, k), k)` containing all `k`-combinations in the requested order and memory layout.
    """
    comb_order = "lex" if order in ("C", "F") else order
    mem_layout = order if order in ("C", "F") else layout
    ensure(
        mem_layout in ("C", "F"),
        f"Unknown layout: {mem_layout!r} (expected 'C' or 'F')",
    )
    col_major = mem_layout == "F"
    if comb_order in ("lex", "colex", "gray"):
        out = _core.combs(n, k, col_major, comb_order)
        return out.T if col_major else out
    msg = f"Unknown order: {order!r} (expected 'lex', 'colex', 'gray', 'C', or 'F')"
    raise ValueError(msg)


def comb_rank(
    combs: ArrayLike | Iterator[Sequence[int]],
    n: int | None = None,
    k: int | None = None,
    order: CombOrder = "colex",
    is_sorted: bool = False,
    total: int | None = None,
) -> NDArray[np.uint64]:
    """Rank k-combinations under lexicographical, colexicographical, or revolving-door Gray order.

    This function maps 0-based `k`-combinations to contiguous integer ranks in `{0, ..., C(n, k) - 1}`.

    Args:
        combs: Array-like or iterator of `k`-combinations.
        n: Size of the underlying set (required when `order == "lex"`).
        k: Optional combination width when `combs` is an unsized generator.
        order: Canonical ordering, `"lex"`, `"colex"`, or `"gray"` (revolving-door).
        is_sorted: Whether each combination is already sorted in ascending order.
        total: Optional precomputed binomial coefficient `C(n, k)` for lexicographical ranking.

    Returns:
        1D `uint64` array of integer ranks.
    """
    raw = list(combs) if isinstance(combs, Iterator) else combs
    c_arr = np.ascontiguousarray(np.atleast_2d(np.asarray(raw, dtype=np.int64)))
    if k is not None:
        c_arr = c_arr.reshape(-1, k)
    if order == "colex":
        return _core.comb_rank_colex(c_arr, bool(is_sorted))
    if order == "gray":
        return _core.comb_rank_gray(c_arr, bool(is_sorted))
    if order == "lex":
        ensure(n is not None, "n is required for lexicographical ranking")
        return _core.comb_rank_lex(c_arr, n or 0, total, bool(is_sorted))
    msg = f"Unknown order: {order!r} (expected 'lex', 'colex', or 'gray')"
    raise ValueError(msg)


def comb_unrank(
    ranks: ArrayLike,
    k: int,
    n: int | None = None,
    order: CombOrder = "colex",
) -> NDArray[np.int64]:
    """Unrank integer ranks into k-combinations under `"lex"`, `"colex"`, or `"gray"` order.

    This function inverts `comb_rank`, mapping 0-based ranks to strictly increasing `k`-combinations.

    Args:
        ranks: Scalar or 1D array of integer ranks.
        k: Size of each combination.
        n: Size of the underlying set (required when `order == "lex"`).
        order: Canonical ordering, `"lex"`, `"colex"`, or `"gray"` (revolving-door).

    Returns:
        Array of shape `(k,)` for a scalar rank or `(m, k)` for `m` ranks.
    """
    r_arr = np.ascontiguousarray(np.atleast_1d(ranks), dtype=np.uint64)
    if order == "colex":
        out = _core.comb_unrank_colex(r_arr, k)
    elif order == "gray":
        out = _core.comb_unrank_gray(r_arr, k)
    elif order == "lex":
        ensure(n is not None, "n is required for lexicographical unranking")
        out = _core.comb_unrank_lex(r_arr, n or 0, k)
    else:
        msg = f"Unknown order: {order!r} (expected 'lex', 'colex', or 'gray')"
        raise ValueError(msg)
    return out.ravel() if r_arr.size == 1 and np.ndim(ranks) == 0 else out


def comb_successor(
    c: ArrayLike,
    n: int,
    k: int,
    rank: int = 0,
    order: Literal["lex", "gray"] = "lex",
) -> tuple[NDArray[np.int64], int]:
    """Compute the next 0-based k-combination in lexicographical or revolving-door Gray order.

    This function advances a combination by one step, or initializes to `[0, 1, ..., k - 1]`
    at rank `0` when `rank == -1`.

    Args:
        c: Current `k`-combination with entries in `{0, ..., n - 1}`.
        n: Number of elements in the underlying set.
        k: Size of the combination.
        rank: Current rank, or `-1` to initialize.
        order: Canonical ordering, `"lex"` or `"gray"` (revolving-door).

    Returns:
        Tuple `(next_combination, next_rank)`.
    """
    ensure(order in ("lex", "gray"), f"Unknown order: {order!r}")
    arr = np.asarray(c, dtype=np.int64).ravel()
    return _core.comb_successor(arr.tolist(), n, k, rank, order == "gray")


def comb_enum(
    n: int,
    k: int,
    order: CombOrder = "lex",
) -> Iterator[NDArray[np.int64]]:
    """Enumerate all 0-based `k`-combinations of `{0, ..., n - 1}` lazily as a generator.

    Args:
        n: Number of elements in the underlying set.
        k: Size of each combination.
        order: Canonical ordering, `"lex"`, `"colex"`, or `"gray"`.

    Yields:
        1D `int64` arrays of shape `(k,)`.
    """
    total = comb_count(n, k)
    return enum_ranks(total, lambda r: comb_unrank(r, k=k, n=n, order=order))


## Element-specific lexicographical unranking reference for testing
def _comb_unrank_lex(r: int, n: int, k: int) -> tuple[int, ...]:
    result: list[int] = [0] * k
    x = 1
    for i in range(1, k + 1):
        while r >= comb(n - x, k - i):
            r -= comb(n - x, k - i)
            x += 1
        result[i - 1] = x - 1
        x += 1
    return tuple(result)


## Dummy version of the above; useful for testing
def _comb_rank_lex(c: Iterable[int], n: int) -> int:
    c_tup = tuple(sorted(c))
    k = len(c_tup)
    index = sum(comb(n - ci - 1, k - i) for i, ci in enumerate(c_tup))
    return comb(n, k) - index - 1


## Dummy version of the above; useful for testing
def _comb_rank_colex(c: Iterable[int]) -> int:
    c_tup = tuple(sorted(c))
    k = len(c_tup)
    return sum(comb(ci, k - i) for i, ci in enumerate(reversed(c_tup)))


def _comb_unrank_colex(r: int, k: int) -> tuple[int, ...]:
    r"""Unrank a k-combination rank `r` back into the original combination in colexicographical order.

    This function uses a simple unranking process for testing purposes. For more efficient unranking, see `comb_unrank`.
    """
    c = [0] * k
    for i in reversed(range(1, k + 1)):  # O(k)
        m = i
        ## O(n) as min comparisons == n − m + 1 (when i = m), max comparisons is n (when i = 1);
        while r >= comb(m, i):
            m += 1
        c[i - 1] = m - 1
        r -= comb(m - 1, i)  # comb is O(min(n-k, k)) ~ O(k)
    return tuple(c)


class CombinationIterator(Iterator[NDArray[np.int64]]):
    """Batched iterator yielding chunks of k-combinations from a sequence."""

    def __init__(
        self,
        seq: int | Sequence[Any] | NDArray[Any],
        k: int,
        batch_size: int = 1024,
        order: CombOrder = "colex",
    ):
        source, n, _ = normalize_ground_set(seq)
        self.seq = source
        self.n = n
        self.k = k
        self._rank = 0
        self._N = comb(self.n, self.k)
        self._b = batch_size
        self.order: CombOrder = order

    def __iter__(
        self,
    ) -> "CombinationIterator":  # todo: change to Self on upgrading to 3.13
        return self

    def __next__(self) -> NDArray[np.int64]:
        if self._rank >= self._N:
            raise StopIteration
        ranks = np.arange(
            self._rank, min(self._rank + self._b, self._N), dtype=np.uint64
        )
        indices = np.atleast_2d(
            comb_unrank(ranks, k=self.k, n=self.n, order=self.order)
        )
        result = self.seq[indices]
        self._rank += len(ranks)
        return result

    def __repr__(self) -> str:
        return f"CombinationIterator over C({self.n},{self.k}) combinations"


class Combinations(_IndexedArrayView):
    """Lazy indexed view over all k-combinations of a sequence.

    This class represents the $\\binom{n}{k}$ combinations of an `n`-element sequence implicitly
    without materializing them in memory, implementing [IndexedFamily][combin.utility.IndexedFamily]
    with `len(view)`, random-access indexing `view[i]`, slicing `view[a:b:step]`, rank/unrank
    bijections, membership validation, element-wise iteration, and `.batched()` chunks.

    Args:
        seq: Integer ground-set size `n` (for `{0, ..., n - 1}`), 1D sequence of `n` elements, or an `IndexedFamily` view.
        k: Number of elements in each combination.
        batch_size: Default number of combinations yielded per chunk in `.batched()`.
        order: Canonical ordering, `"colex"`, `"lex"`, or `"gray"`.
    """

    def __init__(
        self,
        seq: int | Sequence[Any] | NDArray[Any] | IndexedFamily,
        k: int,
        batch_size: int = 1024,
        order: CombOrder = "colex",
    ):  # support __getitem__
        ensure(order in ("lex", "colex", "gray"), f"Unknown order: {order!r}")
        ensure(k >= 0, "k must be non-negative")
        source, n, is_index_space = normalize_ground_set(seq)
        self.seq = source
        self.n = n
        self.k = k
        self.order: CombOrder = order
        self._init_view(
            total=comb_count(self.n, k),
            width=k,
            batch_size=batch_size,
            seq=source,
            is_index_space=is_index_space,
        )

    def __repr__(self) -> str:
        return f"Combinations(n={self.n}, k={self.k}, order={self.order!r})"

    def _all_indices(self) -> NDArray[np.int64]:
        return combs(self.n, self.k, order=self.order)

    def _unrank_indices(self, ranks: NDArray[np.uint64]) -> NDArray[np.int64]:
        return comb_unrank(ranks, k=self.k, n=self.n, order=self.order)

    def _check_indices(self, idx_2d: NDArray[np.int64]) -> bool:
        in_bounds = bool(np.all(idx_2d >= 0) and np.all(idx_2d < self.n))
        strict = self.k <= 1 or bool(np.all(np.diff(idx_2d, axis=1) > 0))
        return in_bounds and strict

    def _rank_indices(
        self, idx_2d: NDArray[np.int64], is_sorted: bool = False
    ) -> NDArray[np.uint64]:
        sorted_idx = idx_2d if is_sorted else np.sort(idx_2d, axis=1)
        ensure(self._check_indices(sorted_idx), "invalid k-combination for ground set")
        return comb_rank(sorted_idx, n=self.n, order=self.order, is_sorted=True)

    def rank(self, items: Any, is_sorted: bool = False) -> int | NDArray[np.uint64]:
        """Rank a single `k`-combination or a 2D batch of `k`-combinations."""
        idx_2d, is_single = self._encode_items(items)
        ensure(idx_2d is not None, "items are outside the combination domain")
        assert idx_2d is not None
        if idx_2d.shape[0] == 0:
            return np.empty(0, dtype=np.uint64)
        ensure(self._total > 0, "combination family is empty")
        if self.k == 0:
            ranks = np.zeros(idx_2d.shape[0], dtype=np.uint64)
        else:
            ranks = self._rank_indices(idx_2d, is_sorted=is_sorted)
        return int(ranks[0]) if is_single else ranks

    def batched(self, batch_size: int | None = None) -> Iterator[Any]:
        """Return a batched iterator yielding blocks of combinations of size `batch_size`."""
        if self._family is not None:
            return super().batched(batch_size)
        size = self.batch_size if batch_size is None else batch_size
        ensure(size >= 1, "batch_size must be at least 1")
        return CombinationIterator(self.seq, self.k, size, self.order)


def comb_boundary_ranks(
    ranks: ArrayLike,
    k: int,
    n: int | None = None,
    order: Literal["lex", "colex"] = "colex",
) -> NDArray[np.uint64]:
    r"""Compute the `(k - 1)`-combination face ranks of the boundary of one or more `k`-simplices.

    This function evaluates the simplicial boundary operator $\partial_{k-1}(\sigma)$ directly in rank space:
    given the rank $r \in \{0, \dots, \binom{n}{k} - 1\}$ of a $k$-combination $(c_0, \dots, c_{k-1})$,
    it returns the $k$ ranks of its codimension-1 faces $\hat{c}_i = (c_0, \dots, c_{i-1}, c_{i+1}, \dots, c_{k-1})$
    for $i \in \{0, \dots, k - 1\}$ (where face $i$ carries orientation sign $(-1)^i$).

    Args:
        ranks: Scalar or 1D array of `k`-combination ranks.
        k: Number of vertices in each simplex (`k >= 2`).
        n: Number of elements in the ambient vertex set (required when `order == "lex"`).
        order: Canonical ordering, either `"colex"` or `"lex"`.

    Returns:
        `uint64` array of shape `(k,)` for a scalar rank or `(m, k)` for `m` ranks.
    """
    ensure(order in ("lex", "colex"), f"Unknown order: {order!r}")
    is_lex = order == "lex"
    if is_lex:
        ensure(n is not None, "n is required for lexicographical boundary ranks")
    n_val = 0 if n is None else n
    r_arr = np.ascontiguousarray(np.atleast_1d(ranks), dtype=np.uint64)
    out = _core.comb_boundary_ranks(r_arr, n_val, k, is_lex)
    return out.ravel() if r_arr.size == 1 and np.ndim(ranks) == 0 else out


def multiset_count(n: int, k: int) -> int:
    r"""Return the number of `k`-combinations with replacement (multisets) from an `n`-element set.

    This function computes $\left(\!\binom{n}{k}\!\right) = \binom{n + k - 1}{k}$.

    Args:
        n: Number of elements in the underlying set.
        k: Size of each multiset.

    Returns:
        Integer cardinality $\binom{n + k - 1}{k}$.
    """
    ensure(n >= 0 and k >= 0, "n and k must be non-negative")
    return _core.multiset_count(n, k)


def multiset_check(m: ArrayLike, n: int) -> bool:
    """Check whether a vector is a valid non-decreasing 0-based `k`-multiset from `{0, ..., n - 1}`.

    This function verifies that `0 <= m[0] <= m[1] <= ... <= m[k - 1] < n`.

    Args:
        m: Sequence of integer multiset indices.
        n: Number of elements in the underlying set.

    Returns:
        True if `m` is a valid non-decreasing 0-based multiset, False otherwise.
    """
    arr = np.asarray(m, dtype=np.int64).ravel()
    return _core.multiset_check(arr.tolist(), n)


def multiset_rank(
    multisets: ArrayLike,
    n: int | None = None,
    order: MultisetOrder = "colex",
    is_sorted: bool = False,
) -> NDArray[np.uint64]:
    r"""Rank `k`-combinations with replacement (multisets) via the shift bijection $c_i = m_i + i$.

    This function maps non-decreasing `k`-tuples $0 \le m_0 \le \dots \le m_{k-1} < n$ to strict
    `k`-combinations $0 \le c_0 < \dots < c_{k-1} < n + k - 1$ via $c_i = m_i + i$ and ranks them
    in `"colex"` or `"lex"` order.

    Args:
        multisets: Single `k`-multiset or 2D array of shape `(m, k)`.
        n: Size of the underlying set (required when `order == "lex"`).
        order: Canonical ordering, `"colex"` or `"lex"`.
        is_sorted: Whether each row is already sorted in non-decreasing order.

    Returns:
        1D `uint64` array of integer ranks in `[0, C(n + k - 1, k))`.
    """
    ensure(order in ("lex", "colex"), f"Unknown order: {order!r}")
    is_lex = order == "lex"
    if is_lex:
        ensure(n is not None, "n is required for lexicographical multiset ranking")
    n_val = 0 if n is None else n
    m_arr = np.ascontiguousarray(np.atleast_2d(multisets), dtype=np.int64)
    return _core.multiset_rank(m_arr, n_val, is_lex, bool(is_sorted))


def multiset_unrank(
    ranks: ArrayLike,
    k: int,
    n: int | None = None,
    order: MultisetOrder = "colex",
) -> NDArray[np.int64]:
    r"""Unrank integer ranks into `k`-combinations with replacement (multisets) via $m_i = c_i - i$.

    This function unranks `r` as a strict `k`-combination of `{0, ..., n + k - 2}` and applies the
    inverse shift $m_i = c_i - i$.

    Args:
        ranks: Scalar or 1D array of integer ranks.
        k: Size of each multiset.
        n: Size of the underlying set (required when `order == "lex"`).
        order: Canonical ordering, `"colex"` or `"lex"`.

    Returns:
        Array of shape `(k,)` for a scalar rank or `(m, k)` for `m` ranks.
    """
    ensure(order in ("lex", "colex"), f"Unknown order: {order!r}")
    is_lex = order == "lex"
    if is_lex:
        ensure(n is not None, "n is required for lexicographical multiset unranking")
    n_val = 0 if n is None else n
    r_arr = np.ascontiguousarray(np.atleast_1d(ranks), dtype=np.uint64)
    out = _core.multiset_unrank(r_arr, n_val, k, is_lex)
    return out.ravel() if r_arr.size == 1 and np.ndim(ranks) == 0 else out


def multiset_successor(
    m: ArrayLike, n: int, k: int, rank: int = 0
) -> tuple[NDArray[np.int64], int]:
    """Compute the next 0-based `k`-multiset in lexicographical order and its rank.

    This function advances a multiset by one step in lexicographical order, or initializes
    to `[0, ..., 0]` at rank `0` when `rank == -1`.

    Args:
        m: Current `k`-multiset with entries in `{0, ..., n - 1}`.
        n: Number of elements in the underlying set.
        k: Size of the multiset.
        rank: Current rank, or `-1` to initialize.

    Returns:
        Tuple `(next_multiset, next_rank)`.
    """
    arr = np.asarray(m, dtype=np.int64).ravel()
    return _core.multiset_lex_successor(arr.tolist(), n, k, rank)


def multisets(n: int, k: int, order: MultisetOrder = "lex") -> NDArray[np.int64]:
    """Generate all `k`-multisets from `{0, ..., n - 1}` as a 2D array.

    Args:
        n: Number of elements in the underlying set.
        k: Size of each multiset.
        order: Canonical ordering, `"lex"` or `"colex"`.

    Returns:
        Array of shape `(C(n + k - 1, k), k)` containing all `k`-multisets.
    """
    ensure(order in ("lex", "colex"), f"Unknown order: {order!r}")
    return _core.multisets(n, k, order == "lex")


def multiset_enum(
    n: int, k: int, order: MultisetOrder = "lex"
) -> Iterator[NDArray[np.int64]]:
    """Enumerate all `k`-multisets from `{0, ..., n - 1}` lazily as a generator.

    Args:
        n: Number of elements in the underlying set.
        k: Size of each multiset.
        order: Canonical ordering, `"lex"` or `"colex"`.

    Yields:
        1D `int64` arrays of shape `(k,)`.
    """
    total = multiset_count(n, k)
    return enum_ranks(total, lambda r: multiset_unrank(r, k=k, n=n, order=order))


class Multisets(_IndexedArrayView):
    """Lazy indexed view over all `k`-multisets (combinations with replacement) of a sequence.

    This class represents the $\\binom{n + k - 1}{k}$ non-decreasing `k`-tuples of an `n`-element
    sequence implicitly, implementing [IndexedFamily][combin.utility.IndexedFamily] under
    `"colex"` or `"lex"` order.

    Args:
        seq: Integer ground-set size `n` (for `{0, ..., n - 1}`), 1D sequence of `n` elements, or an `IndexedFamily` view.
        k: Number of elements in each multiset.
        batch_size: Default number of multisets yielded per chunk in `.batched()`.
        order: Canonical ordering, `"colex"` or `"lex"`.
    """

    def __init__(
        self,
        seq: int | Sequence[Any] | NDArray[Any] | IndexedFamily,
        k: int,
        batch_size: int = 1024,
        order: MultisetOrder = "colex",
    ):
        ensure(order in ("lex", "colex"), f"Unknown order: {order!r}")
        ensure(k >= 0, "k must be non-negative")
        source, n, is_index_space = normalize_ground_set(seq)
        self.seq = source
        self.n = n
        self.k = k
        self.order: MultisetOrder = order
        self._init_view(
            total=multiset_count(self.n, k),
            width=k,
            batch_size=batch_size,
            seq=source,
            is_index_space=is_index_space,
        )

    def __repr__(self) -> str:
        return f"Multisets(n={self.n}, k={self.k}, order={self.order!r})"

    def _all_indices(self) -> NDArray[np.int64]:
        return multisets(self.n, self.k, order=self.order)

    def _unrank_indices(self, ranks: NDArray[np.uint64]) -> NDArray[np.int64]:
        return multiset_unrank(ranks, k=self.k, n=self.n, order=self.order)

    def _check_indices(self, idx_2d: NDArray[np.int64]) -> bool:
        in_bounds = bool(np.all(idx_2d >= 0) and np.all(idx_2d < self.n))
        non_decreasing = self.k <= 1 or bool(np.all(np.diff(idx_2d, axis=1) >= 0))
        return in_bounds and non_decreasing

    def _rank_indices(
        self, idx_2d: NDArray[np.int64], is_sorted: bool = False
    ) -> NDArray[np.uint64]:
        sorted_idx = idx_2d if is_sorted else np.sort(idx_2d, axis=1)
        ensure(self._check_indices(sorted_idx), "invalid k-multiset for ground set")
        return multiset_rank(sorted_idx, n=self.n, order=self.order, is_sorted=True)

    def rank(self, items: Any, is_sorted: bool = False) -> int | NDArray[np.uint64]:
        """Rank a single `k`-multiset or a 2D batch of `k`-multisets."""
        idx_2d, is_single = self._encode_items(items)
        ensure(idx_2d is not None, "items are outside the multiset domain")
        assert idx_2d is not None
        if idx_2d.shape[0] == 0:
            return np.empty(0, dtype=np.uint64)
        ensure(self._total > 0, "multiset family is empty")
        if self.k == 0:
            ranks = np.zeros(idx_2d.shape[0], dtype=np.uint64)
        else:
            ranks = self._rank_indices(idx_2d, is_sorted=is_sorted)
        return int(ranks[0]) if is_single else ranks
