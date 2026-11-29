"""Contains functions for enumerating, ranking, sampling, and checking combinations."""

from collections.abc import Iterable, Iterator, Sequence
from math import comb
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _core
from .utility import ensure


# https://stackoverflow.com/questions/42138681/faster-numpy-solution-instead-of-itertools-combinations
def combs(
    n: int,
    k: int,
    order: Literal["lex", "colex", "C", "F"] = "lex",
    layout: Literal["C", "F"] = "C",
) -> NDArray[np.int64]:
    """Generate all C(n,k) 0-based combinations of the standard index set in lexicographical or colexicographical order.

    This function constructs the `(C(n, k), k)` matrix of 0-based combinations from `{0, ..., n - 1}`.

    Args:
        n: Number of elements in the underlying set.
        k: Size of each combination.
        order: Canonical ordering (`"lex"` or `"colex"`), or NumPy memory order (`"C"` or `"F"`, implying `"lex"`).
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
    if comb_order == "lex":
        out = _core.combs(int(n), int(k), col_major)
        return out.T if col_major else out
    if comb_order == "colex":
        total = comb(int(n), int(k))
        ranks = np.arange(total, dtype=np.uint64)
        out = np.atleast_2d(comb_unrank_colex(ranks, int(k))).reshape(total, int(k))
        return np.asfortranarray(out) if col_major else out
    msg = f"Unknown order: {order!r} (expected 'lex', 'colex', 'C', or 'F')"
    raise ValueError(msg)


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
    return _core.comb_check(arr.tolist(), int(n))


## Element-specific lexicographical ranking function
def _comb_unrank_lex(r: int, n: int, k: int) -> tuple[int, ...]:
    result: list[int] = [0] * k
    x = 1
    for i in range(1, k + 1):
        while r >= comb(n - x, k - i):
            r -= comb(n - x, k - i)
            x += 1
        result[i - 1] = int(x - 1)
        x += 1
    return tuple(result)


def comb_unrank_lex(ranks: ArrayLike, n: int, k: int) -> NDArray[np.int64]:
    """Unrank integer ranks into k-combinations from an n-element set in lexicographical order.

    This function maps 0-based lexicographical ranks in `{0, ..., C(n, k) - 1}` to their corresponding
    `k`-combinations in `{0, ..., n - 1}` using the lex/colex dual transformation and `find_n` lower bounds.

    Args:
        ranks: Scalar or array of integer ranks.
        n: Number of elements in the underlying set.
        k: Size of the combinations the ranks represent.

    Returns:
        Array of shape `(k,)` for a scalar rank or `(m, k)` for `m` ranks.

    Notes:
        For valid combinations, the resulting combinations are guaranteed to have entries in the range {0, ..., n-1} and
        to be in bijection with their corresponding ranks, so long as $C(n,k) < 2^{64}$. The combinations for
        invalid ranks are undefined. Uses O(1) auxiliary memory in Rust.
    """
    r_arr = np.ascontiguousarray(np.atleast_1d(ranks), dtype=np.uint64)
    out = _core.comb_unrank_lex(r_arr, int(n), int(k))
    return out.ravel() if r_arr.size == 1 and np.ndim(ranks) == 0 else out


def comb_rank_colex(combs: ArrayLike, is_sorted: bool = False) -> NDArray[np.uint64]:
    """Rank k-combinations from an n-element set in colexicographical order.

    This function maps 0-based `k`-combinations to their contiguous colexicographical ranks.

    Args:
        combs: Array-like of `k`-combinations.
        is_sorted: Whether each combination is already sorted in ascending order. Defaults to False.

    Returns:
        Array of integer ranks for each combination.

    Notes:
        For valid combinations, the resulting ranks are guaranteed to be in the range {0, ..., C(n,k) - 1} and
        to be in bijection with their corresponding combinations, so long as $C(n,k) < 2^{64}$. The ranks for
        invalid combinations is undefined. Uses O(|combs| * k) memory.
    """
    c_arr = np.ascontiguousarray(np.atleast_2d(combs), dtype=np.int64)
    return _core.comb_rank_colex(c_arr, bool(is_sorted))


## Dummy version of the above; useful for testing
def _comb_rank_lex(c: Iterable[int], n: int) -> int:
    c_tup = tuple(sorted(c))
    k = len(c_tup)
    index = sum([comb(int(n - ci - 1), int(k - i)) for i, ci in enumerate(c_tup)])
    return int(comb(n, k) - index - 1)


## Dummy version of the above; useful for testing
def _comb_rank_colex(c: Iterable[int]) -> int:
    c_tup = tuple(sorted(c))
    k = len(c_tup)
    return sum([comb(ci, k - i) for i, ci in enumerate(reversed(c_tup))])


def comb_rank_lex(
    combs: ArrayLike, n: int, N: int | None = None, is_sorted: bool = False
) -> NDArray[np.uint64]:
    """Rank k-combinations from an n-element set in lexicographical order.

    This function maps 0-based `k`-combinations from `{0, ..., n - 1}` to their 0-based lexicographical ranks.

    Args:
        combs: Array-like of `k`-combinations.
        n: Number of elements in the underlying set.
        N: Binomial coefficient C(n,k), if known.
        is_sorted: Whether each combination is already sorted in ascending order. Defaults to False.

    Returns:
        Array of integer ranks for each combination.

    Notes:
        For valid combinations, the resulting ranks are guaranteed to be in the range {0, ..., C(n,k) - 1} and
        to be in bijection with their corresponding combinations, so long as $C(n,k) < 2^{64}$. The ranks for
        invalid combinations is undefined. Uses O(|combs| * k) memory.
    """
    c_arr = np.ascontiguousarray(np.atleast_2d(combs), dtype=np.int64)
    total = None if N is None else int(N)
    return _core.comb_rank_lex(c_arr, int(n), total, bool(is_sorted))


def _comb_unrank_colex(r: int, k: int) -> tuple[int, ...]:
    r"""Unrank a k-combination rank `r` back into the original combination in colexicographical order.

    This function uses a simple unranking process for testing purposes. For more efficient unranking, see `comb_to_rank`.

    When $k < n - k$, this function takes $O(k^2 (n - k))$ time, where n is
    the largest integer satisfying $0 <= r < C(n,k)$.

    Notes:
        Implements Algorithm 1 from [1].

    References:
        1. Kruchinin, Vladimir, et al. "Unranking Small Combinations of a Large Set in Co-Lexicographic Order." Algorithms 15.2 (2022): 36.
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


def comb_unrank_colex_findn(ranks: ArrayLike, k: int) -> NDArray[np.int64]:
    """Unrank colexicographical ranks using the `find_n`-bounded Rust kernel.

    This function maps colexicographical ranks to 0-based `k`-combinations using `find_n` to bound
    candidate search to 1-2 steps per position.

    Args:
        ranks: Scalar or 1D array of integer ranks.
        k: Size of the combinations.

    Returns:
        Array of shape `(k,)` for a scalar rank or `(m, k)` for `m` ranks.
    """
    return comb_unrank_colex(ranks, k)


def comb_unrank_lex_findn(ranks: ArrayLike, n: int, k: int) -> NDArray[np.int64]:
    """Unrank lexicographical ranks using the `find_n`-bounded colexicographical dual backend.

    This function uses the lex/colex dual relation `q = C(n, k) - 1 - r`.

    Args:
        ranks: Scalar or 1D array of integer ranks.
        n: Number of elements in the underlying set.
        k: Size of the combinations.

    Returns:
        Array of shape `(k,)` for a scalar rank or `(m, k)` for `m` ranks.
    """
    return comb_unrank_lex(ranks, n, k)


def comb_unrank_lex_vec(ranks: ArrayLike, n: int, k: int) -> NDArray[np.int64]:
    """Unrank lexicographical ranks (vectorized alias for benchmarking).

    This function delegates to `comb_unrank_lex`.
    """
    return comb_unrank_lex(ranks=ranks, n=n, k=k)


def comb_unrank_colex(ranks: ArrayLike, k: int) -> NDArray[np.int64]:
    """Unrank integer ranks into 0-based k-combinations in colexicographical order.

    This function inverts the colexicographical ranking bijection in `O(k)` time per rank.

    Args:
        ranks: Scalar or array of integer ranks.
        k: Size of the combinations.

    Returns:
        Array of shape `(k,)` for a scalar rank or `(m, k)` for `m` ranks.
    """
    r_arr = np.ascontiguousarray(np.atleast_1d(ranks), dtype=np.uint64)
    out = _core.comb_unrank_colex(r_arr, int(k))
    return out.ravel() if r_arr.size == 1 and np.ndim(ranks) == 0 else out


def comb_lex_successor(
    c: ArrayLike, n: int, k: int, rank: int
) -> tuple[NDArray[np.int64], int]:
    """Compute the next 0-based k-combination in lexicographical order and its rank.

    This function advances a combination by one step in lexicographical order, or initializes
    to `[0, 1, ..., k - 1]` at rank `0` when `rank == -1`.

    Args:
        c: Current `k`-combination with entries in `{0, ..., n - 1}`.
        n: Number of elements in the underlying set.
        k: Size of the combination.
        rank: Current rank, or `-1` to initialize.

    Returns:
        Tuple `(next_combination, next_rank)`.
    """
    arr = np.asarray(c, dtype=np.int64).ravel()
    next_arr, next_rank = _core.comb_lex_successor(
        arr.tolist(), int(n), int(k), int(rank)
    )
    return next_arr, int(next_rank)


def comb_to_rank(
    combs: ArrayLike | Iterator[Sequence[int]],
    n: int | None = None,
    k: int | None = None,
    order: Literal["lex", "colex"] = "colex",
    is_sorted: bool = False,
) -> NDArray[np.uint64]:
    """Rank k-combinations under either lexicographical or colexicographical order.

    This function dispatches to `comb_rank_lex` or `comb_rank_colex`.

    Args:
        combs: Array-like or iterator of `k`-combinations.
        n: Size of the underlying set (required when `order == "lex"`).
        k: Optional combination width when `combs` is an unsized generator.
        order: Canonical ordering, either `"lex"` or `"colex"`.
        is_sorted: Whether each combination is already sorted in ascending order.

    Returns:
        1D `uint64` array of integer ranks.
    """
    raw = list(combs) if isinstance(combs, Iterator) else combs
    c_arr = np.atleast_2d(np.asarray(raw, dtype=np.int64))
    if k is not None:
        c_arr = c_arr.reshape(-1, int(k))
    if order == "colex":
        return comb_rank_colex(c_arr, is_sorted=is_sorted)
    if order == "lex":
        ensure(n is not None, "n is required for lexicographical ranking")
        return comb_rank_lex(c_arr, n=int(n or 0), is_sorted=is_sorted)
    msg = f"Unknown order: {order!r} (expected 'lex' or 'colex')"
    raise ValueError(msg)


def rank_to_comb(
    ranks: ArrayLike,
    k: int,
    n: int | None = None,
    order: Literal["lex", "colex"] = "colex",
) -> NDArray[np.int64]:
    """Unrank integer ranks into k-combinations under lexicographical or colexicographical order.

    This function dispatches to `comb_unrank_lex` or `comb_unrank_colex`.

    Args:
        ranks: Scalar or 1D array of integer ranks.
        k: Size of each combination.
        n: Size of the underlying set (required when `order == "lex"`).
        order: Canonical ordering, either `"lex"` or `"colex"`.

    Returns:
        Array of shape `(k,)` for a scalar rank or `(m, k)` for `m` ranks.
    """
    if order == "colex":
        return comb_unrank_colex(ranks, k=int(k))
    if order == "lex":
        ensure(n is not None, "n is required for lexicographical unranking")
        return comb_unrank_lex(ranks, n=int(n or 0), k=int(k))
    msg = f"Unknown order: {order!r} (expected 'lex' or 'colex')"
    raise ValueError(msg)


class CombinationIterator(Iterator[NDArray[np.int64]]):
    """Batched iterator yielding chunks of k-combinations from a sequence."""

    def __init__(
        self,
        seq: int | Sequence[int] | NDArray[np.int64],
        k: int,
        batch_size: int = 1024,
        order: Literal["lex", "colex"] = "colex",
    ):
        is_int = isinstance(seq, (int, np.integer))
        arr = np.arange(int(seq), dtype=np.int64) if is_int else np.asarray(seq)
        self.seq = np.atleast_1d(arr)
        self.n = int(np.size(self.seq, axis=0))
        self.k = int(k)
        self._rank = 0
        self._N = comb(self.n, self.k)
        self._b = int(batch_size)
        self.order: Literal["lex", "colex"] = order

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
            rank_to_comb(ranks, k=self.k, n=self.n, order=self.order)
        )
        result = self.seq[indices]
        self._rank += len(ranks)
        return result

    def __repr__(self) -> str:
        msg = f"CombinationIterator over C({self.n},{self.k}) combinations"
        return msg


class Combinations(Iterable[NDArray[np.int64]]):
    """Lazy indexed view over all k-combinations of a sequence.

    This class represents the $\\binom{n}{k}$ combinations of an `n`-element sequence implicitly
    without materializing them in memory, supporting `len(view)`, random-access integer indexing
    `view[i]`, slicing `view[a:b:step]`, rank-array gather `view[ranks]`, and batched iteration.

    Args:
        seq: Integer ground-set size `n` (for `{0, ..., n - 1}`) or 1D sequence of `n` elements.
        k: Number of elements in each combination.
        batch_size: Number of combinations yielded per iteration chunk.
        order: Canonical ordering, either `"colex"` or `"lex"`.
    """

    def __init__(
        self,
        seq: int | Sequence[int] | NDArray[np.int64],
        k: int,
        batch_size: int = 1024,
        order: Literal["lex", "colex"] = "colex",
    ):  # support __getitem__
        is_int = isinstance(seq, (int, np.integer))
        self.seq = np.arange(int(seq), dtype=np.int64) if is_int else np.asarray(seq)
        self.n = int(self.seq.shape[0])
        self.k = int(k)
        self.batch_size = int(batch_size)
        self.order: Literal["lex", "colex"] = order

    def __len__(self) -> int:
        return comb(self.n, self.k)

    def __iter__(self) -> CombinationIterator:
        return CombinationIterator(self.seq, self.k, self.batch_size, self.order)

    def __getitem__(self, key: int | slice | NDArray[np.int64]) -> NDArray[np.int64]:
        total = len(self)
        if isinstance(key, int):
            r = key + total if key < 0 else key
            ensure(0 <= r < total, "combination index out of range")
            idx = rank_to_comb(r, k=self.k, n=self.n, order=self.order)
            return self.seq[idx]
        if isinstance(key, slice):
            start, stop, step = key.indices(total)
            ranks = np.arange(start, stop, step, dtype=np.uint64)
            idx = np.atleast_2d(
                rank_to_comb(ranks, k=self.k, n=self.n, order=self.order)
            )
            return self.seq[idx]
        ranks_arr = np.asarray(key, dtype=np.uint64)
        idx = np.atleast_2d(
            rank_to_comb(ranks_arr, k=self.k, n=self.n, order=self.order)
        )
        return self.seq[idx]

    def batched(self, batch_size: int = 1024) -> CombinationIterator:
        """Return a batched iterator yielding blocks of combinations of size `batch_size`."""
        return CombinationIterator(self.seq, self.k, batch_size, self.order)
        # unrank_comb_lex
        # unrank_comb_lex()  # vectorized


def find_n(r: int, k: int) -> int:
    r"""Compute an analytical lower bound for binomial coefficient inversion.

    This function determines an approximate value $n \in \mathbb{N}$ satisfying:

    $$ C(n-1, k) \leq r < C(n, k) $$

    in $\approx O(1)$ time.

    Args:
        r: Target binomial threshold or rank.
        k: Combination tuple size.

    Returns:
        Lower bound integer $n$ satisfying $n \le n^*$ where $C(n^* - 1, k) \le r < C(n^*, k)$.

    References:
        - Kruchinin, Vladimir, et al. "Unranking Small Combinations of a Large Set in Co-Lexicographic Order." Algorithms 15.2 (2022): 36.
    """
    # ensure(k > 0, "m must be greater than 0")
    return int(_core.find_n(int(r), int(k)))


def get_max_vertex(r: int, m: int, n: int, use_lb: bool = True, c_val: int = 0) -> int:
    """Find the smallest vertex index `w` satisfying `choose(w, m) > r` (1 + largest index with `r >= choose(w, m)`).

    This function combines the `find_n` analytical lower bound with optional early-exit linear probes
    and binary search over `[k_lb, n]`.
    """
    return int(_core.get_max_vertex(int(r), int(m), int(n), bool(use_lb), int(c_val)))


def inverse_choose(x: int, k: int, exact: bool = True) -> int:
    r"""Invert the binomial coefficient to find `n` such that `binom(n, k) = x`.

    This function recovers the integer $n$ satisfying:

    $$ \binom{n}{k} = \frac{n!}{k!(n - k)!} = x $$

    using the `find_n` analytical Stirling lower bound followed by threshold search in Rust.
    When `exact=True`, raises a `ValueError` if `x` is not an exact binomial coefficient for `k`.

    Args:
        x: Non-negative target binomial value.
        k: Subset cardinality (`k >= 1`).
        exact: When True, require `binom(n, k) == x` exactly; when False, return the floor `n`.

    Returns:
        Integer ground-set size `n`.

    References:
        - https://math.stackexchange.com/questions/103377/how-to-reverse-the-n-choose-k-formula
    """
    ensure(x >= 0, "x must be a non-negative integer")
    return int(_core.inverse_choose(int(x), int(k), bool(exact)))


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
    n_val = 0 if n is None else int(n)
    r_arr = np.ascontiguousarray(np.atleast_1d(ranks), dtype=np.uint64)
    out = _core.comb_boundary_ranks(r_arr, n_val, int(k), is_lex)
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
    return int(_core.multiset_count(int(n), int(k)))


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
    return _core.multiset_check(arr.tolist(), int(n))


def multiset_to_rank(
    multisets: ArrayLike,
    n: int | None = None,
    order: Literal["lex", "colex"] = "colex",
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
    n_val = 0 if n is None else int(n)
    m_arr = np.ascontiguousarray(np.atleast_2d(multisets), dtype=np.int64)
    return _core.multiset_rank(m_arr, n_val, is_lex, bool(is_sorted))


def rank_to_multiset(
    ranks: ArrayLike,
    k: int,
    n: int | None = None,
    order: Literal["lex", "colex"] = "colex",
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
    n_val = 0 if n is None else int(n)
    r_arr = np.ascontiguousarray(np.atleast_1d(ranks), dtype=np.uint64)
    out = _core.multiset_unrank(r_arr, n_val, int(k), is_lex)
    return out.ravel() if r_arr.size == 1 and np.ndim(ranks) == 0 else out


def multiset_lex_successor(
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
    next_arr, next_rank = _core.multiset_lex_successor(
        arr.tolist(), int(n), int(k), int(rank)
    )
    return next_arr, int(next_rank)
