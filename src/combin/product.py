"""Contains functions and lazy views for enumerating, ranking, unranking, and checking Cartesian products."""

from collections.abc import Iterable, Iterator, Sequence
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _core
from .utility import ensure

ProductOrder: TypeAlias = Literal["lex", "colex"]


def _normalize_dims(dims: ArrayLike, repeat: int | None = None) -> list[int]:
    arr = np.asarray(dims, dtype=np.int64)
    if arr.ndim == 0:
        r = 1 if repeat is None else int(repeat)
        ensure(r >= 0, "repeat must be non-negative")
        return [int(arr.item())] * r
    flat = arr.ravel().tolist()
    if repeat is not None:
        r = int(repeat)
        ensure(r >= 0, "repeat must be non-negative")
        return flat * r
    return flat


def _as_tuples_2d(tuples: ArrayLike, k: int) -> NDArray[np.int64]:
    arr = np.asarray(tuples, dtype=np.int64)
    arr_2d = np.ascontiguousarray(np.atleast_2d(arr), dtype=np.int64)
    msg = f"tuples must have shape ({k},) or (m, {k})"
    ensure(arr_2d.ndim == 2 and arr_2d.shape[1] == k, msg)
    return arr_2d


def product_count(dims: ArrayLike, repeat: int | None = None) -> int:
    r"""Return the total number of tuples in the Cartesian product `[0, n_0) x ... x [0, n_{k-1})`.

    This function evaluates the mixed-radix product cardinality $N = \prod_{j=0}^{k-1} n_j$ with
    64-bit overflow detection.

    Args:
        dims: Sequence of radix bounds `(n_0, ..., n_{k-1})` or scalar base `n`.
        repeat: Optional repetition factor when `dims` is a scalar base or repeated block.

    Returns:
        Integer cardinality $\prod_{j=0}^{k-1} n_j$.
    """
    d_list = _normalize_dims(dims, repeat=repeat)
    return int(_core.product_count(d_list))


def product_check(
    tuples: ArrayLike, dims: ArrayLike, repeat: int | None = None
) -> bool:
    """Check whether one or more tuples belong to the mixed-radix grid `[0, n_0) x ... x [0, n_{k-1})`.

    This function verifies that every coordinate `x_j` satisfies `0 <= x_j < dims[j]`.

    Args:
        tuples: Candidate tuple of shape `(k,)` or batch of shape `(m, k)`.
        dims: Sequence of radix bounds `(n_0, ..., n_{k-1})` or scalar base `n`.
        repeat: Optional repetition factor for `dims`.

    Returns:
        True if all coordinates lie within `[0, dims[j])`, False otherwise.
    """
    d_list = _normalize_dims(dims, repeat=repeat)
    k = len(d_list)
    if k == 0:
        return False
    arr = np.asarray(tuples, dtype=np.int64)
    if arr.ndim == 1:
        if arr.size != k:
            return False
        arr = arr.reshape(1, k)
    elif arr.ndim != 2 or arr.shape[1] != k or arr.shape[0] == 0:
        return False
    return _core.product_check(arr.ravel().tolist(), int(arr.shape[0]), d_list)


def products(
    dims: ArrayLike,
    repeat: int | None = None,
    order: ProductOrder = "lex",
) -> NDArray[np.int64]:
    """Generate all mixed-radix Cartesian product tuples in lexicographical or colexicographical order.

    This function constructs the `(N, k)` matrix of index tuples in `[0, n_0) x ... x [0, n_{k-1})`.

    Args:
        dims: Sequence of radix bounds `(n_0, ..., n_{k-1})` or scalar base `n`.
        repeat: Optional repetition factor for `dims`.
        order: Canonical ordering, `"lex"` (row-major) or `"colex"` (column-major).

    Returns:
        Array of shape `(prod(dims), k)` containing all product tuples.
    """
    ensure(order in ("lex", "colex"), f"Unknown order: {order!r}")
    d_list = _normalize_dims(dims, repeat=repeat)
    return _core.products(d_list, order == "colex")


def product_rank_lex(
    tuples: ArrayLike, dims: ArrayLike, repeat: int | None = None
) -> NDArray[np.uint64]:
    r"""Rank mixed-radix tuples in lexicographical (row-major / C) order.

    This function evaluates the mixed-radix polynomial where the rightmost coordinate varies fastest:

    $$ \operatorname{rank}_{\text{lex}}(x; d) = \sum_{j=0}^{k-1} x_j \prod_{m=j+1}^{k-1} n_m $$

    Args:
        tuples: Single tuple `(k,)` or 2D batch `(m, k)` with entries in `0 <= x_j < n_j`.
        dims: Sequence of radix bounds `(n_0, ..., n_{k-1})` or scalar base `n`.
        repeat: Optional repetition factor for `dims`.

    Returns:
        1D `uint64` array of lexicographical ranks in `[0, prod(dims))`.
    """
    d_list = _normalize_dims(dims, repeat=repeat)
    arr_2d = _as_tuples_2d(tuples, len(d_list))
    return _core.product_rank_lex(arr_2d, d_list)


def product_rank_colex(
    tuples: ArrayLike, dims: ArrayLike, repeat: int | None = None
) -> NDArray[np.uint64]:
    r"""Rank mixed-radix tuples in colexicographical (column-major / Fortran) order.

    This function evaluates the mixed-radix polynomial where the leftmost coordinate varies fastest:

    $$ \operatorname{rank}_{\text{colex}}(x; d) = \sum_{j=0}^{k-1} x_j \prod_{m=0}^{j-1} n_m $$

    Args:
        tuples: Single tuple `(k,)` or 2D batch `(m, k)` with entries in `0 <= x_j < n_j`.
        dims: Sequence of radix bounds `(n_0, ..., n_{k-1})` or scalar base `n`.
        repeat: Optional repetition factor for `dims`.

    Returns:
        1D `uint64` array of colexicographical ranks in `[0, prod(dims))`.
    """
    d_list = _normalize_dims(dims, repeat=repeat)
    arr_2d = _as_tuples_2d(tuples, len(d_list))
    return _core.product_rank_colex(arr_2d, d_list)


def product_unrank_lex(
    ranks: ArrayLike, dims: ArrayLike, repeat: int | None = None
) -> NDArray[np.int64]:
    """Unrank integer ranks into mixed-radix tuples in lexicographical (row-major) order.

    This function extracts mixed-radix digits from rightmost coordinate `k - 1` down to `0`.

    Args:
        ranks: Scalar or 1D array of integer ranks in `[0, prod(dims))`.
        dims: Sequence of radix bounds `(n_0, ..., n_{k-1})` or scalar base `n`.
        repeat: Optional repetition factor for `dims`.

    Returns:
        Array of shape `(k,)` for a scalar rank or `(m, k)` for `m` ranks.
    """
    d_list = _normalize_dims(dims, repeat=repeat)
    r_arr = np.ascontiguousarray(np.atleast_1d(ranks), dtype=np.uint64)
    out = _core.product_unrank_lex(r_arr, d_list)
    return out.ravel() if r_arr.size == 1 and np.ndim(ranks) == 0 else out


def product_unrank_colex(
    ranks: ArrayLike, dims: ArrayLike, repeat: int | None = None
) -> NDArray[np.int64]:
    """Unrank integer ranks into mixed-radix tuples in colexicographical (column-major) order.

    This function extracts mixed-radix digits from leftmost coordinate `0` up to `k - 1`.

    Args:
        ranks: Scalar or 1D array of integer ranks in `[0, prod(dims))`.
        dims: Sequence of radix bounds `(n_0, ..., n_{k-1})` or scalar base `n`.
        repeat: Optional repetition factor for `dims`.

    Returns:
        Array of shape `(k,)` for a scalar rank or `(m, k)` for `m` ranks.
    """
    d_list = _normalize_dims(dims, repeat=repeat)
    r_arr = np.ascontiguousarray(np.atleast_1d(ranks), dtype=np.uint64)
    out = _core.product_unrank_colex(r_arr, d_list)
    return out.ravel() if r_arr.size == 1 and np.ndim(ranks) == 0 else out


def product_to_rank(
    tuples: ArrayLike,
    dims: ArrayLike,
    repeat: int | None = None,
    order: ProductOrder = "lex",
) -> NDArray[np.uint64]:
    """Rank mixed-radix Cartesian product tuples under lexicographical or colexicographical order.

    This function dispatches to `product_rank_lex` or `product_rank_colex`.

    Args:
        tuples: Single tuple `(k,)` or 2D batch `(m, k)`.
        dims: Sequence of radix bounds `(n_0, ..., n_{k-1})` or scalar base `n`.
        repeat: Optional repetition factor for `dims`.
        order: Canonical ordering, `"lex"` or `"colex"`.

    Returns:
        1D `uint64` array of integer ranks.
    """
    if order == "lex":
        return product_rank_lex(tuples, dims, repeat=repeat)
    if order == "colex":
        return product_rank_colex(tuples, dims, repeat=repeat)
    msg = f"Unknown order: {order!r} (expected 'lex' or 'colex')"
    raise ValueError(msg)


def rank_to_product(
    ranks: ArrayLike,
    dims: ArrayLike,
    repeat: int | None = None,
    order: ProductOrder = "lex",
) -> NDArray[np.int64]:
    """Unrank integer ranks into mixed-radix Cartesian product tuples under `"lex"` or `"colex"` order.

    This function dispatches to `product_unrank_lex` or `product_unrank_colex`.

    Args:
        ranks: Scalar or 1D array of integer ranks in `[0, prod(dims))`.
        dims: Sequence of radix bounds `(n_0, ..., n_{k-1})` or scalar base `n`.
        repeat: Optional repetition factor for `dims`.
        order: Canonical ordering, `"lex"` or `"colex"`.

    Returns:
        Array of shape `(k,)` for a scalar rank or `(m, k)` for `m` ranks.
    """
    if order == "lex":
        return product_unrank_lex(ranks, dims, repeat=repeat)
    if order == "colex":
        return product_unrank_colex(ranks, dims, repeat=repeat)
    msg = f"Unknown order: {order!r} (expected 'lex' or 'colex')"
    raise ValueError(msg)


def product_successor(
    t: ArrayLike,
    dims: ArrayLike,
    rank: int = 0,
    repeat: int | None = None,
    order: ProductOrder = "lex",
) -> tuple[NDArray[np.int64], int]:
    """Compute the next mixed-radix tuple in lexicographical or colexicographical odometer order.

    This function increments the mixed-radix odometer by one step, or initializes to `[0, ..., 0]`
    at rank `0` when `rank == -1`.

    Args:
        t: Current tuple of shape `(k,)`.
        dims: Sequence of radix bounds `(n_0, ..., n_{k-1})` or scalar base `n`.
        rank: Current rank, or `-1` to initialize.
        repeat: Optional repetition factor for `dims`.
        order: Canonical ordering, `"lex"` or `"colex"`.

    Returns:
        Tuple `(next_tuple, next_rank)`.
    """
    ensure(order in ("lex", "colex"), f"Unknown order: {order!r}")
    d_list = _normalize_dims(dims, repeat=repeat)
    arr = np.asarray(t, dtype=np.int64).ravel()
    next_arr, next_rank = _core.product_successor(
        arr.tolist(), d_list, int(rank), order == "colex"
    )
    return next_arr, int(next_rank)


class CartesianProductIterator(Iterator[NDArray[Any]]):
    """Batched iterator yielding chunks of Cartesian product tuples from component sequences."""

    def __init__(
        self,
        seqs: Sequence[NDArray[Any]],
        batch_size: int = 1024,
        order: ProductOrder = "lex",
    ):
        self.seqs = [np.atleast_1d(np.asarray(s)) for s in seqs]
        self.dims = [int(s.shape[0]) for s in self.seqs]
        self.k = len(self.dims)
        self._rank = 0
        self._N = product_count(self.dims)
        self._b = int(batch_size)
        self.order: ProductOrder = order
        dtypes = [s.dtype for s in self.seqs]
        self._dtype = np.result_type(*dtypes) if dtypes else np.int64

    def __iter__(self) -> "CartesianProductIterator":
        return self

    def __next__(self) -> NDArray[Any]:
        if self._rank >= self._N:
            raise StopIteration
        stop = min(self._rank + self._b, self._N)
        ranks = np.arange(self._rank, stop, dtype=np.uint64)
        idx = np.atleast_2d(rank_to_product(ranks, self.dims, order=self.order))
        out = np.empty((len(ranks), self.k), dtype=self._dtype)
        for j, seq in enumerate(self.seqs):
            out[:, j] = seq[idx[:, j]]
        self._rank += len(ranks)
        return out

    def __repr__(self) -> str:
        dims_str = " x ".join(str(d) for d in self.dims)
        return f"CartesianProductIterator over ({dims_str}) product"


class CartesianProduct(Iterable[NDArray[Any]]):
    """Lazy indexed view over the Cartesian product of one or more sequences.

    This class represents the mixed-radix product $S_0 \\times \\dots \\times S_{k-1}$ implicitly
    without materializing all $\\prod_j |S_j|$ tuples in memory, supporting `len(view)`, integer
    indexing `view[i]`, slicing `view[a:b:step]`, rank-array gather `view[ranks]`, and batched iteration.

    Args:
        *seqs: One or more 1D factor sequences.
        repeat: Number of times to repeat the sequence of factor sets.
        batch_size: Number of product tuples yielded per iteration chunk.
        order: Canonical ordering, `"lex"` (row-major) or `"colex"` (column-major).
    """

    def __init__(
        self,
        *seqs: Sequence[Any] | NDArray[Any],
        repeat: int = 1,
        batch_size: int = 1024,
        order: ProductOrder = "lex",
    ):
        valid = repeat >= 1 and len(seqs) >= 1
        ensure(valid, "at least one sequence and repeat >= 1 required")
        base_seqs = [np.atleast_1d(np.asarray(s)) for s in seqs]
        self.seqs: list[NDArray[Any]] = base_seqs * int(repeat)
        self.dims: list[int] = [int(s.shape[0]) for s in self.seqs]
        self.k = len(self.dims)
        self.batch_size = int(batch_size)
        self.order: ProductOrder = order
        self._total = product_count(self.dims)
        self._dtype = np.result_type(*[s.dtype for s in self.seqs])

    def __len__(self) -> int:
        return self._total

    def __iter__(self) -> CartesianProductIterator:
        return CartesianProductIterator(self.seqs, self.batch_size, order=self.order)

    def _gather(self, idx_2d: NDArray[np.int64]) -> NDArray[Any]:
        out = np.empty((idx_2d.shape[0], self.k), dtype=self._dtype)
        for j, seq in enumerate(self.seqs):
            out[:, j] = seq[idx_2d[:, j]]
        return out

    def __getitem__(self, key: int | slice | NDArray[np.int64]) -> NDArray[Any]:
        total = self._total
        if isinstance(key, int):
            r = key + total if key < 0 else key
            ensure(0 <= r < total, "Cartesian product index out of range")
            idx = np.atleast_2d(rank_to_product(r, self.dims, order=self.order))
            return self._gather(idx).ravel()
        if isinstance(key, slice):
            start, stop, step = key.indices(total)
            ranks = np.arange(start, stop, step, dtype=np.uint64)
            idx = np.atleast_2d(rank_to_product(ranks, self.dims, order=self.order))
            return self._gather(idx)
        ranks_arr = np.asarray(key, dtype=np.uint64)
        idx = np.atleast_2d(rank_to_product(ranks_arr, self.dims, order=self.order))
        return self._gather(idx)

    def batched(self, batch_size: int = 1024) -> CartesianProductIterator:
        """Return a batched iterator yielding blocks of Cartesian product rows."""
        return CartesianProductIterator(self.seqs, batch_size, order=self.order)
