"""Contains functions and lazy views for enumerating, ranking, unranking, and checking Cartesian products."""

from collections.abc import Iterable, Iterator, Sequence
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray

from . import _core
from .utility import (
    IndexedFamily,
    as_1d_array,
    build_label_lookup,
    encode_label_matrix,
    ensure,
    enum_ranks,
    extract_batch_row,
    gather_tree,
    iter_batches,
    materialize_as_ndarray,
    materialize_family,
    prepare_ranks,
    view_getitem,
)

ProductOrder: TypeAlias = Literal["lex", "colex", "gray"]
_PRODUCT_ORDERS = ("lex", "colex", "gray")


def _normalize_dims(dims: ArrayLike, repeat: int | None = None) -> list[int]:
    arr = np.asarray(dims, dtype=np.int64)
    if arr.ndim == 0:
        r = 1 if repeat is None else repeat
        ensure(r >= 0, "repeat must be non-negative")
        return [int(arr.item())] * r
    flat = arr.ravel().tolist()
    if repeat is not None:
        ensure(repeat >= 0, "repeat must be non-negative")
        return flat * repeat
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
    return _core.product_count(_normalize_dims(dims, repeat=repeat))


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
    """Generate all mixed-radix Cartesian product tuples in lexicographical, colexicographical, or Gray order.

    This function constructs the `(N, k)` matrix of index tuples in `[0, n_0) x ... x [0, n_{k-1})`.

    Args:
        dims: Sequence of radix bounds `(n_0, ..., n_{k-1})` or scalar base `n`.
        repeat: Optional repetition factor for `dims`.
        order: Canonical ordering, `"lex"` (row-major), `"colex"` (column-major), or `"gray"` (reflected mixed-radix Gray code).

    Returns:
        Array of shape `(prod(dims), k)` containing all product tuples.
    """
    ensure(order in _PRODUCT_ORDERS, f"Unknown order: {order!r}")
    return _core.products(_normalize_dims(dims, repeat=repeat), order)


def product_rank(
    tuples: ArrayLike,
    dims: ArrayLike,
    repeat: int | None = None,
    order: ProductOrder = "lex",
) -> NDArray[np.uint64]:
    """Rank mixed-radix Cartesian product tuples under `"lex"`, `"colex"`, or `"gray"` order.

    This function maps 0-based mixed-radix tuples to contiguous integer ranks in `[0, prod(dims))`.

    Args:
        tuples: Single tuple `(k,)` or 2D batch `(m, k)`.
        dims: Sequence of radix bounds `(n_0, ..., n_{k-1})` or scalar base `n`.
        repeat: Optional repetition factor for `dims`.
        order: Canonical ordering, `"lex"`, `"colex"`, or `"gray"`.

    Returns:
        1D `uint64` array of integer ranks.
    """
    ensure(order in _PRODUCT_ORDERS, f"Unknown order: {order!r}")
    d_list = _normalize_dims(dims, repeat=repeat)
    arr_2d = _as_tuples_2d(tuples, len(d_list))
    return _core.product_rank(arr_2d, d_list, order)


def product_unrank(
    ranks: ArrayLike,
    dims: ArrayLike,
    repeat: int | None = None,
    order: ProductOrder = "lex",
) -> NDArray[np.int64]:
    """Unrank integer ranks into mixed-radix Cartesian product tuples under `"lex"`, `"colex"`, or `"gray"` order.

    This function inverts `product_rank`, extracting mixed-radix digits for each rank in `[0, prod(dims))`.

    Args:
        ranks: Scalar or 1D array of integer ranks in `[0, prod(dims))`.
        dims: Sequence of radix bounds `(n_0, ..., n_{k-1})` or scalar base `n`.
        repeat: Optional repetition factor for `dims`.
        order: Canonical ordering, `"lex"`, `"colex"`, or `"gray"`.

    Returns:
        Array of shape `(k,)` for a scalar rank or `(m, k)` for `m` ranks.
    """
    ensure(order in _PRODUCT_ORDERS, f"Unknown order: {order!r}")
    d_list = _normalize_dims(dims, repeat=repeat)
    r_arr = np.ascontiguousarray(np.atleast_1d(ranks), dtype=np.uint64)
    out = _core.product_unrank(r_arr, d_list, order)
    return out.ravel() if r_arr.size == 1 and np.ndim(ranks) == 0 else out


def product_successor(
    t: ArrayLike,
    dims: ArrayLike,
    rank: int = 0,
    repeat: int | None = None,
    order: ProductOrder = "lex",
) -> tuple[NDArray[np.int64], int]:
    """Compute the next mixed-radix tuple in `"lex"`, `"colex"`, or `"gray"` order and its rank.

    This function advances the mixed-radix state by one step, or initializes to `[0, ..., 0]`
    at rank `0` when `rank == -1`.

    Args:
        t: Current tuple of shape `(k,)`.
        dims: Sequence of radix bounds `(n_0, ..., n_{k-1})` or scalar base `n`.
        rank: Current rank, or `-1` to initialize.
        repeat: Optional repetition factor for `dims`.
        order: Canonical ordering, `"lex"`, `"colex"`, or `"gray"`.

    Returns:
        Tuple `(next_tuple, next_rank)`.
    """
    ensure(order in _PRODUCT_ORDERS, f"Unknown order: {order!r}")
    d_list = _normalize_dims(dims, repeat=repeat)
    arr = np.asarray(t, dtype=np.int64).ravel()
    return _core.product_successor(arr.tolist(), d_list, rank, order)


def product_enum(
    dims: ArrayLike,
    repeat: int | None = None,
    order: ProductOrder = "lex",
) -> Iterator[NDArray[np.int64]]:
    """Enumerate all mixed-radix Cartesian product tuples lazily as a generator.

    This function yields each `(k,)` tuple in `[0, n_0) x ... x [0, n_{k-1})` in rank order.

    Args:
        dims: Sequence of radix bounds `(n_0, ..., n_{k-1})` or scalar base `n`.
        repeat: Optional repetition factor for `dims`.
        order: Canonical ordering, `"lex"`, `"colex"`, or `"gray"`.

    Yields:
        1D `int64` arrays of shape `(k,)`.
    """
    d_list = _normalize_dims(dims, repeat=repeat)
    total = _core.product_count(d_list)
    return enum_ranks(total, lambda r: product_unrank(r, d_list, order=order))


class CartesianProductIterator(Iterator[NDArray[Any]]):
    """Batched iterator yielding chunks of Cartesian product tuples from component sequences."""

    def __init__(
        self,
        seqs: Sequence[NDArray[Any]],
        batch_size: int = 1024,
        order: ProductOrder = "lex",
    ):
        self.seqs = [
            as_1d_array(s, "plain product factor sequences must be 1D") for s in seqs
        ]
        self.dims = [int(s.shape[0]) for s in self.seqs]
        self.k = len(self.dims)
        self._rank = 0
        self._N = product_count(self.dims)
        self._b = batch_size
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
        idx = np.atleast_2d(product_unrank(ranks, self.dims, order=self.order))
        out = np.empty((len(ranks), self.k), dtype=self._dtype)
        for j, seq in enumerate(self.seqs):
            out[:, j] = seq[idx[:, j]]
        self._rank += len(ranks)
        return out

    def __repr__(self) -> str:
        dims_str = " x ".join(str(d) for d in self.dims)
        return f"CartesianProductIterator over ({dims_str}) product"


def _normalize_factor(factor: Any) -> Any:
    if isinstance(factor, IndexedFamily):
        return factor
    return as_1d_array(factor, "plain product factor sequences must be 1D")


def _gather_composite_factor(factor: Any, col_idx: NDArray[np.int64]) -> Any:
    if isinstance(factor, IndexedFamily):
        return gather_tree(materialize_family(factor), col_idx)
    return factor[col_idx]


class CartesianProduct(Iterable[Any]):
    """Lazy indexed view over the Cartesian product of sequences or indexed families.

    This class represents the mixed-radix product $S_0 \\times \\dots \\times S_{k-1}$ implicitly
    without materializing all $\\prod_j |S_j|$ tuples in memory. Factors may be plain 1D sequences
    or arbitrary [IndexedFamily][combin.utility.IndexedFamily] views (including nested
    `CartesianProduct` instances), so products of indexed families are themselves rankable indexed
    families.

    Args:
        *seqs: One or more 1D factor sequences or `IndexedFamily` views.
        repeat: Number of times to repeat the sequence of factor sets.
        batch_size: Default number of product elements yielded per batch chunk.
        order: Canonical ordering, `"lex"`, `"colex"`, or `"gray"`.
    """

    def __init__(
        self,
        *seqs: Sequence[Any] | NDArray[Any] | IndexedFamily,
        repeat: int = 1,
        batch_size: int = 1024,
        order: ProductOrder = "lex",
    ):
        valid = repeat >= 1 and len(seqs) >= 1 and batch_size >= 1
        ensure(valid, "at least one factor, repeat >= 1, and batch_size >= 1 required")
        ensure(order in _PRODUCT_ORDERS, f"Unknown order: {order!r}")
        base_factors = [_normalize_factor(s) for s in seqs]
        self._is_composite = any(isinstance(f, IndexedFamily) for f in base_factors)
        self.factors: list[Any] = base_factors * repeat
        self.seqs: list[Any] = self.factors
        self.dims: list[int] = [len(f) for f in self.factors]
        self.k = len(self.dims)
        self.batch_size = batch_size
        self.order: ProductOrder = order
        self._total = product_count(self.dims)
        self._lookups: list[dict[Any, int] | None] = [None] * self.k
        self._dtype = (
            np.dtype(object)
            if self._is_composite
            else np.result_type(*[s.dtype for s in self.factors])
        )

    def __len__(self) -> int:
        return self._total

    def __repr__(self) -> str:
        dims_str = " x ".join(str(d) for d in self.dims)
        return f"CartesianProduct({dims_str}, order={self.order!r})"

    def _factor_lookup(self, col: int) -> dict[Any, int]:
        lookup = self._lookups[col]
        if lookup is None:
            factor = self.factors[col]
            seq = factor if self._is_composite else factor.astype(self._dtype)
            lookup = build_label_lookup(seq)
            self._lookups[col] = lookup
        return lookup

    def _gather_plain(self, idx_2d: NDArray[np.int64]) -> NDArray[Any]:
        out = np.empty((idx_2d.shape[0], self.k), dtype=self._dtype)
        for j, seq in enumerate(self.factors):
            out[:, j] = seq[idx_2d[:, j]]
        return out

    def _unrank_plain_batch(self, r_arr: NDArray[np.uint64]) -> NDArray[Any]:
        if r_arr.size == 0:
            return np.empty((0, self.k), dtype=self._dtype)
        idx = np.atleast_2d(product_unrank(r_arr, self.dims, order=self.order)).reshape(
            r_arr.size, self.k
        )
        return self._gather_plain(idx)

    def _unrank_composite_scalar(self, rank: int) -> tuple[Any, ...]:
        sub = product_unrank(rank, self.dims, order=self.order)
        return tuple(
            f.unrank(int(sub[j])) if isinstance(f, IndexedFamily) else f[int(sub[j])]
            for j, f in enumerate(self.factors)
        )

    def _unrank_composite_batch(self, r_arr: NDArray[np.uint64]) -> tuple[Any, ...]:
        if r_arr.size == 0:
            empty_u64 = np.empty(0, dtype=np.uint64)
            empty_i64 = np.empty(0, dtype=np.int64)
            return tuple(
                f.unrank(empty_u64) if isinstance(f, IndexedFamily) else f[empty_i64]
                for f in self.factors
            )
        sub = np.atleast_2d(product_unrank(r_arr, self.dims, order=self.order)).reshape(
            r_arr.size, self.k
        )
        return tuple(
            f.unrank(sub[:, j]) if isinstance(f, IndexedFamily) else f[sub[:, j]]
            for j, f in enumerate(self.factors)
        )

    def unrank(self, ranks: ArrayLike) -> Any:
        """Unrank a scalar rank or 1D array of ranks into product elements."""
        r_arr, is_scalar = prepare_ranks(ranks, self._total)
        if self._is_composite:
            if is_scalar:
                return self._unrank_composite_scalar(int(r_arr[0]))
            return self._unrank_composite_batch(r_arr)
        out = self._unrank_plain_batch(r_arr)
        return out[0] if is_scalar else out

    def _encode_plain_matrix(self, items: Any) -> tuple[NDArray[np.int64] | None, bool]:
        arr = np.asarray(items)
        if arr.ndim == 0 or arr.ndim > 2:
            return None, True
        is_single = arr.ndim == 1
        arr_2d = arr.reshape(1, arr.shape[0]) if is_single else arr
        if arr_2d.shape[1] != self.k:
            return None, is_single
        if arr_2d.shape[0] == 0:
            return np.empty((0, self.k), dtype=np.int64), is_single
        cols: list[NDArray[np.int64]] = []
        for j in range(self.k):
            encoded = encode_label_matrix(arr_2d[:, j : j + 1], self._factor_lookup(j))
            if encoded is None:
                return None, is_single
            cols.append(encoded[:, 0])
        return np.ascontiguousarray(np.column_stack(cols), dtype=np.int64), is_single

    def _encode_plain_factor(
        self, col: int, values: Any
    ) -> tuple[NDArray[np.int64] | None, bool]:
        arr = np.asarray(values)
        lookup = self._factor_lookup(col)
        if arr.ndim == 0:
            try:
                idx = lookup.get(arr.item(), -1)
            except TypeError:
                return None, True
            return (None if idx == -1 else np.array([idx], dtype=np.int64)), True
        if arr.ndim != 1:
            return None, False
        if arr.size == 0:
            return np.empty(0, dtype=np.int64), False
        encoded = encode_label_matrix(arr.reshape(-1, 1), lookup)
        return (None if encoded is None else encoded[:, 0]), False

    def _rank_composite_factor(
        self, col: int, value: Any
    ) -> tuple[NDArray[np.int64], bool]:
        factor = self.factors[col]
        if isinstance(factor, IndexedFamily):
            res = factor.rank(value)
            if isinstance(res, int):
                return np.array([res], dtype=np.int64), True
            if isinstance(res, np.integer):
                return np.array([int(res)], dtype=np.int64), True
            return np.asarray(res, dtype=np.int64).ravel(), False
        encoded, is_single = self._encode_plain_factor(col, value)
        ensure(encoded is not None, f"factor {col} value is outside its domain")
        assert encoded is not None
        return encoded, is_single

    def _rank_plain(self, items: Any) -> int | NDArray[np.uint64]:
        idx_mat, is_single = self._encode_plain_matrix(items)
        ensure(idx_mat is not None, "items are outside the Cartesian product domain")
        assert idx_mat is not None
        if idx_mat.shape[0] == 0:
            return np.empty(0, dtype=np.uint64)
        ensure(self._total > 0, "Cartesian product is empty")
        ranks = product_rank(idx_mat, self.dims, order=self.order)
        return int(ranks[0]) if is_single else ranks

    def _rank_composite(self, items: Any) -> int | NDArray[np.uint64]:
        valid = isinstance(items, (tuple, list)) and len(items) == self.k
        ensure(valid, f"composite product item must be a length-{self.k} tuple")
        cols: list[NDArray[np.int64]] = []
        singles: list[bool] = []
        for j in range(self.k):
            col_arr, col_single = self._rank_composite_factor(j, items[j])
            cols.append(col_arr)
            singles.append(col_single)
        all_single = all(singles)
        ensure(all_single or not any(singles), "mixed scalar and batch factor inputs")
        lengths = {int(c.shape[0]) for c in cols}
        ensure(len(lengths) == 1, "factor batch lengths must match")
        batch_len = next(iter(lengths))
        if batch_len == 0:
            return np.empty(0, dtype=np.uint64)
        ensure(self._total > 0, "Cartesian product is empty")
        idx_mat = np.ascontiguousarray(np.column_stack(cols), dtype=np.int64)
        ranks = product_rank(idx_mat, self.dims, order=self.order)
        return int(ranks[0]) if all_single else ranks

    def rank(self, items: Any) -> int | NDArray[np.uint64]:
        """Rank a single product element or a batch of elements to 0-based ranks."""
        if self._is_composite:
            return self._rank_composite(items)
        return self._rank_plain(items)

    def _check_composite(self, items: Any) -> bool:
        if not isinstance(items, (tuple, list)) or len(items) != self.k:
            return False
        try:
            res = self._rank_composite(items)
        except (ValueError, TypeError):
            return False
        if not isinstance(res, int) and res.size == 0:
            return False
        return all(
            f.check(items[j])
            for j, f in enumerate(self.factors)
            if isinstance(f, IndexedFamily)
        )

    def check(self, items: Any) -> bool:
        """Check whether an element or batch belongs to this Cartesian product."""
        if self._total == 0:
            return False
        if self._is_composite:
            return self._check_composite(items)
        try:
            idx_mat, _ = self._encode_plain_matrix(items)
        except (ValueError, TypeError):
            return False
        return idx_mat is not None and idx_mat.shape[0] > 0

    def _materialize_all(self) -> Any:
        if self._total == 0:
            if self._is_composite:
                return self._unrank_composite_batch(np.empty(0, dtype=np.uint64))
            return np.empty((0, self.k), dtype=self._dtype)
        idx = products(self.dims, order=self.order)
        if not self._is_composite:
            return self._gather_plain(idx)
        return tuple(
            _gather_composite_factor(f, idx[:, j]) for j, f in enumerate(self.factors)
        )

    def __array__(
        self,
        dtype: DTypeLike | None = None,
        copy: bool | None = None,
    ) -> NDArray[Any]:
        """Materialize the full Cartesian product as a NumPy array."""
        return materialize_as_ndarray(
            self._materialize_all, self._total, dtype=dtype, copy=copy
        )

    def __getitem__(self, key: int | slice | ArrayLike) -> Any:
        return view_getitem(key, self._total, self.unrank, self._materialize_all)

    def __contains__(self, item: Any) -> bool:
        return self.check(item)

    def batched(self, batch_size: int | None = None) -> Iterator[Any]:
        """Return a batched iterator yielding chunks of Cartesian product elements."""
        size = self.batch_size if batch_size is None else batch_size
        if not self._is_composite:
            ensure(size >= 1, "batch_size must be at least 1")
            return CartesianProductIterator(self.factors, size, order=self.order)
        return iter_batches(self._total, size, self._unrank_composite_batch)

    def __iter__(self) -> Iterator[Any]:
        if not self._is_composite:
            for chunk in self.batched(self.batch_size):
                yield from chunk
            return
        ensure(self.batch_size >= 1, "batch_size must be at least 1")
        for start in range(0, self._total, self.batch_size):
            stop = min(start + self.batch_size, self._total)
            ranks = np.arange(start, stop, dtype=np.uint64)
            chunk = self._unrank_composite_batch(ranks)
            for idx in range(stop - start):
                yield extract_batch_row(chunk, idx)
