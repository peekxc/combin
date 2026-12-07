"""Contains shared validation utilities, canonical array type aliases, and the IndexedFamily protocol."""

from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any, Protocol, TypeAlias, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray

IntArray: TypeAlias = NDArray[np.int64]
UIntArray: TypeAlias = NDArray[np.uint64]


@runtime_checkable
class IndexedFamily(Protocol):
    """Structural subtype for finite indexed combinatorial families.

    This protocol defines the uniform interface shared by lazy views over finite combinatorial
    families, enabling arbitrary composition inside [CartesianProduct][combin.product.CartesianProduct]
    without materializing factor spaces in memory.
    """

    def __len__(self) -> int:
        """Return the exact cardinality of the indexed family."""
        ...

    def rank(self, items: Any) -> int | NDArray[np.uint64]:
        """Map one element or a batch of elements to 0-based integer ranks."""
        ...

    def unrank(self, ranks: ArrayLike) -> Any:
        """Map a scalar rank or 1D array of ranks back to family elements."""
        ...

    def check(self, items: Any) -> bool:
        """Return whether one element or a batch of elements belongs to this family."""
        ...

    def __getitem__(self, key: int | slice | ArrayLike) -> Any:
        """Retrieve one element by integer rank, a slice, or a rank array."""
        ...

    def __iter__(self) -> Iterator[Any]:
        """Yield individual elements of the family in canonical rank order."""
        ...

    def __contains__(self, item: Any) -> bool:
        """Return whether `item` belongs to this indexed family."""
        ...

    def batched(self, batch_size: int | None = None) -> Iterator[Any]:
        """Yield consecutive rank-ordered batches of elements."""
        ...


def ensure(condition: bool, msg: str) -> None:
    """Validate a boolean precondition and raise a ValueError on failure.

    Args:
        condition: Precondition expression to check.
        msg: Error message raised when the condition is false.
    """
    if not condition:
        raise ValueError(msg)


def rank_1d_or_2d(
    items: ArrayLike,
    batch_fn: Callable[[NDArray[np.int64]], NDArray[np.uint64]],
) -> int | NDArray[np.uint64]:
    """Evaluate a batch sequence-ranking kernel on a 1D item or a 2D `(m, k)` batch.

    Args:
        items: 1D array-like of shape `(k,)` or 2D batch of shape `(m, k)`.
        batch_fn: Kernel mapping a contiguous 2D `(m, k)` `int64` array to 1D `uint64` ranks.

    Returns:
        Python `int` for a 1D input, or a 1D `uint64` array of length `m` for a 2D batch.
    """
    arr = np.asarray(items, dtype=np.int64)
    ensure(arr.ndim <= 2, "input array must be 1D (k,) or 2D (m, k)")
    arr_2d = np.ascontiguousarray(np.atleast_2d(arr), dtype=np.int64)
    out = batch_fn(arr_2d)
    return int(out[0]) if arr.ndim <= 1 else out


def unrank_scalar_or_1d(
    ranks: ArrayLike,
    batch_fn: Callable[[NDArray[np.uint64]], NDArray[np.int64]],
) -> NDArray[np.int64]:
    """Evaluate a batch unranking kernel on a scalar rank or a 1D array of `m` ranks.

    Args:
        ranks: Scalar integer rank or 1D array-like of `m` integer ranks.
        batch_fn: Kernel mapping a contiguous 1D `uint64` array of ranks to a 2D `(m, width)` `int64` array.

    Returns:
        1D `int64` array of shape `(width,)` for a scalar rank, or 2D `(m, width)` for a 1D batch.
    """
    raw = np.atleast_1d(np.asarray(ranks))
    if np.issubdtype(raw.dtype, np.signedinteger):
        ensure(bool(np.all(raw >= 0)), "illegal rank")
    r_arr = np.ascontiguousarray(raw, dtype=np.uint64)
    out = batch_fn(r_arr)
    return out.ravel() if r_arr.size == 1 and np.ndim(ranks) == 0 else out


def enum_ranks(
    total: int,
    unrank_fn: Callable[[int], NDArray[np.int64]],
) -> Iterator[NDArray[np.int64]]:
    """Yield every element of a finite indexed family by unranking `0..total-1`.

    Args:
        total: Exact cardinality of the indexed family.
        unrank_fn: Callable mapping a single rank `r` to its 1D element array.

    Yields:
        1D `int64` arrays in canonical rank order.
    """
    for r in range(total):
        yield unrank_fn(r)


def as_1d_array(seq: Sequence[Any] | NDArray[Any], msg: str) -> NDArray[Any]:
    """Convert a 1D sequence or array into a 1D NumPy array using standard sequence semantics."""
    arr = np.atleast_1d(seq if isinstance(seq, np.ndarray) else np.asarray(list(seq)))
    ensure(arr.ndim == 1, msg)
    return arr


def normalize_ground_set(
    seq: int | Sequence[Any] | NDArray[Any] | IndexedFamily,
) -> tuple[Any, int, bool]:
    """Normalize a ground-set specification into `(source, size, is_index_space)`.

    Args:
        seq: Non-negative integer size `n` (yielding `0..n-1`), 1D sequence, or `IndexedFamily`.

    Returns:
        Tuple `(source, size, is_index_space)` where `IndexedFamily` inputs are preserved lazily.
    """
    if isinstance(seq, IndexedFamily):
        return seq, len(seq), False
    if isinstance(seq, (int, np.integer)):
        n = seq if isinstance(seq, int) else int(seq)
        ensure(n >= 0, "ground-set size must be non-negative")
        return np.arange(n, dtype=np.int64), n, True
    arr = as_1d_array(seq, "ground-set sequence must be 1D")
    return arr, int(arr.shape[0]), False


def gather_tree(data: Any, indices: NDArray[np.int64]) -> Any:
    """Index axis 0 of every leaf array in `data` by `indices`."""
    if isinstance(data, tuple):
        return tuple(gather_tree(part, indices) for part in data)
    return np.asarray(data)[indices]


def materialize_family(family: IndexedFamily) -> Any:
    """Materialize all elements of `family`, preferring its bulk kernel when available."""
    bulk = getattr(family, "_materialize_all", None)
    if callable(bulk):
        return bulk()
    return family.unrank(np.arange(len(family), dtype=np.uint64))


def _field_spec(idx: int, part: NDArray[Any]) -> tuple[Any, ...]:
    name = f"f{idx}"
    return (name, part.dtype, part.shape[1:]) if part.ndim > 1 else (name, part.dtype)


def _soa_to_structured(data: Any, total: int) -> NDArray[Any]:
    if not isinstance(data, tuple):
        return np.asarray(data)
    parts = [_soa_to_structured(part, total) for part in data]
    fields: list[Any] = [_field_spec(i, part) for i, part in enumerate(parts)]
    out: NDArray[Any] = np.empty(total, dtype=np.dtype(fields))
    for i, part in enumerate(parts):
        out[f"f{i}"] = part
    return out


def materialize_as_ndarray(
    build_fn: Callable[[], Any],
    total: int,
    dtype: DTypeLike | None = None,
    copy: bool | None = None,
) -> NDArray[Any]:
    """Materialize a lazy family into a NumPy array for `__array__`."""
    ensure(
        copy is not False,
        "Cannot materialize a lazy IndexedFamily without allocating a new array",
    )
    arr = _soa_to_structured(build_fn(), total)
    return arr if dtype is None else arr.astype(dtype, copy=False)


def extract_batch_row(batch: Any, index: int) -> Any:
    """Extract row `index` from a batch array or nested struct-of-arrays tuple."""
    if isinstance(batch, tuple):
        return tuple(extract_batch_row(part, index) for part in batch)
    return batch[index]


def reshape_leading(data: Any, prefix: tuple[int, ...], drop: int = 1) -> Any:
    """Replace the first `drop` axes of every leaf array in `data` with `prefix`."""
    if isinstance(data, tuple):
        return tuple(reshape_leading(part, prefix, drop=drop) for part in data)
    arr = np.asarray(data)
    return arr.reshape(prefix + arr.shape[drop:])


def _extract_ndim_tree(data: Any) -> Any:
    if isinstance(data, tuple):
        return tuple(_extract_ndim_tree(part) for part in data)
    return np.asarray(data).ndim


def _collect_leaf_info(
    items: Any, schema: Any, width: int, out: list[tuple[bool, int]]
) -> bool:
    if isinstance(schema, tuple):
        if not isinstance(items, (tuple, list)) or len(items) != len(schema):
            return False
        return all(
            _collect_leaf_info(sub_item, sub_schema, width, out)
            for sub_item, sub_schema in zip(items, schema)
        )
    arr = np.asarray(items)
    delta = arr.ndim - schema
    if delta == 0 and arr.shape[0] == width:
        out.append((True, 1))
        return True
    if delta == 1 and arr.shape[1] == width:
        out.append((False, int(arr.shape[0])))
        return True
    return False


def _inspect_nested_items(
    items: Any, schema: Any, width: int
) -> tuple[bool, int] | None:
    leaf_info: list[tuple[bool, int]] = []
    if not _collect_leaf_info(items, schema, width, leaf_info) or not leaf_info:
        return None
    first = leaf_info[0]
    return first if all(entry == first for entry in leaf_info) else None


def build_label_lookup(seq: NDArray[Any]) -> dict[Any, int]:
    """Build a bijection dictionary mapping unique ground-set elements to 0-based indices.

    Args:
        seq: 1D array of ground-set elements.

    Returns:
        Dictionary mapping each element to its 0-based position in `seq`.
    """
    vals = seq.tolist()
    lookup: dict[Any, int] = {v: i for i, v in enumerate(vals)}
    ensure(
        len(lookup) == len(vals),
        "sequence elements must be unique to support ranking",
    )
    return lookup


def encode_label_matrix(
    arr_2d: NDArray[Any], lookup: dict[Any, int]
) -> NDArray[np.int64] | None:
    """Map a 2D array of labels into 0-based index coordinates using `lookup`.

    Args:
        arr_2d: 2D array of shape `(m, width)` containing candidate labels.
        lookup: Inverse map from ground-set label to 0-based integer index.

    Returns:
        Contiguous `(m, width)` `int64` index matrix, or `None` if any label is unknown.
    """
    m, width = arr_2d.shape
    try:
        indices = [lookup.get(v, -1) for v in arr_2d.ravel().tolist()]
    except TypeError:
        return None
    if -1 in indices:
        return None
    return np.asarray(indices, dtype=np.int64).reshape(m, width)


def prepare_ranks(ranks: ArrayLike, total: int) -> tuple[NDArray[np.uint64], bool]:
    """Validate and normalize scalar or 1D integer ranks into `[0, total)`.

    Args:
        ranks: Scalar integer rank or 1D array-like of integer ranks.
        total: Exact cardinality of the indexed family.

    Returns:
        Tuple `(ranks_u64, is_scalar)` with contiguous 1D `uint64` ranks.
    """
    is_scalar = np.ndim(ranks) == 0
    raw = np.atleast_1d(np.asarray(ranks))
    ensure(raw.ndim == 1, "ranks must be a scalar or 1D array")
    if raw.size == 0:
        return np.empty(0, dtype=np.uint64), False
    ensure(np.issubdtype(raw.dtype, np.integer), "ranks must have integer dtype")
    if np.issubdtype(raw.dtype, np.signedinteger):
        ensure(bool(np.all(raw >= 0)), "rank must be non-negative")
    r_arr = np.ascontiguousarray(raw, dtype=np.uint64)
    ensure(bool(np.all(r_arr < total)), f"rank out of bounds [0, {total})")
    return r_arr, is_scalar


def view_getitem(
    key: int | slice | ArrayLike,
    total: int,
    unrank_fn: Callable[[ArrayLike], Any],
    full_fn: Callable[[], Any] | None = None,
) -> Any:
    """Resolve integer, slice, or rank-array indexing against a finite indexed family.

    Args:
        key: Integer index (supporting negative indices), slice, or 1D array of ranks.
        total: Exact cardinality of the indexed family.
        unrank_fn: Callable mapping scalar or 1D rank inputs to family elements.
        full_fn: Optional bulk generator invoked for full-range slices (`[:]`).

    Returns:
        Single element for integer indexing, or batch output for slices and rank arrays.
    """
    if isinstance(key, (int, np.integer)):
        r = int(key)
        if r < 0:
            r += total
        if not (0 <= r < total):
            msg = f"index {int(key)} out of range for family of size {total}"
            raise IndexError(msg)
        return unrank_fn(r)
    if isinstance(key, slice):
        start, stop, step = key.indices(total)
        if full_fn is not None and start == 0 and stop == total and step == 1:
            return full_fn()
        ranks = np.arange(start, stop, step, dtype=np.uint64)
        return unrank_fn(ranks)
    return unrank_fn(key)


def iter_batches(
    total: int,
    batch_size: int,
    unrank_batch_fn: Callable[[NDArray[np.uint64]], Any],
) -> Iterator[Any]:
    """Yield consecutive rank-ordered batches across `[0, total)`.

    Args:
        total: Exact cardinality of the indexed family.
        batch_size: Maximum number of elements per yielded batch (`>= 1`).
        unrank_batch_fn: Callable mapping a 1D `uint64` rank chunk to a batch.

    Yields:
        Batches covering ranks `0..total-1`.
    """
    ensure(batch_size >= 1, "batch_size must be at least 1")
    for start in range(0, total, batch_size):
        stop = min(start + batch_size, total)
        yield unrank_batch_fn(np.arange(start, stop, dtype=np.uint64))


class _IndexedArrayView(Iterable[Any]):
    """Shared implementation for fixed-width views satisfying `IndexedFamily`."""

    _total: int
    _width: int
    batch_size: int
    _seq: NDArray[Any] | None
    _family: IndexedFamily | None
    _family_schema: Any
    _is_index_space: bool
    _lookup: dict[Any, int] | None
    _dtype: np.dtype[Any]

    def _init_view(
        self,
        total: int,
        width: int,
        batch_size: int,
        seq: Any = None,
        is_index_space: bool = True,
    ) -> None:
        ensure(batch_size >= 1, "batch_size must be at least 1")
        self._total = total
        self._width = width
        self.batch_size = batch_size
        self._family = seq if isinstance(seq, IndexedFamily) else None
        self._family_schema = None
        self._seq = None if is_index_space or self._family is not None else seq
        self._is_index_space = is_index_space
        self._lookup = None
        self._dtype = (
            np.dtype(np.int64)
            if is_index_space or self._seq is None
            else np.dtype(self._seq.dtype)
        )

    def _get_lookup(self) -> dict[Any, int]:
        if self._lookup is None:
            assert self._seq is not None
            self._lookup = build_label_lookup(self._seq)
        return self._lookup

    def _get_family_schema(self) -> Any:
        if self._family_schema is None:
            assert self._family is not None
            empty = self._family.unrank(np.empty(0, dtype=np.uint64))
            self._family_schema = _extract_ndim_tree(empty)
        return self._family_schema

    def _unrank_indices(self, ranks: NDArray[np.uint64]) -> NDArray[np.int64]:
        raise NotImplementedError

    def _rank_indices(self, idx_2d: NDArray[np.int64]) -> NDArray[np.uint64]:
        raise NotImplementedError

    def _check_indices(self, idx_2d: NDArray[np.int64]) -> bool:
        raise NotImplementedError

    def _flatten_family_items(self, items: Any) -> tuple[Any, bool, int] | None:
        info = _inspect_nested_items(items, self._get_family_schema(), self._width)
        if info is None:
            return None
        is_single, batch_len = info
        if is_single or batch_len == 0 or self._width == 0:
            return items, is_single, batch_len
        flat = reshape_leading(items, (batch_len * self._width,), drop=2)
        return flat, False, batch_len

    def _encode_family_items(self, items: Any) -> tuple[NDArray[np.int64] | None, bool]:
        assert self._family is not None
        parsed = self._flatten_family_items(items)
        if parsed is None:
            return None, True
        flat_items, is_single, batch_len = parsed
        if batch_len == 0 or self._width == 0:
            return np.empty((batch_len, self._width), dtype=np.int64), is_single
        try:
            sub_ranks = self._family.rank(flat_items)
        except (ValueError, TypeError):
            return None, is_single
        arr = np.asarray(sub_ranks, dtype=np.int64).reshape(batch_len, self._width)
        return np.ascontiguousarray(arr, dtype=np.int64), is_single

    def _encode_items(self, items: Any) -> tuple[NDArray[np.int64] | None, bool]:
        if self._family is not None:
            return self._encode_family_items(items)
        arr = np.asarray(items)
        if arr.ndim == 0 or arr.ndim > 2:
            return None, True
        is_single = arr.ndim == 1
        arr_2d = arr.reshape(1, arr.shape[0]) if is_single else arr
        if arr_2d.shape[1] != self._width:
            return None, is_single
        if arr_2d.shape[0] == 0 or self._width == 0:
            return np.empty(arr_2d.shape, dtype=np.int64), is_single
        if self._is_index_space:
            valid_dtype = np.issubdtype(arr_2d.dtype, np.integer) or np.issubdtype(
                arr_2d.dtype, np.bool_
            )
            if not valid_dtype:
                return None, is_single
            return np.ascontiguousarray(arr_2d, dtype=np.int64), is_single
        return encode_label_matrix(arr_2d, self._get_lookup()), is_single

    def _unrank_family(self, r_arr: NDArray[np.uint64], is_scalar: bool) -> Any:
        assert self._family is not None
        if r_arr.size == 0 or self._width == 0:
            empty_base = self._family.unrank(np.empty(0, dtype=np.uint64))
            if is_scalar:
                return empty_base
            return reshape_leading(empty_base, (r_arr.size, self._width), drop=1)
        idx = np.atleast_2d(self._unrank_indices(r_arr)).reshape(
            r_arr.size, self._width
        )
        flat_ranks = np.ascontiguousarray(idx.ravel(), dtype=np.uint64)
        decoded = self._family.unrank(flat_ranks)
        if is_scalar:
            return decoded
        return reshape_leading(decoded, (r_arr.size, self._width), drop=1)

    def __len__(self) -> int:
        return self._total

    def unrank(self, ranks: ArrayLike) -> Any:
        """Unrank a scalar rank or 1D array of ranks into family elements."""
        r_arr, is_scalar = prepare_ranks(ranks, self._total)
        if self._family is not None:
            return self._unrank_family(r_arr, is_scalar)
        if r_arr.size == 0:
            return np.empty((0, self._width), dtype=self._dtype)
        if self._width == 0:
            out: NDArray[Any] = np.empty((r_arr.size, 0), dtype=self._dtype)
        else:
            idx = np.atleast_2d(self._unrank_indices(r_arr)).reshape(
                r_arr.size, self._width
            )
            out = idx if self._is_index_space or self._seq is None else self._seq[idx]
        return out[0] if is_scalar else out

    def rank(self, items: Any) -> int | NDArray[np.uint64]:
        """Rank a single element or a batch of elements to 0-based ranks."""
        idx_2d, is_single = self._encode_items(items)
        ensure(idx_2d is not None, "items are outside the family domain")
        assert idx_2d is not None
        if idx_2d.shape[0] == 0:
            return np.empty(0, dtype=np.uint64)
        ensure(self._total > 0, "family is empty")
        if self._width == 0:
            ranks = np.zeros(idx_2d.shape[0], dtype=np.uint64)
        else:
            ranks = np.atleast_1d(
                np.asarray(self._rank_indices(idx_2d), dtype=np.uint64)
            )
        return int(ranks[0]) if is_single else ranks

    def _check_family_elements(self, items: Any) -> bool:
        assert self._family is not None
        parsed = self._flatten_family_items(items)
        if parsed is None:
            return False
        flat_items, _, batch_len = parsed
        if batch_len == 0 or self._width == 0:
            return True
        return self._family.check(flat_items)

    def check(self, items: Any) -> bool:
        """Check whether a single element or a batch belongs to this family."""
        if self._total == 0:
            return False
        try:
            idx_2d, _ = self._encode_items(items)
        except (ValueError, TypeError):
            return False
        if idx_2d is None or idx_2d.shape[0] == 0:
            return False
        if self._width == 0:
            return self._total == 1
        if self._family is not None and not self._check_family_elements(items):
            return False
        return self._check_indices(idx_2d)

    def _all_indices(self) -> NDArray[np.int64]:
        return self._unrank_indices(np.arange(self._total, dtype=np.uint64))

    def _materialize_all(self) -> Any:
        if self._family is not None:
            if self._total == 0 or self._width == 0:
                ranks = np.arange(self._total, dtype=np.uint64)
                return self._unrank_family(ranks, False)
            idx = np.atleast_2d(self._all_indices()).reshape(self._total, self._width)
            return gather_tree(materialize_family(self._family), idx)
        if self._total == 0 or self._width == 0:
            return np.empty((self._total, self._width), dtype=self._dtype)
        idx = np.atleast_2d(self._all_indices()).reshape(self._total, self._width)
        return idx if self._is_index_space or self._seq is None else self._seq[idx]

    def __array__(
        self,
        dtype: DTypeLike | None = None,
        copy: bool | None = None,
    ) -> NDArray[Any]:
        """Materialize the full indexed family as a NumPy array."""
        return materialize_as_ndarray(
            self._materialize_all, self._total, dtype=dtype, copy=copy
        )

    def __getitem__(self, key: int | slice | ArrayLike) -> Any:
        return view_getitem(key, self._total, self.unrank, self._materialize_all)

    def __contains__(self, item: Any) -> bool:
        return self.check(item)

    def batched(self, batch_size: int | None = None) -> Iterator[Any]:
        """Yield consecutive rank-ordered batches of elements."""
        size = self.batch_size if batch_size is None else batch_size
        return iter_batches(self._total, size, self.unrank)

    def __iter__(self) -> Iterator[Any]:
        if self._family is None:
            for chunk in self.batched(self.batch_size):
                yield from chunk
            return
        ensure(self.batch_size >= 1, "batch_size must be at least 1")
        for start in range(0, self._total, self.batch_size):
            stop = min(start + self.batch_size, self._total)
            chunk = self.unrank(np.arange(start, stop, dtype=np.uint64))
            for idx in range(stop - start):
                yield extract_batch_row(chunk, idx)


def _normalize_union_parts(
    parts: tuple[IndexedFamily | Sequence[IndexedFamily], ...],
) -> tuple[IndexedFamily, ...]:
    if (
        len(parts) == 1
        and isinstance(parts[0], Sequence)
        and not isinstance(parts[0], IndexedFamily)
    ):
        resolved = tuple(parts[0])
    else:
        resolved = tuple(p for p in parts if isinstance(p, IndexedFamily))
        ensure(
            len(resolved) == len(parts),
            "DisjointUnion parts must satisfy IndexedFamily",
        )
    ensure(len(resolved) >= 1, "DisjointUnion requires at least one part")
    all_valid = all(isinstance(p, IndexedFamily) for p in resolved)
    ensure(all_valid, "DisjointUnion parts must satisfy IndexedFamily")
    return resolved


class DisjointUnion(Iterable[NDArray[np.int64]]):
    """Lazy indexed disjoint union over heterogeneous combinatorial families.

    This class concatenates the rank ranges of one or more
    [IndexedFamily][combin.utility.IndexedFamily] views end-to-end without
    materializing their elements. Each element is represented as a two-column
    coordinate `(part_idx, local_rank)`, allowing uneven families with different
    internal shapes to compose inside higher-order views such as
    [CartesianProduct][combin.product.CartesianProduct] and
    [Combinations][combin.combinatorial.Combinations].

    Args:
        *parts: One or more `IndexedFamily` views, or a single sequence of views.
        batch_size: Default chunk size used when iterating with `batched()`.
    """

    def __init__(
        self,
        *parts: IndexedFamily | Sequence[IndexedFamily],
        batch_size: int = 1024,
    ) -> None:
        ensure(batch_size >= 1, "batch_size must be at least 1")
        self.parts: tuple[IndexedFamily, ...] = _normalize_union_parts(parts)
        raw_sizes = [len(p) for p in self.parts]
        total = sum(raw_sizes)
        ensure(total < (1 << 64), "DisjointUnion cardinality exceeds 64-bit uint64")
        self.sizes: NDArray[np.uint64] = np.array(raw_sizes, dtype=np.uint64)
        self.offsets: NDArray[np.uint64] = np.zeros(
            len(self.parts) + 1, dtype=np.uint64
        )
        np.cumsum(self.sizes, out=self.offsets[1:])
        self._total: int = total
        self.batch_size: int = batch_size

    def __len__(self) -> int:
        return self._total

    def __repr__(self) -> str:
        return f"DisjointUnion(parts={len(self.parts)}, total={self._total})"

    def unrank(self, ranks: ArrayLike) -> NDArray[np.int64]:
        """Map a scalar rank or 1D rank array to `(part_idx, local_rank)` coordinates."""
        r_arr, is_scalar = prepare_ranks(ranks, self._total)
        if r_arr.size == 0:
            return np.empty((0, 2), dtype=np.int64)
        part_idx = np.searchsorted(self.offsets[1:], r_arr, side="right").astype(
            np.int64
        )
        local_rank = (r_arr - self.offsets[part_idx]).astype(np.int64)
        out = np.column_stack([part_idx, local_rank])
        return out[0] if is_scalar else out

    def _parse_coords(self, items: Any) -> tuple[NDArray[np.int64] | None, bool]:
        try:
            arr = np.asarray(items)
        except ValueError:
            return None, True
        if arr.ndim not in (1, 2) or not np.issubdtype(arr.dtype, np.integer):
            return None, True
        is_single = arr.ndim == 1
        mat = arr.reshape(1, -1) if is_single else arr
        if mat.shape[1] != 2:
            return None, is_single
        return np.ascontiguousarray(mat, dtype=np.int64), is_single

    def rank(self, items: Any) -> int | NDArray[np.uint64]:
        """Map `(part_idx, local_rank)` coordinates back to global union ranks."""
        mat, is_single = self._parse_coords(items)
        ensure(
            mat is not None, "items must have shape (2,) or (m, 2) with integer dtype"
        )
        assert mat is not None
        if mat.shape[0] == 0:
            return np.empty(0, dtype=np.uint64)
        part_idx = mat[:, 0]
        local_rank = mat[:, 1]
        in_parts = bool(np.all((part_idx >= 0) & (part_idx < len(self.parts))))
        ensure(in_parts, "part index out of bounds")
        in_local = bool(
            np.all(
                (local_rank >= 0)
                & (local_rank.astype(np.uint64) < self.sizes[part_idx])
            )
        )
        ensure(in_local, "local rank out of bounds for its part")
        out = self.offsets[part_idx] + local_rank.astype(np.uint64)
        return int(out[0]) if is_single else out

    def check(self, items: Any) -> bool:
        """Return whether all `(part_idx, local_rank)` coordinates lie in the union."""
        mat, _ = self._parse_coords(items)
        if mat is None or mat.shape[0] == 0 or self._total == 0:
            return False
        part_idx = mat[:, 0]
        local_rank = mat[:, 1]
        if not bool(np.all((part_idx >= 0) & (part_idx < len(self.parts)))):
            return False
        return bool(
            np.all(
                (local_rank >= 0)
                & (local_rank.astype(np.uint64) < self.sizes[part_idx])
            )
        )

    def decode(self, rank: int) -> tuple[int, Any]:
        """Unrank a single integer into `(part_idx, decoded_part_element)`."""
        part_idx, local_rank = self.unrank(rank).tolist()
        return int(part_idx), self.parts[int(part_idx)].unrank(int(local_rank))

    def _materialize_all(self) -> NDArray[np.int64]:
        return self.unrank(np.arange(self._total, dtype=np.uint64))

    def __array__(
        self,
        dtype: DTypeLike | None = None,
        copy: bool | None = None,
    ) -> NDArray[Any]:
        """Materialize all `(part_idx, local_rank)` coordinates as an `(N, 2)` array."""
        return materialize_as_ndarray(
            self._materialize_all, self._total, dtype=dtype, copy=copy
        )

    def __getitem__(self, key: int | slice | ArrayLike) -> Any:
        return view_getitem(key, self._total, self.unrank, self._materialize_all)

    def __contains__(self, item: Any) -> bool:
        return self.check(item)

    def batched(self, batch_size: int | None = None) -> Iterator[NDArray[np.int64]]:
        """Yield consecutive rank-ordered batches of `(part_idx, local_rank)` rows."""
        size = self.batch_size if batch_size is None else batch_size
        return iter_batches(self._total, size, self.unrank)

    def __iter__(self) -> Iterator[NDArray[np.int64]]:
        for chunk in self.batched(self.batch_size):
            yield from chunk
