"""Contains functions and lazy views for enumerating, ranking, unranking, and checking power-set subsets as binary indicator matrices."""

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
    unrank_scalar_or_1d,
)

SubsetOrder: TypeAlias = Literal["lex", "colex", "gray", "size"]
_SUBSET_ORDERS = ("lex", "colex", "gray", "size")


def subset_count(n: int) -> int:
    r"""Return the number of subsets of an `n`-element set (`2^n`).

    This function evaluates the power-set cardinality $\lvert \mathcal{P}(X) \rvert = 2^n$.

    Args:
        n: Number of elements in the ground set (`0 <= n < 64`).

    Returns:
        Integer cardinality $2^n$.
    """
    ensure(0 <= n < 64, "n must satisfy 0 <= n < 64 for 64-bit subset counts")
    return _core.subset_count(n)


def subset_check(indicators: ArrayLike) -> bool:
    """Check whether one or more binary indicator vectors lie in `{0, 1}^n`.

    This function verifies that every entry is `0` or `1` with non-empty width `n >= 1`.

    Args:
        indicators: 1D indicator vector of shape `(n,)` or 2D indicator matrix `(m, n)`.

    Returns:
        True if all entries lie in `{0, 1}`, False otherwise.
    """
    arr = np.asarray(indicators, dtype=np.int64)
    if arr.ndim == 0 or arr.size == 0 or arr.ndim > 2:
        return False
    arr_2d = arr.reshape(1, -1) if arr.ndim == 1 else arr
    return _core.subset_check(
        arr_2d.ravel().tolist(), int(arr_2d.shape[0]), int(arr_2d.shape[1])
    )


def subset_rank(
    indicators: ArrayLike,
    order: SubsetOrder = "lex",
) -> NDArray[np.uint64]:
    """Rank binary indicator vectors in `{0, 1}^n` under `"lex"`, `"colex"`, `"gray"`, or `"size"` order.

    This function delegates `"lex"`, `"colex"`, and `"gray"` (binary reflected Gray code) to
    `product_rank` on `[0, 2)^n`, and `"size"` (cardinality-ordered) to `comb_rank` across sizes `k = 0..n`.

    Args:
        indicators: Single indicator vector `(n,)` or 2D indicator matrix `(m, n)` with entries in `{0, 1}`.
        order: Canonical ordering, `"lex"`, `"colex"`, `"gray"`, or `"size"`.

    Returns:
        1D `uint64` array of ranks in `[0, 2^n)`.
    """
    ensure(order in _SUBSET_ORDERS, f"Unknown order: {order!r}")
    arr_2d = np.ascontiguousarray(np.atleast_2d(indicators), dtype=np.int64)
    return _core.subset_rank(arr_2d, order)


def subset_unrank(
    ranks: ArrayLike,
    n: int,
    order: SubsetOrder = "lex",
) -> NDArray[np.int64]:
    """Unrank integer ranks into binary indicator vectors in `{0, 1}^n`.

    This function reconstructs each subset's `n`-bit indicator vector under `"lex"`, `"colex"`,
    `"gray"` (binary reflected Gray code), or `"size"` (cardinality-ordered) traversal.

    Args:
        ranks: Scalar or 1D array of integer ranks in `[0, 2^n)`.
        n: Number of elements in the ground set.
        order: Canonical ordering, `"lex"`, `"colex"`, `"gray"`, or `"size"`.

    Returns:
        Indicator vector of shape `(n,)` for a scalar rank or `(m, n)` for `m` ranks.
    """
    ensure(order in _SUBSET_ORDERS, f"Unknown order: {order!r}")
    ensure(0 <= n < 64, "n must satisfy 0 <= n < 64")
    return unrank_scalar_or_1d(ranks, lambda r: _core.subset_unrank(r, n, order))


def subsets(n: int, order: SubsetOrder = "lex") -> NDArray[np.int64]:
    """Generate all `2^n` subsets of `{0, ..., n - 1}` as a `(2^n, n)` binary indicator matrix.

    Args:
        n: Number of elements in the ground set.
        order: Canonical ordering, `"lex"`, `"colex"`, `"gray"`, or `"size"`.

    Returns:
        Binary indicator matrix of shape `(2^n, n)` with entries in `{0, 1}`.
    """
    ensure(order in _SUBSET_ORDERS, f"Unknown order: {order!r}")
    return _core.subsets(n, order)


def subset_successor(
    indicator: ArrayLike,
    rank: int = 0,
    order: SubsetOrder = "lex",
) -> tuple[NDArray[np.int64], int]:
    """Compute the next binary subset indicator vector in the chosen order and its rank.

    Passing `rank == -1` initializes to the empty subset `[0, ..., 0]` at rank `0`.

    Args:
        indicator: Current binary indicator vector of shape `(n,)`.
        rank: Current rank, or `-1` to initialize.
        order: Canonical ordering, `"lex"`, `"colex"`, `"gray"`, or `"size"`.

    Returns:
        Tuple `(next_indicator, next_rank)`.
    """
    ensure(order in _SUBSET_ORDERS, f"Unknown order: {order!r}")
    arr = np.asarray(indicator, dtype=np.int64).ravel()
    ensure(arr.size >= 1, "indicator must be non-empty")
    return _core.subset_successor(arr.tolist(), rank, order)


def subset_enum(n: int, order: SubsetOrder = "lex") -> Iterator[NDArray[np.int64]]:
    """Enumerate all `2^n` subset indicator vectors lazily as a generator.

    Args:
        n: Number of elements in the ground set.
        order: Canonical ordering, `"lex"`, `"colex"`, `"gray"`, or `"size"`.

    Yields:
        1D `int64` binary indicator arrays of shape `(n,)`.
    """
    total = subset_count(n)
    return enum_ranks(total, lambda r: subset_unrank(r, n=n, order=order))


class Subsets(_IndexedArrayView):
    """Lazy indexed view over the power set `P(X)` represented as binary indicator vectors.

    This class indexes all $2^n$ subsets of an `n`-element set without materializing them in memory,
    implementing [IndexedFamily][combin.utility.IndexedFamily]. Indexing and unranking return `(n,)`
    or `(m, n)` binary indicator masks, while `select(rank)` gathers the selected elements of `seq`.

    Args:
        seq: Integer ground-set size `n` (for `{0, ..., n - 1}`), 1D sequence of `n` elements, or an `IndexedFamily` view (`len(seq) < 64`).
        batch_size: Default number of indicator rows yielded per batch chunk.
        order: Canonical ordering, `"lex"`, `"colex"`, `"gray"`, or `"size"`.
    """

    def __init__(
        self,
        seq: int | Sequence[Any] | NDArray[Any] | IndexedFamily,
        batch_size: int = 1024,
        order: SubsetOrder = "lex",
    ):
        ensure(order in _SUBSET_ORDERS, f"Unknown order: {order!r}")
        source, n, _ = normalize_ground_set(seq)
        self.seq = source
        self.n = n
        self.order: SubsetOrder = order
        self._init_view(
            total=subset_count(self.n),
            width=self.n,
            batch_size=batch_size,
            is_index_space=True,
        )

    def __repr__(self) -> str:
        return f"Subsets(n={self.n}, order={self.order!r})"

    def _all_indices(self) -> NDArray[np.int64]:
        return subsets(self.n, order=self.order)

    def _unrank_indices(self, ranks: NDArray[np.uint64]) -> NDArray[np.int64]:
        return subset_unrank(ranks, n=self.n, order=self.order)

    def _rank_indices(self, idx_2d: NDArray[np.int64]) -> NDArray[np.uint64]:
        return subset_rank(idx_2d, order=self.order)

    def _check_indices(self, idx_2d: NDArray[np.int64]) -> bool:
        return bool(np.all((idx_2d == 0) | (idx_2d == 1)))

    def select(self, rank: int) -> Any:
        """Return the elements of `seq` selected by the subset at `rank`."""
        mask = self[rank].astype(bool)
        if isinstance(self.seq, IndexedFamily):
            return self.seq.unrank(np.flatnonzero(mask).astype(np.uint64))
        return self.seq[mask]
