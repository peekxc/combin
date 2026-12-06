"""Contains bijective pairing functions and 2D Morton (Z-order) space-filling curves on N^2 <-> N."""

from collections.abc import Callable, Iterator
from itertools import count
from typing import Literal, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _core
from .utility import ensure

PairingMethod: TypeAlias = Literal["cantor", "szudzik", "rosenberg_strong", "morton"]


def _as_pairs_2d(pairs: ArrayLike) -> NDArray[np.int64]:
    arr = np.asarray(pairs, dtype=np.int64)
    arr_2d = np.ascontiguousarray(np.atleast_2d(arr), dtype=np.int64)
    msg = "pairs must have shape (2,) or (m, 2)"
    ensure(arr_2d.ndim == 2 and arr_2d.shape[1] == 2, msg)
    return arr_2d


def _unrank_pairs_1d(
    ranks: ArrayLike,
    kernel: Callable[[NDArray[np.uint64]], NDArray[np.int64]],
) -> NDArray[np.int64]:
    r_arr = np.ascontiguousarray(np.atleast_1d(ranks), dtype=np.uint64)
    out = kernel(r_arr)
    return out.ravel() if r_arr.size == 1 and np.ndim(ranks) == 0 else out


def pair_check(pairs: ArrayLike, method: PairingMethod = "cantor") -> bool:
    """Check whether an array of 2D integer pairs lies in the valid domain of a pairing scheme.

    This function verifies that `pairs` has shape `(2,)` or `(m, 2)` with non-negative integer entries
    (and coordinates within `[0, 2^32 - 1]` when `method == "morton"`).

    Args:
        pairs: Single pair `(x, y)` or 2D array of shape `(m, 2)`.
        method: Pairing function scheme (`"cantor"`, `"szudzik"`, `"rosenberg_strong"`, or `"morton"`).

    Returns:
        True if all coordinate pairs are valid for `method`, False otherwise.
    """
    arr = np.asarray(pairs, dtype=np.int64)
    if arr.ndim == 1:
        if arr.size != 2:
            return False
        arr = arr.reshape(1, 2)
    elif arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] == 0:
        return False
    return _core.pair_check(arr.ravel().tolist(), int(arr.shape[0]), method == "morton")


def cantor_rank(pairs: ArrayLike) -> NDArray[np.uint64]:
    r"""Rank 2D non-negative integer pairs using Cantor's diagonal pairing function.

    This function evaluates Cantor's triangular bijection $\pi_{\text{cantor}}(x, y) = \frac{(x + y)(x + y + 1)}{2} + y$.

    Args:
        pairs: Array-like of shape `(2,)` or `(m, 2)` containing non-negative coordinate pairs `(x, y)`.

    Returns:
        1D `uint64` array of Cantor ranks.
    """
    return _core.cantor_rank(_as_pairs_2d(pairs))


def cantor_unrank(ranks: ArrayLike) -> NDArray[np.int64]:
    r"""Unrank non-negative integer ranks into 2D coordinate pairs using Cantor's inverse bijection.

    This function inverts Cantor's triangular pairing in exact 128-bit integer square-root arithmetic.

    Args:
        ranks: Scalar or 1D array of integer ranks.

    Returns:
        Array of shape `(2,)` for a scalar rank or `(m, 2)` for `m` ranks.
    """
    return _unrank_pairs_1d(ranks, _core.cantor_unrank)


def szudzik_rank(pairs: ArrayLike) -> NDArray[np.uint64]:
    r"""Rank 2D non-negative integer pairs using Szudzik's square-shell pairing function.

    This function maps `[0, M)^2` bijectively onto `[0, M^2)` with 100% square packing efficiency.

    Args:
        pairs: Array-like of shape `(2,)` or `(m, 2)` containing non-negative coordinate pairs `(x, y)`.

    Returns:
        1D `uint64` array of Szudzik ranks.
    """
    return _core.szudzik_rank(_as_pairs_2d(pairs))


def szudzik_unrank(ranks: ArrayLike) -> NDArray[np.int64]:
    r"""Unrank non-negative integer ranks into 2D coordinate pairs using Szudzik's inverse bijection.

    This function recovers $(x, y)$ from $q = \lfloor\sqrt{r}\rfloor$ and $d = r - q^2$.

    Args:
        ranks: Scalar or 1D array of integer ranks.

    Returns:
        Array of shape `(2,)` for a scalar rank or `(m, 2)` for `m` ranks.
    """
    return _unrank_pairs_1d(ranks, _core.szudzik_unrank)


def rosenberg_strong_rank(pairs: ArrayLike) -> NDArray[np.uint64]:
    r"""Rank 2D non-negative integer pairs using the continuous Rosenberg-Strong square-shell pairing function.

    This function evaluates $\pi_{\text{rs}}(x, y) = m^2 + m + x - y$ where $m = \max(x, y)$.

    Args:
        pairs: Array-like of shape `(2,)` or `(m, 2)` containing non-negative coordinate pairs `(x, y)`.

    Returns:
        1D `uint64` array of Rosenberg-Strong ranks.
    """
    return _core.rosenberg_strong_rank(_as_pairs_2d(pairs))


def rosenberg_strong_unrank(ranks: ArrayLike) -> NDArray[np.int64]:
    r"""Unrank non-negative integer ranks into 2D coordinate pairs using the Rosenberg-Strong inverse bijection.

    This function recovers $(x, y)$ from $m = \lfloor\sqrt{r}\rfloor$ and $d = r - m^2$.

    Args:
        ranks: Scalar or 1D array of integer ranks.

    Returns:
        Array of shape `(2,)` for a scalar rank or `(m, 2)` for `m` ranks.
    """
    return _unrank_pairs_1d(ranks, _core.rosenberg_strong_unrank)


def morton_rank(pairs: ArrayLike) -> NDArray[np.uint64]:
    r"""Encode 2D 32-bit unsigned coordinates `(x, y)` into 64-bit Morton codes (Z-order curve ranks).

    This function interleaves the binary digits of $x$ (even bit positions) and $y$ (odd bit positions).

    Args:
        pairs: Array-like of shape `(2,)` or `(m, 2)` with coordinates in `[0, 2^32 - 1]`.

    Returns:
        1D `uint64` array of 64-bit 2D Morton codes.
    """
    return _core.morton_rank(_as_pairs_2d(pairs))


def morton_unrank(ranks: ArrayLike) -> NDArray[np.int64]:
    r"""Decode 64-bit Morton codes (Z-order curve ranks) back into 2D coordinate pairs `(x, y)`.

    This function compacts the even bits into $x \in [0, 2^{32})$ and the odd bits into $y \in [0, 2^{32})$.

    Args:
        ranks: Scalar or 1D array of 64-bit Morton codes.

    Returns:
        Array of shape `(2,)` for a scalar rank or `(m, 2)` for `m` ranks.
    """
    return _unrank_pairs_1d(ranks, _core.morton_unrank)


def pair_rank(
    pairs: ArrayLike,
    method: PairingMethod = "cantor",
) -> NDArray[np.uint64]:
    """Rank 2D non-negative integer pairs under the chosen pairing function or space-filling curve.

    This function dispatches to `cantor_rank`, `szudzik_rank`, `rosenberg_strong_rank`, or `morton_rank`.

    Args:
        pairs: Single pair `(x, y)` or 2D array of shape `(m, 2)`.
        method: Pairing bijection (`"cantor"`, `"szudzik"`, `"rosenberg_strong"`, or `"morton"`).

    Returns:
        1D `uint64` array of integer ranks.
    """
    if method == "cantor":
        return cantor_rank(pairs)
    if method == "szudzik":
        return szudzik_rank(pairs)
    if method == "rosenberg_strong":
        return rosenberg_strong_rank(pairs)
    if method == "morton":
        return morton_rank(pairs)
    msg = f"Unknown pairing method: {method!r}"
    raise ValueError(msg)


def pair_unrank(
    ranks: ArrayLike,
    method: PairingMethod = "cantor",
) -> NDArray[np.int64]:
    """Unrank non-negative integer ranks into 2D pairs under the chosen pairing function or Z-order curve.

    This function dispatches to `cantor_unrank`, `szudzik_unrank`, `rosenberg_strong_unrank`, or `morton_unrank`.

    Args:
        ranks: Scalar or 1D array of integer ranks.
        method: Pairing bijection (`"cantor"`, `"szudzik"`, `"rosenberg_strong"`, or `"morton"`).

    Returns:
        Array of shape `(2,)` for a scalar rank or `(m, 2)` for `m` ranks.
    """
    if method == "cantor":
        return cantor_unrank(ranks)
    if method == "szudzik":
        return szudzik_unrank(ranks)
    if method == "rosenberg_strong":
        return rosenberg_strong_unrank(ranks)
    if method == "morton":
        return morton_unrank(ranks)
    msg = f"Unknown pairing method: {method!r}"
    raise ValueError(msg)


def pair_successor(
    pair: ArrayLike,
    rank: int = 0,
    method: PairingMethod = "cantor",
) -> tuple[NDArray[np.int64], int]:
    """Compute the next 2D coordinate pair and rank along a pairing curve.

    This function advances `(x, y)` to the successor state at `rank + 1`, or initializes to `(0, 0)`
    at rank `0` when `rank == -1`.

    Args:
        pair: Current 2D pair `(x, y)`.
        rank: Current rank, or `-1` to initialize to `(0, 0)` at rank `0`.
        method: Pairing bijection (`"cantor"`, `"szudzik"`, `"rosenberg_strong"`, or `"morton"`).

    Returns:
        Tuple `(next_pair, next_rank)`.
    """
    arr = np.asarray(pair, dtype=np.int64).ravel()
    return _core.pair_successor(arr.tolist(), rank, method)


def pair_enum(
    method: PairingMethod = "cantor",
    stop: int | None = None,
) -> Iterator[NDArray[np.int64]]:
    """Enumerate 2D lattice pairs `(x, y)` along the chosen pairing curve lazily as a generator.

    Args:
        method: Pairing bijection (`"cantor"`, `"szudzik"`, `"rosenberg_strong"`, or `"morton"`).
        stop: Optional exclusive upper rank bound (infinite generator when `None`).

    Yields:
        1D `int64` arrays of shape `(2,)`.
    """
    rank_iter = count() if stop is None else range(stop)
    for r in rank_iter:
        yield pair_unrank(r, method=method)
