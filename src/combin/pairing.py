"""Contains bijective pairing functions and 2D Morton (Z-order) space-filling curves on N^2 <-> N."""

from typing import Literal, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _core
from .utility import ensure

PairingMethod: TypeAlias = Literal["cantor", "szudzik", "rosenberg_strong", "morton"]


def _as_pairs_2d(pairs: ArrayLike) -> tuple[NDArray[np.int64], bool]:
    arr = np.asarray(pairs, dtype=np.int64)
    is_single = arr.ndim == 1
    arr_2d = np.ascontiguousarray(np.atleast_2d(arr), dtype=np.int64)
    msg = "pairs must have shape (2,) or (m, 2)"
    ensure(arr_2d.ndim == 2 and arr_2d.shape[1] == 2, msg)
    return arr_2d, is_single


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
    is_morton = method == "morton"
    return _core.pair_check(arr.ravel().tolist(), int(arr.shape[0]), is_morton)


def cantor_rank(pairs: ArrayLike) -> NDArray[np.uint64]:
    r"""Rank 2D non-negative integer pairs using Cantor's diagonal pairing function.

    This function evaluates Cantor's triangular bijection $\pi_{\text{cantor}} : \mathbb{N}^2 \to \mathbb{N}$:

    $$ \pi_{\text{cantor}}(x, y) = \frac{(x + y)(x + y + 1)}{2} + y $$

    Args:
        pairs: Array-like of shape `(2,)` or `(m, 2)` containing non-negative coordinate pairs `(x, y)`.

    Returns:
        1D `uint64` array of Cantor ranks.
    """
    arr_2d, _ = _as_pairs_2d(pairs)
    return _core.cantor_rank(arr_2d)


def cantor_unrank(ranks: ArrayLike) -> NDArray[np.int64]:
    r"""Unrank non-negative integer ranks into 2D coordinate pairs using Cantor's inverse bijection.

    This function inverts Cantor's triangular pairing function in exact 128-bit integer square-root arithmetic:

    $$ w = \left\lfloor \frac{\lfloor\sqrt{8r + 1}\rfloor - 1}{2} \right\rfloor, \qquad y = r - \frac{w(w + 1)}{2}, \qquad x = w - y $$

    Args:
        ranks: Scalar or 1D array of integer ranks.

    Returns:
        Array of shape `(2,)` for a scalar rank or `(m, 2)` for `m` ranks.
    """
    r_arr = np.ascontiguousarray(np.atleast_1d(ranks), dtype=np.uint64)
    out = _core.cantor_unrank(r_arr)
    return out.ravel() if r_arr.size == 1 and np.ndim(ranks) == 0 else out


def szudzik_rank(pairs: ArrayLike) -> NDArray[np.uint64]:
    r"""Rank 2D non-negative integer pairs using Szudzik's square-shell pairing function.

    This function maps `[0, M)^2` bijectively onto `[0, M^2)` with 100% square packing efficiency:

    $$
    \pi_{\text{szudzik}}(x, y) =
    \begin{cases}
        x^2 + x + y, & x \ge y, \\
        y^2 + x, & x < y .
    \end{cases}
    $$

    Args:
        pairs: Array-like of shape `(2,)` or `(m, 2)` containing non-negative coordinate pairs `(x, y)`.

    Returns:
        1D `uint64` array of Szudzik ranks.
    """
    arr_2d, _ = _as_pairs_2d(pairs)
    return _core.szudzik_rank(arr_2d)


def szudzik_unrank(ranks: ArrayLike) -> NDArray[np.int64]:
    r"""Unrank non-negative integer ranks into 2D coordinate pairs using Szudzik's inverse bijection.

    This function inverts Szudzik's square-shell pairing via $q = \lfloor\sqrt{r}\rfloor$ and $d = r - q^2$:

    $$
    \pi_{\text{szudzik}}^{-1}(r) =
    \begin{cases}
        (d,\; q), & d < q, \\
        (q,\; d - q), & d \ge q .
    \end{cases}
    $$

    Args:
        ranks: Scalar or 1D array of integer ranks.

    Returns:
        Array of shape `(2,)` for a scalar rank or `(m, 2)` for `m` ranks.
    """
    r_arr = np.ascontiguousarray(np.atleast_1d(ranks), dtype=np.uint64)
    out = _core.szudzik_unrank(r_arr)
    return out.ravel() if r_arr.size == 1 and np.ndim(ranks) == 0 else out


def rosenberg_strong_rank(pairs: ArrayLike) -> NDArray[np.uint64]:
    r"""Rank 2D non-negative integer pairs using the continuous Rosenberg-Strong square-shell pairing function.

    This function orders pairs along each $\ell_\infty$ square shell $m = \max(x, y)$ continuously from
    $(0, m) \to (m, m) \to (m, 0)$ with Manhattan step distance 1 inside each shell:

    $$ \pi_{\text{rs}}(x, y) = m^2 + m + x - y, \qquad m = \max(x, y) $$

    Args:
        pairs: Array-like of shape `(2,)` or `(m, 2)` containing non-negative coordinate pairs `(x, y)`.

    Returns:
        1D `uint64` array of Rosenberg-Strong ranks.
    """
    arr_2d, _ = _as_pairs_2d(pairs)
    return _core.rosenberg_strong_rank(arr_2d)


def rosenberg_strong_unrank(ranks: ArrayLike) -> NDArray[np.int64]:
    r"""Unrank non-negative integer ranks into 2D coordinate pairs using the Rosenberg-Strong inverse bijection.

    This function recovers $(x, y)$ from $m = \lfloor\sqrt{r}\rfloor$ and $d = r - m^2$:

    $$
    \pi_{\text{rs}}^{-1}(r) =
    \begin{cases}
        (d,\; m), & d < m, \\
        (m,\; 2m - d), & d \ge m .
    \end{cases}
    $$

    Args:
        ranks: Scalar or 1D array of integer ranks.

    Returns:
        Array of shape `(2,)` for a scalar rank or `(m, 2)` for `m` ranks.
    """
    r_arr = np.ascontiguousarray(np.atleast_1d(ranks), dtype=np.uint64)
    out = _core.rosenberg_strong_unrank(r_arr)
    return out.ravel() if r_arr.size == 1 and np.ndim(ranks) == 0 else out


def morton_rank(pairs: ArrayLike) -> NDArray[np.uint64]:
    r"""Encode 2D 32-bit unsigned coordinates `(x, y)` into 64-bit Morton codes (Z-order curve ranks).

    This function interleaves the binary digits of $x$ (placed at even bit positions $2b$) and $y$
    (placed at odd bit positions $2b + 1$):

    $$ \pi_{\text{morton}}(x, y) = \sum_{b=0}^{31} \left( x_b \, 2^{2b} + y_b \, 2^{2b + 1} \right) $$

    Args:
        pairs: Array-like of shape `(2,)` or `(m, 2)` with coordinates in `[0, 2^32 - 1]`.

    Returns:
        1D `uint64` array of 64-bit 2D Morton codes.
    """
    arr_2d, _ = _as_pairs_2d(pairs)
    return _core.morton_rank(arr_2d)


def morton_unrank(ranks: ArrayLike) -> NDArray[np.int64]:
    r"""Decode 64-bit Morton codes (Z-order curve ranks) back into 2D coordinate pairs `(x, y)`.

    This function compacts the even bits of each 64-bit rank into $x \in [0, 2^{32})$ and the odd bits
    into $y \in [0, 2^{32})$ in $O(1)$ bitwise operations.

    Args:
        ranks: Scalar or 1D array of 64-bit Morton codes.

    Returns:
        Array of shape `(2,)` for a scalar rank or `(m, 2)` for `m` ranks.
    """
    r_arr = np.ascontiguousarray(np.atleast_1d(ranks), dtype=np.uint64)
    out = _core.morton_unrank(r_arr)
    return out.ravel() if r_arr.size == 1 and np.ndim(ranks) == 0 else out


def pair_to_rank(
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


def rank_to_pair(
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
    if rank == -1:
        return np.zeros(2, dtype=np.int64), 0
    ensure(pair_check(pair, method=method), "illegal coordinate pair")
    curr_rank = int(pair_to_rank(pair, method=method)[0]) if rank == 0 else int(rank)
    next_rank = curr_rank + 1
    next_pair = rank_to_pair(next_rank, method=method)
    return next_pair, next_rank
