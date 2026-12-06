"""Contains broadcasted exact binomial coefficient arithmetic and inversion primitives backed by Rust."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _core
from .utility import ensure


def _broadcast_binom(
    n: ArrayLike,
    k: ArrayLike,
    out: NDArray[np.uint64] | None,
    exact: bool,
) -> NDArray[np.uint64]:
    n_arr, k_arr = np.broadcast_arrays(np.asarray(n), np.asarray(k))
    if out is not None:
        msg = "out must have same broadcasted shape as n and k"
        ensure(out.shape == n_arr.shape, msg)
        out_arr = out
    else:
        out_arr = np.zeros(n_arr.shape, dtype=np.uint64)

    if n_arr.size == 0:
        return out_arr

    ns_flat = np.ascontiguousarray(n_arr.ravel(), dtype=np.int64)
    ks_flat = np.ascontiguousarray(k_arr.ravel(), dtype=np.int64)
    kernel = _core.binom_exact_1d if exact else _core.binom_1d
    res_1d = kernel(ns_flat, ks_flat)
    reshaped = res_1d.reshape(n_arr.shape)
    if out is not None:
        out_arr[...] = reshaped
        return out_arr
    return reshaped


def binom(
    n: ArrayLike, k: ArrayLike, out: NDArray[np.uint64] | None = None
) -> NDArray[np.uint64]:
    r"""Compute broadcasted binomial coefficients in fixed-width 64-bit arithmetic.

    This function computes the binomial coefficient $C(n,k)$ given by:

    $$ {n \choose k} = \frac{n!}{k!(n-k)!} = { n - 1 \choose k - 1} + { n - 1 \choose k} $$

    All parameters `n` and `k` are broadcasted appropriately. Uses $O(|n| \cdot |k|)$ memory.
    Uses a compile-time Pascal lookup table for $n \le 67$ and the multiplicative formula in 128-bit
    intermediate arithmetic for larger $n$.

    Args:
        n: Numerator of the binomial coefficient.
        k: Denominator of the binomial coefficient.
        out: Optional pre-allocated `uint64` output array matching the broadcasted shape.

    Returns:
        Broadcasted `uint64` array of binomial coefficients (with invalid ranges mapped to `0`).
    """
    return _broadcast_binom(n, k, out=out, exact=False)


def binom_int_exact(
    n: ArrayLike, k: ArrayLike, out: NDArray[np.uint64] | None = None
) -> NDArray[np.uint64]:
    r"""Compute exact binomial coefficients with explicit 64-bit overflow detection.

    This function computes ``C(n, k)`` elementwise with broadcasting in Rust. Invalid entries
    (``k < 0`` or ``k > n`` or ``n < 0``) map to 0.

    Returns ``np.uint64`` and raises ``OverflowError`` if any valid coefficient
    does not fit into ``uint64``.

    Args:
        n: Numerator of the binomial coefficient.
        k: Denominator of the binomial coefficient.
        out: Optional pre-allocated `uint64` output array matching the broadcasted shape.

    Returns:
        Broadcasted `uint64` array of exact binomial coefficients.
    """
    return _broadcast_binom(n, k, out=out, exact=True)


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
    return _core.find_n(r, k)


def get_max_vertex(r: int, m: int, n: int, use_lb: bool = True, c_val: int = 0) -> int:
    """Find the smallest vertex index `w` satisfying `choose(w, m) > r` (1 + largest index with `r >= choose(w, m)`).

    This function combines the `find_n` analytical lower bound with optional early-exit linear probes
    and binary search over `[k_lb, n]`.
    """
    return _core.get_max_vertex(r, m, n, bool(use_lb), c_val)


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
    return _core.inverse_choose(x, k, bool(exact))
