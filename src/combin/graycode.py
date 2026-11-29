"""Contains functions for enumerating, ranking, sampling, and checking Gray codes."""

from collections.abc import Iterable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _core
from .utility import ensure, rank_1d_or_2d, unrank_scalar_or_1d


def gray_code_check(t: Iterable[int]) -> bool:
    """Return whether the vector represents a valid Gray-code bit pattern.

    This function checks that the sequence is non-empty and contains only binary digits in `{0, 1}`.

    Args:
        t: Iterable of integers to check.

    Returns:
        True if `len(t) >= 1` and every entry is either `0` or `1`, otherwise False.
    """
    seq = t if isinstance(t, np.ndarray) else list(t)
    a = np.asarray(seq, dtype=np.int64).ravel()
    return _core.gray_code_check(a.tolist())


def gray_code_count(n: int) -> int:
    """Return the number of n-bit Gray codes, i.e., `2^n`.

    This function returns the cardinality of the `n`-bit binary reflected Gray code space.

    Args:
        n: Number of bits.

    Returns:
        The count `2**n`.
    """
    ensure(n >= 0, "n must be >= 0")
    return int(_core.gray_code_count(int(n)))


def gray_code_rank(t: ArrayLike) -> int | NDArray[np.uint64]:
    """Return the 0-based rank of one or more n-bit binary reflected Gray codes.

    This function inverts the binary reflected Gray code mapping `g = r ^ (r >> 1)`.

    Args:
        t: Binary vector of shape `(n,)` or 2D batch `(m, n)` with entries in `{0, 1}`.

    Returns:
        Integer rank in `[0, 2**n)` for a 1D vector, or a 1D `uint64` array for a 2D batch.

    Raises:
        ValueError: If `t` is not a valid Gray code vector.
    """
    return rank_1d_or_2d(t, _core.gray_code_rank)


def gray_code_unrank(rank: ArrayLike, n: int) -> NDArray[np.int64]:
    """Return the n-bit Gray code for one or more 0-based ranks.

    This function computes the `n`-bit binary reflected Gray code via bitwise XOR `rank ^ (rank >> 1)`.

    Args:
        rank: Scalar integer or 1D array of ranks with `0 <= rank < 2**n`.
        n: Number of bits.

    Returns:
        Array of shape `(n,)` for a scalar rank or `(m, n)` for a 1D array of `m` ranks.

    Raises:
        ValueError: If inputs are illegal.
    """
    n_val = int(n)
    return unrank_scalar_or_1d(rank, n_val, lambda r: _core.gray_code_unrank(r, n_val))


def gray_code_random(
    n: int, rng: np.random.Generator | None = None
) -> NDArray[np.int64]:
    """Sample a random n-bit Gray code uniformly.

    This function draws a uniform integer rank in `[0, 2^n)` and unranks it in `O(n)` time.

    Args:
        n: Number of bits (must be `>= 1`).
        rng: Optional NumPy random generator.

    Returns:
        Array of shape `(n,)` containing a random Gray code.

    Raises:
        ValueError: If `n < 1`.
    """
    ensure(n >= 1, "n must be >= 1")
    gen = np.random.default_rng(rng)
    rank = int(gen.integers(low=0, high=gray_code_count(n)))
    return gray_code_unrank(rank, n)


def gray_code_successor(t: ArrayLike, rank: int) -> tuple[NDArray[np.int64], int]:
    """Compute the next Gray code in sequence.

    This function transitions to the successor Gray code at Hamming distance 1, or resets to the
    all-zeros vector at rank `0` when `rank == -1`.

    Args:
        t: Current `n`-bit Gray vector (values must be `0` or `1`).
        rank: Current rank, where `-1` initializes to all zeros and rank `0`.

    Returns:
        Tuple `(next_vector, next_rank)`.

    Raises:
        ValueError: If `t` is invalid or `n < 1`.
    """
    a = np.asarray(t, dtype=np.int64).ravel()
    next_arr, next_rank = _core.gray_code_successor(a.tolist(), int(rank))
    return next_arr, int(next_rank)
