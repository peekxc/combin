"""Contains bijective integer hash mixers, deterministic 64-bit primality testing, LCGs, universal hashing, and order-preserving Minimal Perfect Hash Functions (MPHFs)."""

from collections.abc import Hashable, Iterable
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _core
from .utility import ensure

IntHashMethod: TypeAlias = Literal[
    "splitmix64",
    "murmur3_64",
    "wang64",
    "knuth64",
    "mueller32",
    "wang32",
    "jenkins32",
]
KeyKind: TypeAlias = Literal["int1d", "tuple2d", "str", "hashable"]

MERSENNE_61: int = (1 << 61) - 1


def _prepare_keys_1d(keys: ArrayLike) -> tuple[NDArray[np.uint64], tuple[int, ...]]:
    arr = np.asarray(keys)
    shape = arr.shape
    flat = np.ascontiguousarray(arr.ravel(), dtype=np.uint64)
    return flat, shape


def _hash_py_objects(items: list[Any]) -> NDArray[np.uint64]:
    raw = np.array([hash(x) & 0xFFFFFFFFFFFFFFFF for x in items], dtype=np.uint64)
    return int_hash(raw, method="splitmix64") & np.uint64(MERSENNE_61)


def _encode_ndarray(arr: NDArray[Any]) -> tuple[NDArray[np.uint64], KeyKind] | None:
    if np.issubdtype(arr.dtype, np.integer):
        if arr.ndim == 2:
            return tuple_hash(arr), "tuple2d"
        return np.ascontiguousarray(arr.ravel(), dtype=np.uint64), "int1d"
    if arr.dtype.kind in ("U", "S"):
        return _core.hash_strings_1d([str(s) for s in arr.ravel()]), "str"
    return None


def _encode_sequence(seq: list[Any]) -> tuple[NDArray[np.uint64], KeyKind]:
    if not seq:
        return np.empty(0, dtype=np.uint64), "int1d"
    if all(isinstance(x, (int, np.integer)) for x in seq):
        return np.ascontiguousarray(seq, dtype=np.uint64), "int1d"
    if all(isinstance(x, str) for x in seq):
        return _core.hash_strings_1d(seq), "str"
    if isinstance(seq[0], (list, np.ndarray)):
        arr = np.asarray(seq)
        if arr.ndim == 2 and np.issubdtype(arr.dtype, np.integer):
            return tuple_hash(arr), "tuple2d"
    return _hash_py_objects(seq), "hashable"


def _encode_keys(keys: Any) -> tuple[NDArray[np.uint64], KeyKind]:
    if isinstance(keys, np.ndarray):
        encoded = _encode_ndarray(keys)
        if encoded is not None:
            return encoded
    if isinstance(keys, (str, bytes)):
        s_val = (
            keys.decode("utf-8", errors="replace") if isinstance(keys, bytes) else keys
        )
        return _core.hash_strings_1d([s_val]), "str"
    seq = list(keys) if isinstance(keys, Iterable) else [keys]
    return _encode_sequence(seq)


def is_prime(n: ArrayLike) -> bool | NDArray[np.bool_]:
    """Test 64-bit integers for primality using deterministic Miller-Rabin witnesses.

    This function evaluates the 7 deterministic 64-bit Miller-Rabin bases
    `{2, 325, 9375, 28178, 450775, 9780504, 1795265022}`, which are provably exact for all
    unsigned 64-bit integers below `2^64`.

    Args:
        n: Scalar integer or array-like of signed/unsigned 64-bit integers.

    Returns:
        Python `bool` when `n` is a scalar, or an `NDArray[np.bool_]` matching the input shape.
    """
    arr = np.asarray(n, dtype=np.int64)
    flat = np.ascontiguousarray(arr.ravel(), dtype=np.int64)
    res = _core.is_prime_1d(flat)
    if arr.ndim == 0:
        return bool(res[0])
    return res.reshape(arr.shape)


def next_prime(m: int) -> int:
    """Find the smallest prime number greater than or equal to `m`.

    This function scans odd candidates starting at `max(2, m)` and tests each with the
    deterministic 64-bit Miller-Rabin kernel in Rust.

    Args:
        m: Lower bound integer threshold.

    Returns:
        Smallest prime integer `p >= m`.
    """
    return int(_core.next_prime(int(m)))


def primes_above(m: int, count: int = 100) -> NDArray[np.uint64]:
    """Generate `count` consecutive prime numbers greater than or equal to `m`.

    This function finds the first `count` primes in `[m, 2^64)` using deterministic 64-bit
    Miller-Rabin testing.

    Args:
        m: Lower bound integer threshold.
        count: Number of consecutive primes to generate.

    Returns:
        1D `uint64` array of `count` strictly increasing prime numbers `>= m`.
    """
    ensure(count >= 0, "count must be non-negative")
    return _core.primes_above(int(m), int(count))


def int_hash(
    x: ArrayLike,
    method: IntHashMethod = "splitmix64",
) -> NDArray[np.uint64]:
    """Evaluate a bijective 64-bit or 32-bit integer bit-mixer across an array of integers.

    This function applies an invertible non-cryptographic integer hash permutation (`"splitmix64"`,
    `"murmur3_64"`, `"wang64"`, `"knuth64"`, `"mueller32"`, `"wang32"`, or `"jenkins32"`) to
    achieve avalanche bit mixing while preserving one-to-one invertibility via `int_unhash`.

    Args:
        x: Scalar integer or array-like of integers to mix.
        method: Name of the bijective integer mixer scheme.

    Returns:
        `uint64` array of mixed hash values matching the shape of `x` (or 1D `(1,)` for scalar `x`).
    """
    flat, shape = _prepare_keys_1d(x)
    out = _core.int_hash_1d(flat, method)
    return out if len(shape) <= 1 else out.reshape(shape)


def int_unhash(
    y: ArrayLike,
    method: IntHashMethod = "splitmix64",
) -> NDArray[np.uint64]:
    """Invert a bijective 64-bit or 32-bit integer bit-mixer back to the original integers.

    This function computes the exact algebraic inverse of `int_hash` over `Z / 2^64 Z` (or
    `Z / 2^32 Z` for 32-bit mixers), satisfying `int_unhash(int_hash(x, method), method) == x`.

    Args:
        y: Scalar integer or array-like of hashed integers to invert.
        method: Name of the bijective integer mixer scheme used to produce `y`.

    Returns:
        `uint64` array of recovered input integers matching the shape of `y` (or 1D `(1,)` for scalar `y`).
    """
    flat, shape = _prepare_keys_1d(y)
    out = _core.int_unhash_1d(flat, method)
    return out if len(shape) <= 1 else out.reshape(shape)


def tuple_hash(tuples: ArrayLike) -> NDArray[np.uint64]:
    """Fold fixed-width integer `k`-tuples into 64-bit unsigned integer hash digests.

    This function hashes a single `k`-tuple of shape `(k,)` or a batch of `m` `k`-tuples of
    shape `(m, k)` (such as `k`-combinations or spatial grid coordinates) into 1D 64-bit
    digests using iterated SplitMix64 mixing.

    Args:
        tuples: 1D array-like of shape `(k,)` or 2D array-like of shape `(m, k)`.

    Returns:
        1D `uint64` array of length `1` (for a single tuple) or `m` (for a 2D batch).
    """
    arr = np.asarray(tuples, dtype=np.int64)
    arr_2d = np.ascontiguousarray(np.atleast_2d(arr), dtype=np.int64)
    ensure(arr_2d.ndim == 2, "tuples must have shape (k,) or (m, k)")
    return _core.hash_tuples_2d(arr_2d)


class LCG:
    r"""Carter-Wegman affine universal hash function $h(x) = ((a x + b) \bmod p) \bmod m$.

    This class stores a prime modulus $p$, bucket count $m$, multiplier $a \in \{1, \dots, p - 1\}$,
    and increment $b \in \{0, \dots, p - 1\}$, evaluating the 2-universal map in 128-bit
    intermediate integer arithmetic so $a x + b$ never overflows 64-bit hardware integers.
    """

    def __init__(
        self,
        primes: ArrayLike | None = None,
        m: int = 100,
        a: int | None = None,
        b: int | None = None,
        p: int | None = None,
        seed: int = 42,
    ) -> None:
        self._seed = int(seed)
        if primes is not None:
            p_arr = np.ascontiguousarray(np.atleast_1d(primes), dtype=np.uint64)
            ensure(p_arr.size >= 1, "primes pool must be non-empty")
            self.primes = p_arr
        else:
            self.primes = primes_above(max(int(m) + 1, 17), 32)
        self.m = max(1, int(m))
        self.p = int(p) if p is not None else int(self.primes[0])
        self.a = int(a) if a is not None else 1
        self.b = int(b) if b is not None else 0
        if a is None or b is None or p is None:
            self.randomize(self.m, seed=self._seed)

    @property
    def params(self) -> tuple[int, int, int, int]:
        """Return the 4-tuple `(a, b, p, m)` of active LCG universal hash parameters."""
        return (self.a, self.b, self.p, self.m)

    def randomize(self, m: int | None = None, seed: int | None = None) -> "LCG":
        """Sample new random universal hash parameters `(a, b, p)` for target range `m`.

        Args:
            m: Optional new bucket count `m >= 1`.
            seed: Optional deterministic 64-bit integer seed.

        Returns:
            Self with updated `(a, b, p, m)` parameters.
        """
        if m is not None:
            ensure(int(m) >= 1, "bucket count m must be >= 1")
            self.m = int(m)
        if seed is not None:
            self._seed = int(seed)
        else:
            self._seed = int(int_hash(self._seed + 1, method="splitmix64")[0])

        s0 = int(int_hash(self._seed, method="splitmix64")[0])
        s1 = int(int_hash(self._seed + 1, method="splitmix64")[0])
        s2 = int(int_hash(self._seed + 2, method="splitmix64")[0])
        self.p = int(self.primes[s0 % self.primes.size])
        self.a = (s1 % max(1, self.p - 1)) + 1
        self.b = s2 % max(1, self.p)
        return self

    def __call__(self, x: ArrayLike) -> NDArray[np.uint64]:
        """Evaluate `((a * x + b) % p) % m` on scalar or array keys.

        Args:
            x: Scalar integer or array-like of integer keys.

        Returns:
            `uint64` array of bucket indices in `[0, m)`.
        """
        flat, shape = _prepare_keys_1d(x)
        out = _core.lcg_hash_1d(flat, self.a, self.b, self.p, self.m)
        return out if len(shape) <= 1 else out.reshape(shape)


def universal_hash(
    x: ArrayLike | Iterable[Hashable],
    m: int,
    a: int | None = None,
    b: int | None = None,
    p: int = MERSENNE_61,
    seed: int = 42,
) -> NDArray[np.uint64]:
    r"""Hash 64-bit integers, `k`-tuples, strings, or `Hashable` keys into `[0, m)`.

    This function evaluates $h(x) = ((a x + b) \bmod p) \bmod m$ using the Mersenne prime
    $p = 2^{61} - 1$ by default. Non-integer keys (2D integer tuples, strings, or arbitrary
    Python `Hashable` objects) are first mapped to 61-bit integer fingerprints.

    Args:
        x: Scalar key, 1D sequence of keys (`int`, `str`, or `Hashable`), or 2D `(n_keys, k)` array.
        m: Target bucket count `m >= 1`.
        a: Optional multiplier in `[1, p)`. Sampled deterministically from `seed` when `None`.
        b: Optional increment in `[0, p)`. Sampled deterministically from `seed` when `None`.
        p: Prime modulus `p >= 2` (defaults to `2^61 - 1`).
        seed: 64-bit seed used when `a` or `b` is omitted.

    Returns:
        1D `uint64` array of hash bucket indices in `[0, m)`.
    """
    ensure(m >= 1 and p >= 2, "m must be >= 1 and p must be >= 2")
    keys_1d, _ = _encode_keys(x)
    rand_a = (int(int_hash(seed, "splitmix64")[0]) % (p - 1)) + 1
    rand_b = int(int_hash(seed + 1, "splitmix64")[0]) % p
    a_val = int(a) if a is not None else rand_a
    b_val = int(b) if b is not None else rand_b
    return _core.lcg_hash_1d(keys_1d, a_val, b_val, int(p), int(m))


def lcg_sequence(
    m: int,
    count: int | None = None,
    x0: int = 0,
    a: int | None = None,
    c: int | None = None,
    seed: int = 42,
) -> NDArray[np.uint64]:
    r"""Generate a Linear Congruential Generator (LCG) sequence $x_{t+1} = (a x_t + c) \bmod m$.

    This function automatically constructs multiplier $a$ and increment $c$ satisfying the
    Hull-Dobell full-period conditions whenever `a` or `c` is omitted, guaranteeing that a
    sequence of length `m` visits every integer in `{0, 1, ..., m - 1}` exactly once.

    Args:
        m: Modulus `m >= 1` defining the state space `{0, ..., m - 1}`.
        count: Number of steps to generate (defaults to `m` for one full period).
        x0: Initial state `x_0` in `[0, m)`.
        a: Optional explicit multiplier.
        c: Optional explicit increment.
        seed: Seed used to select Hull-Dobell parameters when `a` or `c` is `None`.

    Returns:
        1D `uint64` array of length `count` containing the generated LCG states.
    """
    ensure(m >= 1, "modulus m must be >= 1")
    n_steps = int(m) if count is None else int(count)
    ensure(n_steps >= 0, "count must be non-negative")
    if a is None or c is None:
        hd_a, hd_c = _core.hull_dobell_params(int(m), int(seed))
        a_val = int(a) if a is not None else int(hd_a)
        c_val = int(c) if c is not None else int(hd_c)
    else:
        a_val, c_val = int(a), int(c)
    return _core.lcg_sequence(int(m), a_val, c_val, int(x0) % int(m), n_steps)


@dataclass(frozen=True)
class MPHF:
    r"""Order-preserving Minimal Perfect Hash Function built via hypergraph peeling.

    This class stores the vertex offset table `table` ($g$) of size $M$ and `arity` universal LCG
    hash parameter tuples $(a_j, b_j, p_j, M)$, mapping a static sequence of $N$ distinct keys
    $(s_0, s_1, \dots, s_{N-1})$ bijectively onto $\{0, 1, \dots, N - 1\}$ in $O(1)$ time:

    $$ \operatorname{mphf}(x) = \left(\sum_{j=0}^{r-1} g\big[((a_j x + b_j) \bmod p_j) \bmod M\big]\right) \bmod N $$
    """

    table: NDArray[np.uint64]
    hashes: list[tuple[int, int, int, int]]
    n_keys: int
    table_size: int
    arity: int
    attempts: int
    expr: str
    is_tuple_keys: bool = False
    key_kind: KeyKind = "int1d"

    @classmethod
    def from_keys(
        cls,
        keys: ArrayLike | Iterable[Hashable],
        arity: int = 2,
        gamma: float = 0.0,
        n_tries: int = 100,
        seed: int = 42,
    ) -> "MPHF":
        """Construct an order-preserving MPHF from integers, tuples, strings, or `Hashable` keys.

        Args:
            keys: Sequence of `N` distinct keys (`int`, `str`, `Hashable`, or 2D `(N, k)` integer array).
            arity: Hypergraph edge arity (`2` for CHM92 2-graphs, `3` for MWHC96 3-hypergraphs).
            gamma: Vertex expansion ratio `M / N` (`0.0` selects `2.09` for `arity=2` or `1.25` for `arity=3`).
            n_tries: Maximum number of random hypergraph peeling attempts.
            seed: Deterministic 64-bit random seed.

        Returns:
            Fitted `MPHF` instance mapping the `i`-th input key to `i`.
        """
        keys_1d, kind = _encode_keys(keys)
        table, hashes, t_size, tries, expr = _core.mphf_build(
            keys_1d, int(arity), float(gamma), int(n_tries), int(seed)
        )
        return cls(
            table=table,
            hashes=list(hashes),
            n_keys=int(keys_1d.size),
            table_size=int(t_size),
            arity=int(arity),
            attempts=int(tries),
            expr=str(expr),
            is_tuple_keys=(kind == "tuple2d"),
            key_kind=kind,
        )

    def __len__(self) -> int:
        return self.n_keys

    def expression(self) -> str:
        """Return the closed-form algebraic expression string `((g[...] + ...) % N)`."""
        return self.expr

    def _prepare_query(self, keys: Any) -> tuple[NDArray[np.uint64], tuple[int, ...]]:
        if self.key_kind == "int1d":
            return _prepare_keys_1d(keys)
        if self.key_kind == "tuple2d":
            return tuple_hash(keys), ()
        if self.key_kind == "str":
            if isinstance(keys, str):
                return _core.hash_strings_1d([keys]), ()
            if isinstance(keys, np.ndarray):
                return _core.hash_strings_1d([str(s) for s in keys.ravel()]), keys.shape
            str_list = [str(s) for s in keys]
            return _core.hash_strings_1d(str_list), (len(str_list),)
        if isinstance(keys, np.ndarray):
            items = keys.ravel().tolist()
        elif isinstance(keys, list):
            items = keys
        else:
            items = [keys]
        return _hash_py_objects(items), (len(items),)

    def __call__(self, keys: Any) -> NDArray[np.uint64]:
        """Evaluate the minimal perfect hash function on a key or batch of keys.

        Args:
            keys: Single key or batch of keys matching the key domain used to build the MPHF.

        Returns:
            `uint64` array of contiguous hash indices in `[0, n_keys)`.
        """
        flat, shape = self._prepare_query(keys)
        out = _core.mphf_eval_1d(flat, self.table, self.hashes, self.n_keys)
        return out if len(shape) <= 1 else out.reshape(shape)


def perfect_hash(
    keys: ArrayLike | Iterable[Hashable],
    arity: int = 2,
    gamma: float = 0.0,
    n_tries: int = 100,
    seed: int = 42,
) -> MPHF:
    """Build an order-preserving Minimal Perfect Hash Function (`MPHF`) for a static set of keys.

    This function constructs an acyclic `arity`-uniform hypergraph by degree-1 vertex peeling in
    Rust (CHM92 for `arity=2`, MWHC96 for `arity=3`) and assigns vertex weights in `O(N)` time so
    that the `i`-th key in `keys` hashes to `i`.

    Args:
        keys: Sequence of `N` distinct keys (`int`, `str`, `Hashable`, or 2D `(N, k)` integer array).
        arity: Number of universal hash functions per key (`2` or `3`).
        gamma: Ratio `M / N` of hypergraph vertices to keys (`0.0` uses theoretical defaults).
        n_tries: Maximum number of random hypergraph trials.
        seed: Deterministic 64-bit random seed.

    Returns:
        Callable `MPHF` object mapping `keys[i] -> i`.
    """
    return MPHF.from_keys(keys, arity=arity, gamma=gamma, n_tries=n_tries, seed=seed)
