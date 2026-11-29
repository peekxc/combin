import numpy as np
import pytest

from combin import comb_boundary_ranks, comb_to_rank, rank_to_comb
from combin.hashing import (
    LCG,
    MERSENNE_61,
    MPHF,
    int_hash,
    int_unhash,
    is_prime,
    lcg_sequence,
    next_prime,
    perfect_hash,
    primes_above,
    tuple_hash,
    universal_hash,
)


def test_primality_and_prime_generation():
    assert not is_prime(-5)
    assert not is_prime(0)
    assert not is_prime(1)
    assert is_prime(2)
    assert is_prime(3)
    assert not is_prime(4)
    assert is_prime(97)
    assert not is_prime(561)  # Carmichael number 3 * 11 * 17
    assert is_prime(MERSENNE_61)

    grid = np.array([[1, 2, 3], [4, 561, 97]])
    mask = is_prime(grid)
    expected = np.array([[False, True, True], [False, False, True]])
    assert np.array_equal(mask, expected)

    assert next_prime(0) == 2
    assert next_prime(100) == 101
    assert next_prime(101) == 101

    p5 = primes_above(100, 5)
    assert np.array_equal(p5, np.array([101, 103, 107, 109, 113], dtype=np.uint64))


def test_integer_mixers_bijections_and_shapes():
    methods64 = ("splitmix64", "murmur3_64", "wang64", "knuth64")
    x64 = np.arange(1000, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    for method in methods64:
        h = int_hash(x64, method=method)
        assert h.shape == x64.shape
        recovered = int_unhash(h, method=method)
        assert np.array_equal(recovered, x64)

        # 2D shape preservation
        x2d = x64[:24].reshape(4, 6)
        h2d = int_hash(x2d, method=method)
        assert h2d.shape == (4, 6)
        assert np.array_equal(int_unhash(h2d, method=method), x2d)

    methods32 = ("mueller32", "wang32", "jenkins32")
    x32 = (np.arange(1000, dtype=np.uint64) * np.uint64(2654435761)) & np.uint64(
        0xFFFFFFFF
    )
    for method in methods32:
        h = int_hash(x32, method=method)
        recovered = int_unhash(h, method=method)
        assert np.array_equal(recovered, x32)


def test_lcg_universal_hash_and_hull_dobell_sequences():
    primes = primes_above(1500, 20)
    lcg = LCG(primes=primes, m=350, seed=123)
    a, b, p, m = lcg.params
    assert m == 350
    assert p >= 1500
    assert 1 <= a < p
    assert 0 <= b < p

    keys = np.arange(500, dtype=np.uint64)
    buckets = lcg(keys)
    assert buckets.shape == (500,)
    assert np.all(buckets < 350)

    # Stateless universal_hash on 1D keys and 2D tuples
    u1 = universal_hash(keys, m=64, seed=7)
    assert u1.shape == (500,)
    assert np.all(u1 < 64)

    tuples = np.array([[0, 1, 2], [0, 1, 3], [2, 5, 9]], dtype=np.int64)
    u2 = universal_hash(tuples, m=32, seed=7)
    assert u2.shape == (3,)
    assert np.all(u2 < 32)
    assert len(np.unique(tuple_hash(tuples))) == 3

    # Hull-Dobell full-period LCG sequences visit every element in {0, ..., m - 1}
    for mod in (1, 2, 7, 16, 25, 60, 120):
        seq = lcg_sequence(mod, seed=99)
        assert seq.shape == (mod,)
        assert np.array_equal(np.sort(seq), np.arange(mod, dtype=np.uint64))


def test_mphf_order_preserving_and_expressions():
    rng = np.random.default_rng(1234)
    keys = np.sort(rng.choice(1500, size=350, replace=False)).astype(np.uint64)

    for arity in (2, 3):
        mphf = perfect_hash(keys, arity=arity, seed=42)
        assert isinstance(mphf, MPHF)
        assert len(mphf) == 350
        ranks = mphf(keys)
        assert np.array_equal(ranks, np.arange(350, dtype=np.uint64))

        # Verify closed-form expression matches on a sample key
        g = mphf.table
        x = int(keys[17])
        expr_val = eval(mphf.expression(), {"g": g, "x": x})
        assert int(expr_val) == 17

    # Single-key edge case
    single_mphf = perfect_hash([999], arity=2)
    assert single_mphf([999])[0] == 0

    # Duplicate keys must raise ValueError
    with pytest.raises(ValueError, match="distinct"):
        perfect_hash([10, 20, 10])


def test_mphf_simplicial_boundary_indexing():
    # Build a sparse 2-skeleton: 15 triangles out of C(10, 3) = 120 possible
    rng = np.random.default_rng(7)
    tri_ranks = np.sort(rng.choice(120, size=15, replace=False)).astype(np.uint64)
    edge_ranks = np.unique(comb_boundary_ranks(tri_ranks, k=3, order="colex").ravel())

    # Build an MPHF over the active edge ranks to map global edge ranks -> local row indices [0, |E|)
    edge_mphf = perfect_hash(edge_ranks, arity=3, seed=101)
    assert np.array_equal(
        edge_mphf(edge_ranks), np.arange(len(edge_ranks), dtype=np.uint64)
    )

    # Every boundary face rank of every active triangle maps into a valid row index in [0, |E|)
    tri_boundary_global = comb_boundary_ranks(tri_ranks, k=3, order="colex")
    tri_boundary_local = edge_mphf(tri_boundary_global)
    assert tri_boundary_local.shape == (15, 3)
    assert np.all(tri_boundary_local < len(edge_ranks))

    # Direct 2D simplex tuple keys also work out-of-the-box
    tri_tuples = rank_to_comb(tri_ranks, k=3, order="colex")
    tuple_mphf = perfect_hash(tri_tuples, arity=2, seed=55)
    assert np.array_equal(tuple_mphf(tri_tuples), np.arange(15, dtype=np.uint64))
    assert np.array_equal(comb_to_rank(tri_tuples, order="colex"), tri_ranks)


def test_mphf_strings_and_generic_hashables():
    keywords = [
        "computation",
        "recursion",
        "iteration",
        "complexity",
        "decidability",
        "computability",
        "determinism",
        "data structure",
        "graph traversal",
        "dynamic programming",
        "backtracking",
        "memoization",
        "hashing",
        "permutation",
        "enumeration",
        "optimization",
        "constraint satisfaction",
        "Formal language",
        "algorithm",
        "abstraction",
        "automaton",
        "grammar",
        "compiler",
        "interpreter",
        "syntax",
        "semantics",
        "type system",
        "polymorphism",
        "lambda calculus",
        "combinator",
        "concurrency",
        "parallelism",
        "synchronization",
        "distributed computing",
        "serialization",
        "virtualization",
        "encapsulation",
        "composition",
        "modularity",
        "immutability",
        "information theory",
        "entropy",
        "compression",
        "cryptography",
        "formal verification",
        "boolean satisfiability",
        "computational geometry",
        "numerical analysis",
        "machine learning",
        "artificial intelligence",
    ]
    f = perfect_hash(keywords)
    assert np.array_equal(f(keywords), np.arange(len(keywords), dtype=np.uint64))
    assert f("hashing")[0] == keywords.index("hashing")

    # Generic Python Hashable objects (heterogeneous tuples)
    objs = [("vertex", 0), ("edge", 1, 2), ("face", 0, 1, 2), frozenset({3, 4})]
    f_obj = perfect_hash(objs, arity=3)
    assert np.array_equal(f_obj(objs), np.arange(len(objs), dtype=np.uint64))
    assert f_obj(("edge", 1, 2))[0] == 1
