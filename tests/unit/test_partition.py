import numpy as np

from combin.partition import (
    npart_count,
    npart_rsf_check,
    npart_rsf_lex_rank,
    npart_rsf_lex_successor,
    npart_rsf_lex_unrank,
    npart_table,
)


def test_npart_base_cases():
    T = npart_table(5, 5)
    assert T[0, 0] == 1
    assert np.all(T[0, 1:] == 0)
    assert np.all(T[1:, 0] == 0)


def test_npart_small_values():
    T = npart_table(6, 3)
    expected = np.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 1, 1, 0],
            [0, 1, 1, 1],
            [0, 1, 2, 1],
            [0, 1, 2, 2],
            [0, 1, 3, 3],
        ]
    )
    assert np.array_equal(T, expected)


def test_npart_monotone():
    n, k = 20, 10
    T = npart_table(n, k)
    assert np.all(T[1:, :] >= 0)


def test_rsf_unrank_and_rank_properties():
    n, k = 8, 3
    total = npart_count(n, k)
    parts = np.vstack([npart_rsf_lex_unrank(r, n, k) for r in range(total)])
    assert np.all(parts.sum(axis=1) == n)
    assert np.all(np.diff(parts, axis=1) >= 0)
    assert np.unique(parts, axis=0).shape[0] == parts.shape[0]

    a = np.zeros(k, dtype=np.int64)
    rank = -1
    for r in range(total):
        a, rank = npart_rsf_lex_successor(a, n, k, rank)
        assert rank == r
        assert npart_rsf_check(a, n, k)
        assert np.array_equal(a, parts[r])
        assert npart_rsf_lex_rank(a, n, k) == r
    ranks_1d = np.arange(total, dtype=np.uint64)
    assert np.array_equal(npart_rsf_lex_unrank(ranks_1d, n, k), parts)
    assert np.array_equal(npart_rsf_lex_rank(parts, n, k), ranks_1d)
    assert npart_rsf_lex_unrank([0], n, k).shape == (1, k)
