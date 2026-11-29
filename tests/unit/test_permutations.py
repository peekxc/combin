from itertools import permutations

import numpy as np

from combin.permutations import (
    arrangement_check,
    arrangement_count,
    arrangement_lex_successor,
    arrangement_rank_lex,
    arrangement_unrank_lex,
    perm_check,
    perm_count,
    perm_inv,
    perm_lex_rank,
    perm_lex_successor,
    perm_lex_unrank,
)


def test_perm_check_valid():
    assert perm_check([0, 1, 2])
    assert perm_check(np.array([2, 0, 1]))
    assert not perm_check([0, 1, 2, 2])


def test_perm_check_invalid():
    assert not perm_check([])
    assert not perm_check([1, 2, 3])
    assert not perm_check([0, 1, 1])
    assert not perm_check([0, 1, 3])


def test_perm_count():
    assert perm_count(0) == 1
    assert perm_count(3) == 6


def test_perm_inv():
    p = np.array([2, 0, 1])
    pinv = perm_inv(p)
    assert np.array_equal(p[pinv], np.arange(3))


def test_perm_lex_rank_unrank_and_successor():
    n = 3
    perms = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]]
    curr = np.zeros(n, dtype=np.int64)
    rank = -1
    for r, perm in enumerate(perms):
        arr = np.array(perm)
        assert perm_lex_rank(arr) == r
        assert np.array_equal(perm_lex_unrank(r, n), arr)
        curr, rank = perm_lex_successor(curr, rank)
        assert rank == r
        assert np.array_equal(curr, arr)
    perms_2d = np.array(perms, dtype=np.int64)
    ranks_1d = np.arange(len(perms), dtype=np.uint64)
    assert np.array_equal(perm_lex_rank(perms_2d), ranks_1d)
    assert np.array_equal(perm_lex_unrank(ranks_1d, n), perms_2d)
    assert perm_lex_unrank([0], n).shape == (1, n)
    assert perm_inv(perms_2d).shape == perms_2d.shape


def test_arrangements_lex_bijection_and_successor():
    n, k = 5, 3
    total = arrangement_count(n, k)
    assert total == 60
    truth = np.array(list(permutations(range(n), k)), dtype=np.int64)
    ranks = np.arange(total, dtype=np.uint64)

    unranked = arrangement_unrank_lex(ranks, n=n, k=k)
    assert np.array_equal(unranked, truth)
    assert np.array_equal(arrangement_rank_lex(unranked, n=n), ranks)

    curr = np.zeros(k, dtype=np.int64)
    rank = -1
    for expected_r in range(total):
        curr, rank = arrangement_lex_successor(curr, n=n, k=k, rank=rank)
        assert rank == expected_r
        assert arrangement_check(curr, n=n, k=k)
        assert np.array_equal(curr, truth[expected_r])
