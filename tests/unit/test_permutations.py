from itertools import permutations

import numpy as np

from combin.permutations import (
    arrangement_check,
    arrangement_count,
    arrangement_enum,
    arrangement_rank,
    arrangement_successor,
    arrangement_unrank,
    arrangements,
    perm_check,
    perm_count,
    perm_enum,
    perm_inv,
    perm_rank,
    perm_successor,
    perm_unrank,
    perms,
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


def test_perm_lex_and_gray_rank_unrank_enum_and_successor():
    n = 4
    total = perm_count(n)
    ranks_1d = np.arange(total, dtype=np.uint64)
    for order in ("lex", "gray"):
        all_p = perms(n, order=order)
        assert all_p.shape == (total, n)
        assert np.array_equal(perm_rank(all_p, order=order), ranks_1d)
        assert np.array_equal(perm_unrank(ranks_1d, n, order=order), all_p)
        assert np.array_equal(np.vstack(list(perm_enum(n, order=order))), all_p)
        assert perm_unrank([0], n, order=order).shape == (1, n)

        curr = np.zeros(n, dtype=np.int64)
        rank = -1
        for r in range(total):
            curr, rank = perm_successor(curr, rank, order=order)
            assert rank == r
            assert perm_rank(curr, order=order) == r
            assert np.array_equal(curr, all_p[r])

    # SJT Gray order swaps exactly one adjacent pair per step
    gray_p = perms(n, order="gray")
    for idx in range(total):
        diff = np.flatnonzero(gray_p[idx] != gray_p[(idx + 1) % total])
        assert len(diff) == 2 and diff[1] - diff[0] == 1


def test_arrangements_bijection_enum_and_successor():
    n, k = 5, 3
    total = arrangement_count(n, k)
    assert total == 60
    truth = np.array(list(permutations(range(n), k)), dtype=np.int64)
    ranks = np.arange(total, dtype=np.uint64)

    unranked = arrangement_unrank(ranks, n=n, k=k)
    assert np.array_equal(unranked, truth)
    assert np.array_equal(arrangements(n, k), truth)
    assert np.array_equal(np.vstack(list(arrangement_enum(n, k))), truth)
    assert np.array_equal(arrangement_rank(unranked, n=n), ranks)

    curr = np.zeros(k, dtype=np.int64)
    rank = -1
    for expected_r in range(total):
        curr, rank = arrangement_successor(curr, n=n, k=k, rank=rank)
        assert rank == expected_r
        assert arrangement_check(curr, n=n, k=k)
        assert np.array_equal(curr, truth[expected_r])
