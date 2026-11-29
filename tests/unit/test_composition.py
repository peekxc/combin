from math import comb

import numpy as np

from combin.composition import (
    comp_check,
    comp_count,
    comp_lex_successor,
    comp_rank_colex,
    comp_rank_lex,
    comp_to_rank,
    comp_unrank_colex,
    comp_unrank_lex,
    comps,
    rank_to_comp,
)


def test_comp_count_and_check():
    assert comp_count(6, 3) == comb(6 + 3 - 1, 3 - 1)
    assert comp_check([2, 0, 4], n=6, k=3)
    assert not comp_check([2, 1, 4], n=6, k=3)
    assert not comp_check([-1, 3, 4], n=6, k=3)


def test_comp_rank_unrank_and_successor():
    n, k = 6, 3
    total = comp_count(n, k)
    ranks = np.arange(total, dtype=np.uint64)

    for order in ("lex", "colex"):
        all_c = comps(n, k, order=order)
        assert all_c.shape == (total, k)
        assert np.all(all_c.sum(axis=1) == n)
        assert np.array_equal(comp_to_rank(all_c, n=n, order=order), ranks)
        assert np.array_equal(rank_to_comp(ranks, n=n, k=k, order=order), all_c)

    assert np.array_equal(comp_rank_lex(comp_unrank_lex(ranks, n, k), n), ranks)
    assert np.array_equal(comp_rank_colex(comp_unrank_colex(ranks, n, k), n), ranks)

    lex_all = comps(n, k, order="lex")
    curr = np.zeros(k, dtype=np.int64)
    r = -1
    for expected_r in range(total):
        curr, r = comp_lex_successor(curr, n=n, k=k, rank=r)
        assert r == expected_r
        assert comp_check(curr, n=n, k=k)
        assert np.array_equal(curr, lex_all[expected_r])
