from math import comb

import numpy as np

from combin.composition import (
    comp_check,
    comp_count,
    comp_enum,
    comp_rank,
    comp_successor,
    comp_unrank,
    comps,
)


def test_comp_count_and_check():
    assert comp_count(6, 3) == comb(6 + 3 - 1, 3 - 1)
    assert comp_check([2, 0, 4], n=6, k=3)
    assert not comp_check([2, 1, 4], n=6, k=3)
    assert not comp_check([-1, 3, 4], n=6, k=3)


def test_comp_rank_unrank_enum_and_successor():
    n, k = 6, 3
    total = comp_count(n, k)
    ranks = np.arange(total, dtype=np.uint64)

    for order in ("lex", "colex"):
        all_c = comps(n, k, order=order)
        assert all_c.shape == (total, k)
        assert np.all(all_c.sum(axis=1) == n)
        assert np.array_equal(comp_rank(all_c, n=n, order=order), ranks)
        assert np.array_equal(comp_unrank(ranks, n=n, k=k, order=order), all_c)
        assert np.array_equal(np.vstack(list(comp_enum(n, k, order=order))), all_c)

    lex_all = comps(n, k, order="lex")
    curr = np.zeros(k, dtype=np.int64)
    r = -1
    for expected_r in range(total):
        curr, r = comp_successor(curr, n=n, k=k, rank=r)
        assert r == expected_r
        assert comp_check(curr, n=n, k=k)
        assert np.array_equal(curr, lex_all[expected_r])
