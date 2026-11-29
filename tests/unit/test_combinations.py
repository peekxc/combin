from itertools import combinations, combinations_with_replacement, product
from math import comb

import numpy as np

from combin.combinatorial import (
    Combinations,
    comb_boundary_ranks,
    comb_check,
    comb_lex_successor,
    comb_rank_colex,
    comb_rank_lex,
    comb_to_rank,
    comb_unrank_colex,
    comb_unrank_lex,
    comb_unrank_lex_findn,
    combs,
    find_n,
    get_max_vertex,
    inverse_choose,
    multiset_check,
    multiset_count,
    multiset_lex_successor,
    multiset_to_rank,
    rank_to_comb,
    rank_to_multiset,
)
from combin.special import binom


def test_combs():
    n, k = 10, 3
    C_truth = np.array(list(combinations(range(n), k)))
    C_test = combs(n, k)
    assert np.allclose(C_truth, C_test)
    assert C_test.flags.c_contiguous
    C_f = combs(n, k, layout="F")
    assert np.array_equal(C_f, C_test)
    assert C_f.flags.f_contiguous
    assert C_f[:, 0].flags.c_contiguous
    assert np.array_equal(combs(n, k, order="F"), C_test)


def test_comb_check():
    assert comb_check([0, 2, 4], n=5)
    assert not comb_check([0, 2, 5], n=5)
    assert not comb_check([0, 2, 2], n=5)
    assert not comb_check([2, 1, 3], n=5)


def test_comb_lex_rank():
    n, k = 10, 3
    N = binom(n, k).item()
    C = combs(n, k)
    R = comb_rank_lex(C, n=n)
    assert np.allclose(R, np.arange(N))
    assert np.allclose(comb_unrank_lex(R, n=n, k=k), C), (
        "unranking does not match original lexicographically ordered combinations"
    )
    assert comb_unrank_lex(0, n=n, k=k).shape == (k,)
    assert comb_unrank_lex(np.array([0]), n=n, k=k).shape == (1, k)


def test_comb_colex_rank():
    n, k = 10, 3
    N = binom(n, k).item()
    C = combs(n, k)
    R = comb_rank_colex(C)
    assert np.allclose(np.unique(R), np.arange(N))
    assert len(np.unique(R)) == N  # TODO: only test injectivity, not actual ranking
    assert np.array_equal(comb_unrank_colex(R, k=k), C)


def test_comb_unrank_lex_findn():
    n, k = 10, 3
    N = binom(n, k).item()
    C = combs(n, k)
    R = np.arange(N, dtype=np.int64)
    assert np.array_equal(comb_unrank_lex_findn(R, n=n, k=k), C)


def test_comb_to_rank_and_rank_to_comb():
    n, k = 8, 3
    N = comb(n, k)
    C = combs(n, k)
    for order in ("lex", "colex"):
        R = comb_to_rank(C, n=n, order=order, is_sorted=True)
        C_back = rank_to_comb(R, k=k, n=n, order=order)
        assert np.array_equal(C_back, C)
        assert len(np.unique(R)) == N


def test_comb_lex_successor():
    n, k = 6, 3
    C = combs(n, k)
    c = np.zeros(k, dtype=np.int64)
    rank = -1
    for expected_rank in range(len(C)):
        c, rank = comb_lex_successor(c, n, k, rank)
        assert rank == expected_rank
        assert np.array_equal(c, C[expected_rank])


def test_combinations_view_and_iterator():
    seq = np.array([10, 20, 30, 40, 50])
    view = Combinations(seq, k=3, batch_size=4, order="lex")
    assert len(view) == comb(5, 3)
    assert np.array_equal(view[0], np.array([10, 20, 30]))
    assert np.array_equal(view[-1], np.array([30, 40, 50]))
    assert view[1:4].shape == (3, 3)
    batches = list(view)
    stacked = np.vstack(batches)
    assert stacked.shape == (comb(5, 3), 3)


def test_inverse_choose_and_get_max_vertex():
    for n in range(5, 30):
        for k in range(1, min(6, n)):
            val = comb(n, k)
            assert inverse_choose(val, k, exact=True) == n
            assert get_max_vertex(val, k, n + 5) == n + 1


def test_find_n():
    for n, k in product(np.arange(1, 1_500, 5), range(8)):
        # R = np.arange(0, comb(n,k))
        N = comb(int(n), k)
        R = np.arange(0, N, step=max(1, N // 1_000))
        n_est = np.array([find_n(int(r), k) for r in R])
        ## "however, the obtained value of n must not be greater than
        ##  the true value of the solution of this inequality"

        ## Ensure find_n(r,k) <= n for all reasonable C(n,k)
        assert np.all(n_est <= n), f"estimated n ({n_est}) > {n}"

        # R_lb = binom(n_est-1, k)
        # R_ub = binom(n_est+0, k)

        # assert np.all((R_lb <= R) & (R <= R_ub))


def test_comb_boundary_ranks():
    n, k = 7, 4
    total = comb(n, k)
    ranks = np.arange(total, dtype=np.uint64)
    for order in ("colex", "lex"):
        faces = comb_boundary_ranks(ranks, k=k, n=n, order=order)
        assert faces.shape == (total, k)
        simplices = rank_to_comb(ranks, k=k, n=n, order=order)
        for i in range(k):
            deleted = np.delete(simplices, i, axis=1)
            expected_ranks = comb_to_rank(deleted, n=n, order=order, is_sorted=True)
            assert np.array_equal(faces[:, i], expected_ranks)


def test_multisets_bijection_and_successor():
    n, k = 5, 3
    total = multiset_count(n, k)
    assert total == comb(n + k - 1, k)
    truth_lex = np.array(
        list(combinations_with_replacement(range(n), k)), dtype=np.int64
    )
    ranks = np.arange(total, dtype=np.uint64)

    unranked_lex = rank_to_multiset(ranks, k=k, n=n, order="lex")
    assert np.array_equal(unranked_lex, truth_lex)
    assert np.array_equal(
        multiset_to_rank(unranked_lex, n=n, order="lex", is_sorted=True), ranks
    )

    unranked_colex = rank_to_multiset(ranks, k=k, order="colex")
    assert np.array_equal(
        multiset_to_rank(unranked_colex, order="colex", is_sorted=True), ranks
    )

    m = np.zeros(k, dtype=np.int64)
    r = -1
    for expected_r in range(total):
        m, r = multiset_lex_successor(m, n, k, r)
        assert r == expected_r
        assert multiset_check(m, n)
        assert np.array_equal(m, truth_lex[expected_r])


# %%
# def test_bc_lower_bound():
# 	n = np.arange(10)
# 	k = 5
# 	r = binom(n, k)
# 	# np.array([find_n(rr, k) for rr in r]) < n
# 	# find_k(45,2)
