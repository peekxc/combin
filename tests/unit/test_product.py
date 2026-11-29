from itertools import product

import numpy as np

from combin.product import (
    CartesianProduct,
    product_check,
    product_count,
    product_rank_colex,
    product_rank_lex,
    product_successor,
    product_to_rank,
    product_unrank_colex,
    product_unrank_lex,
    products,
    rank_to_product,
)


def test_product_count_and_check():
    assert product_count([3, 4, 2]) == 24
    assert product_count(5, repeat=3) == 125
    assert product_check([2, 3, 1], dims=[3, 4, 2])
    assert not product_check([3, 0, 0], dims=[3, 4, 2])
    assert not product_check([-1, 0, 0], dims=[3, 4, 2])
    assert product_check([[0, 0], [2, 2]], dims=3, repeat=2)


def test_products_matches_itertools_product():
    dims = [2, 3, 4]
    truth_lex = np.array(list(product(range(2), range(3), range(4))), dtype=np.int64)
    got_lex = products(dims, order="lex")
    assert np.array_equal(got_lex, truth_lex)

    # Colex reverses the significance of dimensions
    truth_colex = np.array(
        [t[::-1] for t in product(range(4), range(3), range(2))], dtype=np.int64
    )
    got_colex = products(dims, order="colex")
    assert np.array_equal(got_colex, truth_colex)


def test_product_lex_and_colex_rank_unrank_bijection():
    dims = [3, 5, 2, 4]
    total = product_count(dims)
    ranks = np.arange(total, dtype=np.uint64)

    for order in ("lex", "colex"):
        tuples = rank_to_product(ranks, dims=dims, order=order)
        assert tuples.shape == (total, 4)
        assert product_check(tuples, dims=dims)
        recovered = product_to_rank(tuples, dims=dims, order=order)
        assert np.array_equal(recovered, ranks)

        single = rank_to_product(17, dims=dims, order=order)
        assert single.shape == (4,)
        assert product_to_rank(single, dims=dims, order=order)[0] == 17

    assert np.array_equal(
        product_rank_lex(product_unrank_lex(ranks, dims), dims), ranks
    )
    assert np.array_equal(
        product_rank_colex(product_unrank_colex(ranks, dims), dims), ranks
    )


def test_product_successor():
    dims = [2, 3, 2]
    total = product_count(dims)
    for order in ("lex", "colex"):
        all_t = products(dims, order=order)
        curr = np.zeros(len(dims), dtype=np.int64)
        rank = -1
        for expected_r in range(total):
            curr, rank = product_successor(curr, dims, rank=rank, order=order)
            assert rank == expected_r
            assert np.array_equal(curr, all_t[expected_r])


def test_cartesian_product_lazy_view():
    s0 = np.array([10, 20])
    s1 = np.array([1, 2, 3])
    s2 = np.array([100, 200])
    view = CartesianProduct(s0, s1, s2, batch_size=5, order="lex")

    assert len(view) == 12
    assert np.array_equal(view[0], np.array([10, 1, 100]))
    assert np.array_equal(view[-1], np.array([20, 3, 200]))
    assert view[2:6].shape == (4, 3)

    stacked = np.vstack(list(view))
    expected = np.array(list(product(s0, s1, s2)))
    assert np.array_equal(stacked, expected)
