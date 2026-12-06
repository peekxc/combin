import numpy as np

from combin.subsets import (
    Subsets,
    subset_check,
    subset_count,
    subset_enum,
    subset_rank,
    subset_successor,
    subset_unrank,
    subsets,
)


def test_subset_count_and_check():
    assert subset_count(0) == 1
    assert subset_count(4) == 16
    assert subset_check([0, 1, 0, 1])
    assert subset_check([[0, 0], [1, 1]])
    assert not subset_check([0, 2, 1])
    assert not subset_check([])


def test_subsets_all_orders_bijection_and_invariants():
    n = 4
    total = subset_count(n)
    ranks = np.arange(total, dtype=np.uint64)

    for order in ("lex", "colex", "gray", "size"):
        mat = subsets(n, order=order)
        assert mat.shape == (total, n)
        assert subset_check(mat)
        assert np.array_equal(subset_rank(mat, order=order), ranks)
        assert np.array_equal(subset_unrank(ranks, n=n, order=order), mat)
        assert np.array_equal(np.vstack(list(subset_enum(n, order=order))), mat)

        curr = np.zeros(n, dtype=np.int64)
        r = -1
        for expected_r in range(total):
            curr, r = subset_successor(curr, rank=r, order=order)
            assert r == expected_r
            assert np.array_equal(curr, mat[expected_r])

    # Binary reflected Gray code: Hamming distance 1 between adjacent rows (cyclic)
    gray_mat = subsets(n, order="gray")
    for idx in range(total):
        hamming = int(np.bitwise_xor(gray_mat[idx], gray_mat[(idx + 1) % total]).sum())
        assert hamming == 1

    # Size order: cardinalities are non-decreasing from 0 to n
    size_mat = subsets(n, order="size")
    cardinalities = size_mat.sum(axis=1)
    assert np.all(np.diff(cardinalities) >= 0)
    assert cardinalities[0] == 0 and cardinalities[-1] == n


def test_subsets_lazy_view():
    items = np.array(["a", "b", "c"])
    view = Subsets(items, batch_size=3, order="gray")
    assert len(view) == 8
    assert np.array_equal(view[0], np.array([0, 0, 0]))
    assert view[1:4].shape == (3, 3)
    assert list(view.select(1)) == ["c"]
    elements = list(view)
    assert len(elements) == 8
    assert all(el.shape == (3,) for el in elements)
    batches = list(view.batched())
    assert [b.shape for b in batches] == [(3, 3), (3, 3), (2, 3)]
    expected = subsets(3, order="gray")
    assert np.array_equal(np.vstack(elements), expected)
    assert np.array_equal(np.vstack(batches), expected)
