import numpy as np

from combin.pairing import (
    cantor_rank,
    cantor_unrank,
    morton_rank,
    morton_unrank,
    pair_check,
    pair_enum,
    pair_rank,
    pair_successor,
    pair_unrank,
    rosenberg_strong_rank,
    rosenberg_strong_unrank,
    szudzik_rank,
    szudzik_unrank,
)


def test_pair_check():
    assert pair_check([0, 0])
    assert pair_check([[1, 2], [3, 4]], method="cantor")
    assert not pair_check([-1, 2])
    assert not pair_check([1, 2, 3])
    assert pair_check([2**32 - 1, 2**32 - 1], method="morton")
    assert not pair_check([2**32, 0], method="morton")


def test_pairing_bijections_and_dispatch():
    ranks = np.arange(2500, dtype=np.uint64)
    for method in ("cantor", "szudzik", "rosenberg_strong", "morton"):
        pairs = pair_unrank(ranks, method=method)
        assert pairs.shape == (2500, 2)
        assert pair_check(pairs, method=method)
        recovered = pair_rank(pairs, method=method)
        assert np.array_equal(recovered, ranks)

        # Scalar unrank returns 1D (2,) array
        single = pair_unrank(42, method=method)
        assert single.shape == (2,)
        assert pair_rank(single, method=method)[0] == 42


def test_cantor_known_values():
    # Diagonal order: (0,0)->0, (1,0)->1, (0,1)->2, (2,0)->3, (1,1)->4, (0,2)->5
    expected_pairs = np.array([[0, 0], [1, 0], [0, 1], [2, 0], [1, 1], [0, 2]])
    assert np.array_equal(cantor_rank(expected_pairs), np.arange(6, dtype=np.uint64))
    assert np.array_equal(cantor_unrank(np.arange(6)), expected_pairs)


def test_szudzik_and_rosenberg_strong_square_packing():
    # All pairs in [0, 16)^2 map bijectively onto [0, 256)
    ranks = np.arange(256, dtype=np.uint64)
    sz_pairs = szudzik_unrank(ranks)
    rs_pairs = rosenberg_strong_unrank(ranks)
    assert np.all((sz_pairs >= 0) & (sz_pairs < 16))
    assert np.all((rs_pairs >= 0) & (rs_pairs < 16))
    assert np.array_equal(szudzik_rank(sz_pairs), ranks)
    assert np.array_equal(rosenberg_strong_rank(rs_pairs), ranks)


def test_morton_2d_z_order_quadrants():
    # (0,0)->0, (1,0)->1, (0,1)->2, (1,1)->3, (2,0)->4, (3,0)->5, (2,1)->6, (3,1)->7
    expected_pairs = np.array(
        [[0, 0], [1, 0], [0, 1], [1, 1], [2, 0], [3, 0], [2, 1], [3, 1]]
    )
    assert np.array_equal(morton_rank(expected_pairs), np.arange(8, dtype=np.uint64))
    assert np.array_equal(morton_unrank(np.arange(8)), expected_pairs)


def test_pair_successor_and_enum():
    for method in ("cantor", "szudzik", "rosenberg_strong", "morton"):
        enum_pairs = np.vstack(list(pair_enum(method=method, stop=25)))
        assert np.array_equal(enum_pairs, pair_unrank(np.arange(25), method=method))
        p = np.zeros(2, dtype=np.int64)
        r = -1
        for expected_r in range(25):
            p, r = pair_successor(p, r, method=method)
            assert r == expected_r
            assert np.array_equal(p, pair_unrank(expected_r, method=method))
