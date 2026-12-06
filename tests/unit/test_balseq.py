import numpy as np

from combin.balseq import (
    bal_seq_check,
    bal_seq_count,
    bal_seq_enum,
    bal_seq_rank,
    bal_seq_successor,
    bal_seq_unrank,
    bal_seqs,
    mountain,
)


def test_bal_seq_count_catalan():
    expected = [1, 1, 2, 5, 14, 42, 132]
    for n, c in enumerate(expected):
        assert bal_seq_count(n) == c


def test_bal_seq_check():
    assert bal_seq_check([0, 0, 1, 1], n=2)
    assert bal_seq_check([0, 1, 0, 1])
    assert not bal_seq_check([0, 1, 1, 0])
    assert not bal_seq_check([0, 0, 0, 1])
    assert not bal_seq_check([])


def test_bal_seq_rank_unrank_enum_successor_bijection():
    n = 4
    total = bal_seq_count(n)
    assert total == 14
    t = np.zeros(2 * n, dtype=np.int64)
    rank = -1
    for expected_rank in range(total):
        t, rank = bal_seq_successor(t, rank, n=n)
        assert rank == expected_rank
        assert bal_seq_check(t, n=n)
        assert bal_seq_rank(t, n=n) == expected_rank
        assert np.array_equal(bal_seq_unrank(expected_rank, n), t)
    ranks_1d = np.arange(total, dtype=np.uint64)
    batch_seqs = bal_seq_unrank(ranks_1d, n)
    assert batch_seqs.shape == (total, 2 * n)
    assert np.array_equal(bal_seqs(n), batch_seqs)
    assert np.array_equal(np.vstack(list(bal_seq_enum(n))), batch_seqs)
    assert np.array_equal(bal_seq_rank(batch_seqs, n=n), ranks_1d)
    assert bal_seq_unrank([0], n).shape == (1, 2 * n)


def test_mountain_boundary():
    assert mountain(3, 6, 0) == 1
    assert mountain(3, 5, 2) == 0
