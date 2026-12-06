import numpy as np

from combin.tree import (
    pruefer_check,
    pruefer_count,
    pruefer_enum,
    pruefer_rank,
    pruefer_successor,
    pruefer_to_tree,
    pruefer_unrank,
    pruefers,
    tree_check,
    tree_count,
    tree_to_pruefer,
)


def test_tree_count():
    assert tree_count(0) == 0
    assert tree_count(1) == 1
    assert tree_count(2) == 1
    assert tree_count(3) == 3**1
    assert tree_count(4) == 4**2


def test_tree_check():
    edges = np.array([[0, 1], [1, 2]])
    assert tree_check(edges)
    # duplicate edge
    edges = np.array([[0, 1], [0, 1]])
    assert not tree_check(edges)
    # edge to nonexistent node
    edges = np.array([[0, 1], [1, 3]])
    assert not tree_check(edges)


def test_pruefer_check():
    assert pruefer_check(np.array([0, 1, 2]))
    assert not pruefer_check(np.array([-1, 0, 1]))
    assert not pruefer_check(np.array([0, 1, 5]))  # n=5, valid labels are 0..4
    assert not pruefer_check(np.array([]))  # n<3


def test_pruefer_count():
    assert pruefer_count(1) == 0
    assert pruefer_count(2) == 1
    assert pruefer_count(3) == 3**1
    assert pruefer_count(4) == 4**2


def test_pruefer_rank_enum_and_successor():
    n = 4
    total = pruefer_count(n)
    p = np.zeros(n - 2, int)
    rank = -1
    seen = []
    for _ in range(total):
        p, rank = pruefer_successor(p, rank)
        seen.append(pruefer_rank(p))
    # should see all ranks 0..n^(n-2)-1 in order
    assert np.array_equal(np.array(seen), np.arange(total))
    ranks_1d = np.arange(total, dtype=np.uint64)
    batch_p = pruefer_unrank(ranks_1d, n)
    assert batch_p is not None and batch_p.shape == (total, n - 2)
    assert np.array_equal(pruefers(n), batch_p)
    assert np.array_equal(np.vstack(list(pruefer_enum(n))), batch_p)
    assert np.array_equal(pruefer_rank(batch_p), ranks_1d)


def test_pruefer_to_tree_and_back():
    # n=4, Prüfer sequence [0, 0] corresponds to star 0-1, 0-2, 0-3
    p = np.array([0, 0])
    t = pruefer_to_tree(p)
    assert tree_check(t)
    assert t.shape == (3, 2)
    assert np.any(t == 0)
    deg = np.zeros(4, int)
    for e in t:
        deg[e[0]] += 1
        deg[e[1]] += 1
    assert deg.sum() == 6
    assert np.array_equal(tree_to_pruefer(t), p)


def test_pruefer_unrank_rank_roundtrip():
    n = 5
    for rank in range(pruefer_count(n)):
        p = pruefer_unrank(rank, n)
        assert p is not None
        assert pruefer_rank(p) == rank
        t = pruefer_to_tree(p)
        assert tree_check(t)
        assert np.array_equal(tree_to_pruefer(t), p)
