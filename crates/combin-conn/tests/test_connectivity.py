import numpy as np

from combin.connectivity import (
    DisjointSet,
    DynamicGraph,
    EulerTourTree,
    RandomizedCutset,
)


def test_disjoint_set_operations_and_rollback():
    dsu = DisjointSet(8)
    assert len(dsu) == 8
    assert dsu.num_vertices == 8
    assert dsu.num_components == 8

    # Batch merge two disjoint triangles {0,1,2} and {3,4,5}
    merged = dsu.union_batch([[0, 1], [1, 2], [0, 2], [3, 4], [4, 5], [3, 5]])
    assert merged == 4
    assert dsu.num_components == 4
    assert dsu.component_size(0) == 3
    assert dsu.component_size(4) == 3

    snap = dsu.snapshot()
    assert dsu.union(2, 3)
    assert dsu.connected(0, 5)
    assert dsu.component_size(0) == 6
    assert dsu.num_components == 3

    # Rollback restores the two separate triangles in O(1)
    dsu.rollback(snap)
    assert not dsu.connected(0, 5)
    assert dsu.connected(0, 2)
    assert dsu.connected(3, 5)
    assert dsu.num_components == 4

    batch_res = dsu.connected_batch([[0, 2], [0, 5], [6, 7]])
    assert np.array_equal(batch_res, np.array([True, False, False]))

    labels = dsu.component_labels()
    assert labels.shape == (8,)
    assert labels[0] == labels[1] == labels[2]
    assert labels[3] == labels[4] == labels[5]
    assert labels[0] != labels[3]


def test_randomized_cutset_xor_boundary_sampling():
    cutset = RandomizedCutset(8, num_trials=12, seed=42)
    assert cutset.num_vertices == 8
    assert cutset.num_trials == 12
    assert cutset.num_levels >= 2

    # Insert internal edges inside S = {0, 1, 2, 3} and complement {4, 5, 6, 7}
    internal_s = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)]
    internal_c = [(4, 5), (5, 6), (6, 7), (7, 4)]
    for u, v in internal_s + internal_c:
        assert cutset.insert_edge(u, v)

    # No edges cross between S and V \ S yet
    assert cutset.sample_cut_edge([0, 1, 2, 3]) is None

    # Add 3 crossing edges in partial(S)
    cross_edges = [(1, 5), (2, 6), (3, 7)]
    for u, v in cross_edges:
        cutset.insert_edge(u, v)
    assert cutset.num_edges == 13

    # Peel crossing edges one by one via sample_cut_edge
    remaining = set(cross_edges)
    while remaining:
        sampled = cutset.sample_cut_edge([0, 1, 2, 3])
        assert sampled in remaining
        assert cutset.delete_edge(*sampled)
        remaining.remove(sampled)

    assert cutset.sample_cut_edge([0, 1, 2, 3]) is None


def test_euler_tour_tree_forest_invariants():
    ett = EulerTourTree(6, num_trials=4, seed=7)
    assert len(ett) == 6
    assert ett.num_components == 6
    assert ett.num_edges == 0

    # Build a spanning tree on {0, 1, 2, 3, 4, 5}
    for u, v in [(0, 1), (1, 2), (1, 3), (3, 4), (4, 5)]:
        assert ett.link(u, v)
        assert ett.has_edge(u, v)
    assert not ett.link(0, 5)  # already connected
    assert ett.num_components == 1
    assert ett.num_edges == 5
    assert ett.component_size(0) == 6

    ett.reroot(4)
    assert ett.connected(0, 5)

    # Cut bridge (3, 4) -> splits {0, 1, 2, 3} and {4, 5}
    assert ett.cut(3, 4)
    assert not ett.has_edge(3, 4)
    assert ett.num_components == 2
    assert ett.component_size(0) == 4
    assert ett.component_size(5) == 2

    verts_left = np.sort(ett.component_vertices(0))
    verts_right = np.sort(ett.component_vertices(5))
    assert np.array_equal(verts_left, np.array([0, 1, 2, 3], dtype=np.uint64))
    assert np.array_equal(verts_right, np.array([4, 5], dtype=np.uint64))


def test_dynamic_graph_modes_and_replacement_edges():
    # Two 4-cliques {0,1,2,3} and {4,5,6,7} connected by two parallel bridges (2, 4) and (3, 5)
    clique_a = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    clique_b = [(i, j) for i in range(4, 8) for j in range(i + 1, 8)]
    bridges = [(2, 4), (3, 5)]
    all_edges = np.array(clique_a + clique_b + bridges, dtype=np.int64)

    for mode in ("las_vegas", "monte_carlo", "exact"):
        g = DynamicGraph(8, mode=mode, num_trials=12, seed=101)
        assert g.mode == mode
        added = g.insert_batch(all_edges)
        assert added == len(all_edges)
        assert g.num_components == 1
        assert g.num_edges == 14
        assert g.connected(0, 7)

        # Delete every spanning-tree edge inside clique_a one at a time;
        # the redundant non-tree edges in clique_a must replace them and preserve 1 component
        for u, v in [(0, 1), (0, 2), (0, 3)]:
            if g.is_tree_edge(u, v):
                assert g.delete_edge(u, v)
                assert g.num_components == 1
                assert g.connected(0, 7)
                break

        # Delete first bridge (2, 4); second bridge (3, 5) keeps graph connected
        assert g.delete_edge(2, 4)
        assert g.num_components == 1
        assert g.connected(0, 7)

        # Delete second bridge (3, 5); graph disconnects into 2 components of size 4
        assert g.delete_edge(3, 5)
        assert g.num_components == 2
        assert not g.connected(0, 7)
        assert g.component_size(0) == 4
        assert g.component_size(7) == 4

        res = g.connected_batch([[0, 3], [4, 7], [1, 6]])
        assert np.array_equal(res, np.array([True, True, False]))
