import math

import numpy as np
import pytest

from combin import (
    Arrangements,
    BalancedSequences,
    CartesianProduct,
    Combinations,
    Compositions,
    IndexedFamily,
    Multisets,
    Partitions,
    Permutations,
    PrueferSequences,
    Subsets,
    product_rank,
    product_unrank,
    tree_check,
)


def _assert_array_family_invariants(view: IndexedFamily, batch_size: int = 3) -> None:
    """Verify full IndexedFamily bijection, iteration, slicing, and batch invariants."""
    assert isinstance(view, IndexedFamily)
    total = len(view)
    assert total > 0

    all_ranks = np.arange(total, dtype=np.uint64)
    batch = view.unrank(all_ranks)
    assert batch.shape[0] == total
    assert np.array_equal(view[all_ranks], batch)
    assert np.array_equal(view[:], batch)
    assert np.array_equal(np.asarray(view), batch)
    assert np.array_equal(np.array(view), batch)
    assert np.array_equal(view[0], batch[0])
    assert np.array_equal(view[-1], batch[-1])
    assert np.array_equal(view.rank(batch), all_ranks)
    assert view.check(batch)

    for r in range(total):
        el = view[r]
        assert np.array_equal(el, batch[r])
        assert np.array_equal(view.unrank(r), el)
        assert view.rank(el) == r
        assert el in view

    elements = list(view)
    assert len(elements) == total
    assert np.array_equal(np.vstack(elements), batch)

    chunks = list(view.batched(batch_size))
    assert sum(c.shape[0] for c in chunks) == total
    assert np.array_equal(np.vstack(chunks), batch)

    empty = view[0:0]
    assert empty.shape == (0, batch.shape[1])
    empty_ranks = view.rank(empty)
    assert isinstance(empty_ranks, np.ndarray) and empty_ranks.size == 0
    assert not view.check(empty)

    with pytest.raises(IndexError):
        _ = view[total]
    with pytest.raises(IndexError):
        _ = view[-(total + 1)]
    with pytest.raises(ValueError):
        _ = view.unrank(total)
    with pytest.raises(ValueError):
        _ = view.unrank(-1)


def test_all_finite_family_views_bijection_and_protocol():
    views: list[IndexedFamily] = [
        CartesianProduct([0, 1], [10, 20, 30], order="lex"),
        CartesianProduct(["a", "b"], [0, 1], order="colex"),
        CartesianProduct(["x", "y"], repeat=3, order="gray"),
        Combinations(5, 2, order="lex"),
        Combinations(["moon", "leaf", "flame", "wave", "spark"], 2, order="colex"),
        Combinations(5, 3, order="gray"),
        Multisets(4, 2, order="lex"),
        Multisets(["a", "b", "c"], 2, order="colex"),
        Subsets(4, order="lex"),
        Subsets(["g", "s", "b", "p"], order="colex"),
        Subsets(3, order="gray"),
        Subsets(4, order="size"),
        Permutations(3, order="lex"),
        Permutations(["key", "potion", "compass"], order="gray"),
        Arrangements(4, 2),
        Arrangements(["a", "b", "c", "d"], 2),
        Partitions(7, 3),
        Compositions(4, 3, order="lex"),
        Compositions(4, 3, order="colex"),
        BalancedSequences(3),
        PrueferSequences(4),
    ]
    for view in views:
        _assert_array_family_invariants(view, batch_size=3)

    # Family-specific checks and domain helpers
    comb_lbl = Combinations(["a", "b", "c", "d"], 2, order="lex")
    assert comb_lbl.rank(["c", "a"]) == comb_lbl.rank(["a", "c"])
    assert ["a", "c"] in comb_lbl
    assert ["c", "a"] not in comb_lbl
    assert ["a", "a"] not in comb_lbl
    assert ["a", "z"] not in comb_lbl

    sub = Subsets(["glasses", "scarf", "satchel", "pin"], order="size")
    assert list(sub.select(0)) == []
    assert list(sub.select(len(sub) - 1)) == ["glasses", "scarf", "satchel", "pin"]
    assert sub.rank([True, False, True, False]) == sub.rank([1, 0, 1, 0])
    assert [0, 2, 0, 1] not in sub

    trees = PrueferSequences(5)
    assert tree_check(trees.tree(0))
    assert tree_check(trees.tree(len(trees) - 1))


def test_character_creator_composite_product_and_stratification():
    appearances = CartesianProduct(
        ["Light", "Warm", "Deep"],
        ["Crop", "Sweep", "Curls"],
        ["Forest", "Indigo", "Clay"],
        order="lex",
    )
    skills = Combinations(["moon", "leaf", "flame", "wave", "spark"], 2, order="lex")
    inventory = Permutations(["key", "potion", "compass"], order="lex")
    accessories = Subsets(["glasses", "scarf", "satchel", "pin"], order="size")

    characters = CartesianProduct(
        appearances, skills, inventory, accessories, order="lex"
    )
    assert isinstance(characters, IndexedFamily)
    assert len(characters) == 27 * 10 * 6 * 16 == 25_920

    # Global rank 11945 <-> per-family ranks (12, 4, 2, 9)
    dims = [len(appearances), len(skills), len(inventory), len(accessories)]
    expected_global = int(product_rank([12, 4, 2, 9], dims=dims, order="lex")[0])
    assert expected_global == 11_945

    char = characters[expected_global]
    assert isinstance(char, tuple) and len(char) == 4
    assert np.array_equal(char[0], appearances[12])
    assert np.array_equal(char[1], skills[4])
    assert np.array_equal(char[2], inventory[2])
    assert np.array_equal(char[3], accessories[9])
    assert characters.rank(char) == expected_global
    assert char in characters
    assert ("bad", char[1], char[2], char[3]) not in characters

    # Vectorized batch unrank/rank round-trip
    rng = np.random.default_rng(42)
    sample_ranks = rng.choice(len(characters), size=250, replace=False).astype(
        np.uint64
    )
    batch = characters[sample_ranks]
    assert isinstance(batch, tuple) and len(batch) == 4
    assert [arr.shape for arr in batch] == [(250, 3), (250, 2), (250, 3), (250, 4)]
    assert np.array_equal(characters.rank(batch), sample_ranks)
    assert characters.check(batch)

    # Stratified sampling by accessory count k in 0..4 (including k = 0!)
    acc_names = ["glasses", "scarf", "satchel", "pin"]
    strata_total = 0
    for k in range(5):
        stratum = CartesianProduct(
            appearances,
            skills,
            inventory,
            Combinations(acc_names, k, order="lex"),
            order="lex",
        )
        strata_total += len(stratum)
        r_draw = rng.choice(len(stratum), size=5, replace=False).astype(np.uint64)
        s_batch = stratum[r_draw]
        assert s_batch[3].shape == (5, k)
        assert np.array_equal(stratum.rank(s_batch), r_draw)
        single = stratum[int(r_draw[0])]
        assert single[3].shape == (k,)
        assert stratum.rank(single) == int(r_draw[0])
        assert single in stratum
    assert strata_total == len(characters)


def test_mixed_and_nested_composite_products_iteration_and_orders():
    inner = CartesianProduct(
        ["red", "blue"],
        Combinations(4, 2, order="lex"),
        order="lex",
    )
    assert len(inner) == 2 * 6 == 12

    for order in ("lex", "colex", "gray"):
        outer = CartesianProduct(inner, BalancedSequences(2), batch_size=5, order=order)
        total = len(outer)
        assert total == 12 * 2 == 24

        all_ranks = np.arange(total, dtype=np.uint64)
        batch = outer[all_ranks]
        assert np.array_equal(outer.rank(batch), all_ranks)
        assert outer.check(batch)

        # Element-wise iteration matches random-access indexing at every rank
        elements = list(outer)
        assert len(elements) == total
        for r, item in enumerate(elements):
            direct = outer[r]
            assert item[0][0] == direct[0][0]
            assert np.array_equal(item[0][1], direct[0][1])
            assert np.array_equal(item[1], direct[1])
            assert outer.rank(item) == r
            assert item in outer

        # Batched iteration preserves total count and matches product_unrank
        chunks = list(outer.batched(7))
        assert [c[1].shape[0] for c in chunks] == [7, 7, 7, 3]
        sub_ranks = product_unrank(all_ranks, dims=[12, 2], order=order)
        assert np.array_equal(outer.rank(outer[:]), all_ranks)
        assert outer[0][0][0] == inner[int(sub_ranks[0, 0])][0]

        # Empty slice on nested composite product
        empty = outer[0:0]
        assert empty[0][0].shape == (0,)
        assert empty[0][1].shape == (0, 2)
        assert empty[1].shape == (0, 4)
        empty_ranks = outer.rank(empty)
        assert isinstance(empty_ranks, np.ndarray) and empty_ranks.size == 0
        assert not outer.check(empty)


def test_degenerate_and_custom_indexed_family_edge_cases():
    # k = 0 and n = 0 singleton families
    for singleton in (
        Combinations(4, 0, order="lex"),
        Multisets(4, 0, order="lex"),
        Arrangements(4, 0),
        Subsets(0, order="lex"),
        Permutations(0, order="lex"),
    ):
        assert len(singleton) == 1
        assert singleton[0].shape == (0,)
        assert singleton.rank([]) == 0
        assert [] in singleton
        assert len(list(singleton)) == 1
        assert len(list(singleton.batched())) == 1

    # Empty families (cardinality 0)
    for empty_family in (
        Combinations(3, 5),
        Multisets(0, 2),
        Arrangements(2, 4),
        Partitions(0, 0),
        Partitions(2, 5),
        CartesianProduct(Combinations(3, 5), [0, 1]),
    ):
        assert len(empty_family) == 0
        assert list(empty_family) == []
        assert list(empty_family.batched()) == []
        assert not empty_family.check([0, 1])
        with pytest.raises(IndexError):
            _ = empty_family[0]
        with pytest.raises(ValueError):
            _ = empty_family.unrank(0)

    # Duplicate labels reject ranking cleanly
    dup_comb = Combinations(["a", "a", "b"], 2)
    assert len(dup_comb) == 3
    with pytest.raises(ValueError):
        _ = dup_comb.rank(["a", "b"])

    # Custom user-defined IndexedFamily works inside CartesianProduct
    class EvenNumbers:
        def __init__(self, count: int):
            self._n = count

        def __len__(self) -> int:
            return self._n

        def unrank(self, ranks):
            arr = np.asarray(ranks, dtype=np.int64)
            return int(arr.item()) * 2 if arr.ndim == 0 else arr * 2

        def rank(self, items):
            arr = np.asarray(items, dtype=np.int64)
            if arr.ndim == 0:
                val = int(arr.item())
                if val % 2 != 0 or not (0 <= val // 2 < self._n):
                    raise ValueError("not in family")
                return val // 2
            return (arr // 2).astype(np.uint64)

        def check(self, items) -> bool:
            arr = np.asarray(items, dtype=np.int64)
            return bool(np.all((arr % 2 == 0) & (arr >= 0) & (arr < 2 * self._n)))

        def __getitem__(self, key):
            return self.unrank(key)

        def __iter__(self):
            for i in range(self._n):
                yield i * 2

        def __contains__(self, item) -> bool:
            return self.check(item)

        def batched(self, batch_size: int | None = None):
            yield self.unrank(np.arange(self._n))

    evens = EvenNumbers(4)
    assert isinstance(evens, IndexedFamily)
    prod = CartesianProduct(evens, ["x", "y"])
    assert len(prod) == 8
    assert prod[5] == (4, "y")
    assert prod.rank((4, "y")) == 5
    assert (4, "y") in prod
    assert (3, "y") not in prod


def test_ground_set_functors_over_array_indexed_families():
    edges5 = Combinations(5, 2, order="lex")
    edges4 = Combinations(4, 2, order="lex")
    edges3 = Combinations(3, 2, order="lex")

    # 1. Combinations over Combinations: 4-edge graphs on 5 vertices
    graphs_4e = Combinations(edges5, k=4, batch_size=32, order="lex")
    assert isinstance(graphs_4e, IndexedFamily)
    assert len(graphs_4e) == 210
    g0 = graphs_4e[0]
    assert g0.shape == (4, 2)
    assert graphs_4e.rank(g0) == 0
    assert g0 in graphs_4e

    # Invalid / unsorted inner combination rejected by check()
    bad_inner = g0.copy()
    bad_inner[0] = bad_inner[0][::-1]
    assert bad_inner not in graphs_4e
    dup_outer = np.vstack([g0[0], g0[0], g0[1], g0[2]])
    assert dup_outer not in graphs_4e

    all_r = np.arange(len(graphs_4e), dtype=np.uint64)
    all_g = graphs_4e[all_r]
    assert all_g.shape == (210, 4, 2)
    assert np.array_equal(graphs_4e.rank(all_g), all_r)
    assert graphs_4e.check(all_g)
    assert len(list(graphs_4e)) == 210
    assert np.array_equal(np.stack(list(graphs_4e)), all_g)
    assert np.array_equal(np.concatenate(list(graphs_4e.batched(50)), axis=0), all_g)

    empty_g = graphs_4e[0:0]
    assert empty_g.shape == (0, 4, 2)
    empty_r = graphs_4e.rank(empty_g)
    assert isinstance(empty_r, np.ndarray) and empty_r.size == 0

    # k = 0 singleton over IndexedFamily
    zero_e = Combinations(edges5, k=0, order="lex")
    assert len(zero_e) == 1
    assert zero_e[0].shape == (0, 2)
    assert zero_e.rank(zero_e[0]) == 0
    assert zero_e[0] in zero_e

    # 2. Multisets, Permutations, Arrangements over IndexedFamily
    for view, expected_len, item_shape in (
        (Multisets(edges4, k=2, batch_size=7, order="colex"), 21, (2, 2)),
        (Permutations(edges3, batch_size=4, order="gray"), 6, (3, 2)),
        (Arrangements(edges4, k=2, batch_size=8), 30, (2, 2)),
    ):
        assert len(view) == expected_len
        r_all = np.arange(expected_len, dtype=np.uint64)
        batch = view[r_all]
        assert batch.shape == (expected_len, *item_shape)
        assert np.array_equal(view.rank(batch), r_all)
        assert view.check(batch)
        elems = list(view)
        assert len(elems) == expected_len
        assert all(el.shape == item_shape for el in elems)
        assert np.array_equal(np.stack(elems), batch)
        assert np.array_equal(np.concatenate(list(view.batched()), axis=0), batch)

    # 3. Subsets over Combinations: all 2^10 = 1,024 simple graphs on 5 vertices
    all_graphs = Subsets(edges5, order="size")
    assert len(all_graphs) == 1024
    assert all_graphs.select(0).shape == (0, 2)
    assert all_graphs.select(1023).shape == (10, 2)
    assert np.array_equal(all_graphs.select(1023), edges5[:])
    g42 = all_graphs.select(42)
    assert np.array_equal(g42, edges5[np.flatnonzero(all_graphs[42])])

    # 4. 3-level cross-functor nesting: CartesianProduct over Combinations over Combinations
    labeled_graphs = CartesianProduct(
        ["teamA", "teamB"],
        Combinations(edges4, k=2, order="lex"),
        batch_size=7,
        order="lex",
    )
    assert len(labeled_graphs) == 2 * 15 == 30
    r30 = np.arange(30, dtype=np.uint64)
    b30 = labeled_graphs[r30]
    assert b30[0].shape == (30,)
    assert b30[1].shape == (30, 2, 2)
    assert np.array_equal(labeled_graphs.rank(b30), r30)
    assert labeled_graphs.check(b30)
    elems30 = list(labeled_graphs)
    assert len(elems30) == 30
    for idx, el in enumerate(elems30):
        assert labeled_graphs.rank(el) == idx
        assert el in labeled_graphs


def test_ground_set_functors_over_composite_families():
    appearances = CartesianProduct(
        ["light", "warm", "deep"],
        ["crop", "sweep", "curls"],
        ["forest", "indigo", "clay"],
        order="lex",
    )
    skills = Combinations(["moon", "leaf", "flame", "wave", "shock"], 2, order="lex")
    inventory = Permutations(["key", "compass", "potion"], order="lex")
    accessories = Subsets(["glasses", "scarf", "satchel", "pin"], order="size")
    characters = CartesianProduct(
        appearances, skills, inventory, accessories, order="lex"
    )

    # 4-adventurer parties: C(25_920, 4) = 18_803_046_126_291_120 (zero materialization)
    parties = Combinations(characters, k=4, order="lex")
    assert len(parties) == math.comb(25_920, 4)
    sample_r = np.array([0, 42, 1_000_000_000, len(parties) - 1], dtype=np.uint64)
    p0 = parties[42]
    assert isinstance(p0, tuple) and [a.shape for a in p0] == [
        (4, 3),
        (4, 2),
        (4, 3),
        (4, 4),
    ]
    assert parties.rank(p0) == 42
    assert p0 in parties
    p_batch = parties[sample_r]
    assert [a.shape for a in p_batch] == [(4, 4, 3), (4, 4, 2), (4, 4, 3), (4, 4, 4)]
    assert np.array_equal(parties.rank(p_batch), sample_r)
    assert parties.check(p_batch)

    # Ordered 3-adventurer lineups: P(25_920, 3) = 17_414_208_622_080
    lineups = Arrangements(characters, k=3)
    assert len(lineups) == 25_920 * 25_919 * 25_918
    l_ranks = np.array([0, 999, len(lineups) - 1], dtype=np.uint64)
    l_batch = lineups[l_ranks]
    assert [a.shape for a in l_batch] == [(3, 3, 3), (3, 3, 2), (3, 3, 3), (3, 3, 4)]
    assert np.array_equal(lineups.rank(l_batch), l_ranks)
    assert lineups.rank(lineups[999]) == 999
    assert lineups[999] in lineups

    # Small composite family inside Permutations, Multisets, and Subsets.select
    small_comp = CartesianProduct(["a", "b"], Combinations(3, 2, order="lex"))
    assert len(small_comp) == 6

    perm_comp = Permutations(small_comp, batch_size=50, order="lex")
    assert len(perm_comp) == 720
    pr = np.array([0, 17, 719], dtype=np.uint64)
    pb = perm_comp[pr]
    assert pb[0].shape == (3, 6) and pb[1].shape == (3, 6, 2)
    assert np.array_equal(perm_comp.rank(pb), pr)
    assert perm_comp.rank(perm_comp[17]) == 17
    assert perm_comp[17] in perm_comp

    # Full element-wise iteration over composite ground-set functor
    m_comp = Multisets(small_comp, k=2, batch_size=5, order="lex")
    assert len(m_comp) == 21
    m_elems = list(m_comp)
    assert len(m_elems) == 21
    for r, el in enumerate(m_elems):
        assert m_comp.rank(el) == r
        assert el in m_comp

    # Subsets over composite family via select()
    sub_comp = Subsets(small_comp, order="size")
    assert len(sub_comp) == 64
    empty_sel = sub_comp.select(0)
    assert empty_sel[0].shape == (0,) and empty_sel[1].shape == (0, 2)
    full_sel = sub_comp.select(63)
    assert full_sel[0].shape == (6,) and full_sel[1].shape == (6, 2)


def test_indexed_family_array_protocol_and_sequence_semantics():
    # String sequences follow standard Python / itertools element semantics
    c_str = Combinations("abc", 2, order="lex")
    assert len(c_str) == 3
    arr_str = np.asarray(c_str)
    assert arr_str.shape == (3, 2)
    assert arr_str.tolist() == [["a", "b"], ["a", "c"], ["b", "c"]]
    assert np.array_equal(c_str[:], arr_str)

    p_str = CartesianProduct("ab", "12", order="lex")
    assert np.asarray(p_str).tolist() == [
        ["a", "1"],
        ["a", "2"],
        ["b", "1"],
        ["b", "2"],
    ]
    assert np.asarray(Permutations("ab", order="lex")).tolist() == [
        ["a", "b"],
        ["b", "a"],
    ]

    # dtype conversion and NEP-52 copy semantics (O(1) rejection on huge families)
    c_idx = Combinations(5, 2, order="lex")
    as_f32 = np.asarray(c_idx, dtype=np.float32)
    assert as_f32.dtype == np.float32
    assert np.array_equal(as_f32, np.asarray(c_idx).astype(np.float32))
    assert np.array_equal(np.array(c_idx, copy=True), np.asarray(c_idx))

    huge = Combinations(100, 10, order="lex")
    with pytest.raises(ValueError):
        _ = np.array(huge, copy=False)
    with pytest.raises(ValueError):
        _ = np.array(CartesianProduct(range(100), repeat=6), copy=False)

    # Empty and k = 0 degenerate families materialize cleanly
    assert np.asarray(Combinations(3, 5)).shape == (0, 5)
    assert np.asarray(Combinations("abc", 0)).shape == (1, 0)
    assert np.asarray(Permutations(0)).shape == (1, 0)
    assert np.asarray(Subsets(0)).shape == (1, 0)
    assert np.asarray(CartesianProduct(Combinations(3, 5), [0, 1])).shape == (0,)

    # Homogeneous nested IndexedFamily preserves multi-dimensional ndarray shape
    edges5 = Combinations(5, 2, order="lex")
    graphs = Combinations(edges5, k=4, order="lex")
    g_arr = np.asarray(graphs)
    assert g_arr.shape == (210, 4, 2)
    assert np.array_equal(g_arr, graphs.unrank(np.arange(len(graphs), dtype=np.uint64)))
    assert np.array_equal(graphs[:], g_arr)

    # Composite CartesianProduct and functors over it materialize as structured arrays
    small_comp = CartesianProduct(["a", "b"], Combinations(3, 2, order="lex"))
    s_arr = np.asarray(small_comp)
    s_soa = small_comp[:]
    assert s_arr.shape == (6,)
    assert np.array_equal(s_arr["f0"], s_soa[0])
    assert np.array_equal(s_arr["f1"], s_soa[1])

    nested = CartesianProduct(small_comp, BalancedSequences(2), order="colex")
    n_arr = np.asarray(nested)
    n_soa = nested[:]
    assert n_arr.shape == (12,)
    assert np.array_equal(n_arr["f0"]["f0"], n_soa[0][0])
    assert np.array_equal(n_arr["f0"]["f1"], n_soa[0][1])
    assert np.array_equal(n_arr["f1"], n_soa[1])

    m_comp = Multisets(small_comp, k=2, order="lex")
    m_arr = np.asarray(m_comp)
    m_soa = m_comp[:]
    assert m_arr.shape == (21,)
    assert np.array_equal(m_arr["f0"], m_soa[0])
    assert np.array_equal(m_arr["f1"], m_soa[1])

    zero_comp = Combinations(small_comp, k=0, order="lex")
    z_arr = np.asarray(zero_comp)
    assert z_arr.shape == (1,)
    assert z_arr["f0"].shape == (1, 0)
    assert z_arr["f1"].shape == (1, 0, 2)
