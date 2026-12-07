"""Invariant tests for the progressive RPG combinatorics example."""

import numpy as np

from combin import (
    Combinations,
    DisjointUnion,
    IndexedFamily,
    comb_boundary_ranks,
    comb_count,
    comb_rank,
    comb_unrank,
)
from examples.character import RPGSpaces


def test_disjoint_union_native_api() -> None:
    c2 = Combinations(["a", "b", "c"], k=2, order="lex")
    c0 = Combinations(["a", "b"], k=5, order="lex")  # empty part (len 0)
    c3 = Combinations(["w", "x", "y", "z"], k=3, order="lex")
    u_varargs = DisjointUnion(c2, c0, c3)
    u_seq = DisjointUnion([c2, c0, c3])

    assert isinstance(u_varargs, IndexedFamily)
    assert len(u_varargs) == len(u_seq) == 7
    assert np.array_equal(np.asarray(u_varargs), np.asarray(u_seq))
    # Empty middle part is skipped cleanly
    part_idx, elem = u_varargs.decode(3)
    assert part_idx == 2 and elem.tolist() == ["w", "x", "y"]
    assert u_varargs[-1].tolist() == [2, 3]
    assert [row.tolist() for row in u_varargs] == u_varargs[:].tolist()
    assert np.array([0, 2]) in u_varargs
    assert np.array([1, 0]) not in u_varargs


def test_rpg_cardinalities_and_protocol() -> None:
    rpg = RPGSpaces()
    assert isinstance(rpg.builds, IndexedFamily)
    assert len(rpg.cosmetics) == 54
    assert len(rpg.builds) == 656
    assert len(rpg.characters) == 35_424
    assert len(rpg.matchups) == 430_336
    assert len(rpg.duels) == 429_680
    assert len(rpg.parties) == 7_645_833_340
    assert len(rpg.encounters) == 132_430_340_418_969_600
    assert len(rpg.encounters).bit_length() == 57


def test_disjoint_union_and_character_round_trip() -> None:
    rpg = RPGSpaces()
    rng = np.random.default_rng(7)

    # Full exhaustive check over all 656 builds
    all_b = np.arange(len(rpg.builds), dtype=np.uint64)
    coords = rpg.builds[all_b]
    assert coords.shape == (656, 2)
    assert np.array_equal(rpg.builds.rank(coords), all_b)
    assert rpg.builds.check(coords)
    assert not rpg.builds.check(np.array([-1, 0]))
    assert not rpg.builds.check(np.array([4, 0]))
    assert not rpg.builds.check(np.array([0, 96]))

    # Character round-trip and projection build_rank == char_rank // 54
    sample_c = rng.choice(len(rpg.characters), size=128, replace=False).astype(
        np.uint64
    )
    batch = rpg.characters[sample_c]
    assert np.array_equal(rpg.characters.rank(batch), sample_c)
    for r in sample_c[:20]:
        hero = rpg.decode_character(int(r))
        assert hero.build.rank == int(r) // len(rpg.cosmetics)
        assert hero.cosmetic_rank == int(r) % len(rpg.cosmetics)


def test_higher_order_matchups_parties_and_gray_swaps() -> None:
    rpg = RPGSpaces()
    rng = np.random.default_rng(13)

    # Matchups and duels round-trip
    m_ranks = rng.choice(len(rpg.matchups), size=64, replace=False).astype(np.uint64)
    assert np.array_equal(rpg.matchups.rank(rpg.matchups[m_ranks]), m_ranks)
    d_ranks = rng.choice(len(rpg.duels), size=64, replace=False).astype(np.uint64)
    assert np.array_equal(rpg.duels.rank(rpg.duels[d_ranks]), d_ranks)

    # 4-hero parties round-trip (scalar + batch)
    p_ranks = rng.choice(len(rpg.parties), size=32, replace=False).astype(np.uint64)
    p_batch = rpg.parties[p_ranks]
    assert p_batch.shape == (32, 4, 2)
    assert np.array_equal(rpg.parties.rank(p_batch), p_ranks)
    assert int(rpg.parties.rank(rpg.parties[int(p_ranks[0])])) == int(p_ranks[0])

    # Gray order swaps exactly one hero between consecutive party ranks
    start = 1_000_000
    prev = {tuple(row) for row in rpg.parties[start].tolist()}
    for r in range(start + 1, start + 25):
        curr = {tuple(row) for row in rpg.parties[r].tolist()}
        assert len(prev.symmetric_difference(curr)) == 2
        prev = curr

    # Boundary faces match benching each hero in turn
    n_b = len(rpg.builds)
    for r in [0, 42, 123_456_789]:
        party = comb_unrank(r, k=4, n=n_b, order="lex")
        faces = comb_boundary_ranks(r, k=4, n=n_b, order="lex")
        expected = sorted(
            np.asarray(
                comb_rank(np.delete(party, i), n=n_b, order="lex", is_sorted=True)
            ).item()
            for i in range(4)
        )
        assert sorted(int(f) for f in faces) == expected


def test_encounter_class_mix_sum_and_57bit_round_trip() -> None:
    rpg = RPGSpaces()
    enc_space = rpg.encounters

    # Sum of class-mix party counts equals C(656, 4)
    party_sum = sum(dims[0] for dims in enc_space.mix_dims)
    assert party_sum == comb_count(len(rpg.builds), 4)

    # Round-trip on boundaries + class-mix boundaries + random 57-bit ranks
    test_ranks = [0, len(enc_space) - 1]
    for off in enc_space.offsets[:-1]:
        test_ranks.append(int(off))
        if int(off) > 0:
            test_ranks.append(int(off) - 1)
    rng = np.random.default_rng(99)
    for _ in range(100):
        test_ranks.append(int(rng.integers(0, len(enc_space), dtype=np.int64)))

    for r in test_ranks:
        dec = enc_space[r]
        assert enc_space.rank(dec) == r
        assert sum(dec.class_mix) == 4
        assert sum(dec.ap_split) == 6
        assert sum(dec.enemy_waves) == 8
        assert len(set(dec.party_builds)) == 4
        assert list(dec.party_builds) == sorted(dec.party_builds)
        for slot, b_rank in enumerate(dec.party_builds):
            build = rpg.decode_build(b_rank)
            assert 0 <= dec.actions[slot] < len(build.skill_ids)
