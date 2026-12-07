"""Progressive RPG combinatorics example powering the Character Creator guide.

Demonstrates composing `combin`'s indexed families across five levels:
1. Character Forge (Cosmetics x Combat Builds via a DisjointUnion over 4 classes)
2. Stratified Rosters (balanced sampling by class, relic count, or primary color)
3. 1v1 Matchup Matrix (CartesianProduct & Arrangements over combat builds)
4. 4-Hero Party Builder (Combinations/Multisets, Gray single-swaps, boundary faces)
5. Tactical Encounter (4-hero party + initiative + spell targets + AP split +
   class-specific actions + enemy wave partitions in a single 57-bit integer).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from combin import (
    Arrangements,
    CartesianProduct,
    Combinations,
    Compositions,
    DisjointUnion,
    Multisets,
    Partitions,
    Permutations,
    Subsets,
    comb_boundary_ranks,
    comb_count,
    comb_rank,
    comb_unrank,
    comp_rank,
    comp_unrank,
    comps,
    npart_count,
    npart_rank,
    npart_unrank,
    perm_count,
    perm_rank,
    perm_unrank,
    product_count,
    product_rank,
    product_unrank,
    subset_count,
    subset_rank,
    subset_unrank,
)
from combin.utility import ensure

SCHEMA_PATH = (
    Path(__file__).resolve().parent.parent / "docs" / "assets" / "rpg-schema.json"
)


def _scalar(val: Any) -> int:
    """Extract a single Python int from a scalar or 1-element rank array."""
    return int(np.asarray(val).item())


def load_schema() -> dict[str, Any]:
    """Load the shared RPG schema used by Python docs and WebAssembly widgets."""
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class DecodedBuild:
    """Decoded gameplay build (class, equipped skills, and relic mask)."""

    rank: int
    class_idx: int
    class_id: str
    skill_indices: tuple[int, ...]
    skill_ids: tuple[str, ...]
    relic_mask: tuple[int, ...]
    relic_ids: tuple[str, ...]
    stats: dict[str, int]


@dataclass(frozen=True)
class DecodedCharacter:
    """Decoded full adventurer combining a gameplay build and visual cosmetics."""

    rank: int
    build: DecodedBuild
    cosmetic_rank: int
    skin: str
    hair: str
    palette: tuple[str, ...]


@dataclass(frozen=True)
class DecodedEncounter:
    """Decoded 4-hero tactical encounter snapshot."""

    rank: int
    class_mix_idx: int
    class_mix: tuple[int, ...]
    party_builds: tuple[int, ...]
    initiative: tuple[int, ...]
    spell_targets: tuple[int, ...]
    ap_split: tuple[int, ...]
    actions: tuple[int, ...]
    enemy_waves: tuple[int, ...]


class EncounterSpace:
    """Bijective 57-bit index over complete 4-hero tactical encounters.

    Groups 4-hero parties by their class mix `Compositions(4, 4)` (35 mixes).
    Within each class mix, every party has the exact same number of hero-specific
    actions, allowing exact `uint64` ranking and unranking in O(1) memory.
    """

    def __init__(self, rpg: RPGSpaces) -> None:
        self.rpg = rpg
        self.party_size: int = int(rpg.schema["partySize"])
        self.ap_budget: int = int(rpg.schema["apBudget"])
        self.enemy_minions: int = int(rpg.schema["enemyMinions"])
        self.enemy_waves: int = int(rpg.schema["enemyWaves"])

        self.class_sizes: tuple[int, ...] = tuple(int(s) for s in rpg.builds.sizes)
        self.class_offsets: tuple[int, ...] = tuple(
            int(o) for o in rpg.builds.offsets[:-1]
        )
        self.class_picks: tuple[int, ...] = tuple(
            int(cls["pick"]) for cls in rpg.schema["classes"]
        )

        self.init_count: int = int(perm_count(self.party_size))
        self.target_count: int = int(subset_count(self.party_size))
        self.ap_count: int = len(Compositions(self.ap_budget, self.party_size))
        self.wave_count: int = int(npart_count(self.enemy_minions, self.enemy_waves))

        mixes = comps(self.party_size, len(self.class_sizes), order="lex")
        self.class_mixes: tuple[tuple[int, ...], ...] = tuple(
            tuple(int(v) for v in row) for row in mixes
        )

        self.mix_party_dims: list[tuple[int, ...]] = []
        self.mix_action_dims: list[tuple[int, ...]] = []
        self.mix_dims: list[tuple[int, ...]] = []
        self.mix_sizes: list[int] = []
        for mix in self.class_mixes:
            p_dims = tuple(
                int(comb_count(n_cls, cnt)) if cnt > 0 else 1
                for n_cls, cnt in zip(self.class_sizes, mix)
            )
            p_total = int(product_count(p_dims))
            a_dims = tuple(
                pick
                for pick, cnt in zip(self.class_picks, mix)
                for _ in range(cnt)
            )
            a_total = int(product_count(a_dims))
            dims = (
                p_total,
                self.init_count,
                self.target_count,
                self.ap_count,
                a_total,
                self.wave_count,
            )
            self.mix_party_dims.append(p_dims)
            self.mix_action_dims.append(a_dims)
            self.mix_dims.append(dims)
            self.mix_sizes.append(int(product_count(dims)))

        self.offsets: NDArray[np.uint64] = np.zeros(
            len(self.mix_sizes) + 1, dtype=np.uint64
        )
        np.cumsum(np.array(self.mix_sizes, dtype=np.uint64), out=self.offsets[1:])
        self._total: int = int(self.offsets[-1])
        self._mix_lookup: dict[tuple[int, ...], int] = {
            mix: i for i, mix in enumerate(self.class_mixes)
        }

    def __len__(self) -> int:
        return self._total

    def unrank(self, rank: int) -> DecodedEncounter:
        """Unrank a single 57-bit encounter integer into all tactical fields."""
        r = int(rank)
        ensure(0 <= r < self._total, f"encounter rank {r} out of [0, {self._total})")
        mix_idx = int(np.searchsorted(self.offsets[1:], np.uint64(r), side="right"))
        local = r - int(self.offsets[mix_idx])
        mix = self.class_mixes[mix_idx]

        p_rank, i_rank, t_rank, ap_rank, a_rank, w_rank = (
            int(v)
            for v in product_unrank(local, self.mix_dims[mix_idx], order="lex")
        )

        # Decode party build ranks grouped in class order (always strictly sorted).
        p_sub = product_unrank(p_rank, self.mix_party_dims[mix_idx], order="lex")
        builds: list[int] = []
        for cls_idx, cnt in enumerate(mix):
            if cnt == 0:
                continue
            chosen = comb_unrank(
                int(p_sub[cls_idx]),
                k=cnt,
                n=self.class_sizes[cls_idx],
                order="lex",
            )
            offset = self.class_offsets[cls_idx]
            builds.extend(offset + int(v) for v in chosen)

        initiative = tuple(
            int(v) for v in perm_unrank(i_rank, self.party_size, order="gray")
        )
        spell_targets = tuple(
            int(v) for v in subset_unrank(t_rank, self.party_size, order="size")
        )
        ap_split = tuple(
            int(v)
            for v in comp_unrank(ap_rank, self.ap_budget, self.party_size, order="lex")
        )
        actions = tuple(
            int(v)
            for v in product_unrank(a_rank, self.mix_action_dims[mix_idx], order="lex")
        )
        enemy_waves = tuple(
            int(v)
            for v in npart_unrank(w_rank, self.enemy_minions, self.enemy_waves)
        )
        return DecodedEncounter(
            rank=r,
            class_mix_idx=mix_idx,
            class_mix=mix,
            party_builds=tuple(builds),
            initiative=initiative,
            spell_targets=spell_targets,
            ap_split=ap_split,
            actions=actions,
            enemy_waves=enemy_waves,
        )

    def rank(self, enc: DecodedEncounter) -> int:
        """Rank a decoded encounter back to its exact 57-bit global integer."""
        builds = sorted(int(b) for b in enc.party_builds)
        ensure(
            len(builds) == self.party_size and len(set(builds)) == self.party_size,
            f"party must contain {self.party_size} distinct builds",
        )
        per_class: list[list[int]] = [[] for _ in self.class_sizes]
        for b in builds:
            cls_idx, local_b = self.rpg.builds.unrank(b).tolist()
            per_class[int(cls_idx)].append(int(local_b))

        mix = tuple(len(group) for group in per_class)
        mix_idx = self._mix_lookup[mix]

        p_sub = [
            _scalar(
                comb_rank(
                    group, n=self.class_sizes[cls_idx], order="lex", is_sorted=True
                )
            )
            if group
            else 0
            for cls_idx, group in enumerate(per_class)
        ]
        p_rank = _scalar(product_rank(p_sub, self.mix_party_dims[mix_idx], order="lex"))
        i_rank = _scalar(perm_rank(list(enc.initiative), order="gray"))
        t_rank = _scalar(subset_rank(list(enc.spell_targets), order="size"))
        ap_rank = _scalar(comp_rank(list(enc.ap_split), self.ap_budget, order="lex"))
        a_rank = _scalar(
            product_rank(list(enc.actions), self.mix_action_dims[mix_idx], order="lex")
        )
        w_rank = _scalar(
            npart_rank(list(enc.enemy_waves), self.enemy_minions, self.enemy_waves)
        )

        local = _scalar(
            product_rank(
                [p_rank, i_rank, t_rank, ap_rank, a_rank, w_rank],
                self.mix_dims[mix_idx],
                order="lex",
            )
        )
        return int(self.offsets[mix_idx]) + local

    def __getitem__(self, rank: int) -> DecodedEncounter:
        return self.unrank(rank)


class RPGSpaces:
    """All five progressive indexed families built from the shared RPG schema."""

    def __init__(self, schema: dict[str, Any] | None = None) -> None:
        self.schema = load_schema() if schema is None else schema
        self.skins = [item["id"] for item in self.schema["skins"]]
        self.hairs = [item["id"] for item in self.schema["hairs"]]
        self.pigments = [item["id"] for item in self.schema["pigments"]]
        self.relic_ids = [item["id"] for item in self.schema["relics"]]
        self.class_ids = [cls["id"] for cls in self.schema["classes"]]

        # Level 1A: Visual-only Cosmetics (54 styles)
        self.appearances = CartesianProduct(self.skins, self.hairs, order="lex")
        self.palettes = Permutations(self.pigments, order="gray")
        self.cosmetics = CartesianProduct(
            self.appearances, self.palettes, order="lex"
        )

        # Level 1B: Gameplay-only Combat Builds (656 loadouts across 4 classes)
        self.relics = Subsets(self.relic_ids, order="size")
        self.class_skills: list[Combinations] = []
        self.class_builds: list[CartesianProduct] = []
        for cls in self.schema["classes"]:
            skill_ids = [s["id"] for s in cls["skills"]]
            skill_family = Combinations(skill_ids, k=int(cls["pick"]), order="lex")
            self.class_skills.append(skill_family)
            self.class_builds.append(
                CartesianProduct(skill_family, self.relics, order="lex")
            )
        self.builds = DisjointUnion(self.class_builds)

        # Level 1 Full Character: Builds x Cosmetics (35,424 adventurers)
        # Placing `builds` first means build_rank = char_rank // len(cosmetics).
        self.characters = CartesianProduct(self.builds, self.cosmetics, order="lex")

        # Level 3A: 1v1 Build Matchups & Distinct Duels
        self.matchups = CartesianProduct(self.builds, self.builds, order="lex")
        self.duels = Arrangements(self.builds, k=2)

        # Level 3B: 4-Hero Parties (distinct vs. allowing duplicates)
        party_k = int(self.schema["partySize"])
        self.parties = Combinations(self.builds, k=party_k, order="gray")
        self.parties_lex = Combinations(self.builds, k=party_k, order="lex")
        self.party_multisets = Multisets(self.builds, k=party_k, order="lex")

        # Level 4: Complete 4-Hero Tactical Encounters (57 bits)
        self.encounters = EncounterSpace(self)

    def build_stats(
        self, class_idx: int, skill_indices: Sequence[int], relic_mask: Sequence[int]
    ) -> dict[str, int]:
        """Compute deterministic `(atk, def, spd, mag)` combat stats for a build."""
        cls = self.schema["classes"][class_idx]
        stats = {k: int(v) for k, v in cls["baseStats"].items()}
        for idx in skill_indices:
            stat_key = str(cls["skills"][idx]["stat"])
            stats[stat_key] += 1
        for i, bit in enumerate(relic_mask):
            if bit:
                relic = self.schema["relics"][i]
                for key in ("atk", "def", "spd", "mag"):
                    stats[key] = max(1, stats[key] + int(relic[key]))
        return stats

    def decode_build(self, build_rank: int) -> DecodedBuild:
        """Decode a combat build rank in `[0, 656)` into structured traits & stats."""
        r = int(build_rank)
        cls_idx, local = self.builds.unrank(r).tolist()
        cls_idx_i, local_i = int(cls_idx), int(local)
        cls = self.schema["classes"][cls_idx_i]
        skill_n = len(cls["skills"])
        skill_k = int(cls["pick"])
        skill_r, relic_r = (
            int(v)
            for v in product_unrank(
                local_i, [len(self.class_skills[cls_idx_i]), len(self.relics)]
            )
        )
        sk_idx = tuple(
            int(v) for v in comb_unrank(skill_r, k=skill_k, n=skill_n, order="lex")
        )
        sk_ids = tuple(str(cls["skills"][i]["id"]) for i in sk_idx)
        mask = tuple(
            int(v) for v in subset_unrank(relic_r, len(self.relic_ids), order="size")
        )
        r_ids = tuple(self.relic_ids[i] for i, b in enumerate(mask) if b)
        stats = self.build_stats(cls_idx_i, sk_idx, mask)
        return DecodedBuild(
            rank=r,
            class_idx=cls_idx_i,
            class_id=str(cls["id"]),
            skill_indices=sk_idx,
            skill_ids=sk_ids,
            relic_mask=mask,
            relic_ids=r_ids,
            stats=stats,
        )

    def decode_character(self, char_rank: int) -> DecodedCharacter:
        """Decode a full character rank in `[0, 35424)` into build + cosmetics."""
        r = int(char_rank)
        n_cos = len(self.cosmetics)
        build_r, cos_r = divmod(r, n_cos)
        app, pal = self.cosmetics[cos_r]
        return DecodedCharacter(
            rank=r,
            build=self.decode_build(build_r),
            cosmetic_rank=cos_r,
            skin=str(app[0]),
            hair=str(app[1]),
            palette=tuple(str(c) for c in pal),
        )

    def matchup_score(self, attacker_rank: int, defender_rank: int) -> int:
        """Compute an antisymmetric 1v1 combat advantage score for two builds."""
        a = self.decode_build(attacker_rank)
        d = self.decode_build(defender_rank)
        # Class triangle + cleric balance: Warrior > Ranger > Mage > Warrior
        cls_edge = (
            (0, 4, 1, -4),
            (-4, 0, 2, 4),
            (-1, -2, 0, 3),
            (4, -4, -3, 0),
        )
        a_off = a.stats["atk"] + a.stats["mag"]
        d_off = d.stats["atk"] + d.stats["mag"]
        a_dur = a.stats["def"] + a.stats["spd"]
        d_dur = d.stats["def"] + d.stats["spd"]
        raw = (a_off - d_dur) - (d_off - a_dur) + cls_edge[a.class_idx][d.class_idx]
        # Skill tag edge: setup/control/heal break ties
        a_cls = self.schema["classes"][a.class_idx]
        d_cls = self.schema["classes"][d.class_idx]
        a_pow = sum(int(a_cls["skills"][i]["power"]) for i in a.skill_indices)
        d_pow = sum(int(d_cls["skills"][i]["power"]) for i in d.skill_indices)
        return int(raw + (a_pow - d_pow) // 4)

    def party_synergy(self, party_builds: Sequence[int]) -> int:
        """Score a 4-hero party by role diversity, stat balance, and skill combos."""
        decoded = [self.decode_build(int(b)) for b in party_builds]
        distinct_classes = len({b.class_idx for b in decoded})
        tags: set[str] = set()
        for b in decoded:
            cls = self.schema["classes"][b.class_idx]
            for idx in b.skill_indices:
                tags.add(str(cls["skills"][idx]["tag"]))
        role_bonus = distinct_classes * 12
        tag_bonus = len(tags) * 5
        has_combo = 10 if ("setup" in tags and ("strike" in tags or "aoe" in tags)) else 0
        has_sustain = 8 if ("heal" in tags and "guard" in tags) else 0
        stat_sum = sum(sum(b.stats.values()) for b in decoded) // 4
        return int(role_bonus + tag_bonus + has_combo + has_sustain + stat_sum)

    def turn_score(self, enc: DecodedEncounter) -> dict[str, int]:
        """Evaluate a 4-hero encounter turn (order, AP, spell targets, actions, waves)."""
        decoded = [self.decode_build(b) for b in enc.party_builds]
        max_wave = max(enc.enemy_waves)
        n_targeted = sum(enc.spell_targets)
        incoming_aoe = n_targeted * (6 + max_wave)

        damage = 0
        mitigated = 0
        healed = 0
        active_buff = 0
        combo_hits = 0

        for slot in enc.initiative:
            hero = decoded[slot]
            cls = self.schema["classes"][hero.class_idx]
            skill = cls["skills"][hero.skill_indices[enc.actions[slot]]]
            ap = enc.ap_split[slot]
            cost = int(skill["ap"])
            if ap < cost:
                # Not enough AP: hero falls back to a basic 3-damage strike.
                damage += 3
                continue
            extra_ap = (ap - cost) * 2
            stat_val = hero.stats[str(skill["stat"])]
            tag = str(skill["tag"])
            hit = int(skill["power"]) + stat_val // 2 + extra_ap
            if tag == "aoe":
                hit += max_wave * 2
            if tag in ("strike", "aoe", "counter") and active_buff > 0:
                hit += active_buff
                combo_hits += 1
            if tag == "counter" and enc.spell_targets[slot]:
                hit += 7
            damage += hit
            if tag == "setup":
                active_buff += int(skill["buff"])
            block = int(skill["block"])
            if tag == "dodge" and enc.spell_targets[slot]:
                block += 6 + max_wave
            elif tag == "guard":
                block += n_targeted * 2
            mitigated += block
            healed += int(skill["heal"]) * (2 if n_targeted >= 2 else 1)

        net_taken = max(0, incoming_aoe - mitigated)
        effective_heal = min(net_taken, healed)
        total = damage + effective_heal + min(incoming_aoe, mitigated) - net_taken
        return {
            "score": int(total),
            "damage": int(damage),
            "blocked": int(min(incoming_aoe, mitigated)),
            "healed": int(effective_heal),
            "incoming": int(incoming_aoe),
            "combos": int(combo_hits),
        }


def main() -> None:
    """Print a concise tour across all five RPG levels."""
    rpg = RPGSpaces()
    print(f"Level 1  | Cosmetics: {len(rpg.cosmetics):,} | Builds: {len(rpg.builds):,} | Full Characters: {len(rpg.characters):,}")
    hero = rpg.decode_character(19_420)
    print(f"  Hero #19,420 -> {hero.build.class_id} ({hero.skin}, {hero.hair}, palette={hero.palette})")
    print(f"  Build #{hero.build.rank} -> skills={hero.build.skill_ids}, relics={hero.build.relic_ids}, stats={hero.build.stats}")

    print(f"Level 3A | Matchups: {len(rpg.matchups):,} | Distinct duels: {len(rpg.duels):,}")
    print(f"Level 3B | 4-Hero Parties: {len(rpg.parties):,} | Multisets: {len(rpg.party_multisets):,}")
    party_r = 1_234_567_890
    faces = comb_boundary_ranks(party_r, k=4, n=len(rpg.builds), order="lex")
    print(f"  Party #{party_r:,} -> 3-hero benched sub-party ranks: {faces.tolist()}")

    print(f"Level 4  | Complete 4-Hero Encounters: {len(rpg.encounters):,} ({len(rpg.encounters).bit_length()} bits)")
    enc_r = 42_000_000_000_000_000
    enc = rpg.encounters[enc_r]
    assert rpg.encounters.rank(enc) == enc_r
    print(f"  Encounter #{enc_r:,} -> mix={enc.class_mix}, party={enc.party_builds}, init={enc.initiative}, ap={enc.ap_split}, waves={enc.enemy_waves}")


if __name__ == "__main__":
    main()
