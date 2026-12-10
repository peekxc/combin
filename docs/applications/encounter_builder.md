---
hide:
  - toc
---

# RPG 2: Encounters

--8<-- "docs/_includes/attribution.html"

In [RPG 1: Characters](character_creator.md), we combined `Products`, `Permutations`, `Combinations`, `Subsets`, and `DisjointUnion` to represent individual RPG heroes—separating visual cosmetics from the $656$ gameplay **combat builds** (class, equipped skills, and relics).

Building individual heroes is only the first layer of an RPG. As soon as you start balancing combat or testing game mechanics, every interesting question operates *on top of* heroes: which builds counter one another in a 1v1 duel, how do you draft and refine a 4-hero party, and how does a team's turn order, resource budget, and action selection play out against enemy packs? Because every lazy view in `combin` accepts another `IndexedFamily` directly as its ground set, we can model matchups, parties, and entire combat turns using the exact same primitives—without materializing lookup tables or writing custom nested loops.

We begin by reconstructing the $656$-build family from RPG 1: Characters:

```python exec="on" source="above" result="console" session="rpg2"
from combin import CartesianProduct, Combinations, DisjointUnion, Subsets

relics = Subsets(["amulet", "cloak", "lantern", "visor"], order="size")
class_pools = [
    ("warrior", ["shield_wall", "cleave", "taunt", "riposte"], 2),
    ("ranger", ["volley", "mark", "snare", "evade", "trap"], 3),
    ("cleric", ["mend", "bless", "sanctuary", "smite", "cleanse"], 3),
    (
        "mage",
        ["arc_bolt", "fireball", "haste", "frostbind", "ward", "drain"],
        4,
    ),
]
class_builds = [
    CartesianProduct(Combinations(pool, k=k, order="lex"), relics, order="lex")
    for _, pool, k in class_pools
]
builds = DisjointUnion(class_builds)
print("Combat builds:", len(builds), "| sizes:", builds.sizes.tolist())
```

## From Heroes to Matchups

Suppose you want to check combat balance by comparing every possible attacker build against every possible defender build. Order matters—an aggressive Warrior attacking first behaves differently from defending—so all ordered pairs live in the Cartesian product $\mathcal{B} \times \mathcal{B}$, while distinct non-mirror duels live in [2-arrangements](../specializations/arrangements.md) $(\mathcal{B})_2$:

$$
\lvert \mathcal{B} \times \mathcal{B} \rvert = 656^2 = 430{,}336,
\qquad
\lvert (\mathcal{B})_2 \rvert = 656 \times 655 = 429{,}680.
$$

Because [`CartesianProduct`][combin.product.CartesianProduct] and [`Arrangements`][combin.permutations.Arrangements] accept `builds` directly, indexing a single rank decodes both combatants on demand without allocating the full $656 \times 656$ table:

```python exec="on" source="above" result="console" session="rpg2"
from combin import Arrangements

matchups = CartesianProduct(builds, builds, order="lex")
duels = Arrangements(builds, k=2)
print(f"Ordered matchups: {len(matchups):,} | Distinct duels: {len(duels):,}")
pair = matchups[14_820]
print("Matchup #14,820 build coords:", [p.tolist() for p in pair])
print("Recovered matchup rank:", matchups.rank(pair))
```

In the interactive matrix below, six distinct builds form the rows (attackers) and columns (defenders). Hovering any cell highlights its mirror `(col, row)`, and clicking a cell lets you tweak the defender's build by one step to see how a small loadout change flips the matchup:

<div data-rpg-widget="matchups"></div>

## Drafting Four-Hero Parties

Most RPGs send a **party of 4 heroes** into a dungeon. Roster order does not matter—a party of Warrior, Ranger, Cleric, and Mage is the same team regardless of who joined first—and usually you want four distinct builds.

Passing `builds` directly into [`Combinations`][combin.combinatorial.Combinations] indexes every distinct 4-hero party, while [`Multisets`][combin.combinatorial.Multisets] indexes parties where duplicate builds are allowed:

$$
\left\lvert \binom{\mathcal{B}}{4} \right\rvert = \binom{656}{4} = 7{,}645{,}833{,}340,
\qquad
\left(\!\binom{656}{4}\!\right) = \binom{659}{4} = 7{,}786{,}983{,}876.
$$

```python exec="on" source="above" result="console" session="rpg2"
from combin import Multisets

parties = Combinations(builds, k=4, order="gray")
party_multisets = Multisets(builds, k=4, order="lex")
print(f"Distinct 4-hero parties: {len(parties):,}")
print(f"Allowing duplicate builds: {len(party_multisets):,}")
```

More useful than counting billions of teams is what rank-space indexing lets you *do* during team building:

1. Stepping `rank → rank + 1` in revolving-door Gray order (`order="gray"`) keeps three heroes fixed and swaps **exactly one member**, enabling smooth local search across neighboring teams
2. Calling [`comb_boundary_ranks`][combin.combinatorial.comb_boundary_ranks] computes all four 3-hero benched sub-party ranks in $O(k)$ integer arithmetic, making it easy to cache sub-party synergies or scout replacement heroes

```python exec="on" source="above" result="console" session="rpg2"
from combin import comb_boundary_ranks

p0 = {tuple(row) for row in parties[1_000_000].tolist()}
p1 = {tuple(row) for row in parties[1_000_001].tolist()}
print("Heroes unchanged across one Gray step:", len(p0 & p1), "of 4")

sub_faces = comb_boundary_ranks(1_234_567_890, k=4, n=len(builds), order="lex")
print("3-hero benched sub-party ranks:", sub_faces.tolist())
```

Step one hero at a time below, click **Bench & Scout** on any member to evaluate 64 replacement candidates live in WebAssembly, toggle **Allow duplicate builds** to switch to `Multisets`, or click **Send Party to Encounter** to carry this team straight into the combat simulator below:

<div data-rpg-widget="party"></div>

## Modeling a Combat Turn

Drafting a strong party is only half the story. In a tactical RPG, whether a party survives a boss fight—or whether a balance patch breaks a class—depends on everything that happens inside a single combat turn: who acts first, which allies get caught in an enemy spell, how the party splits its shared Action Points, how enemies are clustered, and which skill each hero casts. Testing combat balance across thousands of random scenarios, or searching for the best tactical play for a given party, usually devolves into tangled nested loops and ad-hoc rejection sampling.

Modeling each tactical choice as its own indexed family turns the entire combat turn into clean, composable building blocks:

| Combat mechanic | Indexed family | Cardinality |
| :--- | :--- | :--- |
| Turn order (initiative) | [Permutations](../sets/permutations.md) $S_4$ (`"gray"` swaps adjacent slots) | $4! = 24$ |
| Enemy spell targets | `Subsets` (AoE) or `Combinations` (Chain-2) | $2^4 = 16$ or $\binom{4}{2} = 6$ |
| Shared Action Points (AP) | [Compositions](../sets/compositions.md) $\mathcal{W}(6, 4)$ | $\binom{6 + 4 - 1}{4 - 1} = 84$ |
| Goblin packs ($8$ into $3$ waves) | [Partitions](../sets/partitions.md) $\Pi(8, 3)$ | $P(8, 3) = 5$ |
| Hero combat actions | Class-dependent `Products` over equipped skills | $\prod_{i=0}^{3} k_i \in [16, 256]$ |

In the shared AP pool ($a_0 + a_1 + a_2 + a_3 = 6$ with $a_i \ge 0$), assigning $3$ AP to the Mage differs from assigning $3$ AP to the Warrior, so order matters and allocations form weak compositions $\mathcal{W}(6, 4)$. By contrast, $8$ identical goblins split across $3$ interchangeable packs depend only on the sorted pack sizes ($1 \le w_0 \le w_1 \le w_2$), forming integer partitions $\Pi(8, 3)$—from a clustered `(1, 1, 6)` ambush where area spells shine to an even `(2, 3, 3)` spread:

```python exec="on" source="above" result="console" session="rpg2"
from combin import Compositions, Partitions

ap_splits = Compositions(6, 4, order="lex")
goblin_packs = Partitions(8, 3)
print("AP splits W(6, 4):", len(ap_splits), "| #40:", ap_splits[40].tolist())
print("Goblin pack partitions P(8, 3):", len(goblin_packs))
print(goblin_packs[:])
```

### Sampling and Optimizing a Turn

Because each hero chooses from their class's equipped skill count ($2$ for Warriors, $3$ for Rangers and Clerics, $4$ for Mages), the number of action tuples depends on the drafted lineup: four Warriors have $2^4 = 16$ action tuples, whereas four Mages have $4^4 = 256$.

Once a 4-hero party is drafted, its action dimensions `(k_0, k_1, k_2, k_3)` are known immediately. Sampling a random turn—or sweeping all $24$ turn orders, $84$ AP splits, or up to $256$ action tuples to find the strongest tactical play—takes a handful of vectorized unrank calls:

```python exec="on" source="above" result="console" session="rpg2"
import numpy as np
from combin import perm_unrank, product_count, product_unrank, subset_unrank

rng = np.random.default_rng(42)
action_dims = [2, 3, 3, 4]  # Warrior, Ranger, Cleric, Mage

turn_order = perm_unrank(int(rng.integers(24)), 4, order="gray")
aoe_mask = subset_unrank(int(rng.integers(16)), 4, order="size")
ap_split = ap_splits[int(rng.integers(len(ap_splits)))]
n_act = product_count(action_dims)
actions = product_unrank(int(rng.integers(n_act)), action_dims)
packs = goblin_packs[int(rng.integers(len(goblin_packs)))]

print("Turn order:", turn_order.tolist(), "| AoE:", aoe_mask.tolist())
print("AP split:", ap_split.tolist(), "| actions:", actions.tolist())
print("Goblin packs:", packs.tolist())
```

To sample an encounter uniformly across *all* possible parties without biasing toward Warriors or Mages, group parties by their **class mix**—how many Warriors, Rangers, Clerics, and Mages appear in the 4-hero team. There are only `len(Compositions(4, 4)) = 35` class mixes, and every party inside a given class mix shares the exact same action count $A(\mathbf{n}) = 2^{n_0} 3^{n_1} 3^{n_2} 4^{n_3}$:

```python exec="on" source="above" result="console" session="rpg2"
from combin import comb_count, comps

cls_sizes = [int(s) for s in builds.sizes]
mixes = comps(4, 4, order="lex")
weights = np.array(
    [
        product_count([comb_count(sz, int(c)) for sz, c in zip(cls_sizes, mix)])
        * (2 ** int(mix[0]))
        * (3 ** int(mix[1]))
        * (3 ** int(mix[2]))
        * (4 ** int(mix[3]))
        for mix in mixes
    ],
    dtype=np.float64,
)
chosen_mix = mixes[int(rng.choice(len(mixes), p=weights / weights.sum()))]
print(f"35 class mixes -> sampled mix (W, R, C, M): {chosen_mix.tolist()}")
```

??? note "Scaling past 64 bits"
    Because every rank in `combin` uses fast 64-bit hardware integers, packing an entire multi-layer space into a *single* scalar rank works cleanly up to $2^{64} - 1 \approx 1.84 \times 10^{19}$ states (here, dropping visual cosmetics keeps all 4-hero encounters inside 57 bits). Larger games—say with 10 classes or 8-hero raids—easily exceed 64 bits. In that regime, you do not lose the benefits of combinatorial indexing: simply keep the component ranks as a small tuple of 64-bit integers `(party_rank, init_rank, ap_rank, action_rank, pack_rank)`—or combine those 64-bit sub-ranks with Python's arbitrary-precision `int` at the outermost layer while every inner Rust kernel stays at full 64-bit speed.

Explore the complete combat turn live below. Use **Randomize Turn** to sample new situations for your current 4-hero party, **Swap Turn Order** or `⇄` to trigger setup combos (*Mark Target*, *Bless*, *Haste* before *Cleave* or *Fireball*), toggle **Chain-2 Spell**, change the **Goblin Packs**, or run the instant **Best Turn Order / Best AP Split / Best Actions** sweeps in WebAssembly:

<div data-rpg-widget="encounter"></div>

You can also open the [standalone fullscreen RPG playground](../character-creator.html) to switch directly between the Character Forge, 4-Hero Party Builder, and Tactical Encounter tabs, or inspect the complete runnable script in `examples/character.py`.

??? tip "Beyond games: where these same patterns appear"
    - Grouping parties by a 35-entry class mix mirrors conditional hyperparameter spaces where selecting a model family changes which downstream parameters exist
    - Evaluating all $24$ turn orders, $84$ AP splits, or $64$ single-swap party neighbors via batch unranking carries over to permutation tests, feature selection, and resource-allocation solvers
    - Storing composite rank tuples `(party_rank, turn_rank)` rather than nested JSON yields compact, deterministic replay keys that scale beyond 64 bits

<script type="module" src="../javascripts/rpg/mount.js"></script>
