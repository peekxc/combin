---
hide:
  - toc
---

# RPG 1: Characters

--8<-- "docs/_includes/attribution.html"

Most combinatorics introductions start with letters or balls in urns, which makes it easy to miss where these structures appear in real software. In a role-playing game (RPG), almost every customization menu—appearance pickers, color palettes, skill loadouts, and gear toggles—is already a combinatorial family in disguise.

You do not need combinatorics just to roll one random hero or serialize a save file as JSON. Where [indexed families](../sets/index.md#indexed-family-abstraction) pay off is when every valid configuration maps reversibly to a single 0-based integer rank $r \in \{0, \dots, N - 1\}$ with no lookup tables:

- Collision-free batch sampling of $B$ distinct heroes by drawing unique integers in $[0, N)$ and decoding them in one vectorized pass
- Compact fixed-width integer keys that fit in a database column, cache entry, or bookmarkable URL
- Structured local transitions in Gray order, where stepping from rank $r$ to $r + 1$ changes one trait at a time

This page builds an RPG character creator one family at a time—running every interactive widget live in Rust compiled to WebAssembly (`combin-wasm`)—before [RPG 2: Encounters](encounter_builder.md) promotes those heroes into 1v1 matchups, 4-hero parties, and tactical combat turns.

## Modeling One Adventurer

Suppose you are designing a character creator for an RPG. Players customize several independent aspects of a hero: how they look, how their outfit is colored, which combat skills they equip, and which optional relics they carry. Each menu imposes a slightly different rule on what counts as a valid selection, and each rule matches a different indexed family in `combin`.

### Independent Traits as Products

Start with appearance. Choosing a skin tone does not restrict your choice of hair style—any pairing is valid. When a configuration consists of one choice from each of several independent lists, the resulting space is a [Cartesian product](../sets/product.md):

$$
\mathcal{A} = \text{Skin} \times \text{Hair},
\qquad
\lvert \mathcal{A} \rvert = \lvert \text{Skin} \rvert \cdot \lvert \text{Hair} \rvert = 3 \times 3 = 9.
$$

In `combin`, [`CartesianProduct`][combin.product.CartesianProduct] indexes all $9$ pairs lazily without materializing a table:

```python exec="on" source="above" result="console" session="rpg1"
from combin import CartesianProduct

skins = ["light", "warm", "deep"]
hairs = ["crop", "sweep", "curls"]
appearances = CartesianProduct(skins, hairs, order="lex")
print("Appearances:", len(appearances), "| #4:", appearances[4])
print("Recovered rank:", appearances.rank(appearances[4]))
```

<div data-rpg-widget="mini-appearance"></div>

### Color Roles as Permutations

Next, suppose every outfit uses three contrasting pigments—`pine`, `ochre`, and `indigo`—assigned to three visual roles: Primary tunic, Secondary trim, and Accent crest. Unlike skin and hair, two roles should not share the same pigment, or the trim blends into the tunic. Assigning $n$ distinct items to $n$ distinct slots with no repeats is a [permutation](../sets/permutations.md) in the symmetric group $S_n$:

$$
\mathcal{H} = S_{\text{Pigments}},
\qquad
\lvert \mathcal{H} \rvert = 3! = 6.
$$

Using `order="gray"` (Steinhaus–Johnson–Trotter order) arranges the six palettes so that stepping from one rank to the next swaps two adjacent color roles (Primary $\leftrightarrow$ Secondary or Secondary $\leftrightarrow$ Accent):

```python exec="on" source="above" result="console" session="rpg1"
from combin import Permutations

pigments = ["pine", "ochre", "indigo"]
palettes = Permutations(pigments, order="gray")
print("Palettes:", len(palettes), "| Gray order:")
print(palettes[:])
```

<div data-rpg-widget="mini-palette"></div>

Appearance and color roles are purely visual choices, so we can bundle them together as one **cosmetic** product space of size $\lvert \mathcal{V} \rvert = 9 \times 6 = 54$:

```python exec="on" source="above" result="console" session="rpg1"
cosmetics = CartesianProduct(appearances, palettes, order="lex")
print("Cosmetic styles:", len(cosmetics), "| #22:", cosmetics[22])
```

### Skill Loadouts as Combinations

Now move from appearance to gameplay. In most RPGs, a character knows a small pool of class abilities and equips a fixed number of them onto an active action bar—say, a **Warrior** picks exactly $2$ stances out of $4$ (`shield_wall`, `cleave`, `taunt`, `riposte`). Equipping `cleave` + `taunt` is the same loadout as `taunt` + `cleave`, and you cannot equip the same stance twice.

Unordered selections of $k$ distinct items from a pool of $n$ form [$k$-combinations](../sets/combinations.md):

$$
\mathcal{K}_{\text{warrior}} = \binom{\text{WarriorSkills}}{2},
\qquad
\lvert \mathcal{K}_{\text{warrior}} \rvert = \binom{4}{2} = 6.
$$

[`Combinations`][combin.combinatorial.Combinations] indexes every valid loadout directly by rank:

```python exec="on" source="above" result="console" session="rpg1"
from combin import Combinations

warrior_pool = ["shield_wall", "cleave", "taunt", "riposte"]
warrior_skills = Combinations(warrior_pool, k=2, order="lex")
print("Warrior loadouts:", len(warrior_skills), "| #2:", warrior_skills[2])
print("Recovered rank:", warrior_skills.rank(["cleave", "riposte"]))
```

<div data-rpg-widget="mini-skills"></div>

### Optional Gear as Subsets

Finally, suppose a hero can carry up to four optional relics—`amulet`, `cloak`, `lantern`, and `visor`—where each relic boosts combat stats at the cost of a small speed penalty. Unlike skill loadouts, there is no fixed count $k$: a hero can wear none, one, two, three, or all four. Each relic is an independent yes/no switch, so all valid relic setups form the [power set](../sets/subsets.md):

$$
\mathcal{R} = \mathcal{P}(\text{Relics}) \cong \{0, 1\}^4,
\qquad
\lvert \mathcal{R} \rvert = 2^4 = 16.
$$

Passing `order="size"` to [`Subsets`][combin.subsets.Subsets] groups setups by how many relics are worn ($0$, then all $4$ single relics, then all $6$ pairs, and so on), returning binary indicator masks alongside a `.select(rank)` helper:

```python exec="on" source="above" result="console" session="rpg1"
from combin import Subsets

relic_names = ["amulet", "cloak", "lantern", "visor"]
relics = Subsets(relic_names, order="size")
print("Relic mask #9:", relics[9], "->", relics.select(9))
```

<div data-rpg-widget="mini-relics"></div>

## Joining Uneven Classes

If every character belonged to the same class, we could stop here and take one `CartesianProduct`. In practice, players choose a **class**—**Warrior**, **Ranger**, **Cleric**, or **Mage**—and each class brings its own skill pool *and* its own number of active skill slots:

| Class | Skill rule | Loadouts | Relics | Combat builds |
| :--- | :--- | ---: | ---: | ---: |
| Warrior | Pick $2$ of $4$ stances | $\binom{4}{2} = 6$ | $2^4 = 16$ | $96$ |
| Ranger | Pick $3$ of $5$ tactics | $\binom{5}{3} = 10$ | $2^4 = 16$ | $160$ |
| Cleric | Pick $3$ of $5$ blessings | $\binom{5}{3} = 10$ | $2^4 = 16$ | $160$ |
| Mage | Pick $4$ of $6$ spells | $\binom{6}{4} = 15$ | $2^4 = 16$ | $240$ |

Because the four classes have different sizes ($96, 160, 160, 240$), they do not form a rectangular grid and cannot live inside a single `CartesianProduct`. Instead, [`DisjointUnion`][combin.utility.DisjointUnion] stacks their rank intervals end-to-end:

$$
\mathcal{B} = \mathcal{B}_{\text{warrior}} \sqcup \mathcal{B}_{\text{ranger}} \sqcup \mathcal{B}_{\text{cleric}} \sqcup \mathcal{B}_{\text{mage}},
\qquad
\lvert \mathcal{B} \rvert = 96 + 160 + 160 + 240 = 656.
$$

Crossing the $656$ gameplay **builds** with the $54$ visual **cosmetics** produces the complete character space $\mathcal{C} = \mathcal{B} \times \mathcal{V}$:

```python exec="on" source="above" result="console" session="rpg1"
from combin import DisjointUnion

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
characters = CartesianProduct(builds, cosmetics, order="lex")
print(f"Builds: {len(builds)} | Full characters: {len(characters):,}")
```

Every character now unranks directly from a single integer, and because `builds` comes first, `char_rank // 54` recovers the gameplay build while `char_rank % 54` recovers the visual cosmetics:

```python exec="on" source="above" result="console" session="rpg1"
char_rank = 19_420
build_coord, (app, pal) = characters[char_rank]
cls_idx, local_b = build_coord.tolist()
sk, rel_mask = class_builds[cls_idx][local_b]
cls_name = class_pools[cls_idx][0]
print(f"Hero #{char_rank:,} -> {cls_name} (build #{char_rank // 54})")
print("Skills:", sk.tolist(), "| Appearance:", app.tolist())
print("Palette:", pal.tolist())
print("Recovered character rank:", characters.rank((build_coord, (app, pal))))
```

Put all five pieces together in the complete Character Forge below. The four colored bands along the slider mirror the four contiguous class intervals inside `DisjointUnion`:

<div data-rpg-widget="forge" data-initial-rank="19420"></div>

## Sampling Balanced Rosters

Suppose your game needs to populate a tavern with 24 distinct NPCs, or generate a showcase grid of adventurers spanning every class and gear tier. Drawing 24 uniform random ranks from `[0, 35424)` exposes two biases right away:

- Class skew toward Mages ($240$ builds) over Warriors ($96$ builds), producing $2.5\times$ as many Mages on average
- Relic clustering around $k = 2$ ($\frac{\binom{4}{2}}{16} = 37.5\%$), leaving the extreme tiers $k = 0$ and $k = 4$ ($6.25\%$ each) empty in small samples

Indexed families solve this cleanly through **stratified sampling**. Because the power set splits into fixed-size combination layers,

$$
\mathcal{P}(\text{Relics}) = \bigsqcup_{k=0}^{4} \binom{\text{Relics}}{k},
\qquad
1 + 4 + 6 + 4 + 1 = 16,
$$

and each class occupies its own contiguous slice of `DisjointUnion`, we can draw an exact quota of unique integer ranks from each stratum with zero rejection loops or duplicate checks:

```python exec="on" source="above" result="console" session="rpg1"
import numpy as np

rng = np.random.default_rng(7)
class_strata_ranks: list[int] = []
for c_idx, (name, _, _) in enumerate(class_pools):
    start = int(builds.offsets[c_idx]) * len(cosmetics)
    size = int(builds.sizes[c_idx]) * len(cosmetics)
    picks = start + rng.choice(size, size=6, replace=False)
    class_strata_ranks.extend(int(r) for r in picks)
    end = start + size
    print(f"{name:7s}: slice [{start:5,d}, {end:5,d}) -> 6 distinct draws")
```

Toggle any combination of stratification axes below and resample live in WebAssembly. Unchecking all three reverts to uniform sampling so you can see the clustering appear immediately; clicking any avatar loads that hero back into the Character Forge above.

```python exec="true" html="true" session="rpg1"
from docs._viz import svg_character_grid

print(
    svg_character_grid(
        class_strata_ranks,
        cols=6,
        row_labels=["Warrior", "Ranger", "Cleric", "Mage"],
        grid_id="combin-rpg-strata-mosaic",
    )
)
```

<div data-rpg-widget="strata" data-mosaic-id="combin-rpg-strata-mosaic">
<div class="combin-strat-bar">
  <div class="combin-strat-controls">
    <label class="combin-strat-check">
      <input type="checkbox" data-role="strat-class" checked>
      <span>Class (4)</span>
    </label>
    <label class="combin-strat-check">
      <input type="checkbox" data-role="strat-relics">
      <span>Relic count (k = 0..4)</span>
    </label>
    <label class="combin-strat-check">
      <input type="checkbox" data-role="strat-primary">
      <span>Primary color (3)</span>
    </label>
  </div>
  <button type="button" class="combin-strat-btn" data-role="sample-btn">Sample roster</button>
</div>
<p class="combin-strat-summary" data-role="summary" role="status">
  24 heroes · 4 strata · classes [6, 6, 6, 6]
</p>
</div>

Now that a complete hero build lives inside an indexed family, RPG 2: Encounters takes the next step: treating entire heroes as the building blocks of 1v1 matchups, 4-hero parties, and full tactical combat turns.

<script type="module" src="../javascripts/rpg/mount.js"></script>
