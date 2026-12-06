---
hide:
  - toc
---

# Character Index

A configurable object whose choices span multiple combinatorial structures forms a Cartesian product of [indexed families](../index.md#indexed-family-abstraction). In the interactive playground below, every appearance, skill pair, belt ordering, and accessory choice runs live in Rust compiled to WebAssembly (`combin-wasm`), mapping every adventurer to a single integer rank in $\{0, \dots, 25{,}919\}$ with no lookup tables.

<div style="margin: 1rem 0 1.2rem;">
  <iframe
    id="combin-character-frame"
    src="../../character-creator.html?embed=1"
    title="Interactive Character Index powered by combin-wasm"
    style="width: 100%; height: 760px; border: 1px solid rgba(148, 163, 184, 0.38); border-radius: 14px; background: #f5f7f9;"
    loading="lazy"
  ></iframe>
</div>
<script>
window.addEventListener("message", (event) => {
  if (event.data && event.data.type === "combin-character-height") {
    const frame = document.getElementById("combin-character-frame");
    if (frame && Number.isFinite(event.data.height)) {
      frame.style.height = Math.max(660, event.data.height + 6) + "px";
    }
  }
});
</script>

## Composing Four Families

Each control panel corresponds to one of the four core families in `combin`:

| Panel | Family | Space | Cardinality |
| :--- | :--- | :--- | :--- |
| Appearance | [Products](../sets/product.md) | $\mathcal{A} = \text{Skin} \times \text{Hair} \times \text{Coat}$ | $3^3 = 27$ |
| Skills | [Combinations](../sets/combinations.md) | $\mathcal{S} = \binom{\text{Skills}}{2}$ | $\binom{5}{2} = 10$ |
| Belt inventory | [Permutations](../sets/permutations.md) | $\mathcal{P} = S_{\text{Items}}$ | $3! = 6$ |
| Accessories | [Subsets](../sets/subsets.md) | $\mathcal{B} = \mathcal{P}(\text{Accessories})$ | $2^4 = 16$ |

Taking their Cartesian product yields a composite indexed family whose cardinality is the product of the factor cardinalities:

$$
\mathcal{C} = \mathcal{A} \times \mathcal{S} \times \mathcal{P} \times \mathcal{B},
\qquad
N = \lvert \mathcal{C} \rvert = 27 \cdot 10 \cdot 6 \cdot 16 = 25{,}920.
$$

Because [`CartesianProduct`][combin.product.CartesianProduct] accepts any [`IndexedFamily`][combin.utility.IndexedFamily] view without materializing its factors, composing the exact same character space in Python takes five lines:

```python exec="on" source="above" result="console" session="character"
from combin import CartesianProduct, Combinations, Permutations, Subsets

skins = ["light", "warm", "deep"]
hairs = ["crop", "sweep", "curls"]
coats = ["forest", "indigo", "clay"]
skill_names = ["moon", "leaf", "flame", "wave", "spark"]
item_names = ["key", "potion", "compass"]
accessory_names = ["glasses", "scarf", "satchel", "pin"]

appearances = CartesianProduct(skins, hairs, coats, order="lex")
skills = Combinations(skill_names, k=2, order="lex")
inventory = Permutations(item_names, order="lex")
accessories = Subsets(accessory_names, order="size")

characters = CartesianProduct(appearances, skills, inventory, accessories, order="lex")
print("Total characters:", len(characters))
```

Indexing `characters[11_945]` decomposes global rank `11,945` into the mixed-radix factor tuple `(12, 4, 2, 9)` and decodes each component in Rust, matching the default adventurer displayed in the WebAssembly playground above:

```python exec="on" source="above" result="console" session="character"
hero = characters[11_945]
app, sk, inv, acc_mask = hero
print("Appearance:", app)
print("Skills:    ", sk)
print("Inventory: ", inv)
print("Accessories:", accessories.select(accessories.rank(acc_mask)))
print("Recovered global rank:", characters.rank(hero))
```

## What the Bijection Buys You

Randomly generating a single character or sharing a bookmarkable ID does not require combinatorial ranking. Drawing each component with `rng.choice` and serializing the choices as JSON is simpler and already fast.

The real advantage of the bijection $\mathcal{C} \cong \{0, \dots, N - 1\}$ is **random access to an implicit, collision-free array**:

- Sampling $B$ distinct adventurers without replacement reduces to drawing $B$ unique integers in $[0, N)$ and unranking the entire batch in five vectorized Rust calls.
- Storing any character takes an optimal $\lceil \log_2 25{,}920 \rceil = 15$ bits, and spaces with trillions of configurations still fit in one 64-bit integer.
- Partitioning $[0, N)$ into disjoint intervals shards enumeration or search across parallel workers with zero coordination.

```python exec="on" source="above" result="console" session="character"
import numpy as np

rng = np.random.default_rng(42)
ranks = rng.choice(len(characters), size=5_000, replace=False).astype(np.uint64)
batch = characters[ranks]
print("Batch shapes:", [arr.shape for arr in batch])
print("Exact round-trip:", np.array_equal(characters.rank(batch), ranks))
```

Because every ground-set functor in `combin` accepts an `IndexedFamily` as its ground set, you can even compose higher-order spaces directly on top of `characters` without materializing any intermediate arrays. For instance, all distinct 4-adventurer parties form a combination family of size $\binom{25{,}920}{4} = 18{,}803{,}046{,}126{,}291{,}120$:

```python exec="on" source="above" result="console" session="character"
parties = Combinations(characters, k=4, order="lex")
party_rank = 1_000_000_000
party = parties[party_rank]
print(f"Total 4-adventurer parties: {len(parties):,}")
print("Party component shapes:", [arr.shape for arr in party])
print("Recovered party rank:  ", parties.rank(party))
```

## Stratified Sampling

Suppose you want a showcase gallery of 30 random adventurers that spans the full range of accessory counts rather than clustering around the modal count $k = 2$. Under uniform sampling across all $25{,}920$ adventurers, characters wearing $0$ or $4$ accessories each appear with probability $\frac{1}{16}$ (an expected $1.88$ times out of $30$ draws).

Because the power set decomposes into fixed-cardinality layers $\mathcal{P}(B) = \bigsqcup_{k=0}^{4} \binom{B}{k}$, replacing `Subsets(accessory_names)` with `Combinations(accessory_names, k)` constructs each stratum as its own rankable product space:

$$
\mathcal{C}_k = \mathcal{A} \times \mathcal{S} \times \mathcal{P} \times \binom{B}{k},
\qquad
N_k = \lvert \mathcal{C}_k \rvert = 27 \cdot 10 \cdot 6 \cdot \binom{4}{k}.
$$

Sampling 6 distinct adventurers from each stratum requires no rejection sampling, duplicate tracking, or post-filtering:

```python exec="on" source="above" result="console" session="character"
def to_global_ranks(batch_k) -> np.ndarray:
    app_b, sk_b, inv_b, acc_comb = batch_k
    masks = np.zeros((len(app_b), len(accessory_names)), dtype=np.int64)
    for row_i, chosen in enumerate(acc_comb):
        for name in chosen:
            masks[row_i, accessory_names.index(str(name))] = 1
    return np.asarray(characters.rank((app_b, sk_b, inv_b, masks)), dtype=np.uint64)


stratum_sizes: list[int] = []
acc_strat_ranks: list[int] = []
for k in range(5):
    stratum = CartesianProduct(
        appearances,
        skills,
        inventory,
        Combinations(accessory_names, k, order="lex"),
        order="lex",
    )
    stratum_sizes.append(len(stratum))
    draw = rng.choice(len(stratum), size=6, replace=False).astype(np.uint64)
    sample_k = stratum[draw]
    acc_strat_ranks.extend(int(r) for r in to_global_ranks(sample_k))
    print(f"k = {k}: N_k = {len(stratum):5,d} | sampled shape = {sample_k[3].shape}")

print("Sum of strata:", sum(stratum_sizes))
```

```python exec="true" html="true" session="character"
from docs._viz import svg_stratified_accessories

print(svg_stratified_accessories(stratum_sizes, draws_per_stratum=6))
```

### Visual Diversity Across Stratification Levels

The bar chart summarizes counts, but the effect of stratification is easiest to see directly across a fixed budget of **30 adventurers**. Stratification composes cleanly across multiple axes at once—for example, partitioning jointly by an appearance attribute (coat color, skin tone, or hair style) and accessory count $k$ defines $3 \times 5 = 15$ disjoint subspaces:

$$
\mathcal{C}_{c,\, k} =
\big(\text{Skin} \times \text{Hair} \times \{c\}\big)
\times \mathcal{S} \times \mathcal{P} \times \binom{B}{k},
\qquad c \in \{\text{forest}, \text{indigo}, \text{clay}\},\; k \in \{0, \dots, 4\}.
$$

Use the controls below the mosaic to toggle stratification axes and resample 30 distinct characters live in WebAssembly. Hover any avatar to inspect its decoded traits.

```python exec="true" html="true" session="character"
from docs._viz import svg_character_grid

print(
    svg_character_grid(
        acc_strat_ranks,
        cols=6,
        row_labels=["k=0", "k=1", "k=2", "k=3", "k=4"],
        grid_id="combin-stratified-mosaic",
    )
)
```

<div class="combin-strat-bar" id="combin-stratified-controls">
  <div class="combin-strat-controls">
    <label class="combin-strat-check">
      <input type="checkbox" id="combin-strat-acc" checked>
      <span>Accessory count (k = 0..4)</span>
    </label>
    <label class="combin-strat-select">
      <span>Appearance:</span>
      <select id="combin-strat-app" aria-label="Stratify by appearance attribute">
        <option value="none" selected>None</option>
        <option value="coat">Coat color (3)</option>
        <option value="skin">Skin tone (3)</option>
        <option value="hair">Hair style (3)</option>
      </select>
    </label>
  </div>
  <button type="button" class="combin-strat-btn" id="combin-strat-sample">Sample 30 characters</button>
</div>
<p class="combin-strat-summary" id="combin-strat-summary" role="status">
  30 characters · 5 strata · accessories k = [6, 6, 6, 6, 6]
</p>
<script type="module" src="../../javascripts/character-stratified.js"></script>

Unchecking both controls samples 30 characters uniformly (0 strata), where random runs of coat colors and sparse $k = 0$ or $k = 4$ tails appear immediately. Enabling one or both axes trades global uniformity for exact combinatorial coverage across every selected stratum with zero rejection sampling.
