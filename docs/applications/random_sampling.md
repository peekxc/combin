# Random Sampling

Suppose you are building a lottery simulator that needs to draw $B = 6$ distinct 5-number tickets from 50 balls. A naive yet intuitive solution is to sample $B$ distinct numbers uniformly in $[0, N)$, where $N = \binom{50}{5}$, and then _enumerate_ all _$5$-combinations_ (via [itertools.combinations](https://docs.python.org/3/library/itertools.html#itertools.combinations)), yielding each ticket whose index lies in the sampled set:

```python exec="on" source="above" result="console" session="sample"
from itertools import combinations
import math
import numpy as np

rng = np.random.default_rng(42)
n, k = 50, 5
total_tickets = math.comb(n, k)
sampled_ranks = np.sort(rng.choice(total_tickets, size=6, replace=False))

all_tickets = combinations(range(n), k)
winning_tickets = [
    ticket for i, ticket in enumerate(all_tickets) if i in sampled_ranks
]
print("Winning tickets:\n", np.array(winning_tickets))
```

This keeps memory small, but it still walks all $\binom{50}{5} = 2{,}118{,}760$ combinations in Python just to keep six. Because every family in `combin` provides an exact unranking bijection $\operatorname{unrank} : \{0, 1, \dots, N - 1\} \to \mathcal{C}$, we can jump straight to those same six ranks in $O(B \cdot k)$ time under `order="lex"`:

```python exec="on" source="above" result="console" session="sample"
import timeit  # markdown-exec: hide
from combin import comb_unrank

sampled_tickets = comb_unrank(sampled_ranks, k=k, n=n, order="lex")
assert np.array_equal(sampled_tickets, winning_tickets)  # markdown-exec: hide
print("Tickets via comb_unrank (exact match):\n", sampled_tickets)
```

```python exec="true" html="true" session="sample"
from docs._viz import svg_rank_sampling

print(svg_rank_sampling(n, k, sampled_ranks.astype(np.uint64), sampled_tickets))
```

To be fair, drawing $B = 6$ tickets is an illustrative toy example: for six independent combinations, calling `rng.choice(50, size=5, replace=False)` in a short loop is simpler and already fast. Where rank-space sampling genuinely pays off is when you need **large vectorized batches without replacement**, **stratified or disjoint parallel sampling with compact 64-bit IDs**, or **exact draws from constrained families** whose coordinates cannot be sampled independently.

## Vectorized Without-Replacement Batches

NumPy's `rng.choice(n, size=k, replace=False)` draws only one $k$-combination at a time—it cannot produce a `(B, k)` batch of distinct combinations in a single call. If you want $B = 25{,}000$ *distinct* 3-combinations from $n = 100$ ($\binom{100}{3} = 161{,}700$, roughly 15% of the entire space), direct sampling forces a Python rejection loop that hashes every sorted tuple into a `set`.

In rank space, drawing $B$ unique integers in $[0, N)$ and calling [`comb_unrank`][combin.combinatorial.comb_unrank] is collision-free and executes in a single Rust pass:

```python exec="on" source="tabbed-right" result="console" session="sample"
import tracemalloc  # markdown-exec: hide
from combin import comb_count  # markdown-exec: hide

n_b, k_b, B_b = 100, 3, 25_000  # markdown-exec: hide
N_b = comb_count(n_b, k_b)  # markdown-exec: hide


def profile(label: str, fn) -> None:  # markdown-exec: hide
    tracemalloc.start()  # markdown-exec: hide
    tracemalloc.reset_peak()  # markdown-exec: hide
    fn()  # markdown-exec: hide
    _, peak = tracemalloc.get_traced_memory()  # markdown-exec: hide
    tracemalloc.stop()  # markdown-exec: hide
    kb = peak / 1024  # markdown-exec: hide
    ms = min(timeit.repeat(fn, number=1, repeat=3)) * 1e3  # markdown-exec: hide
    row = f"{label:<24s} | {ms:7.2f} ms | peak mem: {kb:7.1f} KB"  # markdown-exec: hide
    print(row)  # markdown-exec: hide


def sample_rejection() -> np.ndarray:
    seen: set[tuple[int, int, int]] = set()
    while len(seen) < B_b:
        draw = rng.choice(n_b, size=k_b, replace=False)
        draw.sort()
        seen.add((int(draw[0]), int(draw[1]), int(draw[2])))
    return np.array(list(seen), dtype=np.int64)


def sample_unrank() -> np.ndarray:
    ranks = rng.choice(N_b, size=B_b, replace=False).astype(np.uint64)
    return comb_unrank(ranks, k=k_b, order="colex")


hdr = f"Drawing {B_b:,} unique triples from C({n_b}, {k_b}) = {N_b:,}:\n"  # markdown-exec: hide
print(hdr)  # markdown-exec: hide
profile("Python rejection + set", sample_rejection)
profile("Vectorized comb_unrank", sample_unrank)
```

## Monte Carlo Permutation Test

In a two-sample [permutation test](https://en.wikipedia.org/wiki/Permutation_test), we compare an observed difference in group means against the null distribution obtained by permuting the pooled labels. For $n = 12$ observations, there are $12! = 479{,}001{,}600$ permutations—far too many to enumerate exhaustively, so we draw $B = 2{,}000$ distinct ranks and decode the entire `(2000, 12)` permutation matrix in one [`perm_unrank`][combin.permutations.perm_unrank] call:

```python exec="on" source="above" result="console" session="sample"
from combin import perm_count, perm_unrank

control = np.array([4.8, 5.1, 4.9, 5.3, 4.7, 5.0])
treatment = np.array([5.6, 5.9, 5.4, 6.1, 5.7, 5.8])
pooled = np.concatenate([control, treatment])
n_c, n_total = len(control), len(pooled)
obs_diff = float(treatment.mean() - control.mean())

# Sample 2,000 random permutations out of 12! = 479,001,600
B = 2_000
perm_ranks = rng.integers(0, perm_count(n_total), size=B, dtype=np.uint64)
shuffled = pooled[perm_unrank(perm_ranks, n=n_total, order="lex")]

null_diffs = shuffled[:, n_c:].mean(axis=1) - shuffled[:, :n_c].mean(axis=1)
p_value = float(np.mean(np.abs(null_diffs) >= abs(obs_diff)))
print(f"Observed diff: {obs_diff:.3f}, Monte Carlo p-value (B={B}): {p_value:.4f}")
```

## Stratified Hyperparameter Search

On a multi-axis hyperparameter grid, sampling each axis independently works for a single trial—but rank-space indexing gives you **stratified coverage**, **zero-coordination parallel sharding**, and a **single 64-bit integer ID** per experiment. Splitting the rank range $[0, N)$ into $W$ disjoint intervals lets each worker sample its own stratum without duplicates or shared state, and logging only the rank `r` reproduces the exact configuration later via [`product_unrank`][combin.product.product_unrank]:

```python exec="on" source="above" result="console" session="sample"
from combin import product_count, product_unrank, subset_count, subset_unrank

space = {
    "lr": np.geomspace(1e-4, 1e-1, 100),
    "depth": [2, 4, 6, 8, 12, 16],
    "batch": [16, 32, 64, 128, 256],
    "opt": ["sgd", "adam", "adamw"],
    "drop": np.linspace(0.0, 0.5, 20),
}
dims = [len(v) for v in space.values()]
total_cfgs = product_count(dims)

# Partition [0, 180,000) into 4 disjoint strata and draw 1 config per stratum
strata = np.linspace(0, total_cfgs, 5, dtype=np.uint64)
cfg_ranks = np.array(
    [rng.integers(int(lo), int(hi)) for lo, hi in zip(strata[:-1], strata[1:])],
    dtype=np.uint64,
)
coords = product_unrank(cfg_ranks, dims=dims)
print(f"Total grid size: {total_cfgs:,} configurations (4 disjoint strata)")
for worker, (r, idx) in enumerate(zip(cfg_ranks, coords)):
    cfg = {k: vals[i] for (k, vals), i in zip(space.items(), idx)}
    print(
        f"  worker {worker} (rank {r:>6,d}): lr={cfg['lr']:.4f}, "
        f"depth={cfg['depth']:2d}, batch={cfg['batch']:3d}, "
        f"opt={cfg['opt']:5s}, drop={cfg['drop']:.2f}"
    )

# The same pattern draws random feature masks from a power set
mask_ranks = rng.integers(0, subset_count(10), size=4, dtype=np.uint64)
print("\n4 random 10-feature masks:\n", subset_unrank(mask_ranks, n=10, order="gray"))
```

!!! tip "Constrained families without independent-coordinate samplers"
    Unlike combinations or products, families with global structural invariants—such as restricted integer [Partitions](../sets/partitions.md), [Balanced Sequences](../sets/balseq.md), or labeled [Trees](../specializations/trees.md)—cannot be sampled coordinate-by-coordinate, and naive rejection sampling fails exponentially often. The exact same two-line pattern (`rng.integers(0, *_count(...))` followed by `*_unrank(...)`) produces exact, rejection-free uniform samples for every family in `combin`.

For deterministic full-period shuffling of all $N$ ranks without storing a permutation table (using Hull–Dobell linear congruential cycles or invertible integer bit-mixers), see the companion `combin-hash` crate.
