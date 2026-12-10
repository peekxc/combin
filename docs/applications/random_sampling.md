# Random Sampling

--8<-- "docs/_includes/attribution.html"

Scientific simulations, randomized algorithms, and experimental sweeps frequently require drawing $B$ uniform samples from a large discrete space $\mathcal{C}$ without materializing all $N = \lvert \mathcal{C} \rvert$ elements. Enumerating the entire space first costs $O(N)$ time and memory, whereas custom Python loops struggle with duplicates under without-replacement sampling and break down for families that NumPy cannot sample directly.

Because every indexed family in `combin` defines an exact [unranking](../glossary.md#unranking) bijection $\operatorname{unrank} : \{0, \dots, N - 1\} \to \mathcal{C}$, uniform sampling reduces to drawing integers in the [rank](../glossary.md#rank) interval $[0, N)$ and decoding only the sampled rows:

$$
r_0, \dots, r_{B-1} \sim \operatorname{Unif}\{0, \dots, N - 1\}
\;\longmapsto\;
x_i = \operatorname{unrank}(r_i) \in \mathcal{C}.
$$

Consider minimal-subset sampling in [RANSAC](https://en.wikipedia.org/wiki/Random_sample_consensus). Fitting a 2D conic or a five-point relative camera pose repeatedly estimates a candidate model from $k = 5$ distinct correspondences chosen out of $n$ candidate measurements. For $n = 50$ keypoints, the space of $5$-[combinations](../sets/combinations.md) has cardinality $N = \binom{50}{5} = 2{,}118{,}760$. To draw $B = 6$ distinct subsets without walking or allocating all $\binom{n}{k} = O(n^k / k!)$ tuples, we query [`comb_count`][combin.combinatorial.comb_count] and draw $B$ unique integers in $[0, N)$:

```python exec="on" source="above" result="console" session="sample"
import numpy as np
from combin import comb_count, comb_unrank

rng = np.random.default_rng(42)
n, k = 50, 5
N = comb_count(n, k)
sampled_ranks = np.sort(rng.choice(N, size=6, replace=False)).astype(np.uint64)
print(f"N = C({n}, {k}) = {N:,} | sampled ranks:\n{sampled_ranks}")
```

Passing those six integer ranks to [`comb_unrank`][combin.combinatorial.comb_unrank] decodes only the requested rows in $O(B \cdot k)$ time and memory:

```python exec="on" source="above" result="console" session="sample"
minimal_subsets = comb_unrank(sampled_ranks, k=k, n=n, order="lex")
print("Decoded minimal subsets:\n", minimal_subsets)
```

```python exec="true" html="true" session="sample"
from docs._viz import svg_rank_sampling

print(svg_rank_sampling(n, k, sampled_ranks, minimal_subsets))
```

Drawing $B = 6$ subsets is intentionally small so every row remains legible in the diagram above; for six draws alone, calling `rng.choice(50, size=5, replace=False)` in a short loop is already simple and fast. Rank-space sampling pays off once you need large vectorized batches without replacement, Monte Carlo null distributions over permutations, stratified parallel sweeps with compact 64-bit experiment IDs, or exact draws from constrained families that NumPy does not sample natively.

## Without-Replacement Batches

Many statistical and scientific workflows—such as subsampling estimators, incomplete U-statistics, and randomized model selection—need a large `(B, k)` batch of *distinct* $k$-subsets drawn without replacement from $n$ items. Because NumPy's `rng.choice(n, size=k, replace=False)` produces only one $k$-subset per call, the natural way to collect $B$ unique combinations in Python is a [rejection sampling](https://en.wikipedia.org/wiki/Rejection_sampling) loop that sorts each draw, stores it in a `set`, and retries whenever a duplicate appears:

```python exec="on" source="above" result="console" session="sample"
def sample_rejection(n: int, k: int, B: int) -> np.ndarray:
    seen: set[tuple[int, ...]] = set()
    while len(seen) < B:
        draw = rng.choice(n, size=k, replace=False)
        draw.sort()
        seen.add(tuple(draw.tolist()))
    return np.array(list(seen), dtype=np.int64)


print("3 distinct triples from n=10:\n", sample_rejection(10, 3, 3))
```

For small batches this loop is simple and readable, though it still pays Python loop overhead on every draw and builds a hash table of boxed tuples. As $B$ grows relative to $N = \binom{n}{k}$, duplicate draws also become increasingly frequent—by the [birthday problem](https://en.wikipedia.org/wiki/Birthday_problem), collisions begin appearing once $B \approx \sqrt{N}$—so each new unique tuple requires extra rejected draws and makes the loop noticeably slower as $B / N$ climbs.

In rank space, calling `rng.choice(N, size=B, replace=False)` delegates without-replacement integer selection to NumPy's C implementation with zero collisions, and `comb_unrank` decodes the entire `(B, k)` array in one Rust pass. Drawing $B = 25{,}000$ distinct triples ($k = 3$) from $n = 100$ items ($N = \binom{100}{3} = 161{,}700$, roughly $15\%$ of the universe) illustrates the difference in both runtime and peak Python memory:

```python exec="on" source="tabbed-right" result="console" session="sample"
import timeit  # markdown-exec: hide
import tracemalloc  # markdown-exec: hide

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
    mem = f"peak mem: {kb:7.1f} KB"  # markdown-exec: hide
    print(f"{label:<24s} | {ms:7.2f} ms | {mem}")  # markdown-exec: hide


def sample_unrank(n: int, k: int, B: int) -> np.ndarray:
    ranks = rng.choice(comb_count(n, k), size=B, replace=False)
    return comb_unrank(ranks.astype(np.uint64), k=k, order="colex")


hdr = (  # markdown-exec: hide
    f"Drawing {B_b:,} unique triples from "  # markdown-exec: hide
    f"C({n_b}, {k_b}) = {N_b:,}:\n"  # markdown-exec: hide
)  # markdown-exec: hide
print(hdr)  # markdown-exec: hide
profile("Python rejection + set", lambda: sample_rejection(n_b, k_b, B_b))
profile("Vectorized comb_unrank", lambda: sample_unrank(n_b, k_b, B_b))
```

## Permutation Tests

In non-parametric statistics, a [permutation test](https://en.wikipedia.org/wiki/Permutation_test) evaluates whether an observed difference between experimental groups could arise by chance under the null hypothesis of exchangeable labels, without assuming Gaussian errors or large-sample asymptotics. Pooling $n$ observations generates $n!$ label [permutations](../sets/permutations.md) in the symmetric group $S_n$. Exact enumeration becomes impractical once $n \ge 12$ ($12! = 479{,}001{,}600$), so practitioners compute a [Monte Carlo](https://en.wikipedia.org/wiki/Monte_Carlo_method) $p$-value[^1] from $B$ independent uniform permutations $p^{(b)} \sim \operatorname{Unif}(S_n)$:

$$
\hat{p}
= \frac{1 + \sum_{b=0}^{B-1} \mathbf{1}\bigl(\lvert T(p^{(b)}) \rvert \ge \lvert T_{\text{obs}} \rvert\bigr)}{B + 1}.
$$

We first pool a 12-observation two-sample experiment and record the observed difference in means:

```python exec="on" source="above" result="console" session="sample"
from combin import perm_count, perm_unrank

control = np.array([4.8, 5.1, 4.9, 5.3, 4.7, 5.0])
treatment = np.array([5.6, 5.9, 5.4, 6.1, 5.7, 5.8])
pooled = np.concatenate([control, treatment])
n_c, n_total = len(control), len(pooled)
obs_diff = float(treatment.mean() - control.mean())
print(f"n = {n_total} observations | observed diff = {obs_diff:.3f}")
```

Instead of calling `rng.permutation` inside a Python loop $B$ times, drawing $B = 2{,}000$ independent ranks in $[0, n!)$ via [`perm_count`][combin.permutations.perm_count] and decoding the entire `(2000, 12)` index matrix in one [`perm_unrank`][combin.permutations.perm_unrank] call lets NumPy compute all $B$ null statistics in a single vectorized pass:

```python exec="on" source="above" result="console" session="sample"
B = 2_000
perm_ranks = rng.integers(0, perm_count(n_total), size=B, dtype=np.uint64)
shuffled = pooled[perm_unrank(perm_ranks, n=n_total, order="lex")]
null_diffs = shuffled[:, n_c:].mean(axis=1) - shuffled[:, :n_c].mean(axis=1)
p_value = (1 + int(np.sum(np.abs(null_diffs) >= abs(obs_diff)))) / (B + 1)
print(f"Monte Carlo p-value (B={B:,}): {p_value:.4f}")
```

For a strictly two-group mean comparison, choosing which $n_0$ observations fall in the control group also reduces to $\binom{n}{n_0}$ combinations; full $S_n$ permutation unranking generalizes directly to multi-group designs, paired blocks, and rank-correlation statistics where element order matters.

## Stratified Hyperparameter Search

[Hyperparameter optimization](https://en.wikipedia.org/wiki/Hyperparameter_optimization) explores a discrete multi-axis configuration space formed by the [Cartesian product](../sets/product.md) $[0, n_0) \times \dots \times [0, n_{k-1})$ of size $N = \prod_{j=0}^{k-1} n_j$. Exhaustive grid search scales exponentially in the number of axes $k$, whereas pure random search[^2] can leave gaps in one region of the space or evaluate duplicate settings across independent parallel workers unless a central coordinator tracks every trial. Applying [stratified sampling](https://en.wikipedia.org/wiki/Stratified_sampling) in rank space partitions $[0, N)$ into $W$ disjoint strata:

$$
I_w = \bigl[s_w,\, s_{w+1}\bigr),
\qquad s_w = \Big\lfloor \frac{w N}{W} \Big\rfloor,
\qquad w \in \{0, \dots, W - 1\}.
$$

Indexing the search grid by rank yields three practical advantages in distributed sweeps:

- Guaranteed coverage across outer-axis blocks of the product space
- Zero-coordination parallel sharding where worker $w$ samples strictly inside $I_w$ without shared state or duplicate trials
- Compact 64-bit integer experiment IDs that reproduce the exact configuration later via [`product_unrank`][combin.product.product_unrank]

Define a 5-axis neural network search grid and compute its exact cardinality with [`product_count`][combin.product.product_count]:

```python exec="on" source="above" result="console" session="sample"
from combin import product_count, product_unrank

space = {
    "lr": np.geomspace(1e-4, 1e-1, 100),
    "depth": [2, 4, 6, 8, 12, 16],
    "batch": [16, 32, 64, 128, 256],
    "opt": ["sgd", "adam", "adamw"],
    "drop": np.linspace(0.0, 0.5, 20),
}
dims = [len(v) for v in space.values()]
total_cfgs = product_count(dims)
print(f"dims = {dims} | total configurations N = {total_cfgs:,}")
```

Partitioning $[0, 180{,}000)$ into $W = 4$ disjoint strata and drawing one rank per worker decodes all four configurations in a single `product_unrank` call:

```python exec="on" source="above" result="console" session="sample"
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
```

In feature selection and ablation studies, the same two-line pattern draws binary feature masks from the [power set](../sets/subsets.md) $\{0, 1\}^n$ via [`subset_count`][combin.subsets.subset_count] and [`subset_unrank`][combin.subsets.subset_unrank]:

```python exec="on" source="above" result="console" session="sample"
from combin import subset_count, subset_unrank

mask_ranks = rng.integers(0, subset_count(10), size=4, dtype=np.uint64)
masks = subset_unrank(mask_ranks, n=10, order="gray")
print("4 random 10-feature masks:\n", masks)
```

## Constrained Families

In the examples above, NumPy already ships built-in samplers for single combinations (`rng.choice`), permutations (`rng.permutation`), and grid coordinates (`rng.integers`), so rank-space unranking primarily buys vectorization, zero-duplicate batching, and stratification. By contrast, NumPy has no built-in uniform sampler for objects governed by global structural constraints—such as [integer partitions](https://en.wikipedia.org/wiki/Integer_partition) (positive parts summing to $n$ in non-decreasing order), [balanced bracket sequences](https://en.wikipedia.org/wiki/Dyck_language) (running prefix sums never negative), or labeled trees (connected acyclic graphs on $n$ vertices).

Without an unranking bijection, sampling uniformly from these spaces requires either writing a specialized dynamic-programming sampler from scratch or generating unconstrained random arrays and discarding invalid ones. Rejection quickly becomes infeasible: only $132$ of the $4{,}096$ binary strings of length $12$ ($3.2\%$) are balanced, and only $16{,}807$ of the $2{,}097{,}152$ simple graphs on $7$ vertices ($0.8\%$) are trees, with both fractions vanishing rapidly as $n$ increases. Because every family in `combin` implements the same `*_count` and `*_unrank` interface, exact rejection-free uniform sampling takes the exact same two lines across [Partitions](../sets/partitions.md), [Balanced Sequences](../sets/balseq.md), and [Trees](../specializations/trees.md):

=== "Partitions"

    Draw $5$ uniform restricted partitions of $n = 20$ into $k = 5$ positive parts via [`npart_count`][combin.partition.npart_count] and [`npart_unrank`][combin.partition.npart_unrank]:

    ```python exec="on" source="above" result="console" session="sample"
    from combin import npart_count, npart_unrank

    n_p = npart_count(20, 5)
    p_ranks = rng.integers(0, n_p, size=5, dtype=np.uint64)
    print(f"5 of P(20, 5) = {n_p} partitions:\n", npart_unrank(p_ranks, 20, 5))
    ```

=== "Balanced Sequences"

    Draw $5$ uniform balanced binary sequences of order $n = 6$ (length $12$) via [`bal_seq_count`][combin.balseq.bal_seq_count] and [`bal_seq_unrank`][combin.balseq.bal_seq_unrank]:

    ```python exec="on" source="above" result="console" session="sample"
    from combin import bal_seq_count, bal_seq_unrank

    n_d = bal_seq_count(6)
    d_ranks = rng.integers(0, n_d, size=5, dtype=np.uint64)
    print(f"5 of C_6 = {n_d} Dyck words:\n", bal_seq_unrank(d_ranks, n=6))
    ```

=== "Labeled Trees"

    Draw $3$ uniform labeled trees on $n = 7$ vertices via [`pruefer_count`][combin.tree.pruefer_count], [`pruefer_unrank`][combin.tree.pruefer_unrank], and [`pruefer_to_tree`][combin.tree.pruefer_to_tree]:

    ```python exec="on" source="above" result="console" session="sample"
    from combin import pruefer_count, pruefer_to_tree, pruefer_unrank

    n_t = pruefer_count(7)
    t_ranks = rng.integers(0, n_t, size=3, dtype=np.uint64)
    seqs = pruefer_unrank(t_ranks, n=7)
    print(f"3 of 7^5 = {n_t:,} Prüfer codes:\n", seqs)
    print("First tree edge list:\n", pruefer_to_tree(seqs[0]))
    ```

??? note "Scaling beyond 64-bit ranks"
    When a composite search space exceeds $2^{64}$ states, factor it into independent subspaces and sample a tuple of 64-bit ranks, or draw outer strata using Python's arbitrary-precision `int` while keeping inner vectorized decoding in 64-bit Rust.

[^1]: Adding $1$ to numerator and denominator yields the exact finite-sample Monte Carlo $p$-value of B. Phipson and G. K. Smyth, "Permutation P-values Should Never Be Zero: Calculating Exact P-values When Permutations Are Randomly Drawn," *Statistical Applications in Genetics and Molecular Biology*, 9(1), 2010.
[^2]: J. Bergstra and Y. Bengio, "Random Search for Hyper-Parameter Optimization," *Journal of Machine Learning Research*, 13, 281–305, 2012.
