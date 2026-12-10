# Vectorizing Nested Loops

--8<-- "docs/_includes/attribution.html"

Even seasoned NumPy developers who routinely replace loops with array expressions tend to fall back to Python `for` loops once calculations become sufficiently _nested_. NumPy's [broadcasting rules](https://numpy.org/doc/stable/user/basics.broadcasting.html) handle pairwise expressions easily, yet broadcasting across $k$-dimensional tensors grows rapidly in memory and becomes hard to reason about for $k \ge 3$.

This guide shows how to flatten nested $k$-tuple loops into vectorized 1D array expressions, stream them in cache-sized chunks with bounded memory, and deduplicate overlapping local neighborhoods in rank space.

## From Pairs to Triples

Suppose you have $n$ points $X = \{x_0, \dots, x_{n-1}\} \subset \mathbb{R}^2$ and want to evaluate a symmetric interaction $f$ over every distinct $k$-element subset. Symmetry means the result is invariant to any permutation $\pi \in S_k$ of its arguments:

$$
f(x_{i_0}, \dots, x_{i_{k-1}}) = f(x_{i_{\pi(0)}}, \dots, x_{i_{\pi(k-1)}}),
$$

so each unordered subset $\{i_0, \dots, i_{k-1}\}$ with $0 \le i_0 < \dots < i_{k-1} < n$ only needs to be evaluated once. Classic examples are pairwise Euclidean distance $d(x_i, x_j)$ when $k = 2$ and triangle area $\operatorname{Area}(x_i, x_j, x_\ell)$ when $k = 3$.

For $k = 2$, the most direct approach is a double Python `for` loop over all $n^2$ pairs—which evaluates every distance twice and includes the zero diagonal `i == j`—or `itertools.combinations(range(n), 2)`, which skips duplicates but still runs one Python iteration per pair.

To eliminate Python loop overhead, NumPy users turn to broadcasting. Inserting a length-1 axis with `None` reshapes an `(n, 2)` point array into `(n, 1, 2)` and `(1, n, 2)` so subtracting them expands into the `(n, n, 2)` tensor of all $n^2$ pairwise differences in a single C loop:

```python exec="on" source="above" result="console" session="loops"
import numpy as np

X_small = np.random.default_rng(0).normal(size=(5, 2))
diff = X_small[:, None, :] - X_small[None, :, :]
D = np.linalg.norm(diff, axis=-1)
print(f"diff shape: {diff.shape}, distance matrix:\n{np.round(D, 2)}")
```

Broadcasting runs at C speed, though it still computes all $n^2$ ordered pairs instead of the $\binom{n}{2}$ unique ones. For $k = 2$, NumPy's `np.triu_indices(n, k=1)` generates the upper-triangular index pairs directly, avoiding the $2\times$ symmetry overhead:

```python exec="on" source="tabbed-right" result="console" session="loops"
from itertools import combinations
import timeit
import tracemalloc

rng = np.random.default_rng(42)
X = rng.normal(size=(500, 2))


def profile(label: str, fn, repeat: int = 3) -> None:
    tracemalloc.start()
    tracemalloc.reset_peak()
    fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    ms = min(timeit.repeat(fn, number=1, repeat=repeat)) * 1e3
    print(f"{label:<28s} | {ms:6.2f} ms | peak mem: {peak / 1024:9.1f} KB")


def pairs_nested_loop():
    n = len(X)
    return [float(np.linalg.norm(X[i] - X[j])) for i in range(n) for j in range(n)]


def pairs_itertools():
    return [
        float(np.linalg.norm(X[i] - X[j])) for i, j in combinations(range(len(X)), 2)
    ]


def pairs_broadcast():
    return np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)


def pairs_triu():
    i, j = np.triu_indices(len(X), k=1)
    return np.linalg.norm(X[i] - X[j], axis=1)


profile("Double for loop (n^2)", pairs_nested_loop)
profile("itertools.combinations (k=2)", pairs_itertools)
profile("3D broadcasting (n^2)", pairs_broadcast)
profile("np.triu_indices (C(n, 2))", pairs_triu)
```

For pairs ($k = 2$), `np.triu_indices(n, k=1)`—and SciPy's `pdist`—already solve the problem[^1].

The real bottleneck appears for arbitrary $k \ge 3$. Evaluating a symmetric $k$-way function over $n$ points via broadcasting allocates an $n^k$ grid instead of $\binom{n}{k}$ unique subsets—at least $k!$ times as much work and memory ($6\times$ for triples, $24\times$ for quadruples)—and NumPy provides no `triu_indices` for $k \ge 3$.

## Vectorizing Triangle Areas

Consider evaluating the area of every triangle formed by three distinct points $(p_i, p_j, p_k)$ in a 2D point cloud `X` with coordinate columns `x, y = X.T`. The area of the triangle spanned by $(p_i, p_j, p_k)$ is half the magnitude of its 2D determinant:

$$
\operatorname{Area}(p_i, p_j, p_k)
= \frac{1}{2} \big\lvert (x_j - x_i)(y_k - y_i) - (y_j - y_i)(x_k - x_i) \big\rvert.
$$

To express this formula with NumPy broadcasting, we insert two length-1 axes into each 1D coordinate array so `xi`, `xj`, and `xk` take shapes `(n, 1, 1)`, `(1, n, 1)`, and `(1, 1, n)` respectively (and likewise for `y`). NumPy aligns the three orthogonal axes into a full `(n, n, n)` cube, computing all $n^3$ ordered triples simultaneously—each distinct triangle $3! = 6$ times, alongside degenerate entries whenever two indices coincide.

Alternatively, given any `(M, 3)` index array `idx`, evaluating all $M$ triangle areas is a single flat 1D vectorized function:

```python exec="on" source="above" result="console" session="loops"
from combin import combs


def triangle_areas(x: np.ndarray, y: np.ndarray, idx: np.ndarray) -> np.ndarray:
    i, j, k = idx.T
    return 0.5 * np.abs((x[j] - x[i]) * (y[k] - y[i]) - (y[j] - y[i]) * (x[k] - x[i]))


x, y = np.ascontiguousarray(X.T)
sample_areas = triangle_areas(x, y, combs(6, 3))
print(f"C(6, 3) = {len(sample_areas)} triangle areas, max = {sample_areas.max():.3f}")
```

At $n = 500$, there are $\binom{500}{3} = 20{,}708{,}500$ distinct triangles versus $500^3 = 125{,}000{,}000$ entries in the `(500, 500, 500)` broadcast cube. Calling [`combs`][combin.combinatorial.combs] with Fortran layout (`layout="F"`, so columns `i, j, k` are contiguous 1D views) eliminates the $6\times$ redundant evaluations—yet peak NumPy working memory still exceeds $600\text{ MB}$ on top of the $497\text{ MB}$ `(20.7M, 3)` index array:

```python exec="on" source="tabbed-right" result="console" session="loops"
def max_area_broadcast() -> float:
    xi, xj, xk = x[:, None, None], x[None, :, None], x[None, None, :]
    yi, yj, yk = y[:, None, None], y[None, :, None], y[None, None, :]
    areas = 0.5 * np.abs((xj - xi) * (yk - yi) - (yj - yi) * (xk - xi))
    return float(areas.max())


def max_area_materialized() -> float:
    idx = combs(len(X), 3, layout="F")
    return float(triangle_areas(x, y, idx).max())


profile("3D broadcasting (500^3)", max_area_broadcast)
profile("Materialized combs(500, 3)", max_area_materialized)
```

Materializing `combs(500, 3)` trims runtime and cuts traced NumPy memory by roughly $3\times$ compared to 3D broadcasting, making it the fastest choice whenever the index matrix fits comfortably in RAM. Both approaches still scale as $O(n^3)$ memory, however, hitting a hard wall once $n$ reaches $1{,}000$ (where $10^9$ `float64` broadcast entries require $16\text{ GB}$ and even `combs(1000, 3)` needs $4\text{ GB}$ for the index matrix alone).

## Streaming in Cache-Sized Batches

Materializing every combination at once creates two distinct memory problems. First, the memory footprint grows as $O\bigl(k\binom{n}{k}\bigr)$, exhausting RAM quickly as $n$ or $k$ increases. Second, even when the arrays fit in RAM, temporary vectors of $20.7\text{M}$ `float64` values (`166 MB` each) blow past CPU L2/L3 cache (typically a few megabytes per core), forcing every arithmetic step—subtraction, multiplication, `abs`, and comparison—to stream hundreds of megabytes back and forth across main memory.

A natural Pythonic way to cap memory is to wrap `itertools.combinations` in [`itertools.batched`](https://docs.python.org/3/library/itertools.html#itertools.batched) (Python 3.12+) and convert each chunk of tuples into a NumPy array before calling `triangle_areas`. While this keeps memory bounded to a few megabytes, it still pays Python interpreter overhead on every triple—allocating and garbage-collecting $20.7\text{M}$ boxed Python `tuple` objects (`~7 MB` of object overhead per `65,536`-tuple chunk) and copying them into NumPy on every iteration.

Wrapping the index space in [`Combinations`][combin.combinatorial.Combinations] and iterating over `.batched()` avoids Python tuple boxing altogether. Each `65,536`-row chunk is generated directly as a contiguous `int64` NumPy array (`1.5 MB`), keeping every `float64` temporary (`512 KB`) inside L2/L3 cache while bounding peak memory to a fixed constant $O(B \cdot k)$ regardless of whether $n = 500$ or $n = 2{,}000$. Collecting every triangle in `X` whose area exceeds a threshold (say `12.0`) also lets us record only the 1D `uint64` ranks `offset + hits` ($3\times$ smaller than storing triples, or $k\times$ smaller in general) and bulk-decode the survivors once afterward via [`comb_unrank`][combin.combinatorial.comb_unrank]:

```python exec="on" source="tabbed-right" result="console" session="loops"
from itertools import batched
from combin import Combinations, comb_unrank


def large_triangles_itertools(threshold: float = 12.0) -> np.ndarray:
    kept: list[np.ndarray] = []
    for chunk in batched(combinations(range(len(X)), 3), 65_536):
        batch = np.asarray(chunk, dtype=np.int64)
        hits = np.flatnonzero(triangle_areas(x, y, batch) > threshold)
        if hits.size:
            kept.append(batch[hits])
    return np.vstack(kept)


def large_triangles_batched(threshold: float = 12.0) -> np.ndarray:
    view = Combinations(len(X), k=3, batch_size=65_536, order="colex")
    kept_chunks: list[np.ndarray] = []
    offset = 0
    for batch in view.batched():
        hits = np.flatnonzero(triangle_areas(x, y, batch) > threshold)
        if hits.size:
            kept_chunks.append(offset + hits.astype(np.uint64))
        offset += len(batch)
    kept_ranks = np.concatenate(kept_chunks)
    return comb_unrank(kept_ranks, k=3, order="colex")


large_tris = large_triangles_batched(12.0)
_it_tris = large_triangles_itertools(12.0)  # markdown-exec: hide
_s1 = {tuple(r) for r in large_tris.tolist()}  # markdown-exec: hide
_s2 = {tuple(r) for r in _it_tris.tolist()}  # markdown-exec: hide
assert _s1 == _s2  # markdown-exec: hide
print(f"Kept {len(large_tris)} triangles with area > 12.0; first 3:\n{large_tris[:3]}")
profile("itertools.batched (500, 3)", large_triangles_itertools, repeat=1)
profile("Combinations.batched (500,3)", large_triangles_batched, repeat=1)
```

Compared against `itertools.batched`, `Combinations.batched()` runs roughly $2\times$ faster and cuts peak memory by $3\times$ (`~3.6 MB` vs. `~10.8 MB`) by eliminating boxed Python tuples—over $500\times$ less memory than 3D broadcasting. Because each chunk decodes its rank slice on demand via `comb_unrank`, streaming trades extra CPU work relative to materialized `combs` for constant $O(B \cdot k)$ memory, letting the exact same loop scan $n = 1{,}000$ ($\binom{1000}{3} \approx 166.2\text{M}$ triangles) where broadcasting and materialization both run out of RAM[^2].

## Local Neighborhood Deduplication

In spatial computing and computational geometry, you rarely want all $\binom{n}{3}$ global triangles across a large cloud. Instead, you query a `scipy.spatial.KDTree` for each point's $m$ nearest neighbors and evaluate local triangles inside every neighborhood.

Because `KDTree(P).query(P, k=m)` returns a rectangular `(n, m)` neighbor table, indexing it with `combs(m, 3)` produces all $n \binom{m}{3}$ local candidate triangles in one vectorized expression with zero Python loops. Adjacent neighborhoods overlap heavily, however, so the same triangle appears several times in different vertex orders.

Ranking every candidate triple with [`comb_rank`][combin.combinatorial.comb_rank] canonicalizes vertex order inside Rust and packs each 3-tuple into one 64-bit integer, reducing deduplication to a single 1D `np.unique` pass:

```python exec="on" source="above" result="console" session="loops"
from scipy.spatial import KDTree
from combin import comb_rank

rng_ring = np.random.default_rng(7)
n_ring = 36
theta = np.linspace(0.0, 2.0 * np.pi, n_ring, endpoint=False)
radii = np.where(np.arange(n_ring) % 2 == 0, 1.0, 1.55) + rng_ring.normal(
    0.0, 0.08, size=n_ring
)
P = np.column_stack([radii * np.cos(theta), radii * np.sin(theta)])

_, nbrs = KDTree(P).query(P, k=5)
raw_tris = nbrs[:, combs(5, 3)].reshape(-1, 3)
unique_ranks = np.unique(comb_rank(raw_tris, order="colex"))
unique_tris = comb_unrank(unique_ranks, k=3, order="colex")
ring_areas = triangle_areas(P[:, 0], P[:, 1], unique_tris)
print(
    f"k=5 local triples: {len(raw_tris)} raw -> {len(unique_tris)} unique "
    f"(max area = {ring_areas.max():.4f})"
)
```

Plotting the deduplicated local mesh beside the rank-space reduction illustrates both the geometric structure and the redundant triples eliminated:

```python exec="true" html="true" session="loops"
from docs._viz import svg_triangle_areas

print(svg_triangle_areas(P, unique_tris, ring_areas, raw_count=len(raw_tris), k_nn=5))
```

On a larger cloud ($n = 1{,}500$ points, $m = 10$ nearest neighbors → $180{,}000$ raw local triples), comparing rank-space deduplication against a Python `set` of sorted tuples and NumPy's 2D `np.unique(..., axis=0)` shows both the speed and memory advantage of reducing 2D tuple keys to 1D `uint64` ranks:

```python exec="on" source="tabbed-right" result="console" session="loops"
P_big = rng.normal(size=(1_500, 2))
px, py = np.ascontiguousarray(P_big.T)
_, nbrs_big = KDTree(P_big).query(P_big, k=10)
raw_big = nbrs_big[:, combs(10, 3)].reshape(-1, 3)


def dedup_python_set() -> np.ndarray:
    uniq = {tuple(sorted(row)) for row in raw_big.tolist()}
    tris = np.array(list(uniq), dtype=np.int64)
    return triangle_areas(px, py, tris)


def dedup_numpy_2d() -> np.ndarray:
    tris = np.unique(np.sort(raw_big, axis=1), axis=0)
    return triangle_areas(px, py, tris)


def dedup_combin_rank() -> np.ndarray:
    ranks = np.unique(comb_rank(raw_big, order="colex"))
    tris = comb_unrank(ranks, k=3, order="colex")
    return triangle_areas(px, py, tris)


_a2d = np.sort(dedup_numpy_2d())  # markdown-exec: hide
_ark = np.sort(dedup_combin_rank())  # markdown-exec: hide
assert np.allclose(_a2d, _ark)  # markdown-exec: hide
_hdr = f"Deduplicating {len(raw_big):,} raw local triples (n=1,500, k=10):\n"  # markdown-exec: hide
print(_hdr)  # markdown-exec: hide
profile("Python set of sorted tuples", dedup_python_set)
profile("NumPy np.unique(..., axis=0)", dedup_numpy_2d)
profile("combin comb_rank + 1D unique", dedup_combin_rank)
```

## Beyond Combinations

Other nested loop bounds map directly to sibling families in `combin`:

| Loop Bounds | Iterations | Family | Vectorized Generator / View |
| :--- | :--- | :--- | :--- |
| $0 \le i < j < n$ | $\binom{n}{2}$ | [Combinations](../sets/combinations.md) | [`combs`][combin.combinatorial.combs], [`Combinations`][combin.combinatorial.Combinations] |
| $0 \le i \le j < n$ | $\binom{n+1}{2}$ | [Multisets](../specializations/multisets.md) | [`multisets`][combin.combinatorial.multisets], [`Multisets`][combin.combinatorial.Multisets] |
| $0 \le i, j < n,\; i \neq j$ | $n(n-1)$ | [Arrangements](../specializations/arrangements.md) | [`arrangements`][combin.permutations.arrangements], [`Arrangements`][combin.permutations.Arrangements] |
| $0 \le i < n,\; 0 \le j < m$ | $n \cdot m$ | [Products](../sets/product.md) | [`products`][combin.product.products], [`CartesianProduct`][combin.product.CartesianProduct] |

[^1]: For pairwise Euclidean distances ($k = 2$), `scipy.spatial.distance.pdist` and `squareform` remain faster than manual NumPy indexing. The patterns in this guide generalize to arbitrary $k \ge 3$ and custom non-metric kernels where no specialized SciPy routine exists.
[^2]: Scalar reductions—such as finding the single maximum-area triangle—follow the same batched loop, tracking only `(best_area, best_rank)` across chunks and decoding `view[best_rank]` once at the end.
