# Vectorizing Nested Loops

Even seasoned NumPy developers who routinely replace loops with array expressions tend to fall back to Python `for` loops once calculations span nested index tuples. NumPy's [broadcasting rules](https://numpy.org/doc/stable/user/basics.broadcasting.html) handle pairwise expressions easily, yet broadcasting across $k$-dimensional tensors grows rapidly in memory for $k \ge 3$.

This guide shows how to flatten nested $k$-tuple loops into vectorized 1D array expressions, stream them in cache-sized chunks with bounded memory, and deduplicate overlapping local neighborhoods in rank space.

## From Pairs to Triples

Suppose you have $n$ points `X` in $\mathbb{R}^2$ and want to evaluate a symmetric interaction over every distinct $k$-element subset. For $k = 2$ (pairwise distances), Python loops via `itertools.combinations` keep memory small but pay interpreter overhead on every pair, whereas 3D broadcasting `X[:, None, :] - X[None, :, :]` runs at C speed at the cost of evaluating all $n^2$ ordered pairs instead of $\binom{n}{2}$:

```python exec="on" source="tabbed-right" result="console" session="loops"
from itertools import combinations
import timeit
import tracemalloc
import numpy as np

rng = np.random.default_rng(42)
X = rng.normal(size=(500, 2))


def profile(label: str, fn) -> None:
    tracemalloc.start()
    tracemalloc.reset_peak()
    fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    ms = min(timeit.repeat(fn, number=1, repeat=3)) * 1e3
    print(f"{label:<28s} | {ms:6.2f} ms | peak mem: {peak / 1024:9.1f} KB")


def pairs_itertools():
    return [
        float(np.linalg.norm(X[i] - X[j])) for i, j in combinations(range(len(X)), 2)
    ]


def pairs_broadcast():
    return np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)


def pairs_triu():
    i, j = np.triu_indices(len(X), k=1)
    return np.linalg.norm(X[i] - X[j], axis=1)


profile("itertools.combinations (k=2)", pairs_itertools)
profile("3D broadcasting (n^2)", pairs_broadcast)
profile("np.triu_indices (C(n, 2))", pairs_triu)
```

For pairs ($k = 2$), NumPy's `np.triu_indices(n, k=1)`—and SciPy's `pdist`—already eliminate the $2\times$ symmetry overhead[^1].

The real bottleneck appears for arbitrary $k \ge 3$. Evaluating a symmetric $k$-way function over $n$ points via $(k + 1)$-dimensional broadcasting allocates an $n^k$ grid instead of $\binom{n}{k}$ unique subsets—at least $k!$ times as much work and memory ($6\times$ for triples, $24\times$ for quadruples)—and NumPy provides no `triu_indices` for $k \ge 3$.

## Vectorizing Triangle Areas

Consider finding the largest triangle formed by any three points $(p_i, p_j, p_k)$ in a 2D point cloud `X` with coordinate columns `x, y = X.T`. The area of the triangle spanned by $(p_i, p_j, p_k)$ is half the magnitude of its 2D determinant:

$$
\operatorname{Area}(p_i, p_j, p_k)
= \frac{1}{2} \big\lvert (x_j - x_i)(y_k - y_i) - (y_j - y_i)(x_k - x_i) \big\rvert.
$$

Given any `(M, 3)` index array `idx`, evaluating all $M$ triangle areas is a single 1D vectorized function:

```python exec="on" source="above" result="console" session="loops"
from combin import combs


def triangle_areas(x: np.ndarray, y: np.ndarray, idx: np.ndarray) -> np.ndarray:
    i, j, k = idx.T
    return 0.5 * np.abs((x[j] - x[i]) * (y[k] - y[i]) - (y[j] - y[i]) * (x[k] - x[i]))


x, y = np.ascontiguousarray(X.T)
sample_areas = triangle_areas(x, y, combs(6, 3))
print(f"C(6, 3) = {len(sample_areas)} triangle areas, max = {sample_areas.max():.3f}")
```

At $n = 500$, there are $\binom{500}{3} = 20{,}708{,}500$ distinct triangles versus $500^3 = 125{,}000{,}000$ entries in a 3D broadcast tensor. Calling [`combs`][combin.combinatorial.combs] with Fortran layout (`layout="F"`, so columns `i, j, k` are contiguous 1D views) eliminates the $6\times$ redundant evaluations—yet peak NumPy working memory still exceeds $600\text{ MB}$ on top of the $497\text{ MB}$ `(20.7M, 3)` index array:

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

To evaluate arbitrary $n$ in bounded memory, wrap the index space in [`Combinations`][combin.combinatorial.Combinations] and stream fixed-size chunks through `.batched()`. Each 65,536-row chunk of `int64` triples occupies only $1.5\text{ MB}$, keeping every working vector small while scanning the exact same $\binom{500}{3} = 20{,}708{,}500$ triangles:

```python exec="on" source="tabbed-right" result="console" session="loops"
from combin import Combinations


def max_area_batched() -> tuple[float, int]:
    view = Combinations(len(X), k=3, batch_size=65_536, order="colex")
    best_area, best_rank, offset = -1.0, 0, 0
    for batch in view.batched():
        areas = triangle_areas(x, y, batch)
        local_idx = int(np.argmax(areas))
        if float(areas[local_idx]) > best_area:
            best_area = float(areas[local_idx])
            best_rank = offset + local_idx
        offset += len(batch)
    return best_area, best_rank


best_area, best_rank = max_area_batched()
best_tri = Combinations(len(X), k=3, order="colex")[best_rank]
assert np.isclose(best_area, max_area_materialized())  # markdown-exec: hide
print(f"Max area = {best_area:.4f} at rank {best_rank:,} -> vertices {best_tri}")
profile("Batched Combinations(500,3)", max_area_batched)
```

Streaming cuts peak memory from gigabytes down to roughly $4\text{ MB}$—nearly $500\times$ less than 3D broadcasting—while keeping every batch evaluation vectorized in NumPy. Because each chunk decodes its rank slice on demand via [`comb_unrank`][combin.combinatorial.comb_unrank], streaming trades extra CPU work for constant $O(B \cdot k)$ memory, letting the exact same loop scan $n = 1{,}000$ ($\binom{1000}{3} \approx 166.2\text{M}$ triangles) where broadcasting and materialization both run out of RAM.

Notice also how the loop tracked the winning triangle with a single integer `best_rank` instead of copying vertex tuples during the scan. The same pattern works when collecting every triangle matching a predicate such as `areas > threshold`: append `offset + np.flatnonzero(areas > threshold)` into a 1D `uint64` buffer ($3\times$ smaller than `(M, 3)` `int64` triples, or $k\times$ smaller in general) and bulk-decode once afterward via `comb_unrank`:

```python exec="on" source="above" result="console" session="loops"
from combin import comb_unrank

view = Combinations(len(X), k=3, batch_size=65_536, order="colex")
kept_chunks: list[np.ndarray] = []
offset = 0
for batch in view.batched():
    hits = np.flatnonzero(triangle_areas(x, y, batch) > 12.0)
    if hits.size:
        kept_chunks.append(offset + hits.astype(np.uint64))
    offset += len(batch)

kept_ranks = np.concatenate(kept_chunks)
large_tris = comb_unrank(kept_ranks, k=3, order="colex")
print(f"Kept {len(kept_ranks)} triangles with area > 12.0; first 3:\n{large_tris[:3]}")
```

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
