# Vectorizing Loops

In my experience, even experienced NumPy developers who routinely substitute loops with array expressions tend to fall back to good ol' `for` when calculations become sufficiently _nested_.

Though the expressiveness of NumPy's [broadcasting rules](https://numpy.org/doc/stable/user/basics.broadcasting.html) is quite—well, *broad*—broadcasting operations across $k$-dimensional tensors quickly becomes both memory-hungry and hard to reason about for $k \geq 3$. Indeed, many developers often have to make a hard choice between _space_ efficiency (a lá _generators_) vs. practical _runtime_ (via [`ufuncs`](https://numpy.org/doc/stable/reference/ufuncs.html)).

This guide walks step-by-step how to get <u>the best of both worlds</u> with `combin`.

## The Familiar Nested Loop

Suppose we have $n$ points `X` in 2D space and wanted to compute some quantity, such as the Euclidean distance, across all pairs (i.e. compute the [distance matrix](https://en.wikipedia.org/wiki/Distance_matrix) of `X`).

For now, let's pretend SciPy's [distance module](https://docs.scipy.org/doc/scipy/reference/spatial.distance.html) (or similar) is unavailable[^2] and completely forget about parallelization (these will come later).

The most direct starting point is a double `for` loop:

```python exec="on" source="above" result="console" session="intro"
import numpy as np

rng = np.random.default_rng(42)
X = rng.normal(size=(5, 2))
n = len(X)

D = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        D[i, j] = np.linalg.norm(X[i] - X[j])

print(np.round(D, 2))
```

This works, but is _remarkably_ inefficient:

1. Half the work is redundant, since distances are symmetric (i.e. $d(x_i, x_j) = d(x_j, x_i)$)
2. The diagonal entries `i == j` are unnecessary, as $d(x_i, x_i) = 0$
3. Python loops [are slow](https://stackoverflow.com/questions/8097408/why-python-is-so-slow-for-a-simple-for-loop)

To avoid doing twice the work, we could restrict the inner loop to `j > i`:

```python
for i in range(n):
    for j in range(i + 1, n):
        D[i, j] = np.linalg.norm(X[i] - X[j])
```

Or, more elegantly, just use Python's `itertools.combinations`:

```python exec="on" source="above" result="console" session="intro"
from itertools import combinations
import numpy as np  # markdown-exec: hide

dists = [np.linalg.norm(X[i] - X[j]) for i, j in combinations(range(n), 2)]

print("Upper-triangular distances:\n", np.round(dists, 2))
```

<!-- But now we have two more problems:

1. Both loops still execute in Python one pair at a time.[^1]
2. Converting the flat list `dists` back into the matrix `D` requires _more_ looping. -->

Ultimately, both approaches are quite slow, as shown for a (mere) $n = 500$ points: 

```python exec="on" source="tabbed-right" result="console" session="intro"
import timeit
import tracemalloc

X_b = np.random.default_rng(42).normal(size=(500, 2))


def profile(label: str, fn, extra_bytes: int = 0) -> None:
    tracemalloc.start()
    tracemalloc.reset_peak()
    fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    ms = min(timeit.repeat(fn, number=1, repeat=3)) * 1e3
    kb = (peak + extra_bytes) / 1024
    print(f"{label:<26s} | {ms:6.2f} ms | peak mem: {kb:7.1f} KB")


norm = np.linalg.norm  # markdown-exec: hide
r200 = range(len(X_b))  # markdown-exec: hide
c2 = lambda: combinations(r200, 2)  # markdown-exec: hide
f1 = lambda: [norm(X_b[i] - X_b[j]) for i in r200 for j in r200]  # markdown-exec: hide
f2 = lambda: [norm(X_b[i] - X_b[j]) for i, j in c2()]  # markdown-exec: hide
profile("1. Double for loop", f1)
profile("2. itertools.combinations", f2)
```

Can we do any better? 

## Broadcasting to the rescue?

As any NumPy aficionado knows, the solution to speed up problems like these is [broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html): reshape or insert axes (via `None` or `np.newaxis`) to express the  differences across a _3D_ array:

```python exec="on" source="above" result="console" session="intro"
## Computes all n^2 pairs
diff = X[:, None, :] - X[None, :, :]
D_broadcast = np.linalg.norm(diff, axis=-1)
print("Distances broadcasted:\n", np.round(D_broadcast, 2))
```

Let's check the numbers: 

```python exec="on" source="above" result="console" session="intro"
f = lambda: norm(X_b[:, None, :] - X_b[None, :, :], axis=-1)
profile("3D broadcasting (n^2)", f)
```

On my machine, the broadcasting solution is $\approx 60 \times$ faster than the double for-loop. Classic.

In general, broadcasting is a fantastic way to optimize array computations; NumPy has [a great guide](https://numpy.org/doc/stable/user/basics.broadcasting.html#a-practical-example-vector-quantization) showcasing its use in vector quantization, and it appears throughout scientific libraries such as NetworkX's [Fruchterman–Reingold layout](https://networkx.org/documentation/stable/_modules/networkx/drawing/layout.html#_fruchterman_reingold).

... but notice the peak memory usage. Because broadcasting is limited to rectangular stride alignments—not triangular ones—it has real limits. For $k = 2$, 3D broadcasting still evaluates $n^2$ entries instead of $\binom{n}{2} = \frac{n(n-1)}{2}$, so any intrinsically symmetric operation performs $2\times$ the work and requires over $2\times$ the working memory. More generally, evaluating a symmetric $k$-way interaction over all $\binom{n}{k}$ subsets via $(k+1)$-dimensional broadcasting allocates an $n^k \times d$ tensor, requiring at least $k!$ times as much work and working memory as necessary.

Can we reduce redundant computation but keep the speed benefits that come from vectorization?

## Flattening the Loop(s)

Instead of reshaping `X` into higher-dimensional tensors, [`combs`][combin.combinatorial.combs] generates the `(N, k)` array of index tuples $0 \le i < j < n$ directly in Rust. Unpacking its columns turns a nested loop into a **1D vectorized expression**:

```python exec="on" source="above" result="console" session="intro"
from combin import combs

# Unpack the two columns (i, j) for all 10 pairs with 0 <= i < j < 5
i, j = combs(n, 2, order="lex").T
dists = np.linalg.norm(X[i] - X[j], axis=1)

print("Pair indices i:", i)
print("Pair indices j:", j)
print("Vectorized distances:\n", np.round(dists, 2))
```

Because the loop depth $k$ is now a parameter rather than nested Python syntax, moving from pairs ($k = 2$) to higher-order $k$-tuples requires no extra loop nesting or high-dimensional broadcasting.

```python exec="on" source="tabbed-right" result="console" session="intro"
def pairs_broadcast():
    return norm(X_b[:, None, :] - X_b[None, :, :], axis=-1)


def pairs_combs():
    i, j = combs(len(X_b), 2).T
    return norm(X_b[i] - X_b[j], axis=1)


profile("Broadcasting approach:", pairs_broadcast)
profile("Combinations approach:", pairs_combs)
```

Both speed and space efficiency achieved. 

## Triangle areas

Let's go a little further. Suppose one wanted to compute the areas of all $\binom{n}{3}$ triangles formed by triples of 2D points $p_i = (x_i, y_i)$, $p_j = (x_j, y_j)$, and $p_k = (x_k, y_k)$. Geometrically, the area of the triangle spanned by the two edge vectors $u = p_j - p_i$ and $v = p_k - p_i$ is half the magnitude of their 2D cross product (determinant):

$$
\operatorname{Area}(p_i, p_j, p_k) = \frac{1}{2} \lvert u_x v_y - u_y v_x \rvert, \qquad u = p_j - p_i, \quad v = p_k - p_i.
$$

Again, we *could* broadcast the computation across `X[:, None, None]`, `X[None, :, None]`, and `X[None, None, :]`, but that requires allocating an $n \times n \times n \times d$ tensor, which is $3! = 6\times$ (!!!) redundant in both work and memory and (subjectively) is hard to read.

Instead, we can unpack the indices $(i, j, k)$ of all $3$-combinations of 2D points and vectorize the computation in three lines:

```python exec="on" source="above" result="console" session="intro"
i, j, k = combs(len(X), 3).T
u, v = X[j] - X[i], X[k] - X[i]
areas = 0.5 * np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])

print("10 triangle areas:\n", np.round(areas, 3))
```

When scaling to large $n$, notice that slicing `u[:, 0]` and `u[:, 1]` from a 2D $(\binom{n}{3}, 2)$ array creates non-contiguous strided views (stride $2$). Expanding $u$ and $v$ into the 1D coordinate columns $x, y \in \mathbb{R}^n$ of `X` gives the [shoelace formula](https://en.wikipedia.org/wiki/Shoelace_formula):

$$
\operatorname{Area}(p_i, p_j, p_k) = \frac{1}{2} \big\lvert (x_j - x_i)(y_k - y_i) - (y_j - y_i)(x_k - x_i) \big\rvert.
$$

Unpacking the 1D coordinate columns `x, y = X.T` together with column-major combination indices `combs(n, 3, layout="F")` keeps every intermediate 1D array contiguous in memory. Comparing both approaches side by side on $n = 500$ points ($\binom{500}{3} = 20{,}708{,}500$ triangles vs. $500^3 = 125{,}000{,}000$ broadcasted entries):

```python exec="on" source="tabbed-right" result="console" session="intro"
X_t = rng.normal(size=(500, 2))
x, y = np.ascontiguousarray(X_t.T)

def triangles_broadcast():
	xi, xj, xk = x[:, None, None], x[None, :, None], x[None, None, :]
	yi, yj, yk = y[:, None, None], y[None, :, None], y[None, None, :]
	return 0.5 * np.abs((xj - xi) * (yk - yi) - (yj - yi) * (xk - xi))

def triangles_combs():
	C = combs(len(X_t), 3, layout="F")
	i, j, k = C.T
	xi, xj, xk = x[i], x[j], x[k]
	yi, yj, yk = y[i], y[j], y[k]
	return 0.5 * np.abs((xj - xi) * (yk - yi) - (yj - yi) * (xk - xi))

profile("Broadcasting approach:", triangles_broadcast)
profile("Combinations approach:", triangles_combs)
```

Boom: no redundant computation, no nested `for` loops driving up [cyclomatic complexity](https://en.wikipedia.org/wiki/Cyclomatic_complexity), and no Python overhead—just flat, vectorized, easy-to-read 1D array manipulation.

## Exploiting the bijection

Flattening a nested loop into a 1D array like `dists` raises an immediate question: how do we map back and forth between a flat index $r \in \{0, \dots, \binom{n}{2} - 1\}$ and the pair $(i, j)$ that produced it?

1. Given a flat index $r$ (such as the minimum distance), which pair $(i, j)$ produced it?
2. Given a specific pair $(i, j)$, where does its value live in `dists`?

With [`rank_to_comb`][combin.combinatorial.rank_to_comb] and [`comb_to_rank`][combin.combinatorial.comb_to_rank], we can translate in both directions in $O(1)$ space without keeping the `(N, 2)` index array around in memory. For instance, to find the closest pair of points:

```python exec="on" source="above" result="console" session="intro"
from combin import comb_to_rank, rank_to_comb

min_idx = int(np.argmin(dists))
print("Closest pair:", rank_to_comb(min_idx, k=2, n=n, order="lex"))
```

Because `rank_to_comb` is vectorized, passing an array of flat indices decodes all matching pairs at once:

```python exec="on" source="above" result="console" session="intro"
close_idx = np.flatnonzero(dists < 1.2)
print("Pairs with distance < 1.2:\n", rank_to_comb(close_idx, k=2, n=n, order="lex"))
```

Conversely, `comb_to_rank` jumps straight from any pair `(i, j)` to its flat index in `dists`:

```python exec="on" source="above" result="console" session="intro"
idx = comb_to_rank([1, 4], n=n, order="lex")[0]
print(f"Pair (1, 4) is at index {idx} with distance {dists[idx]:.2f}")
```

## Streaming in batches

Materializing all index tuples at once with `combs(n, k)` works great when $\binom{n}{k}$ fits in cache. When $n$ or $k$ grows—say, $\binom{200}{3} \approx 1.3 \times 10^6$ triples or $\binom{10000}{2} \approx 5 \times 10^7$ pairs—allocating the entire index array upfront becomes the new memory bottleneck.

The [`Combinations`][combin.combinatorial.Combinations] class avoids this by representing all $\binom{n}{k}$ combinations _lazily_ as an indexable sequence:

```python exec="on" source="above" result="console" session="intro"
from combin import Combinations

C = Combinations(50, k=3)
print(f"Total triples: {len(C)}, triple #500: {C[500]}")
print("Slice C[10:13]:\n", C[10:13])
```

Calling `.batched()` streams fixed-size `(batch_size, k)` chunks, so each block runs at full NumPy vector speed while peak memory stays bounded to a single chunk:

```python exec="on" source="above" result="console" session="intro"
C = Combinations(len(X_t), k=3, batch_size=2048)

dist = lambda x: np.linalg.norm(x, axis=1)


def max_triangle_perimeter() -> float:
    max_perim = 0.0
    for batch in C.batched():
        Xi, Xj, Xk = X_t[batch.T]
        perim = dist(Xi - Xj) + dist(Xj - Xk) + dist(Xk - Xi)
        max_perim = max(max_perim, float(perim.max()))
    return max_perim


print(f"Max triangle perimeter (n=100): {max_triangle_perimeter():.3f}")
profile("Batched (batch_size=2048)", max_triangle_perimeter)
```

## Beyond Combinations

Other nested loop bounds correspond directly to sibling families in `combin`:

| Loop Bounds | Iterations | Family | Vectorized Generator / View |
| :--- | :--- | :--- | :--- |
| $0 \le i < j < n$ | $\binom{n}{2}$ | [Combinations](../sets/combinations.md) | [`combs`][combin.combinatorial.combs], [`Combinations`][combin.combinatorial.Combinations] |
| $0 \le i \le j < n$ | $\binom{n+1}{2}$ | [Multisets](../specializations/multisets.md) | [`rank_to_multiset`][combin.combinatorial.rank_to_multiset] |
| $0 \le i, j < n,\; i \neq j$ | $n(n-1)$ | [Arrangements](../specializations/arrangements.md) | [`arrangement_unrank_lex`][combin.permutations.arrangement_unrank_lex] |
| $0 \le i < n,\; 0 \le j < m$ | $n \cdot m$ | [Products](../sets/product.md) | [`products`][combin.product.products], [`CartesianProduct`][combin.product.CartesianProduct] |


[^1]: In fact, `itertools.combinations` [incurs even more overhead](https://stackoverflow.com/questions/11964130/list-comprehension-vs-generator-expressions-weird-timeit-results) compared to e.g. comprehensions over sequences because it spawns a _[Generator](https://docs.python.org/3/glossary.html#term-generator-iterator)_.
[^2]: Many of the operations (except batching, notably) in this document are illustrative and are better expressed with SciPy. In particular, it is more efficient to compute all pairwise distances with `pdist`, and to convert to-and-from square matrices and their upper triangulars via `squareform`. 