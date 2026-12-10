# Sparse Simplicial Complexes

--8<-- "docs/_includes/attribution.html"

Given a finite point cloud $X = \{x_0, \dots, x_{n-1}\}$ from sensor locations, molecular conformations, or high-dimensional embeddings, raw pairwise distances do not directly reveal global shape such as connected clusters, closed loops, or enclosed voids. In topological data analysis (TDA), a [simplicial complex](https://en.wikipedia.org/wiki/Simplicial_complex) turns proximity measurements into a discrete hierarchy of vertices ($0$-simplices), edges ($1$-simplices), triangles ($2$-simplices), and higher-dimensional $(k - 1)$-simplices so that connectivity, holes, and spectral operators such as Hodge Laplacians can be computed with sparse linear algebra.

On $n$ vertices, every $(k - 1)$-simplex is an unordered $k$-element vertex subset, giving $\binom{n}{k}$ possible simplices in dimension $k - 1$. At a local scale radius $\varepsilon > 0$, however, only a sparse active subset of size $N_k \ll \binom{n}{k}$ appears. Representing each active $(k - 1)$-simplex by its 64-bit combinadic [rank](../glossary.md#rank) rather than a Python vertex tuple or pointer-heavy tree node provides three practical advantages:

- Flat 1D `uint64` storage that is $k\times$ smaller than `(N_k, k)` integer tables and avoids per-tuple Python object overhead
- Direct alignment with `scipy.spatial.distance.pdist`, whose condensed pairwise distance vector is already ordered as 0-based [lexicographical](../glossary.md#lex) $2$-combinations
- Dimension-agnostic face lookups that replace `dict` hash tables of vertex tuples with [`comb_boundary_ranks`][combin.combinatorial.comb_boundary_ranks] and 1D binary search

## Building a Rips Complex

The [**Vietoris–Rips complex**](https://en.wikipedia.org/wiki/Vietoris%E2%80%93Rips_complex) at scale radius $\varepsilon > 0$ collects every non-empty vertex subset whose pairwise distances are all at most $2\varepsilon$:

$$
\operatorname{VR}_\varepsilon(X) = \Big\{\, \sigma \subseteq \{0, \dots, n - 1\} \;\Big|\; \max_{u,\, v \in \sigma} d(x_u, x_v) \le 2\varepsilon \,\Big\}.
$$

Equivalently, $\operatorname{VR}_\varepsilon(X)$ is completely determined by its $1$-skeleton (the proximity graph connecting pairs within $2\varepsilon$): a $k$-vertex subset $\sigma$ belongs to $\operatorname{VR}_\varepsilon(X)$ if and only if every pair of its vertices is an active edge, which for $k \ge 3$ is equivalent to requiring all $k$ of its codimension-1 faces to be active.

Because `scipy.spatial.distance.pdist` returns the $\binom{n}{2}$ pairwise distances in 0-based lexicographical $2$-combination order, thresholding `pdist(pts) <= 2 * eps` immediately yields the lexicographical ranks of all active edges. Decoding them with [`comb_unrank`][combin.combinatorial.comb_unrank] recovers the `(E, 2)` vertex pairs, and [`comb_rank`][combin.combinatorial.comb_rank] converts them into sorted [colexicographical](../glossary.md#colex) ranks (which do not depend on $n$ and match the combinadic convention used in Ripser[^1]):

```python exec="on" source="above" result="console" session="rips"
import numpy as np
from scipy.spatial.distance import pdist
from combin import comb_rank, comb_unrank

xs = [0.45, 1.25, 0.85, 1.70, 2.25, 3.15, 3.25, 2.35, 4.05, 4.15]
ys = [0.55, 0.35, 1.25, 1.15, 1.85, 1.75, 0.85, 0.65, 1.30, 0.15]
pts = np.column_stack([xs, ys])
n, eps = len(pts), 0.55
edge_lex = np.flatnonzero(pdist(pts) <= 2.0 * eps).astype(np.uint64)
edges = comb_unrank(edge_lex, k=2, n=n, order="lex")
edge_ranks = np.sort(comb_rank(edges, order="colex", is_sorted=True))
print(f"|V| = {n}, |E| = {len(edge_ranks)} active edges")
print(edges.T)
```

On this $10$-point cloud there are only $\binom{10}{3} = 120$ candidate triangles. Passing all candidate triangle ranks from [`comb_count`][combin.combinatorial.comb_count] into `comb_boundary_ranks` computes the three boundary edge ranks of every triangle in one Rust pass, keeping only triangles whose three boundary edges are all active:

```python exec="on" source="above" result="console" session="rips"
from combin import comb_boundary_ranks, comb_count

tri_all = np.arange(comb_count(n, 3), dtype=np.uint64)
tri_faces = comb_boundary_ranks(tri_all, k=3, order="colex")
tri_ranks = tri_all[np.all(np.isin(tri_faces, edge_ranks), axis=1)]
tris = comb_unrank(tri_ranks, k=3, order="colex")
print(f"|T| = {len(tri_ranks)} active triangles:\n{tris}")
```

Rendering the resulting complex highlights both its geometry and its topology: the left cluster fills two adjacent triangles `[0, 1, 2]` and `[1, 2, 3]`, the right cluster fills `[5, 6, 8]`, vertices `3–4–5–6–7` enclose one hollow five-edge loop, and vertex `9` remains an isolated second component.

```python exec="true" html="true" session="rips"
from docs._viz import svg_rips_complex

print(svg_rips_complex(pts, eps, edges, tris))
```

## Scaling to Sparse Cliques

Scanning all $\binom{n}{k}$ candidate simplices is convenient for a $10$-point illustration ($\binom{10}{3} = 120$), yet its $O\bigl(k\binom{n}{k}\bigr)$ work and memory quickly waste effort on absent simplices as $n$ grows. At $n = 450$, testing all $\binom{450}{3} = 15{,}086{,}400$ triples allocates hundreds of megabytes even when a sparse proximity graph contains only a small fraction of those triangles.

Because $\operatorname{VR}_\varepsilon(X)$ is a clique complex of its $1$-skeleton, we can instead extend only the active simplices one dimension at a time. Let `adj` be the strictly upper-triangular boolean adjacency matrix of active edges (`adj[u, v]` is `True` iff $u < v$ and $d(x_u, x_v) \le 2\varepsilon$). A vertex $w$ extends a strictly increasing active $k$-clique $(c_0, \dots, c_{k-1})$ into a $(k + 1)$-clique $(c_0, \dots, c_{k-1}, w)$ with $w > c_{k-1}$ if and only if `adj[c_j, w]` holds for every $j \in \{0, \dots, k - 1\}$:

```python exec="on" source="above" result="console" session="rips"
def expand_cliques(simplices: np.ndarray, adj: np.ndarray) -> np.ndarray:
    mask = adj[simplices[:, 0]].copy()
    for col in range(1, simplices.shape[1]):
        mask &= adj[simplices[:, col]]
    row_idx, w = np.nonzero(mask)
    return np.column_stack([simplices[row_idx], w])


adj = np.zeros((n, n), dtype=bool)
adj[edges[:, 0], edges[:, 1]] = True
tris_sp = expand_cliques(edges, adj)
tri_rk_sp = np.sort(comb_rank(tris_sp, order="colex", is_sorted=True))
assert np.array_equal(tri_rk_sp, tri_ranks)  # markdown-exec: hide
print("Matches direct scan:", np.array_equal(tri_rk_sp, tri_ranks))
```

Because `adj` is strictly upper-triangular, every active $(k + 1)$-clique is emitted exactly once in strictly increasing vertex order with zero duplicates. Calling `expand_cliques(tris_sp, adj)` extends the exact same pipeline to tetrahedra ($k = 4$) and higher skeleta without changing a line of code.

## Oriented Boundary Matrices

Knowing which simplices are active lets us draw a small complex, whereas computing topological invariants—such as [Betti numbers](https://en.wikipedia.org/wiki/Betti_number) ($\beta_0$ connected components, $\beta_1$ independent loops, $\beta_2$ enclosed voids), persistent homology, or discrete Hodge Laplacians—requires encoding the complex as sparse linear maps between chain groups.

In Compressed Sparse Column (`csc_array`) form, the [simplicial boundary operator](../glossary.md#boundary-operator) $\partial_{k-1} : C_{k-1} \to C_{k-2}$ is an $N_{k-1} \times N_k$ matrix whose $j$-th column records the $k$ codimension-1 faces $\hat{\sigma}_{j, i} = [c_0, \dots, \hat{c}_i, \dots, c_{k-1}]$ of oriented simplex $\sigma_j$ with alternating signs $(-1)^i$:

$$
(\partial_{k-1})_{p,\, j} =
\begin{cases}
(-1)^i, & \text{if row } p \text{ indexes face } \hat{\sigma}_{j, i} \text{ of } \sigma_j, \\
0, & \text{otherwise.}
\end{cases}
$$

On a small oriented $2$-complex, ordering vertices $0 < 1 < \dots < n - 1$ directs every edge $u \to v$ ($u < v$) and induces consistent alternating signs in $D_1$ (middle) and $D_2$ (right):

```python exec="true" html="true"
import numpy as np
from scipy.sparse import csc_array
from combin import comb_boundary_ranks, comb_rank
from docs._viz import svg_simplicial_boundary

pts = np.array([[0.0, 1.0], [1.0, 0.2], [1.0, 1.8], [2.0, 1.0], [2.7, 1.65]])
e_list = [[0, 1], [0, 2], [1, 2], [1, 3], [2, 3], [3, 4]]
edges = np.array(e_list, dtype=np.int64)
tris = np.array([[0, 1, 2], [1, 2, 3]], dtype=np.int64)
e_rk = comb_rank(edges, order="colex", is_sorted=True)
t_rk = comb_rank(tris, order="colex", is_sorted=True)

d1 = csc_array(
    (
        np.tile(np.array([-1, 1], dtype=np.int8), len(edges)),
        (edges.ravel(), np.repeat(np.arange(len(edges)), 2)),
    ),
    shape=(len(pts), len(edges)),
)
t_faces = comb_boundary_ranks(t_rk, 3, order="colex")
rows = np.searchsorted(e_rk, t_faces.ravel())
d2 = csc_array(
    (
        np.tile(np.array([1, -1, 1], dtype=np.int8), len(tris)),
        (rows, np.repeat(np.arange(len(tris)), 3)),
    ),
    shape=(len(edges), len(tris)),
)
print(svg_simplicial_boundary(pts, edges, tris, d1, d2))
```

In rank space, assembling $\partial_{k-1}$ for any dimension $k \ge 2$ takes one six-line function. Given sorted active $(k - 2)$-simplex ranks `face_ranks` and active $(k - 1)$-simplex ranks `simplex_ranks`, `comb_boundary_ranks` computes all $k \cdot N_k$ global face ranks in one Rust pass, `np.searchsorted` resolves each rank to its local row index in $O(\log N_{k-1})$ time[^2], and direct CSC `indptr` construction skips intermediate COO sorting:

```python exec="on" source="above" result="console" session="rips"
from scipy.sparse import csc_array


def boundary_matrix(
    simplex_ranks: np.ndarray,
    face_ranks: np.ndarray,
    k: int,
) -> csc_array:
    m = len(simplex_ranks)
    faces = comb_boundary_ranks(simplex_ranks, k=k, order="colex")
    rows = np.searchsorted(face_ranks, faces.ravel()).astype(np.int32)
    indptr = np.arange(0, (m + 1) * k, k, dtype=np.int32)
    signs = np.where(np.arange(k) % 2 == 0, 1, -1).astype(np.int8)
    vals = np.tile(signs, m)
    return csc_array((vals, rows, indptr), shape=(len(face_ranks), m))


vert_ranks = np.arange(n, dtype=np.uint64)
D1 = boundary_matrix(edge_ranks, vert_ranks, k=2)
D2 = boundary_matrix(tri_ranks, edge_ranks, k=3)
print(f"D1: {D1.shape}, nnz={D1.nnz} | D2: {D2.shape}, nnz={D2.nnz}")
```

Notice that `boundary_matrix` requires no vertex tuples, no Python `dict`, and no dense $(n, \dots, n)$ face-ID lookup array. For $k = 2$, `comb_boundary_ranks` returns `[v, u]` with signs `[+1, -1]`, encoding $\partial_1([u, v]) = [v] - [u]$ identically to the diagram above; for $k = 4$ (tetrahedra to triangles), the exact same call builds $D_3$ in $O(N_3)$ memory where a dense $n \times n \times n$ triangle-ID table would require $O(n^3)$ memory.

Applying `D1` and `D2` to our $10$-point Rips complex immediately verifies the fundamental homology identity $\partial_1 \circ \partial_2 = 0$ and recovers the exact Betti numbers visible in the figure above—two connected components (the main cluster plus isolated vertex `9`) and one hollow loop (`3–4–5–6–7`):

```python exec="on" source="above" result="console" session="rips"
D1_D2 = D1 @ D2
D1_D2.eliminate_zeros()
r1 = int(np.linalg.matrix_rank(D1.toarray()))
r2 = int(np.linalg.matrix_rank(D2.toarray()))
b0, b1 = n - r1, len(edge_ranks) - r1 - r2
print(f"(D1 @ D2).nnz == {D1_D2.nnz} | beta_0 = {b0}, beta_1 = {b1}")
```

## End-to-End Benchmark

To measure full pipeline cost starting solely from pairwise distances, consider constructing the $2$-skeleton and both oriented boundary matrices `(D1, D2)` of $\operatorname{VR}_\varepsilon(X)$. The most direct Python reference implementation takes a symmetric `(n, n)` distance matrix `D`, translates the definition of $\operatorname{VR}_\varepsilon(X)$ via `itertools.combinations`, indexes edges in a `dict`, and populates `D1` and `D2`:

```python exec="on" source="above" result="console" session="rips"
from itertools import combinations
from scipy.spatial.distance import squareform


def vr_naive(D: np.ndarray, thresh: float) -> tuple[csc_array, csc_array]:
    nv = len(D)
    ed = [(u, v) for u, v in combinations(range(nv), 2) if D[u, v] <= thresh]
    tr = [
        (u, v, w)
        for u, v, w in combinations(range(nv), 3)
        if D[u, v] <= thresh and D[u, w] <= thresh and D[v, w] <= thresh
    ]
    e_id = {e: i for i, e in enumerate(ed)}
    d1_r = [v for e in ed for v in e]
    d1_c = [j for j in range(len(ed)) for _ in range(2)]
    d1_v = [s for _ in ed for s in (-1, 1)]
    d1 = csc_array((d1_v, (d1_r, d1_c)), shape=(nv, len(ed)), dtype=np.int8)
    d2_r = [e_id[f] for u, v, w in tr for f in ((v, w), (u, w), (u, v))]
    d2_c = [j for j in range(len(tr)) for _ in range(3)]
    d2_v = [s for _ in tr for s in (1, -1, 1)]
    shape2 = (len(ed), len(tr))
    d2 = csc_array((d2_v, (d2_r, d2_c)), shape=shape2, dtype=np.int8)
    return d1, d2


d1_ref, d2_ref = vr_naive(squareform(pdist(pts)), 2.0 * eps)
print(f"Naive reference on pts: D1={d1_ref.shape}, D2={d2_ref.shape}")
```

Comparing this reference implementation against the vectorized `combin` pipeline on a noisy $2\text{D}$ ring of $n = 450$ points at $\varepsilon = 0.20$ ($|E| = 12{,}332$ edges, $|T| = 162{,}777$ triangles) shows the combined impact on runtime and peak traced Python memory:

```python exec="on" source="tabbed-right" result="console" session="rips"
import timeit  # markdown-exec: hide
import tracemalloc  # markdown-exec: hide

rng = np.random.default_rng(42)  # markdown-exec: hide
n_b, eps_b = 450, 0.20  # markdown-exec: hide
th = np.linspace(0.0, 2.0 * np.pi, n_b, endpoint=False)  # markdown-exec: hide
rad = 1.0 + rng.normal(0.0, 0.08, size=n_b)  # markdown-exec: hide
X_b = np.column_stack([rad * np.cos(th), rad * np.sin(th)])  # markdown-exec: hide
dists_b = pdist(X_b)  # markdown-exec: hide
D_b = squareform(dists_b)  # markdown-exec: hide
thresh_b = 2.0 * eps_b  # markdown-exec: hide


_out: list[tuple[csc_array, csc_array]] = []  # markdown-exec: hide


def profile(label: str, fn, repeat: int = 3) -> None:  # markdown-exec: hide
    tracemalloc.start()  # markdown-exec: hide
    tracemalloc.reset_peak()  # markdown-exec: hide
    _out.append(fn())  # markdown-exec: hide
    _, peak = tracemalloc.get_traced_memory()  # markdown-exec: hide
    tracemalloc.stop()  # markdown-exec: hide
    mb = peak / (1024 * 1024)  # markdown-exec: hide
    ms = min(timeit.repeat(fn, number=1, repeat=repeat)) * 1e3  # markdown-exec: hide
    mem = f"peak mem: {mb:5.2f} MB"  # markdown-exec: hide
    print(f"{label:<32s} | {ms:7.1f} ms | {mem}")  # markdown-exec: hide


def vr_combin(dists, nv: int, thresh: float) -> tuple[csc_array, csc_array]:
    e_lex = np.flatnonzero(dists <= thresh).astype(np.uint64)
    ed = comb_unrank(e_lex, k=2, n=nv, order="lex")
    a_mat = np.zeros((nv, nv), dtype=bool)
    a_mat[ed[:, 0], ed[:, 1]] = True
    tr = expand_cliques(ed, a_mat)

    v_rk = np.arange(nv, dtype=np.uint64)
    e_rk = np.sort(comb_rank(ed, order="colex", is_sorted=True))
    t_rk = comb_rank(tr, order="colex", is_sorted=True)
    return boundary_matrix(e_rk, v_rk, k=2), boundary_matrix(t_rk, e_rk, k=3)


_d1_0, _d2_0 = vr_combin(dists_b, n_b, thresh_b)  # markdown-exec: hide
_hdr = (  # markdown-exec: hide
    f"End-to-end VR 2-complex (n={n_b}, "  # markdown-exec: hide
    f"|E|={_d1_0.shape[1]:,}, |T|={_d2_0.shape[1]:,}):\n"  # markdown-exec: hide
)  # markdown-exec: hide
print(_hdr)  # markdown-exec: hide
profile("Naive Python (combinations)", lambda: vr_naive(D_b, thresh_b), 1)
profile(
    "Vectorized combin (rank-space)",
    lambda: vr_combin(dists_b, n_b, thresh_b),
    3,
)
assert _out[0][0].shape == _out[1][0].shape  # markdown-exec: hide
assert _out[0][1].shape == _out[1][1].shape  # markdown-exec: hide
_chk = _out[1][0] @ _out[1][1]  # markdown-exec: hide
_chk.eliminate_zeros()  # markdown-exec: hide
assert _chk.nnz == 0  # markdown-exec: hide
```

Testing all $\binom{450}{3} = 15{,}086{,}400$ triples in `vr_naive` takes close to a full second and roughly $44\text{ MB}$ of peak Python memory. Expanding active cliques and staying in flat integer rank arrays from `pdist` through `csc_array` makes `vr_combin` roughly $50\times$ faster while cutting peak traced memory by more than $3\times$.

!!! tip "Zero-copy coboundary matrices via CSC–CSR duality"
    Because the coboundary operator is the transpose $\delta^{k-2} = \partial_{k-1}^T$, calling `D.T` on a `csc_array` yields a `csr_array` in $O(1)$ time with zero data copies. Reversing filtration order for cohomology is an in-place index flip `rows_rev = (E - 1) - rows` and `cols_rev = (T - 1) - cols` before constructing `csc_array`.

??? note "Higher dimensions and 64-bit ranks"
    `combin` indexes $(k - 1)$-simplices in unsigned 64-bit integers, supporting every ground-set size $n$ and simplex width $k$ satisfying $\binom{n}{k} < 2^{64}$ (for instance, $n \le 4.8 \times 10^6$ for triangles and $n \le 1.45 \times 10^5$ for tetrahedra). See [Simplicial](../specializations/simplicial.md) for the colexicographical face-rank decomposition behind `comb_boundary_ranks`.

[^1]: Ulrich Bauer, "Ripser: efficient computation of Vietoris–Rips persistence barcodes," *Journal of Applied and Computational Topology* 5: 391–423, 2021; Herbert Edelsbrunner and John L. Harer, *Computational Topology: An Introduction*, American Mathematical Society, 2010.
[^2]: When the active face table is very large or stored in arbitrary filtration order rather than sorted rank order, a C-backed NumPy hash table such as [`hirola.HashTable`](https://hirola.readthedocs.io/en/latest/) can replace `np.searchsorted` with $O(1)$ bulk lookups on the `uint64` face ranks.
