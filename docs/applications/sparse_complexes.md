# Sparse Simplicial Complexes

In topological data analysis (TDA), building a [simplicial complex](https://en.wikipedia.org/wiki/Simplicial_complex) from point-cloud data usually means wrestling with pointer-heavy simplex trees or Python `dict` maps from vertex tuples to integer indices.

Given a point cloud $X = \{x_0, \dots, x_{n-1}\}$ and scale radius $\varepsilon > 0$, the [**Vietoris–Rips complex**](https://en.wikipedia.org/wiki/Vietoris%E2%80%93Rips_complex) collects every simplex whose pairwise vertex distances are at most $2\varepsilon$:

$$
\operatorname{VR}_\varepsilon(X) = \Big\{\, \sigma \subseteq \{0, \dots, n - 1\} \;\Big|\; \max_{u,\, v \in \sigma} d(x_u, x_v) \le 2\varepsilon \,\Big\}.
$$

```python exec="true" html="true"
import numpy as np
from scipy.spatial.distance import pdist
from combin import comb_boundary_ranks, comb_count, comb_rank, comb_unrank
from docs._viz import svg_rips_complex

pts = np.array(
    [
        [0.45, 0.55],
        [1.25, 0.35],
        [0.85, 1.25],
        [1.70, 1.15],
        [2.25, 1.85],
        [3.15, 1.75],
        [3.25, 0.85],
        [2.35, 0.65],
        [4.05, 1.30],
        [4.15, 0.15],
    ]
)
eps = 0.55
e_lex = np.flatnonzero(pdist(pts) <= 2.0 * eps).astype(np.uint64)
e_vis = comb_unrank(e_lex, k=2, n=len(pts), order="lex")
e_rk = comb_rank(e_vis, order="colex")
t_all = np.arange(comb_count(len(pts), 3), dtype=np.uint64)
t_faces = comb_boundary_ranks(t_all, 3, order="colex")
t_rk = t_all[np.all(np.isin(t_faces, e_rk), axis=1)]
t_vis = comb_unrank(t_rk, k=3, order="colex")
print(svg_rips_complex(pts, eps, e_vis, t_vis))
```

Even though the ambient space has $\binom{n}{k}$ possible $(k - 1)$-simplices, a thresholded complex keeps only a sparse active subset of size $N_k \ll \binom{n}{k}$. Using `combin`'s rank-space primitives with SciPy's `csc_array`, we can extract a Rips complex and assemble its oriented boundary matrices without Python loops or tuple dictionaries[^1].

## Constructing Oriented Boundary Matrices

In Compressed Sparse Column (`csc_array`) form, the boundary operator $\partial_{k-1} : C_{k-1} \to C_{k-2}$ is an $N_{k-1} \times N_k$ matrix whose $j$-th column encodes the $k$ codimension-1 faces $\hat{\sigma}_{j, i} = [c_0, \dots, \hat{c}_i, \dots, c_{k-1}]$ of simplex $\sigma_j$ with alternating signs:

$$
(\partial_{k-1})_{p,\, j} =
\begin{cases}
(-1)^i, & \text{if row } p \text{ indexes face } \hat{\sigma}_{j, i} \text{ of } \sigma_j, \\
0, & \text{otherwise.}
\end{cases}
$$

```python exec="true" html="true"
import numpy as np
from scipy.sparse import csc_array
from combin import comb_boundary_ranks, comb_rank
from docs._viz import svg_simplicial_boundary

pts = np.array([[0.0, 1.0], [1.0, 0.2], [1.0, 1.8], [2.0, 1.0], [2.7, 1.65]])
edges = np.array([[0, 1], [0, 2], [1, 2], [1, 3], [2, 3], [3, 4]], dtype=np.int64)
tris = np.array([[0, 1, 2], [1, 2, 3]], dtype=np.int64)
e_rk = comb_rank(edges, order="colex")
t_rk = comb_rank(tris, order="colex")

d1 = csc_array(
    (
        np.tile(np.array([-1, 1], dtype=np.int8), len(edges)),
        (edges.ravel(), np.repeat(np.arange(len(edges)), 2)),
    ),
    shape=(len(pts), len(edges)),
)
order = np.argsort(e_rk)
t_faces = comb_boundary_ranks(t_rk, 3, order="colex")
rows = order[np.searchsorted(e_rk[order], t_faces.ravel())]
d2 = csc_array(
    (
        np.tile(np.array([1, -1, 1], dtype=np.int8), len(tris)),
        (rows, np.repeat(np.arange(len(tris)), 3)),
    ),
    shape=(len(edges), len(tris)),
)
print(svg_simplicial_boundary(pts, edges, tris, d1, d2))
```

Let's sample $n = 32$ points on the unit circle and extract the active edges and triangles of $\operatorname{VR}_{0.25}(X)$. Because `scipy.spatial.distance.pdist` returns pairwise distances in 0-based lexicographical 2-combination order, [`comb_unrank`][combin.combinatorial.comb_unrank] decodes the active edges directly, and [`comb_boundary_ranks`][combin.combinatorial.comb_boundary_ranks] maps every candidate triangle to its three boundary edge ranks in a single Rust pass:

```python exec="on" source="above" result="console" session="rips"
import numpy as np
from scipy.sparse import csc_array
from scipy.spatial.distance import pdist
from combin import comb_boundary_ranks, comb_count, comb_rank, comb_unrank

n, radius = 32, 0.25
theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
X = np.column_stack([np.cos(theta), np.sin(theta)])

# Active edges from pdist (lex 2-combination order) -> colex ranks
edge_lex = np.flatnonzero(pdist(X) <= 2.0 * radius).astype(np.uint64)
edges = comb_unrank(edge_lex, k=2, n=n, order="lex")
edge_ranks = comb_rank(edges, order="colex")

# Keep triangles whose 3 boundary edges are all active
tri_all = np.arange(comb_count(n, 3), dtype=np.uint64)
tri_faces_all = comb_boundary_ranks(tri_all, k=3, order="colex")
tri_ranks = tri_all[np.all(np.isin(tri_faces_all, edge_ranks), axis=1)]

print(f"VR_{radius} (n={n}): |V|={n}, |E|={len(edge_ranks)}, |T|={len(tri_ranks)}")
```

From there, assembling the oriented boundary matrices $D_1$ ($\partial_1 : C_1 \to C_0$) and $D_2$ ($\partial_2 : C_2 \to C_1$)—and checking the fundamental homology identity $\partial_1 \circ \partial_2 = 0$—takes only a few vectorized lines:

```python exec="on" source="above" result="console" session="rips"
n_edges, n_tris = len(edge_ranks), len(tri_ranks)

# D1 (|V| x |E|): each edge [u, v] has boundary -1*[u] + 1*[v]
D1 = csc_array(
    (
        np.tile(np.array([-1, 1], dtype=np.int8), n_edges),
        (edges.ravel(), np.repeat(np.arange(n_edges), 2)),
    ),
    shape=(n, n_edges),
)

# D2 (|E| x |T|): resolve global colex face ranks to local edge row indices
order = np.argsort(edge_ranks)
tri_faces = comb_boundary_ranks(tri_ranks, k=3, order="colex")
d2_rows = order[np.searchsorted(edge_ranks[order], tri_faces.ravel())]
D2 = csc_array(
    (
        np.tile(np.array([1, -1, 1], dtype=np.int8), n_tris),
        (d2_rows, np.repeat(np.arange(n_tris), 3)),
    ),
    shape=(n_edges, n_tris),
)

D1_D2 = D1 @ D2
D1_D2.eliminate_zeros()
print(f"D1: shape={D1.shape}, nnz={D1.nnz} | D2: shape={D2.shape}, nnz={D2.nnz}")
print(f"Homology identity (D1 @ D2).nnz == {D1_D2.nnz}")
```

## Benchmarking Boundary Construction

How does this compare to the standard Python approach of indexing edges in a `dict` of vertex tuples? Let's benchmark building $D_2$ on a larger circle complex ($n = 128$, $\varepsilon = 0.40$):

```python exec="on" source="tabbed-right" result="console" session="rips"
import timeit  # markdown-exec: hide
import tracemalloc  # markdown-exec: hide
from combin import combs  # markdown-exec: hide

n_b, r_b = 128, 0.40  # markdown-exec: hide
th = np.linspace(0.0, 2.0 * np.pi, n_b, endpoint=False)  # markdown-exec: hide
X_b = np.column_stack([np.cos(th), np.sin(th)])  # markdown-exec: hide
e_lex = np.flatnonzero(pdist(X_b) <= 2.0 * r_b).astype(np.uint64)  # markdown-exec: hide
e_b = comb_unrank(e_lex, k=2, n=n_b, order="lex")  # markdown-exec: hide
e_colex = comb_rank(e_b, order="colex")  # markdown-exec: hide
all_t = combs(n_b, 3, order="colex")  # markdown-exec: hide
all_tr = np.arange(len(all_t), dtype=np.uint64)  # markdown-exec: hide
faces_b = comb_boundary_ranks(all_tr, k=3, order="colex")  # markdown-exec: hide
mask_b = np.all(np.isin(faces_b, e_colex), axis=1)  # markdown-exec: hide
tr_b = all_tr[mask_b]  # markdown-exec: hide
edges_py = [tuple(e) for e in e_b.tolist()]  # markdown-exec: hide
tris_py = [tuple(t) for t in all_t[mask_b].tolist()]  # markdown-exec: hide
E, T = len(e_b), len(tr_b)  # markdown-exec: hide
cols = np.repeat(np.arange(T, dtype=np.int32), 3)  # markdown-exec: hide
vals = np.tile(np.array([1, -1, 1], dtype=np.int8), T)  # markdown-exec: hide


def profile(label: str, fn) -> None:  # markdown-exec: hide
    tracemalloc.start()  # markdown-exec: hide
    tracemalloc.reset_peak()  # markdown-exec: hide
    fn()  # markdown-exec: hide
    _, peak = tracemalloc.get_traced_memory()  # markdown-exec: hide
    tracemalloc.stop()  # markdown-exec: hide
    kb = peak / 1024  # markdown-exec: hide
    ms = min(timeit.repeat(fn, number=1, repeat=5)) * 1e3  # markdown-exec: hide
    row = f"{label:<22s} | {ms:6.2f} ms | peak mem: {kb:7.1f} KB"  # markdown-exec: hide
    print(row)  # markdown-exec: hide


def build_python_dict() -> csc_array:
    edge_id = {e: i for i, e in enumerate(edges_py)}
    rows = [edge_id[f] for u, v, w in tris_py for f in ((v, w), (u, w), (u, v))]
    return csc_array((vals, (rows, cols)), shape=(E, T))


def build_vec_combin() -> csc_array:
    order = np.argsort(e_colex)
    faces = comb_boundary_ranks(tr_b, k=3, order="colex")
    rows = order[np.searchsorted(e_colex[order], faces.ravel())]
    return csc_array((vals, (rows, cols)), shape=(E, T))


assert (build_python_dict() != build_vec_combin()).nnz == 0  # markdown-exec: hide
print(f"Benchmark on |E|={E} edges, |T|={T} triangles:\n")  # markdown-exec: hide
profile("Python dict + tuples", build_python_dict)
profile("Vectorized combin", build_vec_combin)
```

No tuple hashing, no Python loop over simplices, and lower peak memory—just flat integer rank arrays passed straight into SciPy.

!!! tip "Zero-copy coboundary matrices via CSC–CSR duality"
    Because the coboundary operator is the transpose $\delta^{k-2} = \partial_{k-1}^T$, calling `D.T` on a `csc_array` yields a `csr_array` in $O(1)$ time with zero data copies. Reversing filtration order for cohomology is an in-place index flip `rows_rev = (E - 1) - rows` and `cols_rev = (T - 1) - cols` before constructing `csc_array`.

[^1]: Ulrich Bauer, "Ripser: efficient computation of Vietoris–Rips persistence barcodes," *Journal of Applied and Computational Topology* 5: 391–423, 2021; Herbert Edelsbrunner and John L. Harer, *Computational Topology: An Introduction*, American Mathematical Society, 2010.
