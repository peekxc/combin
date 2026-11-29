# Sparse Simplicial Complexes

In computational algebraic topology and topological data analysis (TDA), a **filtered simplicial complex** $K$ on $n$ vertices $\{0, 1, \dots, n - 1\}$ is a hierarchy of simplices closed under taking faces: if a $(k - 1)$-simplex $\sigma = [c_0, c_1, \dots, c_{k-1}]$ enters the filtration at scale $r$, all $k$ of its codimension-1 boundary faces $\hat{\sigma}_j = [c_0, \dots, \hat{c}_j, \dots, c_{k-1}]$ are present at scale $\le r$[^1].

For a point cloud of size $n$, the ambient set of all $(k - 1)$-simplices has cardinality $\binom{n}{k}$, yet a thresholded geometric filtration (such as a Vietoris–Rips, Delaunay, or Čech complex) contains only a sparse active subset $S_k \subset \binom{[n]}{k}$ of size $N_k = |S_k| \ll \binom{n}{k}$.

By combining three primitives from `combin` with SciPy's Compressed Sparse Column (`scipy.sparse.csc_array`) matrices, we can extract a filtered complex from pairwise distances and assemble its **oriented sparse boundary matrices** $\partial_{k-1} : C_{k-1}(K) \to C_{k-2}(K)$ without Python loops, pointer-heavy simplex trees, or hand-rolled floating-point binomial inversions:

1. **Direct `pdist` Rank Decoding ([`rank_to_comb`][combin.combinatorial.rank_to_comb], [`comb_to_rank`][combin.combinatorial.comb_to_rank])**: SciPy's `scipy.spatial.distance.pdist(X)` stores the $\binom{n}{2}$ pairwise distances in 0-based **lexicographical 2-combination order** (`order="lex"`). Passing thresholded `pdist` indices `np.flatnonzero(dists <= 2 * r)` directly to `rank_to_comb(..., k=2, n=n, order="lex")` decodes the active edges in a single vectorized Rust call.
2. **Rank-Space Boundary Evaluation ([`comb_boundary_ranks`][combin.combinatorial.comb_boundary_ranks])**: Maps an array of $N_k$ active $(k - 1)$-simplex ranks directly to an `(N_k, k)` array of global $(k - 2)$-face ranks in $O(k N_k)$ time without unranking or re-ranking vertex tuples.
3. **Order-Preserving Minimal Perfect Hashing ([`perfect_hash`][combin.hashing.perfect_hash])**: Constructs an [`MPHF`][combin.hashing.MPHF] over the active $(k - 2)$-simplex ranks $S_{k-1}$ to translate global face ranks into contiguous local CSC row indices $i \in \{0, 1, \dots, N_{k-1} - 1\}$ in $O(1)$ worst-case time per face.

---

## Constructing Oriented `scipy.sparse.csc_array` Boundary Matrices

In a Compressed Sparse Column (`csc_array`) representation of the boundary operator $\partial_{k-1} : C_{k-1} \to C_{k-2}$ of shape `(N_{k-1}, N_k)`, each column $j \in \{0, \dots, N_k - 1\}$ represents a single oriented $(k - 1)$-simplex $\sigma_j = [c_0, \dots, c_{k-1}]$ and contains **exactly $k$ non-zero entries** with alternating signs $(-1)^i \in \{+1, -1\}$:

$$
(\partial_{k-1})_{r,\, j} =
\begin{cases}
(-1)^i, & \text{if row } r = \operatorname{mphf}\!\big(\operatorname{rank}(\hat{\sigma}_{j, i})\big) \text{ is the } i\text{-th boundary face of } \sigma_j, \\
0, & \text{otherwise.}
\end{cases}
$$

The example below samples $n = 32$ points on an ellipse, extracts the Vietoris–Rips 2-complex at radius $r = 0.25$, and assembles the sparse oriented boundary matrices $D_1$ ($\partial_1 : C_1 \to C_0$) and $D_2$ ($\partial_2 : C_2 \to C_1$) as `scipy.sparse.csc_array` objects:

```python exec="on" source="above" result="console"
import numpy as np
from scipy.sparse import csc_array
from scipy.spatial.distance import pdist
from combin import comb_boundary_ranks, comb_to_rank, combs, perfect_hash, rank_to_comb

# 1. Sample n = 32 points on a unit circle and threshold pdist at 2 * r = 0.50
n, r = 32, 0.25
theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
X = np.column_stack([np.cos(theta), np.sin(theta)])

# pdist(X) is indexed in 0-based lexicographical 2-combination order
edge_lex_ranks = np.flatnonzero(pdist(X) <= 2.0 * r).astype(np.uint64)
edges = rank_to_comb(edge_lex_ranks, k=2, n=n, order="lex")

# Convert active edges to colexicographical ranks for boundary face lookup
edge_ranks = comb_to_rank(edges, order="colex")

# Filter candidate triangles whose 3 boundary edges are all active
all_tri_ranks = np.arange(len(combs(n, 3)), dtype=np.uint64)
all_tri_faces = comb_boundary_ranks(all_tri_ranks, k=3, order="colex")
active_mask = np.all(np.isin(all_tri_faces, edge_ranks), axis=1)
tri_ranks = all_tri_ranks[active_mask]

n_verts, n_edges, n_tris = n, len(edge_ranks), len(tri_ranks)
print(f"Rips 2-complex (n={n}, r={r}): |V|={n_verts}, |E|={n_edges}, |T|={n_tris}")

# 2. Assemble oriented D1 (|V| x |E|) and D2 (|E| x |T|) as csc_array
# For D1: each edge e_j = (u, v) has boundary (-1)*[u] + (+1)*[v]
d1_rows = edges.ravel()
d1_cols = np.repeat(np.arange(n_edges), 2)
d1_vals = np.tile(np.array([-1, 1], dtype=np.int8), n_edges)
D1 = csc_array((d1_vals, (d1_rows, d1_cols)), shape=(n_verts, n_edges))

# For D2: index active edge ranks with an order-preserving MPHF
edge_mphf = perfect_hash(edge_ranks, arity=3, seed=42)
tri_face_global = comb_boundary_ranks(tri_ranks, k=3, order="colex")
d2_rows = edge_mphf(tri_face_global).ravel()
d2_cols = np.repeat(np.arange(n_tris), 3)
d2_vals = np.tile(np.array([1, -1, 1], dtype=np.int8), n_tris)
D2 = csc_array((d2_vals, (d2_rows, d2_cols)), shape=(n_edges, n_tris))

# 3. Verify sparse format and homology identity (D1 @ D2 has 0 non-zeros)
D1_D2 = D1 @ D2
D1_D2.eliminate_zeros()
print(f"D1: shape={D1.shape}, nnz={D1.nnz}, format={D1.format}")
print(f"D2: shape={D2.shape}, nnz={D2.nnz}, format={D2.format}")
print(f"Homology identity (D1 @ D2).nnz == {D1_D2.nnz}")
```

---

## Benchmarking Oriented Boundary Matrix Construction

To see where runtime is spent when assembling sparse boundary matrices $\partial_2 : C_2 \to C_1$ of shape `(|E|, |T|)`, we profile four implementations on a larger filtered complex ($n = 64$ vertices, $|E| = 320$ active edges, $|T| = 640$ active triangles, $3|T| = 1{,}920$ boundary face lookups):

1. **Python Loop + `rank_C2` + `np.searchsorted` (Baseline)**: Iterates over each triangle `(u, v, w)` in Python, computes three lexicographical edge ranks by hand, runs `np.searchsorted(E_sort, ...)` inside the loop, and maps through the inverse sort permutation `p[...]`.
2. **Python Loop + Tuple `dict` (`dict[tuple[int, int], int]`)**: Pre-indexes active edges in a Python hash table `{(u, v): i}` and loops over triangles in Python.
3. **Vectorized `comb_boundary_ranks` + `np.searchsorted`**: Replaces the Python triangle loop and hand-rolled `rank_C2` with a single Rust call `comb_boundary_ranks(tri_ranks, k=3, order="colex")`, then resolves local row indices in $O(|T| \log |E|)$ time via one vectorized `p[np.searchsorted(E_sort, face_ranks)]` call.
4. **Vectorized `comb_boundary_ranks` + `perfect_hash` (`MPHF`)**: Evaluates `comb_boundary_ranks` in Rust and maps global face ranks to local row indices in $O(|T|)$ worst-case time via `edge_mphf(face_ranks)` (shown both including one-time MPHF construction and with a pre-built MPHF reused across filtration steps).

```python exec="on" source="above" result="console"
import time
import numpy as np
from scipy.sparse import csc_array
from scipy.spatial.distance import pdist
from combin import comb_boundary_ranks, comb_to_rank, combs, perfect_hash, rank_to_comb

# Setup: Vietoris-Rips 2-complex on n = 64 points on a circle at radius r = 0.28
n, r = 64, 0.28
theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
X = np.column_stack([np.cos(theta), np.sin(theta)])

edge_lex_ranks = np.flatnonzero(pdist(X) <= 2.0 * r).astype(np.uint64)
edges = rank_to_comb(edge_lex_ranks, k=2, n=n, order="lex")
edge_colex_ranks = comb_to_rank(edges, order="colex")

all_tris = combs(n, 3, order="colex")
all_tri_ranks = np.arange(len(all_tris), dtype=np.uint64)
all_tri_faces = comb_boundary_ranks(all_tri_ranks, k=3, order="colex")
mask = np.all(np.isin(all_tri_faces, edge_colex_ranks), axis=1)
triangles = all_tris[mask]
tri_ranks = all_tri_ranks[mask]
E, T = len(edges), len(triangles)


def build_baseline_loop_searchsorted() -> csc_array:
    def rank_c2(i: int, j: int, nv: int) -> int:
        return int(nv * i - i * (i + 1) // 2 + j - i - 1)

    e_ranks = np.array([rank_c2(int(u), int(v), n) for u, v in edges], dtype=np.int64)
    p = np.argsort(e_ranks)
    e_sort = e_ranks[p]
    vals = np.zeros(3 * T, dtype=np.int8)
    rows = np.zeros(3 * T, dtype=np.int32)
    cols = np.zeros(3 * T, dtype=np.int32)
    for i, (u, v, w) in enumerate(triangles):
        ui, vi, wi = int(u), int(v), int(w)
        q = [rank_c2(ui, vi, n), rank_c2(ui, wi, n), rank_c2(vi, wi, n)]
        uv_i, uw_i, vw_i = np.searchsorted(e_sort, q)
        vals[3 * i], vals[3 * i + 1], vals[3 * i + 2] = 1, -1, 1
        rows[3 * i], rows[3 * i + 1], rows[3 * i + 2] = p[vw_i], p[uw_i], p[uv_i]
        cols[3 * i] = cols[3 * i + 1] = cols[3 * i + 2] = i
    return csc_array((vals, (rows, cols)), shape=(E, T))


def build_python_tuple_dict() -> csc_array:
    edge_dict = {(int(u), int(v)): idx for idx, (u, v) in enumerate(edges)}
    vals = np.tile(np.array([1, -1, 1], dtype=np.int8), T)
    cols = np.repeat(np.arange(T, dtype=np.int32), 3)
    rows = np.empty(3 * T, dtype=np.int32)
    for i, (u, v, w) in enumerate(triangles):
        ui, vi, wi = int(u), int(v), int(w)
        rows[3 * i] = edge_dict[(vi, wi)]
        rows[3 * i + 1] = edge_dict[(ui, wi)]
        rows[3 * i + 2] = edge_dict[(ui, vi)]
    return csc_array((vals, (rows, cols)), shape=(E, T))


def build_vec_searchsorted() -> csc_array:
    p = np.argsort(edge_colex_ranks)
    e_sort = edge_colex_ranks[p]
    faces = comb_boundary_ranks(tri_ranks, k=3, order="colex")
    rows = p[np.searchsorted(e_sort, faces.ravel())]
    cols = np.repeat(np.arange(T, dtype=np.int32), 3)
    vals = np.tile(np.array([1, -1, 1], dtype=np.int8), T)
    return csc_array((vals, (rows, cols)), shape=(E, T))


edge_mphf = perfect_hash(edge_colex_ranks, arity=3, seed=42)


def build_vec_mphf(precomputed_mphf=None) -> csc_array:
    mphf = precomputed_mphf or perfect_hash(edge_colex_ranks, arity=3, seed=42)
    faces = comb_boundary_ranks(tri_ranks, k=3, order="colex")
    rows = mphf(faces).ravel()
    cols = np.repeat(np.arange(T, dtype=np.int32), 3)
    vals = np.tile(np.array([1, -1, 1], dtype=np.int8), T)
    return csc_array((vals, (rows, cols)), shape=(E, T))


# Benchmark each method (median of 15 runs) and verify identical CSC output
D_ref = build_vec_searchsorted()
benchmarks = [
    ("1. Python loop + rank_C2 + searchsorted", build_baseline_loop_searchsorted),
    ("2. Python loop + dict[(u, v)]", build_python_tuple_dict),
    ("3. Vectorized comb_boundary_ranks + searchsorted", build_vec_searchsorted),
    (
        "4a. Vectorized comb_boundary_ranks + MPHF (build+eval)",
        lambda: build_vec_mphf(None),
    ),
    (
        "4b. Vectorized comb_boundary_ranks + MPHF (eval only)",
        lambda: build_vec_mphf(edge_mphf),
    ),
]

print(f"Benchmark on |E|={E} edges, |T|={T} triangles ({3 * T} boundary non-zeros):\n")
base_ms = 0.0
for idx, (label, fn) in enumerate(benchmarks):
    D_out = fn()
    assert (D_ref != D_out).nnz == 0
    times = []
    for _ in range(15):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1e3)
    med_ms = float(np.median(times))
    if idx == 0:
        base_ms = med_ms
    speedup = base_ms / med_ms
    print(f"  {label:<54s}: {med_ms:6.2f} ms  ({speedup:5.1f}x)")
```

!!! tip "Vectorized coboundary matrices via CSC–CSR duality"
    In the baseline inspiration code, computing the coboundary operator $\delta^{k-2} : C^{k-2} \to C^{k-1}$ converted the sparse matrix to a dense array (`csc_matrix(np.flipud(np.fliplr(D.A)).T)`), which allocates $O(N_{k-1} \cdot N_k)$ dense memory. Because the coboundary matrix is the transpose $\delta^{k-2} = \partial_{k-1}^T$ (or anti-transpose $J \partial_{k-1}^T J$ when reversing the filtration ordering for cohomology), calling `D.T` on a `csc_array` returns a `csr_array` in **$O(1)$ time with zero data copies**, and reversing row/column indices to match reverse filtration order is an in-place index transformation `rows_rev = (E - 1) - rows` and `cols_rev = (T - 1) - cols` before constructing `csc_array`!

[^1]: Ulrich Bauer, "Ripser: efficient computation of Vietoris–Rips persistence barcodes," *Journal of Applied and Computational Topology* 5: 391–423, 2021; Herbert Edelsbrunner and John L. Harer, *Computational Topology: An Introduction*, American Mathematical Society, 2010.
