# Dynamic Connectivity

In **dynamic graph connectivity**, an undirected graph $G = (V, E)$ on a fixed vertex set $V = \{0, 1, \dots, n - 1\}$ undergoes an online sequence of edge insertions and edge deletions while answering pairwise reachability queries $\operatorname{connected}(u, v)$[^1][^2].

`combin.connectivity` exposes four standalone Rust-backed data structures covering the hierarchy of dynamic connectivity problems, culminating in the unified [`DynamicGraph`][combin.connectivity.DynamicGraph] engine:

| Class | Regime | Operations | Underlying Mechanism |
| :--- | :--- | :--- | :--- |
| [`DisjointSet`][combin.connectivity.DisjointSet] | Incremental + Rollback | `union`, `find`, `connected`, `snapshot`, `rollback` | Single-array signed-root Union–Find ($O(\log n)$) with $O(1)$ rollback stack |
| [`RandomizedCutset`][combin.connectivity.RandomizedCutset] | $\mathbb{F}_2$ Cutset $\ell_0$-Sampler | `insert_edge`, `delete_edge`, `toggle_edge`, `sample_cut_edge` | Kapron–King–Mountjoy (KKM13) XOR sketch over 2-combination edge ranks[^1] |
| [`EulerTourTree`][combin.connectivity.EulerTourTree] | Dynamic Forest ($F \subseteq G$) | `link`, `cut`, `reroot`, `connected`, `component_size` | Flat-arena implicit Treap over Euler tours with bottom-up XOR sketch aggregation[^3] |
| [`DynamicGraph`][combin.connectivity.DynamicGraph] | Fully Dynamic Graph | `insert_edge`, `delete_edge`, `connected` (`"las_vegas"`, `"monte_carlo"`, `"exact"`) | Spanning forest `EulerTourTree` + non-tree `RandomizedCutset` replacement search |

```python exec="on" source="above" result="console"
import numpy as np
from combin import DisjointSet, DynamicGraph, EulerTourTree, RandomizedCutset

# 1. Fully dynamic graph on 6 vertices: two triangles {0,1,2} and {3,4,5}
# connected by two bridges (1, 4) and (2, 3)
g = DynamicGraph(6, mode="las_vegas", num_trials=8, seed=42)
edges = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (1, 4), (2, 3)]
g.insert_batch(edges)
print(f"Initial: comps={g.num_components}, connected(0,5)={g.connected(0, 5)}")

# Delete bridge (1, 4); bridge (2, 3) replaces it in the spanning forest
g.delete_edge(1, 4)
print(f"Del (1,4): comps={g.num_components}, connected(0,5)={g.connected(0, 5)}")

# Delete remaining bridge (2, 3); graph splits into 2 components of size 3
g.delete_edge(2, 3)
print(f"Del (2,3): comps={g.num_components}, connected(0,5)={g.connected(0, 5)}")
```

---

## Incremental Connectivity and Rollback (`DisjointSet`)

When edges are only inserted (or when edge deletions follow a Last-In-First-Out stack discipline, as in offline divide-and-conquer over edge lifetimes), [`DisjointSet`][combin.connectivity.DisjointSet] maintains connected components in a single flat signed integer array `parent_or_size` of length $n$:

$$
\text{parent\_or\_size}[u] =
\begin{cases}
-|C_u|, & \text{if } u \text{ is a component root of cardinality } |C_u|, \\
p_u \ge 0, & \text{if } u \text{ is a child of parent vertex } p_u .
\end{cases}
$$

Merging smaller roots into larger roots bounds every tree depth by $\lfloor \log_2 n \rfloor$ without mutating ancestor pointers during `find(u)`. As a result, each [`union`][combin.connectivity.DisjointSet.union] modifies only two array entries, allowing [`snapshot`][combin.connectivity.DisjointSet.snapshot] and [`rollback`][combin.connectivity.DisjointSet.rollback] to revert any sequence of edge merges in $O(1)$ time per undone merge:

```python exec="on" source="above" result="console"
from combin import DisjointSet

dsu = DisjointSet(6)
dsu.union_batch([[0, 1], [1, 2], [3, 4]])
snap = dsu.snapshot()
print("Before bridge: comps =", dsu.num_components, "labels =", dsu.component_labels())

dsu.union(2, 3)
print("After  bridge: comps =", dsu.num_components, "conn(0,4) =", dsu.connected(0, 4))

dsu.rollback(snap)
print("After rollback: comps =", dsu.num_components, "conn(0,4) =", dsu.connected(0, 4))
```

---

## XOR Boundary Cancellation (`RandomizedCutset`)

Deleting a spanning-tree edge $e \in F$ splits a component tree $T$ into two subtrees $T_1$ and $T_2$. Reconnecting $T_1$ and $T_2$ requires finding a **replacement edge** in the cutset $\partial(T_1) = \big\{\{u, v\} \in E \setminus F : |\{u, v\} \cap T_1| = 1\big\}$ without scanning all incident edges of $T_1$.

The **Kapron–King–Mountjoy (KKM13)** randomized cutset structure[^1] exploits the fact that the boundary operator over $\mathbb{F}_2$ (bitwise XOR) automatically cancels internal edges:

1. **Combinadic Edge Encoding**: Every undirected edge $e = \{u, v\}$ ($0 \le u < v < n$) is assigned its 1-based colexicographical [2-combination](sets/combinations.md) rank and a 64-bit SplitMix64 collision checksum tag:

   $$ \tilde{r}_e = \binom{v}{2} + u + 1 \in \left[1, \binom{n}{2}\right], \qquad \tau_e = \operatorname{splitmix64}(\tilde{r}_e \oplus \gamma_{64}) $$

2. **Internal Edge Cancellation**: When edge $e = \{u, v\}$ is inserted, $(\tilde{r}_e, \tau_e)$ is XORed into the vertex sketches of both $u$ and $v$. Summing vertex sketches over any vertex subset $S \subset V$ via bitwise XOR causes every internal edge $\{u, v\} \subseteq S$ to appear **twice** and cancel out ($\tilde{r}_e \oplus \tilde{r}_e = 0$), leaving only the cut edges $\partial(S)$:

   $$ \bigoplus_{u \in S} \text{sketch}(u) = \bigoplus_{e \in \partial(S)} (\tilde{r}_e,\; \tau_e) $$

3. **Dyadic Geometric Subsampling**: When $|\partial(S)| = k > 1$, the top-level sum XORs $k$ edges together. To isolate a single cut edge, each of $R$ independent hash trials hashes $\tilde{r}_e$ to a geometric level $\ell_{\max} = \operatorname{ctz}(\operatorname{splitmix64}(\tilde{r}_e \oplus \text{seed}_t)) \in [0, L)$ and XORs $(\tilde{r}_e, \tau_e)$ into levels $0 \dots \ell_{\max}$. At level $\ell \approx \lceil \log_2 k \rceil$, each cut edge survives with probability $2^{-\ell} \approx 1 / k$, so a single edge survives alone with probability $\ge 1 / e \approx 0.368$ per trial. Any cell `(sum_id, sum_tag)` satisfying $\operatorname{splitmix64}(\text{sum\_id} \oplus \gamma_{64}) == \text{sum\_tag}$ decodes in $O(1)$ time via 2-combination unranking to a candidate cut edge $(u, v)$:

```python exec="on" source="above" result="console"
from combin import RandomizedCutset

cutset = RandomizedCutset(6, num_trials=8, seed=42)
# Insert triangle (0,1), (1,2), (0,2) inside S = {0, 1, 2}
# and two crossing edges (1, 4), (2, 5)
for u, v in [(0, 1), (1, 2), (0, 2), (1, 4), (2, 5)]:
    cutset.insert_edge(u, v)

# Internal triangle edges cancel in S = {0, 1, 2}; only cut edges are sampled!
edge1 = cutset.sample_cut_edge([0, 1, 2])
print("First sampled cut edge from S={0,1,2}: ", edge1)
cutset.delete_edge(*edge1)

edge2 = cutset.sample_cut_edge([0, 1, 2])
print("Second sampled cut edge from S={0,1,2}:", edge2)
cutset.delete_edge(*edge2)

print("Cut sample after removing all bridges: ", cutset.sample_cut_edge([0, 1, 2]))
```

---

## Dynamic Forests (`EulerTourTree`) and `DynamicGraph` Modes

To obtain the subset XOR sketch $\bigoplus_{u \in T_1} \text{sketch}(u)$ in $O(1)$ time immediately after cutting a spanning-tree edge, [`EulerTourTree`][combin.connectivity.EulerTourTree] linearizes each spanning tree $T$ into its Euler tour cycle (storing a vertex node for each $u \in V$ and two directed dart nodes $(u \to v), (v \to u)$ for each tree edge) inside a flat-arena implicit Treap[^3].

Because deleting a tree edge excises a contiguous interval from the Euler tour via two Treap `split`s and one `join` in $O(\log n)$ time, maintaining the associative XOR sum of vertex sketches at each Treap node means the root of $T_1$ **always holds $\bigoplus_{u \in T_1} \text{sketch}(u)$**:

```
Algorithm: DynamicGraph::delete_edge (ET-Tree Cut + Cutset Replacement Search)
────────────────────────────────────────────────────────────────────────────────
Input: undirected edge {u, v} in DynamicGraph G = (V, E)

1. Non-tree fast path:
     if {u, v} ∈ E \ F (non-tree edge):
         remove {u, v} from E \ F
         toggle r_e out of u and v in the EulerTourTree vertex sketches (O(log n))
         return true
2. Cut spanning-tree edge in EulerTourTree:
     if {u, v} ∉ F: return false
     ett.cut(u, v)                              (splits tree T into T_u and T_v in O(log n))
     let T_1 be the smaller of {T_u, T_v} (|T_1| ≤ |T| / 2)
3. Query aggregated RandomizedCutset sketch at the root of T_1 (if mode != "exact"):
     sketch_T1 ← ett.component_sketch(T_1)      (O(1) read at T_1's Treap root)
     for candidate (x, y) decoded from single-edge cells of sketch_T1:
         if {x, y} ∈ E \ F and |{x, y} ∩ T_1| = 1:
             promote {x, y} from E \ F into F via ett.link(x, y)
             return true
4. Deterministic fallback (if mode in {"las_vegas", "exact"} and no candidate found):
     scan non-tree edges incident to vertices w ∈ T_1 for any {w, z} with z ∉ T_1
     if found: promote {w, z} into F via ett.link(w, z)
     return true
```

[`DynamicGraph`][combin.connectivity.DynamicGraph] supports three replacement-edge strategies selectable at instantiation via `mode`:
- **`mode="las_vegas"` (default)**: Queries the $O(1)$ root XOR sketch of $T_1$ first and falls back to an exact non-tree adjacency check over the smaller subtree $T_1$ only if all $R$ hash trials collide, guaranteeing **100% exact connectivity** with randomized cutset acceleration.
- **`mode="monte_carlo"`**: Pure KKM13 randomized cutset lookup from the Euler Tour Tree's aggregated XOR sketch without fallback scanning.
- **`mode="exact"`**: Deterministic replacement-edge search over the smaller component $T_1$ ($|T_1| \le |T_2|$) without maintaining XOR cutset sketches.

[^1]: Bruce M. Kapron, Valerie King, and Ben Mountjoy, "Dynamic graph connectivity in polylogarithmic worst case time," *Proceedings of the Twenty-Fourth Annual ACM-SIAM Symposium on Discrete Algorithms (SODA)*, pp. 1131–1142, 2013.
[^2]: Jacob Holm, Kristian de Lichtenberg, and Mikkel Thorup, "Poly-logarithmic deterministic fully-dynamic algorithms for connectivity, minimum spanning tree, 2-edge, and biconnectivity," *Journal of the ACM* 48(4): 723–760, 2001.
[^3]: Monika R. Henzinger and Valerie King, "Randomized fully dynamic graph algorithms with polylogarithmic time per operation," *Journal of the ACM* 46(4): 502–516, 1999.
