# Minimal Perfect Hashing

Given a static ordered sequence of $N$ distinct keys $S = (s_0, s_1, \dots, s_{N-1})$ drawn from a large universe $\mathbb{U}$ ($N \ll |\mathbb{U}|$), a **perfect hash function** maps $S$ into a table of size $M \ge N$ without collisions. It is **minimal** when $M = N$ (mapping $S$ bijectively onto $\{0, 1, \dots, N - 1\}$ with zero wasted slots), and **order-preserving** when each key maps to its exact index in $S$[^1][^2]:

$$ \operatorname{mphf}(s_i) = i \qquad \text{for all } i \in \{0, 1, \dots, N - 1\} $$

`combin.hashing` constructs order-preserving Minimal Perfect Hash Functions ([`MPHF`][combin.hashing.MPHF]) via [`perfect_hash`][combin.hashing.perfect_hash] using linear-time random hypergraph peeling in Rust.

```python exec="true" html="true" source="above"
from combin import perfect_hash
from docs._viz import svg_mphf_peeling  # markdown-exec: hide

keys = [14, 38, 107, 256, 411]
mphf = perfect_hash(keys, arity=2, seed=4)
print(svg_mphf_peeling(keys, mphf))  # markdown-exec: hide
```

In the diagram above ($N = 5$ keys, $M = 11$ vertices, `arity=2`), two independent [universal hash functions](lcg.md) $h_0, h_1 : \mathbb{U} \to \{0, \dots, M - 1\}$ map each key $s_i$ to an edge $(h_0(s_i), h_1(s_i))$ connecting two cells in the lookup table $g[0\dots M-1]$. Because the resulting graph has no cycles, vertex weights $g[v] \in \{0, \dots, N - 1\}$ can be assigned in a single pass so that the modular sum of every edge's endpoints equals the key's target index $i$:

$$ \operatorname{mphf}(x) = \big(g[h_0(x)] + g[h_1(x)]\big) \bmod N $$

---

## Solving the Incidence System by Hypergraph Peeling

More generally, choosing `arity` $r \in \{2, 3\}$ and $r$ universal hash functions $h_0, \dots, h_{r-1} : \mathbb{U} \to \{0, \dots, M - 1\}$ defines an $r$-uniform hypergraph $\mathcal{G} = (V, E)$ on $|V| = M$ vertices with $|E| = N$ hyperedges $e_i = (h_0(s_i), \dots, h_{r-1}(s_i))$. Finding an order-preserving MPHF is equivalent to solving the sparse $N \times M$ binary incidence system $H g \equiv b \pmod N$, where row $i$ of $H$ has ones at columns $e_i$ and $b_i = i$:

$$ \sum_{j=0}^{r-1} g\big[h_j(s_i)\big] \equiv i \pmod N \qquad \text{for all } i \in \{0, 1, \dots, N - 1\} $$

Rather than solving $H g = b$ with $O(N^3)$ Gaussian elimination, **hypergraph peeling** permutes $H$ into an upper-triangular matrix in $O(N + M)$ time whenever $\mathcal{G}$ has an empty **2-core** (the maximal sub-hypergraph in which every vertex has degree $\ge 2$):

1. **Peeling phase**: Locate any vertex $v$ of degree $1$. Because $v$ participates in only a single remaining hyperedge $e_i$, push $(i, v)$ onto a stack and remove $e_i$ from the hypergraph, decrementing the degrees of all other vertices in $e_i$.
2. **Assignment phase**: If all $N$ edges are peeled, initialize $g[0\dots M-1] \leftarrow 0$ and pop $(i, v)$ in reverse peeling order. When $(i, v)$ is popped, every other vertex $u \in e_i \setminus \{v\}$ has already been assigned (or is an unconstrained root with $g[u] = 0$), so $g[v]$ is uniquely determined by back-substitution:

$$ g[v] = \left( i - \sum_{u \in e_i \setminus \{v\}} g[u] \right) \bmod N $$

```
Algorithm: Mphf::build (Zero-Allocation XOR Hypergraph Peeling)
────────────────────────────────────────────────────────────────────────────────
Input: distinct keys S = (s_0, ..., s_{N-1}), arity r ∈ {2, 3}, ratio γ, max tries
Output: vertex table g[0..M-1] ∈ {0, ..., N - 1}^M and LCG hashes h_0, ..., h_{r-1}

1. Set vertex count M ← max(⌈γ · N⌉, N + r)
   (default γ = 2.09 for r = 2 [CHM92], γ = 1.25 for r = 3 [MWHC96/BDZ])
2. For attempt = 0, 1, ..., n_tries - 1:
   a. Sample r independent LCG universal hashes h_0, ..., h_{r-1} : U → {0, ..., M - 1}
   b. Zero-initialize flat arrays degree[0..M-1] ← 0 and edge_xor[0..M-1] ← 0
   c. Insert hyperedges:
        for i = 0 to N - 1:
            e_i ← (h_0(s_i), ..., h_{r-1}(s_i))
            if e_i contains duplicate vertices: abort attempt
            for v in e_i:
                degree[v] ← degree[v] + 1
                edge_xor[v] ← edge_xor[v] ⊕ i
   d. Peel degree-1 vertices via flat queue:
        queue ← [v ∈ {0, ..., M - 1} : degree[v] = 1]
        peel_stack ← []
        while queue is not empty:
            pop v from queue
            if degree[v] ≠ 1: continue
            i ← edge_xor[v]                    (sole remaining incident edge index)
            push (i, v) onto peel_stack
            for u in e_i:
                degree[u] ← degree[u] - 1
                edge_xor[u] ← edge_xor[u] ⊕ i  (cancel edge i via bitwise XOR)
                if degree[u] = 1: push u onto queue
   e. If |peel_stack| = N:
        g[0..M-1] ← 0
        for (i, v) popped in reverse order from peel_stack:
            g[v] ← (i - ∑_{u ∈ e_i \ {v}} g[u]) mod N
        return MPHF(g, [h_0, ..., h_{r-1}])
```

??? info "Eliminating adjacency lists with the XOR representation"
    Storing a variable-length list of incident edges at each vertex (`Vec<Vec<usize>>`) requires $M$ heap allocations and pointer chasing during peeling. Because $i \oplus i = 0$, `combin-core` instead maintains a single integer `edge_xor[v]` per vertex holding the bitwise XOR of all currently unpeeled incident edge indices[^3]. Whenever `degree[v] == 1`, `edge_xor[v]` directly equals the sole remaining edge index $i$, and removing edge $i$ from neighbor $u$ is a single XOR instruction `edge_xor[u] ^= i`.

---

## Choosing Hypergraph Arity ($r = 2$ vs. $r = 3$) and Exporting Expressions

In random hypergraph theory, the critical vertex-to-edge threshold $\gamma_r^* = M / N$ above which an $r$-uniform hypergraph is peelable with positive probability drops sharply from $r = 2$ to $r = 3$:

| `arity` | Construction | Peeling Threshold $\gamma_r^*$ | Default Table Size $M$ | Lookups / Query |
| :--- | :--- | :--- | :--- | :--- |
| `arity=2` | 2-graph forest (Czech–Havas–Majewski 1992[^1]) | $c_2 \approx 2.09$ | $\lceil 2.09 N \rceil$ | $2$ |
| `arity=3` | 3-uniform hypergraph (Majewski et al. 1996[^2] / BDZ[^3]) | $c_3 \approx 1.23$ | $\lceil 1.25 N \rceil$ | $3$ |

- Use **`arity=2`** when minimizing memory accesses per lookup ($2$ array reads) is most important or when exporting compact closed-form expressions via [`MPHF.expression`][combin.hashing.MPHF.expression].
- Use **`arity=3`** when reducing the lookup table footprint by $\sim 40\%$ ($1.25 N$ vs. $2.09 N$ words) or achieving single-attempt construction is preferred.
- Passing a 2D array of shape `(N, k)` to [`perfect_hash`][combin.hashing.perfect_hash] automatically hashes each $k$-tuple row via [`tuple_hash`][combin.hashing.tuple_hash] before peeling.

```python exec="on" source="above" result="console"
import numpy as np
from combin import perfect_hash

rng = np.random.default_rng(1234)
keys = np.sort(rng.choice(100_000, size=500, replace=False)).astype(np.uint64)

for arity in (2, 3):
    mphf = perfect_hash(keys, arity=arity, seed=42)
    assert np.array_equal(mphf(keys), np.arange(500, dtype=np.uint64))
    ratio = mphf.table_size / len(keys)
    print(f"arity={arity}: M={mphf.table_size} ({ratio:.2f}N)")
    print("  expression:", mphf.expression())

# Direct 2D tuple keys (e.g., 4 distinct 3D grid coordinates)
coords = np.array([[0, 0, 1], [0, 2, 5], [1, 4, 9], [3, 7, 2]], dtype=np.int64)
coord_mphf = perfect_hash(coords, arity=2, seed=7)
print("2D tuple MPHF ranks:", coord_mphf(coords))

# String and generic Hashable keys (hashed to 61-bit fingerprints)
words = ["computation", "recursion", "iteration", "complexity", "hashing"]
word_mphf = perfect_hash(words, arity=2, seed=42)
print("String MPHF ranks:  ", word_mphf(words))
```

[^1]: Zbigniew J. Czech, George Havas, and Bohdan S. Majewski, "An optimal algorithm for generating minimal perfect hash functions," *Information Processing Letters* 43(5): 257–264, 1992.
[^2]: Bohdan S. Majewski, Nicholas C. Wormald, George Havas, and Zbigniew J. Czech, "A family of perfect hashing methods," *The Computer Journal* 39(6): 547–554, 1996.
[^3]: Fabiano C. Botelho, Rasmus Pagh, and Nivio Ziviani, "Simple and space-efficient minimal perfect hash functions," *Algorithms and Data Structures (WADS 2007)*, Lecture Notes in Computer Science, Vol. 4619, pp. 139–150, Springer, 2007.
