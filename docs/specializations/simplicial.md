# Simplicial

An abstract [**$(k - 1)$-simplex**](https://en.wikipedia.org/wiki/Simplex) on a vertex set $V$ is a non-empty $k$-element subset of vertices, and the [**simplicial boundary operator**](https://en.wikipedia.org/wiki/Simplicial_homology#Boundaries_and_cycles) $\partial_{k-1}$ maps each oriented $(k - 1)$-simplex $\sigma = [c_0, c_1, \dots, c_{k-1}]$ to the alternating formal sum of its $k$ codimension-1 faces[^1]:

$$
\partial_{k-1}([c_0, c_1, \dots, c_{k-1}]) = \sum_{i=0}^{k-1} (-1)^i \, [c_0, \dots, \hat{c}_i, \dots, c_{k-1}].
$$

Indexing an $n$-vertex set by $\{0, 1, \dots, n - 1\}$ identifies every oriented $(k - 1)$-simplex with a $k$-combination $0 \le c_0 < c_1 < \dots < c_{k-1} < n$ in [Combinations](../sets/combinations.md), allowing [`comb_boundary_ranks`][combin.combinatorial.comb_boundary_ranks] to map a $(k - 1)$-simplex rank directly to the $k$ combinadic ranks of its boundary faces.

```python exec="on" source="above" result="console"
from combin import comb_boundary_ranks, rank_to_comb

# Tetrahedron [1, 3, 4, 6] has colex rank 22
simplex_rank = 22
vertices = rank_to_comb(simplex_rank, k=4, order="colex")
face_ranks = comb_boundary_ranks(simplex_rank, k=4, order="colex")
print(f"3-simplex (rank {simplex_rank}): vertices = {vertices}")
for i, fr in enumerate(face_ranks):
    sign = "+" if i % 2 == 0 else "-"
    face_v = rank_to_comb(int(fr), k=3, order="colex")
    print(f"  face {i} ({sign}1): rank = {fr:2d} -> vertices = {face_v}")
```

Evaluating boundary faces directly in combinadic rank space avoids materializing intermediate vertex tuples and eliminates explicit simplex-to-face pointer graphs when building [sparse simplicial complexes](../applications/sparse_complexes.md), [discrete exterior calculus](https://en.wikipedia.org/wiki/Discrete_exterior_calculus) differential operators, and [Hodge Laplacians](https://en.wikipedia.org/wiki/Discrete_Laplace_operator)[^1].

## Rank-Space Simplicial Boundary Operator

For an oriented $(k - 1)$-simplex $\sigma = [c_0, c_1, \dots, c_{k-1}]$ with colexicographical rank $r = \sum_{j=0}^{k-1} \binom{c_j}{j + 1}$, deleting vertex $c_i$ leaves vertices $c_0, \dots, c_{i-1}$ at binomial positions $1, \dots, i$ and shifts vertices $c_{i+1}, \dots, c_{k-1}$ down by one column to $i + 1, \dots, k - 1$. This additive decomposition lets the [enumerated set abstraction](../index.md#enumerated-set-abstraction) compute all $k$ boundary face ranks during a single unranking pass[^1]:

$$
\begin{aligned}
\hat{\sigma}_i &= [c_0, \dots, \hat{c}_i, \dots, c_{k-1}] && \text{(codimension-1 face)} \\
\operatorname{rank}_{\text{colex}}(\hat{\sigma}_i) &= \underbrace{\sum_{j=0}^{i-1} \binom{c_j}{j + 1}}_{\text{idx\_below}} + \underbrace{\sum_{j=i+1}^{k-1} \binom{c_j}{j}}_{\text{idx\_above}} && \text{(colex face rank)} \\
\partial_{k-2} \circ \partial_{k-1} &= 0 && \text{(fundamental homology identity)}
\end{aligned}
$$

In [`comb_boundary_ranks`][combin.combinatorial.comb_boundary_ranks] with `order="colex"`, unranking $r$ from $i = k - 1$ down to $0$ naturally tracks the remainder $\text{idx\_below} = \sum_{j=0}^{i-1} \binom{c_j}{j+1}$ at each step; accumulating $\text{idx\_above} += \binom{c_i}{i}$ simultaneously yields all $k$ face ranks without materializing or re-ranking individual faces. Passing `order="lex"` and the ambient vertex count `n` analogously computes the $k$ lexicographical face ranks in $\{0, \dots, \binom{n}{k-1} - 1\}$.

[^1]: Ulrich Bauer, "Ripser: efficient computation of Vietoris–Rips persistence barcodes," *Journal of Applied and Computational Topology* 5: 391–423, 2021.
