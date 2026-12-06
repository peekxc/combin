# Simplicial

An abstract [**$(k - 1)$-simplex**](https://en.wikipedia.org/wiki/Simplex) on a vertex set $V$ is a non-empty $k$-element subset of vertices. The [**simplicial boundary operator**](https://en.wikipedia.org/wiki/Simplicial_homology#Boundaries_and_cycles) $\partial_{k-1}$ maps each oriented $(k - 1)$-simplex $\sigma = [c_0, c_1, \dots, c_{k-1}]$ to the alternating sum of its $k$ codimension-1 faces[^1]:

$$
\partial_{k-1}([c_0, c_1, \dots, c_{k-1}]) = \sum_{i=0}^{k-1} (-1)^i \, [c_0, \dots, \hat{c}_i, \dots, c_{k-1}].
$$

Labeling an $n$-vertex set $V$ by $0 < 1 < \dots < n - 1$ induces a canonical orientation on every $(k - 1)$-simplex and identifies it with a $k$-combination $0 \le c_0 < c_1 < \dots < c_{k-1} < n$ in [Combinations](../sets/combinations.md). Because combinadic ranks index both $(k - 1)$-simplices and their $(k - 2)$-faces, boundary face ranks can be evaluated directly in rank space without materializing intermediate vertex tuples.

=== "Colexicographical"

    ```python exec="on" source="above" result="console"
    from combin import comb_boundary_ranks, comb_rank, comb_unrank

    simplex = [1, 3, 4, 6]
    r = int(comb_rank(simplex, order="colex")[0])
    face_ranks = comb_boundary_ranks(r, k=4, order="colex")
    print(f"Simplex {simplex} (colex rank {r}) boundary faces:")
    for i, fr in enumerate(face_ranks):
        sign = "+" if i % 2 == 0 else "-"
        print(f"  face {i} ({sign}1): rank = {fr:2d} -> {comb_unrank(int(fr), 3)}")
    ```

=== "Lexicographical"

    ```python exec="on" source="above" result="console"
    from combin import comb_boundary_ranks, comb_rank, comb_unrank

    simplex, n = [1, 3, 4, 6], 7
    r = int(comb_rank(simplex, n=n, order="lex")[0])
    face_ranks = comb_boundary_ranks(r, k=4, n=n, order="lex")
    print(f"Simplex {simplex} (lex rank {r}, n={n}) boundary faces:")
    for i, fr in enumerate(face_ranks):
        sign = "+" if i % 2 == 0 else "-"
        fv = comb_unrank(int(fr), k=3, n=n, order="lex")
        print(f"  face {i} ({sign}1): rank = {fr:2d} -> {fv}")
    ```

Evaluating boundary faces directly in combinadic rank space avoids materializing intermediate vertex tuples and eliminates explicit simplex-to-face pointer graphs when building [sparse simplicial complexes](../applications/sparse_complexes.md), [discrete exterior calculus](https://en.wikipedia.org/wiki/Discrete_exterior_calculus) differential operators, and [Hodge Laplacians](https://en.wikipedia.org/wiki/Discrete_Laplace_operator)[^1].

## Rank-Space Simplicial Boundary Operator

For an oriented $(k - 1)$-simplex $\sigma = [c_0, \dots, c_{k-1}]$ with colexicographical rank $r = \sum_{j=0}^{k-1} \binom{c_j}{j + 1}$, deleting vertex $c_i$ keeps $c_0, \dots, c_{i-1}$ at columns $1, \dots, i$ and shifts $c_{i+1}, \dots, c_{k-1}$ down to columns $i + 1, \dots, k - 1$. This additive split computes all $k$ boundary face ranks in a single unranking pass[^1]:

$$
\begin{aligned}
\hat{\sigma}_i &= [c_0, \dots, \hat{c}_i, \dots, c_{k-1}] && \text{(codimension-1 face)} \\
\operatorname{rank}_{\text{colex}}(\hat{\sigma}_i) &= \underbrace{\sum_{j=0}^{i-1} \binom{c_j}{j + 1}}_{\text{idx\_below}} + \underbrace{\sum_{j=i+1}^{k-1} \binom{c_j}{j}}_{\text{idx\_above}} && \text{(colex face rank)} \\
\partial_{k-2} \circ \partial_{k-1} &= 0 && \text{(fundamental homology identity)}
\end{aligned}
$$

| Name | Operation | Function |
| :--- | :--- | :--- |
| **Boundary** | $\operatorname{rank}(\sigma) \mapsto \big(\operatorname{rank}(\hat{\sigma}_0), \dots, \operatorname{rank}(\hat{\sigma}_{k-1})\big)$ | [`comb_boundary_ranks`][combin.combinatorial.comb_boundary_ranks] |

Unranking a colexicographical rank $r$ from $i = k - 1$ down to $0$ tracks $\text{idx\_below} = \sum_{j=0}^{i-1} \binom{c_j}{j+1}$ as the running remainder while accumulating $\text{idx\_above} += \binom{c_i}{i}$. This produces all $k$ face ranks in one $O(k)$ pass; passing `order="lex"` and `n` performs the analogous pass in lexicographical rank space.

```python exec="true" html="true"
from docs._viz import svg_simplex_boundary_decomp

print(svg_simplex_boundary_decomp((1, 3, 4, 6)))
```

[^1]: Ulrich Bauer, "Ripser: efficient computation of Vietoris–Rips persistence barcodes," *Journal of Applied and Computational Topology* 5: 391–423, 2021.
