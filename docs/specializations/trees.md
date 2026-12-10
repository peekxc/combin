# Trees

--8<-- "docs/_includes/attribution.html"

A **labeled tree** on $n$ vertices is a connected, acyclic undirected graph with $n - 1$ edges. Its [**Prüfer sequence**](https://en.wikipedia.org/wiki/Pr%C3%BCfer_sequence) (introduced by Heinz Prüfer in 1918) is the unique $(n - 2)$-tuple obtained by repeatedly pruning the largest-labeled leaf and recording its neighbor[^1]:

$$
p = (p_0, p_1, \dots, p_{n-3}) \in \{0, 1, \dots, n - 1\}^{n-2}.
$$

By [Cayley's formula](https://en.wikipedia.org/wiki/Cayley%27s_formula), there are $n^{n - 2}$ labeled trees on $n \ge 2$ vertices, and positional base-$n$ arithmetic maps all $n^{n-2}$ Prüfer sequences bijectively to lexicographical ranks $r \in \{0, 1, \dots, n^{n-2} - 1\}$.

=== "Lexicographical"

    ```python exec="on" source="above" result="console"
    from combin import (
        pruefer_count,
        pruefer_rank,
        pruefer_to_tree,
        pruefer_unrank,
        tree_check,
        tree_to_pruefer,
    )

    n = 5
    print(f"Total labeled trees on {n} vertices: {pruefer_count(n)}")

    # Unrank tree #42 on 5 vertices (0..4) via its 0-based Prüfer code
    code = pruefer_unrank(42, n=5)
    edges = pruefer_to_tree(code)
    print("Prüfer sequence at rank 42:", code, "-> rank:", pruefer_rank(code))
    print("Decoded tree edges (0-based):\n", edges)
    print(f"Valid tree? {tree_check(edges)}, encoded: {tree_to_pruefer(edges)}")
    ```

=== "Views"

    ```python exec="on" source="above" result="console"
    from combin import PrueferSequences

    view = PrueferSequences(5, batch_size=32)
    print(f"Total trees: {len(view)}, code #42: {view[42]}")
    print("Tree #42 edges:\n", view.tree(42))
    print("Batch shapes:", [b.shape for b in view.batched()])
    ```

Prüfer sequences provide a constructive bijection between spanning trees of the complete graph $K_n$ and base-$n$ words of length $n - 2$, enabling uniform random tree generation, degree-constrained spanning tree enumeration, and verification of tree invariants in network reliability and phylogenetic modeling[^1].

## Base-$n$ Ranking and Prüfer–Tree Bijection

Because the space of 0-based Prüfer sequences on $n \ge 3$ vertices is the homogeneous [Cartesian product](../sets/product.md) $[0, n)^{n-2}$, base-$n$ positional numerals implement the [indexed family abstraction](../sets/index.md#indexed-family-abstraction) over labeled trees[^1]:

$$
\begin{aligned}
N &= \lvert \mathcal{T}_n \rvert = n^{n - 2} && \text{(Cayley's formula)} \\
\operatorname{rank}_{\text{lex}}(p) &= \sum_{i=0}^{n-3} p_i \, n^{n - 3 - i} \in \{0, \dots, n^{n-2} - 1\} && \text{(base-}n\text{ rank)} \\
p_i &= \left\lfloor \frac{r}{n^{n - 3 - i}} \right\rfloor \bmod n \quad \text{for } i \in \{0, \dots, n - 3\} && \text{(base-}n\text{ unrank)} \\
\deg_T(v) &= 1 + \lvert \{i \in \{0, \dots, n - 3\} : p_i = v\} \rvert && \text{(vertex degree identity)}
\end{aligned}
$$

| Name | Operation | Function |
| :--- | :--- | :--- |
| **Count** | $\mathcal{T}_n \mapsto n^{n - 2}$ | [`tree_count`][combin.tree.tree_count], [`pruefer_count`][combin.tree.pruefer_count] |
| **Enumerate** | $\mathcal{T}_n \mapsto (p_0, \dots, p_{N-1})$ | [`pruefer_enum`][combin.tree.pruefer_enum], [`pruefers`][combin.tree.pruefers], [`PrueferSequences`][combin.tree.PrueferSequences] |
| **Rank** | $\{0, \dots, n - 1\}^{n-2} \to \{0, \dots, n^{n-2} - 1\}$ | [`pruefer_rank`][combin.tree.pruefer_rank] |
| **Unrank** | $\{0, \dots, n^{n-2} - 1\} \to \{0, \dots, n - 1\}^{n-2}$ | [`pruefer_unrank`][combin.tree.pruefer_unrank] |
| **Successor** | $(p, r) \mapsto (\operatorname{next}(p), r + 1)$ | [`pruefer_successor`][combin.tree.pruefer_successor] |
| **Validate** | $x \mapsto [x \in \mathcal{T}_n]$ | [`tree_check`][combin.tree.tree_check], [`pruefer_check`][combin.tree.pruefer_check] |
| **Convert** | $p \leftrightarrow T$ | [`pruefer_to_tree`][combin.tree.pruefer_to_tree], [`tree_to_pruefer`][combin.tree.tree_to_pruefer] |

```python exec="true" html="true"
from docs._viz import svg_pruefer_peeling

print(svg_pruefer_peeling(42, n=5))
```

??? note "Leaf-pruning convention"
    `combin` follows Kreher & Stinson's convention[^1] of pruning the **largest-labeled** leaf at each step (so the final surviving edge connects the last remaining leaf to vertex `0`). Some references—including Wikipedia's worked example—prune the smallest-labeled leaf instead; both choices define exact bijections between labeled trees and $\{0, \dots, n - 1\}^{n-2}$.

[^1]: Heinz Prüfer, "Neuer Beweis eines Satzes über Permutationen," *Archiv der Mathematik und Physik* 27: 742–744, 1918; Donald L. Kreher and Douglas R. Stinson, *Combinatorial Algorithms: Generation, Enumeration, and Search*, Section 5.2, CRC Press, 1999.
