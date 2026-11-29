# Trees

A **labeled tree** on $n$ vertices is a connected, acyclic undirected graph with $n - 1$ edges, and its [**Prüfer sequence**](https://en.wikipedia.org/wiki/Pr%C3%BCfer_sequence) (introduced by Heinz Prüfer in 1918) is the unique $(n - 2)$-tuple obtained by repeatedly pruning the leaf with the largest vertex label and recording its neighbor[^1]:

$$
p = (p_0, p_1, \dots, p_{n-3}) \in \{0, 1, \dots, n - 1\}^{n-2}.
$$

By [Cayley's formula](https://en.wikipedia.org/wiki/Cayley%27s_formula), there are $n^{n - 2}$ labeled trees on $n \ge 2$ vertices, and positional base-$n$ arithmetic maps all $n^{n-2}$ Prüfer sequences bijectively to lexicographical ranks $r \in \{0, 1, \dots, n^{n-2} - 1\}$.

```python exec="on" source="above" result="console"
from combin import (
    pruefer_enum,
    pruefer_rank,
    pruefer_to_tree,
    pruefer_unrank,
    tree_check,
    tree_to_pruefer,
)

n = 5
print(f"Total labeled trees on {n} vertices: {pruefer_enum(n)}")

# Unrank tree #42 on 5 vertices (0..4) via its 0-based Prüfer code
code = pruefer_unrank(42, n=5)
edges = pruefer_to_tree(code)
print("Prüfer sequence at rank 42:", code, "-> rank:", pruefer_rank(code))
print("Decoded tree edges (0-based):\n", edges)
print(f"Valid tree? {tree_check(edges)}, re-encoded: {tree_to_pruefer(edges)}")
```

Prüfer sequences provide a constructive bijection between spanning trees of the complete graph $K_n$ and base-$n$ words of length $n - 2$, enabling uniform random tree generation, degree-constrained spanning tree enumeration, and verification of tree invariants in network reliability and phylogenetic modeling[^1].

## Base-$n$ Ranking and Prüfer–Tree Bijection

Because the space of 0-based Prüfer sequences on $n \ge 3$ vertices is the homogeneous [Cartesian product](../sets/product.md) $[0, n)^{n-2}$, base-$n$ positional numerals implement the [enumerated set abstraction](../index.md#enumerated-set-abstraction) over labeled trees[^1]:

$$
\begin{aligned}
N &= \lvert \mathcal{T}_n \rvert = n^{n - 2} && \text{(Cayley's formula)} \\
\operatorname{rank}_{\text{lex}}(p) &= \sum_{i=0}^{n-3} p_i \, n^{n - 3 - i} \in \{0, \dots, n^{n-2} - 1\} && \text{(base-}n\text{ rank)} \\
p_i &= \left\lfloor \frac{r}{n^{n - 3 - i}} \right\rfloor \bmod n \quad \text{for } i \in \{0, \dots, n - 3\} && \text{(base-}n\text{ unrank)} \\
\deg_T(v) &= 1 + \lvert \{i \in \{0, \dots, n - 3\} : p_i = v\} \rvert && \text{(vertex degree identity)}
\end{aligned}
$$

Cardinality and structural validity are checked by [`tree_enum`][combin.tree.tree_enum], [`pruefer_enum`][combin.tree.pruefer_enum], [`pruefer_check`][combin.tree.pruefer_check], and [`tree_check`][combin.tree.tree_check]. Ranking, unranking, and odometer stepping on Prüfer sequences are computed by [`pruefer_rank`][combin.tree.pruefer_rank], [`pruefer_unrank`][combin.tree.pruefer_unrank], and [`pruefer_successor`][combin.tree.pruefer_successor], while [`pruefer_to_tree`][combin.tree.pruefer_to_tree] and [`tree_to_pruefer`][combin.tree.tree_to_pruefer] convert between length-$(n - 2)$ Prüfer codes and $(n - 1) \times 2$ edge arrays using the degree identity $\deg_T(v) = 1 + \operatorname{count}_p(v)$.

[^1]: Heinz Prüfer, "Neuer Beweis eines Satzes über Permutationen," *Archiv der Mathematik und Physik* 27: 742–744, 1918; Donald L. Kreher and Douglas R. Stinson, *Combinatorial Algorithms: Generation, Enumeration, and Search*, Section 5.2, CRC Press, 1999.
