# Balanced Sequences

--8<-- "docs/_includes/attribution.html"

A **balanced sequence** (or [**Dyck word**](https://en.wikipedia.org/wiki/Dyck_language), named after Walther von Dyck) of order $n$ is a binary sequence of $n$ zeros (`0`, an opening bracket `(` or up-step $+1$) and $n$ ones (`1`, a closing bracket `)` or down-step $-1$). No prefix may contain more ones than zeros[^1]:

$$
\mathcal{D}_n = \left\{\, t = (t_0, \dots, t_{2n-1}) \in \{0, 1\}^{2n} \;\middle|\; \sum_{i=0}^{2n-1} (1 - 2t_i) = 0 \;\text{ and }\; \sum_{i=0}^{m} (1 - 2t_i) \ge 0 \;\;\forall\, m < 2n \,\right\}.
$$

The number of balanced sequences of length $2n$ is the $n$-th [**Catalan number**](https://en.wikipedia.org/wiki/Catalan_number) $C_n = \frac{1}{n + 1}\binom{2n}{n}$, and ballot lattice path counting maps $\mathcal{D}_n$ bijectively to lexicographical ranks $r \in \{0, 1, \dots, C_n - 1\}$.

=== "Lexicographical"

    ```python exec="on" source="above" result="console"
    from combin import bal_seq_count, bal_seq_rank, bal_seqs

    n = 3
    seqs = bal_seqs(n)
    print(f"All C_{n} = {bal_seq_count(n)} balanced sequences of length {2 * n}:")
    for r, seq in enumerate(seqs):
        brackets = "".join("(" if b == 0 else ")" for b in seq)
        print(f"  rank {r}: {seq}  {brackets}")
    print("Recovered ranks:", bal_seq_rank(seqs, n=n))
    ```

=== "Views"

    ```python exec="on" source="above" result="console"
    from combin import BalancedSequences

    view = BalancedSequences(3, batch_size=3)
    print(f"Total: {len(view)}, first: {view[0]}, last: {view[-1]}")
    print("Slice view[1:4]:\n", view[1:4])
    print("Batch shapes:", [b.shape for b in view.batched()])
    ```

Balanced sequences are isomorphic to hundreds of Catalan-enumerated structures across computer science and combinatorics, including matched parenthesis expressions in recursive-descent parsers, ordered full binary trees with $n + 1$ leaves, monotonic lattice paths not crossing the diagonal, polygon triangulations of a convex $(n + 2)$-gon, and stack-sortable permutations[^1].

## Catalan Enumeration and Ballot Lattice Ranking

Viewing a prefix $(t_0, \dots, t_{x-1})$ of length $x$ as a lattice walk from $(0, 0)$ to $(x, y)$ at height $y = \sum_{i=0}^{x-1} (1 - 2t_i) \ge 0$, we can use [André's reflection principle](https://en.wikipedia.org/wiki/Reflection_principle) to count the valid Dyck completions $M(n, x, y)$ from $(x, y)$ to $(2n, 0)$[^1], realizing the [indexed family abstraction](index.md#indexed-family-abstraction) over $\mathcal{D}_n$:

$$
\begin{aligned}
C_n &= \frac{1}{n + 1}\binom{2n}{n} && \text{(Catalan cardinality)} \\
M(n, x, y) &= \binom{2n - x}{n - \frac{x + y}{2}} - \binom{2n - x}{n - 1 - \frac{x + y}{2}} && \text{(mountain completions)} \\
\operatorname{rank}_{\text{lex}}(t) &= \sum_{x=1}^{2n-1} t_{x-1} \, M(n,\; x,\; y_{x-1} + 1) && \text{(lattice path rank)}
\end{aligned}
$$

| Name | Operation | Function |
| :--- | :--- | :--- |
| **Count** | $\mathcal{D}_n \mapsto C_n$ | [`bal_seq_count`][combin.balseq.bal_seq_count], [`mountain`][combin.balseq.mountain] |
| **Enumerate** | $\mathcal{D}_n \mapsto (t_0, \dots, t_{C_n - 1})$ | [`bal_seq_enum`][combin.balseq.bal_seq_enum], [`bal_seqs`][combin.balseq.bal_seqs], [`BalancedSequences`][combin.balseq.BalancedSequences] |
| **Rank** | $\mathcal{D}_n \to \{0, \dots, C_n - 1\}$ | [`bal_seq_rank`][combin.balseq.bal_seq_rank] |
| **Unrank** | $\{0, \dots, C_n - 1\} \to \mathcal{D}_n$ | [`bal_seq_unrank`][combin.balseq.bal_seq_unrank] |
| **Successor** | $(t, r) \mapsto (\operatorname{next}(t), r + 1)$ | [`bal_seq_successor`][combin.balseq.bal_seq_successor] |
| **Validate** | $t \mapsto [t \in \mathcal{D}_n]$ | [`bal_seq_check`][combin.balseq.bal_seq_check] |

```python exec="true" html="true"
from docs._viz import svg_dyck_paths

print(svg_dyck_paths(3))
```

[^1]: Richard P. Stanley, *Catalan Numbers*, Cambridge University Press, 2015; Donald L. Kreher and Douglas R. Stinson, *Combinatorial Algorithms: Generation, Enumeration, and Search*, Section 3.4, CRC Press, 1999.
