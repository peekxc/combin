# Partitions

--8<-- "docs/_includes/attribution.html"

A [**restricted integer partition**](https://en.wikipedia.org/wiki/Integer_partition) of a positive integer $n$ into $k$ parts expresses $n$ as an unordered sum of $k$ positive integers[^1]. Ordering the summands in non-decreasing **[Restricted Standard Form (RSF)](../glossary.md#rsf)** selects a unique canonical $k$-tuple for each partition:

$$
\Pi(n, k) = \left\{\, a = (a_0, \dots, a_{k-1}) \in \mathbb{N}_{\ge 1}^k \;\middle|\; 1 \le a_0 \le \dots \le a_{k-1},\; \sum_{i=0}^{k-1} a_i = n \,\right\}.
$$

Evaluating the dynamic programming recurrence table $P(n, k) = \lvert \Pi(n, k) \rvert$ maps all restricted partitions of $n$ into $k$ parts bijectively to lexicographical ranks $r \in \{0, 1, \dots, P(n, k) - 1\}$.

=== "Lexicographical"

    ```python exec="on" source="above" result="console"
    from combin import npart_count, npart_rank, npart_unrank, nparts

    n, k = 8, 3
    parts = nparts(n, k)
    print(f"All P({n}, {k}) = {npart_count(n, k)} RSF partitions:\n", parts)
    print("Recovered ranks:", npart_rank(parts, n, k))
    print("Unrank [0, 2, 4]:\n", npart_unrank([0, 2, 4], n, k))
    ```

=== "Views"

    ```python exec="on" source="above" result="console"
    from combin import Partitions

    view = Partitions(8, k=3, batch_size=3)
    print(f"Total: {len(view)}, first: {view[0]}, last: {view[-1]}")
    print("Slice view[1:4]:\n", view[1:4])
    print("Batch shapes:", [b.shape for b in view.batched()])
    ```

In combinatorics, representation theory, and statistical physics, integer partitions into $k$ parts enumerate occupancy distributions of $n$ indistinguishable particles across $k$ indistinguishable non-empty energy states (Twelvefold way), [Young diagrams](https://en.wikipedia.org/wiki/Young_tableau) with a fixed number of rows, and conjugacy class sizes in the [symmetric group](permutations.md). When the order of summands is significant or zero parts are allowed, see [Compositions](compositions.md).

## Recurrence Table and Lexicographical Bijection

Every RSF partition $1 \le a_0 \le \dots \le a_{k-1}$ of $n$ falls into one of two cases. Either $a_0 = 1$ (leaving a partition of $n - 1$ into $k - 1$ parts), or $a_0 \ge 2$ (so subtracting $1$ from every part yields a partition of $n - k$ into $k$ parts). This split defines the recurrence and ranking bijection for the [indexed family abstraction](index.md#indexed-family-abstraction) over partitions[^2]:

$$
\begin{aligned}
P(n, k) &= \begin{cases} \mathbf{1}_{\{n = 0\}}, & k = 0, \\ 0, & 0 \le n < k, \\ P(n - 1, k - 1), & k \le n < 2k, \\ P(n - 1, k - 1) + P(n - k, k), & n \ge 2k \end{cases} && \text{(DP recurrence)} \\
\operatorname{rank}_{\text{lex}}(a) &= \sum_{\text{steps } a_m > 1} P(n' - 1,\; k' - 1) && \text{(RSF lex rank)} \\
\operatorname{unrank}_{\text{lex}}(r, n, k) &: \text{compare } r < P(n - 1, k - 1) \text{ at each step} && \text{(RSF lex unrank)}
\end{aligned}
$$

| Name | Operation | Function |
| :--- | :--- | :--- |
| **Count** | $(n, k) \mapsto P(n, k)$ | [`npart_count`][combin.partition.npart_count], [`npart_table`][combin.partition.npart_table] |
| **Enumerate** | $\Pi(n, k) \mapsto (a_0, \dots, a_{N-1})$ | [`npart_enum`][combin.partition.npart_enum], [`nparts`][combin.partition.nparts], [`Partitions`][combin.partition.Partitions] |
| **Rank** | $\Pi(n, k) \to \{0, \dots, P(n, k) - 1\}$ | [`npart_rank`][combin.partition.npart_rank] |
| **Unrank** | $\{0, \dots, P(n, k) - 1\} \to \Pi(n, k)$ | [`npart_unrank`][combin.partition.npart_unrank] |
| **Successor** | $(a, r) \mapsto (\operatorname{next}(a), r + 1)$ | [`npart_successor`][combin.partition.npart_successor] |
| **Validate** | $a \mapsto [a \in \Pi(n, k)]$ | [`npart_check`][combin.partition.npart_check] |

```python exec="true" html="true"
from docs._viz import svg_partitions_young

print(svg_partitions_young(8, 3))
```

[^1]: George E. Andrews, *The Theory of Partitions*, Cambridge University Press, 1998.
[^2]: Donald L. Kreher and Douglas R. Stinson, *Combinatorial Algorithms: Generation, Enumeration, and Search*, Chapter 3 ("Partitions"), CRC Press, 1999.
