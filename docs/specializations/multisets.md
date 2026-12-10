# Multisets

--8<-- "docs/_includes/attribution.html"

A [**$k$-multiset**](https://en.wikipedia.org/wiki/Multiset) (or **$k$-combination with replacement**) drawn from a set $X$ is an unordered selection of $k$ elements from $X$ in which repetitions are permitted[^1]. Labeling the elements of an $n$-element set $X$ by $\{0, 1, \dots, n - 1\}$ gives each $k$-multiset a unique non-decreasing tuple representation:

$$
m = (m_0, m_1, \dots, m_{k-1}), \qquad 0 \le m_0 \le m_1 \le \dots \le m_{k-1} < n.
$$

Rather than introducing a separate number system, `combin` maps all $\left(\!\binom{n}{k}\!\right) = \binom{n + k - 1}{k}$ multisets bijectively to ranks $r \in \{0, 1, \dots, \binom{n + k - 1}{k} - 1\}$ by shifting them to strict $k$-combinations in [Combinations](../sets/combinations.md).

=== "Lexicographical"

    ```python exec="on" source="above" result="console"
    from combin import multiset_count, multiset_rank, multiset_unrank, multisets

    n, k = 3, 3
    all_m = multisets(n, k, order="lex")
    print(f"All {multiset_count(n, k)} multisets (lex):\n", all_m)
    ranks = multiset_rank(all_m[:4], n=n, order="lex")
    print("First 4 ranks:", ranks)
    print("Unranked:\n", multiset_unrank(ranks, k=k, n=n, order="lex"))
    ```

=== "Colexicographical"

    ```python exec="on" source="above" result="console"
    from combin import multiset_count, multiset_rank, multiset_unrank, multisets

    n, k = 3, 3
    all_m = multisets(n, k, order="colex")
    print(f"All {multiset_count(n, k)} multisets (colex):\n", all_m)
    ranks = multiset_rank(all_m[:4], n=n, order="colex")
    print("First 4 ranks:", ranks)
    print("Unranked:\n", multiset_unrank(ranks, k=k, n=n, order="colex"))
    ```

=== "Views"

    ```python exec="on" source="above" result="console"
    from combin import Multisets

    view = Multisets(["a", "b", "c"], k=3, batch_size=4, order="lex")
    print(f"Total: {len(view)}, first: {view[0]}, last: {view[-1]}")
    print("Slice view[2:5]:\n", view[2:5])
    print("Batch shapes:", [b.shape for b in view.batched()])
    ```

In algebra, statistics, and statistical mechanics, $k$-multisets index degree-$k$ homogeneous monomials in $n$ variables, bootstrap resampling draws of size $k$, and [Bose–Einstein occupancy states](https://en.wikipedia.org/wiki/Bose%E2%80%93Einstein_statistics) of $k$ indistinguishable bosons across $n$ quantum states. For $k = 2$, 2-multisets $(i, j)$ with $0 \le i \le j < n$ index the $\binom{n + 1}{2}$ upper-triangular entries of a symmetric $n \times n$ matrix *including* the main diagonal.

## The Shift Bijection to Combinations

Adding the 0-based coordinate index $i \in \{0, \dots, k - 1\}$ to each entry $m_i$ turns a non-decreasing $k$-multiset into a strictly increasing $k$-combination in $\{0, \dots, n + k - 2\}$. This shift extends the [indexed family abstraction](../sets/index.md#indexed-family-abstraction) to combinations with replacement[^1]:

$$
\begin{aligned}
\left(\!\binom{n}{k}\!\right) &= \binom{n + k - 1}{k} && \text{(multiset cardinality)} \\
c_i &= m_i + i \quad \Longleftrightarrow \quad 0 \le c_0 < c_1 < \dots < c_{k-1} < n + k - 1 && \text{(forward shift bijection)} \\
m_i &= c_i - i \quad \text{for } i \in \{0, \dots, k - 1\} && \text{(inverse shift bijection)} \\
\operatorname{rank}(m;\; n, k) &= \operatorname{rank}_{\text{comb}}\!\left((m_0, m_1 + 1, \dots, m_{k-1} + k - 1);\; n + k - 1, k\right) && \text{(induced rank)}
\end{aligned}
$$

| Name | Operation | Function |
| :--- | :--- | :--- |
| **Count** | $(n, k) \mapsto \binom{n + k - 1}{k}$ | [`multiset_count`][combin.combinatorial.multiset_count] |
| **Enumerate** | $\left(\!\binom{X}{k}\!\right) \mapsto (m_0, \dots, m_{N-1})$ | [`multiset_enum`][combin.combinatorial.multiset_enum], [`multisets`][combin.combinatorial.multisets], [`Multisets`][combin.combinatorial.Multisets] |
| **Rank** | $\left(\!\binom{X}{k}\!\right) \to \{0, \dots, N - 1\}$ | [`multiset_rank`][combin.combinatorial.multiset_rank] |
| **Unrank** | $\{0, \dots, N - 1\} \to \left(\!\binom{X}{k}\!\right)$ | [`multiset_unrank`][combin.combinatorial.multiset_unrank] |
| **Successor** | $(m, r) \mapsto (\operatorname{next}(m), r + 1)$ | [`multiset_successor`][combin.combinatorial.multiset_successor] |
| **Validate** | $m \mapsto [m \in \left(\!\binom{X}{k}\!\right)]$ | [`multiset_check`][combin.combinatorial.multiset_check] |
| **Canonicalize** | $m \mapsto \operatorname{sort}(m)$ | `multiset_rank(..., is_sorted=False)` |

=== "Lexicographical"

    ```python exec="true" html="true"
    from docs._viz import svg_multiset_shift

    print(svg_multiset_shift("lex"))
    ```

=== "Colexicographical"

    ```python exec="true" html="true"
    from docs._viz import svg_multiset_shift

    print(svg_multiset_shift("colex"))
    ```

[^1]: Richard P. Stanley, *Enumerative Combinatorics, Volume 1*, Section 1.2 ("Sets and Multisets"), Cambridge University Press, 2011.
