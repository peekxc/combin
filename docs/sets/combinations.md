# Combinations

A [**$k$-combination**](https://en.wikipedia.org/wiki/Combination) (or **$k$-subset**) of a set $X$ is an unordered selection of $k$ distinct elements from $X$ without replacement:

$$
\binom{X}{k} = \big\{\, S \subseteq X \;\big|\; \lvert S \rvert = k \,\big\}.
$$

When the elements of an $n$-element set $X$ are labeled $0, 1, \dots, n - 1$, each $k$-subset has a unique ascending tuple representation $c = (c_0, c_1, \dots, c_{k-1})$ with $0 \le c_0 < c_1 < \dots < c_{k-1} < n$. The [combinatorial number system](https://en.wikipedia.org/wiki/Combinatorial_number_system) (or *combinadics*)[^1] indexes all $\binom{n}{k}$ combinations by $\{0, 1, \dots, \binom{n}{k} - 1\}$ under **lexicographical** (`"lex"`), **colexicographical** (`"colex"`), and **revolving-door Gray** (`"gray"`) orders.

=== "Lexicographical"

    ```python exec="on" source="above" result="console"
    from combin import comb_rank, comb_unrank, combs

    triples = combs(5, 3, order="lex")
    ranks = comb_rank(triples, n=5, order="lex")
    print("All 3-combinations (lex):\n", triples)
    print("Ranks:", ranks)
    print("Unrank [0, 4, 9]:\n", comb_unrank([0, 4, 9], k=3, n=5, order="lex"))
    ```

=== "Colexicographical"

    ```python exec="on" source="above" result="console"
    from combin import comb_rank, comb_unrank, combs

    triples = combs(5, 3, order="colex")
    ranks = comb_rank(triples, order="colex")
    print("All 3-combinations (colex):\n", triples)
    print("Ranks:", ranks)
    print("Unrank [0, 4, 9]:\n", comb_unrank([0, 4, 9], k=3, order="colex"))
    ```

=== "Gray"

    ```python exec="on" source="above" result="console"
    from combin import comb_rank, comb_unrank, combs

    triples = combs(5, 3, order="gray")
    ranks = comb_rank(triples, order="gray")
    print("All 3-combinations (revolving-door Gray):\n", triples)
    print("Ranks:", ranks)
    print("Unrank [0, 4, 9]:\n", comb_unrank([0, 4, 9], k=3, order="gray"))
    ```

=== "Views"

    ```python exec="on" source="above" result="console"
    from combin import Combinations

    C = Combinations(6, k=3, batch_size=8, order="lex")
    print(f"Total: {len(C)}, first: {C[0]}, last: {C[-1]}")
    print("Lazy slice C[4:7]:\n", C[4:7])
    print("Batch shapes:", [batch.shape for batch in C.batched()])
    ```

$k$-combinations appear throughout mathematics and scientific computing: enumerating fixed-size subsets for [hypergeometric sampling](https://en.wikipedia.org/wiki/Hypergeometric_distribution), indexing off-diagonal pairs $(i, j)$ of square matrices, representing [hypergraph](https://en.wikipedia.org/wiki/Hypergraph) edges, and selecting feature subsets in [subset selection](https://en.wikipedia.org/wiki/Feature_selection#Subset_selection).

## Ranking and Unranking Rules

In the combinatorial number system, every integer $r \in \{0, \dots, \binom{n}{k} - 1\}$ admits a unique representation as a sum of $k$ binomial coefficients[^1], implementing the [indexed family abstraction](../index.md#indexed-family-abstraction) for strictly increasing tuples $0 \le c_0 < c_1 < \dots < c_{k-1} < n$:

$$
\begin{aligned}
\operatorname{rank}_{\text{colex}}(c) &= \sum_{i=0}^{k-1} \binom{c_i}{i + 1} && \text{(colex rank)} \\
\operatorname{rank}_{\text{lex}}(c) &= \binom{n}{k} - 1 - \sum_{i=0}^{k-1} \binom{n - 1 - c_i}{k - i} && \text{(lex rank)} \\
\operatorname{rank}_{\text{gray}}(c) &= \binom{c_{k-1} + 1}{k} - 1 - \operatorname{rank}_{\text{gray}}(c_0, \dots, c_{k-2}) && \text{(revolving-door Gray rank)} \\
c_i &= \max \left\{ m \in \mathbb{N} : \binom{m}{i + 1} \le r_i \right\}, \quad r_{i-1} = r_i - \binom{c_i}{i + 1} && \text{(colex unrank)}
\end{aligned}
$$

| Name | Operation | Function |
| :--- | :--- | :--- |
| **Count** | $\binom{X}{k} \mapsto \binom{n}{k}$ | [`comb_count`][combin.combinatorial.comb_count] |
| **Enumerate** | $\binom{X}{k} \mapsto (c_0, \dots, c_{N-1})$ | [`comb_enum`][combin.combinatorial.comb_enum], [`combs`][combin.combinatorial.combs], [`Combinations`][combin.combinatorial.Combinations] |
| **Rank** | $\binom{X}{k} \to \{0, \dots, N - 1\}$ | [`comb_rank`][combin.combinatorial.comb_rank] |
| **Unrank** | $\{0, \dots, N - 1\} \to \binom{X}{k}$ | [`comb_unrank`][combin.combinatorial.comb_unrank] |
| **Successor** | $(c, r) \mapsto (\operatorname{next}(c), r + 1)$ | [`comb_successor`][combin.combinatorial.comb_successor] |
| **Validate** | $c \mapsto [c \in \binom{X}{k}]$ | [`comb_check`][combin.combinatorial.comb_check] |
| **Canonicalize** | $c \mapsto \operatorname{sort}(c)$ | `comb_rank(..., is_sorted=False)` |

??? info "Implementation detail: Greedy combinadic unranking in Pascal's triangle"
    Unranking a colexicographical rank $r$ uses the analytical [`find_n`][combin.special.find_n] lower bound[^2] to locate the largest binomial coefficient $\binom{c_{k-1}}{k} \le r$ in column $k$ of Pascal's triangle, subtracts it from $r$, and repeats down to column $1$. For $c = (2, 5, 8)$ at rank $r = 68 = \binom{8}{3} + \binom{5}{2} + \binom{2}{1} = 56 + 10 + 2$:

    ```python exec="true" html="true" source="above"
    from combin import comb_rank, comb_unrank
    from docs._viz import svg_comb_pascal  # markdown-exec: hide

    rank = int(comb_rank([2, 5, 8], order="colex")[0])
    recovered = comb_unrank(rank, k=3, order="colex")
    print(svg_comb_pascal(recovered))  # markdown-exec: hide
    ```

## Lexicographical vs. Colexicographical Order

For $2$-combinations $(i, j)$ with $0 \le i < j < n$, the difference between `"lex"` and `"colex"` corresponds directly to row-major versus column-major traversal of the upper triangle of an $n \times n$ matrix:

```python exec="true" html="true" source="above"
from combin import combs
from docs._viz import svg_comb_matrices  # markdown-exec: hide

lex_pairs = combs(5, 2, order="lex")
colex_pairs = combs(5, 2, order="colex")
print(svg_comb_matrices(lex_pairs, colex_pairs))  # markdown-exec: hide
```

As shown side by side above for $n = 5$ and $k = 2$, **`order="lex"`** (left) sweeps row by row across the upper triangle ($i < j$) in the exact condensed matrix order returned by `scipy.spatial.distance.pdist`. By contrast, **`order="colex"`** (right) sweeps down each column $j = 1, 2, 3, 4$, so appending a new element $j = 5$ assigns ranks $10\dots 14$ without shifting any existing rank in $\{0, \dots, 9\}$.

??? question "Why do colexicographical and revolving-door orders not depend on $n$?"
    In both [colexicographical](../glossary.md#colex) and [revolving-door Gray](../glossary.md#gray) order, all $\binom{m}{k}$ combinations drawn from $\{0, 1, \dots, m - 1\}$ appear as an initial prefix before any combination containing element $m$. Embedding a combination into a larger universe $n' > n$ simply appends new elements at higher ranks and leaves every existing rank unchanged, making `"colex"` and `"gray"` ideal for streaming or growing vertex sets[^1].

[^1]: Donald E. Knuth, *The Art of Computer Programming, Volume 4A: Combinatorial Algorithms, Part 1*, Section 7.2.1.3 ("Generating All Combinations"), Addison-Wesley, 2011.
[^2]: Vladimir Kruchinin, Dmitry Kruchinin, and Yuriy Shablya, "Unranking Small Combinations of a Large Set in Co-Lexicographic Order," *Algorithms* 15(2): 36, 2022.
