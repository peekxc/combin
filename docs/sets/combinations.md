# Combinations

A [**$k$-combination**](https://en.wikipedia.org/wiki/Combination) (or **$k$-subset**) of a set $X$ is an unordered selection of $k$ distinct elements from $X$ without replacement:

$$
\binom{X}{k} = \big\{\, S \subseteq X \;\big|\; \lvert S \rvert = k \,\big\}.
$$

Indexing an $n$-element set by $\{0, 1, \dots, n - 1\}$ and writing each subset in canonical ascending order $c = (c_0, c_1, \dots, c_{k-1})$ with $0 \le c_0 < c_1 < \dots < c_{k-1} < n$, the [combinatorial number system](https://en.wikipedia.org/wiki/Combinatorial_number_system) (or *combinadics*)[^1] maps all $\binom{n}{k}$ combinations bijectively to contiguous integer ranks $r \in \{0, 1, \dots, \binom{n}{k} - 1\}$ under **lexicographical** (`"lex"`) and **colexicographical** (`"colex"`) orders.

```python exec="on" source="above" result="console"
from combin import Combinations, comb_to_rank, rank_to_comb

# Wrap an n-element universe (or 1D array) as a lazy, indexable set view
C = Combinations(6, k=3, batch_size=8, order="lex")
print(f"Total 3-combinations: {len(C)}, first: {C[0]}, last: {C[-1]}")
print("Lazy slice C[4:7]:\n", C[4:7])

# Stream fixed-size chunks without materializing all combinations at once
print("Batch shapes:", [batch.shape for batch in C.batched()])

# Vectorized ranking and unranking in "lex" or "colex" order
ranks = comb_to_rank([[0, 1, 2], [0, 2, 4], [3, 4, 5]], n=6, order="lex")
print("Lex ranks:", ranks)
print("Unranked:\n", rank_to_comb(ranks, k=3, n=6, order="lex"))
```

$k$-combinations are used everywhere in mathematics and scientific computing, such as to enumerate fixed-size subsets (e.g. for [hypergeometric sampling](https://en.wikipedia.org/wiki/Hypergeometric_distribution)), to index off-diagonal pairs $(i, j)$ of square matrices, to represent [hypergraph](https://en.wikipedia.org/wiki/Hypergraph) edges, and as a basis for [feature subset selection](https://en.wikipedia.org/wiki/Feature_selection#Subset_selection).

## Ranking and Unranking Rules

In the combinatorial number system, every integer $r \in \{0, \dots, \binom{n}{k} - 1\}$ admits a unique representation as a sum of $k$ binomial coefficients[^1], implementing the [enumerated set abstraction](../index.md#enumerated-set-abstraction) for strictly increasing tuples $0 \le c_0 < c_1 < \dots < c_{k-1} < n$:

$$
\begin{aligned}
\operatorname{rank}_{\text{colex}}(c) &= \sum_{i=0}^{k-1} \binom{c_i}{i + 1} && \text{(colex rank)} \\
\operatorname{rank}_{\text{lex}}(c) &= \binom{n}{k} - 1 - \sum_{i=0}^{k-1} \binom{n - 1 - c_i}{k - i} && \text{(lex rank)} \\
c_i &= \max \left\{ m \in \mathbb{N} : \binom{m}{i + 1} \le r_i \right\}, \quad r_{i-1} = r_i - \binom{c_i}{i + 1} && \text{(colex unrank)} \\
\operatorname{unrank}_{\text{lex}}(r, n, k) &= (n - 1) - \operatorname{rev}\!\left(\operatorname{unrank}_{\text{colex}}\!\left(\binom{n}{k} - 1 - r,\; k\right)\right) && \text{(lex-colex duality)}
\end{aligned}
$$

Colexicographical ranking ([`comb_rank_colex`][combin.combinatorial.comb_rank_colex]) and unranking ([`comb_unrank_colex`][combin.combinatorial.comb_unrank_colex]) depend only on the selected elements $c_i$ and subset size $k$, reconstructing each coordinate from $i = k - 1$ down to $0$ via the analytical [`find_n`][combin.combinatorial.find_n] lower bound[^2]. Lexicographical ranking ([`comb_rank_lex`][combin.combinatorial.comb_rank_lex]) and unranking ([`comb_unrank_lex`][combin.combinatorial.comb_unrank_lex]) order tuples dictionary-wise from $(0, 1, \dots, k - 1)$ to $(n - k, \dots, n - 1)$ via complement-reversal duality. Both orderings are unified under [`comb_to_rank`][combin.combinatorial.comb_to_rank] (which accepts `is_sorted=False` to canonicalize unsorted rows) and [`rank_to_comb`][combin.combinatorial.rank_to_comb], alongside [`comb_lex_successor`][combin.combinatorial.comb_lex_successor] and [`comb_check`][combin.combinatorial.comb_check].

??? info "Implementation detail: Greedy combinadic unranking in Pascal's triangle"
    Unranking a colexicographical rank $r$ finds the largest binomial coefficient $\binom{c_{k-1}}{k} \le r$ in column $k$ of Pascal's triangle, subtracts it from $r$, and repeats down to column $1$. For $c = (2, 5, 8)$ at rank $r = 68 = \binom{8}{3} + \binom{5}{2} + \binom{2}{1} = 56 + 10 + 2$:

    ```python exec="true" html="true" source="above"
    from combin import comb_to_rank, rank_to_comb
    from docs._viz import svg_comb_pascal  # markdown-exec: hide

    rank = int(comb_to_rank([2, 5, 8], order="colex")[0])
    recovered = rank_to_comb(rank, k=3, order="colex")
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

??? question "Why does colexicographical order not depend on $n$?"
    In [colexicographical order](../glossary.md#colex), all $\binom{m}{k}$ combinations drawn from $\{0, 1, \dots, m - 1\}$ appear as an initial prefix before any combination containing element $m$. Embedding a combination into a larger universe $n' > n$ simply appends new columns on the right and leaves every existing colexicographical rank unchanged, making `"colex"` ideal for streaming or growing vertex sets[^1].

[^1]: Donald E. Knuth, *The Art of Computer Programming, Volume 4A: Combinatorial Algorithms, Part 1*, Section 7.2.1.3 ("Generating All Combinations"), Addison-Wesley, 2011.
[^2]: Vladimir Kruchinin, Dmitry Kruchinin, and Yuriy Shablya, "Unranking Small Combinations of a Large Set in Co-Lexicographic Order," *Algorithms* 15(2): 36, 2022.
