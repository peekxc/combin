# Arrangements

--8<-- "docs/_includes/attribution.html"

A [**$k$-arrangement**](https://en.wikipedia.org/wiki/Partial_permutation) (or **$k$-permutation without replacement**) of a set $X$ is an ordered $k$-tuple of distinct elements drawn from $X$[^1]:

$$
\mathcal{A}(X, k) = \big\{\, (x_0, x_1, \dots, x_{k-1}) \in X^k \;\big|\; x_i \neq x_j \text{ for all } i \neq j \,\big\}.
$$

For an $n$-element set $X$ and $k \le n$, the number of $k$-arrangements is the [falling factorial](https://en.wikipedia.org/wiki/Falling_and_rising_factorials) $(n)_k = \frac{n!}{(n - k)!} = \binom{n}{k}k!$. Representing elements of $X$ by $\{0, 1, \dots, n - 1\}$, truncated mixed-radix [Lehmer codes](../glossary.md#lehmer-code) index all $(n)_k$ arrangements in lexicographical order by $\{0, 1, \dots, (n)_k - 1\}$.

=== "Lexicographical"

    ```python exec="on" source="above" result="console"
    import numpy as np
    from combin import arrangement_count, arrangement_rank, arrangement_unrank

    n, k = 5, 3
    print(f"Total {k}-arrangements of {n} items: {arrangement_count(n, k)}")

    ranks = np.array([0, 1, 25, 59], dtype=np.uint64)
    arrs = arrangement_unrank(ranks, n=n, k=k)
    print("Unranked 3-arrangements:\n", arrs)
    print("Recovered ranks:", arrangement_rank(arrs, n=n))
    ```

=== "Views"

    ```python exec="on" source="above" result="console"
    from combin import Arrangements

    view = Arrangements(["a", "b", "c", "d"], k=2, batch_size=4)
    print(f"Total: {len(view)}, first: {view[0]}, last: {view[-1]}")
    print("Slice view[3:6]:\n", view[3:6])
    print("Batch shapes:", [b.shape for b in view.batched()])
    ```

In probability and discrete optimization, $k$-arrangements enumerate injective mappings from a $k$-element domain into an $n$-element codomain (Twelvefold way), top-$k$ ranked ballots in ranked voting systems, ordered $k$-hop simple vertex sequences in directed graphs, and sampling without replacement where draw order is recorded.

## Truncated Lehmer Codes and Mixed-Radix Factorization

Selecting an ordered $k$-tuple without replacement leaves $n$ choices for $x_0$, $n - 1$ choices for $x_1$, down to $n - k + 1$ choices for $x_{k-1}$. This places the [indexed family abstraction](../sets/index.md#indexed-family-abstraction) for $k$-arrangements at the intersection of [Combinations](../sets/combinations.md), [Permutations](../sets/permutations.md), and [Products](../sets/product.md)[^1]:

$$
\begin{aligned}
(n)_k &= \frac{n!}{(n - k)!} = \binom{n}{k} \cdot k! && \text{(combination }\times\text{ permutation)} \\
(l_0, \dots, l_{k-1}) &\in [0, n) \times [0, n - 1) \times \dots \times [0, n - k + 1) && \text{(truncated Lehmer mixed radix)} \\
\operatorname{rank}_{\text{lex}}(x) &= \sum_{j=0}^{k-1} l_j \, \frac{(n - 1 - j)!}{(n - k)!} && \text{(arrangement lex rank)}
\end{aligned}
$$

| Name | Operation | Function |
| :--- | :--- | :--- |
| **Count** | $\mathcal{A}(X, k) \mapsto (n)_k$ | [`arrangement_count`][combin.permutations.arrangement_count] |
| **Enumerate** | $\mathcal{A}(X, k) \mapsto (x_0, \dots, x_{N-1})$ | [`arrangement_enum`][combin.permutations.arrangement_enum], [`arrangements`][combin.permutations.arrangements], [`Arrangements`][combin.permutations.Arrangements] |
| **Rank** | $\mathcal{A}(X, k) \to \{0, \dots, (n)_k - 1\}$ | [`arrangement_rank`][combin.permutations.arrangement_rank] |
| **Unrank** | $\{0, \dots, (n)_k - 1\} \to \mathcal{A}(X, k)$ | [`arrangement_unrank`][combin.permutations.arrangement_unrank] |
| **Successor** | $(x, r) \mapsto (\operatorname{next}(x), r + 1)$ | [`arrangement_successor`][combin.permutations.arrangement_successor] |
| **Validate** | $x \mapsto [x \in \mathcal{A}(X, k)]$ | [`arrangement_check`][combin.permutations.arrangement_check] |

```python exec="true" html="true"
from docs._viz import svg_arrangements_matrix

print(svg_arrangements_matrix(4))
```

[^1]: Donald E. Knuth, *The Art of Computer Programming, Volume 4A: Combinatorial Algorithms, Part 1*, Section 7.2.1.2 ("Generating All Permutations"), Addison-Wesley, 2011.
