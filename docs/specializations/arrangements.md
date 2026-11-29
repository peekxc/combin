# Arrangements

A [**$k$-arrangement**](https://en.wikipedia.org/wiki/Partial_permutation) (or **$k$-permutation without replacement**) of a set $X$ is an ordered $k$-tuple of distinct elements drawn from $X$[^1]:

$$
\mathcal{A}(X, k) = \big\{\, (a_0, a_1, \dots, a_{k-1}) \in X^k \;\big|\; a_i \neq a_j \text{ for all } i \neq j \,\big\}.
$$

Indexing an $n$-element set by $\{0, 1, \dots, n - 1\}$ with $k \le n$, the number of $k$-arrangements is given by the [falling factorial](https://en.wikipedia.org/wiki/Falling_and_rising_factorials) $(n)_k = \frac{n!}{(n - k)!} = \binom{n}{k}k!$, and truncated mixed-radix [Lehmer codes](../glossary.md#lehmer-code) map all $(n)_k$ arrangements bijectively to lexicographical ranks $r \in \{0, 1, \dots, (n)_k - 1\}$.

```python exec="on" source="above" result="console"
import numpy as np
from combin import (
    arrangement_count,
    arrangement_rank_lex,
    arrangement_unrank_lex,
)

n, k = 5, 3
print(f"Total {k}-arrangements of {n} items: {arrangement_count(n, k)}")

ranks = np.array([0, 1, 25, 59], dtype=np.uint64)
arrs = arrangement_unrank_lex(ranks, n=n, k=k)
print("Unranked 3-arrangements:\n", arrs)
print("Recovered ranks:", arrangement_rank_lex(arrs, n=n))
```

In probability and discrete optimization, $k$-arrangements enumerate injective mappings from a $k$-element domain into an $n$-element codomain ([Twelvefold way](https://en.wikipedia.org/wiki/Twelvefold_way)), top-$k$ ranked ballots in [ranked voting systems](https://en.wikipedia.org/wiki/Ranked_voting), ordered $k$-hop simple vertex sequences in directed graphs, and sampling without replacement where draw order is recorded.

## Truncated Lehmer Codes and Mixed-Radix Factorization

Selecting an ordered $k$-tuple without replacement leaves $n$ choices for $a_0$, $n - 1$ choices for $a_1$, down to $n - k + 1$ choices for $a_{k-1}$. This places the [enumerated set abstraction](../index.md#enumerated-set-abstraction) for $k$-arrangements at the intersection of [Combinations](../sets/combinations.md), [Permutations](../sets/permutations.md), and [Products](../sets/product.md)[^1]:

$$
\begin{aligned}
(n)_k &= \frac{n!}{(n - k)!} = \binom{n}{k} \cdot k! && \text{(combination }\times\text{ permutation)} \\
(l_0, \dots, l_{k-1}) &\in [0, n) \times [0, n - 1) \times \dots \times [0, n - k + 1) && \text{(truncated Lehmer mixed radix)} \\
\operatorname{rank}_{\text{lex}}(a) &= \sum_{j=0}^{k-1} l_j \, \frac{(n - 1 - j)!}{(n - k)!} && \text{(arrangement lex rank)}
\end{aligned}
$$

Every $k$-arrangement factors into an underlying $k$-subset ($\binom{n}{k}$ combinations) paired with a linear ordering of those $k$ elements ($k!$ permutations); when $k = n$, $(n)_n = n!$ recovers full permutations. Counting how many remaining unused elements are smaller than $a_j$ yields the truncated Lehmer digit $l_j \in \{0, \dots, n - 1 - j\}$, which [`arrangement_count`][combin.permutations.arrangement_count], [`arrangement_check`][combin.permutations.arrangement_check], [`arrangement_rank_lex`][combin.permutations.arrangement_rank_lex], [`arrangement_unrank_lex`][combin.permutations.arrangement_unrank_lex], and [`arrangement_lex_successor`][combin.permutations.arrangement_lex_successor] use for counting, validation, ranking, unranking, and successor stepping.

[^1]: Donald E. Knuth, *The Art of Computer Programming, Volume 4A: Combinatorial Algorithms, Part 1*, Section 7.2.1.2 ("Generating All Permutations"), Addison-Wesley, 2011.
