# Permutations

A [**permutation**](https://en.wikipedia.org/wiki/Permutation) of a finite set $X$ is a bijection from $X$ to itself, or equivalently an ordered arrangement of all elements of $X$ without repetition:

$$
S_X = \big\{\, p : X \to X \;\big|\; p \text{ is bijective} \,\big\}.
$$

Indexing an $n$-element set by $\{0, 1, \dots, n - 1\}$ represents each permutation in the [symmetric group](https://en.wikipedia.org/wiki/Symmetric_group) $S_n$ as a 0-based $n$-tuple $p = (p_0, p_1, \dots, p_{n-1})$, which the [factorial number system](https://en.wikipedia.org/wiki/Factorial_number_system) (or [*Lehmer code*](https://en.wikipedia.org/wiki/Lehmer_code))[^1] maps bijectively to ranks $r \in \{0, 1, \dots, n! - 1\}$.

```python exec="on" source="above" result="console"
from combin import perm_count, perm_inv, perm_lex_rank, perm_lex_unrank

n = 4
print(f"Total permutations of {n} elements: {perm_count(n)}")

# Single-permutation unranking, ranking, and group inversion
p = perm_lex_unrank(15, n=4)
pinv = perm_inv(p)
print("Permutation at rank 15:", p, "-> rank:", perm_lex_rank(p))
print("Inverse permutation:   ", pinv, "-> composition:", p[pinv])

# Vectorized batch unranking and ranking
batch = perm_lex_unrank([0, 7, 15, 23], n=4)
print("Batch unranked (4, 4):\n", batch)
print("Batch ranks:", perm_lex_rank(batch))
```

Permutations are foundational in group theory, [non-parametric permutation tests](https://en.wikipedia.org/wiki/Permutation_test), sorting network analysis, [matrix determinant expansions](https://en.wikipedia.org/wiki/Leibniz_formula_for_determinants), and combinatorial optimization problems such as the [traveling salesperson problem](https://en.wikipedia.org/wiki/Travelling_salesman_problem) and [quadratic assignment](https://en.wikipedia.org/wiki/Quadratic_assignment_problem). When only $k \le n$ ordered positions are selected without replacement, truncated Lehmer codes generalize directly to [$k$-arrangements](../specializations/arrangements.md).

## Lehmer Code Ranking and Group Inversion

Counting how many smaller values appear to the right of each position $j$ produces the [Lehmer code](../glossary.md#lehmer-code) $l = (l_0, \dots, l_{n-1})$ with $0 \le l_j < n - j$, whose factorial digits realize the [enumerated set abstraction](../index.md#enumerated-set-abstraction) on $S_n$[^1]:

$$
\begin{aligned}
N &= \lvert S_n \rvert = n! && \text{(factorial count)} \\
p^{-1}[p[i]] &= i \quad \text{for all } i \in \{0, \dots, n - 1\} && \text{(group inverse)} \\
\operatorname{rank}_{\text{lex}}(p) &= \sum_{j=0}^{n-1} l_j\,(n - 1 - j)!, \quad l_j = \lvert \{i > j : p_i < p_j\} \rvert && \text{(Lehmer code rank)} \\
l_j &= \left\lfloor \frac{r \bmod (n - j)!}{(n - 1 - j)!} \right\rfloor \quad \text{for } j \in \{0, \dots, n - 1\} && \text{(factorial digits)}
\end{aligned}
$$

Factorial cardinality and membership are checked by [`perm_count`][combin.permutations.perm_count] and [`perm_check`][combin.permutations.perm_check]. Because permutations are 0-based, [`perm_inv`][combin.permutations.perm_inv] computes the group inverse $p^{-1}$ directly via array scatter (`p[perm_inv(p)] == np.arange(n)`), while [`perm_lex_rank`][combin.permutations.perm_lex_rank], [`perm_lex_unrank`][combin.permutations.perm_lex_unrank], and [`perm_lex_successor`][combin.permutations.perm_lex_successor] map between permutations and their lexicographical ranks.

[^1]: Derrick H. Lehmer, "Teaching Combinatorial Tricks to a Computer," *Proceedings of Symposia in Applied Mathematics*, Vol. 10, pp. 179–193, American Mathematical Society, 1960; Donald L. Kreher and Douglas R. Stinson, *Combinatorial Algorithms: Generation, Enumeration, and Search*, Section 2.4, CRC Press, 1999.
