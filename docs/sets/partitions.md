# Partitions

A [**restricted integer partition**](https://en.wikipedia.org/wiki/Integer_partition) of a positive integer $n$ into $k$ parts expresses $n$ as an unordered sum of $k$ positive integers[^1]. Ordering the summands in non-decreasing **[Restricted Standard Form (RSF)](../glossary.md#rsf)** selects a unique canonical $k$-tuple for each partition:

$$
a = (a_0, a_1, \dots, a_{k-1}) \in \mathbb{N}_{\ge 1}^k, \qquad 1 \le a_0 \le a_1 \le \dots \le a_{k-1}, \qquad \sum_{i=0}^{k-1} a_i = n.
$$

Evaluating the dynamic programming recurrence table $P(n, k)$ maps all restricted partitions of $n$ into $k$ parts bijectively to lexicographical ranks $r \in \{0, 1, \dots, P(n, k) - 1\}$.

```python exec="on" source="above" result="console"
import numpy as np
from combin import (
    npart_count,
    npart_rsf_lex_rank,
    npart_rsf_lex_unrank,
)

n, k = 8, 3
total = npart_count(n, k)
print(f"All P({n}, {k}) = {total} restricted standard-form partitions:")

# Unrank all ranks 0..total-1 in a single vectorized call
parts = npart_rsf_lex_unrank(np.arange(total), n, k)
print(parts)
print("Recovered ranks:", npart_rsf_lex_rank(parts, n, k))
```

In combinatorics, representation theory, and statistical physics, integer partitions into $k$ parts enumerate occupancy distributions of $n$ indistinguishable particles across $k$ indistinguishable non-empty energy states ([Twelvefold way](https://en.wikipedia.org/wiki/Twelvefold_way)), [Young diagrams](https://en.wikipedia.org/wiki/Young_tableau) with a fixed number of rows, and conjugacy class sizes in the [symmetric group](permutations.md). When the order of summands is significant or zero parts are allowed, see [Compositions](compositions.md).

## Recurrence Table and Lexicographical Bijection

Every RSF partition $1 \le a_0 \le \dots \le a_{k-1}$ of $n$ either begins with smallest part $a_0 = 1$ (leaving a partition of $n - 1$ into $k - 1$ parts) or has $a_0 \ge 2$ (so subtracting $1$ from all $k$ parts yields a partition of $n - k$ into $k$ parts). This dichotomy induces the recurrence and ranking bijection for the [enumerated set abstraction](../index.md#enumerated-set-abstraction) over partitions[^2]:

$$
\begin{aligned}
P(n, k) &= \begin{cases} \mathbf{1}_{\{n = 0\}}, & k = 0, \\ 0, & 0 \le n < k, \\ P(n - 1, k - 1), & k \le n < 2k, \\ P(n - 1, k - 1) + P(n - k, k), & n \ge 2k \end{cases} && \text{(DP recurrence)} \\
\operatorname{rank}_{\text{lex}}(a) &= \sum_{\text{steps } a_m > 1} P(n' - 1,\; k' - 1) && \text{(RSF lex rank)} \\
\operatorname{unrank}_{\text{lex}}(r, n, k) &: \text{compare } r < P(n - 1, k - 1) \text{ at each step} && \text{(RSF lex unrank)}
\end{aligned}
$$

[`npart_table`][combin.partition.npart_table] builds the $(n + 1) \times (k + 1)$ table of counts $P(i, j)$, and [`npart_count`][combin.partition.npart_count] returns the total $P(n, k)$. Because all $P(n - 1, k - 1)$ partitions with $a_0 = 1$ precede the $P(n - k, k)$ partitions with $a_0 \ge 2$ in lexicographical order, [`npart_rsf_lex_rank`][combin.partition.npart_rsf_lex_rank] and [`npart_rsf_lex_unrank`][combin.partition.npart_rsf_lex_unrank] walk the table in $k$ steps, complemented by [`npart_rsf_lex_successor`][combin.partition.npart_rsf_lex_successor] and [`npart_rsf_check`][combin.partition.npart_rsf_check].

[^1]: George E. Andrews, *The Theory of Partitions*, Cambridge University Press, 1998.
[^2]: Donald L. Kreher and Douglas R. Stinson, *Combinatorial Algorithms: Generation, Enumeration, and Search*, Chapter 3 ("Partitions"), CRC Press, 1999.
