# Multisets

A [**$k$-multiset**](https://en.wikipedia.org/wiki/Multiset) (or **$k$-combination with replacement**) drawn from a set $X$ is an unordered selection of $k$ elements from $X$ in which repetitions are permitted[^1]. Indexing an $n$-element set by $\{0, 1, \dots, n - 1\}$ represents each $k$-multiset canonically as a non-decreasing $k$-tuple:

$$
m = (m_0, m_1, \dots, m_{k-1}), \qquad 0 \le m_0 \le m_1 \le \dots \le m_{k-1} < n.
$$

Rather than introducing a separate number system, `combin` maps all $\left(\!\binom{n}{k}\!\right) = \binom{n + k - 1}{k}$ multisets bijectively to ranks $r \in \{0, 1, \dots, \binom{n + k - 1}{k} - 1\}$ by shifting them to strict $k$-combinations in [Combinations](../sets/combinations.md).

```python exec="on" source="above" result="console"
import numpy as np
from combin import multiset_count, multiset_to_rank, rank_to_multiset

n, k = 4, 3
print(f"Total {k}-multisets of {n} elements: {multiset_count(n, k)}")

ranks = np.array([0, 1, 10, 19], dtype=np.uint64)
ms = rank_to_multiset(ranks, k=k, n=n, order="lex")
print("Unranked multisets:\n", ms)
print("Recovered ranks:", multiset_to_rank(ms, n=n, order="lex"))
```

In algebra, statistics, and statistical mechanics, $k$-multisets index degree-$k$ homogeneous monomials in $n$ variables, [bootstrap resampling](https://en.wikipedia.org/wiki/Bootstrapping_(statistics)) draws of size $k$, and [Bose–Einstein occupancy states](https://en.wikipedia.org/wiki/Bose%E2%80%93Einstein_statistics) of $k$ indistinguishable bosons across $n$ quantum states. For $k = 2$, 2-multisets $(i, j)$ with $0 \le i \le j < n$ index the $\binom{n + 1}{2}$ upper-triangular entries of a symmetric $n \times n$ matrix *including* the main diagonal.

## The Shift Bijection to Combinations

Adding the 0-based coordinate index $i \in \{0, \dots, k - 1\}$ to each entry $m_i$ transforms any non-decreasing $k$-multiset into a strictly increasing $k$-combination in $\{0, 1, \dots, n + k - 2\}$, extending the [enumerated set abstraction](../index.md#enumerated-set-abstraction) to combinations with replacement[^1]:

$$
\begin{aligned}
\left(\!\binom{n}{k}\!\right) &= \binom{n + k - 1}{k} && \text{(multiset cardinality)} \\
c_i &= m_i + i \quad \Longleftrightarrow \quad 0 \le c_0 < c_1 < \dots < c_{k-1} < n + k - 1 && \text{(forward shift bijection)} \\
m_i &= c_i - i \quad \text{for } i \in \{0, \dots, k - 1\} && \text{(inverse shift bijection)} \\
\operatorname{rank}(m;\; n, k) &= \operatorname{rank}_{\text{comb}}\!\left((m_0, m_1 + 1, \dots, m_{k-1} + k - 1);\; n + k - 1, k\right) && \text{(induced rank)}
\end{aligned}
$$

Because $c_i = m_i + i$ adds a fixed offset per coordinate, it preserves both `"lex"` and `"colex"` ordering. [`multiset_count`][combin.combinatorial.multiset_count] and [`multiset_check`][combin.combinatorial.multiset_check] evaluate cardinality and domain validity, while [`multiset_to_rank`][combin.combinatorial.multiset_to_rank], [`rank_to_multiset`][combin.combinatorial.rank_to_multiset], and [`multiset_lex_successor`][combin.combinatorial.multiset_lex_successor] delegate directly to the combinadic kernels.

[^1]: Richard P. Stanley, *Enumerative Combinatorics, Volume 1*, Section 1.2 ("Sets and Multisets"), Cambridge University Press, 2011.
