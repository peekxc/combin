# Balanced Sequences

A **balanced sequence** (or [**Dyck word**](https://en.wikipedia.org/wiki/Dyck_language), after Walther von Dyck) of order $n$ is a binary sequence of $n$ zeros (`0`, an opening bracket `(` or lattice up-step $+1$) and $n$ ones (`1`, a closing bracket `)` or lattice down-step $-1$) such that no prefix contains more ones than zeros[^1]:

$$
\mathcal{D}_n = \left\{\, t = (t_0, \dots, t_{2n-1}) \in \{0, 1\}^{2n} \;\middle|\; \sum_{i=0}^{2n-1} (1 - 2t_i) = 0 \;\text{ and }\; \sum_{i=0}^{m} (1 - 2t_i) \ge 0 \;\;\forall\, m < 2n \,\right\}.
$$

The number of balanced sequences of length $2n$ is the $n$-th [**Catalan number**](https://en.wikipedia.org/wiki/Catalan_number) $C_n = \frac{1}{n + 1}\binom{2n}{n}$, and ballot lattice path counting maps $\mathcal{D}_n$ bijectively to lexicographical ranks $r \in \{0, 1, \dots, C_n - 1\}$.

```python exec="on" source="above" result="console"
import numpy as np
from combin import bal_seq_enum, bal_seq_rank, bal_seq_unrank

n = 3
total = bal_seq_enum(n)
print(f"All C_{n} = {total} balanced sequences of length {2 * n}:")

# Batch-unrank all C_3 = 5 balanced sequences at once
seqs = bal_seq_unrank(np.arange(total), n)
for r, seq in enumerate(seqs):
    brackets = "".join("(" if b == 0 else ")" for b in seq)
    print(f"  rank {r}: {seq}  {brackets}")
print("Recovered ranks:", bal_seq_rank(seqs, n=n))
```

Balanced sequences are isomorphic to hundreds of Catalan-enumerated structures across computer science and combinatorics, including matched parenthesis expressions in recursive-descent parsers, ordered [full binary trees](https://en.wikipedia.org/wiki/Binary_tree) with $n + 1$ leaves, monotonic [lattice paths](https://en.wikipedia.org/wiki/Lattice_path) not crossing the diagonal, [polygon triangulations](https://en.wikipedia.org/wiki/Polygon_triangulation) of a convex $(n + 2)$-gon, and [stack-sortable permutations](https://en.wikipedia.org/wiki/Stack-sortable_permutation)[^1].

## Catalan Enumeration and Ballot Lattice Ranking

Viewing a prefix $(t_0, \dots, t_{x-1})$ of length $x$ as a lattice walk from $(0, 0)$ to $(x, y)$ at height $y = \sum_{i=0}^{x-1} (1 - 2t_i) \ge 0$, [André's reflection principle](https://en.wikipedia.org/wiki/Reflection_principle) counts the exact number of valid Dyck completions $M(n, x, y)$ from $(x, y)$ to $(2n, 0)$[^1], realizing the [enumerated set abstraction](../index.md#enumerated-set-abstraction) over $\mathcal{D}_n$:

$$
\begin{aligned}
C_n &= \frac{1}{n + 1}\binom{2n}{n} && \text{(Catalan cardinality)} \\
M(n, x, y) &= \binom{2n - x}{n - \frac{x + y}{2}} - \binom{2n - x}{n - 1 - \frac{x + y}{2}} && \text{(mountain completions)} \\
\operatorname{rank}_{\text{lex}}(t) &= \sum_{x=1}^{2n-1} t_{x-1} \, M(n,\; x,\; y_{x-1} + 1) && \text{(lattice path rank)}
\end{aligned}
$$

Catalan cardinalities $C_n$ and sequence validity are evaluated by [`bal_seq_enum`][combin.balseq.bal_seq_enum] and [`bal_seq_check`][combin.balseq.bal_seq_check], while [`mountain`][combin.balseq.mountain] computes $M(n, x, y)$ whenever $x + y \le 2n$ and $x \equiv y \pmod 2$ (and $0$ otherwise). At each step $x$, placing a `1` (down-step) skips past all $M(n, x, y_{x-1} + 1)$ valid sequences that would have placed a `0` (up-step), which [`bal_seq_rank`][combin.balseq.bal_seq_rank], [`bal_seq_unrank`][combin.balseq.bal_seq_unrank], and [`bal_seq_successor`][combin.balseq.bal_seq_successor] use to rank, unrank, and step through $\mathcal{D}_n$.

[^1]: Richard P. Stanley, *Catalan Numbers*, Cambridge University Press, 2015; Donald L. Kreher and Douglas R. Stinson, *Combinatorial Algorithms: Generation, Enumeration, and Search*, Section 3.4, CRC Press, 1999.
