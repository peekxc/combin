# Binomial

The [**binomial coefficient**](https://en.wikipedia.org/wiki/Binomial_coefficient) counts the number of $k$-element subsets of an $n$-element set:

$$
\binom{n}{k} = \frac{n!}{k!(n - k)!} = \prod_{j=1}^{k} \frac{n - k + j}{j} \qquad \text{for } 0 \le k \le n.
$$

`combin.special` and `combin.combinatorial` provide broadcasted 64-bit binomial evaluation backed by a compile-time Pascal lookup table in Rust, along with analytical lower bounds (`find_n`), threshold search (`get_max_vertex`), and exact binomial inversion (`inverse_choose`)[^1].

```python exec="on" source="above" result="console"
import numpy as np
from combin import binom, find_n, inverse_choose

# Broadcast C(n, k) across a 1D array of n values and scalar k
n_grid = np.array([5, 10, 20, 50, 67])
coeffs = binom(n_grid, 3)
print("C(n, 3) across grid:", coeffs)

# Invert C(n, 3) = 19600 back to n = 50
n_recovered = inverse_choose(19_600, k=3, exact=True)
print("Inverted C(n, 3) = 19600 -> n =", n_recovered)
print("Analytical lower bound find_n(19599, 3):", find_n(19_599, 3))
```

Fast binomial evaluation and inversion serve as the positional weight table for [Combinations](../sets/combinations.md), [Multisets](multisets.md), [Simplicial](simplicial.md), [Compositions](../sets/compositions.md), and [Balanced Sequences](../sets/balseq.md).

## Binomial Arithmetic and Inversion Rules

Unranking in the combinatorial number system requires solving the inverse binomial threshold problem: given a rank $r \in \mathbb{N}$ and subset size $k$, locate the unique integer $n^*$ satisfying $\binom{n^* - 1}{k} \le r < \binom{n^*}{k}$[^1], providing the arithmetic primitives behind the [enumerated set abstraction](../index.md#enumerated-set-abstraction) for subset-based families:

$$
\begin{aligned}
\binom{n}{k} &= \begin{cases} \prod_{j=1}^{\min(k, n-k)} \frac{n - \min(k, n-k) + j}{j}, & 0 \le k \le n, \\ 0, & \text{otherwise} \end{cases} && \text{(binomial coefficient)} \\
n_{\text{lb}}(r, k) &= \left\lceil k \exp(M(r, k)) + \frac{k - 1}{2} \right\rceil - 1 \le n^* && \text{(Stirling lower bound)} \\
w^*(r, m, n) &= \min \left\{ w \in [n_{\text{lb}}, n + 1] : \binom{w}{m} > r \right\} && \text{(threshold search)} \\
\operatorname{inv}(x, k) &= n \quad \text{such that} \quad \binom{n}{k} = x && \text{(exact inversion)}
\end{aligned}
$$

[`binom`][combin.special.binom] evaluates broadcasted 64-bit binomial coefficients (with [`binom_int_exact`][combin.special.binom_int_exact] raising `OverflowError` whenever an entry exceeds $2^{64} - 1$, such as $\binom{68}{34}$). For inversion, [`find_n`][combin.combinatorial.find_n] solves quadratic and cubic equations directly for $k \in \{1, 2, 3\}$ and evaluates a fourth-order Stirling expansion $M(r, k)$ for $k \ge 4$ to obtain a tight lower bound $n_{\text{lb}} \le n^*$[^1], which [`get_max_vertex`][combin.combinatorial.get_max_vertex] and [`inverse_choose`][combin.combinatorial.inverse_choose] refine to the exact threshold vertex $w^*$ or exact preimage $n$.

??? info "Compile-time lookup table vs. 128-bit multiplicative fallback"
    Because $\binom{67}{33} = 14{,}226{,}520{,}737{,}620{,}288{,}370 < 2^{64} < \binom{68}{34}$, every binomial coefficient with $n \le 67$ fits inside an unsigned 64-bit integer. `combin-core` embeds the complete $68 \times 68$ Pascal triangle in static read-only memory so that any evaluation with $n \le 67$ is a single cache-resident array lookup, falling back to 128-bit intermediate multiplication only when $n > 67$ and $\min(k, n - k)$ is small.

[^1]: Vladimir Kruchinin, Dmitry Kruchinin, and Yuriy Shablya, "Unranking Small Combinations of a Large Set in Co-Lexicographic Order," *Algorithms* 15(2): 36, 2022.
