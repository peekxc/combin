# Binomial

--8<-- "docs/_includes/attribution.html"

The [**binomial coefficient**](https://en.wikipedia.org/wiki/Binomial_coefficient) counts the number of $k$-element subsets of an $n$-element set:

$$
\binom{n}{k} = \frac{n!}{k!(n - k)!} = \prod_{j=1}^{k} \frac{n - k + j}{j} \qquad \text{for } 0 \le k \le n.
$$

`combin.special` provides broadcasted 64-bit binomial evaluation backed by a compile-time Pascal lookup table in Rust, along with analytical lower bounds (`find_n`), threshold search (`get_max_vertex`), and exact binomial inversion (`inverse_choose`)[^1].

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

Fast binomial evaluation and inversion serve as the positional weight table for [Combinations](../sets/combinations.md), [Subsets](../sets/subsets.md), [Multisets](multisets.md), [Simplicial](simplicial.md), [Compositions](../sets/compositions.md), and [Balanced Sequences](../sets/balseq.md).

## Binomial Arithmetic and Inversion Rules

Unranking in the combinatorial number system requires solving the inverse binomial threshold problem: given a rank $r \in \mathbb{N}$ and subset size $k$, find the unique integer $n^*$ satisfying $\binom{n^* - 1}{k} \le r < \binom{n^*}{k}$[^1]. For $k \ge 4$, `find_n` evaluates the Stirling exponent $\lambda(r, k) = \frac{\ln r}{k} + \frac{\ln(2\pi k)}{2k} + \frac{1}{12k^2} - \frac{1}{360k^4} - 1$ to obtain a tight lower bound. These primitives back the [indexed family abstraction](../sets/index.md#indexed-family-abstraction) for subset-based families:

$$
\begin{aligned}
\binom{n}{k} &= \begin{cases} \prod_{j=1}^{\min(k, n-k)} \frac{n - \min(k, n-k) + j}{j}, & 0 \le k \le n, \\ 0, & \text{otherwise} \end{cases} && \text{(binomial coefficient)} \\
n_{\text{lb}}(r, k) &= \left\lceil k \exp(\lambda(r, k)) + \frac{k - 1}{2} \right\rceil - 1 \le n^* && \text{(Stirling lower bound)} \\
w^*(r, m, n) &= \min \left\{ w \in [n_{\text{lb}}, n + 1] : \binom{w}{m} > r \right\} && \text{(threshold search)} \\
\operatorname{inv}(x, k) &= n \quad \text{such that} \quad \binom{n}{k} = x && \text{(exact inversion)}
\end{aligned}
$$

| Name | Operation | Function |
| :--- | :--- | :--- |
| **Binomial** | $(n, k) \mapsto \binom{n}{k}$ | [`binom`][combin.special.binom], [`binom_int_exact`][combin.special.binom_int_exact] |
| **Lower bound** | $(r, k) \mapsto n_{\text{lb}}(r, k)$ | [`find_n`][combin.special.find_n] |
| **Threshold search** | $(r, m, n) \mapsto w^*(r, m, n)$ | [`get_max_vertex`][combin.special.get_max_vertex] |
| **Exact inversion** | $(x, k) \mapsto n \text{ with } \binom{n}{k} = x$ | [`inverse_choose`][combin.special.inverse_choose] |

```python exec="true" html="true"
from docs._viz import svg_binom_inversion

print(svg_binom_inversion())
```

??? info "Compile-time lookup table vs. 128-bit multiplicative fallback"
    Because $\binom{67}{33} = 14{,}226{,}520{,}737{,}620{,}288{,}370 < 2^{64} < \binom{68}{34}$, every binomial coefficient with $n \le 67$ fits in an unsigned 64-bit integer. `combin-core` embeds the complete $68 \times 68$ Pascal triangle in static read-only memory so evaluations with $n \le 67$ resolve in a single cache-resident lookup. For $n > 67$ with small $\min(k, n - k)$, it falls back to 128-bit intermediate multiplication.

[^1]: Vladimir Kruchinin, Dmitry Kruchinin, and Yuriy Shablya, "Unranking Small Combinations of a Large Set in Co-Lexicographic Order," *Algorithms* 15(2): 36, 2022.
