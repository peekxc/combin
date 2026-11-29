# Compositions

A [**weak integer composition**](https://en.wikipedia.org/wiki/Composition_(combinatorics)) of a non-negative integer $n$ into $k$ parts is an ordered $k$-tuple of non-negative integers summing to $n$[^1]:

$$
\mathcal{W}(n, k) = \left\{\, a = (a_0, a_1, \dots, a_{k-1}) \in \mathbb{N}^k \;\middle|\; \sum_{i=0}^{k-1} a_i = n \,\right\}.
$$

Unlike [integer partitions](partitions.md) (where summands are unordered), compositions treat distinct orderings of summands as distinct elements, and the [stars-and-bars](https://en.wikipedia.org/wiki/Stars_and_bars_(combinatorics)) bijection maps all $\binom{n + k - 1}{k - 1}$ weak compositions bijectively to ranks $r \in \{0, 1, \dots, \binom{n + k - 1}{k - 1} - 1\}$.

```python exec="on" source="above" result="console"
from combin import comp_count, comp_to_rank, comps, rank_to_comp

n, k = 3, 3
print(f"All {comp_count(n, k)} weak compositions of {n} into {k} parts:")

all_c = comps(n, k, order="lex")
print(all_c)

# Vectorized ranking and unranking
ranks = comp_to_rank(all_c[:4], n=n, order="lex")
print("First 4 ranks:", ranks)
print("Unranked:\n", rank_to_comp(ranks, n=n, k=k, order="lex"))
```

Weak compositions enumerate occupancy counts of $n$ indistinguishable items placed into $k$ distinguishable bins, lattice points on a $(k - 1)$-dimensional [simplex grid](https://en.wikipedia.org/wiki/Simplex), [multinomial expansion](https://en.wikipedia.org/wiki/Multinomial_theorem) exponents $(x_0 + \dots + x_{k-1})^n$, and multivariate polynomial monomials $x_0^{a_0} \cdots x_{k-1}^{a_{k-1}}$ of total degree $n$.

## The Stars-and-Bars Bijection to Combinations

Arranging $n$ indistinguishable stars (`*`) and $k - 1$ dividing bars (`|`) in $n + k - 1$ slots places the bars at a strictly increasing $(k - 1)$-combination $0 \le c_0 < c_1 < \dots < c_{k-2} < n + k - 1$. This divider map reduces the [enumerated set abstraction](../index.md#enumerated-set-abstraction) over weak compositions in closed form to the combinadic kernels in [Combinations](combinations.md)[^1]:

$$
\begin{aligned}
N &= \binom{n + k - 1}{k - 1} = \binom{n + k - 1}{n} && \text{(stars-and-bars count)} \\
c_j &= \sum_{m=0}^{j} a_m + j \quad \text{for } j \in \{0, \dots, k - 2\} && \text{(composition }\to\text{ combination)} \\
a_0 &= c_0, \quad a_j = c_j - c_{j-1} - 1, \quad a_{k-1} = (n + k - 1) - c_{k-2} - 1 && \text{(combination }\to\text{ composition)} \\
\operatorname{rank}_{\text{lex}}(a) &= \operatorname{rank}_{\text{lex}}\!\left((c_0, \dots, c_{k-2});\; n + k - 1\right) && \text{(closed-form rank)}
\end{aligned}
$$

Because $c_j = \sum_{m \le j} a_m + j$ is order-preserving, lexicographical and colexicographical orders on compositions coincide with those on their divider combinations $(c_0, \dots, c_{k-2})$. [`comp_count`][combin.composition.comp_count] and [`comp_check`][combin.composition.comp_check] evaluate cardinality and domain validity, while [`comp_to_rank`][combin.composition.comp_to_rank], [`rank_to_comp`][combin.composition.rank_to_comp], [`comp_lex_successor`][combin.composition.comp_lex_successor], and [`comps`][combin.composition.comps] provide ranking, unranking, successor stepping, and bulk enumeration.

[^1]: Richard P. Stanley, *Enumerative Combinatorics, Volume 1*, Section 1.2 ("Sets and Multisets"), Cambridge University Press, 2011; Albert Nijenhuis and Herbert S. Wilf, *Combinatorial Algorithms for Computers and Calculators*, Chapter 5 ("Next Composition of $n$ into $k$ Parts"), Academic Press, 1978.
