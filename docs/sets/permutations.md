# Permutations

A [**permutation**](https://en.wikipedia.org/wiki/Permutation) of a finite set $X$ is a bijection from $X$ to itself, or equivalently an ordered arrangement of all elements of $X$ without repetition:

$$
S_X = \big\{\, p : X \to X \;\big|\; p \text{ is bijective} \,\big\}.
$$

Identifying an $n$-element set $X$ with $\{0, 1, \dots, n - 1\}$ identifies $S_X$ with the [symmetric group](https://en.wikipedia.org/wiki/Symmetric_group) $S_n$, where each permutation is written in one-line notation as $p = (p_0, p_1, \dots, p_{n-1})$ with $p_i = p(i)$. The [factorial number system](https://en.wikipedia.org/wiki/Factorial_number_system) ([*Lehmer code*](https://en.wikipedia.org/wiki/Lehmer_code)) and the [Steinhaus–Johnson–Trotter](https://en.wikipedia.org/wiki/Steinhaus%E2%80%93Johnson%E2%80%93Trotter_algorithm) Gray order[^1] then index $S_n$ bijectively by $\{0, 1, \dots, n! - 1\}$.

=== "Lexicographical"

    ```python exec="on" source="above" result="console"
    from combin import perm_count, perm_inv, perm_rank, perm_unrank, perms

    all_p = perms(3, order="lex")
    print(f"All 3! = {perm_count(3)} permutations (lex):\n", all_p)
    print("Ranks:", perm_rank(all_p, order="lex"))

    p = perm_unrank(4, n=3, order="lex")
    print("Rank 4:", p, "-> inverse:", perm_inv(p))
    ```

=== "Gray"

    ```python exec="on" source="above" result="console"
    from combin import perm_count, perm_inv, perm_rank, perm_unrank, perms

    all_p = perms(3, order="gray")
    print(f"All 3! = {perm_count(3)} permutations (Gray, adjacent swaps):\n", all_p)
    print("Ranks:", perm_rank(all_p, order="gray"))

    p = perm_unrank(4, n=3, order="gray")
    print("Rank 4:", p, "-> inverse:", perm_inv(p))
    ```

Permutations are foundational in group theory, [non-parametric permutation tests](https://en.wikipedia.org/wiki/Permutation_test), sorting network analysis, [matrix determinant expansions](https://en.wikipedia.org/wiki/Leibniz_formula_for_determinants), and combinatorial optimization problems such as the [traveling salesperson problem](https://en.wikipedia.org/wiki/Travelling_salesman_problem) and [quadratic assignment](https://en.wikipedia.org/wiki/Quadratic_assignment_problem). When only $k \le n$ ordered positions are selected without replacement, truncated Lehmer codes generalize directly to [$k$-arrangements](../specializations/arrangements.md).

## Lehmer Code Ranking and Gray Order

Counting how many smaller values appear to the right of each position $j$ yields the [Lehmer code](../glossary.md#lehmer-code) $l = (l_0, \dots, l_{n-1})$ with $0 \le l_j < n - j$. Its factorial digits realize the [indexed family abstraction](../index.md#indexed-family-abstraction) under `order="lex"`, while alternating insertion sweeps produce the Steinhaus–Johnson–Trotter minimal-change order under `order="gray"`[^1]:

$$
\begin{aligned}
N &= \lvert S_n \rvert = n! && \text{(factorial count)} \\
p^{-1}[p[i]] &= i \quad \text{for all } i \in \{0, \dots, n - 1\} && \text{(group inverse)} \\
\operatorname{rank}_{\text{lex}}(p) &= \sum_{j=0}^{n-1} l_j\,(n - 1 - j)!, \quad l_j = \lvert \{i > j : p_i < p_j\} \rvert && \text{(Lehmer code rank)} \\
l_j &= \left\lfloor \frac{r \bmod (n - j)!}{(n - 1 - j)!} \right\rfloor \quad \text{for } j \in \{0, \dots, n - 1\} && \text{(factorial digits)}
\end{aligned}
$$

| Name | Operation | Function |
| :--- | :--- | :--- |
| **Count** | $S_n \mapsto n!$ | [`perm_count`][combin.permutations.perm_count] |
| **Enumerate** | $S_n \mapsto (p_0, \dots, p_{N-1})$ | [`perm_enum`][combin.permutations.perm_enum], [`perms`][combin.permutations.perms] |
| **Rank** | $S_n \to \{0, \dots, n! - 1\}$ | [`perm_rank`][combin.permutations.perm_rank] |
| **Unrank** | $\{0, \dots, n! - 1\} \to S_n$ | [`perm_unrank`][combin.permutations.perm_unrank] |
| **Successor** | $(p, r) \mapsto (\operatorname{next}(p), r + 1)$ | [`perm_successor`][combin.permutations.perm_successor] |
| **Validate** | $p \mapsto [p \in S_n]$ | [`perm_check`][combin.permutations.perm_check] |
| **Invert** | $p \mapsto p^{-1}$ | [`perm_inv`][combin.permutations.perm_inv] |

=== "Lexicographical"

    ```python exec="true" html="true"
    from docs._viz import svg_perm_permutohedron

    print(svg_perm_permutohedron("lex"))
    ```

=== "Gray"

    ```python exec="true" html="true"
    from docs._viz import svg_perm_permutohedron

    print(svg_perm_permutohedron("gray"))
    ```

[^1]: Derrick H. Lehmer, "Teaching Combinatorial Tricks to a Computer," *Proceedings of Symposia in Applied Mathematics*, Vol. 10, pp. 179–193, American Mathematical Society, 1960; Donald L. Kreher and Douglas R. Stinson, *Combinatorial Algorithms: Generation, Enumeration, and Search*, Section 2.4, CRC Press, 1999.
