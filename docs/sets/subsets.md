# Subsets

The [**power set**](https://en.wikipedia.org/wiki/Power_set) $\mathcal{P}(X)$ of a finite set $X$ is the family of all subsets of $X$ of every cardinality $k \in \{0, 1, \dots, \lvert X \rvert\}$:

$$
\mathcal{P}(X) = \big\{\, S \;\big|\; S \subseteq X \,\big\} = \bigcup_{k=0}^{\lvert X \rvert} \binom{X}{k}.
$$

Over a ground set of $n$ labeled elements $\{0, 1, \dots, n - 1\}$, each subset $S$ corresponds to its binary indicator vector $b = (b_0, b_1, \dots, b_{n-1}) \in \{0, 1\}^n$ with $b_i = \mathbf{1}_{\{i \in S\}}$. `combin` indexes all $2^n$ subsets by $\{0, 1, \dots, 2^n - 1\}$ under **lexicographical** (`"lex"`), **colexicographical** (`"colex"`), **binary reflected Gray** (`"gray"`), and **cardinality** (`"size"`) orders[^1].

=== "Lexicographical"

    ```python exec="on" source="above" result="console"
    from combin import subset_count, subset_rank, subsets

    n = 3
    mat = subsets(n, order="lex")
    print(f"Total subsets: {subset_count(n)}\n{mat}")
    print("Recovered ranks:", subset_rank(mat, order="lex"))
    ```

=== "Colexicographical"

    ```python exec="on" source="above" result="console"
    from combin import subset_count, subset_rank, subsets

    n = 3
    mat = subsets(n, order="colex")
    print(f"Total subsets: {subset_count(n)}\n{mat}")
    print("Recovered ranks:", subset_rank(mat, order="colex"))
    ```

=== "Gray"

    ```python exec="on" source="above" result="console"
    from combin import subset_count, subset_rank, subsets

    n = 3
    mat = subsets(n, order="gray")
    print(f"Total subsets: {subset_count(n)}\n{mat}")
    print("Recovered ranks:", subset_rank(mat, order="gray"))
    ```

=== "Size"

    ```python exec="on" source="above" result="console"
    from combin import subset_count, subset_rank, subsets

    n = 3
    mat = subsets(n, order="size")
    print(f"Total subsets: {subset_count(n)}\n{mat}")
    print("Recovered ranks:", subset_rank(mat, order="size"))
    ```

=== "Views"

    ```python exec="on" source="above" result="console"
    from combin import Subsets, subset_rank

    view = Subsets(["a", "b", "c"], batch_size=4, order="gray")
    print("Gray rank 2 mask:", view[2], "-> elements:", view.select(2))
    print("Recovered rank:", subset_rank(view[2], order="gray"))
    print("Batch shapes:", [b.shape for b in view.batched()])
    ```

Power-set enumeration arises in [subset-sum](https://en.wikipedia.org/wiki/Subset_sum_problem) and exact branch-and-bound search, [Boolean function](https://en.wikipedia.org/wiki/Boolean_function) truth tables, [Karnaugh maps](https://en.wikipedia.org/wiki/Karnaugh_map), and [rotary encoders](https://en.wikipedia.org/wiki/Rotary_encoder) where single-bit transitions eliminate transient false states[^1].

## Binary Indicator Representations and Orderings

Because $\{0, 1\}^n$ is the homogeneous binary [Cartesian product](product.md) $[0, 2)^n$ and simultaneously the disjoint union of $k$-combinations $\bigcup_{k=0}^n \binom{[n]}{k}$, `combin.subsets` realizes the [indexed family abstraction](../index.md#indexed-family-abstraction) over $\mathcal{P}(X)$ by delegating directly to the underlying product and combination kernels[^1]:

$$
\begin{aligned}
N &= \lvert \mathcal{P}(X) \rvert = 2^n = \sum_{k=0}^{n} \binom{n}{k} && \text{(power-set cardinality)} \\
g(r) &= r \oplus (r \gg 1) \quad \Longleftrightarrow \quad d_H\!\big(g(r),\; g((r + 1) \bmod 2^n)\big) = 1 && \text{(binary reflected Gray order)} \\
\operatorname{rank}_{\text{size}}(S) &= \sum_{j=0}^{\lvert S \rvert - 1} \binom{n}{j} + \operatorname{rank}_{\text{lex}}(S;\; n) && \text{(cardinality / shortlex order)}
\end{aligned}
$$

| Name | Operation | Function |
| :--- | :--- | :--- |
| **Count** | $\mathcal{P}(X) \mapsto 2^n$ | [`subset_count`][combin.subsets.subset_count] |
| **Enumerate** | $\mathcal{P}(X) \mapsto (b_0, \dots, b_{N-1})$ | [`subset_enum`][combin.subsets.subset_enum], [`subsets`][combin.subsets.subsets], [`Subsets`][combin.subsets.Subsets] |
| **Rank** | $\mathcal{P}(X) \to \{0, \dots, 2^n - 1\}$ | [`subset_rank`][combin.subsets.subset_rank] |
| **Unrank** | $\{0, \dots, 2^n - 1\} \to \mathcal{P}(X)$ | [`subset_unrank`][combin.subsets.subset_unrank] |
| **Successor** | $(b, r) \mapsto (\operatorname{next}(b), r + 1)$ | [`subset_successor`][combin.subsets.subset_successor] |
| **Validate** | $b \mapsto [b \in \{0, 1\}^n]$ | [`subset_check`][combin.subsets.subset_check] |

=== "Lexicographical"

    ```python exec="true" html="true"
    from docs._viz import svg_subset_cube

    print(svg_subset_cube("lex"))
    ```

=== "Colexicographical"

    ```python exec="true" html="true"
    from docs._viz import svg_subset_cube

    print(svg_subset_cube("colex"))
    ```

=== "Gray"

    ```python exec="true" html="true"
    from docs._viz import svg_subset_cube

    print(svg_subset_cube("gray"))
    ```

=== "Size"

    ```python exec="true" html="true"
    from docs._viz import svg_subset_cube

    print(svg_subset_cube("size"))
    ```

[^1]: Frank Gray, "Pulse Code Communication," U.S. Patent 2,632,058, March 1953; Donald E. Knuth, *The Art of Computer Programming, Volume 4A: Combinatorial Algorithms, Part 1*, Section 7.2.1.1 ("Generating All $n$-Tuples"), Addison-Wesley, 2011.
