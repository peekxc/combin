# Pairing

--8<-- "docs/_includes/attribution.html"

A [**pairing function**](https://en.wikipedia.org/wiki/Pairing_function) is a computable bijection between the two-dimensional lattice of non-negative integer pairs and the natural numbers[^1]:

$$
\pi : \mathbb{N}^2 \leftrightarrow \mathbb{N}, \qquad (x, y) \mapsto r = \pi(x, y).
$$

`combin.pairing` provides four $\mathbb{N}^2 \leftrightarrow \mathbb{N}$ bijections under a unified interface: **Cantor's diagonal pairing**[^1], **Szudzik's square-shell pairing**[^2], the **Rosenberg–Strong continuous shell pairing**[^3], and **2D Morton codes ([Z-order space-filling curves](https://en.wikipedia.org/wiki/Z-order_curve))**[^4].

=== "Cantor"

    ```python exec="on" source="above" result="console"
    import numpy as np
    from combin import pair_rank, pair_unrank

    ranks = np.arange(8, dtype=np.uint64)
    coords = pair_unrank(ranks, method="cantor")
    print("Pairs:", " -> ".join(f"({x},{y})" for x, y in coords))
    print("Recovered ranks:", pair_rank(coords, method="cantor"))
    ```

=== "Szudzik"

    ```python exec="on" source="above" result="console"
    import numpy as np
    from combin import pair_rank, pair_unrank

    ranks = np.arange(8, dtype=np.uint64)
    coords = pair_unrank(ranks, method="szudzik")
    print("Pairs:", " -> ".join(f"({x},{y})" for x, y in coords))
    print("Recovered ranks:", pair_rank(coords, method="szudzik"))
    ```

=== "Rosenberg–Strong"

    ```python exec="on" source="above" result="console"
    import numpy as np
    from combin import pair_rank, pair_unrank

    ranks = np.arange(8, dtype=np.uint64)
    coords = pair_unrank(ranks, method="rosenberg_strong")
    print("Pairs:", " -> ".join(f"({x},{y})" for x, y in coords))
    print("Recovered ranks:", pair_rank(coords, method="rosenberg_strong"))
    ```

=== "Morton"

    ```python exec="on" source="above" result="console"
    import numpy as np
    from combin import pair_rank, pair_unrank

    ranks = np.arange(8, dtype=np.uint64)
    coords = pair_unrank(ranks, method="morton")
    print("Pairs:", " -> ".join(f"({x},{y})" for x, y in coords))
    print("Recovered ranks:", pair_rank(coords, method="morton"))
    ```

Unlike finite indexed families, pairing functions act over the countably infinite lattice $\mathbb{N}^2$ without requiring an upfront upper bound $n$. They are foundational in set theory (proving $\lvert \mathbb{N}^2 \rvert = \lvert \mathbb{N} \rvert$ via diagonalization)[^1] and widely used in scientific computing for dynamically growing 2D spatial hash grids, sparse matrix coordinate keys, and cache-oblivious quadtree indexing[^4].

## Pairing Bijections and Space-Filling Rules

Decomposing $\mathbb{N}^2$ into $\ell_1$ diagonal shells $s = x + y$, $\ell_\infty$ square shells $m = \max(x, y)$, or interleaved binary quadtree cells extends the [indexed family abstraction](../sets/index.md#indexed-family-abstraction) to countably infinite 2D grids:

$$
\begin{aligned}
\pi_{\text{cantor}}(x, y) &= \frac{(x + y)(x + y + 1)}{2} + y && \text{(Cantor diagonal shell)} \\
\pi_{\text{szudzik}}(x, y) &= \begin{cases} x^2 + x + y, & x \ge y, \\ y^2 + x, & x < y \end{cases} && \text{(Szudzik square shell)} \\
\pi_{\text{rs}}(x, y) &= m^2 + m + x - y, \quad m = \max(x, y) && \text{(Rosenberg–Strong shell)} \\
\pi_{\text{morton}}(x, y) &= \sum_{b=0}^{31} \left( x_b \, 2^{2b} + y_b \, 2^{2b + 1} \right) && \text{(2D Morton / Z-order curve)}
\end{aligned}
$$

| Name | Operation | Function |
| :--- | :--- | :--- |
| **Enumerate** | $\mathbb{N}^2 \mapsto ((x_0, y_0), (x_1, y_1), \dots)$ | [`pair_enum`][combin.pairing.pair_enum] |
| **Rank** | $\mathbb{N}^2 \to \mathbb{N}$ | [`pair_rank`][combin.pairing.pair_rank], [`cantor_rank`][combin.pairing.cantor_rank], [`szudzik_rank`][combin.pairing.szudzik_rank], [`rosenberg_strong_rank`][combin.pairing.rosenberg_strong_rank], [`morton_rank`][combin.pairing.morton_rank] |
| **Unrank** | $\mathbb{N} \to \mathbb{N}^2$ | [`pair_unrank`][combin.pairing.pair_unrank], [`cantor_unrank`][combin.pairing.cantor_unrank], [`szudzik_unrank`][combin.pairing.szudzik_unrank], [`rosenberg_strong_unrank`][combin.pairing.rosenberg_strong_unrank], [`morton_unrank`][combin.pairing.morton_unrank] |
| **Successor** | $((x, y), r) \mapsto (\operatorname{next}(x, y), r + 1)$ | [`pair_successor`][combin.pairing.pair_successor] |
| **Validate** | $(x, y) \mapsto [(x, y) \in \mathbb{N}^2]$ | [`pair_check`][combin.pairing.pair_check] |

??? info "Exact 128-bit integer square roots (`u128::isqrt`)"
    Inverting Cantor, Szudzik, and Rosenberg–Strong ranks requires evaluating $\lfloor\sqrt{8r + 1}\rfloor$ or $\lfloor\sqrt{r}\rfloor$. Standard 64-bit IEEE-754 `float64` square roots have only 53 bits of significand precision and produce off-by-one errors for ranks $r > 2^{52}$. `combin-core` evaluates all pairing inverses using Rust's exact 128-bit integer square root (`u128::isqrt`), guaranteeing exact round-trip bijectivity across the entire 64-bit rank domain $0 \le r \le 2^{64} - 1$.

## Comparing Shell Packing and Z-Order Quadtrees

On a $6 \times 6$ lattice $[0, 6)^2$, Szudzik and Rosenberg–Strong pack all 36 cells contiguously onto $\{0, 1, \dots, 35\}$. Morton packs power-of-two quadtree blocks such as $[0, 4)^2$ onto $\{0, \dots, 15\}$, while Cantor fills the triangular prefix $x + y < 6$ onto $\{0, \dots, 20\}$ with its outer diagonals extending past the grid boundary:

=== "Cantor"

    ```python exec="true" html="true" source="above"
    import numpy as np
    from combin import cantor_rank
    from docs._viz import svg_pairing_grid  # markdown-exec: hide

    Y, X = np.meshgrid(np.arange(6), np.arange(6), indexing="ij")
    grid = cantor_rank(np.column_stack([X.ravel(), Y.ravel()])).reshape(6, 6)
    print(svg_pairing_grid("cantor", grid))  # markdown-exec: hide
    ```

=== "Szudzik"

    ```python exec="true" html="true" source="above"
    import numpy as np
    from combin import szudzik_rank
    from docs._viz import svg_pairing_grid  # markdown-exec: hide

    Y, X = np.meshgrid(np.arange(6), np.arange(6), indexing="ij")
    grid = szudzik_rank(np.column_stack([X.ravel(), Y.ravel()])).reshape(6, 6)
    print(svg_pairing_grid("szudzik", grid))  # markdown-exec: hide
    ```

=== "Rosenberg–Strong"

    ```python exec="true" html="true" source="above"
    import numpy as np
    from combin import rosenberg_strong_rank
    from docs._viz import svg_pairing_grid  # markdown-exec: hide

    Y, X = np.meshgrid(np.arange(6), np.arange(6), indexing="ij")
    pairs = np.column_stack([X.ravel(), Y.ravel()])
    grid = rosenberg_strong_rank(pairs).reshape(6, 6)
    print(svg_pairing_grid("rosenberg_strong", grid))  # markdown-exec: hide
    ```

=== "Morton"

    ```python exec="true" html="true" source="above"
    import numpy as np
    from combin import morton_rank
    from docs._viz import svg_pairing_grid  # markdown-exec: hide

    Y, X = np.meshgrid(np.arange(6), np.arange(6), indexing="ij")
    grid = morton_rank(np.column_stack([X.ravel(), Y.ravel()])).reshape(6, 6)
    print(svg_pairing_grid("morton", grid))  # markdown-exec: hide
    ```

[^1]: Georg Cantor, "Ein Beitrag zur Mannigfaltigkeitslehre," *Journal für die reine und angewandte Mathematik* 84: 242–258, 1878.
[^2]: Matthew Szudzik, "An Elegant Pairing Function," Wolfram Science Conference, NKS 2006.
[^3]: Arnold L. Rosenberg and H. Raymond Strong, "Addressing Arrays by Shells," *IBM Technical Disclosure Bulletin* 14(10): 3026–3028, 1972.
[^4]: Guy M. Morton, *A Computer Oriented Geodetic Data Base and a New Technique in File Sequencing*, IBM Ltd., Ottawa, 1966.
