# Pairing

A [**pairing function**](https://en.wikipedia.org/wiki/Pairing_function) is a computable bijection between the two-dimensional lattice of non-negative integer pairs and the natural numbers[^1]:

$$
\pi : \mathbb{N}^2 \leftrightarrow \mathbb{N}, \qquad (x, y) \mapsto r = \pi(x, y).
$$

`combin.pairing` provides four $\mathbb{N}^2 \leftrightarrow \mathbb{N}$ bijections—**Cantor's diagonal pairing**, **Szudzik's square-shell pairing**, the **Rosenberg–Strong continuous shell pairing**, and **2D Morton codes ([Z-order space-filling curves](https://en.wikipedia.org/wiki/Z-order_curve))**—under a unified ranking and unranking interface (`pair_to_rank`, `rank_to_pair`, `pair_successor`, and `pair_check`).

```python exec="on" source="above" result="console"
import numpy as np
from combin import pair_to_rank, rank_to_pair

# Unrank the first 8 natural numbers under all four 2D pairing curves
ranks = np.arange(8, dtype=np.uint64)
for method in ("cantor", "szudzik", "rosenberg_strong", "morton"):
    coords = rank_to_pair(ranks, method=method)
    pairs_str = " -> ".join(f"({x},{y})" for x, y in coords)
    print(f"{method:16s}: {pairs_str}")
    assert np.array_equal(pair_to_rank(coords, method=method), ranks)
```

Unlike finite enumerated sets, pairing functions act over the countably infinite lattice $\mathbb{N}^2$ without requiring an upfront upper bound $n$. They are foundational in set theory (proving $\lvert \mathbb{N}^2 \rvert = \lvert \mathbb{N} \rvert$ via diagonalization)[^1] and widely used in scientific computing for dynamically growing 2D spatial hash grids, sparse matrix coordinate keys, and cache-oblivious [quadtree](https://en.wikipedia.org/wiki/Quadtree) indexing[^4].

## Pairing Bijections and Space-Filling Rules

Decomposing $\mathbb{N}^2$ into $\ell_1$ diagonal shells $s = x + y$, $\ell_\infty$ square shells $m = \max(x, y)$, or interleaved binary quadtree cells extends the [enumerated set abstraction](../index.md#enumerated-set-abstraction) to countably infinite 2D grids:

$$
\begin{aligned}
\pi_{\text{cantor}}(x, y) &= \frac{(x + y)(x + y + 1)}{2} + y && \text{(Cantor diagonal shell)} \\
\pi_{\text{szudzik}}(x, y) &= \begin{cases} x^2 + x + y, & x \ge y, \\ y^2 + x, & x < y \end{cases} && \text{(Szudzik square shell)} \\
\pi_{\text{rs}}(x, y) &= m^2 + m + x - y, \quad m = \max(x, y) && \text{(Rosenberg–Strong shell)} \\
\pi_{\text{morton}}(x, y) &= \sum_{b=0}^{31} \left( x_b \, 2^{2b} + y_b \, 2^{2b + 1} \right) && \text{(2D Morton / Z-order curve)}
\end{aligned}
$$

Cantor's pairing ([`cantor_rank`][combin.pairing.cantor_rank], [`cantor_unrank`][combin.pairing.cantor_unrank]) sweeps across triangular shells $\frac{(x+y)(x+y+1)}{2} = \binom{x+y+1}{2}$, connecting directly to 2-combinations in [Combinations](../sets/combinations.md). Szudzik's pairing ([`szudzik_rank`][combin.pairing.szudzik_rank], [`szudzik_unrank`][combin.pairing.szudzik_unrank])[^2] and the Rosenberg–Strong pairing ([`rosenberg_strong_rank`][combin.pairing.rosenberg_strong_rank], [`rosenberg_strong_unrank`][combin.pairing.rosenberg_strong_unrank])[^3] expand by square shells $m = \max(x, y)$ so that any $M \times M$ bounding box $[0, M)^2$ maps bijectively onto $[0, M^2)$ with 100% packing efficiency. Morton codes ([`morton_rank`][combin.pairing.morton_rank], [`morton_unrank`][combin.pairing.morton_unrank])[^4] interleave the 32 bits of $x$ (even bits) and $y$ (odd bits) via 64-bit magic-mask dilation (`0x5555555555555555`) to preserve 2D quadtree locality.

??? info "Exact 128-bit integer square roots (`u128::isqrt`)"
    Inverting Cantor, Szudzik, and Rosenberg–Strong ranks requires evaluating $\lfloor\sqrt{8r + 1}\rfloor$ or $\lfloor\sqrt{r}\rfloor$. Standard 64-bit IEEE-754 `float64` square roots have only 53 bits of significand precision and produce off-by-one errors for ranks $r > 2^{52}$. `combin-core` evaluates all pairing inverses using Rust's exact 128-bit integer square root (`u128::isqrt`), guaranteeing exact round-trip bijectivity across the entire 64-bit rank domain $0 \le r \le 2^{64} - 1$.

## Comparing Shell Packing and Z-Order Quadtrees

On a $4 \times 4$ grid $[0, 4)^2$, Szudzik, Rosenberg–Strong, and Morton codes all map the 16 grid cells bijectively onto ranks $\{0, 1, \dots, 15\}$, whereas Cantor's diagonal traversal reaches rank $24$ at $(3, 3)$ because its triangular shells extend out to $(6, 0)$ and $(0, 6)$:

```python exec="on" source="above" result="console"
import numpy as np
from combin import cantor_rank, morton_rank, rosenberg_strong_rank, szudzik_rank

# Build the (16, 2) coordinate grid for (x, y) in {0, 1, 2, 3}^2
Y, X = np.meshgrid(np.arange(4), np.arange(4), indexing="ij")
pairs = np.column_stack([X.ravel(), Y.ravel()])

for name, fn in [
    ("Cantor (triangular)", cantor_rank),
    ("Szudzik (square shell)", szudzik_rank),
    ("Rosenberg-Strong (L-shell)", rosenberg_strong_rank),
    ("Morton (2D Z-order)", morton_rank),
]:
    grid = fn(pairs).reshape(4, 4)
    print(f"{name} 4x4 rank table (rows=y, cols=x):\n{grid}\n")
```

[^1]: Georg Cantor, "Ein Beitrag zur Mannigfaltigkeitslehre," *Journal für die reine und angewandte Mathematik* 84: 242–258, 1878.
[^2]: Matthew Szudzik, "An Elegant Pairing Function," Wolfram Science Conference, NKS 2006.
[^3]: Arnold L. Rosenberg and H. Raymond Strong, "Addressing Arrays by Shells," *IBM Technical Disclosure Bulletin* 14(10): 3026–3028, 1972.
[^4]: Guy M. Morton, *A Computer Oriented Geodetic Data Base and a New Technique in File Sequencing*, IBM Ltd., Ottawa, 1966.
