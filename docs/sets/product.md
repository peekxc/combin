# Products

The $k$-arity [**Cartesian product**](https://en.wikipedia.org/wiki/Cartesian_product) of $k$ sets $X_0, X_1, \dots, X_{k-1}$ is the set of all ordered $k$-tuples formed by choosing one element from each set:

$$
X_0 \times X_1 \times \dots \times X_{k-1} = \big\{\, (x_0, x_1, \dots, x_{k-1}) \;\big|\; x_i \in X_i \text{ for } 0 \le i < k \,\big\}.
$$

Identifying each finite factor $X_i$ of size $n_i = \lvert X_i \rvert$ with $\{0, 1, \dots, n_i - 1\}$ turns the product into the integer grid $[0, n_0) \times \dots \times [0, n_{k-1})$ of cardinality $N = \prod_{i=0}^{k-1} n_i$. The [mixed-radix numeral system](https://en.wikipedia.org/wiki/Mixed_radix)[^1] indexes all $N$ tuples by $\{0, 1, \dots, N - 1\}$ under **lexicographical** (`"lex"`), **colexicographical** (`"colex"`), or **reflected mixed-radix Gray** (`"gray"`) order.

=== "Lexicographical"

    ```python exec="on" source="above" result="console"
    from combin import product_rank, product_unrank, products

    dims = [2, 3]
    grid = products(dims, order="lex")
    print("Tuples on [0, 2) x [0, 3) (lex):\n", grid)
    print("Ranks:", product_rank(grid, dims=dims, order="lex"))
    print("Unrank [0, 2, 5]:\n", product_unrank([0, 2, 5], dims, order="lex"))
    ```

=== "Colexicographical"

    ```python exec="on" source="above" result="console"
    from combin import product_rank, product_unrank, products

    dims = [2, 3]
    grid = products(dims, order="colex")
    print("Tuples on [0, 2) x [0, 3) (colex):\n", grid)
    print("Ranks:", product_rank(grid, dims=dims, order="colex"))
    print("Unrank [0, 2, 5]:\n", product_unrank([0, 2, 5], dims, order="colex"))
    ```

=== "Gray"

    ```python exec="on" source="above" result="console"
    from combin import product_rank, product_unrank, products

    dims = [2, 3]
    grid = products(dims, order="gray")
    print("Tuples on [0, 2) x [0, 3) (Gray, L1 step = 1):\n", grid)
    print("Ranks:", product_rank(grid, dims=dims, order="gray"))
    print("Unrank [0, 2, 5]:\n", product_unrank([0, 2, 5], dims, order="gray"))
    ```

=== "Views"

    ```python exec="on" source="above" result="console"
    from combin import CartesianProduct

    view = CartesianProduct(["low", "high"], ["R", "G", "B"], ["x", "y"])
    print(f"Total tuples: {len(view)}, rank 0: {view[0]}, rank 7: {view[7]}")
    print("Slice view[2:5]:\n", view[2:5])
    ```

Cartesian products and mixed-radix indexing underpin [multi-dimensional array addressing](https://en.wikipedia.org/wiki/Row-_and_column-major_order), [factorial design of experiments](https://en.wikipedia.org/wiki/Factorial_experiment), hyperparameter grid search, and mechanical odometer counters.

## Mixed-Radix Ranking and Gray Order

In a mixed-radix number system with bounds $d = (n_0, n_1, \dots, n_{k-1}) \in \mathbb{N}_{\ge 1}^k$, each coordinate $x_i \in \{0, \dots, n_i - 1\}$ acts as a digit with radix $n_i$ and positional stride $S_i$[^1], realizing the [indexed family abstraction](../index.md#indexed-family-abstraction) over product spaces:

$$
\begin{aligned}
N &= \lvert \mathcal{P}(d) \rvert = \prod_{i=0}^{k-1} n_i && \text{(product cardinality)} \\
\operatorname{rank}_{\text{lex}}(x; d) &= \sum_{i=0}^{k-1} x_i \prod_{m=i+1}^{k-1} n_m && \text{(lex / row-major rank)} \\
\operatorname{rank}_{\text{colex}}(x; d) &= \sum_{i=0}^{k-1} x_i \prod_{m=0}^{i-1} n_m && \text{(colex / column-major rank)} \\
g_i &= \begin{cases} x_i, & q_i \text{ even}, \\ (n_i - 1) - x_i, & q_i \text{ odd}, \end{cases} \quad q_i = \left\lfloor \frac{r}{\prod_{m=i}^{k-1} n_m} \right\rfloor && \text{(reflected mixed-radix Gray)}
\end{aligned}
$$

| Name | Operation | Function |
| :--- | :--- | :--- |
| **Count** | $\mathcal{P}(d) \mapsto \prod_{i=0}^{k-1} n_i$ | [`product_count`][combin.product.product_count] |
| **Enumerate** | $\mathcal{P}(d) \mapsto (x_0, \dots, x_{N-1})$ | [`product_enum`][combin.product.product_enum], [`products`][combin.product.products], [`CartesianProduct`][combin.product.CartesianProduct] |
| **Rank** | $\mathcal{P}(d) \to \{0, \dots, N - 1\}$ | [`product_rank`][combin.product.product_rank] |
| **Unrank** | $\{0, \dots, N - 1\} \to \mathcal{P}(d)$ | [`product_unrank`][combin.product.product_unrank] |
| **Successor** | $(x, r) \mapsto (\operatorname{next}(x), r + 1)$ | [`product_successor`][combin.product.product_successor] |
| **Validate** | $x \mapsto [x \in \mathcal{P}(d)]$ | [`product_check`][combin.product.product_check] |

=== "Lexicographical"

    ```python exec="true" html="true"
    from docs._viz import svg_product_grid

    print(svg_product_grid("lex", dims=(3, 4)))
    ```

=== "Colexicographical"

    ```python exec="true" html="true"
    from docs._viz import svg_product_grid

    print(svg_product_grid("colex", dims=(3, 4)))
    ```

=== "Gray"

    ```python exec="true" html="true"
    from docs._viz import svg_product_grid

    print(svg_product_grid("gray", dims=(3, 4)))
    ```

## Homogeneous Grids and Batched Iteration

When all factor sets are identical ($X_0 = \dots = X_{k-1} = X$), passing `repeat=k` to `CartesianProduct` or `products` constructs the homogeneous $k$-fold power $X^k$ ($k$-tuples with replacement, of cardinality $n^k$) without duplicating the input sequence in memory:

```python exec="on" source="above" result="console"
from combin import CartesianProduct

# Homogeneous 4-tuples with replacement from {10, 20, 30} (3^4 = 81 tuples)
grid = CartesianProduct([10, 20, 30], repeat=4, batch_size=32, order="colex")
print("Grid cardinality:", len(grid))
print("Slice grid[10:14]:\n", grid[10:14])
print("Batch shapes:", [b.shape for b in grid.batched()])
```

[^1]: Donald E. Knuth, *The Art of Computer Programming, Volume 4A: Combinatorial Algorithms, Part 1*, Section 7.2.1.1 ("Generating All $n$-Tuples"), Addison-Wesley, 2011.
