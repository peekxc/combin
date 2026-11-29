# Products

The $k$-arity [**Cartesian product**](https://en.wikipedia.org/wiki/Cartesian_product) of $k$ sets $X_0, X_1, \dots, X_{k-1}$ is the set of all ordered $k$-tuples formed by choosing one element from each set:

$$
X_0 \times X_1 \times \dots \times X_{k-1} = \big\{\, (x_0, x_1, \dots, x_{k-1}) \;\big|\; x_i \in X_i \text{ for } 0 \le i < k \,\big\}.
$$

Indexing each set of size $n_i = \lvert X_i \rvert$ by its 0-based positions $\{0, 1, \dots, n_i - 1\}$ via the [mixed-radix numeral system](https://en.wikipedia.org/wiki/Mixed_radix)[^1] maps all $N = \prod_{i=0}^{k-1} n_i$ tuples bijectively to ranks $r \in \{0, 1, \dots, N - 1\}$ under a chosen order, such as **lexicographical** or **colexicographical** order.

```python exec="on" source="above" result="console"
import numpy as np
from combin import CartesianProduct, product_to_rank, rank_to_product

# Lazy, indexable CartesianProduct view over arbitrary component sequences
view = CartesianProduct(["low", "high"], ["R", "G", "B"], ["x", "y"])
print(f"Total tuples: {len(view)}, rank 0: {view[0]}, rank 7: {view[7]}")
print("Slice view[2:5]:\n", view[2:5])

# Vectorized ranking and unranking on a mixed-radix grid [0, 2) x [0, 3) x [0, 2)
dims = [2, 3, 2]
ranks = np.array([0, 1, 4, 8], dtype=np.uint64)
tuples_lex = rank_to_product(ranks, dims=dims, order="lex")
print("Unranked tuples:\n", tuples_lex)
print("Recovered ranks:", product_to_rank(tuples_lex, dims=dims, order="lex"))
```

Cartesian products and mixed-radix indexing underpin [multi-dimensional array addressing](https://en.wikipedia.org/wiki/Row-_and_column-major_order), [factorial design of experiments](https://en.wikipedia.org/wiki/Factorial_experiment), hyperparameter grid search, and mechanical odometer counters.

## Mixed-Radix Ranking and Unranking

In a mixed-radix number system with bounds $d = (n_0, n_1, \dots, n_{k-1}) \in \mathbb{N}_{\ge 1}^k$, each coordinate $x_i \in \{0, \dots, n_i - 1\}$ acts as a digit with radix $n_i$ and positional stride $S_i$[^1], realizing the [enumerated set abstraction](../index.md#enumerated-set-abstraction) over product spaces:

$$
\begin{aligned}
N &= \lvert \mathcal{P}(d) \rvert = \prod_{i=0}^{k-1} n_i && \text{(product cardinality)} \\
\operatorname{rank}_{\text{lex}}(x; d) &= \sum_{i=0}^{k-1} x_i \prod_{m=i+1}^{k-1} n_m && \text{(lex / row-major rank)} \\
\operatorname{rank}_{\text{colex}}(x; d) &= \sum_{i=0}^{k-1} x_i \prod_{m=0}^{i-1} n_m && \text{(colex / column-major rank)} \\
x_i &= \left\lfloor \frac{r}{S_i} \right\rfloor \bmod n_i && \text{(mixed-radix digit extraction)}
\end{aligned}
$$

The cardinality $N$ and domain membership $0 \le x_i < n_i$ are checked by [`product_count`][combin.product.product_count] and [`product_check`][combin.product.product_check]. Under `order="lex"` ([`product_rank_lex`][combin.product.product_rank_lex], [`product_unrank_lex`][combin.product.product_unrank_lex]), the rightmost coordinate $x_{k-1}$ varies fastest with unit stride $S_{k-1} = 1$; under `order="colex"` ([`product_rank_colex`][combin.product.product_rank_colex], [`product_unrank_colex`][combin.product.product_unrank_colex]), the leftmost coordinate $x_0$ has unit stride $S_0 = 1$. Both orders are unified under [`product_to_rank`][combin.product.product_to_rank], [`rank_to_product`][combin.product.rank_to_product], [`product_successor`][combin.product.product_successor], and [`products`][combin.product.products].

## Homogeneous Grids and Batched Iteration

When all factor sets are identical ($X_0 = \dots = X_{k-1} = X$), passing `repeat=k` to [`CartesianProduct`][combin.product.CartesianProduct] or [`products`][combin.product.products] constructs the homogeneous $k$-fold power $X^k$ ($k$-tuples with replacement, of cardinality $n^k$) without duplicating the input sequence in memory:

```python exec="on" source="above" result="console"
from combin import CartesianProduct

# Homogeneous 4-tuples with replacement from {10, 20, 30} (3^4 = 81 tuples)
grid = CartesianProduct([10, 20, 30], repeat=4, batch_size=32, order="colex")
print("Grid cardinality:", len(grid))
print("Slice grid[10:14]:\n", grid[10:14])
print("Batch shapes:", [b.shape for b in grid.batched()])
```

[^1]: Donald E. Knuth, *The Art of Computer Programming, Volume 4A: Combinatorial Algorithms, Part 1*, Section 7.2.1.1 ("Generating All $n$-Tuples"), Addison-Wesley, 2011.
