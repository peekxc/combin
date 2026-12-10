# Indexed Families

--8<-- "docs/_includes/attribution.html"

Every combinatorial structure in `combin` is represented *implicitly* as an indexed number system that maps objects bijectively to contiguous 0-based integer ranks without materializing elements in memory. This overview summarizes the shared computational interface, the lazy [`IndexedFamily`][combin.utility.IndexedFamily] view protocol and [`DisjointUnion`][combin.utility.DisjointUnion] combinator, and the full catalog of native families and extensions.

## Indexed Family Abstraction

Each combinatorial family $\mathcal{C}$ exposes a uniform set of vectorized operations and a lazy `Sequence`-like view[^1]:

| Name | Operation | Convention | Description |
| :--- | :------ | :--- | :--- |
| **Count** | $\mathcal{C} \mapsto \lvert \mathcal{C} \rvert$ | `*_count` | Compute the exact 64-bit cardinality $N = \lvert \mathcal{C} \rvert$ |
| **Enumerate** | $\mathcal{C} \mapsto (x_0, \dots, x_{N-1})$ | `*_enum`, plural, view | Stream elements lazily, slice via `IndexedFamily`, or materialize in bulk |
| **Rank** | $\mathcal{C} \to \{0, \dots, N - 1\}$ | `*_rank` | Map an object $x \in \mathcal{C}$ to its rank $r$ under a total order |
| **Unrank** | $\{0, \dots, N - 1\} \to \mathcal{C}$ | `*_unrank` | Invert rank $r$ back to $x \in \mathcal{C}$ |
| **Sample** | $x \sim \operatorname{Unif}(\mathcal{C})$ | `*_unrank(r)` | Draw uniform integer ranks $r \in [0, N)$ and unrank on demand |
| **Successor** | $(x, r) \mapsto (\operatorname{next}(x), r + 1)$ | `*_successor` | Step locally from rank $r$ to $r + 1$ |
| **Validate** | $x \mapsto [x \in \mathcal{C}]$ | `*_check` | Test structural membership and domain invariants |
| **Canonicalize** | $x \mapsto \operatorname{rep}([x]_\sim)$ | `is_sorted=False` | Normalize representatives under symmetry |

This closely mirrors SageMath's "[Enumerated Sets](https://doc.sagemath.org/html/en/reference/categories/sage/categories/enumerated_sets.html)" abstraction, while supporting arbitrary composition of lazy views via `CartesianProduct` and `DisjointUnion`.

## Families and Extensions

All element indices and ranks across `combin` are **0-based**:

| Category | Page | Mathematical Space | Cardinality |
| :--- | :--- | :--- | :--- |
| **Indexed Families** | [Products](product.md) | $\mathcal{G}(d) = [0, n_0) \times \dots \times [0, n_{k-1})$ | $\prod_{j=0}^{k-1} n_j$ or $n^k$ |
| | [Combinations](combinations.md) | $0 \le c_0 < \dots < c_{k-1} < n$ | $\binom{n}{k}$ |
| | [Subsets](subsets.md) | Power set $\mathcal{P}(\{0, \dots, n - 1\}) \cong \{0, 1\}^n$ | $2^n$ |
| | [Permutations](permutations.md) | Bijections $S_n$ on $\{0, \dots, n - 1\}$ | $n!$ |
| | [Partitions](partitions.md) | $\Pi(n, k)$: $1 \le a_0 \le \dots \le a_{k-1},\; \sum a_i = n$ | $P(n, k)$ |
| | [Balanced Sequences](balseq.md) | Dyck paths $\mathcal{D}_n \subset \{0, 1\}^{2n}$ | $C_n = \frac{1}{n + 1}\binom{2n}{n}$ |
| | [Compositions](compositions.md) | $\mathcal{W}(n, k)$: $a_0 + \dots + a_{k-1} = n,\; a_i \ge 0$ | $\binom{n + k - 1}{k - 1}$ |
| **Extensions** | [Multisets](../specializations/multisets.md) | $0 \le m_0 \le \dots \le m_{k-1} < n$ | $\left(\!\binom{n}{k}\!\right) = \binom{n + k - 1}{k}$ |
| | [Arrangements](../specializations/arrangements.md) | Distinct $k$-tuples $\mathcal{A}(X, k) \subset \{0, \dots, n - 1\}^k$ | $(n)_k = \frac{n!}{(n - k)!}$ |
| | [Simplicial](../specializations/simplicial.md) | Boundary faces $\partial_{k-1} : \Delta_{k-1} \to \Delta_{k-2}^k$ | $k$ faces per $(k - 1)$-simplex |
| | [Trees](../specializations/trees.md) | Labeled trees $\mathcal{T}_n$ & Prüfer codes on $n$ nodes | $n^{n - 2}$ |
| | [Pairing](../specializations/pairing.md) | Cantor, Szudzik, Rosenberg–Strong, Morton | $\mathbb{N}^2 \leftrightarrow \mathbb{N}$ |
| | [Binomial](../specializations/special.md) | Broadcasted $\binom{n}{k}$, `find_n`, `inverse_choose` | $\binom{n}{k} < 2^{64}$ |

[^1]: Donald E. Knuth, *The Art of Computer Programming, Volume 4A: Combinatorial Algorithms, Part 1*, Addison-Wesley, 2011; Donald L. Kreher and Douglas R. Stinson, *Combinatorial Algorithms: Generation, Enumeration, and Search*, CRC Press, 1999.