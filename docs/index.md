# `combin` — Indexed Combinatorial Families

`combin` is a Python + Rust combinatorics package centered on *indexing combinatorial families* under a common interface using fast, vectorized algorithms for their counting, ranking, unranking, sampling, successor generation, and structural validation[^1].

Rather than relying on a [computer algebra system](https://en.wikipedia.org/wiki/Computer_algebra_system) (CAS) to handle computations symbolically—such as [SymPy](https://www.sympy.org/en/index.html), [Sage](https://www.sagemath.org/), or [Mathematica](https://www.wolfram.com/mathematica/)—`combin` targets the **practical vectorized regime** dominant in scientific computing where the ground set size $n$ is moderate (typically $n \le 10^4$) and the tuple width $k$ is small (typically $k \le 10$), so thats rank are representable as 64-bit integers.

```python exec="on" source="above" result="console"
import numpy as np
from combin import Combinations, comb_to_rank, rank_to_comb

# Create a lazy, indexable view over all 3-combinations of 10 items
C = Combinations(10, k=3, order="lex")
print(f"Total 3-combinations: {len(C)}, slice C[10:13]:\n{C[10:13]}")

# Unrank arbitrary 0-based integer indices directly in O(k) space
ranks = np.array([0, 15, 60, 119], dtype=np.uint64)
subsets = rank_to_comb(ranks, k=3, n=10, order="lex")
print("Unranked 3-combinations:\n", subsets)

# Invert combinations back to their contiguous 0-based ranks
recovered = comb_to_rank(subsets, n=10, order="lex")
print("Recovered ranks:", recovered)
```

## Enumerated Set Abstraction

`combin` represents each combinatorial family $\mathcal{C}$ _implicitly_ as an indexed number system  implementing a shared computational interface[^1]:

| Name | Operation | Description |
| :--- | :------ | :--- |
| **Count** | $\mathcal{C} \mapsto \lvert \mathcal{C} \rvert$ | Compute the exact 64-bit cardinality $N = \lvert \mathcal{C} \rvert$ |
| **Enumerate** | $\mathcal{C} \mapsto (x_0, \dots, x_{N-1})$ | Stream set members lazily or in batches via arrays |
| **Rank** | $\mathcal{C} \to \{0, \dots, N - 1\}$ | Map an object $x \in \mathcal{C}$ to its rank $r$ |
| **Unrank** | $\{0, \dots, N - 1\} \to \mathcal{C}$ | Invert rank $r$ back to $x \in \mathcal{C}$  |
| **Sample** | $x \sim \operatorname{Unif}(\mathcal{C})$ | Draw uniform integer ranks $r \in [0, N)$ |
| **Successor** | $(x, r) \mapsto (\operatorname{next}(x), r + 1)$ | Step locally from rank $r$ to $r + 1$  |
| **Validate** | $x \mapsto [x \in \mathcal{C}]$ | Test structural membership and domain invariants |
| **Canonicalize** | $x \mapsto \operatorname{rep}([x]_\sim)$ | Normalize representatives under symmetry  |

This is identical to SageMath's "[Enumerated Sets](https://doc.sagemath.org/html/en/reference/categories/sage/categories/enumerated_sets.html)" abstraction.

## Families & Specializations

All element indices and ranks across `combin` are **0-based**:

| Category | Page | Mathematical Space | Cardinality |
| :--- | :--- | :--- | :--- |
| **Enumerated Sets** | [Products](sets/product.md) | $[0, n_0) \times \dots \times [0, n_{k-1})$ | $\prod_{j=0}^{k-1} n_j$ or $n^k$ |
| | [Combinations](sets/combinations.md) | $0 \le c_0 < \dots < c_{k-1} < n$ | $\binom{n}{k}$ |
| | [Permutations](sets/permutations.md) | Bijections on $\{0, \dots, n - 1\}$ | $n!$ |
| | [Partitions](sets/partitions.md) | $1 \le a_0 \le \dots \le a_{k-1},\; \sum a_i = n$ | $P(n, k)$ |
| | [Balanced Sequences](sets/balseq.md) | Dyck paths in $\{0, 1\}^{2n}$ | $C_n = \frac{1}{n + 1}\binom{2n}{n}$ |
| | [Gray Codes](sets/graycode.md) | Cyclic Hamming-1 vectors in $\{0, 1\}^n$ | $2^n$ |
| | [Compositions](sets/compositions.md) | $a_0 + \dots + a_{k-1} = n,\; a_i \ge 0$ | $\binom{n + k - 1}{k - 1}$ |
| **Specializations** | [Multisets](specializations/multisets.md) | $0 \le m_0 \le \dots \le m_{k-1} < n$ | $\left(\!\binom{n}{k}\!\right) = \binom{n + k - 1}{k}$ |
| | [Arrangements](specializations/arrangements.md) | Distinct $k$-tuples in $\{0, \dots, n - 1\}^k$ | $(n)_k = \frac{n!}{(n - k)!}$ |
| | [Simplicial](specializations/simplicial.md) | Boundary faces $\partial_{k-1} : \Delta_{k-1} \to \Delta_{k-2}^k$ | $k$ faces per $(k - 1)$-simplex |
| | [Trees](specializations/trees.md) | Labeled trees & Prüfer codes on $n$ nodes | $n^{n - 2}$ |
| | [Pairing](specializations/pairing.md) | Cantor, Szudzik, Rosenberg–Strong, Morton | $\mathbb{N}^2 \leftrightarrow \mathbb{N}$ |
| | [Binomial](specializations/special.md) | Broadcasted $\binom{n}{k}$, `find_n`, `inverse_choose` | $\binom{n}{k} < 2^{64}$ |

---

## Installation

Install `combin` from PyPI using `pip` or `uv`:

```bash
python -m pip install combin
```

To build the Rust extension module in-place during development:

```bash
just develop
```

[^1]: Donald E. Knuth, *The Art of Computer Programming, Volume 4A: Combinatorial Algorithms, Part 1*, Addison-Wesley, 2011; Donald L. Kreher and Douglas R. Stinson, *Combinatorial Algorithms: Generation, Enumeration, and Search*, CRC Press, 1999.
