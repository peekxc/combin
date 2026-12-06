---
hide:
  - toc
---

# `combin`

`combin` is a Python + Rust combinatorics package for fast, vectorized counting, enumeration, ranking, unranking, and sampling over *indexed combinatorial families* in 64-bit integer arithmetic[^1].

```python exec="true" html="true"
from docs._viz import svg_comb_matrices, svg_pairing_grid
from docs._viz_gallery import gallery_families_mosaic

print(gallery_families_mosaic(svg_comb_matrices, svg_pairing_grid))
```

<p class="combin-mosaic-caption">Hover any tile to see its family and cardinality; click to open its guide.</p>

## Quickstart

Install `combin` from PyPI using `pip` or `uv`:

=== "pip"

    ```bash
    python -m pip install combin
    ```

=== "uv"

    ```bash
    uv add combin
    ```

Create a lazy, indexable view or rank and unrank NumPy arrays directly in Rust:

```python exec="on" source="above" result="console"
import numpy as np
from combin import Combinations, comb_rank, comb_unrank

C = Combinations(10, k=3, order="lex")
print(f"Total 3-combinations: {len(C)}, slice C[10:13]:\n{C[10:13]}")

ranks = np.array([0, 15, 60, 119], dtype=np.uint64)
triples = comb_unrank(ranks, k=3, n=10, order="lex")
print("Unranked:\n", triples)
print("Recovered ranks:", comb_rank(triples, n=10, order="lex"))
```

??? note "Building from source"
    To compile and install the Rust extension module in-place during development:

    ```bash
    just develop
    ```

## Why `combin`?

Most scientific computing workloads operate in the **practical vectorized regime**—moderate ground sets ($n \le 10^4$) and small tuple widths ($k \le 10$) where every rank fits inside a 64-bit hardware integer:

- **`itertools`** works well for small scripts, but iterates one Python tuple at a time with no random access, ranking, or vectorized array output.
- **Symbolic CAS libraries** ([SymPy](https://www.sympy.org/en/index.html), [Sage](https://www.sagemath.org/), [Mathematica](https://www.wolfram.com/mathematica/)) emphasize arbitrary-precision symbolic algebra rather than contiguous NumPy array kernels.
- **`combin`** bridges the gap with pure-Rust kernels that release the GIL, return contiguous NumPy arrays, and expose every family under one uniform interface.

## Applications

```python exec="true" html="true"
from docs._viz import svg_rips_complex
from docs._viz_gallery import gallery_applications

print(gallery_applications(svg_rips_complex))
```

## Indexed Family Abstraction

`combin` represents each combinatorial family $\mathcal{C}$ *implicitly* as an indexed number system implementing a shared computational interface[^1]:

| Name | Operation | Convention | Description |
| :--- | :------ | :--- | :--- |
| **Count** | $\mathcal{C} \mapsto \lvert \mathcal{C} \rvert$ | `*_count` | Compute the exact 64-bit cardinality $N = \lvert \mathcal{C} \rvert$ |
| **Enumerate** | $\mathcal{C} \mapsto (x_0, \dots, x_{N-1})$ | `*_enum` / plural | Stream elements lazily as an iterator or materialize in bulk |
| **Rank** | $\mathcal{C} \to \{0, \dots, N - 1\}$ | `*_rank` | Map an object $x \in \mathcal{C}$ to its rank $r$ under a total order |
| **Unrank** | $\{0, \dots, N - 1\} \to \mathcal{C}$ | `*_unrank` | Invert rank $r$ back to $x \in \mathcal{C}$ |
| **Sample** | $x \sim \operatorname{Unif}(\mathcal{C})$ | `*_unrank(r)` | Draw uniform integer ranks $r \in [0, N)$ and unrank on demand |
| **Successor** | $(x, r) \mapsto (\operatorname{next}(x), r + 1)$ | `*_successor` | Step locally from rank $r$ to $r + 1$ |
| **Validate** | $x \mapsto [x \in \mathcal{C}]$ | `*_check` | Test structural membership and domain invariants |
| **Canonicalize** | $x \mapsto \operatorname{rep}([x]_\sim)$ | `is_sorted=False` | Normalize representatives under symmetry |

This closely mirrors SageMath's "[Enumerated Sets](https://doc.sagemath.org/html/en/reference/categories/sage/categories/enumerated_sets.html)" abstraction.

## Families and Specializations

All element indices and ranks across `combin` are **0-based**:

| Category | Page | Mathematical Space | Cardinality |
| :--- | :--- | :--- | :--- |
| **Indexed Families** | [Products](sets/product.md) | $[0, n_0) \times \dots \times [0, n_{k-1})$ | $\prod_{j=0}^{k-1} n_j$ or $n^k$ |
| | [Combinations](sets/combinations.md) | $0 \le c_0 < \dots < c_{k-1} < n$ | $\binom{n}{k}$ |
| | [Subsets](sets/subsets.md) | Power set $\mathcal{P}(\{0, \dots, n - 1\}) \cong \{0, 1\}^n$ | $2^n$ |
| | [Permutations](sets/permutations.md) | Bijections on $\{0, \dots, n - 1\}$ | $n!$ |
| | [Partitions](sets/partitions.md) | $1 \le a_0 \le \dots \le a_{k-1},\; \sum a_i = n$ | $P(n, k)$ |
| | [Balanced Sequences](sets/balseq.md) | Dyck paths in $\{0, 1\}^{2n}$ | $C_n = \frac{1}{n + 1}\binom{2n}{n}$ |
| | [Compositions](sets/compositions.md) | $a_0 + \dots + a_{k-1} = n,\; a_i \ge 0$ | $\binom{n + k - 1}{k - 1}$ |
| **Specializations** | [Multisets](specializations/multisets.md) | $0 \le m_0 \le \dots \le m_{k-1} < n$ | $\left(\!\binom{n}{k}\!\right) = \binom{n + k - 1}{k}$ |
| | [Arrangements](specializations/arrangements.md) | Distinct $k$-tuples in $\{0, \dots, n - 1\}^k$ | $(n)_k = \frac{n!}{(n - k)!}$ |
| | [Simplicial](specializations/simplicial.md) | Boundary faces $\partial_{k-1} : \Delta_{k-1} \to \Delta_{k-2}^k$ | $k$ faces per $(k - 1)$-simplex |
| | [Trees](specializations/trees.md) | Labeled trees & Prüfer codes on $n$ nodes | $n^{n - 2}$ |
| | [Pairing](specializations/pairing.md) | Cantor, Szudzik, Rosenberg–Strong, Morton | $\mathbb{N}^2 \leftrightarrow \mathbb{N}$ |
| | [Binomial](specializations/special.md) | Broadcasted $\binom{n}{k}$, `find_n`, `inverse_choose` | $\binom{n}{k} < 2^{64}$ |

[^1]: Donald E. Knuth, *The Art of Computer Programming, Volume 4A: Combinatorial Algorithms, Part 1*, Addison-Wesley, 2011; Donald L. Kreher and Douglas R. Stinson, *Combinatorial Algorithms: Generation, Enumeration, and Search*, CRC Press, 1999.
