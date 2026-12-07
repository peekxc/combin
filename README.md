<!-- Generated from docs/index.md and docs/sets/index.md via `just readme`. -->

<div align="center">

# `combin`

*Fast combinatorial iterators and sequences, backed by Rust.*

<p>
  <a href="https://github.com/peekxc/combin/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/peekxc/combin/ci.yml?branch=main&style=flat-square&logo=githubactions&logoColor=white&label=" alt="CI"></a>
  <a href="https://github.com/peekxc/combin/actions/workflows/docs.yml"><img src="https://img.shields.io/github/actions/workflow/status/peekxc/combin/docs.yml?branch=main&style=flat-square&logo=zensical&logoColor=white&label=" alt="Docs"></a>
  <a href="https://github.com/peekxc/combin/releases"><img src="https://img.shields.io/badge/-v0.2.0-ea580c?style=flat-square&logo=pypi&logoColor=white" alt="Version 0.2.0"></a>
  <a href="https://github.com/peekxc/combin/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/-3.10--3.14-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python 3.10-3.14"></a>
  <a href="https://github.com/peekxc/combin/tree/main/crates/combin-core"><img src="https://img.shields.io/badge/-combin--core-dea584?style=flat-square&logo=rust&logoColor=black" alt="Rust combin-core"></a>
  <a href="https://peekxc.github.io/combin/playground/"><img src="https://img.shields.io/badge/-75.1%20KB%20gzip-654ff0?style=flat-square&logo=webassembly&logoColor=white" alt="WASM 75.1 KB gzip"></a>
  <a href="https://github.com/peekxc/combin/blob/main/LICENSE"><img src="https://img.shields.io/badge/-Apache--2.0-16a34a?style=flat-square&logo=apache&logoColor=white" alt="Apache-2.0 License"></a>
</p>

<p>
  <a href="https://peekxc.github.io/combin/">Documentation</a> ·
  <a href="https://peekxc.github.io/combin/sets/">Indexed Families</a> ·
  <a href="https://peekxc.github.io/combin/playground/">WASM Playground</a> ·
  <a href="https://peekxc.github.io/combin/applications/character_creator/">Live RPG Demos</a> ·
  <a href="https://peekxc.github.io/combin/api/combinations/">API Reference</a> ·
  <a href="https://peekxc.github.io/combin/glossary/">Glossary</a>
</p>

</div>

`combin` is a combinatorics package for vectorized counting, enumeration, ranking, and unranking over [indexed combinatorial families](https://peekxc.github.io/combin/sets/)[^1]. Inspired by John Burkardt's `combo` library[^2], it promotes combinatorial constructors familiar from `itertools`—products, combinations, permutations, and more—from single-pass _iterables_ into _indexed sequences_ (analogous to Python's `range()`), each supporting random access, uniform sampling, batched iteration, membership testing, and recursive composition.

`combin` targets the **practical vectorized regime** of scientific computing—moderate ground sets ($n \le 10^4$) and small tuple widths ($k \le 10$) where every rank fits in a word-aligned 64-bit integer. Its design sits between two familiar toolsets:

- Unlike Python _generators_ (`itertools`), which yield boxed tuples one at a time without random access, `combin` provides _sequence_-style views and a pure-Rust core, running batch kernels GIL-free over contiguous NumPy arrays.
- Unlike _computer algebra systems_ ([SymPy](https://www.sympy.org/en/index.html), [Sage](https://www.sagemath.org/), [Mathematica](https://www.wolfram.com/mathematica/)), which prioritize symbolic generality and arbitrary-precision integers, `combin` commits to fixed-width arithmetic for native array throughput.

## Installation

```bash
# Python (pip)
python -m pip install combin

# Python (uv)
uv add combin

# JavaScript / TypeScript (WASM)
npm install combin

# Rust core crate
cargo add combin-core

# Build Python extension from source
git clone https://github.com/peekxc/combin.git
cd combin && just develop
```

## Quickstart

```python
import numpy as np
from combin import Combinations, comb_rank, comb_unrank

C = Combinations(10, k=3, order="lex")
print(f"Total 3-combinations: {len(C)}, slice C[10:13]:\n{C[10:13]}")

ranks = np.array([0, 15, 60, 119], dtype=np.uint64)
triples = comb_unrank(ranks, k=3, n=10, order="lex")
print("Unranked:\n", triples)
print("Recovered ranks:", comb_rank(triples, n=10, order="lex"))
```

<details>
<summary>More families (Products, Subsets, Permutations, Partitions, Balanced Sequences, Compositions)</summary>

### Products

```python
import numpy as np
from combin import CartesianProduct, product_rank, product_unrank

dims = [3, 4]
G = CartesianProduct(range(3), range(4), order="lex")
print(f"Total tuples: {len(G)}, slice G[3:6]:\n{G[3:6]}")

ranks = np.array([0, 5, 11], dtype=np.uint64)
pts = product_unrank(ranks, dims=dims, order="lex")
print("Unranked:\n", pts)
print("Recovered ranks:", product_rank(pts, dims=dims, order="lex"))
```

### Subsets

```python
import numpy as np
from combin import Subsets, subset_rank, subset_unrank

S = Subsets(4, order="gray")
print(f"Total subsets: {len(S)}, slice S[2:5]:\n{S[2:5]}")

ranks = np.array([0, 5, 10, 15], dtype=np.uint64)
masks = subset_unrank(ranks, n=4, order="gray")
print("Unranked:\n", masks)
print("Recovered ranks:", subset_rank(masks, order="gray"))
```

### Permutations

```python
import numpy as np
from combin import Permutations, perm_rank, perm_unrank

P = Permutations(4, order="lex")
print(f"Total permutations: {len(P)}, slice P[4:7]:\n{P[4:7]}")

ranks = np.array([0, 7, 15, 23], dtype=np.uint64)
rows = perm_unrank(ranks, n=4, order="lex")
print("Unranked:\n", rows)
print("Recovered ranks:", perm_rank(rows, order="lex"))
```

### Partitions

```python
import numpy as np
from combin import Partitions, npart_rank, npart_unrank

parts = Partitions(10, k=3)
print(f"Total P(10, 3): {len(parts)}, slice parts[2:5]:\n{parts[2:5]}")

ranks = np.array([0, 3, 7], dtype=np.uint64)
rows = npart_unrank(ranks, 10, 3)
print("Unranked:\n", rows)
print("Recovered ranks:", npart_rank(rows, 10, 3))
```

### Balanced Sequences

```python
import numpy as np
from combin import BalancedSequences, bal_seq_rank, bal_seq_unrank

D = BalancedSequences(4)
print(f"Total C_4: {len(D)}, slice D[4:7]:\n{D[4:7]}")

ranks = np.array([0, 5, 13], dtype=np.uint64)
seqs = bal_seq_unrank(ranks, n=4)
print("Unranked:\n", seqs)
print("Recovered ranks:", bal_seq_rank(seqs, n=4))
```

### Compositions

```python
import numpy as np
from combin import Compositions, comp_rank, comp_unrank

W = Compositions(5, k=3, order="lex")
print(f"Total W(5, 3): {len(W)}, slice W[4:7]:\n{W[4:7]}")

ranks = np.array([0, 10, 20], dtype=np.uint64)
rows = comp_unrank(ranks, n=5, k=3, order="lex")
print("Unranked:\n", rows)
print("Recovered ranks:", comp_rank(rows, n=5, order="lex"))
```

</details>

## Indexed Families & Extensions

| Category | Page | Mathematical Space | Cardinality |
| :--- | :--- | :--- | :--- |
| **Indexed Families** | [Products](https://peekxc.github.io/combin/sets/product/) | $\mathcal{G}(d) = [0, n_0) \times \dots \times [0, n_{k-1})$ | $\prod_{j=0}^{k-1} n_j$ or $n^k$ |
| | [Combinations](https://peekxc.github.io/combin/sets/combinations/) | $0 \le c_0 < \dots < c_{k-1} < n$ | $\binom{n}{k}$ |
| | [Subsets](https://peekxc.github.io/combin/sets/subsets/) | Power set $\mathcal{P}(\{0, \dots, n - 1\}) \cong \{0, 1\}^n$ | $2^n$ |
| | [Permutations](https://peekxc.github.io/combin/sets/permutations/) | Bijections $S_n$ on $\{0, \dots, n - 1\}$ | $n!$ |
| | [Partitions](https://peekxc.github.io/combin/sets/partitions/) | $\Pi(n, k)$: $1 \le a_0 \le \dots \le a_{k-1},\; \sum a_i = n$ | $P(n, k)$ |
| | [Balanced Sequences](https://peekxc.github.io/combin/sets/balseq/) | Dyck paths $\mathcal{D}_n \subset \{0, 1\}^{2n}$ | $C_n = \frac{1}{n + 1}\binom{2n}{n}$ |
| | [Compositions](https://peekxc.github.io/combin/sets/compositions/) | $\mathcal{W}(n, k)$: $a_0 + \dots + a_{k-1} = n,\; a_i \ge 0$ | $\binom{n + k - 1}{k - 1}$ |
| **Extensions** | [Multisets](https://peekxc.github.io/combin/specializations/multisets/) | $0 \le m_0 \le \dots \le m_{k-1} < n$ | $\left(\!\binom{n}{k}\!\right) = \binom{n + k - 1}{k}$ |
| | [Arrangements](https://peekxc.github.io/combin/specializations/arrangements/) | Distinct $k$-tuples $\mathcal{A}(X, k) \subset \{0, \dots, n - 1\}^k$ | $(n)_k = \frac{n!}{(n - k)!}$ |
| | [Simplicial](https://peekxc.github.io/combin/specializations/simplicial/) | Boundary faces $\partial_{k-1} : \Delta_{k-1} \to \Delta_{k-2}^k$ | $k$ faces per $(k - 1)$-simplex |
| | [Trees](https://peekxc.github.io/combin/specializations/trees/) | Labeled trees $\mathcal{T}_n$ & Prüfer codes on $n$ nodes | $n^{n - 2}$ |
| | [Pairing](https://peekxc.github.io/combin/specializations/pairing/) | Cantor, Szudzik, Rosenberg–Strong, Morton | $\mathbb{N}^2 \leftrightarrow \mathbb{N}$ |
| | [Binomial](https://peekxc.github.io/combin/specializations/special/) | Broadcasted $\binom{n}{k}$, `find_n`, `inverse_choose` | $\binom{n}{k} < 2^{64}$ |

[^1]: Donald E. Knuth, *The Art of Computer Programming, Volume 4A: Combinatorial Algorithms, Part 1*, Addison-Wesley, 2011; Donald L. Kreher and Douglas R. Stinson, *Combinatorial Algorithms: Generation, Enumeration, and Search*, CRC Press, 1999.
[^2]: John Burkardt, *COMBO: Combinatorial Routines*, implementing the ranking, unranking, and successor algorithms of Kreher and Stinson ([Home page](https://people.math.sc.edu/Burkardt/c_src/combo/combo.html)).

<sub>AI attribution: [AIA HAb SeCe Hin R Google Neon v1.0](https://aiattribution.github.io/statements/AIA-HAb-SeCe-Hin-R-?model=Google%20Neon-v1.0)</sub>
