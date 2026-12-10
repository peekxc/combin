---
hide:
  - toc
---

```python exec="true" html="true"
from scripts.build_readme import render_docs_header

print(render_docs_header())
```

--8<-- "docs/_includes/attribution.html"

`combin` is a combinatorics package for vectorized counting, enumeration, ranking, and unranking over [indexed combinatorial families](sets/index.md)[^1]. Inspired by John Burkardt's `combo` library[^2], it promotes combinatorial constructors familiar from `itertools`—products, combinations, permutations, and more—from single-pass _iterables_ into _indexed sequences_ (analogous to Python's `range()`), each supporting random access, uniform sampling, batched iteration, membership testing, and recursive composition.

=== "Families"

    ```python exec="true" html="true"
    from docs._viz import svg_comb_matrices, svg_pairing_grid
    from docs._viz_gallery import gallery_families_mosaic

    print(gallery_families_mosaic(svg_comb_matrices, svg_pairing_grid))
    ```

    <p class="combin-mosaic-caption">Hover any tile to see its family and cardinality; click to open its guide.</p>

=== "Applications"

    ```python exec="true" html="true"
    from docs._viz import svg_rips_complex
    from docs._viz_gallery import gallery_applications

    print(gallery_applications(svg_rips_complex))
    ```

    <p class="combin-mosaic-caption">Hover any card to see its application; click to open its guide.</p>

## Quickstart

Install `combin` for Python, JavaScript/WebAssembly, or Rust, or build from source:

=== "pip"

    ```bash
    python -m pip install combin
    ```

=== "uv"

    ```bash
    uv add combin
    ```

=== "npm (WASM)"

    ```bash
    npm install combin
    ```

=== "Rust"

    ```bash
    cargo add combin-core
    ```

=== "From source"

    ```bash
    git clone https://github.com/peekxc/combin.git
    cd combin && just develop
    ```

Create a lazy, indexable view or rank and unrank NumPy arrays directly in Rust across any native family—or run these examples live in the [Playground](playground.md):

=== "Combinations"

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

=== "Products"

    ```python exec="on" source="above" result="console"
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

=== "Subsets"

    ```python exec="on" source="above" result="console"
    import numpy as np
    from combin import Subsets, subset_rank, subset_unrank

    S = Subsets(4, order="gray")
    print(f"Total subsets: {len(S)}, slice S[2:5]:\n{S[2:5]}")

    ranks = np.array([0, 5, 10, 15], dtype=np.uint64)
    masks = subset_unrank(ranks, n=4, order="gray")
    print("Unranked:\n", masks)
    print("Recovered ranks:", subset_rank(masks, order="gray"))
    ```

=== "Permutations"

    ```python exec="on" source="above" result="console"
    import numpy as np
    from combin import Permutations, perm_rank, perm_unrank

    P = Permutations(4, order="lex")
    print(f"Total permutations: {len(P)}, slice P[4:7]:\n{P[4:7]}")

    ranks = np.array([0, 7, 15, 23], dtype=np.uint64)
    rows = perm_unrank(ranks, n=4, order="lex")
    print("Unranked:\n", rows)
    print("Recovered ranks:", perm_rank(rows, order="lex"))
    ```

=== "Partitions"

    ```python exec="on" source="above" result="console"
    import numpy as np
    from combin import Partitions, npart_rank, npart_unrank

    parts = Partitions(10, k=3)
    print(f"Total P(10, 3): {len(parts)}, slice parts[2:5]:\n{parts[2:5]}")

    ranks = np.array([0, 3, 7], dtype=np.uint64)
    rows = npart_unrank(ranks, 10, 3)
    print("Unranked:\n", rows)
    print("Recovered ranks:", npart_rank(rows, 10, 3))
    ```

=== "Balanced Sequences"

    ```python exec="on" source="above" result="console"
    import numpy as np
    from combin import BalancedSequences, bal_seq_rank, bal_seq_unrank

    D = BalancedSequences(4)
    print(f"Total C_4: {len(D)}, slice D[4:7]:\n{D[4:7]}")

    ranks = np.array([0, 5, 13], dtype=np.uint64)
    seqs = bal_seq_unrank(ranks, n=4)
    print("Unranked:\n", seqs)
    print("Recovered ranks:", bal_seq_rank(seqs, n=4))
    ```

=== "Compositions"

    ```python exec="on" source="above" result="console"
    import numpy as np
    from combin import Compositions, comp_rank, comp_unrank

    W = Compositions(5, k=3, order="lex")
    print(f"Total W(5, 3): {len(W)}, slice W[4:7]:\n{W[4:7]}")

    ranks = np.array([0, 10, 20], dtype=np.uint64)
    rows = comp_unrank(ranks, n=5, k=3, order="lex")
    print("Unranked:\n", rows)
    print("Recovered ranks:", comp_rank(rows, n=5, order="lex"))
    ```

## Design

`combin` targets the **practical vectorized regime** of scientific computing—moderate ground sets ($n \le 10^4$) and small tuple widths ($k \le 10$) where every rank fits in a 64-bit integer. Its design sits between two familiar toolsets:

- Unlike Python _generators_ (`itertools`), which yield boxed tuples one at a time without random access, `combin` provides _sequence_-style views and a pure-Rust core, running batch kernels GIL-free over contiguous NumPy arrays.
- Unlike _computer algebra systems_ ([SymPy](https://www.sympy.org/en/index.html), [Sage](https://www.sagemath.org/), [Mathematica](https://www.wolfram.com/mathematica/)), which prioritize symbolic generality and arbitrary-precision integers, `combin` commits to fixed-width arithmetic for native array throughput.

<div class="grid cards" markdown>

-   **Indexed Families**

    Definitions, `lex`/`colex`/`gray` orderings, and lazy views across 7 native families and 6 extensions.

    [Browse families →](sets/index.md)

-   **Playground**

    Edit parameters and run all 7 Quickstart examples live in WebAssembly or lazy-loaded Pyodide.

    [Open playground →](playground.md)

-   **Applications**

    Worked guides on uniform sampling, nested-loop vectorization, sparse simplicial complexes, and interactive RPG spaces.

    [Read guides →](applications/random_sampling.md)

-   **API Reference**

    Full Python and TypeScript (WASM) signatures, protocols, and runtime setup.

    [View API →](api/combinations.md)

</div>

## Authorship & Attribution

This package and its documentation were authored by **Matt Piekenbrock** with AI assistance disclosed via the [AI Attribution](https://aiattribution.github.io/) standard:

--8<-- "docs/_includes/attribution.html"

[^1]: Donald E. Knuth, *The Art of Computer Programming, Volume 4A: Combinatorial Algorithms, Part 1*, Addison-Wesley, 2011; Donald L. Kreher and Douglas R. Stinson, *Combinatorial Algorithms: Generation, Enumeration, and Search*, CRC Press, 1999.
[^2]: John Burkardt, *COMBO: Combinatorial Routines*, implementing the ranking, unranking, and successor algorithms of Kreher and Stinson ([Home page](https://people.math.sc.edu/Burkardt/c_src/combo/combo.html)).
