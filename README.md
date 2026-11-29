# combin

![coverage_badge](tests/coverage_badge.svg)
![macos workflow status](https://img.shields.io/github/actions/workflow/status/peekxc/combin/build_macos.yml?logo=apple&logoColor=white)
![windows workflow status](https://img.shields.io/github/actions/workflow/status/peekxc/combin/build_windows.yml?logo=windows&logoColor=white)
![linux workflow status](https://img.shields.io/github/actions/workflow/status/peekxc/combin/build_linux.yml?logo=linux&logoColor=white)

`combin` is a Python + Rust combinatorics package centered on **enumerated sets** for combinatorial families and fast, vectorized algorithms for their counting, ranking, unranking, sampling, successor generation, and structural validation.

Rather than acting as a symbolic computer algebra system (CAS) with arbitrary-precision integers, `combin` targets the **practical vectorized regime** dominant in scientific computing—where the ground set size $n$ is moderate (typically $n \le 10^4$) and the tuple width $k$ is small (typically $k \le 10$), so every rank fits in fast fixed-width 64-bit hardware integers (`uint64` / `int64`).

## Installation

`combin` is on PyPI and can be installed with `pip` or `uv`:

```bash
python -m pip install combin
```

## Quick Start

```python
import numpy as np
from combin import Combinations, comb_to_rank, rank_to_comb

# Create a lazy, indexable view over all 3-combinations of 10 items
C = Combinations(10, k=3, order="lex")
print(len(C))       # 120
print(C[10:13])     # [[0, 2, 4], [0, 2, 5], [0, 2, 6]]

# Unrank arbitrary 0-based integer indices directly in O(k) space
ranks = np.array([0, 15, 60, 119], dtype=np.uint64)
subsets = rank_to_comb(ranks, k=3, n=10, order="lex")

# Invert combinations back to their contiguous 0-based ranks
recovered = comb_to_rank(subsets, n=10, order="lex")
assert np.array_equal(recovered, ranks)

# Uniformly sample 5 random 3-combinations without materializing all 120
rng = np.random.default_rng(42)
sample_ranks = rng.choice(len(C), size=5, replace=False)
sample_combs = rank_to_comb(sample_ranks, k=3, order="colex")
```
