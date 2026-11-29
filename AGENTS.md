# AGENTS.md — `combin`

## Project Intent

`combin` is a Python + Rust combinatorics library centered on **enumerated sets** (finite and countably infinite combinatorial families $\mathcal{C}$) and vectorized algorithms for their construction, counting, enumeration, ranking, unranking, sampling, successor generation, and structural validation.

Rather than acting as a symbolic computer algebra system (CAS) with arbitrary-precision arithmetic, `combin` targets the **practical vectorized regime** encountered in topological data analysis (simplicial complexes and boundary operators), spatial hashing, and scientific computing—where $n$ is moderate (typically $n \le 10^4$) and $k$ is small (typically $k \le 10$), so every rank fits in fast fixed-width 64-bit hardware integers (`uint64` / `int64`).

## The Enumerated Set Abstraction

Each combinatorial family $\mathcal{C}$ is represented **implicitly** as an indexed number system without materializing its elements in memory, exposing a uniform computational interface:

| Operation | Mathematical Signature | Role in `combin` |
| :--- | :--- | :--- |
| **Count** | $\mathcal{C} \mapsto \lvert \mathcal{C} \rvert$ | Exact 64-bit cardinality $N$ (`*_count`, `*_enum`, `binom`) |
| **Enumerate** | $\mathcal{C} \mapsto (x_0, \dots, x_{N-1})$ | Lazy batched views (`CartesianProduct`, `Combinations`) or bulk generation (`products`, `combs`, `comps`) |
| **Rank** | $\mathcal{C} \to \{0, \dots, N - 1\}$ | Forward bijection from object to contiguous 0-based index (`*_to_rank`, `*_rank_*`) |
| **Unrank** | $\{0, \dots, N - 1\} \to \mathcal{C}$ | Inverse bijection enabling $O(1)$-space random access (`rank_to_*`, `*_unrank_*`) |
| **Sample** | $x \sim \operatorname{Unif}(\mathcal{C})$ | Draw integer ranks in $[0, N)$ and unrank on demand |
| **Successor** | $(x, r) \mapsto (\operatorname{next}(x), r + 1)$ | Local state transition in rank order (with `rank = -1` initializing to rank $0$) (`*_successor`) |
| **Validate** | $x \mapsto [x \in \mathcal{C}]$ | Structural membership and domain validation (`*_check`) |
| **Canonicalize** | $x \mapsto \operatorname{rep}([x]_\sim)$ | Normalize representatives under symmetry (e.g., sorting combination tuples, Restricted Standard Form for partitions) |

## Combinatorial Families & Capabilities

All element indices and ranks across the package are **0-based**, ordered by familiarity and generality:

- **Cartesian Products (`product`)**: Mixed-radix Cartesian products $[0, n_0) \times \dots \times [0, n_{k-1})$ and homogeneous $k$-tuples with replacement $[0, n)^k$ in lexicographical (row-major) and colexicographical (column-major) orders, odometer successor stepping, and lazy `CartesianProduct` views.
- **Combinations, Multisets, & Simplicial Faces (`combinatorial`)**: $k$-combinations ($k$-subsets) of $\{0, \dots, n - 1\}$ in lexicographical and colexicographical orders (combinadics), **simplicial boundary operators** (`comb_boundary_ranks`) mapping $k$-combination ranks directly to their $k$ codimension-1 face ranks in $O(k)$ time for TDA, **combinations with replacement (multisets)** via the shift bijection $c_i = m_i + i$, analytical lower bounds (`find_n`), binomial inversion (`inverse_choose`), and lazy `Combinations` views.
- **Permutations & Arrangements (`permutations`)**: 0-based permutations of $\{0, \dots, n - 1\}$ ($n!$), direct-indexed group inversion (`perm_inv`), Lehmer-code lexicographical ranking/unranking, and **$k$-arrangements** ($k$-permutations without replacement, $(n)_k = \frac{n!}{(n-k)!} = \binom{n}{k}k!$) via truncated mixed-radix Lehmer codes.
- **Pairing Functions & Morton Codes (`pairing`)**: Infinite lattice bijections ($\mathbb{N}^2 \leftrightarrow \mathbb{N}$) including Cantor's diagonal pairing, Szudzik's square-shell pairing, the Rosenberg–Strong continuous shell pairing, and 2D Morton codes (Z-order space-filling curves via 64-bit bit-interleaving).
- **Trees & Prüfer Sequences (`tree`)**: Labeled trees on $n$ vertices ($n^{n-2}$ by Cayley's formula) and their constructive bijection with 0-based Prüfer sequences (base-$n$ positional numerals), including ranking, unranking, successor stepping, and leaf-peeling tree validation.
- **Balanced Sequences (`balseq`)**: Balanced bracket / Dyck-path sequences of length $2n$ enumerated by the Catalan numbers $C_n$ and ranked via ballot reflection lattice counts (`mountain`).
- **Integer Partitions (`partition`)**: Restricted partitions of an integer $n$ into $k$ positive parts in Restricted Standard Form ($1 \le a_1 \le \dots \le a_k$) via dynamic programming recurrence tables.
- **Gray Codes (`graycode`)**: Binary reflected Gray codes on $n$ bits ($2^n$), bitwise XOR unranking, prefix-XOR ranking, uniform sampling, and single-bit-flip (Hamming distance 1) successor transitions.
- **Integer Compositions (`composition`)**: Weak compositions of $n$ into $k$ non-negative ordered summands ($a_0 + \dots + a_{k-1} = n$) ranked and unranked in closed form via the stars-and-bars divider bijection to $(k - 1)$-combinations.
- **Hashing, LCGs, & Minimal Perfect Hash Functions (`hashing`)**: Bijective 64-bit and 32-bit integer hash mixers (`int_hash`, `int_unhash`, `tuple_hash`), deterministic 64-bit Miller–Rabin primality testing (`is_prime`, `next_prime`, `primes_above`), Carter–Wegman 2-universal hashing and Hull–Dobell full-period LCG sequences (`LCG`, `universal_hash`, `lcg_sequence`), and order-preserving Minimal Perfect Hash Functions (`MPHF`, `perfect_hash`) built via $O(N)$ hypergraph peeling (CHM92 / MWHC96).
- **Dynamic Connectivity, Euler Tour Trees, & Randomized Cutsets (`connectivity`)**: Incremental Disjoint-Set (`DisjointSet`) with $O(1)$ rollback snapshots, Kapron–King–Mountjoy (KKM13) XOR-based $\ell_0$ cutset sampling over 2-combination edge ranks (`RandomizedCutset`), flat-arena implicit-Treap Euler Tour Trees (`EulerTourTree`) with bottom-up XOR sketch aggregation, and unified fully dynamic graph connectivity (`DynamicGraph`) supporting `"las_vegas"`, `"monte_carlo"`, and `"exact"` replacement-edge search modes.
- **Binomial & Special Arithmetic (`special`)**: Broadcasted 64-bit binomial coefficients backed by a compile-time $68 \times 68$ Pascal lookup table and 128-bit intermediate multiplicative arithmetic with explicit overflow detection.

## Architecture & Conventions

- **Decoupled Rust Core & Pythonic Surface**: Pure-Rust combinatorial kernels live in `crates/combin-core` (zero Python/FFI dependencies), exposed to Python via `crates/combin-py` (`pyo3` + `rust-numpy` compiled to `combin._core`) and wrapped by ergonomic Python modules in `src/combin/`.
- **Vectorized & Zero-Copy Array Semantics**: Public functions accept scalar integers, 1D sequences, or $N$-dimensional NumPy arrays (`NDArray[np.int64]` / `NDArray[np.uint64]`), releasing the GIL on batch operations and returning contiguous NumPy arrays.
- **Algebraic & Mathematical Invariants**: Ranking and unranking form an exact bijection ($\operatorname{rank}(\operatorname{unrank}(r)) = r$ and $\operatorname{unrank}(\operatorname{rank}(x)) = x$) for all valid ranks $0 \le r < N$, and successor steps traverse the exact rank order.
- **Coding & Documentation Standards**: Follow the rules in [.agents/rules/coding-conventions.md](.agents/rules/coding-conventions.md):
  - Never delete or truncate existing comments, mathematical derivations, references, or docstrings.
  - Keep functions flat, composable, and single-purpose with low cognitive complexity.
  - Validate mathematical invariants (bijectivity, monotonicity, cardinality, boundary conditions) in `tests/unit/` and `crates/combin-core/tests/` using standard loops rather than implementation-specific mocks.
  - Execute quality gates and test suites through the repository's `justfile` recipes (`just check`, `just test`, `just lint`, `just types`, `just imports`, `just complexity`, `just docs`).
