# AGENTS.md — `combin`

## Project Intent

`combin` is a Python + Rust combinatorics library centered on **indexed combinatorial families** (finite and countably infinite families $\mathcal{C}$; use `"enumerated sets"` only in quotes when referring to SageMath) and vectorized algorithms for their construction, counting, enumeration, ranking, unranking, sampling, successor generation, and structural validation.

Rather than acting as a symbolic computer algebra system (CAS) with arbitrary-precision arithmetic, `combin` targets the **practical vectorized regime** encountered in topological data analysis (simplicial complexes and boundary operators), spatial indexing, and scientific computing—where $n$ is moderate (typically $n \le 10^4$) and $k$ is small (typically $k \le 10$), so every rank fits in fast fixed-width 64-bit hardware integers (`uint64` / `int64`).

## The Indexed Family Abstraction

Each combinatorial family $\mathcal{C}$ is represented **implicitly** as an indexed number system without materializing its elements in memory, exposing a uniform computational interface:

| Operation | Mathematical Signature | Role in `combin` |
| :--- | :--- | :--- |
| **Count** | $\mathcal{C} \mapsto \lvert \mathcal{C} \rvert$ | Exact 64-bit cardinality $N$ (`*_count` exclusively, `binom`) |
| **Enumerate** | $\mathcal{C} \mapsto (x_0, \dots, x_{N-1})$ | Lazy iterators (`*_enum`), lazy views (`CartesianProduct`, `Combinations`, `Subsets`), or bulk arrays (plurals: `products`, `combs`, `subsets`, `perms`, `nparts`, `bal_seqs`, `comps`, `multisets`, `arrangements`, `pruefers`) |
| **Rank** | $\mathcal{C} \to \{0, \dots, N - 1\}$ | Forward bijection from object to contiguous 0-based index (`*_rank` with `order` parameter) |
| **Unrank** | $\{0, \dots, N - 1\} \to \mathcal{C}$ | Inverse bijection enabling $O(1)$-space random access (`*_unrank` with `order` parameter) |
| **Sample** | $x \sim \operatorname{Unif}(\mathcal{C})$ | Draw integer ranks in $[0, N)$ and unrank on demand |
| **Successor** | $(x, r) \mapsto (\operatorname{next}(x), r + 1)$ | Local state transition in rank order (with `rank = -1` initializing to rank $0$) (`*_successor`) |
| **Validate** | $x \mapsto [x \in \mathcal{C}]$ | Structural membership and domain validation (`*_check`) |
| **Canonicalize** | $x \mapsto \operatorname{rep}([x]_\sim)$ | Normalize representatives under symmetry (e.g., sorting combination tuples via `is_sorted=False`, Restricted Standard Form for partitions) |

## Combinatorial Families & Capabilities

All element indices and ranks across the package are **0-based**, ordered by familiarity and generality:

- **Cartesian Products (`product`)**: Mixed-radix Cartesian products $[0, n_0) \times \dots \times [0, n_{k-1})$ and homogeneous $k$-tuples with replacement $[0, n)^k$ in lexicographical (`"lex"`), colexicographical (`"colex"`), and reflected mixed-radix Gray (`"gray"`) orders, odometer successor stepping, and lazy `CartesianProduct` views.
- **Combinations, Multisets, & Simplicial Faces (`combinatorial`)**: $k$-combinations ($k$-subsets) of $\{0, \dots, n - 1\}$ in `"lex"`, `"colex"`, and revolving-door Gray (`"gray"`) orders (combinadics), **simplicial boundary operators** (`comb_boundary_ranks`) mapping $k$-combination ranks directly to their $k$ codimension-1 face ranks in $O(k)$ time for TDA, **combinations with replacement (multisets)** via the shift bijection $c_i = m_i + i$, and lazy `Combinations` views.
- **Subsets (`subsets`)**: Power set $\mathcal{P}(X) \cong \{0, 1\}^n$ returned as `(m, n)` binary indicator matrices under `"lex"`, `"colex"`, binary reflected Gray (`"gray"`), and cardinality (`"size"`) orders, backed by `product` and `combinatorial`, with lazy `Subsets` views and element selection.
- **Permutations & Arrangements (`permutations`)**: 0-based permutations of $\{0, \dots, n - 1\}$ ($n!$), direct-indexed group inversion (`perm_inv`), Lehmer-code `"lex"` and Steinhaus–Johnson–Trotter `"gray"` ranking/unranking, and **$k$-arrangements** ($k$-permutations without replacement, $(n)_k = \frac{n!}{(n-k)!} = \binom{n}{k}k!$) via truncated mixed-radix Lehmer codes.
- **Integer Partitions (`partition`)**: Restricted partitions of an integer $n$ into $k$ positive parts in Restricted Standard Form ($1 \le a_0 \le \dots \le a_{k-1}$) via dynamic programming recurrence tables (`npart_table`).
- **Balanced Sequences (`balseq`)**: Balanced bracket / Dyck-path sequences of length $2n$ enumerated by the Catalan numbers $C_n$ and ranked via ballot reflection lattice counts (`mountain`).
- **Integer Compositions (`composition`)**: Weak compositions of $n$ into $k$ non-negative ordered summands ($a_0 + \dots + a_{k-1} = n$) ranked and unranked in closed form via the stars-and-bars divider bijection to $(k - 1)$-combinations.
- **Trees & Prüfer Sequences (`tree`)**: Labeled trees on $n$ vertices ($n^{n-2}$ by Cayley's formula) and their constructive bijection with 0-based Prüfer sequences (base-$n$ positional numerals), including ranking, unranking, successor stepping, and leaf-peeling tree validation.
- **Pairing Functions & Morton Codes (`pairing`)**: Infinite lattice bijections ($\mathbb{N}^2 \leftrightarrow \mathbb{N}$) including Cantor's diagonal pairing, Szudzik's square-shell pairing, the Rosenberg–Strong continuous shell pairing, and 2D Morton codes (Z-order space-filling curves via 64-bit bit-interleaving).
- **Binomial & Special Arithmetic (`special`)**: Broadcasted 64-bit binomial coefficients backed by a compile-time $68 \times 68$ Pascal lookup table and 128-bit intermediate multiplicative arithmetic with explicit overflow detection, plus analytical lower bounds (`find_n`), threshold search (`get_max_vertex`), and binomial inversion (`inverse_choose`).
- **Decoupled Companion Workspace Crates (`crates/combin-hash`, `crates/combin-conn`)**: Hashing (`int_hash`, Miller–Rabin primality, Hull–Dobell LCGs, CHM92/MWHC96 `MPHF`) and dynamic connectivity (`DisjointSet`, `RandomizedCutset`, `EulerTourTree`, `DynamicGraph`) live as independent workspace crates (preserved with their own Rust core, Python wrappers, tests, and docs; never deleted) that depend on `combin-core` without coupling into `combin`. Do not reference or cross-link `combin-hash` or `combin-conn` in `combin`'s user-facing documentation.

## Architecture & Conventions

- **Decoupled Rust Core & Pythonic Surface**: Pure-Rust combinatorial kernels live in `crates/combin-core` (zero Python/FFI dependencies), exposed to Python via `crates/combin-py` (`pyo3` + `rust-numpy` compiled to `combin._core`) and wrapped by ergonomic Python modules in `src/combin/`.
- **Vectorized & Zero-Copy Array Semantics**: Public functions accept scalar integers, 1D sequences, or $N$-dimensional NumPy arrays (`NDArray[np.int64]` / `NDArray[np.uint64]`), releasing the GIL on batch operations and returning contiguous NumPy arrays.
- **Algebraic & Mathematical Invariants**: Ranking and unranking form an exact bijection ($\operatorname{rank}(\operatorname{unrank}(r)) = r$ and $\operatorname{unrank}(\operatorname{rank}(x)) = x$) for all valid ranks $0 \le r < N$, and successor steps traverse the exact rank order.
- **Coding & Documentation Standards**: Follow the rules in [.agents/rules/coding-conventions.md](.agents/rules/coding-conventions.md):
  - Never delete or truncate existing comments, mathematical derivations, references, or docstrings.
  - Keep functions flat, composable, and single-purpose with low cognitive complexity.
  - Validate mathematical invariants (bijectivity, monotonicity, cardinality, boundary conditions) in `tests/unit/` and `crates/combin-core/tests/` using standard loops rather than implementation-specific mocks.
  - Execute quality gates and test suites through the repository's `justfile` recipes (`just check`, `just test`, `just lint`, `just types`, `just imports`, `just complexity`, `just docs`).
