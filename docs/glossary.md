# Glossary and Symbol Registry

--8<-- "docs/_includes/attribution.html"

This page collects the formal definitions and mathematical notation shared across the `combin` documentation.

## Symbol Registry

| Symbol | Meaning |
| :--- | :--- |
| $\mathcal{C}$ | A finite or countably infinite indexed combinatorial family |
| $N = \lvert \mathcal{C} \rvert$ | Exact cardinality of a finite family $\mathcal{C}$ |
| $n$ | Ground set size, sequence half-length, integer sum target, or vertex count |
| $k$ | Tuple width, subset size, or number of parts |
| $d = (n_0, \dots, n_{k-1})$ | Mixed-radix dimension bounds of a Cartesian product grid $\mathcal{G}(d) = [0, n_0) \times \dots \times [0, n_{k-1})$ |
| $\mathcal{P}(X)$ | Power set $\{S : S \subseteq X\} \cong \{0, 1\}^{\lvert X \rvert}$ |
| $S_n$ | Symmetric group of all $n!$ permutations on $\{0, \dots, n - 1\}$ |
| $\Pi(n, k)$ | Set of restricted integer partitions of $n$ into $k$ positive parts in RSF, with cardinality $P(n, k)$ |
| $\mathcal{D}_n$ | Set of balanced sequences (Dyck words) of length $2n$, with cardinality $C_n = \frac{1}{n+1}\binom{2n}{n}$ |
| $\mathcal{W}(n, k)$ | Set of weak compositions of $n$ into $k$ non-negative summands, with cardinality $\binom{n+k-1}{k-1}$ |
| $\mathcal{A}(X, k)$ | Set of $k$-arrangements (ordered distinct $k$-tuples) of $X$, with cardinality $(n)_k = \frac{n!}{(n-k)!}$ |
| $\mathcal{T}_n$ | Set of $n^{n-2}$ labeled trees on $n$ vertices (bijective with Prüfer sequences) |
| $\Delta_{k-1}$ | Set of oriented $(k - 1)$-simplices ($k$-combinations of vertices) |
| $r \in \{0, \dots, N - 1\}$ | 0-based integer rank of an object $x \in \mathcal{C}$ (or $r \in \mathbb{N}$ for pairing functions) |
| $c = (c_0, \dots, c_{k-1})$ | Strictly increasing $k$-combination ($0 \le c_0 < c_1 < \dots < c_{k-1} < n$) or oriented $(k - 1)$-simplex |
| $b = (b_0, \dots, b_{n-1})$ | Binary subset indicator vector in $\{0, 1\}^n$ representing $S \subseteq \{0, \dots, n - 1\}$ |
| $m = (m_0, \dots, m_{k-1})$ | Non-decreasing $k$-multiset ($0 \le m_0 \le m_1 \le \dots \le m_{k-1} < n$) |
| $a = (a_0, \dots, a_{k-1})$ | Restricted integer partition ($1 \le a_0 \le \dots \le a_{k-1}$) or weak composition ($a_i \ge 0$) |
| $t = (t_0, \dots, t_{2n-1})$ | Balanced sequence (Dyck word) in $\{0, 1\}^{2n}$ |
| $p$ | 0-based permutation $(p_0, \dots, p_{n-1}) \in S_n$ or Prüfer sequence $(p_0, \dots, p_{n-3}) \in \{0, \dots, n - 1\}^{n-2}$ |
| $l = (l_0, \dots, l_{n-1})$ | Lehmer code (inversion vector) of permutation $p$ |
| $C_n = \frac{1}{n+1}\binom{2n}{n}$ | $n$-th Catalan number |
| $P(n, k)$ | Number of partitions of integer $n$ into $k$ positive parts |
| $(n)_k = \frac{n!}{(n-k)!}$ | Falling factorial (number of $k$-arrangements of $n$ items) |

## Core Indexed Family Operations

Rank { #rank }
:   The 0-based integer index $r \in \{0, 1, \dots, \lvert \mathcal{C} \rvert - 1\}$ counting how many elements of $\mathcal{C}$ strictly precede $x$ under a total ordering $\prec$.

Unranking { #unranking }
:   The inverse bijection $\operatorname{unrank} : \{0, 1, \dots, \lvert \mathcal{C} \rvert - 1\} \to \mathcal{C}$ that reconstructs the unique combinatorial object at rank $r$ without enumerating intermediate states.

Successor { #successor }
:   A local transition operator that maps an object $x$ at rank $r$ directly to the next object at rank $r + 1$ (or initializes to rank $0$ when given the sentinel rank $r = -1$).

## Ordering and Number System Conventions

Lexicographical Order { #lex }
:   Dictionary order on $k$-tuples, where $x \prec_{\text{lex}} y$ if and only if $x_i < y_i$ at the first index $i$ where $x$ and $y$ differ.

Colexicographical Order { #colex }
:   Right-to-left dictionary order on $k$-tuples, where $x \prec_{\text{colex}} y$ if and only if $x_i < y_i$ at the last index $i$ where $x$ and $y$ differ.

Gray Order { #gray }
:   A minimal-change total ordering of an indexed family in which consecutive objects differ by a single elementary transition: $\pm 1$ in one coordinate for reflected mixed-radix [Products](sets/product.md) (reducing to the binary reflected Gray code on $\{0, 1\}^n$), a single element swap in revolving-door [Combinations](sets/combinations.md), or a single adjacent transposition in Steinhaus–Johnson–Trotter [Permutations](sets/permutations.md).

Mixed-Radix Number System { #mixed-radix }
:   A positional numeral system in which the radix (base) $n_j$ varies from position to position, uniquely representing integers $r \in [0, \prod_{j=0}^{k-1} n_j)$ via digit vectors $(x_0, \dots, x_{k-1}) \in \mathcal{G}(d) = [0, n_0) \times \dots \times [0, n_{k-1})$.

Combinatorial Number System (Combinadic) { #combinadic }
:   The unique representation of any non-negative integer $r$ as a sum of $k$ binomial coefficients $r = \sum_{i=0}^{k-1} \binom{c_i}{i + 1}$ with $0 \le c_0 < \dots < c_{k-1}$, defining colexicographical ranking for $k$-combinations.

Disjoint Union { #disjoint-union }
:   The tagged sum $\mathcal{C}_0 \sqcup \dots \sqcup \mathcal{C}_{m-1}$ of heterogeneous indexed families formed by stacking their rank intervals end-to-end, with total cardinality $\sum_{j=0}^{m-1} \lvert \mathcal{C}_j \rvert$.

## Combinatorial Families

Power Set { #power-set }
:   The set $\mathcal{P}(X) = \{S : S \subseteq X\}$ of all $2^{\lvert X \rvert}$ subsets of $X$, represented in `combin` by binary indicator vectors $b \in \{0, 1\}^n$ where $b_i = \mathbf{1}_{\{i \in S\}}$.

Arrangement { #arrangement }
:   An ordered $k$-tuple $(x_0, \dots, x_{k-1}) \in \mathcal{A}(X, k)$ of distinct elements drawn without replacement from $X$, counted by the falling factorial $(n)_k$.

Lehmer Code { #lehmer-code }
:   The inversion vector $l = (l_0, \dots, l_{n-1})$ of a permutation $p$, where $l_i = \lvert \{j > i : p_j < p_i\} \rvert \in [0, n - 1 - i]$ counts how many smaller values appear to the right of position $i$, forming the digits of $p$ in the factorial number system.

Restricted Standard Form (RSF) { #rsf }
:   The canonical representation of an integer partition of $n$ into $k$ positive parts as a non-decreasing $k$-tuple $(a_0, a_1, \dots, a_{k-1})$ satisfying $1 \le a_0 \le a_1 \le \dots \le a_{k-1}$ and $\sum_{i=0}^{k-1} a_i = n$.

Dyck Path { #dyck-path }
:   A lattice path of $2n$ steps from $(0, 0)$ to $(2n, 0)$ consisting of $n$ up-steps $(+1, +1)$ (encoded as $0$) and $n$ down-steps $(+1, -1)$ (encoded as $1$) that never drops below the horizontal axis $y = 0$.

Weak Composition { #weak-composition }
:   An ordered tuple $a = (a_0, \dots, a_{k-1}) \in \mathbb{N}^k$ of $k$ non-negative integers summing to $n$, where permuting distinct summands produces a distinct composition.

Multiset Coefficient { #multiset-coefficient }
:   The number of ways $\left(\!\binom{n}{k}\!\right) = \binom{n + k - 1}{k}$ to choose $k$ elements from an $n$-element set when repetitions are permitted and order is ignored.

Falling Factorial { #falling-factorial }
:   The product $(n)_k = n(n - 1)\cdots(n - k + 1) = \frac{n!}{(n - k)!}$, counting the number of injective maps from a $k$-element sequence into an $n$-element set ($k$-arrangements).

Simplex { #simplex }
:   An abstract $(k - 1)$-simplex $\sigma = [c_0, \dots, c_{k-1}] \in \Delta_{k-1}$ represented as a strictly increasing $k$-combination of vertex indices $0 \le c_0 < \dots < c_{k-1} < n$.

Simplicial Boundary Operator { #boundary-operator }
:   The linear map $\partial_{k-1} : C_{k-1} \to C_{k-2}$ defined on an oriented $(k - 1)$-simplex $[c_0, \dots, c_{k-1}]$ by the alternating sum $\sum_{i=0}^{k-1} (-1)^i [c_0, \dots, \hat{c}_i, \dots, c_{k-1}]$, satisfying $\partial_{k-2} \circ \partial_{k-1} = 0$.

Prüfer Sequence { #prufer-sequence }
:   A sequence of $n - 2$ vertex labels in $\{0, \dots, n - 1\}^{n-2}$ obtained by iteratively deleting the largest-labeled leaf of an $n$-vertex labeled tree and recording its unique neighbor until only two vertices remain.

Pairing Function { #pairing-function }
:   A computable bijection $\pi : \mathbb{N}^2 \to \mathbb{N}$ that uniquely encodes two non-negative integer coordinates $(x, y)$ into a single non-negative integer rank $r$ with exact inverse $\pi^{-1}(r) = (x, y)$.

Morton Code (Z-Order Curve) { #morton-code }
:   A space-filling curve mapping 2D integer grid coordinates $(x, y)$ to a 1D index by interleaving the binary bits of $x$ (even bit positions) and $y$ (odd bit positions).
