# Zero-Memory Sampling & Shuffling

When exploring a large combinatorial family $\mathcal{C}$—such as all $\binom{50}{5} = 2{,}118{,}760$ 5-combinations, $12! = 479{,}001{,}600$ permutations, or $10^8$ Cartesian grid points—materializing the elements or allocating an $O(|\mathcal{C}|)$ index array for a Fisher–Yates shuffle is often prohibitive.

Because `combin` equips every enumerated set with an $O(1)$-space unranking bijection $\operatorname{unrank} : \{0, 1, \dots, N - 1\} \to \mathcal{C}$, sampling or shuffling $\mathcal{C}$ reduces to generating integer ranks in $[0, N)$ and unranking on demand:

1. **Full-Period Pseudorandom Streaming ([`lcg_sequence`][combin.hashing.lcg_sequence])**: Generate a Hull–Dobell Linear Congruential cycle on $\mathbb{Z}/N\mathbb{Z}$ to visit every object in $\mathcal{C}$ in a scrambled, non-repeating order without replacement.
2. **Power-of-Two Bijective Scrambling ([`int_hash`][combin.hashing.int_hash] + Cycle-Walking)**: On domains of size $N \le 2^{64}$, apply an invertible bit-mixer such as `"splitmix64"` (stepping past values $\ge N$ when $N$ is not a power of two) to obtain a stateless $O(1)$-memory random access permutation $\pi(i) \in [0, N)$ inverted by [`int_unhash`][combin.hashing.int_unhash].

---

## Streaming Combinatorial Families Without Replacement

To visit a random sample of $B$ distinct $k$-combinations from an $n$-element set without replacement (or to iterate through the entire set of $N = \binom{n}{k}$ combinations in a randomized order), combine [`binom`][combin.special.binom], [`lcg_sequence`][combin.hashing.lcg_sequence], and [`rank_to_comb`][combin.combinatorial.rank_to_comb]:

```python exec="on" source="above" result="console"
import numpy as np
from combin import binom, lcg_sequence, perm_count, perm_lex_unrank, rank_to_comb

# 1. Sample 6 distinct 4-combinations from n = 30 without replacement
n, k = 30, 4
total_combs = int(binom(n, k))
sampled_ranks = lcg_sequence(total_combs, count=6, x0=100, seed=42)
sampled_combs = rank_to_comb(sampled_ranks, k=k, order="colex")

print(f"Total C({n}, {k}) = {total_combs} combinations")
print("6 collision-free LCG ranks:", sampled_ranks)
print("Unranked 4-combinations:\n", sampled_combs)

# 2. Visit all 4! = 24 permutations of {0, 1, 2, 3} in scrambled order
n_perm = 4
total_perms = perm_count(n_perm)
perm_ranks = lcg_sequence(total_perms, seed=19)
assert len(np.unique(perm_ranks)) == total_perms
print(f"\nScrambled traversal of all {total_perms} permutations (first 5):")
for step, r in enumerate(perm_ranks[:5]):
    print(f"  step {step} (rank {int(r):2d}): {perm_lex_unrank(int(r), n=n_perm)}")
```

---

## Stateless Power-of-Two Permutation with `int_hash`

For combinatorial families whose cardinality is a power of two ($N = 2^m$, such as [Gray Codes](../sets/graycode.md) on $m$ bits, binary [Products](../sets/product.md) $\{0, 1\}^m$, or dyadic [Morton](../specializations/pairing.md) quadtree grids $[0, 2^b)^2$), restricting a 64-bit mixer or using a 32-bit mixer on $2^{32}$ elements defines an exact bijection with random-access inversion:

```python exec="on" source="above" result="console"
import numpy as np
from combin import int_hash, int_unhash, morton_unrank

# Map indices i in [0, 2^32) bijectively via Mueller's 32-bit mixer
# and decode as 2D Morton coordinates
indices = np.array([0, 1, 2, 3, 4, 5], dtype=np.uint64)
scrambled_morton = int_hash(indices, method="mueller32")
coords_2d = morton_unrank(scrambled_morton)

print("Input indices:          ", indices)
print("Scrambled 32-bit ranks: ", scrambled_morton)
print("Decoded 2D grid points:\n", coords_2d)
print("Inverted back to 0..5:  ", int_unhash(scrambled_morton, method="mueller32"))
```
