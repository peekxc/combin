# Primality & Prime Fields

Selecting prime moduli $p > \max(S)$ for [Universal Hashing & LCGs](lcg.md) and [Minimal Perfect Hashing](mphf.md) requires fast, exact primality testing across the 64-bit integer range $[2, 2^{64})$. Odd trial division up to $\lfloor\sqrt{n}\rfloor$ takes $O(\sqrt{n})$ operations (up to $2^{31} \approx 2.1 \times 10^9$ divisions for a 64-bit integer), while Fermat's test $a^{n-1} \equiv 1 \pmod n$ is fooled by **Carmichael numbers**—composite integers such as $561 = 3 \times 11 \times 17$ and $1729 = 7 \times 13 \times 19$ that satisfy Fermat's congruence for every coprime base $a$.

`combin.hashing` provides [`is_prime`][combin.hashing.is_prime], [`next_prime`][combin.hashing.next_prime], and [`primes_above`][combin.hashing.primes_above] backed by a deterministic 64-bit **Miller–Rabin strong pseudoprimality** kernel in Rust[^1][^2].

```python exec="on" source="above" result="console"
import numpy as np
from combin import MERSENNE_61, is_prime, next_prime, primes_above

# Test small integers, Carmichael numbers (561, 1105, 1729), and 2^61 - 1
values = [1, 2, 3, 4, 97, 561, 1105, 1729, MERSENNE_61]
for v, flag in zip(values, is_prime(values)):
    print(f"n = {v:<20d} -> is_prime = {flag}")

print("\nSmallest prime >= 10^12:", next_prime(10**12))
print("6 consecutive primes >= 2^32:\n", primes_above(1 << 32, count=6))
```

---

## Deterministic 64-Bit Miller–Rabin Testing

For any odd integer $n > 2$, factor the even integer $n - 1$ by stripping its trailing zero bits $s = \operatorname{ctz}(n - 1) \ge 1$:

$$ n - 1 = 2^s \cdot d, \qquad d \text{ odd} $$

In a prime field $\mathbb{F}_p$, the equation $x^2 \equiv 1 \pmod p$ has only the trivial solutions $x \equiv \pm 1 \pmod p$. Consequently, if $n$ is prime, raising any base $a \not\equiv 0 \pmod n$ to the power $d$ and repeatedly squaring $s - 1$ times must either start at $1$ or pass through $-1 \equiv n - 1 \pmod n$ before reaching $1$:

$$ a^d \equiv 1 \pmod n \quad \text{or} \quad \exists\, r \in \{0, \dots, s - 1\} \text{ such that } a^{2^r d} \equiv n - 1 \pmod n $$

While Miller–Rabin is often introduced as a randomized Monte Carlo test, exhaustive computational number theory has established small witness sets against which **no** 64-bit composite integer is a strong pseudoprime. In particular, testing the 7 bases established by Jim Sinclair (2011)[^2]:

$$ \mathcal{B}_{64} = \{2,\; 325,\; 9375,\; 28178,\; 450775,\; 9780504,\; 1795265022\} $$

makes [`is_prime`][combin.hashing.is_prime] **100% deterministic and exact for all $n < 2^{64}$**. Every modular product $(x \cdot y) \bmod n$ is evaluated in native 128-bit Rust arithmetic (`u128`), avoiding 64-bit multiplication overflow without requiring conversion into Montgomery space.

```
Algorithm: is_prime_scalar (Deterministic 64-Bit Miller–Rabin Kernel)
────────────────────────────────────────────────────────────────────────────────
Input: 64-bit unsigned integer n ∈ [0, 2^64)
Output: true if n is prime, false if n is composite or n < 2

1. Small-factor filter:
     if n < 2: return false
     if n ∈ {2, 3, 5, 7}: return true
     if (n mod 2 = 0) or (n mod 3 = 0) or (n mod 5 = 0) or (n mod 7 = 0):
         return false
     if n < 121: return true
2. Factor n - 1 = 2^s · d via trailing-zero count:
     s ← trailing_zeros(n - 1)
     d ← (n - 1) >> s
3. Test the 7 deterministic bases in 128-bit modular arithmetic:
     for a in [2, 325, 9375, 28178, 450775, 9780504, 1795265022]:
         if a mod n = 0: continue
         x ← (a mod n)^d mod n                  (binary exponentiation in u128)
         if x = 1 or x = n - 1: continue
         composite ← true
         for r = 1 to s - 1:
             x ← (x · x) mod n
             if x = n - 1:
                 composite ← false
                 break
         if composite:
             return false
4. return true
```

[^1]: Gary L. Miller, "Riemann's Hypothesis and Tests for Primality," *Journal of Computer and System Sciences* 13(3): 300–317, 1976; Michael O. Rabin, "Probabilistic algorithm for testing primality," *Journal of Number Theory* 12(1): 128–138, 1980.
[^2]: Jim Sinclair, "Deterministic variants of the Miller-Rabin primality test (7 bases for $n < 2^{64}$)," *sprp64*, 2011; Gerhard Jaeschke, "On strong pseudoprimes to several bases," *Mathematics of Computation* 61(204): 915–926, 1993.
