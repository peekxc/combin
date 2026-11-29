# Integer Mixers

A **bijective integer mixer** is a deterministic permutation $\phi : \mathbb{Z}/2^w\mathbb{Z} \to \mathbb{Z}/2^w\mathbb{Z}$ on fixed-width $w$-bit unsigned machine words ($w \in \{32, 64\}$) that scrambles sequential or low-entropy integers into uniform pseudorandom bit patterns while remaining one-to-one and analytically invertible[^1][^2]. Unlike variable-length hash digests that compress data irreversibly, a fixed-width mixer loses zero information: every output word $y = \phi(x)$ can be inverted back to its unique input $x = \phi^{-1}(y)$ in a handful of register instructions.

`combin.hashing` provides [`int_hash`][combin.hashing.int_hash] and its exact inverse [`int_unhash`][combin.hashing.int_unhash] across four 64-bit mixers and three 32-bit mixers, alongside [`tuple_hash`][combin.hashing.tuple_hash] for folding fixed-width integer $k$-tuples into 64-bit digests.

```python exec="on" source="above" result="console"
import numpy as np
from combin import int_hash, int_unhash, tuple_hash

x = np.array([0, 1, 2, 3, 42, 1024], dtype=np.uint64)
for method in (
    "splitmix64",
    "murmur3_64",
    "wang64",
    "knuth64",
    "mueller32",
    "wang32",
    "jenkins32",
):
    y = int_hash(x, method=method)
    assert np.array_equal(int_unhash(y, method=method), x)
    print(f"{method:10s}: {x[:4]} -> {y[:4]}")

# Fold a batch of 2D/3D integer tuples into 64-bit digests
tuples = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3]], dtype=np.int64)
print("Tuple digests:", tuple_hash(tuples))
```

---

## How Bit-Mixers Invert on $\mathbb{Z}/2^w\mathbb{Z}$

Every mixer in `combin.hashing` is built by composing three elementary invertible operations on $w$-bit words:

1. **Right-xorshifts ($\sigma_s(x) = x \oplus (x \gg s)$)**:
   Viewing a $w$-bit integer as a vector over $\mathbb{F}_2$, the right-shift operator $S_s(x) = x \gg s$ is nilpotent ($S_s^{\lceil w/s \rceil} = 0$). Consequently, $I \oplus S_s$ has the exact polynomial inverse $(I \oplus S_s)^{-1} = (I \oplus S_s)(I \oplus S_{2s})(I \oplus S_{4s})\cdots$ over $\mathbb{F}_2$, which unrolls to at most $\lceil \log_2(w / s) \rceil$ chained xorshifts:

   $$ y = x \oplus (x \gg s) \implies x = y \oplus (y \gg s) \oplus (y \gg 2s) \oplus (y \gg 4s) \oplus \cdots $$

2. **Multiplication by an odd constant ($\mu_c(x) = c \cdot x \bmod 2^w$)**:
   Any odd integer $c$ is coprime to $2^w$ and therefore has a unique multiplicative inverse $c^{-1} \bmod 2^w$. In `combin-core`, $c^{-1}$ is evaluated at compile time via quadratic Hensel (Newton–Raphson) lifting, which doubles the number of accurate bits at each iteration ($1 \to 2 \to 4 \to 8 \to 16 \to 32 \to 64$ in five steps):

   $$ u_{0} = c, \qquad u_{t+1} = u_t\,(2 - c \, u_t) \bmod 2^w \implies c^{-1} = u_5 \bmod 2^{64} $$

3. **Shift-add-xor stages ($y = (x + c) \oplus (x \ll s)$)**:
   Mixers designed for CPUs without fast multipliers—such as Thomas Wang's (`"wang64"`, `"wang32"`) and Bob Jenkins' (`"jenkins32"`)[^2]—combine modular addition with left-shifted XORs. Because the bottom $s$ bits of $x \ll s$ are zero, iterating $x_{t+1} = (y \oplus (x_t \ll s)) - c \bmod 2^w$ recovers $s$ bits of $x$ per step from least-significant to most-significant bit.

---

## Mixer Catalog and Bitwise Avalanche

| `method` | Word Width | Forward Composition | Multiplicative / Inverse Constants | Origin |
| :--- | :--- | :--- | :--- | :--- |
| `"splitmix64"` | $64\text{-bit}$ | $\sigma_{31} \circ \mu_{c_2} \circ \sigma_{27} \circ \mu_{c_1} \circ \sigma_{30}$ | $c_1 = \text{0xbf58476d1ce4e5b9}$<br/>$c_2 = \text{0x94d049bb133111eb}$ | Steele, Lea, & Flood (2014)[^1] |
| `"murmur3_64"` | $64\text{-bit}$ | $\sigma_{33} \circ \mu_{c_2} \circ \sigma_{33} \circ \mu_{c_1} \circ \sigma_{33}$ | $c_1 = \text{0xff51afd7ed558ccd}$<br/>$c_2 = \text{0xc4ceb9fe1a85ec53}$ | Appleby (`MurmurHash3` `fmix64`)[^3] |
| `"wang64"` | $64\text{-bit}$ | 7-stage shift-add-xor ($\times 265, \times 21$) | $265^{-1} = \text{0x76458cd62571e239}$<br/>$21^{-1} = \text{0xcf3cf3cf3cf3cf3d}$ | Wang (1997/2007)[^2] |
| `"knuth64"` | $64\text{-bit}$ | $\mu_{\gamma_{64}}(x) = (\gamma_{64} \cdot x) \bmod 2^{64}$ | $\gamma_{64} = \text{0x9e3779b97f4a7c15}$<br/>$\gamma_{64}^{-1} = \text{0xf1de83e19937733d}$ | Knuth (TAOCP Vol. 3)[^4] |
| `"mueller32"` | $32\text{-bit}$ | $\sigma_{16} \circ \mu_{c} \circ \sigma_{16} \circ \mu_{c} \circ \sigma_{16}$ | $c = \text{0x045d9f3b}$<br/>$c^{-1} = \text{0x119de1f3}$ | Mueller / Wellons (2018)[^5] |
| `"wang32"` | $32\text{-bit}$ | 6-stage shift-multiply ($\times 5, \times 2057$) | $5^{-1} = \text{0xcccccccd}$<br/>$2057^{-1} = \text{0x62b82fa9}$ | Wang (`hash32shiftmult`)[^2] |
| `"jenkins32"` | $32\text{-bit}$ | 6-stage add-xor-shift | $9^{-1} = \text{0x38e38e39}$<br/>$33^{-1} = \text{0xba2e8ba3}$ | Jenkins (*Burtleburtle*)[^2] |

Notice the structural difference between a single multiplication (`"knuth64"`) and alternating xorshift-multiply chains (`"splitmix64"`, `"murmur3_64"`): in binary arithmetic, multiplication carries bit changes exclusively **leftward** (from low bits toward the most-significant bit), so flipping bit $63$ of $x$ changes only bit $63$ of $(\gamma_{64} \cdot x) \bmod 2^{64}$. Alternating right-xorshifts (`x ^= x >> s`) with multiplications folds high bits back into low bits so that flipping *any* input bit flips $\approx 32$ of the $64$ output bits:

```python exec="on" source="above" result="console"
import numpy as np
from combin import int_hash

# Measure mean output bit flips (out of 64; ideal avalanche = 32.0)
# when flipping input bit b
bases = np.arange(1, 513, dtype=np.uint64)
for method in ("splitmix64", "murmur3_64", "wang64", "knuth64"):
    base_h = int_hash(bases, method=method)
    flips = []
    for bit in (0, 16, 32, 48, 63):
        diff = base_h ^ int_hash(bases ^ np.uint64(1 << bit), method=method)
        popcnt = sum(((diff >> np.uint64(k)) & np.uint64(1)) for k in range(64))
        flips.append(round(float(np.mean(popcnt)), 1))
    print(f"{method:10s} mean bit flips [0, 16, 32, 48, 63]: {flips}")
```

[^1]: Guy L. Steele Jr., Doug Lea, and Christine H. Flood, "Fast splittable pseudorandom number generators," *Proceedings of the 2014 ACM International Conference on Object Oriented Programming Systems Languages & Applications (OOPSLA)*, pp. 453–472, 2014.
[^2]: Bob Jenkins, "Integer Hash Functions," *Burtleburtle.net*, 1997; Thomas Wang, "Integer Hash Function," 1997 (revised 2007).
[^3]: Austin Appleby, "MurmurHash3 64-bit finalizer (`fmix64`)," *SMHasher*, 2011.
[^4]: Donald E. Knuth, *The Art of Computer Programming, Volume 3: Sorting and Searching*, Section 6.4 ("Hashing"), 2nd ed., Addison-Wesley, 1998.
[^5]: Christopher Wellons, "Prospecting for Hash Functions," *nullprogram.com*, 2018.
