# Gray Codes

The [**reflected binary code**](https://en.wikipedia.org/wiki/Gray_code) (or **Gray code**, named after [Frank Gray](https://en.wikipedia.org/wiki/Frank_Gray_(researcher)))[^1] is a cyclic ordering of the $2^n$ binary vectors in $\{0, 1\}^n$ such that any two successive codewords—including wrap-around from the last codeword back to the first—differ in **only one bit** ([Hamming distance](https://en.wikipedia.org/wiki/Hamming_distance) $1$):

$$
g^{(r)} = (g^{(r)}_{n-1}, \dots, g^{(r)}_1, g^{(r)}_0) \in \{0, 1\}^n, \qquad d_H\!\big(g^{(r)},\; g^{((r + 1) \bmod 2^n)}\big) = 1.
$$

For example, advancing from decimal `1` to `2` in ordinary binary changes two bits (`001` $\to$ `010`), whereas in a 3-bit Gray code `1` is `001` and `2` is `011`, changing only a single bit. Comparing ordinary binary tuples ([`products`][combin.product.products] on `[2, 2, 2]`) with 3-bit Gray codewords side by side:

```python exec="on" source="above" result="console"
import numpy as np
from combin import gray_code_count, gray_code_rank, gray_code_unrank, products

n = 3
ranks = np.arange(gray_code_count(n))
binary = products([2, 2, 2], order="lex")
gray = gray_code_unrank(ranks, n)

for r in ranks:
    print(f"rank {r}: binary={binary[r]}  gray={gray[r]}")
print("Recovered ranks:", gray_code_rank(gray))
```

Gray codes are widely used to eliminate transient false states in electromechanical [rotary encoders](https://en.wikipedia.org/wiki/Rotary_encoder), simplify Boolean logic minimization in [Karnaugh maps](https://en.wikipedia.org/wiki/Karnaugh_map), reduce bit error rates in digital modulation ([QAM](https://en.wikipedia.org/wiki/Quadrature_amplitude_modulation)), and traverse power-set subsets $\mathcal{P}(\{0, \dots, n - 1\})$ by inserting or deleting one element per step[^1].

## Bitwise Bijection and Successor Rules

The bitwise XOR map between standard binary numerals $r \in \{0, 1, \dots, 2^n - 1\}$ and reflected binary codewords $g = (g_{n-1}, \dots, g_1, g_0) \in \{0, 1\}^n$ (ordered from most-significant bit $g_{n-1}$ at index `0` to least-significant bit $g_0$ at index `n - 1`) implements the [enumerated set abstraction](../index.md#enumerated-set-abstraction) over Gray codes[^1]:

$$
\begin{aligned}
N &= 2^n && \text{(cardinality)} \\
g(r) &= r \oplus (r \gg 1) && \text{(bitwise unranking)} \\
r_k &= \bigoplus_{j=k}^{n-1} g_j \quad \text{for } k \in \{0, \dots, n - 1\} && \text{(prefix-XOR ranking)} \\
d_H(g(r),\; g((r + 1) \bmod 2^n)) &= \sum_{j=0}^{n-1} \lvert g_j(r) - g_j((r + 1) \bmod 2^n) \rvert = 1 && \text{(Hamming-1 invariant)}
\end{aligned}
$$

[`gray_code_count`][combin.graycode.gray_code_count] and [`gray_code_check`][combin.graycode.gray_code_check] evaluate the $2^n$ cardinality and binary domain constraints. [`gray_code_unrank`][combin.graycode.gray_code_unrank] applies $r \oplus (r \gg 1)$ to scalar or 1D rank arrays, [`gray_code_rank`][combin.graycode.gray_code_rank] accumulates prefix XORs from the most-significant bit downward to recover $r$, [`gray_code_random`][combin.graycode.gray_code_random] samples codewords uniformly, and [`gray_code_successor`][combin.graycode.gray_code_successor] flips the least-significant bit $g_0$ when the parity weight $\sum_j g_j$ is even or the bit immediately to the left of the rightmost `1` when odd.

[^1]: Frank Gray, "Pulse Code Communication," U.S. Patent 2,632,058, March 1953; Donald E. Knuth, *The Art of Computer Programming, Volume 4A: Combinatorial Algorithms, Part 1*, Section 7.2.1.1 ("Generating All $n$-Tuples"), Addison-Wesley, 2011.
