//! Integer hash mixers, deterministic 64-bit primality testing, Linear Congruential
//! Generators (LCGs), universal hashing, and order-preserving Minimal Perfect Hash
//! Functions (MPHFs) via hypergraph peeling (CHM92 / MWHC96).

use crate::error::CombinError;

/// The Mersenne prime `2^61 - 1`, useful for fast 64-bit Carter-Wegman universal hashing.
pub const MERSENNE_61: u64 = (1u64 << 61) - 1;

// ============================================================================
// 1. Deterministic 64-bit Primality Testing & Prime Generation
// ============================================================================

#[inline]
const fn mod_pow_u64(base: u64, mut exp: u64, modulus: u64) -> u64 {
    if modulus == 1 {
        return 0;
    }
    let m = modulus as u128;
    let mut result = 1u128;
    let mut b = (base as u128) % m;
    while exp > 0 {
        if (exp & 1) == 1 {
            result = (result * b) % m;
        }
        exp >>= 1;
        b = (b * b) % m;
    }
    result as u64
}

/// Deterministic Miller-Rabin primality test exact for all 64-bit unsigned integers `n < 2^64`.
///
/// Uses the 7 deterministic witness bases established by Jim Sinclair (2011):
/// `{2, 325, 9375, 28178, 450775, 9780504, 1795265022}`.
#[inline]
pub fn is_prime_scalar(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    if n == 2 || n == 3 || n == 5 || n == 7 {
        return true;
    }
    if n.is_multiple_of(2) || n.is_multiple_of(3) || n.is_multiple_of(5) || n.is_multiple_of(7) {
        return false;
    }
    if n < 121 {
        return true;
    }

    let d_unshifted = n - 1;
    let s = d_unshifted.trailing_zeros();
    let d = d_unshifted >> s;
    let n128 = n as u128;

    const BASES: [u64; 7] = [2, 325, 9375, 28178, 450775, 9780504, 1795265022];
    for a in BASES {
        let a_mod = a % n;
        if a_mod == 0 {
            continue;
        }
        let mut x = mod_pow_u64(a_mod, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        let mut composite = true;
        for _ in 1..s {
            x = ((x as u128 * x as u128) % n128) as u64;
            if x == n - 1 {
                composite = false;
                break;
            }
        }
        if composite {
            return false;
        }
    }
    true
}

/// Evaluates `is_prime_scalar` across a slice of signed 64-bit integers (values `< 2` map to `false`).
pub fn is_prime_into(values: &[i64], out: &mut [bool]) -> Result<(), CombinError> {
    if values.len() != out.len() {
        return Err(CombinError::InvalidArgument(
            "values and out must have the same length",
        ));
    }
    for (&v, dst) in values.iter().zip(out.iter_mut()) {
        *dst = if v < 2 {
            false
        } else {
            is_prime_scalar(v as u64)
        };
    }
    Ok(())
}

/// Finds the smallest prime `p >= m`.
pub fn next_prime(m: u64) -> Result<u64, CombinError> {
    if m <= 2 {
        return Ok(2);
    }
    let mut candidate = if m.is_multiple_of(2) { m + 1 } else { m };
    loop {
        if is_prime_scalar(candidate) {
            return Ok(candidate);
        }
        candidate = candidate
            .checked_add(2)
            .ok_or(CombinError::Overflow("next_prime overflowed u64 range"))?;
    }
}

/// Generates `count` consecutive prime numbers greater than or equal to `m`.
pub fn primes_above(m: u64, count: usize) -> Result<Vec<u64>, CombinError> {
    let mut primes = Vec::with_capacity(count);
    let mut cur = m;
    for _ in 0..count {
        let p = next_prime(cur)?;
        primes.push(p);
        cur = p
            .checked_add(1)
            .ok_or(CombinError::Overflow("primes_above overflowed u64 range"))?;
    }
    Ok(primes)
}

// ============================================================================
// 2. Bijective 64-Bit and 32-Bit Integer Hash Mixers (Forward & Exact Inverse)
// ============================================================================

/// Supported bijective integer hash mixers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntHashMethod {
    /// SplitMix64 bijection on `u64` (Steele, Lea, Flood 2014).
    SplitMix64,
    /// MurmurHash3 64-bit finalizer `fmix64` bijection on `u64` (Appleby).
    Murmur3_64,
    /// Thomas Wang's 64-bit shift-add-xor bijection on `u64`.
    Wang64,
    /// Knuth's 64-bit Fibonacci multiplicative bijection on `u64`.
    Knuth64,
    /// Mueller's 32-bit xorshift-multiply bijection on `u32` (`0x45d9f3b`).
    Mueller32,
    /// Thomas Wang's 32-bit shift-multiply bijection on `u32`.
    Wang32,
    /// Bob Jenkins' 32-bit 6-step full-avalanche bijection on `u32`.
    Jenkins32,
}

impl IntHashMethod {
    /// Parses a mixer method identifier from a string slice.
    pub fn parse(name: &str) -> Result<Self, CombinError> {
        match name {
            "splitmix64" => Ok(Self::SplitMix64),
            "murmur3_64" | "murmur3" => Ok(Self::Murmur3_64),
            "wang64" => Ok(Self::Wang64),
            "knuth64" | "knuth" | "fibonacci64" => Ok(Self::Knuth64),
            "mueller32" | "mueller" => Ok(Self::Mueller32),
            "wang32" => Ok(Self::Wang32),
            "jenkins32" | "jenkins" => Ok(Self::Jenkins32),
            _ => Err(CombinError::InvalidArgument(
                "unknown integer hash method (expected 'splitmix64', 'murmur3_64', 'wang64', 'knuth64', 'mueller32', 'wang32', or 'jenkins32')",
            )),
        }
    }
}

/// Forward SplitMix64 integer mixer (bijective on `0..2^64`).
#[inline]
pub const fn splitmix64_mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Exact inverse of `splitmix64_mix`.
#[inline]
pub const fn splitmix64_unmix(mut x: u64) -> u64 {
    x ^= (x >> 31) ^ (x >> 62);
    x = x.wrapping_mul(0x3196_42b2_d24d_8ec3);
    x ^= (x >> 27) ^ (x >> 54);
    x = x.wrapping_mul(0x96de_1b17_3f11_9089);
    x ^ (x >> 30) ^ (x >> 60)
}

/// Forward MurmurHash3 64-bit finalizer (`fmix64`, bijective on `0..2^64`).
#[inline]
pub const fn murmur3_64_mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 33)).wrapping_mul(0xff51_afd7_ed55_8ccd);
    x = (x ^ (x >> 33)).wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}

/// Exact inverse of `murmur3_64_mix`.
#[inline]
pub const fn murmur3_64_unmix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0x9cb4_b2f8_1293_37db);
    x ^= x >> 33;
    x = x.wrapping_mul(0x4f74_430c_22a5_4005);
    x ^ (x >> 33)
}

/// Forward Thomas Wang 64-bit integer mixer (bijective on `0..2^64`).
#[inline]
pub const fn wang64_mix(mut x: u64) -> u64 {
    x = (!x).wrapping_add(x << 21); // (x << 21) - x - 1
    x ^= x >> 24;
    x = x.wrapping_add(x << 3).wrapping_add(x << 8); // x * 265
    x ^= x >> 14;
    x = x.wrapping_add(x << 2).wrapping_add(x << 4); // x * 21
    x ^= x >> 28;
    x = x.wrapping_add(x << 31);
    x
}

#[inline]
const fn inv_mod_u64(c: u64) -> u64 {
    let mut inv = c;
    inv = inv.wrapping_mul(2u64.wrapping_sub(c.wrapping_mul(inv)));
    inv = inv.wrapping_mul(2u64.wrapping_sub(c.wrapping_mul(inv)));
    inv = inv.wrapping_mul(2u64.wrapping_sub(c.wrapping_mul(inv)));
    inv = inv.wrapping_mul(2u64.wrapping_sub(c.wrapping_mul(inv)));
    inv = inv.wrapping_mul(2u64.wrapping_sub(c.wrapping_mul(inv)));
    inv
}

/// Exact inverse of `wang64_mix`.
#[inline]
pub const fn wang64_unmix(mut x: u64) -> u64 {
    // Invert x += x << 31 (multiplier 1 + 2^31)
    x = x.wrapping_mul(inv_mod_u64((1u64 << 31) + 1));
    // Invert x ^= x >> 28
    x ^= (x >> 28) ^ (x >> 56);
    // Invert x *= 21
    x = x.wrapping_mul(inv_mod_u64(21));
    // Invert x ^= x >> 14
    x ^= (x >> 14) ^ (x >> 28) ^ (x >> 42) ^ (x >> 56);
    // Invert x *= 265
    x = x.wrapping_mul(inv_mod_u64(265));
    // Invert x ^= x >> 24
    x ^= (x >> 24) ^ (x >> 48);
    // Invert x = x * (2^21 - 1) - 1
    x = x
        .wrapping_add(1)
        .wrapping_mul(inv_mod_u64((1u64 << 21) - 1));
    x
}

/// Forward 64-bit Knuth Fibonacci multiplicative mixer (`x * 0x9e3779b97f4a7c15 mod 2^64`).
#[inline]
pub const fn knuth64_mix(x: u64) -> u64 {
    x.wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

/// Exact inverse of `knuth64_mix`.
#[inline]
pub const fn knuth64_unmix(x: u64) -> u64 {
    x.wrapping_mul(0xf1de_83e1_9937_733d)
}

/// Forward 32-bit Mueller integer mixer (`0x45d9f3b`, bijective on `0..2^32`).
#[inline]
pub const fn mueller32_mix(x: u32) -> u32 {
    let mut v = x;
    v = ((v >> 16) ^ v).wrapping_mul(0x045d_9f3b);
    v = ((v >> 16) ^ v).wrapping_mul(0x045d_9f3b);
    (v >> 16) ^ v
}

/// Exact inverse of `mueller32_mix`.
#[inline]
pub const fn mueller32_unmix(x: u32) -> u32 {
    let mut v = x;
    v = ((v >> 16) ^ v).wrapping_mul(0x119d_e1f3);
    v = ((v >> 16) ^ v).wrapping_mul(0x119d_e1f3);
    (v >> 16) ^ v
}

/// Forward Thomas Wang 32-bit multiplicative mixer (bijective on `0..2^32`).
#[inline]
pub const fn wang32_mix(x: u32) -> u32 {
    let mut v = x;
    v = (!v).wrapping_add(v << 15); // (v << 15) - v - 1 = v * 32767 - 1
    v ^= v >> 12;
    v = v.wrapping_add(v << 2); // v * 5
    v ^= v >> 4;
    v = v.wrapping_mul(2057); // v + (v << 3) + (v << 11)
    v ^= v >> 16;
    v
}

#[inline]
const fn inv_mod_u32(c: u32) -> u32 {
    let mut inv = c;
    inv = inv.wrapping_mul(2u32.wrapping_sub(c.wrapping_mul(inv)));
    inv = inv.wrapping_mul(2u32.wrapping_sub(c.wrapping_mul(inv)));
    inv = inv.wrapping_mul(2u32.wrapping_sub(c.wrapping_mul(inv)));
    inv = inv.wrapping_mul(2u32.wrapping_sub(c.wrapping_mul(inv)));
    inv
}

/// Exact inverse of `wang32_mix`.
#[inline]
pub const fn wang32_unmix(x: u32) -> u32 {
    let mut v = x;
    v ^= v >> 16;
    v = v.wrapping_mul(inv_mod_u32(2057));
    v ^= v >> 4;
    v ^= v >> 8;
    v ^= v >> 16;
    v = v.wrapping_mul(inv_mod_u32(5));
    v ^= v >> 12;
    v ^= v >> 24;
    v = v.wrapping_add(1).wrapping_mul(inv_mod_u32(32767));
    v
}

/// Forward Bob Jenkins 32-bit 6-step full-avalanche mixer (bijective on `0..2^32`).
#[inline]
pub const fn jenkins32_mix(x: u32) -> u32 {
    let mut a = x;
    a = a.wrapping_add(0x7ed5_5d16).wrapping_add(a << 12);
    a = (a ^ 0xc761_c23c) ^ (a >> 19);
    a = a.wrapping_add(0x1656_67b1).wrapping_add(a << 5);
    a = a.wrapping_add(0xd3a2_646c) ^ (a << 9);
    a = a.wrapping_add(0xfd70_46c5).wrapping_add(a << 3);
    a = (a ^ 0xb55a_4f09) ^ (a >> 16);
    a
}

/// Exact inverse of `jenkins32_mix`.
#[inline]
pub const fn jenkins32_unmix(x: u32) -> u32 {
    let mut a = x;
    // Undo step 6: a = (a ^ 0xb55a4f09) ^ (a >> 16)
    a ^= 0xb55a_4f09;
    a ^= a >> 16;
    // Undo step 5: a = a * 9 + 0xfd7046c5
    a = a.wrapping_sub(0xfd70_46c5).wrapping_mul(inv_mod_u32(9));
    // Undo step 4: y = (a + 0xd3a2646c) ^ (a << 9) via 4-step Hensel bit lifting
    let y = a;
    a = (y ^ (a << 9)).wrapping_sub(0xd3a2_646c);
    a = (y ^ (a << 9)).wrapping_sub(0xd3a2_646c);
    a = (y ^ (a << 9)).wrapping_sub(0xd3a2_646c);
    a = (y ^ (a << 9)).wrapping_sub(0xd3a2_646c);
    // Undo step 3: a = a * 33 + 0x165667b1
    a = a.wrapping_sub(0x1656_67b1).wrapping_mul(inv_mod_u32(33));
    // Undo step 2: a = (a ^ 0xc761c23c) ^ (a >> 19)
    a ^= 0xc761_c23c;
    a ^= a >> 19;
    // Undo step 1: a = a * 4097 + 0x7ed55d16
    a = a.wrapping_sub(0x7ed5_5d16).wrapping_mul(inv_mod_u32(4097));
    a
}

/// Evaluates the chosen forward integer mixer on a single `u64`.
#[inline]
pub const fn int_hash_scalar(x: u64, method: IntHashMethod) -> u64 {
    match method {
        IntHashMethod::SplitMix64 => splitmix64_mix(x),
        IntHashMethod::Murmur3_64 => murmur3_64_mix(x),
        IntHashMethod::Wang64 => wang64_mix(x),
        IntHashMethod::Knuth64 => knuth64_mix(x),
        IntHashMethod::Mueller32 => mueller32_mix(x as u32) as u64,
        IntHashMethod::Wang32 => wang32_mix(x as u32) as u64,
        IntHashMethod::Jenkins32 => jenkins32_mix(x as u32) as u64,
    }
}

/// Evaluates the exact inverse of the chosen integer mixer on a single `u64`.
#[inline]
pub const fn int_unhash_scalar(x: u64, method: IntHashMethod) -> u64 {
    match method {
        IntHashMethod::SplitMix64 => splitmix64_unmix(x),
        IntHashMethod::Murmur3_64 => murmur3_64_unmix(x),
        IntHashMethod::Wang64 => wang64_unmix(x),
        IntHashMethod::Knuth64 => knuth64_unmix(x),
        IntHashMethod::Mueller32 => mueller32_unmix(x as u32) as u64,
        IntHashMethod::Wang32 => wang32_unmix(x as u32) as u64,
        IntHashMethod::Jenkins32 => jenkins32_unmix(x as u32) as u64,
    }
}

/// Batch-evaluates `int_hash_scalar` into an output slice.
pub fn int_hash_into(
    values: &[u64],
    method: IntHashMethod,
    out: &mut [u64],
) -> Result<(), CombinError> {
    if values.len() != out.len() {
        return Err(CombinError::InvalidArgument(
            "values and out must have the same length",
        ));
    }
    for (&v, dst) in values.iter().zip(out.iter_mut()) {
        *dst = int_hash_scalar(v, method);
    }
    Ok(())
}

/// Batch-evaluates `int_unhash_scalar` into an output slice.
pub fn int_unhash_into(
    values: &[u64],
    method: IntHashMethod,
    out: &mut [u64],
) -> Result<(), CombinError> {
    if values.len() != out.len() {
        return Err(CombinError::InvalidArgument(
            "values and out must have the same length",
        ));
    }
    for (&v, dst) in values.iter().zip(out.iter_mut()) {
        *dst = int_unhash_scalar(v, method);
    }
    Ok(())
}

// ============================================================================
// 3. Universal Hashing (Carter-Wegman LCG) & Full-Period Hull-Dobell LCGs
// ============================================================================

/// Parameters `(a, b, p, m)` for a Carter-Wegman affine universal hash function
/// `h(x) = ((a * x + b) mod p) mod m`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LcgHashParams {
    pub a: u64,
    pub b: u64,
    pub p: u64,
    pub m: u64,
}

impl LcgHashParams {
    /// Creates and validates a Carter-Wegman LCG universal hash configuration.
    pub fn new(a: u64, b: u64, p: u64, m: u64) -> Result<Self, CombinError> {
        if p < 2 || m == 0 {
            return Err(CombinError::InvalidArgument(
                "prime modulus p must be >= 2 and bucket count m must be >= 1",
            ));
        }
        if a == 0 {
            return Err(CombinError::InvalidArgument(
                "multiplier a must be non-zero",
            ));
        }
        Ok(Self { a, b, p, m })
    }

    /// Generates pseudorandom Carter-Wegman parameters `(a, b, p, m)` from a 64-bit seed and prime `p`.
    #[inline]
    pub const fn from_seed(m: u64, p: u64, seed: u64) -> Self {
        let h1 = splitmix64_mix(seed);
        let h2 = splitmix64_mix(seed.wrapping_add(0x9e37_79b9_7f4a_7c15));
        let a = if p > 1 { (h1 % (p - 1)) + 1 } else { 1 };
        let b = if p > 0 { h2 % p } else { 0 };
        Self { a, b, p, m }
    }

    /// Evaluates `((a * x + b) mod p) mod m` in 128-bit intermediate arithmetic without overflow.
    #[inline]
    pub const fn eval(self, x: u64) -> u64 {
        let prod = (self.a as u128) * (x as u128) + (self.b as u128);
        let mod_p = (prod % (self.p as u128)) as u64;
        mod_p % self.m
    }
}

/// Batch-evaluates a Carter-Wegman LCG universal hash `((a * x + b) mod p) mod m` over a slice.
pub fn lcg_hash_into(
    keys: &[u64],
    params: LcgHashParams,
    out: &mut [u64],
) -> Result<(), CombinError> {
    if keys.len() != out.len() {
        return Err(CombinError::InvalidArgument(
            "keys and out must have the same length",
        ));
    }
    for (&k, dst) in keys.iter().zip(out.iter_mut()) {
        *dst = params.eval(k);
    }
    Ok(())
}

/// Folds a `k`-tuple of 64-bit integers into a single 61-bit digest via SplitMix64 hashing.
#[inline]
pub fn hash_tuple_scalar(tuple: &[i64]) -> u64 {
    let mut h = splitmix64_mix(tuple.len() as u64);
    for &v in tuple {
        let mixed = splitmix64_mix((v as u64).wrapping_add(0x9e37_79b9_7f4a_7c15));
        h = splitmix64_mix(h ^ mixed);
    }
    h & MERSENNE_61
}

/// Folds an arbitrary byte slice (such as a UTF-8 string) into a deterministic 61-bit digest
/// using 64-bit FNV-1a followed by SplitMix64 avalanche mixing.
#[inline]
pub const fn hash_bytes_scalar(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut i = 0;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    splitmix64_mix(h) & MERSENNE_61
}

/// Batch-hashes `m` rows of `k`-tuples from a flat `(m * k)` buffer into `m` 64-bit digests.
pub fn hash_tuples_into(
    tuples_flat: &[i64],
    m: usize,
    k: usize,
    out: &mut [u64],
) -> Result<(), CombinError> {
    if tuples_flat.len() != m * k || out.len() != m {
        return Err(CombinError::InvalidArgument(
            "tuples_flat length must equal m * k and out length must equal m",
        ));
    }
    if k == 0 {
        out.fill(0);
        return Ok(());
    }
    for (row, dst) in tuples_flat.chunks_exact(k).zip(out.iter_mut()) {
        *dst = hash_tuple_scalar(row);
    }
    Ok(())
}

#[inline]
const fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a
}

/// Computes `(a, c)` satisfying the Hull-Dobell theorem so that `x_{t+1} = (a * x_t + c) mod m`
/// achieves full period `m` (traversing all `0..m` in a single cycle).
pub fn hull_dobell_params(m: u64, seed: u64) -> Result<(u64, u64), CombinError> {
    if m == 0 {
        return Err(CombinError::InvalidArgument("modulus m must be >= 1"));
    }
    if m == 1 {
        return Ok((1, 0));
    }

    // Factor out distinct prime factors of m to construct rad(m) (or 2 * rad(m) if 4 | m)
    let mut n = m;
    let mut base_step: u64 = 1;
    if n.is_multiple_of(2) {
        base_step = if n.is_multiple_of(4) { 4 } else { 2 };
        while n.is_multiple_of(2) {
            n /= 2;
        }
    }
    let mut d = 3u64;
    while d.saturating_mul(d) <= n {
        if n.is_multiple_of(d) {
            base_step = base_step.saturating_mul(d);
            while n.is_multiple_of(d) {
                n /= d;
            }
        }
        d += 2;
    }
    if n > 1 {
        base_step = base_step.saturating_mul(n);
    }

    // Any a = 1 + k * base_step (mod m) satisfies the multiplier condition
    let num_mults = (m / base_step).max(1);
    let k = if num_mults > 1 {
        (splitmix64_mix(seed) % (num_mults - 1)) + 1
    } else {
        0
    };
    let a = (1 + (k as u128 * base_step as u128) % (m as u128)) as u64;

    // Choose increment c in [1, m) coprime to m
    let mut c_candidate = (splitmix64_mix(seed.wrapping_add(1)) % (m - 1)) + 1;
    while gcd_u64(c_candidate, m) != 1 {
        c_candidate = (c_candidate % (m - 1)) + 1;
    }
    Ok((a, c_candidate))
}

/// Generates `count` steps of the LCG recurrence `x_{t+1} = (a * x_t + c) mod m` starting at `x0`.
pub fn lcg_sequence_into(
    m: u64,
    a: u64,
    c: u64,
    x0: u64,
    out: &mut [u64],
) -> Result<(), CombinError> {
    if m == 0 {
        return Err(CombinError::InvalidArgument("modulus m must be >= 1"));
    }
    let mut cur = x0 % m;
    let a128 = a as u128;
    let c128 = c as u128;
    let m128 = m as u128;
    for dst in out.iter_mut() {
        *dst = cur;
        cur = ((a128 * (cur as u128) + c128) % m128) as u64;
    }
    Ok(())
}

// ============================================================================
// 4. Order-Preserving Minimal Perfect Hash Function (CHM92 / MWHC96 Peeling)
// ============================================================================

/// Order-preserving Minimal Perfect Hash Function built via `r`-uniform hypergraph peeling.
///
/// Maps a static sequence of `n` distinct 64-bit keys `(s_0, s_1, ..., s_{n-1})`
/// bijectively onto `{0, 1, ..., n - 1}` such that `eval(s_i) == i`:
///
/// `mphf(x) = (g[h_0(x)] + ... + g[h_{r-1}(x)]) mod n`.
#[derive(Debug, Clone)]
pub struct Mphf {
    /// Number of keys `n = |S|`.
    pub n_keys: usize,
    /// Number of hypergraph vertices `M = |g|`.
    pub table_size: usize,
    /// Hypergraph arity `r` (`2` for CHM92 2-graphs, `3` for MWHC96 3-hypergraphs).
    pub arity: usize,
    /// Component Carter-Wegman LCG universal hash parameters `h_0, ..., h_{r-1}`.
    pub hashes: Vec<LcgHashParams>,
    /// Vertex value lookup table `g` of length `M` with entries in `0..n_keys`.
    pub table: Vec<u64>,
    /// Number of hypergraph generation attempts taken during construction.
    pub attempts: usize,
}

impl Mphf {
    /// Constructs an order-preserving MPHF for the distinct 64-bit keys in `keys`.
    pub fn build(
        keys: &[u64],
        arity: usize,
        gamma: f64,
        n_tries: usize,
        seed: u64,
    ) -> Result<Self, CombinError> {
        if arity != 2 && arity != 3 {
            return Err(CombinError::InvalidArgument(
                "MPHF hypergraph arity must be 2 (CHM92 2-graph) or 3 (MWHC96 3-hypergraph)",
            ));
        }
        let n = keys.len();
        if n == 0 {
            return Err(CombinError::InvalidArgument(
                "cannot build an MPHF on an empty key set",
            ));
        }
        if n_tries == 0 {
            return Err(CombinError::InvalidArgument("n_tries must be >= 1"));
        }

        // Verify all keys are distinct in O(n log n)
        let mut sorted = keys.to_vec();
        sorted.sort_unstable();
        for w in sorted.windows(2) {
            if w[0] == w[1] {
                return Err(CombinError::InvalidArgument(
                    "MPHF keys must be distinct (duplicate key detected)",
                ));
            }
        }

        let min_gamma = if arity == 2 { 2.09 } else { 1.25 };
        let eff_gamma = if gamma < 1.05 { min_gamma } else { gamma };

        if n == 1 {
            let m = 2usize;
            let p = next_prime(keys[0].saturating_add(2).max(17))?;
            let hashes = (0..arity)
                .map(|j| LcgHashParams::from_seed(m as u64, p, seed.wrapping_add(j as u64)))
                .collect();
            return Ok(Self {
                n_keys: 1,
                table_size: m,
                arity,
                hashes,
                table: vec![0u64; m],
                attempts: 1,
            });
        }

        let max_key = *sorted.last().unwrap_or(&0);
        let base_m = ((n as f64 * eff_gamma).ceil() as usize).max(n + arity);
        let step_m = (n / 10).max(2);

        // Pre-generate a pool of candidate primes above max(max_key, base_m), capped at MERSENNE_61
        // so that arbitrary 64-bit hash digests near u64::MAX never overflow prime generation.
        let prime_floor = max_key
            .saturating_add(1)
            .min(MERSENNE_61)
            .max((base_m + step_m * 12) as u64)
            .max(17);
        let prime_pool = primes_above(prime_floor, 32)?;

        let mut degree = Vec::new();
        let mut edge_xor = Vec::new();
        let mut edge_verts = vec![0usize; n * arity];
        let mut queue = Vec::with_capacity(base_m);
        let mut peel_stack: Vec<(usize, usize)> = Vec::with_capacity(n);

        for attempt in 0..n_tries {
            let m = base_m + (attempt / 8) * step_m;
            let hashes: Vec<LcgHashParams> = (0..arity)
                .map(|j| {
                    let s = splitmix64_mix(
                        seed.wrapping_add((attempt * arity + j) as u64)
                            .wrapping_add(1),
                    );
                    let p = prime_pool[(s as usize) % prime_pool.len()];
                    LcgHashParams::from_seed(m as u64, p, s)
                })
                .collect();

            degree.clear();
            degree.resize(m, 0u32);
            edge_xor.clear();
            edge_xor.resize(m, 0usize);

            let mut has_self_loop = false;
            for (i, &key) in keys.iter().enumerate() {
                let base_idx = i * arity;
                let v0 = hashes[0].eval(key) as usize;
                let v1 = hashes[1].eval(key) as usize;
                if v0 == v1 {
                    has_self_loop = true;
                    break;
                }
                edge_verts[base_idx] = v0;
                edge_verts[base_idx + 1] = v1;
                if arity == 3 {
                    let v2 = hashes[2].eval(key) as usize;
                    if v2 == v0 || v2 == v1 {
                        has_self_loop = true;
                        break;
                    }
                    edge_verts[base_idx + 2] = v2;
                    degree[v2] += 1;
                    edge_xor[v2] ^= i;
                }
                degree[v0] += 1;
                edge_xor[v0] ^= i;
                degree[v1] += 1;
                edge_xor[v1] ^= i;
            }

            if has_self_loop {
                continue;
            }

            // Queue-based degree-1 hypergraph peeling in O(N + M) time
            queue.clear();
            peel_stack.clear();
            for (v, &deg) in degree.iter().enumerate() {
                if deg == 1 {
                    queue.push(v);
                }
            }

            let mut head = 0usize;
            while head < queue.len() {
                let v = queue[head];
                head += 1;
                if degree[v] != 1 {
                    continue;
                }
                let e_idx = edge_xor[v];
                peel_stack.push((e_idx, v));
                let base_idx = e_idx * arity;
                for offset in 0..arity {
                    let u = edge_verts[base_idx + offset];
                    degree[u] -= 1;
                    edge_xor[u] ^= e_idx;
                    if degree[u] == 1 {
                        queue.push(u);
                    }
                }
            }

            if peel_stack.len() == n {
                // Hypergraph is acyclic! Assign vertex values in reverse peeling order.
                let mut g = vec![0u64; m];
                let n_u64 = n as u64;
                for &(e_idx, v) in peel_stack.iter().rev() {
                    let base_idx = e_idx * arity;
                    let mut sum_others = 0u64;
                    for offset in 0..arity {
                        let u = edge_verts[base_idx + offset];
                        if u != v {
                            sum_others = (sum_others + g[u]) % n_u64;
                        }
                    }
                    let target = (e_idx as u64) % n_u64;
                    g[v] = (target + n_u64 - sum_others) % n_u64;
                }

                return Ok(Self {
                    n_keys: n,
                    table_size: m,
                    arity,
                    hashes,
                    table: g,
                    attempts: attempt + 1,
                });
            }
        }

        Err(CombinError::InvalidArgument(
            "failed to find an acyclic hypergraph for MPHF within n_tries (increase gamma or n_tries)",
        ))
    }

    /// Evaluates the order-preserving MPHF on a single 64-bit integer key `x`.
    #[inline]
    pub fn eval(&self, x: u64) -> u64 {
        let n_u64 = self.n_keys as u64;
        if n_u64 <= 1 {
            return 0;
        }
        let mut sum = 0u64;
        for h in &self.hashes {
            let idx = h.eval(x) as usize;
            sum += self.table[idx];
        }
        sum % n_u64
    }

    /// Batch-evaluates the MPHF across a slice of 64-bit keys into `out`.
    pub fn eval_into(&self, keys: &[u64], out: &mut [u64]) -> Result<(), CombinError> {
        if keys.len() != out.len() {
            return Err(CombinError::InvalidArgument(
                "keys and out must have the same length",
            ));
        }
        for (&k, dst) in keys.iter().zip(out.iter_mut()) {
            *dst = self.eval(k);
        }
        Ok(())
    }

    /// Formats the closed-form algebraic lookup expression `((g[...] + g[...]) % N)`.
    pub fn expression(&self) -> String {
        let terms: Vec<String> = self
            .hashes
            .iter()
            .map(|h| format!("g[(({}*x+{})%{})%{}]", h.a, h.b, h.p, h.m))
            .collect();
        format!("({})%{}", terms.join("+"), self.n_keys)
    }
}

/// Evaluates an order-preserving MPHF directly from borrowed slices `table` and `hashes` into `out`.
pub fn mphf_eval_raw_into(
    keys: &[u64],
    table: &[u64],
    hashes: &[LcgHashParams],
    n_keys: usize,
    out: &mut [u64],
) -> Result<(), CombinError> {
    if keys.len() != out.len() {
        return Err(CombinError::InvalidArgument(
            "keys and out must have the same length",
        ));
    }
    if n_keys == 0 || table.is_empty() {
        return Err(CombinError::InvalidArgument(
            "n_keys and table must be non-empty",
        ));
    }
    if n_keys == 1 {
        out.fill(0);
        return Ok(());
    }
    let n_u64 = n_keys as u64;
    let m = table.len();
    for (&k, dst) in keys.iter().zip(out.iter_mut()) {
        let mut sum = 0u64;
        for h in hashes {
            let idx = (h.eval(k) as usize) % m;
            sum += table[idx];
        }
        *dst = sum % n_u64;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_primality_and_primes_above() {
        assert!(!is_prime_scalar(0));
        assert!(!is_prime_scalar(1));
        assert!(is_prime_scalar(2));
        assert!(is_prime_scalar(3));
        assert!(!is_prime_scalar(4));
        assert!(is_prime_scalar(97));
        assert!(!is_prime_scalar(561)); // Carmichael number
        assert!(is_prime_scalar(MERSENNE_61));

        let primes = primes_above(100, 5).unwrap();
        assert_eq!(primes, vec![101, 103, 107, 109, 113]);
    }

    #[test]
    fn test_integer_mixers_bijectivity() {
        let methods = [
            IntHashMethod::SplitMix64,
            IntHashMethod::Murmur3_64,
            IntHashMethod::Wang64,
            IntHashMethod::Knuth64,
            IntHashMethod::Mueller32,
            IntHashMethod::Wang32,
            IntHashMethod::Jenkins32,
        ];
        for method in methods {
            for i in 0..5000u64 {
                let x = match method {
                    IntHashMethod::Mueller32 | IntHashMethod::Wang32 | IntHashMethod::Jenkins32 => {
                        (i.wrapping_mul(2654435761)) & 0xFFFF_FFFF
                    }
                    _ => i.wrapping_mul(0x9e37_79b9_7f4a_7c15),
                };
                let y = int_hash_scalar(x, method);
                let recovered = int_unhash_scalar(y, method);
                assert_eq!(recovered, x, "bijection failed for {:?}", method);
            }
        }
    }

    #[test]
    fn test_hull_dobell_full_period() {
        for m in [1u64, 2, 7, 12, 16, 25, 60, 100] {
            let (a, c) = hull_dobell_params(m, 42).unwrap();
            let mut seq = vec![0u64; m as usize];
            lcg_sequence_into(m, a, c, 0, &mut seq).unwrap();
            seq.sort_unstable();
            let expected: Vec<u64> = (0..m).collect();
            assert_eq!(seq, expected, "LCG did not achieve full period for m={}", m);
        }
    }

    #[test]
    fn test_mphf_arity2_and_arity3() {
        let keys: Vec<u64> = (0..350u64).map(|i| i * 17 + (i * i) % 13).collect();
        for arity in [2, 3] {
            let mphf = Mphf::build(&keys, arity, 0.0, 100, 12345).unwrap();
            for (expected_rank, &k) in keys.iter().enumerate() {
                assert_eq!(mphf.eval(k), expected_rank as u64);
            }
        }
    }
}
