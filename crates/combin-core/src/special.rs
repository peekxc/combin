//! Binomial coefficients, analytical lower bounds, and binomial inversion.

use crate::error::CombinError;

/// Maximum `n` for which all `C(n, k)` fit within `u64` (`C(67, 33) < 2^64 < C(68, 34)`).
const MAX_PASCAL_N: usize = 67;

/// Compile-time Pascal's triangle lookup table for `0 <= n, k <= 67`.
static PASCAL_TABLE: [[u64; MAX_PASCAL_N + 1]; MAX_PASCAL_N + 1] = build_pascal();

const fn build_pascal() -> [[u64; MAX_PASCAL_N + 1]; MAX_PASCAL_N + 1] {
    let mut table = [[0u64; MAX_PASCAL_N + 1]; MAX_PASCAL_N + 1];
    let mut n = 0;
    while n <= MAX_PASCAL_N {
        table[n][0] = 1;
        let mut k = 1;
        while k <= n {
            table[n][k] = table[n - 1][k - 1] + table[n - 1][k];
            k += 1;
        }
        n += 1;
    }
    table
}

/// Computes the exact binomial coefficient `C(n, k)` in `u64` with overflow detection.
///
/// Negative inputs or `k > n` return `Ok(0)`.
#[inline]
pub fn binom_checked(n: i64, k: i64) -> Result<u64, CombinError> {
    if n < 0 || k < 0 || k > n {
        return Ok(0);
    }
    let nu = n as u64;
    let ku = (k as u64).min(nu - (k as u64));
    if ku == 0 {
        return Ok(1);
    }
    if ku == 1 {
        return Ok(nu);
    }
    if (nu as usize) <= MAX_PASCAL_N {
        return Ok(PASCAL_TABLE[nu as usize][ku as usize]);
    }
    let mut acc: u128 = 1;
    let n128 = nu as u128;
    let k128 = ku as u128;
    for j in 1..=k128 {
        let num = n128 - k128 + j;
        acc = acc.checked_mul(num).ok_or(CombinError::Overflow(
            "binomial coefficient exceeds u64 range",
        ))? / j;
        if acc > (u64::MAX as u128) {
            return Err(CombinError::Overflow(
                "binomial coefficient exceeds u64 range",
            ));
        }
    }
    Ok(acc as u64)
}

/// Computes the binomial coefficient `C(n, k)` with wrapping `u64` semantics on overflow.
///
/// For `n <= 67` or any result that fits in `u64`, this returns the exact value.
#[inline]
pub fn binom_u64(n: i64, k: i64) -> u64 {
    if n < 0 || k < 0 || k > n {
        return 0;
    }
    let nu = n as u64;
    let ku = (k as u64).min(nu - (k as u64));
    if ku == 0 {
        return 1;
    }
    if ku == 1 {
        return nu;
    }
    if (nu as usize) <= MAX_PASCAL_N {
        return PASCAL_TABLE[nu as usize][ku as usize];
    }
    let mut acc: u128 = 1;
    let n128 = nu as u128;
    let k128 = ku as u128;
    for j in 1..=k128 {
        let num = n128 - k128 + j;
        acc = (acc.wrapping_mul(num)) / j;
    }
    acc as u64
}

/// Reference binomial coefficient computed via `num_integer::binomial` for verification.
#[inline]
pub fn binom_num_integer(n: i64, k: i64) -> Result<u64, CombinError> {
    if n < 0 || k < 0 || k > n {
        return Ok(0);
    }
    let res = num_integer::binomial(n as u128, k as u128);
    u64::try_from(res).map_err(|_| CombinError::Overflow("binomial coefficient exceeds u64 range"))
}

/// Evaluates `binom_u64` across broadcasted pairs `(n_i, k_i)` into `out`.
pub fn binom_slice_into(ns: &[i64], ks: &[i64], out: &mut [u64]) -> Result<(), CombinError> {
    if ns.len() != ks.len() || ns.len() != out.len() {
        return Err(CombinError::InvalidArgument(
            "ns, ks, and out slices must have equal length",
        ));
    }
    for ((&n, &k), dst) in ns.iter().zip(ks.iter()).zip(out.iter_mut()) {
        *dst = binom_u64(n, k);
    }
    Ok(())
}

/// Evaluates `binom_checked` across broadcasted pairs `(n_i, k_i)` into `out`.
pub fn binom_exact_slice_into(ns: &[i64], ks: &[i64], out: &mut [u64]) -> Result<(), CombinError> {
    if ns.len() != ks.len() || ns.len() != out.len() {
        return Err(CombinError::InvalidArgument(
            "ns, ks, and out slices must have equal length",
        ));
    }
    for ((&n, &k), dst) in ns.iter().zip(ks.iter()).zip(out.iter_mut()) {
        *dst = binom_checked(n, k)?;
    }
    Ok(())
}

/// Analytical `O(1)` lower bound for `n` satisfying `C(n - 1, k) <= r < C(n, k)`.
///
/// Implements the quadratic, cubic, and Stirling lower-bound approximations from
/// Kruchinin et al. (2022), "Unranking Small Combinations of a Large Set in
/// Co-Lexicographic Order", *Algorithms* 15(2): 36.
#[inline]
pub fn find_n(r: u64, k: usize) -> u64 {
    if r == 0 {
        return k as u64;
    }
    if k == 0 {
        return 0;
    }
    if k == 1 {
        return r;
    }
    let rf = r as f64;
    if k == 2 {
        let n = ((1.0 + (1.0 + 8.0 * rf).sqrt()) / 2.0).ceil() as u64;
        return n.saturating_sub(1);
    }
    if k == 3 {
        let n = (6.0 * rf).cbrt().ceil() as u64 + 1;
        return n.saturating_sub(1);
    }
    let kf = k as f64;
    let k2 = kf * kf;
    let k4 = k2 * k2;
    let m = rf.ln() / kf + (2.0 * std::f64::consts::PI * kf).ln() / (2.0 * kf) + 1.0 / (12.0 * k2)
        - 1.0 / (360.0 * k4)
        - 1.0;
    let n = (kf * m.exp() + (kf - 1.0) / 2.0).ceil() as u64;
    n.saturating_sub(1)
}

/// Finds the smallest integer `w` satisfying `C(w, m) > r` (or equivalently `1 + max { w : C(w, m) <= r }`).
pub fn get_max_vertex(r: u64, m: usize, n: u64, use_lb: bool, c_val: u64) -> u64 {
    let k_lb = if use_lb {
        find_n(r, m)
    } else {
        (m as u64).saturating_sub(1)
    };
    for i in 1..=c_val {
        let cand = k_lb + i;
        if binom_u64(cand as i64, m as i64) > r {
            return cand;
        }
    }
    let mut low = k_lb;
    let mut high = n;
    let mut ans = k_lb;
    while low <= high {
        let mid = low + (high - low) / 2;
        if binom_u64(mid as i64, m as i64) <= r {
            ans = mid;
            low = mid + 1;
        } else {
            if mid == 0 {
                break;
            }
            high = mid - 1;
        }
    }
    ans + 1
}

/// Inverts the binomial coefficient to find `n` such that `C(n, k) = x` (or smallest `n` with `C(n, k) >= x`).
pub fn inverse_choose(x: u64, k: usize, exact: bool) -> Result<u64, CombinError> {
    if k == 0 {
        return if x == 1 || !exact {
            Ok(1)
        } else {
            Err(CombinError::InvalidArgument("Failed to invert C(n, 0)"))
        };
    }
    if k == 1 {
        return Ok(x);
    }
    if x == 0 {
        return Ok(0);
    }
    let mut n = find_n(x, k).max(k as u64);
    while binom_checked(n as i64, k as i64)? < x {
        n += 1;
    }
    let val = binom_checked(n as i64, k as i64)?;
    if exact && val != x {
        return Err(CombinError::InvalidArgument(
            "Unable to invert x to an exact binomial coefficient",
        ));
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pascal_matches_num_integer() {
        for n in 0..=67i64 {
            for k in 0..=n {
                let a = binom_checked(n, k).unwrap();
                let b = binom_num_integer(n, k).unwrap();
                assert_eq!(a, b, "mismatch at n={n}, k={k}");
            }
        }
    }

    #[test]
    fn large_n_matches_num_integer() {
        for &(n, k) in &[(100i64, 3i64), (200, 5), (500, 4), (1000, 2)] {
            let a = binom_checked(n, k).unwrap();
            let b = binom_num_integer(n, k).unwrap();
            assert_eq!(a, b);
        }
        assert!(binom_checked(68, 34).is_err());
    }
}
