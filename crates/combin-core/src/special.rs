//! Binomial coefficients, analytical lower bounds, and binomial inversion.

use ndarray::{Array1, ArrayView1, Zip};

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

/// Fast 64-bit closed-form evaluation for small `k` without 128-bit division.
///
/// Every `Some` branch is strictly overflow-free in `u64` (exact thresholds:
/// `nu <= 4_294_967_296` for `nu * (nu - 1)`, `nu <= 6_074_001_000` for `C(nu, 2)`,
/// `nu <= 3_329_022` for `C(nu, 2) * (nu - 2)`, and `nu <= 77_937` for `C(nu, 2) * (nu - 2) * (nu - 3)`).
#[inline(always)]
fn binom_small_u64(nu: u64, ku: u64) -> Option<u64> {
    match ku {
        0 => Some(1),
        1 => Some(nu),
        2 if nu <= 4_294_967_296 => Some((nu * (nu - 1)) >> 1),
        2 if nu <= 6_074_001_000 => Some(if nu & 1 == 0 {
            (nu >> 1) * (nu - 1)
        } else {
            nu * ((nu - 1) >> 1)
        }),
        3 if nu <= 3_329_022 => Some((((nu * (nu - 1)) >> 1) * (nu - 2)) / 3),
        4 if nu <= 77_937 => Some((((nu * (nu - 1)) >> 1) * ((nu - 2) * (nu - 3))) / 12),
        _ => None,
    }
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
    if let Some(val) = binom_small_u64(nu, ku) {
        return Ok(val);
    }
    if nu <= MAX_PASCAL_N as u64 {
        return Ok(PASCAL_TABLE[nu as usize][ku as usize]);
    }
    let (n128, k128) = (nu as u128, ku as u128);
    let mut acc: u128 = 1;
    for j in 1..=k128 {
        acc = acc
            .checked_mul(n128 - k128 + j)
            .ok_or(CombinError::Overflow(
                "binomial coefficient exceeds u64 range",
            ))?
            / j;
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
    if let Some(val) = binom_small_u64(nu, ku) {
        return val;
    }
    if nu <= MAX_PASCAL_N as u64 {
        return PASCAL_TABLE[nu as usize][ku as usize];
    }
    let (n128, k128) = (nu as u128, ku as u128);
    (1..=k128).fold(1u128, |acc, j| acc.wrapping_mul(n128 - k128 + j) / j) as u64
}

/// Reference binomial coefficient computed via `num_integer::binomial` for verification.
#[inline]
pub fn binom_num_integer(n: i64, k: i64) -> Result<u64, CombinError> {
    if n < 0 || k < 0 || k > n {
        return Ok(0);
    }
    u64::try_from(num_integer::binomial(n as u128, k as u128))
        .map_err(|_| CombinError::Overflow("binomial coefficient exceeds u64 range"))
}

/// Evaluates `binom_u64` across broadcasted 1D array views `(ns, ks)`.
pub fn binom_1d(
    ns: ArrayView1<'_, i64>,
    ks: ArrayView1<'_, i64>,
) -> Result<Array1<u64>, CombinError> {
    if ns.len() != ks.len() {
        return Err(CombinError::InvalidArgument(
            "ns and ks views must have equal length",
        ));
    }
    Ok(Zip::from(ns).and(ks).map_collect(|&n, &k| binom_u64(n, k)))
}

/// Evaluates `binom_checked` across broadcasted 1D array views `(ns, ks)`.
pub fn binom_exact_1d(
    ns: ArrayView1<'_, i64>,
    ks: ArrayView1<'_, i64>,
) -> Result<Array1<u64>, CombinError> {
    if ns.len() != ks.len() {
        return Err(CombinError::InvalidArgument(
            "ns and ks views must have equal length",
        ));
    }
    ns.iter()
        .zip(ks.iter())
        .map(|(&n, &k)| binom_checked(n, k))
        .collect()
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
    match k {
        0 => 0,
        1 => r,
        2 => (((1.0 + (1.0 + 8.0 * (r as f64)).sqrt()) / 2.0).ceil() as u64).saturating_sub(1),
        3 => (6.0 * (r as f64)).cbrt().ceil() as u64,
        _ => {
            let (rf, kf) = (r as f64, k as f64);
            let k2 = kf * kf;
            let m = rf.ln() / kf
                + (2.0 * std::f64::consts::PI * kf).ln() / (2.0 * kf)
                + 1.0 / (12.0 * k2)
                - 1.0 / (360.0 * k2 * k2)
                - 1.0;
            ((kf * m.exp() + (kf - 1.0) / 2.0).ceil() as u64).saturating_sub(1)
        }
    }
}

/// Finds the smallest integer `w` satisfying `C(w, m) > r` (or equivalently `1 + max { w : C(w, m) <= r }`).
pub fn get_max_vertex(r: u64, m: usize, n: u64, use_lb: bool, c_val: u64) -> u64 {
    let k_lb = if use_lb {
        find_n(r, m)
    } else {
        (m as u64).saturating_sub(1)
    };
    if let Some(cand) = (1..=c_val)
        .map(|i| k_lb + i)
        .find(|&c| binom_u64(c as i64, m as i64) > r)
    {
        return cand;
    }
    let (mut low, mut high, mut ans) = (k_lb, n, k_lb);
    while low <= high {
        let mid = low + (high - low) / 2;
        if binom_u64(mid as i64, m as i64) <= r {
            ans = mid;
            low = mid + 1;
        } else if mid == 0 {
            break;
        } else {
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
    if k == 1 || x == 0 {
        return Ok(x);
    }
    let mut n = find_n(x, k).max(k as u64);
    while binom_checked(n as i64, k as i64)? < x {
        n += 1;
    }
    if exact && binom_checked(n as i64, k as i64)? != x {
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
                assert_eq!(
                    binom_checked(n, k).unwrap(),
                    binom_num_integer(n, k).unwrap()
                );
            }
        }
    }

    #[test]
    fn large_n_matches_num_integer() {
        for &(n, k) in &[(100i64, 3i64), (200, 5), (500, 4), (1000, 2)] {
            assert_eq!(
                binom_checked(n, k).unwrap(),
                binom_num_integer(n, k).unwrap()
            );
        }
        assert!(binom_checked(68, 34).is_err());
        // Regression test for 32-bit usize truncation (wasm32): 2^32 + 5 mod 2^32 == 5 <= 67
        let n_big = (1i64 << 32) + 5;
        let expected_c2 = (((n_big as u128) * ((n_big - 1) as u128)) / 2) as u64;
        assert_eq!(binom_checked(n_big, 1).unwrap(), n_big as u64);
        assert_eq!(binom_u64(n_big, 1), n_big as u64);
        assert_eq!(binom_checked(n_big, 2).unwrap(), expected_c2);
        assert_eq!(binom_u64(n_big, 2), expected_c2);
        assert!(binom_checked(n_big, 3).is_err());

        // Fast-path threshold boundary tests for k = 2, 3, 4
        for &(n, k) in &[
            (4_294_967_296i64, 2i64),
            (4_294_967_297, 2),
            (6_074_001_000, 2),
            (3_329_022, 3),
            (3_329_023, 3),
            (4_801_280, 3),
            (77_937, 4),
            (77_938, 4),
            (145_056, 4),
        ] {
            let expected = binom_num_integer(n, k).unwrap();
            assert_eq!(binom_checked(n, k).unwrap(), expected);
            assert_eq!(binom_u64(n, k), expected);
        }
        assert!(binom_checked(6_074_001_001, 2).is_err());
        assert!(binom_checked(4_801_281, 3).is_err());
        assert!(binom_checked(145_057, 4).is_err());
    }
}
