//! Validation, group inversion, counting, ranking, unranking, and successor stepping
//! for 0-based permutations of `{0, 1, ..., n - 1}`.

use crate::error::CombinError;

/// Precomputed exact factorials `0! ..= 20!` that fit in `u64`.
const FACTORIALS: [u64; 21] = [
    1,
    1,
    2,
    6,
    24,
    120,
    720,
    5_040,
    40_320,
    362_880,
    3_628_800,
    39_916_800,
    479_001_600,
    6_227_020_800,
    87_178_291_200,
    1_307_674_368_000,
    20_922_789_888_000,
    355_687_428_096_000,
    6_402_373_705_728_000,
    121_645_100_408_832_000,
    2_432_902_008_176_640_000,
];

/// Checks whether `p` is a valid 0-based permutation of `{0, 1, ..., n - 1}` for `n >= 1`.
pub fn perm_check(p: &[i64]) -> bool {
    let n = p.len();
    if n < 1 {
        return false;
    }
    let n_i64 = n as i64;
    if n <= 64 {
        let mut mask = 0u64;
        for &val in p {
            if val < 0 || val >= n_i64 {
                return false;
            }
            let bit = 1u64 << (val as u64);
            if (mask & bit) != 0 {
                return false;
            }
            mask |= bit;
        }
        true
    } else {
        let mut seen = vec![false; n];
        for &val in p {
            if val < 0 || val >= n_i64 {
                return false;
            }
            let idx = val as usize;
            if seen[idx] {
                return false;
            }
            seen[idx] = true;
        }
        true
    }
}

/// Returns the number of permutations of `n` elements (`n!`).
pub fn perm_count(n: usize) -> Result<u64, CombinError> {
    FACTORIALS
        .get(n)
        .copied()
        .ok_or(CombinError::Overflow("n! exceeds u64 range for n > 20"))
}

/// Computes the group inverse of a 0-based permutation of `{0, 1, ..., n - 1}`.
pub fn perm_inv(p: &[i64]) -> Result<Vec<i64>, CombinError> {
    if !perm_check(p) {
        return Err(CombinError::InvalidArgument("illegal permutation"));
    }
    let n = p.len();
    let mut pinv = vec![0i64; n];
    for (i, &val) in p.iter().enumerate() {
        pinv[val as usize] = i as i64;
    }
    Ok(pinv)
}

/// Computes the 0-based lexicographical rank of a 0-based permutation of `{0, 1, ..., n - 1}`.
pub fn perm_lex_rank(p: &[i64]) -> Result<u64, CombinError> {
    if !perm_check(p) {
        return Err(CombinError::InvalidArgument("illegal permutation"));
    }
    let n = p.len();
    if n > 20 {
        return Err(CombinError::Overflow("n! exceeds u64 range for n > 20"));
    }
    let mut a = p.to_vec();
    let mut rank = 0u64;
    for j in 0..n {
        let digit = a[j] as u64;
        rank += digit * FACTORIALS[n - 1 - j];
        let pivot = a[j];
        for item in &mut a[(j + 1)..] {
            if pivot < *item {
                *item -= 1;
            }
        }
    }
    Ok(rank)
}

/// Unranks a 0-based lexicographical rank into a 0-based permutation of `{0, 1, ..., n - 1}`.
pub fn perm_lex_unrank(rank: u64, n: usize) -> Result<Vec<i64>, CombinError> {
    if n < 1 {
        return Err(CombinError::InvalidArgument("n must be >= 1"));
    }
    let total = perm_count(n)?;
    if rank >= total {
        return Err(CombinError::RankOutOfBounds { rank, total });
    }
    let mut r = rank;
    let mut p = vec![0i64; n];
    p[n - 1] = 0;
    for j in 1..n {
        let fj = FACTORIALS[j];
        let fj1 = FACTORIALS[j + 1];
        let d = ((r % fj1) / fj) as i64;
        r -= (d as u64) * fj;
        p[n - j - 1] = d;
        for item in &mut p[(n - j)..n] {
            if *item >= d {
                *item += 1;
            }
        }
    }
    Ok(p)
}

/// Computes the lexicographical successor of a 0-based permutation of `{0, 1, ..., n - 1}`.
///
/// Passing `rank == -1` initializes to the identity permutation `[0, 1, ..., n - 1]` at rank `0`.
pub fn perm_lex_successor(p: &[i64], rank: i64) -> Result<(Vec<i64>, u64), CombinError> {
    let n = p.len();
    if n < 1 {
        return Err(CombinError::InvalidArgument("n must be >= 1"));
    }
    if rank == -1 {
        return Ok(((0..n as i64).collect(), 0));
    }
    if !perm_check(p) {
        return Err(CombinError::InvalidArgument("illegal permutation"));
    }
    let mut next = p.to_vec();
    let mut i = n - 1;
    while i > 0 && next[i - 1] > next[i] {
        i -= 1;
    }
    if i == 0 {
        return Ok(((0..n as i64).collect(), 0));
    }
    let mut j = n;
    while next[j - 1] < next[i - 1] {
        j -= 1;
    }
    next.swap(i - 1, j - 1);
    next[i..].reverse();
    Ok((next, (rank as u64) + 1))
}

// ============================================================================
// k-Permutations / Arrangements: ordered k-tuples of distinct elements in 0..n-1
// ============================================================================

/// Returns the number of `k`-arrangements (`k`-permutations) of `n` elements:
/// `P(n, k) = n! / (n - k)! = n * (n - 1) * ... * (n - k + 1)`.
pub fn arrangement_count(n: usize, k: usize) -> Result<u64, CombinError> {
    if k > n {
        return Ok(0);
    }
    let mut acc = 1u64;
    for i in 0..k {
        acc = acc
            .checked_mul((n - i) as u64)
            .ok_or(CombinError::Overflow(
                "arrangement count P(n, k) exceeds u64 range",
            ))?;
    }
    Ok(acc)
}

/// Checks whether `a` is a valid 0-based `k`-arrangement of distinct elements from `{0, ..., n - 1}`.
pub fn arrangement_check(a: &[i64], n: usize, k: usize) -> bool {
    if k > n || a.len() != k {
        return false;
    }
    let n_i64 = n as i64;
    if n <= 64 {
        let mut mask = 0u64;
        for &val in a {
            if val < 0 || val >= n_i64 {
                return false;
            }
            let bit = 1u64 << (val as u64);
            if (mask & bit) != 0 {
                return false;
            }
            mask |= bit;
        }
        true
    } else {
        let mut seen = vec![false; n];
        for &val in a {
            if val < 0 || val >= n_i64 {
                return false;
            }
            let idx = val as usize;
            if seen[idx] {
                return false;
            }
            seen[idx] = true;
        }
        true
    }
}

/// Computes the 0-based lexicographical rank of a single `k`-arrangement from `{0, ..., n - 1}`
/// via its truncated Lehmer code in mixed radix `(n, n - 1, ..., n - k + 1)`.
pub fn arrangement_rank_lex_scalar(a: &[i64], n: usize, k: usize) -> Result<u64, CombinError> {
    if !arrangement_check(a, n, k) {
        return Err(CombinError::InvalidArgument("illegal k-arrangement"));
    }
    let mut buf = a.to_vec();
    let mut rank = 0u64;
    for j in 0..k {
        let radix = (n - j) as u64;
        let digit = buf[j] as u64;
        rank = rank
            .checked_mul(radix)
            .and_then(|r| r.checked_add(digit))
            .ok_or(CombinError::Overflow("arrangement rank exceeds u64 range"))?;
        let pivot = buf[j];
        for item in &mut buf[(j + 1)..k] {
            if pivot < *item {
                *item -= 1;
            }
        }
    }
    Ok(rank)
}

/// Unranks a 0-based lexicographical rank `r` into a `k`-arrangement of `{0, ..., n - 1}`.
pub fn arrangement_unrank_lex_scalar(
    mut r: u64,
    n: usize,
    k: usize,
    out: &mut [i64],
) -> Result<(), CombinError> {
    let total = arrangement_count(n, k)?;
    if r >= total {
        return Err(CombinError::RankOutOfBounds { rank: r, total });
    }
    let mut digits = vec![0usize; k];
    for j in (0..k).rev() {
        let radix = (n - j) as u64;
        digits[j] = (r % radix) as usize;
        r /= radix;
    }
    let mut avail: Vec<i64> = (0..n as i64).collect();
    for (j, &d) in digits.iter().enumerate() {
        out[j] = avail.remove(d);
    }
    Ok(())
}

/// Batch-ranks `m` `k`-arrangements in lexicographical order.
pub fn arrangement_rank_lex_into(
    arrs: &[i64],
    m: usize,
    n: usize,
    k: usize,
    out: &mut [u64],
) -> Result<(), CombinError> {
    if arrs.len() != m * k || out.len() != m {
        return Err(CombinError::InvalidArgument(
            "arrs length must equal m * k and out length must equal m",
        ));
    }
    let _ = arrangement_count(n, k)?;
    if k == 0 {
        out.fill(0);
        return Ok(());
    }
    for (row, dst) in arrs.chunks_exact(k).zip(out.iter_mut()) {
        *dst = arrangement_rank_lex_scalar(row, n, k)?;
    }
    Ok(())
}

/// Batch-unranks `ranks` into `k`-arrangements of `{0, ..., n - 1}` in lexicographical order.
pub fn arrangement_unrank_lex_into(
    ranks: &[u64],
    n: usize,
    k: usize,
    out: &mut [i64],
) -> Result<(), CombinError> {
    if out.len() != ranks.len() * k {
        return Err(CombinError::InvalidArgument(
            "out length must equal ranks.len() * k",
        ));
    }
    let total = arrangement_count(n, k)?;
    if k == 0 {
        return Ok(());
    }
    for (&r, row) in ranks.iter().zip(out.chunks_exact_mut(k)) {
        if r >= total {
            return Err(CombinError::RankOutOfBounds { rank: r, total });
        }
        arrangement_unrank_lex_scalar(r, n, k, row)?;
    }
    Ok(())
}

/// Computes the lexicographical successor of a `k`-arrangement of `{0, ..., n - 1}`.
pub fn arrangement_lex_successor(
    a: &[i64],
    n: usize,
    k: usize,
    rank: i64,
) -> Result<(Vec<i64>, u64), CombinError> {
    if k > n || k == 0 {
        return Err(CombinError::InvalidArgument("1 <= k <= n required"));
    }
    if rank == -1 {
        return Ok(((0..k as i64).collect(), 0));
    }
    if !arrangement_check(a, n, k) {
        return Err(CombinError::InvalidArgument("illegal k-arrangement"));
    }
    let total = arrangement_count(n, k)?;
    let curr_r = if rank > 0 {
        rank as u64
    } else {
        arrangement_rank_lex_scalar(a, n, k)?
    };
    let next_r = if curr_r + 1 >= total { 0 } else { curr_r + 1 };
    let mut next = vec![0i64; k];
    arrangement_unrank_lex_scalar(next_r, n, k, &mut next)?;
    Ok((next, next_r))
}
