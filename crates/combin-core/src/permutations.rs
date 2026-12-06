//! Validation, group inversion, counting, ranking, unranking, and successor stepping
//! for 0-based permutations of `{0, 1, ..., n - 1}`.

use ndarray::{s, Array1, Array2, ArrayView1, ArrayView2, ArrayViewMut1};

use crate::error::CombinError;
use crate::{rank_rows, unrank_rows_try};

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
    !p.is_empty() && arrangement_check(p, p.len(), p.len())
}

/// Returns the number of permutations of `n` elements (`n!`).
pub fn perm_count(n: usize) -> Result<u64, CombinError> {
    FACTORIALS
        .get(n)
        .copied()
        .ok_or(CombinError::Overflow("n! exceeds u64 range for n > 20"))
}

/// Computes the group inverse of a 0-based permutation of `{0, 1, ..., n - 1}`.
pub fn perm_inv(p: &[i64]) -> Result<Array1<i64>, CombinError> {
    if !perm_check(p) {
        return Err(CombinError::InvalidArgument("illegal permutation"));
    }
    let mut pinv = Array1::<i64>::zeros(p.len());
    for (i, &val) in p.iter().enumerate() {
        pinv[val as usize] = i as i64;
    }
    Ok(pinv)
}

/// Computes the group inverse for each row of a 2D `(m, n)` batch of 0-based permutations.
pub fn perm_inv_batch(perms: ArrayView2<'_, i64>) -> Result<Array2<i64>, CombinError> {
    let (m, n) = perms.dim();
    let mut out = Array2::<i64>::zeros((m, n));
    for (row, mut dst) in perms.rows().into_iter().zip(out.rows_mut()) {
        let inv = match row.as_slice() {
            Some(s) => perm_inv(s)?,
            None => perm_inv(&row.to_vec())?,
        };
        dst.assign(&inv);
    }
    Ok(out)
}

/// Generates all `n!` permutations of `{0, ..., n - 1}` in `"lex"` or `"gray"` order.
pub fn perms(n: usize, is_gray: bool) -> Result<Array2<i64>, CombinError> {
    let total = perm_count(n)?;
    let _ = usize::try_from(total)
        .map_err(|_| CombinError::Overflow("permutation count exceeds addressable memory"))?;
    let ranks = Array1::from_iter(0..total);
    perm_unrank_batch(ranks.view(), n, is_gray)
}

/// Computes the 0-based lexicographical rank of a 0-based permutation of `{0, 1, ..., n - 1}`.
pub fn perm_lex_rank(p: &[i64]) -> Result<u64, CombinError> {
    if !perm_check(p) {
        return Err(CombinError::InvalidArgument("illegal permutation"));
    }
    let n = p.len();
    let _ = perm_count(n)?;
    let mut a = Array1::from_vec(p.to_vec());
    let mut rank = 0u64;
    for j in 0..n {
        let pivot = a[j];
        rank += (pivot as u64) * FACTORIALS[n - 1 - j];
        a.slice_mut(s![(j + 1)..])
            .mapv_inplace(|x| if pivot < x { x - 1 } else { x });
    }
    Ok(rank)
}

/// Computes the 0-based Steinhaus-Johnson-Trotter (Gray code) rank of a 0-based permutation.
///
/// Adjacent permutations in Trotter-Johnson order differ by a single adjacent transposition.
pub fn perm_gray_rank(p: &[i64]) -> Result<u64, CombinError> {
    if !perm_check(p) {
        return Err(CombinError::InvalidArgument("illegal permutation"));
    }
    let n = p.len();
    let _ = perm_count(n)?;
    let mut r = 0u64;
    for j in 1..=n {
        let target = (j - 1) as i64;
        let mut pos = 0u64;
        for &v in p {
            if v == target {
                break;
            }
            if v < target {
                pos += 1;
            }
        }
        let rem = if r % 2 == 1 {
            pos
        } else {
            (j as u64) - 1 - pos
        };
        r = (j as u64) * r + rem;
    }
    Ok(r)
}

/// Unranks a 0-based lexicographical rank into a 0-based permutation of `{0, 1, ..., n - 1}`.
pub fn perm_lex_unrank(rank: u64, n: usize) -> Result<Array1<i64>, CombinError> {
    if n < 1 {
        return Err(CombinError::InvalidArgument("n must be >= 1"));
    }
    let total = perm_count(n)?;
    if rank >= total {
        return Err(CombinError::RankOutOfBounds { rank, total });
    }
    let mut r = rank;
    let mut p = Array1::<i64>::zeros(n);
    for j in 1..n {
        let (fj, fj1) = (FACTORIALS[j], FACTORIALS[j + 1]);
        let d = ((r % fj1) / fj) as i64;
        r -= (d as u64) * fj;
        p[n - j - 1] = d;
        p.slice_mut(s![(n - j)..n])
            .mapv_inplace(|x| if x >= d { x + 1 } else { x });
    }
    Ok(p)
}

/// Unranks a 0-based Steinhaus-Johnson-Trotter (Gray code) rank into a 0-based permutation.
pub fn perm_gray_unrank(rank: u64, n: usize) -> Result<Array1<i64>, CombinError> {
    if n < 1 {
        return Err(CombinError::InvalidArgument("n must be >= 1"));
    }
    let total = perm_count(n)?;
    if rank >= total {
        return Err(CombinError::RankOutOfBounds { rank, total });
    }
    let mut rems = vec![0usize; n];
    let mut pars = vec![false; n];
    let mut cur = rank;
    for j in (1..=n).rev() {
        rems[j - 1] = (cur % (j as u64)) as usize;
        cur /= j as u64;
        pars[j - 1] = cur % 2 == 1;
    }
    let mut p = Vec::with_capacity(n);
    for j in 1..=n {
        let pos = if pars[j - 1] {
            rems[j - 1]
        } else {
            j - 1 - rems[j - 1]
        };
        p.insert(pos, (j - 1) as i64);
    }
    Ok(Array1::from_vec(p))
}

/// Batch-ranks `m` permutations in lexicographical or Steinhaus-Johnson-Trotter Gray order.
pub fn perm_rank_batch(
    perms: ArrayView2<'_, i64>,
    is_gray: bool,
) -> Result<Array1<u64>, CombinError> {
    rank_rows(perms, |row| {
        let buf;
        let slice = match row.as_slice() {
            Some(s) => s,
            None => {
                buf = row.to_vec();
                &buf
            }
        };
        if is_gray {
            perm_gray_rank(slice)
        } else {
            perm_lex_rank(slice)
        }
    })
}

/// Batch-unranks `ranks` into an `(m, n)` 2D array of permutations in lex or Gray order.
pub fn perm_unrank_batch(
    ranks: ArrayView1<'_, u64>,
    n: usize,
    is_gray: bool,
) -> Result<Array2<i64>, CombinError> {
    unrank_rows_try(ranks, n, |r, mut row| {
        let p = if is_gray {
            perm_gray_unrank(r, n)?
        } else {
            perm_lex_unrank(r, n)?
        };
        row.assign(&p);
        Ok(())
    })
}

/// Computes the lexicographical successor of a 0-based permutation of `{0, 1, ..., n - 1}`.
///
/// Passing `rank == -1` initializes to the identity permutation `[0, 1, ..., n - 1]` at rank `0`.
pub fn perm_lex_successor(p: &[i64], rank: i64) -> Result<(Array1<i64>, u64), CombinError> {
    let n = p.len();
    if n < 1 {
        return Err(CombinError::InvalidArgument("n must be >= 1"));
    }
    if rank == -1 {
        return Ok((Array1::from_iter(0..n as i64), 0));
    }
    if !perm_check(p) {
        return Err(CombinError::InvalidArgument("illegal permutation"));
    }
    let mut next = p.to_vec();
    let Some(i) = (1..n).rev().find(|&i| next[i - 1] < next[i]) else {
        return Ok((Array1::from_iter(0..n as i64), 0));
    };
    let j = (1..=n)
        .rev()
        .find(|&j| next[j - 1] > next[i - 1])
        .unwrap_or(n);
    next.swap(i - 1, j - 1);
    next[i..].reverse();
    Ok((Array1::from_vec(next), (rank as u64) + 1))
}

/// Computes the Steinhaus-Johnson-Trotter (Gray code) successor of a 0-based permutation.
pub fn perm_gray_successor(p: &[i64], rank: i64) -> Result<(Array1<i64>, u64), CombinError> {
    let n = p.len();
    if n < 1 {
        return Err(CombinError::InvalidArgument("n must be >= 1"));
    }
    if rank == -1 {
        return Ok((Array1::from_iter(0..n as i64), 0));
    }
    if !perm_check(p) {
        return Err(CombinError::InvalidArgument("illegal permutation"));
    }
    let total = perm_count(n)?;
    let curr_r = if rank > 0 {
        rank as u64
    } else {
        perm_gray_rank(p)?
    };
    let next_r = if curr_r + 1 >= total { 0 } else { curr_r + 1 };
    Ok((perm_gray_unrank(next_r, n)?, next_r))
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
    (0..k).try_fold(1u64, |acc, i| {
        acc.checked_mul((n - i) as u64).ok_or(CombinError::Overflow(
            "arrangement count P(n, k) exceeds u64 range",
        ))
    })
}

/// Checks whether `a` is a valid 0-based `k`-arrangement of distinct elements from `{0, ..., n - 1}`.
pub fn arrangement_check(a: &[i64], n: usize, k: usize) -> bool {
    if k > n || a.len() != k {
        return false;
    }
    let n_i64 = n as i64;
    let mut seen = vec![false; n];
    for &val in a {
        if val < 0 || val >= n_i64 || seen[val as usize] {
            return false;
        }
        seen[val as usize] = true;
    }
    true
}

/// Computes the 0-based lexicographical rank of a single `k`-arrangement from `{0, ..., n - 1}`
/// via its truncated Lehmer code in mixed radix `(n, n - 1, ..., n - k + 1)`.
pub fn arrangement_rank_lex_scalar(a: &[i64], n: usize, k: usize) -> Result<u64, CombinError> {
    if !arrangement_check(a, n, k) {
        return Err(CombinError::InvalidArgument("illegal k-arrangement"));
    }
    let mut buf = Array1::from_vec(a.to_vec());
    let mut rank = 0u64;
    for j in 0..k {
        let pivot = buf[j];
        rank = rank
            .checked_mul((n - j) as u64)
            .and_then(|r| r.checked_add(pivot as u64))
            .ok_or(CombinError::Overflow("arrangement rank exceeds u64 range"))?;
        buf.slice_mut(s![(j + 1)..k])
            .mapv_inplace(|x| if pivot < x { x - 1 } else { x });
    }
    Ok(rank)
}

/// Unranks a 0-based lexicographical rank `r` into a `k`-arrangement of `{0, ..., n - 1}`.
pub fn arrangement_unrank_lex_scalar(
    mut r: u64,
    n: usize,
    k: usize,
    mut out: ArrayViewMut1<'_, i64>,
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
    for (slot, &d) in out.iter_mut().zip(digits.iter()) {
        *slot = avail.remove(d);
    }
    Ok(())
}

/// Batch-ranks `m` `k`-arrangements in lexicographical order.
pub fn arrangement_rank_lex(
    arrs: ArrayView2<'_, i64>,
    n: usize,
) -> Result<Array1<u64>, CombinError> {
    let k = arrs.ncols();
    let _ = arrangement_count(n, k)?;
    if k == 0 {
        return Ok(Array1::zeros(arrs.nrows()));
    }
    rank_rows(arrs, |row| {
        if let Some(s) = row.as_slice() {
            arrangement_rank_lex_scalar(s, n, k)
        } else {
            arrangement_rank_lex_scalar(&row.to_vec(), n, k)
        }
    })
}

/// Batch-unranks `ranks` into an `(m, k)` 2D array of `k`-arrangements of `{0, ..., n - 1}` in lexicographical order.
pub fn arrangement_unrank_lex(
    ranks: ArrayView1<'_, u64>,
    n: usize,
    k: usize,
) -> Result<Array2<i64>, CombinError> {
    let _ = arrangement_count(n, k)?;
    if k == 0 {
        return Ok(Array2::zeros((ranks.len(), 0)));
    }
    unrank_rows_try(ranks, k, |r, row| {
        arrangement_unrank_lex_scalar(r, n, k, row)
    })
}

/// Generates all `P(n, k)` `k`-arrangements of `{0, ..., n - 1}` in lexicographical order.
pub fn arrangements(n: usize, k: usize) -> Result<Array2<i64>, CombinError> {
    let total = arrangement_count(n, k)?;
    let _ = usize::try_from(total)
        .map_err(|_| CombinError::Overflow("arrangement count exceeds addressable memory"))?;
    let ranks = Array1::from_iter(0..total);
    arrangement_unrank_lex(ranks.view(), n, k)
}

/// Computes the lexicographical successor of a `k`-arrangement of `{0, ..., n - 1}`.
pub fn arrangement_lex_successor(
    a: &[i64],
    n: usize,
    k: usize,
    rank: i64,
) -> Result<(Array1<i64>, u64), CombinError> {
    if k > n || k == 0 {
        return Err(CombinError::InvalidArgument("1 <= k <= n required"));
    }
    if rank == -1 {
        return Ok((Array1::from_iter(0..k as i64), 0));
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
    let mut next = Array1::<i64>::zeros(k);
    arrangement_unrank_lex_scalar(next_r, n, k, next.view_mut())?;
    Ok((next, next_r))
}
