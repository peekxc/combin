//! Restricted integer partitions of `n` into `npart` positive parts.

use crate::error::CombinError;

/// Builds the `(n + 1) x (npart + 1)` dynamic programming table `P(i, j)` of restricted partition counts.
pub fn npart_table(n: usize, npart: usize) -> Vec<i64> {
    let cols = npart + 1;
    let mut table = vec![0i64; (n + 1) * cols];
    table[0] = 1;
    for i in 1..=n {
        for j in 1..=npart {
            let val = if i < j {
                0
            } else if i < 2 * j {
                table[(i - 1) * cols + (j - 1)]
            } else {
                table[(i - 1) * cols + (j - 1)] + table[(i - j) * cols + j]
            };
            table[i * cols + j] = val;
        }
    }
    table
}

/// Returns the number of partitions of `n` into `npart` non-empty parts.
pub fn npart_count(n: i64, npart: i64) -> i64 {
    if n <= 0 || npart <= 0 || n < npart {
        return 0;
    }
    let nu = n as usize;
    let ku = npart as usize;
    let table = npart_table(nu, ku);
    table[nu * (ku + 1) + ku]
}

/// Checks whether `a` is a valid partition of `n` into `npart` parts in restricted standard form
/// (`1 <= a_0 <= a_1 <= ... <= a_{npart - 1}` and `sum(a) == n`).
pub fn npart_rsf_check(a: &[i64], n: usize, npart: usize) -> bool {
    if n < 1 || npart < 1 || n < npart || a.len() != npart {
        return false;
    }
    let n_i64 = n as i64;
    let mut sum = 0i64;
    for (i, &part) in a.iter().enumerate() {
        if part < 1 || part > n_i64 {
            return false;
        }
        if i > 0 && part < a[i - 1] {
            return false;
        }
        sum += part;
    }
    sum == n_i64
}

/// Computes the 0-based lexicographical rank of a restricted standard-form partition `a`.
pub fn npart_rsf_lex_rank(a: &[i64], n: usize, npart: usize) -> Result<u64, CombinError> {
    if !npart_rsf_check(a, n, npart) {
        return Err(CombinError::InvalidArgument("illegal RSF partition"));
    }
    let cols = npart + 1;
    let table = npart_table(n, npart);
    let mut b: Vec<i64> = a.iter().rev().copied().collect();
    let mut rank = 0u64;
    let mut ncopy = n;
    let mut k = npart;
    while ncopy > 0 && k > 0 {
        if b[k - 1] == 1 {
            ncopy -= 1;
            k -= 1;
        } else {
            for item in &mut b[..k] {
                *item -= 1;
            }
            rank += table[(ncopy - 1) * cols + (k - 1)] as u64;
            ncopy -= k;
        }
    }
    Ok(rank)
}

/// Unranks the 0-based lexicographical restricted standard-form partition of `n` into `npart` parts.
pub fn npart_rsf_lex_unrank(rank: i64, n: i64, npart: i64) -> Result<Vec<i64>, CombinError> {
    if n <= 0 {
        return Err(CombinError::InvalidArgument("n must be > 0"));
    }
    if npart < 1 || n < npart {
        return Err(CombinError::InvalidArgument("illegal npart"));
    }
    let total = npart_count(n, npart);
    if rank < 0 || rank >= total {
        return Err(CombinError::InvalidArgument("illegal rank"));
    }
    let nu = n as usize;
    let ku = npart as usize;
    let cols = ku + 1;
    let table = npart_table(nu, ku);
    let mut a = vec![0i64; ku];
    let mut ncopy = nu;
    let mut k = ku;
    let mut r = rank;

    while ncopy > 0 && k > 0 {
        let cutoff = table[(ncopy - 1) * cols + (k - 1)];
        if r < cutoff {
            a[ku - k] += 1;
            ncopy -= 1;
            k -= 1;
        } else {
            for item in &mut a[(ku - k)..] {
                *item += 1;
            }
            r -= cutoff;
            ncopy -= k;
        }
    }
    Ok(a)
}

/// Computes the lexicographical successor of a restricted standard-form partition.
pub fn npart_rsf_lex_successor(
    a: &[i64],
    n: usize,
    npart: usize,
    rank: i64,
) -> Result<(Vec<i64>, u64), CombinError> {
    if n < 1 || npart < 1 || n < npart {
        return Err(CombinError::InvalidArgument("illegal n or npart"));
    }
    if rank == -1 {
        let mut init = vec![1i64; npart];
        init[npart - 1] = (n - (npart - 1)) as i64;
        return Ok((init, 0));
    }
    if !npart_rsf_check(a, n, npart) {
        return Err(CombinError::InvalidArgument("illegal RSF partition"));
    }
    let mut next = a.to_vec();
    let mut i = 2usize;
    while i <= npart && next[npart - i] + 1 >= next[npart - 1] {
        i += 1;
    }
    if i == npart + 1 {
        let mut init = vec![1i64; npart];
        init[npart - 1] = (n - (npart - 1)) as i64;
        return Ok((init, 0));
    }
    next[npart - i] += 1;
    let pivot = next[npart - i];
    let mut d = -1i64;
    for j in (2..i).rev() {
        d += next[npart - j] - pivot;
        next[npart - j] = pivot;
    }
    next[npart - 1] += d;
    Ok((next, (rank as u64) + 1))
}
