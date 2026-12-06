//! Restricted integer partitions of `n` into `npart` positive parts.

use ndarray::{s, Array1, Array2, ArrayView1, ArrayView2, ArrayViewMut1};

use crate::error::CombinError;
use crate::{rank_rows, unrank_rows_try};

/// Builds the `(n + 1) x (npart + 1)` dynamic programming table `P(i, j)` of restricted partition counts.
pub fn npart_table(n: usize, npart: usize) -> Array2<i64> {
    let mut table = Array2::<i64>::zeros((n + 1, npart + 1));
    table[[0, 0]] = 1;
    for i in 1..=n {
        for j in 1..=npart.min(i) {
            table[[i, j]] = table[[i - 1, j - 1]] + if i >= 2 * j { table[[i - j, j]] } else { 0 };
        }
    }
    table
}

/// Returns the number of partitions of `n` into `npart` non-empty parts.
pub fn npart_count(n: i64, npart: i64) -> i64 {
    if n <= 0 || npart <= 0 || n < npart {
        return 0;
    }
    let (Ok(nu), Ok(ku)) = (usize::try_from(n), usize::try_from(npart)) else {
        return 0;
    };
    npart_table(nu, ku)[[nu, ku]]
}

/// Checks whether `a` is a valid partition of `n` into `npart` parts in restricted standard form
/// (`1 <= a_0 <= a_1 <= ... <= a_{npart - 1}` and `sum(a) == n`).
pub fn npart_rsf_check(a: &[i64], n: usize, npart: usize) -> bool {
    let n_i64 = n as i64;
    n >= 1
        && npart >= 1
        && n >= npart
        && a.len() == npart
        && a.iter().all(|&p| p >= 1 && p <= n_i64)
        && a.windows(2).all(|w| w[0] <= w[1])
        && a.iter().sum::<i64>() == n_i64
}

fn npart_rsf_lex_rank_with_table(
    a: &[i64],
    n: usize,
    npart: usize,
    table: &Array2<i64>,
) -> Result<u64, CombinError> {
    if !npart_rsf_check(a, n, npart) {
        return Err(CombinError::InvalidArgument("illegal RSF partition"));
    }
    let mut b = Array1::from_iter(a.iter().rev().copied());
    let (mut rank, mut ncopy, mut k) = (0u64, n, npart);
    while ncopy > 0 && k > 0 {
        if b[k - 1] == 1 {
            ncopy -= 1;
            k -= 1;
        } else {
            b.slice_mut(s![..k]).mapv_inplace(|x| x - 1);
            rank += table[[ncopy - 1, k - 1]] as u64;
            ncopy -= k;
        }
    }
    Ok(rank)
}

/// Computes the 0-based lexicographical rank of a restricted standard-form partition `a`.
pub fn npart_rsf_lex_rank(a: &[i64], n: usize, npart: usize) -> Result<u64, CombinError> {
    if !npart_rsf_check(a, n, npart) {
        return Err(CombinError::InvalidArgument("illegal RSF partition"));
    }
    let table = npart_table(n, npart);
    npart_rsf_lex_rank_with_table(a, n, npart, &table)
}

/// Batch-ranks `m` restricted standard-form partitions of `n` into `npart` parts, sharing a single DP table.
pub fn npart_rsf_lex_rank_batch(
    parts: ArrayView2<'_, i64>,
    n: usize,
    npart: usize,
) -> Result<Array1<u64>, CombinError> {
    if n < 1 || npart < 1 {
        return Err(CombinError::InvalidArgument("n and npart must be >= 1"));
    }
    let table = npart_table(n, npart);
    rank_rows(parts, |row| match row.as_slice() {
        Some(s) => npart_rsf_lex_rank_with_table(s, n, npart, &table),
        None => npart_rsf_lex_rank_with_table(&row.to_vec(), n, npart, &table),
    })
}

fn npart_rsf_lex_unrank_with_table(
    rank: i64,
    nu: usize,
    ku: usize,
    table: &Array2<i64>,
    mut out: ArrayViewMut1<'_, i64>,
) -> Result<(), CombinError> {
    let total = table[[nu, ku]];
    if rank < 0 || rank >= total {
        return Err(CombinError::InvalidArgument("illegal rank"));
    }
    out.fill(0);
    let (mut ncopy, mut k, mut r) = (nu, ku, rank);
    while ncopy > 0 && k > 0 {
        let cutoff = table[[ncopy - 1, k - 1]];
        if r < cutoff {
            out[ku - k] += 1;
            ncopy -= 1;
            k -= 1;
        } else {
            out.slice_mut(s![(ku - k)..]).mapv_inplace(|x| x + 1);
            r -= cutoff;
            ncopy -= k;
        }
    }
    Ok(())
}

/// Unranks the 0-based lexicographical restricted standard-form partition of `n` into `npart` parts.
pub fn npart_rsf_lex_unrank(rank: i64, n: i64, npart: i64) -> Result<Array1<i64>, CombinError> {
    if n <= 0 {
        return Err(CombinError::InvalidArgument("n must be > 0"));
    }
    if npart < 1 || n < npart {
        return Err(CombinError::InvalidArgument("illegal npart"));
    }
    let nu =
        usize::try_from(n).map_err(|_| CombinError::Overflow("n exceeds addressable memory"))?;
    let ku = usize::try_from(npart)
        .map_err(|_| CombinError::Overflow("npart exceeds addressable memory"))?;
    let table = npart_table(nu, ku);
    let mut a = Array1::<i64>::zeros(ku);
    npart_rsf_lex_unrank_with_table(rank, nu, ku, &table, a.view_mut())?;
    Ok(a)
}

/// Batch-unranks `ranks` into an `(m, npart)` 2D array of restricted standard-form partitions, sharing a single DP table.
pub fn npart_rsf_lex_unrank_batch(
    ranks: ArrayView1<'_, u64>,
    n: i64,
    npart: i64,
) -> Result<Array2<i64>, CombinError> {
    if n <= 0 {
        return Err(CombinError::InvalidArgument("n must be > 0"));
    }
    if npart < 1 || n < npart {
        return Err(CombinError::InvalidArgument("illegal npart"));
    }
    let nu =
        usize::try_from(n).map_err(|_| CombinError::Overflow("n exceeds addressable memory"))?;
    let ku = usize::try_from(npart)
        .map_err(|_| CombinError::Overflow("npart exceeds addressable memory"))?;
    if ranks.is_empty() {
        return Ok(Array2::zeros((0, ku)));
    }
    let table = npart_table(nu, ku);
    unrank_rows_try(ranks, ku, |r, row| {
        let r_i64 = i64::try_from(r).map_err(|_| CombinError::InvalidArgument("illegal rank"))?;
        npart_rsf_lex_unrank_with_table(r_i64, nu, ku, &table, row)
    })
}

/// Generates all `P(n, npart)` restricted standard-form partitions as a 2D array.
pub fn nparts(n: i64, npart: i64) -> Result<Array2<i64>, CombinError> {
    let total = npart_count(n, npart);
    if total == 0 {
        let ku = if npart > 0 { npart as usize } else { 0 };
        return Ok(Array2::zeros((0, ku)));
    }
    let total_u64 = total as u64;
    let _ = usize::try_from(total_u64)
        .map_err(|_| CombinError::Overflow("partition count exceeds addressable memory"))?;
    let ranks = Array1::from_iter(0..total_u64);
    npart_rsf_lex_unrank_batch(ranks.view(), n, npart)
}

/// Computes the lexicographical successor of a restricted standard-form partition.
pub fn npart_rsf_lex_successor(
    a: &[i64],
    n: usize,
    npart: usize,
    rank: i64,
) -> Result<(Array1<i64>, u64), CombinError> {
    if n < 1 || npart < 1 || n < npart {
        return Err(CombinError::InvalidArgument("illegal n or npart"));
    }
    let init = || {
        let mut v = Array1::from_elem(npart, 1i64);
        v[npart - 1] = (n - (npart - 1)) as i64;
        (v, 0u64)
    };
    if rank == -1 {
        return Ok(init());
    }
    if !npart_rsf_check(a, n, npart) {
        return Err(CombinError::InvalidArgument("illegal RSF partition"));
    }
    let mut next = Array1::from_vec(a.to_vec());
    let Some(i) = (2..=npart).find(|&i| next[npart - i] + 1 < next[npart - 1]) else {
        return Ok(init());
    };
    next[npart - i] += 1;
    let pivot = next[npart - i];
    let tail_excess: i64 = (2..i).map(|j| next[npart - j] - pivot).sum();
    if i > 2 {
        next.slice_mut(s![(npart - i + 1)..(npart - 1)]).fill(pivot);
    }
    next[npart - 1] += tail_excess - 1;
    Ok((next, (rank as u64) + 1))
}
