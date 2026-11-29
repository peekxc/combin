//! Enumeration, ranking, unranking, successor stepping, and validation for integer compositions
//! `a_0 + a_1 + ... + a_{k - 1} = n` (`a_i >= 0`) via the stars-and-bars bijection to combinations.

use crate::combinations::{
    comb_rank_colex_scalar, comb_rank_lex_scalar, comb_unrank_colex_scalar, comb_unrank_lex_scalar,
};
use crate::error::CombinError;
use crate::special::binom_checked;

/// Returns the number of weak compositions of `n` into `k` non-negative integer parts:
/// `C(n + k - 1, k - 1)`.
pub fn comp_count(n: usize, k: usize) -> Result<u64, CombinError> {
    if k == 0 {
        return Ok(if n == 0 { 1 } else { 0 });
    }
    binom_checked((n + k - 1) as i64, (k - 1) as i64)
}

/// Checks whether `a` is a valid weak composition of `n` into `k` non-negative parts
/// (`a_i >= 0` and `sum(a) == n`).
pub fn comp_check(a: &[i64], n: usize, k: usize) -> bool {
    if k == 0 || a.len() != k {
        return false;
    }
    let mut sum = 0i64;
    for &part in a {
        if part < 0 {
            return false;
        }
        sum += part;
    }
    sum == (n as i64)
}

/// Maps a weak composition `a = (a_0, ..., a_{k-1})` of `n` into its `(k - 1)` divider positions
/// `c_j = (a_0 + ... + a_j) + j` in `{0, ..., n + k - 2}`.
#[inline]
fn comp_to_dividers(a: &[i64], dividers: &mut [i64]) {
    let mut prefix = 0i64;
    for (j, slot) in dividers.iter_mut().enumerate() {
        prefix += a[j];
        *slot = prefix + (j as i64);
    }
}

/// Maps `(k - 1)` divider positions `c_0 < c_1 < ... < c_{k - 2}` in `{0, ..., n + k - 2}`
/// back into a weak composition `a = (a_0, ..., a_{k - 1})` summing to `n`.
#[inline]
fn dividers_to_comp(dividers: &[i64], n: usize, k: usize, out: &mut [i64]) {
    if k == 1 {
        out[0] = n as i64;
        return;
    }
    out[0] = dividers[0];
    for j in 1..(k - 1) {
        out[j] = dividers[j] - dividers[j - 1] - 1;
    }
    out[k - 1] = (n + k - 1) as i64 - dividers[k - 2] - 1;
}

/// Batch-ranks `m` weak compositions of `n` into `k` parts in lexicographical or colexicographical order.
///
/// Notice that under the stars-and-bars divider mapping `c_j = sum_{i<=j} a_i + j`, a smaller first part
/// `a_0` produces a smaller divider `c_0`, so lexicographical order on compositions `(a_0, ..., a_{k-1})`
/// corresponds directly to lexicographical order on divider combinations `(c_0, ..., c_{k-2})`.
pub fn comp_rank_into(
    comps: &[i64],
    m: usize,
    n: usize,
    k: usize,
    is_lex: bool,
    out: &mut [u64],
) -> Result<(), CombinError> {
    if k == 0 || comps.len() != m * k || out.len() != m {
        return Err(CombinError::InvalidArgument(
            "comps length must equal m * k and out length must equal m",
        ));
    }
    if k == 1 {
        for (&val, dst) in comps.iter().zip(out.iter_mut()) {
            if val != (n as i64) {
                return Err(CombinError::InvalidArgument("illegal composition"));
            }
            *dst = 0;
        }
        return Ok(());
    }
    let n_bars = n + k - 1;
    let k_bars = k - 1;
    let total = binom_checked(n_bars as i64, k_bars as i64)?;
    let mut dividers = vec![0i64; k_bars];
    for (row, dst) in comps.chunks_exact(k).zip(out.iter_mut()) {
        if !comp_check(row, n, k) {
            return Err(CombinError::InvalidArgument("illegal composition"));
        }
        comp_to_dividers(row, &mut dividers);
        *dst = if is_lex {
            comb_rank_lex_scalar(&dividers, n_bars, total, true)
        } else {
            comb_rank_colex_scalar(&dividers, true)
        };
    }
    Ok(())
}

/// Batch-unranks `ranks` into weak compositions of `n` into `k` non-negative parts.
pub fn comp_unrank_into(
    ranks: &[u64],
    n: usize,
    k: usize,
    is_lex: bool,
    out: &mut [i64],
) -> Result<(), CombinError> {
    if k == 0 || out.len() != ranks.len() * k {
        return Err(CombinError::InvalidArgument(
            "out length must equal ranks.len() * k with k >= 1",
        ));
    }
    let total = comp_count(n, k)?;
    if k == 1 {
        for (&r, slot) in ranks.iter().zip(out.iter_mut()) {
            if r >= total {
                return Err(CombinError::RankOutOfBounds { rank: r, total });
            }
            *slot = n as i64;
        }
        return Ok(());
    }
    let n_bars = n + k - 1;
    let k_bars = k - 1;
    let mut dividers = vec![0i64; k_bars];
    for (&r, row) in ranks.iter().zip(out.chunks_exact_mut(k)) {
        if r >= total {
            return Err(CombinError::RankOutOfBounds { rank: r, total });
        }
        if is_lex {
            comb_unrank_lex_scalar(r, n_bars, k_bars, total, &mut dividers);
        } else {
            comb_unrank_colex_scalar(r, k_bars, &mut dividers);
        }
        dividers_to_comp(&dividers, n, k, row);
    }
    Ok(())
}

/// Generates all `C(n + k - 1, k - 1)` weak compositions of `n` into `k` parts.
pub fn comps_into(n: usize, k: usize, is_lex: bool, out: &mut [i64]) -> Result<(), CombinError> {
    let total = comp_count(n, k)? as usize;
    if out.len() != total * k {
        return Err(CombinError::InvalidArgument(
            "out length must equal C(n + k - 1, k - 1) * k",
        ));
    }
    let ranks: Vec<u64> = (0..total as u64).collect();
    comp_unrank_into(&ranks, n, k, is_lex, out)
}

/// Computes the lexicographical successor of a weak composition of `n` into `k` parts.
///
/// Passing `rank == -1` initializes to `[0, ..., 0, n]` at rank `0`.
pub fn comp_lex_successor(
    a: &[i64],
    n: usize,
    k: usize,
    rank: i64,
) -> Result<(Vec<i64>, u64), CombinError> {
    if k == 0 {
        return Err(CombinError::InvalidArgument("k must be >= 1"));
    }
    if rank == -1 {
        let mut init = vec![0i64; k];
        init[k - 1] = n as i64;
        return Ok((init, 0));
    }
    if !comp_check(a, n, k) {
        return Err(CombinError::InvalidArgument("illegal composition"));
    }
    if k == 1 || a[0] == (n as i64) {
        let mut init = vec![0i64; k];
        init[k - 1] = n as i64;
        return Ok((init, 0));
    }
    // Find rightmost position j >= 1 with a[j] > 0; increment a[j - 1], move (a[j] - 1) to a[k - 1]
    let mut next = a.to_vec();
    let mut j = k - 1;
    while j > 0 && next[j] == 0 {
        j -= 1;
    }
    let rem = next[j] - 1;
    next[j] = 0;
    next[j - 1] += 1;
    next[k - 1] = rem;
    Ok((next, (rank as u64) + 1))
}
