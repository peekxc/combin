//! Enumeration, ranking, unranking, successor stepping, and validation for integer compositions
//! `a_0 + a_1 + ... + a_{k - 1} = n` (`a_i >= 0`) via the stars-and-bars bijection to combinations.

use ndarray::{s, Array1, Array2, ArrayView1, ArrayView2};

use crate::combinations::{comb_rank_colex, comb_rank_lex, comb_unrank_colex, comb_unrank_lex};
use crate::error::CombinError;
use crate::special::binom_checked;

/// Returns the number of weak compositions of `n` into `k` non-negative integer parts:
/// `C(n + k - 1, k - 1)`.
pub fn comp_count(n: usize, k: usize) -> Result<u64, CombinError> {
    if k == 0 {
        return Ok(u64::from(n == 0));
    }
    binom_checked((n + k - 1) as i64, (k - 1) as i64)
}

/// Checks whether `a` is a valid weak composition of `n` into `k` non-negative parts
/// (`a_i >= 0` and `sum(a) == n`).
pub fn comp_check(a: &[i64], n: usize, k: usize) -> bool {
    k > 0 && a.len() == k && a.iter().all(|&p| p >= 0) && a.iter().sum::<i64>() == (n as i64)
}

/// Batch-ranks `m` weak compositions of `n` into `k` parts in lexicographical or colexicographical order.
///
/// Notice that under the stars-and-bars divider mapping `c_j = sum_{i<=j} a_i + j`, a smaller first part
/// `a_0` produces a smaller divider `c_0`, so lexicographical order on compositions `(a_0, ..., a_{k-1})`
/// corresponds directly to lexicographical order on divider combinations `(c_0, ..., c_{k-2})`.
pub fn comp_rank(
    comps: ArrayView2<'_, i64>,
    n: usize,
    is_lex: bool,
) -> Result<Array1<u64>, CombinError> {
    let (m, k) = comps.dim();
    if k == 0 {
        return Err(CombinError::InvalidArgument("k must be >= 1"));
    }
    for row in comps.rows() {
        let valid = row.iter().all(|&p| p >= 0) && row.sum() == (n as i64);
        if !valid {
            return Err(CombinError::InvalidArgument("illegal composition"));
        }
    }
    if k == 1 {
        return Ok(Array1::zeros(m));
    }
    let k_bars = k - 1;
    let mut dividers = comps.slice(s![.., ..k_bars]).to_owned();
    for j in 1..k_bars {
        let prev = dividers.column(j - 1).to_owned();
        let mut col = dividers.column_mut(j);
        col += &prev;
    }
    dividers += &Array1::from_iter(0..k_bars as i64);
    let n_bars = n + k - 1;
    if is_lex {
        comb_rank_lex(dividers.view(), n_bars, None, true)
    } else {
        Ok(comb_rank_colex(dividers.view(), true))
    }
}

/// Batch-unranks `ranks` into an `(m, k)` 2D array of weak compositions of `n` into `k` non-negative parts.
pub fn comp_unrank(
    ranks: ArrayView1<'_, u64>,
    n: usize,
    k: usize,
    is_lex: bool,
) -> Result<Array2<i64>, CombinError> {
    if k == 0 {
        return Err(CombinError::InvalidArgument("k must be >= 1"));
    }
    let total = comp_count(n, k)?;
    if let Some(&r) = ranks.iter().find(|&&r| r >= total) {
        return Err(CombinError::RankOutOfBounds { rank: r, total });
    }
    if k == 1 {
        return Ok(Array2::from_elem((ranks.len(), 1), n as i64));
    }
    let (n_bars, k_bars) = (n + k - 1, k - 1);
    let divs = if is_lex {
        comb_unrank_lex(ranks, n_bars, k_bars)?
    } else {
        comb_unrank_colex(ranks, k_bars)
    };
    let mut out = Array2::<i64>::zeros((ranks.len(), k));
    out.column_mut(0).assign(&divs.column(0));
    if k > 2 {
        let diff = &divs.slice(s![.., 1..]) - &divs.slice(s![.., ..(k - 2)]) - 1;
        out.slice_mut(s![.., 1..(k - 1)]).assign(&diff);
    }
    let last = (n_bars as i64) - &divs.column(k - 2) - 1;
    out.column_mut(k - 1).assign(&last);
    Ok(out)
}

/// Generates all `C(n + k - 1, k - 1)` weak compositions of `n` into `k` parts.
pub fn comps(n: usize, k: usize, is_lex: bool) -> Result<Array2<i64>, CombinError> {
    let total = comp_count(n, k)?;
    comp_unrank(Array1::from_iter(0..total).view(), n, k, is_lex)
}

/// Computes the lexicographical successor of a weak composition of `n` into `k` parts.
///
/// Passing `rank == -1` initializes to `[0, ..., 0, n]` at rank `0`.
pub fn comp_lex_successor(
    a: &[i64],
    n: usize,
    k: usize,
    rank: i64,
) -> Result<(Array1<i64>, u64), CombinError> {
    if k == 0 {
        return Err(CombinError::InvalidArgument("k must be >= 1"));
    }
    let init = || {
        let mut v = Array1::zeros(k);
        v[k - 1] = n as i64;
        (v, 0u64)
    };
    if rank == -1 {
        return Ok(init());
    }
    if !comp_check(a, n, k) {
        return Err(CombinError::InvalidArgument("illegal composition"));
    }
    if k == 1 || a[0] == (n as i64) {
        return Ok(init());
    }
    // Find rightmost position j >= 1 with a[j] > 0; increment a[j - 1], move (a[j] - 1) to a[k - 1]
    let mut next = Array1::from_vec(a.to_vec());
    let j = (1..k).rev().find(|&j| next[j] > 0).unwrap_or(0);
    let rem = next[j] - 1;
    next[j] = 0;
    next[j - 1] += 1;
    next[k - 1] = rem;
    Ok((next, (rank as u64) + 1))
}
