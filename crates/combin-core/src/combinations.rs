//! Enumeration, ranking, unranking, and validation of 0-based `k`-combinations.

use ndarray::{s, Array1, Array2, ArrayView1, ArrayView2, ArrayViewMut1, Axis, ShapeBuilder};

use crate::error::CombinError;
use crate::special::{binom_checked, binom_u64, find_n};
use crate::{unrank_rows, unrank_rows_try};

/// Checks whether `c` is a valid strictly increasing 0-based `k`-combination from `{0, ..., n - 1}`.
pub fn comb_check(c: &[i64], n: usize) -> bool {
    let n_i64 = n as i64;
    c.iter().all(|&v| v >= 0 && v < n_i64) && c.windows(2).all(|w| w[0] < w[1])
}

/// Generates all `C(n, k)` combinations in lexicographical order as a 2D array.
///
/// When `col_major` is `false`, returns a row-major `(C(n, k), k)` array; when `col_major` is
/// `true`, populates a Fortran-ordered `(C(n, k), k)` buffer and returns its zero-copy transposed
/// `(k, C(n, k))` C-contiguous view so Python `.T` yields an F-contiguous `(C(n, k), k)` array.
pub fn combs(n: usize, k: usize, col_major: bool) -> Result<Array2<i64>, CombinError> {
    if k > n {
        return Ok(Array2::zeros((0, 0)));
    }
    let total = usize::try_from(binom_checked(n as i64, k as i64)?)
        .map_err(|_| CombinError::Overflow("combination count exceeds addressable memory"))?;
    let mut out = if col_major {
        Array2::zeros((total, k).f())
    } else {
        Array2::zeros((total, k))
    };
    if k == 0 || total == 0 {
        return Ok(if col_major { out.reversed_axes() } else { out });
    }
    let n_i64 = n as i64;
    match k {
        1 => out.column_mut(0).assign(&Array1::from_iter(0..n_i64)),
        2 => {
            let mut idx = 0;
            for i in 0..(n_i64 - 1) {
                for j in (i + 1)..n_i64 {
                    out[[idx, 0]] = i;
                    out[[idx, 1]] = j;
                    idx += 1;
                }
            }
        }
        3 => {
            let mut idx = 0;
            for i in 0..(n_i64 - 2) {
                for j in (i + 1)..(n_i64 - 1) {
                    for l in (j + 1)..n_i64 {
                        out[[idx, 0]] = i;
                        out[[idx, 1]] = j;
                        out[[idx, 2]] = l;
                        idx += 1;
                    }
                }
            }
        }
        _ => {
            let mut curr = Array1::from_iter(0..k as i64);
            let last_max = n_i64 - 1;
            for mut row in out.rows_mut() {
                row.assign(&curr);
                if curr[k - 1] < last_max {
                    curr[k - 1] += 1;
                } else if let Some(i) = (1..k)
                    .rev()
                    .find(|&i| curr[i - 1] != (n - k + i - 1) as i64)
                {
                    let base = curr[i - 1] + 1;
                    curr.slice_mut(s![(i - 1)..k])
                        .assign(&Array1::from_iter(base..base + (k - i + 1) as i64));
                }
            }
        }
    }
    Ok(if col_major { out.reversed_axes() } else { out })
}

/// Generates all `C(n, k)` combinations in `"lex"`, `"colex"`, or `"gray"` order.
pub fn combs_ordered(
    n: usize,
    k: usize,
    order: &str,
    col_major: bool,
) -> Result<Array2<i64>, CombinError> {
    if order == "lex" {
        return combs(n, k, col_major);
    }
    if order != "colex" && order != "gray" {
        return Err(CombinError::InvalidArgument(
            "unknown combination order (expected 'lex', 'colex', or 'gray')",
        ));
    }
    if k > n {
        return Ok(Array2::zeros((0, 0)));
    }
    let total_u64 = binom_checked(n as i64, k as i64)?;
    let _ = usize::try_from(total_u64)
        .map_err(|_| CombinError::Overflow("combination count exceeds addressable memory"))?;
    let ranks = Array1::from_iter(0..total_u64);
    let out = if order == "colex" {
        comb_unrank_colex(ranks.view(), k)
    } else {
        comb_unrank_gray(ranks.view(), k)
    };
    if col_major {
        let mut f_buf = Array2::<i64>::zeros((out.nrows(), out.ncols()).f());
        f_buf.assign(&out);
        Ok(f_buf.reversed_axes())
    } else {
        Ok(out)
    }
}

/// Computes the colexicographical rank of a single `k`-combination.
#[inline]
pub fn comb_rank_colex_scalar(c: &[i64], is_sorted: bool) -> u64 {
    if !is_sorted {
        let mut buf = c.to_vec();
        buf.sort_unstable();
        return comb_rank_colex_scalar(&buf, true);
    }
    c.iter().enumerate().fold(0u64, |acc, (i, &ci)| {
        acc.wrapping_add(binom_u64(ci, (i + 1) as i64))
    })
}

/// Computes the revolving-door Gray code rank of a single `k`-combination.
///
/// Adjacent combinations in revolving-door order differ by swapping exactly one element.
#[inline]
pub fn comb_rank_gray_scalar(c: &[i64], is_sorted: bool) -> u64 {
    if !is_sorted {
        let mut buf = c.to_vec();
        buf.sort_unstable();
        return comb_rank_gray_scalar(&buf, true);
    }
    c.iter().enumerate().fold(0u64, |acc, (i, &ci)| {
        binom_u64(ci + 1, (i + 1) as i64)
            .wrapping_sub(1)
            .wrapping_sub(acc)
    })
}

fn rank_combs_batch(
    combs: ArrayView2<'_, i64>,
    is_sorted: bool,
    f: impl Fn(&[i64]) -> u64,
) -> Array1<u64> {
    let k = combs.ncols();
    if k == 0 {
        return Array1::zeros(combs.nrows());
    }
    let mut scratch = vec![0i64; k];
    Array1::from_iter(combs.rows().into_iter().map(|row| {
        if is_sorted {
            if let Some(s) = row.as_slice() {
                return f(s);
            }
        }
        for (dst, &v) in scratch.iter_mut().zip(row.iter()) {
            *dst = v;
        }
        if !is_sorted {
            scratch.sort_unstable();
        }
        f(&scratch)
    }))
}

/// Computes colexicographical ranks for a 2D `(m, k)` batch of combinations.
pub fn comb_rank_colex(combs: ArrayView2<'_, i64>, is_sorted: bool) -> Array1<u64> {
    rank_combs_batch(combs, is_sorted, |s| comb_rank_colex_scalar(s, true))
}

/// Computes revolving-door Gray code ranks for a 2D `(m, k)` batch of combinations.
pub fn comb_rank_gray(combs: ArrayView2<'_, i64>, is_sorted: bool) -> Array1<u64> {
    rank_combs_batch(combs, is_sorted, |s| comb_rank_gray_scalar(s, true))
}

/// Computes the lexicographical rank of a single `k`-combination from `{0, ..., n - 1}`.
#[inline]
pub fn comb_rank_lex_scalar(c: &[i64], n: usize, total: u64, is_sorted: bool) -> u64 {
    if !is_sorted {
        let mut buf = c.to_vec();
        buf.sort_unstable();
        return comb_rank_lex_scalar(&buf, n, total, true);
    }
    let (k, n1) = (c.len(), n as i64 - 1);
    let val = c.iter().enumerate().fold(0u64, |acc, (i, &ci)| {
        acc.wrapping_add(binom_u64(n1 - ci, (k - i) as i64))
    });
    (total - 1).wrapping_sub(val)
}

/// Computes lexicographical ranks for a 2D `(m, k)` batch of combinations.
pub fn comb_rank_lex(
    combs: ArrayView2<'_, i64>,
    n: usize,
    total_opt: Option<u64>,
    is_sorted: bool,
) -> Result<Array1<u64>, CombinError> {
    let k = combs.ncols();
    if k == 0 {
        return Ok(Array1::zeros(combs.nrows()));
    }
    let total = match total_opt {
        Some(t) => t,
        None => binom_checked(n as i64, k as i64)?,
    };
    Ok(rank_combs_batch(combs, is_sorted, |s| {
        comb_rank_lex_scalar(s, n, total, true)
    }))
}

/// Unranks a single colexicographical rank into a 0-based `k`-combination using `find_n`.
#[inline]
pub fn comb_unrank_colex_scalar(mut r: u64, k: usize, mut out: ArrayViewMut1<'_, i64>) {
    for i in (1..=k).rev() {
        let mut m = (i as u64).max(find_n(r, i));
        while binom_u64(m as i64, i as i64) <= r {
            m += 1;
        }
        out[i - 1] = (m - 1) as i64;
        r -= binom_u64((m - 1) as i64, i as i64);
    }
}

/// Unranks a 1D view of colexicographical ranks into an `(m, k)` 2D array.
pub fn comb_unrank_colex(ranks: ArrayView1<'_, u64>, k: usize) -> Array2<i64> {
    unrank_rows(ranks, k, |r, row| comb_unrank_colex_scalar(r, k, row))
}

/// Unranks a single revolving-door Gray code rank into a 0-based `k`-combination using `find_n`.
#[inline]
pub fn comb_unrank_gray_scalar(mut r: u64, k: usize, mut out: ArrayViewMut1<'_, i64>) {
    for i in (1..=k).rev() {
        let mut m = (i as u64).max(find_n(r, i));
        while binom_u64(m as i64, i as i64) <= r {
            m += 1;
        }
        let x = (m - 1) as i64;
        out[i - 1] = x;
        r = binom_u64(x + 1, i as i64) - 1 - r;
    }
}

/// Unranks a 1D view of revolving-door Gray code ranks into an `(m, k)` 2D array.
pub fn comb_unrank_gray(ranks: ArrayView1<'_, u64>, k: usize) -> Array2<i64> {
    unrank_rows(ranks, k, |r, row| comb_unrank_gray_scalar(r, k, row))
}

/// Unranks a single lexicographical rank into a 0-based `k`-combination via lex/colex duality.
#[inline]
pub fn comb_unrank_lex_scalar(
    r: u64,
    n: usize,
    k: usize,
    total: u64,
    mut out: ArrayViewMut1<'_, i64>,
) {
    let mut q = (total - 1).wrapping_sub(r);
    let n_minus_1 = (n as i64) - 1;
    for i in (1..=k).rev() {
        let mut m = (i as u64).max(find_n(q, i));
        while binom_u64(m as i64, i as i64) <= q {
            m += 1;
        }
        out[k - i] = n_minus_1 - ((m - 1) as i64);
        q -= binom_u64((m - 1) as i64, i as i64);
    }
}

/// Unranks a 1D view of lexicographical ranks into an `(m, k)` 2D array.
pub fn comb_unrank_lex(
    ranks: ArrayView1<'_, u64>,
    n: usize,
    k: usize,
) -> Result<Array2<i64>, CombinError> {
    if k == 0 {
        return Ok(Array2::zeros((ranks.len(), 0)));
    }
    let total = binom_checked(n as i64, k as i64)?;
    Ok(unrank_rows(ranks, k, |r, row| {
        comb_unrank_lex_scalar(r, n, k, total, row)
    }))
}

/// Computes the lexicographical successor of a 0-based `k`-combination from `{0, ..., n - 1}`.
pub fn comb_lex_successor(
    c: &[i64],
    n: usize,
    k: usize,
    rank: i64,
) -> Result<(Array1<i64>, u64), CombinError> {
    if k > n {
        return Err(CombinError::InvalidArgument("k must be <= n"));
    }
    if rank == -1 {
        return Ok((Array1::from_iter(0..k as i64), 0));
    }
    if c.len() != k || !comb_check(c, n) {
        return Err(CombinError::InvalidArgument("illegal k-combination"));
    }
    let mut next = Array1::from_vec(c.to_vec());
    if let Some(i) = (1..=k)
        .rev()
        .find(|&i| next[i - 1] != (n - k + i - 1) as i64)
    {
        let base = next[i - 1] + 1;
        next.slice_mut(s![(i - 1)..k])
            .assign(&Array1::from_iter(base..base + (k - i + 1) as i64));
        Ok((next, (rank as u64) + 1))
    } else {
        Ok((Array1::from_iter(0..k as i64), 0))
    }
}

/// Computes the revolving-door Gray code successor of a 0-based `k`-combination from `{0, ..., n - 1}`.
pub fn comb_gray_successor(
    c: &[i64],
    n: usize,
    k: usize,
    rank: i64,
) -> Result<(Array1<i64>, u64), CombinError> {
    if k > n {
        return Err(CombinError::InvalidArgument("k must be <= n"));
    }
    if rank == -1 {
        return Ok((Array1::from_iter(0..k as i64), 0));
    }
    if c.len() != k || !comb_check(c, n) {
        return Err(CombinError::InvalidArgument("illegal k-combination"));
    }
    let total = binom_checked(n as i64, k as i64)?;
    let curr_r = if rank > 0 {
        rank as u64
    } else {
        comb_rank_gray_scalar(c, true)
    };
    let next_r = if curr_r + 1 >= total { 0 } else { curr_r + 1 };
    let mut next = Array1::zeros(k);
    comb_unrank_gray_scalar(next_r, k, next.view_mut());
    Ok((next, next_r))
}

// ============================================================================
// Simplicial Boundary Operator (TDA): k-combination rank -> k face ranks of size (k - 1)
// ============================================================================

/// Computes the `k` codimension-1 boundary face ranks (in colexicographical order) of a single
/// `(k - 1)`-simplex given by its colexicographical rank `r`.
///
/// For a simplex with vertices `c_0 < c_1 < ... < c_{k - 1}` and colex rank
/// `r = sum_{j=0}^{k-1} C(c_j, j + 1)`, deleting vertex `c_{k - 1 - i}` produces the face rank
/// in `O(k)` time in a single unranking pass without re-ranking individual faces.
#[inline]
pub fn comb_boundary_ranks_colex_scalar(r: u64, k: usize, mut out_faces: ArrayViewMut1<'_, u64>) {
    if k <= 1 {
        return;
    }
    let (mut idx_below, mut idx_above) = (r, 0u64);
    for i in (1..=k).rev() {
        let mut m = (i as u64).max(find_n(idx_below, i));
        while binom_u64(m as i64, i as i64) <= idx_below {
            m += 1;
        }
        let v = m - 1;
        idx_below -= binom_u64(v as i64, i as i64);
        // Deleting vertex v (which is c_{i - 1}, the (i - 1)-th vertex in ascending order)
        out_faces[i - 1] = idx_above + idx_below;
        if i >= 2 {
            idx_above += binom_u64(v as i64, (i - 1) as i64);
        }
    }
}

/// Computes the `k` codimension-1 boundary face ranks (in lexicographical order) of a single
/// `(k - 1)`-simplex given by its lexicographical rank `r` on an `n`-vertex set.
#[inline]
pub fn comb_boundary_ranks_lex_scalar(
    r: u64,
    n: usize,
    k: usize,
    total: u64,
    mut out_faces: ArrayViewMut1<'_, u64>,
) {
    if k <= 1 {
        return;
    }
    let mut vertices = Array1::<i64>::zeros(k);
    comb_unrank_lex_scalar(r, n, k, total, vertices.view_mut());
    let face_total = binom_u64(n as i64, (k - 1) as i64);
    let n_i64 = n as i64;

    // Prefix sum of C(n - 1 - c_j, k - 1 - j) and suffix sum of C(n - 1 - c_j, k - j)
    let mut suffix = vec![0u64; k + 1];
    for j in (0..k).rev() {
        suffix[j] = suffix[j + 1] + binom_u64((n_i64 - 1) - vertices[j], (k - j) as i64);
    }
    let mut prefix = 0u64;
    for i in 0..k {
        out_faces[i] = (face_total - 1).wrapping_sub(prefix + suffix[i + 1]);
        if i + 1 < k {
            prefix += binom_u64((n_i64 - 1) - vertices[i], (k - 1 - i) as i64);
        }
    }
}

/// Batch-computes the `(ranks.len(), k)` matrix of codimension-1 boundary face ranks
/// for a 1D view of `k`-combination ranks in either colexicographical or lexicographical order.
pub fn comb_boundary_ranks(
    ranks: ArrayView1<'_, u64>,
    n: usize,
    k: usize,
    is_lex: bool,
) -> Result<Array2<u64>, CombinError> {
    if k < 2 {
        return Err(CombinError::InvalidArgument(
            "simplicial boundary requires combination size k >= 2",
        ));
    }
    if is_lex {
        let total = binom_checked(n as i64, k as i64)?;
        unrank_rows_try(ranks, k, |r, row| {
            if r >= total {
                return Err(CombinError::RankOutOfBounds { rank: r, total });
            }
            comb_boundary_ranks_lex_scalar(r, n, k, total, row);
            Ok(())
        })
    } else {
        Ok(unrank_rows(ranks, k, |r, row| {
            comb_boundary_ranks_colex_scalar(r, k, row)
        }))
    }
}

// ============================================================================
// Combinations with Replacement (Multisets): bijection m_i <-> c_i = m_i + i
// ============================================================================

/// Returns the number of `k`-combinations with replacement (multisets) from an `n`-element set:
/// `((n, k)) = C(n + k - 1, k)`.
pub fn multiset_count(n: usize, k: usize) -> Result<u64, CombinError> {
    if k == 0 {
        return Ok(1);
    }
    if n == 0 {
        return Ok(0);
    }
    binom_checked((n + k - 1) as i64, k as i64)
}

/// Checks whether `m` is a valid non-decreasing 0-based `k`-multiset from `{0, ..., n - 1}`
/// (`0 <= m_0 <= m_1 <= ... <= m_{k - 1} < n`).
pub fn multiset_check(m: &[i64], n: usize) -> bool {
    let n_i64 = n as i64;
    m.iter().all(|&v| v >= 0 && v < n_i64) && m.windows(2).all(|w| w[0] <= w[1])
}

/// Batch-ranks a 2D `(m, k)` array of multisets in colexicographical or lexicographical order
/// via the shift bijection `c_i = m_i + i`.
pub fn multiset_rank(
    multisets: ArrayView2<'_, i64>,
    n: usize,
    is_lex: bool,
    is_sorted: bool,
) -> Result<Array1<u64>, CombinError> {
    let k = multisets.ncols();
    if k == 0 {
        return Ok(Array1::zeros(multisets.nrows()));
    }
    let mut shifted = multisets.to_owned();
    if !is_sorted {
        for mut row in shifted.axis_iter_mut(Axis(0)) {
            if let Some(s) = row.as_slice_mut() {
                s.sort_unstable();
            }
        }
    }
    shifted += &Array1::from_iter(0..k as i64);
    let n_shifted = n + k - 1;
    if is_lex {
        comb_rank_lex(shifted.view(), n_shifted, None, true)
    } else {
        Ok(comb_rank_colex(shifted.view(), true))
    }
}

/// Batch-unranks `ranks` into an `(m, k)` 2D array of `k`-multisets in colexicographical or
/// lexicographical order via the inverse shift bijection `m_i = c_i - i`.
pub fn multiset_unrank(
    ranks: ArrayView1<'_, u64>,
    n: usize,
    k: usize,
    is_lex: bool,
) -> Result<Array2<i64>, CombinError> {
    if k == 0 {
        return Ok(Array2::zeros((ranks.len(), 0)));
    }
    let mut out = if is_lex {
        comb_unrank_lex(ranks, n + k - 1, k)?
    } else {
        comb_unrank_colex(ranks, k)
    };
    out -= &Array1::from_iter(0..k as i64);
    Ok(out)
}

/// Generates all `C(n + k - 1, k)` `k`-multisets from `{0, ..., n - 1}` in `"lex"` or `"colex"` order.
pub fn multisets(n: usize, k: usize, is_lex: bool) -> Result<Array2<i64>, CombinError> {
    let total = multiset_count(n, k)?;
    let _ = usize::try_from(total)
        .map_err(|_| CombinError::Overflow("multiset count exceeds addressable memory"))?;
    let ranks = Array1::from_iter(0..total);
    multiset_unrank(ranks.view(), n, k, is_lex)
}

/// Computes the lexicographical successor of a 0-based `k`-multiset from `{0, ..., n - 1}`.
pub fn multiset_lex_successor(
    m: &[i64],
    n: usize,
    k: usize,
    rank: i64,
) -> Result<(Array1<i64>, u64), CombinError> {
    if n == 0 {
        return Err(CombinError::InvalidArgument("n must be >= 1"));
    }
    if rank == -1 {
        return Ok((Array1::zeros(k), 0));
    }
    if m.len() != k || !multiset_check(m, n) {
        return Err(CombinError::InvalidArgument("illegal k-multiset"));
    }
    let mut next = Array1::from_vec(m.to_vec());
    let max_val = (n - 1) as i64;
    if let Some(idx) = (0..k).rev().find(|&i| next[i] < max_val) {
        let new_val = next[idx] + 1;
        next.slice_mut(s![idx..k]).fill(new_val);
        Ok((next, (rank as u64) + 1))
    } else {
        Ok((Array1::zeros(k), 0))
    }
}
