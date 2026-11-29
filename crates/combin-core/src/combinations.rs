//! Enumeration, ranking, unranking, and validation of 0-based `k`-combinations.

use crate::error::CombinError;
use crate::special::{binom_checked, binom_u64, find_n};

/// Checks whether `c` is a valid strictly increasing 0-based `k`-combination from `{0, ..., n - 1}`.
pub fn comb_check(c: &[i64], n: usize) -> bool {
    let n_i64 = n as i64;
    for (i, &val) in c.iter().enumerate() {
        if val < 0 || val >= n_i64 {
            return false;
        }
        if i > 0 && val <= c[i - 1] {
            return false;
        }
    }
    true
}

/// Generates all `C(n, k)` combinations in lexicographical order into a flat `(C(n, k) * k)` buffer.
pub fn combs_into(n: usize, k: usize, out: &mut [i64]) -> Result<(), CombinError> {
    if k > n {
        return Ok(());
    }
    let total = binom_checked(n as i64, k as i64)? as usize;
    if out.len() != total * k {
        return Err(CombinError::InvalidArgument(
            "output slice length does not match C(n, k) * k",
        ));
    }
    if k == 0 || total == 0 {
        return Ok(());
    }
    let n_i64 = n as i64;
    match k {
        1 => {
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = i as i64;
            }
        }
        2 => {
            let mut idx = 0;
            for i in 0..(n_i64 - 1) {
                for j in (i + 1)..n_i64 {
                    out[idx] = i;
                    out[idx + 1] = j;
                    idx += 2;
                }
            }
        }
        3 => {
            let mut idx = 0;
            for i in 0..(n_i64 - 2) {
                for j in (i + 1)..(n_i64 - 1) {
                    for l in (j + 1)..n_i64 {
                        out[idx] = i;
                        out[idx + 1] = j;
                        out[idx + 2] = l;
                        idx += 3;
                    }
                }
            }
        }
        _ => {
            let mut curr: Vec<i64> = (0..k as i64).collect();
            let last_max = n_i64 - 1;
            for row in out.chunks_exact_mut(k) {
                row.copy_from_slice(&curr);
                if curr[k - 1] < last_max {
                    curr[k - 1] += 1;
                } else {
                    let mut i = k - 1;
                    while i > 0 && curr[i - 1] == (n - k + i - 1) as i64 {
                        i -= 1;
                    }
                    if i > 0 {
                        let base = curr[i - 1] + 1;
                        for (offset, slot) in curr[(i - 1)..k].iter_mut().enumerate() {
                            *slot = base + (offset as i64);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Generates all `C(n, k)` combinations in lexicographical order into a flat `(k * C(n, k))` column-major buffer.
pub fn combs_col_into(n: usize, k: usize, out: &mut [i64]) -> Result<(), CombinError> {
    if k > n {
        return Ok(());
    }
    let total = binom_checked(n as i64, k as i64)? as usize;
    if out.len() != total * k {
        return Err(CombinError::InvalidArgument(
            "output slice length does not match C(n, k) * k",
        ));
    }
    if k == 0 || total == 0 {
        return Ok(());
    }
    let n_i64 = n as i64;
    match k {
        1 => {
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = i as i64;
            }
        }
        2 => {
            let (col0, col1) = out.split_at_mut(total);
            let mut idx = 0;
            for i in 0..(n_i64 - 1) {
                for j in (i + 1)..n_i64 {
                    col0[idx] = i;
                    col1[idx] = j;
                    idx += 1;
                }
            }
        }
        3 => {
            let (col0, rest) = out.split_at_mut(total);
            let (col1, col2) = rest.split_at_mut(total);
            let mut idx = 0;
            for i in 0..(n_i64 - 2) {
                for j in (i + 1)..(n_i64 - 1) {
                    for l in (j + 1)..n_i64 {
                        col0[idx] = i;
                        col1[idx] = j;
                        col2[idx] = l;
                        idx += 1;
                    }
                }
            }
        }
        _ => {
            let mut curr: Vec<i64> = (0..k as i64).collect();
            let last_max = n_i64 - 1;
            for row_idx in 0..total {
                for (col_idx, &val) in curr.iter().enumerate() {
                    out[col_idx * total + row_idx] = val;
                }
                if curr[k - 1] < last_max {
                    curr[k - 1] += 1;
                } else {
                    let mut i = k - 1;
                    while i > 0 && curr[i - 1] == (n - k + i - 1) as i64 {
                        i -= 1;
                    }
                    if i > 0 {
                        let base = curr[i - 1] + 1;
                        for (offset, slot) in curr[(i - 1)..k].iter_mut().enumerate() {
                            *slot = base + (offset as i64);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Computes the colexicographical rank of a single `k`-combination.
#[inline]
pub fn comb_rank_colex_scalar(c: &[i64], is_sorted: bool) -> u64 {
    if is_sorted {
        let mut sum = 0u64;
        for (i, &ci) in c.iter().enumerate() {
            sum = sum.wrapping_add(binom_u64(ci, (i + 1) as i64));
        }
        sum
    } else {
        let mut buf: Vec<i64> = c.to_vec();
        buf.sort_unstable();
        let mut sum = 0u64;
        for (i, &ci) in buf.iter().enumerate() {
            sum = sum.wrapping_add(binom_u64(ci, (i + 1) as i64));
        }
        sum
    }
}

/// Computes colexicographical ranks for a batch of `m` combinations of width `k`.
pub fn comb_rank_colex_into(
    combs: &[i64],
    m: usize,
    k: usize,
    is_sorted: bool,
    out: &mut [u64],
) -> Result<(), CombinError> {
    if combs.len() != m * k || out.len() != m {
        return Err(CombinError::InvalidArgument(
            "input/output dimensions do not match (m, k)",
        ));
    }
    if k == 0 {
        out.fill(0);
        return Ok(());
    }
    let mut scratch = vec![0i64; k];
    for (row, dst) in combs.chunks_exact(k).zip(out.iter_mut()) {
        if is_sorted {
            *dst = comb_rank_colex_scalar(row, true);
        } else {
            scratch.copy_from_slice(row);
            scratch.sort_unstable();
            *dst = comb_rank_colex_scalar(&scratch, true);
        }
    }
    Ok(())
}

/// Computes the lexicographical rank of a single `k`-combination from `{0, ..., n - 1}`.
#[inline]
pub fn comb_rank_lex_scalar(c: &[i64], n: usize, total: u64, is_sorted: bool) -> u64 {
    let k = c.len();
    let n_i64 = n as i64;
    if is_sorted {
        let mut val = 0u64;
        for (i, &ci) in c.iter().enumerate() {
            val = val.wrapping_add(binom_u64((n_i64 - 1) - ci, (k - i) as i64));
        }
        (total - 1).wrapping_sub(val)
    } else {
        let mut buf: Vec<i64> = c.to_vec();
        buf.sort_unstable();
        let mut val = 0u64;
        for (i, &ci) in buf.iter().enumerate() {
            val = val.wrapping_add(binom_u64((n_i64 - 1) - ci, (k - i) as i64));
        }
        (total - 1).wrapping_sub(val)
    }
}

/// Computes lexicographical ranks for a batch of `m` combinations of width `k`.
pub fn comb_rank_lex_into(
    combs: &[i64],
    m: usize,
    n: usize,
    k: usize,
    total_opt: Option<u64>,
    is_sorted: bool,
    out: &mut [u64],
) -> Result<(), CombinError> {
    if combs.len() != m * k || out.len() != m {
        return Err(CombinError::InvalidArgument(
            "input/output dimensions do not match (m, k)",
        ));
    }
    if k == 0 {
        out.fill(0);
        return Ok(());
    }
    let total = match total_opt {
        Some(t) => t,
        None => binom_checked(n as i64, k as i64)?,
    };
    let mut scratch = vec![0i64; k];
    for (row, dst) in combs.chunks_exact(k).zip(out.iter_mut()) {
        if is_sorted {
            *dst = comb_rank_lex_scalar(row, n, total, true);
        } else {
            scratch.copy_from_slice(row);
            scratch.sort_unstable();
            *dst = comb_rank_lex_scalar(&scratch, n, total, true);
        }
    }
    Ok(())
}

/// Unranks a single colexicographical rank into a 0-based `k`-combination using `find_n`.
#[inline]
pub fn comb_unrank_colex_scalar(mut r: u64, k: usize, out: &mut [i64]) {
    for i in (1..=k).rev() {
        let mut m = (i as u64).max(find_n(r, i));
        while binom_u64(m as i64, i as i64) <= r {
            m += 1;
        }
        out[i - 1] = (m - 1) as i64;
        r -= binom_u64((m - 1) as i64, i as i64);
    }
}

/// Unranks a slice of colexicographical ranks into a flat `(ranks.len() * k)` buffer.
pub fn comb_unrank_colex_into(ranks: &[u64], k: usize, out: &mut [i64]) -> Result<(), CombinError> {
    if out.len() != ranks.len() * k {
        return Err(CombinError::InvalidArgument(
            "output slice length does not match ranks.len() * k",
        ));
    }
    if k == 0 {
        return Ok(());
    }
    for (&r, row) in ranks.iter().zip(out.chunks_exact_mut(k)) {
        comb_unrank_colex_scalar(r, k, row);
    }
    Ok(())
}

/// Unranks a single lexicographical rank into a 0-based `k`-combination via lex/colex duality.
#[inline]
pub fn comb_unrank_lex_scalar(r: u64, n: usize, k: usize, total: u64, out: &mut [i64]) {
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

/// Unranks a slice of lexicographical ranks into a flat `(ranks.len() * k)` buffer.
pub fn comb_unrank_lex_into(
    ranks: &[u64],
    n: usize,
    k: usize,
    out: &mut [i64],
) -> Result<(), CombinError> {
    if out.len() != ranks.len() * k {
        return Err(CombinError::InvalidArgument(
            "output slice length does not match ranks.len() * k",
        ));
    }
    if k == 0 {
        return Ok(());
    }
    let total = binom_checked(n as i64, k as i64)?;
    for (&r, row) in ranks.iter().zip(out.chunks_exact_mut(k)) {
        comb_unrank_lex_scalar(r, n, k, total, row);
    }
    Ok(())
}

/// Computes the lexicographical successor of a 0-based `k`-combination from `{0, ..., n - 1}`.
pub fn comb_lex_successor(
    c: &[i64],
    n: usize,
    k: usize,
    rank: i64,
) -> Result<(Vec<i64>, u64), CombinError> {
    if k > n {
        return Err(CombinError::InvalidArgument("k must be <= n"));
    }
    if rank == -1 {
        return Ok(((0..k as i64).collect(), 0));
    }
    if c.len() != k || !comb_check(c, n) {
        return Err(CombinError::InvalidArgument("illegal k-combination"));
    }
    let mut next = c.to_vec();
    let mut isave = 0usize;
    for i in (1..=k).rev() {
        if next[i - 1] != (n - k + i - 1) as i64 {
            isave = i;
            break;
        }
    }
    if isave == 0 {
        Ok(((0..k as i64).collect(), 0))
    } else {
        let base = next[isave - 1] + 1;
        for (offset, slot) in next[(isave - 1)..k].iter_mut().enumerate() {
            *slot = base + (offset as i64);
        }
        Ok((next, (rank as u64) + 1))
    }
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
pub fn comb_boundary_ranks_colex_scalar(r: u64, k: usize, out_faces: &mut [u64]) {
    if k <= 1 {
        return;
    }
    let mut idx_below = r;
    let mut idx_above = 0u64;
    for (step, i) in (1..=k).rev().enumerate() {
        let mut m = (i as u64).max(find_n(idx_below, i));
        while binom_u64(m as i64, i as i64) <= idx_below {
            m += 1;
        }
        let v = m - 1;
        let c = binom_u64(v as i64, i as i64);
        idx_below -= c;
        // Deleting vertex v (which is c_{i - 1}, the (i - 1)-th vertex in ascending order)
        let _ = step;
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
    out_faces: &mut [u64],
) {
    if k <= 1 {
        return;
    }
    let mut vertices = vec![0i64; k];
    comb_unrank_lex_scalar(r, n, k, total, &mut vertices);
    let face_total = binom_u64(n as i64, (k - 1) as i64);
    let n_i64 = n as i64;

    // Prefix sum of C(n - 1 - c_j, k - 1 - j) and suffix sum of C(n - 1 - c_j, k - j)
    let mut suffix = vec![0u64; k + 1];
    for j in (0..k).rev() {
        suffix[j] = suffix[j + 1] + binom_u64((n_i64 - 1) - vertices[j], (k - j) as i64);
    }
    let mut prefix = 0u64;
    for i in 0..k {
        let dual_val = prefix + suffix[i + 1];
        out_faces[i] = (face_total - 1).wrapping_sub(dual_val);
        if i + 1 < k {
            prefix += binom_u64((n_i64 - 1) - vertices[i], (k - 1 - i) as i64);
        }
    }
}

/// Batch-computes the `(ranks.len() * k)` matrix of codimension-1 boundary face ranks
/// for a slice of `k`-combination ranks in either colexicographical or lexicographical order.
pub fn comb_boundary_ranks_into(
    ranks: &[u64],
    n: usize,
    k: usize,
    is_lex: bool,
    out: &mut [u64],
) -> Result<(), CombinError> {
    if k < 2 {
        return Err(CombinError::InvalidArgument(
            "simplicial boundary requires combination size k >= 2",
        ));
    }
    if out.len() != ranks.len() * k {
        return Err(CombinError::InvalidArgument(
            "out length must equal ranks.len() * k",
        ));
    }
    if is_lex {
        let total = binom_checked(n as i64, k as i64)?;
        for (&r, row) in ranks.iter().zip(out.chunks_exact_mut(k)) {
            if r >= total {
                return Err(CombinError::RankOutOfBounds { rank: r, total });
            }
            comb_boundary_ranks_lex_scalar(r, n, k, total, row);
        }
    } else {
        for (&r, row) in ranks.iter().zip(out.chunks_exact_mut(k)) {
            comb_boundary_ranks_colex_scalar(r, k, row);
        }
    }
    Ok(())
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
    for (i, &val) in m.iter().enumerate() {
        if val < 0 || val >= n_i64 {
            return false;
        }
        if i > 0 && val < m[i - 1] {
            return false;
        }
    }
    true
}

/// Batch-ranks `m_count` multisets of width `k` in colexicographical or lexicographical order
/// via the shift bijection `c_i = m_i + i`.
pub fn multiset_rank_into(
    multisets: &[i64],
    m_count: usize,
    n: usize,
    k: usize,
    is_lex: bool,
    is_sorted: bool,
    out: &mut [u64],
) -> Result<(), CombinError> {
    if multisets.len() != m_count * k || out.len() != m_count {
        return Err(CombinError::InvalidArgument(
            "input/output dimensions do not match (m_count, k)",
        ));
    }
    if k == 0 {
        out.fill(0);
        return Ok(());
    }
    let n_shifted = n + k - 1;
    let total = if is_lex {
        binom_checked(n_shifted as i64, k as i64)?
    } else {
        0
    };
    let mut scratch = vec![0i64; k];
    for (row, dst) in multisets.chunks_exact(k).zip(out.iter_mut()) {
        scratch.copy_from_slice(row);
        if !is_sorted {
            scratch.sort_unstable();
        }
        for (i, item) in scratch.iter_mut().enumerate() {
            *item += i as i64;
        }
        *dst = if is_lex {
            comb_rank_lex_scalar(&scratch, n_shifted, total, true)
        } else {
            comb_rank_colex_scalar(&scratch, true)
        };
    }
    Ok(())
}

/// Batch-unranks `ranks` into `k`-multisets in colexicographical or lexicographical order
/// via the inverse shift bijection `m_i = c_i - i`.
pub fn multiset_unrank_into(
    ranks: &[u64],
    n: usize,
    k: usize,
    is_lex: bool,
    out: &mut [i64],
) -> Result<(), CombinError> {
    if out.len() != ranks.len() * k {
        return Err(CombinError::InvalidArgument(
            "out length must equal ranks.len() * k",
        ));
    }
    if k == 0 {
        return Ok(());
    }
    let n_shifted = n + k - 1;
    if is_lex {
        comb_unrank_lex_into(ranks, n_shifted, k, out)?;
    } else {
        comb_unrank_colex_into(ranks, k, out)?;
    }
    for row in out.chunks_exact_mut(k) {
        for (i, item) in row.iter_mut().enumerate() {
            *item -= i as i64;
        }
    }
    Ok(())
}

/// Computes the lexicographical successor of a 0-based `k`-multiset from `{0, ..., n - 1}`.
pub fn multiset_lex_successor(
    m: &[i64],
    n: usize,
    k: usize,
    rank: i64,
) -> Result<(Vec<i64>, u64), CombinError> {
    if n == 0 {
        return Err(CombinError::InvalidArgument("n must be >= 1"));
    }
    if rank == -1 {
        return Ok((vec![0i64; k], 0));
    }
    if m.len() != k || !multiset_check(m, n) {
        return Err(CombinError::InvalidArgument("illegal k-multiset"));
    }
    let mut next = m.to_vec();
    let max_val = (n - 1) as i64;
    let mut isave = None;
    for i in (0..k).rev() {
        if next[i] < max_val {
            isave = Some(i);
            break;
        }
    }
    match isave {
        None => Ok((vec![0i64; k], 0)),
        Some(idx) => {
            let new_val = next[idx] + 1;
            next[idx..k].fill(new_val);
            Ok((next, (rank as u64) + 1))
        }
    }
}
