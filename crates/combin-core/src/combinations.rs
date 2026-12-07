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
    if is_sorted {
        if let Some(slice) = combs.as_slice() {
            match combs.ncols() {
                0 => return Array1::zeros(combs.nrows()),
                1 => return Array1::from_iter(slice.iter().map(|&c0| binom_u64(c0, 1))),
                2 => {
                    return Array1::from_iter(
                        slice
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|&[c0, c1]| binom_u64(c1, 2).wrapping_add(binom_u64(c0, 1))),
                    );
                }
                3 => {
                    return Array1::from_iter(slice.as_chunks::<3>().0.iter().map(
                        |&[c0, c1, c2]| {
                            binom_u64(c2, 3)
                                .wrapping_add(binom_u64(c1, 2))
                                .wrapping_add(binom_u64(c0, 1))
                        },
                    ));
                }
                4 => {
                    return Array1::from_iter(slice.as_chunks::<4>().0.iter().map(
                        |&[c0, c1, c2, c3]| {
                            binom_u64(c3, 4)
                                .wrapping_add(binom_u64(c2, 3))
                                .wrapping_add(binom_u64(c1, 2))
                                .wrapping_add(binom_u64(c0, 1))
                        },
                    ));
                }
                _ => {}
            }
        }
    }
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
    if is_sorted {
        if let Some(slice) = combs.as_slice() {
            let (n1, total_m1) = (n as i64 - 1, total - 1);
            match k {
                1 => {
                    return Ok(Array1::from_iter(
                        slice
                            .iter()
                            .map(|&c0| total_m1.wrapping_sub(binom_u64(n1 - c0, 1))),
                    ));
                }
                2 => {
                    return Ok(Array1::from_iter(slice.as_chunks::<2>().0.iter().map(
                        |&[c0, c1]| {
                            let val = binom_u64(n1 - c0, 2).wrapping_add(binom_u64(n1 - c1, 1));
                            total_m1.wrapping_sub(val)
                        },
                    )));
                }
                3 => {
                    return Ok(Array1::from_iter(slice.as_chunks::<3>().0.iter().map(
                        |&[c0, c1, c2]| {
                            let val = binom_u64(n1 - c0, 3)
                                .wrapping_add(binom_u64(n1 - c1, 2))
                                .wrapping_add(binom_u64(n1 - c2, 1));
                            total_m1.wrapping_sub(val)
                        },
                    )));
                }
                _ => {}
            }
        }
    }
    Ok(rank_combs_batch(combs, is_sorted, |s| {
        comb_rank_lex_scalar(s, n, total, true)
    }))
}

/// Returns `(v, C(v, 3), C(v, 2))` for the largest `v >= 2` satisfying `C(v, 3) <= r`.
#[inline(always)]
fn max_vertex_binom3(r: u64) -> (u64, u64, u64) {
    if r == 0 {
        return (2, 0, 1);
    }
    let mut v = (((6.0 * (r as f64)).cbrt() as u64) + 1).max(2);
    let mut c2 = binom_u64(v as i64, 2);
    let mut c3 = binom_u64(v as i64, 3);
    while c3 > r {
        v -= 1;
        c2 -= v;
        c3 -= c2;
    }
    while let Some(next_c3) = c3.checked_add(c2) {
        if next_c3 <= r {
            c3 = next_c3;
            c2 += v;
            v += 1;
        } else {
            break;
        }
    }
    (v, c3, c2)
}

/// Returns `(v, C(v, i))` for the largest `v >= i - 1` satisfying `C(v, i) <= r`.
#[inline(always)]
fn max_vertex_binom(r: u64, i: usize) -> (u64, u64) {
    match i {
        1 => (r, r),
        2 => {
            if r == 0 {
                return (1, 0);
            }
            let mut v = (((1.0 + (1.0 + 8.0 * (r as f64)).sqrt()) * 0.5) as u64).max(1);
            let mut c = binom_u64(v as i64, 2);
            while c > r {
                v -= 1;
                c -= v;
            }
            while let Some(next_c) = c.checked_add(v) {
                if next_c <= r {
                    c = next_c;
                    v += 1;
                } else {
                    break;
                }
            }
            (v, c)
        }
        3 => {
            let (v, c3, _) = max_vertex_binom3(r);
            (v, c3)
        }
        _ => {
            let mut m = (i as u64).max(find_n(r, i));
            let mut prev_c = binom_u64((m - 1) as i64, i as i64);
            loop {
                let next_c = binom_u64(m as i64, i as i64);
                if next_c > r || next_c == 0 {
                    return (m - 1, prev_c);
                }
                prev_c = next_c;
                m += 1;
            }
        }
    }
}

#[inline(always)]
fn comb_unrank_colex_slice(mut r: u64, k: usize, out: &mut [i64]) {
    if k == 0 {
        return;
    }
    for i in (2..=k).rev() {
        let (v, c_i) = max_vertex_binom(r, i);
        out[i - 1] = v as i64;
        r -= c_i;
    }
    out[0] = r as i64;
}

/// Unranks a single colexicographical rank into a 0-based `k`-combination using `find_n`.
#[inline]
pub fn comb_unrank_colex_scalar(mut r: u64, k: usize, mut out: ArrayViewMut1<'_, i64>) {
    if let Some(s) = out.as_slice_mut() {
        comb_unrank_colex_slice(r, k, s);
        return;
    }
    if k == 0 {
        return;
    }
    for i in (2..=k).rev() {
        let (v, c_i) = max_vertex_binom(r, i);
        out[i - 1] = v as i64;
        r -= c_i;
    }
    out[0] = r as i64;
}

/// Unranks a 1D view of colexicographical ranks into an `(m, k)` 2D array.
pub fn comb_unrank_colex(ranks: ArrayView1<'_, u64>, k: usize) -> Array2<i64> {
    if k == 0 {
        return Array2::zeros((ranks.len(), 0));
    }
    let mut out = Array2::<i64>::zeros((ranks.len(), k));
    if let Some(buf) = out.as_slice_mut() {
        for (&r, row) in ranks.iter().zip(buf.chunks_exact_mut(k)) {
            comb_unrank_colex_slice(r, k, row);
        }
        return out;
    }
    unrank_rows(ranks, k, |r, row| comb_unrank_colex_scalar(r, k, row))
}

/// Unranks a single revolving-door Gray code rank into a 0-based `k`-combination using `find_n`.
#[inline]
pub fn comb_unrank_gray_scalar(mut r: u64, k: usize, mut out: ArrayViewMut1<'_, i64>) {
    for i in (1..=k).rev() {
        let (v, _) = max_vertex_binom(r, i);
        let x = v as i64;
        out[i - 1] = x;
        r = binom_u64(x + 1, i as i64) - 1 - r;
    }
}

/// Unranks a 1D view of revolving-door Gray code ranks into an `(m, k)` 2D array.
pub fn comb_unrank_gray(ranks: ArrayView1<'_, u64>, k: usize) -> Array2<i64> {
    unrank_rows(ranks, k, |r, row| comb_unrank_gray_scalar(r, k, row))
}

#[inline(always)]
fn comb_unrank_lex_slice(r: u64, n_minus_1: i64, k: usize, total_m1: u64, out: &mut [i64]) {
    if k == 0 {
        return;
    }
    let mut q = total_m1.wrapping_sub(r);
    for i in (2..=k).rev() {
        let (v, c_i) = max_vertex_binom(q, i);
        out[k - i] = n_minus_1 - (v as i64);
        q -= c_i;
    }
    out[k - 1] = n_minus_1 - (q as i64);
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
    let n_minus_1 = (n as i64) - 1;
    let total_m1 = total - 1;
    if let Some(s) = out.as_slice_mut() {
        comb_unrank_lex_slice(r, n_minus_1, k, total_m1, s);
        return;
    }
    if k == 0 {
        return;
    }
    let mut q = total_m1.wrapping_sub(r);
    for i in (2..=k).rev() {
        let (v, c_i) = max_vertex_binom(q, i);
        out[k - i] = n_minus_1 - (v as i64);
        q -= c_i;
    }
    out[k - 1] = n_minus_1 - (q as i64);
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
    let (n_minus_1, total_m1) = ((n as i64) - 1, total - 1);
    let mut out = Array2::<i64>::zeros((ranks.len(), k));
    if let Some(buf) = out.as_slice_mut() {
        for (&r, row) in ranks.iter().zip(buf.chunks_exact_mut(k)) {
            comb_unrank_lex_slice(r, n_minus_1, k, total_m1, row);
        }
        return Ok(out);
    }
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

#[inline(always)]
fn comb_boundary_ranks_colex_slice(r: u64, k: usize, out_faces: &mut [u64]) {
    match k {
        0 | 1 => {}
        2 => {
            let (v1, c2) = max_vertex_binom(r, 2);
            out_faces[0] = v1;
            out_faces[1] = r - c2;
        }
        3 => {
            let (_, c3, c2_v2) = max_vertex_binom3(r);
            let rem = r - c3;
            let (v1, c2_v1) = max_vertex_binom(rem, 2);
            let v0 = rem - c2_v1;
            out_faces[0] = c2_v2 + v1;
            out_faces[1] = c2_v2 + v0;
            out_faces[2] = rem;
        }
        _ => {
            let (mut idx_below, mut idx_above) = (r, 0u64);
            for i in (2..=k).rev() {
                let (v, c_i) = max_vertex_binom(idx_below, i);
                idx_below -= c_i;
                out_faces[i - 1] = idx_above + idx_below;
                idx_above += binom_u64(v as i64, (i - 1) as i64);
            }
            out_faces[0] = idx_above;
        }
    }
}

/// Computes the `k` codimension-1 boundary face ranks (in colexicographical order) of a single
/// `(k - 1)`-simplex given by its colexicographical rank `r`.
///
/// For a simplex with vertices `c_0 < c_1 < ... < c_{k - 1}` and colex rank
/// `r = sum_{j=0}^{k-1} C(c_j, j + 1)`, deleting vertex `c_{k - 1 - i}` produces the face rank
/// in `O(k)` time in a single unranking pass without re-ranking individual faces.
#[inline]
pub fn comb_boundary_ranks_colex_scalar(r: u64, k: usize, mut out_faces: ArrayViewMut1<'_, u64>) {
    if let Some(s) = out_faces.as_slice_mut() {
        comb_boundary_ranks_colex_slice(r, k, s);
        return;
    }
    if k <= 1 {
        return;
    }
    let (mut idx_below, mut idx_above) = (r, 0u64);
    for i in (2..=k).rev() {
        let (v, c_i) = max_vertex_binom(idx_below, i);
        idx_below -= c_i;
        // Deleting vertex v (which is c_{i - 1}, the (i - 1)-th vertex in ascending order)
        out_faces[i - 1] = idx_above + idx_below;
        idx_above += binom_u64(v as i64, (i - 1) as i64);
    }
    out_faces[0] = idx_above;
}

#[inline(always)]
fn comb_boundary_ranks_lex_slice(
    r: u64,
    k: usize,
    total_m1: u64,
    face_total_m1: u64,
    out_faces: &mut [u64],
) {
    let q = total_m1.wrapping_sub(r);
    comb_boundary_ranks_colex_slice(q, k, out_faces);
    out_faces.reverse();
    for x in out_faces.iter_mut() {
        *x = face_total_m1.wrapping_sub(*x);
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
    let total_m1 = total - 1;
    let face_total_m1 = binom_u64(n as i64, (k - 1) as i64).wrapping_sub(1);
    if let Some(s) = out_faces.as_slice_mut() {
        comb_boundary_ranks_lex_slice(r, k, total_m1, face_total_m1, s);
        return;
    }
    let q = total_m1.wrapping_sub(r);
    comb_boundary_ranks_colex_scalar(q, k, out_faces.view_mut());
    for i in 0..(k / 2) {
        let a = face_total_m1.wrapping_sub(out_faces[i]);
        let b = face_total_m1.wrapping_sub(out_faces[k - 1 - i]);
        out_faces[i] = b;
        out_faces[k - 1 - i] = a;
    }
    if k & 1 == 1 {
        let mid = k / 2;
        out_faces[mid] = face_total_m1.wrapping_sub(out_faces[mid]);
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
    let mut out = Array2::<u64>::zeros((ranks.len(), k));
    if is_lex {
        let total = binom_checked(n as i64, k as i64)?;
        let total_m1 = total.wrapping_sub(1);
        let face_total_m1 = binom_u64(n as i64, (k - 1) as i64).wrapping_sub(1);
        if let Some(buf) = out.as_slice_mut() {
            for (&r, row) in ranks.iter().zip(buf.chunks_exact_mut(k)) {
                if r >= total {
                    return Err(CombinError::RankOutOfBounds { rank: r, total });
                }
                comb_boundary_ranks_lex_slice(r, k, total_m1, face_total_m1, row);
            }
            return Ok(out);
        }
        unrank_rows_try(ranks, k, |r, row| {
            if r >= total {
                return Err(CombinError::RankOutOfBounds { rank: r, total });
            }
            comb_boundary_ranks_lex_scalar(r, n, k, total, row);
            Ok(())
        })
    } else {
        if let Some(buf) = out.as_slice_mut() {
            for (&r, row) in ranks.iter().zip(buf.chunks_exact_mut(k)) {
                comb_boundary_ranks_colex_slice(r, k, row);
            }
            return Ok(out);
        }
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
