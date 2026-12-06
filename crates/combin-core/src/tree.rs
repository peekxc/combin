//! Labeled trees on `n` vertices (`{0, 1, ..., n - 1}`) and 0-based Prüfer sequences.

use ndarray::{s, Array1, Array2, ArrayView1, ArrayView2};

use crate::error::CombinError;
use crate::{rank_rows, unrank_rows_try};

/// Checks whether a sequence is a valid 0-based Prüfer code for `n = p.len() + 2 >= 3`.
///
/// Every entry must lie in `{0, 1, ..., n - 1}`.
pub fn pruefer_check(p: &[i64]) -> bool {
    let n = p.len() + 2;
    n >= 3 && p.iter().all(|&v| v >= 0 && v < (n as i64))
}

/// Returns the number of Prüfer sequences on `n` vertices (`n^(n - 2)` for `n >= 3`, `1` for `n == 2`, `0` for `n < 2`).
pub fn pruefer_enum(n: i64) -> u64 {
    if n < 2 {
        0
    } else if n == 2 {
        1
    } else {
        (n as u64).pow((n - 2) as u32)
    }
}

/// Computes the 0-based lexicographical rank of a 0-based Prüfer sequence.
pub fn pruefer_rank(p: &[i64]) -> Result<u64, CombinError> {
    if !pruefer_check(p) {
        return Err(CombinError::InvalidArgument("illegal Prüfer sequence"));
    }
    let n = (p.len() + 2) as u64;
    Ok(p.iter().fold(0u64, |acc, &val| acc * n + (val as u64)))
}

/// Unranks a 0-based lexicographical rank into a 0-based Prüfer sequence of length `n - 2`.
///
/// Returns `Ok(None)` when `1 <= n < 3`.
pub fn pruefer_unrank(rank: i64, n: i64) -> Result<Option<Array1<i64>>, CombinError> {
    if n < 1 {
        return Err(CombinError::InvalidArgument("n must be >= 1"));
    }
    if n < 3 {
        return Ok(None);
    }
    let ncode = pruefer_enum(n);
    if rank < 0 || (rank as u64) >= ncode {
        return Err(CombinError::InvalidArgument("illegal rank"));
    }
    let nu = n as u64;
    let len = usize::try_from(n - 2)
        .map_err(|_| CombinError::Overflow("n exceeds addressable memory"))?;
    let mut p = Array1::<i64>::zeros(len);
    let mut r = rank as u64;
    for slot in p.iter_mut().rev() {
        *slot = (r % nu) as i64;
        r /= nu;
    }
    Ok(Some(p))
}

/// Batch-ranks `m` 0-based Prüfer sequences.
pub fn pruefer_rank_batch(seqs: ArrayView2<'_, i64>) -> Result<Array1<u64>, CombinError> {
    rank_rows(seqs, |row| match row.as_slice() {
        Some(s) => pruefer_rank(s),
        None => pruefer_rank(&row.to_vec()),
    })
}

/// Batch-unranks `ranks` into an `(m, n - 2)` 2D array of 0-based Prüfer sequences (`Ok(None)` for `1 <= n < 3`).
pub fn pruefer_unrank_batch(
    ranks: ArrayView1<'_, u64>,
    n: i64,
) -> Result<Option<Array2<i64>>, CombinError> {
    if n < 1 {
        return Err(CombinError::InvalidArgument("n must be >= 1"));
    }
    if n < 3 {
        return Ok(None);
    }
    let len = usize::try_from(n - 2)
        .map_err(|_| CombinError::Overflow("n exceeds addressable memory"))?;
    let ncode = pruefer_enum(n);
    let nu = n as u64;
    let out = unrank_rows_try(ranks, len, |r, mut row| {
        if r >= ncode {
            return Err(CombinError::RankOutOfBounds {
                rank: r,
                total: ncode,
            });
        }
        let mut cur = r;
        for slot in row.iter_mut().rev() {
            *slot = (cur % nu) as i64;
            cur /= nu;
        }
        Ok(())
    })?;
    Ok(Some(out))
}

/// Generates all `n^(n - 2)` 0-based Prüfer sequences on `n` vertices (`n >= 3`).
pub fn pruefers(n: i64) -> Result<Array2<i64>, CombinError> {
    if n < 3 {
        return Ok(Array2::zeros((0, 0)));
    }
    let total = pruefer_enum(n);
    let _ = usize::try_from(total)
        .map_err(|_| CombinError::Overflow("Prüfer count exceeds addressable memory"))?;
    let ranks = Array1::from_iter(0..total);
    Ok(pruefer_unrank_batch(ranks.view(), n)?.unwrap_or_else(|| Array2::zeros((0, 0))))
}

/// Computes the lexicographical successor of a 0-based Prüfer sequence and its rank.
///
/// If `rank == -1`, initializes `p` to all zeros at rank `0`.
pub fn pruefer_successor(p: &[i64], rank: i64) -> Result<(Array1<i64>, u64), CombinError> {
    if !pruefer_check(p) {
        return Err(CombinError::InvalidArgument("Illegal Prüfer sequence"));
    }
    let m = p.len();
    let n = (m + 2) as i64;
    if rank == -1 {
        return Ok((Array1::zeros(m), 0));
    }
    let mut p_next = Array1::from_vec(p.to_vec());
    if let Some(j) = (1..=m).rev().find(|&j| p_next[j - 1] < n - 1) {
        p_next[j - 1] += 1;
        p_next.slice_mut(s![j..]).fill(0);
        Ok((p_next, (rank as u64) + 1))
    } else {
        Ok((Array1::zeros(m), 0))
    }
}

/// Converts a 0-based Prüfer sequence of length `n - 2` into an `(n - 1, 2)` 2D edge array
/// with 0-based node labels in `{0, 1, ..., n - 1}`.
pub fn pruefer_to_tree(p: &[i64]) -> Result<Array2<i64>, CombinError> {
    if !pruefer_check(p) {
        return Err(CombinError::InvalidArgument("illegal Prüfer sequence"));
    }
    let n = p.len() + 2;
    let mut edges = Array2::<i64>::zeros((n - 1, 2));
    let mut deg = vec![1usize; n];
    for &v in p {
        deg[v as usize] += 1;
    }
    for i in 0..(n - 1) {
        let x = deg
            .iter()
            .rposition(|&d| d == 1)
            .ok_or(CombinError::InvalidArgument(
                "no leaf found in Prüfer decoding",
            ))?;
        let y = if i == n - 2 { 0usize } else { p[i] as usize };
        edges[[i, 0]] = x as i64;
        edges[[i, 1]] = y as i64;
        deg[x] -= 1;
        deg[y] -= 1;
    }
    Ok(edges)
}

/// Helper that validates a 2D `(n - 1, 2)` tree edge list and optionally peels leaves into a Prüfer code.
fn peel_tree(edges_view: ArrayView2<'_, i64>, rpos: bool, steps: usize) -> Option<Array1<i64>> {
    let (num_edges, cols) = edges_view.dim();
    if cols != 2 {
        return None;
    }
    let n = num_edges + 1;
    let n_i64 = n as i64;
    let mut deg = vec![0usize; n];
    let mut edges = Vec::with_capacity(num_edges);
    for row in edges_view.rows() {
        let (u, v) = (row[0], row[1]);
        if u < 0 || u >= n_i64 || v < 0 || v >= n_i64 || u == v {
            return None;
        }
        deg[u as usize] += 1;
        deg[v as usize] += 1;
        edges.push([u, v]);
    }
    let mut code = Array1::<i64>::zeros(steps);
    for slot in &mut code {
        let x = if rpos {
            deg.iter().rposition(|&d| d == 1)?
        } else {
            deg.iter().position(|&d| d == 1)?
        };
        let x_i64 = x as i64;
        let j = edges.iter().position(|e| e[0] == x_i64 || e[1] == x_i64)?;
        let y = if edges[j][0] == x_i64 {
            edges[j][1]
        } else {
            edges[j][0]
        };
        *slot = y;
        deg[x] -= 1;
        deg[y as usize] -= 1;
        edges[j] = [-1, -1];
    }
    Some(code)
}

/// Converts a valid `(n - 1, 2)` 0-based tree edge array (`n >= 3`) into its 0-based Prüfer sequence.
pub fn tree_to_pruefer(edges: ArrayView2<'_, i64>) -> Result<Array1<i64>, CombinError> {
    let num_edges = edges.nrows();
    if num_edges < 2 || !tree_check(edges) {
        return Err(CombinError::InvalidArgument("illegal tree edge list"));
    }
    peel_tree(edges, true, num_edges - 1)
        .ok_or(CombinError::InvalidArgument("illegal tree edge list"))
}

/// Checks whether an `(n - 1, 2)` 2D edge array represents a valid labeled tree on `{0, ..., n - 1}`.
pub fn tree_check(edges: ArrayView2<'_, i64>) -> bool {
    peel_tree(edges, false, edges.nrows()).is_some()
}

/// Returns the number of labeled trees on `n` vertices by Cayley's formula (`n^(n - 2)` for `n >= 3`).
pub fn tree_enum(n: i64) -> u64 {
    if n < 1 {
        0
    } else if n <= 2 {
        1
    } else {
        (n as u64).pow((n - 2) as u32)
    }
}
