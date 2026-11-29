//! Labeled trees on `n` vertices (`{0, 1, ..., n - 1}`) and 0-based Prüfer sequences.

use crate::error::CombinError;

/// Checks whether a sequence is a valid 0-based Prüfer code for `n = p.len() + 2 >= 3`.
///
/// Every entry must lie in `{0, 1, ..., n - 1}`.
pub fn pruefer_check(p: &[i64]) -> bool {
    let n = p.len() + 2;
    if n < 3 {
        return false;
    }
    let n_i64 = n as i64;
    p.iter().all(|&v| v >= 0 && v < n_i64)
}

/// Returns the number of Prüfer sequences on `n` vertices (`n^(n - 2)` for `n >= 3`, `1` for `n == 2`, `0` for `n < 2`).
pub fn pruefer_enum(n: i64) -> u64 {
    if n < 2 {
        return 0;
    }
    if n == 2 {
        return 1;
    }
    (n as u64).pow((n - 2) as u32)
}

/// Computes the 0-based lexicographical rank of a 0-based Prüfer sequence.
pub fn pruefer_rank(p: &[i64]) -> Result<u64, CombinError> {
    if !pruefer_check(p) {
        return Err(CombinError::InvalidArgument("illegal Prüfer sequence"));
    }
    let n = (p.len() + 2) as u64;
    let mut rank = 0u64;
    let mut mult = 1u64;
    for &val in p.iter().rev() {
        rank += mult * (val as u64);
        mult *= n;
    }
    Ok(rank)
}

/// Unranks a 0-based lexicographical rank into a 0-based Prüfer sequence of length `n - 2`.
///
/// Returns `Ok(None)` when `1 <= n < 3`.
pub fn pruefer_unrank(rank: i64, n: i64) -> Result<Option<Vec<i64>>, CombinError> {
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
    let len = (n - 2) as usize;
    let mut p = vec![0i64; len];
    let mut r = rank as u64;
    for i in (0..len).rev() {
        p[i] = (r % nu) as i64;
        r /= nu;
    }
    Ok(Some(p))
}

/// Computes the lexicographical successor of a 0-based Prüfer sequence and its rank.
///
/// If `rank == -1`, initializes `p` to all zeros at rank `0`.
pub fn pruefer_successor(p: &[i64], rank: i64) -> Result<(Vec<i64>, u64), CombinError> {
    if !pruefer_check(p) {
        return Err(CombinError::InvalidArgument("Illegal Prüfer sequence"));
    }
    let m = p.len();
    let n = (m + 2) as i64;
    let mut p_next = p.to_vec();
    if rank == -1 {
        p_next.fill(0);
        return Ok((p_next, 0));
    }
    let mut j = m;
    while j > 0 && p_next[j - 1] == n - 1 {
        j -= 1;
    }
    if j != 0 {
        p_next[j - 1] += 1;
        p_next[j..].fill(0);
        Ok((p_next, (rank as u64) + 1))
    } else {
        p_next.fill(0);
        Ok((p_next, 0))
    }
}

/// Converts a 0-based Prüfer sequence of length `n - 2` into a flat `(n - 1) x 2` edge array
/// with 0-based node labels in `{0, 1, ..., n - 1}`.
pub fn pruefer_to_tree(p: &[i64]) -> Result<Vec<i64>, CombinError> {
    if !pruefer_check(p) {
        return Err(CombinError::InvalidArgument("illegal Prüfer sequence"));
    }
    let m = p.len();
    let n = m + 2;
    let mut edges = vec![0i64; (n - 1) * 2];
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
        edges[i * 2] = x as i64;
        edges[i * 2 + 1] = y as i64;
        deg[x] -= 1;
        deg[y] -= 1;
    }
    Ok(edges)
}

/// Converts a valid `(n - 1) x 2` 0-based tree edge list (`n >= 3`) into its 0-based Prüfer sequence.
pub fn tree_to_pruefer(edges_flat: &[i64], num_edges: usize) -> Result<Vec<i64>, CombinError> {
    let n = num_edges + 1;
    if n < 3 || !tree_check(edges_flat, num_edges) {
        return Err(CombinError::InvalidArgument("illegal tree edge list"));
    }
    let mut deg = vec![0usize; n];
    let mut edges: Vec<[i64; 2]> = Vec::with_capacity(num_edges);
    for &[u, v] in edges_flat.as_chunks::<2>().0 {
        deg[u as usize] += 1;
        deg[v as usize] += 1;
        edges.push([u, v]);
    }
    let mut code = vec![0i64; n - 2];
    for slot in &mut code {
        let x = deg
            .iter()
            .rposition(|&d| d == 1)
            .ok_or(CombinError::InvalidArgument("no leaf found"))?;
        let edge_idx = edges
            .iter()
            .position(|e| e[0] == (x as i64) || e[1] == (x as i64))
            .ok_or(CombinError::InvalidArgument("leaf incident edge not found"))?;
        let y = if edges[edge_idx][0] == (x as i64) {
            edges[edge_idx][1] as usize
        } else {
            edges[edge_idx][0] as usize
        };
        *slot = y as i64;
        deg[x] -= 1;
        deg[y] -= 1;
        edges[edge_idx] = [-1, -1];
    }
    Ok(code)
}

/// Checks whether a flat `(n - 1) x 2` edge array represents a valid labeled tree on `{0, ..., n - 1}`.
pub fn tree_check(edges_flat: &[i64], num_edges: usize) -> bool {
    if edges_flat.len() != num_edges * 2 {
        return false;
    }
    let n = num_edges + 1;
    if n < 1 {
        return false;
    }
    if num_edges == 0 {
        return true;
    }
    let n_i64 = n as i64;
    let mut deg = vec![0usize; n];
    let mut edges: Vec<[i64; 2]> = Vec::with_capacity(num_edges);
    for &[u, v] in edges_flat.as_chunks::<2>().0 {
        if u < 0 || u >= n_i64 || v < 0 || v >= n_i64 || u == v {
            return false;
        }
        deg[u as usize] += 1;
        deg[v as usize] += 1;
        edges.push([u, v]);
    }

    for _ in 0..num_edges {
        let Some(x) = deg.iter().position(|&d| d == 1) else {
            return false;
        };
        let x_i64 = x as i64;
        let Some(j) = edges.iter().position(|e| e[0] == x_i64 || e[1] == x_i64) else {
            return false;
        };
        let y = if edges[j][0] == x_i64 {
            edges[j][1] as usize
        } else {
            edges[j][0] as usize
        };
        deg[x] -= 1;
        deg[y] -= 1;
        edges[j] = [-1, -1];
    }
    true
}

/// Returns the number of labeled trees on `n` vertices by Cayley's formula (`n^(n - 2)` for `n >= 3`).
pub fn tree_enum(n: i64) -> u64 {
    if n < 1 {
        return 0;
    }
    if n == 1 || n == 2 {
        return 1;
    }
    (n as u64).pow((n - 2) as u32)
}
