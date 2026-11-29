//! Enumeration, ranking, unranking, successor stepping, and validation for mixed-radix
//! Cartesian products `[0, n_0) x [0, n_1) x ... x [0, n_{k - 1})`.

use crate::error::CombinError;

/// Validates the radix vector `dims` and returns the total cardinality `N = prod(dims)`.
pub fn product_count(dims: &[i64]) -> Result<u64, CombinError> {
    if dims.is_empty() {
        return Ok(1);
    }
    let mut total = 1u64;
    for &d in dims {
        if d < 0 {
            return Err(CombinError::InvalidArgument(
                "product dimensions must be non-negative",
            ));
        }
        if d == 0 {
            return Ok(0);
        }
        total = total.checked_mul(d as u64).ok_or(CombinError::Overflow(
            "Cartesian product count exceeds u64 range",
        ))?;
    }
    Ok(total)
}

/// Checks whether a flat `(m * k)` buffer of `k`-tuples lies within `[0, dims[0]) x ... x [0, dims[k - 1])`.
pub fn product_check(tuples_flat: &[i64], m: usize, dims: &[i64]) -> bool {
    let k = dims.len();
    if k == 0 || m == 0 || tuples_flat.len() != m * k {
        return false;
    }
    if dims.iter().any(|&d| d <= 0) {
        return false;
    }
    for row in tuples_flat.chunks_exact(k) {
        for (&val, &dim) in row.iter().zip(dims.iter()) {
            if val < 0 || val >= dim {
                return false;
            }
        }
    }
    true
}

/// Computes the lexicographical (row-major) rank of a single mixed-radix tuple `t`.
#[inline]
pub fn product_rank_lex_scalar(t: &[i64], dims: &[i64]) -> Result<u64, CombinError> {
    let mut rank = 0u64;
    for (&val, &dim) in t.iter().zip(dims.iter()) {
        if val < 0 || val >= dim {
            return Err(CombinError::InvalidArgument(
                "tuple coordinate out of bounds for dims",
            ));
        }
        rank = rank
            .checked_mul(dim as u64)
            .and_then(|r| r.checked_add(val as u64))
            .ok_or(CombinError::Overflow(
                "Cartesian product rank exceeds u64 range",
            ))?;
    }
    Ok(rank)
}

/// Computes the colexicographical (column-major) rank of a single mixed-radix tuple `t`.
#[inline]
pub fn product_rank_colex_scalar(t: &[i64], dims: &[i64]) -> Result<u64, CombinError> {
    let mut rank = 0u64;
    let mut stride = 1u64;
    for (&val, &dim) in t.iter().zip(dims.iter()) {
        if val < 0 || val >= dim {
            return Err(CombinError::InvalidArgument(
                "tuple coordinate out of bounds for dims",
            ));
        }
        let term = (val as u64)
            .checked_mul(stride)
            .ok_or(CombinError::Overflow(
                "Cartesian product rank exceeds u64 range",
            ))?;
        rank = rank.checked_add(term).ok_or(CombinError::Overflow(
            "Cartesian product rank exceeds u64 range",
        ))?;
        stride = stride.saturating_mul(dim as u64);
    }
    Ok(rank)
}

/// Unranks a single lexicographical (row-major) rank `r` into `out` of length `k`.
#[inline]
pub fn product_unrank_lex_scalar(mut r: u64, dims: &[i64], out: &mut [i64]) {
    for (slot, &dim) in out.iter_mut().rev().zip(dims.iter().rev()) {
        let d = dim as u64;
        *slot = (r % d) as i64;
        r /= d;
    }
}

/// Unranks a single colexicographical (column-major) rank `r` into `out` of length `k`.
#[inline]
pub fn product_unrank_colex_scalar(mut r: u64, dims: &[i64], out: &mut [i64]) {
    for (slot, &dim) in out.iter_mut().zip(dims.iter()) {
        let d = dim as u64;
        *slot = (r % d) as i64;
        r /= d;
    }
}

/// Batch-ranks `m` mixed-radix tuples of width `k` in lexicographical order.
pub fn product_rank_lex_into(
    tuples: &[i64],
    m: usize,
    dims: &[i64],
    out: &mut [u64],
) -> Result<(), CombinError> {
    let k = dims.len();
    if tuples.len() != m * k || out.len() != m {
        return Err(CombinError::InvalidArgument(
            "tuples length must equal m * k and out length must equal m",
        ));
    }
    let _ = product_count(dims)?;
    if k == 0 {
        out.fill(0);
        return Ok(());
    }
    for (row, dst) in tuples.chunks_exact(k).zip(out.iter_mut()) {
        *dst = product_rank_lex_scalar(row, dims)?;
    }
    Ok(())
}

/// Batch-ranks `m` mixed-radix tuples of width `k` in colexicographical order.
pub fn product_rank_colex_into(
    tuples: &[i64],
    m: usize,
    dims: &[i64],
    out: &mut [u64],
) -> Result<(), CombinError> {
    let k = dims.len();
    if tuples.len() != m * k || out.len() != m {
        return Err(CombinError::InvalidArgument(
            "tuples length must equal m * k and out length must equal m",
        ));
    }
    let _ = product_count(dims)?;
    if k == 0 {
        out.fill(0);
        return Ok(());
    }
    for (row, dst) in tuples.chunks_exact(k).zip(out.iter_mut()) {
        *dst = product_rank_colex_scalar(row, dims)?;
    }
    Ok(())
}

/// Batch-unranks `ranks` into a flat `(ranks.len() * k)` buffer in lexicographical order.
pub fn product_unrank_lex_into(
    ranks: &[u64],
    dims: &[i64],
    out: &mut [i64],
) -> Result<(), CombinError> {
    let k = dims.len();
    if out.len() != ranks.len() * k {
        return Err(CombinError::InvalidArgument(
            "out length must equal ranks.len() * k",
        ));
    }
    let total = product_count(dims)?;
    if k == 0 {
        return Ok(());
    }
    for (&r, row) in ranks.iter().zip(out.chunks_exact_mut(k)) {
        if r >= total {
            return Err(CombinError::RankOutOfBounds { rank: r, total });
        }
        product_unrank_lex_scalar(r, dims, row);
    }
    Ok(())
}

/// Batch-unranks `ranks` into a flat `(ranks.len() * k)` buffer in colexicographical order.
pub fn product_unrank_colex_into(
    ranks: &[u64],
    dims: &[i64],
    out: &mut [i64],
) -> Result<(), CombinError> {
    let k = dims.len();
    if out.len() != ranks.len() * k {
        return Err(CombinError::InvalidArgument(
            "out length must equal ranks.len() * k",
        ));
    }
    let total = product_count(dims)?;
    if k == 0 {
        return Ok(());
    }
    for (&r, row) in ranks.iter().zip(out.chunks_exact_mut(k)) {
        if r >= total {
            return Err(CombinError::RankOutOfBounds { rank: r, total });
        }
        product_unrank_colex_scalar(r, dims, row);
    }
    Ok(())
}

/// Generates all `N = prod(dims)` tuples of the Cartesian product in lexicographical or colexicographical order.
pub fn products_into(dims: &[i64], is_colex: bool, out: &mut [i64]) -> Result<(), CombinError> {
    let k = dims.len();
    let total = product_count(dims)? as usize;
    if out.len() != total * k {
        return Err(CombinError::InvalidArgument(
            "output slice length does not match prod(dims) * k",
        ));
    }
    if k == 0 || total == 0 {
        return Ok(());
    }
    for (r, row) in out.chunks_exact_mut(k).enumerate() {
        if is_colex {
            product_unrank_colex_scalar(r as u64, dims, row);
        } else {
            product_unrank_lex_scalar(r as u64, dims, row);
        }
    }
    Ok(())
}

/// Computes the next mixed-radix tuple in lexicographical or colexicographical order and its rank.
///
/// Passing `rank == -1` initializes to the all-zeros tuple `[0, ..., 0]` at rank `0`.
pub fn product_successor(
    t: &[i64],
    dims: &[i64],
    rank: i64,
    is_colex: bool,
) -> Result<(Vec<i64>, u64), CombinError> {
    let k = dims.len();
    let total = product_count(dims)?;
    if k == 0 || total == 0 {
        return Err(CombinError::InvalidArgument(
            "dims must be non-empty with positive entries",
        ));
    }
    if rank == -1 {
        return Ok((vec![0i64; k], 0));
    }
    if !product_check(t, 1, dims) {
        return Err(CombinError::InvalidArgument(
            "illegal Cartesian product tuple",
        ));
    }
    let mut next = t.to_vec();
    if is_colex {
        for i in 0..k {
            if next[i] + 1 < dims[i] {
                next[i] += 1;
                return Ok((next, (rank as u64) + 1));
            }
            next[i] = 0;
        }
    } else {
        for i in (0..k).rev() {
            if next[i] + 1 < dims[i] {
                next[i] += 1;
                return Ok((next, (rank as u64) + 1));
            }
            next[i] = 0;
        }
    }
    Ok((next, 0))
}
