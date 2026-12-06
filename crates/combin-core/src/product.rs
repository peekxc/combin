//! Enumeration, ranking, unranking, successor stepping, and validation for mixed-radix
//! Cartesian products `[0, n_0) x [0, n_1) x ... x [0, n_{k - 1})`.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayViewMut1};

use crate::error::CombinError;
use crate::{rank_rows, unrank_rows_try};

/// Total ordering on mixed-radix Cartesian products.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProductOrder {
    /// Lexicographical (row-major) order; rightmost coordinate varies fastest.
    Lex,
    /// Colexicographical (column-major) order; leftmost coordinate varies fastest.
    Colex,
    /// Reflected mixed-radix Gray code; adjacent tuples differ by +/-1 in a single coordinate.
    Gray,
}

impl ProductOrder {
    /// Parses a product order identifier (`"lex"`, `"colex"`, or `"gray"`).
    pub fn parse(name: &str) -> Result<Self, CombinError> {
        match name {
            "lex" => Ok(Self::Lex),
            "colex" => Ok(Self::Colex),
            "gray" => Ok(Self::Gray),
            _ => Err(CombinError::InvalidArgument(
                "unknown order (expected 'lex', 'colex', or 'gray')",
            )),
        }
    }
}

/// Validates the radix vector `dims` and returns the total cardinality `N = prod(dims)`.
pub fn product_count(dims: &[i64]) -> Result<u64, CombinError> {
    if dims.iter().any(|&d| d < 0) {
        return Err(CombinError::InvalidArgument(
            "product dimensions must be non-negative",
        ));
    }
    if dims.contains(&0) {
        return Ok(0);
    }
    dims.iter().try_fold(1u64, |acc, &d| {
        acc.checked_mul(d as u64).ok_or(CombinError::Overflow(
            "Cartesian product count exceeds u64 range",
        ))
    })
}

/// Checks whether a 2D `(m, k)` array of `k`-tuples lies within `[0, dims[0]) x ... x [0, dims[k - 1])`.
pub fn product_check(tuples: ArrayView2<'_, i64>, dims: &[i64]) -> bool {
    let (m, k) = tuples.dim();
    k > 0
        && m > 0
        && k == dims.len()
        && dims.iter().all(|&d| d > 0)
        && tuples
            .rows()
            .into_iter()
            .all(|row| row.iter().zip(dims).all(|(&v, &d)| v >= 0 && v < d))
}

#[inline]
fn rank_horner<'a>(
    mut pairs: impl Iterator<Item = (&'a i64, &'a i64)>,
) -> Result<u64, CombinError> {
    pairs.try_fold(0u64, |rank, (&val, &dim)| {
        if val < 0 || val >= dim {
            return Err(CombinError::InvalidArgument(
                "tuple coordinate out of bounds for dims",
            ));
        }
        rank.checked_mul(dim as u64)
            .and_then(|r| r.checked_add(val as u64))
            .ok_or(CombinError::Overflow(
                "Cartesian product rank exceeds u64 range",
            ))
    })
}

/// Computes the lexicographical (row-major) rank of a single mixed-radix tuple `t`.
#[inline]
pub fn product_rank_lex_scalar(t: ArrayView1<'_, i64>, dims: &[i64]) -> Result<u64, CombinError> {
    rank_horner(t.iter().zip(dims.iter()))
}

/// Computes the colexicographical (column-major) rank of a single mixed-radix tuple `t`.
#[inline]
pub fn product_rank_colex_scalar(t: ArrayView1<'_, i64>, dims: &[i64]) -> Result<u64, CombinError> {
    rank_horner(t.iter().zip(dims.iter()).rev())
}

/// Computes the reflected mixed-radix Gray code rank of a single tuple `t`.
///
/// Reduces identically to the binary reflected Gray code inverse when all radices equal `2`.
#[inline]
pub fn product_rank_gray_scalar(t: ArrayView1<'_, i64>, dims: &[i64]) -> Result<u64, CombinError> {
    t.iter().zip(dims.iter()).try_fold(0u64, |q, (&val, &dim)| {
        if val < 0 || val >= dim {
            return Err(CombinError::InvalidArgument(
                "tuple coordinate out of bounds for dims",
            ));
        }
        let digit = if q.is_multiple_of(2) {
            val as u64
        } else {
            (dim - 1 - val) as u64
        };
        q.checked_mul(dim as u64)
            .and_then(|r| r.checked_add(digit))
            .ok_or(CombinError::Overflow(
                "Cartesian product rank exceeds u64 range",
            ))
    })
}

/// Unranks a single lexicographical (row-major) rank `r` into `out` of length `k`.
#[inline]
pub fn product_unrank_lex_scalar(mut r: u64, dims: &[i64], mut out: ArrayViewMut1<'_, i64>) {
    for (slot, &dim) in out.iter_mut().rev().zip(dims.iter().rev()) {
        let d = dim as u64;
        *slot = (r % d) as i64;
        r /= d;
    }
}

/// Unranks a single colexicographical (column-major) rank `r` into `out` of length `k`.
#[inline]
pub fn product_unrank_colex_scalar(mut r: u64, dims: &[i64], mut out: ArrayViewMut1<'_, i64>) {
    for (slot, &dim) in out.iter_mut().zip(dims.iter()) {
        let d = dim as u64;
        *slot = (r % d) as i64;
        r /= d;
    }
}

/// Unranks a single reflected mixed-radix Gray code rank `r` into `out` of length `k`.
///
/// Reduces identically to `r ^ (r >> 1)` when all radices equal `2`.
#[inline]
pub fn product_unrank_gray_scalar(mut r: u64, dims: &[i64], mut out: ArrayViewMut1<'_, i64>) {
    for (slot, &dim) in out.iter_mut().rev().zip(dims.iter().rev()) {
        let d = dim as u64;
        let rem = r % d;
        r /= d;
        *slot = if r.is_multiple_of(2) {
            rem as i64
        } else {
            (d - 1 - rem) as i64
        };
    }
}

/// Batch-ranks `m` mixed-radix tuples of width `k` in lexicographical, colexicographical, or Gray order.
pub fn product_rank(
    tuples: ArrayView2<'_, i64>,
    dims: &[i64],
    order: ProductOrder,
) -> Result<Array1<u64>, CombinError> {
    if tuples.ncols() != dims.len() {
        return Err(CombinError::InvalidArgument(
            "tuples width must match dims.len()",
        ));
    }
    let _ = product_count(dims)?;
    if dims.is_empty() {
        return Ok(Array1::zeros(tuples.nrows()));
    }
    rank_rows(tuples, |row| match order {
        ProductOrder::Lex => product_rank_lex_scalar(row, dims),
        ProductOrder::Colex => product_rank_colex_scalar(row, dims),
        ProductOrder::Gray => product_rank_gray_scalar(row, dims),
    })
}

/// Batch-unranks `ranks` into an `(m, k)` 2D array in lexicographical, colexicographical, or Gray order.
pub fn product_unrank(
    ranks: ArrayView1<'_, u64>,
    dims: &[i64],
    order: ProductOrder,
) -> Result<Array2<i64>, CombinError> {
    let total = product_count(dims)?;
    if dims.is_empty() {
        return Ok(Array2::zeros((ranks.len(), 0)));
    }
    unrank_rows_try(ranks, dims.len(), |r, row| {
        if r >= total {
            return Err(CombinError::RankOutOfBounds { rank: r, total });
        }
        match order {
            ProductOrder::Lex => product_unrank_lex_scalar(r, dims, row),
            ProductOrder::Colex => product_unrank_colex_scalar(r, dims, row),
            ProductOrder::Gray => product_unrank_gray_scalar(r, dims, row),
        }
        Ok(())
    })
}

/// Generates all `N = prod(dims)` tuples of the Cartesian product in lexicographical, colexicographical, or Gray order.
pub fn products(dims: &[i64], order: ProductOrder) -> Result<Array2<i64>, CombinError> {
    let total = product_count(dims)?;
    let total_usize = usize::try_from(total).map_err(|_| {
        CombinError::Overflow("Cartesian product count exceeds addressable memory")
    })?;
    if dims.is_empty() || total == 0 {
        return Ok(Array2::zeros((total_usize, dims.len())));
    }
    let ranks = Array1::from_iter(0..total);
    product_unrank(ranks.view(), dims, order)
}

/// Computes the next mixed-radix tuple in lexicographical, colexicographical, or Gray order and its rank.
///
/// Passing `rank == -1` initializes to the all-zeros tuple `[0, ..., 0]` at rank `0`.
pub fn product_successor(
    t: &[i64],
    dims: &[i64],
    rank: i64,
    order: ProductOrder,
) -> Result<(Array1<i64>, u64), CombinError> {
    let k = dims.len();
    let total = product_count(dims)?;
    if k == 0 || total == 0 {
        return Err(CombinError::InvalidArgument(
            "dims must be non-empty with positive entries",
        ));
    }
    if rank == -1 {
        return Ok((Array1::zeros(k), 0));
    }
    let view = ArrayView2::from_shape((1, t.len()), t)
        .map_err(|_| CombinError::InvalidArgument("illegal Cartesian product tuple"))?;
    if !product_check(view, dims) {
        return Err(CombinError::InvalidArgument(
            "illegal Cartesian product tuple",
        ));
    }
    if order == ProductOrder::Gray {
        let curr_r = if rank > 0 {
            rank as u64
        } else {
            product_rank_gray_scalar(ArrayView1::from(t), dims)?
        };
        let next_r = if curr_r + 1 >= total { 0 } else { curr_r + 1 };
        let mut next = Array1::zeros(k);
        product_unrank_gray_scalar(next_r, dims, next.view_mut());
        return Ok((next, next_r));
    }
    let mut next = Array1::from_vec(t.to_vec());
    let mut indices: Vec<usize> = (0..k).collect();
    if order == ProductOrder::Lex {
        indices.reverse();
    }
    for i in indices {
        if next[i] + 1 < dims[i] {
            next[i] += 1;
            return Ok((next, (rank as u64) + 1));
        }
        next[i] = 0;
    }
    Ok((next, 0))
}
