//! Enumeration, ranking, unranking, successor stepping, and validation for power-set subsets
//! represented as binary indicator vectors in `{0, 1}^n`.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::combinations::{comb_rank_lex_scalar, comb_unrank_lex_scalar};
use crate::error::CombinError;
use crate::product::{
    product_check, product_rank, product_successor, product_unrank, products, ProductOrder,
};
use crate::special::binom_checked;

/// Total ordering on power-set binary indicator vectors in `{0, 1}^n`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubsetOrder {
    /// Lexicographical binary order (`000`, `001`, `010`, ...).
    Lex,
    /// Colexicographical binary order (least significant bit leftmost).
    Colex,
    /// Binary reflected Gray code (adjacent subsets differ by exactly one bit).
    Gray,
    /// Cardinality-first order (`k = 0, 1, ..., n`), lexicographical within each cardinality `k`.
    Size,
}

impl SubsetOrder {
    /// Parses a subset order identifier (`"lex"`, `"colex"`, `"gray"`, or `"size"`).
    pub fn parse(name: &str) -> Result<Self, CombinError> {
        match name {
            "lex" => Ok(Self::Lex),
            "colex" => Ok(Self::Colex),
            "gray" => Ok(Self::Gray),
            "size" => Ok(Self::Size),
            _ => Err(CombinError::InvalidArgument(
                "unknown subset order (expected 'lex', 'colex', 'gray', or 'size')",
            )),
        }
    }

    fn as_product_order(self) -> Option<ProductOrder> {
        match self {
            Self::Lex => Some(ProductOrder::Lex),
            Self::Colex => Some(ProductOrder::Colex),
            Self::Gray => Some(ProductOrder::Gray),
            Self::Size => None,
        }
    }
}

fn size_offsets(n: usize) -> Result<Vec<u64>, CombinError> {
    let mut offsets = Vec::with_capacity(n + 2);
    offsets.push(0u64);
    let mut acc = 0u64;
    for k in 0..=n {
        let c = binom_checked(n as i64, k as i64)?;
        acc = acc
            .checked_add(c)
            .ok_or(CombinError::Overflow("subset count exceeds u64 range"))?;
        offsets.push(acc);
    }
    Ok(offsets)
}

/// Returns the power-set cardinality `2^n` for `0 <= n < 64`.
pub fn subset_count(n: usize) -> Result<u64, CombinError> {
    if n >= 64 {
        return Err(CombinError::Overflow(
            "n must satisfy 0 <= n < 64 for 64-bit subset counts",
        ));
    }
    Ok(1u64 << n)
}

/// Checks whether a 2D `(m, n)` array of indicator rows lies in `{0, 1}^n` (`m > 0`, `n > 0`).
pub fn subset_check(indicators: ArrayView2<'_, i64>) -> bool {
    let (_, n) = indicators.dim();
    if n == 0 {
        return false;
    }
    let dims = vec![2i64; n];
    product_check(indicators, &dims)
}

/// Batch-ranks `m` binary subset indicator rows in `{0, 1}^n` under `"lex"`, `"colex"`, `"gray"`, or `"size"` order.
pub fn subset_rank(
    indicators: ArrayView2<'_, i64>,
    order: SubsetOrder,
) -> Result<Array1<u64>, CombinError> {
    if !subset_check(indicators) {
        return Err(CombinError::InvalidArgument(
            "subset indicators must contain binary entries in {0, 1}",
        ));
    }
    let (m, n) = indicators.dim();
    let _ = subset_count(n)?;
    if let Some(porder) = order.as_product_order() {
        let dims = vec![2i64; n];
        return product_rank(indicators, &dims, porder);
    }
    let offsets = size_offsets(n)?;
    let mut counts = Vec::with_capacity(n + 1);
    for k in 0..=n {
        counts.push(offsets[k + 1] - offsets[k]);
    }
    let mut out = Array1::<u64>::zeros(m);
    let mut ones = Vec::with_capacity(n);
    for (row_idx, row) in indicators.rows().into_iter().enumerate() {
        ones.clear();
        for (col_idx, &v) in row.iter().enumerate() {
            if v == 1 {
                ones.push(col_idx as i64);
            }
        }
        let k = ones.len();
        out[row_idx] = if k == 0 {
            0
        } else {
            offsets[k] + comb_rank_lex_scalar(&ones, n, counts[k], true)
        };
    }
    Ok(out)
}

/// Batch-unranks `ranks` into an `(m, n)` binary indicator matrix in `{0, 1}^n`.
pub fn subset_unrank(
    ranks: ArrayView1<'_, u64>,
    n: usize,
    order: SubsetOrder,
) -> Result<Array2<i64>, CombinError> {
    let total = subset_count(n)?;
    if let Some(porder) = order.as_product_order() {
        let dims = vec![2i64; n];
        return product_unrank(ranks, &dims, porder);
    }
    if let Some(&r) = ranks.iter().find(|&&r| r >= total) {
        return Err(CombinError::RankOutOfBounds { rank: r, total });
    }
    let offsets = size_offsets(n)?;
    let mut out = Array2::<i64>::zeros((ranks.len(), n));
    let mut comb_buf = Array1::<i64>::zeros(n);
    for (row_idx, &r) in ranks.iter().enumerate() {
        // Largest k with offsets[k] <= r
        let k = offsets.partition_point(|&o| o <= r) - 1;
        if k == 0 {
            continue;
        }
        let local_rank = r - offsets[k];
        let local_total = offsets[k + 1] - offsets[k];
        let mut slice = comb_buf.slice_mut(ndarray::s![..k]);
        comb_unrank_lex_scalar(local_rank, n, k, local_total, slice.view_mut());
        for &pos in slice.iter() {
            out[[row_idx, pos as usize]] = 1;
        }
    }
    Ok(out)
}

/// Generates all `2^n` subsets of `{0, ..., n - 1}` as a `(2^n, n)` binary indicator matrix.
pub fn subsets(n: usize, order: SubsetOrder) -> Result<Array2<i64>, CombinError> {
    let total = subset_count(n)?;
    let _ = usize::try_from(total)
        .map_err(|_| CombinError::Overflow("subset count exceeds addressable memory"))?;
    if let Some(porder) = order.as_product_order() {
        let dims = vec![2i64; n];
        return products(&dims, porder);
    }
    let ranks = Array1::from_iter(0..total);
    subset_unrank(ranks.view(), n, SubsetOrder::Size)
}

/// Computes the next binary subset indicator vector in `order` and its rank.
///
/// Passing `rank == -1` initializes to the empty subset `[0, ..., 0]` at rank `0`.
pub fn subset_successor(
    indicator: &[i64],
    rank: i64,
    order: SubsetOrder,
) -> Result<(Array1<i64>, u64), CombinError> {
    let n = indicator.len();
    if n == 0 {
        return Err(CombinError::InvalidArgument("indicator must be non-empty"));
    }
    let total = subset_count(n)?;
    if let Some(porder) = order.as_product_order() {
        let dims = vec![2i64; n];
        return product_successor(indicator, &dims, rank, porder);
    }
    if rank == -1 {
        return Ok((Array1::zeros(n), 0));
    }
    let view = ArrayView2::from_shape((1, n), indicator)
        .map_err(|_| CombinError::InvalidArgument("illegal subset indicator vector"))?;
    if !subset_check(view) {
        return Err(CombinError::InvalidArgument(
            "illegal subset indicator vector",
        ));
    }
    let curr_r = if rank > 0 {
        rank as u64
    } else {
        subset_rank(view, SubsetOrder::Size)?[0]
    };
    let next_r = if curr_r + 1 >= total { 0 } else { curr_r + 1 };
    let mat = subset_unrank(ArrayView1::from(&[next_r]), n, SubsetOrder::Size)?;
    Ok((mat.row(0).to_owned(), next_r))
}
