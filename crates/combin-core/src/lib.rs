//! `combin-core`: Fast, decoupled combinatorial enumeration, ranking, unranking,
//! successor generation, and structural validation kernels.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayViewMut1};

pub mod balseq;
pub mod combinations;
pub mod composition;
pub mod error;
pub mod pairing;
pub mod partition;
pub mod permutations;
pub mod product;
pub mod special;
pub mod subsets;
pub mod tree;

pub use error::CombinError;

/// Maps a fallible row-ranking kernel across the rows of a 2D array view into a 1D array.
#[inline]
pub fn rank_rows<T, U>(
    rows: ArrayView2<'_, T>,
    mut f: impl FnMut(ArrayView1<'_, T>) -> Result<U, CombinError>,
) -> Result<Array1<U>, CombinError> {
    rows.rows().into_iter().map(&mut f).collect()
}

/// Maps an infallible row-unranking kernel across a 1D rank view into a 2D `(m, k)` array.
#[inline]
pub fn unrank_rows<R: Copy, T: Clone + Default>(
    ranks: ArrayView1<'_, R>,
    k: usize,
    mut f: impl FnMut(R, ArrayViewMut1<'_, T>),
) -> Array2<T> {
    let mut out = Array2::<T>::default((ranks.len(), k));
    for (&r, mut row) in ranks.iter().zip(out.rows_mut()) {
        f(r, row.view_mut());
    }
    out
}

/// Maps a fallible row-unranking kernel across a 1D rank view into a 2D `(m, k)` array.
#[inline]
pub fn unrank_rows_try<R: Copy, T: Clone + Default>(
    ranks: ArrayView1<'_, R>,
    k: usize,
    mut f: impl FnMut(R, ArrayViewMut1<'_, T>) -> Result<(), CombinError>,
) -> Result<Array2<T>, CombinError> {
    let mut out = Array2::<T>::default((ranks.len(), k));
    for (&r, mut row) in ranks.iter().zip(out.rows_mut()) {
        f(r, row.view_mut())?;
    }
    Ok(out)
}
