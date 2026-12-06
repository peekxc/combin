//! Balanced binary bracket sequences (Dyck paths) of length `2n`.

use ndarray::{s, Array1, Array2, ArrayView1, ArrayView2};

use crate::error::CombinError;
use crate::special::binom_checked;
use crate::{rank_rows, unrank_rows_try};

/// Computes the number of Dyck path extensions from lattice point `(x, y)` to `(2n, 0)`.
pub fn mountain(n: usize, x: usize, y: usize) -> Result<u64, CombinError> {
    if n == 0 {
        return Err(CombinError::InvalidArgument("n must be >= 1"));
    }
    if x > 2 * n {
        return Err(CombinError::InvalidArgument("x must be <= 2 * n"));
    }
    if x + y > 2 * n || (x + y) % 2 == 1 {
        return Ok(0);
    }
    let a = (2 * n - x) as i64;
    let b = (n - (x + y) / 2) as i64;
    Ok(binom_checked(a, b)? - binom_checked(a, b - 1)?)
}

/// Checks whether `t` is a valid balanced sequence of length `2n` with entries in `{0, 1}`.
///
/// Here `0` denotes an opening bracket (up-step) and `1` denotes a closing bracket (down-step).
pub fn bal_seq_check(t: &[i64], n: usize) -> bool {
    if n < 1 || t.len() != 2 * n {
        return false;
    }
    t.iter().try_fold(0i64, |bal, &v| match v {
        0 => Some(bal + 1),
        1 if bal > 0 => Some(bal - 1),
        _ => None,
    }) == Some(0)
}

/// Returns the number of balanced sequences of order `n` (the `n`-th Catalan number `C_n = C(2n, n) / (n + 1)`).
pub fn bal_seq_enum(n: usize) -> Result<u64, CombinError> {
    if n == 0 {
        return Ok(1);
    }
    Ok(binom_checked((2 * n) as i64, n as i64)? / ((n as u64) + 1))
}

/// Computes the 0-based lexicographical rank of a balanced sequence `t` of order `n`.
pub fn bal_seq_rank(t: &[i64], n: usize) -> Result<u64, CombinError> {
    if !bal_seq_check(t, n) {
        return Err(CombinError::InvalidArgument("illegal balanced sequence"));
    }
    let (mut y, mut rank) = (0usize, 0u64);
    for x in 1..(2 * n) {
        if t[x - 1] == 0 {
            y += 1;
        } else {
            rank += mountain(n, x, y + 1)?;
            y -= 1;
        }
    }
    Ok(rank)
}

/// Unranks a 0-based lexicographical rank into a balanced sequence of length `2n`.
pub fn bal_seq_unrank(rank: u64, n: usize) -> Result<Array1<i64>, CombinError> {
    if n < 1 {
        return Err(CombinError::InvalidArgument("n must be >= 1"));
    }
    let total = bal_seq_enum(n)?;
    if rank >= total {
        return Err(CombinError::RankOutOfBounds { rank, total });
    }
    let mut t = Array1::<i64>::zeros(2 * n);
    let (mut y, mut low) = (0usize, 0u64);
    for (x, slot) in t.iter_mut().enumerate() {
        let m = mountain(n, x + 1, y + 1)?;
        if rank < low + m {
            y += 1;
            *slot = 0;
        } else {
            low += m;
            y -= 1;
            *slot = 1;
        }
    }
    Ok(t)
}

/// Batch-ranks `m` balanced binary sequences of order `n`.
pub fn bal_seq_rank_batch(seqs: ArrayView2<'_, i64>, n: usize) -> Result<Array1<u64>, CombinError> {
    if n < 1 {
        return Err(CombinError::InvalidArgument("n must be >= 1"));
    }
    rank_rows(seqs, |row| match row.as_slice() {
        Some(s) => bal_seq_rank(s, n),
        None => bal_seq_rank(&row.to_vec(), n),
    })
}

/// Batch-unranks `ranks` into an `(m, 2n)` 2D array of balanced binary sequences of order `n`.
pub fn bal_seq_unrank_batch(
    ranks: ArrayView1<'_, u64>,
    n: usize,
) -> Result<Array2<i64>, CombinError> {
    if n < 1 {
        return Err(CombinError::InvalidArgument("n must be >= 1"));
    }
    unrank_rows_try(ranks, 2 * n, |r, mut row| {
        let seq = bal_seq_unrank(r, n)?;
        row.assign(&seq);
        Ok(())
    })
}

/// Generates all `C_n` balanced binary sequences of order `n` as a `(C_n, 2n)` array.
pub fn bal_seqs(n: usize) -> Result<Array2<i64>, CombinError> {
    let total = bal_seq_enum(n)?;
    let _ = usize::try_from(total)
        .map_err(|_| CombinError::Overflow("balanced sequence count exceeds addressable memory"))?;
    let ranks = Array1::from_iter(0..total);
    bal_seq_unrank_batch(ranks.view(), n)
}

/// Computes the lexicographical successor of a balanced sequence of length `2n` and its rank.
///
/// Passing `rank == -1` initializes to `[0, ..., 0, 1, ..., 1]` at rank `0`.
pub fn bal_seq_successor(
    t: &[i64],
    n: usize,
    rank: i64,
) -> Result<(Array1<i64>, u64), CombinError> {
    if n < 1 {
        return Err(CombinError::InvalidArgument("n must be >= 1"));
    }
    let init_seq = || {
        let mut s = Array1::<i64>::zeros(2 * n);
        s.slice_mut(s![n..]).fill(1);
        (s, 0u64)
    };
    if rank == -1 {
        return Ok(init_seq());
    }
    if !bal_seq_check(t, n) {
        return Err(CombinError::InvalidArgument("illegal balanced sequence"));
    }
    let mut next = Array1::from_vec(t.to_vec());
    let (mut slot, mut slot_index, mut slot_ones, mut open, mut open_index) = (0, 0, 0, 0, 0);
    for i in 1..=(2 * n) {
        if next[i - 1] == 0 {
            if slot > 0 && slot_ones < slot {
                open = slot;
                open_index = slot_index;
            }
            slot += 1;
            slot_index = i;
        } else {
            slot_ones += 1;
        }
    }
    if open == 0 {
        return Ok(init_seq());
    }
    let mut j = open_index + 1;
    while next[j - 1] == 1 {
        j += 1;
    }
    next[j - 1] = 1;
    let rem_zeros = n - open;
    next.slice_mut(s![j..(j + rem_zeros)]).fill(0);
    next.slice_mut(s![(j + rem_zeros)..]).fill(1);
    Ok((next, (rank as u64) + 1))
}
