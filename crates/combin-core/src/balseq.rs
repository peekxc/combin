//! Balanced binary bracket sequences (Dyck paths) of length `2n`.

use crate::error::CombinError;
use crate::special::binom_checked;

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
    let c = b - 1;
    let c1 = binom_checked(a, b)?;
    let c2 = binom_checked(a, c)?;
    Ok(c1 - c2)
}

/// Checks whether `t` is a valid balanced sequence of length `2n` with entries in `{0, 1}`.
///
/// Here `0` denotes an opening bracket (up-step) and `1` denotes a closing bracket (down-step).
pub fn bal_seq_check(t: &[i64], n: usize) -> bool {
    if n < 1 || t.len() != 2 * n {
        return false;
    }
    let mut zeroes = 0usize;
    let mut ones = 0usize;
    for &v in t {
        if v == 0 {
            zeroes += 1;
        } else if v == 1 {
            ones += 1;
        } else {
            return false;
        }
        if zeroes < ones {
            return false;
        }
    }
    zeroes == ones
}

/// Returns the number of balanced sequences of order `n` (the `n`-th Catalan number `C_n = C(2n, n) / (n + 1)`).
pub fn bal_seq_enum(n: usize) -> Result<u64, CombinError> {
    if n == 0 {
        return Ok(1);
    }
    let c = binom_checked((2 * n) as i64, n as i64)?;
    Ok(c / ((n as u64) + 1))
}

/// Computes the 0-based lexicographical rank of a balanced sequence `t` of order `n`.
pub fn bal_seq_rank(t: &[i64], n: usize) -> Result<u64, CombinError> {
    if !bal_seq_check(t, n) {
        return Err(CombinError::InvalidArgument("illegal balanced sequence"));
    }
    let mut y = 0usize;
    let mut rank = 0u64;
    for x in 1..(2 * n) {
        if t[x - 1] == 0 {
            y += 1;
        } else {
            let mxy = mountain(n, x, y + 1)?;
            rank += mxy;
            y -= 1;
        }
    }
    Ok(rank)
}

/// Unranks a 0-based lexicographical rank into a balanced sequence of length `2n`.
pub fn bal_seq_unrank(rank: u64, n: usize) -> Result<Vec<i64>, CombinError> {
    if n < 1 {
        return Err(CombinError::InvalidArgument("n must be >= 1"));
    }
    let total = bal_seq_enum(n)?;
    if rank >= total {
        return Err(CombinError::RankOutOfBounds { rank, total });
    }
    let mut t = vec![0i64; 2 * n];
    let mut y = 0usize;
    let mut low = 0u64;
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

/// Computes the lexicographical successor of a balanced sequence of length `2n` and its rank.
///
/// Passing `rank == -1` initializes to `[0, ..., 0, 1, ..., 1]` at rank `0`.
pub fn bal_seq_successor(t: &[i64], n: usize, rank: i64) -> Result<(Vec<i64>, u64), CombinError> {
    if n < 1 {
        return Err(CombinError::InvalidArgument("n must be >= 1"));
    }
    let init_seq = || {
        let mut s = vec![0i64; 2 * n];
        s[n..].fill(1);
        (s, 0u64)
    };
    if rank == -1 {
        return Ok(init_seq());
    }
    if !bal_seq_check(t, n) {
        return Err(CombinError::InvalidArgument("illegal balanced sequence"));
    }
    let mut next = t.to_vec();
    let mut slot = 0usize;
    let mut slot_index = 0usize;
    let mut slot_ones = 0usize;
    let mut open = 0usize;
    let mut open_index = 0usize;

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
    for _ in (open + 1)..=n {
        j += 1;
        next[j - 1] = 0;
    }
    next[j..].fill(1);
    Ok((next, (rank as u64) + 1))
}
