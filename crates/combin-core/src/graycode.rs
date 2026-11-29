//! Binary reflected Gray codes on `n` bits.

use crate::error::CombinError;

/// Checks whether a slice represents a valid non-empty Gray-code bit pattern in `{0, 1}^n`.
pub fn gray_code_check(t: &[i64]) -> bool {
    !t.is_empty() && t.iter().all(|&b| b == 0 || b == 1)
}

/// Returns the number of `n`-bit Gray codes (`2^n`).
pub fn gray_code_count(n: usize) -> Result<u64, CombinError> {
    if n >= 64 {
        return Err(CombinError::Overflow(
            "n must be < 64 for u64 Gray code count",
        ));
    }
    Ok(1u64 << n)
}

/// Computes the 0-based rank of an `n`-bit binary reflected Gray code.
pub fn gray_code_rank(t: &[i64]) -> Result<u64, CombinError> {
    if !gray_code_check(t) {
        return Err(CombinError::InvalidArgument("illegal Gray vector"));
    }
    let n = t.len();
    if n >= 64 {
        return Err(CombinError::Overflow("n must be < 64"));
    }
    let mut rank = 0u64;
    let mut b = 0i64;
    for (idx, &bit) in t.iter().enumerate() {
        if bit != 0 {
            b = 1 - b;
        }
        if b == 1 {
            rank |= 1u64 << (n - 1 - idx);
        }
    }
    Ok(rank)
}

/// Unranks a 0-based rank into an `n`-bit binary reflected Gray code slice.
pub fn gray_code_unrank_into(rank: u64, n: usize, out: &mut [i64]) -> Result<(), CombinError> {
    if n < 1 {
        return Err(CombinError::InvalidArgument("n must be >= 1"));
    }
    let total = gray_code_count(n)?;
    if rank >= total {
        return Err(CombinError::RankOutOfBounds { rank, total });
    }
    if out.len() != n {
        return Err(CombinError::InvalidArgument(
            "output slice length must equal n",
        ));
    }
    let g = rank ^ (rank >> 1);
    for (i, dst) in out.iter_mut().enumerate() {
        let shift = n - 1 - i;
        *dst = ((g >> shift) & 1) as i64;
    }
    Ok(())
}

/// Computes the next `n`-bit Gray code in sequence and its 0-based rank.
///
/// Passing `rank == -1` initializes to the all-zeros vector at rank `0`.
pub fn gray_code_successor(t: &[i64], rank: i64) -> Result<(Vec<i64>, u64), CombinError> {
    let n = t.len();
    if n < 1 {
        return Err(CombinError::InvalidArgument("n must be >= 1"));
    }
    if rank == -1 {
        return Ok((vec![0i64; n], 0));
    }
    if !gray_code_check(t) {
        return Err(CombinError::InvalidArgument("illegal Gray vector"));
    }
    let mut a = t.to_vec();
    let weight: i64 = a.iter().sum();
    if weight % 2 == 0 {
        a[n - 1] ^= 1;
        return Ok((a, (rank as u64) + 1));
    }
    for i in (1..n).rev() {
        if a[i] == 1 {
            a[i - 1] ^= 1;
            return Ok((a, (rank as u64) + 1));
        }
    }
    Ok((vec![0i64; n], 0))
}
