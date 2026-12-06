//! Bijective pairing functions and 2D Morton (Z-order) space-filling curves on `N^2 <-> N`.
//!
//! Includes:
//! - **Cantor pairing** (`cantor_rank*`, `cantor_unrank*`): Diagonal triangular traversal.
//! - **Szudzik pairing** (`szudzik_rank*`, `szudzik_unrank*`): Max-square shell traversal.
//! - **Rosenberg-Strong pairing** (`rosenberg_strong_rank*`, `rosenberg_strong_unrank*`): Continuous max-square L-shell traversal.
//! - **2D Morton / Z-order curve** (`morton_rank*`, `morton_unrank*`): Bit-interleaving quadtree traversal.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::error::CombinError;
use crate::{rank_rows, unrank_rows};

#[inline]
const fn part1by1(n: u32) -> u64 {
    let mut x = n as u64;
    x = (x | (x << 16)) & 0x0000_FFFF_0000_FFFF;
    x = (x | (x << 8)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x << 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x << 2)) & 0x3333_3333_3333_3333;
    x = (x | (x << 1)) & 0x5555_5555_5555_5555;
    x
}

#[inline]
const fn compact1by1(mut x: u64) -> u32 {
    x &= 0x5555_5555_5555_5555;
    x = (x | (x >> 1)) & 0x3333_3333_3333_3333;
    x = (x | (x >> 2)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x >> 4)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x >> 8)) & 0x0000_FFFF_0000_FFFF;
    x = (x | (x >> 16)) & 0x0000_0000_FFFF_FFFF;
    x as u32
}

fn rank_pairs(
    pairs: ArrayView2<'_, i64>,
    f: impl Fn(i64, i64) -> Result<u64, CombinError>,
) -> Result<Array1<u64>, CombinError> {
    if pairs.ncols() != 2 {
        return Err(CombinError::InvalidArgument("pairs must have shape (m, 2)"));
    }
    rank_rows(pairs, |row| f(row[0], row[1]))
}

fn unrank_pairs(ranks: ArrayView1<'_, u64>, f: impl Fn(u64) -> (i64, i64)) -> Array2<i64> {
    unrank_rows(ranks, 2, |r, mut row| {
        let (x, y) = f(r);
        row[0] = x;
        row[1] = y;
    })
}

/// Checks whether a 2D `(m, 2)` array of `(x, y)` coordinate pairs is valid for the given pairing scheme.
pub fn pair_check(pairs: ArrayView2<'_, i64>, is_morton: bool) -> bool {
    let (m, k) = pairs.dim();
    let max_c = if is_morton { u32::MAX as i64 } else { i64::MAX };
    m > 0 && k == 2 && pairs.iter().all(|&v| v >= 0 && v <= max_c)
}

/// Computes Cantor's pairing rank for a single non-negative integer pair `(x, y)`.
#[inline]
pub fn cantor_rank_scalar(x: i64, y: i64) -> Result<u64, CombinError> {
    if x < 0 || y < 0 {
        return Err(CombinError::InvalidArgument(
            "pairing coordinates must be non-negative",
        ));
    }
    let (xu, yu) = (x as u128, y as u128);
    let s = xu + yu;
    u64::try_from((s * (s + 1)) / 2 + yu)
        .map_err(|_| CombinError::Overflow("Cantor rank exceeds u64 range"))
}

/// Unranks a 0-based Cantor rank `r` into its unique non-negative pair `(x, y)`.
#[inline]
pub fn cantor_unrank_scalar(r: u64) -> (i64, i64) {
    let r128 = r as u128;
    let w = ((8 * r128 + 1).isqrt() - 1) / 2;
    let y = r128 - (w * (w + 1)) / 2;
    ((w - y) as i64, y as i64)
}

/// Batch-ranks `m` pairs `(x_i, y_i)` from an `(m, 2)` 2D view using Cantor's pairing function.
pub fn cantor_rank(pairs: ArrayView2<'_, i64>) -> Result<Array1<u64>, CombinError> {
    rank_pairs(pairs, cantor_rank_scalar)
}

/// Batch-unranks `ranks` into an `(m, 2)` 2D array using Cantor's pairing function.
pub fn cantor_unrank(ranks: ArrayView1<'_, u64>) -> Array2<i64> {
    unrank_pairs(ranks, cantor_unrank_scalar)
}

/// Computes Szudzik's pairing rank for a single non-negative integer pair `(x, y)`.
#[inline]
pub fn szudzik_rank_scalar(x: i64, y: i64) -> Result<u64, CombinError> {
    if x < 0 || y < 0 {
        return Err(CombinError::InvalidArgument(
            "pairing coordinates must be non-negative",
        ));
    }
    let (xu, yu) = (x as u128, y as u128);
    let r = if xu >= yu {
        xu * xu + xu + yu
    } else {
        yu * yu + xu
    };
    u64::try_from(r).map_err(|_| CombinError::Overflow("Szudzik rank exceeds u64 range"))
}

/// Unranks a 0-based Szudzik rank `r` into its unique non-negative pair `(x, y)`.
#[inline]
pub fn szudzik_unrank_scalar(r: u64) -> (i64, i64) {
    let r128 = r as u128;
    let q = r128.isqrt();
    let rem = r128 - q * q;
    if rem < q {
        (rem as i64, q as i64)
    } else {
        (q as i64, (rem - q) as i64)
    }
}

/// Batch-ranks `m` pairs `(x_i, y_i)` from an `(m, 2)` 2D view using Szudzik's pairing function.
pub fn szudzik_rank(pairs: ArrayView2<'_, i64>) -> Result<Array1<u64>, CombinError> {
    rank_pairs(pairs, szudzik_rank_scalar)
}

/// Batch-unranks `ranks` into an `(m, 2)` 2D array using Szudzik's pairing function.
pub fn szudzik_unrank(ranks: ArrayView1<'_, u64>) -> Array2<i64> {
    unrank_pairs(ranks, szudzik_unrank_scalar)
}

/// Computes the Rosenberg-Strong pairing rank for a single non-negative integer pair `(x, y)`.
#[inline]
pub fn rosenberg_strong_rank_scalar(x: i64, y: i64) -> Result<u64, CombinError> {
    if x < 0 || y < 0 {
        return Err(CombinError::InvalidArgument(
            "pairing coordinates must be non-negative",
        ));
    }
    let (xu, yu) = (x as u128, y as u128);
    let m = xu.max(yu);
    u64::try_from(m * m + m + xu - yu)
        .map_err(|_| CombinError::Overflow("Rosenberg-Strong rank exceeds u64 range"))
}

/// Unranks a 0-based Rosenberg-Strong rank `r` into its unique non-negative pair `(x, y)`.
#[inline]
pub fn rosenberg_strong_unrank_scalar(r: u64) -> (i64, i64) {
    let r128 = r as u128;
    let m = r128.isqrt();
    let d = r128 - m * m;
    if d < m {
        (d as i64, m as i64)
    } else {
        (m as i64, (2 * m - d) as i64)
    }
}

/// Batch-ranks `m` pairs `(x_i, y_i)` using the Rosenberg-Strong pairing function.
pub fn rosenberg_strong_rank(pairs: ArrayView2<'_, i64>) -> Result<Array1<u64>, CombinError> {
    rank_pairs(pairs, rosenberg_strong_rank_scalar)
}

/// Batch-unranks `ranks` into an `(m, 2)` 2D array using the Rosenberg-Strong pairing function.
pub fn rosenberg_strong_unrank(ranks: ArrayView1<'_, u64>) -> Array2<i64> {
    unrank_pairs(ranks, rosenberg_strong_unrank_scalar)
}

/// Computes the 64-bit 2D Morton code (Z-order rank) by interleaving the bits of `x` (even bits)
/// and `y` (odd bits).
#[inline]
pub fn morton_rank_scalar(x: i64, y: i64) -> Result<u64, CombinError> {
    if x < 0 || y < 0 {
        return Err(CombinError::InvalidArgument(
            "Morton coordinates must be non-negative",
        ));
    }
    let xu = u32::try_from(x)
        .map_err(|_| CombinError::Overflow("Morton 2D coordinate exceeds u32 range (2^32 - 1)"))?;
    let yu = u32::try_from(y)
        .map_err(|_| CombinError::Overflow("Morton 2D coordinate exceeds u32 range (2^32 - 1)"))?;
    Ok(part1by1(xu) | (part1by1(yu) << 1))
}

/// Decodes a 64-bit 2D Morton code (Z-order rank) back into its 32-bit coordinates `(x, y)`.
#[inline]
pub fn morton_unrank_scalar(z: u64) -> (i64, i64) {
    (compact1by1(z) as i64, compact1by1(z >> 1) as i64)
}

/// Batch-encodes `m` 2D coordinate pairs `(x_i, y_i)` into 64-bit Morton codes.
pub fn morton_rank(pairs: ArrayView2<'_, i64>) -> Result<Array1<u64>, CombinError> {
    rank_pairs(pairs, morton_rank_scalar)
}

/// Pairing function or 2D space-filling curve family on `N^2 <-> N`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PairingMethod {
    /// Cantor's diagonal triangular pairing.
    Cantor,
    /// Szudzik's max-square shell pairing.
    Szudzik,
    /// Rosenberg-Strong continuous max-square L-shell pairing.
    RosenbergStrong,
    /// 2D Morton / Z-order bit-interleaving curve.
    Morton,
}

impl PairingMethod {
    /// Parses a pairing method identifier (`"cantor"`, `"szudzik"`, `"rosenberg_strong"`, or `"morton"`).
    pub fn parse(name: &str) -> Result<Self, CombinError> {
        match name {
            "cantor" => Ok(Self::Cantor),
            "szudzik" => Ok(Self::Szudzik),
            "rosenberg_strong" => Ok(Self::RosenbergStrong),
            "morton" => Ok(Self::Morton),
            _ => Err(CombinError::InvalidArgument(
                "unknown pairing method (expected 'cantor', 'szudzik', 'rosenberg_strong', or 'morton')",
            )),
        }
    }
}

/// Batch-ranks `m` pairs `(x_i, y_i)` using the chosen pairing `method`.
pub fn pair_rank(
    pairs: ArrayView2<'_, i64>,
    method: PairingMethod,
) -> Result<Array1<u64>, CombinError> {
    match method {
        PairingMethod::Cantor => cantor_rank(pairs),
        PairingMethod::Szudzik => szudzik_rank(pairs),
        PairingMethod::RosenbergStrong => rosenberg_strong_rank(pairs),
        PairingMethod::Morton => morton_rank(pairs),
    }
}

/// Batch-unranks `ranks` into an `(m, 2)` coordinate array using the chosen pairing `method`.
pub fn pair_unrank(ranks: ArrayView1<'_, u64>, method: PairingMethod) -> Array2<i64> {
    match method {
        PairingMethod::Cantor => cantor_unrank(ranks),
        PairingMethod::Szudzik => szudzik_unrank(ranks),
        PairingMethod::RosenbergStrong => rosenberg_strong_unrank(ranks),
        PairingMethod::Morton => morton_unrank(ranks),
    }
}

/// Computes the next 2D coordinate pair and rank along a pairing curve.
///
/// Passing `rank == -1` initializes to `[0, 0]` at rank `0`.
pub fn pair_successor(
    pair: &[i64],
    rank: i64,
    method: PairingMethod,
) -> Result<(Array1<i64>, u64), CombinError> {
    if rank == -1 {
        return Ok((Array1::zeros(2), 0));
    }
    if pair.len() != 2 {
        return Err(CombinError::InvalidArgument("illegal coordinate pair"));
    }
    let view = ArrayView2::from_shape((1, 2), pair)
        .map_err(|_| CombinError::InvalidArgument("illegal coordinate pair"))?;
    if !pair_check(view, method == PairingMethod::Morton) {
        return Err(CombinError::InvalidArgument("illegal coordinate pair"));
    }
    let curr_rank = if rank > 0 {
        rank as u64
    } else {
        pair_rank(view, method)?[0]
    };
    let next_rank = curr_rank
        .checked_add(1)
        .ok_or(CombinError::Overflow("pairing rank exceeds u64 range"))?;
    let (x, y) = match method {
        PairingMethod::Cantor => cantor_unrank_scalar(next_rank),
        PairingMethod::Szudzik => szudzik_unrank_scalar(next_rank),
        PairingMethod::RosenbergStrong => rosenberg_strong_unrank_scalar(next_rank),
        PairingMethod::Morton => morton_unrank_scalar(next_rank),
    };
    Ok((Array1::from_vec(vec![x, y]), next_rank))
}

/// Batch-decodes a 1D view of 64-bit Morton codes into an `(m, 2)` coordinate array.
pub fn morton_unrank(ranks: ArrayView1<'_, u64>) -> Array2<i64> {
    unrank_pairs(ranks, morton_unrank_scalar)
}
