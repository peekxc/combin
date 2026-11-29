//! Bijective pairing functions and 2D Morton (Z-order) space-filling curves on `N^2 <-> N`.
//!
//! Includes:
//! - **Cantor pairing** (`cantor_rank_*`, `cantor_unrank_*`): Diagonal triangular traversal.
//! - **Szudzik pairing** (`szudzik_rank_*`, `szudzik_unrank_*`): Max-square shell traversal.
//! - **Rosenberg-Strong pairing** (`rosenberg_strong_rank_*`, `rosenberg_strong_unrank_*`): Continuous max-square L-shell traversal.
//! - **2D Morton / Z-order curve** (`morton_rank_*`, `morton_unrank_*`): Bit-interleaving quadtree traversal.

use crate::error::CombinError;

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

fn rank_pairs_with(
    pairs: &[i64],
    m: usize,
    out: &mut [u64],
    f: impl Fn(i64, i64) -> Result<u64, CombinError>,
) -> Result<(), CombinError> {
    if pairs.len() != m * 2 || out.len() != m {
        return Err(CombinError::InvalidArgument(
            "pairs length must equal 2 * m and out length must equal m",
        ));
    }
    for (&[x, y], dst) in pairs.as_chunks::<2>().0.iter().zip(out.iter_mut()) {
        *dst = f(x, y)?;
    }
    Ok(())
}

fn unrank_pairs_with(
    ranks: &[u64],
    out: &mut [i64],
    f: impl Fn(u64) -> (i64, i64),
) -> Result<(), CombinError> {
    if out.len() != ranks.len() * 2 {
        return Err(CombinError::InvalidArgument(
            "out length must equal 2 * ranks.len()",
        ));
    }
    for (&r, dst) in ranks.iter().zip(out.as_chunks_mut::<2>().0.iter_mut()) {
        let (x, y) = f(r);
        dst[0] = x;
        dst[1] = y;
    }
    Ok(())
}

/// Checks whether a flat slice of `(x, y)` coordinate pairs is valid for the given pairing scheme.
pub fn pair_check(pairs_flat: &[i64], num_pairs: usize, is_morton: bool) -> bool {
    if num_pairs == 0 || pairs_flat.len() != num_pairs * 2 {
        return false;
    }
    if is_morton {
        let max_coord = u32::MAX as i64;
        pairs_flat.iter().all(|&v| v >= 0 && v <= max_coord)
    } else {
        pairs_flat.iter().all(|&v| v >= 0)
    }
}

/// Computes Cantor's pairing rank for a single non-negative integer pair `(x, y)`.
#[inline]
pub fn cantor_rank_scalar(x: i64, y: i64) -> Result<u64, CombinError> {
    if x < 0 || y < 0 {
        return Err(CombinError::InvalidArgument(
            "pairing coordinates must be non-negative",
        ));
    }
    let xu = x as u128;
    let yu = y as u128;
    let s = xu + yu;
    let r = (s * (s + 1)) / 2 + yu;
    u64::try_from(r).map_err(|_| CombinError::Overflow("Cantor rank exceeds u64 range"))
}

/// Unranks a 0-based Cantor rank `r` into its unique non-negative pair `(x, y)`.
#[inline]
pub fn cantor_unrank_scalar(r: u64) -> (i64, i64) {
    let r128 = r as u128;
    let w = ((8 * r128 + 1).isqrt() - 1) / 2;
    let t = (w * (w + 1)) / 2;
    let y = r128 - t;
    let x = w - y;
    (x as i64, y as i64)
}

/// Batch-ranks `m` pairs `(x_i, y_i)` from a flat `(m * 2)` buffer using Cantor's pairing function.
pub fn cantor_rank_into(pairs: &[i64], m: usize, out: &mut [u64]) -> Result<(), CombinError> {
    rank_pairs_with(pairs, m, out, cantor_rank_scalar)
}

/// Batch-unranks `ranks` into a flat `(ranks.len() * 2)` buffer using Cantor's pairing function.
pub fn cantor_unrank_into(ranks: &[u64], out: &mut [i64]) -> Result<(), CombinError> {
    unrank_pairs_with(ranks, out, cantor_unrank_scalar)
}

/// Computes Szudzik's pairing rank for a single non-negative integer pair `(x, y)`.
#[inline]
pub fn szudzik_rank_scalar(x: i64, y: i64) -> Result<u64, CombinError> {
    if x < 0 || y < 0 {
        return Err(CombinError::InvalidArgument(
            "pairing coordinates must be non-negative",
        ));
    }
    let xu = x as u128;
    let yu = y as u128;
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

/// Batch-ranks `m` pairs `(x_i, y_i)` from a flat `(m * 2)` buffer using Szudzik's pairing function.
pub fn szudzik_rank_into(pairs: &[i64], m: usize, out: &mut [u64]) -> Result<(), CombinError> {
    rank_pairs_with(pairs, m, out, szudzik_rank_scalar)
}

/// Batch-unranks `ranks` into a flat `(ranks.len() * 2)` buffer using Szudzik's pairing function.
pub fn szudzik_unrank_into(ranks: &[u64], out: &mut [i64]) -> Result<(), CombinError> {
    unrank_pairs_with(ranks, out, szudzik_unrank_scalar)
}

/// Computes the Rosenberg-Strong pairing rank for a single non-negative integer pair `(x, y)`.
#[inline]
pub fn rosenberg_strong_rank_scalar(x: i64, y: i64) -> Result<u64, CombinError> {
    if x < 0 || y < 0 {
        return Err(CombinError::InvalidArgument(
            "pairing coordinates must be non-negative",
        ));
    }
    let xu = x as u128;
    let yu = y as u128;
    let m = xu.max(yu);
    let r = m * m + m + xu - yu;
    u64::try_from(r).map_err(|_| CombinError::Overflow("Rosenberg-Strong rank exceeds u64 range"))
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
pub fn rosenberg_strong_rank_into(
    pairs: &[i64],
    m: usize,
    out: &mut [u64],
) -> Result<(), CombinError> {
    rank_pairs_with(pairs, m, out, rosenberg_strong_rank_scalar)
}

/// Batch-unranks `ranks` into a flat `(ranks.len() * 2)` buffer using the Rosenberg-Strong pairing function.
pub fn rosenberg_strong_unrank_into(ranks: &[u64], out: &mut [i64]) -> Result<(), CombinError> {
    unrank_pairs_with(ranks, out, rosenberg_strong_unrank_scalar)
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
    let x = compact1by1(z) as i64;
    let y = compact1by1(z >> 1) as i64;
    (x, y)
}

/// Batch-encodes `m` 2D coordinate pairs `(x_i, y_i)` into 64-bit Morton codes.
pub fn morton_rank_into(pairs: &[i64], m: usize, out: &mut [u64]) -> Result<(), CombinError> {
    rank_pairs_with(pairs, m, out, morton_rank_scalar)
}

/// Batch-decodes a slice of 64-bit Morton codes into a flat `(ranks.len() * 2)` coordinate buffer.
pub fn morton_unrank_into(ranks: &[u64], out: &mut [i64]) -> Result<(), CombinError> {
    unrank_pairs_with(ranks, out, morton_unrank_scalar)
}
