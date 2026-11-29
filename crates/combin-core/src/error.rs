//! Error types for combinatorial operations in `combin-core`.

use std::fmt;

/// Canonical error type returned by `combin-core` routines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CombinError {
    /// Input parameter or sequence violates a domain precondition.
    InvalidArgument(&'static str),
    /// Integer rank exceeds the cardinality of the combinatorial family.
    RankOutOfBounds { rank: u64, total: u64 },
    /// Exact result exceeds the fixed-width integer representation (`u64`).
    Overflow(&'static str),
}

impl fmt::Display for CombinError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(msg) => write!(f, "{msg}"),
            Self::RankOutOfBounds { rank, total } => {
                write!(f, "illegal rank {rank} (expected 0 <= rank < {total})")
            }
            Self::Overflow(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for CombinError {}
