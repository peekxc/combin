//! `combin-core`: Fast, decoupled combinatorial enumeration, ranking, unranking,
//! successor generation, and structural validation kernels.

pub mod balseq;
pub mod combinations;
pub mod composition;
pub mod connectivity;
pub mod error;
pub mod graycode;
pub mod hashing;
pub mod pairing;
pub mod partition;
pub mod permutations;
pub mod product;
pub mod special;
pub mod tree;

pub use error::CombinError;
