//! Fingerprints of data and problem specifications: equal inputs give equal
//! keys, whatever memory layout they arrive in.

pub mod key;

pub use key::{Fingerprint, Fingerprinter};
