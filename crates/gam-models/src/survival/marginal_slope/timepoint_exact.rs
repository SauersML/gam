//! The flexible row at its two timepoints.
//!
//! - [`partition`]: a timepoint's cells with their moments and fixed partials, or a declared
//!   law's nodes.
//! - [`flex_jet`]: the row program over them, and its expansion in the primaries.
//! - [`contracted`]: the entry points that choose between the flexible and the rigid program.

use super::*;

mod contracted;
pub(crate) mod flex_jet;
#[cfg(test)]
mod law_node_tests;
mod partition;
