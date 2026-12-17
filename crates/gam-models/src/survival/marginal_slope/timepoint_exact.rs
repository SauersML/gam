//! The flexible row at its two timepoints.
//!
//! - [`flex_index`]: the row's index, and its calibration as one sum over nodes.
//! - [`partition`]: a timepoint's cells with their moments and fixed partials, or a declared
//!   law's nodes.
//! - [`flex_jet`]: the row program over them, and its expansion in the primaries.

use super::*;

pub(crate) mod flex_index;
pub(crate) mod flex_jet;
#[cfg(test)]
mod law_node_tests;
mod partition;
