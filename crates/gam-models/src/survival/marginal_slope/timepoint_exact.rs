//! The flexible row at its two timepoints.
//!
//! - [`flex_index`]: the row's index, and its calibration as one sum over nodes.
//! - [`flex_row`]: the row's value and derivatives over those nodes, and in
//!   [`flex_row::trace`] its fourth ones against one fixed matrix.

use super::*;

pub(crate) mod flex_index;
pub(crate) mod flex_row;
#[cfg(test)]
mod law_node_tests;
