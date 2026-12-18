//! The flexible row at its two timepoints.
//!
//! - [`flex_row`]: the row's value and derivatives over the nodes of its calibration, and in
//!   [`flex_row::trace`] its fourth ones against one fixed matrix.
//! - [`flex_value`]: the row's value alone.

use super::*;

pub(crate) mod flex_row;
mod flex_value;
#[cfg(test)]
mod law_node_tests;
