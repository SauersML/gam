//! Exact piecewise-cubic timepoint integrals of the flexible rows: the cached partition of cells,
//! moment states and fixed partials ([`partition`]), the calibrated survival jets on it
//! ([`flex_jet`]), and the row's contracted third, fourth and fifth derivatives ([`contracted`]).

use super::*;

mod contracted;
pub(crate) mod flex_jet;
#[cfg(test)]
mod law_node_tests;
mod partition;
