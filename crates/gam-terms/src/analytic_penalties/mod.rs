//! Penalties on latent coordinates, each with closed-form derivatives.
//!
//! A latent fit places every observation at a point `t` and adds these penalties to its
//! criterion to fix the gauge of `t` or to select its dimension. A penalty implements
//! [`AnalyticPenalty`]: its value, its gradient and Hessian-vector product in `t`, and its
//! gradient in the coordinates `ρ` it owns. The registry joins those coordinates to the
//! smoothing parameters of the fit, in the order of the penalties.
//!
//! | Penalty | Favours | Coordinates owned |
//! |---|---|---|
//! | [`ARDPenalty`] | few active axes | one log precision per axis |
//! | [`SparsityPenalty`] | few non-zero values (smoothed L¹, Hoyer or log) | strength and smoothing, smoothed L¹ only |
//! | [`ScadMcpPenalty`] | few non-zero values, without shrinking large ones | strength |
//! | [`BlockSparsityPenalty`] | few active groups of axes | strength |
//! | [`NuclearNormPenalty`] | low rank | strength |
//! | [`TotalVariationPenalty`] | piecewise constant rows | strength |
//! | [`ShapeMonotonicityPenalty`] | rows that rise, or fall, in order | strength |
//! | [`OrthogonalityPenalty`] | orthonormal axes | strength |
//! | [`BlockOrthogonalityPenalty`] | groups of axes orthogonal to each other | strength |
//! | [`RowPrecisionPriorPenalty`] | rows near zero, with one stated precision matrix each | strength |
//! | [`ParametricRowPrecisionPriorPenalty`] | rows near zero, with a precision learned from auxiliary columns | the precision map, strength |
//! | [`IvaeRidgeMeanGauge`] | axes that a ridge fit on auxiliary columns explains | strength |
//!
//! A strength is fixed at the stated weight unless the caller asks to learn it. A value is
//! `−log p(t | λ)` only up to the normalizer `log Z(λ)`, and without that term the criterion
//! has no interior optimum in `λ`: [`SparsityPenalty`] refuses to learn an axis whose
//! normalizer it cannot form (#4291).

pub(crate) use faer::Side;
pub(crate) use gam_linalg::faer_ndarray::{FaerEigh, FaerSvd};
pub(crate) use ndarray::{Array1, Array2, Array3, ArrayView1, ArrayView2};
pub(crate) use std::sync::Arc;

#[macro_use]
mod penalty_trait;

mod ard;
mod block_sparsity;
mod manifest;
mod nuclear_norm;
mod orthogonality;
mod registry;
mod row_precision;
mod scad_mcp;
mod smoothed_laplace_partition;
mod sparsity;
mod total_variation;

pub use ard::*;
pub use block_sparsity::*;
pub use manifest::PenaltyManifest;
pub use nuclear_norm::*;
pub use orthogonality::*;
pub use penalty_trait::*;
pub use registry::*;
pub use row_precision::*;
pub use scad_mcp::*;
pub use smoothed_laplace_partition::*;
pub use sparsity::*;
pub use total_variation::*;

#[cfg(test)]
mod tests;
