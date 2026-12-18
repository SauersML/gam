//! Spline / spatial / spherical basis construction, penalties, and the
//! hyperparameter (`ψ`) derivative machinery that the smooth terms build on.
//!
//! The module is decomposed into single-concern submodules. Shared crate
//! imports live in [`prelude.rs`](prelude.rs) and are pulled into this module's
//! namespace; every submodule re-imports them (together with the sibling
//! re-exports below) through `use super::*`. The `pub use <module>::*`
//! re-exports flatten each concern back onto the `basis::` path so external
//! callers keep referring to e.g. `basis::CenterStrategy` regardless of which
//! submodule now owns the item.

// Crate-wide imports, shared by every submodule via `use super::*`.
include!("prelude.rs");

// ---- Manifold / geometric smooth specifications and kernels ----
mod constant_curvature_smooth;
mod cyclic;
mod sphere_centers;
mod sphere_kernels;
mod sphere_spec;

// ---- Scalar math primitives ----
mod polylog;

// ---- Core types, evaluation, planning, and the (ψ) derivative engine ----
mod bspline_build;
mod bspline_eval;
mod bspline_rows;
mod center_selection;
mod cubic_regression;
mod curve;
mod curve_penalties;
mod derivative_penalty;
mod duchon_kernel;
pub(crate) mod duchon_kernel_math;
mod duchon_psi_derivatives;
mod duchon_radial_profile;
mod duchon_thinplate;
mod fixed;
mod closed_duchon;
mod fixed_duchon;
mod fixed_row_space;
mod implicit_psi_derivative;
mod radial_pairs;
pub mod ispline_boundary;
pub mod ispline_ramp;
mod invariant_tie_break;
mod knots;
mod matern_kernel;
mod duchon_penalties;
mod matern_basis;
mod matern_operators;
mod normalized_penalty;
mod spatial_identifiability;
mod sphere_basis;
mod spline_eval_scalar;
mod streaming_design;
mod thin_plate_basis;
mod types;
mod workspace_cache;

pub mod radial_profile;

// ---- Flat re-exports: preserve the external `basis::X` path surface ----

pub use knots::{
    generate_full_knot_vector, generate_full_knot_vector_quantile, quantile_knot_support,
    quantile_knots,
};
pub(crate) use knots::{
    automatic_knot_vector, clamped_knot_vector_from_internal_positions, clamped_knots,
    select_cr_knots,
};

pub use constant_curvature_smooth::{
    ConstantCurvatureBasisSpec, ConstantCurvatureIdentifiability, ConstantCurvaturePsiJets,
    build_constant_curvature_basis, build_constant_curvature_basis_kappa_derivatives,
    build_constant_curvature_basis_psi_derivatives, constant_curvature_evaluated_scale_span,
    constant_curvature_kernel_matrix, constant_curvature_length_scale_bounds,
    constant_curvature_realized_centers, realized_constant_curvature_length_scale,
};

pub(crate) use constant_curvature_smooth::constant_curvature_chart_radius2;

pub use sphere_spec::{
    SphereMethod, SphereWahbaKernel, SphericalSplineBasisSpec, SphericalSplineIdentifiability,
};

pub(crate) use cyclic::cyclic_uniform_knot_vector;

// Concern modules: flatten each onto `basis::` so external paths are unchanged.
pub use bspline_build::*;
pub use bspline_eval::*;
pub(crate) use bspline_rows::{
    BandedRows, BsplineRows, PeriodicBsplineRows, ROWS_PER_TASK, matrix_by_rows,
};
pub(crate) use center_selection::*;
pub use cubic_regression::CubicRegressionBasis;
pub(crate) use cubic_regression::natural_cubic_chart;
pub use curve::CurveFunctions;
pub(crate) use curve_penalties::{CurvePenalties, with_placed_curve_ridge};
pub use derivative_penalty::*;
pub use duchon_kernel::*;
pub use duchon_kernel_math::*;
pub(crate) use duchon_radial_profile::*;
pub use duchon_psi_derivatives::*;
pub use duchon_thinplate::*;
pub use fixed::FixedBasis;
pub(crate) use closed_duchon::*;
pub use fixed_duchon::FixedDuchonBasis;
pub use fixed_row_space::*;
pub use implicit_psi_derivative::*;
pub(crate) use radial_pairs::*;
pub use ispline_boundary::*;
pub use ispline_ramp::*;
pub(crate) use matern_kernel::*;
pub use duchon_penalties::*;
pub use matern_basis::*;
pub(crate) use matern_operators::*;
pub(crate) use normalized_penalty::*;
pub(crate) use spatial_identifiability::*;
pub use sphere_basis::*;
pub use spline_eval_scalar::*;
pub use streaming_design::*;
pub use thin_plate_basis::*;
pub use types::*;
pub use workspace_cache::*;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod zz_measure_2445_tests;

#[cfg(test)]
mod zz_basis_is_capacity_determined_2684_tests;

#[cfg(test)]
mod zz_duchon_axis_psi_2735_tests;
