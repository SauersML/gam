// Split from the original oversized module; keep included in order.
include!("smooth/prelude.rs");

mod coefficient_transforms;

mod error;

pub mod input_standardization;

pub mod shape_constraints;

pub mod penalty_priors;
pub use penalty_priors::{CoefficientGroupSpec, CoefficientSelector, RealizedCoefficientGroups};

include!("smooth/term_specs.rs");

// The measure-jet term's outer-ψ plumbing, carved out of `term_specs.rs` and
// included immediately after it so every path it exposes is unchanged. It is
// one contract with one invariant — the ψ coordinate ORDER — spread over five
// functions that must agree coordinate-for-coordinate; see its own header.
include!("smooth/measure_jet_psi.rs");

/// Exhaustive coordinate-scale laws for every smooth-basis constructor.
///
/// Kept next to the term specification rather than in an individual basis
/// implementation: wrappers and tensor products are basis trees, so only the
/// specification layer can state (and validate) the complete composed law.
mod scale_contract;
pub use scale_contract::{
    BasisCoordinateScaleAction, BasisDerivativeScaleLaw, BasisDesignScaleLaw,
    BasisNullGeometryScaleLaw, BasisPenaltyScaleLaw, BasisScaleContract, BasisScaleFamily,
    DimensionfulBasisParameter, DimensionfulParameterScale,
};

pub mod structure_analysis;
use self::structure_analysis::smooth_has_frozen_identifiability;
pub(crate) use self::structure_analysis::SmoothStructureAnalysis;
pub use self::structure_analysis::smooth_term_feature_cols;
pub(crate) use self::structure_analysis::analyze_smooth_ownership;

// The advisories that read the structure `structure_analysis` computes. They
// lived in `gam-cli` with no counterpart on any other surface, so a smooth
// silently residualized against an overlapping linear term was announced to a
// CLI user and to nobody else (#2470, SPEC line 10). Only the aggregator is
// public: the per-shape collectors have no caller outside the module, and an
// unreferenced `pub` item in this workspace reads as live code.
mod structure_warnings;
pub use self::structure_warnings::collect_smooth_structure_warnings;

// Term-collection design construction (#1521), relocated DOWN from gam-models
// `fit_orchestration/drivers/design_construction.rs`. The staying gam-models
// drivers reach these entry points through their `use gam_terms::smooth::*`
// glob, among them `build_term_collection_design` (public API), the
// policy-carrying builders the joint-build variants that stay in gam-models
// call, and `term_collection_has_anchored_bspline` (`spatial_optimization.rs`).
mod term_design;
pub(crate) use term_design::factor_by_level_slope_axes;
pub use term_design::{
    CollectionGaugedTerm, LocalTermRealization, RealizedCollectionGauge,
    TermCollectionDerivativeDesign,
    apply_smooth_transform_to_design,
    build_term_collection_derivative_design, build_term_collection_design,
    build_term_collection_prediction_design, build_term_prediction_columns,
    build_planned_term_collection_design_inner_with_policy,
    bspline_null_ridge_request, build_term_collection_design_with_policy,
    duchon_operator_penalty_request, frozen_term_collection_layout,
    orthogonality_relative_residual_for_design, place_term_in_collection_gauge,
    term_collection_has_anchored_bspline, term_collection_has_global_intercept,
    term_collection_has_nonzero_anchor,
};

// Spec→spec freezer relocated DOWN from gam-models `fit_orchestration/drivers/
// spatial_optimization.rs` (#1521). `freeze_term_collection_from_design` is the
// single canonical model-save freezer; its helper `freeze_smooth_basis_from_metadata`
// stays private. A legal gam-terms resident (pure gam-terms/gam-problem types) and
// a shared home the future family sub-crates can call without depending on gam-models.
mod adaptive_resolution;
pub use adaptive_resolution::{
    AdaptiveResolution, adaptive_refinement_can_nest, adaptive_resolution_of,
    adaptive_resolution_support, adaptive_resolution_width, apply_adaptive_resolution,
    realized_basis_nests, refined_adaptive_resolution, smooth_identification_rows,
    starting_resolution,
};

mod bspline_size;
pub use bspline_size::{WorkingData, needed_internal_knots};

mod design_freezing;
pub use design_freezing::freeze_term_collection_from_design;

mod point_derivative;
pub use point_derivative::DesignPointDerivative;

/// gam#2716: the κ search box is derived over the configuration the
/// constant-curvature basis evaluates (`data ∪ centers` for the chart gauge,
/// `data × centers` for the antipodal fold), not over `data` alone.
#[cfg(test)]
mod constant_curvature_kappa_box_tests;

/// gam#2953: a term-local build's renormalization re-filter hands back its
/// penalty builder's numbering, so a trial that drops a block ahead of an
/// active one still aligns to the cached topology.
#[cfg(test)]
mod penalty_numbering_2953_tests;
