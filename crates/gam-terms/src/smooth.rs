// Split from the original oversized module; keep included in order.
include!("smooth/prelude.rs");

mod error;

pub mod input_standardization;

pub mod shape_constraints;

pub mod penalty_priors;

include!("smooth/term_specs.rs");

// The measure-jet term's outer-ψ plumbing, carved out of `term_specs.rs` and
// included immediately after it so every path it exposes is unchanged. It is
// one contract with one invariant — the ψ coordinate ORDER — spread over five
// functions that must agree coordinate-for-coordinate; see its own header.
include!("smooth/measure_jet_psi.rs");

mod factor_cells;
pub use factor_cells::{FrozenCells, RandomEffectBlock, RandomEffectTermSpec, build_random_effect_block};

mod euclidean_frame;
use euclidean_frame::standardize_euclidean_frame;

pub mod structure_analysis;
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

pub use self::shape_constraints::spline_mean_square;

mod term_design;
use term_design::chart_slot;
pub(crate) use term_design::{anchored_end_sets_the_level, factor_by_level_slope_axes};
pub use term_design::{
    TermCollectionDerivativeDesign,
    apply_smooth_transform_to_design,
    build_term_collection_derivative_design, build_term_collection_design,
    build_term_collection_prediction_design, build_term_prediction_columns,
    build_planned_term_collection_design,
    build_term_collection_design_with_policy, frozen_term_collection_layout,
    orthogonality_relative_residual_for_design, place_smooth_term,
    term_collection_has_global_intercept, term_collection_has_nonzero_anchor,
};

mod adaptive_resolution;
pub use adaptive_resolution::{
    AdaptiveResolution, adaptive_refinement_can_nest, adaptive_resolution_of,
    adaptive_resolution_support, adaptive_resolution_width, apply_adaptive_resolution,
    levels_of_one_smooth, realized_basis_nests, refined_adaptive_resolution, starting_bends,
    starting_resolution,
};

mod bspline_size;
pub use bspline_size::{NeededSizes, ScoredSize, WorkingData, needed_internal_knots};

mod size_score;
pub use size_score::{Scale, SmoothScore, smooth_score};

mod design_freezing;
pub use design_freezing::freeze_term_collection_from_design;

#[cfg(test)]
mod constant_curvature_kappa_box_tests;

/// gam#2953: a term-local build's renormalization re-filter hands back its
/// penalty builder's numbering, so a trial that drops a block ahead of an
/// active one still aligns to the cached topology.
#[cfg(test)]
mod penalty_numbering_2953_tests;
