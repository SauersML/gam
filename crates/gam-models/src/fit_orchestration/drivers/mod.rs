// The fit-orchestration drivers. Each file is `include!`d into this one flat module, so
// they share the imports below and name each other's items without a path.
use crate::fit_orchestration::FitFailure;
use gam_terms::basis::{
    BasisError, BasisMetadata, BasisPsiDerivativeResult, BasisPsiSecondDerivativeResult,
    BasisWorkspace, CenterStrategy, FixedRowSpaceProjector, MaternIdentifiability,
    build_constant_curvature_basis_kappa_derivatives,
    build_matern_basis_log_kappa_aniso_derivatives, build_matern_basis_log_kappa_derivatives,
};

use gam_custom_family::{
    BlockEffectiveJacobian, BlockWorkingSet, BlockwiseFitOptions, CustomFamily, FamilyEvaluation,
    FamilyLinearizationState, JeffreysArming, ParameterBlockSpec, ParameterBlockState,
    fit_custom_family, fit_custom_family_arming_on_evidence,
};

use gam_solve::estimate::{
    EstimationError, ExternalOptimOptions, FitInference, FitOptions, UnifiedFitResult,
    UnifiedFitResultParts, fit_gamwith_heuristic_log_lambdas,
};

use gam_solve::constrained_posterior::ConstrainedPosteriorGeometry;
use gam_solve::estimate::reml::DirectionalHyperParam;

// The families and the Python bindings name it by this path.
pub use gam_terms::smooth::freeze_term_collection_from_design;

use gam_solve::mixture_link::logit_inverse_link_jet5;

use gam_linalg::faer_ndarray::{fast_atb, fast_atv};

use gam_linalg::matrix::{DesignBlock, DesignMatrix, SymmetricMatrix};

use gam_problem::{InverseLink, LikelihoodSpec, ResponseFamily, StandardLink};

use gam_terms::smooth::*;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, s};

use std::ops::Range;
use std::sync::Arc;

#[derive(Clone)]
pub struct FittedTermCollection {
    pub fit: UnifiedFitResult,
    pub design: TermCollectionDesign,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SpatialLengthScaleOptimizationTiming {
    pub log_kappa_dim: usize,
    pub cost_calls: usize,
    pub cost_total_s: f64,
    pub eval_calls: usize,
    pub eval_total_s: f64,
    pub design_revision_delta: u64,
    pub optim_total_s: f64,
}

#[derive(Clone)]
pub struct FittedTermCollectionWithSpec {
    pub fit: UnifiedFitResult,
    pub design: TermCollectionDesign,
    pub resolvedspec: TermCollectionSpec,
    pub kappa_timing: Option<SpatialLengthScaleOptimizationTiming>,
}

include!("design_construction.rs");
// Coefficients held between two bounds: the family they are fitted with and the fit itself.
include!("bounded.rs");
include!("spatial_optimization.rs");
// The criterion of a constant-curvature smooth in its curvature and the log of its range: the
// derivatives, and the search over both.
include!("constant_curvature_kappa_jet.rs");
include!("constant_curvature_profile.rs");
include!("constant_curvature_profile_tests.rs");
// Whether each smooth's basis is large enough (#2774): the enrichment it is tested against and the
// advisory of a term that fails.
include!("basis_adequacy.rs");

include!("iso_kappa_reml_gradient_fd_tests.rs");
include!("spatial_realizer_chart_2760_tests.rs");
include!("spatial_aniso_psi_layout_2760_tests.rs");
include!("spatial_length_scale_monotone_tests.rs");
include!("term_fixtures.rs");
include!("spatial_search_tests.rs");
include!("bounded_coefficient_tests.rs");
include!("bounded_beside_constraints_tests.rs");
include!("n_block_realization_refusal_2953_tests.rs");
