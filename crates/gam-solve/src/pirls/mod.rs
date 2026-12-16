//! The penalized iteratively-reweighted-least-squares (P-IRLS) inner solver,
//! split by concern into real submodules. Each concern module pulls the shared
//! crate-level import surface and every sibling's items through a single
//! `use super::*;`, backed by the `pub(crate) use <mod>::*;` re-exports below —
//! reproducing the flat namespace the module historically shared, without any
//! line-cut `include!` fragments.

mod prelude;
pub use prelude::*;

// ── Concern modules ──────────────────────────────────────────────────────────
mod convergence;
mod curvature;
mod damping;
mod deviance;
mod dispersion;
mod edf;
mod family_state;
mod gam_working_model;
mod generic_edm;
mod glm_update;
mod log_link_working_state;
pub(crate) mod loop_driver;
mod low_rank;
mod newton_solve;
mod penalty;
mod pls_solver;
mod residuals;
mod reweight;
mod row_pass;
mod sparse_system;
mod state;
mod student_t;
mod working_model_trait;
mod workspace;

#[cfg(test)]
mod beta_logistic_saturated_row_2902_tests;
#[cfg(test)]
mod firth_noncanonical_curvature_2273_tests;
#[cfg(test)]
mod bernoulli_log_jet_3317_tests;
#[cfg(test)]
mod gaussian_row_log_free_tests;
#[cfg(test)]
mod negative_curvature_saddle_3318_tests;
#[cfg(test)]
mod residuals_tests;
#[cfg(test)]
mod sas_saturated_row_2733_tests;
#[cfg(test)]
mod sparse_fixed_ridge_2657_tests;
#[cfg(test)]
mod tests;

// ── Concern-module re-export glue ────────────────────────────────────────────
// Glob re-exports keep each newly-split concern module's items reachable from
// `super::*` inside its siblings (reproducing the flat namespace the file shared
// before the split). The pre-existing real submodules below keep their explicit
// named re-exports so their exact visibility — and crate-facing `pub` API — is
// preserved; globbing them too would double-import every name listed there.
pub use curvature::*;
pub use deviance::*;
pub(crate) use dispersion::*;
pub(crate) use family_state::*;
// The count-response contract is needed by `gam-inference`'s HMC entry
// points, which the `pub(crate)` glob above cannot reach; naming the two
// items explicitly is what keeps that crate from carrying its own copy. The
// reciprocal-link domain contract is shared the same way with the bounded
// coefficient path in `gam-models`, so both solvers step-halve on one rule.
pub use family_state::{
    certify_count_responses, require_reciprocal_link_domain, reciprocal_power_link,
    valid_count_response,
};
pub(crate) use gam_working_model::*;
pub(crate) use generic_edm::*;
pub(crate) use row_pass::*;
pub use glm_update::*;
pub use low_rank::*;
pub use newton_solve::*;
pub use residuals::*;
pub(crate) use sparse_system::*;
pub(crate) use student_t::*;
pub(crate) use working_model_trait::*;
pub use workspace::*;

// ── Pre-existing real-submodule re-exports (visibility preserved) ─────────────

use damping::{
    add_scaled_diagonal_to_upper_sparse, compute_lm_d2, update_scaled_diagonal_in_place,
};

pub(crate) use edf::StablePLSResult;

use edf::{
    calculate_edf_from_sparse_factor, calculate_edf_with_penalty,
    calculate_edfwithworkspace_from_factor, calculate_edfwithworkspace_with_penalty,
};

pub(crate) use penalty::PirlsPenalty;
use penalty::{WorkingCoordinateDesign, WorkingReparamTransform};

use pls_solver::solve_penalized_least_squares_implicit;

pub use pls_solver::{GaussianFixedCache, GaussianFrozenRows, SparseXtwxPrecomputed};
pub use sparse_system::{SparsePenalizedSystem, assemble_and_factor_sparse_penalized_system};

pub use reweight::{
    ExactNewtonDecrementEvidence, exact_newton_decrement_evidence, runworking_model_pirls,
};
#[cfg(target_os = "linux")]
pub(crate) use convergence::objective_rounding_band;
#[cfg(target_os = "linux")]
pub(crate) use reweight::{certify_observed_curvature, penalized_objective_value};

pub use state::{array1_l2_norm, penalized_gradient_natural_scale, relative_gradient_residual};

// Surface the `WorkingModel` trait (defined in the private `working_model_trait`
// module) at the `pirls` root so out-of-crate engine implementors (gam-models
// survival working models) can name and implement it.
pub use working_model_trait::WorkingModel;

pub use state::{
    ExportedLaplaceCurvature, FirthDiagnostics, HessianCurvatureKind,
    PirlsCoordinateFrame, PirlsLinearSolvePath, PirlsResult, PirlsStatus,
    WorkingModelIterationInfo, WorkingModelPirlsResult, WorkingState,
};

// loop_driver owns: default_beta_guess_external, solve_intercept_for_prevalence,
// assemble_pirls_result,
// PirlsProblem, PenaltyConfig, fit_model_for_fixed_rho,
// fit_model_for_fixed_rho_configured, PirlsConfig, make_reparam_operator,
// build_transformed_lower_bound_constraints*, build_transformed_linear_constraints*,
// merge_linear_constraints, sparse_from_denseview.
use loop_driver::assert_symmetric_tol;

pub(crate) use loop_driver::{fit_model_for_fixed_rho_configured, start_working_weights};

pub use loop_driver::{
    PenaltyConfig, PirlsConfig, PirlsProblem, fit_model_for_fixed_rho,
    nfree_skip_row_element_touches,
};

