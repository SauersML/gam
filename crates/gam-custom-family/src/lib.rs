//! Fits of models with several blocks of coefficients that one likelihood couples: the parameters of
//! a distribution, a baseline hazard beside its covariates, the classes of a multinomial.
//!
//! A model implements [`CustomFamily`], which lives in `gam-problem`, and calls
//! [`fit_custom_family`]. A fit has two levels.
//!
//! **Coefficients.** At given smoothing strengths, a trust-region Newton method on all blocks at once
//! finds a minimum of `−ℓ(β) + ½βᵀS_λβ − Φ(β)` under the blocks' linear constraints.
//! - `inner_blockwise_fit`: the start, the solve and its certificate.
//! - `face_model`, `whitened_spectrum`: the Newton model on the active constraints and its exact step.
//! - `joint_newton`: the joint Hessian, its drifts and the rounding of the objective.
//! - `block_states`, `penalty_roots`: predictors, constraints and penalties of the blocks.
//! - `jeffreys`, `jeffreys_arming`: the prior `Φ`, and the evidence on which a fit takes it.
//!
//! **Strengths and hyperparameters.** The outer search minimizes the Laplace criterion at those minima.
//! - `outer_search`: where it starts, what it remembers, how it prices a point.
//! - `mode_selection`, `anchored_continuation`: which minimum counts where there are several.
//! - `penalty_labels`, `rho_domain`: its coordinates, and the interval it searches.
//! - `assembly`, `joint_derivatives`: the criterion with its gradient and Hessian.
//! - `psi_calculus`, `psi_design`, `psi_hyper`: the same in the hyperparameters of the designs.
//! - `jeffreys_calculus`: the prior's share of all of these.
//!
//! **The result.** `fit` is the way in, `fit_result` and `covariance` build what comes out, and
//! `held_average` averages fits over a direction the data leave open. [`identifiability`] reduces
//! the blocks to the coefficients the data identify, before anything is solved.

pub(crate) use gam_problem::{bail_dim_custom, bail_invalid_estim};

pub(crate) use gam_solve::estimate::reml::penalty_logdet::PenaltyPseudologdet;
pub(crate) use gam_solve::estimate::reml::{HyperPenaltyDerivative, PenaltyMotion};
pub(crate) use gam_solve::estimate::reml::reml_outer_engine::{
    ActiveConstraintTangentGeometry,
    CompositeHyperOperator,
    DispersionHandling,
    ExactJeffreysTerm,
    HessianDerivativeProvider,
    HessianFactorization,
    InnerModeFold,
    ModeResponseMotion,
    ModeResponseRhsCorrectionFn,
    PairResponse,
    PenalizedCurvature,
    PenaltyLogdetDerivs,
    PenaltySubspaceTrace,
    VolumeAtMode,
    active_constraint_tangent_geometry,
    factor_penalized_curvature,
    positive_eigenvalue_threshold,
};
pub(crate) use gam_solve::model_types::{
    ActiveLinearConstraintBlock,
    FitGeometry,
    ProjectedKktResidual,
};

pub(crate) use faer::Side;
pub(crate) use gam_linalg::faer_ndarray::FaerEigh;
pub(crate) use gam_linalg::matrix::{DesignMatrix, LinearOperator, symmetrize_in_place};
pub(crate) use ndarray::{Array1, Array2, ArrayView1, ArrayViewMut1, s};
pub(crate) use std::sync::atomic::{AtomicUsize, Ordering};
pub(crate) use std::sync::{Arc, Mutex, OnceLock};

pub(crate) use gam_problem::custom_family::*;
pub(crate) use gam_problem::*;

// What a family's crate needs of the contract, by name. The globs above stay inside this crate.
pub use gam_problem::custom_family::{
    BlockwiseFitOptions,
    CoefficientModeRefusal,
    CustomFamily,
    FamilyEvaluation,
};
pub use gam_problem::{
    AdditiveBlockJacobian,
    BlockEffectiveJacobian,
    BlockWorkingSet,
    CustomFamilyBlockPsiDerivative,
    CustomFamilyHyperAxis,
    CustomFamilyHyperLayout,
    CustomFamilyPsiDerivativeOperator,
    FamilyLinearizationState,
    ParameterBlockSpec,
    ParameterBlockState,
    PenaltyMatrix,
    PenaltyRate,
    PsiDerivative,
    SharedCustomFamilyHyperLayout,
};

mod anchored_continuation;
mod assembly;
mod block_spec;
mod block_states;
mod covariance;
mod face_model;
mod fit;
mod fit_result;
mod held_average;
pub mod identifiability;
mod inner_blockwise_fit;
mod jeffreys;
mod jeffreys_arming;
mod jeffreys_calculus;
mod joint_derivatives;
mod joint_newton;
mod mode_average;
mod mode_selection;
mod outer_objective;
mod outer_search;
mod penalty_labels;
mod penalty_roots;
mod psi_calculus;
mod psi_design;
mod psi_hyper;
mod rho_domain;
mod warm_start;
mod whitened_spectrum;

// A glob keeps each item's own visibility.
pub(crate) use self::block_spec::custom_family_block_role;
pub use self::block_spec::validate_blockspecs;
pub(crate) use anchored_continuation::*;
pub use assembly::*;
pub(crate) use block_states::*;
pub(crate) use covariance::*;
// Public beside the glob above: what the families call, and the corrected law a fit carries.
pub use covariance::{
    LikelihoodQuadratic, OuterOptimum, SmoothingCorrected,
    projected_linear_constraint_stationarity_vector, smoothing_corrected,
};
pub use fit::*;
pub use fit_result::*;
pub use held_average::{HeldMode, average_of_held_modes, extent_along};
pub(crate) use inner_blockwise_fit::*;
pub use jeffreys_arming::{
    JeffreysArming, arm_on_evidence, fit_custom_family_arming_on_evidence,
    fit_custom_family_arming_on_evidence_with_rho_prior,
};
pub(crate) use jeffreys::*;
pub use jeffreys::{FittedJeffreysPrior, build_joint_jeffreys_subspace, unpenalized_directions};
pub use jeffreys_calculus::*;
pub use joint_derivatives::*;
pub use joint_newton::*;
pub(crate) use mode_average::HeldFits;
pub use mode_average::{ModeLine, end_of_the_search};
pub(crate) use mode_selection::*;
pub(crate) use outer_objective::*;
pub(crate) use outer_search::*;
pub(crate) use penalty_labels::*;
pub use penalty_roots::BlockPenaltyRoots;
pub(crate) use penalty_roots::*;
pub use self::psi_design::*;
pub use psi_calculus::*;
pub use psi_hyper::*;
pub use rho_domain::*;
pub use warm_start::*;

#[cfg(test)]
mod jeffreys_arming_979_tests;
#[cfg(test)]
mod certificate_1b_2954_tests;
#[cfg(test)]
mod soft_rho_guard_floor_2629_tests;
#[cfg(test)]
mod test_support;
#[cfg(test)]
mod tests;
