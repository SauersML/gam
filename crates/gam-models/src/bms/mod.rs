//! The Bernoulli marginal slope: `P(y | z, C) = Φ(α + b·z)`, where the slope `b` is a surface in the
//! covariates and `α` is anchored so that the risk averaged over the law of the score is the marginal index.
//!
//! - the law of the score: `latent_law` (what it can be), `law_decision` with `normal_screen` (which one a fit
//!   takes), `conditional_calibration` (its location and scale given the covariates), `estimated_latent_law`
//!   and `moving_law_rule` (finite laws from the data), `anchor_certificate` (what the closed form costs)
//! - the fit: `fit`, on the blocks of `block_specs`, with `install_flex` for the warps and `residual_repair`
//!   for residual columns
//! - the rows and their derivatives: `family`, `gradient_paths`, `hessian_paths`, `row_kernel`, `flex_row`
//!   and what they share

use crate::custom_family::{
    BlockEffectiveJacobian, BlockWorkingSet, BlockwiseFitOptions,
    CustomFamily, CustomFamilyWarmStart, EvalMode,
    ExactNewtonJointGradientEvaluation, ExactNewtonJointHessianWorkspace, FamilyEvaluation,
    FamilyLinearizationState, ParameterBlockSpec, ParameterBlockState, PenaltyMatrix,
};
use crate::inference::model::SavedLatentZNormalization;
use crate::inference::predict_io::FittedLatentScoreMap;
use crate::marginal_slope_shared::{
    LogFrailtyDerivative, probit_frailty_scale, psi_derivative_location,
};
use crate::model_types::UnifiedFitResult;
use crate::parameter_block::ParameterBlockInput;
use crate::probability::{
    chi_square_sf, fisher_snedecor_sf, normal_cdf, normal_logcdf, normal_pdf,
    normal_two_sided_probability,
    signed_probit_logcdf_and_mills_ratio, standard_normal_quantile,
};
use crate::row_kernel::{
    RowKernel, RowKernelHessianWorkspace, build_row_kernel_cache, row_kernel_gradient,
    row_kernel_hessian_dense, row_kernel_log_likelihood,
};
use crate::survival::lognormal_kernel::FrailtySpec;
use gam_linalg::matrix::{DesignMatrix, SymmetricMatrix};
use gam_problem::{
    ExactNewtonJointPsiSecondOrderTerms, ExactNewtonJointPsiTerms, ExactNewtonJointPsiWorkspace,
    HyperOperator, InverseLink, StandardLink, WigglePenaltyConfig,
};
use gam_solve::pirls::LinearInequalityConstraints;
use gam_terms::smooth::{TermCollectionDesign, TermCollectionSpec};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayViewMut1, s};
use rayon::iter::{IntoParallelIterator, IntoParallelRefIterator, ParallelIterator};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

mod alo_replay;
pub mod deviation_runtime;
mod saved_posterior;
pub use alo_replay::BernoulliMarginalSlopeSavedAloReplay;
pub(crate) use alo_replay::{
    BernoulliMarginalSlopeSavedRows, replay_saved_bernoulli_marginal_slope_alo,
};
pub use deviation_runtime::DeviationRuntime;
pub use moving_law_rule::{MovingLawArm, MovingLawArmScore, MovingLawCertificate};
pub use saved_posterior::BernoulliMarginalSlopePosterior;

#[derive(Clone, Debug)]
pub struct DeviationBlockConfig {
    pub degree: usize,
    pub num_internal_knots: usize,
    pub penalty_order: usize,
    pub penalty_orders: Vec<usize>,
    pub double_penalty: bool,
    pub monotonicity_eps: f64,
}

impl Default for DeviationBlockConfig {
    fn default() -> Self {
        WigglePenaltyConfig::cubic_triple_operator_default().into()
    }
}

impl From<WigglePenaltyConfig> for DeviationBlockConfig {
    fn from(cfg: WigglePenaltyConfig) -> Self {
        let penalty_order = *cfg.penalty_orders.iter().max().unwrap_or(&2);
        Self {
            degree: cfg.degree,
            num_internal_knots: cfg.num_internal_knots,
            penalty_order,
            penalty_orders: cfg.penalty_orders,
            double_penalty: cfg.double_penalty,
            monotonicity_eps: cfg.monotonicity_eps,
        }
    }
}

#[derive(Clone)]
pub(crate) struct DeviationPrepared {
    pub(crate) block: ParameterBlockInput,
    pub(crate) runtime: DeviationRuntime,
}

impl std::fmt::Debug for DeviationPrepared {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviationPrepared").finish_non_exhaustive()
    }
}

#[derive(Clone)]
pub struct BernoulliMarginalSlopeTermSpec {
    pub y: Array1<f64>,
    pub weights: Array1<f64>,
    pub z: Array1<f64>,
    pub base_link: InverseLink,
    pub marginalspec: TermCollectionSpec,
    pub slopespec: TermCollectionSpec,
    pub marginal_offset: Array1<f64>,
    pub slope_offset: Array1<f64>,
    /// GaussianShift frailty on the final probit index: U ~ N(0, σ²) added
    /// to the scalar argument of Φ.  This is exact because the sextic
    /// microcell kernel is preserved — the Gaussian-decoupling identity
    /// E[Φ(η + U)] = Φ(η / √(1+σ²)) rescales the index by 1/τ where
    /// τ = √(1+σ²), and every derivative chain rule factor is polynomial
    /// in τ, so all six kernel derivatives remain closed-form.
    ///
    /// **HazardMultiplier frailty is NOT supported in this family.**
    /// HazardMultiplier frailty + score_warp/linkwiggle cubic marginal-slope
    /// is not finite-state exact.  For hazard-multiplier frailty, use the
    /// standalone LatentCloglogBinomial / LatentSurvival families instead.
    pub frailty: FrailtySpec,
    pub score_warp: Option<DeviationBlockConfig>,
    pub link_dev: Option<DeviationBlockConfig>,
    /// The law of the latent score the intercept is anchored on.
    pub latent_measure: LatentMeasureSpec,
    /// Residual genetic repair block (gam#2924): `K` conditionally centred
    /// features entering the genetic drive with constant, ridge-shrunk
    /// coefficients, the anchor integrating the joint `(z, r)` law. `None` is
    /// the single-score family unchanged.
    pub residual: Option<residual_repair::ResidualRepairSpec>,
    /// A DECLARED finite law of the latent score (gam#2926): nodes and weights
    /// the intercept is anchored on as given, in place of anything
    /// `latent_measure` would estimate or check. The score is taken as supplied
    /// and the law is persisted as the fit's latent measure. `None` leaves the
    /// law to `latent_measure`.
    pub declared_latent_law: Option<EmpiricalZGrid>,
    /// The multistart's levels beside the derived start (gnomon#2359); `None`
    /// is the family's own set.
    pub outer_start_levels: Option<Vec<f64>>,
}

pub struct BernoulliMarginalSlopeFitResult {
    pub fit: UnifiedFitResult,
    pub marginalspec_resolved: TermCollectionSpec,
    pub slopespec_resolved: TermCollectionSpec,
    pub marginal_design: TermCollectionDesign,
    pub slope_design: TermCollectionDesign,
    pub baseline_marginal: f64,
    pub baseline_slope: f64,
    pub z_normalization: SavedLatentZNormalization,
    pub latent_measure: LatentMeasureKind,
    pub score_warp_runtime: Option<DeviationRuntime>,
    pub link_dev_runtime: Option<DeviationRuntime>,
    /// Learned or fixed Gaussian-shift frailty SD.  `None` = no frailty.
    pub gaussian_frailty_sd: Option<f64>,
    /// Structured warnings emitted during fit-time setup when a flex
    /// block was fully aliased by its anchor union and got dropped. The
    /// fit proceeds without the dropped block (its contribution to the
    /// joint design was numerically reproducible by the anchor span, so
    /// keeping it would leave the joint Hessian rank-deficient). Empty
    /// for fits where every flex block carried independent directions.
    pub cross_block_warnings: Vec<CrossBlockIdentifiabilityWarning>,
    /// Which latent law the fit consumed (gam#2926): the estimated law of the
    /// score (global or local by context), a declared finite law, the declared
    /// conditional location-scale law, or the declared Gaussian closed form.
    /// The law itself is [`Self::latent_measure`]. Persisted with the model.
    pub latent_law_consumed: LatentLawConsumed,
    /// Conditional location-scale calibration of the latent score (#905),
    /// `Some(_)` only under the declared `conditional-location-scale` law when
    /// its `E[z|C]`/`Var(z|C)` Rao test fired: the training z was then replaced
    /// in place by `ζ = (z − m(C))/√v(C)` (through the fitted latent score map,
    /// gam#3016) before any downstream consumer saw it, and the residual is
    /// anchored on its empirical law. Persisted so prediction rebuilds `a(C)` from
    /// the (reproducible) marginal design and applies the identical map.
    pub latent_z_conditional_calibration: Option<LatentZConditionalCalibration>,
    /// The latent score of each training row as the kernel consumed it: the raw
    /// score through the fitted score map (the saved normalisation, then the
    /// conditional calibration when one was minted). Under the conditional law
    /// a saved model returns these same values at these rows through
    /// `FittedModel::latent_conditional_residual` (gam#3016).
    pub latent_score: Array1<f64>,
    /// The fitted residual repair geometry (gam#2924) when a residual block was
    /// supplied: column names, the pooled joint `(z, r)` covariance, the
    /// conditional model when the pairwise gate escalated, and the centring
    /// p-values. The coefficients live in `fit.block_states[2]`.
    pub residual_repair: Option<residual_repair::ResidualRepairGeometry>,
}

/// The weighted mean `Σ w·v / W` and variance `Σ w·(v − mean)² / W` at the total weight `W`.
pub(crate) fn weighted_mean_and_variance(
    values: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    total_weight: f64,
) -> (f64, f64) {
    let mean = values.iter().zip(weights.iter()).map(|(&v, &w)| w * v).sum::<f64>() / total_weight;
    let variance = values
        .iter()
        .zip(weights.iter())
        .map(|(&v, &w)| w * (v - mean) * (v - mean))
        .sum::<f64>()
        / total_weight;
    (mean, variance)
}

// ---------------------------------------------------------------------------
// Cross-module constants — declared here so all submodules can reach them
// via `use super::*` without promoting implementation details to pub(crate).
// ---------------------------------------------------------------------------
pub(super) const BMS_ROW_PRIMARY_HESSIAN_TILE_ROWS: usize = 8192;
/// One row-primary Hessian cache takes at most this fraction of the stable
/// capacity, which leaves room for fragmentation, the workspace's other
/// allocations and the parallel build's scratch.
pub(super) const BMS_ROW_PRIMARY_HESSIAN_SINGLE_FRACTION_NUM: u64 = 1;
pub(super) const BMS_ROW_PRIMARY_HESSIAN_SINGLE_FRACTION_DEN: u64 = 4;
/// All live ones together take at most this fraction of the available memory, so
/// that two co-resident workspaces cannot consume it all.
pub(super) const BMS_ROW_PRIMARY_HESSIAN_GLOBAL_FRACTION_NUM: u64 = 1;
pub(super) const BMS_ROW_PRIMARY_HESSIAN_GLOBAL_FRACTION_DEN: u64 = 2;

// ---------------------------------------------------------------------------
// Submodule declarations
// ---------------------------------------------------------------------------
mod anchor_certificate;
pub(crate) mod block_specs;
mod conditional_calibration;
pub mod conditional_score_covariance;
pub(crate) mod estimated_latent_law;
pub(crate) mod exact_eval_cache;
mod expected_information;
pub(crate) mod family;
pub(crate) mod fit;
pub(crate) mod gradient_paths;
pub(crate) mod hessian_paths;
pub(crate) mod install_flex;
pub(crate) mod pilot_total_jacobian;
mod latent_law;
mod law_decision;
pub(crate) mod local_law_resolution;
pub(crate) mod moving_law_rule;
mod normal_screen;
pub mod residual_repair;
mod residual_repair_kernel;
pub(crate) mod row_kernel;
#[cfg(test)]
mod tests_residual_repair_laws;
#[cfg(test)]
mod tests {
    include!("../../../../tests/src_modules/misc/families_bms_identifiability_rigid_tests.rs");
    include!(
        "../../../../tests/src_modules/optimization/families_bms_joint_hessian_hvp_correction_tests.rs"
    );

    #[test]
    fn empirical_grid_constructor_preserves_canonical_node_order() {
        let grid = EmpiricalZGrid::new(
            vec![-2.0, 0.5, 1.0],
            vec![0.3, 0.5, 0.2],
            "sorted-grid invariant",
        )
        .expect("canonical sorted grid");
        assert_eq!(grid.nodes, vec![-2.0, 0.5, 1.0]);
        assert_eq!(grid.weights, vec![0.3, 0.5, 0.2]);
    }

    #[test]
    fn empirical_grid_constructor_rejects_noncanonical_node_order() {
        let err = EmpiricalZGrid::new(vec![0.0, -1.0], vec![0.5, 0.5], "sorted-grid invariant")
            .expect_err("constructed grids must already be canonical");
        assert!(err.contains("nodes must be sorted ascending"), "{err}");
    }

    #[test]
    fn robust_score_test_statistic_is_the_score_quadratic_form() {
        // s = 1.5, Ω̂ = 1 + 1 + 0.25 = 2.25, so D = s²/Ω̂ = 1 of 3 on one direction.
        // The leverages are 4/9, 4/9 and 1/9, so Σh(1 − h) = 16/27, a + b = 11/16
        // and the degrees of freedom are 11/24 and 11/12.
        let contributions = ndarray::array![[1.0], [1.0], [-0.5]];
        for (reference, expected) in [
            (super::ScoreReference::LargeSample, super::chi_square_sf(1.0, 1.0)),
            (
                super::ScoreReference::FreeSigns,
                super::fisher_snedecor_sf(1.0, 11.0 / 24.0, 11.0 / 12.0),
            ),
        ] {
            let p = super::robust_score_contributions_pvalue(&contributions, 1, reference)
                .expect("finite contributions")
                .expect("one usable direction");
            assert!((p - expected).abs() <= 1e-12 * expected, "{reference:?}: {p} vs {expected}");
        }
    }

    /// Contributions with no structure, different in every entry.
    fn waves(rows: usize, columns: usize) -> ndarray::Array2<f64> {
        ndarray::Array2::from_shape_fn((rows, columns), |(i, j)| {
            (1.7 * ((i + 1) * (j + 1)) as f64 + 0.3 * (i * i) as f64).sin()
        })
    }

    /// The reference law has the mean and the variance of `D` over all patterns
    /// of signs, enumerated.
    #[test]
    fn robust_score_test_reference_has_the_moments_of_all_sign_patterns() {
        let (rows, columns) = (9, 3);
        let contributions = waves(rows, columns);
        let omega = contributions.t().dot(&contributions);
        let (values, vectors) =
            gam_linalg::faer_ndarray::FaerEigh::eigh(&omega, faer::Side::Lower).expect("eigh");
        let basis = contributions.dot(&vectors) / values.mapv(f64::sqrt);
        let statistics: Vec<f64> = (0..1_u32 << rows)
            .map(|pattern| {
                let signs = ndarray::Array1::from_shape_fn(rows, |i| {
                    if (pattern >> i) & 1 == 1 { 1.0 } else { -1.0 }
                });
                basis.t().dot(&signs).iter().map(|v| v * v).sum::<f64>()
            })
            .collect();
        let count = statistics.len() as f64;
        let mean = statistics.iter().sum::<f64>() / count;
        let variance = statistics.iter().map(|d| (d - mean) * (d - mean)).sum::<f64>() / count;
        let spread = basis
            .rows()
            .into_iter()
            .map(|row| row.dot(&row) * (1.0 - row.dot(&row)))
            .sum::<f64>();
        let [explained, unexplained] = super::sign_symmetric_share_law(columns, rows, spread)
            .expect("nine rows on three directions");
        let (total, n) = (explained + unexplained, rows as f64);
        let law_mean = n * explained / total;
        let law_variance =
            n * n * explained * unexplained / (total * total * (0.5 * total + 1.0));
        assert!((law_mean - mean).abs() <= 1e-10 * mean, "{law_mean} vs {mean}");
        assert!(
            (law_variance - variance).abs() <= 1e-10 * variance,
            "{law_variance} vs {variance}"
        );
    }

    /// Twenty directions on forty rows, nearly all rows on one side: `D` is close
    /// to its largest value 40, where a chi-square with twenty degrees of freedom
    /// still has a tail of 0.005.
    #[test]
    fn robust_score_test_fires_with_two_rows_per_direction() {
        let mut contributions = waves(40, 20);
        contributions
            .column_mut(0)
            .mapv_inplace(|wave| 1.0 + 0.3 * wave);
        let p = super::robust_score_contributions_pvalue(&contributions, 1, super::ScoreReference::FreeSigns)
            .expect("finite contributions")
            .expect("twenty usable directions");
        assert!(p < super::AUTO_Z_CONDITIONAL_RAO_ALPHA, "p = {p}");
        assert!(crate::probability::chi_square_sf(40.0, 20.0) > super::AUTO_Z_CONDITIONAL_RAO_ALPHA);
    }

    /// With as many directions as rows `D = n` on any data: no test, not a finding.
    #[test]
    fn robust_score_test_with_as_many_directions_as_rows_is_no_test() {
        for columns in [6, 8] {
            let p = super::robust_score_contributions_pvalue(&waves(6, columns), 1, super::ScoreReference::FreeSigns)
                .expect("finite contributions");
            assert_eq!(p, None, "{columns} columns on 6 rows");
        }
    }

    #[test]
    fn robust_score_test_with_a_null_space_score_reports_p_one() {
        // The score is zero and Ω̂ = diag(4, 0) has rank 1: D = 0 is evidence of
        // no departure, p = 1, not a degenerate test.
        let contributions = ndarray::array![[1.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]];
        for reference in [super::ScoreReference::LargeSample, super::ScoreReference::FreeSigns] {
            let p = super::robust_score_contributions_pvalue(&contributions, 1, reference)
                .expect("finite contributions")
                .expect("one usable direction");
            assert_eq!(p, 1.0, "{reference:?}");
        }
    }

    #[test]
    fn robust_score_test_refuses_a_non_finite_score() {
        let contributions = ndarray::array![[1.0e300, 1.0], [1.0e300, -1.0]];
        let err = super::robust_score_contributions_pvalue(&contributions, 1, super::ScoreReference::FreeSigns)
            .expect_err("an overflowed meat is a numerical failure, not a degenerate test");
        assert!(err.contains("not finite"), "{err}");
    }
}

pub(crate) mod cell_moment_assembly;
pub(crate) mod custom_family_impl;
pub(crate) mod empirical_measure_sensitivity;
pub(crate) mod flex_index;
mod flex_row;
mod joint_rows;
pub(crate) mod psi_rows;
pub(crate) mod row_primary_hessian;
mod second_correction_traces;

#[cfg(test)]
mod anchor_law_2926_tests;
#[cfg(test)]
mod closed_form_certificate_2926_tests;
#[cfg(test)]
mod conditional_law_gate_tests;
#[cfg(test)]
mod empirical_grid_fit_3452_tests;
#[cfg(test)]
mod empirical_grid_sampling_3452_tests;
#[cfg(test)]
mod empirical_intercept_solve_tests;
#[cfg(test)]
mod empirical_measure_2484_tests;
#[cfg(test)]
mod thread_count_sums_tests;
#[cfg(test)]
mod first_stage_variance_stage_tests;
#[cfg(test)]
mod flex_row_tests;
#[cfg(test)]
mod latent_measure_2768_tests;
#[cfg(test)]
mod local_law_replay_2929_tests;
#[cfg(test)]
mod multistart_member_2359_tests;
#[cfg(test)]
mod normal_screen_2926_tests;
#[cfg(test)]
mod residual_score_zeta_2985_tests;
#[cfg(test)]
mod test_support;

pub use anchor_certificate::*;
pub use conditional_calibration::*;
pub use latent_law::*;
pub(crate) use law_decision::*;
pub use normal_screen::*;
pub(crate) use fit::{finite_law_in_standard_units, fit_bernoulli_marginal_slope_terms};
pub use conditional_score_covariance::{
    ConditionalScoreCoordinate, ConditionalScoreCovariance, ScoreCovarianceField,
};
pub use gradient_paths::{
    MarginalSlopeCovariance, MarginalSlopeCovarianceShape, marginal_slope_covariance_from_scores,
    padded_deviation_seed,
};
pub use install_flex::CrossBlockIdentifiabilityWarning;
pub(crate) use install_flex::FlexCompileOutcome;
pub(crate) use residual_repair::residual_row_index;
pub use residual_repair::{
    RESIDUAL_BLOCK_NAME, ResidualBlockRuntime, ResidualRepairGeometry, ResidualRepairRefusal,
    ResidualRepairSpec,
};

// pub(crate) re-exports for internal callers:
pub(crate) use block_specs::push_deviation_aux_blockspecs;
pub use block_specs::{BmsMarginalJacobian, BmsSlopeJacobian};
pub(crate) use family::{
    BernoulliMarginalLinkMap, bernoulli_marginal_link_map,
    build_link_deviation_block_from_knots_design_seed_and_weights,
    build_score_warp_deviation_block_from_seed,
};
pub(crate) use gradient_paths::MarginalSlopeCovarianceRef;
pub(crate) use gradient_paths::weighted_location_scale;
pub(crate) use gradient_paths::{
    signed_probit_neglog_derivatives_up_to_fourth, unary_derivatives_inverse_sqrt, unary_derivatives_log, unary_derivatives_log_normal_pdf,
    unary_derivatives_neglog_phi, unary_derivatives_sqrt,
};
pub(crate) use install_flex::{
    install_bms_flex_block_on_total_jacobian, project_monotone_feasible_beta,
};
