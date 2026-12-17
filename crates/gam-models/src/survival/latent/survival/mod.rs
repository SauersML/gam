//! Jointly learned latent-frailty survival and binary deployment families with
//! a live time/baseline block.
//!
//! Model:
//!   H_0(a) = exp(q(a)),
//!   h_0(a) = dq(a)/da,
//!   H(a | U) = H_0(a) * exp(U),
//!   U ~ N(mu, sigma^2),
//!   mu = X beta + offset.
//!
//! Unlike the old compiled-row path, the cumulative masses and baseline hazard
//! are rebuilt inside the optimizer from the current time-basis coefficients.
//! The family-level fit surface supports exact events, right censoring, and
//! interval censoring `T ∈ (L, R]` (contribution `log[S(L) − S(R)]`). Interval
//! rows carry the reserved [`LATENT_SURVIVAL_EVENT_INTERVAL`] event code and a
//! dedicated upper-bound time channel (`time_design_right` / `q_right`); the
//! 3-way event dispatch is [`latent_survival_event_type_for`]. Reached from the
//! formula DSL via `SurvInterval(L, R, event) ~ ...`.

use crate::custom_family::{
    BlockWorkingSet, BlockwiseFitOptions, ConstraintSet, CustomFamily,
    ExactNewtonJointGradientEvaluation, ExactNewtonJointHessianWorkspace, FamilyEvaluation,
    ParameterBlockSpec, ParameterBlockState, PenaltyMatrix, fit_custom_family_arming_on_evidence,
    fit_custom_family_fixed_log_lambda_warm_start,
};
use crate::fit_orchestration::drivers::freeze_term_collection_from_design;
use crate::fit_orchestration::FitFailure;
use crate::model_types::UnifiedFitResult;
use crate::probability::{
    exact_binary64_sum_sign, log1mexp_positive, positive_log_sum_exp, signed_log_sum_exp,
};
use crate::quadrature::QuadratureContext;
use crate::sigma_link::{exp_sigma_eta_for_sigma_scalar, exp_sigma_from_eta_scalar};
use crate::survival::base::ENTRY_AT_ORIGIN_THRESHOLD;
use crate::survival::construction::SurvivalBaselineConfig;
use crate::survival::latent::interval::{
    LatentFrailtyResolution, LatentIntervalModel, LatentIntervalRowView,
    validate_latent_interval_inputs,
};
use crate::survival::location_scale::{
    TimeBlockInput, project_onto_linear_constraints, time_derivative_guard_rows,
};
use crate::survival::time_constraints::TimeDerivativeGuardRows;
use crate::survival::lognormal_kernel::{
    FrailtyScale, FrailtySpec, HazardLoading, LatentSurvivalEventType, LatentSurvivalRow,
    KERNEL_MAX_RUNG, KernelStore, LogLognormalKernelBundle, RowKernels,
};
use gam_linalg::matrix::{DenseDesignMatrix, DesignMatrix, LinearOperator, SymmetricMatrix};
use gam_math::jet_scalar::{JetScalar, OneSeed, Order2, TwoSeed};
// `value`/`compose_unary`/… now live on the shared `JetField` base (JetScalar: JetField);
// the concrete `row_jet.base.value()` reads below need it in scope.
use gam_math::nested_dual::JetField;
use gam_terms::smooth::{TermCollectionDesign, TermCollectionSpec, build_term_collection_design};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, s};
use smallvec::SmallVec;
use std::sync::Arc;

/// Typed error for the latent-survival / latent-binary family kernels and
/// their fit-time and per-row validation helpers. Variants pick the semantic
/// bucket while the inner `reason` carries the original byte-equivalent
/// message so external callers that previously consumed `String` errors keep
/// the same diagnostic text via `Display`.
#[derive(Debug, Clone)]
pub enum LatentSurvivalError {
    /// The frailty spec supplied to a latent-survival or latent-binary
    /// helper is incompatible (wrong variant, missing fixed sigma, non-finite
    /// or negative fixed sigma).
    InvalidFrailty { reason: String },
    /// Per-row dataset validation failed: empty input, size mismatch across
    /// the spec vectors, or invalid age / event / weight / unloaded-mass
    /// values for an individual row.
    InvalidDataset { reason: String },
    /// A parameter-block state, eta vector, or directional-derivative
    /// argument supplied to a family entry point has the wrong length.
    BlockMismatch { reason: String },
    /// A runtime numerical value (sigma, baseline hazard derivative, kernel
    /// sum, event probability) became non-finite or out-of-domain.
    NumericalFailure { reason: String },
    /// A derivative could not be certified as the unique binary64 rounding of
    /// the exact cumulant over its rounded finite moment inputs.
    DerivativeAccuracyUnresolved { reason: String },
}

gam_linalg::impl_reason_error_boilerplate! {
    LatentSurvivalError {
        InvalidFrailty,
        InvalidDataset,
        BlockMismatch,
        NumericalFailure,
        DerivativeAccuracyUnresolved,
    }
}

impl LatentSurvivalError {
    /// The fixed category of this refusal, so a fit that stops on it raises the
    /// class that names what failed (#2937).
    #[must_use]
    pub fn failure_category(&self) -> gam_problem::FailureCategory {
        use gam_problem::FailureCategory;
        match self {
            Self::InvalidFrailty { .. } | Self::InvalidDataset { .. } => FailureCategory::Input,
            // The fit's own block states and etas disagreeing in length.
            Self::BlockMismatch { .. } => FailureCategory::Invariant,
            Self::NumericalFailure { .. } | Self::DerivativeAccuracyUnresolved { .. } => {
                FailureCategory::Numerical
            }
        }
    }
}

impl From<crate::block_layout::block_count::BlockCountMismatch> for LatentSurvivalError {
    fn from(err: crate::block_layout::block_count::BlockCountMismatch) -> LatentSurvivalError {
        LatentSurvivalError::BlockMismatch {
            reason: err.message(),
        }
    }
}

impl From<String> for LatentSurvivalError {
    /// Inbound conversion for the many `Result<_, String>` helpers this
    /// module still calls into (term-collection design assembly, dense
    /// chunk conversion, sparse linear constraints). The text is preserved
    /// verbatim; we only pick a category so external messages flow through
    /// `?` without per-callsite `.map_err`.
    fn from(reason: String) -> LatentSurvivalError {
        LatentSurvivalError::InvalidDataset { reason }
    }
}

/// Reserved [`LatentSurvivalTermSpec::event_target`] code marking an
/// interval-censored row `(L, R]`. Exact-event codes are `>= 1` and right
/// censoring is `0`; the interval code is the sentinel `u8::MAX` so it never
/// collides with an exact-event count and the dispatch is an explicit 3-way map
/// `{0 → RightCensored, INTERVAL → IntervalCensored, k ≥ 1 → ExactEvent}`.
pub const LATENT_SURVIVAL_EVENT_INTERVAL: u8 = u8::MAX;

#[inline]
fn latent_survival_event_type_for(code: u8) -> LatentSurvivalEventType {
    match code {
        0 => LatentSurvivalEventType::RightCensored,
        LATENT_SURVIVAL_EVENT_INTERVAL => LatentSurvivalEventType::IntervalCensored,
        _ => LatentSurvivalEventType::ExactEvent,
    }
}

/// Whole-input proof that likelihood row weights are finite and non-negative.
///
/// Construct this before evaluating any response or predictor row. Once
/// constructed, `weight == 0` is the only dormant-row case; every positive
/// value, including subnormals, remains part of the likelihood.
#[derive(Clone, Copy)]
struct ValidatedLikelihoodWeights<'a> {
    values: &'a Array1<f64>,
}

impl<'a> ValidatedLikelihoodWeights<'a> {
    fn new(values: &'a Array1<f64>, context: &str) -> Result<Self, LatentSurvivalError> {
        if let Some((row, &weight)) = values
            .iter()
            .enumerate()
            .find(|(_, weight)| !weight.is_finite() || **weight < 0.0)
        {
            return Err(LatentSurvivalError::InvalidDataset {
                reason: format!(
                    "{context} row {} has invalid likelihood weight {weight:?}; expected finite weight >= 0",
                    row + 1
                ),
            });
        }
        Ok(Self { values })
    }

    #[inline]
    fn at(self, row: usize) -> f64 {
        self.values[row]
    }
}

/// Multiply one already-finite row quantity by a validated positive weight.
/// Overflow and non-zero underflow are explicit errors rather than silently
/// changing the row's contribution. Exact zero row quantities remain zero.
fn checked_weighted_row_value(
    weight: f64,
    value: f64,
    row: usize,
    quantity: &str,
) -> Result<f64, String> {
    assert!(weight.is_finite() && weight > 0.0);
    if !value.is_finite() {
        return Err(format!(
            "latent likelihood row {} has non-finite unweighted {quantity}: {value:?}",
            row + 1
        ));
    }
    let weighted = weight * value;
    if !weighted.is_finite() {
        return Err(format!(
            "latent likelihood row {} weighted {quantity} is not representable: {weight:?} * {value:?}",
            row + 1
        ));
    }
    if value != 0.0 && weighted == 0.0 {
        return Err(format!(
            "latent likelihood row {} weighted {quantity} underflowed and is not representable: {weight:?} * {value:?}",
            row + 1
        ));
    }
    Ok(weighted)
}

fn checked_weighted_row_matrix(
    weight: f64,
    values: &Array2<f64>,
    row: usize,
    quantity: &str,
) -> Result<Array2<f64>, String> {
    let mut weighted = Array2::<f64>::zeros(values.dim());
    for ((left, right), &value) in values.indexed_iter() {
        if !value.is_finite() {
            return Err(format!(
                "latent likelihood row {} has non-finite unweighted {quantity}[{left},{right}]: {value:?}",
                row + 1
            ));
        }
        let product = weight * value;
        if !product.is_finite() || (value != 0.0 && product == 0.0) {
            return Err(format!(
                "latent likelihood row {} weighted {quantity}[{left},{right}] is not representable: {weight:?} * {value:?}",
                row + 1
            ));
        }
        weighted[[left, right]] = product;
    }
    Ok(weighted)
}

fn require_finite_likelihood_scalar(value: f64, quantity: &str) -> Result<f64, String> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(format!(
            "latent likelihood accumulated {quantity} is not representable: {value:?}"
        ))
    }
}

fn require_finite_likelihood_vector(values: &Array1<f64>, quantity: &str) -> Result<(), String> {
    if let Some((index, &value)) = values
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(format!(
            "latent likelihood accumulated {quantity}[{index}] is not representable: {value:?}"
        ));
    }
    Ok(())
}

fn require_finite_likelihood_matrix(values: &Array2<f64>, quantity: &str) -> Result<(), String> {
    if let Some(((row, col), &value)) = values.indexed_iter().find(|(_, value)| !value.is_finite())
    {
        return Err(format!(
            "latent likelihood accumulated {quantity}[{row},{col}] is not representable: {value:?}"
        ));
    }
    Ok(())
}

#[derive(Clone)]
pub struct LatentSurvivalTermSpec {
    pub age_entry: Array1<f64>,
    pub age_exit: Array1<f64>,
    pub event_target: Array1<u8>,
    pub weights: Array1<f64>,
    pub derivative_guard: f64,
    pub time_block: TimeBlockInput,
    /// Time-basis design evaluated at the interval upper bound `R` (so
    /// `q_right = design_right · β_time + offset_right`). `None` when the data
    /// carries no interval-censored rows; the family then reuses the exit design
    /// for the unused `q_right` channel. When `Some`, rows whose
    /// `event_target == LATENT_SURVIVAL_EVENT_INTERVAL` contribute the interval
    /// likelihood `log[S(L) − S(R)]`.
    pub time_design_right: Option<DesignMatrix>,
    pub time_offset_right: Option<Array1<f64>>,
    /// The interval upper bounds `R` the right offsets were realized at, so the
    /// baseline chart moves them with θ. `None` exactly when `time_offset_right`
    /// is `None`.
    pub age_right: Option<Array1<f64>>,
    pub unloaded_mass_entry: Array1<f64>,
    pub unloaded_mass_exit: Array1<f64>,
    /// Unloaded (background) cumulative mass at the interval upper bound `R`.
    /// Length-`n`; entries for non-interval rows are ignored. Empty/`None`
    /// folds to zero (full-loading interval rows).
    pub unloaded_mass_right: Array1<f64>,
    pub unloaded_hazard_exit: Array1<f64>,
    pub meanspec: TermCollectionSpec,
    pub mean_offset: Array1<f64>,
    /// The parametric baseline the time block's offsets were realized from.
    /// The fit result carries it to every consumer that rebuilds those offsets
    /// at new ages, so the saved model cannot disagree with the fit (#2714).
    pub baseline_config: SurvivalBaselineConfig,
}

pub struct LatentSurvivalTermFitResult {
    pub fit: UnifiedFitResult,
    pub design: TermCollectionDesign,
    pub resolvedspec: TermCollectionSpec,
    pub latent_sd: f64,
    /// The baseline whose offsets this fit's time coefficients were estimated
    /// against; the saved model persists exactly this configuration.
    pub baseline_config: SurvivalBaselineConfig,
}

#[derive(Clone)]
pub struct LatentBinaryTermSpec {
    pub age_entry: Array1<f64>,
    pub age_exit: Array1<f64>,
    pub event_target: Array1<u8>,
    pub weights: Array1<f64>,
    pub derivative_guard: f64,
    pub time_block: TimeBlockInput,
    pub unloaded_mass_entry: Array1<f64>,
    pub unloaded_mass_exit: Array1<f64>,
    pub meanspec: TermCollectionSpec,
    pub mean_offset: Array1<f64>,
    /// The parametric baseline the time block's offsets were realized from
    /// (see [`LatentSurvivalTermSpec::baseline_config`]).
    pub baseline_config: SurvivalBaselineConfig,
}

pub struct LatentBinaryTermFitResult {
    pub fit: UnifiedFitResult,
    pub design: TermCollectionDesign,
    pub resolvedspec: TermCollectionSpec,
    /// The baseline whose offsets this fit's time coefficients were estimated
    /// against; the saved model persists exactly this configuration.
    pub baseline_config: SurvivalBaselineConfig,
}

#[derive(Clone)]
struct PreparedLatentTimeBlock {
    design_entry: Array2<f64>,
    design_exit: Array2<f64>,
    design_derivative_exit: Array2<f64>,
    /// Dense time-basis design at the interval upper bound `R`. Falls back to a
    /// clone of `design_exit` when the spec supplies no interval design, so the
    /// `q_right` channel is always well-defined (and unused for non-interval
    /// rows).
    design_right: Array2<f64>,
    /// [`guarded_by_time`] of the time designs.
    guard_design: DesignMatrix,
    derivative_guard_rows: Option<TimeDerivativeGuardRows>,
    penalties: Vec<Array2<f64>>,
    initial_beta: Option<Array1<f64>>,
}

#[derive(Clone)]
pub struct LatentSurvivalFamily {
    pub event_target: Array1<u8>,
    pub weights: Array1<f64>,
    pub latent_sd_fixed: Option<f64>,
    pub hazard_loading: HazardLoading,
    /// Rows entering at `age ≤ ENTRY_AT_ORIGIN_THRESHOLD`. Nothing precedes their entry, so
    /// their likelihood is not conditioned on it.
    pub entry_at_origin: Array1<bool>,
    pub unloaded_mass_entry: Array1<f64>,
    pub unloaded_mass_exit: Array1<f64>,
    pub unloaded_hazard_exit: Array1<f64>,
    pub x_time_entry: Array2<f64>,
    pub x_time_exit: Array2<f64>,
    pub x_time_derivative_exit: Array2<f64>,
    /// Time-basis design evaluated at the interval upper bound `R` (so
    /// `q_right = x_time_right · β_time + time_offset_right`). For non-interval
    /// rows this row equals `x_time_exit`'s row (`q_right` is then unused by the
    /// likelihood), so the matrix always has `n` rows and the same column count
    /// as the other time designs.
    pub x_time_right: Array2<f64>,
    /// Time-block offset at the interval upper bound `R` (length `n`).
    pub time_offset_right: Array1<f64>,
    /// Unloaded (background) cumulative mass at the interval upper bound `R`
    /// (length `n`). Ignored for non-interval rows.
    pub unloaded_mass_right: Array1<f64>,
    pub x_mean: DesignMatrix,
    pub time_derivative_guard_rows: Option<TimeDerivativeGuardRows>,
    pub(crate) kernels: Arc<KernelStore>,
    /// The baseline chart point this family's time offsets were realized at, with
    /// their per-row θ partials: the family-owned hyper axes it serves. `None`
    /// when the baseline carries no outer coordinates (#2714).
    pub(crate) baseline_theta_rows:
        Option<Arc<crate::survival::construction::LatentSurvivalOffsetGeometry>>,
    /// Whether this member's Jeffreys/Firth prior is armed. A fit arms it only
    /// on the unarmed fit's own evidence, through
    /// `fit_custom_family_arming_on_evidence` (#979).
    pub(crate) jeffreys_armed: bool,
}

#[derive(Clone)]
pub(crate) struct LatentBinaryFamily {
    pub event_target: Array1<u8>,
    pub weights: Array1<f64>,
    pub latent_sd: f64,
    pub hazard_loading: HazardLoading,
    /// Rows entering at `age ≤ ENTRY_AT_ORIGIN_THRESHOLD`. Nothing precedes their entry, so
    /// their likelihood is not conditioned on it.
    pub entry_at_origin: Array1<bool>,
    pub unloaded_mass_entry: Array1<f64>,
    pub unloaded_mass_exit: Array1<f64>,
    pub x_time_entry: Array2<f64>,
    pub x_time_exit: Array2<f64>,
    pub x_mean: DesignMatrix,
    pub time_derivative_guard_rows: Option<TimeDerivativeGuardRows>,
    pub(crate) kernels: Arc<KernelStore>,
    /// The baseline chart point this family's time offsets were realized at (see
    /// [`LatentSurvivalFamily::baseline_theta_rows`]).
    pub(crate) baseline_theta_rows:
        Option<Arc<crate::survival::construction::LatentSurvivalOffsetGeometry>>,
    /// Whether this member's Jeffreys/Firth prior is armed. A fit arms it only
    /// on the unarmed fit's own evidence, through
    /// `fit_custom_family_arming_on_evidence` (#979).
    pub(crate) jeffreys_armed: bool,
}

impl LatentSurvivalFamily {
    pub(crate) const BLOCK_TIME: usize = 0;
    pub(crate) const BLOCK_MEAN: usize = 1;
    pub const BLOCK_LOG_SIGMA: usize = 2;

    fn split_time_eta<'a>(
        &self,
        block_states: &'a [ParameterBlockState],
    ) -> Result<
        (
            ArrayView1<'a, f64>,
            ArrayView1<'a, f64>,
            ArrayView1<'a, f64>,
            &'a Array1<f64>,
        ),
        LatentSurvivalError,
    > {
        let expected_blocks = if self.latent_sd_fixed.is_some() { 2 } else { 3 };
        crate::block_layout::block_count::validate_block_count::<LatentSurvivalError>(
            "LatentSurvivalFamily",
            expected_blocks,
            block_states.len(),
        )?;
        let n = self.event_target.len();
        let eta_time = &block_states[Self::BLOCK_TIME].eta;
        let eta_mean = &block_states[Self::BLOCK_MEAN].eta;
        if eta_time.len() != 3 * n {
            return Err(LatentSurvivalError::BlockMismatch {
                reason: format!(
                    "latent survival time eta length mismatch: got {}, expected {}",
                    eta_time.len(),
                    3 * n
                ),
            });
        }
        if eta_mean.len() != n || self.weights.len() != n {
            return Err(LatentSurvivalError::BlockMismatch {
                reason: "latent survival mean eta dimension mismatch".to_string(),
            });
        }
        Ok((
            eta_time.slice(s![0..n]),
            eta_time.slice(s![n..2 * n]),
            eta_time.slice(s![2 * n..3 * n]),
            eta_mean,
        ))
    }

    /// Per-row interval upper-bound time transform `q_right = x_time_right · β_time
    /// + time_offset_right`. Shares the time-block coefficients with `q_exit`
    /// (same monotone basis, evaluated at `R`), so it is read off the time
    /// block's `beta` rather than carried as an extra eta channel. For
    /// non-interval rows `x_time_right` equals `x_time_exit`, so the (unused)
    /// value is simply `q_exit`.
    fn time_q_right(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Array1<f64>, LatentSurvivalError> {
        let n = self.event_target.len();
        let beta_time = &block_states[Self::BLOCK_TIME].beta;
        if self.x_time_right.ncols() != beta_time.len() {
            return Err(LatentSurvivalError::BlockMismatch {
                reason: format!(
                    "latent survival interval right design has {} columns but time beta has {}",
                    self.x_time_right.ncols(),
                    beta_time.len()
                ),
            });
        }
        if self.x_time_right.nrows() != n || self.time_offset_right.len() != n {
            return Err(LatentSurvivalError::BlockMismatch {
                reason: "latent survival interval right design/offset row count mismatch"
                    .to_string(),
            });
        }
        let mut q_right = self.x_time_right.dot(beta_time);
        q_right += &self.time_offset_right;
        Ok(q_right)
    }

    fn latent_sd(&self, block_states: &[ParameterBlockState]) -> Result<f64, LatentSurvivalError> {
        if let Some(sigma) = self.latent_sd_fixed {
            return Ok(sigma);
        }
        let eta = *block_states
            .get(Self::BLOCK_LOG_SIGMA)
            .and_then(|state| state.eta.get(0))
            .ok_or_else(|| LatentSurvivalError::BlockMismatch {
                reason: "latent survival learnable log_sigma block is missing".to_string(),
            })?;
        let sigma = exp_sigma_from_eta_scalar(eta);
        if !(sigma.is_finite() && sigma > 0.0) {
            return Err(LatentSurvivalError::NumericalFailure {
                reason: format!(
                    "latent survival learnable sigma became invalid: log_sigma={eta}, sigma={sigma}"
                ),
            });
        }
        Ok(sigma)
    }
}

impl LatentBinaryFamily {
    pub(crate) const BLOCK_TIME: usize = 0;
    pub(crate) const BLOCK_MEAN: usize = 1;

    fn split_time_eta<'a>(
        &self,
        block_states: &'a [ParameterBlockState],
    ) -> Result<(ArrayView1<'a, f64>, ArrayView1<'a, f64>, &'a Array1<f64>), LatentSurvivalError>
    {
        crate::block_layout::block_count::validate_block_count::<LatentSurvivalError>(
            "LatentBinaryFamily",
            2,
            block_states.len(),
        )?;
        let n = self.event_target.len();
        let eta_time = &block_states[Self::BLOCK_TIME].eta;
        let eta_mean = &block_states[Self::BLOCK_MEAN].eta;
        if eta_time.len() != 3 * n {
            return Err(LatentSurvivalError::BlockMismatch {
                reason: format!(
                    "latent binary time eta length mismatch: got {}, expected {}",
                    eta_time.len(),
                    3 * n
                ),
            });
        }
        if eta_mean.len() != n || self.weights.len() != n {
            return Err(LatentSurvivalError::BlockMismatch {
                reason: "latent binary mean eta dimension mismatch".to_string(),
            });
        }
        Ok((
            eta_time.slice(s![0..n]),
            eta_time.slice(s![n..2 * n]),
            eta_mean,
        ))
    }
}

pub fn fixed_latent_hazard_frailty(
    frailty: &FrailtySpec,
    context: &str,
) -> Result<(f64, HazardLoading), String> {
    fixed_latent_hazard_frailty_typed(frailty, context).map_err(Into::into)
}

fn fixed_latent_hazard_frailty_typed(
    frailty: &FrailtySpec,
    context: &str,
) -> Result<(f64, HazardLoading), LatentSurvivalError> {
    frailty
        .validate()
        .map_err(|err| LatentSurvivalError::InvalidFrailty {
            reason: err.to_string(),
        })?;
    match frailty {
        FrailtySpec::HazardMultiplier {
            scale: FrailtyScale::Fixed { sigma },
            loading,
        } => Ok((*sigma, *loading)),
        FrailtySpec::HazardMultiplier {
            scale: FrailtyScale::Learned { .. },
            ..
        } => Err(LatentSurvivalError::InvalidFrailty {
            reason: format!("{context} requires a fixed hazard-multiplier sigma"),
        }),
        FrailtySpec::GaussianShift { .. } => Err(LatentSurvivalError::InvalidFrailty {
            reason: format!("{context} requires HazardMultiplier frailty, not GaussianShift"),
        }),
        FrailtySpec::None => Err(LatentSurvivalError::InvalidFrailty {
            reason: format!("{context} requires a fixed HazardMultiplier frailty specification"),
        }),
    }
}

pub fn latent_hazard_loading(
    frailty: &FrailtySpec,
    context: &str,
) -> Result<HazardLoading, String> {
    latent_hazard_loading_typed(frailty, context).map_err(Into::into)
}

fn latent_hazard_loading_typed(
    frailty: &FrailtySpec,
    context: &str,
) -> Result<HazardLoading, LatentSurvivalError> {
    match frailty {
        FrailtySpec::HazardMultiplier { loading, .. } => Ok(*loading),
        FrailtySpec::GaussianShift { .. } => Err(LatentSurvivalError::InvalidFrailty {
            reason: format!("{context} requires HazardMultiplier frailty, not GaussianShift"),
        }),
        FrailtySpec::None => Err(LatentSurvivalError::InvalidFrailty {
            reason: format!("{context} requires a HazardMultiplier frailty specification"),
        }),
    }
}

pub(crate) fn fit_latent_survival_terms(
    data: ArrayView2<'_, f64>,
    mut spec: LatentSurvivalTermSpec,
    frailty: FrailtySpec,
    options: &BlockwiseFitOptions,
) -> Result<LatentSurvivalTermFitResult, FitFailure> {
    let frailty_scale = validate_latent_survival_inputs(data, &spec, &frailty)?;
    // Cover the monotone I-spline baseline's unpenalized affine null direction
    // with a REML-selected function-space shrinkage ridge, so the interval
    // warm-start surrogates (whose likelihood has no curvature along that
    // direction) have a unique MAP instead of refusing. No-op on blocks whose
    // penalties already span their column space. See the installer's doc.
    install_latent_time_nullspace_shrinkage_penalty(&mut spec.time_block)
        .map_err(FitFailure::invariant)?;
    let (latent_sd, learned_initial_sigma) = match frailty_scale {
        FrailtyScale::Fixed { sigma } => (Some(sigma), None),
        FrailtyScale::Learned { initial_sigma } => (None, Some(initial_sigma)),
    };
    // The frailty spec is the caller's (#2937).
    let hazard_loading =
        latent_hazard_loading(&frailty, "latent-survival").map_err(FitFailure::input)?;
    let mean_design = build_term_collection_design(data, &spec.meanspec)?;
    let mean_offset =
        mean_design.compose_offset(spec.mean_offset.view(), "latent-survival mean block")?;
    let resolvedspec = freeze_term_collection_from_design(&spec.meanspec, &mean_design)?;
    let n = spec.event_target.len();
    let time_offset_right = match spec.time_offset_right.as_ref() {
        Some(offset) => {
            if offset.len() != n {
                return Err(FitFailure::input(format!(
                    "latent survival interval right time offset must have length {n}, got {}",
                    offset.len()
                )));
            }
            offset.clone()
        }
        None => Array1::zeros(n),
    };
    let time_prepared = prepare_latent_time_block(
        &spec.time_block,
        spec.time_design_right.as_ref(),
        &time_offset_right,
        &spec.event_target,
        spec.derivative_guard,
    )?;
    let unloaded_mass_right = if spec.unloaded_mass_right.is_empty() {
        Array1::zeros(n)
    } else {
        if spec.unloaded_mass_right.len() != n {
            return Err(FitFailure::input(format!(
                "latent survival interval right unloaded mass must have length {n}, got {}",
                spec.unloaded_mass_right.len()
            )));
        }
        spec.unloaded_mass_right.clone()
    };

    let family = LatentSurvivalFamily {
        event_target: spec.event_target.clone(),
        weights: spec.weights.clone(),
        latent_sd_fixed: latent_sd,
        hazard_loading,
        entry_at_origin: spec.age_entry.mapv(|age| age <= ENTRY_AT_ORIGIN_THRESHOLD),
        unloaded_mass_entry: spec.unloaded_mass_entry.clone(),
        unloaded_mass_exit: spec.unloaded_mass_exit.clone(),
        unloaded_hazard_exit: spec.unloaded_hazard_exit.clone(),
        x_time_entry: time_prepared.design_entry.clone(),
        x_time_exit: time_prepared.design_exit.clone(),
        x_time_derivative_exit: time_prepared.design_derivative_exit.clone(),
        x_time_right: time_prepared.design_right.clone(),
        time_offset_right,
        unloaded_mass_right,
        x_mean: mean_design.design.clone(),
        time_derivative_guard_rows: time_prepared.derivative_guard_rows.clone(),
        kernels: Arc::new(KernelStore::new(spec.event_target.len())),
        baseline_theta_rows: None,
        jeffreys_armed: true,
    };

    let mut blocks = vec![
        build_time_blockspec(&time_prepared, &spec.time_block),
        build_mean_blockspec(&mean_design, mean_offset),
    ];
    if let Some(initial_sigma) = learned_initial_sigma {
        blocks.push(build_log_sigma_blockspec(
            initial_sigma,
            mean_design.design.nrows(),
        ));
    }
    // Interval warm start (issue #1108). Interval-censored rows contribute the
    // NON-concave `ℓ = log[S(L) − S(R)]`; the coupled exact-joint inner Newton
    // diverges from the cold seed (β_time = 1e-4, σ = 0.5) — the failure surfaces
    // first as `fit_custom_family`'s outer ρ-seed startup validation rejecting
    // every seed (`solver_started = 0`). We warm-start from a LOG-CONCAVE
    // surrogate whose β/σ land in the interval basin, threaded via `initial_beta`
    // (consumed by every inner solve, including each ρ-seed validation fit).
    //
    // Surrogate = right-censored at the bracket LOWER bound `L`, whenever the
    // data carry a positive-weight exact failure. Its survival mass
    // `S(L) = K_{0,B(L)}` is log-concave (PD Hessian) and — crucially — its
    // time-block design is the SAME fixed-knot I-spline basis the interval fit
    // uses, which is FULL RANK regardless of how heavily the inspection-grid `L`
    // values are TIED (the basis columns are functions of the frozen knots, not
    // of the observed time multiplicities). Unlike an exact-event surrogate it
    // imposes NO per-row `q̇(L) > 0` hazard-derivative feasibility condition
    // (which the tied/degenerate cold-start derivative design can violate), so it
    // is robust where exact-event-at-L is not. The warm σ then refines from the
    // bracket-width spread inside the (now in-basin) interval fit.
    //
    // Without a positive-weight exact failure the right-censored-at-L surrogate
    // has no failures at all: its likelihood increases toward the zero-hazard
    // boundary (β_time → −∞) and has no interior optimum to seed from. That is a
    // property of the data, read before any solve, so the surrogate is chosen
    // from it: those fits take the finite lower-endpoint event surrogate (each
    // interval row an exact event at `L`), whose failures pin an interior
    // optimum. Neither surrogate is a retry of the other.
    //
    // Failure is NON-SILENT (#1108): a surrogate that errors or returns a
    // non-finite / all-zero degenerate β is surfaced as a hard error rather than
    // silently reverting to the diverging cold start (which masked the real
    // failure across several attempts). Only `initial_beta` is seeded; the EXACT
    // interval objective/gradient/Hessian are unchanged, so σ̂ is the true MLE.
    let has_interval_rows = spec
        .event_target
        .iter()
        .any(|&code| code == LATENT_SURVIVAL_EVENT_INTERVAL);
    if has_interval_rows {
        let has_exact_failure =
            spec.event_target
                .iter()
                .zip(spec.weights.iter())
                .any(|(&code, &weight)| {
                    weight > 0.0
                        && matches!(
                            latent_survival_event_type_for(code),
                            LatentSurvivalEventType::ExactEvent
                        )
                });
        // Interval rows become right-censored (0) or exact events (1) at `L`.
        let interval_code_at_lower_bound = if has_exact_failure { 0u8 } else { 1u8 };
        let surrogate_name = if has_exact_failure {
            "right-censored-at-L"
        } else {
            "lower-endpoint event"
        };
        let mut warm_family = family.clone();
        warm_family.event_target = spec.event_target.mapv(|code| {
            if code == LATENT_SURVIVAL_EVENT_INTERVAL {
                interval_code_at_lower_bound
            } else {
                code
            }
        });
        // The surrogate reads interval rows at `L` only, so the (unused)
        // `q_right` channel cannot drift the fit; leaving the right design/mass
        // in place is harmless (no interval row remains to read it).
        // A start reads the surrogate's mode at the blocks' own log λ and nothing of its
        // posterior.
        let (warm_betas, converged, cycles) =
            fit_custom_family_fixed_log_lambda_warm_start(&warm_family, &blocks, options).map_err(
                |surrogate_error| {
                    // The surrogate's solver error, carried whole (#2937).
                    FitFailure::from(surrogate_error).context(format!(
                        "latent interval warm start: the {surrogate_name} surrogate fit failed \
                         (so the interval fit cannot be safely warm-started; the surrogate has an \
                         interior optimum and should converge — investigate the surrogate, not the \
                         interval kernel)"
                    ))
                },
            )?;
        if !converged || warm_betas.iter().flatten().all(|&v| v == 0.0) {
            return Err(FitFailure::numerical(format!(
                "latent interval warm start: the {surrogate_name} surrogate has no usable mode \
                 after {cycles} cycles (converged: {converged}, otherwise every coefficient is \
                 zero), so it cannot start the interval fit"
            )));
        }
        for (block, beta) in blocks.iter_mut().zip(warm_betas) {
            block.initial_beta = Some(beta);
        }
    }
    // The baseline chart is a set of family-owned outer coordinates selected
    // together with ρ (#2714): a fully loaded hazard moves only the time offsets,
    // and a loaded/unloaded split also moves its background components.
    let chart = crate::survival::construction::LatentSurvivalFrozenOffsetChart::new(
        &spec.age_entry,
        &spec.age_exit,
        spec.age_right.as_ref(),
        &spec.baseline_config,
        hazard_loading,
        &spec.time_block.offset_entry,
        &spec.time_block.offset_exit,
        &spec.time_block.derivative_offset_exit,
        &family.time_offset_right,
    )
    .map_err(FitFailure::invariant)?;
    let (fit, family, baseline_config) = match chart {
        Some(chart) => fit_latent_baseline_axes(
            data,
            &family,
            &blocks,
            &spec.meanspec,
            &time_prepared.guard_design,
            spec.derivative_guard,
            &chart,
            options,
        )?,
        None => {
            let fit = fit_custom_family_arming_on_evidence(&family, &blocks, options)?;
            (fit, family, spec.baseline_config.clone())
        }
    };
    let latent_sd = family.latent_sd(&fit.block_states)?;
    Ok(LatentSurvivalTermFitResult {
        fit,
        design: mean_design,
        resolvedspec,
        latent_sd,
        baseline_config,
    })
}

/// A latent family whose time offsets follow a nonlinear baseline chart (#2714).
trait LatentBaselineChartFamily: CustomFamily + Clone + Send + Sync + 'static {
    /// The time block's index among the family's parameter blocks.
    const TIME_BLOCK: usize;

    /// This family realized at `geometry`, with the derivative-guard constraints
    /// the moved `o_D` realizes.
    fn at_chart_point(
        &self,
        geometry: Arc<crate::survival::construction::LatentSurvivalOffsetGeometry>,
        time_derivative_guard_rows: Option<TimeDerivativeGuardRows>,
    ) -> Self;

    /// The rows' event codes, which say whose time guard also holds a rise.
    fn event_codes(&self) -> &Array1<u8>;

    /// The chart point this family was realized at.
    fn chart_point(
        &self,
    ) -> Option<&Arc<crate::survival::construction::LatentSurvivalOffsetGeometry>>;
}

impl LatentBaselineChartFamily for LatentSurvivalFamily {
    const TIME_BLOCK: usize = Self::BLOCK_TIME;

    fn at_chart_point(
        &self,
        geometry: Arc<crate::survival::construction::LatentSurvivalOffsetGeometry>,
        time_derivative_guard_rows: Option<TimeDerivativeGuardRows>,
    ) -> Self {
        let mut family = self.clone();
        family.time_derivative_guard_rows = time_derivative_guard_rows;
        family.time_offset_right = geometry.offset_right.clone();
        if let Some(unloaded) = geometry.unloaded.as_ref() {
            family.unloaded_mass_entry = unloaded.mass_entry.clone();
            family.unloaded_mass_exit = unloaded.mass_exit.clone();
            family.unloaded_hazard_exit = unloaded.hazard_exit.clone();
            family.unloaded_mass_right = unloaded.mass_right.clone();
        }
        family.baseline_theta_rows = Some(geometry);
        family
    }

    fn event_codes(&self) -> &Array1<u8> {
        &self.event_target
    }

    fn chart_point(
        &self,
    ) -> Option<&Arc<crate::survival::construction::LatentSurvivalOffsetGeometry>> {
        self.baseline_theta_rows.as_ref()
    }
}

impl LatentBaselineChartFamily for LatentBinaryFamily {
    const TIME_BLOCK: usize = Self::BLOCK_TIME;

    /// The binary deployment reads no interval bound and no exit hazard, so the
    /// constraints, a split's background masses and the chart point move.
    fn at_chart_point(
        &self,
        geometry: Arc<crate::survival::construction::LatentSurvivalOffsetGeometry>,
        time_derivative_guard_rows: Option<TimeDerivativeGuardRows>,
    ) -> Self {
        let mut family = self.clone();
        family.time_derivative_guard_rows = time_derivative_guard_rows;
        if let Some(unloaded) = geometry.unloaded.as_ref() {
            family.unloaded_mass_entry = unloaded.mass_entry.clone();
            family.unloaded_mass_exit = unloaded.mass_exit.clone();
        }
        family.baseline_theta_rows = Some(geometry);
        family
    }

    fn event_codes(&self) -> &Array1<u8> {
        &self.event_target
    }

    fn chart_point(
        &self,
    ) -> Option<&Arc<crate::survival::construction::LatentSurvivalOffsetGeometry>> {
        self.baseline_theta_rows.as_ref()
    }
}

/// The family and blocks of a latent fit at the outer point `theta = [ρ, θ_chart]`:
/// the smoothing parameters, the time offsets and the derivative guard's bounds
/// of that point.
fn realize_latent_chart_point<F: LatentBaselineChartFamily>(
    seed_family: &F,
    seed_blocks: &[ParameterBlockSpec],
    guard_design: &DesignMatrix,
    derivative_guard: f64,
    chart: &crate::survival::construction::LatentSurvivalFrozenOffsetChart,
    theta: &Array1<f64>,
) -> Result<(F, Vec<ParameterBlockSpec>), String> {
    let rho_dim: usize = seed_blocks.iter().map(|block| block.penalties.len()).sum();
    let axis_count = chart.initial_theta().len();
    if theta.len() != rho_dim + axis_count {
        return Err(format!(
            "latent outer point has {} coordinates, expected {rho_dim} smoothing and {axis_count} baseline",
            theta.len()
        ));
    }
    let geometry = chart.evaluate(&theta.slice(s![rho_dim..]).to_owned())?;
    let guard_rows = time_derivative_guard_rows(
        guard_design,
        &guarded_by_time(
            seed_family.event_codes(),
            geometry.derivative_offset_exit.view(),
            geometry.offset_exit.view(),
            geometry.offset_right.view(),
        ),
        derivative_guard,
    )?;
    let mut blocks = seed_blocks.to_vec();
    let mut cursor = 0usize;
    for block in &mut blocks {
        let next = cursor + block.penalties.len();
        block.initial_log_lambdas = theta.slice(s![cursor..next]).to_owned();
        cursor = next;
    }
    let time_block = &mut blocks[F::TIME_BLOCK];
    time_block.offset = geometry.offset_exit.clone();
    time_block.stacked_offset = Some(gam_linalg::utils::stack_offsets(&[
        &geometry.offset_entry,
        &geometry.offset_exit,
        &geometry.derivative_offset_exit,
    ]));
    let family = seed_family.at_chart_point(Arc::new(geometry), guard_rows);
    Ok((family, blocks))
}

/// Fit a latent model with its nonlinear baseline chart as family-owned outer
/// coordinates of the one LAML problem (#2714).
///
/// The workflow used to search θ in a nested BFGS whose every probe was a complete
/// REML fit, against the profile-NLL envelope gradient, which omits the Jeffreys
/// term's mode response and the response of ρ̂ to θ. Here ρ and θ are selected
/// together on the exact criterion. A θ moves the additive time offsets, the
/// derivative-guard constraints built from the moved `o_D` and, for a
/// loaded/unloaded split, the background components; no design, knot or penalty
/// moves. Working precision is the chart's only domain: a θ whose offsets
/// leave the likelihood's domain is refused at evaluation.
fn fit_latent_baseline_axes<F: LatentBaselineChartFamily + crate::custom_family::JeffreysArming>(
    data: ArrayView2<'_, f64>,
    seed_family: &F,
    seed_blocks: &[ParameterBlockSpec],
    meanspec: &TermCollectionSpec,
    guard_design: &DesignMatrix,
    derivative_guard: f64,
    chart: &crate::survival::construction::LatentSurvivalFrozenOffsetChart,
    options: &BlockwiseFitOptions,
) -> Result<(UnifiedFitResult, F, SurvivalBaselineConfig), FitFailure> {
    use crate::fit_orchestration::drivers::{
        ExactJointEvaluation, ExactJointHyperSetup, SpatialFitProvenance,
        optimize_spatial_length_scale_exact_joint_typed,
    };
    let rho_dim: usize = seed_blocks.iter().map(|block| block.penalties.len()).sum();
    let rho0 = Array1::from_iter(
        seed_blocks
            .iter()
            .flat_map(|block| block.initial_log_lambdas.iter().copied()),
    );
    let theta0 = chart.initial_theta().clone();
    let axis_count = theta0.len();
    let (precision_lower, precision_upper) = gam_solve::estimate::rho_domain::precision_box();
    let no_kappa =
        || gam_terms::smooth::SpatialLogKappaCoords::new_with_dims(Array1::zeros(0), Vec::new());
    // ρ is searched on the #2812 domain `fit_custom_family` gives these same seed
    // blocks, over every block that owns a ρ coordinate (#2902 item 15).
    let (rho_lower, rho_upper) =
        crate::fit_orchestration::drivers::realized_blocks_rho_domain(seed_blocks, options, rho_dim)?;
    let setup = ExactJointHyperSetup::new(
        rho0,
        rho_lower,
        rho_upper,
        no_kappa(),
        no_kappa(),
        no_kappa(),
    )
    .with_auxiliary(
            theta0,
            Array1::from_elem(axis_count, precision_lower),
            Array1::from_elem(axis_count, precision_upper),
        );

    let realize = |theta: &Array1<f64>| {
        realize_latent_chart_point(seed_family, seed_blocks, guard_design, derivative_guard, chart, theta)
    };
    let check_designs = |specs: &[TermCollectionSpec], designs: &[TermCollectionDesign]| {
        if specs.len() == 1 && designs.len() == 1 {
            Ok(())
        } else {
            Err(format!(
                "latent outer driver handed {} term specs and {} designs for its one mean term collection",
                specs.len(),
                designs.len()
            ))
        }
    };
    let family_hyper_layout = |blocks: &[ParameterBlockSpec], theta: &Array1<f64>| {
        crate::custom_family::CustomFamilyHyperLayout::new(
            vec![Vec::new(); blocks.len()],
            (0..axis_count).collect(),
            theta.slice(s![rho_dim..]).to_owned(),
        )
    };
    // The coefficient mode every evaluation starts from is the certified mode of
    // the accepted outer iterate, never the last trial's (#2714). This used to
    // be a slot every successful evaluation overwrote, including a BFGS trial
    // the line search then rejected. Job 657828 measured the cost on
    // `latent_loaded_vs_unloaded_fit_selects_its_background_with_rho_2714`: seed
    // 0's first trial at shape 0.70 solved at a higher cost, and every
    // backtracking probe toward shape 0.01 then started from that trial's mode.
    // The profiled criterion depended on probe order, the way #2668 and #2765
    // measured on the other exact-joint drivers.
    let walk_signals = crate::exact_mode_branch::OuterWalkSignals::default();
    let exact_mode_branch = std::cell::RefCell::new(
        crate::exact_mode_branch::ExactCoefficientModeBranch::new(walk_signals.clone()),
    );
    // Outer ρ-cache β-seed staging slot: promoted once the per-block widths of the
    // realized blocks are known (the survival location-scale contract).
    let pending_beta_seed = std::cell::RefCell::new(None::<Array1<f64>>);
    let promote_pending_seed = |blocks: &[ParameterBlockSpec]| {
        if let Some(beta_seed) = pending_beta_seed.borrow_mut().take() {
            let widths: Vec<usize> = blocks.iter().map(|block| block.design.ncols()).collect();
            match crate::custom_family::CustomFamilyWarmStart::from_cached_beta(&widths, &beta_seed)
            {
                Ok(warm_start) => {
                    if !exact_mode_branch.borrow_mut().install_seed(warm_start) {
                        log::trace!(
                            "[latent] ignored a late outer ρ-cache β seed: an accepted outer iterate already owns the coefficient-mode anchor"
                        );
                    }
                }
                Err(error) => {
                    log::debug!(
                        "[latent] outer ρ-cache β warm start rejected: {error}; the next solve starts cold"
                    );
                }
            }
        }
    };
    let outer_policy = seed_family.outer_derivative_policy(seed_blocks, options);
    // The chart axes are family-owned hyper axes whose exact fixed-β first- and
    // second-order terms and coefficient drift `D_β H_θ[u]` the latent families
    // serve through their per-index ψ hooks, so the exact outer Hessian is
    // available; the realized outer-derivative policy decides whether it is used.
    // A first-order-only route certifies only against the caller's raw tolerance,
    // with no Newton-decrement standard, and stalled short of it on the #2714
    // loaded/unloaded fixture (#3321).
    let analytic_outer_hessian_available = true;
    let kappa_options = gam_terms::smooth::SpatialLengthScaleOptimizationOptions {
        enabled: false,
        ..Default::default()
    };
    let solved = optimize_spatial_length_scale_exact_joint_typed(
        data,
        std::slice::from_ref(meanspec),
        &[Vec::new()],
        &kappa_options,
        &setup,
        true,
        analytic_outer_hessian_available,
        Some(walk_signals),
        outer_policy,
        // The final fit: the solver's error is carried whole (#2937). The family
        // and blocks are realized at a theta the driver produced on the chart
        // built above, so failing to realize them is an engine defect.
        |theta, specs: &[TermCollectionSpec], designs: &[TermCollectionDesign], provenance| {
            check_designs(specs, designs).map_err(FitFailure::invariant)?;
            let (family, blocks) = realize(theta).map_err(FitFailure::invariant)?;
            let fit = match provenance {
                SpatialFitProvenance::NoOuterOptimization => {
                    fit_custom_family_arming_on_evidence(&family, &blocks, options)?
                }
                SpatialFitProvenance::Certified { outer, mode } => {
                    let exact_options = crate::outer_subsample::exact_outer_options(options);
                    // The terminal evaluation published its mode by the gam#3173 rule, so the
                    // finalizer is the one that reads that rule: it requires an outer curvature
                    // certificate admitting a local minimum, not merely a stationary point. A
                    // mode chosen among basins at a saddle names no basin.
                    crate::custom_family::fit_custom_family_fixed_log_lambdas_from_mode_selection(
                        &family,
                        &blocks,
                        &exact_options,
                        mode,
                        theta,
                        outer,
                    )?
                }
            };
            Ok((fit, family))
        },
        |theta,
         specs: &[TermCollectionSpec],
         designs: &[TermCollectionDesign],
         eval_mode,
         _| {
            check_designs(specs, designs)?;
            let (family, blocks) = realize(theta)?;
            promote_pending_seed(&blocks);
            let rho = theta.slice(s![..rho_dim]).to_owned();
            let hyper_layout = Arc::new(family_hyper_layout(&blocks, theta)?);
            // The requested order is served as asked: the chart axes carry the exact
            // outer Hessian (see above), so a Hessian request is never demoted to a
            // gradient (#3321).
            let eval_options = crate::outer_subsample::exact_outer_options(options);
            let (first_iterate, candidates) =
                exact_mode_branch
                    .borrow_mut()
                    .candidates(eval_mode, theta, &rho);
            if first_iterate {
                log::debug!(
                    "[latent] first derivative-bearing outer evaluation: its certified mode becomes the coefficient-mode anchor every later probe starts from"
                );
            }
            // gam#3173: the branch's anchor is this evaluation's INCUMBENT start, not its only
            // one. The evaluator completes it with the fit's fixed start — the blocks' own seed,
            // which `realize` rebuilds at every θ — and publishes the certified mode with the
            // lowest penalized objective `f`. Solving the anchor alone left `V(θ)` a function of
            // which basin the walk's warm start reached, and a walk that follows a mode into its
            // saddle-node fold then prices ½log σ → −∞ with no lower mode to hand over to.
            let selection =
                crate::custom_family::evaluate_custom_family_joint_hyper_best_mode_shared(
                    &family,
                    &blocks,
                    &eval_options,
                    &rho,
                    hyper_layout,
                    &candidates,
                    eval_mode,
                )?;
            exact_mode_branch.borrow_mut().record_value(
                eval_mode,
                theta,
                selection.result.warm_start.clone(),
                selection.result.inner_converged,
            );
            // An unconverged inner state is neither a fit nor a seed (#2902).
            if !selection.result.inner_converged {
                return Err("latent exact joint inner solve did not converge".to_string().into());
            }
            let objective = selection.result.objective;
            let gradient = selection.result.gradient.clone();
            let hessian = selection.result.outer_hessian.clone();
            Ok(ExactJointEvaluation {
                objective,
                gradient,
                hessian,
                mode: selection,
            })
        },
        crate::marginal_slope_shared::make_beta_seed_validator(&pending_beta_seed),
    )?;
    let (fit, family) = solved.fit;
    let baseline_config = family
        .chart_point()
        .map(|geometry| geometry.baseline_config.clone())
        .ok_or_else(|| FitFailure::invariant("latent baseline-axes fit lost its chart point"))?;
    Ok((fit, family, baseline_config))
}

pub(crate) fn fit_latent_binary_terms(
    data: ArrayView2<'_, f64>,
    spec: LatentBinaryTermSpec,
    frailty: FrailtySpec,
    options: &BlockwiseFitOptions,
) -> Result<LatentBinaryTermFitResult, FitFailure> {
    let latent_sd = validate_latent_binary_inputs(data, &spec, &frailty)?;
    // The frailty spec is the caller's (#2937).
    let (_, hazard_loading) =
        fixed_latent_hazard_frailty(&frailty, "latent-binary").map_err(FitFailure::input)?;
    let mean_design = build_term_collection_design(data, &spec.meanspec)?;
    let mean_offset =
        mean_design.compose_offset(spec.mean_offset.view(), "latent-binary mean block")?;
    let resolvedspec = freeze_term_collection_from_design(&spec.meanspec, &mean_design)?;
    let time_prepared = prepare_latent_time_block(
        &spec.time_block,
        None,
        &Array1::zeros(spec.event_target.len()),
        &spec.event_target,
        spec.derivative_guard,
    )?;

    let family = LatentBinaryFamily {
        event_target: spec.event_target.clone(),
        weights: spec.weights.clone(),
        latent_sd,
        hazard_loading,
        entry_at_origin: spec.age_entry.mapv(|age| age <= ENTRY_AT_ORIGIN_THRESHOLD),
        unloaded_mass_entry: spec.unloaded_mass_entry.clone(),
        unloaded_mass_exit: spec.unloaded_mass_exit.clone(),
        x_time_entry: time_prepared.design_entry.clone(),
        x_time_exit: time_prepared.design_exit.clone(),
        x_mean: mean_design.design.clone(),
        time_derivative_guard_rows: time_prepared.derivative_guard_rows.clone(),
        kernels: Arc::new(KernelStore::new(spec.event_target.len())),
        baseline_theta_rows: None,
        jeffreys_armed: true,
    };

    let blocks = vec![
        build_time_blockspec(&time_prepared, &spec.time_block),
        build_mean_blockspec(&mean_design, mean_offset),
    ];
    // The binary deployment selects its baseline chart together with ρ, as the
    // survival family does (#2714).
    let chart = crate::survival::construction::LatentSurvivalFrozenOffsetChart::new(
        &spec.age_entry,
        &spec.age_exit,
        None,
        &spec.baseline_config,
        hazard_loading,
        &spec.time_block.offset_entry,
        &spec.time_block.offset_exit,
        &spec.time_block.derivative_offset_exit,
        &Array1::zeros(spec.event_target.len()),
    )
    .map_err(FitFailure::invariant)?;
    let (fit, baseline_config) = match chart {
        Some(chart) => {
            let solved = fit_latent_baseline_axes(
                data,
                &family,
                &blocks,
                &spec.meanspec,
                &time_prepared.guard_design,
                spec.derivative_guard,
                &chart,
                options,
            )?;
            (solved.0, solved.2)
        }
        None => {
            let fit = fit_custom_family_arming_on_evidence(&family, &blocks, options)?;
            (fit, spec.baseline_config.clone())
        }
    };
    Ok(LatentBinaryTermFitResult {
        fit,
        design: mean_design,
        resolvedspec,
        baseline_config,
    })
}

/// Latent-survival adapter for the shared [`LatentIntervalModel`] driver.
///
/// Survival permits [`FrailtyScale::Learned`] and carries the
/// per-row unloaded baseline hazard at exit (which feeds the exact-event
/// loaded/unloaded split); everything else is validated by the shared engine.
struct LatentSurvivalModel;

impl LatentIntervalModel for LatentSurvivalModel {
    fn context() -> &'static str {
        "latent-survival"
    }

    fn allows_interval() -> bool {
        true
    }

    fn frailty_policy(
        frailty: &FrailtySpec,
    ) -> Result<LatentFrailtyResolution, LatentSurvivalError> {
        frailty
            .validate()
            .map_err(|err| LatentSurvivalError::InvalidFrailty {
                reason: err.to_string(),
            })?;
        match frailty {
            FrailtySpec::HazardMultiplier {
                scale,
                loading,
            } => Ok(LatentFrailtyResolution {
                scale: *scale,
                loading: *loading,
            }),
            FrailtySpec::GaussianShift { .. } => Err(LatentSurvivalError::InvalidFrailty {
                reason: "latent-survival requires HazardMultiplier frailty, not GaussianShift"
                    .to_string(),
            }),
            FrailtySpec::None => Err(LatentSurvivalError::InvalidFrailty {
                reason: "latent-survival requires a HazardMultiplier frailty specification"
                    .to_string(),
            }),
        }
    }
}

fn validate_latent_survival_inputs(
    data: ArrayView2<'_, f64>,
    spec: &LatentSurvivalTermSpec,
    frailty: &FrailtySpec,
) -> Result<FrailtyScale, LatentSurvivalError> {
    let row = LatentIntervalRowView {
        frailty,
        age_entry: &spec.age_entry,
        age_exit: &spec.age_exit,
        event_target: &spec.event_target,
        weights: &spec.weights,
        unloaded_mass_entry: &spec.unloaded_mass_entry,
        unloaded_mass_exit: &spec.unloaded_mass_exit,
        unloaded_hazard_exit: Some(&spec.unloaded_hazard_exit),
        mean_offset: &spec.mean_offset,
        derivative_guard: spec.derivative_guard,
        time_block: &spec.time_block,
    };
    validate_latent_interval_inputs::<LatentSurvivalModel>(data, &row)
}

pub(crate) fn validate_unloaded_components_for_loading(
    context: &str,
    row_index: usize,
    loading: HazardLoading,
    unloaded_entry: f64,
    unloaded_exit: f64,
    unloaded_hazard: Option<f64>,
) -> Result<(), LatentSurvivalError> {
    match loading {
        HazardLoading::Full => {
            if unloaded_entry != 0.0
                || unloaded_exit != 0.0
                || unloaded_hazard.is_some_and(|hazard| hazard != 0.0)
            {
                return Err(LatentSurvivalError::InvalidDataset {
                    reason: format!(
                        "{context} row {} uses full hazard loading, so unloaded components must be exactly zero; got entry_mass={}, exit_mass={}, exit_hazard={}",
                        row_index + 1,
                        unloaded_entry,
                        unloaded_exit,
                        unloaded_hazard.unwrap_or(0.0)
                    ),
                });
            }
        }
        HazardLoading::LoadedVsUnloaded => {}
    }
    Ok(())
}

/// Latent-binary adapter for the shared [`LatentIntervalModel`] driver.
///
/// Binary never evaluates an exact event, so it requires a finite *fixed*
/// latent sigma (via [`fixed_latent_hazard_frailty_typed`]) and carries no
/// per-row unloaded hazard; every other invariant is validated by the shared
/// engine.
struct LatentBinaryModel;

impl LatentIntervalModel for LatentBinaryModel {
    fn context() -> &'static str {
        "latent-binary"
    }

    fn frailty_policy(
        frailty: &FrailtySpec,
    ) -> Result<LatentFrailtyResolution, LatentSurvivalError> {
        let (sigma, loading) = fixed_latent_hazard_frailty_typed(frailty, "latent-binary")?;
        Ok(LatentFrailtyResolution {
            scale: FrailtyScale::Fixed { sigma },
            loading,
        })
    }
}

fn validate_latent_binary_inputs(
    data: ArrayView2<'_, f64>,
    spec: &LatentBinaryTermSpec,
    frailty: &FrailtySpec,
) -> Result<f64, LatentSurvivalError> {
    let row = LatentIntervalRowView {
        frailty,
        age_entry: &spec.age_entry,
        age_exit: &spec.age_exit,
        event_target: &spec.event_target,
        weights: &spec.weights,
        unloaded_mass_entry: &spec.unloaded_mass_entry,
        unloaded_mass_exit: &spec.unloaded_mass_exit,
        unloaded_hazard_exit: None,
        mean_offset: &spec.mean_offset,
        derivative_guard: spec.derivative_guard,
        time_block: &spec.time_block,
    };
    match validate_latent_interval_inputs::<LatentBinaryModel>(data, &row)? {
        FrailtyScale::Fixed { sigma } => Ok(sigma),
        FrailtyScale::Learned { .. } => Err(LatentSurvivalError::InvalidFrailty {
            reason: "latent-binary requires a fixed latent sigma".to_string(),
        }),
    }
}

/// What the time guard keeps above its floor, read off one set of time channels:
/// the rate `q̇` at every exit and, on an interval row, the rise `q(R) − q(L)`. The
/// likelihood `log[S(L) − S(R)]` exists only where `q` rises from `L` to `R`, which
/// the rates at the exits alone do not give.
fn guarded_by_time(
    event_codes: &Array1<u8>,
    rate: ArrayView1<'_, f64>,
    left: ArrayView1<'_, f64>,
    right: ArrayView1<'_, f64>,
) -> Array1<f64> {
    let rises = event_codes
        .iter()
        .enumerate()
        .filter(|(_, code)| **code == LATENT_SURVIVAL_EVENT_INTERVAL)
        .map(|(row, _)| right[row] - left[row]);
    rate.iter().copied().chain(rises).collect()
}

fn prepare_latent_time_block(
    input: &TimeBlockInput,
    design_right: Option<&DesignMatrix>,
    offset_right: &Array1<f64>,
    event_codes: &Array1<u8>,
    derivative_guard: f64,
) -> Result<PreparedLatentTimeBlock, LatentSurvivalError> {
    let design_entry = input
        .design_entry
        .try_to_dense_by_chunks("latent survival entry time design")?;
    let design_exit = input
        .design_exit
        .try_to_dense_by_chunks("latent survival exit time design")?;
    let design_derivative_exit = input
        .design_derivative_exit
        .try_to_dense_by_chunks("latent survival derivative time design")?;
    // The interval upper-bound design shares the time-block coefficients with
    // the exit design; when the data has no interval rows we reuse the exit
    // design so `q_right` stays well-defined (its likelihood contribution is
    // gated off for non-interval rows). When present it must match the exit
    // design's shape (same basis, evaluated at R).
    let design_right = match design_right {
        Some(matrix) => {
            let dense =
                matrix.try_to_dense_by_chunks("latent survival interval right time design")?;
            if dense.nrows() != design_exit.nrows() || dense.ncols() != design_exit.ncols() {
                return Err(LatentSurvivalError::InvalidDataset {
                    reason: format!(
                        "latent survival interval right time design must match exit design shape \
                         {:?}, got {:?}",
                        design_exit.dim(),
                        dense.dim()
                    ),
                });
            }
            dense
        }
        None => design_exit.clone(),
    };
    let guard_offset = guarded_by_time(
        event_codes,
        input.derivative_offset_exit.view(),
        input.offset_exit.view(),
        offset_right.view(),
    );
    let mut guard_design = Array2::zeros((guard_offset.len(), design_exit.ncols()));
    for (column, mut guarded) in guard_design.columns_mut().into_iter().enumerate() {
        guarded.assign(&guarded_by_time(
            event_codes,
            design_derivative_exit.column(column),
            design_exit.column(column),
            design_right.column(column),
        ));
    }
    let guard_design = DesignMatrix::from(guard_design);
    let derivative_guard_rows =
        time_derivative_guard_rows(&guard_design, &guard_offset, derivative_guard)?;
    let initial_beta = match derivative_guard_rows.as_ref() {
        // `project_onto_linear_constraints` validates that any supplied
        // `initial_beta` matches `design_exit.ncols()`; surface a mismatch as a
        // structured error rather than letting an ndarray broadcast panic
        // (issue #374).
        Some(rows) => Some(project_onto_linear_constraints(
            design_exit.ncols(),
            &rows.constraints,
            input.initial_beta.as_ref(),
        )?),
        None => None,
    };
    Ok(PreparedLatentTimeBlock {
        design_entry,
        design_exit,
        design_derivative_exit,
        design_right,
        guard_design,
        derivative_guard_rows,
        penalties: input.penalties.clone(),
        initial_beta,
    })
}

fn stack_rows(blocks: &[&Array2<f64>]) -> Array2<f64> {
    let ncols = blocks.first().map_or(0, |m| m.ncols());
    let nrows = blocks.iter().map(|m| m.nrows()).sum();
    let mut out = Array2::<f64>::zeros((nrows, ncols));
    let mut row = 0usize;
    for block in blocks {
        let end = row + block.nrows();
        out.slice_mut(s![row..end, ..]).assign(block);
        row = end;
    }
    out
}

fn build_time_blockspec(
    prepared: &PreparedLatentTimeBlock,
    input: &TimeBlockInput,
) -> ParameterBlockSpec {
    // The solver produces a `3·n`-long time `eta` (the `[entry; exit; deriv]`
    // channel stack that `split_time_eta` slices). That stacked operator is
    // the eta-producing matrix and so belongs in `stacked_design`, paired with
    // the matching `3·n`-row stacked offset. The audit / shape-policy invariant
    // `design.nrows() == n_obs` is satisfied by exposing the single-channel
    // n-row exit design as `design`; the audit never inspects `stacked_design`.
    let stacked_design = stack_rows(&[
        &prepared.design_entry,
        &prepared.design_exit,
        &prepared.design_derivative_exit,
    ]);
    let stacked_offset = gam_linalg::utils::stack_offsets(&[
        &input.offset_entry,
        &input.offset_exit,
        &input.derivative_offset_exit,
    ]);
    ParameterBlockSpec {
        name: "time_transform".to_string(),
        design: DesignMatrix::Dense(DenseDesignMatrix::from(Arc::new(
            prepared.design_exit.clone(),
        ))),
        offset: input.offset_exit.clone(),
        penalties: prepared
            .penalties
            .iter()
            .cloned()
            .map(PenaltyMatrix::Dense)
            .collect(),
        nullspace_dims: input.nullspace_dims.clone(),
        initial_log_lambdas: input
            .initial_log_lambdas
            .clone()
            .unwrap_or_else(|| Array1::zeros(prepared.penalties.len())),
        initial_beta: prepared.initial_beta.clone(),
        // Canonical-gauge ownership for the latent-survival joint design: the
        // time-transform block carries the structural monotone baseline that
        // anchors the parameterisation, so it owns any shared constant
        // direction (strictly higher than `mean`/`log_sigma` at 100). This
        // matches the survival location-scale gauge contract (time highest).
        gauge_priority: 200,
        jacobian_callback: None,
        stacked_design: Some(DesignMatrix::Dense(DenseDesignMatrix::from(Arc::new(
            stacked_design,
        )))),
        stacked_offset: Some(stacked_offset),
    }
}

fn build_mean_blockspec(design: &TermCollectionDesign, offset: Array1<f64>) -> ParameterBlockSpec {
    ParameterBlockSpec {
        name: "mean".to_string(),
        design: design.design.clone(),
        offset,
        penalties: design.penalties_as_penalty_matrix(),
        nullspace_dims: design.nullspace_dims.clone(),
        initial_log_lambdas: Array1::zeros(design.penalties.len()),
        initial_beta: None,
        // Strictly below `time_transform` (200) so any constant direction
        // shared between the monotone time baseline and the mean intercept is
        // deterministically attributable to the lower-priority `mean` block by
        // the identifiability audit, as in survival location-scale (#366, #556).
        gauge_priority: 150,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    }
}

fn build_log_sigma_blockspec(initial_sigma: f64, n_obs: usize) -> ParameterBlockSpec {
    ParameterBlockSpec {
        name: "log_sigma".to_string(),
        // The frailty/dispersion scale is a single GLOBAL hyperparameter (one free
        // coefficient), but the identifiability audit — and the canonical-row
        // architecture generally — require every block's effective Jacobian to carry
        // `n_obs` rows. A global scalar is realised the same way the survival
        // location-scale `log_sigma` block is (see `BinomialLocationScaleFamily`): an
        // `n_obs × 1` constant column of ones, so `eta = design · β` is the same scalar
        // broadcast to every observation. This keeps it a single free parameter while
        // exposing the `n_obs`-row shape the audit checks, and `latent_sd` reads
        // `eta[0]` — identical across rows by construction.
        design: DesignMatrix::Dense(DenseDesignMatrix::from(Arc::new(Array2::from_elem(
            (n_obs, 1),
            1.0,
        )))),
        offset: Array1::zeros(n_obs),
        penalties: vec![],
        nullspace_dims: vec![],
        initial_log_lambdas: Array1::zeros(0),
        initial_beta: Some(Array1::from_elem(
            1,
            exp_sigma_eta_for_sigma_scalar(initial_sigma),
        )),
        // Lowest of the three (time=200, mean=150): the learnable-scale channel
        // yields any shared constant to the location blocks.
        gauge_priority: 120,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    }
}

/// Install the Marra & Wood function-space null-space shrinkage penalty (the
/// "double penalty") on the latent-survival time block, so the monotone I-spline
/// baseline's unpenalized affine null direction carries its own REML-selected
/// curvature instead of being left flat.
///
/// The I-spline value-space penalty `S_I = Lᵀ S_B[1:,1:] L` (see the `ISpline`
/// arm of [`crate::survival::construction::build_survival_time_basis`])
/// deliberately leaves the affine trend `d(log Λ)/d(log t)` in its 1-D null space
/// (`constant γ ↦ affine log Λ ↦ D₂ = 0`, gam#1076): on an event-rich fit the
/// likelihood identifies that trend, so penalizing it would only bias the
/// baseline. But the interval-censored warm-start evaluates the same direction
/// where the surrogate likelihood has no curvature there — the
/// right-censored-at-`L` surrogate has no finite failures at all, and the
/// finite-lower-endpoint surrogate's grid-tied events leave `Jᵀ W J` near-flat
/// along the affine mode — so the MAP is non-unique and the fit refuses
/// at convergence.
///
/// The shared [`gam_terms::basis::function_space_nullspace_shrinkage`] builds the
/// function-metric ridge `G Z (ZᵀGZ)⁻¹ ZᵀG` (`Z` spanning the primary penalty's
/// null space, `G` the endpoint-averaged basis Gram), whose range is exactly that
/// null direction, so `nᵀ S n > 0` there. It is a *second* REML coordinate:
/// where the affine trend is identified by the data REML drives its λ toward zero
/// (no bias — the gam#1076 behaviour is preserved), and where it is not (the
/// interval warm-start) the ridge supplies the curvature that makes the MAP
/// unique. Returns `Ok(false)` when the block carries no penalty with a null
/// space (nothing to cover).
fn install_latent_time_nullspace_shrinkage_penalty(
    time_block: &mut TimeBlockInput,
) -> Result<bool, String> {
    let p = time_block.design_exit.ncols();
    if p == 0 || time_block.penalties.is_empty() {
        return Ok(false);
    }
    if time_block.nullspace_dims.len() != time_block.penalties.len() {
        return Err(format!(
            "latent-survival time_block nullspace_dims length {} does not match penalties {}",
            time_block.nullspace_dims.len(),
            time_block.penalties.len(),
        ));
    }

    // Aggregate the existing wiggliness penalties, each normalized by its own
    // max-abs scale so the shared null space (not a scale-weighted average) is
    // what the ridge covers. Mirrors the marginal-slope installer.
    let mut aggregate = Array2::<f64>::zeros((p, p));
    for (idx, penalty) in time_block.penalties.iter().enumerate() {
        if penalty.nrows() != p || penalty.ncols() != p {
            return Err(format!(
                "latent-survival time_block penalty {idx} must be {p}x{p}, got {}x{}",
                penalty.nrows(),
                penalty.ncols(),
            ));
        }
        let scale = penalty
            .iter()
            .try_fold(0.0_f64, |acc, &value| {
                value.is_finite().then_some(acc.max(value.abs()))
            })
            .ok_or_else(|| {
                format!("latent-survival time_block penalty {idx} contains non-finite values")
            })?;
        if scale > 0.0 {
            ndarray::Zip::from(&mut aggregate)
                .and(penalty)
                .for_each(|agg, &value| *agg += value / scale);
        }
    }

    // Endpoint-averaged function metric: entry and exit are the two value
    // channels through which the baseline enters the survival likelihood, so
    // averaging their Grams makes the ridge invariant to whole-sample
    // replication and covariant under any coefficient-chart change
    // (`G -> MᵀGM`), exactly like the marginal-slope time-block ridge.
    if time_block.design_entry.ncols() != p {
        return Err(format!(
            "latent-survival time_block entry design has {} columns, expected {p}",
            time_block.design_entry.ncols(),
        ));
    }
    let entry_mass = time_block.design_entry.nrows();
    let exit_mass = time_block.design_exit.nrows();
    let total_mass = entry_mass.saturating_add(exit_mass);
    if total_mass == 0 {
        return Err(
            "latent-survival time_block cannot define a function metric from zero endpoint rows"
                .to_string(),
        );
    }
    let entry_gram = time_block
        .design_entry
        .diag_xtw_x(&Array1::ones(entry_mass))
        .map_err(|err| format!("latent-survival time_block entry function Gram: {err}"))?;
    let exit_gram = time_block
        .design_exit
        .diag_xtw_x(&Array1::ones(exit_mass))
        .map_err(|err| format!("latent-survival time_block exit function Gram: {err}"))?;
    let function_gram = (entry_gram + exit_gram).mapv(|value| value / total_mass as f64);

    let Some(shrinkage) =
        gam_terms::basis::function_space_nullspace_shrinkage(&aggregate, &function_gram)
            .map_err(|err| format!("latent-survival time_block nullspace shrinkage: {err}"))?
    else {
        return Ok(false);
    };
    if shrinkage.nrows() != p || shrinkage.ncols() != p {
        return Err(format!(
            "latent-survival time_block nullspace shrinkage penalty must be {p}x{p}, got {}x{}",
            shrinkage.nrows(),
            shrinkage.ncols(),
        ));
    }
    time_block.penalties.push(shrinkage);
    time_block.nullspace_dims.push(0);
    // Keep the seed ρ vector consistent with the widened penalty list. The
    // latent block builder reads `initial_log_lambdas` directly (unlike the
    // marginal-slope path, which rebuilds its seed from the penalty list), so a
    // `Some` seed must gain a coordinate for the new null-space penalty; seed it
    // at the same smoothing scale as the existing time penalties.
    if let Some(seeds) = time_block.initial_log_lambdas.as_mut() {
        let seed = seeds.iter().copied().last().unwrap_or(0.0);
        let mut widened = seeds.to_vec();
        widened.push(seed);
        *seeds = Array1::from_vec(widened);
    }
    Ok(true)
}

// [#780 line-count gate] The row kernel's jet machinery lives in the sibling
// `row_kernel_jets.rs`, inlined here so it keeps the SAME module scope.
include!("row_kernel_jets.rs");

#[cfg(test)]
mod tests_multidir_row {
    use super::tests_multidir_kernel::{LatentMultiDirJet, latent_kernel_sum_log_jet};
    use super::*;

    pub(super) fn latent_survival_row_primary_log_jet_multidir_reference(
        kernels: RowKernels<'_>,
        row: &LatentSurvivalRow,
        point: LatentSurvivalPrimaryPoint,
        directions: &[LatentSurvivalPrimaryDirection],
    ) -> Result<LatentMultiDirJet, String> {
        let LatentSurvivalPrimaryPoint {
            q_entry,
            q_exit,
            qdot_exit,
            mu,
            sigma,
            ..
        } = point;
        let log_sigma_factor = point.log_sigma_factor();
        let entry_state = LatentKernelPrimaryState {
            q: q_entry,
            qdot: 1.0,
            mu,
            sigma,
            log_sigma_factor,
        };
        let entry_directions = directions
            .iter()
            .copied()
            .map(latent_survival_map_entry_direction)
            .collect::<Vec<_>>();

        let denominator = latent_kernel_sum_log_jet(
            kernels,
            &[LatentKernelPrimaryTerm {
                coeff: 1.0,
                q_exp: 0,
                qdot_power: 0,
                tau_exp: 0,
                k: 0,
            }],
            entry_state,
            &entry_directions,
            "latent survival denominator",
        )?;

        // The numerator for right-censoring / exact events is a single-state log-sum
        // kernel at the exit mass. Interval censoring is the difference of two
        // single-state kernels at DIFFERENT masses (L at `q_exit`, R at `q_right`),
        // so it is assembled by `latent_survival_interval_numerator_log_jet` below.
        let numerator = match row.event_type {
            LatentSurvivalEventType::RightCensored | LatentSurvivalEventType::ExactEvent => {
                let exit_state = LatentKernelPrimaryState {
                    q: q_exit,
                    qdot: qdot_exit,
                    mu,
                    sigma,
                    log_sigma_factor,
                };
                let exit_directions = directions
                    .iter()
                    .copied()
                    .map(|dir| latent_survival_map_exit_direction(dir, row.event_type))
                    .collect::<Vec<_>>();
                let numerator_terms = match row.event_type {
                    LatentSurvivalEventType::RightCensored => vec![LatentKernelPrimaryTerm {
                        coeff: 1.0,
                        q_exp: 0,
                        qdot_power: 0,
                        tau_exp: 0,
                        k: 0,
                    }],
                    LatentSurvivalEventType::ExactEvent => {
                        let mut terms = Vec::new();
                        if row.hazard_unloaded > 0.0 {
                            terms.push(LatentKernelPrimaryTerm {
                                coeff: row.hazard_unloaded,
                                q_exp: 0,
                                qdot_power: 0,
                                tau_exp: 0,
                                k: 0,
                            });
                        }
                        terms.push(LatentKernelPrimaryTerm {
                            coeff: 1.0,
                            q_exp: 1,
                            qdot_power: 1,
                            tau_exp: 0,
                            k: 1,
                        });
                        terms
                    }
                    LatentSurvivalEventType::IntervalCensored => {
                        // Interval-censored rows are routed to the dedicated two-state
                        // numerator branch (the outer match arm below), so this inner
                        // arm is not reached; a clean error rather than a panic guards
                        // against a future routing change.
                        return Err(
                            "interval-censored row reached the single-state numerator branch; \
                         it must take the dedicated two-state branch"
                                .to_string(),
                        );
                    }
                };
                latent_kernel_sum_log_jet(
                    kernels,
                    &numerator_terms,
                    exit_state,
                    &exit_directions,
                    "latent survival numerator",
                )?
            }
            LatentSurvivalEventType::IntervalCensored => {
                latent_survival_interval_numerator_log_jet_multidir_reference(
                    kernels, row, point, directions,
                )?
            }
        };

        let mut total = numerator.add(&denominator.scale(-1.0));
        // For interval rows the unloaded exit mass is folded into the per-boundary
        // coefficients `exp(-mass_unloaded_{left,right})` inside the two-state
        // numerator, so only the (constant) unloaded-entry term remains here; for
        // right-censoring / exact events the exit/entry unloaded masses are an
        // additive constant on the log-likelihood.
        match row.event_type {
            LatentSurvivalEventType::IntervalCensored => {
                total.coeffs[0] += row.mass_unloaded_entry;
            }
            _ => {
                total.coeffs[0] += -row.mass_unloaded_exit + row.mass_unloaded_entry;
            }
        }
        Ok(total)
    }

    /// Interval-censored numerator jet `log[ c_L·K_{0,M_L} − c_R·K_{0,M_R} ]` where
    /// `M_L = exp(q_exit)`, `M_R = exp(q_right)`, `c_L = exp(-mass_unloaded_left)`
    /// and `c_R = exp(-mass_unloaded_right)`.
    ///
    /// The two boundary kernels use distinct states and direction maps, but their
    /// difference stays in log space:
    ///
    /// ```text
    /// log(c_L K_L - c_R K_R)
    ///   = log(c_L K_L) + log1mexp(log(c_R K_R) - log(c_L K_L)).
    /// ```
    ///
    /// The same certified unary stack as production is composed over the
    /// multi-direction oracle, so absolute tail mass cannot underflow and the
    /// reference cannot silently publish a non-finite higher coefficient.
    fn latent_survival_interval_numerator_log_jet_multidir_reference(
        kernels: RowKernels<'_>,
        row: &LatentSurvivalRow,
        point: LatentSurvivalPrimaryPoint,
        directions: &[LatentSurvivalPrimaryDirection],
    ) -> Result<LatentMultiDirJet, String> {
        let LatentSurvivalPrimaryPoint {
            q_exit,
            q_right,
            mu,
            sigma,
            ..
        } = point;
        let log_sigma_factor = point.log_sigma_factor();
        let single_k0 = [LatentKernelPrimaryTerm {
            coeff: 1.0,
            q_exp: 0,
            qdot_power: 0,
            tau_exp: 0,
            k: 0,
        }];

        let left_state = LatentKernelPrimaryState {
            q: q_exit,
            qdot: 1.0,
            mu,
            sigma,
            log_sigma_factor,
        };
        let right_state = LatentKernelPrimaryState {
            q: q_right,
            qdot: 1.0,
            mu,
            sigma,
            log_sigma_factor,
        };
        let left_directions = directions
            .iter()
            .copied()
            .map(latent_survival_map_left_direction)
            .collect::<Vec<_>>();
        let right_directions = directions
            .iter()
            .copied()
            .map(latent_survival_map_right_direction)
            .collect::<Vec<_>>();

        let log_left = latent_kernel_sum_log_jet(
            kernels,
            &single_k0,
            left_state,
            &left_directions,
            "latent survival interval left boundary",
        )?;
        let log_right = latent_kernel_sum_log_jet(
            kernels,
            &single_k0,
            right_state,
            &right_directions,
            "latent survival interval right boundary",
        )?;

        // `LatentMultiDirJet` is not a `JetField`, so spell out the same
        // log-domain identity while sharing the certified unary derivative
        // stack with production.
        let weighted_left = log_left.add(&LatentMultiDirJet::constant(
            directions.len(),
            -row.mass_unloaded_left,
        ));
        let weighted_right = log_right.add(&LatentMultiDirJet::constant(
            directions.len(),
            -row.mass_unloaded_right,
        ));
        let delta = weighted_right.sub(&weighted_left);
        let delta_value = delta.coeff(0);
        if !(delta_value.is_finite() && delta_value < 0.0) {
            return Err(LatentSurvivalError::NumericalFailure {
                reason: format!(
                    "latent survival interval numerator must be a positive \
                     survival-mass difference: log(c_L*K0(M_L))={:?}, \
                     log(c_R*K0(M_R))={:?}; require M_L < M_R (i.e. L < R)",
                    weighted_left.coeff(0),
                    weighted_right.coeff(0),
                ),
            }
            .to_string());
        }
        let derivatives = latent_unary_derivatives_log1mexp_negative(
            delta_value,
            directions.len(),
            "latent survival interval numerator",
        )
        .map_err(|error| error.to_string())?;
        let out = weighted_left.add(&delta.compose_unary(derivatives));
        if !out.coeffs.iter().all(|value| value.is_finite()) {
            return Err(LatentSurvivalError::NumericalFailure {
                reason: format!(
                    "latent survival interval numerator derivative jet is not \
                     representable at log-boundary gap {delta_value:?}"
                ),
            }
            .to_string());
        }
        Ok(out)
    }
}

/// The single latent-survival row program, instantiated at an order-two,
/// one-seed, or two-seed backend.  Event dispatch and the interval
/// log-difference are intentionally expressed once here; a backend changes only
/// the derivative layout used to lift each analytic kernel-sum primitive.
fn latent_survival_row_primary_jet<const K: usize, B: LatentPrimaryJetBackend<K>>(
    backend: &B,
    kernels: RowKernels<'_>,
    row: &LatentSurvivalRow,
    point: LatentSurvivalPrimaryPoint,
) -> Result<B::Jet, LatentSurvivalError> {
    let LatentSurvivalPrimaryPoint {
        q_entry,
        q_exit,
        qdot_exit,
        mu,
        sigma,
        ..
    } = point;
    let log_sigma_factor = point.log_sigma_factor();
    let entry_state = LatentKernelPrimaryState {
        q: q_entry,
        qdot: 1.0,
        mu,
        sigma,
        log_sigma_factor,
    };
    let entry_directions: [LatentKernelPrimaryDirection; K] = std::array::from_fn(|a| {
        latent_survival_map_entry_direction(latent_survival_basis_direction(a))
    });
    let denominator = if row.mass_entry == 0.0 {
        // Entry at time zero truncates nothing.
        B::Jet::row_constant(0.0)
    } else {
        backend.kernel_sum_log(
            kernels,
            &[LatentKernelPrimaryTerm {
                coeff: 1.0,
                q_exp: 0,
                qdot_power: 0,
                tau_exp: 0,
                k: 0,
            }],
            entry_state,
            &entry_directions,
            "latent survival denominator",
        )?
    };

    let numerator = match row.event_type {
        LatentSurvivalEventType::RightCensored => {
            let exit_state = LatentKernelPrimaryState {
                q: q_exit,
                qdot: qdot_exit,
                mu,
                sigma,
                log_sigma_factor,
            };
            let exit_directions: [LatentKernelPrimaryDirection; K] = std::array::from_fn(|a| {
                latent_survival_map_exit_direction(
                    latent_survival_basis_direction(a),
                    row.event_type,
                )
            });
            backend
                .kernel_sum_log(
                    kernels,
                    &[LatentKernelPrimaryTerm {
                        coeff: 1.0,
                        q_exp: 0,
                        qdot_power: 0,
                        tau_exp: 0,
                        k: 0,
                    }],
                    exit_state,
                    &exit_directions,
                    "latent survival numerator",
                )?
        }
        LatentSurvivalEventType::ExactEvent => {
            let exit_state = LatentKernelPrimaryState {
                q: q_exit,
                qdot: qdot_exit,
                mu,
                sigma,
                log_sigma_factor,
            };
            let exit_directions: [LatentKernelPrimaryDirection; K] = std::array::from_fn(|a| {
                latent_survival_map_exit_direction(
                    latent_survival_basis_direction(a),
                    LatentSurvivalEventType::ExactEvent,
                )
            });
            // A zero unloaded-hazard term remains in this stack array but the
            // signed-log evaluator and derivative recurrences discard it.
            let numerator_terms = [
                LatentKernelPrimaryTerm {
                    coeff: row.hazard_unloaded,
                    q_exp: 0,
                    qdot_power: 0,
                    tau_exp: 0,
                    k: 0,
                },
                LatentKernelPrimaryTerm {
                    coeff: 1.0,
                    q_exp: 1,
                    qdot_power: 1,
                    tau_exp: 0,
                    k: 1,
                },
            ];
            backend
                .kernel_sum_log(
                    kernels,
                    &numerator_terms,
                    exit_state,
                    &exit_directions,
                    "latent survival numerator",
                )?
        }
        LatentSurvivalEventType::IntervalCensored => {
            latent_survival_interval_numerator_jet(backend, kernels, row, point)?
        }
    };

    let unloaded_offset = match row.event_type {
        LatentSurvivalEventType::IntervalCensored => row.mass_unloaded_entry,
        _ => -row.mass_unloaded_exit + row.mass_unloaded_entry,
    };
    Ok(numerator
        .row_sub(&denominator)
        .row_add(&B::Jet::row_constant(unloaded_offset)))
}

fn latent_survival_interval_numerator_jet<const K: usize, B: LatentPrimaryJetBackend<K>>(
    backend: &B,
    kernels: RowKernels<'_>,
    row: &LatentSurvivalRow,
    point: LatentSurvivalPrimaryPoint,
) -> Result<B::Jet, LatentSurvivalError> {
    let LatentSurvivalPrimaryPoint {
        q_exit,
        q_right,
        mu,
        sigma,
        ..
    } = point;
    let log_sigma_factor = point.log_sigma_factor();
    let single_k0 = [LatentKernelPrimaryTerm {
        coeff: 1.0,
        q_exp: 0,
        qdot_power: 0,
        tau_exp: 0,
        k: 0,
    }];
    let left_state = LatentKernelPrimaryState {
        q: q_exit,
        qdot: 1.0,
        mu,
        sigma,
        log_sigma_factor,
    };
    let right_state = LatentKernelPrimaryState {
        q: q_right,
        qdot: 1.0,
        mu,
        sigma,
        log_sigma_factor,
    };
    let left_directions: [LatentKernelPrimaryDirection; K] = std::array::from_fn(|a| {
        latent_survival_map_left_direction(latent_survival_basis_direction(a))
    });
    let right_directions: [LatentKernelPrimaryDirection; K] = std::array::from_fn(|a| {
        latent_survival_map_right_direction(latent_survival_basis_direction(a))
    });
    let log_left = backend
        .kernel_sum_log(
            kernels,
            &single_k0,
            left_state,
            &left_directions,
            "latent survival interval left boundary",
        )?;
    let log_right = backend
        .kernel_sum_log(
            kernels,
            &single_k0,
            right_state,
            &right_directions,
            "latent survival interval right boundary",
        )?;

    latent_survival_positive_log_difference_jet(
        &log_left,
        -row.mass_unloaded_left,
        &log_right,
        -row.mass_unloaded_right,
        backend.derivative_order(),
        "latent survival interval numerator",
        |jet| backend.all_channels_finite(jet),
    )
}

/// Log-likelihood, gradient and negative Hessian of one row in its primary
/// coordinates.
///
/// Along `log σ` these are `σ²∂_a²` and `2σ²∂_a² + σ⁴∂_a⁴` of the kernel. Each is
/// one integral once `σ` is large, so their error stays of order `ε` where the
/// same sums over the rungs lose a factor `σ⁵`; [`latent_kernel_evaluate_terms`]
/// takes whichever is more exact (#2566).
fn latent_survival_row_primary_gradient_hessian(
    kernels: RowKernels<'_>,
    row: &LatentSurvivalRow,
    point: LatentSurvivalPrimaryPoint,
    include_log_sigma: bool,
) -> Result<(f64, Array1<f64>, Array2<f64>), LatentSurvivalError> {
    if include_log_sigma {
        let out = latent_survival_row_primary_jet::<LATENT_SURVIVAL_PRIMARY_DIM, _>(
            &LatentOrder2Backend,
            kernels,
            row,
            point,
        )?;
        let out_gradient = out.g();
        let hessian = out.h();
        Ok((
            out.value(),
            Array1::from_shape_fn(LATENT_SURVIVAL_PRIMARY_DIM, |a| out_gradient[a]),
            Array2::from_shape_fn(
                (LATENT_SURVIVAL_PRIMARY_DIM, LATENT_SURVIVAL_PRIMARY_DIM),
                |(a, b)| -hessian[a][b],
            ),
        ))
    } else {
        let out = latent_survival_row_primary_jet::<LATENT_SURVIVAL_PRIMARY_LOG_SIGMA, _>(
            &LatentOrder2Backend,
            kernels,
            row,
            point,
        )?;
        let out_gradient = out.g();
        let out_hessian = out.h();
        Ok((
            out.value(),
            Array1::from_shape_fn(LATENT_SURVIVAL_PRIMARY_DIM, |a| {
                if a < LATENT_SURVIVAL_PRIMARY_LOG_SIGMA {
                    out_gradient[a]
                } else {
                    0.0
                }
            }),
            Array2::from_shape_fn(
                (LATENT_SURVIVAL_PRIMARY_DIM, LATENT_SURVIVAL_PRIMARY_DIM),
                |(a, b)| {
                    if a < LATENT_SURVIVAL_PRIMARY_LOG_SIGMA
                        && b < LATENT_SURVIVAL_PRIMARY_LOG_SIGMA
                    {
                        -out_hessian[a][b]
                    } else {
                        0.0
                    }
                },
            ),
        ))
    }
}

/// The row log-likelihood, on the SAME surface as
/// [`latent_survival_row_primary_gradient_hessian`]'s value channel — and, on a
/// bundle whose basis does not depend on the derivative request, bit-identical
/// to it (#2714).
///
/// The `include_log_sigma` switch selects the same `K` the gradient/Hessian
/// entry point selects, because `K` is what sizes the kernel bundle.
fn latent_survival_row_primary_value(
    kernels: RowKernels<'_>,
    row: &LatentSurvivalRow,
    point: LatentSurvivalPrimaryPoint,
    include_log_sigma: bool,
) -> Result<f64, LatentSurvivalError> {
    if include_log_sigma {
        latent_survival_row_primary_jet::<LATENT_SURVIVAL_PRIMARY_DIM, _>(
            &LatentValueBackend,
            kernels,
            row,
            point,
        )
        .map(|jet| jet.value())
    } else {
        latent_survival_row_primary_jet::<LATENT_SURVIVAL_PRIMARY_LOG_SIGMA, _>(
            &LatentValueBackend,
            kernels,
            row,
            point,
        )
        .map(|jet| jet.value())
    }
}

/// Log-probability of staying event-free from entry to exit under a frailty of
/// standard deviation `sigma`: the value of the right-censored row the latent
/// families fit, at `q = log` loaded cumulative mass.
pub fn latent_window_log_survival(
    quadctx: &QuadratureContext,
    (q_entry, q_exit): (f64, f64),
    (unloaded_mass_entry, unloaded_mass_exit): (f64, f64),
    mu: f64,
    sigma: f64,
) -> Result<f64, LatentSurvivalError> {
    let row = LatentSurvivalRow::right_censored(
        q_entry.exp(),
        q_exit.exp(),
        unloaded_mass_entry,
        unloaded_mass_exit,
    );
    row.validate()
        .map_err(|error| LatentSurvivalError::InvalidDataset {
            reason: error.to_string(),
        })?;
    let point = LatentSurvivalPrimaryPoint {
        q_entry,
        q_exit,
        qdot_exit: 1.0,
        q_right: q_exit,
        mu,
        sigma,
    };
    latent_survival_row_primary_value(RowKernels::once(quadctx), &row, point, false)
}

/// Log-likelihood of one row at `mu` and `sigma`, its derivative along `log σ`,
/// and minus its second derivative there, from the row the latent families fit.
pub fn latent_survival_row_frailty_score(
    quadctx: &QuadratureContext,
    row: &LatentSurvivalRow,
    mu: f64,
    sigma: f64,
) -> Result<[f64; 3], LatentSurvivalError> {
    row.validate()
        .map_err(|error| LatentSurvivalError::InvalidDataset {
            reason: error.to_string(),
        })?;
    let (exit, right, qdot_exit) = match row.event_type {
        LatentSurvivalEventType::RightCensored => (row.mass_exit, row.mass_exit, 1.0),
        LatentSurvivalEventType::ExactEvent => (
            row.mass_exit,
            row.mass_exit,
            row.hazard_loaded / row.mass_exit,
        ),
        LatentSurvivalEventType::IntervalCensored => (row.mass_left, row.mass_right, 1.0),
    };
    let point = LatentSurvivalPrimaryPoint {
        q_entry: row.mass_entry.ln(),
        q_exit: exit.ln(),
        qdot_exit,
        q_right: right.ln(),
        mu,
        sigma,
    };
    let jet = latent_survival_row_primary_jet::<LATENT_SURVIVAL_PRIMARY_DIM, _>(
        &LatentOrder2Backend,
        RowKernels::once(quadctx),
        row,
        point,
    )?;
    let s = LATENT_SURVIVAL_PRIMARY_LOG_SIGMA;
    Ok([jet.value(), jet.g()[s], -jet.h()[s][s]])
}

fn latent_survival_row_primary_one_seed_fixed_sigma(
    kernels: RowKernels<'_>,
    row: &LatentSurvivalRow,
    point: LatentSurvivalPrimaryPoint,
    direction: &Array1<f64>,
) -> Result<OneSeed<LATENT_SURVIVAL_PRIMARY_LOG_SIGMA>, LatentSurvivalError> {
    let backend = LatentOneSeedBackend {
        direction: std::array::from_fn(|a| direction[a]),
    };
    latent_survival_row_primary_jet::<LATENT_SURVIVAL_PRIMARY_LOG_SIGMA, _>(
        &backend, kernels, row, point,
    )
}

fn latent_survival_row_primary_two_seed_fixed_sigma(
    kernels: RowKernels<'_>,
    row: &LatentSurvivalRow,
    point: LatentSurvivalPrimaryPoint,
    direction_u: &Array1<f64>,
    direction_v: &Array1<f64>,
) -> Result<TwoSeed<LATENT_SURVIVAL_PRIMARY_LOG_SIGMA>, LatentSurvivalError> {
    let backend = LatentTwoSeedBackend {
        direction_u: std::array::from_fn(|a| direction_u[a]),
        direction_v: std::array::from_fn(|a| direction_v[a]),
    };
    latent_survival_row_primary_jet::<LATENT_SURVIVAL_PRIMARY_LOG_SIGMA, _>(
        &backend, kernels, row, point,
    )
}

fn latent_survival_row_primary_third_contracted(
    kernels: RowKernels<'_>,
    row: &LatentSurvivalRow,
    point: LatentSurvivalPrimaryPoint,
    direction: &Array1<f64>,
    include_log_sigma: bool,
) -> Result<Array2<f64>, LatentSurvivalError> {
    if include_log_sigma {
        let backend = LatentOneSeedBackend {
            direction: std::array::from_fn(|a| direction[a]),
        };
        let out = latent_survival_row_primary_jet::<LATENT_SURVIVAL_PRIMARY_DIM, _>(
            &backend, kernels, row, point,
        )?;
        let third = out.contracted_third();
        Ok(Array2::from_shape_fn(
            (LATENT_SURVIVAL_PRIMARY_DIM, LATENT_SURVIVAL_PRIMARY_DIM),
            |(a, b)| -third[a][b],
        ))
    } else {
        let out = latent_survival_row_primary_one_seed_fixed_sigma(kernels, row, point, direction)?;
        let third = out.contracted_third();
        Ok(Array2::from_shape_fn(
            (LATENT_SURVIVAL_PRIMARY_DIM, LATENT_SURVIVAL_PRIMARY_DIM),
            |(a, b)| {
                if a < LATENT_SURVIVAL_PRIMARY_LOG_SIGMA && b < LATENT_SURVIVAL_PRIMARY_LOG_SIGMA {
                    -third[a][b]
                } else {
                    0.0
                }
            },
        ))
    }
}

/// One one-seed lift along a primary direction, read as the row's channels
/// `(∇ℓ, −∇²ℓ, −∇³ℓ[u])` and masked to the live primaries (#2714). A
/// baseline-chart axis moves only the offsets, so its row direction is a primary
/// vector and one lift serves its value, score and information derivative.
fn latent_survival_row_primary_one_seed_channels(
    kernels: RowKernels<'_>,
    row: &LatentSurvivalRow,
    point: LatentSurvivalPrimaryPoint,
    direction: &Array1<f64>,
    include_log_sigma: bool,
) -> Result<(Array1<f64>, Array2<f64>, Array2<f64>), LatentSurvivalError> {
    let dim = LATENT_SURVIVAL_PRIMARY_DIM;
    if include_log_sigma {
        let backend = LatentOneSeedBackend {
            direction: std::array::from_fn(|a| direction[a]),
        };
        let out = latent_survival_row_primary_jet::<LATENT_SURVIVAL_PRIMARY_DIM, _>(
            &backend, kernels, row, point,
        )?;
        let gradient = out.base.g();
        let hessian = out.base.h();
        let third = out.contracted_third();
        Ok((
            Array1::from_shape_fn(dim, |a| gradient[a]),
            Array2::from_shape_fn((dim, dim), |(a, b)| -hessian[a][b]),
            Array2::from_shape_fn((dim, dim), |(a, b)| -third[a][b]),
        ))
    } else {
        let out = latent_survival_row_primary_one_seed_fixed_sigma(kernels, row, point, direction)?;
        let live = |a: usize| a < LATENT_SURVIVAL_PRIMARY_LOG_SIGMA;
        let gradient = out.base.g();
        let hessian = out.base.h();
        let third = out.contracted_third();
        Ok((
            Array1::from_shape_fn(dim, |a| if live(a) { gradient[a] } else { 0.0 }),
            Array2::from_shape_fn((dim, dim), |(a, b)| {
                if live(a) && live(b) {
                    -hessian[a][b]
                } else {
                    0.0
                }
            }),
            Array2::from_shape_fn((dim, dim), |(a, b)| {
                if live(a) && live(b) {
                    -third[a][b]
                } else {
                    0.0
                }
            }),
        ))
    }
}

/// `u ↦ eᵘ/(1 − eᵘ)` with its first four derivatives at a negative log-survival
/// gap `u` (#2714).
///
/// With `ω = eᵘ/(1 − eᵘ)`: `ω′ = ω(1 + ω)`, `ω″ = ω′(1 + 2ω)`,
/// `ω‴ = 2ω′² + (1 + 2ω)ω″` and `ω⁗ = 6ω′ω″ + (1 + 2ω)ω‴`. Every term is a
/// product of positive factors, so no channel cancels.
fn latent_unary_derivatives_survival_odds(
    u: f64,
    context: &str,
) -> Result<[f64; 5], LatentSurvivalError> {
    if !(u.is_finite() && u < 0.0) {
        return Err(LatentSurvivalError::NumericalFailure {
            reason: format!("{context} requires a finite negative log-survival gap, got {u:?}"),
        });
    }
    let odds = u.exp() / -u.exp_m1();
    let spread = 1.0 + 2.0 * odds;
    let first = odds * (1.0 + odds);
    let second = first * spread;
    let third = 2.0 * first * first + spread * second;
    let fourth = 6.0 * first * second + spread * third;
    let stack = [odds, first, second, third, fourth];
    if !stack.iter().all(|value| value.is_finite()) {
        return Err(LatentSurvivalError::NumericalFailure {
            reason: format!(
                "{context} odds derivatives are not representable at log-survival gap {u:?}: {stack:?}"
            ),
        });
    }
    Ok(stack)
}

/// A loaded/unloaded row's log-likelihood derivative along the background scale
/// `ln m`, as a jet over the row primaries (#2714).
///
/// Every background component is linear in the Makeham rate `m`, so its
/// `∂/∂ln m` is itself, and the row's derivative closes on the kernel jets its
/// likelihood builds:
///
/// ```text
///   right-censored:  φ = M_U(a_in) − M_U(a_out),
///   exact event:     φ = M_U(a_in) − M_U(a_out) + h_U·K₀ / (h_U·K₀ + q̇·e^q·K₁),
///   interval:        φ = M_U(a_in) − M_U(L) + (M_U(R) − M_U(L))·ω(b − a),
/// ```
///
/// with `a = log K₀(L) − M_U(L)`, `b = log K₀(R) − M_U(R)` and
/// `ω(u) = eᵘ/(1 − eᵘ)`. The jet's gradient and Hessian are `∂_{ln m}` of the
/// row's.
fn latent_survival_row_unloaded_scale_jet<
    const K: usize,
    B: LatentPrimaryJetBackend<K, Jet: JetScalar<K>>,
>(
    backend: &B,
    kernels: RowKernels<'_>,
    row: &LatentSurvivalRow,
    point: LatentSurvivalPrimaryPoint,
) -> Result<B::Jet, LatentSurvivalError> {
    latent_survival_row_background_scale_jet(
        backend,
        kernels,
        row,
        point,
        LatentBackgroundScaleOrder::First,
    )
}

/// The background-scale derivative of order `order` of one latent survival row
/// (#2677): `φ = ∂ℓ/∂ln m` ([`latent_survival_row_unloaded_scale_jet`]) or
/// `∂φ/∂ln m = ∂²ℓ/∂(ln m)²`. Every background component is linear in `m`, so
/// `∂_{ln m}` maps each component to itself:
///
/// ```text
///   right-censored:  ∂φ = M_U(a_in) − M_U(a_out),
///   exact event:     ∂φ = M_U(a_in) − M_U(a_out) + s·(1 − s),
///   interval:        ∂φ = M_U(a_in) − M_U(L) + Δ·ω(u) − Δ²·ω′(u),
/// ```
///
/// with `s` the background share, `u = b − a` and `Δ = M_U(R) − M_U(L)`, because
/// `∂_{ln m} log s = 1 − s` and `∂_{ln m} u = −Δ`.
fn latent_survival_row_background_scale_jet<
    const K: usize,
    B: LatentPrimaryJetBackend<K, Jet: JetScalar<K>>,
>(
    backend: &B,
    kernels: RowKernels<'_>,
    row: &LatentSurvivalRow,
    point: LatentSurvivalPrimaryPoint,
    order: LatentBackgroundScaleOrder,
) -> Result<B::Jet, LatentSurvivalError> {
    let LatentSurvivalPrimaryPoint {
        q_exit,
        qdot_exit,
        q_right,
        mu,
        sigma,
        ..
    } = point;
    let log_sigma_factor = point.log_sigma_factor();
    let single_k0 = [LatentKernelPrimaryTerm {
        coeff: 1.0,
        q_exp: 0,
        qdot_power: 0,
        tau_exp: 0,
        k: 0,
    }];
    let out = match row.event_type {
        LatentSurvivalEventType::RightCensored => {
            B::Jet::constant(row.mass_unloaded_entry - row.mass_unloaded_exit)
        }
        LatentSurvivalEventType::ExactEvent => {
            if !(row.hazard_unloaded.is_finite() && row.hazard_unloaded > 0.0) {
                return Err(LatentSurvivalError::NumericalFailure {
                    reason: format!(
                        "latent survival background share requires a positive background hazard, got {:?}",
                        row.hazard_unloaded
                    ),
                });
            }
            let exit_state = LatentKernelPrimaryState {
                q: q_exit,
                qdot: qdot_exit,
                mu,
                sigma,
                log_sigma_factor,
            };
            let exit_directions: [LatentKernelPrimaryDirection; K] = std::array::from_fn(|a| {
                latent_survival_map_exit_direction(
                    latent_survival_basis_direction(a),
                    LatentSurvivalEventType::ExactEvent,
                )
            });
            let numerator = backend.kernel_sum_log(
                kernels,
                &[
                    LatentKernelPrimaryTerm {
                        coeff: row.hazard_unloaded,
                        q_exp: 0,
                        qdot_power: 0,
                        tau_exp: 0,
                        k: 0,
                    },
                    LatentKernelPrimaryTerm {
                        coeff: 1.0,
                        q_exp: 1,
                        qdot_power: 1,
                        tau_exp: 0,
                        k: 1,
                    },
                ],
                exit_state,
                &exit_directions,
                "latent survival numerator",
            )?;
            let background = backend.kernel_sum_log(
                kernels,
                &single_k0,
                exit_state,
                &exit_directions,
                "latent survival background share",
            )?;
            let log_share = background
                .sub(&numerator)
                .add(&B::Jet::constant(row.hazard_unloaded.ln()));
            let share = log_share.value().exp();
            let background_share = match order {
                LatentBackgroundScaleOrder::First => log_share.compose_unary([share; 5]),
                // `∂_{ln m} s = s·(1 − s) = eˣ − e²ˣ` at `x = log s`.
                LatentBackgroundScaleOrder::Second => {
                    log_share.compose_unary(std::array::from_fn(|k| {
                        share - f64::from(1u32 << k) * share * share
                    }))
                }
            };
            background_share.add(&B::Jet::constant(
                row.mass_unloaded_entry - row.mass_unloaded_exit,
            ))
        }
        LatentSurvivalEventType::IntervalCensored => {
            let left_state = LatentKernelPrimaryState {
                q: q_exit,
                qdot: 1.0,
                mu,
                sigma,
                log_sigma_factor,
            };
            let right_state = LatentKernelPrimaryState {
                q: q_right,
                qdot: 1.0,
                mu,
                sigma,
                log_sigma_factor,
            };
            let left_directions: [LatentKernelPrimaryDirection; K] = std::array::from_fn(|a| {
                latent_survival_map_left_direction(latent_survival_basis_direction(a))
            });
            let right_directions: [LatentKernelPrimaryDirection; K] = std::array::from_fn(|a| {
                latent_survival_map_right_direction(latent_survival_basis_direction(a))
            });
            let log_left = backend.kernel_sum_log(
                kernels,
                &single_k0,
                left_state,
                &left_directions,
                "latent survival interval left boundary",
            )?;
            let log_right = backend.kernel_sum_log(
                kernels,
                &single_k0,
                right_state,
                &right_directions,
                "latent survival interval right boundary",
            )?;
            let gap = log_right
                .add(&B::Jet::constant(-row.mass_unloaded_right))
                .sub(&log_left.add(&B::Jet::constant(-row.mass_unloaded_left)));
            let odds = latent_unary_derivatives_survival_odds(
                gap.value(),
                "latent survival interval background share",
            )?;
            let background_mass = row.mass_unloaded_right - row.mass_unloaded_left;
            let share = match order {
                LatentBackgroundScaleOrder::First => gap.compose_unary(odds).scale(background_mass),
                LatentBackgroundScaleOrder::Second => {
                    gap.compose_unary(latent_scaled_shifted_odds_stack(
                        gap.value(),
                        odds,
                        background_mass,
                        -background_mass,
                        "latent survival interval background share",
                    )?)
                }
            };
            share.add(&B::Jet::constant(
                row.mass_unloaded_entry - row.mass_unloaded_left,
            ))
        }
    };
    if !backend.all_channels_finite(&out) {
        return Err(LatentSurvivalError::NumericalFailure {
            reason: format!(
                "latent survival background share is not finite on a {:?} row",
                row.event_type
            ),
        });
    }
    Ok(out)
}

/// Which background-scale derivative a row jet reads (#2677).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LatentBackgroundScaleOrder {
    /// `φ = ∂ℓ/∂ln m`.
    First,
    /// `∂φ/∂ln m = ∂²ℓ/∂(ln m)²`.
    Second,
}

/// `∂_{ln m}` of `scale·ω(u)` when `scale` is linear in `m` and `u` moves at
/// `rate` along `ln m` (#2677): `scale·ω⁽ᵏ⁾(u) + scale·rate·ω⁽ᵏ⁺¹⁾(u)` for
/// `k = 0..4`, from the stack of [`latent_unary_derivatives_survival_odds`] and
/// `ω⁽⁵⁾ = (1 + 2ω)·ω⁗ + 8·ω′·ω‴ + 6·ω″²`.
fn latent_scaled_shifted_odds_stack(
    u: f64,
    odds: [f64; 5],
    scale: f64,
    rate: f64,
    context: &str,
) -> Result<[f64; 5], LatentSurvivalError> {
    let [omega, first, second, third, fourth] = odds;
    let fifth = (1.0 + 2.0 * omega) * fourth + 8.0 * first * third + 6.0 * second * second;
    let derivatives = [omega, first, second, third, fourth, fifth];
    let stack: [f64; 5] =
        std::array::from_fn(|k| scale * (derivatives[k] + rate * derivatives[k + 1]));
    if !stack.iter().all(|value| value.is_finite()) {
        return Err(LatentSurvivalError::NumericalFailure {
            reason: format!(
                "{context} background-scale odds derivatives are not representable at log-survival gap {u:?}: {stack:?}"
            ),
        });
    }
    Ok(stack)
}

/// The background-scale channels of order `order` of one latent survival row from
/// one order-2 lift, masked to the live primaries (#2677).
fn latent_survival_row_background_scale_channels(
    kernels: RowKernels<'_>,
    row: &LatentSurvivalRow,
    point: LatentSurvivalPrimaryPoint,
    include_log_sigma: bool,
    order: LatentBackgroundScaleOrder,
) -> Result<(f64, Array1<f64>, Array2<f64>), LatentSurvivalError> {
    let dim = LATENT_SURVIVAL_PRIMARY_DIM;
    if include_log_sigma {
        let jet = latent_survival_row_background_scale_jet::<LATENT_SURVIVAL_PRIMARY_DIM, _>(
            &LatentOrder2Backend,
            kernels,
            row,
            point,
            order,
        )?;
        let gradient = jet.g();
        let hessian = jet.h();
        Ok((
            jet.value(),
            Array1::from_shape_fn(dim, |a| gradient[a]),
            Array2::from_shape_fn((dim, dim), |(a, b)| hessian[a][b]),
        ))
    } else {
        let jet = latent_survival_row_background_scale_jet::<LATENT_SURVIVAL_PRIMARY_LOG_SIGMA, _>(
            &LatentOrder2Backend,
            kernels,
            row,
            point,
            order,
        )?;
        let live = |a: usize| a < LATENT_SURVIVAL_PRIMARY_LOG_SIGMA;
        let gradient = jet.g();
        let hessian = jet.h();
        Ok((
            jet.value(),
            Array1::from_shape_fn(dim, |a| if live(a) { gradient[a] } else { 0.0 }),
            Array2::from_shape_fn((dim, dim), |(a, b)| {
                if live(a) && live(b) {
                    hessian[a][b]
                } else {
                    0.0
                }
            }),
        ))
    }
}

/// `∇³φ[u]` of [`latent_survival_row_unloaded_scale_jet`] from one one-seed lift,
/// masked to the live primaries (#2714).
fn latent_survival_row_unloaded_scale_third(
    kernels: RowKernels<'_>,
    row: &LatentSurvivalRow,
    point: LatentSurvivalPrimaryPoint,
    direction: &Array1<f64>,
    include_log_sigma: bool,
) -> Result<Array2<f64>, LatentSurvivalError> {
    let dim = LATENT_SURVIVAL_PRIMARY_DIM;
    if include_log_sigma {
        let backend = LatentOneSeedBackend {
            direction: std::array::from_fn(|a| direction[a]),
        };
        let third = latent_survival_row_unloaded_scale_jet::<LATENT_SURVIVAL_PRIMARY_DIM, _>(
            &backend, kernels, row, point,
        )?
        .contracted_third();
        Ok(Array2::from_shape_fn((dim, dim), |(a, b)| third[a][b]))
    } else {
        let backend = LatentOneSeedBackend {
            direction: std::array::from_fn(|a| direction[a]),
        };
        let third = latent_survival_row_unloaded_scale_jet::<LATENT_SURVIVAL_PRIMARY_LOG_SIGMA, _>(
            &backend, kernels, row, point,
        )?
        .contracted_third();
        let live = |a: usize| a < LATENT_SURVIVAL_PRIMARY_LOG_SIGMA;
        Ok(Array2::from_shape_fn((dim, dim), |(a, b)| {
            if live(a) && live(b) {
                third[a][b]
            } else {
                0.0
            }
        }))
    }
}

/// A latent-binary row's log-likelihood derivative along the background scale
/// `ln m`, as a jet over the fixed-σ primaries (#2714).
///
/// The row's log survival `s` moves by the β-free background shift
/// `c = M_U(a_in) − M_U(a_out)`. A survivor's log-likelihood is `s`, so `φ = c`;
/// an event's is `log(1 − eˢ)`, so `φ = −c·ω(s)` with `ω(s) = eˢ/(1 − eˢ)`.
fn latent_binary_row_unloaded_scale_jet<
    B: LatentPrimaryJetBackend<
            LATENT_SURVIVAL_PRIMARY_LOG_SIGMA,
            Jet: JetScalar<LATENT_SURVIVAL_PRIMARY_LOG_SIGMA>,
        >,
>(
    backend: &B,
    kernels: RowKernels<'_>,
    row: &LatentSurvivalRow,
    point: LatentSurvivalPrimaryPoint,
    event: u8,
) -> Result<B::Jet, LatentSurvivalError> {
    latent_binary_row_background_scale_jet(
        backend,
        kernels,
        row,
        point,
        event,
        LatentBackgroundScaleOrder::First,
    )
}

/// The background-scale derivative of order `order` of one latent-binary row
/// (#2677): `φ = ∂ℓ/∂ln m` ([`latent_binary_row_unloaded_scale_jet`]) or
/// `∂φ/∂ln m`. The shift `c` is linear in `m` and moves the log survival at rate
/// `c`, so a survivor's `∂φ/∂ln m = c` and an event's is `−c·ω(s) − c²·ω′(s)`.
fn latent_binary_row_background_scale_jet<
    B: LatentPrimaryJetBackend<
            LATENT_SURVIVAL_PRIMARY_LOG_SIGMA,
            Jet: JetScalar<LATENT_SURVIVAL_PRIMARY_LOG_SIGMA>,
        >,
>(
    backend: &B,
    kernels: RowKernels<'_>,
    row: &LatentSurvivalRow,
    point: LatentSurvivalPrimaryPoint,
    event: u8,
    order: LatentBackgroundScaleOrder,
) -> Result<B::Jet, LatentSurvivalError> {
    let shift = row.mass_unloaded_entry - row.mass_unloaded_exit;
    if event == 0 {
        return Ok(B::Jet::constant(shift));
    }
    let log_survival = latent_survival_row_primary_jet::<LATENT_SURVIVAL_PRIMARY_LOG_SIGMA, _>(
        backend, kernels, row, point,
    )?;
    let odds = latent_unary_derivatives_survival_odds(
        log_survival.value(),
        "latent binary background share",
    )?;
    let out = match order {
        LatentBackgroundScaleOrder::First => log_survival.compose_unary(odds).scale(-shift),
        LatentBackgroundScaleOrder::Second => {
            log_survival.compose_unary(latent_scaled_shifted_odds_stack(
                log_survival.value(),
                odds,
                -shift,
                shift,
                "latent binary background share",
            )?)
        }
    };
    if !backend.all_channels_finite(&out) {
        return Err(LatentSurvivalError::NumericalFailure {
            reason: "latent binary background share is not finite on an event row".to_string(),
        });
    }
    Ok(out)
}

/// The background-scale channels of order `order` of one latent-binary row from
/// one order-2 lift, masked to the live primaries (#2677).
fn latent_binary_row_background_scale_channels(
    kernels: RowKernels<'_>,
    row: &LatentSurvivalRow,
    point: LatentSurvivalPrimaryPoint,
    event: u8,
    order: LatentBackgroundScaleOrder,
) -> Result<(f64, Array1<f64>, Array2<f64>), LatentSurvivalError> {
    let dim = LATENT_SURVIVAL_PRIMARY_DIM;
    let live = |a: usize| a < LATENT_SURVIVAL_PRIMARY_LOG_SIGMA;
    let jet = latent_binary_row_background_scale_jet(
        &LatentOrder2Backend,
        kernels,
        row,
        point,
        event,
        order,
    )?;
    let gradient = jet.g();
    let hessian = jet.h();
    Ok((
        jet.value(),
        Array1::from_shape_fn(dim, |a| if live(a) { gradient[a] } else { 0.0 }),
        Array2::from_shape_fn((dim, dim), |(a, b)| {
            if live(a) && live(b) {
                hessian[a][b]
            } else {
                0.0
            }
        }),
    ))
}

/// `∇³φ[u]` of [`latent_binary_row_unloaded_scale_jet`] from one one-seed lift,
/// masked to the live primaries (#2714).
fn latent_binary_row_unloaded_scale_third(
    kernels: RowKernels<'_>,
    row: &LatentSurvivalRow,
    point: LatentSurvivalPrimaryPoint,
    event: u8,
    direction: &Array1<f64>,
) -> Result<Array2<f64>, LatentSurvivalError> {
    let dim = LATENT_SURVIVAL_PRIMARY_DIM;
    let live = |a: usize| a < LATENT_SURVIVAL_PRIMARY_LOG_SIGMA;
    let backend = LatentOneSeedBackend {
        direction: std::array::from_fn(|a| direction[a]),
    };
    let third =
        latent_binary_row_unloaded_scale_jet(&backend, kernels, row, point, event)?.contracted_third();
    Ok(Array2::from_shape_fn((dim, dim), |(a, b)| {
        if live(a) && live(b) {
            third[a][b]
        } else {
            0.0
        }
    }))
}

fn latent_survival_row_primary_fourth_contracted(
    kernels: RowKernels<'_>,
    row: &LatentSurvivalRow,
    point: LatentSurvivalPrimaryPoint,
    direction_u: &Array1<f64>,
    direction_v: &Array1<f64>,
    include_log_sigma: bool,
) -> Result<Array2<f64>, LatentSurvivalError> {
    if include_log_sigma {
        let backend = LatentTwoSeedBackend {
            direction_u: std::array::from_fn(|a| direction_u[a]),
            direction_v: std::array::from_fn(|a| direction_v[a]),
        };
        let out = latent_survival_row_primary_jet::<LATENT_SURVIVAL_PRIMARY_DIM, _>(
            &backend, kernels, row, point,
        )?;
        let fourth = out.contracted_fourth();
        Ok(Array2::from_shape_fn(
            (LATENT_SURVIVAL_PRIMARY_DIM, LATENT_SURVIVAL_PRIMARY_DIM),
            |(a, b)| -fourth[a][b],
        ))
    } else {
        let out = latent_survival_row_primary_two_seed_fixed_sigma(
            kernels,
            row,
            point,
            direction_u,
            direction_v,
        )?;
        let fourth = out.contracted_fourth();
        Ok(Array2::from_shape_fn(
            (LATENT_SURVIVAL_PRIMARY_DIM, LATENT_SURVIVAL_PRIMARY_DIM),
            |(a, b)| {
                if a < LATENT_SURVIVAL_PRIMARY_LOG_SIGMA && b < LATENT_SURVIVAL_PRIMARY_LOG_SIGMA {
                    -fourth[a][b]
                } else {
                    0.0
                }
            },
        ))
    }
}

/// `−∂_u ∂_v ∂_w ∇²ℓ` of one latent survival row from one three-seed lift,
/// masked to the live primaries (#2677): the row kernel of the third information
/// derivative `D³H[u, v, e_a]`.
fn latent_survival_row_primary_fifth_contracted(
    kernels: RowKernels<'_>,
    row: &LatentSurvivalRow,
    point: LatentSurvivalPrimaryPoint,
    direction_u: &Array1<f64>,
    direction_v: &Array1<f64>,
    direction_w: &Array1<f64>,
    include_log_sigma: bool,
) -> Result<Array2<f64>, LatentSurvivalError> {
    let dim = LATENT_SURVIVAL_PRIMARY_DIM;
    if include_log_sigma {
        let backend = LatentThreeSeedBackend::<LATENT_SURVIVAL_PRIMARY_DIM> {
            direction_u: std::array::from_fn(|a| direction_u[a]),
            direction_v: std::array::from_fn(|a| direction_v[a]),
            direction_w: std::array::from_fn(|a| direction_w[a]),
        };
        let fifth = *latent_survival_row_primary_jet(&backend, kernels, row, point)?.parts[7].h();
        Ok(Array2::from_shape_fn((dim, dim), |(a, b)| -fifth[a][b]))
    } else {
        let backend = LatentThreeSeedBackend::<LATENT_SURVIVAL_PRIMARY_LOG_SIGMA> {
            direction_u: std::array::from_fn(|a| direction_u[a]),
            direction_v: std::array::from_fn(|a| direction_v[a]),
            direction_w: std::array::from_fn(|a| direction_w[a]),
        };
        let fifth = *latent_survival_row_primary_jet(&backend, kernels, row, point)?.parts[7].h();
        let live = |a: usize| a < LATENT_SURVIVAL_PRIMARY_LOG_SIGMA;
        Ok(Array2::from_shape_fn((dim, dim), |(a, b)| {
            if live(a) && live(b) {
                -fifth[a][b]
            } else {
                0.0
            }
        }))
    }
}

/// `−∂_u ∂_v ∂_w ∇²ℓ_bin` of a latent-binary row from one three-seed fixed-σ lift
/// (#2677). A survivor's log-likelihood is its log survival `s`; an event's is
/// `log(1 − eˢ)`, composed over the same lift.
fn latent_binary_row_contracted_fifth(
    kernels: RowKernels<'_>,
    row: &LatentSurvivalRow,
    point: LatentSurvivalPrimaryPoint,
    event: u8,
    direction_u: &Array1<f64>,
    direction_v: &Array1<f64>,
    direction_w: &Array1<f64>,
) -> Result<Array2<f64>, LatentSurvivalError> {
    let dim = LATENT_SURVIVAL_PRIMARY_DIM;
    let backend = LatentThreeSeedBackend::<LATENT_SURVIVAL_PRIMARY_LOG_SIGMA> {
        direction_u: std::array::from_fn(|a| direction_u[a]),
        direction_v: std::array::from_fn(|a| direction_v[a]),
        direction_w: std::array::from_fn(|a| direction_w[a]),
    };
    let log_survival = latent_survival_row_primary_jet(&backend, kernels, row, point)?;
    let log_likelihood = match event {
        0 => log_survival,
        1 => log_survival
            .row_compose_log1mexp_negative(backend.derivative_order(), "latent binary event")?,
        other => {
            return Err(LatentSurvivalError::InvalidDataset {
                reason: format!("latent-binary requires event targets in {{0,1}}, got {other}"),
            });
        }
    };
    if !log_likelihood.all_channels_finite() {
        return Err(LatentSurvivalError::NumericalFailure {
            reason: format!("latent binary contracted fifth is not finite on an event={event} row"),
        });
    }
    let fifth = *log_likelihood.parts[7].h();
    let live = |a: usize| a < LATENT_SURVIVAL_PRIMARY_LOG_SIGMA;
    Ok(Array2::from_shape_fn((dim, dim), |(a, b)| {
        if live(a) && live(b) {
            -fifth[a][b]
        } else {
            0.0
        }
    }))
}

#[cfg(test)]
mod tests_multidir_channels {
    use super::tests_multidir_row::latent_survival_row_primary_log_jet_multidir_reference;
    use super::*;

    pub(super) fn latent_survival_row_primary_gradient_hessian_multidir_reference(
        kernels: RowKernels<'_>,
        row: &LatentSurvivalRow,
        point: LatentSurvivalPrimaryPoint,
        include_log_sigma: bool,
    ) -> Result<(f64, Array1<f64>, Array2<f64>), String> {
        let mut gradient = Array1::<f64>::zeros(LATENT_SURVIVAL_PRIMARY_DIM);
        let mut neg_hessian =
            Array2::<f64>::zeros((LATENT_SURVIVAL_PRIMARY_DIM, LATENT_SURVIVAL_PRIMARY_DIM));
        let active_primary = if include_log_sigma {
            LATENT_SURVIVAL_PRIMARY_DIM
        } else {
            LATENT_SURVIVAL_PRIMARY_LOG_SIGMA
        };
        let log_lik =
            latent_survival_row_primary_log_jet_multidir_reference(kernels, row, point, &[])?
                .coeff(0);
        for a in 0..active_primary {
            let dir_a = latent_survival_basis_direction(a);
            gradient[a] = latent_survival_row_primary_log_jet_multidir_reference(
                kernels,
                row,
                point,
                &[dir_a],
            )?
            .coeff(1);
            for b in a..active_primary {
                let coeff = latent_survival_row_primary_log_jet_multidir_reference(
                    kernels,
                    row,
                    point,
                    &[dir_a, latent_survival_basis_direction(b)],
                )?
                .coeff(3);
                neg_hessian[[a, b]] = -coeff;
                neg_hessian[[b, a]] = -coeff;
            }
        }
        Ok((log_lik, gradient, neg_hessian))
    }

    pub(super) fn latent_survival_row_primary_third_contracted_multidir_reference(
        kernels: RowKernels<'_>,
        row: &LatentSurvivalRow,
        point: LatentSurvivalPrimaryPoint,
        direction: &Array1<f64>,
        include_log_sigma: bool,
    ) -> Result<Array2<f64>, String> {
        let active_primary = if include_log_sigma {
            LATENT_SURVIVAL_PRIMARY_DIM
        } else {
            LATENT_SURVIVAL_PRIMARY_LOG_SIGMA
        };
        let dir = LatentSurvivalPrimaryDirection {
            dq_entry: direction[LATENT_SURVIVAL_PRIMARY_Q_ENTRY],
            dq_exit: direction[LATENT_SURVIVAL_PRIMARY_Q_EXIT],
            dqdot_exit: direction[LATENT_SURVIVAL_PRIMARY_QDOT_EXIT],
            dq_right: direction[LATENT_SURVIVAL_PRIMARY_Q_RIGHT],
            dmu: direction[LATENT_SURVIVAL_PRIMARY_MU],
            dlog_sigma: direction[LATENT_SURVIVAL_PRIMARY_LOG_SIGMA],
        };
        let mut out =
            Array2::<f64>::zeros((LATENT_SURVIVAL_PRIMARY_DIM, LATENT_SURVIVAL_PRIMARY_DIM));
        for a in 0..active_primary {
            let dir_a = latent_survival_basis_direction(a);
            for b in a..active_primary {
                let coeff = latent_survival_row_primary_log_jet_multidir_reference(
                    kernels,
                    row,
                    point,
                    &[dir_a, latent_survival_basis_direction(b), dir],
                )?
                .coeff(7);
                out[[a, b]] = -coeff;
                out[[b, a]] = -coeff;
            }
        }
        Ok(out)
    }

    pub(super) fn latent_survival_row_primary_fourth_contracted_multidir_reference(
        kernels: RowKernels<'_>,
        row: &LatentSurvivalRow,
        point: LatentSurvivalPrimaryPoint,
        direction_u: &Array1<f64>,
        direction_v: &Array1<f64>,
        include_log_sigma: bool,
    ) -> Result<Array2<f64>, String> {
        let active_primary = if include_log_sigma {
            LATENT_SURVIVAL_PRIMARY_DIM
        } else {
            LATENT_SURVIVAL_PRIMARY_LOG_SIGMA
        };
        let dir_u = LatentSurvivalPrimaryDirection {
            dq_entry: direction_u[LATENT_SURVIVAL_PRIMARY_Q_ENTRY],
            dq_exit: direction_u[LATENT_SURVIVAL_PRIMARY_Q_EXIT],
            dqdot_exit: direction_u[LATENT_SURVIVAL_PRIMARY_QDOT_EXIT],
            dq_right: direction_u[LATENT_SURVIVAL_PRIMARY_Q_RIGHT],
            dmu: direction_u[LATENT_SURVIVAL_PRIMARY_MU],
            dlog_sigma: direction_u[LATENT_SURVIVAL_PRIMARY_LOG_SIGMA],
        };
        let dir_v = LatentSurvivalPrimaryDirection {
            dq_entry: direction_v[LATENT_SURVIVAL_PRIMARY_Q_ENTRY],
            dq_exit: direction_v[LATENT_SURVIVAL_PRIMARY_Q_EXIT],
            dqdot_exit: direction_v[LATENT_SURVIVAL_PRIMARY_QDOT_EXIT],
            dq_right: direction_v[LATENT_SURVIVAL_PRIMARY_Q_RIGHT],
            dmu: direction_v[LATENT_SURVIVAL_PRIMARY_MU],
            dlog_sigma: direction_v[LATENT_SURVIVAL_PRIMARY_LOG_SIGMA],
        };
        let mut out =
            Array2::<f64>::zeros((LATENT_SURVIVAL_PRIMARY_DIM, LATENT_SURVIVAL_PRIMARY_DIM));
        for a in 0..active_primary {
            let dir_a = latent_survival_basis_direction(a);
            for b in a..active_primary {
                let coeff = latent_survival_row_primary_log_jet_multidir_reference(
                    kernels,
                    row,
                    point,
                    &[dir_a, latent_survival_basis_direction(b), dir_u, dir_v],
                )?
                .coeff(15);
                out[[a, b]] = -coeff;
                out[[b, a]] = -coeff;
            }
        }
        Ok(out)
    }
}

#[derive(Clone)]
struct LatentSurvivalJointSlices {
    time: std::ops::Range<usize>,
    mean: std::ops::Range<usize>,
    log_sigma: Option<std::ops::Range<usize>>,
    total: usize,
}

#[derive(Clone, Copy, Default)]
struct CompensatedRowSum {
    sum: f64,
    correction: f64,
}

impl CompensatedRowSum {
    #[inline]
    fn add(&mut self, value: f64) {
        let next = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.correction += (self.sum - next) + value;
        } else {
            self.correction += (value - next) + self.sum;
        }
        self.sum = next;
    }

    #[inline]
    fn value(self) -> f64 {
        self.sum + self.correction
    }
}

/// Process latent-survival rows in fixed contiguous chunks, using one
/// accumulator per rayon task and reducing those accumulators in chunk-index
/// order so gradient/Hessian assembly stays deterministic across runs.
fn deterministic_latent_survival_row_reduction<Acc, Init, Process, Combine>(
    n_rows: usize,
    init: Init,
    process_row: Process,
    mut combine: Combine,
) -> Result<Acc, String>
where
    Acc: Send,
    Init: Fn() -> Acc + Sync,
    Process: Fn(usize, &mut Acc) -> Result<(), String> + Sync,
    Combine: FnMut(&mut Acc, Acc),
{
    use rayon::iter::{IntoParallelIterator, ParallelIterator};

    const TARGET_CHUNK_COUNT: usize = 32;
    if n_rows == 0 {
        return Ok(init());
    }
    let chunk_size = n_rows.div_ceil(TARGET_CHUNK_COUNT).max(1);
    let n_chunks = n_rows.div_ceil(chunk_size);
    let chunk_accumulators: Vec<Acc> = (0..n_chunks)
        .into_par_iter()
        .map(|chunk_idx| -> Result<Acc, String> {
            let start = chunk_idx * chunk_size;
            let end = (start + chunk_size).min(n_rows);
            let mut acc = init();
            for row_idx in start..end {
                process_row(row_idx, &mut acc)?;
            }
            Ok(acc)
        })
        .collect::<Result<Vec<_>, String>>()?;

    let mut total = init();
    for acc in chunk_accumulators {
        combine(&mut total, acc);
    }
    Ok(total)
}

impl LatentSurvivalFamily {
    /// Assemble the per-row [`LatentSurvivalRow`] for `row_idx` from the family's
    /// unloaded-mass/hazard fields and the supplied per-row time quantiles.
    fn build_row_at(
        &self,
        row_idx: usize,
        q_entry: f64,
        q_exit: f64,
        qdot_exit: f64,
        q_right: f64,
    ) -> Result<LatentSurvivalRow, LatentSurvivalError> {
        let event_type = latent_survival_event_type_for(self.event_target[row_idx]);
        build_latent_survival_row(
            row_idx,
            self.hazard_loading,
            event_type,
            self.entry_at_origin[row_idx],
            q_entry,
            q_exit,
            qdot_exit,
            q_right,
            self.unloaded_mass_entry[row_idx],
            self.unloaded_mass_exit[row_idx],
            self.unloaded_mass_right[row_idx],
            self.unloaded_hazard_exit[row_idx],
        )
    }

    /// The baseline-chart axis a hyper coordinate addresses (#2714).
    pub(crate) fn baseline_theta_family_axis(
        &self,
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        psi_index: usize,
    ) -> Result<(Arc<crate::survival::construction::LatentSurvivalOffsetGeometry>, usize), String>
    {
        latent_baseline_theta_family_axis(self.baseline_theta_rows.as_ref(), hyper_layout, psi_index)
    }
}

fn dense_outer_accumulate<S>(
    target: &mut ndarray::ArrayBase<S, ndarray::Ix2>,
    weight: f64,
    x: ArrayView1<'_, f64>,
) where
    S: ndarray::DataMut<Elem = f64>,
{
    for a in 0..x.len() {
        let xa = x[a];
        if xa == 0.0 {
            continue;
        }
        for b in 0..x.len() {
            let xb = x[b];
            if xb == 0.0 {
                continue;
            }
            target[[a, b]] += weight * xa * xb;
        }
    }
}

fn dense_symmetric_cross_accumulate<S>(
    target: &mut ndarray::ArrayBase<S, ndarray::Ix2>,
    weight: f64,
    x: ArrayView1<'_, f64>,
    y: ArrayView1<'_, f64>,
) where
    S: ndarray::DataMut<Elem = f64>,
{
    for a in 0..x.len() {
        let xa = x[a];
        let ya = y[a];
        if xa == 0.0 && ya == 0.0 {
            continue;
        }
        for b in 0..x.len() {
            let xb = x[b];
            let yb = y[b];
            let contribution = xa * yb + ya * xb;
            if contribution == 0.0 {
                continue;
            }
            target[[a, b]] += weight * contribution;
        }
    }
}

fn build_latent_survival_row(
    row_index: usize,
    hazard_loading: HazardLoading,
    event_type: LatentSurvivalEventType,
    entry_at_origin: bool,
    q_entry: f64,
    q_exit: f64,
    qdot_exit: f64,
    q_right: f64,
    unloaded_mass_entry: f64,
    unloaded_mass_exit: f64,
    unloaded_mass_right: f64,
    unloaded_hazard_exit: f64,
) -> Result<LatentSurvivalRow, LatentSurvivalError> {
    if !(q_entry.is_finite() && q_exit.is_finite()) {
        return Err(LatentSurvivalError::NumericalFailure {
            reason: format!(
                "latent survival requires finite q_entry and q_exit, got q_entry={q_entry}, q_exit={q_exit}"
            ),
        });
    }
    if !entry_at_origin && q_exit < q_entry {
        return Err(LatentSurvivalError::NumericalFailure {
            reason: format!(
                "latent survival requires q_exit >= q_entry so cumulative mass is monotone, got q_entry={q_entry}, q_exit={q_exit}"
            ),
        });
    }
    if !(unloaded_mass_entry.is_finite()
        && unloaded_mass_exit.is_finite()
        && unloaded_hazard_exit.is_finite())
    {
        return Err(LatentSurvivalError::InvalidDataset {
            reason: format!(
                "latent survival requires finite unloaded components, got entry_mass={unloaded_mass_entry}, exit_mass={unloaded_mass_exit}, exit_hazard={unloaded_hazard_exit}"
            ),
        });
    }
    if unloaded_mass_entry < 0.0
        || unloaded_mass_exit < unloaded_mass_entry
        || unloaded_hazard_exit < 0.0
    {
        return Err(LatentSurvivalError::InvalidDataset {
            reason: format!(
                "latent survival requires unloaded masses/hazard to be non-negative and monotone, got entry_mass={unloaded_mass_entry}, exit_mass={unloaded_mass_exit}, exit_hazard={unloaded_hazard_exit}"
            ),
        });
    }
    // The time basis evaluates an entry at the origin at a small positive age, where a
    // baseline of small shape has already gathered mass; `H(0) = 0` has none.
    let mass_entry = if entry_at_origin { 0.0 } else { q_entry.exp() };
    let mass_exit = q_exit.exp();
    let row = match event_type {
        LatentSurvivalEventType::RightCensored => {
            validate_unloaded_components_for_loading(
                "latent-survival",
                row_index,
                hazard_loading,
                unloaded_mass_entry,
                unloaded_mass_exit,
                Some(unloaded_hazard_exit),
            )?;
            LatentSurvivalRow::right_censored(
                mass_entry,
                mass_exit,
                unloaded_mass_entry,
                unloaded_mass_exit,
            )
        }
        LatentSurvivalEventType::ExactEvent => {
            validate_unloaded_components_for_loading(
                "latent-survival",
                row_index,
                hazard_loading,
                unloaded_mass_entry,
                unloaded_mass_exit,
                Some(unloaded_hazard_exit),
            )?;
            LatentSurvivalRow::exact_event(
                mass_entry,
                mass_exit,
                unloaded_mass_entry,
                unloaded_mass_exit,
                mass_exit
                    * if qdot_exit.is_finite() && qdot_exit > 0.0 {
                        qdot_exit
                    } else {
                        return Err(LatentSurvivalError::NumericalFailure {
                            reason: format!(
                                "latent survival exact event requires positive finite baseline hazard derivative, got {qdot_exit}"
                            ),
                        });
                    },
                unloaded_hazard_exit,
            )
        }
        LatentSurvivalEventType::IntervalCensored => {
            // Interval `(L, R]`: `q_exit` carries the LEFT boundary transform
            // `log B(L)` (so `mass_left = exp(q_exit)`) and `q_right` the RIGHT
            // boundary `log B(R)`. The likelihood is the survival-mass
            // difference `log[S(L) − S(R)]`, requiring `B(L) ≤ B(R)` i.e.
            // `q_exit ≤ q_right`. No event hazard participates, so the unloaded
            // exit hazard must be the full-loading zero (validated below via the
            // interval-specific unloaded check at the left/right boundaries).
            if !q_right.is_finite() {
                return Err(LatentSurvivalError::NumericalFailure {
                    reason: format!(
                        "latent survival interval row {} requires a finite q_right, got {q_right}",
                        row_index + 1
                    ),
                });
            }
            if q_right < q_exit {
                return Err(LatentSurvivalError::NumericalFailure {
                    reason: format!(
                        "latent survival interval row {} requires q_right >= q_exit (R >= L) so the \
                         survival-mass difference is non-negative, got q_left={q_exit}, q_right={q_right}",
                        row_index + 1
                    ),
                });
            }
            if !(unloaded_mass_right.is_finite()) || unloaded_mass_right < unloaded_mass_exit {
                return Err(LatentSurvivalError::InvalidDataset {
                    reason: format!(
                        "latent survival interval row {} requires a finite unloaded right mass >= unloaded left mass, got left={unloaded_mass_exit}, right={unloaded_mass_right}",
                        row_index + 1
                    ),
                });
            }
            // Interval rows carry no exit-event hazard; the loaded/unloaded
            // contract is validated by `LatentSurvivalRow::validate` (entry <=
            // left <= right monotonicity on both loaded and unloaded masses).
            let mass_right = q_right.exp();
            LatentSurvivalRow::interval_censored(
                mass_entry,
                mass_exit,
                mass_right,
                unloaded_mass_entry,
                unloaded_mass_exit,
                unloaded_mass_right,
            )
        }
    };
    row.validate()
        .map_err(|e| LatentSurvivalError::InvalidDataset {
            reason: e.to_string(),
        })?;
    Ok(row)
}

#[derive(Clone, Copy, Debug)]
struct BinaryFromLogSurvival {
    log_lik: f64,
    /// dℓ/ds where s = log_survival and ℓ = log_lik. For event=1 this is
    /// ℓ' = -S/(1-S); for event=0 this is ℓ' = 1 (because ℓ ≡ s).
    /// It scales the survival gradient and the survival curvature alike:
    /// `-∇²ℓ = grad_scale · (-∇²s) + outer_scale · ∇s ∇sᵀ`.
    grad_scale: f64,
    /// -ℓ''(s). For event=1 this is +S/(1-S)²; for event=0 it is 0.
    outer_scale: f64,
}

/// Exact binary log likelihood from a row log-survival `s`.
///
/// This value-only path deliberately does not evaluate derivatives: near
/// `s = 0`, `log(1-exp(s))` can remain finite after one or more derivatives
/// cease to be representable. A likelihood-only caller must not fail because
/// of an output it did not request.
fn binary_log_likelihood_from_log_survival(
    log_survival: f64,
    event: u8,
) -> Result<f64, LatentSurvivalError> {
    match event {
        0 => {
            if !log_survival.is_finite() || log_survival > 0.0 {
                return Err(LatentSurvivalError::NumericalFailure {
                    reason: format!(
                        "latent-binary requires finite log survival <= 0 for a censored row, got {log_survival:?}"
                    ),
                });
            }
            Ok(log_survival)
        }
        1 => {
            if !log_survival.is_finite() || log_survival >= 0.0 {
                return Err(LatentSurvivalError::NumericalFailure {
                    reason: format!(
                        "latent-binary requires finite log survival < 0 for an observed event, got {log_survival:?}"
                    ),
                });
            }
            let event_prob = -log_survival.exp_m1();
            if !(event_prob.is_finite() && event_prob > 0.0) {
                return Err(LatentSurvivalError::NumericalFailure {
                    reason: format!(
                        "latent-binary event probability is not representable from log survival {log_survival:?}"
                    ),
                });
            }
            Ok(event_prob.ln())
        }
        _ => Err(LatentSurvivalError::InvalidDataset {
            reason: format!("latent-binary requires event targets in {{0,1}}, got {event}"),
        }),
    }
}

/// Value and first log-survival derivative for the binary row transform.
fn binary_from_log_survival_through_first(
    log_survival: f64,
    event: u8,
) -> Result<(f64, f64), LatentSurvivalError> {
    let log_lik = binary_log_likelihood_from_log_survival(log_survival, event)?;
    if event == 0 {
        return Ok((log_lik, 1.0));
    }
    let odds = (log_survival - log_lik).exp();
    if !odds.is_finite() {
        return Err(LatentSurvivalError::NumericalFailure {
            reason: format!(
                "latent-binary log-survival derivative order 1 is not representable at {log_survival:?}: {odds:?}"
            ),
        });
    }
    Ok((log_lik, -odds))
}

/// Analytic source of truth for derivatives of
/// `ell(s) = log(1 - exp(s))`, evaluated directly in the log-survival
/// coordinate `s < 0`.
///
/// `P = -expm1(s)` avoids cancellation when survival is near one. Writing the
/// derivative algebra in terms of the odds `r = exp(s) / P` avoids the `P²`
/// intermediate that previously underflowed before a finite ratio could be
/// formed. This base routine computes only through order two; third/fourth
/// derivatives are validated lazily by the directional-Hessian paths that
/// consume them, so an unrepresentable unused fourth derivative cannot reject
/// an otherwise representable likelihood, gradient, and Hessian.
fn binary_log_survival_scales(log_survival: f64) -> Result<(f64, f64, f64), LatentSurvivalError> {
    let (log_lik, ell_prime) = binary_from_log_survival_through_first(log_survival, 1)?;
    let odds = -ell_prime;
    let one_plus_odds = 1.0 + odds;
    let ell_pp = -odds * one_plus_odds;
    let scales = [log_lik, ell_prime, ell_pp];
    if let Some((order, value)) = scales
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(LatentSurvivalError::NumericalFailure {
            reason: format!(
                "latent-binary log-survival derivative order {order} is not representable at {log_survival:?}: {value:?}"
            ),
        });
    }
    Ok((log_lik, ell_prime, ell_pp))
}

fn binary_from_log_survival(
    log_survival: f64,
    event: u8,
) -> Result<BinaryFromLogSurvival, LatentSurvivalError> {
    if event == 0 {
        // ℓ(s) = s ⇒ ℓ' = 1, ℓ'' = ℓ''' = ℓ'''' = 0.
        return Ok(BinaryFromLogSurvival {
            log_lik: binary_log_likelihood_from_log_survival(log_survival, event)?,
            grad_scale: 1.0,
            outer_scale: 0.0,
        });
    }
    if event != 1 {
        return Err(LatentSurvivalError::InvalidDataset {
            reason: format!("latent-binary requires event targets in {{0,1}}, got {event}"),
        });
    }
    let (log_lik, ell_prime, ell_pp) = binary_log_survival_scales(log_survival)?;
    let outer_scale = -ell_pp;
    assert!(
        outer_scale >= 0.0 || !outer_scale.is_finite(),
        "binary_from_log_survival invariant: outer_scale (= -ℓ'') must be non-negative for event=1; got {outer_scale}"
    );
    Ok(BinaryFromLogSurvival {
        log_lik,
        grad_scale: ell_prime,
        outer_scale,
    })
}

/// Binary log-survival chain rule through third order. The extra scalar is
/// `d outer_scale / ds = -ℓ'''(s)`. The derivative of `grad_scale` is already
/// available exactly as `-base.outer_scale = ℓ''(s)`.
fn binary_from_log_survival_through_third(
    log_survival: f64,
    event: u8,
) -> Result<(BinaryFromLogSurvival, f64), LatentSurvivalError> {
    let base = binary_from_log_survival(log_survival, event)?;
    if event == 0 {
        return Ok((base, 0.0));
    }
    let odds = -base.grad_scale;
    let ell_pp = -base.outer_scale;
    let ell_ppp = ell_pp * (1.0 + 2.0 * odds);
    if !ell_ppp.is_finite() {
        return Err(LatentSurvivalError::NumericalFailure {
            reason: format!(
                "latent-binary log-survival derivative order 3 is not representable at {log_survival:?}: {ell_ppp:?}"
            ),
        });
    }
    Ok((base, -ell_ppp))
}

/// Binary log-survival chain rule through fourth order. Returns
/// `(base, -ℓ''', -ℓ'''')`, the first and second derivatives of
/// `base.outer_scale` with respect to log survival.
fn binary_from_log_survival_through_fourth(
    log_survival: f64,
    event: u8,
) -> Result<(BinaryFromLogSurvival, f64, f64), LatentSurvivalError> {
    let (base, outer_scale_prime) = binary_from_log_survival_through_third(log_survival, event)?;
    if event == 0 {
        return Ok((base, 0.0, 0.0));
    }
    let odds = -base.grad_scale;
    let ell_pp = -base.outer_scale;
    let ell_pppp = ell_pp * (1.0 + 6.0 * odds + 6.0 * odds * odds);
    if !ell_pppp.is_finite() {
        return Err(LatentSurvivalError::NumericalFailure {
            reason: format!(
                "latent-binary log-survival derivative order 4 is not representable at {log_survival:?}: {ell_pppp:?}"
            ),
        });
    }
    Ok((base, outer_scale_prime, -ell_pppp))
}

/// Fitted frailty-scale coordinate used by exact saved latent-survival ALO.
///
/// A fixed scale is likelihood metadata and therefore contributes no fitted
/// coordinate. A learned scale is represented by the exact raw `log_sigma`
/// coefficient consumed by the fitter; replay evaluates `sigma = exp(eta)`
/// inside the same primary row program.
#[derive(Clone, Copy, Debug)]
pub enum LatentSurvivalAloSigma {
    Fixed(f64),
    LearnedLogScale(f64),
}

/// One saved latent-survival row in the fitter's affine primary coordinates.
pub struct LatentSurvivalAloRowInput<'a> {
    pub quadrature: &'a QuadratureContext,
    pub hazard_loading: HazardLoading,
    pub event_code: u8,
    pub prior_weight: f64,
    pub entry_at_origin: bool,
    pub q_entry: f64,
    pub q_exit: f64,
    pub qdot_exit: f64,
    pub q_right: f64,
    pub mu: f64,
    pub sigma: LatentSurvivalAloSigma,
    pub unloaded_mass_entry: f64,
    pub unloaded_mass_exit: f64,
    pub unloaded_mass_right: f64,
    pub unloaded_hazard_exit: f64,
}

/// One saved latent-binary row in its three live affine coordinates
/// `[q_entry, q_exit, mu]`.
pub struct LatentBinaryAloRowInput<'a> {
    pub quadrature: &'a QuadratureContext,
    pub hazard_loading: HazardLoading,
    pub event: u8,
    pub prior_weight: f64,
    pub entry_at_origin: bool,
    pub q_entry: f64,
    pub q_exit: f64,
    pub mu: f64,
    pub sigma: f64,
    pub unloaded_mass_entry: f64,
    pub unloaded_mass_exit: f64,
}

/// Exact NLL row geometry returned by the saved latent-window replay seam.
pub struct LatentWindowAloRowGeometry {
    pub nll_score: Array1<f64>,
    pub observed_hessian: Array2<f64>,
    pub coordinate_values: Array1<f64>,
}

fn validate_saved_alo_weight(weight: f64, context: &str) -> Result<(), String> {
    if weight.is_finite() && weight >= 0.0 {
        Ok(())
    } else {
        Err(format!(
            "{context} prior weight must be finite and non-negative, got {weight}"
        ))
    }
}

fn checked_saved_alo_scale_vector(
    values: Array1<f64>,
    scale: f64,
    context: &str,
) -> Result<Array1<f64>, String> {
    let mut out = Array1::<f64>::zeros(values.len());
    for (axis, value) in values.into_iter().enumerate() {
        let product = scale * value;
        if !product.is_finite() || (scale != 0.0 && value != 0.0 && product == 0.0) {
            return Err(format!(
                "{context}[{axis}] is not representable: {scale:?} * {value:?}"
            ));
        }
        out[axis] = product;
    }
    Ok(out)
}

fn checked_saved_alo_scale_matrix(
    values: Array2<f64>,
    scale: f64,
    context: &str,
) -> Result<Array2<f64>, String> {
    let mut out = Array2::<f64>::zeros(values.dim());
    for ((row, column), value) in values.indexed_iter() {
        let product = scale * value;
        if !product.is_finite() || (scale != 0.0 && *value != 0.0 && product == 0.0) {
            return Err(format!(
                "{context}[{row},{column}] is not representable: {scale:?} * {value:?}"
            ));
        }
        out[[row, column]] = product;
    }
    Ok(out)
}

/// Replay one saved latent-survival likelihood row through the exact fitting
/// program.
///
/// Coordinates are `[q_entry, q_exit, qdot_exit, q_right, mu]` followed by
/// `log_sigma` only when that scale was learned. The primary authority returns
/// log-likelihood score and negative log-likelihood Hessian; this boundary
/// applies the row weight and flips only the score to the NLL convention.
pub fn latent_survival_alo_row_geometry(
    input: LatentSurvivalAloRowInput<'_>,
) -> Result<LatentWindowAloRowGeometry, String> {
    validate_saved_alo_weight(input.prior_weight, "latent-survival ALO")?;
    let mut coordinate_values = vec![
        input.q_entry,
        input.q_exit,
        input.qdot_exit,
        input.q_right,
        input.mu,
    ];
    let (sigma, include_log_sigma) = match input.sigma {
        LatentSurvivalAloSigma::Fixed(sigma) => (sigma, false),
        LatentSurvivalAloSigma::LearnedLogScale(log_sigma) => {
            coordinate_values.push(log_sigma);
            (log_sigma.exp(), true)
        }
    };
    let coordinate_values = Array1::from_vec(coordinate_values);
    let dimension = coordinate_values.len();
    if input.prior_weight == 0.0 {
        return Ok(LatentWindowAloRowGeometry {
            nll_score: Array1::zeros(dimension),
            observed_hessian: Array2::zeros((dimension, dimension)),
            coordinate_values,
        });
    }
    if !matches!(input.event_code, 0 | 1 | LATENT_SURVIVAL_EVENT_INTERVAL) {
        return Err(format!(
            "latent-survival ALO event code must be 0, 1, or the interval sentinel {LATENT_SURVIVAL_EVENT_INTERVAL}, got {}",
            input.event_code
        ));
    }
    if !sigma.is_finite()
        || sigma < 0.0
        || (include_log_sigma && (sigma == 0.0 || !coordinate_values[5].is_finite()))
    {
        return Err(format!(
            "latent-survival ALO frailty scale is invalid: sigma={sigma:?}, learned={include_log_sigma}"
        ));
    }
    if coordinate_values.iter().any(|value| !value.is_finite()) {
        return Err("latent-survival ALO affine coordinates must be finite".to_string());
    }
    let event_type = latent_survival_event_type_for(input.event_code);
    let row = build_latent_survival_row(
        0,
        input.hazard_loading,
        event_type,
        input.entry_at_origin,
        input.q_entry,
        input.q_exit,
        input.qdot_exit,
        input.q_right,
        input.unloaded_mass_entry,
        input.unloaded_mass_exit,
        input.unloaded_mass_right,
        input.unloaded_hazard_exit,
    )
    .map_err(String::from)?;
    let (_, log_likelihood_score, negative_log_likelihood_hessian) =
        latent_survival_row_primary_gradient_hessian(
            RowKernels::once(input.quadrature),
            &row,
            LatentSurvivalPrimaryPoint {
                q_entry: input.q_entry,
                q_exit: input.q_exit,
                qdot_exit: input.qdot_exit,
                q_right: input.q_right,
                mu: input.mu,
                sigma,
            },
            include_log_sigma,
        )?;
    let nll_score = checked_saved_alo_scale_vector(
        log_likelihood_score.slice(s![0..dimension]).to_owned(),
        -input.prior_weight,
        "latent-survival ALO NLL score",
    )?;
    let observed_hessian = checked_saved_alo_scale_matrix(
        negative_log_likelihood_hessian
            .slice(s![0..dimension, 0..dimension])
            .to_owned(),
        input.prior_weight,
        "latent-survival ALO observed Hessian",
    )?;
    Ok(LatentWindowAloRowGeometry {
        nll_score,
        observed_hessian,
        coordinate_values,
    })
}

/// Replay one saved latent-binary row through the exact right-censored latent
/// survival authority and the fitter's analytic binary-from-log-survival
/// chain. `W` is the observed NLL Hessian; the score outer product remains a
/// separate downstream ALO covariance channel.
pub fn latent_binary_alo_row_geometry(
    input: LatentBinaryAloRowInput<'_>,
) -> Result<LatentWindowAloRowGeometry, String> {
    validate_saved_alo_weight(input.prior_weight, "latent-binary ALO")?;
    let coordinate_values = Array1::from_vec(vec![input.q_entry, input.q_exit, input.mu]);
    const DIMENSION: usize = 3;
    if input.prior_weight == 0.0 {
        return Ok(LatentWindowAloRowGeometry {
            nll_score: Array1::zeros(DIMENSION),
            observed_hessian: Array2::zeros((DIMENSION, DIMENSION)),
            coordinate_values,
        });
    }
    if input.event > 1 {
        return Err(format!(
            "latent-binary ALO event must be 0 or 1, got {}",
            input.event
        ));
    }
    if !input.sigma.is_finite() || input.sigma < 0.0 {
        return Err(format!(
            "latent-binary ALO frailty sigma must be finite and non-negative, got {:?}",
            input.sigma
        ));
    }
    if coordinate_values.iter().any(|value| !value.is_finite()) {
        return Err("latent-binary ALO affine coordinates must be finite".to_string());
    }
    let row = build_latent_survival_row(
        0,
        input.hazard_loading,
        LatentSurvivalEventType::RightCensored,
        input.entry_at_origin,
        input.q_entry,
        input.q_exit,
        1.0,
        input.q_exit,
        input.unloaded_mass_entry,
        input.unloaded_mass_exit,
        0.0,
        0.0,
    )
    .map_err(String::from)?;
    let (log_survival, survival_score, survival_negative_hessian) =
        latent_survival_row_primary_gradient_hessian(
            RowKernels::once(input.quadrature),
            &row,
            LatentSurvivalPrimaryPoint {
                q_entry: input.q_entry,
                q_exit: input.q_exit,
                qdot_exit: 1.0,
                q_right: input.q_exit,
                mu: input.mu,
                sigma: input.sigma,
            },
            false,
        )?;
    let binary = binary_from_log_survival(log_survival, input.event).map_err(String::from)?;
    let primary_indices = [
        LATENT_SURVIVAL_PRIMARY_Q_ENTRY,
        LATENT_SURVIVAL_PRIMARY_Q_EXIT,
        LATENT_SURVIVAL_PRIMARY_MU,
    ];
    let binary_log_likelihood_score = Array1::from_shape_fn(DIMENSION, |axis| {
        binary.grad_scale * survival_score[primary_indices[axis]]
    });
    let binary_negative_log_likelihood_hessian =
        Array2::from_shape_fn((DIMENSION, DIMENSION), |(left, right)| {
            let source_left = primary_indices[left];
            let source_right = primary_indices[right];
            binary.grad_scale * survival_negative_hessian[[source_left, source_right]]
                + binary.outer_scale * survival_score[source_left] * survival_score[source_right]
        });
    let nll_score = checked_saved_alo_scale_vector(
        binary_log_likelihood_score,
        -input.prior_weight,
        "latent-binary ALO NLL score",
    )?;
    let observed_hessian = checked_saved_alo_scale_matrix(
        binary_negative_log_likelihood_hessian,
        input.prior_weight,
        "latent-binary ALO observed Hessian",
    )?;
    Ok(LatentWindowAloRowGeometry {
        nll_score,
        observed_hessian,
        coordinate_values,
    })
}

/// The baseline-chart axis a hyper coordinate addresses, after checking that the
/// manifest carries exactly the chart point the family was realized at (#2714).
fn latent_baseline_theta_family_axis(
    rows: Option<&Arc<crate::survival::construction::LatentSurvivalOffsetGeometry>>,
    hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
    psi_index: usize,
) -> Result<(Arc<crate::survival::construction::LatentSurvivalOffsetGeometry>, usize), String> {
    let rows = rows.ok_or_else(|| {
        "latent family was realized with no baseline chart, so it owns no hyper axes".to_string()
    })?;
    let manifest = hyper_layout
        .values()
        .slice(s![hyper_layout.design_axis_count()..]);
    if hyper_layout.family_axis_count() != rows.theta.len()
        || manifest.len() != rows.theta.len()
        || manifest
            .iter()
            .zip(rows.theta.iter())
            .any(|(declared, realized)| declared.to_bits() != realized.to_bits())
    {
        return Err(format!(
            "latent baseline chart was realized at {:?}, but the hyper manifest carries {:?}",
            rows.theta, manifest
        ));
    }
    match hyper_layout.axis(psi_index) {
        Some(crate::custom_family::CustomFamilyHyperAxis::Family { family_axis }) => {
            Ok((Arc::clone(rows), family_axis))
        }
        other => Err(format!(
            "a latent family owns only baseline-chart hyper axes; psi index {psi_index} resolves to {other:?}"
        )),
    }
}

/// The time guard's motion `(0, −∂o/s)` when a chart axis or a pair of them
/// moves the guarded offsets at `offset_rate` (gam#3171).
fn latent_time_guard_motion(
    guard: Option<&TimeDerivativeGuardRows>,
    block_states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    is_time_block: bool,
    offset_rate: &Array1<f64>,
) -> Result<Option<ConstraintSet>, String> {
    if specs.len() != block_states.len() {
        return Err(format!(
            "latent time guard motion: {} parameter-block specs for {} block states",
            specs.len(),
            block_states.len()
        ));
    }
    Ok(guard
        .filter(|_| is_time_block)
        .map(|rows| ConstraintSet::Dense(rows.offset_motion(offset_rate.view()))))
}

/// A latent-binary row's NLL channels along one primary direction `u`, from one
/// one-seed fixed-σ lift (#2714): `(∇ℓ_bin, −∇²ℓ_bin, D_u(−∇²ℓ_bin))`.
///
/// The binary chain reads the survival value, gradient `g`, Hessian `H` and the
/// one-seed third contraction `T(u)`:
///
/// ```text
///   ∇ℓ_bin        = grad_scale·g,
///   −∇²ℓ_bin      = grad_scale·(−H) + outer_scale·g gᵀ,
///   D_u(−∇²ℓ_bin) = grad_scale·(−T(u)) − outer_scale·(g·u)·(−H) + outer_scale′·(g·u)·g gᵀ
///                   + outer_scale·((−H u) gᵀ + g (−H u)ᵀ),
/// ```
///
/// where `grad_scale`, `outer_scale` and `outer_scale′` are functions of the row's
/// value alone.
fn latent_binary_row_one_seed_channels(
    kernels: RowKernels<'_>,
    row: &LatentSurvivalRow,
    point: LatentSurvivalPrimaryPoint,
    event: u8,
    direction: &Array1<f64>,
) -> Result<(Array1<f64>, Array2<f64>, Array2<f64>), LatentSurvivalError> {
    let dim = LATENT_SURVIVAL_PRIMARY_DIM;
    let live = |a: usize| a < LATENT_SURVIVAL_PRIMARY_LOG_SIGMA;
    // OneSeed already carries the ordinary value/gradient/Hessian in its base
    // part; the binary outer chain reuses those channels instead of running a
    // separate Order2 row first.
    let row_jet = latent_survival_row_primary_one_seed_fixed_sigma(kernels, row, point, direction)?;
    let (binary, outer_scale_prime) =
        binary_from_log_survival_through_third(row_jet.base.value(), event)?;
    let base_gradient = row_jet.base.g();
    let base_hessian = row_jet.base.h();
    let contracted_third = row_jet.contracted_third();
    let survival_gradient =
        Array1::from_shape_fn(dim, |a| if live(a) { base_gradient[a] } else { 0.0 });
    let survival_hessian = Array2::from_shape_fn((dim, dim), |(a, b)| {
        if live(a) && live(b) {
            -base_hessian[a][b]
        } else {
            0.0
        }
    });
    let third = Array2::from_shape_fn((dim, dim), |(a, b)| {
        if live(a) && live(b) {
            -contracted_third[a][b]
        } else {
            0.0
        }
    });
    let g_u = -survival_hessian.dot(direction);
    let t_u = survival_gradient.dot(direction);
    let mut neg_third = binary.grad_scale * third;
    neg_third.scaled_add(-binary.outer_scale * t_u, &survival_hessian);
    let mut neg_hessian = binary.grad_scale * &survival_hessian;
    for a in 0..dim {
        for b in 0..dim {
            neg_third[[a, b]] += outer_scale_prime * t_u * survival_gradient[a] * survival_gradient[b]
                + binary.outer_scale
                    * (g_u[a] * survival_gradient[b] + survival_gradient[a] * g_u[b]);
            neg_hessian[[a, b]] += binary.outer_scale * survival_gradient[a] * survival_gradient[b];
        }
    }
    let gradient = binary.grad_scale * &survival_gradient;
    Ok((gradient, neg_hessian, neg_third))
}

/// `D_u D_v(−∇²ℓ_bin)` of a latent-binary row, from one two-seed fixed-σ lift
/// (#2714). One TwoSeed row carries the base VGH, both one-seed Hessians and the
/// mixed two-seed Hessian, so the binary chain closes without the four complete
/// rows (Order2 + OneSeed(u) + OneSeed(v) + TwoSeed(u,v)) a composition would run.
fn latent_binary_row_contracted_fourth(
    kernels: RowKernels<'_>,
    row: &LatentSurvivalRow,
    point: LatentSurvivalPrimaryPoint,
    event: u8,
    direction_u: &Array1<f64>,
    direction_v: &Array1<f64>,
) -> Result<Array2<f64>, LatentSurvivalError> {
    let row_jet =
        latent_survival_row_primary_two_seed_fixed_sigma(kernels, row, point, direction_u, direction_v)?;
    let (binary, outer_scale_prime, outer_scale_second) =
        binary_from_log_survival_through_fourth(row_jet.base.value(), event)?;
    let base_gradient = row_jet.base.g();
    let base_hessian = row_jet.base.h();
    let contracted_third_u = row_jet.eps.h();
    let contracted_third_v = row_jet.del.h();
    let contracted_fourth = row_jet.contracted_fourth();
    let survival_gradient = Array1::from_shape_fn(LATENT_SURVIVAL_PRIMARY_DIM, |a| {
        if a < LATENT_SURVIVAL_PRIMARY_LOG_SIGMA {
            base_gradient[a]
        } else {
            0.0
        }
    });
    let pad_matrix =
        |matrix: &[[f64; LATENT_SURVIVAL_PRIMARY_LOG_SIGMA]; LATENT_SURVIVAL_PRIMARY_LOG_SIGMA]| {
            Array2::from_shape_fn(
                (LATENT_SURVIVAL_PRIMARY_DIM, LATENT_SURVIVAL_PRIMARY_DIM),
                |(a, b)| {
                    if a < LATENT_SURVIVAL_PRIMARY_LOG_SIGMA && b < LATENT_SURVIVAL_PRIMARY_LOG_SIGMA
                    {
                        -matrix[a][b]
                    } else {
                        0.0
                    }
                },
            )
        };
    let survival_hessian = pad_matrix(&base_hessian);
    let third_u = pad_matrix(&contracted_third_u);
    let third_v = pad_matrix(&contracted_third_v);
    let fourth = pad_matrix(&contracted_fourth);
    let g_u = -survival_hessian.dot(direction_u);
    let g_v = -survival_hessian.dot(direction_v);
    let g_uv = -third_v.dot(direction_u);
    let t_u = survival_gradient.dot(direction_u);
    let t_v = survival_gradient.dot(direction_v);
    let l_uv = -direction_u.dot(&survival_hessian.dot(direction_v));
    let grad_scale_prime = -binary.outer_scale;
    let grad_scale_second = -outer_scale_prime;
    let c_u = grad_scale_prime * t_u;
    let c_v = grad_scale_prime * t_v;
    let c_uv = grad_scale_second * t_u * t_v + grad_scale_prime * l_uv;
    let o_u = outer_scale_prime * t_u;
    let o_v = outer_scale_prime * t_v;
    let o_uv = outer_scale_second * t_u * t_v + outer_scale_prime * l_uv;
    let mut primary = binary.grad_scale * fourth;
    primary.scaled_add(c_u, &third_v);
    primary.scaled_add(c_v, &third_u);
    primary.scaled_add(c_uv, &survival_hessian);
    for a in 0..LATENT_SURVIVAL_PRIMARY_DIM {
        for b in 0..LATENT_SURVIVAL_PRIMARY_DIM {
            primary[[a, b]] += o_uv * survival_gradient[a] * survival_gradient[b]
                + o_v * (g_u[a] * survival_gradient[b] + survival_gradient[a] * g_u[b])
                + o_u * (g_v[a] * survival_gradient[b] + survival_gradient[a] * g_v[b])
                + binary.outer_scale
                    * (g_uv[a] * survival_gradient[b]
                        + g_u[a] * g_v[b]
                        + g_v[a] * g_u[b]
                        + survival_gradient[a] * g_uv[b]);
        }
    }
    Ok(primary)
}

impl LatentBinaryFamily {
    /// Assemble the per-row [`LatentSurvivalRow`] for a row treated as a pure
    /// right-censored survival contribution (exit time is the censoring
    /// boundary, unit exit-hazard derivative, no right / post-exit unloaded
    /// mass). Shared by every per-row binary-from-survival pullback reduction;
    /// behavior is identical to the previously inlined `RightCensored` call.
    fn build_right_censored_row_at(
        &self,
        row_idx: usize,
        q_entry: f64,
        q_exit: f64,
    ) -> Result<LatentSurvivalRow, LatentSurvivalError> {
        build_latent_survival_row(
            row_idx,
            self.hazard_loading,
            LatentSurvivalEventType::RightCensored,
            self.entry_at_origin[row_idx],
            q_entry,
            q_exit,
            1.0,
            q_exit,
            self.unloaded_mass_entry[row_idx],
            self.unloaded_mass_exit[row_idx],
            0.0,
            0.0,
        )
    }

    /// The baseline-chart axis a hyper coordinate addresses (#2714).
    pub(crate) fn baseline_theta_family_axis(
        &self,
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        psi_index: usize,
    ) -> Result<(Arc<crate::survival::construction::LatentSurvivalOffsetGeometry>, usize), String>
    {
        latent_baseline_theta_family_axis(self.baseline_theta_rows.as_ref(), hyper_layout, psi_index)
    }
}

/// Joint exact-Newton Hessian workspace of a latent family at fixed coefficients.
struct LatentHessianWorkspace<F: LatentRowFamily> {
    family: F,
    block_states: Vec<ParameterBlockState>,
    /// One dense joint Hessian for this workspace's fixed β. A joint-Newton
    /// cycle reads it as the solve source and again for the Jeffreys term
    /// (`hessian_dense_forced`), and each read was a full order-two row pass
    /// over the same immutable states (#2714). Failures are cached too: an
    /// assembly error at fixed β is deterministic.
    dense_hessian: std::sync::OnceLock<Result<Array2<f64>, String>>,
}

impl<F: LatentRowFamily> LatentHessianWorkspace<F> {
    fn new(family: F, block_states: Vec<ParameterBlockState>) -> Self {
        Self {
            family,
            block_states,
            dense_hessian: std::sync::OnceLock::new(),
        }
    }

    fn cached_dense_hessian(&self) -> Result<Array2<f64>, String> {
        self.dense_hessian
            .get_or_init(|| {
                self.family
                    .evaluate_exact_newton_joint_dense(&self.block_states)
                    .map(|(_, _, hessian)| hessian)
            })
            .clone()
    }
}

impl<F> ExactNewtonJointHessianWorkspace for LatentHessianWorkspace<F>
where
    F: LatentRowFamily + Send + Sync + 'static,
{
    fn warm_up_outer_caches_for_mode(
        &self,
        eval_mode: gam_problem::EvalMode,
    ) -> Result<(), String> {
        match eval_mode {
            gam_problem::EvalMode::ValueOnly
            | gam_problem::EvalMode::ValueAndGradient
            | gam_problem::EvalMode::ValueGradientHessian => Ok(()),
        }
    }

    fn hessian_dense(&self) -> Result<Option<Array2<f64>>, String> {
        self.cached_dense_hessian().map(Some)
    }

    fn hessian_matvec(&self, v: &Array1<f64>) -> Result<Option<Array1<f64>>, String> {
        self.family.joint_hessian_product(&self.block_states, v).map(Some)
    }

    fn hessian_matvec_into(&self, v: &Array1<f64>, out: &mut Array1<f64>) -> Result<bool, String> {
        out.assign(&self.family.joint_hessian_product(&self.block_states, v)?);
        Ok(true)
    }

    fn hessian_diagonal(&self) -> Result<Option<Array1<f64>>, String> {
        let dense = self.cached_dense_hessian()?;
        Ok(Some(dense.diag().to_owned()))
    }

    fn directional_derivative(
        &self,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.family
            .exact_newton_joint_hessian_directional_derivative_dense(&self.block_states, d_beta_flat)
            .map(Some)
    }

    fn directional_derivative_all_axes(&self) -> Result<Option<Vec<Array2<f64>>>, String> {
        self.family
            .exact_newton_joint_hessian_directional_derivative_all_axes_dense(&self.block_states)
            .map(Some)
    }

    fn second_directional_derivative(
        &self,
        d_beta_u: &Array1<f64>,
        d_beta_v: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.family
            .exact_newton_joint_hessian_second_directional_derivative_dense(
                &self.block_states,
                d_beta_u,
                d_beta_v,
            )
            .map(Some)
    }
}

type LatentSurvivalHessianWorkspace = LatentHessianWorkspace<LatentSurvivalFamily>;
type LatentBinaryHessianWorkspace = LatentHessianWorkspace<LatentBinaryFamily>;

/// `CustomFamily` for both latent families. Lexically split out (#2601)
/// when this file hit the 10,000-line ceiling; see `survival/custom_family.rs`.
mod baseline_chart_pairs;
mod custom_family;
mod jeffreys_rotated;
mod row_passes;

use baseline_chart_pairs::{
    LatentChartPasses, latent_binary_row_unloaded_scale_fourth,
    latent_binary_row_unloaded_scale_second_third, latent_survival_row_unloaded_scale_fourth,
    latent_survival_row_unloaded_scale_second_third,
};
use jeffreys_rotated::LatentRotatedRows;
use row_passes::{LatentPassRow, LatentRowFamily, RowResult, unit_axis};

#[cfg(test)]
mod tests_rho_domain_2902;

#[cfg(test)]
mod tests_jeffreys_rotated_2992;

#[cfg(test)]
mod tests_moving_guard;

#[cfg(test)]
mod tests_interval_warm_surrogate_3711;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod tests_third_information_2677;

#[cfg(test)]
mod tests_failure_category_2937 {
    use super::LatentSurvivalError;
    use crate::fit_orchestration::FitFailure;
    use gam_problem::FailureCategory;

    /// #2937: a latent fit that stops on a `LatentSurvivalError` raises the class
    /// of its variant's category, with the refusal's own text.
    #[test]
    fn latent_survival_error_failure_categories_2937() {
        let reason = || "row 3".to_string();
        let cases = [
            (LatentSurvivalError::InvalidFrailty { reason: reason() }, FailureCategory::Input),
            (LatentSurvivalError::InvalidDataset { reason: reason() }, FailureCategory::Input),
            (LatentSurvivalError::BlockMismatch { reason: reason() }, FailureCategory::Invariant),
            (
                LatentSurvivalError::NumericalFailure { reason: reason() },
                FailureCategory::Numerical,
            ),
            (
                LatentSurvivalError::DerivativeAccuracyUnresolved { reason: reason() },
                FailureCategory::Numerical,
            ),
        ];
        for (error, expected) in cases {
            assert_eq!(error.failure_category(), expected, "{error}");
            let failure = FitFailure::from(error.clone());
            assert_eq!(failure.category(), expected, "{failure}");
            assert_eq!(failure.to_string(), error.to_string());
        }
    }
}
