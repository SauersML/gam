//! Survival prediction: the one pipeline of the CLI, Python and Rust callers.
//!
//! [`predict_survival`] is the single-event entry point and [`predict_competing_risks_survival`]
//! the one for several causes. Each family evaluates its survival and event density at any
//! coefficient vector (`SurvivalFamily`); the plug-in, the posterior mean, its standard deviation
//! and its band all read that one evaluation.

use std::collections::HashMap;

use ndarray::{Array1, Array2, ArrayView2, s};

use crate::fit_orchestration::prepare_survival_time_stack;
use crate::inference::model::{
    FittedModel as SavedModel, FittedModelPayload,
    SavedBaselineTimeWiggleRuntime, load_survival_time_basis_config_from_model,
    survival_baseline_config_from_model,
};
use gam_data::EncodedDataset;
use crate::model_types::{BlockRole, FittedLinkState, UnifiedFitResult};
use crate::probability::signed_probit_logcdf_and_mills_ratio;
use crate::survival::construction::{
    SurvivalBaselineConfig, SurvivalBaselineTarget, SurvivalLikelihoodMode,
    add_survival_time_derivative_guard_offset, build_survival_time_basis,
    build_survival_time_offsets_for_likelihood, build_survival_timewiggle_derivative_design,
    center_survival_time_designs_at_anchor, evaluate_survival_time_basis_row,
    normalize_survival_time_pair, parse_survival_likelihood_mode,
    require_structural_survival_time_basis, resolved_survival_time_basis_config_from_build,
    survival_derivative_guard_for_likelihood, survival_likelihood_modename,
};
use crate::survival::latent::fixed_latent_hazard_frailty;
use crate::wiggle::monotone_wiggle_basis_with_derivative_order;
use gam_linalg::matrix::DesignMatrix;
use gam_problem::{InverseLink, StandardLink};
use gam_solve::mixture_link::inverse_link_jet_for_inverse_link;
use gam_terms::smooth::TermCollectionSpec;
use gam_terms::smooth::build_term_collection_design;
use gam_terms::term_builder::resolve_role_col;

mod bands;
mod channels;
mod fitted_rows;
mod latent_window;
mod location_scale;
mod log_hazard;
mod marginal_slope;
mod surface;
use bands::*;
use location_scale::LocationScaleModel;
use log_hazard::*;
use marginal_slope::MarginalSlopeModel;
use surface::*;
pub use bands::CompetingRisksBands;
pub use fitted_rows::{
    EntryExitBlock, FittedSurvivalBlocks, FittedSurvivalRows, IntervalRightEnds, LatentWindowRows,
    LocationScaleRows, LogHazardRows, MarginalSlopeRows, fitted_survival_rows,
};
pub use latent_window::{
    LatentWindowBand, LatentWindowPosterior, LatentWindowSurvivalResult,
    predict_latent_window_posterior, predict_latent_window_survival,
};
pub use gam_solve::model_types::InferenceCovarianceMode;

/// Resolved survival entry/exit column indices for a saved survival model.
///
/// `entry_col` is `None` when the model was trained with the right-censored
/// shorthand `Surv(time, event)`; callers synthesize a zero entry time per
/// row in that case via [`SurvivalTimeColumns::row_entry_time`]. Mirrors
/// the CLI predict path so every site that consumes saved survival
/// metadata applies the same fallback contract.
pub struct SurvivalTimeColumns {
    pub entry_col: Option<usize>,
    pub exit_col: usize,
}

impl SurvivalTimeColumns {
    /// Entry time for row `i`, defaulting to `0.0` when the saved model has
    /// no `survival_entry` column (right-censored shorthand).
    #[inline]
    pub fn row_entry_time(&self, data: ArrayView2<'_, f64>, i: usize) -> f64 {
        self.entry_col.map_or(0.0, |idx| data[[i, idx]])
    }
}

/// Resolve saved survival entry/exit column names against the runtime
/// `col_map`, treating an absent `survival_entry` as the right-censored
/// shorthand (entry times synthesized as zero downstream).
pub fn resolve_saved_survival_time_columns(
    model: &SavedModel,
    col_map: &HashMap<String, usize>,
) -> Result<SurvivalTimeColumns, String> {
    let entry_col: Option<usize> = model
        .survival_entry
        .as_deref()
        .map(|name| resolve_role_col(col_map, name, "entry"))
        .transpose()?;
    let exitname = model
        .survival_exit
        .as_ref()
        .ok_or_else(|| "survival model missing exit column metadata".to_string())?;
    let exit_col = resolve_role_col(col_map, exitname, "exit")?;
    Ok(SurvivalTimeColumns {
        entry_col,
        exit_col,
    })
}

/// Typed errors emitted by the survival prediction pipeline.
///
/// Each variant carries a pre-formatted `reason` string so `Display` is
/// byte-equivalent to the original `format!(...)` outputs the module used
/// before the typed-error migration. The category split lets callers
/// pattern-match on the failure kind without dragging the string apart.
#[derive(Debug, Clone)]
pub enum SurvivalPredictError {
    /// Request-level input did not satisfy the predict contract: bad offset
    /// lengths, malformed time grids, empty grids, non-finite times.
    InvalidInput { reason: String },
    /// The saved model is missing metadata required to drive the prediction
    /// (anchor, link/distribution tags, likelihood-mode marker, etc.) or
    /// carries legacy metadata that the current runtime refuses to consume.
    MissingFitMetadata { reason: String },
    /// Saved coefficient blocks, design columns, or baseline-timewiggle
    /// runtime dimensions disagree with the rebuilt prediction designs.
    IncompatibleSchema { reason: String },
    /// The requested combination of saved-model mode and predict-time
    /// options is not implemented in this library entry point (e.g.
    /// uncertainty for a plug-in prediction, or latent window prediction).
    UnsupportedConfiguration { reason: String },
    /// Posterior-mean prediction requires the fitted joint coefficient
    /// covariance in exactly the same block-concatenated coordinate system as
    /// the saved coefficient vector. Missing, malformed, or dimensionally
    /// incompatible covariance is an error; it must never change the requested
    /// estimand by falling back to a plug-in surface.
    PosteriorCovariance { reason: String },
    /// A numerical step (hazard / derivative / survival reconstruction)
    /// produced a non-finite or out-of-domain value that downstream code
    /// cannot consume.
    NumericalFailure { reason: String },
    /// The reported survival curve would increase at a requested cell,
    /// `dH/dt < 0`, so no non-negative hazard is the derivative of the
    /// cumulative hazard reported beside it (gam#3026). The fit's likelihood is
    /// defined only where the survival index increases, so the cell is refused
    /// rather than published with a hazard that belongs to a different curve.
    DecreasingSurvival { reason: String },
    /// Saved-model validation failed below this prediction layer; the model
    /// source error keeps its own payload/schema category.
    ModelPayload {
        context: &'static str,
        source: crate::inference::model::FittedModelError,
    },
}

impl std::fmt::Display for SurvivalPredictError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SurvivalPredictError::InvalidInput { reason }
            | SurvivalPredictError::MissingFitMetadata { reason }
            | SurvivalPredictError::IncompatibleSchema { reason }
            | SurvivalPredictError::UnsupportedConfiguration { reason }
            | SurvivalPredictError::PosteriorCovariance { reason }
            | SurvivalPredictError::NumericalFailure { reason }
            | SurvivalPredictError::DecreasingSurvival { reason } => f.write_str(reason),
            SurvivalPredictError::ModelPayload { context, source } => {
                write!(f, "{context}: {source}")
            }
        }
    }
}

impl std::error::Error for SurvivalPredictError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            SurvivalPredictError::ModelPayload { source, .. } => Some(source),
            SurvivalPredictError::InvalidInput { .. }
            | SurvivalPredictError::MissingFitMetadata { .. }
            | SurvivalPredictError::IncompatibleSchema { .. }
            | SurvivalPredictError::UnsupportedConfiguration { .. }
            | SurvivalPredictError::PosteriorCovariance { .. }
            | SurvivalPredictError::NumericalFailure { .. }
            | SurvivalPredictError::DecreasingSurvival { .. } => None,
        }
    }
}

impl From<SurvivalPredictError> for String {
    fn from(err: SurvivalPredictError) -> String {
        err.to_string()
    }
}

impl From<String> for SurvivalPredictError {
    /// Inbound conversion from the many `Result<_, String>` helpers this
    /// module still calls into (basis builders, fit deserializers,
    /// term-collection assembly). The text is preserved verbatim; we only
    /// pick a category so external messages flow through `?` without
    /// per-callsite `.map_err`.
    fn from(reason: String) -> SurvivalPredictError {
        SurvivalPredictError::InvalidInput { reason }
    }
}

impl From<gam_data::DataError> for SurvivalPredictError {
    /// Column-resolution failures from `resolve_role_col` / `resolve_col`
    /// land as `InvalidInput` since they reflect a mismatch between the
    /// caller-supplied predict frame and the model's expected schema.
    fn from(err: gam_data::DataError) -> SurvivalPredictError {
        SurvivalPredictError::InvalidInput {
            reason: err.to_string(),
        }
    }
}

/// Statistical target returned by the survival prediction API.
///
/// Survival, cumulative hazard, and hazard are nonlinear in the fitted
/// coefficients, so evaluating them at the posterior centre is not the same
/// estimand as integrating the coefficient posterior. The default is the
/// posterior-predictive surface. Callers that specifically need the historical
/// coefficient-mode surface must opt in to [`Self::Plugin`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SurvivalPredictEstimand {
    #[default]
    PosteriorMean,
    Plugin,
}

/// Inputs to the unified survival predict pipeline.
#[derive(Clone, Copy)]
pub struct SurvivalPredictRequest<'a> {
    pub model: &'a SavedModel,
    pub data: ArrayView2<'a, f64>,
    pub col_map: &'a HashMap<String, usize>,
    pub training_headers: Option<&'a Vec<String>>,
    pub primary_offset: &'a Array1<f64>,
    pub noise_offset: &'a Array1<f64>,
    /// If `None`, every row is evaluated at its own `age_exit`. If
    /// `Some(grid)`, every row is evaluated at every time in the grid.
    pub time_grid: Option<&'a [f64]>,
    /// When true, the result also carries posterior standard errors for the
    /// reported surfaces and linear predictors, from the same integration as
    /// the posterior mean. A single-event plug-in prediction has none and
    /// refuses the request.
    pub with_uncertainty: bool,
    /// Response-scale estimand. [`SurvivalPredictEstimand::PosteriorMean`] is
    /// the default; plug-in prediction is available only as an explicit opt-in.
    pub estimand: SurvivalPredictEstimand,
}

/// Result of [`predict_survival`].
pub struct SurvivalPredictResult {
    pub times: Vec<f64>,
    pub hazard: Array2<f64>,
    pub survival: Array2<f64>,
    pub cumulative_hazard: Array2<f64>,
    pub linear_predictor: Array1<f64>,
    pub likelihood_mode: SurvivalLikelihoodMode,
    /// Per-cell delta-method SE on the survival surface.  Same shape as
    /// `survival`.  Populated only when the request set
    /// `with_uncertainty = true` and the model class supports it.
    pub survival_se: Option<Array2<f64>>,
    /// Per-row delta-method SE on the linear predictor at the row's own
    /// exit time.  Length `n`.  Populated under the same conditions as
    /// `survival_se`.
    pub eta_se: Option<Array1<f64>>,
    /// Exact coefficient-covariance definition behind `survival_se`/`eta_se`.
    /// Result-owned provenance (#2296): presenters must serialize this, never
    /// the requested mode. `None` iff the result carries no uncertainty
    /// surfaces.
    pub covariance_source: Option<InferenceCovarianceMode>,
    /// The plug-in surface `S(eta_hat)` when `survival` carries the posterior
    /// mean `E[S(eta) | data]`; `None` when `survival` IS the plug-in (the
    /// [`SurvivalPredictEstimand::Plugin`] request).
    ///
    /// The posterior-mean path builds the plug-in prediction first and then
    /// replaces its surfaces with the quadrature means, so this costs one
    /// clone per CALL and no extra prediction. Publishing it means a presenter
    /// reports both estimands BY NAME rather than asking for one with a mode:
    /// `gam predict` has published `survival_prob_plugin` beside
    /// `survival_prob` since #2670, and the Python payload could not, because
    /// the surface it integrated was discarded here.
    pub survival_plugin: Option<Array2<f64>>,
    /// Lower and upper ends of the central posterior interval of `survival`,
    /// cell by cell, at the level [`predict_survival_with_band`] was asked for
    /// (gam#3560). They are quantiles of the posterior law of `S` itself — the
    /// law whose mean `survival` publishes — so each end is a value `S`
    /// attains and nothing is clamped; `mean ± z·survival_se` is not an
    /// interval of that law. `None` unless the band was requested.
    pub survival_lower: Option<Array2<f64>>,
    pub survival_upper: Option<Array2<f64>>,
}

/// The weight, mean and centred second moment `Σ wᵢ (fᵢ − f̄)²` of one
/// posterior functional over a weighted node rule.
///
/// Nodes are merged by the Chan–Golub–LeVeque pairwise update, so the centred
/// moment is a sum of non-negative terms: the variance is `≥ 0` by
/// construction and exactly `0` for a functional that is constant over the
/// nodes, at any node count. Recovering it as `E f² − (E f)²` instead cancels
/// catastrophically, with a rounding error that grows with the node count and
/// that no fixed multiple of machine epsilon bounds (gam#4086).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PosteriorMoment {
    weight: f64,
    mean: f64,
    centered: f64,
}

impl PosteriorMoment {
    /// No nodes yet.
    pub(crate) const EMPTY: Self = Self {
        weight: 0.0,
        mean: 0.0,
        centered: 0.0,
    };

    /// One node carrying the value `value`.
    pub(crate) const fn point(value: f64) -> Self {
        Self {
            weight: 1.0,
            mean: value,
            centered: 0.0,
        }
    }

    /// A unit-weight law with the given mean and (centred, non-negative)
    /// variance, as a closed-form producer reports it.
    fn from_mean_variance(mean: f64, variance: f64) -> Self {
        Self {
            weight: 1.0,
            mean,
            centered: variance,
        }
    }

    /// Add `other` with its weight multiplied by `scale ≥ 0`.
    pub(crate) fn merge(&mut self, scale: f64, other: Self) {
        let added = scale * other.weight;
        if added == 0.0 {
            return;
        }
        if self.weight == 0.0 {
            *self = Self {
                weight: added,
                mean: other.mean,
                centered: scale * other.centered,
            };
            return;
        }
        let total = self.weight + added;
        let difference = other.mean - self.mean;
        self.centered +=
            scale * other.centered + difference * difference * (self.weight * added / total);
        // The incremental form `f̄ + d·w/W` keeps the mean exact for a constant
        // functional; an infinite difference (a node at ±∞) falls back to the
        // convex combination, which carries the infinity without `∞ − ∞`.
        self.mean = if difference.is_finite() {
            self.mean + difference * (added / total)
        } else {
            self.mean * (self.weight / total) + other.mean * (added / total)
        };
        self.weight = total;
    }

    /// The same law with every node weight multiplied by `factor > 0`.
    pub(crate) fn scaled(self, factor: f64) -> Self {
        Self {
            weight: self.weight * factor,
            mean: self.mean,
            centered: self.centered * factor,
        }
    }

    /// The same law at total weight one.
    pub(crate) fn normalized(self) -> Self {
        Self {
            weight: 1.0,
            mean: self.mean,
            centered: self.centered / self.weight,
        }
    }

    pub(crate) fn mean(self) -> f64 {
        self.mean
    }

    pub(crate) fn variance(self) -> f64 {
        self.centered / self.weight
    }
}

impl gam_solve::quadrature::GhqValue for PosteriorMoment {
    fn zero() -> Self {
        Self::EMPTY
    }

    fn addweighted(&mut self, weight: f64, value: Self) {
        self.merge(weight, value);
    }

    fn scale(self, factor: f64) -> Self {
        self.scaled(factor)
    }
}

/// The posterior means of a moment surface.
fn posterior_moment_means<D: ndarray::Dimension>(
    moments: &ndarray::Array<PosteriorMoment, D>,
) -> ndarray::Array<f64, D> {
    moments.map(|moment| moment.mean())
}

/// The posterior standard deviations of a moment surface. The centred variance
/// is non-negative by construction, so the only refusal is a moment that is not
/// finite.
fn posterior_standard_errors<D: ndarray::Dimension>(
    moments: &ndarray::Array<PosteriorMoment, D>,
    label: &str,
) -> Result<ndarray::Array<f64, D>, SurvivalPredictError>
where
    D::Pattern: std::fmt::Debug,
{
    if let Some((index, moment)) = moments
        .indexed_iter()
        .find(|(_, moment)| !(moment.mean().is_finite() && moment.variance().is_finite()))
    {
        return Err(SurvivalPredictError::NumericalFailure {
            reason: format!(
                "posterior {label} moments must be finite at cell {index:?}: mean={}, variance={}",
                moment.mean(),
                moment.variance(),
            ),
        });
    }
    Ok(moments.map(|moment| moment.variance().sqrt()))
}

/// The family `req.model` was fitted as, on `req`'s frame.
fn survival_family<'a>(
    req: &SurvivalPredictRequest<'a>,
) -> Result<Box<dyn SurvivalFamily + 'a>, SurvivalPredictError> {
    Ok(match require_saved_survival_likelihood_mode(req.model)? {
        SurvivalLikelihoodMode::Transformation | SurvivalLikelihoodMode::Weibull => {
            Box::new(LogHazardModel::new(req)?)
        }
        SurvivalLikelihoodMode::LocationScale => Box::new(LocationScaleModel::new(req)?),
        SurvivalLikelihoodMode::MarginalSlope => Box::new(MarginalSlopeModel::new(req)?),
        mode @ (SurvivalLikelihoodMode::Latent | SurvivalLikelihoodMode::LatentBinary) => {
            return Err(SurvivalPredictError::UnsupportedConfiguration {
                reason: format!(
                    "the {} likelihood predicts event-window probabilities, not a survival curve; \
                     predict it without a time grid",
                    survival_likelihood_modename(mode)
                ),
            });
        }
    })
}

/// [`predict_survival`]'s posterior-mean prediction with, beside the posterior
/// standard deviations, the central posterior interval of every survival cell
/// at `level` (gam#3560), published as
/// [`SurvivalPredictResult::survival_lower`] and
/// [`SurvivalPredictResult::survival_upper`].
///
/// The interval is a pair of quantiles of the posterior law of `S` that the
/// published mean integrates, not `mean ± z·sd`: `S` is bounded and skewed near
/// either rail, where a symmetric band puts all of its miss mass in one tail and
/// covers values the law never reaches.
///
/// - A marginal-slope model of one score without a time wiggle, score warp or
///   link deviation has `S = Φ(−η(q, b))`, and under a normal posterior `(q, b)`
///   is bivariate normal. The band is the central interval of that law
///   ([`gam_solve::quadrature::central_response_interval_on_a_monotone_axis`]),
///   taken on `η` and carried through the decreasing map `S = Φ(−η)`, which
///   preserves quantiles and keeps both ends resolved where `S` is within
///   rounding of a rail.
/// - Every other marginal-slope band, and a location-scale band, is the
///   certified pair of quantiles of `S` over the nodes of the coefficient law.
/// - A transformation or Weibull cell's `log H` is linear in the coefficients
///   and `S = exp(−H)` is decreasing in it. Under a normal posterior the band is
///   the image of its Gaussian interval; under a cone-truncated one it is the
///   certified pair of quantiles of `S` over the truncated law's nodes.
///
/// `req.with_uncertainty` must be set and `level` must lie strictly inside
/// `(0, 1)`.
pub fn predict_survival_with_band(
    req: SurvivalPredictRequest<'_>,
    covariance_mode: InferenceCovarianceMode,
    level: f64,
) -> Result<SurvivalPredictResult, SurvivalPredictError> {
    if !(level > 0.0 && level < 1.0) {
        return Err(SurvivalPredictError::UnsupportedConfiguration {
            reason: format!(
                "a central survival band needs a level strictly inside (0, 1); got {level}"
            ),
        });
    }
    if !req.with_uncertainty || req.estimand != SurvivalPredictEstimand::PosteriorMean {
        return Err(SurvivalPredictError::UnsupportedConfiguration {
            reason: "a central survival band describes the posterior law of the posterior-mean \
                     prediction, so it needs with_uncertainty and the posterior-mean estimand"
                .to_string(),
        });
    }
    posterior_mean(&*survival_family(&req)?, true, covariance_mode, Some(level))
}

/// Posterior moments of a single-event survival prediction, row × time (row
/// for the linear predictor at each row's own exit time): centred moments of the
/// survival and the linear predictor, whose spread is published, and the
/// posterior mean of the event density.
struct SurvivalPosteriorMoments {
    survival: Array2<PosteriorMoment>,
    density_mean: Array2<f64>,
    eta: Array1<PosteriorMoment>,
    /// The central interval `(lower, upper)` of each cell's survival under the
    /// same law, present exactly when the pass was given a band level
    /// (gam#3560).
    survival_band: Option<Array2<(f64, f64)>>,
}

impl SurvivalPosteriorMoments {
    fn zeros(n_rows: usize, n_times: usize) -> Self {
        Self {
            survival: Array2::from_elem((n_rows, n_times), PosteriorMoment::EMPTY),
            density_mean: Array2::zeros((n_rows, n_times)),
            eta: Array1::from_elem(n_rows, PosteriorMoment::EMPTY),
            survival_band: None,
        }
    }
}

/// Replace the plug-in surfaces of `result` with those of the posterior-predictive
/// law in `moments`: survival `S̄ = E_θ[S]`, cumulative hazard `−log S̄`, and the
/// hazard `E_θ[f]/E_θ[S]`, both expectations from the same rule. That is the
/// predictive law's own hazard; the posterior mean of the hazard, `E_θ[f/S]`,
/// is a different quantity wherever `S` varies across the posterior and is
/// never published. Where `S̄ = 0` the hazard is infinite unless the plug-in's
/// is zero. When `uncertainty` names the band's moments and their
/// covariance definition, the posterior standard deviations under that law are
/// added; the plug-in survival is kept by name in `survival_plugin`.
fn publish_survival_posterior_moments(
    result: &mut SurvivalPredictResult,
    moments: &SurvivalPosteriorMoments,
    uncertainty: Option<(&SurvivalPosteriorMoments, InferenceCovarianceMode)>,
) -> Result<(), SurvivalPredictError> {
    let (n_rows, n_times) = result.survival.dim();
    for published in std::iter::once(moments).chain(uncertainty.map(|(band, _)| band)) {
        if published.survival.dim() != (n_rows, n_times)
            || published.density_mean.dim() != (n_rows, n_times)
            || published.eta.len() != n_rows
            || published
                .survival_band
                .as_ref()
                .is_some_and(|band| band.dim() != (n_rows, n_times))
        {
            return Err(SurvivalPredictError::IncompatibleSchema {
                reason: format!(
                    "posterior survival moments have shape {:?}, but the prediction is {n_rows}x{n_times}",
                    published.survival.dim()
                ),
            });
        }
    }
    let SurvivalPosteriorMoments {
        survival: survival_moments,
        density_mean,
        ..
    } = moments;
    // `result` is the plug-in prediction and the loop below overwrites its
    // surfaces with the posterior means, so the plug-in survival is taken
    // here: one clone per call.
    let survival_plugin = result.survival.clone();
    for row in 0..n_rows {
        for time in 0..n_times {
            let survival = survival_moments[[row, time]].mean().clamp(0.0, 1.0);
            let density = density_mean[[row, time]];
            if !density.is_finite() {
                return Err(SurvivalPredictError::NumericalFailure {
                    reason: format!(
                        "posterior survival density is not finite at row {row}, time column {time}: {density}"
                    ),
                });
            }
            if density < 0.0 {
                return Err(decreasing_survival_refusal(format!(
                    "posterior-mean event density {density:.3e} = -dE[S]/dt at row {row}, time column {time}"
                )));
            }
            result.survival[[row, time]] = survival;
            result.cumulative_hazard[[row, time]] = -survival.ln();
            result.hazard[[row, time]] = if survival > 0.0 {
                density / survival
            } else if result.hazard[[row, time]] == 0.0 {
                0.0
            } else {
                f64::INFINITY
            };
        }
    }
    result.survival_se = uncertainty
        .map(|(band, _)| posterior_standard_errors(&band.survival, "survival"))
        .transpose()?;
    result.eta_se = uncertainty
        .map(|(band, _)| posterior_standard_errors(&band.eta, "linear predictor"))
        .transpose()?;
    let band = uncertainty.and_then(|(band, _)| band.survival_band.as_ref());
    result.survival_lower = band.map(|band| band.map(|&(lower, _)| lower));
    result.survival_upper = band.map(|band| band.map(|&(_, upper)| upper));
    result.covariance_source = uncertainty.map(|(_, covariance_mode)| covariance_mode);
    result.survival_plugin = Some(survival_plugin);
    Ok(())
}

/// [`predict_competing_risks_survival`]'s posterior-mean prediction with, beside
/// the posterior standard deviations, the central posterior bands of the
/// surfaces [`CompetingRisksBands`] describes, at `level` (gam#3560).
/// `req.with_uncertainty` must be set and `level` must lie strictly inside
/// `(0, 1)`.
pub fn predict_competing_risks_with_band(
    req: SurvivalPredictRequest<'_>,
    covariance_mode: InferenceCovarianceMode,
    level: f64,
) -> Result<CompetingRisksPredictResult, SurvivalPredictError> {
    if !(level > 0.0 && level < 1.0) {
        return Err(SurvivalPredictError::UnsupportedConfiguration {
            reason: format!(
                "a competing-risks band needs a level strictly inside (0, 1); got {level}"
            ),
        });
    }
    if !req.with_uncertainty || req.estimand != SurvivalPredictEstimand::PosteriorMean {
        return Err(SurvivalPredictError::UnsupportedConfiguration {
            reason: "a competing-risks band describes the posterior law of the posterior-mean \
                     prediction, so it needs with_uncertainty and the posterior-mean estimand"
                .to_string(),
        });
    }
    log_hazard_competing_risks(&req, covariance_mode, Some(level))
}

/// Trapezoidal integral of a per-row survival curve `s(t)` sampled at the shared
/// increasing `times` grid, restricted to `[0, tau]` — the restricted mean
/// survival time (RMST) at horizon `tau`.
///
/// `RMST_i(tau) = \int_0^{tau} S_i(t) dt`. This is the standard clinical-trial
/// survival summary (`survRM2`, lifelines `restricted_mean_survival_time`,
/// flexsurv `rmst_*`): the area under the survival curve up to `tau`, equal to
/// the mean of `min(T_i, tau)`. The curve is integrated with the trapezoid rule
/// over the prediction grid; the head segment `[0, times[0]]` uses `S(0) = 1`
/// (every subject is alive at the time origin), and when `tau` falls strictly
/// inside a grid cell the survival value at `tau` is linearly interpolated so the
/// partial cell contributes exactly. Grid points beyond `tau` are dropped.
///
/// Returns `None` when the grid is empty or `tau <= 0` (no area to accumulate),
/// or when any sampled survival value on the integrated span is non-finite.
fn restricted_mean_survival_time_from_curve(
    times: &[f64],
    survival_row: ndarray::ArrayView1<'_, f64>,
    tau: f64,
) -> Option<f64> {
    if times.is_empty() || !(tau > 0.0) || !tau.is_finite() {
        return None;
    }
    if times.len() != survival_row.len() {
        return None;
    }

    // Survival at the cell boundaries we sweep through, starting from S(0) = 1.
    let mut prev_t = 0.0_f64;
    let mut prev_s = 1.0_f64;
    let mut area = 0.0_f64;

    for (idx, &t) in times.iter().enumerate() {
        if !t.is_finite() || t < prev_t {
            return None;
        }
        let s = survival_row[idx];
        if !s.is_finite() {
            return None;
        }
        if t >= tau {
            // tau lands in (prev_t, t]; interpolate S(tau) and add the partial cell.
            let span = t - prev_t;
            let s_tau = if span > 0.0 {
                let w = (tau - prev_t) / span;
                prev_s + w * (s - prev_s)
            } else {
                prev_s
            };
            area += 0.5 * (prev_s + s_tau) * (tau - prev_t);
            return Some(area);
        }
        area += 0.5 * (prev_s + s) * (t - prev_t);
        prev_t = t;
        prev_s = s;
    }

    // tau is beyond the last grid point: extend the last survival value flat to
    // tau (conservative, matches survRM2's tau-at-or-before-last-event contract;
    // callers wanting a strict horizon pass a tau within the grid).
    area += prev_s * (tau - prev_t);
    Some(area)
}

/// A restricted-mean-survival column together with the horizon it was
/// integrated to.
///
/// RMST is meaningless without its `tau` — "8.4 months" answers a different
/// question at a 12-month horizon than at a 24-month one — so the two travel
/// together and every reporting surface emits both.
#[derive(Clone, Debug)]
pub struct RestrictedMeanSurvival {
    /// The restriction horizon the area was accumulated to, in time units.
    pub tau: f64,
    /// Per-row `\int_0^{tau} S_i(t) dt`, one entry per predicted row.
    pub values: Array1<f64>,
}

/// The horizon a prediction grid supports: its last time point.
///
/// `None` when the grid is empty or its last point is not a positive finite
/// time, which are exactly the cases the RMST integral rejects.
fn prediction_horizon(times: &[f64]) -> Option<f64> {
    let tau = *times.last()?;
    (tau.is_finite() && tau > 0.0).then_some(tau)
}

impl SurvivalPredictResult {
    /// Restricted mean survival time over the prediction horizon — the area
    /// under each row's survival curve out to the last time on the grid.
    ///
    /// This is the reporting default: the horizon is the grid the caller
    /// already chose, so no separate knob decides it. Callers wanting a
    /// different `tau` use [`Self::restricted_mean_survival_time`] directly.
    pub fn rmst_over_prediction_horizon(&self) -> Option<RestrictedMeanSurvival> {
        let tau = prediction_horizon(&self.times)?;
        Some(RestrictedMeanSurvival {
            tau,
            values: self.restricted_mean_survival_time(tau)?,
        })
    }

    /// Per-row restricted mean survival time `\int_0^{tau} S_i(t) dt` from the
    /// predicted survival surface. `tau` is the restriction horizon (e.g. the
    /// study follow-up bound). Length-`n` vector, one RMST per predicted row.
    ///
    /// Returns `None` if the prediction grid is empty, `tau <= 0`, or any row's
    /// survival curve carries a non-finite value on `[0, tau]`.
    pub fn restricted_mean_survival_time(&self, tau: f64) -> Option<Array1<f64>> {
        let n = self.survival.nrows();
        let mut out = Array1::<f64>::zeros(n);
        for i in 0..n {
            let rmst =
                restricted_mean_survival_time_from_curve(&self.times, self.survival.row(i), tau)?;
            out[i] = rmst;
        }
        Some(out)
    }
}

impl CompetingRisksPredictResult {
    /// All-cause restricted mean survival time over the prediction horizon.
    ///
    /// The competing-risks counterpart of
    /// [`SurvivalPredictResult::rmst_over_prediction_horizon`], taken on the
    /// overall survival `exp(-sum_k H_k(t))`.
    pub fn overall_rmst_over_prediction_horizon(&self) -> Option<RestrictedMeanSurvival> {
        let tau = prediction_horizon(&self.times)?;
        Some(RestrictedMeanSurvival {
            tau,
            values: self.restricted_mean_overall_survival_time(tau)?,
        })
    }

    /// Per-row restricted mean survival time of the OVERALL (all-cause) survival
    /// curve, `\int_0^{tau} S_overall_i(t) dt`. For competing risks the relevant
    /// restricted-mean summary is taken on the all-cause survival
    /// `exp(-sum_k H_k(t))`; cause-specific restricted-mean-time-lost is
    /// `tau - RMST` partitioned by CIF and is left to the CIF surface directly.
    pub fn restricted_mean_overall_survival_time(&self, tau: f64) -> Option<Array1<f64>> {
        let n = self.overall_survival.nrows();
        let mut out = Array1::<f64>::zeros(n);
        for i in 0..n {
            let rmst = restricted_mean_survival_time_from_curve(
                &self.times,
                self.overall_survival.row(i),
                tau,
            )?;
            out[i] = rmst;
        }
        Some(out)
    }
}

/// Harrell's concordance index (C-index) of a survival risk score against
/// held-out outcomes. A larger `risk[i]` must predict a SHORTER survival time
/// (higher hazard). A pair is comparable exactly when its failure ordering is
/// observed: subject `a` had an event (`event[a] > 0.5`) and subject `b` was
/// still at risk afterwards — either `time[b] > time[a]`, or `time[b] ==
/// time[a]` with `b` censored (a censoring recorded at a death time happened
/// after the death). Two events at the same time are NOT comparable: neither
/// failed first, so the pair carries no ordering information. A comparable pair
/// is concordant when the earlier-failing subject carries the larger risk;
/// equal risks score half credit. `C = (concordant + 0.5·tied_risk) /
/// comparable`. `C = 0.5` is random ranking, `C = 1.0` a perfect ordering.
///
/// These are the pair rules of `survival::concordance`,
/// `lifelines.utils.concordance_index` and scikit-survival
/// `concordance_index_censored`.
///
/// Evaluated in `O(n log n)`: subjects are swept in descending time order one
/// tie block at a time against a Fenwick tree of the risk ranks of every subject
/// observed strictly later. A block's censored subjects enter the tree before
/// its events are queried (they are comparable partners of those events) and
/// its events enter after (tied events are not partners of each other). Counts
/// are exact integers, so the value equals the pair-loop definition exactly.
///
/// `time`, `event` (1 = event, 0 = censored), and `risk` must share length `n`.
/// Returns `None` on a length mismatch, on any non-finite `time`, `event` or
/// `risk` (the ordering of such a row is undefined), or when there are no
/// comparable pairs
/// (e.g. all rows censored).
pub fn harrell_concordance(time: &[f64], event: &[f64], risk: &[f64]) -> Option<f64> {
    let n = time.len();
    if n != event.len() || n != risk.len() {
        return None;
    }
    if time
        .iter()
        .chain(event)
        .chain(risk)
        .any(|value| !value.is_finite())
    {
        return None;
    }
    let mut levels = risk.to_vec();
    levels.sort_by(f64::total_cmp);
    levels.dedup();
    let rank_of = |value: f64| levels.partition_point(|&level| level < value);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| time[a].total_cmp(&time[b]));

    let mut later = RiskRankCounts::new(levels.len());
    let mut comparable: u64 = 0;
    // Twice the concordance numerator: 2 per concordant pair, 1 per risk tie.
    let mut concordant_halves: u64 = 0;
    let mut block_end = n;
    while block_end > 0 {
        let block_time = time[order[block_end - 1]];
        let mut block_start = block_end - 1;
        while block_start > 0 && time[order[block_start - 1]] == block_time {
            block_start -= 1;
        }
        let block = &order[block_start..block_end];
        for &row in block {
            if event[row] <= 0.5 {
                later.insert(rank_of(risk[row]));
            }
        }
        for &row in block {
            if event[row] > 0.5 {
                let rank = rank_of(risk[row]);
                let below = later.count_below(rank);
                let tied = later.count_below(rank + 1) - below;
                comparable += later.total;
                concordant_halves += 2 * below + tied;
            }
        }
        for &row in block {
            if event[row] > 0.5 {
                later.insert(rank_of(risk[row]));
            }
        }
        block_end = block_start;
    }
    if comparable == 0 {
        return None;
    }
    Some(concordant_halves as f64 / (2.0 * comparable as f64))
}

/// Fenwick (binary indexed) tree counting inserted risk ranks, for
/// [`harrell_concordance`].
struct RiskRankCounts {
    tree: Vec<u64>,
    total: u64,
}

impl RiskRankCounts {
    fn new(levels: usize) -> Self {
        Self {
            tree: vec![0; levels + 1],
            total: 0,
        }
    }

    fn insert(&mut self, rank: usize) {
        self.total += 1;
        let mut node = rank + 1;
        while node < self.tree.len() {
            self.tree[node] += 1;
            node += node & node.wrapping_neg();
        }
    }

    /// Number of inserted entries whose rank is strictly below `rank`.
    fn count_below(&self, rank: usize) -> u64 {
        let mut node = rank;
        let mut sum = 0;
        while node > 0 {
            sum += self.tree[node];
            node &= node - 1;
        }
        sum
    }
}

/// IPCW (inverse-probability-of-censoring-weighted) Brier score of a predicted
/// survival probability at a fixed horizon `tau` against held-out outcomes — the
/// Graf et al. (1999) estimator used by scikit-survival `brier_score`, `pec`, and
/// `survival::brier`.
///
/// `s_pred[i]` is the model's predicted survival probability `S(tau | x_i)`.
/// `time`/`event` are the held-out observed time and event indicator.
/// `censoring` is the Kaplan–Meier fit of the censoring survival
/// `G(t) = P(C > t)` ([`KaplanMeier::fit_censoring`]). Each subject's squared
/// residual `(target − Ŝ_i(τ))²` is reweighted by the inverse probability that
/// the subject's outcome at `τ` was observed:
///   * event at/before `τ` (`T_i ≤ τ, δ_i = 1`) → target `0` (dead), weight `1/G(T_i−)`;
///   * still alive past `τ` (`T_i > τ`)         → target `1` (alive), weight `1/G(τ)`;
///   * censored at/before `τ`                    → target undefined, contributes `0`.
///
/// The event weight is the left limit `G(T_i−) = P(C ≥ T_i)`, not `G(T_i)`: an
/// event tied with a censoring is recorded as an event, so the probability that
/// an event at `T_i` is observed is `P(C ≥ T_i)`, and
/// `E[δ·1{T ≤ τ}/G(T−)] = P(T ≤ τ)` is the identity that makes the estimator
/// unbiased (Gerds & Schumacher 2006). The right-continuous `G(T_i)` also removes
/// the censorings tied at `T_i`, so on tied (discretised) times it overweights
/// every such event by `1/(1 − c_j/n_j)`. A survivor past `τ` is observed when
/// `C > τ`, so its weight is the right-continuous `1/G(τ)`.
///
/// The score is the **sample mean over all valid subjects** (Graf normalization,
/// dividing by `n`, not by the sum of weights):
///   `BS(τ) = (1/n) Σ_i w_i·(target_i − Ŝ_i(τ))²`.
/// This is the convention scikit-survival / pec / `survival::brier` report, so
/// the value is directly comparable to those packages. Lower is better; `0` is
/// perfect. Returns `None` on length mismatch or when no subject is valid.
///
/// Subjects with non-finite or non-positive `time`/`event` are dropped from both
/// numerator and denominator. When `G` collapses to `0` at a weighting time the
/// IPCW weight is undefined; such a subject contributes `0` (rather than `∞`),
/// which keeps the estimator finite at the extreme tail where the censoring KM
/// runs out of support. (A censoring fit on the scored sample itself never has
/// `G(T_i−) = 0` at an observed `T_i`: subject `i` is in every earlier risk set.)
pub fn ipcw_brier_score(
    s_pred: &[f64],
    time: &[f64],
    event: &[f64],
    tau: f64,
    censoring: &KaplanMeier,
) -> Option<f64> {
    let n = s_pred.len();
    if n != time.len() || n != event.len() {
        return None;
    }
    let mut n_valid = 0.0_f64;
    let mut acc = 0.0_f64;
    for i in 0..n {
        if !time[i].is_finite() || !event[i].is_finite() || time[i] <= 0.0 {
            continue;
        }
        // Every valid subject counts toward the Graf denominator, even when its
        // IPCW contribution is zero (censored before τ, or G undefined).
        n_valid += 1.0;
        let (target, weight) = if time[i] <= tau && event[i] > 0.5 {
            // Failed at or before the horizon: contributes via 1/G(T_i−).
            let g = censoring.before(time[i]);
            if !(g > 0.0) {
                continue;
            }
            (0.0, 1.0 / g)
        } else if time[i] > tau {
            // Survived past the horizon: contributes via 1/G(τ).
            let g = censoring.at(tau);
            if !(g > 0.0) {
                continue;
            }
            (1.0, 1.0 / g)
        } else {
            // Censored at or before τ (and not an event past τ): no info.
            continue;
        };
        let resid = target - s_pred[i];
        acc += weight * resid * resid;
    }
    if n_valid == 0.0 {
        return None;
    }
    Some(acc / n_valid)
}

/// Per-subject scores read off a predicted survival path, from
/// [`monotone_survival_and_hazard_scores`].
#[derive(Clone, Debug, Default)]
pub struct HazardPathScores {
    /// `H(T_i) − δ_i·ln h(T_i)`: the negative log-likelihood of subject `i`
    /// under the piecewise-constant hazard implied by its survival path.
    pub log_losses: Vec<f64>,
    /// `½∫₀^{T_i} h² − δ_i·h(T_i)`: a proper score for the hazard model, and
    /// **not** a Brier score — see [`integrated_ipcw_brier_score`] for that.
    pub hazard_quadratic_losses: Vec<f64>,
}

/// Repair a predicted survival matrix into a valid survival path, then read the
/// per-subject hazard scores off it.
///
/// Each row of `raw` is clamped into `[0, 1]`, forced non-increasing, and
/// pinned to `1.0` in the first grid column. The piecewise-constant hazard on
/// interval `k` is then `(H(t_{k+1}) − H(t_k)) / Δt_k` with `H = −ln S`, and
/// each subject is scored at its own event time `T_i` — exactly on a grid point
/// when one coincides, otherwise by linear accumulation inside the containing
/// interval.
///
/// A prediction the observation contradicts with certainty scores `+∞`, not a
/// clipped finite number: a subject whose repaired survival reaches `0` by its
/// time `T_i` has infinite cumulative hazard there, and an event at a time of
/// zero predicted hazard has an infinite log-loss.
///
/// Returns the repaired matrix alongside the scores, because callers need the
/// same repaired matrix for [`integrated_ipcw_brier_score`]; scoring a
/// differently-repaired matrix would make the two metrics disagree about which
/// prediction they scored.
///
/// `grid` must start at the time origin `0` (the only time where `S = 1`, which
/// the pinned first column asserts) and be strictly increasing with at least two
/// points, `observed[i]` is `δ_i`, and every `event_times[i]` must be finite and positive — callers
/// validate that, since what to do about a malformed input is theirs to decide.
pub fn monotone_survival_and_hazard_scores(
    raw: ArrayView2<f64>,
    event_times: &[f64],
    observed: &[bool],
    grid: &[f64],
) -> (Array2<f64>, HazardPathScores) {
    let mut surv = raw.to_owned();
    for mut row in surv.rows_mut() {
        row[0] = 1.0;
        let mut prev = 1.0;
        for value in row.iter_mut() {
            *value = value.clamp(0.0, 1.0).min(prev);
            prev = *value;
        }
    }
    let dt: Vec<f64> = grid.windows(2).map(|pair| pair[1] - pair[0]).collect();
    let cumhaz = surv.mapv(|value| -value.ln());
    let mut haz = Array2::<f64>::zeros((surv.nrows(), surv.ncols() - 1));
    for row in 0..surv.nrows() {
        for col in 0..surv.ncols() - 1 {
            // Once the repaired survival has reached zero the cumulative hazard is
            // infinite, and so is every later hazard; `∞ − ∞` has no other value.
            haz[[row, col]] = if cumhaz[[row, col]].is_infinite() {
                f64::INFINITY
            } else {
                ((cumhaz[[row, col + 1]] - cumhaz[[row, col]]) / dt[col]).max(0.0)
            };
        }
    }
    let mut haz_sq_prefix = Array2::<f64>::zeros((surv.nrows(), surv.ncols()));
    for row in 0..surv.nrows() {
        for col in 0..haz.ncols() {
            haz_sq_prefix[[row, col + 1]] =
                haz_sq_prefix[[row, col]] + haz[[row, col]] * haz[[row, col]] * dt[col];
        }
    }
    let mut log_losses = vec![0.0; event_times.len()];
    let mut hazard_quadratic_losses = vec![0.0; event_times.len()];
    for (row, &time) in event_times.iter().enumerate() {
        let mut j = grid.partition_point(|value| *value < time);
        if j >= grid.len() {
            j = grid.len() - 1;
        }
        let interval_idx = j.saturating_sub(1);
        // An event time on a grid point reads the prefix sums there; any other time
        // adds its interval's correction, which reaches the same values continuously.
        let (h_z, h2_int, hcum_z) = if grid[j] == time {
            (
                haz[[row, interval_idx]],
                haz_sq_prefix[[row, j]],
                cumhaz[[row, j]],
            )
        } else {
            let elapsed = time - grid[interval_idx];
            let h = haz[[row, interval_idx]];
            (
                h,
                haz_sq_prefix[[row, interval_idx]] + h * h * elapsed,
                cumhaz[[row, interval_idx]] + h * elapsed,
            )
        };
        // A subject whose predicted survival is already zero at its own time is
        // contradicted with certainty by being observed there: both scores are
        // `+∞`, and the event terms `ln h` and `h` would otherwise form `∞ − ∞`.
        if hcum_z.is_infinite() {
            log_losses[row] = f64::INFINITY;
            hazard_quadratic_losses[row] = f64::INFINITY;
            continue;
        }
        log_losses[row] = hcum_z - if observed[row] { h_z.ln() } else { 0.0 };
        hazard_quadratic_losses[row] = 0.5 * h2_int - if observed[row] { h_z } else { 0.0 };
    }
    (
        surv,
        HazardPathScores {
            log_losses,
            hazard_quadratic_losses,
        },
    )
}

/// Integrated IPCW Brier score (IBS) — the time-integrated [`ipcw_brier_score`],
/// matching scikit-survival's `integrated_brier_score` and `pec`'s integrated
/// prediction-error curve.
///
/// `s_pred` is the `n × m` matrix of predicted survival probabilities whose
/// column `k` is `Ŝ_i(grid[k])`; `grid` is the strictly-increasing set of
/// evaluation times. The per-time Graf Brier `BS(grid[k])` is integrated by the
/// trapezoidal rule over the grid and normalized by the integration span:
///   `IBS = (1 / (t_max − t_min)) ∫_{t_min}^{t_max} BS(t) dt`.
///
/// `censoring` is the Kaplan–Meier fit of the censoring survival
/// `G(t) = P(C > t)` ([`KaplanMeier::fit_censoring`]).
/// Integration is restricted to grid points within `[grid[0], horizon]`; pass
/// `horizon = f64::INFINITY` to integrate the full grid. Restricting to the
/// observed support is the standard guard against the extrapolation tail where
/// no subject remains at risk and the IPCW weights become unstable.
///
/// Returns `None` if the grid is malformed (fewer than two usable points, wrong
/// width, non-increasing) or every per-time Brier is undefined.
pub fn integrated_ipcw_brier_score(
    s_pred: ArrayView2<f64>,
    time: &[f64],
    event: &[f64],
    grid: &[f64],
    horizon: f64,
    censoring: &KaplanMeier,
) -> Option<f64> {
    let m = grid.len();
    if m < 2 || s_pred.ncols() != m || s_pred.nrows() != time.len() {
        return None;
    }
    if grid.windows(2).any(|pair| !(pair[1] > pair[0])) {
        return None;
    }
    // Collect (time, Brier) at every grid point inside the integration window.
    let mut pts: Vec<(f64, f64)> = Vec::with_capacity(m);
    for k in 0..m {
        if grid[k] > horizon {
            break;
        }
        let col = s_pred.column(k);
        let col_slice: Vec<f64> = col.to_vec();
        if let Some(bs) = ipcw_brier_score(&col_slice, time, event, grid[k], censoring) {
            pts.push((grid[k], bs));
        }
    }
    if pts.len() < 2 {
        return None;
    }
    let span = pts[pts.len() - 1].0 - pts[0].0;
    if !(span > 0.0) {
        return None;
    }
    let mut integral = 0.0_f64;
    for w in pts.windows(2) {
        integral += 0.5 * (w[1].1 + w[0].1) * (w[1].0 - w[0].0);
    }
    Some(integral / span)
}

/// The data-driven grid a held-out survival prediction is scored on: `0`, 24
/// interior knots at the empirical quantiles `j / 25` of the finite positive
/// training times, and the largest such time, strictly increasing.
///
/// A fixed grid such as `{0, 1, 2, 5, 10, median}` suits only O(1)–O(10) survival
/// times; on any other scale it either runs far past the data, so an integrated
/// Brier is dominated by an empty extrapolation tail, or never reaches it.
/// Quantile knots resolve the event-dense region for both the survival-matrix
/// evaluation and the [`integrated_ipcw_brier_score`] integration. With no finite
/// positive time the grid is `[0, 1]`.
pub fn survival_score_grid(train_times: &[f64]) -> Vec<f64> {
    const INTERIOR: usize = 24;
    let mut times: Vec<f64> = train_times
        .iter()
        .copied()
        .filter(|value| value.is_finite() && *value > 0.0)
        .collect();
    let Some(max_t) = times.iter().copied().reduce(f64::max) else {
        return vec![0.0, 1.0];
    };
    times.sort_by(f64::total_cmp);
    let mut grid: Vec<f64> = Vec::with_capacity(INTERIOR + 2);
    grid.push(0.0);
    for j in 1..=INTERIOR {
        let p = j as f64 / (INTERIOR as f64 + 1.0);
        grid.push(gam_math::quantile::quantile_from_sorted(&times, p));
    }
    grid.push(max_t);
    grid.sort_by(f64::total_cmp);
    // Heavy ties pull many quantiles onto one value: drop the points that collapse
    // onto their predecessor, so the grid stays strictly increasing.
    grid.dedup_by(|a, b| (*a - *b).abs() <= f64::EPSILON * a.abs().max(*b).max(1.0));
    grid[0] = 0.0;
    if grid.len() < 2 {
        grid = vec![0.0, max_t.max(1.0)];
    }
    grid
}

/// Held-out scores of a predicted survival matrix, and their skill relative to a
/// null survival matrix when one is given. A field is `None` where the score has
/// no value on this input.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SurvivalPredictionScores {
    /// Integrated IPCW Brier score ([`integrated_ipcw_brier_score`]).
    pub brier: Option<f64>,
    /// Mean hazard quadratic score `½∫h² − δ·h(T)` ([`HazardPathScores`]).
    pub hazard_quadratic_score: Option<f64>,
    /// Mean hazard-path negative log-likelihood ([`HazardPathScores`]).
    pub logloss: Option<f64>,
    /// `(null − model) / |null|` of the integrated IPCW Brier score.
    pub lifted_brier: Option<f64>,
    /// `(null − model) / |null|` of the mean hazard quadratic score.
    pub lifted_hazard_quadratic_score: Option<f64>,
    /// `(null − model) / |null|` of the mean hazard-path log-loss.
    pub lifted_logloss: Option<f64>,
    /// Nagelkerke R² of the hazard-path log-likelihood over the null matrix's.
    pub nagelkerke_r2: Option<f64>,
}

/// Score a predicted survival matrix against the observed `(event_times, events)`
/// on `grid`, and against `null_survival` when it is given with the same shape.
///
/// Both matrices are repaired into survival paths by
/// [`monotone_survival_and_hazard_scores`] before scoring. The censoring
/// distribution is Kaplan–Meier on the evaluation set itself, so every model
/// scored on the same fold gets the same IPCW weights, and integration stops at
/// the largest observed time, before the tail where those weights blow up.
///
/// Every field is `None` when the shapes disagree, the grid does not start at
/// the time origin `0` or is not strictly increasing with at least two points,
/// or an event time is not finite and positive. The hazard-path scores integrate
/// from `t = 0`, where `S = 1`: a grid starting later has no column for the
/// hazard accumulated before its first point, and no interval containing an
/// event before it. What a malformed input means is decided here, once, for every front
/// door.
pub fn survival_prediction_scores(
    event_times: &[f64],
    events: &[f64],
    grid: &[f64],
    survival: ArrayView2<f64>,
    null_survival: Option<ArrayView2<f64>>,
) -> SurvivalPredictionScores {
    fn mean(values: &[f64]) -> f64 {
        values.iter().sum::<f64>() / values.len() as f64
    }
    if event_times.len() != events.len()
        || survival.nrows() != event_times.len()
        || survival.ncols() != grid.len()
        || grid.len() < 2
        || grid[0] != 0.0
        || grid.windows(2).any(|pair| pair[1] <= pair[0])
        || event_times.iter().any(|time| !time.is_finite() || *time <= 0.0)
    {
        return SurvivalPredictionScores::default();
    }
    let observed: Vec<bool> = events.iter().map(|value| *value > 0.5).collect();
    let censoring = KaplanMeier::fit_censoring(event_times, events);
    let horizon = event_times.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let score = |matrix: ArrayView2<f64>| {
        let (repaired, path) =
            monotone_survival_and_hazard_scores(matrix, event_times, &observed, grid);
        let brier = integrated_ipcw_brier_score(
            repaired.view(),
            event_times,
            events,
            grid,
            horizon,
            &censoring,
        );
        (brier, path)
    };
    let (brier, path) = score(survival);
    let hazard_quadratic_score = mean(&path.hazard_quadratic_losses);
    let logloss = mean(&path.log_losses);
    let mut scores = SurvivalPredictionScores {
        brier,
        hazard_quadratic_score: Some(hazard_quadratic_score),
        logloss: Some(logloss),
        ..SurvivalPredictionScores::default()
    };
    if let Some(null_matrix) = null_survival.filter(|matrix| matrix.dim() == survival.dim()) {
        let (null_brier, null_path) = score(null_matrix);
        // A relative skill over a null score of exactly zero, or over an infinite
        // null score, has no value; it is not divided by a clipped denominator.
        let relative_skill = |null: f64, model: f64| {
            (null != 0.0 && null.is_finite()).then(|| (null - model) / null.abs())
        };
        scores.lifted_brier = brier
            .zip(null_brier)
            .and_then(|(model, null)| relative_skill(null, model));
        scores.lifted_hazard_quadratic_score = relative_skill(
            mean(&null_path.hazard_quadratic_losses),
            hazard_quadratic_score,
        );
        scores.lifted_logloss = relative_skill(mean(&null_path.log_losses), logloss);
        scores.nagelkerke_r2 = gam_problem::diagnostics::nagelkerke_r_squared_from_log_likelihoods(
            -path.log_losses.iter().sum::<f64>(),
            -null_path.log_losses.iter().sum::<f64>(),
            event_times.len(),
        );
    }
    scores
}

/// Right-continuous Kaplan–Meier survival estimator `Ŝ(t) = ∏_{t_j ≤ t}(1 − d_j/n_j)`.
///
/// Built from observed `(time, event)` pairs. To estimate the **censoring**
/// survival `G(t) = P(C > t)` required by the IPCW Brier score, fit with the
/// event indicator flipped (`1 − event`) so that censorings are the "events"
/// of the reversed process — see [`KaplanMeier::fit_censoring`].
#[derive(Clone, Debug, Default)]
pub struct KaplanMeier {
    /// `(event_time, survival_after_that_time)`, strictly increasing in time.
    steps: Vec<(f64, f64)>,
}

impl KaplanMeier {
    /// Fit the survival of the process whose event indicator is `event > 0.5`.
    pub fn fit(time: &[f64], event: &[f64]) -> Self {
        let mut rows: Vec<(f64, bool)> = time
            .iter()
            .zip(event.iter())
            .filter_map(|(&t, &e)| {
                (t.is_finite() && e.is_finite() && t > 0.0).then_some((t, e > 0.5))
            })
            .collect();
        rows.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut steps = Vec::new();
        let mut at_risk = rows.len() as f64;
        let mut survival = 1.0_f64;
        let mut i = 0usize;
        while i < rows.len() {
            let t = rows[i].0;
            let mut j = i;
            let mut deaths = 0usize;
            while j < rows.len() && rows[j].0 == t {
                deaths += usize::from(rows[j].1);
                j += 1;
            }
            if deaths > 0 && at_risk > 0.0 {
                survival *= ((at_risk - deaths as f64) / at_risk).max(0.0);
                steps.push((t, survival));
            }
            at_risk -= (j - i) as f64;
            i = j;
        }
        Self { steps }
    }

    /// Left limit `Ŝ(t−)`: survival at the last event time strictly before `t`
    /// (and `1.0` at or before the first event). This is `P(T ≥ t)` where
    /// [`Self::at`] is `P(T > t)`; the two differ exactly at an event time.
    pub fn before(&self, t: f64) -> f64 {
        let idx = self.steps.partition_point(|&(time, _)| time < t);
        if idx == 0 { 1.0 } else { self.steps[idx - 1].1 }
    }

    /// Fit the censoring survival `G(t) = P(C > t)` by reversing the event role:
    /// a censored observation (`event ≤ 0.5`) is an "event" of the censoring
    /// process and a death (`event > 0.5`) is a censoring of it.
    pub fn fit_censoring(time: &[f64], event: &[f64]) -> Self {
        let flipped: Vec<f64> = event
            .iter()
            .map(|&e| if e > 0.5 { 0.0 } else { 1.0 })
            .collect();
        Self::fit(time, &flipped)
    }

    /// [`Self::at`] evaluated across a whole grid.
    pub fn on_grid(&self, grid: &[f64]) -> Vec<f64> {
        grid.iter().map(|&t| self.at(t)).collect()
    }

    /// Right-continuous step lookup: `Ŝ(t)` = survival at the last event time
    /// `≤ t` (and `1.0` before the first event). `steps` is sorted by
    /// construction, so the lookup is a binary search: IPCW scoring evaluates
    /// the censoring curve once per subject per grid point against one step per
    /// distinct censoring time. A NaN `t` precedes no step and reads `1.0`.
    pub fn at(&self, t: f64) -> f64 {
        let idx = self.steps.partition_point(|&(time, _)| time <= t);
        if idx == 0 { 1.0 } else { self.steps[idx - 1].1 }
    }
}

/// Joint cause-specific competing-risks prediction result.
pub struct CompetingRisksPredictResult {
    pub times: Vec<f64>,
    pub endpoint_names: Vec<String>,
    /// Cause-specific instantaneous hazards, shaped endpoint x row x time.
    pub hazard: Vec<Array2<f64>>,
    /// Endpoint-specific survival surfaces exp(-H_k(t)), endpoint x row x time.
    pub survival: Vec<Array2<f64>>,
    /// Cause-specific cumulative hazards, endpoint x row x time.
    pub cumulative_hazard: Vec<Array2<f64>>,
    /// Aalen-Johansen cumulative incidence, endpoint x row x time.
    pub cif: Vec<Array2<f64>>,
    /// Overall survival exp(-sum_k H_k(t)), row x time.
    pub overall_survival: Array2<f64>,
    /// Per-endpoint linear predictor at each row's own exit time, endpoint x row.
    pub linear_predictor: Vec<Array1<f64>>,
    pub likelihood_mode: SurvivalLikelihoodMode,
    /// Exact covariance definition used for posterior standard errors.
    /// `None` means no uncertainty was requested.
    pub covariance_source: Option<InferenceCovarianceMode>,
    /// Posterior standard deviation of each cause-specific hazard surface.
    pub hazard_se: Option<Vec<Array2<f64>>>,
    /// Posterior standard deviation of each endpoint-specific survival surface.
    pub survival_se: Option<Vec<Array2<f64>>>,
    /// Posterior standard deviation of each cause-specific cumulative hazard.
    pub cumulative_hazard_se: Option<Vec<Array2<f64>>>,
    /// Posterior standard deviation of each cause-specific cumulative incidence.
    pub cif_se: Option<Vec<Array2<f64>>>,
    /// Posterior standard deviation of the all-cause survival surface.
    pub overall_survival_se: Option<Array2<f64>>,
    /// Posterior standard deviation of each cause-specific linear predictor.
    pub eta_se: Option<Vec<Array1<f64>>>,
    /// Central posterior bands of the surfaces whose law this prediction can
    /// invert, at the level [`predict_competing_risks_with_band`] was asked for
    /// (gam#3560); `None` unless a band was requested.
    pub bands: Option<CompetingRisksBands>,
}

/// The single-event survival prediction `req.estimand` names, with its posterior
/// standard deviations when `req.with_uncertainty` is set. A surface whose
/// survival curve increases at a requested cell is refused by name (gam#3026).
///
/// The posterior mean is always `E[S | D, ρ̂]`: `covariance_mode` governs only
/// the reported uncertainty, so requesting an interval never moves the point
/// (gam#398, gam#3421).
pub fn predict_survival(
    req: SurvivalPredictRequest<'_>,
    covariance_mode: InferenceCovarianceMode,
) -> Result<SurvivalPredictResult, SurvivalPredictError> {
    if req.estimand == SurvivalPredictEstimand::PosteriorMean {
        return posterior_mean(
            &*survival_family(&req)?,
            req.with_uncertainty,
            covariance_mode,
            None,
        );
    }
    let result = predict_survival_coefficient_law(req)?;
    refuse_decreasing_survival(&result)?;
    Ok(result)
}

/// The survival law at the coefficients `req.model` carries, for an integrator
/// that sums it over coefficient draws: a Monte Carlo reference reads it. It is
/// the plug-in pass of [`predict_survival`] without the refusal of a decreasing
/// survival curve: where the law's survival rises, its hazard is the negative
/// `dH/dt` it is, so a sum of `S·h` over draws is exactly `−d/dt` of the same
/// sum of `S`, and the integrator refuses only the curve it publishes
/// (gam#3026). It is not a survival prediction; publish through
/// [`predict_survival`].
pub fn predict_survival_coefficient_law(
    req: SurvivalPredictRequest<'_>,
) -> Result<SurvivalPredictResult, SurvivalPredictError> {
    if req.with_uncertainty {
        return Err(SurvivalPredictError::UnsupportedConfiguration {
            reason: "posterior uncertainty describes the posterior-mean prediction; the plug-in \
                     has none"
                .to_string(),
        });
    }
    survival_family(&req)?.plugin()
}

/// The competing-risks prediction of a transformation or Weibull model fitted
/// with two or more causes. A surface whose cause-specific hazard is negative at
/// a requested cell is refused by name.
pub fn predict_competing_risks_survival(
    req: SurvivalPredictRequest<'_>,
    covariance_mode: InferenceCovarianceMode,
) -> Result<CompetingRisksPredictResult, SurvivalPredictError> {
    log_hazard_competing_risks(&req, covariance_mode, None)
}

fn saved_cause_specific_timewiggles(
    model: &SavedModel,
    fit: &UnifiedFitResult,
    cause_count: usize,
) -> Result<Vec<Option<SavedBaselineTimeWiggleRuntime>>, SurvivalPredictError> {
    let has_metadata = model.baseline_timewiggle_knots.is_some()
        || model.baseline_timewiggle_degree.is_some()
        || model.baseline_timewiggle_penalty_orders.is_some()
        || model.baseline_timewiggle_double_penalty.is_some()
        || model.beta_baseline_timewiggle_by_cause.is_some();
    if !has_metadata {
        return Ok(vec![None; cause_count]);
    }
    let knots = model.baseline_timewiggle_knots.clone().ok_or_else(|| {
        "joint cause-specific survival missing baseline_timewiggle_knots".to_string()
    })?;
    let degree = model.baseline_timewiggle_degree.ok_or_else(|| {
        "joint cause-specific survival missing baseline_timewiggle_degree".to_string()
    })?;
    let penalty_orders = model
        .baseline_timewiggle_penalty_orders
        .clone()
        .ok_or_else(|| {
            "joint cause-specific survival missing baseline_timewiggle_penalty_orders".to_string()
        })?;
    let double_penalty = model.baseline_timewiggle_double_penalty.ok_or_else(|| {
        "joint cause-specific survival missing baseline_timewiggle_double_penalty".to_string()
    })?;
    let by_cause = model
        .beta_baseline_timewiggle_by_cause
        .as_ref()
        .ok_or_else(|| {
            "joint cause-specific survival missing beta_baseline_timewiggle_by_cause".to_string()
        })?;
    if by_cause.len() != cause_count {
        return Err(SurvivalPredictError::IncompatibleSchema {
            reason: format!(
                "joint cause-specific survival has {} timewiggle coefficient blocks, expected {cause_count}",
                by_cause.len()
            ),
        });
    }
    for (cause, (block, beta_w)) in fit.blocks.iter().zip(by_cause).enumerate() {
        if beta_w.len() > block.beta.len() {
            return Err(SurvivalPredictError::IncompatibleSchema {
                reason: format!(
                    "joint cause-specific survival cause {} timewiggle beta has length {}, but endpoint beta has {} coefficients",
                    cause + 1,
                    beta_w.len(),
                    block.beta.len()
                ),
            });
        }
    }
    Ok(by_cause
        .iter()
        .map(|beta| {
            Some(SavedBaselineTimeWiggleRuntime {
                knots: knots.clone(),
                degree,
                penalty_orders: penalty_orders.clone(),
                double_penalty,
                beta: beta.clone(),
            })
        })
        .collect())
}

/// The named refusal of a published survival surface whose curve increases,
/// `dH/dt < 0` (gam#3026). Every survival surface that is published, the
/// plug-in ([`refuse_decreasing_survival`]) and the posterior mean
/// ([`publish_survival_posterior_moments`]), declines such a cell through this
/// one route. `detail` names the quantity that went negative and where.
#[cold]
#[inline(never)]
pub(crate) fn decreasing_survival_refusal(detail: String) -> SurvivalPredictError {
    SurvivalPredictError::DecreasingSurvival {
        reason: format!(
            "survival prediction refused: the reported survival curve increases here ({detail}), \
             so no hazard h >= 0 is the derivative dH/dt of the reported cumulative hazard; the \
             fitted model is not a survival model at this cell"
        ),
    }
}

/// Refuse a plug-in survival surface that reports a negative hazard anywhere.
/// The hazard of every family is the derivative of the cumulative hazard
/// reported beside it, sign included, so `h < 0` is a cell where the reported
/// survival rises: no survival function reports it, and publishing `h = 0`
/// there instead would pair the curve with the hazard of a different one.
fn refuse_decreasing_survival(result: &SurvivalPredictResult) -> Result<(), SurvivalPredictError> {
    match result
        .hazard
        .indexed_iter()
        .find(|(_, hazard)| **hazard < 0.0)
    {
        Some(((row, time), hazard)) => Err(decreasing_survival_refusal(format!(
            "hazard dH/dt={hazard:.6e} < 0 at row {row}, time column {time}"
        ))),
        None => Ok(()),
    }
}

/// Cumulative hazard and hazard of the probit survival law `S(t) = Φ(−η(t))`
/// at one cell, from the index and its complete time derivative:
///
/// ```text
///   H = −log Φ(−η),   h = dH/dt = φ(η)/Φ(−η) · η′
/// ```
///
/// `h` is the exact derivative of the `H` returned beside it for every finite
/// rate, its sign included, so a consumer composing the two (the cumulative
/// incidence `∫ exp(−Σ ΔH) h`) reads one curve, and an integrator summing
/// `S·h` over coefficient draws or quadrature nodes obtains `−d/dt` of its sum
/// of `S`. The survival domain is `η′ ≥ 0`, and it is the fit's own: its
/// likelihood carries `log η′` at every event and holds
/// `q′ ≥ derivative_guard ≥ 0` at every row. A time-constant slope has
/// `η′ = α_q·q′ ≥ α_q·derivative_guard ≥ 0` at every `t` by construction (the
/// I-spline time block has `M_k ≥ 0` on all of `ℝ` and is coned to `β ≥ 0`, the
/// baseline offset's rate is `S₀h₀/φ ≥ 0`, and `α_q > 0`), so its fitted law
/// never leaves the domain; `η′ = 0` is a flat stretch with `h = dH/dt = 0`
/// exactly. A slope that varies along follow-up carries no such guarantee:
/// `η′ = α_q·q′ + (α_b + z)·b′` is affine in `z` with an unsigned `b′(t)`
/// (gam#2767). Where `η′ < 0` this returns the negative `h` it is; it is never
/// clamped, and the surfaces that publish a hazard refuse it
/// ([`decreasing_survival_refusal`]).
#[inline]
pub(crate) fn probit_survival_hazard_components(
    eta: f64,
    eta_derivative: f64,
) -> Result<(f64, f64), SurvivalPredictError> {
    if !(eta.is_finite() && eta_derivative.is_finite()) {
        return Err(SurvivalPredictError::NumericalFailure {
            reason: format!(
                "saved survival marginal-slope prediction produced invalid survival index derivative: eta={eta}, eta_t={eta_derivative}"
            ),
        });
    }

    // Survival marginal-slope defines S(t) = Phi(-eta(t)). The event density
    // is f(t) = phi(eta(t)) * eta'(t), while the hazard rate exposed by the
    // prediction API is h(t) = f(t) / S(t). The signed-probit helper returns
    // both log Phi(-eta) and the stable Mills ratio phi(eta) / Phi(-eta).
    let (log_survival, mills_ratio) = signed_probit_logcdf_and_mills_ratio(-eta);
    let cumulative_hazard = -log_survival;
    let hazard = if eta_derivative == 0.0 {
        0.0
    } else {
        mills_ratio * eta_derivative
    };
    // `>= 0.0` rejects NaN (a programming-bug signal) and accepts the full
    // mathematical range [0, +∞] of the cumulative hazard. Saturated probit
    // fits where the model genuinely says S(t)→0 produce a +∞ cumulative
    // hazard — that is the truthful answer, and the consumer's
    // `survival = exp(-cum).clamp(0,1)` handles it cleanly. Rejecting +∞ would
    // force the predictor to fail on models that the inner solver has already
    // certified as a valid fit.
    if !(cumulative_hazard >= 0.0 && !hazard.is_nan()) {
        return Err(SurvivalPredictError::NumericalFailure {
            reason: format!(
                "saved survival marginal-slope prediction produced invalid survival components: eta={eta}, eta_t={eta_derivative}, log_survival={log_survival}, hazard={hazard}"
            ),
        });
    }
    Ok((cumulative_hazard, hazard))
}

#[inline]
fn royston_parmar_survival_hazard_components(
    eta: f64,
    eta_derivative: f64,
) -> Result<(f64, f64), SurvivalPredictError> {
    // `eta = log Λ(t)` and `eta_derivative = d(log Λ)/dt`, so the instantaneous
    // hazard is `h(t) = Λ(t) · eta_derivative = dΛ/dt`, its sign included. Where
    // `eta_derivative < 0` the law's cumulative hazard falls and its survival
    // rises, and `h` is the negative `dΛ/dt` it is (gam#3575): a coefficient
    // node of a posterior rule can sit there, and the integrator's `Σ S·h` is
    // `−d/dt` of its `Σ S` only if that node's `h` is not refused or clamped.
    // The surfaces that PUBLISH a hazard refuse a negative one
    // (`refuse_decreasing_survival`), exactly as for the probit law
    // (`probit_survival_hazard_components`). Only a non-finite `eta` or
    // derivative is refused here.
    //
    // `eta_derivative == 0` is a VALID boundary value, not a failure. The RP
    // baseline `log Λ(t)` is an I-spline (monotone non-decreasing cumulative
    // hazard): beyond its last interior knot every I-spline basis is flat, so
    // its time-derivative is exactly 0 and the instantaneous hazard there is 0
    // (`S(t)` locally constant). Any RP model predicted on a grid that extends
    // past its training support hits this regime on the tail nodes. The earlier
    // strict `> 0.0` gate spuriously failed those predictions (#1564). The
    // probit / marginal-slope sibling (`probit_survival_hazard_components`)
    // maps a zero derivative to a zero hazard; the RP guard must match.
    if !(eta.is_finite() && eta_derivative.is_finite()) {
        return Err(SurvivalPredictError::NumericalFailure {
            reason: format!(
                "saved Royston-Parmar survival prediction produced invalid log-cumulative-hazard derivative: eta={eta}, eta_t={eta_derivative}"
            ),
        });
    }
    let cumulative_hazard = eta.exp();
    // `h(t) = Λ(t) · d(log Λ)/dt`. Compute the zero-derivative boundary FIRST so
    // the `Λ = +∞` (saturated tail, `eta >~ 709.78`) × `0` (flat I-spline)
    // indeterminate form resolves to the mathematically correct `0`, not the
    // `NaN` that `f64::INFINITY * 0.0` produces. A flat cumulative hazard has
    // zero instantaneous hazard regardless of its (possibly saturated) level.
    let hazard = if eta_derivative == 0.0 {
        0.0
    } else {
        cumulative_hazard * eta_derivative
    };
    // Royston-Parmar parameterizes `eta = log Lambda(t)`, so `Lambda = exp(eta)`
    // is unbounded above and `exp(eta)` saturates to `+∞` in f64 once
    // `eta >~ 709.78` — exactly the regime a saturated RP fit produces in the
    // right tail. The math is well-defined (`S(t) → 0`, `h(t) → ∞`); rejecting
    // `+∞` here would crash predict on a fit the inner solver already accepted.
    // `>= 0.0` rejects NaN (the only true bug signal) while allowing the full
    // [0, +∞] range. The consumer materializes survival via
    // `survival = exp(-cum).clamp(0, 1)`, which collapses cleanly at saturation.
    if !(cumulative_hazard >= 0.0 && !hazard.is_nan()) {
        return Err(SurvivalPredictError::NumericalFailure {
            reason: format!(
                "saved Royston-Parmar survival prediction produced invalid survival components: eta={eta}, eta_t={eta_derivative}, cumulative_hazard={cumulative_hazard}, hazard={hazard}"
            ),
        });
    }
    Ok((cumulative_hazard, hazard))
}

fn location_scale_hazard_component(
    eta: f64,
    eta_derivative: f64,
    inverse_link: &InverseLink,
) -> Result<f64, String> {
    if !(eta.is_finite() && eta_derivative.is_finite() && eta_derivative > 0.0) {
        return Err(format!(
            "survival location-scale hazard requires finite eta and positive eta_t, got eta={eta}, eta_t={eta_derivative}"
        ));
    }
    match inverse_link {
        InverseLink::Standard(StandardLink::Probit) => {
            let (_, hazard) = probit_survival_hazard_components(eta, eta_derivative)?;
            Ok(hazard)
        }
        InverseLink::Standard(StandardLink::CLogLog) => {
            let (_, hazard) = royston_parmar_survival_hazard_components(eta, eta_derivative)?;
            Ok(hazard)
        }
        InverseLink::Standard(StandardLink::Logit) => {
            let failure = if eta >= 0.0 {
                1.0 / (1.0 + (-eta).exp())
            } else {
                let exp_eta = eta.exp();
                exp_eta / (1.0 + exp_eta)
            };
            Ok(failure * eta_derivative)
        }
        InverseLink::Standard(StandardLink::Identity) => {
            let survival = 1.0 - eta;
            if !(survival.is_finite() && survival > 0.0) {
                return Err(format!(
                    "survival location-scale identity link produced invalid survival={survival} at eta={eta}"
                ));
            }
            Ok(eta_derivative / survival)
        }
        _ => {
            let jet = inverse_link_jet_for_inverse_link(inverse_link, eta)
                .map_err(|err| format!("survival location-scale inverse-link jet failed: {err}"))?;
            let survival = 1.0 - jet.mu;
            let hazard = jet.d1 * eta_derivative / survival;
            if !(survival.is_finite() && survival > 0.0 && hazard.is_finite() && hazard >= 0.0) {
                return Err(format!(
                    "survival location-scale inverse link produced invalid hazard components: eta={eta}, eta_t={eta_derivative}, failure={}, d_failure={}, survival={survival}, hazard={hazard}",
                    jet.mu, jet.d1
                ));
            }
            Ok(hazard)
        }
    }
}

// ---------------------------------------------------------------------------
// Shared library helpers (used by the CLI wrapper too).
// ---------------------------------------------------------------------------

/// The survival likelihood a saved model was fitted with.
pub fn require_saved_survival_likelihood_mode(
    model: &SavedModel,
) -> Result<SurvivalLikelihoodMode, SurvivalPredictError> {
    let raw = model.survival_likelihood().ok_or_else(|| {
        "saved survival model is missing survival_likelihood metadata; refit".to_string()
    })?;
    parse_survival_likelihood_mode(raw).map_err(SurvivalPredictError::from)
}

/// Baseline config persisted by the saved survival model.
pub fn saved_survival_runtime_baseline_config(
    model: &SavedModel,
) -> Result<SurvivalBaselineConfig, SurvivalPredictError> {
    survival_baseline_config_from_model(model).map_err(SurvivalPredictError::from)
}

/// Resolve the covariate `TermCollectionSpec` for prediction, remapping
/// saved training-column indices onto the runtime dataset's layout.
pub fn resolve_termspec_for_prediction(
    modelspec: &Option<TermCollectionSpec>,
    training_headers: Option<&Vec<String>>,
    col_map: &HashMap<String, usize>,
    spec_label: &str,
) -> Result<TermCollectionSpec, SurvivalPredictError> {
    let saved = modelspec.as_ref().ok_or_else(|| {
        format!(
            "model is missing {spec_label}; refit to guarantee train/predict design consistency"
        )
    })?;
    saved.validate_frozen(spec_label)?;
    let headers = training_headers.ok_or_else(|| {
        "model is missing training_headers; refit to guarantee stable feature mapping at prediction time"
            .to_string()
    })?;
    let remapped = remap_term_collectionspec_columns(saved, headers, col_map)?;
    remapped.validate_frozen(spec_label)?;
    Ok(remapped)
}

fn remap_term_collectionspec_columns(
    spec: &TermCollectionSpec,
    training_headers: &[String],
    prediction_column_map: &HashMap<String, usize>,
) -> Result<TermCollectionSpec, SurvivalPredictError> {
    // Delegate the (variant-exhaustive, easy-to-miss-a-field) walk to the
    // single shared authority on TermCollectionSpec; supply the survival
    // train→predict resolution as the per-index remap closure.
    spec.remap_feature_columns(|index| -> Result<usize, SurvivalPredictError> {
        let name = training_headers
            .get(index)
            .ok_or_else(|| format!("saved training column index {index} is out of bounds"))?;
        resolve_role_col(prediction_column_map, name, "prediction")
            .map_err(SurvivalPredictError::from)
    })
}

/// Canonical saved fit result for prediction.
pub fn fit_result_from_saved_model_for_prediction(
    model: &SavedModel,
) -> Result<UnifiedFitResult, String> {
    saved_fit_result(model).cloned()
}

/// Borrow the saved canonical fit result, for readers that need no owned copy.
pub fn saved_fit_result(model: &SavedModel) -> Result<&UnifiedFitResult, String> {
    model
        .fit_result
        .as_ref()
        .ok_or_else(|| "model is missing canonical fit_result payload; refit".to_string())
}

/// Resolve the saved survival location-scale fit result.
///
/// Returns a `UnifiedFitResult` with the fitted inverse-link state
/// re-applied -- matching the CLI's behaviour in
/// `main.rs::saved_survival_location_scale_fit_result`.
pub fn saved_survival_location_scale_fit_result(
    model: &SavedModel,
) -> Result<UnifiedFitResult, SurvivalPredictError> {
    model.saved_prediction_runtime()?;
    let mut fit = model.fit_result.clone().ok_or_else(|| {
        "saved location-scale survival model missing canonical fit_result; refit".to_string()
    })?;
    let inverse_link = resolve_survival_inverse_link_from_saved(model)?;
    apply_inverse_link_state_to_fit_result(&mut fit, &inverse_link);
    Ok(fit)
}

pub fn apply_inverse_link_state_to_fit_result(
    fit_result: &mut UnifiedFitResult,
    inverse_link: &InverseLink,
) {
    fit_result.fitted_link = match inverse_link {
        InverseLink::LatentCLogLog(state) => FittedLinkState::LatentCLogLog { state: *state },
        InverseLink::Sas(state) => FittedLinkState::Sas {
            state: *state,
            covariance: None,
        },
        InverseLink::BetaLogistic(state) => FittedLinkState::BetaLogistic {
            state: *state,
            covariance: None,
        },
        InverseLink::Mixture(state) => FittedLinkState::Mixture {
            state: state.clone(),
            covariance: None,
        },
        InverseLink::Standard(_) => FittedLinkState::Standard(None),
    };
}

/// Resolve the saved survival inverse-link from saved link metadata and fitted
/// state.
pub fn resolve_survival_inverse_link_from_saved(
    model: &SavedModel,
) -> Result<InverseLink, SurvivalPredictError> {
    if let Some(link) = model.link.as_ref() {
        return Ok(link.clone());
    }
    Err(SurvivalPredictError::MissingFitMetadata {
        reason: "saved survival model is missing link metadata; refit".to_string(),
    })
}

/// Rebuild the saved baseline-timewiggle entry/exit/derivative design blocks
/// from the saved runtime metadata. Returns `None` when the saved model has no
/// baseline-timewiggle.
pub fn saved_baseline_timewiggle_components(
    eta_entry: &Array1<f64>,
    eta_exit: &Array1<f64>,
    derivative_exit: &Array1<f64>,
    model: &SavedModel,
) -> Result<Option<(Array2<f64>, Array2<f64>, Array2<f64>)>, SurvivalPredictError> {
    match model.saved_baseline_time_wiggle()? {
        None => Ok(None),
        Some(runtime) => {
            runtime.validate_global_monotonicity()?;
            let SavedBaselineTimeWiggleRuntime {
                knots,
                degree,
                beta,
                ..
            } = runtime;
            let knots = Array1::from_vec(knots);
            let entry =
                monotone_wiggle_basis_with_derivative_order(eta_entry.view(), &knots, degree, 0)?;
            let exit =
                monotone_wiggle_basis_with_derivative_order(eta_exit.view(), &knots, degree, 0)?;
            let betaw = beta;
            if entry.ncols() != betaw.len() || exit.ncols() != betaw.len() {
                return Err(SurvivalPredictError::IncompatibleSchema {
                    reason: format!(
                        "saved baseline-timewiggle dimension mismatch: coefficients have {} entries but basis has entry={} exit={}",
                        betaw.len(),
                        entry.ncols(),
                        exit.ncols()
                    ),
                });
            }
            let derivative = build_survival_timewiggle_derivative_design(
                eta_exit,
                derivative_exit,
                &knots,
                degree,
            )
            .map_err(|e| {
                e.replace(
                    "build baseline-timewiggle",
                    "evaluate saved baseline-timewiggle",
                )
            })?;
            if derivative.ncols() != betaw.len() {
                return Err(SurvivalPredictError::IncompatibleSchema {
                    reason: format!(
                        "saved baseline-timewiggle derivative dimension mismatch: coefficients have {} entries but derivative basis has {} columns",
                        betaw.len(),
                        derivative.ncols()
                    ),
                });
            }
            Ok(Some((entry, exit, derivative)))
        }
    }
}

/// Typed hint appended to a survival time-coefficient / design mismatch when the
/// saved model looks like a pre-#2301 linear Weibull fit. The built-in Weibull
/// linear time basis dropped its redundant constant column (2 → 1 columns), so a
/// model saved before that change carries exactly one extra time coefficient
/// against the rebuilt 1-column basis. Naming it keeps the load path from
/// silently misindexing the stale constant coefficient as the shape.
fn stale_weibull_time_basis_hint(basisname: &str, extra_time_coefficient: bool) -> &'static str {
    if basisname == "linear" && extra_time_coefficient {
        " (this looks like a model saved before the #2301 Weibull time-basis \
         change, which removed the redundant constant column; refit the model)"
    } else {
        ""
    }
}

#[cfg(test)]
mod tests;

/// Multiplier applied to the Weibull baseline scale when no time-basis knots are
/// available, so the default surface grid reaches into the right tail of the
/// fitted distribution rather than stopping at the characteristic time.
const SURVIVAL_DEFAULT_GRID_SCALE_MARGIN: f64 = 5.0;

/// Training-time upper bound for the default survival surface grid, read from
/// the saved model rather than the prediction frame.
///
/// The default surface grid must be a property of the FITTED model, not of the
/// `exit` placeholder a caller happens to put in the prediction frame. A small
/// placeholder `exit` previously shrank the grid to `[entry, exit]` and silently
/// truncated the surface (#896); a large one stretched the fixed grid past the
/// fitted range and coarsened every in-range cell (#1717).
///
/// Returns `None` when the model carries neither a time-basis knot vector nor a
/// usable training range / baseline scale (the caller then falls back to the
/// prediction-frame range alone, preserving the prior behavior).
pub fn survival_training_time_upper_bound(payload: &FittedModelPayload) -> Option<f64> {
    if let Some(knots) = payload.survival_time_knots.as_ref() {
        let max_log_knot = knots
            .iter()
            .copied()
            .filter(|value| value.is_finite())
            .fold(f64::NEG_INFINITY, f64::max);
        if max_log_knot.is_finite() {
            let hi = max_log_knot.exp();
            if hi.is_finite() && hi > 0.0 {
                return Some(hi);
            }
        }
    }

    // No time-basis knots (the linear Weibull baseline). Two candidate anchors:
    //
    //   * the model's recorded TRAINING time support — the upper end of the
    //     survival exit column's training range — which is the true observed
    //     upper bound of the fitted distribution; and
    //   * a margin over the parametric Weibull `survival_baseline_scale`, to
    //     reach into the right tail.
    //
    // Take the LARGER so the surface grid always covers the observed time range.
    // The scale field alone is unreliable here: on the covariate-driven Weibull
    // parameterization the baseline scale is absorbed into the linear predictor
    // and `survival_baseline_scale` is left as a degenerate floor sentinel
    // (≈ SURVIVAL_TIME_FLOOR ≈ 1e-9). Anchoring on it alone collapsed the grid
    // to ~0 and truncated every `survival_at` query past the prediction frame's
    // `exit` placeholder, even for times well inside the fitted range (#896).
    let mut upper = f64::NEG_INFINITY;
    if let Some(training_hi) = survival_training_exit_upper_bound(payload) {
        upper = upper.max(training_hi);
    }
    if let Some(scale) = payload.survival_baseline_scale
        && scale.is_finite()
        && scale > 0.0
    {
        upper = upper.max(scale * SURVIVAL_DEFAULT_GRID_SCALE_MARGIN);
    }
    (upper.is_finite() && upper > 0.0).then_some(upper)
}

/// Upper end of the survival exit column's recorded training range.
///
/// Used to anchor the default survival-surface grid to the fitted model's
/// observed time support when the parametric baseline carries no usable time
/// signal (the linear Weibull basis: no knots, and a degenerate
/// `survival_baseline_scale` sentinel — #896). Returns `None` when the model
/// carries no training-range metadata or the exit column cannot be located.
fn survival_training_exit_upper_bound(payload: &FittedModelPayload) -> Option<f64> {
    let exit_name = payload.survival_exit.as_deref()?;
    let headers = payload.training_headers.as_ref()?;
    let ranges = payload.training_feature_ranges.as_ref()?;
    let idx = headers.iter().position(|h| h == exit_name)?;
    let (_, hi) = *ranges.get(idx)?;
    (hi.is_finite() && hi > 0.0).then_some(hi)
}

/// The default survival-surface time grid: 64 uniform points spanning the
/// prediction frame's `[min entry, max exit]`, with the upper edge anchored to
/// the fitted model's training time support when one is supplied.
///
/// This is the SINGLE owner of the default-grid policy for every frontend
/// (#2470); it used to live only in the Python bindings, so `gam predict` and
/// `model.predict()` produced different survival surfaces by default.
///
/// The `entry_name == None` case is the right-censored shorthand
/// `Surv(time, event)`: every subject enters at time zero, so the grid lower
/// bound is zero and there is no entry column to read per row. The anchor CAPS
/// (and floors) the frame's `hi` — the frame's `exit` placeholder is a
/// semantically meaningless response value that `survival_at` ignores, so it
/// must neither truncate the surface below the fitted range (#896) nor stretch
/// the fixed 64-point grid past it (#1717); query times legitimately beyond
/// the support are handled by `survival_at`'s extrapolation (#1595).
pub fn default_survival_time_grid(
    formula: &str,
    dataset: &EncodedDataset,
    training_time_upper: Option<f64>,
) -> Result<Option<Vec<f64>>, String> {
    let parsed = gam_terms::inference::formula_dsl::parse_formula(formula)
        .map_err(|err| format!("failed to parse survival formula: {err}"))?;
    let Some((entry_name, exit_name, _event_name)) =
        gam_terms::inference::formula_dsl::parse_surv_response(&parsed.response)
            .map_err(|err| format!("failed to parse Surv(...) response: {err}"))?
    else {
        return Ok(None);
    };

    let header_to_index: HashMap<&str, usize> = dataset
        .headers
        .iter()
        .enumerate()
        .map(|(index, name)| (name.as_str(), index))
        .collect();
    let entry_idx = match entry_name.as_deref() {
        Some(name) => match header_to_index.get(name).copied() {
            Some(idx) => Some(idx),
            None => {
                return Err(format!(
                    "survival prediction data is missing required time column(s): {name}"
                ));
            }
        },
        None => None,
    };
    let exit_idx = match header_to_index.get(exit_name.as_str()).copied() {
        Some(idx) => idx,
        None => {
            return Err(format!(
                "survival prediction data is missing required time column(s): {exit_name}"
            ));
        }
    };

    if let Some(index) = entry_idx
        && matches!(
            dataset.schema.columns[index].kind,
            gam_data::ColumnKindTag::Categorical
        )
    {
        return Err(format!(
            "survival entry column '{}' is categorical, expected numeric times",
            entry_name.as_deref().unwrap_or_default()
        ));
    }
    if matches!(
        dataset.schema.columns[exit_idx].kind,
        gam_data::ColumnKindTag::Categorical
    ) {
        return Err(format!(
            "survival exit column '{exit_name}' is categorical, expected numeric times"
        ));
    }
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for row_index in 0..dataset.values.nrows() {
        let entry_value = match entry_idx {
            None => 0.0,
            Some(index) => dataset.values[[row_index, index]],
        };
        let exit_value = dataset.values[[row_index, exit_idx]];
        if !entry_value.is_finite() || !exit_value.is_finite() {
            return Err("survival time columns must contain only finite values".to_string());
        }
        lo = lo.min(entry_value);
        hi = hi.max(exit_value);
    }
    if dataset.values.nrows() == 0 {
        return Ok(None);
    }
    if let Some(training_hi) = training_time_upper
        && training_hi.is_finite()
    {
        hi = training_hi;
    }
    if hi <= lo {
        return Err(format!(
            "survival exit times must extend beyond entry times; got min entry {lo:?} and max exit {hi:?}"
        ));
    }
    // 64 uniform points with BOTH endpoints exact. The last point is `hi`
    // itself, not the accumulation `lo + 63·step`, which lands off the frame's
    // upper edge by the step's own rounding; the padding that used to hide that
    // pushed the grid PAST `hi`, which is the stretch #1717 rules out and which
    // this function's own contract ("spanning the prediction frame's
    // `[min entry, max exit]`") forbids. Every interior point is
    // `lo + (hi − lo)·t` with `t < 1`, so it lies strictly inside the frame and
    // the sequence is monotone.
    const GRID_POINTS: usize = 64;
    let last = GRID_POINTS - 1;
    Ok(Some(
        (0..GRID_POINTS)
            .map(|index| {
                if index == last {
                    hi
                } else {
                    lo + (hi - lo) * (index as f64 / last as f64)
                }
            })
            .collect(),
    ))
}
