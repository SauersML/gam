pub mod affine_design;
pub mod alo;
pub mod conformal;
pub mod conformal_routes;
pub mod expectile_curves;
pub mod generative;
pub mod input;
pub mod interval_policy;
pub mod linalg;
pub mod model_frame;
pub mod partial_effect;
pub mod posterior_bands;
pub mod posterior_predict;
pub mod response_geometry;
pub mod term_diagnostics;
pub mod topology_selection;

pub use affine_design::*;
pub use alo::*;
pub use conformal::*;
pub use expectile_curves::*;
pub use gam_models::inference::predict_io::{
    BernoulliMarginalSlopePredictor, LatentConditioningSpan, PredictInput, PredictResult,
};
pub use gam_problem::dispersion_cov::se_from_covariance;
pub use generative::*;
pub use posterior_bands::*;
pub use posterior_predict::*;

use crate::binomial_location_scale::BinomialLocationScalePredictor;
pub(crate) use crate::dispersion_location_scale::DispersionLocationScalePredictor;
use crate::gaussian_location_scale::GaussianLocationScalePredictor;
pub use gam_inference::interval_reference::IntervalReference;
pub use crate::interval_policy::ScoreDerivative;
use crate::interval_policy::{
    EtaDomain, LinearState, MeanBoundMethod, PassCovariance, PredictPass, PredictionTransform,
    ResponseBounds,
    ResponseInterval, assemble_posterior_mean_bounds, predict_full_uncertainty_generic,
    predict_plugin_response_generic, predict_posterior_mean_generic,
    predict_with_uncertainty_generic, transform_eta_interval,
};
use crate::linalg::{
    PredictionCovarianceBackend, design_row_chunk, rowwise_local_covariances_parallel,
};
pub(crate) use crate::standard::StandardPredictor;
use crate::survival::SurvivalPredictor;
use crate::transformation_normal::TransformationNormalPredictor;
use gam_inference::probability::{
    beta_moment_matched_interval, binomial_proportion_interval, gamma_moment_matched_interval,
    inverse_gaussian_moment_matched_interval, negative_binomial_moment_matched_content,
    negative_binomial_moment_matched_interval, poisson_moment_matched_content,
    poisson_moment_matched_interval, tweedie_moment_matched_content,
    tweedie_moment_matched_interval,
};
use faer::Side;
use gam_linalg::faer_ndarray::FaerCholesky;
use gam_linalg::matrix::{DesignMatrix, SymmetricMatrix};
use gam_linalg::utils::predict_gam_dimension_mismatch_message;
use gam_math::probability::{is_binomial_trial_count, normal_cdf};
use gam_models::family_runtime::{
    FamilyStrategy, ResolvedFamilyStrategy, strategy_for_family, strategy_for_spec,
    strategy_from_fit,
};
use gam_models::inference::model::{
    FittedFamily, FittedModel, PredictModelClass, SavedLinkWiggleRuntime,
    binomial_location_scale_threshold_beta, gaussian_location_scale_mean_beta,
    location_scale_noise_beta,
};
use gam_problem::{BlockRole, EstimationError};
use gam_runtime::resource::prediction_chunk_rows;
use gam_solve::constrained_posterior::{
    ConstrainedMixtureProjectionLaw, ConstrainedPosteriorGeometry, ConstrainedProjectionLaw,
};
use gam_solve::mixture_link::{
    InverseLinkJet, beta_logistic_inverse_link_jetwith_param_partials,
    mixture_inverse_link_jetwith_rho_partials_into, sas_inverse_link_jetwith_param_partials,
};
use gam_solve::model_types::{FitGeometry, FittedLinkState, UnifiedFitResult};
use gam_solve::quadrature::QuadratureContext;
use gam_problem::{InverseLink, LikelihoodSpec, ResponseFamily};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rayon::iter::{IntoParallelIterator, ParallelIterator};

thread_local! {
    static PREDICT_QUADRATURE_CONTEXT: QuadratureContext = QuadratureContext::new();
}

fn apply_family_inverse_link(
    eta: &Array1<f64>,
    family: &LikelihoodSpec,
) -> Result<Array1<f64>, EstimationError> {
    strategy_for_spec(family).inverse_link_array(eta.view())
}

/// Build a `LikelihoodSpec` from a response spec plus an optional fitted
/// inverse-link state as it appears at call sites in this file.
fn spec_from_family_link(
    family: LikelihoodSpec,
    link_kind: Option<&InverseLink>,
) -> LikelihoodSpec {
    // Royston-Parmar's linear predictor is the log cumulative hazard itself;
    // the scalar inverse-link slot is therefore fixed to the identity. Some
    // fitted-model surfaces can carry a stale/default standard link alongside
    // the survival response, but prediction must canonicalize that decorative
    // link away instead of constructing an illegal likelihood cell.
    if matches!(family.response, ResponseFamily::RoystonParmar) {
        return LikelihoodSpec::royston_parmar();
    }

    match link_kind {
        Some(link) => LikelihoodSpec::new(family.response, link.clone()),
        None => family,
    }
}

/// Validate the dense covariance contract needed by posterior integration.
///
/// A covariance with the right row count is not necessarily usable: a
/// rectangular matrix panics in the dense matrix product, and a non-finite or
/// negative diagonal can turn the projected variance into NaN/negative.  The
/// old `.max(0.0)` consumers then converted that invalid variance to zero,
/// silently changing `E[g⁻¹(η)]` back into the plug-in `g⁻¹(E[η])`.
/// Reject those producer/data errors before constructing a backend.  Full PSD
/// factorization is deliberately not repeated here: prediction only consumes
/// the queried marginal quadratic forms, which are validated after projection
/// in [`local_covariances_with_backend`].
fn validate_dense_prediction_covariance(
    covariance: ArrayView2<'_, f64>,
    expected_dim: usize,
    label: &str,
) -> Result<(), String> {
    if covariance.nrows() != expected_dim || covariance.ncols() != expected_dim {
        return Err(format!(
            "{label} covariance is {}x{}; expected {expected_dim}x{expected_dim}",
            covariance.nrows(),
            covariance.ncols()
        ));
    }
    if let Some(((row, column), value)) = covariance
        .indexed_iter()
        .map(|(index, &value)| (index, value))
        .find(|(_, value)| !value.is_finite())
    {
        return Err(format!(
            "{label} covariance[{row},{column}] is non-finite: {value}"
        ));
    }
    if let Some((index, value)) = covariance
        .diag()
        .iter()
        .copied()
        .enumerate()
        .find(|(_, value)| *value < 0.0)
    {
        return Err(format!(
            "{label} covariance diagonal[{index}] is negative: {value}"
        ));
    }
    Ok(())
}

fn validate_posterior_mean_backend(
    backend: &PredictionCovarianceBackend<'_>,
    expected_dim: usize,
    label: &str,
) -> Result<(), EstimationError> {
    match backend {
        PredictionCovarianceBackend::Dense(covariance) => {
            validate_dense_prediction_covariance(covariance.view(), expected_dim, label)
                .map_err(EstimationError::InvalidInput)
        }
        PredictionCovarianceBackend::Factorized { .. }
        | PredictionCovarianceBackend::Mixture { .. }
            if backend.parameter_dim() == expected_dim =>
        {
            Ok(())
        }
        PredictionCovarianceBackend::Factorized { .. }
        | PredictionCovarianceBackend::Mixture { .. } => {
            Err(EstimationError::InvalidInput(format!(
                "{label} covariance/backend dimension mismatch: expected parameter dimension \
                 {expected_dim}, got {}",
                backend.parameter_dim()
            )))
        }
    }
}

fn local_covariances_with_backend<F>(
    backend: &PredictionCovarianceBackend<'_>,
    n_rows: usize,
    local_dim: usize,
    build_chunk: F,
) -> Result<Vec<Vec<Array1<f64>>>, EstimationError>
where
    F: Fn(std::ops::Range<usize>) -> Result<Vec<Array2<f64>>, String> + Sync,
{
    let local = rowwise_local_covariances_parallel(backend, n_rows, local_dim, build_chunk)
        .map_err(EstimationError::InvalidInput)?;
    for first in 0..local_dim {
        for second in 0..local_dim {
            for (row, &value) in local[first][second].iter().enumerate() {
                if !value.is_finite() {
                    return Err(EstimationError::InvalidInput(format!(
                        "projected prediction covariance[{first},{second}] at row {row} is \
                         non-finite: {value}"
                    )));
                }
                if first == second && value < 0.0 {
                    return Err(EstimationError::InvalidInput(format!(
                        "projected prediction variance[{first}] at row {row} is negative: \
                         {value}; the supplied covariance is not positive semidefinite along \
                         this prediction gradient"
                    )));
                }
            }
        }
    }
    Ok(local)
}

/// The saved penalized precision and, when it lives on active coordinates, the
/// coefficient gauge section that lifts it. A saved precision is `H_θ` on the
/// active coordinates of `β = T·θ + a` (`FitGeometry`); prediction rows are on
/// the saved coefficients, whose covariance is `T·Cov(θ)·Tᵀ` (#1561).
fn usable_penalized_hessian<'a>(
    fit: &'a UnifiedFitResult,
    expected_dim: usize,
    label: &str,
) -> Option<(&'a Array2<f64>, Option<ArrayView2<'a, f64>>)> {
    let gauge = fit
        .geometry
        .as_ref()
        .map(|geometry| &geometry.coefficient_gauge)
        .filter(|gauge| !gauge.is_identity());
    let (active_dim, lift) = match gauge {
        Some(gauge) => {
            if let Err(reason) = gauge.validate() {
                log::debug!(
                    "{label}: ignoring penalized Hessian behind an invalid coefficient gauge: {reason}"
                );
                return None;
            }
            if gauge.raw_total() != expected_dim {
                log::debug!(
                    "{label}: ignoring penalized Hessian whose coefficient gauge lifts to {} \
                     coefficients; expected {expected_dim}",
                    gauge.raw_total()
                );
                return None;
            }
            (gauge.reduced_total(), Some(gauge.t_full.view()))
        }
        None => (expected_dim, None),
    };
    let hessian = fit.penalized_hessian()?;
    if hessian.nrows() != active_dim || hessian.ncols() != active_dim {
        log::debug!(
            "{label}: ignoring penalized Hessian with shape {}x{}; expected {}x{}",
            hessian.nrows(),
            hessian.ncols(),
            active_dim,
            active_dim
        );
        return None;
    }
    if !hessian.iter().any(|value| value.abs() > 0.0) {
        log::debug!("{label}: ignoring zero penalized Hessian placeholder");
        return None;
    }
    Some((hessian, lift))
}

/// Refuse an interval for a fit that withheld its covariance
/// (`FitArtifacts::covariance_declined`, gam#2718), with the fit's own reason.
/// The penalized Hessian such a fit still ships would re-derive exactly the
/// covariance it declined: uncorrected, too narrow, and on the wire
/// indistinguishable from a corrected one (gam#2985).
pub(crate) fn refuse_declined_covariance(
    fit: &UnifiedFitResult,
    label: &str,
) -> Result<(), EstimationError> {
    match fit.artifacts.covariance_declined.as_ref() {
        Some(declined) => Err(EstimationError::InvalidInput(format!(
            "{label}: {}",
            declined.explain()
        ))),
        None => Ok(()),
    }
}

fn conditional_prediction_backend<'a>(
    fit: &'a UnifiedFitResult,
    expected_dim: usize,
    label: &str,
) -> Result<Option<PredictionCovarianceBackend<'a>>, EstimationError> {
    fit.require_posterior_mean(label)?;
    // The canonical conditional covariance is whatever the fitter exposes via
    // `beta_covariance` (which is `Cov(β̂ | λ̂)` after any final reparameter
    // alignment the fitter performed). The penalized Hessian is the precision
    // matrix the fitter used to *derive* that covariance, but for the
    // prediction path the dense covariance is the source of truth — using it
    // directly avoids re-factorizing `H` and avoids silent disagreement when
    // the stored covariance and Hessian were produced by different
    // reparameterization stages of the fit.
    //
    // We fall back to factorizing the penalized Hessian only when no stored
    // covariance is available. This keeps the conditional-covariance
    // semantics in `predict_gam_with_uncertainty` consistent with
    // `require_posterior_mean_backend`, which already prefers
    // `fit.beta_covariance()` over any indirect derivation.
    if let Some(covariance) = fit.beta_covariance() {
        match validate_dense_prediction_covariance(covariance.view(), expected_dim, label) {
            Ok(()) => {
                return Ok(Some(PredictionCovarianceBackend::from_dense(
                    covariance.view(),
                )));
            }
            Err(reason) => log::debug!("{label}: ignoring invalid conditional {reason}"),
        }
    }
    if let Some((hessian, gauge_lift)) = usable_penalized_hessian(fit, expected_dim, label) {
        // The penalized Hessian is the *unscaled* precision `H = X'WX + S`,
        // and the conditional covariance the predict path expects is
        // `Vb = coefficient_covariance_scale · H^{-1}` — exactly the scale the
        // stored `beta_covariance()` route above applies. For the scale-free
        // profiled Gaussian this is `σ̂²`; for every family whose working weight
        // already carries `1/φ` (Gamma, Tweedie, Beta, …) it is `1.0`, because
        // `H` already equals the true penalized Hessian. Using the observation
        // dispersion `φ̂` here instead would double-count it for those families
        // and shrink every SE by `√φ̂` (#679). For `φ ≡ 1` families
        // (Binomial / Poisson) this collapses to the original behavior.
        let scale = fit.coefficient_covariance_scale()?;
        let constrained_correction = match fit
            .geometry
            .as_ref()
            .and_then(|geometry| geometry.constrained_posterior.as_ref())
        {
            Some(posterior) => posterior
                .correction()
                .map_err(EstimationError::InvalidInput)?,
            None => None,
        };
        // A usable saved Hessian whose precision backend cannot be built is a
        // fault of the precision the fit shipped, not an absent source: surface
        // why, rather than report that no covariance or Hessian exists.
        return PredictionCovarianceBackend::from_factorized_hessian_scaled_with_correction(
            SymmetricMatrix::Dense(hessian.clone()),
            scale,
            constrained_correction,
        )
        .and_then(|backend| match gauge_lift {
            Some(lift) => backend.with_gauge_lift(lift),
            None => Ok(backend),
        })
        .map(Some)
        .map_err(|err| {
            EstimationError::InvalidInput(format!(
                "{label}: failed to build the saved penalized-Hessian precision: {err}"
            ))
        });
    }
    Ok(None)
}

fn selected_uncertainty_backend<'a>(
    fit: &'a UnifiedFitResult,
    expected_dim: usize,
    requested_mode: InferenceCovarianceMode,
    label: &str,
) -> Result<(PredictionCovarianceBackend<'a>, InferenceCovarianceMode), EstimationError> {
    refuse_declined_covariance(fit, label)?;
    // A declined posterior moment refuses both modes: the conditional and the
    // factorized corrected sources already refused it, and a persisted dense
    // `Vp` is no more the truncated law's covariance than `Vb` is.
    fit.require_posterior_mean(label)?;
    match requested_mode {
        InferenceCovarianceMode::Conditional => {
            conditional_prediction_backend(fit, expected_dim, label)?
                .map(|backend| (backend, InferenceCovarianceMode::Conditional))
                .ok_or_else(|| {
                    EstimationError::InvalidInput(
                "fit result does not contain conditional covariance or a usable penalized Hessian"
                    .to_string(),
            )
                })
        }
        InferenceCovarianceMode::SmoothingCorrected => {
            if let Some(covariance) = fit.beta_covariance_corrected() {
                return Ok((
                    PredictionCovarianceBackend::from_dense(covariance.view()),
                    InferenceCovarianceMode::SmoothingCorrected,
                ));
            }
            // A fit whose inference stayed factorized carries `Vp = Vb + B·Bᵀ`
            // as the correction's factor beside its Hessian (#3283).
            if let Some(backend) = smoothing_corrected_factorized_backend(fit, expected_dim, label)? {
                return Ok((backend, InferenceCovarianceMode::SmoothingCorrected));
            }
            // With no smoothing coordinates the correction J Var(rho) Jᵀ is
            // the unique zero-dimensional zero matrix, so Vp = Vb exactly. A
            // persisted dense Vb was returned above by
            // beta_covariance_corrected(); this branch covers the
            // storage-efficient factorized-Hessian representation. This is an
            // identity, not a fallback to a weaker uncertainty definition.
            if !fit.has_smoothing_coordinate() {
                return conditional_prediction_backend(fit, expected_dim, label)?
                    .map(|backend| (backend, InferenceCovarianceMode::SmoothingCorrected))
                    .ok_or_else(|| {
                        EstimationError::InvalidInput(
                            concat!(
                                "fit result contains neither the covariance nor penalized Hessian ",
                                "required for coefficient uncertainty",
                            )
                            .to_string(),
                        )
                    });
            }
            Err(EstimationError::InvalidInput(
                match fit.smoothing_correction_absence() {
                    Some(absence) => format!(
                        "fit result does not contain smoothing-corrected covariance: {absence}"
                    ),
                    None => "fit result does not contain smoothing-corrected covariance".to_string(),
                },
            ))
        }
    }
}

/// The smoothing-corrected law `Vp = Vb + B·Bᵀ` of a fit whose inference
/// stayed factorized (#3283), applied through the saved penalized Hessian's
/// factor with the correction's factor `B` beside it. `None` when the fit
/// carries no factorized correction. A constrained fit's corrected law is the
/// θ-mixture of its truncated node laws (gam#3229), which this serves through
/// one factored node precision per node (`smoothing_mixture_backend`); `B`
/// is never read as an ambient inflation to truncate, the second convention
/// gam#3229 removed.
pub fn smoothing_corrected_factorized_backend<'a>(
    fit: &'a UnifiedFitResult,
    expected_dim: usize,
    label: &str,
) -> Result<Option<PredictionCovarianceBackend<'a>>, EstimationError> {
    let Some(factorized) = fit.smoothing_correction_factorized() else {
        return Ok(None);
    };
    fit.require_posterior_mean(label)?;
    let (hessian, gauge_lift) =
        usable_penalized_hessian(fit, expected_dim, label).ok_or_else(|| {
            EstimationError::InvalidInput(format!(
                "{label}: the fit carries a factorized smoothing correction but no usable \
                 penalized Hessian to apply it with"
            ))
        })?;
    if let Some(posterior) = fit
        .geometry
        .as_ref()
        .and_then(|geometry| geometry.constrained_posterior.as_ref())
        .filter(|posterior| posterior.decline().is_none())
    {
        let mixture = posterior.smoothing_mixture().ok_or_else(|| {
            EstimationError::InvalidInput(format!(
                "{label}: a constrained fit's smoothing-corrected law is the theta-mixture of its \
                 truncated node laws (gam#3229), and this fit carries none"
            ))
        })?;
        return smoothing_mixture_backend(mixture, hessian, posterior, gauge_lift)
            .map(Some)
            .map_err(|reason| {
                EstimationError::InvalidInput(format!(
                    "{label}: the constrained smoothing-corrected mixture could not be served: \
                     {reason}"
                ))
            });
    }
    let gauge = fit.geometry.as_ref().map(|geometry| &geometry.coefficient_gauge);
    let active_factor = match gauge {
        Some(gauge) => reduced_factor(gauge, &factorized.factor)?,
        None => factorized.factor.clone(),
    };
    let scale = fit.coefficient_covariance_scale()?;
    let backend = PredictionCovarianceBackend::from_factorized_hessian_scaled(
        SymmetricMatrix::Dense(hessian.clone()),
        scale,
    )
    .and_then(|backend| backend.with_smoothing_correction(active_factor))
    .and_then(|backend| match gauge_lift {
        Some(lift) => backend.with_gauge_lift(lift),
        None => Ok(backend),
    })
    .map_err(|reason| {
        EstimationError::InvalidInput(format!(
            "{label}: the factorized smoothing-corrected covariance could not be built: {reason}"
        ))
    })?;
    Ok(Some(backend))
}

/// A constrained fit's smoothing-corrected mixture (gam#3229) as a prediction
/// backend that never forms a `p × p` covariance: each node precision
/// `M̂ + Σ_k expm1(δ_k) R_kᵀR_k` is factored once and its truncation read
/// through solves, the construction a factorized fit published its standard
/// errors from, and the mixture applies `Σ_i w_i V_i·rhs + S·(Sᵀ·rhs)` with
/// `S[:, i] = √w_i·(m_i − m̄)`. The cost is one factorization per node and one
/// solve per node per application.
fn smoothing_mixture_backend<'a>(
    mixture: &gam_solve::constrained_posterior::SmoothingMixture,
    hessian: &Array2<f64>,
    posterior: &ConstrainedPosteriorGeometry,
    gauge_lift: Option<ArrayView2<'a, f64>>,
) -> Result<PredictionCovarianceBackend<'a>, String> {
    struct NodeFactor(Box<dyn gam_linalg::matrix::FactorizedSystem>);
    impl gam_solve::constrained_posterior::NodeSolve for NodeFactor {
        fn solve(&self, rhs: &Array2<f64>) -> Result<Array2<f64>, String> {
            gam_linalg::matrix::FactorizedSystem::solvemulti(&*self.0, rhs)
        }
    }
    let dim = hessian.nrows();
    let nodes = mixture.node_truncations(hessian.view(), &posterior.constraints, |index| {
        let precision = mixture.node_precision(hessian.view(), index)?;
        SymmetricMatrix::Dense(precision)
            .factorize(gam_linalg::roundoff::SymmetricAssembly::penalized_gram(
                0, dim,
            ))
            .map(NodeFactor)
    })?;
    let weight = 1.0 / nodes.len() as f64;
    let mut mean = Array1::<f64>::zeros(dim);
    for (_, truncation) in &nodes {
        mean.scaled_add(weight, &truncation.mean);
    }
    let mut spread = Array2::<f64>::zeros((dim, nodes.len()));
    for (column, (_, truncation)) in nodes.iter().enumerate() {
        spread
            .column_mut(column)
            .assign(&((&truncation.mean - &mean) * weight.sqrt()));
    }
    let components = nodes
        .into_iter()
        .map(|(NodeFactor(factor), truncation)| {
            PredictionCovarianceBackend::from_factor(
                factor,
                dim,
                mixture.covariance_scale(),
                truncation.correction,
            )
        })
        .collect::<Result<Vec<_>, String>>()?;
    let backend = PredictionCovarianceBackend::mixture(components, spread)?;
    match gauge_lift {
        Some(lift) => backend.with_gauge_lift(lift),
        None => Ok(backend),
    }
}

/// Carry a square-root factor saved in the raw frame (`B_raw = T·B`, so that
/// `B_raw·B_rawᵀ = T·(B·Bᵀ)·Tᵀ` is the gauge congruence every saved
/// covariance-like matrix receives) back into the active frame:
/// `B = T⁺·B_raw`, `T⁺ = (TᵀT)⁻¹Tᵀ`, exact because `T` has full column rank.
fn reduced_factor(
    gauge: &gam_problem::gauge::Gauge,
    raw: &Array2<f64>,
) -> Result<Array2<f64>, EstimationError> {
    if raw.nrows() != gauge.raw_total() {
        return Err(EstimationError::InvalidInput(format!(
            "raw-frame factor has {} rows but the coefficient gauge lifts {} rows",
            raw.nrows(),
            gauge.raw_total()
        )));
    }
    if gauge.is_identity() {
        return Ok(raw.clone());
    }
    let t = &gauge.t_full;
    let gram = t.t().dot(t);
    let factor = gram.cholesky(Side::Lower).map_err(|error| {
        EstimationError::InvalidInput(format!(
            "coefficient gauge Gram matrix is not positive definite: {error:?}"
        ))
    })?;
    let projected = t.t().dot(raw);
    let mut reduced = Array2::<f64>::zeros((gauge.reduced_total(), raw.ncols()));
    for column in 0..raw.ncols() {
        reduced
            .column_mut(column)
            .assign(&factor.solvevec(&projected.column(column).to_owned()));
    }
    Ok(reduced)
}

/// Source of posterior covariance for uncertainty prediction.
///
/// Implemented for `UnifiedFitResult` (which can supply smoothing-corrected
/// covariance, fitted link state, frequentist bias correction, and dispersion
/// for observation intervals) and for a bare `Array2<f64>` covariance (which
/// is used directly without any of those refinements). The `Array2` impl lets
/// callers run [`predict_gamwith_uncertainty`] for standard families without
/// constructing a full fit container, which is essential for unit testing,
/// generic prediction libraries, and applications that only retain the
/// posterior covariance.
pub trait UncertaintyCovarianceSource {
    /// Build a [`PredictionCovarianceBackend`] satisfying the requested
    /// covariance mode (or an error if the source cannot honor it). The
    /// returned source records the exact covariance definition actually used.
    fn select_uncertainty_backend(
        &self,
        expected_dim: usize,
        mode: InferenceCovarianceMode,
        label: &str,
    ) -> Result<(PredictionCovarianceBackend<'_>, InferenceCovarianceMode), EstimationError>;
    /// Optional fitted adaptive-link state (SAS / BetaLogistic / Mixture /
    /// latent cloglog). Raw covariance sources return `Ok(None)` and are
    /// handled with the family's own `InverseLink`. A fitted source whose
    /// recorded link state is inconsistent with `family` (an adaptive link
    /// with no fitted state, or an unsupported binomial link) returns the
    /// typed error rather than silently predicting with the family's
    /// embedded link, matching `strategy_from_fit` on the posterior-mean path.
    fn resolved_fitted_link_state(
        &self,
        family: &LikelihoodSpec,
    ) -> Result<Option<FittedLinkState>, EstimationError>;
    /// Gaussian residual standard deviation used to widen observation
    /// intervals for `ResponseFamily::Gaussian`. Raw covariance carries no
    /// residual scale and returns `None`; its Gaussian observation band is
    /// omitted rather than mislabeled as a mean interval.
    fn observation_standard_deviation(&self) -> Option<f64> {
        None
    }
    /// Fitted dispersion/precision hint used to widen observation intervals for
    /// dispersion-bearing families (Tweedie, Gamma, Beta). Raw covariance alone
    /// has no observation-scale metadata and reports `None`.
    fn observation_phi(&self) -> Option<f64> {
        None
    }
    /// Estimated Negative-Binomial overdispersion `theta` used to widen
    /// observation intervals (`Var = mu + mu^2/theta`, issue #802). Read from the
    /// fitted `likelihood_scale` (`EstimatedNegBinTheta`) so the interval tracks
    /// the data's overdispersion rather than the family-enum seed. Raw-covariance
    /// sources return `None`; estimated-NB observation intervals are omitted
    /// unless a fitted theta is available through this path.
    fn observation_theta(&self) -> Option<f64> {
        None
    }
    /// Full fitted result when this source owns a persisted constrained
    /// posterior. Raw covariance carriers cannot answer this because moments
    /// alone do not identify a truncated law.
    fn constrained_fit_result(&self) -> Option<&UnifiedFitResult> {
        None
    }
    /// Reference law of the interval pivot (see [`IntervalReference`]). A raw
    /// covariance is taken as given — it carries no estimated scale and no
    /// residual degrees of freedom — so its pivot is standard normal.
    fn interval_reference(&self) -> Result<IntervalReference, EstimationError> {
        Ok(IntervalReference::Normal)
    }
    /// Whether a binomial fit read its prior weights as trial counts
    /// (`FitArtifacts::binomial_trial_counts`), so a new row's weight is its trial count `m*` and its observation law is
    /// `Binomial(m*, p)/m*`. A raw covariance carries no fit and reports `false`:
    /// its binomial rows are Bernoulli.
    fn binomial_weights_are_trial_counts(&self) -> bool {
        false
    }
}

impl UncertaintyCovarianceSource for UnifiedFitResult {
    fn select_uncertainty_backend(
        &self,
        expected_dim: usize,
        mode: InferenceCovarianceMode,
        label: &str,
    ) -> Result<(PredictionCovarianceBackend<'_>, InferenceCovarianceMode), EstimationError> {
        selected_uncertainty_backend(self, expected_dim, mode, label)
    }
    fn resolved_fitted_link_state(
        &self,
        family: &LikelihoodSpec,
    ) -> Result<Option<FittedLinkState>, EstimationError> {
        UnifiedFitResult::fitted_link_state(self, family).map(Some)
    }
    fn observation_standard_deviation(&self) -> Option<f64> {
        Some(self.standard_deviation)
    }
    fn observation_phi(&self) -> Option<f64> {
        self.likelihood_scale.fixed_phi()
    }
    fn observation_theta(&self) -> Option<f64> {
        self.likelihood_scale.negbin_theta()
    }
    fn constrained_fit_result(&self) -> Option<&UnifiedFitResult> {
        self.geometry
            .as_ref()
            .and_then(|geometry| geometry.constrained_posterior.as_ref())
            .map(|_| self)
    }
    fn interval_reference(&self) -> Result<IntervalReference, EstimationError> {
        IntervalReference::of_fit(self)
    }
    fn binomial_weights_are_trial_counts(&self) -> bool {
        self.artifacts.binomial_trial_counts
    }
}

impl UncertaintyCovarianceSource for Array2<f64> {
    fn select_uncertainty_backend(
        &self,
        expected_dim: usize,
        mode: InferenceCovarianceMode,
        label: &str,
    ) -> Result<(PredictionCovarianceBackend<'_>, InferenceCovarianceMode), EstimationError> {
        if self.nrows() != expected_dim || self.ncols() != expected_dim {
            return Err(EstimationError::InvalidInput(format!(
                "{label}: covariance dimension mismatch: expected {expected_dim}x{expected_dim}, got {}x{}",
                self.nrows(),
                self.ncols()
            )));
        }
        match mode {
            InferenceCovarianceMode::Conditional => Ok((
                PredictionCovarianceBackend::from_dense(self.view()),
                InferenceCovarianceMode::Conditional,
            )),
            InferenceCovarianceMode::SmoothingCorrected => {
                Err(EstimationError::InvalidInput(format!(
                    "{label}: raw covariance source cannot provide smoothing-corrected covariance"
                )))
            }
        }
    }

    fn resolved_fitted_link_state(
        &self,
        family: &LikelihoodSpec,
    ) -> Result<Option<FittedLinkState>, EstimationError> {
        match &family.link {
            InverseLink::Standard(_)
            | InverseLink::LatentCLogLog(_)
            | InverseLink::Sas(_)
            | InverseLink::BetaLogistic(_)
            | InverseLink::Mixture(_) => Ok(None),
        }
    }
}

/// Symmetric quadratic form `g' · C · g` for an SPD posterior covariance `C`.
///
/// Math-equivalent to the naïve double loop, but exploits symmetry of `C`:
///   `g' C g = Σ_i g_i² C_ii + 2 Σ_{i<j} g_i g_j C_ij`.
/// This halves the multiplications and reads each off-diagonal entry only
/// once, while pulling each row out as a contiguous slice (`Array2` is
/// row-major) so the inner accumulator vectorizes.
#[inline]
fn quadratic_form(cov: &Array2<f64>, grad: &[f64]) -> Result<f64, EstimationError> {
    quadratic_form_indexed(cov, grad.len(), "gradient", |i| grad[i])
}

/// Symmetric quadratic form for the mixture-link `∂μ/∂θ` row, exploiting the
/// same `C = Cᵀ` symmetry as [`quadratic_form`]; see that function for the
/// algebraic identity. Avoids materializing a separate `Vec<f64>` of `.mu`s.
#[inline]
fn quadratic_form_from_jetmu(
    cov: &Array2<f64>,
    partials: &[InverseLinkJet],
) -> Result<f64, EstimationError> {
    quadratic_form_indexed(cov, partials.len(), "mixture gradient", |i| partials[i].mu)
}

/// Shared kernel for the symmetric quadratic form `g' · C · g` for an SPD
/// covariance `C`, where the per-element gradient is read lazily via `g(i)`.
///
/// Exploits symmetry of `C`:
///   `g' C g = Σ_i g_i² C_ii + 2 Σ_{i<j} g_i g_j C_ij`.
/// This halves the multiplications and reads each off-diagonal entry only
/// once, while pulling each row out as a contiguous slice (`Array2` is
/// row-major) so the inner accumulator vectorizes. `label` names the gradient
/// source in the dimension-mismatch error.
#[inline]
fn quadratic_form_indexed(
    cov: &Array2<f64>,
    m: usize,
    label: &str,
    g: impl Fn(usize) -> f64,
) -> Result<f64, EstimationError> {
    if cov.nrows() != m || cov.ncols() != m {
        return Err(EstimationError::InvalidInput(format!(
            "covariance/{label} dimension mismatch: covariance is {}x{}, {label} length is {}",
            cov.nrows(),
            cov.ncols(),
            m
        )));
    }
    let mut diag_acc = 0.0_f64;
    let mut off_acc = 0.0_f64;
    for i in 0..m {
        let row = cov.row(i);
        let row_slice = row.as_slice().expect("Array2 row is contiguous");
        let gi = g(i);
        // Diagonal term g_i² C_ii.
        diag_acc += gi * gi * row_slice[i];
        // Strict upper triangle Σ_{j>i} g_i g_j C_ij; doubled below by symmetry.
        let mut row_off = 0.0_f64;
        for j in (i + 1)..m {
            row_off += g(j) * row_slice[j];
        }
        off_acc += gi * row_off;
    }
    Ok((diag_acc + 2.0 * off_acc).max(0.0))
}

fn linear_predictorvariance_from_backend(
    x: &DesignMatrix,
    backend: &PredictionCovarianceBackend<'_>,
) -> Result<Array1<f64>, EstimationError> {
    let local = local_covariances_with_backend(backend, x.nrows(), 1, |rows| {
        let chunk = design_row_chunk(x, rows)?;
        Ok(vec![chunk])
    })?;
    Ok(local[0][0].mapv(|v| v.max(0.0)))
}

/// Saturation bound on the standardized survival argument `q0 = -η_t / σ`. When
/// `σ` underflows toward its floor, the ratio can blow up to a non-finite value
/// that poisons the downstream inverse-link jet; clamping to a large finite
/// magnitude keeps the result in the saturated tail (CDF → 0 or 1) while staying
/// numerically well-defined.
const SURVIVAL_STANDARDIZED_ARG_CLAMP: f64 = 1e6;

fn require_posterior_mean_backend<'a>(
    fit: &'a UnifiedFitResult,
    fallback: Option<&'a Array2<f64>>,
    expected_dim: usize,
    label: &str,
) -> Result<PredictionCovarianceBackend<'a>, EstimationError> {
    fit.require_posterior_mean(label)?;
    let mut rejected: Vec<String> = Vec::new();
    for (source, covariance) in [
        ("fit result", fit.beta_covariance()),
        ("predictor state", fallback),
    ] {
        let Some(covariance) = covariance else {
            continue;
        };
        match validate_dense_prediction_covariance(covariance.view(), expected_dim, source) {
            Ok(()) => return Ok(PredictionCovarianceBackend::from_dense(covariance.view())),
            Err(reason) => rejected.push(reason),
        }
    }
    if let Some(backend) = conditional_prediction_backend(fit, expected_dim, label)? {
        return Ok(backend);
    }
    // The posterior mean E[g⁻¹(η)] is the estimand of this pass; without a
    // usable coefficient covariance the integral cannot be formed, and quietly
    // reporting the plug-in g⁻¹(η̂) instead would silently change the estimand.
    // Missing, malformed, or dimension-mismatched covariance is therefore a
    // typed error carrying every rejected source, never a degraded prediction.
    let detail = if rejected.is_empty() {
        String::new()
    } else {
        format!(" (rejected: {})", rejected.join("; "))
    };
    Err(EstimationError::InvalidInput(format!(
        "{label} requires a coefficient covariance or penalized Hessian of dimension \
         {expected_dim}x{expected_dim} to integrate the posterior mean{detail}"
    )))
}

fn project_two_block_linear_predictor_covariance(
    design_first: &DesignMatrix,
    design_second: &DesignMatrix,
    backend: &PredictionCovarianceBackend<'_>,
    p_first: usize,
    p_second: usize,
    label: &str,
) -> Result<(Array1<f64>, Array1<f64>, Array1<f64>), EstimationError> {
    let p_total = p_first + p_second;
    if backend.nrows() != p_total {
        return Err(EstimationError::InvalidInput(format!(
            "{label} covariance dimension mismatch: expected parameter dimension {}, got {}",
            p_total,
            backend.nrows()
        )));
    }
    if design_first.ncols() != p_first || design_second.ncols() != p_second {
        return Err(EstimationError::InvalidInput(format!(
            "{label} design dimension mismatch: threshold/location design has {} columns (expected {}), scale design has {} columns (expected {})",
            design_first.ncols(),
            p_first,
            design_second.ncols(),
            p_second
        )));
    }
    let local = local_covariances_with_backend(backend, design_first.nrows(), 2, |rows| {
        let x_first = design_row_chunk(design_first, rows.clone())?;
        let x_second = design_row_chunk(design_second, rows.clone())?;
        let rows_in_chunk = rows.end - rows.start;
        let mut first = Array2::<f64>::zeros((rows_in_chunk, p_total));
        let mut second = Array2::<f64>::zeros((rows_in_chunk, p_total));
        first
            .slice_mut(ndarray::s![.., 0..p_first])
            .assign(&x_first);
        second
            .slice_mut(ndarray::s![.., p_first..p_total])
            .assign(&x_second);
        Ok(vec![first, second])
    })?;
    Ok((
        local[0][0].mapv(|v| v.max(0.0)),
        local[1][1].mapv(|v| v.max(0.0)),
        local[0][1].clone(),
    ))
}

fn linear_predictor_se_from_backend<F>(
    backend: &PredictionCovarianceBackend<'_>,
    n_rows: usize,
    build_chunk: F,
) -> Result<Array1<f64>, EstimationError>
where
    F: Fn(std::ops::Range<usize>) -> Result<Vec<Array2<f64>>, String> + Sync,
{
    let local = local_covariances_with_backend(backend, n_rows, 1, build_chunk)?;
    Ok(local[0][0].mapv(|v| v.max(0.0).sqrt()))
}

#[derive(Clone, Copy)]
struct LinkWiggleGradientLayout {
    p_main: usize,
    p_total: usize,
    wiggle_col_start: usize,
}

/// Rows of `∂η/∂β` for a fitted link-wiggle predictor, in the joint
/// `[Mean, LinkWiggle]` coefficient frame.
///
/// The fitted predictor is `η = X·β_m + offset + B(u)·β_w`, and the warp index
/// is `u = X·β_m + offset + X·s` (#2141) — so `u` itself moves with `β_m` and
/// the chain rule gives
///
/// ```text
/// ∂η/∂β_m = diag(1 + B'(u)·β_w) · X = diag(dq/dq0) · X
/// ∂η/∂β_w = B(u)
/// ```
///
/// The joint VALUE operator `[X, B(u)]` reproduces `η̂` exactly at the fitted
/// coefficients but is NOT this derivative: its Mean block is missing the warp
/// slope `dq/dq0`. Pairing the value operator with a coefficient covariance
/// therefore mis-states `Var(η)` by exactly that factor, so the standard-error
/// path and the public affine export must share ONE gradient authority — this
/// function. `runtime.design` and `runtime.derivative_q0` are both evaluated at
/// the frozen index, so the value block returned here is bit-identical to the
/// `B(u)` the value operator carries.
fn link_wiggle_eta_gradient_rows(
    design_rows: &Array2<f64>,
    warp_index_rows: &Array1<f64>,
    runtime: &SavedLinkWiggleRuntime,
    layout: LinkWiggleGradientLayout,
) -> Result<Array2<f64>, String> {
    let p_w = runtime.beta.len();
    let rows_in_chunk = warp_index_rows.len();
    if design_rows.nrows() != rows_in_chunk {
        return Err(format!(
            "link-wiggle eta gradient: mean design has {} rows but the warp index has {rows_in_chunk}",
            design_rows.nrows()
        ));
    }
    if design_rows.ncols() != layout.p_main {
        return Err(format!(
            "link-wiggle eta gradient: mean design has {} columns but the Mean block has {}",
            design_rows.ncols(),
            layout.p_main
        ));
    }
    if layout.wiggle_col_start + p_w != layout.p_total {
        return Err(format!(
            "link-wiggle eta gradient: wiggle block [{}, {}) does not fill the {}-wide joint frame",
            layout.wiggle_col_start,
            layout.wiggle_col_start + p_w,
            layout.p_total
        ));
    }
    let wiggle_design = runtime.design(warp_index_rows)?;
    let dq_dq0 = runtime.derivative_q0(warp_index_rows)?;
    let mut grad = Array2::<f64>::zeros((rows_in_chunk, layout.p_total));
    for i in 0..rows_in_chunk {
        let dqi = dq_dq0[i];
        for j in 0..layout.p_main {
            grad[[i, j]] = dqi * design_rows[[i, j]];
        }
    }
    grad.slice_mut(ndarray::s![
        ..,
        layout.wiggle_col_start..layout.wiggle_col_start + p_w
    ])
    .assign(&wiggle_design);
    Ok(grad)
}

fn link_wiggle_eta_se_from_backend(
    backend: &PredictionCovarianceBackend<'_>,
    n_rows: usize,
    design: &DesignMatrix,
    q0_base: &Array1<f64>,
    runtime: &SavedLinkWiggleRuntime,
    layout: LinkWiggleGradientLayout,
    dimension_label: &str,
) -> Result<Array1<f64>, EstimationError> {
    if backend.nrows() != layout.p_total {
        return Err(EstimationError::InvalidInput(format!(
            "{dimension_label}: expected parameter dimension {}, got {}",
            layout.p_total,
            backend.nrows()
        )));
    }
    linear_predictor_se_from_backend(backend, n_rows, |rows| {
        let q0_chunk = q0_base.slice(ndarray::s![rows.clone()]).to_owned();
        let x_main = design_row_chunk(design, rows)?;
        Ok(vec![link_wiggle_eta_gradient_rows(
            &x_main, &q0_chunk, runtime, layout,
        )?])
    })
}

fn padded_design_standard_errors_from_backend(
    design: &DesignMatrix,
    backend: &PredictionCovarianceBackend<'_>,
    leading_zeros: usize,
    trailing_zeros: usize,
    label: &str,
) -> Result<Array1<f64>, EstimationError> {
    let p_design = design.ncols();
    let p_total = leading_zeros + p_design + trailing_zeros;
    if backend.nrows() != p_total {
        return Err(EstimationError::InvalidInput(format!(
            "{label} covariance dimension mismatch: expected parameter dimension {p_total}, got {}",
            backend.nrows()
        )));
    }
    linear_predictor_se_from_backend(backend, design.nrows(), |rows| {
        let x = design_row_chunk(design, rows)?;
        let rows_in_chunk = x.nrows();
        let mut grad = Array2::<f64>::zeros((rows_in_chunk, p_total));
        grad.slice_mut(ndarray::s![.., leading_zeros..leading_zeros + p_design])
            .assign(&x);
        Ok(vec![grad])
    })
}

/// Posterior mean of `integrand(η₀, η₁)` under `N(mu, cov)`, integrated over
/// every direction in which `cov` carries variance
/// ([`gam_solve::quadrature::BivariateNormalSupport`]).
fn projected_bivariate_posterior_mean_result<F, R>(
    quadctx: &gam_solve::quadrature::QuadratureContext,
    mu: [f64; 2],
    cov: [[f64; 2]; 2],
    integrand: F,
) -> Result<R, EstimationError>
where
    F: Fn(f64, f64) -> Result<R, EstimationError>,
    R: gam_solve::quadrature::GhqValue,
{
    if !cov.iter().flatten().all(|entry| entry.is_finite()) {
        return Err(EstimationError::InvalidInput(format!(
            "posterior mean requires a finite linear-predictor covariance; got {cov:?}"
        )));
    }
    gam_solve::quadrature::normal_expectation_2d_projected_result(quadctx, mu, cov, integrand)
}

// ═══════════════════════════════════════════════════════════════════════════
//  PredictableModel trait — uniform prediction interface for all model types
// ═══════════════════════════════════════════════════════════════════════════

// Every Gaussian location-scale builder persists this scale alongside its
// sigma floor. Missing state cannot be replayed as an implicit unit scale.
fn gaussian_response_scale_for_prediction(model: &FittedModel) -> Result<f64, String> {
    gam_models::inference::model::gaussian_location_scale_saved_response_scale(model.payload())
        .map_err(|error| error.to_string())
}

pub trait FittedModelPredictExt {
    /// Rebuild the canonical predictor, preserving the reason malformed or
    /// unsupported saved state cannot be replayed.
    fn predictor(&self) -> Result<Box<dyn PredictableModel>, String>;
    fn bernoulli_marginal_slope_predictor(&self)
    -> Result<BernoulliMarginalSlopePredictor, String>;
}

impl FittedModelPredictExt for FittedModel {
    fn predictor(&self) -> Result<Box<dyn PredictableModel>, String> {
        let class = self.predict_model_class();
        let runtime = self
            .saved_prediction_runtime()
            .map_err(|err| format!("{class:?} predictor runtime: {err}"))?;
        let missing_fit = || format!("{class:?} predictor requires a saved fit result");
        let noise_beta = |fit: &UnifiedFitResult| {
            location_scale_noise_beta(fit)
                .ok_or_else(|| {
                    format!("{class:?} predictor requires a noise (scale) coefficient block")
                })
        };
        match class {
            PredictModelClass::GaussianLocationScale => {
                let fit = self.fit_result.as_ref().ok_or_else(missing_fit)?;
                let beta_mu = gaussian_location_scale_mean_beta(fit).ok_or_else(|| {
                    "Gaussian location-scale predictor requires a location coefficient block"
                        .to_string()
                })?;
                let beta_noise = noise_beta(fit)?;
                let response_scale = gaussian_response_scale_for_prediction(self)?;
                let sigma_floor =
                    gam_models::inference::model::gaussian_location_scale_saved_sigma_floor(
                        self.payload(),
                    )
                    .map_err(|err| format!("Gaussian location-scale predictor: {err}"))?;
                Ok(Box::new(GaussianLocationScalePredictor {
                    beta_mu,
                    beta_noise,
                    sigma_floor,
                    response_scale,
                    covariance: fit.beta_covariance().cloned(),
                    link_wiggle: runtime.link_wiggle,
                }) as Box<dyn PredictableModel>)
            }
            PredictModelClass::Standard => {
                let family = self.family_state.likelihood();
                let link_kind = runtime.inverse_link.clone();
                let fit = self.fit_result.as_ref().ok_or_else(missing_fit)?;
                let beta = if runtime.link_wiggle.is_some() {
                    fit.block_by_role(BlockRole::Mean)
                        .ok_or_else(|| {
                            "standard link-wiggle predictor requires a Mean coefficient block"
                                .to_string()
                        })?
                        .beta
                        .clone()
                } else {
                    StandardPredictor::from_unified(
                        fit,
                        family.clone(),
                        link_kind.clone(),
                        None,
                    )
                    .map_err(|reason| format!("standard predictor: {reason}"))?
                    .beta
                };
                let covariance = fit.beta_covariance().cloned();
                Ok(Box::new(StandardPredictor {
                    beta,
                    family,
                    link_kind,
                    covariance,
                    link_wiggle: runtime.link_wiggle,
                }))
            }
            PredictModelClass::Survival => {
                if matches!(
                    self.family_state,
                    FittedFamily::Survival {
                        survival_likelihood: Some(ref survival_likelihood),
                        ..
                    } if survival_likelihood == "marginal-slope"
                ) {
                    return Err(
                        "survival marginal-slope models have no generic predictor".to_string()
                    );
                }
                // `resolved_inverse_link` is `None` for every survival family, so
                // the fitted survival link lives only in the saved `link` (the
                // same source `resolve_survival_inverse_link_from_saved` reads).
                // `SurvivalPredictor` evaluates the bare link and cannot replay a
                // fitted link wiggle, so a wiggled survival fit has no generic
                // predictor rather than one on the wrong link.
                if runtime.link_wiggle.is_some() {
                    return Err("survival predictor cannot replay a fitted link wiggle".to_string());
                }
                let unified = self
                    .unified()
                    .ok_or_else(|| "survival predictor requires a unified fit".to_string())?;
                let inverse_link = self.payload().link.clone().ok_or_else(|| {
                    "survival predictor requires the saved fitted link".to_string()
                })?;
                SurvivalPredictor::from_unified(unified, inverse_link)
                    .map(|p| Box::new(p) as Box<dyn PredictableModel>)
                    .map_err(|err| format!("survival predictor: {err}"))
            }
            PredictModelClass::BinomialLocationScale => {
                let inverse_link = runtime.inverse_link.clone().ok_or_else(|| {
                    "binomial location-scale predictor requires a resolved inverse link".to_string()
                })?;
                let fit = self.fit_result.as_ref().ok_or_else(missing_fit)?;
                let beta_threshold =
                    binomial_location_scale_threshold_beta(fit).ok_or_else(|| {
                        "binomial location-scale predictor requires a threshold coefficient block"
                            .to_string()
                    })?;
                let beta_noise = noise_beta(fit)?;
                Ok(Box::new(BinomialLocationScalePredictor {
                    beta_threshold,
                    beta_noise,
                    covariance: fit.beta_covariance().cloned(),
                    inverse_link,
                    link_wiggle: runtime.link_wiggle,
                }) as Box<dyn PredictableModel>)
            }
            PredictModelClass::DispersionLocationScale => {
                let fit = self.fit_result.as_ref().ok_or_else(missing_fit)?;
                let beta_mu = gaussian_location_scale_mean_beta(fit).ok_or_else(|| {
                    "dispersion location-scale predictor requires a location coefficient block"
                        .to_string()
                })?;
                let beta_noise = noise_beta(fit)?;
                let inverse_link = runtime.inverse_link.clone();
                Ok(Box::new(DispersionLocationScalePredictor {
                    beta_mu,
                    beta_noise,
                    likelihood: self.family_state.likelihood(),
                    inverse_link,
                    covariance: fit.beta_covariance().cloned(),
                }) as Box<dyn PredictableModel>)
            }
            PredictModelClass::BernoulliMarginalSlope => self
                .bernoulli_marginal_slope_predictor()
                .map(|p| Box::new(p) as Box<dyn PredictableModel>),
            PredictModelClass::TransformationNormal => {
                self.fit_result.as_ref().ok_or_else(missing_fit)?;
                Ok(Box::new(TransformationNormalPredictor) as Box<dyn PredictableModel>)
            }
        }
    }

    fn bernoulli_marginal_slope_predictor(
        &self,
    ) -> Result<BernoulliMarginalSlopePredictor, String> {
        if !matches!(
            self.predict_model_class(),
            PredictModelClass::BernoulliMarginalSlope
        ) {
            return Err(format!(
                "bernoulli_marginal_slope_predictor: model is not a bernoulli marginal-slope \
                 model (class {:?})",
                self.predict_model_class()
            ));
        }
        let runtime = self
            .saved_prediction_runtime()
            .map_err(|err| format!("bernoulli marginal-slope predictor runtime: {err}"))?;
        let unified = self.unified().ok_or_else(|| {
            "bernoulli marginal-slope predictor requires a unified fit".to_string()
        })?;
        let payload = self.payload();
        let z_column = payload.z_column.clone().ok_or_else(|| {
            "bernoulli marginal-slope predictor requires a saved z column".to_string()
        })?;
        BernoulliMarginalSlopePredictor::from_unified(
            unified,
            z_column,
            payload.latent_z_normalization.ok_or_else(|| {
                "marginal-slope predictor requires saved latent-z normalization".to_string()
            })?,
            payload.latent_measure.clone().ok_or_else(|| {
                "marginal-slope predictor requires a saved latent measure".to_string()
            })?,
            payload.marginal_baseline.ok_or_else(|| {
                "marginal-slope predictor requires a saved marginal baseline".to_string()
            })?,
            payload.baseline_slope.ok_or_else(|| {
                "marginal-slope predictor requires a saved slope baseline".to_string()
            })?,
            runtime.inverse_link.clone().ok_or_else(|| {
                "marginal-slope predictor requires a resolved inverse link".to_string()
            })?,
            self.family_state
                .frailty()
                .ok_or_else(|| {
                    "marginal-slope predictor requires a saved frailty spec".to_string()
                })?
                .clone(),
            runtime.score_warp,
            runtime.link_deviation,
            runtime.latent_z_rank_int_calibration,
            runtime.latent_z_conditional_calibration,
            // The Bernoulli predictor's primary design IS the marginal design.
            LatentConditioningSpan::PrimaryDesign,
            runtime.residual_repair,
        )
    }

}

fn slice_predict_input(
    input: &PredictInput,
    rows: std::ops::Range<usize>,
) -> Result<PredictInput, EstimationError> {
    Ok(PredictInput {
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
            design_row_chunk(&input.design, rows.clone()).map_err(EstimationError::InvalidInput)?,
        )),
        offset: input.offset.slice(ndarray::s![rows.clone()]).to_owned(),
        design_noise: input
            .design_noise
            .as_ref()
            .map(|design| {
                design_row_chunk(design, rows.clone())
                    .map(|d| DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(d)))
                    .map_err(EstimationError::InvalidInput)
            })
            .transpose()?,
        offset_noise: input
            .offset_noise
            .as_ref()
            .map(|offset| offset.slice(ndarray::s![rows.clone()]).to_owned()),
        auxiliary_scalar: input
            .auxiliary_scalar
            .as_ref()
            .map(|values| values.slice(ndarray::s![rows.clone()]).to_owned()),
        auxiliary_matrix: input
            .auxiliary_matrix
            .as_ref()
            .map(|values| values.slice(ndarray::s![rows, ..]).to_owned()),
    })
}

/// Point prediction with optional standard errors on the linear predictor.
pub struct PredictionWithSE {
    /// Linear predictor η = Xβ + offset.
    pub eta: Array1<f64>,
    /// Response-scale prediction g⁻¹(η).
    pub mean: Array1<f64>,
    /// Standard error of η (if covariance available).
    pub eta_se: Option<Array1<f64>>,
    /// Standard error of the mean (delta-method, if covariance available).
    pub mean_se: Option<Array1<f64>>,
}

/// A per-observation DISPERSION channel (#1125): the generative-units dispersion
/// surface a dispersion location-scale model learned. Implemented only by models
/// that carry such a channel; [`PredictableModel::dispersion_channel`] hands one
/// back so [`PredictableModel::predict_dispersion_scale`] can evaluate it.
pub trait PerRowDispersionChannel {
    /// Per-row dispersion in the generative `NoiseModel`'s own units.
    fn per_row_dispersion(&self, input: &PredictInput) -> Result<Array1<f64>, EstimationError>;
}

/// Trait for models that can produce predictions from new data.
///
/// Implemented by each model class (standard, GAMLSS, survival) to provide
/// a uniform prediction interface. Eliminates the match-dispatch pattern in
/// main.rs for predict, NUTS, and summary commands.
pub trait PredictableModel {
    /// Response-scale plug-in prediction at the fitted parameter value.
    fn predict_plugin_response(
        &self,
        input: &PredictInput,
    ) -> Result<PredictResult, EstimationError>;

    /// Prediction with uncertainty quantification (SE on eta and mean scales).
    fn predict_with_uncertainty(
        &self,
        input: &PredictInput,
    ) -> Result<PredictionWithSE, EstimationError>;

    /// Optional model-specific scale/noise parameter on the response side.
    ///
    /// This is distinct from estimator uncertainty. Models that expose a
    /// per-observation distribution scale (for example Gaussian
    /// location-scale `sigma`) override this and return it explicitly instead
    /// of smuggling it through `PredictionWithSE`.
    fn predict_noise_scale(
        &self,
        input: &PredictInput,
    ) -> Result<Option<Array1<f64>>, EstimationError> {
        if input.design.nrows() == 0 {
            return Err(EstimationError::InvalidInput(
                "predict_noise_scale requires at least one observation".to_string(),
            ));
        }
        Ok(None)
    }

    /// Posterior mean of the response-side noise scale, `E[σ | data]`,
    /// integrating the scale block's posterior instead of plugging in its
    /// mode. `None` for models without a per-observation noise scale.
    fn predict_posterior_mean_noise_scale(
        &self,
        input: &PredictInput,
    ) -> Result<Option<Array1<f64>>, EstimationError> {
        if input.design.nrows() == 0 {
            return Err(EstimationError::InvalidInput(
                "predict_posterior_mean_noise_scale requires at least one observation"
                    .to_string(),
            ));
        }
        Ok(None)
    }

    /// Optional per-observation DISPERSION parameter for dispersion
    /// location-scale families (#1125), expressed in the generative
    /// `NoiseModel`'s own units: NB θ, Gamma shape and Beta φ are the per-row
    /// precision `exp(eta_d(x))` directly; Tweedie φ is its reciprocal
    /// (`Var = φ·μ^p`, precision `= 1/φ`). `None` for models without a per-row
    /// dispersion channel — those keep the scalar dispersion the fit estimated.
    /// This is what lets `gam generate` reproduce a fitted non-constant
    /// dispersion surface instead of drawing homoscedastic data at the seed.
    fn predict_dispersion_scale(
        &self,
        input: &PredictInput,
    ) -> Result<Option<Array1<f64>>, EstimationError> {
        if input.design.nrows() == 0 {
            return Err(EstimationError::InvalidInput(
                "predict_dispersion_scale requires at least one observation".to_string(),
            ));
        }
        match self.dispersion_channel() {
            Some(channel) => channel.per_row_dispersion(input).map(Some),
            None => Ok(None),
        }
    }

    /// The per-row dispersion channel this model exposes, if any. Dispersion
    /// location-scale models return `Some(self)` so the provided
    /// [`predict_dispersion_scale`](Self::predict_dispersion_scale) evaluates
    /// the channel; every other model inherits `None` and reports no per-row
    /// dispersion.
    fn dispersion_channel(&self) -> Option<&dyn PerRowDispersionChannel> {
        None
    }

    /// Full prediction with confidence/observation intervals.
    ///
    /// Delegates to `predict_gamwith_uncertainty` for standard models.
    /// Survival and location-scale models will override with domain-specific
    /// interval construction.
    fn predict_full_uncertainty(
        &self,
        input: &PredictInput,
        fit: &UnifiedFitResult,
        options: &PredictUncertaintyOptions,
    ) -> Result<PredictUncertaintyResult, EstimationError>;

    /// Posterior-mean prediction with coefficient uncertainty propagation.
    ///
    /// This is the canonical response-scale prediction path for nonlinear
    /// models and the default semantics exposed by the CLI.
    ///
    /// When `options.confidence_level` is `Some(α)` with α ∈ (0, 1), the result
    /// includes `mean_lower` / `mean_upper` confidence bounds.  Each predictor
    /// computes bounds using the method natural to its parameterisation
    /// (TransformEta for eta-scale SE, response-scale Delta for probability-
    /// scale SE). `options.covariance_mode` selects the covariance source for the
    /// reported SE / bounds / observation band (the point itself always
    /// integrates the conditional posterior; issue #398), and
    /// `options.include_observation_interval` additionally emits the response-
    /// scale observation (prediction) band for families that support it.
    fn predict_posterior_mean(
        &self,
        input: &PredictInput,
        fit: &UnifiedFitResult,
        options: &PosteriorMeanOptions,
    ) -> Result<PredictPosteriorMeanResult, EstimationError>;

}

// Per-family predictor implementations, split by concern (#1145).
// Each submodule is glob re-exported so public paths stay
// `crate::<Item>` unchanged.
pub mod bernoulli_marginal_slope;
pub mod binomial_location_scale;
pub mod dispersion_location_scale;
pub mod gaussian_location_scale;
pub mod standard;
pub mod survival;
pub mod transformation_normal;

/// Compute eta standard errors from a design matrix and covariance/precision backend.
fn eta_standard_errors_from_backend(
    x: &DesignMatrix,
    backend: &PredictionCovarianceBackend<'_>,
) -> Result<Array1<f64>, EstimationError> {
    let vars = linear_predictorvariance_from_backend(x, backend)?;
    Ok(vars.mapv(|v| v.max(0.0).sqrt()))
}

/// Jointly compute `mu = g^{-1}(eta)` and `dmu/deta` across all rows in
/// parallel from a single `inverse_link_jet` evaluation per row. Used by
/// `predict_with_uncertainty` so the delta-method SE downstream can reuse
/// the cached `d1` array instead of re-evaluating the (often nonlinear)
/// inverse-link jet a second time.
fn inverse_link_mean_and_d1(
    strategy: &(dyn FamilyStrategy + Sync),
    eta: ndarray::ArrayView1<'_, f64>,
) -> Result<(Array1<f64>, Array1<f64>), EstimationError> {
    use rayon::iter::{IntoParallelIterator, ParallelIterator};
    let n = eta.len();
    let pairs: Result<Vec<(f64, f64)>, EstimationError> = (0..n)
        .into_par_iter()
        .map(|i| {
            let jet = strategy.inverse_link_jet(eta[i])?;
            Ok((jet.mu, jet.d1))
        })
        .collect();
    let pairs = pairs?;
    let mut mean = Array1::<f64>::zeros(n);
    let mut d1 = Array1::<f64>::zeros(n);
    for (i, (mu, d1_i)) in pairs.into_iter().enumerate() {
        mean[i] = mu;
        d1[i] = d1_i;
    }
    Ok((mean, d1))
}

/// Delta-method standard errors on the mean scale, given a precomputed
/// `dmu/deta` (i.e. `jet.d1`) array. Pair with [`inverse_link_mean_and_d1`]
/// to avoid recomputing the inverse-link jet.
fn delta_method_mean_se_from_d1(dmu_deta: &Array1<f64>, eta_se: &Array1<f64>) -> Array1<f64> {
    let n = dmu_deta.len();
    let mut out = Array1::<f64>::zeros(n);
    for i in 0..n {
        out[i] = (dmu_deta[i] * eta_se[i]).abs();
    }
    out
}

pub struct PredictPosteriorMeanResult {
    pub eta: Array1<f64>,
    pub eta_standard_error: Array1<f64>,
    pub mean: Array1<f64>,
    /// Response-scale posterior standard deviation `√Var[g⁻¹(η)]`, `η ~
    /// N(η̂, SE(η)²)`: the response-scale twin of `eta_standard_error`, taken
    /// from the same Gaussian η integral as the posterior-mean point (never
    /// the delta-method `|dμ/dη̂|·SE(η)`, which collapses to zero wherever the
    /// inverse link saturates while the posterior of μ stays wide). `Some` once
    /// confidence bounds are assembled; `None` for point-only predictions. Surfaced as the
    /// documented response-scale `std_error` column by the FFI/CLI predict
    /// tables (#1536) so the reported SE matches the `mean`/`mean_lower`/
    /// `mean_upper` columns beside it instead of the link-scale `σ_η`.
    pub mean_standard_error: Option<Array1<f64>>,
    /// The point's analytic sensitivity to the model's score column, where
    /// the predictor has one ([`LinearState::score_derivative`]).
    pub score_derivative: Option<ScoreDerivative>,
    /// Response-scale lower confidence bound (set by
    /// `enrich_posterior_mean_bounds`).
    pub mean_lower: Option<Array1<f64>>,
    /// Response-scale upper confidence bound (set by
    /// `enrich_posterior_mean_bounds`).
    pub mean_upper: Option<Array1<f64>>,
    /// Response-scale observation (prediction) interval lower bound. `Some` only
    /// when the caller set [`PosteriorMeanOptions::include_observation_interval`]
    /// *and* the response family exposes a closed-form conditional variance; the
    /// band is `μ ± z·√(Var(μ̂) + Var(Y|μ))` clamped to the response support.
    /// For heteroscedastic location-scale / dispersion predictors `Var(Y|μ)` is
    /// the *per-row* noise from [`PredictionTransform::observation_noise`]; for
    /// single-dispersion families it is the fit-level scalar built via
    /// `family_observation_band`.
    pub observation_lower: Option<Array1<f64>>,
    /// Response-scale observation (prediction) interval upper bound; companion of
    /// [`PredictPosteriorMeanResult::observation_lower`].
    pub observation_upper: Option<Array1<f64>>,
    /// Covariance used to integrate the posterior-mean point. This is
    /// conditional by definition, independent of the interval request.
    pub point_covariance_source: InferenceCovarianceMode,
    /// Exact covariance used for the attached SE and interval. `None` for a
    /// point-only request.
    pub uncertainty_covariance_source: Option<InferenceCovarianceMode>,
    /// What the point is conditional on when its covariance is not one the fit
    /// published; `None` when the point integrates the fit's own covariance.
    pub point_covariance_provenance: Option<PointCovarianceProvenance>,
}

/// Why a posterior-mean point integrates a covariance the fit did not publish.
#[derive(Clone, Debug, PartialEq)]
pub enum PointCovarianceProvenance {
    /// The fit withheld its coefficient covariance (gam#2718, gam#2985), so the
    /// point integrates the penalized Hessian: the posterior conditional on the
    /// fitted latent law, without the generated-regressor correction the fit
    /// declined. That correction only adds variance, so this point lies between
    /// the plug-in mode and the fully corrected posterior mean.
    ConditionalOnFittedLatentLaw {
        declined: gam_solve::model_types::CovarianceDeclined,
    },
}

impl PointCovarianceProvenance {
    /// The provenance of a posterior-mean point integrated from `fit`'s own
    /// posterior.
    pub fn of_fit(fit: &UnifiedFitResult) -> Option<Self> {
        // An expectile fit is identity-link: its posterior-mean point is the
        // mode Xβ̂ and integrates no covariance, so its declined sandwich
        // qualifies only the intervals, which `refuse_declined_covariance`
        // refuses.
        fit.artifacts
            .covariance_declined
            .clone()
            .filter(|declined| {
                !matches!(
                    declined,
                    gam_solve::model_types::CovarianceDeclined::
                        ExpectileSandwichRequiresDenseCovariance { .. }
                )
            })
            .map(|declined| Self::ConditionalOnFittedLatentLaw { declined })
    }

    pub fn explain(&self) -> String {
        match self {
            Self::ConditionalOnFittedLatentLaw { declined } => format!(
                "posterior mean conditional on the fitted latent law; the generated-regressor \
                 correction was declined: {}",
                declined.explain()
            ),
        }
    }
}

/// Options for the posterior-mean prediction path
/// ([`PredictableModel::predict_posterior_mean`]).
///
/// The posterior-mean *point* `E[g⁻¹(η)]` always integrates the **conditional**
/// posterior, so the reported point is invariant to whether — and how — an
/// interval is requested (issue #398). These options shape only the
/// *uncertainty* attached on top of that fixed point:
///
///   * `confidence_level` — `Some(level)` adds the η-scale SE and the
///     response-scale credible bounds; `None` returns point predictions only
///     (and `covariance_mode` / `include_observation_interval` are ignored).
///   * `covariance_mode` — covariance source for the reported SE, credible
///     bounds and observation band (conditional `H⁻¹` vs. smoothing-corrected
///     `H⁻¹ + J·Var(ρ̂)·Jᵀ`), exactly as for [`PredictUncertaintyOptions`]. The
///     posterior-mean point is unaffected.
///   * `include_observation_interval` — emit the response-scale observation
///     (prediction) band `μ ± z·√(Var(μ̂) + Var(Y|μ))` for families that expose
///     a conditional response variance (Binomial `p(1−p)`, Poisson `μ`, …).
///   * `extrapolation_variance` — per-row η-scale variance added to the band's
///     `Var(η)`, exactly as [`PredictUncertaintyOptions::extrapolation_variance`].
///     The posterior-mean point is unaffected.
///   * `observation_prior_weights` — per-row analytic prior weights of the
///     prediction rows, exactly as
///     [`PredictUncertaintyOptions::observation_prior_weights`]: a weighted
///     Gaussian observation band carries `σ̂²/w_i` under every link (#2077,
///     #3957). `None` means unit weights.
#[derive(Clone, Debug)]
pub struct PosteriorMeanOptions {
    pub confidence_level: Option<f64>,
    pub covariance_mode: InferenceCovarianceMode,
    pub include_observation_interval: bool,
    pub extrapolation_variance: Option<Array1<f64>>,
    pub observation_prior_weights: Option<Array1<f64>>,
}

impl PosteriorMeanOptions {
    /// Point predictions only — no SE, credible bounds, or observation interval.
    pub fn point_only() -> Self {
        Self {
            confidence_level: None,
            covariance_mode: InferenceCovarianceMode::SmoothingCorrected,
            include_observation_interval: false,
            extrapolation_variance: None,
            observation_prior_weights: None,
        }
    }
}

/// Compute and attach TransformEta confidence bounds to a posterior-mean result.
///
/// This mirrors the bound construction in [`predict_gamwith_uncertainty`]: the
/// band is the image of `eta ± z * eta_se` under the inverse link, restricted to
/// the link's feasible η set, so it lies in the family support with no clamp.
/// `z` is the central multiplier of `reference`, the fit's
/// [`IntervalReference`].
///
/// Call this after [`PredictableModel::predict_posterior_mean`] whenever a
/// confidence level is available so that `mean_lower` / `mean_upper` are
/// always populated alongside `eta_standard_error`.
pub(crate) fn enrich_posterior_mean_bounds(
    result: &mut PredictPosteriorMeanResult,
    confidence_level: f64,
    reference: IntervalReference,
    family: gam_problem::LikelihoodSpec,
    link_kind: Option<&InverseLink>,
    mean_standard_error: Array1<f64>,
) -> Result<(), EstimationError> {
    let spec = spec_from_family_link(family, link_kind);
    if mean_standard_error.len() != result.eta.len() {
        return Err(EstimationError::InvalidInput(format!(
            "posterior-mean response SE has {} rows but the prediction has {}",
            mean_standard_error.len(),
            result.eta.len()
        )));
    }
    // The response-scale SE is the posterior SD `√Var[g⁻¹(η)]` from the same
    // Gaussian η integral that produces the posterior-mean point, computed by
    // the caller alongside `eta_standard_error`. It is recorded so downstream
    // surfaces (FFI/CLI predict tables) report it as `std_error` rather than
    // the link-scale `σ_η` (#1536). TransformEta bounds remain the image of the
    // η-scale interval and never substitute this SD.
    result.mean_standard_error = Some(mean_standard_error);
    // TransformEta bounds: the image of the η interval under the inverse link.
    // The shared engine owns this construction so it cannot drift from the
    // per-predictor interval paths.
    assemble_posterior_mean_bounds(
        result,
        Some(confidence_level),
        reference,
        MeanBoundMethod::TransformEta {
            domain: EtaDomain::of_spec(&spec)?,
            response_map: &|eta: &Array1<f64>| apply_family_inverse_link(eta, &spec),
        },
    )
}

/// The covariance-definition axis, re-exported from where the correction it
/// names is produced.
///
/// This enum used to be declared here, which put it ABOVE `gam-models` in the
/// crate graph and therefore out of reach of the multinomial driver — the one
/// family that owns its own predict surface. The consequence was not stylistic:
/// the multinomial had no way to say which covariance its bands were built
/// from, so it silently published conditional-only intervals while every other
/// family in the library defaulted to `SmoothingCorrected` (gam#2612). The
/// vocabulary now lives beside `SmoothingCorrectionMethod` in `gam-solve`,
/// which both crates already depend on, and is re-exported here so every
/// existing `gam_predict::InferenceCovarianceMode` path is unchanged.
pub use gam_solve::model_types::InferenceCovarianceMode;

#[derive(Clone)]
pub struct PredictUncertaintyOptions {
    /// Central interval level in (0, 1), e.g. 0.95.
    pub confidence_level: f64,
    /// Covariance mode used for eta/mean intervals.
    pub covariance_mode: InferenceCovarianceMode,
    /// Return observation intervals for supported response families using
    /// Var(y_new | x) = Var(mu_hat) + Var(Y | mu).
    pub includeobservation_interval: bool,
    /// V∞ §5 distance-honest seam: per-row extrapolation variance on the
    /// η scale (already φ̂-scaled), ADDED to Var(η_i): Var_total = Var_Vp +
    /// Var_extrap.
    /// Populated by the predict pipeline for fits carrying measure-jet
    /// terms (frozen nodes/masses/band + fitted per-scale amplitudes) via
    /// `FittedModel::measure_jet_extrapolation_variance`; None elsewhere.
    pub extrapolation_variance: Option<Array1<f64>>,
    /// Opt-in distribution-free conformal calibration of the response-scale
    /// interval. When `Some(level)` with `level ∈ (0, 1)`, the model-based
    /// `mean_lower` / `mean_upper` bounds are REPLACED by a split-conformal /
    /// conformalized-scale-regression interval `μ̂(x) ± q̂·s(x)` whose finite-
    /// sample marginal coverage is `≥ level` regardless of model
    /// misspecification (see [`crate::conformal`]). The multiplier
    /// `q̂` is calibrated at miscoverage `α = 1 − level` from the model's own
    /// approximate-leave-one-out held-out residuals. This is applied by
    /// [`predict_full_uncertainty_conformal`], which is the only path that
    /// reads this field; `None` (the default) leaves the model-based interval
    /// untouched. There is no CLI flag — conformal is a library-API opt-in.
    pub conformal_level: Option<f64>,
    /// Per-row analytic prior weights `w_i` for the WEIGHTED-Gaussian
    /// observation (prediction) interval (#2077). A weighted Gaussian fit has
    /// `Var(y_i) = σ²/w_i`, so the observation band's conditional response
    /// variance is per-row `σ̂²/w_i` rather than the pooled scalar `σ̂²`
    /// broadcast to every row — the analytic sibling of the generative
    /// `sigma_i = σ̂/√(w_i)` scaling (#2025). These are resolved from the
    /// PREDICTION frame's weight column (the same column / unit-weight default
    /// `sample_replicates` uses) and threaded into `family_observation_band`.
    /// `None` (the default) or unit weights leave unweighted fits byte-identical.
    /// On a binomial fit that read its weights as trial counts (a proportion
    /// response, #4228) each weight is the new row's trial count `m*`, and its
    /// observation law is `Binomial(m*, p)/m*`; there a weight must be an integer
    /// `≥ 1`. The Gaussian and trial-count binomial bands are the only consumers;
    /// every other family encodes dispersion through its own precision parameter.
    pub observation_prior_weights: Option<Array1<f64>>,
}

impl Default for PredictUncertaintyOptions {
    fn default() -> Self {
        Self {
            confidence_level: 0.95,
            covariance_mode: InferenceCovarianceMode::SmoothingCorrected,
            includeobservation_interval: true,
            extrapolation_variance: None,
            conformal_level: None,
            observation_prior_weights: None,
        }
    }
}

#[derive(Debug)]
pub struct PredictUncertaintyResult {
    pub eta: Array1<f64>,
    pub mean: Array1<f64>,
    pub eta_standard_error: Array1<f64>,
    pub mean_standard_error: Array1<f64>,
    pub eta_lower: Array1<f64>,
    pub eta_upper: Array1<f64>,
    pub mean_lower: Array1<f64>,
    pub mean_upper: Array1<f64>,
    /// Optional observation interval bounds.
    pub observation_lower: Option<Array1<f64>>,
    pub observation_upper: Option<Array1<f64>>,
    /// Per-row predictive probability of the observation band,
    /// `P(lower ≤ Y_new ≤ upper)` under the predictive law the edges were read
    /// from. A continuous family's band holds exactly its level `p_hi − p_lo`;
    /// a discrete one's edges are atoms, so `F(upper) − F(lower⁻)` exceeds the
    /// level by the edge atoms' surplus, and that content, not the level, is the
    /// coverage a calibrated band attains (#3534). `None` wherever the band has
    /// no family predictive behind it.
    pub observation_content: Option<Array1<f64>>,
    /// Exact covariance definition used for the reported uncertainty.
    pub covariance_source: InferenceCovarianceMode,
}

fn predict_gam_posterior_mean_from_backend(
    x: DesignMatrix,
    beta: ArrayView1<'_, f64>,
    offset: ArrayView1<'_, f64>,
    backend: &PredictionCovarianceBackend<'_>,
    strategy: &(dyn FamilyStrategy + Sync),
    label: &str,
) -> Result<PredictPosteriorMeanResult, EstimationError> {
    if x.ncols() != beta.len() {
        return Err(EstimationError::InvalidInput(format!(
            "{label} dimension mismatch: X has {} columns but beta has length {}",
            x.ncols(),
            beta.len()
        )));
    }
    if x.nrows() != offset.len() {
        return Err(EstimationError::InvalidInput(format!(
            "{label} dimension mismatch: X has {} rows but offset has length {}",
            x.nrows(),
            offset.len()
        )));
    }
    validate_posterior_mean_backend(backend, beta.len(), label)?;

    let mut eta = x.matrixvectormultiply(&beta.to_owned());
    eta += &offset;
    // The centre is η̂ = Xβ̂, the posterior mean of the linear predictor, and
    // the band is its conditional law; no frequentist shift is applied
    // anywhere in prediction (#1602/#398/#1536, #2670).
    let etavar = linear_predictorvariance_from_backend(&x, backend)?;
    let eta_standard_error = etavar.mapv(f64::sqrt);
    let quadctx = gam_solve::quadrature::QuadratureContext::new();
    let means: Result<Vec<f64>, EstimationError> = (0..eta.len())
        .into_par_iter()
        .map(|i| strategy.posterior_mean(&quadctx, eta[i], eta_standard_error[i]))
        .collect();

    Ok(PredictPosteriorMeanResult {
        score_derivative: None,
        eta,
        eta_standard_error,
        mean: Array1::from_vec(means?),
        mean_standard_error: None,
        mean_lower: None,
        mean_upper: None,
        observation_lower: None,
        observation_upper: None,
        point_covariance_source: InferenceCovarianceMode::Conditional,
        uncertainty_covariance_source: None,
        point_covariance_provenance: None,
    })
}

fn constrained_ambient_covariance(
    fit: &UnifiedFitResult,
    geometry: &FitGeometry,
) -> Result<Array2<f64>, EstimationError> {
    fit.require_posterior_mean("constrained prediction uncertainty")?;
    geometry
        .coefficient_gauge
        .validate()
        .map_err(EstimationError::InvalidInput)?;
    let active_dimension = geometry.coefficient_gauge.reduced_total();
    let posterior = geometry.constrained_posterior.as_ref().ok_or_else(|| {
        EstimationError::InvalidInput(
            "constrained ambient covariance requested without a persisted constrained posterior"
                .to_string(),
        )
    })?;
    posterior
        .validate_for_dimension(active_dimension)
        .map_err(EstimationError::InvalidInput)?;
    let scale = fit.coefficient_covariance_scale()?;
    let ambient_backend = PredictionCovarianceBackend::from_factorized_hessian_scaled(
        SymmetricMatrix::Dense(geometry.penalized_hessian.as_array().clone()),
        scale,
    )
    .map_err(EstimationError::InvalidInput)?;
    ambient_backend
        .apply_columns(&Array2::eye(active_dimension))
        .map_err(EstimationError::InvalidInput)
}

/// The inequality-truncated posterior law of a constrained fit under one
/// covariance definition, as the equally weighted components it is a mixture
/// of: each an untruncated ambient covariance in the active coefficient frame
/// and the truncation moments that belong to it.
///
/// The conditional law is one component, the persisted geometry itself. The
/// smoothing-corrected law is the θ-mixture the fit published (gam#3229): one
/// component per node, read off the SAME
/// [`gam_solve::constrained_posterior::SmoothingMixture`] whose covariance
/// the fit reports as its smoothing-corrected covariance, so the interval and
/// the standard error describe one posterior. The node laws are the
/// truncations of their own ambient Gaussians at their own widths, by the
/// construction the fit built them with.
struct ConstrainedLaw<'a> {
    ambient: Array2<f64>,
    geometry: std::borrow::Cow<'a, ConstrainedPosteriorGeometry>,
}

fn constrained_law<'a>(
    fit: &UnifiedFitResult,
    geometry: &'a FitGeometry,
    mode: InferenceCovarianceMode,
) -> Result<Vec<ConstrainedLaw<'a>>, EstimationError> {
    let posterior = geometry.constrained_posterior.as_ref().ok_or_else(|| {
        EstimationError::InvalidInput(
            "constrained law requested without a persisted constrained posterior".to_string(),
        )
    })?;
    match mode {
        InferenceCovarianceMode::Conditional => Ok(vec![ConstrainedLaw {
            ambient: constrained_ambient_covariance(fit, geometry)?,
            geometry: std::borrow::Cow::Borrowed(posterior),
        }]),
        InferenceCovarianceMode::SmoothingCorrected => {
            let mixture = posterior.smoothing_mixture().ok_or_else(|| {
                EstimationError::InvalidInput(match fit.smoothing_correction_absence() {
                    Some(absence) => format!(
                        "fit result does not contain a smoothing-corrected constrained law: \
                         {absence}"
                    ),
                    None => "fit result does not contain a smoothing-corrected constrained law"
                        .to_string(),
                })
            })?;
            let active_dimension = geometry.coefficient_gauge.reduced_total();
            mixture
                .validate_for_dimension(active_dimension)
                .map_err(EstimationError::InvalidInput)?;
            Ok(mixture
                .node_laws(geometry.penalized_hessian.as_array().view(), posterior)
                .map_err(EstimationError::InvalidInput)?
                .into_iter()
                .map(|(ambient, node)| ConstrainedLaw {
                    ambient,
                    geometry: std::borrow::Cow::Owned(node),
                })
                .collect())
        }
    }
}

fn constrained_linear_predictor_intervals(
    fit: &UnifiedFitResult,
    design: &DesignMatrix,
    offset: ArrayView1<'_, f64>,
    level: f64,
    covariance_mode: InferenceCovarianceMode,
) -> Result<(Array1<f64>, Array1<f64>), EstimationError> {
    let geometry = fit.geometry.as_ref().ok_or_else(|| {
        EstimationError::InvalidInput(
            "constrained prediction interval requires saved coefficient geometry".to_string(),
        )
    })?;
    if geometry.constrained_posterior.is_none() {
        return Err(EstimationError::InvalidInput(
            "constrained prediction interval requires a persisted constrained posterior"
                .to_string(),
        ));
    }
    if geometry.coefficient_gauge.raw_total() != design.ncols() {
        return Err(EstimationError::InvalidInput(format!(
            "constrained prediction design has {} columns but the coefficient gauge has {} raw rows",
            design.ncols(),
            geometry.coefficient_gauge.raw_total()
        )));
    }
    if offset.len() != design.nrows() {
        return Err(EstimationError::InvalidInput(format!(
            "constrained prediction offset has {} rows but the design has {}",
            offset.len(),
            design.nrows()
        )));
    }
    let laws = constrained_law(fit, geometry, covariance_mode)?;
    // The projection law — including each component's certified orthant
    // cubature — is a property of the fit, not of the row, so it is prepared
    // once and every row reads it. Peak cubature storage is one node set per
    // component, independent of the prediction batch, chunk size and worker
    // count.
    let components = laws
        .iter()
        .map(|law| ConstrainedProjectionLaw::new(&law.ambient, &law.geometry))
        .collect::<Result<Vec<_>, String>>()
        .map_err(EstimationError::InvalidInput)?;
    let projection_law =
        ConstrainedMixtureProjectionLaw::new(components).map_err(EstimationError::InvalidInput)?;
    let n_rows = design.nrows();
    let mut lower = Array1::<f64>::zeros(n_rows);
    let mut upper = Array1::<f64>::zeros(n_rows);
    let chunk_rows = prediction_chunk_rows(geometry.coefficient_gauge.reduced_total(), 1, n_rows);
    for start in (0..n_rows).step_by(chunk_rows) {
        let end = (start + chunk_rows).min(n_rows);
        let rows = design_row_chunk(design, start..end).map_err(EstimationError::InvalidInput)?;
        // Row r's contrast is `Tᵀx_r`, so the chunk's contrasts are the rows of `X·T`.
        let contrasts = rows.dot(&geometry.coefficient_gauge.t_full);
        let intervals = projection_law
            .equal_tailed_intervals(contrasts.view(), level)
            .map_err(EstimationError::InvalidInput)?;
        let shifts = rows.dot(&geometry.coefficient_gauge.affine_shift);
        for (local_row, (row_lower, row_upper)) in intervals.into_iter().enumerate() {
            let shift = offset[start + local_row] + shifts[local_row];
            lower[start + local_row] = row_lower + shift;
            upper[start + local_row] = row_upper + shift;
        }
    }
    Ok((lower, upper))
}

/// Generic engine prediction for external designs.
/// This API is domain-agnostic: callers provide only design matrix, coefficients, offset, and family.
///
/// For `RoystonParmar`, callers must supply the exit-side cumulative-hazard
/// design and offset so that `eta = log(H(t))`; the response-scale prediction is
/// the survival probability `exp(-exp(eta))`.
pub fn predict_gam<X>(
    x: X,
    beta: ArrayView1<'_, f64>,
    offset: ArrayView1<'_, f64>,
    family: LikelihoodSpec,
) -> Result<PredictResult, EstimationError>
where
    X: Into<DesignMatrix>,
{
    let x = x.into();
    if let Some(message) =
        predict_gam_dimension_mismatch_message(x.nrows(), x.ncols(), beta.len(), offset.len())
    {
        return Err(EstimationError::InvalidInput(message));
    }

    let mut eta = x.matrixvectormultiply(&beta.to_owned());
    eta += &offset;

    let mean = apply_family_inverse_link(&eta, &family)?;

    Ok(PredictResult { eta, mean })
}

/// Nonlinear posterior-mean prediction with coefficient uncertainty propagation.
///
/// For nonlinear links, returns E[g^{-1}(eta_tilde)] where eta_tilde ~ N(eta_hat, se_eta^2).
/// For Gaussian identity, this equals the standard plug-in mean.
pub fn predict_gam_posterior_meanwith_backend<X>(
    x: X,
    beta: ArrayView1<'_, f64>,
    offset: ArrayView1<'_, f64>,
    family: LikelihoodSpec,
    backend: &PredictionCovarianceBackend<'_>,
) -> Result<PredictPosteriorMeanResult, EstimationError>
where
    X: Into<DesignMatrix>,
{
    let x = x.into();
    let strategy = strategy_for_spec(&family);
    predict_gam_posterior_mean_from_backend(
        x,
        beta,
        offset,
        backend,
        &strategy,
        "predict_gam_posterior_meanwith_backend",
    )
}

/// Per-row precision-scaled dispersion, `phi_i = phi / w_i`.
/// Gaussian observation variance is the constant-variance special case. Gamma,
/// inverse Gaussian and Tweedie use this same row dispersion in their variance
/// functions; frequency-weighted families do not rescale their observation law.
/// Missing weights mean unit precision. Present weights must match the rows and
/// be finite and positive; an unrepresentable scaled dispersion is an error.
fn precision_dispersion_per_row(
    obsvar: f64,
    n: usize,
    prior_weights: Option<&Array1<f64>>,
) -> Result<Array1<f64>, EstimationError> {
    if !obsvar.is_finite() || obsvar < 0.0 {
        return Err(EstimationError::InvalidInput(
            "observation band: dispersion must be finite and non-negative".into(),
        ));
    }
    let Some(weights) = prior_weights else {
        return Ok(Array1::from_elem(n, obsvar));
    };
    if weights.len() != n {
        return Err(EstimationError::InvalidInput(format!(
            "observation band: precision prior weights length {} does not match the {n} \
             prediction rows",
            weights.len()
        )));
    }
    if let Some((row, w)) = weights
        .iter()
        .copied()
        .enumerate()
        .find(|&(_, w)| !(w.is_finite() && w > 0.0))
    {
        return Err(EstimationError::InvalidInput(format!(
            "observation band: precision prior weight[{row}] = {w} has no finite \
             dispersion phi/w; weights must be finite and > 0"
        )));
    }
    weights.iter().enumerate().map(|(row, &weight)| {
        let scaled = obsvar / weight;
        if !scaled.is_finite() || scaled < 0.0 || (obsvar > 0.0 && scaled == 0.0) {
            return Err(EstimationError::InvalidInput(format!(
                "observation band: precision-scaled dispersion at row {row} is not representable"
            )));
        }
        Ok(scaled)
    }).collect()
}

/// Total predictive variance `Var(Y)` of a fresh response, per row, by the law of
/// total variance `E[Var(Y | μ)] + Var(μ)` over the posterior of the response mean
/// μ: its mean `m` = `mean[i]`, its variance `v` = `mean_variance[i]`, and for a
/// probability-valued mean the mean of its complement `c` = `mean_complement[i]` =
/// `E[1 − μ]`.
///
/// Plugging the posterior mean into `Var(Y|·)` is exact only for Gaussian and
/// Poisson, whose variance functions are constant/linear in μ. With `E[μ] = m`,
/// `E[μ²] = m² + v`:
///
/// - Gaussian:   `σ̂²/w + v`
/// - Poisson:    `m + v`
/// - NegBin:     `m + (m² + v)/θ + v`
/// - Tweedie:    `φE[μ^p]/w + v`, with `E[μ^p]` exact under the log-link log-normal
///   posterior: `E[μ^p] = m^p (1 + v/m²)^{p(p−1)/2}` (for p > 1 the factor is
///   ≥ 1, so the plug-in under-counts)
/// - Gamma:      `φ(m² + v)/w + v`
/// - InverseGaussian: `φE[μ³]/w + v`, `E[μ³] = m³(1 + v/m²)³` by the same closure
/// - Beta:       `E[μ(1−μ)]/(1+φ) + v = (m·c + φ·v)/(1+φ)`
/// - Bernoulli (Binomial, and Royston–Parmar's horizon indicator `1{T > t}`):
///   `E[μ(1−μ)] + v = m·c`, exactly
/// - Binomial proportion `K/w` of a row with `w` trials, on a fit whose weights
///   are trial counts (`binomial_weights_are_trial_counts`, #4228):
///   `E[μ(1−μ)]/w + v = m·c/w + v(w−1)/w`, which is the Bernoulli row at `w = 1`
/// - Student-t:  `σ²ν/(ν−2) + v`, finite only for ν > 2
///
/// Every term is a non-negative quantity and no difference of two of them is ever
/// formed, so the total is non-negative by construction and nothing is floored.
/// The Beta, Bernoulli and binomial-proportion rows collect `E[μ(1−μ)] = m·c − v`
/// into the sum rather than evaluate it, and read `m(1 − m)` as `m·c` off the complement the caller
/// carried: where μ rounds to one, `1 − m` is exactly zero while `c` is not
/// (#3140). Without that complement those families return `Ok(None)`, as every
/// family does without the fitted dispersion its law needs (`observation_phi` /
/// `observation_theta`). An invalid precision prior weight is an error (see
/// [`precision_dispersion_per_row`]).
pub(crate) fn family_predictive_variance<S>(
    response: &ResponseFamily,
    mean: &Array1<f64>,
    mean_complement: Option<&Array1<f64>>,
    mean_variance: &Array1<f64>,
    source: &S,
    prior_weights: Option<&Array1<f64>>,
) -> Result<Option<Array1<f64>>, EstimationError>
where
    S: UncertaintyCovarianceSource + ?Sized,
{
    let v = mean_variance;
    let n = mean.len();
    let rows = |term: &dyn Fn(usize, f64) -> f64| {
        Array1::from_iter(mean.iter().enumerate().map(|(i, &m)| term(i, m)))
    };
    // Precision families share the same per-row dispersion used by the fitted
    // likelihood and observation sampler. Frequency weights leave the law alone.
    let row_dispersion = match response {
        ResponseFamily::Gaussian => source
            .observation_standard_deviation()
            .map(|sd| precision_dispersion_per_row(sd.powi(2), n, prior_weights))
            .transpose()?,
        ResponseFamily::Gamma
        | ResponseFamily::InverseGaussian
        | ResponseFamily::Tweedie { .. } => source
            .observation_phi()
            .map(|phi| {
                if !(phi.is_finite() && phi > 0.0) {
                    return Err(EstimationError::InvalidInput(
                        "observation band: fitted dispersion must be finite and positive".into(),
                    ));
                }
                precision_dispersion_per_row(phi, n, prior_weights)
            })
            .transpose()?,
        _ => None,
    };
    let variance = || match response {
        ResponseFamily::Gaussian => {
            let noise = row_dispersion.as_ref()?;
            Some(rows(&|i, _| noise[i] + v[i]))
        }
        ResponseFamily::Poisson => Some(rows(&|i, m| m + v[i])),
        ResponseFamily::NegativeBinomial { theta, theta_fixed } => {
            let theta = if *theta_fixed {
                Some(*theta)
            } else {
                source.observation_theta()
            }?;
            Some(rows(&|i, m| m + (m * m + v[i]) / theta + v[i]))
        }
        ResponseFamily::Tweedie { p } => {
            let phi = row_dispersion.as_ref()?;
            let power = *p;
            Some(rows(&|i, m| {
                let moment = if v[i] > 0.0 && m > 0.0 {
                    m.powf(power) * (1.0 + v[i] / (m * m)).powf(0.5 * power * (power - 1.0))
                } else {
                    m.powf(power)
                };
                phi[i] * moment + v[i]
            }))
        }
        ResponseFamily::Gamma => {
            let phi = row_dispersion.as_ref()?;
            Some(rows(&|i, m| phi[i] * (m * m + v[i]) + v[i]))
        }
        ResponseFamily::InverseGaussian => {
            let phi = row_dispersion.as_ref()?;
            Some(rows(&|i, m| {
                let moment = if v[i] > 0.0 && m > 0.0 {
                    m.powi(3) * (1.0 + v[i] / (m * m)).powi(3)
                } else {
                    m.powi(3)
                };
                phi[i] * moment + v[i]
            }))
        }
        ResponseFamily::Beta { .. } => {
            let phi = source.observation_phi()?;
            let c = mean_complement?;
            Some(rows(&|i, m| (m * c[i] + phi * v[i]) / (1.0 + phi)))
        }
        ResponseFamily::Binomial if source.binomial_weights_are_trial_counts() => {
            let c = mean_complement?;
            Some(match prior_weights {
                Some(w) => rows(&|i, m| m * c[i] / w[i] + v[i] * (w[i] - 1.0) / w[i]),
                None => rows(&|i, m| m * c[i]),
            })
        }
        ResponseFamily::Binomial | ResponseFamily::RoystonParmar => {
            let c = mean_complement?;
            Some(rows(&|i, m| m * c[i]))
        }
        ResponseFamily::StudentT { sigma, nu } => {
            (*nu > 2.0).then(|| rows(&|i, _| sigma * sigma * nu / (nu - 2.0) + v[i]))
        }
    };
    let result = variance();
    if let Some(values) = &result {
        if let Some((row, value)) = values
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite() || **value < 0.0)
        {
            return Err(EstimationError::InvalidInput(format!(
                "predictive variance at row {row} is not finite and non-negative: {value}"
            )));
        }
    }
    Ok(result)
}

#[inline]
fn bernoulli_predictive_quantile(success_probability: f64, cumulative_probability: f64) -> f64 {
    if cumulative_probability <= 1.0 - success_probability {
        0.0
    } else {
        1.0
    }
}

/// A family's observation band: per-row edges and the predictive probability
/// each row's band holds.
#[derive(Debug)]
pub(crate) struct ObservationBand {
    pub(crate) lower: Array1<f64>,
    pub(crate) upper: Array1<f64>,
    /// Per-row predictive probability of `[lower, upper]`, when the family's
    /// predictive states one in closed form; see
    /// [`PredictUncertaintyResult::observation_content`].
    pub(crate) content: Option<Array1<f64>>,
}

/// Per-row observation (prediction) band for a single-distribution family, from
/// the posterior moments of the response mean: `mean` = `E[μ]`,
/// `mean_standard_error` = `√Var(μ)`, and for a probability-valued mean
/// `mean_complement` = `E[1 − μ]`, carried separately (see
/// [`family_predictive_variance`]). The moments must be those of one law: a
/// plug-in mean beside a posterior variance is not the moment pair of any
/// predictive, and a Beta built on it can call for more spread than a
/// probability has (#3140).
///
/// Every arm reads its edges from a law on the response's own support, so the band
/// lies in that support by construction and is never clamped to it. A
/// moment-matched predictive that cannot be formed for a row is a typed error naming
/// the row, never a substituted symmetric band. `None` means the family has
/// no band here: no fitted dispersion to build it from, or Student-t, whose
/// predictive has no closed-form quantile.
pub(crate) fn family_observation_band<S>(
    response: &ResponseFamily,
    mean: &Array1<f64>,
    mean_complement: Option<&Array1<f64>>,
    mean_standard_error: &Array1<f64>,
    z_lower_per_row: &Array1<f64>,
    z_upper_per_row: &Array1<f64>,
    reference: IntervalReference,
    source: &S,
    prior_weights: Option<&Array1<f64>>,
) -> Result<Option<ObservationBand>, EstimationError>
where
    S: UncertaintyCovarianceSource + ?Sized,
{
    // Posterior variance of the response mean, Var(μ) = SE(μ̂)², the second term of
    // the law of total variance every band's width is built from.
    let mean_variance = mean_standard_error.mapv(|s| s * s);
    let predictive_variance = || {
        family_predictive_variance(
            response,
            mean,
            mean_complement,
            &mean_variance,
            source,
            prior_weights,
        )
    };

    // Skew-aware equal-tailed observation band for a non-Gaussian response. A
    // symmetric `μ ± z·σ` band gets the *width* right but the *shape* wrong: on
    // a skewed family the true lower/upper quantiles are not symmetric about the
    // mean, so the symmetric edges land in the wrong place and each tail
    // mis-covers even though the two-sided total lands near nominal by
    // cancellation (#817 Gamma; #1193 NegativeBinomial; #1194 Beta).
    //
    // The fix is one construction parameterized by the family's predictive
    // quantile: model a *new* observation by a distribution in the response's
    // own family whose first two moments match the predictive's — mean `μ` and
    // total predictive variance `V` (estimation + observation noise) — then read
    // its equal-tailed quantiles at the SAME tail masses the symmetric band
    // targeted, `F(−z_lower)` and `F(z_upper)` under the `reference` law the
    // multipliers were drawn from. When estimation uncertainty vanishes
    // (`SE(μ̂) → 0`) the moment-matched predictive collapses to the exact
    // conditional law, so the band is exact; with nonzero `SE(μ̂)` it is the
    // minimal skew-correct widening. `predictive(row, V, p_lo, p_hi)` returns the
    // `(lower, upper)` quantile pair with the predictive probability of the band
    // between them, or `None` when no law in the family carries those moments.
    let skew_predictive_bounds =
        |total_var: Array1<f64>,
         predictive: &dyn Fn(usize, f64, f64, f64) -> Option<(f64, f64, Option<f64>)>|
         -> Result<Option<ObservationBand>, EstimationError> {
            let n = mean.len();
            let mut lower = Array1::<f64>::zeros(n);
            let mut upper = Array1::<f64>::zeros(n);
            let mut content: Option<Array1<f64>> = Some(Array1::<f64>::zeros(n));
            for i in 0..n {
                // Lower-tail probability of the lower edge and cumulative
                // probability of the upper edge — identical tail mass to the
                // symmetric band, routed through the correct distribution.
                let p_lower = reference.cdf(-z_lower_per_row[i]);
                let p_upper = reference.cdf(z_upper_per_row[i]);
                let (q_lo, q_hi, mass) =
                    predictive(i, total_var[i], p_lower, p_upper).ok_or_else(|| {
                        EstimationError::InvalidInput(format!(
                            "{} observation band at row {i}: no {} predictive has mean {:e} and \
                         total variance {:e} (posterior mean SE {:e})",
                            response.name(),
                            response.name(),
                            mean[i],
                            total_var[i],
                            mean_standard_error[i],
                        ))
                    })?;
                lower[i] = q_lo;
                upper[i] = q_hi;
                match (content.as_mut(), mass) {
                    (Some(content), Some(mass)) => content[i] = mass,
                    // One row without a stated mass leaves the whole band
                    // without one: a partly-filled array would read as a
                    // content of zero on the rows that have none.
                    _ => content = None,
                }
            }
            Ok(Some(ObservationBand {
                lower,
                upper,
                content,
            }))
        };
    // A continuous predictive holds exactly the tail masses' difference between
    // its quantiles; with no variance it is a point mass on the mean, which the
    // degenerate band `[μ, μ]` holds whole.
    let continuous_content = |total_var: f64, p_lo: f64, p_hi: f64| {
        if total_var == 0.0 { 1.0 } else { p_hi - p_lo }
    };
    let continuous = |band: Option<(f64, f64)>, total_var: f64, p_lo: f64, p_hi: f64| {
        band.map(|(lo, hi)| (lo, hi, Some(continuous_content(total_var, p_lo, p_hi))))
    };

    match response {
        ResponseFamily::Gaussian => {
            // Weighted Gaussian: `Var(Y_i|μ_i) = σ̂²/w_i`, so the observation
            // noise is per-row, not the broadcast pooled scalar (#2077). The band
            // is centred on the response mean with its posterior variance, so it
            // is on the response scale under any link (identity: μ = η), whose
            // support is the whole line.
            let Some(total_var) = predictive_variance()? else {
                return Ok(None);
            };
            let obs_se = total_var.mapv(f64::sqrt);
            let lower = Array1::from_iter(
                mean.iter()
                    .zip(obs_se.iter())
                    .zip(z_lower_per_row.iter())
                    .map(|((&e, &s), &zl)| e - zl * s),
            );
            let upper = Array1::from_iter(
                mean.iter()
                    .zip(obs_se.iter())
                    .zip(z_upper_per_row.iter())
                    .map(|((&e, &s), &zu)| e + zu * s),
            );
            let content = Array1::from_iter((0..mean.len()).map(|i| {
                continuous_content(
                    total_var[i],
                    reference.cdf(-z_lower_per_row[i]),
                    reference.cdf(z_upper_per_row[i]),
                )
            }));
            Ok(Some(ObservationBand {
                lower,
                upper,
                content: Some(content),
            }))
        }
        ResponseFamily::Poisson => {
            // The Poisson is discrete with a real atom at zero, so a symmetric
            // band sits below the true upper quantile on low-rate counts and
            // under-covers the upper tail (the #817 defect, Poisson sibling of
            // #1193). Build the edges from genuine equal-tailed quantiles: the
            // exact conditional Poisson, widened for estimation uncertainty by
            // the conjugate Negative-Binomial (Gamma–Poisson) posterior
            // predictive — NOT a continuous moment-matched surrogate, which has
            // no zero atom and would over-cover the lower tail at low rates.
            let total_var =
                predictive_variance()?.expect("Poisson has a closed-form conditional variance");
            skew_predictive_bounds(total_var, &|i, total_var, p_lo, p_hi| {
                let (lo, hi) = poisson_moment_matched_interval(mean[i], total_var, p_lo, p_hi)?;
                Some((lo, hi, poisson_moment_matched_content(mean[i], total_var, lo, hi)))
            })
        }
        ResponseFamily::NegativeBinomial { theta, theta_fixed } => {
            // `theta` is estimated jointly with the mean (#802) and recorded
            // in `likelihood_scale` (`EstimatedNegBinTheta`). Read the fitted
            // value via `observation_theta()`. For fixed-theta NB, the family
            // value is the requested model parameter; for estimated-theta NB,
            // a raw covariance without a fitted hint has no valid observation
            // interval rather than silently using the construction seed.
            let Some(theta) = (if *theta_fixed {
                Some(*theta)
            } else {
                source.observation_theta()
            }) else {
                return Ok(None);
            };
            // The NB is discrete with a real atom at zero, so a symmetric band
            // sits below the true upper quantile on right-skewed counts and
            // under-covers the upper tail (#1193). Build the edges from genuine
            // equal-tailed NB quantiles (estimation uncertainty folded into an
            // effective dispersion), NOT a continuous moment-matched surrogate —
            // a Gamma has no zero atom and would grossly over-cover the lower
            // tail at low means.
            let total_var = predictive_variance()?.expect("theta availability was checked above");
            skew_predictive_bounds(total_var, &|i, total_var, p_lo, p_hi| {
                let (lo, hi) =
                    negative_binomial_moment_matched_interval(mean[i], theta, total_var, p_lo, p_hi)?;
                let content =
                    negative_binomial_moment_matched_content(mean[i], theta, total_var, lo, hi)?;
                Some((lo, hi, Some(content)))
            })
        }
        ResponseFamily::Tweedie { p } => {
            let Some(phi) = source.observation_phi() else {
                return Ok(None);
            };
            // Tweedie (1 < p < 2) is a compound Poisson–Gamma: a point mass at
            // zero plus a continuous right-skewed positive part. Its symmetric
            // band shares the #817 skew defect, and the skew-correct predictive
            // is the genuine compound-distribution quantile — a Poisson-weighted
            // sum of Gamma CDFs — NOT a moment-matched Gamma (which lacks the
            // zero atom and would over-cover the lower tail like the NB
            // surrogate, #1193). Estimation uncertainty is folded into an
            // effective dispersion that matches the inflated total variance.
            let total_var = predictive_variance()?.expect("phi availability was checked above");
            let power = *p;
            skew_predictive_bounds(total_var, &|i, total_var, p_lo, p_hi| {
                let (lo, hi) =
                    tweedie_moment_matched_interval(mean[i], phi, power, total_var, p_lo, p_hi)?;
                let content =
                    tweedie_moment_matched_content(mean[i], phi, power, total_var, lo, hi)?;
                Some((lo, hi, Some(content)))
            })
        }
        ResponseFamily::Gamma => {
            // Conditional response variance `Var(Y|μ) = φμ²`. The Gamma is
            // strongly right-skewed, so the band is built from equal-tailed
            // Gamma quantiles (moment-matched predictive), not a symmetric
            // `μ ± z·σ` band that mis-covers each tail (#817).
            let Some(total_var) = predictive_variance()? else {
                return Ok(None);
            };
            skew_predictive_bounds(total_var, &|i, total_var, p_lo, p_hi| {
                continuous(
                    gamma_moment_matched_interval(mean[i], total_var, p_lo, p_hi),
                    total_var,
                    p_lo,
                    p_hi,
                )
            })
        }
        ResponseFamily::InverseGaussian => {
            // `Var(Y|μ) = φμ³`: heavier right skew than the Gamma, so the band
            // is built from equal-tailed moment-matched inverse-Gaussian
            // quantiles.
            let Some(total_var) = predictive_variance()? else {
                return Ok(None);
            };
            skew_predictive_bounds(total_var, &|i, total_var, p_lo, p_hi| {
                continuous(
                    inverse_gaussian_moment_matched_interval(mean[i], total_var, p_lo, p_hi),
                    total_var,
                    p_lo,
                    p_hi,
                )
            })
        }
        ResponseFamily::Beta { .. } => {
            // Beta's precision is estimated jointly with the mean (#567/#769)
            // and recorded in `likelihood_scale` (`EstimatedBetaPhi`), NOT on
            // this family enum (whose `phi` stays at the construction seed).
            // Read the fitted precision via `observation_phi()` like the
            // Tweedie/Gamma arms above. A raw covariance without a fitted
            // precision hint has no valid observation interval; using the seed
            // made the response-noise term `μ(1−μ)/2` for high-precision data.
            if source.observation_phi().is_none() {
                return Ok(None);
            }
            // Beta is continuous on (0,1) and skewed toward whichever edge its
            // mean is near, so a symmetric band mis-covers BOTH tails (#1194).
            // Build the edges from equal-tailed quantiles of a moment-matched
            // Beta predictive, mirroring the Gamma arm. Its Bernoulli ceiling and
            // shape are read from the carried complement.
            let complement = mean_complement.ok_or_else(|| {
                EstimationError::InvalidInput(
                    "beta observation band needs the posterior mean of the complement \
                     1 − μ beside the mean"
                        .to_string(),
                )
            })?;
            let total_var = predictive_variance()?.expect("phi and the complement are present");
            skew_predictive_bounds(total_var, &|i, total_var, p_lo, p_hi| {
                continuous(
                    beta_moment_matched_interval(mean[i], complement[i], total_var, p_lo, p_hi),
                    total_var,
                    p_lo,
                    p_hi,
                )
            })
        }
        // The predictive law of a fresh Student-t observation is a Gaussian
        // (posterior of η) convolved with a scaled t, which has no closed-form
        // quantile; no observation band is reported rather than a Gaussian
        // surrogate that would under-cover the heavy tails.
        ResponseFamily::StudentT { .. } => Ok(None),
        ResponseFamily::Binomial if source.binomial_weights_are_trial_counts() => {
            // A proportion response `k/m` fitted with its trial counts as weights
            // (#4228): a new row's weight is its own trial count `m*`, and the
            // fitted likelihood says its observed proportion is
            // `Binomial(m*, p)/m*`. Estimation uncertainty in `p` makes the
            // predictive the beta-binomial of the moment-matched Beta, whose
            // equal-tailed quantiles are the band, each a multiple of `1/m*`. A
            // row with one trial is the Bernoulli row below, exactly; without a
            // weight column every row has one trial. A weight that is not a
            // trial count has no binomial law and is refused, never rounded.
            let Some(trials) = prior_weights else {
                return Ok(Some(bernoulli_observation_band(
                    mean,
                    mean_complement,
                    z_lower_per_row,
                    z_upper_per_row,
                    reference,
                )));
            };
            if trials.len() != mean.len() {
                return Err(EstimationError::InvalidInput(format!(
                    "binomial observation band: {} trial counts for {} rows",
                    trials.len(),
                    mean.len()
                )));
            }
            if let Some((row, &value)) = trials
                .iter()
                .enumerate()
                .find(|&(_, &value)| !is_binomial_trial_count(value))
            {
                return Err(EstimationError::InvalidInput(format!(
                    "binomial observation band at row {row}: the fit read its weights as trial \
                     counts, so a new row's weight is its trial count, an integer in [1, 2^53]; \
                     got {value}"
                )));
            }
            let complement = mean_complement.ok_or_else(|| {
                EstimationError::InvalidInput(
                    "binomial trial-count observation band needs the posterior mean of the \
                     complement 1 − μ beside the mean"
                        .to_string(),
                )
            })?;
            let total_var = predictive_variance()?.expect("the complement is present");
            // Content: a one-trial row is the Bernoulli row below and states its
            // mass exactly. A row with more trials is the beta-binomial, whose
            // CDF `binomial_proportion_interval` walks internally but does not
            // return, so that row states no content and the band carries none
            // rather than a `p_hi − p_lo` lower bound reported as the mass.
            skew_predictive_bounds(total_var, &|i, _, p_lo, p_hi| {
                if trials[i] == 1.0 {
                    let lo = bernoulli_predictive_quantile(mean[i], p_lo);
                    let hi = bernoulli_predictive_quantile(mean[i], p_hi);
                    Some((lo, hi, Some(bernoulli_band_content(mean[i], complement[i], lo, hi))))
                } else {
                    binomial_proportion_interval(
                        mean[i],
                        complement[i],
                        trials[i],
                        mean_variance[i],
                        p_lo,
                        p_hi,
                    )
                    .map(|(lo, hi)| (lo, hi, None))
                }
            })
        }
        ResponseFamily::Binomial | ResponseFamily::RoystonParmar => {
            // Royston–Parmar reports the survival probability S(t) at the
            // requested horizon, so its fresh observation is the Bernoulli
            // indicator 1{T > t} with marginal predictive P(Y = 1) = E[S] = m —
            // the identical discrete predictive set as the Binomial arm.
            //
            // A new Bernoulli observation is DISCRETE on {0, 1}: a continuous
            // Gaussian band on the probability scale can contain neither
            // support point (p = 0.5, no parameter uncertainty: the 50% band
            // [0.163, 0.837] excludes both 0 and 1 — actual coverage zero).
            // Report equal-tailed quantiles of the marginal predictive
            // P(Y = 1) = E[μ] instead: F⁻¹(q) = 0 for q ≤ 1 − m, else 1, at
            // the same per-row tail masses Φ(−z_lower) / Φ(z_upper) every
            // other family's band targets. Coverage of [F⁻¹(p_lo), F⁻¹(p_hi)]
            // is ≥ p_hi − p_lo by construction of the quantile function. The
            // edges are support points whatever `m` is, and a tail mass
            // `q ∈ (0, 1)` is compared with `1 − m` at a resolution the complement
            // never reaches, so the mean enters as it is.
            //
            // The band's content is the mass of the support points it holds:
            // `P(Y = 0) = E[1 − μ]` when it starts at 0 (the carried complement,
            // exact where `1 − m` would cancel) and `P(Y = 1) = m` when it ends
            // at 1.
            Ok(Some(bernoulli_observation_band(
                mean,
                mean_complement,
                z_lower_per_row,
                z_upper_per_row,
                reference,
            )))
        }
    }
}

/// Equal-tailed quantiles of the marginal Bernoulli predictive `P(Y = 1) = E[μ]`
/// at each row's tail masses `F(−z_lower)` and `F(z_upper)` under `reference`.
fn bernoulli_observation_band(
    mean: &Array1<f64>,
    mean_complement: Option<&Array1<f64>>,
    z_lower_per_row: &Array1<f64>,
    z_upper_per_row: &Array1<f64>,
    reference: IntervalReference,
) -> ObservationBand {
    let n = mean.len();
    let mut lower = Array1::<f64>::zeros(n);
    let mut upper = Array1::<f64>::zeros(n);
    let mut content = Array1::<f64>::zeros(n);
    for i in 0..n {
        let p_lo = reference.cdf(-z_lower_per_row[i]);
        let p_hi = reference.cdf(z_upper_per_row[i]);
        lower[i] = bernoulli_predictive_quantile(mean[i], p_lo);
        upper[i] = bernoulli_predictive_quantile(mean[i], p_hi);
        let zero_mass = mean_complement.map_or(1.0 - mean[i], |c| c[i]);
        content[i] = bernoulli_band_content(mean[i], zero_mass, lower[i], upper[i]);
    }
    ObservationBand {
        lower,
        upper,
        content: Some(content),
    }
}

/// The mass a Bernoulli band `[lower, upper]` on `{0, 1}` holds: `P(Y = 0)` when
/// it starts at 0 and `P(Y = 1) = μ` when it ends at 1. `zero_mass` is the
/// carried complement `E[1 − μ]`, exact where `1 − μ` would cancel.
#[inline]
fn bernoulli_band_content(mean: f64, zero_mass: f64, lower: f64, upper: f64) -> f64 {
    (if lower == 0.0 { zero_mass } else { 0.0 }) + (if upper == 1.0 { mean } else { 0.0 })
}

/// Per-row equal-tailed observation band for the dispersion location-scale
/// (two-block / GAMLSS) families — the heteroscedastic sibling of
/// [`family_observation_band`].
///
/// The standard single-block band reads one fit-level scalar dispersion
/// (`observation_phi` / `observation_theta`) and builds equal-tailed quantiles
/// from a moment-matched predictive in the response's own family (#817 Gamma,
/// #1193 Negative-Binomial, #1194 Beta, plus Tweedie). The dispersion
/// location-scale predictor instead carries a *per-row* precision `exp(eta_d(x))`
/// from its second linear predictor, so the response variance `Var(Y | μ(x),
/// φ(x))` and the discrete-atom families' dispersion parameter both vary by row.
///
/// This builds the SAME equal-tailed quantile construction row by row, from the
/// predictive law's moments: `mean` = `E[μ]` and `mean_variance` = `Var(μ)` over the
/// mean block's η posterior, `mean_complement` = `E[1 − μ]` beside them for Beta,
/// and `expected_response_var` = `E[Var(Y | μ, φ)]` over the joint (η_μ, η_d)
/// posterior. That last term already carries the mean's spread through the
/// variance function, so the law of total variance gives the total
/// `Var(μ) + E[Var(Y | μ, φ)]` directly: nothing is lifted a second time and
/// nothing is floored (#3140). Each tail mass matches the symmetric band's
/// `Φ(−z_lower)` / `Φ(z_upper)`, routed through the correct skewed distribution
/// instead of a Gaussian. Every edge is a quantile of a law on the response's
/// support, so none is clamped to it, and a row whose moments no law in the family
/// carries is a typed error naming the row.
///
/// Every argument is a length-`n` per-row array; `dispersion` carries the per-row
/// precision in the family's natural units (NB θ, Gamma ν, Beta φ, Tweedie φ —
/// already reciprocated for Tweedie by the caller). Returns `None` for the
/// Gaussian/binomial location-scale families (their band is genuinely symmetric,
/// handled by the symmetric driver); `RoystonParmar` never carries a second
/// dispersion block, so it cannot reach this two-block driver (its band lives in
/// [`family_observation_band`]).
pub(crate) fn family_observation_band_per_row(
    response: &ResponseFamily,
    mean: &Array1<f64>,
    mean_complement: Option<&Array1<f64>>,
    mean_variance: &Array1<f64>,
    expected_response_var: &Array1<f64>,
    dispersion: &Array1<f64>,
    z_lower_per_row: &Array1<f64>,
    z_upper_per_row: &Array1<f64>,
) -> Result<Option<(Array1<f64>, Array1<f64>)>, EstimationError> {
    let n = mean.len();
    if mean_variance.len() != n
        || expected_response_var.len() != n
        || dispersion.len() != n
        || z_lower_per_row.len() != n
        || z_upper_per_row.len() != n
        || mean_complement.is_some_and(|complement| complement.len() != n)
    {
        return Err(EstimationError::InvalidInput(format!(
            "dispersion location-scale observation band: per-row inputs disagree with the \
             {n} predicted means"
        )));
    }
    // The per-row predictive: a moment-matched distribution in the response's own
    // family carrying mean `μ` and the requested per-row total variance, then its
    // equal-tailed quantiles. Discrete-atom families (NB, Tweedie) additionally
    // consume the per-row dispersion `disp` — the only quantity that is a scalar
    // in the single-block band but an array here.
    let predictive: Box<dyn Fn(usize, f64, f64, f64, f64) -> Option<(f64, f64)> + '_> =
        match response {
            ResponseFamily::Gamma => Box::new(|i, _, total_var, p_lo, p_hi| {
                gamma_moment_matched_interval(mean[i], total_var, p_lo, p_hi)
            }),
            ResponseFamily::Beta { .. } => {
                let complement = mean_complement.ok_or_else(|| {
                    EstimationError::InvalidInput(
                        "beta observation band needs the posterior mean of the complement \
                     1 − μ beside the mean"
                            .to_string(),
                    )
                })?;
                Box::new(move |i, _, total_var, p_lo, p_hi| {
                    beta_moment_matched_interval(mean[i], complement[i], total_var, p_lo, p_hi)
                })
            }
            ResponseFamily::NegativeBinomial { .. } => {
                Box::new(|i, theta, total_var, p_lo, p_hi| {
                    negative_binomial_moment_matched_interval(mean[i], theta, total_var, p_lo, p_hi)
                })
            }
            ResponseFamily::Tweedie { p } => {
                let power = *p;
                Box::new(move |i, phi, total_var, p_lo, p_hi| {
                    tweedie_moment_matched_interval(mean[i], phi, power, total_var, p_lo, p_hi)
                })
            }
            // Gaussian/binomial location-scale bands are genuinely symmetric (the
            // symmetric driver is correct); RoystonParmar never has a second
            // dispersion block, so it cannot reach this two-block driver.
            _ => return Ok(None),
        };

    let mut lower = Array1::<f64>::zeros(n);
    let mut upper = Array1::<f64>::zeros(n);
    for i in 0..n {
        let total_var = mean_variance[i] + expected_response_var[i];
        let p_lower = normal_cdf(-z_lower_per_row[i]);
        let p_upper = normal_cdf(z_upper_per_row[i]);
        let (q_lo, q_hi) =
            predictive(i, dispersion[i], total_var, p_lower, p_upper).ok_or_else(|| {
                EstimationError::InvalidInput(format!(
                    "{} dispersion location-scale observation band at row {i}: no {} \
                     predictive has mean {:e}, dispersion {:e} and total variance {:e}",
                    response.name(),
                    response.name(),
                    mean[i],
                    dispersion[i],
                    total_var,
                ))
            })?;
        lower[i] = q_lo;
        upper[i] = q_hi;
    }
    Ok(Some((lower, upper)))
}

/// Prediction with coefficient uncertainty propagation.
///
/// The linear predictor variance uses:
/// Var(η_i) = x_i^T Var(β) x_i. With the default
/// [`InferenceCovarianceMode::SmoothingCorrected`], `Var(β)` is
/// the smoothing-parameter-marginalized `Vp` when the fit exposes it, i.e. the
/// Kass--Steffey / Wood--Pya--Säfken first-order correction
/// `Vb + (∂β/∂ρ) V_ρ (∂β/∂ρ)^T`. Therefore the analytic SE path reports
/// `x_i^T Vb x_i + (∂f_i/∂ρ) V_ρ (∂f_i/∂ρ)^T` without recomputing or
/// duplicating the IFT algebra at prediction time.
///
/// Mean-scale SEs are the posterior SD of the response over that same
/// Gaussian η posterior, `√Var[g⁻¹(η_i)]` with `η_i ~ N(η̂_i, Var(η_i))`, from
/// the family's `posterior_meanvariance` integral (not the delta method
/// `|dμ/dη|·SE(η)`, which vanishes wherever the inverse link saturates).
///
/// Math note (logit family, Gaussian η posterior):
///
/// If η_i | D ≈ N(m_i, v_i), then the exact posterior predictive mean on the
/// probability scale is the logistic-normal integral
///
///   E[sigmoid(η_i)] = ∫ sigmoid(x) N(x; m_i, v_i) dx.
///
/// This does not reduce to an elementary closed form. Two exact representations
/// often used in the literature are:
///
/// 1) Theta/Appell-Lerch style representations (via Poisson summation / Mordell integrals).
/// 2) Absolutely convergent complex-error-function (Faddeeva) series obtained from
///    partial-fraction expansions of tanh/logistic.
///
/// A practical exact series form is:
///
///   E[sigmoid(η)] = 1/2
///                   - (sqrt(2π)/σ) * Σ_{n>=1} Im[ w((i a_n - μ)/(sqrt(2)σ)) ],
///   where a_n = (2n-1)π, σ = sqrt(v), and w is the Faddeeva function
///   w(z) = exp(-z^2) erfc(-i z).
///
/// The formulas above define the exact logistic-normal target moments under
/// Gaussian η uncertainty.
///
/// CLogLog note (exact target):
/// If p = 1 - exp(-exp(η)) and η ~ N(μ,σ²), then
///   `E[p] = 1 - I(1)`,  `E[p²] = 1 - 2I(1) + I(2)`,  `Var(p) = I(2) - I(1)²`
/// where I(λ) = E[exp(-λ exp(η))] is the lognormal Laplace transform.
/// This identity is exact, and highlights that the moments are determined by
/// the lognormal Laplace transform values at λ=1 and λ=2.
///
/// Exact analytic representation (Mellin-Barnes) for I(λ):
///   I(λ) = (1/(2πi)) ∫_{c-i∞}^{c+i∞} Γ(z) λ^{-z} exp(-μ z + 0.5 σ² z²) dz, c>0.
/// This Mellin-Barnes integral is mathematically exact.
pub fn predict_gamwith_uncertainty<X, S>(
    x: X,
    beta: ArrayView1<'_, f64>,
    offset: ArrayView1<'_, f64>,
    family: LikelihoodSpec,
    source: &S,
    options: &PredictUncertaintyOptions,
) -> Result<PredictUncertaintyResult, EstimationError>
where
    X: Into<DesignMatrix>,
    S: UncertaintyCovarianceSource + ?Sized,
{
    let x = x.into();
    if x.ncols() != beta.len() {
        return Err(EstimationError::InvalidInput(format!(
            "predict_gamwith_uncertainty dimension mismatch: X has {} columns but beta has length {}",
            x.ncols(),
            beta.len()
        )));
    }
    if x.nrows() != offset.len() {
        return Err(EstimationError::InvalidInput(format!(
            "predict_gamwith_uncertainty dimension mismatch: X has {} rows but offset has length {}",
            x.nrows(),
            offset.len()
        )));
    }
    if !(options.confidence_level.is_finite()
        && options.confidence_level > 0.0
        && options.confidence_level < 1.0)
    {
        return Err(EstimationError::InvalidInput(format!(
            "confidence_level must be in (0,1), got {}",
            options.confidence_level
        )));
    }

    let requested_mode = options.covariance_mode;
    let constrained_fit = source.constrained_fit_result();
    if constrained_fit.is_some() {
        // The truncated law is formed under the REQUESTED covariance definition
        // by `constrained_law`: conditional from the persisted moments,
        // smoothing-corrected as the θ-mixture the fit publishes, the object
        // whose covariance `summary()` reports (gam#3229).
        if options.extrapolation_variance.is_some() {
            return Err(EstimationError::InvalidInput(
                "inequality-truncated credible intervals cannot combine the persisted posterior \
                 with extrapolation variance"
                    .to_string(),
            ));
        }
    }
    let (backend, covariance_source) = source.select_uncertainty_backend(
        beta.len(),
        requested_mode,
        "predict_gamwith_uncertainty",
    )?;

    let mut eta = x.matrixvectormultiply(&beta.to_owned());
    eta += &offset;
    // Track whether the centre was actually shifted to β_BC: the covariance must
    // gain the matching A·V·Aᵀ Jacobian only when it did (#1870).
    let fitted_link_state = source.resolved_fitted_link_state(&family)?;
    let mixture_state = match fitted_link_state.as_ref() {
        Some(FittedLinkState::Mixture { state, .. }) => Some(state.clone()),
        _ => None,
    };
    let sas_state = match fitted_link_state.as_ref() {
        Some(FittedLinkState::Sas { state, .. })
        | Some(FittedLinkState::BetaLogistic { state, .. }) => Some(*state),
        _ => None,
    };
    let link_kind = match fitted_link_state.as_ref() {
        Some(FittedLinkState::Standard(Some(link))) => Some(InverseLink::Standard(*link)),
        Some(FittedLinkState::LatentCLogLog { state }) => Some(InverseLink::LatentCLogLog(*state)),
        Some(FittedLinkState::Sas { state, .. }) => Some(InverseLink::Sas(*state)),
        Some(FittedLinkState::BetaLogistic { state, .. }) => {
            Some(InverseLink::BetaLogistic(*state))
        }
        Some(FittedLinkState::Mixture { state, .. }) => Some(InverseLink::Mixture(state.clone())),
        Some(FittedLinkState::Standard(None)) | None => None,
    };
    let likelihood = spec_from_family_link(family.clone(), link_kind.as_ref());
    let strategy = strategy_for_spec(&likelihood);
    let mean = apply_family_inverse_link(&eta, &likelihood)?;

    let mut etavar = linear_predictorvariance_from_backend(&x, &backend)?;
    let n_rows = etavar.len();
    // V∞ §5 distance-honest seam: the per-row extrapolation variance is
    // ADDED — Var_total = Var_Vp + Var_extrap — so far-off-support rows
    // widen by the spectrum's priced ignorance instead of reverting
    // confidently to the parametric backbone. Flows from here into
    // `eta_standard_error` AND the per-row `etavar[i]` consumed by the
    // mean-scale SE / observation band below, so the fusion propagates to
    // every reported interval.
    if let Some(extra) = options.extrapolation_variance.as_ref() {
        if extra.len() != n_rows {
            return Err(EstimationError::InvalidInput(format!(
                "extrapolation_variance length {} does not match prediction batch {}",
                extra.len(),
                n_rows
            )));
        }
        etavar += extra;
    }
    let eta_standard_error = etavar.mapv(|v| v.max(0.0).sqrt());

    // Per-row multipliers: the central quantile of the fit's interval reference
    // (Student-t on `n − edf` for an estimated scale, normal otherwise).
    let level = options.confidence_level;
    let reference = source.interval_reference()?;
    let z_central = reference.central_multiplier(level)?;
    let z_lower_per_row = Array1::<f64>::from_elem(n_rows, z_central);
    let z_upper_per_row = Array1::<f64>::from_elem(n_rows, z_central);
    let (eta_lower, eta_upper) = if let Some(fit) = constrained_fit {
        // The truncated law is normal. It gets the tails that `z_central` cuts off the normal, so a
        // bound out of reach leaves the interval of the free fit.
        let normal_level = 1.0 - 2.0 * gam_math::probability::normal_cdf(-z_central);
        constrained_linear_predictor_intervals(fit, &x, offset, normal_level, requested_mode)?
    } else {
        (
            Array1::from_iter(
                eta.iter()
                    .zip(eta_standard_error.iter())
                    .zip(z_lower_per_row.iter())
                    .map(|((&e, &s), &zl)| e - zl * s),
            ),
            Array1::from_iter(
                eta.iter()
                    .zip(eta_standard_error.iter())
                    .zip(z_upper_per_row.iter())
                    .map(|((&e, &s), &zu)| e + zu * s),
            ),
        )
    };
    let quadctx = gam_solve::quadrature::QuadratureContext::new();

    // Response-scale posterior variance Var[g^{-1}(η_i)] with η_i ~ N(η̂_i, Var(η_i)).
    //
    // For logit this is the central second moment of the logistic-normal
    // law whose mean is the E[sigmoid(η)] integral documented above.
    //
    // For cloglog:
    //   g^{-1}(η)=1-exp(-exp(η)), dμ/dη=exp(η)exp(-exp(η)).
    // With uncertain η the exact moments can be written via I(λ)=E[exp(-λexp(η))],
    // and:
    //   E[μ]   = 1 - I(1),
    //   E[μ²]  = 1 - 2I(1) + I(2),
    //   Var(μ) = I(2) - I(1)^2.
    // These identities characterize the exact cloglog moments under Gaussian η uncertainty.
    //
    // The same integral's mean `E[g⁻¹(η)]` is kept beside it: the observation band is
    // the predictive law of a fresh response, whose moments are that posterior mean and
    // this variance, one law's pair (#3140).
    let (posterior_mean, mean_standard_error): (Vec<f64>, Vec<f64>) = (0..eta.len())
        .into_par_iter()
        .map(|i| -> Result<(f64, f64), EstimationError> {
            let se_i = etavar[i].max(0.0).sqrt();
            let (posterior_mean_i, mut meanvar) =
                strategy.posterior_meanvariance(&quadctx, eta[i], se_i)?;
            if likelihood.is_binomial_sas()
                && let Some(cov_theta) = fitted_link_state.as_ref().and_then(|s| match s {
                    FittedLinkState::Sas { covariance, .. } => covariance.as_ref(),
                    _ => None,
                })
            {
                let sas = sas_state.ok_or_else(|| {
                    EstimationError::InvalidInput(
                        "BinomialSas uncertainty requires fitted sas_epsilon/sas_log_delta"
                            .to_string(),
                    )
                })?;
                let jets =
                    sas_inverse_link_jetwith_param_partials(eta[i], sas.epsilon, sas.log_delta)?;
                let g = [jets.djet_depsilon.mu, jets.djet_dlog_delta.mu];
                meanvar += quadratic_form(cov_theta, &g)?;
            }
            if likelihood.is_binomial_beta_logistic()
                && let Some(cov_theta) = fitted_link_state.as_ref().and_then(|s| match s {
                    FittedLinkState::BetaLogistic { covariance, .. } => covariance.as_ref(),
                    _ => None,
                })
            {
                let sas = sas_state.ok_or_else(|| {
                    EstimationError::InvalidInput(
                        "BinomialBetaLogistic uncertainty requires fitted parameters".to_string(),
                    )
                })?;
                let jets = beta_logistic_inverse_link_jetwith_param_partials(
                    eta[i],
                    sas.log_delta,
                    sas.epsilon,
                );
                let g = [jets.djet_depsilon.mu, jets.djet_dlog_delta.mu];
                meanvar += quadratic_form(cov_theta, &g)?;
            }
            if likelihood.is_binomial_mixture()
                && let Some(cov_theta) = fitted_link_state.as_ref().and_then(|s| match s {
                    FittedLinkState::Mixture { covariance, .. } => covariance.as_ref(),
                    _ => None,
                })
                && let Some(state) = mixture_state.as_ref()
            {
                let mut mix_partials = vec![
                    InverseLinkJet {
                        mu: 0.0,
                        d1: 0.0,
                        d2: 0.0,
                        d3: 0.0,
                    };
                    state.rho.len()
                ];
                mixture_inverse_link_jetwith_rho_partials_into(state, eta[i], &mut mix_partials);
                meanvar += quadratic_form_from_jetmu(cov_theta, &mix_partials)?;
            }
            if !meanvar.is_finite() && meanvar != f64::INFINITY {
                return Err(EstimationError::InvalidInput(format!(
                    "response-variance integral produced a non-numeric value at row {i} \
                         (meanvar = {meanvar}, eta = {:.6e}, se_eta = {:.6e})",
                    eta[i], se_i
                )));
            }
            if meanvar == f64::INFINITY {
                // The exact response-variance integral overflowed. Preserve
                // the posterior estimand: replacing it with a delta-method
                // value would report a different, spuriously finite
                // uncertainty measure. Degenerate all-zero count responses
                // are rejected before fitting by the family-owned response
                // validation; any remaining overflow is reported honestly.
                return Ok((posterior_mean_i, f64::INFINITY));
            }
            Ok((posterior_mean_i, meanvar.max(0.0).sqrt()))
        })
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .unzip();
    let posterior_mean = Array1::from_vec(posterior_mean);
    let mean_standard_error = Array1::from_vec(mean_standard_error);

    // The mean band is the image of the η interval under the inverse link,
    // restricted to the link's feasible η set: it lies in the family support by
    // construction, so nothing clamps it (#3140).
    let spec = &likelihood;
    let (mean_lower, mean_upper) = transform_eta_interval(
        &eta_lower,
        &eta_upper,
        EtaDomain::of_spec(spec)?,
        |e: &Array1<f64>| apply_family_inverse_link(e, spec),
    )?;

    let observation_band = if options.includeobservation_interval {
        // A probability-valued mean carries its complement from the same η posterior.
        let posterior_complement = match &spec.response {
            ResponseFamily::Binomial
            | ResponseFamily::Beta { .. }
            | ResponseFamily::RoystonParmar => Some(Array1::from_vec(
                (0..eta.len())
                    .into_par_iter()
                    .map(|i| {
                        strategy.posterior_complement_mean(
                            &quadctx,
                            eta[i],
                            etavar[i].max(0.0).sqrt(),
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            )),
            _ => None,
        };
        family_observation_band(
            &spec.response,
            &posterior_mean,
            posterior_complement.as_ref(),
            &mean_standard_error,
            &z_lower_per_row,
            &z_upper_per_row,
            reference,
            source,
            options.observation_prior_weights.as_ref(),
        )?
    } else {
        None
    };
    let (observation_lower, observation_upper, observation_content) = match observation_band {
        Some(band) => (Some(band.lower), Some(band.upper), band.content),
        None => (None, None, None),
    };

    Ok(PredictUncertaintyResult {
        eta,
        mean,
        eta_standard_error,
        mean_standard_error,
        eta_lower,
        eta_upper,
        mean_lower,
        mean_upper,
        observation_lower,
        observation_upper,
        observation_content,
        covariance_source,
    })
}

/// A genuinely held-out calibration fold for distribution-free split-conformal
/// calibration: a [`PredictInput`] over the calibration design (so the model's
/// own predict engine produces the response mean `μ̂(x_cal)` and the
/// response-scale SE `s(x_cal)` at exactly those points, identically to the
/// test path) together with the held-out, labeled response `y_cal`.
///
/// The fold is NOT bound to the training rows: it carries its own design and
/// can be of any size, independent of the training set. Because the fitted
/// predictor is independent of every calibration point, split-conformal needs
/// no leave-one-out correction — the nonconformity score is the plain held-out
/// residual `r_i = y_cal_i − μ̂(x_cal_i)`, normalized by `s(x_cal_i)`. See
/// `crate::conformal::ConformalCalibrator::from_held_out_fold`.
pub struct ConformalCalibrationFold<'a> {
    /// Predict input over the held-out calibration design (design + offset, and
    /// any noise/auxiliary blocks the model needs).
    pub input: PredictInput,
    /// Held-out, labeled calibration response `y_cal` (length = calibration rows).
    pub y: ArrayView1<'a, f64>,
}

/// Full-uncertainty prediction with opt-in distribution-free conformal
/// calibration of the response-scale interval.
///
/// This is the real predict-path caller of [`crate::conformal`].
/// It always runs the model's own [`PredictableModel::predict_full_uncertainty`]
/// (so the point predictions, η/mean SEs, observation interval, and provenance
/// are exactly the model-based ones). Then, when `options.conformal_level` is
/// `Some(level)`, it calibrates a split-conformal multiplier `q̂` from the
/// genuinely held-out `calibration` fold at miscoverage `α = 1 − level` and
/// OVERWRITES the response-scale `mean_lower` / `mean_upper` with the conformal
/// interval `μ̂(x) ± q̂·s(x)`, using the result's own response-scale SE as the
/// per-point scale `s(x)`. When `conformal_level` is `None` the model-based
/// interval is returned unchanged.
///
/// # Held-out calibration, not in-sample ALO
///
/// The `calibration` fold is labeled data NOT used to fit the model, so it is
/// independent of the fitted predictor and split-conformal needs no
/// leave-one-out correction. We obtain the calibration scores by running the
/// model's OWN predict engine on the calibration design — yielding the
/// response means `μ̂(x_cal)` and response-scale SEs `s(x_cal)` from exactly
/// the same source used for the test points — and form the plain held-out
/// residuals `r_i = y_cal_i − μ̂(x_cal_i)` normalized by `s(x_cal_i)`. The
/// calibration fold therefore carries its OWN design and may be of any size,
/// fully decoupled from the training rows; nothing here binds the fold to the
/// training-fit geometry.
///
/// The conformal interval carries finite-sample marginal coverage `≥ level`
/// regardless of model misspecification; see the module docs of
/// [`crate::conformal`] for the response-scale decision and the
/// exact order-statistic multiplier.
pub fn predict_full_uncertainty_conformal<M: PredictableModel + ?Sized>(
    model: &M,
    input: &PredictInput,
    fit: &UnifiedFitResult,
    family: &LikelihoodSpec,
    options: &PredictUncertaintyOptions,
    calibration: &ConformalCalibrationFold<'_>,
) -> Result<PredictUncertaintyResult, EstimationError> {
    let mut result = model.predict_full_uncertainty(input, fit, options)?;
    let Some(level) = options.conformal_level else {
        return Ok(result);
    };
    if !(level.is_finite() && level > 0.0 && level < 1.0) {
        return Err(EstimationError::InvalidInput(format!(
            "conformal_level must be in (0,1), got {level}"
        )));
    }
    let alpha = 1.0 - level;

    // Run the model's own predict engine on the held-out calibration fold to
    // obtain the response mean μ̂(x_cal) and the response-scale SE s(x_cal)
    // from exactly the source used at test time. Conformal calibration itself
    // is disabled on this inner call (`conformal_level: None`) so it returns
    // the plain model-based mean/SE without recursing.
    let cal_options = PredictUncertaintyOptions {
        conformal_level: None,
        includeobservation_interval: false,
        ..options.clone()
    };
    let cal_result = model.predict_full_uncertainty(&calibration.input, fit, &cal_options)?;
    if cal_result.mean.len() != calibration.y.len() {
        return Err(EstimationError::InvalidInput(format!(
            "conformal calibration: predicted {} calibration means but y_cal has length {}",
            cal_result.mean.len(),
            calibration.y.len()
        )));
    }

    // Split-conformal nonconformity must be scored on the PREDICTION scale, not
    // the epistemic mean scale. The conformal interval covers a fresh response
    // `Y`, whose spread is `√(SE(μ̂)² + Var(Y|μ))` — the same predictive SE the
    // observation band uses. Normalizing by the mean SE alone (which omits the
    // response-noise term and, for a smooth fit, is far smaller than the noise
    // SD and varies several-fold across x) injects spurious heteroscedasticity
    // and under-covers `Y` in the data-dense interior (#1054). For
    // Royston–Parmar the fresh response is the horizon indicator `1{T > t}`,
    // so the conditional variance is the Bernoulli `S(t)(1−S(t))` and the
    // predictive SE is exactly `√(m(1−m))` by the law of total variance —
    // never the epistemic mean SE, which measures estimation error of `S(t)`,
    // not outcome spread.
    let cal_scale = predictive_standard_error(
        family,
        &cal_result.mean,
        &cal_result.mean_standard_error,
        fit,
    )?;
    let test_scale =
        predictive_standard_error(family, &result.mean, &result.mean_standard_error, fit)?;
    let calibrator = ConformalCalibrator::from_held_out_fold(
        calibration.y,
        cal_result.mean.view(),
        cal_scale.view(),
        alpha,
    )?;
    let bounds = ResponseBounds::for_family(&family.response);
    let (lower, upper) = calibrator.calibrated_interval(&result.mean, &test_scale, bounds)?;
    result.mean_lower = lower;
    result.mean_upper = upper;
    Ok(result)
}

/// Predictive (observation-scale) standard error `√(SE(μ̂)² + E[Var(Y|μ)])` per
/// row ([`family_predictive_variance`]), the spread of a fresh response the
/// conformal prediction interval must cover. A missing fitted dispersion is a
/// typed error: substituting the epistemic mean SE would silently change an
/// outcome-scale interval into a mean interval. For Bernoulli and Royston–Parmar
/// horizon indicators the marginal predictive variance is exactly `m(1−m)`,
/// independently of how an approximate mean SE partitions total variance into
/// epistemic and conditional components.
fn predictive_standard_error<S>(
    family: &LikelihoodSpec,
    mean: &Array1<f64>,
    mean_standard_error: &Array1<f64>,
    source: &S,
) -> Result<Array1<f64>, EstimationError>
where
    S: UncertaintyCovarianceSource + ?Sized,
{
    if mean.len() != mean_standard_error.len() {
        return Err(EstimationError::InvalidInput(format!(
            "conformal predictive scale length mismatch: mean has {}, mean SE has {}",
            mean.len(),
            mean_standard_error.len()
        )));
    }
    if let Some((row, value)) = mean
        .iter()
        .copied()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(EstimationError::InvalidInput(format!(
            "conformal predictive mean[{row}] is non-finite: {value}"
        )));
    }
    if let Some((row, value)) = mean_standard_error
        .iter()
        .copied()
        .enumerate()
        .find(|(_, value)| !value.is_finite() || *value < 0.0)
    {
        return Err(EstimationError::InvalidInput(format!(
            "conformal predictive mean SE[{row}] must be finite and non-negative, got {value}"
        )));
    }
    let mean_variance = mean_standard_error.mapv(|s| s * s);
    // The scale is built on the model's point mean μ̂, and the complement of that
    // point is `1 − μ̂`: the subtraction is exact wherever μ̂ ≥ ½ (Sterbenz), so it
    // keeps every digit the point itself carries.
    let complement = mean.mapv(|value| 1.0 - value);
    let predictive_var = family_predictive_variance(
        &family.response,
        mean,
        Some(&complement),
        &mean_variance,
        source,
        None,
    )?
    .ok_or_else(|| {
        EstimationError::InvalidInput(format!(
            "conformal prediction for {} requires fitted observation-scale dispersion; \
             the epistemic mean SE cannot substitute for fresh-response variability",
            family.response.name()
        ))
    })?;
    if let Some((row, value)) = predictive_var
        .iter()
        .copied()
        .enumerate()
        .find(|(_, value)| !value.is_finite() || *value < 0.0)
    {
        return Err(EstimationError::InvalidInput(format!(
            "conformal predictive variance[{row}] must be finite and non-negative, got {value}"
        )));
    }
    Ok(predictive_var.mapv(f64::sqrt))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_math::probability::{normal_pdf, standard_normal_quantile};
    use gam_models::bms::LatentMeasureKind;
    use gam_models::inference::model::SavedLatentZNormalization;
    use gam_problem::BlockRole;
    use gam_solve::model_types::{
        FitArtifacts, FitInference, FittedBlock, FittedLinkState, SmoothingCorrectionMethod,
        UnifiedFitResult, UnifiedFitResultParts,
    };
    use gam_solve::pirls::PirlsStatus;
    use gam_problem::StandardLink;
    use ndarray::{Array1, Array2, array};

    fn expect_estimation_error<T>(
        result: Result<T, EstimationError>,
        message: &str,
    ) -> EstimationError {
        match result {
            Err(error) => error,
            Ok(_) => panic!("{message}"),
        }
    }

    #[test]
    fn raw_covariance_observation_intervals_require_fitted_scale_hints() {
        let x = array![[1.0_f64]];
        let beta = array![0.0_f64];
        let offset = array![0.0_f64];
        let covariance = Array2::<f64>::zeros((1, 1));
        let options = PredictUncertaintyOptions {
            confidence_level: 0.95,
            covariance_mode: InferenceCovarianceMode::Conditional,
            includeobservation_interval: true,
            ..PredictUncertaintyOptions::default()
        };

        let beta_seed = gam_problem::LikelihoodSpec::new(
            ResponseFamily::Beta { phi: 1.0 },
            InverseLink::Standard(StandardLink::Logit),
        );
        let beta_raw = predict_gamwith_uncertainty(
            x.view(),
            beta.view(),
            offset.view(),
            beta_seed,
            &covariance,
            &options,
        )
        .expect("raw beta covariance prediction");
        assert!(
            beta_raw.observation_lower.is_none() && beta_raw.observation_upper.is_none(),
            "bare Vb must not build a Beta observation interval from the seed phi"
        );

        let nb_seed = gam_problem::LikelihoodSpec::new(
            ResponseFamily::NegativeBinomial {
                theta: 1.0,
                theta_fixed: false,
            },
            InverseLink::Standard(StandardLink::Log),
        );
        let nb_raw = predict_gamwith_uncertainty(
            x.view(),
            beta.view(),
            offset.view(),
            nb_seed,
            &covariance,
            &options,
        )
        .expect("raw NB covariance prediction");
        assert!(
            nb_raw.observation_lower.is_none() && nb_raw.observation_upper.is_none(),
            "bare Vb must not build an estimated-NB observation interval from the seed theta"
        );
    
        let gaussian = gam_problem::LikelihoodSpec::gaussian_identity();
        let output = predict_gamwith_uncertainty(x.view(), beta.view(), offset.view(), gaussian.clone(), &covariance, &options).unwrap();
        assert!(output.observation_lower.is_none() && output.observation_upper.is_none());
        let error = predictive_standard_error(&gaussian, &array![0.0], &array![0.1], &covariance).expect_err("raw covariance has no Gaussian residual scale");
        assert!(error.to_string().contains("requires fitted observation-scale dispersion"), "{error}");
    }

    #[test]
    fn fitted_source_missing_adaptive_link_state_errors_instead_of_using_embedded_link() {
        // A Binomial-SAS family paired with a fit that recorded no SAS state is
        // an inconsistent fit/family pair. `strategy_from_fit` refuses it on the
        // posterior-mean path; the uncertainty path must refuse it too instead
        // of silently predicting with the family's embedded seed link.
        let x = array![[1.0_f64]];
        let beta = array![0.0_f64];
        let offset = array![0.0_f64];
        let state = gam_solve::mixture_link::sas_link_state_from_raw(0.7, -0.4)
            .expect("valid SAS link state");
        let family =
            gam_problem::LikelihoodSpec::new(ResponseFamily::Binomial, InverseLink::Sas(state));
        let options = PredictUncertaintyOptions {
            confidence_level: 0.95,
            covariance_mode: InferenceCovarianceMode::Conditional,
            includeobservation_interval: false,
            ..PredictUncertaintyOptions::default()
        };
        let mut fit = test_fit_with_covariance(beta.clone(), array![[0.25]]);
        let error = expect_estimation_error(
            predict_gamwith_uncertainty(
                x.view(),
                beta.view(),
                offset.view(),
                family.clone(),
                &fit,
                &options,
            ),
            "a SAS family with no fitted SAS state must not predict",
        );
        assert!(
            error.to_string().contains("SAS"),
            "unexpected error for missing SAS state: {error}"
        );

        fit.fitted_link = FittedLinkState::Sas {
            state,
            covariance: None,
        };
        predict_gamwith_uncertainty(x.view(), beta.view(), offset.view(), family, &fit, &options)
            .expect("a fit carrying its SAS state predicts");
    }

    pub(super) fn test_fit_with_covariance(beta: Array1<f64>, covariance: Array2<f64>) -> UnifiedFitResult {
        UnifiedFitResult::try_from_parts(UnifiedFitResultParts {
            blocks: vec![FittedBlock {
                beta: beta.clone(),
                role: BlockRole::Mean,
                edf: 0.0,
                lambdas: Array1::zeros(0),
            }],
            training_sample_size: 16,
            training_response_fingerprint: None,
            log_lambdas: Array1::zeros(0),
            lambdas: Array1::zeros(0),
            likelihood_family: Some(gam_problem::LikelihoodSpec::gaussian_identity()),
            // A known unit scale (`σ = 1` below): this fixture carries a bare
            // covariance and no inference, so there is no `n − edf` a
            // profiled scale could be referred to.
            likelihood_scale: gam_problem::LikelihoodScaleMetadata::FixedDispersion { phi: 1.0 },
            log_likelihood_normalization: gam_problem::LogLikelihoodNormalization::Full,
            log_likelihood: 0.0,
            deviance: 0.0,
            reml_score: Some(0.0),
            stable_penalty_term: 0.0,
            penalized_objective: Some(0.0),
            used_device: false,
            outer_iterations: 0,
            outer_converged: true,
            outer_gradient_norm: None,
            standard_deviation: 1.0,
            covariance_conditional: Some(covariance),
            covariance_corrected: None,
            inference: None,
            fitted_link: FittedLinkState::Standard(None),
            geometry: None,
            block_states: Vec::new(),
            pirls_status: PirlsStatus::Converged,
            max_abs_eta: 0.0,
            constraint_kkt: None,
            artifacts: FitArtifacts {
                pirls: None,
                ..Default::default()
            },
            inner_cycles: 0,
        })
        .expect("test fit")
    }

    fn half_normal_constrained_fit() -> UnifiedFitResult {
        let ambient_covariance = array![[1.0]];
        let constraints = gam_problem::LinearInequalityConstraints::new(array![[1.0]], array![0.0])
            .expect("constraint");
        let correction =
            gam_solve::constrained_posterior::constrained_posterior_correction_from_covariance(
                &ambient_covariance,
                &array![0.0],
                &constraints,
            )
            .expect("correction")
            .expect("active half-space");
        let posterior_mean = (2.0 / std::f64::consts::PI).sqrt();
        let posterior_variance = 1.0 - 2.0 / std::f64::consts::PI;
        let mut fit =
            test_fit_with_covariance(array![posterior_mean], array![[posterior_variance]]);
        fit.geometry = Some(FitGeometry {
            coefficient_gauge: gam_problem::gauge::Gauge::identity(&[1]),
            penalized_hessian: array![[1.0]].into(),
            constrained_posterior: Some(
                gam_solve::constrained_posterior::ConstrainedPosteriorGeometry::with_moments(
                    constraints,
                    array![0.0],
                    array![0.0],
                    Some(correction),
                ),
            ),
            working: None,
        });
        fit
    }

    /// The half-normal fit with its smoothing-corrected θ-mixture (gam#3229):
    /// the precision `M̂ = 1` splits into data curvature `½` and a penalty drift
    /// `D = ½`, the centre is on the wall, and `V_ρ = rho_variance`. Every node
    /// is then a half-normal `|N(0, 1/(½ + ½e^δ))|`, and the fit publishes the
    /// mixture's covariance as its smoothing-corrected covariance, exactly as a
    /// constrained route does.
    fn smoothing_corrected_half_normal_fit(rho_variance: f64) -> UnifiedFitResult {
        let mut fit = half_normal_constrained_fit();
        let constraints = fit
            .geometry
            .as_ref()
            .and_then(|geometry| geometry.constrained_posterior.as_ref())
            .expect("constrained geometry")
            .constraints
            .clone();
        let precision = array![[1.0]];
        let roots =
            [gam_solve::constrained_posterior::drift_root(&array![[0.5]])
                .expect("a positive drift")];
        let mixture = gam_solve::constrained_posterior::SmoothingMixture::build(
            gam_solve::constrained_posterior::SmoothingMixtureInputs {
                center: array![0.0].view(),
                precision_center: array![0.0].view(),
                covariance_scale: 1.0,
                drift_roots: &roots,
                rho_covariance: array![[rho_variance]].view(),
                constraints: &constraints,
            },
            |weights| {
                gam_solve::constrained_posterior::DenseNodePrecision::factor(
                    precision.view(),
                    &roots,
                    weights,
                )
            },
        )
        .expect("the half-normal mixture builds");
        let published = mixture
            .covariance()
            .expect("a dense route forms the covariance")
            .clone();
        // The first-order ambient correction the route also carries; the law is
        // the mixture, and this matrix is never read as one.
        let smoothing_correction = array![[0.0]];
        fit.geometry
            .as_mut()
            .and_then(|geometry| geometry.constrained_posterior.as_mut())
            .expect("constrained geometry")
            .set_smoothing_mixture(mixture)
            .expect("the mixture fits its geometry");
        fit.log_lambdas = array![0.0];
        fit.lambdas = array![1.0];
        fit.blocks[0].lambdas = array![1.0];
        fit.covariance_corrected = Some(published);
        fit.inference = Some(FitInference {
            edf_by_block: vec![0.0],
            penalty_block_trace: vec![0.0],
            edf_rank_bound: Vec::new(),
            edf_total: 0.0,
            smoothing_correction: Some(smoothing_correction.clone()),
            smoothing_correction_method: Some(
                SmoothingCorrectionMethod::FirstOrderIdentifiedSubspace {
                    active_rank: 1,
                    rho_dimension: 1,
                },
            ),
            smoothing_correction_first_order: Some(smoothing_correction),
            smoothing_correction_method_first_order: Some(
                SmoothingCorrectionMethod::FirstOrderIdentifiedSubspace {
                    active_rank: 1,
                    rho_dimension: 1,
                },
            ),
            smoothing_correction_absence: None,
            penalized_hessian: array![[1.0]].into(),
            reparam_qs: None,
            dispersion: gam_problem::Dispersion::UNIT,
            factorized_standard_errors: None,
            smoothing_correction_factorized: None,
            beta_covariance_frequentist: None,
            coefficient_influence: None,
            weighted_gram: None,
            identified_subspace: None,
            working_residual: None,
        });
        fit
    }

    /// `P(β ≤ x)` under the half-normal fit's smoothing-corrected mixture with
    /// `V_ρ = rho_variance`, evaluated from the fixture's closed form rather
    /// than from the mixture: the two nodes sit at `δ = ±√V_ρ`, where the
    /// precision is `½ + ½e^δ`, and each node law is `|N(0, 1/(½ + ½e^δ))|`,
    /// whose CDF is `2Φ(x/σ) − 1`.
    fn half_normal_mixture_cdf(rho_variance: f64, x: f64) -> (f64, f64) {
        [rho_variance.sqrt(), -rho_variance.sqrt()]
            .into_iter()
            .fold((0.0, 0.0), |acc, delta| {
                let sd = (0.5 + 0.5 * delta.exp()).recip().sqrt();
                let (cdf, density) = gam_math::probability::normal_cdf_and_pdf(x / sd);
                (
                    acc.0 + 0.5 * (2.0 * cdf - 1.0),
                    acc.1 + 0.5 * 2.0 * density / sd,
                )
            })
    }

    #[test]
    fn constrained_conditional_law_keeps_its_persisted_geometry() {
        let fit = half_normal_constrained_fit();
        let geometry = fit.geometry.as_ref().expect("fit geometry");
        let laws = constrained_law(&fit, geometry, InferenceCovarianceMode::Conditional)
            .expect("conditional constrained law");
        assert_eq!(laws.len(), 1);
        assert_eq!(laws[0].ambient, array![[1.0]]);
        assert!(matches!(laws[0].geometry, std::borrow::Cow::Borrowed(_)));
    }

    /// gam#3229: the smoothing-corrected law is the mixture the fit published,
    /// one component per node, each the node's own ambient Gaussian truncated at
    /// its own width: `N(0, 1/(½ + ½e^δ))` at `δ = ±√V_ρ` on the half-normal
    /// fixture, to the roundings of a one-by-one factor and its solve.
    #[test]
    fn constrained_smoothing_law_is_the_published_mixture_3229() {
        let rho_variance = 0.5_f64;
        let fit = smoothing_corrected_half_normal_fit(rho_variance);
        let geometry = fit.geometry.as_ref().expect("fit geometry");
        let laws = constrained_law(&fit, geometry, InferenceCovarianceMode::SmoothingCorrected)
            .expect("smoothing-corrected constrained law");
        assert_eq!(laws.len(), 2, "one resolved theta direction, two nodes");
        for (law, delta) in laws.iter().zip([rho_variance.sqrt(), -rho_variance.sqrt()]) {
            let expected = (0.5 + 0.5 * delta.exp()).recip();
            let band = gam_linalg::roundoff::accumulation_band(8, expected);
            assert!(
                (law.ambient[[0, 0]] - expected).abs() <= band,
                "delta={delta}: ambient {} against {expected}",
                law.ambient[[0, 0]]
            );
            assert!(matches!(law.geometry, std::borrow::Cow::Owned(_)));
        }
    }

    /// gam#3283 and gam#3229: a fit whose inference stayed factorized applies
    /// `Vp = Vb + B·Bᵀ` when it is unconstrained, and its constrained twin
    /// applies the θ-mixture it carries, through one factored node precision
    /// per node, with no `p × p` covariance formed. The constrained backend's
    /// variance is the mixture's published diagonal, the two differing only in
    /// how one node's truncated variance is assembled (a sum of Grams against a
    /// subtraction), eight roundings on its ambient scale.
    #[test]
    fn a_factorized_fit_applies_the_corrected_law_it_carries_3229() {
        let rho_variance = 0.5_f64;
        let dense = smoothing_corrected_half_normal_fit(rho_variance);
        let published = dense
            .beta_covariance_corrected()
            .expect("the dense mixture covariance")[[0, 0]];
        let mut factorized = dense.clone();
        let conditional = factorized
            .beta_standard_errors()
            .expect("conditional standard errors");
        factorized.covariance_conditional = None;
        factorized.covariance_corrected = None;
        let inference = factorized.inference.as_mut().expect("fit inference");
        inference.smoothing_correction = None;
        inference.smoothing_correction_first_order = None;
        inference.smoothing_correction_method_first_order = None;
        inference.factorized_standard_errors = Some(conditional);
        // `B = 3/4`: the first-order factor the route carries beside the
        // mixture, which the constrained law never reads.
        inference.smoothing_correction_factorized =
            Some(gam_solve::model_types::FactorizedSmoothingCorrection {
                factor: array![[0.75]],
                standard_errors: array![published.sqrt()],
            });
        let eye = Array2::<f64>::eye(1);
        let (backend, source) = selected_uncertainty_backend(
            &factorized,
            1,
            InferenceCovarianceMode::SmoothingCorrected,
            "3229 factorized constrained",
        )
        .expect("the factorized fit serves its mixture");
        assert_eq!(source, InferenceCovarianceMode::SmoothingCorrected);
        let applied = backend.apply_columns(&eye).expect("the mixture's Vp")[[0, 0]];
        let scale = (0.5 + 0.5 * (-rho_variance.sqrt()).exp()).recip();
        let band = gam_linalg::roundoff::accumulation_band(8, scale);
        assert!(
            (applied - published).abs() <= band,
            "the factorized mixture applies {applied:.17e}; the dense mixture published \
             {published:.17e} (band {band:e})"
        );

        // Without constraints the backend is `Vb + B·Bᵀ = 1 + 9/16`, exact.
        let mut unconstrained = factorized.clone();
        if let Some(geometry) = unconstrained.geometry.as_mut() {
            geometry.constrained_posterior = None;
        }
        let (backend, source) = selected_uncertainty_backend(
            &unconstrained,
            1,
            InferenceCovarianceMode::SmoothingCorrected,
            "3283 unconstrained",
        )
        .expect("the unconstrained factorized corrected backend");
        assert_eq!(source, InferenceCovarianceMode::SmoothingCorrected);
        assert_eq!(backend.apply_columns(&eye).expect("Vp")[[0, 0]], 1.5625);
    }

    /// gam#3229, restated from the pin that fixed the ambient reading: the
    /// published constrained prediction reads the covariance definition the fit
    /// publishes, and under it the standard error is the root of the published
    /// mixture covariance and the interval is the mixture law's equal-tailed
    /// interval. The endpoints are checked against the mixture's CDF evaluated
    /// directly from the nodes' half-normals, to the `√ε·spread` resolution the
    /// quantile is settled at.
    #[test]
    fn constrained_default_uses_the_covariance_definition_the_fit_publishes() {
        let fit = smoothing_corrected_half_normal_fit(0.5);
        let published = fit.published_covariance_mode();
        assert_eq!(published, InferenceCovarianceMode::SmoothingCorrected);
        let options = PredictUncertaintyOptions {
            confidence_level: 0.95,
            covariance_mode: published,
            includeobservation_interval: false,
            ..PredictUncertaintyOptions::default()
        };
        let result = predict_gamwith_uncertainty(
            array![[1.0]].view(),
            fit.beta.view(),
            array![0.0].view(),
            gam_problem::LikelihoodSpec::gaussian_identity(),
            &fit,
            &options,
        )
        .expect("published constrained prediction interval");
        assert_eq!(
            result.covariance_source,
            InferenceCovarianceMode::SmoothingCorrected
        );
        let variance = fit
            .beta_covariance_corrected()
            .expect("the published mixture covariance")[[0, 0]];
        assert_eq!(result.eta_standard_error[0], variance.sqrt());
        let spread = variance.sqrt();
        // Each node's ambient variance and unconstrained centre, the two facts the
        // half-normal model below assumes (`1/(½ + ½e^δ)` and the wall).
        let geometry = fit.geometry.as_ref().expect("fit geometry");
        let nodes: Vec<String> =
            constrained_law(&fit, geometry, InferenceCovarianceMode::SmoothingCorrected)
                .expect("smoothing-corrected constrained law")
                .iter()
                .map(|law| {
                    let center = law
                        .geometry
                        .unconstrained_center()
                        .map_or(f64::NAN, |center| center[0]);
                    format!(
                        "(ambient {}, centre {center}, posterior mean {:?}, correction {:?})",
                        law.ambient[[0, 0]],
                        law.geometry.posterior_mean(),
                        law.geometry.correction()
                    )
                })
                .collect();
        for (endpoint, probability) in [(result.eta_lower[0], 0.025), (result.eta_upper[0], 0.975)]
        {
            let (cdf, density) = half_normal_mixture_cdf(0.5, endpoint);
            // The quantile is settled to `√ε·spread` in value, `density·√ε·spread`
            // in probability, beside the few roundings of each node's CDF.
            let bar = density * f64::EPSILON.sqrt() * spread
                + gam_linalg::roundoff::accumulation_band(8, 1.0);
            assert!(
                (cdf - probability).abs() <= bar,
                "endpoint {endpoint}: mixture CDF {cdf} against {probability} (bar {bar:e}); \
                 nodes (ambient variance, centre) {nodes:?}"
            );
        }
        // The conditional law is one half-normal; the mixture's interval is not
        // its interval, which is what makes this pin decide the definition.
        let conditional_upper = standard_normal_quantile(0.9875).expect("upper quantile");
        assert!(
            (result.eta_upper[0] - conditional_upper).abs() > spread * f64::EPSILON.sqrt(),
            "the corrected interval reads the conditional law"
        );
    }

    #[test]
    fn constrained_prediction_uses_projection_quantiles_not_symmetric_widths() {
        let fit = half_normal_constrained_fit();
        let design = array![[1.0]];
        let offset = array![0.0];
        let options = PredictUncertaintyOptions {
            confidence_level: 0.95,
            covariance_mode: InferenceCovarianceMode::Conditional,
            includeobservation_interval: false,
            ..PredictUncertaintyOptions::default()
        };
        let result = predict_gamwith_uncertainty(
            design.view(),
            fit.beta.view(),
            offset.view(),
            gam_problem::LikelihoodSpec::gaussian_identity(),
            &fit,
            &options,
        )
        .expect("constrained prediction interval");
        let expected_lower = standard_normal_quantile(0.5125).expect("lower quantile");
        let expected_upper = standard_normal_quantile(0.9875).expect("upper quantile");
        assert!((result.eta_lower[0] - expected_lower).abs() < 1e-12);
        assert!((result.eta_upper[0] - expected_upper).abs() < 1e-12);
        assert_eq!(result.mean_lower, result.eta_lower);
        assert_eq!(result.mean_upper, result.eta_upper);
    }

    fn gaussian_location_scale_fit_with_covariance(
        beta_mu: Array1<f64>,
        beta_noise: Array1<f64>,
        covariance: Array2<f64>,
    ) -> UnifiedFitResult {
        gaussian_location_scale_fit_with_covariance_and_corrected(
            beta_mu, beta_noise, covariance, None,
        )
    }

    fn gaussian_location_scale_fit_with_covariance_and_corrected(
        beta_mu: Array1<f64>,
        beta_noise: Array1<f64>,
        covariance: Array2<f64>,
        covariance_corrected: Option<Array2<f64>>,
    ) -> UnifiedFitResult {
        UnifiedFitResult::try_from_parts(UnifiedFitResultParts {
            blocks: vec![
                FittedBlock {
                    beta: beta_mu,
                    role: BlockRole::Location,
                    edf: 0.0,
                    lambdas: Array1::zeros(0),
                },
                FittedBlock {
                    beta: beta_noise,
                    role: BlockRole::Scale,
                    edf: 0.0,
                    lambdas: Array1::zeros(0),
                },
            ],
            training_sample_size: 16,
            training_response_fingerprint: None,
            log_lambdas: Array1::zeros(0),
            lambdas: Array1::zeros(0),
            likelihood_family: Some(gam_problem::LikelihoodSpec::gaussian_identity()),
            likelihood_scale: gam_problem::LikelihoodScaleMetadata::ProfiledGaussian,
            log_likelihood_normalization: gam_problem::LogLikelihoodNormalization::Full,
            log_likelihood: 0.0,
            deviance: 0.0,
            reml_score: Some(0.0),
            stable_penalty_term: 0.0,
            penalized_objective: Some(0.0),
            used_device: false,
            outer_iterations: 0,
            outer_converged: true,
            outer_gradient_norm: None,
            standard_deviation: 1.0,
            covariance_conditional: Some(covariance),
            covariance_corrected,
            inference: None,
            fitted_link: FittedLinkState::Standard(None),
            geometry: None,
            block_states: Vec::new(),
            pirls_status: PirlsStatus::Converged,
            max_abs_eta: 0.0,
            constraint_kkt: None,
            artifacts: FitArtifacts {
                pirls: None,
                ..Default::default()
            },
            inner_cycles: 0,
        })
        .expect("gaussian location-scale fit")
    }

    fn survival_fit_with_covariance(
        beta_threshold: Array1<f64>,
        beta_log_sigma: Array1<f64>,
        covariance: Array2<f64>,
    ) -> UnifiedFitResult {
        UnifiedFitResult::try_from_parts(UnifiedFitResultParts {
            blocks: vec![
                FittedBlock {
                    beta: beta_threshold,
                    role: BlockRole::Threshold,
                    edf: 0.0,
                    lambdas: Array1::zeros(0),
                },
                FittedBlock {
                    beta: beta_log_sigma,
                    role: BlockRole::Scale,
                    edf: 0.0,
                    lambdas: Array1::zeros(0),
                },
            ],
            training_sample_size: 16,
            training_response_fingerprint: None,
            log_lambdas: Array1::zeros(0),
            lambdas: Array1::zeros(0),
            likelihood_family: Some(gam_problem::LikelihoodSpec::royston_parmar()),
            // Royston-Parmar carries no scalar GLM dispersion, so a `phi` is not
            // a value this family owns. `LikelihoodSpec::default_scale_metadata`
            // maps RoystonParmar -> Unspecified, and `resolved_scale` rejects any
            // other pairing atomically inside `try_from_parts` -- so the fixture
            // never built a fit at all and died at `.expect("survival fit")`,
            // long before reaching the posterior-mean assertion it exists to make.
            likelihood_scale: gam_problem::LikelihoodScaleMetadata::Unspecified,
            log_likelihood_normalization: gam_problem::LogLikelihoodNormalization::Full,
            log_likelihood: 0.0,
            deviance: 0.0,
            reml_score: Some(0.0),
            stable_penalty_term: 0.0,
            penalized_objective: Some(0.0),
            used_device: false,
            outer_iterations: 0,
            outer_converged: true,
            outer_gradient_norm: None,
            standard_deviation: 1.0,
            covariance_conditional: Some(covariance),
            covariance_corrected: None,
            inference: None,
            fitted_link: FittedLinkState::Standard(None),
            geometry: None,
            block_states: Vec::new(),
            pirls_status: PirlsStatus::Converged,
            max_abs_eta: 0.0,
            constraint_kkt: None,
            artifacts: FitArtifacts {
                pirls: None,
                ..Default::default()
            },
            inner_cycles: 0,
        })
        .expect("survival fit")
    }

    #[test]
    fn bernoulli_marginal_slope_point_state_emits_covariance_based_interval() {
        // Issue #1049 oracle (Rust side): with a coefficient covariance set,
        // the marginal-slope predictor's `point_state` must emit a non-empty
        // η-scale SE and the matching response-scale `mean_se`, so the FFI's
        // `predict(interval=)` path has bounds to surface. We independently
        // reconstruct the η-scale SE from the analytic predictor gradient and
        // the covariance (`se² = gᵀ Σ g`, i.e. the diagonal of `X Vp Xᵀ` on the
        // η scale), and the TransformEta credible band the FFI emits
        // (`Φ(η ± z·se)`), and assert both match to floating-point tolerance.
        let predictor = BernoulliMarginalSlopePredictor {
            beta_marginal: array![0.7],
            beta_slope: array![-0.4],
            beta_score_warp: None,
            beta_link_dev: None,
            base_link: InverseLink::Standard(gam_problem::StandardLink::Probit),
            z_column: "z".to_string(),
            latent_z_normalization: SavedLatentZNormalization { mean: 0.0, sd: 1.0 },
            latent_measure: LatentMeasureKind::StandardNormal,
            baseline_marginal: 0.1,
            baseline_slope: -0.2,
            // Joint covariance over θ = [β_marginal | β_slope]; non-diagonal
            // so the gradient cross term is genuinely exercised.
            covariance: Some(array![[0.040, 0.010], [0.010, 0.090]]),
            score_warp_runtime: None,
            link_deviation_runtime: None,
            gaussian_frailty_sd: None,
            latent_z_calibration: None,
            latent_conditioning_span:
                gam_inference::predict_io::LatentConditioningSpan::PrimaryDesign,
            residual_repair: None,
            beta_residual: None,
            latent_z_conditional_calibration: None,
        };
        let theta = predictor.theta();
        assert_eq!(
            theta.len(),
            2,
            "rigid marginal-slope θ is [marginal | slope]"
        );
        let input = PredictInput {
            design: DesignMatrix::from(array![[1.0], [1.0], [1.0]]),
            offset: array![0.0, 0.05, -0.10],
            design_noise: Some(DesignMatrix::from(array![[1.0], [1.0], [1.0]])),
            offset_noise: Some(array![0.0, -0.1, 0.2]),
            auxiliary_scalar: Some(array![-0.3, 1.2, 0.4]),
            auxiliary_matrix: None,
        };

        let state = predictor
            .point_state(&input)
            .expect("marginal-slope point_state should evaluate with a covariance");
        let eta = state.eta.clone();
        let eta_se = state
            .eta_se
            .as_ref()
            .expect("issue #1049: covariance-backed point_state must emit an η-scale SE");
        let mean_se = state
            .mean_se
            .as_ref()
            .expect("issue #1049: covariance-backed point_state must emit a mean SE");

        // Independent η-scale SE from the analytic gradient and covariance.
        let cov = predictor.covariance.as_ref().unwrap();
        let (_, grad) = predictor
            .final_eta_and_gradient_from_theta(&input, &theta, true)
            .expect("analytic gradient");
        let grad = grad.expect("gradient rows");
        for i in 0..eta.len() {
            let g = grad.row(i).to_owned();
            let cg = cov.dot(&g);
            let var = g.dot(&cg);
            let se_oracle = var.max(0.0).sqrt();
            assert!(se_oracle > 0.0, "row {i} SE collapsed to zero");
            assert!(
                (eta_se[i] - se_oracle).abs() <= 1e-10,
                "row {i}: η-SE {} != oracle gᵀΣg^{{1/2}} {}",
                eta_se[i],
                se_oracle
            );
            // mean_se = eta_se · φ(η) (probit delta method).
            let mean_se_oracle = se_oracle * normal_pdf(eta[i]);
            assert!(
                (mean_se[i] - mean_se_oracle).abs() <= 1e-10,
                "row {i}: mean-SE {} != eta_se·φ(η) {}",
                mean_se[i],
                mean_se_oracle
            );
            // The FFI surfaces the TransformEta band Φ(η ± z·se); reconstruct it
            // and check ordering + the probability clip range. z = Φ⁻¹(0.975).
            let z = gam_math::probability::standard_normal_quantile(0.975).unwrap();
            let lo = normal_cdf(eta[i] - z * se_oracle).clamp(0.0, 1.0);
            let hi = normal_cdf(eta[i] + z * se_oracle).clamp(0.0, 1.0);
            let mean = normal_cdf(eta[i]);
            assert!(
                lo <= mean + 1e-12 && hi >= mean - 1e-12,
                "row {i}: band brackets mean"
            );
            assert!((0.0..=1.0).contains(&lo) && (0.0..=1.0).contains(&hi));
            assert!(
                hi - lo > 0.0,
                "row {i}: TransformEta band has positive width"
            );
        }
    }

    #[test]
    fn predict_royston_parmar_point_prediction_returns_survival_probability() {
        let x = array![[1.0], [1.0]];
        let beta = array![0.4];
        let offset = array![0.0, 0.8];
        let out = predict_gam(
            x,
            beta.view(),
            offset.view(),
            gam_problem::LikelihoodSpec::royston_parmar(),
        )
        .expect("royston-parmar point prediction");
        let expected_eta = array![0.4, 1.2];
        let expected_mean = expected_eta.mapv(|eta: f64| (-(eta.exp())).exp().clamp(0.0, 1.0));
        // Approximate comparison: delta-regularization bias can introduce ~1e-15 drift
        for i in 0..out.eta.len() {
            assert!(
                (out.eta[i] - expected_eta[i]).abs() <= 1e-14,
                "eta[{i}] mismatch"
            );
        }
        for i in 0..out.mean.len() {
            assert!((out.mean[i] - expected_mean[i]).abs() <= 1e-12);
        }
    }

    #[test]
    fn predict_royston_parmar_uncertainty_clamps_and_orders_intervals() {
        let x = array![[1.0]];
        let beta = array![0.6];
        let offset = array![0.0];
        let covariance = Array2::from_diag(&array![0.25]);
        let fit = test_fit_with_covariance(beta.clone(), covariance);
        let options = PredictUncertaintyOptions {
            confidence_level: 0.95,
            covariance_mode: InferenceCovarianceMode::Conditional,
            includeobservation_interval: false,
            ..PredictUncertaintyOptions::default()
        };

        let out = predict_gamwith_uncertainty(
            x,
            beta.view(),
            offset.view(),
            gam_problem::LikelihoodSpec::royston_parmar(),
            &fit,
            &options,
        )
        .expect("royston-parmar uncertainty");

        let quadctx = gam_solve::quadrature::QuadratureContext::new();
        let (_, variance) =
            gam_solve::quadrature::survival_posterior_meanvariance(&quadctx, 0.6, 0.5);
        assert!((out.mean[0] - (-(0.6_f64.exp())).exp()).abs() <= 1e-12);
        assert!((out.eta_standard_error[0] - 0.5).abs() <= 1e-12);
        assert!((out.mean_standard_error[0] - variance.sqrt()).abs() <= 1e-12);
        assert!(out.mean_lower[0] <= out.mean_upper[0]);
        assert!((0.0..=1.0).contains(&out.mean_lower[0]));
        assert!((0.0..=1.0).contains(&out.mean_upper[0]));
    }

    /// V∞ §5 fusion point: a supplied per-row `extrapolation_variance` is
    /// ADDED to Var(η_i), so `eta_standard_error` (and the mean-scale SE,
    /// which reads the same fused `etavar`) widens exactly by the additive
    /// term — and a batch-length mismatch is a hard error, never a silent
    /// truncation.
    #[test]
    fn extrapolation_variance_adds_to_eta_variance() {
        let x = array![[1.0], [1.0]];
        let beta = array![0.5];
        let offset = array![0.0, 0.0];
        let covariance = Array2::from_diag(&array![0.16]);
        let fit = test_fit_with_covariance(beta.clone(), covariance);
        let base_options = PredictUncertaintyOptions {
            confidence_level: 0.95,
            covariance_mode: InferenceCovarianceMode::Conditional,
            includeobservation_interval: false,
            ..PredictUncertaintyOptions::default()
        };
        let options_fused = PredictUncertaintyOptions {
            // Row 0 stays on-support (zero extra), row 1 pays 0.09 on the
            // η-variance scale: Var_total = 0.16 + 0.09 = 0.25 → SE 0.5.
            extrapolation_variance: Some(array![0.0, 0.09]),
            ..base_options.clone()
        };

        let baseline = predict_gamwith_uncertainty(
            x.clone(),
            beta.view(),
            offset.view(),
            gam_problem::LikelihoodSpec::gaussian_identity(),
            &fit,
            &base_options,
        )
        .expect("baseline gaussian uncertainty");
        let fused = predict_gamwith_uncertainty(
            x.clone(),
            beta.view(),
            offset.view(),
            gam_problem::LikelihoodSpec::gaussian_identity(),
            &fit,
            &options_fused,
        )
        .expect("fused gaussian uncertainty");

        assert!((baseline.eta_standard_error[0] - 0.4).abs() <= 1e-12);
        assert!((baseline.eta_standard_error[1] - 0.4).abs() <= 1e-12);
        // On-support row untouched; off-support row widened additively.
        assert!((fused.eta_standard_error[0] - 0.4).abs() <= 1e-12);
        assert!((fused.eta_standard_error[1] - 0.5).abs() <= 1e-12);
        // The mean-scale SE consumes the SAME fused etavar (identity link:
        // mean SE == eta SE), so the fusion propagates beyond the η scale.
        assert!((fused.mean_standard_error[1] - 0.5).abs() <= 1e-12);
        // Intervals widen with the fused SE.
        assert!(
            fused.mean_upper[1] - fused.mean_lower[1]
                > baseline.mean_upper[1] - baseline.mean_lower[1]
        );

        let options_mismatched = PredictUncertaintyOptions {
            extrapolation_variance: Some(array![0.09]),
            ..base_options
        };
        let err = predict_gamwith_uncertainty(
            x,
            beta.view(),
            offset.view(),
            gam_problem::LikelihoodSpec::gaussian_identity(),
            &fit,
            &options_mismatched,
        )
        .expect_err("length mismatch must be rejected");
        assert!(
            err.to_string().contains("extrapolation_variance length"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn gaussian_location_scale_sigma_includes_noise_offset() {
        let predictor = GaussianLocationScalePredictor {
            beta_mu: array![0.0],
            beta_noise: array![0.0],
            sigma_floor: 0.01,
            response_scale: 1.0,
            covariance: None,
            link_wiggle: None,
        };
        let input = PredictInput {
            design: DesignMatrix::from(array![[1.0], [1.0]]),
            offset: array![0.0, 0.0],
            design_noise: Some(DesignMatrix::from(array![[1.0], [1.0]])),
            offset_noise: Some(array![(3.0f64).ln(), (5.0f64).ln()]),
            auxiliary_scalar: None,
            auxiliary_matrix: None,
        };

        let sigma = predictor
            .predict_noise_scale(&input)
            .expect("gaussian location-scale sigma")
            .expect("sigma should be returned");
        // σ = sigma_floor + exp(η + offset).
        assert!((sigma[0] - 3.01).abs() <= 1e-12);
        assert!((sigma[1] - 5.01).abs() <= 1e-12);
        let out = predictor
            .predict_with_uncertainty(&input)
            .expect("gaussian location-scale uncertainty");
        assert!(out.eta_se.is_none());
        assert!(out.mean_se.is_none());
    }

    #[test]
    fn gaussian_location_scale_posterior_mean_sigma_integrates_log_sigma_posterior() {
        // Scale-block variance 0.4 on the single log-σ coefficient: the
        // posterior mean of σ = f + exp(η_s) is f + exp(m + v/2), strictly
        // above the plug-in σ(m). Without covariance the posterior moment
        // does not exist, so it is refused, never degraded to the plug-in.
        let floor = 0.01;
        let mut predictor = GaussianLocationScalePredictor {
            beta_mu: array![0.0],
            beta_noise: array![0.3],
            sigma_floor: floor,
            response_scale: 2.0,
            covariance: Some(array![[1.0, 0.0], [0.0, 0.4]]),
            link_wiggle: None,
        };
        let input = PredictInput {
            design: DesignMatrix::from(array![[1.0]]),
            offset: array![0.0],
            design_noise: Some(DesignMatrix::from(array![[1.0]])),
            offset_noise: None,
            auxiliary_scalar: None,
            auxiliary_matrix: None,
        };
        let integrated = predictor
            .predict_posterior_mean_noise_scale(&input)
            .expect("posterior-mean sigma")
            .expect("gaussian location-scale reports sigma");
        let expected = 2.0 * floor + (0.3_f64 + 0.2).exp();
        assert!((integrated[0] / expected - 1.0).abs() < 1e-14);
        predictor.covariance = None;
        match predictor.predict_posterior_mean_noise_scale(&input) {
            Err(EstimationError::InvalidInput(reason)) => {
                assert!(reason.contains("no coefficient covariance"), "{reason}")
            }
            other => panic!("posterior-mean sigma without covariance must be refused: {other:?}"),
        }
    }

    #[test]
    fn gaussian_location_scale_eta_se_pads_scale_block_without_wiggle() {
        let predictor = GaussianLocationScalePredictor {
            beta_mu: array![0.5],
            beta_noise: array![0.1],
            sigma_floor: 0.01,
            response_scale: 1.0,
            covariance: Some(array![[4.0, 0.0], [0.0, 9.0]]),
            link_wiggle: None,
        };
        let fit = gaussian_location_scale_fit_with_covariance(
            array![0.5],
            array![0.1],
            array![[4.0, 0.0], [0.0, 9.0]],
        );
        let input = PredictInput {
            design: DesignMatrix::from(array![[1.0]]),
            offset: array![0.0],
            design_noise: Some(DesignMatrix::from(array![[1.0]])),
            offset_noise: None,
            auxiliary_scalar: None,
            auxiliary_matrix: None,
        };

        let out = predictor
            .predict_posterior_mean(&input, &fit, &PosteriorMeanOptions::point_only())
            .expect("gaussian location-scale posterior mean");
        assert!((out.eta_standard_error[0] - 2.0).abs() <= 1e-12);
    }

    #[test]
    fn gaussian_location_scale_corrected_covariance_is_exact_for_fixed_outer_problem() {
        let predictor = GaussianLocationScalePredictor {
            beta_mu: array![0.0],
            beta_noise: array![0.0],
            sigma_floor: 0.01,
            response_scale: 1.0,
            covariance: Some(array![[1.0, 0.0], [0.0, 0.0]]),
            link_wiggle: None,
        };
        let input = PredictInput {
            design: DesignMatrix::from(array![[1.0]]),
            offset: array![0.0],
            design_noise: Some(DesignMatrix::from(array![[1.0]])),
            offset_noise: None,
            auxiliary_scalar: None,
            auxiliary_matrix: None,
        };
        let options = PredictUncertaintyOptions {
            covariance_mode: InferenceCovarianceMode::SmoothingCorrected,
            includeobservation_interval: false,
            ..PredictUncertaintyOptions::default()
        };
        let corrected_fit = gaussian_location_scale_fit_with_covariance_and_corrected(
            array![0.0],
            array![0.0],
            array![[1.0, 0.0], [0.0, 0.0]],
            Some(array![[9.0, 0.0], [0.0, 0.0]]),
        );

        let out = predictor
            .predict_full_uncertainty(&input, &corrected_fit, &options)
            .expect("required corrected covariance should be available");
        assert!((out.eta_standard_error[0] - 3.0).abs() <= 1e-12);
        assert_eq!(
            out.covariance_source,
            InferenceCovarianceMode::SmoothingCorrected
        );

        // No smoothing coordinate exists in this helper fit, hence there is no
        // rho uncertainty to correct. The conditional matrix is already Vp
        // exactly and remains usable without a duplicated corrected matrix.
        let fixed_outer_fit = gaussian_location_scale_fit_with_covariance(
            array![0.0],
            array![0.0],
            array![[1.0, 0.0], [0.0, 0.0]],
        );
        let fixed_outer = predictor
            .predict_full_uncertainty(&input, &fixed_outer_fit, &options)
            .expect("zero-dimensional smoothing correction is exactly available");
        assert!(
            (fixed_outer.eta_standard_error[0] - 1.0).abs() <= 1e-12,
            "Vp must equal Vb when Var(rho) has dimension zero"
        );
        assert_eq!(
            fixed_outer.covariance_source,
            InferenceCovarianceMode::SmoothingCorrected
        );
    }

    /// #4326: the observation band's integrated noise `E[σ²]` must be taken
    /// under the same covariance as its `Var(μ̂)` term. With a smoothing-
    /// corrected Scale variance (0.5) larger than the predictor's stored
    /// conditional one (0.1), both the full-uncertainty and the posterior-mean
    /// SmoothingCorrected bands must read `v = 0.5`, i.e. the half-width is
    /// `z·√(SE² + f² + 2f·e^{m+v/2} + e^{2m+2v})` at `m = 0`, `SE = 1`.
    #[test]
    fn gaussian_location_scale_observation_noise_follows_the_band_covariance_4326() {
        let conditional = array![[1.0, 0.0], [0.0, 0.1]];
        let corrected = array![[1.0, 0.0], [0.0, 0.5]];
        let predictor = GaussianLocationScalePredictor {
            beta_mu: array![0.0],
            beta_noise: array![0.0],
            sigma_floor: 0.01,
            response_scale: 1.0,
            covariance: Some(conditional.clone()),
            link_wiggle: None,
        };
        let input = PredictInput {
            design: DesignMatrix::from(array![[1.0]]),
            offset: array![0.0],
            design_noise: Some(DesignMatrix::from(array![[1.0]])),
            offset_noise: None,
            auxiliary_scalar: None,
            auxiliary_matrix: None,
        };
        let fit = gaussian_location_scale_fit_with_covariance_and_corrected(
            array![0.0],
            array![0.0],
            conditional,
            Some(corrected),
        );
        let floor = predictor.sigma_floor * predictor.response_scale;
        let expected_half_over_z = |v: f64| {
            let noise_sq = floor * floor + 2.0 * floor * (0.5 * v).exp() + (2.0 * v).exp();
            (1.0 + noise_sq).sqrt()
        };

        let full = |mode| {
            let options = PredictUncertaintyOptions {
                covariance_mode: mode,
                includeobservation_interval: true,
                ..PredictUncertaintyOptions::default()
            };
            let out = predictor
                .predict_full_uncertainty(&input, &fit, &options)
                .expect("gaussian location-scale full uncertainty");
            assert!((out.eta_standard_error[0] - 1.0).abs() <= 1e-12);
            let z = (out.eta_upper[0] - out.eta[0]) / out.eta_standard_error[0];
            let upper = out.observation_upper.expect("observation band")[0];
            (upper - out.mean[0]) / z
        };
        let full_corrected = full(InferenceCovarianceMode::SmoothingCorrected);
        let full_conditional = full(InferenceCovarianceMode::Conditional);
        assert!(
            (full_corrected - expected_half_over_z(0.5)).abs() <= 1e-12,
            "SmoothingCorrected band must integrate σ under the corrected Scale variance: \
             got {full_corrected}, want {}",
            expected_half_over_z(0.5)
        );
        assert!((full_conditional - expected_half_over_z(0.1)).abs() <= 1e-12);
        assert!(full_corrected > full_conditional);

        let posterior = |mode| {
            let options = PosteriorMeanOptions {
                confidence_level: Some(0.95),
                covariance_mode: mode,
                include_observation_interval: true,
                extrapolation_variance: None,
                observation_prior_weights: None,
            };
            let out = predictor
                .predict_posterior_mean(&input, &fit, &options)
                .expect("gaussian location-scale posterior mean");
            let mean_se = out.mean_standard_error.expect("mean SE")[0];
            assert!((mean_se - 1.0).abs() <= 1e-12);
            let z = (out.mean_upper.expect("mean band")[0] - out.mean[0]) / mean_se;
            let upper = out.observation_upper.expect("observation band")[0];
            (upper - out.mean[0]) / z
        };
        let posterior_corrected = posterior(InferenceCovarianceMode::SmoothingCorrected);
        let posterior_conditional = posterior(InferenceCovarianceMode::Conditional);
        assert!(
            (posterior_corrected - expected_half_over_z(0.5)).abs() <= 1e-12,
            "posterior-mean SmoothingCorrected band must integrate σ under the corrected \
             Scale variance: got {posterior_corrected}, want {}",
            expected_half_over_z(0.5)
        );
        assert!((posterior_conditional - expected_half_over_z(0.1)).abs() <= 1e-12);
    }

    #[test]
    fn survival_eta_se_pads_log_sigma_block() {
        let predictor = SurvivalPredictor {
            beta_threshold: array![0.5],
            beta_log_sigma: array![0.0],
            inverse_link: InverseLink::Standard(StandardLink::Probit),
            covariance: Some(array![[9.0, 0.0], [0.0, 16.0]]),
        };
        let input = PredictInput {
            design: DesignMatrix::from(array![[1.0]]),
            offset: array![0.0],
            design_noise: Some(DesignMatrix::from(array![[1.0]])),
            offset_noise: Some(array![0.0]),
            auxiliary_scalar: None,
            auxiliary_matrix: None,
        };

        let out = predictor
            .predict_with_uncertainty(&input)
            .expect("survival uncertainty");
        let eta_se = out.eta_se.expect("eta_se should be present");
        assert!((eta_se[0] - 3.0).abs() <= 1e-12);
    }

    #[test]
    fn survival_predictor_cloglog_point_and_se_use_upper_tail_at_q0() {
        let predictor = SurvivalPredictor {
            beta_threshold: array![-1.0],
            beta_log_sigma: array![0.0],
            inverse_link: InverseLink::Standard(StandardLink::CLogLog),
            covariance: Some(array![[4.0, 0.0], [0.0, 0.0]]),
        };
        let input = PredictInput {
            design: DesignMatrix::from(array![[1.0]]),
            offset: array![0.0],
            design_noise: Some(DesignMatrix::from(array![[1.0]])),
            offset_noise: Some(array![0.0]),
            auxiliary_scalar: None,
            auxiliary_matrix: None,
        };

        let out = predictor
            .predict_with_uncertainty(&input)
            .expect("cloglog survival prediction");
        let q0 = 1.0_f64;
        let expected_survival = (-(q0.exp())).exp();
        let expected_mean_se = 2.0 * (q0 - q0.exp()).exp();

        assert!((out.mean[0] - expected_survival).abs() <= 1e-12);
        assert!(
            (out.mean_se.expect("mean_se should be present")[0] - expected_mean_se).abs() <= 1e-12
        );
    }

    #[test]
    fn survival_predictor_cloglog_posterior_mean_zero_covariance_matches_point_prediction() {
        let predictor = SurvivalPredictor {
            beta_threshold: array![-1.0],
            beta_log_sigma: array![0.0],
            inverse_link: InverseLink::Standard(StandardLink::CLogLog),
            covariance: Some(Array2::zeros((2, 2))),
        };
        let fit = survival_fit_with_covariance(array![-1.0], array![0.0], Array2::zeros((2, 2)));
        let input = PredictInput {
            design: DesignMatrix::from(array![[1.0]]),
            offset: array![0.0],
            design_noise: Some(DesignMatrix::from(array![[1.0]])),
            offset_noise: Some(array![0.0]),
            auxiliary_scalar: None,
            auxiliary_matrix: None,
        };

        let point = predictor
            .predict_plugin_response(&input)
            .expect("cloglog survival point prediction");
        let posterior = predictor
            .predict_posterior_mean(&input, &fit, &PosteriorMeanOptions::point_only())
            .expect("cloglog survival posterior mean");

        assert!((posterior.mean[0] - point.mean[0]).abs() <= 1e-12);
    }

    fn saved_survival_location_scale_model(link: Option<InverseLink>) -> FittedModel {
        use gam_models::inference::model::{FittedModelPayload, ModelKind};
        let mut payload = FittedModelPayload::new(
            "Surv(t0, t1, event) ~ 1".to_string(),
            ModelKind::Survival,
            FittedFamily::Survival {
                likelihood: gam_problem::LikelihoodSpec::royston_parmar(),
                survival_likelihood: Some("location-scale".to_string()),
                survival_distribution: None,
                frailty: gam_models::survival::lognormal_kernel::FrailtySpec::None,
            },
            "survival".to_string(),
        );
        payload.fit_result = Some(survival_fit_with_covariance(
            array![-1.0],
            array![0.0],
            Array2::zeros((2, 2)),
        ));
        payload.link = link;
        FittedModel::from_payload(payload)
    }

    fn saved_standard_predictor_fixture(fit: Option<UnifiedFitResult>) -> FittedModel {
        use gam_models::inference::model::{FittedModelPayload, ModelKind};
        let mut payload = FittedModelPayload::new(
            "y ~ 1".to_string(), ModelKind::Standard,
            FittedFamily::Standard {
                likelihood: gam_problem::LikelihoodSpec::gaussian_identity(),
                link: Some(StandardLink::Identity),
                latent_cloglog_state: None, mixture_state: None, sas_state: None,
            },
            "gaussian".to_string(),
        );
        payload.fit_result = fit;
        FittedModel::from_payload(payload)
    }

    fn predictor_failure(model: &FittedModel) -> String {
        match model.predictor() {
            Ok(_) => panic!("malformed saved state must not construct a predictor"),
            Err(reason) => reason,
        }
    }

    pub(super) fn saved_gaussian_predictor_fixture(scale: Option<f64>) -> FittedModel {
        use gam_models::inference::model::{FittedModelPayload, ModelKind};
        let mut fit = survival_fit_with_covariance(array![2.0], array![0.0], Array2::zeros((2, 2)));
        fit.blocks[0].role = BlockRole::Location;
        let mut payload = FittedModelPayload::new(
            "y ~ 1".to_string(), ModelKind::LocationScale,
            FittedFamily::LocationScale {
                likelihood: gam_problem::LikelihoodSpec::gaussian_identity(), base_link: None,
            },
            "gaussian-location-scale".to_string(),
        );
        payload.fit_result = Some(fit);
        payload.gaussian_sigma_floor = Some(0.01);
        payload.gaussian_response_scale = scale;
        FittedModel::from_payload(payload)
    }

    #[test]
    fn saved_predictor_requires_the_fitted_gaussian_response_scale() {
        for scale in [None, Some(0.0), Some(-1.0), Some(f64::NAN), Some(f64::INFINITY)] {
            let reason = predictor_failure(&saved_gaussian_predictor_fixture(scale));
            assert!(reason.contains("response standardization scale"), "{reason}");
        }
        saved_gaussian_predictor_fixture(Some(3.0)).predictor().expect("explicit fitted response scale");
    }

    #[test]
    fn saved_predictor_preserves_missing_fit_and_link_reasons() {
        let reason = predictor_failure(&saved_standard_predictor_fixture(None));
        assert!(reason.contains("saved fit result"), "{reason}");
        let reason = predictor_failure(&saved_survival_location_scale_model(None));
        assert!(reason.contains("saved fitted link"), "{reason}");
    }

    #[test]
    fn saved_predictor_rejects_malformed_unified_blocks_without_beta_substitution() {
        let mut fit = test_fit_with_covariance(array![2.0], array![[0.25]]);
        fit.blocks.clear();
        // The flattened beta is still usable, which used to hide this invalid
        // block layout when StandardPredictor::from_unified refused it.
        assert_eq!(fit.beta, array![2.0]);
        let reason = predictor_failure(&saved_standard_predictor_fixture(Some(fit)));
        assert!(reason.contains("StandardPredictor only supports single-block"), "{reason}");
    }

    #[test]
    fn saved_predictor_valid_standard_model_keeps_its_prediction() {
        let fit = test_fit_with_covariance(array![2.0], array![[0.25]]);
        let model = saved_standard_predictor_fixture(Some(fit));
        let predictor = model.predictor().expect("valid standard predictor");
        let input = PredictInput {
            design: DesignMatrix::from(array![[1.0], [3.0]]), offset: array![0.5, -0.5],
            design_noise: None, offset_noise: None, auxiliary_scalar: None, auxiliary_matrix: None,
        };
        let prediction = predictor.predict_plugin_response(&input).unwrap();
        assert_eq!(prediction.mean, array![2.5, 5.5]);
    }

    #[test]
    fn saved_survival_predictor_uses_the_saved_fitted_link_not_probit() {
        let input = PredictInput {
            design: DesignMatrix::from(array![[1.0]]),
            offset: array![0.0],
            design_noise: Some(DesignMatrix::from(array![[1.0]])),
            offset_noise: Some(array![0.0]),
            auxiliary_scalar: None,
            auxiliary_matrix: None,
        };
        let model =
            saved_survival_location_scale_model(Some(InverseLink::Standard(StandardLink::CLogLog)));
        assert_eq!(model.predict_model_class(), PredictModelClass::Survival);
        let point = model
            .predictor()
            .expect("saved survival location-scale predictor")
            .predict_plugin_response(&input)
            .expect("saved survival point prediction");
        // q0 = -eta_threshold * exp(-eta_log_sigma) = 1; cloglog S(q0) = exp(-e^q0).
        let expected_cloglog = (-(1.0_f64.exp())).exp();
        let probit = 1.0 - normal_cdf(1.0);
        assert!((point.mean[0] - expected_cloglog).abs() <= 1e-12);
        assert!((point.mean[0] - probit).abs() > 1e-3);

        assert!(
            saved_survival_location_scale_model(None)
                .predictor()
                .is_err(),
            "a survival payload without its fitted link must not predict on a substitute link"
        );
    }

    #[test]
    fn survival_predictor_zero_threshold_with_tiny_sigma_stays_finite() {
        let predictor = SurvivalPredictor {
            beta_threshold: array![0.0],
            beta_log_sigma: array![0.0],
            inverse_link: InverseLink::Standard(StandardLink::CLogLog),
            covariance: None,
        };
        let input = PredictInput {
            design: DesignMatrix::from(array![[1.0]]),
            offset: array![0.0],
            design_noise: Some(DesignMatrix::from(array![[1.0]])),
            offset_noise: Some(array![-1000.0]),
            auxiliary_scalar: None,
            auxiliary_matrix: None,
        };

        let point = predictor
            .predict_plugin_response(&input)
            .expect("cloglog survival point prediction");
        let expected = (-1.0_f64).exp();

        assert!(point.mean[0].is_finite());
        assert!((point.mean[0] - expected).abs() <= 1e-12);
    }

    // ─── prediction fixtures ──────────────────────────────────────────────

    fn posterior_band_fixture(beta: Array1<f64>, covariance: Array2<f64>) -> UnifiedFitResult {
        use gam_solve::model_types::FitInference;
        let p = beta.len();
        let inf = FitInference {
            // No penalty in this fixture (lambdas empty), so leave edf_by_block
            // empty to satisfy the EDF/lambdas count invariant.
            edf_by_block: vec![],
            penalty_block_trace: vec![],
            edf_rank_bound: Vec::new(),
            edf_total: p as f64,
            smoothing_correction: None,
            smoothing_correction_method: None,
            smoothing_correction_first_order: None,
            smoothing_correction_method_first_order: None,
            smoothing_correction_absence: None,
            penalized_hessian: Array2::<f64>::eye(p).into(),
            reparam_qs: None,
            dispersion: gam_problem::Dispersion::UNIT,
            factorized_standard_errors: None,
            smoothing_correction_factorized: None,
            beta_covariance_frequentist: None,
            coefficient_influence: None,
            weighted_gram: None,
            identified_subspace: None,
            working_residual: None,
        };
        UnifiedFitResult::try_from_parts(UnifiedFitResultParts {
            blocks: vec![FittedBlock {
                beta: beta.clone(),
                role: BlockRole::Mean,
                edf: p as f64,
                lambdas: Array1::zeros(0),
            }],
            training_sample_size: 16,
            training_response_fingerprint: None,
            log_lambdas: Array1::zeros(0),
            lambdas: Array1::zeros(0),
            likelihood_family: Some(gam_problem::LikelihoodSpec::gaussian_identity()),
            likelihood_scale: gam_problem::LikelihoodScaleMetadata::ProfiledGaussian,
            log_likelihood_normalization: gam_problem::LogLikelihoodNormalization::Full,
            log_likelihood: 0.0,
            deviance: 0.0,
            reml_score: Some(0.0),
            stable_penalty_term: 0.0,
            penalized_objective: Some(0.0),
            used_device: false,
            outer_iterations: 0,
            outer_converged: true,
            outer_gradient_norm: None,
            standard_deviation: 1.0,
            covariance_conditional: Some(covariance),
            covariance_corrected: None,
            inference: Some(inf),
            fitted_link: FittedLinkState::Standard(Some(StandardLink::Identity)),
            geometry: None,
            block_states: Vec::new(),
            pirls_status: PirlsStatus::Converged,
            max_abs_eta: 0.0,
            constraint_kkt: None,
            artifacts: FitArtifacts {
                pirls: None,
                ..Default::default()
            },
            inner_cycles: 0,
        })
        .expect("prediction fixture carries fixed-outer convergence evidence")
    }

    #[test]
    fn test_posterior_mean_eta_is_uncorrected_plugin_for_curved_link() {
        // Poisson log link (curved inverse link → uses_posterior_mean == true).
        let spec = gam_problem::LikelihoodSpec::poisson_log();
        let strategy = strategy_for_spec(&spec);

        let beta = array![0.5_f64, -0.3, 0.8];
        let x = array![
            [1.0_f64, 0.5, -0.2],
            [1.0, -0.3, 0.6],
            [1.0, 0.9, 0.1],
            [1.0, -0.7, -0.5],
        ];
        let offset = array![0.0_f64, 0.0, 0.0, 0.0];
        // Posterior-mean integration needs a coefficient covariance backend;
        // identity covariance keeps se_eta finite and the eta itself is
        // covariance-independent (eta = Xβ + offset).
        let cov = Array2::<f64>::eye(3);
        let backend = PredictionCovarianceBackend::from_dense(cov.view());

        // The canonical no-bc entry (the one the fix routes through): η == Xβ̂.
        let pred = predict_gam_posterior_mean_from_backend(
            x.clone().into(),
            beta.view(),
            offset.view(),
            &backend,
            &strategy,
            "test posterior mean uncorrected",
        )
        .expect("posterior-mean predict (no bc)");
        let eta_plugin = x.dot(&beta);
        for i in 0..eta_plugin.len() {
            let d = (pred.eta[i] - eta_plugin[i]).abs();
            assert!(
                d < 1e-12,
                "#1602: posterior-mean η must equal the uncorrected plug-in Xβ̂: \
                 η[{i}]={} expected={} Δ={}",
                pred.eta[i],
                eta_plugin[i],
                d
            );
        }
    }

    /// Build a minimal Gaussian-identity fit (intercept-only design) with a
    /// non-zero variance on β so prediction returns a non-degenerate
    /// interval. Used to feed corrections without coupling to a fitter.
    fn profiled_gaussian_fixture() -> (UnifiedFitResult, Array2<f64>, Array1<f64>, Array1<f64>) {
        let beta = array![1.0];
        let cov = array![[0.25_f64]];
        let fit = posterior_band_fixture(beta.clone(), cov.clone());
        // Single batch row with x=1 (intercept).
        let x = array![[1.0_f64]];
        let offset = array![0.0_f64];
        (fit, x, beta, offset)
    }

    fn conditional_eta_options() -> PredictUncertaintyOptions {
        PredictUncertaintyOptions {
            confidence_level: 0.95,
            covariance_mode: InferenceCovarianceMode::Conditional,
            includeobservation_interval: false,
            ..PredictUncertaintyOptions::default()
        }
    }

    #[test]
    fn eta_interval_is_reference_quantile_times_standard_error() {
        // The η interval is exactly `η̂ ± q·SE`; no heuristic inflation or
        // skew split enters the hot path (#3517).
        let (fit, x, beta, offset) = profiled_gaussian_fixture();
        let opts = conditional_eta_options();
        let pred = predict_gamwith_uncertainty(
            x.view(),
            beta.view(),
            offset.view(),
            gam_problem::LikelihoodSpec::gaussian_identity(),
            &fit,
            &opts,
        )
        .expect("prediction baseline");

        // The uncorrected interval is `η̂ ± q·SE` with `q` the fit's own
        // reference quantile (Student-t on n − edf for this profiled-scale
        // fixture; pinned numerically in the test below).
        let z = IntervalReference::of_fit(&fit)
            .and_then(|reference| reference.central_multiplier(0.95))
            .unwrap();
        let expected_se = (0.25_f64).sqrt();
        assert!((pred.eta_standard_error[0] - expected_se).abs() <= 1e-12);
        let expected_lower = 1.0 - z * expected_se;
        let expected_upper = 1.0 + z * expected_se;
        assert!(
            (pred.eta_lower[0] - expected_lower).abs() <= 1e-12,
            "baseline lower drifted: got {}, expected {}",
            pred.eta_lower[0],
            expected_lower
        );
        assert!(
            (pred.eta_upper[0] - expected_upper).abs() <= 1e-12,
            "baseline upper drifted: got {}, expected {}",
            pred.eta_upper[0],
            expected_upper
        );
    }

    /// A bound out of reach is no information. Such a fit took the normal quantile where the free
    /// one takes Student's: 12 % too narrow on the ten residual degrees of freedom here.
    #[test]
    fn a_bound_out_of_reach_keeps_the_interval_of_the_free_fit() {
        use gam_models::fit_orchestration::{FitConfig, FitResult, fit_from_formula};
        let noise = [0.3, -0.2, 0.1, 0.4, -0.5, 0.2, -0.1, -0.3, 0.5, 0.0, -0.4, 0.1];
        let records = (0..12)
            .map(|row| {
                let x = row as f64 / 11.0;
                vec![(x + noise[row]).to_string(), x.to_string()].into()
            })
            .collect();
        let columns = ["y", "x"].map(String::from).to_vec();
        let data = gam_data::encode_recordswith_inferred_schema(columns, records)
            .expect("encode twelve rows");
        let config = FitConfig { family: Some("gaussian".to_string()), ..FitConfig::default() };
        let options = PredictUncertaintyOptions {
            confidence_level: 0.95,
            covariance_mode: InferenceCovarianceMode::Conditional,
            includeobservation_interval: false,
            ..PredictUncertaintyOptions::default()
        };
        let [free, bounded] = ["", "min=-100, max=100, "].map(|bounds| {
            let formula = format!("y ~ linear(x, {bounds}double_penalty=false)");
            let Ok(FitResult::Standard(fitted)) = fit_from_formula(&formula, &data, &config) else {
                panic!("`{formula}` is a standard Gaussian fit");
            };
            let fit = &fitted.fit;
            let geometry = fit.geometry.as_ref();
            assert_eq!(
                geometry.is_some_and(|geometry| geometry.constrained_posterior.is_some()),
                !bounds.is_empty(),
            );
            let family = fit.likelihood_family.clone().expect("the fit names its family");
            let offset = Array1::zeros(12);
            let design = fitted.design.design.clone();
            predict_gamwith_uncertainty(design, fit.beta.view(), offset.view(), family, fit, &options)
                .expect("an interval at the fitted rows")
        });
        for (free, bounded) in [
            (&free.mean_lower, &bounded.mean_lower),
            (&free.mean_upper, &bounded.mean_upper),
        ] {
            for (free, bounded) in free.iter().zip(bounded) {
                assert!((free - bounded).abs() < 1e-8, "free {free}, bounded {bounded}");
            }
        }
    }

    #[test]
    fn estimated_scale_interval_multiplier_is_student_t_on_residual_df() {
        // The fixture profiles the Gaussian scale σ̂² from n = 16 rows with
        // edf = 1, so the interval pivot is Student-t on ν = n − edf = 15, not
        // standard normal. A known scale on the same fit keeps Φ.
        let (fit, x, beta, offset) = profiled_gaussian_fixture();
        assert_eq!(fit.wald_residual_degrees_of_freedom(), Some(15.0));
        let reference = IntervalReference::of_fit(&fit).expect("estimated-scale reference");
        assert_eq!(
            reference,
            IntervalReference::StudentT {
                degrees_of_freedom: 15.0
            }
        );
        // t_{15}(0.975), independent high-precision reference.
        let t15 = 2.131449545559776_f64;
        let multiplier = reference.central_multiplier(0.95).expect("multiplier");
        assert!(
            (multiplier - t15).abs() <= 1e-13 * t15,
            "multiplier {multiplier} != t_15(0.975) = {t15}"
        );
        let se = 0.25_f64.sqrt();
        let pred = predict_gamwith_uncertainty(
            x.view(),
            beta.view(),
            offset.view(),
            gam_problem::LikelihoodSpec::gaussian_identity(),
            &fit,
            &conditional_eta_options(),
        )
        .expect("estimated-scale prediction");
        for (tag, half_width) in [
            ("lower", 1.0 - pred.eta_lower[0]),
            ("upper", pred.eta_upper[0] - 1.0),
        ] {
            assert!(
                (half_width - t15 * se).abs() <= 1e-12,
                "{tag} half-width {half_width} != t_15·SE = {}",
                t15 * se
            );
        }

        let mut known = fit.clone();
        known.likelihood_scale = gam_problem::LikelihoodScaleMetadata::FixedDispersion { phi: 1.0 };
        assert_eq!(
            IntervalReference::of_fit(&known).expect("known-scale reference"),
            IntervalReference::Normal
        );
        let z = standard_normal_quantile(0.975).unwrap();
        let pred = predict_gamwith_uncertainty(
            x.view(),
            beta.view(),
            offset.view(),
            gam_problem::LikelihoodSpec::gaussian_identity(),
            &known,
            &conditional_eta_options(),
        )
        .expect("known-scale prediction");
        assert!((pred.eta_upper[0] - 1.0 - z * se).abs() <= 1e-12);
        assert!((1.0 - pred.eta_lower[0] - z * se).abs() <= 1e-12);
    }

    #[test]
    fn estimated_scale_without_residual_df_has_no_interval_reference() {
        // edf = n leaves no residual degrees of freedom to estimate φ from: the
        // t reference is undefined and must be reported, never read as Φ.
        let mut fit = posterior_band_fixture(array![1.0], array![[0.25]]);
        fit.inference.as_mut().expect("fixture inference").edf_total = 16.0;
        assert_eq!(fit.wald_residual_degrees_of_freedom(), None);
        expect_estimation_error(
            IntervalReference::of_fit(&fit),
            "estimated scale without residual df must be an error",
        );
    }

    #[test]
    fn modeled_noise_block_keeps_normal_interval_reference() {
        // Gaussian location-scale: σ(x) is a posterior block, not a profiled
        // scalar φ̂, so even under the Gaussian scale tag the pivot is Φ.
        let fit = gaussian_location_scale_fit_with_covariance(
            array![0.0],
            array![0.0],
            array![[1.0, 0.0], [0.0, 1.0]],
        );
        assert!(fit.likelihood_scale.wald_scale_is_estimated());
        assert_eq!(
            IntervalReference::of_fit(&fit).expect("location-scale reference"),
            IntervalReference::Normal
        );
    }

    #[test]
    fn posterior_mean_backend_mismatch_is_a_typed_error_not_a_plugin_fallback() {
        // The stored 2x2 covariance cannot serve a 3-dimensional posterior-mean
        // integral: the mismatch must surface as a typed error naming the
        // rejected source, never degrade to a plug-in point prediction.
        let fit = test_fit_with_covariance(array![1.0, 2.0], Array2::eye(2));
        let err = expect_estimation_error(
            require_posterior_mean_backend(&fit, None, 3, "test posterior mean"),
            "mismatched covariance must be a typed error",
        );
        let message = err.to_string();
        assert!(
            message.contains("rejected") && message.contains("2x2"),
            "error must carry the rejected source diagnosis, got: {message}"
        );

        // A matching covariance is accepted.
        let backend = require_posterior_mean_backend(&fit, None, 2, "test posterior mean")
            .expect("matching covariance must be accepted");
        assert_eq!(backend.nrows(), 2);

        let mut missing_fit = test_fit_with_covariance(array![1.0, 2.0], Array2::eye(2));
        missing_fit.covariance_conditional = None;
        let missing_error = expect_estimation_error(
            require_posterior_mean_backend(
                &missing_fit,
                None,
                2,
                "test posterior mean without covariance",
            ),
            "missing covariance and Hessian must be a typed error",
        );
        assert!(
            missing_error
                .to_string()
                .contains("requires a coefficient covariance or penalized Hessian")
        );
    }

    #[test]
    fn standard_posterior_mean_missing_covariance_is_an_end_to_end_error() {
        let mut fit = test_fit_with_covariance(array![0.0], Array2::eye(1));
        fit.covariance_conditional = None;
        let predictor = StandardPredictor {
            beta: array![0.0],
            family: LikelihoodSpec::poisson_log(),
            link_kind: None,
            covariance: None,
            link_wiggle: None,
        };
        let input = PredictInput {
            design: DesignMatrix::from(array![[1.0]]),
            offset: array![0.0],
            design_noise: None,
            offset_noise: None,
            auxiliary_scalar: None,
            auxiliary_matrix: None,
        };
        let error = expect_estimation_error(
            predictor.predict_posterior_mean(&input, &fit, &PosteriorMeanOptions::point_only()),
            "standard posterior mean must not degrade to its plug-in point",
        );
        assert!(
            error
                .to_string()
                .contains("requires a coefficient covariance or penalized Hessian")
        );
    }

    /// gam#2985: a fit that withheld its covariance still ships its penalized
    /// Hessian. Asked for intervals, it answers with its typed reason in both
    /// covariance modes, never with a matrix; the same fit without the record is
    /// served from that Hessian, so the refusal is the record's.
    #[test]
    fn a_withheld_covariance_refuses_intervals_with_its_reason_2985() {
        let mut fit = posterior_band_fixture(array![0.5, -0.3], Array2::eye(2));
        fit.covariance_conditional = None;
        let (control, _) = selected_uncertainty_backend(
            &fit,
            2,
            InferenceCovarianceMode::Conditional,
            "interval without a record",
        )
        .expect("without a record the penalized Hessian serves the interval");
        assert_eq!(control.nrows(), 2);
        fit.artifacts.covariance_declined = Some(
            gam_solve::model_types::CovarianceDeclined::
                BmsGeneratedRegressorResidualRepairChannelUnavailable {
                    unavailable_channel: "the pin's missing channel".to_string(),
                },
        );
        for mode in [
            InferenceCovarianceMode::Conditional,
            InferenceCovarianceMode::SmoothingCorrected,
        ] {
            let error = expect_estimation_error(
                selected_uncertainty_backend(&fit, 2, mode, "withheld interval"),
                "a withheld covariance must not serve an interval",
            );
            let message = error.to_string();
            assert!(
                message.contains("withheld interval")
                    && message.contains("gam#2985")
                    && message.contains("the pin's missing channel"),
                "the refusal carries the fit's reason ({mode:?}): {message}"
            );
        }
    }

    /// gam#3957: a weighted Gaussian fit with a curved link reports the
    /// posterior mean, and its observation band carries `σ̂²/w_i` exactly as the
    /// identity-link band does (#2077). Three rows share one design row, hence
    /// one `Var(μ)` and one multiplier `z`, so with weights 1, 2, 4 the squared
    /// half-widths `z²(σ̂²/w + Var(μ))` satisfy
    /// `(h₁² − h₂²)/(h₁² − h₄²) = (1 − 1/2)/(1 − 1/4) = 2/3` whatever `z`, `σ̂`
    /// and `Var(μ)` are. A weight-blind band makes the three rows equal. A weight
    /// with no finite observation variance is refused, never read as `w = 1`.
    #[test]
    fn a_curved_link_weighted_gaussian_band_carries_the_prior_weights_3957() {
        let beta = array![0.4, -0.3];
        let mut fit = posterior_band_fixture(beta.clone(), Array2::eye(2) * 0.01);
        fit.fitted_link = FittedLinkState::Standard(None);
        let predictor = StandardPredictor {
            beta,
            family: LikelihoodSpec::new(
                ResponseFamily::Gaussian,
                InverseLink::Standard(StandardLink::Log),
            ),
            link_kind: None,
            covariance: None,
            link_wiggle: None,
        };
        let input = PredictInput {
            design: DesignMatrix::from(array![[1.0, 0.5], [1.0, 0.5], [1.0, 0.5]]),
            offset: Array1::zeros(3),
            design_noise: None,
            offset_noise: None,
            auxiliary_scalar: None,
            auxiliary_matrix: None,
        };
        let resolve = |weights: Option<Array1<f64>>| {
            let request = crate::interval_policy::PredictionRequest {
                interval: Some(0.95),
                covariance_mode: InferenceCovarianceMode::Conditional,
                observation_interval: true,
                observation_prior_weights: weights,
                extrapolation_variance: None,
            };
            crate::interval_policy::resolve_prediction_request(
                &predictor, &input, &fit, true, &request,
            )
        };
        let band = |weights: Option<Array1<f64>>| {
            let columns = resolve(weights).expect("a curved-link Gaussian observation band");
            assert!(
                columns.posterior_mean.is_some(),
                "fixture: a log-link Gaussian reports the posterior mean"
            );
            let lower = columns.observation_lower.expect("observation lower edge");
            let upper = columns.observation_upper.expect("observation upper edge");
            Array1::from_iter((0..3).map(|row| (0.5 * (upper[row] - lower[row])).powi(2)))
        };
        let weighted = band(Some(array![1.0, 2.0, 4.0]));
        let ratio = (weighted[0] - weighted[1]) / (weighted[0] - weighted[2]);
        assert!(
            (ratio - 2.0 / 3.0).abs() <= 1e-10,
            "squared half-widths {weighted:?} must follow σ̂²/w: ratio {ratio} != 2/3"
        );
        let unweighted = band(None);
        assert!(
            (weighted[0] - unweighted[0]).abs() <= 1e-12 * unweighted[0],
            "a unit weight is the unweighted band: {} vs {}",
            weighted[0],
            unweighted[0]
        );
        for invalid in [0.0, f64::NAN, -1.0, f64::INFINITY] {
            let error = expect_estimation_error(
                resolve(Some(array![1.0, invalid, 4.0])),
                "a weight with no finite observation variance must be refused",
            );
            assert!(
                error.to_string().contains("prior weight[1]"),
                "the refusal names the row: {error}"
            );
        }
        let error = expect_estimation_error(
            resolve(Some(array![1.0, 2.0])),
            "weights that do not span the rows must be refused",
        );
        assert!(
            error.to_string().contains("does not match"),
            "the refusal names the mismatch: {error}"
        );
    }

    /// gam#3749: a fit whose constrained posterior moments were declined stores
    /// its optimizer mode, not a posterior mean, and a persisted dense `Vp` is
    /// no more that truncated law's covariance than `Vb` is. Every source —
    /// the dense corrected covariance included — refuses it, in both modes.
    #[test]
    fn a_declined_posterior_moment_refuses_every_covariance_source_3749() {
        use gam_solve::constrained_posterior::{
            ConePosteriorMomentDecline, ConePropernessEvidence, ConstrainedPosteriorGeometry,
        };
        let mut fit = smoothing_corrected_half_normal_fit(0.5);
        let (control, source) = selected_uncertainty_backend(
            &fit,
            1,
            InferenceCovarianceMode::SmoothingCorrected,
            "moment control",
        )
        .expect("a certified constrained fit serves its dense corrected covariance");
        assert_eq!(
            (control.nrows(), source),
            (1, InferenceCovarianceMode::SmoothingCorrected)
        );
        let geometry = fit.geometry.as_mut().expect("fit geometry");
        let constraints = geometry
            .constrained_posterior
            .as_ref()
            .expect("constrained geometry")
            .constraints
            .clone();
        geometry.constrained_posterior = Some(ConstrainedPosteriorGeometry::with_decline(
            constraints,
            array![0.0],
            ConePosteriorMomentDecline {
                ambient_precision_failure: "the pinned ambient precision".to_string(),
                properness: ConePropernessEvidence::CertificationFailed {
                    reason: "the pinned certificate".to_string(),
                },
                active_rows: Vec::new(),
                boundary_approximation_refusal: None,
            },
        ));
        assert!(fit.beta_covariance_corrected().is_some());
        for mode in [
            InferenceCovarianceMode::Conditional,
            InferenceCovarianceMode::SmoothingCorrected,
        ] {
            let message = expect_estimation_error(
                selected_uncertainty_backend(&fit, 1, mode, "declined moment interval"),
                "a declined posterior moment must not serve an interval",
            )
            .to_string();
            assert!(
                message.contains("declined moment interval")
                    && message.contains("requires posterior-mean coefficients"),
                "the refusal names the posterior-moment decline ({mode:?}): {message}"
            );
        }
    }

    /// gam#2985: a withheld fit's posterior-mean point is still the posterior
    /// mean, integrated over the penalized Hessian (the posterior conditional on
    /// the fitted latent law), and it says so in a typed note. It is not the
    /// plug-in: it carries the log-normal inflation `exp(se²/2)` that the
    /// plug-in lacks. A fit that published its covariance carries no note, and
    /// the withheld fit refuses the point's interval with its reason. This pins
    /// the dedicated standard engine; the generic driver's half is the test
    /// after this one.
    #[test]
    fn a_withheld_fit_predicts_the_conditional_posterior_mean_with_a_typed_note_2985() {
        let beta = array![0.4, -0.3];
        let mut published = posterior_band_fixture(beta.clone(), Array2::eye(2));
        published.fitted_link = FittedLinkState::Standard(None);
        let mut withheld = published.clone();
        withheld.covariance_conditional = None;
        let declined = gam_solve::model_types::CovarianceDeclined::
            BmsGeneratedRegressorResidualRepairChannelUnavailable {
                unavailable_channel: "the pin's missing channel".to_string(),
            };
        withheld.artifacts.covariance_declined = Some(declined.clone());
        let predictor = StandardPredictor {
            beta: beta.clone(),
            family: LikelihoodSpec::poisson_log(),
            link_kind: None,
            covariance: None,
            link_wiggle: None,
        };
        let design = array![[1.0, 0.5], [1.0, -1.2]];
        let input = PredictInput {
            design: DesignMatrix::from(design.clone()),
            offset: array![0.0, 0.0],
            design_noise: None,
            offset_noise: None,
            auxiliary_scalar: None,
            auxiliary_matrix: None,
        };
        let point = PosteriorMeanOptions::point_only();
        let with_level = PosteriorMeanOptions {
            confidence_level: Some(0.95),
            ..PosteriorMeanOptions::point_only()
        };
        let corrected = predictor
            .predict_posterior_mean(&input, &published, &point)
            .expect("a published fit predicts");
        assert_eq!(
            corrected.point_covariance_provenance, None,
            "a fit that published its covariance carries no note"
        );
        let conditional = predictor
            .predict_posterior_mean(&input, &withheld, &point)
            .expect("a withheld fit predicts its point");
        let note = conditional
            .point_covariance_provenance
            .as_ref()
            .expect("a withheld fit's point carries the note");
        assert_eq!(
            note,
            &PointCovarianceProvenance::ConditionalOnFittedLatentLaw {
                declined: declined.clone()
            }
        );
        let text = note.explain();
        assert!(
            text.contains("conditional on the fitted latent law")
                && text.contains("the pin's missing channel"),
            "the note names what the point is conditional on and why: {text}"
        );
        for (row, x) in design.rows().into_iter().enumerate() {
            let eta = x.dot(&beta);
            let variance = x.dot(&x);
            let expected = (eta + 0.5 * variance).exp();
            let got = conditional.mean[row];
            assert!(
                ((got - expected) / expected).abs() <= 1e-9,
                "row {row}: the conditional posterior mean {got} is exp(η + se²/2) = {expected}"
            );
            assert!(
                (got - eta.exp()).abs() > 0.1 * variance * eta.exp(),
                "row {row}: {got} must differ from the plug-in {} by the inflation",
                eta.exp()
            );
            assert!(
                ((got - corrected.mean[row]) / expected).abs() <= 1e-12,
                "row {row}: the Hessian here is the published covariance's inverse"
            );
        }
        let error = expect_estimation_error(
            predictor.predict_posterior_mean(&input, &withheld, &with_level),
            "a withheld fit must not attach an interval to its point",
        );
        assert!(
            error.to_string().contains("the pin's missing channel"),
            "the interval refusal carries the fit's reason: {error}"
        );
        // The presenter-facing columns (what the CLI and the FFI print) carry the
        // note for the withheld fit and none for the published one.
        let request = crate::interval_policy::PredictionRequest {
            interval: None,
            covariance_mode: InferenceCovarianceMode::Conditional,
            observation_interval: false,
            observation_prior_weights: None,
            extrapolation_variance: None,
        };
        let columns = |fit: &UnifiedFitResult| {
            crate::interval_policy::resolve_prediction_request(&predictor, &input, fit, true, &request)
                .expect("a point-only curved-link prediction resolves")
        };
        assert_eq!(
            columns(&withheld).point_covariance_provenance,
            Some(PointCovarianceProvenance::ConditionalOnFittedLatentLaw { declined })
        );
        assert_eq!(columns(&published).point_covariance_provenance, None);
    }

    /// gam#2985, the generic driver (Bernoulli marginal-slope, survival,
    /// location-scale): a withheld fit's posterior-mean point carries the typed
    /// note, a published fit's carries none, and the withheld fit refuses the
    /// point's interval with its reason.
    #[test]
    fn the_generic_driver_notes_a_withheld_point_and_refuses_its_interval_2985() {
        let published = posterior_band_fixture(array![0.0], Array2::eye(1));
        let mut withheld = published.clone();
        withheld.covariance_conditional = None;
        let declined = gam_solve::model_types::CovarianceDeclined::
            BmsGeneratedRegressorResidualRepairChannelUnavailable {
                unavailable_channel: "the pin's missing channel".to_string(),
            };
        withheld.artifacts.covariance_declined = Some(declined.clone());
        let input = PredictInput {
            design: DesignMatrix::from(Array2::<f64>::zeros((3, 1))),
            offset: Array1::zeros(3),
            design_noise: None,
            offset_noise: None,
            auxiliary_scalar: None,
            auxiliary_matrix: None,
        };
        let point = PosteriorMeanOptions::point_only();
        let transform = FixedRoystonParmarTransform;
        let own = predict_posterior_mean_generic(&transform, &input, &published, &point)
            .expect("a published fit predicts");
        assert_eq!(own.point_covariance_provenance, None);
        let conditional = predict_posterior_mean_generic(&transform, &input, &withheld, &point)
            .expect("a withheld fit predicts its point");
        assert_eq!(
            conditional.point_covariance_provenance,
            Some(PointCovarianceProvenance::ConditionalOnFittedLatentLaw { declined })
        );
        assert_eq!(conditional.mean, own.mean, "the note does not move the point");
        let error = expect_estimation_error(
            predict_posterior_mean_generic(
                &transform,
                &input,
                &withheld,
                &PosteriorMeanOptions {
                    confidence_level: Some(0.95),
                    ..PosteriorMeanOptions::point_only()
                },
            ),
            "a withheld fit must not attach an interval to its point",
        );
        assert!(
            error.to_string().contains("the pin's missing channel"),
            "the interval refusal carries the fit's reason: {error}"
        );
    }

    #[test]
    fn curved_link_posterior_mean_is_identical_after_fit_state_round_trip() {
        let beta = array![0.2];
        let covariance = array![[0.49]];
        let fit = test_fit_with_covariance(beta.clone(), covariance);
        let input = PredictInput {
            design: DesignMatrix::from(array![[1.0], [2.0]]),
            offset: array![0.0, -0.1],
            design_noise: None,
            offset_noise: None,
            auxiliary_scalar: None,
            auxiliary_matrix: None,
        };
        let predictor = StandardPredictor {
            beta: beta.clone(),
            family: LikelihoodSpec::poisson_log(),
            link_kind: None,
            covariance: fit.beta_covariance().cloned(),
            link_wiggle: None,
        };
        let before = predictor
            .predict_posterior_mean(&input, &fit, &PosteriorMeanOptions::point_only())
            .expect("posterior mean before persistence");

        let json = serde_json::to_string(&fit).expect("serialize posterior-complete fit");
        let restored: UnifiedFitResult =
            serde_json::from_str(&json).expect("restore posterior-complete fit");
        let restored_predictor = StandardPredictor {
            beta,
            family: LikelihoodSpec::poisson_log(),
            link_kind: None,
            covariance: restored.beta_covariance().cloned(),
            link_wiggle: None,
        };
        let after = restored_predictor
            .predict_posterior_mean(&input, &restored, &PosteriorMeanOptions::point_only())
            .expect("posterior mean after persistence");

        assert_eq!(after.mean, before.mean);
        assert_eq!(after.eta_standard_error, before.eta_standard_error);
        // The retained state is materially necessary: E[exp(η)] differs from
        // exp(E[η]) by the log-normal variance correction.
        let plugin = array![0.2_f64.exp(), 0.3_f64.exp()];
        assert!(
            before
                .mean
                .iter()
                .zip(plugin.iter())
                .all(|(posterior, mode)| (posterior - mode).abs() > 1e-3)
        );
    }

    #[test]
    fn royston_parmar_conformal_scale_is_the_bernoulli_predictive_sd() {
        // A fresh Royston–Parmar observation at horizon t is the indicator
        // 1{T > t}; by the law of total variance its predictive variance is
        // exactly m(1−m) at posterior mean survival m, regardless of how the
        // total splits between epistemic SE and conditional Bernoulli noise.
        let fit = test_fit_with_covariance(array![0.0], Array2::eye(1));
        let family = LikelihoodSpec::royston_parmar();
        let mean = array![0.2, 0.5, 0.9];
        // Deliberately include approximate epistemic variances larger than the
        // Bernoulli marginal variance.  The marginal fresh-response law is
        // still Bernoulli(m), so its scale remains sqrt(m(1-m)); it must not
        // silently become the oversized epistemic SE.
        let mean_se = array![0.5, 0.8, 0.4];
        let scale = predictive_standard_error(&family, &mean, &mean_se, &fit)
            .expect("Royston-Parmar has an analytic Bernoulli predictive scale");
        for i in 0..mean.len() {
            let expected = (mean[i] * (1.0 - mean[i])).sqrt();
            assert!(
                (scale[i] - expected).abs() < 1e-12,
                "row {i}: conformal scale {} must be the Bernoulli predictive SD {expected}",
                scale[i]
            );
        }
    }

    #[test]
    fn conformal_predictive_scale_requires_fitted_observation_dispersion() {
        let error = predictive_standard_error(
            &LikelihoodSpec::gamma_log(),
            &array![2.0],
            &array![0.1],
            &Array2::eye(1),
        )
        .expect_err("missing Gamma dispersion must not fall back to the mean SE");
        assert!(
            error
                .to_string()
                .contains("epistemic mean SE cannot substitute")
        );
    }

    struct FixedRoystonParmarTransform;

    impl PredictionTransform for FixedRoystonParmarTransform {
        fn point_state(&self, input: &PredictInput) -> Result<LinearState, EstimationError> {
            // Deliberately different from the posterior-integrated mean below;
            // the full driver must not parameterize a fresh-response law with
            // this plug-in state.
            let mean = array![0.4_f64, 0.9, 0.1];
            // This fixture hard-codes a three-row state, so a driver that
            // batched any other number of rows would silently pair up
            // mismatched vectors downstream.
            if input.design.nrows() != mean.len() {
                return Err(EstimationError::InvalidInput(format!(
                    "FixedRoystonParmarTransform is a {}-row fixture, got {} design rows",
                    mean.len(),
                    input.design.nrows()
                )));
            }
            let n = mean.len();
            let eta = mean.mapv(|survival| (-survival.ln()).ln());
            Ok(LinearState {
                score_derivative: None,
                eta,
                mean,
                eta_se: Some(Array1::from_elem(n, 0.01)),
                mean_se: Some(Array1::from_elem(n, 0.01)),
                covariance_source: InferenceCovarianceMode::Conditional,
                response_index: None,
            })
        }

        fn linear_state(
            &self,
            input: &PredictInput,
            fit: &UnifiedFitResult,
            pass: PredictPass,
            covariance_mode: InferenceCovarianceMode,
        ) -> Result<LinearState, EstimationError> {
            let mut state = self.point_state(input)?;
            if matches!(pass, PredictPass::PosteriorMean) {
                state.mean = array![0.5, 0.999, 0.001];
            } else {
                // The full-uncertainty pass consumes the requested covariance:
                // absence is an error rather than a silent fall back to
                // conditional, and the state records the one actually used.
                let available = match covariance_mode {
                    InferenceCovarianceMode::Conditional => fit.beta_covariance().is_some(),
                    InferenceCovarianceMode::SmoothingCorrected => {
                        fit.beta_covariance_corrected().is_some()
                    }
                };
                if !available {
                    return Err(EstimationError::InvalidInput(format!(
                        "FixedRoystonParmarTransform: fit carries no {} covariance",
                        covariance_mode.as_str()
                    )));
                }
                state.covariance_source = covariance_mode;
            }
            Ok(state)
        }

        fn response(&self, eta: &Array1<f64>) -> Result<Array1<f64>, EstimationError> {
            Ok(eta.mapv(|value| (-value.exp()).exp()))
        }

        fn response_jacobian_rows(&self) -> Result<ResponseInterval, EstimationError> {
            // The horizon indicator is the decreasing map `exp(−e^η)` of one
            // unrestricted η.
            Ok(ResponseInterval::TransformEta(EtaDomain::Unrestricted))
        }

        fn bounds(&self) -> ResponseBounds {
            ResponseBounds::UNIT_PROBABILITY
        }

        fn response_family(&self) -> ResponseFamily {
            ResponseFamily::RoystonParmar
        }
    }

    #[test]
    fn generic_full_uncertainty_emits_royston_parmar_indicator_band() {
        let input = PredictInput {
            design: DesignMatrix::from(Array2::<f64>::ones((3, 1))),
            offset: Array1::zeros(3),
            design_noise: None,
            offset_noise: None,
            auxiliary_scalar: None,
            auxiliary_matrix: None,
        };
        let fit = test_fit_with_covariance(array![0.0], Array2::eye(1));
        let options = PredictUncertaintyOptions {
            confidence_level: 0.95,
            covariance_mode: InferenceCovarianceMode::Conditional,
            includeobservation_interval: true,
            ..PredictUncertaintyOptions::default()
        };
        let result =
            predict_full_uncertainty_generic(&FixedRoystonParmarTransform, &input, &fit, &options)
                .expect("generic survival prediction must build its family observation band");
        assert_eq!(
            result.mean,
            array![0.5, 0.999, 0.001],
            "full survival prediction must use E[S(t)|D], not the plug-in S(t; beta_hat)"
        );
        let lower = result
            .observation_lower
            .expect("Royston-Parmar full prediction must emit a lower endpoint");
        let upper = result
            .observation_upper
            .expect("Royston-Parmar full prediction must emit an upper endpoint");
        assert_eq!((lower[0], upper[0]), (0.0, 1.0));
        assert_eq!((lower[1], upper[1]), (1.0, 1.0));
        assert_eq!((lower[2], upper[2]), (0.0, 0.0));
    }

    /// The posterior moments of a logit-Beta mean at `eta` with SE `se`: its mean,
    /// its SD, and its complement's mean, each from the η integral itself.
    fn beta_logit_moments(eta: f64, se: f64) -> (f64, f64, f64) {
        let strategy = strategy_for_spec(&LikelihoodSpec::new(
            ResponseFamily::Beta { phi: 1.0 },
            InverseLink::Standard(gam_problem::StandardLink::Logit),
        ));
        let quadctx = gam_solve::quadrature::QuadratureContext::new();
        let (mean, variance) = strategy
            .posterior_meanvariance(&quadctx, eta, se)
            .expect("logit-Beta posterior moments");
        let complement = strategy
            .posterior_complement_mean(&quadctx, eta, se)
            .expect("logit-Beta posterior complement");
        (mean, variance.sqrt(), complement)
    }

    /// #3140: far in the upper tail the posterior mean of a logit-Beta response
    /// rounds to one, so `1 − m` is zero and no Beta has any spread there. The
    /// complement integrated as its own function of η keeps its digits, and the band
    /// built on it is the moment-matched Beta, inside `[0, 1]` with no clamp in its
    /// path. A band handed no complement refuses by name rather than guessing one.
    #[test]
    fn a_beta_observation_band_lives_on_the_carried_complement_3140() {
        let fit = test_fit_with_covariance(array![0.0], Array2::eye(1));
        let (mean, sd, complement) = beta_logit_moments(40.0, 0.5);
        assert_eq!(
            mean, 1.0,
            "fixture precondition: the posterior mean rounds to one"
        );
        assert!(
            complement > 0.0 && complement < 1.0e-16,
            "the carried complement {complement:e} is a positive number below one ulp of one"
        );
        let z = standard_normal_quantile(0.975).unwrap();
        let z_row = array![z];
        let band = family_observation_band(
            &ResponseFamily::Beta { phi: 1.0 },
            &array![mean],
            Some(&array![complement]),
            &array![sd],
            &z_row,
            &z_row,
            IntervalReference::Normal,
            &fit,
            None,
        )
        .expect("the carried complement admits the moment-matched Beta")
        .expect("a fitted Beta has a band");
        let (lower, upper) = (band.lower[0], band.upper[0]);
        assert!(
            (0.0..=1.0).contains(&lower) && (0.0..=1.0).contains(&upper) && lower <= upper,
            "the band [{lower}, {upper}] lies in the support without a clamp"
        );
        let refused = family_observation_band(
            &ResponseFamily::Beta { phi: 1.0 },
            &array![mean],
            None,
            &array![sd],
            &z_row,
            &z_row,
            IntervalReference::Normal,
            &fit,
            None,
        )
        .expect_err("a Beta band without the complement refuses");
        assert!(refused.to_string().contains("complement"), "{refused}");
    }

    /// #3140: the issue's saturated binomial row. At `η̂ = 150` the posterior mean is
    /// exactly one while `m(1 − m) − SE²` is negative, which the old `.max(0.0)`
    /// floor hid. The predictive variance `m·c` read off the carried complement is
    /// positive by construction, and the predictive set is the support point `{1}`.
    #[test]
    fn a_saturated_binomial_row_has_a_positive_predictive_variance_3140() {
        let fit = test_fit_with_covariance(array![0.0], Array2::eye(1));
        let strategy = strategy_for_spec(&LikelihoodSpec::new(
            ResponseFamily::Binomial,
            InverseLink::Standard(gam_problem::StandardLink::Logit),
        ));
        let quadctx = gam_solve::quadrature::QuadratureContext::new();
        let (eta, se) = (150.0, 1.0e-3);
        let (mean, variance) = strategy.posterior_meanvariance(&quadctx, eta, se).unwrap();
        let complement = strategy
            .posterior_complement_mean(&quadctx, eta, se)
            .unwrap();
        assert_eq!(
            mean, 1.0,
            "fixture precondition: the posterior mean rounds to one"
        );
        assert!(
            mean * (1.0 - mean) - variance <= 0.0,
            "fixture precondition: the cancelling difference is not positive"
        );
        let predictive = family_predictive_variance(
            &ResponseFamily::Binomial,
            &array![mean],
            Some(&array![complement]),
            &array![variance],
            &fit,
            None,
        )
        .expect("valid inputs")
        .expect("the Bernoulli predictive variance with its complement");
        assert!(
            predictive[0] > 0.0 && predictive[0] == complement,
            "m·c = {:e} is the complement {complement:e}",
            predictive[0]
        );
        let z_row = array![standard_normal_quantile(0.975).unwrap()];
        let band = family_observation_band(
            &ResponseFamily::Binomial,
            &array![mean],
            Some(&array![complement]),
            &array![variance.sqrt()],
            &z_row,
            &z_row,
            IntervalReference::Normal,
            &fit,
            None,
        )
        .unwrap()
        .expect("the Bernoulli band always exists");
        assert_eq!((band.lower[0], band.upper[0]), (1.0, 1.0));
        let content = band.content.as_ref().expect("the Bernoulli set states its mass");
        assert_eq!(content[0], mean, "the set {{1}} holds P(Y = 1) = m");
    }

    /// #3140: a moment pair no law in the family carries is a typed error naming the
    /// row, never a symmetric band clamped into the support. A Beta mean of ½ whose
    /// posterior variance exceeds the Bernoulli ceiling ¼ is such a pair.
    #[test]
    fn an_unmatchable_predictive_is_a_typed_error_naming_its_row_3140() {
        let fit = test_fit_with_covariance(array![0.0], Array2::eye(1));
        let z_row = Array1::from_elem(2, standard_normal_quantile(0.975).unwrap());
        let refused = family_observation_band(
            &ResponseFamily::Beta { phi: 1.0 },
            &array![0.3, 0.5],
            Some(&array![0.7, 0.5]),
            &array![0.1, 0.6],
            &z_row,
            &z_row,
            IntervalReference::Normal,
            &fit,
            None,
        )
        .expect_err("row 1's moments admit no Beta");
        assert!(refused.to_string().contains("row 1"), "{refused}");
    }

    /// #3140: the per-row band's response variance is `E[Var(Y | μ, φ)]`, already
    /// integrated over the joint posterior, so the predictive's total is
    /// `Var(μ) + E[Var(Y | μ, φ)]` with nothing lifted a second time. A Gamma row's
    /// edges are exactly the moment-matched Gamma's at that total.
    #[test]
    fn the_per_row_band_adds_the_integrated_variance_once_3140() {
        let (mean, mean_variance, expected, nu) = (2.0_f64, 0.3_f64, 0.8_f64, 5.0_f64);
        let z_row = array![standard_normal_quantile(0.975).unwrap()];
        let (lower, upper) = family_observation_band_per_row(
            &ResponseFamily::Gamma,
            &array![mean],
            None,
            &array![mean_variance],
            &array![expected],
            &array![nu],
            &z_row,
            &z_row,
        )
        .expect("a Gamma band")
        .expect("the Gamma is a dispersion location-scale family");
        let (p_lo, p_hi) = (normal_cdf(-z_row[0]), normal_cdf(z_row[0]));
        let exact = gamma_moment_matched_interval(mean, mean_variance + expected, p_lo, p_hi)
            .expect("the moment-matched Gamma");
        assert_eq!(
            (lower[0], upper[0]),
            exact,
            "the band is the Gamma at Var(μ) + E[Var(Y|μ,φ)] = {}",
            mean_variance + expected
        );
    }

    /// #3140: the per-row Beta band reads its ceiling from the carried complement,
    /// and a row whose moments no Beta carries is a typed error naming it, never a
    /// symmetric band clamped into the support.
    #[test]
    fn the_per_row_beta_band_uses_the_complement_and_names_an_unmatched_row_3140() {
        let (mean, sd, complement) = beta_logit_moments(40.0, 0.5);
        assert_eq!(
            mean, 1.0,
            "fixture precondition: the posterior mean rounds to one"
        );
        let phi = 4.0_f64;
        let z_row = Array1::from_elem(2, standard_normal_quantile(0.975).unwrap());
        let expected = mean * complement / (1.0 + phi);
        let refused = family_observation_band_per_row(
            &ResponseFamily::Beta { phi: 1.0 },
            &array![mean, 0.5],
            Some(&array![complement, 0.5]),
            &array![sd * sd, 0.36],
            &array![expected, 0.0],
            &array![phi, phi],
            &z_row,
            &z_row,
        )
        .expect_err("row 1's moments admit no Beta");
        assert!(refused.to_string().contains("row 1"), "{refused}");
        let (lower, upper) = family_observation_band_per_row(
            &ResponseFamily::Beta { phi: 1.0 },
            &array![mean],
            Some(&array![complement]),
            &array![sd * sd],
            &array![expected],
            &array![phi],
            &z_row.slice(ndarray::s![..1]).to_owned(),
            &z_row.slice(ndarray::s![..1]).to_owned(),
        )
        .expect("the carried complement admits the moment-matched Beta")
        .expect("Beta is a dispersion location-scale family");
        assert!(
            (0.0..=1.0).contains(&lower[0]) && (0.0..=1.0).contains(&upper[0]),
            "the band [{}, {}] lies in the support without a clamp",
            lower[0],
            upper[0]
        );
    }

    /// #4228: a binomial fit whose responses were proportions `k/m` read its
    /// weights as trial counts, so a new row's weight is its trial count `m*` and
    /// its observed proportion is `Binomial(m*, p)/m*`. With no estimation
    /// uncertainty the band is the exact binomial's equal-tailed quantiles over
    /// `m*`; with it, the moment-matched beta-binomial's; with one trial, the
    /// Bernoulli set. A fit whose weights were case weights keeps the Bernoulli
    /// set whatever the weight, and a weight that is not a trial count is refused
    /// with its row.
    #[test]
    fn a_trial_count_binomial_band_is_on_the_observed_proportion_4228() {
        let mut fit = test_fit_with_covariance(array![0.0], Array2::eye(1));
        fit.artifacts.binomial_trial_counts = true;
        let mean = array![0.5, 0.5, 0.5];
        let complement = array![0.5, 0.5, 0.5];
        let standard_error = array![0.0, 0.1, 0.1];
        let trials = array![100.0, 100.0, 1.0];
        let z = Array1::from_elem(3, standard_normal_quantile(0.975).unwrap());
        let band = |source: &UnifiedFitResult, weights: &Array1<f64>| {
            family_observation_band(
                &ResponseFamily::Binomial,
                &mean,
                Some(&complement),
                &standard_error,
                &z,
                &z,
                IntervalReference::Normal,
                source,
                Some(weights),
            )
        };
        let band_of = band(&fit, &trials)
            .expect("trial counts name a binomial law")
            .expect("the binomial band exists");
        let (lower, upper) = (&band_of.lower, &band_of.upper);
        // Binomial(100, 0.5) has 2.5% and 97.5% quantiles 40 and 60; the
        // beta-binomial with mean 0.5 and Var(p) = 0.01 has 28 and 72.
        assert_eq!((lower[0], upper[0]), (0.40, 0.60));
        assert_eq!((lower[1], upper[1]), (0.28, 0.72));
        assert_eq!(
            (lower[2], upper[2]),
            (0.0, 1.0),
            "one trial is the Bernoulli set"
        );

        let variance = family_predictive_variance(
            &ResponseFamily::Binomial,
            &mean,
            Some(&complement),
            &standard_error.mapv(|s| s * s),
            &fit,
            Some(&trials),
        )
        .expect("the proportion's predictive variance")
        .expect("a binomial proportion has a closed-form predictive variance");
        // Var(K/m) = μc/m + Var(p)(m − 1)/m.
        let expected = [0.0025, 0.0025 + 0.01 * 0.99, 0.25];
        for (i, (&got, want)) in variance.iter().zip(expected).enumerate() {
            assert!((got - want).abs() < 1e-15, "row {i}: {got} vs {want}");
        }

        let case_weighted = test_fit_with_covariance(array![0.0], Array2::eye(1));
        let bernoulli = band(&case_weighted, &trials)
            .expect("the Bernoulli set")
            .expect("case weights keep the Bernoulli set");
        assert_eq!(bernoulli.lower, array![0.0, 0.0, 0.0]);
        assert_eq!(bernoulli.upper, array![1.0, 1.0, 1.0]);

        let refused = band(&fit, &array![100.0, 12.5, 1.0])
            .expect_err("a fractional trial count names no binomial law");
        assert!(refused.to_string().contains("row 1"), "{refused}");
    }

    #[test]
    fn royston_parmar_observation_band_is_the_discrete_indicator_set() {
        // The horizon indicator is supported on {0, 1}; its equal-tailed
        // predictive set at central 95% is [0, 1] for interior survival
        // probabilities and collapses to a single support point in the tails.
        let fit = test_fit_with_covariance(array![0.0], Array2::eye(1));
        let n = 3;
        let mean = array![0.5, 0.999, 0.001];
        let z = standard_normal_quantile(0.975).unwrap();
        let z_per_row = Array1::from_elem(n, z);
        let band = family_observation_band(
            &ResponseFamily::RoystonParmar,
            &mean,
            None,
            &Array1::from_elem(n, 0.01),
            &z_per_row,
            &z_per_row,
            IntervalReference::Normal,
            &fit,
            None,
        )
        .expect("the Bernoulli predictive set exists for every survival probability")
        .expect("RoystonParmar must produce an observation band");
        let (lower, upper) = (&band.lower, &band.upper);
        // The content is the predictive mass of the support points held: both
        // (`(1 − m) + m = 1`), or the single point's own mass, 0.999 either way,
        // above the 0.95 level by the atom's surplus (#3534).
        let content = band.content.as_ref().expect("the Bernoulli set states its mass");
        assert_eq!(content[0], 1.0);
        assert_eq!(content[1], mean[1]);
        assert_eq!(content[2], 1.0 - mean[2]);
        assert_eq!(
            (lower[0], upper[0]),
            (0.0, 1.0),
            "interior m covers both support points"
        );
        assert_eq!(
            (lower[1], upper[1]),
            (1.0, 1.0),
            "near-certain survival collapses to {{1}}"
        );
        assert_eq!(
            (lower[2], upper[2]),
            (0.0, 0.0),
            "near-certain event collapses to {{0}}"
        );
        assert_eq!(
            bernoulli_predictive_quantile(0.75, 0.25),
            0.0,
            "the generalized inverse at F(0) must return the support point 0"
        );
    }
}

#[cfg(test)]
mod predict_2_2_tests;

#[cfg(test)]
mod anchored_posterior_predictive_tests;

#[cfg(test)]
mod topology_selection_tests;

#[cfg(test)]
mod survival_marginal_slope_posterior_tests;

#[cfg(test)]
mod test_support;

#[cfg(test)]
mod conformal_coverage_quality_tests;

#[cfg(test)]
mod conformal_held_out_calibration_fold_size_mismatch_tests;

#[cfg(test)]
mod large_scale_reml_stress_tests;

#[cfg(test)]
mod quality_vs_inla_binomial_smooth_probability_tests;

#[cfg(test)]
mod quality_vs_interpretml_ebm_poisson_log_tests;

#[cfg(test)]
mod dispersion_location_scale_generate_predict_variance_agreement_tests;

#[cfg(test)]
mod dispersion_location_scale_observation_interval_symmetric_1346_tests;

#[cfg(test)]
mod gamma_dispersion_location_scale_predictable_1119_tests;

#[cfg(test)]
mod gaussian_location_scale_gauge_lifted_precision_1561_tests;

#[cfg(test)]
mod gaussian_location_scale_wiggle_replay_3001_tests;

#[cfg(test)]
mod precision_weighted_observation_tests {
    use super::*;

    struct Scale;
    impl UncertaintyCovarianceSource for Scale {
        fn select_uncertainty_backend(
            &self,
            expected_dim: usize,
            mode: InferenceCovarianceMode,
            label: &str,
        ) -> Result<(PredictionCovarianceBackend<'_>, InferenceCovarianceMode), EstimationError>
        {
            panic!(
                "variance assembly does not select covariance: dimension={expected_dim}, mode={mode:?}, label={label}"
            )
        }
        fn resolved_fitted_link_state(
            &self,
            family: &LikelihoodSpec,
        ) -> Result<Option<FittedLinkState>, EstimationError> {
            panic!("variance assembly does not resolve links: {family:?}")
        }
        fn observation_standard_deviation(&self) -> Option<f64> {
            Some(0.5)
        }
        fn observation_phi(&self) -> Option<f64> {
            Some(0.25)
        }
    }

    #[test]
    fn continuous_precision_weights_scale_only_conditional_noise() {
        let m = ndarray::array![1.5, 2.5];
        let v = ndarray::array![0.2, 0.3];
        let w = ndarray::array![0.5, 4.0];
        for response in [
            ResponseFamily::Gaussian,
            ResponseFamily::Gamma,
            ResponseFamily::InverseGaussian,
            ResponseFamily::Tweedie { p: 1.5 },
        ] {
            let got = family_predictive_variance(&response, &m, None, &v, &Scale, Some(&w))
                .unwrap()
                .unwrap();
            let unweighted = family_predictive_variance(&response, &m, None, &v, &Scale, None)
                .unwrap()
                .unwrap();
            let unit = family_predictive_variance(
                &response,
                &m,
                None,
                &v,
                &Scale,
                Some(&ndarray::array![1.0, 1.0]),
            )
            .unwrap()
            .unwrap();
            for row in 0..2 {
                let moment = match response {
                    ResponseFamily::Gaussian => 1.0,
                    ResponseFamily::Gamma => m[row] * m[row] + v[row],
                    ResponseFamily::InverseGaussian => {
                        m[row].powi(3) * (1.0 + v[row] / m[row].powi(2)).powi(3)
                    }
                    ResponseFamily::Tweedie { p } => {
                        // Independent lognormal moment formula from its normal
                        // location and variance, rather than the production ratio.
                        let log_variance = (1.0 + v[row] / m[row].powi(2)).ln();
                        (p * (m[row].ln() - 0.5 * log_variance) + 0.5 * p * p * log_variance).exp()
                    }
                    other => panic!("unexpected precision family in fixture: {other:?}"),
                };
                let expected = 0.25 * moment / w[row] + v[row];
                assert!((got[row] - expected).abs() < 2e-14 * expected.max(1.0));
                assert_eq!(unit[row].to_bits(), unweighted[row].to_bits());
                assert!(
                    (got[row] - v[row] - (unweighted[row] - v[row]) / w[row]).abs()
                        < 2e-14 * expected.max(1.0)
                );
            }
        }
    }

    #[test]
    fn frequency_weights_do_not_change_law_or_invent_student_t_variance() {
        let m = ndarray::array![2.0, 3.0];
        let v = ndarray::array![0.2, 0.3];
        let weights = ndarray::array![1.0, 4.0];
        for response in [
            ResponseFamily::Poisson,
            ResponseFamily::StudentT {
                sigma: 1.5,
                nu: 4.0,
            },
        ] {
            let a = family_predictive_variance(&response, &m, None, &v, &Scale, None).unwrap();
            let b = family_predictive_variance(&response, &m, None, &v, &Scale, Some(&weights))
                .unwrap();
            assert_eq!(a, b);
            if matches!(response, ResponseFamily::StudentT { .. }) {
                assert_eq!(b.unwrap(), ndarray::array![4.5 + 0.2, 4.5 + 0.3]);
            }
        }
        for nu in [1.0, 2.0] {
            assert!(
                family_predictive_variance(
                    &ResponseFamily::StudentT { sigma: 1.5, nu },
                    &m,
                    None,
                    &v,
                    &Scale,
                    Some(&weights)
                )
                .unwrap()
                .is_none()
            );
        }
    }

    #[test]
    fn precision_band_weights_and_scaled_parameters_are_checked() {
        for response in [
            ResponseFamily::Gamma,
            ResponseFamily::InverseGaussian,
            ResponseFamily::Tweedie { p: 1.5 },
        ] {
            let error = family_predictive_variance(
                &response,
                &ndarray::array![f64::MAX],
                None,
                &ndarray::array![0.0],
                &Scale,
                Some(&ndarray::array![1.0]),
            )
            .unwrap_err();
            assert!(error.to_string().contains("predictive variance at row 0"));
        }

        for invalid in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for response in [
                ResponseFamily::Gaussian,
                ResponseFamily::Gamma,
                ResponseFamily::InverseGaussian,
                ResponseFamily::Tweedie { p: 1.5 },
            ] {
                assert!(
                    family_predictive_variance(
                        &response,
                        &ndarray::array![1.0],
                        None,
                        &ndarray::array![0.0],
                        &Scale,
                        Some(&ndarray::array![invalid])
                    )
                    .is_err()
                );
            }
        }
        for invalid in [f64::NAN, f64::INFINITY, -1.0] {
            assert!(precision_dispersion_per_row(invalid, 1, None).is_err());
        }
        assert!(precision_dispersion_per_row(1.0, 1, Some(&Array1::zeros(0))).is_err());
        assert!(precision_dispersion_per_row(f64::MAX, 1, Some(&ndarray::array![0.25])).is_err());
        assert!(
            precision_dispersion_per_row(f64::from_bits(1), 1, Some(&ndarray::array![4.0]))
                .is_err()
        );
    }
}
