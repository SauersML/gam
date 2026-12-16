//! Library-side orchestration for NUTS posterior sampling from a saved model.
//!
//! The CLI's `gam sample` subcommand and the Python `Model.sample(...)` API
//! both call into [`sample_saved_model`], which dispatches on the saved
//! model's class (standard GLM, standard with link-wiggle, or survival) and
//! returns a fully-converged [`NutsResult`] over the original coefficient
//! space. Gaussian identity standard models are sampled from the saved
//! closed-form posterior, conditioning on the training fit rather than any
//! prediction rows supplied by the caller.

use std::collections::HashMap;
use std::sync::Arc;

use faer::Side;
use ndarray::{Array1, Array2, ArrayView2, Axis, concatenate};
use rand::{RngExt, SeedableRng};

use super::hmc_io::{
    GlmFlatInputs, chain_stream_seed, explicit_fit_hessian_for_whitening,
    run_nuts_sampling_flattened_family, validate_nuts_config,
};
use crate::truncated_gaussian::{
    GaussianReference, LogDensity, sample_reflective_hmc, sample_truncated_gaussian_posterior,
};
pub use super::hmc_io::{NUTS_CHAINS, NutsConfig, NutsResult, PosteriorSampler};
use gam_solve::model_types::InferenceCovarianceMode;
use crate::formula_dsl::parse_formula;
use crate::model::{
    FittedModel as SavedModel, PredictModelClass, load_survival_time_basis_config_from_model,
};
use gam_linalg::faer_ndarray::{FaerCholesky, FaerEigh};
use gam_linalg::triangular::back_substitution_lower_transpose_guarded_into;
use gam_models::survival::construction::{
    SurvivalBaselineConfig, SurvivalBaselineTarget, SurvivalLikelihoodMode,
    build_survival_time_basis, build_survival_time_offsets_for_likelihood,
    center_survival_time_designs_at_anchor, evaluate_survival_time_basis_row,
    normalize_survival_time_pair, resolved_survival_time_basis_config_from_build,
};
use gam_models::survival::predict::{
    fit_result_from_saved_model_for_prediction, require_saved_survival_likelihood_mode,
    resolve_saved_survival_time_columns, resolve_termspec_for_prediction,
    saved_baseline_timewiggle_components, saved_survival_runtime_baseline_config,
};
use gam_models::survival::royston_parmar::{
    RoystonParmarSharedTimeCovariateInputs, working_model_from_time_covariateshared,
};
use gam_models::survival::{
    PenaltyBlock, PenaltyBlocks, SurvivalMonotonicityPenalty, SurvivalSpec,
    covariate_penalty_blocks,
};
use gam_models::wiggle::{buildwiggle_block_input_from_orders, split_wiggle_penalty_orders};
use gam_problem::types::{LikelihoodSpec, ResponseFamily};
use gam_runtime::resource::MemoryGovernor;
use gam_solve::estimate::validate_all_finite;
use gam_solve::pirls::LinearInequalityConstraints;
use gam_terms::smooth::build_term_collection_design;
use gam_terms::smooth::{LinearCoefficientGeometry, weighted_blockwise_penalty_sum};
use gam_terms::term_builder::resolve_role_col;

fn sampling_sqrt_covariance_scale(
    fit: &gam_solve::estimate::UnifiedFitResult,
    context: &str,
) -> Result<f64, String> {
    let scale = fit
        .coefficient_covariance_scale()
        .map_err(|err| format!("{context}: cannot resolve coefficient-covariance scale: {err}"))?;
    if !(scale.is_finite() && scale > 0.0) {
        return Err(format!(
            "{context}: posterior sampling requires a finite strictly-positive coefficient-covariance scale, got {scale}"
        ));
    }
    Ok(scale.sqrt())
}

fn resolved_fit_dispersion(
    fit: &gam_solve::estimate::UnifiedFitResult,
    context: &str,
) -> Result<gam_problem::Dispersion, String> {
    if let Some(dispersion) = fit.dispersion() {
        return Ok(dispersion);
    }
    let family = fit.likelihood_family.as_ref().ok_or_else(|| {
        format!("{context}: fit has no engine-level family and no scalar dispersion")
    })?;
    let likelihood = gam_problem::GlmLikelihoodSpec::try_new(family.clone(), fit.likelihood_scale)
        .map_err(|err| format!("{context}: invalid fitted likelihood scale: {err}"))?;
    let profiled_standard_deviation = matches!(
        likelihood
            .resolved_scale()
            .map_err(|err| format!("{context}: invalid fitted likelihood scale: {err}"))?,
        gam_problem::ResolvedLikelihoodScale::ProfiledGaussian
    )
    .then_some(fit.standard_deviation);
    gam_solve::estimate::dispersion_from_likelihood(&likelihood, profiled_standard_deviation)
        .map_err(|err| format!("{context}: cannot resolve fitted dispersion: {err}"))
}

/// Resolve the fitted prior-weights column for saved-model sampling.
///
/// The fit optimized a weighted likelihood; reconstructing the target with
/// unit weights samples a DIFFERENT posterior — an intercept-only Bernoulli
/// with `(y, w) = (1, 100), (0, 1)` has its weighted mode at `log 100`, not 0
/// (#2245 finding 16). `None` weight column means the fit was unweighted.
fn saved_prior_weights(
    model: &SavedModel,
    data: ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
) -> Result<Array1<f64>, String> {
    match model.weight_column.as_deref() {
        Some(name) => {
            let idx = resolve_role_col(col_map, name, "weights")?;
            let w = data.column(idx).to_owned();
            if !w.iter().all(|v| v.is_finite() && *v >= 0.0) {
                return Err(format!(
                    "sample: prior-weights column '{name}' contains negative or non-finite values"
                ));
            }
            Ok(w)
        }
        None => Ok(Array1::ones(data.nrows())),
    }
}

/// Re-apply the offset the model was fit with so the posterior targets the
/// same `η = Xβ + offset` as the fit and predict paths. The diagnostic loader
/// keeps the saved offset column in the frame; dropping the offset silently
/// sampled the wrong target for any `--offset-column` GLM (#882, #2245
/// finding 16).
fn saved_offset(
    model: &SavedModel,
    data: ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
) -> Result<Option<Array1<f64>>, String> {
    match model.offset_column.as_deref() {
        Some(name) => {
            let idx = resolve_role_col(col_map, name, "offset")?;
            Ok(Some(data.column(idx).to_owned()))
        }
        None => Ok(None),
    }
}

/// Refresh the Negative-Binomial overdispersion `theta` on the sampling
/// likelihood spec from the fit's jointly-estimated `theta_hat` before the NUTS
/// dispatch reads it (#1463).
///
/// The construction seed stored on the family spec (`theta: 1.0`) only seeds the
/// inner solve. NB carries unit REML scale and records its fitted overdispersion
/// in `likelihood_scale` (`EstimatedNegBinTheta` / `FixedNegBinTheta`), *not* in
/// the REML dispersion. The NUTS NB log-likelihood / score
/// (`src/inference/hmc.rs`) reads `theta` straight off this spec, so leaving the
/// seed in place over-states `Var(y) = μ + μ²/θ` and inflates every
/// coefficient's posterior SD ~1.4–1.5× (the HMC sibling of the replicate-path
/// bug #1124). This mirrors the canonical replicate picker
/// [`crate::generative::family_noise_parameter`]'s `negbin_theta().or(seed)`:
/// when the scale records a fitted `theta_hat`, use it; otherwise keep the
/// existing seed. `theta_fixed` NB carries the user's exact value in both the
/// spec and the scale metadata, so this refresh is a no-op there. Non-NB
/// families are left untouched.
fn refresh_negbin_theta_for_sampling(
    likelihood: &mut LikelihoodSpec,
    scale: gam_problem::types::LikelihoodScaleMetadata,
) {
    if let ResponseFamily::NegativeBinomial { theta, .. } = &mut likelihood.response {
        if let Some(theta_hat) = scale.negbin_theta() {
            *theta = theta_hat;
        }
    }
}

/// Build a `LikelihoodSpec` for a saved model. Saved models already carry the
/// response distribution and parameterized link state together, so sampling can
/// dispatch directly on the cloned spec.
fn likelihood_spec_for_saved_model(model: &SavedModel) -> Result<LikelihoodSpec, String> {
    Ok(model.likelihood())
}

/// Run NUTS posterior sampling over a saved model.
///
/// Dispatches on `model.predict_model_class()`:
///
/// * `Standard`: Gaussian identity models use the exact saved
///   `N(mode, φ·H⁻¹)` posterior, where `mode`, `φ`, and `H` all come from the
///   training fit. Other standard GLMs run NUTS from the saved mode,
///   smoothing parameters, dispersion, and whitening curvature rather than
///   refitting/reselecting them on the caller-supplied rows. Link-wiggle
///   models take a specialised joint-space path that preserves the basis
///   chain rule.
/// * `Survival`: a one-hazard Royston-Parmar or Weibull fit runs reflective HMC
///   on its exact posterior, inside the cone its time coefficients were fitted
///   on. Every other survival likelihood draws the Laplace posterior.
/// * Location-scale GLM and bernoulli marginal-slope draw the Laplace
///   posterior, truncated to the persisted coefficient cone whenever the fit
///   certified one. Transformation-normal always draws its persisted
///   monotonicity-cone-truncated posterior with the exact reflective HMC of
///   [`crate::truncated_gaussian`].
pub fn sample_saved_model(
    model: &SavedModel,
    data: ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
    training_headers: Option<&Vec<String>>,
    cfg: &NutsConfig,
) -> Result<NutsResult, String> {
    // Issue #399: degenerate draw/chain counts (`samples=0` / `chains=0`, and
    // the `samples < 4` counts the split-R-hat engine path cannot handle) must
    // surface as one typed `InvalidConfig` error before any sampler runs —
    // identically across *every* model class. Validating here, at the single
    // public dispatch point, guarantees that the NUTS path, the auto-selected
    // Pólya-Gamma Gibbs path, and the Laplace-Gaussian fallback all reject the
    // same inputs the same way (previously the fallback silently accepted them
    // via `.max(1)` while NUTS errored — a divergent contract on one API).
    validate_nuts_config(cfg).map_err(String::from)?;
    let likelihood = likelihood_spec_for_saved_model(model)?;
    match model.predict_model_class() {
        PredictModelClass::Survival => {
            sample_survival(model, data, col_map, training_headers, cfg)
        }
        PredictModelClass::Standard => {
            // Most `Standard` GLM families (Gaussian, Poisson, Gamma, Tweedie,
            // Negative-Binomial, binomial logit/probit/cloglog) have an exact
            // NUTS implementation and run through `sample_standard`. Beta
            // regression is the one `Standard` family the engine cannot sample
            // with NUTS (`hmc_io.rs` returns a hard error for it). Rather than
            // aborting the whole `sample` command, route it to the same
            // Laplace-Gaussian fallback every other NUTS-unsupported model
            // class already uses, so callers still get a usable posterior.
            if matches!(likelihood.response, ResponseFamily::Beta { .. }) {
                constrained_laplace_fallback(model, cfg, "beta-regression posterior fallback")
            } else {
                sample_standard(model, data, col_map, training_headers, likelihood, cfg)
            }
        }
        // For classes where the Rust core doesn't yet have an exact NUTS
        // implementation we fall back to drawing from the Laplace
        // (Gaussian) approximation of the posterior around the fitted
        // joint mode, using the saved penalised Hessian. This is the
        // standard "Bayesian credible interval" surface used by mgcv
        // and similar packages: it drops higher-order posterior shape
        // but lets every downstream consumer (credible intervals,
        // posterior predictive, etc.) keep working uniformly across
        // model classes.
        PredictModelClass::GaussianLocationScale => {
            constrained_laplace_fallback(model, cfg, "gaussian location-scale posterior")
        }
        PredictModelClass::BinomialLocationScale => {
            constrained_laplace_fallback(model, cfg, "binomial location-scale posterior")
        }
        PredictModelClass::DispersionLocationScale => {
            constrained_laplace_fallback(model, cfg, "dispersion location-scale posterior")
        }
        PredictModelClass::BernoulliMarginalSlope => {
            constrained_laplace_fallback(model, cfg, "bernoulli marginal-slope posterior")
        }
        PredictModelClass::TransformationNormal => {
            // The CTN posterior is the Laplace Gaussian TRUNCATED to the
            // monotonicity cone Γ = Ψ Aᵀ ≥ 0 (gam#2306 §5). The fit persists
            // that law's identity — the KKT mode, the ambient centre
            // `mode − Σ·∇` and the exact `A β ≥ b` — and publishes the
            // truncated posterior MEAN as its coefficients, so the reported
            // coefficient vector is neither the centre nor the start of the
            // draw (gam#3724). Sample the persisted law exactly.
            let fit = fit_result_from_saved_model_for_prediction(model)?;
            sample_standard_truncated(&fit, cfg)
        }
    }
}

/// Draw iid samples from the fit's PUBLISHED Gaussian posterior
/// approximation `N(mode, V)`, where `V` is the smoothing-corrected `Vp`
/// whenever the fit carries one and the conditional `Vb = cov_scale·H⁻¹`
/// otherwise — the same choice `summary()` and the default
/// `predict(interval=...)` make, so one fitted object publishes one
/// posterior (gam#2777).
///
/// With `Vp = L Lᵀ` the draw is `mode + L ε`; with only the penalised
/// Hessian `H = L Lᵀ` it is `mode + √cov_scale · L⁻ᵀ ε`. Either way the
/// finite-sample mean / std converge to `(mode, diag(V)^{1/2})`, and the
/// result records which `V` was used.
///
/// `rationale` is a short label appearing in error messages so callers
/// can tell which class fell back to this path. We mark `rhat = 1.0`
/// and `ess = n_total` because the draws are iid by construction.
pub(crate) fn laplace_gaussian_fallback(
    model: &SavedModel,
    cfg: &NutsConfig,
    rationale: &'static str,
) -> Result<NutsResult, String> {
    // Defense in depth: this is `pub`, so guard the same degenerate draw
    // counts the NUTS / PG paths reject (issue #399) rather than papering
    // over `n_samples == 0` with `.max(1)`, which would silently fabricate
    // draws the caller never asked for.
    validate_nuts_config(cfg).map_err(String::from)?;
    let fit = fit_result_from_saved_model_for_prediction(model)?;
    let mode = fit.beta.clone();
    let p = mode.len();
    if p == 0 {
        return Err(format!(
            "{rationale}: cannot sample from an empty coefficient vector"
        ));
    }
    // The draws must describe the SAME posterior that `summary()` and the
    // default `predict(interval=...)` publish (gam#2777). A REML fit with a
    // smoothing correction publishes `Vp = Vb + J·Var(ρ̂)·Jᵀ`; drawing from
    // the ρ̂-conditional `Vb = cov_scale·H⁻¹` instead put the posterior SDs up
    // to 43% below the SEs printed for the same coefficients. So: when the
    // fit carries the corrected covariance, factor it directly (`Vp = L Lᵀ`,
    // draw `mode + L ε`; the coefficient-covariance scale is already inside
    // `Vp`). Otherwise factor the PUBLISHED conditional `Vb` the same way:
    // it is the matrix `summary()` prices its conditional SEs from, it
    // already carries the dispersion and the coefficient gauge, and it is
    // what a custom-family fit (location-scale, marginal-slope) stores
    // instead of an engine-level family — asking such a fit for a scalar
    // covariance scale is asking the wrong question, and refusing on it
    // made every `sample()` on those classes die. Only a fit that persists
    // neither matrix falls back to rebuilding `Vb = cov_scale·H⁻¹` from the
    // penalised Hessian. Either way the provenance is stamped on the result.
    let factor = match (fit.beta_covariance_corrected(), fit.beta_covariance()) {
        (Some(covariance), _) => LaplaceDrawFactor::from_covariance(
            covariance,
            p,
            InferenceCovarianceMode::SmoothingCorrected,
            rationale,
        )?,
        (None, Some(covariance)) => LaplaceDrawFactor::from_covariance(
            covariance,
            p,
            InferenceCovarianceMode::Conditional,
            rationale,
        )?,
        (None, None) => {
            // An expectile fit's Hessian rebuilds the Gaussian working-model
            // `Vb`, not the sandwich its bands and summary are priced from.
            if let gam_models::inference::model::FittedEstimator::Expectile { .. } =
                model.estimator()
            {
                return Err(match fit.artifacts.covariance_declined.as_ref() {
                    Some(declined) => format!("{rationale}: {}", declined.explain()),
                    None => format!(
                        "{rationale}: this expectile fit published no sandwich covariance to \
                         draw from; refit"
                    ),
                });
            }
            let h = fit.penalized_hessian().ok_or_else(|| {
                format!(
                    "{rationale}: posterior fallback requires the explicit penalised Hessian; \
                     refit with exact geometry export to enable posterior sampling for this class."
                )
            })?;
            // `penalized_hessian` is stored unscaled. To draw Laplace
            // approximations of `N(mode, cov_scale·H⁻¹)` we solve `Lᵀ δ = ε`
            // (so `Var(δ) = H⁻¹`) and then rescale by `√cov_scale`, where
            // `cov_scale` is the *coefficient-covariance* scale the fit uses
            // for `Vb` — exactly the quantity `summary()`'s conditional Wald
            // SE is built from. This is `σ̂²` for a profiled Gaussian and
            // `1.0` for every family whose IRLS working weight already folds
            // the dispersion / full Fisher information into the stored `H`
            // (Binomial / Poisson / Gamma / Beta / Negative-Binomial /
            // Tweedie), so `Vb = H⁻¹` needs no extra dispersion factor. Using
            // the dispersion's `√φ` here instead would double-count the
            // dispersion for Beta, whose `dispersion()` is `Known(1/(1+φ))`
            // even though its `cov_scale` is `1.0`, shrinking every posterior
            // SD by `√(1/(1+φ))` (gam#1722). Like the sibling
            // bounded-coefficient path (gam#1514).
            let sqrt_cov_scale = sampling_sqrt_covariance_scale(&fit, rationale)?;
            if h.nrows() != p || h.ncols() != p {
                return Err(format!(
                    "{rationale}: penalised Hessian is {}x{}, expected {}x{}",
                    h.nrows(),
                    h.ncols(),
                    p,
                    p
                ));
            }
            let chol = h.cholesky(Side::Lower).map_err(|err| {
                format!(
                    "{rationale}: Cholesky factorisation of the penalised Hessian failed: {err:?}"
                )
            })?;
            LaplaceDrawFactor::Precision {
                lower: chol.lower_triangular(),
                sqrt_cov_scale,
            }
        }
    };

    // `validate_nuts_config` above guarantees `n_samples >= 4`, so the draw
    // grid is always non-empty and densely filled — no `.max(1)` clamping or
    // bounds guard is needed.
    let n_total = cfg.n_samples.saturating_mul(NUTS_CHAINS);
    let mut samples = Array2::<f64>::zeros((n_total, p));
    let mut eps = Array1::<f64>::zeros(p);
    let mut delta = Array1::<f64>::zeros(p);
    for chain in 0..NUTS_CHAINS {
        let mut rng = rand::rngs::StdRng::seed_from_u64(chain_stream_seed(
            cfg.seed,
            chain,
            0xA0B7_6C5D_E431_298F,
        ));
        for draw in 0..cfg.n_samples {
            let k = chain * cfg.n_samples + draw;
            for i in 0..p {
                eps[i] = sample_standard_normal(&mut rng);
            }
            factor.apply(&eps, &mut delta);
            for i in 0..p {
                samples[(k, i)] = mode[i] + delta[i];
            }
        }
    }

    let posterior_mean = samples
        .mean_axis(ndarray::Axis(0))
        .unwrap_or_else(|| Array1::<f64>::zeros(p));
    let posterior_std = samples.std_axis(ndarray::Axis(0), 1.0);

    Ok(NutsResult {
        samples,
        posterior_mean,
        posterior_std,
        rhat: 1.0,
        ess: n_total as f64,
        converged: true,
        warmup_transitions: 0,
        sampler: PosteriorSampler::Laplace,
        covariance: factor.covariance_source(),
    })
}

/// The linear map that turns a standard-normal vector into a zero-mean draw
/// with the Laplace posterior's covariance, together with the provenance of
/// that covariance.
enum LaplaceDrawFactor {
    /// A published covariance `V = L Lᵀ` (the smoothing-corrected `Vp` or the
    /// conditional `Vb`) factored directly: `δ = L ε`.
    Covariance {
        lower: Array2<f64>,
        source: InferenceCovarianceMode,
    },
    /// `Vb = cov_scale·H⁻¹` through the precision's factor `H = L Lᵀ`:
    /// `δ = √cov_scale · L⁻ᵀ ε`. Last resort, for a fit that persists no
    /// covariance matrix; it needs the engine family's scalar scale.
    Precision {
        lower: Array2<f64>,
        sqrt_cov_scale: f64,
    },
}

impl LaplaceDrawFactor {
    /// Factor a published `p × p` covariance, naming which one it is.
    fn from_covariance(
        covariance: &Array2<f64>,
        p: usize,
        source: InferenceCovarianceMode,
        rationale: &str,
    ) -> Result<Self, String> {
        let label = source.as_str();
        if covariance.nrows() != p || covariance.ncols() != p {
            return Err(format!(
                "{rationale}: {label} covariance is {}x{}, expected {}x{}",
                covariance.nrows(),
                covariance.ncols(),
                p,
                p
            ));
        }
        let chol = covariance.cholesky(Side::Lower).map_err(|err| {
            format!("{rationale}: Cholesky factorisation of the {label} covariance failed: {err:?}")
        })?;
        Ok(Self::Covariance {
            lower: chol.lower_triangular(),
            source,
        })
    }

    fn apply(&self, eps: &Array1<f64>, delta: &mut Array1<f64>) {
        match self {
            Self::Covariance { lower, .. } => {
                let p = eps.len();
                for i in 0..p {
                    let mut acc = 0.0;
                    for j in 0..=i {
                        acc += lower[(i, j)] * eps[j];
                    }
                    delta[i] = acc;
                }
            }
            Self::Precision {
                lower,
                sqrt_cov_scale,
            } => {
                back_substitution_lower_transpose_guarded_into(lower, eps, delta);
                delta.mapv_inplace(|value| value * sqrt_cov_scale);
            }
        }
    }

    fn covariance_source(&self) -> InferenceCovarianceMode {
        match self {
            Self::Covariance { source, .. } => *source,
            Self::Precision { .. } => InferenceCovarianceMode::Conditional,
        }
    }
}

#[inline]
fn sample_standard_normal<R: rand::Rng + ?Sized>(rng: &mut R) -> f64 {
    // Box-Muller transform — sufficient for posterior-mean-style sampling.
    // The same construction is used by the NUTS warmup; keeping it in
    // sync avoids two divergent gaussian RNG paths inside the engine.
    // `random::<f64>()` lies in [0, 1); its complement lies in (0, 1], so `ln u1` is finite.
    let u1 = 1.0 - rng.random::<f64>();
    let u2 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StandardPosteriorRoute {
    BoundedLatent,
    InequalityTruncated,
    GaussianClosedForm,
    UnconstrainedNuts,
}

fn standard_posterior_route(
    has_bounded: bool,
    declares_linear_inequality: bool,
    has_link_wiggle: bool,
    has_persisted_inequality: bool,
    gaussian_identity: bool,
) -> Result<StandardPosteriorRoute, String> {
    if has_bounded && has_persisted_inequality {
        return Err(
            "standard posterior sampling does not support a model that combines bounded() latent \
             coordinates with linear inequality constraints"
                .to_string(),
        );
    }
    if has_persisted_inequality {
        return Ok(StandardPosteriorRoute::InequalityTruncated);
    }
    if has_link_wiggle || declares_linear_inequality {
        return Err(
            "standard constrained-coefficient posterior: the fitted model declares inequality \
             constraints but has no persisted inequality-truncated posterior identity; refit with \
             the current schema"
                .to_string(),
        );
    }
    if has_bounded {
        return Ok(StandardPosteriorRoute::BoundedLatent);
    }
    if gaussian_identity {
        return Ok(StandardPosteriorRoute::GaussianClosedForm);
    }
    Ok(StandardPosteriorRoute::UnconstrainedNuts)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LaplaceFallbackRoute {
    InequalityTruncated,
    UnconstrainedGaussian,
}

/// Whether a model class with no exact NUTS implementation may draw from the
/// UNCONSTRAINED Laplace Gaussian, or must draw from the persisted
/// inequality-truncated posterior instead (#2536).
///
/// This is [`standard_posterior_route`]'s shape (#2438) applied to the fallback
/// arms of [`sample_saved_model`], and it deliberately does NOT decide on
/// `constrained_posterior.is_some()` alone.
///
/// `gam-custom-family`'s covariance assembly returns `constrained_posterior:
/// None` for a genuinely CONSTRAINED fit whose ambient posterior precision is
/// not positive definite — the #2442 decline, whose own comment records that a
/// consumer cannot tell that state apart from an unconstrained fit. A presence
/// test would therefore send exactly the hardest constrained fits to the
/// unconstrained Gaussian: this issue's defect, relocated onto a narrower path
/// where it would be harder to find. What separates the two states is whether
/// the model DECLARES a cone, so a declared cone with no persisted identity is
/// an error rather than a quiet fallback.
fn laplace_fallback_route(
    declares_linear_inequality: bool,
    has_link_wiggle: bool,
    has_persisted_inequality: bool,
) -> Result<LaplaceFallbackRoute, String> {
    if has_persisted_inequality {
        return Ok(LaplaceFallbackRoute::InequalityTruncated);
    }
    if has_link_wiggle || declares_linear_inequality {
        return Err(
            "the fitted model declares inequality constraints but carries no persisted \
             inequality-truncated posterior identity, so a Laplace-Gaussian draw would put mass \
             outside the cone the fit certified (a negative monotone-wiggle coefficient is a \
             non-monotone warp the model cannot produce); refit with the current schema, or read \
             the covariance decline this fit recorded"
                .to_string(),
        );
    }
    Ok(LaplaceFallbackRoute::UnconstrainedGaussian)
}

/// `laplace_gaussian_fallback` for the model classes that can carry a
/// coefficient cone, routed through the persisted truncated posterior whenever
/// the fit certified one.
///
/// The truncated draw itself is class-agnostic: [`sample_standard_truncated`]
/// consumes the persisted mode, ambient centre and `Aβ ≥ b` and nothing that is
/// specific to a `Standard` fit, so these arms reuse it rather than growing a
/// second implementation of the same law.
fn constrained_laplace_fallback(
    model: &SavedModel,
    cfg: &NutsConfig,
    rationale: &'static str,
) -> Result<NutsResult, String> {
    validate_nuts_config(cfg).map_err(String::from)?;
    let fit = fit_result_from_saved_model_for_prediction(model)?;
    // A saved artifact with no resolved term specification cannot be asked what
    // it declares. `has_link_wiggle` is read from the model itself and still
    // applies, and it is the signal that matters for these classes, so a
    // missing specification narrows the refusal check rather than disabling the
    // route.
    let declares_linear_inequality = model
        .resolved_termspec
        .as_ref()
        .map(|saved_spec| {
            saved_spec
                .linear_terms
                .iter()
                .any(|term| term.coefficient_min.is_some() || term.coefficient_max.is_some())
                || saved_spec
                    .smooth_terms
                    .iter()
                    .any(|term| !term.shape.is_none())
        })
        .unwrap_or(false);
    let has_persisted_inequality = fit
        .geometry
        .as_ref()
        .and_then(|geometry| geometry.constrained_posterior.as_ref())
        .is_some();
    let route = laplace_fallback_route(
        declares_linear_inequality,
        model.has_link_wiggle(),
        has_persisted_inequality,
    )
    .map_err(|reason| format!("{rationale}: {reason}"))?;
    match route {
        LaplaceFallbackRoute::InequalityTruncated => {
            // `sample_standard_truncated` reads the persisted mode, ambient
            // centre and `Aβ ≥ b` from the geometry and whitens with the fit's
            // penalised Hessian. Those agree only while the geometry and the
            // reported coefficient vector share one coordinate frame. The
            // survival location-scale finalizer composes a finalization gauge
            // onto the geometry it forwards, so this is a real precondition on
            // this path and not a formality — and a gauge that rotates without
            // changing the dimension would produce draws in the wrong
            // coordinates while every length check still passed. Assert it.
            let geometry = fit.geometry.as_ref().ok_or_else(|| {
                format!("{rationale}: a persisted inequality identity requires a coefficient geometry")
            })?;
            if !geometry.coefficient_gauge.is_identity() {
                return Err(format!(
                    "{rationale}: the fit carries an inequality-truncated posterior in a gauged \
                     coefficient frame, and the truncated draw is only defined where that frame \
                     is the one the reported coefficients live in; sampling here would return \
                     draws in the wrong coordinates, so it is declined rather than approximated"
                ));
            }
            sample_standard_truncated(&fit, cfg)
        }
        LaplaceFallbackRoute::UnconstrainedGaussian => {
            laplace_gaussian_fallback(model, cfg, rationale)
        }
    }
}

fn sample_standard(
    model: &SavedModel,
    data: ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
    training_headers: Option<&Vec<String>>,
    mut likelihood: LikelihoodSpec,
    cfg: &NutsConfig,
) -> Result<NutsResult, String> {
    let fit = fit_result_from_saved_model_for_prediction(model)?;
    let saved_spec = model.resolved_termspec.as_ref().ok_or_else(|| {
        "standard posterior sampling requires a frozen fitted term specification; refit".to_string()
    })?;
    let has_bounded = saved_spec.linear_terms.iter().any(|term| {
        matches!(
            term.coefficient_geometry,
            LinearCoefficientGeometry::Bounded { .. }
        )
    });
    let declares_linear_inequality = saved_spec
        .linear_terms
        .iter()
        .any(|term| term.coefficient_min.is_some() || term.coefficient_max.is_some())
        || saved_spec
            .smooth_terms
            .iter()
            .any(|term| !term.shape.is_none());
    let constrained_posterior = fit
        .geometry
        .as_ref()
        .and_then(|geometry| geometry.constrained_posterior.as_ref());

    // The fitted posterior identity is the dispatch authority. Formula
    // inspection is deliberately only a refusal check for a malformed/stale
    // artifact: it must never manufacture constraints or let a model-level
    // LinkWiggle block bypass the saved `Aθ ≥ b` cone (#2438).
    let route = standard_posterior_route(
        has_bounded,
        declares_linear_inequality,
        model.has_link_wiggle(),
        constrained_posterior.is_some(),
        likelihood.is_gaussian_identity(),
    )?;
    // Every route but the closed form draws from the Gaussian working
    // likelihood's own posterior (its Hessian, or NUTS on its log density).
    // An expectile fit has no such likelihood: its coefficient uncertainty is
    // the published Newey–Powell sandwich, which only the closed form reads.
    if let gam_models::inference::model::FittedEstimator::Expectile { tau } = model.estimator()
        && route != StandardPosteriorRoute::GaussianClosedForm
    {
        return Err(format!(
            "expectile(tau={tau}) posterior sampling draws from the published sandwich \
             covariance, which has no inequality-truncated or bounded-coefficient sampler; \
             this fit's constrained coefficients would be drawn from the Gaussian working \
             likelihood instead"
        ));
    }
    match route {
        StandardPosteriorRoute::InequalityTruncated => {
            return sample_standard_truncated(&fit, cfg);
        }
        StandardPosteriorRoute::GaussianClosedForm => {
            return laplace_gaussian_fallback(model, cfg, "standard gaussian posterior");
        }
        StandardPosteriorRoute::BoundedLatent | StandardPosteriorRoute::UnconstrainedNuts => {}
    }

    let parsed = parse_formula(&model.formula)?;
    let y_col = resolve_role_col(col_map, &parsed.response, "response")?;
    let y = data.column(y_col).to_owned();
    let spec = resolve_termspec_for_prediction(
        &model.resolved_termspec,
        training_headers,
        col_map,
        "resolved_termspec",
    )?;
    let design = build_term_collection_design(data, &spec)
        .map_err(|e| format!("failed to build term collection design: {e}"))?;

    // bounded() coefficients live on a nonlinear latent-logit chart rather
    // than in the linear inequality polytope above. Keep their exact
    // push-forward sampler separate.
    if route == StandardPosteriorRoute::BoundedLatent {
        let bounded_columns: Vec<gam_models::fit_orchestration::drivers::BoundedSampleColumn> =
            spec.linear_terms
                .iter()
                .enumerate()
                .filter_map(|(j, term)| match term.coefficient_geometry {
                    LinearCoefficientGeometry::Bounded { min, max, .. } => Some(
                        gam_models::fit_orchestration::drivers::BoundedSampleColumn {
                            col_idx: design.intercept_range.end + j,
                            min,
                            max,
                        },
                    ),
                    LinearCoefficientGeometry::Unconstrained => None,
                })
                .collect();
        return sample_standard_bounded(model, cfg, &bounded_columns);
    }

    // Unconstrained non-Gaussian GLM — exact NUTS over the raw design, under
    // the SAME prior weights the fit optimized (#2245 finding 16).
    let weights = saved_prior_weights(model, data, col_map)?;
    let dense_design_hmc = design
        .design
        .try_to_dense_governed("saved standard model HMC design")
        .map_err(|error| error.to_string())?;
    let p = dense_design_hmc.ncols();
    // Both current dense sampler routes retain one additional n×p design:
    // NUTS owns an Arc copy and Pólya-Gamma owns its row-scaled workspace.
    // Reserve that simultaneous copy now and keep the charge through the call.
    let sampler_design_copy_reservation = MemoryGovernor::global()
        .try_reserve_dense_f64(
            dense_design_hmc.nrows(),
            dense_design_hmc.ncols(),
            "saved standard model sampler design copy",
        )
        .map_err(|error| error.to_string())?;
    // Refresh the NB overdispersion `theta` from the fit's jointly-estimated
    // `theta_hat` before sampling. The construction seed stored on the family
    // spec (`theta: 1.0`) only seeds the inner solve; the NUTS NB log-likelihood
    // / score (`src/inference/hmc.rs`) reads `theta` straight off this spec, so
    // leaving the seed in place over-states `Var(y) = μ + μ²/θ` and inflates
    // every coefficient's posterior SD (#1463 — the HMC sibling of the
    // replicate-path bug #1124). `theta_fixed` NB carries the user's exact value
    // in both the spec and the scale metadata, so this refresh is a no-op there.
    // Mirrors how the replicate path reads `theta_hat` via the canonical
    // `family_noise_parameter` helper (`negbin_theta().or(seed)`).
    refresh_negbin_theta_for_sampling(&mut likelihood, fit.likelihood_scale);
    if fit.beta.len() != p {
        return Err(format!(
            "standard sample: saved model has {} coefficients but rebuilt design has {} columns",
            fit.beta.len(),
            p,
        ));
    }
    if fit.lambdas.len() != design.penalties.len() {
        return Err(format!(
            "standard sample: saved model has {} lambdas but rebuilt design has {} penalties",
            fit.lambdas.len(),
            design.penalties.len(),
        ));
    }
    let penalty =
        weighted_blockwise_penalty_sum(&design.penalties, fit
            .lambdas
            .as_slice()
            .expect("owned Array1 is contiguous, so as_slice always succeeds"), p);

    let saved_offset_vec = saved_offset(model, data, col_map)?;
    let base_offset =
        saved_offset_vec.unwrap_or_else(|| Array1::<f64>::zeros(design.design.nrows()));
    let offset_vec = design
        .compose_offset(base_offset.view(), "saved standard model sampling")
        .map_err(|error| error.to_string())?;
    // `η = Xβ` exactly when the composed offset is identically zero, and that
    // is the premise the Pólya-Gamma Gibbs route checks by `offset.is_none()`.
    // Handing it a zero vector instead of `None` sent every Bernoulli-logit
    // fit — offset or not — to NUTS, and the documented Gibbs route was dead
    // (found by #2778's badge test). A genuinely non-zero offset still routes
    // to NUTS, which carries it through.
    let offset = offset_vec
        .iter()
        .any(|value| *value != 0.0)
        .then(|| offset_vec.view());

    let result = run_nuts_sampling_flattened_family(
        likelihood,
        GlmFlatInputs {
            x: dense_design_hmc.view(),
            y: y.view(),
            weights: weights.view(),
            penalty_matrix: penalty.view(),
            mode: fit.beta.view(),
            hessian: explicit_fit_hessian_for_whitening(&fit, p, "saved standard model")?.view(),
            likelihood_scale: fit.likelihood_scale,
            dispersion: resolved_fit_dispersion(&fit, "standard saved-model NUTS")?,
            firth_bias_reduction: fit.artifacts.firth_bias_reduction,
            offset,
        },
        cfg,
    )
    .map_err(|e| format!("NUTS sampling failed: {e}"));
    drop(sampler_design_copy_reservation);
    let mut result = result?;
    recolor_to_smoothing_corrected_covariance(
        &mut result,
        fit.beta_covariance(),
        fit.beta_covariance_corrected(),
    )?;
    Ok(result)
}

/// Carry the smoothing-parameter uncertainty into exact-likelihood draws
/// conditional on `ρ̂`, so `sample()` describes the same smoothing-corrected
/// posterior `summary()` and `predict(se=True)` publish for every family.
///
/// NUTS / Pólya-Gamma Gibbs target `π(β | ρ̂, y)`, whose Laplace covariance is
/// the published conditional `Vb`. The published corrected `V_c` integrates
/// over `ρ` — first-order `Vb + J V_ρ Jᵀ`, or the sigma-point cubature
/// `E_ρ[φH⁻¹] + Cov_ρ[β̂(ρ)]`, which can sit below `Vb` in directions where
/// the curvature grows with `λ`. Every draw is mapped through the linear
/// optimal-transport map between the two Gaussians,
///
/// ```text
///     β ↦ β̄ + T (β − β̄),   T = Vb^{-1/2} (Vb^{1/2} V_c Vb^{1/2})^{1/2} Vb^{-1/2},
/// ```
///
/// the unique symmetric positive semi-definite `T` with `T Vb T = V_c`, about
/// the draws' own mean `β̄`. Draws with covariance `Vb` therefore leave with
/// covariance `V_c` in either direction of change, while the exact conditional
/// shape (skew, saturation) is carried through the linear map.
///
/// A fit that publishes no corrected covariance (a typed absence recorded at
/// fit time) keeps its conditional draws and provenance; a fit with no
/// smoothing coordinate publishes `V_c = Vb`, so its draws are already the
/// corrected posterior.
fn recolor_to_smoothing_corrected_covariance(
    result: &mut NutsResult,
    conditional: Option<&Array2<f64>>,
    corrected: Option<&Array2<f64>>,
) -> Result<(), String> {
    const CONTEXT: &str = "standard posterior smoothing-parameter correction";
    let Some(corrected) = corrected else {
        return Ok(());
    };
    let conditional = conditional.ok_or_else(|| {
        format!("{CONTEXT}: the fit publishes a corrected covariance but no conditional one")
    })?;
    let p = result.samples.ncols();
    for (name, matrix) in [("conditional", conditional), ("corrected", corrected)] {
        if matrix.nrows() != p || matrix.ncols() != p {
            return Err(format!(
                "{CONTEXT}: {name} covariance is {}x{}, expected {p}x{p}",
                matrix.nrows(),
                matrix.ncols(),
            ));
        }
    }
    if !std::ptr::eq(conditional, corrected) {
        let (conditional_values, conditional_vectors) =
            symmetric_eigh(conditional, CONTEXT, "conditional")?;
        if let Some(value) = conditional_values.iter().find(|value| **value <= 0.0) {
            return Err(format!(
                "{CONTEXT}: conditional covariance has eigenvalue {value:e}; it is not positive \
                 definite"
            ));
        }
        let root = symmetric_function(&conditional_values, &conditional_vectors, f64::sqrt);
        let inverse_root =
            symmetric_function(&conditional_values, &conditional_vectors, |v| v.sqrt().recip());
        let (inner_values, inner_vectors) =
            symmetric_eigh(&root.dot(corrected).dot(&root), CONTEXT, "whitened corrected")?;
        // `V_c` may be rank-deficient in principle; eigenvalues inside the
        // eigensolver's round-off band `p·ε·μ_max` are that null space, while a
        // negative eigenvalue beyond it means `V_c` is not a covariance.
        let largest = inner_values.iter().fold(0.0_f64, |acc, &value| acc.max(value.abs()));
        let round_off = p as f64 * f64::EPSILON * largest;
        if let Some(value) = inner_values.iter().find(|value| **value < -round_off) {
            return Err(format!(
                "{CONTEXT}: corrected covariance has eigenvalue {value:e} below the round-off \
                 band -{round_off:e}; it is not a covariance"
            ));
        }
        let inner_root = symmetric_function(&inner_values, &inner_vectors, |v| v.max(0.0).sqrt());
        let transport = inverse_root.dot(&inner_root).dot(&inverse_root);

        let centre = result
            .samples
            .mean_axis(ndarray::Axis(0))
            .ok_or_else(|| format!("{CONTEXT}: sampler returned no draws"))?;
        let centred = &result.samples - &centre;
        // `T` is symmetric, so `(T (β − β̄))ᵀ` for every row is `(β − β̄)ᵀ T`.
        result.set_samples(centred.dot(&transport) + &centre);
    }
    result.covariance = InferenceCovarianceMode::SmoothingCorrected;
    Ok(())
}

fn symmetric_eigh(
    matrix: &Array2<f64>,
    context: &str,
    name: &str,
) -> Result<(Array1<f64>, Array2<f64>), String> {
    let symmetric = (matrix + &matrix.t()) * 0.5;
    symmetric
        .eigh(Side::Lower)
        .map_err(|err| format!("{context}: eigendecomposition of the {name} covariance failed: {err}"))
}

/// `U f(Λ) Uᵀ` for a symmetric matrix with eigendecomposition `U Λ Uᵀ`.
fn symmetric_function(
    eigenvalues: &Array1<f64>,
    eigenvectors: &Array2<f64>,
    function: impl Fn(f64) -> f64,
) -> Array2<f64> {
    let scaled = eigenvectors * &eigenvalues.mapv(function);
    scaled.dot(&eigenvectors.t())
}

/// Exact posterior draws for a standard GLM with `bounded()` coefficients.
///
/// The bounded coefficients are sampled on their natural latent (logit) scale —
/// where the Laplace approximation is Gaussian — and every draw is pushed
/// through the exact interval map so user-scale draws always lie strictly inside
/// `[min, max]` and carry the boundary-induced skew. Non-bounded coefficients
/// are drawn as the ordinary Gaussian Laplace component of the same joint
/// posterior, so cross-coefficient correlations with the bounded columns are
/// preserved (the latent precision is the full `H_latent = J H_user J`).
fn sample_standard_bounded(
    model: &SavedModel,
    cfg: &NutsConfig,
    bounded_columns: &[gam_models::fit_orchestration::drivers::BoundedSampleColumn],
) -> Result<NutsResult, String> {
    validate_nuts_config(cfg).map_err(String::from)?;
    let fit = fit_result_from_saved_model_for_prediction(model)?;
    let mode = fit.beta.clone();
    let p = mode.len();
    if p == 0 {
        return Err(
            "standard bounded-coefficient posterior: cannot sample from an empty coefficient vector"
                .to_string(),
        );
    }
    // The bounded fit exports the UNSCALED user-scale penalized Hessian; the
    // latent sampler reconstructs the latent precision from it via the exact
    // inverse delta-method. (`explicit_fit_hessian_for_whitening` returns this
    // same user-scale penalized Hessian for a saved standard fit.)
    let user_hessian =
        explicit_fit_hessian_for_whitening(&fit, p, "saved standard bounded-coefficient model")?;
    // The exported Hessian carries unit implicit dispersion, so the latent
    // posterior covariance is `cov_scale·H_latent⁻¹` with `cov_scale` the
    // coefficient-covariance scale the fit used for `Vb` (`σ̂²` for a profiled
    // Gaussian, `1` for fixed-scale Binomial). Re-applying `√cov_scale` here
    // keeps the draw spread identical to the reported `summary().std_error`
    // (gam#1514); the truncated-constraint path does the analogous √φ lift.
    let sqrt_cov_scale =
        sampling_sqrt_covariance_scale(&fit, "standard bounded-coefficient posterior")?;
    let n_total = cfg.n_samples.saturating_mul(NUTS_CHAINS);
    let samples = gam_models::fit_orchestration::drivers::sample_bounded_latent_posterior_internal(
        &mode,
        user_hessian,
        bounded_columns,
        n_total,
        sqrt_cov_scale,
        chain_stream_seed(cfg.seed, 0, 0xB0DD_ED5E_ED90_1A7Cu64),
    )
    .map_err(|e| format!("standard bounded-coefficient posterior sampling failed: {e}"))?;

    let posterior_mean = samples
        .mean_axis(ndarray::Axis(0))
        .unwrap_or_else(|| Array1::<f64>::zeros(p));
    let posterior_std = samples.std_axis(ndarray::Axis(0), 1.0);

    Ok(NutsResult {
        samples,
        posterior_mean,
        posterior_std,
        rhat: 1.0,
        ess: n_total as f64,
        converged: true,
        warmup_transitions: 0,
        sampler: PosteriorSampler::Laplace,
        covariance: InferenceCovarianceMode::Conditional,
    })
}

/// Exact posterior draws for a standard GLM whose coefficients carry linear
/// *inequality* constraints `A β ≥ b` — `nonnegative()` / `linear(min,max)` /
/// `linear(min=, max=)` box bounds on a parametric term (#1507) and the
/// monotone/convex/concave shape cone `γ_j ≥ 0` on a spline (#1509).
///
/// The posterior is the Laplace Gaussian `N(mode, φ·H⁻¹)` *truncated* to the
/// feasible polytope. For a Gaussian-identity model this is the exact
/// posterior; for a non-Gaussian GLM it is the constraint-respecting Laplace
/// approximation — the same modelling choice the `bounded()` term makes. The
/// draws are produced by exact reflective Hamiltonian Monte Carlo
/// ([`crate::truncated_gaussian`]), so every draw is feasible and each draw's
/// marginal law is exactly the truncated Gaussian. Successive draws are only
/// independent when the quarter-period trajectory hits no wall; whenever a
/// constraint is active at the mode the trajectory reflects on every draw and
/// consecutive draws are autocorrelated, so `rhat`/`ess` are MEASURED with the
/// split-chain Gelman–Rubin diagnostic rather than asserted.
fn sample_standard_truncated(
    fit: &gam_solve::estimate::UnifiedFitResult,
    cfg: &NutsConfig,
) -> Result<NutsResult, String> {
    validate_nuts_config(cfg).map_err(String::from)?;
    // Consume the persisted inequality-truncated posterior identity (#2417 /
    // #2419) rather than re-deriving it from the rebuilt design: the reported
    // coefficient vector is the feasible KKT mode, which is NOT the ambient
    // Gaussian centre the truncated law is centred on whenever a constraint is
    // active. Both, and the exact `A β ≥ b`, come from the fit.
    let geometry = fit.geometry.as_ref().ok_or_else(|| {
        "standard constrained-coefficient posterior: saved fit has no coefficient geometry"
            .to_string()
    })?;
    let constrained = geometry.constrained_posterior.as_ref().ok_or_else(|| {
        "standard constrained-coefficient posterior: saved fit has constraints but no persisted \
         inequality-truncated posterior identity; refit with the current schema"
            .to_string()
    })?;
    let mode = constrained.mode.clone();
    let center = constrained.unconstrained_center()?.clone();
    let p = mode.len();
    if p == 0 {
        return Err(
            "standard constrained-coefficient posterior: cannot sample from an empty coefficient \
             vector"
                .to_string(),
        );
    }
    // The saved standard fit exports the unscaled user-scale penalised Hessian
    // `H`; the truncated sampler whitens with its Cholesky and re-applies the
    // √(coefficient covariance scale) so the posterior covariance is
    // `cov_scale·H⁻¹`, identical to the unconstrained Gaussian/bounded paths
    // (#679): the scale is φ for Gaussian-like families and 1 for
    // Gamma/Tweedie/NB, whose IRLS weights already carry the full Fisher
    // information — re-applying the response φ there would shrink or inflate
    // every constrained interval by √φ.
    let penalized_hessian =
        explicit_fit_hessian_for_whitening(&fit, p, "saved standard constrained model")?;
    let sqrt_cov_scale =
        sampling_sqrt_covariance_scale(&fit, "standard constrained-coefficient posterior")?;

    // Diagnosed in the active frame the chains move in: a rectangular gauge can
    // add deterministic raw coordinates, whose zero variance has no R-hat.
    let mut result = sample_truncated_gaussian_posterior(
        &center,
        &mode,
        penalized_hessian,
        sqrt_cov_scale,
        &constrained.constraints,
        cfg.n_samples,
        chain_stream_seed(cfg.seed, 0, 0x7290_C047_5D6E_B14Du64),
    )?
    .into_result(PosteriorSampler::TruncatedLaplaceHmc);

    // Public draws use the saved/raw coefficient order. The persisted
    // inequalities and precision live in the gauge's active frame, so sample
    // there and then apply the exact affine section β_saved = Tθ_active + a.
    if !geometry.coefficient_gauge.is_identity() {
        result.set_samples(lift_active_samples_to_saved(
            &result.samples,
            &geometry.coefficient_gauge,
        )?);
    }
    if result.samples.ncols() != fit.beta.len() {
        return Err(format!(
            "standard constrained-coefficient posterior: gauge lifted {} coefficients but \
             the saved fit reports {}",
            result.samples.ncols(),
            fit.beta.len(),
        ));
    }
    Ok(result)
}

fn lift_active_samples_to_saved(
    active_samples: &Array2<f64>,
    gauge: &gam_problem::gauge::Gauge,
) -> Result<Array2<f64>, String> {
    gauge
        .validate()
        .map_err(|reason| format!("constrained posterior gauge is invalid: {reason}"))?;
    if active_samples.ncols() != gauge.reduced_total() {
        return Err(format!(
            "constrained posterior produced {} active coefficients but the gauge expects {}",
            active_samples.ncols(),
            gauge.reduced_total(),
        ));
    }
    let mut saved = active_samples.dot(&gauge.t_full.t());
    for mut draw in saved.rows_mut() {
        draw += &gauge.affine_shift;
    }
    validate_all_finite(
        "saved-coordinate constrained posterior draws",
        saved.iter().copied(),
    )?;
    Ok(saved)
}

/// Posterior draws for a one-hazard Royston-Parmar or Weibull fit, from its exact
/// posterior at the fitted smoothing parameters. Every other survival likelihood
/// draws from its Laplace law.
///
/// The model is rebuilt on the supplied rows as the fit built it: the time basis
/// centred at the saved anchor, the time wiggle on the baseline offsets alone,
/// the prior weights, and the user's offset beside the covariate design's own.
/// A Royston-Parmar fit holds every time coefficient at `≥ 0`, which keeps the
/// cumulative hazard increasing between and beyond the observed times, so the
/// chains reflect off that cone.
fn sample_survival(
    model: &SavedModel,
    data: ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
    training_headers: Option<&Vec<String>>,
    cfg: &NutsConfig,
) -> Result<NutsResult, String> {
    let likelihood_mode = require_saved_survival_likelihood_mode(model)?;
    let weibull = match likelihood_mode {
        SurvivalLikelihoodMode::Transformation => false,
        SurvivalLikelihoodMode::Weibull => true,
        SurvivalLikelihoodMode::Latent
        | SurvivalLikelihoodMode::LatentBinary
        | SurvivalLikelihoodMode::LocationScale
        | SurvivalLikelihoodMode::MarginalSlope => {
            return constrained_laplace_fallback(model, cfg, "survival posterior fallback");
        }
    };
    if model.survival_cause_count.unwrap_or(1) > 1 {
        return constrained_laplace_fallback(model, cfg, "competing-risks posterior fallback");
    }
    if let Some(spec) = model.survivalspec.as_deref()
        && !spec.eq_ignore_ascii_case("net")
    {
        return Err(format!(
            "saved survival spec '{spec}' is not supported by the one-hazard survival engine; \
             refit a net survival model"
        ));
    }
    let fit = fit_result_from_saved_model_for_prediction(model)?;

    let n = data.nrows();
    let time_cols = resolve_saved_survival_time_columns(model, col_map)?;
    let event_name = model
        .survival_event
        .as_ref()
        .ok_or("survival model missing event column metadata")?;
    let event_col = resolve_role_col(col_map, event_name, "event")?;
    let mut age_entry = Array1::<f64>::zeros(n);
    let mut age_exit = Array1::<f64>::zeros(n);
    for i in 0..n {
        (age_entry[i], age_exit[i]) = normalize_survival_time_pair(
            time_cols.row_entry_time(data, i),
            data[[i, time_cols.exit_col]],
            i,
        )?;
    }
    let event_target = data.column(event_col).mapv(|event| u8::from(event >= 0.5));

    let termspec = resolve_termspec_for_prediction(
        &model.resolved_termspec,
        training_headers,
        col_map,
        "resolved_termspec",
    )?;
    let clipped = model.axis_clip_to_training_ranges(data, col_map);
    let covariates =
        build_term_collection_design(clipped.as_ref().map_or(data, |c| c.view()), &termspec)
            .map_err(|e| format!("failed to build survival design: {e}"))?;
    let p_cov = covariates.design.ncols();

    let time_cfg = load_survival_time_basis_config_from_model(model)?;
    let mut time_build = build_survival_time_basis(&age_entry, &age_exit, time_cfg, None)?;
    let anchor = model
        .survival_time_anchor
        .ok_or("saved survival model missing survival_time_anchor")?;
    let p_base = time_build.x_exit_time.ncols();
    if p_base > 0 {
        let resolved = resolved_survival_time_basis_config_from_build(
            &time_build.basisname,
            time_build.degree,
            time_build.knots.as_ref(),
            time_build.keep_cols.as_ref(),
        )?;
        center_survival_time_designs_at_anchor(
            &mut time_build.x_entry_time,
            &mut time_build.x_exit_time,
            &evaluate_survival_time_basis_row(anchor, &resolved)?,
        )?;
    }
    // A Weibull fit without a time wiggle carries its whole baseline in its
    // coefficients. The scale and shape it saves describe them.
    let baseline_cfg = if weibull && !model.has_baseline_time_wiggle() {
        SurvivalBaselineConfig {
            target: SurvivalBaselineTarget::Linear,
            scale: None,
            shape: None,
            rate: None,
            makeham: None,
        }
    } else {
        saved_survival_runtime_baseline_config(model)?
    };
    let (mut eta_offset_entry, mut eta_offset_exit, derivative_offset_exit) =
        build_survival_time_offsets_for_likelihood(
            &age_entry,
            &age_exit,
            &baseline_cfg,
            likelihood_mode,
            None,
        )?;

    let dense = |design: &gam_linalg::matrix::DesignMatrix, what: &str| {
        design.try_to_dense_by_chunks(&format!("saved survival {what} design"))
    };
    let mut time_entry = dense(&time_build.x_entry_time, "entry-time")?;
    let mut time_exit = dense(&time_build.x_exit_time, "exit-time")?;
    let mut time_derivative = dense(&time_build.x_derivative_time, "derivative-time")?;
    let mut penalties: Vec<(Array2<f64>, std::ops::Range<usize>, usize)> = time_build
        .penalties
        .into_iter()
        .zip(time_build.nullspace_dims)
        .map(|(matrix, nullspace_dim)| (matrix, 0..p_base, nullspace_dim))
        .collect();
    if let Some((entry, exit, derivative)) = saved_baseline_timewiggle_components(
        &eta_offset_entry,
        &eta_offset_exit,
        &derivative_offset_exit,
        model,
    )? {
        let range = p_base..p_base + exit.ncols();
        penalties.extend(
            saved_timewiggle_penalties(model, &eta_offset_entry, &eta_offset_exit)?
                .into_iter()
                .map(|(matrix, nullspace_dim)| (matrix, range.clone(), nullspace_dim)),
        );
        for (time, wiggle) in [
            (&mut time_entry, entry),
            (&mut time_exit, exit),
            (&mut time_derivative, derivative),
        ] {
            *time = concatenate![Axis(1), *time, wiggle];
        }
    }
    let p_time = time_exit.ncols();
    let p = p_time + p_cov;
    penalties.extend(
        covariate_penalty_blocks(
            &covariates.penalties,
            &covariates.nullspace_dims,
            p_cov,
            p_time,
        )
        .into_iter()
        .map(|block| (block.matrix.clone(), block.range, block.nullspace_dim)),
    );
    if fit.lambdas.len() != penalties.len() || fit.beta.len() != p {
        return Err(format!(
            "the saved survival model has {} smoothing parameters and {} coefficients, but its \
             specification rebuilds {} penalties and {p} coefficients; refit it",
            fit.lambdas.len(),
            fit.beta.len(),
            penalties.len(),
        ));
    }
    let penalties = penalties
        .into_iter()
        .zip(&fit.lambdas)
        .map(|((matrix, range, nullspace_dim), &lambda)| PenaltyBlock {
            matrix,
            lambda,
            range,
            nullspace_dim,
        })
        .collect();

    // Covariates enter the cumulative hazard at entry and at exit alike, and not
    // its time derivative.
    for eta in [&mut eta_offset_entry, &mut eta_offset_exit] {
        *eta += &covariates.affine_offset;
        if let Some(offset) = saved_offset(model, data, col_map)? {
            *eta += &offset;
        }
    }
    let mut survival = working_model_from_time_covariateshared(
        PenaltyBlocks::new(penalties),
        SurvivalMonotonicityPenalty { tolerance: 0.0 },
        SurvivalSpec::Net,
        RoystonParmarSharedTimeCovariateInputs {
            age_entry: age_entry.view(),
            age_exit: age_exit.view(),
            event_target: event_target.view(),
            event_competing: Array1::zeros(n).view(),
            weights: saved_prior_weights(model, data, col_map)?.view(),
            time_entry,
            time_exit,
            time_derivative,
            covariates: Arc::new(dense(&covariates.design, "covariate")?),
            monotonicity_constraint_rows: None,
            monotonicity_constraint_offsets: None,
            eta_offset_entry: Some(eta_offset_entry.view()),
            eta_offset_exit: Some(eta_offset_exit.view()),
            derivative_offset_exit: Some(derivative_offset_exit.view()),
        },
    )
    .map_err(|e| format!("failed to construct survival model: {e}"))?;
    let cone = if weibull || p_time == 0 {
        None
    } else {
        survival
            .set_structural_monotonicity(true, p_time)
            .map_err(|e| format!("failed to enable structural monotonicity: {e}"))?;
        let mut normals = Array2::<f64>::zeros((p_time, p));
        normals.diag_mut().fill(1.0);
        Some(LinearInequalityConstraints::new(normals, Array1::zeros(p_time))?)
    };

    // The reference is the Newton expansion at the fit's mode. A cone fit
    // publishes its posterior mean as the coefficients and keeps the mode beside
    // them.
    let mode = fit
        .geometry
        .as_ref()
        .and_then(|geometry| geometry.constrained_posterior.as_ref())
        .map_or(&fit.beta, |law| &law.mode);
    let hessian = survival
        .update_state(mode)
        .map_err(|e| format!("failed to evaluate survival state: {e}"))?
        .hessian
        .to_dense();
    let mut gradient = Array1::<f64>::zeros(p);
    survival
        .log_posterior_and_gradient(mode, &mut survival.posterior_workspace(), &mut gradient)
        .map_err(|e| format!("failed to evaluate survival posterior: {e}"))?;
    let newton_step = hessian
        .cholesky(Side::Lower)
        .map_err(|e| format!("survival posterior curvature at the mode: {e:?}"))?
        .solvevec(&gradient);
    let evaluator = || -> LogDensity<'_> {
        let mut workspace = survival.posterior_workspace();
        let survival = &survival;
        Box::new(move |beta, gradient| {
            survival
                .log_posterior_and_gradient(beta, &mut workspace, gradient)
                .ok()
        })
    };
    let draws = sample_reflective_hmc(
        &GaussianReference {
            center: &(mode + &newton_step),
            penalized_hessian: &hessian,
            sqrt_scale: 1.0,
        },
        mode,
        cone.as_ref(),
        Some(&evaluator),
        cfg.n_samples,
        chain_stream_seed(cfg.seed, 0, 0x5C8A_31F7_0D6E_92B4),
    )?;
    let sampler = PosteriorSampler::ReflectiveHmc {
        accepted: draws.accepted,
        proposals: cfg.n_samples * NUTS_CHAINS,
    };
    let mut result = draws.into_result(sampler);
    // A linear map of the draws would carry them across the cone's walls, so only
    // a fit without one takes the smoothing-parameter correction (#3184).
    if cone.is_none() {
        recolor_to_smoothing_corrected_covariance(
            &mut result,
            fit.beta_covariance(),
            fit.beta_covariance_corrected(),
        )?;
    }
    Ok(result)
}

/// The time wiggle's penalties on the saved knots, each with its nullspace
/// dimension, in the fit's order.
fn saved_timewiggle_penalties(
    model: &SavedModel,
    eta_entry: &Array1<f64>,
    eta_exit: &Array1<f64>,
) -> Result<Vec<(Array2<f64>, usize)>, String> {
    let saved = model
        .saved_baseline_time_wiggle()
        .map_err(|e| e.to_string())?
        .ok_or("saved baseline-timewiggle model missing baseline-timewiggle metadata")?;
    let (primary_order, extra_orders) = split_wiggle_penalty_orders(2, &saved.penalty_orders)?;
    let orders: Vec<usize> = std::iter::once(primary_order).chain(extra_orders).collect();
    // The gauge-closure coordinate is decided from what the whole set of orders
    // leaves unpenalized, so they are assembled in one call (gam#2647).
    let block = buildwiggle_block_input_from_orders(
        concatenate![Axis(0), *eta_entry, *eta_exit].view(),
        &Array1::from_vec(saved.knots),
        saved.degree,
        &orders,
        saved.double_penalty,
    )
    .map_err(|e| format!("baseline-timewiggle penalty reconstruction failed: {e}"))?;
    let width = block.design.ncols();
    Ok(block
        .penalties
        .iter()
        .enumerate()
        .map(|(i, penalty)| {
            (
                penalty.to_global(width),
                block.nullspace_dims.get(i).copied().unwrap_or(0),
            )
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_problem::types::LikelihoodScaleMetadata;

    /// Draws whose sample mean is `mean` and whose sample covariance is exactly
    /// `covariance`: standard-normal rows, centred and whitened by their own
    /// sample covariance, then coloured.
    fn draws_with_exact_moments(
        mean: &Array1<f64>,
        covariance: &Array2<f64>,
        n_draws: usize,
        seed: u64,
    ) -> NutsResult {
        let p = mean.len();
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let raw = Array2::from_shape_fn((n_draws, p), |_| sample_standard_normal(&mut rng));
        let raw_mean = raw.mean_axis(ndarray::Axis(0)).expect("draws");
        let centred = &raw - &raw_mean;
        let sample_covariance = centred.t().dot(&centred) / (n_draws as f64 - 1.0);
        let (values, vectors) = symmetric_eigh(&sample_covariance, "test", "sample").expect("eigh");
        let whiten = symmetric_function(&values, &vectors, |v| v.sqrt().recip());
        let (values, vectors) = symmetric_eigh(covariance, "test", "target").expect("eigh");
        let colour = symmetric_function(&values, &vectors, f64::sqrt);
        let samples = centred.dot(&whiten).dot(&colour) + mean;
        NutsResult {
            posterior_mean: samples.mean_axis(ndarray::Axis(0)).expect("draws"),
            posterior_std: samples.std_axis(ndarray::Axis(0), 1.0),
            samples,
            rhat: 1.0,
            ess: n_draws as f64,
            converged: true,
            warmup_transitions: 0,
            sampler: PosteriorSampler::Nuts,
            covariance: InferenceCovarianceMode::Conditional,
        }
    }

    fn sample_covariance(samples: &Array2<f64>) -> Array2<f64> {
        let mean = samples.mean_axis(ndarray::Axis(0)).expect("draws");
        let centred = samples - &mean;
        centred.t().dot(&centred) / (samples.nrows() as f64 - 1.0)
    }

    /// G3: exact-likelihood draws are conditional on `ρ̂`; after the
    /// correction their covariance must be the smoothing-corrected `V_c` that
    /// `summary()` publishes, and the result must say so. `V_c` here is the
    /// cubature shape — wider than `Vb` in one direction and NARROWER in
    /// another — which no additive displacement can reach.
    #[test]
    fn smoothing_correction_gives_draws_the_corrected_covariance() {
        let conditional = ndarray::array![[0.49, 0.2, -0.1], [0.2, 1.0, 0.3], [-0.1, 0.3, 1.96]];
        let widen = ndarray::array![[0.9, -0.2], [0.4, 0.6], [-0.3, 1.1]];
        let mut corrected = &conditional + &widen.dot(&widen.t());
        let narrow = ndarray::array![0.6, -0.5, 0.2];
        for i in 0..3 {
            for j in 0..3 {
                corrected[(i, j)] -= 0.3 * narrow[i] * narrow[j];
            }
        }
        let direction_variance = |covariance: &Array2<f64>| narrow.dot(&covariance.dot(&narrow));
        assert!(direction_variance(&corrected) < direction_variance(&conditional));

        let mean = ndarray::array![0.3, -1.2, 2.0];
        let mut result = draws_with_exact_moments(&mean, &conditional, 500, 7);
        let before = result.samples.clone();
        recolor_to_smoothing_corrected_covariance(&mut result, Some(&conditional), Some(&corrected))
            .expect("SPD covariances must be accepted");
        assert_eq!(result.covariance, InferenceCovarianceMode::SmoothingCorrected);

        let drawn = sample_covariance(&result.samples);
        for i in 0..3 {
            for j in 0..3 {
                approx::assert_abs_diff_eq!(drawn[(i, j)], corrected[(i, j)], epsilon = 1e-10);
            }
            approx::assert_abs_diff_eq!(result.posterior_mean[i], mean[i], epsilon = 1e-10);
            approx::assert_relative_eq!(
                result.posterior_std[i],
                drawn[(i, i)].sqrt(),
                max_relative = 1e-12
            );
        }
        // The map is affine: a draw's position within the conditional cloud
        // (and so the likelihood's shape) is carried through, not resampled.
        let displacement = &result.samples - &before;
        assert!(displacement.iter().any(|value| value.abs() > 1e-3));
    }

    #[test]
    fn smoothing_correction_absent_shared_or_invalid() {
        let identity = Array2::<f64>::eye(2);
        let mean = Array1::<f64>::zeros(2);
        let mut result = draws_with_exact_moments(&mean, &identity, 16, 3);
        let before = result.samples.clone();

        recolor_to_smoothing_corrected_covariance(&mut result, Some(&identity), None)
            .expect("no published correction leaves draws alone");
        assert_eq!(result.samples, before);
        assert_eq!(result.covariance, InferenceCovarianceMode::Conditional);

        // No smoothing coordinate: the fit publishes `Vb` itself as `V_c`.
        recolor_to_smoothing_corrected_covariance(&mut result, Some(&identity), Some(&identity))
            .expect("V_c = Vb is already the corrected posterior");
        assert_eq!(result.samples, before);
        assert_eq!(result.covariance, InferenceCovarianceMode::SmoothingCorrected);

        let indefinite = ndarray::array![[1.0, 0.0], [0.0, -0.5]];
        let err = recolor_to_smoothing_corrected_covariance(
            &mut result,
            Some(&identity),
            Some(&indefinite),
        )
        .expect_err("an indefinite corrected matrix is not a covariance");
        assert!(err.contains("not a covariance"), "{err}");
        let err = recolor_to_smoothing_corrected_covariance(
            &mut result,
            Some(&indefinite),
            Some(&identity),
        )
        .expect_err("an indefinite conditional matrix is not a covariance");
        assert!(err.contains("not positive definite"), "{err}");
        let wrong_shape = Array2::<f64>::eye(3);
        assert!(
            recolor_to_smoothing_corrected_covariance(&mut result, Some(&identity), Some(&wrong_shape))
                .is_err()
        );
        assert!(recolor_to_smoothing_corrected_covariance(&mut result, None, Some(&identity)).is_err());
        assert_eq!(result.samples, before);
    }

    #[test]
    fn link_wiggle_dispatch_requires_and_consumes_the_persisted_cone() {
        assert_eq!(
            standard_posterior_route(false, false, true, true, true)
                .expect("saved link-wiggle cone"),
            StandardPosteriorRoute::InequalityTruncated,
            "a Gaussian link wiggle must reach the cone before the closed-form shortcut",
        );
        assert_eq!(
            standard_posterior_route(false, false, true, true, false)
                .expect("saved link-wiggle cone"),
            StandardPosteriorRoute::InequalityTruncated,
            "a non-Gaussian link wiggle consumes the same fitted Laplace posterior",
        );
        let missing = standard_posterior_route(false, false, true, false, true)
            .expect_err("a link wiggle without persisted constraint geometry must refuse");
        assert!(missing.contains("no persisted inequality-truncated posterior identity"));
        assert_eq!(
            standard_posterior_route(false, false, false, false, true)
                .expect("unconstrained Gaussian"),
            StandardPosteriorRoute::GaussianClosedForm,
            "the unconstrained Gaussian fast path must remain unchanged",
        );
    }

    #[test]
    fn constrained_draw_lift_uses_the_saved_affine_gauge() {
        let active = ndarray::array![[1.0, 2.0], [-3.0, 4.0]];
        let gauge = gam_problem::gauge::Gauge::from_block_transform_with_shift(
            ndarray::array![[1.0, 0.0], [0.0, 2.0], [1.0, -1.0]],
            ndarray::array![0.5, -1.0, 3.0],
        );
        let saved = lift_active_samples_to_saved(&active, &gauge).expect("valid affine sample lift");
        assert_eq!(saved, ndarray::array![[1.5, 3.0, 2.0], [-2.5, 7.0, -4.0]]);
    }

    /// Non-NB families must be completely unaffected by the NB refresh, even when
    /// the scale metadata happens to carry an NB theta — the match guards on the
    /// response family, so Poisson/Gamma/etc. are left untouched.
    #[test]
    fn refresh_negbin_theta_leaves_non_nb_families_untouched() {
        let mut poisson = LikelihoodSpec::poisson_log();
        let before = poisson.response.clone();
        refresh_negbin_theta_for_sampling(
            &mut poisson,
            LikelihoodScaleMetadata::EstimatedNegBinTheta { theta: 9.0 },
        );
        assert_eq!(
            poisson.response, before,
            "Poisson response must be untouched by the NB theta refresh"
        );
    }

    // ---------------------------------------------------------------- #2536

    /// The defect: a fit that certified a cone must not be sampled from the
    /// unconstrained Laplace Gaussian. With the cone persisted, the fallback
    /// arms take the truncated law.
    #[test]
    fn a_persisted_cone_routes_the_fallback_arms_to_the_truncated_law() {
        for &declares in &[false, true] {
            for &wiggle in &[false, true] {
                assert_eq!(
                    laplace_fallback_route(declares, wiggle, true),
                    Ok(LaplaceFallbackRoute::InequalityTruncated),
                    "a persisted inequality identity is the dispatch authority \
                     (declares={declares}, wiggle={wiggle})"
                );
            }
        }
    }

    /// ⭐ The case a presence test gets wrong, and the reason this route keys on
    /// DECLARATION rather than on `constrained_posterior.is_some()`.
    ///
    /// `gam-custom-family`'s covariance assembly returns `None` for a genuinely
    /// constrained fit whose ambient precision is not positive definite (#2442),
    /// and records in its own comment that a consumer cannot distinguish that
    /// state from an unconstrained fit. Those fits reach here as
    /// `has_persisted_inequality = false` with the declaration still true — and
    /// they must NOT fall through to the unconstrained Gaussian, which is
    /// exactly the defect #2536 reports, relocated.
    #[test]
    fn a_declared_cone_with_no_persisted_identity_is_refused_not_approximated() {
        for &(declares, wiggle) in &[(true, false), (false, true), (true, true)] {
            let route = laplace_fallback_route(declares, wiggle, false);
            let error = route.expect_err(
                "a declared cone without its persisted identity has no admissible draw",
            );
            assert!(
                error.contains("no persisted inequality-truncated posterior identity"),
                "the refusal must name what is missing, got: {error}"
            );
            assert!(
                error.contains("outside the cone"),
                "the refusal must name the consequence, got: {error}"
            );
        }
    }

    /// The unconstrained path is unchanged: a model that declares nothing and
    /// carries nothing still draws from the Laplace Gaussian. Without this the
    /// guard would be indistinguishable from disabling the fallback entirely.
    #[test]
    fn a_model_declaring_no_cone_keeps_the_unconstrained_gaussian_fallback() {
        assert_eq!(
            laplace_fallback_route(false, false, false),
            Ok(LaplaceFallbackRoute::UnconstrainedGaussian)
        );
    }

    /// The fallback route and the `Standard` route (#2438) must agree wherever
    /// both are defined, or one public entry point samples a different law from
    /// the other for the same fit. `Standard` adds the bounded-latent and
    /// Gaussian-closed-form arms this one has no analogue for; on the three
    /// constraint states they share, they must not diverge.
    #[test]
    fn the_fallback_route_agrees_with_the_standard_route_on_every_shared_state() {
        for &declares in &[false, true] {
            for &wiggle in &[false, true] {
                for &persisted in &[false, true] {
                    let standard = standard_posterior_route(false, declares, wiggle, persisted, false);
                    let fallback = laplace_fallback_route(declares, wiggle, persisted);
                    match (standard, fallback) {
                        (Ok(StandardPosteriorRoute::InequalityTruncated), Ok(other)) => assert_eq!(
                            other,
                            LaplaceFallbackRoute::InequalityTruncated,
                            "declares={declares} wiggle={wiggle} persisted={persisted}"
                        ),
                        (Ok(StandardPosteriorRoute::UnconstrainedNuts), Ok(other)) => assert_eq!(
                            other,
                            LaplaceFallbackRoute::UnconstrainedGaussian,
                            "the unconstrained state differs only in HOW it draws, not in \
                             whether the cone applies (declares={declares} wiggle={wiggle})"
                        ),
                        (Err(_), Err(_)) => {}
                        (standard, fallback) => panic!(
                            "the two public routes disagree at declares={declares} \
                             wiggle={wiggle} persisted={persisted}: {standard:?} vs {fallback:?}"
                        ),
                    }
                }
            }
        }
    }
}
