//! Posterior draws of a GLM's coefficients at fixed smoothing parameters.
//!
//! Every family and link the solver fits takes one route: Hamiltonian Monte Carlo
//! split around the Laplace approximation the fit carries, with a Metropolis test
//! on the exact likelihood ([`crate::truncated_gaussian`]). A Gaussian-identity
//! posterior is its own Laplace approximation, so nothing is rejected there. Where the
//! fit held its coefficients to constraints, the draws reflect off them. A learned link is
//! drawn together with the index it bends.

use gam_linalg::faer_ndarray::{fast_atv, fast_av_into};
use gam_models::wiggle::CentredWarp;
use gam_problem::types::{
    GlmLikelihoodSpec, InverseLink, LikelihoodScaleMetadata, LikelihoodSpec,
    ResolvedLikelihoodScale, ResponseFamily,
};
use gam_solve::estimate::reml::FirthDenseOperator;
use gam_solve::estimate::{UnifiedFitResult, validate_explicit_dense_hessian_for_whitening};
use gam_solve::pirls::LinearInequalityConstraints;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, s};

use crate::draws::{CHAINS, PosteriorSampler, PosteriorSamples, SamplingConfig, chain_stream_seed};
use crate::truncated_gaussian::{GaussianReference, LogDensity, sample_reflective_hmc};

/// A fitted GLM as the sampler reads it: its data, penalty, mode and curvature.
pub struct GlmFlatInputs<'a> {
    pub x: &'a Array2<f64>,
    pub y: ArrayView1<'a, f64>,
    pub weights: ArrayView1<'a, f64>,
    pub penalty_matrix: ArrayView2<'a, f64>,
    pub mode: ArrayView1<'a, f64>,
    pub hessian: ArrayView2<'a, f64>,
    /// The fitted scale. A family that carries its own parameter must agree with it.
    pub likelihood_scale: LikelihoodScaleMetadata,
    /// The fitted response dispersion. Only a profiled Gaussian reads its value, as
    /// the `φ` of `Vb = φ·H⁻¹`; every other family's working weights already hold it.
    pub dispersion: gam_solve::model_types::Dispersion,
    pub firth_bias_reduction: bool,
    /// The fixed offset of `η = Xβ + offset` (#882).
    pub offset: Option<ArrayView1<'a, f64>>,
    pub cone: Option<Cone<'a>>,
    /// The warp `h` of a learned link, `η = u + h(u)` for the index `u = Xβ + offset`. Its
    /// coefficients follow those of `x` in the mode, the penalty and the Hessian.
    pub warp: Option<&'a CentredWarp>,
}

/// The constraints a fit held its coefficients to.
pub struct Cone<'a> {
    pub constraints: &'a LinearInequalityConstraints,
    /// The maximum of the quadratic expansion at the mode. Where a constraint holds the mode, it
    /// lies on the other side.
    pub center: &'a Array1<f64>,
}

/// The penalized Hessian the fit certified, refusing a fit that does not carry one.
/// It is never reconstructed from a covariance.
pub fn explicit_fit_hessian_for_whitening<'a>(
    fit: &'a UnifiedFitResult,
    expected_dim: usize,
    label: &str,
) -> Result<&'a Array2<f64>, String> {
    let hessian = fit.penalized_hessian().ok_or_else(|| {
        format!(
            "{label}: fit result is missing an explicit penalized Hessian to whiten the sampler with"
        )
    })?;
    validate_explicit_dense_hessian_for_whitening(
        &format!("{label} penalized Hessian"),
        hessian,
        expected_dim,
    )
    .map_err(|err| err.to_string())?;
    Ok(hessian)
}

/// Draws from the exact posterior of a GLM by Hamiltonian Monte Carlo split
/// around its Laplace approximation `N(mode, cov_scale·H⁻¹)`
/// ([`crate::truncated_gaussian`]).
///
/// The target is `ℓ(β) − βᵀSβ/(2·cov_scale)`, plus the Jeffreys term
/// `½ log|I(β)|` for a Firth fit. `cov_scale` is the scale the fit's covariance
/// `Vb = cov_scale·H⁻¹` carries: the dispersion for a profiled Gaussian and one
/// for every family whose working weights already hold it (#679, #680).
pub fn sample_glm_posterior(
    likelihood: LikelihoodSpec,
    glm: &GlmFlatInputs<'_>,
    config: &SamplingConfig,
) -> Result<PosteriorSamples, String> {
    config.validate()?;
    validate_hmc_arrays(
        glm.x.view(),
        glm.warp.map_or(0, CentredWarp::width),
        glm.y,
        glm.weights,
        glm.penalty_matrix,
        glm.mode,
        glm.hessian,
    )?;
    let (likelihood, cov_scale) = resolve_hmc_likelihood(
        GlmLikelihoodSpec {
            spec: likelihood,
            scale: glm.likelihood_scale,
        },
        glm.dispersion,
    )?;
    if glm.firth_bias_reduction && (glm.warp.is_some() || !likelihood.spec.supports_firth()) {
        return Err(format!(
            "the Jeffreys prior requires a fixed Binomial inverse link with a Fisher-weight jet; \
             {} does not have one",
            likelihood.spec.pretty_name()
        ));
    }
    if matches!(
        likelihood.spec.response,
        ResponseFamily::NegativeBinomial { .. }
    ) {
        gam_solve::pirls::certify_count_responses(
            &glm.y,
            &glm.weights,
            "negative-binomial posterior",
        )?;
    }
    let (n, columns) = glm.x.dim();
    let p = glm.mode.len();
    if let Some(offset) = glm.offset
        && !(offset.len() == n && offset.iter().all(|value| value.is_finite()))
    {
        return Err(format!("GLM posterior: the offset must hold {n} finite values"));
    }
    let log_likelihood = |beta: &Array1<f64>,
                          eta: &mut Array1<f64>,
                          score: &mut Array1<f64>,
                          gradient: &mut Array1<f64>|
     -> Result<f64, String> {
        let (index_beta, warp_beta) = beta.view().split_at(Axis(0), columns);
        fast_av_into(glm.x, &index_beta, eta);
        if let Some(offset) = glm.offset {
            *eta += &offset;
        }
        let bases = match glm.warp {
            Some(warp) => Some([warp.basis(eta.view(), 0)?, warp.basis(eta.view(), 1)?]),
            None => None,
        };
        if let Some([bends, _]) = &bases {
            *eta += &bends.dot(&warp_beta);
        }
        let value = gam_solve::pirls::eta_log_likelihood_value_and_score_into(
            glm.y,
            eta,
            &likelihood,
            &likelihood.spec.link,
            glm.weights,
            score,
        )
        .map_err(|error| error.to_string())?;
        if let Some([bends, slopes]) = &bases {
            gradient.slice_mut(s![columns..]).assign(&fast_atv(bends, score));
            *score *= &(slopes.dot(&warp_beta) + 1.0);
        }
        gradient.slice_mut(s![..columns]).assign(&fast_atv(glm.x, score));
        Ok(value)
    };
    let mode = glm.mode.to_owned();
    // The sampler rejects any point without a density, so a fit that has none at its
    // own mode has to say why here.
    let [mut eta, mut score] = [(); 2].map(|()| Array1::zeros(n));
    log_likelihood(&mode, &mut eta, &mut score, &mut Array1::zeros(p))
        .map_err(|error| format!("GLM posterior at the fitted coefficients: {error}"))?;
    let evaluator = || -> LogDensity<'_> {
        let mut eta = Array1::<f64>::zeros(n);
        let mut score = Array1::<f64>::zeros(n);
        let mut penalty_gradient = Array1::<f64>::zeros(p);
        let (likelihood, log_likelihood) = (&likelihood, &log_likelihood);
        Box::new(move |beta, gradient| {
            let mut value = log_likelihood(beta, &mut eta, &mut score, gradient).ok()?;
            if glm.firth_bias_reduction {
                let (half_log_det, jeffreys_gradient) = jeffreys_log_density_and_gradient(
                    &likelihood.spec.link,
                    glm.x,
                    glm.weights,
                    &eta,
                )
                .ok()?;
                value += half_log_det;
                *gradient += &jeffreys_gradient;
            }
            fast_av_into(&glm.penalty_matrix, beta, &mut penalty_gradient);
            gradient.scaled_add(-cov_scale.recip(), &penalty_gradient);
            Some(value - 0.5 * beta.dot(&penalty_gradient) / cov_scale)
        })
    };
    let draws = sample_reflective_hmc(
        &GaussianReference {
            center: glm.cone.as_ref().map_or(&mode, |cone| cone.center),
            penalized_hessian: &glm.hessian.to_owned(),
            sqrt_scale: cov_scale.sqrt(),
        },
        &mode,
        glm.cone.as_ref().map(|cone| cone.constraints),
        Some(&evaluator),
        config.n_samples,
        chain_stream_seed(config.seed, 0, 0x0F65_83B2_BC71_4D9E),
    )?;
    let sampler = PosteriorSampler::ReflectiveHmc {
        accepted: draws.accepted,
        proposals: CHAINS * config.n_samples,
    };
    Ok(draws.into_result(sampler))
}

/// Resolve and certify the scale metadata consumed by an HMC target.
///
/// The fitted likelihood remains the source of the covariance-scale contract,
/// while the returned target likelihood makes the actual fixed data-term scale
/// explicit. In particular, a profiled Gaussian target is evaluated at its
/// fitted `phi` and a Gamma supplied as fixed dispersion is converted to its
/// exact reciprocal shape. No family parameter is inferred from an unrelated
/// slot and no unit default exists.
fn resolve_hmc_likelihood(
    likelihood: GlmLikelihoodSpec,
    dispersion: gam_solve::model_types::Dispersion,
) -> Result<(GlmLikelihoodSpec, f64), String> {
    let resolved_scale = likelihood
        .resolved_scale()
        .map_err(|error| format!("HMC likelihood scale metadata is unresolved: {error}"))?;
    let phi = dispersion.phi();
    let inv_phi = dispersion
        .reciprocal()
        .map_err(|error| format!("HMC likelihood requires a finite positive dispersion: {error}"))?;

    if matches!(resolved_scale, ResolvedLikelihoodScale::ProfiledGaussian) {
        if !dispersion.is_estimated() {
            return Err("profiled-Gaussian HMC requires an estimated fitted dispersion".to_string());
        }
    } else {
        // The standard-deviation argument is consulted only by the profiled
        // Gaussian branch handled above. Every resolved non-profiled family
        // derives its response dispersion entirely from typed metadata.
        let expected = gam_solve::estimate::dispersion_from_likelihood(&likelihood, None).map_err(
            |error| format!("HMC likelihood scale metadata is inconsistent: {error}"),
        )?;
        if expected.phi().to_bits() != phi.to_bits()
            || expected.is_estimated() != dispersion.is_estimated()
        {
            return Err(format!(
                "HMC dispersion {dispersion:?} disagrees with likelihood metadata dispersion {expected:?}"
            ));
        }
    }

    let cov_scale = likelihood
        .coefficient_covariance_scale(phi)
        .map_err(|error| format!("HMC coefficient-covariance scale is unresolved: {error}"))?;
    if !(cov_scale.is_finite() && cov_scale > 0.0) {
        return Err(format!(
            "HMC coefficient-covariance scale must be finite and positive, got {cov_scale}"
        ));
    }

    let mut target = likelihood;
    target.scale = match (&target.spec.response, target.scale) {
        (ResponseFamily::Gaussian, _) => LikelihoodScaleMetadata::FixedDispersion { phi },
        (ResponseFamily::Gamma, LikelihoodScaleMetadata::FixedDispersion { .. }) => {
            LikelihoodScaleMetadata::FixedGammaShape { shape: inv_phi }
        }
        (_, scale) => scale,
    };
    Ok((target, cov_scale))
}

fn validate_hmc_arrays(
    x: ArrayView2<f64>,
    warp_width: usize,
    y: ArrayView1<f64>,
    weights: ArrayView1<f64>,
    penalty: ArrayView2<f64>,
    mode: ArrayView1<f64>,
    hessian: ArrayView2<f64>,
) -> Result<(), String> {
    let n = x.nrows();
    let p = x.ncols() + warp_width;
    if y.len() != n || weights.len() != n {
        return Err(format!(
            "GLM posterior: row mismatch X={n}, y={}, weights={}",
            y.len(),
            weights.len()
        ));
    }
    if mode.len() != p
        || penalty.nrows() != p
        || penalty.ncols() != p
        || hessian.nrows() != p
        || hessian.ncols() != p
    {
        return Err(format!(
            "GLM posterior: coefficient geometry mismatch columns={p}, mode={}, penalty={:?}, hessian={:?}",
            mode.len(),
            penalty.dim(),
            hessian.dim(),
        ));
    }
    for (name, values) in [
        ("design", x.iter()),
        ("penalty", penalty.iter()),
        ("hessian", hessian.iter()),
    ] {
        if let Some((index, value)) = values.enumerate().find(|(_, value)| !value.is_finite()) {
            return Err(format!(
                "GLM posterior: {name} has non-finite entry {value} at flat index {index}"
            ));
        }
    }
    if let Some((index, value)) = mode
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(format!("GLM posterior: mode has non-finite entry {value} at index {index}"));
    }
    if let Some((index, weight)) = weights
        .iter()
        .enumerate()
        .find(|(_, weight)| !(weight.is_finite() && **weight >= 0.0))
    {
        return Err(format!(
            "GLM posterior: observation weight at row {index} must be finite and non-negative, got {weight}"
        ));
    }
    for row in 0..p {
        for col in (row + 1)..p {
            if penalty[[row, col]] != penalty[[col, row]] {
                return Err(format!(
                    "GLM posterior: penalty must be exactly symmetric; ({row},{col})={} but ({col},{row})={}",
                    penalty[[row, col]],
                    penalty[[col, row]],
                ));
            }
        }
    }
    Ok(())
}

/// `½ log|I(β)|` over the identifiable subspace and its gradient, from the
/// operator the REML path differentiates. The Fisher weights are those of the
/// fitted inverse link: at `η = 0` the logit's is `1/4` and the probit's `2/π`.
fn jeffreys_log_density_and_gradient(
    link: &InverseLink,
    x: &Array2<f64>,
    weights: ArrayView1<'_, f64>,
    eta: &Array1<f64>,
) -> Result<(f64, Array1<f64>), String> {
    if x.is_empty() || weights.iter().all(|w| *w == 0.0) {
        return Ok((0.0, Array1::zeros(x.ncols())));
    }
    if weights.iter().all(|&w| w == 1.0) {
        FirthDenseOperator::build_for_link(link, x, eta)
    } else {
        FirthDenseOperator::build_with_observation_weights_for_link(link, x, eta, weights)
    }
    .map(|op| op.jeffreys_logdet_and_beta_gradient())
    .map_err(|error| format!("Jeffreys operator failed: {error}"))
}

#[cfg(test)]
mod calibration_tests;
#[cfg(test)]
mod tests;
