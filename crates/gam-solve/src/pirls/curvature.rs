//! The observed-information weights of the Laplace Hessian.

use super::*;
use crate::mixture_link::{BernoulliSide, bernoulli_log_jet6_for_inverse_link};
use ndarray::Zip;

/// Certify and return the exact statistical `(W, dW/deta, d2W/deta2)` surface.
/// Positive-definiteness stabilization belongs to the assembled matrix/ridge
/// layer; changing individual row weights would change the likelihood Hessian.
pub(crate) fn exact_hessian_surface_arrays(
    hessian_weights: gam_linalg::matrix::SignedWeightsView<'_>,
    c_array: &Array1<f64>,
    d_array: &Array1<f64>,
    eta: &Array1<f64>,
) -> Result<(Array1<f64>, Array1<f64>, Array1<f64>), EstimationError> {
    let hessian_view = hessian_weights.view();
    let n = hessian_view.len();
    if c_array.len() != n || d_array.len() != n || eta.len() != n {
        crate::bail_invalid_estim!(
            "exact Hessian surface length mismatch: W={}, c={}, d={}, eta={}",
            n,
            c_array.len(),
            d_array.len(),
            eta.len()
        );
    }
    for i in 0..n {
        for (quantity, value) in [
            ("observed Hessian weight", hessian_view[i]),
            ("observed Hessian dW/deta", c_array[i]),
            ("observed Hessian d2W/deta2", d_array[i]),
        ] {
            if !value.is_finite() {
                return Err(EstimationError::PirlsRowGeometryUnrepresentable {
                    row: i,
                    quantity,
                    eta: eta[i],
                    value,
                });
            }
        }
    }
    Ok((
        hessian_view.to_owned(),
        c_array.to_owned(),
        d_array.to_owned(),
    ))
}

#[inline]
pub(crate) fn fixed_glm_dispersion(
    likelihood: &GlmLikelihoodSpec,
) -> Result<f64, EstimationError> {
    use gam_problem::ResolvedLikelihoodScale as Scale;

    let scale = likelihood
        .resolved_scale()
        .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
    match scale {
        // The profiled Gaussian working geometry is intentionally scale-free.
        Scale::ProfiledGaussian | Scale::Unit | Scale::NegativeBinomial { .. } => Ok(1.0),
        Scale::FixedGaussian { phi } | Scale::Tweedie { phi, .. } | Scale::Dispersion { phi, .. } => {
            Ok(phi.value())
        }
        Scale::Gamma { .. } => scale
            .gamma_phi()
            .map_err(|error| EstimationError::InvalidInput(error.to_string())),
        // Beta precision is already inside its variance/Fisher geometry; it is
        // not an exponential-dispersion phi multiplier.
        Scale::BetaPrecision { .. } => Ok(1.0),
        Scale::Unspecified => Err(EstimationError::InvalidInput(
            "family has no fixed GLM dispersion".to_string(),
        )),
    }
}

/// The constant dispersion factor `k` the inner IRLS working weight carries but
/// the (post-#2126/#2131 *unscaled*) `calculate_deviance` does **not**.
///
/// The inner P-IRLS builds its gradient and Hessian from the working weight,
/// which for the dispersion families is `prior · k` (Gamma) or `prior · … / φ`
/// (Tweedie / fixed-φ Gaussian) — i.e. the Newton/LM step is computed for the
/// penalized objective `k·D(β) + βᵀSβ`, whose argmin is the true penalized MLE
/// (`max ℓ − ½βᵀSβ`, since the Gamma/Tweedie log-likelihood is `−½·k·D`). But
/// `calculate_deviance_from_eta` returns the *reported* deviance `D` (φ ≡ 1), so the LM
/// gain-ratio would compare the *actual* reduction in `D + βᵀSβ` against a
/// *predicted* reduction built for `k·D + βᵀSβ`. When `k ≠ 1` those two
/// objectives have different minima; at a heavily-penalized ρ every step that
/// lowers `k·D + penalty` *raises* `D + penalty`, so no step is ever accepted,
/// the solve freezes with a non-zero (k-scaled) residual gradient, and the outer
/// REML sees a non-finite cost for every seed (issue #2128). Scaling the
/// gain-ratio objective's deviance by `k` realigns it with the step, the
/// gradient certificate, and the outer objective (which already carries the same
/// `k`; see `calculate_loglikelihood_omitting_constants_from_eta`).
///
///  * Gamma:  weight `prior·shape` ⇒ `k = shape` (`= 1/φ`).
///  * Tweedie: weight `prior·μ^{2−p}/φ` ⇒ `k = 1/φ` (the μ-power is already in
///    the deviance's η-derivative, so only the constant `1/φ` is missing from D).
///  * Gaussian with an explicitly fixed `φ ≠ 1`: weight `prior/φ` ⇒ `k = 1/φ`.
///  * Inverse Gaussian, and Gaussian under a non-identity link (both carry a
///    generic EDM dispersion): weight `prior·h'²/(φV)` ⇒ `k = 1/φ`.
///  * Every other family (Poisson, Binomial, negative-binomial, Beta, profiled
///    Gaussian): the working weight carries no constant dispersion factor absent
///    from D, so `k = 1` and the objective is already self-consistent.
#[inline]
pub(crate) fn penalized_objective_deviance_scale(
    likelihood: &GlmLikelihoodSpec,
) -> Result<f64, EstimationError> {
    let resolved = likelihood
        .resolved_scale()
        .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
    let k = match likelihood.spec.response {
        ResponseFamily::Gamma => resolved
            .gamma_shape()
            .map_err(|error| EstimationError::InvalidInput(error.to_string()))?,
        ResponseFamily::Tweedie { .. } => {
            let phi = resolved
                .tweedie_phi()
                .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
            1.0 / phi
        }
        ResponseFamily::Gaussian => match resolved {
            gam_problem::ResolvedLikelihoodScale::ProfiledGaussian => 1.0,
            gam_problem::ResolvedLikelihoodScale::FixedGaussian { phi }
            | gam_problem::ResolvedLikelihoodScale::Dispersion { phi, .. } => 1.0 / phi.value(),
            _ => {
                return Err(EstimationError::InvalidInput(
                    "resolved Gaussian scale has the wrong family variant".to_string(),
                ));
            }
        },
        ResponseFamily::InverseGaussian => {
            let phi = resolved
                .dispersion_phi()
                .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
            1.0 / phi
        }
        _ => 1.0,
    };
    if k.is_finite() && k > 0.0 {
        Ok(k)
    } else {
        Err(EstimationError::InvalidInput(format!(
            "penalized objective deviance scale is not representable: {k:?}"
        )))
    }
}

/// Whether the family's observed information differs from its Fisher
/// information, so the Laplace approximation needs the former. The two agree on
/// the canonical cells: Bernoulli-logit, Poisson-log and Gaussian-identity.
#[inline]
pub(crate) fn supports_observed_hessian_curvature_for_likelihood(
    likelihood: &GlmLikelihoodSpec,
    inverse_link: &InverseLink,
) -> bool {
    !matches!(
        (&likelihood.spec.response, inverse_link),
        (ResponseFamily::Binomial, InverseLink::Standard(StandardLink::Logit))
            | (ResponseFamily::Poisson, InverseLink::Standard(StandardLink::Log))
            | (ResponseFamily::Gaussian, InverseLink::Standard(StandardLink::Identity))
            | (ResponseFamily::RoystonParmar, _)
    )
}

/// The observed information `W = −ℓ″` of every row and its first two
/// `η`-derivatives: the row weights of the Laplace Hessian `XᵀWX + S` and of its
/// outer gradient and Hessian. With Fisher weights in their place the criterion
/// would be a PQL-type surrogate. The output keeps its contents when a row is
/// refused.
pub(crate) fn compute_observed_hessian_curvature_arrays_into(
    likelihood: &GlmLikelihoodSpec,
    inverse_link: &InverseLink,
    eta: &Array1<f64>,
    y: ArrayView1<'_, f64>,
    priorweights: ArrayView1<'_, f64>,
    hessian_weights: &mut Array1<f64>,
    hessian_c: &mut Array1<f64>,
    hessian_d: &mut Array1<f64>,
) -> Result<(), EstimationError> {
    let rule = WorkingRowRule::new(likelihood, inverse_link)?;
    let rows = super::par_certified_rows(eta.len(), |i| {
        rule.observed_row(i, y[i], eta[i], priorweights[i])
    })?;
    Zip::from(hessian_weights)
        .and(hessian_c)
        .and(hessian_d)
        .and(&rows)
        .par_for_each(|w, c, d, row| [*w, *c, *d, _] = *row);
    Ok(())
}

/// The rows of a likelihood: each one's log-likelihood `ℓ_i` as a function of its own linear
/// predictor `η_i`, at the scale the penalized Hessian is assembled in. A Gaussian whose variance
/// is profiled counts as one of unit variance.
pub struct LikelihoodRows {
    /// `Σ ℓ_i` without the terms that `η` does not enter.
    pub log_likelihood: f64,
    /// `ℓ_i′`.
    pub score: Array1<f64>,
    /// The expected curvature `−E ℓ_i″`.
    pub expected: Array1<f64>,
    /// The working response, `η_i + ℓ_i′ / (−E ℓ_i″)`.
    pub response: Array1<f64>,
    /// The observed curvature `−ℓ_i″` and its first three derivatives.
    pub observed: [Array1<f64>; 4],
}

/// The [`LikelihoodRows`] of `likelihood` at `eta`.
pub fn likelihood_rows(
    y: ArrayView1<'_, f64>,
    eta: &Array1<f64>,
    priorweights: ArrayView1<'_, f64>,
    likelihood: &GlmLikelihoodSpec,
) -> Result<LikelihoodRows, EstimationError> {
    let link = &likelihood.spec.link;
    let (expected, response) = super::working_rows(y, eta, priorweights, likelihood, link)?;
    let rule = WorkingRowRule::new(likelihood, link)?;
    let curvature = super::par_certified_rows(eta.len(), |i| {
        let row = rule.observed_row(i, y[i], eta[i], priorweights[i])?;
        finite_row_value(i, "observed Hessian d3W/deta3", eta[i], row[3])?;
        Ok(row)
    })?;
    let log_measure_scale = match likelihood.resolved_scale() {
        Ok(gam_problem::ResolvedLikelihoodScale::ProfiledGaussian) => 0.0,
        _ => eta_log_measure_scale(likelihood)?,
    };
    let (rows, values) =
        log_likelihood_rows(y, eta, likelihood, link, priorweights, log_measure_scale)?;
    Ok(LikelihoodRows {
        log_likelihood: stable_finite_signed_sum(&values, "log-likelihood reduction")?,
        score: rows.iter().map(|row| -row.eta_score).collect(),
        expected,
        response,
        observed: std::array::from_fn(|order| curvature.iter().map(|row| row[order]).collect()),
    })
}

pub(crate) fn compute_observed_hessian_curvature_arrays(
    likelihood: &GlmLikelihoodSpec,
    inverse_link: &InverseLink,
    eta: &Array1<f64>,
    y: ArrayView1<'_, f64>,
    priorweights: ArrayView1<'_, f64>,
) -> Result<(Array1<f64>, Array1<f64>, Array1<f64>), EstimationError> {
    let n = eta.len();
    let mut hessian_weights = Array1::<f64>::zeros(n);
    let mut hessian_c = Array1::<f64>::zeros(n);
    let mut hessian_d = Array1::<f64>::zeros(n);
    compute_observed_hessian_curvature_arrays_into(
        likelihood,
        inverse_link,
        eta,
        y,
        priorweights,
        &mut hessian_weights,
        &mut hessian_c,
        &mut hessian_d,
    )?;
    Ok((hessian_weights, hessian_c, hessian_d))
}

/// Observed information of one Bernoulli row and its first four η-derivatives,
/// `[W_obs, dW/dη, d²W/dη², d³W/dη³, d⁴W/dη⁴]`, for the row log-likelihood
/// `(pw/φ)·[y·log μ + (1−y)·log(1−μ)]` (#3317).
///
/// Each term is the response coefficient times a derivative of that side's own
/// log-probability, so no division by the variance `μ(1−μ)` occurs and a side
/// whose coefficient is exactly zero contributes nothing, even where its
/// log-probability is `−∞`. The row stays representable where `μ'` and `1−μ`
/// underflow together.
pub(crate) fn bernoulli_observed_information_jet(
    inverse_link: &InverseLink,
    eta: f64,
    y: f64,
    phi: f64,
    prior_weight: f64,
) -> Result<[f64; 5], EstimationError> {
    let mut information = [0.0_f64; 5];
    for (coefficient, side) in [(y, BernoulliSide::Success), (1.0 - y, BernoulliSide::Failure)] {
        if coefficient == 0.0 {
            continue;
        }
        let [_, jet @ ..] = bernoulli_log_jet6_for_inverse_link(inverse_link, eta, side)?;
        for (total, derivative) in information.iter_mut().zip(jet) {
            *total -= coefficient * derivative;
        }
    }
    let scale = prior_weight / phi;
    Ok(information.map(|value| scale * value))
}

#[derive(Clone)]
pub(crate) enum DirectionalWorkingCurvature {
    /// Directional derivative of the PIRLS curvature when the working
    /// curvature is diagonal in observation space:
    ///   W_τ = diag(w_τ).
    Diagonal(Array1<f64>),
}

pub(crate) fn directionalworking_curvature_from_c_array(
    c_array: &Array1<f64>,
    eta_direction: &Array1<f64>,
) -> DirectionalWorkingCurvature {
    DirectionalWorkingCurvature::Diagonal(c_array * eta_direction)
}
