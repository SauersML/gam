use super::*;

/// Ratio between the outer REML tolerance and the inner P-IRLS KKT tolerance
/// every inner solve is certified at (#3536). The outer gradient is the
/// envelope derivative at the inner mode, so an inner residual of size `r`
/// perturbs it at first order in `r`; resolving the inner mode two orders
/// below the outer tolerance keeps that perturbation out of the outer
/// stationarity decision.
pub(crate) const INNER_KKT_REML_DIVISOR: f64 = 100.0;

// KKT residual acceptance tolerances for the active-set inner solver.
// Primal/dual/complementarity are checked at 1e-7 (matches the inner
// barrier-stopping tolerance used in PIRLS); stationarity uses a looser
// 5e-6 because the gradient is scaled by penalised Hessian curvature
// that can carry an extra ~order of magnitude of roundoff at convergence.
// The gradient-unit channels (dual, complementarity, stationarity) are judged
// relative to the gradient's natural (operand) scale and only relative to it,
// through `active_set::exceeds_at_gradient_scale`, so the verdict does not
// depend on the response's units or on any rescaling of the objective.
pub(crate) const KKT_TOL_PRIMAL: f64 = 1e-7;

pub(crate) const KKT_TOL_DUAL: f64 = 1e-7;

pub(crate) const KKT_TOL_COMP: f64 = 1e-7;

pub(crate) const KKT_TOL_STAT: f64 = 5e-6;

pub(crate) struct PenaltySubspace {
    pub(crate) evals: Array1<f64>,
    pub(crate) rank: usize,
}

/// A term of the outer criterion computed beside the unified evaluator, over its (ρ, ext)
/// coordinates.
#[derive(Clone)]
pub(crate) struct CriterionCorrection {
    pub(crate) value: f64,
    pub(crate) gradient: Option<Array1<f64>>,
    pub(crate) hessian: Option<Array2<f64>>,
}

/// Family-dependent derivative context shared by all assembly builders.
pub(crate) struct DerivativeContext {
    pub(crate) deriv_provider: Arc<dyn super::reml_outer_engine::HessianDerivativeProvider>,
    pub(crate) dispersion: super::reml_outer_engine::DispersionHandling,
    pub(crate) log_likelihood: f64,
}

#[inline]
pub(crate) fn reml_fixed_glm_dispersion(
    likelihood: &GlmLikelihoodSpec,
) -> Result<f64, EstimationError> {
    use gam_problem::ResolvedLikelihoodScale as Scale;
    let resolved = likelihood
        .resolved_scale()
        .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
    let phi = match resolved {
        // These likelihoods carry their complete scale in the family geometry:
        // NB through theta, Beta through its precision-dependent likelihood and
        // Hessian. Beta precision is no EDM dispersion on top of it.
        Scale::Unit | Scale::NegativeBinomial { .. } | Scale::BetaPrecision { .. } => 1.0,
        Scale::FixedGaussian { phi } | Scale::Tweedie { phi, .. } => phi.value(),
        Scale::Dispersion { phi, .. } => phi.value(),
        Scale::Gamma { .. } => resolved
            .gamma_phi()
            .map_err(|error| EstimationError::InvalidInput(error.to_string()))?,
        Scale::ProfiledGaussian => {
            return Err(EstimationError::InvalidInput(
                "profiled Gaussian has no fixed REML dispersion".to_string(),
            ));
        }
        Scale::Unspecified => {
            return Err(EstimationError::InvalidInput(
                "family has no scalar GLM dispersion".to_string(),
            ));
        }
    };
    if phi.is_finite() && phi > 0.0 {
        Ok(phi)
    } else {
        Err(EstimationError::InvalidInput(format!(
            "{} REML dispersion must be finite and positive; got {phi}",
            likelihood.spec.response.name()
        )))
    }
}
