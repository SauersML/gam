//! Where a curved likelihood is averaged over the strengths of its penalties.
//!
//! [`crate::strength_average`] averages in closed form and takes the likelihood for a parabola. A
//! curved likelihood has another parabola at every fit, and the one at the fitted strengths can be
//! the wrong one. With one event in fifty rows the fitted strengths are the smallest there are: the
//! curve passes through every row, no row has a weight there, and a parabola that sees no data adds
//! nothing to a band without a width. Most of the strengths' posterior is elsewhere.
//!
//! So the parabola is taken where that posterior has its mass, at the fit whose `ln λ` are their own
//! averages. The prior counts degrees of freedom with the weights that the search for the strengths
//! starts from, those of a constant curve, which no strength can take away. For a fit that knows its
//! strengths this is the accepted fit itself or one beside it.
//!
//! The published coefficients stay where they are. How far they are from the average's mean belongs
//! to their uncertainty.

use super::inference::AcceptedFit;
use super::inference_factor::OriginalBasisHessianFactor;
use super::posterior_center::{NearestLaw, nearest_law, root_of, row_spreads};
use super::*;
use crate::estimate::penalty::map_hessian_to_original_basis;
use crate::estimate::smoothing_correction::with_parabola;
use crate::line_average::LineError;
use crate::strength_average::{FIRST_ORDER_ONLY, about};
use gam_linalg::matrix::{FiniteSignedWeightsView, LinearOperator};

/// How close the fit has to be to the averages of all `ln λ`, in their standard deviations. What the
/// average is off by goes with the square of it.
const SETTLED: f64 = 0.1;

/// After so many fits each step goes half the way: two fits could lead to each other.
const WHOLE_STEPS: usize = 4;

/// The most fits, with those that failed. Each other one is a place to average at, so the last of them
/// is used in any case.
const MOST_FITS: usize = 30;

/// The fit at other strengths than the accepted ones.
struct Reference {
    rho: Array1<f64>,
    lambdas: Array1<f64>,
    pirls: PirlsResult,
    hessian: Array2<f64>,
    factor: InferenceHessianFactor,
    /// `Z` with `Z·Zᵀ = H⁻¹`.
    inverse_root: Array2<f64>,
}

impl Reference {
    fn at(
        fit: &AcceptedFit<'_, '_>,
        rho: Array1<f64>,
        start: Option<&Coefficients>,
    ) -> Result<Self, EstimationError> {
        let state = fit.state;
        let offset = state.offset.view();
        let pirls = fit_from(state, fit.config, None, state.y, state.weights, offset, &rho, start)?;
        if !pirls.status.is_converged() {
            return Err(EstimationError::RemlOptimizationFailed(
                "the fit at the averages of the smoothing parameters did not converge".to_string(),
            ));
        }
        let hessian = map_hessian_to_original_basis(&pirls)?;
        let penalized = pirls.reparam_result.e_transformed.nrows();
        let transformed = &pirls.stabilizedhessian_transformed;
        let factor = InferenceHessianFactor::new(transformed, state.y.len(), penalized)?;
        let (qs, label) = (&pirls.reparam_result.qs, "the average over the smoothing parameters");
        let inverse_root = OriginalBasisHessianFactor::new(&hessian, Some(&factor), qs, label)
            .map_err(|error| EstimationError::RemlOptimizationFailed(error.to_string()))?
            .inverse_root();
        let lambdas = LogSmoothingParamsView::new(rho.view())?.exact_exp();
        Ok(Self { rho, lambdas, pirls, hessian, factor, inverse_root })
    }

    fn accepted<'r, 'data>(&'r self, fit: &AcceptedFit<'r, 'data>) -> AcceptedFit<'r, 'data> {
        AcceptedFit {
            rho: &self.rho,
            lambdas: &self.lambdas,
            pirls: &self.pirls,
            free: &self.pirls,
            nearest: None,
            hessian: &self.hessian,
            ..*fit
        }
    }
}

/// The average's law `N(b + shift, conditional + added)`, with `b` the coefficients and
/// `conditional = s·H⁻¹` of the reference, or of the accepted fit where there is none.
pub(super) struct AveragedLaw {
    reference: Option<Reference>,
    conditional: Array2<f64>,
    added: Array2<f64>,
    shift: Array1<f64>,
}

enum Found {
    Here { conditional: Array2<f64>, added: Array2<f64>, shift: Array1<f64> },
    Elsewhere { centres: Array1<f64>, sees: bool },
    Imprecise,
}

/// The average over the strengths of an unconstrained fit. `scale` is the scale of its coefficients'
/// covariance, `inverse_root` a `Z` with `Z·Zᵀ = H⁻¹`, and the others are the parts of the first-order
/// correction, which a strength without an average keeps. `None` where an average misses its precision.
pub(super) fn averaged_law(
    fit: &AcceptedFit<'_, '_>,
    scale: f64,
    inverse_root: &Array2<f64>,
    rho_covariance: &Array2<f64>,
    slopes: &Array2<f64>,
) -> Result<Option<AveragedLaw>, EstimationError> {
    let failed = |reason: String| EstimationError::RemlOptimizationFailed(reason);
    let state = fit.state;
    let weights = state.start_curvature_weights()?;
    let weights = FiniteSignedWeightsView::try_new(weights.view()).map_err(failed)?;
    let information = LinearOperator::xt_diag_x_signed_op(state.x(), weights).map_err(failed)?;
    // At an unconstrained mode the gradient is zero.
    let no_step = Array1::<f64>::zeros(state.p);
    let searched = rho_covariance.nrows();
    let mut reference: Option<Reference> = None;
    let mut fits = 0;
    loop {
        fits += 1;
        let at = reference.as_ref().map_or(*fit, |reference| reference.accepted(fit));
        let noise = scale * profiled_ratio(at.pirls, fit.pirls);
        let look = |quadratic: &crate::strength_average::QuadraticFit<'_>| {
            let averages = match quadratic.averages(searched, None, Some(&information)) {
                Ok(averages) => averages,
                Err(missed @ LineError::Unresolved { .. }) => {
                    log::warn!("{FIRST_ORDER_ONLY} The reason: {missed}");
                    return Ok(Found::Imprecise);
                }
                Err(failed) => return Err(failed.to_string()),
            };
            let (centres, farthest) = quadratic.centres(&averages, &information);
            if farthest > SETTLED && fits < MOST_FITS {
                return Ok(Found::Elsewhere { centres, sees: averages.iter().any(Option::is_some) });
            }
            if farthest > SETTLED {
                log::warn!(
                    "The average over the smoothing parameters is taken {farthest:.1} standard \
                     deviations from where they have their mass."
                );
            }
            let own = reference.as_ref().map(|reference| &reference.inverse_root);
            let inverse_root = own.unwrap_or(inverse_root);
            let (added, shift) = quadratic
                .combined(averages, inverse_root, rho_covariance, slopes, None)
                .map_err(|error| error.to_string())?;
            let conditional = inverse_root.dot(&inverse_root.t()) * noise;
            Ok(Found::Here { conditional, added, shift })
        };
        let found =
            with_parabola(state, at.pirls, at.lambdas, noise, at.hessian, &no_step, None, look)?;
        let (centres, sees) = match found {
            Found::Here { conditional, added, shift } => {
                return Ok(Some(AveragedLaw { reference, conditional, added, shift }));
            }
            Found::Imprecise => return Ok(None),
            Found::Elsewhere { centres, sees } => (centres, sees),
        };
        let mut rho = if fits <= WHOLE_STEPS { centres } else { (centres + at.rho) * 0.5 };
        // A curve that left every row without a weight is no start for another.
        let start = sees.then(|| Coefficients::new(coefficients(at.pirls)));
        // Where there is no fit, there is one on the way back.
        let next = loop {
            match Reference::at(fit, rho.clone(), start.as_ref()) {
                Ok(next) => break Some(next),
                Err(reason) => log::info!("No average over the smoothing parameters here: {reason}"),
            }
            if fits >= MOST_FITS {
                break None;
            }
            fits += 1;
            rho = (rho + at.rho) * 0.5;
        };
        reference = next.or(reference);
    }
}

/// The coefficients of a fit in the conditioned original basis.
fn coefficients(pirls: &PirlsResult) -> Array1<f64> {
    pirls.reparam_result.qs.dot(pirls.beta_transformed.as_ref())
}

/// The noise variance of the fit `at` over that of `fit`, one where the weights carry it.
fn profiled_ratio(at: &PirlsResult, fit: &PirlsResult) -> f64 {
    let deviance = |pirls: &PirlsResult| pirls.deviance + pirls.stable_penalty_term;
    match fit.likelihood.scale {
        LikelihoodScaleMetadata::ProfiledGaussian => deviance(at) / deviance(fit),
        _ => 1.0,
    }
}

impl AveragedLaw {
    /// What it adds to the covariance `conditional` of the accepted fit, about the coefficients of
    /// that fit.
    pub(super) fn correction(
        &self,
        fit: &AcceptedFit<'_, '_>,
        conditional: &Array2<f64>,
    ) -> Array2<f64> {
        let Some(reference) = &self.reference else {
            return about(self.added.clone(), &self.shift);
        };
        let away = coefficients(&reference.pirls) + &self.shift - coefficients(fit.pirls);
        about(&self.conditional + &self.added, &away) - conditional
    }

    /// `R` with `R·Rᵀ` the second moment of the normal nearest to this law about the centre of `law`, the
    /// normal nearest to the posterior of the accepted `fit`.
    pub(super) fn root_about_centre(
        &self,
        fit: &AcceptedFit<'_, '_>,
        law: &NearestLaw<'_>,
        scale: f64,
    ) -> Result<Array2<f64>, String> {
        let centre = coefficients(fit.pirls) + &law.shift;
        let at = self.reference.as_ref().map_or(*fit, |reference| reference.accepted(fit));
        let own = match &self.reference {
            Some(reference) => {
                let scale = scale * profiled_ratio(at.pirls, fit.pirls);
                let found = row_spreads(&at, &reference.factor, Some(&self.conditional), scale)
                    .map_err(|error| error.to_string())
                    .and_then(|spreads| nearest_law(&at, &reference.factor, spreads, scale));
                Some(found.unwrap_or_else(|reason| {
                    log::warn!(
                        "The default bands average over the smoothing parameters about a mode, not \
                         about the normal nearest to the posterior: {reason}"
                    );
                    NearestLaw::at_the_mode(&at)
                }))
            }
            None => None,
        };
        let law = own.as_ref().unwrap_or(law);
        let root = law.carry(&root_of(&(&self.conditional + &self.added))?)?;
        let shift = law.carry(&self.shift.clone().insert_axis(Axis(1)))?;
        let away = coefficients(at.pirls) + &law.shift + &shift.column(0) - &centre;
        Ok(ndarray::concatenate![Axis(1), root, away.insert_axis(Axis(1))])
    }
}
