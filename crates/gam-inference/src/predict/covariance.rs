//! The coefficient covariance a prediction reads from a fit: the conditional posterior its point
//! integrates, and the definition its bands are asked for.

use crate::predict::InferenceCovarianceMode;
use crate::predict::linalg::PredictionCovarianceBackend;
use gam_linalg::matrix::SymmetricMatrix;
use gam_problem::EstimationError;
use gam_solve::model_types::{CovarianceDeclined, PosteriorCenter, UnifiedFitResult};
use ndarray::{Array1, Array2, ArrayView2, s};
use std::ops::Range;

/// What the posterior-mean point is conditional on when the fit withheld its coefficient covariance
/// (gam#2718, gam#2985): it then integrates the penalized Hessian, without the generated-regressor
/// correction the fit declined. That correction only adds variance, so the point lies between the
/// plug-in and the fully corrected posterior mean. An expectile fit's point is linear in the
/// coefficients and integrates no covariance, so its declined sandwich qualifies the bands alone.
pub(crate) fn point_covariance_note(fit: &UnifiedFitResult) -> Option<String> {
    fit.artifacts
        .covariance_declined
        .as_ref()
        .filter(|declined| {
            !matches!(
                declined,
                CovarianceDeclined::ExpectileSandwichRequiresDenseCovariance { .. }
            )
        })
        .map(|declined| {
            format!(
                "posterior mean conditional on the fitted latent law; the generated-regressor \
                 correction was declined: {}",
                declined.explain()
            )
        })
}

/// A covariance whose diagonal or shape is wrong would turn `E[g⁻¹(η)]` back into the plug-in
/// without a word, so it is refused here. Positive semidefiniteness is checked where it is used, on
/// the projected variances.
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

/// The covariance of the posterior's nearest normal, by its root.
fn of_nearest_normal<'a>(
    root: &'a Array2<f64>,
    expected_dim: usize,
    label: &str,
) -> Result<PredictionCovarianceBackend<'a>, EstimationError> {
    if root.nrows() != expected_dim {
        return Err(EstimationError::InvalidInput(format!(
            "{label}: the posterior's nearest normal has {} coefficients; expected {expected_dim}",
            root.nrows()
        )));
    }
    Ok(PredictionCovarianceBackend::from_root(root))
}

/// `Cov(β | λ̂)`: the one of the posterior's nearest normal where that has its own, else the
/// covariance the fit published, else `scale·H⁻¹` from the penalized Hessian it saved. A fit with
/// none has no posterior to integrate, and the plug-in is not a substitute.
pub(crate) fn conditional_covariance<'a>(
    fit: &'a UnifiedFitResult,
    expected_dim: usize,
    label: &str,
) -> Result<PredictionCovarianceBackend<'a>, EstimationError> {
    fit.require_posterior_mean(label)?;
    if let Some(root) = fit.nearest_normal().and_then(|nearest| nearest.conditional.as_ref()) {
        return of_nearest_normal(root, expected_dim, label);
    }
    let mut rejected = String::new();
    if let Some(covariance) = fit.beta_covariance() {
        match validate_dense_prediction_covariance(covariance.view(), expected_dim, label) {
            Ok(()) => {
                let root = fit.beta_covariance_root();
                return Ok(PredictionCovarianceBackend::published(covariance, root));
            }
            Err(reason) => rejected = format!(" (rejected: {reason})"),
        }
    }
    let (hessian, gauge_lift) = fit.coefficient_precision(expected_dim).map_err(|reason| {
        EstimationError::InvalidInput(format!(
            "{label} requires a coefficient covariance or penalized Hessian of dimension \
             {expected_dim}x{expected_dim}{rejected}: {reason}"
        ))
    })?;
    // The saved Hessian is the unscaled precision. Its covariance scale is `σ̂²` for the profiled
    // Gaussian and one for every family whose working weight already carries `1/φ` (#679).
    let scale = fit.coefficient_covariance_scale()?;
    let correction = match fit
        .geometry
        .as_ref()
        .and_then(|geometry| geometry.constrained_posterior.as_ref())
    {
        Some(posterior) => posterior
            .correction()
            .map_err(EstimationError::InvalidInput)?,
        None => None,
    };
    PredictionCovarianceBackend::from_factorized_hessian_scaled_with_correction(
        SymmetricMatrix::Dense(hessian.clone()),
        scale,
        correction,
    )
    .and_then(|backend| match gauge_lift {
        Some(lift) => backend.with_gauge_lift(lift),
        None => Ok(backend),
    })
    .map_err(|err| {
        EstimationError::InvalidInput(format!(
            "{label}: failed to build the saved penalized-Hessian precision: {err}"
        ))
    })
}

/// The covariance behind a band, in exactly the definition asked for. A fit that withheld its
/// covariance refuses it with its own reason: the Hessian it still ships would give the uncorrected,
/// too narrow one (gam#2718, gam#2985).
pub fn reported_covariance<'a>(
    fit: &'a UnifiedFitResult,
    expected_dim: usize,
    mode: InferenceCovarianceMode,
    label: &str,
) -> Result<PredictionCovarianceBackend<'a>, EstimationError> {
    if let Some(declined) = fit.artifacts.covariance_declined.as_ref() {
        return Err(EstimationError::InvalidInput(format!(
            "{label}: {}",
            declined.explain()
        )));
    }
    if mode == InferenceCovarianceMode::Conditional {
        return conditional_covariance(fit, expected_dim, label);
    }
    fit.require_posterior_mean(label)?;
    let corrected = match (fit.nearest_normal(), fit.beta_covariance_corrected()) {
        (Some(nearest), _) => nearest
            .corrected
            .as_ref()
            .map(|root| of_nearest_normal(root, expected_dim, label))
            .transpose()?,
        (None, Some(covariance)) => {
            validate_dense_prediction_covariance(covariance.view(), expected_dim, label)
                .map_err(EstimationError::InvalidInput)?;
            let root = fit.beta_covariance_corrected_root();
            Some(PredictionCovarianceBackend::published(covariance, root))
        }
        (None, None) => smoothing_corrected_factorized_backend(fit, expected_dim, label)?,
    };
    if let Some(backend) = corrected {
        return Ok(backend);
    }
    // Without a smoothing coordinate the correction is the zero matrix, so `Vp` is `Vb`.
    if !fit.has_smoothing_coordinate() {
        return conditional_covariance(fit, expected_dim, label);
    }
    Err(EstimationError::InvalidInput(
        match fit.smoothing_correction_absence() {
            Some(absence) => {
                format!("fit result does not contain smoothing-corrected covariance: {absence}")
            }
            None => "fit result does not contain smoothing-corrected covariance".to_string(),
        },
    ))
}

/// Why `fit` has no posterior mean, `None` where it has one: the data say too little for it.
pub(crate) fn posterior_mean_missing(fit: &UnifiedFitResult) -> Option<String> {
    match &fit.artifacts.posterior_center {
        PosteriorCenter::NotFound(reason) => Some(reason.clone()),
        PosteriorCenter::AtCoefficients | PosteriorCenter::Shifted { .. } => {
            fit.posterior_moment_decline().map(|decline| decline.summary())
        }
    }
}

/// Why a curve of `fit` has no band, `None` where it has one: there is no posterior mean that the
/// band would lie around. The curve is that of the fitted coefficients then.
pub(crate) fn band_missing(fit: &UnifiedFitResult) -> Option<String> {
    let reason = posterior_mean_missing(fit)?;
    Some(format!(
        "the curve is that of the fitted coefficients, with no standard errors and no band: {reason}"
    ))
}

/// The normal law of a fit's coefficients behind every band whose covariance the caller does not
/// name. Under a curved link neither moment is that of the mode.
pub(crate) struct PublishedPosterior<'a> {
    pub center: Array1<f64>,
    covariance: PredictionCovarianceBackend<'a>,
}

impl<'a> PublishedPosterior<'a> {
    pub fn of(fit: &'a UnifiedFitResult, label: &str) -> Result<Self, EstimationError> {
        let center = match fit.posterior_shift()? {
            Some(shift) => &fit.beta + shift,
            None => fit.beta.clone(),
        };
        let source = fit.published_covariance_mode();
        let covariance = reported_covariance(fit, center.len(), source, label)?;
        Ok(Self { center, covariance })
    }

    /// The covariance of the coefficients `block`.
    pub fn covariance_of(&self, block: Range<usize>) -> Result<Array2<f64>, EstimationError> {
        let mut columns = Array2::zeros((self.center.len(), block.len()));
        columns.slice_mut(s![block.clone(), ..]).diag_mut().fill(1.0);
        let applied = self
            .covariance
            .apply_columns(&columns)
            .map_err(EstimationError::InvalidInput)?;
        Ok(applied.slice_move(s![block, ..]))
    }
}

/// The smoothing-corrected law `Vp` of a fit whose inference stayed factorized (#3283), applied
/// through a factor of the saved penalized Hessian and what the correction adds to it
/// ([`gam_solve::model_types::SmoothingFactors`]). A constrained fit's law is truncated at `Vp` about
/// the centre `ĉ + (Vp − Vb)·g`, `g` its slope at the mode, as the fit published its corrected
/// standard errors. `None` when the fit carries no factorized correction.
fn smoothing_corrected_factorized_backend<'a>(
    fit: &'a UnifiedFitResult,
    expected_dim: usize,
    label: &str,
) -> Result<Option<PredictionCovarianceBackend<'a>>, EstimationError> {
    let Some(factorized) = fit.smoothing_correction_factorized() else {
        return Ok(None);
    };
    fit.require_posterior_mean(label)?;
    let (hessian, gauge_lift) =
        fit.coefficient_precision(expected_dim).map_err(|reason| {
            EstimationError::InvalidInput(format!(
                "{label}: the fit carries a factorized smoothing correction but no usable \
                 penalized Hessian to apply it with: {reason}"
            ))
        })?;
    let gauge = fit.geometry.as_ref().map(|geometry| &geometry.coefficient_gauge);
    let factors = match gauge {
        Some(gauge) => factorized.factors.reduced(gauge)?,
        None => factorized.factors.clone(),
    };
    let posterior = fit
        .geometry
        .as_ref()
        .and_then(|geometry| geometry.constrained_posterior.as_ref());
    let scale = fit.coefficient_covariance_scale()?;
    let backend = PredictionCovarianceBackend::from_factorized_hessian_scaled(
        SymmetricMatrix::Dense(factors.grown(hessian)),
        scale * factors.noise,
    )
    .and_then(|backend| {
        let shift = posterior
            .map(|posterior| {
                let slope = posterior.slope_at_mode(hessian, scale)?;
                let moved = posterior.unconstrained_center()? - &posterior.mode;
                factors.along(&slope, &moved, scale, |rhs| backend.apply_columns(rhs))
            })
            .transpose()?;
        backend.with_smoothing_correction(factors.spread, |ambient| match posterior.zip(shift) {
            Some((posterior, shift)) => {
                let normals = ambient.apply_columns(&posterior.constraints.a.t().to_owned())?;
                Ok(posterior.under(normals.view(), &shift)?.correction()?.cloned())
            }
            None => Ok(None),
        })
    })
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::predict::test_support::{
        corrected_half_normal_fit, half_normal_fit, mean_fit, profiled_fit,
    };
    use InferenceCovarianceMode::{Conditional, SmoothingCorrected};
    use gam_linalg::roundoff::accumulation_band;
    use gam_solve::constrained_posterior::{
        ConePosteriorMomentDecline, ConePropernessEvidence, ConstrainedPosteriorGeometry,
    };
    use gam_solve::model_types::{FactorizedSmoothingCorrection, SmoothingFactors};
    use ndarray::array;

    fn refusal<T>(result: Result<T, EstimationError>) -> String {
        match result {
            Err(error) => error.to_string(),
            Ok(_) => panic!("the covariance was served"),
        }
    }

    /// gam#3283, gam#3229: a fit whose inference stayed factorized applies the corrected law, which a
    /// constraint truncates once. A quarter more noise and a Hessian a quarter larger leave the same.
    #[test]
    fn a_factorized_fit_applies_the_corrected_law_it_carries_3229() {
        let mut fit = corrected_half_normal_fit(0.5625);
        let published = fit.beta_covariance_corrected().expect("the dense law's")[[0, 0]];
        let conditional = fit.beta_standard_errors().expect("standard errors");
        fit.covariance_conditional = None;
        fit.covariance_corrected = None;
        let inference = fit.inference.as_mut().expect("fit inference");
        inference.smoothing_correction = None;
        inference.factorized_standard_errors = Some(conditional);
        let applied = |fit: &UnifiedFitResult| {
            reported_covariance(fit, 1, SmoothingCorrected, "factorized")
                .expect("the corrected covariance")
                .apply_columns(&array![[1.0]])
                .expect("Vp")[[0, 0]]
        };
        let widened = SmoothingFactors::first_order(array![[0.75]]);
        let narrowed =
            SmoothingFactors { noise: 1.25, narrowing: array![[0.5]], ..widened.clone() };
        for factors in [widened, narrowed] {
            let mut fit = fit.clone();
            let inference = fit.inference.as_mut().expect("fit inference");
            inference.smoothing_correction_factorized = Some(FactorizedSmoothingCorrection {
                factors,
                standard_errors: array![published.sqrt()],
            });
            let constrained = applied(&fit);
            assert!(
                (constrained - published).abs() <= accumulation_band(8, 1.5625),
                "the factorized law applies {constrained:e}, the dense one published {published:e}"
            );
            fit.geometry
                .as_mut()
                .expect("fit geometry")
                .constrained_posterior = None;
            let free = applied(&fit);
            assert!((free - 1.5625).abs() <= accumulation_band(8, 1.5625), "{free:e}");
        }
    }

    /// gam#2385: without a stored covariance the Hessian and the bound together give that of the
    /// truncated law, `1 − 2/π` for a half-normal, and not the 1 of the Hessian alone.
    #[test]
    fn a_bound_narrows_the_covariance_that_the_hessian_gives_2385() {
        let mut fit = half_normal_fit();
        fit.covariance_conditional = None;
        let found = reported_covariance(&fit, 1, Conditional, "band")
            .expect("a covariance")
            .apply_columns(&array![[1.0]])
            .expect("V")[[0, 0]];
        let truncated = 1.0 - std::f64::consts::FRAC_2_PI;
        assert!((found - truncated).abs() <= accumulation_band(8, 1.0), "{found}, not {truncated}");
    }

    #[test]
    fn a_covariance_of_the_wrong_shape_or_none_at_all_is_refused() {
        let mut fit = mean_fit(array![1.0, 2.0], Array2::eye(2));
        assert_eq!(conditional_covariance(&fit, 2, "point").expect("it fits").nrows(), 2);
        let reason = refusal(conditional_covariance(&fit, 3, "point"));
        assert!(reason.contains("rejected") && reason.contains("2x2"), "{reason}");
        fit.covariance_conditional = None;
        let reason = refusal(conditional_covariance(&fit, 2, "point"));
        assert!(
            reason.contains("requires a coefficient covariance or penalized Hessian"),
            "{reason}"
        );
    }

    /// gam#2985: the Hessian that a fit still ships beside a withheld covariance serves its point
    /// and no band.
    #[test]
    fn a_withheld_covariance_is_not_replaced_by_the_hessian_2985() {
        let mut fit = profiled_fit(array![0.5, -0.3], Array2::eye(2));
        fit.covariance_conditional = None;
        reported_covariance(&fit, 2, Conditional, "band").expect("nothing was withheld");
        fit.artifacts.covariance_declined = Some(
            CovarianceDeclined::BmsGeneratedRegressorResidualRepairChannelUnavailable {
                unavailable_channel: "the missing channel".to_string(),
            },
        );
        for mode in [Conditional, SmoothingCorrected] {
            let reason = refusal(reported_covariance(&fit, 2, mode, "withheld band"));
            assert!(
                reason.contains("withheld band") && reason.contains("the missing channel"),
                "{mode:?}: {reason}"
            );
        }
        conditional_covariance(&fit, 2, "point").expect("the point reads the Hessian");
        let note = point_covariance_note(&fit).expect("and says so");
        assert!(
            note.contains("conditional on the fitted latent law")
                && note.contains("the missing channel"),
            "{note}"
        );
    }

    /// gam#3749: a fit whose truncated moments were declined stores its mode, which no covariance is
    /// centred on.
    #[test]
    fn a_declined_posterior_moment_refuses_every_covariance_3749() {
        let mut fit = corrected_half_normal_fit(0.5);
        reported_covariance(&fit, 1, SmoothingCorrected, "band").expect("the certified fit");
        let geometry = fit.geometry.as_mut().expect("fit geometry");
        let constraints = geometry
            .constrained_posterior
            .take()
            .expect("a constrained posterior")
            .constraints;
        geometry.constrained_posterior = Some(ConstrainedPosteriorGeometry::with_decline(
            constraints,
            array![0.0],
            ConePosteriorMomentDecline {
                ambient_precision_failure: "a test".to_string(),
                properness: ConePropernessEvidence::CertificationFailed {
                    reason: "a test".to_string(),
                },
                active_rows: Vec::new(),
            },
        ));
        for mode in [Conditional, SmoothingCorrected] {
            let reason = refusal(reported_covariance(&fit, 1, mode, "declined band"));
            assert!(
                reason.contains("declined band")
                    && reason.contains("requires posterior-mean coefficients"),
                "{mode:?}: {reason}"
            );
        }
    }
}
