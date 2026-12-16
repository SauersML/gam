//! The coefficient covariance a prediction reads from a fit: the conditional posterior its point
//! integrates, and the definition its bands are asked for.

use crate::InferenceCovarianceMode;
use crate::linalg::PredictionCovarianceBackend;
use faer::Side;
use gam_linalg::faer_ndarray::FaerCholesky;
use gam_linalg::matrix::SymmetricMatrix;
use gam_problem::EstimationError;
use gam_solve::constrained_posterior::ConstrainedPosteriorGeometry;
use gam_solve::model_types::{CovarianceDeclined, FitGeometry, UnifiedFitResult};
use ndarray::{Array1, Array2, ArrayView2};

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

/// `Cov(β | λ̂)`: the covariance the fit published, else `scale·H⁻¹` from the penalized Hessian it
/// saved. A fit with neither has no posterior to integrate, and the plug-in is not a substitute.
pub(crate) fn conditional_covariance<'a>(
    fit: &'a UnifiedFitResult,
    expected_dim: usize,
    label: &str,
) -> Result<PredictionCovarianceBackend<'a>, EstimationError> {
    fit.require_posterior_mean(label)?;
    let mut rejected = String::new();
    if let Some(covariance) = fit.beta_covariance() {
        match validate_dense_prediction_covariance(covariance.view(), expected_dim, label) {
            Ok(()) => return Ok(PredictionCovarianceBackend::from_dense(covariance.view())),
            Err(reason) => rejected = format!(" (rejected: {reason})"),
        }
    }
    let Some((hessian, gauge_lift)) = usable_penalized_hessian(fit, expected_dim, label) else {
        return Err(EstimationError::InvalidInput(format!(
            "{label} requires a coefficient covariance or penalized Hessian of dimension \
             {expected_dim}x{expected_dim}{rejected}"
        )));
    };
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
    if let Some(covariance) = fit.beta_covariance_corrected() {
        validate_dense_prediction_covariance(covariance.view(), expected_dim, label)
            .map_err(EstimationError::InvalidInput)?;
        return Ok(PredictionCovarianceBackend::from_dense(covariance.view()));
    }
    if let Some(backend) = smoothing_corrected_factorized_backend(fit, expected_dim, label)? {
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

/// The smoothing-corrected law `Vp = Vb + B·Bᵀ` of a fit whose inference
/// stayed factorized (#3283), applied through the saved penalized Hessian's
/// factor with the correction's factor `B` beside it. `None` when the fit
/// carries no factorized correction. A constrained fit's corrected law is the
/// θ-mixture of its truncated node laws (gam#3229), which this serves through
/// one factored node precision per node (`smoothing_mixture_backend`); `B`
/// is never read as an ambient inflation to truncate, the second convention
/// gam#3229 removed.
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
pub(crate) struct ConstrainedLaw<'a> {
    pub(crate) ambient: Array2<f64>,
    pub(crate) geometry: std::borrow::Cow<'a, ConstrainedPosteriorGeometry>,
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

pub(crate) fn constrained_law<'a>(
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
        InferenceCovarianceMode::SmoothingCorrected if fit.has_smoothing_coordinate() => {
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
        // Without a smoothing coordinate the two laws are one.
        InferenceCovarianceMode::Conditional | InferenceCovarianceMode::SmoothingCorrected => {
            Ok(vec![ConstrainedLaw {
                ambient: constrained_ambient_covariance(fit, geometry)?,
                geometry: std::borrow::Cow::Borrowed(posterior),
            }])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{half_normal_fit, half_normal_mixture_fit, mean_fit, profiled_fit};
    use InferenceCovarianceMode::{Conditional, SmoothingCorrected};
    use gam_linalg::roundoff::accumulation_band;
    use gam_solve::constrained_posterior::{ConePosteriorMomentDecline, ConePropernessEvidence};
    use gam_solve::model_types::FactorizedSmoothingCorrection;
    use ndarray::array;

    fn refusal<T>(result: Result<T, EstimationError>) -> String {
        match result {
            Err(error) => error.to_string(),
            Ok(_) => panic!("the covariance was served"),
        }
    }

    #[test]
    fn a_constrained_conditional_law_is_the_persisted_geometry() {
        let fit = half_normal_fit();
        let geometry = fit.geometry.as_ref().expect("fit geometry");
        let laws = constrained_law(&fit, geometry, Conditional).expect("the law");
        assert_eq!(laws.len(), 1);
        assert_eq!(laws[0].ambient, array![[1.0]]);
        assert!(matches!(laws[0].geometry, std::borrow::Cow::Borrowed(_)));
    }

    /// gam#3229: one component per node, each its own ambient Gaussian truncated at its own width.
    #[test]
    fn a_constrained_smoothing_corrected_law_is_the_published_mixture_3229() {
        let rho_variance = 0.5_f64;
        let fit = half_normal_mixture_fit(rho_variance);
        let geometry = fit.geometry.as_ref().expect("fit geometry");
        let laws = constrained_law(&fit, geometry, SmoothingCorrected).expect("the law");
        assert_eq!(laws.len(), 2, "one resolved θ direction, two nodes");
        for (law, delta) in laws.iter().zip([rho_variance.sqrt(), -rho_variance.sqrt()]) {
            let expected = (0.5 + 0.5 * delta.exp()).recip();
            let found = law.ambient[[0, 0]];
            assert!(
                (found - expected).abs() <= accumulation_band(8, expected),
                "δ = {delta}: ambient {found} against {expected}"
            );
        }
    }

    /// gam#3283, gam#3229: a fit whose inference stayed factorized applies `Vb + B·Bᵀ` when it is
    /// unconstrained, and the θ-mixture it carries when it is constrained.
    #[test]
    fn a_factorized_fit_applies_the_corrected_law_it_carries_3229() {
        let rho_variance = 0.5_f64;
        let mut fit = half_normal_mixture_fit(rho_variance);
        let published = fit.beta_covariance_corrected().expect("the mixture's")[[0, 0]];
        let conditional = fit.beta_standard_errors().expect("standard errors");
        fit.covariance_conditional = None;
        fit.covariance_corrected = None;
        let inference = fit.inference.as_mut().expect("fit inference");
        inference.smoothing_correction = None;
        inference.smoothing_correction_first_order = None;
        inference.smoothing_correction_method_first_order = None;
        inference.factorized_standard_errors = Some(conditional);
        inference.smoothing_correction_factorized = Some(FactorizedSmoothingCorrection {
            factor: array![[0.75]],
            standard_errors: array![published.sqrt()],
        });
        let applied = |fit: &UnifiedFitResult| {
            reported_covariance(fit, 1, SmoothingCorrected, "factorized")
                .expect("the corrected covariance")
                .apply_columns(&array![[1.0]])
                .expect("Vp")[[0, 0]]
        };
        let widest = (0.5 + 0.5 * (-rho_variance.sqrt()).exp()).recip();
        let constrained = applied(&fit);
        assert!(
            (constrained - published).abs() <= accumulation_band(8, widest),
            "the factorized mixture applies {constrained:e}, the dense one published {published:e}"
        );
        fit.geometry
            .as_mut()
            .expect("fit geometry")
            .constrained_posterior = None;
        assert_eq!(applied(&fit), 1.5625);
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
        let mut fit = half_normal_mixture_fit(0.5);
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
                boundary_approximation_refusal: None,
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
