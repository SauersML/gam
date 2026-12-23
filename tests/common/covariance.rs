//! What the published covariances of a fit's coefficients must satisfy.

use super::spectrum;
use gam::model_types::SmoothingCorrectionMethod;
use gam::solver::estimate::UnifiedFitResult;

/// Nothing was declined, and every covariance is symmetric without a negative eigenvalue.
#[track_caller]
pub(crate) fn assert_covariance(fit: &UnifiedFitResult) {
    let declined = &fit.artifacts.covariance_declined;
    assert!(declined.is_none() && fit.penalized_hessian().is_some(), "{declined:?}");
    let conditional = fit.beta_covariance().expect("the conditional covariance");
    for covariance in [Some(conditional), fit.beta_covariance_corrected()].into_iter().flatten() {
        assert_eq!(covariance.dim(), (fit.beta.len(), fit.beta.len()));
        let (least, greatest) = spectrum(covariance);
        assert!(
            greatest > 0.0 && least >= -1e-9 * greatest,
            "the eigenvalues go from {least:e} to {greatest:e}"
        );
        for ((i, j), value) in covariance.indexed_iter() {
            let gap = (value - covariance[[j, i]]).abs();
            assert!(gap <= 1e-9 * greatest, "the entry {value} at {i}, {j} is not symmetric");
        }
    }
}

/// [`assert_averaged`], and the penalized coefficients move with their penalties.
#[track_caller]
pub(crate) fn assert_corrected(fit: &UnifiedFitResult, unbounded: usize) {
    assert_averaged(fit, unbounded);
    let first_order = fit.smoothing_correction_first_order().expect("checked above");
    assert!(first_order.iter().any(|v| *v != 0.0), "the first-order correction is zero");
}

/// The fit chose smoothing parameters, and its covariance is averaged over each of them, but for one
/// direction of each `unbounded` one. Its first-order correction is zero where the penalized
/// coefficients are.
#[track_caller]
pub(crate) fn assert_averaged(fit: &UnifiedFitResult, unbounded: usize) {
    assert!(fit.outer_iterations > 0, "no smoothing parameter was chosen");
    let rho_dimension = fit.lambdas.len();
    let averaged = SmoothingCorrectionMethod::AveragedOverStrengths { rho_dimension, first_order: 0, unbounded };
    let absence = fit.smoothing_correction_absence();
    assert_eq!(fit.smoothing_correction_method(), Some(averaged), "{absence:?}");
    assert!(fit.beta_covariance_corrected().is_some(), "no corrected covariance");
    assert_covariance(fit);

    // The first-order correction, kept beside the average, only adds variance. The average may
    // take some from a coefficient, because the variance at a stronger penalty is smaller. A
    // survival fit truncates both covariances to the cone of its baseline afterwards (#3575),
    // so their own diagonals have no order.
    let first_order = fit.smoothing_correction_first_order().expect("the first-order correction");
    let norm = first_order.iter().map(|v| v * v).sum::<f64>().sqrt();
    let rounding = gam_linalg::roundoff::accumulation_growth(first_order.nrows()) * norm;
    let (least, _) = spectrum(first_order);
    assert!(least >= -rounding, "the first-order correction has the eigenvalue {least:e}");
    let correction = fit.smoothing_correction().expect("the correction");
    for matrix in [first_order, correction] {
        assert_eq!(matrix.dim(), (fit.beta.len(), fit.beta.len()));
    }
    assert!(correction.iter().any(|v| v.abs() > rounding), "the correction is zero");
}
