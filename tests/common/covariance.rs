//! What the published covariances of a fit's coefficients must satisfy.

use super::spectrum;
use gam::model_types::SmoothingCorrectionMethod;
use gam::solver::estimate::UnifiedFitResult;
use ndarray::Array2;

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

/// The fit chose smoothing parameters, and its covariance is averaged over each of them.
#[track_caller]
pub(crate) fn assert_corrected(fit: &UnifiedFitResult) {
    let rho_dimension = fit.lambdas.len();
    let averaged = SmoothingCorrectionMethod::AveragedOverStrengths { rho_dimension };
    let absence = fit.smoothing_correction_absence();
    assert_eq!(fit.smoothing_correction_method(), Some(averaged), "{absence:?}");
    let first_order = fit.smoothing_correction_first_order();
    assert_correction(fit, first_order.expect("the first-order correction is kept beside it"));
}

/// The same for a kind of fit that has the first-order correction alone.
#[track_caller]
pub(crate) fn assert_corrected_to_first_order(fit: &UnifiedFitResult) {
    match fit.smoothing_correction_method() {
        Some(SmoothingCorrectionMethod::FirstOrderIdentifiedSubspace {
            active_rank,
            rho_dimension,
        }) => {
            assert_eq!(rho_dimension, fit.lambdas.len());
            assert!((1..=rho_dimension).contains(&active_rank), "rank {active_rank}");
        }
        other => panic!("the correction is {other:?}: {:?}", fit.smoothing_correction_absence()),
    }
    assert_correction(fit, fit.smoothing_correction().expect("the correction"));
}

#[track_caller]
fn assert_correction(fit: &UnifiedFitResult, first_order: &Array2<f64>) {
    assert!(fit.outer_iterations > 0, "no smoothing parameter was chosen");
    assert!(fit.beta_covariance_corrected().is_some(), "no corrected covariance");
    assert_covariance(fit);
    // The first-order correction only adds variance. An average may take some from a single
    // coefficient, because the variance at a stronger penalty is smaller. A survival fit
    // truncates both covariances to the cone of its baseline afterwards (#3575), so their own
    // diagonals have no order.
    let norm = first_order.iter().map(|v| v * v).sum::<f64>().sqrt();
    let rounding = gam_linalg::roundoff::accumulation_growth(first_order.nrows()) * norm;
    let (least, _) = spectrum(first_order);
    assert!(least >= -rounding, "the first-order correction has the eigenvalue {least:e}");
    for correction in [first_order, fit.smoothing_correction().expect("the correction")] {
        assert_eq!(correction.dim(), (fit.beta.len(), fit.beta.len()));
        assert!(correction.diag().iter().any(|&v| v > rounding), "a correction is zero");
    }
}
