//! One check for every smooth with a known truth.

use super::dataset;
use super::smooth_truth_scoring::{Coverage, FAMILY_WISE_ALPHA, fit_and_score, probe_matrix};
use gam::test_support::rng::TestRng;

/// The mean of the response at a row of covariates.
pub(crate) type Truth = fn(&[f64]) -> f64;

/// Fit each formula to its truth at the rows `train` plus noise of size `sd`, and
/// require that the band of the fit covers the truth at the rows `probes`, and that the
/// fit is closer to it than one row of the data. The rows hold the covariates `names`; the
/// response is `y`. The cases share one false alarm rate.
#[track_caller]
pub(crate) fn assert_recovery(
    names: &[&str],
    train: &[Vec<f64>],
    probes: &[Vec<f64>],
    sd: f64,
    cases: &[(&str, Truth)],
) {
    // A basis built wrongly is a poor one: its best can be far from the truth.
    assert_scores(names, train, probes, sd, cases, |score| {
        if score.floor > score.error {
            return Err(format!("the basis cannot express the truth: {score}"));
        }
        Ok(0.0)
    });
}

/// The same for a basis that is too small or too rough for the truth: the fit has to come as
/// close to it as the basis allows.
#[track_caller]
pub(crate) fn assert_best_fit(
    names: &[&str],
    train: &[Vec<f64>],
    probes: &[Vec<f64>],
    sd: f64,
    cases: &[(&str, Truth)],
) {
    assert_scores(names, train, probes, sd, cases, |score| Ok(score.floor));
}

/// `basis` gives the error that belongs to the basis and not to the fit.
#[track_caller]
fn assert_scores(
    names: &[&str],
    train: &[Vec<f64>],
    probes: &[Vec<f64>],
    sd: f64,
    cases: &[(&str, Truth)],
    basis: fn(&Coverage) -> Result<f64, String>,
) {
    let alpha = FAMILY_WISE_ALPHA / cases.len() as f64;
    let covariates: Vec<Vec<f64>> =
        (0..names.len()).map(|j| train.iter().map(|row| row[j]).collect()).collect();
    let with_response: Vec<Vec<f64>> =
        probes.iter().map(|row| row.iter().copied().chain([0.0]).collect()).collect();
    let mut failures = Vec::new();
    for &(formula, truth) in cases {
        let signal: Vec<f64> = train.iter().map(|row| truth(row)).collect();
        let expected: Vec<f64> = probes.iter().map(|row| truth(row)).collect();
        let mut rng = TestRng::new(4377);
        let y: Vec<f64> = signal.iter().map(|mean| mean + sd * rng.normal()).collect();
        let mut columns: Vec<(&str, &[f64])> =
            names.iter().copied().zip(covariates.iter().map(Vec::as_slice)).collect();
        columns.push(("y", &y));
        let data = dataset(&columns);
        let at = probe_matrix(&with_response);
        let scored = fit_and_score(formula, &data, &at, &expected, &signal, alpha);
        let scored = scored.and_then(|score| {
            // A band that is much too wide covers everything.
            if score.rmse > basis(&score)? + sd {
                return Err(format!("the fit is further from the truth than a row: {score}"));
            }
            Ok(())
        });
        if let Err(error) = scored {
            failures.push(format!("`{formula}` on {} rows: {error}", train.len()));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
