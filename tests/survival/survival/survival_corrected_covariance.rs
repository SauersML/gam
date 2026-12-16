//! Survival fits that choose smoothing parameters publish the covariance corrected for
//! them, which intervals use by default: for competing risks (#2346) and for one cause
//! (#2912).

use crate::common::{dataset, spectrum};
use gam::data::EncodedDataset;
use gam::model_types::SmoothingCorrectionMethod;
use gam::test_support::rng::{Distributions, TestRng};
use gam::{FitConfig, FitResult, fit_from_formula};

fn assert_corrected(formula: &str, data: &EncodedDataset, config: &FitConfig) {
    let fit = match fit_from_formula(formula, data, config) {
        Ok(FitResult::SurvivalTransformation(fit)) => fit.fit,
        Ok(_) => panic!("`{formula}` is not a survival transformation fit"),
        Err(error) => panic!("`{formula}`: {error:?}"),
    };
    assert!(fit.outer_iterations > 0, "no smoothing parameter was chosen");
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
    let conditional = fit.covariance_conditional.as_ref().expect("the conditional covariance");
    let corrected = fit.beta_covariance_corrected().expect("the corrected covariance");
    assert_eq!(corrected.dim(), conditional.dim());
    for ((i, j), v) in corrected.indexed_iter() {
        let gap = (v - corrected[[j, i]]).abs();
        assert!(gap <= 1e-9 * (1.0 + v.abs()), "the entry {v} at {i}, {j} is not symmetric");
    }
    // The correction adds variance. The published covariances are truncated to the cone
    // of the baseline afterwards (#3575), so their own diagonals have no order.
    let correction = fit.smoothing_correction().expect("the correction");
    assert_eq!(correction.dim(), conditional.dim());
    let norm = correction.iter().map(|v| v * v).sum::<f64>().sqrt();
    let rounding = gam_linalg::roundoff::accumulation_growth(correction.nrows()) * norm;
    let (least, _) = spectrum(correction);
    assert!(least >= -rounding, "the correction has the eigenvalue {least:e}");
    assert!(correction.diag().iter().any(|&v| v > rounding), "the correction is zero");
}

/// The hazard of one cause rises with x and that of the other falls.
#[test]
fn competing_risks_fit_carries_smoothing_corrected_covariance_2346() {
    let mut rng = TestRng::new(2346);
    let [mut time, mut event, mut x] = [(); 3].map(|()| Vec::new());
    for _ in 0..600 {
        let at = rng.unit();
        let mut wait = |slope: f64| rng.exponential() / (0.18 * (slope * (at - 0.5)).exp());
        let (first, second) = (wait(0.9), wait(-0.9));
        let end = first.min(second);
        time.push(end.min(6.0));
        event.push(if end > 6.0 { 0.0 } else if first <= second { 1.0 } else { 2.0 });
        x.push(at);
    }
    let data = dataset(&[("time", &time), ("event", &event), ("x", &x)]);
    let config = FitConfig {
        survival_likelihood: Some("weibull".to_string()),
        ..FitConfig::default()
    };
    assert_corrected("Surv(time, event) ~ s(x, bs='tps')", &data, &config);
}

/// A Gompertz hazard. A Weibull one is straight in log time and leaves nothing to smooth.
#[test]
fn survival_transformation_fit_publishes_smoothing_corrected_covariance_2912() {
    let mut rng = TestRng::new(2912);
    let [mut time, mut event, mut x] = [(); 3].map(|()| Vec::new());
    for _ in 0..600 {
        let at = rng.normal();
        let death = (1.0 + 0.9 * rng.exponential() / (0.05 * (0.7 * at).exp())).ln() / 0.9;
        let censored = (6.0 * rng.exponential()).min(12.0);
        time.push(death.min(censored));
        event.push(f64::from(death <= censored));
        x.push(at);
    }
    let data = dataset(&[("t", &time), ("event", &event), ("x", &x)]);
    let config = FitConfig {
        survival_likelihood: Some("transformation".to_string()),
        time_basis: "ispline".to_string(),
        time_degree: 3,
        time_num_internal_knots: 6,
        ..FitConfig::default()
    };
    assert_corrected("Surv(t, event) ~ x + survmodel(spec=net)", &data, &config);
}
