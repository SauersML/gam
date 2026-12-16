//! The slope of a marginal-slope model can vary over follow-up (#2765, #2767). The rows are drawn
//! from the model itself: with `q(t) = −1.15 + 0.95 ln t` and the slope `b(t) = 0.85 − 0.32 ln t` a
//! row has the survival `Φ(−(q(t) √(1 + b(t)²) + b(t) z))`.

use super::install;
use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_models::fit_orchestration::{FitConfig, FitResult, fit_from_formula};
use gam_test_support::calibration::standard_normal_quantile;
use gam_test_support::reference::pearson;
use gam_test_support::rng::TestRng;
use ndarray::Array1;

fn slope(log_time: f64) -> f64 {
    0.85 - 0.32 * log_time
}

/// The columns time, event and score. The score has the mean 0 and the variance 1.
pub(super) fn cohort(n: usize) -> EncodedDataset {
    let mut rng = TestRng::new(0x2765_2767_5CA1_AB1E);
    let rows: Vec<[f64; 3]> = (0..n)
        .map(|_| [rng.normal(), rng.unit().clamp(1e-6, 1.0 - 1e-6), 0.35 + 5.0 * rng.unit()])
        .collect();
    let scores: Array1<f64> = rows.iter().map(|row| row[0]).collect();
    let (mean, sd) = (scores.sum() / n as f64, scores.std(0.0));
    let records = rows.iter().map(|&[score, survival, censored]| {
        let z = (score - mean) / sd;
        let goal = -standard_normal_quantile(survival);
        let (mut low, mut high) = (-6.0, 6.0);
        for _ in 0..64 {
            let middle = 0.5 * (low + high);
            let b = slope(middle);
            let index = (-1.15 + 0.95 * middle) * (1.0 + b * b).sqrt() + b * z;
            if index < goal { low = middle } else { high = middle }
        }
        let event = (0.5 * (low + high)).exp();
        let time = event.min(censored).clamp(1e-3, 1e3);
        let row = [time, f64::from(event <= censored), z];
        StringRecord::from(row.map(|value| value.to_string()).to_vec())
    });
    let records = records.collect();
    let headers = ["time", "event", "z"].map(String::from).to_vec();
    encode_recordswith_inferred_schema(headers, records).expect("a table")
}

#[test]
fn survival_marginal_slope_recovers_a_follow_up_varying_slope_2765() {
    install();
    let data = cohort(2_400);
    let config = FitConfig {
        survival_likelihood: Some("marginal-slope".to_string()),
        z_column: Some("z".to_string()),
        slope_formula: Some("1".to_string()),
        slope_time_k: Some(4),
        slope_time_degree: 2,
        time_num_internal_knots: 3,
        baseline_target: "weibull".to_string(),
        ..FitConfig::default()
    };
    let fit = fit_from_formula("Surv(time, event) ~ 1", &data, &config).expect("a fit");
    let FitResult::SurvivalMarginalSlope(fit) = fit else {
        panic!("not a marginal-slope fit");
    };
    // A prediction has the columns of the slope from these knots.
    let basis = fit.slope_time_basis.as_ref().expect("the basis of the slope in time");
    assert_eq!((basis.degree, basis.knots.len()), (2, 4 + 2 + 1));

    let slopes = fit.slope_design.design.to_dense().dot(&fit.fit.blocks[2].beta);
    let fitted: Vec<f64> = slopes.iter().map(|value| value + fit.baseline_slope).collect();
    let truth: Vec<f64> = data.values.column(0).iter().map(|time| slope(time.ln())).collect();
    let range = |v: &[f64]| {
        v.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)))
    };
    let ((low, high), correlation) = (range(&fitted), pearson(&fitted, &truth));
    eprintln!("slopes {low} to {high}, true {:?}, correlation {correlation}", range(&truth));
    assert!(high - low > 0.05, "the slope is constant: {low} to {high}");
    assert!(correlation > 0.8, "the slope does not follow the true one: {correlation}");
}
