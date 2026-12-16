//! A Weibull baseline adds `k (ln t − ln λ)` to the transformation model. The I-spline basis holds
//! `ln t` in a direction without a penalty, so `k` and `λ` changed nothing, and the fit depended on
//! where their search ended (#1561, docs/convergence_theory/transformation-survival.md, theorem
//! 5.1). There is no search now, and the fit is the one with the linear baseline.

use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_linalg::faer_ndarray::FaerEigh;
use gam_models::fit_orchestration::FitConfig;
use gam_models::inference::model::FittedModel;
use gam_models::inference::model_payload_builders::fit_formula_to_payload;
use gam_models::survival::{SurvivalTimeBasisConfig, build_survival_time_basis};
use gam_test_support::rng::TestRng;
use ndarray::Array1;

const N: usize = 400;

/// Weibull times with proportional hazards and even censoring.
fn cohort() -> EncodedDataset {
    let mut rng = TestRng::new(0x1561_0000_0005);
    let records = (0..N).map(|_| {
        let x = -1.0 + 2.0 * rng.unit();
        let hazard = -rng.unit().ln();
        let event = (0.7 + (hazard.ln() - 0.6 * x) / 1.5).exp();
        let censored = 0.3 + 5.0 * rng.unit();
        let row = [event.min(censored), f64::from(event <= censored), x];
        StringRecord::from(row.map(|value| value.to_string()).to_vec())
    });
    let records = records.collect();
    let headers = ["time", "event", "x"].map(String::from).to_vec();
    encode_recordswith_inferred_schema(headers, records).expect("a table")
}

#[test]
fn weibull_offset_lies_in_the_ispline_block_null_space_1561() {
    super::install();
    let times = cohort().values.column(0).to_owned();
    let keep_cols = Vec::new();
    let basis = SurvivalTimeBasisConfig::ISpline { degree: 3, knots: Array1::zeros(0), keep_cols };
    let built = build_survival_time_basis(&Array1::zeros(N), &times, basis, Some(8));
    let built = built.expect("the columns of the time");
    assert_eq!((built.penalties.len(), built.nullspace_dims.as_slice()), (1, [1].as_slice()));

    let penalty = &built.penalties[0];
    let (values, vectors) = penalty.eigh(faer::Side::Lower).expect("a spectrum");
    let free = vectors.column(0).to_owned();
    let free = &free * free.sum().signum();
    assert!(free.iter().all(|&step| step > 0.0), "this does not increase: {free}");
    let largest = |v: &Array1<f64>| v.iter().fold(0.0_f64, |most, v| most.max(v.abs()));
    let charge = largest(&penalty.dot(&free));
    assert!(charge <= 1e-10 * largest(&values), "the penalty of it is {charge:e}");

    // It is a line in `ln t`, and its derivative is the slope of that line over `t`.
    let centred = |v: Array1<f64>| &v - v.mean().expect("rows");
    let image = centred(built.x_exit_time.to_dense().dot(&free));
    let logs = centred(times.mapv(f64::ln));
    let slope = logs.dot(&image) / logs.dot(&logs);
    assert!(slope > 0.0, "{slope}");
    let off = largest(&(&image - &(&logs * slope)));
    assert!(off <= 1e-10 * slope, "{off:e} from a line with the slope {slope}");
    let off = largest(&(built.x_derivative_time.to_dense().dot(&free) * &times - slope));
    assert!(off <= 1e-10 * slope, "the derivative is off by {off:e} from {slope}");
}

#[test]
fn weibull_target_transformation_fit_is_the_linear_target_fit_1561() {
    super::install();
    let data = cohort();
    let [linear, weibull] = ["linear", "weibull"].map(|target| {
        let config = FitConfig {
            survival_likelihood: Some("transformation".to_string()),
            baseline_target: target.to_string(),
            ..FitConfig::default()
        };
        let payload = fit_formula_to_payload("Surv(time, event) ~ x".to_string(), &data, &config)
            .unwrap_or_else(|error| panic!("{target}: {error}"));
        let times = [0.25, 0.5, 1.0, 2.0, 4.0];
        let model = FittedModel::from_payload(payload);
        super::predict_at(&model, &data, Some(&times)).cumulative_hazard
    });
    for (one, other) in weibull.iter().zip(&linear) {
        assert!((one / other - 1.0).abs() <= 1e-12, "a hazard of {one}, not {other}");
    }
}
