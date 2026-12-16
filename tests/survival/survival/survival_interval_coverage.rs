//! Coverage of the survival probabilities a prediction reports with an
//! uncertainty (#1869, #1870, #1871, #1891).

use crate::common::coverage::{Interval, LEVELS, assert_coverage, between, interior_row, smooth};
use crate::common::{cli_fit, cli_predict, dataset, grid, read_column, write_csv};
use gam::families::survival::predict::{
    SurvivalPredictEstimand, SurvivalPredictRequest, SurvivalPredictionCovarianceMode,
    predict_survival,
};
use gam::inference::model::FittedModel;
use gam::test_support::calibration::{CalibrationRng, standard_normal_quantile};
use gam::test_support::rng::Distributions;
use gam_math::probability::normal_cdf;
use ndarray::Array1;
use std::path::Path;

const SHAPE: f64 = 1.3;
const QUERY_TIME: f64 = 0.7;

/// The log scale of a Weibull time, a smooth function of the covariate.
fn log_scale(rng: &mut CalibrationRng) -> impl Fn(f64) -> f64 + use<> {
    smooth(rng, -0.2..0.2, 0.3..0.7, 0.7..1.5)
}

fn weibull_time(log_scale: f64, rng: &mut CalibrationRng) -> f64 {
    log_scale.exp() * (-rng.unit().ln()).powf(1.0 / SHAPE)
}

fn weibull_survival(time: f64, log_scale: f64) -> f64 {
    (-(time / log_scale.exp()).powf(SHAPE)).exp()
}

/// The time that is seen, and whether it is the event.
fn censor(time: f64, limit: f64) -> (f64, f64) {
    (time.min(limit), if time <= limit { 1.0 } else { 0.0 })
}

/// The band `gam predict` writes, at its widest level only. With 30 fits it can
/// show a band that is too short, not one that is too long.
#[test]
fn survival_probability_band_covers_truth_at_nominal() {
    let folder = tempfile::tempdir().expect("tempdir");
    let path = |name: &str| folder.path().join(name);
    let (train, model, out) = (path("train.csv"), path("model.gam"), path("predicted.csv"));
    let x = grid(150);
    let query = path("query.csv");
    write_csv(&query, &[("x", &x), ("time", &[QUERY_TIME; 150]), ("event", &[0.0; 150])]);
    assert_coverage("survival band", 0x1891_5_012_71A1, 30, |rng| {
        let log_scale = log_scale(rng);
        let observe = |&x: &f64| {
            let time = weibull_time(log_scale(x), rng);
            censor(time, between(rng, 0.3..2.7))
        };
        let (time, event): (Vec<f64>, Vec<f64>) = x.iter().map(observe).unzip();
        let events = event.iter().sum::<f64>() / 150.0;
        assert!((0.25..0.95).contains(&events), "the share of events is {events}");
        write_csv(&train, &[("x", &x), ("time", &time), ("event", &event)]);
        cli_fit(&train, "Surv(time, event) ~ s(x)", &[], &model);
        cli_predict(&model, &query, &["--uncertainty", "--level", "0.95"], &out);

        let row = interior_row(rng, x.len());
        let at = |column: &str| read_column(&out, column)[row];
        let band = Interval { lower: at("mean_lower"), upper: at("mean_upper"), claim: 0.95 };
        (weibull_survival(QUERY_TIME, log_scale(x[row])), vec![band])
    });
}

/// `S ± z·se` at one new row, from the standard error `predict_survival` reports.
fn wald_intervals(
    model: &Path,
    row: &[(&str, &[f64])],
    time_grid: Option<&[f64]>,
    estimand: SurvivalPredictEstimand,
) -> Vec<Interval> {
    let model = FittedModel::load_from_path(model).expect("load the model");
    let data = dataset(row);
    let offset = Array1::zeros(1);
    let request = SurvivalPredictRequest {
        model: &model,
        data: data.values.view(),
        col_map: &data.column_map(),
        training_headers: model.payload().training_headers.as_ref(),
        primary_offset: &offset,
        noise_offset: &offset,
        time_grid,
        with_uncertainty: true,
        estimand,
    };
    let result = predict_survival(request, SurvivalPredictionCovarianceMode::Conditional)
        .expect("survival prediction");
    let survival = result.survival[[0, 0]];
    let error = result.survival_se.expect("standard error")[[0, 0]];
    let interval = |level: f64| {
        let half = standard_normal_quantile(0.5 + level / 2.0) * error;
        let [lower, upper] = [survival - half, survival + half].map(|end| end.clamp(0.0, 1.0));
        Interval { lower, upper, claim: level }
    };
    LEVELS.map(interval).to_vec()
}

/// The posterior-mean estimand integrates over the coefficients.
#[test]
fn survival_posterior_mean_se_covers_true_survival_probability_at_nominal() {
    let folder = tempfile::tempdir().expect("tempdir");
    let (train, model) = (folder.path().join("train.csv"), folder.path().join("model.json"));
    assert_coverage("posterior-mean survival", 0x1891_5_5E_C0DE, 30, |rng| {
        let log_scale = log_scale(rng);
        let mut x = Vec::new();
        let observe = |_| {
            x.push(between(rng, -1.0..1.0));
            censor(weibull_time(log_scale(x[x.len() - 1]), rng), 6.0)
        };
        let (exit, event): (Vec<f64>, Vec<f64>) = (0..150).map(observe).unzip();
        let columns: [(&str, &[f64]); 4] =
            [("entry", &[0.0; 150]), ("exit", &exit), ("event", &event), ("x", &x)];
        write_csv(&train, &columns);
        let formula = "Surv(entry, exit, event) ~ s(x)";
        cli_fit(&train, formula, &["--survival-likelihood", "weibull"], &model);

        let x = between(rng, -0.8..0.8);
        let row: [(&str, &[f64]); 4] =
            [("entry", &[0.0]), ("exit", &[1.0]), ("event", &[1.0]), ("x", &[x])];
        let estimand = SurvivalPredictEstimand::PosteriorMean;
        let intervals = wald_intervals(&model, &row, Some(&[QUERY_TIME]), estimand);
        (weibull_survival(QUERY_TIME, log_scale(x)), intervals)
    });
}

/// The plug-in estimand has a delta-method error of its own, here for a
/// log-normal time with an unknown spread.
#[test]
fn survival_location_scale_delta_method_se_covers_true_survival_probability_at_nominal() {
    const TIME: f64 = 3.0;
    let folder = tempfile::tempdir().expect("tempdir");
    let (train, model) = (folder.path().join("train.csv"), folder.path().join("model.json"));
    let log_time = |x: f64| 1.0 + 0.6 * x;
    let sign = |rng: &mut CalibrationRng| if rng.unit() < 0.5 { -1.0 } else { 1.0 };
    assert_coverage("location-scale survival", 0x1891_10C_5CA1E, 30, |rng| {
        let sigma = between(rng, 0.35..0.65);
        let mut x = Vec::new();
        let observe = |_| {
            x.push(sign(rng));
            let time = (log_time(x[x.len() - 1]) + sigma * rng.normal()).exp();
            censor(time, (-30.0 * rng.unit().ln()).min(60.0))
        };
        let (time, event): (Vec<f64>, Vec<f64>) = (0..300).map(observe).unzip();
        write_csv(&train, &[("t", &time), ("d", &event), ("x", &x)]);
        cli_fit(&train, "Surv(t, d) ~ x", &["--survival-likelihood", "location-scale"], &model);

        let x = sign(rng);
        let row: [(&str, &[f64]); 3] = [("t", &[TIME]), ("d", &[1.0]), ("x", &[x])];
        let intervals = wald_intervals(&model, &row, None, SurvivalPredictEstimand::Plugin);
        (normal_cdf((log_time(x) - TIME.ln()) / sigma), intervals)
    });
}
