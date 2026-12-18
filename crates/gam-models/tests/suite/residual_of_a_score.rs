//! A score whose mean and spread move with a covariate has the residual `ζ = (z − m(x)) / √v(x)`.
//! A saved marginal-slope model gives it for new rows by the map that its fit applied, so one can
//! see whether the law of `ζ` still holds there (#3016).

use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_math::probability::{normal_cdf, normal_logcdf, standard_normal_quantile};
use gam_models::fit_orchestration::{FitConfig, FitResult, fit_model, materialize};
use gam_models::inference::model::FittedModel;
use gam_models::inference::model_payload_builders::fit_formula_to_payload;
use gam_models::inference::predict_input::build_predict_input_for_model;
use gam_test_support::rng::TestRng;
use ndarray::{Array1, Axis};
use std::collections::HashMap;

const ROWS: usize = 2_000;
const LAW: &str = "conditional-location-scale";

fn table<const K: usize>(
    names: [&str; K],
    rows: usize,
    mut row: impl FnMut() -> [f64; K],
) -> EncodedDataset {
    let records = (0..rows).map(|_| {
        StringRecord::from(row().map(|value| value.to_string()).to_vec())
    });
    encode_recordswith_inferred_schema(names.map(str::to_string).to_vec(), records.collect())
        .expect("a table")
}

fn column(data: &EncodedDataset, name: &str) -> Array1<f64> {
    data.values.column(data.column_map()[name]).to_owned()
}

/// `x` and `ζ` are standard normal and know nothing of each other. The score is off the standard
/// scale, so the map has to carry its place and its size as well.
fn score(x: f64, zeta: f64) -> f64 {
    3.0 + 2.0 * (0.6 * x + 0.8 * zeta)
}

/// `Φ` of the index `q √(1 + b²) + b ζ` has the average `Φ(q)` over `ζ`. Here `b` is 0.6.
fn binary(seed: u64) -> EncodedDataset {
    let mut rng = TestRng::new(seed);
    table(["y", "z", "x"], ROWS, || {
        let (x, zeta) = (rng.normal(), rng.normal());
        let index = (0.5 * x - 0.2) * 1.36_f64.sqrt() + 0.6 * zeta;
        [f64::from(rng.unit() < normal_cdf(index)), score(x, zeta), x]
    })
}

/// The same with `q = 0.8 ln t + 0.5 x − 0.2` for the share that has failed by `t`.
fn survival(seed: u64) -> EncodedDataset {
    let mut rng = TestRng::new(seed);
    table(["time", "event", "z", "x"], ROWS, || {
        let (x, zeta) = (rng.normal(), rng.normal());
        let index = standard_normal_quantile(rng.unit()).expect("a share");
        let time = (((index - 0.6 * zeta) / 1.36_f64.sqrt() + 0.2 - 0.5 * x) / 0.8).exp();
        let end = 1.5 + 3.0 * rng.unit();
        [time.min(end), f64::from(time <= end), score(x, zeta), x]
    })
}

fn with_law(law: &str) -> FitConfig {
    FitConfig {
        family: Some("bernoulli-marginal-slope".to_string()),
        z_column: Some("z".to_string()),
        slope_formula: Some("1".to_string()),
        latent_measure: Some(law.to_string()),
        ..FitConfig::default()
    }
}

fn saved(formula: &str, data: &EncodedDataset, config: &FitConfig) -> FittedModel {
    let payload = fit_formula_to_payload(formula.to_string(), data, config);
    FittedModel::from_payload(payload.unwrap_or_else(|error| panic!("{formula}: {error}")))
}

/// The score that a binary fit worked with and its log-likelihood, before anything is saved.
fn of_the_fit(formula: &str, data: &EncodedDataset) -> (Array1<f64>, f64) {
    let config = FitConfig { adaptive_resolution: Some(Vec::new()), ..with_law(LAW) };
    let request = materialize(formula, data, &config).expect("a request").request;
    match fit_model(request) {
        Ok(FitResult::BernoulliMarginalSlope(fit)) => (fit.latent_score, fit.fit.log_likelihood),
        Ok(_) => panic!("{formula}: another kind of fit"),
        Err(error) => panic!("{formula}: {error}"),
    }
}

fn residual(model: &FittedModel, data: &EncodedDataset) -> Option<Array1<f64>> {
    model.latent_conditional_residual(data.values.view(), &data.column_map()).expect("a residual")
}

/// The least-squares slope of `values` on `x` and its standard error.
fn slope(values: &Array1<f64>, x: &Array1<f64>) -> [f64; 2] {
    let [values, x] = [values, x].map(|one| one - one.mean().expect("rows"));
    let slope = values.dot(&x) / x.dot(&x);
    let rest = values - slope * &x;
    [slope, (rest.dot(&rest) / (x.len() - 2) as f64 / x.dot(&x)).sqrt()]
}

/// In new rows the residual has no slope on `x`, and the score has one. The map has an error too,
/// and it comes from as many rows.
fn assert_free_of_the_covariate(residual: &Array1<f64>, new: &EncodedDataset) {
    let x = column(new, "x");
    let [found, error] = slope(residual, &x);
    let limit = 6.0 * 2_f64.sqrt() * error;
    assert!(found.abs() <= limit, "the residual has the slope {found} on x, over {limit}");
    let [found, _] = slope(&column(new, "z"), &x);
    assert!(found.abs() > limit, "the score has only the slope {found} on x");
}

#[test]
fn a_saved_model_gives_the_residual_score_that_its_fit_used_3016() {
    let (data, new) = (binary(0x3016_0000_5EED_0001), binary(0x3016_0000_5EED_0002));
    let model = saved("y ~ x", &data, &with_law(LAW));
    // To the last bit: there is one map.
    assert_eq!(residual(&model, &data), Some(of_the_fit("y ~ x", &data).0));

    let text = serde_json::to_string(&model).expect("a saved model");
    let mut read: FittedModel = serde_json::from_str(&text).expect("a model that was read back");
    let found = residual(&model, &new).expect("a residual");
    assert_eq!(residual(&read, &new).as_ref(), Some(&found));
    assert_free_of_the_covariate(&found, &new);

    // A map is not applied to the columns of another basis.
    let other = saved("y ~ s(x)", &data, &with_law(LAW));
    read.latent_conditioning_spec = other.latent_conditioning_spec.clone();
    let refusal = read
        .latent_conditional_residual(new.values.view(), &new.column_map())
        .expect_err("a basis of another width was read")
        .to_string();
    assert!(refusal.contains("basis columns"), "{refusal}");

    let one_law = saved("y ~ x", &data, &with_law("global-empirical"));
    assert_eq!(residual(&one_law, &new), None, "a residual without a law that moves");
}

/// The score was conditioned on the covariates alone, so its residual asks for no time.
#[test]
fn a_saved_survival_model_gives_the_residual_score_without_a_time_3016() {
    let (data, new) = (survival(0x3016_0000_5EED_0003), survival(0x3016_0000_5EED_0004));
    let config = FitConfig {
        family: None,
        survival_likelihood: Some("marginal-slope".to_string()),
        slope_formula: Some("s(x)".to_string()),
        ..with_law(LAW)
    };
    let model = saved("Surv(time, event) ~ s(x)", &data, &config);
    let residual = |data: &EncodedDataset| {
        let columns = data.column_map();
        let without_time = data.values.select(Axis(1), &[columns["z"], columns["x"]]);
        let columns = HashMap::from([("z".to_string(), 0), ("x".to_string(), 1)]);
        model
            .latent_conditional_residual(without_time.view(), &columns)
            .expect("a residual")
            .expect("a law that moves")
    };
    // The fit keeps the mean and the spread of the residuals it found.
    let found = residual(&data);
    let kept = model.latent_z_conditional_calibration.as_ref().expect("the map");
    for (what, found, kept) in [
        ("mean", found.mean().expect("rows"), kept.post_mean),
        ("spread", found.std(0.0), kept.post_sd),
    ] {
        assert!((found - kept).abs() <= 2e-13, "the {what} is {found}, and {kept} in the fit");
    }
    assert_free_of_the_covariate(&residual(&new), &new);
}

/// The search over the length scale of the marginal surface moves that surface's design, and the
/// score stays conditioned on the design the search started from. The saved model reads the same
/// one: at the training rows it has the fit's `ζ` and the fit's likelihood.
#[test]
fn a_search_over_the_length_scale_leaves_the_residual_score_as_it_was_3016() {
    let mut rng = TestRng::new(0x3016_0000_5EED_0005);
    let data = table(["y", "z", "a", "b"], 300, || {
        let (a, b) = (2.0 * rng.unit() - 1.0, 2.0 * rng.unit() - 1.0);
        let z = 0.8 * (3.0 * a).sin() * (1.5 * b).cos() + 0.6 * rng.normal();
        [f64::from(rng.unit() < normal_cdf(z)), z, a, b]
    });
    let formula = "y ~ matern(a, b, centers=12)";
    let (score, log_likelihood) = of_the_fit(formula, &data);
    let mut model = saved(formula, &data, &with_law(LAW));

    let (rows, columns, y) = (data.values.view(), data.column_map(), column(&data, "y"));
    let none = Array1::zeros(y.len());
    // The largest distance from the score of the fit, and the one from its log-likelihood.
    let apart = |model: &FittedModel| {
        let gap = residual(model, &data).expect("a residual") - &score;
        let headers = model.training_headers.as_ref();
        let input =
            build_predict_input_for_model(model, rows, &columns, headers, &none, &none, false)
                .expect("a prediction input");
        let predictor = model.bernoulli_marginal_slope_predictor().expect("a predictor");
        let eta = predictor.final_eta_from_theta(&input, &predictor.theta()).expect("an index");
        let predicted = eta.iter().zip(&y).map(|(eta, y)| normal_logcdf((2.0 * y - 1.0) * eta));
        [
            gap.iter().fold(0.0_f64, |most, gap| most.max(gap.abs())),
            (predicted.sum::<f64>() - log_likelihood).abs(),
        ]
    };
    let [score, likelihood] = apart(&model);
    assert!(score <= 1e-9, "the residual is {score:e} from that of the fit");
    assert!(likelihood <= 1e-6, "the log-likelihood is {likelihood:e} from that of the fit");

    model.latent_conditioning_spec = model.resolved_termspec.clone();
    let [score, likelihood] = apart(&model);
    assert!(score > 1e-3 && likelihood > 1e-3, "the search moved nothing: {score} {likelihood}");
}
