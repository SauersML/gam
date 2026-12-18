//! Families whose noise has a formula of its own, as their saved models predict and generate.

use crate::common::{config, dataset, grid, saved};
use gam::FitConfig;
use gam::generative::sampleobservation_seeded_replicates;
use gam::inference::model::FittedModel;
use gam::test_support::rng::{Distributions, TestRng};
use gam_inference::predict::{
    InferenceCovarianceMode, PredictOptions, generative_spec_for_saved_model, predict_table,
};
use gam_math::special::logistic;

/// A response with this mean at `x` and this precision, which gives it a standard deviation.
struct Response {
    family: &'static str,
    mean: fn(f64) -> f64,
    precision: fn(f64) -> f64,
    sd: fn(f64, f64) -> f64,
    draw: fn(f64, f64, &mut TestRng) -> f64,
}

/// The noise was once dropped, and data that were generated had one spread everywhere (#1125). A
/// gamma, a negative binomial or a Tweedie fit could not be predicted at all (#1119). The precision
/// is `1/φ` for the Tweedie and the parameter itself for the others, which is easy to mix up. Along
/// `x` each true spread changes at least twofold for a given mean.
#[test]
fn predicted_and_generated_data_have_the_spread_of_the_data() {
    let gamma = Response {
        family: "gamma",
        mean: |x| (0.5 + 0.4 * x).exp(),
        precision: |x| (1.0 - 0.8 * x).exp(),
        sd: |mu, shape| mu / shape.sqrt(),
        draw: |mu, shape, rng| rng.gamma(shape, mu / shape),
    };
    let negative_binomial = Response {
        family: "negative-binomial",
        sd: |mu, size| (mu + mu * mu / size).sqrt(),
        draw: |mu, size, rng| {
            let rate = rng.gamma(size, mu / size);
            rng.poisson(rate) as f64
        },
        ..gamma
    };
    let tweedie = Response {
        family: "tweedie(p=1.5)",
        sd: |mu, precision| (mu.powf(1.5) / precision).sqrt(),
        draw: |mu, precision, rng| rng.tweedie(mu, 1.5, 1.0 / precision),
        ..gamma
    };
    let gaussian = Response {
        family: "gaussian",
        sd: |_, precision| precision.sqrt().recip(),
        draw: |mu, precision, rng| mu + rng.normal() / precision.sqrt(),
        ..gamma
    };
    let beta = Response {
        family: "beta",
        mean: |x| logistic(0.2 + 0.5 * x),
        precision: |x| (1.6 - x).exp(),
        sd: |mu, precision| (mu * (1.0 - mu) / (1.0 + precision)).sqrt(),
        draw: |mu, precision, rng| rng.beta(precision * mu, precision * (1.0 - mu)),
    };
    let x: Vec<f64> = grid(2000).iter().map(|u| 3.0 * u - 1.5).collect();
    let places = [-1.0, 0.0, 1.0];
    for case in [gamma, negative_binomial, tweedie, gaussian, beta] {
        let family = case.family;
        let mut rng = TestRng::new(1125);
        let mut draw = |&x: &f64| (case.draw)((case.mean)(x), (case.precision)(x), &mut rng);
        let y: Vec<f64> = x.iter().map(&mut draw).collect();
        let settings = FitConfig { noise_formula: Some("s(x, k=6)".to_string()), ..config(family) };
        let model = saved("y ~ s(x, k=6)", &dataset(&[("x", &x), ("y", &y)]), &settings);
        let edf = model.fit_result.as_ref().expect("a saved fit").edf_total();
        assert!(edf.is_some_and(|edf| 2.0 < edf && edf <= 12.0), "{family}: {edf:?}");

        let rows = dataset(&[("x", &places)]);
        let options = PredictOptions {
            level: Some(0.95),
            observation_interval: true,
            ..PredictOptions::default()
        };
        let predicted = predict_table(&model, &rows, &options).expect("a prediction");
        let [mean, sd, lower, upper, least, most] = [
            "posterior_mean",
            "noise_scale",
            "posterior_mean_lower",
            "posterior_mean_upper",
            "observation_lower",
            "observation_upper",
        ]
        .map(|name| predicted.column(name).expect("a column"));
        let law = generative_spec_for_saved_model(&model, &rows).expect("a law");
        let generated =
            sampleobservation_seeded_replicates(&law, 0, 40_000, 1125).expect("generated data");
        for (row, &x) in places.iter().enumerate() {
            let what = format!("{family} at {x}");
            let truth = (case.mean)(x);
            let true_sd = (case.sd)(truth, (case.precision)(x));
            let (mean, sd) = (mean[row], sd[row]);
            assert!((mean / truth - 1.0).abs() < 0.15, "{what}: the mean is {mean}, not {truth}");
            assert!((sd / true_sd - 1.0).abs() < 0.2, "{what}: a spread of {sd}, not {true_sd}");
            let band = [least[row], lower[row], mean, upper[row], most[row]];
            assert!(band.is_sorted() && lower[row] < upper[row], "{what}: {band:?}");
            let drawn = generated.column(row);
            let ratio = drawn.std(1.0) / sd;
            assert!((ratio - 1.0).abs() < 0.05, "{what}: generated with {ratio} of the spread");
            let off = (drawn.mean().expect("draws") - mean) / sd;
            assert!(off.abs() < 0.05, "{what}: the mean of generated data is off by {off} spreads");
        }
    }
}

/// The two shares add up to one, so one of them is dropped from the mean and one from the noise.
/// What is left of the information has another number of coefficients than the fit, and a model
/// saved without a covariance could not turn it into standard errors (#1561).
#[test]
fn a_model_without_a_covariance_has_the_same_bands_1561() {
    let mut rng = TestRng::new(1561);
    let [mut x, mut share, mut rest, mut y] = [const { Vec::new() }; 4];
    for _ in 0..200 {
        let (at, part) = (rng.unit(), rng.unit());
        x.push(at);
        share.push(part);
        rest.push(1.0 - part);
        y.push((6.0 * at).sin() + 0.4 * part + 0.2 * rng.normal());
    }
    let data = dataset(&[("x", &x), ("share", &share), ("rest", &rest), ("y", &y)]);
    let terms = "s(x) + linear(share, double_penalty=false) + linear(rest, double_penalty=false)";
    let settings = FitConfig { noise_formula: Some(terms.to_string()), ..config("gaussian") };
    let mut model = saved(&format!("y ~ {terms}"), &data, &settings);
    let errors = |model: &FittedModel| {
        let covariance_mode = Some(InferenceCovarianceMode::Conditional);
        let options =
            PredictOptions { level: Some(0.95), covariance_mode, ..PredictOptions::default() };
        let predicted = predict_table(model, &data, &options).expect("a prediction");
        predicted.column("posterior_mean_standard_error").expect("standard errors").to_vec()
    };
    let expected = errors(&model);
    let fit = model.fit_result.as_mut().expect("a saved fit");
    let gauge = &fit.geometry.as_ref().expect("the information").coefficient_gauge;
    assert_eq!(gauge.raw_total(), gauge.reduced_total() + 2, "nothing was dropped");
    assert!(fit.covariance_conditional.take().is_some(), "there was no covariance");
    for (row, (found, expected)) in errors(&model).iter().zip(&expected).enumerate() {
        let off = found / expected - 1.0;
        assert!(*expected > 0.0 && off.abs() < 1e-8, "row {row}: {found}, not {expected}");
    }
}
