//! A predicted probability or count is the average over what the data leave open about the
//! coefficients. These tests draw the coefficients, predict from every draw, and average.

use crate::common::{config, dataset, marginal_slope, saved};
use faer::Side;
use gam::FitConfig;
use gam::data::EncodedDataset;
use gam::faer_ndarray::FaerEigh;
use gam::families::survival::predict::{
    InferenceCovarianceMode, SurvivalPredictEstimand, SurvivalPredictRequest,
    predict_survival_coefficient_law,
};
use gam::inference::model::FittedModel;
use gam::test_support::rng::{Distributions, TestRng};
use gam_inference::predict::{
    PredictOptions, Prediction, SurvivalSurfaces, predict_posterior_draws,
    predict_survival_surfaces, predict_table,
};
use gam_math::probability::{normal_cdf, normal_pdf, standard_normal_quantile};
use gam_solve::model_types::{CovarianceRoots, PosteriorCenter};
use ndarray::{Array1, Array2, ArrayView1, Axis, s};
use rayon::iter::{IntoParallelIterator, ParallelIterator};

/// The model with three times the uncertainty, within which no curve is a line. The smoothing
/// parameters add as much variance again. Its posterior is the normal law of `mirrored_draws`:
/// around the coefficients, and with these covariances, not with the roots of the fit's own.
fn less_certain(formula: &str, data: &EncodedDataset, config: &FitConfig) -> FittedModel {
    let mut model = saved(formula, data, config);
    let fit = model.fit_result.as_mut().expect("a saved fit");
    let covariance = fit.covariance_conditional.as_ref().expect("a covariance") * 9.0;
    fit.covariance_corrected = Some(&covariance * 2.0);
    fit.covariance_conditional = Some(covariance);
    fit.artifacts.covariance_roots = CovarianceRoots::default();
    fit.artifacts.posterior_center = PosteriorCenter::AtCoefficients;
    model
}

/// Coefficients from the posterior. After each draw comes its mirror image, so the average of the
/// two has no error of first order.
fn mirrored_draws(model: &FittedModel, pairs: usize) -> Array2<f64> {
    let fit = model.fit_result.as_ref().expect("a saved fit");
    let covariance = fit.covariance_conditional.as_ref().expect("a covariance");
    let (values, vectors) = covariance.eigh(Side::Lower).expect("eigenvalues");
    let factor = vectors * values.mapv(|value| value.max(0.0).sqrt());
    let mut rng = TestRng::new(2927);
    let steps = Array2::from_shape_fn((pairs, values.len()), |_| rng.normal()).dot(&factor.t());
    let mut draws = Array2::zeros((2 * pairs, values.len()));
    for (mut pair, step) in draws.axis_chunks_iter_mut(Axis(0), 2).zip(steps.outer_iter()) {
        pair.row_mut(0).assign(&(&fit.beta + &step));
        pair.row_mut(1).assign(&(&fit.beta - &step));
    }
    draws
}

/// The average of a column of mirrored draws, and how far chance may move it.
fn average(column: ArrayView1<f64>) -> [f64; 2] {
    let pairs: Array1<f64> =
        column.exact_chunks(2).into_iter().map(|pair| 0.5 * (pair[0] + pair[1])).collect();
    let error = pairs.std(1.0) / (pairs.len() as f64).sqrt();
    [pairs.mean().expect("draws"), 4.5 * error + 1e-6]
}

fn predict(
    model: &FittedModel,
    rows: &EncodedDataset,
    band: Option<InferenceCovarianceMode>,
) -> Prediction {
    let level = band.map(|_| 0.95);
    let options = PredictOptions { level, covariance_mode: band, ..PredictOptions::default() };
    predict_table(model, rows, &options).expect("a prediction")
}

/// 400 rows with a covariate, a normal score, a skewed one, and responses.
fn responses() -> EncodedDataset {
    let mut rng = TestRng::new(400);
    let mut columns = [const { Vec::new() }; 7];
    for _ in 0..400 {
        let x = 2.0 * rng.unit() - 1.0;
        let (normal, skewed) = (rng.normal(), rng.exponential() - 1.0);
        let (risk, slope) = (0.9 * (2.0 * x).sin() - 0.7, 0.45 + 0.35 * x);
        let mut event = |eta: f64| f64::from(rng.unit() < normal_cdf(eta));
        let events = [
            event(risk * (-0.5 * x).exp()),
            event(risk * (1.0 + slope * slope).sqrt() + slope * normal),
            event(risk + slope * skewed),
        ];
        let count = rng.poisson((risk + 1.0).exp()) as f64;
        let row = [x, normal, skewed, events[0], events[1], events[2], count];
        columns.iter_mut().zip(row).for_each(|(column, value)| column.push(value));
    }
    let names = ["x", "normal", "skewed", "event", "beside_normal", "beside_skewed", "count"];
    let columns: Vec<(&str, &[f64])> =
        names.into_iter().zip(columns.iter().map(Vec::as_slice)).collect();
    dataset(&columns)
}

/// Both scores have the value `score + shift`.
fn new_rows(shift: f64) -> EncodedDataset {
    let [mut x, mut z] = [const { Vec::new() }; 2];
    for at in [-0.8, -0.3, 0.2, 0.7] {
        for score in [-0.9, 0.5, 2.0] {
            x.push(at);
            z.push(score + shift);
        }
    }
    dataset(&[("x", &x), ("normal", &z), ("skewed", &z)])
}

fn beside(score: &str) -> (String, FitConfig) {
    let settings = marginal_slope::settings("s(x, k=5)");
    let settings = FitConfig { z_column: Some(score.to_string()), ..settings };
    (format!("beside_{score} ~ s(x, k=6)"), settings)
}

/// With a formula for the noise, or a slope, the linear predictor is not linear in the
/// coefficients: a slope moves the level that keeps the mean over the scores. The first version
/// took it for linear, and its probabilities were wrong by more than 0.002 (#2927). Asking for a
/// band does not move the mean, whatever the band contains (#3421).
#[test]
fn the_mean_is_the_average_over_the_posterior_2927() {
    let data = responses();
    let plain = |response: &str, family: &str, link: Option<&str>| {
        let config = FitConfig { link: link.map(str::to_string), ..config(family) };
        (format!("{response} ~ s(x, k=6)"), config)
    };
    let (formula, noisy) = plain("event", "binomial", Some("probit"));
    // A penalized slope of the noise can shrink to zero, and the predictor is linear then.
    let noise = Some("linear(x, double_penalty=false)".to_string());
    let noisy = (formula, FitConfig { noise_formula: noise, ..noisy });
    let rows = new_rows(0.0);
    for ((formula, config), linear) in [
        (plain("event", "binomial", None), true),
        (plain("event", "binomial", Some("cloglog")), true),
        (plain("count", "poisson", None), true),
        (noisy, false),
        (beside("normal"), false),
        (beside("skewed"), false),
    ] {
        let model = less_certain(&formula, &data, &config);
        let what = format!("{formula}, {}", model.predict_model_class().name());
        let point = |prediction: &Prediction| -> Vec<f64> {
            prediction.column(model.prediction_point_column()).expect("a mean").to_vec()
        };
        let error = |prediction: &Prediction| -> Vec<f64> {
            let names = ["linear_predictor_standard_error", "eta_std_error"];
            names.iter().find_map(|name| prediction.column(name)).expect("an error").to_vec()
        };
        let [narrow, wide] = [
            InferenceCovarianceMode::Conditional,
            InferenceCovarianceMode::SmoothingCorrected,
        ]
        .map(|band| predict(&model, &rows, Some(band)));
        let mean = point(&predict(&model, &rows, None));
        assert!(mean == point(&narrow) && mean == point(&wide), "{what}: a band moves the mean");
        let errors = error(&narrow);
        assert!(errors.iter().zip(error(&wide)).all(|(narrow, wide)| *narrow < wide), "{what}");

        let draws = mirrored_draws(&model, 10_000);
        let drawn = predict_posterior_draws(&model, &rows, draws.view()).expect("predictions");
        let plugin = narrow.column("mean_plugin").expect("a plug-in mean");
        let eta = &narrow.columns[0].1;
        let mut shortcut_fails = false;
        for (row, &mean) in mean.iter().enumerate() {
            let [expected, bar] = average(drawn.mean.column(row));
            let gap = (mean - expected).abs();
            assert!(gap <= bar, "{what}, row {row}: {mean}, and the draws have {expected}");
            let shortcut = match linear {
                true => plugin[row],
                false => normal_cdf(eta[row] / 1.0_f64.hypot(errors[row])),
            };
            shortcut_fails |= (shortcut - expected).abs() > 2.0 * bar;
        }
        assert!(shortcut_fails, "{what}: a simpler mean passes, so this shows nothing");
    }
}

/// How fast the probability goes up along the score, itself and as a normal quantile.
#[test]
fn the_slope_along_the_score_is_that_of_the_mean() {
    let data = responses();
    for score in ["normal", "skewed"] {
        let (formula, config) = beside(score);
        let model = less_certain(&formula, &data, &config);
        let at = |shift: f64, name: &str| {
            let prediction = predict(&model, &new_rows(shift), None);
            Array1::from(prediction.column(name).expect("a column").to_vec())
        };
        let mean = |shift: f64| at(shift, "mean");
        let step = 0.02;
        let near = mean(step) - mean(-step);
        let far = mean(2.0 * step) - mean(-2.0 * step);
        let expected = (near * 8.0 - far) / (12.0 * step);
        let [slope, probit] =
            ["mean_score_derivative", "probit_score_derivative"].map(|name| at(0.0, name));
        for (row, mean) in mean(0.0).iter().enumerate() {
            let (found, expected) = (slope[row], expected[row]);
            assert!((found - expected).abs() < 1e-6, "{score}, row {row}: {found}, not {expected}");
            let density = normal_pdf(standard_normal_quantile(*mean).expect("a quantile"));
            let ratio = probit[row] * density / found;
            assert!((ratio - 1.0).abs() < 1e-9, "{score}, row {row}: a ratio of {ratio}");
        }
    }
}

/// The hazard is that of the average survival: the average density over the average survival. A
/// rule with two points for each coefficient was wrong by 0.002 here (#2931).
#[test]
fn survival_and_its_hazard_are_averages_over_the_posterior_2931() {
    let mut rng = TestRng::new(2931);
    let mut columns = [const { Vec::new() }; 6];
    for _ in 0..800 {
        let (normal, skewed) = (rng.normal(), rng.exponential() - 1.0);
        let end = 0.35 + 5.0 * rng.unit();
        let mut follow = |score: f64| {
            let q = (rng.normal() - 0.6 * score) / 1.36_f64.sqrt();
            let death = ((q + 1.15) / 0.95).exp();
            [death.min(end), f64::from(death <= end)]
        };
        let ([time, event], [other_time, other_event]) = (follow(normal), follow(skewed));
        let row = [normal, skewed, time, event, other_time, other_event];
        columns.iter_mut().zip(row).for_each(|(column, value)| column.push(value));
    }
    let [normal, skewed, time, event, other_time, other_event] = &columns;
    let times = [0.75, 1.5, 3.0];
    let rows =
        dataset(&[("time", &[1.0; 3]), ("event", &[0.0; 3]), ("z", &[-0.9, 0.5, 2.0])]);
    for (what, score, time, event) in
        [("normal", normal, time, event), ("skewed", skewed, other_time, other_event)]
    {
        let config = FitConfig {
            survival_likelihood: Some("marginal-slope".to_string()),
            slope_formula: Some("1".to_string()),
            z_column: Some("z".to_string()),
            slope_time_k: Some(4),
            slope_time_degree: 2,
            baseline_target: "weibull".to_string(),
            time_num_internal_knots: 3,
            ..FitConfig::default()
        };
        let data = dataset(&[("time", time), ("event", event), ("z", score)]);
        let model = less_certain("Surv(time, event) ~ 1", &data, &config);
        let surfaces = |band: Option<InferenceCovarianceMode>| {
            let level = band.map(|_| 0.95);
            let options =
                PredictOptions { level, covariance_mode: band, ..PredictOptions::default() };
            match predict_survival_surfaces(&model, &rows, &options, &times).expect("surfaces") {
                SurvivalSurfaces::SingleEvent(surfaces) => surfaces,
                SurvivalSurfaces::CompetingRisks(_) => panic!("one kind of event"),
            }
        };
        let found = surfaces(None);
        let [narrow, wide] = [
            InferenceCovarianceMode::Conditional,
            InferenceCovarianceMode::SmoothingCorrected,
        ]
        .map(|band| {
            let banded = surfaces(Some(band));
            assert!(
                banded.survival == found.survival && banded.hazard == found.hazard,
                "{what}: a band moves the mean"
            );
            banded.survival_se.expect("standard errors")
        });
        assert!(narrow.iter().zip(&wide).all(|(narrow, wide)| narrow < wide), "{what}");

        let columns = rows.column_map();
        let zeros = Array1::zeros(3);
        let law = |model: &FittedModel| -> Vec<f64> {
            let law = predict_survival_coefficient_law(SurvivalPredictRequest {
                model,
                data: rows.values.view(),
                col_map: &columns,
                training_headers: model.training_headers.as_ref(),
                primary_offset: &zeros,
                noise_offset: &zeros,
                time_grid: Some(&times),
                with_uncertainty: false,
                estimand: SurvivalPredictEstimand::Plugin,
            })
            .expect("a law");
            let density = &law.survival * &law.hazard;
            law.survival.iter().chain(&density).copied().collect()
        };
        let draws = mirrored_draws(&model, 2_000);
        let drawn: Vec<Vec<f64>> = (0..draws.nrows())
            .into_par_iter()
            .map_init(
                || model.clone(),
                |model, draw| {
                    let fit = model.fit_result.as_mut().expect("a saved fit");
                    fit.beta.assign(&draws.row(draw));
                    let mut start = 0;
                    for block in &mut fit.blocks {
                        let end = start + block.beta.len();
                        block.beta.assign(&draws.slice(s![draw, start..end]));
                        start = end;
                    }
                    law(model)
                },
            )
            .collect();
        let plugin = law(&model);
        let density = &found.survival * &found.hazard;
        let mut plugin_fails = false;
        for (cell, found) in found.survival.iter().chain(&density).enumerate() {
            let column: Array1<f64> = drawn.iter().map(|draw| draw[cell]).collect();
            let [expected, bar] = average(column.view());
            let gap = (found - expected).abs();
            assert!(gap <= bar, "{what}, cell {cell}: {found}, and the draws have {expected}");
            plugin_fails |= (plugin[cell] - expected).abs() > 2.0 * bar;
        }
        assert!(plugin_fails, "{what}: the fitted coefficients pass, so this shows nothing");
    }
}
