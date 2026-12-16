//! The latent score of a transformation-normal model, `h(y | x)` with
//! `P(Y <= y | x) = Φ(h(y | x))`, and the draws of its coefficients.

use crate::common::dataset;
use gam::data::EncodedDataset;
use gam::hmc::{NUTS_CHAINS, NutsConfig, PosteriorSampler};
use gam::inference::model::FittedModel;
use gam::inference::model_payload_builders::fit_formula_to_payload;
use gam::predict::input::build_transformation_normal_observed_scores;
use gam::sample::sample_saved_model;
use gam::smooth::build_term_collection_design;
use gam::test_support::rng::TestRng;
use gam::{FitConfig, FitResult, fit_from_formula};
use gam_math::probability::{normal_cdf, standard_normal_quantile};
use gam_models::marginal_slope_orthogonal::score_influence_jacobian;
use ndarray::Array1;

fn settings() -> FitConfig {
    FitConfig { transformation_normal: true, ..FitConfig::default() }
}

fn saved(formula: &str, data: &EncodedDataset) -> FittedModel {
    gam::init_parallelism();
    let payload = fit_formula_to_payload(formula.to_string(), data, &settings());
    FittedModel::from_payload(payload.unwrap_or_else(|error| panic!("`{formula}`: {error:?}")))
}

/// The scores of the training rows that the fit itself found.
fn fitted_scores(model: &FittedModel) -> Array1<f64> {
    model.fit_result.as_ref().expect("a saved fit").block_states[0].eta.clone()
}

/// Standard normal `z` and a model of `y = exp(z)`, whose transformation is `ln y`.
fn lognormal() -> (Vec<f64>, EncodedDataset, FittedModel) {
    let mut rng = TestRng::new(2600);
    let z: Vec<f64> = (0..256).map(|_| rng.normal()).collect();
    let y: Vec<f64> = z.iter().map(|z| z.exp()).collect();
    let data = dataset(&[("y", &y)]);
    let model = saved("y ~ 1", &data);
    (z, data, model)
}

/// A density divided by the mass between the fitted ends of the response had no mode, and
/// the fit was refused. The fitted scores are now nearer to `z` than the normal quantiles
/// of the ranks, which use the same data without any smoothness.
#[test]
fn ctn_recovers_the_true_lognormal_transform_2600() {
    let (z, _, model) = lognormal();
    let fitted = fitted_scores(&model);
    let n = z.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| z[i].total_cmp(&z[j]));
    for pair in order.windows(2) {
        let (low, high) = (fitted[pair[0]], fitted[pair[1]]);
        assert!(high >= low - 1e-9, "the transformation falls from {low} to {high}");
    }
    let (mut error, mut rank_error, mut distance) = (0.0, 0.0, 0.0_f64);
    for (rank, &row) in order.iter().enumerate() {
        let below = rank as f64 / n as f64;
        let quantile = standard_normal_quantile((rank as f64 + 1.0) / (n as f64 + 1.0));
        error += (fitted[row] - z[row]).powi(2);
        rank_error += (quantile.expect("inside (0, 1)") - z[row]).powi(2);
        let level = normal_cdf(fitted[row]);
        distance = distance.max(level - below).max(below + 1.0 / n as f64 - level);
    }
    assert!(error < rank_error, "squared errors {error} and {rank_error} of the ranks");
    let limit = 1.358 / (n as f64).sqrt();
    assert!(distance < limit, "the levels are {distance} from uniform, over {limit}");
}

/// The published coefficients are the mean of a normal law cut off where the transformation
/// falls. The sampler once cut that mean's own normal law a second time, and called the
/// draws converged without looking (#3724).
#[test]
fn transformation_normal_draws_come_from_the_persisted_truncated_law_3724() {
    let (_, data, model) = lognormal();
    let config = NutsConfig { n_samples: 1000, seed: 3724 };
    let headers = model.training_headers.as_ref();
    let draws =
        sample_saved_model(&model, data.values.view(), &data.column_map(), headers, &config)
            .expect("posterior draws");
    assert_eq!(draws.sampler, PosteriorSampler::TruncatedLaplaceHmc);
    assert_eq!(draws.samples.nrows(), 1000 * NUTS_CHAINS);
    assert!(draws.converged, "rhat {}, ess {}", draws.rhat, draws.ess);
    let published = &model.fit_result.as_ref().expect("a saved fit").beta;
    assert_eq!(draws.samples.ncols(), published.len());
    for (j, wanted) in published.iter().enumerate() {
        let (mean, sd) = (draws.posterior_mean[j], draws.posterior_std[j]);
        let rounding = draws.samples.nrows() as f64 * f64::EPSILON * wanted.abs();
        let limit = 5.0 * sd / draws.ess.sqrt() + rounding;
        let gap = (mean - wanted).abs();
        assert!(gap <= limit, "{j}: the draws have the mean {mean}, not {wanted}");
    }
}

/// `y = 0.4 x + 0.9 noise`.
fn line() -> EncodedDataset {
    let mut rng = TestRng::new(2680);
    let x: Vec<f64> = (0..200).map(|_| rng.normal()).collect();
    let y: Vec<f64> = x.iter().map(|x| 0.4 * x + 0.9 * rng.normal()).collect();
    dataset(&[("x", &x), ("y", &y)])
}

/// Prediction once squared the coefficients that the fit uses as they are.
#[test]
fn ctn_predict_score_reproduces_the_fitted_score_2680() {
    let data = line();
    let model = saved("y ~ s(x, k=5)", &data);
    let (y, zeros) = (data.values.column(1).to_owned(), Array1::zeros(data.values.nrows()));
    let (rows, columns) = (data.values.view(), data.column_map());
    let headers = model.training_headers.as_ref();
    let scores =
        build_transformation_normal_observed_scores(&model, rows, &columns, headers, &y, &zeros)
            .expect("the scores of the training rows");
    for (row, (score, fitted)) in scores.iter().zip(&fitted_scores(&model)).enumerate() {
        assert!((score - fitted).abs() < 1e-9, "row {row}: {score}, but the fit has {fitted}");
    }
    // A marginal-slope fit takes these scores only if they are standard normal so far.
    let (n, mean, sd) = (scores.len() as f64, scores.mean().expect("scores"), scores.std(1.0));
    assert!(mean.abs() < 4.0 / n.sqrt(), "the scores have the mean {mean}");
    assert!((sd - 1.0).abs() < 4.0 / (2.0 * n).sqrt(), "the scores have the spread {sd}");
}

/// The derivatives of the scores by the coefficients, against differences of the scores the
/// same function returns: one coefficient for every function of the response.
#[test]
fn ctn_score_influence_jacobian_matches_its_own_finite_difference_2680() {
    let data = line();
    let fit = match fit_from_formula("y ~ s(x, k=5)", &data, &settings()) {
        Ok(FitResult::TransformationNormal(fit)) => fit,
        Ok(_) => panic!("not a transformation-normal fit"),
        Err(error) => panic!("{error:?}"),
    };
    let (y, zeros) = (data.values.column(1).to_owned(), Array1::zeros(data.values.nrows()));
    let influence = |shift: Option<(usize, f64)>| {
        let mut moved = fit.clone();
        if let Some((index, step)) = shift {
            moved.fit.block_states[0].beta[index] += step;
        }
        score_influence_jacobian(&moved, &y, data.values.view(), &zeros).expect("the influence")
    };
    let base = influence(None);
    let design = build_term_collection_design(data.values.view(), &fit.covariate_spec_resolved);
    let width = design.expect("the covariate design").design.ncols();
    let functions = base.columns.ncols() / width;
    assert!(functions >= 2 && base.columns.ncols() == functions * width);
    for k in 0..functions {
        let index = k * width + k % width;
        let step = 1e-6 * fit.fit.block_states[0].beta[index].abs().max(1.0);
        let slope = (influence(Some((index, step))).z - influence(Some((index, -step))).z)
            / (2.0 * step);
        // Beyond ±7.03 the score is a constant.
        let inside = base.z.iter().enumerate().filter(|(_, z)| z.abs() < 7.0);
        let pairs: Vec<_> =
            inside.map(|(row, _)| (base.columns[[row, index]], slope[row])).collect();
        assert!(pairs.len() > 190, "only {} scores are not at an end", pairs.len());
        let scale = pairs.iter().fold(0.0, |most: f64, (exact, _)| most.max(exact.abs()));
        let gap = pairs.iter().fold(0.0, |most: f64, (exact, d)| most.max((exact - d).abs()));
        assert!(scale > 0.0 && gap < 1e-3 * scale, "function {k}: off by {gap:e} of {scale:e}");
    }
}
