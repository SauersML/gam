//! The latent score of a transformation-normal model, `h(y | x)` with
//! `P(Y <= y | x) = Φ(h(y | x))`, and the draws of its coefficients.

use crate::common::{config, dataset, saved};
use gam::data::EncodedDataset;
use gam::inference::model::FittedModel;
use gam::predict::input::build_transformation_normal_observed_scores;
use gam::families::gamlss::SavedRows;
use gam::sample::{CHAINS, PosteriorSampler, SamplingConfig, sample_saved_model};
use gam::test_support::rng::TestRng;
use gam::test_support::synthetic::SplitMixNormalRng;
use gam::transformation_normal::TransformationNormalPosterior;
use gam_math::probability::{normal_cdf, standard_normal_quantile};
use ndarray::Array1;

/// The scores of the training rows that the fit itself found.
fn fitted_scores(model: &FittedModel) -> Array1<f64> {
    model.fit_result.as_ref().expect("a saved fit").block_states[0].eta.clone()
}

/// The scores of the rows of `data` as the saved model finds them.
pub(super) fn scores(model: &FittedModel, data: &EncodedDataset) -> Array1<f64> {
    let (rows, columns) = (data.values.view(), data.column_map());
    let (y, zeros) = (rows.column(columns["y"]).to_owned(), Array1::zeros(rows.nrows()));
    let headers = model.training_headers.as_ref();
    build_transformation_normal_observed_scores(model, rows, &columns, headers, &y, &zeros)
        .expect("the scores")
}

/// Standard normal `z` and a model of `y = unit exp(z)`, whose transformation is `ln(y / unit)`.
pub(super) fn lognormal(unit: f64) -> (Vec<f64>, EncodedDataset, FittedModel) {
    let mut rng = SplitMixNormalRng::new(0x2600_C7D);
    let z: Vec<f64> = (0..256).map(|_| rng.standard_normal()).collect();
    let y: Vec<f64> = z.iter().map(|z| unit * z.exp()).collect();
    let data = dataset(&[("y", &y)]);
    let model = saved("y ~ 1", &data, &config("transformation-normal"));
    (z, data, model)
}

/// A density divided by the mass between the fitted ends of the response had no mode, and
/// the fit was refused. In this sample the fitted scores are nearer to `z` than the normal
/// quantiles of the ranks, which use the same data without any smoothness. That is not so in
/// most samples: over 20 others the squared errors add up to 101, those of the ranks to 63.
#[test]
fn ctn_recovers_the_true_lognormal_transform_2600() {
    let (z, _, model) = lognormal(1.0);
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

/// The transformation rises where `β` lies in a cone with its tip at zero, so no flow along `β`
/// leaves the cone. With `p` coefficients and `g` the slope of the log posterior the mean of
/// `β·g + p` is then zero, and so is that of the slope in the free location. The sampler once
/// drew from a normal law around the published mean, cut at the cone a second time, and called
/// the draws converged without looking (#3724).
#[test]
fn transformation_normal_draws_come_from_the_likelihood_of_the_fit_3724() {
    let (_, data, model) = lognormal(1.0);
    let settings = SamplingConfig { n_samples: 1000, seed: 3724 };
    let headers = model.training_headers.as_ref();
    let draws =
        sample_saved_model(&model, data.values.view(), &data.column_map(), headers, &settings)
            .expect("posterior draws");
    assert!(matches!(draws.sampler, PosteriorSampler::ReflectiveHmc { .. }), "{:?}", draws.sampler);
    assert_eq!(draws.samples.nrows(), 1000 * CHAINS);
    assert!(draws.converged, "rhat {}, ess {}", draws.rhat, draws.ess);
    let (rows, columns) = (data.values.nrows(), data.column_map());
    let posterior = TransformationNormalPosterior::of_saved(
        &model,
        SavedRows {
            data: data.values.view(),
            col_map: &columns,
            training_headers: headers,
            response: data.values.column(columns["y"]).to_owned(),
            prior_weights: Array1::ones(rows),
            offset: Array1::zeros(rows),
            offset_noise: Array1::zeros(rows),
        },
    )
    .expect("the density");
    let p = draws.samples.ncols();
    let mut slope = Array1::zeros(p);
    let (outward, location): (Vec<f64>, Vec<f64>) = draws
        .samples
        .rows()
        .into_iter()
        .map(|beta| {
            posterior.log_density(&beta.to_owned(), &mut slope).expect("a density at every draw");
            (beta.dot(&slope) + p as f64, slope[0])
        })
        .unzip();
    for (what, values) in [("flow along the draw", outward), ("slope in the location", location)] {
        let values = Array1::from_vec(values);
        let (mean, error) = (values.mean().expect("draws"), values.std(1.0) / draws.ess.sqrt());
        assert!(mean.abs() <= 5.0 * error, "mean {what}: {mean}, error {error}");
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
    let model = saved("y ~ s(x, k=5)", &data, &config("transformation-normal"));
    let scores = scores(&model, &data);
    for (row, (score, fitted)) in scores.iter().zip(&fitted_scores(&model)).enumerate() {
        assert!((score - fitted).abs() < 1e-9, "row {row}: {score}, but the fit has {fitted}");
    }
    // A marginal-slope fit takes these scores only if they are standard normal so far.
    let (n, mean, sd) = (scores.len() as f64, scores.mean().expect("scores"), scores.std(1.0));
    assert!(mean.abs() < 4.0 / n.sqrt(), "the scores have the mean {mean}");
    assert!((sd - 1.0).abs() < 4.0 / (2.0 * n).sqrt(), "the scores have the spread {sd}");
}
