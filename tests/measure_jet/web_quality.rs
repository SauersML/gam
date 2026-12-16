//! A measure-jet smooth learns the shape of the data. Here three strands that meet in one
//! point lie in a plane, the plane lies in eight dimensions, and the covariates are measured
//! with noise.

use crate::common::{config, dataset, fit_standard, grid};
use gam::StandardFitResult;
use gam::basis::{
    CenterStrategy, MeasureJetBasisSpec, MeasureJetIdentifiability, measure_jet_affine_head_lift,
    measure_jet_ambient_gradient, measure_jet_function_weights, measure_jet_support_curve,
};
use gam::data::EncodedDataset;
use gam::families::survival::predict::fit_result_from_saved_model_for_prediction;
use gam::inference::model::{FittedModel, FittedModelPayload};
use gam::inference::model_payload_builders::{StandardPayloadInputs, assemble_standard_payload};
use gam::predict::input::build_predict_input_for_model;
use gam::predict::interval_policy::{PredictionRequest, resolve_prediction_request};
use gam::predict::{FittedModelPredictExt, InferenceCovarianceMode};
use gam::smooth::{SmoothBasisSpec, build_term_collection_design};
use gam::test_support::reference::rmse;
use gam::test_support::rng::{Distributions, TestRng};
use ndarray::{Array1, Array2, Axis, array, s};

const FORMULA: &str = "y ~ mjs(x0, x1, x2, x3, x4, x5, x6, x7, centers=24)";
const THREE_SCALES: &str = "y ~ mjs(x0, x1, x2, x3, x4, x5, x6, x7, centers=24, scales=3)";
/// The size of the noise of the response and of each covariate.
const NOISE: f64 = 0.1;
const MISPLACED: f64 = 0.02;

/// Two orthonormal directions, along none of the axes.
fn plane() -> [Array1<f64>; 2] {
    let unit = |v: Array1<f64>| &v / v.dot(&v).sqrt();
    let first = unit(array![0.42, -0.31, 0.18, 0.55, -0.27, 0.36, 0.22, -0.41]);
    let second = array![0.12, 0.47, -0.39, 0.08, 0.51, 0.24, -0.33, 0.17];
    let along = first.dot(&second);
    let second = unit(second - &first * along);
    [first, second]
}

/// The first strand leads to the junction and the others leave it. The truth is continuous,
/// rises along the first two and falls along the third.
fn web(strand: usize, at: f64) -> ([f64; 2], f64) {
    match strand {
        0 => ([at - 1.0, 0.0], 1.5 * at),
        1 => ([0.8 * at, 0.6 * at], 1.5 + 1.5 * at),
        _ => ([0.8 * at, -0.6 * at], 1.5 - 0.8 * at),
    }
}

/// Random places on the web, but none in the middle third of the second strand.
fn places(per_strand: usize, seed: u64) -> Vec<(usize, f64)> {
    let mut rng = TestRng::new(seed);
    let all = (0..3 * per_strand).map(|i| (i % 3, rng.unit()));
    all.filter(|&(strand, at)| strand != 1 || !(1.0 / 3.0..2.0 / 3.0).contains(&at)).collect()
}

/// The covariates at these places, and a column of zeros for the response.
fn rows(places: &[(usize, f64)], misplaced: f64, seed: u64) -> Array2<f64> {
    let [first, second] = plane();
    let mut rng = TestRng::new(seed);
    let mut rows = Array2::zeros((places.len(), 9));
    for (mut row, &(strand, at)) in rows.rows_mut().into_iter().zip(places) {
        let ([a, b], _) = web(strand, at);
        for j in 0..8 {
            row[j] = a * first[j] + b * second[j] + misplaced * rng.normal();
        }
    }
    rows
}

fn truth(places: &[(usize, f64)]) -> Vec<f64> {
    places.iter().map(|&(strand, at)| web(strand, at).1).collect()
}

fn training(mut response: impl FnMut(&mut TestRng, f64) -> f64) -> EncodedDataset {
    let places = places(400, 41);
    let mut rng = TestRng::new(42);
    let y: Vec<f64> = truth(&places).iter().map(|&mean| response(&mut rng, mean)).collect();
    let rows = rows(&places, MISPLACED, 43);
    let columns: Vec<Vec<f64>> = (0..8).map(|j| rows.column(j).to_vec()).collect();
    let names: Vec<String> = (0..8).map(|j| format!("x{j}")).collect();
    let mut table: Vec<(&str, &[f64])> =
        names.iter().map(String::as_str).zip(columns.iter().map(Vec::as_slice)).collect();
    table.push(("y", &y));
    dataset(&table)
}

fn design(fit: &StandardFitResult, rows: &Array2<f64>) -> Array2<f64> {
    let built = build_term_collection_design(rows.view(), &fit.resolvedspec);
    built.expect("the design at new rows").design.to_dense()
}

fn term(fit: &StandardFitResult) -> (&MeasureJetBasisSpec, &Array2<f64>, f64) {
    let SmoothBasisSpec::MeasureJet { spec, input_scale, .. } =
        &fit.resolvedspec.smooth_terms[0].basis
    else {
        panic!("not a measure-jet term");
    };
    let CenterStrategy::UserProvided(centers) = &spec.center_strategy else {
        panic!("the centers are not frozen");
    };
    (spec, centers, input_scale.map_or(1.0, |scale| scale.get()))
}

/// The missing third of the second strand gets the slope of its two ends, and not the mean
/// of the data.
#[test]
fn a_measure_jet_smooth_follows_the_web_and_bridges_a_gap() {
    let data = training(|rng, mean| mean + NOISE * rng.normal());
    let fit = fit_standard(THREE_SCALES, &data, &config("gaussian"));
    let fresh = places(140, 44);
    let fitted = design(&fit, &rows(&fresh, MISPLACED, 45)).dot(&fit.fit.beta);
    let error = rmse(&fitted.to_vec(), &truth(&fresh));
    assert!(error <= 2.5 * NOISE, "the error is {error}");

    let gap: Vec<(usize, f64)> = grid(120).iter().map(|u| (1, (1.0 + u) / 3.0)).collect();
    let bridge = design(&fit, &rows(&gap, MISPLACED, 46)).dot(&fit.fit.beta);
    let middle = bridge.sum() / 120.0;
    let slope = gap.iter().zip(&bridge).map(|((_, at), v)| (at - 0.5) * (v - middle)).sum::<f64>()
        / gap.iter().map(|(_, at)| (at - 0.5).powi(2)).sum::<f64>();
    assert!((slope - 1.5).abs() <= 0.9, "the slope across the gap is {slope}, not 1.5");
    let mean = data.values.column(8).sum() / data.values.nrows() as f64;
    let away = |values: &[f64]| values.iter().map(|v| (v - mean).abs()).sum::<f64>();
    let [fitted, expected] = [away(&bridge.to_vec()), away(&truth(&gap))];
    assert!(fitted >= 0.5 * expected, "the bridge sags to the mean: {bridge}");

    // The mass of the data near a point tells the web from a place far away.
    let (spec, centers, scale) = term(&fit);
    let frozen = spec.frozen_quadrature.as_ref().expect("the frozen masses");
    let mut points = rows(&[(0, 0.5), (0, 0.5)], 0.0, 0).slice(s![.., ..8]).to_owned();
    points.row_mut(1).fill(5.0);
    points /= scale;
    let masses = frozen.masses.view();
    let support =
        measure_jet_support_curve(points.view(), centers.view(), masses, &frozen.eps_band)
            .expect("the support of two points");
    assert!(support[[0, 0]] > 10.0 * support[[1, 0]], "{support}");
}

/// A flat fit has an error of almost 0.4.
#[test]
fn a_measure_jet_smooth_of_counts_follows_the_web() {
    let data = training(|rng, mean| rng.poisson((0.5 * mean).exp()) as f64);
    let fit = fit_standard(THREE_SCALES, &data, &config("poisson"));
    let fresh = places(140, 44);
    let fitted = design(&fit, &rows(&fresh, MISPLACED, 45)).dot(&fit.fit.beta);
    let expected: Vec<f64> = truth(&fresh).iter().map(|mean| 0.5 * mean).collect();
    let error = rmse(&fitted.to_vec(), &expected);
    assert!(error <= 0.2, "the error of the log rate is {error}");
}

/// What `gam fit` saves.
fn payload(data: &EncodedDataset, fit: StandardFitResult) -> FittedModelPayload {
    assemble_standard_payload(StandardPayloadInputs {
        formula: FORMULA.to_string(),
        dataset: data,
        fit_config: &config("gaussian"),
        result: fit,
    })
    .expect("a saved model")
}

/// The variance that a prediction gets on top of that of the coefficients: for a lack of data
/// nearby and for the noise of the covariates.
fn extra(model: &FittedModel, data: &EncodedDataset, rows: &Array2<f64>) -> Array1<f64> {
    let extra = model.measure_jet_extrapolation_variance(rows.view(), &data.column_map());
    extra.expect("the variance").expect("a measure-jet term")
}

/// The same without the noise of the covariates.
fn extra_of_place(payload: &FittedModelPayload, data: &EncodedDataset, rows: &Array2<f64>)
-> Array1<f64> {
    let mut payload = payload.clone();
    let spec = payload.resolved_termspec.as_mut().expect("the terms");
    let SmoothBasisSpec::MeasureJet { spec, .. } = &mut spec.smooth_terms[0].basis else {
        panic!("not a measure-jet term");
    };
    spec.frozen_quadrature.as_mut().expect("the frozen masses").sigma_coord = None;
    extra(&FittedModel::from_payload(payload), data, rows)
}

/// The fit is the mean of the response given the measured covariates. That differs from the
/// truth at a known place by the noise of the covariates times the slope, here 0.03, so the
/// band needs that part too (#2225): without it it covered 36 % of the truth.
#[test]
fn a_measure_jet_band_counts_the_noise_of_the_covariates_and_the_lack_of_data() {
    let data = training(|rng, mean| mean + NOISE * rng.normal());
    let fit = fit_standard(FORMULA, &data, &config("gaussian"));

    let fresh = places(140, 47);
    let known = rows(&fresh, 0.0, 0);
    let basis = design(&fit, &known);
    let covariance = fit.fit.beta_covariance_corrected().expect("the corrected covariance");
    let variance = (basis.dot(covariance) * &basis).sum_axis(Axis(1));
    let error = basis.dot(&fit.fit.beta) - Array1::from(truth(&fresh));
    let near = rows(&places(12, 48), MISPLACED, 49);
    let slopes = slopes(&fit, &near);
    let misplaced = term(&fit).0.frozen_quadrature.as_ref().and_then(|frozen| frozen.sigma_coord);
    let misplaced = misplaced.expect("an estimate of the noise of the covariates");
    let payload = payload(&data, fit);
    let model = FittedModel::from_payload(payload.clone());

    let variance = variance + extra(&model, &data, &known);
    let covered = error.iter().zip(&variance).filter(|(e, v)| e.abs() <= 1.96 * v.sqrt()).count();
    let share = covered as f64 / fresh.len() as f64;
    assert!(share >= 0.85, "the band covers {share} of the truth");

    // The part for the covariates is their variance times the square of the slope of the fit.
    let total = extra(&model, &data, &near);
    let input = &total - &extra_of_place(&payload, &data, &near);
    for i in 0..near.nrows() {
        let expected = misplaced.powi(2) * slopes.row(i).dot(&slopes.row(i));
        assert!(expected > 0.0 && (input[i] - expected).abs() <= 1e-12 * (1.0 + total[i]));
    }

    // Prediction adds all of this to its own variance, and more far away from the web.
    let mut two = rows(&[(0, 0.5), (0, 0.5)], 0.0, 0);
    two.slice_mut(s![1, ..8]).fill(5.0);
    let place = extra_of_place(&payload, &data, &two);
    assert!(place[1] > place[0], "{place}");
    let more = extra(&model, &data, &two);
    let plain = standard_errors(&model, &data, &two, None);
    let wide = standard_errors(&model, &data, &two, Some(more.clone()));
    for i in 0..2 {
        let expected = plain[i].powi(2) + more[i];
        assert!((wide[i].powi(2) - expected).abs() <= 1e-9 * expected, "{plain} {wide} {more}");
    }
    assert!(wide[1] > wide[0], "{wide}");
}

/// Through the request that the command line and Python use.
fn standard_errors(
    model: &FittedModel,
    data: &EncodedDataset,
    rows: &Array2<f64>,
    extrapolation_variance: Option<Array1<f64>>,
) -> Array1<f64> {
    let zeros = Array1::zeros(rows.nrows());
    let headers = model.training_headers.as_ref();
    let columns = data.column_map();
    let input =
        build_predict_input_for_model(model, rows.view(), &columns, headers, &zeros, &zeros, false)
            .expect("the input");
    let fit = fit_result_from_saved_model_for_prediction(model).expect("the saved fit");
    let request = PredictionRequest {
        interval: Some(0.95),
        covariance_mode: InferenceCovarianceMode::SmoothingCorrected,
        observation_interval: false,
        observation_prior_weights: None,
        extrapolation_variance,
    };
    let predictor = model.predictor().expect("a predictor");
    let by_mean = model.prediction_uses_posterior_mean();
    resolve_prediction_request(&*predictor, &input, &fit, by_mean, &request)
        .expect("a prediction")
        .posterior_mean_standard_error
        .expect("standard errors")
}

/// The slopes of the fit by the scaled covariates, from its coefficients and checked against
/// differences of the fit.
fn slopes(fit: &StandardFitResult, rows: &Array2<f64>) -> Array2<f64> {
    let (spec, centers, scale) = term(fit);
    let smooth = &fit.resolvedspec.smooth_terms[0];
    let first = fit.fit.beta.len() - fit.design.smooth.total_smooth_cols();
    let mut coefficients = fit.fit.beta.slice(s![first..]).to_owned();
    if let Some(chart) = &smooth.frozen_parametric_residualization {
        coefficients = chart.coefficient_transform.dot(&coefficients);
    }
    if let Some(rotation) = &smooth.joint_null_rotation {
        coefficients = rotation.rotation.dot(&coefficients);
    }
    let MeasureJetIdentifiability::FrozenTransform { transform } = &spec.identifiability else {
        panic!("the transform is not frozen");
    };
    let masses = spec.frozen_quadrature.as_ref().expect("the frozen masses").masses.view();
    let at_centers = transform.dot(&coefficients).insert_axis(Axis(1));
    let weights = measure_jet_function_weights(
        centers.view(),
        masses,
        spec.length_scale,
        at_centers.view(),
    )
    .expect("the weights");
    let (kernels, plane) = weights.column(0).split_at(Axis(0), centers.nrows());
    let lift = (!plane.is_empty()).then(|| measure_jet_affine_head_lift(centers.view(), masses));
    let step = 1e-5;
    let mut slopes = Array2::zeros((rows.nrows(), 8));
    for (mut slope, row) in slopes.rows_mut().into_iter().zip(rows.rows()) {
        let place = row.slice(s![..8]).to_owned() / scale;
        let lift = lift.as_ref().map(|lift| lift.view());
        let (length, centers) = (spec.length_scale, centers.view());
        let exact =
            measure_jet_ambient_gradient(place.view(), centers, kernels, length, lift, plane)
                .expect("the slope");
        let moved = Array2::from_shape_fn((16, 9), |(i, j)| match (i / 2 == j, i % 2) {
            (true, 0) => row[j] + step,
            (true, _) => row[j] - step,
            _ => row[j],
        });
        let values = design(fit, &moved).dot(&fit.fit.beta);
        for j in 0..8 {
            let numeric = scale * (values[2 * j] - values[2 * j + 1]) / (2.0 * step);
            let gap = (exact[j] - numeric).abs();
            assert!(gap <= 1e-4 * (1.0 + numeric.abs()), "{} is not {numeric}", exact[j]);
        }
        slope.assign(&exact);
    }
    slopes
}
