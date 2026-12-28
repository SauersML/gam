//! Gaussian fits whose standard deviation has a formula of its own.

use crate::common::{config, dataset, numbers, table};
use gam::data::EncodedDataset;
use gam::estimate::BlockRole;
use gam::gamlss::GaussianLocationScaleFitResult;
use gam::inference::formula_dsl::default_linkwiggle_formulaspec;
use gam::inference::model::FittedModel;
use gam::inference::model_payload_builders::payload_for_gaussian_location_scale;
use gam::matrix::LinearOperator;
use gam::smooth::build_term_collection_design;
use gam::test_support::reference::{pearson, rmse};
use gam::test_support::rng::TestRng;
use gam::{FitConfig, FitRequest, FitResult, fit_from_formula, fit_model, materialize};
use gam_inference::predict::gaussian_location_scale::GaussianLocationScalePredictor;
use gam_inference::predict::{PredictInput, PredictOptions, Predictor, predict_table};
use ndarray::{Array1, Array2, ArrayView2};
use std::f64::consts::{PI, TAU};

fn settings(noise: &str) -> FitConfig {
    FitConfig { noise_formula: Some(noise.to_string()), ..config("gaussian") }
}

#[track_caller]
fn fit(formula: &str, noise: &str, data: &EncodedDataset) -> GaussianLocationScaleFitResult {
    match fit_from_formula(formula, data, &settings(noise)) {
        Ok(FitResult::GaussianLocationScale(fit)) => fit,
        Ok(_) => panic!("`{formula}` with `{noise}`: another kind of fit"),
        Err(error) => panic!("`{formula}` with `{noise}`: {error}"),
    }
}

/// The mean and the logarithm of the standard deviation at these rows.
fn curves(fit: &GaussianLocationScaleFitResult, rows: ArrayView2<f64>) -> [Vec<f64>; 2] {
    let at = |terms, role| {
        let design = build_term_collection_design(rows, terms).expect("a design");
        let block = fit.fit.fit.block_by_role(role).expect("a block");
        design.design.apply(&block.beta) + &design.affine_offset
    };
    let mean = at(&fit.fit.meanspec_resolved, BlockRole::Location);
    let eta = at(&fit.fit.noisespec_resolved, BlockRole::Scale);
    let floor = fit.response_scale * fit.sigma_floor;
    [mean.to_vec(), eta.mapv(|eta| (floor + eta.exp()).ln()).to_vec()]
}

fn wave(x: f64) -> f64 {
    (TAU * x).sin()
}

/// 200 rows with the mean `wave(x)` and the standard deviation `|0.1 + 0.2 wave(x)|`.
fn waves() -> [Vec<f64>; 2] {
    let mut state = 42_u64;
    let mut unit = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1_u64 << 53) as f64
    };
    let mut x: Vec<f64> = (0..200).map(|_| unit()).collect();
    x.sort_by(f64::total_cmp);
    let mut y = Vec::new();
    for pair in x.chunks_exact(2) {
        let radius = (-2.0 * unit().ln()).sqrt();
        let (sin, cos) = (TAU * unit()).sin_cos();
        for (&x, z) in pair.iter().zip([radius * cos, radius * sin]) {
            y.push(wave(x) + (0.1 + 0.2 * wave(x)) * z);
        }
    }
    [x, y]
}

/// The smoothing parameter of the mean ended at an upper limit that was below its optimum, and
/// the curve was too rough: 19 degrees of freedom of 50, and an error of 0.0276 (#2356). In
/// another version it was too smooth, with an error of 0.091. The best parameter gives 0.018.
#[test]
fn gaussian_location_scale_recovers_sinusoidal_mean_and_scale() {
    let [x, y] = waves();
    let data = dataset(&[("x", &x), ("y", &y)]);
    let probes = Array2::from_shape_fn((100, 2), |(i, column)| match column {
        0 => (i as f64 + 0.5) / 100.0,
        _ => 0.0,
    });
    let truth: Vec<f64> = probes.column(0).iter().map(|&x| wave(x)).collect();
    let log_sigma: Vec<f64> = x.iter().map(|&x| (0.1 + 0.2 * wave(x)).abs().ln()).collect();
    for mean in ["s(x, bs=tps)", "s(x, bs=tps, k=50)"] {
        let fit = fit(&format!("y ~ {mean}"), "s(x, bs=tps)", &data);
        let error = rmse(&curves(&fit, probes.view())[0], &truth);
        assert!(error < 0.024, "{mean}: the error of the mean is {error}");
        let location = fit.fit.fit.block_by_role(BlockRole::Location).expect("a block");
        assert!(location.edf < 17.0, "{mean}: {} degrees of freedom", location.edf);
        let likeness = pearson(&curves(&fit, data.values.view())[1], &log_sigma);
        assert!(likeness > 0.8, "{mean}: the correlation of the log scales is {likeness}");
    }
}

/// The scale is constant here. Away from the optimum the Hessian of a smooth for it is
/// indefinite, and the search ended there, with an error of the mean of 1.5 (#365).
#[test]
fn smooth_noise_formula_recovers_mean_on_homoscedastic_data_365() {
    let mut rng = TestRng::new(365);
    let x: Vec<f64> = (0..2000).map(|_| 6.0 * rng.unit() - 3.0).collect();
    let mean: Vec<f64> = x.iter().map(|x| 1.0 + 0.7 * x + x.sin()).collect();
    let y: Vec<f64> = mean.iter().map(|m| m + (-0.5_f64).exp() * rng.normal()).collect();
    let data = dataset(&[("x", &x), ("y", &y)]);
    let [found, log_sigma] = curves(&fit("y ~ s(x)", "s(x)", &data), data.values.view());
    let errors = [rmse(&found, &mean), rmse(&log_sigma, &[-0.5; 2000])];
    assert!(errors.iter().all(|error| *error < 0.15), "{errors:?}");
}

/// A model is fitted to `y / s`, and its coefficients are then moved to the units of `y`: the
/// intercept of the log scale takes `ln s`. The predictor multiplied by `s` once more (#1874,
/// #1928).
#[test]
fn gaussian_location_scale_predict_sigma_matches_fit_reconstruction() {
    let [x, y] = waves();
    let data = dataset(&[("x", &x), ("y", &y)]);
    let fit = fit("y ~ s(x, bs=tps)", "s(x, bs=tps)", &data);
    assert!((fit.response_scale - 1.0).abs() > 1e-3, "a scale of 1 hides the error");
    let design =
        |terms| build_term_collection_design(data.values.view(), terms).expect("a design").design;
    let beta = |role| fit.fit.fit.block_by_role(role).expect("a block").beta.clone();
    let input = PredictInput {
        design: design(&fit.fit.meanspec_resolved),
        offset: Array1::zeros(200),
        design_noise: Some(design(&fit.fit.noisespec_resolved)),
        offset_noise: Some(Array1::zeros(200)),
        auxiliary_scalar: None,
        auxiliary_matrix: None,
    };
    let predictor = GaussianLocationScalePredictor {
        beta_mu: beta(BlockRole::Location),
        beta_noise: beta(BlockRole::Scale),
        sigma_floor: fit.sigma_floor,
        response_scale: fit.response_scale,
        link_wiggle: None,
    };
    let scale = predictor.fitted_scale().expect("a scale");
    let sigma = scale.standard_deviation(&input).expect("a prediction");
    let [_, expected] = curves(&fit, data.values.view());
    for (sigma, expected) in sigma.iter().zip(expected) {
        assert!((sigma.ln() - expected).abs() < 1e-10, "{sigma} for {}", expected.exp());
    }
}

/// Only a request can ask for a warp of the mean. The loaded model and the fit each had their own
/// way to the mean and to the floor of the scale, and the two did not agree (#3001).
#[test]
fn a_saved_model_with_a_warped_mean_predicts_the_mean_and_the_scale_of_its_fit_3001() {
    let mut rng = TestRng::new(3001);
    let [x, u, v] = [(); 3].map(|()| (0..120).map(|_| 2.0 * rng.unit() - 1.0).collect::<Vec<_>>());
    let half: Vec<f64> = (0..120).map(|row| f64::from(row % 2)).collect();
    let y: Vec<f64> = (0..120)
        .map(|i| 2.0 + 0.7 * x[i] + 0.3 * half[i] + 0.4 * u[i] * v[i] + 0.2 * rng.normal())
        .collect();
    let data = dataset(&[("x", &x), ("half", &half), ("u", &u), ("v", &v), ("y", &y)]);
    let terms = "s(x, bs=duchon, centers=4) + half + s(u, v, bs=duchon, centers=4)";
    let (formula, settings) = (format!("y ~ {terms}"), settings(terms));
    let request = materialize(&formula, &data, &settings).expect("a request").request;
    let FitRequest::GaussianLocationScale(mut request) = request else {
        panic!("another kind of fit");
    };
    request.wiggle = Some(default_linkwiggle_formulaspec());
    let fit = match fit_model(FitRequest::GaussianLocationScale(request)).expect("a fit") {
        FitResult::GaussianLocationScale(fit) => fit,
        _ => panic!("another kind of fit"),
    };
    let states = &fit.fit.fit.block_states;
    let mean = &states[0].eta + &states[2].eta;
    let floor = fit.response_scale * fit.sigma_floor;
    let sigma = states[1].eta.mapv(|eta| floor + eta.exp());
    assert!(states[2].eta.iter().any(|warp| warp.abs() > 1e-6), "the mean is not warped");

    let formula = format!("{formula} + linkwiggle()");
    let payload = payload_for_gaussian_location_scale(formula, &data, &settings, fit);
    let model = FittedModel::from_payload(payload.expect("a saved model"));
    let file = serde_json::to_vec(&model).expect("a file");
    let model: FittedModel = serde_json::from_slice(&file).expect("the loaded model");
    let found = predict_table(&model, &data, &PredictOptions::default()).expect("a prediction");
    for (name, expected) in [("mean_plugin", mean), ("noise_scale", sigma)] {
        for (row, (found, expected)) in
            found.column(name).expect("a column").iter().zip(&expected).enumerate()
        {
            let off = (found - expected).abs();
            assert!(off <= 1e-12 * expected.abs(), "{name}, row {row}: {found}, not {expected}");
        }
    }
}

/// The scale had a floor at 1 % of the spread of the response, and less noise than that sent
/// its logarithm to minus infinity. The floor now comes from the step between the values.
#[test]
fn gaussian_location_scale_recovers_noise_far_below_one_percent_of_the_spread() {
    let mut rng = TestRng::new(7);
    // The response has a spread of 2.9.
    for sd in [0.02, 2e-3, 2e-4] {
        let x: Vec<f64> = (0..600).map(|_| rng.unit()).collect();
        let noise: Vec<f64> = (0..600).map(|_| sd * rng.normal()).collect();
        let y: Vec<f64> = x.iter().zip(&noise).map(|(x, e)| 1.0 + 10.0 * x + e).collect();
        let fit = fit("y ~ x", "1", &dataset(&[("x", &x), ("y", &y)]));
        let [_, log_sigma] = curves(&fit, Array2::zeros((1, 2)).view());
        // Two coefficients of the mean take 2 of the 600 parts of the noise.
        let ratio = log_sigma[0].exp() / rmse(&noise, &[0.0; 600]);
        assert!((ratio - 1.0).abs() < 0.02, "{sd}: the scale is {ratio} times the noise");
        let floor = fit.response_scale * fit.sigma_floor;
        assert!(floor < 0.1 * sd, "{sd}: the floor is {floor}");
    }
}

/// Some columns of a smooth for each group are the same in both blocks and are removed. The
/// Hessian was built with the columns from before that (#1504).
#[test]
fn gaulss_by_group_smooth_in_both_blocks_fits_without_hessian_shape_mismatch() {
    let mut rng = TestRng::new(1504);
    let [mut x, mut y, mut mean, mut log_sigma] = [(); 4].map(|()| Vec::new());
    for i in 0..160 {
        let at = rng.unit();
        let (center, sd) = if i < 80 {
            (wave(at), 0.1 + 0.1 * (PI * at).sin())
        } else {
            (0.3 * (3.0 * PI * at).sin() - 0.2 / PI, 0.12 + 0.08 * at)
        };
        x.push(at);
        y.push(center + sd * rng.normal());
        mean.push(center);
        log_sigma.push(sd.ln());
    }
    let group = (0..160).map(|i| if i < 80 { "A" } else { "B" }.to_string()).collect();
    let data = table(&[("y", numbers(&y)), ("x", numbers(&x)), ("group", group)]);
    let smooths = "s(x, bs=tps, by=group)";
    let fit = fit(&format!("y ~ {smooths}"), smooths, &data);
    let [found, scale] = curves(&fit, data.values.view());
    // Eight curves of 80 rows are known to a third of the noise of 0.16.
    let errors = [rmse(&found, &mean), rmse(&scale, &log_sigma)];
    assert!(errors[0] < 0.1 && errors[1] < 0.5, "{errors:?}");
}

/// The basis of the scale is smaller than that of the mean unless the formula gives its size:
/// squared residuals say less about a curve than the response does (#501).
#[test]
fn scale_smooth_basis_is_parsimonious_relative_to_mean() {
    let x: Vec<f64> = (0..2000).map(|i| f64::from(i) / 1999.0).collect();
    let data = dataset(&[("x", &x), ("y", &x)]);
    let columns = |options: &str| {
        let smooth = format!("s(x, bs=tps{options})");
        let model = materialize(&format!("y ~ {smooth}"), &data, &settings(&smooth));
        let FitRequest::GaussianLocationScale(request) = model.expect("a model").request else {
            panic!("another kind of model");
        };
        [&request.spec.meanspec, &request.spec.noisespec].map(|terms| {
            build_term_collection_design(request.data, terms).expect("a design").design.ncols()
        })
    };
    let [mean, scale] = columns("");
    assert!(scale < mean, "{scale} columns for the scale and {mean} for the mean");
    assert_eq!(columns(", k=15"), [scale; 2]);
    let [mean, scale] = columns(", k=25");
    assert_eq!(mean, scale);
}

/// Smooths of the log scale get `double_penalty=false` unless the formula says otherwise. A
/// Duchon spline has no such option and refused the fit (#1561).
#[test]
fn duchon_scale_smooth_does_not_abort_on_1561_double_penalty_injection() {
    let [x, y] = waves();
    let data = dataset(&[("x", &x), ("y", &y)]);
    let beta = fit("y ~ s(x)", "duchon(x)", &data).fit.fit.beta;
    assert!(beta.iter().all(|b| b.is_finite()), "{beta}");
    let stated = fit_from_formula("y ~ s(x)", &data, &settings("duchon(x, double_penalty=true)"));
    let error = stated.err().expect("an unknown option").to_string();
    assert!(error.contains("double_penalty"), "{error}");
}

/// The criterion has more than one optimum. In a poor one the mean ran through some of the rows
/// and the scale fell to its floor there, and the search, which started from strengths of 1, ended
/// in it (#4665). All of this scale but its constant is penalized, so a constant scale is a limit
/// of the model, and the best fit of the model is at least as likely.
#[test]
fn a_smooth_scale_is_as_likely_as_a_constant_one_where_the_noise_is_constant_4665() {
    let rows = 23;
    for seed in 0..12 {
        let mut rng = TestRng::new(seed);
        let x: Vec<f64> = (0..rows).map(|_| 6.0 * rng.unit() - 4.0).collect();
        let y: Vec<f64> = x.iter().map(|x| 0.08 * x + 0.7 * rng.normal()).collect();
        let data = dataset(&[("x", &x), ("y", &y)]);
        let mean = "y ~ s(x, k=20, knot_placement=uniform, double_penalty=false)";
        let [constant, smooth] = ["1", "s(x)"]
            .map(|noise| fit(mean, noise, &data).fit.fit.reml_score().expect("a criterion"));
        // Two certified searches of one optimum agree within `1/(2n)`.
        assert!(
            smooth <= constant + 0.5 / f64::from(rows),
            "seed {seed}: {smooth} with a smooth scale, {constant} with a constant one"
        );
    }
}

/// A search that starts with a curve switched off can stay there: with fast waves it then ends in
/// a flat mean or in a constant scale (#4665).
#[test]
fn fast_waves_of_the_mean_and_of_the_scale_are_found() {
    let fast = |x: &f64| (6.0 * TAU * x).sin();
    for seed in 0..5 {
        let mut rng = TestRng::new(seed);
        let x: Vec<f64> = (0..200).map(|_| rng.unit()).collect();
        let waves: Vec<f64> = x.iter().map(fast).collect();

        let y: Vec<f64> = waves.iter().map(|mean| mean + 0.3 * rng.normal()).collect();
        let data = dataset(&[("x", &x[..100]), ("y", &y[..100])]);
        let [mean, _] = curves(&fit("y ~ s(x, k=40)", "s(x)", &data), data.values.view());
        let likeness = pearson(&mean, &waves[..100]);
        assert!(likeness > 0.9, "seed {seed}: the correlation of the means is {likeness}");

        let sigma = waves.iter().map(|wave| (1.2 * wave - 1.0).exp());
        let y: Vec<f64> =
            x.iter().zip(sigma).map(|(&x, sigma)| wave(x) + sigma * rng.normal()).collect();
        let data = dataset(&[("x", &x), ("y", &y)]);
        let [_, log_sigma] = curves(&fit("y ~ s(x)", "s(x, k=30)", &data), data.values.view());
        let likeness = pearson(&log_sigma, &waves);
        assert!(likeness > 0.8, "seed {seed}: the correlation of the log scales is {likeness}");
    }
}

/// Beside a constant scale this wave is lost in the noise of the other rows. A search that starts
/// only from there ends in a flat mean, with the wave as noise (#4665).
#[test]
fn a_wave_in_quiet_rows_is_found_beside_loud_ones() {
    for seed in 0..8 {
        let mut rng = TestRng::new(seed);
        let mut x: Vec<f64> = (0..100).map(|_| rng.unit()).collect();
        x.sort_by(f64::total_cmp);
        let quiet = x.partition_point(|&x| x < 0.35);
        let truth: Vec<f64> = x[..quiet].iter().map(|x| 0.3 * (6.0 * TAU * x).sin()).collect();
        let mut y: Vec<f64> = truth.iter().map(|mean| mean + 0.03 * rng.normal()).collect();
        y.extend((quiet..100).map(|_| rng.normal()));
        let data = dataset(&[("x", &x), ("y", &y)]);
        let [mean, _] = curves(&fit("y ~ s(x, k=30)", "s(x)", &data), data.values.view());
        let likeness = pearson(&mean[..quiet], &truth);
        assert!(likeness > 0.9, "seed {seed}: the correlation of the means is {likeness}");
    }
}
