//! A Gaussian location-scale model is fitted to `y / s`, and its coefficients are
//! then moved to the units of `y`: the intercept of `log sigma` takes `ln s`. So
//! `sigma = s floor + exp(eta)`. The predictor multiplied `exp(eta)` by `s` once more
//! (#1874, #1928), which its unit tests with `s = 1` could not see.

use crate::common::{config, dataset, noisy_curve};
use gam::estimate::BlockRole;
use gam::gamlss::GaussianLocationScaleFitResult;
use gam::matrix::LinearOperator;
use gam::smooth::build_term_collection_design;
use gam::{FitConfig, FitResult, fit_from_formula};
use gam_predict::gaussian_location_scale::GaussianLocationScalePredictor;
use gam_predict::{PredictInput, PredictableModel};
use ndarray::Array1;
use std::f64::consts::PI;

#[test]
fn gaussian_location_scale_predict_sigma_matches_fit_reconstruction() {
    let wave = |x: f64| (2.0 * PI * x).sin();
    let [x, noise] = noisy_curve(200, 42, 1.0, |_| 0.0);
    let y: Vec<f64> =
        x.iter().zip(&noise).map(|(&x, z)| wave(x) + (0.3 + 0.2 * wave(x)) * z).collect();
    let data = dataset(&[("x", &x), ("y", &y)]);
    let noise_formula = Some("1 + s(x, bs='tps')".to_string());
    let config = FitConfig { noise_formula, ..config("gaussian") };
    let fit = fit_from_formula("y ~ s(x, bs='tps')", &data, &config).expect("a fit");
    let FitResult::GaussianLocationScale(fit) = fit else {
        panic!("not a Gaussian location-scale fit");
    };
    let GaussianLocationScaleFitResult { fit, response_scale, sigma_floor, .. } = fit;
    assert!((response_scale - 1.0).abs() > 1e-3, "a scale of 1 hides the error");
    let block = |role| fit.fit.block_by_role(role).map(|block| block.beta.clone());
    let beta_mu = block(BlockRole::Location).or_else(|| block(BlockRole::Mean));
    let beta_noise = block(BlockRole::Scale).expect("a scale block");

    let design = |terms| {
        build_term_collection_design(data.values.view(), terms).expect("a design").design
    };
    let log_sigma = design(&fit.noisespec_resolved).apply(&beta_noise);
    let expected = log_sigma.mapv(|eta| response_scale * sigma_floor + eta.exp());
    let input = PredictInput {
        design: design(&fit.meanspec_resolved),
        offset: Array1::zeros(200),
        design_noise: Some(design(&fit.noisespec_resolved)),
        offset_noise: Some(Array1::zeros(200)),
        auxiliary_scalar: None,
        auxiliary_matrix: None,
    };
    let predictor = GaussianLocationScalePredictor {
        beta_mu: beta_mu.expect("a mean block"),
        beta_noise,
        sigma_floor,
        response_scale,
        covariance: None,
        link_wiggle: None,
    };
    let sigma = predictor.predict_noise_scale(&input).expect("a prediction").expect("a sigma");
    for (i, (sigma, expected)) in sigma.iter().zip(&expected).enumerate() {
        assert!(
            (sigma / expected - 1.0).abs() < 1e-10,
            "row {i}: {sigma:.6e} for {expected:.6e}; the scale is {response_scale:.6}"
        );
    }
}
