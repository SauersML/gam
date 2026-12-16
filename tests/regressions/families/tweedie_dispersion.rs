//! A Tweedie fit estimates its dispersion. That was once fixed at 1 (#771), so the standard
//! errors and the intervals for new observations did not depend on the spread of the data.

use crate::common::{config, dataset, fit_standard};
use faer::Side;
use gam::faer_ndarray::FaerCholesky;
use gam::smooth::build_term_collection_design;
use gam::test_support::rng::{Distributions, TestRng};
use gam::types::{InverseLink, LikelihoodSpec, ResponseFamily, StandardLink};
use gam_predict::{
    InferenceCovarianceMode, IntervalReference, PredictUncertaintyOptions,
    predict_gamwith_uncertainty,
};
use ndarray::{Array1, Array2, Axis};

const POWER: f64 = 1.5;
const ROWS: usize = 4000;

/// `Σ wᵢ xᵢ xᵢᵀ` over the rows of `x`.
fn information(x: &Array2<f64>, weights: Array1<f64>) -> Array2<f64> {
    (x * &weights.insert_axis(Axis(1))).t().dot(x)
}

/// `xᵀ A⁻¹ x` for each row of `x`.
fn inverse_form(a: &Array2<f64>, x: &Array2<f64>) -> Array1<f64> {
    let factor = a.cholesky(Side::Lower).expect("a positive definite matrix");
    (&factor.solve_mat(&x.t().to_owned()).t() * x).sum_axis(Axis(1))
}

/// The standard deviation of `φ̂ = mean (y − μ̂)² / μ̂ᵖ`. With `t = (y − μ)² / μᵖ` and
/// `s = (y − μ) μ¹⁻ᵖ` the cumulants of the family give `Var t = p (2p − 1) φ³ μᵖ⁻² + 2φ²`
/// and `Cov(t, s) = p φ²`. The estimated means move with `s`, which takes away
/// `p² φ³ x̄ᵀ H⁻¹ x̄` with `H = mean μ²⁻ᵖ x xᵀ`: two thirds of the variance at φ = 8.
fn spread_of_dispersion(x: &Array2<f64>, means: &Array1<f64>, phi: f64) -> f64 {
    let (p, n) = (POWER, ROWS as f64);
    let own = means.mapv(|m| p * (2.0 * p - 1.0) * phi.powi(3) * m.powf(p - 2.0));
    let center = (x.sum_axis(Axis(0)) / n).insert_axis(Axis(0));
    let information = information(x, means.mapv(|m| m.powf(2.0 - p))) / n;
    let explained = p * p * phi.powi(3) * inverse_form(&information, &center)[0];
    ((own.sum() / n + 2.0 * phi * phi - explained) / n).sqrt()
}

/// The distribution function. For the power 1.5 it is a Poisson number of exponential jumps,
/// so at most `y` when a process of rate 1 has as many points before `y` over the mean jump.
/// All terms are positive.
fn distribution(y: f64, mean: f64, phi: f64) -> f64 {
    let rate = 2.0 * mean.sqrt() / phi;
    let x = y / (0.5 * phi * mean.sqrt());
    assert!(x < 700.0 && rate < 700.0, "the first terms are zero: {x}, {rate}");
    let (mut points, mut jumps) = ((-x).exp(), (-rate).exp());
    let mut at_most = jumps;
    let mut total = points * at_most;
    for m in 1..2000 {
        points *= x / f64::from(m);
        jumps *= rate / f64::from(m);
        at_most += jumps;
        total += points * at_most;
    }
    total
}

#[test]
fn a_tweedie_fit_estimates_its_dispersion_and_uses_it() {
    for phi in [0.3, 8.0] {
        let mut rng = TestRng::new(771);
        let x: Vec<f64> = (0..ROWS).map(|_| 2.0 * rng.unit() - 1.0).collect();
        let means: Array1<f64> = x.iter().map(|x| (1.0 + 0.5 * x).exp()).collect();
        let y: Vec<f64> = means.iter().map(|&mean| rng.tweedie(mean, POWER, phi)).collect();
        // Without a penalty the covariance is φ̂ over the information.
        let formula = "y ~ linear(x, double_penalty=false)";
        let data = dataset(&[("x", &x), ("y", &y)]);
        let fit = fit_standard(formula, &data, &config("tweedie(p=1.5)"));
        let basis = |x: &[f64]| {
            let rows = Array2::from_shape_fn((x.len(), 2), |(i, j)| [x[i], 0.0][j]);
            let built = build_term_collection_design(rows.view(), &fit.resolvedspec);
            built.expect("the design").design.to_dense()
        };
        let train = basis(&x);

        let estimate = fit.fit.inference.as_ref().expect("the inference").dispersion.phi();
        let allowed = 4.0 * spread_of_dispersion(&train, &means, phi) + 2.0 / ROWS as f64 * phi;
        assert!((estimate - phi).abs() <= allowed, "{estimate} is not {phi} ± {allowed}");
        let used = fit.fit.likelihood_scale.fixed_phi().expect("the dispersion of the bands");
        assert!((used - estimate).abs() <= 4.0 * f64::EPSILON * estimate, "{used}, {estimate}");

        let at = basis(&[-0.9, -0.5, -0.1, 0.0, 0.3, 0.7, 1.0]);
        let prediction = predict_gamwith_uncertainty(
            at.clone(),
            fit.fit.beta.view(),
            Array1::zeros(at.nrows()).view(),
            LikelihoodSpec::new(
                ResponseFamily::Tweedie { p: POWER },
                InverseLink::Standard(StandardLink::Log),
            ),
            &fit.fit,
            &PredictUncertaintyOptions {
                confidence_level: 0.95,
                covariance_mode: InferenceCovarianceMode::Conditional,
                includeobservation_interval: true,
                ..PredictUncertaintyOptions::default()
            },
        )
        .expect("a prediction");

        // Expected and observed information both make sense, and differ a little.
        let fitted = train.dot(&fit.fit.beta).mapv(f64::exp);
        let expected = fitted.mapv(|m| m.powf(2.0 - POWER));
        let residual = (Array1::from(y.clone()) - &fitted) * fitted.mapv(|m| m.powf(1.0 - POWER));
        let observed = &expected + &(residual * (POWER - 1.0));
        let errors = [expected, observed].map(|weights| {
            (inverse_form(&information(&train, weights), &at) * estimate).mapv(f64::sqrt)
        });
        for (i, &error) in prediction.eta_standard_error.iter().enumerate() {
            let [a, b] = [errors[0][i], errors[1][i]];
            let range = a.min(b) * (1.0 - 1e-4)..=a.max(b) * (1.0 + 1e-4);
            assert!(range.contains(&error), "φ = {phi}, row {i}: {error} is not in {range:?}");
        }

        // The interval holds the quantiles of a Tweedie law with the mean and the variance of
        // a new observation, which include the error of the fit.
        let reference = IntervalReference::of_fit(&fit.fit).expect("the reference law");
        let z = reference.central_multiplier(0.95).expect("a multiplier");
        let [low, high] = [-z, z].map(|z| reference.cdf(z));
        let lower = prediction.observation_lower.expect("the lower ends");
        let upper = prediction.observation_upper.expect("the upper ends");
        for (i, (eta, error)) in
            prediction.eta.iter().zip(&prediction.eta_standard_error).enumerate()
        {
            let square = error * error;
            let mean = (eta + 0.5 * square).exp();
            let variance = mean * mean * square.exp_m1();
            let power = (1.0 + variance / mean.powi(2)).powf(0.5 * POWER * (POWER - 1.0));
            let wider = estimate * power + variance / mean.powf(POWER);
            let zero = distribution(0.0, mean, wider);
            let below = distribution(lower[i], mean, wider);
            let up_to = distribution(upper[i], mean, wider);
            let what = format!("φ = {phi}, row {i}: [{}, {}]", lower[i], upper[i]);
            assert!((up_to - high).abs() <= 1e-10, "{what} ends at {up_to}, not {high}");
            // Zeros alone can be more than the lower tail.
            assert_eq!(lower[i] == 0.0, zero >= low, "{what}: a share of {zero} is zero");
            assert!(lower[i] == 0.0 || (below - low).abs() <= 1e-10, "{what} starts at {below}");
        }
    }
}
