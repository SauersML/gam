//! A fit estimates the dispersion of its response, and its errors, the intervals for new
//! observations and simulated responses follow from it. For each family the dispersion once
//! stayed at a fixed value.

use crate::common::{config, dataset, fit_standard};
use faer::Side;
use gam::faer_ndarray::FaerCholesky;
use gam::generative::{NoiseModel, family_noise_parameter};
use gam::smooth::build_term_collection_design;
use gam::test_support::rng::{Distributions, TestRng};
use gam::types::{InverseLink, LikelihoodSpec, ResponseFamily, StandardLink};
use gam::{FitConfig, StandardFitResult, fit_from_formula};
use gam_math::probability::regularized_incomplete_gamma_pair;
use gam_math::special::logistic;
use gam_predict::{
    InferenceCovarianceMode, IntervalReference, PredictUncertaintyOptions,
    predict_gamwith_uncertainty,
};
use ndarray::{Array1, Array2, Axis};

const POWER: f64 = 1.5;
const ROWS: usize = 4000;

/// Rows between −1 and 1 with the mean `exp(1 + x / 2)`.
fn rows(rng: &mut TestRng) -> (Vec<f64>, Array1<f64>) {
    let x: Vec<f64> = (0..ROWS).map(|_| 2.0 * rng.unit() - 1.0).collect();
    let means = x.iter().map(|x| (1.0 + 0.5 * x).exp()).collect();
    (x, means)
}

/// A line without a penalty, which makes the covariance of the coefficients the inverse of the
/// information. Also its basis at the rows and at a few new points.
fn line(x: &[f64], y: &[f64], config: &FitConfig) -> (StandardFitResult, [Array2<f64>; 2]) {
    let data = dataset(&[("x", x), ("y", y)]);
    let fit = fit_standard("y ~ linear(x, double_penalty=false)", &data, config);
    let bases = [x, &[-0.9, -0.5, -0.1, 0.0, 0.3, 0.7, 1.0]].map(|x: &[f64]| {
        let rows = Array2::from_shape_fn((x.len(), 2), |(i, j)| [x[i], 0.0][j]);
        let built = build_term_collection_design(rows.view(), &fit.resolvedspec);
        built.expect("the design").design.to_dense()
    });
    (fit, bases)
}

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

/// The probability of at most the first number for a mean and the variance of that mean.
type Distribution<'a> = &'a dyn Fn(f64, f64, f64) -> f64;

/// The errors of the linear predictor are those of the expected or the observed information,
/// or between them. The interval for a new observation holds the quantiles of a law in the
/// family with its mean and its variance, which include the error of the fit.
fn assert_errors_and_intervals(
    what: &str,
    fit: &StandardFitResult,
    at: &Array2<f64>,
    informations: [Array2<f64>; 2],
    distribution: Option<Distribution<'_>>,
) {
    let family = fit.fit.likelihood_family.clone().expect("a family");
    let options = PredictUncertaintyOptions {
        confidence_level: 0.95,
        covariance_mode: InferenceCovarianceMode::Conditional,
        includeobservation_interval: true,
        ..PredictUncertaintyOptions::default()
    };
    let offset = Array1::zeros(at.nrows());
    let beta = fit.fit.beta.view();
    let prediction =
        predict_gamwith_uncertainty(at.clone(), beta, offset.view(), family, &fit.fit, &options);
    let prediction = prediction.expect("a prediction");
    let errors = informations.map(|matrix| inverse_form(&matrix, at).mapv(f64::sqrt));
    for (i, &error) in prediction.eta_standard_error.iter().enumerate() {
        let [a, b] = [errors[0][i], errors[1][i]];
        let range = a.min(b) * (1.0 - 1e-4)..=a.max(b) * (1.0 + 1e-4);
        assert!(range.contains(&error), "{what}, row {i}: {error} is not in {range:?}");
    }

    let Some(distribution) = distribution else {
        return;
    };
    let reference = IntervalReference::of_fit(&fit.fit).expect("the reference law");
    let z = reference.central_multiplier(0.95).expect("a multiplier");
    let [low, high] = [-z, z].map(|z| reference.cdf(z));
    let lower = prediction.observation_lower.expect("the lower ends");
    let upper = prediction.observation_upper.expect("the upper ends");
    for (i, (eta, error)) in prediction.eta.iter().zip(&prediction.eta_standard_error).enumerate() {
        let square = error * error;
        let mean = (eta + 0.5 * square).exp();
        let variance = mean * mean * square.exp_m1();
        let [zero, below, up_to] =
            [0.0, lower[i], upper[i]].map(|y| distribution(y, mean, variance));
        let what = format!("{what}, row {i}: [{}, {}]", lower[i], upper[i]);
        assert!((up_to - high).abs() <= 1e-10, "{what} ends at {up_to}, not {high}");
        // Zeros alone can be more than the lower tail.
        assert_eq!(lower[i] == 0.0, zero >= low, "{what}: a share of {zero} is zero");
        assert!(lower[i] == 0.0 || (below - low).abs() <= 1e-10, "{what} starts at {below}");
    }
}

/// The dispersion was 1 (#771).
#[test]
fn a_tweedie_fit_estimates_its_dispersion_and_uses_it() {
    for phi in [0.3, 8.0] {
        let mut rng = TestRng::new(771);
        let (x, means) = rows(&mut rng);
        let y: Vec<f64> = means.iter().map(|&mean| rng.tweedie(mean, POWER, phi)).collect();
        let (fit, [train, at]) = line(&x, &y, &config("tweedie(p=1.5)"));

        let estimate = fit.fit.inference.as_ref().expect("the inference").dispersion.phi();
        let allowed = 4.0 * spread_of_dispersion(&train, &means, phi) + 2.0 / ROWS as f64 * phi;
        assert!((estimate - phi).abs() <= allowed, "{estimate} is not {phi} ± {allowed}");
        let used = fit.fit.likelihood_scale.fixed_phi().expect("the dispersion of the bands");
        assert!((used - estimate).abs() <= 4.0 * f64::EPSILON * estimate, "{used}, {estimate}");

        let fitted = train.dot(&fit.fit.beta).mapv(f64::exp);
        let expected = fitted.mapv(|m| m.powf(2.0 - POWER));
        let residual = (Array1::from(y) - &fitted) * fitted.mapv(|m| m.powf(1.0 - POWER));
        let observed = &expected + &(residual * (POWER - 1.0));
        let informations = [expected, observed].map(|w| information(&train, w / estimate));
        assert_errors_and_intervals(
            &format!("φ = {phi}"),
            &fit,
            &at,
            informations,
            Some(&|y: f64, mean: f64, variance: f64| {
                let power = (1.0 + variance / mean.powi(2)).powf(0.5 * POWER * (POWER - 1.0));
                distribution(y, mean, estimate * power + variance / mean.powf(POWER))
            }),
        );
    }
}

/// The errors held the dispersion twice (#679), and the interval was symmetric, so it began
/// near 0 and too few observations were below it (#817).
#[test]
fn a_gamma_fit_estimates_its_dispersion_and_uses_it() {
    let mut rng = TestRng::new(679);
    let (x, means) = rows(&mut rng);
    let y: Vec<f64> = means.iter().map(|mean| rng.gamma(2.5, mean / 2.5)).collect();
    let (fit, [train, at]) = line(&x, &y, &config("gamma"));
    let estimate = fit.fit.dispersion_phi().expect("a dispersion");
    // The deviation of the estimated shape is 2 % of it.
    assert!((2.5 * estimate - 1.0).abs() < 0.09, "{estimate} is not 0.4");
    let ratios = Array1::from(y) / train.dot(&fit.fit.beta).mapv(f64::exp);
    let informations = [Array1::ones(ROWS), ratios].map(|w| information(&train, w / estimate));
    assert_errors_and_intervals(
        "gamma",
        &fit,
        &at,
        informations,
        Some(&|y: f64, mean: f64, variance: f64| {
            let total = estimate * (mean * mean + variance) + variance;
            regularized_incomplete_gamma_pair(mean * mean / total, y * mean / total).0
        }),
    );
}

/// θ was 1 (#802), also in simulated responses (#1124).
#[test]
fn a_negative_binomial_fit_estimates_its_dispersion_and_uses_it() {
    let log = InverseLink::Standard(StandardLink::Log);
    for (theta, range) in [(0.5, 0.4..0.6), (50.0, 8.0..f64::INFINITY)] {
        let mut rng = TestRng::new(802);
        let (x, means) = rows(&mut rng);
        let y: Vec<f64> = means.iter().map(|mean| count(&mut rng, *mean, theta)).collect();
        let (fit, [train, at]) = line(&x, &y, &config("negative-binomial"));
        let estimate = fit.fit.likelihood_scale.negbin_theta().expect("θ");
        assert!(range.contains(&estimate), "{estimate} is not {theta}");
        assert_eq!(theta_of_family(&fit), estimate);

        let fitted = train.dot(&fit.fit.beta).mapv(f64::exp);
        let sum = &fitted + estimate;
        let expected = &fitted * estimate / &sum;
        let observed = &expected * &((Array1::from(y) + estimate) / &sum);
        let informations = [expected, observed].map(|w| information(&train, w));
        assert_errors_and_intervals(&format!("θ = {theta}"), &fit, &at, informations, None);

        let start = ResponseFamily::NegativeBinomial { theta: 1.0, theta_fixed: false };
        let start = LikelihoodSpec::new(start, log.clone());
        let picked =
            family_noise_parameter(fit.fit.likelihood_scale, fit.fit.standard_deviation, &start);
        let picked = picked.expect("a parameter");
        assert_eq!(picked, Some(estimate));
        let noise = NoiseModel::from_likelihood(&start, 3, picked).expect("the noise");
        let NoiseModel::NegativeBinomial { theta: simulated } = noise else {
            panic!("other noise");
        };
        assert_eq!(simulated.to_vec(), [estimate; 3]);
    }
}

/// A count with the variance `mean + mean² / theta`.
fn count(rng: &mut TestRng, mean: f64, theta: f64) -> f64 {
    let rate = rng.gamma(theta, mean / theta);
    rng.poisson(rate) as f64
}

fn theta_of_family(fit: &StandardFitResult) -> f64 {
    match fit.fit.likelihood_family.as_ref().expect("a family").response {
        ResponseFamily::NegativeBinomial { theta, .. } => theta,
        ref other => panic!("the family is {other:?}"),
    }
}

/// A given θ was only a start for the estimate.
#[test]
fn a_given_theta_is_kept() {
    let mut rng = TestRng::new(983);
    let (x, means) = rows(&mut rng);
    let y: Vec<f64> = means.iter().map(|mean| count(&mut rng, *mean, 2.0)).collect();
    for theta in [0.3, 30.0] {
        let given = FitConfig {
            negative_binomial_theta: Some(theta),
            ..config("negative-binomial")
        };
        let (fit, _) = line(&x, &y, &given);
        assert_eq!(fit.fit.likelihood_scale.negbin_theta(), Some(theta));
        assert_eq!(theta_of_family(&fit), theta);
    }
}

/// A wrong power makes the intervals wrong, so none is chosen without a word (#2026). A given
/// one was once moved to a grid (#2064).
#[test]
fn the_power_of_a_tweedie_fit_is_the_given_one() {
    let mut rng = TestRng::new(2026);
    let x: Vec<f64> = (0..200).map(|_| rng.unit()).collect();
    let y: Vec<f64> = x.iter().map(|x| rng.tweedie((0.5 + 0.8 * x).exp(), 1.65, 1.0)).collect();
    let data = dataset(&[("x", &x), ("y", &y)]);
    match fit_from_formula("y ~ x", &data, &config("tweedie")) {
        Ok(_) => panic!("a fit with a power that nobody chose"),
        Err(error) => {
            let error = format!("{error:?}");
            assert!(error.contains("explicit variance power"), "{error}");
        }
    }
    for (given, power) in [("1.4", 1.4), ("p=1.8", 1.8), ("p=1.65", 1.65)] {
        let fit = fit_standard("y ~ x", &data, &config(&format!("tweedie({given})")));
        let response = &fit.fit.likelihood_family.as_ref().expect("a family").response;
        assert!(matches!(response, ResponseFamily::Tweedie { p } if *p == power), "{response:?}");
    }
}

/// The search for the precision and the coefficients did not end (#2369).
#[test]
fn a_beta_fit_estimates_its_precision_2369() {
    let mut rng = TestRng::new(0);
    let (x, y): (Vec<f64>, Vec<f64>) = (0..800)
        .map(|_| {
            let x = 2.0 * rng.unit() - 1.0;
            let mean = logistic(0.5 + 1.5 * x);
            (x, rng.beta(8.0 * mean, 8.0 * (1.0 - mean)).clamp(1e-6, 1.0 - 1e-6))
        })
        .unzip();
    let fit = fit_standard("y ~ x", &dataset(&[("x", &x), ("y", &y)]), &config("beta"));
    let precision = fit.fit.likelihood_scale.fixed_phi().expect("a precision");
    // The deviation of the estimate is 5 % of it.
    assert!((precision / 8.0 - 1.0).abs() < 0.2, "{precision} is not 8");
}
