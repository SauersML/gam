//! A fit estimates the dispersion of its response, and its errors, the intervals for new
//! observations and simulated responses follow from it. For each family the dispersion once
//! stayed at a fixed value.

use crate::common::{config, dataset, eta_at, fit_standard, grid};
use faer::Side;
use gam::faer_ndarray::FaerCholesky;
use gam::generative::{NoiseModel, family_noise_parameter};
use gam::pirls::{calculate_deviance_from_eta, update_glmvectors_by_family};
use gam::smooth::build_term_collection_design;
use gam::test_support::rng::{Distributions, TestRng};
use gam::types::{
    GlmLikelihoodSpec, InverseLink, LikelihoodScaleMetadata, LikelihoodSpec, ResponseFamily,
    StandardLink,
};
use gam::{FitConfig, StandardFitResult, fit_from_formula};
use gam_math::probability::{inverse_gaussian_cdf, regularized_incomplete_gamma_pair};
use gam_math::special::{digamma, logistic, trigamma};
use gam_inference::predict::{
    BandRequest, InferenceCovarianceMode, IntervalReference, RowTerms, predict_gam_posterior,
};
use ndarray::{Array1, Array2, Axis, array};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution as _, Gamma, Poisson, Uniform};
use statrs::function::beta::beta_reg;
use std::f64::consts::PI;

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
pub(super) fn line(
    x: &[f64],
    y: &[f64],
    config: &FitConfig,
) -> (StandardFitResult, [Array2<f64>; 2]) {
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
pub(super) fn information(x: &Array2<f64>, weights: Array1<f64>) -> Array2<f64> {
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

/// The mean of a response with a normal linear predictor, and the variance of that mean. The
/// trapezoid rule has no error here but rounding.
fn moments(eta: f64, error: f64, inverse_link: fn(f64) -> f64) -> (f64, f64) {
    let nodes = (-40..=40).map(|k| 0.2 * f64::from(k));
    let total: f64 = nodes.clone().map(|z| (-0.5 * z * z).exp()).sum();
    let average = |f: &dyn Fn(f64) -> f64| {
        let terms = nodes.clone().map(|z| (-0.5 * z * z).exp() * f(inverse_link(eta + error * z)));
        terms.sum::<f64>() / total
    };
    let mean = average(&|m| m);
    (mean, average(&|m| (m - mean).powi(2)))
}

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
    let inverse_link: fn(f64) -> f64 = match family.response {
        ResponseFamily::Beta { .. } => logistic,
        _ => f64::exp,
    };
    let bands = BandRequest {
        level: 0.95,
        covariance: InferenceCovarianceMode::Conditional,
        observation: true,
    };
    let offset = Array1::zeros(at.nrows());
    let terms = RowTerms::default();
    let prediction =
        predict_gam_posterior(at.clone(), offset.view(), &family, &fit.fit, Some(&bands), terms);
    let prediction = prediction.expect("a prediction");
    let credible = prediction.credible.expect("a band");
    // The averages are taken around the centre of the posterior, which its skewness moves off the mode.
    let center = 0.5 * (&credible.eta_lower + &credible.eta_upper);
    let eta_error = credible.eta_standard_error;
    let errors = informations.map(|matrix| inverse_form(&matrix, at).mapv(f64::sqrt));
    for (i, &error) in eta_error.iter().enumerate() {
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
    let band = prediction.observation.expect("a band of new observations");
    let (lower, upper) = (band.lower, band.upper);
    for (i, (eta, error)) in center.iter().zip(&eta_error).enumerate() {
        let (mean, variance) = moments(*eta, *error, inverse_link);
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

/// A response with the variance `phi * mean³` (Michael, Schucany and Haas 1976).
pub(super) fn inverse_gaussian(rng: &mut TestRng, mean: f64, phi: f64) -> f64 {
    let half = 0.5 * phi * mean * rng.normal().powi(2);
    // One of two roots whose product is the square of the mean.
    let small = mean / (1.0 + half + (half * (half + 2.0)).sqrt());
    if rng.unit() * (mean + small) <= mean { small } else { mean * mean / small }
}

#[test]
fn an_inverse_gaussian_fit_estimates_its_dispersion_and_uses_it() {
    let mut rng = TestRng::new(1976);
    let (x, means) = rows(&mut rng);
    let y: Vec<f64> = means.iter().map(|mean| inverse_gaussian(&mut rng, *mean, 0.3)).collect();
    let log = FitConfig { link: Some("log".to_string()), ..config("inverse-gaussian") };
    let (fit, [train, at]) = line(&x, &y, &log);
    let estimate = fit.fit.likelihood_scale.fixed_phi().expect("a dispersion");
    // The deviation of the estimate is 2 % of it.
    assert!((estimate / 0.3 - 1.0).abs() < 0.09, "{estimate} is not 0.3");
    let fitted = train.dot(&fit.fit.beta).mapv(f64::exp);
    let expected = fitted.mapv(f64::recip);
    let observed = (2.0 * Array1::from(y) - &fitted) / (&fitted * &fitted);
    let informations = [expected, observed].map(|w| information(&train, w / estimate));
    assert_errors_and_intervals(
        "inverse Gaussian",
        &fit,
        &at,
        informations,
        Some(&|y: f64, mean: f64, variance: f64| {
            let total = estimate * (mean + variance / mean).powi(3) + variance;
            inverse_gaussian_cdf(y, mean, mean.powi(3) / total)
        }),
    );
}

/// θ was 1 (#802), also in simulated responses (#1124).
#[test]
fn a_negative_binomial_fit_estimates_its_dispersion_and_uses_it() {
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
        let noise = noise(&fit, start, StandardLink::Log);
        let NoiseModel::NegativeBinomial { theta } = noise else {
            panic!("other noise");
        };
        assert_eq!(theta.to_vec(), [estimate; 3]);
    }
}

/// The noise of three simulated responses, for a family with the first value of its parameter.
fn noise(fit: &StandardFitResult, start: ResponseFamily, link: StandardLink) -> NoiseModel {
    let start = LikelihoodSpec::new(start, InverseLink::Standard(link));
    let (scale, deviation) = (fit.fit.likelihood_scale, fit.fit.standard_deviation);
    let parameter = family_noise_parameter(scale, deviation, &start).expect("a parameter");
    NoiseModel::from_likelihood(&start, 3, parameter).expect("the noise")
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

/// θ and the smoothing parameters are one optimum, so a fit with the estimated θ given finds the
/// same ones. A search that took an early θ and estimated it once more at its end missed them by
/// 0.8 on the log scale (#1448).
#[test]
fn an_estimated_theta_and_the_smoothing_are_one_optimum_1448() {
    let mut rng = StdRng::seed_from_u64(55);
    let range = Uniform::new(0.0_f64, 10.0).expect("a range");
    let (x, y): (Vec<f64>, Vec<f64>) = (0..700)
        .map(|_| {
            let x = range.sample(&mut rng);
            let mean = (3.0 + 2.5 * (PI * x).sin()).exp();
            let rate = Gamma::new(6.0, mean / 6.0).expect("a gamma law").sample(&mut rng);
            (x, Poisson::new(rate.max(1e-12)).expect("a rate").sample(&mut rng))
        })
        .unzip();
    let data = dataset(&[("x", &x), ("y", &y)]);
    let fit = |theta| {
        let config =
            FitConfig { negative_binomial_theta: theta, ..config("negative-binomial") };
        fit_standard("y ~ s(x, k=20)", &data, &config).fit
    };
    let estimated = fit(None);
    let theta = estimated.likelihood_scale.negbin_theta().expect("θ");
    assert!((4.0..9.0).contains(&theta), "θ is {theta}, not 6");
    let given = fit(Some(theta));
    assert_eq!(estimated.log_lambdas.len(), given.log_lambdas.len());
    for (one, other) in estimated.log_lambdas.iter().zip(&given.log_lambdas) {
        assert!((one - other).abs() <= 0.05, "{one} with θ estimated, {other} with θ = {theta}");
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

/// The θ of a family is where the estimate starts, not a dispersion to simulate with, and an
/// estimate does not replace a given θ (#1463).
#[test]
fn a_dispersion_that_was_not_fitted_is_refused_1463() {
    let estimated = LikelihoodScaleMetadata::EstimatedNegBinTheta { theta: 3.7 };
    for (theta_fixed, scale, reason) in [
        (false, LikelihoodScaleMetadata::Unspecified, "unresolved"),
        (true, estimated, "inconsistent"),
    ] {
        let response = ResponseFamily::NegativeBinomial { theta: 2.5, theta_fixed };
        let family = LikelihoodSpec::new(response, InverseLink::Standard(StandardLink::Log));
        let error = family_noise_parameter(scale, 99.0, &family).expect_err("no dispersion");
        assert!(error.to_string().contains(reason), "{error}");
    }
}

#[test]
fn gaussian_fixed_dispersion_scales_working_geometry_but_not_reported_deviance() {
    let family = GlmLikelihoodSpec {
        spec: LikelihoodSpec::gaussian_identity(),
        scale: LikelihoodScaleMetadata::FixedDispersion { phi: 4.0 },
    };
    let [y, eta, prior] = [3.0, 1.0, 2.0].map(|value| array![value]);
    let [mut mu, mut weight, mut working] = [(); 3].map(|()| Array1::zeros(1));
    update_glmvectors_by_family(
        y.view(),
        &eta,
        &family,
        prior.view(),
        &mut mu,
        &mut weight,
        &mut working,
    )
    .expect("working values");
    assert!((weight[0] - 2.0 / 4.0).abs() < 1e-12, "the weight is {weight}");
    let link = &family.spec.link;
    let deviance = calculate_deviance_from_eta(y.view(), &eta, &family, link, prior.view());
    let deviance = deviance.expect("a deviance");
    assert!((deviance - 2.0 * 4.0).abs() < 1e-12, "the deviance is {deviance}");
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

/// The precision was that of the mean ½ in each row, about 3, which made the slopes too small
/// (#769). The interval for a new observation (#770) and simulated responses had the first
/// value, 1.
#[test]
fn a_beta_fit_estimates_its_precision_and_uses_it() {
    for precision in [5.0, 30.0] {
        let mut rng = TestRng::new(769);
        let x: Vec<f64> = (0..ROWS).map(|_| 2.0 * rng.unit() - 1.0).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|x| {
                let mean = logistic(0.5 + 1.5 * x);
                rng.beta(precision * mean, precision * (1.0 - mean))
            })
            .collect();
        let (fit, [train, at]) = line(&x, &y, &config("beta"));

        let estimate = fit.fit.likelihood_scale.fixed_phi().expect("a precision");
        // The deviation of the estimate is 2 or 3 % of it.
        assert!((estimate / precision - 1.0).abs() < 0.12, "{estimate} is not {precision}");
        let y = Array1::from(y);
        let fitted = train.dot(&fit.fit.beta).mapv(logistic);
        let slopes = &fitted * &(1.0 - &fitted);
        let squares = (&y - &fitted).mapv(|r| r * r) / &slopes;
        let moment = ROWS as f64 / squares.sum() - 1.0;
        assert!((estimate / moment - 1.0).abs() < 1e-3, "{estimate}, not {moment} at the fit");

        let expected = fitted.mapv(|m| {
            let curvature = trigamma(m * estimate) + trigamma((1.0 - m) * estimate);
            (estimate * m * (1.0 - m)).powi(2) * curvature
        });
        let scores = fitted.mapv(|m| digamma((1.0 - m) * estimate) - digamma(m * estimate))
            + y.mapv(|y| (y / (1.0 - y)).ln());
        let bends = &slopes * &(1.0 - 2.0 * &fitted);
        let observed = &expected - &(scores * bends * estimate);
        let informations = [expected, observed].map(|w| information(&train, w));
        let errors = inverse_form(&informations[0], &at).mapv(f64::sqrt);
        let points = [-0.9, -0.5, -0.1, 0.0, 0.3, 0.7, 1.0];
        for ((x, eta), error) in points.iter().zip(at.dot(&fit.fit.beta)).zip(errors) {
            let gap = (eta - 0.5 - 1.5 * x).abs();
            assert!(gap < 4.0 * error, "φ = {precision}, x = {x}: {gap} is over 4 × {error}");
        }
        assert_errors_and_intervals(
            &format!("φ = {precision}"),
            &fit,
            &at,
            informations,
            Some(&|y: f64, mean: f64, variance: f64| {
                let most = mean * (1.0 - mean);
                let total = (most + estimate * variance) / (1.0 + estimate);
                let sum = most / total - 1.0;
                beta_reg(mean * sum, (1.0 - mean) * sum, y)
            }),
        );

        let start = ResponseFamily::Beta { phi: 1.0 };
        let NoiseModel::Beta { phi } = noise(&fit, start, StandardLink::Logit) else {
            panic!("other noise");
        };
        assert_eq!(phi.to_vec(), [estimate; 3]);
    }
}

/// The precision changed with the strength of a smooth, so the search for the strength did not
/// end (#2369), and the slope beside a smooth was 0.63 instead of 0.8.
#[test]
fn a_beta_fit_with_a_smooth_finds_the_mean_and_the_precision_2369() {
    let cases: [(&str, f64, fn(f64, f64) -> f64); 2] = [
        ("y ~ s(x)", 8.0, |_, _| 0.0),
        ("y ~ z + s(x)", 20.0, |x, z| 0.4 + 0.8 * z + 0.6 * x.sin()),
    ];
    let mut rng = TestRng::new(2369);
    let x: Vec<f64> = (0..2000).map(|_| 1.2 * rng.normal()).collect();
    let z: Vec<f64> = (0..2000).map(|_| 0.7 * rng.normal()).collect();
    for (formula, precision, truth) in cases {
        let y: Vec<f64> = x
            .iter()
            .zip(&z)
            .map(|(&x, &z)| {
                let mean = logistic(truth(x, z));
                rng.beta(precision * mean, precision * (1.0 - mean))
            })
            .collect();
        let data = dataset(&[("x", &x), ("z", &z), ("y", &y)]);
        let fit = fit_standard(formula, &data, &config("beta"));
        let estimate = fit.fit.likelihood_scale.fixed_phi().expect("a precision");
        // The deviation of the estimate is 3 % of it.
        assert!((estimate / precision - 1.0).abs() < 0.15, "{formula}: {estimate}");
        let places = [-1.5, 0.0, 1.5].map(|x| [(x, -1.0), (x, 1.0)]).concat();
        let (at_x, at_z): (Vec<f64>, Vec<f64>) = places.into_iter().unzip();
        let eta = eta_at(&fit, 3, &[(0, &at_x), (1, &at_z)]);
        for ((&x, &z), eta) in at_x.iter().zip(&at_z).zip(eta) {
            let gap = eta - truth(x, z);
            assert!(gap.abs() < 0.12, "{formula} at ({x}, {z}): {eta} is off by {gap}");
        }
    }
}

/// All rows over ½ are to the right of all others. Only two classes are separated by that, but
/// each beta fit was refused for it (#499).
#[test]
fn a_rising_proportion_is_not_two_separated_classes_499() {
    // Rows, last place, line, proportion, and how far the fit may be from the line.
    let cases: [(usize, f64, [f64; 2], fn(f64) -> f64, f64); 2] = [
        (240, 2.0, [0.3, 1.6], |x| {
            let mean = logistic(0.3 + 1.6 * x);
            mean + 0.18 * (3.0 * x).sin() * mean.min(1.0 - mean)
        }, 0.5),
        // Without the wave the precision would be infinite.
        (200, 1.5, [0.0, 2.4], |x| logistic(2.4 * x + 0.01 * (7.0 * x).sin()), 0.05),
    ];
    for (rows, end, line, proportion, limit) in cases {
        let x: Vec<f64> = grid(rows).iter().map(|u| end * (2.0 * u - 1.0)).collect();
        let y: Vec<f64> = x.iter().map(|&x| proportion(x)).collect();
        let fit = fit_standard("y ~ s(x)", &dataset(&[("x", &x), ("y", &y)]), &config("beta"));
        assert!(fit.fit.reml_score().expect("a criterion").is_finite());
        for (x, eta) in x.iter().zip(eta_at(&fit, 2, &[(0, &x)])) {
            let gap = (eta - line[0] - line[1] * x).abs();
            assert!(gap < limit, "{rows} rows, x = {x}: {eta} is {gap} from the line");
        }
    }
}
