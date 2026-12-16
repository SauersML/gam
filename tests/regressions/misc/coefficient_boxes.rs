//! Coefficients with a lower and an upper limit: `linear(x, min, max)`, `nonnegative(x)` and
//! `bounded(x, min, max)`.

use crate::common::{config, dataset, fit_standard};
use gam::StandardFitResult;
use gam::data::EncodedDataset;
use gam::test_support::rng::TestRng;
use gam_math::probability::{normal_cdf, normal_pdf};

fn from_minus_one_to_one(n: usize) -> Vec<f64> {
    (0..n).map(|i| 2.0 * i as f64 / (n as f64 - 1.0) - 1.0).collect()
}

fn fit(term: &str, data: &EncodedDataset) -> StandardFitResult {
    fit_standard(&format!("y ~ {term}"), data, &config("gaussian"))
}

fn slope(term: &str, data: &EncodedDataset) -> f64 {
    fit(term, data).fit.beta[1]
}

/// The mode of the posterior is on the limit, but its mean, which a fit reports, is not
/// (#2705).
#[test]
fn a_fit_at_a_limit_reports_the_mean_of_the_truncated_law_2705() {
    let x = from_minus_one_to_one(41);
    let square: f64 = x.iter().map(|x| x * x).sum();
    let boxes = [1.0, 2.0, 3.0, 4.0]
        .map(|max| (1.0, format!("linear(x, min=0, max={max}, double_penalty=false)"), 0.0, max));
    // The mirror image of a coefficient of 5 with the upper limit 0.
    let half_line = "nonnegative(x, double_penalty=false)".to_string();
    let half_line = (-1.0, half_line, f64::NEG_INFINITY, 0.0);
    for (sign, term, min, max) in boxes.into_iter().chain([half_line]) {
        let y: Vec<f64> = x.iter().map(|x| 2.0 + sign * 5.0 * x).collect();
        let fit = fit(&term, &dataset(&[("x", &x), ("y", &y)])).fit;
        let at_the_limit = (5.0_f64 - max).powi(2) * square;
        let off = (fit.deviance - at_the_limit).abs();
        assert!(off <= 1e-9 * at_the_limit, "{term}: {} is not {at_the_limit}", fit.deviance);

        let error = fit.standard_deviation / square.sqrt();
        let [a, b] = [min, max].map(|limit| (limit - 5.0) / error);
        let mean =
            5.0 + error * (normal_pdf(a) - normal_pdf(b)) / (normal_cdf(b) - normal_cdf(a));
        let reported = sign * fit.beta[1];
        assert!((reported - mean).abs() <= 1e-6 * mean.abs(), "{term}: {reported}, not {mean}");
        assert!(min < reported && reported < max - 1e-6, "{term}: {reported} is on the limit");
    }
}

/// With a penalty and an active limit the fit panicked (#360).
#[test]
fn a_penalized_coefficient_can_be_at_its_limit_360() {
    let x = from_minus_one_to_one(200);
    let y: Vec<f64> = x.iter().map(|x| 1.0 - 6.0 * x).collect();
    let data = dataset(&[("x", &x), ("y", &y)]);
    for term in ["nonnegative(x)", "linear(x, min=0)"] {
        let slope = slope(term, &data);
        assert!((0.0..0.5).contains(&slope), "{term}: {slope}");
    }
}

/// The fit centred every column and took the means out of the intercept again. Without one it
/// missed half the mean of `x` and took it out of the slope of `z`. The slopes have the errors
/// 0.024 and 0.007.
#[test]
fn a_bounded_fit_without_an_intercept_finds_both_slopes() {
    let mut rng = TestRng::new(0x5EED_2027);
    let x: Vec<f64> = (0..200).map(|i| 5.0 + i as f64 / 200.0).collect();
    let z: Vec<f64> = (0..200).map(|i| 1.0 + (37 * i % 200) as f64 / 200.0).collect();
    let y: Vec<f64> = x.iter().zip(&z).map(|(x, z)| z + 0.5 * x + 0.1 * rng.normal()).collect();
    let data = dataset(&[("x", &x), ("z", &z), ("y", &y)]);
    for term in ["linear(x)", "bounded(x, min=0, max=2)"] {
        let slopes = fit(&format!("0 + z + {term}"), &data).fit.beta.to_vec();
        assert_eq!(slopes.len(), 2, "{term}: {slopes:?}");
        let off = [slopes[0] - 1.0, slopes[1] - 0.5].map(f64::abs);
        assert!(off[0] < 0.12 && off[1] < 0.035, "{term}: the slopes 1 and 0.5 are {slopes:?}");
    }
}

/// Noise around 1 whose least-squares slope, which comes with it, is half its error. The slope
/// is 0 for the penalty that maximizes the marginal likelihood.
fn noise() -> (Vec<f64>, Vec<f64>, f64) {
    let x = from_minus_one_to_one(200);
    let mut rng = TestRng::new(0x5EED_2026);
    let noise: Vec<f64> = x.iter().map(|_| 0.5 * rng.normal()).collect();
    let square: f64 = x.iter().map(|x| x * x).sum();
    let own = x.iter().zip(&noise).map(|(x, noise)| x * noise).sum::<f64>() / square;
    let slope = 0.5 * 0.5 / square.sqrt();
    let y = x.iter().zip(&noise).map(|(x, noise)| 1.0 + noise + (slope - own) * x).collect();
    (x, y, slope)
}

/// Without a penalty `bounded` is `linear` with the same limits. Limits that are not reached
/// change nothing; the check of the end once refused them (#3339).
#[test]
fn a_flat_prior_gives_the_linear_term_3339() {
    let (x, y, least_squares) = noise();
    let data = dataset(&[("x", &x), ("y", &y)]);
    let free = slope("linear(x, double_penalty=false)", &data);
    assert!((free - least_squares).abs() <= 1e-12, "{free} is not {least_squares}");
    let inside = slope("linear(x, min=-1, max=1, double_penalty=false)", &data);
    assert!((inside - free).abs() <= 1e-12, "{inside} is not {free}");
    assert_eq!(slope("bounded(x, min=-1, max=1, prior=uniform)", &data), inside);
    // The error of a bounded slope once missed the size of the noise, a factor of 2 here (#1514).
    let [free, inside] =
        ["linear(x, double_penalty=false)", "bounded(x, min=-1, max=1, prior=uniform)"]
            .map(|term| fit(term, &data).fit.beta_standard_errors().expect("standard errors")[1]);
    assert!((inside / free - 1.0).abs() <= 1e-6, "the error is {inside}, not {free}");

    // The mode was not on the limit (#3289, #3923), and was reported (#3479).
    let bounded = fit("bounded(x, min=1, max=3, prior=uniform)", &data).fit;
    let geometry = bounded.geometry.as_ref().expect("a geometry");
    let posterior = geometry.constrained_posterior.as_ref().expect("the truncated law");
    // The solver has the limit times the scale of the column, and divides by it again.
    assert!((posterior.mode[1] - 1.0).abs() <= 2.0 * f64::EPSILON, "{}", posterior.mode[1]);
    let reported = bounded.beta[1];
    assert!(1.0 < reported && reported < 3.0, "{reported}");
    assert_eq!(reported, slope("linear(x, min=1, max=3, double_penalty=false)", &data));
}

/// A limit is no evidence for an effect.
#[test]
fn bounded_shrinks_noise_to_zero_or_to_the_middle() {
    let (x, y, least_squares) = noise();
    let data = dataset(&[("x", &x), ("y", &y)]);
    let default = slope("bounded(x, min=-1, max=1)", &data);
    let named = slope("bounded(x, min=-1, max=1, prior=shrinkage)", &data);
    assert!((default - named).abs() <= 1e-12, "{default} is not {named}");
    assert!(default.abs() <= 0.1 * least_squares, "{default} of {least_squares}");
    // Without a penalty the slope is 1, the limit.
    let outside = slope("bounded(x, min=1, max=3)", &data);
    assert!(1.0 < outside && outside < 3.0, "{outside} is not near 2");

    // The strength of the penalty once depended on the units of the response.
    let y: Vec<f64> = x.iter().zip(&y).map(|(x, y)| y + 0.1 * x).collect();
    let large: Vec<f64> = y.iter().map(|y| 1000.0 * y).collect();
    let small = slope("bounded(x, min=-1, max=1)", &dataset(&[("x", &x), ("y", &y)]));
    let large = slope("bounded(x, min=-1000, max=1000)", &dataset(&[("x", &x), ("y", &large)]));
    assert!((large / 1000.0 - small).abs() <= 1e-6 * small.abs(), "{large} is not {small}");
}
