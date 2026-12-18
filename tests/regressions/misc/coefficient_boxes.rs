//! Coefficients with a lower and an upper limit: `linear(x, min, max)`, `nonnegative(x)` and
//! `bounded(x, min, max)`.

use crate::common::{config, dataset, fit_standard};
use gam::StandardFitResult;
use gam::data::EncodedDataset;
use gam::sample::SamplingConfig;
use gam::inference::model::FittedModel;
use gam::inference::model_payload_builders::fit_formula_to_payload;
use gam::sample::sample_saved_model;
use gam::test_support::rng::TestRng;
use gam_math::probability::{normal_cdf, normal_pdf};
use std::f64::consts::TAU;

fn from_minus_one_to_one(n: usize) -> Vec<f64> {
    (0..n).map(|i| 2.0 * i as f64 / (n as f64 - 1.0) - 1.0).collect()
}

fn fit(term: &str, data: &EncodedDataset) -> StandardFitResult {
    fit_standard(&format!("y ~ {term}"), data, &config("gaussian"))
}

fn slope(term: &str, data: &EncodedDataset) -> f64 {
    fit(term, data).fit.beta[1]
}

/// Mean and variance of a standard normal restricted to `[low, high]`.
fn truncated(low: f64, high: f64) -> (f64, f64) {
    // A difference of the smaller tails keeps its digits.
    let mass = if low > 0.0 {
        normal_cdf(-low) - normal_cdf(-high)
    } else {
        normal_cdf(high) - normal_cdf(low)
    };
    let mean = (normal_pdf(low) - normal_pdf(high)) / mass;
    let second = 1.0 + (low * normal_pdf(low) - high * normal_pdf(high)) / mass;
    (mean, second - mean * mean)
}

/// The coefficient has the law of the fit without limits, restricted to them, and the fit
/// reports its mean (#2705). Draws follow the same law and stay inside (#1507). What a limit
/// keeps the slope from stays in the residuals, so it counts as noise, and the slope it holds is
/// no degree of freedom.
#[test]
fn limits_truncate_the_law_of_the_free_fit_2705() {
    // An even grid, so the intercept does not move with the slope.
    let x = from_minus_one_to_one(41);
    let noise = |i: usize| 0.3 * (1.7 * i as f64).sin();
    let y: Vec<f64> = x.iter().enumerate().map(|(i, x)| 2.0 + 5.0 * x + noise(i)).collect();
    let data = dataset(&[("x", &x), ("y", &y)]);
    let square: f64 = x.iter().map(|x| x * x).sum();
    let free = fit("linear(x, double_penalty=false)", &data).fit;
    let center = free.beta[1];
    let error = free.beta_covariance().expect("a covariance")[[1, 1]].sqrt();
    // The limits in standard errors from the free slope. 40 is out of reach.
    for (low, high) in
        [(-2.0, 40.0), (-0.5, 1.0), (1.0, 40.0), (0.5, 0.8), (3.0, 40.0), (-40.0, -9.0)]
    {
        let [min, max] = [low, high].map(|limit| center + limit * error);
        let formula = format!("y ~ linear(x, min={min}, max={max}, double_penalty=false)");
        let model = fit_formula_to_payload(formula, &data, &config("gaussian")).expect("a fit");
        let model = FittedModel::from_payload(model);
        let fit = model.unified().expect("a standard fit");
        let held = 0.0_f64.clamp(low, high);
        let slopes = if held == 0.0 { 1.0 } else { 0.0 };
        let wider = ((39.0 + held * held) / (40.0 - slopes)).sqrt();
        let (mean, variance) = truncated(low / wider, high / wider);
        let (mean, variance) = (mean * wider, variance * wider * wider);
        let reported = (fit.beta[1] - center) / error;
        assert!((reported - mean).abs() < 5e-3, "[{low}, {high}]: mean {reported}, not {mean}");
        let spread = fit.beta_covariance().expect("a covariance")[[1, 1]] / (error * error);
        assert!((spread - variance).abs() < 1e-2, "[{low}, {high}]: {spread}, not {variance}");
        let noise = fit.standard_deviation / free.standard_deviation;
        assert!((noise / wider - 1.0).abs() < 1e-9, "[{low}, {high}]: {noise} times, not {wider}");
        let deviance = free.deviance + (fit.beta[1] - center).powi(2) * square;
        let ratio = fit.deviance / deviance;
        assert!((ratio - 1.0).abs() < 1e-9, "[{low}, {high}]: {ratio} times the deviance");

        let config = SamplingConfig { n_samples: 2000, seed: 1507 };
        let headers = model.training_headers.as_ref();
        let columns = data.column_map();
        let sample = sample_saved_model(&model, data.values.view(), &columns, headers, &config);
        let sample = sample.expect("posterior draws");
        let draws = sample.samples.column(1).mapv(|slope| (slope - center) / error);
        let inside = |&draw: &f64| low - 1e-6 < draw && draw < high + 1e-6;
        assert!(draws.iter().all(inside), "[{low}, {high}]: a draw is outside");
        let drawn = draws.sum() / draws.len() as f64;
        let off = (drawn - mean).abs() / (variance / sample.ess).sqrt();
        assert!(off < 5.0, "[{low}, {high}]: the draws have the mean {drawn}, not {mean}");
    }
}

/// With counts that fall, a slope that may not has the law of its own likelihood on what the limit
/// leaves, not that of a normal distribution cut there. The intercept has a flat prior and
/// integrates out, which leaves `exp(b Σxy)·(Σ exp(bx))^(−Σy)` for the slope `b`.
#[test]
fn draws_of_a_limited_count_model_follow_its_likelihood() {
    let x = from_minus_one_to_one(12);
    let y = vec![3.0, 1.0, 4.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    let data = dataset(&[("x", &x), ("y", &y)]);
    let formula = "y ~ linear(x, min=0, double_penalty=false)".to_string();
    let model = fit_formula_to_payload(formula, &data, &config("poisson")).expect("a fit");
    let model = FittedModel::from_payload(model);
    let config = SamplingConfig { n_samples: 4000, seed: 1507 };
    let headers = model.training_headers.as_ref();
    let sample =
        sample_saved_model(&model, data.values.view(), &data.column_map(), headers, &config)
            .expect("posterior draws");
    assert_eq!(sample.sampler.label(), "hmc");
    let slopes = sample.samples.column(1);
    assert!(slopes.iter().all(|&slope| slope > -1e-6), "a draw is below the limit");

    let events: f64 = y.iter().sum();
    let along: f64 = x.iter().zip(&y).map(|(x, y)| x * y).sum();
    let density = |slope: f64| {
        let total: f64 = x.iter().map(|x| (slope * x).exp()).sum();
        (slope * along - events * total.ln()).exp()
    };
    let cells: Vec<(f64, f64)> = (0..20_000)
        .map(|cell| (cell as f64 + 0.5) * 1e-3)
        .map(|slope| (slope, density(slope)))
        .collect();
    let mass: f64 = cells.iter().map(|cell| cell.1).sum();
    let average = |of: &dyn Fn(f64) -> f64| -> f64 {
        cells.iter().map(|&(slope, weight)| weight * of(slope)).sum::<f64>() / mass
    };
    let mean = average(&|slope| slope);
    let variance = average(&|slope| (slope - mean).powi(2));
    let far = mean + 2.0 * variance.sqrt();
    let beyond = |slope: f64| f64::from(u8::from(slope > far));
    let tail = average(&beyond);
    for (what, drawn, exact, spread) in [
        ("mean", slopes.sum(), mean, variance),
        ("mass two deviations above it", slopes.mapv(beyond).sum(), tail, tail * (1.0 - tail)),
    ] {
        let drawn = drawn / slopes.len() as f64;
        let off = (drawn - exact).abs() / (spread / sample.ess).sqrt();
        assert!(off < 5.0, "{what}: {drawn} in the draws, {exact} in the posterior, {off} errors");
    }
}

/// A covariate in base pairs has coefficients of about 1e-9. Five standard errors above its limit
/// such a coefficient is free, and one that the data put three below it is on it, as in any other
/// unit. The error of the slope is 0.05, and what is left of it on the limit has no more digits than
/// a penalty without a limit gives it.
#[test]
fn the_units_of_a_covariate_do_not_decide_whether_its_limit_holds() {
    let along: Vec<f64> = (0..40).map(|i| (3.0 * i as f64).sin()).collect();
    for (slope, free) in [(0.25, true), (-0.15, false)] {
        let noise = |i: usize| 0.3 * (1.7 * (i * i) as f64).sin();
        let y: Vec<f64> = along.iter().enumerate().map(|(i, x)| 1.0 + slope * x + noise(i)).collect();
        let [plain, large] = [1.0, 1e8].map(|unit| {
            let x: Vec<f64> = along.iter().map(|x| unit * x).collect();
            let fit = fit("linear(x, min=0)", &dataset(&[("x", &x), ("y", &y)])).fit;
            let error = fit.beta_standard_errors_corrected().expect("corrected standard errors")[1];
            let freedom = fit.edf_total().expect("the degrees of freedom");
            [freedom, unit * fit.beta[1], unit * error]
        });
        assert_eq!(plain[0] > 1.5, free, "slope {slope}: {} degrees of freedom", plain[0]);
        for (plain, large) in plain.into_iter().zip(large) {
            assert!((large - plain).abs() < 1e-4, "slope {slope}: {large} in base pairs, not {plain}");
        }
    }
}

/// The same beside a surface, whose length scale is searched on other designs than the first.
#[test]
fn the_units_of_a_bounded_covariate_leave_the_surface_beside_it_alone() {
    let mut rng = TestRng::new(0x5EED_4567);
    let [x, z, w] = [(); 3].map(|()| (0..90).map(|_| rng.normal()).collect::<Vec<f64>>());
    let y: Vec<f64> = (0..90)
        .map(|i| 1.0 + 0.3 * x[i] + (1.5 * z[i]).sin() * w[i] + 0.2 * rng.normal())
        .collect();
    let [plain, large] = [1.0, 1e8].map(|unit| {
        let x: Vec<f64> = x.iter().map(|x| unit * x).collect();
        let data = dataset(&[("x", &x), ("z", &z), ("w", &w), ("y", &y)]);
        let fit = fit("linear(x, min=0) + matern(z, w)", &data).fit;
        let freedom = fit.edf_total().expect("the degrees of freedom");
        [unit * fit.beta[1], freedom, fit.reml_score().expect("the criterion")]
    });
    let gaps = plain.into_iter().zip(large).map(|(plain, large)| (large - plain).abs());
    assert!(gaps.into_iter().all(|gap| gap < 1e-3), "{large:?} in large units, not {plain:?}");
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

/// What is left of the gradient at the optimum grows with the rows and with the response: 5.8e-5
/// on 400 rows, 0.22 on 1,500 rows of a response a thousand times larger. A limit of 5e-6 on it
/// refused both (#989).
#[test]
fn a_limit_beside_a_free_slope_holds_at_every_size_of_the_response_989() {
    for (rows, size) in [(400, 1.0), (1500, 1000.0)] {
        // Scattered points. The least-squares slope of the wave is negative.
        let [x, z] = [(5.0_f64.sqrt() - 1.0) / 2.0, 2.0_f64.sqrt()]
            .map(|step| (1..=rows).map(|k| (f64::from(k) * step).fract()).collect::<Vec<f64>>());
        let y: Vec<f64> =
            x.iter().zip(&z).map(|(x, z)| size * ((TAU * x).sin() + 0.5 * z)).collect();
        let fit = fit("nonnegative(x) + z", &dataset(&[("x", &x), ("z", &z), ("y", &y)])).fit;
        let geometry = fit.geometry.as_ref().expect("a geometry");
        let posterior = geometry.constrained_posterior.as_ref().expect("the truncated law");
        let [mode, held, free] =
            [posterior.mode[1], fit.beta[1], fit.beta[2]].map(|slope| slope / size);
        assert!(mode.abs() <= 1e-8, "{rows} rows: the mode is {mode}, not 0");
        // The mean of what the limit leaves of the law.
        assert!(0.0 < held && held < 0.05, "{rows} rows: the slope at its limit is {held}");
        assert!((free - 0.5).abs() < 0.05, "{rows} rows: the free slope is {free}, not 0.5");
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
