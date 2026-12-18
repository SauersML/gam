//! The p-values a summary reports for its terms: uniform when the term does
//! nothing, small when it does something. A test that rejects too rarely fails
//! as much as one that rejects too often.

use crate::common::{config, dataset, fit_standard};
use csv::StringRecord;
use gam::data::EncodedDataset;
use gam::families::multinomial::{
    MultinomialFitRequest, MultinomialSmoothContrast, fit_penalized_multinomial_formula,
};
use gam::parallel::install;
use gam::terms::inference::smooth_score_test::SmoothTestResult;
use gam::test_support::calibration::CalibrationRng;
use gam::test_support::rng::Distributions;
use gam::{
    FitConfig, FitResult, StandardFitResult, encode_recordswith_inferred_schema, fit_from_formula,
    init_parallelism,
};
use gam_math::probability::student_t_two_sided_probability;
use gam_math::special::logistic;
use gam_solve::estimate::{
    ParametricTest, SmoothTermSummary, SummaryBlockOffset, parametric_term_summary_rows,
    smooth_term_summary_rows,
};
use ndarray::{Array1, Array2, Axis};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Beta, Distribution, Gamma, Normal, Poisson, Uniform};
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use std::f64::consts::TAU;

const ALPHAS: [f64; 3] = [0.10, 0.05, 0.01];

fn rejection_rate(p_values: &[f64], alpha: f64) -> f64 {
    p_values.iter().filter(|&&p| p <= alpha).count() as f64 / p_values.len() as f64
}

fn standard_error(alpha: f64, n: usize) -> f64 {
    (alpha * (1.0 - alpha) / n as f64).sqrt()
}

/// The largest distance between the distribution of `values` and U(0, 1), and
/// its p-value from the Kolmogorov law.
fn uniformity(values: &[f64]) -> (f64, f64) {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let m = sorted.len() as f64;
    let gap = |(i, &p): (usize, &f64)| ((i as f64 + 1.0) / m - p).max(p - i as f64 / m);
    let distance = sorted.iter().enumerate().map(gap).fold(0.0, f64::max);
    let term = |k: i32| {
        let size = (-2.0 * f64::from(k * k) * m * distance * distance).exp();
        if k % 2 == 1 { size } else { -size }
    };
    (distance, (2.0 * (1..=100).map(term).sum::<f64>()).clamp(0.0, 1.0))
}

/// Hold the rejection rate at each level to three Monte-Carlo standard errors, which
/// an exact test leaves in 0.3 % of all samples, and the whole sample to a
/// Kolmogorov–Smirnov test at `level`.
fn assert_uniform(what: &str, p_values: &[f64], level: f64) {
    let mut failures = Vec::new();
    for alpha in ALPHAS {
        let rate = rejection_rate(p_values, alpha);
        let band = 3.0 * standard_error(alpha, p_values.len());
        if (rate - alpha).abs() > band {
            failures.push(format!("rejects {rate:.4} at level {alpha}, allowed ± {band:.4}"));
        }
    }
    let (distance, p) = uniformity(p_values);
    if p < level {
        failures.push(format!("distance {distance:.4} from uniform, p = {p:.2e}"));
    }
    assert!(failures.is_empty(), "{what}:\n{}", failures.join("\n"));
}

/// `value` for each replication, on gam's own workers. A fit runs on the thread that asks for it when
/// that is a worker, and a worker that waits takes up the next fit: the 2 MiB of rayon's own workers
/// overflowed.
fn replicate<T: Send>(n: u64, value: impl Fn(u64) -> T + Send + Sync) -> Vec<T> {
    init_parallelism();
    install(|| (0..n).into_par_iter().map(value).collect())
}

/// The effect must be found in more than a null test's 40 fits could.
fn assert_power(what: &str, p_value: impl Fn(u64) -> f64 + Send + Sync) {
    let power = rejection_rate(&replicate(40, p_value), 0.05);
    let null = 0.05 + 2.0 * standard_error(0.05, 40);
    assert!(power > null, "{what}: found in {power} of the fits, not above {null}");
}

fn assert_probability(what: &str, p: f64) -> f64 {
    assert!((0.0..=1.0).contains(&p), "{what}: p-value {p}");
    p
}

fn columns<const K: usize>(names: [&str; K], rows: &[[f64; K]]) -> EncodedDataset {
    let columns: Vec<Vec<f64>> =
        (0..K).map(|j| rows.iter().map(|row| row[j]).collect()).collect();
    let named: Vec<(&str, &[f64])> =
        names.into_iter().zip(columns.iter().map(Vec::as_slice)).collect();
    dataset(&named)
}

fn unit(rng: &mut StdRng) -> f64 {
    Uniform::new(0.0, 1.0).expect("uniform").sample(rng)
}

fn normal(sd: f64, rng: &mut StdRng) -> f64 {
    Normal::new(0.0, sd).expect("normal").sample(rng)
}

fn gamma(shape: f64, mean: f64, rng: &mut StdRng) -> f64 {
    Gamma::new(shape, mean / shape).expect("gamma").sample(rng)
}

fn poisson(mean: f64, rng: &mut StdRng) -> f64 {
    Poisson::new(mean).expect("poisson").sample(rng)
}

fn bernoulli(p: f64, rng: &mut StdRng) -> f64 {
    if unit(rng) < p { 1.0 } else { 0.0 }
}

/// `s(x2)` in `y ~ s(x1) + s(x2)`, with `y` drawn from the signal of `x1` alone.
/// The family changes the working weights, the scale and the reference law of the
/// score test.
fn assert_null_smooth_is_uniform(family: &str, index: u64, draw: fn(f64, &mut StdRng) -> f64) {
    const FITS: u64 = 200;
    let p_value = |rep: u64| {
        let mut rng = StdRng::seed_from_u64(0x5A17_3051_0000 + 1_000_000 * index + rep);
        let rows: Vec<[f64; 3]> = (0..200)
            .map(|_| {
                let (x1, x2) = (unit(&mut rng), unit(&mut rng));
                [x1, x2, draw((TAU * x1).sin(), &mut rng)]
            })
            .collect();
        let data = columns(["x1", "x2", "y"], &rows);
        let fit = match fit_from_formula("y ~ s(x1) + s(x2)", &data, &config(family)) {
            Ok(FitResult::Standard(fit)) => fit,
            Ok(_) => panic!("{family} {rep}: not the standard fit"),
            Err(error) => return Err(format!("{error:?}")),
        };
        let rows = smooth_term_summary_rows(&fit.design, &fit.fit, SummaryBlockOffset::default());
        let row = rows.iter().find(|row| row.name.contains("x2")).expect("row of the null term");
        let (edf, ref_df) = (row.edf, row.ref_df);
        assert!(ref_df >= 1.0 && ref_df.is_finite(), "{family} {rep}: {ref_df} df at edf {edf}");
        Ok(assert_probability(family, row.pvalue.expect("p-value")))
    };
    let (p_values, refused): (Vec<_>, Vec<_>) =
        replicate(FITS, p_value).into_iter().partition(Result::is_ok);
    // A refused fit has no p-value. Many of them would leave a selected sample.
    assert!(20 * refused.len() as u64 <= FITS, "{family}: {} refused, {refused:?}", refused.len());
    let p_values: Vec<f64> = p_values.into_iter().flatten().collect();
    assert_uniform(family, &p_values, 0.001);
}

/// The two smooths have the same row in both tables.
fn assert_same_table(what: &str, fits: [&StandardFitResult; 2], tolerance: f64) {
    let [one, other] = fits
        .map(|fit| smooth_term_summary_rows(&fit.design, &fit.fit, SummaryBlockOffset::default()));
    assert_eq!([one.len(), other.len()], [2; 2], "{what}");
    for (one, other) in one.iter().zip(&other) {
        let [a, b] = [one, other].map(|row| {
            let (Some(statistic), Some(p)) = (row.chi_sq, row.pvalue) else {
                panic!("{what}, {}: no test, {:?}", row.name, row.pvalue_unavailable);
            };
            // The size of a small p-value is that of its logarithm: its relative error grows with
            // the statistic.
            [row.edf, row.ref_df, statistic, p.max(f64::MIN_POSITIVE).ln()]
        });
        for (a, b) in a.into_iter().zip(b) {
            let gap = (a - b).abs();
            assert!(gap <= tolerance * b.abs() + 1e-12, "{what}, {}: {a} and {b}", one.name);
        }
    }
}

#[test]
fn the_unit_of_the_response_does_not_change_the_table() {
    let mut rng = StdRng::seed_from_u64(42);
    let mut draw = || {
        let (x1, x2) = (unit(&mut rng), unit(&mut rng));
        [x1, x2, (6.0 * x1).sin() + 0.4 * x2 + normal(0.5, &mut rng)]
    };
    let rows: Vec<[f64; 3]> = (0..500).map(|_| draw()).collect();
    let [one, large, small] = [1.0, 1e6, 1e-6].map(|unit| {
        let rows: Vec<[f64; 3]> = rows.iter().map(|&[x1, x2, y]| [x1, x2, unit * y]).collect();
        let data = columns(["x1", "x2", "y"], &rows);
        fit_standard("y ~ s(x1) + s(x2)", &data, &config("gaussian"))
    });
    assert_same_table("1e6 y", [&large, &one], 1e-3);
    assert_same_table("1e-6 y", [&small, &one], 1e-3);
}

/// The weights move the centers of the smooths, and no number of the table may depend on them.
#[test]
fn a_weight_and_equal_rows_give_the_same_table() {
    for family in ["poisson", "binomial"] {
        let mut rng = StdRng::seed_from_u64(3031);
        let (mut weighted, mut single) = (Vec::new(), Vec::new());
        for i in 0..150 {
            let copies = 1 + i % 3;
            let (x1, x2) = (unit(&mut rng), unit(&mut rng));
            let eta = 0.8 * (TAU * x1).sin() + 0.4 * (TAU * x2).cos();
            let y: Vec<f64> = if family == "poisson" {
                vec![poisson(eta.exp(), &mut rng); copies]
            } else {
                (0..copies).map(|_| bernoulli(logistic(eta), &mut rng)).collect()
            };
            let mean = y.iter().sum::<f64>() / copies as f64;
            weighted.push([x1, x2, mean, copies as f64]);
            single.extend(y.into_iter().map(|y| [x1, x2, y]));
        }
        let with_weights = FitConfig { weight_column: Some("w".to_string()), ..config(family) };
        let [one, other] = [
            (columns(["x1", "x2", "y", "w"], &weighted), with_weights),
            (columns(["x1", "x2", "y"], &single), config(family)),
        ]
        .map(|(data, config)| fit_standard("y ~ s(x1) + s(x2)", &data, &config));
        // The test of one smooth reads the strengths of the other, and each search ends within its
        // own accuracy of the same optimum. No number may differ by more than the strengths do.
        let strengths = one.fit.lambdas.iter().zip(&other.fit.lambdas);
        let apart = strengths.map(|(a, b)| (a / b).ln().abs()).fold(0.0, f64::max);
        assert!(apart < 5e-3, "{family}: the strengths are {apart:.1e} apart");
        assert_same_table(family, [&one, &other], apart.max(1e-5));
    }
}

#[test]
fn gaussian_null_smooth_wald_size_is_within_monte_carlo_error() {
    assert_null_smooth_is_uniform("gaussian", 0, |f, rng| f + normal(0.5, rng));
}

#[test]
fn poisson_null_smooth_wald_size_is_within_monte_carlo_error() {
    assert_null_smooth_is_uniform("poisson", 1, |f, rng| poisson((0.5 + 0.5 * f).exp(), rng));
}

#[test]
fn binomial_null_smooth_wald_size_is_within_monte_carlo_error() {
    assert_null_smooth_is_uniform("binomial", 2, |f, rng| bernoulli(logistic(f), rng));
}

#[test]
fn gamma_null_smooth_wald_size_is_within_monte_carlo_error() {
    assert_null_smooth_is_uniform("gamma", 3, |f, rng| gamma(3.0, (1.0 + 0.5 * f).exp(), rng));
}

#[test]
fn negative_binomial_null_smooth_wald_size_is_within_monte_carlo_error() {
    assert_null_smooth_is_uniform("negative-binomial", 4, |f, rng| {
        let rate = gamma(2.0, (1.0 + 0.5 * f).exp(), rng);
        poisson(rate.max(1e-12), rng)
    });
}

/// Dispersion 1 and power 1.5: a Poisson number of jumps, each Gamma of shape 1.
#[test]
fn tweedie_null_smooth_wald_size_is_within_monte_carlo_error() {
    assert_null_smooth_is_uniform("tweedie(p=1.5)", 5, |f, rng| {
        let root = (0.25 + 0.25 * f).exp();
        let jumps = poisson(2.0 * root, rng);
        if jumps > 0.0 { gamma(jumps, 0.5 * root * jumps, rng) } else { 0.0 }
    });
}

#[test]
fn beta_null_smooth_wald_size_is_within_monte_carlo_error() {
    assert_null_smooth_is_uniform("beta", 6, |f, rng| {
        let mean = logistic(0.5 * f);
        let y = Beta::new(10.0 * mean, 10.0 * (1.0 - mean)).expect("beta").sample(rng);
        y.clamp(1e-6, 1.0 - 1e-6)
    });
}

/// The rows of the mean's terms in a fit of either kind.
fn mean_rows(what: &str, fit: &FitResult) -> Vec<SmoothTermSummary> {
    let (design, fit) = match fit {
        FitResult::GaussianLocationScale(fit) => (&fit.fit.mean_design, &fit.fit.fit),
        FitResult::Standard(fit) => (&fit.design, &fit.fit),
        _ => panic!("{what}: unexpected kind of fit"),
    };
    smooth_term_summary_rows(design, fit, SummaryBlockOffset::default())
}

/// `s(x2)`, which has no effect, in one formula of a fit whose mean and noise follow `x1`. The observed
/// curvature of mean and log σ need not be a covariance without its penalties; the expected
/// information always is one.
fn assert_null_smooth_of_a_location_scale_fit_is_uniform(mean: &str, noise: &str, tested: usize) {
    let p_value = |rep: u64| {
        let what = format!("{mean}, noise {noise}, {rep}");
        let mut rng = StdRng::seed_from_u64(0x5A17_3051_0000 + 7_000_000 + rep);
        let rows: Vec<[f64; 3]> = (0..200)
            .map(|_| {
                let (x1, x2) = (unit(&mut rng), unit(&mut rng));
                [x1, x2, (TAU * x1).sin() + normal(0.3 * x1.exp(), &mut rng)]
            })
            .collect();
        let config = FitConfig { noise_formula: Some(noise.to_string()), ..config("gaussian") };
        let data = columns(["x1", "x2", "y"], &rows);
        let fit = match fit_from_formula(mean, &data, &config) {
            Ok(FitResult::GaussianLocationScale(fit)) => fit.fit,
            Ok(_) => panic!("{what}: not the location-scale fit"),
            Err(error) => panic!("{what}: {error:?}"),
        };
        let in_noise = SummaryBlockOffset {
            coefficients: fit.mean_design.design.ncols(),
            penalties: fit.mean_design.penalties.len(),
        };
        let blocks = [(&fit.mean_design, SummaryBlockOffset::default()), (&fit.noise_design, in_noise)];
        let (design, offset) = blocks[tested];
        let rows = smooth_term_summary_rows(design, &fit.fit, offset);
        let row = rows.iter().find(|row| row.name.contains("x2")).expect("row of the null term");
        let reason = row.pvalue_unavailable.map(|reason| reason.label());
        let p = row.pvalue.unwrap_or_else(|| panic!("{what}: no p-value, {reason:?}"));
        assert_probability(&what, p)
    };
    assert_uniform(&format!("{mean}, noise {noise}"), &replicate(400, p_value), 0.001);
}

#[test]
fn gaussian_location_scale_null_smooth_size_is_within_monte_carlo_error() {
    assert_null_smooth_of_a_location_scale_fit_is_uniform("y ~ s(x1) + s(x2)", "s(x1)", 0);
}

#[test]
fn gaussian_null_smooth_of_the_noise_size_is_within_monte_carlo_error() {
    assert_null_smooth_of_a_location_scale_fit_is_uniform("y ~ s(x1)", "s(x1) + s(x2)", 1);
}

/// A group effect in `y ~ s(x1) + group(g)`. No effect puts its variance on the
/// boundary of its range, where a Wald or likelihood-ratio test is not
/// calibrated; the row has the score test of that variance.
struct GroupCase {
    family: &'static str,
    noise_formula: Option<&'static str>,
    index: u64,
    draw: fn(f64, f64, &mut StdRng) -> f64,
}

const GROUP_CASES: [GroupCase; 4] = [
    GroupCase {
        family: "gaussian",
        noise_formula: None,
        index: 0,
        draw: |eta, _, rng| eta + normal(0.5, rng),
    },
    GroupCase {
        family: "binomial",
        noise_formula: None,
        index: 1,
        draw: |eta, _, rng| bernoulli(logistic(eta), rng),
    },
    GroupCase {
        family: "poisson",
        noise_formula: None,
        index: 2,
        draw: |eta, _, rng| poisson((0.3 + 0.5 * eta).exp(), rng),
    },
    GroupCase {
        family: "gaussian",
        noise_formula: Some("s(x1)"),
        index: 3,
        draw: |eta, x1, rng| eta + normal(0.3 * x1.exp(), rng),
    },
];

impl GroupCase {
    /// The p-value of 20 groups of unequal size whose effects have spread `sd`.
    fn p_value(&self, rep: u64, sd: f64) -> f64 {
        const GROUPS: usize = 20;
        let what = format!("{} with noise formula {:?}, {rep}", self.family, self.noise_formula);
        let mut rng = StdRng::seed_from_u64(0x2E_5EED_0000 + 1_000_000 * self.index + rep);
        let mut effects = [0.0; GROUPS];
        if sd > 0.0 {
            effects = effects.map(|_| normal(sd, &mut rng));
        }
        let rows: Vec<[f64; 3]> = (0..200)
            .map(|row| {
                let (x1, share) = (unit(&mut rng), unit(&mut rng));
                let drawn = ((share * share * GROUPS as f64) as usize).min(GROUPS - 1);
                let group = if row < GROUPS { row } else { drawn };
                let eta = (TAU * x1).sin() + effects[group];
                [x1, group as f64, (self.draw)(eta, x1, &mut rng)]
            })
            .collect();
        let noise_formula = self.noise_formula.map(str::to_string);
        let config = FitConfig { noise_formula, ..config(self.family) };
        let data = columns(["x1", "g", "y"], &rows);
        let fit = fit_from_formula("y ~ s(x1) + group(g)", &data, &config)
            .unwrap_or_else(|error| panic!("{what}: {error:?}"));
        let location_scale = matches!(fit, FitResult::GaussianLocationScale(_));
        assert_eq!(location_scale, self.noise_formula.is_some(), "{what}");
        let rows = mean_rows(&what, &fit);
        let row = rows.iter().find(|row| row.name == "g").expect("row of the group term");
        let ref_df = row.ref_df;
        assert!(ref_df > 0.0 && ref_df <= GROUPS as f64, "{what}: {ref_df} df");
        let reason = row.pvalue_unavailable.map(|reason| reason.label());
        let p = row.pvalue.unwrap_or_else(|| panic!("{what}: no p-value, {reason:?}"));
        assert_probability(&what, p)
    }

    fn assert_uniform(&self) {
        let p_values = replicate(600, |rep| self.p_value(rep, 0.0));
        assert_uniform(self.family, &p_values, 0.001);
    }
}

#[test]
fn gaussian_null_random_effect_size_is_within_monte_carlo_error() {
    GROUP_CASES[0].assert_uniform();
}

#[test]
fn binomial_null_random_effect_size_is_within_monte_carlo_error() {
    GROUP_CASES[1].assert_uniform();
}

#[test]
fn poisson_null_random_effect_size_is_within_monte_carlo_error() {
    GROUP_CASES[2].assert_uniform();
}

#[test]
fn gaussian_location_scale_null_random_effect_size_is_within_monte_carlo_error() {
    GROUP_CASES[3].assert_uniform();
}

#[test]
fn a_real_group_effect_is_detected() {
    for case in &GROUP_CASES {
        assert_power(case.family, |rep| case.p_value(rep, 1.0));
    }
}

/// `x2` in `y ~ s(x1) + x2`. A linear term has a ridge of its own, and under the
/// null that ridge often shrinks both the slope and its standard error to
/// nothing, so a Wald test gave p = 1 (#3573). The row has the score test.
struct LinearCase {
    family: &'static str,
    index: u64,
    draw: fn(f64, &mut StdRng) -> f64,
}

const LINEAR_CASES: [LinearCase; 3] = [
    LinearCase { family: "gaussian", index: 0, draw: |eta, rng| eta + normal(0.5, rng) },
    LinearCase { family: "binomial", index: 1, draw: |eta, rng| bernoulli(logistic(eta), rng) },
    LinearCase {
        family: "poisson",
        index: 2,
        draw: |eta, rng| poisson((0.3 + 0.5 * eta).exp(), rng),
    },
];

impl LinearCase {
    fn fit(&self, formula: &str, rep: u64, slope: f64) -> (StandardFitResult, Array1<f64>) {
        let mut rng = StdRng::seed_from_u64(0x35_73_0000 + 1_000_000 * self.index + rep);
        let rows: Vec<[f64; 3]> = (0..200)
            .map(|_| {
                let (x1, x2) = (unit(&mut rng), normal(1.0, &mut rng));
                [x1, x2, (self.draw)((TAU * x1).sin() + slope * x2, &mut rng)]
            })
            .collect();
        let data = columns(["x1", "x2", "y"], &rows);
        let fit = fit_standard(formula, &data, &config(self.family));
        (fit, rows.iter().map(|row| row[2]).collect())
    }

    /// The statistic and p-value of the slope.
    fn row(&self, fit: &StandardFitResult) -> (f64, f64) {
        let offset = SummaryBlockOffset::default();
        let rows = parametric_term_summary_rows(&fit.design, &fit.resolvedspec, &fit.fit, offset);
        let row = rows.iter().find(|row| row.name == "x2").expect("row of the linear term");
        assert_eq!(row.test, ParametricTest::VarianceComponentScore, "{}", self.family);
        let reason = row.pvalue_unavailable.map(|reason| reason.label());
        let p = row.pvalue.unwrap_or_else(|| panic!("{}: no p-value, {reason:?}", self.family));
        (row.statistic.expect("statistic"), assert_probability(self.family, p))
    }

    fn p_value(&self, rep: u64, slope: f64) -> f64 {
        self.row(&self.fit("y ~ s(x1) + x2", rep, slope).0).1
    }

    fn assert_uniform(&self) {
        let p_values = replicate(600, |rep| self.p_value(rep, 0.0));
        assert_uniform(self.family, &p_values, 0.001);
    }
}

#[test]
fn gaussian_null_ridged_linear_term_size_is_within_monte_carlo_error() {
    LINEAR_CASES[0].assert_uniform();
}

#[test]
fn binomial_null_ridged_linear_term_size_is_within_monte_carlo_error() {
    LINEAR_CASES[1].assert_uniform();
}

#[test]
fn poisson_null_ridged_linear_term_size_is_within_monte_carlo_error() {
    LINEAR_CASES[2].assert_uniform();
}

#[test]
fn a_real_ridged_linear_slope_is_detected() {
    for case in &LINEAR_CASES {
        assert_power(case.family, |rep| case.p_value(rep, 0.3));
    }
}

/// `w` follows `z`, and `y` is a wave of `z` plus `slope·w`. All groups share the wave, which no term
/// says, or each has its own, of a random size and phase.
#[derive(Clone, Copy)]
enum Wave {
    Shared,
    Own,
}

fn beside_random_curves(formula: &str, wave: Wave, rep: u64, slope: f64) -> StandardFitResult {
    let mut rng = StdRng::seed_from_u64(0xF5_0000 + rep);
    let waves: Vec<(f64, f64)> = (0..5)
        .map(|_| match wave {
            Wave::Shared => (1.0, 0.0),
            Wave::Own => (normal(1.0, &mut rng), TAU * logistic(1.7 * normal(1.0, &mut rng))),
        })
        .collect();
    let rows = (0..100).map(|i| {
        let (a, b) = (normal(1.0, &mut rng), normal(1.0, &mut rng));
        let (z, w, group) = (logistic(1.7 * a), 0.95 * a + 0.3 * b, i % 5);
        let (size, phase) = waves[group];
        let y = size * (3.0 * TAU * z + phase).sin() + slope * w + normal(0.3, &mut rng);
        let [z, w, arm, y] = [z, w, (group % 2) as f64, y].map(|value| value.to_string());
        StringRecord::from(vec![z, w, format!("g{group}"), arm, y])
    });
    let headers = ["z", "w", "g", "arm", "y"].map(String::from).to_vec();
    let data = encode_recordswith_inferred_schema(headers, rows.collect()).expect("encode");
    fit_standard(formula, &data, &config("gaussian"))
}

fn slope_row(fit: &StandardFitResult, name: &str) -> f64 {
    let offset = SummaryBlockOffset::default();
    let rows = parametric_term_summary_rows(&fit.design, &fit.resolvedspec, &fit.fit, offset);
    let row = rows.iter().find(|row| row.name == name).expect("row of the slope");
    let reason = row.pvalue_unavailable.map(|reason| reason.label());
    row.pvalue.unwrap_or_else(|| panic!("{name}: no p-value, {reason:?}"))
}

/// Random curves are draws around zero, and a curve that all of them share is none. It went into
/// `w`, and about half of such tables had p < 0.05.
#[test]
fn a_curve_that_the_groups_share_is_no_effect_of_another_covariate() {
    assert_no_effect_beside_curves(Wave::Shared);
}

/// Curves that REML smoothed away were in neither the scale of the test nor its priors, and one in
/// ten such tables had p < 0.05.
#[test]
fn curves_of_the_groups_own_are_no_effect_of_another_covariate() {
    assert_no_effect_beside_curves(Wave::Own);
}

fn assert_no_effect_beside_curves(wave: Wave) {
    let p_value = |rep, slope| {
        slope_row(&beside_random_curves("y ~ w + s(z, g, bs=fs)", wave, rep, slope), "w")
    };
    let rate = rejection_rate(&replicate(200, |rep| p_value(rep, 0.0)), 0.05);
    println!("without an effect: {rate} of 200");
    assert!(rate <= 0.05 + 3.0 * standard_error(0.05, 200), "p < 0.05 in {rate} of the tables");
    assert_power("w", |rep| p_value(rep, 0.5));
}

/// Groups without curves of their own have a penalty of `e^20` and more on them. The data's curvature,
/// read off as a difference from the Hessian, was rounding beside it, and where `s(z)` repeats the
/// average of the curves its sign was all that was left. These tables had no p-value.
#[test]
fn a_huge_penalty_on_the_curves_leaves_the_slope_its_p_value() {
    for rep in [64, 163, 165, 307, 516, 569] {
        let fit = beside_random_curves("y ~ w + s(z) + s(z, g, bs=fs)", Wave::Shared, rep, 0.5);
        assert_probability("w", slope_row(&fit, "w"));
    }
}

/// A term of the curves' own covariates describes their average, and that stays in its test.
#[test]
fn a_term_of_the_curves_own_covariate_keeps_their_average() {
    let fit = beside_random_curves("y ~ s(z) + s(z, g, bs=fs)", Wave::Shared, 0, 0.0);
    let rows = smooth_term_summary_rows(&fit.design, &fit.fit, SummaryBlockOffset::default());
    let shared = rows.iter().find(|row| row.name == "s(z)").expect("row of s(z)");
    assert!(shared.pvalue.expect("p-value") < 1e-4, "{:?}", shared.pvalue);
    let fit = beside_random_curves("y ~ arm + s(z, g, bs=fs, by=arm)", Wave::Shared, 0, 0.0);
    assert_probability("arm", slope_row(&fit, "arm"));
}

/// What `basis`, which is orthonormal, leaves of `column`. The second pass keeps
/// it orthogonal to rounding.
fn residual(basis: &[Array1<f64>], column: &Array1<f64>) -> Array1<f64> {
    let mut left = column.clone();
    for q in basis.iter().chain(basis) {
        let along = q.dot(&left);
        left.scaled_add(-along, q);
    }
    left
}

/// The t statistic and residual df of column `tested` in the least-squares fit of
/// `y` on `x`.
fn partial_t(x: &Array2<f64>, y: &Array1<f64>, tested: usize) -> (f64, f64) {
    let norm = |v: &Array1<f64>| v.dot(v).sqrt();
    let mut basis: Vec<Array1<f64>> = Vec::new();
    for (_, column) in x.axis_iter(Axis(1)).enumerate().filter(|(j, _)| *j != tested) {
        let column = column.to_owned();
        let left = residual(&basis, &column);
        let size = norm(&left);
        // Only rounding is left of a column that the others span.
        if size > (x.nrows() as f64).sqrt() * f64::EPSILON * norm(&column) {
            basis.push(left / size);
        }
    }
    let left = residual(&basis, &x.column(tested).to_owned());
    let direction = &left / norm(&left);
    let along = direction.dot(y);
    basis.push(direction);
    let df = (x.nrows() - basis.len()) as f64;
    (along / (norm(&residual(&basis, y)) / df.sqrt()), df)
}

/// For a Gaussian response the score test of one slope is exactly the partial t
/// test of the same regression without penalties, beside a smooth with no more columns than the
/// size it would start at: two free functions and the cube root of 200 rows.
#[test]
fn gaussian_ridged_linear_score_test_is_the_unpenalized_partial_f_test() {
    // Both are orthogonal projections of a design conditioned below 1e6.
    const TOLERANCE: f64 = 1e-8;
    init_parallelism();
    for (rep, slope) in (0..5).flat_map(|rep| [(rep, 0.0), (rep, 0.15)]) {
        let (fit, y) = LINEAR_CASES[0].fit("y ~ s(x1, k=8) + x2", rep, slope);
        let (statistic, p) = LINEAR_CASES[0].row(&fit);
        let mut ranges = fit.design.linear_ranges.iter();
        let (_, range) = ranges.find(|(name, _)| name == "x2").expect("x2 columns");
        let (t, df) = partial_t(&fit.design.design.to_dense(), &y, range.start);
        assert!(
            (statistic - t).abs() <= TOLERANCE * t.abs().max(1.0),
            "{rep}, slope {slope}: score {statistic}, partial t {t}"
        );
        let exact = student_t_two_sided_probability(t, df);
        // An error of δ in t moves the tail by at most a factor (1 + t²)δ.
        let tolerance = (1.0 + t * t) * TOLERANCE;
        assert!(
            (p - exact).abs() <= tolerance * exact,
            "{rep}, slope {slope}: p-value {p:e}, exact {exact:e}"
        );
    }
}

/// The three rows of `s(x)` for labels drawn from the log-odds `eta`: the first
/// and second class against the last, and all classes at once. Two classes have
/// one row.
fn multinomial_rows(
    seed: u64,
    labels: &[&str],
    eta: impl Fn(f64) -> Vec<f64>,
) -> Vec<SmoothTestResult> {
    const TERM: &str = "s(x, bs='tps', k=8)";
    let mut rng = CalibrationRng::new(0x3569_0000 ^ seed);
    let rows = (0..300)
        .map(|_| {
            let x = rng.unit();
            let weights: Vec<f64> = eta(x).into_iter().map(f64::exp).collect();
            let mut left = rng.unit() * weights.iter().sum::<f64>();
            let below = weights.iter().position(|weight| {
                left -= weight;
                left < 0.0
            });
            let label = labels[below.unwrap_or(labels.len() - 1)];
            StringRecord::from(vec![x.to_string(), label.to_string()])
        })
        .collect();
    let data = encode_recordswith_inferred_schema(vec!["x".to_string(), "y".to_string()], rows)
        .expect("encode labels");
    let config = FitConfig::default();
    let model = fit_penalized_multinomial_formula(&MultinomialFitRequest {
        init_lambda: 1.0,
        max_iter: usize::MAX,
        tol: 1e-8,
        ..MultinomialFitRequest::new(&data, &format!("y ~ {TERM}"), &config)
    })
    .expect("multinomial fit");
    let mut sorted = labels.to_vec();
    sorted.sort_unstable();
    assert_eq!(model.class_levels, sorted);
    let class = |label: &&str| MultinomialSmoothContrast::Class(label.to_string());
    let mut contrasts: Vec<_> = sorted[..labels.len() - 1].iter().map(class).collect();
    if labels.len() > 2 {
        contrasts.push(MultinomialSmoothContrast::Joint);
    }
    let table = model.smooth_significance().expect("significance table");
    let test = |contrast| {
        let row = table.iter().find(|row| row.contrast == contrast && row.term_label == TERM);
        let row = row.unwrap_or_else(|| panic!("no row for {contrast:?}"));
        row.test.clone().unwrap_or_else(|reason| panic!("{contrast:?}: {}", reason.label()))
    };
    contrasts.into_iter().map(test).collect()
}

/// The p-values of 400 fits, by row.
fn multinomial_p_values(
    seed: u64,
    labels: &[&str],
    eta: impl Fn(f64) -> Vec<f64> + Send + Sync,
) -> Vec<Vec<f64>> {
    let fits = replicate(400, |rep| multinomial_rows(seed ^ rep, labels, &eta));
    (0..fits[0].len()).map(|row| fits.iter().map(|rows| rows[row].p_value).collect()).collect()
}

fn assert_uniform_in_both_tails(what: &str, p_values: &[f64]) {
    assert_uniform(what, p_values, 0.01);
    let flipped: Vec<f64> = p_values.iter().map(|p| 1.0 - p).collect();
    assert_uniform(&format!("{what}, upper tail"), &flipped, 0.01);
}

#[test]
fn multinomial_binary_smooth_score_row_is_two_tailed_calibrated_under_the_null() {
    let rows = multinomial_p_values(0, &["hi", "lo"], |_| vec![0.0; 2]);
    assert_uniform_in_both_tails("two classes", &rows[0]);
}

#[test]
fn multinomial_three_class_smooth_score_rows_are_calibrated_under_the_global_null() {
    let rows = multinomial_p_values(1 << 32, &["a", "b", "c"], |_| vec![0.0; 3]);
    for (what, row) in ["class a", "class b", "all classes"].iter().zip(&rows) {
        assert_uniform_in_both_tails(what, row);
    }
}

/// `x` moves only class `b`, so the row of `a` against `c` is a null, although
/// the penalty couples it to `b`.
#[test]
fn multinomial_class_row_is_calibrated_when_only_another_class_moves() {
    let eta = |x: f64| vec![0.0, 1.5 * (TAU * x).sin(), 0.0];
    let rows = multinomial_p_values(2 << 32, &["a", "b", "c"], eta);
    let power = [1, 2].map(|row| rejection_rate(&rows[row], 0.05));
    assert!(power.iter().all(|&power| power >= 0.5), "class b and joint power {power:?}");
    assert_uniform_in_both_tails("class a", &rows[0]);
}

/// Other names for the same classes make another class the reference. The joint
/// row is a property of the fitted distribution, so it stays.
#[test]
fn multinomial_joint_row_is_invariant_to_the_reference_class() {
    let eta = |x: f64| vec![0.0, 0.375 * (TAU * x).sin(), 0.0];
    let drifts = replicate(8, |rep| {
        let [first, second] = [["a", "b", "c"], ["b", "c", "a"]]
            .map(|labels| multinomial_rows((3 << 32) ^ rep, &labels, eta).remove(2));
        let drift = |a: f64, b: f64| (a - b).abs() / a.abs().max(1.0);
        [drift(first.statistic, second.statistic), drift(first.ref_df, second.ref_df)]
    });
    assert!(drifts.iter().flatten().all(|&drift| drift <= 1e-3), "{drifts:?}");
}
