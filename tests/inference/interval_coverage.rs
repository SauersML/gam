//! Coverage of the intervals a prediction reports, for the mean and for a new
//! observation (#1870, #1871, #1875, #1878, #1891).

use crate::common::coverage::{
    Interval, LEVELS, assert_coverage, between, interior_row, pick, smooth, wave,
};
use crate::common::{
    cli_fit, cli_predict, config, dataset, fit_standard, grid, marginal_slope, read_column,
    saved, write_csv,
};
use csv::StringRecord;
use gam::families::multinomial::{
    MultinomialFitRequest, MultinomialSavedModel, fit_penalized_multinomial_formula,
    predict_multinomial_formula_with_intervals, predict_multinomial_formula_with_intervals_in_mode,
};
use gam::inference::model::FittedModel;
use gam::sample::{SamplingConfig, sample_saved_model};
use gam::test_support::calibration::{CalibrationRng, standard_normal_quantile};
use gam::test_support::rng::Distributions;
use gam::{FitConfig, StandardFitResult, encode_recordswith_inferred_schema};
use gam_math::probability::normal_cdf;
use gam_math::special::logistic;
use gam_inference::predict::partial_effect::{PartialDependenceGrid, partial_effect};
use gam_inference::predict::{
    BandRequest, InferenceCovarianceMode, PosteriorPrediction, PredictOptions, RowTerms,
    predict_gam_posterior, predict_posterior_draws, predict_table,
};
use ndarray::{Array1, array};
use std::f64::consts::TAU;
use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Target {
    Mean,
    NewObservation,
}

/// The prediction at the training rows.
fn predict(fit: &StandardFitResult, bands: BandRequest) -> PosteriorPrediction {
    let design = fit.design.design.clone();
    let offset = Array1::zeros(design.nrows());
    let family = fit.fit.likelihood_family.as_ref().expect("likelihood family");
    let terms = RowTerms::default();
    predict_gam_posterior(design, offset.view(), family, &fit.fit, Some(&bands), terms)
        .expect("prediction")
}

/// The intervals at training row `row`, one for each level.
fn intervals(
    fit: &StandardFitResult,
    row: usize,
    levels: &[f64],
    covariance: InferenceCovarianceMode,
    target: Target,
) -> Vec<Interval> {
    let at_level = |&level: &f64| {
        let observation = target == Target::NewObservation;
        let result = predict(fit, BandRequest { level, covariance, observation });
        if target == Target::Mean {
            let band = result.credible.expect("credible band");
            return Interval { lower: band.lower[row], upper: band.upper[row], claim: level };
        }
        let band = result.observation.expect("predictive interval");
        let claim = band.content.expect("its content")[row];
        Interval { lower: band.lower[row], upper: band.upper[row], claim }
    };
    levels.iter().map(at_level).collect()
}

/// Two smooths, so that each interval adds the errors of both.
fn assert_gaussian_coverage(
    seed: u64,
    design_seed: u64,
    mode: InferenceCovarianceMode,
    target: Target,
) {
    const NOISE: f64 = 0.30;
    let mut design = CalibrationRng::new(design_seed);
    let mut column = || -> Vec<f64> { (0..160).map(|_| design.unit()).collect() };
    let (x1, x2) = (column(), column());
    let inner = |x: f64| 0.1 < x && x < 0.9;
    let interior: Vec<usize> = (0..160).filter(|&i| inner(x1[i]) && inner(x2[i])).collect();
    assert_coverage(&format!("{target:?}, {mode:?} covariance"), seed, 120, |rng| {
        let first = smooth(rng, -1.0..1.0, 0.6..1.4, 0.6..1.4);
        let second = wave(rng, 0.6..1.4, 0.6..1.4);
        let mean: Vec<f64> = x1.iter().zip(&x2).map(|(&a, &b)| first(a) + second(b)).collect();
        let y: Vec<f64> = mean.iter().map(|mean| mean + NOISE * rng.normal()).collect();
        let data = dataset(&[("x1", &x1), ("x2", &x2), ("y", &y)]);
        let fit = fit_standard("y ~ s(x1) + s(x2)", &data, &config("gaussian"));
        let row = interior[pick(rng, interior.len())];
        let intervals = intervals(&fit, row, &LEVELS, mode, target);
        for (interval, level) in intervals.iter().zip(LEVELS) {
            assert!((interval.claim - level).abs() <= 1e-12, "{interval:?} at level {level}");
        }
        let noise = if target == Target::Mean { 0.0 } else { NOISE * rng.normal() };
        (mean[row] + noise, intervals)
    });
}

/// The conditional band ignores that the smoothing parameters are estimated
/// (#1870); the corrected one is what users get (#1871).
#[test]
fn gaussian_mean_band_covers_truth_under_both_covariance_modes() {
    for mode in [
        InferenceCovarianceMode::Conditional,
        InferenceCovarianceMode::SmoothingCorrected,
    ] {
        assert_gaussian_coverage(0x1891_C0_7A_9E_5D, 0x1891_DE_517_C0, mode, Target::Mean);
    }
}

/// Uncertainty that is counted twice shows in the width of a band, not in its coverage: any honest
/// band covers a clear, smooth wave too often. An exact average over all six smoothing parameters
/// of this model together makes the variance of the mean 1.5 times what it is at known ones.
/// Adding the part of every parameter twice would give 2. The limit lies halfway.
#[test]
fn a_corrected_band_counts_each_smoothing_parameter_once() {
    let mut rng = CalibrationRng::new(0x4631_0CE);
    let [mut corrected, mut conditional] = [0.0; 2];
    for _ in 0..40 {
        let mut column = || -> Vec<f64> { (0..200).map(|_| rng.unit()).collect() };
        let (x1, x2, x3) = (column(), column(), column());
        let mean = |(&a, &c): (&f64, &f64)| (TAU * a).sin() + 0.3 * (TAU * c).cos();
        let y: Vec<f64> = x1.iter().zip(&x3).map(|at| mean(at) + rng.normal()).collect();
        let data = dataset(&[("x1", &x1), ("x2", &x2), ("x3", &x3), ("y", &y)]);
        let fit = fit_standard("y ~ s(x1) + s(x2) + s(x3)", &data, &config("gaussian"));
        let squares = |covariance: InferenceCovarianceMode| -> f64 {
            let band = predict(&fit, BandRequest { level: 0.95, covariance, observation: false })
                .credible
                .expect("credible band");
            (&band.upper - &band.lower).mapv(|width| width * width).sum()
        };
        corrected += squares(InferenceCovarianceMode::SmoothingCorrected);
        conditional += squares(InferenceCovarianceMode::Conditional);
    }
    let ratio = corrected / conditional;
    eprintln!("variance of the mean, corrected over conditional: {ratio:.3}");
    assert!((1.0..=1.75).contains(&ratio), "{ratio}");
}

/// Eighty centers in four principal components. The truth is a surface that this smooth can draw,
/// since no band counts what a smooth cannot draw (#2708). A correction that makes the band far too
/// wide helps it to cover, so the width is held too: the uncertainty of the smoothing parameters
/// adds no more variance than there was (#2728).
#[test]
fn the_band_of_a_smooth_of_four_components_covers_its_surface() {
    const ROWS: usize = 2000;
    const FITS: usize = 8;
    let mut rng = CalibrationRng::new(0x2708);
    let components: [Vec<f64>; 4] =
        std::array::from_fn(|_| (0..ROWS).map(|_| rng.normal()).collect());
    let [a, b, c, d] = &components;
    let mut fit_around = |mean: &[f64]| {
        let y: Vec<f64> = mean.iter().map(|mean| mean + 0.3 * rng.normal()).collect();
        let data = dataset(&[("a", a), ("b", b), ("c", c), ("d", d), ("y", &y)]);
        fit_standard("y ~ duchon(a, b, c, d, centers=80)", &data, &config("gaussian"))
    };
    let modes = [InferenceCovarianceMode::Conditional, InferenceCovarianceMode::SmoothingCorrected];
    let predict = |fit: &StandardFitResult, covariance: InferenceCovarianceMode| {
        predict(fit, BandRequest { level: 0.95, covariance, observation: false })
    };

    let curved = |row: usize| {
        let [a, b, c, d] = [a, b, c, d].map(|component| component[row]);
        let bump = (-((a - 0.3).powi(2) + (b + 0.2).powi(2) + c * c + d * d) / 1.3).exp();
        0.55 * a - 0.4 * b + 0.3 * c + 0.2 * d + bump + 0.4 * (0.5 * TAU * a).sin()
    };
    let curved: Vec<f64> = (0..ROWS).map(curved).collect();
    let truth = predict(&fit_around(&curved), modes[0]).mean.to_vec();

    let (mut shares, mut variance) = ([[0.0; FITS]; 2], [0.0; 2]);
    for replicate in 0..FITS {
        let fit = fit_around(&truth);
        for (mode, covariance) in modes.into_iter().enumerate() {
            let band = predict(&fit, covariance).credible.expect("credible band");
            for ((truth, lower), upper) in truth.iter().zip(&band.lower).zip(&band.upper) {
                let holds = (lower..=upper).contains(&truth);
                shares[mode][replicate] += f64::from(holds) / ROWS as f64;
                variance[mode] += (upper - lower).powi(2);
            }
        }
    }
    for (shares, mode) in shares.iter().zip(modes) {
        // The rows of a fit miss together, so the fits say how much of a miss is luck.
        let mean = shares.iter().sum::<f64>() / FITS as f64;
        let spread = shares.iter().map(|share| (share - mean).powi(2)).sum::<f64>();
        let from_fits = (spread / (FITS * (FITS - 1)) as f64).sqrt();
        let error = from_fits.max((0.95 * 0.05 / (FITS * ROWS) as f64).sqrt());
        eprintln!("{mode:?}: a 95 % band holds {mean:.4} of the surface, give or take {error:.4}");
        assert!((mean - 0.95).abs() <= 3.0 * error, "{mode:?}: {mean} within {error}");
    }
    let ratio = variance[1] / variance[0];
    assert!(ratio <= 2.0, "the correction makes the variance {ratio} times what it was");
}

#[test]
fn gaussian_predictive_interval_covers_new_observation_at_nominal() {
    let mode = InferenceCovarianceMode::SmoothingCorrected;
    assert_gaussian_coverage(0x1891_9E_D1_C7_10, 0x1891_DE_517_B1, mode, Target::NewObservation);
}

/// The band of one of three terms, on the scale of the linear predictor. The term is the curve
/// less its mean over the rows. The third term has no effect, and its band may be too wide.
#[test]
fn the_band_of_a_term_covers_its_curve() {
    for (family, seed) in [("gaussian", 0x1891_7E_21), ("binomial", 0x1891_7E_22)] {
        let mut design = CalibrationRng::new(0x1891_DE_7E);
        let mut column = || -> Vec<f64> { (0..250).map(|_| design.unit()).collect() };
        let (x1, x2, x3) = (column(), column(), column());
        let mut missed = 0;
        let interior: Vec<f64> =
            x1.iter().copied().filter(|x| (0.1..0.9).contains(x)).collect();
        assert_coverage(&format!("a term, {family}"), seed, 120, |rng| {
            let first = wave(rng, 0.7..1.6, 0.6..1.4);
            let second = wave(rng, 0.7..1.6, 0.6..1.4);
            let mut respond = |eta: f64| match family {
                "binomial" => bernoulli(logistic(eta), rng),
                _ => eta + rng.normal(),
            };
            let y: Vec<f64> =
                x1.iter().zip(&x2).map(|(&a, &b)| respond(first(a) + second(b))).collect();
            let data = dataset(&[("x1", &x1), ("x2", &x2), ("x3", &x3), ("y", &y)]);
            let model = saved("y ~ s(x1) + s(x2) + s(x3)", &data, &config(family));
            let place = interior[pick(rng, interior.len())];
            let mean = x1.iter().map(|&x| first(x)).sum::<f64>() / x1.len() as f64;
            let interval = |term: &str, claim: f64| {
                let grid = PartialDependenceGrid::Explicit(array![[place]]);
                let effect = partial_effect(&model, term, grid, claim).expect("a band");
                let mode = effect.covariance_source;
                assert!(matches!(mode, InferenceCovarianceMode::SmoothingCorrected), "{mode:?}");
                Interval { lower: effect.bands.lower[0], upper: effect.bands.upper[0], claim }
            };
            let nothing = interval("s(x3)", 0.95);
            missed += usize::from(nothing.lower > 0.0 || nothing.upper < 0.0);
            (first(place) - mean, LEVELS.iter().map(|&claim| interval("s(x1)", claim)).collect())
        });
        // Three standard errors above the 6 that are due.
        assert!(missed <= 13, "{family}: {missed} of 120 bands miss an effect of zero");
    }
}

/// The bands from the covariance and from draws of the coefficients, for one row (#1049).
#[test]
fn the_bands_of_a_marginal_slope_model_cover_the_probability() {
    let mut design = CalibrationRng::new(0x1049);
    let x: Vec<f64> = (0..400).map(|_| design.unit()).collect();
    let z: Vec<f64> = (0..400).map(|_| design.normal()).collect();
    let interior: Vec<usize> = (0..400).filter(|&row| 0.1 < x[row] && x[row] < 0.9).collect();
    let data = |y: &[f64]| dataset(&[("x", &x), ("z", &z), ("y", y)]);
    assert_coverage("marginal slope", 0x1049_C0DE, 80, |rng| {
        let risk = smooth(rng, -0.6..0.3, 0.4..0.8, 0.6..1.2);
        let slope = between(rng, 0.4..0.9);
        let probability = |row: usize| normal_cdf(risk(x[row]) + slope * z[row]);
        let y: Vec<f64> = (0..400).map(|row| bernoulli(probability(row), rng)).collect();
        let data = data(&y);
        let model = saved("y ~ s(x)", &data, &marginal_slope::settings("1"));
        let row = interior[pick(rng, interior.len())];
        let point = dataset(&[("x", &[x[row]]), ("z", &[z[row]])]);

        let from_covariance = |&claim: &f64| {
            let options = PredictOptions { level: Some(claim), ..PredictOptions::default() };
            let band = predict_table(&model, &point, &options).expect("a band");
            let [lower, upper] =
                ["mean_lower", "mean_upper"].map(|end| band.column(end).expect("an end")[0]);
            Interval { lower, upper, claim }
        };

        let headers = model.training_headers.as_ref();
        let config = SamplingConfig { n_samples: 999, seed: 1049 };
        let rows = data.values.view();
        let draws = sample_saved_model(&model, rows, &data.column_map(), headers, &config)
            .expect("draws")
            .samples;
        let drawn = predict_posterior_draws(&model, &point, draws.view()).expect("predictions");
        let mut drawn = drawn.mean.column(0).to_vec();
        drawn.sort_by(f64::total_cmp);
        let from_draws = |&claim: &f64| {
            let outside = ((1.0 - claim) / 2.0 * (drawn.len() + 1) as f64).round() as usize;
            let (lower, upper) = (drawn[outside - 1], drawn[drawn.len() - outside]);
            Interval { lower, upper, claim }
        };
        let bands = LEVELS.iter().map(from_covariance).chain(LEVELS.iter().map(from_draws));
        (probability(row), bands.collect())
    });
}

/// `y ~ s(x)` on a grid, with a mean `inverse_link(eta(x))`.
struct Case {
    family: &'static str,
    target: Target,
    seed: u64,
    rows: usize,
    replications: usize,
    center: Range<f64>,
    amplitude: Range<f64>,
    frequency: Range<f64>,
    inverse_link: fn(f64) -> f64,
    draw: fn(f64, &mut CalibrationRng) -> f64,
    levels: &'static [f64],
}

fn bernoulli(p: f64, rng: &mut CalibrationRng) -> f64 {
    if rng.unit() < p { 1.0 } else { 0.0 }
}

const POISSON: Case = Case {
    family: "poisson",
    target: Target::NewObservation,
    seed: 0x1891_A0_15_50_FF,
    rows: 240,
    replications: 120,
    center: 1.1..2.1,
    amplitude: 0.45..0.9,
    frequency: 0.7..1.4,
    inverse_link: f64::exp,
    draw: |mu, rng| rng.poisson(mu) as f64,
    levels: &LEVELS,
};

impl Case {
    fn assert_coverage(self) {
        let x = grid(self.rows);
        let what = format!("{}, {:?}", self.family, self.target);
        assert_coverage(&what, self.seed, self.replications, |rng| {
            let (center, amplitude) = (self.center.clone(), self.amplitude.clone());
            let eta = smooth(rng, center, amplitude, self.frequency.clone());
            let mean: Vec<f64> = x.iter().map(|&x| (self.inverse_link)(eta(x))).collect();
            let y: Vec<f64> = mean.iter().map(|&mean| (self.draw)(mean, rng)).collect();
            let data = dataset(&[("x", &x), ("y", &y)]);
            let fit = fit_standard("y ~ s(x)", &data, &config(self.family));
            let row = interior_row(rng, self.rows);
            let truth = match self.target {
                Target::Mean => mean[row],
                Target::NewObservation => (self.draw)(mean[row], rng),
            };
            let mode = InferenceCovarianceMode::SmoothingCorrected;
            (truth, intervals(&fit, row, self.levels, mode, self.target))
        });
    }
}

#[test]
fn poisson_glm_mean_band_covers_truth_at_nominal() {
    Case {
        target: Target::Mean,
        seed: 0x1891_B0_15_50_A0,
        rows: 250,
        replications: 150,
        amplitude: 0.4..1.0,
        frequency: 0.7..1.5,
        ..POISSON
    }
    .assert_coverage();
}

#[test]
fn binomial_glm_response_band_covers_truth_at_nominal() {
    Case {
        family: "binomial",
        target: Target::Mean,
        seed: 0x1891_B1_C0DE_A11,
        rows: 250,
        replications: 150,
        center: -0.6..0.6,
        amplitude: 0.7..1.6,
        frequency: 0.7..1.5,
        inverse_link: logistic,
        draw: bernoulli,
        ..POISSON
    }
    .assert_coverage();
}

/// The bounds for a new observation at `places`.
fn bands(model: &FittedModel, places: &[f64], level: f64) -> Vec<[f64; 2]> {
    let options =
        PredictOptions { level: Some(level), observation_interval: true, ..Default::default() };
    let band = predict_table(model, &dataset(&[("x", places)]), &options).expect("a band");
    let [lower, upper] =
        ["observation_lower", "observation_upper"].map(|end| band.column(end).expect("an end"));
    lower.iter().zip(upper).map(|(&lower, &upper)| [lower, upper]).collect()
}

/// A response with this mean at `x` and this precision, which gives it a variance.
struct Skewed {
    family: &'static str,
    noise: Option<&'static str>,
    mean: fn(f64) -> f64,
    precision: fn(f64) -> f64,
    variance: fn(f64, f64) -> f64,
    draw: fn(f64, f64, &mut CalibrationRng) -> f64,
    /// The least share of the observations that must be below a band.
    least: f64,
}

/// A symmetric band holds its level in all, and yet misses too often above and too seldom
/// below (#817, #1193, #1194, #1346). The counts of hits further down cannot show that. So 2,000
/// rows are fitted, and of 40,000 new observations at 200 places at most 3.5 % may be below the
/// 95 % band, and at most 3.5 % above it. Each response is so skewed that the symmetric band around
/// its true mean breaks these limits. Counts and the zeros of a Tweedie response are atoms, so
/// there the share below has no lower limit.
#[test]
fn each_tail_of_a_skewed_response_holds_its_share() {
    let gamma = Skewed {
        family: "gamma",
        noise: None,
        mean: |x| (0.3 + 0.9 * (TAU * x).sin()).exp(),
        precision: |_| 2.0,
        variance: |mu, shape| mu * mu / shape,
        draw: |mu, shape, rng| rng.gamma(shape, mu / shape),
        least: 0.012,
    };
    let noisy = Skewed {
        noise: Some("s(x)"),
        precision: |x| (0.5 + 0.4 * (TAU * x).cos()).exp(),
        ..gamma
    };
    let poisson = Skewed {
        family: "poisson",
        variance: |mu, _| mu,
        draw: |mu, _, rng| rng.poisson(mu) as f64,
        least: 0.0,
        ..gamma
    };
    let negative_binomial = Skewed {
        family: "negative-binomial",
        precision: |_| 1.5,
        variance: |mu, size| mu + mu * mu / size,
        draw: |mu, size, rng| {
            let rate = rng.gamma(size, mu / size);
            rng.poisson(rate) as f64
        },
        ..poisson
    };
    let tweedie = Skewed {
        family: "tweedie(p=1.5)",
        precision: |_| 1.0,
        variance: |mu, precision| mu.powf(1.5) / precision,
        draw: |mu, precision, rng| rng.tweedie(mu, 1.5, 1.0 / precision),
        ..poisson
    };
    let beta = Skewed {
        family: "beta",
        mean: |x| logistic(1.3 * (TAU * x).sin() - 1.6),
        precision: |_| 8.0,
        variance: |mu, precision| mu * (1.0 - mu) / (1.0 + precision),
        draw: |mu, precision, rng| rng.beta(precision * mu, precision * (1.0 - mu)),
        ..gamma
    };
    for case in [gamma, noisy, poisson, negative_binomial, tweedie, beta] {
        let mut rng = CalibrationRng::new(1193);
        let x: Vec<f64> = (0..2000).map(|_| rng.unit()).collect();
        let mut observe = |x: f64| (case.draw)((case.mean)(x), (case.precision)(x), &mut rng);
        let y: Vec<f64> = x.iter().map(|&x| observe(x)).collect();
        let settings = FitConfig {
            noise_formula: case.noise.map(str::to_string),
            ..config(case.family)
        };
        let model = saved("y ~ s(x)", &dataset(&[("x", &x), ("y", &y)]), &settings);
        let places = grid(200);
        let (mut fitted, mut symmetric) = ([0.0; 2], [0.0; 2]);
        for (&x, band) in places.iter().zip(bands(&model, &places, 0.95)) {
            let mu = (case.mean)(x);
            let variance = (case.variance)(mu, (case.precision)(x));
            let half = standard_normal_quantile(0.975) * variance.sqrt();
            for _ in 0..200 {
                let y = observe(x);
                for (shares, [lower, upper]) in
                    [(&mut fitted, band), (&mut symmetric, [mu - half, mu + half])]
                {
                    shares[0] += f64::from(y < lower) / 40_000.0;
                    shares[1] += f64::from(y > upper) / 40_000.0;
                }
            }
        }
        let what = format!("{}, noise {:?}", case.family, case.noise);
        eprintln!("{what}: below and above {fitted:.4?}, symmetric {symmetric:.4?}");
        let holds =
            |shares: [f64; 2]| shares.iter().all(|share| (case.least..=0.035).contains(share));
        assert!(!holds(symmetric), "{what}: a symmetric band passes with {symmetric:?}");
        assert!(holds(fitted), "{what}: the shares below and above are {fitted:?}");
    }
}

/// The power of the mean in the variance sets the width of a band. A fit once took 1.5
/// without a word (#2026), and here that band is much too short where the mean is small.
#[test]
fn a_tweedie_band_has_the_power_it_was_given_2026() {
    let mut rng = CalibrationRng::new(2026);
    let mut draw = |x: f64| rng.tweedie((3.0 * x - 0.5).exp(), 1.1, 0.6);
    let x = grid(2000);
    let y: Vec<f64> = x.iter().map(|&x| draw(x)).collect();
    let data = dataset(&[("x", &x), ("y", &y)]);
    let places: Vec<f64> = grid(50).iter().map(|u| 0.25 * u).collect();
    let mut inside = |family: &str| {
        let model = saved("y ~ s(x)", &data, &config(family));
        let mut hits = 0;
        for (&x, [lower, upper]) in places.iter().zip(bands(&model, &places, 0.9)) {
            hits += (0..400).filter(|_| (lower..=upper).contains(&draw(x))).count();
        }
        hits as f64 / 20_000.0
    };
    let [right, wrong] = [inside("tweedie(p=1.1)"), inside("tweedie(p=1.5)")];
    eprintln!("a 90 % band holds {right:.4} with the true power and {wrong:.4} with 1.5");
    assert!(right >= 0.88, "the band with the true power holds {right}");
    assert!(wrong <= 0.80, "the band with a wrong power holds {wrong}: the data show nothing");
}

// The ends of a discrete band are atoms, so it holds more than its level; it is held to the
// content it reports.

/// Means of 1 to 20, where the counts are coarse.
#[test]
fn poisson_predictive_interval_covers_new_observation_at_nominal() {
    POISSON.assert_coverage();
}

#[test]
fn negative_binomial_predictive_interval_covers_new_observation_at_nominal() {
    Case {
        family: "negative-binomial",
        seed: 0x1891_DB_D1_59_A0,
        center: 1.2..2.1,
        amplitude: 0.4..0.8,
        draw: |mu, rng| {
            let rate = rng.gamma(6.0, mu / 6.0);
            rng.poisson(rate) as f64
        },
        ..POISSON
    }
    .assert_coverage();
}

#[test]
fn gamma_predictive_interval_covers_new_observation_at_nominal() {
    Case {
        family: "gamma",
        seed: 0x1891_6A_33A_C0,
        center: 0.6..1.6,
        amplitude: 0.35..0.7,
        draw: |mu, rng| rng.gamma(4.0, mu / 4.0),
        ..POISSON
    }
    .assert_coverage();
}

/// From level 0.8 up every set here is `{0, 1}`, which cannot miss. At these
/// levels most are a single class, which can.
#[test]
fn binomial_predictive_interval_covers_new_observation_at_nominal() {
    Case {
        family: "binomial",
        seed: 0x1891_B1_00_C0DE,
        center: -0.6..0.6,
        inverse_link: logistic,
        draw: bernoulli,
        levels: &[0.2, 0.35, 0.5],
        ..POISSON
    }
    .assert_coverage();
}

/// A tensor that is smoothed too much loses the curve along `z`, and its band misses the
/// surface (#1373). The curve is slight, so it takes this many counts to see it.
#[test]
fn poisson_tensor_band_covers_the_surface_1373() {
    let mut state = 345_u64.wrapping_mul(2_654_435_761).wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut unit = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 32) as f64 + 1.0) / 2_f64.powi(32)
    };
    let [mut x, mut z, mut y, mut mean] = [const { Vec::new() }; 4];
    for a in grid(75).iter().map(|u| TAU * u) {
        for b in grid(60).iter().map(|u| 2.0 * u - 1.0) {
            let mu = (0.8 + 0.3 * a.sin() + 0.2 * b * b).exp();
            let (mut count, mut product) = (0.0, unit());
            while product > (-mu).exp() {
                product *= unit();
                count += 1.0;
            }
            x.push(a);
            z.push(b);
            y.push(count);
            mean.push(mu);
        }
    }
    let data = dataset(&[("x", &x), ("z", &z), ("y", &y)]);
    let fit = fit_standard("y ~ te(x, z, k=[6, 6])", &data, &config("poisson"));
    let covariance = InferenceCovarianceMode::SmoothingCorrected;
    let result = predict(&fit, BandRequest { level: 0.95, covariance, observation: false });
    let standard_error = result.credible.expect("credible band").standard_error;
    let error = &result.mean - &Array1::from(mean);
    let scaled = &error / &standard_error;
    let n = error.len() as f64;
    let covered = scaled.iter().filter(|z| z.abs() <= 1.96).count() as f64 / n;
    let (miss, spread) = ((error.dot(&error) / n).sqrt(), (scaled.dot(&scaled) / n).sqrt());
    let edf = fit.fit.edf_total().expect("degrees of freedom");
    eprintln!("miss {miss:.4}, covered {covered:.4}, spread {spread:.3}, edf {edf:.2}");
    assert!(standard_error.iter().all(|sd| *sd > 0.0 && sd.is_finite()));
    assert!(covered >= 0.94, "the 95% band holds {covered} of the surface");
    assert!(spread <= 2.0, "the errors are {spread} times their standard errors");
    // The means go from 1.6 to 3.7.
    assert!(miss <= 0.18 * 2.02, "the surface is missed by {miss}");
    assert!((8.5..30.0).contains(&edf), "{edf} degrees of freedom");
}

/// A log-σ smooth that is flattened (#1561) gives intervals that are too short
/// where the noise is large. Only a saved model predicts with a noise formula, so
/// this goes through the CLI, which once left out the standard error (#2148).
#[test]
fn location_scale_predictive_interval_covers_new_observation_at_nominal() {
    let folder = tempfile::tempdir().expect("tempdir");
    let path = |name: &str| folder.path().join(name);
    let (train, model, out) = (path("train.csv"), path("model.gam"), path("predicted.csv"));
    let x = grid(120);
    let z = |level: f64| standard_normal_quantile(0.5 + level / 2.0);
    assert_coverage("location-scale", 0x1891_1_0C5_CA1E, 40, |rng| {
        let mean = smooth(rng, -0.5..0.5, 0.8..1.6, 0.7..1.5);
        let log_sigma = smooth(rng, -1.4..-0.8, 0.4..0.8, 0.7..1.5);
        let observe = |x: f64, rng: &mut CalibrationRng| {
            mean(x) + log_sigma(x).exp() * rng.normal()
        };
        let y: Vec<f64> = x.iter().map(|&x| observe(x, rng)).collect();
        write_csv(&train, &[("x", &x), ("y", &y)]);
        let options = ["--predict-noise", "s(x)", "--family", "gaussian"];
        cli_fit(&train, "y ~ s(x)", &options, &model);
        cli_predict(&model, &train, &["--uncertainty", "--level", "0.95"], &out);

        let row = interior_row(rng, x.len());
        let at = |column: &str| read_column(&out, column)[row];
        let center = at("posterior_mean");
        let width = at("posterior_mean_upper") - at("posterior_mean_lower");
        let sigma = at("noise_scale");
        assert!(sigma > 0.0, "noise scale {sigma}");
        let error = at("posterior_mean_standard_error");
        assert!((width / (2.0 * z(0.95) * error) - 1.0).abs() < 1e-6, "{width} for {error}");
        let spread = error.hypot(sigma);
        let interval = |level: f64| {
            let half = z(level) * spread;
            Interval { lower: center - half, upper: center + half, claim: level }
        };
        (observe(x[row], rng), LEVELS.map(interval).to_vec())
    });
}

/// A two-class fit to 240 labels with a smooth log-odds, and that log-odds.
fn two_class_fit(
    rng: &mut CalibrationRng,
) -> (MultinomialSavedModel, impl Fn(f64) -> f64 + use<>) {
    gam::init_parallelism();
    let eta = smooth(rng, -0.3..0.3, 0.5..1.0, 0.7..1.4);
    let row = |x: f64| {
        let label = if rng.unit() < logistic(eta(x)) { "hi" } else { "lo" };
        StringRecord::from(vec![x.to_string(), label.to_string()])
    };
    let rows = grid(240).into_iter().map(row).collect();
    let data = encode_recordswith_inferred_schema(vec!["x".to_string(), "y".to_string()], rows)
        .expect("encode labels");
    let config = FitConfig::default();
    let model = fit_penalized_multinomial_formula(&MultinomialFitRequest {
        init_lambda: 1.0,
        max_iter: usize::MAX,
        tol: 1e-8,
        ..MultinomialFitRequest::new(&data, "y ~ s(x, bs='tps', k=8)", &config)
    })
    .expect("multinomial fit");
    (model, eta)
}

#[test]
fn multinomial_mean_prediction_interval_covers_true_probability_at_nominal() {
    let x = grid(240);
    assert_coverage("multinomial", 0x1891_A17_1_C0DE, 80, |rng| {
        let (model, eta) = two_class_fit(rng);
        let class = model.class_levels.iter().position(|c| c == "hi").expect("class");
        let x = x[interior_row(rng, x.len())];
        let point = dataset(&[("x", &[x])]);
        let interval = |level: f64| {
            let band = predict_multinomial_formula_with_intervals(&model, &point, level)
                .expect("multinomial intervals");
            let (lower, upper) = (band.mean_lower[[0, class]], band.mean_upper[[0, class]]);
            Interval { lower, upper, claim: level }
        };
        (logistic(eta(x)), LEVELS.map(interval).to_vec())
    });
}

/// A hit count cannot tell a band that carries the uncertainty of the smoothing
/// parameters from one that covers by accident. The corrected band must be wider
/// at most points, contain the conditional one, and be the default (#2612).
#[test]
fn multinomial_conditional_band_is_narrower_than_the_corrected_band() {
    use InferenceCovarianceMode::{Conditional, SmoothingCorrected};
    let (model, _) = two_class_fit(&mut CalibrationRng::new(0x1891_A17_1_C0DE ^ 0x2612));
    assert!(model.smoothing_correction_flat.is_some(), "the fit kept no correction");
    let points = dataset(&[("x", &grid(21))]);
    let band = |mode| {
        predict_multinomial_formula_with_intervals_in_mode(&model, &points, 0.95, mode)
            .expect("multinomial intervals")
    };
    let (conditional, corrected) = (band(Conditional), band(SmoothingCorrected));
    let default = predict_multinomial_formula_with_intervals(&model, &points, 0.95)
        .expect("multinomial intervals");
    assert_eq!(conditional.covariance_source, Conditional);
    assert_eq!(corrected.covariance_source, SmoothingCorrected);
    assert_eq!(default.covariance_source, SmoothingCorrected);

    let mut wider = 0;
    for (at, &narrow) in conditional.standard_error.indexed_iter() {
        let wide = corrected.standard_error[at];
        assert!(wide >= narrow - 1e-15, "{at:?}: {wide} against {narrow}");
        wider += usize::from(wide > narrow);
        let inner = [conditional.mean_lower[at], conditional.mean_upper[at]];
        let outer = [corrected.mean_lower[at], corrected.mean_upper[at]];
        assert!(
            outer[0] <= inner[0] + 1e-12 && inner[1] <= outer[1] + 1e-12,
            "{at:?}: {outer:?} does not contain {inner:?}"
        );
        // The ends come from the log-odds, so none is clamped to 0 or 1.
        assert!(outer[0] > 0.0 && outer[1] < 1.0 && inner[0] <= inner[1], "{at:?}: {outer:?}");
        assert!(inner[0] > 0.0 && inner[1] < 1.0 && outer[0] <= outer[1], "{at:?}: {inner:?}");
    }
    assert!(2 * wider > conditional.standard_error.len(), "wider at only {wider} points");
}
