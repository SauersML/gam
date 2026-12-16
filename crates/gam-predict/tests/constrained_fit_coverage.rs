//! The posterior of a constrained standard fit is that of the free fit, each draw moved to its
//! nearest feasible point, and its smoothing-corrected law starts from the draws of
//! `N(ĉ, Σ + J·V_ρ·Jᵀ)`. Three consequences are checked here on whole fits.
//!
//! A bound far outside the data's reach is no information, so it may not move a standard error.
//! When the corrected law was an average of truncated laws over a normal law for `log λ`, such a
//! bound widened the standard errors of thirty shrunken groups by about a fifth, because the
//! average leaves out the shift of the mean of `log λ`, a term of the order it adds.
//!
//! The 95 % intervals cover a rising line 95 % of the time, averaged over the line and over
//! datasets whose truth is drawn anew (Nychka 1988). Where the truth is flat they are shorter
//! than those of the free fit and cover less: every draw the constraint moves lands on one side
//! of it.
//!
//! A true constraint costs no accuracy. The mean of the normal law truncated to it lies inside
//! the constraints by a standard deviation for every one that binds, which made a monotone
//! smooth with flat stretches half again as far from the truth as the smooth without `shape`.

use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_models::fit_orchestration::{FitConfig, FitResult, StandardFitResult, fit_from_formula};
use gam_predict::{InferenceCovarianceMode, PredictUncertaintyOptions, predict_gamwith_uncertainty};
use gam_test_support::calibration::{CalibrationRng, audit_replicate_coverage};
use ndarray::Array1;

const DATASETS: usize = 200;
const LEVEL: f64 = 0.95;
const GROUPS: usize = 30;
const ROWS_PER_GROUP: usize = 5;

/// One dataset and the true mean at its rows.
struct Simulated {
    data: EncodedDataset,
    truth: Vec<f64>,
}

fn simulated(rows: Vec<[String; 2]>, truth: Vec<f64>, noise: Vec<f64>) -> Simulated {
    let records = rows
        .into_iter()
        .zip(truth.iter().zip(&noise))
        .map(|([x, g], (mean, noise))| vec![(mean + noise).to_string(), x, g].into())
        .collect();
    let data = encode_recordswith_inferred_schema(["y", "x", "g"].map(String::from).to_vec(), records)
        .expect("encode a simulated dataset");
    Simulated { data, truth }
}

/// Thirty group effects of standard deviation 1/4 under unit noise, five rows each: the groups
/// keep about a quarter of their raw means.
fn shrunken_groups(rng: &mut CalibrationRng) -> Simulated {
    let effects: Vec<f64> = (0..GROUPS).map(|_| 0.25 * rng.standard_normal()).collect();
    let mut rows = Vec::new();
    let mut truth = Vec::new();
    for row in 0..GROUPS * ROWS_PER_GROUP {
        let group = row % GROUPS;
        let x = rng.standard_normal();
        rows.push([x.to_string(), format!("g{group:02}")]);
        truth.push(0.5 * x + effects[group]);
    }
    let noise = truth.iter().map(|_| rng.standard_normal()).collect();
    simulated(rows, truth, noise)
}

/// Two hundred values of `curve` on the unit interval under noise of standard deviation 1/2.
fn smooth_curve(rng: &mut CalibrationRng, curve: impl Fn(f64) -> f64) -> Simulated {
    let mut rows = Vec::new();
    let mut truth = Vec::new();
    for _ in 0..200 {
        let x = rng.uniform_open01();
        rows.push([x.to_string(), "all".to_string()]);
        truth.push(curve(x));
    }
    let noise = truth.iter().map(|_| 0.5 * rng.standard_normal()).collect();
    simulated(rows, truth, noise)
}

/// A rise of height one to three somewhere on the unit interval, flat on both sides of it.
fn monotone_curve(rng: &mut CalibrationRng) -> Simulated {
    let height = 1.0 + 2.0 * rng.uniform_open01();
    let middle = 0.25 + 0.5 * rng.uniform_open01();
    let width = 0.05 + 0.10 * rng.uniform_open01();
    smooth_curve(rng, |x| height / (1.0 + (-(x - middle) / width).exp()))
}

fn rising_line(rng: &mut CalibrationRng) -> Simulated {
    let height = 1.0 + 2.0 * rng.uniform_open01();
    smooth_curve(rng, |x| height * x)
}

fn fitted(formula: &str, data: &EncodedDataset) -> StandardFitResult {
    let config = FitConfig {
        family: Some("gaussian".to_string()),
        ..FitConfig::default()
    };
    match fit_from_formula(formula, data, &config) {
        Ok(FitResult::Standard(fit)) => fit,
        Ok(_) => panic!("`{formula}` is a standard Gaussian fit"),
        Err(error) => panic!("`{formula}`: {error}"),
    }
}

/// The interval and the value of the mean at every row the model was fitted to.
fn interval(fit: &StandardFitResult, mode: InferenceCovarianceMode) -> [Array1<f64>; 3] {
    let design = fit.design.design.clone();
    let offset = Array1::zeros(design.nrows());
    let options = PredictUncertaintyOptions {
        confidence_level: LEVEL,
        covariance_mode: mode,
        includeobservation_interval: false,
        ..PredictUncertaintyOptions::default()
    };
    let fit = &fit.fit;
    let family = fit.likelihood_family.clone().expect("the fit names its family");
    let predicted =
        predict_gamwith_uncertainty(design, fit.beta.view(), offset.view(), family, fit, &options)
            .expect("an interval at the fitted rows");
    [predicted.mean_lower, predicted.mean_upper, predicted.mean]
}

/// Audit the share of the first `points` rows whose interval holds the truth, dataset by dataset.
fn assert_covers(
    label: &str,
    formula: &str,
    points: usize,
    seed: u64,
    simulate: fn(&mut CalibrationRng) -> Simulated,
) {
    let mut rng = CalibrationRng::new(seed);
    let modes = [
        InferenceCovarianceMode::Conditional,
        InferenceCovarianceMode::SmoothingCorrected,
    ];
    let mut covered = [Vec::new(), Vec::new()];
    let mut width = [0.0, 0.0];
    for _ in 0..DATASETS {
        let simulated = simulate(&mut rng);
        let fit = fitted(formula, &simulated.data);
        for (mode, (covered, width)) in modes.into_iter().zip(covered.iter_mut().zip(&mut width)) {
            let [lower, upper, _] = interval(&fit, mode);
            let hits = (0..points)
                .filter(|&row| (lower[row]..=upper[row]).contains(&simulated.truth[row]))
                .count();
            covered.push(hits as f64 / points as f64);
            *width += (0..points).map(|row| upper[row] - lower[row]).sum::<f64>()
                / (points * DATASETS) as f64;
        }
    }
    let [conditional, corrected] = covered.map(|shares| audit_replicate_coverage(&shares, LEVEL));
    eprintln!(
        "[coverage] {label}, {DATASETS} datasets, nominal {LEVEL}: conditional {:.4} (se {:.4}, \
         width {:.4}), smoothing-corrected {:.4} (se {:.4}, width {:.4})",
        conditional.mean, conditional.se_mc, width[0], corrected.mean, corrected.se_mc, width[1],
    );
    assert!(
        corrected.passed,
        "{label}: the smoothing-corrected intervals miss their level: {corrected:?}"
    );
}

#[test]
fn a_bound_out_of_reach_moves_no_standard_error() {
    let simulated = shrunken_groups(&mut CalibrationRng::new(0x3229_0001));
    let free = fitted("y ~ linear(x, double_penalty=false) + group(g)", &simulated.data);
    let bounded = fitted(
        "y ~ linear(x, min=-100, max=100, double_penalty=false) + group(g)",
        &simulated.data,
    );
    for mode in [
        InferenceCovarianceMode::Conditional,
        InferenceCovarianceMode::SmoothingCorrected,
    ] {
        let widths = [&free, &bounded].map(|fit| {
            let [lower, upper, _] = interval(fit, mode);
            upper - lower
        });
        let ratio = &widths[1] / &widths[0];
        let furthest = ratio.iter().fold(0.0_f64, |most, ratio| most.max((ratio - 1.0).abs()));
        eprintln!(
            "[slack bound] {mode:?}: mean width ratio {:.6}, furthest from one {furthest:.3e}",
            ratio.mean().expect("rows")
        );
        assert!(
            furthest <= 1.0e-3,
            "{mode:?}: a bound a hundred units away changed an interval's width by {furthest:.3e}"
        );
    }
}

#[test]
fn an_increasing_smooth_covers_a_line_at_its_level() {
    assert_covers(
        "one increasing smooth of a line",
        "y ~ s(x, shape=increasing)",
        200,
        0x3229_0002,
        rising_line,
    );
}

#[test]
fn a_true_constraint_costs_no_accuracy() {
    const PAIRS: usize = 60;
    let mut rng = CalibrationRng::new(0x3229_0004);
    let mut error = [0.0; 2];
    for _ in 0..PAIRS {
        let simulated = monotone_curve(&mut rng);
        for (formula, error) in
            ["y ~ s(x)", "y ~ s(x, shape=increasing)"].into_iter().zip(&mut error)
        {
            let fit = fitted(formula, &simulated.data);
            let [_, _, mean] = interval(&fit, InferenceCovarianceMode::Conditional);
            let squares = mean.iter().zip(&simulated.truth).map(|(mean, truth)| (mean - truth).powi(2));
            *error += (squares.sum::<f64>() / mean.len() as f64).sqrt() / PAIRS as f64;
        }
    }
    let [free, increasing] = error;
    eprintln!("[coverage] root mean square error: free {free:.4}, increasing {increasing:.4}");
    assert!(increasing <= 1.1 * free, "increasing {increasing:.4} against {free:.4} without it");
}
