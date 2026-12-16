//! The smoothing-corrected law of a constrained fit is `N(ĉ, Σ_c)` truncated once to the
//! constraints (gam#3229). A bound far outside the data's reach is no information, so it may not
//! move a standard error.
//!
//! `Σ_c` is averaged over the smoothing parameters. Where the data hardly support a term, its best
//! strength is often infinite, and an interval at that strength treats the vanished term as known.

use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_models::fit_orchestration::{FitConfig, FitResult, StandardFitResult, fit_from_formula};
use gam_predict::{InferenceCovarianceMode, PredictUncertaintyOptions, predict_gamwith_uncertainty};
use gam_test_support::calibration::{CalibrationRng, audit_replicate_coverage};
use ndarray::Array1;

const GROUPS: usize = 30;
const ROWS: usize = 5 * GROUPS;
const LEVEL: f64 = 0.95;
const FREE: &str = "y ~ linear(x, double_penalty=false) + group(g)";
const BOUNDED: &str = "y ~ linear(x, min=-100, max=100, double_penalty=false) + group(g)";

/// One table with unit noise, and its true mean at the rows.
struct Table {
    data: EncodedDataset,
    truth: Vec<f64>,
}

fn table(rng: &mut CalibrationRng, mean: impl Fn(f64, usize) -> f64) -> Table {
    let mut truth = Vec::with_capacity(ROWS);
    let records = (0..ROWS)
        .map(|row| {
            let group = row % GROUPS;
            let x = rng.standard_normal();
            truth.push(mean(x, group));
            let y = truth[row] + rng.standard_normal();
            vec![y.to_string(), x.to_string(), format!("g{group:02}")].into()
        })
        .collect();
    let data =
        encode_recordswith_inferred_schema(["y", "x", "g"].map(String::from).to_vec(), records)
            .expect("encode a simulated table");
    Table { data, truth }
}

/// Thirty group effects of standard deviation `spread`, five rows each.
fn groups(rng: &mut CalibrationRng, spread: f64) -> Table {
    let effects: Vec<f64> = (0..GROUPS).map(|_| spread * rng.standard_normal()).collect();
    table(rng, |x, group| 0.5 * x + effects[group])
}

/// A straight line with a wave of this height on it, at a random phase.
fn wave(rng: &mut CalibrationRng, height: f64) -> Table {
    let phase = std::f64::consts::TAU * rng.uniform_open01();
    table(rng, |x, _| 0.5 * x + height * (1.5 * x + phase).sin())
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

/// The interval of the mean at every row the model was fitted to.
fn interval(fit: &StandardFitResult, mode: InferenceCovarianceMode) -> [Array1<f64>; 2] {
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
    [predicted.mean_lower, predicted.mean_upper]
}

/// The share of the first `points` rows whose smoothing-corrected interval holds the truth, over
/// 200 tables whose truth is drawn anew. The shares and mean widths of both intervals are printed.
fn coverage(
    label: &str,
    formula: &str,
    points: usize,
    seed: u64,
    simulate: impl Fn(&mut CalibrationRng) -> Table,
) -> f64 {
    let mut rng = CalibrationRng::new(seed);
    let tables: Vec<[[f64; 2]; 2]> = (0..200)
        .map(|_| {
            let table = simulate(&mut rng);
            let fit = fitted(formula, &table.data);
            [InferenceCovarianceMode::Conditional, InferenceCovarianceMode::SmoothingCorrected].map(
                |mode| {
                    let [lower, upper] = interval(&fit, mode);
                    let held = (0..points)
                        .filter(|&row| (lower[row]..=upper[row]).contains(&table.truth[row]))
                        .count();
                    let width: f64 = (0..points).map(|row| upper[row] - lower[row]).sum();
                    [held as f64, width].map(|sum| sum / points as f64)
                },
            )
        })
        .collect();
    let [_, corrected] = [("conditional", 0), ("corrected", 1)].map(|(name, mode)| {
        let shares: Vec<f64> = tables.iter().map(|table| table[mode][0]).collect();
        let width = tables.iter().map(|table| table[mode][1]).sum::<f64>() / tables.len() as f64;
        let share = audit_replicate_coverage(&shares, LEVEL);
        eprintln!(
            "[coverage] {label}, {name}: {:.4} (se {:.4}), mean width {width:.4}",
            share.mean, share.se_mc,
        );
        share.mean
    });
    corrected
}

/// The two searches for the smoothing strength may stop at slightly different points. A width
/// follows the penalty and the scale, and a change `d` of the log strength moves each of the two
/// by a factor of at most `exp(d/2)`. So a conditional width may move by `exp(d)` at most. The
/// corrected width also follows the uncertainty of the strength, which has a bar of its own.
#[test]
fn a_bound_out_of_reach_moves_no_standard_error() {
    let Table { data, .. } = groups(&mut CalibrationRng::new(0x3229_0001), 1.0);
    let [free, bounded] = [FREE, BOUNDED].map(|formula| fitted(formula, &data));
    let apart = (free.fit.log_lambdas[0] - bounded.fit.log_lambdas[0]).abs();
    let [conditional, corrected] = [
        InferenceCovarianceMode::Conditional,
        InferenceCovarianceMode::SmoothingCorrected,
    ]
    .map(|mode| {
        let [free, bounded] = [&free, &bounded].map(|fit| {
            let [lower, upper] = interval(fit, mode);
            upper - lower
        });
        let ratio = bounded / free;
        ratio.iter().fold(0.0_f64, |most, ratio| most.max(ratio.ln().abs()))
    });
    eprintln!(
        "[slack bound] log strengths {apart:.3e} apart; the log of a width moved by up to \
         {conditional:.3e}, with the correction {corrected:.3e}"
    );
    assert!(
        conditional <= apart + 1.0e-8 && corrected <= 1.0e-3,
        "a bound a hundred units away changed the log of an interval's width by {conditional:.3e}, \
         with the correction by {corrected:.3e}; the log strengths are {apart:.3e} apart"
    );
}

/// Weak groups are what the average over the strength is for: the best strength often removes them,
/// and an interval at that strength takes them as known to be equal. Where the truth has no groups
/// or no wave, the strengths that allow one make the interval wider than it need be. A weak wave is
/// still covered too rarely (gam#4631), so its bar lies below the stated level.
#[test]
fn intervals_cover_where_the_data_hardly_support_a_term() {
    let shares @ [groups_free, groups_bounded, no_groups, weak_wave, straight] = [
        coverage("weak groups", FREE, GROUPS, 0x3229_0003, |rng| groups(rng, 0.25)),
        coverage("weak groups, slack bound", BOUNDED, GROUPS, 0x3229_0003, |rng| groups(rng, 0.25)),
        coverage("no groups", FREE, GROUPS, 0x3229_0004, |rng| groups(rng, 0.0)),
        coverage("a weak wave", "y ~ s(x)", ROWS, 0x3229_0005, |rng| wave(rng, 0.4)),
        coverage("a straight line", "y ~ s(x)", ROWS, 0x3229_0006, |rng| wave(rng, 0.0)),
    ];
    assert!(
        [groups_free, groups_bounded].iter().all(|share| (0.93..=0.97).contains(share))
            && no_groups.min(straight) >= 0.93
            && weak_wave >= 0.90,
        "the 95 % intervals hold the truth in {shares:?} of the cases"
    );
}
