//! Fits with one hazard for each cause of an event.

use crate::common::{dataset, grid};
use gam::data::EncodedDataset;
use gam::families::survival::survival_event_code_from_value;
use gam::smooth::build_term_collection_design;
use gam::test_support::rng::{Distributions, TestRng};
use gam::{FitConfig, FitResult, SurvivalTransformationFitResult, fit_from_formula};
use ndarray::Array2;

#[test]
fn the_code_of_an_event_is_a_small_integer() {
    let codes = [0.0, 1.0, 2.0, 3.0].map(|value| survival_event_code_from_value(value, 0));
    assert_eq!(codes, [Ok(0), Ok(1), Ok(2), Ok(3)]);
    for value in [1.25, -1.0, 300.0, f64::NAN] {
        assert!(survival_event_code_from_value(value, 0).is_err(), "{value} is a code");
    }
}

fn hazards_of(formula: &str, data: &EncodedDataset, config: &FitConfig) -> SurvivalTransformationFitResult {
    match fit_from_formula(formula, data, config) {
        Ok(FitResult::SurvivalTransformation(fit)) => fit,
        Ok(_) => panic!("another kind of fit"),
        Err(error) => panic!("no fit: {error}"),
    }
}

/// All causes have the same design, which the check for equal columns once refused (#1025). At the
/// best fit the cumulative hazard of a cause, summed over the rows, is its number of events.
#[test]
fn each_cause_gets_its_own_rate_1025() {
    gam::init_parallelism();
    let tables: [(usize, &[usize]); 4] =
        [(900, &[117]), (1000, &[120, 70]), (1200, &[96, 60, 36]), (1200, &[180, 96])];
    for (n, counts) in tables {
        let causes = (1_u8..).zip(counts);
        let mut events: Vec<f64> = causes
            .flat_map(|(cause, &count)| std::iter::repeat_n(f64::from(cause), count))
            .collect();
        events.resize(n, 0.0);
        let time: Vec<f64> = (0..n).map(|row| 1.0 + (row % 7) as f64).collect();
        let data = dataset(&[("time", &time), ("event", &events)]);
        let weibull = FitConfig {
            survival_likelihood: Some("weibull".to_string()),
            ..FitConfig::default()
        };
        let fit = hazards_of("Surv(time, event) ~ 1", &data, &weibull);
        assert_eq!(fit.fit.blocks.len(), counts.len());
        let scale = fit.baseline_cfg.scale.expect("a scale");
        for (block, &count) in fit.fit.blocks.iter().zip(counts) {
            let (shape, level) = (block.beta[0], block.beta[1]);
            let log_hazard = |t: &f64| shape * (t / scale).ln() + level;
            let expected: f64 = time.iter().map(|t| log_hazard(t).exp()).sum();
            let ratio = expected / count as f64;
            assert!((ratio - 1.0).abs() < 1e-6, "{counts:?} of {n}: {expected}, not {count}");
        }
    }
}

/// The causes share nothing, so a prior on a strength of one cause moves that strength and leaves
/// the other cause as it was. With the shape `a` and the rate `b` the prior is highest at
/// `(a − 1)/b`, and with a shape this large nothing else counts.
#[test]
fn a_precision_prior_moves_only_the_strength_it_names() {
    let mut rng = TestRng::new(4);
    let x = grid(400);
    let (time, cause): (Vec<f64>, Vec<f64>) = x
        .iter()
        .map(|x| {
            let first = rng.exponential() / (0.2 * (3.0 * x).sin().exp());
            let second = rng.exponential() / (0.2 * (-x).exp());
            let end = first.min(second);
            if end > 6.0 { (6.0, 0.0) } else { (end, if first < second { 1.0 } else { 2.0 }) }
        })
        .unzip();
    let data = dataset(&[("time", &time), ("event", &cause), ("x", &x)]);
    let formula = "Surv(time, event) ~ s(x, bs='tps')";
    let free = FitConfig {
        survival_likelihood: Some("weibull".to_string()),
        ..FitConfig::default()
    };
    let label = "cause_specific_survival_cause_1_penalty_0".to_string();
    let named = FitConfig {
        penalty_block_gamma_priors: vec![(label, 1e8 + 1.0, 1e8 / 3.0)],
        ..free.clone()
    };
    let free = hazards_of(formula, &data, &free).fit;
    let named = hazards_of(formula, &data, &named).fit;
    let strength = named.blocks[0].lambdas[0];
    assert!((strength / 3.0 - 1.0).abs() < 1e-3, "the prior is at 3, the strength at {strength}");
    let errors = free.beta_standard_errors().expect("standard errors");
    let width = free.blocks[0].beta.len();
    for (i, (a, b)) in free.blocks[1].beta.iter().zip(&named.blocks[1].beta).enumerate() {
        let error = errors[width + i];
        assert!((a - b).abs() < 0.05 * error, "cause 2, {i}: {a} and {b}, standard error {error}");
    }
}

/// The logarithm of each cumulative hazard, `shape · ln(t / scale) + smooth(x)`, for some times
/// and values of `x`.
fn log_hazards(x: &[f64], time: &[f64], cause: &[f64]) -> Vec<Vec<f64>> {
    let data = dataset(&[("time", time), ("event", cause), ("x", x)]);
    let weibull = FitConfig {
        survival_likelihood: Some("weibull".to_string()),
        ..FitConfig::default()
    };
    let fit = hazards_of("Surv(time, event) ~ s(x, bs='tps')", &data, &weibull);
    assert_eq!(fit.time_base_ncols, 1, "the time has one column, log t");
    let scale = fit.baseline_cfg.scale.expect("a scale");
    let probes = Array2::from_shape_fn((9, 3), |(i, j)| if j == 2 { i as f64 / 8.0 } else { 0.0 });
    let design = build_term_collection_design(probes.view(), &fit.resolvedspec);
    let design = design.expect("the design").design.to_dense();
    let blocks = fit.fit.blocks.iter();
    blocks
        .map(|block| {
            let (shape, rest) = block.beta.view().split_at(ndarray::Axis(0), 1);
            let smooth = design.dot(&rest);
            let times = [0.5_f64, 2.0, 6.0].map(|t| shape[0] * (t / scale).ln());
            times.iter().flat_map(|time| smooth.iter().map(move |s| time + s)).collect()
        })
        .collect()
}

/// The number of a cause is only a name.
#[test]
fn the_hazards_do_not_depend_on_the_names_of_the_causes_1593() {
    let mut rng = TestRng::new(1);
    let x = grid(500);
    let (time, cause): (Vec<f64>, Vec<f64>) = x
        .iter()
        .map(|x| {
            let slopes = [(1.0, 0.9), (2.0, -0.9), (3.0, 0.2)];
            let times = slopes.map(|(cause, slope)| {
                (rng.exponential() / (0.18 * (slope * (x - 0.5)).exp()), cause)
            });
            times.into_iter().fold((6.0, 0.0), |a, b| if b.0 < a.0 { b } else { a })
        })
        .unzip();
    let first = log_hazards(&x, &time, &cause);
    // 1, 2 and 3 become 2, 3 and 1.
    let renamed: Vec<f64> =
        cause.iter().map(|&c| if c == 0.0 { 0.0 } else { c % 3.0 + 1.0 }).collect();
    let second = log_hazards(&x, &time, &renamed);
    assert_eq!([first.len(), second.len()], [3, 3]);
    for (cause, hazards) in first.iter().enumerate() {
        for (a, b) in hazards.iter().zip(&second[(cause + 1) % 3]) {
            assert!((a - b).abs() < 1e-3, "cause {}: {a} and {b}", cause + 1);
        }
        assert!(cause == 0 || (hazards[0] - first[0][0]).abs() > 0.05, "all causes are equal");
    }
}
