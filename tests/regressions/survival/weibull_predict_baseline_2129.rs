//! #2129: `gam predict` must count the Weibull baseline once.
//!
//! A Weibull proportional-hazards model has `log H(t | x) = k log t - k log λ
//! + β x`, so at fixed `x` the predicted `eta = log H` is linear in `log t` with
//! slope `k`. The fit carries that whole baseline in the coefficients of an
//! anchor-centred `[1, log t]` basis and saves it a second time as a parametric
//! target for reporting. The CLI rebuilt the basis without centring and added
//! the parametric target as an offset too. The slope came back as `2k`, and the
//! uncentred constant column gave the posterior mean so much variance that
//! survival collapsed to about 0.5 at every time.
//!
//! The library path was already right (#897). One test holds the two paths to
//! each other; the others hold the CLI to the truth.

use crate::common::{cli_fit, cli_predict, dataset, read_column, write_csv};
use gam::families::survival::predict::{
    SurvivalPredictEstimand, SurvivalPredictRequest, SurvivalPredictionCovarianceMode,
    predict_survival,
};
use gam::inference::model::FittedModel;
use ndarray::Array1;
use std::path::PathBuf;

const WEIBULL: &[&str] = &["--survival-likelihood", "weibull"];

/// A Weibull proportional-hazards sample with standard normal `x`, drawn by
/// inverse CDF and censored at `admin`. With `entry_max > 0` subjects enter at
/// `t0 ~ U(0, entry_max)` and those who fail before entry are never seen, which
/// leaves the population baseline, and so the prediction at `x = 0`, unchanged.
struct Sample {
    seed: u64,
    n: usize,
    shape: f64,
    scale: f64,
    beta: f64,
    entry_max: f64,
    admin: f64,
}

impl Sample {
    fn columns(&self) -> [Vec<f64>; 4] {
        let mut state = self.seed;
        let mut unit = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64).clamp(1e-12, 1.0 - 1e-12)
        };
        let mut columns: [Vec<f64>; 4] = Default::default();
        // At least 80% of the draws are kept, so the bound only stops a bad fixture.
        for _ in 0..50 * self.n {
            let x = (-2.0 * unit().ln()).sqrt() * (std::f64::consts::TAU * unit()).cos();
            let event = self.scale
                * (-self.beta * x / self.shape).exp()
                * (-unit().ln()).powf(1.0 / self.shape);
            let entry = if self.entry_max > 0.0 { unit() * self.entry_max } else { 0.0 };
            if self.entry_max > 0.0 && event <= entry {
                continue;
            }
            let row = [entry, event.min(self.admin), f64::from(event <= self.admin), x];
            for (column, value) in columns.iter_mut().zip(row) {
                column.push(value);
            }
            if columns[0].len() == self.n {
                return columns;
            }
        }
        panic!("left truncation rejected too many draws");
    }
}

/// One sample on disk and a prediction grid at `x = 0`.
struct Case {
    dir: tempfile::TempDir,
    times: Vec<f64>,
}

impl Case {
    fn new(sample: &Sample, times: &[f64]) -> Self {
        let dir = tempfile::tempdir().expect("create tempdir");
        let [entry, exit, event, x] = sample.columns();
        write_csv(
            &dir.path().join("train.csv"),
            &[("t0", &entry), ("t1", &exit), ("event", &event), ("x", &x)],
        );
        let (zeros, ones) = (vec![0.0; times.len()], vec![1.0; times.len()]);
        write_csv(
            &dir.path().join("grid.csv"),
            &[("t0", &zeros), ("t1", times), ("event", &ones), ("x", &zeros)],
        );
        Self { dir, times: times.to_vec() }
    }

    /// Fit and predict through the CLI; returns the model and prediction paths.
    fn run(&self, formula: &str, options: &[&str]) -> (PathBuf, PathBuf) {
        let path = |name: &str| self.dir.path().join(name);
        cli_fit(&path("train.csv"), formula, options, &path("model.json"));
        cli_predict(&path("model.json"), &path("grid.csv"), &[], &path("pred.csv"));
        (path("model.json"), path("pred.csv"))
    }

    /// The slope of `eta` in `log t` is the shape, and survival tracks the truth.
    fn assert_baseline(&self, label: &str, sample: &Sample, pred: &PathBuf, tolerance: f64) {
        let eta = read_column(pred, "eta");
        let log_t: Vec<f64> = self.times.iter().map(|t| t.ln()).collect();
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let (mt, me) = (mean(&log_t), mean(&eta));
        let slope = log_t.iter().zip(&eta).map(|(t, e)| (t - mt) * (e - me)).sum::<f64>()
            / log_t.iter().map(|t| (t - mt).powi(2)).sum::<f64>();
        assert!(
            (slope - sample.shape).abs() < 0.4,
            "[{label}] log H has slope {slope:.3} in log t, not the shape {}; a baseline counted \
             twice gives twice the shape, a dropped one gives 0 (#2129)",
            sample.shape
        );
        for (t, got) in self.times.iter().zip(read_column(pred, "survival_prob_plugin")) {
            let want = (-(t / sample.scale).powf(sample.shape)).exp();
            assert!(
                (got - want).abs() < tolerance,
                "[{label}] survival at t = {t} is {got:.4}, truth {want:.4} (#2129)"
            );
        }
    }
}

const TIMES: &[f64] = &[2.0, 5.0, 10.0, 20.0];
const INCREASING: Sample = Sample {
    seed: 0x2545_F491_4F6C_DD1D,
    n: 2500,
    shape: 1.5,
    scale: 10.0,
    beta: 0.8,
    entry_max: 0.0,
    admin: 40.0,
};

/// The transformation fit of the same data is the control: its baseline lives in
/// a time basis with no offset, so a failure below it is the Weibull path's.
#[test]
fn weibull_cli_predict_baseline_is_not_double_counted() {
    let case = Case::new(&INCREASING, TIMES);
    let transformation = ["--survival-likelihood", "transformation"];
    let (_, control) = case.run("Surv(t0,t1,event) ~ x", &transformation);
    case.assert_baseline("transformation control", &INCREASING, &control, 0.05);
    let (_, pred) = case.run("Surv(t0,t1,event) ~ x", WEIBULL);
    case.assert_baseline("weibull", &INCREASING, &pred, 0.1);
    let posterior_mean = read_column(&pred, "survival_prob");
    assert!(
        posterior_mean.iter().any(|s| (s - 0.5).abs() > 0.1),
        "posterior-mean survival collapsed to about 0.5 at every time: {posterior_mean:?} (#2129)"
    );
}

/// With a decreasing hazard the true slope 0.7 and the doubled slope 1.4 fall on
/// opposite sides of the tolerance.
#[test]
fn weibull_cli_predict_decreasing_hazard_baseline_not_double_counted() {
    let sample = Sample {
        seed: 0x1234_5678_9ABC_DEF0,
        shape: 0.7,
        scale: 8.0,
        beta: 0.5,
        admin: 60.0,
        ..INCREASING
    };
    let case = Case::new(&sample, TIMES);
    let (_, pred) = case.run("Surv(t0,t1,event) ~ x", WEIBULL);
    case.assert_baseline("decreasing hazard", &sample, &pred, 0.1);
}

/// Delayed entry makes the centring of the entry-time design observable; with
/// `t0 = 0` that design is zero either way.
#[test]
fn weibull_cli_predict_left_truncated_entry_baseline_not_double_counted() {
    let sample = Sample {
        seed: 0x0FED_CBA9_8765_4321,
        n: 3200,
        shape: 1.8,
        beta: 0.7,
        entry_max: 4.0,
        ..INCREASING
    };
    let case = Case::new(&sample, TIMES);
    let (_, pred) = case.run("Surv(t0,t1,event) ~ x", WEIBULL);
    case.assert_baseline("left truncation", &sample, &pred, 0.1);
}

/// The mirror branch: with `timewiggle` there is no linear time basis, the
/// baseline is the parametric offset, and dropping it would give `S = 1`.
#[test]
fn weibull_cli_predict_with_timewiggle_baseline_not_double_counted() {
    let case = Case::new(&INCREASING, TIMES);
    let (_, pred) = case.run("Surv(t0,t1,event) ~ x + timewiggle(internal_knots=6)", WEIBULL);
    case.assert_baseline("timewiggle", &INCREASING, &pred, 0.1);
}

/// The CLI and the library compute one quantity from one saved model. The CLI
/// also prints the plug-in surface beside the posterior mean, and the library's
/// posterior-mean result must publish that same surface (#2670).
#[test]
fn weibull_cli_and_library_predict_surfaces_agree() {
    let sample = Sample {
        seed: 0xD1B5_4A32_D192_ED03,
        shape: 1.4,
        scale: 9.0,
        beta: 0.6,
        admin: 45.0,
        ..INCREASING
    };
    let times = [2.0, 4.0, 7.0, 12.0, 20.0];
    let (model, pred) = {
        let case = Case::new(&sample, &times);
        let (model, pred) = case.run("Surv(t0,t1,event) ~ x", WEIBULL);
        let model = FittedModel::load_from_path(&model).expect("load saved Weibull model");
        (model, [read_column(&pred, "survival_prob_plugin"), read_column(&pred, "eta")])
    };
    // One row at x = 0 whose exit lies past every queried time.
    let row = dataset(&[("t0", &[0.0]), ("t1", &[25.0]), ("event", &[1.0]), ("x", &[0.0])]);
    let columns = row.column_map();
    let offset = Array1::zeros(1);
    let library = |estimand| {
        let request = SurvivalPredictRequest {
            model: &model,
            data: row.values.view(),
            col_map: &columns,
            training_headers: model.payload().training_headers.as_ref(),
            primary_offset: &offset,
            noise_offset: &offset,
            time_grid: Some(&times),
            with_uncertainty: false,
            estimand,
        };
        predict_survival(request, SurvivalPredictionCovarianceMode::Conditional)
            .expect("library Weibull prediction")
    };

    let plugin = library(SurvivalPredictEstimand::Plugin);
    assert_eq!(plugin.survival.dim(), (1, times.len()));
    assert_eq!(pred[0].len(), times.len(), "the CLI must print one row per time");
    for i in 0..times.len() {
        let (survival, eta) = (plugin.survival[[0, i]], plugin.cumulative_hazard[[0, i]].ln());
        assert!(
            (pred[0][i] - survival).abs() < 1e-6 && (pred[1][i] - eta).abs() < 1e-6,
            "t = {}: S = {} and eta = {} from the CLI, {survival} and {eta} from the library (#2129)",
            times[i],
            pred[0][i],
            pred[1][i]
        );
    }
    assert!(plugin.survival_plugin.is_none(), "a plug-in result needs no second plug-in surface");

    let posterior = library(SurvivalPredictEstimand::PosteriorMean);
    let published = posterior.survival_plugin.as_ref().expect("published plug-in surface (#2670)");
    assert_eq!(published.dim(), plugin.survival.dim());
    for (a, b) in published.iter().zip(&plugin.survival) {
        assert!((a - b).abs() <= 1e-12, "the published plug-in surface is not the plug-in answer");
    }
}
