//! The survival surface of a saved model against the law its data came from.
//!
//! Every case here once gave a wrong surface or none: a linear covariate read from
//! the wrong column (#898), a location-scale model without its `log t` (#892), a
//! Weibull baseline counted twice (#897, #2129), a delayed entry that flattened the
//! fit (#1790, #2705), a surface cut off at the row's own exit time (#896), and an
//! abort or a flat tail at the end of the follow-up (#1564, #2705).

use crate::common::{cli_fit, cli_predict, dataset, read_column, write_csv};
use gam::FitConfig;
use gam::families::survival::predict::{
    SurvivalPredictEstimand, SurvivalPredictRequest, SurvivalPredictResult,
    SurvivalPredictionCovarianceMode, predict_survival,
};
use gam::inference::model::FittedModel;
use gam::inference::model_payload_builders::fit_formula_to_payload;
use gam::test_support::rng::TestRng;
use gam_math::probability::normal_cdf;
use ndarray::{Array1, Array2};

#[derive(Clone, Copy)]
enum Law {
    /// Proportional hazards: `H(t | x) = (t / scale)^shape · exp(slope · x)`.
    Weibull { shape: f64, scale: f64, slope: f64 },
    /// `log T = 1 + 0.6 x + 0.5 Z`.
    LogNormal,
}

impl Law {
    fn survival(self, t: f64, x: f64) -> f64 {
        match self {
            Self::Weibull { shape, scale, slope } => {
                (-(t / scale).powf(shape) * (slope * x).exp()).exp()
            }
            Self::LogNormal => 1.0 - normal_cdf((t.ln() - 1.0 - 0.6 * x) / 0.5),
        }
    }

    fn draw(self, x: f64, rng: &mut TestRng) -> f64 {
        match self {
            Self::Weibull { shape, scale, slope } => {
                scale * (-rng.unit().ln() * (-slope * x).exp()).powf(1.0 / shape)
            }
            Self::LogNormal => (1.0 + 0.6 * x + 0.5 * rng.normal()).exp(),
        }
    }
}

/// `n` subjects with standard normal `x`, followed until `end`. Entry times are
/// uniform between the two in `entry`, and who fails before entry is never seen.
struct Sample {
    law: Law,
    entry: (f64, f64),
    end: f64,
    n: usize,
}

impl Sample {
    /// Entry, exit, event and `x`.
    fn columns(&self) -> [Vec<f64>; 4] {
        let mut rng = TestRng::new(2705);
        let mut columns: [Vec<f64>; 4] = Default::default();
        while columns[0].len() < self.n {
            let x = rng.normal();
            let entry = self.entry.0 + (self.entry.1 - self.entry.0) * rng.unit();
            let event = self.law.draw(x, &mut rng);
            if event > entry {
                let row = [entry, event.min(self.end), f64::from(event <= self.end), x];
                for (column, value) in columns.iter_mut().zip(row) {
                    column.push(value);
                }
            }
        }
        columns
    }
}

fn named(columns: &[Vec<f64>; 4]) -> [(&str, &[f64]); 4] {
    let [entry, exit, event, x] = columns;
    [("t0", entry), ("t1", exit), ("event", event), ("x", x)]
}

/// The covariate values of the predicted rows.
const X: [f64; 2] = [-0.8, 0.8];

/// The library's surfaces at `times`, for rows whose own exit time is `exit`.
fn surfaces(
    model: &FittedModel,
    exit: f64,
    times: &[f64],
    estimand: SurvivalPredictEstimand,
) -> SurvivalPredictResult {
    let rows = dataset(&named(&[vec![0.0; 2], vec![exit; 2], vec![1.0; 2], X.to_vec()]));
    let (columns, offset) = (rows.column_map(), Array1::zeros(2));
    let request = SurvivalPredictRequest {
        model,
        data: rows.values.view(),
        col_map: &columns,
        training_headers: model.payload().training_headers.as_ref(),
        primary_offset: &offset,
        noise_offset: &offset,
        time_grid: Some(times),
        with_uncertainty: false,
        estimand,
    };
    let result = predict_survival(request, SurvivalPredictionCovarianceMode::Conditional)
        .expect("survival surfaces");
    assert_eq!(result.survival.dim(), (2, times.len()));
    result
}

fn assert_close(what: &str, a: &Array2<f64>, b: &Array2<f64>, tolerance: f64) {
    let near = (a - b).iter().all(|gap| gap.abs() <= tolerance);
    assert!(near, "{what} differ by more than {tolerance:.0e}\n{a}\n{b}");
}

/// Fits through the CLI and checks everything the saved model says about survival.
/// `times` lie in the body of the law.
fn check(formula: &str, options: &[&str], sample: &Sample, times: [f64; 4]) {
    let dir = tempfile::tempdir().expect("a temporary folder");
    let path = |name: &str| dir.path().join(name);
    write_csv(&path("train.csv"), &named(&sample.columns()));
    let rows = X.iter().flat_map(|&x| times.map(|t| (t, x)));
    let (exit, x): (Vec<f64>, Vec<f64>) = rows.unzip();
    write_csv(&path("rows.csv"), &named(&[vec![0.0; 8], exit, vec![1.0; 8], x]));
    cli_fit(&path("train.csv"), formula, options, &path("model.json"));
    cli_predict(&path("model.json"), &path("rows.csv"), &[], &path("out.csv"));
    let printed = |name: &str| {
        Array2::from_shape_vec((2, 4), read_column(&path("out.csv"), name)).expect("8 rows")
    };
    let model = FittedModel::load_from_path(&path("model.json")).expect("the saved model");

    let truth = Array2::from_shape_fn((2, 4), |(i, j)| sample.law.survival(times[j], X[i]));
    let plugin = surfaces(&model, 1.0, &times, SurvivalPredictEstimand::Plugin);
    assert_close("survival and the truth", &plugin.survival, &truth, 0.1);
    let hazard = plugin.survival.mapv(|s| -s.ln());
    assert_close("H and -log S", &plugin.cumulative_hazard, &hazard, 1e-5);

    // A row's own exit time has no say in what is predicted at other times.
    let later = surfaces(&model, 2.0 * sample.end, &times, SurvivalPredictEstimand::Plugin);
    assert_close("survival for two exit times", &plugin.survival, &later.survival, 1e-9);
    let (a, b) = (&plugin.cumulative_hazard, &later.cumulative_hazard);
    assert_close("hazards for two exit times", a, b, 1e-9);

    let mean = surfaces(&model, 1.0, &times, SurvivalPredictEstimand::PosteriorMean);
    assert_close("posterior mean and the truth", &mean.survival, &truth, 0.1);
    let published = mean.survival_plugin.expect("the plug-in surface beside the mean (#2670)");
    assert_close("the two plug-in surfaces", &published, &plugin.survival, 1e-12);

    let printed_plugin = printed("survival_prob_plugin");
    assert_close("CLI and library", &printed_plugin, &plugin.survival, 1e-6);
    assert_close("CLI posterior mean and the truth", &printed("survival_prob"), &truth, 0.1);

    // The hazard is the derivative of the cumulative hazard, also past the end of
    // the follow-up, where the hazard goes on. Nobody fails at time zero.
    let mut probes = times.to_vec();
    if let Law::Weibull { .. } = sample.law {
        assert_close("CLI eta and log H", &printed("eta"), &plugin.cumulative_hazard.ln(), 1e-6);
        probes.extend([1.0, 1.0 + 1e-6, 1.5, 4.0].map(|factor| factor * sample.end));
    }
    let mut grid = vec![0.0];
    grid.extend(probes.iter().flat_map(|t| [t * (1.0 - 1e-4), *t, t * (1.0 + 1e-4)]));
    let fine = surfaces(&model, 1.0, &grid, SurvivalPredictEstimand::Plugin);
    for i in 0..2 {
        let start = fine.cumulative_hazard[[i, 0]];
        assert!((0.0..=1e-6).contains(&start), "the cumulative hazard starts at {start:.1e}");
        for (k, t) in probes.iter().enumerate() {
            let at = |j: usize| fine.cumulative_hazard[[i, 3 * k + j]];
            let (slope, hazard) = ((at(3) - at(1)) / (2e-4 * t), fine.hazard[[i, 3 * k + 2]]);
            assert!(
                hazard > 0.0 && (slope - hazard).abs() <= 1e-4 * hazard,
                "x = {}, t = {t}: the hazard is {hazard:.6e} and dH/dt is {slope:.6e}",
                X[i]
            );
        }
    }
}

const WEIBULL: [&str; 2] = ["--survival-likelihood", "weibull"];
const TIMES: [f64; 4] = [2.0, 5.0, 10.0, 20.0];
const RISING: Sample = Sample {
    law: Law::Weibull { shape: 1.5, scale: 10.0, slope: 0.7 },
    entry: (0.0, 0.0),
    end: 40.0,
    n: 2500,
};

#[test]
fn royston_parmar_with_a_linear_term() {
    check("Surv(t0, t1, event) ~ x", &[], &RISING, TIMES);
}

#[test]
fn royston_parmar_with_a_smooth() {
    check("Surv(t0, t1, event) ~ s(x)", &[], &RISING, TIMES);
}

/// Everyone enters at one time, below every knot of the baseline.
#[test]
fn royston_parmar_with_a_smooth_and_one_delayed_entry() {
    let law = Law::Weibull { shape: 1.0, scale: 2.5, slope: 0.9 };
    let sample = Sample { law, entry: (0.05, 0.05), end: 8.0, n: 1200 };
    check("Surv(t0, t1, event) ~ s(x)", &[], &sample, [0.5, 1.0, 2.0, 4.0]);
}

#[test]
fn weibull_with_a_linear_term() {
    check("Surv(t0, t1, event) ~ x", &WEIBULL, &RISING, TIMES);
}

#[test]
fn weibull_with_a_smooth() {
    check("Surv(t0, t1, event) ~ s(x)", &WEIBULL, &RISING, TIMES);
}

#[test]
fn weibull_with_a_falling_hazard() {
    let law = Law::Weibull { shape: 0.7, scale: 8.0, slope: 0.5 };
    check("Surv(t0, t1, event) ~ x", &WEIBULL, &Sample { law, ..RISING }, TIMES);
}

/// Delayed entry shows whether the entry-time design is centred like the exit one.
#[test]
fn weibull_with_delayed_entries() {
    let law = Law::Weibull { shape: 1.8, scale: 10.0, slope: 0.7 };
    let sample = Sample { law, entry: (0.0, 4.0), ..RISING };
    check("Surv(t0, t1, event) ~ x", &WEIBULL, &sample, TIMES);
}

/// Here the baseline is an offset, not a pair of coefficients.
#[test]
fn weibull_with_a_timewiggle() {
    let formula = "Surv(t0, t1, event) ~ x + timewiggle(internal_knots=6)";
    check(formula, &WEIBULL, &RISING, TIMES);
}

#[test]
fn log_normal_location_scale() {
    let sample = Sample { law: Law::LogNormal, end: 16.0, ..RISING };
    let options = ["--survival-likelihood", "location-scale"];
    check("Surv(t1, event) ~ x", &options, &sample, [1.0, 2.0, 4.0, 8.0]);
}

/// The fit takes the monotone part of the baseline out and puts `log t` into the location. The
/// saved model once did not say so if there was a smooth, and predicted no change with time.
#[test]
fn log_normal_location_scale_with_a_smooth_and_delayed_entries() {
    let sample = Sample { law: Law::LogNormal, entry: (0.0, 2.0), end: 16.0, ..RISING };
    let options = ["--survival-likelihood", "location-scale"];
    check("Surv(t0, t1, event) ~ s(x)", &options, &sample, [1.0, 2.0, 4.0, 8.0]);
}

/// The time anchor is the origin of the baseline's coordinates (#2705). It changes
/// the coefficients and must not change the model.
#[test]
fn the_time_anchor_does_not_change_the_surface() {
    gam::init_parallelism();
    let data = dataset(&named(&Sample { n: 600, ..RISING }.columns()));
    let fits = [1e-7, 5.0].map(|anchor| {
        let config = FitConfig {
            survival_likelihood: Some("transformation".to_string()),
            survival_time_anchor: Some(anchor),
            ..FitConfig::default()
        };
        let payload = fit_formula_to_payload("Surv(t0, t1, event) ~ s(x)".into(), &data, &config)
            .expect("a Royston-Parmar fit");
        assert_eq!(payload.survival_time_anchor, Some(anchor));
        let beta = payload.fit_result.as_ref().expect("a saved fit").beta.clone();
        let model = FittedModel::from_payload(payload);
        (beta, surfaces(&model, 1.0, &TIMES, SurvivalPredictEstimand::Plugin).survival)
    });
    let [(beta, survival), (moved_beta, moved_survival)] = fits;
    let moved = (&beta - &moved_beta).fold(0.0, |worst: f64, d| worst.max(d.abs()));
    assert!(moved > 1e-6, "both anchors give the same coefficients, so this checks nothing");
    assert_close("survival for two anchors", &survival, &moved_survival, 1e-4);
}

/// A fit centred at the anchor cannot identify the constant of `[1, log t]`. The
/// saved scale once came from that constant and was near 1 (#899).
#[test]
fn the_saved_weibull_baseline_is_the_fitted_one() {
    gam::init_parallelism();
    let law = Law::Weibull { shape: 1.5, scale: 60.0, slope: 0.0 };
    let sample = Sample { law, entry: (30.0, 50.0), end: 120.0, n: 500 };
    let data = dataset(&named(&sample.columns()));
    let config =
        FitConfig { survival_likelihood: Some("weibull".to_string()), ..FitConfig::default() };
    let payload = fit_formula_to_payload("Surv(t0, t1, event) ~ 1".into(), &data, &config)
        .expect("a Weibull fit");
    let anchor = payload.survival_time_anchor.expect("a saved anchor");
    let scale = payload.survival_baseline_scale.expect("a saved scale");
    let shape = payload.survival_baseline_shape.expect("a saved shape");
    assert!(anchor > 5.0, "the anchor {anchor} is too near 1 to tell the two apart");
    assert!((scale - anchor).abs() < 1e-9 * anchor, "scale {scale} at anchor {anchor}");

    let model = FittedModel::from_payload(payload);
    let times = [1.2, 1.6, 2.0, 2.6].map(|factor| factor * anchor);
    let fitted = surfaces(&model, 1.0, &times, SurvivalPredictEstimand::Plugin).cumulative_hazard;
    let ratio = |j: usize| fitted[[0, j]] / (times[j] / scale).powf(shape);
    for j in 1..4 {
        let drift = (ratio(j) / ratio(0) - 1.0).abs();
        assert!(drift < 1e-3, "the saved baseline is off by {drift:.1e} at t = {}", times[j]);
    }
}
