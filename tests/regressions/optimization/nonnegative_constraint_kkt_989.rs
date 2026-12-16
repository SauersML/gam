//! #989: a binding coefficient constraint must not abort the fit when the model
//! has another free term, at any scale of the data.
//!
//! On noise-free `y = C (sin(2πx) + x2/2)` the least-squares slope in `x` is
//! negative, so `β_x >= 0` binds at a MAP of 0 with `x2` and the intercept free.
//! The active-set solve converged there, but the outer check compared the
//! stationarity residual with a fixed 5e-6. The gradient of a least-squares
//! objective is O(n) even at its optimum (#879), so the residual was 5.8e-5 at
//! n = 400, C = 1 and about 0.22 at n = 1500, C = 1000, and the fit aborted. The
//! second case has the same relative residual, 2.6e-7, and lies four orders of
//! magnitude over the old bound, so no loosened absolute bound passes both.
//!
//! The saved model keeps the boundary MAP in `constrained_posterior.mode`; the
//! reported coefficient and the default prediction are the truncated posterior
//! mean, strictly inside the constraint.

use crate::common::{cli_fit, cli_predict, read_column, write_csv};
use gam::inference::model::FittedModel;

/// Fit the constrained model and return the slope of its predictions in `x2`.
fn constrained_fit(n: usize, scale: f64, mode_tolerance: f64, controls: &[&str]) -> f64 {
    let dir = tempfile::tempdir().expect("create tempdir");
    let path = |name: &str| dir.path().join(name);
    // Scattered low-discrepancy points: a uniform grid did not trip the check.
    let points = |step: f64| (1..=n).map(|k| (k as f64 * step).fract()).collect::<Vec<f64>>();
    let (x, x2) = (points((5.0_f64.sqrt() - 1.0) / 2.0), points(2.0_f64.sqrt()));
    let surface = |(x, x2): (&f64, &f64)| scale * ((std::f64::consts::TAU * x).sin() + 0.5 * x2);
    let y: Vec<f64> = x.iter().zip(&x2).map(surface).collect();
    write_csv(&path("train.csv"), &[("x", &x), ("x2", &x2), ("y", &y)]);

    let gaussian = ["--family", "gaussian"];
    for control in controls {
        cli_fit(&path("train.csv"), control, &gaussian, &path("control.json"));
    }
    cli_fit(&path("train.csv"), "y ~ nonnegative(x) + x2", &gaussian, &path("model.json"));

    let model = FittedModel::load_from_path(&path("model.json")).expect("load constrained model");
    let fit = model.unified().expect("saved model carries its fit");
    let posterior = fit
        .geometry
        .as_ref()
        .and_then(|geometry| geometry.constrained_posterior.as_ref())
        .expect("the constrained coefficient persists its posterior");
    let (mode, reported) = (posterior.mode[1], fit.beta[1]);
    assert!(mode.abs() < mode_tolerance, "the MAP must bind at 0, got {mode:.3e}");
    assert!(
        reported >= 0.0 && reported > mode,
        "the reported coefficient {reported:.3e} must be the truncated posterior mean, inside \
         the constraint and above the MAP {mode:.3e}"
    );

    // The first two rows isolate the slope in x, the last two the slope in x2.
    write_csv(
        &path("probe.csv"),
        &[("x", &[0.0, 0.8, 0.5, 0.5]), ("x2", &[0.4, 0.4, 0.0, 1.0]), ("y", &[0.0; 4])],
    );
    cli_predict(&path("model.json"), &path("probe.csv"), &[], &path("pred.csv"));
    let mean = read_column(&path("pred.csv"), "posterior_mean");
    assert_eq!(mean.len(), 4);
    let slope = (mean[1] - mean[0]) / 0.8;
    assert!(
        (slope - reported).abs() <= 1e-9 * reported.abs().max(1.0),
        "predictions have slope {slope:.12} in x, the reported coefficient is {reported:.12}"
    );
    mean[3] - mean[2]
}

/// The controls fit the same data without the free term and without the constraint.
#[test]
fn nonnegative_constraint_with_free_term_fits_to_the_constrained_optimum() {
    let slope = constrained_fit(400, 1.0, 1e-8, &["y ~ nonnegative(x)", "y ~ x + x2"]);
    assert!((slope - 0.5).abs() < 0.05, "the free x2 slope is {slope:.6}, generated as 0.5");
}

#[test]
fn nonnegative_constraint_kkt_gate_is_scale_invariant() {
    let slope = constrained_fit(1500, 1000.0, 1e-5, &[]);
    assert!(slope > 100.0, "the free x2 slope is {slope:.6}, generated as 500");
}
