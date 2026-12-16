//! Period-resolution contract, split by WHICH mechanism declares periodicity.
//!
//! A `periodic=true` FLAG (or a `bc=['periodic', ...]` selector) on an
//! otherwise-open B-spline / radial margin must require an explicit period.
//! There the true period is a modeling assumption distinct from the sample:
//! uniform draws on [0, 2π] usually have range [ε, 2π-ε], so inferring the
//! period from data max-min would create off-by-ε seam discontinuities.
//!
//! A cyclic *basis selector* (`cyclic()`, `bs="cyclic"`) is the opposite
//! case: the basis is DEFINED to wrap over its knot range, whose default is
//! the observed data range, with the two endpoint knots identified by
//! construction. There is no separate "true period" to approximate, so — as
//! for the tensor `cyclic` margin — a bare cyclic smooth must be accepted and
//! wrap on `[min, max]`, not rejected.

use crate::common::{config, dataset, eta_at, fit_standard};
use csv::StringRecord;
use gam::{encode_recordswith_inferred_schema, fit_from_formula, init_parallelism};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal, Uniform};

const TAU: f64 = std::f64::consts::TAU;

fn make_data_on(
    range: (f64, f64),
    period_truth: f64,
    n: usize,
    seed: u64,
) -> gam::data::EncodedDataset {
    let mut rng = StdRng::seed_from_u64(seed);
    let u = Uniform::new(range.0, range.1).expect("uniform");
    let noise = Normal::new(0.0, 0.05).expect("normal");
    let mut t: Vec<f64> = (0..n).map(|_| u.sample(&mut rng)).collect();
    t.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let y: Vec<f64> = t
        .iter()
        .map(|theta| (theta * TAU / period_truth).sin() + noise.sample(&mut rng))
        .collect();
    dataset(&[("t", &t), ("y", &y)])
}

fn make_tensor_data(n: usize, seed: u64) -> gam::data::EncodedDataset {
    let mut rng = StdRng::seed_from_u64(seed);
    let u_theta = Uniform::new(0.0, TAU).expect("theta uniform");
    let u_h = Uniform::new(-1.0, 1.0).expect("height uniform");
    let noise = Normal::new(0.0, 0.02).expect("normal");
    let headers = ["theta", "h", "y"].into_iter().map(String::from).collect();
    let rows = (0..n)
        .map(|_| {
            let theta = u_theta.sample(&mut rng);
            let h = u_h.sample(&mut rng);
            let y = theta.cos() + 0.25 * h + noise.sample(&mut rng);
            StringRecord::from(vec![theta.to_string(), h.to_string(), y.to_string()])
        })
        .collect();
    encode_recordswith_inferred_schema(headers, rows).expect("encode tensor")
}

fn assert_rejects_missing_period(formula: &str, data: &gam::data::EncodedDataset) {
    let err = fit_from_formula(formula, data, &config("gaussian"))
        .err()
        .unwrap_or_else(|| panic!("`{formula}` must reject a periodic margin without period=..."));
    let lower = err.to_string().to_lowercase();
    assert!(
        lower.contains("period") && (lower.contains("explicit") || lower.contains("requires")),
        "rejection must name the missing period and be actionable for `{formula}`; got: {err}",
    );
}

/// A cyclic *basis selector* (`cyclic()`, `bs="cyclic"`) needs no explicit
/// period: it wraps over the observed data range. Assert the fit is ACCEPTED
/// and that the converged curve is genuinely periodic — fitted(min) ==
/// fitted(max) — the defining structural property of a cyclic basis, which
/// holds independent of fit quality.
fn assert_accepts_and_wraps(formula: &str, data: &gam::data::EncodedDataset, feature: &str) {
    let fit = fit_standard(formula, data, &config("gaussian"));
    let fidx = data.column_map()[feature];
    let column = data.values.column(fidx);
    let (lo, hi) = column
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
            (lo.min(v), hi.max(v))
        });
    let probe = [lo, hi];
    let fitted = eta_at(&fit, data.headers.len(), &[(fidx, &probe)]);
    let wrap_gap = (fitted[0] - fitted[1]).abs();
    assert!(
        wrap_gap < 1e-6,
        "`{formula}` must wrap: |fitted(min) - fitted(max)| = {wrap_gap:.3e} (>= 1e-6)"
    );
}

#[test]
fn periodic_without_explicit_period_behavior_consistent() {
    init_parallelism();
    let data = make_data_on((0.0, TAU), TAU, 200, 11);
    // A `periodic=true` FLAG on an open B-spline still requires an explicit
    // period (the off-by-ε seam concern is real for a forced-periodic basis).
    assert_rejects_missing_period("y ~ s(t, periodic=true)", &data);
    // A cyclic BASIS selector wraps on the observed data range and must be
    // accepted, like the tensor `cyclic` margin and the #874 / cyclic-margin
    // regressions.
    assert_accepts_and_wraps("y ~ cyclic(t)", &data, "t");
}

#[test]
fn tensor_periodic_margin_without_explicit_period_rejected() {
    init_parallelism();
    let data = make_tensor_data(80, 19);
    assert_rejects_missing_period("y ~ te(theta, h, periodic=[0])", &data);
    assert_rejects_missing_period("y ~ te(theta, h, bc=['periodic', 'natural'])", &data);
}

#[test]
fn periodic_with_explicit_period_matches_truth() {
    init_parallelism();
    // Data on [0, 2π], truth period 2π. With explicit period=2π, fit must
    // recover well.
    let data = make_data_on((0.0, TAU), TAU, 300, 11);
    let fit = fit_standard(
        "y ~ s(t, periodic=true, period=6.283185307179586)",
        &data,
        &config("gaussian"),
    );
    let probes: Vec<f64> = (0..50).map(|i| TAU * (i as f64) / 49.0).collect();
    let pred = eta_at(&fit, 2, &[(0, &probes)]);
    let truth: Vec<f64> = probes.iter().map(|t| t.sin()).collect();
    let sumsq: f64 = pred
        .iter()
        .zip(truth.iter())
        .map(|(p, t)| (p - t).powi(2))
        .sum();
    let rmse = (sumsq / pred.len() as f64).sqrt();
    eprintln!("[per-explicit] rmse vs truth = {rmse:.4}");
    assert!(
        rmse < 0.1,
        "explicit period=2π fit should recover sin(t): rmse={rmse:.4}"
    );
}
