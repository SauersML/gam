//! Smooths that are periodic in one covariate or in two.

use crate::common::recovery::{Truth, assert_recovery};
use crate::common::{config, dataset, eta_at, fit_standard, grid, refusal};
use gam::test_support::rng::{Distributions, TestRng};
use gam_math::special::logistic;
use std::f64::consts::{PI, TAU};

/// `n` random rows with one angle.
fn circle(n: usize) -> Vec<Vec<f64>> {
    let mut rng = TestRng::new(59);
    (0..n).map(|_| vec![TAU * rng.unit()]).collect()
}

/// Rows of an angle and a height in [-1, 1], on a grid.
fn cylinder(angles: usize, heights: usize) -> Vec<Vec<f64>> {
    let height = |j: usize| 2.0 * j as f64 / (heights - 1) as f64 - 1.0;
    let rows = (0..angles * heights).map(|i| (i / heights, i % heights));
    rows.map(|(i, j)| vec![TAU * i as f64 / angles as f64, height(j)]).collect()
}

/// Rows of two angles on a grid.
fn torus(n: usize) -> Vec<Vec<f64>> {
    let angle = |i: usize| TAU * i as f64 / n as f64;
    (0..n * n).map(|i| vec![angle(i / n), angle(i % n)]).collect()
}

/// The same with a row at both ends of each period, so the observed range is the period.
fn closed_torus(n: usize) -> Vec<Vec<f64>> {
    let angles: Vec<f64> = grid(n).iter().map(|u| TAU * u).collect();
    (0..n * n).map(|i| vec![angles[i / n], angles[i % n]]).collect()
}

const WAVE: Truth = |t| 1.0 + t[0].cos() + 0.3 * (2.0 * t[0]).sin();
const COSINE: Truth = |t| t[0].cos();
const TUBE: Truth = |p| {
    let (t, h) = (p[0], p[1]);
    1.0 + 0.6 * t.cos() + 0.3 * (2.0 * t).sin() + 0.4 * h + 0.25 * t.cos() * h
};
const DOUGHNUT: Truth = |p| 0.5 + 0.7 * p[0].cos() + 0.3 * p[1].sin() - 0.2 * (p[0] + p[1]).cos();

#[test]
fn circle_smooths_recover_the_truth() {
    let pulse: Truth = |t| (-((t[0] - PI) / 0.15).powi(2)).exp();
    let cases: [(&str, Truth); 13] = [
        ("y ~ s(t, periodic=true, period=2*pi)", WAVE),
        ("y ~ s(t, periodic=true, period=2*pi, k=21, degree=1)", WAVE),
        ("y ~ s(t, periodic=true, period=2*pi, k=12, degree=2)", WAVE),
        ("y ~ s(t, periodic=true, period=2*pi, k=13, degree=3)", WAVE),
        ("y ~ s(t, periodic=true, period=2*pi, k=14, degree=4)", WAVE),
        ("y ~ s(t, periodic=true, period=2*pi, k=15, degree=5)", WAVE),
        ("y ~ s(t, periodic=true, period=2*pi, k=80)", COSINE),
        ("y ~ s(t, periodic=true, period=2*pi, k=30)", |t| (4.0 * t[0]).sin()),
        ("y ~ s(t, periodic=true, period=2*pi, k=40)", pulse),
        ("y ~ s(t, periodic=true, period=2*pi, k=20)", |_| 3.5),
        ("y ~ cyclic(t, origin=0, period=2*pi)", WAVE),
        ("y ~ cyclic(t, k=8, period=2*pi)", COSINE),
        ("y ~ s(t, bs=cyclic, period=2*pi)", WAVE),
    ];
    let probes: Vec<Vec<f64>> = grid(50).into_iter().map(|t| vec![TAU * t]).collect();
    assert_recovery(&["t"], &circle(300), &probes, 0.05, &cases);
    for n in [20, 50, 100] {
        assert_recovery(&["t"], &circle(n), &probes, 0.1, &cases[..1]);
    }
}

/// The predicted tensor product once had one column too many for each periodic
/// covariate (#498).
#[test]
fn cylinder_and_torus_smooths_recover_the_truth() {
    let cases: [(&str, Truth); 6] = [
        ("y ~ te(t, h, period=[2*pi, None], k=8)", TUBE),
        ("y ~ te(t, h, period=[2*pi, None], origin=[0, None], k=8)", TUBE),
        ("y ~ s(t, h, periodic=[0], period=[2*pi, None], k=8)", TUBE),
        ("y ~ te(t, h, periodic=[0], period=[2*pi, None], k=6)", |p| p[0].cos() * p[1]),
        ("y ~ te(t, h, periodic=[0], period=[2*pi, None], k=6)", |p| p[0].cos()),
        ("y ~ te(t, h, periodic=[0], period=[2*pi, None], k=6)", |p| 0.5 + 0.4 * p[1]),
    ];
    assert_recovery(&["t", "h"], &cylinder(24, 8), &cylinder(11, 5), 0.05, &cases);
    let cases: [(&str, Truth); 1] =
        [("y ~ te(t, h, periodic=[0], period=[2*pi, None], k=4)", |p| p[0].cos() + 0.4 * p[1])];
    for (angles, heights) in [(8, 4), (12, 5)] {
        assert_recovery(&["t", "h"], &cylinder(angles, heights), &cylinder(7, 3), 0.05, &cases);
    }
    let cases: [(&str, Truth); 2] = [
        ("y ~ te(u, v, period=[2*pi, 2*pi], k=5)", DOUGHNUT),
        ("y ~ s(u, v, periodic=[0,1], period=[2*pi, 2*pi], k=6)", DOUGHNUT),
    ];
    assert_recovery(&["u", "v"], &torus(20), &torus(7), 0.05, &cases);
    // These margins name no period (#1776).
    let cases: [(&str, Truth); 1] = [("y ~ te(u, v, bs=c('cyclic','cyclic'))", DOUGHNUT)];
    assert_recovery(&["u", "v"], &closed_torus(21), &torus(7), 0.05, &cases);
}

/// A value depends on the place on the circle alone, and the two sides of the seam
/// have one slope. An earlier basis for new rows had a jump of 7 % at the seam.
#[test]
fn circle_smooths_wrap_at_their_period() {
    // The covariate covers `share` of the period, from the origin on.
    let cases = [
        ("s(t, periodic=true, period=7, origin=5)", 5.0, 7.0, 1.0),
        ("s(t, periodic=true, period=2*pi, origin=-3.141592653589793)", -PI, TAU, 1.0),
        ("s(t, periodic=true, period=2*pi)", 0.0, TAU, 0.5),
        ("cyclic(t, k=10, period=2*pi)", 0.0, TAU, 0.8),
        ("cyclic(t, k=10, origin=0, period=2*pi)", 0.0, TAU, 0.8),
        // The observed range is the period of a smooth that names none.
        ("cyclic(t)", 2.0, 3.0, 1.0),
        ("duchon(t, periodic=true)", 2.0, 3.0, 1.0),
        ("duchon(t, periodic=true, k=18)", 0.0, TAU, 1.0),
    ];
    for (term, origin, period, share) in cases {
        let mut rng = TestRng::new(11);
        let t: Vec<f64> = grid(200).iter().map(|u| origin + period * share * u).collect();
        let y: Vec<f64> = t
            .iter()
            .map(|t| WAVE(&[TAU * (t - origin) / period]) + 0.05 * rng.normal())
            .collect();
        let data = dataset(&[("t", &t), ("y", &y)]);
        let fit = fit_standard(&format!("y ~ {term}"), &data, &config("gaussian"));
        let at = |turns: f64| {
            let t: Vec<f64> = grid(9).iter().map(|u| origin + period * (u + turns)).collect();
            eta_at(&fit, 2, &[(0, &t)])
        };
        let first = at(0.0);
        // Without data in a part of the period, the values are only bounded.
        let limit = if share < 1.0 { 10.0 } else { 0.2 };
        for (u, value) in grid(9).iter().zip(&first) {
            let gap = (value - WAVE(&[TAU * u])).abs();
            assert!(gap < limit, "{term}: {value} at {u} of the period, off by {gap}");
        }
        for turns in [-2.0, -1.0, 1.0, 2.0] {
            for (value, other) in first.iter().zip(at(turns)) {
                let gap = (value - other).abs();
                assert!(gap < 1e-8, "{term}: {value} is {other} after {turns} turns");
            }
        }
        let step = 1e-5 * period;
        let seam = [origin, origin + step, origin + period - step, origin + period];
        let at = eta_at(&fit, 2, &[(0, &seam)]);
        let slopes = [(at[1] - at[0]) / step, (at[3] - at[2]) / step];
        assert!((slopes[0] - slopes[1]).abs() < 1e-2, "{term}: the slopes are {slopes:?}");
    }
}

#[test]
fn cylinder_and_torus_smooths_wrap() {
    let cases: [(&str, Vec<Vec<f64>>, Truth, &[[f64; 2]]); 3] = [
        (
            "y ~ te(a, b, period=[2*pi, None], k=5)",
            cylinder(20, 6),
            TUBE,
            &[[-2.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [2.0, 0.0]],
        ),
        (
            "y ~ te(a, b, period=[2*pi, 2*pi], k=5)",
            torus(16),
            DOUGHNUT,
            &[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, -1.0], [2.0, -2.0]],
        ),
        (
            "y ~ te(a, b, bs=c('cyclic','cyclic'))",
            closed_torus(17),
            DOUGHNUT,
            &[[1.0, 0.0], [0.0, 1.0], [-1.0, 2.0]],
        ),
    ];
    for (formula, rows, truth, turns) in cases {
        let [a, b] = [0, 1].map(|j| rows.iter().map(|row| row[j]).collect::<Vec<f64>>());
        let y: Vec<f64> = rows.iter().map(|row| truth(row)).collect();
        let data = dataset(&[("a", &a), ("b", &b), ("y", &y)]);
        let fit = fit_standard(formula, &data, &config("gaussian"));
        let at = |[across, along]: [f64; 2]| {
            let a = [0.0, 0.7, 1.9, 3.1, 4.5, 6.0].map(|a| a + across * TAU);
            let b = [-0.5, 0.0, 0.3, -0.8, 0.6, 0.0].map(|b| b + along * TAU);
            eta_at(&fit, 3, &[(0, &a), (1, &b)])
        };
        for &turn in turns {
            for (value, other) in at([0.0, 0.0]).into_iter().zip(at(turn)) {
                assert!((value - other).abs() < 1e-8, "{formula}: {value}, {other} at {turn:?}");
            }
        }
    }
}

/// The place where the period starts is the user's choice, not a property of the data
/// (#1593). The knots start there, so this holds for a shift by whole knots.
#[test]
fn a_cyclic_fit_does_not_depend_on_where_the_period_starts() {
    let rows = circle(300);
    let t: Vec<f64> = rows.iter().map(|row| row[0]).collect();
    let mut rng = TestRng::new(1593);
    let y: Vec<f64> = rows.iter().map(|row| WAVE(row) + 0.2 * rng.normal()).collect();
    let data = dataset(&[("t", &t), ("y", &y)]);
    let angles: Vec<f64> = grid(120).iter().map(|u| TAU * u).collect();
    let curve = |knots: f64| {
        let origin = knots * TAU / 8.0;
        let formula = format!("y ~ cyclic(t, k=8, origin={origin}, period=2*pi)");
        eta_at(&fit_standard(&formula, &data, &config("gaussian")), 2, &[(0, &angles)])
    };
    let first = curve(0.0);
    for knots in [1.0, 2.0, 5.0] {
        for (value, other) in first.iter().zip(curve(knots)) {
            assert!((value - other).abs() < 1e-3, "{value} is {other} from knot {knots}");
        }
    }
}

#[test]
fn cylinder_smooths_recover_a_probability_and_a_rate() {
    let rows = cylinder(30, 20);
    let [t, h] = [0, 1].map(|j| rows.iter().map(|row| row[j]).collect::<Vec<f64>>());
    let mut rng = TestRng::new(1263);
    // Six functions around the cylinder; four would not see the second harmonic.
    // A constant probability would miss by 0.07, and a constant rate by 2.
    let chance: Truth =
        |p| logistic(1.65 * p[0].cos() - 0.75 * (2.0 * p[0]).sin() + 0.9 * p[1]);
    let rate: Truth = |p| (1.5 + 0.4 * p[0].cos() + 0.2 * p[1]).exp();
    let outcomes: Vec<f64> =
        rows.iter().map(|row| f64::from(rng.unit() < chance(row))).collect();
    let counts: Vec<f64> = rows.iter().map(|row| rng.poisson(rate(row)) as f64).collect();
    let cases: [(&str, usize, &[f64], Truth, fn(f64) -> f64, f64); 2] = [
        ("binomial", 6, &outcomes, chance, logistic, 0.02),
        ("poisson", 4, &counts, rate, f64::exp, 0.5),
    ];
    for (family, k, y, truth, inverse_link, bound) in cases {
        let data = dataset(&[("t", &t), ("h", &h), ("y", y)]);
        let formula = format!("y ~ te(t, h, periodic=[0], period=[2*pi, None], k={k})");
        let fit = fit_standard(&formula, &data, &config(family));
        let predicted = eta_at(&fit, 3, &[(0, &t), (1, &h)]);
        let squares = rows.iter().zip(predicted);
        let squares = squares.map(|(row, eta)| (inverse_link(eta) - truth(row)).powi(2));
        let error = squares.sum::<f64>() / rows.len() as f64;
        assert!(error < bound, "{family}: the mean squared error is {error}, over {bound}");
    }
}

/// The observed range is not a period, so `periodic=true` asks for one. An option that
/// is misspelt or no number was once dropped (#815, #816).
#[test]
fn incomplete_periods_are_refused() {
    let data = dataset(&[("t", &grid(60)), ("h", &grid(60)), ("y", &grid(60))]);
    for (term, reason) in [
        ("s(t, periodic=true)", "period"),
        ("te(t, h, periodic=[0])", "period"),
        ("s(t, periodic=true, period=1, k=12, degree=0)", "degree=0"),
        ("cyclic(t, period=banana)", "period"),
        ("cyclic(t, perdiod=1)", "`perdiod`"),
    ] {
        let error = refusal(&format!("y ~ {term}"), &data);
        assert!(error.contains(reason), "{term}: {error}");
    }
}
