//! End conditions of a one-dimensional B-spline smooth. A clamped end has slope zero.
//! An anchored end has slope zero and a fixed value: 0 here, other values in
//! `bspline_nonzero_anchor_affine_2297` of gam-models.

use crate::common::recovery::{Truth, assert_recovery};
use crate::common::{config, dataset, eta_at, fit_standard, grid, refusal, term_spec};
use gam::matrix::LinearOperator;
use gam::test_support::rng::TestRng;
use gam::{ErrorCategory, fit_from_formula};
use std::f64::consts::TAU;

const ENDS: [&str; 3] = ["free", "clamped", "anchored"];

/// The design for new rows once had two columns more than the fit, and once an
/// intercept that the anchor had removed (#1265).
#[test]
fn every_pair_of_end_conditions_holds_at_the_ends() {
    // This truth breaks both conditions at both ends.
    let mut rng = TestRng::new(7);
    let x = grid(200);
    let y: Vec<f64> =
        x.iter().map(|x| (TAU * x).sin() + x + 0.3 + 0.05 * rng.normal()).collect();
    let data = dataset(&[("x", &x), ("y", &y)]);
    let step = 1e-6;
    for left in ENDS {
        for right in ENDS {
            let formula = format!("y ~ s(x, k=10, bc_left={left}, bc_right={right})");
            let fit = fit_standard(&formula, &data, &config("gaussian"));
            let fitted = fit.design.design.apply(&fit.fit.beta);
            let replayed = eta_at(&fit, 2, &[(0, &x)]);
            for (fitted, replayed) in fitted.iter().zip(&replayed) {
                assert!((fitted - replayed).abs() < 1e-9, "{formula}: {fitted} became {replayed}");
            }
            let at = eta_at(&fit, 2, &[(0, &[0.0, step, 1.0 - step, 1.0])]);
            let slopes = [(at[1] - at[0]) / step, (at[3] - at[2]) / step];
            for (end, value, slope) in [(left, at[0], slopes[0]), (right, at[3], slopes[1])] {
                let holds = match end {
                    "free" => slope.abs() > 1.0,
                    "clamped" => slope.abs() < 1e-3 && value.abs() > 0.05,
                    _ => slope.abs() < 1e-3 && value.abs() < 1e-9,
                };
                assert!(holds, "{formula}: a {end} end has value {value:e} and slope {slope:e}");
            }
        }
    }
}

/// Down to the least `k` that leaves a free coefficient. The small bases hold their truths
/// exactly.
#[test]
fn smooths_with_end_conditions_recover_the_truth() {
    // Value and slope are zero at both ends, so every condition allows this truth.
    let bump: Truth = |row| 16.0 * (row[0] * (1.0 - row[0])).powi(2);
    // The cubic with slope zero at both ends, and the spline with a knot at 1/2 and value zero
    // there too.
    let rise: Truth = |row| row[0] * row[0] * (3.0 - 2.0 * row[0]);
    let arch: Truth = |row| {
        let u = row[0].min(1.0 - row[0]);
        4.0 * u * u * (3.0 - 4.0 * u)
    };
    let mut formulas = vec!["y ~ s(x, bc=clamped)".to_string(), "y ~ s(x, bc=anchored)".into()];
    for left in ENDS {
        for right in ENDS {
            formulas.push(format!("y ~ s(x, k=10, bc_left={left}, bc_right={right})"));
        }
    }
    formulas.push("y ~ s(x, bc=anchored, k=8)".to_string());
    let clamped = (4..8).map(|k| (format!("y ~ s(x, bc=clamped, k={k})"), rise));
    let anchored = [5, 7].map(|k| (format!("y ~ s(x, bc=anchored, k={k})"), arch));
    let small: Vec<(String, Truth)> = clamped.chain(anchored).collect();
    let mut cases: Vec<(&str, Truth)> = formulas.iter().map(|f| (f.as_str(), bump)).collect();
    cases.extend(small.iter().map(|(formula, truth)| (formula.as_str(), *truth)));
    let train: Vec<Vec<f64>> = grid(200).into_iter().map(|x| vec![x]).collect();
    let probes: Vec<Vec<f64>> = grid(20).into_iter().map(|x| vec![0.02 + 0.96 * x]).collect();
    assert_recovery(&["x"], &train, &probes, 0.05, &cases);
}

#[test]
fn every_name_of_an_end_condition_builds_the_same_smooth() {
    let data = dataset(&[("x", &grid(50)), ("y", &grid(50))]);
    let basis = |ends: &str| {
        let spec = term_spec(&format!("y ~ s(x, {ends}, k=10)"), &data).expect(ends);
        serde_json::to_string(&spec.smooth_terms[0].basis).expect("the basis as JSON")
    };
    let names = [
        vec!["bc_left=clamped", "bc_left=clamped, bc_right=free"],
        vec!["bc_right=clamped", "bc_left=free, bc_right=clamped"],
        vec!["bc=clamped", "bc_left=clamped, bc_right=clamped"],
        vec![
            "bc=anchored",
            "bc_left=anchored, bc_right=anchored",
            "bc=anchored, anchor_left=0, anchor_right=0",
        ],
    ];
    for same in &names {
        for other in &same[1..] {
            assert_eq!(basis(other), basis(same[0]), "`{other}` is not `{}`", same[0]);
        }
    }
    assert_ne!(basis(names[0][0]), basis(names[1][0]), "the left end is the right end");
}

/// With a free slope at the anchor the curve swung by 1.8 where the data are sparse.
#[test]
fn an_anchored_smooth_does_not_swing_where_the_data_are_sparse() {
    let truth = |x: f64| (TAU * x).sin() + 0.3 * x;
    let mut rng = TestRng::new(505);
    let x: Vec<f64> = (0..2020)
        .map(|i| if i < 20 { 0.5 * rng.unit() } else { 0.5 + 0.5 * rng.unit() })
        .collect();
    let y: Vec<f64> = x.iter().map(|&x| truth(x) + 0.05 * rng.normal()).collect();
    let data = dataset(&[("x", &x), ("y", &y)]);
    let probes: Vec<f64> = grid(100).iter().map(|x| 0.005 + 0.49 * x).collect();
    for (k, bound) in [(20, 1.3), (50, 2.0), (80, 2.0)] {
        let formula = format!("y ~ s(x, bc=anchored, k={k})");
        let fit = fit_standard(&formula, &data, &config("gaussian"));
        for (x, predicted) in probes.iter().zip(eta_at(&fit, 2, &[(0, &probes)])) {
            let error = (predicted - truth(*x)).abs();
            assert!(error < bound, "{formula}: {predicted} at {x} is off by {error}");
        }
    }
}

#[test]
fn impossible_end_conditions_are_refused() {
    let data = dataset(&[("x", &grid(150)), ("y", &grid(150))]);
    for condition in ["clamped", "anchored"] {
        for side in ["bc", "bc_left", "bc_right"] {
            let formula = format!("y ~ s(x, periodic=true, period=1, {side}={condition})");
            let error = refusal(&formula, &data);
            assert!(error.contains("endpoint boundary conditions"), "{formula}: {error}");
        }
    }
    // Two anchors take all four coefficients.
    let formula = "y ~ s(x, bc=anchored, k=4)";
    let error = fit_from_formula(formula, &data, &config("gaussian")).err().expect(formula);
    assert_eq!(error.error_category(), ErrorCategory::Formula, "{error}");
}
