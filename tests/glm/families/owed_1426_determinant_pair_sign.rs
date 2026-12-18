//! The criterion charges a fit for its complexity with `½ (log|H| - log|S|₊)`, so this has to
//! fall with `λ`. With the opposite sign a gamma fit followed the noise (#1426).

use crate::common::outer_criterion::Problem;
use crate::common::{dataset, grid};
use gam::test_support::capture_logs;
use gam::test_support::rng::{Distributions, TestRng};
use log::LevelFilter;
use std::f64::consts::TAU;

/// The number after `key=` in a line of the log.
fn number(line: &str, key: &str) -> f64 {
    let rest = line.split(&format!(" {key}=")).nth(1).expect("the key");
    rest.split(' ').next().expect("a value").parse().expect("a number")
}

#[test]
fn a_weak_penalty_costs_more_than_a_strong_one_1426() {
    let trace = capture_logs(LevelFilter::Debug, |line| line.contains("[LAML parts]"));
    let mut rng = TestRng::new(7);
    let x = grid(300);
    let mean = |x: f64| (0.6 * (TAU * x).sin() + 0.6).exp();
    let y: Vec<f64> = x.iter().map(|&x| mean(x) * rng.gamma(2.0, 0.5)).collect();
    let data = dataset(&[("x", &x), ("y", &y)]);
    let problem = Problem::from_formula("y ~ s(x, double_penalty=false)", &data, "gamma");
    let parts = [-6.0, -3.0, 0.0, 3.0, 6.0].map(|rho| {
        problem.cost(&[rho]).expect("the criterion");
        let line = trace.lines().pop().expect("the evaluation logs its parts");
        (number(&line, "logS"), number(&line, "half_diff"))
    });
    eprintln!("{parts:?}");
    for pair in parts.windows(2) {
        // log|λS|₊ is log|S|₊ and the rank times ρ.
        let rank = (pair[1].0 - pair[0].0) / 3.0;
        assert!(rank > 0.5 && (rank - rank.round()).abs() < 1e-5, "a rank of {rank}: {parts:?}");
        assert!(pair[1].1 < pair[0].1, "a stronger penalty costs more: {parts:?}");
    }
}
