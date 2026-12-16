//! With a fixed design a Gaussian fit needs its rows once, for `XᵀWX`. A value of the
//! criterion at other smoothing parameters then costs the same for any number of rows (#1033).

use crate::common::outer_criterion::Problem;

use crate::common::{dataset, grid};

use std::f64::consts::TAU;

#[test]
fn a_value_of_the_criterion_does_not_cost_more_with_more_rows_1033() {
    let [few, many] = [20_000, 320_000].map(|n: usize| {
        let x = grid(n);
        let z: Vec<f64> = (0..n).map(|i| x[(7 * i + 3) % n]).collect();
        let y: Vec<f64> = (0..n)
            .map(|i| (TAU * x[i]).sin() + 0.5 * (2.0 * TAU * z[i]).cos() + 0.01 * (i as f64).sin())
            .collect();
        let formula = "y ~ s(x, k=16, double_penalty=false) + s(z, k=16, double_penalty=false)";
        let data = dataset(&[("x", &x), ("z", &z), ("y", &y)]);
        let points: Vec<Vec<f64>> =
            grid(24).iter().map(|u| vec![-4.0 + 7.0 * u, 3.0 - 5.0 * u]).collect();
        Problem::from_formula(formula, &data, "gaussian").seconds_per_value(&points)
    });
    eprintln!("{few:.2e} s with 20,000 rows, {many:.2e} s with 320,000");
    // A pass over the rows for each value costs sixteen times as much.
    assert!(many < 4.0 * few, "{few:.2e} s with 20,000 rows, {many:.2e} s with 320,000");
}

