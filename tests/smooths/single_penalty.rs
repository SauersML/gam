//! `s(x, double_penalty=false)` is fitted like every other smooth, at every size.

use crate::common::{config, dataset, eta_at, fit_standard, grid, noisy_curve};
use gam::test_support::reference::rmse;
use std::f64::consts::TAU;

/// Where the basis can follow the curve, the mean squared error of a fit is near `σ²·edf/n`, bias
/// included. What the basis cannot follow comes on top: `k` straight pieces miss a sine of `p`
/// periods by about `(2πp/k)⁴/1440`, less than the noise's share for one period, but not for five.
#[test]
fn a_smooth_with_one_penalty_is_as_right_as_its_degrees_of_freedom_allow() {
    const NOISE: f64 = 0.3;
    for (options, n, periods) in [
        ("", 200, 5.0),
        ("", 4_000, 5.0),
        ("", 200_000, 5.0),
        ("bs=ps, degree=1, penalty_order=1, ", 4_000, 1.0),
        ("bs=ps, degree=5, penalty_order=3, ", 4_000, 5.0),
    ] {
        let truth = |x: f64| (periods * TAU * x).sin();
        let [x, y] = noisy_curve(n, n as u64, NOISE, truth);
        let formula = format!("y ~ s(x, {options}double_penalty=false)");
        let fit = fit_standard(&formula, &dataset(&[("x", &x), ("y", &y)]), &config("gaussian"));
        let at: Vec<f64> = grid(400).iter().map(|share| 0.02 + 0.96 * share).collect();
        let want: Vec<f64> = at.iter().map(|&x| truth(x)).collect();
        let error = rmse(&eta_at(&fit, 2, &[(0, &at)]), &want).powi(2);
        let edf = fit.fit.edf_total().expect("the degrees of freedom");
        let variance = NOISE * NOISE * edf / n as f64;
        let case = format!("{formula}, {n} rows, {periods} periods: {edf:.1} degrees of freedom");
        println!("{case}, squared error {error:.2e} for {variance:.2e}");
        assert!(edf > 2.0 * periods && edf < n as f64 / 4.0, "{case}");
        assert!(error < 2.0 * variance, "{case}, squared error {error:.2e} for {variance:.2e}");
    }
}
