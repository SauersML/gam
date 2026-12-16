//! The one-dimensional default smooths on curves that are hard for a smoother.

use crate::common::{config, dataset, eta_at, fit_standard, grid, noisy_curve};
use gam::smooth::build_term_collection_design;
use ndarray::Array2;
use std::f64::consts::TAU;

const DEFAULTS: [&str; 3] = ["s(x)", "matern(x)", "duchon(x)"];

struct Curve {
    name: &'static str,
    truth: fn(f64) -> f64,
    n: usize,
    sd: f64,
    /// Bounds on the root mean square error and on the greatest error.
    bounds: [f64; 2],
    /// Terms to fit besides the defaults.
    terms: &'static [&'static str],
}

const CURVES: [Curve; 8] = [
    Curve {
        name: "a narrow bump",
        truth: |x| (-(x - 0.5).powi(2) / 0.005).exp(),
        n: 300,
        sd: 0.05,
        bounds: [0.05, 0.3],
        terms: &["matern(x, nu=5/2)"],
    },
    Curve {
        name: "a bump and a dip",
        truth: |x| (-(x - 0.3).powi(2) / 0.01).exp() - (-(x - 0.75).powi(2) / 0.01).exp(),
        n: 240,
        sd: 0.05,
        bounds: [0.05, 0.4],
        terms: &[],
    },
    Curve {
        name: "a step",
        truth: |x| if x > 0.5 { 1.0 } else { 0.0 },
        n: 240,
        sd: 0.1,
        bounds: [0.15, 0.5],
        terms: &[],
    },
    Curve {
        name: "a cubic",
        truth: |x| 0.5 + 1.2 * x - 1.5 * x * x + 0.8 * x * x * x,
        n: 240,
        sd: 0.05,
        bounds: [0.03, 0.1],
        terms: &[],
    },
    Curve {
        name: "a line in few rows",
        truth: |x| 0.5 + 1.4 * x,
        n: 18,
        sd: 0.05,
        bounds: [0.05, 0.15],
        terms: &[],
    },
    Curve {
        name: "a constant",
        truth: |_| 0.7,
        n: 200,
        sd: 0.05,
        bounds: [0.02, 0.05],
        terms: &[],
    },
    Curve {
        name: "a wave with little noise",
        truth: |x| (TAU * x).sin(),
        n: 400,
        sd: 0.01,
        bounds: [0.005, 0.03],
        terms: &[],
    },
    // Twenty centers were once worse than both fifty and the default.
    Curve {
        name: "two waves",
        truth: |x| (2.0 * TAU * x).sin(),
        n: 240,
        sd: 0.1,
        bounds: [0.05, 0.2],
        terms: &["duchon(x, centers=20)", "duchon(x, centers=50)", "duchon(x, centers=100)"],
    },
];

#[test]
fn default_smooths_recover_difficult_curves() {
    let mut failures = Vec::new();
    for Curve { name, truth, n, sd, bounds, terms } in CURVES {
        let [x, y] = noisy_curve(n, 23, sd, truth);
        let data = dataset(&[("x", &x), ("y", &y)]);
        let mut points: Vec<f64> = grid(400).iter().map(|u| 0.01 + 0.98 * u).collect();
        if name == "a step" {
            points.retain(|x| (x - 0.5).abs() > 0.02);
        }
        for term in DEFAULTS.iter().chain(terms) {
            let fit = fit_standard(&format!("y ~ {term}"), &data, &config("gaussian"));
            let predicted = eta_at(&fit, 2, &[(0, &points)]);
            let errors = predicted.iter().zip(&points).map(|(value, &x)| (value - truth(x)).abs());
            let (mut squares, mut greatest) = (0.0, 0.0_f64);
            for error in errors {
                squares += error * error;
                greatest = greatest.max(error);
            }
            let found = [(squares / points.len() as f64).sqrt(), greatest];
            if !(found[0] <= bounds[0] && found[1] <= bounds[1]) {
                failures.push(format!("{term} on {name}: {found:.4?} against {bounds:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Forty rows at each of five places.
#[test]
fn a_smooth_of_repeated_values_recovers_the_truth() {
    let places = [0.1, 0.3, 0.5, 0.7, 0.9];
    let truth = |x: f64| (TAU * x).sin();
    let [_, noise] = noisy_curve(200, 83, 0.05, |_| 0.0);
    let x: Vec<f64> = (0..200).map(|i| places[i % 5]).collect();
    let y: Vec<f64> = x.iter().zip(&noise).map(|(&x, noise)| truth(x) + noise).collect();
    let data = dataset(&[("x", &x), ("y", &y)]);
    let fit = fit_standard("y ~ s(x, k=4)", &data, &config("gaussian"));
    for (x, value) in places.into_iter().zip(eta_at(&fit, 2, &[(0, &places)])) {
        assert!((value - truth(x)).abs() < 0.1, "{value} at {x}, not {}", truth(x));
    }
}

#[test]
fn a_smooth_of_a_constant_response_is_that_constant() {
    let x: Vec<f64> = grid(61)[..60].iter().map(|u| TAU * u).collect();
    let data = dataset(&[("x", &x), ("y", &[1.7; 60])]);
    for term in ["cyclic(x, period_start=0, period_end=2*pi)", "s(x)"] {
        let fit = fit_standard(&format!("y ~ {term}"), &data, &config("gaussian"));
        for value in eta_at(&fit, 2, &[(0, &x)]) {
            assert!((value - 1.7).abs() < 1e-8, "{term}: {value}");
        }
    }
}

/// Neither the basis nor the smoothing parameter may prefer one end.
#[test]
fn a_smooth_of_symmetric_data_is_symmetric() {
    let half: Vec<f64> = grid(120).iter().map(|u| 0.001 + 0.498 * u).collect();
    let x: Vec<f64> = half.iter().flat_map(|d| [0.5 - d, 0.5 + d]).collect();
    let y: Vec<f64> = half.iter().flat_map(|d| [-(TAU * d).cos(); 2]).collect();
    let data = dataset(&[("x", &x), ("y", &y)]);
    for term in DEFAULTS {
        let fit = fit_standard(&format!("y ~ {term}"), &data, &config("gaussian"));
        let side = |sign: f64| {
            let x: Vec<f64> = grid(20).iter().map(|u| 0.5 + sign * (0.05 + 0.4 * u)).collect();
            eta_at(&fit, 2, &[(0, &x)])
        };
        for (left, right) in side(-1.0).into_iter().zip(side(1.0)) {
            assert!((left - right).abs() < 0.02, "{term}: {left} and {right}");
        }
    }
}

#[test]
fn prediction_rows_that_are_not_finite_are_refused() {
    let rows = 0..240;
    let turn: Vec<f64> = rows.clone().map(|i| TAU * f64::from(i % 24) / 24.0).collect();
    let height: Vec<f64> = rows.clone().map(|i| f64::from(i / 24) / 9.0).collect();
    let y: Vec<f64> = turn.iter().zip(&height).map(|(t, h)| t.cos() + 0.4 * h).collect();
    let data = dataset(&[("t", &turn), ("h", &height), ("y", &y)]);
    for (term, width) in [
        ("s(t, periodic=true, period=2*pi)", 1),
        ("te(t, h, periodic=[0], period=[2*pi, None], k=5)", 2),
        ("sphere(h, t, k=20, radians=true)", 2),
        ("sphere(h, t, degree=4, radians=true)", 2),
    ] {
        let fit = fit_standard(&format!("y ~ {term}"), &data, &config("gaussian"));
        for column in 0..width {
            for value in [f64::NAN, f64::INFINITY] {
                let mut row = Array2::from_elem((1, 3), 0.5);
                row[[0, column]] = value;
                let error = build_term_collection_design(row.view(), &fit.resolvedspec)
                    .expect_err("a value that is not finite");
                let text = error.to_string().to_lowercase();
                assert!(text.contains("finite") || text.contains("nan"), "{term}: {error}");
            }
        }
    }
}
