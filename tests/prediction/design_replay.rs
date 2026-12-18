//! The design that is rebuilt from a fit's saved terms against the fit's own.

use crate::common::{config, eta_at, fit_standard, grid, numbers, table};
use gam::matrix::LinearOperator;
use gam::smooth::{TermCollectionSpec, build_term_collection_design};
use gam::test_support::reference::rmse;
use gam::test_support::rng::{Distributions, TestRng};
use std::f64::consts::PI;

/// The names of four levels, in turn.
fn levels(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("g{}", i % 4)).collect()
}

/// At the training rows both give the same linear predictor, for every basis. Other
/// knots, another centring or another column order would show here. The terms go
/// through JSON first, as in a saved model.
#[test]
fn saved_terms_rebuild_the_design_of_the_fit() {
    let n = 240;
    let mut rng = TestRng::new(229);
    let unit = |i: usize| 0.01 + 0.98 * i as f64 / (n - 1) as f64;
    let [mut x, mut z, mut y, mut count] = [const { Vec::new() }; 4];
    for i in 0..n {
        x.push(unit(i));
        z.push(unit(7 * i % n));
        let signal = (2.0 * PI * x[i]).sin();
        y.push(signal * (0.6 + z[i]) + 0.3 * (i % 4) as f64 + 0.05 * rng.normal());
        count.push(rng.poisson((1.5 + signal).exp()) as f64);
    }
    let data = table(&[
        ("x", numbers(&x)),
        ("z", numbers(&z)),
        ("g", levels(n)),
        ("y", numbers(&y)),
        ("count", numbers(&count)),
    ]);
    // The rebuilt design may not read a response.
    let mut covariates = data.values.clone();
    covariates.slice_mut(ndarray::s![.., 3..]).fill(0.0);

    let cases = [
        ("gaussian", "y ~ s(x, k=10)"),
        ("gaussian", "y ~ s(x, bs='tps', k=10)"),
        ("gaussian", "y ~ s(x, bs='ps', k=10)"),
        ("gaussian", "y ~ s(x, bs='cr', k=10)"),
        ("gaussian", "y ~ s(x, bs='cyclic', k=10)"),
        ("gaussian", "y ~ s(x, bs='duchon', k=10)"),
        ("gaussian", "y ~ matern(x)"),
        ("gaussian", "y ~ duchon(x)"),
        ("gaussian", "y ~ te(x, z, k=5)"),
        ("gaussian", "y ~ ti(x, z, k=5)"),
        ("gaussian", "y ~ s(x) + te(x, z)"),
        ("gaussian", "y ~ s(x, by=g)"),
        ("gaussian", "y ~ s(x, by=g, bs='matern', k=15)"),
        ("gaussian", "y ~ s(x, by=g, bs='duchon', k=15)"),
        ("gaussian", "y ~ s(x, g, bs='fs', k=6)"),
        ("gaussian", "y ~ sz(x, g)"),
        // The second smooth gives up the columns that the first one has.
        ("gaussian", "y ~ s(x) + s(g, x, bs='sz')"),
        ("gaussian", "y ~ s(x) + fs(x, g)"),
        ("gaussian", "y ~ s(g, bs='re')"),
        ("poisson", "count ~ s(x, k=10)"),
    ];
    let mut failures = Vec::new();
    for (family, formula) in cases {
        let fit = fit_standard(formula, &data, &config(family));
        let saved = serde_json::to_string(&fit.resolvedspec).expect("the terms as JSON");
        let terms: TermCollectionSpec = serde_json::from_str(&saved).expect("the saved terms");
        let rebuilt = build_term_collection_design(covariates.view(), &terms);
        let rebuilt = rebuilt.expect("the rebuilt design").design.apply(&fit.fit.beta);
        let fitted = fit.design.design.apply(&fit.fit.beta);
        let gap = (&fitted - &rebuilt).fold(0.0, |worst: f64, d| worst.max(d.abs()));
        let same = (&fitted - &rebuilt).iter().all(|d| d.abs() <= 1e-9);
        if !same {
            failures.push(format!("{formula}: {gap:.1e}"));
        }
        // Just outside the data a smooth stays near the range of `y`.
        if ["y ~ s(x, k=10)", "y ~ matern(x)", "y ~ duchon(x)"].contains(&formula) {
            let outside = eta_at(&fit, 5, &[(0, &[-0.10, -0.05, 1.05, 1.10])]);
            assert!(outside.iter().all(|eta| eta.abs() <= 5.0), "{formula}: {outside:?}");
        }
    }
    assert!(failures.is_empty(), "the rebuilt predictor differs\n{}", failures.join("\n"));
}

/// Each level has a wave of another frequency. Terms that forget their basis or their
/// levels give all of them one curve, or none (#700, #704, #978). Beside `s(x)` the smooths of
/// the levels once lost all their columns.
#[test]
fn each_level_has_its_own_curve_at_new_points() {
    let mut rng = TestRng::new(704);
    let wave = |level: usize, x: f64| ((level as f64 + 2.0) * PI * x).sin();
    let x: Vec<f64> = (0..240).map(|_| rng.unit()).collect();
    let y: Vec<f64> =
        x.iter().enumerate().map(|(i, &x)| wave(i % 4, x) + 0.08 * rng.normal()).collect();
    let data = table(&[("x", numbers(&x)), ("g", levels(240)), ("y", numbers(&y))]);
    let points = grid(50);
    for terms in [
        "s(x) + s(g, x, bs='sz')",
        "s(x) + fs(x, g)",
        "s(x) + s(x, by=g)",
        "s(x, by=g, bs='matern', k=15)",
        "s(x, by=g, bs='duchon', k=15)",
    ] {
        let fit = fit_standard(&format!("y ~ {terms}"), &data, &config("gaussian"));
        for level in 0..4 {
            let code = [data.values[[level, 1]]; 50];
            let curve = eta_at(&fit, 3, &[(0, &points), (1, &code)]);
            let truth: Vec<f64> = points.iter().map(|&x| wave(level, x)).collect();
            let miss = rmse(&curve, &truth);
            eprintln!("{terms}, level {level}: {miss:.3}");
            // Two of the waves are 1 apart.
            assert!(miss < 0.2, "`{terms}` misses level {level} by {miss}");
        }
    }
}
