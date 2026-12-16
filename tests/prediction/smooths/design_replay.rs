//! The design that is rebuilt from a fit's saved terms against the fit's own.

use crate::common::{config, eta_at, fit_standard};
use csv::StringRecord;
use gam::encode_recordswith_inferred_schema;
use gam::matrix::LinearOperator;
use gam::smooth::{TermCollectionSpec, build_term_collection_design};
use gam::test_support::rng::{Distributions, TestRng};
use std::f64::consts::PI;

/// At the training rows both give the same linear predictor, for every basis. Other
/// knots, another centring or another column order would show here. The terms go
/// through JSON first, as in a saved model.
#[test]
fn saved_terms_rebuild_the_design_of_the_fit() {
    let n = 240;
    let mut rng = TestRng::new(229);
    let rows = (0..n)
        .map(|i| {
            let unit = |i: usize| 0.01 + 0.98 * i as f64 / (n - 1) as f64;
            let (x, z, level) = (unit(i), unit(7 * i % n), i % 4);
            let signal = (2.0 * PI * x).sin();
            let y = signal * (0.6 + z) + 0.3 * level as f64 + 0.05 * rng.normal();
            let count = rng.poisson((1.5 + signal).exp());
            StringRecord::from(vec![
                x.to_string(),
                z.to_string(),
                format!("g{level}"),
                y.to_string(),
                count.to_string(),
            ])
        })
        .collect();
    let headers = ["x", "z", "g", "y", "count"].map(String::from).to_vec();
    let data = encode_recordswith_inferred_schema(headers, rows).expect("the data");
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
        ("gaussian", "y ~ s(x, by=g)"),
        ("gaussian", "y ~ s(x, g, bs='fs', k=6)"),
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
