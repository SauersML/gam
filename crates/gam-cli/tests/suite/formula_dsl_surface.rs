//! End-to-end CLI coverage of the formula DSL surface: intercept removal
//! (`0 + x`), backtick-quoted column names, `C()` refused in favour of `factor()`, the
//! `domain=[a, b]` spline option, and strict option parsing. Each case goes
//! through `gam fit` / `gam predict` exactly as a user would.

use crate::support::Scratch;
use gam::ErrorCategory::Formula;

/// Deterministic design: x on (0, 2], response with a nonzero intercept so an
/// origin fit and an intercept fit genuinely disagree.
fn linear_rows() -> (Vec<f64>, Vec<f64>) {
    let n = 40;
    let x: Vec<f64> = (1..=n).map(|i| 2.0 * i as f64 / n as f64).collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| 1.5 + 0.8 * xi + 0.1 * ((i * 7 % 11) as f64 - 5.0) / 5.0)
        .collect();
    (x, y)
}

fn table(x: &[f64], y: &[f64]) -> String {
    let rows = x.iter().zip(y).map(|(x, y)| format!("{y},{x}\n"));
    std::iter::once("y,x\n".to_string()).chain(rows).collect()
}

/// The posterior means of a fit to `train.csv` at its own rows.
fn fit_and_predict(scratch: &Scratch, csv: &str, formula: &str) -> Vec<f64> {
    scratch.write("train.csv", csv);
    scratch.gam(&["fit", "train.csv", formula, "--out", "model.gam"]);
    scratch.gam(&["predict", "model.gam", "train.csv", "--out", "predicted.csv"]);
    scratch.column("predicted.csv", "posterior_mean")
}

#[test]
fn zero_plus_x_is_least_squares_through_the_origin() {
    let (x, y) = linear_rows();
    let csv = table(&x, &y);
    let slope = x.iter().zip(&y).map(|(a, b)| a * b).sum::<f64>() / x.iter().map(|a| a * a).sum::<f64>();

    // An unpenalized slope with the intercept removed is exactly OLS through
    // the origin; both spellings of intercept removal lower to that model.
    for formula in [
        "y ~ 0 + linear(x, double_penalty=false)",
        "y ~ linear(x, double_penalty=false) - 1",
    ] {
        let fitted = fit_and_predict(&Scratch::new(), &csv, formula);
        assert_eq!(fitted.len(), x.len());
        for (xi, fi) in x.iter().zip(&fitted) {
            let ols = slope * xi;
            assert!(
                (fi - ols).abs() <= 1e-9 * (1.0 + ols.abs()),
                "`{formula}` at x={xi}: fitted {fi} vs origin least squares {ols}"
            );
        }
    }

    // The default penalized slope keeps its REML shrinkage ridge, but the
    // fit still has no constant: every fitted value is one slope times x.
    let fitted = fit_and_predict(&Scratch::new(), &csv, "y ~ 0 + x");
    let ratio = fitted[0] / x[0];
    for (xi, fi) in x.iter().zip(&fitted) {
        assert!(
            (fi - ratio * xi).abs() <= 1e-9 * (1.0 + fi.abs()),
            "`y ~ 0 + x` at x={xi}: fitted {fi} is not proportional to x (slope {ratio})"
        );
    }
    assert!(ratio > 0.0 && ratio <= slope * (1.0 + 1e-12), "slope {ratio} vs OLS {slope}");
}

#[test]
fn backtick_column_names_fit_and_c_is_refused_through_the_cli() {
    let (x, y) = linear_rows();
    let mut csv = String::from("y,dose (mg),site-id\n");
    for (i, (xi, yi)) in x.iter().zip(&y).enumerate() {
        let site = ["north", "south", "east"][i % 3];
        let shift = [0.0, 0.5, -0.5][i % 3];
        csv.push_str(&format!("{},{xi},{site}\n", yi + shift));
    }
    let scratch = Scratch::new();
    let fitted = fit_and_predict(&scratch, &csv, "y ~ `dose (mg)` + factor(`site-id`)");
    assert_eq!(fitted.len(), x.len());
    assert!(fitted.iter().all(|v| v.is_finite()));

    let formula = "y ~ `dose (mg)` + C(`site-id`)";
    let error = scratch.refusal(&["fit", "train.csv", formula, "--out", "refused.gam"], Formula);
    assert!(error.contains("`C()` is not a term function"), "{error}");
    assert!(error.contains("factor(`site-id`)"), "{error}");
}

#[test]
fn a_bad_option_value_is_refused_by_term_and_option() {
    let (x, y) = linear_rows();
    let scratch = Scratch::new();
    scratch.write("train.csv", &table(&x, &y));
    for (formula, option) in [
        ("y ~ s(x, domain=[0.5, 1.0])", "domain"),
        ("y ~ s(x, k=ten)", "k=ten"),
        ("y ~ s(x, degree=2, penalty_order=3)", "penalty_order=3"),
    ] {
        let error = scratch.refusal(&["fit", "train.csv", formula, "--out", "model.gam"], Formula);
        assert!(error.contains("s(x") && error.contains(option), "{formula}: {error}");
    }
    scratch.gam(&["fit", "train.csv", "y ~ s(x, domain=[0, 3])", "--out", "model.gam"]);
}
