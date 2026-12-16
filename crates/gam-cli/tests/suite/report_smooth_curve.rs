//! `gam report MODEL DATA` draws each smooth's partial effect. That curve is the
//! term's own share of the linear predictor: what `gam predict` returns, less the
//! intercept and the other terms.

use std::path::Path;
use std::process::Command;

fn gam(args: &[&str], dir: &Path) -> String {
    let output = Command::new(gam_test_support::gam_binary!())
        .args(args)
        .current_dir(dir)
        .output()
        .expect("spawn gam");
    assert!(
        output.status.success(),
        "gam {args:?} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).expect("gam prints UTF-8")
}

/// The number array that follows `key` in `text`.
fn numbers(text: &str, key: &str) -> Vec<f64> {
    let start = text.find(key).unwrap_or_else(|| panic!("no {key} in {text}")) + key.len();
    let length = text[start..].find(']').expect("the array ends") + 1;
    serde_json::from_str(&text[start..start + length]).expect("an array of numbers")
}

const ROWS: usize = 80;
/// What starts a smooth's curve in the page's script.
const CURVE: &str = "Plotly.newPlot('smooth_";

fn covariates(row: usize) -> (f64, f64) {
    (row as f64 / 79.0, (1.9 * row as f64).sin())
}

/// Fit `formula` in a new directory and return the report page, the linear predictor
/// on the same rows, and the coefficients.
fn report(formula: &str) -> (String, Vec<f64>, Vec<f64>) {
    let dir = tempfile::tempdir().expect("temp dir");
    let mut table = String::from("y,x,z\n");
    for row in 0..ROWS {
        let (x, z) = covariates(row);
        let y = 2.0 + 0.7 * z + (5.0 * x).sin() + 0.1 * (2.7 * row as f64).cos();
        table.push_str(&format!("{y},{x},{z}\n"));
    }
    std::fs::write(dir.path().join("data.csv"), table).expect("write the data");
    let fit = ["fit", "data.csv", formula, "--family", "gaussian", "--out", "fit.gam"];
    gam(&fit, dir.path());
    gam(&["predict", "fit.gam", "data.csv", "--out", "predicted.csv"], dir.path());
    gam(&["report", "fit.gam", "data.csv", "report.html"], dir.path());

    let summary: serde_json::Value =
        serde_json::from_str(&gam(&["summary", "fit.gam", "--json"], dir.path()))
            .expect("the summary is JSON");
    let coefficients = summary["coefficients"].as_array().expect("the coefficients");
    let coefficients =
        coefficients.iter().map(|row| row["estimate"].as_f64().expect("a number")).collect();

    let predicted =
        std::fs::read_to_string(dir.path().join("predicted.csv")).expect("read the predictions");
    let mut lines = predicted.lines();
    let column = lines
        .next()
        .and_then(|header| header.split(',').position(|c| c == "linear_predictor_plugin"))
        .expect("a linear predictor column");
    let predictor: Vec<f64> = lines
        .map(|line| line.split(',').nth(column).expect("a cell").parse().expect("a number"))
        .collect();
    assert_eq!(predictor.len(), ROWS);
    let page = std::fs::read_to_string(dir.path().join("report.html")).expect("read the page");
    (page, predictor, coefficients)
}

/// The one curve on `page` is `share`, row by row.
fn assert_curve(page: &str, share: &[f64], formula: &str) {
    let plot = &page[page.find(CURVE).expect("a smooth's plot")..];
    let (x, drawn) = (numbers(plot, "{x:"), numbers(plot, ",y:"));
    assert_eq!((x.len(), drawn.len()), (ROWS, ROWS));
    for (row, (drawn, share)) in drawn.iter().zip(share).enumerate() {
        assert!((x[row] - covariates(row).0).abs() <= 1.0e-12, "row {row} is at {}", x[row]);
        assert!(
            (drawn - share).abs() <= 1.0e-9,
            "{formula}, row {row}: the page draws {drawn}, the term adds {share}"
        );
    }
}

#[test]
fn a_smooths_curve_in_the_report_is_its_share_of_the_linear_predictor() {
    for (formula, has_z) in [("y ~ s(x, k=8)", false), ("y ~ z + s(x, k=8)", true)] {
        let (page, predictor, coefficients) = report(formula);
        let slope = if has_z { coefficients[1] } else { 0.0 };
        let share: Vec<f64> = (0..ROWS)
            .map(|row| predictor[row] - coefficients[0] - slope * covariates(row).1)
            .collect();
        assert_curve(&page, &share, formula);
    }
}

/// A model with an anchored smooth has no intercept, so its curves add up to the linear
/// predictor, and the anchored one carries its fixed part whether or not it is alone.
#[test]
fn a_smooth_anchored_at_a_nonzero_value_is_drawn_whole() {
    let anchored = "y ~ s(x, bc_left=anchored, anchor_left=1.0)";
    let (page, predictor, _) = report(anchored);
    assert!((predictor[0] - 1.0).abs() <= 1.0e-4, "the anchor holds: {}", predictor[0]);
    assert_curve(&page, &predictor, anchored);

    let (page, predictor, _) = report("y ~ s(x, bc_left=anchored, anchor_left=1.0) + s(z)");
    let curves: Vec<(Vec<f64>, Vec<f64>)> = page
        .split(CURVE)
        .skip(1)
        .map(|plot| (numbers(plot, "{x:"), numbers(plot, ",y:")))
        .collect();
    let [(_, of_x), (z, of_z)] = &curves[..] else {
        panic!("two curves, not {}", curves.len());
    };
    assert!((of_x[0] - 1.0).abs() <= 1.0e-4, "the anchor holds: {}", of_x[0]);
    let mut by_z: Vec<usize> = (0..ROWS).collect();
    by_z.sort_by(|&a, &b| covariates(a).1.total_cmp(&covariates(b).1));
    for (place, row) in by_z.into_iter().enumerate() {
        assert!((z[place] - covariates(row).1).abs() <= 1.0e-12, "place {place} is at {}", z[place]);
        let drawn = of_x[row] + of_z[place];
        assert!(
            (drawn - predictor[row]).abs() <= 1.0e-9,
            "row {row}: the curves add up to {drawn}, the model predicts {}",
            predictor[row]
        );
    }
}
