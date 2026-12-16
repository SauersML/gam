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

#[test]
fn a_smooths_curve_in_the_report_is_its_share_of_the_linear_predictor() {
    let dir = tempfile::tempdir().expect("temp dir");
    let at = |row: usize| (row as f64 / 79.0, (1.9 * row as f64).sin());
    let mut table = String::from("y,x,z\n");
    for row in 0..80 {
        let (x, z) = at(row);
        let y = 2.0 + 0.7 * z + (5.0 * x).sin() + 0.1 * (2.7 * row as f64).cos();
        table.push_str(&format!("{y},{x},{z}\n"));
    }
    std::fs::write(dir.path().join("data.csv"), table).expect("write the data");

    for (formula, has_z) in [("y ~ s(x, k=8)", false), ("y ~ z + s(x, k=8)", true)] {
        let fit = ["fit", "data.csv", formula, "--family", "gaussian", "--out", "fit.gam"];
        gam(&fit, dir.path());
        gam(&["predict", "fit.gam", "data.csv", "--out", "predicted.csv"], dir.path());
        gam(&["report", "fit.gam", "data.csv", "report.html"], dir.path());

        let summary: serde_json::Value =
            serde_json::from_str(&gam(&["summary", "fit.gam", "--json"], dir.path()))
                .expect("the summary is JSON");
        let coefficient = |index: usize| {
            summary["coefficients"][index]["estimate"].as_f64().expect("a coefficient")
        };
        let slope = if has_z { coefficient(1) } else { 0.0 };

        let predicted = std::fs::read_to_string(dir.path().join("predicted.csv"))
            .expect("read the predictions");
        let mut lines = predicted.lines();
        let column = lines
            .next()
            .and_then(|header| header.split(',').position(|c| c == "linear_predictor_plugin"))
            .expect("a linear predictor column");
        let expected: Vec<f64> = lines
            .enumerate()
            .map(|(row, line)| {
                let eta: f64 =
                    line.split(',').nth(column).expect("a cell").parse().expect("a number");
                eta - coefficient(0) - slope * at(row).1
            })
            .collect();
        assert_eq!(expected.len(), 80);

        let page = std::fs::read_to_string(dir.path().join("report.html")).expect("read the page");
        let plot = &page[page.find("Plotly.newPlot('smooth_").expect("a smooth's plot")..];
        let (x, drawn) = (numbers(plot, "{x:"), numbers(plot, ",y:"));
        assert_eq!((x.len(), drawn.len()), (80, 80));
        for (row, (drawn, expected)) in drawn.iter().zip(&expected).enumerate() {
            assert!((x[row] - at(row).0).abs() <= 1.0e-12, "row {row} is drawn at {}", x[row]);
            assert!(
                (drawn - expected).abs() <= 1.0e-9,
                "{formula}, row {row}: the page draws {drawn}, the term adds {expected}"
            );
        }
    }
}
