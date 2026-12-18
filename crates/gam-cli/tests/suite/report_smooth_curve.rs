//! `gam report MODEL DATA` draws each smooth's partial effect. That curve is the
//! term's own share of the predicted mean: what `gam predict` returns, less the
//! intercept and the other terms.

use crate::support::Scratch;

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

/// Fit `formula` in a new directory and return the report page and the predicted mean
/// on the same rows.
fn report(formula: &str) -> (String, Vec<f64>) {
    let scratch = Scratch::new();
    let mut table = String::from("y,x,z\n");
    for row in 0..ROWS {
        let (x, z) = covariates(row);
        let y = 2.0 + 0.7 * z + (5.0 * x).sin() + 0.1 * (2.7 * row as f64).cos();
        table.push_str(&format!("{y},{x},{z}\n"));
    }
    scratch.write("data.csv", &table);
    scratch.gam(&["fit", "data.csv", formula, "--family", "gaussian", "--out", "fit.gam"]);
    scratch.gam(&["predict", "fit.gam", "data.csv", "--out", "predicted.csv"]);
    scratch.gam(&["report", "fit.gam", "data.csv", "report.html"]);

    let mean = scratch.column("predicted.csv", "mean");
    assert_eq!(mean.len(), ROWS);
    (scratch.read("report.html"), mean)
}

/// The one curve on `page`, row by row.
fn curve(page: &str) -> Vec<f64> {
    let plot = &page[page.find(CURVE).expect("a smooth's plot")..];
    let (x, drawn) = (numbers(plot, "{x:"), numbers(plot, ",y:"));
    assert_eq!((x.len(), drawn.len()), (ROWS, ROWS));
    for (row, x) in x.iter().enumerate() {
        assert!((x - covariates(row).0).abs() <= 1.0e-12, "row {row} is at {x}");
    }
    drawn
}

/// The one curve on `page` is `share`, row by row.
fn assert_curve(page: &str, share: &[f64], formula: &str) {
    for (row, (drawn, share)) in curve(page).iter().zip(share).enumerate() {
        assert!(
            (drawn - share).abs() <= 1.0e-9,
            "{formula}, row {row}: the page draws {drawn}, the term adds {share}"
        );
    }
}

#[test]
fn a_smooths_curve_in_the_report_is_its_share_of_the_mean() {
    for (formula, has_z) in [("y ~ s(x, k=8)", false), ("y ~ z + s(x, k=8)", true)] {
        let (page, mean) = report(formula);
        let drawn = curve(&page);
        assert!(drawn.iter().sum::<f64>().abs() <= 1.0e-7, "{formula}: the smooth is centred");
        // What the smooth leaves is the intercept and the slope of z, both read off two rows.
        let left: Vec<f64> = mean.iter().zip(&drawn).map(|(mean, drawn)| mean - drawn).collect();
        let z = |row: usize| covariates(row).1;
        let slope = if has_z { (left[1] - left[0]) / (z(1) - z(0)) } else { 0.0 };
        let intercept = left[0] - slope * z(0);
        let share: Vec<f64> =
            (0..ROWS).map(|row| mean[row] - intercept - slope * z(row)).collect();
        assert_curve(&page, &share, formula);
    }
}

/// A model with an anchored smooth has no intercept, so its curves add up to the predicted
/// mean, and the anchored one carries its fixed part whether or not it is alone.
#[test]
fn a_smooth_anchored_at_a_nonzero_value_is_drawn_whole() {
    let anchored = "y ~ s(x, bc_left=anchored, anchor_left=1.0)";
    let (page, mean) = report(anchored);
    assert!((mean[0] - 1.0).abs() <= 1.0e-4, "the anchor holds: {}", mean[0]);
    assert_curve(&page, &mean, anchored);

    let (page, mean) = report("y ~ s(x, bc_left=anchored, anchor_left=1.0) + s(z)");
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
            (drawn - mean[row]).abs() <= 1.0e-9,
            "row {row}: the curves add up to {drawn}, the model predicts {}",
            mean[row]
        );
    }
}
