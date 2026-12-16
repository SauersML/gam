//! `gam fit`, then `gam predict`, `gam generate` or `gam diagnose` on the saved
//! model, against the function the data came from.

use crate::common::{cli_fit, cli_predict, read_column, write_csv};
use gam::test_support::cli_harness::{
    read_prediction_means, run_or_panic, run_capture_or_panic, write_predict_csv_rows,
};
use gam::test_support::rng::{Distributions, TestRng};
use std::f64::consts::PI;
use std::path::Path;
use std::process::Command;

/// The mean of `y` at `x`, `z` and a level of `g`.
type Truth = fn(f64, f64, usize) -> f64;

/// Rows of `x`, `z`, the label `g{level}` and `y`.
fn write_rows(path: &Path, rows: impl IntoIterator<Item = (f64, f64, usize, f64)>) {
    let rows = rows
        .into_iter()
        .map(|(x, z, g, y)| [x.to_string(), z.to_string(), format!("g{g}"), y.to_string()]);
    write_predict_csv_rows(path, ["x", "z", "g", "y"], rows);
}

const INSIDE: [f64; 11] = [-0.8, -0.64, -0.48, -0.32, -0.16, 0.0, 0.16, 0.32, 0.48, 0.64, 0.8];

/// The training covariates are uniform on [-1, 1]. Each case is a kind of term whose
/// column was once rebuilt wrongly for new rows: a product that lost its second
/// factor, a tensor product or a smooth per level that was centred again, a `by`
/// column that was not read from the file (#807), and a linear or smooth term whose
/// covariate was clamped to the training range (#806).
#[test]
fn terms_predict_the_truth_at_new_points() {
    let product: Truth = |x, z, _| 0.3 + 0.8 * x - 0.5 * z + 1.5 * x * z;
    let surface: Truth = |x, z, _| (PI * x).sin() * z + 0.5 * (PI * z).cos() * x;
    let levels: Truth = |x, _, g| match g {
        0 => -1.5 + (PI * x).sin(),
        1 => (1.5 * PI * x).cos(),
        _ => 1.5 + 0.5 * x * x,
    };
    let varying: Truth = |x, z, _| z * (PI * x).sin();
    let line: Truth = |x, _, _| 0.5 + 1.25 * x;
    let plane: Truth = |x, z, _| 0.5 + 1.25 * x + 0.75 * z;
    let far = [-5.0, -2.0, -1.0, 0.0, 1.0, 2.0, 5.0];
    let near = [-3.0, -2.0, -1.5, 1.5, 2.0, 3.0];
    let cases: [(&str, Truth, f64, &[f64], f64); 7] = [
        ("y ~ x + z + x:z", product, 0.2, &INSIDE, 0.05),
        ("y ~ te(x, z, k=8)", surface, 0.05, &INSIDE, 0.06),
        ("y ~ s(x, by=g)", levels, 0.06, &INSIDE, 0.05),
        ("y ~ s(x, by=z)", varying, 0.05, &INSIDE, 0.05),
        ("y ~ x", line, 0.0, &far, 0.05),
        ("y ~ s(x)", line, 0.0, &near, 0.25),
        ("y ~ te(x, z)", plane, 0.0, &near, 0.25),
    ];
    let dir = tempfile::tempdir().expect("a temporary folder");
    let [train, model, new, out] =
        ["train.csv", "model.json", "new.csv", "out.csv"].map(|name| dir.path().join(name));
    for (formula, truth, sd, points, tolerance) in cases {
        let mut rng = TestRng::new(82);
        write_rows(
            &train,
            (0..900).map(|i| {
                let (x, z, g) = (2.0 * rng.unit() - 1.0, 2.0 * rng.unit() - 1.0, i % 3);
                (x, z, g, truth(x, z, g) + sd * rng.normal())
            }),
        );
        let at: Vec<(f64, f64, usize)> = (0..points.len() * INSIDE.len())
            .map(|k| (points[k / INSIDE.len()], INSIDE[k % INSIDE.len()], k % 3))
            .collect();
        write_rows(&new, at.iter().map(|&(x, z, g)| (x, z, g, 0.0)));
        cli_fit(&train, formula, &["--family", "gaussian"], &model);
        cli_predict(&model, &new, &[], &out);
        let predicted = read_prediction_means(&out);
        assert_eq!(predicted.len(), at.len(), "{formula}: one prediction per row");
        let squares = at.iter().zip(&predicted).map(|(&(x, z, g), p)| (p - truth(x, z, g)).powi(2));
        let rmse = (squares.sum::<f64>() / at.len() as f64).sqrt();
        assert!(rmse <= tolerance, "{formula}: the RMSE is {rmse:.4}, over {tolerance}");
    }
}

/// A clamped covariate also froze the standard error at the edge of the data.
#[test]
fn a_linear_terms_standard_error_grows_outside_the_data() {
    let dir = tempfile::tempdir().expect("a temporary folder");
    let [train, model, new, out] =
        ["train.csv", "model.json", "new.csv", "out.csv"].map(|name| dir.path().join(name));
    // A small zig-zag around the line gives the coefficients a covariance.
    let x: Vec<f64> = (0..81).map(|i| -2.0 + f64::from(i) / 20.0).collect();
    let zigzag = |i: usize| if i % 2 == 0 { 0.02 } else { -0.02 };
    let y: Vec<f64> = x.iter().enumerate().map(|(i, x)| 0.5 + 1.25 * x + zigzag(i)).collect();
    write_csv(&train, &[("x", &x), ("y", &y)]);
    let points = [2.0, 3.0, 5.0, 10.0, 20.0, -2.0, -3.0, -5.0, -10.0, -20.0];
    write_csv(&new, &[("x", &points), ("y", &[0.0; 10])]);
    cli_fit(&train, "y ~ x", &["--family", "gaussian"], &model);
    cli_predict(&model, &new, &["--uncertainty"], &out);
    let errors = read_column(&out, "posterior_mean_standard_error");
    for side in errors.chunks(5) {
        assert!(side.windows(2).all(|w| w[1] > w[0] * (1.0 + 1e-6)), "{errors:?} at {points:?}");
        assert!(side[4] > 3.0 * side[0], "{errors:?} at {points:?}");
    }
}

/// Prediction reads the columns the formula names and no others, so a new level in
/// an unrelated column is fine (#840). A missing covariate is an error.
#[test]
fn predict_reads_only_the_columns_of_the_formula() {
    let dir = tempfile::tempdir().expect("a temporary folder");
    let path = |name: &str| dir.path().join(name);
    let mut rng = TestRng::new(840);
    let rows = (0..300).map(|i| {
        let x = i as f64 / 299.0;
        (x, 0.0, i % 3, (2.0 * PI * x).sin() + 0.05 * rng.normal())
    });
    write_rows(&path("train.csv"), rows);
    cli_fit(&path("train.csv"), "y ~ s(x)", &["--family", "gaussian"], &path("model.json"));
    let predicted = [0, 7].map(|level| {
        write_rows(&path("new.csv"), [0.25, 0.5].map(|x| (x, 0.0, level, 0.0)));
        cli_predict(&path("model.json"), &path("new.csv"), &[], &path("out.csv"));
        read_prediction_means(&path("out.csv"))
    });
    assert_eq!(predicted[0].len(), 2);
    assert_eq!(predicted[0], predicted[1], "a level the model never saw changed the prediction");

    write_csv(&path("new.csv"), &[("z", &[0.0]), ("y", &[0.0])]);
    let mut command = Command::new(gam::gam_binary!());
    command.arg("predict").arg(path("model.json")).arg(path("new.csv"));
    let output = command.arg("--out").arg(path("out.csv")).output().expect("gam predict");
    let message = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "predicted without the covariate");
    assert!(message.contains("'x' not found"), "the message does not name `x`: {message}");
}

/// A gamma location-scale model was once predicted as a binomial one, with means in
/// [0, 1] (#1064), and generated data with one dispersion everywhere (#1125).
#[test]
fn a_gamma_location_scale_model_keeps_its_mean_and_its_dispersion() {
    let dir = tempfile::tempdir().expect("a temporary folder");
    let path = |name: &str| dir.path().join(name);
    let mean = |x: f64| (0.6 + 0.4 * x).exp();
    let shape = |x: f64| (1.0 - 1.2 * x).exp();
    let mut rng = TestRng::new(1125);
    let x: Vec<f64> = (0..3000).map(|i| -1.5 + 3.0 * f64::from(i) / 2999.0).collect();
    let y: Vec<f64> = x.iter().map(|&x| rng.gamma(shape(x), mean(x) / shape(x))).collect();
    write_csv(&path("train.csv"), &[("x", &x), ("y", &y)]);
    let options = ["--predict-noise", "s(x)", "--family", "gamma-log"];
    cli_fit(&path("train.csv"), "y ~ s(x)", &options, &path("model.json"));

    let points = [-1.0, 1.0];
    write_csv(&path("new.csv"), &[("x", &points)]);
    cli_predict(&path("model.json"), &path("new.csv"), &[], &path("out.csv"));
    for (x, predicted) in points.iter().zip(read_prediction_means(&path("out.csv"))) {
        let error = (predicted / mean(*x) - 1.0).abs();
        assert!(error < 0.2, "x = {x}: the mean is {predicted}, the truth {}", mean(*x));
    }

    let mut command = Command::new(gam::gam_binary!());
    command.arg("generate").arg(path("model.json")).arg(path("new.csv"));
    command.args(["--n-draws", "12000", "--seed", "20250615", "--out"]).arg(path("draws.csv"));
    run_or_panic(command, "gam generate");
    let row = read_column(&path("draws.csv"), "row");
    let value = read_column(&path("draws.csv"), "value");
    assert_eq!(value.len(), 24000);
    // The shape is mean² / variance: 9.0 on the left and 0.8 on the right.
    let shapes = [0.0, 1.0].map(|wanted| {
        let of_row = row.iter().zip(&value).filter(|(row, _)| **row == wanted);
        let draws: Vec<f64> = of_row.map(|(_, value)| *value).collect();
        let n = draws.len() as f64;
        let mean = draws.iter().sum::<f64>() / n;
        mean * mean / (draws.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n)
    });
    assert!(shapes[0] > 3.0 * shapes[1], "the generated shapes are {shapes:?}");
}

/// The diagnostics need the response, or the event column, which a prediction does
/// not read. They were once loaded without it (#2301).
#[test]
fn diagnose_runs_on_the_training_data() {
    let dir = tempfile::tempdir().expect("a temporary folder");
    let [train, model] = ["train.csv", "model.json"].map(|name| dir.path().join(name));
    let mut rng = TestRng::new(2301);
    let mut columns: [Vec<f64>; 4] = Default::default();
    for _ in 0..300 {
        let x = 2.0 * rng.unit() - 1.0;
        let time = (0.5 + 0.4 * x).exp() * rng.exponential();
        let y = (PI * x).sin() + 0.05 * rng.normal();
        for (column, value) in columns.iter_mut().zip([x, y, time.min(4.0), f64::from(time <= 4.0)])
        {
            column.push(value);
        }
    }
    let [x, y, time, event] = &columns;
    write_csv(&train, &[("x", x), ("y", y), ("time", time), ("event", event)]);
    let cases: [(&str, &[&str], &str); 3] = [
        ("y ~ s(x)", &["--family", "gaussian"], "ALO diagnostics"),
        (
            "y ~ x",
            &["--family", "gaussian", "--predict-noise", "x"],
            "ALO coordinates (gaussian location-scale): mean-base, log-sigma",
        ),
        (
            "Surv(time, event) ~ x",
            &["--survival-likelihood", "weibull"],
            "ALO coordinates (survival)",
        ),
    ];
    for (formula, options, wanted) in cases {
        cli_fit(&train, formula, options, &model);
        let mut command = Command::new(gam::gam_binary!());
        command.arg("diagnose").arg(&model).arg(&train);
        let printed = run_capture_or_panic(command, &format!("gam diagnose `{formula}`"));
        assert!(printed.contains(wanted), "{formula}: no `{wanted}` in\n{printed}");
    }
}

/// The bands are written if they are asked for. A model with a curved link once always had them.
#[test]
fn only_the_option_adds_the_columns_of_the_bands() {
    let dir = tempfile::tempdir().expect("a temporary folder");
    let [train, model, out] =
        ["train.csv", "model.json", "out.csv"].map(|name| dir.path().join(name));
    let mut rng = TestRng::new(1);
    let x: Vec<f64> = (0..400).map(|_| rng.unit()).collect();
    let rate = |x: f64| (0.3 + (2.0 * PI * x).sin()).exp();
    let y: Vec<f64> = x.iter().map(|&x| rng.poisson(rate(x)) as f64).collect();
    write_csv(&train, &[("x", &x), ("y", &y)]);
    let means = "linear_predictor_plugin,mean_plugin,posterior_mean";
    let bands = "linear_predictor_standard_error,posterior_mean_standard_error,\
                 posterior_mean_lower,posterior_mean_upper";
    let cases: [(&[&str], String); 2] =
        [(&[], means.to_string()), (&["--uncertainty"], format!("{means},{bands}"))];
    for family in ["gaussian", "poisson-log"] {
        cli_fit(&train, "y ~ s(x)", &["--family", family], &model);
        for (options, columns) in &cases {
            cli_predict(&model, &train, options, &out);
            let table = std::fs::read_to_string(&out).expect("the predictions");
            assert_eq!(table.lines().next(), Some(columns.as_str()), "{family} {options:?}");
        }
    }
}
