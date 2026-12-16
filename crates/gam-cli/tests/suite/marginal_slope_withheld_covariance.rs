//! `gam fit` refused to save a Bernoulli marginal-slope fit that had withheld its covariance, when its
//! penalized precision lived on the active coordinates of a gauge, although prediction lifts that
//! precision (gam#1561).
//!
//! The horse-colic data ends in that state: 216 rows hold 49 distinct pulses, so a bin of the
//! empirical score measure cuts a group of equal scores, and the generated-regressor correction has
//! no derivative there.

use std::path::Path;
use std::process::{Command, Output};

fn gam(dir: &Path, args: &[&str]) -> Output {
    Command::new(gam_test_support::gam_binary!())
        .current_dir(dir)
        .args(args)
        .output()
        .expect("spawn gam")
}

/// Whether each horse of the complete rows died, and its pulse, temperature and packed cell volume,
/// standardized.
fn write_horses(path: &Path) -> usize {
    let source = concat!(env!("CARGO_MANIFEST_DIR"), "/../../bench/datasets/horse.csv");
    let mut reader = csv::Reader::from_path(source).expect("open horse.csv");
    let headers = reader.headers().expect("the header row").clone();
    let column = |name: &str| {
        headers.iter().position(|header| header == name).expect("a column of horse.csv")
    };
    let outcome = column("outcome");
    let measured = ["pulse", "rectal_temp", "packed_cell_volume"].map(column);
    let mut died = Vec::new();
    let mut values = [const { Vec::<f64>::new() }; 3];
    for record in reader.records() {
        let record = record.expect("a row of horse.csv");
        let row = measured.map(|index| record[index].parse::<f64>());
        if let ("lived" | "died" | "euthanized", [Ok(pulse), Ok(temperature), Ok(volume)]) =
            (&record[outcome], row)
        {
            died.push(&record[outcome] != "lived");
            for (column, value) in values.iter_mut().zip([pulse, temperature, volume]) {
                column.push(value);
            }
        }
    }
    let rows = died.len() as f64;
    for column in &mut values {
        let mean = column.iter().sum::<f64>() / rows;
        let variance = column.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / rows;
        column.iter_mut().for_each(|value| *value = (*value - mean) / variance.sqrt());
    }
    let mut writer = csv::Writer::from_path(path).expect("create the training table");
    writer.write_record(["y", "pulse", "temperature", "volume"]).expect("write the header");
    for (row, &died) in died.iter().enumerate() {
        let cells = [f64::from(died), values[0][row], values[1][row], values[2][row]];
        writer.write_record(cells.map(|cell| cell.to_string())).expect("write a row");
    }
    writer.flush().expect("write the training table");
    died.len()
}

#[test]
fn a_marginal_slope_fit_without_its_covariance_is_saved_and_predicts() {
    let scratch = tempfile::tempdir().expect("scratch dir");
    let dir = scratch.path();
    let rows = write_horses(&dir.join("horses.csv"));
    let smooths = "s(temperature, bs=ps, knots=8, double_penalty=false) + \
                   s(volume, bs=ps, knots=8, double_penalty=false)";
    let formula = format!("y ~ {smooths}");
    let run = |args: &[&str]| {
        let done = gam(dir, args);
        (done.status.success(), String::from_utf8_lossy(&done.stderr).into_owned())
    };

    let (saved, stderr) = run(&[
        "fit",
        "horses.csv",
        &formula,
        "--slope-formula",
        smooths,
        "--z-column",
        "pulse",
        "--out",
        "horses.gam",
    ]);
    assert!(saved, "the fit is saved without its covariance: {stderr}");

    let (refused, stderr) =
        run(&["predict", "horses.gam", "horses.csv", "--uncertainty", "--out", "band.csv"]);
    assert!(!refused, "a withheld covariance has no band");
    assert!(
        stderr.contains("rows are tied") && stderr.contains("no coefficient covariance"),
        "the refusal is the fit's own reason: {stderr}"
    );

    let (predicted, stderr) =
        run(&["predict", "horses.gam", "horses.csv", "--out", "mean.csv"]);
    assert!(predicted, "the posterior mean integrates the lifted precision: {stderr}");
    let mut table = csv::Reader::from_path(dir.join("mean.csv")).expect("open the prediction");
    let headers = table.headers().expect("the header row").clone();
    let column = |name: &str| headers.iter().position(|header| header == name).expect("a column");
    let (mean, plugin) = (column("posterior_mean"), column("mean_plugin"));
    let pairs: Vec<[f64; 2]> = table
        .records()
        .map(|record| {
            let record = record.expect("a predicted row");
            [mean, plugin].map(|index| record[index].parse().expect("a probability"))
        })
        .collect();
    assert_eq!(pairs.len(), rows);
    assert!(pairs.iter().flatten().all(|value| (0.0..=1.0).contains(value)));
    assert!(
        pairs.iter().any(|[mean, plugin]| (mean - plugin).abs() > 1e-3),
        "the reported mean is the plug-in one"
    );
}
