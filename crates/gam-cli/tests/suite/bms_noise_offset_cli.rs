//! `gam fit --noise-offset-column` on a Bernoulli marginal-slope fit. Under the
//! marginal-slope families the noise offset is the slope predictor's offset: the
//! library materializer reads it there, the saved payload records it and
//! `gam predict` replays it. The CLI must not refuse it for want of
//! `--predict-noise`, while a fit on the standard route still meets the
//! library's refusal of a column it would drop (the CLI keeps no mirror of the
//! route predicate).

use crate::support::{Scratch, normal_draws};
use std::path::Path;

/// `x, ζ ~ N(0,1)` from a fixed linear congruential stream, `z = 0.5·x + ζ`,
/// a slope offset `off = 0.25·x` and `y = 1{-0.2 + 0.5·x + 0.6·z + ε > 0}`.
fn write_fixture(path: &Path, rows: usize, seed: u64) {
    let mut normal = normal_draws(seed);
    let mut writer = csv::Writer::from_path(path).expect("create fixture");
    writer.write_record(["x", "z", "off", "y"]).expect("write header");
    for _ in 0..rows {
        let x = normal();
        let z = 0.5 * x + normal();
        let off = 0.25 * x;
        let y = -0.2 + 0.5 * x + 0.6 * z + normal() > 0.0;
        writer
            .write_record([
                format!("{x:.17e}"),
                format!("{z:.17e}"),
                format!("{off:.17e}"),
                u8::from(y).to_string(),
            ])
            .expect("write fixture row");
    }
    writer.flush().expect("flush fixture");
}

/// True when some object in the document maps `key` to the string `value`.
fn records_string(document: &serde_json::Value, key: &str, value: &str) -> bool {
    match document {
        serde_json::Value::Object(map) => map.iter().any(|(name, child)| {
            (name == key && child.as_str() == Some(value)) || records_string(child, key, value)
        }),
        serde_json::Value::Array(items) => items.iter().any(|child| records_string(child, key, value)),
        _ => false,
    }
}

#[test]
fn bms_noise_offset_column_is_the_slope_offset_on_the_cli() {
    let scratch = Scratch::new();
    write_fixture(&scratch.path("train.csv"), 600, 4343);

    // A marginal-slope fit takes the column as its slope's offset.
    scratch.gam(&[
        "fit",
        "train.csv",
        "y ~ x",
        "--family",
        "bernoulli-marginal-slope",
        "--slope-formula",
        "1",
        "--z-column",
        "z",
        "--noise-offset-column",
        "off",
        "--out",
        "bms.gam",
    ]);
    let document = serde_json::from_str(&scratch.read("bms.gam")).expect("the saved model is JSON");
    assert!(
        records_string(&document, "noise_offset_column", "off"),
        "the saved marginal-slope model records its slope offset column"
    );

    // A fit with neither a noise formula nor a marginal slope would drop it.
    let options = ["--noise-offset-column", "off", "--out", "plain.gam"];
    let error = scratch.refused(&[&["fit", "train.csv", "y ~ x"][..], &options].concat());
    assert!(error.contains("noise_offset_column requires a location-scale model"), "{error}");
    assert!(!scratch.path("plain.gam").exists(), "a refused fit writes no model");
}
