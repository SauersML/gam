//! gam#3016 across surfaces: `gam latent-residual` writes, for a frame with no
//! response column, the conditional latent residual `ζ = (z − m(a))/√v(a)`
//! the saved model computes in process, and refuses a model whose fit consumed
//! no conditional latent law.

use crate::support::{Scratch, normal_draws};
use gam::inference::model::FittedModel;
use std::path::Path;

/// `Corr(z, x)`: the conditional-mean slope the calibration removes.
const M_SHIFT: f64 = 0.6;

fn request_document(latent_measure: &str) -> String {
    format!(
        r#"{{
  "schema": "gam.fit-request",
  "schema_version": 1,
  "formula": "y ~ x",
  "config": {{"family": "bernoulli-marginal-slope", "slope_formula": "1", "z_column": "z",
             "latent_measure": "{latent_measure}"}}
}}"#
    )
}

/// `x, ζ ~ N(0,1)` from a fixed linear congruential stream,
/// `z_raw = 3 + 2·(m·x + √(1−m²)·ζ)` and `y = 1{-0.2 + 0.5·x + 0.6·ζ + ε > 0}`.
/// The held-out frame carries an `id` column and no `y`.
fn write_fixture(path: &Path, rows: usize, seed: u64, with_response: bool) {
    let mut normal = normal_draws(seed);
    let residual_sd = (1.0 - M_SHIFT * M_SHIFT).sqrt();
    let mut writer = csv::Writer::from_path(path).expect("create fixture");
    if with_response {
        writer.write_record(["x", "z", "y"]).expect("write header");
    } else {
        writer.write_record(["id", "x", "z"]).expect("write header");
    }
    for i in 0..rows {
        let x = normal();
        let zeta = normal();
        let z = 3.0 + 2.0 * (M_SHIFT * x + residual_sd * zeta);
        let y = -0.2 + 0.5 * x + 0.6 * zeta + normal() > 0.0;
        let record = if with_response {
            [format!("{x:.17e}"), format!("{z:.17e}"), u8::from(y).to_string()]
        } else {
            [format!("row{i}"), format!("{x:.17e}"), format!("{z:.17e}")]
        };
        writer.write_record(record).expect("write fixture row");
    }
    writer.flush().expect("flush fixture");
}

#[test]
fn latent_residual_cli_matches_the_saved_model_3016() {
    let scratch = Scratch::new();
    write_fixture(&scratch.path("train.csv"), 800, 3016, true);
    write_fixture(&scratch.path("held_out.csv"), 300, 6103, false);
    let fit = |latent_measure: &str, model: &str| {
        scratch.write("request.json", &request_document(latent_measure));
        scratch.gam(&["fit", "train.csv", "--request", "request.json", "--out", model]);
    };

    fit("conditional-location-scale", "conditional.gam");
    let output = ["--out", "residual.csv", "--id-column", "id"];
    scratch.gam(&[&["latent-residual", "conditional.gam", "held_out.csv"][..], &output].concat());
    let (header, rows) = scratch.table("residual.csv");
    assert_eq!(header, ["id", "residual"]);
    assert_eq!(rows.len(), 300);
    for (index, row) in rows.iter().enumerate() {
        assert_eq!(row[0], format!("row{index}"));
    }

    let model =
        FittedModel::load_from_path(&scratch.path("conditional.gam")).expect("load the saved model");
    let held_out = gam_data::load_csvwith_inferred_schema(&scratch.path("held_out.csv"))
        .expect("load the held-out rows");
    let in_process = model
        .latent_conditional_residual(held_out.values.view(), &held_out.column_map())
        .expect("in-process residual")
        .expect("a conditional-law fit returns a residual");
    // Every number is written as its shortest round-trip decimal, so the bits agree.
    let bits = |values: &[f64]| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&scratch.column("residual.csv", "residual")), bits(&in_process.to_vec()));

    fit("global-empirical", "global.gam");
    let error =
        scratch.refused(&["latent-residual", "global.gam", "held_out.csv", "--out", "none.csv"]);
    assert!(error.contains("conditional-location-scale"), "it names the law it needs: {error}");
}
