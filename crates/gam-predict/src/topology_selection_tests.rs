//! #2899 P10 — the topology race fits every candidate and ranks the evidence each fitted
//! model publishes, in one Rust owner.

use crate::topology_selection::{
    TopologySelectionRequest, auto_topology_formula, select_topology,
};
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_models::fit_orchestration::FitConfig;
use gam_models::inference::saved_summary::saved_model_summary;
use gam_solve::{TopologySelectionScoreKind, TopologySelectionScoreScale};
use serde_json::json;

/// A periodic signal in an angle on `[0, 2π)` with a small deterministic residual.
fn angle_dataset(n: usize) -> EncodedDataset {
    let headers = vec!["y".to_string(), "theta".to_string()];
    let records = (0..n)
        .map(|row| {
            let theta = std::f64::consts::TAU * (row as f64 + 0.5) / n as f64;
            let y = theta.sin() + 0.4 * (2.0 * theta).cos() + 0.05 * (7.3 * row as f64).sin();
            csv::StringRecord::from(vec![format!("{y:.17e}"), format!("{theta:.17e}")])
        })
        .collect();
    encode_recordswith_inferred_schema(headers, records).expect("encode the angle dataset")
}

fn request(candidates: serde_json::Value) -> TopologySelectionRequest<'static> {
    TopologySelectionRequest {
        formula: "y ~ s(theta, bs=auto, period=6.283185307179586)",
        candidates: serde_json::from_value(candidates).expect("the candidates"),
        score_kind: TopologySelectionScoreKind::Reml,
        score_scale: TopologySelectionScoreScale::Raw,
        config_json: None,
    }
}

#[test]
fn the_auto_formula_smooths_every_column_the_fit_does_not_use() {
    let dataset = angle_dataset(8);
    let config = FitConfig::default();
    let formula = auto_topology_formula(&dataset, "y", &config).expect("formula");
    assert_eq!(formula, "y ~ s(theta, bs=auto)");
    assert!(auto_topology_formula(&dataset, "missing", &config).is_err());
    let weighted = FitConfig {
        weight_column: Some("theta".to_string()),
        ..FitConfig::default()
    };
    let error = auto_topology_formula(&dataset, "y", &weighted).expect_err("no column is left");
    assert!(error.contains("at least one column to smooth"), "{error}");
}

/// A name that is no plain identifier stays one column of the smooth.
#[test]
fn a_quoted_column_name_is_one_covariate_of_the_auto_formula() {
    let headers = ["y value", "theta", "x, 2", "w", "o"].map(str::to_string).to_vec();
    let records = (0..6)
        .map(|row| {
            csv::StringRecord::from(
                (0..5).map(|column| format!("{}.5", row * (column + 1))).collect::<Vec<_>>(),
            )
        })
        .collect();
    let dataset = encode_recordswith_inferred_schema(headers, records).expect("encode");
    let config = FitConfig {
        weight_column: Some("w".to_string()),
        offset_column: Some("o".to_string()),
        ..FitConfig::default()
    };
    assert_eq!(
        auto_topology_formula(&dataset, "y value", &config).expect("formula"),
        "`y value` ~ s(theta, `x, 2`, bs=auto)"
    );
}

/// Every ranked candidate's evidence is read off its own fitted model's summary. A
/// candidate that cannot take the term's columns failed when the caller named it, and is
/// no candidate at all by default.
#[test]
fn candidates_rank_on_their_own_summaries() {
    let dataset = angle_dataset(60);
    let coarse = json!({"BSpline": {"knots": 6, "period": std::f64::consts::TAU}});
    let named = json!([["circle", "circle"], ["coarse", coarse], ["ball", "sphere"]]);
    let race = select_topology(&dataset, request(named)).expect("the race runs");
    assert_eq!(race.result.ranked.len(), 2, "{:?}", race.result.failed);
    assert_eq!(race.result.failed.len(), 1);
    assert_eq!(race.result.failed[0].name, "ball");
    assert_eq!(race.result.failed[0].stage.as_str(), "assembly");
    for row in &race.result.ranked {
        let (_, model) = race
            .fits
            .iter()
            .find(|(name, _)| name == &row.name)
            .expect("every ranked candidate returns its model");
        let summary = saved_model_summary(model).expect("summary");
        assert_eq!(Some(row.raw_reml), summary.raw_reml_score);
        assert_eq!(row.score, row.raw_reml, "raw scale ranks the raw criterion");
        assert_eq!(Some(row.effective_dim), summary.edf_total);
        assert_eq!(row.basis_size, summary.coefficients.len());
        assert_eq!(row.n_obs, 60);
    }
    assert!(race.result.ranked[0].score <= race.result.ranked[1].score);
    assert_eq!(race.result.winner_index, Some(0));

    let defaults = select_topology(&dataset, request(json!(null))).expect("the race runs");
    let ranked = defaults.result.ranked.iter().map(|row| row.name.as_str());
    let failed = defaults.result.failed.iter().map(|row| row.name.as_str());
    let raced: std::collections::BTreeSet<&str> = ranked.chain(failed).collect();
    assert_eq!(raced, ["circle", "euclidean"].into());
}

#[test]
fn a_race_without_two_named_entries_or_a_term_to_fill_is_refused() {
    let dataset = angle_dataset(12);
    for (candidates, reason) in [
        (json!([["a", "circle"], ["a", "euclidean"]]), "have the name \"a\""),
        (json!([["circle", "circle"]]), "at least two"),
        (json!([]), "at least two"),
    ] {
        let error = select_topology(&dataset, request(candidates)).err().expect(reason);
        assert!(error.contains(reason), "{error}");
    }
    let mut fixed = request(json!(null));
    fixed.formula = "y ~ s(theta)";
    assert!(select_topology(&dataset, fixed).is_err());
}
