//! #2899 P10 — the topology race fits every candidate and ranks the evidence each fitted
//! model publishes, in one Rust owner.

use crate::predict::topology_selection::{
    TopologySelection, auto_topology_formula, comparable_score, select_topology,
};
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_models::fit_orchestration::{FitConfig, WorkflowError};
use gam_models::inference::saved_summary::{compare_saved_models, saved_model_summary};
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

const FORMULA: &str = "y ~ s(theta, bs=auto, period=6.283185307179586)";

fn race(
    dataset: &EncodedDataset,
    formula: &str,
    candidates: serde_json::Value,
) -> Result<TopologySelection, WorkflowError> {
    let candidates = serde_json::from_value(candidates).expect("the candidates");
    select_topology(dataset, formula, candidates, None)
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
    assert!(error.to_string().contains("at least one column to smooth"), "{error}");

    let headers = ["y value", "theta", "x, 2"].map(str::to_string).to_vec();
    let records = ["1", "2", "3"]
        .map(|cell| csv::StringRecord::from(vec![cell, cell, cell]))
        .to_vec();
    let quoted = encode_recordswith_inferred_schema(headers, records).expect("encode");
    let formula = auto_topology_formula(&quoted, "y value", &config).expect("formula");
    assert_eq!(formula, "`y value` ~ s(theta, `x, 2`, bs=auto)");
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

/// Every ranked candidate's score is the comparable one of its own model's summary. A
/// candidate that cannot take the term's columns failed when the caller named it, and is
/// no candidate at all by default.
#[test]
fn candidates_rank_on_their_own_summaries() {
    let dataset = angle_dataset(60);
    let coarse = json!({"BSpline": {"knots": 6, "period": std::f64::consts::TAU}});
    let named = json!([["circle", "circle"], ["coarse", coarse], ["ball", "sphere"]]);
    let found = race(&dataset, FORMULA, named).expect("the race runs");
    assert_eq!(found.ranked.len(), 2);
    assert_eq!(found.failures.len(), 1);
    assert_eq!(found.failures[0].name, "ball");
    assert_eq!(found.failures[0].stage.as_str(), "assembly");
    for row in &found.ranked {
        let summary = saved_model_summary(&row.model).expect("summary");
        assert_eq!(Some(row.score), summary.reml_score);
    }
    assert!(found.ranked[0].score <= found.ranked[1].score);

    let defaults = race(&dataset, FORMULA, json!(null)).expect("the race runs");
    let ranked = defaults.ranked.iter().map(|row| row.name.as_str());
    let failed = defaults.failures.iter().map(|row| row.name.as_str());
    let raced: std::collections::BTreeSet<&str> = ranked.chain(failed).collect();
    assert_eq!(raced, ["circle", "euclidean"].into());
}

/// A gamma fit estimates its own scale. A score without what the scale does to the density ranks the
/// noisier candidate first, however well the other one follows the signal.
#[test]
fn a_gamma_signal_wins_the_race_and_the_comparison() {
    let headers = ["y", "theta"].map(str::to_string).to_vec();
    let records = (0..400)
        .map(|row| {
            let row = f64::from(row);
            let theta = std::f64::consts::TAU * (row + 0.5) / 400.0;
            let y = (0.7 * (10.0 * theta).sin()).exp() * (1.0 + 0.14 * (12.9898 * row + 1.0).sin());
            csv::StringRecord::from(vec![format!("{y:.17e}"), format!("{theta:.17e}")])
        })
        .collect();
    let dataset = encode_recordswith_inferred_schema(headers, records).expect("encode the waves");
    let smooth = |knots: usize| json!({"BSpline": {"knots": knots, "period": std::f64::consts::TAU}});
    let candidates = json!([["flat", smooth(6)], ["waves", smooth(60)]]);
    let candidates = serde_json::from_value(candidates).expect("the candidates");
    let config = Some(r#"{"family": "gamma"}"#);
    let found = select_topology(&dataset, FORMULA, candidates, config).expect("the race runs");
    let models: Vec<_> = found.ranked.iter().map(|row| (row.name.clone(), &row.model)).collect();
    assert_eq!(models.len(), 2);
    assert_eq!(models[0].0, "waves");
    let compared = compare_saved_models(&models).expect("both fits have an AIC");
    assert_eq!(compared.winner, "waves");
}

/// Without the null-space term a criterion is on a scale of its own, so such a model gets no score to
/// rank on, although it has a criterion. A race lists it as a failure with this reason.
#[test]
fn a_model_without_a_comparable_score_does_not_rank() {
    let found = race(&angle_dataset(60), FORMULA, json!(null)).expect("the race runs");
    let winner = &found.ranked[0];
    assert_eq!(comparable_score(&winner.model), Ok(winner.score));
    let mut model = winner.model.clone();
    let fit = model.fit_result.as_mut().expect("a saved fit");
    fit.artifacts.null_space_logdet = None;
    assert!(fit.reml_score().is_some());
    let reason = comparable_score(&model).expect_err("a score on another scale");
    assert!(reason.contains("penalty null-space dimension and log-determinant"), "{reason}");
}

#[test]
fn a_race_without_two_named_entries_or_a_term_to_fill_is_refused() {
    let dataset = angle_dataset(12);
    for (candidates, reason) in [
        (json!([["a", "circle"], ["a", "euclidean"]]), "have the name \"a\""),
        (json!([["circle", "circle"]]), "at least two"),
        (json!([]), "at least two"),
    ] {
        let error = race(&dataset, FORMULA, candidates).err().expect(reason).to_string();
        assert!(error.contains(reason), "{error}");
    }
    assert!(race(&dataset, "y ~ s(theta)", json!(null)).is_err());
}
