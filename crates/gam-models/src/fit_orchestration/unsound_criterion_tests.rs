//! A fit whose smoothing criterion carries an error above one half says so wherever its result is
//! read. A fit below it does not, one that states no error says that, and one that chose no
//! smoothing parameter has no such error.

use super::pipeline::note_unsound_criterion;
use super::{FitConfig, fit_formula_to_payload};
use crate::inference::model::{FittedModel, FittedModelPayload};
use crate::inference::saved_summary::{saved_model_report_input, saved_model_summary};
use crate::inference::summary_text::render_summary_text;
use crate::report::{CRITERION_ERROR_NOT_STATED, render_html};
use csv::StringRecord;
use gam_data::encode_recordswith_inferred_schema;
use serde_json::Value;

/// Set the error every certificate in a saved model states. Returns how many there were.
fn state_error(saved: &mut Value, error: Option<f64>) -> usize {
    match saved {
        Value::Object(fields) if fields.contains_key("lambdas_railed") => {
            let before = fields.insert("value_band".to_string(), error.into());
            assert!(before.is_some_and(|before| before.is_number()), "the search stated no error");
            fields.insert("criterion_error".to_string(), Value::Null);
            1
        }
        Value::Object(fields) => {
            fields.values_mut().map(|value| state_error(value, error)).sum()
        }
        Value::Array(values) => values.iter_mut().map(|value| state_error(value, error)).sum(),
        _ => 0,
    }
}

/// The text of the summary and the page of the report.
fn told(model: &FittedModel) -> [String; 2] {
    let summary = saved_model_summary(model).expect("a summary");
    let report = saved_model_report_input(model, "model.gam".to_string()).expect("a report");
    [render_summary_text(&summary), render_html(&report).expect("a page")]
}

#[test]
fn a_criterion_known_worse_than_one_half_is_told_in_every_result() {
    let rows = (0..80)
        .map(|row| {
            let x = f64::from(row) / 79.0;
            let y = (6.0 * x).sin() + 0.2 * (37.0 * f64::from(row)).sin();
            StringRecord::from(vec![x.to_string(), y.to_string()])
        })
        .collect();
    let data = encode_recordswith_inferred_schema(vec!["x".to_string(), "y".to_string()], rows)
        .expect("rows");
    let fitted = fit_formula_to_payload("y ~ s(x)".to_string(), &data, &FitConfig::default())
        .expect("an ordinary smooth");
    assert!(
        !fitted.inference_notes.iter().any(|note| note.contains("known only to")),
        "{:?}",
        fitted.inference_notes
    );
    assert!(fitted.fit_result.as_ref().expect("a fit").convergence_evidence().certified());
    let saved = serde_json::to_value(&fitted).expect("a saved model");

    for (error, sound) in [(Some(0.1), true), (Some(0.5), true), (Some(24.9), false), (None, true)] {
        let mut stated = saved.clone();
        assert!(state_error(&mut stated, error) > 0, "the saved model holds no certificate");
        let mut payload: FittedModelPayload = serde_json::from_value(stated).expect("a model");
        let status = payload.fit_result.as_ref().expect("a fit").convergence_evidence().status();
        assert_eq!(status, if sound { "Converged" } else { "NOT certified" });

        note_unsound_criterion(&mut payload);
        note_unsound_criterion(&mut payload);
        let notes = payload.inference_notes.iter().filter(|note| note.contains("only to ±24.900"));
        assert_eq!(notes.count(), usize::from(!sound), "{:?}", payload.inference_notes);

        let model = FittedModel::from_payload(payload);
        let summary = saved_model_summary(&model).expect("a summary");
        let convergence = summary.convergence.as_ref().expect("a search");
        assert_eq!(convergence.certified, sound);
        let outer = convergence.outer.as_ref().expect("a smoothing parameter");
        assert_eq!(outer.criterion_error, error);

        for text in told(&model) {
            assert_eq!(text.contains("NOT certified"), !sound, "{text}");
            assert_eq!(text.contains("known only to ±24.9"), !sound, "{text}");
            assert_eq!(text.contains(CRITERION_ERROR_NOT_STATED), error.is_none(), "{text}");
        }
    }

    let straight = "y ~ linear(x, double_penalty=false)".to_string();
    let straight = fit_formula_to_payload(straight, &data, &FitConfig::default()).expect("a line");
    let model = FittedModel::from_payload(straight);
    let summary = saved_model_summary(&model).expect("a summary");
    let convergence = summary.convergence.as_ref().expect("a coefficient fit");
    assert!(convergence.certified && convergence.outer.is_none());
    for text in told(&model) {
        assert!(!text.contains("NOT certified"), "{text}");
        assert!(!text.contains(CRITERION_ERROR_NOT_STATED), "{text}");
    }
}
