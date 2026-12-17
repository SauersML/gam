//! A fit whose smoothing criterion carries an error above one half says so wherever its result is
//! read, and a fit below it does not.

use super::pipeline::note_unsound_criterion;
use super::{FitConfig, fit_formula_to_payload};
use crate::inference::model::{FittedModel, FittedModelPayload};
use crate::inference::saved_summary::{saved_model_report_input, saved_model_summary};
use crate::inference::summary_text::render_summary_text;
use crate::report::render_html;
use csv::StringRecord;
use gam_data::encode_recordswith_inferred_schema;
use serde_json::Value;

/// Set the error every certificate in a saved model states. Returns how many there were.
fn state_error(saved: &mut Value, error: f64) -> usize {
    match saved {
        Value::Object(fields) => fields
            .iter_mut()
            .map(|(name, value)| {
                if name == "value_band" && value.is_number() {
                    *value = error.into();
                    1
                } else {
                    state_error(value, error)
                }
            })
            .sum(),
        Value::Array(values) => values.iter_mut().map(|value| state_error(value, error)).sum(),
        _ => 0,
    }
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
    let saved = serde_json::to_value(&fitted).expect("a saved model");

    for (error, sound) in [(0.1, true), (0.5, true), (24.9, false)] {
        let mut stated = saved.clone();
        assert!(state_error(&mut stated, error) > 0, "the fit measured no error of its criterion");
        let mut payload: FittedModelPayload = serde_json::from_value(stated).expect("a model");
        let status = payload.fit_result.as_ref().expect("a fit").convergence_evidence().status();
        assert_eq!(status, if sound { "Converged" } else { "NOT certified" });

        note_unsound_criterion(&mut payload);
        note_unsound_criterion(&mut payload);
        let told = payload.inference_notes.iter().filter(|note| note.contains("only to ±24.900"));
        assert_eq!(told.count(), usize::from(!sound), "{:?}", payload.inference_notes);

        let model = FittedModel::from_payload(payload);
        let summary = saved_model_summary(&model).expect("a summary");
        let convergence = summary.convergence.as_ref().expect("a search");
        assert_eq!(convergence.certified, sound);
        let outer = convergence.outer.as_ref().expect("a smoothing parameter");
        assert_eq!(outer.criterion_error, Some(error));

        let report = saved_model_report_input(&model, "model.gam".to_string()).expect("a report");
        for text in [render_summary_text(&summary), render_html(&report).expect("a page")] {
            assert_eq!(text.contains("NOT certified"), !sound, "{text}");
            assert_eq!(text.contains("known only to ±24.9"), !sound, "{text}");
        }
    }
}
