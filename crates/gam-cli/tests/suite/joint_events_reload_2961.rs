//! #2961 A11 across surfaces: a model fitted and saved by `gam joint-events fit`
//! in its own process reloads in-process and forecasts bit for bit what
//! `gam joint-events forecast` writes, and what the in-memory fit forecasts.
//! Event rows may come in any order, and the CLI refuses exactly what the
//! model's table encoder refuses.

use crate::support::Scratch;
use gam::ErrorCategory::{Data, Formula};
use gam::event_history::MarkKind;
use gam::event_history::joint::{
    EventTable, JointEventModel, JointForecast, JointTables, SubjectTable, fit_joint_event_model,
};

/// The arguments of `gam joint-events fit`.
fn fit<'a>(subjects: &'a str, events: &'a str, marks: &'a str, out: &'a str) -> Vec<&'a str> {
    let tables = ["--subjects", subjects, "--events", events];
    let model = ["--marks", marks, "--out", out];
    [&["joint-events", "fit"][..], &tables, &model].concat()
}

/// The arguments of `gam joint-events forecast` for new subjects.
fn forecast<'a>(
    model: &'a str,
    subjects: &'a str,
    events: &'a str,
    horizons: &'a str,
) -> Vec<&'a str> {
    let model = ["--model", model, "--horizons", horizons];
    let tables = ["--subjects", subjects, "--events", events];
    [&["joint-events", "forecast"][..], &model, &tables].concat()
}

fn tables(subjects: &[(&str, f64, f64)], events: &[(&str, f64, &str)]) -> JointTables {
    JointTables {
        subjects: SubjectTable {
            id: subjects.iter().map(|s| s.0.to_string()).collect(),
            entry: subjects.iter().map(|s| s.1).collect(),
            exit: subjects.iter().map(|s| s.2).collect(),
        },
        events: EventTable {
            id: events.iter().map(|e| e.0.to_string()).collect(),
            time: events.iter().map(|e| e.1).collect(),
            mark: events.iter().map(|e| e.2.to_string()).collect(),
        },
        ..JointTables::default()
    }
}

/// The forecast of the one history in `history`.
fn forecast_one(model: &JointEventModel, history: &JointTables, horizons: &[f64]) -> JointForecast {
    let conditioned = model.condition(history).expect("condition");
    assert_eq!(conditioned.len(), 1);
    conditioned[0].forecast(horizons).expect("forecast")
}

fn bits(values: impl IntoIterator<Item = f64>) -> Vec<u64> {
    values.into_iter().map(f64::to_bits).collect()
}

/// Every number in a forecast field, flattened row-major, as bits.
fn json_bits(value: &serde_json::Value) -> Vec<u64> {
    match value {
        serde_json::Value::Array(items) => items.iter().flat_map(json_bits).collect(),
        serde_json::Value::Number(number) => {
            vec![number.as_f64().expect("a finite number").to_bits()]
        }
        other => vec![f64::NAN.to_bits(), other.to_string().len() as u64],
    }
}

#[test]
fn a_cli_saved_joint_model_forecasts_bit_identically_in_every_process() {
    let scratch = Scratch::new();
    scratch.write("subjects.csv", "id,entry,exit\na,0,4\nb,0,6\n");
    scratch.write(
        "events.csv",
        "id,time,mark\na,4,cvd_death\nb,0,diagnosis\nb,1,visit\nb,5,visit\n",
    );
    scratch.write("new_subjects.csv", "id,entry,exit\nnew,0.5,2.5\n");
    scratch.write("new_events.csv", "id,time,mark\nnew,1,visit\n");
    let marks = "diagnosis:once,cvd_death:terminal,other_death:terminal,visit:recurrent";
    scratch.gam(&fit("subjects.csv", "events.csv", marks, "model.json"));
    let asked = forecast("model.json", "new_subjects.csv", "new_events.csv", "0.25,3,40");
    scratch.gam(&[&asked[..], &["--out", "forecast.json"]].concat());
    let written: serde_json::Value =
        serde_json::from_str(&scratch.read("forecast.json")).expect("parse forecast");
    let cli = &written["forecasts"][0];
    assert_eq!(cli["id"], "new");

    let new = tables(&[("new", 0.5, 2.5)], &[("new", 1.0, "visit")]);
    let horizons = [0.25, 3.0, 40.0];
    let model = fit_joint_event_model(
        Some(vec![
            ("diagnosis".to_string(), MarkKind::Once),
            ("cvd_death".to_string(), MarkKind::Terminal),
            ("other_death".to_string(), MarkKind::Terminal),
            ("visit".to_string(), MarkKind::Recurrent),
        ]),
        &tables(
            &[("a", 0.0, 4.0), ("b", 0.0, 6.0)],
            &[
                ("a", 4.0, "cvd_death"),
                ("b", 0.0, "diagnosis"),
                ("b", 1.0, "visit"),
                ("b", 5.0, "visit"),
            ],
        ),
    )
    .expect("in-memory fit");
    let in_memory = forecast_one(&model, &new, &horizons);
    let reloaded = forecast_one(
        &JointEventModel::load(&scratch.path("model.json"))
            .expect("reload the CLI's model"),
        &new,
        &horizons,
    );
    // The once-only diagnosis against both terminal causes takes the bracketed
    // quadrature route, so the comparison covers its reported error too.
    assert!(reloaded.incidence_error.iter().any(|&e| e > 0.0));
    for forecast in [&in_memory, &reloaded] {
        assert_eq!(json_bits(&cli["horizons"]), bits(forecast.horizons.iter().copied()));
        assert_eq!(json_bits(&cli["survival"]), bits(forecast.survival.iter().copied()));
        assert_eq!(json_bits(&cli["incidence"]), bits(forecast.incidence.iter().copied()));
        assert_eq!(
            json_bits(&cli["incidence_error"]),
            bits(forecast.incidence_error.iter().copied())
        );
    }
}

/// The CLI keeps no table checks of its own. Event rows may come in any order,
/// and an invalid table is refused by the encoder, naming the record and
/// leaving no saved model behind.
#[test]
fn a_cli_fit_takes_event_rows_in_any_order_and_refuses_invalid_tables() {
    let scratch = Scratch::new();
    let marks = "diagnosis:once,cvd_death:terminal,visit:recurrent";
    scratch.write("subjects.csv", "id,entry,exit\na,0,4\nb,0,6\n");
    scratch.write(
        "sorted.csv",
        "id,time,mark\na,4,diagnosis\na,4,cvd_death\nb,1,visit\nb,5,visit\n",
    );
    // The same rows interleaved across subjects, the later visit first, and the
    // terminal event listed before its simultaneous diagnosis.
    scratch.write(
        "shuffled.csv",
        "id,time,mark\nb,5,visit\na,4,cvd_death\nb,1,visit\na,4,diagnosis\n",
    );
    scratch.gam(&fit("subjects.csv", "sorted.csv", marks, "sorted.json"));
    scratch.gam(&fit("subjects.csv", "shuffled.csv", marks, "shuffled.json"));
    assert_eq!(scratch.read("shuffled.json"), scratch.read("sorted.json"));

    scratch.write("new_subjects.csv", "id,entry,exit\nnew,0.5,2.5\n");
    scratch.write("new_reversed.csv", "id,time,mark\nnew,2,visit\nnew,1,visit\n");
    scratch.write("new_sorted.csv", "id,time,mark\nnew,1,visit\nnew,2,visit\n");
    let [reversed, sorted] = ["new_reversed.csv", "new_sorted.csv"].map(|events| {
        scratch.gam(&forecast("sorted.json", "new_subjects.csv", events, "0.25,3")).stdout
    });
    assert_eq!(reversed, sorted);

    scratch.write("visit.csv", "id,time,mark\na,1,visit\n");
    scratch.write("duplicated.csv", "id,entry,exit\na,0,4\na,0,6\n");
    scratch.write("unknown.csv", "id,time,mark\nc,1,visit\n");
    // Positive control: the same visit fits against distinct, known subjects.
    scratch.gam(&fit("subjects.csv", "visit.csv", marks, "control.json"));
    for (subjects, events, reason) in [
        ("subjects.csv", "unknown.csv", "subject \"c\" is not in the subjects table"),
        ("duplicated.csv", "visit.csv", "subject \"a\" has two rows"),
    ] {
        let error = scratch.refused(&fit(subjects, events, marks, "refused.json"));
        assert!(error.contains(reason), "{reason}: {error}");
        assert!(!scratch.path("refused.json").exists(), "{reason}");
    }
}

/// A model file the reader refuses exits with the data code, the category
/// `gamfit` raises (`DataError`) for the same file; a model path that cannot be
/// read is the invocation's, so it exits with the formula code.
#[test]
fn a_cli_forecast_refuses_a_bad_model_file_with_its_category() {
    let scratch = Scratch::new();
    scratch.write("subjects.csv", "id,entry,exit\na,0,4\nb,0,6\n");
    scratch.write("events.csv", "id,time,mark\na,4,cvd_death\nb,1,visit\n");
    let marks = "cvd_death:terminal,visit:recurrent";
    scratch.gam(&fit("subjects.csv", "events.csv", marks, "model.json"));
    // Only a subject still at risk has a forecast: `a`'s history ended in a
    // terminal event, which the forecast refuses by name.
    scratch.write("at_risk.csv", "id,entry,exit\nb,0,6\n");
    scratch.write("visits.csv", "id,time,mark\nb,1,visit\n");
    let of = |model| forecast(model, "at_risk.csv", "visits.csv", "1");
    // Positive control: the saved model forecasts.
    scratch.gam(&of("model.json"));
    for (text, reason) in [
        ("not a saved model", "is not a model document"),
        (
            r#"{"kind": "gam", "version": 1, "model": {}}"#,
            r#"of kind "gam""#,
        ),
    ] {
        scratch.write("refused.json", text);
        let error = scratch.refusal(&of("refused.json"), Data);
        assert!(error.contains(reason), "{reason}: {error}");
    }
    let error = scratch.refusal(&of("missing.json"), Formula);
    assert!(error.contains("missing.json"), "{error}");
}
