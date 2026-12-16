//! `gam joint-events`: fit the joint event model to subjects and events tables
//! and save it, or condition a saved model on histories and forecast (#2961).
//! Both actions hand the tables to the one Rust model path the Python library
//! also calls; the vocabulary, identifiers and records are checked there.

use crate::cli_args::{
    JointEventsAction, JointEventsArgs, JointEventsFitArgs, JointEventsForecastArgs,
};
use crate::cli_errors::CliResult;
use crate::text_table::{TextTable, declared_marks, write_json};
use gam::event_history::joint::{
    EventTable, JointEventModel, JointTables, SubjectTable, fit_joint_event_model,
};
use ndarray::Array2;
use serde_json::json;
use std::path::Path;

/// The subjects table `(id, entry, exit)` and the events table `(id, time,
/// mark)` as the model's tables.
fn read_tables(subjects: &Path, events: &Path) -> Result<JointTables, String> {
    let subjects = TextTable::read(subjects)?;
    let events = TextTable::read(events)?;
    let text = |table: &TextTable<'_>, name: &str| -> Result<Vec<String>, String> {
        Ok(table.column(name)?.into_iter().map(str::to_string).collect())
    };
    Ok(JointTables {
        subjects: SubjectTable {
            id: text(&subjects, "id")?,
            entry: subjects.numbers("entry")?,
            exit: subjects.numbers("exit")?,
        },
        events: EventTable {
            id: text(&events, "id")?,
            time: events.numbers("time")?,
            mark: text(&events, "mark")?,
        },
        ..JointTables::default()
    })
}

fn fit(args: JointEventsFitArgs) -> CliResult<()> {
    let tables = read_tables(&args.subjects, &args.events)?;
    let model = fit_joint_event_model(declared_marks(&args.marks)?, &tables).map_err(|e| e.to_string())?;
    model.save(&args.out)?;
    Ok(())
}

fn rows(matrix: &Array2<f64>) -> Vec<Vec<f64>> {
    matrix.rows().into_iter().map(|r| r.to_vec()).collect()
}

fn forecast(args: JointEventsForecastArgs) -> CliResult<()> {
    let model = JointEventModel::load(&args.model)?;
    let tables = read_tables(&args.subjects, &args.events)?;
    let conditioned = model.condition(&tables).map_err(|e| e.to_string())?;
    let mut forecasts = Vec::with_capacity(conditioned.len());
    for history in &conditioned {
        let f = history
            .forecast(&args.horizons)
            .map_err(|e| e.to_string())?;
        forecasts.push(json!({
            "id": history.id(),
            "time": history.exit(),
            "horizons": f.horizons,
            "survival": f.survival,
            "incidence": rows(&f.incidence),
            "incidence_error": rows(&f.incidence_error),
        }));
    }
    let summary = json!({
        "marks": model.mark_names(),
        "mark_kinds": model.mark_kinds().iter().map(|k| k.name()).collect::<Vec<_>>(),
        "forecasts": forecasts,
    });
    write_json(args.out.as_deref(), &summary)?;
    Ok(())
}

pub(crate) fn run_joint_events(args: JointEventsArgs) -> CliResult<()> {
    match args.action {
        JointEventsAction::Fit(args) => fit(args),
        JointEventsAction::Forecast(args) => forecast(args),
    }
}
