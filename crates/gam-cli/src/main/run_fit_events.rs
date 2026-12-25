//! `gam fit-events` fits an event-history model from CSV tables; `gam forecast-events`
//! forecasts histories from a saved one. Both write a JSON document.

use crate::cli_args::{EventTablesArgs, FitEventsArgs, ForecastEventsArgs};
use crate::cli_errors::{CliError, CliResult};
use crate::model_build::print_inference_summary;
use crate::text_table::{TextTable, declared_marks, write_json};
use gam::data::load_csvwith_inferred_schema;
use gam::families::custom_family::BlockwiseFitOptions;
use gam::event_history::{
    CovariateSegment, CovariateValue, EventHistoryCohort, EventHistoryPredictor,
    ForecastRequest, FutureSegment, MarkKind, PopulationForecastRequest,
    ReferenceStrata, SubjectHistory, code_covariate_value, fit_event_history_formulas,
    mark_index_of, pit_uniform_distance, resolve_mark_vocabulary,
};
use ndarray::{Array2, ArrayView2, Axis};
use serde_json::{Map, Value, json};
use std::collections::HashMap;

/// The tables of a set of histories.
struct EventTables<'a> {
    subjects: TextTable<'a>,
    events: TextTable<'a>,
    covariates: Option<TextTable<'a>>,
}

impl<'a> EventTables<'a> {
    fn read(args: &'a EventTablesArgs) -> CliResult<Self> {
        Ok(Self {
            subjects: TextTable::read(&args.subjects)?,
            events: TextTable::read(&args.events)?,
            covariates: args.covariates.as_deref().map(TextTable::read).transpose()?,
        })
    }

    /// Every subject's history. The subjects table may say in `history_start` since when a
    /// subject's record is complete. `marks` holds the mark index of each event row and `kinds`
    /// the kind of each mark; a measured mark's row has its value in the optional column
    /// `value`, which is empty elsewhere. A segment's row is its row in the covariates
    /// table; without that table everybody has row zero throughout.
    fn histories(&self, marks: &[usize], kinds: &[MarkKind]) -> CliResult<Vec<SubjectHistory>> {
        let ids = self.subjects.column("id")?;
        let index: HashMap<&str, usize> = ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
        if index.len() < ids.len() {
            let message = "the subjects table names a subject in two rows";
            return Err(CliError::data(message.to_string()));
        }
        let position = |id: &str, table: &str| {
            index.get(id).copied().ok_or_else(|| {
                CliError::data(format!(
                    "subject {id:?} of the {table} table is not in the subjects table"
                ))
            })
        };
        let mut histories: Vec<SubjectHistory> = ids
            .iter()
            .zip(self.subjects.numbers("entry")?)
            .zip(self.subjects.numbers("exit")?)
            .zip(self.subjects.optional_numbers("history_start")?)
            .map(|(((id, entry), exit), history_start)| SubjectHistory {
                id: id.to_string(),
                entry,
                history_start,
                exit,
                events: Vec::new(),
                segments: Vec::new(),
                readings: Vec::new(),
            })
            .collect();
        let times = self.events.numbers("time")?;
        let values = if self.events.headers.iter().any(|name| name == "value") {
            self.events.column("value")?
        } else {
            vec![""; times.len()]
        };
        for (((id, time), &mark), value) in self.events.column("id")?.into_iter().zip(times).zip(marks).zip(values) {
            let value = match value {
                "" => None,
                text => Some(text.parse::<f64>().map_err(|_| {
                    CliError::data(format!("the value {text:?} of a measured mark is not a number"))
                })?),
            };
            histories[position(id, "events")?].record(kinds, time, mark, value)?;
        }
        if let Some(table) = &self.covariates {
            let starts = table.numbers("start")?;
            for (row, (id, start)) in table.column("id")?.into_iter().zip(starts).enumerate() {
                histories[position(id, "covariates")?].segments.push(CovariateSegment { start, row });
            }
        } else {
            for history in &mut histories {
                history.segments.push(CovariateSegment { start: history.opens(), row: 0 });
            }
        }
        Ok(histories)
    }

    /// The covariate columns' names.
    fn covariate_names(&self) -> Vec<String> {
        let headers = self.covariates.iter().flat_map(|table| &table.headers);
        headers.filter(|name| !["id", "start"].contains(&name.as_str())).cloned().collect()
    }

    /// The covariate table with `coded` giving a column's numbers from its cells.
    fn covariate_matrix(
        &self,
        names: &[String],
        mut coded: impl FnMut(usize, &[&str]) -> CliResult<Vec<f64>>,
    ) -> CliResult<Array2<f64>> {
        let Some(table) = &self.covariates else {
            return if names.is_empty() {
                Ok(Array2::zeros((1, 0)))
            } else {
                Err(format!("the model has the covariates {names:?}, so it needs --covariates").into())
            };
        };
        let mut matrix = Array2::zeros((table.rows.len(), names.len()));
        for (j, name) in names.iter().enumerate() {
            matrix.column_mut(j).assign(&ndarray::Array1::from(coded(j, &table.column(name)?)?));
        }
        Ok(matrix)
    }

    /// The reference stratum of every subject, from `column` of the subjects table; zero
    /// without one.
    fn strata(&self, column: Option<&str>) -> CliResult<Vec<usize>> {
        let Some(name) = column else {
            return Ok(vec![0; self.subjects.rows.len()]);
        };
        let index = |cell: &str| {
            cell.parse::<usize>().map_err(|_| {
                CliError::data(format!(
                    "reference stratum {cell:?} in column {name:?} must be a nonnegative integer index"
                ))
            })
        };
        self.subjects.column(name)?.into_iter().map(index).collect()
    }
}

fn rows(matrix: &Array2<f64>) -> Vec<Vec<f64>> {
    matrix.rows().into_iter().map(|r| r.to_vec()).collect()
}

fn forecast_json(f: &gam::event_history::Forecast) -> Value {
    json!({
        "horizons": f.horizons,
        "survival": f.survival,
        "survival_sd": f.survival_sd,
        "expected_counts": rows(&f.expected_counts),
        "expected_count_sd": rows(&f.expected_count_sds),
    })
}

fn rank_step_json(step: &gam::event_history::RankStep) -> Value {
    json!({
        "rank": step.rank,
        "score_eigenvalue": step.score_eigenvalue,
        "standardised_gain": step.standardised_gain,
        "proposed_rate": step.proposed_rate,
        "at_resolution_limit": step.at_resolution_limit,
        "rate_held": step.rate_held,
        "ridge_log_lambda": step.ridge_log_lambda,
        "evidence_gain": step.evidence_gain,
        "log_likelihood_gain": step.log_likelihood_gain,
        "accepted": step.accepted(),
        "growth_unresolved": step.unresolved().map(|growth| json!({
            "gauss_hermite_order": growth.gauss_hermite_order,
            "integral": growth.integral.name(),
            "reason": growth.reason,
        })),
    })
}

/// `gam forecast-events`: the forecasts a saved predictor makes for the tables' histories.
pub(crate) fn run_forecast_events(args: ForecastEventsArgs) -> CliResult<()> {
    let predictor = EventHistoryPredictor::load(&args.model)?;
    if args.tables.horizons_after_exit.is_empty() {
        return Err("a forecast needs --horizons-after-exit".into());
    }
    let tables = EventTables::read(&args.tables)?;
    let mark = |label| mark_index_of(predictor.mark_names(), label);
    let marks = tables.events.column("mark")?.into_iter().map(mark).collect::<Result<Vec<_>, _>>()?;
    let histories = tables.histories(&marks, predictor.mark_kinds())?;
    let names = predictor.covariate_names();
    let covariates = tables.covariate_matrix(names, |j, cells| {
        let levels = &predictor.covariate_levels()[j];
        let code = |cell: &&str| {
            let value = match cell.parse::<f64>() {
                Ok(number) if levels.is_empty() => CovariateValue::Number(number),
                _ => CovariateValue::Label(cell.to_string()),
            };
            code_covariate_value(&names[j], levels, value)
        };
        Ok(cells.iter().map(code).collect::<Result<_, _>>()?)
    })?;
    let strata = tables.strata(args.tables.reference_stratum.as_deref())?;
    let mut document = Map::new();
    document.insert("marks".to_string(), json!(predictor.mark_names()));
    insert_forecasts(&mut document, &predictor, covariates.view(), &histories, &strata, &args.tables)?;
    write_json(args.tables.out.as_deref(), &Value::Object(document))
}

/// The forecast of every history that is under follow-up at the cutoff, if there is one, and beside
/// it the forecast of the same window without the history: from the stationary prior, at the
/// covariates in force when the window opens.
fn insert_forecasts(
    document: &mut Map<String, Value>,
    predictor: &EventHistoryPredictor,
    covariates: ArrayView2<'_, f64>,
    histories: &[SubjectHistory],
    strata: &[usize],
    args: &EventTablesArgs,
) -> CliResult<()> {
    let mut forecasts = Vec::with_capacity(histories.len());
    for (history, &stratum) in histories.iter().zip(strata) {
        let history = match args.forecast_cutoff {
            Some(cutoff) if cutoff <= history.entry || cutoff > history.exit => continue,
            Some(cutoff) => &history.prefix(cutoff, predictor.mark_kinds())?,
            None => history,
        };
        let horizons: Vec<f64> = args.horizons_after_exit.iter().map(|h| history.exit + h).collect();
        let request = ForecastRequest { history, covariates, stratum, horizons: &horizons, future: &[] };
        let informed = predictor.forecast(&request)?;
        let row = history.covariate_row_at(history.exit, false);
        let alone = predictor.population_forecast(&PopulationForecastRequest {
            start: history.exit,
            horizons: &horizons,
            future: &[FutureSegment { start: history.exit, covariates: covariates.row(row).to_vec() }],
            stratum,
        })?;
        let mut entry = forecast_json(&informed);
        entry["id"] = json!(history.id);
        entry["without_history"] = forecast_json(&alone);
        forecasts.push(entry);
    }
    if let Some(cutoff) = args.forecast_cutoff {
        document.insert("forecast_cutoff".to_string(), json!(cutoff));
        document.insert("forecast_skipped".to_string(), json!(histories.len() - forecasts.len()));
    }
    document.insert("forecasts".to_string(), Value::Array(forecasts));
    Ok(())
}

/// One formula for every mark, or one per mark by name.
fn mark_formulas(args: &FitEventsArgs, mark_names: &[String]) -> Result<Vec<String>, String> {
    match (&args.formula, args.mark_formula.is_empty()) {
        (Some(formula), true) => Ok(vec![formula.clone()]),
        (None, false) => {
            let mut per_mark: Vec<Option<String>> = vec![None; mark_names.len()];
            for entry in &args.mark_formula {
                let (name, rhs) = entry
                    .split_once('=')
                    .ok_or_else(|| format!("--mark-formula entry {entry:?} is not NAME=RHS"))?;
                let index = mark_names
                    .iter()
                    .position(|m| m == name.trim())
                    .ok_or_else(|| {
                        format!(
                            "--mark-formula names mark {:?}, not in the vocabulary {mark_names:?}",
                            name.trim()
                        )
                    })?;
                if per_mark[index].replace(rhs.trim().to_string()).is_some() {
                    return Err(format!(
                        "--mark-formula gives mark {:?} two formulas",
                        name.trim()
                    ));
                }
            }
            per_mark
                .into_iter()
                .zip(mark_names.iter())
                .map(|(formula, name)| {
                    formula.ok_or_else(|| format!("--mark-formula gives mark {name:?} no formula"))
                })
                .collect()
        }
        (Some(_), false) => {
            Err(
                "give either --formula or one --mark-formula per mark, not both".to_string(),
            )
        }
        (None, true) => {
            Err(
                "a log-intensity formula is needed: --formula, or one --mark-formula per mark"
                    .to_string(),
            )
        }
    }
}

/// `gam fit-events`: the fit's summary, its forecasts, and the model it saves.
pub(crate) fn run_fit_events(args: FitEventsArgs) -> CliResult<()> {
    let tables = EventTables::read(&args.tables)?;
    let event_marks = tables.events.column("mark")?;
    // The mark vocabulary: declared with kinds, or the observed marks, all
    // recurrent; the cohort resolver also indexes every event's mark.
    if args.marks.is_empty() && event_marks.is_empty() {
        return Err(
            "the events table has no rows, so the marks must be declared with --marks name:kind,..."
                .into(),
        );
    }
    let (mark_names, mark_kinds, marks) =
        resolve_mark_vocabulary(declared_marks(&args.marks)?, &event_marks)?;
    let subjects = tables.histories(&marks, &mark_kinds)?;
    let covariate_names = tables.covariate_names();
    let (table, covariate_levels): (_, Vec<Vec<String>>) = match args.tables.covariates.as_deref() {
        Some(path) => {
            let table = load_csvwith_inferred_schema(path)?;
            let place = |name: &String| table.headers.iter().position(|header| header == name);
            let places: Vec<usize> = covariate_names.iter().filter_map(place).collect();
            let levels = places.iter().map(|&column| table.schema.columns[column].levels.clone());
            (table.values.select(Axis(1), &places), levels.collect())
        }
        None => (Array2::zeros((1, 0)), Vec::new()),
    };
    let mut cohort = EventHistoryCohort {
        mark_names: mark_names.clone(),
        mark_kinds: mark_kinds.clone(),
        covariate_names: covariate_names.clone(),
        covariate_levels: covariate_levels.clone(),
        covariates: table,
        subjects,
    };
    let formulas = mark_formulas(&args, &mark_names)?;
    // The reference population, when the baselines are to be the incidence
    // among those still at risk rather than the rate over the cohort as it
    // started. The strata's profiles are rows of the covariate table; a
    // column of the subjects table assigns subjects to them.
    let subject_stratum = tables.strata(args.tables.reference_stratum.as_deref())?;
    let (profiles, assigned) = (args.reference_row.len(), args.tables.reference_stratum.is_some());
    if (assigned && profiles == 0) || (!assigned && profiles > 1) {
        return Err(format!(
            "{profiles} --reference-row profiles: several need --reference-stratum to say which subject is in which, and it needs at least one"
        )
        .into());
    }
    let reference = (!args.reference_row.is_empty()).then(|| ReferenceStrata {
        rows: args.reference_row.clone(),
        subject: subject_stratum.clone(),
    });
    let has_reference = reference.is_some();
    let fit = fit_event_history_formulas(
        &mut cohort,
        &formulas,
        BlockwiseFitOptions::default(),
        reference,
    )?;
    let predictor = EventHistoryPredictor::of(&fit, &cohort)?;
    // Before anything that may be refused, such as a horizon: the fit is the costly part.
    if let Some(path) = &args.save_model {
        predictor.save(path)?;
    }
    print_inference_summary(
        &fit.inference_notes.advisories,
        &fit.inference_notes.informational,
    );

    let mut pits = Vec::new();
    for (subject, &stratum) in cohort.subjects.iter().zip(&subject_stratum) {
        pits.extend(predictor.predictive_pit(cohort.covariates.view(), subject, stratum)?);
    }
    let reml_score = fit
        .fit
        .comparable_reml_score()
        .map_err(|error| format!("failed to compute comparable REML score: {error}"))?;
    let q = &fit.quadrature;
    let mut summary: Map<String, Value> = [
        ("marks", json!(mark_names)),
        ("mark_kinds", json!(mark_kinds.iter().map(|kind| kind.name()).collect::<Vec<_>>())),
        ("covariates", json!(covariate_names)),
        ("covariate_levels", json!(covariate_levels)),
        // One formula for all marks, or one for each.
        ("formula", if let [formula] = &formulas[..] { json!(formula) } else { json!(formulas) }),
        // Where the fitted bases differ from the literal request, and the defaults chosen for it.
        ("inference_notes", json!({
            "advisories": fit.inference_notes.advisories,
            "informational": fit.inference_notes.informational,
        })),
        ("rank", json!(fit.rank())),
        // Whether the evidence chose the rank, or a decision stopped the search because the
        // quadrature could not resolve it.
        ("rank_verdict", json!(match fit.unresolved_growth() {
            Some(_) => "growth_unresolved",
            None => "evidence",
        })),
        ("rank_path", json!(fit.rank_path.iter().map(rank_step_json).collect::<Vec<_>>())),
        ("atom_evidence", json!(fit.atom_evidence())),
        ("covariance", json!(rows(&fit.covariance))),
        ("eigenvalues", json!(fit.eigenvalues.to_vec())),
        ("eigenvalue_sd", json!(fit.eigenvalue_sd.to_vec())),
        ("eigenvectors", json!(rows(&fit.eigenvectors))),
        ("effective_rank", json!(fit.effective_rank)),
        ("log_likelihood", json!(fit.fit.log_likelihood)),
        ("reml_score", json!(reml_score)),
        ("raw_reml_score", json!(fit.fit.reml_score())),
        // What the fit cost (#2986): the number of iterations, and the nodes that one walks.
        ("outer_iterations", json!(fit.fit.outer_iterations)),
        ("inner_cycles", json!(fit.fit.inner_cycles)),
        ("outer_gradient_norm", json!(fit.fit.outer_gradient_norm)),
        ("total_nodes", json!(fit.nodes.total_nodes)),
        ("max_subject_nodes", json!(fit.nodes.max_subject_nodes())),
        ("time_scale", json!(fit.time_scale)),
        ("loadings", json!(rows(&fit.loadings))),
        ("rates", json!(fit.rates)),
        ("rate_held", json!(fit.rate_held)),
        ("atom_log_lambdas", json!(fit.atom_log_lambdas)),
        ("coefficients", json!(
            (0..fit.marks()).map(|d| fit.mark_coefficients(d).to_vec()).collect::<Vec<_>>()
        )),
        ("quadrature", json!({
            "gauss_hermite_order": q.gauss_hermite_order,
            "mesh_refinement": q.mesh_refinement,
            "log_likelihood": q.log_likelihood,
            "gauss_hermite_check": {
                "order": q.gauss_hermite.candidate,
                "coefficient_shift": q.gauss_hermite.coefficient_shift,
                "log_likelihood": q.gauss_hermite.log_likelihood,
            },
            "mesh_check": {
                "refinement": q.mesh.candidate,
                "coefficient_shift": q.mesh.coefficient_shift,
                "log_likelihood": q.mesh.log_likelihood,
            },
        })),
        ("pit_spells", json!(pits.len())),
        ("pit_events", json!(pits.iter().filter(|p| p.observed).count())),
        ("pit_distance", json!(pit_uniform_distance(&pits))),
    ]
    .map(|(name, value)| (name.to_string(), value))
    .into_iter()
    .collect();
    let mut add = |name: &str, value: Value| summary.insert(name.to_string(), value);
    let noise = fit.measurement_noise();
    if !noise.is_empty() {
        let noise = noise.into_iter().map(|(mark, sd)| (mark_names[mark].clone(), json!(sd)));
        add("measurement_noise", Value::Object(noise.collect()));
    }
    if has_reference {
        // The steps of the reference grid and its certificate, in posterior standard deviations.
        add("reference_refinements", json!(fit.reference_refinements));
        add("reference_masks", json!(fit.centring.as_ref().map_or(0, |c| c.masks)));
        add("reference_certificate", json!(fit.reference_certificate));
    }
    if fit.rank() > 0 {
        let mut states = Vec::with_capacity(cohort.subjects.len());
        for (subject, &stratum) in cohort.subjects.iter().zip(&subject_stratum) {
            let state = predictor.latent_state(cohort.covariates.view(), subject, stratum)?;
            states.push(json!({
                "id": subject.id,
                "time": state.times,
                "mean": rows(&state.mean),
                "covariance": state.covariance.iter().map(rows).collect::<Vec<_>>(),
            }));
        }
        add("latent_states", Value::Array(states));
    }
    if !args.tables.horizons_after_exit.is_empty() {
        insert_forecasts(&mut summary, &predictor, cohort.covariates.view(), &cohort.subjects, &subject_stratum, &args.tables)?;
    }
    write_json(args.tables.out.as_deref(), &Value::Object(summary))
}
