//! Python bindings for the event-history family: fit from arrays, then
//! forecast and score subjects from the in-memory fit. Every rule about the
//! data (mark kinds, categorical levels, follow-up) lives in the Rust cohort
//! validation; this layer only moves arrays.

use crate::errors::{
    category_error, detach_typed_py_result, py_value_error, saved_document_error_to_pyerr,
};
use gam::families::custom_family::BlockwiseFitOptions;
use gam::event_history::{
    CovariateCells, CovariateSegment, CovariateValue, EventHistoryCohort, EventHistoryError,
    EventHistoryFit, EventHistoryPredictor, ForecastRequest, FutureSegment, MarkKind,
    PopulationForecastRequest, ReferenceStrata, SubjectHistory, code_covariate_value,
    fit_event_history_formulas, mark_index_of, pit_uniform_distance, resolve_mark_vocabulary,
};
use ndarray::{Array2, Array3};
use numpy::{PyArray1, PyArray2, PyArray3};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyModule};
use std::sync::Arc;

fn event_error_to_pyerr(error: EventHistoryError) -> PyErr {
    category_error(error.error_category(), error.to_string())
}

/// [`detach_typed_py_result`] for the calls of the event-history engine.
fn detach_event_result<T, F>(py: Python<'_>, context: &'static str, f: F) -> PyResult<T>
where
    T: Send,
    F: FnOnce() -> Result<T, EventHistoryError> + Send,
{
    detach_typed_py_result(py, context, f, event_error_to_pyerr)
}

/// A fitted event-history model held in memory.
#[pyclass(module = "gamfit._rust", name = "_EventHistoryModel", frozen)]
pub(crate) struct PyEventHistoryModel {
    fit: Arc<EventHistoryFit>,
    predictor: Arc<EventHistoryPredictor>,
    cohort: Arc<EventHistoryCohort>,
    /// Each training subject's reference stratum, so prediction divides by
    /// the normaliser of the population that subject belongs to.
    strata: Vec<usize>,
}

/// Code one Python covariate record against the fitted schema: a continuous
/// covariate takes a number, a categorical one the `str` of its value, and the
/// cohort's levels decide the code.
fn coded_record(predictor: &EventHistoryPredictor, values: &[Bound<'_, PyAny>]) -> PyResult<Vec<f64>> {
    let names = predictor.covariate_names();
    if values.len() != names.len() {
        return Err(py_value_error(format!(
            "a covariate record has {} values for {} covariates",
            values.len(),
            names.len()
        )));
    }
    names
        .iter()
        .zip(predictor.covariate_levels())
        .zip(values)
        .map(|((name, levels), value)| {
            let value = if levels.is_empty() {
                CovariateValue::Number(value.extract::<f64>()?)
            } else {
                CovariateValue::Label(value.str()?.to_string())
            };
            code_covariate_value(name, levels, value).map_err(event_error_to_pyerr)
        })
        .collect()
}

fn future_segments(
    predictor: &EventHistoryPredictor,
    future: Vec<(f64, Vec<Bound<'_, PyAny>>)>,
) -> PyResult<Vec<FutureSegment>> {
    future
        .into_iter()
        .map(|(start, record)| {
            Ok(FutureSegment {
                start,
                covariates: coded_record(predictor, &record)?,
            })
        })
        .collect()
}

fn forecast_dict<'py>(
    py: Python<'py>,
    result: gam::event_history::Forecast,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("horizons", result.horizons)?;
    out.set_item("survival", result.survival)?;
    out.set_item("survival_sd", result.survival_sd)?;
    out.set_item("expected_counts", PyArray2::from_owned_array(py, result.expected_counts))?;
    out.set_item("expected_count_sd", PyArray2::from_owned_array(py, result.expected_count_sds))?;
    Ok(out)
}

impl PyEventHistoryModel {
    /// The reference stratum of one training subject, refusing an index
    /// outside the cohort.
    fn stratum_of(&self, subject: usize) -> PyResult<usize> {
        self.strata
            .get(subject)
            .copied()
            .ok_or_else(|| py_value_error(format!("subject index {subject} is out of range")))
    }
}

#[pymethods]
impl PyEventHistoryModel {
    /// What the fit predicts with, and all of it a file keeps.
    fn predictor(&self) -> PyEventHistoryPredictor {
        PyEventHistoryPredictor { predictor: Arc::clone(&self.predictor) }
    }

    fn subject_ids(&self) -> Vec<String> {
        self.cohort.subjects.iter().map(|s| s.id.clone()).collect()
    }

    fn subject_exits(&self) -> Vec<f64> {
        self.cohort.subjects.iter().map(|s| s.exit).collect()
    }

    /// Advisories from the covariate formulas: where the fitted bases differ
    /// from the literal request.
    fn inference_notes(&self) -> Vec<String> {
        self.fit.inference_notes.advisories.clone()
    }

    /// Defaults the covariate formulas' term builder chose on the user's
    /// behalf.
    fn informational_notes(&self) -> Vec<String> {
        self.fit.inference_notes.informational.clone()
    }

    /// Per reference grid the fit ran on, the move the next grid makes at the
    /// fitted coefficients, in posterior standard deviations; empty for
    /// stationary-prior centring.
    fn reference_refinements(&self) -> Vec<f64> {
        self.fit.reference_refinements.clone()
    }

    fn reference_masks(&self) -> usize {
        self.fit.centring.as_ref().map_or(0, |c| c.masks)
    }

    /// The reference grid's certificate: the moves finer grids make the
    /// fitted coefficients take, closed by a geometric-tail estimate, in posterior
    /// standard deviations.
    fn reference_certificate(&self) -> Option<f64> {
        self.fit.reference_certificate
    }

    fn atom_evidence(&self) -> Vec<f64> {
        self.fit.atom_evidence()
    }

    fn rank_path<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for step in &self.fit.rank_path {
            let item = PyDict::new(py);
            item.set_item("rank", step.rank)?;
            item.set_item("score_eigenvalue", step.score_eigenvalue)?;
            item.set_item("standardised_gain", step.standardised_gain)?;
            item.set_item("proposed_rate", step.proposed_rate)?;
            item.set_item("at_resolution_limit", step.at_resolution_limit)?;
            item.set_item("rate_held", step.rate_held)?;
            item.set_item("ridge_log_lambda", step.ridge_log_lambda)?;
            item.set_item("evidence_gain", step.evidence_gain)?;
            item.set_item("log_likelihood_gain", step.log_likelihood_gain)?;
            item.set_item("accepted", step.accepted())?;
            let growth_unresolved = match step.unresolved() {
                Some(growth) => {
                    let entry = PyDict::new(py);
                    entry.set_item("gauss_hermite_order", growth.gauss_hermite_order)?;
                    entry.set_item("integral", growth.integral.name())?;
                    entry.set_item("reason", &growth.reason)?;
                    Some(entry)
                }
                None => None,
            };
            item.set_item("growth_unresolved", growth_unresolved)?;
            out.append(item)?;
        }
        Ok(out)
    }

    fn covariance<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        PyArray2::from_owned_array(py, self.fit.covariance.clone())
    }

    fn temporal_covariance<'py>(&self, py: Python<'py>, lag: f64) -> Bound<'py, PyArray2<f64>> {
        PyArray2::from_owned_array(py, self.fit.temporal_covariance(lag))
    }

    fn eigenvalues<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_owned_array(py, self.fit.eigenvalues.clone())
    }

    fn eigenvalue_sd<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_owned_array(py, self.fit.eigenvalue_sd.clone())
    }

    fn eigenvectors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        PyArray2::from_owned_array(py, self.fit.eigenvectors.clone())
    }

    fn effective_rank(&self) -> f64 {
        self.fit.effective_rank
    }

    fn loadings<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        PyArray2::from_owned_array(py, self.fit.loadings.clone())
    }

    /// The smoothed latent state of one training subject: node times, the
    /// posterior mean (`nodes × atoms`) and the posterior covariance
    /// (`nodes × atoms × atoms`) of the atoms given the whole history.
    fn latent_state<'py>(&self, py: Python<'py>, subject: usize) -> PyResult<Bound<'py, PyDict>> {
        let stratum = self.stratum_of(subject)?;
        let predictor = Arc::clone(&self.predictor);
        let cohort = Arc::clone(&self.cohort);
        let state = detach_event_result(py, "event-history latent state", move || {
            predictor.latent_state(cohort.covariates.view(), &cohort.subjects[subject], stratum)
        })?;
        let atoms = self.fit.rank();
        let mut covariance = Array3::<f64>::zeros((state.times.len(), atoms, atoms));
        for (n, matrix) in state.covariance.iter().enumerate() {
            covariance
                .index_axis_mut(ndarray::Axis(0), n)
                .assign(matrix);
        }
        let out = PyDict::new(py);
        out.set_item("time", state.times)?;
        out.set_item("mean", PyArray2::from_owned_array(py, state.mean))?;
        out.set_item("covariance", PyArray3::from_owned_array(py, covariance))?;
        Ok(out)
    }

    fn rates(&self) -> Vec<f64> {
        self.fit.rates.clone()
    }

    fn rate_held(&self) -> Vec<bool> {
        self.fit.rate_held.clone()
    }

    fn atom_log_lambdas(&self) -> Vec<f64> {
        self.fit.atom_log_lambdas.clone()
    }

    fn time_scale(&self) -> f64 {
        self.fit.time_scale
    }

    fn log_likelihood(&self) -> f64 {
        self.fit.fit.log_likelihood
    }

    /// Every measured mark's name and the standard deviation of a reading about its
    /// predictor and the latent state, in the mark's own unit.
    fn measurement_noise(&self) -> Vec<(String, f64)> {
        let names = self.predictor.mark_names();
        self.fit.measurement_noise().into_iter().map(|(mark, sd)| (names[mark].clone(), sd)).collect()
    }

    fn reml_score(&self) -> Option<f64> {
        self.fit.fit.reml_score()
    }

    fn outer_iterations(&self) -> usize {
        self.fit.fit.outer_iterations
    }

    fn coefficients(&self, mark: usize) -> PyResult<Vec<f64>> {
        if mark >= self.fit.marks() {
            return Err(py_value_error(format!(
                "mark index {mark} is outside the {} marks of the fit",
                self.fit.marks()
            )));
        }
        Ok(self.fit.mark_coefficients(mark).to_vec())
    }

    fn quadrature<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let q = &self.fit.quadrature;
        let out = PyDict::new(py);
        out.set_item("gauss_hermite_order", q.gauss_hermite_order)?;
        out.set_item("mesh_refinement", q.mesh_refinement)?;
        out.set_item("log_likelihood", q.log_likelihood)?;
        let gh = PyDict::new(py);
        gh.set_item("order", q.gauss_hermite.candidate)?;
        gh.set_item("coefficient_shift", q.gauss_hermite.coefficient_shift)?;
        gh.set_item("log_likelihood", q.gauss_hermite.log_likelihood)?;
        out.set_item("gauss_hermite_check", gh)?;
        let mesh = PyDict::new(py);
        mesh.set_item("refinement", q.mesh.candidate)?;
        mesh.set_item("coefficient_shift", q.mesh.coefficient_shift)?;
        mesh.set_item("log_likelihood", q.mesh.log_likelihood)?;
        out.set_item("mesh_check", mesh)?;
        Ok(out)
    }

    /// Forecast one training subject beyond its exit over a covariate path.
    #[pyo3(signature = (subject, horizons, future))]
    fn forecast<'py>(
        &self,
        py: Python<'py>,
        subject: usize,
        horizons: Vec<f64>,
        future: Vec<(f64, Vec<Bound<'py, PyAny>>)>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let stratum = self.stratum_of(subject)?;
        let predictor = Arc::clone(&self.predictor);
        let cohort = Arc::clone(&self.cohort);
        let future = future_segments(&self.predictor, future)?;
        let result = detach_event_result(py, "event-history forecast", move || {
            predictor.forecast(&ForecastRequest {
                history: &cohort.subjects[subject],
                covariates: cohort.covariates.view(),
                stratum,
                horizons: &horizons,
                future: &future,
            })
        })?;
        forecast_dict(py, result)
    }

    /// Predictive PIT of every spell of one training subject: the end
    /// times, whether each spell ended with an event, the PIT values, the
    /// marks that fired (one list per spell, empty for the censored tail)
    /// and the predictive mark probabilities at each spell's end.
    fn pit<'py>(&self, py: Python<'py>, subject: usize) -> PyResult<Bound<'py, PyDict>> {
        let stratum = self.stratum_of(subject)?;
        let predictor = Arc::clone(&self.predictor);
        let cohort = Arc::clone(&self.cohort);
        let pits = detach_event_result(py, "event-history pit", move || {
            predictor.predictive_pit(cohort.covariates.view(), &cohort.subjects[subject], stratum)
        })?;
        let marks = self.fit.marks();
        let mut probabilities = Array2::<f64>::zeros((pits.len(), marks));
        for (i, pit) in pits.iter().enumerate() {
            for d in 0..marks {
                probabilities[[i, d]] = pit.mark_probabilities[d];
            }
        }
        let out = PyDict::new(py);
        out.set_item("time", pits.iter().map(|p| p.time).collect::<Vec<_>>())?;
        out.set_item(
            "observed",
            pits.iter().map(|p| p.observed).collect::<Vec<_>>(),
        )?;
        out.set_item("pit", pits.iter().map(|p| p.pit).collect::<Vec<_>>())?;
        out.set_item(
            "marks",
            pits.iter().map(|p| p.marks.clone()).collect::<Vec<_>>(),
        )?;
        out.set_item(
            "mark_probabilities",
            PyArray2::from_owned_array(py, probabilities),
        )?;
        Ok(out)
    }

    /// The Kaplan–Meier distance of the cohort's predictive PITs from the
    /// uniform law over event and censored spells, with the spell and event
    /// counts it was read from; the distance is `None` for no spells.
    fn pit_distance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let predictor = Arc::clone(&self.predictor);
        let cohort = Arc::clone(&self.cohort);
        let strata = self.strata.clone();
        let (distance, spells, events) = detach_event_result(py, "event-history pit", move || {
            let mut pits = Vec::new();
            for (subject, &stratum) in cohort.subjects.iter().zip(&strata) {
                pits.extend(predictor.predictive_pit(cohort.covariates.view(), subject, stratum)?);
            }
            let events = pits.iter().filter(|p| p.observed).count();
            Ok((pit_uniform_distance(&pits), pits.len(), events))
        })?;
        let out = PyDict::new(py);
        out.set_item("distance", distance)?;
        out.set_item("spells", spells)?;
        out.set_item("events", events)?;
        Ok(out)
    }
}

/// What an event-history fit predicts with: the frozen schema, the probability
/// law, the reference population and the coefficient posterior.
///
/// It holds no cohort. The training subjects' histories and covariate rows are
/// not part of a predictor, so what `_EventHistoryModel` answers by subject
/// index has no counterpart here; a history brings its own rows through
/// `forecast_history` (gam#2966).
#[pyclass(module = "gamfit._rust", name = "_EventHistoryPredictor", frozen)]
pub(crate) struct PyEventHistoryPredictor {
    predictor: Arc<EventHistoryPredictor>,
}

impl PyEventHistoryPredictor {
    /// The predictor in a saved document.
    pub(crate) fn open(saved: Bound<'_, PyBytes>) -> PyResult<Self> {
        let predictor = EventHistoryPredictor::from_saved_bytes(saved.as_bytes())
            .map_err(saved_document_error_to_pyerr)?;
        Ok(Self {
            predictor: Arc::new(predictor),
        })
    }
}

#[pymethods]
impl PyEventHistoryPredictor {
    /// Write the predictor to `path`.
    fn save(&self, py: Python<'_>, path: String) -> PyResult<()> {
        let predictor = Arc::clone(&self.predictor);
        detach_typed_py_result(
            py,
            "event-history save",
            move || predictor.save(std::path::Path::new(&path)),
            saved_document_error_to_pyerr,
        )
    }

    fn mark_names(&self) -> Vec<String> {
        self.predictor.mark_names().to_vec()
    }

    fn mark_kinds(&self) -> Vec<String> {
        self.predictor
            .mark_kinds()
            .iter()
            .map(|kind| kind.name().to_string())
            .collect()
    }

    fn covariate_names(&self) -> Vec<String> {
        self.predictor.covariate_names().to_vec()
    }

    fn covariate_levels(&self) -> Vec<Vec<String>> {
        self.predictor.covariate_levels().to_vec()
    }

    fn rank(&self) -> usize {
        self.predictor.rank()
    }

    /// The posterior mean of `exp(η⁰)` at one covariate record and several
    /// times, `times × marks`.
    fn baseline_rates<'py>(
        &self,
        py: Python<'py>,
        values: Vec<Bound<'py, PyAny>>,
        times: Vec<f64>,
        stratum: usize,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let values = coded_record(&self.predictor, &values)?;
        let mut rows = Array2::zeros((times.len(), values.len() + 1));
        for (mut row, &time) in rows.rows_mut().into_iter().zip(&times) {
            for (cell, &value) in row.iter_mut().zip(values.iter().chain([&time])) {
                *cell = value;
            }
        }
        let rates = self.predictor.baseline_rates(rows.view(), stratum).map_err(event_error_to_pyerr)?;
        Ok(PyArray2::from_owned_array(py, rates))
    }

    /// Forecast a subject with no history from a covariate path alone.
    #[pyo3(signature = (start, horizons, future, stratum))]
    fn population_forecast<'py>(
        &self,
        py: Python<'py>,
        start: f64,
        horizons: Vec<f64>,
        future: Vec<(f64, Vec<Bound<'py, PyAny>>)>,
        stratum: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let future = future_segments(&self.predictor, future)?;
        let predictor = Arc::clone(&self.predictor);
        let result = detach_event_result(py, "event-history population forecast", move || {
            predictor.population_forecast(&PopulationForecastRequest {
                start,
                horizons: &horizons,
                future: &future,
                stratum,
            })
        })?;
        forecast_dict(py, result)
    }

    /// Forecast a history that is not a training subject's — or a training
    /// subject's prefix — from its own records: entry and exit, events as
    /// parallel time, mark-label and value vectors (a value for a measured mark
    /// alone), covariate segments as parallel
    /// start times and `covariates` records (one per segment, in the cohort's
    /// columns, coded here against its levels). With `cutoff`, the history is cut
    /// to what was known at the cutoff before forecasting.
    #[pyo3(signature = (entry, exit, event_time, event_marks, event_values, segment_start, covariates, cutoff, horizons, future, stratum))]
    fn forecast_history<'py>(
        &self,
        py: Python<'py>,
        entry: f64,
        exit: f64,
        event_time: Vec<f64>,
        event_marks: Vec<String>,
        event_values: Vec<Option<f64>>,
        segment_start: Vec<f64>,
        covariates: Vec<Vec<Bound<'py, PyAny>>>,
        cutoff: Option<f64>,
        horizons: Vec<f64>,
        future: Vec<(f64, Vec<Bound<'py, PyAny>>)>,
        stratum: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        if event_time.len() != event_marks.len() || event_time.len() != event_values.len() {
            return Err(py_value_error(
                "event_time, event_marks and event_values must have equal length".to_string(),
            ));
        }
        let mut table = Array2::<f64>::zeros((covariates.len(), self.predictor.covariate_names().len()));
        for (row, record) in covariates.iter().enumerate() {
            for (j, code) in coded_record(&self.predictor, record)?.into_iter().enumerate() {
                table[[row, j]] = code;
            }
        }
        if segment_start.len() != table.nrows() {
            return Err(py_value_error(format!(
                "{} segment starts for {} covariate rows",
                segment_start.len(),
                table.nrows()
            )));
        }
        let mut history = SubjectHistory {
            id: "history".to_string(),
            entry,
            exit,
            events: Vec::new(),
            segments: segment_start
                .iter()
                .enumerate()
                .map(|(row, &start)| CovariateSegment { start, row })
                .collect(),
            readings: Vec::new(),
        };
        for ((&time, label), &value) in event_time.iter().zip(&event_marks).zip(&event_values) {
            mark_index_of(self.predictor.mark_names(), label)
                .and_then(|mark| history.record(self.predictor.mark_kinds(), time, mark, value))
                .map_err(event_error_to_pyerr)?;
        }
        let future = future_segments(&self.predictor, future)?;
        let predictor = Arc::clone(&self.predictor);
        let result = detach_event_result(py, "event-history forecast", move || {
            let history = match cutoff {
                Some(cutoff) => history.prefix(cutoff, predictor.mark_kinds())?,
                None => history,
            };
            predictor.forecast(&ForecastRequest {
                history: &history,
                covariates: table.view(),
                stratum,
                horizons: &horizons,
                future: &future,
            })
        })?;
        forecast_dict(py, result)
    }
}

/// Fit an event-history model from flat arrays.
#[pyfunction]
#[pyo3(signature = (declared_marks, covariate_names, covariate_columns, subject_ids, entry, exit, event_subject, event_time, event_marks, event_values, segment_subject, segment_start, segment_row, formulas, reference_rows, reference_stratum))]
fn fit_event_history(
    py: Python<'_>,
    declared_marks: Option<Vec<(String, String)>>,
    covariate_names: Vec<String>,
    covariate_columns: Vec<Bound<'_, PyAny>>,
    subject_ids: Vec<String>,
    entry: Vec<f64>,
    exit: Vec<f64>,
    event_subject: Vec<usize>,
    event_time: Vec<f64>,
    event_marks: Vec<String>,
    event_values: Vec<Option<f64>>,
    segment_subject: Vec<usize>,
    segment_start: Vec<f64>,
    segment_row: Vec<usize>,
    formulas: Vec<String>,
    reference_rows: Vec<usize>,
    reference_stratum: Vec<usize>,
) -> PyResult<PyEventHistoryModel> {
    let n = subject_ids.len();
    if entry.len() != n || exit.len() != n {
        return Err(py_value_error(format!(
            "subject_ids, entry and exit must have one entry per subject ({n})"
        )));
    }
    if [event_time.len(), event_marks.len(), event_values.len()] != [event_subject.len(); 3] {
        return Err(py_value_error(
            "event_subject, event_time, event_marks and event_values must have equal length".to_string(),
        ));
    }
    if segment_subject.len() != segment_start.len() || segment_subject.len() != segment_row.len() {
        return Err(py_value_error(
            "segment_subject, segment_start and segment_row must have equal length".to_string(),
        ));
    }
    let declared = declared_marks
        .map(|pairs| {
            pairs
                .into_iter()
                .map(|(name, kind)| {
                    MarkKind::parse(&kind)
                        .map(|kind| (name, kind))
                        .map_err(event_error_to_pyerr)
                })
                .collect::<PyResult<Vec<(String, MarkKind)>>>()
        })
        .transpose()?;
    let event_mark_labels: Vec<&str> = event_marks.iter().map(String::as_str).collect();
    let (mark_names, mark_kinds, event_mark) = resolve_mark_vocabulary(declared, &event_mark_labels)
        .map_err(event_error_to_pyerr)?;
    if covariate_columns.len() != covariate_names.len() {
        return Err(py_value_error(format!(
            "{} covariate columns for {} covariate names",
            covariate_columns.len(),
            covariate_names.len()
        )));
    }
    // A column of labels is categorical; any other column is continuous. The
    // shared cohort encoder codes both, as the CLI's does.
    let mut encoded = Vec::with_capacity(covariate_columns.len());
    for column in &covariate_columns {
        let cells = match column.extract::<Vec<String>>() {
            Ok(labels) => CovariateCells::Labels(labels),
            Err(_) => CovariateCells::Numbers(column.extract::<Vec<f64>>()?),
        };
        encoded.push(cells.encode());
    }
    let rows = segment_row.iter().copied().max().map_or(0, |row| row + 1);
    let rows = encoded.first().map_or(rows, |(codes, _)| codes.len());
    let mut covariates = Array2::<f64>::zeros((rows, encoded.len()));
    let mut covariate_levels = Vec::with_capacity(encoded.len());
    for (j, (codes, levels)) in encoded.into_iter().enumerate() {
        if codes.len() != rows {
            return Err(py_value_error(format!(
                "covariate {:?} has {} values for {rows} rows",
                covariate_names[j],
                codes.len()
            )));
        }
        for (i, code) in codes.into_iter().enumerate() {
            covariates[[i, j]] = code;
        }
        covariate_levels.push(levels);
    }
    let mut subjects: Vec<SubjectHistory> = subject_ids
        .iter()
        .zip(entry.iter().zip(exit.iter()))
        .map(|(id, (&entry, &exit))| SubjectHistory {
            id: id.clone(),
            entry,
            exit,
            events: Vec::new(),
            segments: Vec::new(),
            readings: Vec::new(),
        })
        .collect();
    for (((&s, &time), &mark), &value) in
        event_subject.iter().zip(&event_time).zip(&event_mark).zip(&event_values)
    {
        let subject = subjects
            .get_mut(s)
            .ok_or_else(|| py_value_error(format!("event subject index {s} is out of range")))?;
        subject.record(&mark_kinds, time, mark, value).map_err(event_error_to_pyerr)?;
    }
    for ((&s, &start), &row) in segment_subject
        .iter()
        .zip(segment_start.iter())
        .zip(segment_row.iter())
    {
        let subject = subjects
            .get_mut(s)
            .ok_or_else(|| py_value_error(format!("segment subject index {s} is out of range")))?;
        subject.segments.push(CovariateSegment { start, row });
    }
    let mut cohort = EventHistoryCohort {
        mark_names,
        mark_kinds,
        covariate_names,
        covariate_levels,
        covariates,
        subjects,
    };
    // The reference population, when the baselines are to be the incidence
    // among those still at risk rather than the rate over the cohort as it
    // started. No rows means the stationary prior's centring, which is the
    // model the family has always fitted.
    let subject_strata = if reference_stratum.is_empty() {
        vec![0usize; subject_ids.len()]
    } else {
        reference_stratum.clone()
    };
    let reference = if reference_rows.is_empty() {
        None
    } else {
        Some(ReferenceStrata {
            rows: reference_rows,
            subject: reference_stratum,
        })
    };
    let (fit, predictor, cohort) = detach_event_result(py, "event-history fit", move || {
        let fit = fit_event_history_formulas(
            &mut cohort,
            &formulas,
            BlockwiseFitOptions::default(),
            reference,
        )?;
        let predictor = EventHistoryPredictor::of(&fit, &cohort)?;
        Ok((fit, predictor, cohort))
    })?;
    let strata = if fit.centring.is_none() {
        vec![0usize; cohort.subjects.len()]
    } else {
        subject_strata
    };
    Ok(PyEventHistoryModel {
        fit: Arc::new(fit),
        predictor: Arc::new(predictor),
        cohort: Arc::new(cohort),
        strata,
    })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyEventHistoryModel>()?;
    module.add_class::<PyEventHistoryPredictor>()?;
    module.add_function(wrap_pyfunction!(fit_event_history, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// It was a `FormulaError`, as if the call were wrong.
    #[test]
    fn an_event_fit_that_did_not_finish_is_a_convergence_error() {
        crate::test_support::attach(|py| {
            let raised = event_error_to_pyerr(EventHistoryError::Fit {
                reason: "stalled".to_string(),
            });
            assert!(raised.is_instance_of::<crate::errors::ConvergenceError>(py));
        });
    }
}
