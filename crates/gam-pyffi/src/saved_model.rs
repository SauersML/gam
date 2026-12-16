//! Fitted GAMs as Python holds them, and what makes one: a fit, a saved document, new groups.

use crate::joint_event_ffi::PyJointEventModel;
use crate::multinomial::PyMultinomialModel;
use crate::response_geometry::PyResponseGeometryModel;
use crate::*;
use gam::event_history::joint::JOINT_EVENT_MODEL_KIND;
use gam::families::fit_orchestration::{FitFailure, resolve_warm_start};
use gam::families::inference::saved_summary::{
    SummaryPayload, compare_saved_models, prediction_model_class_label, saved_model_summary,
};
use gam::families::inference::summary_text::render_summary_text;
use gam::families::multinomial::SAVED_MULTINOMIAL_KIND;
use gam::inference::model::SAVED_MODEL_KIND;
use gam::inference::model_extension::ExtendGroupRequest;
use gam::inference::model_payload_builders::fit_formula_to_payload;
use gam_predict::response_geometry::SAVED_RESPONSE_GEOMETRY_KIND;
use gam_problem::saved_model::{saved_model_header, write_saved_model};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::OnceLock;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyFittedModel>()?;
    module.add_function(wrap_pyfunction!(fit_table, module)?)?;
    module.add_function(wrap_pyfunction!(open_saved_model, module)?)?;
    module.add_function(wrap_pyfunction!(write_saved_model_file, module)?)?;
    module.add_function(wrap_pyfunction!(compare_models, module)?)
}

/// A fitted GAM beside the saved document it was opened from.
///
/// The document is the model's identity: handles are equal when their documents are, and a
/// handle pickles as its document. A new fit is opened from its document as well. A saved model
/// leaves out the state of the fit that has one entry per training row, so this makes a fresh
/// model and a loaded one the same.
#[pyclass(module = "gamfit._rust", name = "_FittedModel", frozen)]
pub(crate) struct PyFittedModel {
    pub(crate) model: Arc<FittedModel>,
    saved: Py<PyBytes>,
    summary: OnceLock<(serde_json::Value, Option<Array2<f64>>)>,
}

impl PyFittedModel {
    /// The fields of `gamfit.Summary`, with the coefficient covariance apart: it is an array in
    /// Python, not lists.
    fn summary_fields(&self) -> PyResult<&(serde_json::Value, Option<Array2<f64>>)> {
        #[derive(Serialize)]
        struct Fields {
            #[serde(flatten)]
            summary: SummaryPayload,
            text: String,
        }
        if let Some(fields) = self.summary.get() {
            return Ok(fields);
        }
        let mut summary = gam_runtime::parallel::install(|| saved_model_summary(&self.model))
            .map_err(estimation_error_to_pyerr)?;
        let covariance = summary.covariance.take();
        let text = render_summary_text(&summary);
        let fields = serde_json::to_value(Fields { summary, text }).map_err(|error| {
            category_error(
                gam::ErrorCategory::Internal,
                format!("failed to serialize the summary: {error}"),
            )
        })?;
        Ok(self.summary.get_or_init(|| (fields, covariance)))
    }
}

#[pymethods]
impl PyFittedModel {
    #[new]
    pub(crate) fn open(saved: Bound<'_, PyBytes>) -> PyResult<Self> {
        let document = saved.as_bytes();
        let model = detach_typed_py_result(
            saved.py(),
            "opening a saved model",
            move || FittedModel::from_saved_bytes(document),
            saved_model_error_to_pyerr,
        )?;
        Ok(Self {
            model: Arc::new(model),
            saved: saved.unbind(),
            summary: OnceLock::new(),
        })
    }

    /// The saved document.
    fn saved(&self, py: Python<'_>) -> Py<PyBytes> {
        self.saved.clone_ref(py)
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> (Bound<'py, PyType>, (Py<PyBytes>,)) {
        (slf.get_type(), (slf.get().saved(slf.py()),))
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        let py = other.py();
        other
            .cast::<Self>()
            .is_ok_and(|other| other.get().saved.as_bytes(py) == self.saved.as_bytes(py))
    }

    fn __hash__(&self, py: Python<'_>) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.saved.as_bytes(py).hash(&mut hasher);
        hasher.finish()
    }

    /// The model with the levels of a group that the fit did not see, added without a refit.
    fn extend_with_group(&self, py: Python<'_>, request_json: &str) -> PyResult<Self> {
        let request: ExtendGroupRequest = serde_json::from_str(request_json)
            .map_err(|error| py_value_error(format!("extend_with_group: {error}")))?;
        let model = Arc::clone(&self.model);
        let saved = detach_py_result(py, "extend_with_group", move || {
            let mut model = FittedModel::clone(&model);
            model.extend_with_group(request)?;
            model.to_saved_bytes().map_err(|error| error.to_string())
        })?;
        Self::open(PyBytes::new(py, &saved))
    }

    /// The fields of `gamfit.Summary`.
    fn summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let (fields, covariance) = self.summary_fields()?;
        let summary = json_value_to_py(py, fields)?.into_bound(py);
        let covariance = covariance.as_ref().map(|matrix| PyArray2::from_array(py, matrix));
        summary.set_item("covariance", covariance)?;
        Ok(summary)
    }

    #[getter]
    fn formula(&self) -> &str {
        &self.model.payload().formula
    }

    #[getter]
    fn used_device(&self) -> bool {
        self.model.payload().used_device
    }

    /// The columns a prediction reads.
    #[getter]
    fn prediction_columns(&self) -> PyResult<Vec<String>> {
        let columns = self.model.prediction_required_columns().map_err(py_value_error)?;
        Ok(columns.into_iter().collect())
    }

    /// The columns of the table the model was fitted from.
    #[getter]
    fn training_headers(&self) -> Option<Vec<String>> {
        self.model.training_headers.clone()
    }

    #[getter]
    fn training_table_kind(&self) -> &str {
        &self.model.training_table_kind
    }

    /// See [`gam_predict::model_frame::positional_headers`].
    fn positional_headers(&self, width: usize) -> PyResult<Vec<String>> {
        gam_predict::model_frame::model_positional_headers(&self.model, width)
            .map_err(frame_error_to_pyerr)
    }

    /// What the fit changed in the request, such as a basis reduced to the support of the data.
    #[getter]
    fn inference_notes(&self) -> Vec<String> {
        self.model.payload().inference_notes.clone()
    }

    /// What the engine chose where the request said nothing, such as the number of knots.
    #[getter]
    fn informational_notes(&self) -> Vec<String> {
        self.model.payload().informational_notes.clone()
    }

    /// The name of the model's class, as in the summary.
    #[getter]
    fn predict_class_name(&self) -> String {
        prediction_model_class_label(&self.model)
    }

    #[getter]
    fn is_survival(&self) -> bool {
        matches!(
            self.model.payload().family_state,
            FittedFamily::Survival { .. } | FittedFamily::LatentSurvival { .. }
        )
    }

    #[getter]
    fn is_marginal_slope(&self) -> bool {
        matches!(
            prediction_model_class_label(&self.model).as_str(),
            "bernoulli marginal-slope" | "survival marginal-slope"
        )
    }

    #[getter]
    fn is_transformation_normal(&self) -> bool {
        matches!(self.model.payload().family_state, FittedFamily::TransformationNormal { .. })
    }

    /// The column of the response, if the formula names one. `Surv(...)` has several.
    #[getter]
    fn response_name(&self) -> Option<String> {
        gam::terms::inference::formula_dsl::formula_response_column(&self.model.payload().formula)
    }

    /// The response of `rows` as the fit codes it: a class is its number.
    fn observed_response(
        &self,
        py: Python<'_>,
        rows: PyRef<'_, PyEncodedTable>,
    ) -> PyResult<Vec<f64>> {
        let Some(name) = self.response_name() else {
            return Err(py_value_error(format!(
                "{:?} has no single response column to compare predictions with; score a survival \
                 model with SurvivalPrediction.concordance",
                self.model.payload().formula
            )));
        };
        let table = rows.labelled_rows(py, &self.model)?;
        Ok(table.values.column(table.column_map()[&name]).to_vec())
    }

    /// Whether `observed` are classes, 0 or 1, that the model gives the probability of. A
    /// binomial model of proportions has no classes.
    fn predicts_classes(&self, observed: Vec<f64>) -> bool {
        let binomial = match &self.model.payload().family_state {
            FittedFamily::LatentBinary { .. } => true,
            FittedFamily::Standard { likelihood, .. }
            | FittedFamily::LocationScale { likelihood, .. }
            | FittedFamily::MarginalSlope { likelihood, .. } => {
                matches!(likelihood.response, ResponseFamily::Binomial)
            }
            FittedFamily::Survival { .. }
            | FittedFamily::TransformationNormal { .. }
            | FittedFamily::LatentSurvival { .. } => false,
        };
        binomial && observed.iter().all(|&value| value == 0.0 || value == 1.0)
    }

    /// The scale and the degrees of freedom of a Student-t fit.
    #[getter]
    fn student_t(&self) -> Option<(f64, f64)> {
        match self.model.likelihood().response {
            ResponseFamily::StudentT { sigma, nu } => Some((sigma, nu)),
            _ => None,
        }
    }

    /// The column of a prediction that holds its point on the response scale.
    #[getter]
    fn point_column(&self) -> &'static str {
        self.model.predict_model_class().point_column()
    }
}

/// Fits a table. The multinomial family has a vector response, and with it a driver and a kind
/// of model of its own.
#[pyfunction(signature = (rows, formula, config_json, warm_start = None))]
fn fit_table<'py>(
    py: Python<'py>,
    rows: PyRef<'py, PyEncodedTable>,
    formula: String,
    config_json: &str,
    warm_start: Option<PyRef<'py, PyFittedModel>>,
) -> PyResult<Bound<'py, PyAny>> {
    let config = parse_fit_config(Some(config_json))
        .map_err(|reason| workflow_error_to_pyerr(reason.into()))?;
    let has_classes = config
        .family
        .as_deref()
        .is_some_and(gam::families::fit_orchestration::is_multinomial_family_name);
    if has_classes && warm_start.is_some() {
        return Err(py_value_error(
            "warm_start_from is not supported for multinomial fits".to_string(),
        ));
    }
    let warm_start = warm_start.map(|model| Arc::clone(&model.model));
    let dataset = &rows.dataset;
    let saved = detach_typed_py_result(
        py,
        "fit",
        move || {
            if has_classes {
                multinomial::fit(dataset, &formula, &config)
            } else {
                fit_gam(dataset, formula, config, warm_start.as_deref())
            }
        },
        workflow_error_to_pyerr,
    )?;
    open_saved_model(PyBytes::new(py, &saved))
}

fn fit_gam(
    dataset: &EncodedDataset,
    formula: String,
    mut config: FitConfig,
    warm_start: Option<&FittedModel>,
) -> Result<Vec<u8>, WorkflowError> {
    if let Some(model) = warm_start {
        let start = resolve_warm_start(model.payload(), &formula, dataset, &config)?;
        config.warm_start = Some(start);
    }
    let payload = fit_formula_to_payload(formula, dataset, &config)?;
    FittedModel::from_payload(payload).to_saved_bytes().map_err(unsaved)
}

/// The error of a fit that ended with a model the engine cannot save: a fault of the engine, not
/// of the fit.
pub(crate) fn unsaved(error: impl std::fmt::Display) -> WorkflowError {
    FitFailure::raised(
        gam::FailureCategory::Invariant,
        format!("failed to serialize model: {error}"),
    )
    .into()
}

/// Opens a saved model of any kind that `gamfit.load` returns, by the kind in its header. The
/// GAM reader takes what has no readable header, and says what is wrong with it.
#[pyfunction]
fn open_saved_model<'py>(saved: Bound<'py, PyBytes>) -> PyResult<Bound<'py, PyAny>> {
    let py = saved.py();
    let kind = saved_model_header(saved.as_bytes()).ok().and_then(|header| header.kind);
    match kind.as_deref() {
        None | Some(SAVED_MODEL_KIND) => Ok(Bound::new(py, PyFittedModel::open(saved)?)?.into_any()),
        Some(SAVED_MULTINOMIAL_KIND) => {
            Ok(Bound::new(py, PyMultinomialModel::open(saved)?)?.into_any())
        }
        Some(SAVED_RESPONSE_GEOMETRY_KIND) => {
            Ok(Bound::new(py, PyResponseGeometryModel::open(saved)?)?.into_any())
        }
        Some(JOINT_EVENT_MODEL_KIND) => {
            Ok(Bound::new(py, PyJointEventModel::open(saved)?)?.into_any())
        }
        Some(other) => Err(DataError::new_err(format!(
            "this is a saved model of kind {other:?}; gamfit.load reads saved GAM, multinomial, \
             response-geometry and joint event models"
        ))),
    }
}

/// Writes a saved document with the writer that the command line uses: a save that fails leaves
/// the file as it was.
#[pyfunction]
fn write_saved_model_file(
    py: Python<'_>,
    path: std::path::PathBuf,
    saved: Bound<'_, PyBytes>,
) -> PyResult<()> {
    let document = saved.as_bytes();
    py.detach(move || write_saved_model(&path, document))
        .map_err(saved_document_error_to_pyerr)
}

/// The ranking of `gam compare`: fitted models by their corrected AIC.
#[pyfunction(signature = (fits, names = None))]
fn compare_models(
    py: Python<'_>,
    fits: Vec<PyRef<'_, PyFittedModel>>,
    names: Option<Vec<String>>,
) -> PyResult<PyObject> {
    let names = names.unwrap_or_else(|| (0..fits.len()).map(|at| format!("fit_{at}")).collect());
    if names.len() != fits.len() {
        return Err(py_value_error(format!(
            "len(names)={} does not match len(fits)={}",
            names.len(),
            fits.len()
        )));
    }
    let models: Vec<_> = fits.iter().map(|fit| Arc::clone(&fit.model)).collect();
    detach_to_py(py, "compare_models", move || {
        let named: Vec<_> = names.into_iter().zip(models.iter().map(|model| &**model)).collect();
        compare_saved_models(&named)
    })
}
