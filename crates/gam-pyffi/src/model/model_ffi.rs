use sklearn_metadata::sklearn_fit_metadata;

use survival_prediction::{
    CompetingRisksTable, survival_model_class, survival_prediction_into_py,
};

use gam::families::inference::coefficient_layout::{coefficient_layout, draw_names};
use gam::families::inference::saved_summary::{
    prediction_model_class_label, saved_model_report_input,
};

use survival_surface_io::{survival_chunk_ranges, survival_curve_at, write_survival_csv};

/// How to predict.
struct PyPredictOptions {
    /// `Some(level)` asks for standard errors and pointwise bounds at that
    /// coverage; `None` asks for point predictions only.
    interval: Option<f64>,
    time_grid: Option<Vec<f64>>,
    /// The covariance the caller requires. `None` takes the one the fit publishes.
    covariance_mode: Option<gam_predict::InferenceCovarianceMode>,
    /// Also return bounds for a new observation, `Var(mean) + Var(Y | mean)`.
    observation_interval: bool,
}

impl PyPredictOptions {
    fn new(
        interval: Option<f64>,
        covariance_mode: Option<&str>,
        observation_interval: bool,
        time_grid: Option<Vec<f64>>,
    ) -> Result<Self, String> {
        if let Some(level) = interval
            && !(0.0 < level && level < 1.0)
        {
            return Err(format!("prediction interval must be in (0, 1); got {level}"));
        }
        Ok(Self {
            interval,
            time_grid,
            covariance_mode: parse_covariance_mode(covariance_mode)?,
            observation_interval,
        })
    }
}

/// Parse the public `covariance_mode` string into the engine enum. `None`
/// keeps the engine default (required smoothing-corrected). The vocabulary is
/// owned by `InferenceCovarianceMode::from_str` — the same parser the CLI's
/// `--covariance-mode` uses — so the accepted spellings cannot drift per
/// frontend.
fn parse_covariance_mode(
    raw: Option<&str>,
) -> Result<Option<gam_predict::InferenceCovarianceMode>, String> {
    raw.map(str::parse).transpose()
}

struct PredictionPayload {
    columns: BTreeMap<String, Vec<f64>>,
    model_class: String,
    /// The response-scale point column of this class (`PredictModelClass::point_column`).
    point_column: &'static str,
    /// The point columns of a joint expectile fit, one per level in increasing order.
    point_columns: Option<Vec<String>>,
    /// The conformal construction that made the interval (#942).
    interval_method: Option<String>,
    /// The covariance behind a model-based interval.
    covariance_source: Option<String>,
    /// The covariance a posterior-mean point integrates (#2296): conditional on curved
    /// links, whatever the band uses. `None` for a plug-in point.
    point_covariance_source: Option<String>,
    /// What a posterior-mean point is conditional on when the fit withheld its covariance
    /// (gam#2985): `PointCovarianceProvenance::explain`.
    point_covariance_note: Option<String>,
}

#[pyfunction]
fn build_info(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let info = PyDict::new(py);
    info.set_item("version", env!("CARGO_PKG_VERSION"))?;
    // The version is shared by every commit between releases, so the commit
    // and the saved-model payload version are what tell two engines apart
    // (gam#3007, gam#3157). Both identity keys are None for a build that had no
    // gam git tree to read.
    info.set_item("commit", gam_build_identity::COMMIT)?;
    info.set_item("dirty", gam_build_identity::DIRTY)?;
    info.set_item(
        "model_payload_version",
        gam::inference::model::MODEL_PAYLOAD_VERSION,
    )?;
    Ok(info.unbind())
}

/// The typed table that every entry point with named columns takes from Python.
#[pyclass(module = "gamfit._rust", name = "_EncodedTable", frozen, skip_from_py_object)]
#[derive(Clone)]
struct PyEncodedTable {
    dataset: EncodedDataset,
}

#[pymethods]
impl PyEncodedTable {
    fn __len__(&self) -> usize {
        self.dataset.values.nrows()
    }

    /// One row: a label for a factor's cell, a number for any other, `None` for a missing label.
    fn __getitem__(&self, py: Python<'_>, index: usize) -> PyResult<Vec<PyObject>> {
        let table = &self.dataset;
        if index >= table.values.nrows() {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "row {index} of a table with {} rows",
                table.values.nrows()
            )));
        }
        table
            .values
            .row(index)
            .iter()
            .zip(&table.schema.columns)
            .map(|(&value, column)| {
                if column.kind != ColumnKindTag::Categorical {
                    return value.into_py_any(py);
                }
                if value.is_nan() {
                    return Ok(py.None());
                }
                column
                    .present_cell_label(value, index)
                    .map_err(py_value_error)?
                    .into_py_any(py)
            })
            .collect()
    }

    #[getter]
    fn headers(&self) -> Vec<String> {
        self.dataset.headers.clone()
    }

    #[getter]
    fn shape(&self) -> (usize, usize) {
        self.dataset.values.dim()
    }

    fn __repr__(&self) -> String {
        let (rows, columns) = self.dataset.values.dim();
        format!("_EncodedTable(n_rows={rows}, n_columns={columns})")
    }
}

/// One table column crossing the Python boundary, in the layout its source
/// declared. The Python adapter only reads that declaration (a NumPy dtype, a
/// categorical dtype); every decision about what the values mean is made in
/// gam-data.
#[derive(FromPyObject)]
enum PyTableColumn<'py> {
    /// A numeric vector, already `float64`.
    Numeric(PyReadonlyArray1<'py, f64>),
    /// A declared categorical: codes (`-1` = missing) into the level values.
    Categorical(PyReadonlyArray1<'py, i64>, Vec<Bound<'py, PyAny>>),
    /// A sequence of Python values with no declared type.
    Untyped(Bound<'py, PyAny>),
}

fn py_display_text(value: &Bound<'_, PyAny>) -> Result<String, gam::data::DataError> {
    value
        .str()
        .and_then(|text| text.to_str().map(str::to_owned))
        .map_err(|error| gam::data::DataError::InvalidValue {
            reason: format!("could not render a value as text: {error}"),
        })
}

/// Classify one Python value for [`gam::data::encode_untyped_column`]: text,
/// `None`, anything `float()` accepts (NaN is missing), or unsupported.
fn untyped_cell<'a>(value: &'a Bound<'_, PyAny>) -> gam::data::UntypedCell<'a> {
    use gam::data::UntypedCell;
    use pyo3::types::PyString;

    if let Ok(text) = value.cast::<PyString>() {
        return match text.to_str() {
            Ok(text) => UntypedCell::Text(text),
            Err(_) => UntypedCell::Unsupported("str"),
        };
    }
    if value.is_none() {
        return UntypedCell::Missing;
    }
    match value.extract::<f64>() {
        Ok(number) if number.is_nan() => UntypedCell::Missing,
        Ok(number) => UntypedCell::Number(number),
        Err(_) => UntypedCell::Unsupported(""),
    }
}

fn encode_py_table_column(
    name: &str,
    column: &PyTableColumn<'_>,
) -> Result<(SchemaColumn, Vec<f64>), gam::data::DataError> {
    match column {
        PyTableColumn::Numeric(values) => {
            let values = values.as_array().to_vec();
            let kind = gam::data::infer_numeric_column_kind(values.iter().copied());
            Ok((
                SchemaColumn {
                    name: name.to_string(),
                    kind,
                    levels: Vec::new(),
                },
                values,
            ))
        }
        PyTableColumn::Categorical(codes, levels) => {
            let codes = codes.as_array().to_vec();
            let levels = levels
                .iter()
                .map(py_display_text)
                .collect::<Result<Vec<_>, _>>()?;
            gam::data::encode_categorical_codes(name, &codes, &levels)
        }
        PyTableColumn::Untyped(source) => {
            let objects = source
                .try_iter()
                .and_then(|values| values.collect::<PyResult<Vec<_>>>())
                .map_err(|error| gam::data::DataError::InvalidValue {
                    reason: format!("column '{name}' is not a sequence of values: {error}"),
                })?;
            // Only the first unsupported cell is reported, so only its type is named.
            let unsupported_type: String;
            let mut cells = objects.iter().map(untyped_cell).collect::<Vec<_>>();
            if let Some(row) = cells
                .iter()
                .position(|cell| matches!(cell, gam::data::UntypedCell::Unsupported(_)))
            {
                unsupported_type = objects[row]
                    .get_type()
                    .fully_qualified_name()
                    .and_then(|type_name| type_name.to_str().map(str::to_owned))
                    .map_err(|error| gam::data::DataError::InvalidValue {
                        reason: format!(
                            "could not name the type of the value at row {}, column '{name}': {error}",
                            row + 1
                        ),
                    })?;
                cells[row] = gam::data::UntypedCell::Unsupported(&unsupported_type);
            }
            gam::data::encode_untyped_column(name, &cells, |row| py_display_text(&objects[row]))
        }
    }
}

/// The table of columns in their declared layouts: `float64` vectors and categorical codes cross
/// without Python objects, and the cells of an untyped column are classified one by one here.
#[pyfunction]
fn encoded_table_from_columns(
    columns: Vec<(String, PyTableColumn<'_>)>,
) -> PyResult<PyEncodedTable> {
    columns
        .iter()
        .map(|(name, column)| encode_py_table_column(name, column))
        .collect::<Result<Vec<_>, _>>()
        .and_then(EncodedDataset::from_columns)
        .map(|dataset| PyEncodedTable { dataset })
        .map_err(data_error_to_pyerr)
}

/// Import a Polars/PyArrow provider through the Arrow C Stream
/// PyCapsule protocol. The producer owns its buffers until arrow-rs consumes
/// the stream; numeric primitives are read directly and only string columns
/// allocate level labels.
#[pyfunction]
fn encoded_table_from_arrow(
    headers: Vec<String>,
    source: &Bound<'_, PyAny>,
) -> PyResult<PyEncodedTable> {
    use arrow::ffi_stream::{ArrowArrayStreamReader, FFI_ArrowArrayStream};
    use pyo3::types::{PyCapsule, PyCapsuleMethods};

    let capsule = source
        .getattr("__arrow_c_stream__")?
        .call0()?
        .cast_into::<PyCapsule>()?;
    let stream_pointer = capsule
        .pointer_checked(Some(c"arrow_array_stream"))?
        .cast::<FFI_ArrowArrayStream>()
        .as_ptr();
    // SAFETY: the capsule name is validated above and the Arrow PyCapsule
    // protocol guarantees a writable, initialized FFI_ArrowArrayStream. The
    // move nulls the capsule's release callback, so ownership is unique.
    let stream = unsafe { FFI_ArrowArrayStream::from_raw(stream_pointer) };
    let mut reader = ArrowArrayStreamReader::try_new(stream).map_err(|error| {
        data_error_to_pyerr(gam::data::DataError::ParseError {
            reason: format!("failed to import Arrow C stream: {error}"),
        })
    })?;
    let dataset =
        gam::data::encode_arrow_record_batch_reader_with_inferred_schema(&mut reader, headers)
            .map_err(data_error_to_pyerr)?;
    Ok(PyEncodedTable { dataset })
}

impl PyEncodedTable {
    /// These rows in the model's training schema, by the projection that `gam predict`
    /// applies to a Parquet file.
    fn for_model(
        &self,
        py: Python<'_>,
        model: &FittedModel,
    ) -> PyResult<EncodedDataset> {
        py.detach_on_pool(|| project_to_model_schema(model, &self.dataset))
            .map_err(frame_error_to_pyerr)
    }

    /// These rows as training data: with the response or the event, and the prior weights.
    fn training_rows(&self, py: Python<'_>, model: &FittedModel) -> PyResult<EncodedDataset> {
        py.detach_on_pool(|| project_observed_to_model_schema(model, &self.dataset))
            .map_err(frame_error_to_pyerr)
    }

    /// The first row as the model codes it, by column. It may lack columns of the model.
    fn first_row(&self, model: &FittedModel) -> Result<BTreeMap<String, f64>, ModelFrameError> {
        let table = &self.dataset;
        let mut columns = model.prediction_required_columns().map_err(ModelFrameError::Other)?;
        columns.retain(|name| table.headers.contains(name));
        let values = table.values.slice(s![..table.values.nrows().min(1), ..]).to_owned();
        let first = EncodedDataset::new(table.schema.columns.clone(), values);
        let row = project_columns_to_model_schema(model, &first, &columns)?;
        // A table without rows leaves the vector empty, and so the map.
        Ok(row.headers.into_iter().zip(row.values.iter().copied()).collect())
    }
}

/// Why the model cannot predict from the rows: `(kind, message, column)` each.
#[pyfunction]
fn table_issues(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    rows: PyRef<'_, PyEncodedTable>,
) -> PyResult<Vec<(String, String, String)>> {
    let model = Arc::clone(&model.model);
    let dataset = &rows.dataset;
    let issues = detach_typed_py_result(
        py,
        "table_issues",
        move || gam_predict::model_frame::frame_issues(&model, dataset),
        frame_error_to_pyerr,
    )?;
    Ok(issues
        .into_iter()
        .map(|issue| (issue.kind.to_string(), issue.message, issue.column))
        .collect())
}

fn default_survival_time_grid_from_model(
    model: &FittedModel,
    dataset: &EncodedDataset,
) -> Result<Option<Vec<f64>>, String> {
    if !matches!(model.predict_model_class(), PredictModelClass::Survival) {
        return Ok(None);
    }
    let training_hi =
        gam::families::survival::predict::survival_training_time_upper_bound(model.payload());
    gam::families::survival::predict::default_survival_time_grid(
        model.payload().formula.as_str(),
        dataset,
        training_hi,
    )
}

/// Whether `family` names the multinomial-logit family, by the one engine
/// predicate `fit_table` and the CLI route on. Python front ends that must
/// choose before fitting (the sklearn classifier's binary/multi-class split)
/// ask here instead of keeping their own spelling list.
#[pyfunction]
fn is_multinomial_family_name(family: &str) -> bool {
    gam::families::fit_orchestration::is_multinomial_family_name(family)
}

/// See `gamfit.validate_formula`.
#[pyfunction]
fn validate_formula(
    py: Python<'_>,
    rows: PyRef<'_, PyEncodedTable>,
    formula: &str,
    config_json: &str,
) -> PyResult<String> {
    let config = parse_fit_config(Some(config_json))
        .map_err(|reason| workflow_error_to_pyerr(reason.into()))?;
    let dataset = &rows.dataset;
    let validation = detach_typed_py_result(
        py,
        "validate_formula",
        move || gam::inference::formula_validation::validate_formula(formula, dataset, &config),
        workflow_error_to_pyerr,
    )?;
    serde_json::to_string(&validation).map_err(|error| py_value_error(error.to_string()))
}

#[pyfunction(signature = (model, rows, interval, covariance_mode=None, observation_interval=false, time_grid=None))]
fn predict_table(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    rows: PyRef<'_, PyEncodedTable>,
    interval: Option<f64>,
    covariance_mode: Option<&str>,
    observation_interval: bool,
    time_grid: Option<Vec<f64>>,
) -> PyResult<PyObject> {
    let options =
        PyPredictOptions::new(interval, covariance_mode, observation_interval, time_grid)
            .map_err(py_value_error)?;
    let dataset = &rows.dataset;
    let model = Arc::clone(&model.model);
    detach_typed_py_result(
        py,
        "predict_table",
        move || predict_encoded_table_impl(&model, dataset, options),
        frame_error_to_pyerr,
    )?
    .into_py(py)
}

#[pyfunction]
fn fit_table_columns(
    formula: &str,
    config_json: &str,
    headers: Vec<String>,
) -> PyResult<Vec<String>> {
    use gam::families::fit_orchestration::{WorkflowError, fit_table_columns};
    parse_fit_config(Some(config_json))
        .map_err(|reason| WorkflowError::InvalidConfig { reason })
        .and_then(|config| fit_table_columns(formula, &config, headers))
        .map_err(workflow_error_to_pyerr)
}

/// See [`gam_predict::model_frame::positional_headers`].
#[pyfunction]
fn positional_prediction_headers(
    model: PyRef<'_, PyFittedModel>,
    width: usize,
) -> PyResult<Vec<String>> {
    gam_predict::model_frame::positional_headers(&model.model, width)
        .map_err(frame_error_to_pyerr)
}

/// Evaluate the labelled-data CTM score `Phi^-1(F_hat(y_i | x_i))`.
/// Ordinary `predict_table` remains response-scale `E[Y|x]`; keeping these as
/// distinct typed entries prevents a conditional mean from being consumed as
/// a generated marginal-slope regressor.
#[pyfunction]
fn transformation_score_table<'py>(
    py: Python<'py>,
    model: PyRef<'_, PyFittedModel>,
    rows: PyRef<'_, PyEncodedTable>,
) -> PyResult<Py<PyArray1<f64>>> {
    let model = Arc::clone(&model.model);
    let dataset = &rows.dataset;
    let scores = detach_typed_py_result(
        py,
        "transformation_score_table",
        move || gam_predict::model_frame::transformation_scores(&model, dataset),
        frame_error_to_pyerr,
    )?;
    Ok(scores.into_pyarray(py).unbind())
}

/// The declared conditional latent law's standardized residual
/// `ζ = (z − m(a))/√v(a)` of a saved marginal-slope model on new rows, through
/// the map its fit applied (gam#3016). `None` when the fit consumed no
/// conditional law. The frame needs the score and the conditioning covariates,
/// not a survival model's time columns.
#[pyfunction]
fn latent_conditional_residual_table<'py>(
    py: Python<'py>,
    model: PyRef<'_, PyFittedModel>,
    rows: PyRef<'_, PyEncodedTable>,
) -> PyResult<Option<Py<PyArray1<f64>>>> {
    let model = Arc::clone(&model.model);
    let source = &rows.dataset;
    let residual = detach_typed_py_result(
        py,
        "latent_conditional_residual_table",
        move || {
            let columns = model
                .latent_conditional_residual_columns()
                .map_err(ModelFrameError::Other)?;
            let dataset = project_columns_to_model_schema(
                &model, source, &columns,
            )?;
            model
                .latent_conditional_residual(dataset.values.view(), &dataset.column_map())
                .map_err(|error| ModelFrameError::Other(error.to_string()))
        },
        frame_error_to_pyerr,
    )?;
    Ok(residual.map(|values| values.into_pyarray(py).unbind()))
}

/// Per-row residuals of type `kind` (`response`, `working`, `deviance`,
/// `pearson`) of a saved standard model on labeled rows; the rows must carry
/// the response (and the weight/offset columns the model was fit with).
#[pyfunction]
fn residuals_table<'py>(
    py: Python<'py>,
    model: PyRef<'_, PyFittedModel>,
    rows: PyRef<'_, PyEncodedTable>,
    kind: String,
) -> PyResult<Py<PyArray1<f64>>> {
    let kind = kind
        .parse::<gam::solver::pirls::ResidualKind>()
        .map_err(py_value_error)?;
    let model = Arc::clone(&model.model);
    let dataset = rows.training_rows(py, &model)?;
    let residuals = detach_py_result(py, "residuals_table", move || {
        gam::families::inference::saved_residuals::saved_model_residuals(&model, &dataset, kind)
    })?;
    Ok(residuals.into_pyarray(py).unbind())
}

/// Distribution-free conformal prediction intervals (issue #310 family path).
///
/// Runs the standard model-based predictor on `rows`, then replaces
/// the response-scale `mean_lower` / `mean_upper` with the split-conformal
/// interval `μ̂(x) ± q̂·s(x)` calibrated at `conformal_level` from the held-out
/// `calibration_rows` fold — which must contain the
/// response column. The returned interval carries finite-sample marginal
/// coverage `≥ conformal_level` regardless of model misspecification.
#[pyfunction(signature = (model, rows, calibration_rows, conformal_level, covariance_mode=None, observation_interval=false))]
fn predict_table_conformal(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    rows: PyRef<'_, PyEncodedTable>,
    calibration_rows: PyRef<'_, PyEncodedTable>,
    conformal_level: f64,
    covariance_mode: Option<&str>,
    observation_interval: bool,
) -> PyResult<PyObject> {
    let covariance_mode = parse_covariance_mode(covariance_mode).map_err(py_value_error)?;
    let model = Arc::clone(&model.model);
    let dataset = rows.for_model(py, &model)?;
    let calibration = calibration_rows.training_rows(py, &model)?;
    let payload = detach_py_result(py, "predict_table_conformal", move || {
        predict_encoded_table_conformal_impl(
            &model,
            dataset,
            calibration,
            conformal_level,
            covariance_mode,
            observation_interval,
        )
    })?;
    prediction_payload_into_py(py, payload)
}

/// Aalen-Johansen cumulative incidence, `(endpoint, row, time)`, and overall survival.
#[pyfunction]
fn competing_risks_cif<'py>(
    py: Python<'py>,
    times: PyReadonlyArray1<'py, f64>,
    cumulative_hazards: Vec<PyReadonlyArray2<'py, f64>>,
    endpoint_names: Vec<String>,
) -> PyResult<(Py<PyArray3<f64>>, Py<PyArray2<f64>>)> {
    let Some(first) = cumulative_hazards.first() else {
        return Err(py_value_error(
            "competing_risks_cif requires at least one endpoint prediction".to_string(),
        ));
    };
    if endpoint_names.len() != cumulative_hazards.len() {
        return Err(py_value_error(
            "endpoint_names must match the number of endpoint predictions".to_string(),
        ));
    }
    if endpoint_names.iter().collect::<BTreeSet<_>>().len() != endpoint_names.len() {
        return Err(py_value_error("endpoint_names must be unique".to_string()));
    }
    let shape = first.as_array().dim();
    if cumulative_hazards.iter().any(|hazard| hazard.as_array().dim() != shape) {
        return Err(py_value_error(
            "all endpoint predictions must return the same (n_rows, n_times) shape".to_string(),
        ));
    }
    let times = times.as_array().to_owned();
    let cumulative_hazards = cumulative_hazards
        .iter()
        .map(|hazard| hazard.as_array().to_owned())
        .collect::<Vec<_>>();
    let result = detach_typed_py_result(
        py,
        "competing_risks_cif",
        move || {
            gam::families::survival::assemble_competing_risks_cif_from_endpoints(
                times.view(),
                &cumulative_hazards,
            )
        },
        |error| category_error(error.failure_category().error_category(), error.to_string()),
    )?;
    let endpoints = result.cif.iter().map(|cif| cif.view()).collect::<Vec<_>>();
    let cif = ndarray::stack(Axis(0), &endpoints)
        .map_err(|error| DataError::new_err(error.to_string()))?;
    Ok((
        cif.into_pyarray(py).unbind(),
        result.overall_survival.into_pyarray(py).unbind(),
    ))
}

#[pyfunction]
fn sample_table(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    rows: PyRef<'_, PyEncodedTable>,
    samples: Option<usize>,
    seed: Option<u64>,
) -> PyResult<Py<PyDict>> {
    let model = Arc::clone(&model.model);
    let dataset = rows.training_rows(py, &model)?;
    let model_class = prediction_model_class_label(&model);
    let (draws, config, names) = detach_py_result(py, "sample_table", move || {
        let config = resolve_nuts_config(&model, samples, seed);
        let draws = gam::inference::sample::sample_saved_model(
            &model,
            dataset.values.view(),
            &dataset.column_map(),
            model.training_headers.as_ref(),
            &config,
        )?;
        let names = draw_names(&model, draws.samples.ncols())?;
        Ok((draws, config, names))
    })?;
    let settings = PyDict::new(py);
    settings.set_item("n_samples", config.n_samples)?;
    settings.set_item("n_warmup", draws.warmup_transitions)?;
    settings.set_item("n_chains", gam::sample::NUTS_CHAINS)?;
    settings.set_item("seed", config.seed)?;
    let out = PyDict::new(py);
    out.set_item("samples", draws.samples.into_pyarray(py))?;
    out.set_item("coefficient_names", names)?;
    out.set_item("posterior_mean", draws.posterior_mean.into_pyarray(py))?;
    out.set_item("posterior_std", draws.posterior_std.into_pyarray(py))?;
    out.set_item("rhat", draws.rhat)?;
    out.set_item("ess", draws.ess)?;
    out.set_item("converged", draws.converged)?;
    out.set_item("config", settings)?;
    out.set_item("model_class", model_class)?;
    out.set_item("method", draws.sampler.label())?;
    out.set_item("acceptance_rate", draws.sampler.acceptance_rate())?;
    out.set_item("exact", draws.sampler.targets_exact_posterior())?;
    out.set_item("covariance_source", draws.covariance.as_str())?;
    Ok(out.unbind())
}

/// The fitted predictor at the rows as `offset + matrix * coefficients`, with its gradient in the
/// coefficients and their covariances.
#[pyfunction]
fn affine_design_table(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    rows: PyRef<'_, PyEncodedTable>,
) -> PyResult<Py<PyDict>> {
    let model = Arc::clone(&model.model);
    let dataset = rows.for_model(py, &model)?;
    let (affine, matrix, gradient) = detach_py_result(py, "affine_design_table", move || {
        let affine = gam_predict::model_frame::affine_design_for_model_frame(&model, &dataset)?;
        let matrix = affine.matrix.try_to_dense_by_chunks("affine design")?;
        let gradient = match &affine.eta_gradient {
            gam_predict::AffineEtaGradient::Design => None,
            gam_predict::AffineEtaGradient::Distinct(gradient) => {
                Some(gradient.try_to_dense_by_chunks("affine design gradient")?)
            }
        };
        Ok((affine, matrix, gradient))
    })?;
    let out = PyDict::new(py);
    let matrix = matrix.into_pyarray(py);
    match gradient {
        Some(gradient) => out.set_item("eta_gradient", gradient.into_pyarray(py))?,
        // A predictor linear in its coefficients has the design as its gradient: one array
        // under both names.
        None => out.set_item("eta_gradient", &matrix)?,
    }
    out.set_item("matrix", matrix)?;
    out.set_item("offset", affine.offset.into_pyarray(py))?;
    out.set_item("coefficients", affine.coefficients.into_pyarray(py))?;
    out.set_item("coefficient_frame", affine.coefficient_frame.name())?;
    out.set_item("coefficient_start", affine.coefficient_range.start)?;
    out.set_item("coefficient_stop", affine.coefficient_range.end)?;
    for (name, covariance) in [
        ("covariance_conditional", affine.covariances.conditional),
        ("covariance_smoothing_corrected", affine.covariances.smoothing_corrected),
        ("covariance_frequentist", affine.covariances.frequentist),
    ] {
        out.set_item(name, covariance.map(|matrix| matrix.into_pyarray(py)))?;
    }
    Ok(out.unbind())
}

const PREFERRED_PREDICTION_COLUMNS: &[&str] = &[
    // Estimand-explicit schema (#2785): the plug-in pair, the posterior
    // estimand, then its uncertainty columns, in the order the docs list them.
    "linear_predictor_plugin",
    "mean_plugin",
    "posterior_mean",
    "linear_predictor_standard_error",
    "posterior_mean_standard_error",
    "posterior_mean_lower",
    "posterior_mean_upper",
    // Class-specific schema retained by the transformation-normal and
    // Bernoulli marginal-slope classes.
    "linear_predictor",
    "mean",
    "std_error",
    "mean_lower",
    "mean_upper",
    // The marginal-slope posterior mean's derivative in its score column, on
    // the probability and the probit scale.
    "mean_score_derivative",
    "probit_score_derivative",
    // Response-scale observation (prediction) interval, emitted only when
    // `observation_interval=True` and the family supports it; ordered after
    // the credible mean interval so the standard schema stays stable when off.
    "observation_lower",
    "observation_upper",
    // Issue #365: location-scale / GAMLSS families emit the fitted per-row
    // distribution scale (e.g. Gaussian σ) so the learned `noise_formula`
    // function is retrievable from Python; ordered after the mean columns.
    "noise_scale",
];

/// Select a topology by fitting every candidate on a table and ranking their evidence
/// (`gam_predict::topology_selection`).
///
/// `candidates_json` is a list of pairs of a name and a `TopologyCandidate`, or `null` for
/// the named topologies that take the term's columns.
///
/// Returns `{"ranked", "failures", "warnings"}`: each ranked candidate with its scores and
/// its saved `model`, best first, and each failed one with the typed exception of its fit.
#[pyfunction]
fn select_topology_table(
    py: Python<'_>,
    rows: PyRef<'_, PyEncodedTable>,
    formula: String,
    candidates_json: &str,
    score_kind: &str,
    score_scale: &str,
    config_json: String,
) -> PyResult<Py<PyDict>> {
    use gam_predict::topology_selection::{TopologySelectionRequest, select_topology};
    let dataset = &rows.dataset;
    let candidates = serde_json::from_str(candidates_json)
        .map_err(|err| py_value_error(format!("invalid topology candidate: {err}")))?;
    let score_kind =
        gam::solver::TopologySelectionScoreKind::from_name(score_kind).map_err(py_value_error)?;
    let score_scale =
        gam::solver::TopologySelectionScoreScale::from_name(score_scale).map_err(py_value_error)?;
    let (result, models, errors) = detach_py_result(py, "select_topology_table", move || {
        let selection = select_topology(
            dataset,
            TopologySelectionRequest {
                formula: &formula,
                candidates,
                score_kind,
                score_scale,
                config_json: Some(&config_json),
            },
        )?;
        let models = selection
            .fits
            .into_iter()
            .map(|(name, model)| model.to_saved_bytes().map(|bytes| (name, bytes)))
            .collect::<Result<BTreeMap<_, _>, _>>()
            .map_err(|err| err.to_string())?;
        Ok((selection.result, models, selection.fit_errors))
    })?;
    let mut errors: BTreeMap<_, _> = errors.into_iter().collect();
    let ranked = PyList::empty(py);
    for row in result.ranked {
        let entry = PyDict::new(py);
        let model = models
            .get(&row.name)
            .map(|saved| PyFittedModel::open(PyBytes::new(py, saved)))
            .transpose()?;
        entry.set_item("model", model)?;
        entry.set_item("name", row.name)?;
        entry.set_item("score", row.score)?;
        entry.set_item("raw_reml", row.raw_reml)?;
        entry.set_item("effective_dim", row.effective_dim)?;
        entry.set_item("basis_size", row.basis_size)?;
        entry.set_item("n_obs", row.n_obs)?;
        ranked.append(entry)?;
    }
    let failures = PyList::empty(py);
    for failure in result.failed {
        let entry = PyDict::new(py);
        let error = errors
            .remove(&failure.name)
            .map(|error| workflow_error_to_pyerr(error).into_value(py));
        entry.set_item("error", error)?;
        entry.set_item("name", failure.name)?;
        entry.set_item("stage", failure.stage.as_str())?;
        entry.set_item("message", failure.message)?;
        entry.set_item("evidence_at_failure", failure.evidence_at_failure)?;
        failures.append(entry)?;
    }
    let out = PyDict::new(py);
    out.set_item("ranked", ranked)?;
    out.set_item("failures", failures)?;
    out.set_item("warnings", result.warnings)?;
    Ok(out.unbind())
}

/// The stacking weight of each candidate and the mixture's held-out mean log score, from
/// each candidate's predictive mean and `interval_level` observation band at the rows of `y`.
#[pyfunction]
fn stack_topologies_gaussian(
    py: Python<'_>,
    y: Vec<f64>,
    means: Vec<Vec<f64>>,
    lowers: Vec<Vec<f64>>,
    uppers: Vec<Vec<f64>>,
    interval_level: f64,
) -> PyResult<(Vec<f64>, f64)> {
    let solved = detach_py_result(py, "stack_topologies_gaussian", move || {
        gam::solver::topology_stack_gaussian::stack_topologies_gaussian(
            &y,
            &means,
            &lowers,
            &uppers,
            interval_level,
        )
    })?;
    Ok((solved.weights.to_vec(), solved.mean_log_score()))
}

/// Stacked response-scale predictive mean `Σ_k w_k μ_k(x)` over the candidates a
/// `TopologyStack` predicts with; `means` is indexed `[candidate][row]`.
#[pyfunction]
fn stacked_predictive_mean(weights: Vec<f64>, means: Vec<Vec<f64>>) -> PyResult<Vec<f64>> {
    gam::solver::topology_stack_gaussian::stacked_predictive_mean(&weights, &means)
        .map_err(py_value_error)
}

#[cfg(test)]
mod prediction_payload_tests {
    use super::parse_covariance_mode;
    use gam_predict::{InferenceCovarianceMode, PredictUncertaintyOptions};

    #[test]
    fn public_covariance_modes_are_exact_and_default_to_required_smoothing() {
        assert_eq!(
            PredictUncertaintyOptions::default().covariance_mode,
            InferenceCovarianceMode::SmoothingCorrected
        );
        assert_eq!(parse_covariance_mode(None).expect("default mode"), None);
        assert_eq!(
            parse_covariance_mode(Some("conditional")).expect("conditional mode"),
            Some(InferenceCovarianceMode::Conditional)
        );
        assert_eq!(
            parse_covariance_mode(Some("smoothing")).expect("smoothing mode"),
            Some(InferenceCovarianceMode::SmoothingCorrected)
        );
        assert!(
            parse_covariance_mode(Some("required")).is_err(),
            "the removed compatibility spelling must not remain as a dead mode"
        );
    }
}
