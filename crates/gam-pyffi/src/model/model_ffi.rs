use manifold_pyclasses::{
    CircleManifold, EuclideanManifold, GrassmannManifold, ProductManifold, SpdManifold,
    SphereManifold, StiefelManifold, TorusManifold,
};

use sklearn_metadata::sklearn_fit_metadata;

use survival_prediction::{
    CompetingRisksTable, survival_model_class, survival_prediction_into_py,
};

use gam::families::inference::saved_summary::{
    compare_saved_models, prediction_model_class_label, saved_model_report_input,
    saved_model_summary, saved_models_evidence_ratio, scan_introspection, scan_smooth_label,
};
use gam::families::inference::summary_text::render_summary_text;

use summary_render::{summary_html_escape, summary_render_coefficients_html, summary_render_value};

use survival_surface_io::{survival_chunk_ranges, survival_curve_at, write_survival_csv};

/// How to predict, checked once for the table and the array entry.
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

/// Validated, typed fitted model retained by the Python `Model` shell.
///
/// Persistence remains byte-based, but every accessor shares this immutable
/// value instead of reparsing and revalidating the JSON archive per call. `Arc`
/// makes detaching work from the GIL a constant-time ownership transfer without
/// cloning the fitted payload. The summary is derived from the typed model on
/// first use and retained, so summary-backed accessors never rebuild it.
///
/// The saved-model bytes it was compiled from are kept beside it (O(p²), no
/// per-row data), so the handle is a value: two handles are equal when they
/// were compiled from the same saved model, and it pickles and copies as those
/// bytes, recompiled on load.
#[pyclass(module = "gamfit._rust", name = "_FittedModel", frozen)]
struct PyFittedModel {
    model: Arc<FittedModel>,
    source: Arc<[u8]>,
    summary: std::sync::OnceLock<serde_json::Value>,
}

impl PyFittedModel {
    fn compile(py: Python<'_>, model_bytes: Vec<u8>) -> PyResult<Self> {
        let (model, source) = detach_typed_py_result(
            py,
            "compile_model",
            move || load_model_impl(&model_bytes).map(|model| (model, model_bytes)),
            saved_model_error_to_pyerr,
        )?;
        Ok(Self {
            model: Arc::new(model),
            source: source.into(),
            summary: std::sync::OnceLock::new(),
        })
    }

    fn summary_value(&self) -> PyResult<&serde_json::Value> {
        if let Some(summary) = self.summary.get() {
            return Ok(summary);
        }
        let summary = summary_payload_value(&self.model)?;
        Ok(self.summary.get_or_init(|| summary))
    }
}

#[pymethods]
impl PyFittedModel {
    #[new]
    fn py_new(py: Python<'_>, model_bytes: Vec<u8>) -> PyResult<Self> {
        Self::compile(py, model_bytes)
    }

    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> (Bound<'py, pyo3::types::PyType>, (Bound<'py, PyBytes>,)) {
        let source = PyBytes::new(slf.py(), &slf.get().source);
        (slf.get_type(), (source,))
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .cast::<Self>()
            .is_ok_and(|other| *other.get().source == *self.source)
    }

    fn __hash__(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.source.hash(&mut hasher);
        hasher.finish()
    }

    #[getter]
    fn formula(&self) -> &str {
        &self.model.payload().formula
    }

    #[getter]
    fn family(&self) -> &str {
        &self.model.payload().family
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

    /// Human-readable inference advisories recorded while the model was fit —
    /// the mgcv-style "k reduced to the data support" / basis-degradation notes
    /// from the cr/cs/sz cap (#1541, #1542), and any other materialization
    /// advisory. The CLI prints these; gamfit surfaces the SAME notes as
    /// `GamInferenceWarning`s and via `model.notes` (#1543).
    #[getter]
    fn inference_notes(&self) -> Vec<String> {
        self.model.payload().inference_notes.clone()
    }

    /// Informational notes recorded while the model was fit: defaults the
    /// engine chose (the auto knot count of a default B-spline, per-margin
    /// tensor sizes). gamfit exposes them via `model.notes` and the summary
    /// but does not warn. Empty for payloads that predate the field.
    #[getter]
    fn informational_notes(&self) -> Vec<String> {
        self.model.payload().informational_notes.clone()
    }

    /// The canonical fine-grained prediction class label — e.g. `"bernoulli
    /// marginal-slope"`, `"survival marginal-slope"`, `"competing risks
    /// survival"`, `"latent survival"`, `"gaussian location-scale"`,
    /// `"transformation-normal"`, or `"standard"`.
    ///
    /// The persisted `model_kind` field is the *coarse* [`ModelKind`] enum,
    /// which collapses distinct model classes onto a single tag, so gamfit's
    /// introspection sets (`is_marginal_slope`, `is_survival`, …) read this
    /// label, derived from the fitted family state — the same authority the
    /// predict payloads and CLI use.
    #[getter]
    fn predict_class_name(&self) -> String {
        prediction_model_class_label(&self.model)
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

#[derive(Serialize)]
struct SchemaIssue {
    kind: String,
    message: String,
    column: Option<String>,
}

#[derive(Serialize)]
struct SchemaCheckPayload {
    ok: bool,
    issues: Vec<SchemaIssue>,
}

struct PredictionPayload {
    columns: BTreeMap<String, Vec<f64>>,
    model_class: String,
    /// The response-scale point column of this class (`PredictModelClass::point_column`).
    point_column: &'static str,
    /// The point columns of a joint expectile fit, one per level in increasing order.
    point_columns: Option<Vec<String>>,
    /// Inverse-link family kind tag (`identity`, `logit`, `probit`, `log`, ...).
    family: String,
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

/// Typed wire payload for NUTS posterior draws.
///
/// Bulk numeric fields stay as ndarrays until the PyO3 edge, where they become
/// NumPy arrays. Only names and scalar diagnostics become ordinary Python
/// objects; no draw-sized JSON or Python list is materialized.
struct SamplePayload {
    samples: Array2<f64>,
    coefficient_names: Vec<String>,
    posterior_mean: Array1<f64>,
    posterior_std: Array1<f64>,
    rhat: f64,
    ess: f64,
    converged: bool,
    config: SampleConfigPayload,
    /// Short identifier for the saved model's predictive class (e.g.
    /// "standard", "gaussian location-scale"). Lets the Python wrapper
    /// pick the right posterior-predict path without re-parsing the
    /// model.
    model_class: String,
    /// Inverse-link kind tag used by the Python wrapper to apply the
    /// correct response-scale transform (`identity`, `logit`, `probit`,
    /// `cloglog`, `log`, ...).
    family_kind: String,
    /// The sampler that produced the draws, stamped by that sampler itself
    /// (`PosteriorSampler::label`): `"nuts"`, `"polya-gamma"`,
    /// `"polya-gamma-jeffreys"`, `"laplace"`, `"truncated-laplace"`, or
    /// `"conjugate-gaussian"`. Callers use it to badge the posterior or to warn
    /// when a class has fallen back to the approximate path.
    method: String,
    /// Metropolis acceptance rate of the draws (`PosteriorSampler::acceptance_rate`),
    /// present only for a sampler with an accept/reject step.
    acceptance_rate: Option<f64>,
    /// Whether `method` targets the model's exact posterior (the MCMC routes and
    /// the closed-form conjugate Gaussian route) rather than a Gaussian
    /// approximation of it (every Laplace form).
    exact: bool,
    /// Which coefficient covariance the draws describe, in the same
    /// vocabulary `predict()` reports (`"conditional"` or
    /// `"smoothing-corrected"`).
    covariance_source: String,
}

#[derive(Serialize)]
struct SampleConfigPayload {
    n_samples: usize,
    n_warmup: usize,
    n_chains: usize,
    seed: u64,
}

#[derive(Serialize)]
struct ValidationPayload {
    formula: String,
    family_name: String,
    model_class: String,
    response_column: Option<String>,
    columns: Vec<String>,
    n_rows: usize,
    n_columns: usize,
}

#[pyfunction]
fn build_info(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let info = PyDict::new(py);
    info.set_item("crate", "gam-pyffi")?;
    info.set_item("engine_crate", "gam")?;
    info.set_item("python_module", "gam._rust")?;
    info.set_item("abi3", "cp310+")?;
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
    info.set_item(
        "supported_model_classes",
        vec![
            "standard",
            "transformation-normal",
            "survival",
            "competing-risks-survival",
            "bernoulli-marginal-slope",
            "survival-marginal-slope",
            "survival-location-scale",
            "latent-survival",
            "latent-binary",
            "gaussian-location-scale",
            "binomial-location-scale",
        ],
    )?;
    Ok(info.unbind())
}

/// Rust-owned typed table used by every named-table Python entry point.
///
/// The old boundary accepted `Vec<Vec<String>>`, forcing numeric cells through
/// Python objects and then reparsing their string representations. This class
/// owns the canonical `EncodedDataset`. Its sequence protocol renders only a
/// requested row for the few metadata helpers that still consume text.
#[pyclass(module = "gamfit._rust", name = "_EncodedTable", frozen, skip_from_py_object)]
#[derive(Clone)]
struct PyEncodedTable {
    dataset: EncodedDataset,
}

impl PyEncodedTable {
    fn require_headers(&self, headers: &[String]) -> Result<(), String> {
        if self.dataset.headers == headers {
            Ok(())
        } else {
            Err(format!(
                "encoded table headers {:?} do not match call headers {:?}",
                self.dataset.headers, headers
            ))
        }
    }

    fn rendered_row(&self, row: usize) -> Result<Vec<String>, String> {
        if row >= self.dataset.values.nrows() {
            return Err(format!(
                "encoded table row {row} is outside 0..{}",
                self.dataset.values.nrows()
            ));
        }
        self.dataset
            .schema
            .columns
            .iter()
            .enumerate()
            .map(|(column, schema)| {
                let value = self.dataset.values[[row, column]];
                match schema.kind {
                    // Legacy table entry points still infer from strings. Mark
                    // this one lazily-rendered row so numeric-looking labels
                    // retain their categorical source intent.
                    ColumnKindTag::Categorical => schema.present_cell_label(value, row).map(
                        |label| format!("{}{label}", gam::data::CATEGORICAL_CELL_SENTINEL),
                    ),
                    // A missing binary cell is refused, not rendered as "1".
                    ColumnKindTag::Binary => schema.present_cell_label(value, row),
                    ColumnKindTag::Continuous => Ok(format!("{value:?}")),
                }
            })
            .collect()
    }
}

#[pymethods]
impl PyEncodedTable {
    fn __len__(&self) -> usize {
        self.dataset.values.nrows()
    }

    fn __getitem__(&self, index: isize) -> PyResult<Vec<String>> {
        let n = self.dataset.values.nrows() as isize;
        let normalized = if index < 0 { index + n } else { index };
        if normalized < 0 || normalized >= n {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "encoded table row index {index} out of range for {n} rows"
            )));
        }
        self.rendered_row(normalized as usize)
            .map_err(py_value_error)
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

/// Construct an encoded table from columns in their declared layouts: `float64`
/// vectors and categorical codes cross through rust-numpy without Python
/// objects, and untyped columns are classified cell by cell here and encoded by
/// gam-data's single untyped-column rule.
#[pyfunction]
fn encoded_table_from_columns(
    headers: Vec<String>,
    columns: Vec<PyTableColumn<'_>>,
) -> PyResult<PyEncodedTable> {
    ensure_unique_headers(&headers).map_err(py_value_error)?;
    if columns.len() != headers.len() {
        return Err(py_value_error(format!(
            "received {} columns for {} headers",
            columns.len(),
            headers.len()
        )));
    }
    let encoded = headers
        .iter()
        .zip(&columns)
        .map(|(name, column)| encode_py_table_column(name, column))
        .collect::<Result<Vec<_>, _>>()
        .map_err(data_error_to_pyerr)?;
    let n_rows = encoded.first().map_or(0, |(_, values)| values.len());
    if n_rows == 0 {
        return Err(data_error_to_pyerr(gam::data::DataError::EmptyInput {
            reason: "table data cannot be empty".to_string(),
        }));
    }
    let mut values = Array2::<f64>::zeros((n_rows, headers.len()));
    let mut schema_columns = Vec::with_capacity(headers.len());
    let mut column_kinds = Vec::with_capacity(headers.len());
    for (column, (schema, encoded_values)) in encoded.into_iter().enumerate() {
        if encoded_values.len() != n_rows {
            return Err(data_error_to_pyerr(gam::data::DataError::SchemaMismatch {
                reason: format!(
                    "column '{}' has {} rows but expected {n_rows}",
                    schema.name,
                    encoded_values.len()
                ),
            }));
        }
        values
            .column_mut(column)
            .assign(&ndarray::ArrayView1::from(&encoded_values));
        column_kinds.push(schema.kind);
        schema_columns.push(schema);
    }
    Ok(PyEncodedTable {
        dataset: EncodedDataset {
            headers,
            values,
            schema: DataSchema {
                columns: schema_columns,
            },
            column_kinds,
        },
    })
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

/// `source` projected onto the model's input contract and re-encoded against the
/// saved training schema ([`gam_predict::model_frame::project_to_model_schema`],
/// the projection `gam predict` applies to a Parquet file). A refused cell is
/// [`PredictError::Input`] and a missing column or a column of the wrong kind is
/// [`PredictError::SchemaMismatch`], so each reaches Python as its own class.
fn dataset_with_model_schema_from_encoded(
    model: &FittedModel,
    source: &EncodedDataset,
) -> Result<EncodedDataset, PredictError> {
    Ok(gam_predict::model_frame::project_to_model_schema(model, source)?)
}

fn schema_check_encoded(
    model: &FittedModel,
    source: &EncodedDataset,
) -> Result<SchemaCheckPayload, String> {
    let expected = model.prediction_required_columns()?;
    let present = source.headers.iter().cloned().collect::<BTreeSet<_>>();
    let mut issues = expected
        .difference(&present)
        .map(|missing| SchemaIssue {
            kind: "missing_column".to_string(),
            message: format!("missing required column '{missing}'"),
            column: Some(missing.clone()),
        })
        .collect::<Vec<_>>();
    let consumable = prediction_consumable_columns(model)?;
    for (column_index, column) in source.headers.iter().enumerate() {
        if !consumable.contains(column.as_str()) {
            continue;
        }
        if let Some(row) = source
            .values
            .column(column_index)
            .iter()
            .position(|value| !value.is_finite())
        {
            issues.push(SchemaIssue {
                kind: "non_finite".to_string(),
                message: format!(
                    "non-finite value at row {}, column '{column}'",
                    row + 1
                ),
                column: Some(column.clone()),
            });
        }
    }
    if issues.is_empty()
        && let Err(error) = dataset_with_model_schema_from_encoded(model, source)
    {
        let column = match &error {
            PredictError::Input(gam::data::DataError::InvalidCell { column, .. }) => {
                Some(column.clone())
            }
            PredictError::Input(_) | PredictError::SchemaMismatch(_) | PredictError::Other(_) => {
                None
            }
        };
        issues.push(SchemaIssue {
            kind: "schema_error".to_string(),
            message: String::from(error),
            column,
        });
    }
    Ok(SchemaCheckPayload {
        ok: issues.is_empty(),
        issues,
    })
}

#[pyfunction]
fn extract_row_ids(
    headers: Vec<String>,
    rows: PyRef<'_, PyEncodedTable>,
    id_column: Option<String>,
) -> PyResult<Option<Vec<String>>> {
    let Some(id_column) = id_column else {
        return Ok(None);
    };
    let index = headers
        .iter()
        .position(|header| header == &id_column)
        .ok_or_else(|| {
            py_value_error(format!(
                "id_column '{id_column}' is missing from prediction data"
            ))
        })?;
    rows.require_headers(&headers).map_err(py_value_error)?;
    let schema =
        rows.dataset.schema.columns.get(index).ok_or_else(|| {
            py_value_error(format!("id_column '{id_column}' has no encoded schema"))
        })?;
    // Every prediction row needs its own id: a missing id cell is refused, not
    // relabelled as the first level (`NaN as usize == 0`) or as binary "1".
    let row_ids = (0..rows.dataset.values.nrows())
        .map(|row| {
            schema
                .present_cell_label(rows.dataset.values[[row, index]], row)
                .map_err(|err| py_value_error(format!("id_column '{id_column}': {err}")))
        })
        .collect::<PyResult<Vec<String>>>()?;
    Ok(Some(row_ids))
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

#[pyfunction(signature = (
    headers,
    rows,
    formula,
    config_json = None,
    fisher_rao_w = None,
    warm_start_model = None
))]
fn fit_table(
    py: Python<'_>,
    headers: Vec<String>,
    rows: PyRef<'_, PyEncodedTable>,
    formula: String,
    config_json: Option<String>,
    fisher_rao_w: Option<PyReadonlyArray3<'_, f64>>,
    warm_start_model: Option<Vec<u8>>,
) -> PyResult<Py<PyBytes>> {
    // PyO3 0.28 names the old `allow_threads` API `detach`: the closure
    // runs without the GIL, so Python signal handling (KeyboardInterrupt,
    // SIGALRM handlers, etc.) can run while the Rust solver is in progress.
    rows.require_headers(&headers).map_err(py_value_error)?;
    let dataset = rows.dataset.clone();
    // The multinomial-logit family is a vector-response fit with its own
    // driver and persistence envelope; route it here on the same predicate the
    // CLI uses, so callers read the model kind off the returned bytes
    // (`saved_model_kind`) instead of re-deriving it from the family name.
    // A refused configuration is an `InvalidConfigurationError` here exactly as
    // it is once the fit runs (`fit_dataset_impl`), not a bare `GamfitError`.
    let fit_config = parse_fit_config(config_json.as_deref())
        .map_err(|reason| {
            workflow_error_to_pyerr(
                py,
                gam::families::fit_orchestration::WorkflowError::InvalidConfig { reason },
            )
        })?;
    if fit_config
        .family
        .as_deref()
        .is_some_and(gam::families::fit_orchestration::is_multinomial_family_name)
    {
        if warm_start_model.is_some() {
            return Err(py_value_error(
                "warm_start_from is not supported for multinomial fits".to_string(),
            ));
        }
        if fisher_rao_w.is_some() {
            return Err(py_value_error(
                "fisher_rao_w is not supported for multinomial fits".to_string(),
            ));
        }
        let model_bytes = detach_pyresult(py, "fit_multinomial", move || {
            fit_multinomial_dataset(&dataset, &formula, &fit_config)
        })?;
        return Ok(PyBytes::new(py, &model_bytes).unbind());
    }
    let fisher_values = fisher_rao_w.as_ref().map(|w| w.as_array().to_owned());
    let model_bytes = detach_workflow_result(py, "fit_table", move || {
        fit_dataset_impl(
            dataset,
            formula,
            config_json.as_deref(),
            fisher_values.as_ref().map(|w| w.view()),
            warm_start_model.as_deref(),
        )
    })?;
    Ok(PyBytes::new(py, &model_bytes).unbind())
}

#[pyfunction(signature = (
    x,
    y,
    formula,
    config_json = None,
    warm_start_model = None
))]
fn fit_array(
    py: Python<'_>,
    x: Numbers,
    y: Numbers,
    formula: String,
    config_json: Option<String>,
    warm_start_model: Option<Vec<u8>>,
) -> PyResult<Py<PyBytes>> {
    let (x, y) = (x.matrix("X")?, y.matrix("Y")?);
    let model_bytes = detach_workflow_result(py, "fit_array", move || {
        let dataset = dataset_from_xy_arrays(x.view(), y.view(), &formula)?;
        fit_dataset_impl(
            dataset,
            formula,
            config_json.as_deref(),
            None,
            warm_start_model.as_deref(),
        )
    })?;
    Ok(PyBytes::new(py, &model_bytes).unbind())
}

#[pyfunction]
fn compile_model(py: Python<'_>, model_bytes: Vec<u8>) -> PyResult<PyFittedModel> {
    PyFittedModel::compile(py, model_bytes)
}

/// Akaike evidence ratio of model A over model B on the smoothing-corrected
/// AIC, `exp(−(AIC_c(A) − AIC_c(B))/2)`, formed by the same Rust comparison as
/// `compare_models`; `+inf` / `0` once the ratio leaves the `f64` range.
///
/// This is the relative likelihood of Burnham & Anderson, NOT a Bayes factor
/// (no prior is integrated over), and the Python surface names it
/// `Model.evidence_ratio_vs` accordingly.
#[pyfunction]
fn evidence_ratio(
    py: Python<'_>,
    model_a: PyRef<'_, PyFittedModel>,
    model_b: PyRef<'_, PyFittedModel>,
) -> PyResult<f64> {
    let model_a = Arc::clone(&model_a.model);
    let model_b = Arc::clone(&model_b.model);
    detach_py_result(py, "evidence_ratio", move || {
        saved_models_evidence_ratio(&model_a, &model_b)
    })
}

/// The LAML-estimated `(σ, ν)` of a scaled Student-t fit, read off the compiled
/// model's likelihood; `None` for every other response family.
#[pyfunction]
fn student_t_parameters_from_model(model: PyRef<'_, PyFittedModel>) -> Option<(f64, f64)> {
    match model_likelihood_spec(&model.model).response {
        ResponseFamily::StudentT { sigma, nu } => Some((sigma, nu)),
        _ => None,
    }
}

/// Schema tag of the response-geometry saved-model container (#2114).
pub(crate) const RESPONSE_GEOMETRY_SCHEMA: &str = gam_predict::response_geometry::RESPONSE_GEOMETRY_SCHEMA;

/// Whether `family` names the multinomial-logit family, by the one engine
/// predicate `fit_table` and the CLI route on. Python front ends that must
/// choose before fitting (the sklearn classifier's binary/multi-class split)
/// ask here instead of keeping their own spelling list.
#[pyfunction]
fn is_multinomial_family_name(family: &str) -> bool {
    gam::families::fit_orchestration::is_multinomial_family_name(family)
}

/// The kind of a saved gamfit model, read from its header. A document in the
/// shared saved-model envelope (gam#3350) is named by its `kind` (`"gam"`,
/// `"joint"`, ...), read without decoding the model it holds. The containers
/// that predate the envelope are named by their own tags: the
/// response-geometry container is `"response_geometry"`; the multinomial
/// container is `"multinomial"`. Every other document, including bytes that
/// are not JSON, is `"gam"`, whose loader refuses it by name.
#[pyfunction]
fn saved_model_kind(model_bytes: Vec<u8>) -> String {
    if let Ok(header) = gam_model_api::saved_model::saved_model_header(&model_bytes)
        && let Some(kind) = header.kind
    {
        return kind;
    }
    #[derive(Deserialize)]
    struct ContainerTags {
        #[serde(default)]
        schema: Option<String>,
        #[serde(default)]
        model_class: Option<String>,
    }
    let gam_kind = gam::inference::model::SAVED_MODEL_KIND.to_string();
    let Ok(tags) = serde_json::from_slice::<ContainerTags>(&model_bytes) else {
        return gam_kind;
    };
    if tags.schema.as_deref() == Some(RESPONSE_GEOMETRY_SCHEMA) {
        return "response_geometry".to_string();
    }
    if tags.model_class.as_deref() == Some(gam::families::multinomial::MULTINOMIAL_MODEL_CLASS) {
        return "multinomial".to_string();
    }
    gam_kind
}

/// Write a saved gamfit model's bytes to `path` through the one saved-model
/// writer every surface shares (gam#3054): atomic, so a failed save leaves the
/// previous file whole, and durable on Unix before it returns.
#[pyfunction]
fn write_saved_model_file(
    py: Python<'_>,
    path: std::path::PathBuf,
    model_bytes: Vec<u8>,
) -> PyResult<()> {
    py.detach(move || gam_model_api::saved_model::write_saved_model(&path, &model_bytes))
        .map_err(crate::ffi::ffi_errors::saved_document_error_to_pyerr)
}

#[pyfunction]
fn extend_model_with_group(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    request_json: String,
) -> PyResult<Py<PyBytes>> {
    let model = Arc::clone(&model.model);
    let out = detach_py_result(py, "extend_model_with_group", move || {
        extend_model_with_group_impl(&model, &request_json)
    })?;
    Ok(PyBytes::new(py, &out).unbind())
}

#[pyfunction]
fn validate_formula_json(
    py: Python<'_>,
    headers: Vec<String>,
    rows: PyRef<'_, PyEncodedTable>,
    formula: String,
    config_json: Option<String>,
) -> PyResult<String> {
    rows.require_headers(&headers).map_err(py_value_error)?;
    let dataset = rows.dataset.clone();
    detach_py_result(py, "validate_formula_json", move || {
        validate_formula_dataset_json_impl(dataset, formula, config_json.as_deref())
    })
}

#[pyfunction(signature = (model, headers, rows, interval, covariance_mode=None, observation_interval=false, time_grid=None))]
fn predict_table(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    headers: Vec<String>,
    rows: PyRef<'_, PyEncodedTable>,
    interval: Option<f64>,
    covariance_mode: Option<&str>,
    observation_interval: bool,
    time_grid: Option<Vec<f64>>,
) -> PyResult<PyObject> {
    rows.require_headers(&headers).map_err(py_value_error)?;
    let options =
        PyPredictOptions::new(interval, covariance_mode, observation_interval, time_grid)
            .map_err(py_value_error)?;
    let dataset = rows.dataset.clone();
    let model = Arc::clone(&model.model);
    detach_predict_result(py, "predict_table", move || {
        predict_encoded_table_impl(&model, dataset, options)
    })?
    .into_py(py)
}

#[pyfunction]
fn fit_table_columns(
    py: Python<'_>,
    formula: &str,
    config_json: &str,
    headers: Vec<String>,
) -> PyResult<Vec<String>> {
    use gam::families::fit_orchestration::{WorkflowError, fit_table_columns};
    parse_fit_config(Some(config_json))
        .map_err(|reason| WorkflowError::InvalidConfig { reason })
        .and_then(|config| fit_table_columns(formula, &config, headers))
        .map_err(|error| workflow_error_to_pyerr(py, error))
}

/// Column names a positional (NumPy) prediction array of `width` columns
/// binds to.
///
/// A model fitted from a positional array reads the synthetic sequence
/// `x0..x{width-1}`, so that sequence is used whenever it covers every column
/// the model reads. A model fitted from a named table binds the array to its
/// predictor columns in training-table order (the order the sklearn wrapper
/// reports as `feature_names_in_`), and only when the width equals their
/// count; any other width is a `SchemaMismatchError` naming the expected
/// columns, never a guessed binding.
#[pyfunction]
fn positional_prediction_headers(
    model: PyRef<'_, PyFittedModel>,
    width: usize,
) -> PyResult<Vec<String>> {
    let model = model.model.as_ref();
    let required = model.prediction_required_columns().map_err(py_value_error)?;
    let synthetic: Vec<String> = (0..width).map(|index| format!("x{index}")).collect();
    if required.iter().all(|name| synthetic.contains(name)) {
        return Ok(synthetic);
    }
    let predictors: Vec<String> = model
        .payload()
        .training_headers
        .iter()
        .flatten()
        .filter(|name| required.contains(name.as_str()))
        .cloned()
        .collect();
    if predictors.len() == required.len() && predictors.len() == width {
        return Ok(predictors);
    }
    Err(SchemaMismatchError::new_err(format!(
        "a positional array binds to the model's {} predictor column(s) {:?} in \
         training-table order, but the input has {width} column(s); pass a table \
         with named columns or an array of matching width",
        required.len(),
        if predictors.len() == required.len() {
            predictors
        } else {
            required.into_iter().collect()
        },
    )))
}

fn transformation_score_encoded_table_impl(
    model: &FittedModel,
    source: EncodedDataset,
) -> Result<Array1<f64>, String> {
    let transformed;
    let model = match model.score_transform.as_ref() {
        Some(transform) => {
            transformed = FittedModel::from_payload((**transform).clone());
            &transformed
        }
        None => model,
    };
    if model.predict_model_class() != PredictModelClass::TransformationNormal {
        return Err(format!(
            "transformation_score requires a transformation-normal model; got '{}'",
            prediction_model_class_label(&model)
        ));
    }
    let response_name =
        response_column_name(model.payload().formula.as_str()).ok_or_else(|| {
            "transformation-normal model formula has no plain observed-response column".to_string()
        })?;
    if !source.headers.iter().any(|header| header == &response_name) {
        return Err(format!(
            "transformation_score data must contain observed response column '{response_name}'"
        ));
    }
    let dataset = dataset_with_model_schema_from_encoded(&model, &source)?;
    let col_map = dataset.column_map();
    let response_column = *col_map.get(&response_name).ok_or_else(|| {
        format!(
            "transformation_score projection dropped observed response column '{response_name}'"
        )
    })?;
    let response = dataset.values.column(response_column).to_owned();
    let offset = resolve_offset_column(&dataset, &col_map, model.offset_column.as_deref())?;
    build_transformation_normal_observed_scores(
        &model,
        dataset.values.view(),
        &col_map,
        model.training_headers.as_ref(),
        &response,
        &offset,
    )
}

/// Evaluate the labelled-data CTM score `Phi^-1(F_hat(y_i | x_i))`.
/// Ordinary `predict_table` remains response-scale `E[Y|x]`; keeping these as
/// distinct typed entries prevents a conditional mean from being consumed as
/// a generated marginal-slope regressor.
#[pyfunction]
fn transformation_score_table<'py>(
    py: Python<'py>,
    model: PyRef<'_, PyFittedModel>,
    headers: Vec<String>,
    rows: PyRef<'_, PyEncodedTable>,
) -> PyResult<Py<PyArray1<f64>>> {
    let model = Arc::clone(&model.model);
    rows.require_headers(&headers).map_err(py_value_error)?;
    let dataset = rows.dataset.clone();
    let scores = detach_py_result(py, "transformation_score_table", move || {
        transformation_score_encoded_table_impl(&model, dataset)
    })?;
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
    headers: Vec<String>,
    rows: PyRef<'_, PyEncodedTable>,
) -> PyResult<Option<Py<PyArray1<f64>>>> {
    let model = Arc::clone(&model.model);
    rows.require_headers(&headers).map_err(py_value_error)?;
    let source = rows.dataset.clone();
    let residual = detach_pyresult(py, "latent_conditional_residual_table", move || {
        let columns = model
            .latent_conditional_residual_columns()
            .map_err(py_value_error)?;
        let dataset =
            gam_predict::model_frame::project_columns_to_model_schema(&model, &source, &columns)
                .map_err(|error| predict_error_to_pyerr(error.into()))?;
        model
            .latent_conditional_residual(dataset.values.view(), &dataset.column_map())
            .map_err(|error| PredictInputError::new_err(error.to_string()))
    })?;
    Ok(residual.map(|values| values.into_pyarray(py).unbind()))
}

/// Per-row residuals of type `kind` (`response`, `working`, `deviance`,
/// `pearson`) of a saved standard model on labeled rows; the rows must carry
/// the response (and the weight/offset columns the model was fit with).
#[pyfunction]
fn residuals_table<'py>(
    py: Python<'py>,
    model: PyRef<'_, PyFittedModel>,
    headers: Vec<String>,
    rows: PyRef<'_, PyEncodedTable>,
    kind: String,
) -> PyResult<Py<PyArray1<f64>>> {
    rows.require_headers(&headers).map_err(py_value_error)?;
    let kind = kind
        .parse::<gam::solver::pirls::ResidualKind>()
        .map_err(py_value_error)?;
    let source = rows.dataset.clone();
    let model = Arc::clone(&model.model);
    let residuals = detach_py_result(py, "residuals_table", move || {
        let dataset = dataset_with_model_schema_from_encoded(&model, &source)?;
        gam::families::inference::saved_residuals::saved_model_residuals(&model, &dataset, kind)
    })?;
    Ok(residuals.into_pyarray(py).unbind())
}

/// Distribution-free conformal prediction intervals (issue #310 family path).
///
/// Runs the standard model-based predictor on `(headers, rows)`, then replaces
/// the response-scale `mean_lower` / `mean_upper` with the split-conformal
/// interval `μ̂(x) ± q̂·s(x)` calibrated at `conformal_level` from the held-out
/// `(calibration_headers, calibration_rows)` fold — which must contain the
/// response column. The returned interval carries finite-sample marginal
/// coverage `≥ conformal_level` regardless of model misspecification.
#[pyfunction(signature = (model, headers, rows, calibration_headers, calibration_rows, conformal_level, covariance_mode=None, observation_interval=false))]
fn predict_table_conformal(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    headers: Vec<String>,
    rows: PyRef<'_, PyEncodedTable>,
    calibration_headers: Vec<String>,
    calibration_rows: PyRef<'_, PyEncodedTable>,
    conformal_level: f64,
    covariance_mode: Option<&str>,
    observation_interval: bool,
) -> PyResult<PyObject> {
    let covariance_mode = parse_covariance_mode(covariance_mode).map_err(py_value_error)?;
    let model = Arc::clone(&model.model);
    rows.require_headers(&headers).map_err(py_value_error)?;
    calibration_rows
        .require_headers(&calibration_headers)
        .map_err(py_value_error)?;
    let dataset = rows.dataset.clone();
    let calibration_dataset = calibration_rows.dataset.clone();
    let payload = detach_py_result(py, "predict_table_conformal", move || {
        predict_encoded_table_conformal_impl(
            &model,
            dataset,
            calibration_dataset,
            conformal_level,
            covariance_mode,
            observation_interval,
        )
    })?;
    prediction_payload_into_py(py, payload)
}

#[pyfunction]
fn predict_array<'py>(
    py: Python<'py>,
    model: PyRef<'_, PyFittedModel>,
    x: Numbers,
    interval: Option<f64>,
    covariance_mode: Option<&str>,
    observation_interval: bool,
) -> PyResult<Py<PyArray2<f64>>> {
    let options = PyPredictOptions::new(interval, covariance_mode, observation_interval, None)
        .map_err(py_value_error)?;
    let model = Arc::clone(&model.model);
    let x = x.matrix("X")?;
    let out = detach_py_result(py, "predict_array", move || {
        predict_array_impl(&model, x.view(), &options)
    })?;
    Ok(out.into_pyarray(py).unbind())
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
    let (cif, overall_survival) = detach_pyresult(py, "competing_risks_cif", move || {
        // `SurvivalError` is raised as the class of its fit category (issue #343).
        let result = gam::families::survival::assemble_competing_risks_cif_from_endpoints(
            times.view(),
            &cumulative_hazards,
        )
        .map_err(survival_error_to_pyerr)?;
        let endpoints = result.cif.iter().map(|cif| cif.view()).collect::<Vec<_>>();
        let cif = ndarray::stack(Axis(0), &endpoints).map_err(shape_error_to_pyerr)?;
        Ok((cif, result.overall_survival))
    })?;
    Ok((
        cif.into_pyarray(py).unbind(),
        overall_survival.into_pyarray(py).unbind(),
    ))
}

#[pyfunction]
fn sample_table(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    headers: Vec<String>,
    rows: PyRef<'_, PyEncodedTable>,
    samples: Option<usize>,
    seed: Option<u64>,
) -> PyResult<Py<PyDict>> {
    let model = Arc::clone(&model.model);
    rows.require_headers(&headers).map_err(py_value_error)?;
    let dataset = rows.dataset.clone();
    let payload = detach_py_result(py, "sample_table", move || {
        sample_encoded_table_impl(&model, dataset, samples, seed)
    })?;
    let config = PyDict::new(py);
    config.set_item("n_samples", payload.config.n_samples)?;
    config.set_item("n_warmup", payload.config.n_warmup)?;
    config.set_item("n_chains", payload.config.n_chains)?;
    config.set_item("seed", payload.config.seed)?;
    let out = PyDict::new(py);
    out.set_item("samples", payload.samples.into_pyarray(py))?;
    out.set_item("coefficient_names", payload.coefficient_names)?;
    out.set_item("posterior_mean", payload.posterior_mean.into_pyarray(py))?;
    out.set_item("posterior_std", payload.posterior_std.into_pyarray(py))?;
    out.set_item("rhat", payload.rhat)?;
    out.set_item("ess", payload.ess)?;
    out.set_item("converged", payload.converged)?;
    out.set_item("config", config)?;
    out.set_item("model_class", payload.model_class)?;
    out.set_item("family_kind", payload.family_kind)?;
    out.set_item("method", payload.method)?;
    out.set_item("acceptance_rate", payload.acceptance_rate)?;
    out.set_item("exact", payload.exact)?;
    out.set_item("covariance_source", payload.covariance_source)?;
    Ok(out.unbind())
}

// paired_sample_table and paired_cumulative_incidence_table pyffi wrappers
// removed: their payload types (PairedSamplePayload, PairedCifPayload,
// PyPairedCifOptions) were never defined in the main crate; the orphaned
// implementations and their helpers were deleted below.

fn dense_affine_design_to_python(
    py: Python<'_>,
    affine: DenseAffineDesign,
) -> PyResult<Py<PyDict>> {
    let out = PyDict::new(py);
    out.set_item("offset", affine.offset.into_pyarray(py))?;
    let matrix = affine.matrix.into_pyarray(py);
    match affine.eta_gradient {
        Some(gradient) => out.set_item("eta_gradient", gradient.into_pyarray(py))?,
        // The fitted predictor is linear in its coefficients here, so the value
        // operator IS ∂η/∂β. Bind the same array under both names instead of
        // duplicating an n x p buffer.
        None => out.set_item("eta_gradient", &matrix)?,
    }
    out.set_item("matrix", &matrix)?;
    out.set_item("coefficients", affine.coefficients.into_pyarray(py))?;
    out.set_item("coefficient_frame", affine.coefficient_frame)?;
    out.set_item("coefficient_start", affine.coefficient_start)?;
    out.set_item("coefficient_stop", affine.coefficient_stop)?;
    match affine.covariance_conditional {
        Some(covariance) => out.set_item("covariance_conditional", covariance.into_pyarray(py))?,
        None => out.set_item("covariance_conditional", py.None())?,
    }
    match affine.covariance_smoothing_corrected {
        Some(covariance) => out.set_item(
            "covariance_smoothing_corrected",
            covariance.into_pyarray(py),
        )?,
        None => out.set_item("covariance_smoothing_corrected", py.None())?,
    }
    match affine.covariance_frequentist {
        Some(covariance) => out.set_item("covariance_frequentist", covariance.into_pyarray(py))?,
        None => out.set_item("covariance_frequentist", py.None())?,
    }
    Ok(out.unbind())
}

#[pyfunction]
fn affine_design_table(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    headers: Vec<String>,
    rows: PyRef<'_, PyEncodedTable>,
) -> PyResult<Py<PyDict>> {
    let model = Arc::clone(&model.model);
    rows.require_headers(&headers).map_err(py_value_error)?;
    let dataset = rows.dataset.clone();
    let affine = detach_py_result(py, "affine_design_table", move || {
        affine_design_encoded_table_impl(&model, dataset)
    })?;
    dense_affine_design_to_python(py, affine)
}

#[pyfunction]
fn affine_design_array<'py>(
    py: Python<'py>,
    model: PyRef<'_, PyFittedModel>,
    x: Numbers,
) -> PyResult<Py<PyDict>> {
    let model = Arc::clone(&model.model);
    let x = x.matrix("X")?;
    let affine = detach_py_result(py, "affine_design_array", move || {
        affine_design_array_impl(&model, x.view())
    })?;
    dense_affine_design_to_python(py, affine)
}

#[pyfunction(signature = (t, knots, degree = 3, periodic = false))]
fn bspline_basis<'py>(
    py: Python<'py>,
    t: PyReadonlyArray1<'py, f64>,
    knots: PyReadonlyArray1<'py, f64>,
    degree: usize,
    periodic: bool,
) -> PyResult<Py<PyArray2<f64>>> {
    let basis = bspline_basis_impl(t.as_array(), knots.as_array(), degree, periodic)
        .map_err(py_value_error)?;
    Ok(basis.into_pyarray(py).unbind())
}

#[pyfunction(signature = (t, knots, degree = 3, order = 1, periodic = false))]
fn bspline_basis_derivative<'py>(
    py: Python<'py>,
    t: PyReadonlyArray1<'py, f64>,
    knots: PyReadonlyArray1<'py, f64>,
    degree: usize,
    order: usize,
    periodic: bool,
) -> PyResult<Py<PyArray2<f64>>> {
    let basis =
        bspline_basis_derivative_impl(t.as_array(), knots.as_array(), degree, order, periodic)
            .map_err(py_value_error)?;
    Ok(basis.into_pyarray(py).unbind())
}

/// Build a closed cyclic uniform B-spline basis and its exact derivative
/// roughness penalty on the periodic parameter `t`.
///
/// The basis lives on `[0, 1)` (values of `t` are reduced modulo 1 by the
/// underlying kernel) with `n_knots` cyclic control points, and the
/// returned penalty is `∮(f^(penalty_order))²` in that basis (the constant
/// function is its only nullspace direction).
#[pyfunction(signature = (t, n_knots, degree = 3, penalty_order = 2))]
fn periodic_spline_curve_basis<'py>(
    py: Python<'py>,
    t: PyReadonlyArray1<'py, f64>,
    n_knots: usize,
    degree: usize,
    penalty_order: usize,
) -> PyResult<(Py<PyArray2<f64>>, Py<PyArray2<f64>>)> {
    let spec = PeriodicBSplineBasisSpec::new(degree, n_knots, 1.0, 0.0, penalty_order);
    let basis =
        build_periodic_bspline_basis_1d(t.as_array(), &spec).map_err(basis_error_to_pyerr)?;
    let penalty = cyclic_bspline_derivative_penalty_matrix(degree, n_knots, 1.0, penalty_order)
        .map_err(basis_error_to_pyerr)?;
    Ok((
        basis.into_pyarray(py).unbind(),
        penalty.into_pyarray(py).unbind(),
    ))
}

/// The Matérn kernel between `points`, `(N, d)`, and `centers`, `(K, d)`: one column per center.
/// `nu` is `"1/2"`, `"3/2"`, `"5/2"`, `"7/2"` or `"9/2"`.
#[pyfunction(signature = (points, centers, length_scale = 1.0, nu = "3/2", aniso_log_scales = None))]
fn matern_basis<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    centers: PyReadonlyArray2<'py, f64>,
    length_scale: f64,
    nu: &str,
    aniso_log_scales: Option<Vec<f64>>,
) -> PyResult<Py<PyArray2<f64>>> {
    let (points, centers) = (points.as_array(), centers.as_array());
    let nu = parse_matern_nu_py("matern_basis", nu)?;
    let design = py
        .detach_on_pool(move || {
            matern_design_nd(points, centers, length_scale, nu, aniso_log_scales.as_deref())
        })
        .map_err(basis_error_to_pyerr)?;
    Ok(design.into_pyarray(py).unbind())
}

/// The knots or centers a 1-D basis-evaluation helper builds on `t`:
/// `(locations, effective_order, shrunk)`. `knots_or_centers` is `None` (the
/// formula front door's default for the kind on `t`), an integer size, or an
/// explicit float64 vector; [`resolve_basis_locations_1d`] owns all three.
#[pyfunction(signature = (t, basis_kind, knots_or_centers = None, order = 3, periodic = false))]
fn resolve_basis_locations_1d<'py>(
    py: Python<'py>,
    t: PyReadonlyArray1<'py, f64>,
    basis_kind: &str,
    knots_or_centers: Option<&Bound<'py, PyAny>>,
    order: usize,
    periodic: bool,
) -> PyResult<(Py<PyArray1<f64>>, usize, bool)> {
    let kind = PositionBasisKind::parse(basis_kind).map_err(py_value_error)?;
    let request = position_basis_locations_arg(knots_or_centers)?;
    let resolved =
        gam::terms::basis::position_basis::resolve_basis_locations_1d(
            t.as_array(),
            kind,
            request,
            order,
            periodic,
        )
        .map_err(py_value_error)?;
    Ok((
        resolved.locations.into_pyarray(py).unbind(),
        resolved.order,
        resolved.shrunk,
    ))
}

#[pyfunction(signature = (knots, degree = 3, order = 2))]
fn smoothness_penalty<'py>(
    py: Python<'py>,
    knots: PyReadonlyArray1<'py, f64>,
    degree: usize,
    order: usize,
) -> PyResult<(Py<PyArray2<f64>>, Py<PyArray2<f64>>)> {
    let (penalty, null_basis) =
        smoothness_penalty_impl(knots.as_array(), degree, order).map_err(py_value_error)?;
    Ok((
        penalty.into_pyarray(py).unbind(),
        null_basis.into_pyarray(py).unbind(),
    ))
}

/// Build the spherical-spline (S²) basis and matching penalty matrix.
///
/// `points` is an `(N, 2)` array of latitude/longitude pairs (degrees by
/// default, radians when `radians=True`). The role of `n_centers` depends on
/// the kernel:
///
/// * `"sobolev"` — the finite Wahba center kernel; `n_centers` is the number
///   of centers and therefore the basis dimension `K`.
/// * `"harmonic"` — a truncated spherical-harmonic basis of degree
///   `L = n_centers` (basis dim `K = L * (L + 2)`).
///
/// Returns `(design, penalty)` as numpy arrays, with shapes `(N, K)` and
/// `(K, K)` respectively, where `K` is the chosen basis dimension after
/// any sum-to-zero identifiability transform applied by the Rust builder.
#[pyfunction(signature = (points, n_centers, penalty_order = 2, kernel = "sobolev", radians = false))]
fn sphere_basis<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    n_centers: usize,
    penalty_order: usize,
    kernel: &str,
    radians: bool,
) -> PyResult<(Py<PyArray2<f64>>, Py<PyArray2<f64>>)> {
    let pts = points.as_array();
    if pts.ncols() != 2 {
        return Err(py_value_error(format!(
            "sphere_basis expects points of shape (N, 2) [lat, lon]; got d={}",
            pts.ncols()
        )));
    }
    if !(1..=4).contains(&penalty_order) {
        return Err(py_value_error(format!(
            "sphere_basis penalty_order must be one of 1, 2, 3, 4; got {penalty_order}"
        )));
    }
    let (method, wahba_kernel, max_degree) = match kernel.to_ascii_lowercase().as_str() {
        "sobolev" => (SphereMethod::Wahba, SphereWahbaKernel::Sobolev, None),
        "harmonic" => (
            SphereMethod::Harmonic,
            SphereWahbaKernel::Sobolev,
            Some(n_centers),
        ),
        other => {
            return Err(py_value_error(format!(
                "sphere_basis kernel must be one of 'sobolev', 'harmonic'; got '{other}'"
            )));
        }
    };
    let spec = SphericalSplineBasisSpec {
        center_strategy: CenterStrategy::FarthestPoint {
            num_centers: n_centers,
        },
        penalty_order,
        double_penalty: false,
        radians,
        method,
        max_degree,
        wahba_kernel,
        identifiability: SphericalSplineIdentifiability::CenterSumToZero,
        adaptive_degree: false,
    };
    let built = py
        .detach_on_pool(|| build_spherical_spline_basis(pts, &spec))
        .map_err(basis_error_to_pyerr)?;
    let penalty = built
        .active_penalties
        .iter()
        .find(|penalty| {
            matches!(
                penalty.info.source,
                gam::terms::basis::PenaltySource::Primary
            )
        })
        .ok_or_else(|| {
            py_value_error("sphere_basis: primary penalty was not built; check spec".to_string())
        })?
        .matrix
        .clone();
    let design = built.design.to_dense();
    Ok((
        design.into_pyarray(py).unbind(),
        penalty.into_pyarray(py).unbind(),
    ))
}

/// Farthest-point center selection on S² (lat/lon).
///
/// Returns the `(n_centers, 2)` matrix of selected centers in the same
/// angular convention (`radians` flag) as the input. Centers are a property
/// of the basis — once selected they are independent of any future
/// evaluation set, so callers should cache the result.
#[pyfunction(signature = (points, n_centers, radians = false))]
fn sphere_select_farthest_point_centers<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    n_centers: usize,
    radians: bool,
) -> PyResult<Py<PyArray2<f64>>> {
    let pts = points.as_array();
    if pts.ncols() != 2 {
        return Err(py_value_error(format!(
            "sphere_select_farthest_point_centers expects points of shape (N, 2); got d={}",
            pts.ncols()
        )));
    }
    let centers = select_spherical_farthest_point_centers(pts, n_centers, radians)
        .map_err(basis_error_to_pyerr)?;
    Ok(centers.into_pyarray(py).unbind())
}

/// Spherical-spline basis evaluated against explicit (caller-supplied) centers.
///
/// Unlike `sphere_basis`, the basis dimension here is fixed by `centers.nrows()`
/// and is independent of `points.nrows()`. This is the correct path whenever
/// the caller has already resolved a center set (e.g. from training data, an
/// explicit user spec, or a deterministic sphere lattice).
///
/// For `kernel = "harmonic"`, centers act only as a degree probe:
/// `max_degree = centers.nrows()`; the actual points are not sampled from
/// the center set.
#[pyfunction(signature = (points, centers, penalty_order = 2, kernel = "sobolev", radians = false))]
fn sphere_basis_with_centers<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    centers: PyReadonlyArray2<'py, f64>,
    penalty_order: usize,
    kernel: &str,
    radians: bool,
) -> PyResult<(Py<PyArray2<f64>>, Py<PyArray2<f64>>)> {
    let pts = points.as_array();
    let ctrs = centers.as_array();
    if pts.ncols() != 2 {
        return Err(py_value_error(format!(
            "sphere_basis_with_centers expects points of shape (N, 2) [lat, lon]; got d={}",
            pts.ncols()
        )));
    }
    if ctrs.ncols() != 2 {
        return Err(py_value_error(format!(
            "sphere_basis_with_centers expects centers of shape (K, 2) [lat, lon]; got d={}",
            ctrs.ncols()
        )));
    }
    if !(1..=4).contains(&penalty_order) {
        return Err(py_value_error(format!(
            "sphere_basis_with_centers penalty_order must be one of 1, 2, 3, 4; got {penalty_order}"
        )));
    }
    let (method, wahba_kernel, max_degree) = match kernel.to_ascii_lowercase().as_str() {
        "sobolev" => (SphereMethod::Wahba, SphereWahbaKernel::Sobolev, None),
        "harmonic" => (
            SphereMethod::Harmonic,
            SphereWahbaKernel::Sobolev,
            Some(ctrs.nrows()),
        ),
        other => {
            return Err(py_value_error(format!(
                "sphere_basis_with_centers kernel must be one of 'sobolev', 'harmonic'; got '{other}'"
            )));
        }
    };
    let spec = SphericalSplineBasisSpec {
        center_strategy: CenterStrategy::UserProvided(ctrs.to_owned()),
        penalty_order,
        double_penalty: false,
        radians,
        method,
        max_degree,
        wahba_kernel,
        identifiability: SphericalSplineIdentifiability::CenterSumToZero,
        adaptive_degree: false,
    };
    let built = py
        .detach_on_pool(|| build_spherical_spline_basis(pts, &spec))
        .map_err(basis_error_to_pyerr)?;
    let penalty = built
        .active_penalties
        .iter()
        .find(|penalty| {
            matches!(
                penalty.info.source,
                gam::terms::basis::PenaltySource::Primary
            )
        })
        .ok_or_else(|| {
            py_value_error(
                "sphere_basis_with_centers: primary penalty was not built; check spec".to_string(),
            )
        })?
        .matrix
        .clone();
    let design = built.design.to_dense();
    Ok((
        design.into_pyarray(py).unbind(),
        penalty.into_pyarray(py).unbind(),
    ))
}

/// Resolve `(method, wahba_kernel)` from the user `kernel` string, shared by
/// the sphere basis + sphere jet entry points. Harmonic carries no Wahba
/// kernel; the degree probe is supplied separately by each caller.
fn sphere_kernel_kind_from_str(
    kernel: &str,
    site: &str,
) -> PyResult<(SphereMethod, SphereWahbaKernel)> {
    match kernel.to_ascii_lowercase().as_str() {
        "sobolev" => Ok((SphereMethod::Wahba, SphereWahbaKernel::Sobolev)),
        "harmonic" => Ok((SphereMethod::Harmonic, SphereWahbaKernel::Sobolev)),
        other => Err(py_value_error(format!(
            "{site} kernel must be one of 'sobolev', 'harmonic'; got '{other}'"
        ))),
    }
}

/// Column count of the S² basis `sphere_basis` / `sphere_basis_with_centers`
/// build for `n_centers` centers (the harmonic truncation degree under
/// `kernel = "harmonic"`), read without evaluating it through
/// `gam::terms::basis::spherical_spline_basis_width`, the builder's own width
/// rule. A descriptor the builder refuses (a harmonic degree past the cap,
/// fewer than two Wahba centers) is refused here with the same error.
#[pyfunction(signature = (n_centers, kernel = "sobolev"))]
fn sphere_basis_size(n_centers: usize, kernel: &str) -> PyResult<usize> {
    let (method, wahba_kernel) = sphere_kernel_kind_from_str(kernel, "sphere_basis_size")?;
    let max_degree = matches!(method, SphereMethod::Harmonic).then_some(n_centers);
    let spec = SphericalSplineBasisSpec {
        center_strategy: CenterStrategy::FarthestPoint {
            num_centers: n_centers,
        },
        penalty_order: 2,
        double_penalty: false,
        radians: false,
        method,
        max_degree,
        wahba_kernel,
        identifiability: SphericalSplineIdentifiability::CenterSumToZero,
        adaptive_degree: false,
    };
    gam::terms::basis::spherical_spline_basis_width(&spec, 0).map_err(basis_error_to_pyerr)
}

/// Analytic DESIGN jet `∂Φ/∂(lat, lon)` of the spherical-spline basis built by
/// `sphere_basis` (auto Wahba farthest-point centers, or harmonic degree `L =
/// n_centers`).
///
/// Returns a `(N, K, 2)` array where `K` equals the column count of the
/// `sphere_basis` design and the last axis is `(∂col/∂lat, ∂col/∂lon)` in the
/// same angular units as the input (degrees by default, radians when
/// `radians=True`). All derivatives are exact analytic forms — no finite
/// differences.
#[pyfunction(signature = (points, n_centers, penalty_order = 2, kernel = "sobolev", radians = false))]
fn sphere_basis_jet<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    n_centers: usize,
    penalty_order: usize,
    kernel: &str,
    radians: bool,
) -> PyResult<Py<PyArray3<f64>>> {
    let pts = points.as_array();
    if pts.ncols() != 2 {
        return Err(py_value_error(format!(
            "sphere_basis_jet expects points of shape (N, 2) [lat, lon]; got d={}",
            pts.ncols()
        )));
    }
    if !(1..=4).contains(&penalty_order) {
        return Err(py_value_error(format!(
            "sphere_basis_jet penalty_order must be one of 1, 2, 3, 4; got {penalty_order}"
        )));
    }
    let (method, wahba_kernel) = sphere_kernel_kind_from_str(kernel, "sphere_basis_jet")?;
    let max_degree = matches!(method, SphereMethod::Harmonic).then_some(n_centers);
    let spec = SphericalSplineBasisSpec {
        center_strategy: CenterStrategy::FarthestPoint {
            num_centers: n_centers,
        },
        penalty_order,
        double_penalty: false,
        radians,
        method,
        max_degree,
        wahba_kernel,
        identifiability: SphericalSplineIdentifiability::CenterSumToZero,
        adaptive_degree: false,
    };
    let jet = spherical_spline_design_jet(pts, &spec).map_err(basis_error_to_pyerr)?;
    Ok(jet.into_pyarray(py).unbind())
}

/// Analytic DESIGN jet `∂Φ/∂(lat, lon)` of the spherical-spline basis built by
/// `sphere_basis_with_centers` (explicit Wahba centers; harmonic uses
/// `L = centers.nrows()` as a degree probe, mirroring the forward).
///
/// Returns `(N, K, 2)` aligned column-for-column with the
/// `sphere_basis_with_centers` design, last axis `(∂col/∂lat, ∂col/∂lon)`.
#[pyfunction(signature = (points, centers, penalty_order = 2, kernel = "sobolev", radians = false))]
fn sphere_basis_jet_with_centers<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    centers: PyReadonlyArray2<'py, f64>,
    penalty_order: usize,
    kernel: &str,
    radians: bool,
) -> PyResult<Py<PyArray3<f64>>> {
    let pts = points.as_array();
    let ctrs = centers.as_array();
    if pts.ncols() != 2 {
        return Err(py_value_error(format!(
            "sphere_basis_jet_with_centers expects points of shape (N, 2) [lat, lon]; got d={}",
            pts.ncols()
        )));
    }
    if ctrs.ncols() != 2 {
        return Err(py_value_error(format!(
            "sphere_basis_jet_with_centers expects centers of shape (K, 2) [lat, lon]; got d={}",
            ctrs.ncols()
        )));
    }
    if !(1..=4).contains(&penalty_order) {
        return Err(py_value_error(format!(
            "sphere_basis_jet_with_centers penalty_order must be one of 1, 2, 3, 4; got {penalty_order}"
        )));
    }
    let (method, wahba_kernel) =
        sphere_kernel_kind_from_str(kernel, "sphere_basis_jet_with_centers")?;
    let max_degree = matches!(method, SphereMethod::Harmonic).then_some(ctrs.nrows());
    let spec = SphericalSplineBasisSpec {
        center_strategy: CenterStrategy::UserProvided(ctrs.to_owned()),
        penalty_order,
        double_penalty: false,
        radians,
        method,
        max_degree,
        wahba_kernel,
        identifiability: SphericalSplineIdentifiability::CenterSumToZero,
        adaptive_degree: false,
    };
    let jet = spherical_spline_design_jet(pts, &spec).map_err(basis_error_to_pyerr)?;
    Ok(jet.into_pyarray(py).unbind())
}

/// Analytic DESIGN hessian `∂²Φ/∂(lat, lon)²` of the spherical-spline basis,
/// shape `(N, K, 2, 2)` in the same angular units as the input. With `centers`
/// it mirrors `sphere_basis_jet_with_centers`, otherwise `sphere_basis_jet`
/// (auto farthest-point centers, or harmonic degree `L = n_centers`), column for
/// column. A Wahba basis refuses an evaluation point that coincides with a
/// center of a kernel that has no Hessian there.
#[pyfunction(signature = (points, n_centers, centers = None, penalty_order = 2, kernel = "sobolev", radians = false))]
fn sphere_basis_hessian<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    n_centers: usize,
    centers: Option<PyReadonlyArray2<'py, f64>>,
    penalty_order: usize,
    kernel: &str,
    radians: bool,
) -> PyResult<Py<PyArray4<f64>>> {
    let pts = points.as_array();
    if pts.ncols() != 2 {
        return Err(py_value_error(format!(
            "sphere_basis_hessian expects points of shape (N, 2) [lat, lon]; got d={}",
            pts.ncols()
        )));
    }
    if !(1..=4).contains(&penalty_order) {
        return Err(py_value_error(format!(
            "sphere_basis_hessian penalty_order must be one of 1, 2, 3, 4; got {penalty_order}"
        )));
    }
    let (method, wahba_kernel) = sphere_kernel_kind_from_str(kernel, "sphere_basis_hessian")?;
    let harmonic = matches!(method, SphereMethod::Harmonic);
    let (center_strategy, max_degree) = match centers.as_ref() {
        Some(ctrs) => {
            let ctrs = ctrs.as_array();
            if ctrs.ncols() != 2 {
                return Err(py_value_error(format!(
                    "sphere_basis_hessian expects centers of shape (K, 2) [lat, lon]; got d={}",
                    ctrs.ncols()
                )));
            }
            (
                CenterStrategy::UserProvided(ctrs.to_owned()),
                harmonic.then_some(ctrs.nrows()),
            )
        }
        None => (
            CenterStrategy::FarthestPoint {
                num_centers: n_centers,
            },
            harmonic.then_some(n_centers),
        ),
    };
    let spec = SphericalSplineBasisSpec {
        center_strategy,
        penalty_order,
        double_penalty: false,
        radians,
        method,
        max_degree,
        wahba_kernel,
        identifiability: SphericalSplineIdentifiability::CenterSumToZero,
        adaptive_degree: false,
    };
    let hessian = spherical_spline_design_hessian(pts, &spec).map_err(basis_error_to_pyerr)?;
    Ok(hessian.into_pyarray(py).unbind())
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
/// `candidates_json` is a list of `{"name", "topology"}` with `topology` a
/// `CandidateTopology`; `defaults` says they are a default portfolio, whose
/// dimension-mismatched members are not candidates.
///
/// Returns `{"ranked", "failures", "warnings"}`: each ranked candidate with its scores and
/// its saved `model`, best first, and each failed one with the typed exception of its fit.
#[pyfunction(signature = (
    headers,
    rows,
    formula,
    candidates_json,
    defaults,
    score_kind,
    score_scale,
    config_json,
    latent = None
))]
fn select_topology_table(
    py: Python<'_>,
    headers: Vec<String>,
    rows: PyRef<'_, PyEncodedTable>,
    formula: String,
    candidates_json: &str,
    defaults: bool,
    score_kind: &str,
    score_scale: &str,
    config_json: String,
    latent: Option<String>,
) -> PyResult<Py<PyDict>> {
    use gam_predict::topology_selection::{
        TopologyCandidateSource, TopologySelectionRequest, select_topology,
    };
    rows.require_headers(&headers).map_err(py_value_error)?;
    let dataset = rows.dataset.clone();
    let candidates = serde_json::from_str(candidates_json)
        .map_err(|err| py_value_error(format!("select_topology: invalid candidates: {err}")))?;
    let score_kind =
        gam::solver::TopologySelectionScoreKind::from_name(score_kind).map_err(py_value_error)?;
    let score_scale =
        gam::solver::TopologySelectionScoreScale::from_name(score_scale).map_err(py_value_error)?;
    let source = if defaults {
        TopologyCandidateSource::Defaults
    } else {
        TopologyCandidateSource::Explicit
    };
    let (result, models, errors) = detach_py_result(py, "select_topology_table", move || {
        let selection = select_topology(
            &dataset,
            TopologySelectionRequest {
                formula: &formula,
                candidates,
                source,
                latent: latent.as_deref(),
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
        entry.set_item("model", models.get(&row.name).map(|bytes| PyBytes::new(py, bytes)))?;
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
            .map(|error| workflow_error_to_pyerr(py, error).into_value(py));
        entry.set_item("error", error)?;
        entry.set_item("name", failure.name)?;
        entry.set_item("stage", failure.stage.as_str())?;
        entry.set_item("error_type", failure.error_type)?;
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

/// Rank fitted models on their smoothing-corrected AIC. The ranking is
/// `compare_saved_models`, the same one `gam compare` prints.
#[pyfunction(signature = (fits, names = None))]
fn compare_models(
    py: Python<'_>,
    fits: Vec<Py<PyAny>>,
    names: Option<Vec<String>>,
) -> PyResult<PyObject> {
    let labels = match names {
        Some(names) => {
            if names.len() != fits.len() {
                return Err(PyValueError::new_err(format!(
                    "len(names)={} does not match len(fits)={}",
                    names.len(),
                    fits.len()
                )));
            }
            names
        }
        None => (0..fits.len()).map(|idx| format!("fit_{idx}")).collect(),
    };
    let model_bytes = fits
        .iter()
        .map(|fit| {
            let fit = fit.bind(py);
            if let Ok(bytes) = fit.extract::<Vec<u8>>() {
                return Ok(bytes);
            }
            if fit.hasattr("_model_bytes")? {
                return fit.getattr("_model_bytes")?.extract::<Vec<u8>>();
            }
            Err(PyTypeError::new_err(format!(
                "compare_models: expected a gamfit.Model or its saved bytes; got {}",
                fit.get_type().name()?
            )))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let models = detach_typed_py_result(
        py,
        "compare_models",
        move || {
            model_bytes
                .iter()
                .map(|bytes| load_model_impl(bytes))
                .collect::<Result<Vec<_>, _>>()
        },
        saved_model_error_to_pyerr,
    )?;
    let comparison = detach_py_result(py, "compare_models", move || {
        let named = labels
            .into_iter()
            .zip(models.iter())
            .collect::<Vec<_>>();
        let comparison = compare_saved_models(&named)?;
        serde_json::to_value(comparison)
            .map_err(|err| format!("failed to serialize model comparison: {err}"))
    })?;
    json_value_to_py(py, &comparison)
}

/// The typed Python exception for a response-geometry failure: an unusable request is a
/// `ValueError`, the template fit keeps its workflow class, and the joint REML keeps its
/// engine class with its resume evidence.
fn response_geometry_error_to_pyerr(
    py: Python<'_>,
    error: gam_predict::response_geometry::ResponseGeometryError,
) -> PyErr {
    match error {
        gam_predict::response_geometry::ResponseGeometryError::Invalid(message) => {
            py_value_error(message)
        }
        gam_predict::response_geometry::ResponseGeometryError::Fit(workflow) => {
            workflow_error_to_pyerr(py, workflow)
        }
        gam_predict::response_geometry::ResponseGeometryError::Engine(engine) => {
            estimation_error_to_pyerr(engine)
        }
    }
}

/// Fit a response-geometry GAM (`gam_predict::response_geometry`) and return its saved
/// container.
#[pyfunction(signature = (
    headers,
    rows,
    formula,
    config_json,
    geometry,
    response_columns,
    coordinates = None,
    reference = -1,
    fisher_rao_w = None
))]
fn fit_response_geometry_table<'py>(
    py: Python<'py>,
    headers: Vec<String>,
    rows: PyRef<'py, PyEncodedTable>,
    formula: String,
    config_json: Option<String>,
    geometry: String,
    response_columns: Vec<String>,
    coordinates: Option<String>,
    reference: isize,
    fisher_rao_w: Option<PyReadonlyArrayDyn<'py, f64>>,
) -> PyResult<Py<PyBytes>> {
    rows.require_headers(&headers).map_err(py_value_error)?;
    let dataset = rows.dataset.clone();
    let request = gam_predict::response_geometry::ResponseGeometryRequest {
        geometry,
        response_columns,
        coordinates,
        reference,
        fisher_rao_w: fisher_rao_w.as_ref().map(|w| w.as_array().to_owned()),
    };
    let bytes = detach_typed_py_result(
        py,
        "fit_response_geometry_table",
        move || {
            let model = gam_predict::response_geometry::fit_response_geometry(
                &dataset,
                &formula,
                &request,
                config_json.as_deref(),
            )?;
            model
                .to_saved_bytes()
                .map_err(gam_predict::response_geometry::ResponseGeometryError::Invalid)
        },
        response_geometry_error_to_pyerr,
    )?;
    Ok(PyBytes::new(py, &bytes).unbind())
}

fn load_response_geometry_model(
    model_bytes: &[u8],
) -> PyResult<gam_predict::response_geometry::ResponseGeometryModel> {
    gam_predict::response_geometry::ResponseGeometryModel::from_saved_bytes(model_bytes)
        .map_err(py_value_error)
}

/// `(response, tangent)` of a saved response-geometry model at the rows of a table,
/// projected onto its template's schema first.
#[pyfunction]
fn response_geometry_predict_table<'py>(
    py: Python<'py>,
    model_bytes: Vec<u8>,
    headers: Vec<String>,
    rows: PyRef<'py, PyEncodedTable>,
) -> PyResult<(Py<PyArray2<f64>>, Py<PyArray2<f64>>)> {
    rows.require_headers(&headers).map_err(py_value_error)?;
    let model = load_response_geometry_model(&model_bytes)?;
    let source = rows.dataset.clone();
    let (response, tangent) = detach_predict_result(py, "response_geometry_predict_table", move || {
        let dataset = dataset_with_model_schema_from_encoded(model.template(), &source)?;
        Ok(model.predict(dataset)?)
    })?;
    Ok((response.into_pyarray(py).unbind(), tangent.into_pyarray(py).unbind()))
}

/// The summary of a saved response-geometry model.
#[pyfunction]
fn response_geometry_summary(py: Python<'_>, model_bytes: Vec<u8>) -> PyResult<PyObject> {
    let model = load_response_geometry_model(&model_bytes)?;
    let summary = model.summary().map_err(py_value_error)?;
    json_value_to_py(py, &summary)
}

/// The fields a saved response-geometry model exposes: geometry, response columns, chart,
/// base point, tangent dimension, training table kind and curvature estimand.
#[pyfunction]
fn response_geometry_model_fields(py: Python<'_>, model_bytes: Vec<u8>) -> PyResult<PyObject> {
    let model = load_response_geometry_model(&model_bytes)?;
    let fields = serde_json::json!({
        "response_geometry": model.response_geometry,
        "response_columns": model.response_columns,
        "base_point": model.base_point.to_vec(),
        "coordinates": model.coordinates,
        "reference": model.reference,
        "training_table_kind": model.training_table_kind,
        "tangent_dimension": model.tangent_dimension(),
        "curvature": model.curvature,
    });
    json_value_to_py(py, &fields)
}

/// Read a position fit's `knots_or_centers`: `None`, an integer basis size, or
/// an explicit float64 vector. [`resolve_basis_locations_1d`] owns all three.
fn position_basis_locations_arg(
    value: Option<&Bound<'_, PyAny>>,
) -> PyResult<PositionBasisLocations> {
    let Some(value) = value else {
        return Ok(PositionBasisLocations::Default);
    };
    if value.is_instance_of::<PyInt>() && !value.is_instance_of::<PyBool>() {
        let count: i64 = value.extract()?;
        let count = usize::try_from(count).map_err(|_| {
            py_value_error(format!(
                "knots_or_centers: an integer basis size must be non-negative, got {count}"
            ))
        })?;
        return Ok(PositionBasisLocations::Count(count));
    }
    if let Ok(given) = value.extract::<PyReadonlyArray1<'_, f64>>() {
        return Ok(PositionBasisLocations::Given(given.as_array().to_owned()));
    }
    let given: Vec<f64> = value.extract().map_err(|_| {
        PyTypeError::new_err(
            "knots_or_centers must be None, an integer basis size, or a 1-D float vector",
        )
    })?;
    Ok(PositionBasisLocations::Given(Array1::from_vec(given)))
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
