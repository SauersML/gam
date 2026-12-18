//! A table from Python, encoded once, and its rows as a fitted model reads them.

use crate::errors::{
    DetachOnPool, data_error_to_pyerr, detach_typed_py_result, py_value_error,
    workflow_error_to_pyerr,
};
use crate::PyObject;
use crate::saved_model::PyFittedModel;
use gam::data::{ColumnKindTag, EncodedDataset, SchemaColumn, canonical_level_bits};
use gam::families::fit_orchestration::{FitFailure, WorkflowError};
use gam::inference::model::FittedModel;
use gam_inference::predict::model_frame::{
    project_columns_to_model_schema, project_labelled_to_model_schema,
    project_observed_to_model_schema, project_to_model_schema,
};
use ndarray::{ArrayView1, s};
use numpy::PyReadonlyArray1;
use pyo3::IntoPyObjectExt;
use pyo3::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyEncodedTable>()?;
    module.add_function(wrap_pyfunction!(encoded_table_from_columns, module)?)?;
    module.add_function(wrap_pyfunction!(encoded_table_from_arrow, module)?)?;
    module.add_function(wrap_pyfunction!(table_issues, module)?)?;
    Ok(())
}

/// The typed table that every entry point with named columns takes from Python.
#[pyclass(module = "gamfit._rust", name = "_EncodedTable", frozen, skip_from_py_object)]
#[derive(Clone)]
pub(crate) struct PyEncodedTable {
    pub(crate) dataset: EncodedDataset,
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

impl PyEncodedTable {
    /// These rows in the model's training schema, by the projection that `gam predict`
    /// applies to a Parquet file.
    pub(crate) fn for_model(
        &self,
        py: Python<'_>,
        model: &FittedModel,
    ) -> PyResult<EncodedDataset> {
        py.detach_on_pool(|| project_to_model_schema(model, &self.dataset))
            .map_err(workflow_error_to_pyerr)
    }

    /// These rows as training data: with the response or the event, and the prior weights.
    pub(crate) fn training_rows(&self, py: Python<'_>, model: &FittedModel) -> PyResult<EncodedDataset> {
        py.detach_on_pool(|| project_observed_to_model_schema(model, &self.dataset))
            .map_err(workflow_error_to_pyerr)
    }

    /// These rows with the response, for a call that reads no prior weights.
    pub(crate) fn labelled_rows(&self, py: Python<'_>, model: &FittedModel) -> PyResult<EncodedDataset> {
        py.detach_on_pool(|| project_labelled_to_model_schema(model, &self.dataset))
            .map_err(workflow_error_to_pyerr)
    }

    /// The first row as the model codes it, by column. It may lack columns of the model.
    pub(crate) fn first_row(&self, model: &FittedModel) -> Result<BTreeMap<String, f64>, WorkflowError> {
        let table = &self.dataset;
        let mut columns = model.prediction_required_columns().map_err(FitFailure::input)?;
        columns.retain(|name| table.headers.contains(name));
        let values = table.values.slice(s![..table.values.nrows().min(1), ..]).to_owned();
        let first = EncodedDataset::new(table.schema.columns.clone(), values);
        let row = project_columns_to_model_schema(model, &first, &columns)?;
        // A table without rows leaves the vector empty, and so the map.
        Ok(row.headers.into_iter().zip(row.values.iter().copied()).collect())
    }
}

/// One table column crossing the Python boundary, in the layout its source
/// declared. The Python adapter only reads that declaration (a NumPy dtype, a
/// categorical dtype); every decision about what the values mean is made in
/// gam-data.
#[derive(FromPyObject)]
enum PyTableColumn<'py> {
    /// Numbers of any type but a whole one, and truth values, as `float64`.
    Numeric(PyReadonlyArray1<'py, f64>),
    /// Whole numbers. An ID above 2^53 is another one as `float64`.
    Signed(PyReadonlyArray1<'py, i64>),
    Unsigned(PyReadonlyArray1<'py, u64>),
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

/// The name of a number as a level, as the Arrow reader writes it: 3 and 3.0 are one level.
fn level_of(number: f64) -> String {
    // Adding zero turns -0 into 0.
    (number + 0.0).to_string()
}

/// A column of numbers, or of the levels they name. `key` tells levels apart; a cell without one
/// is missing.
fn encode_numbers<T: Copy>(
    name: &str,
    values: ArrayView1<'_, T>,
    is_factor: bool,
    number: impl Fn(T) -> f64,
    key: impl Fn(T) -> Option<u64>,
    level: impl Fn(T) -> String,
) -> Result<(SchemaColumn, Vec<f64>), gam::data::DataError> {
    if !is_factor {
        let values: Vec<f64> = values.iter().map(|&value| number(value)).collect();
        let kind = gam::data::infer_numeric_column_kind(values.iter().copied());
        return Ok((SchemaColumn { name: name.to_string(), kind, levels: Vec::new() }, values));
    }
    let mut levels = Vec::new();
    let mut code_of = HashMap::new();
    let codes: Vec<i64> = values
        .iter()
        .map(|&value| {
            key(value).map_or(-1, |key| {
                *code_of.entry(key).or_insert_with(|| {
                    levels.push(level(value));
                    levels.len() as i64 - 1
                })
            })
        })
        .collect();
    gam::data::encode_categorical_codes(name, &codes, &levels)
}

fn encode_py_table_column(
    name: &str,
    column: &PyTableColumn<'_>,
    is_factor: bool,
) -> Result<(SchemaColumn, Vec<f64>), gam::data::DataError> {
    match column {
        PyTableColumn::Numeric(values) => {
            let key = |value: f64| value.is_finite().then(|| canonical_level_bits(value));
            encode_numbers(name, values.as_array(), is_factor, |value| value, key, level_of)
        }
        PyTableColumn::Signed(values) => {
            let key = |value: i64| Some(value as u64);
            let number = |value: i64| value as f64;
            encode_numbers(name, values.as_array(), is_factor, number, key, |v| v.to_string())
        }
        PyTableColumn::Unsigned(values) => {
            let number = |value: u64| value as f64;
            encode_numbers(name, values.as_array(), is_factor, number, Some, |v| v.to_string())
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
            use gam::data::UntypedCell::{Missing, Number};
            if is_factor && cells.iter().all(|cell| matches!(cell, Missing | Number(_))) {
                let levels = objects
                    .iter()
                    .zip(&cells)
                    .map(|(object, cell)| match cell {
                        // A whole number writes its own digits, however long.
                        Number(value) if value.is_finite() => object
                            .call_method0("__index__")
                            .map_or_else(|_| Ok(level_of(*value)), |whole| py_display_text(&whole))
                            .map(Some),
                        _ => Ok(None),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let levels: Vec<_> = levels.iter().map(Option::as_deref).collect();
                return gam::data::encode_optional_categorical_column(name, &levels);
            }
            gam::data::encode_untyped_column(name, &cells, |row| py_display_text(&objects[row]))
        }
    }
}

/// The table of columns in their declared layouts: vectors of numbers and categorical codes cross
/// without Python objects, and the cells of an untyped column are classified one by one here. The
/// columns in `factors` are read as factors although they may hold numbers.
#[pyfunction]
fn encoded_table_from_columns(
    columns: Vec<(String, PyTableColumn<'_>)>,
    factors: Vec<String>,
) -> PyResult<PyEncodedTable> {
    columns
        .iter()
        .map(|(name, column)| encode_py_table_column(name, column, factors.contains(name)))
        .collect::<Result<Vec<_>, _>>()
        .and_then(EncodedDataset::from_columns)
        .map(|dataset| PyEncodedTable { dataset })
        .map_err(data_error_to_pyerr)
}

/// Import a Polars/PyArrow provider through the Arrow C Stream
/// PyCapsule protocol. The producer owns its buffers until arrow-rs consumes
/// the stream; numeric primitives are read directly, and only string columns
/// and the numbers of a column in `factors` allocate level labels.
#[pyfunction]
fn encoded_table_from_arrow(
    headers: Vec<String>,
    source: &Bound<'_, PyAny>,
    factors: Vec<String>,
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
    let factors = factors.iter().map(String::as_str).collect();
    let dataset = gam::data::encode_arrow_table(&mut reader, headers, &factors)
        .map_err(data_error_to_pyerr)?;
    Ok(PyEncodedTable { dataset })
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
        move || gam_inference::predict::model_frame::frame_issues(&model, dataset),
        workflow_error_to_pyerr,
    )?;
    Ok(issues
        .into_iter()
        .map(|issue| (issue.kind.to_string(), issue.message, issue.column))
        .collect())
}
