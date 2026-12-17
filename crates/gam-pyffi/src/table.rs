//! A table from Python, encoded once, and its rows as a fitted model reads them.

use crate::errors::{
    DetachOnPool, data_error_to_pyerr, detach_typed_py_result, frame_error_to_pyerr, py_value_error,
};
use crate::PyObject;
use crate::saved_model::PyFittedModel;
use gam::data::{ColumnKindTag, EncodedDataset, SchemaColumn};
use gam::inference::model::FittedModel;
use gam_predict::model_frame::{
    ModelFrameError, project_columns_to_model_schema, project_labelled_to_model_schema,
    project_observed_to_model_schema, project_to_model_schema,
};
use ndarray::s;
use numpy::PyReadonlyArray1;
use pyo3::IntoPyObjectExt;
use pyo3::prelude::*;
use std::collections::BTreeMap;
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
            .map_err(frame_error_to_pyerr)
    }

    /// These rows as training data: with the response or the event, and the prior weights.
    pub(crate) fn training_rows(&self, py: Python<'_>, model: &FittedModel) -> PyResult<EncodedDataset> {
        py.detach_on_pool(|| project_observed_to_model_schema(model, &self.dataset))
            .map_err(frame_error_to_pyerr)
    }

    /// These rows with the response, for a call that reads no prior weights.
    pub(crate) fn labelled_rows(&self, py: Python<'_>, model: &FittedModel) -> PyResult<EncodedDataset> {
        py.detach_on_pool(|| project_labelled_to_model_schema(model, &self.dataset))
            .map_err(frame_error_to_pyerr)
    }

    /// The first row as the model codes it, by column. It may lack columns of the model.
    pub(crate) fn first_row(&self, model: &FittedModel) -> Result<BTreeMap<String, f64>, ModelFrameError> {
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
