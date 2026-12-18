//! Arguments from Python and results to Python.

use crate::errors::{
    category_error, detach_typed_py_result, py_value_error, workflow_error_to_pyerr,
};
use crate::PyObject;
use gam::ErrorCategory;
use gam::families::fit_orchestration::WorkflowError;
use ndarray::{Array, Array1, Array2, Array3, ArrayD, Axis, Dimension, Ix0};
use numpy::{PyArrayDyn, PyArrayMethods};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use serde::Serialize;

/// Real numbers in anything that `numpy.asarray` reads: an array of any numeric
/// type, a nested sequence, a data frame, a tensor.
///
/// The caller names the argument when it takes the numbers out as a vector, a
/// matrix or a tensor, so that a refusal can say which argument it is about.
pub(crate) struct Numbers(ArrayD<f64>);

impl<'a, 'py> FromPyObject<'a, 'py> for Numbers {
    type Error = PyErr;

    fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let numpy = value.py().import("numpy")?;
        let array = numpy.call_method1("asarray", (value,))?;
        let dtype = array.getattr("dtype")?;
        if !matches!(
            dtype.getattr("kind")?.extract::<char>()?,
            'b' | 'i' | 'u' | 'f'
        ) {
            return Err(PyTypeError::new_err(format!(
                "expected real numbers, got an array of dtype {dtype}"
            )));
        }
        let array = numpy
            .call_method1("asarray", (array, "float64", "C"))?
            .cast_into::<PyArrayDyn<f64>>()?;
        Ok(Self(array.readonly().as_array().to_owned()))
    }
}

impl Numbers {
    pub(crate) fn array(self) -> ArrayD<f64> {
        self.0
    }

    /// A single number, as a vector of one.
    pub(crate) fn number(self, name: &str) -> PyResult<Array1<f64>> {
        Ok(self.shaped::<Ix0>(name, "a number")?.insert_axis(Axis(0)))
    }

    pub(crate) fn vector(self, name: &str) -> PyResult<Array1<f64>> {
        self.shaped(name, "a vector")
    }

    /// A vector is a matrix of one column.
    pub(crate) fn matrix(self, name: &str) -> PyResult<Array2<f64>> {
        let columns = match self.0.ndim() {
            1 => Self(self.0.insert_axis(Axis(1))),
            _ => self,
        };
        columns.shaped(name, "a matrix or a vector")
    }

    /// A vector is one row; the second result says whether it was one.
    pub(crate) fn rows(self, name: &str) -> PyResult<(Array2<f64>, bool)> {
        let single = self.0.ndim() == 1;
        let rows = if single {
            Self(self.0.insert_axis(Axis(0)))
        } else {
            self
        };
        Ok((rows.shaped(name, "a matrix or a vector")?, single))
    }

    pub(crate) fn tensor(self, name: &str) -> PyResult<Array3<f64>> {
        self.shaped(name, "an array with three axes")
    }

    /// A vector of counts or positions.
    pub(crate) fn whole(self, name: &str) -> PyResult<Vec<usize>> {
        self.vector(name)?
            .iter()
            .enumerate()
            .map(|(index, &value)| {
                if value >= 0.0 && value.fract() == 0.0 && value < (1_u64 << 53) as f64 {
                    Ok(value as usize)
                } else {
                    Err(py_value_error(format!(
                        "{name}[{index}] must be a whole number of at least 0; got {value}"
                    )))
                }
            })
            .collect()
    }

    fn shaped<D: Dimension>(self, name: &str, expected: &str) -> PyResult<Array<f64, D>> {
        let shape = self.0.shape().to_vec();
        if let Some((index, value)) = self
            .0
            .indexed_iter()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(py_value_error(format!(
                "{name}{:?} must be finite; got {value}",
                index.slice()
            )));
        }
        let array = self.0.into_dimensionality::<D>().map_err(|_| {
            py_value_error(format!(
                "{name} must be {expected}; got an array of shape {shape:?}"
            ))
        })?;
        if array.is_empty() {
            return Err(py_value_error(format!(
                "{name} cannot be empty; got an array of shape {shape:?}"
            )));
        }
        Ok(array)
    }
}

/// `value` in Python: dicts, lists, numbers and strings. NaN is `None`.
pub(crate) fn json_to_py(py: Python<'_>, value: &impl Serialize) -> PyResult<PyObject> {
    let text = serde_json::to_string(value).map_err(|error| {
        category_error(ErrorCategory::Internal, format!("a result could not be written: {error}"))
    })?;
    Ok(py.import("json")?.call_method1("loads", (text,))?.unbind())
}

/// `work` without the GIL, and its result as [`json_to_py`] gives it.
pub(crate) fn detach_to_py<T: Serialize + Send>(
    py: Python<'_>,
    context: &'static str,
    work: impl FnOnce() -> Result<T, WorkflowError> + Send,
) -> PyResult<PyObject> {
    json_to_py(py, &detach_typed_py_result(py, context, work, workflow_error_to_pyerr)?)
}
