//! The basis of a smooth outside a fit.

use crate::*;
use gam::terms::basis::FixedBasis;
use gam::terms::smooth_descriptor::SmoothDescriptor;

/// See `gamfit.smooth.Smooth`.
#[pyclass(module = "gamfit._rust", name = "_FixedBasis", frozen)]
pub(crate) struct PyFixedBasis(FixedBasis);

#[pymethods]
impl PyFixedBasis {
    #[new]
    fn new(py: Python<'_>, smooth_json: &str) -> PyResult<Self> {
        let smooth: SmoothDescriptor = serde_json::from_str(smooth_json)
            .map_err(|error| py_value_error(format!("not the settings of a smooth: {error}")))?;
        let basis = py.detach_on_pool(move || smooth.fixed());
        basis.map(Self).map_err(|error| estimation_error_to_pyerr(error.into()))
    }

    #[getter]
    fn columns(&self) -> usize {
        self.0.columns()
    }

    /// The derivatives of one `order` at the rows of `points`, `(rows, columns, dim^order)`.
    fn partials<'py>(
        &self,
        py: Python<'py>,
        points: PyReadonlyArray2<'py, f64>,
        order: usize,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let points = points.as_array();
        let partials = py.detach_on_pool(move || self.0.partials(points, order));
        Ok(partials.map_err(|error| estimation_error_to_pyerr(error.into()))?.into_pyarray(py))
    }

    fn penalty<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let penalty = py.detach_on_pool(|| self.0.penalty());
        Ok(penalty.map_err(|error| estimation_error_to_pyerr(error.into()))?.into_pyarray(py))
    }
}
