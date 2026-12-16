//! The maps of a Riemannian manifold.

use crate::errors::{DataError, DetachOnPool, py_value_error};
use gam::geometry::{GeometryResult, ManifoldSpec, RiemannianManifold};
use ndarray::{Array1, Array2, Array3, ArrayView1, ArrayView2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray2};
use pyo3::prelude::*;

/// See `gamfit.manifolds.Manifold`. Points and velocities are rows.
#[pyclass(module = "gamfit._rust", name = "_Manifold", frozen)]
pub(crate) struct PyManifold(Box<dyn RiemannianManifold>);

impl PyManifold {
    /// One result per row of `arrays`, which are points or velocities.
    fn each_row<const N: usize, T: Send>(
        &self,
        py: Python<'_>,
        arrays: [ArrayView2<'_, f64>; N],
        map: impl Fn([ArrayView1<'_, f64>; N]) -> GeometryResult<T> + Sync,
    ) -> PyResult<Vec<T>> {
        let shape = (arrays[0].nrows(), self.0.ambient_dim());
        if let Some(array) = arrays.iter().find(|array| array.dim() != shape) {
            return Err(py_value_error(format!(
                "expected {} rows of {} coordinates, got {} rows of {}",
                shape.0,
                shape.1,
                array.nrows(),
                array.ncols()
            )));
        }
        if arrays.iter().flatten().any(|value| !value.is_finite()) {
            return Err(py_value_error(
                "a coordinate of a point or a velocity is NaN or infinity".to_string(),
            ));
        }
        let row = |i| map(arrays.each_ref().map(|array| array.row(i)));
        py.detach_on_pool(|| (0..shape.0).map(row).collect::<GeometryResult<Vec<T>>>())
            .map_err(|error| DataError::new_err(error.to_string()))
    }

    /// The rows as one array.
    fn stacked<'py>(&self, py: Python<'py>, rows: Vec<Array1<f64>>) -> Bound<'py, PyArray2<f64>> {
        let mut out = Array2::zeros((rows.len(), self.0.ambient_dim()));
        for (mut row, value) in out.rows_mut().into_iter().zip(&rows) {
            row.assign(value);
        }
        out.into_pyarray(py)
    }
}

#[pymethods]
impl PyManifold {
    #[new]
    fn new(manifold_json: &str) -> PyResult<Self> {
        let spec: ManifoldSpec = serde_json::from_str(manifold_json)
            .map_err(|error| py_value_error(format!("not a manifold: {error}")))?;
        spec.build().map(Self).map_err(|error| DataError::new_err(error.to_string()))
    }

    #[getter]
    fn dimension(&self) -> usize {
        self.0.dim()
    }

    #[getter]
    fn ambient_dimension(&self) -> usize {
        self.0.ambient_dim()
    }

    fn exp<'py>(
        &self,
        py: Python<'py>,
        points: PyReadonlyArray2<'py, f64>,
        velocities: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let arrays = [points.as_array(), velocities.as_array()];
        let ends = self.each_row(py, arrays, |[p, v]| self.0.exp_map(p, v))?;
        Ok(self.stacked(py, ends))
    }

    /// The gradients with respect to the points and to the velocities, for the gradient
    /// `cotangents` with respect to the result of `exp`.
    fn exp_vjp<'py>(
        &self,
        py: Python<'py>,
        points: PyReadonlyArray2<'py, f64>,
        velocities: PyReadonlyArray2<'py, f64>,
        cotangents: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
        let arrays = [points.as_array(), velocities.as_array(), cotangents.as_array()];
        let pairs = self.each_row(py, arrays, |[p, v, g]| self.0.exp_map_vjp(p, v, g))?;
        let (of_points, of_velocities) = pairs.into_iter().unzip();
        Ok((self.stacked(py, of_points), self.stacked(py, of_velocities)))
    }

    fn log<'py>(
        &self,
        py: Python<'py>,
        starts: PyReadonlyArray2<'py, f64>,
        ends: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let arrays = [starts.as_array(), ends.as_array()];
        let velocities = self.each_row(py, arrays, |[p, q]| self.0.log_map(p, q))?;
        Ok(self.stacked(py, velocities))
    }

    fn distance<'py>(
        &self,
        py: Python<'py>,
        starts: PyReadonlyArray2<'py, f64>,
        ends: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let arrays = [starts.as_array(), ends.as_array()];
        let lengths = self.each_row(py, arrays, |[p, q]| self.0.distance(p, q))?;
        Ok(Array1::from(lengths).into_pyarray(py))
    }

    fn metric<'py>(
        &self,
        py: Python<'py>,
        points: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let metrics = self.each_row(py, [points.as_array()], |[p]| self.0.metric_tensor(p))?;
        let width = self.0.ambient_dim();
        let mut out = Array3::zeros((metrics.len(), width, width));
        for (mut at, metric) in out.outer_iter_mut().zip(&metrics) {
            at.assign(metric);
        }
        Ok(out.into_pyarray(py))
    }
}
