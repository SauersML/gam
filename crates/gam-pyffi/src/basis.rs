//! Bases evaluated outside a fit.

use crate::*;
use gam::terms::basis::{BasisError, FixedDuchonBasis};
use ndarray::ArrayD;
use numpy::PyArrayDyn;

/// The Duchon basis on `centers`, `(K, d)`, at `points`, `(n, d)`: the design, `(n, columns)`, or
/// its derivatives of `order` 1 or 2, which have one more axis of length `d` per order. `periods`
/// has one entry per axis, the length of a closed axis or `None` for an open one.
#[pyfunction(signature = (points, centers, order, m = 2, periods = None, length_scale = None, power = None))]
pub(crate) fn duchon_basis<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    centers: PyReadonlyArray2<'py, f64>,
    order: usize,
    m: usize,
    periods: Option<Vec<Option<f64>>>,
    length_scale: Option<f64>,
    power: Option<f64>,
) -> PyResult<Py<PyArrayDyn<f64>>> {
    let (points, centers) = (points.as_array(), centers.as_array());
    let periods = periods.unwrap_or_else(|| vec![None; centers.ncols()]);
    let design = py
        .detach_on_pool(move || -> Result<ArrayD<f64>, BasisError> {
            let basis = FixedDuchonBasis::new(centers, m, &periods, length_scale, power)?;
            Ok(match order {
                0 => basis.design(points)?.into_dyn(),
                1 => basis.jacobian(points)?.into_dyn(),
                2 => basis.hessian(points)?.into_dyn(),
                _ => {
                    return Err(BasisError::InvalidInput(format!(
                        "a Duchon basis has derivatives up to the second order, not {order}"
                    )));
                }
            })
        })
        .map_err(basis_error_to_pyerr)?;
    Ok(design.into_pyarray(py).unbind())
}

/// The penalty of [`duchon_basis`] on the same columns.
#[pyfunction(signature = (centers, m = 2, periods = None, length_scale = None, power = None))]
pub(crate) fn duchon_penalty<'py>(
    py: Python<'py>,
    centers: PyReadonlyArray2<'py, f64>,
    m: usize,
    periods: Option<Vec<Option<f64>>>,
    length_scale: Option<f64>,
    power: Option<f64>,
) -> PyResult<Py<PyArray2<f64>>> {
    let centers = centers.as_array();
    let periods = periods.unwrap_or_else(|| vec![None; centers.ncols()]);
    let penalty = py
        .detach_on_pool(move || {
            FixedDuchonBasis::new(centers, m, &periods, length_scale, power)?.penalty()
        })
        .map_err(basis_error_to_pyerr)?;
    Ok(penalty.into_pyarray(py).unbind())
}
