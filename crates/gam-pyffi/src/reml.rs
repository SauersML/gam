//! Gaussian REML on given designs.

use crate::*;
use gam::families::latent_outer::{
    AuxPrior, LatentGaussianReml, LatentOptimizeError, LatentSpace,
};
use gam::geometry::RiemannianTrustRegion;
use gam::terms::latent::{AuxPriorFamily, ValidatedDimSelectionPrecisions};

/// See `gamfit.reml.gaussian_reml_optimize_latent`.
#[pyfunction(signature = (
    y,
    centers,
    t = None,
    m = 2,
    manifold = "euclidean",
    weights = None,
    init_lambda = None,
    aux_u = None,
    aux_family = "ridge",
    aux_strength = None,
    dim_selection_log_precision = None,
    max_iter = 200,
    grad_tol = 1.0e-8,
    stationarity_reference = None,
))]
pub(crate) fn gaussian_reml_optimize_latent<'py>(
    py: Python<'py>,
    y: PyReadonlyArray2<'py, f64>,
    centers: PyReadonlyArray2<'py, f64>,
    t: Option<PyReadonlyArray2<'py, f64>>,
    m: usize,
    manifold: &str,
    weights: Option<PyReadonlyArray1<'py, f64>>,
    init_lambda: Option<f64>,
    aux_u: Option<PyReadonlyArray2<'py, f64>>,
    aux_family: &str,
    aux_strength: Option<f64>,
    dim_selection_log_precision: Option<PyReadonlyArray1<'py, f64>>,
    max_iter: usize,
    grad_tol: f64,
    stationarity_reference: Option<f64>,
) -> PyResult<Py<PyDict>> {
    if !(grad_tol.is_finite() && grad_tol > 0.0) {
        return Err(py_value_error(format!(
            "grad_tol must be finite and positive; got {grad_tol}"
        )));
    }
    let (y, centers) = (y.as_array().to_owned(), centers.as_array().to_owned());
    let dim = centers.ncols();
    let space = LatentSpace::from_name(manifold, dim).map_err(estimation_error_to_pyerr)?;
    let family = AuxPriorFamily::from_name(aux_family).map_err(py_value_error)?;
    let weights = weights.map(|weights| weights.as_array().to_owned());
    let aux = aux_u.map(|u| AuxPrior {
        u: u.as_array().to_owned(),
        family,
        strength: aux_strength,
    });
    let dim_selection = dim_selection_log_precision
        .map(|log| ValidatedDimSelectionPrecisions::new(log.as_array(), dim))
        .transpose()
        .map_err(py_value_error)?;
    let start = t.map(|t| t.as_array().to_owned());
    let trust_region = RiemannianTrustRegion {
        max_iter,
        grad_tol,
        ..RiemannianTrustRegion::default()
    };
    let outcome = py.detach_on_pool(move || {
        let mut problem = LatentGaussianReml::new(y, centers, m, space)?;
        problem.weights = weights;
        problem.init_lambda = init_lambda;
        problem.aux = aux;
        problem.dim_selection = dim_selection;
        problem.optimize(start, &trust_region, stationarity_reference)
    });
    let optimum = match outcome {
        Ok(optimum) => optimum,
        Err(LatentOptimizeError::Estimation(error)) => {
            return Err(estimation_error_to_pyerr(error));
        }
        Err(LatentOptimizeError::NotStationary {
            stationarity,
            reml_score,
            checkpoint,
        }) => {
            let error = RemlConvergenceError::new_err(format!(
                "the latent is not stationary: its scaled gradient is {:.6e} after {} of {max_iter} \
                 iterations, above grad_tol {:.6e}. There is no fit away from a stationary point; \
                 go on from this exception's `checkpoint_t` and `grad_t_norm_init`, passed as `t` \
                 and `stationarity_reference`, or raise grad_tol",
                stationarity.scaled, stationarity.iterations, stationarity.tolerance,
            ));
            let value = error.value(py);
            value.setattr("grad_t_norm", stationarity.gradient_norm)?;
            value.setattr("grad_t_norm_init", stationarity.reference)?;
            value.setattr("grad_t_norm_scaled", stationarity.scaled)?;
            value.setattr("reml_score", reml_score)?;
            value.setattr("checkpoint_t", checkpoint.into_pyarray(py))?;
            return Err(error);
        }
    };
    let out = PyDict::new(py);
    set_ok_gaussian_reml_items(py, &out, optimum.fit)?;
    out.set_item("t", optimum.t.into_pyarray(py))?;
    if let Some(strength) = optimum.aux_strength {
        out.set_item("aux_strength", strength.mu)?;
    }
    out.set_item("grad_t_norm", optimum.stationarity.gradient_norm)?;
    out.set_item("grad_t_norm_init", optimum.stationarity.reference)?;
    out.set_item("grad_t_norm_scaled", optimum.stationarity.scaled)?;
    Ok(out.unbind())
}
