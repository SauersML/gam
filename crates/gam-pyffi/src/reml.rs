//! Gaussian REML on given designs.
//!
//! Every fit returns a dictionary of its values. Those with a gradient also
//! return, under `"state"`, an object that keeps the inputs and the accepted
//! fit; its `backward` maps gradients of the outputs to gradients of the inputs.

use crate::*;
use gam::families::latent_outer::{
    AuxPrior, LatentGaussianReml, LatentOptimizeError, LatentSpace,
};
use gam::geometry::RiemannianTrustRegion;
use gam::linalg::utils::{
    gaussian_weighted_ridge as weighted_ridge, gaussian_weighted_ridge_batch as weighted_ridge_batch,
};
use gam::solver::constrained_gaussian_reml::{
    ConstrainedGaussianRemlBackwardProblem, ConstrainedGaussianRemlForwardProblem,
    ConstrainedGaussianRemlForwardResult, constrained_gaussian_reml_backward,
    constrained_gaussian_reml_forward,
};
use gam::solver::gaussian_reml::{
    GaussianRemlBackwardResult, GaussianRemlMultiResult,
    gaussian_reml_blocks_orthogonal_shared_scale, gaussian_reml_fit_blocks_backward_analytic,
    gaussian_reml_fit_blocks_exact, gaussian_reml_multi_closed_form_backward,
};
use gam::solver::pirls::LinearInequalityConstraints;
use gam::solver::segmented_gaussian_reml::{Gate, SegmentCotangents, SegmentedGaussianReml};
use gam::terms::latent::{AuxPriorFamily, ValidatedDimSelectionPrecisions};
use numpy::ToPyArray;

fn optional_vector(values: Option<Numbers>, name: &str) -> PyResult<Option<Array1<f64>>> {
    values.map(|values| values.vector(name)).transpose()
}

fn optional_matrix(values: Option<Numbers>, name: &str) -> PyResult<Option<Array2<f64>>> {
    values.map(|values| values.matrix(name)).transpose()
}

fn matrices(blocks: Vec<Numbers>, name: &str) -> PyResult<Vec<Array2<f64>>> {
    blocks
        .into_iter()
        .enumerate()
        .map(|(index, block)| block.matrix(&format!("{name}[{index}]")))
        .collect()
}

/// The response of a fit that takes one column.
fn one_column(y: Numbers) -> PyResult<Array2<f64>> {
    let y = y.matrix("y")?;
    match y.ncols() {
        1 => Ok(y),
        columns => Err(py_value_error(format!(
            "y must have one column for this fit; got {columns}"
        ))),
    }
}

/// See `gamfit.reml.gaussian_weighted_ridge`.
#[pyfunction]
pub(crate) fn gaussian_weighted_ridge<'py>(
    py: Python<'py>,
    x: Numbers,
    y: Numbers,
    penalty: Numbers,
    weights: Numbers,
    ridge_lambda: f64,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let (coefficients, fitted) = weighted_ridge(
        x.matrix("x")?.view(),
        y.matrix("y")?.view(),
        penalty.matrix("penalty")?.view(),
        weights.vector("weights")?.view(),
        ridge_lambda,
    )
    .map_err(py_value_error)?;
    Ok((coefficients.into_pyarray(py), fitted.into_pyarray(py)))
}

/// See `gamfit.reml.gaussian_weighted_ridge_batch`.
#[pyfunction(signature = (x, y, penalty, weights, ridge_lambda, row_counts = None))]
pub(crate) fn gaussian_weighted_ridge_batch<'py>(
    py: Python<'py>,
    x: Numbers,
    y: Numbers,
    penalty: Numbers,
    weights: Numbers,
    ridge_lambda: f64,
    row_counts: Option<Numbers>,
) -> PyResult<(Bound<'py, PyArray3<f64>>, Bound<'py, PyArray3<f64>>)> {
    let row_counts = row_counts
        .map(|counts| counts.whole("row_counts"))
        .transpose()?
        .map(Array1::from);
    let (coefficients, fitted) = weighted_ridge_batch(
        x.tensor("x")?.view(),
        y.tensor("y")?.view(),
        penalty.matrix("penalty")?.view(),
        weights.matrix("weights")?.view(),
        ridge_lambda,
        row_counts.as_ref().map(|counts| counts.view()),
    )
    .map_err(py_value_error)?;
    Ok((coefficients.into_pyarray(py), fitted.into_pyarray(py)))
}

fn set_fit_items(out: &Bound<'_, PyDict>, fit: &GaussianRemlMultiResult) -> PyResult<()> {
    let py = out.py();
    out.set_item("lambda", fit.lambda)?;
    out.set_item("coefficients", fit.coefficients.to_pyarray(py))?;
    out.set_item("fitted", fit.fitted.to_pyarray(py))?;
    out.set_item("sigma2", fit.sigma2.to_pyarray(py))?;
    out.set_item("reml_score", fit.reml_score)?;
    out.set_item("edf", fit.edf)
}

fn segmented(
    x: Array2<f64>,
    y: Array2<f64>,
    penalty: Numbers,
    weights: Option<Numbers>,
    by: Option<Numbers>,
    by_start_col: usize,
    row_offsets: Vec<usize>,
) -> PyResult<SegmentedGaussianReml> {
    let gate = optional_vector(by, "by")?.map(|values| Gate {
        values,
        first_column: by_start_col,
    });
    SegmentedGaussianReml::new(
        x,
        y,
        penalty.matrix("penalty")?,
        optional_vector(weights, "weights")?,
        gate,
        row_offsets,
    )
    .map_err(estimation_error_to_pyerr)
}

/// See `gamfit.reml.gaussian_reml_fit`.
#[pyfunction(signature = (x, y, penalty, weights = None, by = None, by_start_col = 0))]
pub(crate) fn gaussian_reml_fit<'py>(
    py: Python<'py>,
    x: Numbers,
    y: Numbers,
    penalty: Numbers,
    weights: Option<Numbers>,
    by: Option<Numbers>,
    by_start_col: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.matrix("x")?;
    let rows = x.nrows();
    let problem = segmented(
        x,
        y.matrix("y")?,
        penalty,
        weights,
        by,
        by_start_col,
        vec![0, rows],
    )?;
    let fit = detach_estimation_result(py, "gaussian_reml_fit", || problem.fit(0))?;
    let out = PyDict::new(py);
    set_fit_items(&out, &fit)?;
    let fits = vec![Some(fit)];
    out.set_item("state", Py::new(py, GaussianRemlState { problem, fits })?)?;
    Ok(out)
}

/// See `gamfit.reml.gaussian_reml_fit_batched`.
#[pyfunction(signature = (x, y, row_offsets, penalty, weights = None, by = None, by_start_col = 0))]
pub(crate) fn gaussian_reml_fit_batched<'py>(
    py: Python<'py>,
    x: Numbers,
    y: Numbers,
    row_offsets: Numbers,
    penalty: Numbers,
    weights: Option<Numbers>,
    by: Option<Numbers>,
    by_start_col: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let (x, y) = (x.matrix("x")?, y.matrix("y")?);
    let (rows, columns) = x.dim();
    let outputs = y.ncols();
    let row_offsets = row_offsets.whole("row_offsets")?;
    let problem = segmented(x, y, penalty, weights, by, by_start_col, row_offsets)?;
    let fits = detach_estimation_result(py, "gaussian_reml_fit_batched", || problem.fit_all())?;

    let segments = problem.segments();
    let mut lambda = Array1::from_elem(segments, f64::NAN);
    let mut reml_score = lambda.clone();
    let mut edf = lambda.clone();
    let mut sigma2 = Array2::from_elem((segments, outputs), f64::NAN);
    let mut coefficients = Array3::from_elem((segments, columns, outputs), f64::NAN);
    let mut fitted = Array2::from_elem((rows, outputs), f64::NAN);
    for (segment, fit) in fits.iter().enumerate() {
        let Some(fit) = fit else { continue };
        lambda[segment] = fit.lambda;
        reml_score[segment] = fit.reml_score;
        edf[segment] = fit.edf;
        sigma2.row_mut(segment).assign(&fit.sigma2);
        coefficients
            .slice_mut(s![segment, .., ..])
            .assign(&fit.coefficients);
        fitted
            .slice_mut(s![problem.rows(segment), ..])
            .assign(&fit.fitted);
    }
    let status: Vec<&str> = fits
        .iter()
        .map(|fit| if fit.is_some() { "ok" } else { "degenerate" })
        .collect();

    let out = PyDict::new(py);
    out.set_item("status", status)?;
    out.set_item("lambda", lambda.into_pyarray(py))?;
    out.set_item("coefficients", coefficients.into_pyarray(py))?;
    out.set_item("fitted", fitted.into_pyarray(py))?;
    out.set_item("sigma2", sigma2.into_pyarray(py))?;
    out.set_item("reml_score", reml_score.into_pyarray(py))?;
    out.set_item("edf", edf.into_pyarray(py))?;
    out.set_item("state", Py::new(py, BatchedGaussianRemlState { problem, fits })?)?;
    Ok(out)
}

fn segmented_backward<'py>(
    py: Python<'py>,
    problem: &SegmentedGaussianReml,
    fits: &[Option<GaussianRemlMultiResult>],
    cotangents: SegmentCotangents<'_>,
) -> PyResult<Bound<'py, PyDict>> {
    let gradient = detach_estimation_result(py, "gaussian_reml_backward", || {
        problem.backward(fits, cotangents)
    })?;
    let out = PyDict::new(py);
    out.set_item("grad_x", gradient.design.into_pyarray(py))?;
    out.set_item("grad_y", gradient.response.into_pyarray(py))?;
    out.set_item("grad_penalty", gradient.penalty.into_pyarray(py))?;
    out.set_item("grad_weights", gradient.weights.into_pyarray(py))?;
    if let Some(gate) = gradient.gate {
        out.set_item("grad_by", gate.into_pyarray(py))?;
    }
    Ok(out)
}

#[pyclass(module = "gamfit._rust", name = "_GaussianRemlState", frozen)]
pub(crate) struct GaussianRemlState {
    problem: SegmentedGaussianReml,
    fits: Vec<Option<GaussianRemlMultiResult>>,
}

#[pymethods]
impl GaussianRemlState {
    #[pyo3(signature = (
        *,
        grad_lambda = 0.0,
        grad_coefficients = None,
        grad_fitted = None,
        grad_reml_score = 0.0,
        grad_edf = 0.0,
    ))]
    fn backward<'py>(
        &self,
        py: Python<'py>,
        grad_lambda: f64,
        grad_coefficients: Option<Numbers>,
        grad_fitted: Option<Numbers>,
        grad_reml_score: f64,
        grad_edf: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let coefficients = optional_matrix(grad_coefficients, "grad_coefficients")?
            .map(|values| values.insert_axis(Axis(0)));
        let fitted = optional_matrix(grad_fitted, "grad_fitted")?;
        segmented_backward(
            py,
            &self.problem,
            &self.fits,
            SegmentCotangents {
                lambda: Some(ndarray::aview1(&[grad_lambda])),
                coefficients: coefficients.as_ref().map(|values| values.view()),
                fitted: fitted.as_ref().map(|values| values.view()),
                reml_score: Some(ndarray::aview1(&[grad_reml_score])),
                edf: Some(ndarray::aview1(&[grad_edf])),
            },
        )
    }
}

#[pyclass(module = "gamfit._rust", name = "_BatchedGaussianRemlState", frozen)]
pub(crate) struct BatchedGaussianRemlState {
    problem: SegmentedGaussianReml,
    fits: Vec<Option<GaussianRemlMultiResult>>,
}

#[pymethods]
impl BatchedGaussianRemlState {
    #[pyo3(signature = (
        *,
        grad_lambda = None,
        grad_coefficients = None,
        grad_fitted = None,
        grad_reml_score = None,
        grad_edf = None,
    ))]
    fn backward<'py>(
        &self,
        py: Python<'py>,
        grad_lambda: Option<Numbers>,
        grad_coefficients: Option<Numbers>,
        grad_fitted: Option<Numbers>,
        grad_reml_score: Option<Numbers>,
        grad_edf: Option<Numbers>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let lambda = optional_vector(grad_lambda, "grad_lambda")?;
        let coefficients = grad_coefficients
            .map(|values| values.tensor("grad_coefficients"))
            .transpose()?;
        let fitted = optional_matrix(grad_fitted, "grad_fitted")?;
        let reml_score = optional_vector(grad_reml_score, "grad_reml_score")?;
        let edf = optional_vector(grad_edf, "grad_edf")?;
        segmented_backward(
            py,
            &self.problem,
            &self.fits,
            SegmentCotangents {
                lambda: lambda.as_ref().map(|values| values.view()),
                coefficients: coefficients.as_ref().map(|values| values.view()),
                fitted: fitted.as_ref().map(|values| values.view()),
                reml_score: reml_score.as_ref().map(|values| values.view()),
                edf: edf.as_ref().map(|values| values.view()),
            },
        )
    }
}

/// See `gamfit.reml.gaussian_reml_fit_constrained`.
#[pyfunction(signature = (x, y, penalty, a_inequality, b_inequality, weights = None))]
pub(crate) fn gaussian_reml_fit_constrained<'py>(
    py: Python<'py>,
    x: Numbers,
    y: Numbers,
    penalty: Numbers,
    a_inequality: Numbers,
    b_inequality: Numbers,
    weights: Option<Numbers>,
) -> PyResult<Bound<'py, PyDict>> {
    let x = x.matrix("x")?;
    let y = one_column(y)?;
    let penalty = penalty.matrix("penalty")?;
    let weights = optional_vector(weights, "weights")?;
    let constraints = LinearInequalityConstraints::new(
        a_inequality.matrix("a_inequality")?,
        b_inequality.vector("b_inequality")?,
    )
    .map_err(py_value_error)?;
    let fit = detach_estimation_result(py, "gaussian_reml_fit_constrained", || {
        constrained_gaussian_reml_forward(ConstrainedGaussianRemlForwardProblem {
            x: x.view(),
            y: y.view(),
            penalty: penalty.view(),
            weights: weights.as_ref().map(|weights| weights.view()),
            constraints: Some(&constraints),
            init_lambda: None,
        })
    })?;
    let out = PyDict::new(py);
    out.set_item("lambda", fit.lambda)?;
    out.set_item("coefficients", fit.coefficients.to_pyarray(py))?;
    out.set_item("fitted", fit.fitted.to_pyarray(py))?;
    out.set_item("reml_score", fit.reml_score)?;
    out.set_item("edf", fit.edf)?;
    out.set_item("active_indices", fit.active_indices.to_pyarray(py))?;
    let state = ConstrainedGaussianRemlState {
        x,
        y,
        penalty,
        weights,
        constraints,
        fit,
    };
    out.set_item("state", Py::new(py, state)?)?;
    Ok(out)
}

#[pyclass(module = "gamfit._rust", name = "_ConstrainedGaussianRemlState", frozen)]
pub(crate) struct ConstrainedGaussianRemlState {
    x: Array2<f64>,
    y: Array2<f64>,
    penalty: Array2<f64>,
    weights: Option<Array1<f64>>,
    constraints: LinearInequalityConstraints,
    fit: ConstrainedGaussianRemlForwardResult,
}

#[pymethods]
impl ConstrainedGaussianRemlState {
    #[pyo3(signature = (
        *,
        grad_lambda = 0.0,
        grad_coefficients = None,
        grad_fitted = None,
        grad_reml_score = 0.0,
        grad_edf = 0.0,
    ))]
    fn backward<'py>(
        &self,
        py: Python<'py>,
        grad_lambda: f64,
        grad_coefficients: Option<Numbers>,
        grad_fitted: Option<Numbers>,
        grad_reml_score: f64,
        grad_edf: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let coefficients = optional_matrix(grad_coefficients, "grad_coefficients")?;
        let fitted = optional_matrix(grad_fitted, "grad_fitted")?;
        let gradient = detach_estimation_result(py, "constrained_gaussian_reml_backward", || {
            self.pull_back(
                grad_lambda,
                coefficients.as_ref().map(|values| values.view()),
                fitted.as_ref().map(|values| values.view()),
                grad_reml_score,
                grad_edf,
            )
        })?;
        let out = PyDict::new(py);
        out.set_item("grad_x", gradient.grad_x.into_pyarray(py))?;
        out.set_item("grad_y", gradient.grad_y.into_pyarray(py))?;
        out.set_item("grad_penalty", gradient.grad_penalty.into_pyarray(py))?;
        out.set_item("grad_weights", gradient.grad_weights.into_pyarray(py))?;
        Ok(out)
    }
}

impl ConstrainedGaussianRemlState {
    fn pull_back(
        &self,
        grad_lambda: f64,
        grad_coefficients: Option<ArrayView2<'_, f64>>,
        grad_fitted: Option<ArrayView2<'_, f64>>,
        grad_reml_score: f64,
        grad_edf: f64,
    ) -> Result<GaussianRemlBackwardResult, EstimationError> {
        let weights = self.weights.as_ref().map(|weights| weights.view());
        if self.fit.active_indices.is_empty() {
            // The unconstrained optimum satisfies the constraints strictly, and
            // so does that of every nearby problem.
            return gaussian_reml_multi_closed_form_backward(
                self.x.view(),
                self.y.view(),
                self.penalty.view(),
                weights,
                Some(self.fit.lambda),
                grad_lambda,
                grad_coefficients,
                grad_fitted,
                grad_reml_score,
                grad_edf,
            );
        }
        constrained_gaussian_reml_backward(ConstrainedGaussianRemlBackwardProblem {
            x: self.x.view(),
            y: self.y.view(),
            penalty: self.penalty.view(),
            weights,
            a_inequality: self.constraints.a.view(),
            b_inequality: self.constraints.b.view(),
            active_indices: self.fit.active_indices.view(),
            lambda: self.fit.lambda,
            coefficients: self.fit.coefficients.view(),
            grad_coefficients,
            grad_fitted,
            grad_lambda,
            grad_log_lambda: 0.0,
            grad_reml_score,
            grad_edf,
        })
    }
}

/// The logarithms of the smoothing parameters where a search starts.
fn log_strengths(lambdas: Option<Numbers>, name: &str) -> PyResult<Option<Vec<f64>>> {
    let Some(lambdas) = optional_vector(lambdas, name)? else {
        return Ok(None);
    };
    if let Some(value) = lambdas.iter().find(|value| **value <= 0.0) {
        return Err(py_value_error(format!(
            "{name} must be positive; got {value}"
        )));
    }
    Ok(Some(lambdas.mapv(f64::ln).to_vec()))
}

/// See `gamfit.reml.gaussian_reml_fit_blocks`.
#[pyfunction(signature = (designs, penalties, y, weights = None, init_lambdas = None))]
pub(crate) fn gaussian_reml_fit_blocks<'py>(
    py: Python<'py>,
    designs: Vec<Numbers>,
    penalties: Vec<Numbers>,
    y: Numbers,
    weights: Option<Numbers>,
    init_lambdas: Option<Numbers>,
) -> PyResult<Bound<'py, PyDict>> {
    let designs = matrices(designs, "designs")?;
    let penalties = matrices(penalties, "penalties")?;
    let y = one_column(y)?.remove_axis(Axis(1));
    let weights =
        optional_vector(weights, "weights")?.unwrap_or_else(|| Array1::ones(y.len()));
    let start = log_strengths(init_lambdas, "init_lambdas")?;
    let fit = detach_estimation_result(py, "gaussian_reml_fit_blocks", || {
        gaussian_reml_fit_blocks_exact(
            &designs,
            &penalties,
            y.view(),
            Some(weights.view()),
            start.as_deref(),
        )
    })?;
    let out = PyDict::new(py);
    out.set_item("lambdas", fit.lambdas.into_pyarray(py))?;
    out.set_item("coefficients", fit.coefficients.into_pyarray(py))?;
    out.set_item("fitted", fit.fitted.into_pyarray(py))?;
    out.set_item("reml_score", fit.reml_score)?;
    out.set_item("edf", fit.edf.into_pyarray(py))?;
    let state = BlockGaussianRemlState {
        designs,
        penalties,
        y,
        weights,
        log_lambdas: fit.log_lambdas.to_vec(),
    };
    out.set_item("state", Py::new(py, state)?)?;
    Ok(out)
}

#[pyclass(module = "gamfit._rust", name = "_BlockGaussianRemlState", frozen)]
pub(crate) struct BlockGaussianRemlState {
    designs: Vec<Array2<f64>>,
    penalties: Vec<Array2<f64>>,
    y: Array1<f64>,
    weights: Array1<f64>,
    log_lambdas: Vec<f64>,
}

#[pymethods]
impl BlockGaussianRemlState {
    #[pyo3(signature = (
        *,
        grad_lambdas = None,
        grad_coefficients = None,
        grad_fitted = None,
        grad_reml_score = 0.0,
        grad_edf = None,
    ))]
    fn backward<'py>(
        &self,
        py: Python<'py>,
        grad_lambdas: Option<Numbers>,
        grad_coefficients: Option<Numbers>,
        grad_fitted: Option<Numbers>,
        grad_reml_score: f64,
        grad_edf: Option<Numbers>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let lambdas = optional_vector(grad_lambdas, "grad_lambdas")?;
        let coefficients = optional_matrix(grad_coefficients, "grad_coefficients")?;
        let fitted = optional_matrix(grad_fitted, "grad_fitted")?;
        let edf = optional_vector(grad_edf, "grad_edf")?;
        let gradient = detach_estimation_result(py, "block_gaussian_reml_backward", || {
            gaussian_reml_fit_blocks_backward_analytic(
                &self.designs,
                &self.penalties,
                self.y.view(),
                self.weights.view(),
                &self.log_lambdas,
                coefficients.as_ref().map(|values| values.view()),
                fitted.as_ref().map(|values| values.view()),
                lambdas.as_ref().map(|values| values.view()),
                None,
                grad_reml_score,
                edf.as_ref().map(|values| values.view()),
            )
        })?;
        let out = PyDict::new(py);
        out.set_item("grad_designs", arrays(py, gradient.grad_designs))?;
        out.set_item("grad_penalties", arrays(py, gradient.grad_penalties))?;
        out.set_item("grad_y", gradient.grad_y.into_pyarray(py))?;
        out.set_item("grad_weights", gradient.grad_weights.into_pyarray(py))?;
        Ok(out)
    }
}

fn arrays(py: Python<'_>, blocks: Vec<Array2<f64>>) -> Vec<Bound<'_, PyArray2<f64>>> {
    blocks
        .into_iter()
        .map(|block| block.into_pyarray(py))
        .collect()
}

/// See `gamfit.reml.gaussian_reml_fit_blocks_orthogonal`.
#[pyfunction(signature = (designs, penalties, y, weights = None, init_lambdas = None))]
pub(crate) fn gaussian_reml_fit_blocks_orthogonal<'py>(
    py: Python<'py>,
    designs: Vec<Numbers>,
    penalties: Vec<Numbers>,
    y: Numbers,
    weights: Option<Numbers>,
    init_lambdas: Option<Numbers>,
) -> PyResult<Bound<'py, PyDict>> {
    let designs = matrices(designs, "designs")?;
    let penalties = matrices(penalties, "penalties")?;
    let y = y.matrix("y")?;
    let weights = optional_vector(weights, "weights")?;
    let start = log_strengths(init_lambdas, "init_lambdas")?;
    let fit = detach_estimation_result(py, "gaussian_reml_fit_blocks_orthogonal", || {
        gaussian_reml_blocks_orthogonal_shared_scale(
            &designs,
            &penalties,
            y.view(),
            weights.as_ref().map(|weights| weights.view()),
            start.as_deref(),
        )
    })?;
    let out = PyDict::new(py);
    out.set_item("lambdas", fit.lambdas.into_pyarray(py))?;
    out.set_item("coefficients", arrays(py, fit.coefficients))?;
    out.set_item("fitted", fit.fitted.into_pyarray(py))?;
    out.set_item("reml_score", fit.reml_score)?;
    out.set_item("edf", fit.edf.into_pyarray(py))?;
    Ok(out)
}

/// See `gamfit.reml.gaussian_reml_optimize_latent`.
#[pyfunction(signature = (
    y,
    centers,
    t = None,
    m = 2,
    manifold = "euclidean",
    weights = None,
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
    y: Numbers,
    centers: Numbers,
    t: Option<Numbers>,
    m: usize,
    manifold: &str,
    weights: Option<Numbers>,
    aux_u: Option<Numbers>,
    aux_family: &str,
    aux_strength: Option<f64>,
    dim_selection_log_precision: Option<Numbers>,
    max_iter: usize,
    grad_tol: f64,
    stationarity_reference: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    if !(grad_tol.is_finite() && grad_tol > 0.0) {
        return Err(py_value_error(format!(
            "grad_tol must be finite and positive; got {grad_tol}"
        )));
    }
    let (y, centers) = (y.matrix("y")?, centers.matrix("centers")?);
    let dim = centers.ncols();
    let space = LatentSpace::from_name(manifold, dim).map_err(estimation_error_to_pyerr)?;
    let family = AuxPriorFamily::from_name(aux_family).map_err(py_value_error)?;
    let weights = optional_vector(weights, "weights")?;
    let aux = optional_matrix(aux_u, "aux_u")?.map(|u| AuxPrior {
        u,
        family,
        strength: aux_strength,
    });
    let dim_selection = optional_vector(dim_selection_log_precision, "dim_selection_log_precision")?
        .map(|log| ValidatedDimSelectionPrecisions::new(log.view(), dim))
        .transpose()
        .map_err(py_value_error)?;
    let start = optional_matrix(t, "t")?;
    let trust_region = RiemannianTrustRegion {
        max_iter,
        grad_tol,
        ..RiemannianTrustRegion::default()
    };
    let outcome = py.detach_on_pool(move || {
        let mut problem = LatentGaussianReml::new(y, centers, m, space)?;
        problem.weights = weights;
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
            let error = ConvergenceError::new_err(format!(
                "the latent is not stationary: its scaled gradient is {:.6e} after {} of {max_iter} \
                 iterations, above grad_tol {:.6e}. There is no fit away from a stationary point; \
                 go on from this exception's `checkpoint_t` and `grad_t_norm_init`, passed as `t` \
                 and `stationarity_reference`, or raise grad_tol",
                stationarity.scaled, stationarity.iterations, stationarity.tolerance,
            ));
            return Err(with_attributes(error, |value| {
                value.setattr("variant", "LatentOptimizeError::NotStationary")?;
                value.setattr("category", gam::FailureCategory::Convergence.label())?;
                value.setattr("grad_t_norm", stationarity.gradient_norm)?;
                value.setattr("grad_t_norm_init", stationarity.reference)?;
                value.setattr("grad_t_norm_scaled", stationarity.scaled)?;
                value.setattr("reml_score", reml_score)?;
                value.setattr("checkpoint_t", checkpoint.into_pyarray(value.py()))
            }));
        }
    };
    let out = PyDict::new(py);
    set_fit_items(&out, &optimum.fit)?;
    out.set_item("t", optimum.t.into_pyarray(py))?;
    if let Some(strength) = optimum.aux_strength {
        out.set_item("aux_strength", strength.mu)?;
    }
    out.set_item("grad_t_norm", optimum.stationarity.gradient_norm)?;
    out.set_item("grad_t_norm_init", optimum.stationarity.reference)?;
    out.set_item("grad_t_norm_scaled", optimum.stationarity.scaled)?;
    Ok(out)
}
