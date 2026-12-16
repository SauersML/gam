//! Draws of the coefficients, and what they say about rows.

use crate::errors::detach_py_result;
use crate::saved_model::PyFittedModel;
use crate::table::PyEncodedTable;
use gam::data::EncodedDataset;
use gam::families::inference::coefficient_layout::draw_names;
use gam::families::inference::saved_summary::prediction_model_class_label;
use gam::inference::model::FittedModel;
use gam::sample::NutsConfig;
use gam_predict::posterior_bands;
use ndarray::{Array2, ArrayView2};
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::Arc;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(sample_table, module)?)?;
    module.add_function(wrap_pyfunction!(posterior_predict_table, module)?)?;
    module.add_function(wrap_pyfunction!(posterior_predict_bands_table, module)?)?;
    module.add_function(wrap_pyfunction!(posterior_draw_bands, module)?)?;
    module.add_function(wrap_pyfunction!(posterior_credible_interval, module)?)?;
    Ok(())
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

fn resolve_nuts_config(
    model: &FittedModel,
    samples: Option<usize>,
    seed: Option<u64>,
) -> NutsConfig {
    // Mirror the CLI's adaptive sizing: NUTS draws needed grow with the
    // coefficient count, so we anchor on the saved beta length.
    let n_base_params = model
        .fit_result
        .as_ref()
        .map(|fr| fr.beta.len())
        .unwrap_or(0);
    let adaptive = NutsConfig::for_dimension(n_base_params);
    NutsConfig {
        n_samples: samples.unwrap_or(adaptive.n_samples),
        seed: seed.unwrap_or(adaptive.seed),
        ..adaptive
    }
}

/// The fields of `gamfit.results.PosteriorPredictive`.
#[pyfunction]
fn posterior_predict_table<'py>(
    py: Python<'py>,
    model: PyRef<'_, PyFittedModel>,
    rows: PyRef<'_, PyEncodedTable>,
    samples: PyReadonlyArray2<'_, f64>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let model = Arc::clone(&model.model);
    let dataset = rows.for_model(py, &model)?;
    let samples = owned_row_major_f64(samples.as_array());
    let (eta, mean) = detach_py_result(py, "posterior_predict_table", move || {
        posterior_predict_impl(&model, dataset, samples)
    })?;
    Ok((eta.into_pyarray(py), mean.into_pyarray(py)))
}

#[pyfunction]
fn posterior_predict_bands_table(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    rows: PyRef<'_, PyEncodedTable>,
    samples: PyReadonlyArray2<'_, f64>,
    level: f64,
) -> PyResult<Py<PyDict>> {
    let model = Arc::clone(&model.model);
    let dataset = rows.for_model(py, &model)?;
    let samples = owned_row_major_f64(samples.as_array());
    posterior_bands_to_py(
        py,
        "posterior_predict_bands_table",
        move || posterior_predict_impl(&model, dataset, samples),
        level,
    )
}

#[pyfunction]
fn posterior_draw_bands(
    py: Python<'_>,
    eta: PyReadonlyArray2<'_, f64>,
    mean: PyReadonlyArray2<'_, f64>,
    level: f64,
) -> PyResult<Py<PyDict>> {
    let eta = owned_row_major_f64(eta.as_array());
    let mean = owned_row_major_f64(mean.as_array());
    posterior_bands_to_py(py, "posterior_draw_bands", move || Ok((eta, mean)), level)
}

/// The linear predictor and the mean of each row (columns) under each draw (rows).
fn posterior_predict_impl(
    model: &FittedModel,
    dataset: EncodedDataset,
    samples: Array2<f64>,
) -> Result<(Array2<f64>, Array2<f64>), String> {
    let matrices = gam_predict::predict_posterior_draws(
        model,
        dataset.values.view(),
        &dataset.column_map(),
        model.training_headers.as_ref(),
        samples.view(),
    )
    .map_err(|error| error.to_string())?
    .into_matrices();
    Ok((matrices.eta, matrices.mean))
}

/// The posterior mean and credible band of each row's draws, on the link and the
/// response scale. The names are those of `Model.predict`: one estimand, one name.
fn posterior_bands_to_py(
    py: Python<'_>,
    context: &'static str,
    draws: impl FnOnce() -> Result<(Array2<f64>, Array2<f64>), String> + Send + 'static,
    level: f64,
) -> PyResult<Py<PyDict>> {
    let bands = detach_py_result(py, context, move || {
        let (eta, mean) = draws()?;
        posterior_bands::draw_bands_from_matrices(eta.view(), mean.view(), level)
    })?;
    let out = PyDict::new(py);
    out.set_item("linear_predictor", bands.0.into_pyarray(py))?;
    out.set_item("linear_predictor_lower", bands.1.into_pyarray(py))?;
    out.set_item("linear_predictor_upper", bands.2.into_pyarray(py))?;
    out.set_item("posterior_mean", bands.3.into_pyarray(py))?;
    out.set_item("posterior_mean_lower", bands.4.into_pyarray(py))?;
    out.set_item("posterior_mean_upper", bands.5.into_pyarray(py))?;
    Ok(out.unbind())
}

#[pyfunction]
fn posterior_credible_interval(
    py: Python<'_>,
    samples: PyReadonlyArray2<'_, f64>,
    level: f64,
) -> PyResult<Py<PyArray2<f64>>> {
    let samples = owned_row_major_f64(samples.as_array());
    let intervals = detach_py_result(py, "posterior_credible_interval", move || {
        posterior_credible_interval_impl(samples, level)
    })?;
    Ok(intervals.into_pyarray(py).unbind())
}

fn posterior_credible_interval_impl(
    samples: Array2<f64>,
    level: f64,
) -> Result<Array2<f64>, String> {
    let (n_draws, n_coeffs) = samples.dim();
    let contiguous = samples
        .as_slice()
        .ok_or_else(|| "posterior samples must use contiguous row-major storage".to_string())?;
    let intervals =
        gam::inference::posterior::credible_interval(contiguous, n_draws, n_coeffs, level)?;
    Array2::from_shape_vec((n_coeffs, 2), intervals)
        .map_err(|err| format!("failed to shape posterior credible intervals: {err}"))
}

fn owned_row_major_f64(values: ArrayView2<'_, f64>) -> Array2<f64> {
    Array2::from_shape_fn(values.dim(), |index| values[index])
}
