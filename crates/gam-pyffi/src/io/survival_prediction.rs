//! Survival and competing-risks predictions as the dicts `gamfit` builds its
//! result objects from.
//!
//! The engine's arrays move into numpy as they are, so a saturated tail
//! (cumulative hazard `+∞`, survival `0`) reaches Python unchanged. A field the
//! prediction does not have is `None`.

use gam::families::survival::construction::survival_likelihood_modename;
use gam_predict::SurvivalSurfaces;
use ndarray::{Array, Axis, RemoveAxis, concatenate};
use numpy::{IntoPyArray, PyArray, ToPyArray};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::{PyObject, py_value_error};

/// `surfaces` as an interval request at `level`, or none, returned them.
pub(crate) fn survival_surfaces_into_py(
    py: Python<'_>,
    model_class: &str,
    surfaces: SurvivalSurfaces,
    level: Option<f64>,
) -> PyResult<PyObject> {
    let columns = PyDict::new(py);
    for (name, values) in surfaces.columns() {
        columns.set_item(name, values.into_pyarray(py))?;
    }
    let restricted = surfaces.restricted_mean();
    let out = PyDict::new(py);
    out.set_item("model_class", model_class)?;
    out.set_item("rmst_tau", restricted.as_ref().map(|mean| mean.tau))?;
    let mean_name = match surfaces {
        SurvivalSurfaces::SingleEvent(result) => {
            out.set_item("class", "survival_prediction")?;
            out.set_item("times", result.times.into_pyarray(py))?;
            out.set_item("linear_predictor", result.linear_predictor.into_pyarray(py))?;
            out.set_item("eta_se", result.eta_se.map(|se| se.into_pyarray(py)))?;
            for (name, surface) in [
                ("hazard", Some(result.hazard)),
                ("survival", Some(result.survival)),
                ("survival_se", result.survival_se),
                ("survival_lower", result.survival_lower),
                ("survival_upper", result.survival_upper),
                ("cumulative_hazard", Some(result.cumulative_hazard)),
            ] {
                out.set_item(name, surface.map(|surface| surface.into_pyarray(py)))?;
            }
            out.set_item("covariance_source", result.covariance_source.map(|mode| mode.as_str()))?;
            "rmst"
        }
        SurvivalSurfaces::CompetingRisks(result) => {
            out.set_item("class", "competing_risks_prediction")?;
            out.set_item("likelihood_mode", survival_likelihood_modename(result.likelihood_mode))?;
            out.set_item("interval_level", level)?;
            out.set_item("covariance_source", result.covariance_source.map(|mode| mode.as_str()))?;
            out.set_item("endpoint_names", PyTuple::new(py, &result.endpoint_names)?)?;
            out.set_item("times", result.times.into_pyarray(py))?;
            let bands = result.bands.as_ref();
            for (name, causes) in [
                ("hazard", Some(&result.hazard)),
                ("hazard_se", result.hazard_se.as_ref()),
                ("hazard_lower", bands.map(|bands| &bands.hazard_lower)),
                ("hazard_upper", bands.map(|bands| &bands.hazard_upper)),
                ("survival", Some(&result.survival)),
                ("survival_se", result.survival_se.as_ref()),
                ("survival_lower", bands.map(|bands| &bands.survival_lower)),
                ("survival_upper", bands.map(|bands| &bands.survival_upper)),
                ("cumulative_hazard", Some(&result.cumulative_hazard)),
                ("cumulative_hazard_se", result.cumulative_hazard_se.as_ref()),
                ("cumulative_hazard_lower", bands.map(|bands| &bands.cumulative_hazard_lower)),
                ("cumulative_hazard_upper", bands.map(|bands| &bands.cumulative_hazard_upper)),
                ("cif", Some(&result.cif)),
                ("cif_se", result.cif_se.as_ref()),
                ("cif_lower", bands.map(|bands| &bands.cif_lower)),
                ("cif_upper", bands.map(|bands| &bands.cif_upper)),
            ] {
                out.set_item(name, causes.map(|causes| stacked(py, causes)).transpose()?)?;
            }
            for (name, causes) in [
                ("linear_predictor", Some(&result.linear_predictor)),
                ("eta_se", result.eta_se.as_ref()),
                ("eta_lower", bands.map(|bands| &bands.eta_lower)),
                ("eta_upper", bands.map(|bands| &bands.eta_upper)),
            ] {
                out.set_item(name, causes.map(|causes| stacked(py, causes)).transpose()?)?;
            }
            for (name, surface) in [
                ("overall_survival", Some(&result.overall_survival)),
                ("overall_survival_se", result.overall_survival_se.as_ref()),
                ("overall_survival_lower", bands.map(|bands| &bands.overall_survival_lower)),
                ("overall_survival_upper", bands.map(|bands| &bands.overall_survival_upper)),
            ] {
                out.set_item(name, surface.map(|surface| surface.to_pyarray(py)))?;
            }
            "rmst_overall"
        }
    };
    if let Some(mean) = restricted {
        columns.set_item(mean_name, mean.values.into_pyarray(py))?;
    }
    out.set_item("columns", columns)?;
    Ok(out.into_any().unbind())
}

/// The values of every cause in one array, the rows of the first cause first.
fn stacked<'py, D: RemoveAxis>(
    py: Python<'py>,
    causes: &[Array<f64, D>],
) -> PyResult<Bound<'py, PyArray<f64, D>>> {
    let views: Vec<_> = causes.iter().map(|values| values.view()).collect();
    concatenate(Axis(0), &views)
        .map(|joined| joined.into_pyarray(py))
        .map_err(|error| py_value_error(format!("competing-risks surfaces differ in shape: {error}")))
}
