//! Survival and competing-risks predictions as the dicts `gamfit` builds its
//! result objects from.
//!
//! The engine's arrays move into numpy as they are, so a saturated tail
//! (cumulative hazard `+∞`, survival `0`) reaches Python unchanged.

use std::collections::BTreeMap;

use gam::families::survival::construction::{SurvivalLikelihoodMode, survival_likelihood_modename};
use gam::families::survival::predict::{CompetingRisksPredictResult, SurvivalPredictResult};
use gam::inference::probability::standard_normal_quantile;
use ndarray::{Array1, Array2, ArrayView2, Axis, concatenate};
use numpy::IntoPyArray;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::{PyObject, py_value_error};

/// The published name of a single-cause survival model. `saved_class` names the
/// likelihood modes that have no name of their own.
pub(crate) fn survival_model_class(mode: SurvivalLikelihoodMode, saved_class: &str) -> &str {
    match mode {
        SurvivalLikelihoodMode::MarginalSlope => "survival marginal-slope",
        SurvivalLikelihoodMode::LocationScale => "survival location-scale",
        SurvivalLikelihoodMode::Latent => "latent survival",
        SurvivalLikelihoodMode::Transformation
        | SurvivalLikelihoodMode::Weibull
        | SurvivalLikelihoodMode::LatentBinary => saved_class,
    }
}

/// The value of each row at the last time of the grid.
fn at_last_time(surface: &Array2<f64>) -> Array1<f64> {
    match surface.ncols().checked_sub(1) {
        Some(last) => surface.column(last).to_owned(),
        None => Array1::zeros(0),
    }
}

fn non_empty(values: Array1<f64>) -> Option<Array1<f64>> {
    (!values.is_empty()).then_some(values)
}

pub(crate) fn survival_prediction_into_py(
    py: Python<'_>,
    model_class: &str,
    result: SurvivalPredictResult,
) -> PyResult<PyObject> {
    // The event probability is `1 - survival_prob`, published by name because
    // an ambiguous `mean` column makes fixed-time scoring easy to invert. Both
    // estimands are named too, as `gam predict` publishes them (#2670).
    let survival_prob = at_last_time(&result.survival);
    let mut columns = BTreeMap::from([
        ("linear_predictor", result.linear_predictor.clone()),
        ("failure_prob", survival_prob.mapv(|s| (1.0 - s).clamp(0.0, 1.0))),
        ("survival_prob", survival_prob),
    ]);
    if let Some(plugin) = result.survival_plugin.as_ref() {
        columns.insert("survival_prob_plugin", at_last_time(plugin));
    }
    let rmst = result.rmst_over_prediction_horizon();
    let rmst_tau = rmst.as_ref().map(|rmst| rmst.tau);
    if let Some(rmst) = rmst {
        columns.insert("rmst", rmst.values);
    }

    let n_rows = result.linear_predictor.len();
    let mut parameters = Array2::<f64>::zeros((n_rows, columns.len()));
    for (mut target, (name, values)) in parameters.columns_mut().into_iter().zip(&columns) {
        if values.len() != n_rows {
            return Err(py_value_error(format!(
                "survival prediction column '{name}' has length {} but expected {n_rows}",
                values.len()
            )));
        }
        target.assign(values);
    }

    let out = PyDict::new(py);
    out.set_item("class", "survival_prediction")?;
    out.set_item("model_class", model_class)?;
    out.set_item("parameter_names", PyTuple::new(py, columns.keys().copied())?)?;
    out.set_item("parameters", parameters.into_pyarray(py))?;
    let vectors = [
        ("times", non_empty(Array1::from_vec(result.times))),
        ("linear_predictor", non_empty(result.linear_predictor)),
        ("eta_se", result.eta_se.and_then(non_empty)),
    ];
    for (key, values) in vectors {
        out.set_item(key, values.map(|values| values.into_pyarray(py)))?;
    }
    out.set_item("hazard", result.hazard.into_pyarray(py))?;
    out.set_item("survival", result.survival.into_pyarray(py))?;
    out.set_item("cumulative_hazard", result.cumulative_hazard.into_pyarray(py))?;
    out.set_item("survival_se", result.survival_se.map(|se| se.into_pyarray(py)))?;
    // What the engine used, never an echo of the request (#2296).
    out.set_item(
        "covariance_source",
        result.covariance_source.map(|source| source.as_str()),
    )?;
    out.set_item("rmst_tau", rmst_tau)?;
    Ok(out.into_any().unbind())
}

/// A joint cause-specific prediction with the linear-predictor band and the
/// per-row columns that go with it.
pub(crate) struct CompetingRisksTable {
    result: CompetingRisksPredictResult,
    interval_level: Option<f64>,
    eta_band: Option<(Vec<Array1<f64>>, Vec<Array1<f64>>)>,
    columns: BTreeMap<String, Array1<f64>>,
    rmst_tau: Option<f64>,
}

impl CompetingRisksTable {
    pub(crate) fn new(
        result: CompetingRisksPredictResult,
        interval_level: Option<f64>,
    ) -> Result<Self, String> {
        let eta_band = match interval_level {
            Some(level) => Some(Self::eta_band(&result, level)?),
            None => {
                Self::refuse_unrequested_uncertainty(&result)?;
                None
            }
        };
        let mut columns = BTreeMap::new();
        for (cause, name) in result.endpoint_names.iter().enumerate() {
            let suffix = name.replace('-', "_");
            columns.insert(format!("eta_{suffix}"), result.linear_predictor[cause].clone());
            columns.insert(format!("failure_prob_{suffix}"), at_last_time(&result.cif[cause]));
            if let (Some((lower, upper)), Some(eta_se), Some(cif_se)) =
                (&eta_band, &result.eta_se, &result.cif_se)
            {
                columns.insert(format!("eta_{suffix}_std_error"), eta_se[cause].clone());
                columns.insert(format!("eta_{suffix}_lower"), lower[cause].clone());
                columns.insert(format!("eta_{suffix}_upper"), upper[cause].clone());
                columns.insert(
                    format!("failure_prob_{suffix}_std_error"),
                    at_last_time(&cif_se[cause]),
                );
            }
        }
        columns.insert("overall_survival".to_string(), at_last_time(&result.overall_survival));
        if let (Some(_), Some(se), Some(bands)) =
            (interval_level, &result.overall_survival_se, &result.bands)
        {
            for (key, surface) in [
                ("overall_survival_std_error", se),
                ("overall_survival_lower", &bands.overall_survival_lower),
                ("overall_survival_upper", &bands.overall_survival_upper),
            ] {
                columns.insert(key.to_string(), at_last_time(surface));
            }
        }
        // All-cause restricted mean survival. The time lost to each cause is the
        // area under its CIF, which the `cif` surface already carries.
        let rmst = result.overall_rmst_over_prediction_horizon();
        let rmst_tau = rmst.as_ref().map(|rmst| rmst.tau);
        if let Some(rmst) = rmst {
            columns.insert("rmst_overall".to_string(), rmst.values);
        }
        Ok(Self { result, interval_level, eta_band, columns, rmst_tau })
    }

    fn refuse_unrequested_uncertainty(result: &CompetingRisksPredictResult) -> Result<(), String> {
        if let Some(source) = result.covariance_source {
            return Err(format!(
                "competing-risks prediction resolved {} covariance without an interval request",
                source.as_str()
            ));
        }
        if result.hazard_se.is_some()
            || result.survival_se.is_some()
            || result.cumulative_hazard_se.is_some()
            || result.cif_se.is_some()
            || result.overall_survival_se.is_some()
            || result.eta_se.is_some()
        {
            return Err(
                "competing-risks posterior SEs were produced without an interval level".to_string(),
            );
        }
        Ok(())
    }

    /// `η̂ ± z·se` for each cause. The bands of the surfaces come from their
    /// posterior laws and are published as the library returns them (gam#3560).
    fn eta_band(
        result: &CompetingRisksPredictResult,
        level: f64,
    ) -> Result<(Vec<Array1<f64>>, Vec<Array1<f64>>), String> {
        if result.covariance_source.is_none() {
            return Err(
                "competing-risks interval is missing resolved covariance provenance".to_string(),
            );
        }
        if result.bands.is_none() {
            return Err(
                "competing-risks interval requested but the posterior bands are missing".to_string(),
            );
        }
        let eta_se = result.eta_se.as_ref().ok_or_else(|| {
            "competing-risks interval requested but posterior eta SE is missing".to_string()
        })?;
        let z = standard_normal_quantile(0.5 + 0.5 * level)
            .ok()
            .filter(|z| z.is_finite() && *z > 0.0)
            .ok_or_else(|| format!("prediction interval level {level} has no normal quantile"))?;
        let mut lower = Vec::with_capacity(eta_se.len());
        let mut upper = Vec::with_capacity(eta_se.len());
        for (cause, (eta, se)) in result.linear_predictor.iter().zip(eta_se).enumerate() {
            if eta.len() != se.len() {
                return Err(format!(
                    "competing-risks eta interval length mismatch for cause {}: point={}, standard_error={}",
                    cause + 1,
                    eta.len(),
                    se.len()
                ));
            }
            if let Some(row) = (0..eta.len())
                .find(|&row| !(eta[row].is_finite() && se[row].is_finite() && se[row] >= 0.0))
            {
                return Err(format!(
                    "competing-risks eta interval requires finite point and non-negative finite SE for cause {}, row {row}; got point={}, se={}",
                    cause + 1,
                    eta[row],
                    se[row]
                ));
            }
            lower.push(eta - &(se * z));
            upper.push(eta + &(se * z));
        }
        Ok((lower, upper))
    }

    pub(crate) fn into_py(self, py: Python<'_>) -> PyResult<PyObject> {
        let Self { result, interval_level, eta_band, columns, rmst_tau } = self;
        let bands = result.bands.as_ref().filter(|_| interval_level.is_some());
        let out = PyDict::new(py);
        out.set_item("class", "competing_risks_prediction")?;
        out.set_item("model_class", "competing risks survival")?;
        out.set_item("likelihood_mode", survival_likelihood_modename(result.likelihood_mode))?;
        out.set_item("interval_level", interval_level)?;
        out.set_item(
            "covariance_source",
            result.covariance_source.map(|source| source.as_str()),
        )?;
        // The cumulative incidence has no derived central interval, so under an
        // interval request the library's reason is published instead (gam#3560).
        out.set_item("cif_band_refusal", bands.map(|bands| bands.cif_refusal.reason()))?;
        out.set_item("rmst_tau", rmst_tau)?;
        out.set_item("endpoint_names", PyTuple::new(py, &result.endpoint_names)?)?;
        out.set_item("times", result.times.into_pyarray(py))?;

        let surfaces = [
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
        ];
        for (key, causes) in surfaces {
            let stacked = causes.map(|causes| rows_by_cause(causes)).transpose()?;
            out.set_item(key, stacked.map(|surface| surface.into_pyarray(py)))?;
        }
        let vectors = [
            ("linear_predictor", Some(&result.linear_predictor)),
            ("eta_se", result.eta_se.as_ref()),
            ("eta_lower", eta_band.as_ref().map(|(lower, _)| lower)),
            ("eta_upper", eta_band.as_ref().map(|(_, upper)| upper)),
        ];
        for (key, causes) in vectors {
            let joined = causes.map(|causes| {
                causes.iter().flat_map(|values| values.iter().copied()).collect::<Array1<f64>>()
            });
            out.set_item(key, joined.map(|values| values.into_pyarray(py)))?;
        }
        let overall = [
            ("overall_survival", Some(&result.overall_survival)),
            ("overall_survival_se", result.overall_survival_se.as_ref()),
            ("overall_survival_lower", bands.map(|bands| &bands.overall_survival_lower)),
            ("overall_survival_upper", bands.map(|bands| &bands.overall_survival_upper)),
        ];
        for (key, surface) in overall {
            out.set_item(key, surface.map(|surface| surface.clone().into_pyarray(py)))?;
        }

        let by_name = PyDict::new(py);
        for (name, values) in columns {
            by_name.set_item(name, values.into_pyarray(py))?;
        }
        out.set_item("columns", by_name)?;
        Ok(out.into_any().unbind())
    }
}

/// One surface for every cause, the rows of the first cause first.
fn rows_by_cause(causes: &[Array2<f64>]) -> PyResult<Array2<f64>> {
    let views: Vec<ArrayView2<'_, f64>> = causes.iter().map(|surface| surface.view()).collect();
    concatenate(Axis(0), &views)
        .map_err(|error| py_value_error(format!("competing-risks surfaces differ in shape: {error}")))
}
