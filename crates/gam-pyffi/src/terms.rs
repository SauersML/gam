//! What a fitted model says about its terms.

use crate::convert::detach_to_py;
use crate::errors::{detach_py_result, frame_error_to_pyerr, py_value_error};
use crate::PyObject;
use crate::saved_model::PyFittedModel;
use crate::table::PyEncodedTable;
use gam::data::EncodedDataset;
use gam::families::inference::coefficient_layout::coefficient_layout;
use gam::inference::model::FittedModel;
use gam::inference::shared_precision::{SharedPrecisionGroup, shared_precision_updates};
use gam::inference::training_request::standard_training_request;
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(term_blocks_for_model, module)?)?;
    module.add_function(wrap_pyfunction!(term_curvatures, module)?)?;
    module.add_function(wrap_pyfunction!(smooth_significance, module)?)?;
    module.add_function(wrap_pyfunction!(basis_adequacy_json, module)?)?;
    module.add_function(wrap_pyfunction!(model_debiased_functional, module)?)?;
    module.add_function(wrap_pyfunction!(model_partial_effect, module)?)?;
    module.add_function(wrap_pyfunction!(model_variance_share, module)?)?;
    module.add_function(wrap_pyfunction!(difference_smooth_rows, module)?)?;
    module.add_function(wrap_pyfunction!(cross_fit_shared_precision_groups, module)?)?;
    Ok(())
}

/// The fields of each `gamfit.results.TermBlock`.
#[pyfunction]
fn term_blocks_for_model(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
) -> PyResult<Vec<(String, &'static str, usize, usize, Option<&'static str>)>> {
    let model = Arc::clone(&model.model);
    let layout = detach_py_result(py, "term_blocks_for_model", move || coefficient_layout(&model))?;
    Ok(layout
        .term_blocks
        .into_iter()
        .map(|block| {
            (block.name, block.kind, block.columns.start, block.columns.end, block.predictor)
        })
        .collect())
}

/// [`gam::inference::term_reports::term_curvatures`] with the training data `rows`.
#[pyfunction]
fn term_curvatures(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    rows: PyRef<'_, PyEncodedTable>,
    level: f64,
) -> PyResult<PyObject> {
    let model = Arc::clone(&model.model);
    let training = rows.training_rows(py, &model)?;
    detach_to_py(py, "term_curvatures", move || {
        gam::inference::term_reports::term_curvatures(&model, &training, level)
    })
}

/// [`gam::inference::term_reports::smooth_significance`] with the training data `rows`.
#[pyfunction]
fn smooth_significance(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    rows: PyRef<'_, PyEncodedTable>,
) -> PyResult<PyObject> {
    let model = Arc::clone(&model.model);
    let training = rows.training_rows(py, &model)?;
    detach_to_py(py, "smooth_significance", move || {
        gam::inference::term_reports::smooth_significance(&model, &training)
    })
}

/// Whether the basis of each smooth is large enough, measured on the training rows.
///
/// Unlike `summary_json` (a pure read of what the FIT measured and persisted),
/// this recomputes the report, which means refitting at the model's frozen spec
/// — the residual lack-of-fit score is a function of converged IRLS row state a
/// saved model does not carry. Same data requirement, and for the same reason,
/// as `smooth_significance`.
#[pyfunction]
fn basis_adequacy_json(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    rows: PyRef<'_, PyEncodedTable>,
) -> PyResult<String> {
    let model = Arc::clone(&model.model);
    let training = rows.training_rows(py, &model)?;
    detach_py_result(py, "basis_adequacy_json", move || {
        basis_adequacy_dataset_json_impl(&model, &training)
    })
}

/// One term's basis-adequacy row, JSON-serialized for the on-demand
/// (data-carrying) report.
#[derive(Serialize)]
struct BasisAdequacyRowPayload {
    name: String,
    term_idx: usize,
    basis_dim: usize,
    nullspace_dim: usize,
    edf: Option<f64>,
    enrichment_dim: Option<usize>,
    enrichment_rank: Option<usize>,
    statistic: Option<f64>,
    p_value: Option<f64>,
    provenance: &'static str,
}

#[derive(Serialize)]
struct BasisAdequacyPayload {
    /// Per-term family-wise level the `inadequate` flags below were taken at:
    /// the engine's own fit-time note level, Bonferroni-corrected over the terms
    /// that produced a verdict. Published so a caller reading `p_value` can see
    /// which threshold the flag used instead of guessing.
    level: f64,
    basis_checks: Vec<BasisAdequacyRowPayload>,
}

/// The basis-adequacy report for a saved model, recomputed from the
/// training rows.
///
/// `summary()` reports what the fit MEASURED and persisted; this entry
/// recomputes it. The two differ in exactly one way, and it is not cosmetic: the
/// residual lack-of-fit score is a function of the converged IRLS row state
/// (weights, working response, linear predictor), which a saved model does not
/// carry, so recomputing means REFITTING at the model's frozen spec first —
/// the same constrained-refit shape as `smooth_significance`. Callers
/// who only want to read the verdict should read `summary().basis_checks`; this
/// entry exists for models saved before the check existed, and for a caller who
/// wants the check against rows other than the ones a summary happens to carry.
fn basis_adequacy_dataset_json_impl(
    model: &FittedModel,
    training: &EncodedDataset,
) -> Result<String, String> {
    if model.resolved_termspec.as_ref().is_some_and(|spec| spec.smooth_terms.is_empty()) {
        return serde_json::to_string(&BasisAdequacyPayload {
            level: gam::families::fit_orchestration::drivers::BASIS_ADEQUACY_NOTE_LEVEL,
            basis_checks: Vec::new(),
        })
        .map_err(|err| format!("failed to serialize basis adequacy: {err}"));
    }
    let standard = standard_training_request(model, training, "basis_adequacy")?;
    // The refit below is a plain standard fit at the frozen spec, with no link
    // wiggle, so its row law is the canonical family's whenever the likelihood is.
    let canonical_family =
        gam::families::fit_orchestration::drivers::basis_adequacy_canonical_family(
            &standard.family, false,
        );
    let fitted = gam::families::fit_orchestration::drivers::fit_term_collection_forspec(
        standard.data.view(),
        standard.y.view(),
        standard.weights.view(),
        standard.offset.view(),
        &standard.spec,
        standard.family.clone(),
        &standard.options,
    )
    .map_err(|err| format!("basis_adequacy refit at the frozen spec: {err}"))?;

    let rows = gam::families::fit_orchestration::drivers::basis_adequacy_report(
        standard.data.view(),
        &fitted.design,
        &standard.spec,
        &fitted.fit,
        &gam::families::fit_orchestration::drivers::BasisAdequacyResponse {
            y: standard.y.view(),
            prior_weights: standard.weights.view(),
            canonical_family,
        },
    );
    let payload = BasisAdequacyPayload {
        level: gam::families::fit_orchestration::drivers::BASIS_ADEQUACY_NOTE_LEVEL,
        basis_checks: rows
            .into_iter()
            .map(|row| BasisAdequacyRowPayload {
                name: row.name,
                term_idx: row.term_idx,
                basis_dim: row.basis_dim,
                nullspace_dim: row.nullspace_dim,
                edf: row.edf,
                enrichment_dim: row.enrichment_dim,
                enrichment_rank: row.enrichment_rank,
                statistic: row.statistic,
                p_value: row.p_value,
                provenance: row.provenance.label(),
            })
            .collect(),
    };
    serde_json::to_string(&payload)
        .map_err(|err| format!("failed to serialize basis adequacy: {err}"))
}

/// [`gam::inference::debiased_functional::debiased_functional`] with the training data `rows`.
/// `queries` holds the row of a point or the two rows of a contrast.
#[pyfunction(signature = (model, rows, target, queries = None, weights = None, deriv_var = None))]
fn model_debiased_functional(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    rows: PyRef<'_, PyEncodedTable>,
    target: String,
    queries: Option<PyRef<'_, PyEncodedTable>>,
    weights: Option<PyReadonlyArray1<'_, f64>>,
    deriv_var: Option<String>,
) -> PyResult<Py<PyDict>> {
    use gam::inference::debiased_functional::{DebiasedFunctionalTarget, debiased_functional};
    let model = Arc::clone(&model.model);
    let training = rows.training_rows(py, &model)?;
    let queries = queries.map(|queries| queries.for_model(py, &model)).transpose()?;
    let weights = weights.map(|weights| weights.as_array().to_owned());
    let report = detach_py_result(py, "model_debiased_functional", move || {
        let target = DebiasedFunctionalTarget::new(
            &target,
            queries.as_ref(),
            weights.as_ref().map(|weights| weights.view()),
            deriv_var.as_deref(),
        )?;
        debiased_functional(&model, &training, &target)
    })?;
    let out = PyDict::new(py);
    out.set_item("target", report.target)?;
    out.set_item("theta_plugin", report.theta_plugin)?;
    out.set_item("theta_debiased", report.theta_debiased)?;
    out.set_item("se", report.se)?;
    out.set_item("penalty_bias", report.penalty_bias)?;
    out.set_item("ci_lower", report.ci_lower)?;
    out.set_item("ci_upper", report.ci_upper)?;
    out.set_item("ci_level", report.ci_level)?;
    Ok(out.unbind())
}

/// A term's partial effect with pointwise and simultaneous bands at `level`,
/// from `gam_predict::partial_effect::partial_effect` — the function the CLI's
/// `partial-effect` command also reads.
#[pyfunction]
fn model_partial_effect<'py>(
    py: Python<'py>,
    model: PyRef<'_, PyFittedModel>,
    term: String,
    grid: Option<PyReadonlyArray2<'py, f64>>,
    n_points: usize,
    level: f64,
) -> PyResult<PyObject> {
    use gam::inference::partial_dependence::PartialDependenceGrid;
    let model = Arc::clone(&model.model);
    let grid = match grid {
        Some(points) => PartialDependenceGrid::Explicit(points.as_array().to_owned()),
        None => PartialDependenceGrid::TrainingRange { n_points },
    };
    detach_to_py(py, "model_partial_effect", move || {
        let effect = gam_predict::partial_effect::partial_effect(&model, &term, grid, level)?;
        Ok(effect.record())
    })
}

#[pyfunction(signature = (model, rows, term = None))]
fn model_variance_share(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    rows: PyRef<'_, PyEncodedTable>,
    term: Option<String>,
) -> PyResult<Vec<(String, f64)>> {
    let model = Arc::clone(&model.model);
    let dataset = rows.for_model(py, &model)?;
    detach_py_result(py, "model_variance_share", move || {
        model_variance_share_impl(&model, dataset, term)
    })
}

/// Per-term variance share for each non-intercept term block (or the single
/// `term` when supplied), evaluated by
/// `gam_predict::term_diagnostics::term_variance_shares` on the model's
/// mean-block design at the caller's grid rows.
fn model_variance_share_impl(
    model: &FittedModel,
    dataset: EncodedDataset,
    term: Option<String>,
) -> Result<Vec<(String, f64)>, String> {
    let x = gam_predict::partial_effect::standard_mean_design(&model, dataset)?;
    let fit = gam::families::survival::predict::saved_fit_result(model)?;
    let selected: Vec<(String, std::ops::Range<usize>)> = coefficient_layout(model)?
        .term_blocks
        .into_iter()
        .filter(|block| {
            block.kind != "intercept" && term.as_deref().is_none_or(|term| block.name == term)
        })
        .map(|block| (block.name, block.columns))
        .collect();
    gam_predict::term_diagnostics::term_variance_shares(x.view(), fit.beta.view(), &selected)
}

#[pyfunction]
fn difference_smooth_rows(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    view: String,
    group: Option<String>,
    pairs: Option<Vec<(String, String)>>,
    n: usize,
    level: Option<f64>,
    simultaneous: bool,
    n_sim: Option<usize>,
    seed: Option<u64>,
    marginalise_random: bool,
    group_means: bool,
    template: Option<PyRef<'_, PyEncodedTable>>,
) -> PyResult<PyObject> {
    let model = Arc::clone(&model.model);
    let template = match template {
        Some(rows) => rows.first_row(&model).map_err(frame_error_to_pyerr)?,
        None => BTreeMap::new(),
    };
    let request = gam::inference::difference_smooth::DifferenceSmoothRequest {
        view,
        group,
        pairs,
        n,
        level,
        simultaneous,
        n_sim,
        seed,
        marginalise_random,
        group_means,
        template,
    };
    detach_to_py(py, "difference_smooth_rows", move || {
        gam_predict::partial_effect::difference_smooth(&model, request)
    })
}

/// [`shared_precision_updates`] of `{"models": [key per model], "groups": [...]}`.
#[pyfunction]
fn cross_fit_shared_precision_groups(
    py: Python<'_>,
    models: Vec<PyRef<'_, PyFittedModel>>,
    request_json: &str,
) -> PyResult<PyObject> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Request {
        models: Vec<serde_json::Value>,
        groups: Vec<SharedPrecisionGroup>,
    }
    let request: Request = serde_json::from_str(request_json)
        .map_err(|error| py_value_error(format!("not a shared-precision request: {error}")))?;
    if request.models.len() != models.len() {
        return Err(py_value_error(format!(
            "{} names for {} models",
            request.models.len(),
            models.len()
        )));
    }
    let models: Vec<_> = models.iter().map(|model| Arc::clone(&model.model)).collect();
    detach_to_py(py, "cross_fit_shared_precision_groups", move || {
        let named: Vec<_> =
            request.models.into_iter().zip(models.iter().map(|model| &**model)).collect();
        shared_precision_updates(&named, &request.groups)
    })
}
