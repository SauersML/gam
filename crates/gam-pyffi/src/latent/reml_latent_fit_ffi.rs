fn owned_row_major_f64(values: ArrayView2<'_, f64>) -> Array2<f64> {
    Array2::from_shape_fn(values.dim(), |index| values[index])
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

fn posterior_predict_result_to_py(
    py: Python<'_>,
    result: PosteriorPredictResult,
) -> PyResult<Py<PyDict>> {
    let out = PyDict::new(py);
    out.set_item("eta", result.eta.into_pyarray(py))?;
    out.set_item("mean", result.mean.into_pyarray(py))?;
    out.set_item("model_class", result.model_class)?;
    out.set_item("family_kind", result.family_kind)?;
    Ok(out.unbind())
}

#[pyfunction]
fn posterior_predict_table(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    rows: PyRef<'_, PyEncodedTable>,
    samples: PyReadonlyArray2<'_, f64>,
) -> PyResult<Py<PyDict>> {
    let model = Arc::clone(&model.model);
    let dataset = rows.for_model(py, &model)?;
    let samples = owned_row_major_f64(samples.as_array());
    let result = detach_py_result(py, "posterior_predict_table", move || {
        posterior_predict_impl(&model, dataset, samples)
    })?;
    posterior_predict_result_to_py(py, result)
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
        move || {
            posterior_predict_impl(&model, dataset, samples)
                .map(|draws| (draws.eta, draws.mean))
        },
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

/// The estimate, interval and flatness test of the curvature of every `curv(...)` smooth (#944),
/// as JSON. `rows` are the training data, for the refits along the profile.
#[pyfunction]
fn curvature_inference_json(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    rows: PyRef<'_, PyEncodedTable>,
    level: Option<f64>,
) -> PyResult<String> {
    let model = Arc::clone(&model.model);
    let training = rows.training_rows(py, &model)?;
    detach_py_result(py, "curvature_inference_json", move || {
        curvature_inference_dataset_json_impl(&model, &training, level.unwrap_or(0.95))
    })
}

/// The likelihood-ratio test of every penalized smooth (#1063), as JSON. A tested term has every
/// key, and exactly one of `p_value`, `p_value_upper_bound` and `unavailable_reason`. `rows` are
/// the training data, for the null fits.
#[pyfunction]
fn smooth_term_lr_inference_json(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    rows: PyRef<'_, PyEncodedTable>,
) -> PyResult<String> {
    let model = Arc::clone(&model.model);
    let training = rows.training_rows(py, &model)?;
    detach_py_result(py, "smooth_term_lr_inference_json", move || {
        smooth_term_lr_inference_dataset_json_impl(&model, &training)
    })
}

/// #2774 on-demand per-smooth basis-adequacy report: `basis_dim`,
/// `nullspace_dim`, `enrichment_dim`, `enrichment_rank`, `statistic`,
/// `p_value`, `provenance`.
///
/// Unlike `summary_json` (a pure read of what the FIT measured and persisted),
/// this recomputes the report, which means refitting at the model's frozen spec
/// — the residual lack-of-fit score is a function of converged IRLS row state a
/// saved model does not carry. Same data requirement, and for the same reason,
/// as `smooth_term_lr_inference_json`.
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

/// The summary as a Python dict. The saved payload's row-major
/// `covariance_flat` / `covariance_n` pair arrives as one `(n, n)` float64
/// array under `"covariance"`; every other field converts as JSON.
#[pyfunction]
fn summary_payload_from_model(py: Python<'_>, model: PyRef<'_, PyFittedModel>) -> PyResult<PyObject> {
    let serde_json::Value::Object(items) = model.summary_value()? else {
        return Err(category_error(
            gam::ErrorCategory::Internal,
            "model summary payload must be a JSON object".to_string(),
        ));
    };
    let out = PyDict::new(py);
    for (key, value) in items {
        match key.as_str() {
            "covariance_n" => {}
            "covariance_flat" => {
                let covariance = summary_covariance_matrix(items.get("covariance_n"), value)?;
                match covariance {
                    Some(covariance) => out.set_item("covariance", covariance.into_pyarray(py))?,
                    None => out.set_item("covariance", py.None())?,
                }
            }
            _ => out.set_item(key, json_value_to_py(py, value)?.bind(py))?,
        }
    }
    Ok(out.unbind().into_any())
}

/// `covariance_flat` reshaped to its `covariance_n` side. JSON has no
/// non-finite numbers, so serde writes a non-finite entry as `null`; it reads
/// back as NaN. The pair is the one this binding serialized from the typed
/// summary a moment earlier, so a malformed pair is an internal error.
fn summary_covariance_matrix(
    side: Option<&serde_json::Value>,
    flat: &serde_json::Value,
) -> PyResult<Option<Array2<f64>>> {
    let Some(flat) = flat.as_array() else {
        return Ok(None);
    };
    let side = side
        .and_then(serde_json::Value::as_u64)
        .and_then(|side| usize::try_from(side).ok())
        .ok_or_else(|| {
            category_error(
                gam::ErrorCategory::Internal,
                "summary covariance_flat is present without covariance_n".to_string(),
            )
        })?;
    let entries = flat
        .iter()
        .enumerate()
        .map(|(idx, value)| match value {
            serde_json::Value::Null => Ok(f64::NAN),
            _ => value.as_f64().ok_or_else(|| {
                category_error(
                    gam::ErrorCategory::Internal,
                    format!("summary covariance_flat[{idx}] must be a JSON number"),
                )
            }),
        })
        .collect::<PyResult<Vec<f64>>>()?;
    Array2::from_shape_vec((side, side), entries)
        .map(Some)
        .map_err(|err| {
            category_error(
                gam::ErrorCategory::Internal,
                format!("summary covariance_flat does not fill a {side}x{side} matrix: {err}"),
            )
        })
}

#[pyfunction]
fn smoothing_parameters_from_model(py: Python<'_>, model: PyRef<'_, PyFittedModel>) -> PyResult<PyObject> {
    let payload = model.summary_value()?;
    let out = PyDict::new(py);
    let Some(lambdas) = payload.get("lambdas").and_then(serde_json::Value::as_array) else {
        return Ok(out.unbind().into_any());
    };
    for (idx, value) in lambdas.iter().enumerate() {
        let lambda = value.as_f64().ok_or_else(|| {
            py_value_error(format!("summary lambdas[{idx}] must be a JSON number"))
        })?;
        out.set_item(idx, lambda)?;
    }
    Ok(out.unbind().into_any())
}

#[pyfunction]
fn model_group_metadata(py: Python<'_>, model: PyRef<'_, PyFittedModel>) -> PyResult<PyObject> {
    match model.summary_value()?.get("group_metadata") {
        Some(value @ serde_json::Value::Object(_)) => json_value_to_py(py, value),
        _ => Ok(py.None()),
    }
}

#[pyfunction]
fn model_deployment_extensions(py: Python<'_>, model: PyRef<'_, PyFittedModel>) -> PyResult<PyObject> {
    let payload = model.summary_value()?;
    let out = PyList::empty(py);
    let Some(extensions) = payload
        .get("deployment_extensions")
        .and_then(serde_json::Value::as_array)
    else {
        return Ok(out.unbind().into_any());
    };
    for extension in extensions {
        if matches!(extension, serde_json::Value::Object(_)) {
            let py_value = json_value_to_py(py, extension)?;
            out.append(py_value.bind(py))?;
        }
    }
    Ok(out.unbind().into_any())
}

/// The saved-model summary as a JSON value, built from the typed model, with its
/// rendered text under `"text"`: the one Rust renderer `gam summary` prints, so
/// `str(model.summary())` is that same string. The summary rebuilds the term
/// designs in parallel, so it runs on the process pool like every fit.
///
/// A refusal from the engine keeps its typed category across the boundary
/// (gam#4471): the summary's `EstimationError` goes through
/// [`estimation_error_to_pyerr`], never a bare `ValueError` that the Python
/// layer would have to guess a class for. The payload is a struct the binding
/// serializes itself, so a serialization failure is an internal error.
fn summary_payload_value(model: &FittedModel) -> PyResult<serde_json::Value> {
    let summary = gam_runtime::parallel::install(|| saved_model_summary(model))
        .map_err(estimation_error_to_pyerr)?;
    let text = render_summary_text(&summary);
    let mut value = serde_json::to_value(&summary).map_err(|err| {
        category_error(
            gam::ErrorCategory::Internal,
            format!("failed to serialize summary: {err}"),
        )
    })?;
    let serde_json::Value::Object(fields) = &mut value else {
        return Err(category_error(
            gam::ErrorCategory::Internal,
            "model summary payload must be a JSON object".to_string(),
        ));
    };
    fields.insert("text".to_string(), serde_json::Value::String(text));
    Ok(value)
}

fn json_value_to_py(py: Python<'_>, value: &serde_json::Value) -> PyResult<PyObject> {
    match value {
        serde_json::Value::Null => Ok(py.None()),
        serde_json::Value::Bool(value) => value.into_py_any(py),
        serde_json::Value::Number(value) => {
            if let Some(value) = value.as_i64() {
                return value.into_py_any(py);
            }
            if let Some(value) = value.as_u64() {
                return value.into_py_any(py);
            }
            let value = value
                .as_f64()
                .ok_or_else(|| py_value_error("JSON number is not representable".to_string()))?;
            value.into_py_any(py)
        }
        serde_json::Value::String(value) => value.as_str().into_py_any(py),
        serde_json::Value::Array(values) => {
            let out = PyList::empty(py);
            for value in values {
                let py_value = json_value_to_py(py, value)?;
                out.append(py_value.bind(py))?;
            }
            Ok(out.unbind().into_any())
        }
        serde_json::Value::Object(values) => {
            let out = PyDict::new(py);
            for (key, value) in values {
                let py_value = json_value_to_py(py, value)?;
                out.set_item(key, py_value.bind(py))?;
            }
            Ok(out.unbind().into_any())
        }
    }
}

#[pyfunction]
fn summary_repr(payload: &Bound<'_, PyDict>) -> PyResult<String> {
    let mut fields = Vec::new();
    for key in [
        "formula",
        "family_name",
        "model_class",
        "deviance",
        "reml_score",
    ] {
        if let Some(value) = payload.get_item(key)? {
            let repr = value.repr()?.extract::<String>()?;
            fields.push(format!("{key}={repr}"));
        }
    }
    if let Some(estimator) = summary_estimator_text(payload)? {
        fields.push(format!("estimator={}", estimator.repr()?.extract::<String>()?));
    }
    Ok(format!("Summary({})", fields.join(", ")))
}

/// `convergence.estimator.text`: the words `SummaryEstimator` renders for the
/// objective the fit optimized. `None` for a route that certifies no optimizer.
fn summary_estimator_text<'py>(
    payload: &Bound<'py, PyDict>,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Some(convergence) = payload.get_item("convergence")? else {
        return Ok(None);
    };
    if convergence.is_none() {
        return Ok(None);
    }
    Ok(Some(convergence.get_item("estimator")?.get_item("text")?))
}

#[pyfunction]
fn summary_html(payload: &Bound<'_, PyDict>) -> PyResult<String> {
    // Pure presentation layer; no math. A fitted model's summary carries the
    // one rendered report, which the notebook shows verbatim.
    if let Some(text) = payload.get_item("text")?
        && !text.is_none()
    {
        return Ok(format!(
            "<pre style='font-family: ui-monospace, monospace;'>{}</pre>",
            summary_html_escape(&text.extract::<String>()?)
        ));
    }
    let mut rows = String::new();
    for (key, value) in payload.iter() {
        let key_text = key.str()?.extract::<String>()?;
        if key_text == "coefficients" || key_text == "covariance" {
            continue;
        }
        rows.push_str("<tr>");
        rows.push_str("<th style='text-align:left;padding:0.25rem 0.75rem 0.25rem 0;'>");
        rows.push_str(&summary_html_escape(&key_text));
        rows.push_str("</th><td style='padding:0.25rem 0;'>");
        rows.push_str(&summary_html_escape(&summary_render_value(&value)?));
        rows.push_str("</td></tr>");
    }
    let coefficient_table = summary_render_coefficients_html(payload)?;
    Ok(format!(
        "<div style='font-family: ui-sans-serif, system-ui, sans-serif;'>\
         <h3 style='margin:0 0 0.5rem 0;'>Model Summary</h3>\
         <table style='border-collapse:collapse;'>{rows}</table>\
         {coefficient_table}\
         </div>"
    ))
}

#[pyfunction]
fn coefficient_state_json(py: Python<'_>, model: PyRef<'_, PyFittedModel>) -> PyResult<String> {
    let model = Arc::clone(&model.model);
    detach_py_result(py, "coefficient_state_json", move || {
        coefficient_state_json_impl(&model)
    })
}

#[pyfunction]
fn term_blocks_for_model(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
) -> PyResult<Vec<(String, String, usize, usize)>> {
    let model = Arc::clone(&model.model);
    detach_py_result(py, "term_blocks_for_model", move || term_blocks_for_model_impl(&model))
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
    let rows = detach_py_result(py, "difference_smooth_rows", move || {
        difference_smooth_impl(&model, request)
    })?;
    json_value_to_py(py, &rows)
}

/// Marshalling for [`gam::inference::shared_precision::shared_precision_updates`]
/// (#3523): `request_json` is `{"models": [key per model], "groups": [...]}`.
#[pyfunction]
fn cross_fit_shared_precision_groups_json(
    py: Python<'_>,
    models: Vec<PyRef<'_, PyFittedModel>>,
    request_json: String,
) -> PyResult<String> {
    let models = models
        .iter()
        .map(|model| Arc::clone(&model.model))
        .collect::<Vec<_>>();
    detach_py_result(py, "cross_fit_shared_precision_groups_json", move || {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Request {
            models: Vec<serde_json::Value>,
            groups: Vec<gam::inference::shared_precision::SharedPrecisionGroup>,
        }
        let request: Request = serde_json::from_str(&request_json)
            .map_err(|err| format!("failed to parse shared precision request json: {err}"))?;
        if request.models.len() != models.len() {
            return Err(format!(
                "shared precision request names {} model key(s) for {} model(s)",
                request.models.len(),
                models.len()
            ));
        }
        let fits = request
            .models
            .into_iter()
            .zip(models.iter().map(|model| &**model))
            .collect::<Vec<_>>();
        let updates =
            gam::inference::shared_precision::shared_precision_updates(&fits, &request.groups)?;
        serde_json::to_string(&updates)
            .map_err(|err| format!("failed to serialize shared precision result: {err}"))
    })
}

#[pyfunction]
fn check_payload_from_model(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    rows: PyRef<'_, PyEncodedTable>,
) -> PyResult<PyObject> {
    let model = Arc::clone(&model.model);
    let dataset = &rows.dataset;
    let check = detach_py_result(py, "check_payload_from_model", move || {
        let check = schema_check_encoded(&model, dataset)?;
        serde_json::to_value(check).map_err(|error| error.to_string())
    })?;
    json_value_to_py(py, &check)
}

#[pyfunction]
fn report_html(py: Python<'_>, model: PyRef<'_, PyFittedModel>) -> PyResult<String> {
    let model = Arc::clone(&model.model);
    detach_py_result(py, "report_html", move || report_html_impl(&model))
}

#[pyfunction]
fn diagnostics_from_predictions(
    py: Python<'_>,
    observed: Vec<f64>,
    predicted_mean: Vec<f64>,
) -> PyResult<Py<PyDict>> {
    let diagnostics =
        gam::inference::diagnostics::diagnostics_from_predictions(&observed, &predicted_mean)
            .map_err(py_value_error)?;

    let metrics = PyDict::new(py);
    metrics.set_item("n_obs", diagnostics.n_obs)?;
    metrics.set_item("mae", diagnostics.mae)?;
    metrics.set_item("rmse", diagnostics.rmse)?;
    metrics.set_item("bias", diagnostics.bias)?;
    if let Some(r_squared) = diagnostics.r_squared {
        metrics.set_item("r_squared", r_squared)?;
    }

    let out = PyDict::new(py);
    out.set_item("residuals", PyList::new(py, diagnostics.residuals)?)?;
    out.set_item("metrics", metrics)?;
    Ok(out.unbind())
}

#[pyfunction]
fn auc_from_predictions(observed: Vec<f64>, predicted_mean: Vec<f64>) -> PyResult<f64> {
    gam::inference::diagnostics::auc_from_predictions(&observed, &predicted_mean)
        .map_err(py_value_error)
}

#[pyfunction]
fn brier_from_predictions(observed: Vec<f64>, predicted_mean: Vec<f64>) -> PyResult<f64> {
    gam::inference::diagnostics::brier_from_predictions(&observed, &predicted_mean)
        .map_err(py_value_error)
}

#[pyfunction]
fn log_loss_from_predictions(observed: Vec<f64>, predicted_mean: Vec<f64>) -> PyResult<f64> {
    gam::inference::diagnostics::binary_log_loss_from_predictions(&observed, &predicted_mean)
        .map_err(py_value_error)
}

#[pyfunction]
fn nagelkerke_r2_from_predictions(
    observed: Vec<f64>,
    predicted_mean: Vec<f64>,
    null_mean: f64,
) -> PyResult<Option<f64>> {
    gam::inference::diagnostics::nagelkerke_r_squared_from_predictions(
        &observed,
        &predicted_mean,
        null_mean,
    )
    .map_err(py_value_error)
}

fn gaussian_log_loss_value(
    observed: &[f64],
    predicted_mean: &[f64],
    sigma: &[f64],
) -> PyResult<f64> {
    gam::inference::diagnostics::gaussian_log_loss_from_predictions(observed, predicted_mean, sigma)
        .map_err(py_value_error)
}

#[pyfunction]
fn gaussian_log_loss_from_predictions(
    observed: Vec<f64>,
    predicted_mean: Vec<f64>,
    sigma: Vec<f64>,
) -> PyResult<f64> {
    gaussian_log_loss_value(&observed, &predicted_mean, &sigma)
}

#[pyfunction]
fn gaussian_prediction_scores_from_predictions(
    py: Python<'_>,
    observed: Vec<f64>,
    predicted_mean: Vec<f64>,
    sigma: Vec<f64>,
) -> PyResult<Py<PyDict>> {
    let diag =
        gam::inference::diagnostics::diagnostics_from_predictions(&observed, &predicted_mean)
            .map_err(py_value_error)?;
    let logloss = gaussian_log_loss_value(&observed, &predicted_mean, &sigma)?;

    let out = PyDict::new(py);
    out.set_item("n_obs", diag.n_obs)?;
    out.set_item("rmse", diag.rmse)?;
    out.set_item("mse", diag.rmse * diag.rmse)?;
    out.set_item("mae", diag.mae)?;
    out.set_item("bias", diag.bias)?;
    out.set_item("logloss", logloss)?;
    match diag.r_squared {
        Some(r2) => out.set_item("r2", r2)?,
        None => out.set_item("r2", py.None())?,
    }
    Ok(out.unbind())
}

#[pyfunction(signature = (observed, predicted_mean, null_mean = None))]
fn classification_metrics(
    py: Python<'_>,
    observed: Vec<f64>,
    predicted_mean: Vec<f64>,
    null_mean: Option<f64>,
) -> PyResult<Py<PyDict>> {
    let metrics = gam::inference::diagnostics::classification_metrics_from_predictions(
        &observed,
        &predicted_mean,
        null_mean,
    )
    .map_err(py_value_error)?;
    let out = PyDict::new(py);
    out.set_item("auc", metrics.auc)?;
    out.set_item("pr_auc", metrics.precision_recall_auc)?;
    out.set_item("brier", metrics.brier)?;
    out.set_item("logloss", metrics.log_loss)?;
    match metrics.nagelkerke_r_squared {
        Some(value) => out.set_item("nagelkerke_r2", value)?,
        None => out.set_item("nagelkerke_r2", py.None())?,
    }
    out.set_item("ece", metrics.expected_calibration_error)?;
    Ok(out.unbind())
}

/// Harrell's C-index, NaN when no pair of rows can be compared.
#[pyfunction]
fn survival_concordance(
    event_times: Vec<f64>,
    risk_score: Vec<f64>,
    events: Vec<f64>,
) -> PyResult<f64> {
    if event_times.len() != risk_score.len() || event_times.len() != events.len() {
        return Err(py_value_error(format!(
            "survival_concordance length mismatch: times={} risk={} events={}",
            event_times.len(),
            risk_score.len(),
            events.len()
        )));
    }
    Ok(gam::families::survival::predict::harrell_concordance(&event_times, &events, &risk_score)
        .unwrap_or(f64::NAN))
}

#[pyfunction]
fn survival_score_grid_from_times<'py>(
    py: Python<'py>,
    train_times: Vec<f64>,
) -> PyResult<Py<PyArray1<f64>>> {
    let grid = gam::families::survival::predict::survival_score_grid(&train_times);
    Ok(Array1::from_vec(grid).into_pyarray(py).unbind())
}

/// The marginal (covariate-free) Kaplan-Meier survival curve fit on the
/// training sample, evaluated at `grid`. This is the "null model" baseline
/// [`survival_lifted_metrics_from_predictions`] scores a model's calibrated
/// survival matrix against.
#[pyfunction]
fn survival_null_curve_from_train<'py>(
    py: Python<'py>,
    train_times: Vec<f64>,
    train_events: Vec<f64>,
    grid: Vec<f64>,
) -> PyResult<Py<PyArray1<f64>>> {
    if train_times.len() != train_events.len() {
        return Err(py_value_error(format!(
            "survival_null_curve_from_train length mismatch: times={} events={}",
            train_times.len(),
            train_events.len()
        )));
    }
    let curve = gam::families::survival::predict::KaplanMeier::fit(&train_times, &train_events)
        .on_grid(&grid);
    Ok(Array1::from_vec(curve).into_pyarray(py).unbind())
}

#[pyfunction(signature = (event_times, events, grid, survival_matrix, null_survival_matrix = None))]
fn survival_lifted_metrics_from_predictions<'py>(
    py: Python<'py>,
    event_times: Vec<f64>,
    events: Vec<f64>,
    grid: Vec<f64>,
    survival_matrix: PyReadonlyArray2<'py, f64>,
    null_survival_matrix: Option<PyReadonlyArray2<'py, f64>>,
) -> PyResult<Py<PyDict>> {
    let scores = gam::families::survival::predict::survival_prediction_scores(
        &event_times,
        &events,
        &grid,
        survival_matrix.as_array(),
        null_survival_matrix.as_ref().map(|matrix| matrix.as_array()),
    );
    let out = PyDict::new(py);
    out.set_item("brier", scores.brier)?;
    out.set_item("hazard_quadratic_score", scores.hazard_quadratic_score)?;
    out.set_item("logloss", scores.logloss)?;
    out.set_item("lifted_brier", scores.lifted_brier)?;
    out.set_item("lifted_hazard_quadratic_score", scores.lifted_hazard_quadratic_score)?;
    out.set_item("lifted_logloss", scores.lifted_logloss)?;
    out.set_item("nagelkerke_r2", scores.nagelkerke_r2)?;
    Ok(out.unbind())
}

