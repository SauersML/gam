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
    headers: Vec<String>,
    rows: PyRef<'_, PyEncodedTable>,
    samples: PyReadonlyArray2<'_, f64>,
) -> PyResult<Py<PyDict>> {
    let model = Arc::clone(&model.model);
    rows.require_headers(&headers).map_err(py_value_error)?;
    let dataset = rows.dataset.clone();
    let samples = owned_row_major_f64(samples.as_array());
    let result = detach_py_result(py, "posterior_predict_table", move || {
        posterior_predict_encoded_table_impl(&model, dataset, samples)
    })?;
    posterior_predict_result_to_py(py, result)
}

#[pyfunction]
fn posterior_predict_bands_table(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    headers: Vec<String>,
    rows: PyRef<'_, PyEncodedTable>,
    samples: PyReadonlyArray2<'_, f64>,
    level: f64,
) -> PyResult<Py<PyDict>> {
    let model = Arc::clone(&model.model);
    rows.require_headers(&headers).map_err(py_value_error)?;
    let dataset = rows.dataset.clone();
    let samples = owned_row_major_f64(samples.as_array());
    posterior_bands_to_py(
        py,
        "posterior_predict_bands_table",
        move || {
            posterior_predict_encoded_table_impl(&model, dataset, samples)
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

/// #944 curvature-as-an-estimand report for every `curv(...)` constant-curvature
/// smooth in a fitted model: κ̂, its profile-likelihood CI, the interior κ = 0
/// likelihood-ratio flatness test, and the sign-of-CI geometry verdict.
///
/// Unlike `summary_json` (κ̂ only — a pure read), the CI and flatness test
/// re-profile the criterion `V_p(κ)` and so need the model's training data
/// (`headers`/`rows` for its training formula). The fitted κ̂ comes from the
/// model's saved (frozen) `resolved_termspec`; the data only supply the
/// responses/weights/offset the per-κ profile refits need.
#[pyfunction]
fn curvature_inference_json(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    headers: Vec<String>,
    rows: PyRef<'_, PyEncodedTable>,
    level: Option<f64>,
) -> PyResult<String> {
    let model = Arc::clone(&model.model);
    rows.require_headers(&headers).map_err(py_value_error)?;
    let dataset = rows.dataset.clone();
    detach_py_result(py, "curvature_inference_json", move || {
        curvature_inference_dataset_json_impl(&model, dataset, level.unwrap_or(0.95))
    })
}

/// #1063 per-term LR significance report for every penalized smooth term:
/// `statistic_lr`, `ref_df`, `bartlett_factor`, `statistic_corrected`,
/// `p_value_uncorrected`, `p_value_corrected`, `correction_provenance`
/// (`"lawley_lr_fixed_lambda"` | `"none"`), and exactly one of `p_value`,
/// `p_value_upper_bound` or `unavailable_reason` (with `unavailable_message`).
/// Every row carries every key.
///
/// Unlike `summary_json` (Wood rank-truncated **Wald** χ²), this computes a
/// genuine **likelihood-ratio** statistic by a constrained refit dropping each
/// smooth term, then magic-Bartlett-corrects it with the exact Lawley factor.
/// Needs the model's training data (`headers`/`rows`) for the per-term null
/// refits, exactly as `curvature_inference_json` does.
#[pyfunction]
fn smooth_term_lr_inference_json(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    headers: Vec<String>,
    rows: PyRef<'_, PyEncodedTable>,
) -> PyResult<String> {
    let model = Arc::clone(&model.model);
    rows.require_headers(&headers).map_err(py_value_error)?;
    let dataset = rows.dataset.clone();
    detach_py_result(py, "smooth_term_lr_inference_json", move || {
        smooth_term_lr_inference_dataset_json_impl(&model, dataset)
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
    headers: Vec<String>,
    rows: PyRef<'_, PyEncodedTable>,
) -> PyResult<String> {
    let model = Arc::clone(&model.model);
    rows.require_headers(&headers).map_err(py_value_error)?;
    let dataset = rows.dataset.clone();
    detach_py_result(py, "basis_adequacy_json", move || {
        basis_adequacy_dataset_json_impl(&model, dataset)
    })
}

/// #1055 Riesz-representer debiased / Neyman-orthogonal estimate of a smooth
/// functional of a fitted standard GAM model. Requires training `data` to
/// compute per-row score contributions; eligible for Gaussian-identity and any
/// model whose saved fit carries a dense penalized Hessian and weighted Gram.
///
/// `target_spec_json` is a JSON object with:
/// * `"target"` — one of `"point"`, `"contrast"`, `"average_derivative"`,
///   `"average_value"`, `"linear"`.
/// * For `"point"` / `"linear"`: `"x0"` — the query row dict (same column
///   names as training data); the design row at `x0` is evaluated from the
///   saved model's design map.
/// * For `"contrast"`: `"x0"` and `"x1"` — two query row dicts; the
///   functional is `m(x0) − m(x1)`.
/// * For `"average_value"`: uses the value design matrix at the training data
///   rows (already materialized from `headers`/`rows`).
/// * For `"average_derivative"`: uses the basis-DERIVATIVE design `∂φ_j/∂x` at
///   the training rows (built analytically by differentiating each smooth term's
///   basis in closed form and replaying the same frozen identifiability chart),
///   differentiating with respect to the model's single smooth covariate, or the
///   column named by an optional `"deriv_var"` key when the model has smooths
///   over more than one covariate.
/// * Both averaged targets accept an optional `"weights"` key: a list of
///   per-row weights.
///
/// Returns `{"target", "theta_plugin", "theta_debiased", "se",
/// "penalty_bias", "ci_lower", "ci_upper", "ci_level"}`.
#[pyfunction]
fn model_debiased_functional_json(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    headers: Vec<String>,
    rows: PyRef<'_, PyEncodedTable>,
    target_spec_json: String,
) -> PyResult<String> {
    let model = Arc::clone(&model.model);
    rows.require_headers(&headers).map_err(py_value_error)?;
    let dataset = rows.dataset.clone();
    detach_py_result(py, "model_debiased_functional_json", move || {
        model_debiased_functional_dataset_json_impl(&model, dataset, &target_spec_json)
    })
}

/// Build the design row `X(x0)` for a single `point`/`contrast` query under the
/// model's FULL training-schema column layout — the same order as the training
/// design `standard.data` that the saved [`TermCollectionSpec`] indexes into.
///
/// The saved spec resolves each term's feature column by its TRAINING-schema
/// offset (a smooth over the 2nd training column reads data column 1), so the
/// query design must be laid out against that full schema, NOT just the keys of
/// `x0`. Encoding only the `x0` keys put the predictor at position 0 of a
/// 1-column frame, so a model trained from a `[y, x]` frame asked for column 1
/// of 1 column and aborted with "feature column out of bounds" whenever the
/// response column preceded the predictor (#1621) — a silent, column-order
/// dependent failure of `point`/`contrast` for the natural `{y, x}` dataframe.
///
/// `training_headers` is the exact column order the training rows were ingested
/// in (which `standard.data` inherits verbatim). Columns named in `x0` take
/// their query value; every other column — the response and any unreferenced
/// bookkeeping column — is filled with a neutral placeholder that never enters
/// the mean design (the design reads only predictor / `by=` columns; the family
/// is already validated Gaussian/identity, so a continuous-response placeholder
/// always encodes). Every required prediction column must be supplied in `x0`,
/// mirroring `predict`'s input contract, so the plug-in equals `predict(x0)`.
struct DebiasedQueryDesign {
    design_row: ndarray::Array1<f64>,
    affine_offset: f64,
}

fn debiased_query_design_full_schema(
    model: &FittedModel,
    training_headers: &[String],
    x0: &serde_json::Map<String, serde_json::Value>,
    spec: &TermCollectionSpec,
    label: &str,
) -> Result<DebiasedQueryDesign, String> {
    // A partial `x0` cannot define m(x0); it would silently evaluate the
    // unspecified smooths at a placeholder. Reject it up front with a clear
    // message instead of the old out-of-bounds abort.
    let required = model.prediction_required_columns()?;
    let mut missing: Vec<String> = required
        .iter()
        .filter(|name| !x0.contains_key(name.as_str()))
        .cloned()
        .collect();
    if !missing.is_empty() {
        missing.sort();
        return Err(format!(
            "debiased_functional: {label} must specify a value for every model predictor \
             column; missing {missing:?}"
        ));
    }
    let field_for = |value: &serde_json::Value| -> String {
        value
            .as_f64()
            .map(|v| format!("{v}"))
            .or_else(|| value.as_str().map(|s| s.to_string()))
            .unwrap_or_default()
    };
    // One row in the FULL training-header order; "0" placeholder for any column
    // `x0` does not name (response + any extra column). The placeholder never
    // reaches the mean design.
    let row: Vec<String> = training_headers
        .iter()
        .map(|h| x0.get(h).map(field_for).unwrap_or_else(|| "0".to_string()))
        .collect();
    let headers_vec = training_headers.to_vec();
    // Encode against the SAVED schema (correct categorical level codes) WITHOUT
    // the predict-time column projection, so the encoded width and order match
    // `standard.data` exactly — the invariant `build_term_collection_design`
    // relies on.
    let records = string_records_from_rows(&headers_vec, std::slice::from_ref(&row))?;
    let schema = model.require_data_schema()?;
    // Lenient (unseen-OK) encoding for every column that did NOT receive a real
    // query value — i.e. every column not in `required`, which is exactly the
    // set carrying the neutral "0" placeholder (the response + any unreferenced
    // bookkeeping column). Without this, a training frame that carried an
    // unrelated CATEGORICAL bookkeeping column (e.g. a `group`/`color`/`id`
    // label fit under `y ~ s(x)`) would strict-encode that column's "0"
    // placeholder against the saved levels and abort with `unseen level '0'`,
    // re-introducing the very #840 foot-gun `predict` avoids by projecting the
    // frame to the model's columns (`project_frame_to_model_columns`). The
    // placeholder never reaches the mean design, so encoding it as an unknown
    // level is harmless and order-preserving. Random-effect group columns stay
    // lenient too (they may be required yet still want the held-out-group
    // policy), matching the predict-time encode.
    let mut lenient: std::collections::HashSet<String> = training_headers
        .iter()
        .filter(|h| !required.contains(h.as_str()))
        .cloned()
        .collect();
    lenient.extend(model.random_effect_group_columns());
    let policy = UnseenCategoryPolicy::encode_unknown_for_columns(lenient);
    let q_dataset = encode_recordswith_schema(headers_vec, records, schema, policy)?;
    let q_design = build_term_collection_design(q_dataset.values.view(), spec)
        .map_err(|e| format!("debiased_functional: {label} design failed: {e}"))?;
    let qx = q_design
        .design
        .try_to_dense_arc(&format!("debiased_functional {label}"))
        .map_err(|e| format!("debiased_functional: {label} densification failed: {e}"))?;
    if qx.nrows() != 1 {
        return Err(format!(
            "debiased_functional: {label} query produced {} design rows, expected 1",
            qx.nrows()
        ));
    }
    let affine_offset = *q_design.affine_offset.first().ok_or_else(|| {
        format!("debiased_functional: {label} query produced no affine offset row")
    })?;
    if !affine_offset.is_finite() {
        return Err(format!(
            "debiased_functional: {label} query produced a non-finite affine offset"
        ));
    }
    Ok(DebiasedQueryDesign {
        design_row: qx.row(0).to_owned(),
        affine_offset,
    })
}

/// The optional per-row importance weights of an average functional. An
/// absent `"weights"` means unweighted. A present value must be an
/// array of numbers: a malformed entry is refused rather than replaced, which
/// would report a different estimand than the one asked for (#4277).
fn debiased_functional_weights(
    spec_val: &serde_json::Value,
) -> Result<Option<ndarray::Array1<f64>>, String> {
    let entries = match spec_val.get("weights") {
        None => return Ok(None),
        Some(value) => value.as_array().ok_or_else(|| {
            format!("debiased_functional: \"weights\" must be an array of numbers, got {value}")
        })?,
    };
    entries
        .iter()
        .enumerate()
        .map(|(row, value)| {
            value.as_f64().ok_or_else(|| {
                format!("debiased_functional: weights[{row}] must be a number, got {value}")
            })
        })
        .collect::<Result<Vec<_>, _>>()
        .map(|weights| Some(ndarray::Array1::from(weights)))
}

/// The training-frame column an `average_derivative` differentiates, when the
/// caller named one. Resolving a column NAME against a frame is this layer's
/// job; `None` leaves the choice to the model's own smooth terms, which
/// `gam::inference::debiased_functional` resolves (#4550).
fn debiased_functional_derivative_column(
    dataset: &EncodedDataset,
    spec_val: &serde_json::Value,
) -> Result<Option<usize>, String> {
    let Some(value) = spec_val.get("deriv_var") else {
        return Ok(None);
    };
    let name = value.as_str().ok_or_else(|| {
        format!(
            "debiased_functional: average_derivative \"deriv_var\" must be a column \
             name string, got {value}"
        )
    })?;
    dataset
        .column_map()
        .get(name)
        .copied()
        .map(Some)
        .ok_or_else(|| {
            format!(
                "debiased_functional: average_derivative \"deriv_var\" '{name}' \
                 is not a column of the training data"
            )
        })
}

fn model_debiased_functional_dataset_json_impl(
    model: &FittedModel,
    dataset: EncodedDataset,
    target_spec_json: &str,
) -> Result<String, String> {
    use gam::inference::debiased_functional::{DebiasedFunctionalTarget, debiased_functional};

    // #4550: everything below the request is `gam::inference::debiased_functional`.
    // What is left here is the two things that ARE a binding concern: reading the
    // caller's JSON, and encoding a query frame into a design row under the
    // Python frame conventions this crate owns.
    let spec_val: serde_json::Value = serde_json::from_str(target_spec_json)
        .map_err(|e| format!("debiased_functional: invalid target_spec_json: {e}"))?;
    let target_name = spec_val
        .get("target")
        .and_then(|v| v.as_str())
        .ok_or_else(|| {
            "debiased_functional: target_spec_json must contain \"target\"".to_string()
        })?;

    let spec = model
        .payload()
        .resolved_termspec
        .as_ref()
        .ok_or_else(|| {
            "debiased_functional: model is missing resolved_termspec; refit to enable".to_string()
        })?
        .clone();
    // The training-frame column order, before the dataset is handed on. The
    // saved spec resolves every term's feature column by its offset in THIS
    // layout, so a query design must be built against the same full layout and
    // not against the columns `x0` happens to name (#1621).
    let training_headers = dataset.headers.clone();
    let fit_config = postfit_standard_materialization_config(model)?;

    let query_row = |key: &str| -> Result<DebiasedQueryDesign, String> {
        let row_obj = spec_val
            .get(key)
            .ok_or_else(|| {
                format!("debiased_functional: target \"{target_name}\" requires \"{key}\" in spec")
            })?
            .as_object()
            .ok_or_else(|| format!("debiased_functional: \"{key}\" must be an object"))?;
        debiased_query_design_full_schema(model, &training_headers, row_obj, &spec, key)
    };

    // The query designs outlive the target, which borrows their rows.
    let (single, pair) = match target_name {
        "point" | "linear" => (Some(query_row("x0")?), None),
        "contrast" => (None, Some((query_row("x0")?, query_row("x1")?))),
        "average_value" | "average_derivative" => (None, None),
        other => {
            return Err(format!(
                "debiased_functional: unknown target {other:?}; expected one of \
                 \"point\", \"contrast\", \"average_derivative\", \"average_value\", \"linear\""
            ));
        }
    };

    let target = match target_name {
        "point" => {
            let query = single.as_ref().expect("point carries one query row");
            DebiasedFunctionalTarget::Point {
                design_row: query.design_row.view(),
                affine_offset: query.affine_offset,
            }
        }
        "linear" => {
            let query = single.as_ref().expect("linear carries one query row");
            DebiasedFunctionalTarget::Linear {
                design_row: query.design_row.view(),
                affine_offset: query.affine_offset,
            }
        }
        "contrast" => {
            let (row_a, row_b) = pair.as_ref().expect("contrast carries two query rows");
            DebiasedFunctionalTarget::Contrast {
                design_row_a: row_a.design_row.view(),
                affine_offset_a: row_a.affine_offset,
                design_row_b: row_b.design_row.view(),
                affine_offset_b: row_b.affine_offset,
            }
        }
        "average_value" => DebiasedFunctionalTarget::AverageValue {
            weights: debiased_functional_weights(&spec_val)?,
        },
        // An explicit `deriv_var` is a COLUMN NAME, and resolving a name against
        // a frame is this layer's job. Absent, the library resolves the column
        // from the model's own smooth terms.
        _ => DebiasedFunctionalTarget::AverageDerivative {
            weights: debiased_functional_weights(&spec_val)?,
            derivative_column: debiased_functional_derivative_column(&dataset, &spec_val)?,
        },
    };

    let report = debiased_functional(model, &fit_config, &dataset, &target)?;
    let out = serde_json::json!({
        "target": report.target,
        "theta_plugin": report.theta_plugin,
        "theta_debiased": report.theta_debiased,
        "se": report.se,
        "penalty_bias": report.penalty_bias,
        "ci_lower": report.ci_lower,
        "ci_upper": report.ci_upper,
        "ci_level": report.ci_level,
    });
    serde_json::to_string(&out)
        .map_err(|e| format!("debiased_functional: serialization failed: {e}"))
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

fn json_object_to_py_dict(py: Python<'_>, value: &serde_json::Value) -> PyResult<PyObject> {
    let serde_json::Value::Object(items) = value else {
        return Err(py_value_error(
            "model summary payload must be a JSON object".to_string(),
        ));
    };
    let out = PyDict::new(py);
    for (key, value) in items {
        let py_value = json_value_to_py(py, value)?;
        out.set_item(key, py_value.bind(py))?;
    }
    Ok(out.unbind().into_any())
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
    template: Option<BTreeMap<String, String>>,
) -> PyResult<PyObject> {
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
    let model = Arc::clone(&model.model);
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
    headers: Vec<String>,
    rows: PyRef<'_, PyEncodedTable>,
) -> PyResult<PyObject> {
    let model = Arc::clone(&model.model);
    rows.require_headers(&headers).map_err(py_value_error)?;
    let dataset = rows.dataset.clone();
    let payload = detach_py_result(py, "check_payload_from_model", move || {
        let check_json = check_dataset_json_impl(&model, dataset)?;
        serde_json::from_str::<serde_json::Value>(&check_json)
            .map_err(|err| format!("invalid schema check JSON: {err}"))
    })?;
    json_object_to_py_dict(py, &payload)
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
        return Err(PyValueError::new_err(format!(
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
        return Err(PyValueError::new_err(format!(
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

// =========================================================================
// LatentCoord input-location derivative helpers (thin pyffi wrappers).
//
// Each function here is a thin shim over a `*_first_derivative_nd` helper
// in `gam::terms::basis`. The helpers are analytic, closed-form chain rules
// of the underlying basis with respect to the *first* kernel argument
// (the latent coordinate `t`). They share the same analytic machinery the
// kernel-parameter chain (`SpatialLogKappaCoords`) uses, re-pointed at
// `t` instead of at the anisotropy / log-kappa.
// =========================================================================

/// `φ'(r_{n,k})` for the Matérn kernel at every `(row, center)` pair.
/// Returns `(n_rows, n_centers)`. `nu` accepted: `"1/2"`, `"3/2"`, `"5/2"`,
/// `"7/2"`, `"9/2"` (any whitespace stripped).
fn parse_matern_nu_py(context: &str, nu: &str) -> PyResult<MaternNu> {
    match nu.replace(char::is_whitespace, "").as_str() {
        "1/2" | "0.5" => Ok(MaternNu::Half),
        "3/2" | "1.5" => Ok(MaternNu::ThreeHalves),
        "5/2" | "2.5" => Ok(MaternNu::FiveHalves),
        "7/2" | "3.5" => Ok(MaternNu::SevenHalves),
        "9/2" | "4.5" => Ok(MaternNu::NineHalves),
        other => Err(py_value_error(format!(
            "{context}: nu must be one of '1/2','3/2','5/2','7/2','9/2'; got {other:?}"
        ))),
    }
}

/// Full input-location first jet `∂Φ/∂t` of the Matérn kernel under the
/// anisotropic metric `r_A = √(Σ_a w_a (t_a − c_a)²)`.
///
/// Returns a `(n_rows, n_centers, dim)` tensor. `aniso_log_scales` is threaded
/// through the *same* centred-contrast transform the forward `matern_basis`
/// applies, so this jet exactly differentiates the forward design value even
/// when anisotropy is active (issue #437). With `aniso_log_scales = None` the
/// metric is isotropic.
#[pyfunction(signature = (t, centers, length_scale, nu = "3/2", aniso_log_scales = None))]
fn matern_input_location_first_jet<'py>(
    py: Python<'py>,
    t: PyReadonlyArray2<'py, f64>,
    centers: PyReadonlyArray2<'py, f64>,
    length_scale: f64,
    nu: &str,
    aniso_log_scales: Option<Vec<f64>>,
) -> PyResult<Py<PyArray3<f64>>> {
    let nu_parsed = parse_matern_nu_py("matern_input_location_first_jet", nu)?;
    let out = matern_input_location_jet_nd(
        t.as_array(),
        centers.as_array(),
        length_scale,
        nu_parsed,
        aniso_log_scales.as_deref(),
    )
    .map_err(basis_error_to_pyerr)?;
    Ok(out.into_pyarray(py).unbind())
}

/// Full input-location Hessian `∂²Φ/∂t∂tᵀ` of the Matérn kernel under the
/// anisotropic metric. Companion to `matern_input_location_first_jet`;
/// returns a `(n_rows, n_centers, dim, dim)` tensor exactly matching the
/// second derivative of the forward kernel value. `aniso_log_scales` follows
/// the same forward centred-contrast transform.
#[pyfunction(signature = (t, centers, length_scale, nu = "3/2", aniso_log_scales = None))]
fn matern_input_location_hessian<'py>(
    py: Python<'py>,
    t: PyReadonlyArray2<'py, f64>,
    centers: PyReadonlyArray2<'py, f64>,
    length_scale: f64,
    nu: &str,
    aniso_log_scales: Option<Vec<f64>>,
) -> PyResult<Py<PyArray4<f64>>> {
    let nu_parsed = parse_matern_nu_py("matern_input_location_hessian", nu)?;
    let out = matern_input_location_hessian_nd(
        t.as_array(),
        centers.as_array(),
        length_scale,
        nu_parsed,
        aniso_log_scales.as_deref(),
    )
    .map_err(basis_error_to_pyerr)?;
    Ok(out.into_pyarray(py).unbind())
}

// ===========================================================================
// Response-geometry transforms (simplex + sphere)
// ===========================================================================

#[pyfunction]
fn response_geometry_closure<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f64>,
) -> PyResult<Py<PyArray2<f64>>> {
    let arr = values.as_array().to_owned();
    let out = detach_py_result(py, "response_geometry_closure", move || {
        simplex_closure(arr.view())
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction]
fn response_geometry_clr<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f64>,
) -> PyResult<Py<PyArray2<f64>>> {
    let arr = values.as_array().to_owned();
    let out = detach_py_result(py, "response_geometry_clr", move || {
        gam::geometry::simplex::clr(arr.view())
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction(signature = (values, reference = -1))]
fn response_geometry_alr<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f64>,
    reference: isize,
) -> PyResult<Py<PyArray2<f64>>> {
    let arr = values.as_array().to_owned();
    let out = detach_py_result(py, "response_geometry_alr", move || {
        gam::geometry::simplex::alr(arr.view(), reference)
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction(signature = (coords, reference = -1))]
fn response_geometry_inverse_alr<'py>(
    py: Python<'py>,
    coords: PyReadonlyArray2<'py, f64>,
    reference: isize,
) -> PyResult<Py<PyArray2<f64>>> {
    let arr = coords.as_array().to_owned();
    let out = detach_py_result(py, "response_geometry_inverse_alr", move || {
        gam::geometry::simplex::inverse_alr(arr.view(), reference)
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction(signature = (values, weights = None))]
fn response_geometry_simplex_frechet_mean<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f64>,
    weights: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Py<PyArray1<f64>>> {
    let arr = values.as_array().to_owned();
    let w_owned = weights.as_ref().map(|w| w.as_array().to_owned());
    let out = detach_py_result(py, "response_geometry_simplex_frechet_mean", move || {
        simplex_frechet_mean(arr.view(), w_owned.as_ref().map(|w| w.view()))
    })?;
    Ok(Array1::from_vec(out).into_pyarray(py).unbind())
}
