// ---------------------------------------------------------------------------
// Formula-driven multinomial pipeline (Slice A of #328)
// ---------------------------------------------------------------------------
//
// The high-level `gamfit.fit(data, formula, family='multinomial')` Python
// entry routes through `fit_table`, which calls `fit_multinomial_dataset`
// below. The Rust core
// in `gam::families::multinomial::fit_penalized_multinomial_formula` parses
// the formula, materialises the term-collection design + penalty blocks the
// same way the standard workflow does, one-hot-encodes the categorical
// response, and selects the smoothing parameters by REML.
//
// Round-trip format: `serde_json::to_vec(&MultinomialModelEnvelope { ... })`
// keyed by `model_class = "multinomial"` so the Python `_model.load` path
// can dispatch by inspecting the JSON discriminator without deserialising
// the whole `FittedModel` struct.

// The multinomial persistence envelope (the `model_class`-discriminated wrapper
// that lets the Python load path tell a `MultinomialSavedModel` apart from the
// scalar `FittedModel` payload) is defined once in the core so the CLI and the
// FFI share one on-disk contract.
use gam::families::multinomial::MultinomialModelEnvelope;

/// Fit a penalized multinomial-logit GAM from a Wilkinson formula against an
/// encoded table and return the serde-JSON `MultinomialModelEnvelope` that
/// `gamfit.MultinomialModel` stores under `_model_bytes`.
///
/// `fit_table` calls this when the config family names the multinomial
/// family (`is_multinomial_family_name`), the same predicate the CLI routes
/// on. `fit_config` is the canonical fit-config document every formula family
/// consumes; the typed core request honors `weights` as per-row case weights
/// and rejects fields the softmax family cannot consume (offsets, noise
/// formulas, manual Firth, ...) instead of silently dropping them. An automatic
/// `.` term is expanded with the engine rule every front door shares.
fn fit_multinomial_dataset(
    dataset: &EncodedDataset,
    formula: &str,
    fit_config: &FitConfig,
) -> PyResult<Vec<u8>> {
    let automatic =
        gam::families::fit_orchestration::expand_automatic_fit_formula(formula, dataset, fit_config)
            .map_err(|err| py_value_error(err.to_string()))?;
    // Typed engine path: `EstimationError` → matching `gamfit.*Error`
    // subclass via `estimation_error_to_pyerr` (issue #343). The request
    // carries the same defaults the CLI's `run_fit_multinomial` uses.
    let saved = gam::families::multinomial::fit_penalized_multinomial_formula(
        &gam::families::multinomial::MultinomialFitRequest::new(
            dataset,
            &automatic.formula,
            fit_config,
        ),
    )
    .map_err(estimation_error_to_pyerr)?;
    MultinomialModelEnvelope::new(saved)
        .map_err(estimation_error_to_pyerr)?
        .to_json_bytes()
        .map_err(estimation_error_to_pyerr)
}

/// Predict class probabilities for a saved multinomial model. The returned
/// `(N_new, K)` numpy array column-aligns with `MultinomialSavedModel.class_levels`.
#[pyfunction(signature = (model_bytes, headers, rows))]
fn predict_multinomial_formula_pyfunc<'py>(
    py: Python<'py>,
    model_bytes: Vec<u8>,
    headers: Vec<String>,
    rows: PyRef<'py, PyEncodedTable>,
) -> PyResult<Py<PyArray2<f64>>> {
    rows.require_headers(&headers).map_err(py_value_error)?;
    let dataset = rows.dataset.clone();
    let probs = detach_pyresult(py, "predict_multinomial_formula", move || {
        let envelope = MultinomialModelEnvelope::from_json_bytes(&model_bytes)
            .map_err(estimation_error_to_pyerr)?;
        // Typed engine path: `EstimationError` → matching `gamfit.*Error`
        // subclass via `estimation_error_to_pyerr` (issue #343).
        gam::families::multinomial::predict_multinomial_formula(&envelope.saved, &dataset)
            .map_err(estimation_error_to_pyerr)
    })?;
    Ok(probs.into_pyarray(py).unbind())
}

/// Predict posterior-mean class probabilities WITH integrated per-class
/// standard errors and simplex-clamped confidence bounds for a saved
/// multinomial model (#1101). Returns a dict with `probs`, `prob_se`,
/// `mean_lower`, `mean_upper` (all `(N_new, K)` arrays, columns aligned with
/// `class_levels`) plus the `level` used. Center and spread both come from the
/// same deterministic logistic-normal posterior integral (SPEC 3: the estimand
/// is `E[softmax(η) | data]`, never the plug-in `softmax(E[η])`); a model
/// without stored posterior covariance is a typed error. Every row also carries
/// its measured `mass_defect`, and `declined[row]` is `None` where the row's
/// interval published, or a dict naming why it did not (#1082); a declined row's
/// `prob_se`, `mean_lower` and `mean_upper` are NaN.
#[pyfunction(signature = (model_bytes, headers, rows, level = 0.95))]
fn predict_multinomial_intervals_pyfunc<'py>(
    py: Python<'py>,
    model_bytes: Vec<u8>,
    headers: Vec<String>,
    rows: PyRef<'py, PyEncodedTable>,
    level: f64,
) -> PyResult<Py<PyDict>> {
    rows.require_headers(&headers).map_err(py_value_error)?;
    let dataset = rows.dataset.clone();
    let intervals = detach_pyresult(py, "predict_multinomial_intervals", move || {
        let envelope = MultinomialModelEnvelope::from_json_bytes(&model_bytes)
            .map_err(estimation_error_to_pyerr)?;
        gam::families::multinomial::predict_multinomial_formula_with_intervals(
            &envelope.saved,
            &dataset,
            level,
        )
        .map_err(estimation_error_to_pyerr)
    })?;
    let out = PyDict::new(py);
    out.set_item("level", intervals.level)?;
    out.set_item("probs", intervals.mean.into_pyarray(py))?;
    out.set_item("prob_se", intervals.standard_error.into_pyarray(py))?;
    out.set_item("mean_lower", intervals.mean_lower.into_pyarray(py))?;
    out.set_item("mean_upper", intervals.mean_upper.into_pyarray(py))?;
    // #2296: label the band with the definition actually integrated, so the
    // uncertainty is never presented as something it is not. This used to be
    // the literal `"conditional"` because a multinomial fit persisted only the
    // conditional joint-Laplace covariance; it now persists the first-order
    // ρ-uncertainty correction too (gam#2612), so the answer is the payload's
    // own measured provenance rather than a constant that was true when it was
    // written.
    out.set_item("covariance_source", intervals.covariance_source.as_str())?;
    out.set_item("mass_defect", intervals.mass_defect.into_pyarray(py))?;
    let declined = PyList::empty(py);
    for decline in &intervals.declined {
        match decline {
            None => declined.append(py.None())?,
            Some(gam::families::multinomial::MultinomialIntervalDecline::MassDefectExceedsAlpha {
                mass_defect,
                alpha,
            }) => {
                let item = PyDict::new(py);
                item.set_item("reason", "mass_defect_exceeds_alpha")?;
                item.set_item("mass_defect", *mass_defect)?;
                item.set_item("alpha", *alpha)?;
                declined.append(item)?;
            }
            Some(gam::families::multinomial::MultinomialIntervalDecline::SpreadDeclined(spread)) => {
                let item = PyDict::new(py);
                item.set_item("reason", "negative_variance")?;
                item.set_item("class", spread.class)?;
                item.set_item("variance", spread.variance)?;
                item.set_item("envelope", spread.envelope)?;
                declined.append(item)?;
            }
        }
    }
    out.set_item("declined", declined)?;
    Ok(out.unbind())
}

/// Draw posterior-predictive replicate class assignments for a saved
/// multinomial model on fresh rows (#1101). Each of `n_draws` replicates samples
/// every row's class with its posterior-mean probabilities. Returns a dict with
/// `draws` (an `(n_draws, N_new)` int64 array of class INDICES `0..K`) and
/// `class_levels` (the label list those indices index). Deterministic in `seed`.
#[pyfunction(signature = (model_bytes, headers, rows, n_draws, seed = 0))]
fn posterior_predict_multinomial_pyfunc<'py>(
    py: Python<'py>,
    model_bytes: Vec<u8>,
    headers: Vec<String>,
    rows: PyRef<'py, PyEncodedTable>,
    n_draws: usize,
    seed: u64,
) -> PyResult<Py<PyDict>> {
    rows.require_headers(&headers).map_err(py_value_error)?;
    let dataset = rows.dataset.clone();
    let (draws, class_levels) = detach_pyresult(py, "posterior_predict_multinomial", move || {
        let envelope = MultinomialModelEnvelope::from_json_bytes(&model_bytes)
            .map_err(estimation_error_to_pyerr)?;
        let draws = gam::families::multinomial::posterior_predict_multinomial_formula(
            &envelope.saved,
            &dataset,
            n_draws,
            seed,
        )
        .map_err(estimation_error_to_pyerr)?;
        // Map u32 class indices to i64 for a natural numpy integer dtype.
        let draws_i64 = draws.mapv(|v| v as i64);
        Ok((draws_i64, envelope.saved.class_levels.clone()))
    })?;
    let out = PyDict::new(py);
    out.set_item("draws", draws.into_pyarray(py))?;
    out.set_item("class_levels", class_levels)?;
    Ok(out.unbind())
}

/// Variance-component score-test smooth-significance table for a saved
/// multinomial model (#1101, #3569). Returns a list of dicts, one per
/// `(active class, smooth term)` plus one joint row per term when `K ≥ 3`:
/// `contrast` (`"class"` or `"joint"`), `class` (the active class label, `None`
/// on a joint row), `term`, `edf` (`None` without a stored influence matrix),
/// `ref_df`, `statistic`, `p_value`, and `p_value_unavailable`, the typed
/// reason when the row has no test (its numeric fields are then `None`).
#[pyfunction(signature = (model_bytes))]
fn multinomial_smooth_significance_pyfunc<'py>(
    py: Python<'py>,
    model_bytes: Vec<u8>,
) -> PyResult<Py<pyo3::types::PyList>> {
    use gam::families::multinomial::MultinomialSmoothContrast;
    let envelope = MultinomialModelEnvelope::from_json_bytes(&model_bytes)
        .map_err(estimation_error_to_pyerr)?;
    let rows = envelope
        .saved
        .smooth_significance()
        .map_err(estimation_error_to_pyerr)?;
    let list = pyo3::types::PyList::empty(py);
    for r in rows {
        let row = PyDict::new(py);
        match r.contrast {
            MultinomialSmoothContrast::Class(label) => {
                row.set_item("contrast", "class")?;
                row.set_item("class", label)?;
            }
            MultinomialSmoothContrast::Joint => {
                row.set_item("contrast", "joint")?;
                row.set_item("class", py.None())?;
            }
        }
        row.set_item("term", r.term_label)?;
        row.set_item("edf", r.edf)?;
        match r.test {
            Ok(test) => {
                row.set_item("ref_df", test.ref_df)?;
                row.set_item("statistic", test.statistic)?;
                row.set_item("p_value", test.p_value)?;
                row.set_item("p_value_unavailable", py.None())?;
            }
            Err(reason) => {
                row.set_item("ref_df", py.None())?;
                row.set_item("statistic", py.None())?;
                row.set_item("p_value", py.None())?;
                row.set_item("p_value_unavailable", reason.label())?;
            }
        }
        list.append(row)?;
    }
    Ok(list.unbind())
}

/// Render the summary of a saved multinomial model through
/// `MultinomialSavedModel::summary_text`.
#[pyfunction(signature = (model_bytes))]
fn multinomial_summary_text_pyfunc(model_bytes: Vec<u8>) -> PyResult<String> {
    let envelope = MultinomialModelEnvelope::from_json_bytes(&model_bytes)
        .map_err(estimation_error_to_pyerr)?;
    envelope
        .saved
        .summary_text()
        .map_err(estimation_error_to_pyerr)
}

/// Inspect a multinomial saved-model byte blob and return the class-level
/// metadata needed by `MultinomialModel.summary()` and `.classes_`. Keeping
/// this on the FFI side avoids re-encoding the serde envelope in Python.
#[pyfunction(signature = (model_bytes))]
fn multinomial_model_metadata_pyfunc<'py>(
    py: Python<'py>,
    model_bytes: Vec<u8>,
) -> PyResult<Py<PyDict>> {
    let envelope = MultinomialModelEnvelope::from_json_bytes(&model_bytes)
        .map_err(estimation_error_to_pyerr)?;
    let out = PyDict::new(py);
    out.set_item("formula", &envelope.saved.formula)?;
    out.set_item("class_levels", envelope.saved.class_levels.clone())?;
    out.set_item(
        "reference_class_index",
        envelope.saved.reference_class_index,
    )?;
    out.set_item("p_per_class", envelope.saved.p_per_class)?;
    out.set_item("n_active_classes", envelope.saved.n_active_classes)?;
    let training_headers: Vec<&str> = envelope
        .saved
        .training_schema
        .columns
        .iter()
        .map(|column| column.name.as_str())
        .collect();
    out.set_item("training_headers", training_headers)?;
    out.set_item("training_table_kind", &envelope.saved.training_table_kind)?;
    out.set_item("lambdas", envelope.saved.lambdas.clone())?;
    out.set_item(
        "lambdas_per_block",
        envelope.saved.lambdas_per_block.clone(),
    )?;
    let smooth_term_labels: Vec<String> = envelope
        .saved
        .smooth_term_spans
        .iter()
        .map(|span| span.label.clone())
        .collect();
    out.set_item("smooth_term_labels", smooth_term_labels)?;
    // Per-penalty-component λ labels, parallel to a single class block's λ slice
    // (#1544). With the Marra–Wood double penalty a smooth term emits two
    // components (primary wiggliness + null-space shrinkage), so this is NOT 1:1
    // with `smooth_term_labels`; the summary renderer pairs each λ with the
    // label here component-for-component instead of assuming one λ per term.
    out.set_item("lambda_labels", envelope.saved.lambda_labels.clone())?;
    out.set_item("iterations", envelope.saved.iterations)?;
    // #2612: which estimand this model publishes. `None` is the unbiased
    // penalized-REML mode; a string is the certificate that armed the
    // Jeffreys/Firth proper prior, whose `O(1/n)` pull toward the uniform
    // simplex the coefficients then carry. Exported unconditionally, including
    // the `None` case, because "the prior was disarmed" and "this model predates
    // the field" are different facts and a missing key cannot tell them apart.
    out.set_item(
        "separation_evidence",
        envelope.saved.separation_evidence.clone(),
    )?;
    out.set_item(
        "penalized_neg_log_likelihood",
        envelope.saved.penalized_neg_log_likelihood,
    )?;
    out.set_item("deviance", envelope.saved.deviance)?;
    out.set_item(
        "coefficients_flat",
        envelope.saved.coefficients_flat.clone(),
    )?;
    if let Some(edf) = envelope.saved.edf_per_class.as_ref() {
        out.set_item("edf_per_class", edf.clone())?;
    }
    if let Some(edf_pen) = envelope.saved.edf_per_penalty.as_ref() {
        out.set_item("edf_per_penalty", edf_pen.clone())?;
    }
    Ok(out.unbind())
}
