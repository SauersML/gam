#[pymodule(name = "_rust", gil_used = false)]
fn rust_extension(module: &Bound<'_, PyModule>) -> PyResult<()> {
    gam::init_parallelism();
    // Engine diagnostics go to Python `logging` (the `gamfit` logger), never
    // straight to stderr: silent by default, shown by
    // `logging.getLogger("gamfit").setLevel(logging.DEBUG)`.
    crate::ffi::python_log::install();
    module.add("__doc__", "PyO3 boundary for the gam Rust engine.")?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add("GamfitError", module.py().get_type::<GamfitError>())?;
    module.add("FormulaError", module.py().get_type::<FormulaError>())?;
    module.add("DataError", module.py().get_type::<DataError>())?;
    module.add("ConvergenceError", module.py().get_type::<ConvergenceError>())?;
    module.add("NotFittedError", module.py().get_type::<NotFittedError>())?;
    module.add("InternalError", module.py().get_type::<InternalError>())?;
    module.add("ColumnNotFoundError", module.py().get_type::<ColumnNotFoundError>())?;
    module.add("SchemaMismatchError", module.py().get_type::<SchemaMismatchError>())?;
    // An error without a typed engine variant still answers `error.variant`.
    let base = module.py().get_type::<GamfitError>();
    base.setattr("variant", module.py().None())?;
    base.setattr("category", module.py().None())?;

    module.add_class::<manifold::PyManifold>()?;
    module.add_class::<PyEncodedTable>()?;
    module.add_class::<multinomial::PyMultinomialModel>()?;
    module.add_function(wrap_pyfunction!(sklearn_fit_metadata, module)?)?;
    module.add_function(wrap_pyfunction!(response_column_name, module)?)?;
    module.add_function(wrap_pyfunction!(build_info, module)?)?;
    module.add_function(wrap_pyfunction!(
        crate::ffi::python_log::sync_log_level_from_python,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(survival_curve_at, module)?)?;
    module.add_function(wrap_pyfunction!(survival_chunk_ranges, module)?)?;
    module.add_function(wrap_pyfunction!(write_survival_csv, module)?)?;
    module.add_function(wrap_pyfunction!(encoded_table_from_columns, module)?)?;
    module.add_function(wrap_pyfunction!(encoded_table_from_arrow, module)?)?;
    module.add_function(wrap_pyfunction!(extract_row_ids, module)?)?;
    module.add_function(wrap_pyfunction!(fit_table, module)?)?;
    module.add_class::<PyFittedModel>()?;
    module.add_function(wrap_pyfunction!(student_t_parameters_from_model, module)?)?;
    module.add_function(wrap_pyfunction!(saved_model_kind, module)?)?;
    module.add_function(wrap_pyfunction!(write_saved_model_file, module)?)?;
    module.add_function(wrap_pyfunction!(is_multinomial_family_name, module)?)?;
    module.add_function(wrap_pyfunction!(extend_model_with_group, module)?)?;
    module.add_function(wrap_pyfunction!(validate_formula_json, module)?)?;
    module.add_function(wrap_pyfunction!(predict_table, module)?)?;
    module.add_function(wrap_pyfunction!(transformation_score_table, module)?)?;
    module.add_function(wrap_pyfunction!(latent_conditional_residual_table, module)?)?;
    module.add_function(wrap_pyfunction!(residuals_table, module)?)?;
    module.add_function(wrap_pyfunction!(fit_table_columns, module)?)?;
    module.add_function(wrap_pyfunction!(positional_prediction_headers, module)?)?;
    module.add_function(wrap_pyfunction!(predict_table_conformal, module)?)?;
    // #1098: exact Gaussian full-conformal prediction set (no calibration fold).
    module.add_function(wrap_pyfunction!(predict_table_full_conformal, module)?)?;
    // #1057: posterior-predictive replicate sampling from the fitted model.
    module.add_function(wrap_pyfunction!(generative_replicates, module)?)?;
    module.add_function(wrap_pyfunction!(competing_risks_cif, module)?)?;
    module.add_function(wrap_pyfunction!(sheaf_harmonic_modes, module)?)?;
    module.add_function(wrap_pyfunction!(sample_table, module)?)?;
    module.add_function(wrap_pyfunction!(affine_design_table, module)?)?;
    module.add_class::<basis::PyFixedBasis>()?;
    module.add_function(wrap_pyfunction!(select_topology_table, module)?)?;
    module.add_function(wrap_pyfunction!(stack_topologies_gaussian, module)?)?;
    module.add_function(wrap_pyfunction!(stacked_predictive_mean, module)?)?;
    module.add_function(wrap_pyfunction!(compare_models, module)?)?;
    module.add_function(wrap_pyfunction!(reml::gaussian_weighted_ridge, module)?)?;
    module.add_function(wrap_pyfunction!(reml::gaussian_weighted_ridge_batch, module)?)?;
    module.add_function(wrap_pyfunction!(reml::gaussian_reml_fit, module)?)?;
    module.add_function(wrap_pyfunction!(reml::gaussian_reml_fit_batched, module)?)?;
    module.add_function(wrap_pyfunction!(reml::gaussian_reml_fit_constrained, module)?)?;
    module.add_function(wrap_pyfunction!(reml::gaussian_reml_fit_blocks, module)?)?;
    module.add_function(wrap_pyfunction!(reml::gaussian_reml_fit_blocks_orthogonal, module)?)?;
    module.add_function(wrap_pyfunction!(reml::gaussian_reml_optimize_latent, module)?)?;
    module.add_class::<reml::GaussianRemlState>()?;
    module.add_class::<reml::BatchedGaussianRemlState>()?;
    module.add_class::<reml::ConstrainedGaussianRemlState>()?;
    module.add_class::<reml::BlockGaussianRemlState>()?;
    module.add_function(wrap_pyfunction!(analytic_penalty_value_grad, module)?)?;
    module.add_function(wrap_pyfunction!(analytic_penalty_hvp, module)?)?;
    crate::response_geometry::register(module)?;
    crate::joint_event_ffi::register(module)?;
    crate::event_history_ffi::register(module)?;
    module.add_function(wrap_pyfunction!(posterior_predict_table, module)?)?;
    module.add_function(wrap_pyfunction!(posterior_predict_bands_table, module)?)?;
    module.add_function(wrap_pyfunction!(posterior_draw_bands, module)?)?;
    module.add_function(wrap_pyfunction!(posterior_credible_interval, module)?)?;
    module.add_function(wrap_pyfunction!(curvature_inference_json, module)?)?;
    module.add_function(wrap_pyfunction!(smooth_term_lr_inference_json, module)?)?;
    module.add_function(wrap_pyfunction!(basis_adequacy_json, module)?)?;
    module.add_function(wrap_pyfunction!(model_debiased_functional, module)?)?;
    module.add_function(wrap_pyfunction!(coefficient_state_json, module)?)?;
    module.add_function(wrap_pyfunction!(term_blocks_for_model, module)?)?;
    module.add_function(wrap_pyfunction!(model_partial_effect, module)?)?;
    module.add_function(wrap_pyfunction!(model_variance_share, module)?)?;
    module.add_function(wrap_pyfunction!(difference_smooth_rows, module)?)?;
    module.add_function(wrap_pyfunction!(
        cross_fit_shared_precision_groups_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(check_payload_from_model, module)?)?;
    module.add_function(wrap_pyfunction!(report_html, module)?)?;
    module.add_function(wrap_pyfunction!(diagnostics_from_predictions, module)?)?;
    module.add_function(wrap_pyfunction!(auc_from_predictions, module)?)?;
    module.add_function(wrap_pyfunction!(brier_from_predictions, module)?)?;
    module.add_function(wrap_pyfunction!(log_loss_from_predictions, module)?)?;
    module.add_function(wrap_pyfunction!(nagelkerke_r2_from_predictions, module)?)?;
    module.add_function(wrap_pyfunction!(
        gaussian_log_loss_from_predictions,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        gaussian_prediction_scores_from_predictions,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(classification_metrics, module)?)?;
    module.add_function(wrap_pyfunction!(survival_concordance, module)?)?;
    module.add_function(wrap_pyfunction!(survival_score_grid_from_times, module)?)?;
    module.add_function(wrap_pyfunction!(survival_null_curve_from_train, module)?)?;
    module.add_function(wrap_pyfunction!(
        survival_lifted_metrics_from_predictions,
        module
    )?)?;
    Ok(())
}

fn fit_dataset_impl(
    dataset: &EncodedDataset,
    formula: String,
    mut fit_config: FitConfig,
    warm_start_model: Option<&[u8]>,
) -> Result<Vec<u8>, WorkflowError> {
    // `warm_start_from` (gam#3002): the saved model's certified outer point,
    // resolved against exactly the data and request this fit runs on.
    if let Some(model_bytes) = warm_start_model {
        let prior = load_model_impl(model_bytes).map_err(String::from)?;
        fit_config.warm_start = Some(gam::families::fit_orchestration::resolve_warm_start(
            prior.payload(),
            &formula,
            dataset,
            &fit_config,
        )?);
    }
    let payload = gam::inference::model_payload_builders::fit_formula_to_payload(
        formula,
        dataset,
        &fit_config,
    )?;
    let model = FittedModel::from_payload(payload);
    // A fitted model the engine cannot serialize breaks its own persistence
    // contract; it is not a solver failure of the fit (#2937).
    model.to_saved_bytes().map_err(|err| {
        gam::families::fit_orchestration::WorkflowError::Fit(
            gam::families::fit_orchestration::FitFailure::raised(
                gam::FailureCategory::Invariant,
                format!("failed to serialize model: {err}"),
            ),
        )
    })
}

/// A saved model's bytes, parsed and validated, or the typed refusal that says
/// why they are not a model this binary can read (gam#3008).
fn load_model_impl(
    model_bytes: &[u8],
) -> Result<FittedModel, gam::inference::model::FittedModelError> {
    FittedModel::from_saved_bytes(model_bytes)
}

fn extend_model_with_group_impl(
    model: &FittedModel,
    request_json: &str,
) -> Result<Vec<u8>, String> {
    let mut model = model.clone();
    // Refuse non-standard model classes here rather than leaning on the core
    // guard, so the Python error keeps naming the fine-grained saved-family
    // label (`competing risks survival`, `latent binary`, …) that only the FFI
    // layer's `prediction_model_class_label` reconstructs.
    if !matches!(model.predict_model_class(), PredictModelClass::Standard) {
        return Err(format!(
            "extend_with_group currently supports standard GAM models only; got '{}'",
            prediction_model_class_label(&model)
        ));
    }
    let request: ExtendGroupRequest = serde_json::from_str(request_json)
        .map_err(|err| format!("failed to parse extend_with_group request: {err}"))?;
    // The mutation, its guards and the two save-time validations live in
    // gam-models so the CLI and Rust library callers reach the same capability
    // (SPEC rule 9); this boundary only speaks JSON.
    model.extend_with_group(request)?;
    model
        .to_saved_bytes()
        .map_err(|err| format!("failed to serialize extended model: {err}"))
}

fn validate_formula_dataset_json_impl(
    dataset: &EncodedDataset,
    formula: String,
    config_json: Option<&str>,
) -> Result<String, String> {
    let mut fit_config = parse_fit_config(config_json)?;
    let transformed;
    let mut dataset = dataset;
    if fit_config.ctn_stage1.is_some() || fit_config.frozen_ctn.is_some() {
        (transformed, fit_config) =
            gam::inference::ctn::structural_inputs(&formula, dataset, &fit_config)?;
        dataset = &transformed;
    }
    // Structural-only: validate must NOT fit. The survival baseline-θ resolution
    // (a real BFGS-over-`fit_model` inner fit for location-scale / latent modes)
    // is skipped, so a non-converging baseline fit can no longer surface as a
    // validation error. Metadata (family / model_class / schema) is
    // unchanged by the baseline-θ optimization, so the payload is identical.
    let materialized = materialize_structural(&formula, dataset, &fit_config)?;
    let (family_name, model_class) = request_metadata(&materialized.request);
    let response_column = response_column_name(&formula);
    let payload = ValidationPayload {
        formula,
        family_name: family_name.to_string(),
        model_class: model_class.to_string(),
        response_column,
        columns: dataset.headers.clone(),
        n_rows: dataset.values.nrows(),
        n_columns: dataset.values.ncols(),
    };
    serde_json::to_string(&payload)
        .map_err(|err| format!("failed to serialize validation payload: {err}"))
}

fn predict_encoded_table_impl(
    model: &FittedModel,
    source: &EncodedDataset,
    mut options: PyPredictOptions,
) -> Result<TablePrediction, ModelFrameError> {
    let model_class = model.predict_model_class();
    // A survival prediction evaluates every row at the caller's own times when it
    // supplies them (a study reads each row's own follow-up window, not the
    // whole training range) and at the model's default grid otherwise.
    options.time_grid = match options.time_grid {
        None => default_survival_time_grid_from_model(model, source)
            .map_err(ModelFrameError::Other)?,
        Some(times) => {
            if !matches!(model_class, PredictModelClass::Survival) {
                return Err(ModelFrameError::Other(
                    "time_grid applies to survival models only".to_string(),
                ));
            }
            if times.is_empty() || times.iter().any(|t| !t.is_finite()) {
                return Err(ModelFrameError::Other(
                    "time_grid needs at least one finite time".to_string(),
                ));
            }
            Some(times)
        }
    };
    let dataset = project_to_model_schema(model, source)?;
    let table_options = options.for_table();
    match &options.time_grid {
        Some(times) => gam_predict::predict_survival_surfaces(model, &dataset, &table_options, times)
            .map(|surfaces| TablePrediction::Survival { surfaces, level: options.interval }),
        None => {
            gam_predict::predict_table(model, &dataset, &table_options).map(TablePrediction::Point)
        }
    }
    .map_err(ModelFrameError::Other)
}

/// Full-conformal prediction intervals — no held-out calibration fold required
/// (#1098 / #942 Layers 1 and 3).
///
/// Routes `predict(interval='conformal', training_data=...)` to a certified
/// full-conformal set: the saved model carries only the frozen `p x p` penalty
/// `Sλ`, and the labeled `training_rows` — which must
/// contain the response column — supply the design and responses the set
/// augments. Gaussian-identity, Bernoulli-logit, Poisson-log,
/// negative-binomial-log and Gamma-log standard models are supported, with or
/// without an offset. A Gaussian row's set is that of the fit that re-selects
/// the smoothing strength by REML on the augmented rows, which carries the
/// distribution-free finite-sample ≥`conformal_level` marginal-coverage
/// theorem under the symmetry assumptions below. Bernoulli and Poisson rows
/// re-select every smoothing strength by augmented LAML for each label, and a
/// failed selection is an error. The other GLM rows use the certified augmented refit
/// at the frozen penalty. The returned `conformal_certificate` column is `0` (exact_frozen:
/// representable-f64 membership for the stored affine coefficients), `1`
/// (honest_refit enclosure), or `2` (conservative_frozen enclosure), with
/// negative refusal codes otherwise. Layer-1 coordinates do not claim exact
/// real-valued roots; endpoint flags define membership at their f64 values.
/// Coverage statements require exchangeability and a symmetric fixed basis
/// and penalty construction. Returns
/// the same column payload as `predict_table` plus `conformal_set_components`
/// and that column.
///
/// Raises `FormulaError` for ineligible models (prior weights — pointing to split
/// conformal with `calibration=` — unsupported family, scan-routed, …) and
/// `DataError` for a numerical failure.
#[pyfunction(signature = (model, rows, training_rows, conformal_level=0.9))]
fn predict_table_full_conformal(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    rows: PyRef<'_, PyEncodedTable>,
    training_rows: PyRef<'_, PyEncodedTable>,
    conformal_level: f64,
) -> PyResult<PyObject> {
    use gam_predict::conformal_routes::FullConformalError;
    let model = Arc::clone(&model.model);
    let dataset = rows.for_model(py, &model)?;
    let training = training_rows.for_model(py, &model)?;
    let predicting = Arc::clone(&model);
    let prediction = detach_typed_py_result(
        py,
        "predict_table_full_conformal",
        move || {
            gam_predict::conformal_routes::full_conformal_prediction(
                &predicting,
                &dataset,
                &training,
                &gam_predict::PredictOptions { level: Some(conformal_level), ..Default::default() },
            )
        },
        |error| match error {
            FullConformalError::Failed(message) => DataError::new_err(message),
            refused @ (FullConformalError::PriorWeights { .. }
            | FullConformalError::Unsupported(_)) => FormulaError::new_err(refused.to_string()),
        },
    )?;
    prediction_into_py(py, &model, prediction)
}

/// Synthetic response vectors from the fitted predictive distribution, `(n_draws, n_rows)`
/// (#1057). Draw `first_draw + i` has a random stream of its own, so the draws do not
/// depend on how a caller splits them into calls.
#[pyfunction]
fn generative_replicates<'py>(
    py: Python<'py>,
    model: PyRef<'_, PyFittedModel>,
    rows: PyRef<'_, PyEncodedTable>,
    first_draw: usize,
    n_draws: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let model = Arc::clone(&model.model);
    let dataset = rows.for_model(py, &model)?;
    let draws = detach_py_result(py, "generative_replicates", move || {
        let spec = gam_predict::generative_spec_for_saved_model(&model, &dataset)?;
        gam::inference::generative::sampleobservation_seeded_replicates(
            &spec, first_draw, n_draws, seed,
        )
        .map_err(|error| error.to_string())
    })?;
    Ok(draws.into_pyarray(py))
}

/// A table prediction as the library returned it.
enum TablePrediction {
    Point(gam_predict::Prediction),
    Survival {
        surfaces: gam_predict::SurvivalSurfaces,
        level: Option<f64>,
    },
}

impl TablePrediction {
    fn into_py(self, py: Python<'_>, model: &FittedModel) -> PyResult<PyObject> {
        match self {
            Self::Point(prediction) => prediction_into_py(py, model, prediction),
            Self::Survival { surfaces, level } => {
                survival_surfaces_into_py(py, &prediction_model_class_label(model), surfaces, level)
            }
        }
    }
}

/// Whether the model predicts the probability of each row's own window, and so has no surfaces over
/// a time grid.
fn predicts_own_window(model: &FittedModel) -> bool {
    matches!(
        model.payload().family_state,
        FittedFamily::LatentSurvival { .. } | FittedFamily::LatentBinary { .. }
    )
}

/// Hands a prediction to Python: the facts its shaper reads off the model, the provenance that is
/// set, and `columns` as an insertion-ordered dict of float64 arrays moved without a copy.
fn prediction_into_py(
    py: Python<'_>,
    model: &FittedModel,
    prediction: gam_predict::Prediction,
) -> PyResult<PyObject> {
    let out = PyDict::new(py);
    out.set_item("model_class", prediction_model_class_label(model))?;
    out.set_item("point_column", model.prediction_point_column())?;
    if let Some(curves) = model.expectile_curve_columns() {
        out.set_item("point_columns", curves)?;
    }
    out.set_item("family", family_link_kind(&model_likelihood_spec(model)))?;
    for (key, value) in [
        ("interval_method", prediction.interval_method.as_deref()),
        (
            "covariance_source",
            prediction.uncertainty_covariance.map(|mode| mode.as_str()),
        ),
        (
            "point_covariance_source",
            prediction.point_covariance.map(|mode| mode.as_str()),
        ),
        ("point_covariance_note", prediction.point_note.as_deref()),
    ] {
        if let Some(value) = value {
            out.set_item(key, value)?;
        }
    }
    let columns = PyDict::new(py);
    for (name, values) in prediction.columns {
        columns.set_item(name, values.into_pyarray(py))?;
    }
    out.set_item("columns", columns)?;
    Ok(out.into_any().unbind())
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
    let selected: Vec<(String, std::ops::Range<usize>)> = term_blocks_for_model_impl(model)?
        .into_iter()
        .filter(|(name, kind, _, _)| {
            kind.as_str() != "intercept" && term.as_deref().is_none_or(|t| name.as_str() == t)
        })
        .map(|(name, _, start, end)| (name, start..end))
        .collect();
    gam_predict::term_diagnostics::term_variance_shares(x.view(), fit.beta.view(), &selected)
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
) -> PyResult<Py<PyDict>> {
    let model = Arc::clone(&model.model);
    use gam::inference::partial_dependence::PartialDependenceGrid;
    let grid = match grid {
        Some(points) => PartialDependenceGrid::Explicit(points.as_array().to_owned()),
        None => PartialDependenceGrid::TrainingRange { n_points },
    };
    let effect = detach_py_result(py, "model_partial_effect", move || {
        gam_predict::partial_effect::partial_effect(&model, &term, grid, level)
    })?;
    let record = effect.record();
    let out = PyDict::new(py);
    out.set_item("term", record.term)?;
    out.set_item("grid", effect.table.grid.into_pyarray(py))?;
    out.set_item("axes", record.axes)?;
    let axis_levels = PyList::empty(py);
    for levels in record.axis_levels {
        match levels {
            Some(levels) => {
                let entry = PyDict::new(py);
                entry.set_item("values", levels.values)?;
                entry.set_item("labels", levels.labels)?;
                axis_levels.append(entry)?;
            }
            None => axis_levels.append(py.None())?,
        }
    }
    out.set_item("axis_levels", axis_levels)?;
    out.set_item("axis_values", record.axis_values)?;
    let bands = effect.bands;
    out.set_item("fit", bands.fit.into_pyarray(py))?;
    out.set_item("se", bands.se.into_pyarray(py))?;
    out.set_item("lower", bands.lower.into_pyarray(py))?;
    out.set_item("upper", bands.upper.into_pyarray(py))?;
    out.set_item(
        "simultaneous_lower",
        bands.simultaneous_lower.into_pyarray(py),
    )?;
    out.set_item(
        "simultaneous_upper",
        bands.simultaneous_upper.into_pyarray(py),
    )?;
    out.set_item("level", record.level)?;
    out.set_item("pointwise_critical", record.pointwise_critical)?;
    out.set_item("simultaneous_critical", record.simultaneous_critical)?;
    out.set_item("simulations", record.simulations)?;
    out.set_item("seed", record.seed)?;
    out.set_item("covariance_source", record.covariance_source)?;
    out.set_item("scale", record.scale)?;
    out.set_item("quantity", record.quantity)?;
    out.set_item("contribution", record.contribution)?;
    let held = PyDict::new(py);
    for (column, value) in record.held {
        match value {
            gam_predict::partial_effect::PartialEffectCell::Level(label) => {
                held.set_item(column, label)?
            }
            gam_predict::partial_effect::PartialEffectCell::Number(number) => {
                held.set_item(column, number)?
            }
        }
    }
    out.set_item("held", held)?;
    Ok(out.unbind())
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

