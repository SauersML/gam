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

fn sample_impl(
    model: &FittedModel,
    dataset: EncodedDataset,
    samples: Option<usize>,
    seed: Option<u64>,
) -> Result<SamplePayload, String> {
    let cfg = resolve_nuts_config(&model, samples, seed);
    let col_map = dataset.column_map();
    let training_headers = model.training_headers.as_ref();
    let nuts = gam::inference::sample::sample_saved_model(
        &model,
        dataset.values.view(),
        &col_map,
        training_headers,
        &cfg,
    )?;
    build_sample_payload(&model, nuts, &cfg)
}

fn build_sample_payload(
    model: &FittedModel,
    nuts: NutsResult,
    cfg: &NutsConfig,
) -> Result<SamplePayload, String> {
    Ok(SamplePayload {
        coefficient_names: draw_names(model, nuts.samples.ncols())?,
        samples: nuts.samples,
        posterior_mean: nuts.posterior_mean,
        posterior_std: nuts.posterior_std,
        rhat: nuts.rhat,
        ess: nuts.ess,
        converged: nuts.converged,
        config: SampleConfigPayload {
            n_samples: cfg.n_samples,
            n_warmup: nuts.warmup_transitions,
            n_chains: gam::sample::NUTS_CHAINS,
            seed: cfg.seed,
        },
        model_class: prediction_model_class_label(model),
        // The badge is a property of the draws, stamped by the sampler that
        // produced them (gam#2778); nothing here re-derives it from the
        // model class.
        method: nuts.sampler.label().to_string(),
        acceptance_rate: nuts.sampler.acceptance_rate(),
        exact: nuts.sampler.targets_exact_posterior(),
        covariance_source: nuts.covariance.as_str().to_string(),
    })
}

fn difference_smooth_impl(
    model: &FittedModel,
    request: gam::inference::difference_smooth::DifferenceSmoothRequest,
) -> Result<Vec<gam::inference::difference_smooth::DifferenceSmoothRow>, String> {
    let fit = fit_result_from_saved_model_for_prediction(&model)?;
    // The band prices its SEs off the covariance the fit publishes, as
    // `summary()` and `partial_dependence` do (#2779); a fit whose correction
    // is typed unavailable reports the conditional band under that label. The
    // band's critical value reads the same fit-owned reference law as
    // `predict()` intervals: Student-t on n - edf for an estimated dispersion.
    let selected_covariance = gam::inference::effects::select_published_covariance(&fit)
        .map_err(|error| error.to_string())?;
    let payload = model.payload();
    let schema = payload
        .data_schema
        .as_ref()
        .ok_or_else(|| "difference_smooth requires a saved model schema".to_string())?;
    let training_feature_ranges = payload
        .training_feature_ranges
        .as_deref()
        .ok_or_else(|| "difference_smooth requires saved training feature ranges".to_string())?;
    let termspec = payload.resolved_termspec.as_ref().ok_or_else(|| {
        "difference_smooth requires a saved resolved term specification".to_string()
    })?;
    gam::inference::difference_smooth::difference_smooth_report(
        gam::inference::difference_smooth::DifferenceSmoothInputs {
            schema,
            training_feature_ranges,
            termspec,
            beta: fit.beta.view(),
            covariance: selected_covariance.matrix,
            covariance_source: selected_covariance.source,
            reference: gam::inference::interval_reference::IntervalReference::of_fit(&fit)
                .map_err(|error| error.to_string())?,
        },
        request,
        |values| {
            let rows = EncodedDataset {
                headers: schema.columns.iter().map(|column| column.name.clone()).collect(),
                values,
                schema: schema.clone(),
                column_kinds: schema.columns.iter().map(|column| column.kind).collect(),
            };
            gam_predict::partial_effect::standard_mean_design(model, rows)
        },
    )
}

/// One term's #2774 basis-adequacy row, JSON-serialized for the on-demand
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

/// #2774 on-demand basis-adequacy report for a saved model, recomputed from the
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
    // The refit below is a plain standard fit at the frozen spec — no link
    // wiggle and no latent-coordinate estimation — so its row law is the
    // canonical family's whenever the likelihood is.
    let canonical_family =
        gam::families::fit_orchestration::drivers::basis_adequacy_canonical_family(
            &standard.family, false, false,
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

fn report_html_impl(model: &FittedModel) -> Result<String, String> {
    let mut report_input = saved_model_report_input(&model, "<in-memory>".to_string())?;
    report_input.notes.push(
        "Python report currently omits data-dependent diagnostics and smooth plots.".to_string(),
    );
    render_html(&report_input)
}

/// The analytic penalties of `penalties_json` on the latent blocks of `latents_json`.
fn read_analytic_penalties(
    latents_json: &str,
    penalties_json: &str,
) -> Result<AnalyticPenaltyRegistry, String> {
    let parse = |json: &str| serde_json::from_str(json).map_err(|error| error.to_string());
    build_analytic_penalty_registry_from_descriptors(
        Some(&parse(latents_json)?),
        Some(&parse(penalties_json)?),
    )
}

/// How many independent sections a sheaf consistency penalty leaves free: the dimension of
/// its null space.
#[pyfunction]
fn sheaf_harmonic_modes(latents_json: &str, penalties_json: &str) -> PyResult<usize> {
    let registry =
        read_analytic_penalties(latents_json, penalties_json).map_err(py_value_error)?;
    match registry.penalties.as_slice() {
        [AnalyticPenaltyKind::SheafConsistency(penalty)] => {
            penalty.harmonic_modes().map_err(py_value_error)
        }
        _ => Err(py_value_error("expected one sheaf consistency penalty".to_string())),
    }
}

/// Calls `visit` with every penalty and its outer coordinates, which are all zero: the strength
/// that its descriptor gives.
fn each_analytic_penalty(
    latents_json: &str,
    penalties_json: &str,
    mut visit: impl FnMut(&AnalyticPenaltyKind, ArrayView1<'_, f64>),
) -> PyResult<()> {
    let registry =
        read_analytic_penalties(latents_json, penalties_json).map_err(py_value_error)?;
    let rho = Array1::<f64>::zeros(registry.total_rho_count());
    registry.validate_rho(rho.view()).map_err(py_value_error)?;
    for (penalty, (range, ..)) in registry.penalties.iter().zip(registry.rho_layout()) {
        visit(penalty, rho.slice(s![range]));
    }
    Ok(())
}

/// The sum of the penalties at `target`, and its gradient.
#[pyfunction]
fn analytic_penalty_value_grad<'py>(
    py: Python<'py>,
    latents_json: &str,
    penalties_json: &str,
    target: PyReadonlyArray1<'py, f64>,
) -> PyResult<(f64, Bound<'py, PyArray1<f64>>)> {
    let target = target.as_array();
    let mut value = 0.0;
    let mut grad = Array1::<f64>::zeros(target.len());
    each_analytic_penalty(latents_json, penalties_json, |penalty, rho| {
        value += penalty.value(target, rho);
        grad += &penalty.grad_target(target, rho);
    })?;
    Ok((value, grad.into_pyarray(py)))
}

/// The Hessian of the sum of the penalties at `target`, times `v`.
#[pyfunction]
fn analytic_penalty_hvp<'py>(
    py: Python<'py>,
    latents_json: &str,
    penalties_json: &str,
    target: PyReadonlyArray1<'py, f64>,
    v: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (target, v) = (target.as_array(), v.as_array());
    let mut product = Array1::<f64>::zeros(target.len());
    each_analytic_penalty(latents_json, penalties_json, |penalty, rho| {
        product += &penalty.hvp(target, rho, v);
    })?;
    Ok(product.into_pyarray(py))
}

fn parse_fit_config(config_json: Option<&str>) -> Result<FitConfig, String> {
    gam::config_resolve::parse_fit_config_json(config_json)
}

fn request_metadata(request: &FitRequest<'_>) -> (&'static str, &'static str) {
    match request {
        FitRequest::Standard(standard_request) => {
            (standard_request.family.pretty_name(), "standard")
        }
        FitRequest::GaussianLocationScale(_) => {
            ("Gaussian location-scale", "gaussian location-scale")
        }
        FitRequest::BinomialLocationScale(_) => {
            ("Binomial location-scale", "binomial location-scale")
        }
        FitRequest::SurvivalLocationScale(_) => {
            ("Survival location-scale", "survival location-scale")
        }
        FitRequest::SurvivalTransformation(request) => {
            // cause_count is Result<usize, SurvivalError>; on error fall through
            // to the non-competing-risks branches (display-only path).
            let cause_count = gam::families::survival::cause_count_from_event_codes(
                request.spec.event_target.view(),
            )
            .unwrap_or(1);
            if cause_count > 1 {
                ("Cause-specific survival", "competing risks survival")
            } else {
                match request.spec.likelihood_mode {
                    gam::families::survival::construction::SurvivalLikelihoodMode::Weibull => {
                        ("Survival Weibull", "survival")
                    }
                    _ => ("Survival", "survival"),
                }
            }
        }
        FitRequest::BernoulliMarginalSlope(_) => {
            ("Bernoulli marginal-slope", "bernoulli marginal-slope")
        }
        FitRequest::SurvivalMarginalSlope(_) => {
            ("Survival marginal-slope", "survival marginal-slope")
        }
        FitRequest::LatentSurvival(_) => ("Latent survival", "latent survival"),
        FitRequest::LatentBinary(_) => ("Latent binary", "latent binary"),
        FitRequest::TransformationNormal(_) => {
            ("Transformation-normal", "transformation-normal")
        }
        FitRequest::DispersionLocationScale(_) => (
            "Dispersion location-scale",
            "dispersion location-scale",
        ),
    }
}

fn ensure_unique_headers(headers: &[String]) -> Result<(), String> {
    if headers.is_empty() {
        return Err("table must have at least one column".to_string());
    }
    if headers.iter().any(|header| header.trim().is_empty()) {
        return Err("table headers must be non-empty strings".to_string());
    }
    let mut unique_headers = BTreeSet::<String>::new();
    for header in headers {
        if !unique_headers.insert(header.clone()) {
            return Err(format!("duplicate column name '{header}'"));
        }
    }
    Ok(())
}

#[pyfunction]
fn response_column_name(formula: &str) -> Option<String> {
    gam::terms::inference::formula_dsl::formula_response_column(formula)
}

#[cfg(test)]
mod prediction_column_tests {
    use super::*;

    #[test]
    fn ordered_prediction_columns_places_noise_scale_after_mean_columns() {
        // Issue #365 (secondary defect): the fitted location-scale `noise_scale`
        // must be a first-class prediction column reachable from Python and
        // ordered with the other model outputs, not appended arbitrarily after
        // user/id columns. A location-scale prediction emits the standard mean
        // columns plus `noise_scale`; the ordered schema must interleave it
        // right after `mean_upper` (the last preferred mean column) and keep any
        // non-preferred extras behind the preferred block.
        let columns: BTreeMap<String, Vec<f64>> = [
            ("mean_upper", 2.0),
            ("noise_scale", 0.7),
            ("linear_predictor", 1.0),
            ("row_id", 42.0),
            ("mean", 1.1),
            ("std_error", 0.2),
            ("mean_lower", 0.1),
        ]
        .into_iter()
        .map(|(key, value)| (key.to_string(), vec![value]))
        .collect();
        let ordered: Vec<String> = ordered_prediction_column_entries(columns)
            .into_iter()
            .map(|(key, _)| key)
            .collect();
        assert_eq!(
            ordered,
            [
                "linear_predictor",
                "mean",
                "std_error",
                "mean_lower",
                "mean_upper",
                "noise_scale",
                "row_id",
            ],
            "noise_scale must be ordered immediately after the mean columns and \
             before non-preferred extras"
        );
    }
}

fn predict_table_survival(
    model: &FittedModel,
    dataset: &EncodedDataset,
    options: &PyPredictOptions,
) -> Result<TablePrediction, String> {
    if model
        .payload()
        .survival_cause_count
        .is_some_and(|cause_count| cause_count > 1)
    {
        let result = predict_competing_risks_survival_result(model, dataset, options)?;
        return CompetingRisksTable::new(result, options.interval)
            .map(|table| TablePrediction::CompetingRisks(Box::new(table)));
    }
    let result = predict_survival_result(model, dataset, options)?;
    let saved_class = model.predict_model_class();
    let model_class = survival_model_class(result.likelihood_mode, saved_class.name()).to_string();
    Ok(TablePrediction::Survival { model_class, result: Box::new(result) })
}

fn predict_competing_risks_survival_result(
    model: &FittedModel,
    dataset: &EncodedDataset,
    options: &PyPredictOptions,
) -> Result<gam::families::survival::predict::CompetingRisksPredictResult, String> {
    use gam::families::survival::predict::{
        SurvivalPredictEstimand, SurvivalPredictRequest, predict_competing_risks_survival,
        predict_competing_risks_with_band,
    };

    let col_map = dataset.column_map();
    let payload = model.payload();
    let training_headers = payload.training_headers.as_ref();
    let primary_offset =
        resolve_offset_column(dataset, &col_map, payload.offset_column.as_deref())?;
    let noise_offset = ndarray::Array1::<f64>::zeros(dataset.values.nrows());
    let time_grid_slice: Option<&[f64]> = options.time_grid.as_deref();
    let covariance_mode = survival_band_covariance_mode(model, options)?;
    let request = SurvivalPredictRequest {
        model,
        data: dataset.values.view(),
        col_map: &col_map,
        training_headers,
        primary_offset: &primary_offset,
        noise_offset: &noise_offset,
        time_grid: time_grid_slice,
        // Issue #342: uncertainty is requested iff the user passed
        // `interval=`. The inner kernel keeps its own boolean knob — that
        // is an internal cost-control, not a public API flag.
        with_uncertainty: options.interval.is_some(),
        estimand: SurvivalPredictEstimand::PosteriorMean,
    };
    // An interval request also asks the library for the central posterior
    // bands of the surfaces whose law it can invert (gam#3560).
    Ok(match options.interval {
        Some(level) => predict_competing_risks_with_band(request, covariance_mode, level)?,
        None => predict_competing_risks_survival(request, covariance_mode)?,
    })
}

fn predict_survival_result(
    model: &FittedModel,
    dataset: &EncodedDataset,
    options: &PyPredictOptions,
) -> Result<gam::families::survival::predict::SurvivalPredictResult, String> {
    use gam::families::survival::predict::{
        SurvivalPredictEstimand, SurvivalPredictRequest, predict_survival,
        predict_survival_with_band,
    };

    let col_map = dataset.column_map();
    let payload = model.payload();
    let training_headers = payload.training_headers.as_ref();
    let primary_offset =
        resolve_offset_column(dataset, &col_map, payload.offset_column.as_deref())?;
    let supports_noise_offset = matches!(
        gam::families::survival::predict::require_saved_survival_likelihood_mode(model)?,
        gam::families::survival::construction::SurvivalLikelihoodMode::LocationScale
            | gam::families::survival::construction::SurvivalLikelihoodMode::MarginalSlope
    );
    let noise_offset = if supports_noise_offset {
        resolve_offset_column(dataset, &col_map, payload.noise_offset_column.as_deref())?
    } else {
        ndarray::Array1::<f64>::zeros(dataset.values.nrows())
    };
    let time_grid_slice: Option<&[f64]> = options.time_grid.as_deref();
    let request = SurvivalPredictRequest {
        model,
        data: dataset.values.view(),
        col_map: &col_map,
        training_headers,
        primary_offset: &primary_offset,
        noise_offset: &noise_offset,
        time_grid: time_grid_slice,
        // Issue #342: uncertainty is requested iff the user passed
        // `interval=`. The inner kernel keeps its own boolean knob — that
        // is an internal cost-control, not a public API flag.
        with_uncertainty: options.interval.is_some(),
        estimand: SurvivalPredictEstimand::PosteriorMean,
    };
    let covariance_mode = survival_band_covariance_mode(model, options)?;
    // An interval request also asks for the central interval of the posterior
    // law of `S`, which is not `mean ± z·se` (gam#3560).
    Ok(match options.interval {
        Some(level) => predict_survival_with_band(request, covariance_mode, level)?,
        None => predict_survival(request, covariance_mode)?,
    })
}

/// The covariance definition behind a survival prediction's uncertainty: the
/// explicit `covariance_mode` when given (a requirement, refused when the fit
/// cannot supply it), else the definition the saved fit publishes, the same
/// resolution `gam predict` applies. The engine reads it for the band only;
/// the posterior-mean point is always the conditional-posterior mean, so
/// `interval=` never moves it (#2296, #3421).
fn survival_band_covariance_mode(
    model: &FittedModel,
    options: &PyPredictOptions,
) -> Result<gam::families::survival::predict::SurvivalPredictionCovarianceMode, String> {
    use gam::families::survival::predict::{SurvivalPredictionCovarianceMode, saved_fit_result};
    let mode = match options.covariance_mode {
        Some(mode) => mode,
        None => saved_fit_result(model)?.published_covariance_mode(),
    };
    Ok(match mode {
        gam_predict::InferenceCovarianceMode::Conditional => {
            SurvivalPredictionCovarianceMode::Conditional
        }
        gam_predict::InferenceCovarianceMode::SmoothingCorrected => {
            SurvivalPredictionCovarianceMode::SmoothingCorrected
        }
    })
}

#[cfg(test)]
#[path = "../../tests/src_modules/lib_tests.rs"]
mod tests;
