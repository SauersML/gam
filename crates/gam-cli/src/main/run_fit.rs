use super::*;

pub(crate) fn compact_fit_result_for_batch(fit: &mut UnifiedFitResult) {
    // GUARD (#2030): the geometry carrier's optional owned row evidence MUST
    // survive compaction of the in-memory fit: `None` correctly means
    // unavailable, while truncating a present vector would corrupt a valid
    // single-diagonal fit. It is never serialized (a saved model carries no
    // per-row training data), so compaction has nothing to gain from it.
    if let Some(inf) = fit.inference.as_mut() {
        inf.reparam_qs = None;
    }
    // Only the PIRLS diagnostic payload is heavy; every other artifact field
    // is a handful of scalars. Resetting the whole struct to `Default`
    // previously also wiped `criterion_certificate`, which the very next
    // save-time `validate_numeric_finiteness` call requires whenever
    // `outer_iterations > 0` (#934) — every standard `gam fit --out ...`
    // then failed with "outer iterations ran without an analytic
    // stationarity certificate" despite having genuinely converged.
    fit.artifacts.pirls = None;
}

fn read_fit_request_json_file(path: &Path, label: &str) -> Result<String, String> {
    std::fs::read_to_string(path)
        .map_err(|error| format!("failed to read {label} '{}': {error}", path.display()))
}

fn fit_request_document_from_fit_args(
    args: &FitArgs,
) -> Result<crate::config_resolve::FitRequestDocument, String> {
    let formula = args
        .formula_positional
        .as_deref()
        .ok_or_else(|| "fit requires FORMULA when --request is not provided".to_string())?;

    let frailty_kind = args.frailty_kind.map(|kind| match kind {
        FrailtyKindArg::GaussianShift => "gaussian-shift".to_string(),
        FrailtyKindArg::HazardMultiplier => "hazard-multiplier".to_string(),
    });
    let hazard_loading = args.hazard_loading.map(|loading| match loading {
        HazardLoadingArg::Full => "full".to_string(),
        HazardLoadingArg::LoadedVsUnloaded => "loaded-vs-unloaded".to_string(),
    });
    let config = crate::config_resolve::FitRequestConfigDocument {
        baseline_makeham: args.baseline_makeham,
        baseline_rate: args.baseline_rate,
        baseline_scale: args.baseline_scale,
        baseline_shape: args.baseline_shape,
        baseline_target: Some(args.baseline_target.clone()),
        expectile_tau: args.expectile_tau.clone(),
        family: Some(args.family.clone()),
        firth: args.firth.then_some(true),
        frailty_kind,
        frailty_sd: args.frailty_sd,
        hazard_loading,
        slope_formula: args.slope_formula.clone(),
        negative_binomial_theta: args.negative_binomial_theta,
        noise_formula: args.predict_noise.clone(),
        noise_offset: args.noise_offset_column.clone(),
        offset: args.offset_column.clone(),
        scale_dimensions: args.scale_dimensions.then_some(true),
        sigma_time_k: args.sigma_time_k,
        slope_time_k: args.slope_time_k,
        // `None` (flag unset) flows through so the Surv() seam resolves the one
        // canonical default; `Some(mode)` is the explicit request (#2301).
        survival_likelihood: args.survival_likelihood.clone(),
        threshold_time_k: args.threshold_time_k,
        time_basis: Some(args.time_basis.clone()),
        transformation_normal: args.transformation_normal.then_some(true),
        weights: args.weights_column.clone(),
        z_column: args.z_column.clone(),
        residual_columns: (!args.residual_columns.is_empty())
            .then(|| args.residual_columns.clone()),
        ..crate::config_resolve::FitRequestConfigDocument::default()
    };
    crate::config_resolve::FitRequestDocument::new(formula, config)
}

pub(crate) fn resolve_fit_invocation(
    args: &FitArgs,
) -> Result<crate::config_resolve::ResolvedFitRequest, String> {
    if let Some(path) = args.request.as_ref() {
        let raw = read_fit_request_json_file(path, "--request document")?;
        crate::config_resolve::parse_fit_request_json(&raw)
    } else {
        crate::config_resolve::resolve_fit_request_document(fit_request_document_from_fit_args(
            args,
        )?)
    }
}

/// Expand an automatic `.` term against every column of the data file with the
/// same engine rule the library and Python fits use
/// (`gam::families::fit_orchestration::expand_automatic_fit_formula`), and
/// report the fitted formula and any dropped column. Every later step of
/// `gam fit` then sees the explicit formula.
fn expand_cli_automatic_formula(
    args: &FitArgs,
    formula: String,
    fit_config: &FitConfig,
) -> Result<String, String> {
    use gam::terms::inference::automatic_formula::{
        formula_has_automatic_term, formula_without_automatic_term,
    };
    if !formula_has_automatic_term(&formula)? {
        return Ok(formula);
    }
    let explicit = parse_formula(&formula_without_automatic_term(&formula)?)?;
    // `.` ranges over the whole table, so no column projection: an empty
    // request loads every column.
    let dataset = load_fit_dataset_with_roles(&args.data, &[], &explicit, false)?;
    let automatic = gam::families::fit_orchestration::expand_automatic_fit_formula(
        &formula, &dataset, fit_config,
    )
    .map_err(|error| error.to_string())?;
    print_inference_summary(&automatic.notes, &[]);
    Ok(automatic.formula)
}

/// Mistakes that would otherwise show as a syntax error, or only after the fit.
fn refuse_swapped_arguments_and_missing_folder(args: &FitArgs, formula: &str) -> Result<(), String> {
    if !formula.contains('~') && args.data.to_string_lossy().contains('~') {
        return Err("the data file comes first: gam fit DATA FORMULA --out MODEL".to_string());
    }
    match args.out.as_deref().and_then(Path::parent) {
        Some(folder) if !folder.as_os_str().is_empty() && !folder.is_dir() => Err(format!(
            "the folder '{}' given in --out does not exist",
            folder.display()
        )),
        _ => Ok(()),
    }
}

pub(crate) fn run_fit(args: FitArgs) -> CliResult<()> {
    let resolved_invocation = resolve_fit_invocation(&args)?;
    refuse_swapped_arguments_and_missing_folder(&args, &resolved_invocation.formula)?;
    let fit_config = resolved_invocation.fit_config;
    let formula_text =
        expand_cli_automatic_formula(&args, resolved_invocation.formula, &fit_config)?;
    let parsed = parse_formula(&formula_text)?;
    if fit_config.ctn_stage1.is_some() || fit_config.frozen_ctn.is_some() {
        let out = args.out.as_ref().ok_or("CTN fitting requires --out")?;
        let required = gam::inference::ctn::required_fit_columns(&formula_text, &fit_config)?;
        let dataset = load_fit_dataset_with_roles(&args.data, &required.into_iter().collect::<Vec<_>>(), &parsed, false)?;
        let payload = gam::inference::model_payload_builders::fit_formula_to_payload(formula_text, &dataset, &fit_config)?;
        let model = SavedModel::from_payload(payload);
        return Ok(write_model_json(out, &model)?);
    }
    validate_fit_args_preflight(&args, &parsed, &fit_config)?;
    if parse_surv_response(&parsed.response)?.is_some() {
        validate_cli_firth_configuration(CliFirthValidation {
            enabled: fit_config.firth,
            family: LikelihoodSpec::royston_parmar(),
            predict_noise: fit_config.noise_formula.is_some(),
            is_survival: true,
            link_choice: None,
        })?;
        return run_library_formula_fit(&args, &parsed, formula_text, &fit_config);
    }
    // Multinomial is a softmax multi-output family (categorical response, K-1
    // active-class linear predictors): it owns its own dataset load (with the
    // response forced to a factor) and persistence envelope, so dispatch it
    // before the scalar-response standard path. The stale note below about "the
    // CLI has no multinomial family" no longer holds for this early return.
    if fit_config
        .family
        .as_deref()
        .is_some_and(gam::families::fit_orchestration::is_multinomial_family_name)
    {
        return Ok(run_fit_multinomial(&args, &parsed, &formula_text, &fit_config)?);
    }
    // Transformation-normal fits go through the library materializer, which refuses
    // link(...), linkwiggle(...), frailty, a noise formula and marginal-slope
    // settings. It reads neither Firth nor another family, so those are refused here.
    let family_names_transformation_normal = fit_config
        .family
        .as_deref()
        .is_some_and(|name| name.eq_ignore_ascii_case("transformation-normal"));
    if fit_config.transformation_normal || family_names_transformation_normal {
        if fit_config.firth {
            return Err("--firth is not supported for the transformation-normal family".into());
        }
        if !family_names_transformation_normal {
            if let Some(family) = fit_config.family.as_deref() {
                return Err(format!("--transformation-normal conflicts with --family {family}").into());
            }
        }
        return run_library_formula_fit(&args, &parsed, formula_text, &fit_config);
    }
    // Bernoulli marginal-slope fits go through the library materializer, which
    // resolves the probit base link and refuses the settings this family cannot use.
    // It reads no other family, so a family other than this one is refused here.
    if fit_config.slope_formula.is_some() || fit_config.z_column.is_some() {
        if let Some(family) = fit_config.family.as_deref() {
            let canonical = family.to_ascii_lowercase().replace('_', "-");
            if canonical != "bernoulli-marginal-slope" && canonical != "binary-marginal-slope" {
                return Err(format!(
                    "--family {family} is ignored by marginal-slope fitting; select its link in the formula"
                )
                .into());
            }
        }
        return run_library_formula_fit(&args, &parsed, formula_text, &fit_config);
    }
    // Location-scale fits go through the library materializer, like the other
    // specialized families. It reads no Firth setting, so that is refused here.
    if fit_config.noise_formula.is_some() {
        if fit_config.firth {
            return Err(
                "--firth is not supported with --predict-noise location-scale fitting".into(),
            );
        }
        return run_library_formula_fit(&args, &parsed, formula_text, &fit_config);
    }
    // Several expectile levels are one joint location-scale fit, which the
    // library's formula-to-payload service assembles like any location-scale model.
    let joint_expectile = gam::families::fit_orchestration::expectile_levels_for_config(&fit_config)?
        .is_some_and(|levels| levels.len() > 1);
    if joint_expectile {
        return run_library_formula_fit(&args, &parsed, formula_text, &fit_config);
    }
    let requested_columns = fit_required_columns(&parsed, &fit_config)?
        .into_iter()
        .collect::<Vec<_>>();
    // Force `group(g)` / `factor(g)` grouping columns to a factor
    // encoding even when their labels are numeric. An untyped CSV cannot carry
    // the typed-frame categorical sentinel the Python path uses, so without this
    // a numeric-coded grouping column would be demoted to a single continuous
    // ramp — a strictly lower-capacity design than `gamfit.fit` builds for the
    // same data. Bare `+ x` and `s(x)` stay value-inferred, so a continuous
    // integer covariate is untouched.
    let ds = load_fit_dataset_with_roles(&args.data, &requested_columns, &parsed, false)?;
    require_dataset_rows("fit", &args.data, ds.values.nrows())?;
    // The saved payload below is assembled from this table, so it is the one
    // the fit sees: zero-weight rows are deleted, not merely down-weighted.
    let ds = drop_zero_weight_rows(&ds, &fit_config).map_err(|error| error.to_string())?;
    // Every single-parameter formula fit, the expectile estimator included, is
    // owned end-to-end by gam-models; this route adds the CLI's summary lines and
    // its compact saved fit.
    run_canonical_standard_fit(&args, &ds, &parsed, &formula_text, &fit_config)
}

fn standard_fast_path_feature_columns(parsed: &ParsedFormula) -> Vec<String> {
    parsed
        .terms
        .iter()
        .find_map(|term| match term {
            ParsedTerm::Smooth { vars, .. } => Some(vars.clone()),
            _ => None,
        })
        .unwrap_or_default()
}

fn canonical_standard_fit_error(error: WorkflowError) -> CliError {
    let detail = error.to_string();
    if detail.contains("Parameter constraint violation") && detail.contains("no candidate seeds") {
        CliError::from(error).context(
            "standard term fit failed: every candidate fit violates the requested coefficient \
             constraint. Remove the constraint, change its direction/bounds, or check the data. \
             Underlying error",
        )
    } else {
        CliError::from(error).context("standard formula fit failed")
    }
}

fn run_canonical_standard_fit(
    args: &FitArgs,
    dataset: &Dataset,
    parsed: &ParsedFormula,
    formula: &str,
    fit_config: &FitConfig,
) -> CliResult<()> {
    let phase_start = std::time::Instant::now();
    log::debug!(
        "[PHASE] canonical formula fit start n={}",
        dataset.values.nrows()
    );
    let outcome = fit_from_formula_with_notes(formula, dataset, fit_config)
        .map_err(canonical_standard_fit_error)?;
    log::debug!(
        "[PHASE] canonical formula fit end elapsed={:.3}s",
        phase_start.elapsed().as_secs_f64()
    );
    print_inference_summary(
        &outcome.inference_notes.advisories,
        &outcome.inference_notes.informational,
    );

    match outcome.result {
        FitResult::Standard(mut result) => {
            let family = result
                .fit
                .likelihood_family
                .clone()
                .unwrap_or_else(LikelihoodSpec::gaussian_identity);
            print_spatial_aniso_scales(&result.resolvedspec);
            let status = result.fit.convergence_evidence().inner_status().label();
            let iterations = result.fit.outer_iterations;
            let term_count =
                result.resolvedspec.smooth_terms.len() + result.resolvedspec.linear_terms.len();
            let edf = result.fit.edf_total().unwrap_or(f64::NAN);
            let log_likelihood = result.fit.log_likelihood;
            // The comparable criterion reads the null-space metadata that payload
            // assembly derives from the realized penalty topology, so the criterion
            // is printed from the assembled payload, as the library route prints it.
            // Printed before assembly, the fit carried no metadata and the line
            // published the raw criterion under reml_score.
            compact_fit_result_for_batch(&mut result.fit);
            let mut payload = assemble_standard_payload(StandardPayloadInputs {
                formula: formula.to_string(),
                dataset,
                fit_config,
                result,
            })?;
            // The persisted estimator tag, not the requested family string,
            // names an expectile fit: the same `Expectile(tau=...)` the saved
            // summary and Python `family_name` report.
            let (model_label, family_name) = match payload.estimator {
                gam::inference::model::FittedEstimator::Expectile { tau } => (
                    "expectile",
                    gam::inference::model::expectile_display_name(tau),
                ),
                gam::inference::model::FittedEstimator::Likelihood => {
                    ("standard", family.name().to_string())
                }
                // Joint expectile levels route to the library fit above; a
                // standard payload never carries them.
                gam::inference::model::FittedEstimator::ExpectileLocationScale { .. } => {
                    return Err(CliError::Internal {
                        reason: "a standard fit assembled a joint expectile estimator".to_string(),
                    });
                }
            };
            let fit = payload
                .fit_result
                .as_ref()
                .ok_or("standard payload assembly returned no fit result")?;
            cli_out!(
                "{} fit | family={} | status={} | iterations={} | terms={} | edf={:.3} | loglik={:.6e} | reml_score={} | raw_reml_score={}",
                model_label,
                family_name,
                status,
                iterations,
                term_count,
                edf,
                log_likelihood,
                // An exactly-interpolating Gaussian fit has no criterion at
                // all, and a fit without null-space metadata has no comparable
                // one; each absence prints its own words (#2595, #2627).
                gam::report::criterion_row(
                    fit.comparable_reml_score()
                        .map_err(|err| format!("failed to compute comparable REML score: {err}"))?,
                    fit.reml_score(),
                    |value| format!("{value:.6e}"),
                ),
                gam::report::criterion_display(fit.reml_score()),
            );
            if let Some(out) = args.out.as_ref() {
                apply_request_metadata(&mut payload, fit_config, outcome.inference_notes);
                write_payload_json(out, payload)?;
            }
            Ok(())
        }
        FitResult::SplineScan(scan) => {
            let feature_column = standard_fast_path_feature_columns(parsed)
                .into_iter()
                .next()
                .ok_or_else(|| {
                    "canonical spline-scan result has no smooth feature in its formula".to_string()
                })?;
            cli_out!(
                "spline-scan fit | knots={} | edf={:.3} | sigma2={:.6e} | log_lambda={:.4} | reml={:.6e}",
                scan.knots.len(),
                scan.edf(),
                scan.sigma2,
                scan.log_lambda(),
                scan.restricted_loglik,
            );
            if let Some(out) = args.out.as_ref() {
                let mut payload = assemble_spline_scan_payload(
                    formula.to_string(),
                    feature_column,
                    &scan,
                    dataset.schema.clone(),
                    dataset.headers.clone(),
                    dataset.feature_ranges(),
                );
                payload.weight_column = fit_config.weight_column.clone();
                apply_request_metadata(&mut payload, fit_config, outcome.inference_notes);
                write_payload_json(out, payload)?;
            }
            Ok(())
        }
        FitResult::ResidualCascade(cascade) => {
            let feature_columns = standard_fast_path_feature_columns(parsed);
            if feature_columns.is_empty() {
                return Err(
                    "canonical residual-cascade result has no smooth features in its formula"
                        .into(),
                );
            }
            cli_out!(
                "residual-cascade fit | levels={} | centers={} | sigma2={:.6e} | \
                 log_lambda={:.4} | reml={:.6e} | rel_resid={:.2e}",
                cascade.num_levels(),
                cascade.num_centers(),
                cascade.sigma2,
                cascade.log_lambda(),
                cascade.restricted_loglik,
                cascade.certificate.solve_rel_residual,
            );
            if let Some(out) = args.out.as_ref() {
                let mut payload = assemble_residual_cascade_payload(
                    formula.to_string(),
                    feature_columns,
                    &cascade,
                    dataset.schema.clone(),
                    dataset.headers.clone(),
                    dataset.feature_ranges(),
                )?;
                apply_request_metadata(&mut payload, fit_config, outcome.inference_notes);
                write_payload_json(out, payload)?;
            }
            Ok(())
        }
        _ => Err(
            "canonical standard fit returned a non-standard model; specialized formula families \
             must be dispatched before the standard service"
                .into(),
        ),
    }
}

/// Fit a formula through the library's formula-to-payload service, the one the
/// Python bindings use, and save the model. The CLI owns only loading the data
/// and writing the file, so a `--request` document reaches the fit whole.
fn run_library_formula_fit(
    args: &FitArgs,
    parsed: &ParsedFormula,
    formula: String,
    fit_config: &FitConfig,
) -> CliResult<()> {
    let out = args
        .out
        .as_ref()
        .ok_or("fit requires --out; refusing to run a training job that writes no model")?;
    let requested_columns = fit_required_columns(parsed, fit_config)?
        .into_iter()
        .collect::<Vec<_>>();
    let dataset = load_fit_dataset_with_roles(&args.data, &requested_columns, parsed, false)?;
    require_dataset_rows("fit", &args.data, dataset.values.nrows())?;
    let phase_start = std::time::Instant::now();
    log::debug!("[PHASE] formula fit start n={}", dataset.values.nrows());
    let payload = gam::inference::model_payload_builders::fit_formula_to_payload(
        formula,
        &dataset,
        fit_config,
    )
    .map_err(|error| CliError::from(error).context("formula fit failed"))?;
    log::debug!(
        "[PHASE] formula fit end elapsed={:.3}s",
        phase_start.elapsed().as_secs_f64()
    );
    print_inference_summary(&payload.inference_notes, &payload.informational_notes);
    if let Some(fit) = payload.fit_result.as_ref() {
        cli_out!(
            "{} fit | status={} | iterations={} | loglik={:.6e} | reml_score={} | raw_reml_score={}",
            payload.family,
            fit.convergence_evidence().inner_status().label(),
            fit.outer_iterations,
            fit.log_likelihood,
            gam::report::criterion_row(
                fit.comparable_reml_score()
                    .map_err(|err| format!("failed to compute comparable REML score: {err}"))?,
                fit.reml_score(),
                |value| format!("{value:.6e}"),
            ),
            gam::report::criterion_display(fit.reml_score()),
        );
    }
    Ok(write_payload_json(out, payload)?)
}

/// Refuse survival-only settings on a response that is not `Surv(...)`. Only the
/// survival fit path reads them, so on any other response they would be dropped
/// without a word. Both entry points check the resolved configuration, so a
/// `--request` document meets the same refusal as the flags.
fn refuse_survival_only_settings_without_surv(fit_config: &FitConfig) -> Result<(), String> {
    let survival_only = fit_config.baseline_scale.is_some()
        || fit_config.baseline_shape.is_some()
        || fit_config.baseline_rate.is_some()
        || fit_config.baseline_makeham.is_some()
        || fit_config.threshold_time_k.is_some()
        || fit_config.sigma_time_k.is_some()
        || fit_config.slope_time_k.is_some()
        || fit_config.survival_time_anchor.is_some()
        || !fit_config
            .resolved_survival_likelihood()
            .eq_ignore_ascii_case("transformation")
        || !fit_config.baseline_target.trim().eq_ignore_ascii_case("linear")
        || !fit_config.time_basis.trim().eq_ignore_ascii_case("ispline");
    if survival_only {
        return Err("survival-only options require a Surv(entry, exit, event) response".to_string());
    }
    // `--noise-offset-column` is not judged here: the location-scale and
    // marginal-slope materializers read it, and the standard and
    // transformation-normal materializers refuse it, so the library decides it
    // from the same route predicate the fit itself takes.
    Ok(())
}

/// Refuse a family that conflicts with the response. A `Surv(...)` response selects
/// the survival fit path, which reads no family, so any family except royston-parmar
/// would be dropped without a word; royston-parmar names that path and needs a
/// `Surv(...)` response. Both entry points check the resolved configuration.
fn refuse_family_mismatched_with_the_response(
    fit_config: &FitConfig,
    is_survival: bool,
) -> Result<(), String> {
    let royston_parmar = fit_config
        .family
        .as_deref()
        .map(|name| name.eq_ignore_ascii_case("royston-parmar"));
    if is_survival && royston_parmar == Some(false) {
        return Err(
            "--family is ignored by Surv(...) fitting; use survival formula/link options"
                .to_string(),
        );
    }
    if !is_survival && royston_parmar == Some(true) {
        return Err(
            "--family royston-parmar requires a Surv(entry, exit, event) response".to_string(),
        );
    }
    Ok(())
}

pub(crate) fn validate_fit_args_preflight(
    args: &FitArgs,
    parsed: &ParsedFormula,
    fit_config: &FitConfig,
) -> Result<(), String> {
    if args.out.is_none() {
        return Err(
            "fit requires --out; refusing to run a training job that writes no model".to_string(),
        );
    }
    // The flags resolve into the same document a --request supplies, so one set of
    // refusals reads the resolved configuration for both entry points. The family
    // routes (survival, transformation-normal, marginal-slope, location-scale) refuse
    // their own conflicting settings in the library materializers.
    let is_survival = parse_surv_response(&parsed.response)?.is_some();
    refuse_family_mismatched_with_the_response(fit_config, is_survival)?;
    if !is_survival {
        return refuse_survival_only_settings_without_surv(fit_config);
    }
    let likelihood = parse_survival_likelihood_mode(fit_config.resolved_survival_likelihood())?;
    gam::families::fit_orchestration::validate_survival_baseline_config(
        likelihood,
        &fit_config.baseline_target.trim().to_ascii_lowercase(),
        fit_config.baseline_scale,
        fit_config.baseline_shape,
        fit_config.baseline_rate,
        fit_config.baseline_makeham,
    )?;
    validate_time_margin_args(
        "threshold_time_k (--threshold-time-k)",
        fit_config.threshold_time_k,
        fit_config.threshold_time_degree,
    )?;
    validate_time_margin_args(
        "sigma_time_k (--sigma-time-k)",
        fit_config.sigma_time_k,
        fit_config.sigma_time_degree,
    )?;
    validate_time_margin_args(
        "slope_time_k (--slope-time-k)",
        fit_config.slope_time_k,
        fit_config.slope_time_degree,
    )?;
    if fit_config.time_basis.trim().eq_ignore_ascii_case("ispline") {
        parse_survival_time_basis_config(
            &fit_config.time_basis,
            fit_config.time_degree,
            fit_config.time_num_internal_knots,
        )?;
    }
    Ok(())
}

pub(crate) fn validate_time_margin_args(
    flag: &str,
    k: Option<usize>,
    degree: usize,
) -> Result<(), String> {
    if let Some(k) = k {
        let min_k = degree + 1;
        if k < min_k {
            return Err(format!("{flag} must be >= degree + 1 = {min_k}, got {k}"));
        }
    }
    Ok(())
}

pub(crate) fn validate_positive_optional_usize(
    flag: &str,
    value: Option<usize>,
) -> Result<(), String> {
    if matches!(value, Some(0)) {
        return Err(format!("{flag} must be > 0"));
    }
    Ok::<(), _>(())
}

pub(crate) fn smooth_term_primary_column(term: &SmoothTermSpec) -> Option<usize> {
    match &term.basis {
        SmoothBasisSpec::ByVariable { inner, .. }
        | SmoothBasisSpec::FactorSumToZero { inner, .. } => {
            smooth_term_primary_column(&SmoothTermSpec {
                frozen_parametric_residualization: None,
                name: term.name.clone(),
                basis: (**inner).clone(),
                shape: term.shape.clone(),
                joint_null_rotation: None,
            })
        }
        SmoothBasisSpec::BySmooth { smooth, .. } => smooth_term_primary_column(&SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: term.name.clone(),
            basis: (**smooth).clone(),
            shape: term.shape.clone(),
            joint_null_rotation: None,
        }),
        SmoothBasisSpec::FactorSmooth { spec } => {
            if spec.continuous_cols.len() == 1 {
                Some(spec.continuous_cols[0])
            } else {
                None
            }
        }
        SmoothBasisSpec::BSpline1D { feature_col, .. } => Some(*feature_col),
        SmoothBasisSpec::ThinPlate { feature_cols, .. }
        | SmoothBasisSpec::Sphere { feature_cols, .. }
        | SmoothBasisSpec::ConstantCurvature { feature_cols, .. }
        | SmoothBasisSpec::Matern { feature_cols, .. }
        | SmoothBasisSpec::MeasureJet { feature_cols, .. }
        | SmoothBasisSpec::Duchon { feature_cols, .. }
        | SmoothBasisSpec::Pca { feature_cols, .. }
        | SmoothBasisSpec::TensorBSpline { feature_cols, .. } => {
            if feature_cols.len() == 1 {
                Some(feature_cols[0])
            } else {
                None
            }
        }
    }
}

