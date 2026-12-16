use super::*;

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

/// Load the columns a fit reads, with grouping columns forced to factors: an
/// untyped file cannot say that a numeric-coded `group(g)` is categorical, as a
/// data frame can.
pub(crate) fn load_fit_dataset(
    path: &Path,
    formula: &str,
    config: &FitConfig,
    response_is_categorical: bool,
) -> CliResult<Dataset> {
    use gam::terms::inference::automatic_formula::{
        formula_has_automatic_term, formula_without_automatic_term,
    };
    let (parsed, columns) = if formula_has_automatic_term(formula)? {
        // `.` ranges over the whole table, and an empty request loads all of it.
        (parse_formula(&formula_without_automatic_term(formula)?)?, Vec::new())
    } else {
        let parsed = parse_formula(formula)?;
        let columns = fit_required_columns(&parsed, config)?.into_iter().collect();
        (parsed, columns)
    };
    let dataset = load_fit_dataset_with_roles(path, &columns, &parsed, response_is_categorical)?;
    require_dataset_rows("fit", path, dataset.values.nrows())?;
    Ok(dataset)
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

/// Fit a formula and save the model. The library resolves, checks and fits the
/// request; this command reads the data, prints and writes the file.
pub(crate) fn run_fit(args: FitArgs) -> CliResult<()> {
    let crate::config_resolve::ResolvedFitRequest {
        formula,
        fit_config,
    } = resolve_fit_invocation(&args)?;
    refuse_swapped_arguments_and_missing_folder(&args, &formula)?;
    let out = args
        .out
        .as_ref()
        .ok_or("fit requires --out; refusing to run a training job that writes no model")?;
    let categorical_response = fit_config
        .family
        .as_deref()
        .is_some_and(gam::families::fit_orchestration::is_multinomial_family_name);
    let dataset = load_fit_dataset(&args.data, &formula, &fit_config, categorical_response)?;
    let model = Model::fit(&formula, &dataset, &fit_config)
        .map_err(|error| CliError::from(error).context("formula fit failed"))?;
    match &model {
        Model::Formula(model) => {
            print_inference_summary(&model.inference_notes, &model.informational_notes);
            print_fit_line(model)?;
        }
        Model::Multinomial(model) => {
            print_inference_summary(&model.inference_notes, &[]);
            print_multinomial_fit_summary(model);
        }
    }
    model.save(out)?;
    cli_out!("saved model: {}", out.display());
    Ok(())
}

/// One line on a finished fit: what was fitted, how it ended and its criterion.
fn print_fit_line(model: &SavedModel) -> CliResult<()> {
    if let Some((_, cascade)) = model.saved_residual_cascade()? {
        cli_out!(
            "residual-cascade fit | levels={} | centers={} | sigma2={:.6e} | log_lambda={:.4} | \
             reml={:.6e}",
            cascade.num_levels(),
            cascade.num_centers(),
            cascade.sigma2,
            cascade.log_lambda(),
            cascade.restricted_loglik,
        );
    } else if let Some(fit) = model.fit_result.as_ref() {
        if let Some(spec) = model.resolved_termspec.as_ref() {
            print_spatial_aniso_scales(spec);
        }
        cli_out!(
            "{} fit | status={} | iterations={} | edf={} | loglik={:.6e} | reml_score={} | raw_reml_score={}",
            model.display_family_name(),
            fit.convergence_evidence().inner_status().label(),
            fit.outer_iterations,
            fit.edf_total()
                .map_or_else(|| "none".to_string(), |edf| format!("{edf:.3}")),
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
