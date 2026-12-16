use super::*;

fn validate_bernoulli_marginal_slope_z_column_variance(
    z_column: &str,
    z: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
) -> Result<(), WorkflowError> {
    if z.len() != weights.len() {
        return Err(WorkflowError::SchemaMismatch {
            reason: format!(
                "z_column '{z_column}' length mismatch for bernoulli-marginal-slope: z={}, weights={}",
                z.len(),
                weights.len()
            ),
        });
    }
    let n = z.len();
    let weight_sum = weights.iter().copied().sum::<f64>();
    if !(weight_sum.is_finite() && weight_sum > 0.0) {
        return Err(WorkflowError::InvalidConfig {
            reason: format!(
                "z_column '{z_column}' cannot be weighted for bernoulli-marginal-slope because the fit data have non-positive or non-finite total weight"
            ),
        });
    }
    let mean = z
        .iter()
        .zip(weights.iter())
        .map(|(&zi, &wi)| wi * zi)
        .sum::<f64>()
        / weight_sum;
    let var = z
        .iter()
        .zip(weights.iter())
        .map(|(&zi, &wi)| wi * (zi - mean) * (zi - mean))
        .sum::<f64>()
        / weight_sum;
    let weighted_sd = var.sqrt();
    // A spread inside the weighted mean's own rounding band `γ_n·max|z|` is
    // arithmetic, not variation: the score is numerically constant.
    let magnitude = z.iter().fold(0.0_f64, |acc, &zi| acc.max(zi.abs()));
    let spread_resolution = gam_linalg::roundoff::accumulation_growth(n) * magnitude;
    if weighted_sd.is_finite() && weighted_sd > spread_resolution {
        return Ok(());
    }

    let mut sorted = z.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    sorted.dedup_by(|a, b| (*a - *b).abs() <= spread_resolution);
    let unique_count = sorted.len();
    let value_summary = match sorted.as_slice() {
        [] => "no observed finite values".to_string(),
        [only] => format!("all {n} values ~= {only:.6}"),
        [first, second] => {
            format!("{unique_count} near-unique values, e.g. {first:.6}, {second:.6}")
        }
        [first, second, ..] => {
            format!("{unique_count} near-unique values, e.g. {first:.6}, {second:.6}, ...")
        }
    };
    Err(WorkflowError::InvalidConfig {
        reason: format!(
            "z_column '{z_column}' has zero weighted variance on the fit data ({value_summary}; weighted_sd={weighted_sd:.6e}, n={n}); bernoulli-marginal-slope cannot identify a covariate-varying slope from a constant score. Check the score column and fit population."
        ),
    })
}

/// Resolve a marginal-slope fit's link from the main formula's `link(...)` and the
/// request's `link` and `flexible_link` arguments (gamfit's `link=` and
/// `flexible_link=`). The calibrated de-nested kernel is probit-only, so another
/// link named in either place, or link parameters that only another link reads,
/// are refused rather than fitted as probit without a word. The returned choice is
/// flexible when either place asks for `flexible(probit)` or `flexible_link` is
/// set; the caller turns that into the default link deviation through
/// [`effectivelinkwiggle_formulaspec`], as every other family does.
pub(super) fn resolve_marginal_slope_link(
    linkspec: Option<&gam_terms::inference::formula_dsl::LinkFormulaSpec>,
    link_argument: Option<&str>,
    flexible_link: bool,
    context: &'static str,
) -> Result<(InverseLink, Option<LinkChoice>), WorkflowError> {
    use gam_terms::inference::formula_dsl::LinkMode;
    let refuse = |refusal| WorkflowError::MarginalSlopeLink { context, refusal };
    let parse = |raw: Option<&str>, flexible: bool| {
        parse_link_choice(raw, flexible).map_err(|error| WorkflowError::InvalidConfig {
            reason: String::from(error),
        })
    };
    let is_probit = |choice: &LinkChoice| {
        choice.mixture_components.is_none() && choice.link == LinkFunction::Probit
    };
    let formula_choice = match linkspec {
        Some(linkspec) => parse(Some(&linkspec.link), false)?,
        None => None,
    };
    if formula_choice.as_ref().is_some_and(|choice| !is_probit(choice)) {
        return Err(refuse(MarginalSlopeLinkRefusal::NonProbit));
    }
    let argument_choice = parse(link_argument, flexible_link)?;
    if let Some(link) = link_argument
        && argument_choice.as_ref().is_some_and(|choice| !is_probit(choice))
    {
        return Err(refuse(MarginalSlopeLinkRefusal::NonProbitArgument {
            link: link.to_string(),
        }));
    }
    if let Some(linkspec) = linkspec {
        validate_marginal_slope_link_parameters(linkspec, context)?;
    }
    let flexible = [&formula_choice, &argument_choice]
        .into_iter()
        .flatten()
        .any(|choice| matches!(choice.mode, LinkMode::Flexible));
    let choice = (formula_choice.is_some() || argument_choice.is_some()).then(|| LinkChoice {
        mode: if flexible {
            LinkMode::Flexible
        } else {
            LinkMode::Strict
        },
        link: LinkFunction::Probit,
        mixture_components: None,
    });
    Ok((InverseLink::Standard(StandardLink::Probit), choice))
}

/// Refuse the formula `link(...)` parameters that only a non-probit link reads.
fn validate_marginal_slope_link_parameters(
    linkspec: &gam_terms::inference::formula_dsl::LinkFormulaSpec,
    context: &'static str,
) -> Result<(), WorkflowError> {
    let refuse = |refusal| WorkflowError::MarginalSlopeLink { context, refusal };
    if linkspec.sas_init.is_some() {
        return Err(refuse(MarginalSlopeLinkRefusal::ForeignParameter {
            parameter: "sas_init",
            requires: "sas",
        }));
    }
    if linkspec.beta_logistic_init.is_some() {
        return Err(refuse(MarginalSlopeLinkRefusal::ForeignParameter {
            parameter: "beta_logistic_init",
            requires: "beta-logistic",
        }));
    }
    if linkspec.mixture_rho.is_some() {
        return Err(refuse(MarginalSlopeLinkRefusal::ForeignParameter {
            parameter: "rho",
            requires: "blended(...)/mixture(...)",
        }));
    }
    Ok(())
}

pub(crate) fn materialize_bernoulli_marginal_slope<'a>(
    parsed: &ParsedFormula,
    data: &'a Dataset,
    col_map: &HashMap<String, usize>,
    config: &FitConfig,
) -> Result<MaterializedModel<'a>, WorkflowError> {
    reject_unrealized_precision_priors(config, "Bernoulli marginal-slope models", false)?;
    let y = resolve_continuous_column(data, col_map, &parsed.response, "response")?;

    if !is_binary_response(y.view()) {
        return Err(WorkflowError::SchemaMismatch {
            reason: "Bernoulli marginal-slope requires a binary {0,1} response".to_string(),
        }
        .into());
    }
    if config.noise_formula.is_some() {
        return Err(WorkflowError::InvalidConfig {
            reason: "Bernoulli marginal-slope cannot also use noise_formula".to_string(),
        }
        .into());
    }

    let slope_formula = config
        .slope_formula
        .as_deref()
        .ok_or_else(|| "a marginal-slope model needs slope_formula, the terms of the score's slope; use '1' for one constant slope".to_string())?;
    // Native CTN composition supplies its generated score before materialization.
    let z_column = config.z_column.as_deref().ok_or_else(|| WorkflowError::InvalidConfig {
            reason: "a marginal-slope model needs z_column, the name of the score column"
                .to_string(),
        })?;

    let (_, parsed_slope) =
        parse_matching_auxiliary_formula(slope_formula, &parsed.response, "slope_formula")?;
    if parsed_slope.linkspec.is_some() {
        return Err(WorkflowError::InvalidConfig {
            reason: "link(...) is not supported inside slope_formula".to_string(),
        }
        .into());
    }
    let (base_link, link_choice) = resolve_marginal_slope_link(
        parsed.linkspec.as_ref(),
        config.link.as_deref(),
        config.flexible_link,
        "bernoulli marginal-slope",
    )?;
    validate_marginal_slope_z_column_exclusion(
        parsed,
        &parsed_slope,
        z_column,
        "Bernoulli marginal-slope",
        "slope_formula",
    )?;
    // The literal-name check above cannot see the score entering the main
    // formula under its canonical alias `z` (gam#2432); the alias is
    // installed a few lines below, so refuse here rather than let the BMS
    // confounding audit report it as a solver failure much later.
    validate_marginal_slope_z_alias_exclusion(
        parsed,
        col_map,
        z_column,
        "Bernoulli marginal-slope",
    )?;

    let mut inference_notes = FitNotes::default();
    // Bernoulli marginal-slope: structurally operator-only at large scale, so
    // flip the hint regardless of n to keep dense fallbacks blocked.
    let policy = resolved_resource_policy(
        config,
        gam_runtime::resource::ProblemHints {
            marginal_slope_large_scale_active: true,
        },
    );
    let aliased_col_map = column_map_with_alias(col_map, "z", z_column);
    let mut marginalspec = build_termspec_with_geometry_and_overrides(
        &parsed.terms,
        data,
        &aliased_col_map,
        &mut inference_notes,
        config.scale_dimensions,
        config.smooth_overrides.as_ref(),
        None,
    )?;
    let mut unidentified_scalar_terms = prune_unidentified_linear_terms_for_marginal_slope(
        &mut marginalspec,
        data,
        "bernoulli marginal-slope marginal formula",
        &mut inference_notes,
    )?;
    let mut slopespec = build_termspec_with_geometry_and_overrides(
        &parsed_slope.terms,
        data,
        &aliased_col_map,
        &mut inference_notes,
        config.scale_dimensions,
        config.smooth_overrides.as_ref(),
        None,
    )?;
    unidentified_scalar_terms.extend(prune_unidentified_linear_terms_for_marginal_slope(
        &mut slopespec,
        data,
        "bernoulli marginal-slope slope_formula",
        &mut inference_notes,
    )?);
    let weights = resolve_fit_weight_column(data, col_map, config.weight_column.as_deref())?;
    let marginal_offset = resolve_offset_column(data, col_map, config.offset_column.as_deref())?;
    let slope_offset =
        resolve_offset_column(data, col_map, config.noise_offset_column.as_deref())?;
    // A flexible link, however it was asked for, is the main formula's default link
    // deviation, the one `linkwiggle()` gives; an explicit `linkwiggle(...)` wins.
    let main_linkwiggle =
        effectivelinkwiggle_formulaspec(parsed.linkwiggle.as_ref(), link_choice.as_ref());
    let routing = route_marginal_slope_deviation_blocks(
        main_linkwiggle.as_ref(),
        parsed_slope.linkwiggle.as_ref(),
    )?;

    // CTN composition is completed by the shared fitted-model service before
    // ordinary outcome materialization. No influence Jacobian is installed.
    let z_idx = resolve_role_col(col_map, z_column, "z")?;
    let z = data.values.column(z_idx).to_owned();
    validate_bernoulli_marginal_slope_z_column_variance(z_column, z.view(), weights.view())?;
    let score_influence_jacobian = None;
    // gam#2924: the residual repair block, read by column name. The columns
    // must be absent from both formulas — a residual feature that also enters
    // a surface would be read twice, once as a covariate and once as drive.
    let residual = if config.residual_columns.is_empty() {
        None
    } else {
        let n = data.values.nrows();
        let mut features = Array2::<f64>::zeros((n, config.residual_columns.len()));
        for (local, name) in config.residual_columns.iter().enumerate() {
            let idx = resolve_role_col(col_map, name, "residual")?;
            features.column_mut(local).assign(&data.values.column(idx));
            validate_marginal_slope_z_column_exclusion(
                parsed,
                &parsed_slope,
                name,
                "Bernoulli marginal-slope residual column",
                "slope_formula",
            )?;
        }
        Some(gam_models_bms_residual_spec(
            config.residual_columns.clone(),
            features,
        ))
    };

    let spec = BernoulliMarginalSlopeTermSpec {
        y,
        weights,
        z,
        base_link,
        marginalspec,
        slopespec,
        marginal_offset,
        slope_offset,
        frailty: config.frailty.clone(),
        score_warp: routing.score_warp,
        link_dev: routing.link_dev,
        latent_z_policy: config.marginal_slope_latent_policy(),
        score_influence_jacobian,
        residual,
        declared_latent_law: config.declared_latent_law_grid()?,
        outer_start_levels: config.outer_start_levels.clone(),
    };

    Ok(MaterializedModel {
        survival_time_basis: None,
        request: FitRequest::BernoulliMarginalSlope(BernoulliMarginalSlopeFitRequest {
            data: data.values.view(),
            spec,
            options: blockwise_fit_options(config),
            kappa_options: config.spatial_optimization.clone(),
            policy,
        }),
        inference_notes,
        unidentified_scalar_terms,
    })
}

fn gam_models_bms_residual_spec(
    columns: Vec<String>,
    features: Array2<f64>,
) -> crate::bms::ResidualRepairSpec {
    crate::bms::ResidualRepairSpec { columns, features }
}
