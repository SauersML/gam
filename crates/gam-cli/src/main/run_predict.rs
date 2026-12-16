use super::*;

pub(crate) fn pretty_predict_model_class(class: PredictModelClass) -> &'static str {
    match class {
        PredictModelClass::Standard => "standard",
        PredictModelClass::GaussianLocationScale => "gaussian location-scale",
        PredictModelClass::BinomialLocationScale => "binomial location-scale",
        PredictModelClass::DispersionLocationScale => "dispersion location-scale",
        PredictModelClass::BernoulliMarginalSlope => "bernoulli marginal-slope",
        PredictModelClass::TransformationNormal => "transformation-normal",
        PredictModelClass::Survival => "survival",
    }
}

pub(crate) fn saved_offset_columns(model: &SavedModel) -> (Option<&str>, Option<&str>) {
    (
        model.offset_column.as_deref(),
        model.noise_offset_column.as_deref(),
    )
}

pub(crate) fn effective_predict_offset_columns<'a>(
    model: &'a SavedModel,
    args: &'a PredictArgs,
) -> (Option<&'a str>, Option<&'a str>) {
    (
        args.offset_column
            .as_deref()
            .or(model.offset_column.as_deref()),
        args.noise_offset_column
            .as_deref()
            .or(model.noise_offset_column.as_deref()),
    )
}

/// Resolve the observed likelihood channel consumed by saved ALO.
///
/// Ordinary formulas expose a scalar response name. A survival formula's
/// syntactic response is `Surv(...)`, while its fitted likelihood consumes the
/// persisted event column; diagnose and report must therefore resolve that
/// typed role instead of looking for a literal `Surv(...)` table column.
pub(crate) fn resolve_saved_alo_response_col(
    model: &SavedModel,
    parsed: &ParsedFormula,
    col_map: &HashMap<String, usize>,
) -> Result<usize, String> {
    if model.predict_model_class() == PredictModelClass::Survival {
        let event = model.survival_event.as_ref().ok_or_else(|| {
            "saved survival ALO model is missing its fitted event-column authority".to_string()
        })?;
        Ok(resolve_role_col(col_map, event, "survival event")?)
    } else {
        Ok(resolve_role_col(col_map, &parsed.response, "response")?)
    }
}

/// Resolve `(mean_offset, noise_offset)` for the report path.
///
/// Centralises the lookup of the saved offset/noise-offset column names and
/// delegates to [`resolve_predict_offsets`] so the report's Gaussian R²,
/// residuals, binary calibration, QQ plot, and ALO can never silently drop
/// the offset. Use at every site in the report path that previously hardcoded
/// `Array1::<f64>::zeros(...)` as the offset.
pub(crate) fn report_offset_for(
    model: &SavedModel,
    data: &Dataset,
    col_map: &HashMap<String, usize>,
) -> Result<(Array1<f64>, Array1<f64>), String> {
    let (saved_offset_column, saved_noise_offset_column) = saved_offset_columns(model);
    resolve_predict_offsets(
        model,
        data,
        col_map,
        saved_offset_column,
        saved_noise_offset_column,
    )
}

/// Build the exact affine row input consumed by saved-model ALO.
///
/// Transformation-normal prediction normally carries a response-scale
/// quadrature result in `PredictInput`; case deletion instead needs the
/// persisted covariate design that parameterises every local gamma coordinate.
/// Keeping that distinction here gives `diagnose` and `report` one assembly
/// authority while the likelihood replay itself remains in `gam-predict`.
fn build_saved_cause_specific_survival_alo_input(
    model: &SavedModel,
    data: ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
    training_headers: Option<&Vec<String>>,
    primary_offset: &Array1<f64>,
    noise_offset_supplied: bool,
) -> Result<gam_predict::SavedModelAloInput, String> {
    if noise_offset_supplied {
        return Err(
            "saved transformation/weibull survival ALO has no secondary offset coordinate"
                .to_string(),
        );
    }
    let likelihood_mode = require_saved_survival_likelihood_mode(model)?;
    if !matches!(
        likelihood_mode,
        SurvivalLikelihoodMode::Transformation | SurvivalLikelihoodMode::Weibull
    ) {
        return Err(format!(
            "saved {likelihood_mode:?} survival ALO requires its typed fitted row geometry"
        ));
    }
    let fit = fit_result_from_saved_model_for_prediction(model)?;
    let cause_count = model
        .survival_cause_count
        .unwrap_or(fit.blocks.len())
        .max(1);
    if fit.blocks.len() != cause_count {
        return Err(format!(
            "saved cause-specific ALO metadata says {cause_count} causes but the fit has {} endpoint blocks",
            fit.blocks.len()
        ));
    }
    let n = data.nrows();
    if n == 0 || primary_offset.len() != n {
        return Err(format!(
            "saved cause-specific ALO row mismatch: data={n}, primary_offset={}",
            primary_offset.len()
        ));
    }
    let event_name = model.survival_event.as_ref().ok_or_else(|| {
        "saved survival ALO model is missing its fitted event-column authority".to_string()
    })?;
    let event_col = resolve_role_col(col_map, event_name, "survival event")?;
    let event_codes = Array1::from_vec(
        data.column(event_col)
            .iter()
            .copied()
            .enumerate()
            .map(|(row, value)| survival_event_code_from_value(value, row))
            .collect::<Result<Vec<_>, _>>()?,
    );

    let time_columns = resolve_saved_survival_time_columns(model, col_map)?;
    let mut age_entry = Array1::<f64>::zeros(n);
    let mut age_exit = Array1::<f64>::zeros(n);
    for row in 0..n {
        let (entry, exit) = normalize_survival_time_pair(
            time_columns.row_entry_time(data, row),
            data[[row, time_columns.exit_col]],
            row,
        )?;
        age_entry[row] = entry;
        age_exit[row] = exit;
    }
    let entry_active = age_entry
        .iter()
        .map(|&entry| entry > gam::families::survival::ENTRY_AT_ORIGIN_THRESHOLD)
        .collect::<Vec<_>>();

    let termspec = resolve_termspec_for_prediction(
        &model.resolved_termspec,
        training_headers,
        col_map,
        "resolved_termspec",
    )?;
    let clipped = model.axis_clip_to_training_ranges(data, col_map);
    let covariate_input = clipped.as_ref().map_or(data, |values| values.view());
    let covariate_design = build_term_collection_design(covariate_input, &termspec)
        .map_err(|error| format!("failed to build saved survival ALO covariate design: {error}"))?;
    let effective_primary_offset = covariate_design
        .compose_offset(primary_offset.view(), "saved survival ALO covariate block")
        .map_err(|error| error.to_string())?;

    let weibull_baseline_in_beta = likelihood_mode == SurvivalLikelihoodMode::Weibull
        && !model.has_baseline_time_wiggle();
    let time_config = load_survival_time_basis_config_from_model(model)?;
    let mut time_build =
        build_survival_time_basis(&age_entry, &age_exit, time_config.clone(), None)?;
    let resolved_time_config = resolved_survival_time_basis_config_from_build(
        &time_build.basisname,
        time_build.degree,
        time_build.knots.as_ref(),
        time_build.keep_cols.as_ref(),
    )?;
    // The fit centers every non-empty survival time design at its persisted
    // anchor, independent of likelihood mode. ALO must replay that same affine
    // chart. Gating this on `weibull_baseline_in_beta` omitted Transformation
    // (the Royston-Parmar default), shifting every local log-cumulative-hazard
    // coordinate by the constant `X(anchor)^T gamma` on left-truncated fits or
    // any explicit interior anchor (gam#2705).
    if time_build.x_exit_time.ncols() > 0 {
        let anchor = model
            .survival_time_anchor
            .ok_or_else(|| "saved survival ALO model missing survival_time_anchor".to_string())?;
        let anchor_row = evaluate_survival_time_basis_row(anchor, &resolved_time_config)?;
        center_survival_time_designs_at_anchor(
            &mut time_build.x_entry_time,
            &mut time_build.x_exit_time,
            &anchor_row,
        )?;
    }
    if likelihood_mode != SurvivalLikelihoodMode::Weibull && !model.has_baseline_time_wiggle()
    {
        require_structural_survival_time_basis(
            &time_build.basisname,
            "saved transformation survival ALO",
        )?;
    }
    let baseline_config = if weibull_baseline_in_beta {
        SurvivalBaselineConfig {
            target: SurvivalBaselineTarget::Linear,
            scale: None,
            shape: None,
            rate: None,
            makeham: None,
        }
    } else {
        saved_survival_runtime_baseline_config(model)?
    };
    let (eta_offset_entry, eta_offset_exit, derivative_offset_exit) =
        build_survival_time_offsets_for_likelihood(
            &age_entry,
            &age_exit,
            &baseline_config,
            likelihood_mode,
            None,
        )?;

    let p_time = time_build.x_exit_time.ncols();
    let p_covariate = covariate_design.design.ncols();
    let mut coefficient_ranges = Vec::with_capacity(cause_count);
    let mut parameter_start = 0usize;
    let mut p_timewiggle = None;
    for (cause, block) in fit.blocks.iter().enumerate() {
        let fixed_width = p_time
            .checked_add(p_covariate)
            .ok_or_else(|| "saved survival ALO fixed design width overflows usize".to_string())?;
        let width = block.beta.len();
        let wiggle_width = width.checked_sub(fixed_width).ok_or_else(|| {
            format!(
                "saved survival ALO cause {} has {width} coefficients, fewer than time+covariate width {fixed_width}",
                cause + 1
            )
        })?;
        match p_timewiggle {
            None => p_timewiggle = Some(wiggle_width),
            Some(expected) if expected != wiggle_width => {
                return Err(format!(
                    "saved cause-specific ALO endpoint widths disagree: cause 1 timewiggle={expected}, cause {} timewiggle={wiggle_width}",
                    cause + 1
                ));
            }
            Some(_) => {}
        }
        let end = parameter_start
            .checked_add(width)
            .ok_or_else(|| "saved survival ALO coefficient range overflows usize".to_string())?;
        coefficient_ranges.push(parameter_start..end);
        parameter_start = end;
    }
    if parameter_start != fit.beta.len() {
        return Err(format!(
            "saved cause-specific ALO block widths sum to {parameter_start}, but fitted beta has {} entries",
            fit.beta.len()
        ));
    }
    let p_timewiggle = p_timewiggle.unwrap_or(0);
    let timewiggle_components = if p_timewiggle == 0 {
        if model.has_baseline_time_wiggle() {
            return Err(
                "saved survival ALO carries baseline-timewiggle metadata but its fitted endpoint blocks contain no timewiggle coefficients"
                    .to_string(),
            );
        }
        None
    } else {
        let knots = Array1::from_vec(model.baseline_timewiggle_knots.clone().ok_or_else(|| {
            "saved survival ALO timewiggle coefficients are missing their knots".to_string()
        })?);
        let degree = model.baseline_timewiggle_degree.ok_or_else(|| {
            "saved survival ALO timewiggle coefficients are missing their degree".to_string()
        })?;
        // Value basis only: the penalty set this used to assemble was discarded
        // on the same line, and since gam#2647 it also costs a function Gram
        // plus a generalized eigendecomposition.
        let entry = DesignMatrix::from(monotone_wiggle_basis_with_derivative_order(
            eta_offset_entry.view(),
            &knots,
            degree,
            0,
        )?);
        let exit = DesignMatrix::from(monotone_wiggle_basis_with_derivative_order(
            eta_offset_exit.view(),
            &knots,
            degree,
            0,
        )?);
        let derivative = DesignMatrix::from(build_survival_timewiggle_derivative_design(
            &eta_offset_exit,
            &derivative_offset_exit,
            &knots,
            degree,
        )?);
        if entry.ncols() != p_timewiggle
            || exit.ncols() != p_timewiggle
            || derivative.ncols() != p_timewiggle
        {
            return Err(format!(
                "saved survival ALO timewiggle width mismatch: fitted={p_timewiggle}, entry={}, exit={}, derivative={}",
                entry.ncols(),
                exit.ncols(),
                derivative.ncols()
            ));
        }
        Some((entry, exit, derivative))
    };

    let zero_covariate_derivative = DesignMatrix::from(Array2::<f64>::zeros((n, p_covariate)));
    let mut entry_parts = vec![time_build.x_entry_time.clone()];
    let mut exit_parts = vec![time_build.x_exit_time.clone()];
    let mut derivative_parts = vec![time_build.x_derivative_time.clone()];
    if let Some((entry, exit, derivative)) = timewiggle_components {
        entry_parts.push(entry);
        exit_parts.push(exit);
        derivative_parts.push(derivative);
    }
    entry_parts.push(covariate_design.design.clone());
    exit_parts.push(covariate_design.design.clone());
    derivative_parts.push(zero_covariate_derivative);
    let entry_design = DesignMatrix::hstack(entry_parts)
        .map_err(|error| format!("saved survival ALO entry design: {error}"))?;
    let exit_design = DesignMatrix::hstack(exit_parts)
        .map_err(|error| format!("saved survival ALO exit design: {error}"))?;
    let derivative_design = DesignMatrix::hstack(derivative_parts)
        .map_err(|error| format!("saved survival ALO derivative design: {error}"))?;

    let eta_entry = &eta_offset_entry + &effective_primary_offset;
    let eta_exit = &eta_offset_exit + &effective_primary_offset;
    let mut coordinate_designs = Vec::with_capacity(cause_count * 3);
    let mut coordinate_offsets = Vec::with_capacity(cause_count * 3);
    let mut coordinate_ranges = Vec::with_capacity(cause_count * 3);
    for range in coefficient_ranges {
        coordinate_designs.push(exit_design.clone());
        coordinate_offsets.push(eta_exit.clone());
        coordinate_ranges.push(range.clone());
        coordinate_designs.push(entry_design.clone());
        coordinate_offsets.push(eta_entry.clone());
        coordinate_ranges.push(range.clone());
        coordinate_designs.push(derivative_design.clone());
        coordinate_offsets.push(derivative_offset_exit.clone());
        coordinate_ranges.push(range);
    }
    let input = gam_predict::SavedCauseSpecificSurvivalAloInput::new(
        event_codes,
        entry_active,
        coordinate_designs,
        coordinate_offsets,
        coordinate_ranges,
        cause_count,
    )?;
    Ok(gam_predict::SavedModelAloInput::survival(
        gam_predict::SavedSurvivalAloInput::CauseSpecific(input),
    ))
}

fn build_saved_marginal_slope_survival_alo_input(
    model: &SavedModel,
    data: ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
    training_headers: Option<&Vec<String>>,
    primary_offset: &Array1<f64>,
    noise_offset: &Array1<f64>,
) -> Result<gam_predict::SavedModelAloInput, String> {
    let likelihood_mode = require_saved_survival_likelihood_mode(model)?;
    if likelihood_mode != SurvivalLikelihoodMode::MarginalSlope {
        return Err(format!(
            "saved marginal-slope ALO carrier cannot rebuild {likelihood_mode:?} survival"
        ));
    }
    let n = data.nrows();
    if n == 0 || primary_offset.len() != n || noise_offset.len() != n {
        return Err(format!(
            "saved survival marginal-slope ALO row mismatch: data={n}, primary_offset={}, noise_offset={}",
            primary_offset.len(),
            noise_offset.len(),
        ));
    }
    let event_name = model.survival_event.as_ref().ok_or_else(|| {
        "saved survival marginal-slope ALO model is missing its event column".to_string()
    })?;
    let event_col = resolve_role_col(col_map, event_name, "survival event")?;
    let event = Array1::from_vec(
        data.column(event_col)
            .iter()
            .copied()
            .enumerate()
            .map(|(row, value)| {
                let code = survival_event_code_from_value(value, row)?;
                if code > 1 {
                    return Err(format!(
                        "saved survival marginal-slope ALO event[{row}] must be binary, got cause code {code}"
                    ));
                }
                Ok(f64::from(code))
            })
            .collect::<Result<Vec<_>, String>>()?,
    );
    let z_name = model.z_column.as_ref().ok_or_else(|| {
        "saved survival marginal-slope ALO model is missing its latent z column".to_string()
    })?;
    let z_col = resolve_role_col(col_map, z_name, "z")?;
    let latent_z = data.column(z_col).to_owned();

    let time_columns = resolve_saved_survival_time_columns(model, col_map)?;
    let mut age_entry = Array1::<f64>::zeros(n);
    let mut age_exit = Array1::<f64>::zeros(n);
    for row in 0..n {
        let (entry, exit) = normalize_survival_time_pair(
            time_columns.row_entry_time(data, row),
            data[[row, time_columns.exit_col]],
            row,
        )?;
        age_entry[row] = entry;
        age_exit[row] = exit;
    }

    let termspec = resolve_termspec_for_prediction(
        &model.resolved_termspec,
        training_headers,
        col_map,
        "resolved_termspec",
    )?;
    let clipped = model.axis_clip_to_training_ranges(data, col_map);
    let design_input = clipped.as_ref().map_or(data, |values| values.view());
    let marginal_build = build_term_collection_design(design_input, &termspec)
        .map_err(|error| format!("failed to build saved marginal-slope design: {error}"))?;
    let marginal_offset = marginal_build
        .compose_offset(
            primary_offset.view(),
            "saved survival marginal-slope ALO marginal block",
        )
        .map_err(|error| error.to_string())?;
    let slopespec = resolve_termspec_for_prediction(
        &model.resolved_slopespec.as_ref().cloned(),
        training_headers,
        col_map,
        "resolved_slopespec",
    )?;
    let slope_build =
        build_term_collection_design(design_input, &slopespec).map_err(|error| {
            format!("failed to build saved marginal-slope slope design: {error}")
        })?;
    let mut slope_offset = slope_build
        .compose_offset(
            noise_offset.view(),
            "saved survival marginal-slope ALO slope block",
        )
        .map_err(|error| error.to_string())?;
    slope_offset += model.baseline_slope.ok_or_else(|| {
        "saved survival marginal-slope ALO model is missing its fitted slope baseline"
            .to_string()
    })?;
    // gam#2765 / gam#2767: the leave-one-out replay re-evaluates the row
    // program, which reads the slope at entry, at exit, and as an exit-time
    // rate. Replaying only the exit channel would compute the influence of a
    // time-CONSTANT slope, so all three are rebuilt from the saved margin.
    let slope_replay = match model.slope_time_basis.as_ref() {
        None => None,
        Some(time_basis) => Some(
            gam::families::survival::replay_slope_follow_up_designs(
                &age_entry,
                &age_exit,
                time_basis,
                &slope_build.design,
            )?,
        ),
    };
    let slope_exit_design = slope_replay
        .as_ref()
        .map_or_else(|| slope_build.design.clone(), |replay| replay.exit.clone());
    let slope_follow_up = slope_replay
        .map(|replay| (replay.entry, replay.derivative_exit));

    let time_config = load_survival_time_basis_config_from_model(model)?;
    let mut time_build = build_survival_time_basis(&age_entry, &age_exit, time_config, None)?;
    let anchor = model.survival_time_anchor.ok_or_else(|| {
        "saved survival marginal-slope ALO model is missing survival_time_anchor".to_string()
    })?;
    let resolved_time_config = resolved_survival_time_basis_config_from_build(
        &time_build.basisname,
        time_build.degree,
        time_build.knots.as_ref(),
        time_build.keep_cols.as_ref(),
    )?;
    let anchor_row = evaluate_survival_time_basis_row(anchor, &resolved_time_config)?;
    center_survival_time_designs_at_anchor(
        &mut time_build.x_entry_time,
        &mut time_build.x_exit_time,
        &anchor_row,
    )?;
    let baseline_config = saved_survival_runtime_baseline_config(model)?;
    let (mut offset_entry, mut offset_exit, mut derivative_offset_exit) =
        build_survival_time_offsets_for_likelihood(
            &age_entry,
            &age_exit,
            &baseline_config,
            likelihood_mode,
            None,
        )?;
    add_survival_time_derivative_guard_offset(
        &age_entry,
        &age_exit,
        anchor,
        survival_derivative_guard_for_likelihood(likelihood_mode),
        &mut offset_entry,
        &mut offset_exit,
        &mut derivative_offset_exit,
    )?;

    let p_timewiggle = model.beta_baseline_timewiggle.as_ref().map_or(0, Vec::len);
    match (
        model.baseline_timewiggle_knots.as_ref(),
        model.baseline_timewiggle_degree,
        p_timewiggle,
    ) {
        (None, None, 0) => {}
        (Some(_), Some(_), width) if width > 0 => {}
        _ => {
            return Err(
                "saved survival marginal-slope ALO has incomplete baseline-timewiggle authority"
                    .to_string(),
            );
        }
    }
    if p_timewiggle > 0 {
        let zeros = DesignMatrix::from(Array2::<f64>::zeros((n, p_timewiggle)));
        time_build.x_entry_time =
            DesignMatrix::hstack(vec![time_build.x_entry_time, zeros.clone()])?;
        time_build.x_exit_time = DesignMatrix::hstack(vec![time_build.x_exit_time, zeros.clone()])?;
        time_build.x_derivative_time =
            DesignMatrix::hstack(vec![time_build.x_derivative_time, zeros])?;
    }
    let fit = fit_result_from_saved_model_for_prediction(model)?;
    if fit.blocks.len() < 3
        || fit.blocks[0].beta.len() != time_build.x_exit_time.ncols()
        || fit.blocks[1].beta.len() != marginal_build.design.ncols()
        || fit.blocks[2].beta.len() != slope_exit_design.ncols()
    {
        return Err(format!(
            "saved survival marginal-slope ALO fitted/design topology mismatch: blocks={}, time={}/{}, marginal={}/{}, slope={}/{}",
            fit.blocks.len(),
            fit.blocks.first().map_or(0, |block| block.beta.len()),
            time_build.x_exit_time.ncols(),
            fit.blocks.get(1).map_or(0, |block| block.beta.len()),
            marginal_build.design.ncols(),
            fit.blocks.get(2).map_or(0, |block| block.beta.len()),
            slope_exit_design.ncols(),
        ));
    }
    // gam#2929: a saved local-empirical latent law carries its centres, grids,
    // bandwidth and mixture rule, not its training rows' mixtures, so the ALO
    // replay rebuilds each row's mixture from the same scaled conditioning
    // columns prediction reads. `None` for every other law.
    let local_law_conditioning =
        gam_predict::input::build_marginal_slope_local_auxiliary_matrix(model, data, col_map)
            .map_err(|error| error.to_string())?;
    let input = gam_predict::SavedMarginalSlopeSurvivalAloInput::new(
        event,
        latent_z,
        time_build.x_entry_time,
        time_build.x_exit_time,
        time_build.x_derivative_time,
        offset_entry,
        offset_exit,
        derivative_offset_exit,
        age_entry.mapv(|entry| entry <= gam::families::survival::ENTRY_AT_ORIGIN_THRESHOLD),
        marginal_build.design,
        marginal_offset,
        slope_exit_design,
        slope_follow_up,
        slope_offset,
        local_law_conditioning,
    )?;
    Ok(gam_predict::SavedModelAloInput::survival(
        gam_predict::SavedSurvivalAloInput::MarginalSlope(input),
    ))
}

fn build_saved_location_scale_survival_alo_input(
    model: &SavedModel,
    data: ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
    training_headers: Option<&Vec<String>>,
    primary_offset: &Array1<f64>,
    noise_offset: &Array1<f64>,
) -> Result<gam_predict::SavedModelAloInput, String> {
    let likelihood_mode = require_saved_survival_likelihood_mode(model)?;
    if likelihood_mode != SurvivalLikelihoodMode::LocationScale {
        return Err(format!(
            "saved location-scale ALO carrier cannot rebuild {likelihood_mode:?} survival"
        ));
    }
    let n = data.nrows();
    if n == 0 || primary_offset.len() != n || noise_offset.len() != n {
        return Err(format!(
            "saved survival location-scale ALO row mismatch: data={n}, primary_offset={}, noise_offset={}",
            primary_offset.len(),
            noise_offset.len(),
        ));
    }
    let event_name = model.survival_event.as_ref().ok_or_else(|| {
        "saved survival location-scale ALO model is missing its event column".to_string()
    })?;
    let event_col = resolve_role_col(col_map, event_name, "survival event")?;
    let event = Array1::from_vec(
        data.column(event_col)
            .iter()
            .copied()
            .enumerate()
            .map(|(row, value)| {
                let code = survival_event_code_from_value(value, row)?;
                if code > 1 {
                    return Err(format!(
                        "saved survival location-scale ALO event[{row}] must be binary, got cause code {code}"
                    ));
                }
                Ok(f64::from(code))
            })
            .collect::<Result<Vec<_>, String>>()?,
    );

    let time_columns = resolve_saved_survival_time_columns(model, col_map)?;
    let mut age_entry = Array1::<f64>::zeros(n);
    let mut age_exit = Array1::<f64>::zeros(n);
    for row in 0..n {
        let (entry, exit) = normalize_survival_time_pair(
            time_columns.row_entry_time(data, row),
            data[[row, time_columns.exit_col]],
            row,
        )?;
        age_entry[row] = entry;
        age_exit[row] = exit;
    }

    let clipped = model.axis_clip_to_training_ranges(data, col_map);
    let design_input = clipped.as_ref().map_or(data, |values| values.view());
    let threshold_spec = resolve_termspec_for_prediction(
        &model.resolved_termspec,
        training_headers,
        col_map,
        "resolved_termspec",
    )?;
    let threshold_build = build_term_collection_design(design_input, &threshold_spec)
        .map_err(|error| format!("failed to build saved survival threshold design: {error}"))?;
    let log_sigma_spec = resolve_termspec_for_prediction(
        &model.resolved_termspec_noise,
        training_headers,
        col_map,
        "resolved_termspec_noise",
    )?;
    let log_sigma_build = build_term_collection_design(design_input, &log_sigma_spec)
        .map_err(|error| format!("failed to build saved survival log-sigma design: {error}"))?;
    let structure = model
        .survival_location_scale_structure
        .as_ref()
        .ok_or_else(|| {
            "saved survival location-scale ALO is missing exact replay structure".to_string()
        })?;
    let threshold_effective_offset = match structure.threshold_time_basis.as_ref() {
        None => threshold_build
            .compose_offset(
                primary_offset.view(),
                "saved survival location-scale ALO threshold block",
            )
            .map_err(|error| error.to_string())?,
        Some(_) => {
            if threshold_build
                .affine_offset
                .iter()
                .any(|value| *value != 0.0)
            {
                return Err(
                    "saved time-varying survival threshold cannot carry a non-zero smooth anchor"
                        .to_string(),
                );
            }
            primary_offset.clone()
        }
    };
    let log_sigma_effective_offset = match structure.log_sigma_time_basis.as_ref() {
        None => log_sigma_build
            .compose_offset(
                noise_offset.view(),
                "saved survival location-scale ALO log-sigma block",
            )
            .map_err(|error| error.to_string())?,
        Some(_) => {
            if log_sigma_build
                .affine_offset
                .iter()
                .any(|value| *value != 0.0)
            {
                return Err(
                    "saved time-varying survival log-sigma cannot carry a non-zero smooth anchor"
                        .to_string(),
                );
            }
            noise_offset.clone()
        }
    };
    let threshold_replay = replay_survival_covariate_channels(
        &threshold_build.design,
        &threshold_effective_offset,
        &age_entry,
        &age_exit,
        structure.threshold_time_basis.as_ref(),
        "saved survival location-scale ALO threshold",
    )?;
    let log_sigma_replay = replay_survival_covariate_channels(
        &log_sigma_build.design,
        &log_sigma_effective_offset,
        &age_entry,
        &age_exit,
        structure.log_sigma_time_basis.as_ref(),
        "saved survival location-scale ALO log-sigma",
    )?;

    let zero_derivative_design = |width| DesignMatrix::from(Array2::zeros((n, width)));
    let mut threshold_entry_offset = threshold_replay.offset.clone();
    let mut threshold_exit_offset = threshold_replay.offset.clone();
    let mut threshold_derivative_offset = Array1::<f64>::zeros(n);
    if structure.time_parameterization
        == SurvivalLocationScaleTimeParameterization::ReducedParametricAft
    {
        for row in 0..n {
            threshold_entry_offset[row] -= age_entry[row]
                .max(gam::families::survival::SURVIVAL_TIME_FLOOR)
                .ln();
            threshold_exit_offset[row] -= age_exit[row]
                .max(gam::families::survival::SURVIVAL_TIME_FLOOR)
                .ln();
            threshold_derivative_offset[row] =
                -1.0 / age_exit[row].max(gam::families::survival::SURVIVAL_TIME_FLOOR);
        }
    }
    let threshold_exit_design = threshold_replay.design_exit;
    let threshold_entry_design = threshold_replay
        .design_entry
        .unwrap_or_else(|| threshold_exit_design.clone());
    let threshold_derivative_design = threshold_replay
        .design_derivative_exit
        .unwrap_or_else(|| zero_derivative_design(threshold_exit_design.ncols()));
    let threshold = gam_predict::SavedSurvivalAffineBlockAloInput::new(
        threshold_entry_design,
        threshold_exit_design,
        threshold_derivative_design,
        threshold_entry_offset,
        threshold_exit_offset,
        threshold_derivative_offset,
    )?;

    let log_sigma_exit_design = log_sigma_replay.design_exit;
    let log_sigma_entry_design = log_sigma_replay
        .design_entry
        .unwrap_or_else(|| log_sigma_exit_design.clone());
    let log_sigma_derivative_design = log_sigma_replay
        .design_derivative_exit
        .unwrap_or_else(|| zero_derivative_design(log_sigma_exit_design.ncols()));
    let log_sigma = gam_predict::SavedSurvivalAffineBlockAloInput::new(
        log_sigma_entry_design,
        log_sigma_exit_design,
        log_sigma_derivative_design,
        log_sigma_replay.offset.clone(),
        log_sigma_replay.offset,
        Array1::zeros(n),
    )?;

    let time_config = load_survival_time_basis_config_from_model(model)?;
    let mut time_build = build_survival_time_basis(&age_entry, &age_exit, time_config, None)?;
    let anchor = model.survival_time_anchor.ok_or_else(|| {
        "saved survival location-scale ALO model is missing survival_time_anchor".to_string()
    })?;
    let resolved_time_config = resolved_survival_time_basis_config_from_build(
        &time_build.basisname,
        time_build.degree,
        time_build.knots.as_ref(),
        time_build.keep_cols.as_ref(),
    )?;
    let anchor_row = evaluate_survival_time_basis_row(anchor, &resolved_time_config)?;
    center_survival_time_designs_at_anchor(
        &mut time_build.x_entry_time,
        &mut time_build.x_exit_time,
        &anchor_row,
    )?;
    let baseline_config = saved_survival_runtime_baseline_config(model)?;
    let inverse_link = resolve_survival_inverse_link_from_saved(model)?;
    let (mut time_offset_entry, mut time_offset_exit, mut time_derivative_offset_exit) =
        build_survival_time_offsets_for_likelihood(
            &age_entry,
            &age_exit,
            &baseline_config,
            likelihood_mode,
            Some(&inverse_link),
        )?;
    let derivative_guard = survival_derivative_guard_for_likelihood(likelihood_mode);
    add_survival_time_derivative_guard_offset(
        &age_entry,
        &age_exit,
        anchor,
        derivative_guard,
        &mut time_offset_entry,
        &mut time_offset_exit,
        &mut time_derivative_offset_exit,
    )?;
    let time_base = match structure.time_parameterization {
        SurvivalLocationScaleTimeParameterization::MonotoneWarp => {
            gam_predict::SavedSurvivalAffineBlockAloInput::new(
                time_build.x_entry_time,
                time_build.x_exit_time,
                time_build.x_derivative_time,
                time_offset_entry,
                time_offset_exit,
                time_derivative_offset_exit,
            )?
        }
        SurvivalLocationScaleTimeParameterization::ReducedParametricAft => {
            let fit = fit_result_from_saved_model_for_prediction(model)?;
            let width = fit
                .block_by_role(BlockRole::Time)
                .ok_or_else(|| {
                    "saved reduced parametric-AFT location-scale model is missing its zero-lift time block"
                        .to_string()
                })?
                .beta
                .len();
            let fixed = || DesignMatrix::from(Array2::<f64>::zeros((n, width)));
            gam_predict::SavedSurvivalAffineBlockAloInput::new(
                fixed(),
                fixed(),
                fixed(),
                Array1::zeros(n),
                Array1::zeros(n),
                Array1::zeros(n),
            )?
        }
    };
    // The fitted likelihood drops `S(entry)` for a row entering at the origin (#2695).
    let entry_active = age_entry
        .iter()
        .map(|&entry| entry > gam::families::survival::ENTRY_AT_ORIGIN_THRESHOLD)
        .collect::<Vec<_>>();
    let input = gam_predict::SavedLocationScaleSurvivalAloInput::new(
        event,
        entry_active,
        derivative_guard,
        time_base,
        threshold,
        log_sigma,
    )?;
    Ok(gam_predict::SavedModelAloInput::survival(
        gam_predict::SavedSurvivalAloInput::LocationScale(input),
    ))
}

pub(crate) fn build_saved_alo_predict_input(
    model: &SavedModel,
    data: ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
    training_headers: Option<&Vec<String>>,
    offset: &Array1<f64>,
    noise_offset: &Array1<f64>,
    noise_offset_supplied: bool,
) -> Result<gam_predict::SavedModelAloInput, String> {
    if model.predict_model_class() == PredictModelClass::Survival {
        return match require_saved_survival_likelihood_mode(model)? {
            SurvivalLikelihoodMode::Latent | SurvivalLikelihoodMode::LatentBinary => {
                build_saved_latent_window_alo_input(
                    model,
                    data,
                    col_map,
                    training_headers,
                    offset,
                    noise_offset_supplied,
                )
            }
            SurvivalLikelihoodMode::LocationScale => build_saved_location_scale_survival_alo_input(
                model,
                data,
                col_map,
                training_headers,
                offset,
                noise_offset,
            ),
            SurvivalLikelihoodMode::MarginalSlope => build_saved_marginal_slope_survival_alo_input(
                model,
                data,
                col_map,
                training_headers,
                offset,
                noise_offset,
            ),
            SurvivalLikelihoodMode::Transformation | SurvivalLikelihoodMode::Weibull => {
                build_saved_cause_specific_survival_alo_input(
                    model,
                    data,
                    col_map,
                    training_headers,
                    offset,
                    noise_offset_supplied,
                )
            }
        };
    }
    if model.predict_model_class() != PredictModelClass::TransformationNormal {
        return build_predict_input_for_model(
            model,
            data,
            col_map,
            training_headers,
            offset,
            noise_offset,
            noise_offset_supplied,
        )
        .map(gam_predict::SavedModelAloInput::affine);
    }
    if noise_offset_supplied {
        return Err(
            "saved transformation-normal ALO does not have a secondary offset coordinate"
                .to_string(),
        );
    }
    let spec = resolve_termspec_for_prediction(
        &model.resolved_termspec,
        training_headers,
        col_map,
        "resolved_termspec",
    )?;
    let design = build_term_collection_design(data, &spec).map_err(|error| {
        format!("failed to build saved transformation-normal ALO design: {error}")
    })?;
    let effective_offset = design
        .compose_offset(offset.view(), "saved transformation-normal ALO design")
        .map_err(|error| error.to_string())?;
    Ok(gam_predict::SavedModelAloInput::affine(PredictInput {
        design: design.design,
        offset: effective_offset,
        design_noise: None,
        offset_noise: None,
        auxiliary_scalar: None,
        auxiliary_matrix: None,
    }))
}

pub(crate) fn resolve_predict_offsets(
    model: &SavedModel,
    data: &Dataset,
    col_map: &HashMap<String, usize>,
    offset_column: Option<&str>,
    noise_offset_column: Option<&str>,
) -> Result<(Array1<f64>, Array1<f64>), String> {
    let supports_noise_offset = match model.predict_model_class() {
        PredictModelClass::Standard => false,
        PredictModelClass::GaussianLocationScale => true,
        PredictModelClass::BinomialLocationScale => true,
        PredictModelClass::DispersionLocationScale => true,
        PredictModelClass::BernoulliMarginalSlope => true,
        PredictModelClass::TransformationNormal => false,
        PredictModelClass::Survival => {
            let saved_likelihood_mode = require_saved_survival_likelihood_mode(model)?;
            matches!(
                saved_likelihood_mode,
                SurvivalLikelihoodMode::LocationScale | SurvivalLikelihoodMode::MarginalSlope
            )
        }
    };
    if noise_offset_column.is_some() && !supports_noise_offset {
        return Err(match model.predict_model_class() {
            PredictModelClass::Standard => {
                "--noise-offset-column is not supported for standard prediction".to_string()
            }
            PredictModelClass::TransformationNormal => {
                "--noise-offset-column is not supported for transformation-normal prediction"
                    .to_string()
            }
            PredictModelClass::Survival => {
                "--noise-offset-column is supported only for survival location-scale or marginal-slope"
                    .to_string()
            }
            _ => "internal error: unsupported noise-offset configuration".to_string(),
        });
    }
    let offset = resolve_offset_column(data, col_map, offset_column)?;
    let noise_offset = if supports_noise_offset {
        resolve_offset_column(data, col_map, noise_offset_column)?
    } else {
        Array1::zeros(data.values.nrows())
    };
    Ok((offset, noise_offset))
}

/// Prediction + CSV output path for models that expose `PredictableModel`.
///
/// Handles the three prediction modes (simple, posterior-mean, uncertainty) and
/// writes the appropriate CSV format for the model class.
pub(crate) fn run_predict_unified(
    args: &PredictArgs,
    model: &SavedModel,
    pred_input: &PredictInput,
    predictor: &dyn PredictableModel,
    extrapolation_variance: Option<Array1<f64>>,
    observation_prior_weights: Option<Array1<f64>>,
) -> Result<(), String> {
    let fit_for_predict = fit_result_from_saved_model_for_prediction(model)?;
    let model_class = model.predict_model_class();
    // Binomial standard/SAS/BetaLogistic/Mixture/LatentCLogLog links and any
    // link/baseline-time wiggle have a curved inverse link, so the default
    // point prediction must be the posterior mean rather than the plug-in.
    // The predicate is owned by `FittedModel` so the CLI and the Python FFI
    // path share one definition (SPEC: posterior mean is always the default).
    let nonlinear = model.prediction_uses_posterior_mean();
    // The model class owns whether this is an estimand-explicit mean model.
    // Ask that model for its separate response-side scale once; classes without
    // one return `None`, exactly as the Python prediction surface does.
    let noise_scale = if model_class.publishes_estimand_explicit_schema() {
        predictor
            .predict_noise_scale(pred_input)
            .map_err(|e| format!("predict_noise_scale failed: {e}"))?
    } else {
        None
    };

    // --- Compute prediction ---
    // Result-owned covariance provenance (#2296): each arm records what the
    // evaluator reports it actually used, never the CLI request.
    // The `(interval × curved link)` decision table is owned by
    // `gam_predict::interval_policy::resolve_prediction_request` and shared with
    // the Python FFI. This function used to carry its own copy of the four arms,
    // with comments claiming to "mirror the Python FFI arm" — and the two copies
    // had in fact diverged (issue #2470).
    let request = gam_predict::interval_policy::PredictionRequest {
        interval: args.uncertainty.then_some(args.level),
        covariance_mode: resolved_covariance_mode(args, model),
        // `--observation-interval` asks for the same response-scale observation
        // (prediction) band `predict(observation_interval=True)` returns from
        // Python, priced from each row's own prior weight when the fit was
        // weighted (#2077); `run_predict` resolved those weights from the
        // prediction table.
        observation_interval: args.observation_interval,
        observation_prior_weights,
        // V∞ §5: the measure-jet terms' priced off-support ignorance, which
        // `run_predict_model` prices over the raw rows.
        extrapolation_variance,
    };
    let columns = gam_predict::interval_policy::resolve_prediction_request(
        predictor,
        pred_input,
        &fit_for_predict,
        nonlinear,
        &request,
    )
    .map_err(|e| format!("prediction failed: {e}"))?;
    let (
        linear_predictor_plugin,
        mean_plugin,
        posterior_mean,
        linear_predictor_standard_error,
        posterior_mean_standard_error,
        posterior_mean_lower,
        posterior_mean_upper,
        observation_lower,
        observation_upper,
        point_covariance,
        uncertainty_covariance,
        point_provenance,
        score_derivative,
    ) = (
        columns.linear_predictor_plugin,
        columns.mean_plugin,
        columns.posterior_mean,
        columns.linear_predictor_standard_error,
        columns.posterior_mean_standard_error,
        columns.posterior_mean_lower,
        columns.posterior_mean_upper,
        columns.observation_lower,
        columns.observation_upper,
        columns.point_covariance_source,
        columns.uncertainty_covariance_source,
        columns.point_covariance_provenance,
        columns.score_derivative,
    );
    let specialised_point = posterior_mean
        .as_ref()
        .ok_or_else(|| "posterior-mean prediction did not produce a posterior mean".to_string())?;
    // A requested observation band is published or refused, never silently
    // dropped: a family with no conditional response variance returns none.
    let observation_band = match (observation_lower.as_ref(), observation_upper.as_ref()) {
        (Some(lower), Some(upper)) => Some((lower.view(), upper.view())),
        (None, None) if !args.observation_interval => None,
        _ => {
            return Err(format!(
                "--observation-interval: {} prediction published no observation (prediction) band",
                pretty_predict_model_class(model_class)
            ));
        }
    };

    // --- Write CSV output ---

    match model_class {
        class if class.publishes_estimand_explicit_schema() => {
            // `resolve_prediction_request` keeps `posterior_mean=Some(mean_plugin)`
            // for an effectively linear response because those two estimands are
            // numerically equal. The posterior column is published beside the
            // plug-in pair in every case: the posterior mean is the one point
            // estimand a prediction surface reports, and the plug-in pair is
            // carried by name, not selected by a mode.
            let published_posterior_mean = posterior_mean.as_ref().map(|values| values.view());
            // A joint expectile fit publishes its level curves `E[μ] + c_k·E[σ]`.
            let expectile_curves = gam_predict::joint_expectile_curves(
                model,
                predictor,
                pred_input,
                specialised_point,
            )
            .map_err(|e| format!("expectile curve prediction failed: {e}"))?
            .unwrap_or_default();
            write_estimand_explicit_prediction_csv(
                &args.out,
                linear_predictor_plugin.view(),
                mean_plugin.view(),
                published_posterior_mean,
                noise_scale.as_ref().map(|values| values.view()),
                &expectile_curves,
                linear_predictor_standard_error.as_ref().map(|a| a.view()),
                posterior_mean_standard_error.as_ref().map(|a| a.view()),
                posterior_mean_lower.as_ref().map(|a| a.view()),
                posterior_mean_upper.as_ref().map(|a| a.view()),
                observation_band,
            )?;
        }
        PredictModelClass::BernoulliMarginalSlope => {
            // This class is dispatched everywhere else in this file -- the
            // model-class label, the noise-offset support table -- and was
            // falling through to the generic `eta,mean` writer, so a
            // marginal-slope prediction shipped the wrong schema (#2619).
            //
            // Its mean is an EVENT probability:
            // `BernoulliMarginalSlopePredictor::likelihood_family()` is
            // `binomial_probit()` and `mean_from_eta` is `eta.mapv(normal_cdf)`,
            // so `mean = Phi(eta) = P(Y = 1)`. `write_survival_binary_prediction_csv`
            // is the writer for exactly that case -- it takes `event_prob`
            // directly and derives `survival_prob = 1 - p`, `failure_prob` and
            // `risk_score = eta` itself.
            //
            // NOT the plain survival writer: that one takes a SURVIVAL
            // probability, so it would need `1 - mean` with the intervals
            // FLIPPED, and it drops the `mean` column that
            // `saved_bernoulli_marginal_slope_prediction_replays_latent_z_normalization`
            // reads back through `csv_mean_at`. The binary schema keeps `mean`
            // and adds the derived probabilities, which is what both callers
            // need.
            write_marginal_slope_prediction_csv(
                &args.out,
                linear_predictor_plugin.view(),
                mean_plugin.view(),
                specialised_point.view(),
                score_derivative.as_ref(),
                ResponseBand::from_parts(
                    posterior_mean_standard_error.as_ref().map(|a| a.view()),
                    posterior_mean_lower.as_ref().map(|a| a.view()),
                    posterior_mean_upper.as_ref().map(|a| a.view()),
                )?,
                observation_band,
            )?;
        }
        _ => {
            write_prediction_csv(
                &args.out,
                linear_predictor_plugin.view(),
                specialised_point.view(),
                ResponseBand::from_parts(
                    posterior_mean_standard_error.as_ref().map(|a| a.view()),
                    posterior_mean_lower.as_ref().map(|a| a.view()),
                    posterior_mean_upper.as_ref().map(|a| a.view()),
                )?,
                observation_band,
            )?;
        }
    }

    cli_out!(
        "wrote predictions: {} (rows={}){}",
        args.out.display(),
        specialised_point.len(),
        covariance_provenance_note(point_covariance, uncertainty_covariance)
    );
    if let Some(line) = point_covariance_provenance_line(point_provenance.as_ref()) {
        cli_out!("{line}");
    }
    Ok(())
}

pub(crate) fn run_predict_model(
    args: &PredictArgs,
    model: &SavedModel,
    data: ndarray::ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
    training_headers: Option<&Vec<String>>,
    predict_offset: &Array1<f64>,
    predict_noise_offset: &Array1<f64>,
    noise_offset_supplied: bool,
    observation_prior_weights: Option<Array1<f64>>,
) -> Result<(), String> {
    // Survival, spline-scan and residual-cascade prediction do not run the
    // shared `resolve_prediction_request` and publish no observation band.
    let dedicated_path = if model.predict_model_class() == PredictModelClass::Survival {
        Some("survival")
    } else if model.spline_scan.is_some() {
        Some("spline-scan")
    } else if model.residual_cascade.is_some() {
        Some("residual-cascade")
    } else {
        None
    };
    if let Some(path) = dedicated_path.filter(|_| args.observation_interval) {
        return Err(format!(
            "--observation-interval is not available for {path} models: their prediction path \
             publishes no observation (prediction) band"
        ));
    }
    if model.predict_model_class() == PredictModelClass::Survival {
        return run_predict_survival(
            args,
            model,
            data,
            col_map,
            training_headers,
            predict_offset,
            predict_noise_offset,
        );
    }
    if model.spline_scan.is_some() {
        return run_predict_spline_scan(args, model, data, col_map);
    }
    if model.residual_cascade.is_some() {
        return run_predict_residual_cascade(args, model, data, col_map);
    }

    let predictor = model.predictor().map_err(|reason| {
        format!(
            "{} prediction requires a predictor, but the saved model could not construct one: {reason}",
            pretty_predict_model_class(model.predict_model_class())
        )
    })?;
    let pred_input = build_predict_input_for_model(
        model,
        data,
        col_map,
        training_headers,
        predict_offset,
        predict_noise_offset,
        noise_offset_supplied,
    )?;
    // V∞ §5: price the measure-jet terms' off-support ignorance over the RAW rows.
    // `build_predict_input_for_model` clips the design input to the training
    // ranges, which would freeze the distance signal at the hull. Only an
    // interval consumes it.
    let extrapolation_variance = if args.uncertainty {
        model
            .measure_jet_extrapolation_variance(data, col_map)
            .map_err(String::from)?
    } else {
        None
    };
    run_predict_unified(
        args,
        model,
        &pred_input,
        &*predictor,
        extrapolation_variance,
        observation_prior_weights,
    )
}

pub(crate) fn validate_level(level: f64) -> Result<(), String> {
    if !(level.is_finite() && level > 0.0 && level < 1.0) {
        return Err(format!("--level must be in (0,1), got {level}"));
    }
    Ok(())
}

/// Predict for a spline-scan saved model (#1030/#1034): replay the exact
/// Gaussian bridge at each query abscissa — no design matrix, O(log m) per
/// row. The link is identity so η == mean; SEs and intervals come from the
/// exact smoothing-spline posterior variance of the mean.
pub(crate) fn run_predict_spline_scan(
    args: &PredictArgs,
    model: &SavedModel,
    data: ndarray::ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
) -> Result<(), String> {
    let (column, fit) = model
        .saved_spline_scan()
        .map_err(String::from)?
        .ok_or_else(|| "internal error: spline-scan predict on a dense model".to_string())?;
    let col = *col_map.get(column).ok_or_else(|| {
        format!("prediction data is missing the model's feature column '{column}'")
    })?;
    if args.uncertainty && args.covariance_mode == Some(InferenceCovarianceMode::SmoothingCorrected)
    {
        return Err(format!(
            "{} uncertainty carries only the conditional-on-\u{3bb}\u{302} posterior \
             variance; a smoothing-corrected (Vp) band is not persisted for this \
             model class, and substituting the conditional band under a corrected \
             request would silently under-report uncertainty (#2296). Pass \
             --covariance-mode conditional to accept conditional intervals.",
            "exact spline-scan"
        ));
    }
    let n = data.nrows();
    let mut mean = Array1::<f64>::zeros(n);
    let mut se = Array1::<f64>::zeros(n);
    for (i, &x) in data.column(col).iter().enumerate() {
        let (m, v) = fit
            .predict(x)
            .map_err(|e| format!("spline-scan predict failed at row {i}: {e}"))?;
        mean[i] = m;
        se[i] = v.max(0.0).sqrt();
    }
    let (se_opt, mean_lo, mean_hi) = if args.uncertainty {
        // `σ̂²` is profiled from the training data, so the pivot is Student-t
        // on the fit's restricted degrees of freedom, not normal.
        let z = gam_predict::IntervalReference::StudentT {
            degrees_of_freedom: fit.residual_degrees_of_freedom(),
        }
        .central_multiplier(args.level)
        .map_err(|error| error.to_string())?;
        let lo = Array1::from_iter(mean.iter().zip(se.iter()).map(|(m, s)| m - z * s));
        let hi = Array1::from_iter(mean.iter().zip(se.iter()).map(|(m, s)| m + z * s));
        (Some(se.clone()), Some(lo), Some(hi))
    } else {
        (None, None, None)
    };
    write_estimand_explicit_prediction_csv(
        &args.out,
        mean.view(),
        mean.view(),
        Some(mean.view()),
        None,
        &[],
        // Identity link: η and the response share one posterior SD.
        se_opt.as_ref().map(|a| a.view()),
        se_opt.as_ref().map(|a| a.view()),
        mean_lo.as_ref().map(|a| a.view()),
        mean_hi.as_ref().map(|a| a.view()),
        None,
    )?;
    cli_out!(
        "wrote predictions: {} (rows={}){}",
        args.out.display(),
        mean.len(),
        covariance_provenance_note(
            None,
            args.uncertainty
                .then_some(InferenceCovarianceMode::Conditional),
        )
    );
    Ok(())
}

/// Predict for a residual-cascade saved model (#1032): replay the exact
/// multilevel Wendland posterior at each query point. The cascade lives over
/// `d ∈ {2,3}` scattered coordinates with a Gaussian-identity likelihood, so
/// η == mean; the mean reads `basis_row_scaled · coeff` (the nested ε-net bump
/// hierarchy, O(log m) lookups per level), and the posterior variance of the
/// mean replays through the persisted factored precision `predict_chol` — no
/// training design matrix is retained or rebuilt.
pub(crate) fn run_predict_residual_cascade(
    args: &PredictArgs,
    model: &SavedModel,
    data: ndarray::ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
) -> Result<(), String> {
    let (columns, fit) = model
        .saved_residual_cascade()
        .map_err(String::from)?
        .ok_or_else(|| "internal error: residual-cascade predict on a dense model".to_string())?;
    let cols: Vec<usize> = columns
        .iter()
        .map(|name| {
            col_map.get(name).copied().ok_or_else(|| {
                format!("prediction data is missing the model's feature column '{name}'")
            })
        })
        .collect::<Result<_, _>>()?;
    if args.uncertainty && args.covariance_mode == Some(InferenceCovarianceMode::SmoothingCorrected)
    {
        return Err(
            "residual-cascade uncertainty carries only the conditional-on-\u{3bb}\u{302} \
             posterior variance; a smoothing-corrected (Vp) band is not persisted for \
             this model class, and substituting the conditional band under a corrected \
             request would silently under-report uncertainty (#2296). Pass \
             --covariance-mode conditional to accept conditional intervals."
                .to_string(),
        );
    }
    let n = data.nrows();
    let mut mean = Array1::<f64>::zeros(n);
    let mut se = Array1::<f64>::zeros(n);
    let mut point = vec![0.0_f64; cols.len()];
    for i in 0..n {
        for (slot, &c) in point.iter_mut().zip(cols.iter()) {
            *slot = data[(i, c)];
        }
        let (m, v) = fit
            .predict(&point)
            .map_err(|e| format!("residual-cascade predict failed at row {i}: {e}"))?;
        mean[i] = m;
        se[i] = v.max(0.0).sqrt();
    }
    let (se_opt, mean_lo, mean_hi) = if args.uncertainty {
        // `σ̂²` is profiled from the training data, so the pivot is Student-t
        // on the fit's restricted degrees of freedom, not normal.
        let z = gam_predict::IntervalReference::StudentT {
            degrees_of_freedom: fit.residual_degrees_of_freedom(),
        }
        .central_multiplier(args.level)
        .map_err(|error| error.to_string())?;
        let lo = Array1::from_iter(mean.iter().zip(se.iter()).map(|(m, s)| m - z * s));
        let hi = Array1::from_iter(mean.iter().zip(se.iter()).map(|(m, s)| m + z * s));
        (Some(se.clone()), Some(lo), Some(hi))
    } else {
        (None, None, None)
    };
    write_estimand_explicit_prediction_csv(
        &args.out,
        mean.view(),
        mean.view(),
        Some(mean.view()),
        None,
        &[],
        // Identity link: η and the response share one posterior SD.
        se_opt.as_ref().map(|a| a.view()),
        se_opt.as_ref().map(|a| a.view()),
        mean_lo.as_ref().map(|a| a.view()),
        mean_hi.as_ref().map(|a| a.view()),
        None,
    )?;
    cli_out!(
        "wrote predictions: {} (rows={}){}",
        args.out.display(),
        mean.len(),
        covariance_provenance_note(
            None,
            args.uncertainty
                .then_some(InferenceCovarianceMode::Conditional),
        )
    );
    Ok(())
}

/// `gam predict --conformal`: with `--training-data` the exact full-conformal
/// set, or with `--calibration` the split-conformal band, at coverage `--level`, built by
/// `gam_predict::conformal_routes` for a standard model.
fn run_predict_conformal(
    args: &PredictArgs,
    model: &SavedModel,
    ds: &Dataset,
    col_map: &HashMap<String, usize>,
    predict_offset: &Array1<f64>,
    predict_noise_offset: &Array1<f64>,
    effective_offset_column: Option<&str>,
    effective_noise_offset_column: Option<&str>,
) -> Result<(), String> {
    let response_column = |flag: &str| {
        gam::terms::inference::formula_dsl::formula_response_column(&model.payload().formula)
            .ok_or_else(|| {
                format!("{flag}: could not resolve the response column from the saved formula")
            })
    };
    let columns = match (args.training_data.as_ref(), args.calibration.as_ref()) {
        (None, None) => {
            return Err(
                "predict --conformal needs its labeled rows: pass --training-data <the table the \
                 model was fit on> for the exact full-conformal set, or --calibration <a held-out \
                 labeled table> for the split-conformal band"
                    .to_string(),
            );
        }
        (Some(_), Some(_)) => {
            return Err("--training-data and --calibration are mutually exclusive".to_string());
        }
        (Some(training_path), None) => {
            let mut extras = vec![response_column("--training-data")?];
            extras.extend(effective_offset_column.map(str::to_string));
            let training = load_datasetwith_model_schema_extra(training_path, model, &extras)?;
            require_dataset_rows("predict --training-data", training_path, training.values.nrows())?;
            let training_col_map = training.column_map();
            let (training_offset, _) = resolve_predict_offsets(
                model,
                &training,
                &training_col_map,
                effective_offset_column,
                None,
            )?;
            gam_predict::conformal_routes::full_conformal_prediction_columns(
                model,
                &gam_predict::conformal_routes::DesignRows {
                    data: ds.values.view(),
                    col_map,
                    offset: predict_offset,
                },
                &gam_predict::conformal_routes::DesignRows {
                    data: training.values.view(),
                    col_map: &training_col_map,
                    offset: &training_offset,
                },
                args.level,
            )
            .map_err(|err| err.to_string())?
        }
        (None, Some(calibration_path)) => {
            let response = response_column("--calibration")?;
            let mut extras = vec![response];
            extras.extend(
                [effective_offset_column, effective_noise_offset_column]
                    .into_iter()
                    .flatten()
                    .map(str::to_string),
            );
            let calibration = load_datasetwith_model_schema_extra(calibration_path, model, &extras)?;
            require_dataset_rows("predict --calibration", calibration_path, calibration.values.nrows())?;
            let calibration_col_map = calibration.column_map();
            let (calibration_offset, calibration_noise_offset) = resolve_predict_offsets(
                model,
                &calibration,
                &calibration_col_map,
                effective_offset_column,
                effective_noise_offset_column,
            )?;
            gam_predict::conformal_routes::split_conformal_prediction_columns(
                model,
                &gam_predict::conformal_routes::ConformalRows {
                    data: ds.values.view(),
                    col_map,
                    offset: predict_offset,
                    noise_offset: predict_noise_offset,
                },
                &gam_predict::conformal_routes::ConformalRows {
                    data: calibration.values.view(),
                    col_map: &calibration_col_map,
                    offset: &calibration_offset,
                    noise_offset: &calibration_noise_offset,
                },
                args.level,
                args.covariance_mode,
                false,
            )?
        }
    };
    let ordered: Vec<(&str, &[f64])> = [
        "linear_predictor_plugin",
        "mean_plugin",
        "posterior_mean",
        "posterior_mean_standard_error",
        "posterior_mean_lower",
        "posterior_mean_upper",
        "conformal_set_components",
        "conformal_certificate",
    ]
    .into_iter()
    .filter_map(|name| columns.get(name).map(|values| (name, values.as_slice())))
    .collect();
    write_prediction_csv_unified(&args.out, &ordered)?;
    cli_out!(
        "wrote conformal predictions: {} (rows={}, level={})",
        args.out.display(),
        ds.values.nrows(),
        args.level
    );
    Ok(())
}

pub(crate) fn run_predict(args: PredictArgs) -> CliResult<()> {
    validate_level(args.level)?;
    // The observation band is priced at `--level` beside the posterior band, so
    // it is an addition to `--uncertainty`, never a band of its own (and never
    // a conformal band, which `--conformal` already is).
    if args.observation_interval && !args.uncertainty {
        return Err("--observation-interval requires --uncertainty: the observation \
                    (prediction) band is published at --level beside the posterior band"
            .to_string()
            .into());
    }
    if args.observation_interval && args.conformal {
        return Err("--observation-interval and --conformal are two different bands; \
                    --conformal already publishes the conformal prediction set"
            .to_string()
            .into());
    }
    // A multinomial model persists as its own softmax-envelope file, not a
    // scalar `SavedModel`; dispatch on the file discriminator before the
    // standard load so `SavedModel::load_from_path` is never handed one.
    if is_multinomial_model_file(&args.model) {
        if args.conformal {
            return Err("--conformal supports standard models only".to_string().into());
        }
        if args.observation_interval {
            return Err("--observation-interval supports standard models only: a \
                        multinomial prediction publishes no observation band"
                .to_string()
                .into());
        }
        return run_predict_multinomial(&args).map_err(CliError::from);
    }
    let phase_start = std::time::Instant::now();
    let model = SavedModel::load_from_path(&args.model)?;
    log::debug!(
        "[PHASE] predict load-model done elapsed={:.3}s",
        phase_start.elapsed().as_secs_f64()
    );
    // A `--offset-column` / `--noise-offset-column` override at predict time may
    // name a column other than the model's saved offset; keep it (resolved by
    // name below) in addition to the model's referenced columns.
    let (effective_offset_column, effective_noise_offset_column) =
        effective_predict_offset_columns(&model, &args);
    // A prior-weighted fit's observation law is `Var(y_i) = σ̂²/w_i` (#2077): the
    // band for a new row is priced from that row's own weight, so the weight
    // column is a required prediction column exactly when the band is asked for.
    let observation_weight_column = if args.observation_interval {
        model.weight_column.as_deref()
    } else {
        None
    };
    let prediction_extras: Vec<String> = [
        effective_offset_column,
        effective_noise_offset_column,
        observation_weight_column,
    ]
    .into_iter()
    .flatten()
    .map(str::to_string)
    .collect();
    let ds = load_datasetwith_model_schema_extra(&args.new_data, &model, &prediction_extras)?;
    require_dataset_rows("predict", &args.new_data, ds.values.nrows())?;
    log::debug!(
        "[PHASE] predict load-data done elapsed={:.3}s n={}",
        phase_start.elapsed().as_secs_f64(),
        ds.values.nrows()
    );
    let id_values = args
        .id_column
        .as_ref()
        .map(|id_column| {
            load_prediction_id_values(&args.new_data, id_column, ds.values.nrows())
                .map(|values| (id_column.clone(), values))
        })
        .transpose()?;
    let col_map = ds.column_map();
    let training_headers = model.training_headers.as_ref();
    let (predict_offset, predict_noise_offset) = resolve_predict_offsets(
        &model,
        &ds,
        &col_map,
        effective_offset_column,
        effective_noise_offset_column,
    )?;
    let observation_prior_weights = observation_weight_column
        .map(|column| resolve_weight_column(&ds, &col_map, Some(column)))
        .transpose()
        .map_err(|error| {
            format!("failed to resolve the observation band's prior weights: {error}")
        })?;
    let result = if args.conformal {
        run_predict_conformal(
            &args,
            &model,
            &ds,
            &col_map,
            &predict_offset,
            &predict_noise_offset,
            effective_offset_column,
            effective_noise_offset_column,
        )
    } else {
        run_predict_model(
            &args,
            &model,
            ds.values.view(),
            &col_map,
            training_headers,
            &predict_offset,
            &predict_noise_offset,
            effective_noise_offset_column.is_some(),
            observation_prior_weights,
        )
    };
    if result.is_ok() {
        if let Some((id_column, values)) = id_values.as_ref() {
            prepend_id_column_to_prediction_csv(&args.out, id_column, values)?;
        }
    }
    result.map_err(CliError::from)
}

/// Evaluate the labelled-data CTM score used as a generated regressor by a
/// downstream marginal-slope fit.  This is a distinct command from `predict`:
/// ordinary CTM prediction is the response-scale conditional mean and does not
/// consume the observed response.
pub(crate) fn run_transformation_score(args: TransformationScoreArgs) -> CliResult<()> {
    let model = SavedModel::load_from_path(&args.model)?;
    if model.predict_model_class() != PredictModelClass::TransformationNormal {
        return Err(format!(
            "gam transformation-score requires a transformation-normal model; got {}",
            pretty_predict_model_class(model.predict_model_class())
        )
        .into());
    }
    let parsed = parse_formula(model.payload().formula.as_str())?;
    let response_column = parsed.response.trim();
    if response_column.is_empty() || response_column.contains('(') {
        return Err(format!(
            "transformation-normal model formula '{}' has no plain observed-response column",
            model.payload().formula
        )
        .into());
    }

    let effective_offset_column = args
        .offset_column
        .as_deref()
        .or(model.offset_column.as_deref());
    let mut extras = vec![response_column.to_string()];
    if let Some(offset_column) = effective_offset_column
        && !extras.iter().any(|column| column == offset_column)
    {
        extras.push(offset_column.to_string());
    }
    let dataset = load_datasetwith_model_schema_extra(&args.labelled_data, &model, &extras)?;
    require_dataset_rows(
        "transformation-score",
        &args.labelled_data,
        dataset.values.nrows(),
    )?;
    let id_values = args
        .id_column
        .as_ref()
        .map(|id_column| {
            load_prediction_id_values(&args.labelled_data, id_column, dataset.values.nrows())
                .map(|values| (id_column.clone(), values))
        })
        .transpose()?;
    let col_map = dataset.column_map();
    let response_index = resolve_role_col(&col_map, response_column, "observed response")?;
    let response = dataset.values.column(response_index).to_owned();
    let offset = resolve_offset_column(&dataset, &col_map, effective_offset_column)?;
    let scores = build_transformation_normal_observed_scores(
        &model,
        dataset.values.view(),
        &col_map,
        model.training_headers.as_ref(),
        &response,
        &offset,
    )?;
    let score_values = scores.to_vec();
    write_prediction_csv_unified(&args.out, &[("score", &score_values)])?;
    if let Some((id_column, values)) = id_values.as_ref() {
        prepend_id_column_to_prediction_csv(&args.out, id_column, values)?;
    }
    cli_out!(
        "wrote transformation scores: {} (rows={})",
        args.out.display(),
        scores.len()
    );
    Ok(())
}

/// Evaluate the conditional latent residual `ζ = (z − m(a))/√v(a)` of a saved
/// marginal-slope model on a dataset, through the map its fit applied
/// (gam#3016). gamfit returns the same values from
/// `Model.latent_conditional_residual`.
pub(crate) fn run_latent_residual(args: LatentResidualArgs) -> CliResult<()> {
    let model = SavedModel::load_from_path(&args.model)?;
    let columns = model
        .latent_conditional_residual_columns()?
        .into_iter()
        .collect::<Vec<_>>();
    let dataset = load_datasetwith_model_schema_columns(&args.data, &model, &columns)?;
    require_dataset_rows("latent-residual", &args.data, dataset.values.nrows())?;
    let id_values = args
        .id_column
        .as_ref()
        .map(|id_column| {
            load_prediction_id_values(&args.data, id_column, dataset.values.nrows())
                .map(|values| (id_column.clone(), values))
        })
        .transpose()?;
    let residual = model
        .latent_conditional_residual(dataset.values.view(), &dataset.column_map())
        .map_err(|error| error.to_string())?
        .ok_or_else(|| {
            "gam latent-residual requires a marginal-slope model fitted with a conditional \
             latent law (latent_measure = \"conditional-location-scale\"); this model's fit \
             consumed none"
                .to_string()
        })?;
    let residual_values = residual.to_vec();
    write_prediction_csv_unified(&args.out, &[("residual", &residual_values)])?;
    if let Some((id_column, values)) = id_values.as_ref() {
        prepend_id_column_to_prediction_csv(&args.out, id_column, values)?;
    }
    cli_out!(
        "wrote latent conditional residuals: {} (rows={})",
        args.out.display(),
        residual.len()
    );
    Ok(())
}

fn build_saved_latent_window_alo_input(
    model: &SavedModel,
    data: ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
    training_headers: Option<&Vec<String>>,
    primary_offset: &Array1<f64>,
    noise_offset_supplied: bool,
) -> Result<gam_predict::SavedModelAloInput, String> {
    let mode = require_saved_survival_likelihood_mode(model)?;
    if !matches!(
        mode,
        SurvivalLikelihoodMode::Latent | SurvivalLikelihoodMode::LatentBinary
    ) {
        return Err(format!(
            "saved latent-window ALO carrier cannot rebuild {mode:?} survival"
        ));
    }
    if noise_offset_supplied {
        return Err("saved latent-window ALO has no secondary offset coordinate".to_string());
    }
    if model.has_baseline_time_wiggle() {
        return Err(
            "saved latent-window ALO model contains forbidden baseline timewiggle metadata"
                .to_string(),
        );
    }
    let n = data.nrows();
    if n == 0 || primary_offset.len() != n {
        return Err(format!(
            "saved latent-window ALO row mismatch: data={n}, primary_offset={}",
            primary_offset.len()
        ));
    }
    let event_name = model.survival_event.as_ref().ok_or_else(|| {
        "saved latent-window ALO model is missing its fitted event column".to_string()
    })?;
    let event_column = resolve_role_col(col_map, event_name, "survival event")?;
    let event = Array1::from_vec(
        data.column(event_column)
            .iter()
            .copied()
            .enumerate()
            .map(|(row, value)| {
                let code = survival_event_code_from_value(value, row)?;
                if code > 1 {
                    return Err(format!(
                        "saved latent-window ALO event[{row}] must be exactly 0 or 1, got {code}"
                    ));
                }
                Ok(code)
            })
            .collect::<Result<Vec<_>, String>>()?,
    );

    let time_columns = resolve_saved_survival_time_columns(model, col_map)?;
    let mut age_entry = Array1::<f64>::zeros(n);
    let mut age_exit = Array1::<f64>::zeros(n);
    for row in 0..n {
        let (entry, exit) = normalize_survival_time_pair(
            time_columns.row_entry_time(data, row),
            data[[row, time_columns.exit_col]],
            row,
        )?;
        age_entry[row] = entry;
        age_exit[row] = exit;
    }

    let termspec = resolve_termspec_for_prediction(
        &model.resolved_termspec,
        training_headers,
        col_map,
        "resolved_termspec",
    )?;
    let clipped = model.axis_clip_to_training_ranges(data, col_map);
    let design_input = clipped.as_ref().map_or(data, |values| values.view());
    let mean_build = build_term_collection_design(design_input, &termspec)
        .map_err(|error| format!("failed to build saved latent-window ALO mean design: {error}"))?;
    let mean_offset = mean_build
        .compose_offset(primary_offset.view(), "saved latent-window ALO mean block")
        .map_err(|error| error.to_string())?;

    let time_config = load_survival_time_basis_config_from_model(model)?;
    let mut time_build = build_survival_time_basis(&age_entry, &age_exit, time_config, None)?;
    let anchor = model.survival_time_anchor.ok_or_else(|| {
        "saved latent-window ALO model is missing survival_time_anchor".to_string()
    })?;
    let resolved_time_config = resolved_survival_time_basis_config_from_build(
        &time_build.basisname,
        time_build.degree,
        time_build.knots.as_ref(),
        time_build.keep_cols.as_ref(),
    )?;
    let anchor_row = evaluate_survival_time_basis_row(anchor, &resolved_time_config)?;
    center_survival_time_designs_at_anchor(
        &mut time_build.x_entry_time,
        &mut time_build.x_exit_time,
        &anchor_row,
    )?;
    require_structural_survival_time_basis(&time_build.basisname, "saved latent-window ALO")?;
    let baseline_config = saved_survival_runtime_baseline_config(model)?;
    let (_, loading) = fixed_hazard_multiplier_from_saved_family(&model.family_state)?;
    let prepared = prepare_survival_time_stack(
        &age_entry,
        &age_exit,
        &baseline_config,
        mode,
        None,
        anchor,
        survival_derivative_guard_for_likelihood(mode),
        &time_build,
        None,
        Some(loading),
    )?;
    let time = gam_predict::SavedSurvivalAffineBlockAloInput::new(
        prepared.time_design_entry,
        prepared.time_design_exit,
        prepared.time_design_derivative_exit,
        prepared.eta_offset_entry,
        prepared.eta_offset_exit,
        prepared.derivative_offset_exit,
    )?;
    let input = match mode {
        SurvivalLikelihoodMode::Latent => gam_predict::SavedSurvivalAloInput::Latent(
            gam_predict::SavedLatentSurvivalAloInput::new(
                event,
                time,
                mean_build.design,
                mean_offset,
                prepared.unloaded_mass_entry,
                prepared.unloaded_mass_exit,
                prepared.unloaded_hazard_exit,
            )?,
        ),
        SurvivalLikelihoodMode::LatentBinary => gam_predict::SavedSurvivalAloInput::LatentBinary(
            gam_predict::SavedLatentBinaryAloInput::new(
                event,
                time,
                mean_build.design,
                mean_offset,
                prepared.unloaded_mass_entry,
                prepared.unloaded_mass_exit,
            )?,
        ),
        SurvivalLikelihoodMode::Transformation
        | SurvivalLikelihoodMode::Weibull
        | SurvivalLikelihoodMode::LocationScale
        | SurvivalLikelihoodMode::MarginalSlope => {
            return Err(format!(
                "internal: non-latent mode {mode:?} reached latent-window ALO assembly"
            ));
        }
    };
    Ok(gam_predict::SavedModelAloInput::survival(input))
}

pub(crate) struct LatentWindowPluginJet {
    survival: f64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SavedLatentWindowKind {
    Survival,
    EventProbability,
}

impl SavedLatentWindowKind {
    fn family_label(self) -> &'static str {
        match self {
            SavedLatentWindowKind::Survival => "saved latent survival",
            SavedLatentWindowKind::EventProbability => "saved latent binary",
        }
    }

    fn covariance_label(self) -> &'static str {
        match self {
            SavedLatentWindowKind::Survival => "saved latent survival",
            SavedLatentWindowKind::EventProbability => "saved latent binary",
        }
    }

    fn response_from_survival(self, survival: f64) -> f64 {
        match self {
            SavedLatentWindowKind::Survival => survival,
            SavedLatentWindowKind::EventProbability => 1.0 - survival,
        }
    }

    fn write_predictions(
        self,
        path: &Path,
        eta: ArrayView1<'_, f64>,
        mean_plugin: ArrayView1<'_, f64>,
        mean: ArrayView1<'_, f64>,
        band: Option<ResponseBand<'_>>,
    ) -> CliResult<()> {
        match self {
            // The window integrates the response over the local posterior of
            // `(η, q_entry, q_exit)`; no single η SD describes that band.
            SavedLatentWindowKind::Survival => {
                write_survival_prediction_csv(path, eta, mean_plugin, mean, None, band)
            }
            SavedLatentWindowKind::EventProbability => {
                write_survival_binary_prediction_csv(path, eta, mean_plugin, mean, band, None)
            }
        }
    }
}

pub(crate) struct PreparedSavedLatentWindowPrediction {
    sigma: f64,
    fit: UnifiedFitResult,
    eta: Array1<f64>,
    q_entry: Array1<f64>,
    q_exit: Array1<f64>,
}

/// One latent-window row's posterior standard deviation and central interval,
/// both read from the law its posterior mean is the mean of (gam#3560).
///
/// `row_mean` is that published mean. The deviation is the square root of the
/// CENTRED second moment, a sum of non-negative terms: `E[S²] − E[S]²` resolves
/// the variance of a nearly-certain window only to the rounding of
/// `E[S²] ≈ E[S]²`, and reported that rounding — or the zero a clip made of it —
/// as the row's standard error (gam#4086 made the same repair to the
/// location-scale producer).
///
/// The interval is the law's own central one. `mean ± z·sd` clamped to `[0, 1]`
/// is not an interval of that law at all: on a window whose survival is near
/// either rail it carries every miss in one tail and covers an endpoint the law
/// never reaches, so it is conservative in the high-survival regime and
/// anti-conservative in the low one. Its ends are values the response attains,
/// so nothing is clamped. A law with no spread along any coordinate is a point
/// mass in the response, and its interval is that point.
///
/// The axis the interval resolves exactly is chosen among those the window
/// survival is MONOTONE along, not by responsiveness alone. This row's response
/// projects a node outside the monotone time block's cone onto its boundary
/// (`q_exit = x[2].max(q_entry)` above), and that projection makes the entry
/// coordinate move the exit offset too wherever it is active, so the window
/// survival can turn over in `q_entry` while staying monotone in the latent mean
/// and the exit offset. Resolving a coordinate it turns over along would refuse
/// the whole prediction; the factorization is an identity for every ordering, so
/// taking a coordinate that is monotone is choosing a valid decomposition rather
/// than falling back from an invalid one.
fn latent_window_row_band(
    quadctx: &gam::quadrature::QuadratureContext,
    row_mu: [f64; 3],
    row_cov: [[f64; 3]; 3],
    row_mean: f64,
    level: f64,
    response: impl Fn([f64; 3]) -> Result<f64, String>,
) -> Result<(f64, f64, f64), String> {
    let variance = gam::quadrature::normal_expectation_nd_adaptive_result::<3, _, _, String>(
        quadctx,
        row_mu,
        row_cov,
        15,
        |x| {
            response(x).map(|value| {
                let deviation = value - row_mean;
                deviation * deviation
            })
        },
    )?;
    let (lower, upper) =
        gam::quadrature::central_response_interval_on_a_monotone_axis::<3, _, String>(
            quadctx, row_mu, row_cov, 15, level, &response,
        )?
        .unwrap_or((row_mean, row_mean));
    Ok((variance.max(0.0).sqrt(), lower, upper))
}

pub(crate) fn latent_window_plugin_survival(
    quadctx: &gam::quadrature::QuadratureContext,
    q_entry: f64,
    q_exit: f64,
    unloaded_mass_entry: f64,
    unloaded_mass_exit: f64,
    mu: f64,
    sigma: f64,
) -> Result<LatentWindowPluginJet, String> {
    let row = gam::families::survival::lognormal_kernel::LatentSurvivalRow::right_censored(
        q_entry.exp(),
        q_exit.exp(),
        unloaded_mass_entry,
        unloaded_mass_exit,
    );
    let jet = gam::families::survival::lognormal_kernel::LatentSurvivalRowJet::evaluate(
        quadctx, &row, mu, sigma,
    )
    .map_err(|e| format!("latent hazard-window prediction failed: {e}"))?;
    Ok(LatentWindowPluginJet {
        survival: jet.log_lik.exp().clamp(0.0, 1.0),
    })
}

pub(crate) fn block_range_by_role(
    fit: &UnifiedFitResult,
    role: BlockRole,
) -> Option<std::ops::Range<usize>> {
    let mut offset = 0usize;
    for block in &fit.blocks {
        let end = offset + block.beta.len();
        if block.role == role {
            return Some(offset..end);
        }
        offset = end;
    }
    None
}

pub(crate) fn saved_latent_window_local_covariances(
    cov_design: &DesignMatrix,
    x_time_entry: &Array2<f64>,
    x_time_exit: &Array2<f64>,
    fit: &UnifiedFitResult,
    backend: &PredictionCovarianceBackend<'_>,
    kind: SavedLatentWindowKind,
) -> Result<Vec<Vec<Array1<f64>>>, String> {
    let fit_dim = backend.nrows();
    let mean_range = block_range_by_role(fit, BlockRole::Mean).ok_or_else(|| {
        format!(
            "{} model is missing its mean block",
            kind.covariance_label()
        )
    })?;
    let time_range = block_range_by_role(fit, BlockRole::Time).ok_or_else(|| {
        format!(
            "{} model is missing its time block",
            kind.covariance_label()
        )
    })?;
    rowwise_local_covariances(backend, cov_design.nrows(), 3, |rows| {
        let mean_rows = cov_design
            .try_row_chunk(rows.clone())
            .map_err(|e| e.to_string())?;
        let time_entry_rows = x_time_entry.slice(s![rows.clone(), ..]).to_owned();
        let time_exit_rows = x_time_exit.slice(s![rows.clone(), ..]).to_owned();
        let mut mean_grad = Array2::<f64>::zeros((mean_rows.nrows(), fit_dim));
        mean_grad
            .slice_mut(s![.., mean_range.clone()])
            .assign(&mean_rows);
        let mut entry_grad = Array2::<f64>::zeros((time_entry_rows.nrows(), fit_dim));
        entry_grad
            .slice_mut(s![.., time_range.clone()])
            .assign(&time_entry_rows);
        let mut exit_grad = Array2::<f64>::zeros((time_exit_rows.nrows(), fit_dim));
        exit_grad
            .slice_mut(s![.., time_range.clone()])
            .assign(&time_exit_rows);
        Ok(vec![mean_grad, entry_grad, exit_grad])
    })
    .map_err(|e| {
        format!(
            "{} covariance application failed: {e}",
            kind.covariance_label()
        )
    })
}

pub(crate) fn prepare_saved_latent_window_prediction(
    model: &SavedModel,
    cov_design: &DesignMatrix,
    prepared: &PreparedSurvivalTimeStack,
    primary_offset: &Array1<f64>,
    kind: SavedLatentWindowKind,
) -> Result<PreparedSavedLatentWindowPrediction, String> {
    let (sigma, _) = fixed_hazard_multiplier_from_saved_family(&model.family_state)?;
    let fit = fit_result_from_saved_model_for_prediction(model)?;
    let beta_block = fit.block_by_role(BlockRole::Mean).ok_or_else(|| {
        format!(
            "{} model is missing its mean coefficient block",
            kind.family_label()
        )
    })?;
    let beta = beta_block.beta.clone();
    if beta.len() != cov_design.ncols() {
        return Err(format!(
            "{} model/design mismatch: beta has {} coefficients but design has {} columns",
            kind.family_label(),
            beta.len(),
            cov_design.ncols()
        ));
    }
    let beta_time = fit.beta_time().to_owned();
    if beta_time.is_empty() {
        return Err(format!(
            "{} model is missing its time coefficient block",
            kind.family_label()
        ));
    }
    if beta_time.len() != prepared.time_design_exit.ncols() {
        return Err(format!(
            "{} time/design mismatch: beta_time has {} coefficients but rebuilt time design has {} columns",
            kind.family_label(),
            beta_time.len(),
            prepared.time_design_exit.ncols()
        ));
    }
    let eta = cov_design.dot(&beta) + primary_offset;
    let q_entry = prepared.time_design_entry.dot(&beta_time) + &prepared.eta_offset_entry;
    let q_exit = prepared.time_design_exit.dot(&beta_time) + &prepared.eta_offset_exit;

    Ok(PreparedSavedLatentWindowPrediction {
        sigma,
        fit,
        eta,
        q_entry,
        q_exit,
    })
}

pub(crate) fn run_predict_saved_latent_window_impl(
    args: &PredictArgs,
    model: &SavedModel,
    cov_design: &DesignMatrix,
    prepared: &PreparedSurvivalTimeStack,
    primary_offset: &Array1<f64>,
    kind: SavedLatentWindowKind,
) -> Result<(), String> {
    let state =
        prepare_saved_latent_window_prediction(model, cov_design, prepared, primary_offset, kind)?;
    let n = cov_design.nrows();
    let quadctx = gam::quadrature::QuadratureContext::new();
    let plugin_jets = (0..n)
        .map(|i| {
            latent_window_plugin_survival(
                &quadctx,
                state.q_entry[i],
                state.q_exit[i],
                prepared.unloaded_mass_entry[i],
                prepared.unloaded_mass_exit[i],
                state.eta[i],
                state.sigma,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let plugin_mean = Array1::from_vec(
        plugin_jets
            .iter()
            .map(|jet| kind.response_from_survival(jet.survival))
            .collect(),
    );

    let covariance_mode = resolved_covariance_mode(args, model);
    let local_covariances = {
        let backend = prediction_backend_from_model(model, covariance_mode)?;
        if backend.nrows() != state.fit.beta.len() {
            return Err(format!(
                "{} covariance/backend mismatch: got dimension {}, expected {}",
                kind.covariance_label(),
                backend.nrows(),
                state.fit.beta.len()
            ));
        }
        let x_time_entry = prepared
            .time_design_entry
            .try_to_dense_arc("latent survival entry time covariance design")?;
        let x_time_exit = prepared
            .time_design_exit
            .try_to_dense_arc("latent survival exit time covariance design")?;
        Some(saved_latent_window_local_covariances(
            cov_design,
            &x_time_entry,
            &x_time_exit,
            &state.fit,
            &backend,
            kind,
        )?)
    };

    let mean: Array1<f64>;
    // Every band field is produced together or not at all, so they are bound
    // from this block rather than pre-set to `None` and overwritten.
    let (mean_sd, mean_lo, mean_hi) = {
        let local_cov = local_covariances.as_ref().ok_or_else(|| {
            "internal error: latent window posterior mean requires local covariance".to_string()
        })?;
        let mut posterior_mean = Array1::<f64>::zeros(n);
        let mut response_sd = if args.uncertainty {
            Some(Array1::<f64>::zeros(n))
        } else {
            None
        };
        let mut response_lower = if args.uncertainty {
            Some(Array1::<f64>::zeros(n))
        } else {
            None
        };
        let mut response_upper = if args.uncertainty {
            Some(Array1::<f64>::zeros(n))
        } else {
            None
        };
        if args.uncertainty {
            validate_level(args.level)?;
        }
        for i in 0..n {
            let row_mu = [state.eta[i], state.q_entry[i], state.q_exit[i]];
            let row_cov = [
                [
                    local_cov[0][0][i].max(0.0),
                    local_cov[0][1][i],
                    local_cov[0][2][i],
                ],
                [
                    local_cov[1][0][i],
                    local_cov[1][1][i].max(0.0),
                    local_cov[1][2][i],
                ],
                [
                    local_cov[2][0][i],
                    local_cov[2][1][i],
                    local_cov[2][2][i].max(0.0),
                ],
            ];
            // The Gaussian approximation of the coefficient posterior is not
            // confined to the cone the monotone time block lives in, so a
            // displaced node can carry `Λ(exit) < Λ(entry)` — a baseline no
            // fitted coefficient can produce and a row the kernel refuses
            // (`mass_exit >= mass_entry`). A node outside the cone is projected
            // onto its boundary: the window carries no event mass there. With
            // the plug-in point this never arose; the posterior mean integrates
            // the approximation's tails and has to say what they mean.
            let response = |x: [f64; 3]| -> Result<f64, String> {
                let q_entry = x[1];
                let q_exit = x[2].max(q_entry);
                latent_window_plugin_survival(
                    &quadctx,
                    q_entry,
                    q_exit,
                    prepared.unloaded_mass_entry[i],
                    prepared.unloaded_mass_exit[i],
                    x[0],
                    state.sigma,
                )
                .map(|jet| kind.response_from_survival(jet.survival))
            };
            let first = gam::quadrature::normal_expectation_nd_adaptive_result::<3, _, _, String>(
                &quadctx, row_mu, row_cov, 15, &response,
            )?;
            let row_mean = first.clamp(0.0, 1.0);
            posterior_mean[i] = row_mean;
            if args.uncertainty {
                let (deviation, lower, upper) = latent_window_row_band(
                    &quadctx, row_mu, row_cov, row_mean, args.level, &response,
                )?;
                if let Some(sd) = response_sd.as_mut() {
                    sd[i] = deviation;
                }
                if let Some(lo) = response_lower.as_mut() {
                    lo[i] = lower;
                }
                if let Some(hi) = response_upper.as_mut() {
                    hi[i] = upper;
                }
            }
        }
        mean = posterior_mean;
        (response_sd, response_lower, response_upper)
    };

    kind.write_predictions(
        &args.out,
        state.eta.view(),
        plugin_mean.view(),
        mean.view(),
        ResponseBand::from_parts(
            mean_sd.as_ref().map(|a| a.view()),
            mean_lo.as_ref().map(|a| a.view()),
            mean_hi.as_ref().map(|a| a.view()),
        )?,
    )?;
    cli_out!(
        "wrote predictions: {} (rows={}){}",
        args.out.display(),
        mean.len(),
        // The CLI resolved this mode against the saved matrices itself
        // (`prediction_backend_from_model` hard-errors when the requested
        // definition is absent), so on success the resolved source equals the
        // request. Both the posterior-mean point and the band use the same
        // backend here.
        covariance_provenance_note(
            Some(covariance_mode),
            args.uncertainty.then_some(covariance_mode),
        )
    );
    Ok(())
}

pub(crate) fn run_predict_saved_latent_survival(
    args: &PredictArgs,
    model: &SavedModel,
    cov_design: &DesignMatrix,
    prepared: &PreparedSurvivalTimeStack,
    primary_offset: &Array1<f64>,
) -> Result<(), String> {
    run_predict_saved_latent_window_impl(
        args,
        model,
        cov_design,
        prepared,
        primary_offset,
        SavedLatentWindowKind::Survival,
    )
}

pub(crate) fn run_predict_saved_latent_binary(
    args: &PredictArgs,
    model: &SavedModel,
    cov_design: &DesignMatrix,
    prepared: &PreparedSurvivalTimeStack,
    primary_offset: &Array1<f64>,
) -> Result<(), String> {
    run_predict_saved_latent_window_impl(
        args,
        model,
        cov_design,
        prepared,
        primary_offset,
        SavedLatentWindowKind::EventProbability,
    )
}

/// Survival marginal-slope prediction publishes exactly what the library's
/// `predict_survival` computes (gam#3316): the posterior-mean survival at each
/// row's own exit time from the same integration rule, the plug-in beside it by
/// name, and the same refusal of a surface whose survival rises (gam#3026). The
/// CLI formerly rebuilt the predictor here and published the probit-normal
/// integral of a delta-method Gaussian for eta, a different quantity wherever
/// the anchored index is nonlinear in the coefficients.
fn run_predict_saved_survival_marginal_slope(
    args: &PredictArgs,
    model: &SavedModel,
    data: ndarray::ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
    training_headers: Option<&Vec<String>>,
    primary_offset: &Array1<f64>,
    noise_offset: &Array1<f64>,
    covariance_mode: InferenceCovarianceMode,
) -> Result<(), String> {
    use gam::families::survival::predict::{
        SurvivalPredictEstimand, SurvivalPredictRequest, SurvivalPredictionCovarianceMode,
        predict_survival, predict_survival_with_band,
    };
    if args.uncertainty {
        validate_level(args.level)?;
    }
    let survival_covariance_mode = match covariance_mode {
        InferenceCovarianceMode::Conditional => SurvivalPredictionCovarianceMode::Conditional,
        InferenceCovarianceMode::SmoothingCorrected => {
            SurvivalPredictionCovarianceMode::SmoothingCorrected
        }
    };
    let request = SurvivalPredictRequest {
        model,
        data,
        col_map,
        training_headers,
        primary_offset,
        noise_offset,
        time_grid: None,
        with_uncertainty: args.uncertainty,
        estimand: SurvivalPredictEstimand::PosteriorMean,
    };
    // Under `--uncertainty` the band is the central interval of the posterior
    // law of `S` the library forms beside the mean (gam#3560), not
    // `mean ± z·sd` clamped to `[0, 1]`.
    let result = if args.uncertainty {
        predict_survival_with_band(request, survival_covariance_mode, args.level)
    } else {
        predict_survival(request, survival_covariance_mode)
    }
    .map_err(|e| format!("survival marginal-slope predict failed: {e}"))?;
    // Without a time grid every row is evaluated at its own exit time, so each
    // surface has exactly one column.
    let own_exit = |surface: &Array2<f64>, name: &str| -> Result<Array1<f64>, String> {
        if surface.ncols() != 1 {
            return Err(format!(
                "internal error: survival marginal-slope {name} has {} time columns at the rows' own exit times",
                surface.ncols()
            ));
        }
        Ok(surface.column(0).to_owned())
    };
    let mean = own_exit(&result.survival, "posterior-mean survival")?;
    let survival_plugin = own_exit(
        result.survival_plugin.as_ref().ok_or_else(|| {
            "internal error: posterior-mean survival prediction carries no plug-in surface"
                .to_string()
        })?,
        "plug-in survival",
    )?;
    let (eta_se, survival_sd, mean_lo, mean_hi) = if args.uncertainty {
        let eta_se = result.eta_se.clone().ok_or_else(|| {
            "internal error: survival marginal-slope eta_se missing under --uncertainty".to_string()
        })?;
        let survival_sd = own_exit(
            result.survival_se.as_ref().ok_or_else(|| {
                "internal error: survival marginal-slope survival_se missing under --uncertainty"
                    .to_string()
            })?,
            "survival posterior standard deviation",
        )?;
        let lo = own_exit(
            result.survival_lower.as_ref().ok_or_else(|| {
                "internal error: survival marginal-slope survival_lower missing under --uncertainty"
                    .to_string()
            })?,
            "survival band lower end",
        )?;
        let hi = own_exit(
            result.survival_upper.as_ref().ok_or_else(|| {
                "internal error: survival marginal-slope survival_upper missing under --uncertainty"
                    .to_string()
            })?,
            "survival band upper end",
        )?;
        (Some(eta_se), Some(survival_sd), Some(lo), Some(hi))
    } else {
        (None, None, None, None)
    };
    write_survival_prediction_csv(
        &args.out,
        result.linear_predictor.view(),
        survival_plugin.view(),
        mean.view(),
        eta_se.as_ref().map(|values| values.view()),
        ResponseBand::from_parts(
            survival_sd.as_ref().map(|values| values.view()),
            mean_lo.as_ref().map(|values| values.view()),
            mean_hi.as_ref().map(|values| values.view()),
        )?,
    )?;
    // Result-owned provenance (#2296): the point integral ran under the
    // requested covariance; the bands report what the engine says it used.
    let uncertainty_source = result.covariance_source.map(|source| match source {
        SurvivalPredictionCovarianceMode::Conditional => InferenceCovarianceMode::Conditional,
        SurvivalPredictionCovarianceMode::SmoothingCorrected => {
            InferenceCovarianceMode::SmoothingCorrected
        }
    });
    cli_out!(
        "wrote predictions: {} (rows={}){}",
        args.out.display(),
        mean.len(),
        covariance_provenance_note(Some(covariance_mode), uncertainty_source)
    );
    let provenance = model
        .fit_result
        .as_ref()
        .and_then(gam_predict::PointCovarianceProvenance::of_fit);
    if let Some(line) = point_covariance_provenance_line(provenance.as_ref()) {
        cli_out!("{line}");
    }
    Ok(())
}

pub(crate) fn run_predict_survival(
    args: &PredictArgs,
    model: &SavedModel,
    data: ndarray::ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
    training_headers: Option<&Vec<String>>,
    primary_offset: &Array1<f64>,
    noise_offset: &Array1<f64>,
) -> Result<(), String> {
    // `survival_entry == None` means the training response was the
    // right-censored shorthand `Surv(time, event)`; entry times are
    // synthesized as zero at prediction time too. Resolution flows
    // through the shared `resolve_saved_survival_time_columns` helper
    // so the CLI predict, library predict, FFI predict, and CLI sample
    // paths all agree on the same fallback contract.
    let time_cols = resolve_saved_survival_time_columns(model, col_map)?;
    let exit_col = time_cols.exit_col;
    let covariance_mode = resolved_covariance_mode(args, model);
    if require_saved_survival_likelihood_mode(model)? == SurvivalLikelihoodMode::MarginalSlope {
        return run_predict_saved_survival_marginal_slope(
            args,
            model,
            data,
            col_map,
            training_headers,
            primary_offset,
            noise_offset,
            covariance_mode,
        );
    }
    let termspec = resolve_termspec_for_prediction(
        &model.resolved_termspec,
        training_headers,
        col_map,
        "resolved_termspec",
    )?;
    let cov_clipped = model.axis_clip_to_training_ranges(data, col_map);
    let cov_input = cov_clipped.as_ref().map_or(data, |arr| arr.view());
    let cov_design = build_term_collection_design(cov_input, &termspec)
        .map_err(|e| format!("failed to build survival prediction design: {e}"))?;
    let n = data.nrows();
    if primary_offset.len() != n || noise_offset.len() != n {
        return Err(format!(
            "survival prediction offset length mismatch: rows={n}, offset={}, noise_offset={}",
            primary_offset.len(),
            noise_offset.len()
        ));
    }
    let effective_primary_offset = cov_design
        .compose_offset(primary_offset.view(), "survival CLI covariate block")
        .map_err(|error| error.to_string())?;
    let p_cov = cov_design.design.ncols();
    let mut age_entry = Array1::<f64>::zeros(n);
    let mut age_exit = Array1::<f64>::zeros(n);
    for i in 0..n {
        let (t0, t1) = normalize_survival_time_pair(
            time_cols.row_entry_time(data, i),
            data[[i, exit_col]],
            i,
        )?;
        age_entry[i] = t0;
        age_exit[i] = t1;
    }
    let saved_likelihood_mode = require_saved_survival_likelihood_mode(model)?;
    // Single-cause Weibull without a learned baseline timewiggle carries its
    // ENTIRE log-cumulative-hazard baseline in the fitted `[1, log t]` linear
    // time-basis coefficients, NOT in a parametric offset. The fit centers that
    // basis at the survival time anchor (which zeroes the constant column so
    // `beta[0]` is unidentified) and carries a Linear (zero) parametric offset,
    // so the fitted baseline is exactly `beta[1] * (log t - log anchor)`. The
    // saved model still records a `Weibull` baseline target (recovered
    // scale/shape) for CIF/reporting, but re-entering it here as a parametric
    // offset AND predicting against the un-centered basis double-counts the
    // baseline (offset + beta): the fitted log-cumulative-hazard slope comes
    // back ~2·k and the default posterior-mean survival collapses to a flat 0.5
    // because the unidentified constant column's enormous posterior variance
    // propagates through predict (issue #2129; same double-count the library
    // predict path already avoids for #897). Mirror the fit — and the library
    // predict path — by centering the basis at the anchor and forcing a zero
    // baseline offset. Weibull-WITH-timewiggle is a different regime (the
    // parametric offset IS the baseline and beta carries only the wiggle
    // deviation), so it is excluded.
    let weibull_baseline_in_beta = saved_likelihood_mode == SurvivalLikelihoodMode::Weibull
        && !model.has_baseline_time_wiggle();
    let time_cfg = load_survival_time_basis_config_from_model(model)?;
    let mut time_build = build_survival_time_basis(&age_entry, &age_exit, time_cfg.clone(), None)?;
    let resolved_time_cfg = resolved_survival_time_basis_config_from_build(
        &time_build.basisname,
        time_build.degree,
        time_build.knots.as_ref(),
        time_build.keep_cols.as_ref(),
    )?;
    // The fit centers every non-empty time design, so prediction does too. The
    // former likelihood-mode allow-list omitted Transformation and evaluated
    // Royston-Parmar's centered coefficients against uncentered rows whenever
    // the saved anchor was interior (gam#2705). The design itself is the
    // authority; adding another likelihood can no longer reopen this defect.
    if time_build.x_exit_time.ncols() > 0 {
        let time_anchor = model
            .survival_time_anchor
            .ok_or_else(|| "saved survival model missing survival_time_anchor".to_string())?;
        let time_anchor_row = evaluate_survival_time_basis_row(time_anchor, &resolved_time_cfg)?;
        center_survival_time_designs_at_anchor(
            &mut time_build.x_entry_time,
            &mut time_build.x_exit_time,
            &time_anchor_row,
        )?;
    }
    if saved_likelihood_mode != SurvivalLikelihoodMode::Weibull
        && !model.has_baseline_time_wiggle()
    {
        require_structural_survival_time_basis(&time_build.basisname, "saved survival sampling")?;
    }
    let baseline_cfg = if weibull_baseline_in_beta {
        // Zero parametric offset: the baseline lives entirely in the
        // anchor-centered linear time-basis coefficients (see the note above).
        SurvivalBaselineConfig {
            target: SurvivalBaselineTarget::Linear,
            scale: None,
            shape: None,
            rate: None,
            makeham: None,
        }
    } else {
        saved_survival_runtime_baseline_config(model)?
    };
    if matches!(
        saved_likelihood_mode,
        SurvivalLikelihoodMode::Latent | SurvivalLikelihoodMode::LatentBinary
    ) {
        let (_, loading) = fixed_hazard_multiplier_from_saved_family(&model.family_state)?;
        if model.has_baseline_time_wiggle() {
            return Err(
                "saved latent survival/binary model contains baseline timewiggle metadata; refit without timewiggle(...)"
                    .to_string(),
            );
        }
        let time_anchor = model
            .survival_time_anchor
            .ok_or_else(|| "saved survival model missing survival_time_anchor".to_string())?;
        let prepared = prepare_survival_time_stack(
            &age_entry,
            &age_exit,
            &baseline_cfg,
            saved_likelihood_mode,
            None,
            time_anchor,
            survival_derivative_guard_for_likelihood(saved_likelihood_mode),
            &time_build,
            None,
            Some(loading),
        )?;
        return match saved_likelihood_mode {
            SurvivalLikelihoodMode::Latent => run_predict_saved_latent_survival(
                args,
                model,
                &cov_design.design,
                &prepared,
                &effective_primary_offset,
            ),
            SurvivalLikelihoodMode::LatentBinary => run_predict_saved_latent_binary(
                args,
                model,
                &cov_design.design,
                &prepared,
                &effective_primary_offset,
            ),
            SurvivalLikelihoodMode::Transformation
            | SurvivalLikelihoodMode::Weibull
            | SurvivalLikelihoodMode::LocationScale
            | SurvivalLikelihoodMode::MarginalSlope => Err(
                "internal: non-latent survival modes are routed earlier; this branch is gated by an outer `if matches!(_, Latent | LatentBinary)` and cannot fire".to_string(),
            ),
        };
    }
    let saved_location_scale_inverse_link =
        if saved_likelihood_mode == SurvivalLikelihoodMode::LocationScale {
            Some(resolve_survival_inverse_link_from_saved(model)?)
        } else {
            None
        };
    let (mut eta_offset_entry, mut eta_offset_exit, mut derivative_offset_exit) =
        build_survival_time_offsets_for_likelihood(
            &age_entry,
            &age_exit,
            &baseline_cfg,
            saved_likelihood_mode,
            saved_location_scale_inverse_link.as_ref(),
        )?;
    if saved_likelihood_mode == SurvivalLikelihoodMode::LocationScale {
        let time_anchor = model
            .survival_time_anchor
            .ok_or_else(|| "saved survival model missing survival_time_anchor".to_string())?;
        add_survival_time_derivative_guard_offset(
            &age_entry,
            &age_exit,
            time_anchor,
            survival_derivative_guard_for_likelihood(saved_likelihood_mode),
            &mut eta_offset_entry,
            &mut eta_offset_exit,
            &mut derivative_offset_exit,
        )?;
    }
    let saved_timewiggle_runtime = model.saved_baseline_time_wiggle()?;
    if saved_likelihood_mode == SurvivalLikelihoodMode::LocationScale {
        let saved_fit = saved_survival_location_scale_fit_result(model)?;
        let saved_structure = model
            .survival_location_scale_structure
            .as_ref()
            .ok_or_else(|| {
                "saved survival location-scale model is missing exact replay structure".to_string()
            })?;
        let survival_inverse_link = saved_location_scale_inverse_link
            .clone()
            .ok_or_else(|| "saved location-scale model missing inverse link".to_string())?;
        let thresholdspec = resolve_termspec_for_prediction(
            &model.resolved_termspec,
            training_headers,
            col_map,
            "resolved_termspec",
        )?;
        let threshold_clipped = model.axis_clip_to_training_ranges(data, col_map);
        let threshold_input = threshold_clipped.as_ref().map_or(data, |arr| arr.view());
        let threshold_design = build_term_collection_design(threshold_input, &thresholdspec)
            .map_err(|e| format!("failed to build survival threshold design: {e}"))?;
        let log_sigmaspec = resolve_termspec_for_prediction(
            &model.resolved_termspec_noise,
            training_headers,
            col_map,
            "resolved_termspec_noise",
        )?;
        let raw_sigma_design = build_term_collection_design(threshold_input, &log_sigmaspec)
            .map_err(|e| format!("failed to build survival log-sigma design: {e}"))?;
        if saved_structure.threshold_time_basis.is_some()
            && threshold_design
                .affine_offset
                .iter()
                .any(|value| *value != 0.0)
        {
            return Err(
                "saved time-varying survival threshold cannot carry a non-zero smooth anchor"
                    .to_string(),
            );
        }
        if saved_structure.log_sigma_time_basis.is_some()
            && raw_sigma_design
                .affine_offset
                .iter()
                .any(|value| *value != 0.0)
        {
            return Err(
                "saved time-varying survival log-sigma cannot carry a non-zero smooth anchor"
                    .to_string(),
            );
        }
        let effective_noise_offset = raw_sigma_design
            .compose_offset(noise_offset.view(), "survival CLI log-sigma block")
            .map_err(|error| error.to_string())?;
        let mut threshold_replay = replay_survival_covariate_channels(
            &threshold_design.design,
            &effective_primary_offset,
            &age_entry,
            &age_exit,
            saved_structure.threshold_time_basis.as_ref(),
            "survival CLI location-scale threshold",
        )?;
        let sigma_replay = replay_survival_covariate_channels(
            &raw_sigma_design.design,
            &effective_noise_offset,
            &age_entry,
            &age_exit,
            saved_structure.log_sigma_time_basis.as_ref(),
            "survival CLI location-scale log-sigma",
        )?;
        let x_time_exit = match saved_structure.time_parameterization {
            SurvivalLocationScaleTimeParameterization::MonotoneWarp => {
                let x_time_exit_dense = time_build
                    .x_exit_time
                    .try_to_dense_arc("survival location-scale prediction time-exit design")?;
                if let Some(runtime) = saved_timewiggle_runtime.as_ref() {
                    let mut full =
                        Array2::<f64>::zeros((n, x_time_exit_dense.ncols() + runtime.beta.len()));
                    full.slice_mut(s![.., 0..x_time_exit_dense.ncols()])
                        .assign(&x_time_exit_dense);
                    full
                } else {
                    x_time_exit_dense.as_ref().clone()
                }
            }
            SurvivalLocationScaleTimeParameterization::ReducedParametricAft => {
                if saved_timewiggle_runtime.is_some() {
                    return Err(
                        "saved reduced parametric-AFT location-scale model cannot carry a time wiggle"
                            .to_string(),
                    );
                }
                for (offset, &time) in threshold_replay.offset.iter_mut().zip(age_exit.iter()) {
                    *offset -= time.max(gam::families::survival::SURVIVAL_TIME_FLOOR).ln();
                }
                eta_offset_exit.fill(0.0);
                time_build
                    .x_exit_time
                    .try_to_dense_arc("survival reduced-AFT prediction zero-lift time design")?
                    .as_ref()
                    .clone()
            }
        };
        let link_wiggle_knots = model
            .linkwiggle_knots
            .as_ref()
            .map(|k| Array1::from_vec(k.clone()));
        let link_wiggle_degree = model.linkwiggle_degree;
        let pred_input = SurvivalLocationScalePredictInput {
            x_time_exit,
            eta_time_offset_exit: eta_offset_exit.clone(),
            time_wiggle_knots: saved_timewiggle_runtime
                .as_ref()
                .map(|w| Array1::from_vec(w.knots.clone())),
            time_wiggle_degree: saved_timewiggle_runtime.as_ref().map(|w| w.degree),
            time_wiggle_ncols: saved_timewiggle_runtime
                .as_ref()
                .map_or(0, |w| w.beta.len()),
            x_threshold: threshold_replay.design_exit,
            eta_threshold_offset: threshold_replay.offset,
            x_log_sigma: sigma_replay.design_exit,
            eta_log_sigma_offset: sigma_replay.offset,
            x_link_wiggle: None,
            link_wiggle_knots: link_wiggle_knots.clone(),
            link_wiggle_degree,
            inverse_link: survival_inverse_link.clone(),
        };
        let pred = predict_survival_location_scale(&pred_input, &saved_fit)
            .map_err(|e| format!("survival location-scale predict failed: {e}"))?;
        // The published survival probability is the posterior mean under the
        // coefficient posterior; the response standard deviation is formed only
        // when the caller asked for the band.
        let cov_mat = covariance_from_model(model, covariance_mode)?;
        let posterior_or_uncertainty = Some(
            gam::families::survival::location_scale::predict_survival_location_scalewith_uncertainty(
                &pred_input,
                &saved_fit,
                &cov_mat,
                true,
                args.uncertainty,
            )
            .map_err(|e| format!("survival location-scale uncertainty predict failed: {e}"))?,
        );
        let mean = posterior_or_uncertainty
            .as_ref()
            .map(|out| out.survival_prob.clone())
            .unwrap_or_else(|| pred.survival_prob.clone());
        let eta_out = posterior_or_uncertainty
            .as_ref()
            .map(|out| out.eta.clone())
            .unwrap_or_else(|| pred.eta.clone());
        if args.uncertainty {
            validate_level(args.level)?;
            let out = posterior_or_uncertainty.as_ref().ok_or_else(|| {
                "internal error: survival location-scale uncertainty output missing".to_string()
            })?;
            // This branch requests response SDs above. Substituting zeros on
            // None would silently collapse mean_lower/mean_upper to the point
            // estimate; fail loudly instead.
            let response_sd = out.response_standard_error.clone().ok_or_else(|| {
                "internal error: survival location-scale response_standard_error missing under --uncertainty"
                    .to_string()
            })?;
            // The band is the central interval of the posterior law of `S`
            // whose mean and standard deviation are published beside it
            // (gam#3560), not `mean ± z·sd` clamped to `[0, 1]`.
            let (mean_lo, mean_hi) =
                gam::families::survival::location_scale::predict_survival_location_scale_band(
                    &pred_input,
                    &saved_fit,
                    &cov_mat,
                    args.level,
                )
                .map_err(|e| format!("survival location-scale band predict failed: {e}"))?;
            write_survival_prediction_csv(
                &args.out,
                eta_out.view(),
                pred.survival_prob.view(),
                mean.view(),
                Some(out.eta_standard_error.view()),
                Some(ResponseBand {
                    std_error: response_sd.view(),
                    lower: mean_lo.view(),
                    upper: mean_hi.view(),
                }),
            )?;
        } else {
            write_survival_prediction_csv(
                &args.out,
                eta_out.view(),
                pred.survival_prob.view(),
                mean.view(),
                None,
                None,
            )?;
        }
        cli_out!(
            "wrote predictions: {} (rows={}){}",
            args.out.display(),
            mean.len(),
            // Resolved by `covariance_from_model` (hard error when the
            // requested definition is absent), consumed for both the
            // posterior-mean point and the SE/bounds surfaces.
            covariance_provenance_note(
                Some(covariance_mode),
                args.uncertainty.then_some(covariance_mode),
            )
        );
        return Ok(());
    }

    let saved_timewiggle = saved_baseline_timewiggle_components(
        &eta_offset_entry,
        &eta_offset_exit,
        &derivative_offset_exit,
        model,
    )?;
    let p_time = time_build.x_exit_time.ncols();
    let p_timewiggle = saved_timewiggle
        .as_ref()
        .map(|(_, exit, _)| exit.ncols())
        .unwrap_or(0);
    let p = p_time + p_timewiggle + p_cov;
    let x_exit_time_dense = time_build
        .x_exit_time
        .try_to_dense_arc("survival prediction time-exit design")?;
    let mut x_exit = Array2::<f64>::zeros((n, p));
    if p_time > 0 {
        x_exit
            .slice_mut(s![.., ..p_time])
            .assign(&x_exit_time_dense);
    }
    // Standard Royston-Parmar survival prediction must replay the saved
    // baseline-timewiggle on the log cumulative hazard scale before the
    // covariate offset is added. The location-scale branch handles its own
    // dynamic timewiggle geometry above; this branch uses the saved fixed
    // basis reconstruction for `predict_gam`.
    if let Some((_, exit_w, _)) = saved_timewiggle.as_ref()
        && p_timewiggle > 0
    {
        x_exit
            .slice_mut(s![.., p_time..(p_time + p_timewiggle)])
            .assign(exit_w);
    }
    if p_cov > 0 {
        let cov_start = p_time + p_timewiggle;
        let chunk_rows = gam_runtime::resource::rows_for_target_bytes(
            gam::ResourcePolicy::default_library().row_chunk_target_bytes,
            p_cov,
        )
        .min(n.max(1));
        for start in (0..n).step_by(chunk_rows) {
            let end = (start + chunk_rows).min(n);
            let chunk = cov_design
                .design
                .try_row_chunk(start..end)
                .map_err(|err| format!("survival prediction covariate design chunk: {err}"))?;
            x_exit
                .slice_mut(s![start..end, cov_start..(cov_start + p_cov)])
                .assign(&chunk);
        }
    }
    if args.noise_offset_column.is_some() {
        return Err(
            "--noise-offset-column is supported only for survival location-scale or marginal-slope"
                .to_string(),
        );
    }
    eta_offset_entry += &effective_primary_offset;
    eta_offset_exit += &effective_primary_offset;
    let fit_saved = fit_result_from_saved_model_for_prediction(model)?;
    let beta = fit_saved.beta.clone();
    if beta.len() != p {
        return Err(format!(
            "survival model/design mismatch: beta has {} coefficients but design has {} columns",
            beta.len(),
            p
        ));
    }
    let backend = prediction_backend_from_model(model, covariance_mode)?;
    let (eta, mean) = {
        let pred = predict_gam_posterior_meanwith_backend(
            x_exit.view(),
            beta.view(),
            eta_offset_exit.view(),
            LikelihoodSpec::royston_parmar(),
            &backend,
        )
        .map_err(|e| format!("survival posterior-mean prediction failed: {e}"))?;
        (pred.eta, pred.mean)
    };
    let survival_plugin = predict_gam(
        x_exit.view(),
        beta.view(),
        eta_offset_exit.view(),
        LikelihoodSpec::royston_parmar(),
    )
    .map_err(|e| format!("survival prediction failed: {e}"))?
    .mean;
    let mut eta_se = None;
    let mut mean_sd = None;
    let mut mean_lo = None;
    let mut mean_hi = None;
    if args.uncertainty {
        validate_level(args.level)?;
        let uncertainty = predict_gamwith_uncertainty(
            x_exit.view(),
            beta.view(),
            eta_offset_exit.view(),
            LikelihoodSpec::royston_parmar(),
            &fit_saved,
            &PredictUncertaintyOptions {
                confidence_level: args.level,
                covariance_mode,
                includeobservation_interval: false,
                ..PredictUncertaintyOptions::default()
            },
        )
        .map_err(|e| format!("survival uncertainty prediction failed: {e}"))?;
        // S = exp(-exp(eta)) is monotone in the one Gaussian linear predictor,
        // so the image of the eta credible interval is the exact central
        // band for S: publish the library's interval as-is (#3560). A
        // mean +/- z*sd band clamped to [0, 1] is one-tailed near either rail.
        //
        // `std_error` is the posterior SD of the survival probability the band
        // describes, never the link-scale sigma_eta beside it (#4533); the eta
        // SD is published under its own `eta_std_error` column.
        eta_se = Some(uncertainty.eta_standard_error);
        mean_sd = Some(uncertainty.mean_standard_error);
        mean_lo = Some(uncertainty.mean_lower);
        mean_hi = Some(uncertainty.mean_upper);
    }
    write_survival_prediction_csv(
        &args.out,
        eta.view(),
        survival_plugin.view(),
        mean.view(),
        eta_se.as_ref().map(|a| a.view()),
        ResponseBand::from_parts(
            mean_sd.as_ref().map(|a| a.view()),
            mean_lo.as_ref().map(|a| a.view()),
            mean_hi.as_ref().map(|a| a.view()),
        )?,
    )?;
    cli_out!(
        "wrote predictions: {} (rows={}){}",
        args.out.display(),
        mean.len(),
        covariance_provenance_note(Some(covariance_mode), Some(covariance_mode))
    );
    Ok(())
}
