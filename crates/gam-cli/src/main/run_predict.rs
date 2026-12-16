use super::*;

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
/// delegates to [`resolve_prediction_offsets`] so the report's Gaussian R²,
/// residuals, binary calibration, QQ plot, and ALO can never silently drop
/// the offset. Use at every site in the report path that previously hardcoded
/// `Array1::<f64>::zeros(...)` as the offset.
pub(crate) fn report_offset_for(
    model: &SavedModel,
    data: &Dataset,
    col_map: &HashMap<String, usize>,
) -> Result<(Array1<f64>, Array1<f64>), String> {
    let (saved_offset_column, saved_noise_offset_column) = saved_offset_columns(model);
    resolve_prediction_offsets(
        model,
        data,
        col_map,
        saved_offset_column,
        saved_noise_offset_column,
    )
}

pub(crate) fn validate_level(level: f64) -> Result<(), String> {
    if !(level.is_finite() && level > 0.0 && level < 1.0) {
        return Err(format!("--level must be in (0,1), got {level}"));
    }
    Ok(())
}

/// `gam predict --conformal`: the full-conformal set on `--training-data`, or the split-conformal band
/// calibrated on `--calibration`, at coverage `--level`.
fn predict_conformal(
    args: &PredictArgs,
    model: &SavedModel,
    table: &Dataset,
    extras: &[String],
    options: &PredictOptions<'_>,
) -> Result<Prediction, String> {
    let labeled = |flag: &str, path: &Path| {
        let response =
            gam::terms::inference::formula_dsl::formula_response_column(&model.payload().formula)
                .ok_or_else(|| {
                    format!("{flag}: could not resolve the response column from the saved formula")
                })?;
        let columns = [extras, &[response]].concat();
        let rows = load_datasetwith_model_schema_extra(path, model, &columns)?;
        require_dataset_rows(&format!("predict {flag}"), path, rows.values.nrows())?;
        Ok::<_, String>(rows)
    };
    match (args.training_data.as_deref(), args.calibration.as_deref()) {
        (None, None) => Err(
            "predict --conformal needs its labeled rows: pass --training-data <the table the \
             model was fit on> for the exact full-conformal set, or --calibration <a held-out \
             labeled table> for the split-conformal band"
                .to_string(),
        ),
        (Some(_), Some(_)) => {
            Err("--training-data and --calibration are mutually exclusive".to_string())
        }
        (Some(path), None) => {
            full_conformal_prediction(model, table, &labeled("--training-data", path)?, options)
                .map_err(|error| error.to_string())
        }
        (None, Some(path)) => {
            split_conformal_prediction(model, table, &labeled("--calibration", path)?, options)
        }
    }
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
    let model = SavedModel::load_from_path(&args.model)?;
    let survival = model.predict_model_class() == PredictModelClass::Survival;
    if survival && args.observation_interval {
        return Err("--observation-interval is not available for survival models: a survival \
                    prediction is a probability, with no response band beside it"
            .to_string()
            .into());
    }
    let (offset_column, noise_offset_column) = effective_predict_offset_columns(&model, &args);
    // A fresh response of a prior-weighted fit has variance `σ̂²/w` (#2077), so the bands that cover
    // one read the row's own weight.
    let weight_column = model
        .weight_column
        .as_deref()
        .filter(|_| args.observation_interval || args.calibration.is_some());
    let extras: Vec<String> = [offset_column, noise_offset_column, weight_column]
        .into_iter()
        .flatten()
        .map(str::to_string)
        .collect();
    let ds = load_datasetwith_model_schema_extra(&args.new_data, &model, &extras)?;
    let rows = ds.values.nrows();
    require_dataset_rows("predict", &args.new_data, rows)?;
    let ids = IdColumn::read(&args.new_data, args.id_column.as_deref(), rows)?;
    if survival && !args.conformal {
        let col_map = ds.column_map();
        let (offset, noise_offset) = resolve_prediction_offsets(
            &model,
            &ds,
            &col_map,
            offset_column,
            noise_offset_column,
        )?;
        return run_predict_survival(
            &args,
            &model,
            ds.values.view(),
            &col_map,
            ids.as_ref(),
            &offset,
            &noise_offset,
        )
        .map_err(CliError::from);
    }
    let options = PredictOptions {
        level: (args.uncertainty || args.conformal).then_some(args.level),
        covariance_mode: args.covariance_mode,
        observation_interval: args.observation_interval,
        offset_column: args.offset_column.as_deref(),
        noise_offset_column: args.noise_offset_column.as_deref(),
    };
    let prediction = if args.conformal {
        predict_conformal(&args, &model, &ds, &extras, &options)?
    } else {
        predict_table(&model, &ds, &options)?
    };
    // A conformal set may be unbounded or empty.
    if prediction.interval_method.is_some() {
        write_columns_csv(&args.out, ids.as_ref(), &prediction.columns)?;
    } else {
        write_prediction_csv(&args.out, ids.as_ref(), &prediction.columns)?;
    }
    cli_out!(
        "wrote predictions: {} (rows={rows}){}",
        args.out.display(),
        covariance_provenance_note(
            prediction.point_covariance,
            prediction.uncertainty_covariance
        )
    );
    for note in prediction.interval_method.iter().chain(&prediction.point_note) {
        cli_out!("note: {note}");
    }
    Ok(())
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
            model.predict_model_class().name()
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
    let ids = IdColumn::read(
        &args.labelled_data,
        args.id_column.as_deref(),
        dataset.values.nrows(),
    )?;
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
    write_prediction_csv(&args.out, ids.as_ref(), &[("score", scores.to_vec())])?;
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
    let ids = IdColumn::read(
        &args.data,
        args.id_column.as_deref(),
        dataset.values.nrows(),
    )?;
    let residual = model
        .latent_conditional_residual(dataset.values.view(), &dataset.column_map())
        .map_err(|error| error.to_string())?
        .ok_or_else(|| {
            "gam latent-residual requires a marginal-slope model fitted with a conditional \
             latent law (latent_measure = \"conditional-location-scale\"); this model's fit \
             consumed none"
                .to_string()
        })?;
    write_prediction_csv(&args.out, ids.as_ref(), &[("residual", residual.to_vec())])?;
    cli_out!(
        "wrote latent conditional residuals: {} (rows={})",
        args.out.display(),
        residual.len()
    );
    Ok(())
}

/// The library's survival prediction at each row's own exit time, written as CSV: the posterior
/// mean, the plug-in beside it by name and, under `--uncertainty`, the posterior standard deviations
/// and the central interval of the posterior law of `S` (gam#3560).
pub(crate) fn run_predict_survival(
    args: &PredictArgs,
    model: &SavedModel,
    data: ndarray::ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
    ids: Option<&IdColumn>,
    primary_offset: &Array1<f64>,
    noise_offset: &Array1<f64>,
) -> Result<(), String> {
    let covariance_mode = resolved_covariance_mode(args, model);
    let request = SurvivalPredictRequest {
        model,
        data,
        col_map,
        training_headers: model.training_headers.as_ref(),
        primary_offset,
        noise_offset,
        time_grid: None,
        with_uncertainty: args.uncertainty,
        estimand: SurvivalPredictEstimand::PosteriorMean,
    };
    let mode = require_saved_survival_likelihood_mode(model)?;
    if matches!(
        mode,
        SurvivalLikelihoodMode::Latent | SurvivalLikelihoodMode::LatentBinary
    ) {
        return write_latent_window_predictions(args, request, covariance_mode, mode, ids);
    }
    let result = if args.uncertainty {
        predict_survival_with_band(request, covariance_mode, args.level)
    } else {
        predict_survival(request, covariance_mode)
    }
    .map_err(|e| format!("survival prediction failed: {e}"))?;
    // Without a time grid each surface has one column, the rows' own exit times.
    let own_exit = |surface: &Array2<f64>| surface.column(0).to_owned();
    let mean = own_exit(&result.survival);
    let survival_plugin = result.survival_plugin.as_ref().map(own_exit).ok_or_else(|| {
        "internal error: posterior-mean survival prediction carries no plug-in surface".to_string()
    })?;
    let [std_error, lower, upper] =
        [&result.survival_se, &result.survival_lower, &result.survival_upper]
            .map(|surface| surface.as_ref().map(own_exit));
    write_survival_prediction_csv(
        &args.out,
        ids,
        result.linear_predictor.view(),
        survival_plugin.view(),
        mean.view(),
        result.eta_se.as_ref().map(|values| values.view()),
        ResponseBand::from_parts(
            std_error.as_ref().map(|values| values.view()),
            lower.as_ref().map(|values| values.view()),
            upper.as_ref().map(|values| values.view()),
        )?,
    )?;
    // The point is the conditional posterior's under every mode; the band's law is the one the
    // library says it used.
    cli_out!(
        "wrote predictions: {} (rows={}){}",
        args.out.display(),
        mean.len(),
        covariance_provenance_note(
            Some(InferenceCovarianceMode::Conditional),
            result.covariance_source
        )
    );
    Ok(())
}

/// Latent survival and latent binary models predict the probability of each row's own window: its
/// survival, or its complement the event probability.
fn write_latent_window_predictions(
    args: &PredictArgs,
    request: SurvivalPredictRequest<'_>,
    covariance_mode: InferenceCovarianceMode,
    mode: SurvivalLikelihoodMode,
    ids: Option<&IdColumn>,
) -> Result<(), String> {
    let level = args.uncertainty.then_some(args.level);
    let result = predict_latent_window_posterior(request, covariance_mode, level)
        .map_err(|e| format!("survival prediction failed: {e}"))?;
    let eta = result.linear_predictor.view();
    let band = result.band.as_ref();
    if mode == SurvivalLikelihoodMode::Latent {
        // The window's law spans the covariate index and the baseline, so no single index has a
        // standard error to publish.
        write_survival_prediction_csv(
            &args.out,
            ids,
            eta,
            result.survival_plugin.view(),
            result.survival.view(),
            None,
            band.map(|band| ResponseBand {
                std_error: band.standard_error.view(),
                lower: band.lower.view(),
                upper: band.upper.view(),
            }),
        )?;
    } else {
        let event = |survival: &Array1<f64>| survival.mapv(|survival| 1.0 - survival);
        let ends = band.map(|band| (event(&band.upper), event(&band.lower)));
        write_survival_binary_prediction_csv(
            &args.out,
            ids,
            eta,
            event(&result.survival_plugin).view(),
            event(&result.survival).view(),
            band.zip(ends.as_ref()).map(|(band, (lower, upper))| ResponseBand {
                std_error: band.standard_error.view(),
                lower: lower.view(),
                upper: upper.view(),
            }),
        )?;
    }
    cli_out!(
        "wrote predictions: {} (rows={}){}",
        args.out.display(),
        result.survival.len(),
        covariance_provenance_note(
            Some(InferenceCovarianceMode::Conditional),
            level.map(|_| covariance_mode)
        )
    );
    Ok(())
}
