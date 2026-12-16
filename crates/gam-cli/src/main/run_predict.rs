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
