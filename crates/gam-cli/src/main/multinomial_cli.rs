use super::*;

use gam::families::multinomial::{
    MULTINOMIAL_MODEL_CLASS, MultinomialFitRequest, MultinomialModelEnvelope,
    MultinomialPredictionIntervals, MultinomialSavedModel, fit_penalized_multinomial_formula,
    predict_multinomial_formula, predict_multinomial_formula_with_intervals,
    predict_multinomial_formula_with_intervals_in_mode,
};

/// Peek a model file's JSON discriminator to detect a persisted multinomial
/// envelope before committing to a full `SavedModel` deserialize. Returns
/// `false` for a standard `SavedModel` file (no matching discriminator) and for
/// an unreadable / non-JSON file — in the latter case the caller's own
/// `SavedModel::load_from_path` surfaces the real error.
pub(crate) fn is_multinomial_model_file(path: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(path) else {
        return false;
    };
    let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) else {
        return false;
    };
    value.get("model_class").and_then(|v| v.as_str()) == Some(MULTINOMIAL_MODEL_CLASS)
}

/// Reject a multinomial model at the entry of a post-fit command that has no
/// multinomial path (`diagnose` / `sample` / `generate` / `report`). The Python
/// surface exposes only `fit`/`predict`/`summary` for the multinomial family, so
/// this is a clean parity boundary rather than a deferral — it turns the
/// otherwise-cryptic `SavedModel` JSON parse failure into a directed message.
pub(crate) fn reject_multinomial_model(path: &Path, command: &str) -> Result<(), String> {
    if is_multinomial_model_file(path) {
        return Err(format!(
            "`gam {command}` does not support multinomial models; multinomial supports `fit` and \
             `predict` (per-class softmax probabilities)"
        ));
    }
    Ok(())
}

fn load_multinomial_model(path: &Path) -> Result<MultinomialSavedModel, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("failed to read multinomial model '{}': {e}", path.display()))?;
    let envelope = MultinomialModelEnvelope::from_json_bytes(&bytes).map_err(|e| {
        format!(
            "failed to parse multinomial model '{}': {e}",
            path.display()
        )
    })?;
    Ok(envelope.saved)
}

fn write_multinomial_model(path: &Path, saved: MultinomialSavedModel) -> Result<(), String> {
    let bytes = MultinomialModelEnvelope::new(saved)
        .map_err(|e| e.to_string())?
        .to_json_bytes()
        .map_err(|e| e.to_string())?;
    std::fs::write(path, bytes).map_err(|e| {
        format!(
            "failed to write multinomial model '{}': {e}",
            path.display()
        )
    })?;
    cli_out!("saved model: {}", path.display());
    Ok(())
}

fn print_multinomial_fit_summary(saved: &MultinomialSavedModel) {
    let reference = saved.class_levels.last().map(String::as_str).unwrap_or("?");
    cli_out!(
        "multinomial fit | classes={} | reference={} | p_per_class={} | iterations={} | \
         deviance={:.6e}",
        saved.class_levels.len(),
        reference,
        saved.p_per_class,
        saved.iterations,
        saved.deviance,
    );
    // #2612: the two branches of the conditional Firth/Jeffreys engagement
    // publish different estimands, and `--firth` is rejected on this family with
    // the message "the separation stabilizer is armed automatically". A user told
    // the decision is automatic is owed the decision.
    match saved.separation_evidence.as_deref() {
        Some(evidence) => cli_out!(
            "multinomial separation | Jeffreys/Firth proper prior ARMED (coefficients carry the \
             Firth bias correction) | evidence: {evidence}"
        ),
        None => cli_out!(
            "multinomial separation | none detected; Jeffreys/Firth prior disarmed (unbiased \
             penalized-REML mode)"
        ),
    }
    if let Some(edf) = saved.edf_per_class.as_ref() {
        let per_class = saved
            .class_levels
            .iter()
            .zip(edf.iter())
            .map(|(level, e)| format!("{level}={e:.3}"))
            .collect::<Vec<_>>()
            .join(", ");
        cli_out!("multinomial edf (per active class) | {}", per_class);
    }
}

/// Fit a penalized multinomial-logit GAM from a Wilkinson formula through the
/// same `fit_penalized_multinomial_formula` driver the Python surface uses, then
/// persist the resulting model. Dispatched from `run_fit` before the standard
/// service because the multinomial artifact is a softmax multi-output model, not
/// a scalar `SavedModel`.
pub(crate) fn run_fit_multinomial(
    args: &FitArgs,
    parsed: &ParsedFormula,
    formula_text: &str,
    fit_config: &FitConfig,
) -> Result<(), String> {
    let Some(out) = args.out.as_ref() else {
        return Err(
            "fit requires --out; refusing to run a training job that writes no model".to_string(),
        );
    };

    let mut requested_columns = formula_columns(parsed)
        .map_err(|error| error.to_string())?
        .into_iter()
        .collect::<Vec<_>>();
    // The weight column is consumed by the fit, not the formula; it must ride
    // along in the projected dataset for the driver to resolve it by name.
    requested_columns.extend(fit_config.weight_column.iter().cloned());
    // Force the categorical response to a factor encoding. An untyped CSV cannot
    // carry the typed-frame categorical sentinel the Python path uses, so this
    // is exactly the `response_is_categorical` role the dataset loader already
    // plumbs (`load_fit_dataset_with_roles`).
    let ds = load_fit_dataset_with_roles(&args.data, &requested_columns, parsed, true)?;
    require_dataset_rows("fit", &args.data, ds.values.nrows())?;

    let phase_start = std::time::Instant::now();
    log::debug!("[PHASE] multinomial fit start n={}", ds.values.nrows());
    let saved = fit_penalized_multinomial_formula(&MultinomialFitRequest::new(
        &ds,
        formula_text,
        fit_config,
    ))
    .map_err(|e| format!("multinomial fit failed: {e}"))?;
    log::debug!(
        "[PHASE] multinomial fit end elapsed={:.3}s",
        phase_start.elapsed().as_secs_f64()
    );

    print_multinomial_fit_summary(&saved);
    write_multinomial_model(out, saved)
}

/// `gam predict` on a multinomial model: one `prob_<class>` column per class, the posterior mean of
/// its probability, then with `--uncertainty` the standard errors `prob_se_<class>` and the central
/// interval `prob_lower_<class>`, `prob_upper_<class>` at `--level`. A row that can publish no
/// interval leaves those cells empty and names why in `prob_decline` (#1082).
pub(crate) fn run_predict_multinomial(args: &PredictArgs) -> Result<(), String> {
    let saved = load_multinomial_model(&args.model)?;
    let parsed = parse_formula(&saved.formula)?;

    // Prediction is for label-free new data: request the formula's feature
    // columns but not the response (which the predictor never references), and
    // force the same grouping-factor roles the fit used so by-factor encodings
    // line up with the frozen training basis.
    let mut requested_columns = formula_columns(&parsed)
        .map_err(|error| error.to_string())?
        .into_iter()
        .collect::<Vec<_>>();
    requested_columns.retain(|c| c != &parsed.response);
    let ds = load_fit_dataset_with_roles(&args.new_data, &requested_columns, &parsed, false)?;
    require_dataset_rows("predict", &args.new_data, ds.values.nrows())?;

    let ids = IdColumn::read(&args.new_data, args.id_column.as_deref(), ds.values.nrows())?;

    let (probs, bands) = if args.uncertainty {
        let bands = match args.covariance_mode {
            Some(mode) => {
                predict_multinomial_formula_with_intervals_in_mode(&saved, &ds, args.level, mode)
            }
            None => predict_multinomial_formula_with_intervals(&saved, &ds, args.level),
        }
        .map_err(|e| format!("multinomial predict failed: {e}"))?;
        (bands.mean.clone(), Some(bands))
    } else {
        let probs = predict_multinomial_formula(&saved, &ds)
            .map_err(|e| format!("multinomial predict failed: {e}"))?;
        (probs, None)
    };

    write_multinomial_prediction_csv(
        &args.out,
        ids.as_ref(),
        &saved.class_levels,
        &probs,
        bands.as_ref(),
    )?;
    cli_out!(
        "wrote predictions: {} (rows={}, classes={}){}",
        args.out.display(),
        probs.nrows(),
        saved.class_levels.len(),
        covariance_provenance_note(None, bands.as_ref().map(|bands| bands.covariance_source))
    );
    Ok(())
}

fn write_multinomial_prediction_csv(
    path: &Path,
    ids: Option<&IdColumn>,
    class_levels: &[String],
    probs: &Array2<f64>,
    bands: Option<&MultinomialPredictionIntervals>,
) -> CliResult<()> {
    let named = |prefix: &str| -> Vec<String> {
        class_levels
            .iter()
            .map(|level| format!("{prefix}{level}"))
            .collect()
    };
    let mut header = named("prob_");
    if bands.is_some() {
        for prefix in ["prob_se_", "prob_lower_", "prob_upper_"] {
            header.extend(named(prefix));
        }
        header.push("prob_decline".to_string());
    }
    let header: Vec<&str> = header.iter().map(String::as_str).collect();
    write_csv_table(path, ids, &header, probs.nrows(), |row, record| {
        let columns = [
            Some(probs),
            bands.map(|bands| &bands.standard_error),
            bands.map(|bands| &bands.mean_lower),
            bands.map(|bands| &bands.mean_upper),
        ];
        let decline = bands.and_then(|bands| bands.declined[row].as_ref());
        for (block, values) in columns.into_iter().flatten().enumerate() {
            for &value in values.row(row) {
                if block > 0 && decline.is_some() {
                    record.push_field(b"");
                } else {
                    record.push_field(csv_float(value).as_bytes());
                }
            }
        }
        if bands.is_some() {
            let reason = decline.map(|decline| decline.to_string()).unwrap_or_default();
            record.push_field(reason.as_bytes());
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam::families::multinomial::MultinomialIntervalDecline;

    /// #1082: a row with no publishable interval blanks only its own cells and names why.
    #[test]
    fn a_declined_row_blanks_only_its_own_interval_1082() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("predictions.csv");
        let class_levels = vec!["a".to_string(), "b".to_string()];
        let none = f64::NAN;
        let bands = MultinomialPredictionIntervals {
            mean: ndarray::array![[0.3, 0.7], [0.5, 0.5]],
            standard_error: ndarray::array![[0.1, 0.1], [none, none]],
            mean_lower: ndarray::array![[0.15, 0.5], [none, none]],
            mean_upper: ndarray::array![[0.5, 0.85], [none, none]],
            level: 0.95,
            covariance_source: InferenceCovarianceMode::Conditional,
            mass_defect: ndarray::array![0.0, 0.2],
            declined: vec![
                None,
                Some(MultinomialIntervalDecline::MassDefectExceedsAlpha {
                    mass_defect: 0.2,
                    alpha: 0.05,
                }),
            ],
        };
        write_multinomial_prediction_csv(&path, None, &class_levels, &bands.mean, Some(&bands))
            .unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 3, "{text}");
        assert_eq!(
            lines[0],
            "prob_a,prob_b,prob_se_a,prob_se_b,prob_lower_a,prob_lower_b,prob_upper_a,prob_upper_b,\
             prob_decline"
        );
        assert_eq!(lines[1], "0.3,0.7,0.1,0.1,0.15,0.5,0.5,0.85,");
        assert!(lines[2].starts_with("0.5,0.5,,,,,,,"), "{}", lines[2]);
        assert!(lines[2].contains("missing predictive mass"), "{}", lines[2]);
    }
}
