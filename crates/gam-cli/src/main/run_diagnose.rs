use super::*;

fn format_alo_coordinates(values: &Array1<f64>) -> String {
    values
        .iter()
        .map(|value| format!("{value:.6}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn print_multicoordinate_alo(alo: &gam_inference::predict::SavedModelAloDiagnostics) {
    let diagnostics = &alo.diagnostics;
    let mut rows = (0..diagnostics.leverage.len()).collect::<Vec<_>>();
    rows.sort_by(|&left, &right| {
        diagnostics.leverage[right]
            .partial_cmp(&diagnostics.leverage[left])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut table = Table::new();
    table
        .load_preset(UTF8_FULL)
        .set_content_arrangement(ContentArrangement::Dynamic)
        .set_header(vec!["row", "leverage", "alo_coordinates", "alo_se", "cook"]);
    for row in rows.into_iter().take(12) {
        let standard_errors = diagnostics.predictive_variance[row].mapv(f64::sqrt);
        table.add_row(Row::from(vec![
            Cell::new(row),
            Cell::new(format!("{:.4}", diagnostics.leverage[row])),
            Cell::new(format_alo_coordinates(&diagnostics.eta_tilde[row])),
            Cell::new(format_alo_coordinates(&standard_errors)),
            Cell::new(format!("{:.6}", diagnostics.cook_distance[row])),
        ]));
    }
    cli_out!(
        "ALO coordinates ({}): {}",
        alo.model_class.name(),
        alo.coordinate_names.join(", ")
    );
    cli_out!("ALO diagnostics (top leverage rows):");
    cli_out!("{table}");
}

pub(crate) fn run_diagnose(args: DiagnoseArgs) -> CliResult<()> {
    let model = load_formula_model(&args.model, "diagnose")?;
    let ds = load_datasetwith_model_schema_for_diagnostics(&args.data, &model)?;
    let observed = gam_inference::predict::SavedAloObservations::read(&model, &ds)?;
    let input = gam_inference::predict::saved_alo_input(&model, &ds)
        .map_err(|error| CliError::from(error).context("diagnose cannot replay this model"))?;
    let alo = gam_inference::predict::compute_saved_model_alo(&model, &input, &observed)
        .map_err(|error| CliError::from(error).context("saved-model ALO failed"))?;
    print_multicoordinate_alo(&alo);

    // Corrected AIC and PSIS-LOO beside the diagnostics (#946). Both need no refit: they come from
    // the fit's covariance of the smoothing parameters and from the leave-one-out predictions above.
    if model.predict_model_class() == PredictModelClass::Standard
        && let Some(unified) = model.unified()
    {
        let affine_input = input.require_affine(PredictModelClass::Standard)?;
        let fit_saved = fit_result_from_saved_model_for_prediction(&model)?;
        let beta = fit_saved.blocks.first().ok_or_else(|| {
            "saved standard model comparison requires its affine coefficient block".to_string()
        })?;
        let eta_hat = affine_input.design.dot(&beta.beta) + &affine_input.offset;
        let eta_loo = Array1::from_iter(
            alo.diagnostics
                .eta_tilde
                .iter()
                .map(|coordinates| coordinates[0]),
        );
        let comparison = gam::model_comparison::model_comparison_from_unified(
            unified,
            observed.response.view(),
            eta_hat.view(),
            observed.prior_weights.view(),
            Some(eta_loo.view()),
        )
        .map_err(|err| CliError::from(err).context("cannot resolve model-comparison dispersion"))?;
        let number =
            |value: Option<f64>| value.map_or("n/a".to_string(), |value| format!("{value:.4}"));
        let edf = &comparison.edf;
        let mut rows = vec![
            ("edf (conditional)", number(Some(edf.conditional))),
            ("edf (corrected, WPS)", number(edf.corrected)),
            ("rho-uncertainty df", number(edf.rho_uncertainty_df())),
            ("AIC (conditional)", number(Some(comparison.aic_conditional))),
            ("AIC (corrected)", number(comparison.aic_corrected)),
        ];
        if let Some(loo) = &comparison.loo {
            let k_hat = match &loo.k_hat_max {
                Some(gam::psis::WeightTailShape::Pareto(value)) => format!("{value:.3}"),
                Some(gam::psis::WeightTailShape::Flat) => "flat tail".to_string(),
                None => "n/a".to_string(),
            };
            rows.push(("PSIS-LOO elpd", format!("{:.4} (se {})", loo.elpd, number(loo.se))));
            rows.push(("PSIS k_hat (max)", format!("{k_hat} ({} unreliable)", loo.n_k_bad)));
        }
        let mut summary = Table::new();
        summary
            .load_preset(UTF8_FULL)
            .set_content_arrangement(ContentArrangement::Dynamic)
            .set_header(vec!["criterion", "value"]);
        for (criterion, value) in rows {
            summary.add_row(vec![criterion, value.as_str()]);
        }
        cli_out!("Model comparison (corrected AIC + PSIS-LOO):");
        cli_out!("{summary}");
    }

    Ok(())
}
