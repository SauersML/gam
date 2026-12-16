use super::*;

fn format_alo_coordinates(values: &Array1<f64>) -> String {
    values
        .iter()
        .map(|value| format!("{value:.6}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn print_multicoordinate_alo(alo: &gam_predict::SavedModelAloDiagnostics) {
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
        let standard_errors = diagnostics.alo_variance[row].mapv(|variance| variance.sqrt());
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
    reject_multinomial_model(&args.model, "diagnose")?;
    let model = SavedModel::load_from_path(&args.model)?;
    let ds = load_datasetwith_model_schema_for_diagnostics(&args.data, &model)?;
    require_dataset_rows("diagnose", &args.data, ds.values.nrows())?;
    let observed = gam_predict::SavedAloObservations::read(&model, &ds)?;
    let input = gam_predict::saved_alo_input(&model, &ds)
        .map_err(|error| CliError::from(error).context("diagnose cannot replay this model"))?;
    let alo = gam_predict::compute_saved_model_alo(&model, &input, &observed)
        .map_err(|error| CliError::from(error).context("saved-model ALO failed"))?;
    print_multicoordinate_alo(&alo);

    // Model-comparison corroboration channels (#946): exact smoothing-corrected
    // conditional AIC and zero-refit PSIS-LOO, computed from the fit-retained
    // exact pieces (smoothing-parameter covariance Σ_ρ, ALO leave-one-out
    // predictions) and reported alongside the diagnostics. The ALO solves
    // already reused the fit's factored Hessian, so the LOO channel is free here.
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
        let mut summary = Table::new();
        summary
            .load_preset(UTF8_FULL)
            .set_content_arrangement(ContentArrangement::Dynamic)
            .set_header(vec!["criterion", "value"]);
        summary.add_row(Row::from(vec![
            Cell::new("edf (conditional)"),
            Cell::new(format!("{:.4}", comparison.edf.conditional)),
        ]));
        summary.add_row(Row::from(vec![
            Cell::new("edf (corrected, WPS)"),
            Cell::new(
                comparison
                    .edf
                    .corrected
                    .map(|value| format!("{value:.4}"))
                    .unwrap_or_else(|| "n/a".to_string()),
            ),
        ]));
        summary.add_row(Row::from(vec![
            Cell::new("rho-uncertainty df"),
            Cell::new(
                comparison
                    .edf
                    .rho_uncertainty_df()
                    .map(|value| format!("{value:.4}"))
                    .unwrap_or_else(|| "n/a".to_string()),
            ),
        ]));
        summary.add_row(Row::from(vec![
            Cell::new("AIC (conditional)"),
            Cell::new(format!("{:.4}", comparison.aic_conditional)),
        ]));
        summary.add_row(Row::from(vec![
            Cell::new("AIC (corrected)"),
            Cell::new(
                comparison
                    .aic_corrected
                    .map(|value| format!("{value:.4}"))
                    .unwrap_or_else(|| "n/a".to_string()),
            ),
        ]));
        if let Some(loo) = comparison.loo.as_ref() {
            let se = loo
                .se
                .map(|value| format!("{value:.4}"))
                .unwrap_or_else(|| "n/a".to_string());
            summary.add_row(Row::from(vec![
                Cell::new("PSIS-LOO elpd"),
                Cell::new(format!("{:.4} (se {se})", loo.elpd)),
            ]));
            let k_hat = loo
                .k_hat_max
                .map(|shape| match shape {
                    gam::psis::WeightTailShape::Pareto(value) => format!("{value:.3}"),
                    gam::psis::WeightTailShape::Flat => "flat tail".to_string(),
                })
                .unwrap_or_else(|| "n/a".to_string());
            summary.add_row(Row::from(vec![
                Cell::new("PSIS k_hat (max)"),
                Cell::new(format!("{k_hat} ({} unreliable)", loo.n_k_bad)),
            ]));
        }
        cli_out!("Model comparison (corrected AIC + PSIS-LOO):");
        cli_out!("{summary}");
    }

    Ok(())
}
