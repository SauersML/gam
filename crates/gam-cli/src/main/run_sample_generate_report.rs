use super::*;
use gam::families::inference::saved_summary::saved_model_summary;
use gam::families::inference::summary_text::render_summary_text;
use gam_predict::model_report::saved_model_report;

pub(crate) fn run_sample(args: SampleArgs) -> CliResult<()> {
    validate_positive_optional_usize("--samples", args.samples)?;
    reject_multinomial_model(&args.model, "sample")?;
    let model = SavedModel::load_from_path(&args.model)?;
    let ds = load_datasetwith_model_schema_for_diagnostics(&args.data, &model)?;
    require_dataset_rows("sample", &args.data, ds.values.nrows())?;
    let col_map = ds.column_map();
    let training_headers = model.training_headers.as_ref();
    let n_base_params = model
        .fit_result
        .as_ref()
        .map(|fr| fr.beta.len())
        .unwrap_or(0);
    let adaptive = NutsConfig::for_dimension(n_base_params);
    let cfg = NutsConfig {
        n_samples: args.samples.unwrap_or(adaptive.n_samples),
        seed: args.seed.unwrap_or(adaptive.seed),
        ..adaptive
    };

    // Unified dispatch over saved model class; the inference::sample module
    // routes Survival/Standard to their NUTS paths and every other class to
    // the Laplace-Gaussian fallback.
    let nuts = gam::sample::sample_saved_model(
        &model,
        ds.values.view(),
        &col_map,
        training_headers,
        &cfg,
    )?;

    let out = args
        .out
        .unwrap_or_else(|| default_output_path_from_model(&args.model, ".posterior.csv"));

    let n_coeffs = nuts.samples.ncols();
    let coeff_name = |j: usize| -> String { format!("beta_{j}") };

    // Write raw posterior samples CSV with appropriate column headers.
    {
        let headers: Vec<String> = (0..n_coeffs).map(&coeff_name).collect();
        let mut wtr = csv::WriterBuilder::new()
            .has_headers(true)
            .from_path(&out)
            .map_err(|e| format!("failed to create output csv '{}': {e}", out.display()))?;
        wtr.write_record(&headers)
            .map_err(|e| format!("failed to write csv header: {e}"))?;
        for i in 0..nuts.samples.nrows() {
            let row: Vec<String> = (0..n_coeffs)
                .map(|j| csv_float(nuts.samples[[i, j]]))
                .collect();
            wtr.write_record(&row)
                .map_err(|e| format!("failed to write csv row {i}: {e}"))?;
        }
        wtr.flush()
            .map_err(|e| format!("failed to flush posterior samples csv: {e}"))?;
    }
    cli_out!(
        "wrote posterior samples: {} (rows={}, cols={})",
        out.display(),
        nuts.samples.nrows(),
        nuts.samples.ncols()
    );

    // Print posterior coefficient summary with 95% credible intervals.
    cli_out!();
    cli_out!(
        "  {:<10} {:>12} {:>12} {:>12} {:>12}",
        "coeff",
        "post_mean",
        "post_std",
        "ci_2.5%",
        "ci_97.5%"
    );
    cli_out!("  {}", "-".repeat(62));
    for j in 0..n_coeffs {
        // Use posterior_mean_of to compute per-coefficient posterior mean from
        // the MCMC draws (functional API over the sample matrix).
        let pm = nuts.posterior_mean_of(|row| row[j]);
        let (lo, hi) = nuts.posterior_interval_of(|row| row[j], 2.5, 97.5);
        cli_out!(
            "  {:<10} {:>12.6} {:>12.6} {:>12.6} {:>12.6}",
            coeff_name(j),
            pm,
            nuts.posterior_std[j],
            lo,
            hi,
        );
    }
    cli_out!();
    cli_out!(
        "  convergence: rhat={:.4}  ess={:.1}  converged={}  warmup={} transitions per chain",
        nuts.rhat,
        nuts.ess,
        nuts.converged,
        nuts.warmup_transitions
    );
    match nuts.sampler.acceptance_rate() {
        Some(rate) => cli_out!(
            "  sampler: {}  acceptance rate={:.4}",
            nuts.sampler.label(),
            rate
        ),
        None => cli_out!("  sampler: {}", nuts.sampler.label()),
    }

    // Write per-coefficient posterior summary (mean, std, 95% CI) to CSV.
    let summary_path = out.with_extension("summary.csv");
    {
        let mut wtr = csv::WriterBuilder::new()
            .has_headers(true)
            .from_path(&summary_path)
            .map_err(|e| {
                format!(
                    "failed to create summary csv '{}': {e}",
                    summary_path.display()
                )
            })?;
        wtr.write_record([
            "coeff",
            "posterior_mean",
            "posterior_std",
            "ci_2.5",
            "ci_97.5",
        ])
        .map_err(|e| format!("failed to write summary csv header: {e}"))?;
        for j in 0..n_coeffs {
            let pm = nuts.posterior_mean_of(|row| row[j]);
            let (lo, hi) = nuts.posterior_interval_of(|row| row[j], 2.5, 97.5);
            wtr.write_record(&[
                coeff_name(j),
                csv_float(pm),
                csv_float(nuts.posterior_std[j]),
                csv_float(lo),
                csv_float(hi),
            ])
            .map_err(|e| format!("failed to write summary row: {e}"))?;
        }
        wtr.flush()
            .map_err(|e| format!("failed to flush summary csv: {e}"))?;
    }
    cli_out!("wrote posterior summary: {}", summary_path.display());

    Ok(())
}

pub(crate) fn run_generate(args: GenerateArgs) -> CliResult<()> {
    reject_multinomial_model(&args.model, "generate")?;
    let model = SavedModel::load_from_path(&args.model)?;

    // A weighted fit draws each row at its own weight, so the weight column is an input here.
    let weight_column = model.payload().weight_column.clone();
    let ds = load_datasetwith_model_schema_extra(&args.data, &model, weight_column.as_slice())?;
    require_dataset_rows("generate", &args.data, ds.values.nrows())?;
    let col_map = ds.column_map();
    let prior_weights = weight_column
        .as_deref()
        .map(|column| resolve_weight_column(&ds, &col_map, Some(column)))
        .transpose()?;
    let (generate_offset, generate_noise_offset) = resolve_prediction_offsets(
        &model,
        &ds,
        &col_map,
        model.offset_column.as_deref(),
        model.noise_offset_column.as_deref(),
    )?;
    let spec = gam_predict::generative_spec_for_saved_model(
        &model,
        gam_predict::SavedGenerativeInput {
            data: ds.values.view(),
            col_map: &col_map,
            training_headers: model.training_headers.as_ref(),
            offset: &generate_offset,
            offset_noise: &generate_noise_offset,
            noise_offset_supplied: model.noise_offset_column.is_some(),
            prior_weights: prior_weights.as_ref(),
        },
    )
    .map_err(|error| error.to_string())?;

    let seed = args.seed.unwrap_or(42);
    let out = args
        .out
        .unwrap_or_else(|| default_output_path_from_model(&args.model, ".generated.csv"));
    let mut writer = csv::WriterBuilder::new()
        .has_headers(true)
        .from_path(&out)
        .map_err(|error| {
            format!(
                "failed to create generated-data csv '{}': {error}",
                out.display()
            )
        })?;
    writer
        .write_record(["draw", "row", "value"])
        .map_err(|error| format!("failed to write generated-data header: {error}"))?;
    let chunk_draws = gam_runtime::resource::rows_for_target_bytes(
        gam::ResourcePolicy::default_library().row_chunk_target_bytes,
        spec.nobs(),
    )
    .min(args.n_draws)
    .max(1);
    gam::generative::sampleobservation_seeded_replicate_chunks(
        &spec,
        0,
        args.n_draws,
        chunk_draws,
        seed,
        |draw_start, chunk| {
            for local_draw in 0..chunk.nrows() {
                let draw = draw_start + local_draw;
                for row in 0..chunk.ncols() {
                    writer
                        .write_record([
                            draw.to_string(),
                            row.to_string(),
                            csv_float(chunk[[local_draw, row]]),
                        ])
                        .map_err(|error| {
                            gam::estimate::EstimationError::InvalidInput(format!(
                                "failed to write generated-data row draw={draw}, row={row}: {error}"
                            ))
                        })?;
                }
            }
            Ok(())
        },
    )
    .map_err(|error| format!("failed to sample synthetic observations: {error}"))?;
    writer.flush().map_err(|error| {
        format!(
            "failed to flush generated-data csv '{}': {error}",
            out.display()
        )
    })?;
    cli_out!(
        "wrote synthetic draws: {} (long rows={}, input_rows={}, draws={})",
        out.display(),
        spec.nobs().saturating_mul(args.n_draws),
        spec.nobs(),
        args.n_draws
    );
    Ok(())
}

pub(crate) fn run_summary(args: SummaryArgs) -> CliResult<()> {
    reject_multinomial_model(&args.model, "summary")?;
    let model = SavedModel::load_from_path(&args.model)?;
    let summary = saved_model_summary(&model).map_err(|err| err.to_string())?;
    // `--json` prints the payload itself, the document gamfit's
    // `Model.summary()` reads; otherwise one renderer owns the text, and
    // gamfit prints the same string from the same payload.
    let text = if args.json {
        serde_json::to_string_pretty(&summary)
            .map(|json| json + "\n")
            .map_err(|err| format!("failed to serialize summary: {err}"))?
    } else {
        render_summary_text(&summary)
    };
    use std::io::Write as _;
    std::io::stdout()
        .write_all(text.as_bytes())
        .map_err(|error| CliError::from(format!("failed to write the summary: {error}")))
}

pub(crate) fn run_report(args: ReportArgs) -> CliResult<()> {
    reject_multinomial_model(&args.model, "report")?;
    let model = SavedModel::load_from_path(&args.model)?;
    let table = match args.data.as_ref() {
        Some(path) => {
            let table = load_datasetwith_model_schema_for_diagnostics(path, &model)?;
            require_dataset_rows("report", path, table.values.nrows())?;
            Some(table)
        }
        None => None,
    };
    let label = args.model.display().to_string();
    let input = saved_model_report(&model, label, table.as_ref())?;
    let out = report::write_report(&input, args.out.as_deref(), &args.model)?;
    cli_out!("wrote report: {}", out.display());
    // The terminal shows each smooth term's partial effect as a sparkline.
    if !input.smooth_plots.is_empty() {
        cli_out!("smooth terms:");
        for smooth in &input.smooth_plots {
            cli_out!(
                "{}",
                report::sparkline::render_smooth_line(&smooth.name, &smooth.x, &smooth.y)
            );
        }
    }
    Ok(())
}
