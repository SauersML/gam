use super::*;
use gam::families::inference::coefficient_layout::draw_names;
use gam::families::inference::saved_summary::saved_model_summary;
use gam::families::inference::summary_text::render_summary_text;
use gam_predict::model_report::saved_model_report;

pub(crate) fn run_sample(args: SampleArgs) -> CliResult<()> {
    validate_positive_optional_usize("--samples", args.samples)?;
    refuse_multi_output_model(&args.model, "sample")?;
    let model = SavedModel::load_from_path(&args.model)?;
    let ds = load_datasetwith_model_schema_for_diagnostics(&args.data, &model)?;
    require_dataset_rows("sample", &args.data, ds.values.nrows())?;
    let col_map = ds.column_map();
    let training_headers = model.training_headers.as_ref();
    let default = NutsConfig::default();
    let cfg = NutsConfig {
        n_samples: args.samples.unwrap_or(default.n_samples),
        seed: args.seed.unwrap_or(default.seed),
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

    let names = draw_names(&model, nuts.samples.ncols())?;
    let header: Vec<&str> = names.iter().map(String::as_str).collect();
    write_csv_table(&out, None, &header, nuts.samples.nrows(), |draw, record| {
        for &value in nuts.samples.row(draw) {
            record.push_field(csv_float(value).as_bytes());
        }
    })?;
    cli_out!(
        "wrote posterior samples: {} (rows={}, cols={})",
        out.display(),
        nuts.samples.nrows(),
        nuts.samples.ncols()
    );

    // Each coefficient's posterior mean, standard deviation and central 95% interval.
    let summary: Vec<[f64; 4]> = (0..names.len())
        .map(|j| {
            let (lower, upper) = nuts.posterior_interval_of(|row| row[j], 2.5, 97.5);
            [nuts.posterior_mean_of(|row| row[j]), nuts.posterior_std[j], lower, upper]
        })
        .collect();
    let width = names.iter().map(|name| name.chars().count()).fold(5, usize::max);
    cli_out!();
    cli_out!(
        "  {:<width$} {:>12} {:>12} {:>12} {:>12}",
        "coeff",
        "post_mean",
        "post_std",
        "ci_2.5%",
        "ci_97.5%"
    );
    cli_out!("  {}", "-".repeat(width + 52));
    for (name, [mean, std, lower, upper]) in names.iter().zip(&summary) {
        cli_out!("  {name:<width$} {mean:>12.6} {std:>12.6} {lower:>12.6} {upper:>12.6}");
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

    let summary_path = out.with_extension("summary.csv");
    let header = ["coeff", "posterior_mean", "posterior_std", "ci_2.5", "ci_97.5"];
    write_csv_table(&summary_path, None, &header, names.len(), |j, record| {
        record.push_field(names[j].as_bytes());
        for &value in &summary[j] {
            record.push_field(csv_float(value).as_bytes());
        }
    })?;
    cli_out!("wrote posterior summary: {}", summary_path.display());

    Ok(())
}

pub(crate) fn run_generate(args: GenerateArgs) -> CliResult<()> {
    refuse_multi_output_model(&args.model, "generate")?;
    let model = SavedModel::load_from_path(&args.model)?;

    // A weighted fit draws each row at its own weight, so the weight column is an input here.
    let weight_column = model.weight_column.clone();
    let ds = load_datasetwith_model_schema_extra(&args.data, &model, weight_column.as_slice())?;
    require_dataset_rows("generate", &args.data, ds.values.nrows())?;
    let spec = gam_predict::generative_spec_for_saved_model(&model, &ds)?;

    let seed = args.seed.unwrap_or(42);
    let out = args
        .out
        .unwrap_or_else(|| default_output_path_from_model(&args.model, ".generated.csv"));
    let rows = spec.nobs();
    let mut table = CsvTable::create(&out, &["draw", "row", "value"])?;
    let chunk_draws = gam_runtime::resource::rows_for_target_bytes(
        gam::ResourcePolicy::default_library().row_chunk_target_bytes,
        rows,
    );
    for start in (0..args.n_draws).step_by(chunk_draws) {
        let draws = chunk_draws.min(args.n_draws - start);
        let values =
            gam::generative::sampleobservation_seeded_replicates(&spec, start, draws, seed)
                .map_err(|error| format!("failed to sample synthetic observations: {error}"))?;
        table.append(draws * rows, |index, record| {
            let (draw, row) = (index / rows, index % rows);
            record.push_field((start + draw).to_string().as_bytes());
            record.push_field(row.to_string().as_bytes());
            record.push_field(csv_float(values[[draw, row]]).as_bytes());
        })?;
    }
    cli_out!(
        "wrote synthetic draws: {} (long rows={}, input_rows={}, draws={})",
        out.display(),
        rows.saturating_mul(args.n_draws),
        rows,
        args.n_draws
    );
    Ok(())
}

pub(crate) fn run_summary(args: SummaryArgs) -> CliResult<()> {
    if saved_model_kind(&args.model).as_deref() == Some(SAVED_RESPONSE_GEOMETRY_KIND) {
        return run_summary_response_geometry(&args);
    }
    refuse_multi_output_model(&args.model, "summary")?;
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
    refuse_multi_output_model(&args.model, "report")?;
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
