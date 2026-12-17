//! A response on a manifold: `gam fit --response-geometry`, and `gam predict` and `gam summary` of
//! its models. `gamfit.fit(..., response_geometry=...)` runs the same fit.

use super::*;

use gam::terms::inference::automatic_formula::{
    formula_has_automatic_term, formula_without_automatic_term,
};
use gam::terms::inference::formula_dsl::formula_with_response;
use gam_predict::response_geometry::{
    ResponseGeometryModel, ResponseGeometryRequest, fit_response_geometry,
};
use gam_problem::saved_model::write_saved_model;

pub(crate) fn run_fit_response_geometry(args: &FitArgs, geometry: &str) -> CliResult<()> {
    let out = args.out.as_deref().ok_or("fit requires --out")?;
    let document = fit_request_document(args)?;
    refuse_swapped_arguments_and_missing_folder(args, &document.formula)?;
    // The left side of the formula is only a label, so a column of the response takes its place.
    let first = args.response_columns.first().ok_or("--response-geometry needs --response-columns")?;
    let named = formula_with_response(&document.formula, first)?;
    let parsed = parse_formula(&formula_without_automatic_term(&named)?)?;
    let mut columns = Vec::new();
    // `.` ranges over the whole table, and an empty request loads every column.
    if !formula_has_automatic_term(&named)? {
        let mut read = formula_columns(&parsed)?;
        read.extend(args.response_columns.iter().cloned());
        read.extend(document.config.weights.iter().cloned());
        columns.extend(read);
    }
    let dataset = load_fit_dataset_with_roles(&args.data, &columns, &parsed, false)?;
    require_dataset_rows("fit", &args.data, dataset.values.nrows())?;
    let config = serde_json::to_string(&document.config)
        .map_err(|error| format!("failed to serialize the fit request: {error}"))?;
    let request = ResponseGeometryRequest {
        geometry: geometry.to_string(),
        response_columns: args.response_columns.clone(),
        fisher_rao_w: None,
    };
    let model = fit_response_geometry(&dataset, &document.formula, &request, &config)?;
    let notes = model.template().payload();
    print_inference_summary(&notes.inference_notes, &notes.informational_notes);
    cli_out!("{}", summary_text(&model));
    write_saved_model(out, &model.to_saved_bytes()?)?;
    cli_out!("saved model: {}", out.display());
    Ok(())
}

fn load(path: &Path) -> CliResult<ResponseGeometryModel> {
    let bytes = std::fs::read(path)
        .map_err(|error| format!("failed to read model '{}': {error}", path.display()))?;
    Ok(ResponseGeometryModel::from_saved_bytes(&bytes)?)
}

fn summary_text(model: &ResponseGeometryModel) -> String {
    let mut lines = vec![format!(
        "response-geometry fit | geometry={} | columns={} | sigma2={:.6e} | reml_score={:.6e}",
        model.response_geometry,
        model.response_columns.join(","),
        model.sigma2,
        model.reml_score,
    )];
    lines.extend(model.penalties.iter().map(|penalty| {
        format!(
            "penalty | term={} | lambda={:.6e} | edf={:.3}",
            penalty.term.as_deref().unwrap_or("-"),
            penalty.lambda,
            penalty.edf,
        )
    }));
    lines.join("\n")
}

pub(crate) fn run_summary_response_geometry(args: &SummaryArgs) -> CliResult<()> {
    let model = load(&args.model)?;
    if args.json {
        let json = serde_json::to_string_pretty(&model.summary())
            .map_err(|error| format!("failed to serialize summary: {error}"))?;
        cli_out!("{json}");
    } else {
        cli_out!("{}", summary_text(&model));
    }
    Ok(())
}

/// Writes one column per column of the response.
pub(crate) fn run_predict_response_geometry(args: &PredictArgs) -> CliResult<()> {
    for (given, option) in [
        (args.uncertainty, "--uncertainty"),
        (args.conformal, "--conformal"),
        (args.covariance_mode.is_some(), "--covariance-mode"),
        (args.offset_column.is_some(), "--offset-column"),
        (args.noise_offset_column.is_some(), "--noise-offset-column"),
    ] {
        if given {
            return Err(CliError::IncompatibleConfig {
                reason: format!(
                    "{option} does not apply to a response on a manifold: `gam predict` writes the \
                     predicted response alone"
                ),
            });
        }
    }
    let model = load(&args.model)?;
    let dataset = load_datasetwith_model_schema_extra(&args.new_data, model.template(), &[])?;
    let rows = dataset.values.nrows();
    require_dataset_rows("predict", &args.new_data, rows)?;
    let response = model.predict(dataset)?;
    let columns: Vec<(&str, Vec<f64>)> = model
        .response_columns
        .iter()
        .zip(response.columns())
        .map(|(name, values)| (name.as_str(), values.to_vec()))
        .collect();
    let columns: Vec<(&str, &[f64])> = columns
        .iter()
        .map(|(name, values)| (*name, values.as_slice()))
        .collect();
    write_prediction_csv_unified(&args.out, &columns)?;
    if let Some(id_column) = args.id_column.as_ref() {
        let values = load_prediction_id_values(&args.new_data, id_column, rows)?;
        prepend_id_column_to_prediction_csv(&args.out, id_column, &values)?;
    }
    cli_out!("wrote predictions: {} (rows={rows})", args.out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gam(arguments: &[&str]) -> CliResult<()> {
        let arguments = std::iter::once("gam").chain(arguments.iter().copied());
        match Cli::try_parse_from(arguments).expect("the arguments parse").command {
            Command::Fit(args) => run_fit(args),
            Command::Predict(args) => run_predict(args),
            Command::Summary(args) => run_summary(args),
            Command::Residuals(args) => run_residuals(args),
            other => panic!("{other:?} is not under test"),
        }
    }

    fn soil(x: f64) -> [f64; 3] {
        let parts = [1.0, (0.8 * x).exp(), (0.5 * (3.0 * x).sin()).exp()];
        let total: f64 = parts.iter().sum();
        parts.map(|part| part / total)
    }

    #[test]
    fn a_composition_is_fitted_saved_predicted_and_summarized() {
        let folder = tempfile::tempdir().expect("a folder");
        let path = |name: &str| folder.path().join(name).to_string_lossy().into_owned();
        let (train, model, new, out) =
            (path("train.csv"), path("soil.gam"), path("new.csv"), path("predicted.csv"));
        let mut table = "x,sand,silt,clay\n".to_string();
        for row in 0..80 {
            let x = f64::from(row) / 79.0;
            // Noise in the log-ratios, so that the responses stay compositions.
            let [sand, silt, clay] = soil(x);
            let silt = silt * (0.01 * f64::from(row * 37 % 11 - 5)).exp();
            let total = sand + silt + clay;
            table += &format!("{x},{},{},{}\n", sand / total, silt / total, clay / total);
        }
        std::fs::write(&train, table).expect("write the training table");
        std::fs::write(&new, "site,x\nA01,0.1\nA02,0.5\nA03,0.9\n").expect("write the new rows");
        let formula = "soil ~ s(x)";
        let simplex =
            ["--response-geometry", "simplex", "--response-columns", "sand,silt,clay", "--out", &model];

        gam(&[&["fit", &train, formula], &simplex[..]].concat()).expect("the fit");
        gam(&["predict", &model, &new, "--out", &out, "--id-column", "site"]).expect("predict");
        gam(&["summary", &model]).expect("summary");
        gam(&["summary", &model, "--json"]).expect("summary as JSON");

        let predicted = std::fs::read_to_string(&out).expect("the predictions");
        let mut lines = predicted.lines();
        assert_eq!(lines.next(), Some("site,sand,silt,clay"));
        for (site, x) in [("A01", 0.1), ("A02", 0.5), ("A03", 0.9)] {
            let cells: Vec<&str> = lines.next().expect("a row").split(',').collect();
            assert_eq!(cells[0], site);
            let parts: Vec<f64> =
                cells[1..].iter().map(|cell| cell.parse().expect("a number")).collect();
            assert!((parts.iter().sum::<f64>() - 1.0).abs() < 1e-12, "{parts:?}");
            for (part, truth) in parts.iter().zip(soil(x)) {
                assert!((part - truth).abs() < 0.01, "{parts:?} at {x}");
            }
        }
        assert_eq!(lines.next(), None);

        // `.` is every column but the response, whose parts would explain it completely.
        gam(&[&["fit", &train, "soil ~ ."], &simplex[..]].concat()).expect("the automatic fit");
        let automatic = load(Path::new(&model)).expect("the automatic model");
        assert_eq!(automatic.formula, "soil ~ s(x)");
        assert_eq!(automatic.summary()["notes"][0], "automatic formula: soil ~ s(x)");

        // The left side may be missing, or be the name of a covariate.
        for (formula, fitted) in [("~ s(x)", "sand ~ s(x)"), ("x ~ s(x)", "x ~ s(x)")] {
            gam(&[&["fit", &train, formula], &simplex[..]].concat()).expect("a fit");
            assert_eq!(load(Path::new(&model)).expect("a model").formula, fitted);
        }

        // An option that the joint tangent fit cannot use is named, not dropped.
        let refusal = gam(&[&["fit", &train, formula, "--family", "poisson"], &simplex[..]].concat())
            .expect_err("a family")
            .to_string();
        assert!(refusal.contains("family is not supported with response_geometry"), "{refusal}");
        let refusal = gam(&["predict", &model, &new, "--out", &out, "--uncertainty"])
            .expect_err("a band")
            .to_string();
        assert!(refusal.starts_with("--uncertainty does not apply"), "{refusal}");
        let refusal = gam(&["residuals", &model, &train, "--type", "response"])
            .expect_err("residuals")
            .to_string();
        assert!(refusal.contains("does not support response-geometry models"), "{refusal}");
        assert!(Cli::try_parse_from(["gam", "fit", &train, formula, "--response-geometry", "simplex",
            "--out", &model]).is_err());
    }
}
