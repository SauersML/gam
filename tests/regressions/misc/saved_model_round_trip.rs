//! Every family's saved document reads back as the model that wrote it: writing
//! the loaded model gives the same bytes, it predicts the same bits, and it still
//! names its weight column.

use csv::StringRecord;
use gam::data::EncodedDataset;
use gam::families::inference::saved_summary::saved_model_summary;
use gam::families::inference::summary_text::render_summary_text;
use gam::families::multinomial::{
    MultinomialFitRequest, MultinomialSavedModel, fit_penalized_multinomial_formula,
    predict_multinomial_formula,
};
use gam::families::survival::lognormal_kernel::{FrailtyScale, FrailtySpec, HazardLoading};
use gam::families::survival::predict::{
    SurvivalPredictEstimand, SurvivalPredictRequest, SurvivalPredictionCovarianceMode,
    predict_competing_risks_survival, predict_latent_window_survival, predict_survival,
};
use gam::inference::model::{FittedFamily, FittedModel, PredictModelClass};
use gam::inference::model_payload_builders::{
    assemble_residual_cascade_payload, fit_formula_to_payload,
};
use gam::predict::FittedModelPredictExt;
use gam::predict::input::build_predict_input_for_model;
use gam::solver::residual_cascade::fit_residual_cascade;
use gam::test_support::synthetic::SplitMixNormalRng;
use gam::{FitConfig, encode_recordswith_inferred_schema};
use ndarray::Array1;
use std::f64::consts::TAU;

fn table() -> EncodedDataset {
    table_of(160)
}

fn table_of(rows: usize) -> EncodedDataset {
    let mut rng = SplitMixNormalRng::new(0x5A7E_D0C5);
    let headers = [
        "x", "z", "w", "y", "binary", "count", "positive", "entry", "exit", "event", "cause",
        "kind",
    ];
    let records = (0..rows)
        .map(|i| {
            let x = 2.0 * (i as f64 + 0.5) / rows as f64 - 1.0;
            let z = rng.standard_normal();
            let noise = rng.standard_normal();
            let event = usize::from(i % 4 != 0);
            StringRecord::from(vec![
                x.to_string(),
                z.to_string(),
                (0.5 + 0.5 * (i % 4) as f64).to_string(),
                ((2.0 * x).sin() + 0.3 * noise).to_string(),
                usize::from(0.8 * x + 0.5 * z + noise > 0.0).to_string(),
                (0.8 + 0.5 * x + 0.4 * noise).exp().round().to_string(),
                (0.3 * x + 0.4 * noise).exp().to_string(),
                "0".to_string(),
                (0.3 - 0.4 * x - 0.2 * z + 0.5 * noise).exp().to_string(),
                event.to_string(),
                (event * (1 + i % 2)).to_string(),
                ["low", "middle", "high"][usize::from(x + noise > -0.5) + usize::from(x + noise > 0.5)]
                    .to_string(),
            ])
        })
        .collect();
    encode_recordswith_inferred_schema(headers.map(str::to_string).to_vec(), records)
        .expect("encode the table")
}

fn prediction(model: &FittedModel, data: &EncodedDataset) -> Vec<f64> {
    let columns = data.column_map();
    let headers = model.training_headers.as_ref();
    let zero = Array1::zeros(data.values.nrows());
    if let Some((names, cascade)) = model.saved_residual_cascade().expect("residual cascade") {
        let features: Vec<usize> = names.iter().map(|name| columns[name]).collect();
        return data
            .values
            .rows()
            .into_iter()
            .flat_map(|row| {
                let point: Vec<f64> = features.iter().map(|&column| row[column]).collect();
                <[f64; 2]>::from(cascade.predict(&point).expect("prediction"))
            })
            .collect();
    }
    if model.predict_model_class() != PredictModelClass::Survival {
        let input = build_predict_input_for_model(
            model,
            data.values.view(),
            &columns,
            headers,
            &zero,
            &zero,
            false,
        )
        .expect("prediction input");
        let result = model
            .predictor()
            .expect("predictor")
            .predict_plugin_response(&input)
            .expect("prediction");
        return result.eta.iter().chain(&result.mean).copied().collect();
    }
    let request = SurvivalPredictRequest {
        model,
        data: data.values.view(),
        col_map: &columns,
        training_headers: headers,
        primary_offset: &zero,
        noise_offset: &zero,
        time_grid: Some(&[0.5, 1.0, 2.0]),
        with_uncertainty: false,
        estimand: SurvivalPredictEstimand::Plugin,
    };
    if matches!(model.survival_likelihood(), Some("latent" | "latent-binary")) {
        let result = predict_latent_window_survival(request).expect("prediction");
        return result.window_survival.iter().chain(&result.grid_survival.expect("grid")).copied().collect();
    }
    let mode = SurvivalPredictionCovarianceMode::Conditional;
    if model.survival_cause_count.is_some_and(|causes| causes > 1) {
        let result = predict_competing_risks_survival(request, mode).expect("prediction");
        return result.cif.iter().flatten().copied().collect();
    }
    let result = predict_survival(request, mode).expect("prediction");
    result.survival.iter().chain(&result.linear_predictor).copied().collect()
}

fn round_trips(formula: &str, class: PredictModelClass, config: FitConfig) {
    let data = table();
    let config = FitConfig { weight_column: Some("w".to_string()), ..config };
    let payload = fit_formula_to_payload(formula.to_string(), &data, &config).expect("fit");
    model_round_trips(FittedModel::from_payload(payload), class, &data);
}

fn model_round_trips(model: FittedModel, class: PredictModelClass, data: &EncodedDataset) {
    assert_eq!(model.predict_model_class(), class);
    let saved = model.to_saved_bytes().expect("save");
    let loaded = FittedModel::from_saved_bytes(&saved).expect("load");
    assert!(
        loaded.to_saved_bytes().expect("save the loaded model") == saved,
        "saving the loaded model must write the same document"
    );
    assert_eq!(loaded.weight_column.as_deref(), Some("w"));
    assert_eq!(prediction(&loaded, data), prediction(&model, data));
}

fn family(name: &str) -> FitConfig {
    FitConfig { family: Some(name.to_string()), ..FitConfig::default() }
}

fn survival(likelihood: &str) -> FitConfig {
    FitConfig { survival_likelihood: Some(likelihood.to_string()), ..FitConfig::default() }
}

#[test]
fn mean_models() {
    for (formula, name) in [
        ("y ~ s(x, k=6) + z", "gaussian"),
        ("y ~ s(x, bs=\"ps\", degree=3, penalty_order=2, double_penalty=False)", "gaussian"),
        ("binary ~ s(x, k=6)", "binomial"),
        ("count ~ s(x, k=6)", "poisson"),
        ("positive ~ s(x, k=6)", "gamma"),
    ] {
        round_trips(formula, PredictModelClass::Standard, family(name));
    }
}

#[test]
fn binomial_link_wiggle() {
    round_trips("binary ~ s(x, k=6) + linkwiggle()", PredictModelClass::Standard, family("binomial"));
}

#[test]
fn location_scale() {
    for (formula, name, class) in [
        ("y ~ s(x, k=6)", "gaussian", PredictModelClass::GaussianLocationScale),
        ("binary ~ x", "binomial", PredictModelClass::BinomialLocationScale),
        ("positive ~ s(x, k=6)", "gamma", PredictModelClass::DispersionLocationScale),
    ] {
        round_trips(formula, class, FitConfig { noise_formula: Some("x".to_string()), ..family(name) });
    }
}

#[test]
fn bernoulli_marginal_slope() {
    let config = FitConfig {
        slope_formula: Some("1".to_string()),
        z_column: Some("z".to_string()),
        ..FitConfig::default()
    };
    round_trips("binary ~ s(x, k=5)", PredictModelClass::BernoulliMarginalSlope, config);
}

#[test]
fn transformation_normal() {
    round_trips(
        "y ~ s(x, k=5)",
        PredictModelClass::TransformationNormal,
        FitConfig { family: Some("transformation-normal".to_string()), ..FitConfig::default() },
    );
}

#[test]
fn survival_models() {
    for likelihood in ["transformation", "weibull", "location-scale"] {
        round_trips("Surv(entry, exit, event) ~ x", PredictModelClass::Survival, survival(likelihood));
    }
}

#[test]
fn competing_risks() {
    round_trips(
        "Surv(entry, exit, cause) ~ x",
        PredictModelClass::Survival,
        survival("transformation"),
    );
}

#[test]
fn survival_marginal_slope() {
    let config = FitConfig {
        slope_formula: Some("1".to_string()),
        z_column: Some("z".to_string()),
        ..survival("marginal-slope")
    };
    round_trips("Surv(entry, exit, event) ~ x", PredictModelClass::Survival, config);
}

/// A latent-binary model is saved with the layout of a latent survival model under another family,
/// so both documents are read back from one latent survival fit. The fit is slow in its rows.
#[test]
fn latent_survival_and_latent_binary() {
    let data = table_of(40);
    let config = FitConfig {
        baseline_target: "weibull".to_string(),
        weight_column: Some("w".to_string()),
        frailty: FrailtySpec::HazardMultiplier {
            scale: FrailtyScale::Fixed { sigma: 0.5 },
            loading: HazardLoading::Full,
        },
        ..survival("latent")
    };
    let latent = fit_formula_to_payload("Surv(entry, exit, event) ~ x".to_string(), &data, &config)
        .expect("fit");
    let mut binary = latent.clone();
    binary.family_state = FittedFamily::LatentBinary { frailty: config.frailty.clone() };
    binary.family = "latent-binary".to_string();
    for (payload, likelihood) in [(latent, "latent"), (binary, "latent-binary")] {
        let model = FittedModel::from_payload(payload);
        assert_eq!(model.survival_likelihood(), Some(likelihood));
        model_round_trips(model, PredictModelClass::Survival, &data);
    }
}

/// A formula reaches this estimator only past the size a dense design fits in. It refines a
/// surface until another level gains nothing, which takes more points than the shared table has.
#[test]
fn residual_cascade() {
    let mut rng = SplitMixNormalRng::new(0x5A7E_CA5C);
    let rows = (0..800)
        .map(|i| {
            // The additive recurrence that spreads points evenly over the unit square.
            let [x, z] = [0.754_877_666_2, 0.569_840_291_0]
                .map(|step: f64| (0.5 + step * f64::from(i)).fract());
            let surface = (TAU * x).sin() * (TAU * z).sin();
            let y = surface + 0.1 * rng.standard_normal();
            let w = if i % 7 == 0 { 0.5 } else { 1.0 };
            StringRecord::from([x, z, w, y].map(|value: f64| value.to_string()).to_vec())
        })
        .collect();
    let headers = ["x", "z", "w", "y"].map(str::to_string).to_vec();
    let data = encode_recordswith_inferred_schema(headers, rows).expect("encode the surface");
    let columns = data.column_map();
    let [x, z, w, y] =
        ["x", "z", "w", "y"].map(|name| data.values.column(columns[name]).to_vec());
    let fit = fit_residual_cascade(&[&x, &z], &y, &w, &[1.0, 1.0], 2.0).expect("fit");
    let mut payload = assemble_residual_cascade_payload(
        "y ~ duchon(x, z)".to_string(),
        vec!["x".to_string(), "z".to_string()],
        &fit,
        data.schema.clone(),
        data.headers.clone(),
        data.feature_ranges(),
    );
    payload.weight_column = Some("w".to_string());
    let model = FittedModel::from_payload(payload);
    let summary = saved_model_summary(&model).expect("summary");
    let squares: f64 = (0..y.len())
        .map(|i| w[i] * (y[i] - fit.predict(&[x[i], z[i]]).expect("prediction").0).powi(2))
        .sum();
    assert!((summary.deviance / squares - 1.0).abs() < 1e-9, "{} {squares}", summary.deviance);
    assert_eq!(summary.n_obs, 800);
    let text = render_summary_text(&summary);
    assert!(text.contains("Estimator: multiresolution residual cascade"), "{text}");
    model_round_trips(model, PredictModelClass::Standard, &data);
}

#[test]
fn multinomial() {
    let data = table();
    let config = FitConfig { weight_column: Some("w".to_string()), ..FitConfig::default() };
    let request = MultinomialFitRequest::new(&data, "kind ~ s(x, k=5) + z", &config);
    let model = fit_penalized_multinomial_formula(&request).expect("fit");
    let saved = model.to_saved_bytes().expect("save");
    let loaded = MultinomialSavedModel::from_saved_bytes(&saved).expect("load");
    assert!(
        loaded.to_saved_bytes().expect("save the loaded model") == saved,
        "saving the loaded model must write the same document"
    );
    let probabilities =
        |model: &MultinomialSavedModel| predict_multinomial_formula(model, &data);
    assert_eq!(
        probabilities(&loaded).expect("prediction"),
        probabilities(&model).expect("prediction")
    );
}

#[test]
fn a_document_with_an_unknown_field_is_refused() {
    let payload = fit_formula_to_payload("y ~ x".to_string(), &table(), &family("gaussian"))
        .expect("fit");
    let saved = FittedModel::from_payload(payload).to_saved_bytes().expect("save");
    let text = String::from_utf8(saved).expect("UTF-8").replacen(
        "\"model\":{",
        "\"model\":{\"field_of_another_version\":1,",
        1,
    );
    let error = FittedModel::from_saved_bytes(text.as_bytes())
        .err()
        .expect("an unknown field must be refused");
    assert!(error.to_string().contains("field_of_another_version"), "{error}");
}
