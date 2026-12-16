//! Every family's saved document reads back as the model that wrote it: writing
//! the loaded model gives the same bytes, it predicts the same bits, and it still
//! names its weight column.

use csv::StringRecord;
use gam::data::EncodedDataset;
use gam::families::survival::lognormal_kernel::{FrailtyScale, FrailtySpec, HazardLoading};
use gam::families::survival::predict::{
    SurvivalPredictEstimand, SurvivalPredictRequest, SurvivalPredictionCovarianceMode,
    predict_competing_risks_survival, predict_latent_window_survival, predict_survival,
};
use gam::inference::model::{FittedModel, PredictModelClass};
use gam::inference::model_payload_builders::fit_formula_to_payload;
use gam::predict::FittedModelPredictExt;
use gam::predict::input::build_predict_input_for_model;
use gam::test_support::synthetic::SplitMixNormalRng;
use gam::{FitConfig, encode_recordswith_inferred_schema};
use ndarray::Array1;

const N: usize = 160;

fn table() -> EncodedDataset {
    let mut rng = SplitMixNormalRng::new(0x5A7E_D0C5);
    let headers = [
        "x", "z", "w", "y", "binary", "count", "positive", "entry", "exit", "event", "cause",
    ];
    let rows = (0..N)
        .map(|i| {
            let x = 2.0 * (i as f64 + 0.5) / N as f64 - 1.0;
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
            ])
        })
        .collect();
    encode_recordswith_inferred_schema(headers.map(str::to_string).to_vec(), rows)
        .expect("encode the table")
}

fn prediction(model: &FittedModel, data: &EncodedDataset) -> Vec<f64> {
    let columns = data.column_map();
    let headers = model.training_headers.as_ref();
    let zero = Array1::zeros(N);
    if let Some((column, scan)) = model.saved_spline_scan().expect("spline scan") {
        return data
            .values
            .column(columns[column])
            .iter()
            .flat_map(|&x| <[f64; 2]>::from(scan.predict(x).expect("prediction")))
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
    if model.survival_likelihood() == Some("latent") {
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
    let model = FittedModel::from_payload(payload);
    assert_eq!(model.predict_model_class(), class);
    let saved = model.to_saved_bytes().expect("save");
    let loaded = FittedModel::from_saved_bytes(&saved).expect("load");
    assert!(
        loaded.to_saved_bytes().expect("save the loaded model") == saved,
        "saving the loaded model must write the same document"
    );
    assert_eq!(loaded.weight_column.as_deref(), Some("w"));
    assert_eq!(prediction(&loaded, &data), prediction(&model, &data));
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
        FitConfig { transformation_normal: true, ..FitConfig::default() },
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

#[test]
fn latent_survival() {
    let config = FitConfig {
        baseline_target: "weibull".to_string(),
        frailty: FrailtySpec::HazardMultiplier {
            scale: FrailtyScale::Fixed { sigma: 0.5 },
            loading: HazardLoading::Full,
        },
        ..survival("latent")
    };
    round_trips("Surv(entry, exit, event) ~ x", PredictModelClass::Survival, config);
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
