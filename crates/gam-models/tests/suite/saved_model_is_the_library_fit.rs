//! One request, one fit: the model a save writes holds the coefficients, the
//! notes and the removed-term records of the fit the library call returns, for
//! every family.
//!
//! Each case also prints one digest per saved field, nested ones included, so two
//! builds can be compared field by field on the same requests.

use std::hash::{DefaultHasher, Hash, Hasher};

use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_linalg::utils::splitmix64;
use gam_models::fit_orchestration::{FitConfig, FitResult, fit_from_formula_with_notes};
use gam_models::inference::model_payload_builders::fit_formula_to_payload;
use gam_models::survival::lognormal_kernel::{FrailtyScale, FrailtySpec, HazardLoading};
use gam_solve::estimate::UnifiedFitResult;
use gam_terms::smooth::{CoefficientGroupSpec, CoefficientSelector};

fn next_unit(state: &mut u64) -> f64 {
    ((splitmix64(state) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn next_gauss(state: &mut u64) -> f64 {
    let u1 = next_unit(state);
    let u2 = next_unit(state);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// Covariates `x`, `w`, a standardized score `z`, prior weights `weight` with
/// some exact zeros, and one response per family.
fn table(n: usize) -> EncodedDataset {
    let headers = [
        "x", "w", "z", "weight", "y", "count", "binary", "positive", "time", "event",
    ];
    let mut state = 0x5A7E_D0F1_7u64;
    let scores: Vec<f64> = (0..n).map(|_| next_gauss(&mut state)).collect();
    let mean = scores.iter().sum::<f64>() / n as f64;
    let sd = (scores.iter().map(|z| (z - mean).powi(2)).sum::<f64>() / n as f64).sqrt();
    let rows = scores
        .iter()
        .enumerate()
        .map(|(row, score)| {
            let x = next_unit(&mut state);
            let w = next_unit(&mut state);
            let z = (score - mean) / sd;
            let signal = (4.0 * x).sin() + 0.5 * w;
            let y = signal + (0.2 + 0.3 * x) * next_gauss(&mut state);
            let rate = (0.8 + 0.5 * signal).exp();
            let mut count = 0u32;
            let mut mass = next_unit(&mut state).ln();
            while mass > -rate && count < 200 {
                count += 1;
                mass += next_unit(&mut state).ln();
            }
            let binary = u8::from(0.6 * signal - 0.4 + 0.7 * z + next_gauss(&mut state) > 0.0);
            let positive = (0.4 * signal + (0.3 + 0.2 * w) * next_gauss(&mut state)).exp();
            let event_time = 20.0 * (-next_unit(&mut state).ln() / (0.7 * x + 0.4 * z).exp()).powf(0.7);
            let censor_time = 5.0 + 60.0 * next_unit(&mut state);
            let weight = if row % 29 == 7 { 0.0 } else { 1.0 };
            StringRecord::from(
                [
                    x,
                    w,
                    z,
                    weight,
                    y,
                    f64::from(count),
                    f64::from(binary),
                    positive,
                    event_time.min(censor_time),
                    f64::from(u8::from(event_time <= censor_time)),
                ]
                .iter()
                .map(|value| format!("{value:.17e}"))
                .collect::<Vec<_>>(),
            )
        })
        .collect();
    encode_recordswith_inferred_schema(headers.map(String::from).to_vec(), rows)
        .expect("encode the fixture")
}

/// The unified fit behind a result; `None` for the exact fast paths, which keep
/// their own state.
fn unified(result: &FitResult) -> Option<&UnifiedFitResult> {
    match result {
        FitResult::Standard(fit) => Some(&fit.fit),
        FitResult::GaussianLocationScale(fit) => Some(&fit.fit.fit),
        FitResult::ExpectileLocationScale(fit) => Some(&fit.location_scale.fit.fit),
        FitResult::BinomialLocationScale(fit) => Some(&fit.fit.fit),
        FitResult::DispersionLocationScale(fit) => Some(&fit.fit.fit),
        FitResult::SurvivalLocationScale(fit) => Some(&fit.fit.fit),
        FitResult::SurvivalTransformation(fit) => Some(&fit.fit),
        FitResult::BernoulliMarginalSlope(fit) => Some(&fit.fit),
        FitResult::SurvivalMarginalSlope(fit) => Some(&fit.fit),
        FitResult::LatentSurvival(fit) => Some(&fit.fit),
        FitResult::LatentBinary(fit) => Some(&fit.fit),
        FitResult::TransformationNormal(fit) => Some(&fit.fit),
        FitResult::Ctn(_) | FitResult::SplineScan(_) | FitResult::ResidualCascade(_) => None,
    }
}

/// One digest per non-null field, down to `depth` levels of nesting.
fn push_digests(path: &str, value: &serde_json::Value, depth: usize, digests: &mut Vec<String>) {
    if value.is_null() {
        return;
    }
    if let Some(fields) = value.as_object().filter(|_| depth > 0) {
        for (name, field) in fields {
            push_digests(&format!("{path}.{name}"), field, depth - 1, digests);
        }
        return;
    }
    let mut hasher = DefaultHasher::new();
    value.to_string().hash(&mut hasher);
    digests.push(format!("{}={:08x}", &path[1..], hasher.finish() as u32));
}

fn check(case: &str, formula: &str, n: usize, config: FitConfig) {
    let data = table(n);
    // The Bernoulli marginal-slope search starts its candidates as threads come
    // free, so another start can win from run to run. On one thread the order is
    // fixed. Survival marginal-slope fits do not repeat either; why is not known.
    let one_thread = case.ends_with("marginal-slope");
    let fits = || {
        let saved = fit_formula_to_payload(formula.to_string(), &data, &config)
            .unwrap_or_else(|error| panic!("{case}: the saved fit failed: {error}"));
        let library = fit_from_formula_with_notes(formula, &data, &config)
            .unwrap_or_else(|error| panic!("{case}: the library fit failed: {error}"));
        (saved, library)
    };
    let (payload, library) = if one_thread {
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .stack_size(64 << 20)
            .build()
            .expect("a one-thread pool")
            .install(fits)
    } else {
        fits()
    };

    let saved = serde_json::to_value(&payload).expect("a payload serializes");
    let mut digests = Vec::new();
    push_digests("", &saved, 4, &mut digests);
    eprintln!("[saved-model] {case}: {}", digests.join(" "));

    assert_eq!(payload.inference_notes, library.inference_notes.advisories, "{case}");
    assert_eq!(payload.informational_notes, library.inference_notes.informational, "{case}");
    assert_eq!(
        format!("{:?}", payload.unidentified_scalar_terms),
        format!("{:?}", library.unidentified_scalar_terms),
        "{case}"
    );
    match unified(&library.result) {
        Some(fit) => {
            let saved_fit = payload.fit_result.as_ref().expect("a saved unified fit");
            assert_eq!(saved_fit.beta.len(), fit.beta.len(), "{case}: coefficients");
            let largest = |values: &ndarray::Array1<f64>| {
                values.iter().fold(0.0_f64, |top, value| top.max(value.abs()))
            };
            // The two fits run separately and agree to rounding.
            let tolerance = if one_thread { 0.0 } else { 1e-6 * largest(&fit.beta) };
            let gap = largest(&(&saved_fit.beta - &fit.beta));
            assert!(gap <= tolerance, "{case}: coefficients differ by {gap:e}");
        }
        None => assert!(
            payload.spline_scan.is_some() || payload.residual_cascade.is_some(),
            "{case}: an exact fast path saves its own state"
        ),
    }
}

fn family(name: &str) -> FitConfig {
    FitConfig {
        family: Some(name.to_string()),
        ..FitConfig::default()
    }
}

fn survival(likelihood: &str) -> FitConfig {
    FitConfig {
        survival_likelihood: Some(likelihood.to_string()),
        ..FitConfig::default()
    }
}

fn weighted(config: FitConfig) -> FitConfig {
    FitConfig {
        weight_column: Some("weight".to_string()),
        ..config
    }
}

fn with_noise(config: FitConfig) -> FitConfig {
    FitConfig {
        noise_formula: Some("1 + x".to_string()),
        ..config
    }
}

fn latent(likelihood: &str) -> FitConfig {
    FitConfig {
        baseline_target: "weibull".to_string(),
        frailty: FrailtySpec::HazardMultiplier {
            scale: FrailtyScale::Fixed { sigma: 0.5 },
            loading: HazardLoading::Full,
        },
        ..survival(likelihood)
    }
}

const SURVIVAL: &str = "Surv(time, event) ~ x";

#[test]
fn gaussian_smooths() {
    check("gaussian", "y ~ s(x) + s(w)", 160, weighted(family("gaussian")));
}

#[test]
fn one_dense_smooth() {
    check("one-smooth", "y ~ s(x)", 160, weighted(family("gaussian")));
}

#[test]
fn spline_scan() {
    check("spline-scan", "y ~ s(x, double_penalty=false)", 160, weighted(family("gaussian")));
}

#[test]
fn poisson() {
    check("poisson", "count ~ s(x) + w", 160, weighted(family("poisson")));
}

#[test]
fn binomial() {
    check("binomial", "binary ~ s(x) + z", 200, family("binomial"));
}

#[test]
fn binomial_link_wiggle() {
    check("binomial-wiggle", "binary ~ x + z + linkwiggle(internal_knots=3)", 400, family("binomial"));
}

#[test]
fn gaussian_location_scale() {
    check("gaussian-ls", "y ~ s(x)", 200, with_noise(family("gaussian")));
}

#[test]
fn binomial_location_scale() {
    check("binomial-ls", "binary ~ x + z", 300, with_noise(family("binomial")));
}

#[test]
fn gamma_location_scale() {
    check("gamma-ls", "positive ~ s(x)", 200, with_noise(family("gamma")));
}

#[test]
fn one_expectile() {
    check("expectile", "y ~ s(x)", 160, family("expectile(0.8)"));
}

#[test]
fn joint_expectiles() {
    check("joint-expectile", "y ~ s(x)", 200, family("expectile(0.2, 0.8)"));
}

#[test]
fn bernoulli_marginal_slope() {
    let config = FitConfig {
        z_column: Some("z".to_string()),
        slope_formula: Some("1".to_string()),
        ..family("bernoulli-marginal-slope")
    };
    check("bernoulli-marginal-slope", "binary ~ s(x)", 400, config);
}

#[test]
fn transformation_normal() {
    check("transformation-normal", "y ~ x", 160, family("transformation-normal"));
}

#[test]
fn survival_transformation() {
    check("survival-transformation", SURVIVAL, 200, weighted(survival("transformation")));
}

#[test]
fn survival_weibull() {
    check("survival-weibull", SURVIVAL, 200, survival("weibull"));
}

#[test]
fn survival_location_scale() {
    check("survival-ls", SURVIVAL, 200, survival("location-scale"));
}

#[test]
fn survival_marginal_slope() {
    let config = FitConfig {
        z_column: Some("z".to_string()),
        slope_formula: Some("1".to_string()),
        time_num_internal_knots: 3,
        baseline_target: "weibull".to_string(),
        ..survival("marginal-slope")
    };
    check("survival-marginal-slope", "Surv(time, event) ~ 1", 500, config);
}

#[test]
fn latent_survival() {
    check("latent-survival", SURVIVAL, 120, latent("latent"));
}

#[test]
fn automatic_term() {
    let columns = ["x", "w", "y"];
    let full = table(160);
    let keep: Vec<usize> = columns
        .iter()
        .map(|name| full.headers.iter().position(|header| header == name).expect("column"))
        .collect();
    let rows = (0..full.values.nrows())
        .map(|row| {
            StringRecord::from(
                keep.iter()
                    .map(|&column| format!("{:.17e}", full.values[[row, column]]))
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    let data = encode_recordswith_inferred_schema(columns.map(String::from).to_vec(), rows)
        .expect("encode the fixture");
    let config = family("gaussian");
    let payload = fit_formula_to_payload("y ~ .".to_string(), &data, &config).expect("saved fit");
    let library = fit_from_formula_with_notes("y ~ .", &data, &config).expect("library fit");
    assert_ne!(payload.formula, "y ~ .", "the saved model names the fitted formula");
    assert_eq!(payload.inference_notes, library.inference_notes.advisories);
}

/// Only the standard fit reads a coefficient or shape constraint. Every other
/// family used to accept the term and fit it unconstrained; each now names it.
#[test]
fn a_constrained_term_is_refused_where_the_fit_would_drop_it() {
    let marginal_slope = |config: FitConfig| FitConfig {
        z_column: Some("z".to_string()),
        slope_formula: Some("1".to_string()),
        ..config
    };
    let models = [
        ("y", with_noise(family("gaussian"))),
        ("binary", with_noise(family("binomial"))),
        ("positive", with_noise(family("gamma"))),
        ("y", family("expectile(0.2, 0.8)")),
        ("y", family("transformation-normal")),
        ("binary", marginal_slope(family("bernoulli-marginal-slope"))),
        ("Surv(time, event)", survival("transformation")),
        ("Surv(time, event)", survival("weibull")),
        ("Surv(time, event)", survival("location-scale")),
        ("Surv(time, event)", latent("latent")),
        ("Surv(time, event)", latent("latent-binary")),
        (
            "Surv(time, event)",
            marginal_slope(FitConfig {
                baseline_target: "weibull".to_string(),
                ..survival("marginal-slope")
            }),
        ),
    ];
    let data = table(120);
    for (response, config) in models {
        for term in [
            "nonnegative(x)",
            "linear(x, min=0, max=1)",
            "bounded(x, min=0, max=1)",
            "s(x, shape=increasing)",
        ] {
            let formula = format!("{response} ~ {term}");
            let error = fit_formula_to_payload(formula.clone(), &data, &config)
                .err()
                .unwrap_or_else(|| panic!("{formula} was fitted without its constraint"))
                .to_string();
            assert!(error.contains("constrained terms"), "{formula}: {error}");
        }
    }

    let noise = FitConfig {
        noise_formula: Some("1 + nonnegative(x)".to_string()),
        ..family("gaussian")
    };
    let error = fit_formula_to_payload("y ~ x".to_string(), &data, &noise)
        .err()
        .expect("a constrained noise term was fitted without its constraint")
        .to_string();
    assert!(error.contains("constrained terms"), "{error}");

    let wiggle = fit_formula_to_payload(
        "binary ~ nonnegative(x) + z + linkwiggle(internal_knots=3)".to_string(),
        &data,
        &family("binomial"),
    )
    .err()
    .expect("the link-wiggle stage was fitted without the constraint")
    .to_string();
    assert!(wiggle.contains("constrained terms"), "{wiggle}");
}

/// The bounded solver and the link-wiggle stage read neither coefficient groups
/// nor precision priors. Both used to fit without them.
#[test]
fn groups_and_priors_are_refused_where_the_fit_would_drop_them() {
    let data = table(120);
    let grouped = |config: FitConfig| FitConfig {
        coefficient_groups: vec![CoefficientGroupSpec {
            name: "g".to_string(),
            selectors: vec![CoefficientSelector::LinearTerm("z".to_string())],
            parent: None,
            prior: None,
        }],
        ..config
    };
    let with_prior = |config: FitConfig| FitConfig {
        penalty_block_gamma_priors: vec![("z".to_string(), 2.0, 1.0)],
        ..config
    };
    for (formula, model) in [
        ("y ~ bounded(x, min=0, max=1) + z", "gaussian"),
        ("binary ~ x + z + linkwiggle(internal_knots=3)", "binomial"),
    ] {
        for (setting, config) in [
            ("coefficient_groups", grouped(family(model))),
            ("precision_hyperpriors", with_prior(family(model))),
        ] {
            let error = fit_from_formula_with_notes(formula, &data, &config)
                .err()
                .unwrap_or_else(|| panic!("{formula} was fitted without {setting}"))
                .to_string();
            assert!(error.contains(setting), "{formula}: {error}");
        }
    }
}
