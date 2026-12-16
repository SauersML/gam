//! Only the standard fit reads a coefficient or shape constraint. Every other
//! family used to accept such a term and fit it as if it were free, without a
//! message. Each now refuses it by name.

use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_linalg::utils::splitmix64;
use gam_models::fit_orchestration::{FitConfig, materialize};
use gam_models::multinomial::{MultinomialFitRequest, fit_penalized_multinomial_formula};
use gam_models::survival::lognormal_kernel::{FrailtyScale, FrailtySpec, HazardLoading};

const CONSTRAINED: [&str; 4] = [
    "nonnegative(x)",
    "linear(x, min=0, max=1)",
    "bounded(x, min=0, max=1)",
    "s(x, shape=monotone_increasing)",
];

/// A covariate `x`, a standardized score `z` and one response per family.
fn table() -> EncodedDataset {
    let n = 120;
    let mut state = 7_u64;
    let mut unit = || ((splitmix64(&mut state) >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    let rows = (0..n).map(|row| {
        let (x, noise) = (unit(), unit());
        let z = 12_f64.sqrt() * ((f64::from(row) + 0.5) / f64::from(n) - 0.5);
        let y = x + noise;
        let binary = f64::from(u8::from(unit() < 0.5));
        let event = f64::from(u8::from(unit() < 0.7));
        let numbers = [x, z, y, binary, y.exp(), 1.0 + 9.0 * noise, event].map(|v| v.to_string());
        let class = ["a", "b", "c"][row as usize % 3].to_string();
        StringRecord::from(numbers.into_iter().chain([class]).collect::<Vec<_>>())
    });
    let headers = ["x", "z", "y", "binary", "positive", "time", "event", "class"];
    encode_recordswith_inferred_schema(headers.map(String::from).to_vec(), rows.collect())
        .expect("encode the table")
}

fn family(name: &str) -> FitConfig {
    FitConfig { family: Some(name.to_string()), ..FitConfig::default() }
}

fn survival(likelihood: &str) -> FitConfig {
    FitConfig { survival_likelihood: Some(likelihood.to_string()), ..FitConfig::default() }
}

fn with_noise(name: &str) -> FitConfig {
    FitConfig { noise_formula: Some("1 + z".to_string()), ..family(name) }
}

fn with_slope(config: FitConfig) -> FitConfig {
    FitConfig {
        z_column: Some("z".to_string()),
        slope_formula: Some("1".to_string()),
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

#[test]
fn a_constrained_term_is_refused_where_the_fit_would_drop_it() {
    let data = table();
    let refused = |formula: &str, config: &FitConfig| {
        let error = materialize(formula, &data, config)
            .err()
            .unwrap_or_else(|| panic!("{formula} was accepted without its constraint"))
            .to_string();
        assert!(error.contains("does not support constrained terms"), "{formula}: {error}");
    };
    let time = "Surv(time, event)";
    let weibull_slope =
        FitConfig { baseline_target: "weibull".to_string(), ..survival("marginal-slope") };
    for (response, config) in [
        ("y", with_noise("gaussian")),
        ("binary", with_noise("binomial")),
        ("positive", with_noise("gamma")),
        ("y", family("transformation-normal")),
        ("binary", with_slope(family("bernoulli-marginal-slope"))),
        (time, survival("transformation")),
        (time, survival("weibull")),
        (time, survival("location-scale")),
        (time, with_slope(weibull_slope)),
        (time, latent("latent")),
        (time, latent("latent-binary")),
    ] {
        for term in CONSTRAINED {
            refused(&format!("{response} ~ {term}"), &config);
        }
    }
    let noise = FitConfig { noise_formula: Some("1 + nonnegative(x)".to_string()), ..family("gaussian") };
    refused("y ~ x", &noise);
    refused("binary ~ nonnegative(x) + z + linkwiggle(internal_knots=3)", &family("binomial"));

    let config = FitConfig::default();
    let request = MultinomialFitRequest::new(&data, "class ~ nonnegative(x)", &config);
    let error = fit_penalized_multinomial_formula(&request).err().expect("a refusal").to_string();
    assert!(error.contains("does not support constrained terms"), "{error}");
}

#[test]
fn the_standard_fit_still_takes_constrained_terms() {
    let data = table();
    for (response, name) in [("y", "gaussian"), ("binary", "binomial")] {
        for term in CONSTRAINED {
            let formula = format!("{response} ~ {term}");
            if let Err(error) = materialize(&formula, &data, &family(name)) {
                panic!("{formula}: {error}");
            }
        }
    }
}
