//! A coefficient or shape constraint holds in the standard fit. Every other family
//! used to accept the term and fit it as if it were free; each now names it.

use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_linalg::utils::splitmix64;
use gam_models::fit_orchestration::{
    FitConfig, FitRequest, FitResult, fit_from_formula, fit_model, materialize,
};
use gam_models::multinomial::MultinomialFitRequest;
use gam_models::survival::lognormal_kernel::{FrailtyScale, FrailtySpec, HazardLoading};

const N: usize = 120;

/// `y` falls with slope one in `x`, so a nonnegative slope has to end near zero.
fn table() -> EncodedDataset {
    let headers = ["x", "z", "y", "binary", "positive", "time", "event", "class"];
    let mut state = 0xF83_u64;
    let mut unit = move || ((splitmix64(&mut state) >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    let rows = (0..N)
        .map(|row| {
            let x = unit();
            // An exactly standardized score: plus and minus one in equal numbers.
            let z = if row % 2 == 0 { 1.0 } else { -1.0 };
            let y = -x + 0.2 * (unit() - 0.5);
            let binary = u8::from(unit() < 0.3 + 0.4 * x);
            let event = u8::from(unit() < 0.7);
            let class = ["a", "b", "c"][(3.0 * unit()) as usize];
            let numbers = [x, z, y, f64::from(binary), y.exp(), 1.0 + 9.0 * unit(), f64::from(event)];
            let mut fields = numbers.map(|value| format!("{value:.17e}")).to_vec();
            fields.push(class.to_string());
            StringRecord::from(fields)
        })
        .collect();
    encode_recordswith_inferred_schema(headers.map(String::from).to_vec(), rows)
        .expect("encode the fixture")
}

fn family(name: &str) -> FitConfig {
    FitConfig {
        family: Some(name.to_string()),
        ..FitConfig::default()
    }
}

fn survival(likelihood: &str) -> FitConfig {
    // A location-scale fit with a constant scale has no baseline to choose.
    let baseline = if likelihood == "location-scale" { "linear" } else { "weibull" };
    FitConfig {
        survival_likelihood: Some(likelihood.to_string()),
        baseline_target: baseline.to_string(),
        ..FitConfig::default()
    }
}

fn latent(likelihood: &str) -> FitConfig {
    FitConfig {
        frailty: FrailtySpec::HazardMultiplier {
            scale: FrailtyScale::Fixed { sigma: 0.5 },
            loading: HazardLoading::Full,
        },
        ..survival(likelihood)
    }
}

fn with_noise(config: FitConfig, noise: &str) -> FitConfig {
    FitConfig {
        noise_formula: Some(noise.to_string()),
        ..config
    }
}

fn marginal_slope(config: FitConfig) -> FitConfig {
    FitConfig {
        z_column: Some("z".to_string()),
        slope_formula: Some("1".to_string()),
        ..config
    }
}

fn assert_refused(data: &EncodedDataset, formula: &str, config: &FitConfig) {
    let error = match fit_from_formula(formula, data, config) {
        Err(error) => error.to_string(),
        Ok(FitResult::GaussianLocationScale(fit)) => panic!(
            "{formula} was fitted without its constraint: coefficients {:?}",
            fit.fit.fit.beta
        ),
        Ok(_) => panic!("{formula} was fitted without its constraint"),
    };
    assert!(error.contains("does not support constrained terms"), "{formula}: {error}");
}

#[test]
fn the_standard_fit_enforces_the_constraint() {
    let FitResult::Standard(fit) =
        fit_from_formula("y ~ nonnegative(x)", &table(), &family("gaussian")).expect("the fit")
    else {
        panic!("expected a standard fit");
    };
    // The coefficient is the mean of the posterior cut off at zero, so it lies just
    // above the bound: about 0.09^2 for a standard error of 0.09 and a free slope of -1.
    let slope = fit.fit.beta[1];
    assert!((0.0..0.05).contains(&slope), "slope {slope:e} of a falling response");
}

#[test]
fn a_family_that_reads_no_constraint_refuses_the_term() {
    let data = table();
    // First, the case whose coefficients the old code can show: a slope near -1.
    assert_refused(&data, "y ~ nonnegative(x)", &with_noise(family("gaussian"), "1"));
    let models = [
        ("y", with_noise(family("gaussian"), "1")),
        ("binary", with_noise(family("binomial"), "1")),
        ("positive", with_noise(family("gamma"), "1")),
        ("y", family("expectile(0.2, 0.8)")),
        ("y", family("transformation-normal")),
        ("binary", marginal_slope(family("bernoulli-marginal-slope"))),
        ("Surv(time, event)", survival("transformation")),
        ("Surv(time, event)", survival("weibull")),
        ("Surv(time, event)", survival("location-scale")),
        ("Surv(time, event)", latent("latent")),
        ("Surv(time, event)", latent("latent-binary")),
        ("Surv(time, event)", marginal_slope(survival("marginal-slope"))),
    ];
    for (response, config) in models {
        for term in [
            "nonnegative(x)",
            "linear(x, min=0, max=1)",
            "bounded(x, min=0, max=1)",
            "s(x, shape=monotone_increasing)",
        ] {
            assert_refused(&data, &format!("{response} ~ {term}"), &config);
        }
    }
    assert_refused(&data, "y ~ x", &with_noise(family("gaussian"), "1 + nonnegative(x)"));
    for link in ["linkwiggle(internal_knots=3)", "link(type=flexible(logit))"] {
        assert_refused(
            &data,
            &format!("binary ~ nonnegative(x) + z + {link}"),
            &family("binomial"),
        );
    }
}

#[test]
fn a_request_built_by_hand_is_refused_too() {
    let data = table();
    let model = materialize("y ~ x", &data, &with_noise(family("gaussian"), "1"))
        .expect("a free slope beside a noise formula");
    let FitRequest::GaussianLocationScale(mut request) = model.request else {
        panic!("expected a location-scale request");
    };
    request.spec.meanspec.linear_terms[0].coefficient_min = Some(0.0);
    let error = fit_model(FitRequest::GaussianLocationScale(request))
        .err()
        .expect("the slope was fitted without its bound")
        .to_string();
    assert!(error.contains("does not support constrained terms"), "{error}");
}

#[test]
fn a_multinomial_fit_refuses_the_term() {
    let (data, config) = (table(), FitConfig::default());
    let request = MultinomialFitRequest::new(&data, "class ~ nonnegative(x)", &config);
    let error = gam_models::multinomial::fit_penalized_multinomial_formula(&request)
        .err()
        .expect("the term was fitted without its constraint")
        .to_string();
    assert!(error.contains("a multinomial fit does not support constrained terms"), "{error}");
}
