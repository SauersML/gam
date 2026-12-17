//! The shape of a blended, SAS or beta-logistic link is fitted with the coefficients. The
//! likelihood of the fit, and with it the AIC, was read at the shape the search starts from.

use csv::StringRecord;
use gam_data::encode_recordswith_inferred_schema;
use gam_models::fit_orchestration::{FitConfig, FitResult, fit_from_formula};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Uniform};

#[test]
fn the_likelihood_is_read_at_the_fitted_link() {
    let mut rng = StdRng::seed_from_u64(7);
    let unit = Uniform::new(0.0, 1.0).expect("a law");
    let rows: Vec<StringRecord> = (0..1500)
        .map(|_| {
            let x: f64 = 5.0 * unit.sample(&mut rng) - 2.5;
            let probability = -(-(1.2 * x - 0.5).exp()).exp_m1();
            let y = u8::from(unit.sample(&mut rng) < probability);
            StringRecord::from(vec![x.to_string(), y.to_string()])
        })
        .collect();
    let headers = vec!["x".to_string(), "y".to_string()];
    let data = encode_recordswith_inferred_schema(headers, rows).expect("a table");
    let config = FitConfig { family: Some("binomial".to_string()), ..FitConfig::default() };
    let mut wrong = Vec::new();
    for link in ["blended(logit, probit)", "sas", "beta-logistic"] {
        let fit = fit_from_formula(&format!("y ~ x + link(type={link})"), &data, &config);
        let FitResult::Standard(fit) = fit.unwrap_or_else(|error| panic!("{link}: {error}")) else {
            panic!("{link}: not the standard fit");
        };
        // With one trial in each row the saturated likelihood is 1.
        let (found, deviance) = (-2.0 * fit.fit.log_likelihood, fit.fit.deviance);
        eprintln!("{link}: {found} for the deviance {deviance}");
        if (found - deviance).abs() > 1e-9 * deviance {
            wrong.push(link);
        }
    }
    assert!(wrong.is_empty(), "the likelihood belongs to another link: {wrong:?}");
}
