//! Models without an intercept.

use csv::StringRecord;
use gam::{
    FitConfig, FitResult, encode_recordswith_inferred_schema, fit_from_formula, init_parallelism,
};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::{Distribution, Poisson};

/// The first iterate gave the first covariate the coefficient of an intercept. For a year the
/// linear predictor was then near 4000, where neither mean exists, and the fit was refused.
#[test]
fn a_covariate_far_from_zero_fits_without_an_intercept() {
    init_parallelism();
    for (family, rate) in [("poisson", 0.001), ("binomial", 0.0005)] {
        let mut rng = StdRng::seed_from_u64(11);
        let rows: Vec<(f64, f64)> = (0..400)
            .map(|i| {
                let year = 1950.0 + (i % 60) as f64;
                let eta: f64 = rate * year;
                let y = if family == "poisson" {
                    Poisson::new(eta.exp()).expect("rate").sample(&mut rng)
                } else {
                    f64::from(rng.random_range(0.0..1.0) < 1.0 / (1.0 + (-eta).exp()))
                };
                (year, y)
            })
            .collect();
        let data = encode_recordswith_inferred_schema(
            vec!["year".to_string(), "y".to_string()],
            rows.iter()
                .map(|(year, y)| StringRecord::from(vec![year.to_string(), y.to_string()]))
                .collect(),
        )
        .expect("encode");
        let config = FitConfig { family: Some(family.to_string()), ..FitConfig::default() };
        let fit = fit_from_formula("y ~ 0 + year", &data, &config)
            .unwrap_or_else(|error| panic!("{family}: {error}"));
        let FitResult::Standard(fit) = &fit else {
            panic!("expected a standard fit");
        };
        let beta = fit.fit.beta_flat();
        assert_eq!(beta.len(), 1, "{family}");
        // At the maximum of the likelihood the score is zero. The ridge on the slope moves it by
        // about one over the slope's own z-value, 9 for the yes/no data.
        let (mut score, mut information) = (0.0, 0.0);
        for (year, y) in &rows {
            let eta = beta[0] * year;
            let (mean, variance) = if family == "poisson" {
                (eta.exp(), eta.exp())
            } else {
                let mean = 1.0 / (1.0 + (-eta).exp());
                (mean, mean * (1.0 - mean))
            };
            score += year * (y - mean);
            information += year * year * variance;
        }
        let off = score / f64::sqrt(information);
        assert!(off.abs() < 0.25, "{family}: slope {} is {off} standard errors off", beta[0]);
    }
}
