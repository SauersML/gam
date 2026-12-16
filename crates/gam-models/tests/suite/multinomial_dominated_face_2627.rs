//! One start of the search for the smoothing parameters stopped at once on a face of their box,
//! where all effects are gone. Its criterion was 315, and another start had come down to 231
//! without a certificate. The face was published (#561, #2627).

use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_models::fit_orchestration::FitConfig;
use gam_models::multinomial::{MultinomialFitRequest, fit_penalized_multinomial_formula};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Uniform};

/// Three classes that depend on a cubic of x1, a sigmoid of x2 and a line in x3.
fn rows(seed: u64) -> EncodedDataset {
    let mut rng = StdRng::seed_from_u64(seed);
    let laws = [(-1.0_f64, 1.0), (0.0, 1.0), (-1.5, 1.5), (0.0, 1.0)]
        .map(|(low, high)| Uniform::new(low, high).expect("an interval"));
    let records = (0..300)
        .map(|_| {
            let [a, b, c, u] = laws.each_ref().map(|law| law.sample(&mut rng));
            let cubic = 2.0 * a.powi(3) - a;
            let sigmoid = 3.0 / (1.0 + (-6.0 * (b - 0.5)).exp()) - 1.5;
            let first = (0.6 + cubic + 0.5 * sigmoid + 1.5 * c).exp();
            let second = (-0.4 - 0.5 * cubic + sigmoid - 0.8 * c).exp();
            let place = u * (first + second + 1.0);
            let class = usize::from(place > first) + usize::from(place > first + second);
            let [a, b, c] = [a, b, c].map(|value| value.to_string());
            StringRecord::from(vec![a, b, c, format!("c{class}")])
        })
        .collect();
    let headers = ["x1", "x2", "x3", "y"].map(String::from).to_vec();
    encode_recordswith_inferred_schema(headers, records).expect("a table")
}

/// Seed 201 ended on the face, seed 202 never did.
#[test]
fn a_face_without_any_effect_is_not_published_561_2627() {
    let config = FitConfig::default();
    for seed in [201, 202] {
        let data = rows(seed);
        let formula = "y ~ s(x1, k=6) + s(x2, k=6) + x3";
        let request = MultinomialFitRequest {
            max_iter: usize::MAX,
            tol: 1e-8,
            ..MultinomialFitRequest::new(&data, formula, &config)
        };
        let model = fit_penalized_multinomial_formula(&request).expect("a fit");
        let edf = model.edf_per_class.as_deref().expect("degrees of freedom");
        // The intercept and the line have at most two.
        let range = 2.0..=model.p_per_class as f64;
        assert!(
            edf.len() == 2 && edf.iter().all(|edf| range.contains(edf)),
            "seed {seed}: {edf:?} degrees of freedom at {:?}",
            model.lambdas
        );
    }
}
