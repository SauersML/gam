//! A formula can restrict a term: `shape=` on a smooth, `min=` and `max=` on a linear term, and
//! `bounded()`. Models with several blocks of coefficients used to fit as if it had not asked:
//! `s(x, shape=monotone_increasing)` beside a noise formula rose to 0.99 and fell back to 0.01.

use csv::StringRecord;
use gam::families::multinomial::{MultinomialFitRequest, fit_penalized_multinomial_formula};
use gam::{
    FitConfig, encode_recordswith_inferred_schema, fit_model, init_parallelism, materialize,
};

fn data() -> gam::data::EncodedDataset {
    let rows = (0..60)
        .map(|i| {
            let x = i as f64 / 59.0;
            let z = (i * 7 % 60) as f64 / 59.0;
            StringRecord::from(vec![
                x.to_string(),
                z.to_string(),
                (x * x + 0.1 * z).to_string(),
                usize::from((i * 13 % 60) as f64 / 59.0 < x).to_string(),
                (1.0 + x + z).to_string(),
                usize::from(i % 3 > 0).to_string(),
                ["a", "b", "c"][i % 3].to_string(),
            ])
        })
        .collect();
    let headers = ["x", "z", "y", "b", "t", "event", "g"].map(String::from).to_vec();
    encode_recordswith_inferred_schema(headers, rows).expect("encode the rows")
}

#[test]
fn a_restriction_that_the_solver_would_not_hold_is_refused() {
    init_parallelism();
    let data = data();
    for (formula, noise, what) in [
        ("y ~ s(x, shape=monotone_increasing)", Some("z"), "the shape of"),
        ("y ~ x", Some("s(z, shape=convex)"), "the shape of"),
        ("y ~ nonnegative(x)", Some("z"), "the coefficient bounds of"),
        ("y ~ bounded(x, min=0, max=1)", Some("z"), "the coefficient bounds of"),
        ("b ~ s(x, shape=monotone_increasing) + link(type=flexible(logit))", None, "the shape of"),
        ("Surv(t, event) ~ s(x, shape=monotone_increasing)", None, "the shape of"),
    ] {
        let config = FitConfig { noise_formula: noise.map(String::from), ..FitConfig::default() };
        let request = materialize(formula, &data, &config)
            .unwrap_or_else(|error| panic!("{formula}: {error}"))
            .request;
        let Err(refusal) = fit_model(request) else {
            panic!("{formula} was fitted without its restriction");
        };
        let refusal = refusal.to_string();
        assert!(refusal.contains("cannot hold") && refusal.contains(what), "{formula}: {refusal}");
    }

    let config = FitConfig::default();
    let request = MultinomialFitRequest::new(&data, "g ~ nonnegative(x)", &config);
    let Err(refusal) = fit_penalized_multinomial_formula(&request) else {
        panic!("a multinomial model was fitted without its restriction");
    };
    assert!(refusal.to_string().contains("cannot hold the coefficient bounds of"), "{refusal}");
}
