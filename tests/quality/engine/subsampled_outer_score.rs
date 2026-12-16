//! A location-scale fit scores the coefficients on every row, also when a row
//! subsample is installed for the outer derivatives. A line search on the sampled
//! rows against an objective on all of them rejects every step, and the fit fails.

use csv::StringRecord;
use gam::{
    FitConfig, FitRequest, FitResult, encode_recordswith_inferred_schema, fit_model,
    init_parallelism, materialize,
};
use gam_problem::outer_subsample::OuterScoreSubsample;
use ndarray::Array1;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::index::sample;
use rand_distr::{Distribution, StandardNormal, Uniform};
use std::f64::consts::TAU;
use std::sync::Arc;

/// Criterion, effective degrees of freedom per block, and coefficients.
fn fit(
    data: &gam::data::EncodedDataset,
    subsample: Option<OuterScoreSubsample>,
) -> (f64, Vec<f64>, Array1<f64>) {
    let config = FitConfig {
        family: Some("gaussian".to_string()),
        noise_formula: Some("1".to_string()),
        ..FitConfig::default()
    };
    let mut model = materialize("y ~ s(x, k=10)", data, &config).expect("the model builds");
    let FitRequest::GaussianLocationScale(request) = &mut model.request else {
        panic!("not a location-scale model")
    };
    request.options.outer_score_subsample = subsample.map(Arc::new);
    let FitResult::GaussianLocationScale(fit) = fit_model(model.request).expect("the fit") else {
        panic!("not a location-scale fit")
    };
    let fit = &fit.fit.fit;
    let inference = fit.inference.as_ref().expect("the fit reports inference");
    (
        fit.reml_score().expect("the fit reports its criterion"),
        inference.edf_by_block.clone(),
        fit.beta.to_owned(),
    )
}

#[test]
fn a_subsample_for_outer_derivatives_leaves_the_coefficients_alone() {
    const N: usize = 2000;
    init_parallelism();
    let mut rng = StdRng::seed_from_u64(0x54A_E2E0_2026_5EED);
    let unit = Uniform::new(0.0, 1.0).expect("a valid range");
    let rows = (0..N)
        .map(|_| {
            let x: f64 = unit.sample(&mut rng);
            let noise: f64 = StandardNormal.sample(&mut rng);
            let y = (TAU * x).sin() + 0.4 * (3.0 * x).cos() + 0.3 * noise;
            StringRecord::from(vec![x.to_string(), y.to_string()])
        })
        .collect();
    let headers = ["x", "y"].map(String::from).to_vec();
    let data = encode_recordswith_inferred_schema(headers, rows).expect("the table encodes");
    let mut half = sample(&mut rng, N, N / 2).into_vec();
    half.sort_unstable();

    let (criterion, edf, beta) = fit(&data, None);
    let subsample = OuterScoreSubsample::from_uniform_inclusion_mask(half, N, 1);
    let (half_criterion, half_edf, half_beta) = fit(&data, Some(subsample));
    println!("criterion {criterion} and {half_criterion}, edf {edf:?} and {half_edf:?}");
    let same = |all: f64, half: f64| (all - half).abs() <= 1e-9 * all.abs().max(1.0);
    assert!(same(criterion, half_criterion));
    assert_eq!(edf.len(), half_edf.len());
    assert!(
        edf.iter()
            .zip(&half_edf)
            .all(|(all, half)| same(*all, *half))
    );
    assert!(
        beta
            .iter()
            .zip(&half_beta)
            .all(|(all, half)| same(*all, *half))
    );
}
