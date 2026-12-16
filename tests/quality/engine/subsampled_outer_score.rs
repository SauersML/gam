//! Selecting the smoothness on half of the rows, each weighted by the inverse of
//! its chance to be drawn, gives nearly the fit that all rows give.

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
fn half_of_the_rows_select_nearly_the_same_fit() {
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
    assert!((criterion - half_criterion).abs() < 0.01 * criterion.abs().max(1.0));
    assert_eq!(edf.len(), half_edf.len());
    for (all, half) in edf.iter().zip(&half_edf) {
        assert!((all - half).abs() < 0.5, "edf {all} and {half}");
    }
    let norm = |v: &Array1<f64>| v.dot(v).sqrt();
    let change = norm(&(&beta - &half_beta)) / (1.0 + norm(&beta));
    assert!(change > 0.0, "the subsample had no effect");
    assert!(change < 0.05, "the coefficients change by {change:.3}");
}
