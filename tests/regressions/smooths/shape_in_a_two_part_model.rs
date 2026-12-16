//! A shape holds in a model that also fits the noise, where the coupled Newton
//! solve meets it as general inequality rows.

use csv::StringRecord;
use gam::solver::estimate::BlockRole;
use gam::{
    FitConfig, FitResult, encode_recordswith_inferred_schema, fit_model, init_parallelism,
    materialize,
};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal};
use std::f64::consts::PI;

#[test]
fn a_binding_shape_holds_beside_a_noise_formula() {
    init_parallelism();
    // The mean rises to x = 1/2 and falls again, so the shape binds on the right half.
    let n = 400;
    let mut rng = StdRng::seed_from_u64(11);
    let mean = |i: usize| (PI * i as f64 / (n - 1) as f64).sin();
    let rows = (0..n)
        .map(|i| {
            let x = i as f64 / (n - 1) as f64;
            let z: f64 = StandardNormal.sample(&mut rng);
            StringRecord::from(vec![x.to_string(), (mean(i) + 0.05 * (1.0 + x) * z).to_string()])
        })
        .collect();
    let headers = ["x", "y"].map(String::from).to_vec();
    let data = encode_recordswith_inferred_schema(headers, rows).expect("encode");
    let config = FitConfig { noise_formula: Some("x".to_string()), ..FitConfig::default() };
    let formula = "y ~ s(x, k=12, shape=monotone_increasing)";
    let request = materialize(formula, &data, &config).expect("materialize").request;
    let FitResult::GaussianLocationScale(fit) = fit_model(request).expect("the fit certifies")
    else {
        panic!("a noise formula makes a location-scale fit");
    };
    let block = fit.fit.fit.block_by_role(BlockRole::Location).expect("the mean's block");
    let curve = fit.fit.mean_design.design.to_dense().dot(&block.beta);
    eprintln!(
        "two-part shape: {} outer steps, {} inner cycles, curve {:.4} {:.4} {:.4} {:.4} {:.4}",
        fit.fit.fit.outer_iterations,
        fit.fit.fit.inner_cycles,
        curve[0],
        curve[n / 4],
        curve[n / 2],
        curve[3 * n / 4],
        curve[n - 1],
    );
    for (i, step) in curve.as_slice().expect("contiguous").windows(2).enumerate() {
        assert!(step[1] - step[0] >= -1e-6, "the mean falls by {:.2e} at row {i}", step[0] - step[1]);
    }
    let gap = (0..n / 4).map(|i| (curve[i] - mean(i)).abs()).fold(0.0, f64::max);
    assert!(gap < 0.15, "the rising part is off by {gap:.3}");
    assert!(curve[n - 1] > 0.4, "the plateau is at {:.3}", curve[n - 1]);
}
