//! Regression: `duchon(x, periodic=true)` must fit through the formula DSL.
//!
//! The basis layer already had a wrapped-distance periodic Duchon basis. This
//! test locks in the full fit path, including REML smoothing selection, and
//! verifies that predictions agree across the periodic seam.

use crate::common::{config, dataset, eta_at, fit_standard};
use gam::init_parallelism;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal, Uniform};

const TAU: f64 = std::f64::consts::TAU;

fn make_periodic_dataset(n: usize, sigma: f64, seed: u64) -> gam::data::EncodedDataset {
    let mut rng = StdRng::seed_from_u64(seed);
    let u = Uniform::new(0.0, TAU).expect("uniform");
    let noise = Normal::new(0.0, sigma).expect("normal");
    let mut t: Vec<f64> = (0..n.saturating_sub(2))
        .map(|_| u.sample(&mut rng))
        .collect();
    t.push(0.0);
    t.push(TAU);
    t.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let y: Vec<f64> = t
        .iter()
        .map(|theta| 1.0 + 0.6 * theta.cos() + 0.3 * (2.0 * theta).sin() + noise.sample(&mut rng))
        .collect();
    dataset(&[("t", &t), ("y", &y)])
}

fn fit_predict(formula: &str, probes: &[f64]) -> Vec<f64> {
    init_parallelism();
    let data = make_periodic_dataset(240, 0.04, 11);
    let fit = fit_standard(formula, &data, &config("gaussian"));
    assert!(fit.fit.beta.iter().all(|v| v.is_finite()));
    eta_at(&fit, 2, &[(0, probes)])
}

#[test]
fn periodic_duchon_formula_fits_and_wraps_at_seam() {
    let probes = [0.0, 1.0e-6, TAU - 1.0e-6, TAU];
    for formula in &[
        "y ~ duchon(t, periodic=true, k=18)",
        "y ~ duchon(t, cyclic=true, k=18)",
    ] {
        let pred = fit_predict(formula, &probes);
        assert!(
            pred.iter().all(|v| v.is_finite()),
            "non-finite prediction for {formula}"
        );
        assert!(
            (pred[0] - pred[3]).abs() < 1.0e-2,
            "periodic Duchon seam mismatch for {formula}: f(0)={} f(2pi)={}",
            pred[0],
            pred[3]
        );
        assert!(
            (pred[1] - pred[2]).abs() < 0.05,
            "periodic Duchon near-seam predictions diverged for {formula}: left={} right={}",
            pred[1],
            pred[2]
        );
    }
}
