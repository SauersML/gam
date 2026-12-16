//! #2369 repro: estimated-φ Beta cannot certify a stationary optimum, even for
//! a pure-parametric `y ~ x` with no smooth and no penalty.

use crate::common::{config, dataset};
use gam::test_support::rng::{Distributions, TestRng};
use gam::{FitResult, fit_from_formula, init_parallelism};

use gam_math::special::logistic;
fn make_dataset(n: usize, phi: f64, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut rng = TestRng::new(seed);
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let xi = 2.0 * rng.unit() - 1.0;
        let eta = (0.5 + 1.5 * xi).clamp(-2.5, 2.5);
        let mu = logistic(eta);
        let yi = rng.beta(mu * phi, (1.0 - mu) * phi).clamp(1e-6, 1.0 - 1e-6);
        x.push(xi);
        y.push(yi);
    }
    (y, x)
}

#[test]
fn beta_pure_parametric_certifies() {
    init_parallelism();
    let n = 800;
    let (y, x) = make_dataset(n, 8.0, 0);
    let ds = dataset(&[("y", &y), ("x", &x)]);

    let result = fit_from_formula("y ~ x", &ds, &config("beta"));
    match result {
        Ok(FitResult::Standard(fit)) => {
            let phi = fit.fit.likelihood_scale.fixed_phi();
            println!("y ~ x beta fit OK; phi = {phi:?}");
        }
        // `FitResult` does not implement `Debug`, so name the variant instead of
        // formatting it — this file did not compile at all before, which took the
        // whole `gam` integration-test target with it.
        Ok(_) => panic!("unexpected fit result variant: expected FitResult::Standard"),
        Err(e) => panic!("y ~ x beta fit FAILED: {e}"),
    }
}
