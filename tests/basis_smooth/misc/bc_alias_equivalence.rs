//! BC option aliases: `bc_left` / `left_bc` / `start_bc` (and the
//! corresponding right variants) should map to the same internal
//! enum value and produce identical fits.

use crate::common::{config, dataset, eta_at, fit_standard};
use gam::init_parallelism;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal, Uniform};

fn make_dataset() -> gam::data::EncodedDataset {
    let mut rng = StdRng::seed_from_u64(7);
    let u = Uniform::new(0.0_f64, 1.0).expect("uniform");
    let noise = Normal::new(0.0, 0.05).expect("normal");
    let mut x: Vec<f64> = (0..200).map(|_| u.sample(&mut rng)).collect();
    x.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let y: Vec<f64> = x
        .iter()
        .map(|t| (std::f64::consts::PI * t).sin() + noise.sample(&mut rng))
        .collect();
    dataset(&[("x", &x), ("y", &y)])
}

fn fit_predict(formula: &str) -> Vec<f64> {
    let data = make_dataset();
    let fit = fit_standard(formula, &data, &config("gaussian"));
    let probes: Vec<f64> = (0..20).map(|i| 0.05 + 0.9 * (i as f64) / 19.0).collect();
    eta_at(&fit, 2, &[(0, &probes)])
}

fn assert_equiv(reference: &str, alternatives: &[&str]) {
    let ref_pred = fit_predict(reference);
    for alt in alternatives {
        let pred = fit_predict(alt);
        let max_diff: f64 = ref_pred
            .iter()
            .zip(pred.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(
            max_diff < 1e-10,
            "alias `{alt}` differs from reference `{reference}`: max_diff={max_diff:.3e}",
        );
    }
    eprintln!("[bc-alias] equiv: `{reference}` ≡ {alternatives:?}");
}

#[test]
fn bc_left_aliases_equivalent() {
    init_parallelism();
    assert_equiv(
        "y ~ s(x, bc_left=clamped, k=10)",
        &[
            "y ~ s(x, left_bc=clamped, k=10)",
            "y ~ s(x, start_bc=clamped, k=10)",
        ],
    );
}

#[test]
fn bc_right_aliases_equivalent() {
    init_parallelism();
    assert_equiv(
        "y ~ s(x, bc_right=clamped, k=10)",
        &[
            "y ~ s(x, right_bc=clamped, k=10)",
            "y ~ s(x, end_bc=clamped, k=10)",
        ],
    );
}

#[test]
fn bc_global_vs_explicit_both_sides_equivalent() {
    init_parallelism();
    assert_equiv(
        "y ~ s(x, bc=anchored, k=10)",
        &[
            "y ~ s(x, bc_left=anchored, bc_right=anchored, k=10)",
            "y ~ s(x, start_bc=anchored, end_bc=anchored, k=10)",
        ],
    );
}
