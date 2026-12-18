#![cfg(test)]
//! What `curv(x, z, kappa=…, length_scale=…)` fixes, and in which models the rest can be searched.
//!
//! An explicit `kappa=` selects the geometry (`Sᵈ` for κ>0, `ℝᵈ` for κ=0, `Hᵈ` for κ<0), and the
//! design is built and kept at exactly that κ (gam#2152: every `kappa=` once ended at the same κ̂).
//! A free κ or range is profiled on the design `[1 | curv block]` alone, so its estimate describes
//! the fitted model only when that model is `y ~ curv(...)` (gam#3763).

use super::fit_from_formula;
use super::request::{FitConfig, FitResult};
use gam_data::EncodedDataset;
use gam_terms::smooth::SmoothBasisSpec;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Uniform};

/// The curvature after fitting `formula` and whether it was pinned, on a smooth surface over
/// `‖(x, z)‖² < 1/5`, which lies inside the charts of both signs up to |κ| = 5.
fn fitted_kappa(formula: &str) -> Result<(f64, bool), String> {
    let mut rng = StdRng::seed_from_u64(2152);
    let coordinate = Uniform::new(-0.3_f64, 0.3).unwrap();
    let rows = (0..400).map(|_| {
        let (x, z) = (coordinate.sample(&mut rng), coordinate.sample(&mut rng));
        [x, z, (4.0 * x).sin() * (4.0 * z).cos()]
    });
    let data = EncodedDataset::from_rows(["x", "z", "y"], rows);
    let config = FitConfig { family: Some("gaussian".to_string()), ..FitConfig::default() };
    let result = fit_from_formula(formula, &data, &config).map_err(|error| error.to_string())?;
    let FitResult::Standard(result) = result else {
        panic!("{formula}: expected a standard fit");
    };
    let SmoothBasisSpec::ConstantCurvature { spec, .. } = &result.resolvedspec.smooth_terms[0].basis
    else {
        panic!("{formula}: expected a constant-curvature term after the fit");
    };
    Ok((spec.kappa, spec.kappa_fixed))
}

#[test]
fn a_given_curvature_is_kept_and_a_free_one_is_searched_2152() {
    for kappa in [3.0, -3.0, 0.0] {
        let formula = format!("y ~ curv(x, z, kappa={kappa}, centers=20)");
        let (fitted, pinned) = fitted_kappa(&formula).expect(&formula);
        assert!(pinned && (fitted - kappa).abs() < 1e-9, "{formula} ended at {fitted}");
    }
    let (_, pinned) = fitted_kappa("y ~ curv(x, z, centers=20)").expect("a free curvature");
    assert!(!pinned, "without kappa= the curvature is estimated");
    // 1 + κ‖x‖² > 0 fails for the far rows, so a design at κ = −50 cannot exist.
    assert!(fitted_kappa("y ~ curv(x, z, kappa=-50, centers=20)").is_err());
}

#[test]
fn a_larger_model_needs_the_whole_geometry_given_3763() {
    for formula in [
        "y ~ x + curv(x, z, centers=20)",
        "y ~ x + curv(x, z, kappa=1, centers=20)",
    ] {
        let refusal = fitted_kappa(formula).expect_err(formula);
        assert!(refusal.contains("exactly `y ~ curv(...)`"), "{formula}: {refusal}");
    }
    fitted_kappa("y ~ x + curv(x, z, kappa=1, length_scale=1, centers=20)")
        .expect("a geometry with nothing to search");
}
