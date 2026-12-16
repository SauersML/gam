//! Head-to-head: the two Duchon spectral powers, reachable through ONE gam
//! construction, on identical 2-D data.
//!
//! The non-periodic Euclidean Duchon kernel exponent is `2(p + s) − d`, where
//! `p` is the polynomial (null-space) order and `s` is the Duchon spectral
//! power. With an affine null space (`p = 2`) in `d = 2`:
//!   * `s = 0`        → exponent 2 → `r²·log r`  (the integer-order Duchon
//!                       kernel, equal to the classic thin-plate kernel)
//!   * `s = (d−1)/2`  → exponent 3 → `r³`        (the fractional cubic, gam's
//!                       magic default)
//!
//! These are NOT two different bases — they are the SAME Duchon construction at
//! two values of `s`. `s = ½` is gam's default `duchon(x, z, k)`; `s = 0` is the
//! explicit `duchon(x, z, k, power=0)`. This test exercises BOTH and asserts:
//!   (1) each recovers the known surface;
//!   (2) `power=0` is genuinely REACHABLE — it produces a fit demonstrably
//!       different from the `r³` default (if `power=0` were silently swallowed
//!       back to the cubic default, the two gam fits would be identical).
//! The comparison with mgcv is in tests/quality/quality_mgcv_smooths.py.

use gam::matrix::LinearOperator;
use gam::smooth::build_term_collection_design;
use gam::test_support::reference::{relative_l2, rmse};
use gam::{
    FitConfig, FitResult, encode_recordswith_inferred_schema, fit_from_formula, init_parallelism,
};
use ndarray::Array2;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal, Uniform};

/// Known smooth 2-D surface: a sum of two Gaussian bumps over the unit square.
fn truth_surface(x: f64, z: f64) -> f64 {
    let bump = |cx: f64, cz: f64, s: f64, a: f64| {
        let d2 = (x - cx).powi(2) + (z - cz).powi(2);
        a * (-d2 / (2.0 * s * s)).exp()
    };
    bump(0.3, 0.3, 0.18, 1.0) + bump(0.7, 0.65, 0.22, 0.8)
}

/// Fit `formula` with gam (gaussian, REML default) and return fitted values on
/// the supplied test grid via the frozen spec (identity link ⇒ design·β = mean).
fn gam_fit_on_grid(
    formula: &str,
    ds: &gam::data::EncodedDataset,
    x_idx: usize,
    z_idx: usize,
    gx: &[f64],
    gz: &[f64],
) -> Vec<f64> {
    let cfg = FitConfig {
        family: Some("gaussian".to_string()),
        ..FitConfig::default()
    };
    let result =
        fit_from_formula(formula, ds, &cfg).unwrap_or_else(|e| panic!("gam fit '{formula}': {e}"));
    let FitResult::Standard(fit) = result else {
        panic!("expected a standard GAM fit for '{formula}'");
    };
    let m = gx.len();
    let mut grid = Array2::<f64>::zeros((m, ds.headers.len()));
    for i in 0..m {
        grid[[i, x_idx]] = gx[i];
        grid[[i, z_idx]] = gz[i];
    }
    let design = build_term_collection_design(grid.view(), &fit.resolvedspec)
        .unwrap_or_else(|e| panic!("rebuild design for '{formula}': {e}"));
    design.design.apply(&fit.fit.beta).to_vec()
}

#[test]
fn duchon_s0_thinplate_and_cubic_are_both_reachable_and_recover() {
    init_parallelism();

    // ---- synthetic data: (x, z) ~ U[0,1]^2, y = f(x,z) + N(0, 0.10), n=400 ----
    let n = 400usize;
    let mut rng = StdRng::seed_from_u64(20260531);
    let u = Uniform::new(0.0_f64, 1.0).expect("uniform [0,1]");
    let noise = Normal::new(0.0, 0.10).expect("normal");
    let (mut x, mut z, mut y) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..n {
        let xi = u.sample(&mut rng);
        let zi = u.sample(&mut rng);
        x.push(xi);
        z.push(zi);
        y.push(truth_surface(xi, zi) + noise.sample(&mut rng));
    }

    let headers = ["x", "z", "y"].into_iter().map(String::from).collect();
    let rows = (0..n)
        .map(|i| {
            csv::StringRecord::from(vec![x[i].to_string(), z[i].to_string(), y[i].to_string()])
        })
        .collect();
    let ds = encode_recordswith_inferred_schema(headers, rows).expect("encode 2d dataset");
    let col = ds.column_map();
    let (x_idx, z_idx) = (col["x"], col["z"]);

    // ---- dense interior test grid on [0.05, 0.95]^2 ------------------------
    let g = 25usize;
    let coord = |i: usize| 0.05 + 0.90 * i as f64 / (g as f64 - 1.0);
    let (mut gx, mut gz, mut y_truth) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..g {
        for j in 0..g {
            let (xi, zi) = (coord(i), coord(j));
            gx.push(xi);
            gz.push(zi);
            y_truth.push(truth_surface(xi, zi));
        }
    }
    let m = gx.len();

    // ---- gam: BOTH Duchon spectral powers through one construction ---------
    // Default (no power) is the magic cubic s=(d-1)/2 → r³; explicit power=0 is
    // the integer-order Duchon kernel s=0 → r²·log r (the thin-plate kernel).
    let gam_cubic = gam_fit_on_grid("y ~ duchon(x, z, k=49)", &ds, x_idx, z_idx, &gx, &gz);
    let gam_thinplate = gam_fit_on_grid(
        "y ~ duchon(x, z, k=49, power=0)",
        &ds,
        x_idx,
        z_idx,
        &gx,
        &gz,
    );

    let rmse_cubic = rmse(&gam_cubic, &y_truth);
    let rmse_thinplate = rmse(&gam_thinplate, &y_truth);
    // How different are the two gam fits from each other (reachability proof)?
    let rel_cubic_vs_thinplate = relative_l2(&gam_cubic, &gam_thinplate);

    // (1) Both Duchon spectral powers recover the surface (non-degeneracy +
    //     denoising; a constant predictor scores ≈ 0.5).
    assert!(
        rmse_cubic < 0.15,
        "gam cubic (r³) failed to recover the surface: rmse={rmse_cubic:.4}"
    );
    assert!(
        rmse_thinplate < 0.15,
        "gam thin-plate (r²·log r, power=0) failed to recover the surface: rmse={rmse_thinplate:.4}"
    );

    // (2) power=0 is genuinely REACHABLE: the s=0 fit is demonstrably different
    //     from the r³ default. If power=0 were swallowed back to the cubic
    //     default (the bug this guards), the two fits would be identical and
    //     this relative difference would be ~0.
    assert!(
        rel_cubic_vs_thinplate > 1e-3,
        "power=0 produced the SAME fit as the r³ default (rel_l2={rel_cubic_vs_thinplate:.2e}): \
         the s=0 thin-plate Duchon kernel is not reachable — power=0 is being swallowed."
    );
}
