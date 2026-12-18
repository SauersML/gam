//! The matrices a fit keeps belong together: H F = XᵀWX for the penalized Hessian H and
//! the influence F, and tr F is the EDF. #1027 took the penalty from another basis and
//! made F symmetric, which gave a negative correction of the EDF; #2672 lost F when a
//! parametric column was rescaled.

use crate::common::{config, dataset, fit_standard, noisy_curve, spectrum};
use gam::data::EncodedDataset;
use gam::inference::model_comparison::{ModelComparison, model_comparison_from_unified};
use gam::{StandardFitResult, init_parallelism};
use ndarray::{Array1, Array2};
use std::f64::consts::TAU;

/// A curve in `x` and a line in `u`, which is written in `unit`s; also the response.
fn sample(cycles: f64, seed: u64, unit: f64) -> (EncodedDataset, Vec<f64>) {
    let u: Vec<f64> = (0..300).map(|i| (i * 37 % 300) as f64 / 299.0).collect();
    let [x, mut y] = noisy_curve(300, seed, 0.3, |x| (cycles * TAU * x).sin());
    y.iter_mut().zip(&u).for_each(|(y, u)| *y += 0.7 * u);
    let u: Vec<f64> = u.iter().map(|u| unit * u).collect();
    (dataset(&[("x", &x), ("u", &u), ("y", &y)]), y)
}

/// Fits from wiggly to nearly linear, without and with a parametric column.
fn each_fit(check: impl Fn(&str, &[f64], &StandardFitResult)) {
    init_parallelism();
    for cycles in [2.4, 1.6, 0.5, 0.1] {
        for seed in [1, 2] {
            let (data, y) = sample(cycles, seed, 1.0);
            for formula in ["y ~ s(x)", "y ~ u + s(x)"] {
                let fit = fit_standard(formula, &data, &config("gaussian"));
                check(&format!("`{formula}`, {cycles} cycles, seed {seed}"), &y, &fit);
            }
        }
    }
}

fn largest(matrix: &Array2<f64>) -> f64 {
    matrix.iter().fold(0.0, |a, v| a.max(v.abs()))
}

#[test]
fn penalized_hessian_times_influence_equals_weighted_gram() {
    each_fit(|what, _, fit| {
        let fit = &fit.fit;
        let hessian = fit.saved_frame_penalized_hessian().expect("a frame").expect("a Hessian");
        let gram = fit.saved_frame_weighted_gram().expect("a frame").expect("a Gram matrix");
        let gram = gram.into_owned();
        let influence =
            fit.coefficient_influence().unwrap_or_else(|| panic!("{what}: no influence"));
        let scale = largest(&gram).max(1.0);
        let gap = largest(&(hessian.dot(influence) - &gram));
        assert!(gap <= 1e-8 * scale, "{what}: H F misses the Gram matrix by {gap:e} of {scale:e}");
        let skew = largest(&(&gram - &gram.t()));
        assert!(skew <= 1e-9 * scale, "{what}: the Gram matrix is not symmetric, {skew:e}");
        let (least, _) = spectrum(&gram);
        assert!(least >= -1e-8 * scale, "{what}: the Gram matrix has the eigenvalue {least:e}");
        let (trace, edf) = (influence.diag().sum(), fit.edf_total().expect("an EDF"));
        assert!((trace - edf).abs() <= 1e-6 * edf.max(1.0), "{what}: tr F {trace}, EDF {edf}");
    });
}

/// The columns of a long kernel nearly repeat each other. Solved for with the Hessian, the diagonal of
/// F was rounding, and a `matern()` of one variable on 20,000 rows had an EDF of zero.
#[test]
fn nearly_dependent_columns_keep_their_degrees_of_freedom() {
    init_parallelism();
    for rows in [300, 20_000] {
        let [x, y] = noisy_curve(rows, 5, 0.3, |x| (6.0 * x).sin());
        let data = dataset(&[("x", &x), ("y", &y)]);
        let fit = fit_standard("y ~ matern(x)", &data, &config("gaussian")).fit;
        let influence = fit.coefficient_influence().expect("an influence");
        let (trace, edf) = (influence.diag().sum(), fit.edf_total().expect("an EDF"));
        assert!((trace - edf).abs() <= 1e-5 * edf, "{rows} rows: tr F {trace}, EDF {edf}");
        let squared = (influence * &influence.t()).sum();
        assert!(squared > 1.0 && squared <= edf * (1.0 + 1e-5), "{rows} rows: tr F² {squared}");
    }
}

#[track_caller]
fn compare(fit: &StandardFitResult, y: &[f64]) -> ModelComparison {
    let geometry = fit.fit.artifacts.pirls.as_ref().expect("the converged fit");
    let eta = Array1::from(geometry.final_eta.to_vec());
    let y = Array1::from(y.to_vec());
    let ones = Array1::ones(y.len());
    model_comparison_from_unified(&fit.fit, y.view(), eta.view(), ones.view(), None)
        .unwrap_or_else(|error| panic!("no comparison: {error:?}"))
}

/// A parametric column is centered and scaled for the fit. The correction stayed in the scaled
/// units, and 0.08 degrees of freedom became 7.4 for a column in units of 1000 (#2672).
#[test]
fn wps_rho_uncertainty_df_is_invariant_to_rescaling_a_parametric_column_2672() {
    for seed in 31..34 {
        let [one, other] = [1.0, 1000.0].map(|unit| {
            let (data, y) = sample(1.0, seed, unit);
            let edf = compare(&fit_standard("y ~ u + s(x)", &data, &config("gaussian")), &y).edf;
            [edf.conditional, edf.rho_uncertainty_df().expect("a corrected EDF")]
        });
        for (one, other) in one.into_iter().zip(other) {
            let gap = (one - other).abs();
            assert!(gap <= 1e-6 * one.abs().max(1.0), "seed {seed}: {one} became {other}");
        }
    }
}

/// Not knowing the smoothing parameters only adds degrees of freedom.
#[test]
fn rho_uncertainty_df_nonnegative_across_regimes() {
    each_fit(|what, y, fit| {
        let compared = compare(fit, y);
        let rounding = 1e-6 * compared.edf.conditional.max(1.0);
        let added = compared.edf.rho_uncertainty_df().expect("a corrected EDF");
        assert!(added >= -rounding, "{what}: the correction of the EDF is {added}");
        let corrected = compared.aic_corrected.expect("an AIC");
        let plain = compared.aic_conditional;
        assert!(corrected >= plain - rounding, "{what}: AIC {corrected} corrected, {plain} plain");
    });
}
