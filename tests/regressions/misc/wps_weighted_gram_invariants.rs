//! The matrices a fit keeps belong together: H F = XᵀWX for the penalized Hessian H and
//! the influence F, and tr F is the EDF. #1027 took the penalty from another basis and
//! made F symmetric, which gave a negative correction of the EDF; #2672 lost F when a
//! parametric column was rescaled.

use crate::common::{config, dataset, fit_standard, noisy_curve, spectrum};
use gam::inference::model_comparison::model_comparison_from_unified;
use gam::{StandardFitResult, init_parallelism};
use ndarray::{Array1, Array2};
use std::f64::consts::TAU;

/// Fits from wiggly to nearly linear, without and with a parametric column.
fn each_fit(check: impl Fn(&str, &[f64], &StandardFitResult)) {
    init_parallelism();
    let u: Vec<f64> = (0..300).map(|i| (i * 37 % 300) as f64 / 299.0).collect();
    for cycles in [2.4, 1.6, 0.5, 0.1] {
        for seed in [1, 2] {
            let [x, mut y] = noisy_curve(300, seed, 0.3, |x| (cycles * TAU * x).sin());
            y.iter_mut().zip(&u).for_each(|(y, u)| *y += 0.7 * u);
            let data = dataset(&[("x", &x), ("u", &u), ("y", &y)]);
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

/// Not knowing the smoothing parameters only adds degrees of freedom.
#[test]
fn rho_uncertainty_df_nonnegative_across_regimes() {
    each_fit(|what, y, fit| {
        let geometry = fit.fit.artifacts.pirls.as_ref().expect("the converged fit");
        let eta = Array1::from(geometry.final_eta.to_vec());
        let y = Array1::from(y.to_vec());
        let ones = Array1::ones(y.len());
        let compared =
            model_comparison_from_unified(&fit.fit, y.view(), eta.view(), ones.view(), None)
                .unwrap_or_else(|error| panic!("{what}: {error:?}"));
        let rounding = 1e-6 * compared.edf.conditional.max(1.0);
        let added = compared.edf.rho_uncertainty_df().expect("a corrected EDF");
        assert!(added >= -rounding, "{what}: the correction of the EDF is {added}");
        let (corrected, plain) = (compared.aic_corrected.expect("an AIC"), compared.aic_conditional);
        assert!(corrected >= plain - rounding, "{what}: AIC {corrected} corrected, {plain} plain");
    });
}
