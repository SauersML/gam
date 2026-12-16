//! Rows of weight zero once counted in the residual degrees of freedom (#584). A formula
//! fit drops them first, so this calls the solver itself.

use gam::estimate::{FitOptions, UnifiedFitResult, fit_gamwith_heuristic_log_lambdas};
use gam::smooth::BlockwisePenalty;
use gam::types::{InverseLink, LikelihoodSpec, ResponseFamily, StandardLink};
use ndarray::{Array1, Array2};
use std::f64::consts::TAU;

const ROWS: usize = 200;

/// Fit the 200 rows, and `more` of them again with weight zero and a far response.
fn fit(more: usize) -> UnifiedFitResult {
    let options = FitOptions {
        resource_policy: gam_runtime::resource::ResourcePolicy::default_library(),
        latent_cloglog: None,
        mixture_link: None,
        optimize_mixture: false,
        sas_link: None,
        optimize_sas: false,
        compute_inference: true,
        skip_rho_posterior_inference: false,
        max_iter: 120,
        tol: 1e-10,
        nullspace_dims: vec![0],
        linear_constraints: None,
        firth_bias_reduction: false,
        rho_prior: Default::default(),
        persistent_warm_start_store: None,
    };
    let n = ROWS + more;
    let at = |i: usize| (i % ROWS) as f64 / (ROWS - 1) as f64;
    let x = Array2::from_shape_fn((n, 8), |(i, j)| match j {
        0..3 => at(i).powi(j as i32),
        3 | 5 | 7 => ((j / 2) as f64 * TAU * at(i)).sin(),
        _ => ((j / 2 - 1) as f64 * TAU * at(i)).cos(),
    });
    let y = Array1::from_shape_fn(n, |i| {
        let mean = (TAU * at(i)).sin() + 0.5 * at(i);
        if i < ROWS { mean + 0.3 * (i as f64 * 2.399_963).sin() } else { 50.0 }
    });
    let weights = Array1::from_shape_fn(n, |i| if i < ROWS { 1.0 } else { 0.0 });
    let mut ridge = Array2::eye(8);
    ridge[[0, 0]] = 0.0;
    fit_gamwith_heuristic_log_lambdas(
        x,
        y.view(),
        weights.view(),
        Array1::zeros(n).view(),
        &[BlockwisePenalty::new(0..8, ridge)],
        None,
        LikelihoodSpec::new(
            ResponseFamily::Gaussian,
            InverseLink::Standard(StandardLink::Identity),
        ),
        &options,
    )
    .expect("a fit")
}

#[test]
fn zero_weight_rows_are_equivalent_to_absent_rows() {
    let numbers = |fit: &UnifiedFitResult| {
        let edf = fit.edf_total().expect("an edf");
        let dispersion = fit.dispersion().expect("a dispersion").phi();
        let variances = fit.beta_covariance().expect("a covariance").diag().to_vec();
        [vec![fit.lambdas[0], edf, dispersion], fit.beta.to_vec(), variances].concat()
    };
    let (absent, present) = (numbers(&fit(0)), numbers(&fit(ROWS)));
    assert_eq!(absent.len(), 19);
    for (i, (found, wanted)) in present.iter().zip(&absent).enumerate() {
        let gap = (found - wanted).abs();
        assert!(gap < 1e-7 * wanted.abs().max(1e-3), "number {i} is {found}, not {wanted}");
    }
}
