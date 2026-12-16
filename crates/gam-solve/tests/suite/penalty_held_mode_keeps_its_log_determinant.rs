//! The assembled Hessian resolves a mode only above the rounding of its largest eigenvalue. Left
//! out, a mode `σ` moves the criterion by `½·|ln σ|`. That happens at both ends of the smoothing
//! parameter, and at both ends the criterion has a closed form to compare with.

use gam_problem::LikelihoodSpec;
use gam_solve::estimate::{
    ExternalOptimOptions, evaluate_externalcost, evaluate_externalgradient,
};
use gam_terms::smooth::BlockwisePenalty;
use ndarray::{Array1, Array2, array};

const ROWS: usize = 60;

/// The criterion and its gradient at each `rho`, for one penalty of rank 1 on three columns.
fn criterion(design: &Array2<f64>, penalty: Array2<f64>, rhos: &[f64]) -> Vec<(f64, f64)> {
    let y = Array1::from_shape_fn(ROWS, |row| {
        let t = (row as f64 + 0.5) / ROWS as f64;
        1.0 + 2.0 * (std::f64::consts::PI * t).cos() + 0.3 * (40.0 * t).sin()
    });
    let options = ExternalOptimOptions {
        family: LikelihoodSpec::gaussian_identity(),
        latent_cloglog: None,
        mixture_link: None,
        optimize_mixture: false,
        sas_link: None,
        optimize_sas: false,
        compute_inference: false,
        skip_rho_posterior_inference: true,
        max_iter: 200,
        tol: 1e-9,
        nullspace_dims: vec![2],
        linear_constraints: None,
        firth_bias_reduction: None,
        rho_prior: Default::default(),
        persistent_warm_start_store: None,
    };
    let (weights, offset) = (Array1::ones(ROWS), Array1::zeros(ROWS));
    let penalties = [BlockwisePenalty::new(0..3, penalty)];
    rhos.iter()
        .map(|&rho| {
            let rho = array![rho];
            let value = evaluate_externalcost(
                y.view(), weights.view(), design.clone(), offset.view(), &penalties, &options, &rho,
            )
            .expect("the criterion exists at every finite smoothing parameter");
            let gradient = evaluate_externalgradient(
                y.view(), weights.view(), design.clone(), offset.view(), &penalties, &options, &rho,
            )
            .expect("and so does its gradient");
            (value, gradient[0])
        })
        .collect()
}

fn assert_level(rhos: &[f64], values: &[(f64, f64)], tolerance: f64) {
    for (rho, (value, gradient)) in rhos.iter().zip(values) {
        let moved = value - values[0].0;
        assert!(
            moved.abs() < tolerance && gradient.abs() < tolerance,
            "ln lambda {rho}: the criterion moves by {moved:.3e}, its gradient is {gradient:.3e}"
        );
    }
}

/// The intercept and one cosine, and a third column.
fn columns(third: impl Fn(f64) -> f64) -> Array2<f64> {
    Array2::from_shape_fn((ROWS, 3), |(row, column)| {
        let t = (row as f64 + 0.5) / ROWS as f64;
        [1.0, (std::f64::consts::PI * t).cos(), third(t)][column]
    })
}

/// The data say nothing about one direction, so its penalty alone holds it: `σ = λ·s`. Then
/// `½·ln|H| − ½·ln|S_λ|₊` does not depend on `λ`, and neither does the criterion.
#[test]
fn a_mode_only_the_penalty_holds_leaves_the_criterion_flat_in_lambda() {
    // An orthogonal chart in which no coefficient is the silent direction.
    let (a, b) = (1.0 / 3.0, 2.0 / 3.0);
    let chart = array![[a, b, b], [b, a, -b], [b, -b, a]];
    let design = columns(|_| 0.0).dot(&chart);
    let silent = chart.row(2);
    let penalty = Array2::from_shape_fn((3, 3), |(i, j)| silent[i] * silent[j]);
    // From -32 on the mode lies below `p·ε·‖H‖₂`, about 4e-14.
    let rhos = [0.0, -10.0, -20.0, -28.0, -32.0, -34.0, -36.0];
    assert_level(&rhos, &criterion(&design, penalty, &rhos), 1e-6);
}

/// Towards an infinite smoothing parameter the penalized direction leaves the fit, and the
/// criterion levels off with an error of order `1/λ`. The two directions that the data hold keep
/// their eigenvalues, about 60 and 30, while `p·ε·‖H‖₂` grows with `λ` and passes them near 39.
#[test]
fn modes_the_data_hold_stay_in_the_criterion_as_lambda_grows() {
    let design = columns(|t| (2.0 * std::f64::consts::PI * t).cos());
    let penalty = array![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let rhos = [28.0, 34.0, 38.0, 40.0, 42.0, 44.0];
    assert_level(&rhos, &criterion(&design, penalty, &rhos), 1e-5);
}
