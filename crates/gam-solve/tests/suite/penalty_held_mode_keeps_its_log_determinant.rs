//! A direction the data say nothing about is held by its penalty alone: `σ = λ·s`. Then
//! `½·ln|H| − ½·ln|S_λ|₊` does not depend on `λ`, and neither does the criterion. Once `λ·s`
//! falls below the rounding of the largest eigenvalue, the assembled Hessian cannot tell that
//! mode from zero. Leaving it out raises the criterion by `½·|ln(λ·s)|`.

use gam_problem::LikelihoodSpec;
use gam_solve::estimate::{
    ExternalOptimOptions, evaluate_externalcost, evaluate_externalgradient,
};
use gam_terms::smooth::BlockwisePenalty;
use ndarray::{Array1, Array2, array};

const ROWS: usize = 60;

#[test]
fn a_mode_only_the_penalty_holds_leaves_the_criterion_flat_in_lambda() {
    let columns = Array2::from_shape_fn((ROWS, 3), |(row, column)| {
        let t = (row as f64 + 0.5) / ROWS as f64;
        [1.0, (std::f64::consts::PI * t).cos(), 0.0][column]
    });
    // An orthogonal chart in which no coefficient is the silent direction.
    let (a, b) = (1.0 / 3.0, 2.0 / 3.0);
    let chart = array![[a, b, b], [b, a, -b], [b, -b, a]];
    let design = columns.dot(&chart);
    let silent = chart.row(2);
    let penalty = Array2::from_shape_fn((3, 3), |(i, j)| silent[i] * silent[j]);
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
    let at = |rho: f64| {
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
    };
    let (reference, _) = at(0.0);
    // From -32 on the mode lies below `p·ε·‖H‖₂`, about 4e-14.
    for rho in [-10.0, -20.0, -28.0, -32.0, -34.0, -36.0] {
        let (value, gradient) = at(rho);
        assert!(
            (value - reference).abs() < 1e-6 && gradient.abs() < 1e-6,
            "ln lambda {rho}: the criterion moves by {:.3e}, its gradient is {gradient:.3e}",
            value - reference
        );
    }
}
