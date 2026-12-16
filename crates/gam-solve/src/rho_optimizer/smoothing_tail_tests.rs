//! The criterion here is the exact negative log evidence of independent ridge
//! coefficients: `z_j ~ N(0, 1 + 1/λ_j)`, so with `u = e^{−ρ}`
//! `V = ½ Σ [ln(1 + u_j) + z_j²/(1 + u_j)]`. For `z_j² > 1` it has one minimum,
//! at `ρ_j = −ln(z_j² − 1)`, and rises from there to its `λ → ∞` limit. For
//! `z_j² < 1` it falls to that limit.

use super::*;
use crate::rho_optimizer::{
    DeclaredHessianForm, Derivative, EfsEval, HessianSource, HessianValue, OuterConfig, OuterEval,
    OuterPlan, OuterProblem, OuterProblemSize, OuterResult, Solver, certify_outer_optimality,
};
use ndarray::array;

const ROWS: usize = 300;
/// `1/(2n)`, the resolution the outer search holds the criterion to.
const RESOLUTION: f64 = 1.0 / (2.0 * ROWS as f64);

fn value(squares: &Array1<f64>, rho: &Array1<f64>) -> f64 {
    squares
        .iter()
        .zip(rho)
        .map(|(&square, &r)| {
            let u = (-r).exp();
            0.5 * (u.ln_1p() + square / (1.0 + u))
        })
        .sum()
}

fn derivatives(squares: &Array1<f64>, rho: &Array1<f64>) -> (Array1<f64>, Array2<f64>) {
    let mut gradient = Array1::zeros(rho.len());
    let mut hessian = Array2::zeros((rho.len(), rho.len()));
    for (j, (&square, &r)) in squares.iter().zip(rho).enumerate() {
        let u = (-r).exp();
        let v = 1.0 + u;
        gradient[j] = 0.5 * u * (square / (v * v) - 1.0 / v);
        hessian[[j, j]] = 0.5 * u * (1.0 / (v * v) - square * (1.0 - u) / (v * v * v));
    }
    (gradient, hessian)
}

/// Two parameters start far out on tails that fall inward. One e-fold gains less
/// than the resolution on either, and both walks have to be made: the point
/// returned is near both minima, not one of them.
#[test]
fn every_inward_tail_is_walked_to_its_basin() {
    let squares = array![80.0, 30.0];
    let rho = array![10.6, 10.2];
    let (gradient, hessian) = derivatives(&squares, &rho);
    let tails = inward_tail_coordinates(OuterThetaLayout::new(2, 0), &[], &gradient, &hessian);
    assert_eq!(tails, vec![0, 1]);
    for j in 0..2 {
        assert!(0.5 * hessian[[j, j]].abs() < RESOLUTION, "the fixture must sit on the shelf");
        assert!((hessian[[j, j]] / gradient[j] + 1.0).abs() < 1e-2, "the tail law");
    }
    let start = value(&squares, &rho);
    let mut evaluations = 0;
    let lower = Array1::from_elem(2, -30.0);
    let point =
        descend_inward_tails(&rho, &gradient, &tails, &lower, start, RESOLUTION, |trial| {
            evaluations += 1;
            Ok(value(&squares, trial))
        })
        .expect("both tails descend");
    let minimum = squares.mapv(|square: f64| -(square - 1.0).ln());
    let left = value(&squares, &point) - value(&squares, &minimum);
    assert!(
        left < 0.2 * (start - value(&squares, &minimum)),
        "the walk stopped at {point} with {left} of the decrease left"
    );
    assert!(evaluations <= 14, "{evaluations} evaluations for two tails");
}

/// A parameter whose optimum is `λ = ∞` has an outward slope and positive
/// curvature, so it is never walked; nor is one on a rail, nor a coordinate that
/// is not a log smoothing parameter.
#[test]
fn only_free_smoothing_parameters_with_an_inward_tail_are_walked() {
    let squares = array![0.5, 80.0];
    let (gradient, hessian) = derivatives(&squares, &array![9.0, 10.6]);
    let layout = OuterThetaLayout::new(2, 0);
    assert_eq!(inward_tail_coordinates(layout, &[], &gradient, &hessian), vec![1]);
    assert!(inward_tail_coordinates(layout, &[1], &gradient, &hessian).is_empty());
    let psi = OuterThetaLayout::new(2, 1);
    assert!(inward_tail_coordinates(psi, &[], &gradient, &hessian).is_empty());
}

/// Derivatives that look like a tail are not evidence of one: where the
/// criterion does not fall at the predicted step, the point stands after that
/// one evaluation. A refused trial counts the same.
#[test]
fn a_tail_the_criterion_does_not_confirm_moves_nothing() {
    let rho = array![5.0];
    let gradient = array![1.0e-3];
    let lower = array![-30.0];
    for refused in [false, true] {
        let mut evaluations = 0;
        let point = descend_inward_tails(&rho, &gradient, &[0], &lower, 1.0, RESOLUTION, |_| {
            evaluations += 1;
            if refused {
                Err(EstimationError::InvalidInput("refused trial".to_string()))
            } else {
                Ok(1.0 - 0.5 * RESOLUTION)
            }
        });
        assert_eq!((point, evaluations), (None, 1));
    }
}

/// The certificate refuses a point on an inward tail and publishes where the
/// search has to go on, instead of calling the point a minimum because one
/// e-fold gains less than the criterion resolves.
#[test]
fn the_certificate_refuses_the_shelf_and_reseeds_beyond_it() {
    let squares = array![80.0];
    let shelf = array![10.6];
    let eval = {
        let squares = squares.clone();
        move |_: &mut (), rho: &Array1<f64>| {
            let (gradient, hessian) = derivatives(&squares, rho);
            Ok(OuterEval {
                cost: value(&squares, rho),
                gradient,
                hessian: HessianValue::Dense(hessian),
                inner_beta_hint: None,
            })
        }
    };
    let cost = {
        let squares = squares.clone();
        move |_: &mut (), rho: &Array1<f64>| Ok(value(&squares, rho))
    };
    let mut obj = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Dense)
        .build_objective(
            (),
            cost,
            eval,
            None::<fn(&mut ())>,
            None::<fn(&mut (), &Array1<f64>) -> Result<EfsEval, EstimationError>>,
        );
    let config = OuterConfig {
        problem_size: OuterProblemSize {
            n_obs: Some(ROWS),
            p_coefficients: Some(1),
            information_count: None,
        },
        ..OuterConfig::default()
    };
    let plan = OuterPlan { solver: Solver::Bfgs, hessian_source: HessianSource::BfgsApprox };
    let mut result = OuterResult::new(shelf.clone(), 0.0, 1, true, plan);
    let outcome = certify_outer_optimality(&mut obj, &config, "smoothing tail", &mut result);
    assert!(outcome.is_err(), "a point on an inward tail was certified: {outcome:?}");
    let reseed = result.saddle_escape_reseed.expect("the refusal publishes a restart");
    assert!(
        value(&squares, &reseed) < value(&squares, &shelf) - 30.0,
        "the restart {reseed} is still on the shelf"
    );
}
