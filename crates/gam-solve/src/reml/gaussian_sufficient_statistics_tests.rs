//! The criterion of a Gaussian fit is a function of `XᵀWX`, `XᵀW(y − o)`, `(y − o)ᵀW(y − o)`, the
//! number of rows and the penalties. So once these are built, an evaluation for the search passes
//! over no rows, and whoever reads rows gets those of the same mode.

use super::reml_outer_engine::EvalMode;
use super::*;
use crate::estimate::criterion_fixture::CriterionFixture;
use crate::rho_optimizer::OuterEvalOrder;
use gam_problem::{InverseLink, LikelihoodSpec, ResponseFamily, StandardLink};
use gam_terms::smooth::BlockwisePenalty;
use ndarray::{Array1, Array2, Axis};

/// 400 rows with weights and an offset. An intercept and six bumps along each of two covariates,
/// under a second-difference penalty of their own.
fn two_smooths() -> CriterionFixture {
    const BUMPS: usize = 6;
    let n = 400;
    let covariates =
        |row: usize| [row as f64 + 0.5, ((row * 37) % n) as f64].map(|at| at / n as f64);
    let x = Array2::from_shape_fn((n, 1 + 2 * BUMPS), |(row, column)| {
        let Some(bump) = column.checked_sub(1) else { return 1.0 };
        let place = covariates(row)[bump / BUMPS] * (BUMPS as f64 - 1.0);
        (-(place - (bump % BUMPS) as f64).powi(2)).exp()
    });
    let offset = Array1::from_shape_fn(n, |row| 0.2 * (3.0 * covariates(row)[0]).cos());
    let y = Array1::from_shape_fn(n, |row| {
        let [first, second] = covariates(row);
        let wiggle = [0.07, -0.03, -0.05, 0.04, 0.01][row % 5];
        (std::f64::consts::TAU * first).sin() + 0.5 * second * second + offset[row] + wiggle
    });
    let bend = gam_test_support::coefficient_difference_penalty(BUMPS, 2);
    let penalties = [1..1 + BUMPS, 1 + BUMPS..1 + 2 * BUMPS]
        .map(|columns| (BlockwisePenalty::new(columns, bend.clone()), 2));
    let link = InverseLink::Standard(StandardLink::Identity);
    let likelihood = LikelihoodSpec::new(ResponseFamily::Gaussian, link);
    let mut fit = CriterionFixture::new(x, y, Vec::from(penalties), likelihood);
    fit.weights = Array1::from_shape_fn(n, |row| 0.5 + 0.4 * (row % 3) as f64);
    fit.offset = offset;
    fit
}

const POINTS: [[f64; 2]; 3] = [[-1.0, 2.0], [1.5, -0.5], [4.0, 3.0]];

/// A second intercept of twice the size adds no direction. It moves the criterion by the constant
/// `½ln(1 + 2²)` of the redundant coordinates, and neither its slope nor the strengths it picks.
#[test]
fn a_column_that_repeats_another_moves_the_criterion_by_a_constant() {
    let fit = two_smooths();
    let mut repeated = fit.clone();
    let twice = 2.0 * &fit.x.slice(s![.., ..1]);
    repeated.x = ndarray::concatenate![Axis(1), fit.x, twice];
    for rho in POINTS.map(Array1::from_iter) {
        let [plain, more] = [&fit, &repeated].map(|fit| {
            let order = OuterEvalOrder::ValueAndGradient;
            fit.state().compute_outer_eval_with_order(&rho, order).expect("the criterion")
        });
        assert_close("the value", more.cost - 0.5 * 5.0_f64.ln(), plain.cost);
        for (more, plain) in more.gradient.iter().zip(&plain.gradient) {
            assert_close("a slope", *more, *plain);
        }
    }
}

fn cached_rows(state: &RemlState<'_>, rho: &Array1<f64>) -> BundleRows {
    state
        .cache_manager
        .cached_eval_bundle(&state.rhokey_sanitized(rho))
        .expect("an outer evaluation leaves its bundle cached")
        .rows
}

fn assert_close(what: &str, got: f64, want: f64) {
    let gap = (got - want).abs();
    assert!(gap <= 1e-8 * want.abs().max(1.0), "{what}: {got:.15e} beside {want:.15e}");
}

/// The value alone, with the gradient and with the Hessian, each on a state of its own, against an
/// evaluation that finds the fitted rows of its point already there.
#[test]
fn outer_criterion_on_sufficient_statistics_matches_observed_rows() {
    let fit = two_smooths();
    for rho in POINTS.map(Array1::from_iter) {
        let order = OuterEvalOrder::ValueGradientHessian;
        let state = fit.state();
        assert_eq!(state.obtain_eval_bundle(&rho).expect("rows").rows, BundleRows::Observed);
        let want = state.compute_outer_eval_with_order(&rho, order).expect("from the rows");
        assert_eq!(cached_rows(&state, &rho), BundleRows::Observed);

        let states = [(); 3].map(|()| fit.state());
        let got = states[0].compute_outer_eval_with_order(&rho, order).expect("no rows");
        let value = states[1].compute_cost(&rho).expect("the value alone");
        let gradient = states[2].compute_gradient(&rho).expect("the gradient");
        for state in &states {
            assert_eq!(cached_rows(state, &rho), BundleRows::SufficientStatistics, "at {rho}");
        }
        assert_close("the value", got.cost, want.cost);
        assert_close("the value alone", value, want.cost);
        for k in 0..rho.len() {
            assert_close("a slope", got.gradient[k], want.gradient[k]);
            assert_close("a slope without a Hessian", gradient[k], want.gradient[k]);
        }
        let [got, want] = [got, want].map(|read| read.hessian.expect("a Hessian"));
        for (got, want) in got.iter().zip(&want) {
            assert_close("a curvature", *got, *want);
        }
    }
}

/// Requests at one ρ share one bundle and price one spectral operator, so `H`
/// is decomposed once however many orders are evaluated there.
#[test]
fn requests_at_one_rho_price_one_spectral_operator() {
    let fit = two_smooths();
    let state = fit.state();
    let rho = Array1::from(vec![0.5, 1.0]);
    let operator = |mode| {
        let bundle = state.obtain_outer_eval_bundle(&rho).expect("bundle");
        state
            .build_assembly(&rho, &bundle, mode, false)
            .expect("assembly")
            .solution
            .hessian_op
    };
    let value = operator(EvalMode::ValueOnly);
    let derivatives = operator(EvalMode::ValueGradientHessian);
    assert!(std::ptr::addr_eq(Arc::as_ptr(&value), Arc::as_ptr(&derivatives)));
}

/// Whoever reads rows after the search was there gets the linear predictor of the same mode.
#[test]
fn row_consumer_after_sufficient_statistic_eval_receives_fitted_rows() {
    let fit = two_smooths();
    let rho = Array1::from(vec![0.5, 1.0]);
    let state = fit.state();
    let without = state.obtain_outer_eval_bundle(&rho).expect("the search's bundle");
    assert_eq!(without.rows, BundleRows::SufficientStatistics);
    let with = state.obtain_eval_bundle(&rho).expect("a bundle with rows");
    assert_eq!(with.rows, BundleRows::Observed);

    let assert_same = |what: &str, got: &Array1<f64>, want: &Array1<f64>| {
        let largest = want.iter().fold(1.0_f64, |most, value| most.max(value.abs()));
        let gap = (got - want).iter().fold(0.0_f64, |most, value| most.max(value.abs()));
        assert!(gap <= 1e-9 * largest, "{what} is off by {gap:e}");
    };
    let [without, with] = [&without.pirls_result, &with.pirls_result];
    let mode = &with.beta_transformed.0;
    assert_same("the mode", &without.beta_transformed.0, mode);
    assert_close("deviance", without.deviance, with.deviance);
    let predictor = fit.x.dot(&with.reparam_result.qs.dot(mode)) + &fit.offset;
    assert_same("the predictor", &with.final_eta.to_owned(), &predictor);
}

/// A smooth for each of six levels gives a design that is stored sparse, whose Hessian is sparse
/// enough to solve for the mode and too full for the criterion. The criterion factors the rows, and
/// that is the same factorization at every strength.
#[test]
fn the_rows_behind_a_sparse_solve_are_factored_once() {
    const LEVELS: usize = 6;
    let both = two_smooths();
    let bumps = both.x.ncols() / 2;
    let x = Array2::from_shape_fn((both.x.nrows(), 1 + LEVELS * bumps), |(row, column)| {
        match column.checked_sub(1) {
            None => 1.0,
            Some(at) if row % LEVELS == at / bumps => both.x[[row, 1 + at % bumps]],
            Some(_) => 0.0,
        }
    });
    let bend = gam_test_support::coefficient_difference_penalty(bumps, 2);
    let penalties = (0..LEVELS)
        .map(|level| 1 + level * bumps..1 + (level + 1) * bumps)
        .map(|columns| (BlockwisePenalty::new(columns, bend.clone()), 2))
        .collect();
    let link = InverseLink::Standard(StandardLink::Identity);
    let likelihood = LikelihoodSpec::new(ResponseFamily::Gaussian, link);
    let mut dense = CriterionFixture::new(x, both.y.clone(), penalties, likelihood);
    (dense.weights, dense.offset) = (both.weights.clone(), both.offset.clone());
    let fit = CriterionFixture { sparse: true, ..dense.clone() };
    let state = fit.state();
    let mut factored = Vec::new();
    for point in POINTS {
        let rho = Array1::from_shape_fn(LEVELS, |level| point[level % 2]);
        let [got, want] = [&state, &dense.state()].map(|state| {
            let order = OuterEvalOrder::ValueGradientHessian;
            state.compute_outer_eval_with_order(&rho, order).expect("the criterion")
        });
        let bundle = state.obtain_outer_eval_bundle(&rho).expect("a bundle");
        assert!(matches!(bundle.geometry.geometry, RemlGeometry::DenseSpectral));
        assert!(bundle.pirls_result.penalized_root.is_none(), "a sparse solve");
        assert_close("the value", got.cost, want.cost);
        for (got, want) in got.gradient.iter().zip(&want.gradient) {
            assert_close("a slope", *got, *want);
        }
        let [got, want] = [got, want].map(|read| read.hessian.expect("a Hessian"));
        for (got, want) in got.iter().zip(&want) {
            assert_close("a curvature", *got, *want);
        }
        factored.push(state.rows_at_mode(&bundle.pirls_result).expect("the rows"));
    }
    assert!(factored.iter().all(|rows| Arc::ptr_eq(rows, &factored[0])));
}
