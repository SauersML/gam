//! What a fit publishes when the memory ledger refuses its larger matrices. The ledger belongs to
//! the process, so these tests are a program of their own and take turns.

use gam_problem::{LikelihoodSpec, se_from_covariance};
use gam_runtime::resource::MemoryGovernor;
use gam_solve::estimate::{
    EdfRankBound, ExternalOptimOptions, ExternalOptimResult, numerical_rank_bound,
    optimize_external_designwith_heuristic_log_lambdas, penalized_edf_bundle_within_bands,
};
use gam_solve::model_types::SmoothingCorrectionMethod;
use gam_terms::smooth::BlockwisePenalty;
use ndarray::{Array1, Array2};
use std::f64::consts::TAU;
use std::sync::{Mutex, PoisonError};

static TURN: Mutex<()> = Mutex::new(());

/// Runs with no more than this many bytes left on the ledger.
fn with_room_for<T>(bytes: usize, run: impl FnOnce() -> T) -> T {
    let ledger = MemoryGovernor::global();
    let rest = ledger.remaining_bytes().saturating_sub(bytes);
    let held = ledger.try_reserve(rest, "a full ledger").expect("the rest of the ledger");
    let result = run();
    drop(held);
    result
}

/// The same fit with its dense covariance and without. The columns are waves with a ridge, after
/// `free` columns without a penalty: the constant, and a line that the solver centres and scales.
fn dense_and_factorized(rows: usize, columns: usize, free: usize) -> [ExternalOptimResult; 2] {
    let at = |i: usize| (i as f64 + 0.5) / rows as f64;
    let line = |i: usize| 3.0 + 2.0 * at(i);
    let x = Array2::from_shape_fn((rows, columns), |(i, j)| match j.checked_sub(free) {
        None if j == 0 => 1.0,
        None => line(i),
        Some(j) => {
            let angle = TAU * (j / 2 + 1) as f64 * at(i);
            if j % 2 == 0 { angle.sin() } else { angle.cos() }
        }
    });
    let y = Array1::from_shape_fn(rows, |i| {
        let level = if free == 1 { 0.5 } else { 1.5 * line(i) };
        let waves = (TAU * at(i)).sin() + 0.3 * (3.0 * TAU * at(i)).cos();
        level + waves + if i % 3 == 0 { 0.2 } else { -0.1 }
    });
    let options = ExternalOptimOptions {
        family: LikelihoodSpec::gaussian_identity(),
        latent_cloglog: None,
        mixture_link: None,
        optimize_mixture: false,
        sas_link: None,
        optimize_sas: false,
        compute_inference: true,
        skip_rho_posterior_inference: true,
        max_iter: 80,
        tol: 1e-7,
        nullspace_dims: vec![0],
        linear_constraints: None,
        firth_bias_reduction: None,
        rho_prior: Default::default(),
        persistent_warm_start_store: None,
    };
    let fit = || {
        optimize_external_designwith_heuristic_log_lambdas(
            y.view(),
            Array1::ones(rows).view(),
            x.clone(),
            Array1::zeros(rows).view(),
            vec![BlockwisePenalty::new(free..columns, Array2::eye(columns - free))],
            None,
            &options,
        )
        .expect("a fit")
    };
    // The factors and the correction take fifteen square matrices, the covariances fifty-two.
    let room = 26 * columns * columns * size_of::<f64>();
    let [dense, factorized] = [fit(), with_room_for(room, fit)];
    assert!(dense.covariance_conditional.is_some() && dense.covariance_corrected.is_some());
    let inference = dense.inference.as_ref().expect("the inference");
    assert!(inference.factorized_standard_errors.is_none());
    assert!(inference.smoothing_correction_factorized.is_none());
    assert!(factorized.covariance_conditional.is_none());
    assert!(factorized.covariance_corrected.is_none());
    [dense, factorized]
}

/// The block then keeps its raw trace, and the fit does not fail.
#[test]
fn a_refused_certificate_workspace_publishes_the_raw_trace_not_assessed_2901() {
    let turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    // The trace of the inverse Hessian times the penalty is 8, and the rank is 2.
    let (hessian, penalty) = (Array2::<f64>::eye(3), 4.0 * Array2::<f64>::eye(2));
    let ledger = MemoryGovernor::global();
    let bound = || numerical_rank_bound(hessian.view(), penalty.view(), 0, ledger);
    let refused = with_room_for(0, bound).expect("a status");
    let EdfRankBound::NotAssessed { reason } = &refused else {
        panic!("not refused: {refused:?}");
    };
    for part in ["EDF rank certificate: cannot reserve 216 bytes", "bytes already reserved"] {
        assert!(reason.contains(part), "{reason}");
    }
    let bounds = [refused];
    let edf = penalized_edf_bundle_within_bands(&[8.0], &[1e-15], &bounds, &[2], 3, 1.0);
    let edf = edf.expect("the degrees of freedom");
    assert_eq!((edf.penalty_block_trace, edf.edf_by_block), (vec![8.0], vec![2.0 - 8.0]));
    assert_eq!((edf.edf_total, edf.rank_bound), (3.0 - 8.0, bounds.to_vec()));

    let assessed = bound().expect("a status");
    assert!(matches!(assessed, EdfRankBound::Uncertified { .. }), "{assessed:?}");
    drop(turn);
}

/// The solver centres and scales the line, so the errors need the covariance with the constant.
/// They were once dropped.
#[test]
fn factorized_standard_errors_agree_with_the_dense_fit_on_a_conditioned_design_2960() {
    let turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let [dense, factorized] = dense_and_factorized(240, 24, 2);
    let covariance = dense.covariance_conditional.expect("the covariance");
    let expected = se_from_covariance(&covariance).expect("the standard errors");
    let inference = factorized.inference.expect("the inference");
    let errors = inference.factorized_standard_errors.expect("the standard errors");
    assert_eq!(errors.len(), 24);
    for (error, expected) in errors.iter().zip(&expected) {
        assert!((error - expected).abs() <= 1e-8 * expected, "{error} is not {expected}");
    }
    drop(turn);
}

/// It keeps the correction as a factor with one row per coefficient. This branch once published
/// neither the correction nor a reason.
#[test]
fn factorized_fit_publishes_the_smoothing_correction_the_dense_fit_publishes_3283() {
    let turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let [dense, factorized] = dense_and_factorized(96, 21, 1);
    let bits = |fit: &ExternalOptimResult| fit.log_lambdas.mapv(f64::to_bits);
    assert_eq!(bits(&dense), bits(&factorized), "another optimum");
    let inference = factorized.inference.expect("the inference");
    assert_eq!(inference.smoothing_correction_absence, None);
    let method = inference.smoothing_correction_method;
    let first_order =
        matches!(method, Some(SmoothingCorrectionMethod::FirstOrderIdentifiedSubspace { .. }));
    assert!(first_order, "{method:?}");
    let published = inference.smoothing_correction_factorized.expect("the correction");
    let errors = inference.factorized_standard_errors.expect("the standard errors");
    assert_eq!((published.factor.nrows(), published.standard_errors.len()), (21, 21));

    let conditional = dense.covariance_conditional.expect("the covariance");
    let corrected = dense.covariance_corrected.expect("the corrected covariance");
    let correction = dense.inference.and_then(|inference| inference.smoothing_correction);
    let correction = correction.expect("the correction of the dense fit");
    for i in 0..21 {
        let row = published.factor.row(i);
        assert_eq!(row.dot(&row).to_bits(), correction[[i, i]].to_bits(), "coefficient {i}");
        // Both variances of a fit hold the same solved diagonal, so the two fits differ by the
        // same amount in each. Reading them back rounds a root, a square and two sums.
        let [with, without] = [published.standard_errors[i], errors[i]].map(|error| error * error);
        let gaps = [with - corrected[[i, i]], without - conditional[[i, i]]];
        let rounding =
            4.0 * with.max(corrected[[i, i]]) + gaps.iter().map(|gap| gap.abs()).sum::<f64>();
        let difference = (gaps[0] - gaps[1]).abs();
        assert!(difference <= f64::EPSILON * rounding, "coefficient {i}: {gaps:?}");
    }
    drop(turn);
}
