//! Which fits take the sparse factor, and that its refusals are not answered by a dense one.

use super::*;
use crate::estimate::criterion_fixture::CriterionFixture;
use gam_problem::{InverseLink, LikelihoodSpec, ResponseFamily, StandardLink};
use gam_terms::smooth::BlockwisePenalty;
use ndarray::{Array1, Array2, array};
use std::sync::{Arc, atomic::Ordering};

const LEVELS: usize = 32;

fn sparse_fit(
    x: Array2<f64>,
    y: Array1<f64>,
    penalties: Vec<(BlockwisePenalty, usize)>,
) -> CriterionFixture {
    let link = InverseLink::Standard(StandardLink::Identity);
    let gaussian = LikelihoodSpec::new(ResponseFamily::Gaussian, link);
    CriterionFixture { sparse: true, ..CriterionFixture::new(x, y, penalties, gaussian) }
}

/// Two rows for each of 32 levels under a ridge, so that `H = 3I` at a strength of one.
fn levels() -> CriterionFixture {
    let x = Array2::from_shape_fn((2 * LEVELS, LEVELS), |(row, level)| {
        f64::from(u8::from(row % LEVELS == level))
    });
    let y = Array1::from_shape_fn(2 * LEVELS, |row| {
        (row % LEVELS) as f64 / 8.0 + if row < LEVELS { -0.4 } else { 0.6 }
    });
    sparse_fit(x, y, vec![(BlockwisePenalty::new(0..LEVELS, Array2::eye(LEVELS)), 0)])
}

fn evaluated(state: &RemlState<'_>) -> Result<EvalShared, EstimationError> {
    state.prepare_eval_bundlewithkey(&array![0.0], None, BundleRows::Observed)
}

/// Solves, and leaves a changed copy of the mode where the next evaluation looks for it.
fn change_the_mode(state: &RemlState<'_>, change: impl FnOnce(&mut crate::pirls::PirlsResult)) {
    let mut mode = evaluated(state).expect("a sparse mode").pirls_result.as_ref().clone();
    change(&mut mode);
    mode.cache_compacted = false;
    let key = state.rhokey_sanitized(&array![0.0]).expect("a key");
    let mut cache = state.cache_manager.pirls_cache.write().expect("the cache");
    cache.insert_with_provenance(key, Arc::new(mode), None);
}

/// What decides is how full the penalized Hessian is, not how the design is stored (#2413).
#[test]
fn a_full_hessian_goes_to_the_dense_route_2413() {
    let x = Array2::from_shape_fn((8, 4), |(row, column)| f64::from(u8::from(column != row % 4)));
    let ridge = BlockwisePenalty::new(0..4, Array2::eye(4));
    let fit = sparse_fit(x, Array1::zeros(8), vec![(ridge, 0)]);
    let decision = fit.state().select_reml_geometry(&array![0.0]).expect("a route");
    assert!(matches!(decision.geometry, RemlGeometry::DenseSpectral));
    assert_eq!(decision.reason, "penalized_hessian_too_dense");
    assert_eq!(decision.nnz_x, Some(24));
    assert!(decision.nnz_h_upper_est.is_some());
    let density = decision.density_h_upper_est.expect("a density");
    assert!(density > RemlState::SPARSE_HESSIAN_MAX_DENSITY, "{density}");
}

/// A factor of many levels beside a smooth with two penalties on the same coefficients. Its Hessian
/// is an arrow, a few full rows over a diagonal. That the penalties share a range changes nothing.
#[test]
fn a_factor_of_many_levels_beside_a_smooth_goes_to_the_sparse_route() {
    const MANY: usize = 160;
    let x = Array2::from_shape_fn((2 * MANY, 3 + MANY), |(row, column)| {
        let t = (row as f64 + 0.5) / (2 * MANY) as f64;
        match column {
            0..3 => t.powi(column as i32),
            _ => f64::from(u8::from(row % MANY == column - 3)),
        }
    });
    let bend = BlockwisePenalty::new(1..3, array![[1.0, -1.0], [-1.0, 1.0]]);
    let line = BlockwisePenalty::new(1..3, array![[0.5, 0.5], [0.5, 0.5]]);
    let ridge = BlockwisePenalty::new(3..3 + MANY, Array2::eye(MANY));
    let fit = sparse_fit(x, Array1::zeros(2 * MANY), vec![(bend, 1), (line, 1), (ridge, 0)]);
    let decision = fit.state().select_reml_geometry(&array![0.0, 0.0, 0.0]).expect("a route");
    assert!(matches!(decision.geometry, RemlGeometry::SparseExactSpd), "{}", decision.basis());
}

#[test]
fn a_sparse_mode_is_the_exact_one_and_the_dense_route_agrees() {
    let fit = levels();
    let state = fit.state();
    let sparse = evaluated(&state).expect("a sparse mode");
    assert!(matches!(sparse.geometry.geometry, RemlGeometry::SparseExactSpd));
    let mode = &sparse.pirls_result;
    assert!(matches!(mode.coordinate_frame, crate::pirls::PirlsCoordinateFrame::Original));
    let factor = sparse.sparse_exact.as_ref().expect("a sparse factor");
    assert!((factor.logdet_h - LEVELS as f64 * 3.0_f64.ln()).abs() < 1e-10);
    for level in 0..LEVELS {
        let wanted = (fit.y[level] + fit.y[level + LEVELS]) / 3.0;
        assert!((mode.beta_transformed.as_ref()[level] - wanted).abs() < 1e-10);
    }
    let mut decision = sparse.geometry.clone();
    decision.geometry = RemlGeometry::DenseSpectral;
    let dense = state
        .prepare_dense_eval_bundlewithkey(&array![0.0], None, BundleRows::Observed, decision)
        .expect("the dense route");
    for ((i, j), value) in dense.h_total.indexed_iter() {
        let wanted = if i == j { 3.0 } else { 0.0 };
        assert!((value - wanted).abs() < 1e-10);
    }
}

/// The mode's Hessian is intact, so a dense bundle could be built from it, and once was. The error
/// of the row was then lost.
#[test]
fn a_refusal_of_the_sparse_route_is_not_answered_by_the_dense_one() {
    let fit = levels();
    let state = fit.state();
    change_the_mode(&state, |mode| mode.finalweights[3] = f64::NAN);
    match evaluated(&state) {
        Err(EstimationError::PirlsRowGeometryUnrepresentable { row, quantity, value, .. }) => {
            assert_eq!((row, quantity), (3, "observed Hessian weight"));
            assert!(value.is_nan());
        }
        Err(other) => panic!("another error took its place: {other}"),
        Ok(_) => panic!("a dense bundle took its place"),
    }
}

#[test]
fn constraints_go_to_the_dense_route_and_the_sparse_one_refuses_them() {
    let fit = levels();
    let mut state = fit.state();
    let rho = array![0.0];
    let sparse = state.select_reml_geometry(&rho).expect("a route");
    assert!(matches!(sparse.geometry, RemlGeometry::SparseExactSpd));
    let (rows, bounds) = (Array2::eye(LEVELS), Array1::zeros(LEVELS));
    let bounds = crate::pirls::LinearInequalityConstraints::new(rows, bounds);
    state.linear_constraints = Some(bounds.expect("bounds"));
    let decision = state.select_reml_geometry(&rho).expect("a route");
    assert!(matches!(decision.geometry, RemlGeometry::DenseSpectral));
    assert_eq!(decision.reason, "constraints_present");
    match state.prepare_sparse_eval_bundlewithkey(&rho, None, BundleRows::Observed, sparse) {
        Err(EstimationError::InvalidInput(message)) => {
            assert!(message.contains("does not support coefficient constraints"))
        }
        Err(other) => panic!("another refusal: {other}"),
        Ok(_) => panic!("the sparse route took a fit with constraints"),
    }
}

/// The rotation of this ridge is the identity, so the mode is also one in rotated coordinates.
#[test]
fn a_mode_in_rotated_coordinates_goes_to_the_dense_route_without_a_second_solve() {
    let fit = levels();
    let state = fit.state();
    let solved = evaluated(&state).expect("a sparse mode");
    change_the_mode(&state, |mode| {
        mode.coordinate_frame = crate::pirls::PirlsCoordinateFrame::TransformedQs;
    });
    state.last_inner_iters.store(usize::MAX, Ordering::Relaxed);
    let rerouted = evaluated(&state).expect("a dense bundle");
    assert!(matches!(rerouted.geometry.geometry, RemlGeometry::DenseSpectral));
    assert_eq!(rerouted.geometry.reason, "pirls_frame_not_sparse_native");
    assert!(rerouted.sparse_exact.is_none());
    assert_eq!(state.last_inner_iters.load(Ordering::Relaxed), usize::MAX);
    let [rerouted, solved] = [&rerouted, &solved].map(|bundle| &bundle.pirls_result);
    assert_eq!(rerouted.beta_transformed.as_ref(), solved.beta_transformed.as_ref());
}
