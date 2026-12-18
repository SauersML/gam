//! A roughness penalty has no negative eigenvalue, and none on polynomials of low degree.
//! Two Duchon kernels lost the first: the one of the chord distance on a cylinder and a torus
//! (#1422, eigenvalues of −0.43 and −0.89), and the sum of huge terms of both signs in six
//! dimensions (#1424).

use crate::common::spectrum;
use gam::terms::basis::{
    CenterStrategy, DuchonBasisSpec, DuchonNullspaceOrder, DuchonOperatorPenaltySpec,
    MaternLengthScale, PenaltySource, SpatialIdentifiability, build_duchon_basis,
};
use ndarray::{Array2, ArrayView2, s};

fn penalty(what: &str, points: &Array2<f64>, spec: DuchonBasisSpec) -> Array2<f64> {
    let spec = DuchonBasisSpec {
        center_strategy: CenterStrategy::UserProvided(points.clone()),
        ..spec
    };
    let basis = build_duchon_basis(points.view(), &spec)
        .unwrap_or_else(|error| panic!("{what}: {error:?}"));
    let primary = basis
        .active_penalties
        .iter()
        .find(|penalty| matches!(penalty.info.source, PenaltySource::Primary))
        .unwrap_or_else(|| panic!("{what}: no primary penalty"));
    primary.matrix.clone()
}

fn assert_positive_semidefinite(what: &str, points: &Array2<f64>, spec: DuchonBasisSpec) {
    let (least, greatest) = spectrum(&penalty(what, points, spec));
    assert!(greatest > 1e-8, "{what}: the penalty is zero, {greatest:e}");
    assert!(least > -1e-12 * greatest.max(1.0), "{what}: eigenvalues {least:e} to {greatest:e}");
}

fn spec(periodic: Option<Vec<Option<f64>>>, order: DuchonNullspaceOrder) -> DuchonBasisSpec {
    DuchonBasisSpec {
        radial_reparam: None,
        center_strategy: CenterStrategy::UserProvided(Array2::zeros((0, 0))),
        periodic,
        length_scale: None,
        power: 0.0,
        nullspace_order: order,
        identifiability: Default::default(),
        aniso_log_scales: None,
        operator_penalties: Default::default(),
        boundary: Default::default(),
    }
}

#[test]
fn mixed_periodicity_duchon_penalty_is_psd_cylinder_and_torus_1422() {
    let circle = [0.05, 0.20, 0.37, 0.51, 0.66, 0.78, 0.90, 0.97];
    for (what, period, other) in [
        ("cylinder", None, [-0.6, 0.1, 0.9, -0.3, 0.5, -0.1, 0.8, -0.45]),
        ("torus", Some(1.0), [0.10, 0.55, 0.88, 0.22, 0.71, 0.40, 0.15, 0.63]),
    ] {
        let points = Array2::from_shape_fn((8, 2), |(i, j)| [circle[i], other[i]][j]);
        let spec = spec(Some(vec![Some(1.0), period]), DuchonNullspaceOrder::Linear);
        assert_positive_semidefinite(what, &points, spec);
    }
}

/// With 2p < d < 2(p + s), here 2 < 6 < 8, the kernel exists and the sum cancels.
#[test]
fn high_dim_hybrid_duchon_matern_penalty_is_psd_1424() {
    let primes = [2, 3, 5, 7, 11, 13];
    let points = Array2::from_shape_fn((14, 6), |(row, column)| {
        let (mut index, mut place, mut value) = (row + 1, 1.0, 0.0);
        while index > 0 {
            place /= primes[column] as f64;
            value += place * (index % primes[column]) as f64;
            index /= primes[column];
        }
        value
    });
    let spec = DuchonBasisSpec {
        length_scale: Some(MaternLengthScale::auto_resolved(0.75)),
        power: 3.0,
        operator_penalties: DuchonOperatorPenaltySpec::all_disabled(),
        ..spec(None, DuchonNullspaceOrder::Zero)
    };
    assert_positive_semidefinite("six dimensions", &points, spec);
}

/// The last columns of the basis are the powers of the coordinate along the cylinder, below
/// the order of the penalty. Only the constant was free once, so a trend was made flat.
#[test]
fn a_trend_along_a_cylinder_is_not_penalized_1423() {
    let around = [0.05, 0.20, 0.37, 0.51, 0.66, 0.78, 0.90, 0.97, 0.12];
    let along = [-0.6, 0.1, 0.9, -0.3, 0.5, -0.1, 0.8, -0.45, 0.33];
    let points = Array2::from_shape_fn((9, 2), |(i, j)| [around[i], along[i]][j]);
    for (order, powers) in [(DuchonNullspaceOrder::Linear, 2), (DuchonNullspaceOrder::Degree(2), 3)]
    {
        let spec = DuchonBasisSpec {
            // Any constraint would mix the columns.
            identifiability: SpatialIdentifiability::None,
            ..spec(Some(vec![Some(1.0), None]), order)
        };
        let penalty = penalty("cylinder", &points, spec);
        let rough = penalty.nrows() - powers;
        let largest = |part: ArrayView2<'_, f64>| part.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let size = largest(penalty.slice(s![..rough, ..rough]));
        assert!(size > 1e-8, "{powers} powers: the penalty is zero");
        for free in [penalty.slice(s![rough.., ..]), penalty.slice(s![.., rough..])] {
            assert!(largest(free) < 1e-12 * size.max(1.0), "{powers} powers: {penalty}");
        }
    }
}
