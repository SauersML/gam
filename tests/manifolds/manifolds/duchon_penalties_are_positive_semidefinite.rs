//! A roughness penalty has no negative eigenvalue. Two Duchon kernels lost that: the
//! one of the chord distance on a cylinder and a torus (#1422, eigenvalues of −0.43 and
//! −0.89), and the sum of huge terms of both signs in six dimensions (#1424).

use crate::common::spectrum;
use gam::terms::basis::{
    CenterStrategy, DuchonBasisSpec, DuchonNullspaceOrder, MaternLengthScale, PenaltySource,
    build_duchon_basis,
};
use ndarray::Array2;

fn assert_positive_semidefinite(what: &str, points: Array2<f64>, spec: DuchonBasisSpec) {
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
    let (least, greatest) = spectrum(&primary.matrix);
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
        assert_positive_semidefinite(what, points, spec);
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
        ..spec(None, DuchonNullspaceOrder::Zero)
    };
    assert_positive_semidefinite("six dimensions", points, spec);
}
