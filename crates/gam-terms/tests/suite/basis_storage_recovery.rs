//! A basis is the same one whether its design is stored or computed on demand (#2684).

use gam_linalg::matrix::{DenseDesignMatrix, DesignMatrix};
use gam_terms::basis::{
    BasisMetadata, BasisWorkspace, CenterStrategy, DuchonBasisSpec, DuchonNullspaceOrder,
    OneDimensionalBoundary, SpatialIdentifiability, build_duchon_basiswithworkspace,
};
use ndarray::{Array1, Array2};

fn assert_same<'a>(
    what: &str,
    found: impl IntoIterator<Item = &'a f64>,
    expected: impl IntoIterator<Item = &'a f64>,
) {
    for (found, expected) in found.into_iter().zip(expected) {
        let gap = (found - expected).abs();
        assert!(gap <= 1e-11 * expected.abs().max(1.0), "{what}: {found} is not {expected}");
    }
}

#[test]
fn the_storage_route_changes_how_the_basis_is_carried_not_which_basis_it_is_2684() {
    let data = Array2::from_shape_fn((300, 2), |(row, axis)| {
        [row, 7 * row % 300][axis] as f64 / 299.0
    });
    let spec = DuchonBasisSpec {
        center_strategy: CenterStrategy::EqualMass { num_centers: 12 },
        periodic: None,
        length_scale: None,
        power: 0.0,
        nullspace_order: DuchonNullspaceOrder::Linear,
        identifiability: SpatialIdentifiability::default(),
        aniso_log_scales: None,
        operator_penalties: Default::default(),
        boundary: OneDimensionalBoundary::Open,
        radial_reparam: None,
    };
    let build = |spec: &DuchonBasisSpec, dense_limit: usize| {
        let mut workspace = BasisWorkspace::with_dense_limit(dense_limit);
        build_duchon_basiswithworkspace(data.view(), spec, &mut workspace).expect("a basis")
    };
    let stored = build(&spec, 1 << 30);
    // Two builds may turn the columns in two ways, so the second one is given the way of the first.
    let BasisMetadata::Duchon {
        radial_reparam: radial_reparam @ Some(_),
        identifiability_transform: Some(transform),
        ..
    } = &stored.metadata
    else {
        panic!("the build does not say how it turned the columns");
    };
    let spec = DuchonBasisSpec {
        radial_reparam: radial_reparam.clone(),
        identifiability: SpatialIdentifiability::FrozenTransform { transform: transform.clone() },
        ..spec
    };
    let on_demand = build(&spec, 1);
    let DesignMatrix::Dense(design) = &stored.design else { panic!("a sparse design") };
    assert!(design.is_materialized_dense());
    let lazy = matches!(&on_demand.design, DesignMatrix::Dense(DenseDesignMatrix::Lazy(_)));
    assert!(lazy, "the second design is stored too");

    let columns = stored.design.ncols();
    assert_eq!([on_demand.design.nrows(), on_demand.design.ncols()], [300, columns]);
    for column in 0..columns {
        let unit = Array1::from_shape_fn(columns, |k| f64::from(k == column));
        let [found, expected] = [&on_demand, &stored].map(|basis| basis.design.dot(&unit));
        assert!(expected.iter().any(|value| value.abs() > 1e-6), "column {column} is zero");
        assert_same(&format!("column {column}"), &found, &expected);
    }
    let [found, expected] = [&on_demand, &stored].map(|basis| &basis.active_penalties);
    assert_eq!(found.len(), expected.len());
    assert!(!expected.is_empty());
    for (found, expected) in found.iter().zip(expected) {
        assert_eq!(found.info.source, expected.info.source);
        assert_eq!((found.nullity, found.matrix.dim()), (expected.nullity, expected.matrix.dim()));
        assert_same("a penalty", &found.matrix, &expected.matrix);
    }
}
