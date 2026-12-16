//! The window in which the curvature of a smooth is searched. The kernel reads the distance of
//! every row to every center and between centers, so the window has to end before one of these
//! points leaves the chart (κ < 0) or two of them are antipodal (κ > 0).

use crate::basis::{
    CenterStrategy, ConstantCurvatureBasisSpec, constant_curvature_kernel_matrix,
};
use crate::smooth::{
    ShapeConstraint, SmoothBasisSpec, SmoothTermSpec, TermCollectionSpec,
    constant_curvature_kappa_bounds, constant_curvature_kappa_chart_fraction,
};
use gam_geometry::manifolds::constant_curvature::ConstantCurvature;
use ndarray::{Array2, array};

fn window(data: &Array2<f64>, center_strategy: CenterStrategy) -> (f64, f64) {
    let term = SmoothTermSpec {
        frozen_parametric_residualization: None,
        name: "curv".to_string(),
        basis: SmoothBasisSpec::ConstantCurvature {
            feature_cols: (0..data.ncols()).collect(),
            spec: ConstantCurvatureBasisSpec { center_strategy, ..Default::default() },
        },
        shape: ShapeConstraint::None.into(),
    };
    let terms = TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![term],
        level: Default::default(),
    };
    constant_curvature_kappa_bounds(data.view(), &terms, 0)
}

/// `n` points at distance `radius` from the origin.
fn ring(n: usize, radius: f64) -> Array2<f64> {
    Array2::from_shape_fn((n, 2), |(row, axis)| {
        let angle = std::f64::consts::TAU * row as f64 / n as f64;
        radius * if axis == 0 { angle.cos() } else { angle.sin() }
    })
}

/// The window is `±F/R²` for the largest distance `R` of a row or a center from the origin, in
/// any unit. Over the rows alone, given centers more than twice as far out put it past the κ at
/// which a row and a center are antipodal, and at its lower end the kernel could not be built
/// (#2716). The corners of a grid get there by themselves from four columns on.
#[test]
fn the_window_ends_short_of_the_farthest_points_singular_curvature_2716() {
    let fraction = constant_curvature_kappa_chart_fraction();
    let grid = CenterStrategy::UniformGrid { points_per_dim: 3 };
    let poles = Array2::from_shape_fn((10, 5), |(row, axis)| {
        if row / 2 == axis { 1.0 - 2.0 * (row % 2) as f64 } else { 0.0 }
    });
    let mut cases = vec![(poles, grid.clone(), 5.0)];
    for radius in [1e-5, 0.3, 1.0, 1e3] {
        let triangle = array![[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]];
        let given = |distance: f64| CenterStrategy::UserProvided(distance * radius * &triangle);
        for (strategy, distance2) in [
            (CenterStrategy::FarthestPoint { num_centers: 6 }, 1.0),
            (grid.clone(), 2.0),
            (given(0.25), 1.0),
            (given(8.0 / 3.0), 64.0 / 9.0),
        ] {
            cases.push((ring(48, radius), strategy, distance2 * radius * radius));
        }
    }
    for (data, strategy, radius2) in cases {
        let case = format!("{strategy:?}, R² = {radius2:e}");
        let (low, high) = window(&data, strategy);
        assert!((high * radius2 / fraction - 1.0).abs() <= 1e-12, "{case}: {high:e}");
        assert_eq!(low, -high, "{case}");

        let radius = radius2.sqrt();
        let opposite = array![[radius, 0.0], [-radius, 0.0]];
        let kernel = |kappa: f64| {
            constant_curvature_kernel_matrix(opposite.view(), opposite.view(), kappa, radius)
        };
        assert!(kernel(low).is_ok() && kernel(high).is_ok(), "{case}");
        assert!(kernel(-1.0001 / radius2).is_err(), "{case}: outside the chart");
        let antipodal = ConstantCurvature::new(2, 1.0 / radius2);
        assert!(antipodal.distance(opposite.row(0), opposite.row(1)).is_err(), "{case}");
    }
}

/// A saved smooth lists the centers that a rule placed on the rows. The window may not change
/// with that, not in the last digit: a fit at its bound was then taken for one inside it, and
/// refused as not converged (#944).
#[test]
fn saving_the_centers_does_not_move_the_window() {
    let data = ring(40, 0.6);
    let fitted = window(&data, CenterStrategy::FarthestPoint { num_centers: 3 });
    let (num_centers, max_iter) = (3, 10);
    for strategy in [
        CenterStrategy::KMeans { num_centers, max_iter },
        CenterStrategy::EqualMass { num_centers },
        CenterStrategy::EqualMassCovarRepresentative { num_centers },
        CenterStrategy::Auto(Box::new(CenterStrategy::FarthestPoint { num_centers })),
        CenterStrategy::UserProvided(array![[0.6, 0.0], [-0.6, 0.0], [0.0, 0.0]]),
        CenterStrategy::UserProvided(array![[0.3, 0.1], [-0.2, 0.25], [0.0, 0.0]]),
    ] {
        assert_eq!(window(&data, strategy.clone()), fitted, "{strategy:?}");
    }
}

/// With every point at the origin no curvature changes the design, so nothing bounds it.
#[test]
fn points_at_the_origin_leave_the_window_unbounded() {
    let data = Array2::<f64>::zeros((8, 2));
    for strategy in [
        CenterStrategy::FarthestPoint { num_centers: 4 },
        CenterStrategy::UserProvided(Array2::zeros((3, 2))),
        CenterStrategy::UniformGrid { points_per_dim: 2 },
    ] {
        let unbounded = (f64::NEG_INFINITY, f64::INFINITY);
        assert_eq!(window(&data, strategy.clone()), unbounded, "{strategy:?}");
    }
}
