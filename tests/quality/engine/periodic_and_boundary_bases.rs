//! Exact properties of the periodic, endpoint-constrained and spherical bases.

use gam::basis::BSplineEndpointBoundaryCondition::{Anchored, Clamped, Free};
use gam::basis::{
    BSplineBasisSpec, BSplineBoundaryConditions, BSplineEndpointBoundaryCondition,
    BSplineIdentifiability, BSplineKnotSpec, BasisBuildResult, BasisError, BasisMetadata,
    BasisOptions, CenterStrategy, CurveFunctions, Dense, FixedBasis, KnotSource,
    OneDimensionalBoundary, SphereMethod, SphericalSplineBasisSpec, build_bspline_basis_1d,
    build_spherical_spline_basis, create_basis, cyclic_bspline_derivative_penalty_matrix,
};
use ndarray::{Array1, Array2, Axis, array};
use std::f64::consts::TAU;

fn assert_close(a: &Array2<f64>, b: &Array2<f64>, tolerance: f64, what: &str) {
    assert_eq!(a.dim(), b.dim(), "{what}: shape");
    for ((at, a), b) in a.indexed_iter().zip(b) {
        assert!((a - b).abs() < tolerance, "{what} at {at:?}: {a} and {b}");
    }
}

fn periodic(
    x: &Array1<f64>,
    degree: usize,
    k: usize,
    range: (f64, f64),
) -> Result<Array2<f64>, BasisError> {
    let basis = FixedBasis::closed_bspline(range, k, degree, 2)?;
    let values = basis.partials(x.view().insert_axis(Axis(1)), 0)?;
    Ok(values.index_axis_move(Axis(2), 0))
}

#[test]
fn periodic_basis_repeats_and_sums_to_one() {
    for period in [1e-3, 1.0, TAU, 365.0, 1e6] {
        for (degree, k) in [(2, 4), (3, 4), (3, 12), (3, 48), (4, 5)] {
            let what = format!("period {period}, degree {degree}, {k} functions");
            let closed = FixedBasis::closed_bspline((0.0, period), k, degree, 2)
                .expect("a closed spline");
            let slope = |x: &Array1<f64>| {
                let x = x.view().insert_axis(Axis(1));
                let slope = closed.partials(x, 1).expect("the derivative builds");
                slope.index_axis(Axis(2), 0).mapv(|slope| slope * period)
            };
            let x = Array1::from_iter((0..60).map(|i| i as f64 / 60.0 * period));
            let basis = periodic(&x, degree, k, (0.0, period)).expect("the basis builds");
            assert_eq!(basis.ncols(), k, "{what}");
            let (ones, zeros) = (Array2::ones((60, 1)), Array2::zeros((60, 1)));
            let total = |rows: &Array2<f64>| rows.sum_axis(Axis(1)).insert_axis(Axis(1));
            assert_close(&total(&basis), &ones, 1e-10, &what);
            assert_close(&total(&slope(&x)), &zeros, 1e-8, &what);
            for shift in [period, -period] {
                let shifted = &x + shift;
                let again = periodic(&shifted, degree, k, (0.0, period)).expect("the basis builds");
                assert_close(&basis, &again, 1e-10, &what);
                assert_close(&slope(&x), &slope(&shifted), 1e-8, &what);
            }
        }
    }
}

#[test]
fn periodic_basis_refuses_what_it_cannot_build() {
    let x = array![0.0, 1.0, 2.0];
    let range = (0.0, TAU);
    // A piecewise linear curve has no second derivative to penalise.
    let error = FixedBasis::closed_bspline(range, 4, 1, 2)
        .and_then(|basis| basis.penalty())
        .expect_err("degree 1")
        .to_string();
    assert!(
        error.contains("degree") && error.contains("derivative order"),
        "{error}"
    );
    assert!(periodic(&x, 3, 3, range).is_err(), "too few functions");
    assert!(periodic(&x, 3, 8, (0.0, 0.0)).is_err(), "empty range");
    assert!(periodic(&x, 3, 8, (1.0, 0.0)).is_err(), "inverted range");
    for value in [f64::NAN, f64::INFINITY] {
        assert!(
            periodic(&array![0.0, value], 3, 8, range).is_err(),
            "{value}"
        );
    }
}

#[test]
fn cyclic_penalty_ignores_constants_at_every_size() {
    for k in [4, 12, 64, 256] {
        for order in 1..=3 {
            let s = cyclic_bspline_derivative_penalty_matrix(3, k, 1.0, order)
                .expect("the penalty builds");
            let scale = s
                .iter()
                .fold(1.0_f64, |scale, value| scale.max(value.abs()));
            let what = format!("order {order}, {k} functions");
            let of_constant = s.dot(&Array2::ones((k, 1)));
            assert_close(&of_constant, &Array2::zeros((k, 1)), 1e-10 * scale, &what);
            assert_close(&s, &s.t().to_owned(), 1e-12 * scale, &what);
        }
    }
}

/// Cubic basis with eight inner knots on [0, 1], and its values at both ends.
fn at_ends(
    left: BSplineEndpointBoundaryCondition,
    right: BSplineEndpointBoundaryCondition,
) -> (BasisBuildResult, Array2<f64>) {
    let spec = BSplineBasisSpec {
        degree: 3,
        penalty_order: 2,
        knotspec: BSplineKnotSpec::Generate {
            data_range: (0.0, 1.0),
            num_internal_knots: 8,
        },
        double_penalty: false,
        identifiability: BSplineIdentifiability::None,
        boundary: OneDimensionalBoundary::Open,
        boundary_conditions: BSplineBoundaryConditions { left, right },
    };
    // The basis never has more functions than distinct points.
    let x = Array1::linspace(0.0, 1.0, 31);
    let built = build_bspline_basis_1d(x.view(), &spec).expect("the basis builds");
    let ends = built.design.to_dense().select(Axis(0), &[0, 30]);
    (built, ends)
}

/// A clamped end has slope zero; an anchored one also has value zero.
#[test]
fn endpoint_conditions_hold_exactly_in_every_combination() {
    let conditions = [Free, Clamped, Anchored { value: 0.0 }];
    let constraints = |end: BSplineEndpointBoundaryCondition| match end {
        Free => 0,
        Clamped => 1,
        Anchored { .. } => 2,
    };
    let free = at_ends(Free, Free).1.ncols();
    for left in conditions {
        for right in conditions {
            let (built, design) = at_ends(left, right);
            let removed = constraints(left) + constraints(right);
            assert_eq!(design.ncols() + removed, free, "{left:?}, {right:?}");
            let BasisMetadata::Curve {
                functions: CurveFunctions::Open { knots, .. },
                identifiability_transform,
                ..
            } = built.metadata
            else {
                panic!("not a B-spline")
            };
            for (row, end) in [left, right].into_iter().enumerate() {
                let what = format!("end {row} of {left:?}, {right:?}");
                if constraints(end) == 2 {
                    assert!(design.row(row).iter().all(|v| v.abs() < 1e-9), "{what}");
                }
                if constraints(end) > 0 {
                    let transform = identifiability_transform.as_ref().expect("a constraint");
                    let (slope, _) = create_basis::<Dense>(
                        array![row as f64].view(),
                        KnotSource::Provided(knots.view()),
                        3,
                        BasisOptions::first_derivative(),
                    )
                    .expect("the slope evaluates");
                    let slope = slope.dot(transform);
                    assert!(slope.iter().all(|v| v.abs() < 1e-9), "{what}: {slope}");
                }
            }
        }
    }
}

#[test]
fn a_nonzero_anchor_becomes_an_offset() {
    let (built, design) = at_ends(Anchored { value: 1.5 }, Free);
    let offset = built.affine_offset.expect("an offset");
    assert!((offset[0] - 1.5).abs() < 1e-10, "{}", offset[0]);
    assert!(design.row(0).iter().all(|value| value.abs() < 1e-10));
}

/// Points spread evenly over the sphere, as latitude and longitude in degrees.
fn globe(n: usize) -> Array2<f64> {
    Array2::from_shape_fn((n, 2), |(i, column)| match column {
        0 => (1.0 - (2 * i + 1) as f64 / n as f64).asin().to_degrees(),
        _ => (i as f64 * 137.507_764).rem_euclid(360.0) - 180.0,
    })
}

/// The basis of degree up to `degree`; Wahba's kernels sit at `centers`.
fn sphere(
    points: &Array2<f64>,
    degree: usize,
    radians: bool,
    centers: Option<&Array2<f64>>,
) -> Result<Array2<f64>, BasisError> {
    let spec = SphericalSplineBasisSpec {
        center_strategy: match centers {
            Some(centers) => CenterStrategy::UserProvided(centers.clone()),
            None => CenterStrategy::FarthestPoint { num_centers: 0 },
        },
        penalty_order: 2,
        double_penalty: false,
        radians,
        method: match centers {
            Some(_) => SphereMethod::Wahba,
            None => SphereMethod::Harmonic,
        },
        max_degree: Some(degree),
        wahba_kernel: Default::default(),
        identifiability: Default::default(),
        adaptive_degree: false,
    };
    Ok(build_spherical_spline_basis(points.view(), &spec)?
        .design
        .to_dense())
}

#[test]
fn harmonics_have_the_right_columns_and_only_the_zonal_ones_reach_the_pole() {
    for degree in 1..=8 {
        let design = sphere(&globe(100), degree, false, None).expect("the basis builds");
        assert_eq!(design.ncols(), degree * (degree + 2));
        assert!(design.iter().all(|value| value.is_finite()));
        let pole = sphere(&array![[90.0, 0.0]], degree, false, None).expect("the basis builds");
        // Block l holds 2l + 1 columns with the zonal one in the middle.
        let zonal: Vec<usize> = (1..=degree).map(|l| l * l - 1 + l).collect();
        for (column, value) in pole.row(0).iter().enumerate() {
            let vanishes = value.abs() < 1e-10;
            assert_eq!(
                vanishes,
                !zonal.contains(&column),
                "column {column}: {value}"
            );
        }
    }
    for degree in [0, 33] {
        assert!(sphere(&globe(5), degree, false, None).is_err(), "{degree}");
    }
}

#[test]
fn sphere_bases_do_not_depend_on_the_unit_or_the_zero_meridian() {
    let points = globe(20);
    fn build(
        points: &Array2<f64>,
        degree: usize,
        radians: bool,
        centers: Option<&Array2<f64>>,
    ) -> Array2<f64> {
        sphere(points, degree, radians, centers).expect("the basis builds")
    }
    for degree in 1..=5 {
        let radians = build(&points.mapv(f64::to_radians), degree, true, None);
        assert_close(
            &build(&points, degree, false, None),
            &radians,
            1e-10,
            "radians",
        );
    }
    let gram = |design: Array2<f64>| design.dot(&design.t());
    for shift in [10.0, 47.0, 180.0] {
        let mut turned = points.clone();
        turned
            .column_mut(1)
            .mapv_inplace(|lon| (lon + shift + 180.0).rem_euclid(360.0) - 180.0);
        for degree in 1..=5 {
            let before = gram(build(&points, degree, false, None));
            let after = gram(build(&turned, degree, false, None));
            assert_close(&before, &after, 1e-10, "harmonics");
        }
        let before = gram(build(&points, 4, false, Some(&points)));
        let after = gram(build(&turned, 4, false, Some(&turned)));
        assert_close(&before, &after, 1e-9, "Wahba kernels");
    }
}
