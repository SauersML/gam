use super::*;
use ndarray::array;
use std::f64::consts::{FRAC_PI_2, PI};

const SOBOLEV: SphereWahbaKernel = SphereWahbaKernel::Sobolev;

/// Eight places far from each other. All angles are radians.
fn places() -> Array2<f64> {
    array![
        [-1.1, 0.1],
        [-0.7, 1.0],
        [-0.2, 2.0],
        [0.3, 2.8],
        [0.8, -2.5],
        [1.1, -1.4],
        [0.5, -0.4],
        [-0.4, -1.8]
    ]
}

/// None of these is one of the places.
fn points() -> Array2<f64> {
    array![[0.17, 0.35], [-0.61, 2.44], [0.96, -1.05], [0.09, -2.97], [-1.22, 0.79]]
}

fn kernel(
    centers: Array2<f64>,
    penalty_order: usize,
    wahba_kernel: SphereWahbaKernel,
) -> SphericalSplineBasisSpec {
    SphericalSplineBasisSpec {
        center_strategy: CenterStrategy::UserProvided(centers),
        penalty_order,
        double_penalty: false,
        radians: true,
        wahba_kernel,
        ..Default::default()
    }
}

fn harmonic(degree: usize) -> SphericalSplineBasisSpec {
    SphericalSplineBasisSpec {
        method: SphereMethod::Harmonic,
        max_degree: Some(degree),
        ..kernel(places(), 2, SOBOLEV)
    }
}

fn largest<'a>(values: impl IntoIterator<Item = &'a f64>) -> f64 {
    values.into_iter().fold(0.0_f64, |largest, value| largest.max(value.abs()))
}

#[test]
fn derivatives_match_differences_and_belong_to_the_columns_of_the_design() {
    let mut in_degrees = harmonic(3);
    in_degrees.radians = false;
    let truncated = |lmax| SphereWahbaKernel::SobolevTruncated { lmax };
    let step = 1e-6;
    for spec in [
        kernel(places(), 1, truncated(32)),
        kernel(places(), 2, truncated(16)),
        kernel(places(), 2, SOBOLEV),
        kernel(places(), 3, SOBOLEV),
        kernel(places(), 4, SOBOLEV),
        harmonic(4),
        in_degrees,
    ] {
        let partials = |points: &Array2<f64>, order: usize| {
            spherical_spline_partials(points.view(), &spec, order).expect("the partials")
        };
        let design = build_spherical_spline_basis(points().view(), &spec).expect("a basis").design;
        assert_eq!(partials(&points(), 0).index_axis(Axis(2), 0), design.to_dense());
        for order in 1..=2 {
            let exact = partials(&points(), order);
            let below = 1 << (order - 1);
            for axis in 0..2 {
                let moved = |by: f64| {
                    let mut points = points();
                    points.column_mut(axis).mapv_inplace(|angle| angle + by);
                    partials(&points, order - 1)
                };
                let numeric = (moved(step) - moved(-step)) / (2.0 * step);
                for part in 0..below {
                    let exact = exact.index_axis(Axis(2), 2 * part + axis);
                    let gap = &exact - &numeric.index_axis(Axis(2), part);
                    let (gap, size) = (largest(&gap), largest(&exact));
                    let what = format!("order {order}, part {part}, axis {axis} of {spec:?}");
                    assert!(size > 0.0 && gap < 1e-6 * size, "{gap} of {size}: {what}");
                }
            }
        }
    }
}

/// `K'(u)` of the second order has no limit at a center, so the function has a slope there and no
/// curvature.
#[test]
fn a_kernel_without_a_curvature_at_its_center_refuses_one() {
    let at_centers = |penalty_order: usize, order: usize| {
        let spec = kernel(places(), penalty_order, SOBOLEV);
        spherical_spline_partials(places().view(), &spec, order)
    };
    let refused = at_centers(2, 2).expect_err("a curvature").to_string();
    assert!(refused.contains("center") && refused.contains("penalty_order=3"), "{refused}");
    for (penalty_order, order) in [(2, 1), (3, 1), (3, 2)] {
        assert!(at_centers(penalty_order, order).is_ok(), "{penalty_order}, {order}");
    }
}

/// The usual formula of the slope divides by `cos² φ`: at a pole it gave 0, and a kilometer from
/// one it had lost half of its digits.
#[test]
fn harmonics_keep_their_digits_up_to_a_pole() {
    let lon = 0.65_f64;
    let [one, two] = [3.0, 5.0].map(|modes| f64::sqrt(modes / (4.0 * PI)));
    for gap in [0.0, 1e-9, 1e-6, 1e-4, 1e-2, 1.0] {
        let lat = FRAC_PI_2 - gap;
        let (sin, cos) = lat.sin_cos();
        let (across, along) = (3.0_f64.sqrt() * two * sin * cos, 3.0_f64.sqrt() * two);
        let turned = along * (cos * cos - sin * sin);
        let expected = [
            [-one * cos * lon.sin(), one * sin * lon.sin()],
            [one * sin, one * cos],
            [-one * cos * lon.cos(), one * sin * lon.cos()],
            [0.5 * along * cos * cos * (2.0 * lon).sin(), -across * (2.0 * lon).sin()],
            [-across * lon.sin(), -turned * lon.sin()],
            [two * (1.5 * sin * sin - 0.5), 3.0 * two * sin * cos],
            [-across * lon.cos(), -turned * lon.cos()],
            [0.5 * along * cos * cos * (2.0 * lon).cos(), -across * (2.0 * lon).cos()],
        ];
        for order in 0..2 {
            let found = spherical_harmonics(array![[lat, lon]].view(), 2, true, order);
            for (column, expected) in expected.iter().enumerate() {
                let (found, expected) = (found[[0, column, 0]], expected[order]);
                assert!(
                    (found - expected).abs() <= 1e-14 * expected.abs(),
                    "column {column}, order {order}, {gap} from the pole: {found}, not {expected}"
                );
            }
        }
    }
}

/// Two centers tell two of the three harmonics of degree 1 apart, and so do centers on one great
/// circle. The kernel has the other columns.
#[test]
fn the_centers_decide_how_many_harmonics_stand_beside_the_kernel() {
    let equator = |tilt: f64| {
        array![[-tilt, -2.4], [0.0, -1.1], [tilt, 0.2], [-tilt, 1.5], [tilt, 2.8]]
    };
    for (centers, harmonics) in [
        (places(), 3),
        (array![[-0.6, -0.4], [0.8, 1.7]], 2),
        (array![[-0.8, -0.2], [0.1, 2.1], [0.9, -1.3]], 3),
        (equator(0.0), 2),
    ] {
        let spec = kernel(centers.clone(), 2, SOBOLEV);
        let basis = WahbaBasis::new(centers.clone(), &spec).expect("a basis");
        assert_eq!(basis.harmonics.len(), harmonics);
        assert_eq!(basis.kernel_basis.ncols(), centers.nrows() - harmonics);

        let complete = spherical_harmonics(centers.view(), 1, true, 0).index_axis_move(Axis(2), 0);
        let design = basis.design(basis.center_kernel.view(), complete.view());
        let (kernel, low) = design.view().split_at(Axis(1), centers.nrows() - harmonics);
        assert_eq!(low, complete.select(Axis(1), &basis.harmonics));
        assert!(largest(&low.t().dot(&basis.kernel_basis)) < 1e-13);
        assert!(largest(&low.t().dot(&kernel)) < 1e-13);

        let slopes = spherical_spline_partials(points().view(), &spec, 1).expect("slopes");
        let complete = spherical_harmonics(points().view(), 1, true, 1);
        assert_eq!(
            slopes.slice(s![.., centers.nrows() - harmonics.., ..]),
            complete.select(Axis(1), &basis.harmonics)
        );
    }
    let spec = kernel(equator(1e-10), 2, SOBOLEV);
    let near = spherical_spline_partials(points().view(), &spec, 0).expect("a basis");
    assert!(near.iter().all(|value| value.is_finite()));
}

/// The first penalty is `cᵀKc` with nothing added to the coefficients. The second one is the sum
/// of the squares at the centers of the functions that the first leaves free.
#[test]
fn a_kernel_basis_penalizes_functions_and_not_coefficients() {
    let mut spec = kernel(places(), 2, SOBOLEV);
    spec.double_penalty = true;
    let built = build_spherical_spline_basis(places().view(), &spec).expect("a basis");
    let [roughness, free] = built.active_penalties.as_slice() else {
        panic!("{} penalties", built.active_penalties.len());
    };
    let basis = WahbaBasis::new(places(), &spec).expect("the same basis");
    let gap = &roughness.matrix * roughness.info.normalization_scale - basis.roughness();
    assert!(largest(&gap) < 1e-12);
    let design = built.design.to_dense();
    let low = s![.., 5..];
    let gap = &free.matrix * free.info.normalization_scale - design.t().dot(&design);
    assert!(largest(&gap.slice(low)) < 2e-9);
    // The search for the free functions in the spectrum finds the harmonics and has the same ridge.
    let searched =
        function_space_nullspace_shrinkage(&basis.roughness(), &design.t().dot(&design))
            .expect("a spectrum")
            .expect("free functions");
    let gap = &free.matrix * free.info.normalization_scale - &searched;
    assert!(largest(&gap) < 1e-8 * largest(&searched));
}

/// Whatever the columns are, a function keeps its values, its slopes and its penalties.
#[test]
fn a_saved_transform_changes_nothing_but_the_columns() {
    for mut spec in [kernel(places(), 2, SOBOLEV), harmonic(2)] {
        spec.double_penalty = true;
        let build = |spec: &SphericalSplineBasisSpec| {
            build_spherical_spline_basis(places().view(), spec).expect("a basis")
        };
        let slopes = |spec: &SphericalSplineBasisSpec| {
            spherical_spline_partials(points().view(), spec, 1)
                .expect("slopes")
                .index_axis_move(Axis(2), 1)
        };
        let (own, own_slopes) = (build(&spec), slopes(&spec));
        let transform = Array2::from_shape_fn((8, 8), |(i, j)| match j.checked_sub(i) {
            Some(0) => [0.2, 3.0][i % 2],
            Some(1) => 0.07 * j as f64,
            _ => 0.0,
        });
        spec.identifiability =
            SphericalSplineIdentifiability::FrozenTransform { transform: transform.clone() };
        let saved = build(&spec);
        let same = |found: Array2<f64>, expected: Array2<f64>| {
            let (gap, size) = (largest(&(found - &expected)), largest(&expected));
            assert!(size > 0.0 && gap < 1e-7 * size, "{gap} of {size}, {:?}", spec.method);
        };
        same(saved.design.to_dense(), own.design.to_dense().dot(&transform));
        same(slopes(&spec), own_slopes.dot(&transform));
        assert_eq!((own.active_penalties.len(), saved.active_penalties.len()), (2, 2));
        for (own, saved) in own.active_penalties.iter().zip(&saved.active_penalties) {
            let own = &own.matrix * own.info.normalization_scale;
            same(
                &saved.matrix * saved.info.normalization_scale,
                transform.t().dot(&own.dot(&transform)),
            );
        }
        spec.identifiability =
            SphericalSplineIdentifiability::FrozenTransform { transform: Array2::eye(9) };
        assert!(build_spherical_spline_basis(places().view(), &spec).is_err());
    }
}

/// The harmonics have no free functions, so their second penalty holds all of them alike.
#[test]
fn the_second_penalty_of_the_harmonics_is_a_ridge() {
    let mut spec = harmonic(3);
    spec.double_penalty = true;
    let built = build_spherical_spline_basis(points().view(), &spec).expect("harmonics");
    let ridge = &built.active_penalties[1].matrix;
    assert!(ridge[[0, 0]] > 0.0);
    let even = ridge[[0, 0]] * Array2::<f64>::eye(15);
    assert!(largest(&(ridge - &even)) < 1e-15);
}

#[test]
fn a_basis_that_cannot_be_built_is_refused() {
    let one_center = kernel(array![[0.1, 0.2]], 2, SOBOLEV);
    for spec in [harmonic(0), harmonic(33), one_center, kernel(places(), 5, SOBOLEV)] {
        assert!(build_spherical_spline_basis(points().view(), &spec).is_err(), "{spec:?}");
        assert!(spherical_spline_partials(points().view(), &spec, 1).is_err(), "{spec:?}");
    }
}

#[test]
fn the_first_degree_is_the_least_with_room_for_what_the_rows_resolve() {
    for penalty_order in 1..=4 {
        for rows in [2, 8, 50, 200, 1_000, 10_000, 100_000, 1_000_000] {
            let degree = default_spherical_harmonic_degree(rows, penalty_order);
            let rank = penalized_resolution_rank(rows, 2, penalty_order);
            assert!(degree * (degree + 2) >= rank, "{rows} rows, order {penalty_order}");
            assert!(degree == 1 || (degree - 1) * (degree + 1) < rank, "{rows}, {penalty_order}");
        }
    }
    assert_eq!(default_spherical_harmonic_degree(1_000_000, 2), 10);
    assert_eq!(default_spherical_harmonic_degree(1_000_000_000, 2), 31);
    assert_eq!(default_spherical_harmonic_degree(usize::MAX, 1), SPHERICAL_HARMONIC_MAX_DEGREE);
}
