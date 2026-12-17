use crate::common::{dataset, term_spec};
use gam::basis::{
    BasisBuildResult, CenterStrategy, PenaltySource, SphereMethod, SphereWahbaKernel,
    SphericalSplineBasisSpec, build_spherical_spline_basis, spherical_spline_design_jet,
};
use gam::terms::basis::BasisMetadata;
use gam::terms::smooth::SmoothBasisSpec;
use ndarray::{Array2, Axis, array, concatenate, s};

/// Latitudes and longitudes in degrees.
fn points() -> Array2<f64> {
    array![[-80.0, -170.0], [-40.0, -60.0], [0.0, 0.0], [35.0, 80.0], [70.0, 160.0]]
}

fn penalty(basis: &BasisBuildResult, source: PenaltySource) -> &Array2<f64> {
    let found = basis.active_penalties.iter().find(|penalty| penalty.info.source == source);
    &found.unwrap_or_else(|| panic!("no {source:?} penalty")).matrix
}

fn harmonic(penalty_order: usize, degree: usize) -> SphericalSplineBasisSpec {
    SphericalSplineBasisSpec {
        center_strategy: CenterStrategy::FarthestPoint { num_centers: 0 },
        penalty_order,
        double_penalty: false,
        radians: false,
        method: SphereMethod::Harmonic,
        max_degree: Some(degree),
        wahba_kernel: Default::default(),
        identifiability: Default::default(),
        adaptive_degree: false,
    }
}

fn kernel(wahba_kernel: SphereWahbaKernel, penalty_order: usize) -> SphericalSplineBasisSpec {
    SphericalSplineBasisSpec {
        center_strategy: CenterStrategy::UserProvided(points()),
        method: SphereMethod::Wahba,
        max_degree: None,
        wahba_kernel,
        ..harmonic(penalty_order, 0)
    }
}

/// The second penalty is for what the first leaves free. It once was on the functions that the
/// first one already has (#1476).
#[test]
fn spherical_basis_builds_raw_wahba_design_and_penalties() {
    let data = points();
    let spec =
        SphericalSplineBasisSpec { double_penalty: true, ..kernel(Default::default(), 2) };
    let basis = build_spherical_spline_basis(data.view(), &spec).expect("Wahba basis");
    assert_eq!((basis.design.nrows(), basis.design.ncols()), (5, 5));
    assert_eq!(basis.active_penalties.len(), 2);
    for source in [PenaltySource::Primary, PenaltySource::DoublePenaltyNullspace] {
        assert_eq!(penalty(&basis, source).dim(), (5, 5));
    }
    let norm = |matrix: &Array2<f64>| matrix.iter().map(|v| v * v).sum::<f64>().sqrt();
    let [first, second] = [PenaltySource::Primary, PenaltySource::DoublePenaltyNullspace]
        .map(|source| penalty(&basis, source));
    let sizes = norm(first) * norm(second);
    assert!(sizes > 0.0 && norm(&second.dot(first)) < 1e-8 * sizes, "both penalize a function");
    let BasisMetadata::Sphere {
        centers,
        penalty_order: 2,
        method: SphereMethod::Wahba,
        max_degree: None,
        wahba_kernel,
        constraint_transform: Some(transform),
    } = basis.metadata
    else {
        panic!("the metadata are {:?}", basis.metadata);
    };
    assert_eq!((centers, wahba_kernel), (data, Default::default()));
    let gap = &transform - &Array2::<f64>::eye(5);
    assert!(gap.iter().all(|v| v.abs() < 1e-12), "the coefficients are not raw: {transform}");
}

/// The farthest-point center counts of the sphere terms on five rows.
fn centers(formula: &str) -> Vec<usize> {
    let [lat, lon] = [0, 1].map(|column| points().column(column).to_vec());
    let data = dataset(&[("y", &[1.0, 2.0, 3.0, 4.0, 5.0]), ("lat", &lat), ("lon", &lon)]);
    let spec = term_spec(formula, &data).unwrap_or_else(|error| panic!("`{formula}`: {error}"));
    let count = |basis: &SmoothBasisSpec| {
        let SmoothBasisSpec::Sphere { spec, .. } = basis else {
            panic!("`{formula}` builds {basis:?}");
        };
        // A count that nobody gave is wrapped.
        let strategy = match &spec.center_strategy {
            CenterStrategy::Auto(inner) => inner.as_ref(),
            other => other,
        };
        match strategy {
            CenterStrategy::FarthestPoint { num_centers } => *num_centers,
            other => panic!("`{formula}` has the centers {other:?}"),
        }
    };
    spec.smooth_terms.iter().map(|term| count(&term.basis)).collect()
}

/// Order 4 needs 30 centers, which is only the default: a given count is kept (#3149).
#[test]
fn sphere_formulas_build_sphere_terms_with_the_right_centers() {
    assert_eq!(centers("y ~ sphere(lat, lon, k=4) + s(lat, lon, bs=\"sphere\", k=4)"), [4, 4]);
    let given = "y ~ sphere(lat, lon, k=25, penalty_order=4, method=sobolev) \
                 + sphere(lat, lon, k=25, penalty_order=2, method=sobolev)";
    assert_eq!(centers(given), [25, 25]);
    let default = centers(
        "y ~ sphere(lat, lon, penalty_order=4, method=sobolev) \
         + sphere(lat, lon, penalty_order=2, method=sobolev)",
    );
    assert!(default[0] == 30 && default[1] < 30, "{default:?}");
}

/// Degree L gives L (L + 2) functions, and the penalty of one of degree l is the eigenvalue
/// l (l + 1) of the Laplace operator to the power of the order. Unlike other penalties it is
/// not scaled to norm 1.
#[test]
fn harmonic_penalty_holds_the_powers_of_the_laplace_eigenvalues() {
    for order in [1, 2, 4] {
        let basis =
            build_spherical_spline_basis(points().view(), &harmonic(order, 3)).expect("harmonics");
        assert_eq!((basis.design.ncols(), basis.active_penalties.len()), (15, 1));
        let penalty = penalty(&basis, PenaltySource::Primary);
        let off = penalty.indexed_iter().filter(|((i, j), _)| i != j);
        assert!(off.into_iter().all(|(_, v)| v.abs() < 1e-12), "not diagonal: {penalty}");
        for (place, degree) in [(0, 1), (3, 2), (8, 3)] {
            let expected = f64::from(degree * (degree + 1)).powi(order as i32);
            let gap = (penalty[[place, place]] / expected - 1.0).abs();
            assert!(gap < 1e-9, "order {order}, degree {degree}: {}", penalty[[place, place]]);
        }
    }
    let error = build_spherical_spline_basis(points().view(), &harmonic(0, 2));
    let error = error.expect_err("order 0");
    assert!(error.to_string().contains("penalty_order"), "{error}");
}

/// A turn about the axis mixes the harmonics of each degree and keeps the row Gram matrix,
/// also at the poles.
#[test]
fn spherical_harmonic_basis_rotation_invariant_gram_under_longitude_shift() {
    let gram = |shift: f64| {
        let poles = array![[-90.0, 10.0], [89.999, -180.0], [90.0, 170.0]];
        let mut data = concatenate![Axis(0), points(), poles];
        let turned = |lon: f64| (lon + shift + 180.0).rem_euclid(360.0) - 180.0;
        data.column_mut(1).mapv_inplace(turned);
        let design = build_spherical_spline_basis(data.view(), &harmonic(2, 3))
            .expect("harmonics")
            .design
            .to_dense();
        design.dot(&design.t())
    };
    let gap = gram(0.0) - gram(47.0);
    assert!(gap.iter().all(|v| v.abs() < 1e-10), "{gap}");
}

#[test]
fn spherical_harmonic_basis_accepts_non_contiguous_views() {
    let padded = Array2::from_shape_fn((6, 3), |(i, j)| [15.0 * i as f64 - 40.0, 30.0, 7.0][j]);
    let data = padded.slice(s![..;2, 0..2]);
    assert!(!data.is_standard_layout());
    let basis = build_spherical_spline_basis(data, &harmonic(2, 2)).expect("harmonics");
    assert_eq!((basis.design.nrows(), basis.design.ncols()), (3, 8));
}

/// Order 1 has no kernel without a limit on the degrees (#2475).
#[test]
fn the_derivatives_of_the_sphere_bases_match_differences() {
    const STEP: f64 = 1e-6;
    let at = array![[10.0, 20.0], [-25.0, 70.0], [40.0, -110.0], [-5.0, 150.0], [55.0, 5.0]];
    for spec in [
        kernel(SphereWahbaKernel::SobolevTruncated { lmax: 32 }, 1),
        kernel(SphereWahbaKernel::Sobolev, 2),
        kernel(SphereWahbaKernel::Sobolev, 3),
        harmonic(2, 2),
        harmonic(2, 3),
    ] {
        let slopes = spherical_spline_design_jet(at.view(), &spec).expect("derivatives");
        for axis in 0..2 {
            let moved = |by: f64| {
                let mut at = at.clone();
                at.column_mut(axis).mapv_inplace(|angle| angle + by);
                build_spherical_spline_basis(at.view(), &spec).expect("a basis").design.to_dense()
            };
            let expected = (moved(STEP) - moved(-STEP)) / (2.0 * STEP);
            let slopes = slopes.index_axis(Axis(2), axis);
            assert_eq!(slopes.dim(), expected.dim());
            for (slope, expected) in slopes.iter().zip(&expected) {
                let limit = f64::max(1e-9, 1e-4 * slope.abs().max(expected.abs()));
                let gap = (slope - expected).abs();
                assert!(gap < limit, "{slope} and {expected} on axis {axis} of {spec:?}");
            }
        }
    }
}
