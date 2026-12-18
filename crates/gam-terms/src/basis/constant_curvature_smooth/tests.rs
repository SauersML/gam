use super::*;
use gam_linalg::faer_ndarray::FaerEigh;
use ndarray::array;

/// In a disk of radius 0.45, which every curvature here has room for.
fn centers() -> Array2<f64> {
    array![
        [0.10, 0.05],
        [-0.20, 0.15],
        [0.30, -0.10],
        [-0.05, -0.25],
        [0.22, 0.20],
        [-0.30, -0.05],
        [0.05, 0.30],
        [-0.15, 0.10]
    ]
}

fn rows() -> Array2<f64> {
    Array2::from_shape_fn((40, 2), |(row, column)| {
        let turn = row as f64 * [0.618034, 0.754878][column];
        0.8 * (turn.fract() - 0.5)
    })
}

fn spec(kappa: f64, length_scale: f64) -> ConstantCurvatureBasisSpec {
    ConstantCurvatureBasisSpec {
        center_strategy: CenterStrategy::UserProvided(centers()),
        kappa,
        length_scale,
        ..Default::default()
    }
}

/// The transform, the design and the penalty.
fn build(spec: &ConstantCurvatureBasisSpec) -> (Array2<f64>, Array2<f64>, Array2<f64>) {
    let built = build_constant_curvature_basis(rows().view(), spec).expect("a basis");
    let BasisMetadata::ConstantCurvature { constraint_transform: Some(transform), .. } =
        built.metadata
    else {
        panic!("the metadata of another basis");
    };
    let [penalty] = built.active_penalties.as_slice() else {
        panic!("{} penalties", built.active_penalties.len());
    };
    (transform, built.design.to_dense(), penalty.matrix.clone())
}

/// `−d_κ` between points and the centers.
fn minus_distance(points: &Array2<f64>, kappa: f64) -> Array2<f64> {
    let (centers, manifold) = (centers(), ConstantCurvature::new(2, kappa));
    Array2::from_shape_fn((points.nrows(), centers.nrows()), |(row, column)| {
        -manifold.distance(points.row(row), centers.row(column)).expect("a distance")
    })
}

/// The largest difference, in parts of the largest entry.
fn gap(found: &Array2<f64>, expected: &Array2<f64>) -> f64 {
    let largest = |values: &Array2<f64>| values.iter().fold(0.0_f64, |most, v| most.max(v.abs()));
    largest(&(found - expected)) / largest(expected)
}

/// With coefficients that sum to zero the kernel is `ℓ·exp(−d/ℓ)`, for the design and the penalty
/// alike. At a large range it is `−d`, and the penalty stays positive definite.
#[test]
fn design_and_penalty_are_one_exponential_kernel() {
    for kappa in [-1.2, -0.4, 0.0, 0.4, 1.2] {
        let (rows, centers) = (minus_distance(&rows(), kappa), minus_distance(&centers(), kappa));
        for length_scale in [0.25_f64, 1.0, 16.0, 1e3, 1e5, 1e7, 1e9] {
            let (z, design, penalty) = build(&spec(kappa, length_scale));
            let large = length_scale > 100.0;
            let kernel = |minus_distance: &Array2<f64>| {
                minus_distance.mapv(|d| if large { d } else { length_scale * (d / length_scale).exp() })
            };
            let tolerance = if large { 3.0 / length_scale } else { 1e-12 };
            let what = format!("κ = {kappa}, ℓ = {length_scale}");
            let error = gap(&design, &kernel(&rows).dot(&z));
            assert!(error < tolerance, "{what}: the design is off by {error:e}");
            let error = gap(&penalty, &z.t().dot(&kernel(&centers).dot(&z)));
            assert!(error < tolerance, "{what}: the penalty is off by {error:e}");
            let (eigenvalues, _) = penalty.eigh(faer::Side::Lower).expect("eigenvalues");
            let largest = eigenvalues.iter().fold(0.0_f64, |most, &value| most.max(value));
            assert!(eigenvalues.iter().all(|&value| value > 1e-10 * largest), "{what}");
        }
    }
}

/// The second derivative in both is a difference in `η` of the first one in `κ`, so an error that
/// is symmetric in them would show.
#[test]
fn derivatives_match_differences_in_the_curvature_and_the_range() {
    let step = 1e-5;
    for (kappa, eta) in
        [(-1.5, -1.5), (-0.5, 0.4), (-1e-7, -0.3), (0.0, -0.3), (1e-7, 1.0), (0.8, -1.5), (1.7, 3.0)]
    {
        let spec = |kappa: f64, eta: f64| ConstantCurvatureBasisSpec {
            center_strategy: CenterStrategy::FarthestPoint { num_centers: 6 },
            ..spec(kappa, f64::exp(eta))
        };
        let jets = |kappa, eta| {
            build_constant_curvature_basis_psi_derivatives(rows().view(), &spec(kappa, eta))
                .expect("derivatives")
        };
        let slope = |ahead: Array2<f64>, behind: Array2<f64>| (ahead - behind) / (2.0 * step);
        let exact = jets(kappa, eta);
        let [(_, x_more, s_more), (_, x_less, s_less)] =
            [step, -step].map(|by| build(&spec(kappa + by, eta)));
        let [(_, x_longer, s_longer), (_, x_shorter, s_shorter)] =
            [step, -step].map(|by| build(&spec(kappa, eta + by)));
        let [more, less] = [step, -step].map(|by| jets(kappa + by, eta));
        let [longer, shorter] = [step, -step].map(|by| jets(kappa, eta + by));
        for (what, exact, numeric) in [
            ("design, κ", &exact.design_kappa, slope(x_more, x_less)),
            ("design, η", &exact.design_eta, slope(x_longer, x_shorter)),
            ("design, κκ", &exact.design_kappa2, slope(more.design_kappa, less.design_kappa)),
            ("design, κη", &exact.design_kappa_eta, slope(longer.design_kappa, shorter.design_kappa)),
            ("design, ηη", &exact.design_eta2, slope(longer.design_eta, shorter.design_eta)),
            ("penalty, κ", &exact.penalty_kappa, slope(s_more, s_less)),
            ("penalty, η", &exact.penalty_eta, slope(s_longer, s_shorter)),
            ("penalty, κκ", &exact.penalty_kappa2, slope(more.penalty_kappa, less.penalty_kappa)),
            ("penalty, κη", &exact.penalty_kappa_eta, slope(longer.penalty_kappa, shorter.penalty_kappa)),
            ("penalty, ηη", &exact.penalty_eta2, slope(longer.penalty_eta, shorter.penalty_eta)),
        ] {
            let error = gap(exact, &numeric);
            assert!(error < 1e-5, "{what} at κ = {kappa}, η = {eta}: off by {error:e}");
        }
        let alone =
            build_constant_curvature_basis_kappa_derivatives(rows().view(), &spec(kappa, eta))
                .expect("derivatives");
        let DesignPsiDerivatives::Matrices(design) = &alone.design else {
            panic!("the curvature has matrices");
        };
        assert_eq!(design.get(PsiDerivative::First(0)), Some(&exact.design_kappa));
        assert_eq!(design.get(PsiDerivative::Second(0, 0)), Some(&exact.design_kappa2));
        let penalties = alone.penalties[0].each_ref().map(|penalties| &penalties[0].matrix);
        assert_eq!(penalties, [&exact.penalty_kappa, &exact.penalty_kappa2]);
    }
}

/// At the short end `exp(−2d/ℓ)` still changes a 1, and at half of it no longer. At the long end
/// the kernel is its limit up to `√ε`, and at a tenth of it not yet.
#[test]
fn the_ranges_end_where_nothing_more_can_be_computed() {
    let (least, largest) =
        constant_curvature_evaluated_scale_span(rows().view(), centers().view()).expect("a span");
    let (low, high) =
        constant_curvature_length_scale_bounds(rows().view(), centers().view()).expect("bounds");
    let start = realized_constant_curvature_length_scale(centers().view(), 0.0).expect("a range");
    assert!(0.0 < least && low < start && start < largest && largest < high);
    let far_entry = |length_scale: f64| 1.0 + (-2.0 * largest / length_scale).exp();
    assert!(far_entry(low) > 1.0 && far_entry(0.5 * low) == 1.0);
    let to_limit = |length_scale: f64| (kernel(largest, length_scale) + largest) / largest;
    let root = f64::EPSILON.sqrt();
    assert!(to_limit(high) <= 1.01 * root && to_limit(0.1 * high) > root);

    let one_place = array![[0.3, -0.2], [0.3, -0.2]];
    assert!(constant_curvature_length_scale_bounds(one_place.view(), one_place.view()).is_err());
    assert!(realized_constant_curvature_length_scale(one_place.view(), 0.0).is_err());
}

/// Data-driven centers have the origin among them, and given ones stay as they are.
#[test]
fn one_center_is_the_origin_unless_the_centers_were_given() {
    let at_origin = |spec: &ConstantCurvatureBasisSpec| {
        let centers = constant_curvature_realized_centers(rows().view(), spec).expect("centers");
        centers.outer_iter().filter(|center| center.iter().all(|value| *value == 0.0)).count()
    };
    let mut spec = spec(0.0, 1.0);
    assert_eq!(at_origin(&spec), 0);
    for strategy in
        [CenterStrategy::FarthestPoint { num_centers: 6 }, CenterStrategy::EqualMass { num_centers: 6 }]
    {
        spec.center_strategy = strategy;
        assert_eq!(at_origin(&spec), 1);
        spec.center_strategy = CenterStrategy::Auto(Box::new(spec.center_strategy));
        assert_eq!(at_origin(&spec), 1);
    }
}

#[test]
fn points_outside_the_space_are_refused_with_their_row() {
    let mut rows = rows();
    rows.row_mut(3).assign(&array![0.9, 0.0]);
    let Err(refused) = build_constant_curvature_basis(rows.view(), &spec(-1.5, 1.0)) else {
        panic!("a point outside the ball");
    };
    let refused = refused.to_string();
    assert!(refused.contains("row 3") && refused.contains("kappa=-1.5"), "{refused}");
    assert!(build_constant_curvature_basis(rows.view(), &spec(-1.0, 1.0)).is_ok());
}
