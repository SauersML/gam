//! The `curv(x1, x2)` smooth on the plane of constant curvature κ: its kernel, its
//! basis, its formula, and fits at a curvature the caller gives (#944, #1404, #2152).
//! `constant_curvature_inference` checks the curvature as an estimate.

use crate::common::{config, dataset, eta_at, fit_standard, term_spec};
use gam::basis::{
    CenterStrategy, ConstantCurvatureBasisSpec, ConstantCurvatureIdentifiability,
    build_constant_curvature_basis, constant_curvature_kernel_matrix,
};
use gam::data::EncodedDataset;
use gam::smooth::{SmoothBasisSpec, TermCollectionSpec};
use gam::terms::basis::{BasisMetadata, PenaltySource};
use gam::test_support::rng::TestRng;
use gam::{fit_from_formula, init_parallelism};
use ndarray::{Array2, array};
use std::f64::consts::TAU;

const LENGTH: f64 = 1.5;

fn chart_points() -> Array2<f64> {
    array![
        [0.05, -0.10],
        [-0.42, 0.31],
        [0.58, 0.22],
        [-0.15, -0.66],
        [0.33, 0.49],
        [-0.71, -0.05],
        [0.12, 0.07],
        [0.46, -0.39],
    ]
}

fn assert_near(what: &str, a: &Array2<f64>, b: &Array2<f64>, bound: f64) {
    assert_eq!(a.dim(), b.dim(), "{what}");
    let gap = a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert!(gap <= bound, "{what}: off by {gap:e}");
}

/// The kernel is ℓ (exp(−d/ℓ) − 1). Half the angle of the distance d has the sine
/// √κ |x − y| / √((1 + κ|x|²)(1 + κ|y|²)); this form has no cancellation, unlike the
/// arc cosine of an inner product.
#[test]
fn kernel_uses_the_distance_of_the_curved_plane() {
    let points = chart_points();
    for kappa in [-1.0_f64, -0.4, 0.0, 0.4, 1.0] {
        let kernel = constant_curvature_kernel_matrix(points.view(), points.view(), kappa, LENGTH)
            .expect("kernel");
        let expected = Array2::from_shape_fn(kernel.dim(), |(i, j)| {
            let (x, y) = (points.row(i), points.row(j));
            let gap = &x - &y;
            let chord = (gap.dot(&gap) / ((1.0 + kappa * x.dot(&x)) * (1.0 + kappa * y.dot(&y)))).sqrt();
            let root = kappa.abs().sqrt();
            let distance = match kappa.total_cmp(&0.0) {
                std::cmp::Ordering::Less => 2.0 * (root * chord).asinh() / root,
                std::cmp::Ordering::Equal => 2.0 * chord,
                std::cmp::Ordering::Greater => 2.0 * (root * chord).asin() / root,
            };
            LENGTH * (-distance / LENGTH).exp_m1()
        });
        assert_near(&format!("kernel at {kappa}"), &kernel, &expected, 1e-12);
    }
}

/// The design and the first penalty at the chart points.
fn basis(kappa: f64, ridge: bool) -> (Array2<f64>, Array2<f64>, Array2<f64>) {
    let points = chart_points();
    let spec = ConstantCurvatureBasisSpec {
        center_strategy: CenterStrategy::UserProvided(points.clone()),
        kappa,
        kappa_fixed: false,
        length_scale: LENGTH,
        length_scale_fixed: true,
        double_penalty: ridge,
        identifiability: ConstantCurvatureIdentifiability::CenterSumToZero,
    };
    let basis = build_constant_curvature_basis(points.view(), &spec).expect("basis");
    assert_eq!(basis.active_penalties.len(), 1 + usize::from(ridge));
    let primary = basis
        .active_penalties
        .iter()
        .find(|penalty| matches!(penalty.info.source, PenaltySource::Primary))
        .expect("the kernel penalty");
    let BasisMetadata::ConstantCurvature {
        centers,
        kappa: kept,
        length_scale,
        constraint_transform: Some(transform),
    } = &basis.metadata
    else {
        panic!("not a constant-curvature basis with a constraint: {:?}", basis.metadata);
    };
    assert_eq!((centers, *kept, *length_scale), (&points, kappa, LENGTH));
    (basis.design.to_dense(), primary.matrix.clone(), transform.clone())
}

/// The design is K z and the penalty zᵀ K z, unscaled, with one K at the stated range.
#[test]
fn design_and_penalty_come_from_one_kernel_matrix() {
    let points = chart_points();
    for kappa in [-0.4, 0.4] {
        let kernel = constant_curvature_kernel_matrix(points.view(), points.view(), kappa, LENGTH)
            .expect("kernel");
        for ridge in [false, true] {
            let (design, penalty, z) = basis(kappa, ridge);
            assert_eq!(z.ncols(), points.nrows() - 1);
            assert!(z.sum_axis(ndarray::Axis(0)).iter().all(|sum| sum.abs() < 1e-10));
            assert_near("design", &design, &kernel.dot(&z), 1e-10);
            assert_near("penalty", &penalty, &z.t().dot(&kernel).dot(&z), 1e-10);
        }
    }
}

#[test]
fn basis_is_continuous_through_kappa_zero() {
    let [below, flat, above] = [-1e-6, 0.0, 1e-6].map(|kappa| basis(kappa, false));
    for side in [&below, &above] {
        assert_near("design", &side.0, &flat.0, 1e-5);
        assert_near("penalty", &side.1, &flat.1, 1e-5);
    }
    assert_near("mean of both sides", &((&below.0 + &above.0) * 0.5), &flat.0, 1e-9);
}

/// 400 rows of `truth` and a little noise at points that `place` draws.
fn surface(
    n: usize,
    seed: u64,
    mut place: impl FnMut(&mut TestRng) -> [f64; 2],
    truth: impl Fn(f64, f64) -> f64,
) -> (EncodedDataset, [Vec<f64>; 3]) {
    let mut rng = TestRng::new(seed);
    let mut columns = [(); 4].map(|()| Vec::with_capacity(n));
    for _ in 0..n {
        let [a, b] = place(&mut rng);
        let value = truth(a, b);
        for (column, v) in columns.iter_mut().zip([a, b, value, value + 0.05 * (rng.unit() - 0.5)]) {
            column.push(v);
        }
    }
    let [x1, x2, value, y] = columns;
    (dataset(&[("y", &y), ("x1", &x1), ("x2", &x2)]), [x1, x2, value])
}

fn square(half: f64) -> impl FnMut(&mut TestRng) -> [f64; 2] {
    move |rng| [half * (2.0 * rng.unit() - 1.0), half * (2.0 * rng.unit() - 1.0)]
}

/// The share of the variance of the truth that a fit recovers.
fn recovered(formula: &str, (data, [x1, x2, truth]): &(EncodedDataset, [Vec<f64>; 3])) -> f64 {
    let fit = fit_standard(formula, data, &config("gaussian"));
    let fitted = eta_at(&fit, 3, &[(1, x1), (2, x2)]);
    let mean = truth.iter().sum::<f64>() / truth.len() as f64;
    let missed: f64 = fitted.iter().zip(truth).map(|(a, b)| (a - b).powi(2)).sum();
    1.0 - missed / truth.iter().map(|v| (v - mean).powi(2)).sum::<f64>()
}

/// The flat smooth stays close to the Matérn one with the same centers.
#[test]
fn kappa_zero_fit_recovers_planted_flat_signal() {
    init_parallelism();
    let data = surface(400, 944, square(0.8), |a, b| (2.0 * a).sin() + (2.0 * b).cos());
    let curved = recovered("y ~ curv(x1, x2, centers=30)", &data);
    let matern = recovered("y ~ matern(x1, x2, centers=30)", &data);
    assert!(curved > 0.9 && curved > matern - 0.05, "R² {curved}, Matérn {matern}");
}

/// A linear function on the sphere, seen in the chart.
#[test]
fn kappa_one_fit_recovers_planted_spherical_signal() {
    init_parallelism();
    let disk = |rng: &mut TestRng| {
        let (radius, angle) = (0.9 * rng.unit().sqrt(), TAU * rng.unit());
        [radius * angle.cos(), radius * angle.sin()]
    };
    let data = surface(400, 945, disk, |a, b| {
        let square = a * a + b * b;
        (1.0 - square + a) / (1.0 + square)
    });
    let curved = recovered("y ~ curv(x1, x2, kappa=1, centers=30)", &data);
    assert!(curved > 0.9, "R² {curved}");
}

fn curvature(spec: &TermCollectionSpec) -> &ConstantCurvatureBasisSpec {
    match &spec.smooth_terms[0].basis {
        SmoothBasisSpec::ConstantCurvature { spec, .. } => spec,
        other => panic!("not a constant-curvature term: {other:?}"),
    }
}

/// The fit once replaced a given curvature by its own estimate.
#[test]
fn a_given_curvature_is_kept_and_an_omitted_one_is_free() {
    init_parallelism();
    let (data, _) = surface(600, 2152, square(0.3), |a, b| (4.0 * a).sin() * (4.0 * b).cos());
    let fit = |formula: &str| fit_standard(formula, &data, &config("gaussian")).resolvedspec;
    for kappa in [3.0, 0.0, -3.0] {
        let spec = fit(&format!("y ~ curv(x1, x2, kappa={kappa}, centers=20)"));
        let spec = curvature(&spec);
        assert!(spec.kappa_fixed && spec.kappa == kappa, "{kappa} became {}", spec.kappa);
    }
    assert!(!curvature(&fit("y ~ curv(x1, x2, centers=20)")).kappa_fixed);
    // The chart of κ = −50 ends at |x|² = 0.02.
    let formula = "y ~ curv(x1, x2, kappa=-50, centers=20)";
    assert!(fit_from_formula(formula, &data, &config("gaussian")).is_err());
}

#[test]
fn the_formula_builds_the_term() {
    let points = chart_points();
    let [x1, x2] = [0, 1].map(|column| points.column(column).to_vec());
    let y: Vec<f64> = (1..=points.nrows()).map(|i| i as f64).collect();
    let data = dataset(&[("y", &y), ("x1", &x1), ("x2", &x2)]);
    let spec = term_spec("y ~ curv(x1, x2, kappa=0.5, centers=4)", &data).expect("term");
    assert_eq!(spec.smooth_terms.len(), 1);
    let term = curvature(&spec);
    assert_eq!((term.kappa, term.length_scale), (0.5, 0.0), "a length of 0 means automatic");
    assert!(matches!(term.center_strategy, CenterStrategy::FarthestPoint { num_centers: 4 }));
    // A ridge would fit the data at any curvature (#1464).
    assert!(!term.double_penalty && !ConstantCurvatureBasisSpec::default().double_penalty);
    for formula in ["y ~ curv(x1, x2)", "y ~ s(x1, x2, bs=\"curv\")"] {
        assert_eq!(curvature(&term_spec(formula, &data).expect(formula)).kappa, 0.0);
    }
    for (term, message) in [
        ("curvature(x1, x2)", "unknown term function `curvature`; use `curv()`"),
        ("constant_curvature(x1, x2)", "unknown term function `constant_curvature`; use `curv()`"),
        ("mkappa(x1, x2)", "unknown term function `mkappa`; use `curv()`"),
        ("s(x1, x2, bs=\"curvature\")", "unknown smooth type `curvature`; use `curv`"),
        ("s(x1, x2, bs=\"mkappa\")", "unknown smooth type `mkappa`; use `curv`"),
    ] {
        let error = term_spec(&format!("y ~ {term}"), &data).expect_err(term);
        assert!(error.contains(message), "`{term}`: {error}");
    }
}
