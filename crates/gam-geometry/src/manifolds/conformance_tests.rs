//! The axioms of [`RiemannianManifold`], checked for every manifold of one inventory.
//!
//! The trait has two defaults that are right only for a flat manifold: `project_tangent` is
//! the identity and `exp_map_vjp` returns the cotangent twice. A curved manifold that inherits
//! one gives a finite, well-shaped and wrong mean or gradient, so the axioms are checked here
//! and not left to the file of each manifold. [`random_point`] matches every variant of
//! [`ManifoldSpec`]: a new one does not compile until it has a case.
//!
//! A Grassmann point is a subspace: `Y` and `YR` with `R ∈ O(k)` are one point, so points of
//! `Gr(k, n)` are compared through their projectors `YYᵀ`. The logarithm of a pair past the
//! injectivity radius is refused; a test that skips such pairs asserts that some were left.

use gam_linalg::faer_ndarray::{FaerQr, definite_cholesky};
use ndarray::{Array1, Array2, ArrayView1};

use crate::manifold::{
    GeometryError, GeometryResult, ManifoldSpec, RiemannianManifold, dot, flatten,
    from_flat, inverse, symmetric_eigen, norm,
};

// ---------------------------------------------------------------------------
// Deterministic sampling
// ---------------------------------------------------------------------------

/// Xorshift64 and Box–Muller, the same draws in every run.
pub(super) struct Rng(u64);

impl Rng {
    pub(super) fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    pub(super) fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1.0e-300);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    pub(super) fn gaussian_vec(&mut self, n: usize) -> Array1<f64> {
        Array1::from_shape_fn(n, |_| self.normal())
    }

    fn angle(&mut self) -> f64 {
        (self.uniform() - 0.5) * std::f64::consts::TAU
    }

    fn orthogonal(&mut self, k: usize) -> Array2<f64> {
        let a = Array2::from_shape_fn((k, k), |_| self.normal());
        a.qr().expect("QR of a Gaussian matrix").0
    }
}

const SEED: u64 = 0x2545_F491_4F6C_DD1D;
const TRIALS: usize = 40;

/// Every [`ManifoldSpec`] variant and the shapes where the implementations branch: `k == 1`
/// (both frame manifolds delegate to the sphere), `k == n` and `1 < k < n`.
fn inventory() -> Vec<(&'static str, ManifoldSpec)> {
    use ManifoldSpec::*;
    vec![
        ("Euclidean(3)", Euclidean { dim: 3 }),
        ("Euclidean(0)", Euclidean { dim: 0 }),
        ("Circle", Circle),
        ("Sphere(0)", Sphere { intrinsic_dim: 0 }),
        ("Sphere(1)", Sphere { intrinsic_dim: 1 }),
        ("Sphere(2)", Sphere { intrinsic_dim: 2 }),
        ("Sphere(4)", Sphere { intrinsic_dim: 4 }),
        ("Torus(3)", Torus { dim: 3 }),
        ("Gr(1,1)", Grassmann { k: 1, n: 1 }),
        ("Gr(1,4)", Grassmann { k: 1, n: 4 }),
        ("Gr(2,5)", Grassmann { k: 2, n: 5 }),
        ("Gr(3,6)", Grassmann { k: 3, n: 6 }),
        ("Gr(4,5)", Grassmann { k: 4, n: 5 }),
        ("Gr(3,3)", Grassmann { k: 3, n: 3 }),
        ("St(1,1)", Stiefel { k: 1, n: 1 }),
        ("St(1,4)", Stiefel { k: 1, n: 4 }),
        ("St(2,5)", Stiefel { k: 2, n: 5 }),
        ("St(3,4)", Stiefel { k: 3, n: 4 }),
        ("St(4,5)", Stiefel { k: 4, n: 5 }),
        ("St(3,3)", Stiefel { k: 3, n: 3 }),
        ("Spd(1)", Spd { n: 1 }),
        ("Spd(2)", Spd { n: 2 }),
        ("Spd(3)", Spd { n: 3 }),
        ("Spd(5)", Spd { n: 5 }),
        ("Hyperbolic(1)", Poincare { dim: 1, curvature: -1.0 }),
        ("Hyperbolic(3)", Poincare { dim: 3, curvature: -0.4 }),
        ("Product[]", Product { parts: vec![] }),
        ("Product[Circle,E2]", Product { parts: vec![Circle, Euclidean { dim: 2 }] }),
        (
            "Product[S2,Spd2]",
            Product { parts: vec![Sphere { intrinsic_dim: 2 }, Spd { n: 2 }] },
        ),
    ]
}

/// Draw a point of `spec`, in the ambient coordinates its manifold expects.
fn random_point(spec: &ManifoldSpec, rng: &mut Rng) -> Array1<f64> {
    match spec {
        ManifoldSpec::Euclidean { dim } => rng.gaussian_vec(*dim),
        ManifoldSpec::Poincare { dim, curvature } => {
            let v = rng.gaussian_vec(*dim);
            let radius = 0.7 * rng.uniform() / (-curvature).sqrt();
            let scale = radius / norm(v.view());
            v * scale
        }
        ManifoldSpec::Circle => Array1::from(vec![rng.angle()]),
        ManifoldSpec::Sphere { intrinsic_dim } => {
            let v = rng.gaussian_vec(intrinsic_dim + 1);
            let scale = norm(v.view());
            v / scale
        }
        ManifoldSpec::Torus { dim } => Array1::from_shape_fn(*dim, |_| rng.angle()),
        ManifoldSpec::Grassmann { k, n } | ManifoldSpec::Stiefel { k, n } => {
            let a = Array2::from_shape_fn((*n, *k), |_| rng.normal());
            flatten(&a.qr().expect("QR of a Gaussian matrix").0)
        }
        ManifoldSpec::Spd { n } => {
            // A Aᵀ + n·I: symmetric by construction and diagonally dominant
            // enough to stay comfortably inside the cone.
            let a = Array2::from_shape_fn((*n, *n), |_| rng.normal());
            let mut p = a.dot(&a.t());
            for i in 0..*n {
                p[[i, i]] += *n as f64;
            }
            flatten(&p)
        }
        ManifoldSpec::Product { parts } => {
            let mut out: Vec<f64> = Vec::new();
            for part in parts {
                out.extend(random_point(part, rng).iter().copied());
            }
            Array1::from(out)
        }
    }
}

/// How far `x` is from the constraint of `spec`: `‖x‖ − 1`, `max|YᵀY − I|`, asymmetry.
fn on_manifold_defect(spec: &ManifoldSpec, x: &Array1<f64>) -> f64 {
    match spec {
        ManifoldSpec::Euclidean { .. } | ManifoldSpec::Circle | ManifoldSpec::Torus { .. } => 0.0,
        ManifoldSpec::Sphere { .. } => (norm(x.view()) - 1.0).abs(),
        ManifoldSpec::Poincare { curvature, .. } => {
            f64::from(x.dot(x) * -curvature >= 1.0)
        }
        ManifoldSpec::Grassmann { k, n } | ManifoldSpec::Stiefel { k, n } => {
            let y = from_flat(x.view(), *n, *k).expect("frame shape");
            let gram = y.t().dot(&y);
            let mut worst = 0.0_f64;
            for i in 0..*k {
                for j in 0..*k {
                    let want = if i == j { 1.0 } else { 0.0 };
                    worst = worst.max((gram[[i, j]] - want).abs());
                }
            }
            worst
        }
        ManifoldSpec::Spd { n } => {
            let a = from_flat(x.view(), *n, *n).expect("spd shape");
            let mut worst = 0.0_f64;
            for i in 0..*n {
                for j in 0..*n {
                    worst = worst.max((a[[i, j]] - a[[j, i]]).abs());
                }
            }
            // Definiteness is a yes/no property, so a failed Cholesky is
            // reported as a defect of 1 rather than as a small residual.
            if definite_cholesky(&a).is_none() {
                worst = worst.max(1.0);
            }
            worst
        }
        ManifoldSpec::Product { parts } => {
            let mut offset = 0usize;
            let mut worst = 0.0_f64;
            for part in parts {
                let width = part.build().expect("component builds").ambient_dim();
                let sub = x.slice(ndarray::s![offset..offset + width]).to_owned();
                worst = worst.max(on_manifold_defect(part, &sub));
                offset += width;
            }
            worst
        }
    }
}

/// A tangent vector at `p` of norm 0.3, inside every injectivity radius. Where the tangent
/// space is trivial the projection is rounding alone; scaling that up would give a vector that
/// is not tangent, so it is the exact zero.
fn sample_tangent(
    manifold: &dyn RiemannianManifold,
    point: ArrayView1<'_, f64>,
    rng: &mut Rng,
) -> Array1<f64> {
    let ambient = manifold.ambient_dim();
    let raw = rng.gaussian_vec(ambient);
    let projected = manifold
        .project_tangent(point, raw.view())
        .expect("project_tangent must accept an ambient vector at a manifold point");
    let magnitude = norm(projected.view());
    if magnitude > 1.0e-8 * norm(raw.view()).max(1.0) {
        projected * (0.3 / magnitude)
    } else {
        Array1::zeros(ambient)
    }
}

/// `YYᵀ` of a flattened `n × k` frame.
fn subspace_projector(flat: &Array1<f64>, n: usize, k: usize) -> Array2<f64> {
    let y = from_flat(flat.view(), n, k).expect("frame shape");
    y.dot(&y.t())
}

/// Another frame of the same subspace.
fn regauge(flat: &Array1<f64>, n: usize, k: usize, rot: &Array2<f64>) -> Array1<f64> {
    flatten(&from_flat(flat.view(), n, k).expect("frame shape").dot(rot))
}

/// `σ_min(YᵀZ)`, the cosine of the largest principal angle. The logarithm goes through
/// `(YᵀZ)⁻¹`, so its error grows like `ε/σ_min²` towards the cut locus at `π/2`.
fn grassmann_pair_conditioning(p: &Array1<f64>, q: &Array1<f64>, n: usize, k: usize) -> f64 {
    let y = from_flat(p.view(), n, k).expect("frame shape");
    let z = from_flat(q.view(), n, k).expect("frame shape");
    let cross = y.t().dot(&z);
    let gram = cross.t().dot(&cross);
    let (eigenvalues, _) = symmetric_eigen(&gram).expect("symmetric k×k eigendecomposition");
    let smallest = eigenvalues.iter().fold(f64::INFINITY, |a, &b| a.min(b));
    smallest.max(0.0).sqrt()
}

fn grassmann_tolerance(sigma_min: f64) -> f64 {
    1.0e-9 + 1.0e-13 / (sigma_min * sigma_min).max(f64::MIN_POSITIVE)
}

/// What an absolute residual is measured against: Euclidean and SPD points are not bounded.
fn point_scale(p: &Array1<f64>) -> f64 {
    1.0 + p.iter().fold(0.0_f64, |a, x| a.max(x.abs()))
}

fn sup_diff(a: &Array1<f64>, b: &Array1<f64>) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn sup_diff_2d(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// The logarithm of two points drawn independently may not exist: antipodes, principal angles
/// of `π/2`, frames half a turn apart. A round trip with a short tangent never gets here.
fn is_pair_out_of_domain<T>(result: &GeometryResult<T>) -> bool {
    matches!(
        result,
        Err(GeometryError::Unsupported(_))
            | Err(GeometryError::Singular(_))
            | Err(GeometryError::NonConvergence { .. })
    )
}

// ---------------------------------------------------------------------------
// Axioms
// ---------------------------------------------------------------------------

#[test]
fn the_dimensions_are_those_of_the_textbook() {
    let dimensions = [
        3, 0, 1, 0, 1, 2, 4, 3, // flat, circle, spheres, torus
        0, 3, 6, 9, 4, 0, // k(n − k)
        0, 3, 7, 6, 10, 3, // nk − k(k + 1)/2
        1, 3, 6, 15, // n(n + 1)/2
        1, 3, 0, 3, 5, // hyperbolic, products
    ];
    let manifolds = inventory();
    assert_eq!(manifolds.len(), dimensions.len());
    for ((label, spec), dimension) in manifolds.into_iter().zip(dimensions) {
        assert_eq!(spec.build().expect("build").dim(), dimension, "{label}");
    }
}

#[test]
fn a_vector_of_another_length_is_refused() {
    for (label, spec) in inventory() {
        let manifold = spec.build().expect("build");
        let p = random_point(&spec, &mut Rng::new(SEED));
        let zero = Array1::zeros(p.len());
        let longer = Array1::zeros(p.len() + 1);
        for refused in [
            manifold.exp_map(longer.view(), zero.view()),
            manifold.exp_map(p.view(), longer.view()),
        ] {
            assert!(
                matches!(refused, Err(GeometryError::DimensionMismatch { .. })),
                "{label}: {refused:?}"
            );
        }
    }
}

#[test]
fn exp_and_log_are_mutually_inverse() {
    let mut verified = 0usize;
    for (label, spec) in inventory() {
        let manifold = spec.build().expect("build");
        let mut rng = Rng::new(SEED);
        for trial in 0..TRIALS {
            let p = random_point(&spec, &mut rng);
            let q = random_point(&spec, &mut rng);
            let v = sample_tangent(manifold.as_ref(), p.view(), &mut rng);
            let scale = point_scale(&p);

            let at_zero = manifold
                .exp_map(p.view(), Array1::zeros(manifold.ambient_dim()).view())
                .expect("exp at zero tangent");
            assert!(
                sup_diff(&at_zero, &p) <= 1.0e-12 * scale,
                "{label} trial {trial}: exp_p(0) != p (sup {:.3e}, scale {scale:.3e})",
                sup_diff(&at_zero, &p)
            );

            let self_log = manifold.log_map(p.view(), p.view()).expect("log_p(p)");
            assert!(
                norm(self_log.view()) <= 1.0e-9 * scale,
                "{label} trial {trial}: log_p(p) != 0 (norm {:.3e}, scale {scale:.3e})",
                norm(self_log.view())
            );

            let moved = manifold.exp_map(p.view(), v.view()).expect("exp_p(v)");
            let recovered = manifold
                .log_map(p.view(), moved.view())
                .expect("log_p(exp_p(v)) is inside the injectivity radius");
            assert!(
                sup_diff(&recovered, &v) <= 1.0e-9 * scale,
                "{label} trial {trial}: log_p(exp_p(v)) != v (sup {:.3e}, scale {scale:.3e})",
                sup_diff(&recovered, &v)
            );
            verified += 1;

            let to_q = manifold.log_map(p.view(), q.view());
            if is_pair_out_of_domain(&to_q) {
                continue;
            }
            let to_q = to_q.expect("log_p(q)");
            let round_trip = manifold.exp_map(p.view(), to_q.view()).expect("exp_p(log)");
            if let ManifoldSpec::Grassmann { k, n } = spec {
                let gap = sup_diff_2d(
                    &subspace_projector(&round_trip, n, k),
                    &subspace_projector(&q, n, k),
                );
                let sigma_min = grassmann_pair_conditioning(&p, &q, n, k);
                let tolerance = grassmann_tolerance(sigma_min);
                assert!(
                    gap <= tolerance,
                    "{label} trial {trial}: exp_p(log_p(q)) spans a different subspace \
                     (projector sup {gap:.3e} > {tolerance:.3e}, \
                     cos of largest principal angle {sigma_min:.3e})"
                );
            } else {
                let target_scale = scale.max(point_scale(&q));
                assert!(
                    sup_diff(&round_trip, &q) <= 1.0e-9 * target_scale,
                    "{label} trial {trial}: exp_p(log_p(q)) != q (sup {:.3e}, scale {target_scale:.3e})",
                    sup_diff(&round_trip, &q)
                );
            }
            verified += 1;
        }
    }
    assert!(verified > 0, "no exp/log round trip was actually evaluated");
}

#[test]
fn projection_is_idempotent_and_log_is_tangent_and_as_long_as_the_way_back() {
    let mut verified = 0usize;
    for (label, spec) in inventory() {
        let manifold = spec.build().expect("build");
        let mut rng = Rng::new(SEED);
        for trial in 0..TRIALS {
            let p = random_point(&spec, &mut rng);
            let q = random_point(&spec, &mut rng);
            let v = sample_tangent(manifold.as_ref(), p.view(), &mut rng);

            let again = manifold
                .project_tangent(p.view(), v.view())
                .expect("re-project a tangent vector");
            assert!(
                sup_diff(&again, &v) <= 1.0e-12 * point_scale(&p),
                "{label} trial {trial}: project_tangent is not idempotent (sup {:.3e})",
                sup_diff(&again, &v)
            );

            let to_q = manifold.log_map(p.view(), q.view());
            if is_pair_out_of_domain(&to_q) {
                continue;
            }
            let to_q = to_q.expect("log_p(q)");
            let projected = manifold
                .project_tangent(p.view(), to_q.view())
                .expect("project the logarithm");
            assert!(
                sup_diff(&projected, &to_q) <= 1.0e-9 * point_scale(&to_q),
                "{label} trial {trial}: log_p(q) is not in the tangent space at p (sup {:.3e})",
                sup_diff(&projected, &to_q)
            );

            // Each logarithm is measured in the metric of its own base point.
            let back = manifold.log_map(q.view(), p.view());
            if is_pair_out_of_domain(&back) {
                continue;
            }
            let length = |at: &Array1<f64>, v: &Array1<f64>| {
                let metric = manifold.metric_tensor(at.view()).expect("metric_tensor");
                v.dot(&metric.dot(v)).abs().sqrt()
            };
            let (forward, reverse) = (length(&p, &to_q), length(&q, &back.expect("log_q(p)")));
            assert!(
                (forward - reverse).abs() <= 1.0e-8 * forward.max(1.0),
                "{label} trial {trial}: d(p,q) = {forward} but d(q,p) = {reverse}"
            );
            verified += 1;
        }
    }
    assert!(verified > 0, "no logarithm was actually projected");
}

#[test]
fn tangent_basis_is_metric_orthonormal_and_tangent() {
    for (label, spec) in inventory() {
        let manifold = spec.build().expect("build");
        let (dim, ambient) = (manifold.dim(), manifold.ambient_dim());
        let mut rng = Rng::new(SEED);
        for trial in 0..TRIALS {
            let p = random_point(&spec, &mut rng);
            let basis = manifold.tangent_basis(p.view()).expect("tangent_basis");
            assert_eq!(
                (basis.nrows(), basis.ncols()),
                (ambient, dim),
                "{label} trial {trial}: tangent_basis has the wrong shape"
            );
            let metric = manifold.metric_tensor(p.view()).expect("metric_tensor");
            let gram = basis.t().dot(&metric.dot(&basis));
            for i in 0..dim {
                for j in 0..dim {
                    let want = if i == j { 1.0 } else { 0.0 };
                    assert!(
                        (gram[[i, j]] - want).abs() <= 1.0e-9,
                        "{label} trial {trial}: BᵀGB[{i},{j}] = {} (want {want})",
                        gram[[i, j]]
                    );
                }
            }
            for j in 0..dim {
                let column = basis.column(j).to_owned();
                let projected = manifold
                    .project_tangent(p.view(), column.view())
                    .expect("project a basis column");
                assert!(
                    sup_diff(&projected, &column) <= 1.0e-8,
                    "{label} trial {trial}: basis column {j} is not tangent (sup {:.3e})",
                    sup_diff(&projected, &column)
                );
            }
        }
    }
}

/// How far the dense `G·v` and the matrix-free one may be apart, entry by entry: twice
/// `γ_k·Σ|terms|` (Higham, Lemma 3.1) with `k` the rounded operations on the longer path.
///
/// * Identity and conformal metrics multiply by the same factors in the same order: 0.
/// * Canonical Stiefel, `Δ − ½Y(YᵀΔ)`: `|Δ| + ½|Y|(|Y|ᵀ|Δ|)` and at most `n + k + 1` operations.
/// * SPD, `P⁻¹UP⁻¹`: `|P⁻¹||U||P⁻¹|` and at most `n² + 1` operations.
/// * Product: the band of each factor.
fn metric_product_rounding_band(
    spec: &ManifoldSpec,
    p: &Array1<f64>,
    v: &Array1<f64>,
) -> Array1<f64> {
    use gam_linalg::roundoff::accumulation_growth;
    match spec {
        ManifoldSpec::Stiefel { k, n } if *k > 1 => {
            let y = from_flat(p.view(), *n, *k)
                .expect("frame shape")
                .mapv(f64::abs);
            let delta = from_flat(v.view(), *n, *k)
                .expect("tangent shape")
                .mapv(f64::abs);
            let absolute = &delta + &(y.dot(&y.t().dot(&delta)) * 0.5);
            flatten(&absolute) * (2.0 * accumulation_growth(n + k + 1))
        }
        ManifoldSpec::Spd { n } => {
            let w = inverse(&from_flat(p.view(), *n, *n).expect("spd shape"))
                .expect("an SPD point inverts")
                .mapv(f64::abs);
            let u = from_flat(v.view(), *n, *n)
                .expect("tangent shape")
                .mapv(f64::abs);
            flatten(&w.dot(&u).dot(&w)) * (2.0 * accumulation_growth(n * n + 1))
        }
        ManifoldSpec::Product { parts } => {
            let mut out: Vec<f64> = Vec::with_capacity(v.len());
            let mut offset = 0usize;
            for part in parts {
                let width = part.build().expect("component builds").ambient_dim();
                let p_part = p.slice(ndarray::s![offset..offset + width]).to_owned();
                let v_part = v.slice(ndarray::s![offset..offset + width]).to_owned();
                out.extend(
                    metric_product_rounding_band(part, &p_part, &v_part)
                        .iter()
                        .copied(),
                );
                offset += width;
            }
            Array1::from(out)
        }
        ManifoldSpec::Euclidean { .. }
        | ManifoldSpec::Circle
        | ManifoldSpec::Sphere { .. }
        | ManifoldSpec::Torus { .. }
        | ManifoldSpec::Grassmann { .. }
        | ManifoldSpec::Stiefel { .. }
        | ManifoldSpec::Poincare { .. } => Array1::zeros(v.len()),
    }
}

#[test]
fn metric_product_is_the_dense_metric_tensor_applied() {
    // Callers pass vectors that are tangent only up to rounding, so the two forms must agree on
    // every ambient vector. The embedded product `G·v = v`, wrong for canonical Stiefel and SPD
    // (#955), must fall outside the band.
    let mut controls = 0usize;
    for (label, spec) in inventory() {
        let manifold = spec.build().expect("build");
        let ambient = manifold.ambient_dim();
        let non_embedded_metric = matches!(spec, ManifoldSpec::Stiefel { k, .. } if k > 1)
            || matches!(spec, ManifoldSpec::Spd { .. });
        let mut rng = Rng::new(SEED);
        for trial in 0..TRIALS {
            let p = random_point(&spec, &mut rng);
            let v = rng.gaussian_vec(ambient);
            let dense = manifold
                .metric_tensor(p.view())
                .expect("metric_tensor")
                .dot(&v);
            let product = manifold
                .metric_product(p.view(), v.view())
                .expect("metric_product");
            assert_eq!(
                product.len(),
                ambient,
                "{label} trial {trial}: metric_product has the wrong length"
            );
            let band = metric_product_rounding_band(&spec, &p, &v);
            for i in 0..ambient {
                assert!(
                    (dense[i] - product[i]).abs() <= band[i],
                    "{label} trial {trial}: (G·v)[{i}] dense {} != matrix-free {} (band {:.3e})",
                    dense[i],
                    product[i],
                    band[i]
                );
            }
            if non_embedded_metric {
                let rejected = (0..ambient).any(|i| (dense[i] - v[i]).abs() > band[i]);
                assert!(
                    rejected,
                    "{label} trial {trial}: the embedded product v passes the band, so the band \
                     cannot tell a wrong metric from the right one"
                );
                controls += 1;
            }
        }
    }
    assert!(controls > 0, "no positive control was actually run");
}

#[test]
fn exp_lands_on_the_manifold() {
    for (label, spec) in inventory() {
        let manifold = spec.build().expect("build");
        let mut rng = Rng::new(SEED);
        for trial in 0..TRIALS {
            let p = random_point(&spec, &mut rng);
            let v = sample_tangent(manifold.as_ref(), p.view(), &mut rng);

            let stepped = manifold.exp_map(p.view(), v.view()).expect("exp_p(v)");
            let defect = on_manifold_defect(&spec, &stepped);
            let bound = 1.0e-9 * point_scale(&stepped);
            assert!(
                defect <= bound,
                "{label} trial {trial}: exp_p(v) is off the manifold (defect {defect:.3e} > {bound:.3e})"
            );
        }
    }
}

#[test]
fn exp_map_vjp_matches_central_finite_differences() {
    // `H` is where truncation and rounding balance for SPD, whose exponential runs two spectral
    // conjugations: the residual there is near 7e-10. An SPD point moved in one off-diagonal
    // entry is refused; spd.rs checks its symmetric directions.
    const H: f64 = 1.0e-4;
    for (label, spec) in inventory() {
        let manifold = spec.build().expect("build");
        let ambient = manifold.ambient_dim();
        let mut rng = Rng::new(SEED);
        for trial in 0..TRIALS {
            let p = random_point(&spec, &mut rng);
            let v = sample_tangent(manifold.as_ref(), p.view(), &mut rng);
            let seed_cotangent = rng.gaussian_vec(ambient);

            let (grad_point, grad_tangent) = manifold
                .exp_map_vjp(p.view(), v.view(), seed_cotangent.view())
                .expect("exp_map_vjp");

            let mut worst = 0.0_f64;
            let mut scale = 1.0_f64;
            for i in 0..ambient {
                for (analytic, base_is_point) in [(&grad_point, true), (&grad_tangent, false)] {
                    let (mut plus, mut minus) = if base_is_point {
                        (p.clone(), p.clone())
                    } else {
                        (v.clone(), v.clone())
                    };
                    plus[i] += H;
                    minus[i] -= H;
                    let (up, down) = if base_is_point {
                        (
                            manifold.exp_map(plus.view(), v.view()),
                            manifold.exp_map(minus.view(), v.view()),
                        )
                    } else {
                        (
                            manifold.exp_map(p.view(), plus.view()),
                            manifold.exp_map(p.view(), minus.view()),
                        )
                    };
                    let (Ok(up), Ok(down)) = (up, down) else {
                        continue;
                    };
                    let directional = dot(seed_cotangent.view(), (&up - &down).view()) / (2.0 * H);
                    worst = worst.max((directional - analytic[i]).abs());
                    scale = scale.max(directional.abs().max(analytic[i].abs()));
                }
            }
            assert!(
                worst <= 1.0e-7 * scale,
                "{label} trial {trial}: exp_map_vjp disagrees with finite differences \
                 (abs {worst:.3e}, scale {scale:.3e})"
            );
        }
    }
}

#[test]
fn grassmann_operations_are_invariant_to_the_frame_representative() {
    //   log_Y(ZR) = log_Y(Z),   log_{YR}(Z) = log_Y(Z)·R,   Yᵀ log_Y(Z) = 0.
    // Otherwise a mean and a fit depend on how the frames happened to be orthonormalized.
    for (label, spec) in inventory() {
        let ManifoldSpec::Grassmann { k, n } = spec else {
            continue;
        };
        let manifold = spec.build().expect("build");
        let mut rng = Rng::new(SEED);
        for trial in 0..TRIALS {
            let p = random_point(&spec, &mut rng);
            let q = random_point(&spec, &mut rng);
            let rot = rng.orthogonal(k);

            let base = manifold.log_map(p.view(), q.view()).expect("log_Y(Z)");
            let tolerance = grassmann_tolerance(grassmann_pair_conditioning(&p, &q, n, k));

            let regauged_target = regauge(&q, n, k, &rot);
            let from_regauged = manifold
                .log_map(p.view(), regauged_target.view())
                .expect("log_Y(ZR)");
            assert!(
                sup_diff(&base, &from_regauged) <= tolerance,
                "{label} trial {trial}: log depends on the TARGET's frame \
                 (sup {:.3e} > {tolerance:.3e})",
                sup_diff(&base, &from_regauged)
            );

            let regauged_base = regauge(&p, n, k, &rot);
            let at_regauged = manifold
                .log_map(regauged_base.view(), q.view())
                .expect("log_{{YR}}(Z)");
            let expected = regauge(&base, n, k, &rot);
            assert!(
                sup_diff(&expected, &at_regauged) <= tolerance,
                "{label} trial {trial}: log is not equivariant in the BASE's frame \
                 (sup {:.3e} > {tolerance:.3e})",
                sup_diff(&expected, &at_regauged)
            );

            let y = from_flat(p.view(), n, k).expect("frame");
            let xi = from_flat(base.view(), n, k).expect("tangent");
            let horizontality = y.t().dot(&xi);
            let worst = horizontality.iter().fold(0.0_f64, |a, x| a.max(x.abs()));
            assert!(
                worst <= tolerance,
                "{label} trial {trial}: Yᵀlog_Y(Z) = {worst:.3e} != 0 (not horizontal)"
            );
        }
    }
}
