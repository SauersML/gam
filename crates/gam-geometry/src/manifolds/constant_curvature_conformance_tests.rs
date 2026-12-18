//! The κ-stereographic family against geometry it was not told about: it is homogeneous, one
//! space rescaled, flat at κ = 0, the Poincaré ball at κ = −1, and a sphere with a fold at κ > 0.
//! [`super::conformance_tests`] has the axioms of its hyperbolic member.

use ndarray::Array1;

use super::conformance_tests::Rng;
use crate::manifold::RiemannianManifold;
use crate::manifolds::constant_curvature::{ConstantCurvature, distance_kappa_jet};

/// A point of radius below 0.45, inside the chart of every κ below. The radius does not depend
/// on κ, or the two arms of a difference in κ would see different points.
fn chart_point(rng: &mut Rng, dim: usize) -> Array1<f64> {
    let mut v = rng.gaussian_vec(dim);
    let magnitude = v.dot(&v).sqrt().max(1.0e-30);
    v *= 0.45 * rng.uniform() / magnitude;
    v
}

/// Both signs, both the series and the closed forms, and zero.
const CURVATURES: [f64; 11] = [
    2.0, 1.0, 0.35, 0.01, 1.0e-6, 0.0, -1.0e-6, -0.01, -0.35, -1.0, -2.0,
];
const DIMS: [usize; 4] = [1, 2, 3, 5];
const TRIALS: usize = 200;
const SEED: u64 = 0x9E37_79B9_7F4A_7C15;

fn seed_for(dim: usize, kappa: f64) -> u64 {
    SEED ^ ((dim as u64) << 32) ^ kappa.to_bits()
}

#[test]
fn distance_is_invariant_under_mobius_translation() {
    // Without it the estimate of κ moves when the data are translated (#2351).
    let mut verified = 0usize;
    for dim in DIMS {
        for kappa in CURVATURES {
            let manifold = ConstantCurvature::new(dim, kappa);
            let mut rng = Rng::new(seed_for(dim, kappa));
            for _ in 0..TRIALS {
                let x = chart_point(&mut rng, dim);
                let y = chart_point(&mut rng, dim);
                let g = chart_point(&mut rng, dim);
                let base = manifold.distance(x.view(), y.view()).expect("d(x,y)");
                let (Ok(gx), Ok(gy)) = (
                    manifold.mobius_add(g.view(), x.view()),
                    manifold.mobius_add(g.view(), y.view()),
                ) else {
                    continue;
                };
                let Ok(moved) = manifold.distance(gx.sum.view(), gy.sum.view()) else {
                    continue;
                };
                assert!(
                    (moved - base).abs() <= 1.0e-9 * base.max(1.0),
                    "dim {dim} kappa {kappa}: translation changed the distance \
                     ({base} -> {moved})"
                );
                verified += 1;
            }
        }
    }
    assert!(verified > 0, "no translated distance was evaluated");
}

#[test]
fn the_kappa_family_is_one_manifold_rescaled() {
    // d_κ(x, y) = d_{sign κ}(√|κ|·x, √|κ|·y) / √|κ|.
    let mut verified = 0usize;
    for dim in DIMS {
        for kappa in CURVATURES {
            if kappa.abs() <= 1.0e-9 {
                continue;
            }
            let manifold = ConstantCurvature::new(dim, kappa);
            let unit = ConstantCurvature::new(dim, kappa.signum());
            let scale = kappa.abs().sqrt();
            let mut rng = Rng::new(seed_for(dim, kappa));
            for _ in 0..TRIALS {
                let x = chart_point(&mut rng, dim);
                let y = chart_point(&mut rng, dim);
                let here = manifold.distance(x.view(), y.view()).expect("d_kappa");
                let Ok(there) = unit.distance((&x * scale).view(), (&y * scale).view()) else {
                    continue;
                };
                assert!(
                    (here - there / scale).abs() <= 1.0e-9 * here.max(1.0),
                    "dim {dim} kappa {kappa}: d_kappa = {here} but the rescaled unit \
                     form gives {}",
                    there / scale
                );
                verified += 1;
            }
        }
    }
    assert!(verified > 0, "no rescaling was evaluated");
}

#[test]
fn the_flat_and_hyperbolic_members_match_their_classical_forms() {
    // κ = 0: 2‖x − y‖, the metric there is 4δ. κ = −1: the distance of the Poincaré ball,
    // arcosh(1 + 2‖x−y‖²/((1−‖x‖²)(1−‖y‖²))), whose own error grows like ε/d for near points.
    for dim in DIMS {
        let flat = ConstantCurvature::new(dim, 0.0);
        let hyperbolic = ConstantCurvature::new(dim, -1.0);
        let mut rng = Rng::new(seed_for(dim, 0.0));
        for _ in 0..TRIALS {
            let x = chart_point(&mut rng, dim);
            let y = chart_point(&mut rng, dim);

            let got = flat.distance(x.view(), y.view()).expect("flat distance");
            let want = 2.0 * (&x - &y).dot(&(&x - &y)).sqrt();
            assert!(
                (got - want).abs() <= 1.0e-12 * want.max(1.0),
                "dim {dim}: flat distance {got} != 2||x-y|| = {want}"
            );

            let got = hyperbolic
                .distance(x.view(), y.view())
                .expect("hyperbolic distance");
            let delta = (&x - &y).dot(&(&x - &y)) / ((1.0 - x.dot(&x)) * (1.0 - y.dot(&y)));
            let want = (1.0 + 2.0 * delta).acosh();
            assert!(
                (got - want).abs() <= 1.0e-12 * want.max(1.0) + 8.0 * f64::EPSILON / got,
                "dim {dim}: kappa=-1 distance {got} disagrees with the textbook form {want}"
            );
        }
    }
}

#[test]
fn distance_is_a_metric_and_agrees_with_the_logarithm() {
    for dim in DIMS {
        for kappa in CURVATURES {
            let manifold = ConstantCurvature::new(dim, kappa);
            let mut rng = Rng::new(seed_for(dim, kappa));
            for _ in 0..TRIALS {
                let x = chart_point(&mut rng, dim);
                let y = chart_point(&mut rng, dim);
                let z = chart_point(&mut rng, dim);
                let dxy = manifold.distance(x.view(), y.view()).expect("d(x,y)");
                let dyx = manifold.distance(y.view(), x.view()).expect("d(y,x)");
                let dyz = manifold.distance(y.view(), z.view()).expect("d(y,z)");
                let dxz = manifold.distance(x.view(), z.view()).expect("d(x,z)");

                assert!(
                    (dxy - dyx).abs() <= 1.0e-12 * dxy.max(1.0),
                    "dim {dim} kappa {kappa}: distance is not symmetric ({dxy} vs {dyx})"
                );
                assert!(
                    dxz <= dxy + dyz + 1.0e-12 * dxz.max(1.0),
                    "dim {dim} kappa {kappa}: triangle inequality violated \
                     ({dxz} > {dxy} + {dyz})"
                );

                // The metric is conformal: the length of a tangent at x is λ_x·‖·‖.
                let logarithm = manifold.log_map(x.view(), y.view()).expect("log");
                let lambda = manifold
                    .conformal_factor(x.view())
                    .expect("conformal factor");
                let metric_norm = lambda * logarithm.dot(&logarithm).sqrt();
                assert!(
                    (metric_norm - dxy).abs() <= 1.0e-9 * dxy.max(1.0),
                    "dim {dim} kappa {kappa}: ||log|| = {metric_norm} != d = {dxy}"
                );
            }
        }
    }
}

/// The outer search over κ reads both derivatives; a wrong one shows as a slow search and not
/// as a wrong distance.
#[test]
fn the_kappa_jet_has_the_derivatives_of_the_distance() {
    let h = 1.0e-4;
    let mut rng = Rng::new(SEED);
    for kappa in [1.0, 0.35, 0.0, -0.35, -1.0] {
        for _ in 0..20 {
            let x = chart_point(&mut rng, 3);
            let y = chart_point(&mut rng, 3);
            let at = |kappa: f64| {
                let manifold = ConstantCurvature::new(3, kappa);
                let distance = manifold.distance(x.view(), y.view()).expect("distance");
                let (_, slope, bend) =
                    distance_kappa_jet(&manifold, x.view(), y.view()).expect("jet");
                (distance, slope, bend)
            };
            let ((below, slope_below, _), (above, slope_above, _)) = (at(kappa - h), at(kappa + h));
            let (_, slope, bend) = at(kappa);
            for (got, want) in [
                (slope, (above - below) / (2.0 * h)),
                (bend, (slope_above - slope_below) / (2.0 * h)),
            ] {
                assert!((got - want).abs() <= 1.0e-7, "kappa {kappa}: {got} and {want}");
            }
        }
    }
}

/// On a sphere the points `±x` with `κ‖x‖² = 1` are antipodal: the denominator
/// `1 + 2κ⟨x,y⟩ + κ²‖x‖²‖y‖²` of the chart is zero and there is no single geodesic. So a window for κ
/// ends at `1/R²` on both sides of zero (#2687).
#[test]
fn spherical_branch_folds_at_kappa_r2_one_so_the_kappa_window_is_symmetric_2687() {
    let between = |radius: f64, kappa: f64| {
        let x = ndarray::array![radius, 0.0];
        ConstantCurvature::new(2, kappa).distance(x.view(), (-&x).view())
    };
    // (2/√κ)·arctan(√κ·2R/(1 − κR²)) at κR² = 1/2.
    let inside = between(0.6, 0.5 / 0.36).expect("half way to the fold");
    assert!((inside - 2.089_007_403_281_048).abs() <= 1.0e-12, "{inside}");
    // In the second pair κ‖x‖² = 1 holds exactly in f64.
    for (radius, kappa) in [(0.6, 1.0 / (0.6 * 0.6)), (0.5, 4.0)] {
        let refused = between(radius, kappa);
        assert!(refused.is_err(), "radius {radius}, kappa {kappa}: {refused:?}");
    }
}
