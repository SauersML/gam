//! What the conformance tests of `gam-geometry` leave out: points off the manifold, steps that
//! are not tangent, angles at the end of their range and points close to each other.

use gam::geometry::sphere::sphere_frechet_mean;
use gam::geometry::{
    CircleManifold, ConstantCurvature, EuclideanManifold, GeometryError, GeometryResult,
    GrassmannManifold, ProductManifold, RiemannianManifold, RiemannianObjective,
    RiemannianTrustRegion, SphereManifold, StiefelManifold, TorusManifold,
};
use gam::test_support::rng::TestRng;
use gam_math::roundoff::unit_normalization_band;
use ndarray::{Array1, Array2, ArrayView1, array};
use std::f64::consts::{PI, TAU};

fn largest(gap: &Array1<f64>) -> f64 {
    gap.iter().fold(0.0, |most, value| most.max(value.abs()))
}

/// A chain of models steps off the manifold, so the exponential takes any input. Frames of more
/// than half of the dimensions once gave a singular matrix (#895).
#[test]
fn the_gradient_of_the_exponential_holds_for_any_input() {
    const STEP: f64 = 1e-6;
    let mut rng = TestRng::new(9973);
    let mut uniform = |len: usize| Array1::from_shape_simple_fn(len, || 2.0 * rng.unit() - 1.0);
    let sphere = || -> Box<dyn RiemannianManifold> { Box::new(SphereManifold::new(2)) };
    let mut cases =
        vec![(sphere(), array![0.2, -0.4, 0.5]), (sphere(), array![0.9, 0.2, -0.3])];
    for (k, n) in [(1, 5), (2, 3), (2, 4), (3, 5), (2, 6), (4, 7)] {
        let frames = StiefelManifold::new(k, n).expect("a size");
        let axes = Array1::from_shape_fn(n * k, |i| if i / k == i % k { 1.0 } else { 0.0 });
        let point = frames.exp_map(axes.view(), uniform(n * k).view()).expect("a point");
        cases.push((Box::new(frames), point));
    }
    for (manifold, point) in cases {
        let size = point.len();
        let [step, weights] = [uniform(size), uniform(size)];
        let value = |point: &Array1<f64>, step: &Array1<f64>| {
            weights.dot(&manifold.exp_map(point.view(), step.view()).expect("a point"))
        };
        let (by_point, by_step) = manifold
            .exp_map_vjp(point.view(), step.view(), weights.view())
            .expect("a gradient");
        let differences = [0, 1].map(|argument| {
            Array1::from_shape_fn(size, |i| {
                let moved = |by: f64| {
                    let mut inputs = [point.clone(), step.clone()];
                    inputs[argument][i] += by;
                    value(&inputs[0], &inputs[1])
                };
                (moved(STEP) - moved(-STEP)) / (2.0 * STEP)
            })
        });
        for (gradient, difference) in [by_point, by_step].iter().zip(&differences) {
            let limit = 1e-6 * largest(gradient).max(1.0);
            let gap = largest(&(gradient - difference));
            assert!(gap < limit, "{gradient} and {difference}, from {point}");
        }
    }
}

/// A difference across the change of formula at an angle of 1e-10 is mostly one side of it.
#[test]
fn the_gradient_on_the_sphere_is_continuous_at_a_tiny_step() {
    let sphere = SphereManifold::new(2);
    let (pole, weights) = (array![0.0, 0.0, 1.0], array![0.4, 0.5, -0.6]);
    let [below, above] = [9.9e-11, 1.01e-10].map(|angle| {
        let step = array![0.6, 0.8, 0.0] * angle;
        sphere.exp_map_vjp(pole.view(), step.view(), weights.view()).expect("a gradient")
    });
    assert!(largest(&(below.0 - above.0)) < 1e-7);
    assert!(largest(&(below.1 - above.1)) < 1e-7);
}

/// A refusal of points off the sphere once made the gradient there useless.
#[test]
fn the_exponential_from_a_point_off_the_sphere_ends_on_it() {
    let (point, step) = (array![0.2, -0.4, 0.5], array![0.25, 0.1, -0.2]);
    let end = SphereManifold::new(2).exp_map(point.view(), step.view()).expect("a point");
    let along = &step - &point * point.dot(&step);
    let angle = along.dot(&along).sqrt();
    let curve = &point * angle.cos() + &along * (angle.sin() / angle);
    let length = curve.dot(&curve).sqrt();
    assert!((length - 1.0).abs() > 1e-6, "the curve itself is on the sphere");
    assert!(largest(&(&end - &(curve / length))) < 1e-12);
    assert!((end.dot(&end) - 1.0).abs() <= unit_normalization_band(3));
}

#[test]
fn retractions_keep_angles_from_minus_pi_to_below_pi() {
    let mixed: Vec<Box<dyn RiemannianManifold>> =
        vec![Box::new(CircleManifold::new()), Box::new(EuclideanManifold::new(2))];
    let cases: [(Box<dyn RiemannianManifold>, _, _, _); 4] = [
        (
            Box::new(TorusManifold::new(3)),
            array![3.13, -3.13, 0.0],
            array![0.05, -0.05, 7.0],
            array![1.0, -1.0, 1.0],
        ),
        (Box::new(TorusManifold::new(1)), array![PI - 1e-12], array![2e-12], array![1.0]),
        (Box::new(CircleManifold::new()), array![2.8], array![0.9], array![1.0]),
        (
            Box::new(ProductManifold::new(mixed)),
            array![2.9, 1.0, -2.0],
            array![0.5, 0.3, -0.4],
            array![1.0, 0.0, 0.0],
        ),
    ];
    for (manifold, point, step, turns) in cases {
        let end = manifold.retract(point.view(), step.view()).expect("a point");
        assert!(largest(&(&end - &(&point + &step - turns * TAU))) < 1e-12, "{end}");
        assert!(end.iter().all(|angle| (-PI..PI).contains(angle)), "{end}");
    }
}

/// A point is a subspace, and its frame may be turned.
#[test]
fn a_step_between_subspaces_does_not_depend_on_the_frame() {
    let subspaces = GrassmannManifold::new(2, 4).expect("a size");
    let frame = array![[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]];
    let step = array![[0.0, 0.0], [0.0, 0.0], [0.2, -0.1], [-0.1, 0.2]];
    let projector = |turn: Array2<f64>| {
        let [frame, step] =
            [&frame, &step].map(|m| Array1::from_iter(m.dot(&turn).iter().copied()));
        let end = subspaces.retract(frame.view(), step.view()).expect("a point");
        let end = end.into_shape_with_order((4, 2)).expect("a frame");
        end.dot(&end.t())
    };
    let gap = projector(Array2::eye(2)) - projector(array![[0.0, -1.0], [1.0, 0.0]]);
    assert!(gap.iter().all(|value| value.abs() < 1e-8), "{gap}");
}

#[test]
fn a_search_starts_within_the_trust_radius_and_stays_at_a_minimum() {
    struct Bowl(Vec<Array1<f64>>);
    impl RiemannianObjective for Bowl {
        fn value_gradient(
            &mut self,
            point: ArrayView1<'_, f64>,
        ) -> GeometryResult<(f64, Array1<f64>)> {
            self.0.push(point.to_owned());
            Ok((0.5 * point.dot(&point), point.to_owned()))
        }
    }
    let search = RiemannianTrustRegion {
        radius: 0.05,
        value_band: f64::EPSILON,
        max_iter: 1,
        grad_tol: 0.0,
    };
    let (start, mut bowl) = (array![1.0, 0.0], Bowl(Vec::new()));
    let end = search.minimize(&EuclideanManifold::new(2), &mut bowl, start.view());
    assert!(matches!(end, Err(GeometryError::NonConvergence { .. })), "one step is not enough");
    let steps = bowl.0.iter().map(|point| point - &start).map(|step| step.dot(&step).sqrt());
    let longest = steps.fold(0.0, f64::max);
    assert!(longest > 0.0 && longest <= 0.05 + 1e-12, "the step is {longest}");

    let (search, bottom) = (RiemannianTrustRegion::default(), array![0.0, 0.0]);
    let end = search.minimize(&EuclideanManifold::new(2), &mut bowl, bottom.view());
    assert_eq!(end.expect("the minimum"), bottom);
}

/// The inverse of cosh near 1 lost the distance between near points (#514), and a floor under
/// its argument kept a point away from itself (#239).
#[test]
fn the_poincare_distance_is_accurate_for_near_and_far_points() {
    for (from, gap, curvature) in [
        (0.3, 1e-5, -1.0),
        (0.3, 1e-6, -1.0),
        (0.3, 1e-7, -1.0),
        (0.3, 1e-8, -1.0),
        (0.3, 1e-9, -1.0),
        (1e-6, 1e-6, -1.0),
        (0.1, 0.7, -1.0),
        (-0.6, 1.3, -1.0),
        (0.05, 0.15, -8.0),
        (0.05, 1e-7, -8.0),
        (0.05, 0.0, -8.0),
        (0.0, 0.0, -1.0),
    ] {
        let to = from + gap;
        let space = ConstantCurvature::new(1, curvature);
        let found = space.distance(array![from].view(), array![to].view());
        let found = found.expect("a distance");
        // The points are on a line through the origin.
        let root = f64::sqrt(-curvature);
        let ratio = root * (to - from) / (1.0 + curvature * from * to);
        let exact = 2.0 / root * ratio.atanh();
        assert!((found - exact).abs() <= 1e-9 * exact, "{found:e} and not {exact:e} from {from}");
    }
}

/// The inverse cosine near 1 lost the angle between near points (#515).
#[test]
fn the_logarithm_on_the_sphere_is_accurate_for_near_points() {
    let place = |angle: f64| array![angle.cos(), angle.sin(), 0.0];
    for angle in [1e-5, 1e-6, 1e-7] {
        let (from, to) = (place(0.7), place(0.7 + angle));
        let step = SphereManifold::new(2).log_map(from.view(), to.view()).expect("a step");
        let length = step.dot(&step).sqrt();
        assert!((length / angle - 1.0).abs() < 1e-8, "{length:e} and not {angle:e}");
        let forward = array![-from[1], from[0], 0.0];
        assert!((step.dot(&forward) / length - 1.0).abs() < 1e-10, "{step} at {from}");
    }
}

/// The mean of points around the equator is a pole. The search once started only at places on
/// the equator, and ended at one of the points.
#[test]
fn the_mean_on_the_sphere_has_the_least_squared_distance() {
    let (sin, cos) = 1e-6_f64.sin_cos();
    let near = array![[cos, sin, 0.0], [cos, -sin, 0.0]];
    let mean = Array1::from(sphere_frechet_mean(near.view(), None).expect("a mean"));
    assert!(largest(&(mean - array![1.0, 0.0, 0.0])) < 1e-7);

    let side = 0.75_f64.sqrt();
    let triangle = array![[1.0, 0.0, 0.0], [-0.5, side, 0.0], [-0.5, -side, 0.0]];
    let mean = Array1::from(sphere_frechet_mean(triangle.view(), None).expect("a mean"));
    let cosines = triangle.dot(&mean) / mean.dot(&mean).sqrt();
    let squares: f64 = cosines.iter().map(|c| c.clamp(-1.0, 1.0).acos().powi(2)).sum();
    assert!(squares <= 3.0 * (PI / 2.0).powi(2) + 1e-6, "the sum is {squares} at {mean}");
}
