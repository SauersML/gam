//! Moving a cloud of responses does not change its curvature. The lower end of the search
//! once came from the distance to the origin of the coordinates and not to the center of
//! the cloud, so points on a unit sphere were called hyperbolic with full confidence
//! (#2351).

use gam::geometry::fit_response_curvature;
use gam::test_support::rng::TestRng;
use ndarray::Array2;

#[test]
fn constant_curvature_verdict_is_translation_invariant() {
    let mut rng = TestRng::new(0xC0FF_EE12_3456_7890);
    let mut cloud = Array2::from_shape_simple_fn((500, 4), || rng.normal());
    for mut row in cloud.rows_mut() {
        let norm = row.dot(&row).sqrt();
        row /= norm;
    }
    let here = fit_response_curvature(cloud.view(), 4, 0.95).expect("fit");
    let moved = fit_response_curvature((&cloud + 10.0).view(), 4, 0.95).expect("moved fit");
    assert_eq!(here.profile_ci.verdict, moved.profile_ci.verdict);
    let at_the_edge = here.railed_at_resolution_limit
        || here.railed_at_hyperbolic_resolution_limit
        || here.profile_ci.lo_at_bound
        || here.profile_ci.hi_at_bound;
    assert!(!at_the_edge, "the estimate {} is at an edge of the search", here.kappa_hat);
    assert!(!moved.railed_at_hyperbolic_resolution_limit);
}
