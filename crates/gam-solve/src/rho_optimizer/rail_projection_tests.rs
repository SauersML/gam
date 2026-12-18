//! What is left of a slope, of a curvature and of the coordinates of a search beside the edges of
//! its box.
//!
//! A smoothing parameter that grows without end comes ever nearer to its edge and never reaches
//! it. The search has to take it as held there from the same distance as the certificate does, or
//! it goes on over points the certificate would accept (#2412).

use super::*;
use ndarray::array;

/// `[−30, 30]` for every coordinate.
fn wide(n_params: usize) -> (Array1<f64>, Array1<f64>) {
    let face = Array1::from_elem(n_params, 30.0);
    (-&face, face)
}

/// A slope that leads out of the box is what the edge holds, and no slope is left. One that leads
/// inside is a descent and counts in full; the two were once taken for each other (#1074). At a
/// distance to the edge only the relaxed box knows of the edge.
#[test]
fn a_slope_counts_unless_it_leads_out_of_the_box_2412() {
    for (at, slope, in_the_box, beside_the_edge) in [
        (30.0, -3.0, 0.0, 0.0),
        (30.0, 3.0, 3.0, 3.0),
        (-30.0, 3.0, 0.0, 0.0),
        (-30.0, -3.0, 3.0, 3.0),
        (29.9938, -158.8, 158.8, 0.0),
        (29.9938, 7.25, 7.25, 7.25),
        (-29.9938, 42.5, 42.5, 0.0),
        (11.25, 0.75, 0.75, 0.75),
    ] {
        let (rho, gradient) = (array![at, 0.0], array![slope, 0.0]);
        let left = projected_gradient_norm(&rho, &gradient, Some(&wide(2)));
        assert_eq!(left, in_the_box, "{slope} at {at}");
        let left = rail_projected_gradient_norm(&rho, &gradient, Some(&wide(2)));
        assert_eq!(left, beside_the_edge, "{slope} at {at}");
    }
    // The held coordinate hides no other.
    let (rho, gradient) = (array![29.9938, 0.0, -30.0], array![-158.8, 3.0, -4.0]);
    assert_eq!(rail_projected_gradient_norm(&rho, &gradient, Some(&wide(3))), 5.0);
    assert_eq!(rail_projected_gradient_norm(&array![1.0, -2.0], &array![3.0, -4.0], None), 5.0);
}

/// An edge reaches half a unit into its box, and at most a quarter of its width. So the middle is
/// inside however narrow the box is, as that of a curvature is, whose middle is the flat space.
/// Two edges that met there would leave the certificate nothing to judge (#2462).
#[test]
fn an_edge_reaches_no_further_than_a_quarter_of_its_box_2462() {
    for (lower, upper, reach) in [
        (-30.0, 30.0, 0.5),
        (-1.0, 3.0, 0.5),
        (-1.0, 1.0, 0.5),
        (-0.4, 0.4, 0.2),
        (-0.5 / 18.0, 0.5 / 18.0, 0.25 / 18.0),
        (-5.0e-7, 5.0e-7, 2.5e-7),
        (2.0, 2.0, 0.0),
    ] {
        let bounds = (array![lower], array![upper]);
        let relaxed = rail_relaxed_bounds(&bounds);
        assert!((relaxed.0[0] - lower - reach).abs() <= 1.0e-12, "{relaxed:?}");
        assert!((upper - relaxed.1[0] - reach).abs() <= 1.0e-12, "{relaxed:?}");

        let config = OuterConfig { model_domain_bounds: Some(bounds), ..OuterConfig::default() };
        let railed = |at: f64| certificate_railed_coordinates(&array![at], &config) == [0];
        let middle = 0.5 * (lower + upper);
        assert_eq!(railed(middle), lower == upper, "the middle of [{lower}, {upper}]");
        for at in [lower - 7.0, lower, relaxed.0[0], relaxed.1[0], upper, upper + 7.0] {
            assert!(railed(at), "{at} in [{lower}, {upper}]");
        }
    }
}

/// The trust region judges the curvature without the coordinates whose slope leads out of the
/// relaxed box. One that can still go back inside stays, so the search never accepts a curvature
/// that the certificate, which leaves both out, would refuse.
#[test]
fn a_curvature_counts_where_its_coordinate_can_move_2412() {
    let (raw, relaxed) = (wide(2), rail_relaxed_bounds(&wide(2)));
    let hessian = array![[-3.0, 0.0], [0.0, 2.0]];
    for (bounds, slope, convex) in
        [(&raw, -4.0, false), (&relaxed, -4.0, true), (&relaxed, 4.0, false)]
    {
        let (rho, gradient) = (array![29.9938, 0.0], array![slope, 0.0]);
        let bounds = Some((&bounds.0, &bounds.1));
        let verdict = reduced_hessian_psd_at_point(&rho, &gradient, &hessian, bounds, 0.0);
        assert_eq!(verdict, Some(convex), "{slope}");
    }
}

/// Of the coordinates at an edge only those are taken out that have no slope left. Taking out
/// every one of them lost a slope of 12 (#2471).
#[test]
fn a_coordinate_at_its_edge_that_can_descend_is_judged_2471() {
    let rho = array![0.0, 30.0, 30.0, 0.0];
    let gradient = array![0.1986, 12.018, -4.0, 0.0];
    let projected = project_gradient_vector(&rho, &gradient, Some(&wide(4)));
    assert_eq!(projected, array![0.1986, 12.018, 0.0, 0.0]);
    assert_eq!(interior_face_indices(&projected, &[1, 2]), [0, 1, 3]);
}

/// Beside a held coordinate with a curvature of 1e16, what the free one has left to gain is
/// judged by its own curvature alone. A bound that came from the curvature of both is formed anew;
/// one on the slope itself is taken as it is (#2559).
#[test]
fn the_free_coordinates_are_judged_by_their_own_curvature_2559() {
    let by_curvature = StationarityBoundSource::CurvatureResolvability;
    let by_slope = StationarityBoundSource::SolverBand;
    for (curvature, slope, bound, source, resolution) in [
        (1.0, 1.0, 10.0, by_curvature, 1.0e-6),
        (1.0e8, 1.0, 10.0, by_curvature, 1.0e-6),
        (1.0e-12, 1.0e-6, 2.0e-6, by_slope, 1.0e-12),
    ] {
        let gain = newton_predicted_decrease(&array![[curvature]], &array![slope]);
        let gain = gain.expect("a positive curvature");
        let verdict = certify_interior_stationarity(
            &array![slope, 0.0],
            &array![[curvature, 0.0], [0.0, 1.0e16]],
            &[0],
            StationarityBound::from_ladder(bound, source),
            resolution,
        );
        let expected = if source == by_slope {
            assert!(gain > resolution, "the bound on the slope decides alone");
            bound
        } else if gain <= resolution {
            slope * (resolution / gain).sqrt()
        } else {
            let refusal = verdict.expect_err("a gain of a half");
            assert!(refusal.contains("active-face Newton decrement"), "{refusal}");
            assert!(refusal.contains("curvature-resolvability"), "{refusal}");
            continue;
        };
        let (norm, admitted) = verdict.expect("nothing left to gain");
        assert_eq!((norm, admitted.value()), (slope, expected));
        assert_eq!(admitted.rung().label, source.label());
        assert_eq!(admitted.rung().derived_standard, source == by_curvature);
    }
}
