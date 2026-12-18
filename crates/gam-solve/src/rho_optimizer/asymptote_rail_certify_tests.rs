//! A smoothing parameter that runs to an end of its range has no stationary point. It is certified
//! there by the law of the limit where there is one, and by the tail measured beside the rail
//! where there is none.

use super::*;
use crate::estimate::outer_eval_capture::record_certificate_parts;
use crate::rho_optimizer::rail_face::RailFaceLimit;
use crate::rho_optimizer::zero_smoothing_face::ZeroSmoothingFace;
use ndarray::array;

/// 100 rows, so that values are told apart to `1/200`, and 5 coefficients.
fn declared() -> OuterConfig {
    OuterConfig { problem_size: sized(100, 5), ..OuterConfig::default() }
}

/// The verdict on coordinate 0 as held at the nearer edge of `[−30, 30]` by the whole of its
/// slope, with every other coordinate standing still. The last `psi` coordinates move the design.
fn verdict(
    objective: &mut dyn OuterObjective,
    rho: Array1<f64>,
    hessian: Array2<f64>,
    psi: usize,
) -> Result<Vec<RailCoordinate>, String> {
    let (still, face) = (Array1::zeros(rho.len()), Array1::from_elem(rho.len(), 30.0));
    let (bounds, config) = ((-&face, face), declared());
    let inputs = AsymptoteRailInputs {
        rho: &rho,
        projected_gradient: &still,
        railed: &[0],
        layout: OuterThetaLayout::new(rho.len(), psi),
        hessian: &hessian,
        bounds: &bounds,
        stationarity_bound: StationarityBound::from_ladder(
            1.0e-6,
            StationarityBoundSource::SolverBand,
        ),
        objective_tol: outer_criterion_resolution(&config),
        context: "a rail",
        config: &config,
    };
    try_certify_asymptote_rail(objective, &inputs)
        .expect("the criterion answers")
        .map(|(_, _, rails)| rails)
}

/// The criterion is `2/λ` towards `λ = ∞`, `½tr((λ·diag(2, 3))⁻¹·diag(4, 6))`, and `3λ` towards
/// `λ = 0`. The proof of either limit certifies the rail without asking for a value, however far
/// from the edge the search stopped. At `λ = 0` nothing else does: no measured tail tells a
/// minimum from a barrier or an exact fit (#2348).
#[test]
fn a_proven_limit_certifies_a_rail_without_an_evaluation_2348() {
    let unasked = || {
        analytic(1, Derivative::Unavailable).build_objective(
            (),
            |_: &mut (), rho: &Array1<f64>| -> Result<f64, EstimationError> {
                panic!("a proof needs no value at {rho}")
            },
            |_: &mut (), rho: &Array1<f64>| -> Result<OuterEval, EstimationError> {
                panic!("a proof needs no slope at {rho}")
            },
            None::<fn(&mut ())>,
        )
    };
    let end = 12.0_f64;
    let left = (-end).exp();

    let infinite = RailFaceLimit {
        face: vec![0],
        face_rho: vec![end],
        first_order_form: Array2::from_diag(&array![4.0, 6.0]),
        released_penalties: vec![Array2::from_diag(&array![2.0, 3.0])],
        released_score: array![1.0, 2.0],
        form_error_bound: 0.0,
        limit_beta: Array1::zeros(0),
        limit_dispersion: 1.0,
        released_curvature_drift: None,
    };
    let mut objective = unasked().with_rail_face_limit(
        move |_: &mut (), _: &Array1<f64>, face: &[usize]| {
            assert_eq!(face, [0]);
            Ok(infinite.clone())
        },
    );
    let rails = verdict(&mut objective, array![end], array![[2.0 * left]], 0).expect("proven");
    assert_eq!((rails.len(), rails[0].index, rails[0].side), (1, 0, AsymptoteSide::Upper));
    assert!(matches!(rails[0].evidence, RailTailEvidence::AnalyticFaceProof { .. }));
    assert!(rails[0].evidence.admits(rails[0].tail_constant), "{:?}", rails[0]);
    assert!((rails[0].tail_constant - 2.0).abs() <= 1.0e-12, "{:?}", rails[0]);

    let zero = ZeroSmoothingFace {
        face: vec![0],
        face_rho: vec![-end],
        slopes: vec![3.0],
        slope_bands: vec![1.0e-12],
        limit_beta: Array1::zeros(0),
        estimand_travel: 0.0,
    };
    let mut objective = unasked().with_zero_smoothing_face(
        move |_: &mut (), _: &Array1<f64>, face: &[usize]| {
            assert_eq!(face, [0]);
            Ok(zero.clone())
        },
    );
    let rails = verdict(&mut objective, array![-end], array![[3.0 * left]], 0).expect("proven");
    assert_eq!((rails.len(), rails[0].index, rails[0].side), (1, 0, AsymptoteSide::Lower));
    let RailTailEvidence::AnalyticFaceProof { route, .. } = rails[0].evidence else {
        panic!("{:?}", rails[0].evidence);
    };
    assert_eq!(route, FacePositivityRoute::CoveredZeroSmoothing);
    assert!(rails[0].evidence.admits(rails[0].tail_constant), "{:?}", rails[0]);
    assert_eq!(rails[0].tail_constant, 3.0);
    assert!((rails[0].value_gap / (3.0 * left) - 1.0).abs() <= 1.0e-15, "{:?}", rails[0]);

    let refusal = verdict(&mut unasked(), array![-end], array![[3.0 * left]], 0);
    let refusal = refusal.expect_err("no law");
    assert!(refusal.contains("zero-smoothing"), "{refusal}");
}

/// What a criterion says beside the upper rail of coordinate 0, on which alone it depends. It
/// publishes the slope as the small difference of two terms as large as `scale`: the nearer to
/// the rail, the less of the slope is left after rounding.
fn beside_a_rail(rho: &Array1<f64>, value: f64, slope: f64, scale: f64) -> OuterEval {
    let mut parts = penalty_parts(&array![slope]);
    parts[0].fixed_beta = 0.5 * scale;
    parts[0].logdet_h = slope - 0.5 * scale;
    record_certificate_parts(&parts);
    let first = |entry: f64| {
        Array1::from_shape_fn(rho.len(), |k| if k == 0 { entry } else { 0.0 })
    };
    let told = evaluation(value, first(slope), None);
    OuterEval { inner_beta_hint: Some(first((-rho[0]).exp())), ..told }
}

/// The verdict on the tail beside `at`, on the upper rail of `interval`, and the points it was
/// measured at. The criterion is given by its value and its slope.
fn measured(
    formula: impl Fn(f64) -> (f64, f64),
    scale: f64,
    at: f64,
    interval: (f64, f64),
) -> (Result<RailCoordinate, String>, Vec<f64>) {
    let problem = analytic(1, Derivative::Unavailable);
    let mut objective = problem.closed_form(|rho: &Array1<f64>| {
        let (value, slope) = formula(rho[0]);
        Ok(beside_a_rail(rho, value, slope, scale))
    });
    let config = declared();
    let verdict = build_and_assess_rail_coordinate(
        &mut objective,
        &array![at],
        0,
        AsymptoteSide::Upper,
        &config,
        outer_criterion_resolution(&config),
        interval,
    );
    let probes = objective.asked.iter().map(|(_, rho)| rho[0]).collect();
    (verdict.expect("the criterion answers"), probes)
}

/// The constant of a tail that certified, and how far it may be from the limit's.
fn settled(verdict: Result<RailCoordinate, String>) -> (f64, f64) {
    let rail = verdict.unwrap_or_else(|refusal| panic!("{refusal}"));
    let RailTailEvidence::ProbedTail { gradient_band, extrapolation_radius } = rail.evidence else {
        panic!("{:?}", rail.evidence);
    };
    assert_eq!((rail.index, rail.side), (0, AsymptoteSide::Upper));
    assert!(gradient_band > 0.0 && gradient_band.is_finite(), "{rail:?}");
    assert!(rail.evidence.admits(rail.tail_constant), "{rail:?}");
    assert!((0.0..=outer_criterion_resolution(&declared())).contains(&rail.value_gap), "{rail:?}");
    assert!((0.0..f64::INFINITY).contains(&rail.estimand_travel_bound), "{rail:?}");
    (rail.tail_constant, extrapolation_radius)
}

/// `V = c·e^{−ρ}` certifies from the three probes nearest to the rail, and the constant is known
/// to its rounding. Neither the unit of the criterion nor a constant added to it changes that
/// (#3565).
#[test]
fn an_exact_tail_certifies_in_every_unit_3565() {
    let of = |scale: f64, offset: f64| {
        let fall = move |rho: f64| 6723.0 * scale * (-rho).exp();
        let formula = move |rho: f64| (offset + fall(rho), -fall(rho));
        let (verdict, probes) = measured(formula, scale, 29.9, (-30.0, 30.0));
        assert_eq!(probes.len(), 3, "{scale}, {offset}");
        let (constant, radius) = settled(verdict);
        (constant / scale, radius / scale)
    };
    let (constant, radius) = of(1.0, 0.0);
    assert!((constant - 6723.0).abs() <= radius && radius < 1.0, "{constant} ± {radius}");
    assert!((constant / 6723.0 - 1.0).abs() < 1.0e-6, "{constant}");
    for (scale, offset) in [(1.0e-9, 0.0), (1.0e3, 0.0), (1.0, 1.0e6)] {
        let (other, wide) = of(scale, offset);
        assert!((other / constant - 1.0).abs() <= 1.0e-12, "{scale}, {offset}: {other}");
        assert!((wide / radius - 1.0).abs() <= 1.0e-8, "{scale}, {offset}: {wide}");
    }
}

/// On the same tail further in, more is left on the way to the rail than the criterion resolves.
/// The tail is found, and the point is not its end.
#[test]
fn a_tail_ends_where_the_criterion_resolves_no_more() {
    let fall = |rho: f64| 6723.0 * (-rho).exp();
    assert!(fall(5.0) > outer_criterion_resolution(&declared()));
    let (verdict, probes) = measured(|rho| (fall(rho), -fall(rho)), 1.0, 5.0, (-30.0, 30.0));
    let refusal = verdict.expect_err("much is left");
    assert!(refusal.contains("still leaves a value gap"), "{refusal}");
    assert_eq!(probes.len(), 3);
}

/// `V = c·e^{−ρ} + d/2·e^{−2ρ}`: what the second term adds to the constant shrinks by `1/e` a
/// step, so its sum bounds the way to `c`, and a box with few steps in it is enough (#2358). A
/// constant that moves by the same amount every step has no limit, and is refused once the
/// probes have come to the middle of the box. None leaves it, where the criterion says nothing
/// of this tail (#2388).
#[test]
fn a_tail_certifies_when_its_constant_settles_2358() {
    let bent = |rho: f64| {
        let tail = (-rho).exp();
        (7.1 * tail + 200.0 * tail * tail, -7.1 * tail - 400.0 * tail * tail)
    };
    let (verdict, probes) = measured(bent, 1.0, 10.0, (-10.0, 10.5));
    let (constant, radius) = settled(verdict);
    assert!((constant - 7.1).abs() <= radius && radius < 0.1, "{constant} ± {radius}");
    assert_eq!(probes.len(), 3);

    let drifting = |rho: f64| {
        let tail = (-rho).exp();
        ((9723.0 + 3000.0 * rho) * tail, -(6723.0 + 3000.0 * rho) * tail)
    };
    let (verdict, probes) = measured(drifting, 1.0, 29.9, (12.0, 30.0));
    let refusal = verdict.expect_err("no limit");
    assert!(refusal.contains("no settled tail window"), "{refusal}");
    assert_eq!(Some(probes), rail_probe_ladder(29.9, AsymptoteSide::Upper, (12.0, 30.0)));
}

/// The probes go back from the rail one e-fold at a time to the middle of the box, behind which
/// the other rail is nearer. There are none without a finite box around the point.
#[test]
fn a_tail_is_probed_as_far_as_the_middle_of_its_box_2388() {
    let (upper, lower) = (AsymptoteSide::Upper, AsymptoteSide::Lower);
    for (at, side, interval, steps) in [
        (29.9, upper, (12.0, 30.0), Some(8)),
        (-9.5, lower, (-10.0, 4.0), Some(6)),
        (29.9, upper, (29.0, 30.0), Some(0)),
        (29.9, upper, (f64::NEG_INFINITY, 30.0), None),
        (31.0, upper, (-30.0, 30.0), None),
    ] {
        let ladder = rail_probe_ladder(at, side, interval);
        assert_eq!(ladder.as_ref().map(Vec::len), steps, "{at} in {interval:?}");
        let inwards = if side == upper { -1.0 } else { 1.0 };
        for (step, probe) in (1_u32..).zip(ladder.unwrap_or_default()) {
            assert!((probe - at - inwards * f64::from(step)).abs() <= 1.0e-12, "{probe}");
        }
    }
}

/// A clean tail certifies nothing beside a saddle of the other coordinates, and nothing for a
/// coordinate that isn't the logarithm of a smoothing parameter: such a one can reach its edge
/// (#2453).
#[test]
fn a_clean_tail_is_not_enough_2453() {
    for (curvature, psi, refused) in [
        (2.0, 0, None),
        (-2.0, 0, Some("interior Hessian sub-block is not PSD")),
        (2.0, 2, Some("parameterizes log λ")),
    ] {
        let mut objective =
            analytic(2, Derivative::Unavailable).closed_form(|rho: &Array1<f64>| {
                let fall = 6723.0 * (-rho[0]).exp();
                Ok(beside_a_rail(rho, fall, -fall, 1.0))
            });
        let hessian = Array2::from_diag(&array![1.0, curvature]);
        let verdict = verdict(&mut objective, array![29.9, 0.0], hessian, psi);
        match refused {
            None => {
                let rails = verdict.expect("a clean tail");
                assert_eq!((rails.len(), rails[0].index), (1, 0));
            }
            Some(reason) => {
                let refusal = verdict.expect_err(reason);
                assert!(refusal.contains(reason), "{refusal}");
            }
        }
    }
}

/// Where the two halves of `λ²V''` cancel, what is left of a curvature is the slope with a wrong
/// sign. A negative curvature no larger than the coordinate's own slope is therefore no saddle,
/// and any larger one is (#2349). The coordinate held at its edge has the largest slope and
/// curves down, and neither is read.
#[test]
fn a_curvature_as_small_as_its_slope_is_no_saddle_2349() {
    for (curvature, slope, verdict) in [
        (-1.0216e-3, -1.0228e-3, true),
        (-1.0e-5, 1.0e-3, true),
        (-0.5, -1.0228e-3, false),
        (-1.5e-2, 1.0e-2, false),
        (-1.0e-3, 1.0e-5, false),
        (-1.0e-5, 1.0e-7, false),
    ] {
        let hessian = array![[-3.0, 4.0e-4], [4.0e-4, curvature]];
        let gradient = array![-1.4017, slope];
        let raw = certificate_hessian_is_psd_off_railed(&hessian, &[0], None);
        assert_eq!(raw, Some(false), "{curvature}");
        let judged = certificate_hessian_is_psd_off_railed_above_gradient_floor(
            &hessian,
            &[0],
            &gradient,
            None,
        );
        assert_eq!(judged, Some(verdict), "{curvature} beside {slope}");
        let told = interior_curvature_floor_clearance(&hessian, &[0], &gradient, None);
        let told = told.expect("a finite Hessian");
        assert_eq!((told.gradient_floor, told.cleared), (slope.abs(), verdict));
        assert!((told.interior_min_eigenvalue / curvature - 1.0).abs() <= 1.0e-12, "{told:?}");
    }
}
