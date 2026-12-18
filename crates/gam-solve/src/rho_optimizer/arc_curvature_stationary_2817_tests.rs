//! The trust region stops where its certificate accepts (#2817). It is driven to a band on the
//! slope, and the certificate asks how far the criterion can still fall. On a flat valley the band
//! is by far the stricter of the two: every one of six fits of 50,000 rows ran through its 200
//! iterations there and won `4e-4` in the last hundred, of a criterion of `5e4`. So the bridge asks
//! the certificate's question after every accepted step that bought next to nothing (#3018), and
//! after every step where the route declares its size (#2954).

use super::*;
use crate::rho_optimizer::run::newton_predicted_decrease_at_resolution;
use ndarray::array;
use std::cell::Cell;

/// A score of the usual size. It places the walks and scales no threshold.
const VALUE: f64 = 1.0e3;
/// What a fit of 5,000 rows can tell from no decrease.
const RESOLUTION: f64 = 1.0e-4;
/// A slope below it is stationary to the stall guard.
const BAND: f64 = 1.0e-3;
/// A slope above the band whose Newton step gains `8.45e-5` along a curvature of one, less than the
/// resolution.
const SLOPE: f64 = 1.3e-2;

#[derive(Clone, Copy)]
struct Route {
    resolution: Option<f64>,
    /// The error of the inner solve, where the evaluations publish what they are made of.
    error: Option<f64>,
    /// The rows the route declares; with them the decrement decides.
    rows: Option<usize>,
}

const ROUTE: Route = Route { resolution: Some(RESOLUTION), error: None, rows: None };

/// How a walk ends, and at which evaluation.
#[derive(Debug, PartialEq)]
enum End {
    Goes,
    Stationary(usize),
    Stuck(usize),
}

/// Evaluate the points one after the other, each an accepted step whose model promised nothing. The
/// `k`-th evaluation gives the value and the slope `told(k, ρ)`, and so does a probe of the value
/// between it and the next.
fn walk(
    route: Route,
    points: &[Array1<f64>],
    hessian: &Array2<f64>,
    told: impl Fn(usize, &Array1<f64>) -> (f64, Array1<f64>),
) -> (End, Option<CostStallExit>) {
    let size = route.rows.map_or_else(OuterProblemSize::default, |rows| sized(rows, 10));
    let config = OuterConfig { problem_size: size, ..claim_band_config(BAND) };
    let step = Cell::new(0);
    let dims = hessian.nrows();
    let mut search =
        analytic(dims, Derivative::Analytic).closed_form(|rho: &Array1<f64>| {
            let (value, slope) = told(step.get(), rho);
            let told = evaluation(value, slope, Some(hessian.clone()));
            if let Some(error) = route.error {
                publish(&told, error);
            }
            Ok(told)
        });
    let wide = (Array1::from_elem(dims, -30.0), Array1::from_elem(dims, 30.0));
    let (mut bridge, ledger, exit) = guarded_bridge(&mut search, &config, wide);
    bridge.curvature_stationary_resolution = route.resolution;
    bridge.decrement_verdict_config = Some(&config);
    let mut end = End::Goes;
    for (k, point) in points.iter().enumerate() {
        step.set(k);
        if let Err(stop) = eval_accepted_hessian_3017(&mut bridge, &ledger, point, k) {
            let reason = stop.into_message();
            end = if reason == ARC_CURVATURE_STATIONARY_SENTINEL {
                End::Stationary(k + 1)
            } else {
                assert_eq!(reason, ARC_UNPROGRESSING_STALL_SENTINEL);
                End::Stuck(k + 1)
            };
            break;
        }
    }
    let stop = exit.lock().expect("the walk is over").take();
    let claimed = stop.as_ref().is_some_and(|stop| stop.claim.converged());
    assert_eq!(claimed, matches!(end, End::Stationary(_)), "{end:?}");
    (end, stop)
}

/// A walk of `steps` steps on a curvature of one.
fn on_a_bowl(route: Route, steps: usize, told: impl Fn(f64) -> [f64; 2]) -> End {
    let told = |k: usize, _: &Array1<f64>| {
        let [value, slope] = told(k as f64);
        (value, array![slope])
    };
    walk(route, &vec![array![0.5]; steps], &array![[1.0]], told).0
}

/// The first evaluation is the incumbent; the second has bought nothing, and the point is
/// published as the end. A walk that creeps by less than the resolution, which never counts as
/// stalled, ends there too. One that still falls goes on, and so does one on a route that knows no
/// resolution.
#[test]
fn a_flat_walk_ends_where_the_certificate_accepts_2817() {
    let flat = |_: usize, _: &Array1<f64>| (VALUE, array![SLOPE]);
    let (end, stop) = walk(ROUTE, &vec![array![0.5]; 3], &array![[1.0]], flat);
    assert_eq!(end, End::Stationary(2));
    let stop = stop.expect("the end is published");
    assert_eq!((stop.rho, stop.value), (array![0.5], VALUE));
    assert!((stop.grad_norm - SLOPE).abs() < 1.0e-15);

    let creeping = |k: f64| [VALUE - 1.0e-9 * k, SLOPE * (1.0 - 1.0e-4 * k)];
    assert_eq!(on_a_bowl(ROUTE, 200, creeping), End::Stationary(2));
    assert_eq!(on_a_bowl(ROUTE, 6, |k| [VALUE - k, SLOPE]), End::Goes);
    let unknowing = Route { resolution: None, ..ROUTE };
    assert_eq!(on_a_bowl(unknowing, 2, |_| [VALUE, SLOPE]), End::Goes);
}

/// The slope at a bound that leads out of the box counts as none.
#[test]
fn a_walk_held_by_its_bound_is_stationary_2817() {
    let outward = |_: usize, _: &Array1<f64>| (VALUE, array![1.0]);
    let (end, stop) = walk(ROUTE, &vec![array![-30.0]; 3], &array![[1.0]], outward);
    assert_eq!(end, End::Stationary(2));
    assert_eq!(stop.expect("the end is published").grad_norm, 0.0);
}

/// The gain of a Newton step, `½g²/(1 + √ε)`, is compared with `max(τ − b, b)`, where `τ` is the
/// resolution of the route and `b` the error of the value (#3192). A route that declares no size has
/// `τ = 0` and still stops, at `b` (#3286).
#[test]
fn a_flat_walk_ends_at_the_resolution_of_the_criterion_3286() {
    for (value, tau, error) in [
        (VALUE, RESOLUTION, None),
        (VALUE, RESOLUTION, Some(1.0e-6)),
        (VALUE, RESOLUTION, Some(0.8 * RESOLUTION)),
        (1.0e11, 0.0, None),
    ] {
        let band = value_representation_band(value) + error.unwrap_or(0.0);
        let resolution = f64::max(tau - band, band);
        let critical = (2.0 * resolution * (1.0 + f64::EPSILON.sqrt())).sqrt();
        assert!(critical > BAND, "the guard's own claim must not decide");
        let route = Route { resolution: Some(tau), error, ..ROUTE };
        for (share, end) in [(0.99, End::Stationary(2)), (1.01, End::Goes)] {
            let found = on_a_bowl(route, 2, |_| [value, share * critical]);
            assert_eq!(found, end, "{share} of {critical:e} at {value:e}, error {error:?}");
        }
    }
}

/// Two coordinates. A saddle is no end, however small the slope (#2748), unless the criterion is
/// level along the negative curvature and so contradicts it (#1082, #2612), and the slope is within
/// its band. A slope along next to no curvature is worth a long step. Curvature that is negative by
/// less than the criterion can resolve does not block the end, and a slope along it does.
#[test]
fn the_shape_of_the_criterion_decides_with_its_slope_2817() {
    for (second, slope, level, end) in [
        (-1.0, [1.0e-6, 1.0e-6], false, End::Goes),
        (-1.0, [1.0e-6, 1.0e-6], true, End::Stationary(2)),
        (-1.0, [5.0e-3, 5.0e-3], true, End::Goes),
        (1.0e-9, [0.0, 1.0e-5], true, End::Goes),
        (-1.0e-6, [SLOPE, 0.0], true, End::Stationary(2)),
        (-1.0e-6, [0.0, SLOPE], true, End::Goes),
    ] {
        let slope = Array1::from(slope.to_vec());
        let hessian = array![[1.0, 0.0], [0.0, second]];
        let told = |_: usize, rho: &Array1<f64>| {
            let way = rho - 0.5;
            let model = slope.dot(&way) + 0.5 * way.dot(&hessian.dot(&way));
            (if level { VALUE } else { VALUE + model }, slope.clone())
        };
        let found = walk(ROUTE, &vec![array![0.5, 0.5]; 2], &hessian, told).0;
        assert_eq!(found, end, "curvature {second:e}, slope {slope}");
    }
}

/// A saddle with a slope is left again as long as the trials are new ones: the trust region
/// changes between them although the incumbent doesn't. The same trial from the same incumbent
/// would repeat for ever, and the walk ends as stuck (#2668).
#[test]
fn a_saddle_is_left_until_its_trials_repeat_2817() {
    let points = [0.0, 0.01, 0.02, 0.02].map(|way| array![0.5 + way, 0.5]);
    let flat = |_: usize, _: &Array1<f64>| (VALUE, array![2.0, 0.0]);
    let found = walk(ROUTE, &points, &array![[1.0, 0.0], [0.0, -1.0]], flat).0;
    assert_eq!(found, End::Stuck(4));
}

/// Where the route declares its size the decrement decides, as in the certificate. At 100,000 rows
/// it refuses a point the resolution above would accept: every start of a Poisson fit ended at
/// such a point and was refused afterwards. At 1,000 rows it accepts, and the walk ends at the
/// first such point, however much it still falls: a parameter on its way out of the fit would go
/// on by one e-fold a step. Without a size the walk is judged as before, whatever is published.
#[test]
fn the_decrement_decides_where_the_size_is_declared_2954() {
    let declaring = |rows| Route { rows, error: Some(0.0), ..ROUTE };
    let refused = on_a_bowl(declaring(Some(100_000)), 4, |_| [VALUE, SLOPE]);
    assert!(!matches!(refused, End::Stationary(_)), "{refused:?}");
    let accepted = on_a_bowl(declaring(Some(1_000)), 6, |k| [VALUE - k, 5.0e-3]);
    assert_eq!(accepted, End::Stationary(1));
    assert_eq!(on_a_bowl(declaring(None), 6, |k| [VALUE - k, SLOPE]), End::Goes);
    assert_eq!(on_a_bowl(declaring(None), 4, |_| [VALUE, SLOPE]), End::Stationary(2));
}

/// A walk far from stationary goes on while the values resolve its steps (#3018): `1e-9` is ten
/// thousand times their rounding, which is all the error of a value whose evaluation publishes
/// none (#3287), and nothing against an inner solve that is `1e-6` off. The second stall is one too
/// many. Steps that the values do not resolve one by one count as long as each brings a tenth of
/// what the full step promises, here `5e-3`.
#[test]
fn a_walk_is_stuck_when_the_values_resolve_none_of_its_steps_3018() {
    for (error, slope, step, end) in [
        (None, 1.0, 0.0, End::Stuck(3)),
        (None, 1.0, 1.0e-9, End::Goes),
        (Some(0.0), 1.0, 1.0e-9, End::Goes),
        (Some(1.0e-6), 1.0, 1.0e-9, End::Stuck(3)),
        (Some(1.0e-3), 0.1, 1.0e-3, End::Goes),
        (Some(1.0e-3), 0.1, 4.0e-4, End::Stuck(3)),
    ] {
        let found = on_a_bowl(Route { error, ..ROUTE }, 12, |k| [VALUE - step * k, slope]);
        assert_eq!(found, end, "steps of {step:e} at an error of {error:?}");
    }
}

/// The gain of a Newton step is taken at the resolution the curvature was judged at: a Hessian that
/// is positive at the arithmetic's own shift keeps its gain, one that is negative by less than the
/// resolution has one at that resolution alone, and a saddle has none.
#[test]
fn the_gain_of_a_newton_step_goes_with_the_judgement_of_its_curvature_2817() {
    let gain = |second: f64, slope: [f64; 2], resolution: f64| {
        let hessian = array![[1.0, 0.0], [0.0, second]];
        newton_predicted_decrease_at_resolution(&hessian, &Array1::from(slope.to_vec()), resolution)
    };
    let resolution = 2.0 * RESOLUTION;
    let long = gain(1.0e-9, [0.0, 1.0e-5], resolution);
    assert!(long.is_some_and(|long| long > 10.0 * RESOLUTION), "{long:?}");
    assert_eq!(long, gain(1.0e-9, [0.0, 1.0e-5], 0.0));
    assert_eq!(gain(-1.0e-6, [1.0e-3, 0.0], 0.0), None);
    let found = gain(-1.0e-6, [1.0e-3, 0.0], resolution).expect("positive at the resolution");
    let exact = 0.5e-6 / (1.0 + resolution);
    assert!((found - exact).abs() <= 1.0e-12 * exact, "{found:e} and {exact:e}");
    assert_eq!(gain(-1.0, [1.0e-3, 0.0], resolution), None);
}

/// A search that has used up its iterations ends as it stands and is not run again from there.
#[test]
fn a_used_up_search_is_not_run_again_2817() {
    let problem = analytic(1, Derivative::Analytic)
        .with_initial_rho(array![5.0])
        .with_max_iter(1)
        .with_fallback_policy(FallbackPolicy::Disabled);
    let config = problem.config();
    let quartic = |rho: &Array1<f64>| {
        let off = rho[0] - 0.5;
        let hessian = array![[12.0e6 * off.powi(2)]];
        Ok(evaluation(1.0e6 * off.powi(4), array![4.0e6 * off.powi(3)], Some(hessian)))
    };
    let mut once = problem.closed_form(quartic);
    let capability = once.capability();
    let the_plan = plan(&capability);
    let pass = run_outer_with_plan(&mut once, &config, "once", &capability, &the_plan, true);
    let PlanRunOutcome::Exhausted(pass) = pass.expect("a pass") else {
        panic!("one iteration does not lead to the minimum of a quartic");
    };
    let mut whole = problem.closed_form(quartic);
    let end = crate::rho_optimizer::run::run_outer_uncertified(&mut whole, &config, "whole")
        .expect("the point it stopped at");
    assert!(!end.solver_claimed_convergence());
    assert_eq!((end.rho, end.final_value), (pass.rho, pass.final_value));
    assert_eq!(end.iterations, pass.iterations);
}

/// Both a crawl along the edge of a trust region that never grows and a walk that has to shrink it
/// three times for each step end on the iteration count. The census tells them apart.
#[test]
fn the_census_of_the_steps_tells_a_crawl_from_a_thrash_2735() {
    let census = |steps: Vec<(f64, f64, bool)>| {
        let census = OuterStepCensus::default();
        for (iter, (radius, share, accepted)) in steps.into_iter().enumerate() {
            let step = StepInfo {
                iter,
                step_norm: share * radius,
                predicted_decrease: 1.0e-6,
                actual_decrease: 1.0e-6,
                trust_radius: Some(radius),
                regularization: None,
                line_search_step: None,
            };
            census.observe(&step, accepted);
        }
        census.describe()
    };
    assert_eq!(census(Vec::new()), None);
    let crawl = vec![(0.125, 1.0, true); 40];
    let shrink = |k: i32| {
        let accepted = k % 4 == 3;
        (0.25_f64.powi(k - k / 4), if accepted { 0.5 } else { 1.0 }, accepted)
    };
    let limits = "radius=[1.250e-1, 1.250e-1]";
    for (steps, told) in [
        (crawl, ["accepted=40", "rejected=0", "boundary_limited=40/40", limits]),
        ((0..160).map(shrink).collect(), ["accepted=40", "rejected=120", "boundary_limited=0/40", ""]),
    ] {
        let line = census(steps).expect("steps were taken");
        assert!(told.iter().all(|part| line.contains(part)), "{line}");
    }
}
