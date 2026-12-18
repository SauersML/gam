#![cfg(test)]
//! The time block and the wiggle's block: the cones their coefficients stay in, and what the
//! preparation of a model makes of a time basis, an alias or a scale that does not vary.

use super::fits::{constant, lognormal_spec, lognormal_times, powers, time_block};
use super::*;
use crate::survival::construction::{
    SurvivalBaselineConfig, SurvivalBaselineTarget, SurvivalLikelihoodMode, SurvivalTimeBasisConfig,
    build_survival_time_basis, build_survival_time_offsets_for_likelihood,
    survival_derivative_guard_for_likelihood,
};

/// The time block and the wiggle's block of one coefficient each, both bounded by zero.
const CONES: [usize; 2] = [Family::BLOCK_TIME, Family::BLOCK_LINK_WIGGLE];

fn family_with_two_cones() -> Family {
    Family {
        x_link_wiggle: Some(DesignMatrix::from(columns(&[0.5, 0.25, 0.75]))),
        ..family(probit())
    }
}

/// A step ends on the first bound it meets, so that the bound can become active (#2695, #2714). A
/// step from the bound that leaves it by less than the solvers tolerate is no step out of the cone:
/// a wiggle starts at zero and once refused drifts of 1e-18 (#2719). One that is no number is
/// refused (#2721).
#[test]
fn a_step_ends_on_the_bound_of_its_cone_2719() {
    let family = family_with_two_cones();
    for block in CONES {
        let share = |from: f64, step: f64| {
            let states = states_at(&family, &array![from, 0.0, 0.0, from]);
            family.max_feasible_step_size(&states, block, &array![step])
        };
        for (from, step, expected) in [
            (0.1, -2.0, 0.05),
            (0.1, 2.0, 1.0),
            (0.0, 0.0, 1.0),
            (0.0, -3.291_437e-18, 1.0),
            (0.0, -3.961_401e-6, 0.0),
        ] {
            let found = share(from, step).expect("a share").expect("the block has a cone");
            assert!((found - expected).abs() <= 1e-12, "block {block}, {step} from {from}: {found}");
        }
        let refusal = share(1.0, f64::NAN).expect_err("a step that is no number");
        assert!(refusal.contains("non-finite"), "{refusal}");
    }
}

/// Both blocks take a coefficient that is below its bound by no more than the solvers' own
/// tolerance, which a projection onto the cone leaves behind, and refuse one that is really outside
/// (#1569, #2722).
#[test]
fn an_update_may_miss_its_bound_by_the_solvers_tolerance_1569() {
    let family = family_with_two_cones();
    let states = states_at(&family, &Array1::zeros(4));
    let spec = spec_from_dense("one coefficient", Array2::zeros((3, 1)));
    for block in CONES {
        for (value, taken) in [(0.5, true), (-6.6e-9, true), (-1e-7, false)] {
            let update = family.post_update_block_beta(&states, block, &spec, array![value]);
            assert_eq!(update.is_ok(), taken, "block {block} at {value}: {update:?}");
        }
    }
    // A row of large entries rounds by more, and the tolerance grows with it.
    assert!(roundoff_feasible_slack_tol(1e6) > roundoff_feasible_slack_tol(1.0));
}

/// Every function of time has the bound zero, also one that rises only behind the last event, where
/// no row has a rate (#2332), and one of a time wiggle, whose column is zero. A level has none. A
/// start is moved to the bounds, and offsets that do not hold the least rate are refused.
#[test]
fn every_function_of_time_has_the_bound_zero_2332() {
    let guard = 1e-6;
    let input = |offset: f64| TimeBlockInput {
        initial_beta: Some(array![-0.5, 0.2, -1.5, -2.0]),
        ..time_block(
            [
                array![[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0], [1.0, 2.0, 0.0, 0.0]],
                array![[1.0, 0.5, 0.0, 0.0], [1.0, 1.5, 0.0, 0.0], [1.0, 2.5, 0.6, 0.0]],
                array![[0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
            ],
            offset,
        )
    };
    let prepared = prepare_identified_time_block(&input(guard), guard, 1).expect("a time block");
    let bounds = array![f64::NEG_INFINITY, 0.0, 0.0, 0.0];
    assert_eq!(prepared.coefficient_lower_bounds, Some(bounds));
    assert_eq!(prepared.initial_beta, Some(array![-0.5, 0.2, 0.0, 0.0]));
    let refusal = prepare_identified_time_block(&input(0.0), guard, 1).expect_err("no least rate");
    assert!(refusal.contains("encode the derivative guard"), "{refusal}");
}

/// The time block of splines declares the bounds of its coefficients and nothing else: where they
/// hold, every row has its least rate, because no spline falls and each that rises is bounded.
/// Declaring the rows' rates too gave a vertex with dependent constraints (#3037).
#[test]
fn a_spline_block_declares_only_its_bounds_3037() {
    let n = 80;
    let age_entry = Array1::from_shape_fn(n, |i| 18.0 + 0.5 * i as f64);
    let age_exit = Array1::from_shape_fn(n, |i| age_entry[i] + 1.0 + 2.5 * (i % 7) as f64);
    let config = SurvivalTimeBasisConfig::ISpline {
        degree: 3,
        knots: Array1::zeros(0),
        keep_cols: Vec::new(),
    };
    let basis = build_survival_time_basis(&age_entry, &age_exit, config, Some(4))
        .expect("the splines of the time axis");
    let guard = survival_derivative_guard_for_likelihood(SurvivalLikelihoodMode::LocationScale);
    let designs = [&basis.x_entry_time, &basis.x_exit_time, &basis.x_derivative_time];
    let input = time_block(designs.map(|design| design.to_dense()), guard);
    let prepared = prepare_identified_time_block(&input, guard, 0).expect("a time block");

    let bounds = prepared.coefficient_lower_bounds.as_ref().expect("bounds");
    let declared = prepared.linear_constraints.as_ref().expect("constraints");
    let cone = lower_bound_constraints(bounds).expect("a bounded coefficient");
    assert_eq!((&declared.a, &declared.b), (&cone.a, &cone.b));
    assert_eq!(declared.a.nrows(), bounds.iter().filter(|bound| bound.is_finite()).count());
    for ((row, column), &rate) in prepared.design_derivative_exit.indexed_iter() {
        let bounded = rate == 0.0 || bounds[column] == 0.0;
        assert!(rate >= 0.0 && bounded, "row {row}, column {column}: {rate:e}");
    }
}

/// A time block that brings no start gets one inside its cone, whose rates are those of `log t` as
/// far as its functions can give them. The offsets have no more than the least rate. For times as
/// long as the second ones that is already more than the rate of `log t`.
#[test]
fn a_time_block_without_a_start_gets_one_inside_its_cone() {
    let times = lognormal_times(20, |_| 1.4, 0.5, 11);
    for (age_exit, rises) in [(times.clone(), true), (times * 1e10, false)] {
        let spec = lognormal_spec(&age_exit, constant(20), powers(20, 1));
        assert_eq!(age_exit.iter().all(|t| t.recip() > spec.derivative_guard), rises);
        let prepared = prepare_survival_location_scale_model(&spec).expect("a model");
        let start = prepared.blockspecs[Family::BLOCK_TIME].initial_beta.as_ref().expect("a start");
        let rate = spec.time_block.design_derivative_exit.dot(start)
            + &spec.time_block.derivative_offset_exit;
        assert!(start.iter().all(|&value| value >= 0.0), "{start}");
        assert!(!rises || start.sum() > 0.0, "{start}");
        assert!(rate.iter().all(|&rate| rate >= spec.derivative_guard), "{rate}");
    }
}

/// One scale for every row makes the model the parametric one whatever its time basis and penalty
/// are: here no function moves with time and the penalty leaves no direction free. Only a model
/// without a time basis keeps the clock of its baseline.
#[test]
fn one_scale_puts_log_time_on_the_location() {
    let n = 40;
    let age_exit = lognormal_times(n, |_| 1.4, 0.5, 5);
    let spec = SurvivalLocationScaleSpec {
        time_block: time_block([0.0, 1.0, 0.0].map(|value| Array2::from_elem((n, 6), value)), 1e-6),
        ..lognormal_spec(&age_exit, constant(n), constant(n))
    };
    let prepared = prepare_survival_location_scale_model(&spec).expect("a model");
    let clock = prepared.family.location_log_time.as_ref().expect("log t on the location");
    assert_eq!(clock.value_exit, age_exit.mapv(|t| -t.ln()));
    assert!(prepared.is_reduced_parametric_aft());
    assert_eq!(prepared.blockspecs[Family::BLOCK_TIME].design.ncols(), 0);
    assert_eq!(prepared.time_transform.gauge.raw_total(), 6);

    assert!(log_time_rides_the_location(true, 0, 6));
    assert!(!log_time_rides_the_location(true, 0, 0));
    assert!(!log_time_rides_the_location(true, 1, 6));
    assert!(!log_time_rides_the_location(false, 0, 6));
}

/// What a saved model repeats is the time axis of the fit. A smooth location beside one scale has
/// `log t` on it like the parametric model. Such fits were once saved as warps, and their survival
/// was the same at every time.
#[test]
fn a_saved_time_axis_follows_the_scale_and_not_the_strengths() {
    let n = 40;
    let age_exit = lognormal_times(n, |_| 1.4, 0.5, 3);
    let parametric = SurvivalLocationScaleTimeParameterization::ReducedParametricAft;
    let warp = SurvivalLocationScaleTimeParameterization::MonotoneWarp;
    for (location, log_sigma, direct, axis) in [
        (constant(n), constant(n), true, parametric),
        (powers(n, 2), constant(n), false, parametric),
        (constant(n), powers(n, 2), false, warp),
    ] {
        let spec = lognormal_spec(&age_exit, location, log_sigma);
        let prepared = prepare_survival_location_scale_model(&spec).expect("a model");
        assert_eq!(prepared.is_reduced_parametric_aft(), direct);
        assert_eq!(prepared.time_parameterization(), axis);
    }
}

/// With one scale the baseline's own clock is not part of the likelihood, so the shape of a Weibull
/// baseline cannot change a fit, not in the last bit (#892). This is why such a target is refused
/// and not searched.
#[test]
fn a_baselines_clock_does_not_enter_a_fit_with_one_scale_892() {
    let n = 400;
    let age_exit = lognormal_times(n, |_| 1.4, 0.5, 5);
    let fit_from = |scale: f64, shape: f64| {
        let mut spec = lognormal_spec(&age_exit, constant(n), constant(n));
        let target = SurvivalBaselineConfig {
            target: SurvivalBaselineTarget::Weibull,
            scale: Some(scale),
            shape: Some(shape),
            rate: None,
            makeham: None,
        };
        let (entry, exit, rate) = build_survival_time_offsets_for_likelihood(
            &spec.age_entry,
            &spec.age_exit,
            &target,
            SurvivalLikelihoodMode::LocationScale,
            Some(&spec.inverse_link),
        )
        .expect("the offsets of the baseline");
        assert!(exit.iter().any(|&value| value != 0.0), "the baseline has a clock");
        spec.time_block.offset_entry = entry;
        spec.time_block.offset_exit = exit;
        spec.time_block.derivative_offset_exit = rate + spec.derivative_guard;
        let fit = fit_survival_location_scale_spec(spec).expect("a fit");
        (fit.log_likelihood_at_mode().to_bits(), fit.beta_threshold(), fit.beta_log_sigma())
    };
    assert_eq!(fit_from(3.0, 1.0), fit_from(9.0, 2.5));
}

/// One factor on the time transform, the location and the scale changes no row. The level of the
/// log-scale is therefore fixed, unless an offset of the location, which has no coefficient to
/// take the factor, tells the three apart. A baseline that can shift the time axis by a constant
/// takes the level of the location, by one coefficient or by several.
#[test]
fn a_level_that_another_block_can_take_is_fixed() {
    let n = 4;
    let age_exit = array![5.0, 6.0, 7.0, 8.0];
    let spec = SurvivalLocationScaleSpec {
        event_target: array![1.0, 0.0, 1.0, 1.0],
        inverse_link: InverseLink::Standard(StandardLink::Logit),
        ..lognormal_spec(&age_exit, constant(n), powers(n, 1))
    };
    // The fixed coefficients of the location and of the log-scale, and those the latter keeps.
    let fixed = |spec: &SurvivalLocationScaleSpec| {
        let prepared = prepare_survival_location_scale_model(spec).expect("a model");
        assert!(prepared.family.location_log_time.is_none());
        let kept = prepared.blockspecs[Family::BLOCK_LOG_SIGMA].design.ncols();
        (prepared.threshold_fixed_cols, prepared.log_sigma_fixed_cols, kept)
    };
    assert_eq!(fixed(&spec), (0, 1, 1));

    for (exit, taken) in [
        (array![[2.0], [2.0], [2.0], [2.0]], 1),
        (array![[0.2, 0.8], [0.4, 0.6], [0.7, 0.3], [0.9, 0.1]], 1),
        (array![[0.2], [0.4], [0.7], [0.9]], 0),
        (array![[2e-17], [4e-17], [7e-17], [9e-17]], 0),
    ] {
        let mut spec = spec.clone();
        spec.baseline_theta_tangents = Some(Arc::new(SurvivalBaselineThetaTangents {
            entry: exit.clone(),
            deriv: Array2::zeros(exit.dim()),
            second: [0, 1, 2].map(|_| Array3::zeros((n, exit.ncols(), exit.ncols()))),
            exit,
        }));
        assert_eq!(fixed(&spec).0, taken);
    }

    let shifted = ParameterBlockInput { offset: Array1::from_elem(n, 0.5), ..constant(n) };
    let spec = SurvivalLocationScaleSpec {
        threshold_block: CovariateBlockKind::Static(shifted),
        ..spec
    };
    assert_eq!(fixed(&spec), (0, 0, 2));
}
