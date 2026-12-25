//! A subject's marginal log-likelihood against integrals worked out by other means.

use super::derivatives::node_derivatives;
use super::*;
use crate::chain::Grid;
use crate::marginal::node_likelihood;

#[test]
fn the_marginal_of_one_and_of_two_nodes_is_the_dense_integral() {
    let one = (subject(1, &[1.0], &[0.8], &[2.0]), vec![0.3], [0.9], [1.0]);
    let two = (subject(1, &[0.0, 0.7], &[0.5, 0.6], &[1.0, 0.0]), vec![-0.2, 0.4], [1.1], [1.2]);
    for ((nodes, eta0, loading, rate), order, bar) in [(one, 41, 1e-8), (two, 25, 1e-6)] {
        let gh = GaussHermite::new(order).expect("rule");
        let inputs = inputs_of(&nodes, &eta0, &loading, &rate, &gh);
        assert_near(format_args!("{} nodes", nodes.len()), loglik(&inputs), dense_loglik(&inputs, 801), bar);
    }
}

#[test]
fn zero_loadings_reduce_to_the_poisson_likelihood() {
    let gh = GaussHermite::new(21).expect("rule");
    let nodes = subject(2, &[0.0, 0.5, 1.5], &[0.4, 0.0, 0.7], &[0.0, 0.0, 1.0, 0.0, 0.0, 2.0]);
    let (eta0, rates) = ([0.1_f64, -0.3, 0.5, 0.2, -0.1, 0.4], [1.0_f64, 1.35]);
    let out = node_derivatives(&inputs_of(&nodes, &eta0, &[0.0; 4], &rates, &gh)).expect("marginal");
    let mut expected = 0.0;
    for (((count, exposure), eta), score) in nodes.counts.iter().zip(&nodes.exposures).zip(eta0).zip(&out.scores) {
        expected += count * eta - exposure * eta.exp();
        // The smoothed marginal drops tail mass below 1e-11 of the peak.
        assert_near("a posterior score", *score, count - exposure * eta.exp(), 1e-9);
    }
    assert_near("the log-likelihood", out.loglik, expected, 1e-12);
    // Without loadings the rates are unidentified, and nothing moves with them.
    for k in 0..2 {
        let rates: [OneSeed; 2] = std::array::from_fn(|l| Rows::seed(rates[l], [f64::from(l == k)]));
        let slope = loglik(&inputs_of(&nodes, &eta0.map(constant), &[constant(0.0); 4], &rates, &gh)).rows[0];
        assert_near(format_args!("the slope in rate {k}"), slope, 0.0, 1e-8);
    }
}

/// The filter converges to the dense integral as the order grows, on chains whose predicted
/// density falls off a compensator wall and is carried from grid to grid across short gaps
/// (gam#4594). Interpolating the log density without its concavity bounds diverged on the
/// one-atom chains at order 33.
#[test]
fn a_long_chain_converges_to_the_dense_integral_as_the_order_grows_4594() {
    let events: Vec<f64> = (0..30).map(|n| f64::from(n % 7 == 3)).collect();
    let times: Vec<f64> = (0..30).map(f64::from).collect();
    for (atoms, loading, kappa, exposure, orders) in [
        (1, 2.0, 0.005, 0.05, &[9, 17, 33, 65][..]),
        (1, 2.0, 0.02, 1.0, &[9, 17, 33, 65]),
        (1, 3.0, 0.1, 0.3, &[9, 17, 33, 65]),
        (2, 1.5, 0.1, 0.3, &[9, 17]),
    ] {
        let exposures: Vec<f64> = events.iter().map(|event| exposure * (1.0 - event)).collect();
        let nodes = subject(1, &times, &exposures, &events);
        let (loadings, rates) = (vec![loading; atoms], vec![kappa; atoms]);
        let rules: Vec<GaussHermite> = orders.iter().map(|&order| GaussHermite::new(order).expect("rule")).collect();
        let inputs = |gh| inputs_of(&nodes, &[0.0; 30], &loadings, &rates, gh);
        let exact = dense_loglik(&inputs(&rules[0]), [801, 161][atoms - 1]);
        let errors: Vec<f64> = rules.iter().map(|gh| (loglik(&inputs(gh)) - exact).abs()).collect();
        assert!(errors[1] < errors[0], "order 17 is no better than order 9: {errors:?}");
        assert!(errors[1..].iter().all(|error| *error < 0.05), "{errors:?}");
    }
}

/// A subject's log marginal has a continuous slope in the loading where an inner point crosses
/// the hull's edge (the first history) and where the interpolant meets a bound (the second).
/// Switched at once, those left steps of 1.2e-4 and 1.7e-4 in these slopes, more than a fit's
/// inner solve must reach.
#[test]
fn a_subjects_marginal_has_no_step_in_its_slope_4594() {
    let times: Vec<f64> = (0..9).map(f64::from).collect();
    for (order, start, bar, counts, exposures) in [
        (5, 1.3, 2e-3, [1, 1, 1, 0, 0, 0, 0, 0, 1], [0.3, 4.0, 4.0, 0.3, 1.5, 4.0, 1.5, 1.5, 1.5]),
        (7, 2.0, 5e-4, [0, 1, 1, 0, 0, 0, 0, 0, 0], [0.3, 0.3, 0.3, 1.5, 4.0, 0.3, 0.3, 1.5, 1.5]),
    ] {
        let nodes = subject(1, &times, &exposures, &counts.map(f64::from));
        let gh = GaussHermite::new(order).expect("rule");
        let step = 2.5e-4;
        let loading = |k: usize| start + step * k as f64;
        let at = |a: f64, read: &dyn Fn(&SubjectInputs<'_, f64>) -> f64| {
            // The prior-mean centring taken back out.
            read(&inputs_of(&nodes, &[0.2 + 0.5 * a * a; 9], &[a], &[-0.98_f64.ln()], &gh))
        };
        let values: Vec<f64> = (0..61).map(|k| at(loading(k), &|inputs| loglik(inputs))).collect();
        let exact = at(start, &|inputs| dense_loglik(inputs, 801));
        assert_near(format_args!("order {order}"), values[0], exact, bar);
        for (k, w) in values.windows(5).enumerate() {
            // A step `s` of the slope moves this by up to `2 s step`.
            let jump = (w[0] - 4.0 * w[1] + 6.0 * w[2] - 4.0 * w[3] + w[4]).abs() / (2.0 * step);
            assert!(jump < 1e-6, "order {order}: a step of {jump:.1e} in the slope near loading {}", loading(k + 2));
        }
    }
}

/// Two factors over gaps so short that the inner points at the hull's edge fall just past it, at
/// an order whose polynomial grows fast there. Extrapolated without a lower bound it pulled one
/// line of readings far down, the next axis read an end pair that pointed upwards, and the
/// predicted density lost its mass. The value is the finest grid's, and an independent
/// implementation of the filter gives the same.
#[test]
fn the_polynomial_past_the_hull_is_bounded_from_below_4594() {
    let nodes = four_nodes([0.0, 0.004, 0.011, 0.016]);
    for (order, bar) in [(9, 1e-6), (17, 2e-9), (31, 2e-9)] {
        let gh = GaussHermite::new(order).expect("rule");
        let value = loglik(&inputs_of(&nodes, &[0.2, -0.3].repeat(4), &[0.8, -0.4, 0.3, 0.6], &[0.82, 1.65], &gh));
        assert_near(format_args!("order {order}"), value, -2.504032121, bar);
    }
}

/// Atoms of one rate that load on one mark are, together, one atom of loading `|a|`. The events
/// pin their weighted sum and leave the rest free, so their joint law is a ridge. Axes of the
/// atoms' own spreads step over it, and a higher order made the likelihood worse (gam#4594).
#[test]
fn two_atoms_on_one_mark_are_one_atom_of_their_joint_loading_4594() {
    let (count, dt) = (120, 0.05);
    let events: Vec<f64> = (0..count).map(|n| f64::from(n % 4 == 3)).collect();
    let times: Vec<f64> = (0..count).map(|n| dt * f64::from(n)).collect();
    let exposures: Vec<f64> = events.iter().map(|event| dt * (1.0 - event)).collect();
    let nodes = subject(1, &times, &exposures, &events);
    let value = |loadings: &[f64], order: usize| {
        let gh = GaussHermite::new(order).expect("rule");
        loglik(&inputs_of(&nodes, &vec![1.0; events.len()], loadings, &vec![0.4; loadings.len()], &gh))
    };
    let one = value(&[1.07_f64.hypot(1.6)], 41);
    for order in [11, 15] {
        assert_near(format_args!("two atoms at order {order}"), value(&[1.07, 1.6], order), one, 0.01);
    }
}

/// Two atoms are a pair without an order, so taking them the other way round leaves the
/// likelihood alone. With an atom that all but stands still beside a moving one, the smoother
/// lost more than half its digits when the axes took the moving one first: the most likely path
/// never settled to the `1e-8` it is held to, and the history was refused (gam#4636).
#[test]
fn a_nearly_static_atom_beside_a_moving_one_leaves_the_history_its_path_4636() {
    let (count, dt) = (400, 0.02);
    let events: Vec<f64> = (0..count).map(|n| f64::from(n % 37 == 36)).collect();
    let times: Vec<f64> = (0..count).map(|n| dt * f64::from(n)).collect();
    let exposures: Vec<f64> = events.iter().map(|event| dt * (1.0 - event)).collect();
    let nodes = subject(1, &times, &exposures, &events);
    let gh = GaussHermite::new(17).expect("rule");
    let value = |loadings: &[f64], rates: &[f64]| loglik(&inputs_of(&nodes, &vec![-0.8; events.len()], loadings, rates, &gh));
    let (moving_first, slow_first) = (value(&[0.74, 0.3], &[0.38, 1e-10]), value(&[0.3, 0.74], &[1e-10, 0.38]));
    assert_near("the atoms the other way round", moving_first, slow_first, 1e-9);
}

/// A static factor's loading far beyond the data moves all of a mark's rate to people nobody
/// saw, so a history without events has likelihood one. Between 37 and 39 the rate at the mode
/// is a number too small for full precision.
#[test]
fn a_history_without_events_is_certain_under_a_loading_without_bound() {
    let nodes = subject(1, &[0.0, 0.5, 1.0], &[0.3, 0.3, 0.4], &[0.0; 3]);
    let gh = GaussHermite::new(9).expect("rule");
    for loading in (120..=180).map(|k| f64::from(k) / 4.0) {
        let value = loglik(&inputs_of(&nodes, &[-4.0; 3], &[loading], &[0.0], &gh));
        assert_near(format_args!("loading {loading}"), value, 0.0, 1e-9);
    }
}

/// A baseline of −800 at a state that adds 800 is a rate of one, not `0 · ∞`, with its slope.
#[test]
fn a_finite_combined_log_rate_keeps_its_value_and_slope() {
    let rule = GaussHermite::new(3).expect("rule");
    let grid = Grid::new(&rule, vec![constant(800.0)], vec![constant(1.0)], vec![0], &constant(0.0));
    let loading = Rows::seed(1.0, [1.0]);
    let node = node_likelihood(
        &grid, &[constant(-800.0)], &[loading], &[0.0], &[1.0], None, Some(&[constant(0.0)]), 1, 1, false,
    );
    assert_near("the value", node.ell[1].base, -1.0, 1e-12);
    assert_near("the slope", node.ell[1].rows[0], -800.0, 1e-9);
    assert!(node.ell.iter().all(|ell| ell.base.is_finite() && ell.rows[0].is_finite()));
}
