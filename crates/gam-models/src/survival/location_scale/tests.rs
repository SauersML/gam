#![cfg(test)]
//! The location-scale survival family against closed forms and against slopes of its own
//! likelihood. `gamlss/derivative_tests.rs` holds the chain of its derivatives along the
//! coefficients and the designs.

use super::*;
use crate::custom_family::evaluate_custom_family_joint_hyper_owned;
use crate::gamlss::design_motion::PsiMotion;
use crate::gamlss::likelihood_rows::{ChannelRowFamily, PointDerivatives};
use gam_math::probability::normal_logsf;
use gam_problem::test_support::spec_from_dense;
use gam_problem::{
    BetaLogisticState, EvalMode, ExactNewtonJointPsiTerms, LinkComponent, MixtureLinkSpec,
};
use gam_solve::mixture_link::state_fromspec;
use ndarray::{Array1, Array3, array};

mod event_rate;
mod fits;
mod time_axis;
mod wiggle_rows;

type Family = SurvivalLocationScaleFamily;

fn probit() -> InverseLink {
    InverseLink::Standard(StandardLink::Probit)
}

fn beta_logistic(shape: [f64; 2]) -> InverseLink {
    InverseLink::BetaLogistic(BetaLogisticState::at(shape[0], shape[1]))
}

fn columns(values: &[f64]) -> Array2<f64> {
    Array1::from(values.to_vec()).insert_axis(Axis(1))
}

/// Three rows and one coefficient in each block. The time coefficient has the bound zero.
fn family(inverse_link: InverseLink) -> Family {
    Family {
        n: 3,
        y: array![1.0, 0.0, 1.0],
        w: array![1.0, 0.8, 1.2],
        inverse_link,
        derivative_guard: 1e-8,
        x_time_entry: Arc::new(columns(&[1.0, 1.0, 1.0])),
        x_time_exit: Arc::new(columns(&[1.2, 0.9, 1.4])),
        x_time_deriv: Arc::new(columns(&[1.0, 1.0, 1.0])),
        time_wiggle_knots: None,
        time_wiggle_degree: None,
        time_wiggle_ncols: 0,
        time_linear_constraints: lower_bound_constraints(&array![0.0]),
        x_threshold: DesignMatrix::from(columns(&[1.0, 0.4, -0.6])),
        x_threshold_entry: None,
        x_threshold_deriv: None,
        x_log_sigma: DesignMatrix::from(columns(&[1.0, -0.3, 0.5])),
        x_log_sigma_entry: None,
        x_log_sigma_deriv: None,
        x_link_wiggle: None,
        wiggle_knots: None,
        wiggle_degree: None,
        location_log_time: None,
        entry_active: Arc::from(vec![true; 3]),
        jeffreys_armed: true,
        baseline_theta_tangents: None,
    }
}

/// Time at entry, at exit and its rate, then the location and the log-scale at exit, at entry
/// and their rates, for four rows.
const CHANNELS: [[f64; SLS_ROW_K]; 4] = [
    [0.2, 0.9, 1.3, 0.6, 0.4, 0.25, 0.3, 0.1, -0.2],
    [-0.4, 0.5, 0.9, -0.8, -0.5, 0.4, -0.25, 0.35, 0.3],
    [1.4, 2.1, 0.8, -1.1, -0.9, 0.2, 0.45, 0.55, -0.35],
    [0.1, 0.6, 1.0, 0.3, 0.2, -0.3, -0.2, 0.15, 0.25],
];

/// The rows of [`CHANNELS`], whose location and scale vary along follow-up. Each block has one
/// coefficient, and the channels are its designs.
fn varying_family(inverse_link: InverseLink, event: [f64; 4]) -> Family {
    let channel = |k: usize| columns(&CHANNELS.map(|row| row[k]));
    let design = |k: usize| DesignMatrix::from(channel(k));
    Family {
        n: 4,
        y: Array1::from_iter(event),
        w: array![1.0, 0.8, 1.2, 1.1],
        x_time_entry: Arc::new(channel(0)),
        x_time_exit: Arc::new(channel(1)),
        x_time_deriv: Arc::new(channel(2)),
        x_threshold: design(3),
        x_threshold_entry: Some(design(4)),
        x_threshold_deriv: Some(design(5)),
        x_log_sigma: design(6),
        x_log_sigma_entry: Some(design(7)),
        x_log_sigma_deriv: Some(design(8)),
        entry_active: Arc::from(vec![true; 4]),
        ..family(inverse_link)
    }
}

/// The number of functions in the basis of a wiggle.
fn wiggle_width(knots: &Array1<f64>, degree: usize) -> usize {
    monotone_wiggle_basis_with_derivative_order(array![0.0].view(), knots, degree, 0)
        .expect("a wiggle's basis")
        .ncols()
}

/// Give the link a wiggle. Its design is zero: the family has the basis at the rows' own indices.
fn with_link_wiggle(family: Family, knots: &Array1<f64>, degree: usize) -> Family {
    let design = Array2::<f64>::zeros((family.n, wiggle_width(knots, degree)));
    Family {
        x_link_wiggle: Some(DesignMatrix::from(design)),
        wiggle_knots: Some(knots.clone()),
        wiggle_degree: Some(degree),
        ..family
    }
}

/// The blocks at the coefficients `beta`. The time block stacks entry, exit and rate, and a block
/// that varies along follow-up exit, entry and rate (#1396).
fn states_at(family: &Family, beta: &Array1<f64>) -> Vec<ParameterBlockState> {
    let stacked = |exit: &DesignMatrix, others: [&Option<DesignMatrix>; 2]| {
        let others = others.into_iter().flatten();
        std::iter::once(exit).chain(others).map(|design| design.to_dense()).collect::<Vec<_>>()
    };
    let time = [&family.x_time_entry, &family.x_time_exit, &family.x_time_deriv];
    let mut designs = vec![
        time.map(|design| design.as_ref().clone()).to_vec(),
        stacked(&family.x_threshold, [&family.x_threshold_entry, &family.x_threshold_deriv]),
        stacked(&family.x_log_sigma, [&family.x_log_sigma_entry, &family.x_log_sigma_deriv]),
    ];
    designs.extend(family.x_link_wiggle.iter().map(|design| vec![design.to_dense()]));
    let offsets = family.joint_block_offsets();
    designs
        .iter()
        .zip(offsets.windows(2))
        .map(|(designs, ends)| {
            let beta = beta.slice(s![ends[0]..ends[1]]).to_owned();
            let eta = designs.iter().flat_map(|design| design.dot(&beta)).collect();
            ParameterBlockState { beta, eta }
        })
        .collect()
}

/// `ℓ = Σ w·[d(log φ(u₁) + log g) + (1 − d)·log S(u₁) − log S(u₀)]` with `u = (h − η_t)/σ` and
/// `g = ḣ/σ`. The scale divides the time transform too, without which a scale that varies is not
/// identified, and a row that entered at the origin has no entry term (#2695).
#[test]
fn the_likelihood_is_that_of_a_truncated_normal_with_its_own_scale_2695() {
    for active in [[true; 3], [false, true, false]] {
        for beta in [array![0.6, 0.2, -0.3], array![0.6, -0.4, 0.7]] {
            let family = Family { entry_active: Arc::from(active), ..family(probit()) };
            let states = states_at(&family, &beta);
            let [time, location, log_sigma] = [0, 1, 2].map(|block| &states[block].eta);
            let row = |i: usize| {
                let scale = (-log_sigma[i]).exp();
                let [entry, exit] = [i, 3 + i].map(|at| (time[at] - location[i]) * scale);
                let density = -0.5 * (exit * exit + std::f64::consts::TAU.ln());
                let event = density + (time[6 + i] * scale).ln();
                let entered = if active[i] { normal_logsf(entry) } else { 0.0 };
                family.w[i]
                    * (family.y[i] * event + (1.0 - family.y[i]) * normal_logsf(exit) - entered)
            };
            let exact: f64 = (0..3).map(row).sum();
            let found = family.log_likelihood_only(&states).expect("a log-likelihood");
            let band = 128.0 * f64::EPSILON * (1.0 + exact.abs());
            assert!((found - exact).abs() <= band, "{active:?} at {beta}: {found:e} for {exact:e}");
        }
    }
}

#[test]
fn an_event_that_is_no_share_is_refused() {
    let family = Family { y: array![1.5, 0.0, 1.0], ..family(probit()) };
    let refusal = family.log_likelihood_only(&states_at(&family, &array![0.1, 0.2, -0.15]));
    let refusal = refusal.expect_err("1.5 events");
    assert!(refusal.contains("event target must lie in [0,1]"), "{refusal}");
}

/// The rate of an event is a difference of two numbers of one size, and on a bound that it may
/// touch it can round to just below zero. The continued logarithm charges such a row more than the
/// guard itself. A rate that is really negative is refused (#1396, #2695).
#[test]
fn a_rate_that_rounds_below_zero_is_charged_and_a_negative_one_refused_1396() {
    let guard = DEFAULT_SURVIVAL_LOCATION_SCALE_DERIVATIVE_GUARD;
    let family = Family { derivative_guard: guard, ..family(probit()) };
    let row = |slope: f64| {
        let state = survival_predictor_state(0.1, 0.2, 1.0, -0.3, -0.3, slope, 0.0, true);
        (state.g, family.exact_row_kernel(0, state))
    };
    let (rate, kernel) = row(-(1.0 + 2.0e-7));
    assert!(rate < 0.0 && -rate < guard, "the rate is {rate:e}");
    // The row has the weight and the event indicator one.
    let log_rate = -kernel.expect("the row is taken").expect("the row has a weight").g[0];
    assert!((log_rate - guarded_log_jet(rate, guard)[0]).abs() <= 1e-12, "{log_rate}");
    assert!(log_rate < guard.ln(), "{log_rate}");
    let refusal = row(-1.5).1.expect_err("a rate of one half below zero");
    assert!(refusal.contains("monotonicity violated"), "{refusal}");
}

/// The working sets of the blocks are the joint gradient's and the joint Hessian's own blocks.
#[test]
fn the_working_sets_are_blocks_of_the_joint_derivatives() {
    let family = varying_family(probit(), [1.0, 0.0, 1.0, 1.0]);
    let states = states_at(&family, &Array1::ones(3));
    let loss = family.derivatives(&states).expect("the rows");
    let gradient = loss.gradient().expect("the gradient");
    let hessian = loss.hessian().expect("the Hessian");
    let sets = family.evaluate(&states).expect("the working sets").blockworking_sets;
    assert_eq!(sets.len(), 3);
    for (block, set) in sets.iter().enumerate() {
        let BlockWorkingSet::ExactNewton { gradient: own, hessian: curvature } = set else {
            panic!("block {block} has its exact gradient and Hessian");
        };
        let curvature = curvature.to_dense()[[0, 0]];
        for (found, joint) in [(own[0], -gradient[block]), (curvature, hessian[[block, block]])] {
            let band = 1e-12 * (1.0 + joint.abs());
            assert!((found - joint).abs() <= band, "block {block}: {found} for {joint}");
        }
    }
}

/// Far out in the tail the indices at entry and at exit are both 4e150 and differ by the scaled
/// time between them alone, which the score of the scale must keep (#2342). The censored row's
/// index is beyond the largest number, and the row has no weight.
#[test]
fn the_derivatives_in_the_scale_hold_in_the_far_tail_2342() {
    let family = Family { w: array![1.0, 0.0, 1.2], ..family(probit()) };
    let location = 0.1 * crate::sigma_link::safe_exp(700.0);
    let ladder = |log_sigma: f64| {
        let states = states_at(&family, &array![0.2, location, log_sigma]);
        let evaluation = family.evaluate(&states).expect("the working sets");
        match &evaluation.blockworking_sets[Family::BLOCK_LOG_SIGMA] {
            BlockWorkingSet::ExactNewton { gradient, hessian } => {
                [evaluation.log_likelihood, gradient[0], -hessian.to_dense()[[0, 0]]]
            }
            _ => panic!("the block has its exact gradient and Hessian"),
        }
    };
    let h = 1e-4;
    let [here, above, below] = [0.0, h, -h].map(|step| ladder(701.0 + step));
    for (order, share) in [(1, 1e-8), (2, 1e-6)] {
        let (exact, slope) = (here[order], (above[order - 1] - below[order - 1]) / (2.0 * h));
        let agree = (exact - slope).abs() <= share * slope.abs().max(1.0);
        assert!(agree && exact.signum() == slope.signum(), "order {order}: {exact} for {slope}");
    }
}

/// `−ℓ`, its gradient, its Hessian and the Hessian's derivative along `u`, in one row.
fn loss_and_derivatives(
    family: &Family,
    states: &[ParameterBlockState],
    u: &Array1<f64>,
) -> Vec<f64> {
    let loss = family.derivatives(states).expect("the rows");
    let mut all = vec![-family.log_likelihood_only(states).expect("a log-likelihood")];
    all.extend(loss.gradient().expect("the gradient"));
    all.extend(loss.hessian().expect("the Hessian"));
    all.extend(loss.hessian_along(u).expect("the Hessian's derivative"));
    all
}

/// The terms of a hyperparameter are the slopes in it of what [`loss_and_derivatives`] gives.
fn assert_slopes(
    what: &str,
    terms: &ExactNewtonJointPsiTerms,
    drift: &Array2<f64>,
    moved: impl Fn(f64) -> Vec<f64>,
) {
    let mut exact = vec![terms.objective_psi];
    exact.extend(terms.score_psi.iter().chain(&terms.hessian_psi).chain(drift));
    let h = 1.0e-4;
    let (above, below) = (moved(h), moved(-h));
    assert_eq!(exact.len(), above.len(), "{what}");
    for (slot, exact) in exact.into_iter().enumerate() {
        let slope = (above[slot] - below[slot]) / (2.0 * h);
        let band = 1.0e-6 * slope.abs().max(1.0);
        assert!((exact - slope).abs() <= band, "{what}, slot {slot}: {exact:.9e} for {slope:.9e}");
    }
}

/// What the `axes` hyperparameters of the family itself move at `states`.
fn own_motion(
    family: &Family,
    states: &[ParameterBlockState],
    axes: usize,
) -> Arc<dyn ExactNewtonJointPsiWorkspace> {
    let blocks = states.iter().map(|state| Array2::zeros((family.n, state.beta.len())));
    let specs: Vec<_> = blocks.map(|design| spec_from_dense("block", design)).collect();
    let layout = CustomFamilyHyperLayout::of_the_family(states.len(), Array1::zeros(axes));
    family
        .exact_newton_joint_psi_workspace(states, &specs, &layout.expect("a layout"))
        .expect("the motions")
        .expect("the family has shapes")
}

/// The shape of a parametric baseline moves the offsets of the time block (#3413).
#[test]
fn the_terms_of_a_baselines_shape_are_slopes_3413() {
    let tangents = Arc::new(SurvivalBaselineThetaTangents {
        entry: array![[0.3, -0.2], [0.0, 0.0], [-0.5, 0.4]],
        exit: array![[0.7, 0.1], [-0.4, 0.6], [0.2, -0.3]],
        deriv: array![[0.15, -0.05], [0.25, 0.1], [-0.1, 0.2]],
        second: [0, 1, 2].map(|_| Array3::zeros((3, 2, 2))),
    });
    let u = array![0.4, -0.7, 0.25];
    for link in [probit(), beta_logistic([0.15, -0.25])] {
        let family =
            Family { baseline_theta_tangents: Some(tangents.clone()), ..family(link.clone()) };
        let states = states_at(&family, &array![0.35, 0.3, -0.1]);
        let axes = family.link_param_axis_count() + tangents.axis_count();
        let motion = own_motion(&family, &states, axes);
        for axis in 0..tangents.axis_count() {
            let psi = family.link_param_axis_count() + axis;
            let terms = motion.first_order_terms(psi);
            let drift = motion.hessian_directional_derivative(psi, &u);
            let parts = [&tangents.entry, &tangents.exit, &tangents.deriv];
            let along: Array1<f64> =
                parts.into_iter().flat_map(|part| part.column(axis).to_owned()).collect();
            assert_slopes(
                &format!("{link:?}, axis {axis}"),
                &terms.expect("the terms").expect("a shape axis"),
                &drift.expect("the drift").expect("a shape axis").into_dense(),
                |step| {
                    let mut states = states.clone();
                    states[Family::BLOCK_TIME].eta.scaled_add(step, &along);
                    loss_and_derivatives(&family, &states, &u)
                },
            );
        }
    }
}

/// The shape of the link, also with rows that entered at the origin, which have no entry term for
/// the link to change, and with a time wiggle (#2904).
#[test]
fn the_terms_of_a_links_shape_are_slopes_2904() {
    let mixture = |shape: [f64; 2]| {
        let spec = MixtureLinkSpec {
            components: vec![LinkComponent::Probit, LinkComponent::Logit, LinkComponent::CLogLog],
            initial_rho: Array1::from_iter(shape),
        };
        InverseLink::Mixture(state_fromspec(&spec).expect("a mixture"))
    };
    let links: [(fn([f64; 2]) -> InverseLink, [f64; 2]); 3] =
        [(beta_logistic, [0.15, -0.25]), (beta_logistic, [0.05, 0.1]), (mixture, [0.4, -0.3])];
    for (link, shape) in links {
        for time_wiggle in [false, true] {
            let family_at = |shape: [f64; 2]| {
                let entry_active = Arc::from([true, false, false]);
                let family = Family { entry_active, ..family(link(shape)) };
                if time_wiggle { wiggle_rows::with_time_wiggle(family) } else { family }
            };
            let family = family_at(shape);
            let bend = (0..family.time_wiggle_ncols).map(|c| 0.05 - 0.01 * c as f64);
            let beta = [0.35].into_iter().chain(bend.clone()).chain([0.3, -0.1]).collect();
            let u = [0.4].into_iter().chain(bend.map(|c| 6.0 * c)).chain([-0.7, 0.25]).collect();
            let states = states_at(&family, &beta);
            let motion = own_motion(&family, &states, 2);
            for axis in 0..2 {
                let terms = motion.first_order_terms(axis);
                let drift = motion.hessian_directional_derivative(axis, &u);
                assert_slopes(
                    &format!("{:?}, time wiggle {time_wiggle}, axis {axis}", link(shape)),
                    &terms.expect("the terms").expect("a shape axis"),
                    &drift.expect("the drift").expect("a shape axis").into_dense(),
                    |step| {
                        let mut shape = shape;
                        shape[axis] += step;
                        loss_and_derivatives(&family_at(shape), &states, &u)
                    },
                );
            }
        }
    }
}

/// The partial along a link's shape has no fifth derivative, and says so instead of taking it as zero.
#[test]
fn the_partial_along_a_links_shape_refuses_a_fifth_derivative_2904() {
    let family = family(beta_logistic([0.15, -0.25]));
    let states = states_at(&family, &array![0.35, 0.3, -0.1]);
    for axes in [&[0][..], &[0, 1]] {
        let motion = ChannelRowFamily::<SLS_ROW_K>::own_motion(&family, &states, axes);
        let PsiMotion::Likelihood(partial) = motion.expect("the partial") else {
            panic!("a link's shape moves the likelihood");
        };
        let u = array![0.4, -0.7, 0.25];
        assert!(partial.loss.along_each(&[&u]).is_ok());
        assert!(partial.loss.along_each(&[&u, &u]).is_err());
    }
}

/// The criterion's gradient in the three strengths, the two shapes of the link and one of the
/// baseline is its slope, and its Hessian the slope of the gradient (#2904, #3413). A ridge on every
/// block keeps the inner solve from stalling.
#[test]
fn the_criterions_derivatives_in_the_shapes_are_slopes_2904() {
    let block = |name: &str, design: &[f64], start: f64| ParameterBlockSpec {
        penalties: vec![PenaltyMatrix::Dense(Array2::eye(1))],
        initial_log_lambdas: array![0.0],
        initial_beta: Some(array![start]),
        ..spec_from_dense(name, columns(design))
    };
    let specs = [
        block("time_transform", &[1.0, 1.0, 1.0, 1.2, 0.9, 1.4, 1.0, 1.0, 1.0], 0.2),
        block("threshold", &[1.0, 0.4, -0.6], 0.35),
        block("log_sigma", &[1.0, -0.3, 0.5], -0.15),
    ];
    // The offsets of the time block are `slope·θ + bend·θ²/2`.
    let slope = array![0.3, 0.1, -0.5, 0.7, -0.4, 0.2, 0.15, 0.25, -0.1];
    let bend = array![-0.2, 0.3, 0.4, 0.1, 0.6, -0.3, 0.05, -0.1, 0.2];
    let third = |of: &Array1<f64>, copy: usize| of.slice(s![3 * copy..3 * (copy + 1)]).to_owned();
    let options =
        BlockwiseFitOptions { compute_covariance: false, inner_tol: 1e-11, ..Default::default() };
    let evaluate = |theta: &Array1<f64>, warm_start: Option<&_>, mode: EvalMode| {
        let (rho, shape) = theta.view().split_at(Axis(0), 3);
        let tangent = &slope + &(&bend * shape[2]);
        let first = |copy: usize| third(&tangent, copy).insert_axis(Axis(1));
        let second = |copy: usize| third(&bend, copy).insert_axis(Axis(1)).insert_axis(Axis(2));
        let family = Family {
            baseline_theta_tangents: Some(Arc::new(SurvivalBaselineThetaTangents {
                entry: first(0),
                exit: first(1),
                deriv: first(2),
                second: [0, 1, 2].map(second),
            })),
            ..family(beta_logistic([shape[0], shape[1]]))
        };
        let mut specs = specs.clone();
        specs[0].offset += &(0.5 * shape[2] * (&slope + &tangent));
        let layout = CustomFamilyHyperLayout::of_the_family(3, shape.to_owned())
            .expect("the shapes' layout");
        let rho = rho.to_owned();
        let point = evaluate_custom_family_joint_hyper_owned(
            &family, &specs, &options, &rho, &layout, warm_start, mode,
        )
        .expect("the criterion")
        .result;
        assert!(point.inner_converged, "no inner mode at {theta}");
        point
    };
    let close = |what: String, exact: f64, slope: f64| {
        let band = 1e-4 * slope.abs().max(1.0);
        assert!((exact - slope).abs() <= band, "{what}: {exact} for {slope}");
    };
    let theta = array![0.0, 0.0, 0.0, 0.15, -0.25, 0.2];
    let base = evaluate(&theta, None, EvalMode::ValueGradientHessian);
    let hessian = base.outer_hessian.as_ref().expect("the criterion has an exact Hessian");
    assert_eq!([base.gradient.len(), hessian.nrows()], [theta.len(); 2]);
    let h = 1e-4;
    for k in 0..theta.len() {
        let [above, below] = [h, -h].map(|step| {
            let mut moved = theta.clone();
            moved[k] += step;
            evaluate(&moved, Some(&base.warm_start), EvalMode::ValueAndGradient)
        });
        let slope = (above.objective - below.objective) / (2.0 * h);
        close(format!("axis {k}"), base.gradient[k], slope);
        for j in 0..theta.len() {
            let slope = (above.gradient[j] - below.gradient[j]) / (2.0 * h);
            close(format!("axes {j} and {k}"), hessian[[j, k]], slope);
        }
    }
}

/// The gradient of the Jeffreys term reads the Hessian's derivative, so that one must not step where
/// an event's index crosses a knot of the warp: the gap there falls with the distance. With warps of
/// degree three it stayed, and the inner solve found no step it could accept (#2695).
#[test]
fn the_hessians_derivative_does_not_step_at_a_knot_of_the_warp_2695() {
    let degree = crate::wiggle::composed_warp_minimum_degree();
    // The third row is an event. Its index is this at the location's coefficient one, and linear in it.
    let crossing = -CHANNELS[2][3] * (-CHANNELS[2][6]).exp();
    let knots =
        Array1::from_shape_fn(2 * degree + 5, |i| crossing + i as f64 - (degree + 2) as f64);
    let family = varying_family(probit(), [1.0, 0.0, 1.0, 1.0]);
    let family = with_link_wiggle(family, &knots, degree);
    let width = 3 + wiggle_width(&knots, degree);
    for amplitude in [1.0e-6, 3.0e-2] {
        let derivatives = |location: f64| -> Vec<f64> {
            let bend = (3..width).map(|c| amplitude * (1.0 + 0.3 * (c - 3) as f64));
            let beta = [1.0, location, 1.0].into_iter().chain(bend).collect();
            let loss = family.derivatives(&states_at(&family, &beta)).expect("the rows");
            Array2::<f64>::eye(width)
                .rows()
                .into_iter()
                .flat_map(|unit| loss.hessian_along(&unit.to_owned()).expect("a derivative"))
                .collect()
        };
        let gap = |h: f64| {
            let (above, below) = (derivatives(1.0 + h), derivatives(1.0 - h));
            above.iter().zip(&below).fold(0.0_f64, |gap, (a, b)| gap.max((a - b).abs()))
        };
        let (wide, narrow) = (gap(1.0e-3), gap(1.0e-5));
        assert!(wide > 0.0 && narrow <= wide / 50.0, "{amplitude}: {narrow:e} after {wide:e}");
    }
}
