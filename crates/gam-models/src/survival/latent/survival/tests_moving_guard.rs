#![cfg(test)]
//! The outer criterion of a latent fit with a baseline chart prices the mass its
//! Laplace law puts inside the derivative guard, so it moves with the guard's
//! bounds even where no guard row is active. A chart axis moves those bounds. On
//! an active row the coefficient mode moves with them too.

use super::*;
use crate::custom_family::{
    BlockwiseFitOptions, CustomFamilyHyperLayout, evaluate_custom_family_joint_hyper_best_mode_shared,
};
use crate::survival::construction::{
    LatentSurvivalFrozenOffsetChart, SurvivalBaselineTarget, build_survival_baseline_offsets,
};
use gam_problem::{EvalMode, PenaltyMatrix};

const ROWS: usize = 12;
const GUARD: f64 = 1e-6;
/// log λ of the time block and of the mean block, then the Weibull chart.
const POINT: [f64; 4] = [0.4, 0.9, 0.2, -0.3];

struct Problem {
    time: TimeBlockInput,
    prepared: PreparedLatentTimeBlock,
    blocks: Vec<ParameterBlockSpec>,
    chart: LatentSurvivalFrozenOffsetChart,
}

const FIRST_EXIT: f64 = 0.6;

fn exits() -> Array1<f64> {
    Array1::from_shape_fn(ROWS, |i| FIRST_EXIT + 0.45 * ((7 * i) % ROWS) as f64)
}

/// Two functions of `x = ln t`. The second one bends only past the first exit, so a
/// rate that is positive at every exit is positive up to the last one: the guard then
/// keeps each row's `q_exit ≥ q_entry`, without which its likelihood does not exist.
fn basis(ages: &Array1<f64>) -> Array2<f64> {
    Array2::from_shape_fn((ROWS, 2), |(i, j)| {
        if j == 0 { ages[i].ln() } else { 0.25 * bend(ages[i]).powi(2) }
    })
}

fn bend(age: f64) -> f64 {
    (age.ln() - FIRST_EXIT.ln()).max(0.0)
}

fn dense(matrix: Array2<f64>) -> DesignMatrix {
    DesignMatrix::Dense(DenseDesignMatrix::from(matrix))
}

fn weibull() -> SurvivalBaselineConfig {
    SurvivalBaselineConfig {
        target: SurvivalBaselineTarget::Weibull,
        scale: Some(2.0),
        shape: Some(1.0),
        rate: None,
        makeham: None,
    }
}

fn problem() -> Problem {
    let entry = Array1::from_shape_fn(ROWS, |i| 0.10 + 0.05 * (i % 5) as f64);
    let exit = exits();
    let rate = Array2::from_shape_fn((ROWS, 2), |(i, j)| {
        if j == 0 { 1.0 / exit[i] } else { 0.5 * bend(exit[i]) / exit[i] }
    });
    let seed = weibull();
    let (offset_entry, offset_exit, derivative_offset_exit) =
        build_survival_baseline_offsets(&entry, &exit, &seed).expect("seed offsets");
    let chart = LatentSurvivalFrozenOffsetChart::new(
        &entry,
        &exit,
        None,
        &seed,
        HazardLoading::Full,
        &offset_entry,
        &offset_exit,
        &derivative_offset_exit,
        &Array1::zeros(ROWS),
    )
    .expect("chart construction")
    .expect("a Weibull baseline has chart coordinates");
    let time = TimeBlockInput {
        design_entry: dense(basis(&entry)),
        design_exit: dense(basis(&exit)),
        design_derivative_exit: dense(rate),
        offset_entry,
        offset_exit,
        derivative_offset_exit,
        penalties: vec![Array2::eye(2)],
        nullspace_dims: vec![0],
        initial_log_lambdas: None,
        initial_beta: None,
    };
    let prepared =
        prepare_latent_time_block(&time, None, &Array1::zeros(ROWS), &Array1::zeros(ROWS), GUARD)
            .expect("time block");
    let mean = ParameterBlockSpec {
        name: "mean".to_string(),
        design: dense(mean_design()),
        offset: Array1::zeros(ROWS),
        penalties: vec![PenaltyMatrix::Dense(Array2::from_diag(&ndarray::array![0.0, 1.0]))],
        nullspace_dims: vec![1],
        initial_log_lambdas: Array1::zeros(1),
        initial_beta: None,
        gauge_priority: 150,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let blocks = vec![build_time_blockspec(&prepared, &time), mean];
    Problem { time, prepared, blocks, chart }
}

fn mean_design() -> Array2<f64> {
    Array2::from_shape_fn((ROWS, 2), |(i, j)| {
        if j == 0 { 1.0 } else { ((5 * i) % ROWS) as f64 / 6.0 - 0.9 }
    })
}

/// The criterion's slope and curvature at [`POINT`] against central differences
/// of its value and slope, along every outer axis. `on_guard` says whether the
/// mode sits on a guard row.
fn assert_derivatives_match<F: LatentBaselineChartFamily>(family: &F, problem: &Problem, on_guard: bool) {
    let theta = Array1::from_iter(POINT);
    let options = BlockwiseFitOptions { inner_tol: 1e-11, ..BlockwiseFitOptions::default() };
    let evaluate = |theta: &Array1<f64>, mode: EvalMode| {
        let (family, blocks) =
            realize_latent_chart_point(
                family, &problem.blocks, &problem.prepared.guard_design, GUARD, &problem.chart, theta,
            )
            .expect("chart point");
        let layout = CustomFamilyHyperLayout::new(
            vec![Vec::new(); blocks.len()],
            vec![0, 1],
            theta.slice(s![2..]).to_owned(),
        )
        .expect("layout");
        let rho = theta.slice(s![..2]).to_owned();
        let found = evaluate_custom_family_joint_hyper_best_mode_shared(
            &family, &blocks, &options, &rho, Arc::new(layout), &[None], mode,
        )
        .expect("outer evaluation");
        assert!(found.result.inner_converged);
        let beta = found.result.warm_start.block_beta_view(F::TIME_BLOCK).expect("time block").to_owned();
        let guard = &blocks[F::TIME_BLOCK];
        let rate = problem.prepared.design_derivative_exit.dot(&beta)
            + guard.stacked_offset.as_ref().expect("stacked offsets").slice(s![2 * ROWS..]);
        assert_eq!(rate.iter().any(|&rate| rate < 10.0 * GUARD), on_guard, "rates at the mode: {rate}");
        found.result
    };
    let base = evaluate(&theta, EvalMode::ValueGradientHessian);
    let hessian = base
        .outer_hessian
        .materialize_dense()
        .expect("dense outer Hessian")
        .expect("the chart axes carry an exact outer Hessian");
    let h = 1e-3;
    for axis in 0..theta.len() {
        let at = |step: f64| {
            let mut moved = theta.clone();
            moved[axis] += step;
            evaluate(&moved, EvalMode::ValueAndGradient)
        };
        let (plus, minus) = (at(h), at(-h));
        let slope = (plus.objective - minus.objective) / (2.0 * h);
        assert!(
            (base.gradient[axis] - slope).abs() <= 1e-5 * slope.abs().max(1.0),
            "axis {axis}: slope {} against central difference {slope}",
            base.gradient[axis]
        );
        let curvature = (&plus.gradient - &minus.gradient) / (2.0 * h);
        for (other, &central) in curvature.iter().enumerate() {
            assert!(
                (hessian[[axis, other]] - central).abs() <= 1e-5 * central.abs().max(1.0),
                "axes {axis}, {other}: curvature {} against central difference {central}",
                hessian[[axis, other]]
            );
        }
    }
}

fn binary_family(problem: &Problem, event_target: Array1<u8>, weight: f64) -> LatentBinaryFamily {
    LatentBinaryFamily {
        entry_at_origin: Array1::from_elem(ROWS, false),
        event_target,
        weights: Array1::from_elem(ROWS, weight),
        latent_sd: 0.5,
        hazard_loading: HazardLoading::Full,
        unloaded_mass_entry: Array1::zeros(ROWS),
        unloaded_mass_exit: Array1::zeros(ROWS),
        x_time_entry: problem.prepared.design_entry.clone(),
        x_time_exit: problem.prepared.design_exit.clone(),
        x_mean: problem.blocks[1].design.clone(),
        time_derivative_guard_rows: problem.prepared.derivative_guard_rows.clone(),
        kernels: Arc::new(KernelStore::new(ROWS)),
        baseline_theta_rows: None,
        jeffreys_armed: false,
    }
}

fn survival_family(problem: &Problem, event_target: Array1<u8>, weight: f64) -> LatentSurvivalFamily {
    let zeros = Array1::<f64>::zeros(ROWS);
    LatentSurvivalFamily {
        entry_at_origin: Array1::from_elem(ROWS, false),
        event_target,
        weights: Array1::from_elem(ROWS, weight),
        latent_sd_fixed: Some(0.5),
        hazard_loading: HazardLoading::Full,
        unloaded_mass_entry: zeros.clone(),
        unloaded_mass_exit: zeros.clone(),
        unloaded_hazard_exit: zeros.clone(),
        x_time_entry: problem.prepared.design_entry.clone(),
        x_time_exit: problem.prepared.design_exit.clone(),
        x_time_derivative_exit: problem.prepared.design_derivative_exit.clone(),
        x_time_right: problem.prepared.design_right.clone(),
        time_offset_right: zeros.clone(),
        unloaded_mass_right: zeros,
        x_mean: problem.blocks[1].design.clone(),
        time_derivative_guard_rows: problem.prepared.derivative_guard_rows.clone(),
        kernels: Arc::new(KernelStore::new(ROWS)),
        baseline_theta_rows: None,
        jeffreys_armed: false,
    }
}

/// The rows' weight where the mode sits on its guard. At weights from 5 to 40 the constrained
/// inner solve of these rows stops before its certificate, so there is no mode to differentiate.
const ON_GUARD_WEIGHT: f64 = 60.0;

/// The four earliest exits are events and everything later is censored, so the
/// rate at the last exit falls onto its guard.
fn early_events() -> Array1<u8> {
    Array1::from_shape_fn(ROWS, |i| u8::from((7 * i) % ROWS < 4))
}

#[test]
fn latent_binary_criterion_differentiates_the_moving_guard() {
    let problem = problem();
    // Events spread over all exit ages, which keeps the rate off its guard.
    let events = Array1::from_shape_fn(ROWS, |i| u8::from(i % 3 != 0));
    assert_derivatives_match(&binary_family(&problem, events, 1.0), &problem, false);
}

#[test]
fn latent_survival_criterion_differentiates_the_moving_guard() {
    let problem = problem();
    // The first and the last exit are events, whose `ln q̇` keeps the rate off its guard.
    let events = Array1::from_shape_fn(ROWS, |i| u8::from(i % 3 != 1));
    assert_derivatives_match(&survival_family(&problem, events, 1.0), &problem, false);
}

#[test]
fn latent_binary_criterion_differentiates_a_mode_on_the_moving_guard() {
    let problem = problem();
    assert_derivatives_match(&binary_family(&problem, early_events(), ON_GUARD_WEIGHT), &problem, true);
}

#[test]
fn latent_survival_criterion_differentiates_a_mode_on_the_moving_guard() {
    let problem = problem();
    assert_derivatives_match(&survival_family(&problem, early_events(), ON_GUARD_WEIGHT), &problem, true);
}

/// A start whose rate is positive at every exit falls between the last exits and
/// their right bounds. An interval row's guard moves it to where every row rises.
#[test]
fn an_interval_row_keeps_the_rise_its_likelihood_needs() {
    let time = TimeBlockInput {
        initial_beta: Some(ndarray::array![0.5, -1.3]),
        ..problem().time
    };
    let exit = exits();
    let right = &exit + 6.0;
    let design_right = dense(basis(&right));
    let (_, offset_right, _) =
        build_survival_baseline_offsets(&exit, &right, &weibull()).expect("right offsets");
    let least_rise = |code: u8| {
        let codes = Array1::from_elem(ROWS, code);
        let prepared = prepare_latent_time_block(&time, Some(&design_right), &offset_right, &codes, GUARD)
            .expect("time block");
        let start = prepared.initial_beta.expect("a guarded block has a start");
        let rise = (&prepared.design_right - &prepared.design_exit).dot(&start) + &offset_right - &time.offset_exit;
        rise.iter().copied().fold(f64::INFINITY, f64::min)
    };
    assert!(least_rise(0) < -0.1, "the start falls: {}", least_rise(0));
    assert!(least_rise(LATENT_SURVIVAL_EVENT_INTERVAL) > 0.0, "{}", least_rise(LATENT_SURVIVAL_EVENT_INTERVAL));
}
