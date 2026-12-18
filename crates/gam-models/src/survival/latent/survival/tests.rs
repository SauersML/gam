//! The latent families: every derivative of the likelihood is that of the one before it, a row
//! keeps its digits where a mass nearly vanishes, and what a fit refuses.

use super::baseline_chart_pairs::LatentChartPasses;
use super::row_likelihood::{LatentJet, latent_log_difference};
use super::*;
use crate::survival::construction::{
    SurvivalBaselineOffsetChart, SurvivalBaselineTarget, build_latent_survival_baseline_offsets,
};
use crate::survival::lognormal_kernel::log_kernel_bundle;
use crate::test_support::{
    assert_derivatives, assert_likelihood_derivatives, entries, moved, unit,
};
use gam_problem::test_support::spec_from_dense;
use ndarray::array;

const KINDS: [(&str, u8); 3] =
    [("right-censored", 0), ("exact", 1), ("interval", LATENT_SURVIVAL_EVENT_INTERVAL)];

fn dense(matrix: Array2<f64>) -> DesignMatrix {
    DesignMatrix::Dense(DenseDesignMatrix::from(matrix))
}

/// Rows whose whole hazard carries the frailty, with its spread to be learned. The time designs are
/// those of `q` at entry and exit, of its rate at exit, and of `q` at the right end of an interval.
fn survival_rows(
    events: Array1<u8>,
    weights: Array1<f64>,
    [entry, exit, rate, right]: [Array2<f64>; 4],
    mean: Array2<f64>,
) -> LatentSurvivalFamily {
    let none = Array1::<f64>::zeros(events.len());
    LatentSurvivalFamily {
        entry_at_origin: Array1::from_elem(events.len(), false),
        event_target: events,
        weights,
        latent_sd_fixed: None,
        hazard_loading: HazardLoading::Full,
        unloaded_mass_entry: none.clone(),
        unloaded_mass_exit: none.clone(),
        unloaded_hazard_exit: none.clone(),
        x_time_entry: Arc::new(entry),
        x_time_exit: Arc::new(exit),
        x_time_derivative_exit: Arc::new(rate),
        x_time_right: Arc::new(right),
        time_offset_right: none.clone(),
        unloaded_mass_right: none,
        x_mean: dense(mean),
        time_derivative_guard_rows: None,
        kernels: Arc::new(KernelStore::new(64)),
        baseline_theta_rows: None,
        jeffreys_armed: true,
    }
}

/// `rows` of which only `events` is seen: whether the event came before the exit. The spread is
/// given.
fn binary_rows(
    rows: LatentSurvivalFamily,
    events: Array1<u8>,
    latent_sd: f64,
) -> LatentBinaryFamily {
    LatentBinaryFamily {
        entry_at_origin: rows.entry_at_origin,
        event_target: events,
        weights: rows.weights,
        latent_sd,
        hazard_loading: rows.hazard_loading,
        unloaded_mass_entry: rows.unloaded_mass_entry,
        unloaded_mass_exit: rows.unloaded_mass_exit,
        x_time_entry: rows.x_time_entry,
        x_time_exit: rows.x_time_exit,
        x_mean: rows.x_mean,
        time_derivative_guard_rows: None,
        kernels: rows.kernels,
        baseline_theta_rows: None,
        jeffreys_armed: true,
    }
}

/// One row whose coefficients are its primaries: `q` at entry and exit, its rate at exit, `q` at
/// the right end of an interval, the location of the log frailty and the log of its spread.
fn own_primaries(event: u8) -> LatentSurvivalFamily {
    let designs = [0, 1, 2, 3].map(|column| {
        Array2::from_shape_fn((1, 4), |(_, other)| if other == column { 1.0 } else { 0.0 })
    });
    LatentSurvivalFamily {
        hazard_loading: HazardLoading::LoadedVsUnloaded,
        unloaded_mass_entry: array![0.01],
        unloaded_mass_exit: array![0.02],
        unloaded_mass_right: array![0.05],
        unloaded_hazard_exit: array![0.08],
        ..survival_rows(array![event], array![1.0], designs, array![[1.0]])
    }
}

/// A row of each kind, with a hazard that no frailty multiplies beside the one it does.
fn three_rows() -> LatentSurvivalFamily {
    let designs = [
        array![[1.0, -0.2], [0.4, 0.7], [0.6, 0.3]],
        array![[1.3, 0.1], [0.9, 1.0], [1.1, 0.5]],
        array![[0.8, 0.4], [0.6, 0.5], [0.7, 0.45]],
        array![[1.3, 0.1], [0.9, 1.0], [1.4, 0.8]],
    ];
    let mean = array![[1.0, -0.3], [0.2, 0.9], [0.5, 0.4]];
    let events = array![1, 0, LATENT_SURVIVAL_EVENT_INTERVAL];
    LatentSurvivalFamily {
        hazard_loading: HazardLoading::LoadedVsUnloaded,
        unloaded_mass_entry: array![0.02, 0.03, 0.025],
        unloaded_mass_exit: array![0.05, 0.08, 0.06],
        unloaded_mass_right: array![0.0, 0.0, 0.09],
        unloaded_hazard_exit: array![0.04, 0.0, 0.0],
        ..survival_rows(events, array![1.0, 0.7, 0.9], designs, mean)
    }
}

fn three_rows_at() -> Array1<f64> {
    array![0.15, 0.25, 0.1, -0.15, 0.35_f64.ln()]
}

/// Rows with `q_entry = β₀` and `q_exit = β₀ + dβ₁` for a positive `d` of each: whatever the
/// coefficients, `q` rises to the exit and on to the right end as long as `β₁` is positive.
fn four_rows(events: Array1<u8>) -> LatentSurvivalFamily {
    let line = |slopes: [f64; 4]| {
        Array2::from_shape_fn((4, 2), |(row, column)| if column == 0 { 1.0 } else { slopes[row] })
    };
    let rate = Array2::from_shape_fn((4, 2), |(_, column)| column as f64);
    let designs = [line([0.0; 4]), line([0.35, 0.9, 1.7, 2.6]), rate, line([0.35, 0.9, 2.2, 2.6])];
    survival_rows(events, array![1.0, 0.8, 1.1, 1.3], designs, line([-0.4, 0.15, 0.6, -0.9]))
}

fn four_rows_at(log_sigma: f64) -> Array1<f64> {
    array![-0.60, 0.85, -0.25, 0.40, log_sigma]
}

/// Exact and censored rows with four columns of time and three of the mean.
fn many_rows() -> LatentSurvivalFamily {
    let rows = 24;
    let over_rows = |value: fn(usize) -> f64| Array1::from_shape_fn(rows, value);
    let over_time = |value: fn(usize, usize) -> f64| {
        Array2::from_shape_fn((rows, 4), |(row, column)| value(row, column))
    };
    let exit = over_time(|i, j| {
        0.35 + 0.025 * ((2 * i + j) % 10) as f64 - if j == 2 { 0.08 } else { 0.0 }
    });
    let designs = [
        over_time(|i, j| 0.2 + 0.03 * ((i + 2 * j) % 9) as f64 - if j == 1 { 0.12 } else { 0.0 }),
        exit.clone(),
        over_time(|i, j| 0.45 + 0.015 * ((i + 3 * j) % 8) as f64),
        exit,
    ];
    let mean = Array2::from_shape_fn((rows, 3), |(i, j)| {
        0.1 + 0.04 * ((3 * i + j) % 7) as f64 - if j == 0 { 0.18 } else { 0.0 }
    });
    let events = Array1::from_shape_fn(rows, |i| u8::from(i % 3 == 0));
    LatentSurvivalFamily {
        hazard_loading: HazardLoading::LoadedVsUnloaded,
        unloaded_mass_entry: over_rows(|i| 0.015 + 0.0015 * (i % 11) as f64),
        unloaded_mass_exit: over_rows(|i| 0.06 + 0.002 * (i % 13) as f64),
        unloaded_hazard_exit: over_rows(|i| {
            if i % 4 == 0 { 0.018 + 0.001 * (i % 5) as f64 } else { 0.0 }
        }),
        ..survival_rows(events, over_rows(|i| 0.55 + 0.03 * (i % 7) as f64), designs, mean)
    }
}

/// The blocks of `family` at the coefficients `beta`.
fn states_at<F: LatentRowFamily>(family: &F, beta: &Array1<f64>) -> Vec<ParameterBlockState> {
    let slices = family.joint_slices();
    let rows = family.row_weights().len();
    let time = beta.slice(s![slices.time]).to_owned();
    let mean = beta.slice(s![slices.mean]).to_owned();
    let mut eta = Array1::<f64>::zeros(3 * rows);
    for (part, design) in family.time_designs().into_iter().take(3).enumerate() {
        if let Some(design) = design {
            eta.slice_mut(s![part * rows..(part + 1) * rows]).assign(&design.dot(&time));
        }
    }
    let mut states = vec![
        ParameterBlockState { beta: time, eta },
        ParameterBlockState { eta: family.mean_design().dot(&mean), beta: mean },
    ];
    if let Some(range) = slices.log_sigma {
        let log_sigma = beta.slice(s![range]).to_owned();
        states.push(ParameterBlockState { eta: log_sigma.clone(), beta: log_sigma });
    }
    states
}

fn specs_of(states: &[ParameterBlockState]) -> Vec<ParameterBlockSpec> {
    states
        .iter()
        .map(|state| spec_from_dense("block", Array2::zeros((state.eta.len(), state.beta.len()))))
        .collect()
}

fn directions(length: usize) -> [Array1<f64>; 2] {
    [
        Array1::from_shape_fn(length, |i| (1.7 * i as f64).cos()),
        Array1::from_shape_fn(length, |i| (0.5 + 2.3 * i as f64).sin()),
    ]
}

fn check<F: LatentRowFamily + CustomFamily>(case: &str, family: &F, beta: &Array1<f64>) {
    let specs = specs_of(&states_at(family, beta));
    let [u, v] = directions(beta.len());
    let states = |beta: &Array1<f64>| states_at(family, beta);
    assert_likelihood_derivatives(case, family, &specs, states, beta, [&u, &v]);
}

#[test]
fn a_row_of_each_kind_has_the_derivatives_of_its_likelihood_2677() {
    let point = array![-1.2, -0.4, 0.73, 0.5, -0.15, 0.3];
    for (kind, event) in KINDS {
        let learned = own_primaries(event);
        check(&format!("{kind}, spread learned"), &learned, &point);
        let given = LatentSurvivalFamily { latent_sd_fixed: Some(1.35), ..learned };
        check(&format!("{kind}, spread given"), &given, &point.slice(s![..5]).to_owned());
    }
}

#[test]
fn a_survival_fit_has_the_derivatives_of_its_likelihood_2714_2677() {
    check("a hazard without frailty beside", &three_rows(), &three_rows_at());
    for log_sigma in [-2.0, -0.7, 0.0, 0.9, 2.0] {
        let family = four_rows(array![1, 0, 1, 1]);
        check(&format!("log spread {log_sigma}"), &family, &four_rows_at(log_sigma));
    }
    let beta = array![0.18, 0.11, 0.07, 0.13, -0.09, 0.05, 0.12, 0.42_f64.ln()];
    check("many rows", &many_rows(), &beta);
}

#[test]
fn a_yes_or_no_fit_has_the_derivatives_of_its_likelihood_2677() {
    let family = binary_rows(three_rows(), array![1, 0, 1], 0.35);
    for beta in [array![0.15, 0.25, 0.1, -0.15], array![0.6, 0.25, -0.2, 0.15]] {
        check(&format!("at {beta}"), &family, &beta);
    }
}

/// A step is judged by the difference of two log-likelihoods from different hooks. A gap between
/// them does not shrink with the step: at a small radius it once refused every one.
#[test]
fn a_fit_has_one_log_likelihood_2714() {
    let family = four_rows(array![1, 0, 1, 1]);
    for log_sigma in [-2.5, -1.5, -0.7, 0.0, 0.7, 1.5, 2.5] {
        for shift in [-0.8, -0.3, 0.0, 0.35, 0.9] {
            let states = states_at(&family, &moved(&four_rows_at(log_sigma), 0, shift));
            let judged = family.log_likelihood_only(&states).expect("the value of a trial step");
            let stepped = family
                .exact_newton_joint_gradient_evaluation(&states, &specs_of(&states))
                .expect("gradient")
                .expect("the family has a joint gradient")
                .log_likelihood;
            let summed = family.evaluate(&states).expect("working sets").log_likelihood;
            for other in [stepped, summed] {
                assert!(
                    (judged - other).abs() <= 1e-13 * judged.abs().max(1.0),
                    "log spread {log_sigma}, shift {shift}: {judged} against {other}"
                );
            }
        }
    }
}

/// The coordinates of a baseline move the offsets of the rows, and one of them the hazard that no
/// frailty multiplies. Along one, the terms are derivatives of the fit with the baseline held;
/// along two, they are derivatives of the terms along one.
fn check_baseline<F: LatentRowFamily + LatentBaselineChartFamily>(
    case: &str,
    family: &F,
    baseline: &SurvivalBaselineConfig,
    loading: HazardLoading,
    beta: &Array1<f64>,
) {
    let entry = array![0.4, 0.7, 1.1, 0.5];
    let (exit, right) = (array![1.9, 2.6, 3.4, 4.2], array![2.5, 3.2, 4.6, 5.0]);
    let [to_exit, to_right] = [&exit, &right].map(|end| {
        build_latent_survival_baseline_offsets(&entry, end, baseline, loading).expect("offsets")
    });
    let chart = SurvivalBaselineOffsetChart::new(
        &entry,
        &exit,
        Some(&right),
        baseline,
        loading,
        &to_exit.loaded_eta_entry,
        &to_exit.loaded_eta_exit,
        &to_exit.loaded_derivative_exit,
        &to_right.loaded_eta_exit,
    )
    .expect("chart")
    .expect("the baseline has coordinates");
    let [direction, _] = directions(beta.len());

    let realized = |theta: &Array1<f64>| {
        let geometry = Arc::new(chart.evaluate(theta).expect("a point of the chart"));
        let family = family.at_chart_point(Arc::clone(&geometry), None);
        let mut states = states_at(&family, beta);
        states[F::TIME_BLOCK].eta += &gam_linalg::utils::stack_offsets(&[
            &geometry.offset_entry,
            &geometry.offset_exit,
            &geometry.derivative_offset_exit,
        ]);
        (family, geometry, states)
    };
    let held = |theta: &Array1<f64>| {
        let (family, _, states) = realized(theta);
        let (log_likelihood, gradient, information) =
            family.evaluate_exact_newton_joint_dense(&states).expect("the fit");
        let loss = family.negative_log_likelihood(&states).expect("the rows");
        vec![
            Array1::from_elem(1, -log_likelihood),
            -gradient,
            entries([information]),
            entries(loss.along_each(&[]).expect("first derivative")),
            entries(loss.along_each(&[&direction]).expect("second derivative")),
        ]
    };
    let along_one = |theta: &Array1<f64>, axis: usize| {
        let (family, geometry, states) = realized(theta);
        let terms = family
            .baseline_theta_psi_terms_dense(&states, &geometry, axis)
            .expect("terms along one coordinate");
        let first = |coefficient: usize| {
            let along = unit(beta.len(), coefficient);
            family
                .baseline_theta_hessian_directional_derivative_dense(
                    &states, &geometry, axis, &along,
                )
                .expect("first derivative")
        };
        let second = family
            .baseline_theta_psihessian_second_directional_axes_dense(
                &states, &geometry, axis, &direction,
            )
            .expect("second derivative");
        vec![
            Array1::from_elem(1, terms.objective_psi),
            terms.score_psi,
            entries([terms.hessian_psi]),
            entries((0..beta.len()).map(first)),
            entries(second),
        ]
    };
    let along_two = |theta: &Array1<f64>, one: usize, other: usize| {
        let (family, geometry, states) = realized(theta);
        let terms = family
            .baseline_theta_psisecond_order_terms_dense(&states, &geometry, one, other)
            .expect("terms along two coordinates");
        let first = family
            .baseline_theta_psisecond_order_hessian_axes_dense(&states, &geometry, one, other)
            .expect("first derivative");
        vec![
            Array1::from_elem(1, terms.objective_psi_psi),
            terms.score_psi_psi,
            entries([terms.hessian_psi_psi]),
            entries(first),
        ]
    };

    let orders = [
        ("value", 1e-6),
        ("score", 1e-6),
        ("information", 1e-6),
        ("first derivative of the information", 1e-6),
        ("second derivative of the information", 1e-6),
    ];
    let theta = chart.initial_theta().clone();
    assert_derivatives(
        &format!("{case}, one coordinate"),
        &orders,
        theta.len(),
        |axis| along_one(&theta, axis),
        |axis, step| held(&moved(&theta, axis, step)),
    );
    for one in 0..theta.len() {
        assert_derivatives(
            &format!("{case}, coordinate {one} and another"),
            &orders[..4],
            theta.len(),
            |other| along_two(&theta, one, other),
            |other, step| along_one(&moved(&theta, other, step), one),
        );
    }
}

#[test]
fn a_fit_has_its_derivatives_along_the_baseline_2714_2677() {
    let weibull = SurvivalBaselineConfig {
        target: SurvivalBaselineTarget::Weibull,
        scale: Some(2.0),
        shape: Some(1.3),
        rate: None,
        makeham: None,
    };
    let gompertz_makeham = SurvivalBaselineConfig {
        target: SurvivalBaselineTarget::GompertzMakeham,
        scale: None,
        shape: Some(0.3),
        rate: Some(0.05),
        makeham: Some(0.02),
    };
    let (whole, split) = (HazardLoading::Full, HazardLoading::LoadedVsUnloaded);
    let beta = four_rows_at(-0.3);
    let family = four_rows(array![1, 0, 1, 1]);
    check_baseline("Weibull", &family, &weibull, whole, &beta);
    let family = LatentSurvivalFamily {
        hazard_loading: split,
        ..four_rows(array![1, 0, LATENT_SURVIVAL_EVENT_INTERVAL, 1])
    };
    check_baseline("Gompertz-Makeham", &family, &gompertz_makeham, split, &beta);
    let family = binary_rows(family, array![1, 0, 1, 0], 0.4);
    let beta = beta.slice(s![..4]).to_owned();
    check_baseline("yes or no", &family, &gompertz_makeham, split, &beta);
}

/// The information on the log spread, from a frailty that hardly matters to one over thousands of
/// units of the log hazard. Where the exit is next to the zero of every even derivative of the
/// kernel it was 8 % off at a log spread of 5 and 10⁵ times too large at 7.5.
#[test]
fn the_information_on_the_spread_is_the_derivative_of_its_score_2566() {
    for (kind, event) in KINDS {
        let family = own_primaries(event);
        for shift in [-4.0, 0.0, 3.0] {
            for step in 0..=22 {
                let log_sigma = -3.0 + 0.5 * f64::from(step);
                let at = |offset: f64| {
                    let (entry, exit, right) = (shift - 1.2, shift - 0.4, shift + 0.5);
                    let point = array![entry, exit, 0.73, right, -0.15, log_sigma + offset];
                    let (_, gradient, information) = family
                        .evaluate_exact_newton_joint_dense(&states_at(&family, &point))
                        .expect("the row");
                    (gradient[5], information[[5, 5]])
                };
                let h = 1e-2;
                let score = |offset: f64| at(offset).0;
                let want = (score(2.0 * h) - score(-2.0 * h) - 8.0 * (score(h) - score(-h)))
                    / (12.0 * h);
                let found = at(0.0).1;
                assert!(
                    (found - want).abs() <= 1e-6 * want.abs(),
                    "{kind}, shift {shift}, log spread {log_sigma}: {found:.9e} for {want:.9e}"
                );
            }
        }
    }
}

/// The value, the score, the information and its first two derivatives along `u` and `v`.
fn through_the_fourth<F: LatentRowFamily>(
    family: &F,
    states: &[ParameterBlockState],
    [u, v]: [&Array1<f64>; 2],
) -> Result<Array1<f64>, String> {
    let (value, gradient, information) = family.evaluate_exact_newton_joint_dense(states)?;
    let loss = family.negative_log_likelihood(states)?;
    let matrices = entries([information, loss.hessian_along(u)?, loss.hessian_along_both(u, v)?]);
    Ok(std::iter::once(value).chain(gradient).chain(matrices).collect())
}

#[test]
fn a_row_far_from_its_mass_has_the_derivatives_of_its_likelihood_932_2565() {
    let beside = own_primaries(1);
    // Beside a hazard without the frailty, one of `e^-15` tells nothing about its spread.
    let alone = LatentSurvivalFamily {
        hazard_loading: HazardLoading::Full,
        unloaded_mass_entry: array![0.0],
        unloaded_mass_exit: array![0.0],
        unloaded_mass_right: array![0.0],
        unloaded_hazard_exit: array![0.0],
        ..beside.clone()
    };
    for (case, learned, point) in [
        ("little mass", &alone, array![-14.0, -10.0, 0.31, 0.0, -5.0, 0.08_f64.ln()]),
        ("much mass", &beside, array![2.0, 6.0, 1.7, 0.0, 3.5, 0.45_f64.ln()]),
        ("a wide frailty", &beside, array![-3.0, 1.5, 0.62, 0.0, -1.8, 4.0_f64.ln()]),
    ] {
        check(&format!("{case}, spread learned"), learned, &point);
        let latent_sd_fixed = Some(point[5].exp());
        let given = LatentSurvivalFamily { latent_sd_fixed, ..learned.clone() };
        check(&format!("{case}, spread given"), &given, &point.slice(s![..5]).to_owned());
    }
}

/// The difference of two survivals that are both nearly one or nearly nothing.
#[test]
fn an_interval_far_from_its_mass_has_finite_derivatives_2565() {
    let family = own_primaries(LATENT_SURVIVAL_EVENT_INTERVAL);
    let interval = |log_mass: f64, location: f64, log_sigma: f64| {
        let point = array![log_mass, log_mass + 0.8, 0.73, log_mass + 1.6, location, log_sigma];
        states_at(&family, &point)
    };
    for (log_mass, location, log_sigma) in
        [(-6.0, 20.0, -1.0), (12.0, 5.0, -1.0), (20.0, 20.0, 0.0), (40.0, -0.15, 0.0)]
    {
        let (value, gradient, information) = family
            .evaluate_exact_newton_joint_dense(&interval(log_mass, location, log_sigma))
            .unwrap_or_else(|error| panic!("log mass {log_mass}, location {location}: {error}"));
        let finite = gradient.iter().chain(&information).all(|entry| entry.is_finite());
        assert!(
            value.is_finite() && finite,
            "log mass {log_mass}, location {location}: {value}, {gradient}"
        );
    }
    let spread = unit(6, 5);
    let found = through_the_fourth(&family, &interval(-6.0, 20.0, -1.0), [&spread, &spread])
        .expect("the first of them has two more derivatives");
    assert!(found.iter().all(|entry| entry.is_finite()), "{found}");
}

/// `row` with the primaries `q` at entry and exit, its rate, `q` at the right end, the location and
/// the spread, which here is no logarithm.
fn row_at(
    quadrature: &QuadratureContext,
    row: LatentSurvivalRow,
    [q_entry, q_exit, qdot_exit, q_right, mu, sigma]: [f64; 6],
) -> LatentRowPoint<'_> {
    LatentRowPoint {
        kernels: RowKernels::once(quadrature),
        row,
        point: LatentSurvivalPrimaryPoint { q_entry, q_exit, qdot_exit, q_right, mu, sigma },
        estimates_sigma: true,
        outcome: LatentOutcome::Survival,
    }
}

#[test]
fn a_row_at_no_finite_point_is_refused_2541() {
    let quadrature = QuadratureContext::new();
    let (infinite, unknown) = (f64::INFINITY, f64::NAN);
    for (kind, event) in KINDS {
        let row = own_primaries(event).build_row_at(0, -1.2, -0.4, 0.73, 0.5).expect("a row");
        let at = |q_exit: f64, mu: f64, sigma: f64| {
            row_at(&quadrature, row, [-1.2, q_exit, 0.73, 0.5, mu, sigma]).along(&[])
        };
        for (q_exit, mu, sigma) in [
            (-0.4, -0.15, unknown),
            (-0.4, -0.15, infinite),
            (-0.4, -0.15, -1.0),
            (-0.4, unknown, 1.35),
            (-0.4, infinite, 1.35),
            (unknown, -0.15, 1.35),
            (infinite, -0.15, 1.35),
            (-infinite, -0.15, 1.35),
        ] {
            assert!(at(q_exit, mu, sigma).is_err(), "{kind}: exit {q_exit}, {mu}, {sigma}");
        }
        assert!(at(-0.4, -0.15, 0.0).is_ok(), "{kind}: without a frailty there is a likelihood");
    }
}

/// The likelihood of a narrow interval is its width times a density (#2277). The row takes the
/// difference of two log survivals, so it loses `ε` over the width and no more.
#[test]
fn a_narrow_interval_follows_the_log_of_its_width_2277() {
    let quadrature = QuadratureContext::new();
    // The width that the row holds: near one, doubles are 2.2e-16 apart.
    let value_and_width = |gap: f64| {
        let right = 1.0 + gap;
        let row = LatentSurvivalRow::interval_censored(0.0, 1.0, right, 0.0, 0.0, 0.0);
        let point = [f64::NEG_INFINITY, 0.0, 1.0, right.ln(), 0.0, 0.6];
        (row_at(&quadrature, row, point).value().expect("a narrow interval"), right - 1.0)
    };
    let (reference, reference_width) = value_and_width(1e-5);
    for gap in [1e-6, 1e-8, 1e-10, 1e-12] {
        let (value, width) = value_and_width(gap);
        let off = value - reference - (width / reference_width).ln();
        assert!(off.abs() <= 32.0 * f64::EPSILON / width + 1e-4, "width {width:e}: off by {off:e}");
    }
}

/// A row that enters at the origin is the one whose entry lies before any mass, whatever the
/// baseline has gathered at the small age that stands for the origin in the time basis.
#[test]
fn a_row_entering_at_the_origin_is_not_truncated() {
    fn compare<F: LatentRowFamily>(origin: &F, truncated: &F, beta: &Array1<f64>) {
        let states = states_at(origin, beta);
        let mut before_any_mass = states.clone();
        let rows = origin.row_weights().len();
        before_any_mass[0].eta.slice_mut(s![..rows]).fill(-700.0);
        let ones = Array1::ones(beta.len());
        let all = [&ones, &ones];
        let found = through_the_fourth(origin, &states, all).expect("from the origin");
        let want = through_the_fourth(truncated, &before_any_mass, all).expect("an early entry");
        for (entry, (found, want)) in found.iter().zip(&want).enumerate() {
            assert!(
                (found - want).abs() <= 1e-13 * want.abs().max(1.0),
                "{}, entry {entry}: {found} for {want}",
                F::LABEL
            );
        }
    }
    let at_origin = Array1::from_elem(3, true);
    let truncated = three_rows();
    let origin =
        LatentSurvivalFamily { entry_at_origin: at_origin.clone(), ..truncated.clone() };
    compare(&origin, &truncated, &three_rows_at());
    let truncated = binary_rows(three_rows(), array![1, 0, 1], 0.35);
    let origin = LatentBinaryFamily { entry_at_origin: at_origin, ..truncated.clone() };
    compare(&origin, &truncated, &array![0.15, 0.25, 0.1, -0.15]);
}

#[test]
fn a_window_from_time_zero_is_the_survival_to_its_end() {
    let quadrature = QuadratureContext::new();
    let (q_exit, mu, sigma) = (0.4_f64, -0.2, 0.7);
    let window = (f64::NEG_INFINITY, q_exit);
    let from_zero = latent_window_log_survival(&quadrature, window, (0.0, 0.3), mu, sigma)
        .expect("a window from time zero");
    let kernel = log_kernel_bundle(&quadrature, q_exit.exp(), mu, sigma, 0).expect("kernel").get(0);
    assert!((from_zero - (kernel - 0.3)).abs() <= 4.0 * f64::EPSILON);
}

/// The value of a row given by its masses is that of its kernels, and its score and information are
/// the derivatives of the value.
#[test]
fn a_row_from_its_masses_has_the_frailty_score_of_its_kernels() {
    let quadrature = QuadratureContext::new();
    let (exit, right, hazard, mu) = (0.8_f64, 1.3, 0.1_f64, -0.2);
    let kernel = |mass: f64, k: usize, sigma: f64| {
        log_kernel_bundle(&quadrature, mass, mu, sigma, k).expect("kernel").get(k)
    };
    let rows = [
        LatentSurvivalRow::right_censored(0.0, exit, 0.0, 0.0),
        LatentSurvivalRow::exact_event(0.0, exit, 0.0, 0.0, hazard, 0.0),
        LatentSurvivalRow::interval_censored(0.0, exit, right, 0.0, 0.0, 0.0),
    ];
    for ((kind, event), row) in KINDS.into_iter().zip(rows) {
        let value = |log_sigma: f64| {
            let sigma = log_sigma.exp();
            match event {
                0 => kernel(exit, 0, sigma),
                1 => hazard.ln() + kernel(exit, 1, sigma),
                _ => (kernel(exit, 0, sigma).exp() - kernel(right, 0, sigma).exp()).ln(),
            }
        };
        let (at, h) = (-0.7_f64, 1e-2);
        let [found, score, information] =
            latent_survival_row_frailty_score(&quadrature, &row, mu, at.exp()).expect("the row");
        let (up, down) = (value(at + h), value(at - h));
        let (up2, down2) = (value(at + 2.0 * h), value(at - 2.0 * h));
        let slope = (8.0 * (up - down) - (up2 - down2)) / (12.0 * h);
        let bend = (16.0 * (up + down) - (up2 + down2) - 30.0 * value(at)) / (12.0 * h * h);
        assert!((found - value(at)).abs() <= 1e-12, "{kind}: value {found}");
        assert!((score - slope).abs() <= 1e-7, "{kind}: score {score} for {slope}");
        assert!((information + bend).abs() <= 1e-7, "{kind}: information {information}, {bend}");
    }
}

/// `log(eᵃ − ½)` at `a = 0` is `−log 2`, with the derivatives 2 and −2.
#[test]
fn the_log_of_a_difference_of_masses_has_its_closed_form_2565() {
    let left = LatentJet([Order2::variable(0.0, 0)]);
    let right = LatentJet::constant(-std::f64::consts::LN_2);
    let LatentJet([found]) =
        latent_log_difference(&left, &right, 2, "difference").expect("a difference of one half");
    assert_eq!(found.value(), -std::f64::consts::LN_2);
    assert_eq!((found.g[0], found.h[0][0]), (2.0, -2.0));
}

/// No mass has no log. Next to that the value and its first derivative are numbers, and the second
/// is beyond the largest.
#[test]
fn a_difference_of_masses_without_a_number_is_refused_2565() {
    for (right, reason) in [
        (Order2::constant(0.0), "positive survival-mass difference"),
        (Order2::variable(-f64::MIN_POSITIVE, 0), "derivative order 2"),
    ] {
        let left = LatentJet([Order2::constant(0.0)]);
        let error = latent_log_difference(&left, &LatentJet([right]), 2, "difference")
            .err()
            .expect("the difference is refused");
        assert!(matches!(error, LatentSurvivalError::NumericalFailure { .. }), "{error}");
        assert!(error.to_string().contains(reason), "{error}");
    }
}

/// An event of a yes-or-no fit that hardly could have happened keeps the digits of its log
/// probability, and is refused only where a derivative that is read is beyond the largest number.
#[test]
fn an_event_of_little_probability_keeps_its_digits() {
    let event = |log_survival: f64, order: usize| {
        latent_unary_derivatives_log1mexp_negative(log_survival, order, "binary event")
    };
    let log_survival = -1.0e-16_f64;
    let found = event(log_survival, 0).expect("a probability of 1e-16")[0];
    assert_eq!(found.to_bits(), (-log_survival.exp_m1()).ln().to_bits());

    let through_the_third = event(-1.0e-100, 3).expect("three derivatives are numbers");
    assert!(through_the_third.iter().all(|value| value.is_finite()));
    let error = event(-1.0e-100, 4).expect_err("the fourth is none");
    assert!(error.to_string().contains("derivative order 4"), "{error}");
}

/// The derivatives of the loss of a row without frailty are those of its closed form, `loss` of the
/// primaries.
fn check_leverage_row<const K: usize>(
    row: &AloRowGeometry,
    loss: impl Fn([Order2<K>; K]) -> Order2<K>,
    [score_bar, curvature_bar]: [f64; 2],
) {
    assert_eq!(row.coordinate_values.len(), K);
    let primary = |axis: usize| Order2::variable(row.coordinate_values[axis], axis);
    let want = loss(std::array::from_fn(primary));
    for a in 0..K {
        assert!((row.nll_score[a] - want.g[a]).abs() <= score_bar, "score {a}");
        for b in 0..K {
            let found = row.observed_hessian[[a, b]];
            assert!((found - want.h[a][b]).abs() <= curvature_bar, "curvature {a}, {b}");
        }
    }
}

#[test]
fn a_saved_row_without_frailty_has_the_leverage_of_its_closed_form() {
    let quadrature = QuadratureContext::new();
    let survival = latent_survival_alo_row_geometry(LatentSurvivalAloRowInput {
        quadrature: &quadrature,
        hazard_loading: HazardLoading::Full,
        event_code: 0,
        prior_weight: 1.7,
        entry_at_origin: false,
        q_entry: -0.4,
        q_exit: 0.2,
        qdot_exit: 1.1,
        q_right: 0.2,
        mu: -0.1,
        sigma: LatentSurvivalAloSigma::Fixed(0.0),
        unloaded_mass_entry: 0.0,
        unloaded_mass_exit: 0.0,
        unloaded_mass_right: 0.0,
        unloaded_hazard_exit: 0.0,
    })
    .expect("a censored row");
    // The loss of a censored row is its weight times the mass between entry and exit.
    let loss = |[q_entry, q_exit, _, _, mu]: [Order2<5>; 5]| {
        q_exit.add(&mu).exp().sub(&q_entry.add(&mu).exp()).scale(1.7)
    };
    check_leverage_row(&survival, loss, [3e-12, 4e-12]);

    let binary = latent_binary_alo_row_geometry(LatentBinaryAloRowInput {
        quadrature: &quadrature,
        hazard_loading: HazardLoading::Full,
        event: 1,
        prior_weight: 0.8,
        entry_at_origin: false,
        q_entry: -0.6,
        q_exit: 0.3,
        mu: -0.2,
        sigma: 0.0,
        unloaded_mass_entry: 0.0,
        unloaded_mass_exit: 0.0,
    })
    .expect("a row with an event");
    let loss = |[q_entry, q_exit, mu]: [Order2<3>; 3]| {
        let survival = q_entry.add(&mu).exp().sub(&q_exit.add(&mu).exp()).exp();
        Order2::constant(1.0).sub(&survival).ln().scale(-0.8)
    };
    check_leverage_row(&binary, loss, [4e-12, 6e-12]);
}

#[test]
fn a_row_without_weight_is_never_read() {
    fn unread(states: &mut [ParameterBlockState], rows: usize) {
        for (part, value) in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY].into_iter().enumerate() {
            states[0].eta[part * rows + 1] = value;
        }
        states[1].eta[1] = f64::NAN;
    }
    let mut survival =
        LatentSurvivalFamily { weights: array![1.0, 0.0, 0.9], ..three_rows() };
    let mut states = states_at(&survival, &three_rows_at());
    let want = survival.evaluate_exact_newton_joint_dense(&states).expect("sound rows");
    survival.event_target[1] = 17;
    survival.unloaded_mass_entry[1] = f64::NAN;
    survival.unloaded_mass_exit[1] = f64::NEG_INFINITY;
    survival.unloaded_mass_right[1] = -1.0;
    survival.unloaded_hazard_exit[1] = f64::NAN;
    survival.time_offset_right[1] = f64::NAN;
    unread(&mut states, 3);
    let found = survival.evaluate_exact_newton_joint_dense(&states).expect("the row has no weight");
    assert_eq!(found, want);

    let mut binary = binary_rows(three_rows(), array![1, 0, 1], 0.35);
    binary.weights[1] = 0.0;
    let mut states = states_at(&binary, &array![0.15, 0.25, 0.1, -0.15]);
    let want = binary.evaluate_exact_newton_joint_dense(&states).expect("sound rows");
    binary.event_target[1] = 17;
    binary.unloaded_mass_entry[1] = f64::NAN;
    binary.unloaded_mass_exit[1] = f64::NEG_INFINITY;
    unread(&mut states, 3);
    let found = binary.evaluate_exact_newton_joint_dense(&states).expect("the row has no weight");
    assert_eq!(found, want);
}

fn time_block(design: Array2<f64>) -> TimeBlockInput {
    let none = Array1::<f64>::zeros(design.nrows());
    TimeBlockInput {
        design_entry: dense(design.clone()),
        design_exit: dense(design.clone()),
        design_derivative_exit: dense(design),
        offset_entry: none.clone(),
        offset_exit: none.clone(),
        derivative_offset_exit: none,
        penalties: Vec::new(),
        nullspace_dims: Vec::new(),
        initial_log_lambdas: None,
        initial_beta: None,
    }
}

/// A fit reads no answer of a row without weight, and a weight that is no number is refused before
/// any answer is read.
#[test]
fn the_answers_of_a_row_without_weight_are_not_validated() {
    let data = Array2::<f64>::zeros((2, 1));
    let frailty = FrailtySpec::HazardMultiplier {
        scale: FrailtyScale::Fixed { sigma: 0.3 },
        loading: HazardLoading::LoadedVsUnloaded,
    };
    let baseline_config = SurvivalBaselineConfig {
        target: SurvivalBaselineTarget::Weibull,
        scale: Some(1.0),
        shape: Some(1.0),
        rate: None,
        makeham: None,
    };
    let meanspec = TermCollectionSpec {
        linear_terms: Vec::new(),
        random_effect_terms: Vec::new(),
        smooth_terms: Vec::new(),
        level: Default::default(),
    };
    // The first row has no weight and no sound answer.
    let binary = LatentBinaryTermSpec {
        age_entry: array![f64::NAN, 0.0],
        age_exit: array![f64::NEG_INFINITY, 1.0],
        event_target: array![19, 1],
        weights: array![0.0, 1.0],
        derivative_guard: 0.0,
        time_block: time_block(array![[0.1], [0.1]]),
        unloaded_mass_entry: array![f64::NAN, 0.01],
        unloaded_mass_exit: array![-1.0, 0.05],
        meanspec: meanspec.clone(),
        mean_offset: Array1::zeros(2),
        baseline_config: baseline_config.clone(),
    };
    validate_latent_binary_inputs(data.view(), &binary, &frailty).expect("a yes-or-no fit");
    let mut survival = LatentSurvivalTermSpec {
        age_entry: binary.age_entry.clone(),
        age_exit: binary.age_exit.clone(),
        event_target: binary.event_target.clone(),
        weights: binary.weights.clone(),
        derivative_guard: 0.0,
        time_block: time_block(array![[0.1], [0.1]]),
        time_design_right: None,
        time_offset_right: None,
        age_right: None,
        unloaded_mass_entry: binary.unloaded_mass_entry.clone(),
        unloaded_mass_exit: binary.unloaded_mass_exit.clone(),
        unloaded_mass_right: Array1::zeros(0),
        unloaded_hazard_exit: array![f64::INFINITY, 0.02],
        meanspec,
        mean_offset: Array1::zeros(2),
        baseline_config,
    };
    validate_latent_survival_inputs(data.view(), &survival, &frailty).expect("a survival fit");

    survival.weights = array![1.0, f64::NAN];
    let error = validate_latent_survival_inputs(data.view(), &survival, &frailty)
        .expect_err("a weight that is no number");
    assert!(error.to_string().contains("latent-survival row 2 has invalid weight"), "{error}");
}

/// The penalty on the bends of the baseline leaves its level free, and with intervals only the data
/// may not hold it. The fit adds a penalty on what the first one leaves free, as large as the mean
/// square of the functions there.
#[test]
fn the_free_direction_of_a_latent_baseline_is_penalized() {
    let powers = |shift: f64| {
        Array2::from_shape_fn((12, 4), |(row, power)| {
            (shift + row as f64 / 11.0).powi(power as i32)
        })
    };
    let (entry, exit) = (powers(0.0), powers(0.3));
    let differences = Array2::from_shape_fn((3, 4), |(row, column)| {
        if column == row + 1 { 1.0 } else if column == row { -1.0 } else { 0.0 }
    });
    let penalty = differences.t().dot(&differences);
    let mut block = TimeBlockInput {
        design_entry: dense(entry.clone()),
        penalties: vec![penalty.clone()],
        nullspace_dims: vec![1],
        initial_log_lambdas: Some(array![0.5]),
        ..time_block(exit.clone())
    };
    assert!(install_latent_time_nullspace_shrinkage_penalty(&mut block).expect("a second penalty"));
    assert_eq!(block.penalties.len(), 2);
    assert_eq!(block.nullspace_dims, [1, 0]);
    assert_eq!(block.initial_log_lambdas.expect("starts").len(), 2);

    let free = Array1::from_elem(4, 0.5);
    assert!(free.dot(&penalty.dot(&free)) < 1e-9, "the first penalty leaves the level free");
    let square = |design: &Array2<f64>| design.dot(&free).mapv(|value| value * value).sum();
    let mean_square = (square(&entry) + square(&exit)) / 24.0;
    let found = free.dot(&block.penalties[1].dot(&free));
    assert!(
        (found - mean_square).abs() < 1e-6 * mean_square.max(1.0),
        "{found} for a mean square of {mean_square}"
    );
}

/// The moments of a row with a large mass, whose cumulant is a small rest of large terms. In exact
/// arithmetic over these doubles it rounds to the value below. Sums in doubles were off in the
/// ninth digit.
#[test]
fn a_cumulant_that_cancels_is_rounded_once_2597() {
    let log_abs = [
        0.0,
        3.401906354177129,
        5.202067255568281,
        8.594448894699298,
        2.6768393081078585,
        6.071040407753003,
        7.870357096670745,
        11.25488513810204,
        3.185899672908363,
        6.579844920691869,
        8.379473650793713,
        11.763744180619511,
        5.854469159372471,
        9.24057751754387,
        11.039349558929501,
        14.415629263653415,
    ];
    let negative = [1, 3, 5, 7, 8, 10, 12, 14];
    let moments: [LatentSignedLog; 16] = std::array::from_fn(|index| LatentSignedLog {
        log_abs: log_abs[index],
        sign: if negative.contains(&index) { -1.0 } else { 1.0 },
    });
    let cumulants = latent_certified_cumulants(moments, 0b1111, "a cumulant that cancels")
        .expect("one double is nearest");
    assert_eq!(cumulants[0b1111].value, -1.118477179328992);
}

/// The cumulant `m₁₂ − m₁m₂` from the logs of the moments.
fn second_cumulant(joint: f64, single: f64) -> Result<f64, LatentSurvivalError> {
    let moment = |log_abs: f64| LatentSignedLog { log_abs, sign: 1.0 };
    let mut moments = [LatentSignedLog::ZERO; 16];
    moments[0] = LatentSignedLog::ONE;
    moments[0b01] = moment(single);
    moments[0b10] = moment(single);
    moments[0b11] = moment(joint);
    latent_certified_cumulants(moments, 0b11, "a second cumulant").map(|found| found[0b11].value)
}

/// A product below `2⁻⁹⁷⁰` has a rounding error that no double holds. Beside a term of one it
/// cannot change the rounded sum, and five of the seven starts of one fit were refused for it.
/// Beside a term whose own half unit is as small as that error it can, and the sum stays refused.
#[test]
fn a_product_too_small_for_doubles_is_refused_only_where_it_counts_2714() {
    let single: f64 = -350.0;
    assert!(single.exp().is_normal() && single.exp().powi(2) < 2.0_f64.powi(-970));
    assert_eq!(second_cumulant(0.0, single).expect("one, and nothing beside it"), 1.0);

    let joint: f64 = -707.4;
    let half_unit = 0.5 * (joint.exp().next_up() - joint.exp());
    assert!(joint.exp().is_normal() && half_unit == 2.0_f64.powi(-1074));
    let error = second_cumulant(joint, -370.0).expect_err("either neighbour could be nearest");
    assert!(matches!(error, LatentSurvivalError::DerivativeAccuracyUnresolved { .. }), "{error}");
}
