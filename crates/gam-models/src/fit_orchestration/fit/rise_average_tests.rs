//! The average over the total rise against the integral it stands for (#4593).

use super::*;
use crate::survival::{
    PenaltyBlocks, SurvivalEngineInputs, SurvivalMonotonicityPenalty, SurvivalSpec,
};
use ndarray::array;

/// Entry, exit and event of the six rows of #4593, in tens.
const ROWS: [(f64, f64, u8); 6] = [
    (1.0, 1.5, 1),
    (2.0, 3.5, 0),
    (4.0, 6.0, 1),
    (8.0, 10.0, 0),
    (12.0, 15.0, 1),
    (16.0, 22.0, 1),
];

/// Two rising curves whose sum is `ln t`.
fn curves(t: f64) -> [f64; 2] {
    [(t / (1.0 + t)).ln(), t.ln_1p()]
}

fn slopes(t: f64) -> [f64; 2] {
    [1.0 / (t * (1.0 + t)), 1.0 / (1.0 + t)]
}

/// The penalty on the difference of the two time coefficients. It leaves their sum free.
fn difference() -> PenaltyBlock {
    PenaltyBlock {
        matrix: array![[1.0, -1.0], [-1.0, 1.0]],
        lambda: 1.0,
        range: 0..2,
        nullspace_dim: 1,
    }
}

/// Every row counts as `copies` rows.
fn six_rows(copies: u32) -> WorkingModelSurvival {
    let entry = Array1::from_iter(ROWS.iter().map(|row| row.0));
    let exit = Array1::from_iter(ROWS.iter().map(|row| row.1));
    let event = Array1::from_iter(ROWS.iter().map(|row| row.2));
    let design = |times: &Array1<f64>| {
        Array2::from_shape_fn((ROWS.len(), 3), |(i, j)| if j < 2 { curves(times[i])[j] } else { 1.0 })
    };
    let derivative = Array2::from_shape_fn((ROWS.len(), 3), |(i, j)| if j < 2 { slopes(exit[i])[j] } else { 0.0 });
    let mut model = WorkingModelSurvival::from_engine_inputswith_offsets(
        SurvivalEngineInputs {
            age_entry: entry.view(),
            age_exit: exit.view(),
            event_target: event.view(),
            event_competing: Array1::<u8>::zeros(ROWS.len()).view(),
            sampleweight: Array1::from_elem(ROWS.len(), f64::from(copies)).view(),
            x_entry: design(&entry).view(),
            x_exit: design(&exit).view(),
            x_derivative: derivative.view(),
        },
        None,
        PenaltyBlocks::new(vec![difference()]),
        SurvivalMonotonicityPenalty { tolerance: 0.0 },
        SurvivalSpec::Net,
    )
    .expect("the six rows are a valid model");
    model.set_structural_monotonicity(2).expect("both curves rise");
    model
}

fn average(copies: u32) -> RiseAverage {
    RiseAverage::of(&six_rows(copies), &[difference()], Some(2))
        .expect("the penalty has a rank")
        .expect("every row enters late")
}

/// The criterion, the means and the standard deviations of the three coefficients.
type Law = (f64, [f64; 3], [f64; 3]);

/// The law by summing the posterior on a grid. The
/// level is integrated in closed form: given the time coefficients, `e^b` has a gamma law with the
/// number of events as its shape and the exposure as its rate.
fn by_grid(strength: f64, copies: u32) -> Law {
    let events = copies * ROWS.iter().map(|row| u32::from(row.2)).sum::<u32>();
    let below = || (1..events).map(f64::from);
    let log_gamma: f64 = below().map(f64::ln).sum();
    let digamma = below().map(f64::recip).sum::<f64>() - 0.577_215_664_901_532_9;
    let trigamma = std::f64::consts::PI.powi(2) / 6.0 - below().map(|k| (k * k).recip()).sum::<f64>();
    let (events, copies) = (f64::from(events), f64::from(copies));
    // The share is the squared sine of an even angle, so a law on a bound is resolved too.
    let (across, along) = (400, 0.02);
    let turn = std::f64::consts::FRAC_PI_2 / f64::from(across);
    let mut points = Vec::new();
    for step in 0..1100 {
        let place = -16.0 + along * f64::from(step);
        for angle in 0..across {
            let angle = turn * (f64::from(angle) + 0.5);
            let share = angle.sin().powi(2);
            let time = [place.exp() * share, place.exp() * (1.0 - share)];
            let mut exposure = 0.0;
            let mut log_density = -0.5 * strength * (time[0] - time[1]).powi(2) + 2.0 * place + (2.0 * angle).sin().ln();
            for (from, to, event) in ROWS {
                let at = |t: f64| curves(t)[0] * time[0] + curves(t)[1] * time[1];
                exposure += copies * at(from).exp() * (at(to) - at(from)).exp_m1();
                if event == 1 {
                    log_density +=
                        copies * (at(to) + (slopes(to)[0] * time[0] + slopes(to)[1] * time[1]).ln());
                }
            }
            log_density += log_gamma - events * exposure.ln();
            points.push((log_density, [time[0], time[1], digamma - exposure.ln()]));
        }
    }
    let top = points.iter().fold(f64::NEG_INFINITY, |most, point| most.max(point.0));
    let total: f64 = points.iter().map(|point| (point.0 - top).exp()).sum();
    let mean = |j: usize| points.iter().map(|point| (point.0 - top).exp() * point.1[j]).sum::<f64>() / total;
    let means = [mean(0), mean(1), mean(2)];
    let deviation = |j: usize| {
        let spread = points.iter().map(|point| (point.0 - top).exp() * (point.1[j] - means[j]).powi(2)).sum::<f64>();
        (spread / total + if j == 2 { trigamma } else { 0.0 }).sqrt()
    };
    let integral = top + (total * along * turn).ln();
    let cost = -integral + 1.5 * std::f64::consts::TAU.ln() - 0.5 * (2.0 * strength).ln();
    (cost, means, [deviation(0), deviation(1), deviation(2)])
}

/// The law by the average, with the line summed to `resolution` or, without one, as a fit sums it.
fn by_average(rho: f64, copies: u32, resolution: Option<f64>) -> Law {
    let mut averaged = average(copies);
    averaged.resolution = resolution.unwrap_or(averaged.resolution);
    let fit = averaged.fit(&array![rho]).expect("the average exists");
    let covariance = survival_conditional_covariance_from_penalized_hessian(&fit.state.hessian.to_dense())
        .expect("the law has a covariance");
    (fit.reml_score, [0, 1, 2].map(|j| fit.beta[j]), [0, 1, 2].map(|j| covariance[[j, j]].sqrt()))
}

/// How far `law` is from `truth`: the criterion's error, the largest error of a mean in standard
/// deviations, and the largest relative error of a standard deviation.
fn errors(law: &Law, truth: &Law) -> [f64; 3] {
    let mut worst = [(law.0 - truth.0).abs(), 0.0, 0.0];
    for j in 0..3 {
        worst[1] = f64::max(worst[1], (law.1[j] - truth.1[j]).abs() / truth.2[j]);
        worst[2] = f64::max(worst[2], (law.2[j] / truth.2[j] - 1.0).abs());
    }
    worst
}

/// The six rows have no best fit: their likelihood grows as the baseline stops rising. The average
/// has the integral, the means and the spreads of the posterior, but for the error of the normal
/// law at each place. With `n` times the rows and `n` times the penalty the posterior is the `n`-th
/// power of one law, and that error is of order `1/n` in the criterion and in the deviations and
/// `1/√n` in the means, counted in deviations. An error of any other origin stays or falls at
/// another rate. (Under a fixed strong penalty the first copies would raise the error, because the
/// penalty alone is a normal law.)
#[test]
fn average_over_the_total_rise_is_the_posterior_4593() {
    const FINE: f64 = 1e-3;
    for rho in [-2.0_f64, 0.0, 3.0] {
        let found = [1, 10, 100, 1000].map(|copies| {
            let strength = rho.exp() * f64::from(copies);
            let truth = by_grid(strength, copies);
            let fine = by_average(strength.ln(), copies, Some(FINE));
            let error = errors(&fine, &truth);
            println!("rho {rho}, {copies} copies: {error:.5?}\n  average {fine:.4?}\n  grid    {truth:.4?}");
            error
        });
        assert!(found[0][0] < 0.1 && found[0][1] < 0.3 && found[0][2] < 0.2, "rho {rho}, the rows once: {found:?}");
        for pair in found[1..].windows(2) {
            for (kind, rate) in [0.1, 0.1_f64.sqrt(), 0.1].into_iter().enumerate() {
                assert!(pair[1][kind] < 1.5 * rate * pair[0][kind] + 2.0 * FINE, "rho {rho}, error {kind}: {found:?}");
            }
        }
    }
}

/// Six rows resolve the criterion to a twelfth. A fit sums its line no finer, and is off by no more.
#[test]
fn average_over_the_total_rise_is_as_exact_as_its_rows_4593() {
    for rho in [-2.0_f64, 0.0, 3.0] {
        let (fit, fine) = (by_average(rho, 1, None), by_average(rho, 1, Some(1e-3)));
        let error = errors(&fit, &fine);
        println!("rho {rho}: {error:.5?}\n  fit  {fit:.4?}\n  fine {fine:.4?}");
        assert!(error.iter().all(|error| *error < 1.0 / 12.0), "rho {rho}: {error:?}");
    }
}

/// The start does not decide what the average is.
#[test]
fn average_over_the_total_rise_does_not_depend_on_its_start_4593() {
    let at = Array1::from_elem(1, 0.0);
    let equal = average(1).fit(&at).expect("the average exists");
    let mut averaged = average(1);
    averaged.start = array![0.95, 0.05, 0.0];
    let lopsided = averaged.fit(&at).expect("the average exists");
    println!("beta {:.8?} and {:.8?}", equal.beta, lopsided.beta);
    assert!((equal.reml_score - lopsided.reml_score).abs() < 1e-6);
    let apart = &equal.beta - &lopsided.beta;
    assert!(apart.iter().all(|part| part.abs() < 1e-5), "{apart:?}");
}

/// The gradient and the Hessian of the averaged criterion are those of its value.
#[test]
fn average_over_the_total_rise_has_its_own_derivatives_4593() {
    let averaged = average(1);
    let at = |rho: f64| {
        let (cost, gradient, hessian) = averaged
            .evaluate(&array![rho], OuterEvalOrder::ValueGradientHessian)
            .expect("the average exists");
        let HessianValue::Dense(hessian) = hessian else {
            panic!("the Hessian was asked for");
        };
        (cost, gradient.expect("the gradient was asked for")[0], hessian[[0, 0]])
    };
    let step = 1e-3;
    for rho in [-2.0_f64, 0.0, 3.0] {
        let (cost, gradient, hessian) = at(rho);
        let (above, below) = (at(rho + step), at(rho - step));
        let slope = (above.0 - below.0) / (2.0 * step);
        let curvature = (above.1 - below.1) / (2.0 * step);
        println!("rho {rho}: cost {cost:.6} gradient {gradient:.6e} {slope:.6e} Hessian {hessian:.6e} {curvature:.6e}");
        assert!((gradient - slope).abs() < 1e-5, "rho {rho}: gradient {gradient}, differences {slope}");
        assert!((hessian - curvature).abs() < 1e-3, "rho {rho}: Hessian {hessian}, differences {curvature}");
    }
}

/// A row that enters at the origin fixes the level, and the total rise cannot run away.
#[test]
fn no_average_with_a_row_from_the_origin_4593() {
    let design = array![[0.0, 0.0, 1.0], [0.5, 0.5, 1.0]];
    let mut model = WorkingModelSurvival::from_engine_inputswith_offsets(
        SurvivalEngineInputs {
            age_entry: array![0.0, 1.0].view(),
            age_exit: array![1.0, 2.0].view(),
            event_target: array![1_u8, 1].view(),
            event_competing: array![0_u8, 0].view(),
            sampleweight: array![1.0, 1.0].view(),
            x_entry: design.view(),
            x_exit: array![[0.5, 0.5, 1.0], [1.0, 1.0, 1.0]].view(),
            x_derivative: array![[0.5, 0.5, 0.0], [0.5, 0.5, 0.0]].view(),
        },
        None,
        PenaltyBlocks::new(vec![difference()]),
        SurvivalMonotonicityPenalty { tolerance: 0.0 },
        SurvivalSpec::Net,
    )
    .expect("two rows are a valid model");
    model.set_structural_monotonicity(2).expect("both curves rise");
    assert!(RiseAverage::of(&model, &[difference()], Some(2)).expect("no failure").is_none());
}
