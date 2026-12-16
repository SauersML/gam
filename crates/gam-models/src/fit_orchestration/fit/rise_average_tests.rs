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

fn six_rows() -> WorkingModelSurvival {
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
            sampleweight: Array1::<f64>::ones(ROWS.len()).view(),
            x_entry: design(&entry).view(),
            x_exit: design(&exit).view(),
            x_derivative: derivative.view(),
            monotonicity_constraint_rows: None,
            monotonicity_constraint_offsets: None,
        },
        None,
        PenaltyBlocks::new(vec![difference()]),
        SurvivalMonotonicityPenalty { tolerance: 0.0 },
        SurvivalSpec::Net,
    )
    .expect("the six rows are a valid model");
    model.set_structural_monotonicity(true, 2).expect("both curves rise");
    model
}

fn average() -> RiseAverage {
    RiseAverage::of(&six_rows(), &[difference()], Some(2))
        .expect("the penalty has a rank")
        .expect("every row enters late")
}

/// The criterion, the means and the standard deviations by summing the posterior on a grid. The
/// level is integrated in closed form: given the time coefficients, `e^b` has a gamma law with the
/// number of events as its shape and the exposure as its rate.
fn by_grid(strength: f64) -> (f64, [f64; 3], [f64; 3]) {
    let events: f64 = ROWS.iter().map(|row| f64::from(row.2)).sum();
    assert_eq!(events, 4.0);
    let digamma = 1.0 + 0.5 + 1.0 / 3.0 - 0.577_215_664_901_532_9;
    let trigamma = std::f64::consts::PI.powi(2) / 6.0 - 1.0 - 0.25 - 1.0 / 9.0;
    let (across, along) = (400, 0.02);
    let mut points = Vec::new();
    for step in 0..1100 {
        let place = -16.0 + along * f64::from(step);
        for share in 0..across {
            let share = (f64::from(share) + 0.5) / f64::from(across);
            let time = [place.exp() * share, place.exp() * (1.0 - share)];
            let mut exposure = 0.0;
            let mut log_density = -0.5 * strength * (time[0] - time[1]).powi(2) + 2.0 * place;
            for (from, to, event) in ROWS {
                let at = |t: f64| curves(t)[0] * time[0] + curves(t)[1] * time[1];
                exposure += at(from).exp() * (at(to) - at(from)).exp_m1();
                if event == 1 {
                    log_density += at(to) + (slopes(to)[0] * time[0] + slopes(to)[1] * time[1]).ln();
                }
            }
            // `ln Γ(4)`.
            log_density += 6.0_f64.ln() - events * exposure.ln();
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
    let integral = top + (total * along / f64::from(across)).ln();
    let cost = -integral + 1.5 * std::f64::consts::TAU.ln() - 0.5 * (2.0 * strength).ln();
    (cost, means, [deviation(0), deviation(1), deviation(2)])
}

/// The six rows have no best fit: their likelihood grows as the baseline stops rising. The average
/// has the integral, the means and the spreads of the posterior.
#[test]
fn average_over_the_total_rise_is_the_posterior_4593() {
    for rho in [-2.0_f64, 0.0, 3.0] {
        let averaged = average();
        let fit = averaged.fit(&array![rho]).expect("the average exists");
        let (cost, means, deviations) = by_grid(rho.exp());
        let covariance = survival_conditional_covariance_from_penalized_hessian(&fit.state.hessian.to_dense())
            .expect("the law has a covariance");
        println!("rho {rho}: cost {:.4} by grid {cost:.4}", fit.reml_score);
        assert!((fit.reml_score - cost).abs() < 0.1, "rho {rho}: cost {} by grid {cost}", fit.reml_score);
        for j in 0..3 {
            let deviation = covariance[[j, j]].sqrt();
            println!(
                "  {j}: mean {:.4} by grid {:.4}, deviation {deviation:.4} by grid {:.4}",
                fit.beta[j], means[j], deviations[j]
            );
            assert!(
                (fit.beta[j] - means[j]).abs() < 0.1 * deviations[j],
                "rho {rho}, coefficient {j}: mean {} by grid {}",
                fit.beta[j],
                means[j]
            );
            assert!(
                (deviation / deviations[j] - 1.0).abs() < 0.1,
                "rho {rho}, coefficient {j}: deviation {deviation} by grid {}",
                deviations[j]
            );
        }
    }
}

/// The gradient and the Hessian of the averaged criterion are those of its value.
#[test]
fn average_over_the_total_rise_has_its_own_derivatives_4593() {
    let averaged = average();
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
            monotonicity_constraint_rows: None,
            monotonicity_constraint_offsets: None,
        },
        None,
        PenaltyBlocks::new(vec![difference()]),
        SurvivalMonotonicityPenalty { tolerance: 0.0 },
        SurvivalSpec::Net,
    )
    .expect("two rows are a valid model");
    model.set_structural_monotonicity(true, 2).expect("both curves rise");
    assert!(RiseAverage::of(&model, &[difference()], Some(2)).expect("no failure").is_none());
}
