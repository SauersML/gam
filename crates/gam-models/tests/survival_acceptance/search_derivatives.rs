//! What a search reads at a point: its gradient is the derivative of the criterion, and its Hessian
//! that of the gradient.

use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_models::fit_orchestration::{FitConfig, FitResult, fit_from_formula};
use gam_models::survival::marginal_slope::SurvivalMarginalSlopeFitResult;
use gam_solve::estimate::EstimationError;
use gam_solve::estimate::outer_eval_capture::{
    OuterSeedLayout, OuterSeedProbe, observe_next_outer_seed,
};
use gam_solve::rho_optimizer::OuterEvalOrder;
use gam_test_support::numeric_derivative::{
    FdVerdict, RiddersConfig, StencilErrorPowers, ridders_from_stencil,
};
use gam_test_support::rng::TestRng;
use ndarray::Array1;
use std::sync::mpsc::channel;

/// Relative to a derivative above one, absolute below.
const BAR: f64 = 1e-5;

/// The derivatives at one point against differences of what is one order lower.
struct Judged {
    place: &'static str,
    entries: usize,
    /// How many a difference can't measure to the bar, as where its points lie on two faces.
    unresolved: usize,
    largest: f64,
    wrong: Vec<String>,
}

fn judge(
    probe: &mut dyn OuterSeedProbe,
    place: &'static str,
    theta: &Array1<f64>,
) -> Result<Judged, EstimationError> {
    let layout = probe.layout().clone();
    let alone = probe.evaluate(theta, OuterEvalOrder::Value)?.cost;
    let at = probe.evaluate(theta, OuterEvalOrder::ValueGradientHessian)?;
    let (gradient, hessian) = (at.gradient.expect("a gradient"), at.hessian.expect("a Hessian"));
    let mut judged = Judged { place, entries: 0, unresolved: 0, largest: 0.0, wrong: Vec::new() };
    if (alone - at.cost).abs() > 1e-9 * alone.abs().max(1.0) {
        judged.wrong.push(format!("{alone} alone, {} with its derivatives", at.cost));
    }
    let middle: Array1<f64> = std::iter::once(&at.cost).chain(&gradient).copied().collect();
    for axis in 0..theta.len() {
        let below = theta[axis] - layout.lower[axis];
        let above = layout.upper[axis] - theta[axis];
        let scale = 1.0 + theta[axis].abs();
        // On a wall of the box there is one side to go to.
        let (side, room) = if below.min(above) > 1e-4 * scale {
            (0.0, below.min(above))
        } else if above > below {
            (1.0, 0.5 * above)
        } else {
            (-1.0, 0.5 * below)
        };
        let powers =
            if side == 0.0 { StencilErrorPowers::Even } else { StencilErrorPowers::Consecutive };
        let initial_step = (1e-2 * scale).min(0.5 * room);
        let ladder = RiddersConfig { initial_step, shrink: 2.0, rungs: 6 };
        let mut moved = |by: f64| -> Result<Array1<f64>, EstimationError> {
            let mut there = theta.clone();
            there[axis] += by;
            let there = probe.evaluate(&there, OuterEvalOrder::ValueAndGradient)?;
            let gradient = there.gradient.expect("a gradient");
            Ok(std::iter::once(&there.cost).chain(&gradient).copied().collect())
        };
        let mut quotients = Vec::new();
        for rung in 0..6 {
            let step = initial_step / 2.0_f64.powi(rung);
            quotients.push(if side == 0.0 {
                (moved(step)? - moved(-step)?) / (2.0 * step)
            } else {
                let far = moved(2.0 * side * step)? + &middle * 3.0;
                (moved(side * step)? * 4.0 - far) * side / (2.0 * step)
            });
        }
        let column = hessian.column(axis);
        for (order, &found) in std::iter::once(&gradient[axis]).chain(&column).enumerate() {
            let mut rungs = quotients.iter().map(|quotient: &Array1<f64>| quotient[order]);
            let measured =
                ridders_from_stencil(|_| rungs.next().expect("a rung"), ladder, powers);
            judged.entries += 1;
            judged.largest = judged.largest.max(found.abs());
            match measured.judge(found, BAR, 1.0) {
                FdVerdict::Agree => {}
                FdVerdict::Unresolved => judged.unresolved += 1,
                // Order 0 is the gradient, and the others are a column of the Hessian.
                FdVerdict::Disagree => judged.wrong.push(format!(
                    "axis {axis}, order {order}: {found:e} is {:e} ± {:.1e}",
                    measured.value, measured.uncertainty,
                )),
            }
        }
    }
    Ok(judged)
}

/// The fit of `formula`, whose criterion has its derivatives at each of `points`. These are given
/// where the search starts and the box it stays in, and are moved into that box. `baseline` is the
/// least number of baseline parameters that the search has to have.
pub(super) fn fit_with_derivatives(
    formula: &str,
    data: &EncodedDataset,
    config: &FitConfig,
    baseline: usize,
    points: impl FnOnce(&OuterSeedLayout) -> Vec<(&'static str, Array1<f64>)> + Send + 'static,
) -> SurvivalMarginalSlopeFitResult {
    let (send, receive) = channel();
    let observer = move |probe: &mut dyn OuterSeedProbe| -> Result<(), EstimationError> {
        let layout = probe.layout().clone();
        let judged: Result<Vec<Judged>, EstimationError> = points(&layout)
            .into_iter()
            .map(|(place, point)| {
                let theta = Array1::from_shape_fn(point.len(), |axis| {
                    point[axis].clamp(layout.lower[axis], layout.upper[axis])
                });
                judge(probe, place, &theta)
            })
            .collect();
        send.send(judged).expect("a test that waits");
        Ok(())
    };
    observe_next_outer_seed(baseline, Box::new(observer));
    let fit = fit_from_formula(formula, data, config);
    let Ok(judged) = receive.try_recv() else {
        panic!("no search was seen: {:?}", fit.err());
    };
    for Judged { place, entries, unresolved, largest, wrong } in judged.expect("the evaluations") {
        eprintln!("{place}: {unresolved} of {entries} not resolved, the largest is {largest:.3e}");
        assert!(wrong.is_empty(), "{place}: {}", wrong.join("\n"));
        assert!(2 * unresolved <= entries, "{place}: {unresolved} of {entries} are not resolved");
        assert!(largest > 100.0 * BAR, "{place}: all derivatives vanish: {largest:e}");
    }
    match fit {
        Ok(FitResult::SurvivalMarginalSlope(fit)) => fit,
        Ok(_) => panic!("`{formula}` is another kind of fit"),
        Err(error) => panic!("`{formula}`: {error}"),
    }
}

/// 160 people with entry and exit, a score, three other covariates and a sex.
fn people() -> EncodedDataset {
    let mut rng = TestRng::new(0xD0E1_2345_6789_ABCD);
    let records = (0..160)
        .map(|_| {
            let [a, b, c] = std::array::from_fn(|_| 0.5 * rng.normal());
            let score = rng.normal();
            let sex = f64::from(rng.unit() < 0.5);
            let entry = 40.0 + 5.0 * rng.unit();
            let exit = entry + 0.5 + 8.0 * rng.unit();
            let risk = 0.3 * score + 0.4 * a - 0.3 * b + 0.2 * c + 0.15 * sex + 0.2 * rng.normal();
            let row = [entry, exit, f64::from(risk > 0.0), score, a, b, c, sex];
            StringRecord::from(row.map(|value| value.to_string()).to_vec())
        })
        .collect();
    let names = ["entry", "exit", "event", "score", "a", "b", "c", "sex"].map(str::to_string);
    encode_recordswith_inferred_schema(names.to_vec(), records).expect("a table")
}

/// A monotone baseline holds some coefficients at their walls, and the criterion prices the
/// determinant of that face (#2894). A strength at a wall of its own box has the derivative of the
/// criterion there too, and not one with the outward part taken away (#2514, #2952).
#[test]
fn a_survival_surface_has_its_derivatives_from_the_start_to_the_optimum_2894() {
    super::install();
    let data = people();
    let surface = "duchon(a, b, c, centers=6, order=1)";
    let formula = format!("Surv(entry, exit, event) ~ {surface} + sex");
    let config = FitConfig {
        survival_likelihood: Some("marginal-slope".to_string()),
        z_column: Some("score".to_string()),
        slope_formula: Some(surface.to_string()),
        baseline_target: "linear".to_string(),
        ..FitConfig::default()
    };
    let optimum = match fit_from_formula(&formula, &data, &config) {
        Ok(FitResult::SurvivalMarginalSlope(fit)) => fit.fit.log_lambdas,
        Ok(_) => panic!("`{formula}` is another kind of fit"),
        Err(error) => panic!("`{formula}`: {error}"),
    };
    fit_with_derivatives(&formula, &data, &config, 0, move |layout| {
        let halfway = (&layout.seed + &optimum) * 0.5;
        vec![("the start", layout.seed.clone()), ("halfway", halfway), ("the optimum", optimum)]
    });
}
