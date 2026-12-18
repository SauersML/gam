//! How the coefficients respond to the two parameters of the baseline, against differences of
//! the coefficients themselves (#2765, #2767).
//!
//! When the slope varies over follow-up, the Hessian of a row was once pulled back through one
//! channel of the slope only. The Jeffreys term is built from the derivative of that Hessian,
//! so the response belonged to another model.

use gam_test_support::numeric_derivative::{
    RiddersConfig, StencilErrorPowers, ridders_from_stencil,
};
use gam_models::fit_orchestration::{FitConfig, fit_from_formula};
use gam_solve::estimate::EstimationError;
use gam_solve::estimate::outer_eval_capture::{OuterSeedProbe, observe_next_outer_seed};
use gam_solve::rho_optimizer::OuterEvalOrder;
use gam_terms::smooth::SpatialLengthScaleOptimizationOptions;
use ndarray::Array1;
use std::sync::mpsc::channel;

/// The response to each parameter where the search starts, as the criterion has it and as it is
/// measured.
fn responses(probe: &mut dyn OuterSeedProbe) -> Result<Vec<[Array1<f64>; 2]>, EstimationError> {
    let layout = probe.layout().clone();
    let start = probe.evaluate(&layout.seed, OuterEvalOrder::ValueAndGradient)?;
    let of_the_parts = start.criterion_components.map(|(cost, _)| cost);
    assert_eq!(of_the_parts, Some(start.cost), "the parts belong to another evaluation");
    let (_, response) = start.selected_mode.expect("the coefficients");
    let response = response.expect("their response");
    assert_eq!(response.ncols(), layout.psi_dim);
    let mut both = Vec::new();
    for (column, at) in response.columns().into_iter().zip(layout.rho_dim..) {
        let ladder = RiddersConfig {
            initial_step: 1e-2 * (1.0 + layout.seed[at].abs()),
            shrink: 2.0,
            rungs: 10,
        };
        let mut coefficients = |step: f64| {
            let mut theta = layout.seed.clone();
            theta[at] += step;
            let there = probe.evaluate(&theta, OuterEvalOrder::Value)?;
            Ok::<_, EstimationError>(there.selected_mode.expect("the coefficients").0)
        };
        let mut quotients = Vec::new();
        for rung in 0..10 {
            let step = ladder.initial_step / 2.0_f64.powi(rung);
            quotients.push((coefficients(step)? - coefficients(-step)?) / (2.0 * step));
        }
        let measured = Array1::from_shape_fn(column.len(), |k| {
            let mut rungs = quotients.iter().map(|quotient| quotient[k]);
            let next = |_| rungs.next().expect("a rung");
            ridders_from_stencil(next, ladder, StencilErrorPowers::Even).value
        });
        both.push([column.mapv(|value| -value), measured]);
    }
    Ok(both)
}

#[test]
fn survival_marginal_slope_follow_up_mode_response_matches_fd_2765() {
    super::initialize_cpu_fitting();
    let data = super::follow_up_varying_slope_2765::cohort(400);
    let config = FitConfig {
        survival_likelihood: Some("marginal-slope".to_string()),
        z_column: Some("z".to_string()),
        slope_formula: Some("1".to_string()),
        slope_time_k: Some(4),
        slope_time_degree: 2,
        time_num_internal_knots: 3,
        baseline_target: "weibull".to_string(),
        spatial_optimization: SpatialLengthScaleOptimizationOptions {
            max_outer_iter: 2,
            ..Default::default()
        },
        ..Default::default()
    };
    let (send, receive) = channel();
    let observer = move |probe: &mut dyn OuterSeedProbe| -> Result<(), EstimationError> {
        send.send(responses(probe)).expect("a test that waits");
        Ok(())
    };
    observe_next_outer_seed(2, Box::new(observer));
    // Only the start is judged here, not where the short search ends.
    let fit = fit_from_formula("Surv(time, event) ~ 1", &data, &config);
    let Ok(responses) = receive.try_recv() else {
        panic!("no search was seen: {:?}", fit.err());
    };
    let responses = responses.expect("the evaluations");
    assert_eq!(responses.len(), 2, "a Weibull baseline has a scale and a shape");
    for (parameter, [response, measured]) in responses.iter().enumerate() {
        let norm = |v: &Array1<f64>| v.dot(v).sqrt();
        let [size, gap] = [norm(measured), norm(&(response - measured))];
        assert!(size > 1e-6, "parameter {parameter} does not move the coefficients: {measured}");
        assert!(gap < 1e-5 * size, "parameter {parameter}: {response} is not {measured}");
    }
}
