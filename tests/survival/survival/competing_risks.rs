//! Fits with one hazard for each cause of an event.

use crate::common::{dataset, grid};
use gam::custom_family::{
    AdditiveBlockJacobian, BlockwiseFitOptions, ParameterBlockSpec, fit_custom_family,
};
use gam::families::survival::{
    CauseSpecificRoystonParmarBlock, CauseSpecificRoystonParmarFamily,
    survival_event_code_from_value,
};
use gam::matrix::DesignMatrix;
use gam::smooth::build_term_collection_design;
use gam::test_support::rng::{Distributions, TestRng};
use gam::{FitConfig, FitResult, fit_from_formula};
use ndarray::{Array1, Array2, array};
use std::sync::Arc;

#[test]
fn the_code_of_an_event_is_a_small_integer() {
    let codes = [0.0, 1.0, 2.0, 3.0].map(|value| survival_event_code_from_value(value, 0));
    assert_eq!(codes, [Ok(0), Ok(1), Ok(2), Ok(3)]);
    for value in [1.25, -1.0, 300.0, f64::NAN] {
        assert!(survival_event_code_from_value(value, 0).is_err(), "{value} is a code");
    }
}

/// All causes have the same design, a constant, which the check for equal columns once refused
/// (#1025). A row at risk from 0 to 1 with the constant rate `r` has the hazard `r`, so the
/// rate of a cause is its number of events for each row.
#[test]
fn each_cause_gets_its_own_rate_1025() {
    gam::init_parallelism();
    let tables: [(usize, &[usize]); 4] =
        [(900, &[117]), (1000, &[120, 70]), (1200, &[96, 60, 36]), (1200, &[180, 96])];
    for (n, counts) in tables {
        let causes = (1_u8..).zip(counts);
        let mut events: Vec<u8> =
            causes.flat_map(|(cause, &count)| std::iter::repeat_n(cause, count)).collect();
        events.resize(n, 0);
        let ones = Arc::new(Array2::ones((n, 1)));
        let is_event = |cause: usize| events.iter().map(move |&e| u8::from(e as usize == cause));
        let (blocks, specs) = (0..counts.len())
            .map(|cause| {
                let block = CauseSpecificRoystonParmarBlock {
                    age_entry: Array1::zeros(n),
                    age_exit: Array1::ones(n),
                    event_target: is_event(cause + 1).collect(),
                    sampleweight: Array1::ones(n),
                    x_entry: Arc::clone(&ones),
                    x_exit: Arc::clone(&ones),
                    x_derivative: Arc::new(Array2::zeros((n, 1))),
                    offset_eta_entry: Array1::zeros(n),
                    offset_eta_exit: Array1::zeros(n),
                    offset_derivative_exit: Array1::ones(n),
                    derivative_floor: 0.0,
                    structural_time_columns: 0,
                };
                let spec = ParameterBlockSpec {
                    name: format!("cause_{}", cause + 1),
                    design: DesignMatrix::from(Arc::clone(&ones)),
                    offset: Array1::zeros(n),
                    initial_beta: Some(array![-1.0]),
                    gauge_priority: 100 + (counts.len() - cause) as u8,
                    jacobian_callback: Some(Arc::new(AdditiveBlockJacobian {
                        design: Arc::clone(&ones),
                        own_output: cause,
                        n_family_outputs: counts.len(),
                    })),
                    ..ParameterBlockSpec::defaults()
                };
                (block, spec)
            })
            .unzip::<_, _, Vec<_>, Vec<_>>();
        let family = CauseSpecificRoystonParmarFamily::new(blocks).expect("a family");
        let options = BlockwiseFitOptions {
            inner_tol: 1e-10,
            inner_max_cycles: 80,
            outer_max_iter: 1,
            compute_covariance: false,
            ..BlockwiseFitOptions::default()
        };
        let fit = fit_custom_family(&family, &specs, &options).expect("a fit");
        assert_eq!(fit.block_states.len(), counts.len());
        for (state, &count) in fit.block_states.iter().zip(counts) {
            let rate = state.beta[0].exp();
            let truth = count as f64 / n as f64;
            assert!((rate / truth - 1.0).abs() < 1e-6, "{counts:?} of {n}: {rate}, not {truth}");
        }
    }
}

/// The logarithm of each cumulative hazard, `shape · ln(t / scale) + smooth(x)`, for some times
/// and values of `x`.
fn log_hazards(x: &[f64], time: &[f64], cause: &[f64]) -> Vec<Vec<f64>> {
    let data = dataset(&[("time", time), ("event", cause), ("x", x)]);
    let weibull = FitConfig {
        survival_likelihood: Some("weibull".to_string()),
        ..FitConfig::default()
    };
    let fit = match fit_from_formula("Surv(time, event) ~ s(x, bs='tps')", &data, &weibull) {
        Ok(FitResult::SurvivalTransformation(fit)) => fit,
        Ok(_) => panic!("another kind of fit"),
        Err(error) => panic!("no fit: {error}"),
    };
    assert_eq!(fit.time_base_ncols, 1, "the time has one column, log t");
    let scale = fit.baseline_cfg.scale.expect("a scale");
    let probes = Array2::from_shape_fn((9, 3), |(i, j)| if j == 2 { i as f64 / 8.0 } else { 0.0 });
    let design = build_term_collection_design(probes.view(), &fit.resolvedspec);
    let design = design.expect("the design").design.to_dense();
    let blocks = fit.fit.blocks.iter();
    blocks
        .map(|block| {
            let (shape, rest) = block.beta.view().split_at(ndarray::Axis(0), 1);
            let smooth = design.dot(&rest);
            let times = [0.5_f64, 2.0, 6.0].map(|t| shape[0] * (t / scale).ln());
            times.iter().flat_map(|time| smooth.iter().map(move |s| time + s)).collect()
        })
        .collect()
}

/// The number of a cause is only a name.
#[test]
fn the_hazards_do_not_depend_on_the_names_of_the_causes_1593() {
    let mut rng = TestRng::new(1);
    let x = grid(500);
    let (time, cause): (Vec<f64>, Vec<f64>) = x
        .iter()
        .map(|x| {
            let slopes = [(1.0, 0.9), (2.0, -0.9), (3.0, 0.2)];
            let times = slopes.map(|(cause, slope)| {
                (rng.exponential() / (0.18 * (slope * (x - 0.5)).exp()), cause)
            });
            times.into_iter().fold((6.0, 0.0), |a, b| if b.0 < a.0 { b } else { a })
        })
        .unzip();
    let first = log_hazards(&x, &time, &cause);
    // 1, 2 and 3 become 2, 3 and 1.
    let renamed: Vec<f64> =
        cause.iter().map(|&c| if c == 0.0 { 0.0 } else { c % 3.0 + 1.0 }).collect();
    let second = log_hazards(&x, &time, &renamed);
    assert_eq!([first.len(), second.len()], [3, 3]);
    for (cause, hazards) in first.iter().enumerate() {
        for (a, b) in hazards.iter().zip(&second[(cause + 1) % 3]) {
            assert!((a - b).abs() < 1e-3, "cause {}: {a} and {b}", cause + 1);
        }
        assert!(cause == 0 || (hazards[0] - first[0][0]).abs() > 0.05, "all causes are equal");
    }
}
