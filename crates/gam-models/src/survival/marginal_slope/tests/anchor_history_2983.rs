//! The value, the gradient and the Hessian of the anchored family have the same bits on any
//! number of threads (#2983) and whatever the family evaluated before (#2991).
//!
//! With a declared or an empirical latent law each row solves an equation for its location. A
//! root is right to a tolerance, so where its solve starts shows in its last bits, and the roots
//! once started from kept ones: those of the evaluation before, and those that other rows put
//! into a common table, in the order of the threads. Here each equation belongs to two rows.

use super::*;
use crate::bms::{EmpiricalZGrid, LatentMeasureKind};
use crate::custom_family::CustomFamily;
use crate::survival::construction::{
    SurvivalBaselineConfig, SurvivalBaselineTarget, build_survival_marginal_slope_baseline_geometry,
};
use ndarray::{Array1, Array2, Axis};
use std::sync::Arc;

const EQUATIONS: usize = 12;
const ROWS: usize = 2 * EQUATIONS;

/// Two unequal normal components on 41 nodes.
fn skewed_law() -> Arc<SurvivalLatentLaw> {
    let nodes: Vec<f64> = (0..41).map(|k| -2.5 + 0.15 * f64::from(k)).collect();
    let bump = |u: f64, centre: f64, sd: f64| (-0.5 * ((u - centre) / sd).powi(2)).exp();
    let density: Vec<f64> =
        nodes.iter().map(|&u| bump(u, -0.9, 0.5) + 0.35 * bump(u, 1.4, 0.9)).collect();
    let total: f64 = density.iter().sum();
    let weights = density.iter().map(|density| density / total).collect();
    let grid = EmpiricalZGrid::new(nodes, weights, "a skewed law").expect("a law");
    let law = SurvivalLatentLaw::from_kind(&LatentMeasureKind::GlobalEmpirical { grid }, ROWS);
    Arc::new(law.expect("the law").expect("an empirical law"))
}

fn family() -> SurvivalMarginalSlopeFamily {
    let column = |value: &dyn Fn(usize) -> f64| {
        Array1::from_shape_fn(ROWS, |row| value(row % EQUATIONS))
    };
    let entry = column(&|k| 0.25 + 0.10 * k as f64);
    let exit = column(&|k| 1.0 + 0.13 * k as f64);
    let config = SurvivalBaselineConfig {
        target: SurvivalBaselineTarget::GompertzMakeham,
        scale: None,
        shape: Some(0.08),
        rate: Some(0.22),
        makeham: Some(0.04),
    };
    let baseline = build_survival_marginal_slope_baseline_geometry(&entry, &exit, &config);
    let baseline = Arc::new(baseline.expect("a baseline").expect("a curved baseline"));
    let place = |row: usize| ((row % EQUATIONS) as f64 + 0.5) / EQUATIONS as f64;
    let design = |columns: [&dyn Fn(f64) -> f64; 2]| {
        DesignMatrix::from(Array2::from_shape_fn((ROWS, 2), |(row, k)| columns[k](place(row))))
    };
    let no_time = || DesignMatrix::from(Array2::zeros((ROWS, 0)));
    let z = column(&|k| -1.0 + ((7 * k + 5) % EQUATIONS) as f64 / 6.0);
    SurvivalMarginalSlopeFamily {
        jeffreys_armed: true,
        latent_law: Some(skewed_law()),
        n: ROWS,
        event: Arc::new(column(&|k| f64::from(k % 3 == 1))),
        weights: Arc::new(column(&|k| 0.5 + (k % 5) as f64 * 0.1)),
        z: Arc::new(z.insert_axis(Axis(1))),
        score_covariance: ScoreCovarianceField::pooled(
            MarginalSlopeCovariance::diagonal(array![1.0]).expect("a covariance"),
        ),
        gaussian_frailty_sd: None,
        family_hyper: SurvivalMarginalSlopeFamilyHyperState::new(Some(Arc::clone(&baseline)), None)
            .expect("the parameters of the baseline"),
        derivative_guard: 1e-8,
        design_entry: no_time(),
        design_exit: no_time(),
        design_derivative_exit: no_time(),
        offset_entry: Arc::new(baseline.offset_entry.clone()),
        offset_exit: Arc::new(baseline.offset_exit.clone()),
        derivative_offset_exit: Arc::new(baseline.derivative_offset_exit.clone()),
        entry_at_origin: Arc::new(Array1::from_elem(ROWS, false)),
        marginal_design: design([&|t| 0.30 + 0.40 * t, &|t| -0.20 + 0.55 * (2.3 * t).sin()]),
        slope_layout: design([&|t| 0.20 + 0.50 * t, &|t| 0.15 * (1.7 * t + 0.4).cos()]).into(),
        score_warp: None,
        link_dev: None,
        influence_absorber: None,
        time_linear_constraints: None,
        time_wiggle_knots: None,
        time_wiggle_degree: None,
        time_wiggle_ncols: 0,
        intercept_warm_starts: None,
        flex_jet_arenas: new_flex_jet_arena_pool(),
    }
}

/// Two coefficients of the location and two of the slope.
type Point = [f64; 4];

/// The bits of the value, the gradient and the Hessian at `point`.
fn evaluate(family: &SurvivalMarginalSlopeFamily, point: Point) -> Vec<u64> {
    let [marginal, slope] = [&point[..2], &point[2..]].map(|part| Array1::from(part.to_vec()));
    let slope_design = family.slope_layout.coefficient_design();
    let states = vec![
        ParameterBlockState { beta: Array1::zeros(0), eta: Array1::zeros(ROWS) },
        ParameterBlockState { eta: family.marginal_design.dot(&marginal), beta: marginal },
        ParameterBlockState { eta: slope_design.dot(&slope), beta: slope },
    ];
    let specs = [0, 2, 2].map(dummy_blockspec);
    let first = family.exact_newton_joint_gradient_evaluation(&states, &specs);
    let first = first.expect("an evaluation").expect("a gradient");
    let hessian = family.exact_newton_joint_hessian(&states);
    let hessian = hessian.expect("an evaluation").expect("a Hessian");
    let derivatives = first.gradient.iter().chain(&hessian);
    std::iter::once(&first.log_likelihood).chain(derivatives).map(|v| v.to_bits()).collect()
}

/// Eight steps, as of a solver, and then `to` itself: `from + (to - from)` rounds to a neighbor
/// of it here, and the other answer there once looked like a memory.
fn walk(from: Point, to: Point) -> Vec<Point> {
    let step = |k: u32, i: usize| from[i] + (to[i] - from[i]) * f64::from(k) / 8.0;
    (0..8).map(|k| std::array::from_fn(|i| step(k, i))).chain([to]).collect()
}

#[test]
fn an_evaluation_depends_on_its_point_alone_2983_2991() {
    let start = [0.05, 0.12, 0.52, -0.17];
    let target = [0.35, -0.18, 0.22, 0.13];
    let onto = walk(start, target);
    let back = [walk(target, start), onto[1..].to_vec()].concat();
    let histories = [("nothing", vec![target]), ("a walk there", onto), ("a walk back", back)];
    let pools = [12, 4, 1, 12].map(|threads| {
        rayon::ThreadPoolBuilder::new().num_threads(threads).build().expect("a pool")
    });
    let expected = evaluate(&family(), target);
    assert_eq!(expected.len(), 1 + 4 + 16);
    for (history, points) in &histories {
        for pool in &pools {
            let found = pool.install(|| {
                let family = family();
                points.iter().map(|&point| evaluate(&family, point)).last()
            });
            let threads = pool.current_num_threads();
            assert_eq!(found.as_ref(), Some(&expected), "after {history} on {threads} threads");
        }
    }
}
