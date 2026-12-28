//! Derivatives of the Laplace criterion in the two log penalties, one per score.

use super::*;
use crate::fit_orchestration::prepare_survival_time_stack;
use crate::survival::construction::{
    SurvivalLikelihoodMode, SurvivalTimeBasisConfig, build_survival_time_basis,
    parse_survival_baseline_config,
};
use crate::survival::marginal_slope::fit_problem::SurvivalFitProblem;
use gam_custom_family::{
    CustomFamilyHyperLayout, CustomFamilyWarmStart, evaluate_custom_family_joint_hyper,
};
use gam_problem::EvalMode;
use gam_terms::smooth::LinearTermSpec;
use gam_test_support::rng::TestRng;

const ROWS: usize = 192;
/// The criterion's inner solve (tightened to 1e-11 for values and gradients) leaves central
/// differences of the gradient within about 1e-10 of the exact Hessian. With the Jeffreys term armed, a third information
/// derivative of zero moves the outer Hessian by about 2e-4 here, and one wrong by 1 % by about
/// 5e-7, so the bound sits between the two.
const HESSIAN_RELATIVE_TOLERANCE: f64 = 1e-7;
/// Central differences of the value match the gradient within about 3e-10 here.
const GRADIENT_RELATIVE_TOLERANCE: f64 = 1e-8;

fn slope(column: usize) -> TermCollectionSpec {
    TermCollectionSpec {
        linear_terms: vec![LinearTermSpec {
            name: format!("x{column}"),
            feature_cols: vec![column],
            double_penalty: true,
            coefficient_geometry: Default::default(),
            coefficient_min: None,
            coefficient_max: None,
            frozen_function_mass: None,
        }],
        ..empty_termspec()
    }
}

fn per_score_problem() -> SurvivalFitProblem {
    let mut rng = TestRng::new(0x2929);
    let data = Array2::from_shape_fn((ROWS, 2), |_| rng.normal());
    let z = Array2::from_shape_fn((ROWS, 2), |_| rng.normal());
    // Invert the Gaussian row index sqrt(1 + g'g) log(t) + g'z, then censor at a fixed time.
    let log_time = Array1::from_shape_fn(ROWS, |i| {
        let a = 0.2 + 0.35 * data[[i, 0]];
        let b = 0.15 - 0.3 * data[[i, 1]];
        (rng.normal() - a * z[[i, 0]] - b * z[[i, 1]]) / (1.0 + a * a + b * b).sqrt()
    });
    let log_censor = 0.55;
    let age_entry = Array1::zeros(ROWS);
    let age_exit = log_time.mapv(|t| t.min(log_censor).exp());
    let event_target = log_time.mapv(|t| f64::from(t <= log_censor));
    let config = parse_survival_baseline_config("linear", None, None, None, None)
        .expect("fixed linear baseline");
    let basis =
        build_survival_time_basis(&age_entry, &age_exit, SurvivalTimeBasisConfig::Linear, None)
            .expect("log-time basis");
    let guard = DEFAULT_SURVIVAL_MARGINAL_SLOPE_DERIVATIVE_GUARD;
    let stack = prepare_survival_time_stack(
        &age_entry,
        &age_exit,
        &config,
        SurvivalLikelihoodMode::MarginalSlope,
        None,
        1.0,
        guard,
        &basis,
        None,
        None,
    )
    .expect("guarded time block");
    let spec = SurvivalMarginalSlopeTermSpec {
        age_entry,
        age_exit,
        event_target,
        // The Jeffreys term's pull against the likelihood shrinks about as one over the total
        // weight. Keep the spread of all 192 rows but give them a total weight of 12 so it acts.
        weights: Array1::from_elem(ROWS, 12.0 / ROWS as f64),
        z,
        base_link: InverseLink::Standard(StandardLink::Probit),
        marginalspec: empty_termspec(),
        marginal_offset: Array1::zeros(ROWS),
        frailty: FrailtySpec::None,
        derivative_guard: guard,
        baseline_hyper: SurvivalMarginalSlopeBaselineHyperSpec::Linear { config },
        time_block: stack.time_block(None),
        timewiggle_block: None,
        slopespec: slope(0),
        slopespecs: Some(vec![slope(0), slope(1)]),
        slope_offset: Array1::zeros(ROWS),
        slope_template: SurvivalCovariateTermBlockTemplate::Static,
        score_warp: None,
        link_dev: None,
        latent_measure: LatentMeasureSpec::StandardNormal,
        declared_latent_law: None,
    };
    let (problem, _) = SurvivalFitProblem::new(data.view(), spec, &Default::default(), &[], None)
        .expect("two slope surfaces");
    problem
}

fn relative_error(a: f64, b: f64) -> f64 {
    (a - b).abs() / (1.0 + a.abs().max(b.abs()))
}

fn check_outer_derivatives(armed: bool) {
    let problem = per_score_problem();
    let marginal = &problem.marginal_design;
    let slope = &problem.slope_design;
    let rho = array![0.25, 0.75];
    assert_eq!(problem.setup.rho_dim(), rho.len());
    let [time, level] = pooled_baseline_start(&problem.spec, marginal)
        .expect("pooled log-normal fit")
        .expect("an interior time trend");
    let hints = ThetaHints {
        time_beta: Some(time),
        marginal_beta: Some(level),
        slope_beta: Some(Array1::zeros(slope.design.ncols())),
        ..ThetaHints::default()
    };
    let blocks = problem
        .blocks(&hints, &rho, marginal, slope, FlexActivation::On)
        .expect("time, marginal and slope blocks");
    let layout = CustomFamilyHyperLayout::new(vec![vec![]; blocks.len()], vec![], Array1::zeros(0))
        .expect("rho-only layout");
    let options = BlockwiseFitOptions {
        use_outer_hessian: true,
        compute_covariance: false,
        ..BlockwiseFitOptions::default()
    };
    let evaluate = |armed, point: &Array1<f64>, warm: Option<&CustomFamilyWarmStart>, mode| {
        let family = problem
            .family(marginal, slope, point, FlexActivation::On, armed)
            .expect("per-score survival family");
        assert!(family.per_z_slope_active());
        let result = evaluate_custom_family_joint_hyper(
            &family, &blocks, &options, point, &layout, warm, mode,
        )
        .unwrap_or_else(|error| panic!("armed={armed} rho={point}: {error}"));
        assert!(result.inner_converged, "armed={armed} rho={point}");
        assert_eq!(result.gradient.len(), rho.len());
        result
    };
    let center = evaluate(armed, &rho, None, EvalMode::ValueGradientHessian);
    let hessian = center.outer_hessian.expect("exact per-score outer Hessian");
    assert_eq!(hessian.dim(), (rho.len(), rho.len()));
    let h = 2e-4;
    let mut max_gradient_error = 0.0_f64;
    let mut max_hessian_error = 0.0_f64;
    for axis in 0..rho.len() {
        let shifted = |step| {
            let mut point = rho.clone();
            point[axis] += step;
            evaluate(
                armed,
                &point,
                Some(&center.warm_start),
                EvalMode::ValueAndGradient,
            )
        };
        let plus = shifted(h);
        let minus = shifted(-h);
        let fd = (plus.objective - minus.objective) / (2.0 * h);
        let analytic = center.gradient[axis];
        let error = relative_error(analytic, fd);
        assert!(
            error <= GRADIENT_RELATIVE_TOLERANCE,
            "armed={armed} gradient {axis}: analytic={analytic} FD={fd}"
        );
        max_gradient_error = max_gradient_error.max(error);
        for row in 0..rho.len() {
            let fd = (plus.gradient[row] - minus.gradient[row]) / (2.0 * h);
            let analytic = hessian[[row, axis]];
            let error = relative_error(analytic, fd);
            assert!(
                error <= HESSIAN_RELATIVE_TOLERANCE,
                "armed={armed} Hessian ({row},{axis}): analytic={analytic} FD={fd}"
            );
            max_hessian_error = max_hessian_error.max(error);
        }
    }
    eprintln!(
        "armed={armed} n={ROWS} rho={rho} max_gradient_error={max_gradient_error:e} \
         max_hessian_error={max_hessian_error:e}"
    );
    if armed {
        let unarmed = evaluate(false, &rho, None, EvalMode::ValueGradientHessian)
            .outer_hessian
            .expect("exact unarmed outer Hessian");
        assert_eq!(hessian.dim(), unarmed.dim());
        let gap = hessian
            .iter()
            .zip(&unarmed)
            .map(|(&a, &u)| relative_error(a, u))
            .fold(0.0_f64, f64::max);
        eprintln!("largest_relative_gap={gap:e} armed={hessian} unarmed={unarmed}");
        assert!(
            gap > HESSIAN_RELATIVE_TOLERANCE,
            "Jeffreys moved the Hessian by only {gap:e}"
        );
    }
}

#[test]
fn per_score_outer_hessian_is_the_slope_of_its_gradient_unarmed() {
    check_outer_derivatives(false);
}

#[test]
fn per_score_outer_hessian_is_the_slope_of_its_gradient_armed() {
    check_outer_derivatives(true);
}
