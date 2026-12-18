//! The block-local correction of the Laplace criterion (#784). Where the posterior
//! is too skewed along some directions, the criterion integrates them numerically.
//!
//! It has to be the right number, its gradient and its Hessian have to be the derivatives of
//! that number, and whether a fit has it must not depend on the way the search came.

use super::fits_certify::{defaults, load, waves_of_counts};
use crate::common::outer_criterion::{Optimum, Problem};
use crate::common::{dataset, numbers, table};
use gam::data::EncodedDataset;
use gam::estimate::outer_eval_capture::{
    QuadratureMarginalAudit, enable_rho_outer_audit, take_rho_outer_audit,
};
use gam::smooth::BlockwisePenalty;
use gam::test_support::coefficient_difference_penalty;
use gam::types::{ResponseFamily, StandardLink};
use gam_problem::FailureCategory;
use gam_problem::estimation_error::{BlockQuadratureCorrectionStage, EstimationError};
use ndarray::{Array1, Array2};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Poisson, Uniform};
use std::f64::consts::PI;

/// `-log E[exp(β - 12 log(1 + exp β))]` for `β ~ N(0, exp(-rho))`: one success in 12
/// trials. The trapezoid rule is exact to rounding for this integrand.
fn exact_cost(rho: f64) -> f64 {
    let density = |z: f64| {
        let beta = z * (-0.5 * rho).exp();
        (-0.5 * z * z + beta - 12.0 * beta.exp().ln_1p()).exp()
    };
    let sum: f64 = (-3072..=3072).map(|i| density(f64::from(i) / 256.0)).sum();
    -(sum / (256.0 * (2.0 * PI).sqrt())).ln()
}

/// One success in 12 trials, and a ridge on their one coefficient.
fn one_success_in_twelve() -> Problem {
    Problem::new(
        (Array2::ones((12, 1)), Array1::from_shape_fn(12, |i| f64::from(i == 0))),
        vec![BlockwisePenalty::new(0..1, Array2::eye(1))],
        &[0],
        ResponseFamily::Binomial,
        StandardLink::Logit,
    )
}

/// Two groups of twelve answers, each with a coefficient and a ridge of its own. `shared` lets
/// the second coefficient move the first group too.
fn two_groups(shared: f64, yes: impl Fn(usize) -> bool) -> Problem {
    let x = Array2::from_shape_fn((24, 2), |(i, j)| match (i / 12, j) {
        (0, 0) | (1, 1) => 1.0,
        (0, _) => shared,
        _ => 0.0,
    });
    let y = Array1::from_shape_fn(24, |i| f64::from(yes(i)));
    let ridges = (0..2).map(|j| BlockwisePenalty::new(j..j + 1, Array2::eye(1))).collect();
    Problem::new((x, y), ridges, &[0, 0], ResponseFamily::Binomial, StandardLink::Logit)
}

/// One coefficient, so the marginal likelihood is a one-dimensional integral. The
/// criterion may differ from it by a constant, so only its shape over `ρ` counts.
#[test]
fn it_follows_the_exact_marginal_likelihood_2623() {
    let problem = one_success_in_twelve();
    let (mut corrected, mut plain, mut certified) = (Vec::new(), Vec::new(), 0.0_f64);
    for rho in (-14..=-2).map(|half| 0.5 * f64::from(half)) {
        let (cost, Some(correction)) = problem.audited_cost(&[rho]) else { continue };
        assert_eq!(correction.block_dim, 1, "there is one direction");
        corrected.push(cost - exact_cost(rho));
        plain.push(cost + correction.delta_b - exact_cost(rho));
        certified = certified.max(correction.quadrature_error);
    }
    let span = |errors: &[f64]| {
        errors.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b))
            - errors.iter().fold(f64::INFINITY, |a, &b| a.min(b))
    };
    let (count, corrected, plain) = (corrected.len(), span(&corrected), span(&plain));
    eprintln!("{count} corrected: {corrected:.2e}, plain: {plain:.2e}, certified: {certified:.2e}");
    assert!(count >= 3, "only {count} of 13 points have a correction");
    assert!(corrected <= 4.0 * certified + 2e-6, "{corrected:e} against {certified:e}");
    assert!(corrected < 0.25 * plain, "{corrected:e} is no better than {plain:e} without it");
}

/// The gradient once contracted penalties of one frame with a Hessian of another. It
/// was wrong by 5% or more, and had the wrong sign elsewhere.
#[test]
fn its_gradient_is_the_derivative_of_the_criterion_2623() {
    let (n, k, golden) = (240, 4, 2.0 / (1.0 + 5.0_f64.sqrt()));
    let even = |i: usize| -1.0 + 2.0 * i as f64 / (n - 1) as f64;
    let spread = |i: usize| -1.0 + 2.0 * (0.25 + i as f64 * golden).fract();
    let x = Array2::from_shape_fn((n, 1 + 2 * k), |(i, j)| match j {
        0 => 1.0,
        j if j <= k => (j as f64 * 0.5 * PI * (even(i) + 1.0)).sin(),
        j => ((j - k) as f64 * 0.5 * PI * (spread(i) + 1.0)).cos(),
    });
    let y = Array1::from_shape_fn(n, |i| {
        let eta = 3.0 * (0.7 * (PI * even(i)).sin() + 0.3 * (PI * spread(i)).cos());
        f64::from((0.5 + i as f64 * golden).fract() < 1.0 / (1.0 + (-eta).exp()))
    });
    let bend = coefficient_difference_penalty(k, 2);
    let penalty = |start| BlockwisePenalty::new(start..start + k, bend.clone());
    let penalties = vec![penalty(1), penalty(1 + k)];
    let (response, link) = (ResponseFamily::Binomial, StandardLink::Logit);
    let problem = Problem::new((x, y), penalties, &[2, 2], response, link);

    let rho = [1.0, 1.05];
    let (_, correction) = problem.audited_cost(&rho);
    assert!(correction.expect("this problem needs the correction").node_count > 0);
    problem.check("two blocks", &[&rho], 1e-3, 1e-4);
}

/// What `evaluate` gives, and the correction in it.
#[track_caller]
fn corrected<T>(
    evaluate: impl FnOnce() -> Result<T, EstimationError>,
) -> (T, QuadratureMarginalAudit) {
    enable_rho_outer_audit();
    let value = evaluate().expect("the criterion");
    let audit = take_rho_outer_audit().expect("the evaluation ran on this thread");
    (value, audit.quadrature_marginal.expect("the criterion is corrected here"))
}

/// Both derivatives at `rho` against central differences, on a criterion that fixed its
/// directions at `first`. Every point has to integrate the same directions by the same rules,
/// or the difference is one of two functions.
#[track_caller]
fn check_both_derivatives(
    case: &str,
    problem: &Problem,
    [first, rho]: [&[f64]; 2],
) -> QuadratureMarginalAudit {
    const STEP: f64 = 1e-4;
    const TOLERANCE: f64 = 1e-4;
    let there = Array1::from(rho.to_vec());
    problem.on_one_criterion(first, |criterion| {
        let (gradient, correction) = corrected(|| criterion.gradient(&there));
        let (hessian, of_hessian) = corrected(|| criterion.hessian(&there));
        assert_eq!(hessian.dim(), (rho.len(), rho.len()));
        let same_rules = |other: &QuadratureMarginalAudit| {
            assert_eq!(other.block_dim, correction.block_dim, "{case} at {rho:?}");
            assert_eq!(other.axis_orders, correction.axis_orders, "{case} at {rho:?}");
            assert_eq!(other.truncated_pieces, correction.truncated_pieces, "{case} at {rho:?}");
            assert_eq!(other.composite_pieces, correction.composite_pieces, "{case} at {rho:?}");
        };
        same_rules(&of_hessian);
        let slope_scale = gradient.iter().fold(1.0_f64, |size, v| size.max(v.abs()));
        let bend_scale = hessian.iter().fold(0.0_f64, |size, v| size.max(v.abs()));
        for k in 0..rho.len() {
            let [above, below] = [STEP, -STEP].map(|by| {
                let mut moved = there.clone();
                moved[k] += by;
                let (cost, of_cost) = corrected(|| criterion.cost(&moved));
                let (gradient, of_gradient) = corrected(|| criterion.gradient(&moved));
                same_rules(&of_cost);
                same_rules(&of_gradient);
                (cost, gradient)
            });
            let slope = (above.0 - below.0) / (2.0 * STEP);
            assert!(
                (gradient[k] - slope).abs() <= TOLERANCE * slope_scale,
                "{case} at {rho:?}: the gradient {k} is {:e}, the difference {slope:e}",
                gradient[k]
            );
            for i in 0..rho.len() {
                let bend = (above.1[i] - below.1[i]) / (2.0 * STEP);
                assert!(
                    (hessian[[i, k]] - bend).abs() <= TOLERANCE * bend_scale,
                    "{case} at {rho:?}: the Hessian {i}, {k} is {:e}, the difference {bend:e}",
                    hessian[[i, k]]
                );
            }
        }
        correction
    })
}

/// A search with the Hessian, and the covariance corrected for the smoothing parameters, need
/// the second derivatives of the correction too. One direction is integrated in pieces.
#[test]
fn it_has_both_derivatives_along_one_direction_2623() {
    let problem = one_success_in_twelve();
    for rho in [-5.0, -3.0] {
        let correction = check_both_derivatives("one success", &problem, [&[rho], &[rho]]);
        assert!(correction.composite_pieces.contains(&true), "{correction:?}");
    }
}

/// Where two curvatures are equal, no eigenvector is determined, but the correction still has
/// derivatives. The directions were fixed where the curvatures are apart.
#[test]
fn it_has_both_derivatives_where_two_curvatures_are_equal_2748() {
    for shared in [0.0, 0.3] {
        let problem = two_groups(shared, |i| i % 12 == 0);
        let case = format!("shared {shared}");
        let correction = check_both_derivatives(&case, &problem, [&[-3.0, -1.0], &[-1.0, -1.0]]);
        assert_eq!(correction.block_dim, 2, "both groups are skewed");
    }
}

/// Rare events; counts on a surface, where several directions are integrated and each depends
/// on the others; and an inverse Gaussian response, where a direction ends at the point at which
/// a mean leaves its range, and that point moves with `ρ`.
#[test]
fn it_has_both_derivatives_at_the_optimum_of_a_fit() {
    let any: fn(&QuadratureMarginalAudit) -> bool = |_| true;
    let several: fn(&QuadratureMarginalAudit) -> bool = |c| c.axis_orders.len() >= 2;
    let with_an_end: fn(&QuadratureMarginalAudit) -> bool = |c| c.truncated_pieces.contains(&true);
    let waves = load("pygam_outer_certify/inverse_gaussian_n100.csv");
    for (formula, data, family, expected) in [
        ("y ~ factor(student) + s(debt) + s(income)", defaults(1), "binomial", any),
        ("y ~ te(x, z, k=7)", waves_of_counts(), "poisson", several),
        ("y ~ s(x0)", waves, "inverse-gaussian", with_an_end),
    ] {
        let problem = Problem::from_formula(formula, &data, family);
        let optimum = problem.fit_from(None).log_lambdas;
        let correction = check_both_derivatives(formula, &problem, [&optimum, &optimum]);
        assert!(expected(&correction), "`{formula}` has another correction: {correction:?}");
    }
}

/// The curvature `Σ p(1 − p) + λ` at the mode of twelve answers with `events` yes and one
/// coefficient under the ridge `λ = exp(rho)`.
fn group_curvature(events: f64, rho: f64) -> f64 {
    let [mut low, mut high] = [-30.0_f64, 30.0];
    for _ in 0..200 {
        let beta = 0.5 * (low + high);
        let score = 12.0 / (1.0 + (-beta).exp()) - events + rho.exp() * beta;
        if score > 0.0 { high = beta } else { low = beta }
    }
    let p = 1.0 / (1.0 + (-low).exp());
    12.0 * p * (1.0 - p) + rho.exp()
}

/// The correction once followed a direction by the rank of its curvature. Where two
/// curvatures cross, the rank names another direction, and the criterion stepped by the
/// difference of their corrections. A search then certified a point on a slope of 0.52.
///
/// One yes in twelve answers and five in twelve. The first ridge grows until the first group
/// is the stiffer one. Over every piece of that path the criterion changes by its length times
/// the mean of the slopes at its ends, up to the cube of the length. With a shared coefficient
/// the curvatures pass each other without being equal.
#[test]
fn it_has_no_step_where_two_directions_swap_places_2748() {
    const STEP: f64 = 0.05;
    let (start, end) = (-3.0, 3.0);
    let other = group_curvature(5.0, -1.0);
    assert!(group_curvature(1.0, start) < other && other < group_curvature(1.0, end));
    for shared in [0.0, 1e-3, 0.3] {
        let problem = two_groups(shared, |i| i == 0 || i >= 19);
        let (_, correction) = problem.audited_cost(&[start, -1.0]);
        assert!(correction.is_some(), "the first group is skewed at the start");
        problem.on_one_criterion(&[start, -1.0], |criterion| {
            let at = |k: usize| {
                let rho = Array1::from(vec![start + STEP * k as f64, -1.0]);
                let value = criterion.cost(&rho).expect("outer criterion");
                (value, criterion.gradient(&rho).expect("outer gradient")[0])
            };
            let (mut value, mut slope) = at(0);
            for k in 1..=((end - start) / STEP).round() as usize {
                let (next, next_slope) = at(k);
                let expected = 0.5 * STEP * (slope + next_slope);
                let step = next - value - expected;
                assert!(
                    step.abs() < 5e-5,
                    "shared {shared}, rho {:.2}: {step:.2e} more than the slopes give",
                    start + STEP * k as f64
                );
                (value, slope) = (next, next_slope);
            }
        });
    }
}

/// The same 60 rows twice, with coefficients of their own each time, so at equal `ρ`
/// every eigenvalue is double. The directions to integrate are not defined then, and
/// the criterion must say so and not leave the correction out.
#[test]
fn a_double_eigenvalue_is_refused_784() {
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let point = |i: usize| -1.0 + 2.0 * (i % 60) as f64 / 59.0;
    let once = Array1::from_shape_fn(60, |i| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let uniform = (state >> 11) as f64 / (1_u64 << 53) as f64;
        f64::from(uniform < 1.0 / (1.0 + (0.5 - 8.0 * point(i)).exp()))
    });
    let x = Array2::from_shape_fn((120, 8), |(i, j)| {
        if i / 60 == j / 4 { point(i).powi((j % 4) as i32) } else { 0.0 }
    });
    let y = Array1::from_shape_fn(120, |i| once[i % 60]);
    let ridge = |start| BlockwisePenalty::new(start..start + 4, Array2::eye(4));
    let (response, link) = (ResponseFamily::Binomial, StandardLink::Logit);
    let problem =
        Problem::new((x, y), vec![ridge(0), ridge(4)], &[0, 0], response, link).firth(false);

    let error = problem.cost(&[-2.0, -2.0]).expect_err("the eigenvalues are double");
    // The search steps back from such a point.
    assert!(error.is_trial_point_infeasible(), "{error}");
    assert!(error.failure_category() == FailureCategory::Convergence, "{error}");
    let EstimationError::BlockQuadratureCorrectionRefused {
        stage: BlockQuadratureCorrectionStage::EigenframeNearDegeneracy { gap, tolerance, .. },
    } = error
    else {
        panic!("refused for another reason: {error}");
    };
    assert!(gap <= tolerance, "a gap of {gap:e} is more than {tolerance:e}");

    let apart = problem.cost(&[-2.0, -1.0]).expect("these eigenvalues are apart");
    assert!(apart.is_finite());
}

/// `n` counts whose rate waves over `x` and, half as much, over `z`.
fn waving_counts(seed: u64, n: usize, mean: f64, amplitude: f64) -> EncodedDataset {
    let mut rng = StdRng::seed_from_u64(seed);
    let unit = Uniform::new(0.0, 1.0).expect("uniform");
    let [mut x, mut z, mut y] = [const { Vec::new() }; 3];
    for i in 0..n {
        x.push(unit.sample(&mut rng));
        z.push(unit.sample(&mut rng));
        let wave = (2.0 * PI * x[i]).sin() + 0.5 * (PI * z[i]).cos();
        let rate = (mean.ln() + amplitude * wave).exp();
        y.push(Poisson::new(rate).expect("a rate").sample(&mut rng));
    }
    dataset(&[("x", &x), ("z", &z), ("y", &y)])
}

/// Four groups of five yes or no answers. Two groups say yes only, so the likelihood of
/// their variance is far from its Laplace approximation.
fn four_groups() -> EncodedDataset {
    let x = [
        0.451, 0.072, 0.882, 0.978, 0.040, 0.633, 0.375, 0.810, 0.005, 0.974, 0.188, 0.662, 0.934,
        0.349, 0.476, 0.954, 0.406, 0.666, 0.365, 0.413,
    ];
    let y = [
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0,
        1.0, 1.0,
    ];
    let group = (0..20).map(|i| format!("g{}", i / 5)).collect();
    table(&[("x", numbers(&x)), ("g", group), ("y", numbers(&y))])
}

/// Whether to correct was once decided where the search first met a skewed posterior, so
/// two starts could optimize two criteria. It is decided at the optimum without it. All
/// three models are skewed at the start -6. At the optimum the first one is not, and the
/// other two are corrected.
#[test]
fn its_admission_does_not_depend_on_the_start_1082() {
    for (data, family, formula, corrected) in [
        (waving_counts(7, 160, 0.7, 1.0), "poisson", "y ~ s(x, k=8) + s(z, k=8)", false),
        (waving_counts(1, 120, 0.6, 1.2), "poisson", "y ~ s(x, k=10)", true),
        (four_groups(), "binomial", "y ~ x + group(g)", true),
    ] {
        let resolution = 0.5 / data.values.nrows() as f64;
        let problem = Problem::from_formula(formula, &data, family).firth(false);
        let (_, correction) = problem.audited_cost(&problem.everywhere(-6.0));
        assert!(correction.is_some(), "`{formula}` is not skewed at the start -6");
        let [low, high] = [-6.0, 3.0].map(|start| problem.fit_from(Some(start)));
        let rule = |fit: &Optimum| {
            fit.correction.as_ref().map(|c| (c.axis_orders.clone(), c.block_dim))
        };
        assert_eq!(rule(&high).is_some(), corrected, "`{formula}` from 3: {:?}", rule(&high));
        assert_eq!(rule(&low), rule(&high), "`{formula}`: the starts decide differently");
        // A certified optimum is within the resolution of the minimum, and each value is
        // known to the resolution as well.
        let gap = (low.criterion - high.criterion).abs();
        eprintln!("`{formula}`: {gap:.2e} apart, {:?} {:?}", low.log_lambdas, high.log_lambdas);
        assert!(
            gap <= 3.0 * resolution,
            "`{formula}`: the starts end at {:?} and {:?}, {gap:e} apart",
            low.log_lambdas,
            high.log_lambdas
        );
        let there = problem.cost(&high.log_lambdas).expect("the criterion at the optimum");
        assert!(
            (there - high.criterion).abs() <= resolution,
            "`{formula}`: published {}, but the criterion there is {there}",
            high.criterion
        );
    }
}
