//! The integrals over skewed directions in the outer criterion (#784). Laplace's criterion takes
//! the posterior as normal, and with few cases it isn't.
//!
//! The criterion has to follow the exact marginal likelihood, its gradient and its Hessian have to
//! be the derivatives of it, it may have no step in the strengths, and whether a fit has the
//! integrals must not depend on the way the search came.

use super::fits_certify::{defaults, load};
use crate::common::outer_criterion::{Optimum, Problem};
use crate::common::{dataset, numbers, table};
use gam::data::EncodedDataset;
use gam::estimate::outer_eval_capture::{
    SkewnessAudit, enable_rho_outer_audit, take_rho_outer_audit,
};
use gam::smooth::BlockwisePenalty;
use gam::types::{ResponseFamily, StandardLink};
use gam_problem::estimation_error::EstimationError;
use ndarray::{Array1, Array2};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Poisson, Uniform};
use std::f64::consts::PI;

fn yes_or_no(x: Array2<f64>, y: Array1<f64>, penalties: Vec<BlockwisePenalty>) -> Problem {
    let nullspace_dims = vec![0; penalties.len()];
    Problem::new((x, y), penalties, &nullspace_dims, ResponseFamily::Binomial, StandardLink::Logit)
}

fn ridge(columns: std::ops::Range<usize>) -> BlockwisePenalty {
    let size = columns.len();
    BlockwisePenalty::new(columns, Array2::eye(size))
}

/// One success in 40 trials, and a ridge on their one coefficient.
fn one_success() -> Problem {
    let y = Array1::from_shape_fn(40, |i| f64::from(i == 0));
    yes_or_no(Array2::ones((40, 1)), y, vec![ridge(0..1)])
}

/// Two groups of 24 answers with a coefficient and a ridge each. The rows of the first group have
/// `shared` times the second coefficient too.
fn two_groups(shared: f64, yes: impl Fn(usize) -> bool) -> Problem {
    let x = Array2::from_shape_fn((48, 2), |(i, j)| match (i / 24, j) {
        (0, 0) | (1, 1) => 1.0,
        (0, _) => shared,
        _ => 0.0,
    });
    let y = Array1::from_shape_fn(48, |i| f64::from(yes(i)));
    yes_or_no(x, y, vec![ridge(0..1), ridge(1..2)])
}

/// How many of the eight answers of each group are yes: seven of 80.
const YES: [usize; 10] = [0, 0, 0, 0, 0, 1, 1, 2, 0, 3];

/// The ten groups of [`YES`] with an intercept, and one ridge for each range of groups.
fn ten_groups(ridges: &[std::ops::Range<usize>]) -> Problem {
    let x = Array2::from_shape_fn((80, 11), |(i, j)| f64::from(j == 0 || j == i / 8 + 1));
    let y = Array1::from_shape_fn(80, |i| f64::from(i % 8 < YES[i / 8]));
    yes_or_no(x, y, ridges.iter().map(|groups| ridge(groups.start + 1..groups.end + 1)).collect())
}

/// `ln E[exp(k·η − n·ln(1 + exp η))]` for `η = shift + β`, `β ~ N(0, exp(−rho))`: `k` yes of `n`.
/// The trapezoid rule is exact to rounding for this integrand.
fn log_evidence(k: usize, n: usize, shift: f64, rho: f64) -> f64 {
    let density = |z: f64| {
        let eta = shift + z * (-0.5 * rho).exp();
        let softplus = eta.max(0.0) + (-eta.abs()).exp().ln_1p();
        (-0.5 * z * z + k as f64 * eta - n as f64 * softplus).exp()
    };
    let sum: f64 = (-1280..=1280).map(|i| density(f64::from(i) / 128.0)).sum();
    (sum / (128.0 * (2.0 * PI).sqrt())).ln()
}

/// What `evaluate` gives, and the integrals in it.
#[track_caller]
fn corrected<T>(evaluate: impl FnOnce() -> Result<T, EstimationError>) -> (T, SkewnessAudit) {
    enable_rho_outer_audit();
    let value = evaluate().expect("the criterion");
    let audit = take_rho_outer_audit().expect("the evaluation ran on this thread");
    (value, audit.skewness.expect("the criterion has integrals here"))
}

/// The spread of the criterion about `exact` over `rhos`, with the integrals and without them, and
/// the largest error that the integrals claim. A constant between the two is no error.
fn spreads(
    problem: &Problem,
    chosen_at: f64,
    rhos: &[f64],
    exact: impl Fn(f64) -> f64,
) -> [f64; 3] {
    let (mut with, mut without, mut claimed) = (Vec::new(), Vec::new(), 0.0_f64);
    problem.on_one_criterion(&[chosen_at], |criterion| {
        for &rho in rhos {
            let (cost, integrals) = corrected(|| criterion.cost(&Array1::from(vec![rho])));
            with.push(cost - exact(rho));
            without.push(cost - integrals.value - exact(rho));
            claimed = claimed.max(integrals.error);
        }
    });
    eprintln!("about the exact integral: {with:.4?}, Laplace: {without:.4?}, claimed {claimed:.1e}");
    let spread = |errors: &[f64]| {
        errors.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b))
            - errors.iter().fold(f64::INFINITY, |a, &b| a.min(b))
    };
    [spread(&with), spread(&without), claimed]
}

/// With one coefficient the integral along it is the whole marginal likelihood.
#[test]
fn it_is_the_marginal_likelihood_of_one_coefficient_2623() {
    let rhos: Vec<f64> = (-14..=2).map(|half| 0.5 * f64::from(half)).collect();
    let exact = |rho| -log_evidence(1, 40, 0.0, rho);
    let [with, without, claimed] = spreads(&one_success(), -2.0, &rhos, exact);
    assert!(with <= 2.0 * claimed + 1e-9, "{with:e} off, and {claimed:e} claimed");
    assert!(claimed < 1e-4 && with < 1e-3 * without, "{with:e} against Laplace's {without:e}");
}

/// Ten groups with seven cases in all, against the nested integrals over the intercept and each
/// group. Laplace's criterion is off by more than the likelihood ratio that tells two strengths
/// apart. The coefficients left to follow once stood still at the mode, and most of that stayed.
#[test]
fn it_follows_the_exact_marginal_likelihood_of_ten_groups_2748() {
    let exact = |rho: f64| {
        let terms: Vec<f64> = (-160..=80)
            .map(|i| {
                let intercept = 0.1 * f64::from(i);
                YES.iter().map(|&k| log_evidence(k, 8, intercept, rho)).sum()
            })
            .collect();
        let highest = terms.iter().fold(f64::NEG_INFINITY, |a: f64, &b| a.max(b));
        -highest - (0.1 * terms.iter().map(|term| (term - highest).exp()).sum::<f64>()).ln()
    };
    let rhos: Vec<f64> = (-4..=6).map(f64::from).collect();
    let [with, without, _] = spreads(&ten_groups(&[0..10]), 0.0, &rhos, exact);
    assert!(with < 0.1 && with < 0.15 * without, "{with:.3} against Laplace's {without:.3}");
}

/// Both derivatives at `rho` against central differences, on a criterion that chose its directions
/// at `first`.
#[track_caller]
fn check_both_derivatives(
    case: &str,
    problem: &Problem,
    [first, rho]: [&[f64]; 2],
) -> SkewnessAudit {
    const STEP: f64 = 1e-3;
    const TOLERANCE: f64 = 1e-4;
    let there = Array1::from(rho.to_vec());
    problem.on_one_criterion(first, |criterion| {
        let (gradient, integrals) = corrected(|| criterion.gradient(&there));
        let (hessian, _) = corrected(|| criterion.hessian(&there));
        assert_eq!(hessian.dim(), (rho.len(), rho.len()));
        for k in 0..rho.len() {
            let [above, below] = [STEP, -STEP].map(|by| {
                let mut moved = there.clone();
                moved[k] += by;
                let (cost, _) = corrected(|| criterion.cost(&moved));
                (cost, corrected(|| criterion.gradient(&moved)).0)
            });
            let slope = (above.0 - below.0) / (2.0 * STEP);
            eprintln!("{case} at {rho:?}: gradient {k} {:.7}, difference {slope:.7}", gradient[k]);
            assert!(
                (gradient[k] - slope).abs() <= TOLERANCE,
                "{case} at {rho:?}: the gradient {k} is {:e}, the difference {slope:e}",
                gradient[k]
            );
            for i in 0..rho.len() {
                let bend = (above.1[i] - below.1[i]) / (2.0 * STEP);
                assert!(
                    (hessian[[i, k]] - bend).abs() <= TOLERANCE,
                    "{case} at {rho:?}: the Hessian {i}, {k} is {:e}, the difference {bend:e}",
                    hessian[[i, k]]
                );
            }
        }
        integrals
    })
}

/// A search with the Hessian, and the covariance corrected for the smoothing parameters, need the
/// second derivatives too. Where two curvatures are equal no eigenvector is determined, and the
/// criterion has derivatives there all the same.
#[test]
fn it_has_both_derivatives_2748() {
    for rho in [-5.0, -1.0] {
        check_both_derivatives("one success", &one_success(), [&[rho], &[rho]]);
    }
    for shared in [0.0, 0.3] {
        let problem = two_groups(shared, |i| i % 24 == 0);
        let case = format!("shared {shared}");
        let found = check_both_derivatives(&case, &problem, [&[-3.0, -1.0], &[-1.0, -1.0]]);
        assert_eq!(found.directions, 2, "both groups are skewed");
    }
    let found =
        check_both_derivatives("ten groups", &ten_groups(&[0..6, 6..10]), [&[0.0, 0.0], &[1.0, -1.5]]);
    assert!(found.directions >= 5, "{found:?}");
}

/// Few cases on two smooths and a factor, as a fit meets them.
#[test]
fn it_has_both_derivatives_at_the_optimum_of_a_fit() {
    let formula = "y ~ factor(student) + s(debt) + s(income)";
    let problem = Problem::from_formula(formula, &defaults(1), "binomial");
    let optimum = problem.fit_from(None).log_lambdas;
    check_both_derivatives(formula, &problem, [&optimum, &optimum]);
}

/// Along a line the mean of an inverse Gaussian response leaves its range, and the integral ends
/// there. The gradient was once a multiple of the slope of the values here.
#[test]
fn the_gradient_of_an_inverse_gaussian_fit_is_its_slope_2748() {
    let data = load("pygam_outer_certify/inverse_gaussian_n100.csv");
    let problem = Problem::from_formula("y ~ s(x0)", &data, "inverse-gaussian");
    let rho = [7.938, 8.466];
    eprintln!("inverse Gaussian: {:?}", problem.audited_cost(&rho));
    problem.check("inverse Gaussian", &[&rho], 1e-4, 1e-4);
}

/// The curvature `Σ p(1 − p) + λ` at the mode of 24 answers with `events` yes and one coefficient
/// under the ridge `λ = exp(rho)`.
fn group_curvature(events: f64, rho: f64) -> f64 {
    let [mut low, mut high] = [-30.0_f64, 30.0];
    for _ in 0..200 {
        let beta = 0.5 * (low + high);
        let score = 24.0 / (1.0 + (-beta).exp()) - events + rho.exp() * beta;
        if score > 0.0 { high = beta } else { low = beta }
    }
    let p = 1.0 / (1.0 + (-low).exp());
    24.0 * p * (1.0 - p) + rho.exp()
}

/// The criterion once followed a direction by the rank of its curvature. Where two curvatures
/// cross, the rank names another direction, and the criterion stepped by the difference of their
/// integrals. A search then certified a point on a slope of 0.52.
///
/// One yes in 24 answers and ten in 24. The first ridge grows until the first group is the stiffer
/// one. Over every piece of that path the criterion changes by its length times the mean of the
/// slopes at its ends, up to the cube of the length. With a shared coefficient the curvatures pass
/// each other without being equal.
#[test]
fn it_has_no_step_where_two_directions_swap_places_2748() {
    const STEP: f64 = 0.05;
    let (start, end) = (-3.0, 3.0);
    let other = group_curvature(10.0, -1.0);
    assert!(group_curvature(1.0, start) < other && other < group_curvature(1.0, end));
    for shared in [0.0, 1e-3, 0.3] {
        let problem = two_groups(shared, |i| i == 0 || i >= 38);
        problem.on_one_criterion(&[start, -1.0], |criterion| {
            let at = |k: usize| {
                let rho = Array1::from(vec![start + STEP * k as f64, -1.0]);
                let (value, _) = corrected(|| criterion.cost(&rho));
                (value, criterion.gradient(&rho).expect("outer gradient")[0])
            };
            let (mut value, mut slope) = at(0);
            for k in 1..=((end - start) / STEP).round() as usize {
                let (next, next_slope) = at(k);
                let step = next - value - 0.5 * STEP * (slope + next_slope);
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

/// Four groups of five yes or no answers. Two groups say yes only.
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

/// The directions were once chosen where the search first met a skewed posterior, so two starts
/// could optimize two criteria. They are chosen at the optimum of Laplace's criterion. At the start
/// -6 the counts are skewed along more directions than there.
#[test]
fn its_directions_do_not_depend_on_the_start_1082() {
    for (data, family, formula, more_at_start) in [
        (waving_counts(7, 160, 0.7, 1.0), "poisson", "y ~ s(x, k=8) + s(z, k=8)", true),
        (four_groups(), "binomial", "y ~ x + group(g)", false),
    ] {
        let resolution = 0.5 / data.values.nrows() as f64;
        let problem = Problem::from_formula(formula, &data, family).firth(false);
        let (_, at_start) = problem.audited_cost(&problem.everywhere(-6.0));
        eprintln!("`{formula}` at the start -6: {at_start:?}");
        let at_start = at_start.map(|found| found.directions);
        assert!(at_start.is_some(), "`{formula}` is not skewed at the start -6");
        let [low, high] = [-6.0, 3.0].map(|start| problem.fit_from(Some(start)));
        let directions = |fit: &Optimum| fit.correction.as_ref().map(|found| found.directions);
        assert!(directions(&high).is_some(), "`{formula}` is not skewed at the optimum");
        assert!(
            !more_at_start || at_start > directions(&high),
            "`{formula}`: {at_start:?} directions at the start, {:?} at the optimum",
            directions(&high)
        );
        assert_eq!(directions(&low), directions(&high), "`{formula}`: the starts choose differently");
        // A certified optimum is within the resolution of the minimum, and each value is known to
        // the resolution as well.
        let gap = (low.criterion - high.criterion).abs();
        eprintln!("`{formula}`: {gap:.2e} apart, {:?} {:?}", low.log_lambdas, high.log_lambdas);
        assert!(
            gap <= 3.0 * resolution,
            "`{formula}`: the starts end at {:?} and {:?}, {gap:e} apart",
            low.log_lambdas,
            high.log_lambdas
        );
    }
}
