//! The analytic `ρ` gradient of the outer criterion against a central difference
//! of the criterion.
//!
//! Different code assembles the value and the gradient, and they have drifted
//! apart before (#752, #748, #808, #1255). A fit still returns an answer then, at
//! the wrong smoothing parameter. Each drift was in a regime that a plain fit does
//! not visit, so there is a case here for every response family, for null spaces,
//! for penalties that share a range, for near-equal eigenvalues, for a weak
//! penalty tail, for a huge `λ` and for the Firth term.

use gam::estimate::{ExternalOptimOptions, evaluate_externalcost, evaluate_externalgradient};
use gam::mixture_link::state_from_sasspec;
use gam::smooth::BlockwisePenalty;
use gam::test_support::coefficient_difference_penalty;
use gam::types::{InverseLink, LikelihoodSpec, ResponseFamily, SasLinkSpec, StandardLink};
use ndarray::{Array1, Array2, Axis, array};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::f64::consts::PI;
use std::ops::Range;

const STEP: f64 = 1e-5;

struct Problem {
    x: Array2<f64>,
    y: Array1<f64>,
    penalties: Vec<BlockwisePenalty>,
    options: ExternalOptimOptions,
}

impl Problem {
    /// The inner tolerance is tight because the difference is only meaningful
    /// between converged modes.
    fn new(
        (x, y): (Array2<f64>, Array1<f64>),
        penalties: Vec<BlockwisePenalty>,
        nullspace_dims: &[usize],
        response: ResponseFamily,
        link: StandardLink,
    ) -> Self {
        let options = ExternalOptimOptions {
            latent_cloglog: None,
            mixture_link: None,
            optimize_mixture: false,
            sas_link: None,
            optimize_sas: false,
            family: LikelihoodSpec::new(response, InverseLink::Standard(link)),
            compute_inference: true,
            skip_rho_posterior_inference: false,
            max_iter: 600,
            tol: 1e-12,
            nullspace_dims: nullspace_dims.to_vec(),
            linear_constraints: None,
            firth_bias_reduction: None,
            rho_prior: Default::default(),
            persistent_warm_start_store: None,
        };
        Self { x, y, penalties, options }
    }

    fn firth(mut self, on: bool) -> Self {
        self.options.firth_bias_reduction = Some(on);
        self
    }

    fn cost(&self, rho: &Array1<f64>) -> f64 {
        let (ones, zeros) = (Array1::ones(self.y.len()), Array1::zeros(self.y.len()));
        let x = self.x.clone();
        let options = &self.options;
        evaluate_externalcost(
            self.y.view(), ones.view(), x, zeros.view(), &self.penalties, options, rho,
        )
        .expect("outer criterion")
    }

    fn gradient(&self, rho: &Array1<f64>) -> Array1<f64> {
        let (ones, zeros) = (Array1::ones(self.y.len()), Array1::zeros(self.y.len()));
        let x = self.x.clone();
        let options = &self.options;
        evaluate_externalgradient(
            self.y.view(), ones.view(), x, zeros.view(), &self.penalties, options, rho,
        )
        .expect("outer gradient")
    }

    /// Every entry must agree within `tolerance`, relative to its size or to 1e-3
    /// if it is smaller. A lost term or a wrong sign is an error of order one.
    fn check(&self, case: &str, points: &[&[f64]], step: f64, tolerance: f64) {
        let mut failures = Vec::new();
        for &point in points {
            let rho = Array1::from(point.to_vec());
            let analytic = self.gradient(&rho);
            assert_eq!(analytic.len(), rho.len());
            for (k, &exact) in analytic.iter().enumerate() {
                let at = |offset: f64| {
                    let mut moved = rho.clone();
                    moved[k] += offset;
                    self.cost(&moved)
                };
                let numeric = (at(step) - at(-step)) / (2.0 * step);
                let error = (exact - numeric).abs() / exact.abs().max(numeric.abs()).max(1e-3);
                eprintln!("{case} rho={point:?} [{k}]: {exact:.8e} error {error:.1e}");
                if !(error < tolerance) {
                    failures.push(format!(
                        "rho={point:?} entry {k}: analytic {exact:.8e}, difference {numeric:.8e}, \
                         error {error:.1e}"
                    ));
                }
            }
        }
        assert!(
            failures.is_empty(),
            "{case}: not the derivative of the criterion within {tolerance:.0e}\n{}",
            failures.join("\n")
        );
    }
}

/// An identity penalty on `columns` of a `p`-column design.
fn ridge(p: usize, columns: Range<usize>) -> BlockwisePenalty {
    let diagonal = Array1::from_shape_fn(p, |j| f64::from(columns.contains(&j)));
    BlockwisePenalty::new(0..p, Array2::from_diag(&diagonal))
}

/// Second-difference penalties on consecutive blocks of `k` columns after the
/// intercept. Each has a null space of dimension 2.
fn bending(k: usize, blocks: usize) -> Vec<BlockwisePenalty> {
    (0..blocks)
        .map(|b| {
            let start = 1 + b * k;
            BlockwisePenalty::new(start..start + k, coefficient_difference_penalty(k, 2))
        })
        .collect()
}

type Respond = fn(f64, &mut StdRng) -> f64;

fn noisy(eta: f64, rng: &mut StdRng) -> f64 {
    eta + rng.random_range(-0.5..0.5)
}

fn logistic(eta: f64) -> f64 {
    1.0 / (1.0 + (-eta).exp())
}

fn coin(eta: f64, rng: &mut StdRng) -> f64 {
    f64::from(rng.random::<f64>() < logistic(eta))
}

fn positive(eta: f64, rng: &mut StdRng) -> f64 {
    eta.exp() * (1.0 + 0.2 * rng.random_range(-1.0..1.0))
}

fn count(eta: f64, rng: &mut StdRng) -> f64 {
    positive(eta, rng).round()
}

fn share(eta: f64, rng: &mut StdRng) -> f64 {
    (logistic(eta) + 0.1 * rng.random_range(-1.0..1.0)).clamp(1e-3, 1.0 - 1e-3)
}

/// An intercept and `p - 1` uniform columns.
fn uniform_columns(
    seed: u64,
    (n, p): (usize, usize),
    intercept: f64,
    respond: Respond,
) -> (Array2<f64>, Array1<f64>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let draw = |(_, j): (usize, usize)| if j == 0 { 1.0 } else { rng.random_range(-1.0..1.0) };
    let x = Array2::from_shape_fn((n, p), draw);
    let slope = |j: usize| if j == 0 { intercept } else { 0.25 / (j as f64).sqrt() };
    let eta = x.dot(&Array1::from_shape_fn(p, slope));
    let y = eta.mapv(|eta| respond(eta, &mut rng));
    (x, y)
}

#[test]
fn every_response_family_matches_at_moderate_smoothing() {
    let negative_binomial = ResponseFamily::NegativeBinomial { theta: 3.0, theta_fixed: true };
    let cases: [(u64, ResponseFamily, StandardLink, f64, Respond); 7] = [
        (101, ResponseFamily::Gaussian, StandardLink::Identity, 0.4, noisy),
        (202, ResponseFamily::Binomial, StandardLink::Logit, -0.1, coin),
        (303, ResponseFamily::Poisson, StandardLink::Log, 0.6, count),
        (404, ResponseFamily::Gamma, StandardLink::Log, 0.4, positive),
        (505, ResponseFamily::Tweedie { p: 1.5 }, StandardLink::Log, 0.5, positive),
        (606, negative_binomial, StandardLink::Log, 0.5, count),
        (707, ResponseFamily::Beta { phi: 8.0 }, StandardLink::Logit, 0.2, share),
    ];
    for (seed, response, link, intercept, respond) in cases {
        let case = format!("{response:?} {link:?}");
        let data = uniform_columns(seed, (180, 7), intercept, respond);
        Problem::new(data, vec![ridge(7, 1..7)], &[1], response, link).check(
            &case,
            &[&[-0.4], &[0.1], &[0.8], &[1.4]],
            STEP,
            1e-4,
        );
    }
}

#[test]
fn logit_matches_up_to_a_huge_lambda() {
    let data = uniform_columns(31, (100, 8), -0.1, coin);
    Problem::new(data, vec![ridge(8, 1..8)], &[1], ResponseFamily::Binomial, StandardLink::Logit)
        .check("logit", &[&[2.0], &[4.0], &[6.0], &[8.0], &[10.0], &[12.0]], STEP, 2e-3);
}

/// Two ridges on the same columns have a joint rank below the sum of their ranks.
#[test]
fn penalties_on_shared_columns_match() {
    let n = 60;
    let x = Array2::from_shape_fn((n, 5), |(i, j)| {
        let t = i as f64 / (n - 1) as f64;
        [1.0, t, t * t, (2.0 * PI * t).sin(), (4.0 * PI * t).cos()][j]
    });
    let binary = Array1::from_shape_fn(n, |i| f64::from(i % 3 == 0));
    let single = || vec![ridge(5, 1..5)];
    let shared = || vec![ridge(5, 1..5), ridge(5, 3..5)];
    let disjoint = || vec![ridge(5, 1..3), ridge(5, 3..5)];
    for link in [StandardLink::Logit, StandardLink::Probit] {
        let problem = |penalties, nullspace_dims: &[usize]| {
            let data = (x.clone(), binary.clone());
            Problem::new(data, penalties, nullspace_dims, ResponseFamily::Binomial, link)
        };
        problem(single(), &[1]).check(&format!("{link:?} single"), &[&[2.0]], STEP, 1e-3);
        let points: &[&[f64]] = &[&[2.0, -1.0]];
        problem(shared(), &[1, 0]).check(&format!("{link:?} shared"), points, STEP, 1e-3);
        problem(disjoint(), &[1, 0]).check(&format!("{link:?} disjoint"), points, STEP, 1e-3);
    }
    let y = Array1::from_shape_fn(n, |i| {
        0.5 + 0.3 * x[[i, 1]] + 0.1 * x[[i, 3]] + 0.05 * (0.1 * i as f64).sin()
    });
    let (response, link) = (ResponseFamily::Gaussian, StandardLink::Identity);
    Problem::new((x.clone(), y), shared(), &[1, 0], response, link).check(
        "Gaussian shared",
        &[&[1.5, 0.8]],
        STEP,
        1e-3,
    );
}

/// Penalties with null spaces, on powers of one covariate per block.
#[test]
fn rank_deficient_penalties_match_at_random_points() {
    let (n, k) = (180, 6);
    for blocks in 1..=3 {
        let mut rng = StdRng::seed_from_u64(10_000 + blocks as u64);
        let z = Array2::from_shape_fn((n, blocks), |_| rng.random_range(-1.0..1.0));
        let x = Array2::from_shape_fn((n, 1 + blocks * k), |(i, j)| match j {
            0 => 1.0,
            _ => f64::powi(z[[i, (j - 1) / k]], ((j - 1) % k) as i32 + 1),
        });
        let slope = |j: usize| 0.2 / (j.max(1) as f64).sqrt();
        let y = x.dot(&Array1::from_shape_fn(x.ncols(), slope)).mapv(|eta| noisy(eta, &mut rng));
        let points: Vec<Vec<f64>> =
            (0..8).map(|_| (0..blocks).map(|_| rng.random_range(-2.5..2.5)).collect()).collect();
        let points: Vec<&[f64]> = points.iter().map(Vec::as_slice).collect();
        let (response, link) = (ResponseFamily::Gaussian, StandardLink::Identity);
        let problem = Problem::new((x, y), bending(k, blocks), &vec![2; blocks], response, link);
        problem.check(&format!("{blocks} blocks"), &points, STEP, 1e-4);
    }
}

/// Two blocks of powers of `z` that differ by 1e-3. At near-equal `ρ` the
/// penalized Hessian has a near-degenerate pair of eigenvalues, where derivatives
/// of matrix functions change form.
fn twin_blocks(n: usize, respond: impl Fn(usize, f64) -> f64) -> (Array2<f64>, Array1<f64>) {
    let z = |i: usize| -1.0 + 2.0 * i as f64 / (n - 1) as f64;
    let x = Array2::from_shape_fn((n, 13), |(i, j)| match j {
        0 => 1.0,
        1..=6 => z(i).powi(j as i32),
        _ => z(i).powi(j as i32 - 6) + 1e-3 * ((i + j - 7) as f64).sin(),
    });
    (x, Array1::from_shape_fn(n, |i| respond(i, z(i))))
}

#[test]
fn near_equal_eigenvalues_match() {
    let data = twin_blocks(96, |_, z| 0.4 + (PI * z).sin() + 0.05 * (7.0 * z).cos());
    let (response, link) = (ResponseFamily::Gaussian, StandardLink::Identity);
    let points: &[&[f64]] = &[&[0.15, 0.1501], &[0.3, 0.3], &[0.5, 0.5005], &[-0.2, -0.2]];
    Problem::new(data, bending(6, 2), &[2, 2], response, link).check("twins", points, STEP, 1e-5);

    // Probabilities in [0.2, 0.8] against a golden-ratio sequence, so the classes
    // overlap and the mode is interior. The inner solve leaves about 1e-8 of noise
    // on the criterion, which needs the wider step (#1255).
    let golden = 2.0 / (1.0 + 5.0_f64.sqrt());
    let data = twin_blocks(240, |i, z| {
        let probability = 0.5 + 0.3 * (PI * z).sin() * z.cos();
        f64::from((0.5 + i as f64 * golden).fract() < probability)
    });
    let (response, link) = (ResponseFamily::Binomial, StandardLink::Probit);
    Problem::new(data, bending(6, 2), &[2, 2], response, link).check(
        "probit twins",
        &[&[0.6, 0.65]],
        1e-3,
        2e-3,
    );
}

/// Ten decades of penalty eigenvalues, all above the rank cut `10 ε` (#4057).
const WEAK_TAIL: [f64; 10] = [1.0, 5e-5, 1e-6, 8e-8, 2e-8, 5e-9, 3e-9, 2e-9, 5e-10, 5e-11];

/// A penalty with a weak tail that shares its range with a second penalty.
///
/// The columns are scaled for a likelihood curvature near 0.8 per direction. At
/// `λ = e^19.5` the weakest direction still has a penalty curvature of 0.015, so a
/// gradient that drops it is visibly wrong. In one survival fit of this shape the
/// gradient was -0.015 where the difference was 0.317.
#[test]
fn weak_tail_sharing_a_range_matches() {
    let k = WEAK_TAIL.len();
    let mut rng = StdRng::seed_from_u64(29);
    let draw = |(_, j): (usize, usize)| if j == 0 { 1.0 } else { rng.random_range(-0.2..0.2) };
    let x = Array2::from_shape_fn((60, 1 + k), draw);
    let slope = |j: usize| if j == 0 { 0.3 } else { 0.5 / (j as f64).sqrt() };
    let eta = x.dot(&Array1::from_shape_fn(1 + k, slope));
    let y = eta.mapv(|eta| eta + rng.random_range(-0.3..0.3));

    // A random orthonormal basis, by Gram-Schmidt.
    let mut basis = Array2::<f64>::zeros((k, k));
    for j in 0..k {
        let mut column = Array1::from_shape_fn(k, |_| rng.random_range(-1.0..1.0));
        for previous in basis.columns().into_iter().take(j) {
            let along = column.dot(&previous);
            column.scaled_add(-along, &previous);
        }
        column /= column.dot(&column).sqrt();
        basis.column_mut(j).assign(&column);
    }
    let tail = (&basis * &Array1::from(WEAK_TAIL.to_vec())).dot(&basis.t());
    // Rank 2, mixing the weakest directions with the strongest.
    let mixed = [
        &basis.column(k - 2) + &basis.column(0),
        &basis.column(k - 1) - &basis.column(1),
    ]
    .map(|v| v.insert_axis(Axis(1)) * std::f64::consts::FRAC_1_SQRT_2);
    let mix = mixed[0].dot(&mixed[0].t()) + mixed[1].dot(&mixed[1].t());

    let penalties =
        vec![BlockwisePenalty::new(1..1 + k, tail), BlockwisePenalty::new(1..1 + k, mix)];
    let (response, link) = (ResponseFamily::Gaussian, StandardLink::Identity);
    Problem::new((x, y), penalties, &[0, 8], response, link).check(
        "weak tail",
        &[&[19.5, 0.0]],
        STEP,
        1e-3,
    );
}

/// The Jeffreys term has its own `ρ` derivative, which depends on the link.
#[test]
fn firth_term_matches() {
    let binomial = ResponseFamily::Binomial;
    for link in [StandardLink::Logit, StandardLink::Probit, StandardLink::CLogLog] {
        let data = uniform_columns(212, (160, 7), -0.1, coin);
        Problem::new(data, vec![ridge(7, 1..7)], &[1], binomial.clone(), link).firth(true).check(
            &format!("Firth {link:?}"),
            &[&[-0.3], &[0.4], &[1.1]],
            STEP,
            3e-3,
        );
    }
    // Three rows: overlapping classes without the term, separated ones with it.
    let overlapping = (array![[1.0, -0.3], [1.0, 0.6], [1.0, 1.2]], array![0.0, 1.0, 0.0]);
    let separated = (array![[1.0, -6.0], [1.0, 0.2], [1.0, 5.8]], array![0.0, 0.0, 1.0]);
    for (data, firth) in [(overlapping, false), (separated, true)] {
        Problem::new(data, vec![ridge(2, 0..2)], &[0], binomial.clone(), StandardLink::Logit)
            .firth(firth)
            .check(
                &format!("three rows, Firth {firth}"),
                &[&[-0.6], &[-0.3], &[0.0], &[0.3], &[0.6]],
                1e-4,
                1e-4,
            );
    }
}

#[test]
fn sas_link_state_reaches_the_criterion() {
    let cost = |initial_epsilon: f64, initial_log_delta: f64| {
        let data = uniform_columns(21, (120, 6), -0.15, coin);
        let (response, link) = (ResponseFamily::Binomial, StandardLink::Logit);
        let mut problem = Problem::new(data, vec![ridge(6, 1..6)], &[1], response, link);
        let sas = SasLinkSpec { initial_epsilon, initial_log_delta };
        let state = InverseLink::Sas(state_from_sasspec(sas).expect("SAS state"));
        problem.options.family = LikelihoodSpec::new(ResponseFamily::Binomial, state);
        problem.options.sas_link = Some(sas);
        problem.cost(&array![0.7])
    };
    assert!((cost(0.0, 0.0) - cost(0.45, -0.6)).abs() > 1e-6);
}
