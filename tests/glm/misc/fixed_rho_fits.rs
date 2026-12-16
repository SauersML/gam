//! Fits at one fixed smoothing parameter, checked against the equations they solve.
//!
//! On a host with a GPU the same calls take the device route, so the checks hold
//! for both routes (#273).

use gam::construction::canonicalize_penalty_spec;
use gam::estimate::PenaltySpec;
use gam::pirls::{
    PenaltyConfig, PirlsConfig, PirlsCoordinateFrame, PirlsProblem, PirlsResult, PirlsStatus,
    fit_model_for_fixed_rho,
};
use gam::test_support::rng::TestRng;
use gam::types::{
    Coefficients, GlmLikelihoodSpec, InverseLink, LikelihoodSpec, LogSmoothingParamsView,
    ResponseFamily, StandardLink,
};
use ndarray::{Array1, Array2};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

const GAUSSIAN: (ResponseFamily, StandardLink) = (ResponseFamily::Gaussian, StandardLink::Identity);
const LOGISTIC: (ResponseFamily, StandardLink) = (ResponseFamily::Binomial, StandardLink::Logit);

fn logistic(eta: f64) -> f64 {
    1.0 / (1.0 + (-eta).exp())
}

struct Problem {
    x: Array2<f64>,
    y: Array1<f64>,
    offset: Array1<f64>,
    /// The diagonal of the one penalty.
    ridge: Array1<f64>,
    config: PirlsConfig,
}

impl Problem {
    /// `free` leading coefficients have no penalty.
    fn new(
        (family, link): (ResponseFamily, StandardLink),
        x: Array2<f64>,
        y: Array1<f64>,
        free: usize,
    ) -> Self {
        let link = InverseLink::Standard(link);
        let config = PirlsConfig {
            likelihood: GlmLikelihoodSpec::canonical(LikelihoodSpec::new(family, link.clone())),
            link_kind: link,
            max_iterations: 500,
            convergence_tolerance: 1e-10,
            firth_bias_reduction: false,
            initial_lm_lambda: None,
        };
        let ridge = Array1::from_shape_fn(x.ncols(), |j| f64::from(j >= free));
        Self { offset: Array1::zeros(y.len()), x, y, ridge, config }
    }

    /// The fit at penalty `lambda`, or without a penalty.
    fn fit(&self, lambda: Option<f64>, start: Option<&Coefficients>) -> PirlsResult {
        let p = self.x.ncols();
        let penalty = PenaltySpec::Dense(Array2::from_diag(&self.ridge));
        let penalty = canonicalize_penalty_spec(&penalty, p, 0, "ridge").expect("a ridge");
        let penalties: Vec<_> = penalty.into_iter().take(lambda.iter().count()).collect();
        let rho = Array1::from_iter(lambda.map(f64::ln));
        let weights = Array1::ones(self.y.len());
        let (fit, _) = fit_model_for_fixed_rho(
            LogSmoothingParamsView::new(rho.view()).expect("a finite smoothing parameter"),
            PirlsProblem {
                x: self.x.view(),
                offset: self.offset.view(),
                y: self.y.view(),
                priorweights: weights.view(),
                gaussian_fixed_cache: None,
                glm_first_step_gram: None,
            },
            PenaltyConfig {
                canonical_penalties: &penalties,
                reparam_invariant: None,
                p,
                coefficient_lower_bounds: None,
                linear_constraints_original: None,
            },
            &self.config,
            start,
        )
        .expect("a fit");
        fit
    }

    fn converged(&self, lambda: Option<f64>, start: Option<&Coefficients>) -> PirlsResult {
        let fit = self.fit(lambda, start);
        assert!(
            matches!(fit.status, PirlsStatus::Converged | PirlsStatus::StalledAtValidMinimum),
            "lambda {lambda:?}: {:?}",
            fit.status
        );
        fit
    }
}

/// The basis the solver worked in, as columns in the coordinates of `x`.
fn basis(fit: &PirlsResult) -> Array2<f64> {
    match fit.coordinate_frame {
        PirlsCoordinateFrame::OriginalSparseNative => Array2::eye(fit.beta_transformed.len()),
        PirlsCoordinateFrame::TransformedQs => fit.reparam_result.qs.clone(),
    }
}

fn coefficients(fit: &PirlsResult) -> Array1<f64> {
    basis(fit).dot(fit.beta_transformed.as_ref())
}

fn norm(v: &Array1<f64>) -> f64 {
    v.dot(v).sqrt()
}

/// At the solution `Xᵀ(μ − y) + λSβ = 0`, and the predictor, the weights and the
/// Hessian belong to that same `β`. A wrong sign, a dropped offset, a step judged
/// without its penalty or a Hessian from an earlier iteration breaks one of these.
#[test]
fn a_fit_solves_its_penalized_score_equations() {
    let mut rng = TestRng::new(273);
    let cases = [
        (GAUSSIAN, None, 0.0),
        (GAUSSIAN, None, 0.5),
        (GAUSSIAN, Some(0.1), 0.0),
        (GAUSSIAN, Some(1.0), 0.5),
        (GAUSSIAN, Some(1e4), 0.0),
        (LOGISTIC, Some(1.0), 0.0),
        (LOGISTIC, Some(1.0), 0.5),
    ];
    for (model, lambda, offset_size) in cases {
        let case = format!("{model:?}, lambda {lambda:?}, offset {offset_size}");
        let gaussian = model == GAUSSIAN;
        let x = Array2::from_shape_simple_fn((100, 6), || rng.normal());
        let offset = Array1::from_shape_simple_fn(100, || offset_size * rng.normal());
        let eta = x.dot(&Array1::from_shape_fn(6, |j| 0.4 / (j + 1) as f64)) + &offset;
        let y = eta.mapv(|eta| match gaussian {
            true => eta + 0.2 * rng.normal(),
            false => f64::from(rng.unit() < logistic(eta)),
        });
        let mut problem = Problem::new(model, x, y, 0);
        problem.offset = offset;
        let fit = problem.converged(lambda, None);
        let (x, lambda) = (&problem.x, lambda.unwrap_or(0.0));

        let beta = coefficients(&fit);
        let eta = x.dot(&beta) + &problem.offset;
        let gap = (&eta - &fit.final_eta).fold(0.0, |worst: f64, d| worst.max(d.abs()));
        assert!(gap < 1e-8, "{case}: the predictor is off by {gap:.1e}");

        let mean = if gaussian { eta.clone() } else { eta.mapv(logistic) };
        let score = x.t().dot(&(&mean - &problem.y)) + &beta * lambda;
        let score = norm(&score) / (1.0 + norm(&beta));
        assert!(score < 1e-6, "{case}: the penalized score is {score:.1e}, not zero");

        let weights = if gaussian { Array1::ones(100) } else { mean.mapv(|m| m * (1.0 - m)) };
        let gap = (&weights - &fit.finalweights).fold(0.0, |worst: f64, d| worst.max(d.abs()));
        assert!(gap < 1e-8, "{case}: a weight is off by {gap:.1e}");

        let weighted = x * &weights.insert_axis(ndarray::Axis(1));
        let hessian = x.t().dot(&weighted) + Array2::from_diag(&(&problem.ridge * lambda));
        let hessian = basis(&fit).t().dot(&hessian).dot(&basis(&fit));
        let reported = fit.dense_stabilizedhessian_transformed("test").expect("a Hessian");
        let size = hessian.fold(0.0, |worst: f64, h| worst.max(h.abs()));
        let gap = (&hessian - &reported).fold(0.0, |worst: f64, d| worst.max(d.abs())) / size;
        assert!(gap < 1e-7, "{case}: the Hessian is off by {gap:.1e}");
    }
}

/// The penalized optimum is unique, so a start changes the work and not the answer.
#[test]
fn a_start_does_not_change_the_fit() {
    let mut rng = TestRng::new(12);
    let draw = |(_, j): (usize, usize)| if j == 0 { 1.0 } else { 2.0 * rng.unit() - 1.0 };
    let x = Array2::from_shape_fn((400, 12), draw);
    let eta = x.dot(&Array1::from_shape_fn(12, |j| if j == 0 { -0.2 } else { 0.4 / j as f64 }));
    let y = eta.mapv(|eta| f64::from(rng.unit() < logistic(eta)));
    let mut problem = Problem::new(LOGISTIC, x, y, 1);
    let assert_same = |case: &str, moved: &PirlsResult, cold: &PirlsResult| {
        let (moved, cold) = (coefficients(moved), coefficients(cold));
        let drift = norm(&(&moved - &cold)) / norm(&cold).max(1.0);
        assert!(drift < 1e-5, "{case}: the coefficients moved by {drift:.1e}");
    };

    // From a near and from a far smoothing parameter.
    for (from, to) in [(0.0_f64, 0.5_f64), (-3.0, 3.0)] {
        let start = Coefficients::new(coefficients(&problem.converged(Some(from.exp()), None)));
        let warm = problem.converged(Some(to.exp()), Some(&start));
        let cold = problem.converged(Some(to.exp()), None);
        assert_same(&format!("rho {from} to {to}"), &warm, &cold);
    }

    // With the damping that the previous fit ended at.
    let before = problem.converged(Some(1.0), None);
    let damping = before.final_lm_lambda;
    assert!(damping > 0.0 && damping < 1e12, "the damping ended at {damping:.1e}");
    let gain = before.final_accept_rho.expect("a gain ratio for the last accepted step");
    assert!(gain.is_finite() && gain > 0.0, "the last accepted step has gain ratio {gain}");
    let cold = problem.converged(Some(1.0_f64.exp()), None);
    problem.config.initial_lm_lambda = Some(damping);
    let hinted = problem.converged(Some(1.0_f64.exp()), None);
    assert_same("damping", &hinted, &cold);
    assert!(
        hinted.iteration <= cold.iteration,
        "the damping cost iterations: {} against {}",
        hinted.iteration,
        cold.iteration
    );
}

/// With separated classes the likelihood has no maximum. As the ridge goes away the
/// plain fit runs off and its deviance goes to zero, and the Firth fit does neither
/// (#1554).
#[test]
fn firth_keeps_a_separated_fit_finite() {
    let mut rng = StdRng::seed_from_u64(31);
    let draw = |(_, j): (usize, usize)| if j == 0 { 1.0 } else { rng.random_range(-1.0..1.0) };
    let x = Array2::from_shape_fn((40, 6), draw);
    let y = x.column(1).mapv(|x| f64::from(x > 0.0));
    let mut problem = Problem::new(LOGISTIC, x, y, 1);
    // From almost no ridge, `λ = e^-16`, to `λ = 1`.
    let mut sweep = |firth: bool| -> Vec<(f64, f64)> {
        problem.config.firth_bias_reduction = firth;
        (-16..=0)
            .map(|rho| problem.fit(Some(f64::from(rho).exp()), None))
            .map(|fit| (norm(&coefficients(&fit)), fit.deviance))
            .collect()
    };
    let (plain, firth) = (sweep(false), sweep(true));
    let values = format!("(norm, deviance) for rho = -16..=0\nplain {plain:?}\nFirth {firth:?}");

    let (plain_norm, plain_deviance) = plain[0];
    assert!(plain_norm > 50.0 && plain_norm > 10.0 * plain[16].0, "no runaway: {values}");
    assert!(plain_deviance < 1e-2, "no perfect fit: {values}");
    assert!(plain.windows(2).all(|w| w[0].1 < w[1].1), "deviance not monotone: {values}");

    let (firth_norm, firth_deviance) = firth[0];
    assert!(firth_norm < 0.2 * plain_norm, "Firth ran off: {values}");
    assert!(firth_deviance > 1.0_f64.max(100.0 * plain_deviance), "Firth fits exactly: {values}");
    let settled = |weak: f64, less_weak: f64| (weak - less_weak).abs() < 0.05 * less_weak;
    assert!(settled(firth_norm, firth[6].0), "Firth norm not settled: {values}");
    assert!(settled(firth_deviance, firth[6].1), "Firth deviance not settled: {values}");

    let ratios: Vec<f64> = plain.iter().zip(&firth).map(|(p, f)| p.0 / f.0).collect();
    assert!(ratios.iter().all(|&ratio| ratio > 1.0 - 1e-9), "Firth inflates: {values}");
    assert!(ratios.windows(2).all(|w| w[0] > w[1]), "damping not monotone: {values}");
}
