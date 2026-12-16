//! Parameters of the likelihood that are LAML hyperparameters, estimated jointly
//! with the smoothing parameters: the scale σ and degrees of freedom ν of a
//! Student-t response, and the overdispersion θ of a negative binomial.
//!
//! For each:
//!
//! * the analytic outer gradient and Hessian in ρ and the parameters reproduce
//!   central differences of the same criterion (the value for the gradient,
//!   the analytic gradient for the Hessian), with ρ as the control arm;
//! * the parameters are recovered from simulated data;
//! * on data from the limit family (Gaussian, Poisson) the fit walks to that
//!   limit and reproduces the limit family's fit.
#![cfg(test)]

use super::*;
use gam_problem::{InverseLink, LikelihoodSpec, ResponseFamily, StandardLink};
use gam_terms::smooth::BlockwisePenalty;
use ndarray::{Array1, Array2};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::Distribution;

/// Unpenalized columns: intercept and linear trend.
const NULL_COLUMNS: usize = 2;
/// Penalized sine columns `sin(kπx)`, `k = 1..=SINE_COLUMNS`.
const SINE_COLUMNS: usize = 10;

fn mean_function(x: f64) -> f64 {
    (3.0 * std::f64::consts::PI * x).sin() + 0.5 * x
}

/// Intercept, `x`, and `sin(kπx)` columns on `[0, 1]`. The penalty on the sine
/// block is `∫ f''² = ½ Σ (kπ)⁴ β_k²`, exactly diagonal in this basis.
fn sine_design(xs: &Array1<f64>) -> (Array2<f64>, BlockwisePenalty) {
    let p = NULL_COLUMNS + SINE_COLUMNS;
    let mut design = Array2::<f64>::zeros((xs.len(), p));
    for (i, &x) in xs.iter().enumerate() {
        design[[i, 0]] = 1.0;
        design[[i, 1]] = x;
        for k in 1..=SINE_COLUMNS {
            design[[i, NULL_COLUMNS + k - 1]] = (k as f64 * std::f64::consts::PI * x).sin();
        }
    }
    let mut s = Array2::<f64>::zeros((SINE_COLUMNS, SINE_COLUMNS));
    for k in 1..=SINE_COLUMNS {
        s[[k - 1, k - 1]] = 0.5 * (k as f64 * std::f64::consts::PI).powi(4);
    }
    (design, BlockwisePenalty::new(NULL_COLUMNS..p, s))
}

/// `n` equispaced covariates with `y = f(x) + noise`.
fn simulate(n: usize, seed: u64, mut noise: impl FnMut(&mut StdRng) -> f64) -> (Array1<f64>, Array1<f64>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let xs = Array1::from_iter((0..n).map(|i| (i as f64 + 0.5) / n as f64));
    let y = xs.mapv(|x| mean_function(x) + noise(&mut rng));
    (xs, y)
}

fn student_t_family(sigma: f64, nu: f64) -> LikelihoodSpec {
    LikelihoodSpec::new(
        ResponseFamily::StudentT { sigma, nu },
        InverseLink::Standard(StandardLink::Identity),
    )
}

fn gaussian_family() -> LikelihoodSpec {
    LikelihoodSpec::new(
        ResponseFamily::Gaussian,
        InverseLink::Standard(StandardLink::Identity),
    )
}

fn count_family(response: ResponseFamily) -> LikelihoodSpec {
    LikelihoodSpec::new(response, InverseLink::Standard(StandardLink::Log))
}

/// A negative binomial whose `θ` is estimated.
fn negative_binomial_family(theta: f64) -> LikelihoodSpec {
    count_family(ResponseFamily::NegativeBinomial {
        theta,
        theta_fixed: false,
    })
}

/// Counts of mean `exp(1 + f(x))` at `n` equispaced covariates: Poisson, or
/// negative binomial at `theta` through its Gamma mixture.
fn simulate_counts(n: usize, seed: u64, theta: Option<f64>) -> (Array1<f64>, Array1<f64>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let xs = Array1::from_iter((0..n).map(|i| (i as f64 + 0.5) / n as f64));
    let y = xs.mapv(|x| {
        let mean = (1.0 + mean_function(x)).exp();
        let rate = theta.map_or(mean, |theta| {
            rand_distr::Gamma::new(theta, mean / theta).expect("valid mixture").sample(&mut rng)
        });
        // A rate that underflows to zero is a count of zero.
        rand_distr::Poisson::new(rate).map_or(0.0, |counts| counts.sample(&mut rng))
    });
    (xs, y)
}

/// The linear trend held at or below `limit`.
fn trend_at_most(limit: f64) -> crate::pirls::LinearInequalityConstraints {
    let mut a = Array2::<f64>::zeros((1, NULL_COLUMNS + SINE_COLUMNS));
    a[[0, 1]] = -1.0;
    crate::pirls::LinearInequalityConstraints::new(a, Array1::from_elem(1, -limit))
        .expect("one row and one bound")
}

fn fitted_theta(fit: &UnifiedFitResult) -> f64 {
    fit.likelihood_scale
        .negbin_theta()
        .expect("a negative-binomial fit reports its fitted theta")
}

fn fit(x: &Array2<f64>, y: &Array1<f64>, penalty: &BlockwisePenalty, family: LikelihoodSpec) -> UnifiedFitResult {
    fit_under(x, y, penalty, family, None)
}

fn fit_under(
    x: &Array2<f64>,
    y: &Array1<f64>,
    penalty: &BlockwisePenalty,
    family: LikelihoodSpec,
    linear_constraints: Option<crate::pirls::LinearInequalityConstraints>,
) -> UnifiedFitResult {
    let n = y.len();
    let weights = Array1::<f64>::ones(n);
    let offset = Array1::<f64>::zeros(n);
    let options = FitOptions {
        compute_inference: true,
        nullspace_dims: vec![0],
        linear_constraints,
        ..FitOptions::default()
    };
    fit_gamwith_heuristic_log_lambdas(
        x.clone(),
        y.view(),
        weights.view(),
        offset.view(),
        std::slice::from_ref(penalty),
        None,
        family,
        &options,
    )
    .expect("the fit must converge")
}

fn fitted_student_t(fit: &UnifiedFitResult) -> (f64, f64) {
    match fit.likelihood_family.as_ref().map(|family| &family.response) {
        Some(ResponseFamily::StudentT { sigma, nu }) => (*sigma, *nu),
        other => panic!("a Student-t fit must report its fitted (sigma, nu); got {other:?}"),
    }
}

fn truth_mse(x: &Array2<f64>, xs: &Array1<f64>, beta: &Array1<f64>) -> f64 {
    let fitted = x.dot(beta);
    fitted
        .iter()
        .zip(xs.iter())
        .map(|(&f, &xi)| (f - mean_function(xi)).powi(2))
        .sum::<f64>()
        / xs.len() as f64
}

// ---------------------------------------------------------------------------
// Outer derivatives against finite differences.
// ---------------------------------------------------------------------------

const PROBE_N: usize = 150;
const PROBE_RHO: f64 = -6.0;

/// A likelihood with its data, and the outer point `(ρ, parameters)` its
/// derivatives are checked at.
struct Probe {
    xs: Array1<f64>,
    y: Array1<f64>,
    family: fn(&[f64]) -> LikelihoodSpec,
    at: Vec<f64>,
    labels: &'static [&'static str],
    trend_limit: Option<f64>,
}

/// Both likelihoods, each free, under a constraint that binds and under one that does not.
fn probes() -> Vec<Probe> {
    [None, Some(0.0), Some(50.0)]
        .into_iter()
        .flat_map(|trend_limit| {
            [student_t_probe(), negative_binomial_probe()]
                .map(|probe| Probe { trend_limit, ..probe })
        })
        .collect()
}

fn student_t_probe() -> Probe {
    let t = rand_distr::StudentT::new(3.0).expect("valid degrees of freedom");
    let (xs, y) = simulate(PROBE_N, 20_260_919, |rng| 0.4 * t.sample(rng));
    Probe {
        xs,
        y,
        family: |at| student_t_family(at[0].exp(), at[1].exp()),
        at: vec![PROBE_RHO, -1.0, 1.0],
        labels: &["rho", "ln sigma", "ln nu"],
        trend_limit: None,
    }
}

fn negative_binomial_probe() -> Probe {
    let (xs, y) = simulate_counts(PROBE_N, 20_261_216, Some(2.0));
    Probe {
        xs,
        y,
        family: |at| negative_binomial_family(at[0].exp()),
        at: vec![PROBE_RHO, 0.4],
        labels: &["rho", "ln theta"],
        trend_limit: None,
    }
}

impl Probe {
    /// The joint criterion at `at` on a fresh state, so no point can be answered
    /// from a bundle cached at another one.
    fn evaluate(
        &self,
        at: &[f64],
        mode: crate::estimate::reml::reml_outer_engine::EvalMode,
    ) -> crate::estimate::reml::reml_outer_engine::RemlLamlResult {
        let (x, penalty) = sine_design(&self.xs);
        let n = self.y.len();
        let p = x.ncols();
        let weights = Array1::<f64>::ones(n);
        let offset = Array1::<f64>::zeros(n);
        let config = RemlConfig::external(
            gam_problem::GlmLikelihoodSpec::canonical((self.family)(&at[1..])),
            1e-12,
            false,
        );
        let (canonical_penalties, active_nullspace_dims) =
            gam_terms::construction::canonicalize_penalty_specs(
                &[PenaltySpec::from_blockwise_ref(&penalty)],
                &[0],
                p,
                "likelihood-parameter LAML derivative fixture",
            )
            .expect("canonicalize the one-penalty fixture");
        let mut state = crate::estimate::reml::RemlState::newwith_offset(
            self.y.view(),
            x,
            weights.view(),
            offset.view(),
            canonical_penalties,
            p,
            &config,
            Some(active_nullspace_dims),
            None,
            self.trend_limit.map(trend_at_most),
        )
        .expect("build the REML state");
        state.set_likelihood_parameters(&config.likelihood);
        state
            .evaluate_unified_with_link_ext(&Array1::from_elem(1, at[0]), mode)
            .expect("the criterion must evaluate at the probe point")
    }

    fn gradient(&self, at: &[f64]) -> Array1<f64> {
        let gradient = self
            .evaluate(
                at,
                crate::estimate::reml::reml_outer_engine::EvalMode::ValueAndGradient,
            )
            .gradient
            .expect("ValueAndGradient must return a gradient");
        assert_eq!(
            gradient.len(),
            self.at.len(),
            "the gradient must span rho and every parameter; a shorter one means the \
             fixture fell back to the rho-only criterion"
        );
        gradient
    }

    /// The probe point with `axis` moved by `step`.
    fn moved(&self, axis: usize, step: f64) -> Vec<f64> {
        let mut at = self.at.clone();
        at[axis] += step;
        at
    }
}

fn relative_error(analytic: f64, reference: f64) -> f64 {
    (analytic - reference).abs() / reference.abs().max(1.0e-8)
}

#[test]
fn outer_gradient_matches_finite_difference_of_the_criterion() {
    const BAR: f64 = 1.0e-4;
    const STEP: f64 = 1.0e-4;
    for probe in probes() {
        let analytic = probe.gradient(&probe.at);
        for (axis, label) in probe.labels.iter().enumerate() {
            let mode = crate::estimate::reml::reml_outer_engine::EvalMode::ValueOnly;
            let cost = |step: f64| probe.evaluate(&probe.moved(axis, step), mode).cost;
            let reference = (cost(STEP) - cost(-STEP)) / (2.0 * STEP);
            let error = relative_error(analytic[axis], reference);
            assert!(
                error < BAR,
                "d LAML / d {label}, trend at most {:?}: analytic {:.10e} vs central difference {reference:.10e} \
                 (relative error {error:.3e} exceeds {BAR:.1e})",
                probe.trend_limit,
                analytic[axis]
            );
        }
    }
}

#[test]
fn outer_hessian_matches_finite_difference_of_the_gradient() {
    const BAR: f64 = 1.0e-3;
    const STEP: f64 = 1.0e-4;
    for probe in probes() {
        let dim = probe.at.len();
        let gam_problem::HessianValue::Dense(analytic) = probe
            .evaluate(
                &probe.at,
                crate::estimate::reml::reml_outer_engine::EvalMode::ValueGradientHessian,
            )
            .hessian
        else {
            panic!("the gate needs the dense analytic outer Hessian in {:?}", probe.labels)
        };
        assert_eq!(analytic.dim(), (dim, dim));
        let mut reference = Array2::<f64>::zeros((dim, dim));
        for axis in 0..dim {
            let column = (probe.gradient(&probe.moved(axis, STEP))
                - probe.gradient(&probe.moved(axis, -STEP)))
                / (2.0 * STEP);
            reference.column_mut(axis).assign(&column);
        }
        let reference = 0.5 * (&reference + &reference.t());
        let scale = reference.iter().map(|v| v * v).sum::<f64>().sqrt();
        for ((i, j), &entry) in analytic.indexed_iter() {
            let error = (entry - reference[[i, j]]).abs() / scale;
            assert!(
                error < BAR,
                "outer Hessian entry ({}, {}), trend at most {:?}: error {error:.3e} of the Hessian norm exceeds \
                 {BAR:.1e}\nanalytic:\n{analytic:?}\nfinite difference:\n{reference:?}",
                probe.labels[i],
                probe.labels[j],
                probe.trend_limit
            );
        }
    }
}

// ---------------------------------------------------------------------------
// End-to-end fits.
// ---------------------------------------------------------------------------

#[test]
fn student_t_fit_recovers_scale_and_degrees_of_freedom() {
    const SIGMA: f64 = 0.5;
    const NU: f64 = 4.0;
    let t = rand_distr::StudentT::new(NU).expect("valid degrees of freedom");
    let (xs, y) = simulate(3000, 4_004, |rng| SIGMA * t.sample(rng));
    let (x, penalty) = sine_design(&xs);
    let fitted = fit(&x, &y, &penalty, student_t_family(1.0, 1.0));
    let (sigma_hat, nu_hat) = fitted_student_t(&fitted);
    assert!(
        (sigma_hat / SIGMA).ln().abs() < 0.1,
        "sigma_hat = {sigma_hat} should recover sigma = {SIGMA}"
    );
    assert!(
        (nu_hat / NU).ln().abs() < 0.4,
        "nu_hat = {nu_hat} should recover nu = {NU}"
    );
    let mse = truth_mse(&x, &xs, &fitted.beta);
    assert!(mse < 0.01, "Student-t fit truth MSE {mse} is too large");
}

#[test]
fn student_t_fit_reaches_the_gaussian_limit_on_gaussian_data() {
    const SIGMA: f64 = 0.3;
    let normal = rand_distr::Normal::new(0.0, SIGMA).expect("valid normal");
    let (xs, y) = simulate(3000, 1_001, |rng| normal.sample(rng));
    let (x, penalty) = sine_design(&xs);
    let gaussian = fit(&x, &y, &penalty, gaussian_family());
    let student = fit(&x, &y, &penalty, student_t_family(1.0, 1.0));
    let (sigma_hat, nu_hat) = fitted_student_t(&student);
    assert!(
        nu_hat > 30.0,
        "Gaussian data must drive nu to the Gaussian limit; got nu_hat = {nu_hat}"
    );
    assert!(
        (sigma_hat / gaussian.standard_deviation).ln().abs() < 0.02,
        "Student-t sigma_hat = {sigma_hat} must match the Gaussian scale {}",
        gaussian.standard_deviation
    );
    let difference = (x.dot(&student.beta) - x.dot(&gaussian.beta))
        .iter()
        .fold(0.0_f64, |acc, v| acc.max(v.abs()));
    assert!(
        difference < 0.1 * SIGMA,
        "the Student-t mean must match the Gaussian mean in the Gaussian limit; max \
         difference {difference}"
    );
}

/// Heavy-tailed contamination: 5% of rows carry a scaled `t(1.5)` spike. The
/// Gaussian fit spends its scale on the spikes; the Student-t fit discounts
/// them and must track the truth at least as well.
#[test]
fn student_t_fit_is_robust_to_heavy_tailed_outliers() {
    let n = 300usize;
    let normal = rand_distr::Normal::new(0.0, 0.3).expect("valid normal");
    let spike = rand_distr::StudentT::new(1.5).expect("valid degrees of freedom");
    let (xs, mut y) = simulate(n, 303, |rng| normal.sample(rng));
    let mut rng = StdRng::seed_from_u64(304);
    for i in (0..n).step_by(20) {
        y[i] += 5.0 * spike.sample(&mut rng);
    }
    let (x, penalty) = sine_design(&xs);
    let gaussian = fit(&x, &y, &penalty, gaussian_family());
    let student = fit(&x, &y, &penalty, student_t_family(1.0, 1.0));
    let gaussian_mse = truth_mse(&x, &xs, &gaussian.beta);
    let student_mse = truth_mse(&x, &xs, &student.beta);
    let (_, nu_hat) = fitted_student_t(&student);
    assert!(
        student_mse < gaussian_mse,
        "Student-t truth MSE {student_mse} must beat Gaussian {gaussian_mse} under \
         heavy-tailed contamination (nu_hat = {nu_hat})"
    );
    assert!(student_mse < 0.02, "Student-t truth MSE {student_mse} is too large");
    assert!(
        nu_hat < 10.0,
        "contaminated data must pull nu into the heavy-tailed regime; got {nu_hat}"
    );
}

#[test]
fn negative_binomial_fit_recovers_its_overdispersion() {
    const THETA: f64 = 3.0;
    let (xs, y) = simulate_counts(3000, 7_003, Some(THETA));
    let (x, penalty) = sine_design(&xs);
    // The seed `θ` of an estimated family is not read.
    let theta = fitted_theta(&fit(&x, &y, &penalty, negative_binomial_family(1.0)));
    assert_eq!(
        theta,
        fitted_theta(&fit(&x, &y, &penalty, negative_binomial_family(50.0)))
    );
    assert!(
        (theta / THETA).ln().abs() < 0.2,
        "theta_hat = {theta} should recover theta = {THETA}"
    );
}

#[test]
fn negative_binomial_fit_reaches_the_poisson_limit_on_poisson_data() {
    let (xs, y) = simulate_counts(3000, 7_004, None);
    let (x, penalty) = sine_design(&xs);
    let poisson = fit(&x, &y, &penalty, count_family(ResponseFamily::Poisson));
    let negative_binomial = fit(&x, &y, &penalty, negative_binomial_family(1.0));
    let theta = fitted_theta(&negative_binomial);
    assert!(theta > 30.0, "Poisson counts must drive theta up; got {theta}");
    let difference = (x.dot(&negative_binomial.beta) - x.dot(&poisson.beta))
        .iter()
        .fold(0.0_f64, |acc, v| acc.max(v.abs()));
    assert!(
        difference < 0.02,
        "the negative-binomial mean must match the Poisson mean in that limit; max \
         difference {difference}"
    );
}

/// A binding constraint used to leave the certificate of `θ` with a bound it
/// could not form, so no such fit was ever accepted.
#[test]
fn negative_binomial_fit_under_a_binding_constraint_is_certified() {
    const THETA: f64 = 3.0;
    let (xs, y) = simulate_counts(1000, 7_005, Some(THETA));
    let (x, penalty) = sine_design(&xs);
    // The data's linear trend is 0.5.
    let constraint = Some(trend_at_most(0.0));
    let fitted = fit_under(&x, &y, &penalty, negative_binomial_family(1.0), constraint);
    assert!(fitted.beta[1] <= 0.0, "the trend {} breaks its constraint", fitted.beta[1]);
    let theta = fitted_theta(&fitted);
    assert!(
        (theta / THETA).ln().abs() < 0.5,
        "theta_hat = {theta} should recover theta = {THETA}"
    );
}
