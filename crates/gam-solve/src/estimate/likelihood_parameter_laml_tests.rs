//! Parameters of the likelihood that a search moves together with the strengths: the scale `σ` and
//! the degrees of freedom `ν` of a Student-t response, and the overdispersion `θ` of a negative
//! binomial. They are recovered from simulated data, and on data from the limit family (Gaussian,
//! Poisson) the fit walks to that limit and is the fit of that family.

use super::criterion_fixture::{CriterionFixture, Probe};
use super::*;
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
fn simulate(
    n: usize,
    seed: u64,
    mut noise: impl FnMut(&mut StdRng) -> f64,
) -> (Array1<f64>, Array1<f64>) {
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

fn fit(
    x: &Array2<f64>,
    y: &Array1<f64>,
    penalty: &BlockwisePenalty,
    family: LikelihoodSpec,
) -> UnifiedFitResult {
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

/// Free, and with the trend held where its bound binds and where it does not.
#[test]
fn the_derivatives_are_exact_along_the_parameters_of_a_likelihood() {
    let student: fn(&[f64]) -> LikelihoodSpec = |at| student_t_family(at[0].exp(), at[1].exp());
    let counts: fn(&[f64]) -> LikelihoodSpec = |at| negative_binomial_family(at[0].exp());
    let heavy_tails = rand_distr::StudentT::new(3.0).expect("three degrees of freedom");
    let real = simulate(150, 20_260_919, |rng| 0.4 * heavy_tails.sample(rng));
    let whole = simulate_counts(150, 20_261_216, Some(2.0));
    for (family, (xs, y), at) in
        [(student, real, vec![-6.0, -1.0, 1.0]), (counts, whole, vec![-6.0, 0.4])]
    {
        let (x, penalty) = sine_design(&xs);
        let fit = CriterionFixture::new(x, y, vec![(penalty, 0)], family(&at[1..]));
        for limit in [None, Some(0.0), Some(50.0)] {
            let mut fit = fit.clone();
            fit.constraints = limit.map(trend_at_most);
            Probe {
                name: format!("{:?}, trend at most {limit:?}", family(&at[1..]).response),
                fit,
                searched: Some(family),
                at: at.clone(),
                gradient: (1e-4, 1e-5),
                hessian: Some((1e-4, 1e-3)),
            }
            .check();
        }
    }
}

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
