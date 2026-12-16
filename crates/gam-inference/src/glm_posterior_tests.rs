//! GLM posterior draws against two-dimensional quadrature, family by family.
//! Each log density is written out here, apart from the solver's.

use crate::hmc_io::{GlmFlatInputs, NutsConfig, NutsResult, run_glm_hmc};
use gam_math::probability::normal_logcdf;
use gam_problem::types::{
    GlmLikelihoodSpec, InverseLink, LikelihoodScaleMetadata, LikelihoodSpec, ResponseFamily,
    StandardLink,
};
use gam_solve::estimate::{Dispersion, dispersion_from_likelihood};
use ndarray::{Array1, Array2, array};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use statrs::function::gamma::ln_gamma;

fn softplus(eta: f64) -> f64 {
    eta.max(0.0) + (-eta.abs()).exp().ln_1p()
}

struct Case {
    name: &'static str,
    likelihood: GlmLikelihoodSpec,
    /// Estimated for a profiled Gaussian, and implied by the family otherwise.
    dispersion: Dispersion,
    /// The scale of `Vb = cov_scale·H⁻¹`.
    cov_scale: f64,
    x: Array2<f64>,
    y: Array1<f64>,
    weights: Array1<f64>,
    offset: Array1<f64>,
    penalty: Array2<f64>,
    jeffreys: bool,
    /// One row's log density at `(y, η)`, for a unit weight.
    row: Box<dyn Fn(f64, f64) -> f64>,
    /// Half-width of the quadrature box in posterior standard deviations.
    half_width: f64,
}

impl Case {
    fn log_posterior(&self, beta: [f64; 2]) -> f64 {
        let n = self.y.len();
        let row = |i: usize| (self.x[[i, 0]], self.x[[i, 1]]);
        let eta = |i: usize| row(i).0 * beta[0] + row(i).1 * beta[1] + self.offset[i];
        let mut value: f64 = (0..n)
            .map(|i| self.weights[i] * (self.row)(self.y[i], eta(i)))
            .sum();
        let s = &self.penalty;
        value -= 0.5
            * (s[[0, 0]] * beta[0] * beta[0]
                + 2.0 * s[[0, 1]] * beta[0] * beta[1]
                + s[[1, 1]] * beta[1] * beta[1])
            / self.cov_scale;
        if self.jeffreys {
            // |XᵀWX| with the logit Fisher weights, as the Cauchy-Binet sum over
            // pairs of rows. Its terms are positive, so none of it cancels.
            let fisher =
                |i: usize| self.weights[i] * (-softplus(eta(i)) - softplus(-eta(i))).exp();
            let mut determinant = 0.0;
            for i in 0..n {
                for j in 0..i {
                    let minor = row(i).0 * row(j).1 - row(i).1 * row(j).0;
                    determinant += fisher(i) * fisher(j) * minor * minor;
                }
            }
            value += 0.5 * determinant.ln();
        }
        value
    }

    /// The mode and the negative Hessian there, by differences of the log density.
    fn mode_and_precision(&self) -> ([f64; 2], [[f64; 2]; 2]) {
        let h = 1e-4;
        let mut beta = [0.0, 0.0];
        for _ in 0..200 {
            let f = |a: f64, b: f64| self.log_posterior([beta[0] + a * h, beta[1] + b * h]);
            let center = f(0.0, 0.0);
            let gradient = [
                (f(1.0, 0.0) - f(-1.0, 0.0)) / (2.0 * h),
                (f(0.0, 1.0) - f(0.0, -1.0)) / (2.0 * h),
            ];
            let p00 = (2.0 * center - f(1.0, 0.0) - f(-1.0, 0.0)) / (h * h);
            let p11 = (2.0 * center - f(0.0, 1.0) - f(0.0, -1.0)) / (h * h);
            let p01 = -(f(1.0, 1.0) - f(1.0, -1.0) - f(-1.0, 1.0) + f(-1.0, -1.0))
                / (4.0 * h * h);
            let det = p00 * p11 - p01 * p01;
            assert!(p00 > 0.0 && det > 0.0, "{}: not concave", self.name);
            let step = [
                (p11 * gradient[0] - p01 * gradient[1]) / det,
                (p00 * gradient[1] - p01 * gradient[0]) / det,
            ];
            if step[0].hypot(step[1]) < 1e-6 {
                return (beta, [[p00, p01], [p01, p11]]);
            }
            let mut fraction = 1.0;
            let next = loop {
                let trial = [beta[0] + fraction * step[0], beta[1] + fraction * step[1]];
                if self.log_posterior(trial) > center - 1e-12 {
                    break trial;
                }
                fraction *= 0.5;
                assert!(fraction > 1e-12, "{}: no ascent", self.name);
            };
            beta = next;
        }
        panic!("{}: Newton did not converge", self.name);
    }

    fn draw(&self, mode: [f64; 2], precision: [[f64; 2]; 2], seed: u64) -> NutsResult {
        let mode = array![mode[0], mode[1]];
        let hessian =
            Array2::from_shape_fn((2, 2), |(i, j)| self.cov_scale * precision[i][j]);
        run_glm_hmc(
            &GlmFlatInputs {
                x: self.x.view(),
                y: self.y.view(),
                weights: self.weights.view(),
                penalty_matrix: self.penalty.view(),
                mode: mode.view(),
                hessian: hessian.view(),
                likelihood_scale: self.likelihood.scale.clone(),
                dispersion: self.dispersion,
                firth_bias_reduction: self.jeffreys,
                offset: Some(self.offset.view()),
            },
            self.likelihood.clone(),
            &NutsConfig {
                n_samples: 4000,
                seed,
            },
        )
        .unwrap_or_else(|error| panic!("{}: {error}", self.name))
    }

    /// Compare the mean and spread of β₀, β₁ and β₀ + β₁ with quadrature.
    fn check(&self) {
        let (mode, precision) = self.mode_and_precision();
        let det = precision[0][0] * precision[1][1] - precision[0][1] * precision[0][1];
        let sd = [
            (precision[1][1] / det).sqrt(),
            (precision[0][0] / det).sqrt(),
        ];
        let cells = 700;
        let node = |axis: usize, k: usize| {
            mode[axis]
                + sd[axis] * self.half_width * (2.0 * (k as f64 + 0.5) / cells as f64 - 1.0)
        };
        let peak = self.log_posterior(mode);
        let mut mass = 0.0;
        let mut moments = [[0.0_f64; 4]; 3];
        for i in 0..cells {
            for j in 0..cells {
                let beta = [node(0, i), node(1, j)];
                let log_density = self.log_posterior(beta) - peak;
                let edge = i == 0 || j == 0 || i + 1 == cells || j + 1 == cells;
                assert!(
                    !edge || log_density < -14.0,
                    "{}: the box is too small, {log_density} at {beta:?}",
                    self.name
                );
                let density = log_density.exp();
                mass += density;
                for (moment, value) in moments.iter_mut().zip([
                    beta[0] - mode[0],
                    beta[1] - mode[1],
                    beta[0] + beta[1] - mode[0] - mode[1],
                ]) {
                    for (power, slot) in moment.iter_mut().enumerate() {
                        *slot += density * value.powi(power as i32 + 1);
                    }
                }
            }
        }
        let draws = self.draw(mode, precision, 31);
        assert!(
            draws.converged,
            "{}: rhat {} ess {}",
            self.name, draws.rhat, draws.ess
        );
        let ess = draws.ess.min(draws.samples.nrows() as f64);
        for (k, moment) in moments.into_iter().enumerate() {
            let [m1, m2, m3, m4] = moment.map(|total| total / mass);
            let variance = m2 - m1 * m1;
            let fourth = m4 - 4.0 * m1 * m3 + 6.0 * m1 * m1 * m2 - 3.0 * m1.powi(4);
            let functional = match k {
                0 => draws.samples.column(0).to_owned(),
                1 => draws.samples.column(1).to_owned(),
                _ => draws.samples.sum_axis(ndarray::Axis(1)),
            };
            let shift = [mode[0], mode[1], mode[0] + mode[1]][k];
            let mean_z = (functional.mean().expect("draws") - shift - m1)
                / (variance / ess).sqrt();
            let relative_error = ((fourth / (variance * variance) - 1.0) / ess).sqrt();
            let variance_z = (functional.var(1.0) / variance - 1.0) / relative_error;
            println!(
                "{} functional {k}: mean z {mean_z:.2}, variance z {variance_z:.2}, ess {:.0}, \
                 acceptance {:?}, warmup {}",
                self.name,
                draws.ess,
                draws.sampler.acceptance_rate(),
                draws.warmup_transitions
            );
            assert!(
                mean_z.abs() < 5.0 && variance_z.abs() < 5.0,
                "{} functional {k}: mean z {mean_z}, variance z {variance_z}",
                self.name
            );
        }
    }
}

fn case(
    name: &'static str,
    response: ResponseFamily,
    link: StandardLink,
    scale: LikelihoodScaleMetadata,
    y: &[f64],
    row: impl Fn(f64, f64) -> f64 + 'static,
) -> Case {
    let likelihood = GlmLikelihoodSpec {
        spec: LikelihoodSpec {
            response,
            link: InverseLink::Standard(link),
        },
        scale,
    };
    let dispersion = dispersion_from_likelihood(&likelihood, None)
        .unwrap_or_else(|error| panic!("{name}: {error}"));
    let n = y.len();
    Case {
        name,
        likelihood,
        dispersion,
        cov_scale: 1.0,
        x: Array2::from_shape_fn((n, 2), |(i, j)| {
            if j == 0 { 1.0 } else { 2.0 * i as f64 / (n - 1) as f64 - 0.8 }
        }),
        y: Array1::from(y.to_vec()),
        weights: Array1::ones(n),
        offset: Array1::from_shape_fn(n, |i| 0.3 * ((i * 7 % 5) as f64 - 2.0) / 2.0),
        penalty: array![[0.05, 0.02], [0.02, 0.4]],
        jeffreys: false,
        row: Box::new(row),
        half_width: 14.0,
    }
}

const UNIT: LikelihoodScaleMetadata = LikelihoodScaleMetadata::FixedDispersion { phi: 1.0 };
const BINARY: [f64; 12] = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0];
const COUNTS: [f64; 10] = [0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 1.0, 4.0, 1.0, 3.0];
const POSITIVE: [f64; 8] = [0.2, 1.1, 0.4, 0.9, 2.7, 0.3, 3.9, 1.6];

#[test]
fn binomial_and_poisson_draws_match_quadrature() {
    let weights = Array1::from_shape_fn(BINARY.len(), |i| [1.0, 0.4, 2.2][i % 3]);
    let mut logit = case(
        "weighted logit",
        ResponseFamily::Binomial,
        StandardLink::Logit,
        UNIT,
        &BINARY,
        |y, eta| y * eta - softplus(eta),
    );
    logit.weights = weights.clone();
    logit.check();
    case(
        "probit",
        ResponseFamily::Binomial,
        StandardLink::Probit,
        UNIT,
        &BINARY,
        |y, eta| normal_logcdf(if y > 0.5 { eta } else { -eta }),
    )
    .check();
    let mut cloglog = case(
        "weighted cloglog",
        ResponseFamily::Binomial,
        StandardLink::CLogLog,
        UNIT,
        &BINARY,
        |y, eta| if y > 0.5 { (-(-eta.exp()).exp_m1()).ln() } else { -eta.exp() },
    );
    cloglog.weights = weights;
    cloglog.check();
    let mut poisson = case(
        "weighted Poisson",
        ResponseFamily::Poisson,
        StandardLink::Log,
        UNIT,
        &COUNTS,
        |y, eta| y * eta - eta.exp(),
    );
    poisson.weights = Array1::from_shape_fn(COUNTS.len(), |i| [1.0, 0.5, 3.0][i % 3]);
    poisson.check();
}

#[test]
fn dispersed_family_draws_match_quadrature() {
    let shape = 1.7;
    case(
        "Gamma",
        ResponseFamily::Gamma,
        StandardLink::Log,
        LikelihoodScaleMetadata::EstimatedGammaShape { shape },
        &POSITIVE,
        move |y, eta| -shape * (y * (-eta).exp() + eta),
    )
    .check();
    let theta = 1.3;
    let negative_binomial = LikelihoodSpec {
        response: ResponseFamily::NegativeBinomial {
            theta,
            theta_fixed: true,
        },
        link: InverseLink::Standard(StandardLink::Log),
    };
    case(
        "negative binomial",
        negative_binomial.response.clone(),
        StandardLink::Log,
        negative_binomial.default_scale_metadata(),
        &COUNTS,
        move |y, eta| y * eta - (y + theta) * (eta.exp() + theta).ln(),
    )
    .check();
    let phi = 3.0;
    let mut beta = case(
        "beta",
        ResponseFamily::Beta { phi },
        StandardLink::Logit,
        LikelihoodScaleMetadata::EstimatedBetaPhi { phi },
        &[0.2, 0.55, 0.1, 0.35, 0.8, 0.45, 0.9, 0.6],
        move |y, eta| {
            let (a, b) = (phi * (-softplus(-eta)).exp(), phi * (-softplus(eta)).exp());
            a * y.ln() + b * (-y).ln_1p() - ln_gamma(a) - ln_gamma(b)
        },
    );
    beta.half_width = 20.0;
    beta.check();
    let (p, phi) = (1.5, 0.8);
    case(
        "Tweedie",
        ResponseFamily::Tweedie { p },
        StandardLink::Log,
        LikelihoodScaleMetadata::EstimatedTweediePhi { phi },
        &[0.0, 1.1, 0.0, 0.9, 2.7, 0.3, 3.9, 1.6],
        move |y, eta| {
            (y * ((1.0 - p) * eta).exp() / (1.0 - p) - ((2.0 - p) * eta).exp() / (2.0 - p)) / phi
        },
    )
    .check();
}

/// The penalty of a profiled Gaussian carries the residual variance that its
/// covariance `σ²(XᵀWX + S)⁻¹` does.
#[test]
fn profiled_gaussian_draws_match_quadrature() {
    let phi = 0.37;
    let known = case(
        "Gaussian",
        ResponseFamily::Gaussian,
        StandardLink::Identity,
        LikelihoodScaleMetadata::FixedDispersion { phi },
        &POSITIVE,
        move |y, eta| -0.5 * (y - eta).powi(2) / phi,
    );
    Case {
        likelihood: GlmLikelihoodSpec {
            spec: known.likelihood.spec.clone(),
            scale: LikelihoodScaleMetadata::ProfiledGaussian,
        },
        dispersion: Dispersion::estimated(phi).expect("dispersion"),
        cov_scale: phi,
        ..known
    }
    .check();
}

/// Separated data with a Jeffreys prior and no penalty: the posterior falls off
/// exponentially, not as a Gaussian, along the separating direction.
#[test]
fn jeffreys_draws_on_separated_data_match_quadrature() {
    let xs = array![-2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0];
    let y = xs.mapv(|x| f64::from(u8::from(x > 0.0)));
    let mut separated = case(
        "Jeffreys logit",
        ResponseFamily::Binomial,
        StandardLink::Logit,
        UNIT,
        y.as_slice().expect("contiguous"),
        |y, eta| y * eta - softplus(eta),
    );
    separated.x.column_mut(1).assign(&xs);
    separated.offset.fill(0.0);
    separated.penalty.fill(0.0);
    separated.jeffreys = true;
    separated.half_width = 30.0;
    separated.check();
}

/// Seconds and effective draws of each sampler on the same posterior.
#[test]
fn samplers_compared_on_larger_fits() {
    use crate::hmc_io::{run_logit_polya_gamma_gibbs, run_nuts_sampling};
    use gam_linalg::faer_ndarray::FaerCholesky;

    for (name, n, p, intercept, poisson, jeffreys) in [
        ("balanced logit", 1000, 10, 0.0, false, false),
        ("rare logit", 5000, 40, -4.0, false, false),
        ("small logit", 300, 60, 0.0, false, false),
        ("large logit", 50_000, 30, -1.0, false, false),
        ("jeffreys logit", 200, 8, -2.0, false, true),
        ("low-count Poisson", 1000, 20, -2.0, true, false),
    ] {
        let mut rng = StdRng::seed_from_u64(5);
        let mut normal = || crate::truncated_gaussian::standard_normal(&mut rng);
        let mut x = Array2::from_shape_fn((n, p), |(_, j)| if j == 0 { 1.0 } else { normal() });
        for j in 2..p {
            let previous = x.column(j - 1).to_owned();
            x.column_mut(j).scaled_add(0.7, &previous);
        }
        let truth = Array1::from_shape_fn(p, |j| {
            if j == 0 { intercept } else { 0.6 * normal() / (p as f64).sqrt() }
        });
        let eta = x.dot(&truth);
        let mut uniform = StdRng::seed_from_u64(6);
        let y = eta.mapv(|eta| {
            let u = uniform.random::<f64>();
            if poisson {
                let (mut count, mut term) = (0.0, (-eta.exp()).exp());
                let mut below = term;
                while u > below && count < 1000.0 {
                    count += 1.0;
                    term *= eta.exp() / count;
                    below += term;
                }
                count
            } else {
                f64::from(u8::from(u < (-softplus(-eta)).exp()))
            }
        });
        let mut penalty = Array2::<f64>::eye(p);
        penalty[[0, 0]] = 0.0;
        let mut mode = Array1::<f64>::zeros(p);
        mode[0] = intercept;
        let mut hessian = Array2::<f64>::zeros((p, p));
        for _ in 0..30 {
            let eta = x.dot(&mode);
            let mean = eta.mapv(|eta| if poisson { eta.exp() } else { (-softplus(-eta)).exp() });
            let curvature = mean.mapv(|m| if poisson { m } else { m * (1.0 - m) });
            let weighted = &x * &curvature.insert_axis(ndarray::Axis(1));
            hessian = x.t().dot(&weighted) + &penalty;
            hessian = (&hessian + &hessian.t()) * 0.5;
            let gradient = x.t().dot(&(&y - &mean)) - penalty.dot(&mode);
            let factor = hessian.cholesky(faer::Side::Lower).expect("SPD Hessian");
            mode += &factor.solvevec(&gradient);
        }
        let likelihood = GlmLikelihoodSpec::canonical(LikelihoodSpec {
            response: if poisson { ResponseFamily::Poisson } else { ResponseFamily::Binomial },
            link: InverseLink::Standard(if poisson { StandardLink::Log } else { StandardLink::Logit }),
        });
        let weights = Array1::<f64>::ones(n);
        let config = NutsConfig {
            n_samples: 1000,
            seed: 9,
        };
        let glm = GlmFlatInputs {
            x: x.view(),
            y: y.view(),
            weights: weights.view(),
            penalty_matrix: penalty.view(),
            mode: mode.view(),
            hessian: hessian.view(),
            likelihood_scale: likelihood.scale.clone(),
            dispersion: Dispersion::UNIT,
            firth_bias_reduction: jeffreys,
            offset: None,
        };
        let mut results: Vec<(&str, f64, NutsResult)> = Vec::new();
        let mut time = |label, run: &dyn Fn() -> Result<NutsResult, String>| {
            let started = std::time::Instant::now();
            let result = run().unwrap_or_else(|error| panic!("{name} {label}: {error}"));
            results.push((label, started.elapsed().as_secs_f64(), result));
        };
        time("split HMC", &|| run_glm_hmc(&glm, likelihood.clone(), &config));
        time("NUTS", &|| {
            run_nuts_sampling(
                glm.x,
                glm.y,
                glm.weights,
                glm.penalty_matrix,
                glm.mode,
                glm.hessian,
                likelihood.clone(),
                glm.dispersion,
                jeffreys,
                None,
                &config,
            )
        });
        if !poisson {
            time("Gibbs", &|| {
                run_logit_polya_gamma_gibbs(
                    glm.x,
                    glm.y,
                    glm.weights,
                    glm.penalty_matrix,
                    glm.mode,
                    jeffreys,
                    &config,
                )
            });
        }
        let reference = &results[0].2;
        for (label, seconds, result) in &results {
            let gap = (&result.posterior_mean - &reference.posterior_mean) / &reference.posterior_std;
            let spread = &result.posterior_std / &reference.posterior_std;
            println!(
                "BENCH {name} n={n} p={p} | {label}: {seconds:.3} s, ess {:.0}, ess/s {:.0}, \
                 rhat {:.4}, warmup {}, acceptance {:?}, max mean gap {:.3} sd, sd ratio \
                 {:.3}..{:.3}",
                result.ess,
                result.ess / seconds,
                result.rhat,
                result.warmup_transitions,
                result.sampler.acceptance_rate(),
                gap.iter().fold(0.0_f64, |m, g| m.max(g.abs())),
                spread.iter().fold(f64::INFINITY, |m, s| m.min(*s)),
                spread.iter().fold(0.0_f64, |m, s| m.max(*s)),
            );
        }
    }
}
