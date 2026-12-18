//! GLM posterior draws against two-dimensional quadrature, family by family.
//! Each log density is written out here, apart from the solver's.

#![cfg(test)]

use super::{
    Cone, GlmFlatInputs, explicit_fit_hessian_for_whitening, jeffreys_log_density_and_gradient,
    resolve_hmc_likelihood, sample_glm_posterior,
};
use crate::draws::{CHAINS, PosteriorSamples, SamplingConfig};
use crate::mixing::worst_rhat_and_ess;
use gam_math::probability::normal_logcdf;
use gam_models::inference::model::SavedLinkWiggleRuntime;
use gam_models::wiggle::CentredWarp;
use gam_problem::types::{
    GlmLikelihoodSpec, InverseLink, LikelihoodScaleMetadata, LikelihoodSpec, LinkComponent,
    LogLikelihoodNormalization, MixtureLinkSpec, ResponseFamily, SasLinkSpec, StandardLink,
};
use gam_solve::estimate::{
    BlockRole, Dispersion, FitGeometry, FitInference, FittedBlock, FittedLinkState,
    UnifiedFitResult, UnifiedFitResultParts, dispersion_from_likelihood,
};
use gam_solve::mixture_link::{state_from_sasspec, state_fromspec};
use gam_solve::pirls::LinearInequalityConstraints;
use ndarray::{Array1, Array2, Array3, array};
use statrs::function::gamma::ln_gamma;

fn softplus(eta: f64) -> f64 {
    eta.max(0.0) + (-eta.abs()).exp().ln_1p()
}

const DRAWS: usize = 4000;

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
    /// The smallest slope the fit allows. It holds the mode.
    floor: Option<f64>,
    /// One row's log density at `(y, η)`, for a unit weight.
    row: Box<dyn Fn(f64, f64) -> f64>,
}

impl Case {
    fn log_posterior(&self, beta: [f64; 2]) -> f64 {
        if self.floor.is_some_and(|floor| beta[1] < floor) {
            return f64::NEG_INFINITY;
        }
        self.log_density(beta)
    }

    /// The log posterior without the floor, which is smooth.
    fn log_density(&self, beta: [f64; 2]) -> f64 {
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

    /// The mode, the negative Hessian there and the maximum of that expansion, by differences
    /// of the log density.
    fn mode_and_precision(&self) -> ([f64; 2], [[f64; 2]; 2], [f64; 2]) {
        let h = 1e-4;
        let mut beta = [0.0, self.floor.unwrap_or(0.0)];
        for _ in 0..200 {
            let f = |a: f64, b: f64| self.log_density([beta[0] + a * h, beta[1] + b * h]);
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
            let newton = [
                (p11 * gradient[0] - p01 * gradient[1]) / det,
                (p00 * gradient[1] - p01 * gradient[0]) / det,
            ];
            let step = if self.floor.is_some() { [gradient[0] / p00, 0.0] } else { newton };
            if step[0].hypot(step[1]) < 1e-6 {
                assert!(self.floor.is_none() || gradient[1] < 0.0, "{}: a free slope", self.name);
                let center = [beta[0] + newton[0], beta[1] + newton[1]];
                return (beta, [[p00, p01], [p01, p11]], center);
            }
            let mut fraction = 1.0;
            let next = loop {
                let trial = [beta[0] + fraction * step[0], beta[1] + fraction * step[1]];
                if self.log_density(trial) > center - 1e-12 {
                    break trial;
                }
                fraction *= 0.5;
                assert!(fraction > 1e-12, "{}: no ascent", self.name);
            };
            beta = next;
        }
        panic!("{}: Newton did not converge", self.name);
    }

    fn draw(
        &self,
        (mode, precision, center): ([f64; 2], [[f64; 2]; 2], [f64; 2]),
        seed: u64,
    ) -> PosteriorSamples {
        let (mode, center) = (Array1::from(mode.to_vec()), Array1::from(center.to_vec()));
        let constraints = self
            .floor
            .map(|floor| LinearInequalityConstraints { a: array![[0.0, 1.0]], b: array![floor] });
        let hessian =
            Array2::from_shape_fn((2, 2), |(i, j)| self.cov_scale * precision[i][j]);
        sample_glm_posterior(
            self.likelihood.spec.clone(),
            &GlmFlatInputs {
                x: &self.x,
                y: self.y.view(),
                weights: self.weights.view(),
                penalty_matrix: self.penalty.view(),
                mode: mode.view(),
                hessian: hessian.view(),
                likelihood_scale: self.likelihood.scale,
                dispersion: self.dispersion,
                firth_bias_reduction: self.jeffreys,
                offset: Some(self.offset.view()),
                cone: constraints
                    .as_ref()
                    .map(|constraints| Cone { constraints, center: &center }),
                warp: None,
            },
            &SamplingConfig {
                n_samples: DRAWS,
                seed,
            },
        )
        .unwrap_or_else(|error| panic!("{}: {error}", self.name))
    }

    /// Compare the mean and spread of β₀, β₁ and β₀ + β₁, and the tails of β₀ and
    /// β₁, with quadrature.
    fn check(&self) {
        let expansion = self.mode_and_precision();
        let (mode, precision, _) = expansion;
        let det = precision[0][0] * precision[1][1] - precision[0][1] * precision[0][1];
        let sd = [
            (precision[1][1] / det).sqrt(),
            (precision[0][0] / det).sqrt(),
        ];
        let cells = 900;
        let peak = self.log_posterior(mode);
        let node = |half_width: f64, axis: usize, k: usize| {
            mode[axis] + sd[axis] * half_width * (2.0 * (k as f64 + 0.5) / cells as f64 - 1.0)
        };
        // Widen the box until the density is negligible all along its edge.
        let mut half_width = 14.0;
        while (0..cells).any(|k| {
            [(0, k), (cells - 1, k), (k, 0), (k, cells - 1)]
                .iter()
                .any(|&(i, j)| {
                    let edge = [node(half_width, 0, i), node(half_width, 1, j)];
                    self.log_posterior(edge) - peak > -14.0
                })
        }) {
            half_width *= 1.25;
            assert!(half_width < 100.0, "{}: no box holds the posterior", self.name);
        }
        let mut mass = 0.0;
        let mut moments = [[0.0_f64; 4]; 3];
        let mut marginals = Array2::<f64>::zeros((2, cells));
        for i in 0..cells {
            for j in 0..cells {
                let beta = [node(half_width, 0, i), node(half_width, 1, j)];
                let density = (self.log_posterior(beta) - peak).exp();
                mass += density;
                marginals[[0, i]] += density;
                marginals[[1, j]] += density;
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
        let functional = |k: usize, row: ndarray::ArrayView1<'_, f64>| match k {
            0 => row[0] - mode[0],
            1 => row[1] - mode[1],
            _ => row[0] + row[1] - mode[0] - mode[1],
        };
        // The exact mass below the first cell edge past each level.
        let mut tails = Vec::new();
        for axis in 0..2 {
            for level in [0.025, 0.975] {
                let (mut below, mut k) = (0.0, 0);
                while below < level {
                    below += marginals[[axis, k]] / mass;
                    k += 1;
                }
                let edge = 0.5 * (node(half_width, axis, k - 1) + node(half_width, axis, k));
                tails.push((axis, edge, below));
            }
        }
        let mut worst = 0.0_f64;
        for seed in [31, 32, 33] {
            let draws = self.draw(expansion, seed);
            assert!(
                draws.converged,
                "{}: rhat {} ess {}",
                self.name, draws.rhat, draws.ess
            );
            // A wrong gradient keeps the target and loses the acceptance.
            let acceptance = draws.sampler.acceptance_rate().expect("a Metropolis test");
            assert!(acceptance > 0.6, "{}: acceptance {acceptance}", self.name);
            let mut compare = |what: &str, expected: f64, spread: f64, values: Array3<f64>| {
                let (_, ess) = worst_rhat_and_ess(values.view());
                let z = (values.mean().expect("draws") - expected) / (spread / ess.sqrt());
                worst = worst.max(z.abs());
                assert!(
                    z.abs() < 5.0,
                    "{} {what}, seed {seed}: z {z}, ess {ess}",
                    self.name
                );
            };
            for &(axis, edge, below) in &tails {
                let values = Array3::from_shape_fn((CHAINS, DRAWS, 1), |(c, d, _)| {
                    f64::from(u8::from(draws.samples[[c * DRAWS + d, axis]] < edge))
                });
                let spread = (below * (1.0 - below)).sqrt();
                compare(&format!("mass of beta {axis} below {edge}"), below, spread, values);
            }
            for (k, moment) in moments.iter().enumerate() {
                let [m1, m2, m3, m4] = moment.map(|total| total / mass);
                let variance = m2 - m1 * m1;
                let fourth = m4 - 4.0 * m1 * m3 + 6.0 * m1 * m1 * m2 - 3.0 * m1.powi(4);
                // The mean, and the variance as the mean squared deviation from the
                // exact mean, each against its own effective sample size.
                for (what, expected, spread, square) in [
                    ("mean", m1, variance.sqrt(), false),
                    ("variance", variance, (fourth - variance * variance).sqrt(), true),
                ] {
                    let values = Array3::from_shape_fn((CHAINS, DRAWS, 1), |(c, d, _)| {
                        let value = functional(k, draws.samples.row(c * DRAWS + d));
                        if square { (value - m1).powi(2) } else { value }
                    });
                    compare(&format!("functional {k} {what}"), expected, spread, values);
                }
            }
        }
        eprintln!("{}: largest |z| of 30 comparisons {worst:.2}", self.name);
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
        floor: None,
        row: Box::new(row),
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
    case(
        "beta",
        ResponseFamily::Beta { phi },
        StandardLink::Logit,
        LikelihoodScaleMetadata::EstimatedBetaPhi { phi },
        &[0.2, 0.55, 0.1, 0.35, 0.8, 0.45, 0.9, 0.6],
        move |y, eta| {
            let (a, b) = (phi * (-softplus(-eta)).exp(), phi * (-softplus(eta)).exp());
            a * y.ln() + b * (-y).ln_1p() - ln_gamma(a) - ln_gamma(b)
        },
    )
    .check();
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

/// Families and links whose log density is not concave.
#[test]
fn draws_from_non_concave_families_match_quadrature() {
    let responses = [0.7, 1.1, 0.9, 1.4, 1.7, 1.3, 1.9, 1.6];
    let (sigma, nu) = (0.8, 5.0);
    case(
        "Student-t",
        ResponseFamily::StudentT { sigma, nu },
        StandardLink::Identity,
        UNIT,
        &[-0.6, 0.3, -1.1, 0.4, 1.4, 0.2, 0.9, 1.2],
        move |y, eta| -0.5 * (nu + 1.0) * (((y - eta) / sigma).powi(2) / nu).ln_1p(),
    )
    .check();
    let phi = 0.15;
    case(
        "inverse Gaussian, log link",
        ResponseFamily::InverseGaussian,
        StandardLink::Log,
        LikelihoodScaleMetadata::EstimatedDispersion { phi },
        &responses,
        move |y, eta| -0.5 * (y * (-eta).exp() - 1.0).powi(2) / (phi * y),
    )
    .check();
    let phi = 0.3;
    case(
        "Gaussian, log link",
        ResponseFamily::Gaussian,
        StandardLink::Log,
        LikelihoodScaleMetadata::EstimatedDispersion { phi },
        &responses,
        move |y, eta| -0.5 * (y - eta.exp()).powi(2) / phi,
    )
    .check();
    case(
        "cauchit",
        ResponseFamily::Binomial,
        StandardLink::Cauchit,
        UNIT,
        &BINARY,
        |y, eta| {
            let signed = if y > 0.5 { eta } else { -eta };
            (0.5 + signed.atan() / std::f64::consts::PI).ln()
        },
    )
    .check();
}

/// Links with parameters of their own, held at the values a fit would report.
#[test]
fn draws_under_learnable_links_match_quadrature() {
    let with_link = |name, link, row: Box<dyn Fn(f64, f64) -> f64>| {
        let mut case = case(name, ResponseFamily::Binomial, StandardLink::Logit, UNIT, &BINARY, row);
        case.likelihood.spec.link = link;
        case.check();
    };
    let (epsilon, log_delta) = (0.3_f64, -0.2_f64);
    let sas = SasLinkSpec {
        initial_epsilon: epsilon,
        initial_log_delta: log_delta,
    };
    with_link(
        "sinh-arcsinh link",
        InverseLink::Sas(state_from_sasspec(sas).expect("SAS state")),
        Box::new(move |y, eta| {
            let z = (log_delta.exp() * eta.asinh() + epsilon).sinh();
            normal_logcdf(if y > 0.5 { z } else { -z })
        }),
    );
    let blend = MixtureLinkSpec {
        components: vec![LinkComponent::Logit, LinkComponent::Probit],
        initial_rho: array![0.4],
    };
    let logit_share = 1.0 / (1.0 + (-0.4_f64).exp());
    with_link(
        "logit and probit blend",
        InverseLink::Mixture(state_fromspec(&blend).expect("blended state")),
        Box::new(move |y, eta| {
            let signed = if y > 0.5 { eta } else { -eta };
            (logit_share * (-softplus(-signed)).exp()
                + (1.0 - logit_share) * normal_logcdf(signed).exp())
            .ln()
        }),
    );
}

/// A slope held at its lower limit, by data that fall. The mode is an edge between two cells of
/// the quadrature, so the floor cuts none. A normal distribution cut at the floor is not this
/// posterior: with two events in ten rows it puts the intercept half a standard deviation too
/// high, with four fifths of its spread.
#[test]
fn draws_above_a_floor_match_quadrature() {
    let falling: Vec<f64> = COUNTS.iter().rev().copied().collect();
    let poisson = |y: f64, eta: f64| y * eta - eta.exp();
    let link = StandardLink::Log;
    let mut counts = case("falling counts", ResponseFamily::Poisson, link, UNIT, &falling, poisson);
    counts.floor = Some(0.0);
    counts.check();
    let two = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    let mut few = case("two events", ResponseFamily::Poisson, link, UNIT, &two, poisson);
    few.floor = Some(0.0);
    few.penalty.fill(0.0);
    few.check();
    let falling: Vec<f64> = BINARY.iter().rev().copied().collect();
    let mut logit = case(
        "falling logit",
        ResponseFamily::Binomial,
        StandardLink::Logit,
        UNIT,
        &falling,
        |y, eta| y * eta - softplus(eta),
    );
    logit.floor = Some(0.0);
    logit.check();
}

/// A learned link bends the index `u` to `u + h(u)`. Over one span of knots its warp has one
/// coefficient, between two walls that keep the link from falling.
#[test]
fn draws_of_a_learned_link_match_quadrature() {
    let knots = vec![-5.0, -3.0, -1.0, 1.0, 3.0, 5.0];
    let warp = CentredWarp::new(&Array1::from_vec(knots.clone()), 2).expect("a warp");
    assert_eq!(warp.width(), 1);
    let link = SavedLinkWiggleRuntime { knots, degree: 2, beta: vec![0.0], centred: true };
    let walls = link.never_falling().expect("the walls of the warp");
    let constraints = LinearInequalityConstraints {
        a: Array2::from_shape_fn((walls.b.len(), 2), |(row, column)| {
            if column == 1 { walls.a[[row, 0]] } else { 0.0 }
        }),
        b: walls.b.clone(),
    };
    let bounds = walls.a.column(0).to_owned();
    let limit = |rising: bool| {
        let rows = bounds.iter().zip(&walls.b).filter(|(a, _)| (**a > 0.0) == rising);
        rows.map(|(a, b)| b / a).fold(None, |worst: Option<f64>, bound| {
            Some(worst.map_or(bound, |w| if rising { w.max(bound) } else { w.min(bound) }))
        })
    };
    let (low, high) = (limit(true).expect("a lower wall"), limit(false).expect("an upper wall"));

    let y = array![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0];
    let n = y.len();
    let x = Array2::from_shape_fn((n, 1), |(i, _)| -2.5 + 5.0 * i as f64 / (n - 1) as f64);
    let penalty = array![[0.5, 0.0], [0.0, 0.1]];
    let rows = |slope: f64| {
        let index = x.column(0).mapv(|x| slope * x);
        let bends = warp.basis(index.view(), 0).expect("the warp").column(0).to_owned();
        (index, bends)
    };
    let density = |(index, bends): &(Array1<f64>, Array1<f64>), slope: f64, bend: f64| -> f64 {
        let likelihood: f64 = (0..n)
            .map(|i| index[i] + bend * bends[i])
            .zip(&y)
            .map(|(eta, y)| y * eta - softplus(eta))
            .sum();
        likelihood - 0.5 * (penalty[[0, 0]] * slope * slope + penalty[[1, 1]] * bend * bend)
    };
    let cells = 800;
    let slope_at = |i: usize| -9.0 + 18.0 * (i as f64 + 0.5) / cells as f64;
    let bend_at = |j: usize| low + (high - low) * (j as f64 + 0.5) / cells as f64;
    let mut grid = Array2::<f64>::zeros((cells, cells));
    for (i, mut line) in grid.rows_mut().into_iter().enumerate() {
        let slope = slope_at(i);
        let at = rows(slope);
        for (j, cell) in line.iter_mut().enumerate() {
            *cell = density(&at, slope, bend_at(j));
        }
    }
    let ((i, j), &peak) = grid
        .indexed_iter()
        .max_by(|one, other| one.1.total_cmp(other.1))
        .expect("a grid");
    for edge in [grid.row(0), grid.row(cells - 1)] {
        assert!(edge.iter().all(|value| value - peak < -14.0), "the grid cuts the posterior");
    }
    let mode = array![slope_at(i), bend_at(j)];
    let h = 1e-3;
    let near = |a: f64, b: f64| {
        let slope = mode[0] + a * h;
        density(&rows(slope), slope, mode[1] + b * h)
    };
    let mixed = near(1.0, 1.0) - near(1.0, -1.0) - near(-1.0, 1.0) + near(-1.0, -1.0);
    let straight = |plus: f64, minus: f64| (2.0 * near(0.0, 0.0) - plus - minus) / (h * h);
    let hessian = array![
        [straight(near(1.0, 0.0), near(-1.0, 0.0)), -mixed / (4.0 * h * h)],
        [-mixed / (4.0 * h * h), straight(near(0.0, 1.0), near(0.0, -1.0))],
    ];

    let likelihood = GlmLikelihoodSpec {
        spec: LikelihoodSpec {
            response: ResponseFamily::Binomial,
            link: InverseLink::Standard(StandardLink::Logit),
        },
        scale: UNIT,
    };
    let dispersion = dispersion_from_likelihood(&likelihood, None).expect("a dispersion");
    let draws = sample_glm_posterior(
        likelihood.spec,
        &GlmFlatInputs {
            x: &x,
            y: y.view(),
            weights: Array1::ones(n).view(),
            penalty_matrix: penalty.view(),
            mode: mode.view(),
            hessian: hessian.view(),
            likelihood_scale: UNIT,
            dispersion,
            firth_bias_reduction: false,
            offset: None,
            cone: Some(Cone { constraints: &constraints, center: &mode }),
            warp: Some(&warp),
        },
        &SamplingConfig { n_samples: DRAWS, seed: 34 },
    )
    .expect("draws of a learned link");
    assert!(draws.converged, "rhat {} ess {}", draws.rhat, draws.ess);
    let acceptance = draws.sampler.acceptance_rate().expect("a Metropolis test");
    assert!(acceptance > 0.6, "acceptance {acceptance}");
    let inside = |bend: &f64| *bend > low - 1e-9 && *bend < high + 1e-9;
    assert!(draws.samples.column(1).iter().all(inside), "a draw has a falling link");

    let weights = grid.mapv(|value| (value - peak).exp());
    let mass = weights.sum();
    // An edge between two cells.
    let middle = 0.5 * (low + high);
    let functionals: [(&str, &dyn Fn(f64, f64) -> f64); 5] = [
        ("slope", &|slope, _| slope),
        ("bend", &|_, bend| bend),
        ("square of the slope", &|slope, _| slope * slope),
        ("square of the bend", &|_, bend| bend * bend),
        ("mass of the upper bends", &|_, bend| f64::from(u8::from(bend > middle))),
    ];
    for (what, of) in functionals {
        let average = |of: &dyn Fn(f64, f64) -> f64| {
            let total: f64 = weights
                .indexed_iter()
                .map(|((i, j), weight)| weight * of(slope_at(i), bend_at(j)))
                .sum();
            total / mass
        };
        let exact = average(of);
        let spread = average(&|slope, bend| (of(slope, bend) - exact).powi(2)).sqrt();
        let values = Array3::from_shape_fn((CHAINS, DRAWS, 1), |(c, d, _)| {
            let row = draws.samples.row(c * DRAWS + d);
            of(row[0], row[1])
        });
        let (_, ess) = worst_rhat_and_ess(values.view());
        let z = (values.mean().expect("draws") - exact) / (spread / ess.sqrt());
        assert!(z.abs() < 5.0, "{what}: {z} errors from {exact}, ess {ess}");
    }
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
    separated.check();
}

fn exact_eta_geometry(
    likelihood: &GlmLikelihoodSpec,
    y: &Array1<f64>,
    weights: &Array1<f64>,
    eta: &Array1<f64>,
) -> Result<(f64, Array1<f64>), String> {
    let mut score = Array1::zeros(eta.len());
    let value = gam_solve::pirls::eta_log_likelihood_value_and_score_into(
        y.view(),
        eta,
        likelihood,
        &likelihood.spec.link,
        weights.view(),
        &mut score,
    )
    .map_err(|error| error.to_string())?;
    Ok((value, score))
}

fn hmc_test_fit(
    blocks: Vec<FittedBlock>,
    inference: Option<FitInference>,
    geometry: Option<FitGeometry>,
) -> UnifiedFitResult {
    let lambdas = Array1::zeros(0);
    UnifiedFitResult::try_from_parts(UnifiedFitResultParts {
        blocks,
        training_sample_size: 16,
        training_response_fingerprint: None,
        log_lambdas: lambdas.clone(),
        lambdas,
        likelihood_family: Some(LikelihoodSpec::new(
            ResponseFamily::Gaussian,
            InverseLink::Standard(StandardLink::Identity),
        )),
        likelihood_scale: LikelihoodScaleMetadata::ProfiledGaussian,
        log_likelihood_normalization: LogLikelihoodNormalization::Full,
        log_likelihood: -1.0,
        deviance: 2.0,
        reml_score: Some(0.0),
        stable_penalty_term: 0.0,
        penalized_objective: Some(0.0),
        // Fixed-fit semantics (outer_iterations = 0): these hand-built
        // fixtures carry no analytic stationarity certificate, and the
        // #2255 assembly gate correctly refuses an
        // iterations-ran-but-uncertified state. The fixtures never
        // exercised an outer search; declaring them fixed-ρ fits states
        // what they actually are.
        outer_iterations: 0,
        outer_converged: true,
        outer_gradient_norm: None,
        standard_deviation: 1.0,
        covariance_conditional: None,
        covariance_corrected: None,
        inference,
        fitted_link: FittedLinkState::Standard(None),
        geometry,
        block_states: Vec::new(),
        pirls_status: gam_solve::pirls::PirlsStatus::Converged,
        max_abs_eta: 0.0,
        constraint_kkt: None,
        artifacts: Default::default(),
        inner_cycles: 0,
    })
    .expect("valid HMC handoff test fit")
}

#[test]
fn hmc_whitening_consumes_standard_fit_inference_hessian() {
    let hessian = array![[2.0, 0.1], [0.1, 1.6]];
    let fit = hmc_test_fit(
        vec![FittedBlock {
            beta: array![0.05, -0.1],
            role: BlockRole::Mean,
            edf: 2.0,
            lambdas: Array1::zeros(0),
        }],
        Some(FitInference {
            edf_by_block: vec![],
            penalty_block_trace: vec![],
            edf_rank_bound: Vec::new(),
            edf_total: 2.0,
            smoothing_correction: None,
            smoothing_correction_method: None,
            smoothing_correction_first_order: None,
            smoothing_correction_absence: None,
            penalized_hessian: hessian.clone().into(),
            dispersion: Dispersion::UNIT,
            factorized_standard_errors: None,
            smoothing_correction_factorized: None,
            beta_covariance_frequentist: None,
            coefficient_influence: None,
            weighted_gram: None,
            identified_subspace: None,
        }),
        None,
    );

    let explicit = explicit_fit_hessian_for_whitening(&fit, 2, "standard fit")
        .expect("standard fit exports explicit Hessian");
    assert_eq!(explicit, &hessian);
}

#[test]
fn hmc_whitening_consumes_blockwise_geometry_hessian() {
    let hessian = array![[3.0, 0.2], [0.2, 2.0]];
    let fit = hmc_test_fit(
        vec![
            FittedBlock {
                beta: array![0.1],
                role: BlockRole::Location,
                edf: 1.0,
                lambdas: Array1::zeros(0),
            },
            FittedBlock {
                beta: array![-0.2],
                role: BlockRole::Scale,
                edf: 1.0,
                lambdas: Array1::zeros(0),
            },
        ],
        None,
        Some(FitGeometry {
            coefficient_gauge: gam_problem::Gauge::identity(&[1, 1]),
            penalized_hessian: hessian.clone().into(),
            constrained_posterior: None,
            working: None,
        }),
    );

    let explicit = explicit_fit_hessian_for_whitening(&fit, 2, "blockwise fit")
        .expect("blockwise fit exports materialized Hessian");
    assert_eq!(explicit, &hessian);
}

#[test]
fn hmc_whitening_rejects_covariance_only_fit_without_synthesizing_hessian() {
    let fit = UnifiedFitResult::try_from_parts(UnifiedFitResultParts {
        blocks: vec![FittedBlock {
            beta: array![0.0],
            role: BlockRole::Mean,
            edf: 1.0,
            lambdas: Array1::zeros(0),
        }],
        training_sample_size: 16,
        training_response_fingerprint: None,
        log_lambdas: Array1::zeros(0),
        lambdas: Array1::zeros(0),
        likelihood_family: Some(LikelihoodSpec::new(
            ResponseFamily::Gaussian,
            InverseLink::Standard(StandardLink::Identity),
        )),
        likelihood_scale: LikelihoodScaleMetadata::ProfiledGaussian,
        log_likelihood_normalization: LogLikelihoodNormalization::Full,
        log_likelihood: -1.0,
        deviance: 2.0,
        reml_score: Some(0.0),
        stable_penalty_term: 0.0,
        penalized_objective: Some(0.0),
        // Fixed-fit semantics (outer_iterations = 0): these hand-built
        // fixtures carry no analytic stationarity certificate, and the
        // #2255 assembly gate correctly refuses an
        // iterations-ran-but-uncertified state. The fixtures never
        // exercised an outer search; declaring them fixed-ρ fits states
        // what they actually are.
        outer_iterations: 0,
        outer_converged: true,
        outer_gradient_norm: None,
        standard_deviation: 1.0,
        covariance_conditional: Some(array![[0.5]]),
        covariance_corrected: None,
        inference: None,
        fitted_link: FittedLinkState::Standard(None),
        geometry: None,
        block_states: Vec::new(),
        pirls_status: gam_solve::pirls::PirlsStatus::Converged,
        max_abs_eta: 0.0,
        constraint_kkt: None,
        artifacts: Default::default(),
        inner_cycles: 0,
    })
    .expect("covariance-only fit can exist for prediction");

    let err = explicit_fit_hessian_for_whitening(&fit, 1, "covariance-only fit")
        .expect_err("HMC must not invert covariance as a Hessian fallback");
    assert!(
        err.contains("missing an explicit penalized Hessian"),
        "unexpected error: {err}"
    );
}

#[test]
fn exact_hmc_family_tails_are_finite_when_the_surface_is_representable() {
    let tail_cases = [
        (
            GlmLikelihoodSpec::canonical(LikelihoodSpec::poisson_log()),
            array![0.0],
            array![-1000.0],
        ),
        (
            GlmLikelihoodSpec::canonical(LikelihoodSpec::new(
                ResponseFamily::Binomial,
                InverseLink::Standard(StandardLink::Probit),
            )),
            array![1.0],
            array![-30.0],
        ),
        (
            GlmLikelihoodSpec::canonical(LikelihoodSpec::new(
                ResponseFamily::Binomial,
                InverseLink::Standard(StandardLink::CLogLog),
            )),
            array![1.0],
            array![-1000.0],
        ),
        (
            GlmLikelihoodSpec {
                spec: LikelihoodSpec::new(
                    ResponseFamily::Gamma,
                    InverseLink::Standard(StandardLink::Log),
                ),
                scale: LikelihoodScaleMetadata::FixedGammaShape { shape: 1.0 },
            },
            array![1.0],
            array![1.0e308],
        ),
        (
            GlmLikelihoodSpec {
                spec: LikelihoodSpec::new(
                    ResponseFamily::NegativeBinomial {
                        theta: 1.0,
                        theta_fixed: true,
                    },
                    InverseLink::Standard(StandardLink::Log),
                ),
                scale: LikelihoodScaleMetadata::FixedNegBinTheta { theta: 1.0 },
            },
            array![2.0],
            array![1.0e308],
        ),
        (
            GlmLikelihoodSpec {
                spec: LikelihoodSpec::new(
                    ResponseFamily::Beta { phi: 8.0 },
                    InverseLink::Standard(StandardLink::Logit),
                ),
                scale: LikelihoodScaleMetadata::EstimatedBetaPhi { phi: 8.0 },
            },
            array![0.2],
            array![-1000.0],
        ),
    ];
    for (likelihood, y, eta) in tail_cases {
        let (value, score) = exact_eta_geometry(&likelihood, &y, &array![1.0], &eta)
            .unwrap_or_else(|error| {
                panic!(
                    "{} tail should be representable: {error}",
                    likelihood.spec.pretty_name()
                )
            });
        assert!(value.is_finite());
        assert!(score[0].is_finite());
    }
}

#[test]
fn hmc_scale_resolution_rejects_inconsistent_metadata_without_defaults() {
    let inconsistent_nb = GlmLikelihoodSpec {
        spec: LikelihoodSpec::new(
            ResponseFamily::NegativeBinomial {
                theta: 2.0,
                theta_fixed: true,
            },
            InverseLink::Standard(StandardLink::Log),
        ),
        scale: LikelihoodScaleMetadata::FixedNegBinTheta { theta: 3.0 },
    };
    assert!(
        resolve_hmc_likelihood(
            inconsistent_nb,
            Dispersion::UNIT,
        )
        .is_err()
    );

    let unresolved_gamma = GlmLikelihoodSpec {
        spec: LikelihoodSpec::new(
            ResponseFamily::Gamma,
            InverseLink::Standard(StandardLink::Log),
        ),
        scale: LikelihoodScaleMetadata::Unspecified,
    };
    assert!(
        resolve_hmc_likelihood(
            unresolved_gamma,
            Dispersion::UNIT,
        )
        .is_err()
    );
}

#[test]
fn cloglog_log_mu_uses_complementary_loglog_inverse_link() {
    let eta = -1.0_f64;
    let likelihood = GlmLikelihoodSpec::canonical(LikelihoodSpec::new(
        ResponseFamily::Binomial,
        InverseLink::Standard(StandardLink::CLogLog),
    ));
    let (ll_y1, score) =
        exact_eta_geometry(&likelihood, &array![1.0], &array![1.0], &array![eta])
            .expect("valid eta");
    let residual_y1 = score[0];
    let expected = (1.0 - (-eta.exp()).exp()).ln();
    let wrong_log_one_minus_exp_eta = (1.0 - eta.exp()).ln();

    assert!((ll_y1 - expected).abs() < 1e-14);
    assert!((ll_y1 - wrong_log_one_minus_exp_eta).abs() > 0.5);

    let eps = 1e-6;
    let (lp, _) =
        exact_eta_geometry(&likelihood, &array![1.0], &array![1.0], &array![eta + eps])
            .expect("valid eta");
    let (lm, _) =
        exact_eta_geometry(&likelihood, &array![1.0], &array![1.0], &array![eta - eps])
            .expect("valid eta");
    let fd = (lp - lm) / (2.0 * eps);
    assert!(
        (residual_y1 - fd).abs() < 1e-9,
        "cloglog residual is not the derivative of log μ: analytic={residual_y1}, fd={fd}"
    );
}

#[test]
fn finite_eta_beyond_the_old_support_window_keeps_its_valid_log_density() {
    // A Poisson row with y = 0 at η = −701 has log-likelihood
    // −exp(−701) ≈ 0 — a perfectly valid, essentially maximal density.
    // The old hard-coded ±700 window declared it impossible (−∞),
    // truncating the sampled posterior at an arbitrary boundary.
    let poisson = GlmLikelihoodSpec::canonical(LikelihoodSpec::poisson_log());
    let (ll, score) =
        exact_eta_geometry(&poisson, &array![0.0], &array![1.0], &array![-701.0])
            .expect("representable Poisson tail");
    assert!(
        ll.is_finite() && ll.abs() < 1e-300,
        "Poisson y=0, eta=-701 must keep its ~0 log-density, got {ll}"
    );
    assert!(score[0].is_finite());

    // Deep cloglog left tail: exp(η) underflows below η ≈ −745, but the
    // exact limits are log μ → η and d(log μ)/dη → 1.
    let cloglog = GlmLikelihoodSpec::canonical(LikelihoodSpec::new(
        ResponseFamily::Binomial,
        InverseLink::Standard(StandardLink::CLogLog),
    ));
    let (ll_tail, score_tail) =
        exact_eta_geometry(&cloglog, &array![1.0], &array![1.0], &array![-750.0])
            .expect("finite eta is valid");
    let res_tail = score_tail[0];
    assert!(
        (ll_tail - (-750.0)).abs() < 1e-9,
        "cloglog log-density must approach eta in the deep left tail, got {ll_tail}"
    );
    assert!((res_tail - 1.0).abs() < 1e-9, "residual limit is 1");

    // Genuine binary64 exhaustion (y > 0 against an overflowing mean) is
    // still rejected as −∞ with a zero gradient.
    assert!(
        exact_eta_geometry(&poisson, &array![3.0], &array![1.0], &array![710.0]).is_err(),
        "unrepresentable Poisson tail must fail atomically"
    );
}

#[test]
fn firth_jeffreys_logit_is_finite_for_rank_deficient_design() {
    let x = array![
        [1.0, -0.5, 1.0],
        [1.0, 0.3, 1.0],
        [1.0, 0.8, 1.0],
        [1.0, -1.2, 1.0],
    ];
    let weights = array![1.0, 2.0, 0.5, 1.5];
    let eta = array![0.2, -0.1, 0.4, -0.3];

    let (value, grad) = jeffreys_log_density_and_gradient(
        &InverseLink::Standard(StandardLink::Logit),
        &x,
        weights.view(),
        &eta,
    )
    .expect("firth");

    assert!(value.is_finite());
    assert_eq!(grad.len(), x.ncols());
    assert!(grad.iter().all(|v| v.is_finite()));

    // The Jeffreys term is link-general: at the same eta the probit
    // Fisher weight differs from logit (2/pi vs 1/4 at eta = 0), so the
    // determinants must differ — a hard-coded logit correction would
    // make these equal (finding 19, #2245).
    let (value_probit, grad_probit) = jeffreys_log_density_and_gradient(
        &InverseLink::Standard(StandardLink::Probit),
        &x,
        weights.view(),
        &eta,
    )
    .expect("probit firth");
    assert!(value_probit.is_finite());
    assert!(
        (value_probit - value).abs() > 1e-6,
        "probit and logit Jeffreys log-determinants must differ: {value_probit} vs {value}"
    );
    assert!(grad_probit.iter().all(|v| v.is_finite()));
}

#[test]
fn a_jeffreys_prior_without_a_fisher_weight_jet_is_refused() {
    let x = array![[1.0, 0.2], [1.0, -0.1], [1.0, 1.2], [1.0, -0.7]];
    let y = array![1.0, 2.0, 0.0, 3.0];
    let w = array![1.0, 1.0, 1.0, 1.0];
    let penalty = array![[0.2, 0.0], [0.0, 0.4]];
    let mode = array![0.0, 0.0];
    let hessian = array![[1.5, 0.1], [0.1, 1.2]];
    let cfg = SamplingConfig {
        n_samples: 20,
        seed: 111,
    };

    let err = match sample_glm_posterior(
        LikelihoodSpec {
            response: ResponseFamily::Poisson,
            link: InverseLink::Standard(StandardLink::Log),
        },
        &GlmFlatInputs {
            x: &x,
            y: y.view(),
            weights: w.view(),
            penalty_matrix: penalty.view(),
            mode: mode.view(),
            hessian: hessian.view(),
            likelihood_scale: LikelihoodScaleMetadata::FixedDispersion { phi: 1.0 },
            dispersion: Dispersion::UNIT,
            firth_bias_reduction: true,
            offset: None,
            cone: None,
            warp: None,
        },
        &cfg,
    ) {
        Ok(_) => panic!("Poisson Firth should be rejected explicitly"),
        Err(err) => err,
    };

    assert!(
        err.contains("the Jeffreys prior requires a Binomial inverse link"),
        "unexpected error: {err}"
    );
}

#[test]
fn too_few_draws_for_the_diagnostics_are_refused() {
    // #399: split R-hat and ESS need four draws per chain.
    let x = array![[1.0], [1.0], [1.0]];
    let y = array![0.5, -0.5, 1.0];
    let weights = array![1.0, 1.0, 1.0];
    let penalty = array![[0.25]];
    let mode = array![0.0];
    let hessian = array![[1.25]];

    for bad_samples in [0usize, 1, 2, 3] {
        let cfg = SamplingConfig {
            n_samples: bad_samples,
            seed: 222,
        };

        let err = sample_glm_posterior(
            LikelihoodSpec {
                response: ResponseFamily::Gaussian,
                link: InverseLink::Standard(StandardLink::Identity),
            },
            &GlmFlatInputs {
                x: &x,
                y: y.view(),
                weights: weights.view(),
                penalty_matrix: penalty.view(),
                mode: mode.view(),
                hessian: hessian.view(),
                likelihood_scale: UNIT,
                dispersion: Dispersion::UNIT,
                firth_bias_reduction: false,
                offset: None,
                cone: None,
                warp: None,
            },
            &cfg,
        )
        .expect_err("too-few samples must be rejected before sampling");

        assert!(
            err.contains("n_samples must be >= 4"),
            "n_samples={bad_samples} gave unexpected error: {err}"
        );
    }
}
