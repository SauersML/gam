//! GLM posterior draws against two-dimensional quadrature, family by family.
//! Each log density is written out here, apart from the solver's.

#![cfg(test)]

use super::{GlmFlatInputs, GlmPosterior};
use crate::draws::{CHAINS, PosteriorSampler, PosteriorSamples, SamplingConfig};
use crate::mixing::worst_rhat_and_ess;
use crate::truncated_gaussian::{GaussianReference, sample_reflective_hmc};
use gam_math::probability::normal_logcdf;
use gam_math::special::{digamma, trigamma};
use gam_models::inference::model::SavedLinkWiggleRuntime;
use gam_models::wiggle::CentredWarp;
use gam_problem::types::{
    BetaLogisticState, GlmLikelihoodSpec, InverseLink, LikelihoodScaleMetadata, LikelihoodSpec,
    LinkComponent, MixtureLinkSpec, ResponseFamily, StandardLink,
};
use gam_solve::estimate::{Dispersion, dispersion_from_likelihood};
use gam_solve::mixture_link::state_fromspec;
use gam_solve::pirls::LinearInequalityConstraints;
use ndarray::{Array1, Array2, Array3, array};
use statrs::function::gamma::ln_gamma;

fn softplus(eta: f64) -> f64 {
    eta.max(0.0) + (-eta.abs()).exp().ln_1p()
}

const DRAWS: usize = 4000;

/// Draws of a posterior from its mode, around the expansion `N(center, cov_scale·H⁻¹)`.
pub(super) fn draw(
    posterior: &GlmPosterior<'_>,
    [mode, center]: [&Array1<f64>; 2],
    hessian: &Array2<f64>,
    constraints: Option<&LinearInequalityConstraints>,
    config: &SamplingConfig,
) -> Result<PosteriorSamples, String> {
    let draws = sample_reflective_hmc(
        &GaussianReference {
            center,
            penalized_hessian: hessian,
            sqrt_scale: posterior.cov_scale.sqrt(),
        },
        mode,
        constraints,
        Some(&|| posterior.log_density()),
        config.n_samples,
        config.seed,
    )?;
    let sampler = PosteriorSampler::ReflectiveHmc {
        accepted: draws.accepted,
        proposals: CHAINS * config.n_samples,
    };
    Ok(draws.into_result(sampler))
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
        GlmPosterior::new(
            self.likelihood.spec.clone(),
            GlmFlatInputs {
                x: &self.x,
                y: self.y.view(),
                weights: self.weights.view(),
                penalty_matrix: self.penalty.view(),
                likelihood_scale: self.likelihood.scale,
                dispersion: self.dispersion,
                firth_bias_reduction: self.jeffreys,
                offset: Some(self.offset.view()),
                warp: None,
            },
        )
        .and_then(|posterior| {
            let config = SamplingConfig { n_samples: DRAWS, seed };
            draw(&posterior, [&mode, &center], &hessian, constraints.as_ref(), &config)
        })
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
    // The first shape is 1, so a failure has the probability `(1 − u)^b` at `u = logistic(m + s·η)`,
    // `m` and `s` the mean and the relative spread of the logit of a Beta(1, b) variable.
    let epsilon = 0.3_f64;
    let b = (2.0 * epsilon).exp();
    let location = digamma(1.0) - digamma(b);
    let scale = ((trigamma(1.0) + trigamma(b)) / (2.0 * trigamma(1.0))).sqrt();
    with_link(
        "beta-logistic link",
        InverseLink::BetaLogistic(BetaLogisticState::at(epsilon, epsilon)),
        Box::new(move |y, eta| {
            let failure = -b * softplus(location + scale * eta);
            if y > 0.5 { (-failure.exp_m1()).ln() } else { failure }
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
    let ones = Array1::ones(n);
    let posterior = GlmPosterior::new(
        likelihood.spec,
        GlmFlatInputs {
            x: &x,
            y: y.view(),
            weights: ones.view(),
            penalty_matrix: penalty.view(),
            likelihood_scale: UNIT,
            dispersion,
            firth_bias_reduction: false,
            offset: None,
            warp: Some(&warp),
        },
    )
    .expect("the posterior of a learned link");
    let config = SamplingConfig { n_samples: DRAWS, seed: 34 };
    let draws = draw(&posterior, [&mode, &mode], &hessian, Some(&constraints), &config)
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

#[test]
fn too_few_draws_for_the_diagnostics_are_refused() {
    // #399: split R-hat and ESS need four draws per chain.
    for bad_samples in [0usize, 1, 2, 3] {
        let cfg = SamplingConfig { n_samples: bad_samples, seed: 222 };
        let err = cfg.validate().expect_err("too few draws must be refused");

        assert!(
            err.contains("n_samples must be >= 4"),
            "n_samples={bad_samples} gave unexpected error: {err}"
        );
    }
}
