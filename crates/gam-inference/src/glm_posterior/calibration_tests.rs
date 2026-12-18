//! Simulation-based calibration (Talts et al. 2018) of the GLM posterior draws.
//!
//! When coefficients are drawn from the prior and responses from the coefficients,
//! the rank of a true coefficient among its posterior draws is uniform, at any
//! dimension and however far the posterior is from its Laplace approximation.

#![cfg(test)]

use super::{GlmFlatInputs, GlmPosterior, tests::draw};
use crate::draws::{PosteriorSamples, SamplingConfig};
use crate::truncated_gaussian::standard_normal;
use gam_linalg::faer_ndarray::FaerCholesky;
use gam_linalg::triangular::{back_substitution_lower_transpose, cholesky_solve_vector};
use gam_problem::types::{
    GlmLikelihoodSpec, InverseLink, LikelihoodScaleMetadata, LikelihoodSpec, ResponseFamily,
    StandardLink,
};
use gam_solve::estimate::dispersion_from_likelihood;
use ndarray::{Array1, Array2, Axis, concatenate};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use statrs::distribution::{ChiSquared, ContinuousCDF};

/// A canonical-link GLM with the Gaussian prior `N(0, penalty⁻¹)`.
struct Model {
    name: &'static str,
    response: ResponseFamily,
    x: Array2<f64>,
    offset: Array1<f64>,
    penalty: Array2<f64>,
}

impl Model {
    /// `b(η)`, `b′(η)` and `b″(η)` of the density `exp(yη − b(η))`.
    fn cumulant(&self, eta: f64) -> (f64, f64, f64) {
        if self.response == ResponseFamily::Poisson {
            let mean = eta.exp();
            (mean, mean, mean)
        } else {
            let mean = (1.0 + (-eta).exp()).recip();
            (eta.max(0.0) + (-eta.abs()).exp().ln_1p(), mean, mean * (1.0 - mean))
        }
    }

    fn log_posterior(&self, y: &Array1<f64>, beta: &Array1<f64>) -> (f64, Array1<f64>) {
        let eta = self.x.dot(beta) + &self.offset;
        let fit = (y * &eta).sum() - eta.mapv(|eta| self.cumulant(eta).0).sum();
        let shrinkage = self.penalty.dot(beta);
        let score = y - &eta.mapv(|eta| self.cumulant(eta).1);
        (
            fit - 0.5 * beta.dot(&shrinkage),
            self.x.t().dot(&score) - shrinkage,
        )
    }

    fn mode_and_hessian(&self, y: &Array1<f64>) -> (Array1<f64>, Array2<f64>) {
        let mut beta = Array1::<f64>::zeros(self.x.ncols());
        loop {
            let (value, gradient) = self.log_posterior(y, &beta);
            let eta = self.x.dot(&beta) + &self.offset;
            let weights = eta.mapv(|eta| self.cumulant(eta).2).insert_axis(Axis(1));
            let hessian = self.x.t().dot(&(&self.x * &weights)) + &self.penalty;
            let lower = hessian.cholesky(faer::Side::Lower).expect("concave").lower_triangular();
            let mut step = cholesky_solve_vector(&lower, &gradient);
            if gradient.dot(&step) < 1e-16 {
                return (beta, hessian);
            }
            while !(self.log_posterior(y, &(&beta + &step)).0 >= value - 1e-9) {
                step *= 0.5;
            }
            beta += &step;
        }
    }

    fn simulate(&self, beta: &Array1<f64>, rng: &mut StdRng) -> Array1<f64> {
        (self.x.dot(beta) + &self.offset).mapv(|eta| {
            let mean = self.cumulant(eta).1;
            if self.response == ResponseFamily::Poisson {
                // The arrivals of a unit-rate process before time `mean`.
                let mut time = 0.0;
                let mut count = -1.0;
                while time <= mean {
                    time -= (1.0 - rng.random::<f64>()).ln();
                    count += 1.0;
                }
                count
            } else {
                f64::from(u8::from(rng.random::<f64>() < mean))
            }
        })
    }

    fn draw(&self, y: &Array1<f64>, n_samples: usize, seed: u64) -> PosteriorSamples {
        let (mode, hessian) = self.mode_and_hessian(y);
        let likelihood = GlmLikelihoodSpec {
            spec: LikelihoodSpec {
                response: self.response.clone(),
                link: InverseLink::Standard(if self.response == ResponseFamily::Poisson {
                    StandardLink::Log
                } else {
                    StandardLink::Logit
                }),
            },
            scale: LikelihoodScaleMetadata::FixedDispersion { phi: 1.0 },
        };
        let ones = Array1::ones(y.len());
        GlmPosterior::new(
            likelihood.spec.clone(),
            GlmFlatInputs {
                x: &self.x,
                y: y.view(),
                weights: ones.view(),
                penalty_matrix: self.penalty.view(),
                likelihood_scale: likelihood.scale,
                dispersion: dispersion_from_likelihood(&likelihood, None).expect("dispersion"),
                firth_bias_reduction: false,
                offset: Some(self.offset.view()),
                warp: None,
            },
        )
        .and_then(|posterior| {
            let config = SamplingConfig { n_samples, seed };
            draw(&posterior, [&mode, &mode], &hessian, None, &config)
        })
        .unwrap_or_else(|error| panic!("{}: {error}", self.name))
    }

    fn check_calibration(&self) {
        let (replicates, bins, kept, stride) = (600, 12, 119, 8);
        let p = self.x.ncols();
        let prior = self.penalty.cholesky(faer::Side::Lower).expect("proper").lower_triangular();
        let mut counts = Array2::<f64>::zeros((p, bins));
        for seed in 0..replicates {
            let mut rng = StdRng::seed_from_u64(seed);
            let normal = Array1::from_shape_fn(p, |_| standard_normal(&mut rng));
            let truth = back_substitution_lower_transpose(&prior, &normal);
            let y = self.simulate(&truth, &mut rng);
            let draws = self.draw(&y, (kept + 1) * stride / 2, seed).samples;
            for j in 0..p {
                let below = (0..kept).filter(|k| draws[[k * stride, j]] < truth[j]).count();
                counts[[j, below * bins / (kept + 1)]] += 1.0;
            }
        }
        let expected = replicates as f64 / bins as f64;
        let law = ChiSquared::new((bins - 1) as f64).expect("degrees of freedom");
        for (j, histogram) in counts.rows().into_iter().enumerate() {
            let distance = histogram.mapv(|count| (count - expected).powi(2) / expected).sum();
            eprintln!("{} coefficient {j}: chi-square {distance:.1}, ranks {histogram}", self.name);
            assert!(
                law.sf(distance) > 1e-5,
                "{} coefficient {j}: ranks {histogram} are not uniform",
                self.name
            );
        }
    }
}

/// Twelve binary rows and a wide prior: most data sets are separated or nearly so.
#[test]
fn draws_for_nearly_separated_logits_are_calibrated() {
    let n = 12;
    Model {
        name: "nearly separated logit",
        response: ResponseFamily::Binomial,
        x: Array2::from_shape_fn((n, 2), |(i, j)| {
            if j == 0 { 1.0 } else { 2.0 * i as f64 / (n - 1) as f64 - 1.0 }
        }),
        offset: Array1::zeros(n),
        penalty: Array2::from_diag(&Array1::from(vec![0.1, 0.02])),
    }
    .check_calibration();
}

/// Counts that are mostly zero in four groups of three, with a wide prior on the
/// group effects. The intercept is only identified through that prior.
#[test]
fn draws_for_sparse_counts_in_few_groups_are_calibrated() {
    let (groups, size) = (4, 3);
    let n = groups * size;
    let levels = Array2::from_shape_fn((n, groups), |(i, g)| f64::from(u8::from(i / size == g)));
    let mut precision = Array1::from_elem(groups + 1, 0.4);
    precision[0] = 1.0;
    Model {
        name: "sparse counts in few groups",
        response: ResponseFamily::Poisson,
        x: concatenate![Axis(1), Array2::ones((n, 1)), levels],
        offset: Array1::from_elem(n, -2.0),
        penalty: Array2::from_diag(&precision),
    }
    .check_calibration();
}
