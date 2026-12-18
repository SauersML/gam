//! The Bernoulli marginal-slope model: `P(Y = 1) = Φ(η)` with `η = a(q, b) + s·b·z`, for the linear
//! predictors `q` of the marginal mean and `b` of the slope in the score `z`.
//!
//! `a = c(b)·q` under the standard-normal latent law, and the root of the calibration equation under
//! a declared empirical one. Under a score warp, a link deviation or a residual repair block the
//! anchor `a` reads more of the coefficients than `(q, b)` (gam#2924).

use crate::predict::linalg::{PredictionCovarianceBackend, block_gradient};
use crate::predict::linear_block::second_design;
use crate::predict::observation::MeanMoments;
use crate::predict::predictor::{
    EtaPosterior, Predictor, ScoreDerivative, add_to, bivariate_expectations, law_mean,
    law_moments,
};
use crate::predict::{BernoulliMarginalSlopePredictor, PredictInput};
use gam_linalg::matrix::DesignMatrix;
use gam_math::probability::{
    normal_cdf, signed_probit_logcdf_and_mills_ratio, standard_normal_quantile_from_log_cdf,
};
use gam_models::family_runtime::{ResolvedFamilyStrategy, strategy_for_spec};
use gam_problem::EstimationError;
use gam_solve::quadrature::GhqValue;
use ndarray::{Array1, Array2, s};
use std::ops::Range;

/// `E[f(row, b, η)]` over the posterior of `(q, b)`, which is exactly bivariate Gaussian, with the
/// anchor solved again at every node.
fn anchored_expectations<R: GhqValue + Send>(
    predictor: &BernoulliMarginalSlopePredictor,
    input: &PredictInput,
    covariance: &PredictionCovarianceBackend<'_>,
    f: impl Fn(usize, f64, f64) -> Result<R, EstimationError> + Sync,
) -> Result<Vec<R>, EstimationError> {
    let kernels = predictor.anchored_row_kernels(input)?;
    let (q, b) = predictor.anchored_primaries(input, &predictor.theta())?;
    let slope = second_design(input)?;
    let width = predictor.theta().len();
    bivariate_expectations(
        covariance,
        [&q, &b],
        |rows| {
            Ok([
                block_gradient(&input.design, rows.clone(), 0, width)?,
                block_gradient(slope, rows, predictor.beta_marginal.len(), width)?,
            ])
        },
        |row, q, b| f(row, b, kernels[row].eta(q, b)?),
    )
}

/// The mean over posterior nodes of a normal tail `Φ(x)` and of its slope `φ(x)·x′`, held as
/// `e^log_scale·(mass, slope)` with the largest node's own tail as the scale, so that their ratio
/// keeps its digits below the least positive `f64`.
struct TailMean {
    log_scale: f64,
    mass: f64,
    slope: f64,
}

impl TailMean {
    /// One node: `Φ(x)` and `φ(x)·rate`.
    fn node(x: f64, rate: f64) -> Self {
        let (log_scale, hazard) = signed_probit_logcdf_and_mills_ratio(x);
        Self { log_scale, mass: 1.0, slope: hazard * rate }
    }
}

impl GhqValue for TailMean {
    fn zero() -> Self {
        Self { log_scale: f64::NEG_INFINITY, mass: 0.0, slope: 0.0 }
    }

    fn addweighted(&mut self, weight: f64, value: Self) {
        let log_scale = self.log_scale.max(value.log_scale);
        let kept = (self.log_scale - log_scale).exp();
        let added = weight * (value.log_scale - log_scale).exp();
        *self = Self {
            log_scale,
            mass: kept * self.mass + added * value.mass,
            slope: kept * self.slope + added * value.slope,
        };
    }

    fn scale(self, factor: f64) -> Self {
        Self { mass: self.mass * factor, slope: self.slope * factor, ..self }
    }
}

/// Whether `η` depends on the coefficients through `(q, b)` alone.
fn anchored(predictor: &BernoulliMarginalSlopePredictor) -> bool {
    !(predictor.has_flexible_runtime() || predictor.has_residual_repair())
}

fn rows_of(input: &PredictInput, rows: Range<usize>) -> Result<PredictInput, EstimationError> {
    let design = |design: &DesignMatrix| {
        block_gradient(design, rows.clone(), 0, design.ncols()).map(DesignMatrix::from)
    };
    let vector = |values: &Array1<f64>| values.slice(s![rows.clone()]).to_owned();
    Ok(PredictInput {
        design: design(&input.design)?,
        offset: vector(&input.offset),
        design_noise: input.design_noise.as_ref().map(design).transpose()?,
        offset_noise: input.offset_noise.as_ref().map(vector),
        auxiliary_scalar: input.auxiliary_scalar.as_ref().map(vector),
        auxiliary_matrix: input
            .auxiliary_matrix
            .as_ref()
            .map(|values| values.slice(s![rows.clone(), ..]).to_owned()),
    })
}

impl Predictor for BernoulliMarginalSlopePredictor {
    fn law(&self) -> ResolvedFamilyStrategy {
        strategy_for_spec(&self.likelihood_family())
    }

    fn coefficients(&self) -> usize {
        self.theta().len()
    }

    fn moved(&self, shift: &Array1<f64>) -> Box<dyn Predictor> {
        let mut moved = self.clone();
        let others = [&mut moved.beta_residual, &mut moved.beta_score_warp, &mut moved.beta_link_dev];
        let others = others.into_iter().flatten().flatten();
        add_to(moved.beta_marginal.iter_mut().chain(&mut moved.beta_slope).chain(others), shift);
        Box::new(moved)
    }

    fn linear_predictor(&self, input: &PredictInput) -> Result<Array1<f64>, EstimationError> {
        self.final_eta_from_theta(input, &self.theta())
    }

    fn gradient(
        &self,
        input: &PredictInput,
        rows: Range<usize>,
    ) -> Result<Array2<f64>, EstimationError> {
        self.final_eta_and_gradient_from_theta(&rows_of(input, rows)?, &self.theta(), true)?
            .1
            .ok_or_else(|| {
                EstimationError::InvalidInput(
                    "bernoulli marginal-slope prediction produced no gradient".to_string(),
                )
            })
    }

    /// `E[Φ(η)]` and, from the same nodes, `E[φ(η)·∂η/∂z]`: the anchor never reads the row's own
    /// score, so `∂η/∂z = s·b·∂ζ/∂z` for the fitted score map `ζ`. Both are averaged in the tail
    /// the centre of `η` points away from, `E[Φ(∓η)]`: with `x = Φ⁻¹(E[Φ(∓η)])` the probit of the
    /// mean is `±x`, and its slope is the ratio of `φ/Φ` averaged over the nodes to `φ/Φ` at `x`.
    /// Where the anchor reads more than `(q, b)` the point is `E[Φ(η)]` over the law of `η`,
    /// first order in the coefficients, and no derivative is reported.
    fn posterior_mean(
        &self,
        posterior: &EtaPosterior<'_>,
    ) -> Result<(Array1<f64>, Option<ScoreDerivative>), EstimationError> {
        if !anchored(self) {
            return Ok((law_mean(&self.law(), posterior)?, None));
        }
        let per_slope: Vec<f64> = self
            .anchored_row_kernels(posterior.input)?
            .iter()
            .map(|kernel| kernel.eta_raw_score_derivative_per_slope())
            .collect();
        let upper = |row: usize| posterior.eta[row] > 0.0;
        let tails = anchored_expectations(self, posterior.input, posterior.covariance, |row, b, eta| {
            Ok(TailMean::node(if upper(row) { -eta } else { eta }, per_slope[row] * b))
        })?;
        let mut mean = Array1::zeros(tails.len());
        let mut derivative = ScoreDerivative { mean: mean.clone(), probit: mean.clone() };
        for (row, TailMean { log_scale, mass, slope }) in tails.into_iter().enumerate() {
            let tail = log_scale.exp() * mass;
            mean[row] = if upper(row) { 1.0 - tail } else { tail };
            derivative.mean[row] = log_scale.exp() * slope;
            let x = standard_normal_quantile_from_log_cdf(log_scale + mass.ln())
                .map_err(EstimationError::InvalidInput)?;
            derivative.probit[row] = slope / mass / signed_probit_logcdf_and_mills_ratio(x).1;
        }
        Ok((mean, Some(derivative)))
    }

    /// The mean over `(q, b)` has the joint covariance of the two instead.
    fn mean_reads_standard_error(&self) -> bool {
        !anchored(self)
    }

    fn posterior_moments(
        &self,
        posterior: &EtaPosterior<'_>,
    ) -> Result<MeanMoments, EstimationError> {
        if !anchored(self) {
            return law_moments(&self.law(), posterior);
        }
        let centre = posterior.eta.mapv(normal_cdf);
        let about = anchored_expectations(self, posterior.input, posterior.covariance, |row, _, eta| {
            let deviation = normal_cdf(eta) - centre[row];
            Ok((deviation, deviation * deviation))
        })?;
        Ok(MeanMoments::about(&centre, &about))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::predict::test_support::{intercepts, mean_fit};
    use crate::predict::{BandRequest, InferenceCovarianceMode, RowTerms, with_posterior};
    use gam_models::bms::LatentMeasureKind;
    use gam_models::inference::model::SavedLatentZNormalization;
    use gam_math::probability::{normal_pdf, standard_normal_quantile};
    use gam_problem::{InverseLink, StandardLink};
    use ndarray::array;

    /// `η = c(b)·q + b·z` with one coefficient each for `q` and `b`.
    fn rigid(q: f64, b: f64) -> BernoulliMarginalSlopePredictor {
        BernoulliMarginalSlopePredictor {
            beta_marginal: array![q],
            beta_slope: array![b],
            beta_score_warp: None,
            beta_link_dev: None,
            base_link: InverseLink::Standard(StandardLink::Probit),
            z_column: "z".to_string(),
            latent_z_normalization: SavedLatentZNormalization { mean: 0.0, sd: 1.0 },
            latent_measure: LatentMeasureKind::StandardNormal,
            baseline_marginal: 0.0,
            baseline_slope: 0.0,
            score_warp_runtime: None,
            link_deviation_runtime: None,
            gaussian_frailty_sd: None,
            prepared_law: Default::default(),
            residual_repair: None,
            beta_residual: None,
            latent_z_conditional_calibration: None,
        }
    }

    /// At a known slope `b` and `q ~ N(q̂, v)` the mean is `Φ(η̂/r)` with `r² = 1 + c(b)²·v`, so its
    /// probit has the slope `b/r` in the score at every score: also where the mean rounds to 1,
    /// and where its smaller tail is below the least positive `f64`.
    #[test]
    fn the_probit_slope_is_exact_far_into_both_tails() {
        let (b, v) = (3.0_f64, 1e-5);
        let predictor = rigid(0.0, b);
        let scores = array![-15.0, -3.5, -0.4, 0.4, 3.5, 15.0];
        let input = PredictInput {
            auxiliary_scalar: Some(scores.clone()),
            ..intercepts(Array1::zeros(6), Array1::zeros(6))
        };
        let fit = mean_fit(predictor.theta(), array![[v, 0.0], [0.0, 1e-14]]);
        let found = with_posterior(&predictor, &fit, None, |posterior| {
            posterior.predict(&input, RowTerms::default())
        })
        .and_then(|prediction| prediction)
        .expect("a prediction");
        let slope = found.score_derivative.expect("a slope");
        let r = (1.0 + (1.0 + b * b) * v).sqrt();
        for (row, &z) in scores.iter().enumerate() {
            let (mean, density) = (normal_cdf(b * z / r), normal_pdf(b * z / r) * b / r);
            assert!((found.mean[row] - mean).abs() <= 1e-10 * mean, "z = {z}");
            assert!((slope.mean[row] - density).abs() <= 1e-10 * density, "z = {z}");
            assert!((slope.probit[row] * r / b - 1.0).abs() <= 1e-10, "z = {z}");
        }
        assert_eq!((found.mean[0], found.mean[4]), (0.0, 1.0));
    }

    /// gam#1049: the band is `Φ(η ± z·SE(η))` with `Var(η) = g·V·gᵀ`, and for a tight posterior the
    /// standard error of the probability is `φ(η)·SE(η)`.
    #[test]
    fn the_band_reads_the_joint_covariance_of_marginal_and_slope_1049() {
        let predictor = BernoulliMarginalSlopePredictor {
            baseline_marginal: 0.1,
            baseline_slope: -0.2,
            ..rigid(0.7, -0.4)
        };
        let input = PredictInput {
            auxiliary_scalar: Some(array![-0.3, 1.2, 0.4]),
            ..intercepts(array![0.0, 0.05, -0.1], array![0.0, -0.1, 0.2])
        };
        let covariance = array![[0.040, 0.010], [0.010, 0.090]] * 1e-6;
        let gradient = predictor.gradient(&input, 0..3).expect("a gradient");
        let bands = BandRequest {
            level: 0.95,
            covariance: InferenceCovarianceMode::Conditional,
            observation: false,
        };
        let fit = mean_fit(predictor.theta(), covariance.clone());
        let found = with_posterior(&predictor, &fit, Some(&bands), |posterior| {
            posterior.predict(&input, RowTerms::default())
        })
        .and_then(|prediction| prediction)
        .expect("a prediction");
        let band = found.credible.expect("a band");
        let z = standard_normal_quantile(0.975).expect("a quantile");
        for row in 0..3 {
            let (g, eta) = (gradient.row(row), found.eta[row]);
            let error = g.dot(&covariance.dot(&g)).sqrt();
            assert!((band.eta_standard_error[row] / error - 1.0).abs() < 1e-12);
            assert!((band.lower[row] - normal_cdf(eta - z * error)).abs() < 1e-14);
            assert!((band.upper[row] - normal_cdf(eta + z * error)).abs() < 1e-14);
            let slope = band.standard_error[row] / error;
            assert!((slope / normal_pdf(eta) - 1.0).abs() < 1e-4, "{slope}");
        }
    }
}
