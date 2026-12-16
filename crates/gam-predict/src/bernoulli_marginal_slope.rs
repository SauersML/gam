//! The Bernoulli marginal-slope model: `P(Y = 1) = Φ(η)` with `η = a(q, b) + s·b·z`, for the linear
//! predictors `q` of the marginal mean and `b` of the slope in the score `z`.
//!
//! `a = c(b)·q` under the standard-normal latent law, and the root of the calibration equation under
//! a declared empirical one. Under a score warp, a link deviation or a residual repair block the
//! anchor `a` reads more of the coefficients than `(q, b)` (gam#2924).

use crate::linalg::{PredictionCovarianceBackend, block_gradient};
use crate::linear_block::second_design;
use crate::observation::MeanMoments;
use crate::predictor::{
    EtaPosterior, Predictor, QUADRATURE, ScoreDerivative, bivariate_expectations, law_moments,
};
use crate::{BernoulliMarginalSlopePredictor, PredictInput};
use gam_linalg::matrix::DesignMatrix;
use gam_math::probability::{normal_cdf, normal_pdf, standard_normal_quantile};
use gam_models::family_runtime::{FamilyStrategy, ResolvedFamilyStrategy, strategy_for_spec};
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
    /// score, so `∂η/∂z = s·b·∂ζ/∂z` for the fitted score map `ζ`, when that is differentiable. Where
    /// the anchor reads more than `(q, b)` the point is `E[Φ(η)]` over the Gaussian law of `η`, first
    /// order in the coefficients, and no derivative is reported.
    fn posterior_mean(
        &self,
        input: &PredictInput,
        posterior: &EtaPosterior<'_>,
    ) -> Result<(Array1<f64>, Option<ScoreDerivative>), EstimationError> {
        if !anchored(self) {
            let law = self.law();
            let mean = posterior
                .eta
                .iter()
                .zip(&posterior.standard_error)
                .map(|(&eta, &error)| law.posterior_mean(&QUADRATURE, eta, error))
                .collect::<Result<Array1<f64>, _>>()?;
            return Ok((mean, None));
        }
        let per_slope: Option<Vec<f64>> = self
            .anchored_row_kernels(input)?
            .iter()
            .map(|kernel| kernel.eta_raw_score_derivative_per_slope())
            .collect();
        let rows = anchored_expectations(self, input, posterior.covariance, |row, b, eta| {
            let score_slope = per_slope.as_ref().map_or(0.0, |per_slope| per_slope[row] * b);
            Ok((normal_cdf(eta), normal_pdf(eta) * score_slope))
        })?;
        let (mean, derivative): (Vec<f64>, Vec<f64>) = rows.into_iter().unzip();
        let score_derivative = per_slope
            .map(|_| {
                let probit = mean
                    .iter()
                    .zip(&derivative)
                    .map(|(&mean, &derivative)| {
                        if mean > 0.0 && mean < 1.0 {
                            standard_normal_quantile(mean)
                                .map(|probit| derivative / normal_pdf(probit))
                                .map_err(EstimationError::InvalidInput)
                        } else {
                            Ok(f64::NAN)
                        }
                    })
                    .collect::<Result<Array1<f64>, _>>()?;
                Ok::<_, EstimationError>(ScoreDerivative {
                    mean: Array1::from(derivative),
                    probit,
                })
            })
            .transpose()?;
        Ok((Array1::from(mean), score_derivative))
    }

    fn posterior_moments(
        &self,
        input: &PredictInput,
        posterior: &EtaPosterior<'_>,
    ) -> Result<MeanMoments, EstimationError> {
        if !anchored(self) {
            return law_moments(&self.law(), posterior);
        }
        let centre = posterior.eta.mapv(normal_cdf);
        let about = anchored_expectations(self, input, posterior.covariance, |row, _, eta| {
            let deviation = normal_cdf(eta) - centre[row];
            Ok((deviation, deviation * deviation))
        })?;
        Ok(MeanMoments::about(&centre, &about))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{intercepts, mean_fit};
    use crate::{BandRequest, InferenceCovarianceMode, RowTerms, with_posterior};
    use gam_models::bms::LatentMeasureKind;
    use gam_models::inference::model::SavedLatentZNormalization;
    use gam_models::inference::predict_io::LatentConditioningSpan;
    use gam_problem::{InverseLink, StandardLink};
    use ndarray::array;

    /// gam#1049: the band is `Φ(η ± z·SE(η))` with `Var(η) = g·V·gᵀ`, and for a tight posterior the
    /// standard error of the probability is `φ(η)·SE(η)`.
    #[test]
    fn the_band_reads_the_joint_covariance_of_marginal_and_slope_1049() {
        let predictor = BernoulliMarginalSlopePredictor {
            beta_marginal: array![0.7],
            beta_slope: array![-0.4],
            beta_score_warp: None,
            beta_link_dev: None,
            base_link: InverseLink::Standard(StandardLink::Probit),
            z_column: "z".to_string(),
            latent_z_normalization: SavedLatentZNormalization { mean: 0.0, sd: 1.0 },
            latent_measure: LatentMeasureKind::StandardNormal,
            baseline_marginal: 0.1,
            baseline_slope: -0.2,
            score_warp_runtime: None,
            link_deviation_runtime: None,
            gaussian_frailty_sd: None,
            latent_z_calibration: None,
            latent_conditioning_span: LatentConditioningSpan::PrimaryDesign,
            residual_repair: None,
            beta_residual: None,
            latent_z_conditional_calibration: None,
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
