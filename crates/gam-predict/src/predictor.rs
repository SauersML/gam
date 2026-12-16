//! One prediction path for every model class. A [`Predictor`] names its linear predictor, the
//! gradient of that in the coefficients, and its response law; [`Posterior`] turns them into the
//! posterior-mean point, its credible band and the band of a fresh response.

use crate::covariance::{constrained_law, conditional_covariance, reported_covariance};
use crate::eta_interval::{EtaDomain, transform_eta_interval};
use crate::linalg::{PredictionCovarianceBackend, rowwise_covariances};
use crate::observation::{MeanMoments, ObservationBand, fresh_response_variance, observation_band};
use crate::standard::StandardPredictor;
use crate::{InferenceCovarianceMode, IntervalReference, PredictInput, PredictResult};
use gam_linalg::matrix::DesignMatrix;
use gam_models::family_runtime::{FamilyStrategy, ResolvedFamilyStrategy};
use gam_problem::gauge::Gauge;
use gam_problem::{EstimationError, LikelihoodSpec, LinkFunction, ResponseFamily};
use gam_runtime::resource::prediction_chunk_rows;
use gam_solve::constrained_posterior::{ConstrainedMixtureProjectionLaw, ConstrainedProjectionLaw};
use gam_solve::model_types::UnifiedFitResult;
use gam_solve::quadrature::{GhqValue, QuadratureContext, normal_expectation_2d_projected_result};
use ndarray::{Array1, Array2, ArrayView1};
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use std::array::from_fn;
use std::ops::Range;
use std::sync::LazyLock;

pub(crate) static QUADRATURE: LazyLock<QuadratureContext> = LazyLock::new(QuadratureContext::new);

/// The Gaussian posterior `η ~ N(η̂, SE²)` of every row's linear predictor under one covariance of
/// the coefficients.
pub struct EtaPosterior<'a> {
    pub eta: &'a Array1<f64>,
    pub standard_error: Array1<f64>,
    pub covariance: &'a PredictionCovarianceBackend<'a>,
}

/// `∂/∂z` of a posterior-mean probability `p̄(z) = E_θ[Φ(η(θ, z))]`, `z` the score column as
/// supplied, one entry per row.
#[derive(Clone, Debug)]
pub struct ScoreDerivative {
    /// `p̄′(z) = E_θ[φ(η)·∂η/∂z]`, on the probability scale.
    pub mean: Array1<f64>,
    /// `∂Φ⁻¹(p̄)/∂z = p̄′/φ(Φ⁻¹(p̄))`, on the probit scale. NaN where `p̄` rounds to 0 or 1 and has no
    /// finite probit.
    pub probit: Array1<f64>,
}

/// A fitted model of one response per row.
pub trait Predictor: Sync {
    /// The response's family with the inverse link that carries the linear predictor to its mean.
    fn law(&self) -> ResolvedFamilyStrategy;

    /// The number of coefficients of all blocks, in the fit's order.
    fn coefficients(&self) -> usize;

    /// The argument `η̂` of the inverse link at the fitted coefficients.
    fn linear_predictor(&self, input: &PredictInput) -> Result<Array1<f64>, EstimationError>;

    /// `∂η/∂β` at `rows`, one column per coefficient.
    fn gradient(
        &self,
        input: &PredictInput,
        rows: Range<usize>,
    ) -> Result<Array2<f64>, EstimationError>;

    /// `E[μ]`, and its derivative in the score column of a model that has one.
    fn posterior_mean(
        &self,
        _: &PredictInput,
        posterior: &EtaPosterior<'_>,
    ) -> Result<(Array1<f64>, Option<ScoreDerivative>), EstimationError> {
        let law = self.law();
        let mean = over_rows(posterior.eta.len(), |row| {
            law.posterior_mean(&QUADRATURE, posterior.eta[row], posterior.standard_error[row])
        })?;
        Ok((Array1::from(mean), None))
    }

    /// The posterior moments of `μ` behind a band.
    fn posterior_moments(
        &self,
        _: &PredictInput,
        posterior: &EtaPosterior<'_>,
    ) -> Result<MeanMoments, EstimationError> {
        law_moments(&self.law(), posterior)
    }

    /// `Var(Y)` of a fresh response. The posterior behind its noise term is the one behind
    /// `moments`, so the two terms of the law of total variance are one law's (gam#4326).
    fn fresh_response_variance(
        &self,
        _: &PredictInput,
        _: &EtaPosterior<'_>,
        moments: &MeanMoments,
        fit: &UnifiedFitResult,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<Option<Array1<f64>>, EstimationError> {
        fresh_response_variance(&self.law().family().response, moments, fit, weights)
    }

    /// The fitted standard deviation of a response around its mean, in a model that fits one per
    /// row.
    fn predict_noise_scale(
        &self,
        _: &PredictInput,
    ) -> Result<Option<Array1<f64>>, EstimationError> {
        Ok(None)
    }

    /// `E[σ]` under the posterior of the scale's coefficients.
    fn predict_posterior_mean_noise_scale(
        &self,
        _: &PredictInput,
        _: &UnifiedFitResult,
    ) -> Result<Option<Array1<f64>>, EstimationError> {
        Ok(None)
    }

    /// The fitted dispersion of each row in the units of the response's own family: the negative
    /// binomial `θ`, the Gamma shape, the Beta and the Tweedie `φ`.
    fn predict_dispersion_scale(
        &self,
        _: &PredictInput,
    ) -> Result<Option<Array1<f64>>, EstimationError> {
        Ok(None)
    }

    /// The linear predictor and the mean at the fitted coefficients.
    fn predict_plugin_response(
        &self,
        input: &PredictInput,
    ) -> Result<PredictResult, EstimationError> {
        let eta = self.linear_predictor(input)?;
        let mean = self.law().inverse_link_array(eta.view())?;
        Ok(PredictResult { eta, mean })
    }
}

fn over_rows<T: Send>(
    rows: usize,
    row: impl Fn(usize) -> Result<T, EstimationError> + Sync,
) -> Result<Vec<T>, EstimationError> {
    (0..rows).into_par_iter().map(row).collect()
}

/// The moments of `g⁻¹(η)` over `η ~ N(η̂, SE²)`.
pub(crate) fn law_moments(
    law: &ResolvedFamilyStrategy,
    posterior: &EtaPosterior<'_>,
) -> Result<MeanMoments, EstimationError> {
    let probability = matches!(
        law.family().response,
        ResponseFamily::Binomial | ResponseFamily::Beta { .. } | ResponseFamily::RoystonParmar
    );
    let rows = over_rows(posterior.eta.len(), |row| {
        let (eta, error) = (posterior.eta[row], posterior.standard_error[row]);
        let (mean, variance) = law.posterior_meanvariance(&QUADRATURE, eta, error)?;
        // `1 − mean` keeps at least half its digits until it falls below √ε.
        let complement = if probability && 1.0 - mean < f64::EPSILON.sqrt() {
            law.posterior_complement_mean(&QUADRATURE, eta, error)?
        } else {
            1.0 - mean
        };
        Ok((mean, if variance < 0.0 { 0.0 } else { variance }, complement))
    })?;
    Ok(MeanMoments {
        mean: rows.iter().map(|row| row.0).collect(),
        variance: rows.iter().map(|row| row.1).collect(),
        complement: rows.iter().map(|row| row.2).collect(),
    })
}

/// `E[integrand(row, a, b)]` over the joint Gaussian posterior of two linear predictors at every
/// row, whose centres and coefficient gradients are given.
pub(crate) fn bivariate_expectations<R: GhqValue + Send>(
    covariance: &PredictionCovarianceBackend<'_>,
    centres: [&Array1<f64>; 2],
    gradients: impl Fn(Range<usize>) -> Result<[Array2<f64>; 2], EstimationError> + Sync,
    integrand: impl Fn(usize, f64, f64) -> Result<R, EstimationError> + Sync,
) -> Result<Vec<R>, EstimationError> {
    let [first, second] = centres;
    let joint = rowwise_covariances(&[covariance], first.len(), gradients)?.swap_remove(0);
    over_rows(first.len(), |row| {
        normal_expectation_2d_projected_result(
            &QUADRATURE,
            [first[row], second[row]],
            from_fn(|a| from_fn(|b| joint[a][b][row])),
            |a, b| integrand(row, a, b),
        )
    })
}

/// The bands asked for beside a posterior-mean point.
#[derive(Clone, Copy, Debug)]
pub struct BandRequest {
    /// Coverage, in `(0, 1)`.
    pub level: f64,
    /// The covariance definition the bands are built from. A fit without it refuses them.
    pub covariance: InferenceCovarianceMode,
    /// Also the band of a fresh response.
    pub observation: bool,
}

/// What the rows of a prediction bring to their bands beside the predictor's input.
#[derive(Clone, Copy, Debug, Default)]
pub struct RowTerms<'a> {
    /// Prior weights in the units of the fit's own.
    pub weights: Option<ArrayView1<'a, f64>>,
    /// Variance of `η` from terms that extrapolate, added to that of the coefficients.
    pub extrapolation_variance: Option<&'a Array1<f64>>,
}

/// The equal-tailed posterior band of a mean.
#[derive(Clone, Debug)]
pub struct CredibleBand {
    pub covariance: InferenceCovarianceMode,
    pub eta_standard_error: Array1<f64>,
    pub eta_lower: Array1<f64>,
    pub eta_upper: Array1<f64>,
    /// The posterior standard deviation of `μ`, not the slope `|dμ/dη|·SE(η)`, which vanishes where
    /// the inverse link saturates.
    pub standard_error: Array1<f64>,
    pub lower: Array1<f64>,
    pub upper: Array1<f64>,
}

#[derive(Clone, Debug)]
pub struct PosteriorPrediction {
    pub eta: Array1<f64>,
    pub mean_plugin: Array1<f64>,
    /// `E[μ]` under the conditional posterior, whatever bands are asked for.
    pub mean: Array1<f64>,
    pub score_derivative: Option<ScoreDerivative>,
    /// `None` for a point that integrates no covariance.
    pub point_covariance: Option<InferenceCovarianceMode>,
    pub credible: Option<CredibleBand>,
    /// `None` when it was not asked for, and for a family without one.
    pub observation: Option<ObservationBand>,
}

/// The posterior of a fitted model, prepared once and read by every chunk of rows.
pub struct Posterior<'a> {
    predictor: &'a dyn Predictor,
    fit: &'a UnifiedFitResult,
    law: ResolvedFamilyStrategy,
    /// The point's covariance first and the bands' last, one entry when they are the same.
    covariances: Vec<PredictionCovarianceBackend<'a>>,
    integrates: bool,
    bands: Option<Bands<'a>>,
}

struct Bands<'a> {
    request: BandRequest,
    reference: IntervalReference,
    domain: EtaDomain,
    /// The inequality-truncated law of a constrained fit's active coefficients, and the section that
    /// lifts them to all.
    truncated: Option<(ConstrainedMixtureProjectionLaw<'a>, &'a Gauge)>,
}

/// Prepares the posterior of `fit` for its `predictor` and hands it to `read`.
pub fn with_posterior<T>(
    predictor: &dyn Predictor,
    fit: &UnifiedFitResult,
    bands: Option<&BandRequest>,
    read: impl FnOnce(&Posterior<'_>) -> T,
) -> Result<T, EstimationError> {
    let law = predictor.law();
    let (spec, width) = (law.family(), predictor.coefficients());
    let label = format!("{} prediction", law.name());
    // The mean of an identity link is linear in the coefficients, so its posterior mean is the
    // plug-in and reads no covariance.
    let integrates = law.link_function() != LinkFunction::Identity
        || spec.response == ResponseFamily::RoystonParmar;
    let conditional = InferenceCovarianceMode::Conditional;
    let mut covariances = Vec::new();
    if integrates && bands.is_none_or(|bands| bands.covariance != conditional) {
        covariances.push(conditional_covariance(fit, width, &label)?);
    }
    let mut truncated = None;
    if let Some(bands) = bands {
        covariances.push(reported_covariance(fit, width, bands.covariance, &label)?);
        truncated = fit
            .geometry
            .as_ref()
            .filter(|geometry| geometry.constrained_posterior.is_some())
            .map(|geometry| {
                constrained_law(fit, geometry, bands.covariance)
                    .map(|components| (components, &geometry.coefficient_gauge))
            })
            .transpose()?;
    }
    let truncated = match &truncated {
        Some((components, gauge)) => {
            let components = components
                .iter()
                .map(|law| ConstrainedProjectionLaw::new(&law.ambient, &law.geometry))
                .collect::<Result<Vec<_>, String>>()
                .map_err(EstimationError::InvalidInput)?;
            let law = ConstrainedMixtureProjectionLaw::new(components)
                .map_err(EstimationError::InvalidInput)?;
            Some((law, *gauge))
        }
        None => None,
    };
    let bands = bands
        .map(|&request| {
            Ok::<_, EstimationError>(Bands {
                request,
                reference: IntervalReference::of_fit(fit)?,
                domain: EtaDomain::of_spec(&spec)?,
                truncated,
            })
        })
        .transpose()?;
    Ok(read(&Posterior {
        predictor,
        fit,
        law,
        covariances,
        integrates,
        bands,
    }))
}

impl Posterior<'_> {
    pub fn predict(
        &self,
        input: &PredictInput,
        terms: RowTerms<'_>,
    ) -> Result<PosteriorPrediction, EstimationError> {
        let eta = self.predictor.linear_predictor(input)?;
        let mean_plugin = self.law.inverse_link_array(eta.view())?;
        let covariances: Vec<_> = self.covariances.iter().collect();
        let mut posteriors: Vec<_> = rowwise_covariances(&covariances, eta.len(), |rows| {
            Ok([self.predictor.gradient(input, rows)?])
        })?
        .into_iter()
        .zip(&self.covariances)
        .map(|([[variance]], covariance)| EtaPosterior {
            eta: &eta,
            standard_error: variance.mapv(f64::sqrt),
            covariance,
        })
        .collect();
        let (mean, score_derivative) = match posteriors.first() {
            Some(posterior) if self.integrates => {
                self.predictor.posterior_mean(input, posterior)?
            }
            _ => (mean_plugin.clone(), None),
        };
        let (credible, observation) = match (&self.bands, posteriors.pop()) {
            (Some(bands), Some(posterior)) => {
                let (credible, observation) = self.bands(bands, input, posterior, terms)?;
                (Some(credible), observation)
            }
            _ => (None, None),
        };
        Ok(PosteriorPrediction {
            mean_plugin,
            mean,
            score_derivative,
            point_covariance: self
                .integrates
                .then_some(InferenceCovarianceMode::Conditional),
            credible,
            observation,
            eta,
        })
    }

    fn bands(
        &self,
        bands: &Bands<'_>,
        input: &PredictInput,
        mut posterior: EtaPosterior<'_>,
        terms: RowTerms<'_>,
    ) -> Result<(CredibleBand, Option<ObservationBand>), EstimationError> {
        let refuse = |reason: String| Err(EstimationError::InvalidInput(reason));
        let eta = posterior.eta;
        if let Some(extra) = terms.extrapolation_variance {
            if bands.truncated.is_some() || self.predictor.coefficients() != input.design.ncols() {
                return refuse(
                    "a band cannot add extrapolation variance to an inequality-truncated \
                     posterior or to a model of several coefficient blocks"
                        .to_string(),
                );
            }
            if extra.len() != eta.len() {
                return refuse(format!(
                    "{} extrapolation variances for {} prediction rows",
                    extra.len(),
                    eta.len()
                ));
            }
            posterior
                .standard_error
                .zip_mut_with(extra, |error, extra| *error = error.hypot(extra.sqrt()));
        }
        let BandRequest {
            level,
            covariance,
            observation,
        } = bands.request;
        let (eta_lower, eta_upper) = match &bands.truncated {
            Some((law, gauge)) => self.truncated_interval(law, gauge, input, eta, level)?,
            None => {
                let half = bands.reference.central_multiplier(level)? * &posterior.standard_error;
                (eta - &half, eta + &half)
            }
        };
        let (lower, upper) = transform_eta_interval(&eta_lower, &eta_upper, bands.domain, |eta| {
            self.law.inverse_link_array(eta.view())
        })?;
        let moments = self.predictor.posterior_moments(input, &posterior)?;
        if let Some(row) = moments.variance.iter().position(|value| value.is_nan()) {
            return refuse(format!(
                "the posterior variance of the mean at row {row} is not a number (η = {:e}, \
                 SE = {:e})",
                eta[row], posterior.standard_error[row]
            ));
        }
        let observation = if observation {
            self.observation(bands, input, &posterior, &moments, terms.weights)?
        } else {
            None
        };
        Ok((
            CredibleBand {
                covariance,
                eta_standard_error: posterior.standard_error,
                eta_lower,
                eta_upper,
                standard_error: moments.variance.mapv(f64::sqrt),
                lower,
                upper,
            },
            observation,
        ))
    }

    fn observation(
        &self,
        bands: &Bands<'_>,
        input: &PredictInput,
        posterior: &EtaPosterior<'_>,
        moments: &MeanMoments,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<Option<ObservationBand>, EstimationError> {
        let variance = self
            .predictor
            .fresh_response_variance(input, posterior, moments, self.fit, weights)?;
        let Some(variance) = variance else {
            return Ok(None);
        };
        observation_band(
            &self.law.family().response,
            moments,
            &variance,
            weights.filter(|_| self.fit.artifacts.binomial_trial_counts),
            bands.reference,
            bands.request.level,
        )
    }

    /// Equal-tailed intervals of `η̂ + g·(β − β̂)` with `β = T·θ + a` and `θ` inequality-truncated.
    fn truncated_interval(
        &self,
        law: &ConstrainedMixtureProjectionLaw<'_>,
        gauge: &Gauge,
        input: &PredictInput,
        eta: &Array1<f64>,
        level: f64,
    ) -> Result<(Array1<f64>, Array1<f64>), EstimationError> {
        let rows = eta.len();
        let (mut lower, mut upper) = (Array1::zeros(rows), Array1::zeros(rows));
        let origin = &gauge.affine_shift - &self.fit.beta;
        let chunk = prediction_chunk_rows(self.predictor.coefficients(), 1, rows);
        for start in (0..rows).step_by(chunk) {
            let gradient = self.predictor.gradient(input, start..(start + chunk).min(rows))?;
            let shift = gradient.dot(&origin);
            let intervals = law
                .equal_tailed_intervals(gradient.dot(&gauge.t_full).view(), level)
                .map_err(EstimationError::InvalidInput)?;
            for (row, (low, high)) in intervals.into_iter().enumerate() {
                let centre = eta[start + row] + shift[row];
                lower[start + row] = centre + low;
                upper[start + row] = centre + high;
            }
        }
        Ok((lower, upper))
    }
}

/// The plug-in prediction of a generalized linear model from its design.
pub fn predict_gam(
    design: impl Into<DesignMatrix>,
    beta: ArrayView1<'_, f64>,
    offset: ArrayView1<'_, f64>,
    family: LikelihoodSpec,
) -> Result<PredictResult, EstimationError> {
    StandardPredictor::from_coefficients(beta.to_owned(), family)
        .predict_plugin_response(&design_input(design, offset))
}

/// The posterior prediction of a single-block generalized additive model from its design at the new
/// rows.
pub fn predict_gam_posterior(
    design: impl Into<DesignMatrix>,
    offset: ArrayView1<'_, f64>,
    family: &LikelihoodSpec,
    fit: &UnifiedFitResult,
    bands: Option<&BandRequest>,
    terms: RowTerms<'_>,
) -> Result<PosteriorPrediction, EstimationError> {
    let predictor = StandardPredictor::new(fit, family, None)?;
    let input = design_input(design, offset);
    with_posterior(&predictor, fit, bands, |posterior| {
        posterior.predict(&input, terms)
    })?
}

fn design_input(design: impl Into<DesignMatrix>, offset: ArrayView1<'_, f64>) -> PredictInput {
    PredictInput {
        design: design.into(),
        offset: offset.to_owned(),
        design_noise: None,
        offset_noise: None,
        auxiliary_scalar: None,
        auxiliary_matrix: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{half_normal_fit, half_normal_mixture_fit, mean_fit, profiled_fit};
    use InferenceCovarianceMode::{Conditional, SmoothingCorrected};
    use gam_math::probability::{normal_cdf_and_pdf, standard_normal_quantile};
    use gam_problem::{InverseLink, LikelihoodScaleMetadata, StandardLink};
    use gam_solve::model_types::{CovarianceDeclined, FittedLinkState};
    use ndarray::array;

    const BAND: BandRequest = BandRequest {
        level: 0.95,
        covariance: Conditional,
        observation: false,
    };

    fn predict(
        design: Array2<f64>,
        family: &LikelihoodSpec,
        fit: &UnifiedFitResult,
        bands: Option<&BandRequest>,
        terms: RowTerms<'_>,
    ) -> Result<PosteriorPrediction, EstimationError> {
        let offset = Array1::zeros(design.nrows());
        predict_gam_posterior(design, offset.view(), family, fit, bands, terms)
    }

    fn credible(fit: &UnifiedFitResult, bands: &BandRequest) -> CredibleBand {
        let family = LikelihoodSpec::gaussian_identity();
        predict(array![[1.0]], &family, fit, Some(bands), RowTerms::default())
            .expect("a prediction")
            .credible
            .expect("its band")
    }

    fn refusal(result: Result<PosteriorPrediction, EstimationError>) -> String {
        result.expect_err("the prediction was served").to_string()
    }

    #[test]
    fn the_band_is_the_fits_reference_quantile_times_the_standard_error() {
        let mut fit = profiled_fit(array![1.0], array![[0.25]]);
        let half = |fit: &UnifiedFitResult| {
            let band = credible(fit, &BAND);
            assert_eq!(band.eta_standard_error[0], 0.5);
            assert!((band.eta_lower[0] + band.eta_upper[0] - 2.0).abs() < 1e-14);
            0.5 * (band.eta_upper[0] - band.eta_lower[0])
        };
        // t₁₅(0.975), and the normal quantile once the scale is known.
        assert!((half(&fit) / 0.5 - 2.131_449_545_559_776).abs() < 1e-13);
        let mut known = fit.clone();
        known.likelihood_scale = LikelihoodScaleMetadata::FixedDispersion { phi: 1.0 };
        let normal = standard_normal_quantile(0.975).expect("a quantile");
        assert!((half(&known) / 0.5 - normal).abs() < 1e-13);
        // No residual degrees of freedom estimated the scale.
        fit.inference.as_mut().expect("inference").edf_total = 16.0;
        assert!(IntervalReference::of_fit(&fit).is_err());
    }

    #[test]
    fn an_extrapolation_variance_adds_to_that_of_the_coefficients() {
        let fit = mean_fit(array![0.5], array![[0.16]]);
        let family = LikelihoodSpec::gaussian_identity();
        let with = |extra: Array1<f64>, fit: &UnifiedFitResult| {
            let terms = RowTerms {
                extrapolation_variance: Some(&extra),
                ..RowTerms::default()
            };
            predict(array![[1.0], [1.0]], &family, fit, Some(&BAND), terms)
        };
        let band = with(array![0.0, 0.09], &fit)
            .expect("a prediction")
            .credible
            .expect("its band");
        for (row, expected) in [0.4, 0.5].into_iter().enumerate() {
            assert!((band.eta_standard_error[row] - expected).abs() < 1e-15);
            assert!((band.standard_error[row] - expected).abs() < 1e-15);
        }
        assert!(refusal(with(array![0.09], &fit)).contains("1 extrapolation variances for 2"));
        let truncated = half_normal_fit();
        assert!(refusal(with(array![0.0, 0.09], &truncated)).contains("inequality-truncated"));
    }

    #[test]
    fn an_adaptive_link_without_its_fitted_state_is_refused() {
        let state = gam_solve::mixture_link::sas_link_state_from_raw(0.7, -0.4).expect("a state");
        let family = LikelihoodSpec::new(ResponseFamily::Binomial, InverseLink::Sas(state));
        let mut fit = mean_fit(array![0.0], array![[0.25]]);
        let served = |fit: &UnifiedFitResult| {
            predict(array![[1.0]], &family, fit, None, RowTerms::default())
        };
        assert!(refusal(served(&fit)).contains("SAS"));
        fit.fitted_link = FittedLinkState::Sas {
            state,
            covariance: None,
        };
        served(&fit).expect("a fit that carries its state");
    }

    /// The point is `E[g⁻¹(η)]` beside the linear predictor at the fitted coefficients (gam#1602). No
    /// band moves it, a saved fit reproduces it, and a fit that withheld its covariance integrates
    /// its Hessian for the point and refuses the band (gam#2985).
    #[test]
    fn a_curved_link_integrates_the_conditional_posterior() {
        let beta = array![0.4, -0.3];
        let design = array![[1.0, 0.5], [1.0, -1.2]];
        let fit = profiled_fit(beta.clone(), Array2::eye(2));
        let family = LikelihoodSpec::poisson_log();
        let of = |fit: &UnifiedFitResult, bands| {
            predict(design.clone(), &family, fit, bands, RowTerms::default())
        };
        let point = of(&fit, None).expect("a point");
        assert_eq!(point.point_covariance, Some(Conditional));
        for (row, x) in design.rows().into_iter().enumerate() {
            let eta = x.dot(&beta);
            assert!((point.eta[row] - eta).abs() < 1e-15);
            assert!((point.mean_plugin[row] / eta.exp() - 1.0).abs() < 1e-14);
            let expected = (eta + 0.5 * x.dot(&x)).exp();
            assert!((point.mean[row] / expected - 1.0).abs() < 1e-9);
        }
        assert_eq!(of(&fit, Some(&BAND)).expect("a band").mean, point.mean);
        let saved = serde_json::to_string(&fit).expect("a saved fit");
        let restored = serde_json::from_str(&saved).expect("a restored fit");
        assert_eq!(of(&restored, None).expect("a point").mean, point.mean);

        let mut withheld = fit.clone();
        withheld.covariance_conditional = None;
        withheld.artifacts.covariance_declined = Some(
            CovarianceDeclined::BmsGeneratedRegressorResidualRepairChannelUnavailable {
                unavailable_channel: "the missing channel".to_string(),
            },
        );
        let conditional = of(&withheld, None).expect("a point from the Hessian");
        for (found, expected) in conditional.mean.iter().zip(&point.mean) {
            assert!((found / expected - 1.0).abs() < 1e-12);
        }
        assert!(refusal(of(&withheld, Some(&BAND))).contains("the missing channel"));

        withheld.inference = None;
        withheld.artifacts.covariance_declined = None;
        assert!(
            refusal(of(&withheld, None))
                .contains("requires a coefficient covariance or penalized Hessian")
        );
    }

    /// gam#3957: the observation band of a curved-link Gaussian carries `σ̂²/w` as the identity
    /// link's does. The rows share one design row, so their squared half-widths differ by the noise
    /// alone: `(h₁² − h₂²)/(h₁² − h₄²) = (1 − ½)/(1 − ¼)`.
    #[test]
    fn a_curved_link_gaussian_band_carries_the_prior_weights_3957() {
        let fit = profiled_fit(array![0.4, -0.3], Array2::eye(2) * 0.01);
        let family = LikelihoodSpec::new(
            ResponseFamily::Gaussian,
            InverseLink::Standard(StandardLink::Log),
        );
        let request = BandRequest {
            observation: true,
            ..BAND
        };
        let squared = |weights: Option<Array1<f64>>| {
            let terms = RowTerms {
                weights: weights.as_ref().map(|weights| weights.view()),
                ..RowTerms::default()
            };
            let design = array![[1.0, 0.5], [1.0, 0.5], [1.0, 0.5]];
            let band = predict(design, &family, &fit, Some(&request), terms)
                .expect("a prediction")
                .observation
                .expect("its band");
            (0.5 * (band.upper - band.lower)).mapv(|half| half * half)
        };
        let weighted = squared(Some(array![1.0, 2.0, 4.0]));
        let ratio = (weighted[0] - weighted[1]) / (weighted[0] - weighted[2]);
        assert!((ratio - 2.0 / 3.0).abs() < 1e-10, "{weighted:?}");
        assert_eq!(squared(None)[0], weighted[0]);
    }

    #[test]
    fn a_survival_band_is_ordered_under_its_decreasing_link() {
        let family = LikelihoodSpec::royston_parmar();
        let fit = mean_fit(array![0.6], array![[0.25]]);
        let survival = |eta: f64| (-eta.exp()).exp();
        let found = predict(array![[1.0]], &family, &fit, Some(&BAND), RowTerms::default())
            .expect("a prediction");
        let (mean, variance) =
            gam_solve::quadrature::survival_posterior_meanvariance(&QUADRATURE, 0.6, 0.5);
        assert!((found.mean_plugin[0] - survival(0.6)).abs() < 1e-15);
        assert!((found.mean[0] - mean).abs() < 1e-9);
        let band = found.credible.expect("its band");
        assert!((band.standard_error[0] - variance.sqrt()).abs() < 1e-12);
        assert!((band.lower[0] - survival(band.eta_upper[0])).abs() < 1e-15);
        assert!((band.upper[0] - survival(band.eta_lower[0])).abs() < 1e-15);
        assert!(0.0 < band.lower[0] && band.lower[0] < mean && mean < band.upper[0]);
        let plugin = predict_gam(array![[1.0]], fit.beta.view(), array![0.8].view(), family)
            .expect("a plug-in prediction");
        assert!((plugin.mean[0] - survival(1.4)).abs() < 1e-15);
    }

    #[test]
    fn a_constrained_band_holds_the_quantiles_of_the_truncated_law() {
        let band = credible(&half_normal_fit(), &BAND);
        for (found, probability) in [(band.eta_lower[0], 0.5125), (band.eta_upper[0], 0.9875)] {
            let expected = standard_normal_quantile(probability).expect("a quantile");
            assert!((found - expected).abs() < 1e-12);
        }
        assert_eq!((band.lower, band.upper), (band.eta_lower, band.eta_upper));
    }

    /// gam#3229: under the smoothing-corrected definition the standard error is the root of the
    /// published mixture variance and the band is the mixture's own equal-tailed interval, here
    /// against the closed-form CDF of the two half-normals.
    #[test]
    fn a_constrained_smoothing_corrected_band_is_the_mixtures_3229() {
        let fit = half_normal_mixture_fit(0.5);
        assert_eq!(fit.published_covariance_mode(), SmoothingCorrected);
        let request = BandRequest {
            covariance: SmoothingCorrected,
            ..BAND
        };
        let band = credible(&fit, &request);
        let spread = fit.beta_covariance_corrected().expect("published")[[0, 0]].sqrt();
        assert_eq!(band.eta_standard_error[0], spread);
        for (end, probability) in [(band.eta_lower[0], 0.025), (band.eta_upper[0], 0.975)] {
            let (mut cdf, mut density) = (0.0, 0.0);
            for delta in [0.5_f64.sqrt(), -0.5_f64.sqrt()] {
                let sd = (0.5 + 0.5 * delta.exp()).recip().sqrt();
                let (below, height) = normal_cdf_and_pdf(end / sd);
                cdf += 0.5 * (2.0 * below - 1.0);
                density += height / sd;
            }
            // A quantile is settled to `√ε·spread`.
            let tolerance = density * f64::EPSILON.sqrt() * spread
                + gam_linalg::roundoff::accumulation_band(8, 1.0);
            assert!(
                (cdf - probability).abs() <= tolerance,
                "the mixture's CDF at {end} is {cdf}, not {probability}"
            );
        }
        let conditional = credible(&fit, &BAND);
        assert!((band.eta_upper[0] - conditional.eta_upper[0]).abs() > 1e-3);
    }
}
