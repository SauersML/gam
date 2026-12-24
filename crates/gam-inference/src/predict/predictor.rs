//! One prediction path for every model class. A [`Predictor`] names its linear predictor, the
//! gradient of that in the coefficients, and its response law; [`Posterior`] turns them into the
//! posterior-mean point, its credible band and the band of a fresh response.

use crate::predict::covariance::{conditional_covariance, reported_covariance};
use crate::predict::eta_interval::{EtaDomain, transform_eta_interval};
use crate::predict::linalg::{PredictionCovarianceBackend, rowwise_covariances};
use crate::predict::observation::{MeanMoments, ObservationBand, fresh_response_variance, observation_band};
use crate::predict::standard::StandardPredictor;
use crate::predict::{InferenceCovarianceMode, IntervalReference, PredictInput, PredictResult};
use gam_linalg::matrix::DesignMatrix;
use gam_math::probability::normal_cdf;
use gam_models::family_runtime::ResolvedFamilyStrategy;
use gam_problem::gauge::Gauge;
use gam_problem::{EstimationError, LikelihoodSpec, ResponseFamily};
use gam_runtime::resource::prediction_chunk_rows;
use gam_solve::constrained_posterior::ConstrainedProjectionLaw;
use gam_solve::model_types::UnifiedFitResult;
use gam_solve::quadrature::{
    GhqValue, QuadratureContext, normal_expectation_2d_projected_result,
    normal_expectation_nd_adaptive_result,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, s};
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use std::array::from_fn;
use std::ops::Range;
use std::sync::LazyLock;

pub(crate) static QUADRATURE: LazyLock<QuadratureContext> = LazyLock::new(QuadratureContext::new);

/// The Gaussian posterior `N(eta, SE²)` of every row's linear predictor under one covariance of the
/// coefficients. Its centre is not the fitted `η̂` where the fit reports a shift from its mode.
pub struct EtaPosterior<'a> {
    /// The rows.
    pub input: &'a PredictInput,
    pub eta: &'a Array1<f64>,
    /// Not a number without a band, where [`Predictor::mean_reads_standard_error`] says no.
    pub standard_error: Array1<f64>,
    pub covariance: &'a PredictionCovarianceBackend<'a>,
    /// The law of `η` in a constrained fit, of which `eta` and `standard_error` are the moments.
    pub(crate) truncated: Option<TruncatedEta<'a>>,
}

impl EtaPosterior<'_> {
    /// `read` at every row's law `Σ_k w_k·N(η_k, s²)`, given as `[(η_k, w_k)]` and `s`: a single normal
    /// except for the curved mean of a constrained fit.
    fn over_laws<T: Send>(
        &self,
        read: impl Fn(&[(f64, f64)], f64) -> Result<T, EstimationError> + Sync,
    ) -> Result<Vec<T>, EstimationError> {
        let curved = self.truncated.as_ref().filter(|truncated| truncated.curved);
        let Some(truncated) = curved else {
            return over_rows(self.eta.len(), |row| {
                read(&[(self.eta[row], 1.0)], self.standard_error[row])
            });
        };
        truncated.by_contrasts(self.input, self.eta, |contrasts, centre| {
            let mut laws = truncated
                .law
                .mixtures(contrasts)
                .map_err(EstimationError::InvalidInput)?;
            for (law, centre) in laws.iter_mut().zip(centre) {
                for (value, _) in &mut law.components {
                    *value += centre;
                }
            }
            over_rows(laws.len(), |row| {
                read(&laws[row].components, laws[row].standard_deviation)
            })
        })
    }
}

/// The law of `η(c) + g·(β − c)` about a centre `c`, with `β = T·θ + a` and `θ` inequality-truncated.
pub(crate) struct TruncatedEta<'a> {
    predictor: &'a dyn Predictor,
    law: &'a ConstrainedProjectionLaw<'a>,
    gauge: &'a Gauge,
    /// The coefficients of `predictor`, whose linear predictor the rows are given with.
    center: &'a Array1<f64>,
    /// Whether the mean is a curved function of `η`. The two moments of `η` give those of a straight
    /// one.
    curved: bool,
}

impl TruncatedEta<'_> {
    /// `read` at some rows at a time: the contrasts `c` with `η = cᵀθ + centre`, and the centres.
    fn by_contrasts<T>(
        &self,
        input: &PredictInput,
        eta: &Array1<f64>,
        read: impl Fn(ArrayView2<'_, f64>, ArrayView1<'_, f64>) -> Result<Vec<T>, EstimationError>,
    ) -> Result<Vec<T>, EstimationError> {
        let rows = eta.len();
        let origin = &self.gauge.affine_shift - self.center;
        let chunk = prediction_chunk_rows(self.predictor.coefficients(), 1, rows);
        let mut found = Vec::with_capacity(rows);
        for start in (0..rows).step_by(chunk) {
            let end = (start + chunk).min(rows);
            let gradient = self.predictor.gradient(input, start..end)?;
            let centre = gradient.dot(&origin) + eta.slice(s![start..end]);
            found.extend(read(gradient.dot(&self.gauge.t_full).view(), centre.view())?);
        }
        Ok(found)
    }
}

/// `∂/∂z` of a posterior-mean probability `p̄(z) = E_θ[Φ(η(θ, z))]`, `z` the score column as
/// supplied, one entry per row.
#[derive(Clone, Debug)]
pub struct ScoreDerivative {
    /// `p̄′(z) = E_θ[φ(η)·∂η/∂z]`, on the probability scale.
    pub mean: Array1<f64>,
    /// `∂Φ⁻¹(p̄)/∂z = p̄′/φ(Φ⁻¹(p̄))`, on the probit scale, from the smaller of `p̄` and `1 − p̄` in
    /// logarithms: finite also where `p̄` rounds to 0 or 1.
    pub probit: Array1<f64>,
}

/// Adds the entries of `shift` to a model's `coefficients`, given in the order of its fit.
pub(crate) fn add_to<'b>(coefficients: impl Iterator<Item = &'b mut f64>, shift: &Array1<f64>) {
    for (value, by) in coefficients.zip(shift) {
        *value += by;
    }
}

/// A fitted model of one response per row.
pub trait Predictor: Sync {
    /// The response's family with the inverse link that carries the linear predictor to its mean.
    fn law(&self) -> ResolvedFamilyStrategy;

    /// The number of coefficients of all blocks, in the fit's order.
    fn coefficients(&self) -> usize;

    /// The same model with `shift` added to its coefficients.
    fn moved(&self, shift: &Array1<f64>) -> Box<dyn Predictor>;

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
        posterior: &EtaPosterior<'_>,
    ) -> Result<(Array1<f64>, Option<ScoreDerivative>), EstimationError> {
        Ok((law_mean(&self.law(), posterior)?, None))
    }

    /// Whether [`Self::posterior_mean`] reads the standard error of `η`.
    fn mean_reads_standard_error(&self) -> bool {
        true
    }

    /// The posterior moments of `μ` behind a band.
    fn posterior_moments(
        &self,
        posterior: &EtaPosterior<'_>,
    ) -> Result<MeanMoments, EstimationError> {
        law_moments(&self.law(), posterior)
    }

    /// The scale of the response, in a model that fits one per row.
    fn fitted_scale(&self) -> Option<&dyn FittedScale> {
        None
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

/// The standard deviation `σ` of a response around its mean, fitted at every row.
pub trait FittedScale {
    /// `σ` at the fitted coefficients.
    fn standard_deviation(&self, input: &PredictInput) -> Result<Array1<f64>, EstimationError>;

    /// The same scale in the units of the response's own family: the Gaussian `σ`, the negative
    /// binomial `θ`, the Gamma shape, the Beta and the Tweedie `φ`.
    fn family_scale(&self, input: &PredictInput) -> Result<Array1<f64>, EstimationError>;

    /// The moments of `σ` over the posterior of the coefficients.
    fn scale_moments(
        &self,
        input: &PredictInput,
        covariance: &PredictionCovarianceBackend<'_>,
    ) -> Result<ScaleMoments, EstimationError>;
}

pub struct ScaleMoments {
    /// `E[σ]`.
    pub mean: Array1<f64>,
    /// `E[σ²]`.
    pub square: Array1<f64>,
}

fn over_rows<T: Send>(
    rows: usize,
    row: impl Fn(usize) -> Result<T, EstimationError> + Sync,
) -> Result<Vec<T>, EstimationError> {
    (0..rows).into_par_iter().map(&row).collect()
}

/// `E[g⁻¹(η)]` over every row's posterior of `η`.
pub(crate) fn law_mean(
    law: &ResolvedFamilyStrategy,
    posterior: &EtaPosterior<'_>,
) -> Result<Array1<f64>, EstimationError> {
    let mean = posterior.over_laws(|components, error| {
        components
            .iter()
            .map(|&(eta, weight)| Ok(weight * law.posterior_mean(&QUADRATURE, eta, error)?))
            .sum::<Result<f64, EstimationError>>()
    })?;
    Ok(Array1::from(mean))
}

/// The mean, variance and mean complement of a mixture, from each component's weight and its own
/// three. The weights sum to one, and any of them may have rounded to zero.
fn mixture_moments(components: &[(f64, (f64, f64, f64))]) -> (f64, f64, f64) {
    let average = |of: &dyn Fn(&(f64, f64, f64)) -> f64| -> f64 {
        components.iter().map(|(weight, moments)| weight * of(moments)).sum()
    };
    let mean = average(&|&(mean, _, _)| mean);
    // The mean of the components' own variances and the variance of their means.
    let variance = average(&|&(its_mean, variance, _)| variance + (its_mean - mean).powi(2));
    (mean, variance, average(&|&(_, _, complement)| complement))
}

/// The moments of `g⁻¹(η)` over every row's posterior of `η`.
pub(crate) fn law_moments(
    law: &ResolvedFamilyStrategy,
    posterior: &EtaPosterior<'_>,
) -> Result<MeanMoments, EstimationError> {
    let probability = matches!(
        law.spec.response,
        ResponseFamily::Binomial | ResponseFamily::Beta { .. } | ResponseFamily::RoystonParmar
    );
    let normal = |eta: f64, error: f64| {
        let (mean, variance) = law.posterior_meanvariance(&QUADRATURE, eta, error)?;
        // `1 − mean` keeps at least half its digits until it falls below √ε.
        let complement = if probability && 1.0 - mean < f64::EPSILON.sqrt() {
            law.posterior_complement_mean(&QUADRATURE, eta, error)?
        } else {
            1.0 - mean
        };
        Ok::<_, EstimationError>((mean, if variance < 0.0 { 0.0 } else { variance }, complement))
    };
    let rows = posterior.over_laws(|components, error| {
        if let &[(eta, _)] = components {
            return normal(eta, error);
        }
        let moments = components
            .iter()
            .map(|&(eta, weight)| Ok((weight, normal(eta, error)?)))
            .collect::<Result<Vec<_>, EstimationError>>()?;
        Ok(mixture_moments(&moments))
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

/// [`bivariate_expectations`] where the expectation over the first predictor is known in closed
/// form: `given(row, b, m, sd)` is `E[f(a, b) | b]` with `a | b ~ N(m, sd²)`.
pub(crate) fn expectations_given_second(
    covariance: &PredictionCovarianceBackend<'_>,
    centres: [&Array1<f64>; 2],
    gradients: impl Fn(Range<usize>) -> Result<[Array2<f64>; 2], EstimationError> + Sync,
    given: impl Fn(usize, f64, f64, f64) -> Result<f64, EstimationError> + Sync,
) -> Result<Vec<f64>, EstimationError> {
    let [first, second] = centres;
    let joint = rowwise_covariances(&[covariance], first.len(), gradients)?.swap_remove(0);
    over_rows(first.len(), |row| {
        let (cross, spread) = (joint[0][1][row], joint[1][1][row]);
        // A second predictor that is certain says nothing about the first.
        let slope = if spread > 0.0 { cross / spread } else { 0.0 };
        let sd = (joint[0][0][row] - slope * cross).max(0.0).sqrt();
        normal_expectation_nd_adaptive_result(
            &QUADRATURE,
            [second[row]],
            [[spread]],
            51,
            |[b]| given(row, b, first[row] + slope * (b - second[row]), sd),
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
    /// What each row adds to the variance of `η`: `FittedModel::extrapolation_variance`.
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
    /// [`MeanMoments::complement`].
    pub complement: Array1<f64>,
}

#[derive(Clone, Debug)]
pub struct PosteriorPrediction {
    pub eta: Array1<f64>,
    pub mean_plugin: Array1<f64>,
    /// `E[μ]`: under the conditional posterior where the mean is curved, whatever bands are asked
    /// for; else under the posterior that is asked for, which the bands are of, or the published one. Not
    /// a number, like every band of the row, where the variance of the mean is past the range of
    /// `f64`.
    pub mean: Array1<f64>,
    pub score_derivative: Option<ScoreDerivative>,
    /// The law the point is the mean of, `None` where that is the plug-in.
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
    /// The model at the centre of `point_law`, `None` where that is `predictor`. Where the mean is
    /// straight, it gives the point estimate; a curved mean is averaged over the conditional law.
    center: Option<Box<dyn Predictor>>,
    /// The law of a straight mean's point: the one asked for, which the bands are of too, so that each
    /// band holds its own point (gam#4663); the published one where none is asked for.
    point_law: InferenceCovarianceMode,
    /// The law of the point first and that of the bands last, one entry when they are the same.
    laws: Vec<CoefficientNormal<'a>>,
    integrates: bool,
    bands: Option<Bands>,
}

/// A normal law of the coefficients. In a constrained fit the inequality-truncated law of the active
/// coefficients is beside it.
struct CoefficientNormal<'a> {
    /// The model at its centre, `None` where that is the fitted one.
    predictor: Option<Box<dyn Predictor>>,
    center: Array1<f64>,
    covariance: PredictionCovarianceBackend<'a>,
    truncated: Option<ConstrainedProjectionLaw<'a>>,
}

struct Bands {
    request: BandRequest,
    reference: IntervalReference,
    domain: EtaDomain,
}

/// Prepares the posterior of `fit` for its `predictor` and hands it to `read`. A fit whose
/// coefficients are a mode for want of a posterior mean is refused. `covariance` names the law of
/// the point where the mean is straight, `None` for that of the bands, else the published one.
pub fn with_posterior<T>(
    predictor: &dyn Predictor,
    fit: &UnifiedFitResult,
    covariance: Option<InferenceCovarianceMode>,
    bands: Option<&BandRequest>,
    read: impl FnOnce(&Posterior<'_>) -> T,
) -> Result<T, EstimationError> {
    let law = predictor.law();
    let (spec, width) = (&law.spec, predictor.coefficients());
    let label = format!("{} prediction", spec.name());
    fit.require_posterior_mean(&label)?;
    let integrates = spec.has_curved_mean();
    let at_center = |mode| -> Result<_, EstimationError> {
        let shift = fit.posterior_shift(mode)?;
        Ok((shift.map(|shift| predictor.moved(shift)), fit.posterior_mean(mode)?))
    };
    let published = fit.published_covariance_mode();
    let point_law = covariance.or(bands.map(|bands| bands.covariance)).unwrap_or(published);
    // Without a smoothing-corrected covariance the fit publishes the conditional one. A band asked
    // for under the other says why the fit has none.
    if !integrates
        && bands.is_none()
        && point_law == InferenceCovarianceMode::SmoothingCorrected
        && published == InferenceCovarianceMode::Conditional
    {
        return Err(EstimationError::InvalidInput(format!(
            "{label}: fit result does not contain smoothing-corrected covariance"
        )));
    }
    let (center, _) = at_center(point_law)?;
    let conditional = InferenceCovarianceMode::Conditional;
    let constrained = fit
        .geometry
        .as_ref()
        .and_then(|geometry| geometry.constrained_posterior.as_ref());
    let mut covariances = Vec::new();
    if integrates && bands.is_none_or(|bands| bands.covariance != conditional) {
        let covariance = conditional_covariance(fit, width, &label)?;
        // A posterior from the boundary-mode law is known by its two moments here.
        let law = constrained
            .filter(|posterior| posterior.unconstrained_center().is_ok())
            .map(|_| fit.constrained_law(conditional))
            .transpose()?;
        covariances.push(((at_center(conditional)?, covariance), law));
    }
    if let Some(bands) = bands {
        let covariance = reported_covariance(fit, width, bands.covariance, &label)?;
        let law = constrained
            .map(|_| fit.constrained_law(bands.covariance))
            .transpose()?;
        covariances.push(((at_center(bands.covariance)?, covariance), law));
    }
    let (normals, truncations): (Vec<_>, Vec<_>) = covariances.into_iter().unzip();
    let laws = normals
        .into_iter()
        .zip(&truncations)
        .map(|(((predictor, center), covariance), law)| {
            let truncated = law
                .as_ref()
                .map(|(ambient, posterior)| ConstrainedProjectionLaw::new(ambient, posterior))
                .transpose()
                .map_err(EstimationError::InvalidInput)?;
            Ok(CoefficientNormal { predictor, center, covariance, truncated })
        })
        .collect::<Result<Vec<_>, EstimationError>>()?;
    let bands = bands
        .map(|&request| {
            Ok::<_, EstimationError>(Bands {
                request,
                reference: IntervalReference::of_fit(fit)?,
                domain: EtaDomain::of_spec(spec)?,
            })
        })
        .transpose()?;
    Ok(read(&Posterior {
        predictor,
        fit,
        law,
        center,
        point_law,
        laws,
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
        let eta_of = |moved: &Option<Box<dyn Predictor>>| match moved {
            Some(moved) => moved.linear_predictor(input),
            None => Ok(eta.clone()),
        };
        let centers = self
            .laws
            .iter()
            .map(|law| eta_of(&law.predictor))
            .collect::<Result<Vec<_>, EstimationError>>()?;
        let at: Vec<&dyn Predictor> =
            self.laws.iter().map(|law| law.predictor.as_deref().unwrap_or(self.predictor)).collect();
        if let Some(extra) = terms.extrapolation_variance
            && extra.len() != eta.len()
        {
            return Err(EstimationError::InvalidInput(format!(
                "{} extrapolation variances for {} prediction rows",
                extra.len(),
                eta.len()
            )));
        }
        let variances = if self.bands.is_some() || self.predictor.mean_reads_standard_error() {
            self.laws
                .iter()
                .zip(&at)
                .map(|(law, at)| {
                    let gradient = |rows| Ok([at.gradient(input, rows)?]);
                    let [[variance]] =
                        rowwise_covariances(&[&law.covariance], eta.len(), gradient)?.swap_remove(0);
                    Ok(variance)
                })
                .collect::<Result<Vec<_>, EstimationError>>()?
        } else {
            vec![Array1::from_elem(eta.len(), f64::NAN); self.laws.len()]
        };
        let mut posteriors: Vec<_> = variances
            .into_iter()
            .zip(&self.laws)
            .zip(at.iter().zip(&centers))
            .map(|((variance, normal), (&predictor, eta))| EtaPosterior {
                input,
                eta,
                standard_error: match (terms.extrapolation_variance, &normal.truncated) {
                    (Some(extra), None) => (variance + extra).mapv_into(f64::sqrt),
                    _ => variance.mapv_into(f64::sqrt),
                },
                covariance: &normal.covariance,
                truncated: normal.truncated.as_ref().zip(self.fit.geometry.as_ref()).map(
                    |(law, geometry)| TruncatedEta {
                        predictor,
                        law,
                        gauge: &geometry.coefficient_gauge,
                        center: &normal.center,
                        curved: self.integrates,
                    },
                ),
            })
            .collect();
        // A row whose variance is past the range of `f64` has no mean. It passes the averages as if
        // it were certain, and is blanked behind them.
        let unknown: Vec<usize> = posteriors.first().map_or_else(Vec::new, |posterior| {
            let (eta, spread) = (posterior.eta, &posterior.standard_error);
            (0..eta.len())
                .filter(|&row| self.law.variance_overflows(eta[row], spread[row]))
                .collect()
        });
        let mut set_aside = Vec::new();
        for posterior in &mut posteriors {
            let spread = &mut posterior.standard_error;
            set_aside = unknown.iter().map(|&row| std::mem::take(&mut spread[row])).collect();
        }
        let (mut mean, score_derivative) = match posteriors.first() {
            Some(posterior) if self.integrates => {
                at[0].posterior_mean(posterior)?
            }
            _ => (self.law.inverse_link_array(eta_of(&self.center)?.view())?, None),
        };
        let (mut credible, mut observation) = match (&self.bands, posteriors.pop().zip(at.last())) {
            (Some(bands), Some((posterior, &at))) => {
                let (credible, observation) = self.bands(bands, at, posterior, terms)?;
                (Some(credible), observation)
            }
            _ => (None, None),
        };
        for (&row, spread) in unknown.iter().zip(set_aside) {
            mean[row] = f64::NAN;
            if let Some(band) = &mut credible {
                band.eta_standard_error[row] = spread;
                for values in [
                    &mut band.eta_lower,
                    &mut band.eta_upper,
                    &mut band.standard_error,
                    &mut band.lower,
                    &mut band.upper,
                    &mut band.complement,
                ] {
                    values[row] = f64::NAN;
                }
            }
            if let Some(band) = &mut observation {
                (band.lower[row], band.upper[row]) = (f64::NAN, f64::NAN);
            }
        }
        Ok(PosteriorPrediction {
            mean_plugin,
            mean,
            score_derivative,
            point_covariance: if self.integrates {
                Some(InferenceCovarianceMode::Conditional)
            } else {
                self.center.as_ref().map(|_| self.point_law)
            },
            credible,
            observation,
            eta,
        })
    }

    fn bands(
        &self,
        bands: &Bands,
        at: &dyn Predictor,
        posterior: EtaPosterior<'_>,
        terms: RowTerms<'_>,
    ) -> Result<(CredibleBand, Option<ObservationBand>), EstimationError> {
        let refuse = |reason: String| Err(EstimationError::InvalidInput(reason));
        let (input, eta) = (posterior.input, posterior.eta);
        if terms.extrapolation_variance.is_some()
            && (posterior.truncated.is_some()
                || self.predictor.coefficients() != input.design.ncols())
        {
            return refuse(
                "a band cannot add extrapolation variance to an inequality-truncated posterior or \
                 to a model of several coefficient blocks"
                    .to_string(),
            );
        }
        let BandRequest {
            level,
            covariance,
            observation,
        } = bands.request;
        let (eta_lower, eta_upper) = match &posterior.truncated {
            Some(truncated) => {
                // The law is a truncated normal at the fitted scale. Taken at the normal level of the
                // fit's own multiplier, its ends are the free fit's wherever no bound is in reach.
                let level = match bands.reference {
                    IntervalReference::Normal => level,
                    estimated => 1.0 - 2.0 * normal_cdf(-estimated.central_multiplier(level)?),
                };
                let ends = truncated.by_contrasts(input, eta, |contrasts, centre| {
                    let intervals = truncated
                        .law
                        .equal_tailed_intervals(contrasts, level)
                        .map_err(EstimationError::InvalidInput)?;
                    Ok(intervals
                        .into_iter()
                        .zip(centre)
                        .map(|((low, high), centre)| (centre + low, centre + high))
                        .collect())
                })?;
                let (lower, upper): (Vec<_>, Vec<_>) = ends.into_iter().unzip();
                (Array1::from(lower), Array1::from(upper))
            }
            None => {
                let half = bands.reference.central_multiplier(level)? * &posterior.standard_error;
                (eta - &half, eta + &half)
            }
        };
        let (lower, upper) = transform_eta_interval(&eta_lower, &eta_upper, bands.domain, |eta| {
            self.law.inverse_link_array(eta.view())
        })?;
        let moments = at.posterior_moments(&posterior)?;
        if let Some(row) = moments.variance.iter().position(|value| value.is_nan()) {
            return refuse(format!(
                "the posterior variance of the mean at row {row} is not a number (η = {:e}, \
                 SE = {:e})",
                eta[row], posterior.standard_error[row]
            ));
        }
        let observation = if observation {
            self.observation(bands, at, &posterior, &moments, terms.weights)?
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
                complement: moments.complement,
            },
            observation,
        ))
    }

    fn observation(
        &self,
        bands: &Bands,
        at: &dyn Predictor,
        posterior: &EtaPosterior<'_>,
        moments: &MeanMoments,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<Option<ObservationBand>, EstimationError> {
        let response = &self.law.spec.response;
        let variance = match at.fitted_scale() {
            // The noise integrates the posterior behind `moments`, so that both terms of the law of
            // total variance are one law's (gam#4326).
            Some(scale) => {
                let noise = scale.scale_moments(posterior.input, posterior.covariance)?;
                Some(noise.square + &moments.variance)
            }
            None => fresh_response_variance(response, moments, self.fit, weights)?,
        };
        let Some(variance) = variance else {
            return Ok(None);
        };
        observation_band(
            response,
            moments,
            &variance,
            weights.filter(|_| self.fit.artifacts.binomial_trial_counts),
            bands.reference,
            bands.request.level,
        )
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
    with_posterior(&predictor, fit, None, bands, |posterior| {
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
    use crate::predict::test_support::{
        corrected_half_normal_fit, declined_half_normal_fit, half_normal_fit,
        half_normal_fit_beside, mean_fit, profiled_fit,
    };
    use InferenceCovarianceMode::{Conditional, SmoothingCorrected};
    use gam_math::probability::standard_normal_quantile;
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

    /// The coefficients of such a fit are its mode, which `mean` never holds.
    #[test]
    fn a_fit_without_a_posterior_mean_is_refused_with_and_without_bands() {
        let fit = declined_half_normal_fit();
        for family in [LikelihoodSpec::gaussian_identity(), LikelihoodSpec::poisson_log()] {
            for bands in [None, Some(&BAND)] {
                let served = predict(array![[1.0]], &family, &fit, bands, RowTerms::default());
                let reason = refusal(served);
                assert!(reason.contains("requires posterior-mean coefficients"), "{reason}");
            }
        }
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
        // Under a curved link it moves the mean, asked for a band or not.
        let extra = array![0.0, 0.09];
        for bands in [None, Some(&BAND)] {
            let terms = RowTerms {
                extrapolation_variance: Some(&extra),
                ..RowTerms::default()
            };
            let family = LikelihoodSpec::poisson_log();
            let found = predict(array![[1.0], [1.0]], &family, &fit, bands, terms);
            let mean = found.expect("a prediction").mean;
            for (mean, variance) in mean.iter().zip([0.16_f64, 0.25]) {
                assert!((mean / (0.5 + 0.5 * variance).exp() - 1.0_f64).abs() < 1e-12, "{mean}");
            }
        }
        let truncated = half_normal_fit();
        assert!(refusal(with(array![0.0, 0.09], &truncated)).contains("inequality-truncated"));
    }

    #[test]
    fn an_adaptive_link_without_its_fitted_state_is_refused() {
        let state = gam_problem::BetaLogisticState::at(0.7, -0.4);
        let family = LikelihoodSpec::new(ResponseFamily::Binomial, InverseLink::BetaLogistic(state));
        let mut fit = mean_fit(array![0.0], array![[0.25]]);
        let served = |fit: &UnifiedFitResult| {
            predict(array![[1.0]], &family, fit, None, RowTerms::default())
        };
        assert!(refusal(served(&fit)).contains("beta-logistic"));
        fit.fitted_link = FittedLinkState::BetaLogistic {
            state,
            covariance: None,
        };
        served(&fit).expect("a fit that carries its state");
    }

    /// The point is `E[g⁻¹(η)]` beside the linear predictor at the fitted coefficients (gam#1602). No
    /// band moves it, a saved fit reproduces it, and a fit that withheld its covariance integrates
    /// its Hessian for the point and refuses the band (gam#2985).
    #[test]
    fn a_component_without_weight_leaves_the_mixture_as_it_is() {
        let parts = [(0.25, (0.2, 0.01, 0.8)), (0.75, (0.6, 0.03, 0.4))];
        let (mean, variance, complement) = mixture_moments(&parts);
        assert!((mean - 0.5).abs() < 1e-15 && (complement - 0.5).abs() < 1e-15);
        assert!((variance - (0.025 + 0.1875 * 0.4_f64.powi(2))).abs() < 1e-15, "{variance}");
        for at in 0..=2 {
            let mut with = parts.to_vec();
            with.insert(at, (0.0, (0.9, 0.05, 0.1)));
            assert_eq!(mixture_moments(&with), (mean, variance, complement));
        }
    }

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

    /// Beside a bound, a free coefficient has the interval it has in a fit without one, and the
    /// bounded one leaves out as much probability.
    #[test]
    fn a_constrained_band_knows_that_the_scale_was_estimated() {
        let mut fit = half_normal_fit_beside(1);
        fit.likelihood_scale = LikelihoodScaleMetadata::ProfiledGaussian;
        fit.inference = profiled_fit(Array1::zeros(2), Array2::eye(2)).inference;
        let family = LikelihoodSpec::gaussian_identity();
        let design = array![[0.0, 1.0], [1.0, 0.0]];
        let band = predict(design, &family, &fit, Some(&BAND), RowTerms::default())
            .expect("a prediction")
            .credible
            .expect("its band");
        // t₁₄(0.975), where the normal quantile is 1.96.
        let multiplier = 2.144_786_687_917;
        let tail = normal_cdf(-multiplier);
        let quantile = |probability: f64| standard_normal_quantile(probability).expect("a quantile");
        for (found, expected) in [
            (band.eta_lower[0], -multiplier),
            (band.eta_upper[0], multiplier),
            (band.eta_lower[1], quantile(0.5 + 0.5 * tail)),
            (band.eta_upper[1], quantile(1.0 - 0.5 * tail)),
        ] {
            assert!((found - expected).abs() < 1e-6, "{found}, not {expected}");
        }
    }

    /// A bound out of reach is no information. Such a fit took the normal quantile where the free
    /// one takes Student's: 12 % too narrow on the ten residual degrees of freedom here.
    #[test]
    fn a_bound_out_of_reach_keeps_the_interval_of_the_free_fit() {
        use crate::predict::{PredictOptions, predict_table};
        use gam_models::fit_orchestration::FitConfig;
        use gam_models::inference::model::FittedModel;
        use gam_models::inference::model_payload_builders::fit_formula_to_payload;
        let noise = [0.3, -0.2, 0.1, 0.4, -0.5, 0.2, -0.1, -0.3, 0.5, 0.0, -0.4, 0.1];
        let records = (0..12)
            .map(|row| {
                let x = row as f64 / 11.0;
                vec![(x + noise[row]).to_string(), x.to_string()].into()
            })
            .collect();
        let columns = ["y", "x"].map(String::from).to_vec();
        let data = gam_data::encode_recordswith_inferred_schema(columns, records)
            .expect("encode twelve rows");
        let config = FitConfig { family: Some("gaussian".to_string()), ..FitConfig::default() };
        let options = PredictOptions {
            level: Some(0.95),
            covariance_mode: Some(InferenceCovarianceMode::Conditional),
            ..PredictOptions::default()
        };
        let [free, bounded] = ["", "min=-100, max=100, "].map(|bounds| {
            let formula = format!("y ~ linear(x, {bounds}double_penalty=false)");
            let payload = fit_formula_to_payload(formula, &data, &config).expect("a fit");
            let model = FittedModel::from_payload(payload);
            let fit = model.payload().fit_result.as_ref().expect("the saved fit");
            assert_eq!(
                fit.geometry.as_ref().is_some_and(|geometry| geometry.constrained_posterior.is_some()),
                !bounds.is_empty(),
            );
            predict_table(&model, &data, &options).expect("an interval at the fitted rows")
        });
        for edge in ["posterior_mean_lower", "posterior_mean_upper"] {
            let [free, bounded] =
                [&free, &bounded].map(|table| table.column(edge).expect("a published edge"));
            for (free, bounded) in free.iter().zip(bounded) {
                assert!((free - bounded).abs() < 1e-8, "free {free}, bounded {bounded}");
            }
        }
    }

    /// A sandwich covariance and the uncertainty of an estimated score are added to the published
    /// covariance after the solve. The free coefficient is then `N(0, 1 + 3)`; the bounded one keeps
    /// its half-normal.
    #[test]
    fn a_constrained_band_holds_what_was_added_to_the_covariance() {
        let mut fit = half_normal_fit_beside(1);
        fit.add_coefficient_covariance_correction(&array![[0.0, 0.0], [0.0, 3.0]])
            .expect("a wider covariance");
        let family = LikelihoodSpec::gaussian_identity();
        let design = array![[0.0, 1.0], [1.0, 0.0]];
        let band = predict(design, &family, &fit, Some(&BAND), RowTerms::default())
            .expect("a prediction")
            .credible
            .expect("its band");
        let quantile = |probability: f64| standard_normal_quantile(probability).expect("a quantile");
        assert!((band.eta_standard_error[0] - 2.0).abs() < 1e-12);
        for (found, expected) in [
            (band.eta_lower[0], 2.0 * quantile(0.025)),
            (band.eta_upper[0], 2.0 * quantile(0.975)),
            (band.eta_lower[1], quantile(0.5125)),
            (band.eta_upper[1], quantile(0.9875)),
        ] {
            assert!((found - expected).abs() < 1e-6, "{found}, not {expected}");
        }
    }

    /// `E[e^{tβ}] = 2·e^{t²/2}·Φ(t)` for the half-normal `β = |N(0, 1)|`. The normal law with its mean
    /// and variance gives 2.664 for the mean of `e^β`, not 2.774.
    #[test]
    fn a_curved_link_averages_over_the_truncated_law_of_a_constrained_fit() {
        let moment = |t: f64| 2.0 * (0.5 * t * t).exp() * gam_math::probability::normal_cdf(t);
        let family = LikelihoodSpec::poisson_log();
        let fit = half_normal_fit();
        let of = |bands| {
            predict(array![[0.5], [-1.0]], &family, &fit, bands, RowTerms::default())
                .expect("a prediction")
        };
        let (point, banded) = (of(None), of(Some(&BAND)));
        assert_eq!(point.mean, banded.mean);
        let band = banded.credible.expect("its band");
        for (row, slope) in [0.5, -1.0].into_iter().enumerate() {
            let (mean, square) = (moment(slope), moment(2.0 * slope));
            let deviation = (square - mean * mean).sqrt();
            assert!((point.mean[row] - mean).abs() < 1e-3 * deviation, "{}", point.mean);
            assert!((band.standard_error[row] / deviation - 1.0).abs() < 5e-3);
            assert!((point.mean_plugin[row] / (slope * fit.beta[0]).exp() - 1.0).abs() < 1e-14);
        }
    }

    /// gam#3229: with the correction `C = 3` on the wall the law is the half-normal `|N(0, 4)|`, and
    /// the standard error and the band are both its own.
    #[test]
    fn a_constrained_smoothing_corrected_band_is_the_wider_half_normals_3229() {
        let fit = corrected_half_normal_fit(3.0);
        assert_eq!(fit.published_covariance_mode(), SmoothingCorrected);
        let request = BandRequest {
            covariance: SmoothingCorrected,
            ..BAND
        };
        let band = credible(&fit, &request);
        let spread = 2.0 * (1.0 - std::f64::consts::FRAC_2_PI).sqrt();
        assert!((band.eta_standard_error[0] - spread).abs() < 1e-12);
        for (found, probability) in [(band.eta_lower[0], 0.5125), (band.eta_upper[0], 0.9875)] {
            let expected = 2.0 * standard_normal_quantile(probability).expect("a quantile");
            assert!((found - expected).abs() < 1e-12);
        }
        let conditional = credible(&fit, &BAND);
        assert!((band.eta_upper[0] - conditional.eta_upper[0]).abs() > 1e-3);
    }
}
