use crate::inference::predict_io::PredictResult;
use crate::transformation_normal::CtnTransformTable;
use gam_problem::types::{
    LikelihoodScaleMetadata, LikelihoodSpec, ResponseFamily, is_valid_tweedie_power,
};
use gam_solve::estimate::EstimationError;
use ndarray::{Array1, Array2, ArrayView1};
use rand::RngExt as _;

/// The scalar noise parameter of a fitted family, the value handed to
/// [`NoiseModel::from_likelihood`] / [`generativespec_from_predict`] as
/// `gaussian_scale`.
///
/// The dispersion is estimated with the mean and recorded in the fit's
/// [`LikelihoodScaleMetadata`]. The value inside the response spec
/// (`likelihood.response`) is only where that estimate started, so drawing with it
/// gives data of the wrong spread (#678, #769, #770, #771, #1124). Every front door
/// asks here. A dispersion location-scale fit has a dispersion per row instead
/// ([`NoiseModel::from_likelihood_with_per_row_dispersion`]).
///
/// `standard_deviation` is used only by a profiled Gaussian. Families without a
/// scalar noise parameter return `Ok(None)`; unresolved or inconsistent scale
/// metadata is an error.
pub fn family_noise_parameter(
    scale: LikelihoodScaleMetadata,
    standard_deviation: f64,
    likelihood: &LikelihoodSpec,
) -> Result<Option<f64>, EstimationError> {
    let invalid = |reason: String| {
        EstimationError::InvalidInput(format!(
            "{} generative scale is unresolved: {reason}",
            likelihood.pretty_name()
        ))
    };
    let positive = |name: &str, value: f64| {
        if value.is_finite() && value > 0.0 {
            Ok(Some(value))
        } else {
            Err(invalid(format!(
                "{name} must be finite and strictly positive, got {value}"
            )))
        }
    };
    match (&likelihood.response, scale) {
        (ResponseFamily::Gaussian, LikelihoodScaleMetadata::ProfiledGaussian) => {
            if standard_deviation.is_finite() && standard_deviation >= 0.0 {
                Ok(Some(if standard_deviation == 0.0 {
                    0.0
                } else {
                    standard_deviation
                }))
            } else {
                Err(invalid(format!(
                    "profiled Gaussian sigma must be finite and non-negative, got {standard_deviation}"
                )))
            }
        }
        (
            ResponseFamily::Gaussian,
            LikelihoodScaleMetadata::FixedDispersion { phi }
            | LikelihoodScaleMetadata::EstimatedDispersion { phi },
        ) => positive("Gaussian dispersion", phi).map(|_| Some(phi.sqrt())),
        // Inverse-Gaussian: `gaussian_scale` carries the dispersion φ of
        // `Var(Y) = φ μ³`, estimated at the converged mean.
        (
            ResponseFamily::InverseGaussian,
            LikelihoodScaleMetadata::FixedDispersion { phi }
            | LikelihoodScaleMetadata::EstimatedDispersion { phi },
        ) => positive("inverse-Gaussian dispersion phi", phi),
        // The variance power is read off the family spec by `from_likelihood`.
        (
            ResponseFamily::Tweedie { .. },
            LikelihoodScaleMetadata::EstimatedTweediePhi { phi }
            | LikelihoodScaleMetadata::FixedDispersion { phi },
        ) => positive("Tweedie dispersion phi", phi),
        (
            ResponseFamily::NegativeBinomial {
                theta: _,
                theta_fixed: false,
            },
            LikelihoodScaleMetadata::EstimatedNegBinTheta {
                theta: metadata_theta,
            },
        )
        | (
            ResponseFamily::NegativeBinomial {
                theta: _,
                theta_fixed: true,
            },
            LikelihoodScaleMetadata::FixedNegBinTheta {
                theta: metadata_theta,
            },
        ) => positive("negative-binomial theta", metadata_theta),
        (
            ResponseFamily::Beta { .. },
            LikelihoodScaleMetadata::EstimatedBetaPhi { phi: metadata_phi },
        ) => positive("Beta precision phi", metadata_phi),
        (ResponseFamily::Gamma, LikelihoodScaleMetadata::FixedGammaShape { shape })
        | (ResponseFamily::Gamma, LikelihoodScaleMetadata::EstimatedGammaShape { shape }) => {
            positive("Gamma shape", shape)
        }
        // Poisson / Binomial have no free dispersion (`phi = 1`). The Student-t
        // scale and degrees of freedom are the fitted values stored on the
        // response spec itself (the likelihood carries the unit
        // exponential-dispersion multiplier), which `from_likelihood` reads
        // directly, so none of the three takes a scalar noise parameter.
        (
            ResponseFamily::Binomial | ResponseFamily::Poisson | ResponseFamily::StudentT { .. },
            LikelihoodScaleMetadata::FixedDispersion { phi },
        ) if phi.to_bits() == 1.0_f64.to_bits() => Ok(None),
        (ResponseFamily::RoystonParmar, _) => Err(invalid(
            "Royston-Parmar has no generic scalar generative noise parameter".to_string(),
        )),
        (_, metadata) => Err(invalid(format!(
            "family and likelihood-scale metadata are inconsistent: {metadata:?}"
        ))),
    }
}

/// Observation-noise model used for generative sampling.
#[derive(Clone, Debug)]
pub enum NoiseModel {
    Gaussian {
        /// Per-observation standard deviation.
        sigma: Array1<f64>,
    },
    Poisson,
    Tweedie {
        p: f64,
        /// Per-observation dispersion φ (> 0). A scalar-dispersion fit broadcasts
        /// one value to every row; a dispersion location-scale fit (#913/#1125)
        /// supplies the fitted per-row φ = 1/exp(eta_d(x)).
        phi: Array1<f64>,
    },
    NegativeBinomial {
        /// Per-observation overdispersion θ (> 0); see `Tweedie::phi`.
        theta: Array1<f64>,
    },
    Beta {
        /// Per-observation precision φ (> 0); see `Tweedie::phi`.
        phi: Array1<f64>,
    },
    Gamma {
        /// Per-observation Gamma shape k (> 0), with mean-driven scale; see
        /// `Tweedie::phi`.
        shape: Array1<f64>,
    },
    InverseGaussian {
        /// Per-observation dispersion φ (> 0) of `Var(Y) = φ μ³`; see
        /// `Tweedie::phi`.
        phi: Array1<f64>,
    },
    /// Location-scale Student-t: `y = mean + sigma * T_nu`. Both `sigma` and
    /// `nu` are the fitted values stored on the Student-t response spec.
    StudentT { sigma: f64, nu: f64 },
    Bernoulli,
    /// Grouped binomial proportion: row `i` is `K_i / m_i` with
    /// `K_i ~ Binomial(m_i, mean_i)`. This is the observation law of a binomial
    /// fit that read its prior weights as trial counts, whose response is the
    /// proportion `y = k/m` with weight `m`. `trials[i]` is the trial count
    /// `m_i`, an integer in `[1, 2^53]`; a row with one trial is a Bernoulli
    /// draw.
    BinomialProportion { trials: Array1<f64> },
    /// Row-specific categorical response law.
    ///
    /// `probabilities[[i, j]]` is the fitted probability that observation `i`
    /// takes `labels[j]`. This is the natural saved-response representation for
    /// competing-risk event-window generation: label zero means no event in the
    /// requested window and positive labels identify the persisted causes.
    Categorical {
        probabilities: Array2<f64>,
        labels: Array1<f64>,
    },
    /// Inverse-transform sampling for a conditional transformation-normal model
    /// (#1613). The fitted transform `h(·|x_i)` is strictly increasing in `y` and
    /// `h(Y|x) ~ N(0, 1)`, so a response-scale draw is `Y = h⁻¹(Z | x_i)` with
    /// `Z ~ N(0, 1)`.
    ///
    /// The conditional mean `E[Y|x]` of `predict` (#1612) reads the same
    /// [`CtnTransformTable`], the transform's own polynomials with its affine tails.
    /// The tails are part of the law: a latent draw past `h(y_hi|x)` comes with
    /// probability `1 − Φ(h(y_hi|x))`, about `1/(n+1)` for a calibrated fit, and
    /// without them the ends of the training range would be atoms of the sampled law
    /// (gam#2600).
    TransformationNormalQuantile {
        /// The fitted transform and its tails, one row per observation.
        table: CtnTransformTable,
    },
}

/// First-class generative specification: mean process + observation noise.
#[derive(Clone, Debug)]
pub struct GenerativeSpec {
    pub mean: Array1<f64>,
    pub noise: NoiseModel,
}

impl GenerativeSpec {
    /// Number of observations `n` in the mean vector, matching the row
    /// count of the design used to produce this generative specification.
    pub fn nobs(&self) -> usize {
        self.mean.len()
    }
}

/// Build a generative specification for built-in GAM families from eta/mean.
///
/// `binomial_trial_counts` says the fit read its binomial prior weights as
/// trial counts (its responses were proportions `k/m` with weight `m`). A new
/// row's weight is then its trial count and its replicate is the proportion
/// `Binomial(m, p)/m`; without weights every row has one trial, a Bernoulli
/// draw.
pub fn generativespec_from_predict(
    prediction: PredictResult,
    likelihood: LikelihoodSpec,
    gaussian_scale: Option<f64>,
    prior_weights: Option<&Array1<f64>>,
    binomial_trial_counts: bool,
) -> Result<GenerativeSpec, EstimationError> {
    let mut noise =
        NoiseModel::from_likelihood(&likelihood, prediction.mean.len(), gaussian_scale)?;
    // Analytic prior weights are precisions for every continuous
    // exponential-dispersion family: the fit's likelihood (and its Pearson
    // dispersion estimate) is built on `Var(y_i) = phi V(mu_i) / w_i`.
    // `from_likelihood` broadcasts the pooled scalar dispersion to every row
    // (the correct value for an unweighted fit), so rescale it per row here
    // whenever the fit carried prior weights (#2025).
    if let Some(weights) = prior_weights {
        apply_precision_prior_weights(&mut noise, weights)?;
    }
    if let (true, NoiseModel::Bernoulli, Some(weights)) =
        (binomial_trial_counts, &noise, prior_weights)
    {
        noise = NoiseModel::BinomialProportion {
            trials: binomial_trials_from_prior_weights(weights, prediction.mean.len())?,
        };
    }
    Ok(GenerativeSpec {
        mean: prediction.mean,
        noise,
    })
}

/// Thread analytic (precision) prior weights `w_i` into a broadcast observation
/// law, so each row is drawn from `Var(y_i) = phi V(mu_i) / w_i` exactly as the
/// fit's likelihood defines it:
///
/// * Gaussian: `sigma_i = sigma_hat / sqrt(w_i)`;
/// * Gamma: `Var = mu^2 / (k w_i)`, i.e. shape `k_i = k w_i` (the scale
///   `mu_i / k_i` keeps the mean at `mu_i`);
/// * inverse Gaussian: `Var = phi mu^3 / w_i`, i.e. `phi_i = phi / w_i`;
/// * Tweedie: `Var = phi mu^p / w_i`, i.e. `phi_i = phi / w_i`.
///
/// Poisson, negative binomial and Beta fits read prior weights as frequency
/// counts (replicated rows, not a per-row precision). The Bernoulli noise model
/// describes one binary outcome; its prior weights do not rescale that law.
/// Student-t, categorical and transformation-normal laws carry no analytic-weight
/// observation scale here. The weights are the same non-negative weights the fit
/// consumed; a zero or non-finite weight has no finite observation variance under
/// the precision model, so it is rejected rather than silently producing a
/// degenerate draw scale.
fn apply_precision_prior_weights(
    noise: &mut NoiseModel,
    weights: &Array1<f64>,
) -> Result<(), EstimationError> {
    match noise {
        NoiseModel::Gaussian { sigma } => {
            scale_rows_by_prior_weights(sigma, weights, true, |sigma, w| sigma / w.sqrt())
        }
        NoiseModel::Gamma { shape } => {
            scale_rows_by_prior_weights(shape, weights, false, |shape, w| shape * w)
        }
        NoiseModel::InverseGaussian { phi } | NoiseModel::Tweedie { phi, .. } => {
            scale_rows_by_prior_weights(phi, weights, false, |phi, w| phi / w)
        }
        // A prior weight on a proportion is a trial-count multiplier; the sampler's
        // trial-count check is the one owner of integrality.
        NoiseModel::BinomialProportion { trials } => {
            scale_rows_by_prior_weights(trials, weights, false, |trials, w| trials * w)
        }
        NoiseModel::Poisson
        | NoiseModel::NegativeBinomial { .. }
        | NoiseModel::Beta { .. }
        | NoiseModel::Bernoulli
        | NoiseModel::StudentT { .. }
        | NoiseModel::Categorical { .. }
        | NoiseModel::TransformationNormalQuantile { .. } => Ok(()),
    }
}

fn scale_rows_by_prior_weights(
    values: &mut Array1<f64>,
    weights: &Array1<f64>,
    allow_zero: bool,
    scale: impl Fn(f64, f64) -> f64,
) -> Result<(), EstimationError> {
    if weights.len() != values.len() {
        crate::bail_invalid_estim!(
            "prior weights length {} does not match observation count {}",
            weights.len(),
            values.len()
        );
    }
    for (row, (value, &w)) in values.iter_mut().zip(weights.iter()).enumerate() {
        if !(w.is_finite() && w > 0.0) {
            crate::bail_invalid_estim!(
                "replicate precision prior weights must be finite and > 0; got {w}"
            );
        }
        let scaled = scale(*value, w);
        if !scaled.is_finite() || !(scaled > 0.0 || (allow_zero && *value == 0.0 && scaled == 0.0))
        {
            crate::bail_invalid_estim!(
                "replicate precision-scaled parameter at row {row} is not representable: {scaled}"
            );
        }
        *value = scaled;
    }
    Ok(())
}

/// The trial counts of a trial-count binomial fit's new rows: the prior
/// weights, each an integer in `[1, 2^53]`. A weight that is not a trial count
/// names no binomial observation law, so it is refused with its row.
fn binomial_trials_from_prior_weights(
    weights: &Array1<f64>,
    nobs: usize,
) -> Result<Array1<f64>, EstimationError> {
    if weights.len() != nobs {
        crate::bail_invalid_estim!(
            "prior weights length {} does not match observation count {nobs}",
            weights.len()
        );
    }
    if let Some((row, &value)) = weights
        .iter()
        .enumerate()
        .find(|&(_, &value)| !crate::probability::is_binomial_trial_count(value))
    {
        crate::bail_invalid_estim!(
            "binomial replicate at row {row}: the fit read its weights as trial counts, so a \
             new row's weight is its trial count, an integer in [1, 2^53]; got {value}"
        );
    }
    Ok(weights.clone())
}

impl NoiseModel {
    /// The observation model of `nobs` rows of a fitted `LikelihoodSpec`, with the one
    /// noise parameter `gaussian_scale` of [`family_noise_parameter`] for all rows.
    pub fn from_likelihood(
        likelihood: &LikelihoodSpec,
        nobs: usize,
        gaussian_scale: Option<f64>,
    ) -> Result<NoiseModel, EstimationError> {
        let positive = |name: &str, value: Option<f64>| {
            Self::require_positive_noise_parameter(likelihood, name, value)
        };
        let dispersion = match &likelihood.response {
            ResponseFamily::Gaussian => {
                let sigma =
                    Self::require_noise_parameter(likelihood, "Gaussian sigma", gaussian_scale)?;
                if sigma < 0.0 {
                    crate::bail_invalid_estim!(
                        "{} generative sampling requires Gaussian sigma >= 0; got {sigma}",
                        likelihood.pretty_name()
                    );
                }
                return Ok(NoiseModel::Gaussian {
                    sigma: Array1::from_elem(nobs, sigma),
                });
            }
            ResponseFamily::Binomial => return Ok(NoiseModel::Bernoulli),
            ResponseFamily::Poisson => return Ok(NoiseModel::Poisson),
            ResponseFamily::StudentT { sigma, nu } => {
                return Ok(NoiseModel::StudentT {
                    sigma: positive("Student-t scale sigma", Some(*sigma))?,
                    nu: positive("Student-t degrees of freedom nu", Some(*nu))?,
                });
            }
            ResponseFamily::RoystonParmar => {
                return Err(EstimationError::InvalidInput(
                    "RoystonParmar generative sampling is not exposed via generic generation"
                        .to_string(),
                ));
            }
            ResponseFamily::Tweedie { .. } => positive("Tweedie dispersion phi", gaussian_scale)?,
            ResponseFamily::NegativeBinomial { .. } => {
                positive("negative-binomial theta", gaussian_scale)?
            }
            // Without a fit the spec's own precision holds. A fitted model comes through
            // `family_noise_parameter`, which refuses a Beta scale it does not know, so
            // `None` here never hides an estimate (#770).
            ResponseFamily::Beta { .. } => positive(
                "beta-regression phi",
                gaussian_scale.or_else(|| likelihood.fixed_dispersion()),
            )?,
            ResponseFamily::Gamma => positive("Gamma shape", gaussian_scale)?,
            ResponseFamily::InverseGaussian => {
                positive("inverse-Gaussian dispersion phi", gaussian_scale)?
            }
        };
        Self::from_likelihood_with_per_row_dispersion(
            likelihood,
            Array1::from_elem(nobs, dispersion),
        )
    }

    /// The observation model of a family with a dispersion, one value per row in the
    /// model's own units: NB θ, Gamma shape, Beta φ, inverse-Gaussian φ, Tweedie φ. A
    /// dispersion location-scale fit (#1125) gives its fitted surface here.
    pub fn from_likelihood_with_per_row_dispersion(
        likelihood: &LikelihoodSpec,
        dispersion: Array1<f64>,
    ) -> Result<NoiseModel, EstimationError> {
        for (index, &value) in dispersion.iter().enumerate() {
            if !(value.is_finite() && value > 0.0) {
                crate::bail_invalid_estim!(
                    "{} per-row generative dispersion at index {index} must be finite and strictly positive, got {value}",
                    likelihood.pretty_name()
                );
            }
        }
        match &likelihood.response {
            ResponseFamily::Tweedie { p } if is_valid_tweedie_power(*p) => {
                Ok(NoiseModel::Tweedie { p: *p, phi: dispersion })
            }
            ResponseFamily::Tweedie { p } => Err(EstimationError::InvalidInput(format!(
                "Tweedie variance power must be finite and strictly between 1 and 2; got {p}"
            ))),
            ResponseFamily::NegativeBinomial { .. } => {
                Ok(NoiseModel::NegativeBinomial { theta: dispersion })
            }
            ResponseFamily::Beta { .. } => Ok(NoiseModel::Beta { phi: dispersion }),
            ResponseFamily::Gamma => Ok(NoiseModel::Gamma { shape: dispersion }),
            ResponseFamily::InverseGaussian => Ok(NoiseModel::InverseGaussian { phi: dispersion }),
            other => Err(EstimationError::InvalidInput(format!(
                "per-row dispersion generative sampling is only defined for the families with a \
                 dispersion (Gamma/NegativeBinomial/Beta/Tweedie/InverseGaussian); got {other:?}"
            ))),
        }
    }

    fn require_noise_parameter(
        likelihood: &LikelihoodSpec,
        parameter_name: &str,
        value: Option<f64>,
    ) -> Result<f64, EstimationError> {
        let value = value.ok_or_else(|| {
            EstimationError::InvalidInput(format!(
                "{} generative sampling requires fitted {parameter_name}",
                likelihood.pretty_name()
            ))
        })?;
        if value.is_finite() {
            Ok(value)
        } else {
            Err(EstimationError::InvalidInput(format!(
                "{} generative sampling requires finite {parameter_name}; got {value}",
                likelihood.pretty_name()
            )))
        }
    }

    fn require_positive_noise_parameter(
        likelihood: &LikelihoodSpec,
        parameter_name: &str,
        value: Option<f64>,
    ) -> Result<f64, EstimationError> {
        let value = Self::require_noise_parameter(likelihood, parameter_name, value)?;
        if value > 0.0 {
            Ok(value)
        } else {
            Err(EstimationError::InvalidInput(format!(
                "{} generative sampling requires {parameter_name} > 0; got {value}",
                likelihood.pretty_name()
            )))
        }
    }

    /// Refuse a model whose rows are not the `n` rows of the mean.
    fn check_rows(&self, n: usize) -> Result<(), EstimationError> {
        let (name, rows) = match self {
            Self::Gaussian { sigma } => ("Gaussian sigma", sigma.len()),
            Self::Tweedie { phi, .. } => ("Tweedie dispersion phi", phi.len()),
            Self::NegativeBinomial { theta } => ("NegativeBinomial theta", theta.len()),
            Self::Beta { phi } => ("Beta phi", phi.len()),
            Self::Gamma { shape } => ("Gamma shape", shape.len()),
            Self::InverseGaussian { phi } => ("inverse-Gaussian phi", phi.len()),
            Self::BinomialProportion { trials } => ("binomial trial count", trials.len()),
            Self::Categorical { probabilities, .. } => {
                ("categorical probability", probabilities.nrows())
            }
            Self::TransformationNormalQuantile { table } => {
                ("transformation-normal transform table", table.nrows())
            }
            Self::Poisson | Self::StudentT { .. } | Self::Bernoulli => return Ok(()),
        };
        if rows != n {
            crate::bail_invalid_estim!("{name} length {rows} does not match mean length {n}");
        }
        Ok(())
    }
}

/// The sampling law `built`, or its refusal by the library with the `parameters` it
/// was built from.
fn law<D>(
    built: Result<D, impl std::fmt::Display>,
    parameters: std::fmt::Arguments<'_>,
) -> Result<D, EstimationError> {
    built.map_err(|error| {
        EstimationError::InvalidInput(format!("invalid {parameters}: {error}"))
    })
}

/// The dispersion of `row`, finite and positive.
fn row_dispersion(values: &Array1<f64>, row: usize, name: &str) -> Result<f64, EstimationError> {
    let value = values[row];
    if !(value.is_finite() && value > 0.0) {
        crate::bail_invalid_estim!("invalid {name} at row {row}: {value}");
    }
    Ok(value)
}

/// Whether a mean on the non-negative numbers is zero, where its law is a point at zero.
fn mean_is_zero(mean: f64, row: usize, name: &str) -> Result<bool, EstimationError> {
    if mean < 0.0 {
        crate::bail_invalid_estim!("{name} mean at row {row} must be non-negative, got {mean}");
    }
    Ok(mean == 0.0)
}

fn check_positive_mean(mean: f64, row: usize, name: &str) -> Result<(), EstimationError> {
    if !(mean > 0.0) {
        crate::bail_invalid_estim!("{name} mean at row {row} must be strictly positive, got {mean}");
    }
    Ok(())
}

/// A parameter formed from the row's mean and dispersion, refused where it leaves the
/// range of the floating-point numbers.
fn representable(
    value: f64,
    row: usize,
    name: &str,
    (mean, dispersion): (f64, f64),
) -> Result<f64, EstimationError> {
    if !(value.is_finite() && value > 0.0) {
        crate::bail_invalid_estim!(
            "{name} at row {row} is not representable: {value} at mean {mean} and dispersion {dispersion}"
        );
    }
    Ok(value)
}

/// Draw one synthetic observation vector from a generative spec.
pub fn sampleobservations<R: rand::Rng + ?Sized>(
    spec: &GenerativeSpec,
    rng: &mut R,
) -> Result<Array1<f64>, EstimationError> {
    if spec.mean.iter().any(|m| !m.is_finite()) {
        crate::bail_invalid_estim!("generative mean contains non-finite values");
    }
    spec.noise.check_rows(spec.nobs())?;
    let mut y = Array1::<f64>::zeros(spec.nobs());
    for (row, (value, &mean)) in y.iter_mut().zip(&spec.mean).enumerate() {
        *value = sample_row(&spec.noise, row, mean, rng)?;
    }
    Ok(y)
}

/// Draw the observation of one row, whose finite mean is `mean`.
fn sample_row<R: rand::Rng + ?Sized>(
    noise: &NoiseModel,
    row: usize,
    mean: f64,
    rng: &mut R,
) -> Result<f64, EstimationError> {
    use rand_distr::Distribution as _;
    match noise {
        NoiseModel::Gaussian { sigma } => {
            let sd = sigma[row];
            if !(sd.is_finite() && sd >= 0.0) {
                crate::bail_invalid_estim!(
                    "Gaussian sigma at row {row} must be finite and non-negative, got {sd}"
                );
            }
            if sd == 0.0 {
                return Ok(mean);
            }
            let normal =
                law(rand_distr::Normal::new(0.0, sd), format_args!("Gaussian noise scale {sd}"))?;
            Ok(mean + normal.sample(rng))
        }
        NoiseModel::Poisson => {
            if mean_is_zero(mean, row, "Poisson")? {
                return Ok(0.0);
            }
            Ok(law(rand_distr::Poisson::new(mean), format_args!("Poisson rate {mean}"))?
                .sample(rng))
        }
        // A Poisson number of Gamma jumps.
        NoiseModel::Tweedie { p, phi } => {
            if !is_valid_tweedie_power(*p) {
                crate::bail_invalid_estim!("invalid Tweedie power p: {p}");
            }
            let phi = row_dispersion(phi, row, "Tweedie dispersion phi")?;
            if mean_is_zero(mean, row, "Tweedie")? {
                return Ok(0.0);
            }
            let log_rate = (2.0 - *p) * mean.ln() - phi.ln() - (2.0 - *p).ln();
            let log_scale = phi.ln() + (*p - 1.0).ln() + (*p - 1.0) * mean.ln();
            let rate = representable(
                log_rate.exp(),
                row,
                "Tweedie compound-Poisson rate",
                (mean, phi),
            )?;
            let scale = representable(log_scale.exp(), row, "Tweedie jump scale", (mean, phi))?;
            let shape = (2.0 - *p) / (*p - 1.0);
            let jumps = law(
                rand_distr::Poisson::new(rate),
                format_args!("Tweedie compound-Poisson rate {rate}"),
            )?
            .sample(rng) as usize;
            if jumps == 0 {
                return Ok(0.0);
            }
            let jump = law(
                rand_distr::Gamma::new(shape, scale),
                format_args!("Tweedie jump params shape={shape} scale={scale}"),
            )?;
            Ok((0..jumps).map(|_| jump.sample(rng)).sum())
        }
        // A Poisson count at a Gamma rate.
        NoiseModel::NegativeBinomial { theta } => {
            let theta = row_dispersion(theta, row, "negative-binomial theta")?;
            if mean_is_zero(mean, row, "negative-binomial")? {
                return Ok(0.0);
            }
            let scale = representable(
                mean / theta,
                row,
                "negative-binomial Gamma-mixture scale",
                (mean, theta),
            )?;
            let rate: f64 = law(
                rand_distr::Gamma::new(theta, scale),
                format_args!("NegativeBinomial gamma mixture params theta={theta} scale={scale}"),
            )?
            .sample(rng);
            if rate == 0.0 {
                return Ok(0.0);
            }
            if !rate.is_finite() {
                crate::bail_invalid_estim!(
                    "negative-binomial latent Poisson rate at row {row} is non-finite"
                );
            }
            Ok(law(
                rand_distr::Poisson::new(rate),
                format_args!("NegativeBinomial Poisson rate {rate}"),
            )?
            .sample(rng))
        }
        NoiseModel::Beta { phi } => {
            let phi = row_dispersion(phi, row, "beta-regression phi")?;
            if !(mean > 0.0 && mean < 1.0) {
                crate::bail_invalid_estim!(
                    "Beta mean at row {row} must lie strictly in (0, 1), got {mean}"
                );
            }
            let alpha = representable(mean * phi, row, "Beta shape alpha", (mean, phi))?;
            let beta = representable((1.0 - mean) * phi, row, "Beta shape beta", (mean, phi))?;
            Ok(law(
                rand_distr::Beta::new(alpha, beta),
                format_args!("Beta params alpha={alpha} beta={beta}"),
            )?
            .sample(rng))
        }
        NoiseModel::Gamma { shape } => {
            let shape = row_dispersion(shape, row, "Gamma shape")?;
            check_positive_mean(mean, row, "Gamma")?;
            let scale = representable(mean / shape, row, "Gamma scale", (mean, shape))?;
            Ok(law(
                rand_distr::Gamma::new(shape, scale),
                format_args!("Gamma params shape={shape} scale={scale}"),
            )?
            .sample(rng))
        }
        NoiseModel::InverseGaussian { phi } => {
            let phi = row_dispersion(phi, row, "inverse-Gaussian phi")?;
            check_positive_mean(mean, row, "inverse-Gaussian")?;
            // IG(μ, λ) with shape λ = 1/φ.
            let shape = 1.0 / phi;
            Ok(law(
                rand_distr::InverseGaussian::new(mean, shape),
                format_args!("inverse-Gaussian params mean={mean} shape={shape}"),
            )?
            .sample(rng))
        }
        NoiseModel::StudentT { sigma, nu } => {
            let student = law(
                rand_distr::StudentT::new(*nu),
                format_args!("Student-t degrees of freedom {nu}"),
            )?;
            Ok(mean + sigma * student.sample(rng))
        }
        NoiseModel::Bernoulli => {
            let event = law(
                rand_distr::Bernoulli::new(mean),
                format_args!("Bernoulli probability {mean}"),
            )?
            .sample(rng);
            Ok(if event { 1.0 } else { 0.0 })
        }
        NoiseModel::BinomialProportion { trials } => {
            let m = trials[row];
            if !crate::probability::is_binomial_trial_count(m) {
                crate::bail_invalid_estim!("invalid binomial trial count at row {row}: {m}");
            }
            let successes = law(
                rand_distr::Binomial::new(m as u64, mean),
                format_args!("binomial parameters trials={m} probability={mean}"),
            )?
            .sample(rng);
            Ok(successes as f64 / m)
        }
        NoiseModel::Categorical {
            probabilities,
            labels,
        } => sample_category(probabilities.row(row), labels, row, rng),
        // `h(Y|x) ~ N(0,1)`, so a response-scale draw is `Y = h⁻¹(Z | x)`, `Z ~ N(0,1)`.
        NoiseModel::TransformationNormalQuantile { table } => {
            let latent =
                law(rand_distr::Normal::new(0.0, 1.0), format_args!("standard-normal latent sampler"))?;
            Ok(table.invert(row, latent.sample(rng)))
        }
    }
}

/// Draw one of `labels` with the row's `probabilities`.
fn sample_category<R: rand::Rng + ?Sized>(
    probabilities: ArrayView1<'_, f64>,
    labels: &Array1<f64>,
    row: usize,
    rng: &mut R,
) -> Result<f64, EstimationError> {
    if labels.is_empty() || probabilities.len() != labels.len() {
        crate::bail_invalid_estim!(
            "categorical label/probability width mismatch: labels={}, columns={}",
            labels.len(),
            probabilities.len()
        );
    }
    if labels.iter().any(|label| !label.is_finite()) {
        crate::bail_invalid_estim!("categorical labels must be finite");
    }
    let mut total = 0.0_f64;
    for (category, &probability) in probabilities.iter().enumerate() {
        if !(probability.is_finite() && probability >= 0.0) {
            crate::bail_invalid_estim!(
                "categorical probability at row {row}, category {category} must be finite and non-negative, got {probability}"
            );
        }
        total += probability;
    }
    let tolerance = 64.0 * f64::EPSILON * labels.len() as f64;
    if !(total.is_finite() && (total - 1.0).abs() <= tolerance) {
        crate::bail_invalid_estim!(
            "categorical probabilities at row {row} sum to {total}, expected one within {tolerance}"
        );
    }
    let uniform = rng.random::<f64>();
    let last = labels.len() - 1;
    let mut cumulative = 0.0_f64;
    for category in 0..last {
        cumulative += probabilities[category];
        if uniform < cumulative {
            return Ok(labels[category]);
        }
    }
    Ok(labels[last])
}

/// Derive the independent RNG seed for one globally indexed replicate.
///
/// SplitMix64's published integer mixer gives every `(seed, draw_index)` pair
/// one stable stream without advancing through preceding draws. This makes a
/// saved-model replicate stream seekable: Python/CLI consumers can request
/// disjoint chunks, retry a chunk, or change chunk size without changing any
/// value at a given global draw index.
#[inline]
fn indexed_replicate_seed(seed: u64, draw_index: u64) -> u64 {
    gam_linalg::utils::splitmix64_hash(
        seed.wrapping_add(0x9E37_79B9_7F4A_7C15_u64.wrapping_mul(draw_index)),
    )
}

/// Draws replicates `draw_start..draw_start + n_draws` of the stream `seed` names, one per row.
/// Every replicate has its own generator, seeded from its index, so a caller may cut the stream
/// anywhere and join the parts.
pub fn sampleobservation_seeded_replicates(
    spec: &GenerativeSpec,
    draw_start: usize,
    n_draws: usize,
    seed: u64,
) -> Result<Array2<f64>, EstimationError> {
    use rand::SeedableRng;
    use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};

    let mut out = Array2::<f64>::zeros((n_draws, spec.nobs()));
    out.outer_iter_mut().into_par_iter().enumerate().try_for_each(
        |(draw, mut values)| -> Result<(), EstimationError> {
            let index = (draw_start as u64).wrapping_add(draw as u64);
            let mut rng = rand::rngs::StdRng::seed_from_u64(indexed_replicate_seed(seed, index));
            values.assign(&sampleobservations(spec, &mut rng)?);
            Ok(())
        },
    )?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seekable_seeded_ranges_concatenate_bit_exactly() {
        let spec = GenerativeSpec {
            mean: ndarray::array![1.5, 4.0],
            noise: NoiseModel::Poisson,
        };
        let whole = sampleobservation_seeded_replicates(&spec, 0, 257, 2300).unwrap();
        let first = sampleobservation_seeded_replicates(&spec, 0, 91, 2300).unwrap();
        let second = sampleobservation_seeded_replicates(&spec, 91, 166, 2300).unwrap();
        assert_eq!(whole.slice(ndarray::s![..91, ..]), first.view());
        assert_eq!(whole.slice(ndarray::s![91.., ..]), second.view());
    }

    /// A weighted Gaussian fit has `Var(y_i) = sigma^2 / w_i`, so the generative
    /// observation noise must be heteroskedastic in the analytic prior weights:
    /// `sigma_i = sigma_hat / sqrt(w_i)`. Before #2025 the replicate path dropped
    /// the weights and broadcast the pooled scalar `sigma_hat` to every row (flat
    /// sigma). This asserts the per-row scaling and that unit weights leave the
    /// scalar untouched (so unweighted fits are unchanged).
    #[test]
    fn gaussian_generativespec_scales_sigma_by_prior_weights() {
        let sigma_hat = 2.0_f64;
        let weights = Array1::from(vec![1.0, 4.0, 0.25]);
        let mean = Array1::from(vec![0.0, 1.0, -1.0]);
        let prediction = PredictResult {
            eta: mean.clone(),
            mean: mean.clone(),
        };
        let spec = generativespec_from_predict(
            prediction,
            LikelihoodSpec::gaussian_identity(),
            Some(sigma_hat),
            Some(&weights),
            false,
        )
        .expect("weighted Gaussian generative spec builds");
        let NoiseModel::Gaussian { sigma } = spec.noise else {
            panic!("expected Gaussian observation noise");
        };
        // sigma_hat / sqrt(w_i) for w = [1, 4, 0.25] -> [2, 1, 4].
        let expected = [2.0_f64, 1.0, 4.0];
        for (i, (&got, &want)) in sigma.iter().zip(expected.iter()).enumerate() {
            assert!(
                (got - want).abs() < 1e-12,
                "row {i}: sigma must be sigma_hat/sqrt(w_i)={want}, got {got} \
                 (flat sigma_hat={sigma_hat} drops the prior weights, #2025)"
            );
        }
        assert!(
            sigma.iter().any(|&s| (s - sigma_hat).abs() > 1e-9),
            "sigma is flat at the pooled scalar; prior weights were dropped (#2025)"
        );

        // Unit prior weights must reproduce the unweighted pooled scalar exactly.
        let unit = Array1::from_elem(3, 1.0_f64);
        let unweighted = generativespec_from_predict(
            PredictResult {
                eta: mean.clone(),
                mean,
            },
            LikelihoodSpec::gaussian_identity(),
            Some(sigma_hat),
            Some(&unit),
            false,
        )
        .expect("unit-weight Gaussian generative spec builds");
        let NoiseModel::Gaussian { sigma: flat } = unweighted.noise else {
            panic!("expected Gaussian observation noise");
        };
        assert!(
            flat.iter().all(|&s| (s - sigma_hat).abs() < 1e-12),
            "unit prior weights must leave sigma at the pooled scalar sigma_hat"
        );
    }

    #[test]
    fn dispersion_family_generativespec_scales_noise_by_precision_prior_weights() {
        use gam_problem::{InverseLink, StandardLink};
        // Precision prior weights define Var(y_i) = phi V(mu_i) / w_i for every
        // continuous exponential-dispersion family, so the per-row observation law
        // must carry the weight: Gamma shape k w_i, inverse-Gaussian and Tweedie
        // dispersion phi / w_i. Unit weights reproduce the pooled scalar.
        let weights = Array1::from(vec![1.0, 4.0, 0.25]);
        let unit = Array1::from_elem(3, 1.0_f64);
        let mean = Array1::from(vec![0.5, 1.0, 2.0]);
        let log_link = InverseLink::Standard(StandardLink::Log);
        let prediction = || PredictResult {
            eta: mean.mapv(f64::ln),
            mean: mean.clone(),
        };
        let per_row = |likelihood: LikelihoodSpec, parameter: f64, w: &Array1<f64>| {
            match generativespec_from_predict(
                prediction(),
                likelihood,
                Some(parameter),
                Some(w),
                false,
            )
            .expect("weighted generative spec builds")
                .noise
            {
                NoiseModel::Gamma { shape } => shape,
                NoiseModel::InverseGaussian { phi } | NoiseModel::Tweedie { phi, .. } => phi,
                other => panic!("unexpected observation noise {other:?}"),
            }
        };
        let cases = [
            (LikelihoodSpec::gamma_log(), 3.0, [3.0, 12.0, 0.75]),
            (
                LikelihoodSpec::new(ResponseFamily::InverseGaussian, log_link.clone()),
                0.5,
                [0.5, 0.125, 2.0],
            ),
            (
                LikelihoodSpec::new(ResponseFamily::Tweedie { p: 1.5 }, log_link),
                2.0,
                [2.0, 0.5, 8.0],
            ),
        ];
        for (likelihood, parameter, expected) in cases {
            let name = likelihood.pretty_name();
            let weighted = per_row(likelihood.clone(), parameter, &weights);
            for (i, (&got, &want)) in weighted.iter().zip(expected.iter()).enumerate() {
                assert!(
                    (got - want).abs() < 1e-12 * want,
                    "{name} row {i}: weighted noise parameter must be {want}, got {got} \
                     (the pooled {parameter} drops the precision prior weight)"
                );
            }
            let flat = per_row(likelihood, parameter, &unit);
            assert!(
                flat.iter().all(|&v| v == parameter),
                "{name}: unit prior weights must leave the pooled parameter {parameter}"
            );
        }

        // Frequency-weighted families are unchanged by prior weights.
        let poisson = generativespec_from_predict(
            prediction(),
            LikelihoodSpec::poisson_log(),
            None,
            Some(&weights),
            false,
        )
        .expect("weighted Poisson generative spec builds");
        assert!(matches!(poisson.noise, NoiseModel::Poisson));

        // A non-positive precision weight has no finite observation variance.
        let zero = Array1::from(vec![1.0, 0.0, 1.0]);
        assert!(
            generativespec_from_predict(
                prediction(),
                LikelihoodSpec::gamma_log(),
                Some(3.0),
                Some(&zero),
                false,
            )
            .is_err(),
            "a zero precision weight must be rejected, not drawn with infinite variance"
        );
    }

    #[test]
    fn student_t_fit_resolves_its_generative_law_from_the_fitted_spec() {
        use gam_problem::{InverseLink, StandardLink};
        // A Student-t fit records the unit exponential-dispersion multiplier
        // (`FixedDispersion { phi: 1 }`); sigma and nu live on the response
        // spec. The scalar noise-parameter picker must accept that metadata
        // (it used to fall through to "inconsistent metadata", so every
        // Student-t `sample_replicates` / `generate` call failed), and the
        // observation law must carry the fitted sigma and nu.
        let likelihood = LikelihoodSpec::new(
            ResponseFamily::StudentT {
                sigma: 1.5,
                nu: 4.0,
            },
            InverseLink::Standard(StandardLink::Identity),
        );
        let parameter = family_noise_parameter(
            LikelihoodScaleMetadata::FixedDispersion { phi: 1.0 },
            0.0,
            &likelihood,
        )
        .expect("Student-t fitted scale metadata resolves");
        assert_eq!(parameter, None);
        let mean = Array1::from(vec![0.0, 1.0, -2.0]);
        let spec = generativespec_from_predict(
            PredictResult {
                eta: mean.clone(),
                mean,
            },
            likelihood,
            parameter,
            Some(&Array1::from(vec![1.0, 2.0, 0.5])),
            false,
        )
        .expect("Student-t generative spec builds");
        match spec.noise {
            NoiseModel::StudentT { sigma, nu } => {
                assert_eq!((sigma, nu), (1.5, 4.0));
            }
            other => panic!("unexpected Student-t observation noise {other:?}"),
        }
    }

    /// #4228: a binomial fit that read its weights as trial counts replicates a
    /// new row as the proportion `Binomial(m, p)/m` of its own trial count `m`,
    /// not a Bernoulli 0/1. A row with one trial is a Bernoulli draw, a fit whose
    /// weights were case weights keeps the Bernoulli law, and a weight that is not
    /// a trial count is refused with its row.
    #[test]
    fn a_trial_count_binomial_replicates_the_observed_proportion_4228() {
        let mean = Array1::from(vec![0.3, 0.3]);
        let trials = Array1::from(vec![50.0, 1.0]);
        let build = |weights: &Array1<f64>, trial_counts: bool| {
            generativespec_from_predict(
                PredictResult {
                    eta: mean.clone(),
                    mean: mean.clone(),
                },
                LikelihoodSpec::binomial_probit(),
                None,
                Some(weights),
                trial_counts,
            )
        };
        let spec = build(&trials, true).expect("trial counts name a binomial law");
        let NoiseModel::BinomialProportion { trials: carried } = &spec.noise else {
            panic!("expected the binomial-proportion law, got {:?}", spec.noise);
        };
        assert_eq!(carried, &trials);
        let draws = sampleobservation_seeded_replicates(&spec, 0, 4000, 4228).unwrap();
        let grouped = draws.column(0);
        // A draw is `k / 50` correctly rounded, and `y·50` need not return `k` exactly
        // (`0.14·50 = 7.000000000000001`): the nearest count must reproduce the draw.
        assert!(
            grouped.iter().all(|&y| {
                let count = (y * 50.0).round();
                (0.0..=50.0).contains(&count) && count / 50.0 == y
            }),
            "every grouped draw is a count over 50 trials"
        );
        let n = grouped.len() as f64;
        let sample_mean = grouped.sum() / n;
        let sample_var = grouped.iter().map(|&y| (y - sample_mean).powi(2)).sum::<f64>() / (n - 1.0);
        // Var(K/m) = p(1 − p)/m = 0.0042; the Bernoulli law would be 0.21.
        assert!((sample_mean - 0.3).abs() < 0.005, "mean {sample_mean}");
        assert!((sample_var - 0.0042).abs() < 0.0006, "variance {sample_var}");
        assert!(
            draws.column(1).iter().all(|&y| y == 0.0 || y == 1.0),
            "a row with one trial is a Bernoulli draw"
        );

        let case_weighted = build(&trials, false).expect("case weights keep the Bernoulli law");
        assert!(matches!(case_weighted.noise, NoiseModel::Bernoulli));

        let refused = build(&Array1::from(vec![50.0, 2.5]), true)
            .expect_err("a fractional trial count names no binomial law");
        assert!(refused.to_string().contains("row 1"), "{refused}");
    }

    /// RoystonParmar is not exposed through the generic generative path.
    #[test]
    fn royston_parmar_has_no_noise_model() {
        let spec = LikelihoodSpec::royston_parmar();
        assert!(NoiseModel::from_likelihood(&spec, 3, None).is_err());
    }

    #[test]
    fn precision_weighted_replicates_match_independent_response_moments() {
        use gam_problem::{InverseLink, StandardLink};
        let weights = ndarray::array![0.5, 2.0];
        let mu = 2.0_f64;
        let phi = 0.125_f64;
        for (response, parameter, power) in [
            (ResponseFamily::Gaussian, phi.sqrt(), 0.0),
            (ResponseFamily::Gamma, phi.recip(), 2.0),
            (ResponseFamily::InverseGaussian, phi, 3.0),
            (ResponseFamily::Tweedie { p: 1.5 }, phi, 1.5),
        ] {
            let spec = generativespec_from_predict(
                PredictResult {
                    eta: Array1::from_elem(2, mu.ln()),
                    mean: Array1::from_elem(2, mu),
                },
                LikelihoodSpec::new(response, InverseLink::Standard(StandardLink::Log)),
                Some(parameter),
                Some(&weights),
                false,
            )
            .unwrap();
            let draws = sampleobservation_seeded_replicates(&spec, 0, 20_000, 4163).unwrap();
            for row in 0..2 {
                let mut mean = 0.0;
                let mut m2 = 0.0;
                for (index, &value) in draws.column(row).iter().enumerate() {
                    let delta = value - mean;
                    mean += delta / (index + 1) as f64;
                    m2 += delta * (value - mean);
                }
                // These are the fitted EDM moments, independently of the
                // sampler's shape/scale parameterization.
                let expected = phi * mu.powf(power) / weights[row];
                assert!(
                    (mean - mu).abs() < 6.0 * (expected / 20_000.0).sqrt(),
                    "{power} {row}: {mean}"
                );
                let observed = m2 / 19_999.0;
                assert!(
                    (observed / expected - 1.0).abs() < 0.09,
                    "{power} {row}: variance {observed}, expected {expected}"
                );
            }
        }
    }

    #[test]
    fn precision_scaled_parameters_refuse_unrepresentable_values() {
        let min = f64::from_bits(1);
        for (mut noise, weight) in [
            (
                NoiseModel::Gamma {
                    shape: ndarray::array![f64::MAX],
                },
                2.0,
            ),
            (
                NoiseModel::Gamma {
                    shape: ndarray::array![min],
                },
                0.25,
            ),
            (
                NoiseModel::InverseGaussian {
                    phi: ndarray::array![f64::MAX],
                },
                0.25,
            ),
            (
                NoiseModel::Tweedie {
                    p: 1.5,
                    phi: ndarray::array![min],
                },
                4.0,
            ),
            (
                NoiseModel::Gaussian {
                    sigma: ndarray::array![min],
                },
                16.0,
            ),
        ] {
            let error =
                apply_precision_prior_weights(&mut noise, &ndarray::array![weight]).unwrap_err();
            assert!(error.to_string().contains("row 0"));
        }
        let mut zero = NoiseModel::Gaussian {
            sigma: ndarray::array![0.0],
        };
        apply_precision_prior_weights(&mut zero, &ndarray::array![4.0]).unwrap();
        assert!(matches!(zero, NoiseModel::Gaussian { sigma } if sigma[0] == 0.0));
        for weight in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut noise = NoiseModel::Gamma {
                shape: ndarray::array![2.0],
            };
            assert!(apply_precision_prior_weights(&mut noise, &ndarray::array![weight]).is_err());
        }
        let mut noise = NoiseModel::Gamma {
            shape: ndarray::array![2.0],
        };
        assert!(apply_precision_prior_weights(&mut noise, &Array1::zeros(0)).is_err());
    }

    #[test]
    fn student_t_scale_is_not_a_variance_and_survives_infinite_variance() {
        use gam_problem::{InverseLink, StandardLink};
        for nu in [1.0, 2.0, 4.0] {
            let likelihood = LikelihoodSpec::new(
                ResponseFamily::StudentT { sigma: 1.5, nu },
                InverseLink::Standard(StandardLink::Identity),
            );
            let parameter = family_noise_parameter(
                LikelihoodScaleMetadata::FixedDispersion { phi: 1.0 },
                0.0,
                &likelihood,
            )
            .unwrap();
            let spec = generativespec_from_predict(
                PredictResult {
                    eta: ndarray::array![0.0, 0.0],
                    mean: ndarray::array![0.0, 0.0],
                },
                likelihood,
                parameter,
                Some(&ndarray::array![1.0, 4.0]),
                false,
            )
            .unwrap();
            assert!(
                matches!(spec.noise, NoiseModel::StudentT { sigma, nu: fitted_nu } if sigma == 1.5 && fitted_nu == nu)
            );
            let draws = sampleobservation_seeded_replicates(&spec, 0, 64, 4166).unwrap();
            assert!(draws.iter().all(|x| x.is_finite()));
        }
    }
}
