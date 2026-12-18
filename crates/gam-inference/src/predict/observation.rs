//! The law of a fresh response at a prediction row: its variance, and the band of the law in its own
//! family that carries the predicted mean and that variance.

use crate::interval_reference::IntervalReference;
use crate::probability::{
    beta_moment_matched_interval, binomial_proportion_interval, gamma_moment_matched_interval,
    inverse_gaussian_moment_matched_interval, poisson_moment_matched_content,
    poisson_moment_matched_interval, tweedie_moment_matched_content,
    tweedie_moment_matched_interval,
};
use gam_math::probability::is_binomial_trial_count;
use gam_problem::{EstimationError, ResponseFamily};
use gam_solve::model_types::UnifiedFitResult;
use ndarray::{Array1, ArrayView1};
use rayon::iter::{IntoParallelIterator, ParallelIterator};

/// The posterior moments of the response mean `μ` at every row, under one covariance of the
/// coefficients. A plug-in mean beside a posterior variance is no law's moment pair (gam#3140).
pub struct MeanMoments {
    pub mean: Array1<f64>,
    pub variance: Array1<f64>,
    /// `E[1 − μ]` of a probability-valued mean, which `1 − mean` loses where the mean rounds to one.
    pub complement: Array1<f64>,
}

impl MeanMoments {
    /// From `(E[μ − centre], E[(μ − centre)²])` at every row.
    pub(crate) fn about(centre: &Array1<f64>, moments: &[(f64, f64)]) -> Self {
        let mean = Array1::from_shape_fn(centre.len(), |row| centre[row] + moments[row].0);
        Self {
            // A `NaN` passes through both comparisons, so the driver sees it.
            variance: moments
                .iter()
                .map(|&(shift, square)| square - shift * shift)
                .map(|variance| if variance < 0.0 { 0.0 } else { variance })
                .collect(),
            complement: mean.mapv(|mean| 1.0 - mean),
            mean,
        }
    }
}

/// A per-row band for a fresh response.
#[derive(Clone, Debug)]
pub struct ObservationBand {
    pub lower: Array1<f64>,
    pub upper: Array1<f64>,
    /// The probability the band holds under the law it was read from: the level for a continuous
    /// response, and more than that by the atoms at its ends for a discrete one (gam#3534). `None`
    /// for a binomial proportion of several trials, whose quantiles come without it.
    pub content: Option<Array1<f64>>,
}

/// `Var(Y) = E[Var(Y | μ)] + Var(μ)` of a fresh response at every row, for a family whose dispersion
/// is one fitted number. With `m`, `v` and `c` the moments `E[μ]`, `Var(μ)` and `E[1 − μ]`:
///
/// - Gaussian: `σ̂²/w + v`
/// - Poisson: `m + v`
/// - negative binomial: `m + (m² + v)/θ + v`
/// - Gamma, inverse Gaussian and Tweedie, whose variance functions are `μ²`, `μ³` and `μ^p`:
///   `φ·E[μ^p]/w + v`, with `E[μ^p] = m^p·(1 + v/m²)^{p(p−1)/2}`, exact for a log-normal `μ` and for
///   `p = 2`
/// - Beta: `E[μ(1 − μ)]/(1 + φ) + v = (m·c + φ·v)/(1 + φ)`
/// - Bernoulli: `E[μ(1 − μ)] + v = m·c`
/// - a proportion of `w` trials, on a fit whose weights are trial counts (gam#4228):
///   `m·c/w + v·(w − 1)/w`
/// - Student-t: `σ²ν/(ν − 2) + v`, for `ν > 2`
///
/// No term is a difference of two others, so nothing is floored. `None` without the fitted dispersion
/// the family's law needs.
pub(crate) fn fresh_response_variance(
    response: &ResponseFamily,
    moments: &MeanMoments,
    fit: &UnifiedFitResult,
    weights: Option<ArrayView1<'_, f64>>,
) -> Result<Option<Array1<f64>>, EstimationError> {
    let MeanMoments {
        mean,
        variance,
        complement,
    } = moments;
    let rows = mean.len();
    let scaled = |dispersion: Option<f64>| {
        dispersion
            .map(|dispersion| row_dispersion(dispersion, rows, weights))
            .transpose()
    };
    let trials = weights.filter(|_| fit.artifacts.binomial_trial_counts);
    let power = match response {
        ResponseFamily::Gamma => 2.0,
        ResponseFamily::InverseGaussian => 3.0,
        ResponseFamily::Tweedie { p } => *p,
        _ => f64::NAN,
    };
    let total: Box<dyn Fn(usize, f64, f64) -> f64 + '_> = match response {
        ResponseFamily::Gaussian => match scaled(Some(fit.standard_deviation.powi(2)))? {
            Some(noise) => Box::new(move |row, _, v| noise[row] + v),
            None => return Ok(None),
        },
        ResponseFamily::Poisson => Box::new(|_, m, v| m + v),
        ResponseFamily::NegativeBinomial { theta, theta_fixed } => {
            let fitted = if *theta_fixed {
                Some(*theta)
            } else {
                fit.likelihood_scale.negbin_theta()
            };
            match fitted {
                Some(theta) => Box::new(move |_, m, v| m + (m * m + v) / theta + v),
                None => return Ok(None),
            }
        }
        ResponseFamily::Gamma
        | ResponseFamily::InverseGaussian
        | ResponseFamily::Tweedie { .. } => match scaled(fit.likelihood_scale.fixed_phi())? {
            Some(phi) => Box::new(move |row, m, v| {
                let spread = if v > 0.0 && m > 0.0 {
                    (v.sqrt() / m).powi(2)
                } else {
                    0.0
                };
                phi[row] * m.powf(power) * (1.0 + spread).powf(0.5 * power * (power - 1.0)) + v
            }),
            None => return Ok(None),
        },
        ResponseFamily::Beta { .. } => match fit.likelihood_scale.fixed_phi() {
            Some(phi) => {
                Box::new(move |row, m, v| (m * complement[row] + phi * v) / (1.0 + phi))
            }
            None => return Ok(None),
        },
        ResponseFamily::Binomial | ResponseFamily::RoystonParmar => match trials {
            Some(w) => Box::new(move |row, m, v| {
                m * complement[row] / w[row] + v * (w[row] - 1.0) / w[row]
            }),
            None => Box::new(|row, m, _| m * complement[row]),
        },
        ResponseFamily::StudentT { sigma, nu } if *nu > 2.0 => {
            let noise = sigma * sigma * nu / (nu - 2.0);
            Box::new(move |_, _, v| noise + v)
        }
        ResponseFamily::StudentT { .. } => return Ok(None),
    };
    (0..rows)
        .map(|row| {
            let value = total(row, mean[row], variance[row]);
            if value.is_finite() && value >= 0.0 {
                Ok(value)
            } else {
                Err(EstimationError::InvalidInput(format!(
                    "predictive variance at row {row} is not finite and non-negative: {value}"
                )))
            }
        })
        .collect::<Result<Array1<f64>, _>>()
        .map(Some)
}

/// The dispersion `φ/wᵢ` of each row, the one the likelihood was fitted with.
fn row_dispersion(
    dispersion: f64,
    rows: usize,
    weights: Option<ArrayView1<'_, f64>>,
) -> Result<Array1<f64>, EstimationError> {
    let refuse = |reason: String| Err(EstimationError::InvalidInput(format!(
        "observation band: {reason}"
    )));
    if !(dispersion.is_finite() && dispersion >= 0.0) {
        return refuse(format!("the fitted dispersion {dispersion} is not finite and non-negative"));
    }
    let Some(weights) = weights else {
        return Ok(Array1::from_elem(rows, dispersion));
    };
    if weights.len() != rows {
        return refuse(format!("{} prior weights for {rows} prediction rows", weights.len()));
    }
    let scaled = weights.mapv(|weight| dispersion / weight);
    match (0..rows).find(|&row| {
        !(weights[row].is_finite() && weights[row] > 0.0 && scaled[row].is_finite())
            || (dispersion > 0.0 && scaled[row] == 0.0)
    }) {
        Some(row) => refuse(format!(
            "prior weight[{row}] = {} gives the row no finite, positive dispersion",
            weights[row]
        )),
        None => Ok(scaled),
    }
}

/// The equal-tailed band of a fresh response at coverage `level`.
///
/// A symmetric `μ ± z·σ` puts each end of a skewed response in the wrong place (gam#817, gam#1193,
/// gam#1194), so a row's ends are quantiles of a law in the response's own family, with its atoms, at
/// the mean and the total variance `variance`. They lie on the response's support, and nothing clamps
/// them. That law is the conditional one exactly where the mean is certain. A Gaussian response is
/// centred on `μ` with the fit's `reference`. `trials` are the trial counts of a proportion response,
/// one per row (gam#4228).
///
/// `None` for Student-t: its predictive is a Gaussian convolved with a scaled t, whose quantiles have
/// no closed form, and a Gaussian surrogate would under-cover.
pub(crate) fn observation_band(
    response: &ResponseFamily,
    moments: &MeanMoments,
    variance: &Array1<f64>,
    trials: Option<ArrayView1<'_, f64>>,
    reference: IntervalReference,
    level: f64,
) -> Result<Option<ObservationBand>, EstimationError> {
    if matches!(response, ResponseFamily::StudentT { .. }) {
        return Ok(None);
    }
    let rows = moments.mean.len();
    if let Some(trials) = trials
        && (trials.len() != rows || !trials.iter().all(|&count| is_binomial_trial_count(count)))
    {
        return Err(EstimationError::InvalidInput(format!(
            "binomial observation band: the fit read its weights as trial counts, so each of the \
             {rows} rows needs its own trial count, an integer in [1, 2^53]; got {trials}"
        )));
    }
    let half_width = reference.central_multiplier(level)?;
    let (low, high) = (0.5 * (1.0 - level), 0.5 * (1.0 + level));
    let row_band = |row: usize| -> Option<(f64, f64, Option<f64>)> {
        let (mean, complement) = (moments.mean[row], moments.complement[row]);
        let total = variance[row];
        // With no variance the law is a point mass, which its band holds whole.
        let continuous = |ends: Option<(f64, f64)>| {
            ends.map(|(lower, upper)| {
                (lower, upper, Some(if total == 0.0 { 1.0 } else { level }))
            })
        };
        match response {
            ResponseFamily::Gaussian => {
                let half = half_width * total.sqrt();
                continuous(Some((mean - half, mean + half)))
            }
            // A negative binomial of variance `total`, which is the Poisson law at `total = mean`.
            ResponseFamily::Poisson | ResponseFamily::NegativeBinomial { .. } => {
                let (lower, upper) = poisson_moment_matched_interval(mean, total, low, high)?;
                let content = poisson_moment_matched_content(mean, total, lower, upper);
                Some((lower, upper, content))
            }
            ResponseFamily::Tweedie { p } => {
                let (lower, upper) =
                    tweedie_moment_matched_interval(mean, 1.0, *p, total, low, high)?;
                let content = tweedie_moment_matched_content(mean, 1.0, *p, total, lower, upper);
                Some((lower, upper, content))
            }
            ResponseFamily::Gamma => {
                continuous(gamma_moment_matched_interval(mean, total, low, high))
            }
            ResponseFamily::InverseGaussian => {
                continuous(inverse_gaussian_moment_matched_interval(mean, total, low, high))
            }
            ResponseFamily::Beta { .. } => {
                continuous(beta_moment_matched_interval(mean, complement, total, low, high))
            }
            ResponseFamily::Binomial | ResponseFamily::RoystonParmar => {
                match trials.map(|trials| trials[row]).filter(|&count| count != 1.0) {
                    Some(count) => {
                        let spread = moments.variance[row];
                        binomial_proportion_interval(mean, complement, count, spread, low, high)
                            .map(|(lower, upper)| (lower, upper, None))
                    }
                    // One trial: the quantiles of a law on {0, 1}, never a band between them.
                    None => {
                        let quantile = |tail: f64| f64::from(tail > 1.0 - mean);
                        let (lower, upper) = (quantile(low), quantile(high));
                        let zero = if lower == 0.0 { complement } else { 0.0 };
                        let one = if upper == 1.0 { mean } else { 0.0 };
                        Some((lower, upper, Some(zero + one)))
                    }
                }
            }
            ResponseFamily::StudentT { .. } => None,
        }
    };
    let bands = (0..rows)
        .into_par_iter()
        .map(|row| {
            row_band(row).ok_or_else(|| {
                EstimationError::InvalidInput(format!(
                    "{0} observation band at row {row}: no {0} law has mean {1:e} and variance {2:e}",
                    response.name(),
                    moments.mean[row],
                    variance[row],
                ))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Some(ObservationBand {
        lower: bands.iter().map(|band| band.0).collect(),
        upper: bands.iter().map(|band| band.1).collect(),
        content: bands.iter().map(|band| band.2).collect(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::predict::linalg::PredictionCovarianceBackend;
    use crate::predict::predictor::{EtaPosterior, law_moments};
    use crate::predict::test_support::{input_of, mean_fit};
    use gam_models::family_runtime::strategy_for_spec;
    use gam_problem::{InverseLink, LikelihoodScaleMetadata, LikelihoodSpec, StandardLink};
    use ndarray::{Array2, array};

    const PRECISION_WEIGHTED: [ResponseFamily; 4] = [
        ResponseFamily::Gaussian,
        ResponseFamily::Gamma,
        ResponseFamily::InverseGaussian,
        ResponseFamily::Tweedie { p: 1.5 },
    ];

    fn moments(mean: Array1<f64>, variance: Array1<f64>) -> MeanMoments {
        MeanMoments {
            complement: mean.mapv(|mean| 1.0 - mean),
            mean,
            variance,
        }
    }

    /// `φ = σ² = ¼`.
    fn quarter_fit() -> UnifiedFitResult {
        let mut fit = mean_fit(array![0.0], Array2::eye(1));
        fit.standard_deviation = 0.5;
        fit.likelihood_scale = LikelihoodScaleMetadata::FixedDispersion { phi: 0.25 };
        fit
    }

    fn variance(
        response: &ResponseFamily,
        moments: &MeanMoments,
        fit: &UnifiedFitResult,
        weights: Option<&Array1<f64>>,
    ) -> Result<Option<Array1<f64>>, EstimationError> {
        fresh_response_variance(response, moments, fit, weights.map(|weights| weights.view()))
    }

    fn band(
        response: &ResponseFamily,
        moments: &MeanMoments,
        fit: &UnifiedFitResult,
        trials: Option<&Array1<f64>>,
    ) -> Result<ObservationBand, EstimationError> {
        let total = variance(response, moments, fit, trials)?.expect("a predictive variance");
        observation_band(
            response,
            moments,
            &total,
            trials.map(|trials| trials.view()),
            IntervalReference::Normal,
            0.95,
        )
        .map(|band| band.expect("a band"))
    }

    /// gam#3140: where the posterior mean of a probability rounds to one, its integrated complement
    /// still carries the spread, and the band lies on the support with no clamp in its path.
    #[test]
    fn a_saturated_probability_keeps_its_spread_3140() {
        let fit = mean_fit(array![0.0], Array2::eye(1));
        let at = |response: ResponseFamily, eta: f64, standard_error: f64| {
            let law = strategy_for_spec(&LikelihoodSpec::new(
                response,
                InverseLink::Standard(StandardLink::Logit),
            ));
            let covariance = Array2::eye(1);
            let posterior = EtaPosterior {
                input: &input_of(array![[1.0]], array![eta]),
                eta: &array![eta],
                standard_error: array![standard_error],
                covariance: &PredictionCovarianceBackend::from_dense(&covariance),
                truncated: None,
            };
            let moments = law_moments(&law, &posterior).expect("posterior moments");
            assert_eq!(moments.mean[0], 1.0, "the fixture saturates");
            moments
        };
        let beta = ResponseFamily::Beta { phi: 1.0 };
        let saturated = at(beta.clone(), 40.0, 0.5);
        assert!(saturated.complement[0] > 0.0 && saturated.complement[0] < 1e-16);
        let ObservationBand { lower, upper, .. } =
            band(&beta, &saturated, &fit, None).expect("a Beta band");
        assert!(0.0 <= lower[0] && lower[0] <= upper[0] && upper[0] <= 1.0);

        let saturated = at(ResponseFamily::Binomial, 150.0, 1e-3);
        let total = variance(&ResponseFamily::Binomial, &saturated, &fit, None)
            .expect("valid moments")
            .expect("a Bernoulli variance");
        assert!(total[0] > 0.0 && total[0] == saturated.complement[0]);
        let held = band(&ResponseFamily::Binomial, &saturated, &fit, None).expect("a set");
        assert_eq!((held.lower[0], held.upper[0]), (1.0, 1.0));
        assert_eq!(held.content.expect("its mass")[0], 1.0);
    }

    /// gam#3140: moments that no law of the family has are an error naming the row, never a symmetric
    /// band clamped into the support.
    #[test]
    fn unmatchable_moments_are_refused_with_their_row_3140() {
        let fit = mean_fit(array![0.0], Array2::eye(1));
        let refused = band(
            &ResponseFamily::Beta { phi: 1.0 },
            &moments(array![0.3, 0.5], array![0.01, 0.36]),
            &fit,
            None,
        )
        .expect_err("no Beta has mean ½ and variance above ¼");
        assert!(refused.to_string().contains("row 1"), "{refused}");
    }

    /// gam#4228: a fit to proportions `k/m` reads its weights as trial counts, so a new row's
    /// proportion is `Binomial(m, p)/m`.
    #[test]
    fn a_trial_count_binomial_band_is_on_the_observed_proportion_4228() {
        let mut fit = mean_fit(array![0.0], Array2::eye(1));
        fit.artifacts.binomial_trial_counts = true;
        let half = moments(array![0.5, 0.5, 0.5], array![0.0, 0.01, 0.01]);
        let trials = array![100.0, 100.0, 1.0];
        let held = band(&ResponseFamily::Binomial, &half, &fit, Some(&trials)).expect("a band");
        // The 2.5% and 97.5% quantiles of Binomial(100, ½), of the beta-binomial with Var(p) = 0.01,
        // and of one trial.
        assert_eq!(held.lower, array![0.40, 0.28, 0.0]);
        assert_eq!(held.upper, array![0.60, 0.72, 1.0]);
        let total = variance(&ResponseFamily::Binomial, &half, &fit, Some(&trials))
            .expect("valid moments")
            .expect("a variance");
        for (found, expected) in total.iter().zip([0.0025, 0.0025 + 0.01 * 0.99, 0.25]) {
            assert!((found - expected).abs() < 1e-15, "{found} vs {expected}");
        }
        let fraction = array![100.0, 12.5, 1.0];
        let refused = band(&ResponseFamily::Binomial, &half, &fit, Some(&fraction))
            .expect_err("12.5 trials name no law");
        assert!(refused.to_string().contains("trial count"), "{refused}");

        fit.artifacts.binomial_trial_counts = false;
        let case_weighted = variance(&ResponseFamily::Binomial, &half, &fit, Some(&trials));
        assert_eq!(
            case_weighted.expect("valid moments").expect("a variance"),
            array![0.25, 0.25, 0.25]
        );
    }

    /// gam#3534: the band of an indicator is a set of support points and states the mass it holds.
    #[test]
    fn an_indicator_band_is_a_set_of_support_points() {
        let fit = mean_fit(array![0.0], Array2::eye(1));
        let survival = moments(array![0.5, 0.999, 0.001], Array1::from_elem(3, 1e-4));
        let held = band(&ResponseFamily::RoystonParmar, &survival, &fit, None).expect("a set");
        assert_eq!(held.lower, array![0.0, 1.0, 0.0]);
        assert_eq!(held.upper, array![1.0, 1.0, 0.0]);
        assert_eq!(
            held.content.expect("its mass"),
            array![1.0, 0.999, 1.0 - 0.001]
        );
        // The quantile at exactly F(0) is the lower support point.
        let boundary = moments(array![0.25], array![0.0]);
        let held = observation_band(
            &ResponseFamily::Binomial,
            &boundary,
            &array![0.1875],
            None,
            IntervalReference::Normal,
            0.5,
        )
        .expect("a level")
        .expect("a set");
        assert_eq!((held.lower[0], held.upper[0]), (0.0, 0.0));
    }

    #[test]
    fn precision_weights_divide_the_noise_alone() {
        let fit = quarter_fit();
        let (m, v) = (array![1.5, 2.5], array![0.2, 0.3]);
        let given = moments(m.clone(), v.clone());
        let weights = array![0.5, 4.0];
        for response in PRECISION_WEIGHTED {
            let of = |weights: Option<&Array1<f64>>| {
                variance(&response, &given, &fit, weights)
                    .expect("valid weights")
                    .expect("a fitted dispersion")
            };
            let weighted = of(Some(&weights));
            assert_eq!(of(Some(&array![1.0, 1.0])), of(None));
            for row in 0..2 {
                // `E[μ^p]` of the log-normal with these moments.
                let log_variance = (1.0 + v[row] / m[row].powi(2)).ln();
                let power = match response {
                    ResponseFamily::Gamma => 2.0,
                    ResponseFamily::InverseGaussian => 3.0,
                    ResponseFamily::Tweedie { p } => p,
                    _ => 0.0,
                };
                let location = m[row].ln() - 0.5 * log_variance;
                let moment = (power * location + 0.5 * power * power * log_variance).exp();
                let expected = 0.25 * moment / weights[row] + v[row];
                assert!(
                    (weighted[row] - expected).abs() < 2e-14 * expected.max(1.0),
                    "{response:?} row {row}: {} vs {expected}",
                    weighted[row]
                );
            }
        }
    }

    #[test]
    fn frequency_weights_change_no_law() {
        let fit = quarter_fit();
        let given = moments(array![2.0, 3.0], array![0.2, 0.3]);
        let student = |nu: f64| ResponseFamily::StudentT { sigma: 1.5, nu };
        for (response, expected) in [
            (ResponseFamily::Poisson, Some(array![2.2, 3.3])),
            (student(4.0), Some(array![4.7, 4.8])),
            (student(2.0), None),
        ] {
            let weighted = variance(&response, &given, &fit, Some(&array![1.0, 4.0]));
            assert_eq!(weighted.expect("valid moments"), expected, "{response:?}");
        }
        let total = array![4.7, 4.8];
        let band = observation_band(
            &student(4.0),
            &given,
            &total,
            None,
            IntervalReference::Normal,
            0.95,
        );
        assert!(band.expect("a level").is_none());
    }

    #[test]
    fn a_dispersion_that_is_missing_or_not_finite_forms_no_variance() {
        let one = moments(array![1.0], array![0.0]);
        let mut fit = quarter_fit();
        for weight in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            for response in PRECISION_WEIGHTED {
                let refused = variance(&response, &one, &fit, Some(&array![weight]))
                    .expect_err("a weight without a dispersion");
                assert!(refused.to_string().contains("prior weight[0]"), "{refused}");
            }
        }
        let huge = moments(array![f64::MAX], array![0.0]);
        let refused = variance(&ResponseFamily::Gamma, &huge, &fit, None).expect_err("overflow");
        assert!(refused.to_string().contains("row 0"), "{refused}");
        for dispersion in [f64::NAN, f64::INFINITY, -1.0] {
            assert!(row_dispersion(dispersion, 1, None).is_err());
        }
        for (dispersion, weights) in [
            (1.0, array![]),
            (f64::MAX, array![0.25]),
            (f64::from_bits(1), array![4.0]),
        ] {
            assert!(row_dispersion(dispersion, 1, Some(weights.view())).is_err());
        }

        // The family's own parameter is a seed, not a fitted dispersion.
        fit.likelihood_scale = LikelihoodScaleMetadata::Unspecified;
        for response in [
            ResponseFamily::Gamma,
            ResponseFamily::Beta { phi: 1.0 },
            ResponseFamily::NegativeBinomial {
                theta: 1.0,
                theta_fixed: false,
            },
        ] {
            let total = variance(&response, &moments(array![0.5], array![0.0]), &fit, None);
            assert!(total.expect("valid moments").is_none(), "{response:?}");
        }
    }
}
