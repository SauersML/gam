//! Scores of predictions (accuracy, discrimination, calibration) and two helpers for the messages
//! of the outer optimizer and the custom-family fitter. Nothing here runs a computation of its own
//! on the model: a diagnostic reads what the fit has already computed.

use ndarray::Array1;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicI32, Ordering};

/// The decade of the smallest Hessian eigenvalue that was last reported.
pub(crate) static H_MIN_EIG_LOG_BUCKET: AtomicI32 = AtomicI32::new(i32::MIN);

/// The `max_items` entries of `values` with the largest absolute value, as
/// `label=[i:value, ...]`.
pub fn format_top_abs(values: &Array1<f64>, label: &str, max_items: usize) -> String {
    if values.is_empty() {
        return format!("{label}=<empty>");
    }
    let mut ranked: Vec<(usize, f64)> = values.iter().copied().enumerate().collect();
    ranked.sort_by(|(_, left), (_, right)| {
        right
            .abs()
            .partial_cmp(&left.abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let parts: Vec<String> = ranked
        .into_iter()
        .take(max_items)
        .map(|(idx, value)| format!("{idx}:{value:.3e}"))
        .collect();
    format!("{label}=[{}]", parts.join(", "))
}

/// Whether to report the smallest Hessian eigenvalue `min_eig`. Always if it is not positive or not
/// finite, else when its decade differs from the last one reported. So a fit does not report it at
/// every evaluation.
pub fn should_emit_h_min_eig_diag(min_eig: f64) -> bool {
    if !min_eig.is_finite() || min_eig <= 0.0 {
        return true;
    }
    let bucket = min_eig.log10().floor() as i32;
    H_MIN_EIG_LOG_BUCKET.swap(bucket, Ordering::Relaxed) != bucket
}

/// Errors of predicted means against observed values.
#[derive(Clone, Debug, PartialEq)]
pub struct PredictionDiagnostics {
    pub n_obs: usize,
    pub mae: f64,
    pub rmse: f64,
    pub bias: f64,
    pub r_squared: Option<f64>,
    pub residuals: Vec<f64>,
}

/// The equal-width probability bins of the calibration error in
/// [`classification_metrics_from_predictions`].
pub(crate) const DEFAULT_CALIBRATION_BINS: usize = 20;

/// Scores of one vector of predicted probabilities.
#[derive(Clone, Debug, PartialEq)]
pub struct ClassificationPredictionMetrics {
    pub auc: f64,
    pub precision_recall_auc: f64,
    pub brier: f64,
    pub log_loss: f64,
    pub nagelkerke_r_squared: Option<f64>,
    pub expected_calibration_error: f64,
}

fn validate_metric_inputs(
    metric: &str,
    observed: &[f64],
    predicted_mean: &[f64],
) -> Result<(), String> {
    if observed.is_empty() {
        return Err(format!("{metric} requires at least one observation"));
    }
    if observed.len() != predicted_mean.len() {
        return Err(format!(
            "{metric} length mismatch: observed={} predicted={}",
            observed.len(),
            predicted_mean.len()
        ));
    }
    if let Some((index, value)) = observed
        .iter()
        .copied()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(format!(
            "{metric}: observed[{index}] must be finite; got {value}"
        ));
    }
    if let Some((index, value)) = predicted_mean
        .iter()
        .copied()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(format!(
            "{metric}: predicted_mean[{index}] must be finite; got {value}"
        ));
    }
    Ok(())
}

fn validate_probability_inputs(
    metric: &str,
    observed: &[f64],
    predicted_mean: &[f64],
) -> Result<(), String> {
    validate_metric_inputs(metric, observed, predicted_mean)?;
    if let Some((index, value)) = observed
        .iter()
        .copied()
        .enumerate()
        .find(|(_, value)| *value < 0.0 || *value > 1.0)
    {
        return Err(format!(
            "{metric}: observed[{index}] must be in [0, 1]; got {value}"
        ));
    }
    if let Some((index, value)) = predicted_mean
        .iter()
        .copied()
        .enumerate()
        .find(|(_, value)| *value < 0.0 || *value > 1.0)
    {
        return Err(format!(
            "{metric}: predicted_mean[{index}] must be in [0, 1]; got {value}"
        ));
    }
    Ok(())
}

/// Mann-Whitney AUC; tied predictions count half. An observation above `0.5` is a positive, as in
/// every binomial response here.
pub fn auc_from_predictions(observed: &[f64], predicted_mean: &[f64]) -> Result<f64, String> {
    weighted_auc_from_predictions(observed, predicted_mean, None)
}

/// [`auc_from_predictions`] in which a pair counts by the product of its two weights. `None` gives
/// every row weight one.
pub fn weighted_auc_from_predictions(
    observed: &[f64],
    predicted_mean: &[f64],
    weights: Option<&[f64]>,
) -> Result<f64, String> {
    validate_metric_inputs("auc", observed, predicted_mean)?;
    if let Some(weights) = weights {
        if weights.len() != observed.len() {
            return Err(format!(
                "auc length mismatch: observed={} weights={}",
                observed.len(),
                weights.len()
            ));
        }
        if let Some((index, value)) = weights
            .iter()
            .copied()
            .enumerate()
            .find(|(_, value)| !value.is_finite() || *value < 0.0)
        {
            return Err(format!(
                "auc: weights[{index}] must be finite and non-negative; got {value}"
            ));
        }
    }

    let weight_at = |index: usize| weights.map_or(1.0, |values| values[index]);
    let mut pairs: Vec<(f64, bool, f64)> = observed
        .iter()
        .zip(predicted_mean)
        .enumerate()
        .map(|(index, (&y, &prediction))| (prediction, y > 0.5, weight_at(index)))
        .collect();
    // Each class is divided by its largest weight, which does not change the AUC. Then every
    // weight is at most 1, and a common factor near `f64::MAX` cannot overflow the products.
    //
    // It is not divided by its total here, because `n` copies of `1/n` need not sum to 1. With unit
    // weights every term below is a whole number or a half, exact in f64, so with one division at
    // the end a perfect ranking scores exactly 1.
    let positive_scale = pairs
        .iter()
        .filter(|(_, positive, _)| *positive)
        .map(|(_, _, weight)| weight)
        .copied()
        .fold(0.0_f64, f64::max);
    let negative_scale = pairs
        .iter()
        .filter(|(_, positive, _)| !*positive)
        .map(|(_, _, weight)| weight)
        .copied()
        .fold(0.0_f64, f64::max);
    if positive_scale <= 0.0 || negative_scale <= 0.0 {
        return Ok(0.5);
    }
    let positive_weight: f64 = pairs
        .iter()
        .filter(|(_, positive, _)| *positive)
        .map(|(_, _, weight)| weight / positive_scale)
        .sum();
    let negative_weight: f64 = pairs
        .iter()
        .filter(|(_, positive, _)| !*positive)
        .map(|(_, _, weight)| weight / negative_scale)
        .sum();
    pairs.sort_by(|(left, _, _), (right, _, _)| left.total_cmp(right));

    let mut concordant = 0.0_f64;
    let mut negative_weight_below = 0.0_f64;
    let mut start = 0usize;
    while start < pairs.len() {
        let mut end = start + 1;
        while end < pairs.len() && pairs[end].0 == pairs[start].0 {
            end += 1;
        }
        let positive_in_group: f64 = pairs[start..end]
            .iter()
            .filter(|(_, positive, _)| *positive)
            .map(|(_, _, weight)| weight / positive_scale)
            .sum();
        let negative_in_group: f64 = pairs[start..end]
            .iter()
            .filter(|(_, positive, _)| !*positive)
            .map(|(_, _, weight)| weight / negative_scale)
            .sum();
        concordant += positive_in_group * negative_weight_below;
        concordant += 0.5 * positive_in_group * negative_in_group;
        negative_weight_below += negative_in_group;
        start = end;
    }
    // Both totals are positive: the row with a class's largest weight adds exactly 1.
    let auc = concordant / (positive_weight * negative_weight);
    if auc.is_finite() {
        Ok(auc)
    } else {
        Err("auc: weighted pair total is not representable in f64".to_string())
    }
}

/// Mean squared error of the predicted probabilities.
pub fn brier_from_predictions(observed: &[f64], predicted_mean: &[f64]) -> Result<f64, String> {
    validate_probability_inputs("brier", observed, predicted_mean)?;
    let diagnostics = diagnostics_from_predictions(observed, predicted_mean)?;
    Ok(diagnostics.rmse * diagnostics.rmse)
}

/// `Σ y·ln p + (1 − y)·ln(1 − p)` over checked inputs. A term whose factor `y` or `1 − y` is zero
/// is left out, the limit `0·ln 0 = 0`. So a prediction of exactly 0 or 1 costs nothing where it
/// is right and gives `−∞` where it is wrong, and the sum is never `NaN`.
fn bernoulli_log_likelihood(observed: &[f64], predicted_mean: &[f64]) -> f64 {
    observed
        .iter()
        .zip(predicted_mean)
        .map(|(&y, &prediction)| {
            let mut term = 0.0;
            if y > 0.0 {
                term += y * prediction.ln();
            }
            if y < 1.0 {
                term += (1.0 - y) * (1.0 - prediction).ln();
            }
            term
        })
        .sum()
}

/// Mean Bernoulli log loss. It is `+∞` when a prediction of exactly 0 or 1 is wrong.
pub fn binary_log_loss_from_predictions(
    observed: &[f64],
    predicted_mean: &[f64],
) -> Result<f64, String> {
    validate_probability_inputs("log_loss", observed, predicted_mean)?;
    Ok(-bernoulli_log_likelihood(observed, predicted_mean) / observed.len() as f64)
}

/// Nagelkerke's rescaled Cox-Snell R² from the log-likelihoods of the model and the null model.
/// `None` when the null model's normalization is undefined.
pub fn nagelkerke_r_squared_from_log_likelihoods(
    model_log_likelihood: f64,
    null_log_likelihood: f64,
    n_observations: usize,
) -> Option<f64> {
    if n_observations == 0 || !model_log_likelihood.is_finite() || !null_log_likelihood.is_finite()
    {
        return None;
    }
    let scale = 2.0 / n_observations as f64;
    let cox_snell = -(scale * (null_log_likelihood - model_log_likelihood)).exp_m1();
    let maximum_cox_snell = -(scale * null_log_likelihood).exp_m1();
    if cox_snell.is_finite() && maximum_cox_snell.is_finite() && maximum_cox_snell > 0.0 {
        Some(cox_snell / maximum_cox_snell)
    } else {
        None
    }
}

/// Nagelkerke R² of predicted probabilities against a null model with mean `null_mean`. `None`
/// when a prediction of exactly 0 or 1 is wrong, since the model then has zero likelihood.
pub fn nagelkerke_r_squared_from_predictions(
    observed: &[f64],
    predicted_mean: &[f64],
    null_mean: f64,
) -> Result<Option<f64>, String> {
    if observed.is_empty() {
        return Ok(None);
    }
    validate_probability_inputs("nagelkerke_r_squared", observed, predicted_mean)?;
    if !null_mean.is_finite() || null_mean <= 0.0 || null_mean >= 1.0 {
        return Ok(None);
    }

    let log_null = null_mean.ln();
    let log_not_null = (1.0 - null_mean).ln();
    let null_log_likelihood = observed
        .iter()
        .map(|&y| y * log_null + (1.0 - y) * log_not_null)
        .sum::<f64>();
    let model_log_likelihood = bernoulli_log_likelihood(observed, predicted_mean);
    Ok(nagelkerke_r_squared_from_log_likelihoods(
        model_log_likelihood,
        null_log_likelihood,
        observed.len(),
    ))
}

/// Trapezoidal area under the precision-recall curve. Equal predictions enter as one threshold, so
/// the order of tied rows does not matter.
pub(crate) fn precision_recall_auc_from_predictions(
    observed: &[f64],
    predicted_mean: &[f64],
) -> Result<f64, String> {
    validate_metric_inputs("precision_recall_auc", observed, predicted_mean)?;
    let mut pairs: Vec<(f64, bool)> = observed
        .iter()
        .zip(predicted_mean)
        .map(|(&y, &prediction)| (prediction, y > 0.5))
        .collect();
    let positives = pairs.iter().filter(|(_, positive)| *positive).count();
    if positives == 0 {
        return Ok(0.0);
    }
    pairs.sort_by(|(left, _), (right, _)| right.total_cmp(left));
    let mut true_positives = 0usize;
    let mut false_positives = 0usize;
    let mut previous_precision = 1.0_f64;
    let mut previous_recall = 0.0_f64;
    let mut area = 0.0_f64;
    let mut start = 0usize;
    while start < pairs.len() {
        let score = pairs[start].0;
        let mut end = start;
        while end < pairs.len() && pairs[end].0 == score {
            if pairs[end].1 {
                true_positives += 1;
            } else {
                false_positives += 1;
            }
            end += 1;
        }
        let precision = true_positives as f64 / (true_positives + false_positives) as f64;
        let recall = true_positives as f64 / positives as f64;
        area += 0.5 * (precision + previous_precision) * (recall - previous_recall);
        previous_precision = precision;
        previous_recall = recall;
        start = end;
    }
    Ok(area)
}

/// Expected calibration error over `n_bins` equal-width bins.
pub(crate) fn expected_calibration_error_from_predictions(
    observed: &[f64],
    predicted_mean: &[f64],
    n_bins: usize,
) -> Result<f64, String> {
    validate_probability_inputs("expected_calibration_error", observed, predicted_mean)?;
    if n_bins == 0 {
        return Err("expected_calibration_error requires at least one bin".to_string());
    }
    // Only occupied bins are stored, at most one for each row, whatever `n_bins` is.
    let mut bins: BTreeMap<usize, (usize, f64, f64)> = BTreeMap::new();
    for (&y, &prediction) in observed.iter().zip(predicted_mean) {
        let index = ((prediction.clamp(0.0, 1.0) * n_bins as f64).floor() as usize).min(n_bins - 1);
        let bin = bins.entry(index).or_insert((0, 0.0, 0.0));
        bin.0 += 1;
        bin.1 += y;
        bin.2 += prediction;
    }
    let n = observed.len() as f64;
    Ok(bins
        .into_values()
        .map(|(count, observed_sum, predicted_sum)| {
            let count = count as f64;
            (count / n) * ((observed_sum / count) - (predicted_sum / count)).abs()
        })
        .sum())
}

/// The standard scores of a classifier. Nagelkerke's `R²` is taken against an intercept-only model
/// with mean `null_mean`, or with the prevalence of the scored labels for `None`. For held-out rows
/// pass the training prevalence, which is the null model fitted on the training rows.
pub fn classification_metrics_from_predictions(
    observed: &[f64],
    predicted_mean: &[f64],
    null_mean: Option<f64>,
) -> Result<ClassificationPredictionMetrics, String> {
    validate_probability_inputs("classification_metrics", observed, predicted_mean)?;
    let null_mean =
        null_mean.unwrap_or_else(|| observed.iter().sum::<f64>() / observed.len() as f64);
    Ok(ClassificationPredictionMetrics {
        auc: auc_from_predictions(observed, predicted_mean)?,
        precision_recall_auc: precision_recall_auc_from_predictions(observed, predicted_mean)?,
        brier: brier_from_predictions(observed, predicted_mean)?,
        log_loss: binary_log_loss_from_predictions(observed, predicted_mean)?,
        nagelkerke_r_squared: nagelkerke_r_squared_from_predictions(
            observed,
            predicted_mean,
            null_mean,
        )?,
        expected_calibration_error: expected_calibration_error_from_predictions(
            observed,
            predicted_mean,
            DEFAULT_CALIBRATION_BINS,
        )?,
    })
}

/// The errors of predicted means against observed values.
pub fn diagnostics_from_predictions(
    observed: &[f64],
    predicted_mean: &[f64],
) -> Result<PredictionDiagnostics, String> {
    if observed.is_empty() {
        return Err("diagnostics_from_predictions requires at least one observation".to_string());
    }
    if observed.len() != predicted_mean.len() {
        return Err(format!(
            "diagnostics_from_predictions length mismatch: observed has {} values but predicted mean has {}",
            observed.len(),
            predicted_mean.len()
        ));
    }
    if observed.iter().any(|value| !value.is_finite()) {
        return Err("observed values must contain only finite numbers".to_string());
    }
    if predicted_mean.iter().any(|value| !value.is_finite()) {
        return Err("predicted mean values must contain only finite numbers".to_string());
    }

    let n_obs = observed.len();
    let n_obs_f = n_obs as f64;
    let mut residuals = Vec::with_capacity(n_obs);
    let mut abs_sum = 0.0_f64;
    let mut residual_sum = 0.0_f64;
    let mut residual_sum_squares = 0.0_f64;
    let mut observed_sum = 0.0_f64;
    for (obs, pred) in observed.iter().zip(predicted_mean.iter()) {
        let residual = obs - pred;
        residuals.push(residual);
        abs_sum += residual.abs();
        residual_sum += residual;
        residual_sum_squares += residual * residual;
        observed_sum += obs;
    }

    let observed_mean = observed_sum / n_obs_f;
    let total_sum_squares = observed
        .iter()
        .map(|value| {
            let centered = value - observed_mean;
            centered * centered
        })
        .sum::<f64>();
    let r_squared = if total_sum_squares > 0.0 {
        Some(1.0 - residual_sum_squares / total_sum_squares)
    } else {
        None
    };

    Ok(PredictionDiagnostics {
        n_obs,
        mae: abs_sum / n_obs_f,
        rmse: (residual_sum_squares / n_obs_f).sqrt(),
        bias: residual_sum / n_obs_f,
        r_squared,
        residuals,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagnostics_from_predictions_computes_residual_metrics() {
        let observed = [1.0, 2.0, 4.0];
        let predicted = [1.5, 1.5, 3.0];

        let result = diagnostics_from_predictions(&observed, &predicted).unwrap();

        assert_eq!(result.residuals, vec![-0.5, 0.5, 1.0]);
        assert_eq!(result.n_obs, 3);
        assert_eq!(result.mae, 2.0 / 3.0);
        assert_eq!(result.bias, 1.0 / 3.0);
        assert_eq!(result.rmse, (1.5_f64 / 3.0).sqrt());
        assert_eq!(result.r_squared, Some(1.0 - 1.5 / (14.0 / 3.0)));
    }

    #[test]
    fn diagnostics_from_predictions_omits_r_squared_for_constant_observed() {
        let observed = [2.0, 2.0];
        let predicted = [1.0, 3.0];

        let result = diagnostics_from_predictions(&observed, &predicted).unwrap();

        assert_eq!(result.r_squared, None);
    }

    #[test]
    fn diagnostics_from_predictions_rejects_invalid_inputs() {
        assert_eq!(
            diagnostics_from_predictions(&[], &[]),
            Err("diagnostics_from_predictions requires at least one observation".to_string())
        );
        assert_eq!(
            diagnostics_from_predictions(&[1.0], &[1.0, 2.0]),
            Err(
                "diagnostics_from_predictions length mismatch: observed has 1 values but predicted mean has 2"
                    .to_string()
            )
        );
        assert_eq!(
            diagnostics_from_predictions(&[f64::NAN], &[1.0]),
            Err("observed values must contain only finite numbers".to_string())
        );
        assert_eq!(
            diagnostics_from_predictions(&[1.0], &[f64::INFINITY]),
            Err("predicted mean values must contain only finite numbers".to_string())
        );
    }

    #[test]
    fn auc_is_tie_aware_and_weighted_auc_reduces_to_unit_weights() {
        let observed = [0.0, 1.0, 0.0, 1.0];
        let predicted = [0.1, 0.8, 0.8, 0.9];
        let auc = auc_from_predictions(&observed, &predicted).unwrap();
        assert_eq!(auc, 0.875);
        assert_eq!(
            weighted_auc_from_predictions(&observed, &predicted, Some(&[1.0; 4])).unwrap(),
            auc
        );

        let weighted = weighted_auc_from_predictions(
            &[1.0, 0.0, 1.0],
            &[0.5, 0.5, 0.9],
            Some(&[2.0, 3.0, 1.0]),
        )
        .unwrap();
        assert_eq!(weighted, 2.0 / 3.0);
        assert!(
            weighted_auc_from_predictions(&[0.0, 1.0], &[0.2, 0.8], Some(&[1.0, -1.0])).is_err()
        );
        assert_eq!(
            weighted_auc_from_predictions(&[1.0, 0.0], &[0.5, 0.5], Some(&[f64::MAX, f64::MAX]),)
                .unwrap(),
            0.5
        );
    }

    /// A perfect ranking has Mann-Whitney AUC exactly 1, not 1 − 6 ulp. The class
    /// sizes are not powers of two, so a sum of `n` copies of `1/n` would miss it.
    #[test]
    fn a_perfectly_separable_ranking_scores_exactly_one() {
        for (negatives, positives) in [(100usize, 100usize), (97, 63), (13, 501)] {
            let mut observed = Vec::with_capacity(negatives + positives);
            let mut predicted = Vec::with_capacity(negatives + positives);
            for index in 0..negatives {
                observed.push(0.0);
                predicted.push(index as f64);
            }
            for index in 0..positives {
                observed.push(1.0);
                predicted.push((negatives + index) as f64);
            }
            let auc = auc_from_predictions(&observed, &predicted).unwrap();
            assert_eq!(
                auc, 1.0,
                "separable ranking with {negatives} negatives and {positives} positives \
                 must score exactly 1.0, got {auc:?}"
            );

            // The mirror image is exactly 0 by the same argument; an estimator
            // that is exact at one end and not the other is still rounding.
            let reversed: Vec<f64> = observed.iter().map(|y| 1.0 - y).collect();
            let auc_reversed = auc_from_predictions(&reversed, &predicted).unwrap();
            assert_eq!(auc_reversed, 0.0, "reversed ranking must score exactly 0.0");
        }
    }

    #[test]
    fn precision_recall_auc_consumes_ties_as_one_threshold() {
        let first = precision_recall_auc_from_predictions(&[1.0, 0.0], &[0.5, 0.5]).unwrap();
        let reversed = precision_recall_auc_from_predictions(&[0.0, 1.0], &[0.5, 0.5]).unwrap();
        assert_eq!(first, 0.75);
        assert_eq!(first, reversed);
    }

    #[test]
    fn probability_scores_match_closed_forms() {
        let observed = [0.0, 1.0];
        let predicted = [0.5, 0.5];
        let log_loss = binary_log_loss_from_predictions(&observed, &predicted).unwrap();
        assert!((log_loss - std::f64::consts::LN_2).abs() < 1.0e-15);
        assert_eq!(brier_from_predictions(&observed, &predicted).unwrap(), 0.25);
        assert_eq!(
            expected_calibration_error_from_predictions(&observed, &predicted, 2).unwrap(),
            0.0
        );
        assert!(classification_metrics_from_predictions(&observed, &[0.5, 2.0], None).is_err());
        assert!(classification_metrics_from_predictions(&[-0.1, 1.0], &predicted, None).is_err());
    }

    /// Predictions are scored as given. A certain prediction costs nothing on
    /// the outcome it matches and `+∞` on one it contradicts, and a tiny
    /// positive standard deviation is its own density.
    #[test]
    fn scores_take_their_exact_limits_without_a_clip_or_floor() {
        assert_eq!(
            binary_log_loss_from_predictions(&[0.0, 1.0], &[0.0, 1.0]).unwrap(),
            0.0
        );
        assert_eq!(
            binary_log_loss_from_predictions(&[1.0, 0.0], &[0.0, 0.5]).unwrap(),
            f64::INFINITY
        );
        assert_eq!(
            nagelkerke_r_squared_from_predictions(&[0.0, 1.0], &[0.0, 1.0], 0.5).unwrap(),
            Some(1.0)
        );
        assert_eq!(
            nagelkerke_r_squared_from_predictions(&[0.0, 1.0], &[1.0, 1.0], 0.5).unwrap(),
            None
        );
    }

    /// Without a null mean the panel takes the scored labels' prevalence; an
    /// explicit (training) prevalence is used as given.
    #[test]
    fn the_classification_panel_takes_its_null_mean_from_the_labels_or_the_caller() {
        let observed = [0.0, 0.0, 0.0, 1.0];
        let predicted = [0.1, 0.2, 0.3, 0.7];
        for (null_mean, used) in [(None, 0.25), (Some(0.5), 0.5)] {
            assert_eq!(
                classification_metrics_from_predictions(&observed, &predicted, null_mean)
                    .unwrap()
                    .nagelkerke_r_squared,
                nagelkerke_r_squared_from_predictions(&observed, &predicted, used).unwrap()
            );
        }
        assert_eq!(
            nagelkerke_r_squared_from_predictions(&observed, &predicted, 1.0).unwrap(),
            None
        );
    }
}
