//! Input checks the location-scale fitters run before any design assembly:
//! lengths, finiteness, response domains, and wiggle degree and knot count.

use super::{
    BinomialLocationScaleTermSpec, GamlssError, GaussianLocationScaleTermSpec, SelectedWiggleBasis,
};
use gam_terms::smooth::TermCollectionSpec;
use ndarray::Array1;

pub(super) fn validate_len_match(name: &str, expected: usize, found: usize) -> Result<(), String> {
    if expected != found {
        return Err(GamlssError::DimensionMismatch {
            reason: format!("{name} length mismatch: expected {expected}, found {found}"),
        }
        .into());
    }
    Ok::<(), _>(())
}

pub(super) fn validateweights(weights: &Array1<f64>, context: &str) -> Result<(), String> {
    for (i, &w) in weights.iter().enumerate() {
        if !w.is_finite() || w < 0.0 {
            return Err(GamlssError::NonFinite {
                reason: format!(
                    "{context}: weights must be finite and non-negative; found weights[{i}]={w}"
                ),
            }
            .into());
        }
    }
    Ok(())
}

pub(super) fn validate_binomial_response(y: &Array1<f64>, context: &str) -> Result<(), String> {
    for (i, &yi) in y.iter().enumerate() {
        if !yi.is_finite() || !(0.0..=1.0).contains(&yi) {
            return Err(GamlssError::NonFinite {
                reason: format!(
                    "{context}: binomial response must be finite in [0,1]; found y[{i}]={yi}"
                ),
            }
            .into());
        }
    }
    Ok(())
}

pub(super) fn validate_term_datarows(
    context: &str,
    expected: usize,
    found: usize,
) -> Result<(), String> {
    if expected != found {
        return Err(GamlssError::DimensionMismatch { reason: format!(
            "{context}: data row count must match response length (expected {expected}, found {found})"
        ) }.into());
    }
    Ok::<(), _>(())
}

pub(super) fn validate_term_weights(
    data: ndarray::ArrayView2<'_, f64>,
    y_len: usize,
    weights: &Array1<f64>,
    context: &str,
) -> Result<(), String> {
    validate_term_datarows(context, y_len, data.nrows())?;
    validate_len_match("weights vs y", y_len, weights.len())?;
    validateweights(weights, context)
}

pub(super) fn validate_term_offset(
    y_len: usize,
    offset: &Array1<f64>,
    label: &str,
) -> Result<(), String> {
    validate_len_match(&format!("{label} vs y"), y_len, offset.len())?;
    for (row_idx, value) in offset.iter().enumerate() {
        if !value.is_finite() {
            return Err(GamlssError::NonFinite {
                reason: format!("{label} contains non-finite value at row {row_idx}: {value}"),
            }
            .into());
        }
    }
    Ok(())
}

/// A link wiggle for `n` rows: its realized basis has one row for each, its degree is at least 2 and
/// its knots reach at least from end to end.
pub(super) fn validate_selected_wiggle(
    n: usize,
    wiggle: &SelectedWiggleBasis,
    context: &str,
) -> Result<(), String> {
    validate_len_match("block 'wiggle' offset vs response", n, wiggle.block.offset.len())?;
    validate_len_match("block 'wiggle' design rows vs response", n, wiggle.block.design.nrows())?;
    let (degree, knots) = (wiggle.degree, wiggle.knots.len());
    if degree < 2 {
        return Err(GamlssError::ConstraintViolation {
            reason: format!("{context}: wiggle_degree must be >= 2, got {degree}"),
        }
        .into());
    }
    let minimum = 2 * (degree + 1);
    if knots < minimum {
        return Err(GamlssError::DimensionMismatch {
            reason: format!(
                "{context}: wiggle_knots must have at least {minimum} entries for degree {degree}, got {knots}"
            ),
        }
        .into());
    }
    Ok(())
}

pub(super) fn validate_gaussian_location_scale_termspec(
    data: ndarray::ArrayView2<'_, f64>,
    spec: &GaussianLocationScaleTermSpec,
    context: &str,
) -> Result<(), String> {
    validate_term_weights(data, spec.y.len(), &spec.weights, context)?;
    validate_term_offset(spec.y.len(), &spec.mean_offset, "mean_offset")?;
    validate_term_offset(spec.y.len(), &spec.log_sigma_offset, "log_sigma_offset")
}

pub(super) fn validate_binomial_location_scale_termspec(
    data: ndarray::ArrayView2<'_, f64>,
    spec: &BinomialLocationScaleTermSpec,
    context: &str,
) -> Result<(), String> {
    validate_term_weights(data, spec.y.len(), &spec.weights, context)?;
    validate_term_offset(spec.y.len(), &spec.threshold_offset, "threshold_offset")?;
    validate_term_offset(spec.y.len(), &spec.log_sigma_offset, "log_sigma_offset")?;
    validate_binomial_response(&spec.y, context)?;
    validate_binomial_log_sigma_identifiable(&spec.log_sigmaspec, &spec.log_sigma_offset, context)?;
    Ok(())
}

/// What Bernoulli data identify of log-σ: `q = −η_t·e^{−η_σ}` fixes a parametric
/// slope wherever the threshold varies, but neither a free curve nor a constant.
/// The constant is the scale of the threshold, so the builders leave it out
/// (`binomial_log_sigma_gauge_spec`), and an intercept-only log-σ is a model of
/// its own only through a known offset that varies by row.
fn validate_binomial_log_sigma_identifiable(
    log_sigmaspec: &TermCollectionSpec,
    log_sigma_offset: &Array1<f64>,
    context: &str,
) -> Result<(), String> {
    let refusal = if !log_sigmaspec.random_effect_terms.is_empty()
        || !log_sigmaspec.smooth_terms.is_empty()
    {
        "a binomial noise formula cannot have smooth, group or factor terms, because outcomes of 0 and 1 identify only the composite q = -threshold / sigma; use linear terms"
    } else if log_sigmaspec.linear_terms.is_empty()
        && log_sigma_offset.iter().all(|&offset| offset == log_sigma_offset[0])
    {
        "an intercept-only log_sigma is not a binomial scale model: a constant sigma is only the scale of the threshold, so nothing is left to fit; fit the binomial model without a noise formula, or give log_sigma a covariate"
    } else {
        return Ok(());
    };
    Err(GamlssError::UnsupportedConfiguration {
        reason: format!("{context}: {refusal}"),
    }
    .into())
}
