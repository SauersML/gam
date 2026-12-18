//! Checks that a number or a sequence is finite, by the error they return.

use crate::EstimationError;
use ndarray::Array1;

pub fn ensure_finite_scalar_estimation(name: &str, value: f64) -> Result<(), EstimationError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(EstimationError::InvalidInput(format!(
            "{name} must be finite, got {value}"
        )))
    }
}

pub fn validate_all_finite_estimation<I>(label: &str, values: I) -> Result<(), EstimationError>
where
    I: IntoIterator<Item = f64>,
{
    for (idx, value) in values.into_iter().enumerate() {
        if !value.is_finite() {
            return Err(EstimationError::InvalidInput(format!(
                "{label}[{idx}] must be finite, got {value}"
            )));
        }
    }
    Ok(())
}

/// [`validate_all_finite_estimation`] for a quantity that is non-finite because of the trial point,
/// not the configuration.
///
/// A matrix derived from `H⁻¹` at the mode (the covariance, the influence matrix, the weighted
/// Gram) is non-finite where the curvature at this ρ is singular. Another ρ can cure that, so the
/// error is `TrialPointRefused` and the outer search retreats instead of aborting (#2593).
pub fn validate_all_finite_trial_point<I>(label: &str, values: I) -> Result<(), EstimationError>
where
    I: IntoIterator<Item = f64>,
{
    for (idx, value) in values.into_iter().enumerate() {
        if !value.is_finite() {
            return Err(EstimationError::TrialPointRefused {
                reason: format!("{label}[{idx}] must be finite, got {value}"),
            });
        }
    }
    Ok(())
}

#[inline]
pub fn bail_if_cached_beta_non_finite(beta: &Array1<f64>) -> Result<(), EstimationError> {
    if beta.iter().any(|v| !v.is_finite()) {
        return Err(EstimationError::InvalidInput(
            "cached inner beta contains non-finite entries".to_string(),
        ));
    }
    Ok(())
}

/// [`ensure_finite_scalar_estimation`] with the error as text.
pub fn ensure_finite_scalar(name: &str, value: f64) -> Result<(), String> {
    ensure_finite_scalar_estimation(name, value).map_err(|err| err.to_string())
}

/// [`validate_all_finite_estimation`] with the error as text.
pub fn validate_all_finite<I: IntoIterator<Item = f64>>(
    label: &str,
    values: I,
) -> Result<(), String> {
    validate_all_finite_estimation(label, values).map_err(|err| err.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_non_finite_value_is_refused_by_name_and_index() {
        assert!(ensure_finite_scalar("x", f64::MIN).is_ok());
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let e = ensure_finite_scalar("my_value", bad).unwrap_err();
            assert!(e.contains("my_value"), "{e}");
            let e = validate_all_finite("arr", [1.0, bad, 3.0]).unwrap_err();
            assert!(e.contains("arr[1]"), "{e}");
        }
        assert!(validate_all_finite("vec", [1.0, 2.0, 3.0]).is_ok());
        assert!(validate_all_finite("empty", std::iter::empty()).is_ok());
        assert!(bail_if_cached_beta_non_finite(&ndarray::array![1.0, -2.0]).is_ok());
        assert!(bail_if_cached_beta_non_finite(&ndarray::array![1.0, f64::NAN]).is_err());
    }
}
