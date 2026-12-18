//! Shared finite-value validation helpers for estimation/result contracts.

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

/// Same check as [`validate_all_finite_estimation`], for a quantity whose
/// non-finiteness is a statement about THIS TRIAL POINT rather than about the
/// configuration.
///
/// An inference-only matrix derived from `H⁻¹` at the fitted mode -- the
/// frequentist covariance, the influence matrix, the weighted Gram -- goes
/// non-finite when the curvature at this rho is singular or unstable. That
/// becomes true or false by moving rho, so the outer search should retreat from
/// the point rather than abort, and the difference is carried by the variant
/// instead of being recovered downstream by matching `"must be finite"` against
/// a list of field names (#2593).
///
/// The rendered message is identical to `validate_all_finite_estimation`'s --
/// `TrialPointRefused` displays the bare reason -- so nothing that reads the
/// text sees a change.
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

/// Public wrapper returning `String` errors for use outside the estimation module.
pub fn ensure_finite_scalar(name: &str, value: f64) -> Result<(), String> {
    ensure_finite_scalar_estimation(name, value).map_err(|err| err.to_string())
}

/// Public wrapper returning `String` errors for use outside the estimation module.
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
