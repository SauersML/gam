//! The log-sum-exp of a categorical distribution named by its logits.
//!
//! A logit vector `z ∈ [−∞, ∞)^K` with at least one finite entry names the distribution `softmax z`. A `−∞` logit is a
//! category of probability zero. `NaN` and `+∞` name no distribution and are refused.

use std::fmt;

use crate::probability::positive_log_sum_exp;

/// A logit vector that names no categorical distribution.
#[derive(Clone, Debug, PartialEq)]
pub enum CategoricalError {
    /// A logit vector with no entries.
    Empty,
    /// A logit that is `NaN` or `+∞`.
    InvalidLogit { index: usize, value: f64 },
    /// Every logit is `−∞`, so no category has positive probability.
    NoSupport,
}

impl fmt::Display for CategoricalError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(formatter, "categorical logits are empty"),
            Self::InvalidLogit { index, value } => write!(
                formatter,
                "categorical logits[{index}] = {value}; a logit must be finite or -inf"
            ),
            Self::NoSupport => write!(
                formatter,
                "every categorical logit is -inf, so no category has positive probability"
            ),
        }
    }
}

impl std::error::Error for CategoricalError {}

/// `lse(z) = log Σ_i e^{z_i}`, through [`positive_log_sum_exp`]'s max-shifted compensated sum.
pub fn log_sum_exp(logits: &[f64]) -> Result<f64, CategoricalError> {
    if logits.is_empty() {
        return Err(CategoricalError::Empty);
    }
    for (index, &value) in logits.iter().enumerate() {
        if value.is_nan() || value == f64::INFINITY {
            return Err(CategoricalError::InvalidLogit { index, value });
        }
    }
    if logits.iter().all(|value| *value == f64::NEG_INFINITY) {
        return Err(CategoricalError::NoSupport);
    }
    Ok(positive_log_sum_exp(logits))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::LN_2;

    #[test]
    fn log_sum_exp_is_max_shifted_and_logits_naming_no_distribution_are_refused() {
        let shifted = log_sum_exp(&[1000.0, 1000.0, f64::NEG_INFINITY]).expect("valid logits");
        assert!((shifted - (1000.0 + LN_2)).abs() <= f64::EPSILON * shifted, "lse {shifted}");

        assert_eq!(log_sum_exp(&[]), Err(CategoricalError::Empty));
        assert!(matches!(
            log_sum_exp(&[0.0, f64::NAN]),
            Err(CategoricalError::InvalidLogit { index: 1, .. })
        ));
        assert!(matches!(
            log_sum_exp(&[f64::INFINITY]),
            Err(CategoricalError::InvalidLogit { index: 0, .. })
        ));
        assert_eq!(
            log_sum_exp(&[f64::NEG_INFINITY; 3]),
            Err(CategoricalError::NoSupport)
        );
    }
}
