//! The dispersion `φ` of the response, checked and marked as known or estimated.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Private, so that a [`Dispersion`] can only be made by its checked constructors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum DispersionSource {
    Known,
    Estimated,
}

/// The saved form of [`Dispersion`]; loading goes through `TryFrom` and the same checks.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct DispersionWire {
    source: DispersionSource,
    phi: f64,
}

/// A dispersion `φ`, known or estimated.
///
/// A known one is finite and positive. An estimated one is finite and non-negative: an exact fit
/// gives zero, and an operation that divides by it must fail, not replace it by a tiny positive
/// scale.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "DispersionWire", into = "DispersionWire")]
pub struct Dispersion {
    source: DispersionSource,
    phi: f64,
}

#[derive(Clone, Copy, Debug, Error, PartialEq)]
pub enum DispersionError {
    #[error("dispersion phi must be finite, got {phi}")]
    NonFinite { phi: f64 },
    #[error("a known dispersion must be strictly positive, got {phi}")]
    NonPositiveKnown { phi: f64 },
    #[error("an estimated dispersion must be non-negative, got {phi}")]
    NegativeEstimate { phi: f64 },
    #[error("zero estimated dispersion has no finite reciprocal")]
    ZeroHasNoReciprocal,
    #[error("the reciprocal of {value} is not representable as a finite nonzero f64")]
    ReciprocalNotRepresentable { value: f64 },
    #[error(
        "a dispersion reciprocal (precision/shape) must be finite and strictly positive, got {value}"
    )]
    InvalidReciprocalSource { value: f64 },
}

impl Dispersion {
    /// `φ = 1`, known, for fixed-scale likelihoods.
    pub const UNIT: Self = Self {
        source: DispersionSource::Known,
        phi: 1.0,
    };

    /// The estimate `φ = 0` of a fit without residuals.
    pub const ZERO_ESTIMATE: Self = Self {
        source: DispersionSource::Estimated,
        phi: 0.0,
    };

    /// A known dispersion: finite and positive.
    #[inline]
    pub fn known(phi: f64) -> Result<Self, DispersionError> {
        if !phi.is_finite() {
            return Err(DispersionError::NonFinite { phi });
        }
        if phi <= 0.0 {
            return Err(DispersionError::NonPositiveKnown { phi });
        }
        Ok(Self {
            source: DispersionSource::Known,
            phi,
        })
    }

    /// An estimated dispersion: finite and non-negative.
    #[inline]
    pub fn estimated(phi: f64) -> Result<Self, DispersionError> {
        if !phi.is_finite() {
            return Err(DispersionError::NonFinite { phi });
        }
        if phi < 0.0 {
            return Err(DispersionError::NegativeEstimate { phi });
        }
        let phi = if phi == 0.0 { 0.0 } else { phi };
        Ok(Self {
            source: DispersionSource::Estimated,
            phi,
        })
    }

    /// `φ = 1 / value` from a precision or shape. A bad `value`, and one whose reciprocal overflows
    /// or underflows, is reported as such and not as a bad `φ`.
    #[inline]
    pub fn from_reciprocal(value: f64, estimated: bool) -> Result<Self, DispersionError> {
        if !(value.is_finite() && value > 0.0) {
            return Err(DispersionError::InvalidReciprocalSource { value });
        }
        let phi = 1.0 / value;
        if !phi.is_finite() || phi == 0.0 {
            return Err(DispersionError::ReciprocalNotRepresentable { value });
        }
        if estimated {
            Self::estimated(phi)
        } else {
            Self::known(phi)
        }
    }

    #[inline]
    pub const fn phi(self) -> f64 {
        self.phi
    }

    #[inline]
    pub const fn is_estimated(self) -> bool {
        matches!(self.source, DispersionSource::Estimated)
    }

    /// Whether `φ` is an estimate of exactly zero.
    #[inline]
    pub const fn is_zero_estimate(self) -> bool {
        self.is_estimated() && self.phi == 0.0
    }

    /// `1 / φ`; an error when `φ` is zero or the result overflows.
    #[inline]
    pub fn reciprocal(self) -> Result<f64, DispersionError> {
        if self.phi == 0.0 {
            return Err(DispersionError::ZeroHasNoReciprocal);
        }
        let reciprocal = 1.0 / self.phi;
        if !reciprocal.is_finite() {
            return Err(DispersionError::ReciprocalNotRepresentable { value: self.phi });
        }
        Ok(reciprocal)
    }

    #[inline]
    pub fn sqrt(self) -> f64 {
        self.phi.sqrt()
    }
}

impl From<Dispersion> for DispersionWire {
    fn from(value: Dispersion) -> Self {
        Self {
            source: value.source,
            phi: value.phi,
        }
    }
}

impl TryFrom<DispersionWire> for Dispersion {
    type Error = DispersionError;

    fn try_from(value: DispersionWire) -> Result<Self, Self::Error> {
        match value.source {
            DispersionSource::Known => Self::known(value.phi),
            DispersionSource::Estimated => Self::estimated(value.phi),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constructors_enforce_distinct_domains() {
        assert_eq!(Dispersion::known(2.5).unwrap().phi(), 2.5);
        assert_eq!(
            Dispersion::estimated(0.0).unwrap(),
            Dispersion::ZERO_ESTIMATE
        );
        assert!(Dispersion::known(0.0).is_err());
        assert_eq!(
            Dispersion::estimated(-0.0).unwrap().phi().to_bits(),
            0.0_f64.to_bits()
        );
        assert!(Dispersion::estimated(-1.0).is_err());
        assert!(Dispersion::known(f64::NAN).is_err());
    }

    #[test]
    fn reciprocal_is_exactly_fallible_at_the_boundary() {
        assert_eq!(Dispersion::known(4.0).unwrap().reciprocal(), Ok(0.25));
        assert_eq!(
            Dispersion::ZERO_ESTIMATE.reciprocal(),
            Err(DispersionError::ZeroHasNoReciprocal)
        );
    }

    #[test]
    fn from_reciprocal_reports_the_precision_not_a_dispersion() {
        let estimated = Dispersion::from_reciprocal(4.0, true).unwrap();
        assert_eq!(estimated.phi(), 0.25);
        assert!(estimated.is_estimated());
        assert!(
            !Dispersion::from_reciprocal(4.0, false)
                .unwrap()
                .is_estimated()
        );
        for bad in [0.0, -2.0, f64::NAN, f64::INFINITY] {
            for estimated in [true, false] {
                let err = Dispersion::from_reciprocal(bad, estimated).unwrap_err();
                assert!(
                    matches!(err, DispersionError::InvalidReciprocalSource { .. }),
                    "value={bad}, estimated={estimated}: {err:?}"
                );
                assert!(err.to_string().contains("precision/shape"));
            }
        }
        let tiny = f64::from_bits(1);
        assert_eq!(
            Dispersion::from_reciprocal(tiny, true).unwrap_err(),
            DispersionError::ReciprocalNotRepresentable { value: tiny }
        );
    }
}
