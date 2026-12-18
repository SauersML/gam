//! The scale by which an isotropic smooth divides its coordinates.
//!
//! An isotropic kernel allows one change of units, the same in every direction, so this is a number
//! and not a vector. Anisotropy belongs to the ARD parameters.

use ndarray::Array2;
use serde::{Deserialize, Serialize};
use std::fmt;

/// A length in the units of the covariate.
///
/// A basis that standardizes its input divides the coordinates by an [`IsotropicScale`] first. Its
/// `centers` and every radius of its kernel are then in [`StandardizedUnits`], and the range that
/// the user asked for is in these. To compare the two is an error of O(1) in the bandwidth that no
/// check of shapes or counts sees; with two types it does not compile.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(transparent)]
pub struct OriginalUnits(f64);

/// A length in the units of the standardized `centers`, which are those of the kernel's radii.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(transparent)]
pub struct StandardizedUnits(f64);

impl OriginalUnits {
    pub const fn new(value: f64) -> Self {
        Self(value)
    }

    /// The number. The name says its units, so that it reads wrong among standardized ones.
    pub const fn original_value(self) -> f64 {
        self.0
    }
}

impl StandardizedUnits {
    pub const fn new(value: f64) -> Self {
        Self(value)
    }

    /// The number; see [`OriginalUnits::original_value`].
    pub const fn standardized_value(self) -> f64 {
        self.0
    }
}

impl fmt::Display for OriginalUnits {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, formatter)
    }
}

impl fmt::Display for StandardizedUnits {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, formatter)
    }
}

/// A positive, finite scalar whose reciprocal is also representable.
///
/// The field is private, so that a scale read from a saved model is checked like a new one.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "f64", into = "f64")]
pub struct IsotropicScale(f64);

impl IsotropicScale {
    pub const ONE: Self = Self(1.0);

    pub fn new(value: f64) -> Result<Self, IsotropicScaleError> {
        if value.is_finite() && value > 0.0 && value.recip().is_finite() {
            Ok(Self(value))
        } else {
            Err(IsotropicScaleError { value })
        }
    }

    pub fn get(self) -> f64 {
        self.0
    }

    pub fn reciprocal(self) -> f64 {
        self.0.recip()
    }

    pub fn to_bits(self) -> u64 {
        self.0.to_bits()
    }

    /// The same length in standardized units. This is the only conversion between the two, and a
    /// length that has been through it does not fit into it again.
    pub fn to_standardized_units(self, value: OriginalUnits) -> StandardizedUnits {
        StandardizedUnits(value.original_value() * self.reciprocal())
    }

    /// Divide the coordinates by the scale.
    pub fn standardize(self, coordinates: &mut Array2<f64>) {
        let reciprocal = self.reciprocal();
        coordinates.mapv_inplace(|value| value * reciprocal);
    }
}

impl TryFrom<f64> for IsotropicScale {
    type Error = IsotropicScaleError;

    fn try_from(value: f64) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl From<IsotropicScale> for f64 {
    fn from(value: IsotropicScale) -> Self {
        value.get()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IsotropicScaleError {
    value: f64,
}

impl fmt::Display for IsotropicScaleError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "isotropic scale must be positive and finite with a finite reciprocal, got {}",
            self.value
        )
    }
}

impl std::error::Error for IsotropicScaleError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn construction_enforces_the_operational_invariant() {
        assert_eq!(IsotropicScale::new(1.0), Ok(IsotropicScale::ONE));
        assert!(IsotropicScale::new(f64::MIN_POSITIVE).is_ok());
        assert!(IsotropicScale::new(0.0).is_err());
        assert!(IsotropicScale::new(-1.0).is_err());
        assert!(IsotropicScale::new(f64::NAN).is_err());
        assert!(IsotropicScale::new(f64::INFINITY).is_err());
        assert!(IsotropicScale::new(f64::from_bits(1)).is_err());
    }

    #[test]
    fn a_length_is_converted_by_the_scale() {
        let scale = IsotropicScale::new(4.0).unwrap();
        let original = OriginalUnits::new(500.0);
        let standardized = scale.to_standardized_units(original);
        assert_eq!(standardized, StandardizedUnits::new(125.0));
        // The frame tag is what distinguishes the two, not the magnitude:
        // a bare `125.0` carries no evidence of which side it came from,
        // which is precisely the hazard the tags remove.
        assert_eq!(
            scale.to_standardized_units(OriginalUnits::new(125.0)),
            StandardizedUnits::new(31.25)
        );
    }

    #[test]
    fn wire_representation_is_a_checked_scalar() {
        let encoded = serde_json::to_string(&IsotropicScale::new(2.5).unwrap()).unwrap();
        assert_eq!(encoded, "2.5");
        assert_eq!(
            serde_json::from_str::<IsotropicScale>(&encoded).unwrap(),
            IsotropicScale::new(2.5).unwrap()
        );
        assert!(serde_json::from_str::<IsotropicScale>("[2.5,2.5]").is_err());
        assert!(serde_json::from_str::<IsotropicScale>("0.0").is_err());
        assert!(serde_json::from_str::<IsotropicScale>("-1.0").is_err());
    }
}
