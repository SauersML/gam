//! The scale by which a smooth of Euclidean coordinates divides them.

use crate::{IsotropicScale, basis::BasisError};
use gam_math::roundoff::CompensatedSum;
use ndarray::ArrayView2;

/// One spread for all axes, `σ = √(Σ_a Var(x_a) / d) = √(tr Σ / d)`.
///
/// Divided by it, the kernel and the search for its length scale `ψ = −log ℓ` do not see the units
/// of the covariates. In raw units the search had its start and its bounds from their size, in one
/// dimension too, and the curve of `s(x, bs="tps")` jumped where the factor in `x → a·x` passed 1
/// (#1215). A saved model keeps the scale, so that a prediction has the same geometry.
///
/// `tr Σ` is the same after a rotation of the covariates, and dividing every axis by one number
/// commutes with that. So the smooth stays as rotation-invariant as its kernel, a function of the
/// distance, and its polynomials (#1818). To divide each axis by its own `σ_a` would shear the
/// cloud. That axes differ in relevance is the business of `scale_dims`.
///
/// Fewer than two rows, a value that is not finite, and rows without any spread are errors, and not
/// a scale of 1.
pub fn estimate_isotropic_scale(x: ArrayView2<'_, f64>) -> Result<IsotropicScale, BasisError> {
    let d = x.ncols();
    if d == 0 {
        return Err(BasisError::InvalidInput(
            "cannot estimate an isotropic scale without a coordinate axis".to_string(),
        ));
    }
    if x.nrows() < 2 {
        return Err(BasisError::InvalidInput(
            "cannot estimate an isotropic scale from fewer than two rows".to_string(),
        ));
    }

    // The first row is subtracted before anything is scaled: the spread of a tight cloud far from
    // the origin is in the low bits, which scaling first would lose, as `E[x²] − E[x]²` would. Then
    // one number for all axes keeps every step of Welford's recurrence bounded.
    let reference = x.row(0).to_vec();
    let mut max_abs_difference = 0.0_f64;
    let mut max_abs_coordinate = 0.0_f64;
    let mut difference_overflowed = false;
    for ((_, axis), &value) in x.indexed_iter() {
        if !value.is_finite() {
            return Err(BasisError::InvalidInput(
                "cannot estimate an isotropic scale from non-finite coordinates".to_string(),
            ));
        }
        max_abs_coordinate = max_abs_coordinate.max(value.abs());
        let difference = value - reference[axis];
        if difference.is_finite() {
            max_abs_difference = max_abs_difference.max(difference.abs());
        } else {
            // The two are further apart than f64::MAX, and are divided before the subtraction below.
            difference_overflowed = true;
        }
    }
    if max_abs_difference == 0.0 && !difference_overflowed {
        return Err(BasisError::InvalidInput(
            "cannot estimate an isotropic scale from a zero-spread cloud".to_string(),
        ));
    }

    let normalization = if difference_overflowed {
        max_abs_coordinate
    } else {
        max_abs_difference
    };
    let mut trace = CompensatedSum::default();
    for axis in 0..d {
        let mut count = 0.0_f64;
        let mut mean = 0.0_f64;
        let mut m2 = CompensatedSum::default();
        for &value in x.column(axis) {
            let normalized = if difference_overflowed {
                value / normalization - reference[axis] / normalization
            } else {
                (value - reference[axis]) / normalization
            };
            count += 1.0;
            let delta = normalized - mean;
            mean += delta / count;
            m2.add(delta * (normalized - mean));
        }
        trace.add(m2.value() / (count - 1.0));
    }
    let normalized_trace = trace.value();
    if !(normalized_trace.is_finite() && normalized_trace > 0.0) {
        return Err(BasisError::InvalidInput(
            "cannot estimate an isotropic scale from a zero-spread cloud".to_string(),
        ));
    }
    let sigma = (normalized_trace / d as f64).sqrt() * normalization;
    IsotropicScale::new(sigma).map_err(|error| {
        BasisError::InvalidInput(format!("cannot realize isotropic input scale: {error}"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn assert_relative_eq(left: f64, right: f64, tolerance: f64) {
        let scale = left.abs().max(right.abs());
        assert!(
            (left - right).abs() <= tolerance * scale,
            "left={left:.17e}, right={right:.17e}, tolerance={tolerance:.3e}"
        );
    }

    #[test]
    fn scale_estimate_is_stable_under_a_huge_translation() {
        let spread = 2.0_f64.powi(450);
        let offset = 2.0_f64.powi(500);
        let source = array![[-3.0, -1.0], [-1.0, 2.0], [2.0, -2.0], [4.0, 1.0]] * spread;
        let translated = source.mapv(|value| value + offset);

        let source_scale = estimate_isotropic_scale(source.view()).unwrap().get();
        let translated_scale = estimate_isotropic_scale(translated.view()).unwrap().get();

        assert_relative_eq(translated_scale, source_scale, 8.0 * f64::EPSILON);
    }

    #[test]
    fn scale_estimate_tracks_extreme_finite_dilations() {
        let source = array![[-3.0, -1.0], [-1.0, 2.0], [2.0, -2.0], [4.0, 1.0]];
        let source_scale = estimate_isotropic_scale(source.view()).unwrap().get();

        for exponent in [-400, 400] {
            let dilation = 2.0_f64.powi(exponent);
            let dilated = source.mapv(|value| value * dilation);
            let dilated_scale = estimate_isotropic_scale(dilated.view()).unwrap().get();
            assert_relative_eq(dilated_scale, source_scale * dilation, 8.0 * f64::EPSILON);
        }
    }

    #[test]
    fn zero_spread_is_a_typed_geometry_error() {
        let constant = array![[7.0, -3.0], [7.0, -3.0], [7.0, -3.0]];
        assert!(matches!(
            estimate_isotropic_scale(constant.view()),
            Err(BasisError::InvalidInput(message)) if message.contains("zero-spread")
        ));
    }
}
