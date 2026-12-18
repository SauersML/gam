//! The stable `softplus`, and a compensated subtraction that carries its rounding error into
//! the monotonicity gate of the event rate.

// Canonical stable softplus lives in `gam-math`; its sign-split identity
// already reproduces the explicit NaN/±inf guard arms this module used to
// carry (NaN → NaN, +inf → +inf, −inf → 0), so the alias is value-identical.
pub(super) use gam_math::special::softplus;

#[derive(Clone, Copy)]
pub(super) struct StableDifference {
    pub(super) value: f64,
    pub(super) roundoff_slack: f64,
    pub(super) operand_scale: f64,
}

#[inline]
fn two_diff(lhs: f64, rhs: f64) -> (f64, f64) {
    let high = lhs - rhs;
    let z = high - lhs;
    let low = (lhs - (high - z)) - (rhs + z);
    (high, low)
}

#[inline]
pub(super) fn compensated_difference(lhs: f64, rhs: f64) -> StableDifference {
    let operand_scale = lhs.abs().max(rhs.abs());
    if lhs.is_nan() || rhs.is_nan() {
        return StableDifference {
            value: f64::NAN,
            roundoff_slack: 0.0,
            operand_scale,
        };
    }
    if !lhs.is_finite() || !rhs.is_finite() {
        // The difference of two equal infinities is unknown. It is taken as zero with a slack
        // as large as its operands, so that the monotonicity guard clamps the row instead of
        // refusing it. Every other difference is infinite, and exact.
        let unknown = lhs == rhs;
        return StableDifference {
            value: if unknown { 0.0 } else { lhs - rhs },
            roundoff_slack: if unknown { operand_scale } else { 0.0 },
            operand_scale,
        };
    }
    let (high, low) = two_diff(lhs, rhs);
    if !high.is_finite() {
        return StableDifference {
            value: high,
            roundoff_slack: 0.0,
            operand_scale,
        };
    }
    let value = high + low;
    // |low| is the exact rounding error of the final lhs − rhs subtraction.
    // The 128ε term bounds accumulated upstream error: d_raw and qdot each
    // pass through at most about 45 chained products and sums, giving
    // ≤90ε × operand_scale total propagated error.  128 rounds up to the
    // next power of two for a conservative margin.
    let roundoff_slack = low.abs() + 128.0 * f64::EPSILON * operand_scale.max(value.abs());
    StableDifference {
        value,
        roundoff_slack,
        operand_scale,
    }
}
