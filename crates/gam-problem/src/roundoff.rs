//! When a residual is only rounding, so that the fit counts as exact.
//!
//! The formula path predicts an exact fit from the request, and the solver measures it after the
//! dispersion is estimated. Both must decide by one rule, or the same data get a different scale,
//! covariance and criterion on the two routes (#2595).
//!
//! The rule is Wilkinson's bound ([`gam_linalg::roundoff::accumulation_growth`]): a floating-point
//! sum of `k` operations has a relative error of at most
//!
//! ```text
//!     γ_k = k·u / (1 − k·u),      u = f64::EPSILON / 2
//! ```
//!
//! A predictor `η_i = Σ_j x_ij β_j (+ offset)` of `p` terms is therefore known only to
//! `γ_{p+1} · (Σ_j |x_ij β_j| + |offset_i|)`, and a residual `y_i − η_i` below that is no evidence
//! of misfit. The bound follows the model's width and the data's scale; nothing in it is tuned.

use gam_linalg::roundoff::accumulation_growth;

/// Whether a weighted residual sum of squares is within rounding of zero:
/// `Σ_i w_i r_i² ≤ Σ_i w_i (γ·scale_i)²`.
///
/// `operand_scales[i]` is the sum of the magnitudes of the terms that formed row `i`'s residual,
/// and `terms` their number, which sets `γ`. A caller that knows only a lower bound for the scale
/// (`|y_i| + |η_i|` in place of `|y_i| + Σ_j |x_ij β_j|`) may pass it: the answer is then `true`
/// less often, never more.
pub fn weighted_residual_is_at_roundoff_floor(
    weighted_rss: f64,
    weights: impl IntoIterator<Item = f64>,
    operand_scales: impl IntoIterator<Item = f64>,
    terms: usize,
) -> bool {
    if !weighted_rss.is_finite() || weighted_rss < 0.0 {
        return false;
    }
    // `k·u ≥ 1`: the bound exceeds the operands, so no residual can be certified as rounding.
    let gamma = accumulation_growth(terms);
    if !gamma.is_finite() {
        return false;
    }
    let mut budget = 0.0_f64;
    for (weight, scale) in weights.into_iter().zip(operand_scales) {
        if !(weight.is_finite() && weight >= 0.0) || !scale.is_finite() {
            return false;
        }
        let bound = gamma * scale.abs();
        budget += weight * bound * bound;
    }
    budget.is_finite() && weighted_rss <= budget
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_width_that_saturates_the_bound_certifies_nothing() {
        // k·u ≥ 1 means the accumulated bound is no smaller than the operands,
        // so even an exactly zero residual is not certified as roundoff.
        assert!(!weighted_residual_is_at_roundoff_floor(
            0.0,
            vec![1.0; 4],
            vec![1.0; 4],
            usize::MAX
        ));
    }

    #[test]
    fn the_bound_scales_with_the_data() {
        // The same RELATIVE misfit is at the floor on large data and not on
        // small: the predicate is scale-covariant, not an absolute epsilon.
        let residual = 1.0e6 * f64::EPSILON;
        let rss = 4.0 * residual * residual;
        assert!(weighted_residual_is_at_roundoff_floor(
            rss,
            vec![1.0; 4],
            vec![2.0e6; 4],
            3
        ));
        assert!(!weighted_residual_is_at_roundoff_floor(
            rss,
            vec![1.0; 4],
            vec![2.0; 4],
            3
        ));
    }

    #[test]
    fn zero_weight_rows_contribute_no_budget() {
        // A zero-weight row is equivalent to an absent row on both sides of the
        // comparison, so it can neither create nor consume slack.
        assert!(!weighted_residual_is_at_roundoff_floor(
            1.0,
            vec![0.0; 4],
            vec![1.0e300; 4],
            3
        ));
    }
}
