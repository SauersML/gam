/// Typed errors emitted by the survival location-scale family pipeline.
///
/// Each variant carries a pre-formatted `reason` string so `Display` is
/// byte-equivalent to the original `format!(...)` outputs the module used
/// before the typed-error migration. The category split lets callers
/// pattern-match on the failure kind without dragging the string apart.
#[derive(Debug, Clone)]
pub enum SurvivalLocationScaleError {
    /// Row/column/length disagreement between vectors, matrices, designs,
    /// penalty blocks, or coefficient/parameter dimensions.
    DimensionMismatch { reason: String },
    /// Spec-level validation: tolerances, iteration caps, knot-vector
    /// lengths, time intervals, weight values, or missing/contradictory
    /// configuration fields the user supplied.
    InvalidConfiguration { reason: String },
    /// Structural constraint violated at runtime: monotonicity guards,
    /// lower bounds on coefficients, nonnegativity, derivative-basis
    /// sign, or values outside an allowed semantic range.
    ConstraintViolation { reason: String },
    /// A numerical step produced a non-finite or out-of-domain value
    /// downstream code cannot consume (NaN products, invalid pdf,
    /// survival probability out of (0,1], etc.).
    NumericalFailure { reason: String },
    /// Internal invariant about pipeline state (empty block markers,
    /// unexpected ranks, schema/state inconsistencies surfaced from
    /// inner helpers).
    InternalInvariant { reason: String },
}

gam_linalg::impl_reason_error_boilerplate! {
    SurvivalLocationScaleError {
        DimensionMismatch,
        InvalidConfiguration,
        ConstraintViolation,
        NumericalFailure,
        InternalInvariant,
    }
}

impl SurvivalLocationScaleError {
    /// The fixed category of this refusal, so a fit that stops on it raises the
    /// class that names what failed (#2937).
    #[must_use]
    pub fn failure_category(&self) -> gam_problem::FailureCategory {
        use gam_problem::FailureCategory;
        match self {
            // The pipeline's contract on the spec and data it is handed.
            Self::InvalidConfiguration { .. } => FailureCategory::Input,
            // Monotonicity, bounds and represented constraints the fit's own
            // iterates or projections broke.
            Self::ConstraintViolation { .. } | Self::NumericalFailure { .. } => {
                FailureCategory::Numerical
            }
            // Shapes of the designs, penalty blocks and coefficients the
            // pipeline built itself disagreeing, as for the marginal-slope
            // family's `IncompatibleDimensions`.
            Self::DimensionMismatch { .. } | Self::InternalInvariant { .. } => {
                FailureCategory::Invariant
            }
        }
    }
}

impl From<crate::block_layout::block_count::BlockCountMismatch> for SurvivalLocationScaleError {
    fn from(
        err: crate::block_layout::block_count::BlockCountMismatch,
    ) -> SurvivalLocationScaleError {
        SurvivalLocationScaleError::DimensionMismatch {
            reason: err.message(),
        }
    }
}

impl From<String> for SurvivalLocationScaleError {
    /// Inbound conversion from the many `Result<_, String>` helpers this
    /// module still calls into. The text is preserved verbatim; we only
    /// pick a generic category so external messages flow through `?`
    /// without per-callsite `.map_err`.
    fn from(reason: String) -> SurvivalLocationScaleError {
        SurvivalLocationScaleError::InternalInvariant { reason }
    }
}

impl From<SurvivalLocationScaleError> for crate::fit_orchestration::drivers::ExactJointRefusal {
    /// This module's own refusals carry only a reason; the inner solver's
    /// typed refusal reaches the exact-joint driver separately, whole.
    fn from(error: SurvivalLocationScaleError) -> Self {
        Self::Reason(error.to_string())
    }
}

// ---------------------------------------------------------------------------
// Overflow-safe arithmetic for the survival exact-Newton chain
// ---------------------------------------------------------------------------
//
// The survival location-scale model computes inv_sigma = exp(-eta_ls) and
// multiplies it through many intermediate quantities (q0, qdot, g, ...).
// When eta_ls is very negative (sigma → 0, distribution very concentrated),
// exp(-eta_ls) can overflow to inf, poisoning downstream sums with NaN via
// inf * 0 or inf - inf patterns.
//
// The protection strategy is layered:
//
//   Layer 1 – `exp_neg_stable`: exact exp(-eta_ls) for every value that is
//     representable in binary64, saturating near f64::MAX only past the
//     representability boundary (`EXP_SATURATION_MAX_ARG` ≈ ln(f64::MAX))
//     instead of overflowing to +inf.  Underflow (exp(-x) → 0 for large
//     positive x) is allowed because it is the mathematically correct
//     limit.  The saturation never rewrites a finite model: it engages
//     only where the true value has no f64 representation.
//
//   Layer 2 – `survival_q0_from_eta`: uses exact log-space arithmetic to
//     detect when |eta_t * inv_sigma| genuinely exceeds f64::MAX and
//     saturates to ±MAX instead of overflowing; when exp(-eta_ls) alone is
//     unrepresentable but the product is finite it evaluates the product in
//     the log domain, so the value channel matches the mathematical
//     function on the whole representable range.
//
//   Layer 3 – factorized time-derivative algebra and compensated subtraction:
//     the base dq/dt chain is evaluated as exp(-eta_ls) * (eta_t*eta_ls' - eta_t')
//     so the shared exp(-eta_ls) factor is applied only once, and
//     d_eta/dt = d_raw + qdot is formed with a compensated sum that
//     carries an explicit roundoff bound into the monotonicity gate.
//
//   Layer 4 – `safe_product` / `safe_sum2` plus `exact_row_kernel`: the generic
//     arithmetic guards still clamp inf products to MAX/MIN and map
//     inf + (-inf) → 0 as defense in depth, and the row kernel splits the old
//     `!g.is_finite()` hard error
//     into NaN (hard error for genuinely bad data) and ±inf (clamped to MAX
//     so the monotonicity guard can apply).
//
// The invariant: no NaN ever reaches the solver; all overflow paths saturate
// to large finite values that the monotonicity floor and penalty then control.
// ---------------------------------------------------------------------------

// Layer 1 (one-sided overflow guard on the inverse-sigma link), its
// helper `exp_neg_stable`, and `exp_sigma_inverse_from_eta_scalar` now
// live in `crate::sigma_link` so every consumer — solver
// internals here, `main.rs` callers, and any Rust↔Python boundary
// code — picks up the same clamp. Keeping a local copy here previously
// allowed silent semantic divergence between the canonical sigma_link
// version (unclamped) and the survival-local clamped version.

#[cfg(test)]
mod tests {
    use super::SurvivalLocationScaleError;
    use crate::fit_orchestration::FitFailure;
    use gam_problem::FailureCategory;

    /// #2937: a fit that stops on a `SurvivalLocationScaleError` raises the
    /// class of its variant's category, with the refusal's own text.
    #[test]
    fn survival_location_scale_error_failure_categories_2937() {
        let reason = || "row 3".to_string();
        let cases = [
            (
                SurvivalLocationScaleError::InvalidConfiguration { reason: reason() },
                FailureCategory::Input,
            ),
            (
                SurvivalLocationScaleError::ConstraintViolation { reason: reason() },
                FailureCategory::Numerical,
            ),
            (
                SurvivalLocationScaleError::NumericalFailure { reason: reason() },
                FailureCategory::Numerical,
            ),
            (
                SurvivalLocationScaleError::DimensionMismatch { reason: reason() },
                FailureCategory::Invariant,
            ),
            (
                SurvivalLocationScaleError::InternalInvariant { reason: reason() },
                FailureCategory::Invariant,
            ),
        ];
        for (error, expected) in cases {
            assert_eq!(error.failure_category(), expected, "{error}");
            let failure = FitFailure::from(error.clone());
            assert_eq!(failure.category(), expected, "{failure}");
            assert_eq!(failure.to_string(), error.to_string());
        }
    }
}
