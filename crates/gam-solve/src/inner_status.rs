//! Why an inner solve failed, as the outer search's start accounting needs it.
//!
//! [`classify_estimation_error`] reads an engine error by its type. Only a producer that hands over
//! prose goes through [`classify_inner_error`].

use gam_problem::{CustomFamilyError, EstimationError};

/// Structured failure modes for the inner solver. Each variant carries the
/// original message for logging plus structured fields that the outer cascade
/// can match against without reparsing.
#[derive(Clone, Debug)]
pub(crate) enum InnerFailure {
    /// The custom-family solver returned its typed terminal non-convergence
    /// record. This is deliberately distinct from `BudgetExhausted`: the
    /// terminal state says which convergence predicates failed, but it does not
    /// claim that an iteration budget caused the stop.
    InnerSolveNotConverged { message: String },
    /// Joint Newton ran out of cycle budget without ever certifying and
    /// without crossing into "structural rank deficiency" territory.
    BudgetExhausted { message: String },
    /// Trust-region radius collapsed to its floor; the proposal is
    /// rejected but no certificate could be formed at the floor.
    TrustRegionFloor { message: String },
    /// The likelihood / penalty evaluator returned NaN, ±∞, or a
    /// family-domain error. The seed sits outside the feasible region
    /// for the parameterisation.
    LikelihoodFailure(String),
    /// Pre-fit cross-block identifiability audit refused the fit. The
    /// joint design across `ParameterBlockSpec`s carries a rank
    /// deficiency that post-`joint_null_rotation` absorption did not
    /// resolve. Held as a structured failure (not `Other`) so the
    /// continuation driver and `StartupStats` can distinguish "the
    /// solver couldn't classify this" from "the design is provably
    /// unfittable in its current shape". No rho-anneal recovers this;
    /// the structural fix is to reparameterise the aliased block.
    IdentifiabilityFailure { message: String },
    /// The family's certificate refused the converged mode as not identified
    /// at this trial point (`CustomFamilyError::ModeNotIdentified`, gam#3003).
    NotIdentified { message: String },
    /// Catch-all for strings that do not match any of the structured sentinels
    /// above. These are still rejected; the outer cascade just cannot classify
    /// them.
    Other(String),
}

impl InnerFailure {
    pub(crate) fn message(&self) -> &str {
        match self {
            InnerFailure::InnerSolveNotConverged { message, .. }
            | InnerFailure::BudgetExhausted { message }
            | InnerFailure::TrustRegionFloor { message }
            | InnerFailure::LikelihoodFailure(message)
            | InnerFailure::Other(message) => message.as_str(),
            InnerFailure::IdentifiabilityFailure { message }
            | InnerFailure::NotIdentified { message } => message.as_str(),
        }
    }
}

/// Project an [`EstimationError`] into the startup classifier while its typed
/// source is still available.
///
/// `display_message` is the already-contextualized message owned by the
/// boundary carrying `error` (for example `ObjectiveEvalError::message()`).
/// Keeping it separate from the typed fields preserves useful context without
/// asking downstream code to recover fields from that rendering.
pub(crate) fn classify_estimation_error(
    error: &EstimationError,
    display_message: String,
) -> InnerFailure {
    match error {
        EstimationError::CustomFamily(CustomFamilyError::InnerSolveNotConverged { .. }) => {
            InnerFailure::InnerSolveNotConverged {
                message: display_message,
            }
        }
        EstimationError::CustomFamily(CustomFamilyError::ModeNotIdentified { .. }) => {
            InnerFailure::NotIdentified {
                message: display_message,
            }
        }
        EstimationError::OuterObjectiveEvaluationFailed { source, .. } => {
            if let Some(source) = source.estimation_error() {
                classify_estimation_error(source, display_message)
            } else {
                classify_inner_error(display_message)
            }
        }
        // These sources either are already prose-only, or do not expose a
        // startup-specific payload. Preserve the established classifier for
        // those sources; crucially, the fully typed custom-family refusal above
        // never enters it.
        _ => classify_inner_error(display_message),
    }
}

pub(crate) fn classify_inner_error(message: String) -> InnerFailure {
    if message.contains("IdentifiabilityFailure") || message.contains("identifiability audit") {
        return InnerFailure::IdentifiabilityFailure { message };
    }
    // The frozen-time certificate's own sentence, where the refusal reaches the
    // seed screen as prose (an objective boundary that renders its error).
    if message.contains("is not below the frozen-time limit") {
        return InnerFailure::NotIdentified { message };
    }
    // Only a sentence that names a spent budget may route here. A non-convergence that does not say
    // why falls through to `Other`: an honest "unclassified" beats a confident wrong label.
    if message.contains("budget exhausted") {
        return InnerFailure::BudgetExhausted { message };
    }
    if message.contains("trust-region floor") || message.contains("trust region floor") {
        return InnerFailure::TrustRegionFloor { message };
    }
    if message.contains("NaN")
        || message.contains("non-finite")
        || message.contains("not finite")
        || message.contains("DomainError")
        || message.contains("likelihood evaluation failed")
    {
        return InnerFailure::LikelihoodFailure(message);
    }
    InnerFailure::Other(message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_likelihood_failures() {
        let message = "likelihood evaluation failed: NaN response".to_string();
        assert!(matches!(
            classify_inner_error(message),
            InnerFailure::LikelihoodFailure(_)
        ));
    }

    #[test]
    fn classifies_budget_exhaustion() {
        let message = "iteration budget exhausted".to_string();
        assert!(matches!(
            classify_inner_error(message),
            InnerFailure::BudgetExhausted { .. }
        ));
    }

    #[test]
    fn falls_back_to_other_for_unknown_strings() {
        let message = "some completely unrecognised legacy error".to_string();
        assert!(matches!(
            classify_inner_error(message),
            InnerFailure::Other(_)
        ));
    }

    /// gam#4577: the frozen-time certificate is classified as not identified,
    /// typed or rendered to prose.
    #[test]
    fn classifies_the_frozen_time_certificate_as_not_identified_4577() {
        let prose = "outer eval failed: inner solve refused this trial point: the fitted \
                     objective 1.455773114e3 is not below the frozen-time limit 1.455757246e3 \
                     reached along the marginal intercept going to +inf (gam#3003)"
            .to_string();
        assert!(matches!(
            classify_inner_error(prose),
            InnerFailure::NotIdentified { .. }
        ));
        let typed = EstimationError::CustomFamily(CustomFamilyError::ModeNotIdentified {
            reason: "the fitted objective is not below the frozen-time limit".to_string(),
        });
        assert!(matches!(
            classify_estimation_error(&typed, typed.to_string()),
            InnerFailure::NotIdentified { .. }
        ));
    }

}
