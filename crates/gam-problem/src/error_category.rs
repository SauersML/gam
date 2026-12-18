//! The five kinds of failure a user can meet.
//!
//! Every error type that can reach a user reports exactly one [`ErrorCategory`]. The Python
//! bindings map it to `gamfit.errors.FormulaError`, `DataError`, `ConvergenceError`,
//! `NotFittedError` or `InternalError`, and the CLI to its exit code, so both agree without reading
//! message text.

use std::fmt;

/// Who has to act on a failure, and how.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ErrorCategory {
    /// The call is invalid: the formula, a term option, a family, link or configuration choice, a
    /// path it names, or a column the data does not have. Fixed by changing the call.
    Formula,
    /// The call is well formed but the data cannot support it: unparseable or non-finite values, a
    /// schema that differs between training and prediction, degenerate columns, separation, or a
    /// design too rank-deficient to identify. Fixed by changing the data.
    Data,
    /// The inputs are valid but the solver did not reach a usable optimum: no convergence, a failed
    /// factorization, integration or root search, no startup seed left.
    Convergence,
    /// A fit was needed (predict, summary, …) and there is none.
    NotFitted,
    /// An engine invariant is violated: a bug to report, never the user's fault.
    Internal,
}

impl ErrorCategory {
    /// Every category, in declaration order.
    pub const ALL: [Self; 5] = [
        Self::Formula,
        Self::Data,
        Self::Convergence,
        Self::NotFitted,
        Self::Internal,
    ];

    /// Stable machine-readable label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Formula => "formula",
            Self::Data => "data",
            Self::Convergence => "convergence",
            Self::NotFitted => "not_fitted",
            Self::Internal => "internal",
        }
    }

    /// The CLI's exit code. `2` is what the argument parser uses for a malformed call, and `70` is
    /// `EX_SOFTWARE` of `sysexits.h`.
    pub const fn exit_code(self) -> u8 {
        match self {
            Self::Formula => 2,
            Self::Data => 3,
            Self::Convergence => 4,
            Self::NotFitted => 5,
            Self::Internal => 70,
        }
    }
}

impl fmt::Display for ErrorCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

#[cfg(test)]
mod tests {
    use super::ErrorCategory;
    use std::collections::HashSet;

    #[test]
    fn labels_and_exit_codes_are_distinct_and_nonzero() {
        let labels: HashSet<_> = ErrorCategory::ALL.iter().map(|c| c.label()).collect();
        let codes: HashSet<_> = ErrorCategory::ALL.iter().map(|c| c.exit_code()).collect();
        assert_eq!(labels.len(), ErrorCategory::ALL.len());
        assert_eq!(codes.len(), ErrorCategory::ALL.len());
        assert!(codes.iter().all(|&code| code != 0 && code != 1));
    }
}
