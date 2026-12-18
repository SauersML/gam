//! What kind of failure stopped a fit (#2937). Each typed engine error answers it by an exhaustive
//! match on its variants, and a front end picks its exception class from the answer, never from the
//! text.

/// What kind of failure stopped a fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FailureCategory {
    /// An outer smoothing search or an inner coefficient solve ended without its certificate of
    /// convergence.
    Convergence,
    /// Startup validation refused every seed, so no outer solver started.
    StartupSeeds,
    /// A result or an intermediate state broke the engine's own consistency rules: a defect of the
    /// engine, not of the data.
    Invariant,
    /// The configuration, the data or the problem's size was refused.
    Input,
    /// A factorization, an eigendecomposition or a root solve failed, or `f64` cannot represent a
    /// row quantity.
    Numerical,
    /// An integration did not reach its tolerance.
    Integration,
    /// The failure arrived as text, so its kind is unknown.
    Unclassified,
}

impl FailureCategory {
    /// The label a front end shows as the failure's `category`.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Convergence => "convergence",
            Self::StartupSeeds => "startup_seeds",
            Self::Invariant => "invariant",
            Self::Input => "input",
            Self::Numerical => "numerical",
            Self::Integration => "integration",
            Self::Unclassified => "unclassified",
        }
    }

    /// The category shown to the user. Every numerical way to stop short of an estimate is a
    /// convergence failure, and so is `Unclassified`, of which only that much is known.
    #[must_use]
    pub const fn error_category(self) -> crate::ErrorCategory {
        use crate::ErrorCategory;
        match self {
            Self::Convergence
            | Self::StartupSeeds
            | Self::Numerical
            | Self::Integration
            | Self::Unclassified => ErrorCategory::Convergence,
            Self::Input => ErrorCategory::Data,
            Self::Invariant => ErrorCategory::Internal,
        }
    }
}

impl std::fmt::Display for FailureCategory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}
