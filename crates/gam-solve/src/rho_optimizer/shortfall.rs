//! What a criterion value lacks, for comparing the values of two searches.
//!
//! A criterion with a pseudo-log-determinant leaves out the directions its rank rule
//! drops, so its value lacks `½·ln σ` for each eigenvalue `σ` dropped. Along one search
//! that is the search's own function. Two searches that end on different ranks priced two
//! functions, and only their values with the shortfall added can be compared.

/// How much a criterion value lacks, and a bound on the error of that amount.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CriterionShortfall {
    pub amount: f64,
    pub error: f64,
}

impl CriterionShortfall {
    /// Of a value that left nothing out.
    pub const NONE: Self = Self { amount: 0.0, error: 0.0 };
}

/// The state a multistart's seed leaves behind.
pub trait SeedState {
    /// What the criterion value this seed's search saw at `rho` lacks, or `None` when
    /// that cannot be said.
    fn shortfall_at(&self, rho: &[f64]) -> Option<CriterionShortfall>;
}
