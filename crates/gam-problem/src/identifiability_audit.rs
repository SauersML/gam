//! Results of the cross-block identifiability audit.

/// A column that yields to the columns `reason` names.
#[derive(Debug, Clone)]
pub struct DroppedColumn {
    pub block: String,
    pub column: usize,
    pub reason: String,
}

#[derive(Debug, Clone)]
pub struct IdentifiabilityAudit {
    /// The columns that stay, over all blocks.
    pub rank: usize,
    pub dropped_columns: Vec<DroppedColumn>,
    /// Some redundancy has no owner, so no reduction is the model the caller
    /// asked for and the fit must be refused.
    pub fatal: bool,
    pub summary: String,
}
