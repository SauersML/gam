//! Pure-data identifiability-audit result types.
//!
//! These structs are the family-facing results of the pre-fit cross-block
//! identifiability audit and the MAP-uniqueness check. They carry only plain
//! data (`Vec`/`String`/`f64`/`bool`/`usize`) with no `faer`/`ndarray`/solver
//! dependency, so they live in `gam-problem` (below the monolith) where the
//! `CustomFamilyError` cone and other low-level consumers can name them. The
//! compute code that BUILDS these audits stays in the monolith
//! (`crate::identifiability::audit`) and constructs them through these public
//! fields.

/// Per-block accounting record. `original_dim` is the spec's column
/// count at audit entry. `effective_dim` is what remains after the audit drops aliased columns. Equal values
/// mean the block carried no redundant directions w.r.t. earlier
/// blocks.
#[derive(Debug, Clone)]
pub struct BlockIdentity {
    pub block_name: String,
    pub original_dim: usize,
    pub effective_dim: usize,
    /// Numerical rank of the block's column space at the n training
    /// rows, computed by penalty-aware column-pivoted RRQR on `[J; S]`
    /// (so penalty-covered design-null directions count as identified).
    /// Equal to `original_dim` for any well-posed block; smaller values
    /// flag a within-block rank deficiency that escaped within-smooth
    /// nullspace absorption.
    pub design_range_rank: usize,
    /// Comma-joined descending singular values (√eig of the ranked Gram) of the
    /// matrix whose rank produced `design_range_rank`, populated ONLY when the
    /// block is within-block rank-deficient (`design_range_rank < original_dim`);
    /// empty otherwise. Surfaced in the intra-block-deficiency refusal so a
    /// `range_rank ≪ dim` verdict names the real geometry (a one-dominant-value
    /// spectrum = numerical rank collapse, e.g. an extreme per-row channel
    /// weight; a genuinely low-rank design has several near-zero values).
    pub singular_spectrum: String,
}

/// A pair `(block_a.column → block_b.column)` whose normalised
/// inner product exceeds the alias-overlap reporting threshold.
/// Reported once per audited pair, in block-order (`block_a` index
/// strictly less than `block_b` index in the spec list, so the
/// "earlier block carries the image" attribution is well-defined).
#[derive(Debug, Clone)]
pub struct AliasedPair {
    pub block_a: String,
    pub block_b: String,
    pub direction_a: usize,
    pub direction_b: usize,
    /// `|aᵀb| / (‖a‖·‖b‖)`. Always in `[0, 1]`. Values at or near 1.0
    /// indicate near-perfect collinearity; values in `(threshold, 1.0)`
    /// indicate partial overlap that the column-pivoted QR will still
    /// preserve (only fully redundant directions get pivoted out).
    pub overlap: f64,
}

#[derive(Debug, Clone)]
pub struct DroppedColumn {
    pub block: String,
    pub column: usize,
    pub reason: String,
}

/// The joint-rank decision an audit took, kept with the margin that makes it
/// transportable (#2337 §8 Thm 8.3).
///
/// An identifiability audit ranks the design at ONE operating point, but the
/// fit then moves that point. A bare rank cannot say whether it still holds
/// after the move; a rank plus its certified gap can, because the gap converts
/// into a radius (`gam_linalg::decision::rank_transport_radius`) inside which
/// no operator perturbation can change the decision. Recorded here so a later
/// audit can price its own excursion against the earlier one's margin instead
/// of comparing two bare integers.
/// Held as the raw ingredients of the decision rather than a decision object,
/// so this stays plain data per the module contract AND so there is one source
/// of truth: a consumer re-derives the verdict with
/// `gam_linalg::decision::certified_rank(&spectrum, tol, gap)` instead of
/// trusting a stored copy that could drift from the spectrum beside it.
#[derive(Debug, Clone)]
pub struct JointRankCertificate {
    /// The equilibrated penalty-augmented joint spectrum, descending. Two
    /// spectra of the same operator family give a Weyl LOWER bound on the
    /// operator excursion between their operating points
    /// (`gam_linalg::decision::spectral_excursion_lower_bound`) — enough to
    /// prove an earlier certificate VOID, never enough to prove it carries.
    pub spectrum: Vec<f64>,
    /// Tolerance the decision was posed at.
    pub tol: f64,
    /// Multiplicative half-gap the decision was posed with.
    pub gap: f64,
}

#[derive(Debug, Clone)]
pub struct IdentifiabilityAudit {
    pub blocks: Vec<BlockIdentity>,
    pub aliased_pairs: Vec<AliasedPair>,
    pub dropped_columns: Vec<DroppedColumn>,
    /// `true` when at least one dropped column's attribution to an
    /// earlier block is ambiguous (overlap distributed across multiple
    /// earlier blocks above tolerance) or the drop would silently
    /// change model semantics. Callers must refuse the fit in that
    /// case rather than silently proceed with a different model.
    pub fatal: bool,
    pub summary: String,
    /// The transportable joint-rank certificate, when this audit path took a
    /// two-sided decision it could certify. `None` on the paths that return
    /// early (empty design, structural refusal) — an honest "no certificate
    /// here" rather than a default that would read as a wide margin.
    pub joint_rank_certificate: Option<JointRankCertificate>,
}

/// Error produced when the MAP uniqueness condition
/// `ker(J^T W J) ∩ ker(S) = {0}` is violated.
///
/// A null direction `n` of `J^T W J` with `n^T S n = 0` means the posterior
/// is flat along `n`: no likelihood curvature AND no penalty curvature,
/// so the MAP estimate is non-unique.  The error names the offending
/// direction and the dominant block (the block whose columns have the
/// largest component in `n`) so the caller can trace which smooth term
/// contributed the unpenalised null direction.
#[derive(Debug, Clone)]
pub struct MapUniquenessError {
    /// Human-readable description of the failure, including the dominant block.
    pub message: String,
    /// Name of the block whose columns dominate the null direction.
    pub dominant_block: String,
    /// Index of the null direction (0-based among directions below tolerance).
    pub null_direction_index: usize,
    /// `n^T S n` for the offending null direction (≈ 0.0).
    pub penalty_quadratic_form: f64,
}

impl std::fmt::Display for MapUniquenessError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── MapUniquenessError ────────────────────────────────────────────────────

    #[test]
    fn map_uniqueness_error_display_uses_message_field() {
        let err = MapUniquenessError {
            message: "null direction in block_x".to_string(),
            dominant_block: "block_x".to_string(),
            null_direction_index: 2,
            penalty_quadratic_form: 1e-18,
        };
        assert_eq!(err.to_string(), "null direction in block_x");
    }

    #[test]
    fn map_uniqueness_error_fields_accessible() {
        let err = MapUniquenessError {
            message: "msg".to_string(),
            dominant_block: "blk".to_string(),
            null_direction_index: 5,
            penalty_quadratic_form: 0.0,
        };
        assert_eq!(err.dominant_block, "blk");
        assert_eq!(err.null_direction_index, 5);
        assert_eq!(err.penalty_quadratic_form, 0.0);
    }

    // ── IdentifiabilityAudit ──────────────────────────────────────────────────

    #[test]
    fn identifiability_audit_fatal_field_readable() {
        let audit = IdentifiabilityAudit {
            blocks: vec![],
            aliased_pairs: vec![],
            dropped_columns: vec![],
            fatal: true,
            summary: "summary text".to_string(),
            joint_rank_certificate: None,
        };
        assert!(audit.fatal);
        assert_eq!(audit.summary, "summary text");
    }

    #[test]
    fn block_identity_fields_accessible() {
        let bi = BlockIdentity {
            block_name: "smooth_1".to_string(),
            original_dim: 5,
            effective_dim: 4,
            design_range_rank: 4,
            singular_spectrum: String::new(),
        };
        assert_eq!(bi.block_name, "smooth_1");
        assert_eq!(bi.original_dim, 5);
        assert_eq!(bi.effective_dim, 4);
    }

    #[test]
    fn aliased_pair_overlap_in_range() {
        let pair = AliasedPair {
            block_a: "a".to_string(),
            block_b: "b".to_string(),
            direction_a: 0,
            direction_b: 1,
            overlap: 0.95,
        };
        assert!(pair.overlap >= 0.0 && pair.overlap <= 1.0);
        assert_eq!(pair.block_a, "a");
    }
}
