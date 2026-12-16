//! The identifiability verdict at one operating point against the pilot's.

use gam::identifiability::audit::{
    IdentifiabilityAudit, audit_identifiability, audit_verdict_drift,
};
use ndarray::Array2;
use gam_problem::test_support::spec_from_dense;

/// Build a minimal audit result with a given set of dropped columns.
fn fake_audit(effective_dims: &[usize], original_dims: &[usize]) -> IdentifiabilityAudit {
    use gam::identifiability::audit::{BlockIdentity, DroppedColumn};
    let blocks: Vec<BlockIdentity> = original_dims
        .iter()
        .zip(effective_dims.iter())
        .enumerate()
        .map(|(i, (&orig, &eff))| BlockIdentity {
            block_name: format!("block_{i}"),
            original_dim: orig,
            effective_dim: eff,
            design_range_rank: eff,
            // Populated only for within-block rank deficiency; these fake
            // audit blocks are full-rank by construction.
            singular_spectrum: String::new(),
        })
        .collect();
    // Pilot drops: any column where effective < original.
    let dropped_columns: Vec<DroppedColumn> = original_dims
        .iter()
        .zip(effective_dims.iter())
        .enumerate()
        .flat_map(|(bi, (&orig, &eff))| {
            (eff..orig).map(move |col| DroppedColumn {
                block: format!("block_{bi}"),
                column: col,
                reason: "test".to_string(),
            })
        })
        .collect();
    IdentifiabilityAudit {
        blocks,
        aliased_pairs: Vec::new(),
        dropped_columns,
        fatal: false,
        summary: "test audit".to_string(),
    }
}

/// Two identical columns against a pilot that counted both: the audit drops one.
#[test]
fn audit_drift_detection_fires_when_rank_changes() {
    let n: usize = 32;

    // Two identical single-column blocks → the flat audit at current β
    // drops one of them (joint rank = 1, not 2).
    let col: Vec<f64> = (0..n).map(|i| (i as f64) + 1.0).collect();
    let design = Array2::from_shape_vec((n, 1), col).unwrap();

    let specs = vec![
        spec_from_dense("block_a", design.clone()),
        spec_from_dense("block_b", design.clone()),
    ];

    // Pilot audit says rank 2 (no drops — this is the "before" state).
    let pilot_audit = fake_audit(&[1, 1], &[1, 1]);
    let current = audit_identifiability(&specs).expect("current-state audit must succeed");
    let summary = audit_verdict_drift(&pilot_audit, &current);
    assert_eq!(summary.pilot_rank, 2, "pilot_rank should be 2");
    assert!(
        summary.current_rank < 2,
        "current_rank should be < 2 (got {}); the re-audit at current β should find the alias",
        summary.current_rank,
    );
}

/// Independent columns the pilot also counted: no drop and no recovery.
#[test]
fn audit_drift_silent_when_rank_stable() {
    let n: usize = 16;

    // Two linearly independent single-column blocks.
    let col_a: Vec<f64> = (0..n).map(|i| (i as f64) + 1.0).collect();
    let col_b: Vec<f64> = (0..n).map(|i| ((i + 1) as f64).sin()).collect();
    let design_a = Array2::from_shape_vec((n, 1), col_a).unwrap();
    let design_b = Array2::from_shape_vec((n, 1), col_b).unwrap();

    let specs = vec![
        spec_from_dense("block_a", design_a),
        spec_from_dense("block_b", design_b),
    ];

    // Pilot audit: rank 2/2, no drops.
    let pilot_audit = fake_audit(&[1, 1], &[1, 1]);
    let current = audit_identifiability(&specs).expect("current-state audit must succeed");
    let summary = audit_verdict_drift(&pilot_audit, &current);
    assert_eq!(
        summary.pilot_rank, summary.current_rank,
        "pilot_rank and current_rank should be equal when rank is stable \
         (pilot={} current={})",
        summary.pilot_rank, summary.current_rank,
    );
    assert!(
        summary.newly_dropped.is_empty(),
        "no newly dropped columns expected when rank is stable"
    );
    assert!(
        summary.recovered.is_empty(),
        "no recovered columns expected when rank is stable"
    );
}
