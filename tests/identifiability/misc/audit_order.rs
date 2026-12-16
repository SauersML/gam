//! The audit takes a column that several blocks share out of the blocks of lower priority,
//! in whatever order the blocks come.

use gam::families::custom_family::ParameterBlockSpec;
use gam::identifiability::audit::audit_identifiability;
use gam::linalg::matrix::{DenseDesignMatrix, DesignMatrix};
use ndarray::{Array1, Array2};
use std::f64::consts::TAU;

/// An intercept and two waves. Different frequencies are orthogonal.
fn block(name: &str, frequency: usize, gauge_priority: u8) -> ParameterBlockSpec {
    let design = Array2::from_shape_fn((80, 3), |(i, j)| {
        let angle = TAU * (frequency * i) as f64 / 80.0;
        [1.0, angle.sin(), angle.cos()][j]
    });
    ParameterBlockSpec {
        name: name.to_string(),
        design: DesignMatrix::Dense(DenseDesignMatrix::from(design)),
        offset: Array1::zeros(80),
        penalties: Vec::new(),
        nullspace_dims: Vec::new(),
        initial_log_lambdas: Array1::zeros(0),
        initial_beta: None,
        gauge_priority,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    }
}

#[test]
fn a_shared_intercept_stays_in_the_block_of_highest_priority() {
    let [high, mid, low] = [("high", 1, 200), ("mid", 2, 150), ("low", 3, 80)];
    for order in [[high, mid, low], [low, high, mid]] {
        let blocks = order.map(|(name, frequency, priority)| block(name, frequency, priority));
        let audit = audit_identifiability(&blocks).expect("the audit");
        assert!(!audit.fatal, "{}", audit.summary);
        let mut losers: Vec<&str> = audit.dropped_columns.iter().map(|d| &*d.block).collect();
        losers.sort_unstable();
        assert_eq!(losers, ["low", "mid"], "{}", audit.summary);
        let rank: usize = audit.blocks.iter().map(|b| b.effective_dim).sum();
        assert_eq!(rank, 7, "{}", audit.summary);
    }
}

#[test]
fn blocks_of_one_priority_cannot_share_a_column() {
    let blocks = [("a", 1), ("b", 2), ("c", 3)].map(|(name, wave)| block(name, wave, 100));
    let audit = audit_identifiability(&blocks).expect("the audit");
    assert!(audit.fatal, "{}", audit.summary);
}
