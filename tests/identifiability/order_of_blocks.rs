//! The audit takes a column that several blocks share out of the blocks of lower priority,
//! in whatever order the blocks come.

use gam::families::custom_family::{
    AdditiveBlockJacobian, CoefficientCoordinate, ParameterBlockSpec,
};
use gam::identifiability::audit::audit_identifiability;
use gam::identifiability::canonical::canonicalize_for_identifiability_with_operating_scalars;
use gam::linalg::matrix::{DenseDesignMatrix, DesignMatrix};
use ndarray::{Array1, Array2};
use std::f64::consts::TAU;
use std::sync::Arc;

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
        gauge_priority,
        ..ParameterBlockSpec::defaults()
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
        assert_eq!(audit.rank, 7, "{}", audit.summary);
    }
}

#[test]
fn blocks_of_one_priority_cannot_share_a_column() {
    let blocks = [("a", 1), ("b", 2), ("c", 3)].map(|(name, wave)| block(name, wave, 100));
    let audit = audit_identifiability(&blocks).expect("the audit");
    assert!(audit.fatal, "{}", audit.summary);
}

/// With a column for each level of a factor, a small table has fewer rows than its survival model
/// has columns. The block of the time holds its rows at entry, at exit and of the slope, so it has
/// to keep both of its columns (#1388).
#[test]
fn a_factor_with_more_levels_than_rows_leaves_the_block_of_the_time_whole_1388() {
    for (rows, levels) in [(20, 24), (40, 60)] {
        let at = |i: usize| i as f64 / (rows - 1) as f64;
        let time = Array2::from_shape_fn((rows, 2), |(i, j)| [1.0, at(i)][j]);
        let places = Array2::from_shape_fn((rows, 1 + levels), |(i, j)| {
            f64::from(j == 0 || j == 1 + i % levels)
        });
        let parts = [("time", time, 1, 200), ("places", places, 0, 150)];
        let mut blocks = parts.map(|(name, design, own_output, gauge_priority)| {
            let jacobian = AdditiveBlockJacobian {
                design: Arc::new(design.clone()),
                own_output,
                n_family_outputs: 3,
            };
            ParameterBlockSpec {
                name: name.to_string(),
                design: DesignMatrix::Dense(DenseDesignMatrix::from(design)),
                offset: Array1::zeros(rows),
                gauge_priority,
                jacobian_callback: Some(Arc::new(jacobian)),
                ..ParameterBlockSpec::defaults()
            }
        });
        let stacked = Array2::from_shape_fn((3 * rows, 2), |(i, j)| match i / rows {
            0 => [1.0, 0.5 * at(i % rows)][j],
            1 => [1.0, at(i % rows)][j],
            _ => [0.0, 1.0][j],
        });
        blocks[0].stacked_design = Some(DesignMatrix::Dense(DenseDesignMatrix::from(stacked)));
        blocks[0].stacked_offset = Some(Array1::zeros(3 * rows));
        let free = vec![CoefficientCoordinate::Spanning; 2];
        let found =
            canonicalize_for_identifiability_with_operating_scalars(&blocks, &free, None, &[])
                .expect("the reduced blocks");
        assert!(!found.audit.fatal, "{}", found.audit.summary);
        let time = found.reduced_specs.iter().find(|block| block.name == "time");
        let time = time.expect("the block of the time");
        assert!(time.design.ncols() == 2 && time.stacked_design.is_some(), "{rows} rows");
    }
}
