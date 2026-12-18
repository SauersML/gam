//! gam#3022: the rigid rows' third and fourth tensors are per-row lazy
//! tables shared through the same-β store. Readers that sweep every row
//! concurrently build each row once, and the table's rows are bit-identical to
//! a direct per-row build.

use super::exact_eval_cache::RowTensors;
use super::multistart_member_2359_tests::{member, rigid_fixture};
use super::row_kernel::RigidRows;
use crate::gamlss::channel_rows::RowLoss;
use rayon::prelude::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Sixteen tasks sweep all rows of one cold table in the same order, the way
/// the ψ-axis fan-out reads it. Every row is built exactly once.
#[test]
fn concurrent_row_sweeps_build_each_row_once_3022() {
    let n_rows = 64usize;
    let table = RowTensors::<f64>::new(n_rows);
    let builds: Vec<AtomicUsize> = (0..n_rows).map(|_| AtomicUsize::new(0)).collect();
    let build = |row: usize| -> Result<f64, String> {
        builds[row].fetch_add(1, Ordering::Relaxed);
        // Widen the window in which another sweep reaches this row mid-build.
        std::thread::sleep(std::time::Duration::from_micros(200));
        Ok(row as f64 * 0.5)
    };
    (0..16usize).into_par_iter().for_each(|_| {
        for row in 0..n_rows {
            let value = *table.row(row, || build(row)).expect("row build");
            assert_eq!(value, row as f64 * 0.5);
        }
    });
    let all = table.all_rows(build).expect("all rows");
    assert_eq!(all.len(), n_rows);
    for (row, count) in builds.iter().enumerate() {
        assert_eq!(count.load(Ordering::Relaxed), 1, "row {row} built more than once");
    }
}

/// A failed row build reaches every reader of that row, and only that row.
#[test]
fn a_failed_row_build_reaches_its_readers_3022() {
    let table = RowTensors::<f64>::new(3);
    let build = |row: usize| {
        if row == 1 {
            Err("row 1 is non-finite".to_string())
        } else {
            Ok(1.0)
        }
    };
    assert_eq!(table.all_rows(build).unwrap_err(), "row 1 is non-finite");
    assert_eq!(table.row(1, || Ok(2.0)).unwrap_err(), "row 1 is non-finite");
    assert_eq!(*table.row(0, || Ok(2.0)).unwrap(), 1.0);
    assert!(table.row(3, || Ok(2.0)).is_err());
}

/// Rows built twice at one β read one table, whose rows, and the curvatures along directions
/// that come out of them, are bit-identical to a direct build of each row.
#[test]
fn rigid_tables_match_direct_row_builds_3022() {
    let (family, states) = rigid_fixture();
    let family = member(&family);
    let first = RigidRows::new(&family, &states);
    let second = RigidRows::new(&family, &states);
    let built = first.derivatives(2).expect("tensors of every row").rows;
    assert!(Arc::ptr_eq(&first.third_table(), &second.third_table()));
    assert!(Arc::ptr_eq(&first.fourth_table(), &second.fourth_table()));
    let (u, v) = ([0.7, -1.3], [-0.4, 0.9]);
    assert_eq!(built.len(), family.y.len());
    for (row, tensors) in built.iter().enumerate() {
        let third = second.third(row).expect("direct third");
        let fourth = second.fourth(row).expect("direct fourth");
        assert_eq!(
            tensors.curvature(&[&u]).expect("third contraction"),
            super::gradient_paths::contract_third_full(&third, u[0], u[1]),
            "row {row}"
        );
        assert_eq!(
            tensors.curvature(&[&u, &v]).expect("fourth contraction"),
            super::gradient_paths::contract_fourth_full(&fourth, u[0], u[1], v[0], v[1]),
            "row {row}"
        );
    }
    assert!(second.derivatives(1).expect("thirds").rows[0].curvature(&[&u, &v]).is_err());
}
