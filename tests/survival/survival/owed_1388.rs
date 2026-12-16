//! Under-determined survival marginal-slope joints canonicalize (#1388).
//!
//! Once every categorical level becomes its own column, a small survival data set
//! has more joint columns than rows (`cirrhosis_survival`, `heart_failure_survival`).
//! The canonicalizer must accept that, keep the time block that owns its geometry,
//! and stay within a small stack however many levels there are.

use std::sync::Arc;

use gam::families::custom_family::{AdditiveBlockJacobian, ParameterBlockSpec};
use gam::identifiability::canonical::canonicalize_for_identifiability_with_operating_scalars;
use gam::linalg::matrix::{DenseDesignMatrix, DesignMatrix};
use ndarray::{Array1, Array2};

/// Number of survival output channels (η_entry, η_exit, ∂η) — routes the
/// canonicaliser through the channel-aware survival/marginal-slope path.
const K: usize = 3;

/// Ordinary bases: no block in these fixtures carries a coordinate-local cone,
/// so every coefficient coordinate is free to be reparameterised (#2748).
fn spanning_coordinates(
    specs: &[gam::families::custom_family::ParameterBlockSpec],
) -> Vec<gam::families::custom_family::CoefficientCoordinate> {
    vec![gam::families::custom_family::CoefficientCoordinate::Spanning; specs.len()]
}

fn channel_spec(
    name: &str,
    design: Array2<f64>,
    own_channel: usize,
    priority: u8,
) -> ParameterBlockSpec {
    let n = design.nrows();
    let cb = Arc::new(AdditiveBlockJacobian {
        design: Arc::new(design.clone()),
        own_output: own_channel,
        n_family_outputs: K,
    });
    ParameterBlockSpec {
        name: name.to_string(),
        design: DesignMatrix::Dense(DenseDesignMatrix::from(design)),
        offset: Array1::<f64>::zeros(n),
        gauge_priority: priority,
        jacobian_callback: Some(cb),
        ..ParameterBlockSpec::defaults()
    }
}

/// Build the under-determined `p_joint > n` survival-marginal-slope-style joint:
/// a geometry-owning `time` block (highest priority, `stacked_design` intact)
/// plus a `threshold` block whose `n_levels` one-hot categorical columns push
/// the total column count above `n` — exactly the cirrhosis/heart_failure regime
/// once every level becomes its own column.
fn build_underdetermined_specs(n: usize, n_levels: usize) -> Vec<ParameterBlockSpec> {
    let x: Vec<f64> = (0..n).map(|i| i as f64 / (n as f64 - 1.0)).collect();

    // time_transform: owns geometry via a 3·n-row [entry; exit; deriv] stack.
    let mut time_exit = Array2::<f64>::zeros((n, 2));
    let mut time_stacked = Array2::<f64>::zeros((3 * n, 2));
    for i in 0..n {
        time_exit[[i, 0]] = 1.0;
        time_exit[[i, 1]] = x[i];
        time_stacked[[i, 0]] = 1.0;
        time_stacked[[i, 1]] = 0.5 * x[i];
        time_stacked[[n + i, 0]] = 1.0;
        time_stacked[[n + i, 1]] = x[i];
        time_stacked[[2 * n + i, 0]] = 0.0;
        time_stacked[[2 * n + i, 1]] = 1.0;
    }
    let mut t_spec = channel_spec("time_transform", time_exit, 1, 200);
    t_spec.stacked_design = Some(DesignMatrix::Dense(DenseDesignMatrix::from(time_stacked)));
    t_spec.stacked_offset = Some(Array1::<f64>::zeros(3 * n));

    // threshold: intercept + one-hot expansion over `n_levels` categories. Sized
    // so 2 (time) + (1 + n_levels) (threshold) > n → under-determined joint.
    let p_th = 1 + n_levels;
    let mut threshold = Array2::<f64>::zeros((n, p_th));
    for i in 0..n {
        threshold[[i, 0]] = 1.0; // intercept (aliased with the time constant)
        let lvl = i % n_levels;
        threshold[[i, 1 + lvl]] = 1.0; // one-hot level membership
    }
    let th_spec = channel_spec("threshold", threshold, 0, 150);

    vec![t_spec, th_spec]
}

/// Canonicalize on a worker whose stack a recursion over columns would overflow.
fn assert_underdetermined_joint_canonicalizes(n: usize, n_levels: usize, stack_bytes: usize) {
    let specs = build_underdetermined_specs(n, n_levels);
    let p_joint: usize = specs.iter().map(|s| s.design.ncols()).sum();
    assert!(
        p_joint > n,
        "fixture must be UNDER-DETERMINED to exercise the #1388 regime: \
         got p_joint={p_joint} <= n={n}",
    );

    let worker = std::thread::Builder::new()
        .name("owed-1388-canon".to_string())
        .stack_size(stack_bytes)
        .spawn(move || {
            canonicalize_for_identifiability_with_operating_scalars(
                &specs,
                &spanning_coordinates(&specs),
                None,
                &[],
            )
        })
        .expect("spawn bounded-stack canonicalisation worker");

    let result = worker
        .join()
        .expect("canonicalisation worker must NOT panic / overflow its stack (#1388 overflow)");

    let canon = match result {
        Ok(c) => c,
        Err(e) => panic!(
            "under-determined (p_joint={p_joint} > n={n}) survival marginal-slope joint \
             must canonicalise: {e:?}",
        ),
    };

    // The geometry-owning time block must survive at raw width with its stacked
    // operator intact (its constant is the gauge-owned baseline).
    let time = canon
        .reduced_specs
        .iter()
        .find(|s| s.name == "time_transform")
        .expect("time_transform survives canonicalisation");
    assert_eq!(
        time.design.ncols(),
        2,
        "geometry-owning time block keeps both raw columns",
    );
    assert!(
        time.stacked_design.is_some(),
        "geometry-owning time block keeps its stacked eta operator",
    );

    let p_reduced: usize = canon.reduced_specs.iter().map(|s| s.design.ncols()).sum();
    assert!(
        p_reduced <= p_joint,
        "reduced width {p_reduced} must not exceed raw width {p_joint}",
    );
    assert!(
        !canon.audit.fatal,
        "under-determined penalty-identifiable joint must not hard-halt; audit: {}",
        canon.audit.summary,
    );
}

#[test]
fn owed_1388_underdetermined_survival_marginal_slope_canonicalizes_on_bounded_stack() {
    // p_joint = 2 + (1 + 24) = 27 > n = 20 → under-determined, the #1388 regime.
    assert_underdetermined_joint_canonicalizes(20, 24, 1 << 20);
}

#[test]
fn owed_1388_rank53_class_underdetermined_joint_canonicalizes_on_bounded_stack() {
    assert_underdetermined_joint_canonicalizes(40, 60, 1 << 20);
}

/// A single-output joint with 16 columns on 8 points. The wide block yields the
/// intercept it shares with the anchor, and what is left still exceeds the rows.
#[test]
fn owed_1388_flat_underdetermined_joint_canonicalizes_min_target() {
    let n = 8usize;
    let w = 14usize; // wide block carries 1 (alias intercept) + W extra columns
    let x: Vec<f64> = (0..n).map(|i| i as f64 / (n as f64 - 1.0)).collect();

    // anchor: intercept only, highest priority.
    let mut anchor_d = Array2::<f64>::zeros((n, 1));
    for i in 0..n {
        anchor_d[[i, 0]] = 1.0;
    }
    let mut anchor = ParameterBlockSpec::defaults();
    anchor.name = "anchor".to_string();
    anchor.design = DesignMatrix::Dense(DenseDesignMatrix::from(anchor_d));
    anchor.offset = Array1::<f64>::zeros(n);
    anchor.gauge_priority = 200;

    // wide: col 0 = intercept (aliases anchor), cols 1..=W = monomial powers of x
    // (only n of which can be independent), lowest priority so the audit demotes
    // ITS aliased intercept.
    let p_wide = 1 + w;
    let mut wide_d = Array2::<f64>::zeros((n, p_wide));
    for i in 0..n {
        wide_d[[i, 0]] = 1.0; // aliased intercept
        let mut pw = 1.0;
        for j in 1..p_wide {
            pw *= x[i];
            wide_d[[i, j]] = pw;
        }
    }
    let mut wide = ParameterBlockSpec::defaults();
    wide.name = "wide".to_string();
    wide.design = DesignMatrix::Dense(DenseDesignMatrix::from(wide_d));
    wide.offset = Array1::<f64>::zeros(n);
    wide.gauge_priority = 100;

    let specs = vec![anchor, wide];
    let p_joint: usize = specs.iter().map(|s| s.design.ncols()).sum();
    assert!(
        p_joint > n,
        "flat fixture must be under-determined: p_joint={p_joint} <= n={n}",
    );

    let canon = match canonicalize_for_identifiability_with_operating_scalars(
        &specs,
        &spanning_coordinates(&specs),
        None,
        &[],
    ) {
        Ok(c) => c,
        Err(e) => panic!(
            "under-determined flat joint (p_joint={p_joint} > n={n}) must canonicalise; \
             {e:?}",
        ),
    };
    let p_reduced: usize = canon.reduced_specs.iter().map(|s| s.design.ncols()).sum();
    assert!(
        p_reduced <= p_joint,
        "reduced width {p_reduced} must not exceed raw width {p_joint}",
    );
}
