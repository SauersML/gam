//! Turning an operator into a dense matrix, under the memory policy.

use super::MatrixError;
use super::operator::DenseDesignOperator;
use gam_runtime::resource::{
    MaterializationPolicy, MatrixMaterializationError, MemoryGovernor, MemoryReservation,
    ResourcePolicy, dense_f64_bytes, rows_for_target_bytes,
};
use ndarray::{Array2, s};

/// Dense-materialization row-chunk working-set target. The same quantity as
/// the library row-chunk target, imported rather than transcribed (#2704).
pub(super) const CHUNKED_DENSE_MATERIALIZATION_BYTES: usize =
    gam_runtime::resource::LIBRARY_ROW_CHUNK_TARGET_BYTES;

#[inline]
pub(super) fn dense_materialization_chunk_rows(nrows: usize, ncols: usize) -> usize {
    rows_for_target_bytes(CHUNKED_DENSE_MATERIALIZATION_BYTES, ncols)
        .max(1)
        .min(nrows.max(1))
}

pub(super) fn dense_operator_to_dense_by_chunks<O: DenseDesignOperator + ?Sized>(
    op: &O,
) -> Result<Array2<f64>, MatrixMaterializationError> {
    let n = op.nrows();
    let p = op.ncols();
    let chunk_rows = dense_materialization_chunk_rows(n, p);
    let mut out = Array2::<f64>::zeros((n, p));
    for start in (0..n).step_by(chunk_rows) {
        let end = (start + chunk_rows).min(n);
        let slice = out.slice_mut(s![start..end, ..]);
        op.row_chunk_into(start..end, slice)?;
    }
    Ok(out)
}

/// Every row of `design`, beside the ledger charge for the copy. The charge is taken before the
/// allocation, so copies that would each fit cannot exceed the budget together. It is to live as
/// long as the copy; an owned matrix that is handed out can only be charged while it is written.
pub(super) fn charged_dense<O: DenseDesignOperator + ?Sized>(
    design: &O,
    context: &str,
) -> Result<(MemoryReservation, Array2<f64>), String> {
    let charge = charge_dense(design.nrows(), design.ncols(), context)?;
    let dense = dense_operator_to_dense_by_chunks(design)
        .map_err(|error| format!("{context}: the rows of a design cannot be formed: {error}"))?;
    Ok((charge, dense))
}

pub(super) fn charge_dense(n: usize, p: usize, context: &str) -> Result<MemoryReservation, String> {
    MemoryGovernor::global()
        .try_reserve_dense_f64(n, p, context)
        .map_err(|error| refusal(n, p, context, &error.to_string()))
}

fn refusal(n: usize, p: usize, context: &str, reason: &str) -> String {
    let reason = format!("{context}: refusing to densify {n}x{p} design: {reason}");
    MatrixError::DensificationRefused { reason }.into()
}

/// Refuses a dense copy that the caller's policy, or the one `design` was built under, forbids.
///
/// A refusal by size names both numbers, in exact bytes. A limit near zero is not a large design:
/// the governor fails closed when it cannot read the memory limit of its environment, and that is
/// mended at the probe (gam#2684).
pub(super) fn allow_dense<O: DenseDesignOperator + ?Sized>(
    design: &O,
    policy: &ResourcePolicy,
    context: &str,
) -> Result<(), String> {
    let (n, p) = (design.nrows(), design.ncols());
    let bytes = dense_f64_bytes(n, p).unwrap_or(usize::MAX);
    for policy in [Some(policy.material_policy()), design.materialization_policy()].into_iter().flatten() {
        if !policy.allow_operator_materialization {
            return Err(refusal(n, p, context, "its policy requires that it is streamed"));
        }
        let limit = policy.max_single_dense_bytes;
        if bytes > limit {
            let reason = format!(
                "its {bytes} bytes exceed the limit of {limit} bytes for one matrix (a limit near \
                 zero means that no memory budget could be measured)"
            );
            return Err(refusal(n, p, context, &reason));
        }
    }
    Ok(())
}

/// The dense copy that a caller without a `Result` has committed to.
pub(super) fn required<T>(dense: Result<T, String>) -> T {
    // SAFETY: an accessor that returns a dense matrix is only called where one is allowed.
    dense.unwrap_or_else(|reason| std::panic::panic_any(reason))
}

pub(super) fn merge_operator_materialization_policies(
    left: Option<MaterializationPolicy>,
    right: Option<MaterializationPolicy>,
) -> Option<MaterializationPolicy> {
    match (left, right) {
        (None, policy) | (policy, None) => policy,
        (Some(left), Some(right)) => Some(MaterializationPolicy {
            max_single_dense_bytes: left
                .max_single_dense_bytes
                .min(right.max_single_dense_bytes),
            allow_operator_materialization: left.allow_operator_materialization
                && right.allow_operator_materialization,
        }),
    }
}
