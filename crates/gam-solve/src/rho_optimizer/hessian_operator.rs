use super::*;

/// Whether a solver that factors the outer Hessian should densify this
/// operator. The operator's own work model decides: only an operator that
/// already holds its dense Hessian (`Explicit`) is densified, and only when the
/// `k × k` matrix fits the process's single-materialization cap. `BatchedHvp`
/// and `RepeatedHvp` pay Hessian-vector products per column, the work a
/// matrix-free solver exists to avoid, so they stay matrix-free at any `k`.
pub(crate) fn operator_hessian_densifies(op: &dyn HessianOperator) -> bool {
    op.materialization() == HessianMaterialization::Explicit && dense_hessian_fits(op.dim())
}

/// Whether a `k × k` matrix fits the process's single-materialization cap.
pub(crate) fn dense_hessian_fits(k: usize) -> bool {
    k.saturating_mul(k).saturating_mul(size_of::<f64>())
        <= gam_runtime::resource::ResourcePolicy::default_library().max_single_materialization_bytes
}
