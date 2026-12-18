use super::*;


impl<'a> RemlState<'a> {
    /// Block-local penalty logdet derivatives using `CanonicalPenalty`.
    ///
    /// When all penalties are block-disjoint, the eigendecomposition factorizes
    /// per-block at O(block_p³) instead of O(p³). Falls back to the dense path
    /// when blocks overlap.
    pub(super) fn structural_penalty_logdet_derivatives_block_local(
        &self,
        lambdas: &Array1<f64>,
        bundle: &EvalShared,
    ) -> Result<(Array1<f64>, Array2<f64>), EstimationError> {
        let (_, _, _, det1, det2) =
            self.structural_penalty_logdet_value_and_derivatives_block_local(lambdas, bundle)?;
        Ok((det1, det2))
    }

    /// Same as [`structural_penalty_logdet_derivatives_block_local`] but also
    /// returns the pseudo-logdet VALUE, its rounding error and rank from the SAME object the
    /// derivatives are taken on: value and derivative must share one positive
    /// eigenspace, or the gradient differentiates another function (#901).
    pub(super) fn structural_penalty_logdet_value_and_derivatives_block_local(
        &self,
        lambdas: &Array1<f64>,
        bundle: &EvalShared,
    ) -> Result<(f64, f64, usize, Array1<f64>, Array2<f64>), EstimationError> {
        let k_count = self.canonical_penalties.len();
        if k_count == 0 || lambdas.len() != k_count {
            return Ok((
                0.0,
                0.0,
                0,
                Array1::zeros(k_count),
                Array2::zeros((k_count, k_count)),
            ));
        }

        let lambdas_slice = lambdas
            .as_slice()
            .expect("owned Array1 is contiguous, so as_slice always succeeds");

        // ONE factorization per evaluation point (#931): the same object also
        // serves the τ/ψ hyper-coordinate components in hyper.rs, so the
        // ridge and positive-eigenspace threshold of `log|Sλ|₊` are decided
        // exactly once for value, ρ-derivatives, and τ components alike.
        let pld = bundle.penalty_pseudologdet_original(
            &self.canonical_penalties,
            &self.penalty_unit_spectra(),
            lambdas_slice,
            self.p,
        )?;

        // The derivative contraction must read the SAME penalty components the
        // factorization was built from (#2454): `∂log|S̃|₊/∂ρ_k = λ_k tr(S̃⁺S̃_k)`
        // is only the derivative of `pld.value()` when `S̃_k` is the block
        // whose weighted sum `pld` factorized.
        let applied = bundle.applied_canonical_penalties(&self.canonical_penalties)?;
        let value = pld.value();
        let rank = pld.rank();
        let (det1, det2) = pld.rho_derivatives_from_penalties(&applied, lambdas_slice);
        Ok((value, pld.value_error(), rank, det1, det2))
    }

    /// The outer Hessian over `ρ` at `rho`, dense. An evaluation whose gradient the envelope check
    /// suppressed has none, and is an error here.
    pub(crate) fn compute_lamlhessian(&self, rho: &Array1<f64>) -> Result<Array2<f64>, EstimationError> {
        let bundle = self.obtain_outer_eval_bundle(rho)?;
        let mode = super::reml_outer_engine::EvalMode::ValueGradientHessian;
        let result = self.evaluate_unified(rho, &bundle, mode)?;
        result
            .hessian
            .ok_or_else(|| {
                EstimationError::RemlOptimizationFailed(format!(
                    "the evaluation returned no outer rho-Hessian: {:?}",
                    result.hessian_absence
                ))
            })
    }
}
