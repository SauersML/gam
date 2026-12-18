use super::*;
use crate::pirls::SparsePenalizedSystemStats;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GeometryBackendKind {
    DenseSpectral,
    SparseExactSpd,
}

impl<'a> RemlState<'a> {
    /// Upper-triangle density of the penalized Hessian above which the sparse
    /// exact-SPD backend loses its advantage and we fall back to dense: once
    /// >10% of entries are nonzero, sparse factorization fill-in and bookkeeping
    /// cost more than a dense Cholesky of the same dimension.
    pub(crate) const SPARSE_HESSIAN_MAX_DENSITY: f64 = 0.10;

    pub(super) fn select_reml_geometry(
        &self,
        rho: &Array1<f64>,
    ) -> Result<SparseRemlDecision, EstimationError> {
        let lambdas =
            Array1::from_vec(gam_problem::checked_exp_log_strengths(rho.iter().copied())?);
        let p = self.p;
        let has_dense_constraints = self.linear_constraints.is_some();
        let x_sparse = self.x.as_sparse();
        let nnz_x = x_sparse.map(|s| s.val().len());
        let dense_backend =
            |reason: &'static str,
             nnz_h_upper_est: Option<usize>,
             density_h_upper_est: Option<f64>| SparseRemlDecision {
                geometry: RemlGeometry::DenseSpectral,
                reason,
                p,
                nnz_x,
                nnz_h_upper_est,
                density_h_upper_est,
            };

        if self.config.firth_bias_reduction {
            // The Jeffreys curvature `H_φ` of the inner solve is a dense `p × p`
            // matrix, so a sparse factorization has nothing to gain.
            return Ok(dense_backend("firth_bias_reduction_active", None, None));
        }
        if self.link_has_shape() {
            // Its shape coordinates move every row, so their drifts are dense `p × p` matrices.
            return Ok(dense_backend("learned_link", None, None));
        }
        if has_dense_constraints {
            return Ok(dense_backend("constraints_present", None, None));
        }
        let Some(x_sparse) = x_sparse else {
            return Ok(dense_backend("design_not_sparse", None, None));
        };
        let block_count = self.sparse_penalty_block_count;

        let mut s_lambda = Array2::<f64>::zeros((self.p, self.p));
        for (k, cp) in self.canonical_penalties.iter().enumerate() {
            if k < lambdas.len() && lambdas[k] != 0.0 {
                cp.accumulate_weighted(&mut s_lambda, lambdas[k]);
            }
        }
        let stats = SparsePenalizedSystemStats::new(x_sparse, &s_lambda);
        Ok(if stats.density < Self::SPARSE_HESSIAN_MAX_DENSITY && block_count > 0 {
            SparseRemlDecision {
                geometry: RemlGeometry::SparseExactSpd,
                reason: "sparse_exact_spd",
                p,
                nnz_x,
                nnz_h_upper_est: Some(stats.nnz_h),
                density_h_upper_est: Some(stats.density),
            }
        } else {
            dense_backend(
                "penalized_hessian_too_dense",
                Some(stats.nnz_h),
                Some(stats.density),
            )
        })
    }
}
