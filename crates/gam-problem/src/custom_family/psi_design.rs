//! The ψ (hyperparameter) design-derivative operators: the
//! `CustomFamilyPsiDerivativeOperator` trait and every concrete operator
//! (implicit / embedded-implicit / zero / embedded-dense / rowwise-Kronecker),
//! the ψ design/second-design actions and linear-map refs, the joint ψ operator,
//! and the exact-Newton joint-ψ term carriers + workspace traits.

use crate::custom_family::family_trait::{
    ExactNewtonJointGradientEvaluation, GradientAccumulation,
};
use crate::{CustomFamilyError, DenseMatrixHyperOperator, EvalMode, HyperOperator};
use ndarray::{Array1, Array2};
use std::sync::Arc;

// The neutral ψ-derivative carriers and operator traits live in
// `gam-problem`. Only the trait that couples to the `CustomFamily` evaluation
// carrier (`ExactNewtonJointHessianWorkspace`) stays local below.
pub use crate::{
    CustomFamilyBlockPsiDerivative, CustomFamilyHyperAxis, CustomFamilyHyperLayout,
    CustomFamilyPsiDerivativeOperator, JointHessianSourcePreference,
    MaterializablePsiDerivativeOperator, MaterializationIntent, SharedCustomFamilyHyperLayout,
};

/// Family-owned exact coefficient-Hessian workspace for joint Newton fitting.
///
/// Implementations may expose dense matrices, matrix-free products, or both.
/// `Ok(None)` means a representation is unavailable; `Err` reports failure to
/// evaluate the family at the workspace's current coefficient state.
pub trait ExactNewtonJointHessianWorkspace: Send + Sync {
    /// Pre-build any per-row jet caches the workspace will hand to the
    /// outer-eval directional-derivative path. Called once when the
    /// `compute_dh` / `compute_d2h` closures are wired up at top-level
    /// rayon, *before* the outer ext-coordinate `par_iter` enters. The
    /// alternative — letting the cache materialise lazily on first call
    /// from inside the outer `par_iter` — collapses the build's own
    /// `par_iter` to a single worker (the seven other workers are parked
    /// on the cache's `OnceLock`). Default impl is a no-op for workspaces
    /// with no per-row jet cache.
    ///
    /// Deliberately not called from PIRLS-side workspaces (which never
    /// invoke `directional_derivative_operator` and would pay the prime
    /// cost without ever consuming the cache).
    ///
    /// `eval_mode` bounds *which* caches are worth priming for the eval that
    /// is about to run (gam#979 — large-scale margslope line-search /
    /// seed-screen cost):
    ///   * [`EvalMode::ValueOnly`] consumes **no** directional cache — the
    ///     objective is read straight off the converged inner mode — so a
    ///     value-only probe (line search, seed screen, reactive domain entry)
    ///     should prime nothing.
    ///   * [`EvalMode::ValueAndGradient`] consumes only the **first** (third-
    ///     derivative) directional cache, which feeds the REML/LAML gradient's
    ///     `coord_corrections` IFT-drift trace.
    ///   * [`EvalMode::ValueGradientHessian`] additionally consumes the
    ///     **second** (fourth-derivative) directional cache used by the outer
    ///     Hessian's second-directional pass.
    /// Priming a cache the mode never reads is pure wasted O(n) work, so under-
    /// priming is always safe: every cache is a lazy `get_or_compute`, so a
    /// later consumer (if any) still builds it on demand — just without the
    /// top-level-rayon fan-out this hook would have given it. The default is for a
    /// workspace with no directional caches: it primes nothing in any mode.
    fn warm_up_outer_caches_for_mode(&self, eval_mode: EvalMode) -> Result<(), String> {
        match eval_mode {
            EvalMode::ValueOnly | EvalMode::ValueAndGradient | EvalMode::ValueGradientHessian => {
                Ok(())
            }
        }
    }

    /// Return the dense coefficient Hessian when the workspace exposes one.
    ///
    /// The matrix is square in flattened coefficient order. `Ok(None)` selects
    /// another representation; `Err` reports an evaluation or assembly error.
    fn hessian_dense(&self) -> Result<Option<Array2<f64>>, String> {
        Ok(None)
    }

    /// Preferred representation for callers that can consume either the dense
    /// coefficient Hessian or the matrix-free HVP source.
    fn hessian_source_preference(&self) -> JointHessianSourcePreference {
        JointHessianSourcePreference::Dense
    }

    /// Intent-aware representation choice (#738). Given what the consumer is
    /// about to do with the Hessian ([`MaterializationIntent`]), return the
    /// representation the workspace prefers to hand back. The default keeps the
    /// legacy intent-blind behaviour by delegating to
    /// [`Self::hessian_source_preference`], so existing workspaces are
    /// unchanged. Workspaces with a structural direct-dense build that also
    /// expose a matrix-free HVP override this to answer `Operator` for
    /// [`MaterializationIntent::InnerSolve`] (stream the HVP) and `Dense` for
    /// [`MaterializationIntent::LogdetFactorization`] (the consumer factorizes,
    /// so building the operator wrapper only to re-densify it is pure waste).
    fn hessian_source_preference_for_intent(
        &self,
        intent: MaterializationIntent,
    ) -> JointHessianSourcePreference {
        // Intent-agnostic default: every intent maps to the single legacy
        // preference. Implementors that benefit from per-intent representation
        // (e.g. CTN: dense for logdet, operator for inner solve) override this.
        match intent {
            MaterializationIntent::InnerSolve
            | MaterializationIntent::LogdetFactorization
            | MaterializationIntent::OuterEvaluation
            | MaterializationIntent::OuterGradient => self.hessian_source_preference(),
        }
    }

    /// Forced dense materialization that bypasses any amortization gate the
    /// workspace applies to `hessian_dense`. Callers that genuinely need a
    /// dense matrix (logdet, factorize-based QP solves) use this so they pay
    /// the workspace's structural direct-dense build cost rather than the
    /// caller-side column-basis HVP fallback. Returning `None` means the
    /// workspace has no preferred direct-dense path and the caller should
    /// fall back to column-basis HVP via `hessian_matvec` / `apply`.
    fn hessian_dense_forced(&self) -> Result<Option<Array2<f64>>, String> {
        self.hessian_dense()
    }

    /// Return the joint log likelihood cached at this workspace state.
    ///
    /// `Ok(None)` means it was not computed; `Err` reports evaluation failure.
    fn joint_log_likelihood_evaluation(&self) -> Result<Option<f64>, String> {
        Ok(None)
    }

    /// Return the cached joint log likelihood and exact coefficient gradient.
    ///
    /// `Ok(None)` means the workspace does not expose this payload; `Err`
    /// reports evaluation failure.
    fn joint_gradient_evaluation(
        &self,
    ) -> Result<Option<ExactNewtonJointGradientEvaluation>, String> {
        Ok(None)
    }

    /// Return the absolute row summands behind [`Self::joint_gradient_evaluation`]'s
    /// gradient, for the rounding band of that sum (#2976).
    ///
    /// `Ok(None)` means the workspace does not measure the terms its gradient sums;
    /// `Err` reports evaluation failure.
    fn joint_gradient_accumulation(&self) -> Result<Option<GradientAccumulation>, String> {
        Ok(None)
    }

    /// Return, per coefficient, the forward-error bound the row terms behind
    /// [`Self::joint_gradient_evaluation`]'s gradient carry from forming the
    /// predictors they are evaluated at.
    ///
    /// [`Self::joint_gradient_accumulation`] bands the sum of the computed terms.
    /// Each term is itself a function of `η = Xβ`, whose computed value is off by
    /// that product's rounding, and the term inherits the error through its
    /// derivative in `η`. Where a term is a large multiple of a small difference,
    /// as `(y − μ)/σ²` is at a high signal-to-noise ratio, that inherited error
    /// exceeds the sum's. The engine adds it to the accumulation band, so it is
    /// read only where the accumulation is measured.
    ///
    /// `Ok(None)` means the workspace does not measure it; `Err` reports
    /// evaluation failure.
    fn joint_gradient_formation_bands(&self) -> Result<Option<Array1<f64>>, String> {
        Ok(None)
    }

    /// Whether `hessian_matvec` / `hessian_matvec_into` will return `Some`.
    /// A cheap synchronisation-free flag consulted by
    /// `exact_newton_joint_hessian_source_from_workspace` to decide whether
    /// to construct a matrix-free `JointHessianSource::Operator` variant.
    /// Returning `false` is equivalent to returning `Ok(None)` from
    /// `hessian_matvec` but avoids allocating and running a full HVP sweep
    /// against a zero vector just to discover unavailability.
    /// Default is `false` matching the base-trait `hessian_matvec` returning
    /// `Ok(None)`. Concrete impls that override `hessian_matvec` must also
    /// override this to return `true`.
    fn hessian_matvec_available(&self) -> bool {
        false
    }

    /// Apply the coefficient Hessian to one flattened coefficient direction.
    ///
    /// The input must have the workspace coefficient dimension and contain no
    /// NaNs. `Ok(None)` means matrix-free application is unavailable; `Err`
    /// reports a family evaluation or dimension error.
    fn hessian_matvec(&self, arr: &Array1<f64>) -> Result<Option<Array1<f64>>, String> {
        assert!(arr.iter().all(|v| !v.is_nan()));
        Ok(None)
    }

    /// Write-into variant of `hessian_matvec`. The default implementation
    /// delegates to the legacy owned-return form and copies the result into
    /// `out`, providing back-compat without per-impl work. Concrete impls in
    /// the inner-Newton large-scale hot path (Bernoulli marginal-slope and
    /// survival marginal-slope) override this to write directly into the
    /// caller-owned buffer, eliminating per-PCG-iter `Array1` allocations.
    fn hessian_matvec_into(&self, v: &Array1<f64>, out: &mut Array1<f64>) -> Result<bool, String> {
        match self.hessian_matvec(v)? {
            Some(result) => {
                if result.len() != out.len() {
                    return Err(CustomFamilyError::DimensionMismatch {
                        reason: format!(
                            "hessian_matvec_into: result length {} != out length {}",
                            result.len(),
                            out.len()
                        ),
                    }
                    .to_string());
                }
                out.assign(&result);
                Ok(true)
            }
            None => Ok(false),
        }
    }

    /// Batched multi-RHS Hessian apply: writes `H · V` into `out`, where `V`
    /// and `out` are `(total, n_rhs)` with each column an independent
    /// direction. Returns `Ok(true)` when the apply was performed and
    /// `Ok(false)` when the workspace exposes no matrix-free apply (mirroring
    /// `hessian_matvec_into`).
    ///
    /// The default implementation applies `hessian_matvec_into` column by
    /// column, so every existing workspace gets a correct batched apply for
    /// free and the batched result is, column for column, **numerically
    /// identical** to looping the single-vector HVP. Workspaces whose Hessian
    /// is `Σ_i Jᵢᵀ Hᵢ Jᵢ` over a streamed/tiled per-row primary Hessian `Hᵢ`
    /// (Bernoulli marginal-slope) override this to sweep each row tile **once**
    /// and apply its `Hᵢ` to all `n_rhs` columns in that single pass — the
    /// per-tile `Hᵢ` read and the design-row projection are then amortised
    /// across every RHS instead of paid once per column. This is the
    /// representation that makes dense reconstruction of a matrix-free operator
    /// (`H = H · [e_0 | … | e_{p-1}]`) one tile sweep wide instead of `p`.
    fn hessian_apply_mat(
        &self,
        v_cols: &Array2<f64>,
        out: &mut Array2<f64>,
    ) -> Result<bool, String> {
        if v_cols.nrows() != out.nrows() || v_cols.ncols() != out.ncols() {
            return Err(CustomFamilyError::DimensionMismatch {
                reason: format!(
                    "hessian_apply_mat: v_cols {}x{} != out {}x{}",
                    v_cols.nrows(),
                    v_cols.ncols(),
                    out.nrows(),
                    out.ncols()
                ),
            }
            .to_string());
        }
        let total = v_cols.nrows();
        let mut col_in = Array1::<f64>::zeros(total);
        let mut col_out = Array1::<f64>::zeros(total);
        for col in 0..v_cols.ncols() {
            col_in.assign(&v_cols.column(col));
            if !self.hessian_matvec_into(&col_in, &mut col_out)? {
                return Ok(false);
            }
            out.column_mut(col).assign(&col_out);
        }
        Ok(true)
    }

    /// Return the coefficient-Hessian diagonal in flattened block order.
    ///
    /// `Ok(None)` means the diagonal is unavailable without materialization;
    /// `Err` reports evaluation failure.
    fn hessian_diagonal(&self) -> Result<Option<Array1<f64>>, String> {
        Ok(None)
    }

    /// Exact row-local contractions for
    /// `trace(F^T · D_beta H[d_j] · F)` over many coefficient directions.
    ///
    /// Workspaces that own the current row cache can implement this to avoid
    /// rebuilding row contexts or materializing each `D_beta H[d_j]` as a
    /// coefficient-space operator when the caller only needs its projected
    /// trace against the fixed logdet factor `F`.
    fn projected_directional_derivative_traces(
        &self,
        factor: &Array2<f64>,
        directions: &Array2<f64>,
    ) -> Result<Option<Array1<f64>>, String> {
        assert_eq!(
            factor.nrows(),
            directions.nrows(),
            "projected directional derivative traces require shared coefficient dimension"
        );
        Ok(None)
    }

    /// Differentiate the coefficient Hessian along `d_beta_flat`.
    ///
    /// The direction must match the flattened coefficient dimension. Returns
    /// `Ok(None)` when a dense derivative is unavailable and `Err` when the
    /// family cannot evaluate the requested direction.
    fn directional_derivative(
        &self,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String>;

    /// Exact first directional derivative of the coefficient Hessian for
    /// every canonical coefficient axis, produced as one batch. Workspaces
    /// owning a shared row/derivative cache override this so consumers such as
    /// the accepted-mode Jeffreys certificate do not reconstruct the family
    /// state or rebuild direction-independent row towers once per axis.
    fn directional_derivative_all_axes(&self) -> Result<Option<Vec<Array2<f64>>>, String> {
        Ok(None)
    }

    /// Differentiate the coefficient Hessian along one direction as an operator.
    ///
    /// The default wraps [`Self::directional_derivative`] in a dense operator.
    /// `Ok(None)` and `Err` preserve that method's unavailable/error meanings.
    fn directional_derivative_operator(
        &self,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Arc<dyn HyperOperator>>, String> {
        Ok(self
            .directional_derivative(d_beta_flat)?
            .map(|matrix| Arc::new(DenseMatrixHyperOperator { matrix }) as Arc<dyn HyperOperator>))
    }

    /// Evaluate first Hessian derivatives for a batch of coefficient directions.
    ///
    /// Results preserve input order. The first error aborts the batch; an
    /// individual `None` denotes an unavailable derivative representation.
    fn directional_derivative_operators(
        &self,
        d_beta_flats: &[Array1<f64>],
    ) -> Result<Vec<Option<Arc<dyn HyperOperator>>>, String> {
        d_beta_flats
            .iter()
            .map(|d_beta_flat| self.directional_derivative_operator(d_beta_flat))
            .collect()
    }

    /// Evaluate the mixed second Hessian derivative along two directions.
    ///
    /// Both vectors must match the flattened coefficient dimension and contain
    /// no NaNs. `Ok(None)` means unsupported; `Err` reports evaluation failure.
    fn second_directional_derivative(
        &self,
        arr: &Array1<f64>,
        arr2: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert!(arr.iter().all(|v| !v.is_nan()));
        assert!(arr2.iter().all(|v| !v.is_nan()));
        Ok(None)
    }

    /// Evaluate a mixed second Hessian derivative as an operator.
    ///
    /// The default wraps [`Self::second_directional_derivative`] in a dense
    /// operator and preserves its unavailable/error semantics.
    fn second_directional_derivative_operator(
        &self,
        d_beta_u: &Array1<f64>,
        d_beta_v: &Array1<f64>,
    ) -> Result<Option<Arc<dyn HyperOperator>>, String> {
        Ok(self
            .second_directional_derivative(d_beta_u, d_beta_v)?
            .map(|matrix| Arc::new(DenseMatrixHyperOperator { matrix }) as Arc<dyn HyperOperator>))
    }

    /// Evaluate mixed second Hessian derivatives for a batch of direction pairs.
    ///
    /// Results preserve pair order. The first error aborts the batch; an
    /// individual `None` denotes an unsupported derivative.
    fn second_directional_derivative_operators(
        &self,
        d_beta_pairs: &[(Array1<f64>, Array1<f64>)],
    ) -> Result<Vec<Option<Arc<dyn HyperOperator>>>, String> {
        d_beta_pairs
            .iter()
            .map(|(u, v)| self.second_directional_derivative_operator(u, v))
            .collect()
    }

    /// Exact row-local contractions for the outer Hessian's second-order
    /// corrections, `trace(F^T · (D_beta H[u_i] + D²_beta H[d_a, d_b]) · F)` with
    /// `u_i` the `i`-th column of `second_modes` and `(a, b) = pairs[i]` (gam#2922).
    ///
    /// `directions` holds each distinct direction as a column and `pairs` indexes
    /// them, so a row kernel can contract the third and fourth derivatives with
    /// `F·F^T` once per row and read every pair off those, instead of forming one
    /// drift per pair. `Ok(None)` means the workspace has no such kernel.
    fn projected_second_correction_traces(
        &self,
        factor: &Array2<f64>,
        second_modes: &Array2<f64>,
        directions: &Array2<f64>,
        pairs: &[(usize, usize)],
    ) -> Result<Option<Array1<f64>>, String> {
        assert!(
            factor.nrows() == second_modes.nrows() && factor.nrows() == directions.nrows(),
            "projected second correction traces require shared coefficient dimension"
        );
        assert!(
            second_modes.ncols() == pairs.len()
                && pairs
                    .iter()
                    .all(|&(a, b)| a < directions.ncols() && b < directions.ncols()),
            "projected second correction traces take one mode per pair, indexing the directions"
        );
        Ok(None)
    }
}
