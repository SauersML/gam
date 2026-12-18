//! The ψ (hyperparameter) design-derivative operators: the
//! `CustomFamilyPsiDerivativeOperator` trait and every concrete operator
//! (implicit / embedded-implicit / zero / embedded-dense / rowwise-Kronecker),
//! the ψ design/second-design actions and linear-map refs, the joint ψ operator,
//! and the exact-Newton joint-ψ term carriers + workspace traits.

use crate::custom_family::family_trait::{
    ExactNewtonJointGradientEvaluation, GradientAccumulation,
};
use crate::{DenseMatrixHyperOperator, EvalMode, HyperOperator};
use ndarray::{Array1, Array2};
use std::sync::Arc;

// The neutral ψ-derivative carriers and operator traits live in
// `gam-problem`. Only the trait that couples to the `CustomFamily` evaluation
// carrier (`ExactNewtonJointHessianWorkspace`) stays local below.
pub use crate::{
    CustomFamilyBlockPsiDerivative, CustomFamilyHyperAxis, CustomFamilyHyperLayout,
    CustomFamilyPsiDerivativeOperator, MaterializablePsiDerivativeOperator,
    SharedCustomFamilyHyperLayout,
};

/// Family-owned exact coefficient-Hessian workspace for joint Newton fitting.
///
/// `Ok(None)` means that the workspace doesn't hold what was asked for and the family is asked
/// instead; `Err` reports a failure to evaluate the family at the workspace's coefficients.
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
    ///     value-only probe (line search, seed screen)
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
