use self::inner_strategy::GeometryBackendKind;
use super::*;
use crate::pirls::assemble_and_factor_sparse_penalized_system;
use gam_linalg::sparse_exact::SparseExactFactor;
use gam_problem::{BetaLogisticState, OuterEval, PsiDerivative};
use ndarray::{Array1, Array2, s};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize};
use std::sync::{Arc, RwLock};

pub mod assembly;
pub(crate) mod eval;
mod expected_curvature;
mod firth;
mod firth_laplace;
#[cfg(test)]
mod gaussian_sufficient_statistics_tests;
#[cfg(test)]
mod glm_outer_hessian_fd_tests;
pub(super) mod hyper;
mod inner_strategy;
// #1521 carve: promoted `pub(crate)` -> `pub` so the extracted
// `gam-custom-family` crate reaches the Jeffreys-subspace items it consumes.
pub mod jeffreys_subspace;
pub(crate) mod laml_logdet;
pub(crate) mod penalized_root;
pub mod outer_eval;
pub mod penalty_logdet;
pub mod reml_outer_engine;
pub mod reparameterized_inner;
mod rho_key;
mod sparse_exact_penalty;

pub(crate) use firth::FirthDesignFactor;
pub use firth::{FirthDenseOperator, JeffreysHalfLogDet};
pub(crate) use sparse_exact_penalty::sparse_penalty_block_count_from_canonical;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug)]
pub(crate) enum RemlGeometry {
    DenseSpectral,
    SparseExactSpd,
}

trait PenalizedGeometry {
    fn backend_kind(&self) -> GeometryBackendKind;
}

#[derive(Clone)]
pub(crate) enum DerivativeMatrixStorage {
    Dense(Array2<f64>),
    Embedded(EmbeddedDerivativeMatrix),
    Implicit(ImplicitDerivativeOp),
}

/// Mechanical surface every `DerivativeMatrixStorage` variant must expose so
/// `HyperDesignDerivative` can dispatch with a single per-call
/// `storage_dispatch!`. Each backend owns its variant's substantive math; the
/// wrapper contains only one-line routing.
trait DerivativeStorageBackend {
    fn design_nrows(&self) -> usize;
    fn design_ncols(&self) -> usize;
    fn materialize(&self) -> Array2<f64>;
    fn implicit_axis_count_hint(&self) -> Option<usize>;
    fn design_forward_mul_original(&self, u: &Array1<f64>) -> Result<Array1<f64>, EstimationError>;
    fn design_transpose_mul_original(
        &self,
        v: &Array1<f64>,
    ) -> Result<Array1<f64>, EstimationError>;
}

/// Fans `expr` over the four `DerivativeMatrixStorage` variants in one place
/// so every wrapper method is a single dispatch line — the compiler enforces
/// exhaustiveness here, so adding a new variant produces one hard error at
/// this site rather than a silent miss in any of the (currently 16) ladders.
macro_rules! storage_dispatch {
    ($scrutinee:expr, $backend:ident => $body:expr) => {
        match $scrutinee {
            DerivativeMatrixStorage::Dense($backend) => $body,
            DerivativeMatrixStorage::Embedded($backend) => $body,
            DerivativeMatrixStorage::Implicit($backend) => $body,
        }
    };
}

/// Lazy implicit operator storage: delegates matvecs to the
/// `ImplicitDesignPsiDerivative` and materializes dense form only on demand.
#[derive(Clone)]
pub(crate) struct ImplicitDerivativeOp {
    pub(crate) operator: std::sync::Arc<gam_terms::basis::ImplicitDesignPsiDerivative>,
    pub(crate) derivative: PsiDerivative,
    pub(crate) global_range: Range<usize>,
    pub(crate) total_dim: usize,
    /// Cached dense materialization (lazy, populated on first call to ops that need the full matrix).
    ///
    /// Rayon-safe: `materialize_local` asks the implicit basis-derivative operator, which for
    /// streaming bases dispatches `(0..nc).into_par_iter().for_each(...)`. A plain
    /// `std::sync::OnceLock` here would deadlock if `materialize_dense` were first
    /// called concurrently from inside another rayon par_iter — racing workers
    /// would park on the OnceLock's OS condvar, leaving the leader's nested
    /// par_iter without workers. `RayonSafeOnce` runs init lock-free.
    pub(crate) cached_dense: std::sync::Arc<gam_runtime::resource::RayonSafeOnce<Array2<f64>>>,
}

impl ImplicitDerivativeOp {
    pub(crate) fn materialize_local(&self) -> Array2<f64> {
        self.operator
            .matrix(self.derivative)
            .expect("radial scalar evaluation failed during implicit derivative materialization")
    }

    pub(crate) fn materialize_dense(&self) -> &Array2<f64> {
        self.cached_dense.get_or_compute(|| {
            let local = self.materialize_local();
            let mut out = Array2::<f64>::zeros((local.nrows(), self.total_dim));
            out.slice_mut(s![.., self.global_range.clone()])
                .assign(&local);
            out
        })
    }

    pub(crate) fn nrows(&self) -> usize {
        self.operator.n_data()
    }

    pub(crate) fn ncols(&self) -> usize {
        self.total_dim
    }

    pub(crate) fn transpose_mul(&self, v: &Array1<f64>) -> Array1<f64> {
        let local = self
            .operator
            .transpose(self.derivative, &v.view())
            .expect("radial scalar evaluation failed during implicit derivative transpose_mul");
        let mut out = Array1::<f64>::zeros(self.total_dim);
        out.slice_mut(s![self.global_range.clone()]).assign(&local);
        out
    }

    pub(crate) fn forward_mul(&self, u: &Array1<f64>) -> Array1<f64> {
        self.operator
            .forward(self.derivative, &u.slice(s![self.global_range.clone()]))
            .expect("radial scalar evaluation failed during implicit derivative forward_mul")
    }
}

#[derive(Clone)]
pub(crate) struct EmbeddedDerivativeMatrix {
    pub(crate) local: Array2<f64>,
    pub(crate) global_range: Range<usize>,
    pub(crate) total_dim: usize,
}

impl EmbeddedDerivativeMatrix {
    pub(crate) fn new(local: Array2<f64>, global_range: Range<usize>, total_dim: usize) -> Self {
        Self {
            local,
            global_range,
            total_dim,
        }
    }
}

impl DerivativeStorageBackend for Array2<f64> {
    fn design_nrows(&self) -> usize {
        Array2::nrows(self)
    }
    fn design_ncols(&self) -> usize {
        Array2::ncols(self)
    }
    fn materialize(&self) -> Array2<f64> {
        self.clone()
    }
    fn implicit_axis_count_hint(&self) -> Option<usize> {
        None
    }

    fn design_forward_mul_original(&self, u: &Array1<f64>) -> Result<Array1<f64>, EstimationError> {
        if Array2::ncols(self) != u.len() {
            crate::bail_invalid_estim!(
                "dense hyper design derivative forward_mul_original width mismatch: matrix={}x{}, vector={}",
                Array2::nrows(self),
                Array2::ncols(self),
                u.len()
            );
        }
        Ok(self.dot(u))
    }

    fn design_transpose_mul_original(
        &self,
        v: &Array1<f64>,
    ) -> Result<Array1<f64>, EstimationError> {
        if Array2::nrows(self) != v.len() {
            crate::bail_invalid_estim!(
                "dense hyper design derivative transpose_mul_original height mismatch: matrix={}x{}, vector={}",
                Array2::nrows(self),
                Array2::ncols(self),
                v.len()
            );
        }
        Ok(self.t().dot(v))
    }
}

impl DerivativeStorageBackend for EmbeddedDerivativeMatrix {
    fn design_nrows(&self) -> usize {
        self.local.nrows()
    }
    fn design_ncols(&self) -> usize {
        self.total_dim
    }
    fn materialize(&self) -> Array2<f64> {
        let mut dense = Array2::<f64>::zeros((self.local.nrows(), self.total_dim));
        dense
            .slice_mut(s![.., self.global_range.clone()])
            .assign(&self.local);
        dense
    }
    fn implicit_axis_count_hint(&self) -> Option<usize> {
        None
    }

    fn design_forward_mul_original(&self, u: &Array1<f64>) -> Result<Array1<f64>, EstimationError> {
        if self.total_dim != u.len() {
            crate::bail_invalid_estim!(
                "embedded hyper design derivative forward_mul_original width mismatch: total_dim={}, vector={}",
                self.total_dim,
                u.len()
            );
        }
        let u_local = u.slice(s![self.global_range.clone()]).to_owned();
        Ok(self.local.dot(&u_local))
    }

    fn design_transpose_mul_original(
        &self,
        v: &Array1<f64>,
    ) -> Result<Array1<f64>, EstimationError> {
        if self.local.nrows() != v.len() {
            crate::bail_invalid_estim!(
                "embedded hyper design derivative transpose_mul_original height mismatch: local_rows={}, vector={}",
                self.local.nrows(),
                v.len()
            );
        }
        let mut out = Array1::<f64>::zeros(self.total_dim);
        let pulled = self.local.t().dot(v);
        out.slice_mut(s![self.global_range.clone()]).assign(&pulled);
        Ok(out)
    }
}

impl DerivativeStorageBackend for ImplicitDerivativeOp {
    fn design_nrows(&self) -> usize {
        self.nrows()
    }
    fn design_ncols(&self) -> usize {
        self.ncols()
    }
    fn materialize(&self) -> Array2<f64> {
        self.materialize_dense().clone()
    }
    fn implicit_axis_count_hint(&self) -> Option<usize> {
        Some(self.operator.n_axes())
    }

    fn design_forward_mul_original(&self, u: &Array1<f64>) -> Result<Array1<f64>, EstimationError> {
        if self.ncols() != u.len() {
            crate::bail_invalid_estim!(
                "implicit hyper design derivative forward_mul_original width mismatch: operator_cols={}, vector={}",
                self.ncols(),
                u.len()
            );
        }
        Ok(self.forward_mul(u))
    }

    fn design_transpose_mul_original(
        &self,
        v: &Array1<f64>,
    ) -> Result<Array1<f64>, EstimationError> {
        if self.nrows() != v.len() {
            crate::bail_invalid_estim!(
                "implicit hyper design derivative transpose_mul_original height mismatch: operator_rows={}, vector={}",
                self.nrows(),
                v.len()
            );
        }
        Ok(self.transpose_mul(v))
    }
}

#[derive(Clone)]
pub struct HyperDesignDerivative {
    pub(crate) storage: DerivativeMatrixStorage,
    token: u64,
}

impl HyperDesignDerivative {
    fn new(storage: DerivativeMatrixStorage) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let token = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self { storage, token }
    }

    /// The name of this derivative in a cache of products with it. Its clones share it and no other
    /// derivative of the process has it, while an address comes back once its owner is dropped.
    pub(crate) fn token(&self) -> u64 {
        self.token
    }

    pub fn from_embedded(
        local: Array2<f64>,
        global_range: Range<usize>,
        total_cols: usize,
    ) -> Self {
        Self::new(DerivativeMatrixStorage::Embedded(EmbeddedDerivativeMatrix::new(
            local,
            global_range,
            total_cols,
        )))
    }

    pub fn from_implicit(
        operator: std::sync::Arc<gam_terms::basis::ImplicitDesignPsiDerivative>,
        derivative: PsiDerivative,
        global_range: Range<usize>,
        total_cols: usize,
    ) -> Self {
        Self::new(DerivativeMatrixStorage::Implicit(ImplicitDerivativeOp {
            operator,
            derivative,
            global_range,
            total_dim: total_cols,
            cached_dense: std::sync::Arc::new(gam_runtime::resource::RayonSafeOnce::new()),
        }))
    }

    pub(crate) fn nrows(&self) -> usize {
        storage_dispatch!(&self.storage, b => b.design_nrows())
    }

    pub(crate) fn ncols(&self) -> usize {
        storage_dispatch!(&self.storage, b => b.design_ncols())
    }

    /// The global columns this derivative can be nonzero in, or `None` for a
    /// dense matrix, which records no support.
    pub(crate) fn column_support(&self) -> Option<Range<usize>> {
        match &self.storage {
            DerivativeMatrixStorage::Dense(_) => None,
            DerivativeMatrixStorage::Embedded(backend) => Some(backend.global_range.clone()),
            DerivativeMatrixStorage::Implicit(backend) => Some(backend.global_range.clone()),
        }
    }

    /// `X_τ[rows, ·] · factor`. Stored values multiply directly, and an implicit
    /// derivative forms its rows one chunk at a time from the term's radial jets.
    pub(crate) fn dense_rows_times(
        &self,
        rows: Range<usize>,
        factor: &Array2<f64>,
    ) -> Array2<f64> {
        match &self.storage {
            DerivativeMatrixStorage::Dense(dense) => {
                gam_linalg::faer_ndarray::fast_ab(&dense.slice(s![rows, ..]), factor)
            }
            DerivativeMatrixStorage::Embedded(backend) => gam_linalg::faer_ndarray::fast_ab(
                &backend.local.slice(s![rows, ..]),
                &factor.slice(s![backend.global_range.clone(), ..]),
            ),
            DerivativeMatrixStorage::Implicit(backend) => {
                let local = backend
                    .operator
                    .row_chunk(backend.derivative, rows)
                    .expect("radial scalar evaluation failed during implicit derivative row chunk");
                gam_linalg::faer_ndarray::fast_ab(
                    &local,
                    &factor.slice(s![backend.global_range.clone(), ..]),
                )
            }
        }
    }

    pub(crate) fn materialize(&self) -> Array2<f64> {
        storage_dispatch!(&self.storage, b => b.materialize())
    }

    pub(crate) fn forward_mul_original(
        &self,
        u: &Array1<f64>,
    ) -> Result<Array1<f64>, EstimationError> {
        storage_dispatch!(&self.storage, b => b.design_forward_mul_original(u))
    }

    pub(crate) fn transpose_mul_original(
        &self,
        v: &Array1<f64>,
    ) -> Result<Array1<f64>, EstimationError> {
        storage_dispatch!(&self.storage, b => b.design_transpose_mul_original(v))
    }

    pub(crate) fn implicit_axis_count_hint(&self) -> Option<usize> {
        storage_dispatch!(&self.storage, b => b.implicit_axis_count_hint())
    }
}

impl From<Array2<f64>> for HyperDesignDerivative {
    fn from(value: Array2<f64>) -> Self {
        Self::new(DerivativeMatrixStorage::Dense(value))
    }
}

/// The derivative of one penalty, on the coefficients `global_range` it is on.
#[derive(Clone)]
pub struct HyperPenaltyDerivative {
    local: Arc<gam_terms::basis::PenaltyPsiDerivative>,
    global_range: Range<usize>,
    total_dim: usize,
}

impl HyperPenaltyDerivative {
    pub fn from_embedded(
        local: impl Into<gam_terms::basis::PenaltyPsiDerivative>,
        global_range: Range<usize>,
        total_dim: usize,
    ) -> Self {
        Self { local: Arc::new(local.into()), global_range, total_dim }
    }

    pub(crate) fn nrows(&self) -> usize {
        self.total_dim
    }

    pub(crate) fn ncols(&self) -> usize {
        self.total_dim
    }

    pub(crate) fn scaled_materialize(&self, amp: f64) -> Array2<f64> {
        let mut out = Array2::<f64>::zeros((self.nrows(), self.ncols()));
        self.scaled_add_to(&mut out, amp)
            .expect("scaled materialize uses matching target shape");
        out
    }

    pub(crate) fn scaled_add_to(
        &self,
        target: &mut Array2<f64>,
        amp: f64,
    ) -> Result<(), EstimationError> {
        let (range, matrix) = (&self.global_range, &self.local.matrix);
        if target.dim() != (self.total_dim, self.total_dim)
            || matrix.dim() != (range.len(), range.len())
        {
            crate::bail_invalid_estim!(
                "penalty derivative of shape {:?} on coefficients {range:?} of {} does not fit a \
                 target of shape {:?}",
                matrix.dim(),
                self.total_dim,
                target.dim()
            );
        }
        target
            .slice_mut(s![range.clone(), range.clone()])
            .scaled_add(amp, matrix);
        Ok(())
    }

    /// The rows of `w` that belong to the penalty's coefficients.
    fn on_block<'w>(
        &self,
        w: &'w ndarray::ArrayBase<impl ndarray::Data<Elem = f64>, ndarray::Ix2>,
    ) -> ndarray::ArrayView2<'w, f64> {
        w.slice(s![self.global_range.clone(), ..])
    }

    /// Add `scale · S'v`.
    fn scaled_add_product(&self, target: &mut Array1<f64>, scale: f64, v: &Array1<f64>) {
        let range = self.global_range.clone();
        let product = self.local.times(v.slice(s![range.clone()]));
        target.slice_mut(s![range]).scaled_add(scale, &product);
    }
}

impl From<gam_terms::basis::PenaltyPsiDerivative> for HyperPenaltyDerivative {
    fn from(value: gam_terms::basis::PenaltyPsiDerivative) -> Self {
        let total_dim = value.matrix.nrows();
        Self::from_embedded(value, 0..total_dim, total_dim)
    }
}

impl From<Array2<f64>> for HyperPenaltyDerivative {
    fn from(value: Array2<f64>) -> Self {
        gam_terms::basis::PenaltyPsiDerivative::from(value).into()
    }
}

#[derive(Clone)]
pub struct PenaltyDerivativeComponent {
    pub penalty_index: usize,
    pub matrix: HyperPenaltyDerivative,
}

/// `S' = Σ_k λ_k S_k'`, a derivative of the whole penalty along the length scale.
///
/// Traces and products go penalty by penalty, through the factors of each. In `total` every entry
/// has the rounding of the largest ones, and columns that are large where the penalty is small, as
/// those of a root of `H⁻¹` are, multiply it by their square.
pub struct PenaltyMotion {
    pub total: Array2<f64>,
    parts: Vec<(f64, HyperPenaltyDerivative)>,
}

impl PenaltyMotion {
    /// The sum of `λ·S'` over `parts`, on `p` coefficients.
    pub fn new(
        parts: impl IntoIterator<Item = (f64, HyperPenaltyDerivative)>,
        p: usize,
    ) -> Result<Self, EstimationError> {
        let mut total = Array2::<f64>::zeros((p, p));
        let parts: Vec<_> = parts.into_iter().filter(|(lambda, _)| *lambda != 0.0).collect();
        for (lambda, part) in &parts {
            part.scaled_add_to(&mut total, *lambda)?;
        }
        Ok(Self { total, parts })
    }

    pub(crate) fn of_components(
        components: &[PenaltyDerivativeComponent],
        lambdas: &[f64],
        p: usize,
    ) -> Result<Self, EstimationError> {
        let mut parts = Vec::with_capacity(components.len());
        for PenaltyDerivativeComponent { penalty_index, matrix } in components {
            let Some(&lambda) = lambdas.get(*penalty_index) else {
                crate::bail_invalid_estim!(
                    "a derivative of penalty {penalty_index} was given, but there are {}",
                    lambdas.len()
                );
            };
            parts.push((lambda, matrix.clone()));
        }
        Self::new(parts, p)
    }

    /// `tr(WᵀS'W)`.
    pub fn trace_within(
        &self,
        w: &ndarray::ArrayBase<impl ndarray::Data<Elem = f64>, ndarray::Ix2>,
    ) -> f64 {
        let trace = |part: &HyperPenaltyDerivative| part.local.trace_within(part.on_block(w));
        self.parts.iter().map(|(lambda, part)| lambda * trace(part)).sum()
    }

    /// `WᵀS'W`.
    pub(crate) fn within(&self, w: &Array2<f64>) -> Array2<f64> {
        let mut out = Array2::zeros((w.ncols(), w.ncols()));
        for (lambda, part) in &self.parts {
            out.scaled_add(*lambda, &part.local.within(part.on_block(w)));
        }
        out
    }

    /// `LᵀS'R`.
    pub(crate) fn between(&self, left: &Array2<f64>, right: &Array2<f64>) -> Array2<f64> {
        let mut out = Array2::zeros((left.ncols(), right.ncols()));
        for (lambda, part) in &self.parts {
            let product = part.local.between(part.on_block(left), part.on_block(right));
            out.scaled_add(*lambda, &product);
        }
        out
    }

    /// `S'v`.
    pub(crate) fn times(&self, v: &Array1<f64>) -> Array1<f64> {
        let mut out = Array1::zeros(v.len());
        for (lambda, part) in &self.parts {
            part.scaled_add_product(&mut out, *lambda, v);
        }
        out
    }

    /// `½βᵀS'β` and `S'β`.
    pub fn at(&self, beta: &Array1<f64>) -> (f64, Array1<f64>) {
        let column = beta.view().insert_axis(ndarray::Axis(1));
        (0.5 * self.trace_within(&column), self.times(beta))
    }
}

#[derive(Clone)]
pub struct DirectionalHyperParam {
    pub(crate) x_tau_original: HyperDesignDerivative,
    // Canonical penalty representation: every tau direction is decomposed into
    // base-penalty derivatives. There is no separate "assembled total" path.
    pub(crate) penalty_first_components: Vec<PenaltyDerivativeComponent>,
    // Optional pairwise second hyper-derivatives against all tau directions.
    // If provided, each vector must have length psi_dim and hold an optional
    // X_{tau_i,tau_j} entry in original coordinates.
    pub(crate) x_tau_tau_original: Option<Vec<Option<HyperDesignDerivative>>>,
    // Pairwise second derivatives are stored in the same canonical base-penalty
    // decomposition as the first derivatives.
    pub(crate) penaltysecond_components: Option<Vec<Option<Vec<PenaltyDerivativeComponent>>>>,
    pub(crate) penaltysecond_component_provider: Option<
        std::sync::Arc<
            dyn Fn(usize) -> Result<Option<Vec<PenaltyDerivativeComponent>>, EstimationError>
                + Send
                + Sync
                + 'static,
        >,
    >,
}

impl DirectionalHyperParam {
    pub(crate) fn canonicalize_penalty_components(
        components: Vec<(usize, HyperPenaltyDerivative)>,
    ) -> Result<Vec<PenaltyDerivativeComponent>, EstimationError> {
        let mut out: Vec<PenaltyDerivativeComponent> = Vec::with_capacity(components.len());
        for (penalty_index, matrix) in components {
            if out.iter().any(|c| c.penalty_index == penalty_index) {
                crate::bail_invalid_estim!(
                    "duplicate penalty derivative component for penalty {}",
                    penalty_index
                );
            }
            out.push(PenaltyDerivativeComponent {
                penalty_index,
                matrix,
            });
        }
        Ok(out)
    }

    pub fn new_compact(
        x_tau_original: HyperDesignDerivative,
        penalty_first_components: Vec<(usize, HyperPenaltyDerivative)>,
        x_tau_tau_original: Option<Vec<Option<HyperDesignDerivative>>>,
        penaltysecond_components: Option<Vec<Option<Vec<(usize, HyperPenaltyDerivative)>>>>,
    ) -> Result<Self, EstimationError> {
        let penalty_first_components =
            Self::canonicalize_penalty_components(penalty_first_components)?;
        let penaltysecond_components = match penaltysecond_components {
            Some(rows) => {
                let mut out = Vec::with_capacity(rows.len());
                for row in rows {
                    out.push(match row {
                        Some(components) => {
                            Some(Self::canonicalize_penalty_components(components)?)
                        }
                        None => None,
                    });
                }
                Some(out)
            }
            None => None,
        };
        Ok(Self {
            x_tau_original,
            penalty_first_components,
            x_tau_tau_original,
            penaltysecond_components,
            penaltysecond_component_provider: None,
        })
    }

    pub fn with_penaltysecond_component_provider(
        mut self,
        provider: std::sync::Arc<
            dyn Fn(usize) -> Result<Option<Vec<PenaltyDerivativeComponent>>, EstimationError>
                + Send
                + Sync
                + 'static,
        >,
    ) -> Self {
        self.penaltysecond_component_provider = Some(provider);
        self
    }

    pub(crate) fn x_tau_dense(&self) -> Array2<f64> {
        self.x_tau_original.materialize()
    }

    pub(crate) fn x_tau_tau_entry_at(&self, j: usize) -> Option<HyperDesignDerivative> {
        self.x_tau_tau_original
            .as_ref()
            .and_then(|rows| rows.get(j))
            .and_then(|entry| entry.clone())
    }

    pub(crate) fn implicit_axis_count_hint(&self) -> Option<usize> {
        self.x_tau_original.implicit_axis_count_hint()
    }

    pub(crate) fn penalty_first_components(&self) -> &[PenaltyDerivativeComponent] {
        &self.penalty_first_components
    }

    pub(crate) fn penaltysecond_components_for(
        &self,
        j: usize,
    ) -> Result<Option<Vec<PenaltyDerivativeComponent>>, EstimationError> {
        if let Some(components) = self
            .penaltysecond_components
            .as_ref()
            .and_then(|rows| rows.get(j))
            .and_then(|row| row.clone())
        {
            return Ok(Some(components));
        }
        if let Some(provider) = self.penaltysecond_component_provider.as_ref() {
            return provider(j);
        }
        Ok(None)
    }

    pub(crate) fn penaltysecond_componentrows(
        &self,
    ) -> Option<&[Option<Vec<PenaltyDerivativeComponent>>]> {
        self.penaltysecond_components.as_deref()
    }
}

#[derive(Clone, Debug)]
pub(crate) struct SparseRemlDecision {
    pub(crate) geometry: RemlGeometry,
    pub(crate) reason: &'static str,
    pub(crate) p: usize,
    /// Design nonzeros, or `None` when the design has no sparse representation
    /// to count them from. Not the same statement as "the design has none":
    /// `design_not_sparse` fires whenever `as_sparse()` returns `None`, which
    /// includes a lazy operator wrapping a genuinely sparse matrix — and this
    /// field used to render that case as `nnz_x=0`, a measurement-shaped zero
    /// for a design measured at 583,674 nonzeros one gate later.
    pub(crate) nnz_x: Option<usize>,
    pub(crate) nnz_h_upper_est: Option<usize>,
    pub(crate) density_h_upper_est: Option<f64>,
}

#[derive(Clone)]
pub(crate) struct SparseExactEvalData {
    pub(crate) factor: Arc<SparseExactFactor>,
    pub(crate) takahashi: Option<Arc<gam_linalg::sparse_exact::TakahashiInverse>>,
    /// The upper-triangular penalized Hessian `factor` factors, so trace
    /// kernels can read its sparsity pattern.
    pub(crate) hessian: Arc<faer::sparse::SparseColMat<usize, f64>>,
    pub(crate) logdet_h: f64,
    pub(crate) logdet_s_pos: f64,
    pub(crate) logdet_s_error: f64,
    pub(crate) penalty_rank: usize,
    pub(crate) det1_values: Arc<Array1<f64>>,
}

/// The eigenpairs of the `H` that the dense criterion prices at one point, read off the
/// factorization it is priced on, for the readers of single directions (#2959 D1).
///
/// The certificate of the identified rank (#2901 V22) certifies this rank and no other.
pub(crate) struct CriterionRankDecision {
    /// `rank(S_λ)`.
    pub(crate) penalty_rank: usize,
    /// `H` in the original basis.
    pub(crate) hessian: Arc<Array2<f64>>,
    pub(crate) operator: Arc<reml_outer_engine::DenseSpectralOperator>,
}

impl CriterionRankDecision {
    /// The number of eigenpairs the criterion priced.
    pub(crate) fn priced_rank(&self) -> usize {
        self.operator
            .active_mask
            .iter()
            .filter(|&&active| active)
            .count()
    }
}

/// What the observation-row fields of a bundle's `pirls_result` describe.
///
/// Every coefficient-space quantity (β̂, `H`, deviance, score, the REML value
/// and its ρ-derivatives) is exact under both variants. The variants differ
/// only in whether `final_eta`, `finalmu` and the working response are this
/// mode's fitted rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BundleRows {
    /// The rows were realised from the design at this bundle's mode.
    Observed,
    /// Fixed-design Gaussian identity: the fit was solved from the
    /// `XᵀWX`, `XᵀW(y−offset)`, `(y−offset)ᵀW(y−offset)` sufficient
    /// statistics, and the row fields are the ρ-invariant carrier shared by
    /// every such solve. Only pure-ρ criterion evaluations may consume it.
    SufficientStatistics,
}

/// The inner solution at one outer point, and what has been derived from it.
///
/// Requests at one point share it behind an `Arc`: the cells fill on first use
/// and stay filled for the next evaluation there.
pub(crate) struct EvalShared {
    pub(crate) key: Option<Vec<u64>>,
    pub(crate) pirls_result: Arc<PirlsResult>,
    /// Whether `pirls_result`'s rows are fitted rows or the sufficient-statistic
    /// carrier. `obtain_eval_bundle` serves only `Observed` bundles; the pure-ρ
    /// outer criterion accepts either.
    pub(crate) rows: BundleRows,
    /// The routing verdict this bundle was built under, carried WITH the
    /// quantities it was decided from (#2465 instance 4). The bundle used to
    /// hold the bare `RemlGeometry` label, so every consumer that reported
    /// `backend {:?}` reported a two-valued enum and nothing that could
    /// falsify it: `select_reml_geometry` measures a penalized-Hessian
    /// density against `SPARSE_HESSIAN_MAX_DENSITY` on one of its routes
    /// and never measures it on the others, and the label is identical
    /// across all of them. Storing the decision rather than its outcome makes a
    /// bundle unrepresentable without the basis for its own label.
    pub(crate) geometry: SparseRemlDecision,
    /// The exact H_total matrix used for LAML cost computation.
    /// For Firth: effective Hessian minus hphi.
    /// For non-Firth: the effective Hessian itself.
    pub(crate) h_total: Arc<Array2<f64>>,
    pub(crate) sparse_exact: Option<Arc<SparseExactEvalData>>,
    /// The Jeffreys operator on the original design, present exactly when the
    /// criterion carries the Jeffreys term.
    pub(crate) firth_dense_operator: Option<Arc<FirthDenseOperator>>,
    /// The curvature the criterion prices instead of the observed one, for a link with a shape.
    pub(crate) expected_curvature: Option<Arc<expected_curvature::ExpectedCurvature>>,
    /// The ONE original-frame penalty pseudo-logdet factorization for this
    /// evaluation point (#931 atom discipline). `log|Σ λ_k S_k|₊`'s VALUE,
    /// ρ-derivatives, τ/ψ components, and ρ×τ cross blocks are all
    /// contractions of this single eigendecomposition; the ρ-side criterion
    /// assembly (`dense_penalty_logdet_derivs`, the sparse det2 path) and the
    /// original-basis hyper-coordinate builders share it through
    /// [`EvalShared::penalty_pseudologdet_original`]. Building a second
    /// factorization of the same Sλ for the same evaluation point is the
    /// objective↔gradient desync surface (#748/#752/#901) this cell removes:
    /// the ridge and positive-eigenspace threshold are decided exactly once.
    /// (The transformed-frame pair-callback path builds its own object — it
    /// factorizes the canonical-TRANSFORMED, possibly constraint-projected
    /// penalties, a genuinely different matrix, not a duplicate of this one.)
    pub(crate) penalty_pseudologdet: std::sync::OnceLock<Arc<penalty_logdet::PenaltyPseudologdet>>,
    /// The factorization the dense criterion is priced on where the inner solve has none
    /// ([`RemlState::penalized_root`]).
    pub(crate) penalized_root: std::sync::OnceLock<Arc<penalized_root::PenalizedRoot>>,
    /// Its eigenpairs ([`RemlState::dense_rank_decision`]).
    pub(crate) criterion_rank_decision: std::sync::OnceLock<Arc<CriterionRankDecision>>,
    /// The penalty components the criterion APPLIES, `S̃_k = Π S_k Π`, in the
    /// ORIGINAL coefficient frame (#2454).
    ///
    /// `RemlState::canonical_penalties` are the penalties as the term layer
    /// built them. The penalty the model is actually fitted under is the
    /// reparameterization's split-projected `S̃(λ) = Π(Σ_k λ_k S_k)Π`: that is
    /// what the inner solve minimizes, what `H` contains, and what the reported
    /// penalty energy `‖Eβ̂‖²` measures. `log|S|₊`, its rank, its ρ- and
    /// ψ-derivatives, and the `M_p` that sets the REML denominator must all be
    /// taken on THAT penalty, or the two halves of the LAML ratio saturate at
    /// different rates and the criterion acquires an asymptotic ρ-slope of
    /// `½(rank(S̃) − rank(S))` — unbounded below, no interior optimum.
    ///
    /// `Π` is λ-invariant (it comes from the balanced penalty, not the weighted
    /// one), so this set is a function of the inner solve's reparameterization
    /// alone and is computed once per bundle. It is the same `Arc` as the input
    /// when the split declares nothing null or the projection falls below the
    /// roots' own representation noise, which is the ordinary case.
    pub(crate) applied_canonical_penalties:
        std::sync::OnceLock<Arc<Vec<gam_terms::construction::CanonicalPenalty>>>,
    /// Per-evaluation-point cache of the canonical penalty score vectors
    /// `S_k β̂` evaluated at this bundle's inner mode `β̂ =
    /// pirls_result.beta_transformed` (unscaled by λ_k). These depend ONLY
    /// on the inner solution carried by this bundle and the `RemlState`'s
    /// fixed `canonical_penalties` — never on which ρ-coordinate or eval
    /// mode the assembly is running — so they are computed exactly once per
    /// inner solution and shared by every assemble call that reuses the
    /// bundle (cost + gradient evaluations at the same ρ, synthetic-ext
    /// value probes). Exact hoist, not an approximation: every consumer sees
    /// literally the same vectors it previously recomputed. Initialized via
    /// plain ndarray matvecs (no rayon inside the `OnceLock` closure — the
    /// `get_or_init`+`into_par_iter` deadlock trap does not apply).
    pub(crate) penalty_scores_at_mode: std::sync::OnceLock<Arc<Vec<Array1<f64>>>>,
}

/// The penalty components the criterion APPLIES, `S̃_k = Π S_k Π`, for an inner
/// solve that ran under `reparam` (#2454).
///
/// A free function rather than a method, because the sparse-exact lane has to
/// build this BEFORE its `EvalShared` exists — and building it twice from two
/// places is exactly the split this whole issue is about. `EvalShared` caches
/// the result of this call; the sparse builder seeds that cache with the same
/// object it used itself.
///
/// The identity `Arc` comes back whenever the split declares nothing null, the
/// penalty list is empty, or every projection falls below the roots' own
/// representation noise — so the ordinary fit allocates nothing and keeps each
/// penalty's `op` handle, block chart and cached spectrum.
pub(crate) fn applied_canonical_penalties_for(
    reparam: &gam_terms::construction::ReparamResult,
    canonical_penalties: &Arc<Vec<gam_terms::construction::CanonicalPenalty>>,
) -> Result<Arc<Vec<gam_terms::construction::CanonicalPenalty>>, EstimationError> {
    let projected = projected_canonical_penalties(reparam, canonical_penalties)?;
    Ok(projected.unwrap_or_else(|| Arc::clone(canonical_penalties)))
}

/// [`applied_canonical_penalties_for`], or `None` where they are the canonical ones.
pub(crate) fn projected_canonical_penalties(
    reparam: &gam_terms::construction::ReparamResult,
    canonical_penalties: &[gam_terms::construction::CanonicalPenalty],
) -> Result<Option<Arc<Vec<gam_terms::construction::CanonicalPenalty>>>, EstimationError> {
    let split = reparam.null_split();
    if split.declared_null_dim() == 0 {
        return Ok(None);
    }
    let projected = canonical_penalties
        .iter()
        .map(|penalty| {
            split.projected_canonical(penalty, gam_terms::construction::PenaltyFrame::Original)
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| {
            EstimationError::LayoutError(format!(
                "projecting the canonical penalties onto the reparameterization's penalized \
                 subspace failed: {error}"
            ))
        })?;
    // Each is `None` where the projection is below the root's own noise.
    if projected.iter().all(Option::is_none) {
        return Ok(None);
    }
    let applied = projected
        .into_iter()
        .zip(canonical_penalties)
        .map(|(projected, penalty)| projected.unwrap_or_else(|| penalty.clone()))
        .collect();
    Ok(Some(Arc::new(applied)))
}

impl EvalShared {
    pub(crate) fn matches(&self, key: &Option<Vec<u64>>) -> bool {
        match (&self.key, key) {
            (None, None) => true,
            (Some(a), Some(b)) => a == b,
            _ => false,
        }
    }

    /// Lazily build — once per evaluation point — the original-frame
    /// [`PenaltyPseudologdet`](penalty_logdet::PenaltyPseudologdet) of
    /// `Σ λ_k S_k` and hand every caller the SAME factorization.
    ///
    /// This is the #931 port of the penalty-logdet term: value, ρ-first /
    /// ρ-second derivatives, τ-gradient components, τ×τ and ρ×τ Hessian
    /// blocks are all projections of one eigendecomposition, so no pair of
    /// consumers can disagree about the positive-eigenspace threshold.
    ///
    /// `lambdas` must be the λ = exp(ρ) vector of this bundle's evaluation
    /// point and `p` the original-basis coefficient dimension; on a cache
    /// hit both are checked against the stored object where representable.
    /// The penalty components the criterion APPLIES, `S̃_k = Π S_k Π`, in the
    /// ORIGINAL frame — see [`EvalShared::applied_canonical_penalties`] the
    /// field for why every criterion consumer must read these rather than the
    /// term layer's raw blocks (#2454).
    ///
    /// Computed once per bundle and shared. Returns the SAME `Arc` as the input
    /// whenever the split declares nothing null or the projection falls below
    /// the roots' own representation noise, so the ordinary path allocates
    /// nothing and keeps every penalty's `op` handle and block chart.
    pub(crate) fn applied_canonical_penalties(
        &self,
        canonical_penalties: &Arc<Vec<gam_terms::construction::CanonicalPenalty>>,
    ) -> Result<Arc<Vec<gam_terms::construction::CanonicalPenalty>>, EstimationError> {
        if let Some(applied) = self.applied_canonical_penalties.get() {
            return Ok(Arc::clone(applied));
        }
        let applied = match &self.pirls_result.penalized_root {
            Some(root) => {
                root.projected_penalties().unwrap_or_else(|| Arc::clone(canonical_penalties))
            }
            None => applied_canonical_penalties_for(
                &self.pirls_result.reparam_result,
                canonical_penalties,
            )?,
        };
        match self.applied_canonical_penalties.set(Arc::clone(&applied)) {
            Ok(()) => Ok(applied),
            Err(_) => Ok(Arc::clone(
                self.applied_canonical_penalties
                    .get()
                    .expect("OnceLock set raced, so it is initialized"),
            )),
        }
    }

    ///
    /// `spectra` must be the state's [`RemlState::penalty_unit_spectra`]; it
    /// serves the factorization whenever the applied penalties are the
    /// canonical list itself, which is the ordinary path.
    pub(crate) fn penalty_pseudologdet_original(
        &self,
        canonical_penalties: &Arc<Vec<gam_terms::construction::CanonicalPenalty>>,
        spectra: &penalty_logdet::PenaltyUnitSpectra,
        lambdas: &[f64],
        p: usize,
    ) -> Result<Arc<penalty_logdet::PenaltyPseudologdet>, EstimationError> {
        if let Some(pld) = self.penalty_pseudologdet.get() {
            if pld.dim() != p {
                return Err(EstimationError::LayoutError(format!(
                    "shared penalty pseudo-logdet frame mismatch: cached p={}, requested p={}",
                    pld.dim(),
                    p
                )));
            }
            return Ok(Arc::clone(pld));
        }
        // `log|S|₊` is one half of the LAML ratio `½(log|H| − log|S|₊)`; the
        // other half carries the split-projected penalty, so this one must too.
        let applied = self.applied_canonical_penalties(canonical_penalties)?;
        let pld = if spectra.serves(&applied) {
            penalty_logdet::PenaltyPseudologdet::from_penalty_spectra(spectra, lambdas, p)
        } else {
            penalty_logdet::PenaltyPseudologdet::from_penalties(&applied, lambdas, p)
        };
        let pld = Arc::new(pld.map_err(EstimationError::InvalidInput)?);
        match self.penalty_pseudologdet.set(Arc::clone(&pld)) {
            Ok(()) => Ok(pld),
            // A concurrent caller initialized the cell first; both objects
            // were built from identical inputs — return the canonical winner
            // so every consumer holds literally the same factorization.
            Err(_) => Ok(Arc::clone(
                self.penalty_pseudologdet
                    .get()
                    .expect("OnceLock set raced, so it is initialized"),
            )),
        }
    }
}

impl PenalizedGeometry for EvalShared {
    fn backend_kind(&self) -> GeometryBackendKind {
        match self.geometry.geometry {
            RemlGeometry::DenseSpectral => GeometryBackendKind::DenseSpectral,
            RemlGeometry::SparseExactSpd => GeometryBackendKind::SparseExactSpd,
        }
    }
}

impl SparseRemlDecision {
    /// One-line rendering of the quantities this routing verdict was decided
    /// from, for emission beside the `backend=`/`geometry=` label itself
    /// (#2465). `nnz_x`/`nnz_h_est`/`density_h_est` read `na` on the routes
    /// that decide before the corresponding structure is measured — that
    /// absence is itself the basis, and it is what tells
    /// `penalized_hessian_too_dense` (a density genuinely measured above the
    /// threshold) apart from `design_not_sparse` and its four siblings, which
    /// never measure one.
    pub(crate) fn basis(&self) -> String {
        format!(
            "reason={} p={} nnz_x={} nnz_h_est={} density_h_est={} threshold={:.4}",
            self.reason,
            self.p,
            self.nnz_x
                .map(|value| value.to_string())
                .unwrap_or_else(|| "na".to_string()),
            self.nnz_h_upper_est
                .map(|value| value.to_string())
                .unwrap_or_else(|| "na".to_string()),
            self.density_h_upper_est
                .map(|value| format!("{value:.4}"))
                .unwrap_or_else(|| "na".to_string()),
            RemlState::SPARSE_HESSIAN_MAX_DENSITY,
        )
    }
}

/// LRU cache keyed by sanitized ρ vectors that holds compacted PIRLS results
/// for warm-starting outer line searches and revisited evaluations.
///
/// Eviction is byte-budgeted rather than entry-count-budgeted: each entry
/// records its own estimated footprint (the surviving n-length vectors plus
/// the two p×p Hessians plus per-entry overhead) and the cache evicts in
/// LRU order until the running total fits under the budget. The newest entry
/// is always kept, alone if it alone exceeds the budget, so the next
/// evaluation at its ρ (a gradient after a value) reuses the solve: the cache
/// holds at most the larger of its budget and one solve, which the evaluation
/// that produced it held anyway.
pub(crate) struct PirlsLruCache {
    // Stored tuple: (compacted result, last-touched clock, estimated bytes).
    pub(crate) map: HashMap<Vec<u64>, (Arc<PirlsResult>, u64, usize)>,
    /// The entries of `map` that are seed-independent solves, each with the
    /// inner problem it solved (#4595): a cold solve, from no warm start and no
    /// first-step Gram, that reached a certified minimum.
    /// Such a solve is a function of its key and that problem alone, so an outer
    /// restart that forgets the search path may keep it (see
    /// [`Self::retain_seed_independent`]).
    pub(crate) seed_independent: HashMap<Vec<u64>, InnerProblemIdentity>,
    pub(crate) byte_budget: usize,
    pub(crate) current_bytes: usize,
    pub(crate) clock: u64,
}

/// Everything besides ρ that an inner solve at ρ, and the outer evaluation built
/// on it, read and that can change while one `RemlState` lives (#4595).
///
/// The design, response, prior weights, offset, bounds and constraints are fixed
/// for a state's life, and a penalty surface is replaced only through
/// `reset_surface`, which clears every cache itself; the penalty list is still
/// held by identity so an entry can never outlive the surface it was solved on.
/// What remains mutable is listed here and compared exactly (`PartialEq`, bits
/// for the scalars), never hashed, so two equal identities are the same problem.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct InnerProblemIdentity {
    /// The frozen λ-search nuisance scalars (negative-binomial θ, Tweedie φ,
    /// Gamma shape, Beta precision, dispersion), as bits; zero is "not frozen".
    pub(crate) frozen_scales: [u64; 5],
    pub(crate) mixture_link: Option<gam_problem::MixtureLinkState>,
    pub(crate) beta_logistic: Option<BetaLogisticState>,
    /// Student-t `(σ, ν)` as bits, for a Student-t likelihood.
    pub(crate) student_t: Option<(u64, u64)>,
    pub(crate) rho_prior: gam_problem::RhoPrior,
    /// The #784 block correction's admission, decision, latch and value band:
    /// they change the criterion an outer evaluation prices.
    pub(crate) block_correction: (
        usize,
        BlockCorrectionDecision,
        Option<BlockQuadratureLatch>,
        Option<u64>,
    ),
    pub(crate) penalties: PenaltySurfaceIdentity,
}

/// An `Arc` compared by allocation, and held so the allocation cannot be reused
/// while the comparison is still possible.
#[derive(Clone)]
pub(crate) struct ArcIdentity<T>(pub(crate) Arc<T>);

impl<T> std::fmt::Debug for ArcIdentity<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ArcIdentity({:p})", Arc::as_ptr(&self.0))
    }
}

impl<T> PartialEq for ArcIdentity<T> {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

pub(crate) type PenaltySurfaceIdentity =
    ArcIdentity<Vec<gam_terms::construction::CanonicalPenalty>>;

impl PirlsLruCache {
    pub(crate) fn new(byte_budget: usize) -> Self {
        Self {
            map: HashMap::new(),
            seed_independent: HashMap::new(),
            byte_budget: byte_budget.max(1),
            current_bytes: 0,
            clock: 0,
        }
    }

    pub(crate) fn get(&mut self, key: &Vec<u64>) -> Option<Arc<PirlsResult>> {
        if let Some(entry) = self.map.get_mut(key) {
            self.clock += 1;
            entry.1 = self.clock;
            Some(entry.0.clone())
        } else {
            None
        }
    }

    /// Insert a solve at `key`, recording it as a seed-independent solve of
    /// `seed_independent_problem` when it is one.
    pub(crate) fn insert_with_provenance(
        &mut self,
        key: Vec<u64>,
        value: Arc<PirlsResult>,
        seed_independent_problem: Option<InnerProblemIdentity>,
    ) {
        self.clock += 1;
        let bytes = pirls_result_cache_bytes(&value);
        if let Some((_, _, prev_bytes)) = self.map.remove(&key) {
            self.current_bytes = self.current_bytes.saturating_sub(prev_bytes);
        }
        self.seed_independent.remove(&key);
        while !self.map.is_empty() && self.current_bytes + bytes > self.byte_budget {
            let evict_key = self
                .map
                .iter()
                .min_by_key(|(_, (_, ts, _))| *ts)
                .map(|(k, _)| k.clone());
            match evict_key {
                Some(k) => {
                    if let Some((_, _, evict_bytes)) = self.map.remove(&k) {
                        self.current_bytes = self.current_bytes.saturating_sub(evict_bytes);
                    }
                    self.seed_independent.remove(&k);
                }
                None => break,
            }
        }
        self.current_bytes += bytes;
        if let Some(problem) = seed_independent_problem {
            self.seed_independent.insert(key.clone(), problem);
        }
        self.map.insert(key, (value, self.clock, bytes));
    }

    /// Whether the entry at `key` is a seed-independent solve of `problem`.
    pub(crate) fn is_seed_independent_solve_of(
        &self,
        key: &[u64],
        problem: &InnerProblemIdentity,
    ) -> bool {
        self.map.contains_key(key)
            && self
                .seed_independent
                .get(key)
                .is_some_and(|solved| solved == problem)
    }

    /// Drop every entry but the seed-independent solves of `problem` (#4595).
    ///
    /// An outer restart forgets the search path so that nothing it evaluates
    /// depends on where an earlier search walked. A warm-started entry does:
    /// its β came from that walk. A seed-independent solve of the current
    /// problem does not: it is exactly what the restart's own cold solve at
    /// that key computes, so keeping it replays the same computation instead
    /// of repeating it.
    pub(crate) fn retain_seed_independent(&mut self, problem: &InnerProblemIdentity) {
        let seed_independent = &self.seed_independent;
        let mut freed = 0usize;
        self.map.retain(|key, (_, _, bytes)| {
            let keep = seed_independent
                .get(key)
                .is_some_and(|solved| solved == problem);
            if !keep {
                freed += *bytes;
            }
            keep
        });
        self.current_bytes = self.current_bytes.saturating_sub(freed);
        let map = &self.map;
        self.seed_independent.retain(|key, _| map.contains_key(key));
    }

    pub(crate) fn clear(&mut self) {
        self.map.clear();
        self.seed_independent.clear();
        self.current_bytes = 0;
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct PenaltySubspaceCacheKey {
    pub(crate) penalty_matrix_fingerprint: u64,
}

pub(crate) struct PenaltySubspaceCache {
    pub(crate) entry: Option<(PenaltySubspaceCacheKey, Arc<outer_eval::PenaltySubspace>)>,
}

impl PenaltySubspaceCache {
    pub(crate) fn new() -> Self {
        Self { entry: None }
    }

    pub(crate) fn get(
        &self,
        key: &PenaltySubspaceCacheKey,
    ) -> Option<Arc<outer_eval::PenaltySubspace>> {
        self.entry
            .as_ref()
            .filter(|(cached_key, _)| cached_key == key)
            .map(|(_, value)| value.clone())
    }

    pub(crate) fn insert(
        &mut self,
        key: PenaltySubspaceCacheKey,
        value: Arc<outer_eval::PenaltySubspace>,
    ) {
        self.entry = Some((key, value));
    }

    pub(crate) fn clear(&mut self) {
        self.entry = None;
    }
}

impl PenaltySubspaceCacheKey {
    /// Build a cache key from the transformed-E matrix. `E` is hashed by exact
    /// f64 bits (column-major), so the key is bit-exact and avoids float-Hash
    /// issues. Two calls at the same `E` yield equal keys.
    pub(crate) fn from_inputs(e_transformed: &ndarray::Array2<f64>) -> Self {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        let mut hasher = DefaultHasher::new();
        e_transformed.nrows().hash(&mut hasher);
        e_transformed.ncols().hash(&mut hasher);
        for value in e_transformed.iter() {
            value.to_bits().hash(&mut hasher);
        }
        Self {
            penalty_matrix_fingerprint: hasher.finish(),
        }
    }
}

/// Byte budget of one fit's PIRLS result cache.
///
/// A cache hit saves one P-IRLS solve, and a solve costs passes over the
/// design, so the memo may hold as many bytes as the dense design it
/// memoizes and no more: at any `n` and any number of outer evaluations it is
/// one further design-sized store, or the newest solve alone where one solve
/// outgrows the design (see [`PirlsLruCache::insert_with_provenance`]). The
/// host bound is the governor's stationary per-operation ceiling rather than
/// live availability, so which evaluations hit the cache never depends on
/// what else the machine is doing (SPEC-20).
///
/// A fixed budget was pyGAM audit speed F11: 128 MiB regardless of the
/// design, so a Poisson fit at n = 1e5 with an 8.8 MB design pinned 133 MB of
/// cached solves.
pub(crate) fn pirls_cache_byte_budget(x: &DesignMatrix) -> usize {
    let host_ceiling =
        gam_runtime::resource::MemoryGovernor::global().single_materialization_cap_bytes();
    gam_runtime::resource::dense_f64_bytes(x.nrows(), x.ncols())
        .map_or(host_ceiling, |design_bytes| design_bytes.min(host_ceiling))
}

/// Estimate the in-cache footprint of a (compacted) PIRLS result.
///
/// Mirrors what `compact_for_reml_cache` keeps:
/// * six surviving n-length f64 arrays (final_eta, solveweights,
///   solveworking_response, solvemu, solve_c_array, solve_d_array);
/// * the p-length coefficient vector;
/// * the two p×p Hessians (dense or CSC sparse);
/// * the `ReparamResult` payload `s_transformed`, `qs`, `e_transformed` and
///   `u_truncated`, but not its penalties, which all evaluations share;
/// * the p-length penalized gradient, the Jeffreys row score and any
///   transformed inequality constraints;
/// * the factored root of a dense Gaussian fit.
/// A small constant overhead absorbs scalar fields, enum discriminants, and
/// the HashMap entry. Every array the entry alone owns is counted: an
/// entry that under-reports lets the cache hold many times its byte budget.
pub(crate) fn pirls_result_cache_bytes(result: &PirlsResult) -> usize {
    use std::mem::size_of;
    let n_array_elems = result.final_eta.len()
        + result.solveweights.len()
        + result.solveworking_response.len()
        + result.solvemu.len()
        + result.solve_c_array.len()
        + result.solve_d_array.len();
    let p = result.beta_transformed.0.len();
    let pen_h = symmetric_matrix_cache_bytes(&result.penalized_hessian_transformed);
    let stab_h = symmetric_matrix_cache_bytes(&result.stabilizedhessian_transformed);
    let firth = match &result.firth {
        crate::pirls::FirthDiagnostics::Inactive => 0,
        crate::pirls::FirthDiagnostics::Active { eta_score, .. } => eta_score.len(),
    };
    let constraints = result
        .linear_constraints_transformed
        .as_ref()
        .map_or(0, |constraints| constraints.a.len() + constraints.b.len());
    let small_arrays = n_array_elems
        + p
        + result.penalized_gradient_transformed.len()
        + firth
        + constraints;
    small_arrays * size_of::<f64>()
        + pen_h
        + stab_h
        + result.reparam_result.resident_bytes()
        + result.penalized_root.as_ref().map_or(0, |root| root.resident_bytes())
        + 1024
}

pub(crate) fn symmetric_matrix_cache_bytes(m: &gam_linalg::matrix::SymmetricMatrix) -> usize {
    use gam_linalg::matrix::SymmetricMatrix;
    use std::mem::size_of;
    match m {
        SymmetricMatrix::Dense(a) => a.len() * size_of::<f64>(),
        SymmetricMatrix::Sparse(s) => {
            // CSC sparse: f64 values + usize row indices + usize column pointers.
            let (symbolic, values) = s.parts();
            values.len() * (size_of::<f64>() + size_of::<usize>())
                + std::mem::size_of_val(symbolic.col_ptr())
        }
    }
}

/// Capacity (number of distinct rho-points) of the outer-eval reuse LRU.
///
/// Sized to comfortably span a binomial seed grid's local revisit window
/// (baseline + isotropic shifts + per-axis refinements) plus a few
/// line-search trial points without unbounded growth. Each slot holds one
/// `OuterEval` (a scalar cost, a length-k gradient, an optional inner-beta
/// hint, and a usually-`Unavailable` Hessian), so the footprint is tiny.
pub(crate) const OUTER_EVAL_LRU_CAPACITY: usize = 8;

/// Bounded least-recently-used cache of converged outer REML evaluations,
/// keyed by sanitized rho-bits plus the active inner-solve caps.
///
/// CORRECTNESS: the key starts with `Vec<u64>` of `f64::to_bits` (with ±0
/// canonicalized) and appends the outer P-IRLS cap. Every
/// other input to `OuterEval` — design matrix, prior weights, offset, penalty
/// structure, link state, Firth/Jeffreys configuration, and the
/// rho-prior — is immutable for the lifetime of the state that owns the cache.
/// Inner fidelity is not immutable: the search-time cap deliberately changes it.
/// Including that cap prevents a full-fidelity terminal request from
/// replaying a coarse search entry at the same rho. Distinct rho/fidelity
/// states never alias because lookups compare the full key vector.
pub(crate) struct OuterEvalLru {
    capacity: usize,
    /// Front = least-recently-used, back = most-recently-used. Each entry
    /// carries the certificate evidence its evaluation published, when the
    /// capture was armed while it ran (#3331).
    entries: std::collections::VecDeque<(
        Vec<u64>,
        OuterEval,
        Option<crate::estimate::outer_eval_capture::CertificateEvidence>,
    )>,
    /// The entries whose evaluation was built on a seed-independent inner solve,
    /// with the problem it priced (#4595); see
    /// [`PirlsLruCache::retain_seed_independent`].
    seed_independent: Vec<(Vec<u64>, InnerProblemIdentity)>,
}

impl OuterEvalLru {
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: std::collections::VecDeque::new(),
            seed_independent: Vec::new(),
        }
    }

    /// Returns a clone of the eval stored under `key`, with the certificate
    /// evidence stored beside it (`None` when its evaluation ran with the capture
    /// disarmed), promoting it to most-recently-used. A miss returns `None` so
    /// the caller recomputes — never a stale value from a different key.
    pub(crate) fn get_with_evidence(
        &mut self,
        key: &[u64],
    ) -> Option<(
        OuterEval,
        Option<crate::estimate::outer_eval_capture::CertificateEvidence>,
    )> {
        let pos = self.entries.iter().position(|(k, _, _)| k.as_slice() == key)?;
        let entry = self.entries.remove(pos)?;
        let hit = (entry.1.clone(), entry.2.clone());
        self.entries.push_back(entry);
        Some(hit)
    }

    /// Inserts (or refreshes) the eval for `key`, with the certificate evidence
    /// the evaluation published, as most-recently-used, recording it as built
    /// on a seed-independent solve of `seed_independent_problem` when it is,
    /// and evicting the least-recently-used entry once capacity is exceeded.
    pub(crate) fn insert_with_provenance(
        &mut self,
        key: Vec<u64>,
        eval: OuterEval,
        evidence: Option<crate::estimate::outer_eval_capture::CertificateEvidence>,
        seed_independent_problem: Option<InnerProblemIdentity>,
    ) {
        if let Some(pos) = self
            .entries
            .iter()
            .position(|(k, _, _)| k.as_slice() == key.as_slice())
        {
            self.entries.remove(pos);
        }
        self.seed_independent
            .retain(|(solved, _)| solved.as_slice() != key.as_slice());
        if let Some(problem) = seed_independent_problem {
            self.seed_independent.push((key.clone(), problem));
        }
        self.entries.push_back((key, eval, evidence));
        while self.entries.len() > self.capacity {
            self.entries.pop_front();
        }
        let entries = &self.entries;
        self.seed_independent
            .retain(|(solved, _)| entries.iter().any(|(k, _, _)| k == solved));
    }

    /// Drop every entry but those built on a seed-independent solve of
    /// `problem` (#4595); see [`PirlsLruCache::retain_seed_independent`].
    pub(crate) fn retain_seed_independent(&mut self, problem: &InnerProblemIdentity) {
        let seed_independent = &self.seed_independent;
        self.entries.retain(|(key, _, _)| {
            seed_independent
                .iter()
                .any(|(solved, identity)| solved == key && identity == problem)
        });
        let entries = &self.entries;
        self.seed_independent
            .retain(|(solved, _)| entries.iter().any(|(k, _, _)| k == solved));
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.seed_independent.clear();
    }
}

/// Centralized cache/memoization owner for REML evaluations.
///
/// This keeps cache-key identity, bundle reuse, and invalidation policy out of
/// the math kernels so objective/derivative routines can stay algebra-focused.
pub(crate) struct EvalCacheManager {
    pub(crate) pirls_cache: RwLock<PirlsLruCache>,
    pub(crate) penalty_subspace_cache: RwLock<PenaltySubspaceCache>,
    pub(crate) current_eval_bundle: RwLock<Option<Arc<EvalShared>>>,
    /// Bounded multi-slot LRU of converged outer evaluations keyed by the
    /// sanitized rho-bits (#1575).
    ///
    /// For a frozen `RemlState` (fixed design, prior weights, offset, penalty
    /// structure, link state, Firth/Jeffreys configuration, and rho-prior — all
    /// of which are immutable for the lifetime of the state that owns this
    /// manager and therefore the lifetime of the cache), the remaining
    /// result-determining input is `rho`: every inner solve runs at one
    /// fidelity (#3536), so a value and a gradient request at one rho share an
    /// inner mode. Line searches and certification probes revisit earlier
    /// rho-points; this LRU returns the stored cost/gradient for them instead
    /// of re-running a full n-sized P-IRLS.
    pub(crate) outer_eval_lru: RwLock<OuterEvalLru>,
    pub(crate) pirls_cache_enabled: AtomicBool,
}

impl EvalCacheManager {
    /// `pirls_cache_byte_budget` is the fit's PIRLS result-cache budget,
    /// derived once per fit by [`pirls_cache_byte_budget`].
    pub(crate) fn new(pirls_cache_byte_budget: usize) -> Self {
        Self {
            pirls_cache: RwLock::new(PirlsLruCache::new(pirls_cache_byte_budget)),
            penalty_subspace_cache: RwLock::new(PenaltySubspaceCache::new()),
            current_eval_bundle: RwLock::new(None),
            outer_eval_lru: RwLock::new(OuterEvalLru::new(OUTER_EVAL_LRU_CAPACITY)),
            pirls_cache_enabled: AtomicBool::new(true),
        }
    }

    /// Memoizing wrapper for `PenaltySubspace` construction.
    ///
    /// The penalty-subspace eigendecomposition is shape-invariant: any two
    /// outer evaluations at the same `E_transformed` produce bit-identical
    /// subspaces. The single-slot cache amortizes consecutive fixed-S queries
    /// (rank, logdet, trace) within a single outer iter.
    pub(super) fn cached_penalty_subspace<F>(
        &self,
        e_transformed: &ndarray::Array2<f64>,
        build: F,
    ) -> Result<Arc<outer_eval::PenaltySubspace>, EstimationError>
    where
        F: FnOnce() -> Result<outer_eval::PenaltySubspace, EstimationError>,
    {
        let key = PenaltySubspaceCacheKey::from_inputs(e_transformed);
        if let Some(hit) = self
            .penalty_subspace_cache
            .read()
            .expect("penalty-subspace cache lock is poisoned: a writer panicked while holding it")
            .get(&key)
        {
            return Ok(hit);
        }
        let value = Arc::new(build()?);
        self.penalty_subspace_cache
            .write()
            .expect("penalty-subspace cache lock is poisoned: a writer panicked while holding it")
            .insert(key, value.clone());
        Ok(value)
    }

    /// The cached bundle at `key`, whichever rows it carries; callers that
    /// read rows check [`EvalShared::rows`].
    pub(crate) fn cached_eval_bundle(&self, key: &Option<Vec<u64>>) -> Option<Arc<EvalShared>> {
        self.current_eval_bundle
            .read()
            .expect("current eval bundle lock is poisoned: a writer panicked while holding it")
            .as_ref()
            .filter(|bundle| bundle.matches(key))
            .cloned()
    }

    pub(crate) fn store_eval_bundle(&self, bundle: Arc<EvalShared>) {
        *self
            .current_eval_bundle
            .write()
            .expect("current eval bundle lock is poisoned: a writer panicked while holding it") =
            Some(bundle);
    }

    pub(crate) fn cached_outer_eval(&self, key: &Option<Vec<u64>>) -> Option<OuterEval> {
        let key = key.as_ref()?;
        // The LRU is the authoritative multi-slot store; it always contains the
        // most-recently-stored eval too (kept in sync by `store_outer_eval_with_provenance`), so
        // a single LRU probe subsumes the old single-slot fast path while also
        // serving revisited (non-immediate) rho-points. `get` is a tiny linear
        // scan (capacity is `OUTER_EVAL_LRU_CAPACITY`) that promotes the hit to
        // most-recently-used; hence the write lock.
        let (eval, evidence) = self
            .outer_eval_lru
            .write()
            .expect("outer-eval LRU lock is poisoned: a writer panicked while holding it")
            .get_with_evidence(key)?;
        // #3331: an evaluation answered from this cache publishes nothing on its
        // own, so a certificate armed around it read an empty window, derived no
        // standard and fell back to the solver band — at exactly the terminal
        // point an ARC stop hands it, which it evaluated moments before. The
        // stored evaluation's evidence is published back instead; an entry
        // computed while the capture was disarmed has none, and is answered by
        // evaluating again rather than by an empty window.
        if crate::estimate::outer_eval_capture::certificate_parts_capture_enabled() {
            let evidence = evidence?;
            crate::estimate::outer_eval_capture::republish_certificate_evidence(&evidence);
        }
        Some(eval)
    }

    /// Store an outer evaluation at `key`, priced on `problem` when the caller
    /// knows it: the entry is marked seed-independent when the inner solve it was
    /// built on, the PIRLS entry at the same key, is a seed-independent solve of
    /// that same problem (#4595).
    pub(crate) fn store_outer_eval_with_provenance(
        &self,
        key: &Option<Vec<u64>>,
        eval: &OuterEval,
        problem: Option<&InnerProblemIdentity>,
    ) {
        if let Some(key) = key.clone() {
            let seed_independent = problem
                .filter(|problem| {
                    self.pirls_cache
                        .read()
                        .expect("PIRLS result cache lock poisoned")
                        .is_seed_independent_solve_of(&key, problem)
                })
                .cloned();
            // The evidence this evaluation published, if the capture was armed
            // while it ran, travels with it (#3331).
            let evidence = crate::estimate::outer_eval_capture::peek_certificate_evidence();
            self.outer_eval_lru
                .write()
                .expect("outer-eval LRU lock is poisoned: a writer panicked while holding it")
                .insert_with_provenance(key, eval.clone(), evidence, seed_independent);
        }
    }

    /// Forget the search path while keeping every evaluation that does not
    /// depend on it (#4595): the PIRLS entries and outer evaluations that are
    /// seed-independent solves of `problem`, and the current bundle when it was
    /// built on one. Everything else is dropped, as a full restart drops it.
    pub(crate) fn retain_seed_independent(&self, problem: &InnerProblemIdentity) {
        let mut pirls = self
            .pirls_cache
            .write()
            .expect("PIRLS result cache lock poisoned");
        pirls.retain_seed_independent(problem);
        let mut bundle = self
            .current_eval_bundle
            .write()
            .expect("current eval bundle lock is poisoned: a writer panicked while holding it");
        let bundle_is_seed_independent = bundle.as_ref().is_some_and(|bundle| {
            bundle
                .key
                .as_ref()
                .is_some_and(|key| pirls.is_seed_independent_solve_of(key, problem))
        });
        if !bundle_is_seed_independent {
            bundle.take();
        }
        drop(bundle);
        drop(pirls);
        self.outer_eval_lru
            .write()
            .expect("outer-eval LRU lock is poisoned: a writer panicked while holding it")
            .retain_seed_independent(problem);
    }

    pub(crate) fn invalidate_eval_bundle(&self) {
        self.current_eval_bundle
            .write()
            .expect("current eval bundle lock is poisoned: a writer panicked while holding it")
            .take();
        self.outer_eval_lru
            .write()
            .expect("outer-eval LRU lock is poisoned: a writer panicked while holding it")
            .clear();
    }

    pub(crate) fn clear_eval_and_factor_caches(&self) {
        self.invalidate_eval_bundle();
        self.penalty_subspace_cache
            .write()
            .expect("penalty-subspace cache lock is poisoned: a writer panicked while holding it")
            .clear();
    }
}

/// Reusable scratch/runtime memory that should not be part of mathematical
/// state invariants.
pub(crate) struct RemlArena {
    pub(crate) cost_eval_count: RwLock<u64>,
    /// Number of *actual* full-n inner P-IRLS solves performed (#1575).
    ///
    /// Distinct from `cost_eval_count`, which counts every outer cost/gradient
    /// REQUEST including single-slot cache hits and prior short-circuits. This
    /// counts only the cache-missing `prepare_eval_bundlewithkey` calls — i.e.
    /// the genuinely expensive `O(n·p²)` inner solves the #1575 slowdown is
    /// about ("~150 outer cost evals each running a full n-sized P-IRLS"). A
    /// healthy warm-started fit performs roughly 2 inner solves per outer
    /// cost-eval (one value, one gradient/Hessian), so a large ratio between
    /// the two signals broken warm-starting or duplicate solving. This is pure
    /// observability: it never feeds back into the optimization and changes no
    /// fitted value.
    pub(crate) inner_pirls_solve_count: AtomicU64,
}

impl RemlArena {
    pub(crate) fn new() -> Self {
        Self {
            cost_eval_count: RwLock::new(0),
            inner_pirls_solve_count: AtomicU64::new(0),
        }
    }
}

/// The ρ at which a fit decides the #784 block-local correction's admission,
/// which [`RemlState::block_correction_admission`] then freezes for the fit
/// (#2748, #1082).
///
/// A fixed-ρ evaluation publishes the ρ it is handed, so it decides there, at
/// its first evaluation whose skewness verdict engages. A search publishes its
/// certified optimum, and deciding at whichever ρ it evaluates first made the
/// fitted criterion a function of the start. On
/// `gam_tensor_te_2d_poisson_matches_mgcv` the verdict engaged at the first
/// evaluation (`max|γ| = 0.238` against `τ = 0.126`) and not at the Laplace
/// optimum (`0.066`), so that latch integrated an `m = 8` block at every one of
/// 132 later inner solutions for a correction the published ρ declines (cluster
/// run). A search therefore prices the Laplace criterion, decides once at
/// its certified optimum, and either declines there or latches and continues
/// the corrected search from that optimum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BlockCorrectionDecision {
    /// Decided at the first evaluation whose verdict engages (a fixed-ρ caller).
    AtFirstEngagedEvaluation,
    /// A search is running on the Laplace criterion: the correction is zero and
    /// nothing latches.
    DeferredToOptimum,
    /// The next evaluation, at the search's certified optimum, decides.
    DecidingAtOptimum,
    /// The verdict declined at the certified optimum: zero for the fit.
    DeclinedAtOptimum,
    /// Admitted at the certified optimum and latched.
    AdmittedAtOptimum,
}

/// The #784 block quadrature latched beside the admission (#2623). The block
/// marginal is integrated axis by axis, with a mixed-axis part over the pairs and
/// triples of axes that need one, and both keep the rule they were admitted on. Every
/// later evaluation integrates on these rules, so the criterion is one fixed rule's value at every ρ and its
/// gradient is that rule's derivative (#2748).
///
/// The block itself is latched as its SPECTRAL POSITIONS: the ranks, in the
/// ascending eigenvalue order of the penalized Hessian, of the directions the
/// admission integrated (a rank, so it does not depend on which order the
/// criterion's eigensolver returns its pairs in). Each later ρ takes the eigenvectors at those
/// positions, so axis `r`'s rule stays attached to the direction it was
/// certified on, and the block moves with ρ as continuously as the
/// eigenvectors at those positions do (continuously away from an eigenvalue
/// coincidence with a neighbouring position, steeply near an avoided one).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct BlockQuadratureLatch {
    pub(crate) block_positions: Vec<usize>,
    pub(crate) pieces: Vec<LatchedPieceRule>,
    pub(crate) coupled: Arc<outer_eval::CoupledSets>,
}

/// One latched piece of a #784 block. The variant is the rule, so a consumer that
/// rebuilds a piece's nodes (a second-order pass, an audit) must name which rule it
/// rebuilds rather than read a node count as a Gauss–Hermite order.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum LatchedPieceRule {
    /// A tensor Gauss–Hermite rule of these per-axis orders, with the paired-rule
    /// errors measured at admission: the certificate every later evaluation at those
    /// orders carries, since the paired error switches nothing once they are latched.
    /// A one-axis piece whose target is truncated (a positive-domain link) is always
    /// integrated here, by the truncated-normal transport of its Gauss–Hermite rule.
    GaussHermite {
        axis_orders: Vec<usize>,
        certified_axis_errors: Vec<f64>,
    },
    /// One axis, integrated by the composite Gauss–Kronrod rule on the partition the
    /// admission adapted, in the logistic image of the standardized axis `z = √λ·t`
    /// oriented so its standardized skewness is positive.
    Composite {
        breakpoints: Vec<gam_problem::laplace_sampler_contract::AxisBreakpoint>,
    },
}

pub(crate) struct RemlState<'a> {
    pub(crate) y: ArrayView1<'a, f64>,
    pub(crate) x: DesignMatrix,
    pub(crate) weights: ArrayView1<'a, f64>,
    pub(crate) offset: Array1<f64>,
    /// Canonicalized block-local penalties with pre-computed roots.
    /// This is the single canonical penalty representation — no full-width
    /// `rank × p` roots are stored separately.
    pub(crate) canonical_penalties: Arc<Vec<gam_terms::construction::CanonicalPenalty>>,
    pub(crate) reparam_invariant: ReparamInvariant,
    pub(crate) sparse_penalty_block_count: usize,
    pub(crate) p: usize,
    pub(crate) config: Arc<RemlConfig>,
    pub(crate) runtime_mixture_link_state: Option<gam_problem::MixtureLinkState>,
    pub(crate) runtime_beta_logistic_state: Option<BetaLogisticState>,
    pub(crate) nullspace_dims: Vec<usize>,
    pub(crate) coefficient_lower_bounds: Option<Array1<f64>>,
    pub(crate) linear_constraints: Option<crate::pirls::LinearInequalityConstraints>,
    /// Explicit prior on log smoothing parameters used by the REML/LAML objective.
    pub(crate) rho_prior: gam_problem::RhoPrior,

    pub(crate) cache_manager: EvalCacheManager,
    pub(crate) arena: RemlArena,
    pub(crate) warm_start_beta: RwLock<Option<Coefficients>>,
    /// The ρ `warm_start_beta` was solved at, stored with it in the persistent
    /// record.
    pub(crate) warm_start_rho: RwLock<Option<Array1<f64>>>,
    /// The #784 block-local correction's ADMISSION, frozen for the fit: `0` is
    /// "not yet admitted anywhere", `m + 1` is "admitted, with a block of `m`
    /// curvature-heavy directions" (#2748).
    ///
    /// The correction used to be admitted or declined by predicates evaluated
    /// at ρ — a skewness threshold `τ(n_eff)`, a quadrature-resolution test,
    /// and a block-dimension cap. A criterion term switched on and off by a
    /// function of ρ is not a function of ρ: it has a jump of the FULL `|Δ_b|`
    /// across every switching surface, and the outer search descends onto one,
    /// because the ON region's minimum is on its boundary. Measured on
    /// `haberman_5yr` (#2748): `max|γ| = 0.125` against `τ = 0.125` at the
    /// refused checkpoint, `V` jumping `1.744282e2 → 1.744593e2` — exactly
    /// `Δ_b = 3.1144e-2` — between two adjacent line-search trial points while
    /// `|g| = 2.045e-2`. No sufficient-decrease test can pass across a jump
    /// larger than `c₁·α·|gᵀd|` for any `α`, so `StepSizeTooSmall after 50
    /// attempt(s)` is the only reachable outcome.
    ///
    /// Freezing the admission is what makes the spliced objective a function.
    /// It also keeps the spliced GRADIENT exact: the four channels differentiate
    /// `Δ_b` at a FIXED block, and any admission that depends on ρ contributes
    /// a `∂Δ_b/∂(admission)·∂(admission)/∂ρ` term the channels do not carry —
    /// the same objective↔gradient desync this site already declines the splice
    /// over for ψ coordinates and for the Beta family.
    ///
    /// Latched on FIRST admission rather than at the first evaluation, so a fit
    /// whose correction never engages is bit-identical to the pre-#2748 fit and
    /// a fit that engaged consistently keeps the same block it always had; only
    /// the fits that were toggling change.
    ///
    /// WHERE that admission is decided is [`Self::block_correction_decision`]
    /// (#1082).
    pub(crate) block_correction_admission: AtomicUsize,
    /// The ρ at which [`Self::block_correction_admission`] is decided (#1082); see
    /// [`BlockCorrectionDecision`].
    pub(crate) block_correction_decision: std::sync::Mutex<BlockCorrectionDecision>,
    /// The per-axis Gauss–Hermite orders latched beside
    /// [`Self::block_correction_admission`] (#2623). They are selected once, at
    /// admission, as the smallest orders whose paired differences resolve
    /// `min(|Δ_b|, 1/n_eff²)`, and held for the fit, so the nodes, and with them
    /// the value, gradient and moments, are one measure at every ρ. Whether the
    /// block is integrated axis by axis is latched with them, for the same reason.
    pub(crate) block_correction_axis_orders: std::sync::Mutex<Option<BlockQuadratureLatch>>,
    /// The certificate's own value resolution `band_f` at the ρ where the
    /// correction's admission is decided (#3004): the error the evaluated `V`
    /// already carries there, from its channels, its inner factor and its inner
    /// mode's residual.
    ///
    /// It is the ORDER TARGET. The quadrature exists to remove a term of the
    /// criterion, and the criterion is read only through a certificate that
    /// cannot distinguish two values closer than `band_f`, so a rule resolving
    /// `Δ_b` below `band_f` buys no decision anywhere. `None` until the
    /// admission supplies it, and a correction that reaches its order search
    /// without one DECLINES: its own error would then be charged into `band_f`
    /// against a target nothing derived.
    pub(crate) block_correction_value_band: std::sync::Mutex<Option<f64>>,
    pub(crate) block_corrections: outer_eval::BlockCorrectionStore,
    pub(crate) warm_start_enabled: AtomicBool,
    /// Inner-PIRLS feedback signal driven by `execute_pirls_if_needed` after
    /// each inner solve: the iteration count at which the inner Newton
    /// stopped, and whether it converged. The outer bridges read
    /// `last_inner_converged` (through `InnerProgressFeedback`) so a
    /// stationarity certificate is never issued at a non-converged inner
    /// mode; `last_inner_iters == 0` means no solve has reported yet. The
    /// outer never uses them to limit the inner iteration budget (#3536).
    /// Default 0 / false.
    pub(crate) last_inner_iters: Arc<AtomicUsize>,
    pub(crate) last_inner_converged: Arc<AtomicBool>,

    /// The negative-binomial `θ` every inner solve holds, bit-packed `f64`
    /// (`f64::to_bits`), `0` before it is set: the inner solve must not move a `θ`
    /// the criterion is a function of (#1082). The standard fit's search over
    /// `(ρ, ln θ)` sets it at each trial point; a caller that searches ρ alone
    /// gets the maximum-likelihood `θ` at its first converged solve. Reset on
    /// `reset_surface`.
    pub(crate) frozen_negbin_theta: Arc<AtomicU64>,

    /// Tweedie exponential-dispersion `phi` frozen for the smoothing-parameter
    /// (λ) search (#1477), bit-packed `f64` (`f64::to_bits`). `0` (the default)
    /// signals "not yet frozen". On the first λ-search inner solve
    /// of an estimated-φ Tweedie fit, the converged-η Pearson `phî` is captured
    /// once and stored here; every subsequent λ-search evaluation pins the inner
    /// solve to this value via
    /// `GlmLikelihoodSpec::with_tweedie_phi_frozen_for_search`, so the REML
    /// criterion `F(ρ) = REML(ρ, φ_frozen)` is a stationary function of ρ. The
    /// Tweedie LAML omits the `phi`-dependent saddlepoint normalizer, so a `phi`
    /// drifting with each warm-start η lets the criterion reward dispersion
    /// inflation and rail a double-penalty null-space `λ` to the box bound (the
    /// #1477 boundary blow-up). The single final reported fit still
    /// Pearson-refreshes `phi` at the converged η. Reset on `reset_surface`.
    pub(crate) frozen_tweedie_phi: Arc<AtomicU64>,

    /// Gamma shape `k = 1/φ` frozen for the smoothing-parameter (λ) search
    /// (#1074), bit-packed `f64` (`f64::to_bits`). `0` (the default) signals
    /// "not yet frozen". On the first λ-search inner solve of an
    /// estimated-shape Gamma fit, the seed's converged-η MLE `k̂` is captured
    /// once and stored here; every subsequent λ-search evaluation pins the inner
    /// solve to this value via
    /// `GlmLikelihoodSpec::with_gamma_shape_frozen_for_search`, so the REML
    /// criterion `F(ρ) = REML(ρ, k_frozen)` is a stationary function of ρ. With
    /// `k` estimated the inner solver re-derives it from each warm-start η, and
    /// because the Gamma working weight is `W = prior·k` and the
    /// omitting-constants log-likelihood is `−k·½D`, a `k` swinging with η makes
    /// BOTH the curvature `H = k·XᵀX + λS` and the data-fit `k·½D` jump with ρ —
    /// the criterion grows deterministic spikes that floor the projected
    /// gradient and rail `λ` to the over-smoothed corner (the #1074 te/Gamma
    /// tensor under-recovery). The single final reported fit still ML-refreshes
    /// `k` at the converged η. Reset on `reset_surface`.
    pub(crate) frozen_gamma_shape: Arc<AtomicU64>,

    /// Beta-regression precision `phi` frozen for the smoothing-parameter (λ)
    /// search (#2369), bit-packed `f64` (`f64::to_bits`). `0` (the default)
    /// signals "not yet frozen". On the first λ-search inner solve
    /// of an estimated-φ Beta fit, the seed's converged-η Pearson `phî` is
    /// captured once and stored here; every subsequent λ-search evaluation pins
    /// the inner solve to this value via
    /// `GlmLikelihoodSpec::with_beta_phi_frozen_for_search`, so the REML
    /// criterion `F(ρ) = REML(ρ, φ_frozen)` is a stationary function of ρ. With
    /// `phi` estimated the inner solver re-derives it from each warm-start η, and
    /// because the Beta precision does not factor out of the digamma mean score
    /// `∂ℓ/∂β = φ·Σ xᵢ(y*ᵢ − μ*ᵢ)`, a `phi` swinging with η makes both β̂(ρ) and
    /// the REML data-fit / log-det terms jump with ρ while the analytic outer
    /// gradient holds `phi` fixed — the projected gradient floors above tolerance
    /// and the optimizer refuses ("NOT STATIONARY"), the family-unusable #2369
    /// signature, identical to the sibling Gamma/Tweedie/NB drift. The single
    /// final reported fit still Pearson-refreshes `phi` at the converged η. Reset
    /// on `reset_surface`.
    pub(crate) frozen_beta_phi: Arc<AtomicU64>,

    /// Gaussian (non-identity link) / inverse Gaussian dispersion `phi` frozen
    /// for the λ search, bit-packed `f64`; `0` means "not yet frozen". Captured
    /// once as the converged-η MLE `Σwd/Σw` and applied via
    /// `GlmLikelihoodSpec::with_dispersion_phi_frozen_for_search`, exactly like
    /// [`Self::frozen_tweedie_phi`]; the final reported fit refreshes it.
    pub(crate) frozen_dispersion_phi: Arc<AtomicU64>,

    /// Precomputed `(XᵀWX, XᵀW(y − offset))` for the Gaussian + Identity
    /// outer REML loop, populated once before the outer optimizer when the
    /// family / link / constraint preconditions hold and the design supports
    /// the Identity short-circuit at `pirls.rs:6237`. When present, each
    /// inner `solve_penalized_least_squares_implicit` reads these matrices
    /// instead of restreaming the O(N·p²) GEMM and O(N·p) matvec per outer
    /// iteration — the penalty `λ·S` is still added per-λ.
    ///
    /// Invalidated jointly with the design in `reset_surface`.
    pub(crate) gaussian_fixed_cache: RwLock<Option<Arc<crate::pirls::GaussianFixedCache>>>,
    /// Once-built row placeholders for fixed-design Gaussian value-only
    /// evaluations. These rows depend only on the immutable
    /// `(offset, y, weights, link)` surface, so every distinct rho probe can
    /// share them while its exact deviance/score comes from the Gaussian
    /// sufficient statistics. Full derivative/final-fit evaluations never
    /// consume this slot and continue to materialize their exact `X beta`
    /// rows (#2435).
    pub(crate) gaussian_cost_only_frozen_rows:
        RwLock<Option<Arc<crate::pirls::GaussianFrozenRows>>>,
    /// Previous successful non-Gaussian fixed-design data-fit Gram `XᵀWX` in
    /// the conditioned original frame, keyed to `warm_start_beta`.
    ///
    /// When the next outer trial uses a flat warm start, its first PIRLS
    /// curvature build evaluates at the same `η = Xβ` as the previous converged
    /// solve, so the Hessian weights and `XᵀWX` are identical. Reusing this
    /// original-frame Gram skips one dense `O(n·p²)` pass per warm-started
    /// trial while still letting later PIRLS iterations restream the moving
    /// weights.
    ///
    /// The cached dense `p×p` Gram is coupled to a [`MemoryGovernor`] ledger
    /// reservation ([`gam_runtime::resource::Governed`]) so a long-lived cache
    /// entry never holds dense bytes off-ledger; a reservation refusal under
    /// joint pressure skips caching (the streamed path remains available).
    pub(crate) flat_glm_first_step_gram:
        RwLock<Option<gam_runtime::resource::Governed<Arc<ndarray::Array2<f64>>>>>,
    /// #1033: memoized fit-invariant O(n) response/weight scalars.
    ///
    /// `gaussian_weight_log_sum_half` (`½·Σ log wᵢ`),
    /// `gaussian_dp_floor_scale` (which also reads the fixed offset), the
    /// positive-weight observation count, and `rho_weight_anchor`
    /// (`mean(log wᵢ)`) are pure functions of the borrowed `(y, weights)` —
    /// fields `reset_surface` NEVER reassigns — so they are constant for the
    /// whole life of the `RemlState`. Memoizing them once per fit keeps every
    /// subsequent outer trial in coefficient space. Plain scalar closures, no
    /// rayon inside `get_or_init` (no deadlock trap).
    pub(crate) gaussian_weight_log_sum_half_cache: std::sync::OnceLock<f64>,
    pub(crate) gaussian_dp_floor_scale_cache: std::sync::OnceLock<f64>,
    /// The log scale `RemlState::scale_log_normalizer` was last asked at, as bits, and its value.
    pub(crate) scale_log_normalizer_cache: std::sync::Mutex<Option<(u64, f64)>>,
    pub(crate) positive_weight_observation_count_cache: std::sync::OnceLock<usize>,
    pub(crate) rho_weight_anchor_cache: std::sync::OnceLock<f64>,
    /// Each penalty block's structural rank, which every evaluation's `log|Sλ|₊`
    /// reads, for the list in `canonical_penalties`. See [`Self::penalty_unit_spectra`].
    pub(crate) penalty_unit_spectra: RwLock<Option<Arc<penalty_logdet::PenaltyUnitSpectra>>>,
}
