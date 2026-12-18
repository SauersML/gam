use crate::EstimationError;
use crate::basis::{analyze_penalty_block, coupled_coefficients};
use crate::smooth::PenaltyStructureHint;
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Par, Side};
use gam_linalg::faer_ndarray::{FaerLinalgError, FaerSvd};
use gam_math::roundoff::CompensatedSum;
use ndarray::{ArcArray2, Array1, Array2, ArrayView1, ArrayView2, Axis, CowArray, Ix2, s};
use rayon::iter::{IntoParallelIterator, IntoParallelRefIterator, ParallelIterator};
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::OnceLock;

pub(crate) fn array_to_faer<S: ndarray::Data<Elem = f64>>(
    array: &ndarray::ArrayBase<S, ndarray::Ix2>,
) -> Mat<f64> {
    let (rows, cols) = array.dim();
    Mat::from_fn(rows, cols, |i, j| array[[i, j]])
}

/// `tr(S⁺ RᵀR)` for the block `S = U diag(d) Uᵀ`, contracted through the root: each term is
/// `u_lᵀ RᵀR u_l / d_l = ‖R u_l‖² / d_l`, so `RᵀR` itself is never formed.
fn trace_through_root(root: &Mat<f64>, spectrum: &FlooredSpectrum) -> f64 {
    let mut projected = Mat::<f64>::zeros(root.nrows(), spectrum.eigenvalues.len());
    matmul(
        projected.as_mut(),
        Accum::Replace,
        root.as_ref(),
        spectrum.rotation.as_ref(),
        1.0,
        Par::Seq,
    );
    let mut trace = CompensatedSum::default();
    for (l, &eigenvalue) in spectrum.eigenvalues.iter().enumerate() {
        let mut diag_ll = CompensatedSum::default();
        for i in 0..root.nrows() {
            let v = projected[(i, l)];
            diag_ll.add(v * v);
        }
        trace.add(diag_ll.value() / eigenvalue);
    }
    trace.value()
}

pub fn trace_reduced_penalty_covariance(
    reduced_penalty: &Array2<f64>,
    covariance_basis: &Array2<f64>,
) -> f64 {
    assert_eq!(
        reduced_penalty.dim(),
        covariance_basis.dim(),
        "trace_reduced_penalty_covariance dimension mismatch"
    );
    let r = covariance_basis.nrows();
    let mut trace = CompensatedSum::default();
    for i in 0..r {
        for j in 0..r {
            trace.add(covariance_basis[[i, j]] * reduced_penalty[[j, i]]);
        }
    }
    trace.value()
}

pub fn trace_penalty_covariance_in_orthogonal_basis(
    matrix: &Array2<f64>,
    orthogonal: &Array2<f64>,
    covariance_basis: &Array2<f64>,
) -> f64 {
    let reduced = gam_linalg::faer_ndarray::fast_ab(
        &gam_linalg::faer_ndarray::fast_atb(orthogonal, matrix),
        orthogonal,
    );
    trace_reduced_penalty_covariance(&reduced, covariance_basis)
}

/// The eigenvalues of a penalty, those inside the band set to 0. One below it, or one that is not
/// finite, is an error: a penalty is never repaired here.
///
/// The band is the error of the decomposition, `p·ε·max|λ|`, plus `assembly_band`, the caller's
/// bound on the error of the matrix itself ([`gam_linalg::roundoff::resolved_eigenvalue_band`]). An
/// eigenvalue inside it can be 0, whatever its sign. The rank counts by the same rule, so what is 0
/// here counts as free there (#4057). At an extreme λ the matrix has large errors, and
/// `assembly_band` grows with them (#1619).
fn classify_eigenvalues_strict(
    eigenvalues: &mut [f64],
    assembly_band: f64,
    context: &str,
) -> Result<(), EstimationError> {
    let mut scale = 0.0_f64;
    for (idx, &val) in eigenvalues.iter().enumerate() {
        if !val.is_finite() {
            return Err(EstimationError::PenaltySpectrumNonFinite {
                context: context.to_string(),
                index: idx,
                value: val,
            });
        }
        scale = scale.max(val.abs());
    }

    let tolerance = gam_linalg::roundoff::resolved_eigenvalue_band(eigenvalues, assembly_band);

    for (idx, val) in eigenvalues.iter_mut().enumerate() {
        if val.abs() <= tolerance {
            *val = 0.0;
        } else if *val < 0.0 {
            return Err(EstimationError::PenaltySpectrumIndefinite {
                context: context.to_string(),
                index: idx,
                value: *val,
                tolerance,
                scale,
            });
        }
    }
    Ok(())
}

/// Refuses a split `[Q_p | Q_n]` that is off by more than roundoff.
///
/// The two parts must be orthogonal. No penalty may keep a larger share `‖R_k Q_n‖² / ‖R_k‖²` of
/// its root on the null directions than `tolerance`, the bound of
/// [`balanced_null_leakage_tolerance`]: a larger share means that the roots and the operator the
/// split was read from disagree (#1802). `energies` holds, for each penalty, its index, its
/// energy on `Q_n` and its whole energy.
fn refuse_inconsistent_split(
    q_pen: &Array2<f64>,
    q_null: &Array2<f64>,
    energies: &[(usize, f64, f64)],
    tolerance: f64,
) -> Result<(), EstimationError> {
    let (mut worst, mut share) = (0usize, 0.0_f64);
    for &(index, null, whole) in energies {
        if whole > 0.0 && null / whole > share {
            (worst, share) = (index, null / whole);
        }
    }
    let cross = gam_linalg::faer_ndarray::fast_atb(q_pen, q_null)
        .iter()
        .fold(0.0_f64, |largest, value| largest.max(value.abs()));
    if share <= tolerance && cross <= 1e-10 {
        return Ok(());
    }
    Err(EstimationError::LayoutError(format!(
        "Reparameterization subspace split is inconsistent: penalty {worst} keeps a share \
         {share:.3e} of its root on the null directions, where roundoff leaves at most \
         {tolerance:.3e}; max |Qp'Qn| {cross:.3e}"
    )))
}

/// Result of the stable reparameterization algorithm from Wood (2011) Appendix B
#[derive(Clone)]
pub struct ReparamResult {
    /// Penalty matrix in TRANSFORMED coefficient coordinates.
    ///
    /// This must be compatible with `beta_transformed` and `X_transformed = X * Qs`.
    pub s_transformed: Array2<f64>,
    /// Log-determinant of the penalty matrix (stable computation)
    pub log_det: f64,
    /// First derivatives of log-determinant w.r.t. log-smoothing parameters
    pub det1: Array1<f64>,
    /// Orthogonal transformation matrix Qs
    pub qs: Array2<f64>,
    /// The roots in the transformed frame, before anything is projected. They are those of each
    /// `S_k`, and not of what the Hessian holds: a rotated root keeps a small share on the free
    /// directions. With a Hessian that carries `s_transformed` goes
    /// [`ReparamResult::applied_penalties`].
    pub canonical_transformed: Vec<CanonicalPenalty>,
    /// Lambda-dependent penalty square root in TRANSFORMED coordinates (rank x p matrix).
    /// This is used for applying the actual penalty in the least squares solve.
    pub e_transformed: Array2<f64>,
    /// The free directions of all penalties together, `p × (p − rank)`, in the transformed frame
    /// (after `Qs`), like `canonical_transformed` and `beta_transformed`.
    pub u_truncated: Array2<f64>,
}

/// The coefficients in which a penalty is written. The free directions are stored in the
/// transformed ones, so a penalty in the original ones needs them rotated by `Qs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PenaltyFrame {
    Original,
    Transformed,
}

/// The directions that a reparameterization leaves free at every λ, in both frames (#2454).
///
/// The model applies `S̃(λ) = EᵀE`, which keeps the resolved directions of the balanced penalty
/// alone. The inner solve, the Hessian `H = −∇²ℓ + S̃` and the energy `‖E β̂‖²` are all made of it.
/// A single `S_k` can have a share in a direction that `S̃` leaves free, and there it would be
/// another penalty:
///
/// 1. `½ λ_k β̂ᵀS_kβ̂` charges `β̂` where it is free and so of the size 1. That puts a term `c·λ`
///    into the slope of the criterion, which turns its sign at a large λ.
/// 2. `−½ log|Σ λ_k S_k|₊` counts more directions than `½ log|H|` can ever fill. The criterion then
///    has a slope of `½(rank(S̃) − rank(S))` per unit of ρ and no optimum.
///
/// With `Π` the projection on the other directions, `Σ_k λ_k Π S_k Π = S̃(λ)`, and as `Π` does not
/// depend on λ, `∂S̃/∂ρ_k = λ_k Π S_k Π`. So one penalty serves the value, the scores, the traces,
/// `log|S|₊` with its rank, and the Hessian of the criterion.
///
/// A basis of `None` means that nothing is free, and each projection is the identity.
#[derive(Clone, Debug)]
pub struct PenaltyNullSplit {
    transformed: Option<Array2<f64>>,
    original: Option<Array2<f64>>,
}

impl PenaltyNullSplit {
    /// The identity split: nothing is declared null, every projection is a
    /// no-op. This is what a penalty system with no dense reparameterization
    /// (Kronecker marginal grids, sparse-native identity frames) carries.
    pub fn identity() -> Self {
        Self {
            transformed: None,
            original: None,
        }
    }

    /// The number of declared-null directions, or 0 for the identity split.
    pub fn declared_null_dim(&self) -> usize {
        self.transformed.as_ref().map_or(0, |n| n.ncols())
    }

    /// The declared-null basis in `frame`, if this split declares anything.
    pub fn basis(&self, frame: PenaltyFrame) -> Option<&Array2<f64>> {
        match frame {
            PenaltyFrame::Original => self.original.as_ref(),
            PenaltyFrame::Transformed => self.transformed.as_ref(),
        }
    }

    /// `Π S_k Π` for a penalty in `frame`. Where nothing is free, or the sizes differ, it is the
    /// penalty itself.
    pub fn project_canonical(
        &self,
        penalty: &CanonicalPenalty,
        frame: PenaltyFrame,
    ) -> Result<CanonicalPenalty, EstimationError> {
        Ok(self
            .projected_canonical(penalty, frame)?
            .unwrap_or_else(|| penalty.clone()))
    }

    /// [`Self::project_canonical`], returning `None` where the projection
    /// leaves `penalty` as it is.
    pub fn projected_canonical(
        &self,
        penalty: &CanonicalPenalty,
        frame: PenaltyFrame,
    ) -> Result<Option<CanonicalPenalty>, EstimationError> {
        match self.basis(frame) {
            Some(n) if n.nrows() == penalty.total_dim => {
                penalty.projected_out_of_null_directions(n.view())
            }
            _ => Ok(None),
        }
    }

    /// `Π S_k Π` for a solver-side penalty coordinate expressed in `frame`.
    pub fn project_coordinate(
        &self,
        coord: &gam_problem::PenaltyCoordinate,
        frame: PenaltyFrame,
    ) -> gam_problem::PenaltyCoordinate {
        match self.basis(frame) {
            Some(n) if n.nrows() == coord.dim() => coord.project_out_null_directions(n.view()),
            _ => coord.clone(),
        }
    }
}

impl ReparamResult {
    /// The free directions in both frames: `u_truncated` in the transformed one and
    /// `Qs · u_truncated` in the original one.
    pub fn null_split(&self) -> PenaltyNullSplit {
        let u = &self.u_truncated;
        if u.ncols() == 0 || u.nrows() == 0 {
            return PenaltyNullSplit::identity();
        }
        let qs = &self.qs;
        let original = if qs.nrows() == u.nrows() && qs.ncols() == u.nrows() {
            qs.dot(u)
        } else {
            // No usable `Qs`: the frames coincide (sparse-native / identity
            // reparameterization) or the shapes are inconsistent, in which case
            // `project` declines on the dimension check anyway.
            u.clone()
        };
        PenaltyNullSplit {
            transformed: Some(u.clone()),
            original: Some(original),
        }
    }

    /// The penalties that the criterion applies, in the transformed frame: `S̃_k = Π S_k Π`
    /// (#2454). Their sum `Σ_k λ_k S̃_k` is `s_transformed`, and `∂S̃/∂ρ_k = λ_k S̃_k`.
    ///
    /// Everything beside a Hessian with `s_transformed` reads its penalties here:
    /// `λ_k tr(H⁻¹S̃_k)`, `H − S̃`, `H⁻¹λ_k S̃_k β̂`, `log|S̃|₊` and its derivatives. For
    /// `y ~ s(x) + s(x, g, bs='fs')` at `λ = 2e12` the share of the raw roots on free directions
    /// was 8.9e4 beside a curvature of the data of 121, and the trace 6.09e4 in place of 20.01
    /// (#2901).
    pub fn applied_penalties(&self) -> Result<Vec<CanonicalPenalty>, EstimationError> {
        let split = self.null_split();
        self.canonical_transformed
            .iter()
            .map(|penalty| split.project_canonical(penalty, PenaltyFrame::Transformed))
            .collect()
    }

    /// Bytes this reparameterization alone owns on the heap. The penalties are shared: every
    /// evaluation of one set of penalties holds the same storage.
    pub fn resident_bytes(&self) -> usize {
        let owned = self.s_transformed.len()
            + self.det1.len()
            + self.qs.len()
            + self.e_transformed.len()
            + self.u_truncated.len();
        owned * std::mem::size_of::<f64>()
    }
}

// ---------------------------------------------------------------------------
// CanonicalPenalty — block-local processed penalty for the solver
// ---------------------------------------------------------------------------

/// A penalty as its root `rank × block_dim` on a range of columns, so that work on it takes
/// `O(block_dim²)` and not `O(p²)`.
#[derive(Clone)]
pub struct CanonicalPenalty {
    /// `S_k = rootᵀ·root`, with `rank × block_dim` or `rank × p` entries. Shared, because every
    /// evaluation of the criterion hands the penalties on, and the root of a random effect is
    /// `levels × levels`.
    pub root: ArcArray2<f64>,
    /// Column range in the global coefficient vector [start..end).
    /// For dense penalties this is `0..p`.
    pub col_range: std::ops::Range<usize>,
    /// Full parameter dimension p.
    pub total_dim: usize,
    /// Structural nullity of the local penalty.
    pub nullity: usize,
    /// `rootᵀ·root`, worked out once. It has to be this product and not the matrix the root was
    /// made from: the reparameterization reads its directions from here and checks them on the
    /// roots, up to the rounding of the product.
    pub local: ArcArray2<f64>,
    /// Positive eigenvalues of the local penalty matrix (length = rank).
    /// Cached at construction time for REML logdet block-factored paths.
    pub positive_eigenvalues: Vec<f64>,
}

/// A [`CanonicalPenalty`] on some coefficients.
pub struct PenaltyOnColumns<'a> {
    /// Where those that the penalty has a column for lie among them.
    pub place: Range<usize>,
    /// The rows of its root that act on them.
    pub root: CowArray<'a, f64, Ix2>,
    /// The block of its matrix on them.
    pub local: CowArray<'a, f64, Ix2>,
}

impl std::fmt::Debug for CanonicalPenalty {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CanonicalPenalty")
            .field(
                "root",
                &format_args!("{}×{}", self.root.nrows(), self.root.ncols()),
            )
            .field("col_range", &self.col_range)
            .field("total_dim", &self.total_dim)
            .field("nullity", &self.nullity)
            .field(
                "local",
                &format_args!("{}×{}", self.local.nrows(), self.local.ncols()),
            )
            .field("positive_eigenvalues", &self.positive_eigenvalues)
            .finish()
    }
}

impl CanonicalPenalty {
    /// `S = RᵀR` on the columns `col_range`, from its root `R`.
    fn from_block_root(
        root: Array2<f64>,
        col_range: std::ops::Range<usize>,
        total_dim: usize,
        nullity: usize,
        positive_eigenvalues: Vec<f64>,
    ) -> Self {
        let local = root.t().dot(&root);
        Self {
            root: root.into_shared(),
            col_range,
            total_dim,
            nullity,
            local: local.into_shared(),
            positive_eigenvalues,
        }
    }

    /// A full-width penalty from a `rank x p` root, without its eigenvalues.
    pub fn from_dense_root(root: Array2<f64>, p: usize) -> Self {
        Self::from_root_on(root, 0..p, p)
    }

    /// [`Self::from_dense_root`] of a root on the columns `col_range` of `p`.
    pub fn from_root_on(root: Array2<f64>, col_range: std::ops::Range<usize>, p: usize) -> Self {
        Self::from_block_root(root, col_range, p, 0, Vec::new())
    }

    /// Embed the block-local root into a full-width `rank × total_dim` matrix.
    /// For dense penalties (col_range = 0..p), returns the root unchanged.
    pub fn full_width_root(&self) -> Array2<f64> {
        if self.col_range.start == 0 && self.col_range.end == self.total_dim {
            return self.root.to_owned();
        }
        let rank = self.root.nrows();
        let mut full = Array2::<f64>::zeros((rank, self.total_dim));
        full.slice_mut(ndarray::s![.., self.col_range.clone()])
            .assign(&self.root);
        full
    }

    /// Numerical rank of this penalty.
    pub fn rank(&self) -> usize {
        self.root.nrows()
    }

    /// The penalty on some coefficients, given as ascending `columns` of the model, or `None`
    /// where it is zero there.
    pub fn on_columns(&self, columns: &[usize]) -> Option<PenaltyOnColumns<'_>> {
        let before = |end: usize| columns.partition_point(|&column| column < end);
        let place = before(self.col_range.start)..before(self.col_range.end);
        if place.len() == self.col_range.len() {
            let (root, local) = (self.root.view().into(), self.local.view().into());
            return (self.rank() > 0).then_some(PenaltyOnColumns { place, root, local });
        }
        let own: Vec<usize> =
            columns[place.clone()].iter().map(|column| column - self.col_range.start).collect();
        let root = self.root.select(Axis(1), &own);
        let acting: Vec<usize> = (0..root.nrows())
            .filter(|&row| root.row(row).iter().any(|&value| value != 0.0))
            .collect();
        (!acting.is_empty()).then(|| PenaltyOnColumns {
            place,
            root: root.select(Axis(0), &acting).into(),
            local: self.local.select(Axis(0), &own).select(Axis(1), &own).into(),
        })
    }

    /// Block dimension (number of columns this penalty covers).
    pub fn block_dim(&self) -> usize {
        self.col_range.len()
    }

    /// Whether this penalty is block-local (col_range != 0..total_dim).
    pub const fn is_block_local(&self) -> bool {
        self.col_range.start != 0 || self.col_range.end != self.total_dim
    }

    /// Return a reference to the cached local penalty matrix.
    /// Shape: `block_dim x block_dim`.
    pub fn local_ref(&self) -> &ArcArray2<f64> {
        &self.local
    }

    /// Return an owned copy of the local penalty matrix.
    /// Prefer `local_ref()` when a reference suffices.
    pub fn local_penalty(&self) -> Array2<f64> {
        self.local.to_owned()
    }

    /// Accumulate lambda * S_k into a pre-allocated `p x p` target matrix.
    /// Only touches the block [col_range × col_range].
    pub fn accumulate_weighted(&self, target: &mut Array2<f64>, lambda: f64) {
        if lambda == 0.0 || self.rank() == 0 {
            return;
        }
        let r = &self.col_range;
        target
            .slice_mut(s![r.start..r.end, r.start..r.end])
            .scaled_add(lambda, &self.local);
    }

    /// Compute `scale * v^T S_k v` (quadratic form).
    /// Only reads `v[start..end]` — O(rank × block_dim) not O(rank × p).
    pub fn quadratic(&self, v: &Array1<f64>, scale: f64) -> f64 {
        if self.rank() == 0 || scale == 0.0 {
            return 0.0;
        }
        let v_block = v.slice(s![self.col_range.start..self.col_range.end]);
        let rv = self.root.dot(&v_block);
        scale * rv.dot(&rv)
    }

    /// `Π S_k Π` with `Π = I − N Nᵀ`, for orthonormal free directions `N` in this penalty's own
    /// coefficients ([`PenaltyNullSplit`], #2454).
    ///
    /// It is the penalty itself where `‖R N‖_max ≤ ‖R‖_max · ε · p`: its root then has no share in
    /// `N` beyond its rounding. That is the usual case.
    ///
    /// Otherwise a root on a block stays on it if `N` does, and `local` and `positive_eigenvalues`
    /// are made from the new root, so that `Σ positive_eigenvalues = tr(Π S_k Π)`.
    pub fn project_out_null_directions(
        &self,
        null_basis: ndarray::ArrayView2<'_, f64>,
    ) -> Result<Self, EstimationError> {
        Ok(self
            .projected_out_of_null_directions(null_basis)?
            .unwrap_or_else(|| self.clone()))
    }

    /// [`Self::project_out_null_directions`], returning `None` where that
    /// returns the penalty itself, so a caller that keeps the original need
    /// not copy its root to learn that nothing moved.
    pub fn projected_out_of_null_directions(
        &self,
        null_basis: ndarray::ArrayView2<'_, f64>,
    ) -> Result<Option<Self>, EstimationError> {
        use gam_problem::ProjectedBlockRoot;
        if null_basis.ncols() == 0 || self.rank() == 0 {
            return Ok(None);
        }
        if null_basis.nrows() != self.total_dim {
            return Err(EstimationError::LayoutError(format!(
                "CanonicalPenalty::project_out_null_directions: null-basis row count {} does \
                 not match the penalty's total dimension {}",
                null_basis.nrows(),
                self.total_dim
            )));
        }
        let projected = gam_problem::project_block_root_out_of_null_directions(
            self.root.view(),
            self.col_range.start,
            self.col_range.end,
            self.total_dim,
            null_basis,
        );
        // How much the projection actually moved, against the root's own
        // representation noise.
        let root_scale = self.root.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        if projected.moved() <= root_scale * f64::EPSILON * (self.total_dim as f64) {
            return Ok(None);
        }

        let (root, col_range) = match projected {
            ProjectedBlockRoot::Unchanged => return Ok(None),
            ProjectedBlockRoot::BlockLocal { block, .. } => (block, self.col_range.clone()),
            ProjectedBlockRoot::FullWidth { root, .. } => (root, 0..self.total_dim),
        };
        // The squares of the root's singular values keep more digits of the small ones than the
        // eigenvalues of `local`, for less work.
        let positive_eigenvalues = match root.svd(false, false) {
            Ok((_, singular_values, _)) => {
                let mut eigs = vec![0.0_f64; root.nrows()];
                for (slot, &sigma) in eigs.iter_mut().zip(singular_values.iter()) {
                    *slot = sigma * sigma;
                }
                eigs
            }
            Err(error) => {
                return Err(EstimationError::LayoutError(format!(
                    "CanonicalPenalty::project_out_null_directions: SVD of the projected root \
                     failed: {error:?}"
                )));
            }
        };
        // The projection can only remove curvature, so the block's nullity
        // can only grow; the honest floor is what it already declared.
        Ok(Some(Self::from_block_root(
            root,
            col_range,
            self.total_dim,
            self.nullity,
            positive_eigenvalues,
        )))
    }

    /// Convert to a PenaltyCoordinate for the unified REML evaluator.
    pub fn to_penalty_coordinate(&self) -> gam_problem::PenaltyCoordinate {
        use gam_problem::PenaltyCoordinate;
        if self.is_block_local() {
            PenaltyCoordinate::from_block_root(
                self.root.to_owned(),
                self.col_range.start,
                self.col_range.end,
                self.total_dim,
            )
        } else {
            PenaltyCoordinate::from_dense_root(self.root.to_owned())
        }
    }
}

/// The canonical form of a penalty, `None` where it charges nothing, for `O(block_dim³)` work. Its
/// free directions are counted on its spectrum. Whoever holds the number that the basis declares
/// calls [`canonicalize_penalty_spec_declared`].
pub fn canonicalize_penalty_spec(
    spec: &crate::PenaltySpec,
    p: usize,
    idx: usize,
    context: &str,
) -> Result<Option<CanonicalPenalty>, EstimationError> {
    canonicalize_penalty_spec_declared(spec, p, idx, 0, context)
}

/// [`canonicalize_penalty_spec`] with the number of free directions that the basis declares, 0 for
/// none.
///
/// A basis knows them as a theorem, but its matrix can have a small ridge on them: that of a Duchon
/// spline has `√ε` on its slopes, far above the rounding, so that a rank would count them as
/// charged. The criterion then has them in `log|S|₊` from the first unit of ρ, and in `½ log|H|`
/// only after `ln(1/√ε) ≈ 18` units. In between it falls by ½ for each unit, λ climbs, and the term
/// ends with fewer degrees of freedom than it has free directions (gam#1561).
///
/// So the rank is `resolved.min(block_dim − declared)`, as in
/// [`gam_problem::structural_penalty_root`], and the smallest eigenvalues go first. A declaration
/// never adds a direction, because a penalty can lose rank to the data as well (a collinear
/// covariate, a level without rows). More than the block has are an error. Directions of negative
/// curvature, which the Duchon kernels have in high dimensions, are in no root and are not free.
pub fn canonicalize_penalty_spec_declared(
    spec: &crate::PenaltySpec,
    p: usize,
    idx: usize,
    declared_nullity: usize,
    context: &str,
) -> Result<Option<CanonicalPenalty>, EstimationError> {
    crate::validate_penalty_spec_shape(idx, spec, p, context)?;
    let col_range = spec.col_range(p);
    let block_dim = col_range.len();
    if let Some(scale) = penalty_spec_ridge(spec) {
        if scale <= 0.0 {
            return Ok(None);
        }
        return Ok(Some(CanonicalPenalty {
            root: Array2::from_diag_elem(block_dim, scale.sqrt()).into_shared(),
            col_range,
            total_dim: p,
            nullity: 0,
            local: penalty_spec_local_matrix(spec).into_shared(),
            positive_eigenvalues: vec![scale; block_dim],
        }));
    }

    let analysis = penalty_spec_spectrum(spec, idx, context)?;
    if analysis.rank == 0 {
        log::trace!("{context}: penalty block idx={idx} has numerical rank zero and is dropped");
        return Ok(None);
    }
    let measured_nullity = analysis.nullity;
    if declared_nullity > block_dim {
        crate::bail_invalid_estim!(
            "{context}: penalty block idx={idx} of dimension {block_dim} is declared to \
             annihilate {declared_nullity} direction(s); a declared null space cannot exceed \
             the block it is declared on (the block resolves {measured_nullity})"
        );
    }
    let mut kept: Vec<usize> =
        (0..block_dim).filter(|&i| analysis.eigenvalues[i] > analysis.rank_tol).collect();
    kept.sort_by(|&a, &b| analysis.eigenvalues[b].total_cmp(&analysis.eigenvalues[a]));
    let removed = declared_nullity.saturating_sub(measured_nullity);
    kept.truncate(analysis.rank.saturating_sub(removed));
    if kept.is_empty() {
        log::trace!("{context}: penalty block idx={idx} is declared wholly null and is dropped");
        return Ok(None);
    }
    if analysis.negative_dim > 0 {
        log::trace!(
            "{context}: penalty block idx={idx} has {} direction(s) of negative curvature, \
             which are neither rooted nor null",
            analysis.negative_dim
        );
    }
    let nullity = measured_nullity + analysis.rank - kept.len();
    let (root, positive_eigenvalues) = spectral_root(&analysis, &kept);
    Ok(Some(CanonicalPenalty::from_block_root(
        root,
        col_range,
        p,
        nullity,
        positive_eigenvalues,
    )))
}

/// The root `R` of a block on the eigenpairs `kept`, one row `√λ·vᵀ` each, and their eigenvalues.
fn spectral_root(
    analysis: &crate::basis::CanonicalPenaltyBlock,
    kept: &[usize],
) -> (Array2<f64>, Vec<f64>) {
    let mut root = Array2::zeros((kept.len(), analysis.eigenvectors.nrows()));
    let mut eigenvalues = Vec::with_capacity(kept.len());
    for (mut row, &i) in root.rows_mut().into_iter().zip(kept) {
        let eigenvalue = analysis.eigenvalues[i];
        row.assign(&(&analysis.eigenvectors.column(i) * eigenvalue.sqrt()));
        eigenvalues.push(eigenvalue);
    }
    (root, eigenvalues)
}

/// The canonical forms of the penalties that charge something, with the numbers of their free
/// directions. `nullspace_dims` has what the design declares for each
/// ([`canonicalize_penalty_spec_declared`]).
pub fn canonicalize_penalty_specs(
    specs: &[crate::PenaltySpec],
    nullspace_dims: &[usize],
    p: usize,
    context: &str,
) -> Result<(Vec<CanonicalPenalty>, Vec<usize>), EstimationError> {
    if specs.len() != nullspace_dims.len() {
        crate::bail_invalid_estim!(
            "{context}: nullspace_dims length mismatch: penalties={}, nullspace_dims={}",
            specs.len(),
            nullspace_dims.len()
        );
    }

    let mut active = Vec::with_capacity(specs.len());
    let mut active_nullspace = Vec::with_capacity(specs.len());
    for (idx, spec) in specs.iter().enumerate() {
        if let Some(canonical) =
            canonicalize_penalty_spec_declared(spec, p, idx, nullspace_dims[idx], context)?
        {
            active_nullspace.push(nullspace_dims[idx]);
            active.push(canonical);
        }
    }
    Ok((active, active_nullspace))
}

/// The rank of each penalty, for a fit whose penalties change with the length scales.
///
/// A matrix counts its eigenvalues above `p·ε·‖S‖₂`
/// ([`gam_linalg::roundoff::resolved_eigenvalue_count`]), and a ridge has the rank of its root. The
/// fit counts once, at its first length scales, and gets all later penalties from
/// [`canonicalize_penalty_specs_at_frozen_ranks`].
pub fn penalty_structural_ranks_at_rounding_band(
    specs: &[crate::PenaltySpec],
    p: usize,
    context: &str,
) -> Result<Vec<usize>, EstimationError> {
    let mut ranks = Vec::with_capacity(specs.len());
    for (idx, spec) in specs.iter().enumerate() {
        if penalty_spec_ridge(spec).is_some() {
            ranks.push(
                canonicalize_penalty_spec(spec, p, idx, context)?
                    .map_or(0, |canonical| canonical.root.nrows()),
            );
            continue;
        }
        crate::validate_penalty_spec_shape(idx, spec, p, context)?;
        // A factor resolves `max(m,n)·ε` of its largest singular value, its square only `√(p·ε)`.
        // The count on the matrix of a Matérn penalty changed with κ for that reason, and the rank
        // from here could not be had at another κ (gam#2959, gam#1561). A penalty without a factor
        // is its matrix.
        if let Some(factor) = penalty_spec_energy_factor(spec) {
            ranks.push(penalty_spec_factor_partition(factor, idx, context)?.rank);
            continue;
        }
        let eigenvalues = penalty_spec_spectrum(spec, idx, context)?.eigenvalues.to_vec();
        ranks.push(gam_linalg::roundoff::resolved_eigenvalue_count(&eigenvalues, 0.0));
    }
    Ok(ranks)
}

/// The canonical forms of the penalties at ranks that stay the same for the whole fit, without
/// those of rank 0.
///
/// [`canonicalize_penalty_spec`] takes the eigenvalues above a cutoff. When one of them crosses it
/// as a length scale moves, the penalty loses or gains a piece between two close trials. For a
/// periodic Matérn smooth the criterion jumped from −147.4001 to −148.0976 there, and every line
/// search over that point failed.
///
/// Here each matrix gives its `frozen_ranks[idx]` largest eigenpairs, so the penalty is continuous.
/// When fewer than that are resolved, by the same count as at the start, the trial is refused
/// (`TrialPointRefused`) and never given another rank. The error says which it was: an eigenvalue
/// inside the rounding, or one clearly below 0, so that the matrix is no penalty. A ridge keeps its
/// own root, and is refused at another rank.
pub fn canonicalize_penalty_specs_at_frozen_ranks(
    specs: &[crate::PenaltySpec],
    nullspace_dims: &[usize],
    frozen_ranks: &[usize],
    p: usize,
    context: &str,
) -> Result<(Vec<CanonicalPenalty>, Vec<usize>), EstimationError> {
    if specs.len() != nullspace_dims.len() || specs.len() != frozen_ranks.len() {
        crate::bail_invalid_estim!(
            "{context}: penalty topology mismatch: penalties={}, nullspace_dims={}, frozen ranks={}",
            specs.len(),
            nullspace_dims.len(),
            frozen_ranks.len()
        );
    }
    let mut active = Vec::with_capacity(specs.len());
    let mut active_nullspace = Vec::with_capacity(specs.len());
    for (idx, spec) in specs.iter().enumerate() {
        if let Some(canonical) =
            canonicalize_penalty_spec_at_frozen_rank(spec, p, idx, frozen_ranks[idx], context)?
        {
            active_nullspace.push(nullspace_dims[idx]);
            active.push(canonical);
        }
    }
    Ok((active, active_nullspace))
}

/// The scale of a block that is a multiple of the identity, whose root needs no decomposition.
fn penalty_spec_ridge(spec: &crate::PenaltySpec) -> Option<f64> {
    match spec {
        crate::PenaltySpec::Block {
            structure_hint: Some(PenaltyStructureHint::Ridge(scale)),
            ..
        } => Some(*scale),
        _ => None,
    }
}

/// The factor `A` with `AᵀA = local`, where the penalty was built from one. A rank read from it is
/// right down to `ε` and not `√ε` (gam#3236).
fn penalty_spec_energy_factor(spec: &crate::PenaltySpec) -> Option<&Array2<f64>> {
    match spec {
        crate::PenaltySpec::Block {
            structure_hint: Some(PenaltyStructureHint::EnergyFactor { factor, .. }),
            ..
        } => Some(factor),
        _ => None,
    }
}

/// The rank partition of a block's energy factor, with this context's name on
/// any failure.
fn penalty_spec_factor_partition(
    factor: &Array2<f64>,
    idx: usize,
    context: &str,
) -> Result<gam_linalg::roundoff::FactorRankPartition, EstimationError> {
    gam_linalg::roundoff::factor_rank_partition(factor, 0.0).map_err(|err| {
        EstimationError::InvalidInput(format!(
            "{context}: energy-factor rank partition failed at penalty {idx}: {err}"
        ))
    })
}

fn penalty_spec_local_matrix(spec: &crate::PenaltySpec) -> Array2<f64> {
    match spec {
        crate::PenaltySpec::Block { local, .. } => local.to_owned(),
        crate::PenaltySpec::Dense(matrix) => matrix.to_owned(),
    }
}

fn penalty_spec_spectrum(
    spec: &crate::PenaltySpec,
    idx: usize,
    context: &str,
) -> Result<crate::basis::CanonicalPenaltyBlock, EstimationError> {
    analyze_penalty_block(&penalty_spec_local_matrix(spec)).map_err(|err| {
        EstimationError::InvalidInput(format!(
            "{context}: the spectrum of penalty {idx} failed: {err}"
        ))
    })
}

fn canonicalize_penalty_spec_at_frozen_rank(
    spec: &crate::PenaltySpec,
    p: usize,
    idx: usize,
    frozen_rank: usize,
    context: &str,
) -> Result<Option<CanonicalPenalty>, EstimationError> {
    if penalty_spec_ridge(spec).is_some() {
        let canonical = canonicalize_penalty_spec(spec, p, idx, context)?;
        let realized_rank = canonical.as_ref().map_or(0, CanonicalPenalty::rank);
        if realized_rank != frozen_rank {
            return Err(EstimationError::TrialPointRefused {
                reason: format!(
                    "{context}: ridge penalty block idx={idx} has root rank {realized_rank} \
                     at this trial but the fit froze it at {frozen_rank}"
                ),
            });
        }
        return Ok(canonical);
    }
    crate::validate_penalty_spec_shape(idx, spec, p, context)?;
    if frozen_rank == 0 {
        return Ok(None);
    }
    let col_range = spec.col_range(p);
    let block_dim = col_range.len();
    if frozen_rank > block_dim {
        crate::bail_invalid_estim!(
            "{context}: penalty {idx} frozen at rank {frozen_rank} exceeds its block dimension {block_dim}"
        );
    }
    // From the factor, as the rank was counted. The matrix resolves half the digits, and a
    // direction that the factor has clearly can come back from it as rounding of either sign.
    // Trials close to the first one were refused for that (gam#3236, gam#2959, gam#1561).
    //
    // The root is `σᵢ·vᵢᵀ` for the leading directions and `σᵢ²` are its eigenvalues.
    if let Some(factor) = penalty_spec_energy_factor(spec) {
        let partition = penalty_spec_factor_partition(factor, idx, context)?;
        if partition.rank < frozen_rank {
            let band = gam_linalg::roundoff::factor_singular_band(
                factor.nrows(),
                factor.ncols(),
                partition.singular_values.first().copied().unwrap_or(0.0),
            );
            let smallest_kept = partition
                .singular_values
                .get(frozen_rank - 1)
                .copied()
                .unwrap_or(0.0);
            return Err(EstimationError::TrialPointRefused {
                reason: format!(
                    "{context}: penalty block idx={idx} was frozen at structural rank \
                     {frozen_rank}, but at this trial its energy factor resolves only \
                     {} singular value(s): the {frozen_rank}-th is {smallest_kept:e}, at \
                     or below the factor's own backward-error band {band:e}",
                    partition.rank
                ),
            });
        }
        let positive_eigenvalues = partition.singular_values[..frozen_rank]
            .iter()
            .map(|sigma| sigma * sigma)
            .collect();
        return Ok(Some(CanonicalPenalty::from_block_root(
            partition.root_rows(frozen_rank),
            col_range,
            p,
            block_dim - frozen_rank,
            positive_eigenvalues,
        )));
    }
    let analysis = penalty_spec_spectrum(spec, idx, context)?;
    let mut descending: Vec<usize> = (0..analysis.eigenvalues.len()).collect();
    descending.sort_by(|&a, &b| analysis.eigenvalues[b].total_cmp(&analysis.eigenvalues[a]));
    let kept = &descending[..frozen_rank];
    let smallest_kept = analysis.eigenvalues[kept[frozen_rank - 1]];
    // The count is that of the start. The eigenvalues fall, so the smallest one kept is the one to
    // look at. Inside the band its logarithm would be noise, and below it the matrix is no penalty
    // (gam#2959).
    let eigenvalues = analysis.eigenvalues.to_vec();
    let band = gam_linalg::roundoff::resolved_eigenvalue_band(&eigenvalues, 0.0);
    if gam_linalg::roundoff::resolved_eigenvalue_count(&eigenvalues, 0.0) < frozen_rank {
        let head = format!(
            "{context}: penalty block idx={idx} was frozen at structural rank {frozen_rank}, \
             but at this trial its {frozen_rank}-th largest eigenvalue {smallest_kept:e}"
        );
        // The band is this penalty block's own, not the design Gram's (gam#3344).
        let reason = if smallest_kept < -band {
            format!(
                "{head} is negative and resolved below this penalty block's own rounding \
                 band {band:e}: the block is indefinite at this trial, not unresolved, and \
                 it carries {} resolved penalized direction(s)",
                gam_linalg::roundoff::resolved_eigenvalue_count(&eigenvalues, 0.0)
            )
        } else {
            format!(
                "{head} is unresolved within this penalty block's own rounding band {band:e}"
            )
        };
        return Err(EstimationError::TrialPointRefused { reason });
    }
    let (root, positive_eigenvalues) = spectral_root(&analysis, kept);
    Ok(Some(CanonicalPenalty::from_block_root(
        root,
        col_range,
        p,
        block_dim - frozen_rank,
        positive_eigenvalues,
    )))
}

/// The most coefficients for which penalties with overlapping columns are decomposed together, as
/// one dense matrix. More are an error.
pub(crate) const OVERLAPPING_PENALTY_DENSE_FALLBACK_MAX_P: usize = 4096;

/// `B = Σ_k S_k / ‖S_k‖_F`, from which the rank of all penalties together is read, with a bound on
/// its rounding.
///
/// The reparameterization finds the free directions on its spectrum, and `−½ log|S(λ)|₊` has to
/// count just the others: every difference in rank is a slope of ½ in some `ρ_k` with no optimum.
/// The rank of the plain sum `Σ_k S_k` is another one. A penalty that is small beside its
/// neighbours, such as a ridge on free directions beside a Matérn penalty, can be above one cutoff
/// and below the other (gam#2454: 10 against 9). With each penalty at the same size the rank
/// belongs to their supports and not to their scales.
///
/// A direction is charged if its eigenvalue is above `d·ε·max|λ|` plus [`Self::assembly_band`].
/// [`balanced_penalty_structural_rank`] and [`precompute_reparam_invariant_from_canonical`] ask the
/// same function on the same blocks (#4057).
pub struct BalancedPenalty {
    /// `B`, over the block's own columns.
    pub matrix: Array2<f64>,
    /// A bound on the norm of the error of `B`, whose parts are products `S_k = R_kᵀR_k`.
    ///
    /// An entry of such a product with `d_k` rows is off by up to `γ_{d_k}·(|R_k|ᵀ|R_k|)`. Dividing
    /// by `‖S_k‖_F` rounds once more, and adding `K` parts `K − 1` times. The bound
    /// `Σ_k γ_{d_k+K+1}·|R_k|ᵀ|R_k| / ‖S_k‖_F` for the entries is a positive matrix, so its norm,
    /// and that of the error, is at most its trace `Σ_k γ_{d_k+K+1}·tr(S_k)/‖S_k‖_F`
    /// (`gam_linalg::roundoff::weighted_gram_assembly_band`). The rounding of `1/‖S_k‖_F` itself
    /// moves no eigenvalue over 0.
    pub assembly_band: f64,
}

/// Assemble [`BalancedPenalty`] on `p_total` columns. Components with zero
/// Frobenius norm carry no structure and are skipped.
pub fn balanced_penalty_sum<'a, I>(components: I, p_total: usize) -> BalancedPenalty
where
    I: IntoIterator<Item = (ArrayView2<'a, f64>, std::ops::Range<usize>)>,
{
    let kept: Vec<(ArrayView2<'a, f64>, std::ops::Range<usize>, f64)> = components
        .into_iter()
        .filter_map(|(local, range)| {
            let frob_norm = local.iter().map(|&x| x * x).sum::<f64>().sqrt();
            (frob_norm > 0.0).then_some((local, range, frob_norm))
        })
        .collect();
    let additions = kept.len().saturating_sub(1);
    let mut matrix = Array2::<f64>::zeros((p_total, p_total));
    let mut assembly_band = 0.0_f64;
    for (local, range, frob_norm) in &kept {
        let scale = 1.0 / frob_norm;
        for i in 0..local.nrows() {
            for j in 0..local.ncols() {
                matrix[[range.start + i, range.start + j]] += scale * local[[i, j]];
            }
        }
        let trace: f64 = local.diag().iter().map(|value| value.abs()).sum();
        // Gram depth `d_k` (inner products of at most `d_k` root rows, `k =
        // d_k − 1 + 1`), one scale rounding, and the block's additions.
        assembly_band += gam_linalg::roundoff::weighted_gram_assembly_band(
            local.nrows(),
            2 + additions,
            trace * scale,
        );
    }
    BalancedPenalty {
        matrix,
        assembly_band,
    }
}

/// One block of the balanced penalty operator's partition: the components
/// whose column ranges are exactly `col_range` (or, when two distinct ranges
/// overlap, every component on one global block), assembled over the block.
struct BalancedPenaltyBlock {
    col_range: Range<usize>,
    /// Indices of the member components, in input order.
    members: Vec<usize>,
    balanced: BalancedPenalty,
    /// Every member is diagonal, so `B` is and its spectrum is its diagonal.
    diagonal: bool,
}

/// The blocks of `B` as `(columns, penalties)`, and whether any two overlap. A penalty without an
/// entry has no block. Where some overlap, everything is one block.
fn balanced_penalty_groups(
    components: &[(ArrayView2<'_, f64>, Range<usize>)],
    p_total: usize,
) -> (Vec<(Range<usize>, Vec<usize>)>, bool) {
    let mut groups: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    for (index, (local, range)) in components.iter().enumerate() {
        if local.iter().any(|&value| value != 0.0) {
            groups.entry((range.start, range.end)).or_default().push(index);
        }
    }
    // Sorted by start: a range overlaps an earlier one iff it starts before the
    // furthest end seen so far (a running maximum, since a short range nested in
    // a long one does not bound the ranges after it).
    let mut furthest_end = 0usize;
    let mut overlapping = false;
    for &(start, end) in groups.keys() {
        if start < furthest_end {
            overlapping = true;
            break;
        }
        furthest_end = furthest_end.max(end);
    }
    if overlapping {
        let mut members: Vec<usize> = groups.into_values().flatten().collect();
        members.sort_unstable();
        return (vec![(0..p_total, members)], true);
    }
    (
        groups
            .into_iter()
            .map(|((start, end), members)| (start..end, members))
            .collect(),
        false,
    )
}

/// Assemble one group of [`balanced_penalty_groups`] over its own columns.
fn balanced_penalty_block(
    components: &[(ArrayView2<'_, f64>, Range<usize>)],
    col_range: Range<usize>,
    members: Vec<usize>,
) -> BalancedPenaltyBlock {
    let offset = col_range.start;
    let balanced = balanced_penalty_sum(
        members.iter().map(|&index| {
            let (local, member_range) = &components[index];
            (
                local.view(),
                (member_range.start - offset)..(member_range.end - offset),
            )
        }),
        col_range.len(),
    );
    let diagonal = members
        .iter()
        .all(|&index| is_diagonal(components[index].0.view()));
    BalancedPenaltyBlock {
        col_range,
        members,
        balanced,
        diagonal,
    }
}

/// How much of its root, `‖R_k Q̂_n‖² / ‖R_k‖²`, a penalty can have on the `null_count` free
/// directions `Q̂_n` that were computed with the band `resolved_band`.
///
/// For a computed pair `(λ̂, q̂)` both `|λ̂|` and `‖B̂q̂ − λ̂q̂‖` are at most the band, and so is
/// `‖B − B̂‖`. So `q̂ᵀBq̂ ≤ 2·band·‖q̂‖²`. As `S_k/‖S_k‖_F ≼ B` and `‖S_k‖_F ≤ tr(S_k) = ‖R_k‖²`,
/// the exact share is at most `2·n·band·‖q̂‖²`. The product `R_k Q̂` adds an error of up to
/// `γ_d·√n·‖R_k‖`, and `‖q̂‖² ≤ 1 + γ_d`. Together that is `(1 + γ_d)·(√(2·n·band) + γ_d·√n)²`.
/// With a larger share the roots and `B` don't belong together.
fn balanced_null_leakage_tolerance(block_dim: usize, null_count: usize, resolved_band: f64) -> f64 {
    if null_count == 0 {
        return 0.0;
    }
    let gamma = gam_linalg::roundoff::accumulation_growth(block_dim);
    let n = null_count as f64;
    let amplitude = (2.0 * n * resolved_band).sqrt() + gamma * n.sqrt();
    (1.0 + gamma) * amplitude * amplitude
}

/// The eigenpairs of a balanced block on some of its coefficients, which no penalty couples to the
/// others.
struct BalancedPart {
    /// Columns of the block, ascending.
    columns: Vec<usize>,
    eigenvalues: Vec<f64>,
    /// `None` where they are the coordinate vectors.
    vectors: Option<Mat<f64>>,
}

impl BalancedPart {
    fn vector_entry(&self, row: usize, index: usize) -> f64 {
        match &self.vectors {
            Some(vectors) => vectors[(row, index)],
            None => f64::from(u8::from(row == index)),
        }
    }
}

/// The spectrum of a block of `B`, one part for each set of coefficients that its penalties couple.
/// The curves of the levels of `bs="fs"` are such sets: `G` levels of `q` coefficients take `G·q³`
/// work and not `(G·q)³`.
///
/// Every rank is read from [`all_eigenvalues`] of these parts, with one band.
fn balanced_block_parts(
    block: &BalancedPenaltyBlock,
) -> Result<Vec<BalancedPart>, EstimationError> {
    let matrix = &block.balanced.matrix;
    if matrix.iter().any(|value| !value.is_finite()) {
        crate::bail_invalid_estim!(
            "balanced penalty block {:?} contains non-finite entries",
            block.col_range
        );
    }
    if block.diagonal {
        let columns = (0..matrix.nrows()).collect();
        let eigenvalues = matrix.diag().to_vec();
        return Ok(vec![BalancedPart { columns, eigenvalues, vectors: None }]);
    }
    // Averaged with its transpose, so that both triangles count.
    let symmetric = (matrix + &matrix.t()) * 0.5;
    let decompose = |columns: Vec<usize>| -> Result<BalancedPart, EstimationError> {
        let part = Mat::from_fn(columns.len(), columns.len(), |i, j| {
            symmetric[[columns[i], columns[j]]]
        });
        let (values, vectors) =
            gam_linalg::faer_ndarray::self_adjoint_evd(part.as_ref(), Side::Lower).map_err(
                |err| {
                    EstimationError::EigendecompositionFailed(FaerLinalgError::SelfAdjointEigen(err))
                },
            )?;
        let eigenvalues = (0..values.dim()).map(|index| values[index]).collect();
        Ok(BalancedPart { columns, eigenvalues, vectors: Some(vectors) })
    };
    coupled_coefficients(&symmetric).into_iter().map(decompose).collect()
}

fn all_eigenvalues(parts: &[BalancedPart]) -> Vec<f64> {
    parts.iter().flat_map(|part| part.eigenvalues.iter().copied()).collect()
}

/// Coefficients that penalties couple to no others.
#[derive(Clone, Debug)]
pub struct CoupledCoefficients {
    /// Ascending.
    pub columns: Vec<usize>,
    /// The structural rank of the penalties on them.
    pub rank: usize,
}

/// The rank of several penalties together: the eigenvalues of each block of `B` above its band. It
/// is the one that [`precompute_reparam_invariant_from_canonical`] finds with the same calls, and
/// that `log|S(λ)|₊` has to have. An eigenvalue clearly below 0 isn't counted here, and refused
/// there.
pub fn balanced_penalty_structural_rank<'a, I>(
    components: I,
    p_total: usize,
) -> Result<usize, EstimationError>
where
    I: IntoIterator<Item = (ArrayView2<'a, f64>, std::ops::Range<usize>)>,
{
    let sets = balanced_penalty_sets(components, p_total)?;
    Ok(sets.iter().map(|set| set.rank).sum())
}

/// The sets of coefficients that the components couple, each with its share of
/// [`balanced_penalty_structural_rank`]. A block of diagonal components is one set. A coefficient
/// that no component penalizes may be missing.
pub fn balanced_penalty_sets<'a, I>(
    components: I,
    p_total: usize,
) -> Result<Vec<CoupledCoefficients>, EstimationError>
where
    I: IntoIterator<Item = (ArrayView2<'a, f64>, std::ops::Range<usize>)>,
{
    let components: Vec<(ArrayView2<'a, f64>, Range<usize>)> = components.into_iter().collect();
    let (groups, _) = balanced_penalty_groups(&components, p_total);
    let mut sets = Vec::new();
    for (col_range, members) in groups {
        let block = balanced_penalty_block(&components, col_range, members);
        let parts = balanced_block_parts(&block)?;
        let band = gam_linalg::roundoff::resolved_eigenvalue_band(
            &all_eigenvalues(&parts),
            block.balanced.assembly_band,
        );
        sets.extend(parts.into_iter().map(|part| CoupledCoefficients {
            rank: part.eigenvalues.iter().filter(|&&value| value > band).count(),
            columns: part.columns.iter().map(|column| block.col_range.start + column).collect(),
        }));
    }
    Ok(sets)
}

/// [`balanced_penalty_sets`] of the `active` ones of `penalties`, joined where one row of a root acts
/// on two of them, so that the rows of the roots divide among the sets as the coefficients do.
pub fn coupled_by_roots(
    penalties: &[CanonicalPenalty],
    active: &[usize],
    p_total: usize,
) -> Result<Vec<CoupledCoefficients>, EstimationError> {
    let matrix = |&k: &usize| (penalties[k].local.view(), penalties[k].col_range.clone());
    let sets = balanced_penalty_sets(active.iter().map(matrix), p_total)?;
    let mut set_of = vec![None; p_total];
    for (index, set) in sets.iter().enumerate() {
        for &column in &set.columns {
            set_of[column] = Some(index);
        }
    }
    let mut joined = Array2::<f64>::zeros((sets.len(), sets.len()));
    for penalty in active.iter().map(|&k| &penalties[k]) {
        for row in penalty.root.rows() {
            let of_row = row.iter().zip(&set_of[penalty.col_range.clone()]);
            let mut acting = of_row.filter_map(|(&value, &set)| set.filter(|_| value != 0.0));
            if let Some(first) = acting.next() {
                acting.for_each(|other| joined[[first.max(other), first.min(other)]] = 1.0);
            }
        }
    }
    let join = |group: Vec<usize>| {
        let mut columns: Vec<usize> =
            group.iter().flat_map(|&set| sets[set].columns.iter().copied()).collect();
        columns.sort_unstable();
        CoupledCoefficients { columns, rank: group.iter().map(|&set| sets[set].rank).sum() }
    };
    Ok(coupled_coefficients(&joined).into_iter().map(join).collect())
}

/// The eigenpairs of one penalty that [`balanced_penalty_structural_rank`] counts, in its own
/// units. For several penalties on the same columns the rank of the sum can be higher than theirs
/// together: its band is narrower, and a direction just below the band of each can be above it.
pub fn resolved_penalty_eigenpairs(
    local: ArrayView2<'_, f64>,
) -> Result<(Vec<f64>, Array2<f64>), EstimationError> {
    let dim = local.nrows();
    let norm = local.iter().map(|&x| x * x).sum::<f64>().sqrt();
    let block = balanced_penalty_block(&[(local, 0..dim)], 0..dim, vec![0]);
    let parts = balanced_block_parts(&block)?;
    let values = all_eigenvalues(&parts);
    let band =
        gam_linalg::roundoff::resolved_eigenvalue_band(&values, block.balanced.assembly_band);
    let rank = values.iter().filter(|&&value| value > band).count();
    let mut evals = Vec::with_capacity(rank);
    let mut evecs = Array2::zeros((dim, rank));
    for part in &parts {
        for (index, &value) in part.eigenvalues.iter().enumerate() {
            if value > band {
                for (row, &column) in part.columns.iter().enumerate() {
                    evecs[[column, evals.len()]] = part.vector_entry(row, index);
                }
                evals.push(norm * value);
            }
        }
    }
    Ok((evals, evecs))
}

/// Which entries of a diagonal penalty component [`resolved_penalty_eigenpairs`] keeps, read
/// off the diagonal without forming the block.
pub fn resolved_diagonal_entries(diagonal: ArrayView1<'_, f64>) -> Vec<bool> {
    let scale = 1.0 / diagonal.iter().map(|&x| x * x).sum::<f64>().sqrt();
    if !scale.is_finite() {
        return vec![false; diagonal.len()];
    }
    let values: Vec<f64> = diagonal.iter().map(|&value| scale * value).collect();
    let trace: f64 = diagonal.iter().map(|value| value.abs()).sum();
    let assembly_band =
        gam_linalg::roundoff::weighted_gram_assembly_band(diagonal.len(), 2, trace * scale);
    let band = gam_linalg::roundoff::resolved_eigenvalue_band(&values, assembly_band);
    values.iter().map(|&value| value > band).collect()
}

/// What a set of penalties fixes for every λ: the split into penalized and null directions, and
/// the penalties' roots on them.
#[derive(Clone)]
pub struct ReparamInvariant {
    /// `[Q_pen | Q_null]`, the eigenvectors of the balanced penalty with its
    /// `penalized_rank` penalized directions first, block by block.
    qs: Array2<f64>,
    penalized_rank: usize,
    /// The penalized coefficients in sets that no penalty couples.
    blocks: Vec<InvariantBlock>,
    /// The penalties in the frame of `qs`, with a dense `p × p` Gram each. Made by the first
    /// evaluation in that frame; the solve in the original frame never asks for them.
    rotated: OnceLock<Vec<CanonicalPenalty>>,
}

impl ReparamInvariant {
    fn q_null(&self) -> ArrayView2<'_, f64> {
        self.qs.slice(s![.., self.penalized_rank..])
    }

    /// `R_k Q` for each of `penalties`, the ones this invariant was made from.
    fn rotated(&self, penalties: &[CanonicalPenalty]) -> &[CanonicalPenalty] {
        if let Some(rotated) = self.rotated.get() {
            return rotated;
        }
        // Not inside `get_or_init`: a worker waiting there for its parallel parts could pick up
        // another evaluation, which would wait for the same cell.
        let rotated = penalties
            .par_iter()
            .map(|penalty| {
                let directions = self.qs.slice(s![penalty.col_range.clone(), ..]);
                let root = gam_linalg::faer_ndarray::fast_ab(&penalty.root, &directions);
                CanonicalPenalty::from_dense_root(root, self.qs.ncols())
            })
            .collect();
        self.rotated.get_or_init(|| rotated)
    }
}

/// One block of a [`ReparamInvariant`].
#[derive(Clone)]
struct InvariantBlock {
    /// Ascending.
    columns: Vec<usize>,
    /// Indices of the penalties that act on them.
    members: Vec<usize>,
    /// `block_dim × pen_rank` penalized directions of this block.
    q_pen: Array2<f64>,
    /// `block_dim × null_rank` unpenalized directions of this block.
    q_null: Array2<f64>,
    roots: PenalizedRoots,
}

/// A block's penalties on its penalized directions, in the order of `members`.
#[derive(Clone)]
enum PenalizedRoots {
    /// Every penalty is diagonal (a ridge, or the variance of a random effect), so the penalized
    /// directions are the coordinate vectors of the block-local `columns` and each penalty is its
    /// diagonal there.
    Diagonal { columns: Vec<usize>, diagonals: Vec<Vec<f64>> },
    /// `R_k Q_pen`, `rank_k × pen_rank`.
    Dense(Vec<Mat<f64>>),
}

/// `Σ_k λ_k S_k` of one block at the current λ, on the block's penalized directions.
struct WeightedBlock<'a> {
    root: WeightedRoot<'a>,
    log_det: f64,
    /// `λ_k tr(S⁺S_k)` for each member.
    det1: Vec<f64>,
}

enum WeightedRoot<'a> {
    /// The eigenvalues on the coordinate directions `columns`.
    Diagonal { columns: &'a [usize], eigenvalues: Vec<f64> },
    /// `E = diag(√d)·Uᵀ`, `pen_rank × pen_rank`, with `EᵀE = Σ_k λ_k S_k`.
    Dense(Array2<f64>),
}

impl InvariantBlock {
    fn weighted(&self, lambdas: &[f64]) -> Result<WeightedBlock<'_>, EstimationError> {
        let lambdas: Vec<f64> = self.members.iter().map(|&k| lambdas[k]).collect();
        match &self.roots {
            PenalizedRoots::Diagonal { columns, diagonals } => {
                let mut eigenvalues = vec![0.0_f64; columns.len()];
                for (diagonal, &lambda) in diagonals.iter().zip(&lambdas) {
                    for (eigenvalue, &value) in eigenvalues.iter_mut().zip(diagonal) {
                        *eigenvalue += lambda.max(0.0) * value;
                    }
                }
                // Each eigenvalue is a sum of non-negative products, exact to its own relative
                // rounding: there is no unresolved one to floor, and one that is not strictly
                // positive has a `−∞` log.
                let mut log_det = CompensatedSum::default();
                for (index, &eigenvalue) in eigenvalues.iter().enumerate() {
                    if !(eigenvalue.is_finite() && eigenvalue > 0.0) {
                        return Err(EstimationError::LayoutError(format!(
                            "Penalty pseudo-logdet has a non-finite or non-positive diagonal \
                             structural eigenvalue at index {index}: {eigenvalue:.3e}"
                        )));
                    }
                    log_det.add(eigenvalue.ln());
                }
                let trace = |diagonal: &[f64]| {
                    let mut trace = CompensatedSum::default();
                    for (&value, &eigenvalue) in diagonal.iter().zip(&eigenvalues) {
                        trace.add(value / eigenvalue);
                    }
                    trace.value()
                };
                let det1 = diagonals.iter().zip(&lambdas).map(|(d, &lambda)| lambda * trace(d));
                Ok(WeightedBlock {
                    log_det: log_det.value(),
                    det1: det1.collect(),
                    root: WeightedRoot::Diagonal { columns, eigenvalues },
                })
            }
            PenalizedRoots::Dense(roots) => {
                let rank = self.q_pen.ncols();
                let spectrum = floored_block_spectrum(roots, &lambdas, rank)?;
                let det1 = roots
                    .iter()
                    .zip(&lambdas)
                    .map(|(root, &lambda)| lambda * trace_through_root(root, &spectrum));
                Ok(WeightedBlock {
                    det1: det1.collect(),
                    log_det: spectrum.log_det,
                    root: WeightedRoot::Dense(Array2::from_shape_fn((rank, rank), |(row, col)| {
                        spectrum.eigenvalues[row].sqrt() * spectrum.rotation[(col, row)]
                    })),
                })
            }
        }
    }
}

/// Whether every off-diagonal entry of `matrix` is exactly zero.
pub fn is_diagonal(matrix: ArrayView2<'_, f64>) -> bool {
    matrix
        .indexed_iter()
        .all(|((i, j), &value)| i == j || value == 0.0)
}

/// What the penalties decide for every λ: the blocks, the spectrum of each, and which directions
/// are free. These are the calls of [`balanced_penalty_structural_rank`], so the number of the
/// others is the rank that `log|S(λ)|₊` has (#4057).
pub fn precompute_reparam_invariant_from_canonical(
    penalties: &[CanonicalPenalty],
    p_total: usize,
) -> Result<ReparamInvariant, EstimationError> {
    // A penalty with an empty root carries no penalized direction.
    let active: Vec<usize> = (0..penalties.len())
        .filter(|&index| penalties[index].rank() > 0)
        .collect();
    let components: Vec<(ArrayView2<'_, f64>, Range<usize>)> = active
        .iter()
        .map(|&index| {
            (
                penalties[index].local_ref().view(),
                penalties[index].col_range.clone(),
            )
        })
        .collect();
    let (groups, overlapping) = balanced_penalty_groups(&components, p_total);

    if overlapping && p_total > OVERLAPPING_PENALTY_DENSE_FALLBACK_MAX_P {
        // Without this guard, large-scale models with overlapping penalties allocated a full
        // p_total × p_total workspace and ran an O(p³) eigendecomposition
        // before any solver code saw the problem size.
        return Err(EstimationError::LayoutError(format!(
            "overlapping penalty reparameterization would require dense {}x{} eigendecomposition; \
             large-model dense fallback is disabled. Keep penalties structured or \
             extend the overlapping-penalty solver path",
            p_total, p_total
        )));
    }

    let context = if overlapping {
        "balanced penalty matrix"
    } else {
        "balanced penalty block"
    };
    let split_block = |(col_range, members): (Range<usize>, Vec<usize>)| -> Result<
        Vec<InvariantBlock>,
        EstimationError,
    > {
        let block = balanced_penalty_block(&components, col_range, members);
        let assembly_band = block.balanced.assembly_band;
        let parts = balanced_block_parts(&block)?;
        let mut eigenvalues = all_eigenvalues(&parts);
        let resolved_band =
            gam_linalg::roundoff::resolved_eigenvalue_band(&eigenvalues, assembly_band);
        // Same band: every eigenvalue this snaps to zero is one that is not
        // counted below, and a resolved negative one is refused.
        classify_eigenvalues_strict(&mut eigenvalues, assembly_band, context)?;
        let members: Vec<usize> = block.members.iter().map(|&member| active[member]).collect();
        let start = block.col_range.start;
        let split = |part| split_part(penalties, &members, start, part, resolved_band);
        let parts = parts.into_iter().map(split).collect::<Result<Vec<_>, _>>()?;
        Ok(parts.into_iter().flatten().collect())
    };

    // Groups come out of `balanced_penalty_groups` in column order; collecting
    // the indexed parallel iterator keeps that order while each independent
    // block is eigendecomposed concurrently.
    let blocks: Vec<Vec<InvariantBlock>> =
        groups.into_par_iter().map(split_block).collect::<Result<_, _>>()?;
    let blocks: Vec<InvariantBlock> = blocks.into_iter().flatten().collect();

    // The balanced sum is block-diagonal, so its eigenvectors are the blocks' own, embedded.
    // A column that no block covers is an unpenalized coordinate direction.
    let penalized_rank: usize = blocks.iter().map(|block| block.q_pen.ncols()).sum();
    let mut qs = Array2::zeros((p_total, p_total));
    let mut covered = vec![false; p_total];
    let (mut pen_offset, mut null_offset) = (0, penalized_rank);
    for block in &blocks {
        for (offset, local) in
            [(&mut pen_offset, &block.q_pen), (&mut null_offset, &block.q_null)]
        {
            let end = *offset + local.ncols();
            for (row, &column) in local.rows().into_iter().zip(&block.columns) {
                covered[column] = true;
                qs.slice_mut(s![column, *offset..end]).assign(&row);
            }
            *offset = end;
        }
    }
    for j in (0..p_total).filter(|&j| !covered[j]) {
        qs[[j, null_offset]] = 1.0;
        null_offset += 1;
    }

    Ok(ReparamInvariant { qs, penalized_rank, blocks, rotated: OnceLock::new() })
}

/// The penalized and the null directions of one part of a balanced block that starts at column
/// `start`, and what `members` are on them. `None` for a part that nothing penalizes.
fn split_part(
    penalties: &[CanonicalPenalty],
    members: &[usize],
    start: usize,
    part: BalancedPart,
    resolved_band: f64,
) -> Result<Option<InvariantBlock>, EstimationError> {
    let dim = part.columns.len();
    // What is not resolved from zero is zero, and keeps its order.
    let resolved = |index: usize| {
        Some(part.eigenvalues[index]).filter(|&value| value > resolved_band).unwrap_or(0.0)
    };
    let mut order: Vec<usize> = (0..dim).collect();
    order.sort_by(|&i, &j| resolved(j).total_cmp(&resolved(i)).then(i.cmp(&j)));
    let penalized_rank = order.iter().filter(|&&index| resolved(index) > 0.0).count();
    let directions = |chosen: &[usize]| {
        Array2::from_shape_fn((dim, chosen.len()), |(row, col)| part.vector_entry(row, chosen[col]))
    };
    let (pen, null) = order.split_at(penalized_rank);
    let (q_pen, q_null) = (directions(pen), directions(null));
    let columns: Vec<usize> = part.columns.iter().map(|column| start + column).collect();

    let mut acting = Vec::with_capacity(members.len());
    let mut energies = Vec::with_capacity(members.len());
    let roots = if part.vectors.is_none() {
        let mut diagonals = Vec::with_capacity(members.len());
        for &k in members {
            let (own, local) = (&penalties[k].col_range, penalties[k].local_ref());
            let entry = |&index: &usize| {
                let column = columns[index];
                if own.contains(&column) {
                    local[[column - own.start, column - own.start]]
                } else {
                    0.0
                }
            };
            energies.push((k, null.iter().map(entry).sum::<f64>(), local.diag().sum()));
            diagonals.push(pen.iter().map(entry).collect());
            acting.push(k);
        }
        PenalizedRoots::Diagonal { columns: pen.to_vec(), diagonals }
    } else {
        let mut dense = Vec::with_capacity(members.len());
        for &k in members {
            let Some(own) = penalties[k].on_columns(&columns) else { continue };
            let on = |directions: &Array2<f64>| {
                own.root.dot(&directions.slice(s![own.place.clone(), ..]))
            };
            let on_null = on(&q_null).iter().map(|v| v * v).sum::<f64>();
            energies.push((k, on_null, penalties[k].local.diag().sum()));
            dense.push(array_to_faer(&on(&q_pen)));
            acting.push(k);
        }
        PenalizedRoots::Dense(dense)
    };
    let tolerance = balanced_null_leakage_tolerance(dim, null.len(), resolved_band);
    refuse_inconsistent_split(&q_pen, &q_null, &energies, tolerance)?;
    let block = InvariantBlock { columns, members: acting, q_pen, q_null, roots };
    Ok((penalized_rank > 0).then_some(block))
}

/// `S = Σ_k λ_k S_k` at one λ with its root `E`, `log|S|₊` and the slopes of that, in the frame of
/// the solve.
///
/// The transformed frame has the coordinates `Qs = [Q_pen | Q_null]`, in which `S` is 0 outside its
/// first `penalized_rank` columns. `Qs` does not follow λ, so nothing jumps where eigenvalues
/// cross. The original frame, `qs = I`, is that of a sparse solve: a random effect with thousands
/// of levels needs no `p × p` decomposition.
///
/// Each set of coefficients that the penalties couple is decomposed alone, for `O(Σ q³)` work over
/// their sizes `q`, and `O(q)` where it is diagonal. `S` is `EᵀE` and not the sum of the `S_k`: a
/// direction that `log|S|₊` leaves out must not come back into the Hessian as rounding times a
/// large λ.
///
/// `invariant` is that of [`precompute_reparam_invariant_from_canonical`], worked out here where it
/// is `None`.
pub fn stable_reparameterization(
    penalties: &[CanonicalPenalty],
    lambdas: &[f64],
    p: usize,
    invariant: Option<&ReparamInvariant>,
    frame: PenaltyFrame,
) -> Result<ReparamResult, EstimationError> {
    if lambdas.len() != penalties.len() {
        return Err(EstimationError::ParameterConstraintViolation(format!(
            "Lambda count mismatch: expected {0} lambdas for {0} penalties, got {1}",
            penalties.len(),
            lambdas.len()
        )));
    }
    let owned;
    let invariant = match invariant {
        Some(invariant) => invariant,
        None => {
            owned = precompute_reparam_invariant_from_canonical(penalties, p)?;
            &owned
        }
    };
    let rank = invariant.penalized_rank;
    let weighted: Vec<WeightedBlock<'_>> = invariant
        .blocks
        .par_iter()
        .map(|block| block.weighted(lambdas))
        .collect::<Result<_, _>>()?;

    let mut penalty = Array2::<f64>::zeros((p, p));
    let mut root = Array2::<f64>::zeros((rank, p));
    let mut det1 = Array1::<f64>::zeros(penalties.len());
    let mut log_det = CompensatedSum::default();
    let mut first_row = 0usize;
    for (block, at) in invariant.blocks.iter().zip(weighted) {
        log_det.add(at.log_det);
        for (&k, value) in block.members.iter().zip(at.det1) {
            det1[k] += value;
        }
        let rows = first_row..first_row + block.q_pen.ncols();
        first_row = rows.end;
        match at.root {
            WeightedRoot::Diagonal { columns, eigenvalues } => {
                for ((row, &column), value) in rows.zip(columns).zip(eigenvalues) {
                    let column = match frame {
                        PenaltyFrame::Transformed => row,
                        PenaltyFrame::Original => block.columns[column],
                    };
                    root[[row, column]] = value.sqrt();
                    penalty[[column, column]] = value;
                }
            }
            WeightedRoot::Dense(local) => {
                let (local, columns) = match frame {
                    PenaltyFrame::Transformed => (local, rows.clone().collect()),
                    PenaltyFrame::Original => (
                        gam_linalg::faer_ndarray::fast_abt(&local, &block.q_pen),
                        block.columns.clone(),
                    ),
                };
                let square = gam_linalg::faer_ndarray::fast_ata(&local);
                for (own, &row) in square.rows().into_iter().zip(&columns) {
                    for (&value, &column) in own.iter().zip(&columns) {
                        penalty[[row, column]] = value;
                    }
                }
                for (own, row) in local.rows().into_iter().zip(rows) {
                    for (&value, &column) in own.iter().zip(&columns) {
                        root[[row, column]] = value;
                    }
                }
            }
        }
    }
    let (qs, canonical_transformed, u_truncated) = match frame {
        PenaltyFrame::Transformed => (
            invariant.qs.clone(),
            invariant.rotated(penalties).to_vec(),
            // `Qsᵀ Q_null`: the null directions are the last coordinates.
            Array2::from_shape_fn((p, p - rank), |(i, j)| f64::from(u8::from(i == rank + j))),
        ),
        PenaltyFrame::Original => {
            (Array2::eye(p), penalties.to_vec(), invariant.q_null().to_owned())
        }
    };
    Ok(ReparamResult {
        s_transformed: penalty,
        log_det: log_det.value(),
        det1,
        qs,
        canonical_transformed,
        e_transformed: root,
        u_truncated,
    })
}

/// `Σ_k λ_k R_kᵀR_k = U diag(d) Uᵀ` on the penalized subspace, with `d` descending and held at its
/// resolution, and the log-determinant of the result. `E`, `log|S|₊` and `tr(S⁺S_k)` all read
/// these values, so they describe one penalty.
///
/// The resolution carries the units of `Σ λ_k S_k`. A fixed ridge would not follow a change of
/// response units: for a response in small units every eigenvalue can lie below it.
struct FlooredSpectrum {
    eigenvalues: Vec<f64>,
    rotation: Mat<f64>,
    log_det: f64,
}

/// `d` are the squared singular values of the stacked roots `[√λ_k R_k]_k`. There an eigenvalue is
/// resolved down to `(max(m, n)·ε)²·d_max`, and in the sum itself only to about `ε·d_max`.
fn floored_block_spectrum(
    roots: &[Mat<f64>],
    lambdas: &[f64],
    penalized_rank: usize,
) -> Result<FlooredSpectrum, EstimationError> {
    if penalized_rank == 0 {
        return Ok(FlooredSpectrum { eigenvalues: Vec::new(), rotation: Mat::new(), log_det: 0.0 });
    }
    let root_rows: usize = roots.iter().map(Mat::nrows).sum();
    // The thin right factor is complete only where every column has a row.
    let mut stacked = Array2::<f64>::zeros((root_rows.max(penalized_rank), penalized_rank));
    let mut first = 0;
    for (lambda, root) in lambdas.iter().zip(roots) {
        let scale = lambda.max(0.0).sqrt();
        stacked
            .slice_mut(s![first..first + root.nrows(), ..])
            .indexed_iter_mut()
            .for_each(|((row, col), entry)| *entry = scale * root[(row, col)]);
        first += root.nrows();
    }
    let refused = |reason: String| {
        let largest = gam_linalg::utils::inf_norm(stacked.iter().copied());
        EstimationError::LayoutError(format!(
            "the {}x{} stacked roots of the penalty, largest entry {largest:.3e}, lambdas \
             {lambdas:?}: {reason}",
            stacked.nrows(),
            stacked.ncols()
        ))
    };
    let (_, singular, right) =
        stacked.svd(false, true).map_err(|error| refused(format!("the SVD failed: {error:?}")))?;
    let right = right.ok_or_else(|| refused("the SVD returned no right factor".to_string()))?;
    let band = gam_linalg::roundoff::factor_singular_band(root_rows, penalized_rank, singular[0]);
    let resolution = band * band;
    // Every λ of the block at zero leaves nothing to resolve: log|S|₊ is −∞ there.
    if !(resolution > 0.0 && (singular[0] * singular[0]).is_finite()) {
        return Err(refused(
            "the penalty vanishes on its structurally penalized subspace or is non-finite, so \
             log|S|+ is not finite"
                .to_string(),
        ));
    }
    let eigenvalues: Vec<f64> =
        singular.iter().map(|value| (value * value).max(resolution)).collect();
    let mut log_det = CompensatedSum::default();
    eigenvalues.iter().for_each(|value| log_det.add(value.ln()));
    Ok(FlooredSpectrum {
        eigenvalues,
        rotation: Mat::from_fn(penalized_rank, penalized_rank, |row, col| right[[col, row]]),
        log_det: log_det.value(),
    })
}

#[cfg(test)]
mod tests {
    /// gam#2959 / gam#1561: a penalty's rank is a property of its ENERGY FACTOR,
    /// and reading it off the squared Gram instead loses half the digits.
    ///
    /// `λᵢ(S) = σᵢ(A)²`, so resolving a mode against the Gram's band
    /// `p·ε·‖S‖₂` needs `σᵢ/σ₁ > √(p·ε)` while resolving it against the
    /// factor's own band needs `σᵢ/σ₁ > max(m,n)·ε` -- seven orders apart in
    /// f64. On a Matérn collocation penalty the tail sits in that gap, so a rank
    /// counted on the Gram MOVES with κ and a rank frozen at one κ cannot be
    /// realized at another: six reference-quality cases refused with their
    /// R-th eigenvalue three orders BELOW the band it was judged against.
    ///
    /// The shape is gam#3236's own probe: 119 centers, ν = 5/2.
    #[test]
    fn a_matern_collocation_gram_resolves_fewer_modes_than_its_factor_2959() {
        use ndarray::Array2;

        let centers = Array2::from_shape_fn((119, 1), |(i, _)| i as f64 / 118.0);
        let nu = crate::basis::MaternNu::FiveHalves;
        let operators =
            crate::basis::MaternOperators::new(centers.view(), 0.35, nu, true, None, None)
                .expect("the 119-centre nu=5/2 operators build");

        // The mass operator `D0` is the factor; `S = D0ᵀD0` is what the Gram
        // route reads. Both counts are taken with the engine's own predicates,
        // neither is a literal.
        let factor = &operators.value(0).expect("the mass operator");
        let gram = gam_linalg::faer_ndarray::fast_ata(factor);
        let partition = gam_linalg::roundoff::factor_rank_partition(factor, 0.0)
            .expect("the factor decomposes");
        let analysis =
            crate::basis::analyze_penalty_block(&gram).expect("the Gram decomposes");
        let gram_rank = gam_linalg::roundoff::resolved_eigenvalue_count(
            &analysis.eigenvalues.to_vec(),
            0.0,
        );

        assert!(
            partition.rank > gram_rank,
            "squaring must lose modes on this operator, or the fixture is not the \
             regime the defect lives in: factor resolves {}, Gram resolves {}",
            partition.rank,
            gram_rank
        );
        // And the modes it loses are genuinely there, not roundoff: the smallest
        // one the factor keeps stands above the factor's own band.
        let band = gam_linalg::roundoff::factor_singular_band(
            factor.nrows(),
            factor.ncols(),
            partition.singular_values[0],
        );
        assert!(
            partition.singular_values[partition.rank - 1] > band,
            "the factor's last kept singular value must clear its own band"
        );
    }

    /// The readers take the factor's answer, and the root they build from it has
    /// no `√` of a negative in it.
    ///
    /// The control is the SAME block with no factor carried: it must give the
    /// Gram's smaller rank. That is what shows the factor changed the answer
    /// rather than the fixture being easy.
    #[test]
    fn the_frozen_rank_reader_takes_the_factors_rank_and_roots_from_it_2959() {
        use ndarray::Array2;

        // A factor whose singular values span the gap: `1` down to `1e-9`
        // relative, evenly in the log. Squared they run to `1e-18`, under a Gram
        // band of about `8·ε = 1.8e-15`, so the Gram cannot see the last two
        // (`σ² < 1.8e-15` below `σ = 4.2e-8`), while the factor's own band,
        // about `8·ε` of its largest singular value, keeps all eight.
        let dim = 8usize;
        let decades = 9.0 / (dim - 1) as f64;
        let factor = Array2::from_shape_fn((dim, dim), |(i, j)| {
            if i == j { 10.0_f64.powf(-(i as f64) * decades) } else { 0.0 }
        });
        let local = gam_linalg::faer_ndarray::fast_ata(&factor);

        let with_factor = crate::PenaltySpec::Block {
            local: local.clone(),
            col_range: 0..dim,
            structure_hint: Some(crate::smooth::PenaltyStructureHint::EnergyFactor {
                factor: factor.clone(),
                declared_nullity: 0,
            }),
        };
        let without_factor = crate::PenaltySpec::Block {
            local: local.clone(),
            col_range: 0..dim,
            structure_hint: None,
        };

        let factor_ranks = super::penalty_structural_ranks_at_rounding_band(
            std::slice::from_ref(&with_factor),
            dim,
            "factor rank gate",
        )
        .expect("the factor-carrying spec ranks");
        let gram_ranks = super::penalty_structural_ranks_at_rounding_band(
            std::slice::from_ref(&without_factor),
            dim,
            "gram rank gate",
        )
        .expect("the bare spec ranks");
        assert!(
            factor_ranks[0] > gram_ranks[0],
            "the factor must resolve more modes than the squared Gram: {} vs {}",
            factor_ranks[0],
            gram_ranks[0]
        );

        // The carrier's invariant, pinned: the factor this block carries is the
        // factor OF this block, to the rounding the Gram's assembly left.
        let rebuilt = gam_linalg::faer_ndarray::fast_ata(&factor);
        let scale = local.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        let band = dim as f64 * f64::EPSILON * scale;
        let defect = (&rebuilt - &local)
            .iter()
            .fold(0.0_f64, |acc, v| acc.max(v.abs()));
        assert!(
            defect <= band,
            "the carried factor must satisfy A'A = local: defect {defect:e} exceeds {band:e}"
        );

        // Rooting at the factor's rank succeeds and reproduces the block on the
        // resolved range. The Gram route cannot do this: its `frozen_rank`-th
        // eigenvalue is roundoff of either sign and `sqrt` of it is a NaN row.
        let (canonical, _) = super::canonicalize_penalty_specs_at_frozen_ranks(
            std::slice::from_ref(&with_factor),
            &[0],
            &factor_ranks,
            dim,
            "factor root gate",
        )
        .expect("the factor-rooted canonicalization does not refuse");
        let root = &canonical[0].root;
        assert_eq!(root.nrows(), factor_ranks[0]);
        assert!(
            root.iter().all(|value| value.is_finite()),
            "a factor-built root carries no NaN row"
        );
    }
    /// #2469: the freeze and the trial read one band. A kept eigenvalue inside
    /// the penalty block's own rounding band is an unresolved rank, refused
    /// whatever its sign.
    /// The sign test it replaces accepted positive roundoff and priced
    /// `ln(roundoff)` into `log|S|₊`. A tail above the band is still priced.
    #[test]
    fn frozen_rank_trial_refuses_a_kept_eigenvalue_inside_the_rounding_band_2469() {
        use ndarray::array;
        let angle = 0.3_f64;
        let rotation = array![
            [angle.cos(), -angle.sin(), 0.0],
            [angle.sin(), angle.cos(), 0.0],
            [0.0, 0.0, 1.0]
        ];
        let spec_with_tail = |tail: f64| {
            let diagonal = array![[1.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, tail]];
            crate::PenaltySpec::Block {
                local: rotation.dot(&diagonal).dot(&rotation.t()),
                col_range: 0..3,
                structure_hint: None,
            }
        };
        for tail in [3.0e-17, -3.0e-17] {
            let outcome = super::canonicalize_penalty_specs_at_frozen_ranks(
                &[spec_with_tail(tail)],
                &[0],
                &[3],
                3,
                "band test",
            );
            assert!(
                matches!(
                    &outcome,
                    Err(super::EstimationError::TrialPointRefused { reason })
                        if reason.contains(
                            "unresolved within this penalty block's own rounding band"
                        )
                ),
                "tail {tail:e} inside the rounding band must be an unresolved-rank refusal, got {:?}",
                outcome.as_ref().map(|(active, _)| active.len())
            );
        }
        let (active, _) = super::canonicalize_penalty_specs_at_frozen_ranks(
            &[spec_with_tail(1.0e-6)],
            &[0],
            &[3],
            3,
            "band test",
        )
        .expect("a resolved tail is priced");
        assert_eq!(active[0].root.nrows(), 3);
    }

    /// gam#2454: the reparameterization's penalized rank and the shared
    /// balanced structural rank are one number. Three unit directions penalized
    /// at Frobenius norms `1e6`, `1e-9` and `1` (overlapping full-width
    /// components, the dense fallback path): the unweighted sum would drop the
    /// `1e-9` direction at a `100·p·ε·max` cut; the balanced rule keeps all three
    /// and the split's `q_pen` spans all three.
    #[test]
    fn reparam_split_rank_is_the_balanced_structural_rank_2454() {
        use ndarray::array;
        let p = 3usize;
        let roots = [
            array![[1.0e3, 0.0, 0.0]],
            array![[0.0, 1.0e-9_f64.sqrt(), 0.0]],
            array![[0.0, 0.0, 1.0]],
        ];
        let penalties: Vec<super::CanonicalPenalty> = roots
            .iter()
            .map(|root| super::CanonicalPenalty::from_dense_root(root.clone(), p))
            .collect();
        let balanced = super::balanced_penalty_structural_rank(
            penalties
                .iter()
                .map(|cp| (cp.local_ref().view(), cp.col_range.clone())),
            p,
        )
        .expect("balanced rank");
        assert_eq!(balanced, 3);
        let invariant = super::precompute_reparam_invariant_from_canonical(&penalties, p)
            .expect("reparam invariant");
        assert_eq!(
            invariant.penalized_rank,
            balanced,
            "the split's penalized subspace has the balanced structural rank"
        );
        assert_eq!(invariant.q_null().ncols(), 0);
    }

    /// Each rotated penalty carries a dense `p × p` Gram, and a cache holds many evaluations.
    #[test]
    fn evaluations_of_one_set_of_penalties_share_the_rotated_ones() {
        let p = 8usize;
        let penalties = vec![
            block_penalty(difference_root(4, &[-1.0, 1.0]), 0, p),
            block_penalty(difference_root(4, &[-1.0, 1.0]), 4, p),
        ];
        let invariant =
            precompute_reparam_invariant_from_canonical(&penalties, p).expect("invariant");
        let at = |lambdas: &[f64]| {
            stable_reparameterization(
                &penalties,
                lambdas,
                p,
                Some(&invariant),
                PenaltyFrame::Transformed,
            )
            .expect("reparameterization")
        };
        let (first, second) = (at(&[1.0, 2.0]), at(&[30.0, 0.1]));
        for (a, b) in first.canonical_transformed.iter().zip(&second.canonical_transformed) {
            assert_eq!(a.local.dim(), (p, p));
            assert_eq!(a.local.as_ptr(), b.local.as_ptr());
        }
        assert_ne!(first.s_transformed, second.s_transformed);
    }

    /// Two smooths and a random effect on their own columns: the frames describe one penalty,
    /// `Qs S Qsᵀ` in the original coordinates, and it is the weighted sum of the penalties.
    #[test]
    fn both_frames_hold_the_weighted_sum_of_the_penalties() {
        let p = 14usize;
        let disjoint = vec![
            block_penalty(difference_root(5, &[1.0, -2.0, 1.0]), 0, p),
            block_penalty(difference_root(5, &[-1.0, 1.0]), 5, p),
            block_penalty(Array2::eye(3), 10, p),
        ];
        let mut overlapping = disjoint.clone();
        overlapping.push(block_penalty(difference_root(4, &[-1.0, 1.0]), 3, p));
        let mut nested_ridges = vec![block_penalty(Array2::eye(6), 0, p)];
        nested_ridges.push(block_penalty(Array2::eye(2), 3, p));
        for (penalties, rank) in [(disjoint, 3 + 4 + 3), (overlapping, 12), (nested_ridges, 6)] {
            let lambdas: Vec<f64> = (0..penalties.len()).map(|k| [2.0, 0.3, 5.0, 1.5][k]).collect();
            let mut sum = Array2::<f64>::zeros((p, p));
            for (penalty, &lambda) in penalties.iter().zip(&lambdas) {
                penalty.accumulate_weighted(&mut sum, lambda);
            }
            let in_frame = |frame| {
                stable_reparameterization(&penalties, &lambdas, p, None, frame)
                    .expect("reparameterization")
            };
            let original = in_frame(PenaltyFrame::Original);
            let transformed = in_frame(PenaltyFrame::Transformed);
            let back = transformed.qs.dot(&transformed.s_transformed).dot(&transformed.qs.t());
            for (what, penalty) in [("original", &original.s_transformed), ("transformed", &back)] {
                let gap = inf_norm((penalty - &sum).iter().copied());
                assert!(gap <= 1e-12, "{what} frame, {} penalties: off by {gap:e}", lambdas.len());
            }
            assert_eq!(transformed.e_transformed.nrows(), rank);
            assert!((original.log_det - transformed.log_det).abs() <= 1e-12);
            assert!((transformed.det1.sum() - rank as f64).abs() <= 1e-10);
            assert_eq!(original.det1, transformed.det1);
            for (rotated, penalty) in transformed.canonical_transformed.iter().zip(&penalties) {
                let whole = penalty.full_width_root();
                let gap = &rotated.root.dot(&transformed.qs.t()) - &whole;
                assert!(inf_norm(gap.iter().copied()) <= 1e-12);
            }
        }
    }

    use super::{
        CanonicalPenalty, PenalizedRoots, PenaltyFrame, classify_eigenvalues_strict,
        precompute_reparam_invariant_from_canonical, refuse_inconsistent_split,
        stable_reparameterization,
    };
    use crate::EstimationError;
    use faer::Mat;
    use gam_linalg::utils::inf_norm;
    use ndarray::{Array2, array};

    /// Build CanonicalPenalty values from full-width roots for tests.
    fn canonical_from_roots(rs_list: &[Array2<f64>], p: usize) -> Vec<CanonicalPenalty> {
        rs_list
            .iter()
            .map(|r| CanonicalPenalty::from_dense_root(r.clone(), p))
            .collect()
    }

    /// `root = diag(√σ)·Hᵀ` for a dense Householder reflection `H`, so the
    /// penalty `S = RᵀR` has spectrum `σ` (plus one exact null direction) in a
    /// rotated, non-coordinate basis.
    fn rotated_spectrum_root(sigma: &[f64]) -> Array2<f64> {
        let p = sigma.len() + 1;
        let v: Vec<f64> = (0..p).map(|i| 1.0 + i as f64).collect();
        let v_norm_sq: f64 = v.iter().map(|x| x * x).sum();
        let householder =
            Array2::from_shape_fn((p, p), |(i, j)| {
                let identity = if i == j { 1.0 } else { 0.0 };
                identity - 2.0 * v[i] * v[j] / v_norm_sq
            });
        Array2::from_shape_fn((sigma.len(), p), |(row, col)| {
            sigma[row].sqrt() * householder[[col, row]]
        })
    }

    #[test]
    fn a_spectrum_decaying_through_the_old_rank_floor_is_penalized_and_splits_cleanly_1802() {
        // #1802: on sphere / Duchon / spline-on-sphere bases the REML outer
        // startup rejected every seed with "Reparameterization subspace split
        // is inconsistent: max null leakage 1.174e-4 (rel 1.031e-4)". The
        // manifold spectrum decays through the old `1e-8`-relative rank cut
        // with no gap, so resolved eigenvalues just below the cut were
        // declared null and carried `~1e-8` relative root energy onto the null
        // columns. The cut is now the resolved-eigenvalue predicate: every
        // eigenvalue here is far above the roundoff band `~p·ε`, so all of them
        // are penalized, the split leaves only roundoff on the null column, and
        // the derived leakage bound is roundoff-level instead of `p·1e-8`.
        let sigma = [1.0, 1.0e-2, 1.0e-4, 1.0e-6, 5.0e-9, 1.0e-10, 1.0e-11];
        let p = sigma.len() + 1;
        let penalty = CanonicalPenalty::from_dense_root(rotated_spectrum_root(&sigma), p);
        let structural = super::balanced_penalty_structural_rank(
            [(penalty.local_ref().view(), penalty.col_range.clone())],
            p,
        )
        .expect("structural rank");
        assert_eq!(structural, sigma.len(), "every resolved eigenvalue is penalized");
        let penalties = vec![penalty];
        let invariant =
            precompute_reparam_invariant_from_canonical(&penalties, p).expect("invariant");
        assert_eq!(invariant.penalized_rank, structural);
        assert_eq!(invariant.q_null().ncols(), 1);
        let reparam = stable_reparameterization(&penalties, &[1.0], p, Some(&invariant), PenaltyFrame::Transformed)
            .expect("the split of a resolved decaying spectrum is consistent");
        assert!(reparam.log_det.is_finite());
    }

    /// The bound admits only roundoff: neither the #1802 share of `1.06e-8` on a null column
    /// nor a whole penalized mode, both of which mean that the roots and the operator the split
    /// was read from disagree.
    #[test]
    fn a_split_off_by_more_than_roundoff_is_refused_1802() {
        let p = 40usize;
        let identity = Array2::<f64>::eye(p);
        let (q_pen, q_null) = identity.view().split_at(ndarray::Axis(1), p - 1);
        let (q_pen, q_null) = (q_pen.to_owned(), q_null.to_owned());
        let tolerance = super::balanced_null_leakage_tolerance(
            p,
            1,
            gam_linalg::roundoff::resolved_eigenvalue_band(&vec![1.0; p], 0.0),
        );
        assert!(tolerance > 0.0 && tolerance < 1e-10, "roundoff-level, got {tolerance:.3e}");
        let check = |null: f64| {
            refuse_inconsistent_split(&q_pen, &q_null, &[(0, 0.0, 1.0), (1, null, 1.0)], tolerance)
        };
        check(0.0).expect("clean roots on an orthonormal split");
        for share in [1.06e-8, 1.0] {
            let refusal = check(share).expect_err("more than roundoff").to_string();
            assert!(refusal.contains("penalty 1 keeps a share"), "{refusal}");
        }
        let mut tilted = q_null.clone();
        tilted[[0, 0]] = 0.2;
        refuse_inconsistent_split(&q_pen, &tilted, &[], tolerance)
            .expect_err("the two parts of a split are orthogonal");
    }

    /// #4057: the rank the criterion's `log|S|₊` ranges over
    /// (`balanced_penalty_structural_rank`) and the rank of the
    /// reparameterization's penalized subspace are one number, for diagonal
    /// and dense blocks alike, including relative eigenvalues between `1e-12`
    /// and `1e-8` that the old fixed `1e-8` cut dropped from the split only.
    #[test]
    fn structural_rank_and_reparam_split_rank_agree_below_the_old_floor_4057() {
        let sigma = [1.0, 3.0e-9, 2.0e-10, 4.0e-12];
        let dense_dim = sigma.len() + 1;
        let diagonal_dim = sigma.len();
        let p = dense_dim + diagonal_dim;
        let dense = block_penalty(rotated_spectrum_root(&sigma), 0, p);
        let mut diagonal_root = Array2::<f64>::zeros((diagonal_dim, diagonal_dim));
        for (i, &value) in sigma.iter().enumerate() {
            diagonal_root[[i, i]] = value.sqrt();
        }
        let diagonal = block_penalty(diagonal_root, dense_dim, p);
        let penalties = vec![dense, diagonal];
        let structural = super::balanced_penalty_structural_rank(
            penalties
                .iter()
                .map(|cp| (cp.local_ref().view(), cp.col_range.clone())),
            p,
        )
        .expect("structural rank");
        assert_eq!(structural, 2 * sigma.len());
        let invariant =
            precompute_reparam_invariant_from_canonical(&penalties, p).expect("invariant");
        assert_eq!(invariant.penalized_rank, structural);
        assert_eq!(invariant.q_null().ncols(), p - structural);
        assert_eq!(invariant.blocks.len(), 2);
        assert!(matches!(&invariant.blocks[0].roots, PenalizedRoots::Dense(roots) if roots.len() == 1));
        assert!(matches!(
            &invariant.blocks[1].roots,
            PenalizedRoots::Diagonal { columns, .. } if columns.len() == sigma.len()
        ));
        for frame in [PenaltyFrame::Transformed, PenaltyFrame::Original] {
            let rep = stable_reparameterization(&penalties, &[1.0, 1.0], p, Some(&invariant), frame)
                .expect("reparameterization");
            assert_eq!(rep.e_transformed.nrows(), structural);
        }
    }

    /// The curves of the levels of `bs="fs"` share their penalties, but none couples two of them.
    /// Each is decomposed by itself, also where its coefficients are not adjacent, and penalty,
    /// root, log-determinant and gradient are those of the whole.
    #[test]
    fn the_curves_of_a_group_smooth_are_decomposed_apart() {
        let (levels, q) = (4usize, 6usize);
        let p = 1 + levels * q;
        let roots = [difference_root(q, &[1.0, -2.0, 1.0]), Array2::from_elem((1, q), 0.4)];
        let lambdas = [3.0e4, 0.2];
        let alone: Vec<CanonicalPenalty> =
            roots.iter().map(|root| block_penalty(root.clone(), 0, q)).collect();
        let alone = stable_reparameterization(&alone, &lambdas, q, None, PenaltyFrame::Original)
            .expect("one curve");
        for by_level in [true, false] {
            let place = |level: usize, own: usize| {
                1 + if by_level { level * q + own } else { own * levels + level }
            };
            let of_all = |root: &Array2<f64>| {
                let mut all = Array2::<f64>::zeros((levels * root.nrows(), p - 1));
                for ((row, own), &value) in root.indexed_iter() {
                    for level in 0..levels {
                        all[[level * root.nrows() + row, place(level, own) - 1]] = value;
                    }
                }
                block_penalty(all, 1, p)
            };
            let penalties: Vec<CanonicalPenalty> = roots.iter().map(of_all).collect();
            let invariant =
                precompute_reparam_invariant_from_canonical(&penalties, p).expect("invariant");
            assert_eq!(invariant.blocks.len(), levels);
            assert_eq!(invariant.penalized_rank, levels * (q - 1));
            let gap = invariant.qs.t().dot(&invariant.qs) - Array2::<f64>::eye(p);
            assert!(inf_norm(gap.iter().copied()) < 1e-12, "the directions are orthonormal");

            let mut exact = Array2::<f64>::zeros((p, p));
            for (penalty, &lambda) in penalties.iter().zip(&lambdas) {
                penalty.accumulate_weighted(&mut exact, lambda);
            }
            for frame in [PenaltyFrame::Original, PenaltyFrame::Transformed] {
                let all = stable_reparameterization(&penalties, &lambdas, p, Some(&invariant), frame)
                    .expect("all curves");
                let back = |own: &Array2<f64>| all.qs.dot(own).dot(&all.qs.t());
                let square = all.e_transformed.t().dot(&all.e_transformed);
                for found in [back(&all.s_transformed), back(&square)] {
                    let gap = &found - &exact;
                    assert!(inf_norm(gap.iter().copied()) < 1e-9 * lambdas[0], "{frame:?}: {gap}");
                }
                let count = levels as f64;
                assert!((all.log_det - count * alone.log_det).abs() < 1e-9, "{}", all.log_det);
                for (all, alone) in all.det1.iter().zip(&alone.det1) {
                    assert!((all - count * alone).abs() < 1e-9, "{all} against {count} x {alone}");
                }
            }
        }
    }

    #[test]
    fn u_truncated_is_transformed_frame_in_nonzero_case() {
        let p = 3usize;
        let rs_list = vec![array![[1.0, 0.0, 0.0]]];
        let canonical = canonical_from_roots(&rs_list, p);
        let lambdas = vec![2.0];
        let inv = precompute_reparam_invariant_from_canonical(&canonical, p)
            .expect("precompute invariant");
        let rep = stable_reparameterization(&canonical, &lambdas, p, Some(&inv), PenaltyFrame::Transformed)
            .expect("stable reparam");

        let expected = rep.qs.t().dot(&inv.q_null());
        let diff = &rep.u_truncated - &expected;
        let max_abs = inf_norm(diff.iter().copied());
        assert!(
            max_abs <= 1e-10,
            "u_truncated frame mismatch: max_abs={max_abs}"
        );
    }

    #[test]
    fn infinite_lambda_keeps_range_penalty_block_finite_1379() {
        // gam#1379 / gam#1074: a genuinely infinite λ = exp(ρ) is NOT silently
        // clamped to a finite ceiling. The original #1379 fix added a 1e300
        // ceiling so `∞ · 0` could not poison the range block Σ_k λ_k S_k, but
        // #1074 DELETED that clamp on purpose (see the comment at the top of
        // `stable_reparameterization`): masking ∞ hid the real
        // defect — the outer optimizer driving a redundant/unidentified penalty
        // direction off to ∞ instead of that direction being detected and
        // dropped. With the clamp gone, a literal `f64::INFINITY` λ surfaces as
        // a clean, detectable error (the eigensolver rejects the NaN-poisoned
        // block) rather than a silent finite success. Pin that contract: ∞ must
        // ERROR, not be quietly clamped.
        //
        // Fixture: two penalties on a 3-wide block. The first penalizes only
        // coordinate 0 (so its block S_k has structural zeros everywhere except
        // [0,0]); give it λ = +∞. The second penalizes coordinate 1 at a normal
        // λ.
        let p = 3usize;
        let rs_list = vec![array![[1.0, 0.0, 0.0]], array![[0.0, 1.0, 0.0]]];
        let canonical = canonical_from_roots(&rs_list, p);
        let inv = precompute_reparam_invariant_from_canonical(&canonical, p)
            .expect("precompute invariant");

        let lambdas_inf = vec![f64::INFINITY, 3.0];
        let inf_result = stable_reparameterization(&canonical, &lambdas_inf, p, Some(&inv), PenaltyFrame::Transformed);
        assert!(
            inf_result.is_err(),
            "an infinite lambda must surface as an error, not be silently clamped (#1074)"
        );

        // A finite (even very large) λ must still produce an all-finite reparam:
        // the function is robust to large-but-finite penalties; only the
        // non-finite input is rejected.
        let lambdas_big = vec![1e300_f64, 3.0];
        let rep = stable_reparameterization(&canonical, &lambdas_big, p, Some(&inv), PenaltyFrame::Transformed)
            .expect("stable reparam at large-but-finite lambda");
        assert!(
            rep.s_transformed.iter().all(|v| v.is_finite()),
            "transformed penalty must be finite at large-but-finite lambda"
        );
        assert!(
            rep.qs.iter().all(|v| v.is_finite()),
            "reparam rotation must be finite at large-but-finite lambda"
        );
        assert!(
            rep.log_det.is_finite(),
            "penalty log-det must be finite at large-but-finite lambda"
        );
        assert!(
            rep.det1.iter().all(|v| v.is_finite()),
            "penalty log-det derivatives must be finite at large-but-finite lambda"
        );
    }

    /// A penalty whose `rank × (end - start)` root acts on columns `start..end`.
    fn block_penalty(root: Array2<f64>, start: usize, p: usize) -> CanonicalPenalty {
        let columns = start..start + root.ncols();
        CanonicalPenalty::from_root_on(root, columns, p)
    }

    fn difference_root(block_dim: usize, stencil: &[f64]) -> Array2<f64> {
        let rows = block_dim + 1 - stencil.len();
        let mut root = Array2::<f64>::zeros((rows, block_dim));
        for row in 0..rows {
            for (offset, &weight) in stencil.iter().enumerate() {
                root[[row, row + offset]] = weight;
            }
        }
        root
    }

    #[test]
    fn reparameterization_is_equivariant_under_a_common_lambda_scale() {
        // A change of response units rescales every optimal λ by one factor
        // (inverse-Gaussian: λ ∝ c⁴ under y → c·y), and the penalized spectrum
        // `Σ λ_k S_k` with it. Both engines must then return `c·S`, `c·EᵀE`,
        // `log|S|₊ + r·ln c` and unchanged `det1`, whatever `c`. An absolute
        // eigenvalue floor (1e-12) broke this once `λ·s` fell below it: every
        // penalized eigenvalue became the same ridge.
        let p = 11usize;
        let penalties = vec![
            // Two overlapping difference penalties on one dense block…
            block_penalty(difference_root(6, &[1.0, -2.0, 1.0]), 0, p),
            block_penalty(difference_root(6, &[-1.0, 1.0]), 0, p),
            // …a disjoint diagonal (random-effect) block…
            block_penalty(Array2::eye(4), 6, p),
            // …and one unpenalized column.
        ];
        let invariant =
            precompute_reparam_invariant_from_canonical(&penalties, p).expect("invariant");
        let lambdas = [2.0, 0.5, 3.0];
        let rank = 5 + 4;
        for scale in [1e-15, 1e-9, 1e9] {
            let scaled: Vec<f64> = lambdas.iter().map(|l| scale * l).collect();
            for frame in [PenaltyFrame::Transformed, PenaltyFrame::Original] {
                let run = |lambdas: &[f64]| {
                    stable_reparameterization(&penalties, lambdas, p, Some(&invariant), frame)
                        .expect("reparameterization")
                };
                let base = run(&lambdas);
                let rep = run(&scaled);
                assert_eq!(rep.e_transformed.nrows(), rank);
                let expected_log_det = base.log_det + rank as f64 * scale.ln();
                assert!(
                    (rep.log_det - expected_log_det).abs() <= 1e-9 * expected_log_det.abs(),
                    "scale {scale:e} ({frame:?}): log|S|+ {} vs {}",
                    rep.log_det,
                    expected_log_det
                );
                for (a, b) in rep.det1.iter().zip(base.det1.iter()) {
                    assert!(
                        (a - b).abs() <= 1e-9 * b.abs(),
                        "scale {scale:e}: det1 {a} vs {b}"
                    );
                }
                let s_norm = inf_norm(base.s_transformed.iter().copied());
                let gram_base = base.e_transformed.t().dot(&base.e_transformed);
                let gram = rep.e_transformed.t().dot(&rep.e_transformed);
                for ((s, s0), (g, g0)) in rep
                    .s_transformed
                    .iter()
                    .zip(base.s_transformed.iter())
                    .zip(gram.iter().zip(gram_base.iter()))
                {
                    assert!(
                        (s / scale - s0).abs() <= 1e-9 * s_norm,
                        "scale {scale:e}: S entry {s} vs {}",
                        scale * s0
                    );
                    assert!(
                        (g / scale - g0).abs() <= 1e-9 * s_norm,
                        "scale {scale:e}: EᵀE entry {g} vs {}",
                        scale * g0
                    );
                }
            }
        }
    }

    #[test]
    fn u_truncated_is_identitywhen_no_penalties() {
        let p = 4usize;
        let canonical: Vec<CanonicalPenalty> = Vec::new();
        let lambdas: Vec<f64> = Vec::new();
        let inv = precompute_reparam_invariant_from_canonical(&canonical, p)
            .expect("precompute invariant");
        let rep = stable_reparameterization(&canonical, &lambdas, p, Some(&inv), PenaltyFrame::Transformed)
            .expect("stable reparam");
        assert_eq!(rep.u_truncated, Array2::<f64>::eye(p));
    }

    #[test]
    fn transformed_penalty_is_diagonal_in_transformed_frame() {
        let p = 3usize;
        let inv_sqrt2 = 2.0_f64.sqrt().recip();
        // Penalize a rotated direction in original space so Qs is non-trivial.
        let rs_list = vec![array![[inv_sqrt2, inv_sqrt2, 0.0]]];
        let canonical = canonical_from_roots(&rs_list, p);
        let lambdas = vec![4.0];
        let inv = precompute_reparam_invariant_from_canonical(&canonical, p)
            .expect("precompute invariant");
        let rep = stable_reparameterization(&canonical, &lambdas, p, Some(&inv), PenaltyFrame::Transformed)
            .expect("stable reparam");

        assert_eq!(rep.e_transformed.nrows(), 1);
        assert!(rep.e_transformed[[0, 0]].abs() > 0.0);
        assert!(rep.e_transformed[[0, 1]].abs() <= 1e-12);
        assert!(rep.e_transformed[[0, 2]].abs() <= 1e-12);
        // Exact pseudo-logdet on the structural penalized block has no
        // delta-dependent nullspace normalization.
        let expected_det1 = 1.0_f64;
        assert!((rep.det1[0] - expected_det1).abs() <= 1e-12);

        let s = rep.s_transformed;
        let mut max_offdiag = 0.0_f64;
        for i in 0..p {
            for j in 0..p {
                if i != j {
                    max_offdiag = max_offdiag.max(s[[i, j]].abs());
                }
            }
        }
        assert!(
            max_offdiag <= 1e-10,
            "transformed penalty should be diagonal, max offdiag={max_offdiag}"
        );
        assert!(s[[1, 1]].abs() <= 1e-10);
        assert!(s[[2, 2]].abs() <= 1e-10);
    }

    /// det1 is contracted through the transformed roots (`u_lᵀS_k u_l =
    /// ‖R_k u_l‖²`) rather than a formed `S_k`. It must still be the exact
    /// `∂ log|S|₊ / ∂ρ_k` for overlapping rank-deficient penalties with a shared
    /// null direction, and sum to the penalized rank.
    #[test]
    fn root_contracted_det1_is_the_log_det_gradient_for_overlapping_penalties() {
        let p = 6usize;
        let mut state = 0x5EED_DE71_u64;
        let mut unit = || {
            let bits = gam_linalg::utils::splitmix64(&mut state) >> 11;
            (bits as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
        };
        // Three rank-2 roots that never touch the last coefficient, so the
        // penalized rank is p - 1 and the null direction is shared.
        let rs_list: Vec<Array2<f64>> = (0..3)
            .map(|_| {
                let mut root = Array2::<f64>::zeros((2, p));
                for i in 0..2 {
                    for j in 0..p - 1 {
                        root[[i, j]] = unit();
                    }
                }
                root
            })
            .collect();
        let canonical = canonical_from_roots(&rs_list, p);
        let inv = precompute_reparam_invariant_from_canonical(&canonical, p)
            .expect("precompute invariant");
        let rho = [0.7_f64, -1.3, 2.1];
        let reparam_at = |rho: &[f64]| {
            let lambdas: Vec<f64> = rho.iter().map(|r| r.exp()).collect();
            stable_reparameterization(&canonical, &lambdas, p, Some(&inv), PenaltyFrame::Transformed)
                .expect("stable reparam")
        };
        let rep = reparam_at(&rho);
        let det1_sum: f64 = rep.det1.iter().sum();
        assert!(
            (det1_sum - (p - 1) as f64).abs() <= 1e-10,
            "Σ_k λ_k tr(S⁺S_k) = rank(S) = {}, got {det1_sum}",
            p - 1
        );
        let step = 1e-5_f64;
        for k in 0..rho.len() {
            let mut plus = rho;
            let mut minus = rho;
            plus[k] += step;
            minus[k] -= step;
            let central = (reparam_at(&plus).log_det - reparam_at(&minus).log_det) / (2.0 * step);
            assert!(
                (rep.det1[k] - central).abs() <= 1e-7,
                "det1[{k}] = {} but central difference of log|S|₊ is {central}",
                rep.det1[k]
            );
        }
    }

    #[test]
    fn det1_matches_rank_for_single_full_rank_penalty() {
        let p = 2usize;
        let inv_sqrt2 = 2.0_f64.sqrt().recip();
        // Q^T for a 45-degree rotation.
        let q_t = [[inv_sqrt2, inv_sqrt2], [-inv_sqrt2, inv_sqrt2]];
        // R = diag(3, 1) * Q^T gives S = Q * diag(9, 1) * Q^T.
        let rs = array![
            [3.0 * q_t[0][0], 3.0 * q_t[0][1]],
            [1.0 * q_t[1][0], 1.0 * q_t[1][1]]
        ];
        let rs_list = vec![rs];
        let canonical = canonical_from_roots(&rs_list, p);
        let lambdas = vec![5.0];

        let inv = precompute_reparam_invariant_from_canonical(&canonical, p)
            .expect("precompute invariant");
        let rep = stable_reparameterization(&canonical, &lambdas, p, Some(&inv), PenaltyFrame::Transformed)
            .expect("stable reparam");

        assert_eq!(rep.e_transformed.nrows(), p);
        let det1 = rep.det1[0];
        // Exact pseudo-logdet on the structural penalized block:
        //   det1 = lambda * sum_l d_l / (lambda*d_l)
        // where d_l are eigenvalues of S_k.
        let s_k_eigs = [9.0_f64, 1.0_f64];
        let lambda = 5.0_f64;
        let expected_det1: f64 = s_k_eigs.iter().map(|&d| lambda * d / (lambda * d)).sum();
        assert!(
            (det1 - expected_det1).abs() <= 1e-12,
            "expected det1={expected_det1}, got {det1}",
        );

        let s = rep.s_transformed;
        assert!(s[[0, 1]].abs() <= 1e-10);
        assert!(s[[1, 0]].abs() <= 1e-10);
        assert!(s[[0, 0]] > 0.0);
        assert!(s[[1, 1]] > 0.0);
    }

    #[test]
    fn classify_strict_rejects_nan_eigenvalue() {
        let mut eigs = [1.0, f64::NAN, 0.5];
        match classify_eigenvalues_strict(&mut eigs, 0.0, "test_nan") {
            Err(EstimationError::PenaltySpectrumNonFinite {
                context,
                index,
                value,
            }) => {
                assert_eq!(context, "test_nan");
                assert_eq!(index, 1);
                assert!(value.is_nan());
            }
            other => panic!("expected PenaltySpectrumNonFinite, got {:?}", other),
        }
    }

    #[test]
    fn classify_strict_rejects_inf_eigenvalue() {
        let mut eigs = [1.0, 0.5, f64::INFINITY];
        match classify_eigenvalues_strict(&mut eigs, 0.0, "test_inf") {
            Err(EstimationError::PenaltySpectrumNonFinite { index, value, .. }) => {
                assert_eq!(index, 2);
                assert!(value.is_infinite());
            }
            other => panic!("expected PenaltySpectrumNonFinite, got {:?}", other),
        }
    }

    #[test]
    fn classify_strict_rejects_materially_indefinite() {
        // -1e-2 with scale ~1.0 is well above any reasonable roundoff tolerance.
        let mut eigs = [1.0, -1e-2, 0.5];
        match classify_eigenvalues_strict(&mut eigs, 0.0, "test_indef") {
            Err(EstimationError::PenaltySpectrumIndefinite {
                context,
                index,
                value,
                ..
            }) => {
                assert_eq!(context, "test_indef");
                assert_eq!(index, 1);
                assert!((value + 1e-2).abs() <= 1e-15);
            }
            other => panic!("expected PenaltySpectrumIndefinite, got {:?}", other),
        }
    }

    #[test]
    fn classify_strict_accepts_roundoff_negative() {
        // Exact input (zero assembly band): -1e-16·scale is inside the
        // eigensolver's own band 4·ε·scale ≈ 8.9e-16·scale.
        let scale = 1.0_f64;
        let roundoff = -1e-16 * scale;
        let mut eigs = [scale, 0.5 * scale, roundoff, 0.25 * scale];
        classify_eigenvalues_strict(&mut eigs, 0.0, "test_roundoff")
            .expect("roundoff must classify");
        // The roundoff eigenvalue is snapped to exact zero.
        assert_eq!(eigs[2], 0.0);
        // Strictly positive entries must be preserved.
        assert!(eigs[0] > 0.0 && eigs[1] > 0.0 && eigs[3] > 0.0);
    }

    /// #1619: at extreme λ the sum `Σ_i λ_i d_iᵀd_i` failed as "indefinite" on roundoff. The rows
    /// `d_i` of a second difference, with λ from `1e3` to `1e12`, leave exactly `{1, x}` free, and
    /// every other eigenvalue is at least `λ_min·σ_min(D)² ≈ 24`.
    #[test]
    fn the_block_spectrum_resolves_its_small_eigenvalues_at_extreme_lambdas_1619() {
        let block_dim = 12;
        let rows = difference_root(block_dim, &[1.0, -2.0, 1.0]);
        let roots: Vec<Mat<f64>> = rows
            .rows()
            .into_iter()
            .map(|row| super::array_to_faer(&row.insert_axis(ndarray::Axis(0))))
            .collect();
        let last = (roots.len() - 1) as f64;
        let lambdas: Vec<f64> =
            (0..roots.len()).map(|i| 10f64.powf(3.0 + 9.0 * i as f64 / last)).collect();
        let spectrum = super::floored_block_spectrum(&roots, &lambdas, block_dim)
            .unwrap_or_else(|error| panic!("{error}"));
        let d = &spectrum.eigenvalues;
        assert!(d[block_dim - 3] > 20.0, "resolved: {d:?}");
        assert!(d[block_dim - 2] == d[block_dim - 1], "both free directions at the floor: {d:?}");
        assert!(d[block_dim - 1] < 1e-12, "the floor: {d:?}");
    }

    #[test]
    fn classify_strict_tolerance_is_the_resolved_eigenvalue_band_2469() {
        // The reported tolerance is exactly
        // `resolved_eigenvalue_band(eigs, assembly_band)` — the predicate the
        // structural rank counts with — not a local floor or slack multiplier.
        let scale = 3.0_f64;
        let assembly_band = 1.0e-9 * scale;
        let offending = -2.0 * assembly_band;
        let mut eigs = [scale, 0.5 * scale, offending];
        let expected = gam_linalg::roundoff::resolved_eigenvalue_band(&eigs, assembly_band);
        match classify_eigenvalues_strict(&mut eigs, assembly_band, "test_band") {
            Err(EstimationError::PenaltySpectrumIndefinite { tolerance, .. }) => {
                assert_eq!(tolerance, expected);
            }
            other => panic!("expected PenaltySpectrumIndefinite, got {:?}", other),
        }
        // Negative control: just inside the same tolerance the eigenvalue is
        // roundoff and snaps to zero.
        let mut eigs = [scale, 0.5 * scale, -0.5 * assembly_band];
        classify_eigenvalues_strict(&mut eigs, assembly_band, "test_band")
            .expect("inside the band snaps");
        assert_eq!(eigs[2], 0.0);
    }

    #[test]
    fn classify_strict_snaps_subtol_positive_to_zero() {
        // Positive eigenvalues below the tolerance are also snapped to exact 0
        // so downstream rank counts and pseudo-logdets are deterministic. With
        // exact input the band is the eigensolver's `2·ε·scale ≈ 4.4e-16·scale`.
        let scale = 10.0_f64;
        let subtol = 1e-16 * scale;
        let mut eigs = [scale, subtol];
        classify_eigenvalues_strict(&mut eigs, 0.0, "test_sub_pos").expect("sub-tol positive ok");
        assert_eq!(eigs[1], 0.0);
    }

    /// The conditioning-ridge shape the Duchon builder ships, reduced to
    /// arithmetic: a block whose third direction carries `√ε` relative to its
    /// largest eigenvalue, which is what
    /// `DUCHON_AFFINE_NATIVE_RIDGE_REL = 1.4901161193847656e-8` puts on the
    /// affine slope columns so they "stay in the effective null space while the
    /// slopes remain structurally (non-zero) penalized".
    fn conditioned_affine_block() -> crate::PenaltySpec {
        crate::PenaltySpec::Block {
            local: ndarray::array![
                [1.0, 0.0, 0.0],
                [0.0, 0.5, 0.0],
                [0.0, 0.0, f64::EPSILON.sqrt()],
            ],
            col_range: 0..3,
            structure_hint: None,
        }
    }

    /// Negative control for the pair below, and the reason the declaration is
    /// needed at all: `√ε` is seven orders above the spectrum's own rounding
    /// band (`3·ε` at this scale), so the measurement resolves the conditioned
    /// direction as penalized and reports a nullity of zero. If this ever stops
    /// holding, the declared case below is passing for a different reason and
    /// this test says so first.
    #[test]
    fn the_conditioning_ridge_is_resolved_as_penalized_when_nothing_is_declared_1561() {
        let (active, _) = super::canonicalize_penalty_specs(
            &[conditioned_affine_block()],
            &[0],
            3,
            "undeclared conditioning ridge",
        )
        .expect("a positive-definite block canonicalizes");
        assert_eq!(active.len(), 1);
        assert_eq!(
            active[0].nullity, 0,
            "the measurement resolves a √ε direction as penalized"
        );
        assert_eq!(active[0].root.nrows(), 3, "all three directions are rooted");
    }

    /// gam#1561: the declaration decides the block's nullity where the design
    /// has one. The same block, with the design declaring one null direction,
    /// roots two directions and reports a nullity of one — the conditioned
    /// direction leaves both the root and `log|S|₊`, which is the charge that
    /// ramps the criterion by `−½` per unit of ρ over the `ln(1/√ε) ≈ 18` units
    /// it takes `½log|H|` to answer.
    #[test]
    fn a_declared_null_direction_leaves_the_root_even_where_the_spectrum_resolves_it_1561() {
        let (active, active_nullspace) = super::canonicalize_penalty_specs(
            &[conditioned_affine_block()],
            &[1],
            3,
            "declared conditioning ridge",
        )
        .expect("a block with one declared null direction canonicalizes");
        assert_eq!(active.len(), 1);
        assert_eq!(
            active[0].nullity, 1,
            "the declaration is the block's nullity"
        );
        assert_eq!(
            active[0].root.nrows(),
            2,
            "the declared direction is not rooted"
        );
        assert_eq!(active_nullspace, vec![1]);
        for eigenvalue in &active[0].positive_eigenvalues {
            assert!(
                *eigenvalue > f64::EPSILON.sqrt(),
                "the kept directions are the two largest, not the conditioned one: \
                 {eigenvalue:e}"
            );
        }
    }

    /// A declaration only ever removes directions. A block the spectrum finds
    /// rank-deficient beyond its declaration keeps the spectrum's answer: the
    /// extra deficiency is about the data (a collinear covariate, an unobserved
    /// level), and telling that apart from a formation error needs a band no
    /// producer carries. This is the direction `gam_problem::structural_penalty_root`
    /// already resolves the same way on the custom-family route.
    #[test]
    fn a_declaration_below_the_measured_nullity_does_not_restore_a_direction_1561() {
        let spec = crate::PenaltySpec::Block {
            local: ndarray::array![[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            col_range: 0..3,
            structure_hint: None,
        };
        let (active, _) =
            super::canonicalize_penalty_specs(&[spec], &[1], 3, "under-declared block")
                .expect("a rank-one block canonicalizes");
        assert_eq!(
            active[0].nullity, 2,
            "the spectrum keeps its two null directions"
        );
        assert_eq!(active[0].root.nrows(), 1);
    }

    /// Positive control for the refusal: a declaration the block cannot carry
    /// at any spectrum. Four null directions on a three-column block is a
    /// disagreement about dimension, not about arithmetic, so it is refused
    /// with both numbers named and no tolerance consulted.
    #[test]
    fn a_declaration_wider_than_its_own_block_is_refused_naming_both_1561() {
        let outcome = super::canonicalize_penalty_specs(
            &[conditioned_affine_block()],
            &[4],
            3,
            "over-declared block",
        );
        let Err(super::EstimationError::InvalidInput(reason)) = &outcome else {
            panic!(
                "a declaration above the block dimension must be refused, got {:?}",
                outcome.as_ref().map(|(active, _)| active.len())
            );
        };
        assert!(
            reason.contains("dimension 3") && reason.contains("4 direction(s)"),
            "the refusal must name both the block and the declaration: {reason}"
        );
    }

    /// A block declared wholly null contributes nothing and is dropped, the
    /// same outcome a numerically zero block already gets.
    #[test]
    fn a_block_declared_wholly_null_is_dropped_1561() {
        let (active, active_nullspace) = super::canonicalize_penalty_specs(
            &[conditioned_affine_block()],
            &[3],
            3,
            "fully declared block",
        )
        .expect("a wholly declared block is a drop, not a refusal");
        assert!(active.is_empty());
        assert!(active_nullspace.is_empty());
    }
}
