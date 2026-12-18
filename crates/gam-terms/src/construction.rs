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

    /// `Π S_k Π` for a penalty in `frame`, or `None` where that is the penalty itself: nothing is
    /// free, or the sizes differ, or [`CanonicalPenalty::projected_out_of_null_directions`] says so.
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
            .map(|penalty| {
                let projected = split.projected_canonical(penalty, PenaltyFrame::Transformed)?;
                Ok(projected.unwrap_or_else(|| penalty.clone()))
            })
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
    /// `N` beyond its rounding. That is the usual case, and the answer is `None`, so a caller that
    /// keeps the original need not copy its root to learn that nothing moved.
    ///
    /// Otherwise a root on a block stays on it if `N` does, and `local` and `positive_eigenvalues`
    /// are made from the new root, so that `Σ positive_eigenvalues = tr(Π S_k Π)`.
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
                "CanonicalPenalty::projected_out_of_null_directions: null-basis row count {} \
                 does not match the penalty's total dimension {}",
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
                    "CanonicalPenalty::projected_out_of_null_directions: SVD of the projected \
                     root failed: {error:?}"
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
mod tests;
