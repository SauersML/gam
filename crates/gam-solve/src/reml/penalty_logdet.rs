//! Canonical penalty pseudo-logdeterminant derivatives.
//!
//! This module provides a single, mathematically correct implementation of
//! L(θ) = log|S(θ)|₊ and all its derivatives with respect to:
//!
//! - `ρ parameters` (log-lambda scaling): S(ρ) = Σ_k λ_k S_k, λ_k = e^{ρ_k}
//! - `τ/ψ parameters` (design-moving): S depends on τ through the penalty
//!   matrices themselves, not just through scalar scaling
//! - `mixed ρ×τ` cross-derivatives
//!
//! # Mathematical foundation
//!
//! For a symmetric positive semidefinite penalty matrix S with eigendecomposition
//! S = U Σ U^T, partition into positive and null eigenspaces:
//!
//! ```text
//! S = U₊ Σ₊ U₊^T,   S⁺ = U₊ Σ₊⁻¹ U₊^T
//! ```
//!
//! The pseudo-logdeterminant on the positive eigenspace is:
//!
//! ```text
//! L = log|S|₊ = Σ_{σ_i > ε} log σ_i
//! ```
//!
//! ## ρ-derivatives (fixed nullspace)
//!
//! For S(ρ) = Σ_k λ_k S_k where the nullspace N(S) = ∩_k N(S_k) is
//! independent of ρ:
//!
//! ```text
//! ∂_ρk L = λ_k tr(S⁺ S_k)
//! ∂²_ρk ρl L = δ_{kl} ∂_ρk L − λ_k λ_l tr(S⁺ S_k S⁺ S_l)
//! ```
//!
//! ## τ/ψ-derivatives (design-moving, fixed nullspace rank)
//!
//! For general parameter τ_i where S_{τ_i} = ∂S/∂τ_i:
//!
//! ```text
//! ∂_τi L = tr(S⁺ S_{τ_i})
//! ∂²_τi τj L = tr(S⁺ S_{τ_i τ_j}) − tr(S⁺ S_{τ_i} S⁺ S_{τ_j})
//!              + 2 tr(Σ₊⁻² L_i L_j^T)           [moving-nullspace correction]
//! ```
//!
//! where L_i = U₊^T S_{τ_i} U₀ is the leakage matrix from positive into null
//! eigenspace.
//!
//! ## Computational approach
//!
//! A single eigendecomposition of S produces:
//! - W factor: W (p × rank) with W W^T = S⁺, where W_{:,j} = u_j / √σ_j up to a correction by
//!   rounding (`from_eigensystem`)
//! - Y_k = W^T S_k W (reduced-space representation): tr(S⁺ S_k) = tr(Y_k),
//!   tr(S⁺ S_k S⁺ S_l) = tr(Y_k Y_l^T)
//! - U₀ (null eigenvectors) and Σ₊⁻² for the moving-nullspace correction

use gam_terms::construction::{CanonicalPenalty, CoupledCoefficients};
use ndarray::{Array1, Array2, Axis, s};
use rayon::prelude::*;
use std::ops::Range;
use std::sync::{Arc, Mutex};

use gam_linalg::dense::trace_product;
use gam_linalg::faer_ndarray::{FaerCholesky, FaerSvd, fast_ab, fast_ata};
use gam_linalg::roundoff::accumulation_growth;
use gam_linalg::triangular::forward_substitution_lower_matrix;

/// A root `R` of a symmetric PSD `S`, i.e. `RᵀR = S`, taken from `S`'s OWN
/// eigensystem and truncated at `S`'s own relative noise floor.
///
/// `S` here is always a λ-FREE unit penalty component, so its spectrum is
/// well-scaled and this eigendecomposition is a benign `O(ε)` operation — the
/// dynamic range that makes the weighted sum hard lives in the λ's, not here.
///
/// Rows are `√σ_i · u_iᵀ` for the modes above the floor, so `R` is
/// `rank × dim`. Reduced penalty projections built as `Rᵀ(RW)` instead of
/// `WᵀSW` are Grams: they cannot go negative, and a direction `w` orthogonal to
/// `range(S)` contributes `‖Rw‖² = O(ε²‖S‖)` rather than `wᵀSw = O(ε‖S‖)`.
/// Squaring the residual instead of carrying it linearly is the whole point —
/// see [`PenaltyPseudologdet::rho_derivatives`] (#2644).
fn psd_component_root(s: ndarray::ArrayView2<'_, f64>) -> Result<Array2<f64>, String> {
    let (evals, evecs) = gam_terms::construction::resolved_penalty_eigenpairs(s)
        .map_err(|e| format!("PenaltyPseudologdet component root: {e}"))?;
    Ok(Array2::from_shape_fn((evals.len(), s.nrows()), |(mode, column)| {
        evals[mode].sqrt() * evecs[[column, mode]]
    }))
}

/// The spectrum of a penalty sum, from the SVD of its stacked scaled roots.
struct StackedSpectrum {
    /// `σ_i²`, ascending.
    values: Array1<f64>,
    vectors: Array2<f64>,
    /// The stack `A` itself, `S = AᵀA`.
    stacked: Array2<f64>,
    /// The components that were given without a root: `λ`, the root from the component's own
    /// eigensystem, and its columns.
    own_roots: Vec<(f64, Array2<f64>, Range<usize>)>,
}

/// How far `log|S|₊` can move because the root of one component `S_k`, in rows `√σ_i·u_iᵀ`, came
/// from `S_k`'s eigensystem, whose error is `δ = m·ε·‖S_k‖`. With `S⁺ = WWᵀ` and `U` the `u_i`:
///
/// - its eigenvalues move by `δ` each. That is at most `δ·Σ_i 1/σ_i`, since `C·S⁺·Cᵀ ≤ I` for the
///   scaled root `C` of a summand;
/// - its eigenvectors tilt out of its range, which moves `S_k` by `δ` between the range and the
///   rest. That counts as far as `S⁺` couples the two: `2λ_k·δ·‖U·S⁺·(I − UᵀU)‖_F`.
pub(crate) fn own_root_error(
    root: ndarray::ArrayView2<'_, f64>,
    lambda: f64,
    w_factor: &Array2<f64>,
    columns: Range<usize>,
) -> f64 {
    let modes: Vec<f64> = root.rows().into_iter().map(|row| row.dot(&row)).collect();
    let largest = modes.iter().copied().fold(0.0_f64, f64::max);
    let mut unit = root.to_owned();
    for (mut row, mode) in unit.rows_mut().into_iter().zip(&modes) {
        row /= mode.sqrt();
    }
    let through = unit.dot(&w_factor.slice(s![columns.clone(), ..]));
    let mut outside = through.dot(&w_factor.t());
    let inside = outside.slice(s![.., columns.clone()]).dot(&unit.t()).dot(&unit);
    outside.slice_mut(s![.., columns.clone()]).scaled_add(-1.0, &inside);
    let coupling = outside.iter().map(|value| value * value).sum::<f64>().sqrt();
    columns.len() as f64
        * f64::EPSILON
        * largest
        * (modes.iter().map(|mode| mode.recip()).sum::<f64>() + 2.0 * lambda * coupling)
}

/// The disjoint ranges of coefficients that dense penalties act on, ascending, or all coefficients
/// where that is one range.
///
/// This does what [`gam_terms::construction::coupled_by_roots`] does for canonical penalties, but
/// reads the ranges off the matrices: a dense penalty says nowhere which columns are its own.
fn disjoint_diagonal_blocks(s_k_matrices: &[Array2<f64>], p_dim: usize) -> Vec<Range<usize>> {
    // A symmetric matrix acts on coordinate `i` if its row `i` has a nonzero.
    let mut spans: Vec<(usize, usize)> = s_k_matrices
        .iter()
        .filter_map(|s_k| {
            let mut acting = (0..p_dim).filter(|&i| s_k.row(i).iter().any(|&value| value != 0.0));
            let first = acting.next()?;
            Some((first, acting.next_back().unwrap_or(first) + 1))
        })
        .collect();
    spans.sort_unstable();
    let mut blocks: Vec<Range<usize>> = Vec::with_capacity(spans.len());
    for (start, end) in spans {
        match blocks.last_mut() {
            // Spans that only touch share no coordinate, and their penalties never couple.
            Some(last) if start < last.end => last.end = last.end.max(end),
            _ => blocks.push(start..end),
        }
    }
    if blocks.len() > 1 { blocks } else { vec![0..p_dim] }
}

/// Structural rank of a set of penalty components — ONE rule, shared with the
/// reparameterization's penalized/null split
/// (`gam_terms::construction::balanced_penalty_structural_rank`): the rank of
/// the Frobenius-balanced sum `Σ_k S_k/‖S_k‖_F`, counting the eigenvalues
/// resolved from zero at the sum's own assembly band (#4057). A rank read from
/// the unweighted sum disagrees with the split once one component's norm is
/// small against another's, and the criterion then has no interior optimum in ρ
/// (#2454).
fn structural_rank_from_components<'a, I>(components: I, p_dim: usize) -> Result<usize, String>
where
    I: IntoIterator<Item = ndarray::ArrayView2<'a, f64>>,
{
    gam_terms::construction::balanced_penalty_structural_rank(
        components.into_iter().map(|view| (view, 0..p_dim)),
        p_dim,
    )
    .map_err(|error| format!("PenaltyPseudologdet structural rank: {error}"))
}

/// The penalties that carry weight at `lambdas`. Which coefficients they couple, and with what
/// structural rank, is λ-free given this set.
fn active_penalties(lambdas: &[f64], count: usize) -> Result<Vec<usize>, String> {
    let lambdas = &lambdas[..count.min(lambdas.len())];
    match lambdas.iter().find(|lambda| !(lambda.is_finite() && **lambda >= 0.0)) {
        Some(lambda) => {
            Err(format!("PenaltyPseudologdet requires finite λ ≥ 0, got {lambda}"))
        }
        None => Ok((0..lambdas.len()).filter(|&k| lambdas[k] > 0.0).collect()),
    }
}

fn coupled_by_roots(
    penalties: &[CanonicalPenalty],
    active: &[usize],
    p_total: usize,
) -> Result<Vec<CoupledCoefficients>, String> {
    gam_terms::construction::coupled_by_roots(penalties, active, p_total)
        .map_err(|error| format!("PenaltyPseudologdet structural rank: {error}"))
}

/// One summand `λ·S` of a penalty sum, on the columns `col_range`.
struct ScaledComponent<'a> {
    lambda: f64,
    local: ndarray::ArrayView2<'a, f64>,
    /// The root the penalty was built from. `None` where only `S` is known: its
    /// root is then taken from its eigensystem, which resolves `σ²` to `ε·σ²_max`
    /// where the root itself resolves `σ` to `ε·σ_max`.
    root: Option<ndarray::ArrayView2<'a, f64>>,
    col_range: Range<usize>,
}

/// The coefficients that one fixed penalty list couples, with their structural ranks, computed once
/// and reused at every λ: they depend on which penalties are active, never on their weights. The
/// list is held here, so they can only be read against it.
#[derive(Debug)]
pub(crate) struct PenaltyUnitSpectra {
    penalties: Arc<Vec<CanonicalPenalty>>,
    sets: Mutex<Vec<(Vec<usize>, Arc<Vec<CoupledCoefficients>>)>>,
}

impl PenaltyUnitSpectra {
    pub(crate) fn new(penalties: Arc<Vec<CanonicalPenalty>>) -> Self {
        Self { penalties, sets: Mutex::new(Vec::new()) }
    }

    /// Whether these spectra were built from exactly this penalty list.
    pub(crate) fn serves(&self, penalties: &Arc<Vec<CanonicalPenalty>>) -> bool {
        Arc::ptr_eq(&self.penalties, penalties)
    }

    fn coupled(
        &self,
        active: &[usize],
        p_total: usize,
    ) -> Result<Arc<Vec<CoupledCoefficients>>, String> {
        let lookup = |known: &[(Vec<usize>, Arc<Vec<CoupledCoefficients>>)]| {
            known.iter().find(|(own, _)| own == active).map(|(_, sets)| Arc::clone(sets))
        };
        if let Some(sets) = lookup(&self.sets.lock().expect("rank cache lock poisoned")) {
            return Ok(sets);
        }
        let sets = Arc::new(coupled_by_roots(&self.penalties, active, p_total)?);
        let mut known = self.sets.lock().expect("rank cache lock poisoned");
        if lookup(&known).is_none() {
            known.push((active.to_vec(), Arc::clone(&sets)));
        }
        Ok(sets)
    }
}

/// Where the rank of a sum of penalties on the same columns is read.
#[derive(Clone, Copy)]
enum RankRule<'a> {
    /// On the balanced sum, as the reparameterization's split reads it, once for all λ if there
    /// are spectra to keep it in.
    Balanced(Option<&'a PenaltyUnitSpectra>),
    /// On the roots: one penalty has as many directions as its root has rows, and a sum at least
    /// as many as each of its penalties.
    Roots,
}

impl RankRule<'_> {
    /// The coefficients that the `active` penalties couple, and how many of their directions are
    /// penalized.
    fn coupled(
        self,
        penalties: &[CanonicalPenalty],
        active: &[usize],
        p_total: usize,
    ) -> Result<Arc<Vec<CoupledCoefficients>>, String> {
        match self {
            Self::Balanced(Some(spectra)) => spectra.coupled(active, p_total),
            Self::Balanced(None) => coupled_by_roots(penalties, active, p_total).map(Arc::new),
            Self::Roots => {
                let mut sets = coupled_by_roots(penalties, active, p_total)?;
                for set in &mut sets {
                    let on_set = |&k: &usize| penalties[k].on_columns(&set.columns);
                    let rows: Vec<usize> =
                        active.iter().filter_map(on_set).map(|own| own.root.nrows()).collect();
                    let most = rows.iter().copied().max().unwrap_or(0);
                    set.rank = if rows.len() > 1 { set.rank.max(most) } else { most };
                }
                Ok(Arc::new(sets))
            }
        }
    }
}

/// A set of coefficients that was decomposed by itself, with its columns of `W`.
#[derive(Clone, Debug)]
pub(crate) struct PenaltyBlockSpan {
    /// The block's coefficients, ascending.
    pub(crate) columns: Vec<usize>,
    pub(crate) rank_start: usize,
    pub(crate) rank_end: usize,
    /// Set when the block's eigenvectors are coordinate vectors (every
    /// component diagonal): entry `j` is the block-local row of the single
    /// nonzero of W column `rank_start + j`. Reduced projections of diagonal
    /// penalties are then diagonal and cost O(rank) instead of O(block³).
    pub(crate) diagonal_rows: Option<Vec<usize>>,
}

/// `log|S|₊` with the eigenspaces of `S`, from which every derivative is read.
#[derive(Clone, Debug)]
pub struct PenaltyPseudologdet {
    /// W factor: p × rank, with W W^T = S⁺.
    pub(crate) w_factor: Array2<f64>,
    /// Null-space eigenvectors U₀: p × nullity (for moving-nullspace corrections).
    /// `None` if nullity == 0.
    pub(crate) u_null: Option<Array2<f64>>,
    /// Inverse squared eigenvalues on the positive eigenspace: σ_i^{-2}.
    /// Length = rank. Used for the moving-nullspace correction: tr(Σ₊⁻² L_i L_j^T).
    pub(crate) inv_evals_sq: Array1<f64>,
    /// Positive eigenspace rank.
    pub(crate) rank: usize,
    /// log|S|₊ = Σ log σ_i for positive eigenvalues.
    pub(crate) value: f64,
    /// How far rounding can have moved `value`, to first order.
    pub(crate) value_error: f64,
    /// The blocks the eigenspace was assembled from, where it was.
    pub(crate) block_spans: Vec<PenaltyBlockSpan>,
}

/// `Y_k = WᵀS_kW` restricted to the W columns of one span. A diagonal
/// penalty against a span whose W columns are scaled coordinate
/// vectors gives a diagonal `Y_k`, stored as its diagonal.
enum ReducedY {
    Dense(Array2<f64>),
    Diagonal(Array1<f64>),
}

struct ReducedPenalty {
    span: Option<usize>,
    /// First W column `y` is indexed from.
    rank_offset: usize,
    y: ReducedY,
}

impl ReducedPenalty {
    /// A projection against every W column.
    fn over_all_columns(y: Array2<f64>) -> Self {
        Self {
            span: None,
            rank_offset: 0,
            y: ReducedY::Dense(y),
        }
    }
}

impl PenaltyPseudologdet {
    /// Of no penalties at all.
    fn empty() -> Self {
        Self {
            w_factor: Array2::zeros((0, 0)),
            u_null: None,
            inv_evals_sq: Array1::zeros(0),
            rank: 0,
            value: 0.0,
            value_error: 0.0,
            block_spans: Vec::new(),
        }
    }

    /// Build from block-local `Penalty` values and current lambdas.
    ///
    /// Each set of coefficients that the penalties couple is decomposed by itself. The curves of
    /// the levels of `bs="fs"` are such sets, although they share their penalties: `G` levels of
    /// `q` coefficients take `G·q³` work and not `(G·q)³`.
    ///
    /// This is the preferred entry point for REML logdet computation.  For
    /// canonical penalties, the structural positive rank is computed from the
    /// unweighted active penalty span and then applied to the current weighted
    /// spectrum. That keeps real range-space modes active even when one lambda
    /// is tiny relative to another same-block penalty.
    pub fn from_penalties(
        penalties: &[CanonicalPenalty],
        lambdas: &[f64],
        p_total: usize,
    ) -> Result<Self, String> {
        Self::from_penalties_at_rank(penalties, lambdas, p_total, RankRule::Balanced(None))
    }

    /// [`Self::from_penalties`] of penalties whose objective is read off their roots: the rank is
    /// that of the roots, so no direction the objective charges is missing here.
    pub fn from_penalty_roots(
        penalties: &[CanonicalPenalty],
        lambdas: &[f64],
        p_total: usize,
    ) -> Result<Self, String> {
        Self::from_penalties_at_rank(penalties, lambdas, p_total, RankRule::Roots)
    }

    /// [`Self::from_penalties`] over the penalty list `spectra` was built
    /// from, reading each block's structural rank from `spectra` instead of
    /// recomputing it. The result is
    /// bit-identical to [`Self::from_penalties`] on the same inputs.
    pub(crate) fn from_penalty_spectra(
        spectra: &PenaltyUnitSpectra,
        lambdas: &[f64],
        p_total: usize,
    ) -> Result<Self, String> {
        let rank = RankRule::Balanced(Some(spectra));
        Self::from_penalties_at_rank(&spectra.penalties, lambdas, p_total, rank)
    }

    fn from_penalties_at_rank(
        penalties: &[CanonicalPenalty],
        lambdas: &[f64],
        p_total: usize,
        rank: RankRule<'_>,
    ) -> Result<Self, String> {
        if penalties.is_empty() {
            return Ok(Self::empty());
        }

        let active = active_penalties(lambdas, penalties.len())?;
        let sets = rank.coupled(penalties, &active, p_total)?;
        let decompose = |set: &CoupledCoefficients| -> Result<(Vec<usize>, Self), String> {
            let parts: Vec<_> = penalties
                .iter()
                .zip(lambdas)
                .filter_map(|(penalty, &lambda)| Some((lambda, penalty.on_columns(&set.columns)?)))
                .collect();
            let components: Vec<ScaledComponent<'_>> = parts
                .iter()
                .map(|(lambda, part)| ScaledComponent {
                    lambda: *lambda,
                    local: part.local.view(),
                    root: Some(part.root.view()),
                    col_range: part.place.clone(),
                })
                .collect();
            let block = Self::from_scaled_components(&components, set.columns.len(), set.rank)?;
            Ok((set.columns.clone(), block))
        };
        let blocks: Vec<(Vec<usize>, Self)> = if !gam_runtime::parallel::at_top_level() {
            sets.iter().map(decompose).collect::<Result<_, String>>()?
        } else {
            gam_runtime::parallel::fan_out(|| {
                sets.par_iter().map(decompose).collect::<Result<_, String>>()
            })?
        };
        Ok(Self::from_blocks(p_total, blocks))
    }

    /// The sum of `blocks`, each with its coefficients. A coefficient that no block has is
    /// unpenalized (gam#2454: counting the uncovered intercept as a rank-1 block reported
    /// `rank = 10` beside an `E` of 9 rows and a `log|S|₊` growing at exactly 9 per unit ρ).
    fn from_blocks(p_total: usize, blocks: Vec<(Vec<usize>, Self)>) -> Self {
        let rank: usize = blocks.iter().map(|(_, block)| block.rank).sum();
        let mut whole = Self {
            w_factor: Array2::zeros((p_total, rank)),
            u_null: None,
            inv_evals_sq: Array1::zeros(rank),
            rank,
            value: blocks.iter().map(|(_, block)| block.value).sum(),
            value_error: blocks.iter().map(|(_, block)| block.value_error).sum(),
            block_spans: Vec::with_capacity(blocks.len()),
        };
        let mut u_null = Array2::<f64>::zeros((p_total, p_total - rank));
        let mut covered = vec![false; p_total];
        let (mut kept, mut free) = (0, 0);
        for (columns, block) in blocks {
            let own = kept..kept + block.rank;
            let own_free = free..free + block.u_null.as_ref().map_or(0, Array2::ncols);
            for (row, &column) in columns.iter().enumerate() {
                covered[column] = true;
                whole.w_factor.slice_mut(s![column, own.clone()]).assign(&block.w_factor.row(row));
                if let Some(directions) = &block.u_null {
                    u_null.slice_mut(s![column, own_free.clone()]).assign(&directions.row(row));
                }
            }
            whole.inv_evals_sq.slice_mut(s![own.clone()]).assign(&block.inv_evals_sq);
            (kept, free) = (own.end, own_free.end);
            if block.rank > 0 {
                let diagonal_rows =
                    block.block_spans.into_iter().next().and_then(|span| span.diagonal_rows);
                whole.block_spans.push(PenaltyBlockSpan {
                    columns,
                    rank_start: own.start,
                    rank_end: own.end,
                    diagonal_rows,
                });
            }
        }
        for column in (0..p_total).filter(|&column| !covered[column]) {
            u_null[[column, free]] = 1.0;
            free += 1;
        }
        assert_eq!(free, p_total - rank, "the blocks and their null directions fill the space");
        whole.u_null = (free > 0).then_some(u_null);
        whole
    }

    /// Build from the unscaled penalty matrices and their current λ. A matrix comes without the root
    /// it was built from, so it is priced from one of its own eigensystem ([`own_root_error`]).
    ///
    /// Each disjoint range of coefficients is decomposed by itself, as in [`Self::from_penalties`].
    /// Beside a stronger term, the directions of a term whose `λ_t` falls keep their digits that
    /// way. They carry the `−½ρ_t` of `−½log|S|₊` that makes the criterion rise as `ρ_t → −∞`;
    /// without it the search ran to the lower bound of `ρ_t` and never ended (#1237).
    pub fn from_components(s_k_matrices: &[Array2<f64>], lambdas: &[f64]) -> Result<Self, String> {
        let Some(first) = s_k_matrices.first() else {
            return Ok(Self::empty());
        };
        let p_dim = first.nrows();
        assert!(s_k_matrices.iter().all(|s_k| s_k.dim() == (p_dim, p_dim)));
        let mut parts: Vec<(Vec<usize>, Self)> = Vec::new();
        for block in disjoint_diagonal_blocks(s_k_matrices, p_dim) {
            let components: Vec<ScaledComponent<'_>> = s_k_matrices
                .iter()
                .zip(lambdas)
                .map(|(s_k, &lambda)| ScaledComponent {
                    lambda,
                    local: s_k.slice(s![block.clone(), block.clone()]),
                    root: None,
                    col_range: 0..block.len(),
                })
                .filter(|part| part.lambda != 0.0 && part.local.iter().any(|&value| value != 0.0))
                .collect();
            let rank = structural_rank_from_components(
                components.iter().map(|part| part.local),
                block.len(),
            )?;
            let own = Self::from_scaled_components(&components, block.len(), rank)?;
            parts.push((block.collect(), own));
        }
        Ok(Self::from_blocks(p_dim, parts))
    }

    /// Eigensystem of `Σ_k λ_k S_k` computed from the STACKED
    /// SCALED SQUARE ROOTS, never from the assembled weighted matrix.
    ///
    /// Forming `Σ λ_k S_k` and eigendecomposing it squares the conditioning:
    /// a structurally-positive mode whose singular value is a factor `t`
    /// below the dominant scale becomes an eigenvalue a factor `t²` below it,
    /// and once `t² < ε` the eigh result for that mode is pure roundoff — it
    /// can come out NEGATIVE, which the structural rank then rejects and
    /// a mid-optimization outer evaluation dies (observed on a plain
    /// `y ~ s(x)` fit whose bend/shrinkage λ ratio crossed ~1e16 during
    /// an ARC probe). Stacking the per-component scaled roots
    /// `A = [√λ_1·C_1; …; √λ_K·C_K]` with `S_k = C_kᵀC_k` and taking
    /// singular values keeps every mode at its ROOT scale: the same mode is
    /// visible until `t < ε`, i.e. down to weighted-eigenvalue ratios of
    /// ~1e-32 — beyond any λ ratio the optimizer can express. Eigenvalues are
    /// `σ_i²` and eigenvectors are the right singular vectors, so the result
    /// plugs into the same [`Self::from_eigensystem`] tail.
    ///
    /// A component's rows are those of its root, placed at `col_range`. One given without a root
    /// has it from its own eigensystem, and [`own_root_error`] says what that costs.
    fn eigensystem_from_scaled_roots(
        components: &[ScaledComponent<'_>],
        p_dim: usize,
    ) -> Result<StackedSpectrum, String> {
        // Collect scaled root rows.
        let mut rows: Vec<Array1<f64>> = Vec::new();
        let mut own_roots = Vec::new();
        for ScaledComponent { lambda, local, root, col_range } in components {
            if !(lambda.is_finite() && *lambda >= 0.0) {
                return Err(format!(
                    "PenaltyPseudologdet scaled-root eigensystem requires finite λ ≥ 0, got {lambda}"
                ));
            }
            if *lambda == 0.0 {
                continue;
            }
            let own;
            let root = match root {
                Some(root) => *root,
                None => {
                    own = psd_component_root(*local)?;
                    own_roots.push((*lambda, own.clone(), col_range.clone()));
                    own.view()
                }
            };
            if root.ncols() != col_range.len() || col_range.end > p_dim {
                return Err(format!(
                    "PenaltyPseudologdet component root {}x{} does not fit col_range {col_range:?} in dimension {p_dim}",
                    root.nrows(),
                    root.ncols()
                ));
            }
            for root_row in root.rows() {
                let mut row = Array1::<f64>::zeros(p_dim);
                row.slice_mut(s![col_range.clone()])
                    .scaled_add(lambda.sqrt(), &root_row);
                rows.push(row);
            }
        }
        // Pad with zero rows so the thin SVD's right factor spans all of ℝᵖ
        // (zero rows change neither the singular values nor the right
        // singular vectors).
        while rows.len() < p_dim {
            rows.push(Array1::<f64>::zeros(p_dim));
        }
        let mut stacked = Array2::<f64>::zeros((rows.len(), p_dim));
        for (i, row) in rows.iter().enumerate() {
            stacked.row_mut(i).assign(row);
        }
        let (_, singular, vt) = stacked
            .svd(false, true)
            .map_err(|_| "PenaltyPseudologdet stacked-root SVD did not converge".to_string())?;
        let vt = vt.ok_or_else(|| {
            "PenaltyPseudologdet stacked-root SVD returned no right factor".to_string()
        })?;
        if vt.nrows() < p_dim || singular.len() < p_dim {
            return Err(format!(
                "PenaltyPseudologdet stacked-root SVD returned a thin right factor ({}x{}, {} singular values) for dimension {p_dim}",
                vt.nrows(),
                vt.ncols(),
                singular.len()
            ));
        }
        // Singular values are descending; from_eigensystem expects ascending
        // eigenvalues with matching eigenvector columns.
        let mut evals = Array1::<f64>::zeros(p_dim);
        let mut evecs = Array2::<f64>::zeros((p_dim, p_dim));
        for j in 0..p_dim {
            let src = p_dim - 1 - j;
            let sv = singular[src];
            evals[j] = sv * sv;
            for row in 0..p_dim {
                evecs[[row, j]] = vt[[src, row]];
            }
        }
        Ok(StackedSpectrum { values: evals, vectors: evecs, stacked, own_roots })
    }

    /// `log|Σ_k λ_k S_k|₊` on `p_dim` coefficients, `rank` of whose directions are penalized.
    fn from_scaled_components(
        components: &[ScaledComponent<'_>],
        p_dim: usize,
        rank: usize,
    ) -> Result<Self, String> {
        if components.iter().all(|part| gam_terms::construction::is_diagonal(part.local)) {
            return Self::from_diagonal_components(components, p_dim, rank);
        }
        let spectrum = Self::eigensystem_from_scaled_roots(components, p_dim)?;
        let mut pld = Self::from_eigensystem(&spectrum, rank)?;
        for (lambda, root, columns) in spectrum.own_roots {
            pld.value_error += own_root_error(root.view(), lambda, &pld.w_factor, columns);
        }
        Ok(pld)
    }

    /// [`Self::from_scaled_components`] when every component is
    /// diagonal (a ridge, or a random-effect variance over thousands of
    /// levels). `Σ λ_k S_k` is then diagonal: its eigenvalues are its
    /// diagonal entries, exact, and its eigenvectors the coordinate vectors,
    /// so the per-component eigendecompositions and the stacked-root SVD
    /// (O(p³) each) reduce to per-coordinate arithmetic. Each component keeps the
    /// entries its structural rank counts, and the
    /// positive/null split, value and W-factor follow [`Self::from_eigensystem`]
    /// on the ascending spectrum.
    fn from_diagonal_components(
        components: &[ScaledComponent<'_>],
        p_dim: usize,
        rank: usize,
    ) -> Result<Self, String> {
        let mut diag = vec![0.0_f64; p_dim];
        for ScaledComponent { lambda, local, col_range, .. } in components {
            if !(lambda.is_finite() && *lambda >= 0.0) {
                return Err(format!(
                    "PenaltyPseudologdet scaled-root eigensystem requires finite λ ≥ 0, got {lambda}"
                ));
            }
            if *lambda == 0.0 {
                continue;
            }
            let bd = local.nrows();
            if local.ncols() != bd || col_range.len() != bd || col_range.end > p_dim {
                return Err(format!(
                    "PenaltyPseudologdet component block {bd}x{} does not fit col_range {col_range:?} in dimension {p_dim}",
                    local.ncols()
                ));
            }
            let resolved = gam_terms::construction::resolved_diagonal_entries(local.diag());
            for (li, &ev) in local.diag().iter().enumerate() {
                if resolved[li] {
                    diag[col_range.start + li] += lambda * ev;
                }
            }
        }
        // Ascending spectrum; ties keep coordinate order.
        let mut order: Vec<usize> = (0..p_dim).collect();
        order.sort_by(|&a, &b| diag[a].total_cmp(&diag[b]).then(a.cmp(&b)));
        let evals: Vec<f64> = order.iter().map(|&i| diag[i]).collect();
        let first = Self::first_penalized(&evals, rank)?;
        let rank = p_dim - first;
        let value: f64 = evals[first..].iter().map(|ev| ev.ln()).sum();
        let mut w_factor = Array2::<f64>::zeros((p_dim, rank));
        let mut inv_evals_sq = Array1::<f64>::zeros(rank);
        for (col, (&row, ev)) in order[first..].iter().zip(&evals[first..]).enumerate() {
            inv_evals_sq[col] = 1.0 / (ev * ev);
            w_factor[[row, col]] = 1.0 / ev.sqrt();
        }
        let diagonal_rows = order[first..].to_vec();
        let u_null = (first > 0).then(|| {
            let mut u0 = Array2::<f64>::zeros((p_dim, first));
            for (col, &row) in order[..first].iter().enumerate() {
                u0[[row, col]] = 1.0;
            }
            u0
        });
        Ok(Self {
            w_factor,
            u_null,
            inv_evals_sq,
            rank,
            value,
            // Each entry is a sum of products without a cancellation, read off a logarithm.
            value_error: rank as f64
                * gam_linalg::roundoff::accumulation_growth(components.len() + 2),
            block_spans: vec![PenaltyBlockSpan {
                columns: (0..p_dim).collect(),
                rank_start: 0,
                rank_end: rank,
                diagonal_rows: Some(diagonal_rows),
            }],
        })
    }

    /// Where the penalized directions begin in an ascending spectrum: they are its last `rank`
    /// values, all of them positive. Their number is the penalties' and is not read off the
    /// spectrum. A direction whose λ is far below another's is still penalized, and a criterion
    /// without its `log λ` stops the λ of a bend on its way up (#1266).
    fn first_penalized(evals: &[f64], rank: usize) -> Result<usize, String> {
        let first = evals.len().saturating_sub(rank);
        match evals[first..].iter().find(|eval| !(eval.is_finite() && **eval > 0.0)) {
            Some(eval) => Err(format!(
                "PenaltyPseudologdet structural rank {rank} selected the non-positive eigenvalue \
                 {eval}"
            )),
            None => Ok(first),
        }
    }

    /// `log|S|₊` and its eigenspaces from the spectrum of the stacked scaled roots `A`, `S = AᵀA`.
    ///
    /// The SVD errs by `δ = max(m, p)·ε·σ_max(A)` in `A`, so a small `σ_j` is wrong by `δ/σ_j`, and
    /// with it `log|S|₊` and its slopes: 3e-8 at a ratio of 1e16 between two strengths. But for any
    /// basis `V` of the range and `W = V·diag(1/σ_j)`, whatever the `σ_j`,
    ///
    /// ```text
    /// log|VᵀSV| = Σ_j ln σ_j² + log|WᵀSW|,
    /// ```
    ///
    /// and `W·L⁻ᵀ` with `WᵀSW = LLᵀ` has the metric of `S⁺` on `V` exactly. `WᵀSW` is the Gram of
    /// `A·W` and the identity but for rounding. What is left of the SVD's error is the tilt of `V`
    /// out of the range, of which the determinant sees the square `(δ/σ_j)²`.
    ///
    /// `L` goes from the largest `σ_j` to the smallest. So a column of `W` takes in shorter ones
    /// only, and stays along its own direction.
    ///
    /// Any factorization of the assembled `S` is only good to `ε·κ(S)`. At the `κ = 1.4e14` where
    /// this was measured, Cholesky was wrong by 1.4e-2, 340 times the smallest decrease that the
    /// outer line search has to see, and fits ended short of their optimum (#2644).
    fn from_eigensystem(spectrum: &StackedSpectrum, rank: usize) -> Result<Self, String> {
        let evals = spectrum.values.as_slice().expect("a fresh array is contiguous");
        let p_dim = evals.len();
        let first = Self::first_penalized(evals, rank)?;
        let falling: Vec<usize> = (first..p_dim).rev().collect();
        let scaled = Array2::from_shape_fn((p_dim, falling.len()), |(row, col)| {
            spectrum.vectors[[row, falling[col]]] / evals[falling[col]].sqrt()
        });
        let on_range = fast_ab(&spectrum.stacked, &scaled);
        let gram = fast_ata(&on_range);
        let factor = gram.cholesky(faer::Side::Lower).map_err(|error| {
            format!("PenaltyPseudologdet: the penalized directions are not independent: {error}")
        })?;
        let rising: Vec<usize> = (0..falling.len()).rev().collect();
        let w_factor = forward_substitution_lower_matrix(&factor.lower_triangular(), scaled.t())
            .reversed_axes()
            .select(Axis(1), &rising);

        // The product `A·W` is off by `γ·|A||W|` in each entry, and the diagonal of its Gram by what
        // that makes of the entries' squares.
        let growth = accumulation_growth(p_dim + 2);
        let sizes = fast_ab(&spectrum.stacked.mapv(f64::abs), &scaled.mapv(f64::abs));
        let product =
            |(&entry, &size): (&f64, &f64)| growth * size * (2.0 * entry.abs() + growth * size);
        let products: f64 = on_range.iter().zip(&sizes).map(product).sum();
        let rows = spectrum.stacked.nrows();
        let relative = f64::EPSILON * rows.max(p_dim) as f64;
        let largest = evals.iter().fold(0.0_f64, |largest, &value| largest.max(value));
        let tilt = |&own: &f64| if first > 0 { relative * relative * largest / own } else { 0.0 };
        let logarithms = evals[first..].iter().map(|own| own.ln().abs()).sum::<f64>();
        let rank = falling.len();
        let value_error = products
            + evals[first..].iter().map(tilt).sum::<f64>()
            + relative * rank as f64
            + accumulation_growth(rows + 1) * gram.diag().sum()
            + accumulation_growth(rank + 1) * logarithms;
        Ok(Self {
            w_factor,
            u_null: (first > 0).then(|| spectrum.vectors.slice(s![.., ..first]).to_owned()),
            inv_evals_sq: evals[first..].iter().map(|own| 1.0 / (own * own)).collect(),
            rank,
            value: evals[first..].iter().map(|own| own.ln()).sum::<f64>()
                + 2.0 * factor.diag().iter().map(|pivot| pivot.ln()).sum::<f64>(),
            value_error,
            block_spans: Vec::new(),
        })
    }

    /// log|S|₊.
    pub fn value(&self) -> f64 {
        self.value
    }

    /// How far rounding can have moved [`Self::value`], to first order. The slopes in the log
    /// strengths are as good: each is a trace on the same directions, in the same metric.
    pub fn value_error(&self) -> f64 {
        self.value_error
    }

    /// Positive eigenspace rank.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Ambient dimension p of the penalty space this factorization lives in.
    ///
    /// Consumers that share one factorization across code paths (#931: the
    /// `EvalShared` cell) use this to assert they are contracting against an
    /// object built in the frame they expect.
    pub fn dim(&self) -> usize {
        self.w_factor.nrows()
    }

    // ── Reduced-space representations ──────────────────────────────────────

    /// The reduced penalty projection `Y = WᵀSW` for a PSD `S = RᵀR`, built as
    /// the GRAM of `M = R·W` instead of by contracting `S`.
    ///
    /// Algebraically identical; numerically not. `WᵀSW` carries `S`'s roundoff
    /// LINEARLY: a `W` column `w` on a direction where `S` vanishes still
    /// returns `wᵀSw = O(ε‖S‖‖w‖²)`, and `W`'s columns are scaled by
    /// `σ_i(S_λ)^{-1/2}`, so that residual is divided by the SMALLEST penalty
    /// eigenvalue and then multiplied by `λ_k` in `∂_ρk L = λ_k tr(Y_k)` — an
    /// `O(ε·κ(S_λ))` error on a quantity bounded by `rank(S_k)`.
    ///
    /// Measured on two dense components at a `λ` ratio of `1.4e14`:
    /// the contracted form gives `3.00758` for a slope of exactly 3. At the `κ ≈ 3.5e19` the
    /// `te(a,b)` witness of #2644 reaches, the same error term is `O(1e3)`.
    ///
    /// The Gram form squares that residual instead: `‖Rw‖² = O(ε²‖S‖‖w‖²)`. It
    /// is also PSD by construction, so `tr(Y)` can never come out negative.
    fn reduced_from_root(m: &Array2<f64>) -> Array2<f64> {
        m.t().dot(m)
    }

    /// `S'` on the two eigenspaces of `S`, which every pair of the coordinate reads.
    pub fn reduced_motion(&self, moved: &super::PenaltyMotion) -> ReducedMotion {
        if self.rank == 0 {
            return ReducedMotion { kept: Array2::zeros((0, 0)), leaked: None };
        }
        ReducedMotion {
            kept: moved.within(&self.w_factor),
            leaked: self.u_null.as_ref().map(|u_null| moved.between(&self.w_factor, u_null)),
        }
    }

    /// Compute the moving-nullspace correction: 2 tr(Σ₊⁻² L_i L_j^T)
    /// where L_i = U₊^T S_{τ_i} U₀.
    ///
    /// This correction is needed when design-moving parameters can rotate
    /// the nullspace of S. For ρ-only parameters (which just scale fixed S_k),
    /// the nullspace is fixed and this correction is zero.
    ///
    /// Takes the W^T S_{τ_i} U₀ matrices of [`ReducedMotion`] rather than the full L_i.
    fn moving_nullspace_correction(
        &self,
        wt_si_u0: &Array2<f64>,
        wt_sj_u0: &Array2<f64>,
    ) -> f64 {
        // tr(Σ₊⁻² L_i L_j^T) where L_i = diag(√σ) · wt_si_u0.
        // = Σ_r σ_r^{-2} Σ_m L_i[r,m] L_j[r,m]
        // = Σ_r σ_r^{-2} σ_r Σ_m wt_si_u0[r,m] wt_sj_u0[r,m]
        // = Σ_r σ_r^{-1} Σ_m wt_si_u0[r,m] wt_sj_u0[r,m]
        // = Σ_r √(inv_evals_sq[r]) · (wt_si_u0 row r) · (wt_sj_u0 row r)
        let mut total = 0.0_f64;
        for r in 0..self.rank {
            let sigma_inv = self.inv_evals_sq[r].sqrt(); // σ_r^{-1}
            let mut row_dot = 0.0_f64;
            let nullity = wt_si_u0.ncols();
            for m in 0..nullity {
                row_dot += wt_si_u0[[r, m]] * wt_sj_u0[[r, m]];
            }
            total += sigma_inv * row_dot;
        }
        2.0 * total
    }

    // ── ρ-parameter derivatives ────────────────────────────────────────────

    /// Compute first and second derivatives of log|S|₊ w.r.t. ρ.
    ///
    /// For S(ρ) = Σ_k λ_k S_k with λ_k = e^{ρ_k}:
    /// - ∂_ρk L = λ_k tr(S⁺ S_k)
    /// - ∂²_ρk ρl L = δ_{kl} ∂_ρk L − λ_k λ_l tr(S⁺ S_k S⁺ S_l)
    ///
    /// The S_k must be the UNSCALED penalty component matrices (before λ multiplication).
    pub fn rho_derivatives(
        &self,
        s_k_matrices: &[Array2<f64>],
        lambdas: &[f64],
    ) -> Result<(Array1<f64>, Array2<f64>), String> {
        let k = s_k_matrices.len();
        if k == 0 || self.rank == 0 {
            return Ok((Array1::zeros(k), Array2::zeros((k, k))));
        }

        // Reduced representations: Y_k = W^T S_k W (unscaled), formed as the
        // GRAM of `M_k = R_k W` with `R_kᵀR_k = S_k` rather than by contracting
        // `S_k` itself. See `reduced_from_root`.
        // These K projections are independent and dominate derivative time for
        // large bases, so evaluate them in parallel outside existing rayon jobs.
        let project = |s: &Array2<f64>| -> Result<Vec<ReducedPenalty>, String> {
            let root = psd_component_root(s.view())?;
            Ok(vec![ReducedPenalty::over_all_columns(Self::reduced_from_root(
                &root.dot(&self.w_factor),
            ))])
        };
        let y_k: Result<Vec<Vec<ReducedPenalty>>, String> = if !gam_runtime::parallel::at_top_level() {
            s_k_matrices.iter().map(project).collect()
        } else {
            gam_runtime::parallel::fan_out(|| s_k_matrices.par_iter().map(project).collect())
        };
        Ok(Self::rho_derivatives_from_reduced(&y_k?, lambdas))
    }

    /// `log|S|₊` with its derivatives in the log strengths of the penalties it was built from.
    pub fn log_strength_derivatives(
        &self,
        penalties: &[CanonicalPenalty],
        lambdas: &[f64],
    ) -> super::reml_outer_engine::PenaltyLogdetDerivs {
        let (first, second) = self.rho_derivatives_from_penalties(penalties, lambdas);
        super::reml_outer_engine::PenaltyLogdetDerivs {
            value: self.value,
            value_error: self.value_error,
            first,
            second: Some(second),
        }
    }

    /// Block-local variant of `rho_derivatives()` that consumes canonical
    /// penalties directly without materializing global `p x p` penalty matrices.
    pub(crate) fn rho_derivatives_from_penalties(
        &self,
        penalties: &[CanonicalPenalty],
        lambdas: &[f64],
    ) -> (Array1<f64>, Array2<f64>) {
        let k = penalties.len();
        if k == 0 || self.rank == 0 {
            return (Array1::zeros(k), Array2::zeros((k, k)));
        }

        // `CanonicalPenalty::root` IS the `rank_k × block_dim` factor with
        // `S_k = rootᵀroot`, so the numerically stable Gram form of the reduced
        // projection (`reduced_from_root`, #2644) costs nothing extra here — it
        // replaces one `block × block` multiply with one `rank_k × block` one.
        let project = |penalty: &CanonicalPenalty| -> Vec<ReducedPenalty> {
            if self.block_spans.is_empty() {
                let w_block = self.w_factor.slice(s![penalty.col_range.clone(), ..]);
                let y = Self::reduced_from_root(&penalty.root.dot(&w_block));
                return vec![ReducedPenalty::over_all_columns(y)];
            }
            let spans = self.block_spans.iter().enumerate();
            spans.filter_map(|(index, span)| self.reduced_on_span(penalty, index, span)).collect()
        };

        let y_k: Vec<Vec<ReducedPenalty>> = if !gam_runtime::parallel::at_top_level() {
            penalties.iter().map(project).collect()
        } else {
            gam_runtime::parallel::fan_out(|| penalties.par_iter().map(project).collect())
        };

        Self::rho_derivatives_from_reduced(&y_k, lambdas)
    }

    /// `Y_k` on the W columns of one block, `None` where the penalty doesn't act on it.
    fn reduced_on_span(
        &self,
        penalty: &CanonicalPenalty,
        index: usize,
        span: &PenaltyBlockSpan,
    ) -> Option<ReducedPenalty> {
        let part = penalty.on_columns(&span.columns)?;
        let y = match &span.diagonal_rows {
            Some(rows) if gam_terms::construction::is_diagonal(part.local.view()) => {
                // `wᵀS w` for a W column with one nonzero `w` at row `g`
                // is `S[g,g]·w²`, exactly the Gram of the root's column.
                let entry = |(j, &row): (usize, &usize)| {
                    if !part.place.contains(&row) {
                        return 0.0;
                    }
                    let own = row - part.place.start;
                    let w = self.w_factor[[span.columns[row], span.rank_start + j]];
                    part.local[[own, own]] * w * w
                };
                ReducedY::Diagonal(rows.iter().enumerate().map(entry).collect())
            }
            _ => {
                let w_block = self
                    .w_factor
                    .slice(s![.., span.rank_start..span.rank_end])
                    .select(Axis(0), &span.columns[part.place.clone()]);
                ReducedY::Dense(Self::reduced_from_root(&part.root.dot(&w_block)))
            }
        };
        Some(ReducedPenalty { span: Some(index), rank_offset: span.rank_start, y })
    }

    /// `∂_ρk L = λ_k tr(Y_k)` and `∂²_ρk ρl L = δ_kl ∂_ρk L − λ_k λ_l tr(Y_k Y_l)`, each `Y_k` a sum
    /// over the blocks that penalty `k` acts on.
    fn rho_derivatives_from_reduced(
        y_k: &[Vec<ReducedPenalty>],
        lambdas: &[f64],
    ) -> (Array1<f64>, Array2<f64>) {
        let k = y_k.len();
        let trace = |reduced: &ReducedPenalty| match &reduced.y {
            ReducedY::Dense(y) => y.diag().sum(),
            ReducedY::Diagonal(y) => y.sum(),
        };
        let det1 = Array1::from_shape_fn(k, |idx| {
            lambdas[idx] * y_k[idx].iter().map(trace).sum::<f64>()
        });

        // tr(Y_a Y_b) over W columns both projections share.
        let trace_pair = |a: &ReducedPenalty, b: &ReducedPenalty| -> f64 {
            match (&a.y, &b.y) {
                (ReducedY::Dense(ya), ReducedY::Dense(yb)) => trace_product(ya, yb),
                (ReducedY::Diagonal(da), ReducedY::Diagonal(db)) => da.dot(db),
                (ReducedY::Diagonal(d), ReducedY::Dense(y))
                | (ReducedY::Dense(y), ReducedY::Diagonal(d)) => {
                    let (diag_offset, dense_offset) = match (&a.y, &b.y) {
                        (ReducedY::Diagonal(_), _) => (a.rank_offset, b.rank_offset),
                        _ => (b.rank_offset, a.rank_offset),
                    };
                    let shift = diag_offset - dense_offset;
                    d.iter()
                        .enumerate()
                        .map(|(j, &value)| value * y[[shift + j, shift + j]])
                        .sum()
                }
            }
        };
        let pair_value = |ki: usize, li: usize| -> (usize, usize, f64) {
            let mut tr_ab = 0.0;
            for a in &y_k[ki] {
                for b in &y_k[li] {
                    if a.span.is_none() || b.span.is_none() || a.span == b.span {
                        tr_ab += trace_pair(a, b);
                    }
                }
            }
            let mut val = -lambdas[ki] * lambdas[li] * tr_ab;
            if ki == li {
                val += det1[ki];
            }
            (ki, li, val)
        };
        let pairs = (0..k).flat_map(|ki| (0..=ki).map(move |li| (ki, li)));
        let pair_vals: Vec<(usize, usize, f64)> = if !gam_runtime::parallel::at_top_level() {
            pairs.map(|(ki, li)| pair_value(ki, li)).collect()
        } else {
            gam_runtime::parallel::fan_out(|| {
                pairs.par_bridge().map(|(ki, li)| pair_value(ki, li)).collect()
            })
        };
        let mut det2 = Array2::<f64>::zeros((k, k));
        for (ki, li, val) in pair_vals {
            det2[[ki, li]] = val;
            det2[[li, ki]] = val;
        }

        (det1, det2)
    }

    // ── τ/ψ-parameter derivatives (design-moving) ─────────────────────────

    /// `tr(S⁺S')`, the derivative of `log|S|₊` along a coordinate of the length scale. For a
    /// second derivative of `S` it is the linear part of [`Self::tau_hessian_component`].
    pub fn tau_gradient_component(&self, moved: &super::PenaltyMotion) -> f64 {
        // `W` with `WWᵀ = S⁺` is large where `S` is small.
        if self.rank == 0 { 0.0 } else { moved.trace_within(&self.w_factor) }
    }

    /// The second derivative of `log|S|₊` along two coordinates of the length scale,
    ///
    /// ```text
    /// tr(S⁺ S_ij) − tr(S⁺ S_i S⁺ S_j) + 2 tr(Σ₊⁻² L_i L_jᵀ)
    /// ```
    ///
    /// where `L_i = U₊ᵀ S_i U₀` leaks into the null eigenspace. `second` is `S_ij`, `None` where
    /// it is zero.
    pub fn tau_hessian_component(
        &self,
        i: &ReducedMotion,
        j: &ReducedMotion,
        second: Option<&super::PenaltyMotion>,
    ) -> f64 {
        let linear = second.map_or(0.0, |second| self.tau_gradient_component(second));
        // `tr(S⁺S_iS⁺S_j) = tr((WᵀS_iW)(WᵀS_jW))`, and both factors are symmetric.
        let quad = trace_product(&i.kept, &j.kept);
        let leaked = match (&i.leaked, &j.leaked) {
            (Some(i), Some(j)) => self.moving_nullspace_correction(i, j),
            _ => 0.0,
        };
        linear - quad + leaked
    }

    // ── Mixed ρ×τ derivatives ──────────────────────────────────────────────

    /// The second derivative of `log|S|₊` along the log strength of one penalty `S_k = RᵀR` and a
    /// coordinate of the length scale, `tr(S⁺ λ_kS_k') − λ_k tr(S⁺ S_k S⁺ S')`.
    ///
    /// `along` is `S'`, the derivative of the whole penalty, and `moved` is `λ_kS_k'`, `None` where
    /// the coordinate does not move this penalty.
    pub fn rho_tau_hessian_component(
        &self,
        penalty: &CanonicalPenalty,
        lambda_k: f64,
        along: &ReducedMotion,
        moved: Option<&super::PenaltyMotion>,
    ) -> f64 {
        if self.rank == 0 {
            return 0.0;
        }
        let root = penalty.root.dot(&self.w_factor.slice(s![penalty.col_range.clone(), ..]));
        let quad = (&root.dot(&along.kept) * &root).sum();
        moved.map_or(0.0, |moved| self.tau_gradient_component(moved)) - lambda_k * quad
    }
}

/// A derivative `S'` of the penalty along the length scale on the eigenspaces of `S`.
pub struct ReducedMotion {
    /// `WᵀS'W` for `WWᵀ = S⁺`.
    kept: Array2<f64>,
    /// `WᵀS'U₀`, where `S` has a null space.
    leaked: Option<Array2<f64>>,
}

impl ReducedMotion {
    /// `tr(S⁺S')`.
    pub fn trace(&self) -> f64 {
        self.kept.diag().sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::estimate::reml::{HyperPenaltyDerivative, PenaltyMotion};
    use ndarray::array;

    /// An orthogonal matrix without a zero: the reflection along `(√1, √2, …)`.
    fn reflection(p: usize) -> Array2<f64> {
        let along = Array1::from_shape_fn(p, |i| (1.0 + i as f64).sqrt());
        Array2::from_shape_fn((p, p), |(i, j)| {
            f64::from(u8::from(i == j)) - 2.0 * along[i] * along[j] / along.dot(&along)
        })
    }

    /// The matrix with this spectrum on the columns of `axes`, symmetric to the last bit.
    fn on_axes(axes: &Array2<f64>, spectrum: &[f64]) -> Array2<f64> {
        Array2::from_shape_fn(axes.dim(), |(i, j)| {
            let share = |(k, size): (usize, &f64)| size * (axes[[i, k]] * axes[[j, k]]);
            spectrum.iter().enumerate().map(share).sum::<f64>()
        })
    }

    /// Its root, a row for each positive value.
    fn root_on_axes(axes: &Array2<f64>, spectrum: &[f64]) -> Array2<f64> {
        let kept: Vec<usize> = (0..spectrum.len()).filter(|&k| spectrum[k] > 0.0).collect();
        Array2::from_shape_fn((kept.len(), axes.nrows()), |(row, i)| {
            spectrum[kept[row]].sqrt() * axes[[i, kept[row]]]
        })
    }

    /// `Σ_i ln t_i` over the axes with `t_i = Σ_k λ_kd_ki > 0`: how many there are, the sum, and its
    /// derivatives in the `ln λ_k`, for penalties with the spectra `d_k` on the same axes.
    fn exact(spectra: &[&[f64]], lambdas: &[f64]) -> (usize, f64, Array1<f64>, Array2<f64>) {
        let n = spectra.len();
        let total = |i: usize| (0..n).map(|k| lambdas[k] * spectra[k][i]).sum::<f64>();
        let kept: Vec<usize> = (0..spectra[0].len()).filter(|&i| total(i) > 0.0).collect();
        let share = |k: usize, i: usize| lambdas[k] * spectra[k][i] / total(i);
        let first: Array1<f64> =
            Array1::from_shape_fn(n, |k| kept.iter().map(|&i| share(k, i)).sum::<f64>());
        let second = Array2::from_shape_fn((n, n), |(k, l)| {
            let own = if k == l { first[k] } else { 0.0 };
            own - kept.iter().map(|&i| share(k, i) * share(l, i)).sum::<f64>()
        });
        (kept.len(), kept.iter().map(|&i| total(i).ln()).sum(), first, second)
    }

    /// `log|S|₊` counts the directions that a penalty with a positive λ acts on, whatever their
    /// sizes, and is their sum of logarithms to within its stated error. Its slopes are exact as
    /// well. Read off the assembled matrix, small directions beside large ones were
    ///
    /// - left out, by a threshold on the unweighted (#2454) or on the weighted sum (#1266);
    /// - negative, which ended the fit, at a ratio of 1e26;
    /// - wrong by 1e-2 at a ratio of 1.4e14, above all that a line search has to see, and the slope
    ///   by 8e-3 (#2644). A diagonal matrix does not show this one, a dense one does. Read off the
    ///   singular values of the roots alone, the slope was still wrong by 3e-8 at 1e16.
    #[test]
    fn every_penalized_direction_counts_with_its_own_size() {
        let sizes = [&[1e6, 0.0, 0.0][..], &[0.0, 1e-9, 0.0], &[0.0, 0.0, 1.0]];
        let bend = [&[1.0, 0.7, 0.44, 0.0, 0.0, 0.0][..], &[0.0, 0.0, 0.0, 1.0, 0.9, 0.55]];
        let ridged = [&[1.0, 1.0, 1.0, 1.0, 0.0, 0.0][..], &[1.0; 6]];
        let shared = [&[4.0, 1.0, 0.0][..], &[5.0, 0.0, 0.0]];
        let apart = [&[4.0, 0.0, 0.0][..], &[0.0, 9.0, 0.0]];
        for (spectra, lambdas, dense) in [
            (&[&[1.0][..]][..], &[1.5_f64.exp()][..], false),
            (&shared[..], &[2.0, 3.0][..], true),
            (&shared[..], &[0.0, 3.0][..], true),
            (&apart[..], &[2.0, 0.0][..], true),
            (&sizes[..], &[1.0, 1.0, 1.0][..], false),
            (&sizes[..], &[1e8, 1e-6, 1.0][..], false),
            (&sizes[..], &[1e-6, 1e8, 1e-3][..], false),
            (&ridged[..], &[1e13, 1e-13][..], false),
            (&ridged[..], &[1e-14, 1e12][..], false),
            (&ridged[..], &[1e10, 1e-18][..], false),
            (&ridged[..], &[3.0, 0.2][..], true),
            (&bend[..], &[3.388e12, 2.48e-2][..], true),
            (&bend[..], &[1e13, 1e-3][..], true),
            (&bend[..], &[1e-4, 5e11][..], true),
        ] {
            let p = spectra[0].len();
            let (rank, value, first, second) = exact(spectra, lambdas);
            let plain = Array2::<f64>::eye(p);
            for axes in std::iter::once(plain).chain(dense.then(|| reflection(p))) {
                let matrices: Vec<_> = spectra.iter().map(|own| on_axes(&axes, own)).collect();
                let penalties: Vec<_> = spectra
                    .iter()
                    .map(|own| CanonicalPenalty::from_dense_root(root_on_axes(&axes, own), p))
                    .collect();
                let from_matrices = PenaltyPseudologdet::from_components(&matrices, lambdas)
                    .expect("a sum of penalties");
                let from_roots = PenaltyPseudologdet::from_penalties(&penalties, lambdas, p)
                    .expect("a sum of penalties");
                for (found, slopes) in [
                    (&from_matrices, from_matrices.rho_derivatives(&matrices, lambdas).unwrap()),
                    (&from_roots, from_roots.rho_derivatives_from_penalties(&penalties, lambdas)),
                ] {
                    assert_eq!(found.rank(), rank, "{spectra:?} at {lambdas:?}");
                    let error = (found.value() - value).abs();
                    assert!(
                        error <= found.value_error() + 1e-12 * (1.0 + value.abs()),
                        "{spectra:?} at {lambdas:?}: {} against {value}",
                        found.value()
                    );
                    assert!(found.value_error() < 1e-10, "{}", found.value_error());
                    let near = |found: f64, wanted: f64| (found - wanted).abs() < 1e-10;
                    assert!(
                        slopes.0.iter().zip(&first).all(|(&a, &b)| near(a, b))
                            && slopes.1.iter().zip(&second).all(|(&a, &b)| near(a, b)),
                        "{spectra:?} at {lambdas:?}: {slopes:?}"
                    );
                }
            }
        }
    }

    /// `|λ₁rrᵀ + λ₂diag(1, 2)| = 3λ₁λ₂ + 2λ₂²` for `r = (1, 1)`: penalties without common axes.
    #[test]
    fn the_slopes_of_penalties_that_do_not_commute_are_exact() {
        let penalties = [array![[1.0, 1.0], [1.0, 1.0]], array![[1.0, 0.0], [0.0, 2.0]]];
        let lambdas = [0.8_f64, 1.9];
        let (one, two) = (3.0 * lambdas[0], 2.0 * lambdas[1]);
        let found = PenaltyPseudologdet::from_components(&penalties, &lambdas).unwrap();
        let (first, second) = found.rho_derivatives(&penalties, &lambdas).unwrap();
        let (share, bend) = (one / (one + two), one * two / (one + two).powi(2));
        for (found, wanted) in [
            (found.value(), (lambdas[1] * (one + two)).ln()),
            (first[0], share),
            (first[1], 2.0 - share),
            (second[[0, 0]], bend),
            (second[[0, 1]], -bend),
            (second[[1, 1]], bend),
        ] {
            assert!((found - wanted).abs() < 1e-12, "{found} against {wanted}");
        }
    }

    /// Penalties on separate coefficients are decomposed separately, a diagonal block without any
    /// decomposition at all, which a random effect of thousands of levels needs. `W` and `U₀` then
    /// split the whole space: `WᵀSW = I`, `U₀` is orthonormal and `S` is zero on it.
    #[test]
    fn blocks_are_decomposed_apart_and_split_the_whole_space() {
        let difference = array![[1.0, -1.0, 0.0], [0.0, 1.0, -1.0]];
        let on = |spectrum: [f64; 4]| root_on_axes(&Array2::eye(4), &spectrum);
        let penalties = [
            CanonicalPenalty::from_root_on(on([2.0, 0.5, 3.0, 0.0]), 0..4, 8),
            CanonicalPenalty::from_root_on(on([0.0, 1.5, 0.0, 0.0]), 0..4, 8),
            CanonicalPenalty::from_root_on(difference, 4..7, 8),
        ];
        let lambdas = [0.8, 3.1, 1.9];
        let spectra = [
            &[2.0, 0.5, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0][..],
            &[0.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            &[0.0, 0.0, 0.0, 0.0, 3.0, 1.0, 0.0, 0.0],
        ];
        let (rank, value, first, second) = exact(&spectra, &lambdas);
        let found = PenaltyPseudologdet::from_penalties(&penalties, &lambdas, 8).unwrap();
        let diagonal: Vec<_> =
            found.block_spans.iter().map(|span| span.diagonal_rows.is_some()).collect();
        assert_eq!((found.rank(), diagonal), (rank, vec![true, false]));

        let near = |found: &Array2<f64>, wanted: &Array2<f64>| {
            found.dim() == wanted.dim()
                && found.iter().zip(wanted).all(|(a, b)| (a - b).abs() < 1e-12)
        };
        let slopes = found.rho_derivatives_from_penalties(&penalties, &lambdas);
        assert!((found.value() - value).abs() < 1e-12);
        assert!(slopes.0.iter().zip(&first).all(|(a, b)| (a - b).abs() < 1e-12));
        assert!(near(&slopes.1, &second), "{} against {second}", slopes.1);

        let mut sum = Array2::<f64>::zeros((8, 8));
        for (penalty, &lambda) in penalties.iter().zip(&lambdas) {
            penalty.accumulate_weighted(&mut sum, lambda);
        }
        let (w, free) = (&found.w_factor, found.u_null.as_ref().expect("three free directions"));
        assert!(near(&w.t().dot(&sum).dot(w), &Array2::eye(5)));
        assert!(near(&free.t().dot(free), &Array2::eye(3)));
        assert!(near(&sum.dot(free), &Array2::zeros((8, 3))));
        let lengths = w.columns().into_iter().map(|column| column.dot(&column).powi(2));
        assert!(lengths.zip(&found.inv_evals_sq).all(|(a, b)| (a - b).abs() < 1e-12));
    }

    /// A mode the structural rank counts must reach the stacked root. The two read different
    /// bands, `p·ε` and `100·p·ε`, and a mode between them came back as an exact zero, which
    /// ended the fit.
    #[test]
    fn a_counted_mode_keeps_its_eigenvalue() {
        let (weak, lambda) = (3e-14_f64, 2.0_f64);
        let spectrum = [0.0, weak, 1.0, 1.0, 1.0, 1.0];
        let expected = 5.0 * lambda.ln() + weak.ln();
        // The dense matrix holds the weak eigenvalue only to its own rounding, some percent.
        for (axes, tolerance) in [(reflection(6), 0.1), (Array2::eye(6), 1e-12)] {
            let penalty = [on_axes(&axes, &spectrum)];
            let found = PenaltyPseudologdet::from_components(&penalty, &[lambda])
                .expect("a counted mode is a positive mode");
            assert_eq!(found.rank(), 5);
            let value = found.value();
            assert!((value - expected).abs() <= tolerance, "{value} against {expected}");
        }
    }

    /// A component's range can tilt by its eigensystem's rounding. `log|S|₊` sees that only where
    /// `S⁺ = WWᵀ` couples the range, here the first two axes, with the rest.
    #[test]
    fn the_tilt_of_a_components_range_counts_only_where_another_component_couples_it() {
        let root = array![[1.0, 0.0, 0.0], [0.0, 1.0e-3, 0.0]];
        let spectrum_alone = 3.0 * f64::EPSILON * (1.0 + 1.0e6);
        let apart = Array2::from_diag(&array![1.0e-6, 1.0e-3, 1.0]);
        let error = own_root_error(root.view(), 1.0e12, &apart, 0..3);
        assert!((error / spectrum_alone - 1.0).abs() < 1.0e-12, "{error:.3e}");
        let coupled = array![[1.0e-6, 0.0, 0.0], [0.0, 1.0e-3, 1.0], [0.0, 0.0, 1.0]];
        let tilt = 2.0 * 1.0e12 * 3.0 * f64::EPSILON;
        let error = own_root_error(root.view(), 1.0e12, &coupled, 0..3);
        assert!((error / (spectrum_alone + tilt) - 1.0).abs() < 1.0e-12, "{error:.3e}");
    }

    /// A penalty known by its root is priced from that root. This one has a mode at
    /// `σ²/σ²_max ≈ 1e-13`: its square keeps that mode to three digits, the root to nine.
    /// `R` is triangular, so `log|λRᵀR| = 3·log λ + 2·log(1e-6)` exactly.
    #[test]
    fn a_penalty_is_priced_from_its_own_root_and_not_from_its_square() {
        let root = array![[1.0, 1.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0e-6]];
        let penalty = [CanonicalPenalty::from_dense_root(root, 3)];
        for lambda in [1.0e-5_f64, 1.0, 3.0e4] {
            let found = PenaltyPseudologdet::from_penalties(&penalty, &[lambda], 3)
                .expect("a penalty of full rank");
            assert_eq!(found.rank(), 3);
            let exact = 3.0 * lambda.ln() + 2.0 * 1.0e-6_f64.ln();
            let error = (found.value() - exact).abs();
            assert!(error <= found.value_error(), "{} at {lambda}, not {exact}", found.value());
            assert!(found.value_error() < 1.0e-7, "{}", found.value_error());
        }
    }

    // ── along a coordinate that moves the penalty itself ─────────────────────

    fn motion(derivative: impl Into<gam_terms::basis::PenaltyPsiDerivative>) -> PenaltyMotion {
        let derivative = derivative.into();
        let p = derivative.matrix.nrows();
        let part = HyperPenaltyDerivative::from_embedded(derivative, 0..p, p);
        PenaltyMotion::new([(1.0, part)], p).expect("one square derivative")
    }

    /// `|S| = 2τ + 1.75` for `S = [[1 + τ, ½], [½, 2]]`, and a penalty of rank two in three
    /// dimensions whose plane turns: nothing that it prices changes, though its null space moves.
    #[test]
    fn the_derivatives_along_a_moving_penalty_are_exact() {
        let determinant = 2.0 * 0.3 + 1.75;
        let grown = array![[1.3, 0.5], [0.5, 2.0]];
        let growth = array![[1.0, 0.0], [0.0, 0.0]];

        let (sin, cos) = 0.5_f64.sin_cos();
        let turn = array![[cos, 0.0, -sin], [0.0, 1.0, 0.0], [sin, 0.0, cos]];
        let turned = array![[-sin, 0.0, -cos], [0.0, 0.0, 0.0], [cos, 0.0, -sin]];
        let turned_twice = array![[-cos, 0.0, sin], [0.0, 0.0, 0.0], [-sin, 0.0, -cos]];
        let spectrum = [3.0, 1.0, 0.0];
        let between = |a: &Array2<f64>, b: &Array2<f64>| {
            a.dot(&Array2::from_diag(&Array1::from(spectrum.to_vec()))).dot(&b.t())
        };
        let first = between(&turned, &turn) + between(&turn, &turned);
        let second = between(&turned_twice, &turn)
            + 2.0 * between(&turned, &turned)
            + between(&turn, &turned_twice);
        let plane = CanonicalPenalty::from_dense_root(root_on_axes(&turn, &spectrum), 3);

        for (found, first, second, slope, bend) in [
            (
                PenaltyPseudologdet::from_components(&[grown], &[1.0]),
                growth,
                Array2::zeros((2, 2)),
                2.0 / determinant,
                -4.0 / (determinant * determinant),
            ),
            (
                PenaltyPseudologdet::from_components(&[on_axes(&turn, &spectrum)], &[1.0]),
                first.clone(),
                second.clone(),
                0.0,
                0.0,
            ),
            (PenaltyPseudologdet::from_penalties(&[plane], &[1.0], 3), first, second, 0.0, 0.0),
        ] {
            let found = found.expect("a penalty");
            assert_eq!(found.rank(), 2);
            let (first, second) = (motion(first), motion(second));
            let along = found.reduced_motion(&first);
            let measured = found.tau_gradient_component(&first);
            assert!((measured - slope).abs() < 1e-12, "slope {measured}, not {slope}");
            let measured = found.tau_hessian_component(&along, &along, Some(&second));
            assert!((measured - bend).abs() < 1e-12, "second derivative {measured}, not {bend}");
        }
    }

    /// `A = diag(e^ψ, 1e-6·e^{3ψ})·Q` and `S = AᵀA`, so `log|S|` is `8ψ` and a constant: its slope
    /// is 8 and its second derivatives are zero, also with the log strength. The terms of each are
    /// about 40. One direction has 1e-12 of the other's penalty, and the rounding of the matrices
    /// `S'` and `S''` counts 1e12 times there.
    #[test]
    fn the_derivatives_along_a_length_scale_read_the_penaltys_factors() {
        let turn = array![[0.6, 0.8], [-0.8, 0.6]];
        let side = |order: i32| {
            let weak = 1e-6 * 3.0_f64.powi(order);
            Arc::new(array![[1.0, 0.0], [0.0, weak]].dot(&turn))
        };
        let (factor, slope, bend) = (side(0), side(1), side(2));
        let penalty = CanonicalPenalty::from_dense_root(factor.as_ref().clone(), 2);
        let pld =
            PenaltyPseudologdet::from_penalties(std::slice::from_ref(&penalty), &[1.0], 2).unwrap();
        assert_eq!(pld.rank(), 2);

        type Side = Arc<Array2<f64>>;
        let derivative = |factors: Vec<(Side, Side)>| {
            let matrix = factors.iter().fold(Array2::<f64>::zeros((2, 2)), |sum, (p, q)| {
                let half: Array2<f64> = p.t().dot(&**q);
                sum + &half + &half.t()
            });
            motion(gam_terms::basis::PenaltyPsiDerivative { matrix, factors })
        };
        let first = derivative(vec![(factor.clone(), slope.clone())]);
        let second = derivative(vec![(factor, bend), (slope.clone(), slope)]);
        let along = pld.reduced_motion(&first);
        for (name, found, exact) in [
            ("slope", pld.tau_gradient_component(&first), 8.0),
            ("trace of the reduced slope", along.trace(), 8.0),
            ("second derivative", pld.tau_hessian_component(&along, &along, Some(&second)), 0.0),
            (
                "derivative along the length and the strength",
                pld.rho_tau_hessian_component(&penalty, 1.0, &along, Some(&first)),
                0.0,
            ),
        ] {
            assert!((found - exact).abs() < 1e-8, "the {name} of log|S| is {found}, not {exact}");
        }
    }

    // ── many blocks, many λ ──────────────────────────────────────────────────

    /// The curves of the levels of `bs="fs"` share their penalties, but none couples two of them:
    /// each is a block of its own, and value and derivatives are the sums over the curves. The
    /// second list numbers the coefficients of all curves in turn, so that no curve has adjacent
    /// columns.
    #[test]
    fn the_curves_of_a_group_smooth_are_blocks_of_their_own() {
        let (levels, q) = (7, 5);
        let p_total = 1 + levels * q;
        let spectra = [
            &[3.0, 1.0, 0.5, 0.0, 0.0][..],
            &[0.0, 0.0, 0.0, 2.0, 0.0],
            &[0.0, 0.0, 0.0, 0.0, 0.7],
        ];
        let roots = spectra.map(|own| root_on_axes(&reflection(q), own));
        let place = |by_level: bool, level: usize, own: usize| {
            if by_level { level * q + own } else { own * levels + level }
        };
        for lambdas in [[1.0, 1.0, 1.0], [2e9, 3e-7, 0.4], [1e-8, 5e6, 1e3]] {
            let (rank, value, first, second) = exact(&spectra, &lambdas);
            assert_eq!(rank, q);
            for by_level in [true, false] {
                let penalties = roots.each_ref().map(|own| {
                    let rank = own.nrows();
                    let mut root = Array2::<f64>::zeros((levels * rank, levels * q));
                    for ((row, column), &value) in own.indexed_iter() {
                        for level in 0..levels {
                            root[[level * rank + row, place(by_level, level, column)]] = value;
                        }
                    }
                    CanonicalPenalty::from_root_on(root, 1..p_total, p_total)
                });
                let all =
                    PenaltyPseudologdet::from_penalties(&penalties, &lambdas, p_total).unwrap();
                assert_eq!((all.block_spans.len(), all.rank), (levels, levels * q));
                assert_eq!(all.u_null.as_ref().map(Array2::ncols), Some(1));
                let error = (all.value - levels as f64 * value).abs();
                assert!(error <= all.value_error + 1e-11, "{error:.1e}");
                let near = |all: f64, one: f64| {
                    let sum = levels as f64 * one;
                    assert!((all - sum).abs() < 1e-9 * (1.0 + sum.abs()), "{all}, not {sum}");
                };
                let slopes = all.rho_derivatives_from_penalties(&penalties, &lambdas);
                slopes.0.iter().zip(&first).for_each(|(&all, &one)| near(all, one));
                slopes.1.iter().zip(&second).for_each(|(&all, &one)| near(all, one));
                // Through the roots: the assembled sum has no digit left of a direction whose
                // strength is 1e-16 of the largest.
                let mut kept = Array2::<f64>::zeros((all.rank, all.rank));
                for (penalty, &lambda) in penalties.iter().zip(&lambdas) {
                    let on_kept = penalty.full_width_root().dot(&all.w_factor);
                    kept.scaled_add(lambda, &on_kept.t().dot(&on_kept));
                }
                for ((row, column), &value) in kept.indexed_iter() {
                    let exact = f64::from(u8::from(row == column));
                    assert!((value - exact).abs() < 1e-5, "WᵀSW[{row}, {column}] = {value}");
                }
            }
        }
    }

    /// The kept ranks serve every λ with the numbers of a fresh decomposition, and are taken once
    /// for each set of penalties with a positive λ.
    #[test]
    fn kept_ranks_give_the_same_numbers_and_are_taken_once() {
        let on = |spectrum: &[f64], columns: Range<usize>, p: usize| {
            let root = root_on_axes(&reflection(columns.len()), spectrum);
            CanonicalPenalty::from_root_on(root, columns, p)
        };
        // Two penalties on the same columns, one on others and two free columns; then two that
        // share only some of their columns.
        for (list, p) in [
            (
                vec![
                    on(&[3.0, 1.0, 0.5, 0.0], 0..4, 9),
                    on(&[0.0, 2.0, 0.0, 1.0], 0..4, 9),
                    on(&[4.0, 0.25, 0.0], 5..8, 9),
                ],
                9,
            ),
            (vec![on(&[3.0, 1.0, 0.5, 0.0], 0..4, 6), on(&[0.0, 2.0, 0.7, 1.0], 2..6, 6)], 6),
        ] {
            let spectra = PenaltyUnitSpectra::new(Arc::new(list.clone()));
            for lambdas in [[1.0, 1.0, 1.0], [1e-6, 3e5, 0.2], [0.0, 2.5, 7.0], [1e5, 1e-5, 1.0]] {
                let lambdas = &lambdas[..list.len()];
                let kept = PenaltyPseudologdet::from_penalty_spectra(&spectra, lambdas, p).unwrap();
                let fresh = PenaltyPseudologdet::from_penalties(&list, lambdas, p).unwrap();
                assert_eq!((kept.rank, kept.value), (fresh.rank, fresh.value));
                assert_eq!((kept.w_factor, kept.u_null), (fresh.w_factor, fresh.u_null));
                assert_eq!(kept.inv_evals_sq, fresh.inv_evals_sq);
            }
            let taken = spectra.sets.lock().unwrap().len();
            assert_eq!(taken, 2, "all penalties, and all but the first");
        }
    }
}
