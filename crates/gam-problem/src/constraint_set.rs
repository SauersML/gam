//! The inequality constraints `Aβ ≥ b` a solver works with, dense or factored, and the one metric
//! in which feasibility is measured.
//!
//! [`LinearInequalityConstraints`] stores every row, which is fine for the small monotone blocks (a
//! `p × p` identity cone). A Khatri-Rao tensor block is different. The conditional transformation
//! `h(y|x) = Σ_k α_k(x) v_k(y)` is monotone when `α_k(x_i) ≥ 0` for every observation `i` and every
//! shape column `k`: `n · p_shape` rows over `p_resp · p_cov` coefficients, gigabytes when dense
//! (#2306). Every operation of an active-set method factors through the covariate design `Ψ`
//! (`n × p_cov`):
//!
//! * the constraint values are the columns of `Γ = Ψ Aᵀ`;
//! * a single row is `(e_k ⊗ ψ_i)ᵀ`, formed densely only for the small active set;
//! * the row norms are `‖ψ_i‖`, shared by every shape column.
//!
//! Every slack and violation is measured on rows scaled to unit norm, whatever the carrier, so
//! tolerances are distances in coefficient space.

use crate::linear_constraints::LinearInequalityConstraints;
use ndarray::{Array1, Array2, ArrayView1};
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use std::sync::Arc;

/// How far outside a constraint a coefficient vector may lie and still count as feasible, as a
/// distance in the unit-row metric: `β` is feasible for a [`ConstraintSet`] exactly when
///
/// ```text
/// max_r  (b_r − a_r·β) / ‖a_r‖  ≤  PRIMAL_FEASIBILITY_TOL
/// ```
///
/// over the non-vacuous rows, the quantity [`ConstraintSet::max_scaled_violation`] returns. The
/// active-set solver certifies its iterate against it, entry gates admit against it, and
/// [`LinearInequalityConstraints::max_contract_feasible_step`] sizes steps against it.
///
/// A check on the raw rows must scale this value by the row norm. Demanding more than this rejects
/// valid boundary solutions (#2719: a step rule that asked for exact feasibility refused 314 steps
/// that violated nothing at this tolerance).
pub const PRIMAL_FEASIBILITY_TOL: f64 = 1e-8;

/// Where one sweep reads a row's norm and right-hand side.
///
/// [`ConstraintSet::row_norm`] and [`ConstraintSet::bound`] find the carrier, slot and index again
/// on every call and return a `Result`. Over the 1.6 M rows of a large CTN cone that costs more
/// than the products being scaled (#979), so the factored cone is read from slices.
enum RowMetrics<'a> {
    /// The factored cone: `norms[row % tile]`, and `bounds[row]`, or `0` when the cone is
    /// homogeneous.
    Tiled {
        norms: &'a [f64],
        tile: usize,
        bounds: Option<&'a [f64]>,
    },
    /// Any other carrier, through its accessors.
    Carrier(&'a ConstraintSet),
}

impl RowMetrics<'_> {
    #[inline]
    fn read(&self, row: usize) -> Result<(f64, f64), String> {
        match self {
            RowMetrics::Tiled {
                norms,
                tile,
                bounds,
            } => {
                let norm = norms[row % tile];
                let bound = bounds.map_or(0.0, |values| values[row]);
                Ok((norm, bound))
            }
            RowMetrics::Carrier(set) => Ok((set.row_norm(row)?, set.bound(row)?)),
        }
    }
}

/// Why a [`ConstraintSet::max_scaled_violation`] sweep stops at a row. The parallel sweep keeps the
/// smallest such row index, so the verdict does not depend on how the rows are split.
#[derive(Clone, Debug)]
enum SweepTerminal {
    /// The carrier refused to give the row's norm or bound; carries its reason.
    RowUnavailable(String),
    /// A non-finite norm, bound or value ([`feasibility_quantities_are_finite`]).
    Undecidable { norm: f64, bound: f64, value: f64 },
    /// `0ᵀβ ≥ b` with `b > 0`: unsatisfiable by any `β`.
    VacuousRowWithPositiveBound,
}

/// Running state of the sweep: the first terminal row in index order, and the largest scaled
/// violation with the smallest row that attains it.
struct ScaledViolationSweep {
    terminal: Option<(usize, SweepTerminal)>,
    worst: f64,
    worst_row: Option<usize>,
}

impl ScaledViolationSweep {
    fn none() -> Self {
        Self {
            terminal: None,
            worst: 0.0,
            worst_row: None,
        }
    }

    fn record_terminal(&mut self, row: usize, terminal: SweepTerminal) {
        let keep = match self.terminal {
            Some((seen, _)) => row < seen,
            None => true,
        };
        if keep {
            self.terminal = Some((row, terminal));
        }
    }

    fn record_violation(&mut self, row: usize, violation: f64) {
        // `>` keeps the smallest row on a tie within a chunk; `merge` does so across chunks.
        if violation > self.worst {
            self.worst = violation;
            self.worst_row = Some(row);
        }
    }

    fn merge(mut self, other: Self) -> Self {
        if let Some((row, terminal)) = other.terminal {
            self.record_terminal(row, terminal);
        }
        let take_other = match (other.worst > self.worst, other.worst == self.worst) {
            (true, _) => true,
            (false, true) => match (other.worst_row, self.worst_row) {
                (Some(candidate), Some(held)) => candidate < held,
                (Some(_), None) => true,
                _ => false,
            },
            _ => false,
        };
        if take_other {
            self.worst = other.worst;
            self.worst_row = other.worst_row;
        }
        self
    }

    fn verdict(self) -> Result<(f64, Option<usize>), String> {
        match self.terminal {
            Some((row, SweepTerminal::RowUnavailable(error))) => Err(format!(
                "ConstraintSet::max_scaled_violation: row {row} has no readable norm or \
                 bound: {error}"
            )),
            Some((
                row,
                SweepTerminal::Undecidable {
                    norm,
                    bound,
                    value,
                },
            )) => Err(format!(
                "ConstraintSet::max_scaled_violation: row {row} cannot be decided \
                 (row norm {norm:.3e}, bound {bound:.3e}, value {value:.3e}); \
                 feasibility of a non-finite iterate is undefined and every \
                 comparison in the sweep is false for NaN, so the row cannot \
                 be skipped (gam#2721)"
            )),
            Some((row, SweepTerminal::VacuousRowWithPositiveBound)) => {
                Ok((f64::INFINITY, Some(row)))
            }
            None => Ok((self.worst, self.worst_row)),
        }
    }
}

/// Whether a row can be decided by comparison at all: every quantity is finite. Test this before
/// every feasibility comparison, and refuse the row by name when it is false (#2721).
///
/// Every feasibility rule compares per-row quantities (`slack < −tol`, `drift ≥ 0`,
/// `violation > worst`), and every such comparison is false for `NaN`. A skipped `NaN` row would
/// leave the neutral answer: "nothing is violated", "take the whole step". An infinite drift or
/// value reads as "no objection" in the same way. The row norm belongs to the test, because the
/// `norm <= 0.0` check for vacuous rows does not catch a `NaN` norm. A vacuous row (`‖a‖ = 0`) is
/// finite and keeps its own treatment in each rule.
pub fn feasibility_quantities_are_finite(quantities: &[f64]) -> bool {
    quantities.iter().all(|q| q.is_finite())
}

/// The ratio test of [`LinearInequalityConstraints::max_contract_feasible_step`], which documents
/// the rule, over constraint values already evaluated, so that it needs no dense matrix.
///
/// `values[r]` is `a_r·β` and `directional[r]` is `a_r·δ`.
pub(crate) fn contract_feasible_step_over_rows<B, N>(
    values: &Array1<f64>,
    directional: &Array1<f64>,
    bound: B,
    row_norm: N,
) -> Result<ContractFeasibleStep, ContractFeasibleStepError>
where
    B: Fn(usize) -> Result<f64, String>,
    N: Fn(usize) -> Result<f64, String>,
{
    let tol = PRIMAL_FEASIBILITY_TOL;
    let mut limit = ContractFeasibleStep::UNLIMITED;
    for row in 0..values.len() {
        let norm = row_norm(row).map_err(ContractFeasibleStepError::Carrier)?;
        let bound = bound(row).map_err(ContractFeasibleStepError::Carrier)?;
        // Skipping an undecidable row would certify the whole step (#2721). It isn't an infeasible
        // iterate either, so it has its own variant.
        if !feasibility_quantities_are_finite(&[norm, bound, values[row], directional[row]]) {
            return Err(ContractFeasibleStepError::NonFinite {
                row,
                scaled_slack: (values[row] - bound) / norm,
                scaled_drift: directional[row] / norm,
            });
        }
        if !(norm.is_finite() && norm > 0.0) {
            // A vacuous row constrains nothing, unless its bound is positive: then the feasible set
            // is empty and no step fraction exists.
            if bound > 0.0 {
                return Err(ContractFeasibleStepError::InfeasibleIterate {
                    row,
                    scaled_slack: f64::NEG_INFINITY,
                });
            }
            continue;
        }
        let slack = (values[row] - bound) / norm;
        let drift = directional[row] / norm;
        if slack < -tol {
            return Err(ContractFeasibleStepError::InfeasibleIterate {
                row,
                scaled_slack: slack,
            });
        }
        if drift >= 0.0 {
            continue;
        }
        if slack + drift >= -tol {
            // The full step is feasible on this row.
            continue;
        }
        // `slack ≥ −tol` and `slack + drift < −tol` give `slack < −drift`, so
        // this ratio is strictly below 1 and non-negative.
        let fraction = (slack.max(0.0) / -drift).clamp(0.0, 1.0);
        if fraction < limit.fraction {
            limit = ContractFeasibleStep {
                fraction,
                blocking_row: Some(row),
            };
        }
    }
    Ok(limit)
}

/// The answer of [`LinearInequalityConstraints::max_contract_feasible_step`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContractFeasibleStep {
    /// Largest fraction in `[0, 1]` such that `β + fraction·δ` is feasible at
    /// [`PRIMAL_FEASIBILITY_TOL`]. `1.0` means no row limits the step.
    ///
    /// `0.0` is an ordinary answer: a row is active at `β` and `δ` points out of it by more than
    /// round-off, so no positive multiple of `δ` is admissible. The remedy is a projection onto the
    /// active face. Shrinking `δ` cannot help, because the ratio is invariant under `δ ↦ cδ` once
    /// its numerator is zero (#2719).
    pub fraction: f64,
    /// The row that limits `fraction`, if any.
    pub blocking_row: Option<usize>,
}

impl ContractFeasibleStep {
    /// The whole direction is admissible.
    pub(crate) const UNLIMITED: Self = Self {
        fraction: 1.0,
        blocking_row: None,
    };

}

/// A violated precondition of the ratio test. "No admissible step" is not an error; it is
/// [`ContractFeasibleStep::fraction`] `== 0.0`.
#[derive(Clone, Debug, PartialEq)]
pub enum ContractFeasibleStepError {
    /// The width of `beta` or `direction` differs from the constraints'.
    Dimension {
        beta: usize,
        direction: usize,
        expected: usize,
    },
    /// The current iterate violates a row by more than [`PRIMAL_FEASIBILITY_TOL`], so there is no
    /// feasible point to step from.
    InfeasibleIterate { row: usize, scaled_slack: f64 },
    /// A row norm, bound, `a·β` or `a·δ` is not finite, so the row cannot be decided
    /// ([`feasibility_quantities_are_finite`]). The slack and drift are as computed, so the
    /// offending one is visible.
    NonFinite {
        row: usize,
        scaled_slack: f64,
        scaled_drift: f64,
    },
    /// The carrier could not evaluate `Aβ`, `Aδ`, a norm or a bound.
    Carrier(String),
}

impl std::fmt::Display for ContractFeasibleStepError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ContractFeasibleStepError::Dimension {
                beta,
                direction,
                expected,
            } => write!(
                f,
                "constraint step dimension mismatch: beta={beta}, direction={direction}, constraints={expected}"
            ),
            ContractFeasibleStepError::InfeasibleIterate { row, scaled_slack } => write!(
                f,
                "current iterate violates constraint row {row}: scaled slack={scaled_slack:.3e} \
                 below the primal-feasibility contract {PRIMAL_FEASIBILITY_TOL:.3e}"
            ),
            ContractFeasibleStepError::NonFinite {
                row,
                scaled_slack,
                scaled_drift,
            } => write!(
                f,
                "constraint row {row} has a non-finite ratio test: scaled slack={scaled_slack:.3e}, \
                 scaled drift={scaled_drift:.3e}"
            ),
            ContractFeasibleStepError::Carrier(reason) => write!(f, "{reason}"),
        }
    }
}

/// The cone `(e_k ⊗ ψ_i)ᵀ β ≥ 0` of a row-major Khatri-Rao block.
///
/// `β = vec(A)` with `A` row-major, `p_left × p_cov`, so `A[k, j] = β[k · p_cov + j]`. The cone
/// keeps `α_k(x_i) = ψ_iᵀ A_{k,:}` non-negative for every row `i` of `factor` and every
/// `k ∈ coupled_rows`.
///
/// Row `r = s · n + i` belongs to `coupled_rows[s]` and observation `i`. The ids are stable, so an
/// active set can warm-start the next iteration.
#[derive(Clone, Debug)]
pub struct KhatriRaoConeConstraints {
    /// Covariate factor `Ψ` (`n × p_cov`).
    factor: Arc<Array2<f64>>,
    /// `‖ψ_i‖`.
    factor_row_norms: Array1<f64>,
    /// Rows of `A` that carry the cone.
    coupled_rows: Vec<usize>,
    /// Number of rows of `A`.
    p_left: usize,
    /// Right-hand sides; `None` means zero. A solve in `δ` with `β = β₀ + δ` shifts them to
    /// `−(rowᵀβ₀)`.
    bounds: Option<Array1<f64>>,
}

impl KhatriRaoConeConstraints {
    pub fn new(
        factor: Arc<Array2<f64>>,
        coupled_rows: Vec<usize>,
        p_left: usize,
    ) -> Result<Self, String> {
        if factor.nrows() == 0 || factor.ncols() == 0 {
            return Err("KhatriRaoConeConstraints: factor must be non-empty".to_string());
        }
        if factor.iter().any(|v| !v.is_finite()) {
            return Err("KhatriRaoConeConstraints: factor must be finite".to_string());
        }
        if coupled_rows.is_empty() {
            return Err(
                "KhatriRaoConeConstraints: at least one coupled coefficient row is required"
                    .to_string(),
            );
        }
        let mut seen = vec![false; p_left];
        for &k in &coupled_rows {
            if k >= p_left {
                return Err(format!(
                    "KhatriRaoConeConstraints: coupled row {k} out of range (p_left = {p_left})"
                ));
            }
            if seen[k] {
                return Err(format!(
                    "KhatriRaoConeConstraints: coupled row {k} is duplicated"
                ));
            }
            seen[k] = true;
        }
        let factor_row_norms =
            Array1::from_iter(factor.rows().into_iter().map(|row| row.dot(&row).sqrt()));
        Ok(Self {
            factor,
            factor_row_norms,
            coupled_rows,
            p_left,
            bounds: None,
        })
    }

    pub fn factor(&self) -> &Array2<f64> {
        self.factor.as_ref()
    }

    pub fn coupled_rows(&self) -> &[usize] {
        &self.coupled_rows
    }

    pub fn p_left(&self) -> usize {
        self.p_left
    }

    /// The cone of one coupled row alone, over its own `p_cov` coefficients. A projection with an
    /// identity Hessian splits exactly into these. The factor stays shared; the row norms and this
    /// slot's bounds are copied.
    pub fn single_coupled_slot(&self, slot: usize) -> Result<Self, String> {
        if slot >= self.coupled_rows.len() {
            return Err(format!(
                "KhatriRaoConeConstraints: coupled slot {slot} out of range ({} slots)",
                self.coupled_rows.len()
            ));
        }
        let n = self.factor.nrows();
        let bounds = self
            .bounds
            .as_ref()
            .map(|all| all.slice(ndarray::s![slot * n..(slot + 1) * n]).to_owned());
        Ok(Self {
            factor: Arc::clone(&self.factor),
            factor_row_norms: self.factor_row_norms.clone(),
            coupled_rows: vec![0],
            p_left: 1,
            bounds,
        })
    }

    pub fn nrows(&self) -> usize {
        self.coupled_rows.len() * self.factor.nrows()
    }

    pub fn ncols(&self) -> usize {
        self.p_left * self.factor.ncols()
    }

    #[inline]
    fn split_row_id(&self, row: usize) -> Result<(usize, usize), String> {
        let n = self.factor.nrows();
        let slot = row / n;
        if slot >= self.coupled_rows.len() {
            return Err(format!(
                "KhatriRaoConeConstraints: row id {row} out of range ({} rows)",
                self.nrows()
            ));
        }
        Ok((slot, row % n))
    }

    /// The constraint values `A β` of every row, not scaled by the row norms, in row-id order. It
    /// costs one product of `Ψ` with a `p_cov × slots` matrix.
    pub fn values(&self, beta: ArrayView1<'_, f64>) -> Result<Array1<f64>, String> {
        let p_cov = self.factor.ncols();
        if beta.len() != self.ncols() {
            return Err(format!(
                "KhatriRaoConeConstraints: beta length {} != {}",
                beta.len(),
                self.ncols()
            ));
        }
        let n = self.factor.nrows();
        let slots = self.coupled_rows.len();
        // One `Ψ · B` for all slots: a matrix product, where a product per slot would be ndarray's
        // row-by-row `unrolled_dot`. This runs at every trial point, at `n = 320000` (#979).
        let mut blocks = Array2::<f64>::zeros((p_cov, slots));
        for (slot, &k) in self.coupled_rows.iter().enumerate() {
            blocks
                .column_mut(slot)
                .assign(&beta.slice(ndarray::s![k * p_cov..(k + 1) * p_cov]));
        }
        let alpha = self.factor.dot(&blocks);
        let mut out = Array1::<f64>::zeros(self.nrows());
        for slot in 0..slots {
            out.slice_mut(ndarray::s![slot * n..(slot + 1) * n])
                .assign(&alpha.column(slot));
        }
        Ok(out)
    }

    /// `‖ψ_i‖`, the scale of row `row`. A row of norm zero is vacuous: `0ᵀβ ≥ 0` always holds.
    pub fn row_norm(&self, row: usize) -> Result<f64, String> {
        let (_, i) = self.split_row_id(row)?;
        Ok(self.factor_row_norms[i])
    }

    /// Right-hand side of row `row`: `0`, or the shifted value after
    /// [`ConstraintSet::shifted_to_delta`].
    pub fn bound(&self, row: usize) -> Result<f64, String> {
        self.split_row_id(row)?;
        Ok(self.bounds.as_ref().map_or(0.0, |bounds| bounds[row]))
    }

    /// `‖ψ_i‖` for every `i`, shared by every coupled slot; [`RowMetrics::Tiled`] reads it.
    pub(crate) fn row_norms_slice(&self) -> &[f64] {
        self.factor_row_norms
            .as_slice()
            .expect("factor row norms are contiguous")
    }

    /// Rows per coupled slot, so `row % tile_rows()` is the row of `Ψ`.
    pub(crate) fn tile_rows(&self) -> usize {
        self.factor.nrows()
    }

    /// The right-hand sides, `None` for the homogeneous cone.
    pub(crate) fn bounds_slice(&self) -> Option<&[f64]> {
        self.bounds
            .as_ref()
            .map(|bounds| bounds.as_slice().expect("bounds are contiguous"))
    }

    /// Every row's [`Self::row_norm`], in row-id order.
    pub fn all_row_norms(&self) -> Array1<f64> {
        let n = self.factor.nrows();
        let mut out = Array1::<f64>::zeros(self.nrows());
        for slot in 0..self.coupled_rows.len() {
            out.slice_mut(ndarray::s![slot * n..(slot + 1) * n])
                .assign(&self.factor_row_norms);
        }
        out
    }

    /// Every row's [`Self::bound`].
    pub fn all_bounds(&self) -> Array1<f64> {
        self.bounds
            .clone()
            .unwrap_or_else(|| Array1::<f64>::zeros(self.nrows()))
    }

    /// The requested rows as a dense system, in the order of `rows` and not scaled to unit norm.
    pub fn gather_rows(&self, rows: &[usize]) -> Result<LinearInequalityConstraints, String> {
        let p_cov = self.factor.ncols();
        let mut a = Array2::<f64>::zeros((rows.len(), self.ncols()));
        let mut b = Array1::<f64>::zeros(rows.len());
        for (out_row, &row) in rows.iter().enumerate() {
            let (slot, i) = self.split_row_id(row)?;
            let k = self.coupled_rows[slot];
            a.row_mut(out_row)
                .slice_mut(ndarray::s![k * p_cov..(k + 1) * p_cov])
                .assign(&self.factor.row(i));
            b[out_row] = self.bound(row)?;
        }
        LinearInequalityConstraints::new(a, b)
    }

    /// The whole cone as a dense system. For tests: this is what the type exists to avoid.
    pub fn to_dense(&self) -> Result<LinearInequalityConstraints, String> {
        let all: Vec<usize> = (0..self.nrows()).collect();
        self.gather_rows(&all)
    }
}

/// One block of a [`ConstraintSet::BlockDiagonal`]: `set` acts on the columns
/// `[col_start, col_start + set.ncols())` of the joint vector.
#[derive(Clone, Debug)]
pub struct PlacedConstraintBlock {
    pub col_start: usize,
    pub set: ConstraintSet,
}

/// The constraints `Aβ ≥ b` of a block or of a joint coefficient vector.
#[derive(Clone, Debug)]
pub enum ConstraintSet {
    /// Every row stored.
    Dense(LinearInequalityConstraints),
    KhatriRaoCone(KhatriRaoConeConstraints),
    /// Blocks over disjoint column ranges of a joint coefficient vector. Row ids run through the
    /// blocks in order.
    BlockDiagonal {
        blocks: Vec<PlacedConstraintBlock>,
        total_cols: usize,
    },
}

impl ConstraintSet {
    /// The composition of `blocks` over `total_cols` joint coefficients.
    ///
    /// # Errors
    ///
    /// When a block's columns leave the joint width or two blocks overlap.
    pub fn block_diagonal(
        blocks: Vec<PlacedConstraintBlock>,
        total_cols: usize,
    ) -> Result<Self, String> {
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(blocks.len());
        for block in &blocks {
            let end = block.col_start + block.set.ncols();
            if end > total_cols {
                return Err(format!(
                    "ConstraintSet::block_diagonal: block columns {}..{} exceed joint width {}",
                    block.col_start, end, total_cols
                ));
            }
            ranges.push((block.col_start, end));
        }
        ranges.sort_unstable();
        for pair in ranges.windows(2) {
            if pair[1].0 < pair[0].1 {
                return Err(format!(
                    "ConstraintSet::block_diagonal: overlapping column ranges {:?} and {:?}",
                    pair[0], pair[1]
                ));
            }
        }
        Ok(ConstraintSet::BlockDiagonal { blocks, total_cols })
    }

    /// The block that owns a joint row id, and the row's id within it.
    fn block_for_row<'a>(
        blocks: &'a [PlacedConstraintBlock],
        row: usize,
    ) -> Result<(&'a PlacedConstraintBlock, usize), String> {
        let mut offset = 0usize;
        for block in blocks {
            let rows = block.set.nrows();
            if row < offset + rows {
                return Ok((block, row - offset));
            }
            offset += rows;
        }
        Err(format!(
            "ConstraintSet: row {row} out of range ({offset} rows)"
        ))
    }

    pub fn nrows(&self) -> usize {
        match self {
            ConstraintSet::Dense(dense) => dense.a.nrows(),
            ConstraintSet::KhatriRaoCone(cone) => cone.nrows(),
            ConstraintSet::BlockDiagonal { blocks, .. } => {
                blocks.iter().map(|block| block.set.nrows()).sum()
            }
        }
    }

    pub fn ncols(&self) -> usize {
        match self {
            ConstraintSet::Dense(dense) => dense.a.ncols(),
            ConstraintSet::KhatriRaoCone(cone) => cone.ncols(),
            ConstraintSet::BlockDiagonal { total_cols, .. } => *total_cols,
        }
    }

    /// The constraint values `Aβ`, not scaled by the row norms.
    pub fn values(&self, beta: ArrayView1<'_, f64>) -> Result<Array1<f64>, String> {
        match self {
            ConstraintSet::Dense(dense) => {
                if beta.len() != dense.a.ncols() {
                    return Err(format!(
                        "ConstraintSet: beta length {} != {}",
                        beta.len(),
                        dense.a.ncols()
                    ));
                }
                Ok(dense.a.dot(&beta))
            }
            ConstraintSet::KhatriRaoCone(cone) => cone.values(beta),
            ConstraintSet::BlockDiagonal { blocks, total_cols } => {
                if beta.len() != *total_cols {
                    return Err(format!(
                        "ConstraintSet: beta length {} != {}",
                        beta.len(),
                        total_cols
                    ));
                }
                let mut out = Array1::<f64>::zeros(self.nrows());
                let mut offset = 0usize;
                for block in blocks {
                    let width = block.set.ncols();
                    let local = beta.slice(ndarray::s![block.col_start..block.col_start + width]);
                    let values = block.set.values(local)?;
                    let rows = values.len();
                    out.slice_mut(ndarray::s![offset..offset + rows])
                        .assign(&values);
                    offset += rows;
                }
                Ok(out)
            }
        }
    }

    /// Right-hand side `b` of one row.
    pub fn bound(&self, row: usize) -> Result<f64, String> {
        match self {
            ConstraintSet::Dense(dense) => dense.b.get(row).copied().ok_or_else(|| {
                format!(
                    "ConstraintSet: row {row} out of range ({} rows)",
                    dense.b.len()
                )
            }),
            ConstraintSet::KhatriRaoCone(cone) => cone.bound(row),
            ConstraintSet::BlockDiagonal { blocks, .. } => {
                let (block, local) = Self::block_for_row(blocks, row)?;
                block.set.bound(local)
            }
        }
    }

    pub fn row_norm(&self, row: usize) -> Result<f64, String> {
        match self {
            ConstraintSet::Dense(dense) => {
                if row >= dense.a.nrows() {
                    return Err(format!(
                        "ConstraintSet: row {row} out of range ({} rows)",
                        dense.a.nrows()
                    ));
                }
                let r = dense.a.row(row);
                Ok(r.dot(&r).sqrt())
            }
            ConstraintSet::KhatriRaoCone(cone) => cone.row_norm(row),
            ConstraintSet::BlockDiagonal { blocks, .. } => {
                let (block, local) = Self::block_for_row(blocks, row)?;
                block.set.row_norm(local)
            }
        }
    }

    /// Every row's [`Self::row_norm`], in row order. A sweep over all rows should use this: asking
    /// per row finds the carrier, slot and index again each time (#2896).
    pub fn all_row_norms(&self) -> Array1<f64> {
        match self {
            ConstraintSet::Dense(dense) => Array1::from_iter((0..dense.a.nrows()).map(|row| {
                let r = dense.a.row(row);
                r.dot(&r).sqrt()
            })),
            ConstraintSet::KhatriRaoCone(cone) => cone.all_row_norms(),
            ConstraintSet::BlockDiagonal { blocks, .. } => {
                let mut out = Vec::with_capacity(self.nrows());
                for block in blocks {
                    out.extend(block.set.all_row_norms().iter().copied());
                }
                Array1::from_vec(out)
            }
        }
    }

    /// Every row's [`Self::bound`], in row order.
    pub fn all_bounds(&self) -> Array1<f64> {
        match self {
            ConstraintSet::Dense(dense) => dense.b.clone(),
            ConstraintSet::KhatriRaoCone(cone) => cone.all_bounds(),
            ConstraintSet::BlockDiagonal { blocks, .. } => {
                let mut out = Vec::with_capacity(self.nrows());
                for block in blocks {
                    out.extend(block.set.all_bounds().iter().copied());
                }
                Array1::from_vec(out)
            }
        }
    }

    /// The same constraints in the coordinate `δ` around `beta`: `A(β + δ) ≥ b  ⇔  Aδ ≥ b − Aβ`. A
    /// factored cone keeps its shared factor; only the `O(nrows)` bounds change.
    pub fn shifted_to_delta(&self, beta: ArrayView1<'_, f64>) -> Result<Self, String> {
        let values = self.values(beta)?;
        match self {
            ConstraintSet::Dense(dense) => Ok(ConstraintSet::Dense(
                LinearInequalityConstraints::new(dense.a.clone(), &dense.b - &values)?,
            )),
            ConstraintSet::KhatriRaoCone(cone) => {
                let mut shifted = cone.clone();
                let base = shifted
                    .bounds
                    .take()
                    .unwrap_or_else(|| Array1::zeros(values.len()));
                shifted.bounds = Some(&base - &values);
                Ok(ConstraintSet::KhatriRaoCone(shifted))
            }
            ConstraintSet::BlockDiagonal { blocks, total_cols } => {
                let mut shifted_blocks = Vec::with_capacity(blocks.len());
                for block in blocks {
                    let width = block.set.ncols();
                    let local = beta.slice(ndarray::s![block.col_start..block.col_start + width]);
                    shifted_blocks.push(PlacedConstraintBlock {
                        col_start: block.col_start,
                        set: block.set.shifted_to_delta(local)?,
                    });
                }
                Ok(ConstraintSet::BlockDiagonal {
                    blocks: shifted_blocks,
                    total_cols: *total_cols,
                })
            }
        }
    }

    /// The largest scaled violation `max_r (b_r − a_r·β) / ‖a_r‖`, and the row that attains it. `β`
    /// is feasible exactly when this is at most [`PRIMAL_FEASIBILITY_TOL`].
    ///
    /// A result of `0.0` with no row means nothing is violated. A vacuous row (`‖a‖ = 0`) says
    /// `0 ≥ b`: with `b ≤ 0` it holds for every `β` and is skipped; with `b > 0` no `β` satisfies
    /// it and the violation is `+∞`, as `ConstraintSetOps::scaled_slack` answers `−∞` for it.
    ///
    /// # Errors
    ///
    /// When `beta` has the wrong length, or a row's norm, bound or value is not finite and so
    /// cannot be compared (#2721).
    pub fn max_scaled_violation(
        &self,
        beta: ArrayView1<'_, f64>,
    ) -> Result<(f64, Option<usize>), String> {
        let values = self.values(beta)?;
        // The rows are spread over the thread pool because this sweep runs at every trial point of
        // every active-set solve; on one core the 1.6 M rows of a large CTN cone took 92 % of a
        // reduced-face solve (#979). The smallest terminal row and the smallest row of a tie win,
        // so the verdict and the refusal's text do not depend on the split.
        let metrics = match self {
            ConstraintSet::KhatriRaoCone(cone) => RowMetrics::Tiled {
                norms: cone.row_norms_slice(),
                tile: cone.tile_rows(),
                bounds: cone.bounds_slice(),
            },
            _ => RowMetrics::Carrier(self),
        };
        let sweep = (0..values.len())
            .into_par_iter()
            .fold(ScaledViolationSweep::none, |mut sweep, row| {
                let value = values[row];
                let (norm, bound) = match metrics.read(row) {
                    Ok(pair) => pair,
                    Err(error) => {
                        sweep.record_terminal(row, SweepTerminal::RowUnavailable(error));
                        return sweep;
                    }
                };
                // Before any comparison: see `feasibility_quantities_are_finite` (#2721).
                if !feasibility_quantities_are_finite(&[norm, bound, value]) {
                    sweep.record_terminal(
                        row,
                        SweepTerminal::Undecidable {
                            norm,
                            bound,
                            value,
                        },
                    );
                    return sweep;
                }
                if norm <= 0.0 {
                    if bound > 0.0 {
                        sweep.record_terminal(row, SweepTerminal::VacuousRowWithPositiveBound);
                    }
                    return sweep;
                }
                sweep.record_violation(row, (bound - value) / norm);
                sweep
            })
            .reduce(ScaledViolationSweep::none, ScaledViolationSweep::merge);
        sweep.verdict()
    }

    /// The requested rows as a dense system, in the order of `rows` and not scaled to unit norm.
    pub fn gather_rows(&self, rows: &[usize]) -> Result<LinearInequalityConstraints, String> {
        match self {
            ConstraintSet::Dense(dense) => {
                let mut a = Array2::<f64>::zeros((rows.len(), dense.a.ncols()));
                let mut b = Array1::<f64>::zeros(rows.len());
                for (out_row, &row) in rows.iter().enumerate() {
                    if row >= dense.a.nrows() {
                        return Err(format!(
                            "ConstraintSet: row {row} out of range ({} rows)",
                            dense.a.nrows()
                        ));
                    }
                    a.row_mut(out_row).assign(&dense.a.row(row));
                    b[out_row] = dense.b[row];
                }
                LinearInequalityConstraints::new(a, b)
            }
            ConstraintSet::KhatriRaoCone(cone) => cone.gather_rows(rows),
            ConstraintSet::BlockDiagonal { blocks, total_cols } => {
                let mut a = Array2::<f64>::zeros((rows.len(), *total_cols));
                let mut b = Array1::<f64>::zeros(rows.len());
                for (out_row, &row) in rows.iter().enumerate() {
                    let (block, local) = Self::block_for_row(blocks, row)?;
                    let gathered = block.set.gather_rows(&[local])?;
                    a.row_mut(out_row)
                        .slice_mut(ndarray::s![
                            block.col_start..block.col_start + block.set.ncols()
                        ])
                        .assign(&gathered.a.row(0));
                    b[out_row] = gathered.b[0];
                }
                LinearInequalityConstraints::new(a, b)
            }
        }
    }

    /// The whole set as a dense system, for tests and small systems.
    pub fn to_dense(&self) -> Result<LinearInequalityConstraints, String> {
        match self {
            ConstraintSet::Dense(dense) => Ok(dense.clone()),
            _ => {
                let all: Vec<usize> = (0..self.nrows()).collect();
                self.gather_rows(&all)
            }
        }
    }
}

impl From<LinearInequalityConstraints> for ConstraintSet {
    fn from(dense: LinearInequalityConstraints) -> Self {
        ConstraintSet::Dense(dense)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn cone_fixture() -> KhatriRaoConeConstraints {
        // Ψ: 3 observations × 2 covariate columns; A is 3 coefficient rows
        // (row 0 = location, rows 1..2 = shape) × 2 columns.
        let psi = array![[1.0_f64, 0.5], [2.0, -1.0], [0.0, 3.0]];
        KhatriRaoConeConstraints::new(Arc::new(psi), vec![1, 2], 3).expect("cone fixture")
    }

    fn beta_fixture() -> Array1<f64> {
        // vec(A) row-major, A = [[9, -4], [1, 2], [0.5, -0.25]]
        array![9.0_f64, -4.0, 1.0, 2.0, 0.5, -0.25]
    }

    #[test]
    fn batched_row_metrics_match_per_row_accessors() {
        let beta = beta_fixture();
        let shifted = ConstraintSet::KhatriRaoCone(cone_fixture())
            .shifted_to_delta(beta.view())
            .expect("shifted cone");
        let dense = ConstraintSet::Dense(cone_fixture().to_dense().expect("dense"));
        let joint = ConstraintSet::block_diagonal(
            vec![
                PlacedConstraintBlock {
                    col_start: 0,
                    set: shifted,
                },
                PlacedConstraintBlock {
                    col_start: 6,
                    set: dense,
                },
            ],
            12,
        )
        .expect("joint");
        // The shifted cone carries nonzero bounds.
        assert!(joint.all_bounds().iter().any(|&bound| bound != 0.0));
        let norms = joint.all_row_norms();
        let bounds = joint.all_bounds();
        assert_eq!((norms.len(), bounds.len()), (joint.nrows(), joint.nrows()));
        for row in 0..joint.nrows() {
            let norm = joint.row_norm(row).expect("row norm");
            assert_eq!(norms[row].to_bits(), norm.to_bits(), "row norm {row}");
            let bound = joint.bound(row).expect("bound");
            assert_eq!(bounds[row].to_bits(), bound.to_bits(), "bound {row}");
        }
    }

    #[test]
    fn cone_values_match_dense_system() {
        let cone = cone_fixture();
        let set = ConstraintSet::KhatriRaoCone(cone.clone());
        let dense = ConstraintSet::Dense(cone.to_dense().expect("dense"));
        let beta = beta_fixture();
        let via_cone = set.values(beta.view()).expect("cone values");
        let via_dense = dense.values(beta.view()).expect("dense values");
        assert_eq!(via_cone.len(), 6);
        for (a, b) in via_cone.iter().zip(via_dense.iter()) {
            assert!((a - b).abs() < 1e-14, "cone/dense mismatch: {a} vs {b}");
        }
        // Spot-check one functional exactly: slot 0 (A row 1), observation 1:
        // ψ = (2, −1), A_{1,:} = (1, 2) → 2·1 − 1·2 = 0.
        assert!((via_cone[1] - 0.0).abs() < 1e-15);
    }

    #[test]
    fn cone_row_norms_are_factor_row_norms_for_every_slot() {
        let cone = cone_fixture();
        let set = ConstraintSet::KhatriRaoCone(cone);
        let expected = [(1.0_f64 + 0.25).sqrt(), (4.0_f64 + 1.0).sqrt(), 3.0_f64];
        for slot in 0..2 {
            for i in 0..3 {
                let norm = set.row_norm(slot * 3 + i).expect("norm");
                assert!((norm - expected[i]).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn max_scaled_violation_agrees_with_canonicalized_dense() {
        let cone = cone_fixture();
        let set = ConstraintSet::KhatriRaoCone(cone.clone());
        let beta = beta_fixture();
        let (violation, row) = set.max_scaled_violation(beta.view()).expect("violation");
        // Dense oracle: canonicalize, then measure b − Aβ on unit rows.
        let dense = cone
            .to_dense()
            .expect("dense")
            .canonicalized()
            .expect("canon");
        let values = dense.a.dot(&beta);
        let mut worst = 0.0_f64;
        let mut worst_row = None;
        for r in 0..values.len() {
            let v = dense.b[r] - values[r];
            if v > worst {
                worst = v;
                worst_row = Some(r);
            }
        }
        assert!((violation - worst).abs() < 1e-14);
        assert_eq!(row, worst_row);
        assert!(violation > 0.0, "fixture must have a violated row");
    }

    #[test]
    fn gather_rows_places_factor_rows_in_the_coupled_slot() {
        let cone = cone_fixture();
        // Row id 4 = slot 1 (A row 2), observation 1 → ψ = (2, −1) in cols 4..6.
        let gathered = cone.gather_rows(&[4]).expect("gather");
        assert_eq!(gathered.a.nrows(), 1);
        assert_eq!(gathered.a.ncols(), 6);
        let expected = [0.0, 0.0, 0.0, 0.0, 2.0, -1.0];
        for (j, &e) in expected.iter().enumerate() {
            assert_eq!(gathered.a[[0, j]], e);
        }
        assert_eq!(gathered.b[0], 0.0);
    }

    #[test]
    fn constructor_rejects_bad_coupled_rows() {
        let psi = array![[1.0_f64, 0.0], [0.0, 1.0]];
        assert!(KhatriRaoConeConstraints::new(Arc::new(psi.clone()), vec![3], 3).is_err());
        assert!(KhatriRaoConeConstraints::new(Arc::new(psi.clone()), vec![1, 1], 3).is_err());
        assert!(KhatriRaoConeConstraints::new(Arc::new(psi), vec![], 3).is_err());
    }

    #[test]
    fn shifted_to_delta_matches_dense_shift() {
        let cone = cone_fixture();
        let set = ConstraintSet::KhatriRaoCone(cone);
        let beta = beta_fixture();
        let shifted = set.shifted_to_delta(beta.view()).expect("shift");
        // Oracle: dense shift b' = b − Aβ.
        let dense = set.to_dense().expect("dense");
        let expected_b = &dense.b - &dense.a.dot(&beta);
        for row in 0..set.nrows() {
            assert!(
                (shifted.bound(row).expect("bound") - expected_b[row]).abs() < 1e-14,
                "shifted bound mismatch at row {row}"
            );
        }
        // The delta system at δ = 0 has slack equal to the original at β.
        let zero = Array1::<f64>::zeros(set.ncols());
        let (viol_delta, row_delta) = shifted
            .max_scaled_violation(zero.view())
            .expect("delta violation");
        let (viol_orig, row_orig) = set.max_scaled_violation(beta.view()).expect("violation");
        assert!((viol_delta - viol_orig).abs() < 1e-14);
        assert_eq!(row_delta, row_orig);
    }

    #[test]
    fn block_diagonal_composes_ids_bounds_and_values() {
        // Block 0: dense 2-row system on columns 0..2; block 1: cone on 2..8.
        let dense = LinearInequalityConstraints::new(
            array![[1.0_f64, 0.0], [0.0, -2.0]],
            array![0.5_f64, -1.0],
        )
        .expect("dense block");
        let cone = cone_fixture();
        let joint = ConstraintSet::block_diagonal(
            vec![
                PlacedConstraintBlock {
                    col_start: 0,
                    set: ConstraintSet::Dense(dense.clone()),
                },
                PlacedConstraintBlock {
                    col_start: 2,
                    set: ConstraintSet::KhatriRaoCone(cone.clone()),
                },
            ],
            8,
        )
        .expect("joint");
        assert_eq!(joint.nrows(), 2 + 6);
        assert_eq!(joint.ncols(), 8);
        let mut beta = Array1::<f64>::zeros(8);
        beta[0] = 2.0;
        beta[1] = 1.0;
        beta.slice_mut(ndarray::s![2..8]).assign(&beta_fixture());
        let values = joint.values(beta.view()).expect("values");
        assert!((values[0] - 2.0).abs() < 1e-15);
        assert!((values[1] + 2.0).abs() < 1e-15);
        let cone_values = cone.values(beta_fixture().view()).expect("cone values");
        for (idx, &cv) in cone_values.iter().enumerate() {
            assert!((values[2 + idx] - cv).abs() < 1e-15);
        }
        assert_eq!(joint.bound(0).expect("b0"), 0.5);
        assert_eq!(joint.bound(2).expect("b2"), 0.0);
        // Gathered joint row 3 (= cone row 1) occupies columns 2 + [2..4).
        let gathered = joint.gather_rows(&[3]).expect("gather");
        assert_eq!(gathered.a.ncols(), 8);
        assert_eq!(gathered.a[[0, 4]], 2.0);
        assert_eq!(gathered.a[[0, 5]], -1.0);
        // Overlapping ranges are rejected.
        assert!(
            ConstraintSet::block_diagonal(
                vec![
                    PlacedConstraintBlock {
                        col_start: 0,
                        set: ConstraintSet::Dense(dense.clone()),
                    },
                    PlacedConstraintBlock {
                        col_start: 1,
                        set: ConstraintSet::Dense(dense),
                    },
                ],
                8,
            )
            .is_err()
        );
    }

    #[test]
    fn zero_factor_rows_are_vacuous_not_violations() {
        // Ψ with an all-zero observation row: 0ᵀβ ≥ 0 is vacuous and must be
        // skipped by violation and ratio sweeps (norm 0), matching the dense
        // canonicalization contract for zero rows with b ≤ 0.
        let psi = array![[0.0_f64, 0.0], [1.0, 1.0]];
        let cone = KhatriRaoConeConstraints::new(Arc::new(psi), vec![1], 2).expect("cone");
        let set = ConstraintSet::KhatriRaoCone(cone);
        let beta = array![0.0_f64, 0.0, -5.0, 4.0];
        // Slot 0: values (0, −1). Row 0 vacuous; row 1 violated by 1/√2.
        let (violation, row) = set.max_scaled_violation(beta.view()).expect("violation");
        assert_eq!(row, Some(1));
        assert!((violation - 1.0 / 2.0_f64.sqrt()).abs() < 1e-14);
    }

}
