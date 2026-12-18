//! The effective degrees of freedom of a penalized fit, from the traces of its penalty blocks.
//!
//! A fitting route computes the traces `tr_k = λ_k·tr(H⁻¹ S_k)` with the linear algebra it has.
//! What they are admitted against, and what the published numbers are measured from, is the same
//! for all routes (#2470):
//!
//! * A block's ceiling is `rank(S_k)`, which the REML criterion prices as `rank(S_k)·ρ_k`, and not
//!   its number of columns. The caller states the ranks.
//! * `edf_total` is at least `mp = p − rank(Σ_k S_k)`, the directions no smoothing removes.
//!
//! `edf_total` feeds `σ̂² = RSS/(n − edf_total)`, the conditional AIC, the reference degrees of
//! freedom of the likelihood-ratio test and every interval width.
//!
//! Both ends of `[0, rank_k]` hold under a premise (#2901). `tr_k ≤ rank_k` needs `H ⪰ λ_k S̃_k`,
//! which a nonnegative data curvature gives and the observed Hessian of an arbitrary likelihood
//! does not: the tilted double well of #2366 traces 2.945 against a rank of 1. `tr_k ≥ 0` needs
//! `H ≻ 0`, and the mode of a fit on a feasible cone is only copositive there (#2635). A certified
//! `H ⪰ λ_k S̃_k` gives both, since the solve behind the trace shows `H` nonsingular. So a block
//! carries an [`EdfRankBound`], and only a certified one is admitted against `[0, rank_k]` and
//! clamped to it.

use super::EstimationError;
use gam_linalg::faer_ndarray::{FaerLblt, SymmetricInertia};
use gam_linalg::roundoff::UNIT_ROUNDOFF;
use gam_runtime::resource::MemoryGovernor;
use ndarray::ArrayView2;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::ops::Range;

/// Why a penalty block's trace is confined to `[0, rank_k]` (#2901).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum EdfRankCertificate {
    /// Every working weight defining `H` is nonnegative, so `XᵀWX ⪰ 0` and
    /// `H ⪰ λ_k S̃_k` for every block without a factorization.
    Structural,
    /// The `LDLᵀ` factorization of `H − λ_k S̃_k`, shifted by its rounding band, has no
    /// negative pivot, so `λ_min(H − λ_k S̃_k) ≥ −band` ([`numerical_rank_bound`],
    /// [`sparse_numerical_rank_bound`]). `smallest_pivot` is the smallest eigenvalue of
    /// the factor's pivot blocks. A fit that has a root `Z` of `H⁻¹` reads it off
    /// `1 − λ_k·ZᵀS̃_kZ` instead, whose smallest eigenvalue it is then.
    Numerical { smallest_pivot: f64, band: f64 },
}

/// The rank-bound status published beside a block's trace (#2901), exactly one per
/// block.
///
/// `H ⪰ λ_k S̃_k` is sufficient for `tr_k ≤ rank_k`, not necessary. A published
/// label for `Uncertified` says "rank bound not certified", never "exceeds rank", and
/// one for `NotAssessed` says "rank bound not assessed".
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum EdfRankBound {
    Certified(EdfRankCertificate),
    /// No certificate that `tr_k ≤ rank_k`: the `LDLᵀ` factorization of
    /// `H − λ_k S̃_k`, shifted by its rounding band, has a negative pivot, so by
    /// Sylvester's law of inertia `H − λ_k S̃_k` has an eigenvalue below that band and
    /// the sufficient condition fails. The trace may still lie in `[0, rank_k]`; it is
    /// published unclamped and is not a violation. Nor is a trace below zero: without
    /// `H ⪰ λ_k S̃_k` nothing certifies `H ≻ 0` either. Its `edf_by_block` entry is
    /// `rank_k − tr_k` unclamped, and no clamp applies to a total containing it.
    Uncertified { smallest_pivot: f64, band: f64 },
    /// The memory governor refused the certificate's factorization workspace, so the
    /// rank bound was not assessed. `reason` is the refusal, naming the requested bytes
    /// and the budget. The trace publishes unclamped, as an `Uncertified` one does, and
    /// the fit does not fail. A block whose structural certificate applies never
    /// requests the workspace.
    NotAssessed { reason: String },
}

impl EdfRankBound {
    /// Whether the block's trace is certified to lie in `[0, rank_k]`.
    pub fn is_certified(&self) -> bool {
        matches!(self, Self::Certified(_))
    }
}

/// The `p × p` copies the dense certificate holds live: the shifted difference, the
/// Bunch–Kaufman factor's copy of its lower triangle, and the factorization's workspace.
const EDF_RANK_CERTIFICATE_COPIES: usize = 3;

/// Where no direction is free there is nothing to factor. The pivots of an empty factor have no
/// smallest one, and the infinity that stands for it could be saved but not read back.
const NO_DIRECTION: EdfRankBound =
    EdfRankBound::Certified(EdfRankCertificate::Numerical { smallest_pivot: 0.0, band: 0.0 });

fn failed(reason: impl std::fmt::Display) -> EstimationError {
    EstimationError::InvalidInput(format!("EDF rank certificate: {reason}"))
}

/// The coordinates of a penalty block that begins at `start` of a `rows × columns` Hessian.
fn block_span(
    [rows, columns]: [usize; 2],
    penalty: ArrayView2<'_, f64>,
    start: usize,
) -> Result<Range<usize>, EstimationError> {
    let end = start + penalty.nrows();
    if columns != rows || penalty.ncols() != penalty.nrows() || end > rows {
        return Err(failed(format!(
            "a {rows}x{columns} Hessian against a {}x{} penalty block at {start}",
            penalty.nrows(),
            penalty.ncols()
        )));
    }
    Ok(start..end)
}

/// The Frobenius norm of a symmetric matrix from one triangle, each entry with whether it is on
/// the diagonal.
fn symmetric_norm(triangle: impl Iterator<Item = (bool, f64)>) -> f64 {
    let squares = triangle.map(|(diagonal, v)| if diagonal { v * v } else { 2.0 * v * v });
    squares.sum::<f64>().sqrt()
}

/// The indices of the lower triangle, by columns.
fn lower_triangle(p: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..p).flat_map(move |j| (j..p).map(move |i| (i, j)))
}

/// The rounding of the difference `H − λ_k S̃_k` and the shift that takes it up.
///
/// Forming an entry is off by at most `2u` of the absolute values it is made from, and the
/// spectral norm of those errors is at most their Frobenius norm `formation`. The shift
/// `formation + p·ε·‖H − λ_k S̃_k‖_F` lifts a zero eigenvalue of a positive semidefinite difference
/// clear of the factorization's rounding, so such a block certifies where a Cholesky
/// factorization of the difference refuses.
struct Shift {
    p: usize,
    formation: f64,
    shift: f64,
}

impl Shift {
    fn new(p: usize, absolute: f64, difference: f64) -> Self {
        let formation = 2.0 * UNIT_ROUNDOFF * absolute;
        Self { p, formation, shift: formation + p as f64 * f64::EPSILON * difference }
    }

    /// With `e` the [`gam_math::roundoff::symmetric_inertia_band`] of the factors of the shifted
    /// difference, whose norm is `norm`, no negative pivot certifies
    /// `λ_min(H − λ_k S̃_k) ≥ −(shift + formation + e)`. A negative one certifies nothing.
    fn bound(&self, norm: f64, inertia: &SymmetricInertia) -> EdfRankBound {
        let smallest_pivot = inertia.smallest_pivot;
        let factors =
            gam_math::roundoff::symmetric_inertia_band(self.p, norm, inertia.factor_magnitude);
        let band = self.shift + self.formation + factors;
        if inertia.negative == 0 {
            EdfRankBound::Certified(EdfRankCertificate::Numerical { smallest_pivot, band })
        } else {
            EdfRankBound::Uncertified { smallest_pivot, band }
        }
    }
}

/// Whether `H ⪰ λ_k S̃_k` for one block, from the inertia of `H − λ_k S̃_k` shifted by its rounding
/// and factored by [`FaerLblt`] (#2901).
///
/// `scaled_penalty_block` is `λ_k S̃_k` on the block it penalizes, whose first coordinate is
/// `block_start`. The quadratic form of the difference sees only its symmetric part, which is what
/// is formed. The factorization's copies are reserved on `governor` first, and a refused
/// reservation publishes [`EdfRankBound::NotAssessed`] with the refusal.
pub fn numerical_rank_bound(
    hessian: ArrayView2<'_, f64>,
    scaled_penalty_block: ArrayView2<'_, f64>,
    block_start: usize,
    governor: &MemoryGovernor,
) -> Result<EdfRankBound, EstimationError> {
    let p = hessian.nrows();
    let span = block_span([p, hessian.ncols()], scaled_penalty_block, block_start)?;
    if p == 0 {
        return Ok(NO_DIRECTION);
    }
    let copies = EDF_RANK_CERTIFICATE_COPIES;
    let reservation =
        match governor.try_reserve_dense_f64_copies(p, p, copies, "EDF rank certificate") {
            Ok(reservation) => reservation,
            Err(refusal) => return Ok(EdfRankBound::NotAssessed { reason: refusal.to_string() }),
        };
    let penalty = |i: usize, j: usize| -> f64 {
        if span.contains(&i) && span.contains(&j) {
            scaled_penalty_block[[i - block_start, j - block_start]]
        } else {
            0.0
        }
    };
    let absolute = |(i, j): (usize, usize)| hessian[[i, j]].abs() + penalty(i, j).abs();
    let mut shifted = faer::Mat::<f64>::zeros(p, p);
    for (i, j) in lower_triangle(p) {
        shifted[(i, j)] =
            0.5 * ((hessian[[i, j]] - penalty(i, j)) + (hessian[[j, i]] - penalty(j, i)));
    }
    let norm = |matrix: &faer::Mat<f64>| {
        symmetric_norm(lower_triangle(p).map(|(i, j)| (i == j, matrix[(i, j)])))
    };
    let absolute = symmetric_norm(lower_triangle(p).map(|at| (at.0 == at.1, absolute(at))));
    let shift = Shift::new(p, absolute, norm(&shifted));
    for j in 0..p {
        shifted[(j, j)] += shift.shift;
    }
    let inertia = FaerLblt::new(shifted.as_ref(), faer::Side::Lower).inertia();
    drop(reservation);
    if !inertia.smallest_pivot.is_finite() {
        return Err(failed("the LDLᵀ pivots of H − λS are not finite"));
    }
    Ok(shift.bound(norm(&shifted), &inertia))
}

/// [`numerical_rank_bound`] for a sparse `H` stored as its upper triangle, factored by
/// [`gam_linalg::sparse_exact::SparseFactorPlan::inertia`] on the sparse Cholesky's own
/// ordering and symbolic analysis (#2901).
///
/// The shifted difference keeps `H`'s sparsity plus the penalty block. The workspace reserved on
/// `governor` is the factor's values and the matrix's canonical and permuted copies, sized by the
/// symbolic analysis. The simplicial `LDLᵀ` does not pivot, so a zero pivot stops it before its
/// inertia is known, and the block publishes `Uncertified` with a smallest pivot of zero.
pub fn sparse_numerical_rank_bound(
    hessian_upper: &faer::sparse::SparseColMat<usize, f64>,
    scaled_penalty_block: ArrayView2<'_, f64>,
    block_start: usize,
    governor: &MemoryGovernor,
) -> Result<EdfRankBound, EstimationError> {
    let p = hessian_upper.nrows();
    let span = block_span([p, hessian_upper.ncols()], scaled_penalty_block, block_start)?;
    if p == 0 {
        return Ok(NO_DIRECTION);
    }
    // The upper triangle keyed `(col, row)`, so iteration is column-major and sorted by row: each
    // entry of the difference and the sum of the absolute values it is made from.
    let mut entries: BTreeMap<(usize, usize), (f64, f64)> =
        (0..p).map(|j| ((j, j), (0.0, 0.0))).collect();
    let (symbolic, values) = hessian_upper.parts();
    for col in 0..p {
        for idx in symbolic.col_ptr()[col]..symbolic.col_ptr()[col + 1] {
            let row = symbolic.row_idx()[idx];
            let entry = entries.entry((row.max(col), row.min(col))).or_insert((0.0, 0.0));
            entry.0 += values[idx];
            entry.1 += values[idx].abs();
        }
    }
    for (b, col) in span.clone().enumerate() {
        for (a, row) in (span.start..=col).enumerate() {
            let entry = entries.entry((col, row)).or_insert((0.0, 0.0));
            entry.0 -= 0.5 * (scaled_penalty_block[[a, b]] + scaled_penalty_block[[b, a]]);
            entry.1 += scaled_penalty_block[[a, b]].abs();
        }
    }
    let norm = |entries: &BTreeMap<(usize, usize), (f64, f64)>| {
        symmetric_norm(entries.iter().map(|(&(col, row), entry)| (row == col, entry.0)))
    };
    let absolute = entries.iter().map(|(&(col, row), entry)| (row == col, entry.1));
    let shift = Shift::new(p, symmetric_norm(absolute), norm(&entries));
    for (&(col, row), entry) in &mut entries {
        if row == col {
            entry.0 += shift.shift;
        }
    }
    let triplets: Vec<_> = entries
        .iter()
        .map(|(&(col, row), entry)| faer::sparse::Triplet::new(row, col, entry.0))
        .collect();
    let shifted = faer::sparse::SparseColMat::<usize, f64>::try_new_from_triplets(p, p, &triplets)
        .map_err(|error| {
            failed(format!("assembling the sparse shifted difference failed: {error:?}"))
        })?;
    let plan = gam_linalg::sparse_exact::SparseFactorPlan::new(&shifted)
        .map_err(|error| failed(format!("sparse symbolic analysis failed: {error}")))?;
    let entry_bytes = std::mem::size_of::<f64>() + std::mem::size_of::<usize>();
    let workspace_bytes = plan
        .factor_nnz()
        .checked_add(entries.len().saturating_mul(2))
        .and_then(|count| count.checked_mul(entry_bytes))
        .unwrap_or(usize::MAX);
    let reservation = match governor.try_reserve(workspace_bytes, "EDF rank certificate") {
        Ok(reservation) => reservation,
        Err(refusal) => return Ok(EdfRankBound::NotAssessed { reason: refusal.to_string() }),
    };
    let inertia =
        plan.inertia().map_err(|error| failed(format!("sparse LDLᵀ of H − λS failed: {error}")))?;
    drop(reservation);
    Ok(match inertia {
        Some(inertia) => shift.bound(norm(&entries), &inertia),
        None => EdfRankBound::Uncertified {
            smallest_pivot: 0.0,
            band: shift.shift + shift.formation,
        },
    })
}

/// The three EDF quantities a fit publishes, produced together so they cannot
/// disagree with one another, and the rank-bound status each block was admitted
/// under.
#[derive(Clone, Debug, PartialEq)]
pub struct EdfBundle {
    /// `p − Σ_k tr_k`, clamped to `[mp, p]` when every block is certified, and
    /// unclamped otherwise.
    pub edf_total: f64,
    /// `rank_k − tr_k` per penalty block, clamped to `[0, rank_k]` for a certified
    /// block and unclamped for any other.
    pub edf_by_block: Vec<f64>,
    /// The admitted per-block traces `tr_k`: a certified block's clamped to
    /// `[0, rank_k]`, any other block's raw. The terms' degrees of freedom are made
    /// from them (#1219).
    pub penalty_block_trace: Vec<f64>,
    /// Each block's rank-bound status, aligned 1:1 with `penalty_block_trace`.
    pub rank_bound: Vec<EdfRankBound>,
}

/// Assemble the EDF bundle from per-block traces, each admitted within the rounding band of the
/// solve that produced it (#2901).
///
/// - **Non-finite.** Refused on every block, the `+∞` of an overflowing product too.
/// - **Certified.** A block certified by its [`EdfRankBound`] has `H ⪰ λ_k S̃_k ⪰ 0` with `H`
///   nonsingular, so `0 ≤ tr_k ≤ rank_k` is a theorem. Below `−band` or above `rank_k + band` it is
///   refused, because then the Hessian and this penalty were not one operator, and a clamp would
///   publish a wrong number. An admitted trace is clamped to `[0, rank_k]`.
/// - **Not certified.** An `Uncertified` or `NotAssessed` block publishes its raw trace, below zero
///   too: a fit that converged on its feasible cone may have an indefinite ambient precision
///   (#2635).
///
/// `trace_bands`, `rank_bounds` and `block_ranks` are aligned 1:1 with the traces. Each band comes
/// from [`gam_linalg::roundoff::solved_penalty_trace_band`] on the solve that formed its trace.
/// `coefficient_count` is `p`. `joint_penalty_nullity` is `mp = p − rank(Σ_k S_k)`, a parameter
/// because the rank of the stacked penalty root is not in general the sum of the ranks per block.
/// Traces are summed with compensation, because `edf_total` is a difference of two quantities of
/// like size.
pub fn penalized_edf_bundle_within_bands(
    raw_block_traces: &[f64],
    trace_bands: &[f64],
    rank_bounds: &[EdfRankBound],
    block_ranks: &[usize],
    coefficient_count: usize,
    joint_penalty_nullity: f64,
) -> Result<EdfBundle, EstimationError> {
    // Zipping to the shortest would drop a block's complexity from the total without a word.
    let given = [raw_block_traces.len(), trace_bands.len(), rank_bounds.len()];
    assert!(
        given.iter().all(|&count| count == block_ranks.len()),
        "{given:?} traces, bands and bounds against {} block ranks; they are aligned 1:1 with the \
         penalty blocks",
        block_ranks.len()
    );
    let mut penalty_block_trace = raw_block_traces.to_vec();
    for (block, trace) in penalty_block_trace.iter_mut().enumerate() {
        let (band, rank) = (trace_bands[block], block_ranks[block]);
        let (raw, ceiling) = (*trace, rank as f64);
        let certified = rank_bounds[block].is_certified();
        let outside = raw < -band || raw > ceiling + band;
        if !raw.is_finite() || !band.is_finite() || (certified && outside) {
            return Err(EstimationError::EdfTraceOutsideRank { block, trace: raw, rank, band });
        }
        if certified {
            *trace = raw.clamp(0.0, ceiling);
        }
    }
    let p = coefficient_count as f64;
    let raw_total = p - super::penalty::kahan_sum(penalty_block_trace.iter().copied());
    let edf_total = if rank_bounds.iter().all(EdfRankBound::is_certified) {
        raw_total.clamp(joint_penalty_nullity.min(p), p)
    } else {
        raw_total
    };
    let blocks = block_ranks.iter().zip(&penalty_block_trace);
    Ok(EdfBundle {
        edf_total,
        edf_by_block: blocks.map(|(&rank, trace)| rank as f64 - trace).collect(),
        penalty_block_trace,
        rank_bound: rank_bounds.to_vec(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, array};

    const CERTIFIED: EdfRankBound = EdfRankBound::Certified(EdfRankCertificate::Structural);
    const UNCERTIFIED: EdfRankBound =
        EdfRankBound::Uncertified { smallest_pivot: -1.0, band: 1.0e-15 };

    /// A certified trace stays in `[0, rank]`, where the rank and not the number of columns is the
    /// ceiling, and the total at or above the `mp` directions no smoothing removes. A block without
    /// a certificate keeps its trace, below zero (#2635) and above its rank (#2366) too, and the
    /// total then isn't clamped either (#2901).
    #[test]
    fn the_accounts_are_ranks_minus_traces_clamped_where_a_certificate_allows_it_2901() {
        let unread = EdfRankBound::NotAssessed { reason: "no room".to_string() };
        // Traces with their bands, bounds and ranks, `p` and `mp`; then the admitted traces and
        // the total.
        let cases = [
            (vec![], 6, 6.0, vec![], 6.0),
            (vec![(2.0, 0.0, CERTIFIED, 2)], 5, 3.0, vec![2.0], 3.0),
            (
                vec![(1.5, 0.0, CERTIFIED, 4), (2.25, 0.0, CERTIFIED, 5)],
                12,
                3.0,
                vec![1.5, 2.25],
                8.25,
            ),
            (
                vec![(7.0, 0.0, CERTIFIED, 7), (1.0, 0.0, CERTIFIED, 1)],
                10,
                3.0,
                vec![7.0, 1.0],
                3.0,
            ),
            (vec![(-0.25, 0.25, CERTIFIED, 4)], 4, 0.0, vec![0.0], 4.0),
            (vec![(22.3, 189.0, CERTIFIED, 22)], 39, 3.0, vec![22.0], 17.0),
            (vec![(9.0, 0.0, UNCERTIFIED, 7)], 10, 3.0, vec![9.0], 1.0),
            (
                vec![(1.5, 0.0, CERTIFIED, 2), (-2.656741e-4, 1.5616e-13, UNCERTIFIED, 3)],
                6,
                1.0,
                vec![1.5, -2.656741e-4],
                4.5 + 2.656741e-4,
            ),
            (vec![(2.945, 1.0e-15, unread, 1)], 3, 2.0, vec![2.945], 0.055),
        ];
        for (blocks, p, mp, admitted, total) in cases {
            let raw: Vec<f64> = blocks.iter().map(|block| block.0).collect();
            let bands: Vec<f64> = blocks.iter().map(|block| block.1).collect();
            let bounds: Vec<EdfRankBound> = blocks.iter().map(|block| block.2.clone()).collect();
            let ranks: Vec<usize> = blocks.iter().map(|block| block.3).collect();
            let accounts = penalized_edf_bundle_within_bands(&raw, &bands, &bounds, &ranks, p, mp)
                .expect("traces inside their bands");
            let left: Vec<f64> =
                ranks.iter().zip(&admitted).map(|(&rank, trace)| rank as f64 - trace).collect();
            assert_eq!(accounts.penalty_block_trace, admitted);
            assert_eq!(accounts.edf_by_block, left);
            assert_eq!(accounts.rank_bound, bounds);
            let off = (accounts.edf_total - total).abs();
            assert!(off <= 4.0 * f64::EPSILON * p as f64, "{raw:?}: {}", accounts.edf_total);
        }
    }

    /// Such a trace has no value to publish, or its Hessian and its penalty were not one operator.
    /// The clamp once published 7.322 degrees of freedom for the second one here (#2901).
    #[test]
    fn a_trace_outside_its_rank_by_more_than_its_band_is_refused_2901() {
        let mut cases = vec![(-0.25, 0.125, CERTIFIED), (6.088685603962e4, 1.0e-9, CERTIFIED)];
        for raw in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            cases.extend([(raw, 189.0, CERTIFIED), (raw, 189.0, UNCERTIFIED)]);
        }
        for (raw, band, bound) in cases {
            let found = penalized_edf_bundle_within_bands(
                &[4.0, raw],
                &[1.0e-9, band],
                &[CERTIFIED, bound],
                &[10, 22],
                39,
                3.0,
            );
            let refused = matches!(
                found,
                Err(EstimationError::EdfTraceOutsideRank { block: 1, rank: 22, .. })
            );
            assert!(refused, "{raw} within {band}: {found:?}");
        }
    }

    #[test]
    #[should_panic(expected = "aligned 1:1 with the penalty blocks")]
    fn mismatched_traces_and_ranks_are_refused_not_zipped_short() {
        let bounds = [CERTIFIED, CERTIFIED];
        penalized_edf_bundle_within_bands(&[1.0, 2.0], &[0.0, 0.0], &bounds, &[3], 5, 0.0)
            .expect("the alignment assertion panics before any trace is admitted");
    }

    #[test]
    fn a_hessian_without_a_free_direction_certifies_with_finite_numbers() {
        let empty = Array2::<f64>::zeros((0, 0));
        let bound = numerical_rank_bound(empty.view(), empty.view(), 0, MemoryGovernor::global())
            .expect("nothing to factor");
        let expected = EdfRankCertificate::Numerical { smallest_pivot: 0.0, band: 0.0 };
        assert_eq!(bound, EdfRankBound::Certified(expected));
    }

    /// Also a semidefinite difference certifies, whose zero pivot a Cholesky factorization
    /// refuses. The double well of #2366 at its mode doesn't, and neither does `[[0, 1], [1, 0]]`,
    /// which takes a 2×2 pivot. The sparse factorization decides the same.
    #[test]
    fn a_block_certifies_where_the_hessian_is_above_its_penalty_2901() {
        let diagonal = Array2::from_diag(&array![5.0, 5.0, 1.0]);
        for (hessian, penalty, start, above) in [
            (array![[5.0, 1.0], [1.0, 3.0]], array![[4.0, 0.0], [0.0, 1.0]], 0, true),
            (array![[2.0, 1.0], [1.0, 2.0]], array![[1.0, 0.0], [0.0, 1.0]], 0, true),
            (array![[1.0]], array![[2.945]], 0, false),
            (array![[1.0, 1.0], [1.0, 1.0]], array![[1.0, 0.0], [0.0, 1.0]], 0, false),
            (diagonal.clone(), array![[4.0]], 0, true),
            (diagonal, array![[4.0]], 2, false),
        ] {
            let governor = MemoryGovernor::global();
            let dense = numerical_rank_bound(hessian.view(), penalty.view(), start, governor)
                .expect("a dense factorization");
            match dense {
                EdfRankBound::Certified(EdfRankCertificate::Numerical { smallest_pivot, band }) => {
                    assert!(above && smallest_pivot >= 0.0, "{hessian}: {smallest_pivot}");
                    assert!(band > 0.0 && band <= 1.0e-12, "{hessian}: {band:e}");
                }
                EdfRankBound::Uncertified { smallest_pivot, band } => {
                    assert!(!above && smallest_pivot < -band, "{hessian}: {smallest_pivot}");
                }
                other => panic!("{hessian}: {other:?}"),
            }
            let p = hessian.nrows();
            let upper: Vec<_> = lower_triangle(p)
                .map(|(i, j)| faer::sparse::Triplet::new(j, i, hessian[[i, j]]))
                .collect();
            let sparse = faer::sparse::SparseColMat::try_new_from_triplets(p, p, &upper)
                .expect("a sparse Hessian");
            let sparse = sparse_numerical_rank_bound(&sparse, penalty.view(), start, governor)
                .expect("a sparse factorization");
            assert_eq!(sparse.is_certified(), above, "{hessian}: {sparse:?}");
        }
    }
}
