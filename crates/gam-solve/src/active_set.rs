use crate::estimate::EstimationError;
use faer::Side;
use gam_linalg::faer_ndarray::{
    FaerArrayView, FaerCholesky, FaerSvd, col_piv_qr_solve_lstsq,
};
use gam_linalg::gram_schmidt::ReorthogonalizedRowBasis;
use gam_linalg::decompose::pseudo_inverse_solve;
use gam_linalg::matrix::symmetrize_in_place;
use gam_linalg::roundoff::resolved_singular_count;
use gam_linalg::utils::array_is_finite;
use gam_math::sparse_grid::CompensatedSum;
use gam_problem::{ConstraintSet, LinearInequalityConstraints};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, s};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Primal-feasibility tolerance the inequality-constrained active-set Newton
/// solver guarantees on its returned iterate, measured in the unit-normalized
/// constraint-row metric `(b_i − a_i·β)/‖a_i‖` that
/// [`ConstraintSet::max_scaled_violation`] computes.
///
/// The solver accepts a step when the worst scaled violation is at or below
/// this threshold (see the acceptance gate in
/// `solve_linear_constrained_newton_step` and the KKT diagnostics in
/// `compute_constraint_kkt_diagnostics`).
///
/// The definition lives with the metric, in `gam_problem::constraint_set`, and
/// is re-exported here under the solver-facing name so that the tolerance and
/// the quantity it bounds cannot drift apart. Every gate, validator and step
/// rule that decides "is this feasible" must reference this one value; four
/// sites once re-spelled the literal `1e-8` beside it and one step rule
/// demanded exact feasibility instead (gam#2719).
pub use gam_problem::PRIMAL_FEASIBILITY_TOL as ACTIVE_SET_PRIMAL_FEASIBILITY_TOL;

/// Scaled slack tolerance for membership in an active working face.
///
/// This is intentionally tighter than the public primal-feasibility contract:
/// a row may be numerically feasible without being an equality at the current
/// point. Warm-start and terminal face provenance both use this value so a QP
/// endpoint row cannot remain active after globalization accepts an interior
/// subsegment of the endpoint chord.
pub const ACTIVE_SET_WORKING_FACE_TOL: f64 = 1e-10;

/// Stationarity tolerance for the strong-KKT acceptance gate: the projected
/// (working-set) gradient residual ‖∇L − Aᵀλ‖∞, either absolute or relative to
/// `max(1, ‖∇L‖∞)`, must fall below this to certify a constrained stationary
/// point. Matched against `ACTIVE_SET_KKT_COMPLEMENTARITY_TOL` so both KKT
/// residual channels are certified at compatible scales. The metric projection
/// compares only the part of that residual above its componentwise roundoff
/// floor (`stationarity_roundoff_excess`, #1561).
const ACTIVE_SET_KKT_STATIONARITY_TOL: f64 = 2e-6;

/// Complementarity-slackness tolerance for the KKT acceptance gate:
/// `max_i |λ_i · slack_i|` must fall below this for the
/// active-inactive partition to be consistent.
pub(crate) const ACTIVE_SET_KKT_COMPLEMENTARITY_TOL: f64 = 1e-6;

/// Dual-feasibility tolerance for the KKT acceptance gate: every working-set
/// multiplier must satisfy `λ_i ≥ −ACTIVE_SET_KKT_DUAL_FEASIBILITY_TOL` (a
/// strictly-negative multiplier means the constraint should be released).
const ACTIVE_SET_KKT_DUAL_FEASIBILITY_TOL: f64 = 1e-8;

/// KKT diagnostics for inequality-constrained Newton subproblems.
///
/// Constraints are represented as `A * beta >= b` in the same coefficient
/// coordinate system as the returned `beta`.
///
/// **Invariants** (held by all producers; not enforced at consumer boundary):
/// - `n_active <= n_constraints` (a row cannot be active twice).
/// - All four residual components (`primal_feasibility`, `dual_feasibility`,
///   `complementarity`, `stationarity`) are `>= 0.0` and finite.
/// - `active_tolerance >= 0.0` and finite.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConstraintKktDiagnostics {
    /// Number of inequality rows.
    pub n_constraints: usize,
    /// Number of rows considered active (`slack <= active_tolerance`).
    pub n_active: usize,
    /// Maximum primal feasibility violation: `max_i max(0, b_i - a_i^T beta)`.
    pub primal_feasibility: f64,
    /// Maximum dual feasibility violation: `max_i max(0, -lambda_i)`.
    pub dual_feasibility: f64,
    /// Maximum complementarity residual: `max_i |lambda_i * slack_i|`.
    pub complementarity: f64,
    /// Stationarity residual: `||grad - A^T lambda||_inf`.
    pub stationarity: f64,
    /// Tolerance used to classify active constraints from slacks.
    pub active_tolerance: f64,
    /// `true` when the cone projector REFUSED rather than returning
    /// multipliers, so `lambda` was never computed and `stationarity` is the
    /// raw gradient by default rather than by measurement.
    ///
    /// Without this, a refusal is indistinguishable from an answer of exactly
    /// zero: both leave `lambda = 0`, both make `stationarity == ‖grad‖∞`, and
    /// both print `stat_rel = 1.000e0`. #2601 reports precisely that on a
    /// fully active convexity face, and the two readings call for opposite
    /// responses — a genuine `λ = 0` says the point is not stationary, while a
    /// refusal says nothing was measured at all.
    #[serde(default)]
    pub cone_projection_refused: bool,
    /// The natural scale of the gradient at `beta`: the magnitude of the
    /// operands whose cancellation forms it (for a P-IRLS gradient
    /// `g = S_λβ − score`, `‖score‖₂ + ‖S_λβ‖₂`), supplied by the caller that
    /// formed `g`. Every gradient-unit channel (stationarity, a negative
    /// multiplier, `|λ·slack|`) is certified relative to this scale and only
    /// relative to it (`exceeds_at_gradient_scale`).
    ///
    /// The scale is the OPERANDS', not `‖g‖∞` itself: rescaling the objective
    /// by `c` scales the operands, `g` and `λ` by `c` and leaves the minimizer
    /// unchanged, so the ratio is invariant, and it stays small at a genuine
    /// optimum where `g` cancels. `‖g‖∞` would read the ratio of an interior
    /// optimum's own gradient to itself, `1`. A converged constrained optimum
    /// of the profiled REML latent objective carries an O(n) residual (issue
    /// #879), so no absolute bar is reachable there; the inner solver and the
    /// outer validation gate
    /// [`crate::estimate::reml::outer_eval`]`::enforce_constraint_kkt` read this
    /// one field, so the two stop on the same contract (issue #989). Defaults
    /// to `0.0` when deserialized from a model saved before this field existed,
    /// which certifies only an exactly zero residual.
    #[serde(default)]
    pub gradient_scale: f64,
}

impl ConstraintKktDiagnostics {
    /// The note a rendered KKT verdict must carry when the cone projector
    /// REFUSED instead of returning multipliers.
    ///
    /// `stationarity` is `‖grad − Aᵀλ‖∞`. On a refusal `λ` was never computed,
    /// so the number reported in that slot is the raw gradient BY DEFAULT rather
    /// than by measurement — and two failures with opposite remedies then render
    /// identically: a computed `λ = 0` says this point is not stationary, a
    /// refusal says nothing was projected at all.
    ///
    /// [`Self::cone_projection_refused`] has recorded which since #2601, and
    /// until this accessor existed every reader of the numbers dropped it — the
    /// outer REML gate's `ParameterConstraintViolation` and the post-fit
    /// feasibility audit's `KKT[...]` suffix both rendered `stat` with no way to
    /// say whether it had been projected. A flag that cannot change what anyone
    /// sees is not a diagnostic.
    ///
    /// Returns the separator too, so a non-refusal contributes nothing rather
    /// than a dangling one.
    pub fn cone_projection_note(&self) -> &'static str {
        if self.cone_projection_refused {
            "; cone_projection=REFUSED (no multipliers computed: stat is the UNPROJECTED gradient, \
             not a residual)"
        } else {
            ""
        }
    }
}

/// Inf-norm `‖v‖∞`, the norm every KKT residual is measured in.
fn gradient_inf_norm(gradient: &Array1<f64>) -> f64 {
    gradient.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()))
}

/// Least-squares `min_z ‖A z − b‖`: column-pivoted QR, or the minimum-norm
/// solution of a wide `A`, on which faer's `solve_lstsq` panics.
fn least_squares(a: &Array2<f64>, b: &Array1<f64>) -> Option<Array1<f64>> {
    let rhs = b.view().insert_axis(Axis(1));
    let solution = if a.ncols() <= a.nrows() {
        let solved = col_piv_qr_solve_lstsq(
            FaerArrayView::new(a).as_ref(),
            FaerArrayView::new(&rhs).as_ref(),
        );
        Array1::from_shape_fn(a.ncols(), |column| solved[(column, 0)])
    } else {
        pseudo_inverse_solve(a.view(), rhs)
            .ok()?
            .remove_axis(Axis(1))
    };
    array_is_finite(&solution).then_some(solution)
}

/// How much of a refused stationarity residual is even *closable* by a
/// multiplier, and how much is not.
///
/// The KKT stationarity residual `‖grad − Aᵀλ‖∞` is one number, and on its own
/// it cannot distinguish two completely different failures:
///
/// * **Unreachable** — the residual has a component ORTHOGONAL to
///   `span(A_activeᵀ)`. No multiplier vector, of any sign, can remove it: the
///   iterate is non-stationary along a direction the constraints do not touch,
///   i.e. the inner solve simply has not converged.
/// * **Blocked** — the residual lies inside `span(A_activeᵀ)` but cannot be
///   written with `λ ≥ 0`. The point is stationary in the free directions and
///   is pressed against the WRONG side of the cone; the working face is wrong,
///   not the convergence.
///
/// Reported only where a verdict is actually rendered (the refusal message), so
/// the O(rank · n_active · p) orthogonalization never runs on the hot path.
/// Returns `(unreachable_inf, blocked_inf)`; `None` when the geometry cannot be
/// formed (dimension mismatch, no active rows).
pub(crate) fn stationarity_residual_reachability(
    beta: &Array1<f64>,
    gradient: &Array1<f64>,
    constraints: &LinearInequalityConstraints,
) -> Option<(f64, f64)> {
    let p = constraints.a.ncols();
    if beta.len() != p || gradient.len() != p {
        return None;
    }
    let face = active_face(beta, constraints)?;
    if face.active_idx.is_empty() {
        // Every direction is free: the whole residual is unreachable.
        let inf = gradient_inf_norm(gradient);
        return Some((inf, 0.0));
    }
    let (_, lambda_active) =
        project_stationarity_residual_on_constraint_cone(gradient, &face.a_active)?;
    let mut residual = gradient.to_owned();
    for (r, &value) in lambda_active.iter().enumerate() {
        if value != 0.0 {
            residual.scaled_add(-value, &face.a_active.row(r));
        }
    }

    // The unreachable part is the residual's component orthogonal to the active
    // ROW space. The face rows' thin SVD gives that row space at its own rounding
    // band, and `null_space_of_rows` completes the orthonormal complement `Z`, so
    // the component is `Z Zᵀ r` with no cutoff on how short a reduced row may be
    // (#2469).
    let (_, complement) = null_space_of_rows(&face.a_active)?;
    let orthogonal = complement.dot(&complement.t().dot(&residual));
    let unreachable = gradient_inf_norm(&orthogonal);
    let in_row_space = &residual - &orthogonal;
    Some((unreachable, gradient_inf_norm(&in_row_space)))
}

/// The active face at `beta`: per-row-scaled inequalities, their slacks, the
/// indices considered active, and the gathered active rows.
///
/// One derivation shared by [`compute_constraint_kkt_diagnostics`] and
/// [`stationarity_residual_reachability`], so the reported reachability split
/// can never describe a different face than the residual it explains.
pub(crate) struct ActiveFace {
    a_scaled: Array2<f64>,
    slack: Array1<f64>,
    primal_feasibility: f64,
    pub(crate) active_idx: Vec<usize>,
    pub(crate) a_active: Array2<f64>,
}

/// The unit-scaled rows of the constraints that BIND at `(beta, gradient)`:
/// primal-active rows whose multiplier in the Moreau cone projection of the
/// gradient is strictly positive. `k × p`, `k` possibly zero; `None` on a width
/// mismatch or when the projection refuses.
///
/// This is the face an exact Newton refinement of a constrained KKT point has
/// to stay on: with the binding multipliers carried by `∇L − Aᵀλ`, the residual
/// that is left to zero lives in `null(A_binding)`, so the refinement step is
/// the Newton step of the objective restricted to that null space.
///
/// A primal-active row with a zero multiplier is not part of the KKT face: the
/// stationarity residual it leaves is the full gradient component along its
/// normal, and a Newton step confined to that row's face cannot remove it.
/// Treating the row as free lets the refinement move along its normal — inward
/// when the objective wants to leave the boundary — while the caller's primal
/// feasibility check still refuses any step that would cross it.
pub fn binding_constraint_rows(
    beta: &Array1<f64>,
    gradient: &Array1<f64>,
    constraints: &LinearInequalityConstraints,
) -> Option<Array2<f64>> {
    let face = active_face(beta, constraints)?;
    let p = constraints.a.ncols();
    if face.active_idx.is_empty() || gradient.len() != p {
        return Some(Array2::<f64>::zeros((0, p)));
    }
    let (_, lambda_active) =
        project_stationarity_residual_on_constraint_cone(gradient, &face.a_active)?;
    let keep: Vec<usize> = (0..face.active_idx.len())
        .filter(|&row| lambda_active.get(row).is_some_and(|value| *value > 0.0))
        .collect();
    let mut rows = Array2::<f64>::zeros((keep.len(), p));
    for (position, &row) in keep.iter().enumerate() {
        rows.row_mut(position).assign(&face.a_active.row(row));
    }
    Some(rows)
}


/// Orthonormal basis `Z` (`p × (p − rank)`) of the complement of the row space
/// spanned by the first `rank` rows of `vt` (orthonormal rows, `p` columns), by
/// pivoted Gram-Schmidt of the standard axes. The columns of `residual` are every
/// axis's component outside the span collected so far, i.e. the columns of the
/// projector onto that span's complement, whose squared Frobenius norm is the
/// complement's dimension `d ≥ 1`. The longest column therefore has squared norm
/// at least `d/p ≥ 1/p`, so taking it fills all `p − rank` columns without a
/// cutoff on how short an accepted residual may be (#2469).
pub(crate) fn null_space_complement(vt: &Array2<f64>, rank: usize) -> Option<Array2<f64>> {
    fn deflate(residual: &mut Array2<f64>, unit: ArrayView1<'_, f64>) {
        let coefficients = unit.dot(&*residual);
        for (row, &component) in unit.iter().enumerate() {
            residual.row_mut(row).scaled_add(-component, &coefficients);
        }
    }
    let p = vt.ncols();
    let nullity = p.checked_sub(rank)?;
    if rank > vt.nrows() {
        return None;
    }
    let mut residual = Array2::<f64>::eye(p);
    for i in 0..rank {
        deflate(&mut residual, vt.row(i));
    }
    let mut z = Array2::<f64>::zeros((p, nullity));
    for col in 0..nullity {
        let (pivot, squared_norm) = (0..p)
            .map(|axis| (axis, residual.column(axis).dot(&residual.column(axis))))
            .fold((0usize, 0.0_f64), |best, candidate| {
                if candidate.1 > best.1 {
                    candidate
                } else {
                    best
                }
            });
        if !(squared_norm > 0.0) {
            return None;
        }
        let unit = residual.column(pivot).to_owned() / squared_norm.sqrt();
        deflate(&mut residual, unit.view());
        z.column_mut(col).assign(&unit);
    }
    Some(z)
}

/// Numerical rank and orthonormal null basis of a `k × p` row set: the thin SVD's
/// right singular vectors give the row space at [`svd_rank`], and
/// [`null_space_complement`] completes its orthonormal complement. `None` when the
/// SVD fails.
pub(crate) fn null_space_of_rows(rows: &Array2<f64>) -> Option<(usize, Array2<f64>)> {
    let (_, singular, vt_opt) = rows.svd(false, true).ok()?;
    let vt = vt_opt?;
    let rank = resolved_singular_count(&singular, rows.nrows(), rows.ncols(), 0.0);
    Some((rank, null_space_complement(&vt, rank)?))
}

/// Orthonormal basis of the directions the rows active at `beta` leave free, or `None`
/// where no row binds.
pub(crate) fn free_basis_of_active_rows(
    beta: &Array1<f64>,
    constraints: &LinearInequalityConstraints,
) -> Option<Array2<f64>> {
    let face = active_face(beta, constraints)?;
    if face.active_idx.is_empty() {
        return None;
    }
    let (rank, free) = null_space_of_rows(&face.a_active)?;
    (rank > 0).then_some(free)
}

/// Whether a row whose unit-normalized slack is `scaled_slack` is active: the
/// ONE activity rule of the inequality system, at the resolution the solver
/// publishes for feasibility ([`ACTIVE_SET_PRIMAL_FEASIBILITY_TOL`]). A
/// per-coordinate lower bound is the unit row `β_i ≥ lb_i`, so the P-IRLS box
/// path reads this same rule for its bounds (#3180).
pub(crate) fn row_is_active(scaled_slack: f64) -> bool {
    scaled_slack <= ACTIVE_SET_PRIMAL_FEASIBILITY_TOL
}

pub(crate) fn active_face(
    beta: &Array1<f64>,
    constraints: &LinearInequalityConstraints,
) -> Option<ActiveFace> {
    let m = constraints.a.nrows();
    let p = constraints.a.ncols();
    if beta.len() != p {
        return None;
    }
    // Measure feasibility in the *scaled* (geometric) coordinate system the
    // solver's tolerance is expressed in — see the note in
    // `compute_constraint_kkt_diagnostics`.
    let mut a_scaled = constraints.a.clone();
    let mut b_scaled = constraints.b.clone();
    for i in 0..m {
        let n_i = constraints.a.row(i).dot(&constraints.a.row(i)).sqrt();
        if n_i > 0.0 {
            let inv = 1.0 / n_i;
            a_scaled.row_mut(i).mapv_inplace(|v| v * inv);
            b_scaled[i] *= inv;
        }
    }
    let mut slack = Array1::<f64>::zeros(m);
    let mut primal_feasibility: f64 = 0.0;
    for i in 0..m {
        let s_i = a_scaled.row(i).dot(beta) - b_scaled[i];
        slack[i] = s_i;
        primal_feasibility = primal_feasibility.max((-s_i).max(0.0));
    }
    let active_idx: Vec<usize> = (0..m).filter(|&i| row_is_active(slack[i])).collect();
    let mut a_active = Array2::<f64>::zeros((active_idx.len(), p));
    for (r, &idx) in active_idx.iter().enumerate() {
        a_active.row_mut(r).assign(&a_scaled.row(idx));
    }
    Some(ActiveFace {
        a_scaled,
        slack,
        primal_feasibility,
        active_idx,
        a_active,
    })
}

/// Primal feasibility `max_i max(−s_i, 0)` of `beta` on unit-normalized rows,
/// the one KKT channel that needs no gradient. Infinite when `beta` does not
/// match the constraint width, so a mismatch is never feasible.
pub(crate) fn constraint_primal_feasibility(
    beta: &Array1<f64>,
    constraints: &LinearInequalityConstraints,
) -> f64 {
    active_face(beta, constraints).map_or(f64::INFINITY, |face| face.primal_feasibility)
}

/// KKT diagnostics of `(beta, gradient)` on `constraints`. `gradient_scale` is
/// the natural scale of `gradient`, the magnitude of the operands that formed
/// it; see [`ConstraintKktDiagnostics::gradient_scale`].
pub(crate) fn compute_constraint_kkt_diagnostics(
    beta: &Array1<f64>,
    gradient: &Array1<f64>,
    gradient_scale: f64,
    constraints: &LinearInequalityConstraints,
) -> ConstraintKktDiagnostics {
    let m = constraints.a.nrows();
    let active_tolerance = ACTIVE_SET_PRIMAL_FEASIBILITY_TOL;

    // Feasibility is measured in the *scaled* (geometric) coordinate system the
    // solver's tolerance is expressed in — see `active_face`, which owns that
    // derivation for this function and for
    // [`stationarity_residual_reachability`].
    let p = constraints.a.ncols();
    let Some(ActiveFace {
        a_scaled,
        slack,
        primal_feasibility,
        active_idx,
        a_active,
    }) = active_face(beta, constraints)
    else {
        // `beta` does not match the constraint system's coefficient width. No
        // face can be formed, so no KKT claim can be made: report the raw
        // gradient and an empty active set rather than inventing one.
        return ConstraintKktDiagnostics {
            n_constraints: m,
            n_active: 0,
            primal_feasibility: f64::INFINITY,
            dual_feasibility: 0.0,
            complementarity: 0.0,
            stationarity: gradient_inf_norm(gradient),
            active_tolerance,
            cone_projection_refused: false,
            gradient_scale,
        };
    };

    let mut lambda = Array1::<f64>::zeros(m);
    let mut cone_projection_refused = false;
    if !active_idx.is_empty() {
        match project_stationarity_residual_on_constraint_cone(gradient, &a_active) {
            Some((_, lambda_active)) => {
                for (r, &idx) in active_idx.iter().enumerate() {
                    lambda[idx] = lambda_active[r];
                }
            }
            None => cone_projection_refused = true,
        }
    }

    let mut dual_feasibility: f64 = 0.0;
    let mut complementarity: f64 = 0.0;
    for i in 0..m {
        dual_feasibility = dual_feasibility.max((-lambda[i]).max(0.0));
        complementarity = complementarity.max((lambda[i] * slack[i]).abs());
    }
    let stationarity = {
        let mut resid = gradient.to_owned();
        resid -= &a_scaled.t().dot(&lambda);
        resid.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()))
    };

    ConstraintKktDiagnostics {
        n_constraints: m,
        n_active: active_idx.len(),
        primal_feasibility,
        dual_feasibility,
        complementarity,
        stationarity,
        active_tolerance,
        cone_projection_refused,
        gradient_scale,
    }
}

/// Operator-native Lawson–Hanson projection onto a finitely generated cone.
///
/// `row_values(r)` returns every raw row product `A r`; `gather_rows(ids)`
/// materializes only the named rows. The passive set of an NNLS solution has
/// at most coefficient-space rank, so a factored cone can scan millions of
/// generators while gathering only `O(p²)` storage. Entering rows use ascending
/// original row id as the exact-tie break, so the unique projection is
/// independent of warm-start history.
///
/// Returns the multipliers `λ ≥ 0` in original row units (only the positive
/// ones) and the residual `r = target − Σ λᵢ aᵢ`. The residual has passed the
/// polarity check: every row satisfies `aᵢ·r ≤ ρ‖aᵢ‖`, where
/// `ρ = γ_p‖r‖ + ‖band‖`, `band_j = accumulation_band(k + 1, |target_j| +
/// Σ λᵢ|a_ij|)` and `k` is the size of the passive set. `None` means the
/// projection could not be certified.
///
/// Families use the same routine as a Stiemke oracle for separation (#4173).
/// Project `target = −Aᵀ𝟙` onto the cone. The negated residual `z = −r` then
/// satisfies `A z ≥ 0` up to `ρ‖aᵢ‖`, and the exact projection has
/// `‖z‖² = 𝟙ᵀA z` (Moreau: the residual is orthogonal to the projection). So a
/// nonzero `z` is a direction no row can oppose, and `z = 0` means some
/// strictly positive combination of the rows is zero.
pub fn nonnegative_cone_projection_by_rows<RowValues, GatherRows>(
    row_norms: &[f64],
    target: &Array1<f64>,
    row_values: RowValues,
    gather_rows: GatherRows,
) -> Option<(Vec<(usize, f64)>, Array1<f64>)>
where
    RowValues: Fn(&Array1<f64>) -> Option<Array1<f64>>,
    GatherRows: Fn(&[usize]) -> Option<Array2<f64>>,
{
    let p = target.len();
    let m = row_norms.len();
    if m == 0 {
        return Some((Vec::new(), target.clone()));
    }
    if target.iter().any(|v| !v.is_finite())
        || row_norms
            .iter()
            .any(|norm| !norm.is_finite() || *norm < 0.0)
    {
        return None;
    }
    let target_inf = target.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if target_inf == 0.0 {
        return Some((Vec::new(), target.clone()));
    }
    // The resolution of a unit correlation `wᵢ = âᵢ·r` at the current residual
    // (#2469). The raw product `aᵢ·r` sums `p` rounded terms, so it errs by at most
    // `γ_p·Σ_j|a_ij·r_j| ≤ γ_p·‖aᵢ‖·‖r‖` (Cauchy–Schwarz). The residual is itself
    // known only to its band, which moves the product by at most `‖aᵢ‖·‖band‖`.
    // Divided by `‖aᵢ‖`, a correlation is resolved above `γ_p·‖r‖ + ‖band‖`. The
    // division by the computed norm is second order. A passive coefficient moves
    // the residual by `λ̂_j·âⱼ`, so one at or below the same resolution changes it by
    // less than the arithmetic resolves.
    let resolution = |residual: &Array1<f64>, band: &Array1<f64>| {
        gam_math::roundoff::accumulation_growth(p) * residual.dot(residual).sqrt()
            + band.dot(band).sqrt()
    };

    let mut lambda_unit = Array1::<f64>::zeros(m);
    let mut passive: Vec<usize> = Vec::new();
    let mut in_passive = vec![false; m];
    let mut residual = target.clone();
    // The rounding band each residual entry is known to. The initial residual is
    // the exact input, so its band is zero.
    let mut residual_band = Array1::<f64>::zeros(p);
    // Rows whose trial coefficient collapsed to zero at the current residual;
    // re-eligible as soon as the residual moves. Prevents an add/drop loop on
    // exactly degenerate geometry.
    let mut banned = vec![false; m];

    let solve_passive = |passive: &[usize]| -> Option<Array1<f64>> {
        let k = passive.len();
        let mut design = Array2::<f64>::zeros((p, k));
        let rows = gather_rows(passive)?;
        if rows.nrows() != k || rows.ncols() != p || rows.iter().any(|value| !value.is_finite()) {
            return None;
        }
        for (col, &row) in passive.iter().enumerate() {
            let norm = row_norms[row];
            if !(norm > 0.0) {
                return None;
            }
            design.column_mut(col).assign(&(&rows.row(col) / norm));
        }
        least_squares(&design, target)
    };

    // Termination is structural, with no step count (#2469):
    // - Between residual moves, every outer step takes its entering row out of the
    //   eligible set, into the passive set or banned, and the inner loop bans every
    //   row it drops. So at most `m` steps pass before the residual moves or no row
    //   is eligible.
    // - Every residual move decreases the objective, so exact Lawson–Hanson never
    //   holds the same passive set at two moves. A repeat is rounding-level
    //   cycling, and the loop stops there, leaving the verdict to the terminal
    //   polarity check. There are finitely many passive sets.
    let mut passive_sets_at_moves: HashSet<Vec<usize>> = HashSet::new();
    loop {
        // Most-ascent candidate among non-passive, non-banned rows.
        let values = row_values(&residual)?;
        if values.len() != m || values.iter().any(|value| !value.is_finite()) {
            return None;
        }
        let entering_floor = resolution(&residual, &residual_band);
        let mut best: Option<(usize, f64)> = None;
        for i in 0..m {
            if in_passive[i] || banned[i] || row_norms[i] <= 0.0 {
                continue;
            }
            let w = values[i] / row_norms[i];
            if w > entering_floor && best.map(|(_, best_w)| w > best_w).unwrap_or(true) {
                best = Some((i, w));
            }
        }
        let Some((entering, _)) = best else {
            break;
        };
        passive.push(entering);
        in_passive[entering] = true;

        // Each inner step either accepts, stops as stuck, or drops at least one
        // passive row, so it ends within `passive.len()` steps.
        let coefficient_floor = entering_floor;
        let mut inner_ok = false;
        loop {
            let Some(z) = solve_passive(&passive) else {
                return None;
            };
            let min_z = z.iter().copied().fold(f64::INFINITY, f64::min);
            if min_z > coefficient_floor {
                for (pos, &row) in passive.iter().enumerate() {
                    lambda_unit[row] = z[pos];
                }
                inner_ok = true;
                break;
            }
            // Interpolate toward z until the first coefficient hits zero,
            // then drop every zeroed row from the passive set.
            let mut alpha = 1.0_f64;
            for (pos, &row) in passive.iter().enumerate() {
                if z[pos] <= coefficient_floor {
                    let current = lambda_unit[row];
                    let denom = current - z[pos];
                    if denom > 0.0 {
                        alpha = alpha.min((current / denom).clamp(0.0, 1.0));
                    } else {
                        alpha = 0.0;
                    }
                }
            }
            for (pos, &row) in passive.iter().enumerate() {
                lambda_unit[row] += alpha * (z[pos] - lambda_unit[row]);
            }
            let mut retained = Vec::with_capacity(passive.len());
            for &row in &passive {
                if lambda_unit[row] > coefficient_floor {
                    retained.push(row);
                } else {
                    lambda_unit[row] = 0.0;
                    in_passive[row] = false;
                    // The row failed at THIS residual; ban it until the
                    // residual moves so a degenerate add/drop pair cannot
                    // cycle within one outer round.
                    banned[row] = true;
                }
            }
            if retained.len() == passive.len() {
                // Nothing dropped despite a non-positive trial coefficient:
                // numerically stuck; stop refining this passive set.
                inner_ok = true;
                for (pos, &row) in passive.iter().enumerate() {
                    lambda_unit[row] = z[pos].max(0.0);
                }
                break;
            }
            passive = retained;
            if passive.is_empty() {
                break;
            }
        }
        // Refresh the residual. Movement beyond the rounding of both residuals
        // re-enables banned rows. Each refreshed entry `target_i − Σ_r c_r·a_ri` is
        // a `passive.len() + 1`-term accumulation, known only to the accumulation
        // band of its absolute sum, and the previous residual carries its own band.
        // A change inside their sum is arithmetic, and re-enabling on it would let
        // a degenerate add/drop pair cycle at rounding (#2469).
        let mut fitted = Array1::<f64>::zeros(p);
        let mut fitted_absolute = Array1::<f64>::zeros(p);
        let passive_rows = gather_rows(&passive)?;
        if passive_rows.nrows() != passive.len()
            || passive_rows.ncols() != p
            || passive_rows.iter().any(|value| !value.is_finite())
        {
            return None;
        }
        for (position, &row) in passive.iter().enumerate() {
            let coefficient = lambda_unit[row] / row_norms[row];
            fitted.scaled_add(coefficient, &passive_rows.row(position));
            fitted_absolute.scaled_add(
                coefficient.abs(),
                &passive_rows.row(position).mapv(f64::abs),
            );
        }
        let new_residual = target - &fitted;
        let new_band = Array1::from_iter((0..p).map(|axis| {
            gam_linalg::roundoff::accumulation_band(
                passive.len() + 1,
                target[axis].abs() + fitted_absolute[axis],
            )
        }));
        let moved = (0..p).any(|axis| {
            (new_residual[axis] - residual[axis]).abs() > new_band[axis] + residual_band[axis]
        });
        residual = new_residual;
        residual_band = new_band;
        if moved {
            banned.iter_mut().for_each(|b| *b = false);
            let mut passive_set = passive.clone();
            passive_set.sort_unstable();
            if !passive_sets_at_moves.insert(passive_set) {
                break;
            }
        } else if !inner_ok {
            break;
        }
    }

    // Exact Moreau/KKT exit: the residual must lie in the polar cone, i.e.
    // every unit generator has non-positive correlation, resolved at the same
    // band used for entering. This distinguishes normal Lawson–Hanson
    // termination from a stop on a repeated passive set. A non-polar iterate is
    // not a projection and must never reach a stationarity certificate or
    // projected-gradient direction.
    let final_values = row_values(&residual)?;
    let polar_floor = resolution(&residual, &residual_band);
    if final_values.len() != m
        || final_values.iter().any(|value| !value.is_finite())
        || (0..m)
            .any(|row| row_norms[row] > 0.0 && final_values[row] / row_norms[row] > polar_floor)
    {
        return None;
    }

    let multipliers: Vec<(usize, f64)> = passive
        .into_iter()
        .filter_map(|row| {
            let lambda = lambda_unit[row] / row_norms[row];
            (lambda > 0.0).then_some((row, lambda))
        })
        .collect();
    if multipliers.iter().any(|(_, value)| !value.is_finite()) || !array_is_finite(&residual) {
        return None;
    }
    Some((multipliers, residual))
}

/// Lawson–Hanson nonnegative least squares onto a dense finitely generated
/// cone.
///
/// Solves `min_{λ ≥ 0} ‖rowsᵀ λ − target‖₂` for a row block `rows` (`m × p`,
/// original row units) and returns `(λ, projected)` with
/// `projected = target − rowsᵀ λ`. By the Moreau decomposition `rowsᵀ λ` is
/// the Euclidean projection of `target` onto the cone generated by the rows,
/// so `projected` is the projection onto that cone's polar.
///
/// This is the existence-form dual-feasibility certificate for degenerate
/// working faces: multipliers on a rank-deficient face are non-unique, and
/// any single reconstruction (KKT least-squares, per-group attribution) can
/// carry huge canceling ± components — reporting `dual ≫ 0` at a point where
/// a different `λ ≥ 0` closes stationarity exactly (#2298 survival
/// monotonicity faces, #979 CTN Khatri–Rao faces). NNLS answers the right
/// question: does ANY nonnegative multiplier close stationarity?
///
/// Rows are unit-normalized internally so pivot ordering and tolerances are
/// scale-invariant; the returned `λ` is in original row units. Zero rows
/// carry `λ = 0`. Classic LH terminates after finitely many passive-set
/// changes. Here a passive set repeated at a residual move ends the loop
/// structurally, with no step count, and the terminal full-row polarity check
/// refuses rather than returning a non-KKT iterate (#2469).
pub(crate) fn nonnegative_cone_multipliers(
    rows: &Array2<f64>,
    target: &Array1<f64>,
) -> Option<(Array1<f64>, Array1<f64>)> {
    let p = target.len();
    let m = rows.nrows();
    if rows.ncols() != p {
        return None;
    }
    let norms = row_norms(rows);
    let (sparse, projected) = nonnegative_cone_projection_by_rows(
        &norms,
        target,
        |residual| Some(rows.dot(residual)),
        |ids| {
            let mut gathered = Array2::<f64>::zeros((ids.len(), p));
            for (position, &row) in ids.iter().enumerate() {
                gathered.row_mut(position).assign(&rows.row(row));
            }
            Some(gathered)
        },
    )?;
    let mut lambda = Array1::<f64>::zeros(m);
    for (row, value) in sparse {
        lambda[row] = value;
    }
    Some((lambda, projected))
}

pub fn project_stationarity_residual_on_constraint_cone(
    residual: &Array1<f64>,
    active_a: &Array2<f64>,
) -> Option<(Array1<f64>, Array1<f64>)> {
    let p = residual.len();
    if active_a.ncols() != p {
        return None;
    }
    if active_a.nrows() == 0 {
        return Some((residual.clone(), Array1::zeros(0)));
    }
    // Projection onto a finitely generated cone IS nonnegative least squares
    // (Moreau): `projected = residual − Aᵀλ*` with
    // `λ* = argmin_{λ≥0} ‖residual − Aᵀλ‖`. Use that definition directly.
    // The former two-algorithm cascade first ran a primal working-set QP and
    // silently substituted Lawson–Hanson when it cycled. A stationarity
    // projector must be one deterministic map, not a success-dependent choice
    // between algorithms (#2432).
    nonnegative_cone_multipliers(active_a, residual).map(|(lambda, projected)| (projected, lambda))
}

pub(crate) fn feasible_point_for_linear_constraints(
    constraints: &LinearInequalityConstraints,
    p: usize,
) -> Option<Array1<f64>> {
    if constraints.a.ncols() != p
        || constraints.a.nrows() == 0
        || constraints.b.len() != constraints.a.nrows()
    {
        return None;
    }
    // `β = 0` satisfies `a_iᵀβ ≥ b_i` exactly when `b_i ≤ 0`, whatever the row's
    // scale, so the shortcut needs no band: when every row allows it, `β = 0` is
    // feasible and is the minimum-norm feasible point (#2469). A zero row with
    // `b_i > 0` admits no point at all.
    let mut zero_is_feasible = true;
    for i in 0..constraints.a.nrows() {
        if constraints.b[i] > 0.0 {
            if constraints.a.row(i).iter().all(|value| *value == 0.0) {
                return None;
            }
            zero_is_feasible = false;
        }
    }
    if zero_is_feasible {
        return Some(Array1::zeros(p));
    }

    let gram = constraints.a.dot(&constraints.a.t());
    // Rank tolerance: the `m × m` Gram's own SVD rounding band `m·ε·σ_max`. The candidate is
    // certified feasible below whichever directions this keeps, so no extra factor on the band
    // buys safety (#2469).
    let dual = pseudo_inverse_solve(gram.view(), constraints.b.view().insert_axis(Axis(1)))
        .ok()?
        .remove_axis(Axis(1));
    let beta = constraints.a.t().dot(&dual);
    if beta.len() != p || beta.iter().any(|v| !v.is_finite()) {
        return None;
    }
    // Accept on per-row GEOMETRIC slack (raw slack over ‖a_i‖), the same
    // scale-invariant metric and the same tolerance the active-set gates use.
    let feasible = (0..constraints.a.nrows()).all(|i| {
        let norm = constraints.a.row(i).dot(&constraints.a.row(i)).sqrt();
        if norm > 0.0 {
            (constraints.a.row(i).dot(&beta) - constraints.b[i]) / norm
                >= -ACTIVE_SET_PRIMAL_FEASIBILITY_TOL
        } else {
            constraints.b[i] <= 0.0
        }
    });
    if feasible { Some(beta) } else { None }
}

/// Strictly-interior margin (in per-row geometric / scaled-slack units) required
/// of the projected cold-start seed produced by
/// [`project_point_strictly_into_feasible_cone`]. Each constraint row is shifted
/// to `a_iᵀβ ≥ b_i + ACTIVE_SET_INTERIOR_SEED_MARGIN·‖a_i‖` so that, scaled by
/// `‖a_i‖`, every row of the returned seed has slack `≥` this margin. The value
/// is far above the active-set activation threshold (`tol_active = 1e-10`) so the
/// initial working set the QP step solver builds from the seed is **empty** — no
/// row is mistaken for "on the boundary" — yet small enough that the seed stays a
/// negligible distance from the data-driven projection it is derived from.
const ACTIVE_SET_INTERIOR_SEED_MARGIN: f64 = 1e-6;

/// The strictly-interior cold-start margin (scaled-slack units) that
/// [`project_point_strictly_into_feasible_cone`] guarantees on its returned
/// seed. Exposed so the P-IRLS seed builder can decide, on the same scale,
/// whether the current seed is already strictly interior (and may be used as-is)
/// or sits on / outside the cone boundary (and must be projected).
#[inline]
pub(crate) fn interior_seed_margin() -> f64 {
    ACTIVE_SET_INTERIOR_SEED_MARGIN
}

/// Project `point` to a *strictly interior* feasible point of the polyhedron
/// `{β : A·β ≥ b}`: the solution of `min_β ½‖β − point‖²` subject to the
/// margin-shifted system `A·β ≥ b + δ·‖a_i‖`, with `δ =
/// ACTIVE_SET_INTERIOR_SEED_MARGIN`.
///
/// This is the principled feasible cold-start seed for a shape-constrained
/// (convex / concave / monotone) smooth. It is qualitatively different from
/// `feasible_point_for_linear_constraints`, which returns the *minimum-norm*
/// feasible point — for a homogeneous cone (`b = 0`, as the second-difference
/// convexity / concavity constraints are) that minimum-norm point is the cone
/// **vertex** `β = 0` (a flat line) where every constraint row is tight. A
/// shape-constrained P-IRLS launched from that vertex hands the inner active-set
/// QP an all-rows-active working set (every row's slack is `0`), and the QP then
/// stalls on a degenerate, non-stationary face of the cone. The fit's success
/// then depends on whether a warm-start seed happens to drop it into the right
/// basin, so the same fit silently diverges (or aborts) between a cold and a
/// warm cache (#873).
///
/// Requiring a strictly-positive margin on every row makes the returned seed an
/// interior point: the QP step solver starts from an **empty** active set and
/// adds only the genuinely binding rows, converging to the certified constrained
/// stationary point regardless of cache state. The projection is the
/// identity-Hessian instance of [`solve_quadratic_with_linear_constraints`]
/// (`H = I`, `rhs = point` ⇒ minimizing `½‖β − point‖²`), so the interior seed is
/// also the *nearest* strictly-interior point to the supplied data-driven
/// `point` — it inherits whatever curvature `point` already carries. Returns
/// `None` if the constraints are malformed or the QP cannot certify a feasible
/// solution.
pub fn project_point_strictly_into_feasible_cone(
    point: &Array1<f64>,
    constraints: &LinearInequalityConstraints,
) -> Option<Array1<f64>> {
    const ANTIPARALLEL_COS_TOL: f64 = -1.0 + 1e-9;
    let p = point.len();
    let m = constraints.a.nrows();
    if constraints.a.ncols() != p || m == 0 || constraints.b.len() != m {
        return None;
    }
    let norms = row_norms(&constraints.a);
    // Anti-parallel rows bound one direction from both sides. A third of the width
    // keeps the shifted slab non-empty. A clamped boundary condition is such a pair
    // of zero width, `{rᵀβ ≥ t, −rᵀβ ≥ −t}`: it keeps no margin and stays tight.
    let mut margin = vec![ACTIVE_SET_INTERIOR_SEED_MARGIN; m];
    for i in 0..m {
        for j in (i + 1)..m {
            let scale = norms[i] * norms[j];
            if scale > 0.0
                && constraints.a.row(i).dot(&constraints.a.row(j)) <= ANTIPARALLEL_COS_TOL * scale
            {
                let width = -constraints.b[j] / norms[j] - constraints.b[i] / norms[i];
                let cap = (width / 3.0).max(0.0);
                margin[i] = margin[i].min(cap);
                margin[j] = margin[j].min(cap);
            }
        }
    }
    let shifted = Array1::from_shape_fn(m, |i| constraints.b[i] + margin[i] * norms[i]);
    let interior = LinearInequalityConstraints::new(constraints.a.clone(), shifted).ok()?;
    let (beta, _) = solve_quadratic_with_linear_constraints(
        &Array2::eye(p),
        point,
        point,
        &interior,
        None,
    )
    .ok()?;
    // The solver leaves each shifted row violated by at most
    // `ACTIVE_SET_PRIMAL_FEASIBILITY_TOL`, so a row keeps the rest of its margin.
    (0..m)
        .all(|i| {
            scaled_constraint_slack(&beta, constraints, i)
                >= margin[i] - ACTIVE_SET_PRIMAL_FEASIBILITY_TOL
        })
        .then_some(beta)
}

/// Euclidean norm of every row.
fn row_norms(rows: &Array2<f64>) -> Vec<f64> {
    rows.rows().into_iter().map(|row| row.dot(&row).sqrt()).collect()
}

/// Per-row signed scaled slack: `(a_i·beta - b_i) / ‖a_i‖`. A degenerate row
/// with `‖a_i‖ = 0` carries no direction, but it is NOT free of content: for
/// `b_i > 0` the row `0ᵀβ ≥ b_i` is unconditionally violated (−∞ slack), and
/// only for `b_i ≤ 0` is it vacuously satisfied (+∞ slack). Returning zero for
/// both let an impossible row report zero violation and pass every gate.
#[inline]
fn scaled_constraint_slack(
    beta: &Array1<f64>,
    constraints: &LinearInequalityConstraints,
    i: usize,
) -> f64 {
    let norm = constraints.a.row(i).dot(&constraints.a.row(i)).sqrt();
    if norm > 0.0 {
        (constraints.a.row(i).dot(beta) - constraints.b[i]) / norm
    } else if constraints.b[i] > 0.0 {
        f64::NEG_INFINITY
    } else {
        f64::INFINITY
    }
}

struct ActiveEqualityResidualCertificate {
    worst_row: usize,
    residual: f64,
    allowed: f64,
}

impl ActiveEqualityResidualCertificate {
    fn is_certified(&self) -> bool {
        self.residual.is_finite() && self.allowed.is_finite() && self.residual <= self.allowed
    }
}

/// Certify an active affine face in the normalized geometry in which it was
/// solved.
///
/// The bottom block is `a_i' d = r_i`. Its representable residual is governed
/// by the standard length-`p` dot-product roundoff bound
///
/// `gamma_(p+1) * (sum_j |a_ij d_j| + |r_i|)`,
///
/// where the extra operation is the final subtraction. This is a forward
/// equality certificate, not only the normwise backward-error certificate for
/// the whole (potentially very stiff) saddle system: an O(1e-8) equality drift
/// can be backward-stable against a huge Hessian block while still moving the
/// constrained quadratic by O(1e-3).
///
/// The bound also carries the scale at which `direction` was COMPUTED, not only
/// the scale of the products this row happens to sum. `direction` comes out of a
/// linear solve, so each component carries an absolute error of order
/// `eps·‖direction‖`, never `eps·|d_j|`: cancellation inside one row does not buy
/// that row a smaller input error. Bounding by `sum_j |a_ij d_j|` alone makes the
/// tolerance shrink with exactly the cancellation it exists to tolerate, and on a
/// degenerate face it shrinks below anything f64 can deliver. A factored cone
/// reaches that face routinely — when one coefficient block goes to zero, every
/// observation row over that block becomes tight while its products underflow, so
/// the row-local scale is ~1e-65 and the certificate demands an equality residual
/// no arithmetic can produce. The `‖a_i‖₁·‖direction‖_∞` term is that floor.
fn certify_active_equalities(
    active_a: &Array2<f64>,
    rhs: &Array1<f64>,
    direction: &Array1<f64>,
) -> ActiveEqualityResidualCertificate {
    let p = active_a.ncols();
    let m = active_a.nrows();
    let operations = p.saturating_add(1).max(1);
    let roundoff = operations as f64 * f64::EPSILON;
    let gamma = roundoff / (1.0 - roundoff);
    let direction_scale = direction
        .iter()
        .fold(0.0_f64, |acc, value| acc.max(value.abs()));
    let mut worst = ActiveEqualityResidualCertificate {
        worst_row: 0,
        residual: 0.0,
        allowed: 0.0,
    };
    let mut worst_ratio = 0.0_f64;
    for active_row in 0..m {
        let mut dot = CompensatedSum::default();
        let mut magnitude = CompensatedSum::default();
        let mut row_magnitude = CompensatedSum::default();
        for column in 0..p {
            let entry = active_a[[active_row, column]];
            let product = entry * direction[column];
            dot.add(product);
            magnitude.add(product.abs());
            row_magnitude.add(entry.abs());
        }
        let residual = (rhs[active_row] - dot.value()).abs();
        let solve_scale = row_magnitude.value() * direction_scale;
        // An all-zero row, direction and rhs has no rounding to allow and a zero
        // residual, which `residual <= allowed` certifies exactly (#2469).
        let allowed = gamma * (magnitude.value() + rhs[active_row].abs() + solve_scale);
        if !residual.is_finite() || !allowed.is_finite() {
            return ActiveEqualityResidualCertificate {
                worst_row: active_row,
                residual,
                allowed,
            };
        }
        let ratio = if residual == 0.0 {
            0.0
        } else {
            residual / allowed
        };
        if ratio > worst_ratio {
            worst_ratio = ratio;
            worst = ActiveEqualityResidualCertificate {
                worst_row: active_row,
                residual,
                allowed,
            };
        }
    }
    worst
}

/// Compute `rhs - A * direction` with compensated row reductions.
fn compensated_active_residual(
    active_a: &Array2<f64>,
    rhs: &Array1<f64>,
    direction: &Array1<f64>,
) -> Array1<f64> {
    Array1::from_shape_fn(active_a.nrows(), |row| {
        let mut dot = CompensatedSum::default();
        for column in 0..active_a.ncols() {
            dot.add(active_a[[row, column]] * direction[column]);
        }
        rhs[row] - dot.value()
    })
}

/// `A⁺ rhs = V_r Σ_r⁻¹ U_rᵀ rhs` for `A = U Σ Vᵀ`.
fn minimum_norm_from_svd(
    u: ArrayView2<'_, f64>,
    singular: &Array1<f64>,
    vt: ArrayView2<'_, f64>,
    rank: usize,
    rhs: &Array1<f64>,
) -> Array1<f64> {
    let mut solution = Array1::<f64>::zeros(vt.ncols());
    for index in 0..rank {
        let coefficient = u.column(index).dot(rhs) / singular[index];
        solution.scaled_add(coefficient, &vt.row(index));
    }
    solution
}

/// Solve the equality-constrained strictly-convex quadratic
///
/// `min_d 1/2 d' H d + g' d  subject to A d = r`
///
/// in an orthonormal null-space coordinate system, and return `d` with the
/// multipliers of `H d + g + A' λ = 0`.
///
/// The bordered matrix `[H A'; A 0]` mixes the scale of a stiff metric with unit
/// active rows in one indefinite factor, and on the #979 face its answer missed an
/// active equation by `6e-4`. Here one thin SVD of the unit rows gives the
/// minimum-norm point on the face, the rank, and the row space whose orthonormal
/// complement `Z` carries the positive-definite problem
/// `(Z' H Z) z = -Z' (g + H d_p)`. Dependent rows are one face at the SVD's rank,
/// and an inconsistent right-hand side fails the equality certificate.
fn solve_kkt_direction(
    hessian: &Array2<f64>,
    gradient: &Array1<f64>,
    active_a: &Array2<f64>,
    active_residual: &Array1<f64>,
) -> Result<(Array1<f64>, Array1<f64>), EstimationError> {
    let p = hessian.nrows();
    let m = active_a.nrows();
    if hessian.ncols() != p
        || gradient.len() != p
        || active_a.ncols() != p
        || active_residual.len() != m
    {
        crate::bail_invalid_estim!("null-space constrained solve dimension mismatch");
    }
    let row_norms = Array1::from(row_norms(active_a));
    if let Some(row) = row_norms.iter().position(|norm| !(norm.is_finite() && *norm > 0.0)) {
        crate::bail_invalid_estim!("active equality row {row} has invalid norm {}", row_norms[row]);
    }
    let scaled_a = active_a / &row_norms.view().insert_axis(Axis(1));
    let scaled_rhs = active_residual / &row_norms;

    let Ok((Some(u), singular, Some(vt))) = scaled_a.svd(true, true) else {
        crate::bail_invalid_estim!("null-space constrained quadratic active-equation SVD failed");
    };
    let rank = resolved_singular_count(&singular, m, p, 0.0);
    let Some(null_basis) = null_space_complement(&vt, rank) else {
        crate::bail_invalid_estim!("null-space constrained quadratic has no orthonormal null basis");
    };
    let onto_face = |affine_residual: &Array1<f64>| {
        minimum_norm_from_svd(u.view(), &singular, vt.view(), rank, affine_residual)
    };

    let mut direction = onto_face(&scaled_rhs);
    direction += &onto_face(&compensated_active_residual(&scaled_a, &scaled_rhs, &direction));
    if null_basis.ncols() > 0 {
        let mut reduced_hessian = null_basis.t().dot(hessian).dot(&null_basis);
        symmetrize_in_place(&mut reduced_hessian);
        let reduced_rhs = -null_basis.t().dot(&(gradient + &hessian.dot(&direction)));
        let factor = reduced_hessian
            .cholesky(Side::Lower)
            .map_err(EstimationError::LinearSystemSolveFailed)?;
        let mut reduced_solution = factor.solvevec(&reduced_rhs);
        // One step of iterative refinement: this solve alone makes the endpoint
        // stationary along its face, which an ill-conditioned `Z' H Z` spoils (#2592).
        reduced_solution +=
            &factor.solvevec(&(&reduced_rhs - &reduced_hessian.dot(&reduced_solution)));
        direction += &null_basis.dot(&reduced_solution);
    }

    let mut certificate = certify_active_equalities(&scaled_a, &scaled_rhs, &direction);
    if !certificate.is_certified() {
        direction += &onto_face(&compensated_active_residual(&scaled_a, &scaled_rhs, &direction));
        certificate = certify_active_equalities(&scaled_a, &scaled_rhs, &direction);
    }
    if !certificate.is_certified() {
        return Err(EstimationError::ParameterConstraintViolation(format!(
            "null-space active equality is unresolved after affine correction \
             (active_row={}, residual={:.3e}, roundoff_bound={:.3e})",
            certificate.worst_row, certificate.residual, certificate.allowed,
        )));
    }

    // `Aᵀ = V Σ Uᵀ`, so the multipliers are the same solve with the factors swapped.
    let stationarity_rhs = -(gradient + &hessian.dot(&direction));
    let multiplier =
        minimum_norm_from_svd(vt.t(), &singular, u.t(), rank, &stationarity_rhs) / &row_norms;
    if !array_is_finite(&multiplier) {
        crate::bail_invalid_estim!(
            "null-space constrained quadratic multiplier recovery is non-finite"
        );
    }
    Ok((direction, multiplier))
}

/// Positions of the rows that each add a direction to the rows before them.
///
/// [`ReorthogonalizedRowBasis`] decides what is resolved (#2469, #2600). The scan
/// runs in row order with no tie-break on a float, so every machine names the same
/// rows, where a column-pivoted QR breaks equal-norm ties by its own internals.
pub fn independent_row_positions(rows: ArrayView2<'_, f64>) -> Vec<usize> {
    let mut basis = ReorthogonalizedRowBasis::new();
    (0..rows.nrows())
        .filter(|&row| basis.admit(rows.row(row)))
        .collect()
}

/// The rows of `set` tight at `beta` (scaled slack at most `membership_tol`),
/// reduced to the first row of each independent direction. A zero row has none.
///
/// Ids live in the constraint-row space of `set`, which `values`, `bound` and
/// `row_norm` share. A block-diagonal set stacks its members' rows, so a member's
/// ids move by the rows before it, not by its coefficient offset. Rows of a
/// Khatri-Rao cone in different slots have disjoint support, so each slot is
/// reduced alone, on the covariate factor.
pub fn independent_tight_rows(
    set: &ConstraintSet,
    beta: ArrayView1<'_, f64>,
    membership_tol: f64,
) -> Result<Vec<usize>, EstimationError> {
    let reduce = |rows: ArrayView2<'_, f64>, slack: ArrayView1<'_, f64>| -> Vec<usize> {
        let mut basis = ReorthogonalizedRowBasis::new();
        (0..rows.nrows())
            .filter(|&id| {
                let row = rows.row(id);
                let norm = row.dot(&row).sqrt();
                norm > 0.0 && slack[id] / norm <= membership_tol && basis.admit(row)
            })
            .collect()
    };
    match set {
        ConstraintSet::Dense(dense) => {
            Ok(reduce(dense.a.view(), (dense.a.dot(&beta) - &dense.b).view()))
        }
        ConstraintSet::KhatriRaoCone(cone) => {
            let values = cone
                .values(beta)
                .map_err(EstimationError::ParameterConstraintViolation)?;
            let psi = cone.factor();
            let n = psi.nrows();
            let mut rows = Vec::new();
            for start in (0..cone.coupled_rows().len()).map(|slot| slot * n) {
                let slot_rows = reduce(psi.view(), values.slice(s![start..start + n]));
                rows.extend(slot_rows.into_iter().map(|row| start + row));
            }
            Ok(rows)
        }
        ConstraintSet::BlockDiagonal { blocks, .. } => {
            let mut rows = Vec::new();
            let mut row_offset = 0;
            for block in blocks {
                let columns = block.col_start..block.col_start + block.set.ncols();
                let member =
                    independent_tight_rows(&block.set, beta.slice(s![columns]), membership_tol)?;
                rows.extend(member.into_iter().map(|row| row_offset + row));
                row_offset += block.set.nrows();
            }
            Ok(rows)
        }
    }
}

// ============================================================================
// Operator constraint geometry and finite dual projection
//
// The factored Khatri-Rao monotonicity cone has `n · p_shape` rows over
// `p_resp · p_cov` coefficients; its dense materialization is gigabytes while
// every operation the primal active-set method performs factors through the
// `n × p_cov` covariate design. Every full-row-set sweep (activation scan,
// ratio test, violation gate) runs on batched constraint values, never on
// explicit rows. Strict quadratic entry points for both Dense and factored
// carriers use the finite dual metric projection below; the primal loop remains
// only for the operator strict-interior construction that permits a feasible
// tangent chord.
// ============================================================================

/// Batched full-row-set geometry for a [`ConstraintSet`].
///
/// `scaled_margin` shifts every non-vacuous row inward by that amount in
/// scaled (geometric) units — `a_iᵀβ ≥ b_i + scaled_margin·‖a_i‖` — which is
/// exactly the uniform interior-seed shift the dense strict projection
/// applies. The main QP solve uses `scaled_margin = 0`.
struct ConstraintSetOps<'a> {
    set: &'a ConstraintSet,
    norms: Vec<f64>,
    bounds: Vec<f64>,
    scaled_margin: f64,
}

impl<'a> ConstraintSetOps<'a> {
    fn new(set: &'a ConstraintSet, scaled_margin: f64) -> Result<Self, EstimationError> {
        Ok(Self {
            set,
            norms: set.all_row_norms().to_vec(),
            bounds: set.all_bounds().to_vec(),
            scaled_margin,
        })
    }

    /// Operator view of only the rows that are tight at `beta`. Inactive rows
    /// do not constrain the tangent cone, so make them vacuous by zeroing both
    /// their cached norm and bound while retaining the original row indexing.
    /// This avoids materializing the potentially enormous tight submatrix and
    /// keeps returned active ids in the parent [`ConstraintSet`] coordinates.
    fn tangent_face(set: &'a ConstraintSet, beta: &Array1<f64>) -> Result<Self, EstimationError> {
        let mut ops = Self::new(set, 0.0)?;
        let values = ops.values(beta)?;
        for row in 0..ops.nrows() {
            if ops.norms[row] <= 0.0 {
                if ops.bounds[row] > 0.0 {
                    crate::bail_invalid_estim!(
                        "infeasible zero-norm constraint row {} entered tangent-face projection",
                        row
                    );
                }
                ops.bounds[row] = 0.0;
                continue;
            }
            let is_tight = row_is_active(ops.scaled_slack(&values, row));
            // Tangent directions are homogeneous even when the original
            // feasible set is affine: a_i^T d >= 0 on a tight row.
            ops.bounds[row] = 0.0;
            if !is_tight {
                ops.norms[row] = 0.0;
            }
        }
        Ok(ops)
    }

    fn nrows(&self) -> usize {
        self.norms.len()
    }

    fn values(&self, x: &Array1<f64>) -> Result<Array1<f64>, EstimationError> {
        self.set.values(x.view()).map_err(|e| {
            EstimationError::ParameterConstraintViolation(format!("constraint-set values: {e}"))
        })
    }

    /// Signed scaled slack of one row given the batched raw values, with the
    /// same ±∞ zero-norm semantics as [`scaled_constraint_slack`].
    #[inline]
    fn scaled_slack(&self, values: &Array1<f64>, row: usize) -> f64 {
        let norm = self.norms[row];
        if norm > 0.0 {
            (values[row] - self.bounds[row]) / norm - self.scaled_margin
        } else if self.bounds[row] > 0.0 {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        }
    }

    /// Gather the working rows as an explicit UNIT-normalized system (the
    /// per-row scale the dense path reaches via up-front canonicalization),
    /// with the margin shift folded into `b`. Zero-norm rows are rejected —
    /// they are vacuous and must never enter a working set.
    fn gather_unit_rows(
        &self,
        rows: &[usize],
    ) -> Result<LinearInequalityConstraints, EstimationError> {
        let mut gathered = self.set.gather_rows(rows).map_err(|e| {
            EstimationError::ParameterConstraintViolation(format!(
                "constraint-set working-row gather: {e}"
            ))
        })?;
        for (out_row, &row) in rows.iter().enumerate() {
            let norm = self.norms[row];
            if norm <= 0.0 {
                crate::bail_invalid_estim!(
                    "vacuous zero-norm constraint row {} entered the working set",
                    row
                );
            }
            let inv = 1.0 / norm;
            gathered.a.row_mut(out_row).mapv_inplace(|v| v * inv);
            gathered.b[out_row] = self.bounds[row] * inv + self.scaled_margin;
        }
        Ok(gathered)
    }
}

/// Add every geometrically independent violated separator available at one
/// operator iterate, in descending scaled-violation order.
///
/// A factored cone can expose `m ≫ p` violated observation rows after a
/// globalized Newton step leaves the previous endpoint face. Adding one row
/// and re-solving the conditioned `p`-dimensional KKT system after every
/// separator makes face discovery cost `O(p)` dense factorizations. The #979
/// CTN witness had `m=24_000`, `p=144`, and only 24 point-tight warm rows; that
/// serial path spent the remainder of a 300-second command inside one metric
/// projection.
///
/// This routine takes the violated rows of the caller's scan, worst first, and
/// streams their unit normals in coefficient-sized chunks. Modified
/// Gram--Schmidt extends the current active normal basis until no
/// coefficient-space direction remains or the rank reaches `p`. At most `p`
/// dense rows are retained and no `m × p` matrix is materialized.
fn independent_violated_operator_rows(
    ops: &ConstraintSetOps<'_>,
    active: &[usize],
    violated: &[ViolatedConstraintRow],
    max_new: usize,
) -> Result<Vec<usize>, EstimationError> {
    let p = ops.set.ncols();
    if max_new == 0 {
        return Ok(Vec::new());
    }

    // Every gathered row is unit-normalized. A row adds a normal-space direction
    // when `ReorthogonalizedRowBasis` resolves its residual: above its own
    // Gram–Schmidt band plus the error the held directions carry (#2469).
    let mut basis = ReorthogonalizedRowBasis::new();
    if !active.is_empty() {
        let active_rows = ops.gather_unit_rows(active)?;
        for row in active_rows.a.rows() {
            basis.admit(row);
        }
    }

    let chunk_size = p.max(32);
    let mut selected = Vec::with_capacity(max_new.min(p.saturating_sub(basis.len())));
    for chunk in violated.chunks(chunk_size) {
        let chunk_ids = chunk.iter().map(|entry| entry.row).collect::<Vec<_>>();
        let gathered = ops.gather_unit_rows(&chunk_ids)?;
        for (position, &row) in chunk_ids.iter().enumerate() {
            if basis.admit(gathered.a.row(position)) {
                selected.push(row);
                if selected.len() == max_new || basis.len() == p {
                    return Ok(selected);
                }
            }
        }
    }
    Ok(selected)
}

/// Retain only candidate row ids that are genuinely tight at `beta`.
///
/// Active-face provenance is point-local. A constrained QP reports its full
/// endpoint face, while trust-region globalization may accept a strict
/// subsegment whose endpoint-only rows are still slack. This helper is the
/// shared handoff for warm starts and terminal tangent-space evidence: it uses
/// the carrier's exact row scaling, preserves canonical input order, and never
/// scans rows outside the sparse candidate face.
pub fn constraint_set_rows_tight_at_point(
    set: &ConstraintSet,
    beta: &Array1<f64>,
    candidate_rows: &[usize],
) -> Result<Vec<usize>, EstimationError> {
    if set.ncols() != beta.len() {
        crate::bail_invalid_estim!(
            "active-face point dimension mismatch: set has {} columns, beta has {}",
            set.ncols(),
            beta.len()
        );
    }
    let mut seen = HashSet::with_capacity(candidate_rows.len());
    let mut unique = Vec::with_capacity(candidate_rows.len());
    for &row in candidate_rows {
        if row < set.nrows() && seen.insert(row) {
            unique.push(row);
        }
    }
    if unique.is_empty() {
        return Ok(Vec::new());
    }
    let gathered = set.gather_rows(&unique).map_err(|error| {
        EstimationError::ParameterConstraintViolation(format!(
            "active-face candidate-row gather failed: {error}"
        ))
    })?;
    let mut tight = Vec::with_capacity(unique.len());
    for (position, &row) in unique.iter().enumerate() {
        let constraint_row = gathered.a.row(position);
        let norm = constraint_row.dot(&constraint_row).sqrt();
        if norm > 0.0 {
            let scaled_slack = (constraint_row.dot(beta) - gathered.b[position]) / norm;
            if scaled_slack <= ACTIVE_SET_WORKING_FACE_TOL {
                tight.push(row);
            }
        }
    }
    Ok(tight)
}

/// Project a stationarity residual onto the normal cone of an operator-carried
/// constraint set without materializing its complete tight face.
///
/// Lawson–Hanson discovers the required generators through batched operator
/// products and gathers only its `O(p)` passive rows. Selection depends only
/// on the current face geometry, never on a warm active-set history.
/// `seed_active` is output provenance only: tight seed rows are retained in the
/// returned sparse face even when their KKT multiplier is zero, but they never
/// enter the Lawson–Hanson pivot order or alter the projected vector.
pub fn project_stationarity_residual_on_constraint_set(
    residual: &Array1<f64>,
    beta: &Array1<f64>,
    set: &ConstraintSet,
    seed_active: &[usize],
) -> Option<(Array1<f64>, Vec<usize>)> {
    let p = residual.len();
    if beta.len() != p || set.ncols() != p {
        return None;
    }
    match set {
        ConstraintSet::KhatriRaoCone(cone) if cone.p_left() != 1 || cone.coupled_rows() != &[0] => {
            // Each coupled response row occupies a disjoint `p_cov` slice,
            // and the projection Hessian is identity. The global projection is
            // therefore the exact direct sum of small row projections. Solving
            // all response rows in one `p_left*p_cov` KKT system needlessly
            // pays cubic global algebra at the all-tight CTN vertex.
            let p_cov = cone.factor().ncols();
            let n = cone.factor().nrows();
            let mut projected = residual.clone();
            let mut active = Vec::new();
            for (slot, &coefficient_row) in cone.coupled_rows().iter().enumerate() {
                let start = coefficient_row * p_cov;
                let end = start + p_cov;
                let local_residual = residual.slice(s![start..end]).to_owned();
                let local_beta = beta.slice(s![start..end]).to_owned();
                let local_set = ConstraintSet::KhatriRaoCone(cone.single_coupled_slot(slot).ok()?);
                let row_start = slot * n;
                let row_end = row_start + n;
                let local_seed: Vec<usize> = seed_active
                    .iter()
                    .copied()
                    .filter(|&row| row >= row_start && row < row_end)
                    .map(|row| row - row_start)
                    .collect();
                let (local_projected, local_active) =
                    project_stationarity_residual_on_constraint_set(
                        &local_residual,
                        &local_beta,
                        &local_set,
                        &local_seed,
                    )?;
                projected.slice_mut(s![start..end]).assign(&local_projected);
                active.extend(local_active.into_iter().map(|row| row_start + row));
            }
            Some((projected, active))
        }
        ConstraintSet::BlockDiagonal { blocks, .. } => {
            // The same direct-sum identity applies to explicitly placed blocks;
            // columns outside all blocks are unconstrained and retain their
            // original residual components.
            let mut projected = residual.clone();
            let mut active = Vec::new();
            let mut row_offset = 0usize;
            for block in blocks {
                let width = block.set.ncols();
                let start = block.col_start;
                let end = start + width;
                let local_residual = residual.slice(s![start..end]).to_owned();
                let local_beta = beta.slice(s![start..end]).to_owned();
                let row_end = row_offset + block.set.nrows();
                let local_seed: Vec<usize> = seed_active
                    .iter()
                    .copied()
                    .filter(|&row| row >= row_offset && row < row_end)
                    .map(|row| row - row_offset)
                    .collect();
                let (local_projected, local_active) =
                    project_stationarity_residual_on_constraint_set(
                        &local_residual,
                        &local_beta,
                        &block.set,
                        &local_seed,
                    )?;
                projected.slice_mut(s![start..end]).assign(&local_projected);
                active.extend(local_active.into_iter().map(|row| row_offset + row));
                row_offset = row_end;
            }
            Some((projected, active))
        }
        _ => project_stationarity_residual_on_constraint_set_undivided(
            residual,
            beta,
            set,
            seed_active,
        ),
    }
}

fn project_stationarity_residual_on_constraint_set_undivided(
    residual: &Array1<f64>,
    beta: &Array1<f64>,
    set: &ConstraintSet,
    seed_active: &[usize],
) -> Option<(Array1<f64>, Vec<usize>)> {
    let ops = ConstraintSetOps::tangent_face(set, beta).ok()?;
    let (multipliers, projected) = nonnegative_cone_projection_by_rows(
        &ops.norms,
        residual,
        |candidate| ops.values(candidate).ok(),
        |rows| ops.set.gather_rows(rows).ok().map(|gathered| gathered.a),
    )?;
    let mut active: Vec<usize> = multipliers.into_iter().map(|(row, _)| row).collect();
    for &row in seed_active {
        if row < ops.nrows() && ops.norms[row] > 0.0 && !active.contains(&row) {
            active.push(row);
        }
    }
    Some((projected, active))
}

/// Strictly-interior projection onto a [`ConstraintSet`]: the operator
/// analogue of [`project_point_strictly_into_feasible_cone`]. Dense sets
/// delegate to the dense projection (including its anti-parallel equality
/// lift); the factored cone is homogeneous and one-sided, so the projection
/// is a single identity-Hessian QP against the margin-shifted rows. The QP uses
/// the same finite dual active-set solver as production metric projection:
/// coefficient dimension bounds its dense work, while carrier row count enters
/// only through operator scans.
///
/// A refusal is a typed [`EstimationError::ParameterConstraintViolation`]
/// naming the failing condition (dimension mismatch, non-finite iterate, or
/// the specific row whose margin the projection could not keep), never a
/// bare `None`: the caller decides whether that refusal is fatal or a soft
/// fallback, but it is never a silent one.
pub fn project_point_strictly_into_feasible_constraint_set(
    point: &Array1<f64>,
    set: &ConstraintSet,
) -> Result<Array1<f64>, EstimationError> {
    match set {
        ConstraintSet::Dense(dense) => {
            // The dense arm keeps its `Option` contract (it has other callers);
            // its refusal is retyped here so this seam carries a diagnostic
            // rather than a bare `None`.
            project_point_strictly_into_feasible_cone(point, dense).ok_or_else(|| {
                EstimationError::ParameterConstraintViolation(
                    "dense strict-interior projection could not certify a feasible point"
                        .to_string(),
                )
            })
        }
        _ => {
            let p = point.len();
            if set.ncols() != p {
                return Err(EstimationError::ParameterConstraintViolation(format!(
                    "strict-interior projection dimension mismatch: point length {p} != constraint columns {}",
                    set.ncols()
                )));
            }
            let ops = ConstraintSetOps::new(set, ACTIVE_SET_INTERIOR_SEED_MARGIN)?;
            let identity = Array2::<f64>::eye(p);
            // min ½‖β − point‖² ⇒ Hessian = I and rhs = point. This is the
            // same strictly convex operator projection solved by the finite
            // Goldfarb--Idnani dual path below, not the retired primal add/drop
            // direction loop. The latter bounded work by the carrier's row
            // count; a tiny roundoff repair on the 320k-row CTN cone could
            // therefore spend the entire command budget enumerating row ids.
            // Here the face rank and transition bounds depend only on p, and m
            // contributes only full operator scans.
            let factor = identity.cholesky(Side::Lower).map_err(|error| {
                EstimationError::InvalidInput(format!(
                    "strict-interior identity metric could not be factored: {error}"
                ))
            })?;
            let (beta, _) = solve_operator_metric_projection_dual_active_set(
                &identity,
                point,
                point,
                &factor,
                &ops,
                &[],
            )?;
            if beta.iter().any(|v| !v.is_finite()) {
                return Err(EstimationError::ParameterConstraintViolation(
                    "strict-interior projection produced a non-finite iterate".to_string(),
                ));
            }
            // Certify against the ORIGINAL (unshifted) rows with what the dual
            // projection guarantees on the shifted ones, mirroring the dense
            // projection's exit contract: a scaled violation of at most
            // `ACTIVE_SET_PRIMAL_FEASIBILITY_TOL`, so every row keeps
            // `margin − tol` of its clearance (#2469).
            let unshifted = ConstraintSetOps::new(set, 0.0)?;
            let values = unshifted.values(&beta)?;
            let clearance = ACTIVE_SET_INTERIOR_SEED_MARGIN - ACTIVE_SET_PRIMAL_FEASIBILITY_TOL;
            for row in 0..unshifted.nrows() {
                if unshifted.norms[row] <= 0.0 {
                    continue;
                }
                let slack = unshifted.scaled_slack(&values, row);
                if slack < clearance {
                    return Err(EstimationError::ParameterConstraintViolation(format!(
                        "strict-interior projection could not keep its margin at row {row}: \
                         scaled slack {slack:.3e} < {clearance:.3e}"
                    )));
                }
            }
            Ok(beta)
        }
    }
}

/// Re-solve one discovered passive face in the original metric.
///
/// The terminal KKT contract admits multipliers down to
/// `-ACTIVE_SET_KKT_DUAL_FEASIBILITY_TOL`; the transition rule must use that
/// same numerical cone. Treating every roundoff-sized negative multiplier as a
/// leaving pivot makes a degenerate face alternate between equivalent bases
/// that the eventual certificate would accept. Materially negative rows leave
/// one at a time in Bland order (lowest constraint id), so the conditioned
/// phase has a deterministic anti-cycling pivot rule.
/// Project `point` onto the feasible polyhedron of `set` in the diagonal metric
/// `metric_diag` (the Euclidean metric when `None`), landing ON the face that
/// binds, and return the rows that bind there.
///
/// This is the projection an active-set step loop needs, and it is not
/// [`project_point_strictly_into_feasible_constraint_set`]. That one retreats
/// `ACTIVE_SET_INTERIOR_SEED_MARGIN` into the interior and exists to SEED a
/// solve away from every face. Applied to a trial step it moves the iterate
/// off the very row that clipped it, so the row is never tight at the accepted
/// point, the accepted face stays empty, the reduced-face Newton never runs, and
/// the next ambient trust step is clipped on the same row again. Measured on
/// the survival location-scale 1569 witness (gam#2695, gam#2714): one time-block
/// row held the walk for sixty cycles, the iterate shuttling between scaled
/// slack `1e-8` and `1e-6` with accepted steps of `1e-22` while the QP already
/// listed that row as active.
///
/// The metric projection is the same strictly convex QP the constrained Newton
/// step itself solves (`½‖β − point‖²_D` subject to the rows), so its answer
/// carries the binding rows exactly and at the solver's own face tolerance —
/// there is no margin to choose. `warm_active_set` seeds the dual active set;
/// rows in it that are not tight at `point` are ignored.
pub fn project_point_onto_constraint_set_in_metric(
    point: &Array1<f64>,
    metric_diag: Option<&Array1<f64>>,
    set: &ConstraintSet,
    warm_active_set: Option<&[usize]>,
) -> Result<(Array1<f64>, Vec<usize>), EstimationError> {
    let p = point.len();
    if set.ncols() != p {
        crate::bail_invalid_estim!(
            "metric projection dimension mismatch: point length {p} != constraint columns {}",
            set.ncols()
        );
    }
    if !array_is_finite(point) {
        crate::bail_invalid_estim!("metric projection received a non-finite point");
    }
    if let Some(diag) = metric_diag
        && (diag.len() != p || diag.iter().any(|value| !value.is_finite() || *value <= 0.0))
    {
        crate::bail_invalid_estim!(
            "metric projection needs a finite positive diagonal metric of length {p}"
        );
    }
    let mut hessian = Array2::<f64>::zeros((p, p));
    let mut rhs = Array1::<f64>::zeros(p);
    for index in 0..p {
        let weight = metric_diag.map_or(1.0, |diag| diag[index]);
        hessian[[index, index]] = weight;
        rhs[index] = weight * point[index];
    }
    solve_quadratic_with_constraint_set(&hessian, &rhs, point, set, warm_active_set)
}

/// Re-derive the face's minimizer in the original metric, releasing rows whose
/// multiplier comes out negative.
///
/// The dual walk hands over nonnegative multipliers, so a negative one is the
/// difference between two roundings of the same number. Where the released row
/// is then violated and comes back, the same rounding would release it again
/// without end: a row in `released` is therefore kept, and the caller's
/// certificate judges its multiplier at the gradient's scale.
fn refine_operator_metric_face(
    hessian: &Array2<f64>,
    rhs: &Array1<f64>,
    unconstrained: &Array1<f64>,
    ops: &ConstraintSetOps<'_>,
    active: &mut Vec<usize>,
    is_active: &mut [bool],
    released: &mut [bool],
    transitions: &mut usize,
) -> Result<(Array1<f64>, Array1<f64>), EstimationError> {
    loop {
        if active.is_empty() {
            return Ok((unconstrained.clone(), Array1::zeros(0)));
        }
        let rows = ops.gather_unit_rows(active)?;
        // Solve for the absolute endpoint, not a correction to the free point.
        // The correction is routinely the negation of an O(1) free point while
        // the constrained endpoint is O(eps) or smaller. Forming
        // `unconstrained + correction` then loses absolute digits to
        // cancellation that no subsequent face solve can recover, and an
        // active row can drift by O(eps) even though its endpoint-scale
        // representable residual is O(eps²). The original quadratic is
        //
        //     1/2 beta' H beta - rhs' beta,
        //
        // so solving it directly with `A beta = b` is algebraically identical
        // and preserves the endpoint's own scale.
        let objective_gradient = -rhs;
        let (candidate, system_multipliers) =
            solve_kkt_direction(hessian, &objective_gradient, &rows.a, &rows.b)?;
        let refined_multipliers = -system_multipliers;
        let leaving_position = refined_multipliers
            .iter()
            .enumerate()
            .filter(|(position, value)| {
                **value < -ACTIVE_SET_KKT_DUAL_FEASIBILITY_TOL && !released[active[*position]]
            })
            .min_by_key(|(position, _)| active[*position])
            .map(|(position, _)| position);
        let Some(leaving_position) = leaving_position else {
            return Ok((candidate, refined_multipliers));
        };
        let leaving_row = active.remove(leaving_position);
        is_active[leaving_row] = false;
        released[leaving_row] = true;
        *transitions += 1;
    }
}

/// Numerical dependence floor, in the whitened metric, for "the entering
/// constraint normal is already spanned by the active face".
///
/// The dual step direction of the entering row `p` is `z = H⁻¹(n_p − Nᵀr)`,
/// whose whitened form is the component of `L⁻¹n_p` orthogonal to the whitened
/// active normals. `n_pᵀz = ‖z_w‖²` is therefore the *rate* at which a step
/// closes row `p`'s violation, and it vanishes exactly when `n_p ∈ span(N)`. The
/// test is relative to `‖L⁻¹n_p‖`, so it is invariant to the metric's scale, and
/// it sits far above `eps`: a row that differs from the face only by roundoff
/// must be classified DEPENDENT (and handled by a dual drop), never handed a
/// spurious enormous step length.
const ACTIVE_SET_DUAL_DEPENDENCE_TOL: f64 = 1e-11;

/// Thin QR by reorthogonalized modified Gram--Schmidt: `columns = Q R` with `Q`
/// orthonormal (returned as its column list) and `R` upper triangular.
///
/// Returns `None` when a column is numerically dependent on its predecessors, as
/// `ReorthogonalizedRowBasis` decides it (#2469).
/// The dual active-set solve maintains an independent face by construction, so
/// `None` is a genuine numerical breakdown rather than an expected branch, and
/// the caller converts it into a typed refusal.
fn thin_qr_reorthogonalized(columns: &[Array1<f64>]) -> Option<(Vec<Array1<f64>>, Array2<f64>)> {
    let mut basis = ReorthogonalizedRowBasis::new();
    for column in columns {
        if !basis.admit(column.view()) {
            return None;
        }
    }
    let r = basis.triangular_factor();
    Some((basis.into_directions(), r))
}

/// Back substitution against an upper-triangular `R` (`R x = y`).
fn upper_triangular_back_substitution(r: &Array2<f64>, y: &Array1<f64>) -> Option<Array1<f64>> {
    let k = y.len();
    if r.nrows() != k || r.ncols() != k {
        return None;
    }
    let mut x = Array1::<f64>::zeros(k);
    for row in (0..k).rev() {
        let mut sum = y[row];
        for column in (row + 1)..k {
            sum -= r[[row, column]] * x[column];
        }
        let pivot = r[[row, row]];
        if !(pivot.is_finite() && pivot != 0.0) {
            return None;
        }
        x[row] = sum / pivot;
    }
    if array_is_finite(&x) { Some(x) } else { None }
}

/// One violated row plus its scaled violation, as produced by a full scan.
struct ViolatedConstraintRow {
    row: usize,
    violation: f64,
}

/// Full-set primal scan.
///
/// `worst` owns the one-sided public feasibility decision over EVERY row, while
/// `inactive` contains only rows the dual iteration can admit. Active rows obey
/// a stronger, two-sided equality contract that is certified separately after
/// the original-metric face solve. Keeping primal feasibility and separator
/// admission in distinct fields prevents an empty inactive queue from being
/// mistaken for an all-row certificate (#979).
struct OperatorViolationScan {
    worst: ViolatedConstraintRow,
    /// Worst first, ties by row id.
    inactive: Vec<ViolatedConstraintRow>,
}

impl OperatorViolationScan {
    fn is_primal_feasible(&self) -> bool {
        self.worst.violation <= ACTIVE_SET_PRIMAL_FEASIBILITY_TOL
    }
}

fn scan_operator_violations(
    ops: &ConstraintSetOps<'_>,
    values: &Array1<f64>,
    is_active: &[bool],
) -> Result<OperatorViolationScan, EstimationError> {
    if values.len() != ops.nrows() || is_active.len() != ops.nrows() {
        crate::bail_invalid_estim!(
            "operator violation scan dimension mismatch: values={}, active_mask={}, rows={}",
            values.len(),
            is_active.len(),
            ops.nrows(),
        );
    }
    let mut worst = 0.0_f64;
    let mut worst_row = 0usize;
    let mut inactive = Vec::<ViolatedConstraintRow>::new();
    for row in 0..ops.nrows() {
        if ops.norms[row] <= 0.0 {
            // A vacuous row constrains nothing unless its bound is positive, in
            // which case the feasible set is empty and no projection exists.
            if ops.bounds[row] > 0.0 {
                return Err(EstimationError::ParameterConstraintViolation(format!(
                    "operator metric projection has an infeasible zero-norm constraint row {row} \
                     with bound {:.3e}",
                    ops.bounds[row]
                )));
            }
            continue;
        }
        let violation = (-ops.scaled_slack(values, row)).max(0.0);
        if violation > worst {
            worst = violation;
            worst_row = row;
        }
        if violation > ACTIVE_SET_PRIMAL_FEASIBILITY_TOL && !is_active[row] {
            inactive.push(ViolatedConstraintRow { row, violation });
        }
    }
    inactive.sort_unstable_by(|left, right| {
        right
            .violation
            .total_cmp(&left.violation)
            .then_with(|| left.row.cmp(&right.row))
    });
    Ok(OperatorViolationScan {
        worst: ViolatedConstraintRow {
            row: worst_row,
            violation: worst,
        },
        inactive,
    })
}

/// The two dual KKT channels of the metric projection, judged in the same
/// units as its stationarity channel: relative to `gradient_scale`, the
/// natural scale of the gradient (`exceeds_at_gradient_scale`). The
/// multipliers solve `g − A_Aᵀμ = 0` on unit rows, so they carry the
/// gradient's scale and so does `|μ·slack|`; an absolute bar refused every
/// high-λ seed of the survival location-scale fits at `|μ·slack| ≈ 1e-6` from
/// a `1e-15` roundoff slack under `‖g‖∞ ≈ 2e9` (gam#2695, gam#2714).
pub(crate) fn kkt_dual_channel_violations(
    dual_violation: f64,
    complementarity: f64,
    gradient_scale: f64,
) -> (bool, bool) {
    (
        exceeds_at_gradient_scale(
            dual_violation,
            ACTIVE_SET_KKT_DUAL_FEASIBILITY_TOL,
            gradient_scale,
        ),
        exceeds_at_gradient_scale(
            complementarity,
            ACTIVE_SET_KKT_COMPLEMENTARITY_TOL,
            gradient_scale,
        ),
    )
}

/// Whether a gradient-unit KKT residual (stationarity `‖g − Aᵀλ‖∞`, a negative
/// multiplier, or `|λ·slack|`) exceeds `tolerance` relative to `gradient_scale`,
/// the natural scale of the gradient: the magnitude of the operands whose
/// cancellation forms it ([`ConstraintKktDiagnostics::gradient_scale`]).
///
/// All three channels carry the gradient's units: rescaling the objective by
/// `c` (a response rescale `y → c·y` does, by `c` or `c²`) scales the operands,
/// `g`, `λ` and therefore every one of these residuals by `c` while leaving the
/// constrained minimizer unchanged. The verdict is the ratio alone, so it is
/// the same at every such `c`; an absolute branch or a floor on the scale
/// would give a unit-dependent verdict for any objective whose scale crosses
/// it. This is the one contract the inner active-set solver and the outer REML
/// startup gate both judge by, so a point the solver certifies is never one
/// the gate then refuses. A non-finite residual or scale is never within
/// tolerance.
pub(crate) fn exceeds_at_gradient_scale(
    residual: f64,
    tolerance: f64,
    gradient_scale: f64,
) -> bool {
    !(gradient_scale.is_finite() && residual <= tolerance * gradient_scale)
}

/// The part of the metric projection's stationarity residual above what its
/// own operands can resolve.
struct StationarityRoundoff {
    /// `max_i max(|r_i| − floor_i, 0)`; infinite when a residual or a floor is
    /// non-finite, so a non-finite residual is never certified.
    excess: f64,
    /// The coordinate carrying `excess`.
    coordinate: usize,
    /// That coordinate's roundoff floor.
    floor: f64,
}

/// Componentwise roundoff floor of the stationarity residual
/// `r = H·β − rhs − A_Aᵀμ`, and how far `r` rises above it.
///
/// Every `r_i` is a cancellation: `(Hβ)_i`, `rhs_i` and `(A_Aᵀμ)_i` are each as
/// large as the products that form them while their sum is meant to vanish. The
/// Wilkinson bound of `gam_linalg::roundoff` limits what the evaluation of `r_i`
/// can deliver to
///
/// `floor_i = γ_k · (Σ_j |H_ij β_j| + |rhs_i| + Σ_k |A_ki μ_k|)`,
///
/// with `k = accumulation_depth`, the deepest rounding path the caller's
/// evaluation of `r` actually took. This is the Oettli–Prager componentwise
/// backward-error scale of the stationarity equation, and it also covers `β`'s
/// own representability: one unit in the last place of `β_j` moves `r_i` by
/// `|H_ij|·ulp(β_j) ≤ 2u·|H_ij β_j|`.
///
/// The solve-scale term `‖H_i‖₁·‖β‖∞` that `certify_active_equalities` adds is
/// deliberately absent, because it is not componentwise. On the survival
/// location-scale QP of #1561 the time block's first coefficient carries
/// `H_00 = 4.289375e23` against `‖β‖∞ = 1.62`, so that term measured `6.96e23`
/// and would have certified any residual up to about `1.8e9`. The refused
/// residual there was `r_0 = −9.765625e-4 = −2⁻¹⁰`, exactly one unit in the last
/// place of `(Hβ)_0 ≈ rhs_0 ≈ 5.566932e12`, against `floor_0 ≈ 2.8e-2`; a
/// `2e-16` refinement of `β` moved it between that one unit and `1.5e-8`.
fn stationarity_roundoff_excess(
    hessian: &Array2<f64>,
    rhs: &Array1<f64>,
    beta: &Array1<f64>,
    active_a: Option<&Array2<f64>>,
    multipliers: &Array1<f64>,
    residual: &Array1<f64>,
    accumulation_depth: usize,
) -> StationarityRoundoff {
    let p = beta.len();
    let m = active_a.map_or(0, |rows| rows.nrows());
    let growth = gam_linalg::roundoff::accumulation_growth(accumulation_depth);
    let mut worst = StationarityRoundoff {
        excess: 0.0,
        coordinate: 0,
        floor: 0.0,
    };
    for coordinate in 0..p {
        let mut magnitude = CompensatedSum::default();
        for column in 0..p {
            magnitude.add((hessian[[coordinate, column]] * beta[column]).abs());
        }
        magnitude.add(rhs[coordinate].abs());
        if let Some(rows) = active_a {
            for row in 0..m {
                magnitude.add((rows[[row, coordinate]] * multipliers[row]).abs());
            }
        }
        let floor = growth * magnitude.value();
        let value = residual[coordinate];
        let excess = if value.is_finite() && floor.is_finite() {
            (value.abs() - floor).max(0.0)
        } else {
            f64::INFINITY
        };
        if coordinate == 0 || excess > worst.excess {
            worst = StationarityRoundoff {
                excess,
                coordinate,
                floor,
            };
        }
    }
    worst
}

/// Goldfarb--Idnani dual active-set solve of the strictly convex operator
/// metric projection
///
/// ```text
/// minimize  ½ βᵀHβ − rhsᵀβ    subject to   Aβ ≥ b,   H ≻ 0.
/// ```
///
/// # Termination
///
/// A primal walk that adds violated rows and drops negative multipliers has no
/// monotone merit function and cycles on degenerate faces (#2432). The dual
/// method cannot:
///
/// * between separators, `(β, μ)` is the exact minimizer subject to the active
///   rows held as EQUALITIES, with `μ ≥ 0`; during a separator pivot, its
///   cumulative pending multiplier is part of that same primal/dual
///   representation until the row is fully admitted;
/// * an entering row is closed by a step `t = min(t₁, t₂)` along
///   `z = H⁻¹(n_p − Nᵀr)`, where `t₂` reaches that row's boundary and `t₁` is the
///   largest step keeping every multiplier nonnegative;
/// * a **full** step (`t = t₂ > 0`) strictly increases the dual objective, so no
///   active set can ever be revisited;
/// * a **partial** step (`t = t₁ < t₂`) drops exactly one row and keeps the same
///   entering row, so at most `|A| ≤ p` of them can occur consecutively without
///   an intervening strict increase.
///
/// Together those are a finite-termination proof that does not assume
/// non-degeneracy: no anti-cycling rule, no ban set and no state memo is needed,
/// because a cycle is not representable. Linear independence of the active
/// normals is maintained rather than assumed — a row dependent on the face
/// (`‖z_w‖ ≈ 0`) can only be admitted after a dual drop makes room for it, and
/// if no drop is available the feasible set is empty and the solve refuses with
/// that diagnosis instead of grinding.
///
/// # Operator-native cost
///
/// Full constraint scans (`ops.values`) happen only when the candidate queue
/// empties; an individual entering row costs one single-row gather plus an
/// `O(p·k²)` face factorization with `k ≤ p`. Observation-row cardinality
/// therefore affects linear scans only, never the size or number of dense
/// systems — the #979 property, preserved. The caller's warm active set and the
/// batched independent-separator scan feed the queue as *ordering hints only*:
/// the returned minimizer is a function of `(H, rhs, A, b)` alone, so warm-start
/// history can change how fast this solve runs but never what it returns.
fn solve_operator_metric_projection_dual_active_set(
    hessian: &Array2<f64>,
    rhs: &Array1<f64>,
    unconstrained: &Array1<f64>,
    factor: &gam_linalg::faer_ndarray::FaerCholeskyFactor,
    ops: &ConstraintSetOps<'_>,
    warm_rows: &[usize],
) -> Result<(Array1<f64>, Vec<usize>), EstimationError> {
    use gam_linalg::triangular::{
        back_substitution_lower_transpose, forward_substitution_lower_vector,
    };

    let p = unconstrained.len();
    let m = ops.nrows();
    let lower = factor.lower_triangular();

    let mut beta = unconstrained.clone();
    let mut active = Vec::<usize>::new();
    let mut is_active = vec![false; m];
    let mut released = vec![false; m];
    // Whitened active normals `L⁻¹n_i`, index-parallel to `active`.
    let mut whitened_active = Vec::<Array1<f64>>::new();
    let mut multipliers = Vec::<f64>::new();
    let mut queue = std::collections::VecDeque::<usize>::new();
    for &row in warm_rows {
        if row < m && ops.norms[row] > 0.0 && !queue.contains(&row) {
            queue.push_back(row);
        }
    }

    // Operational bounded-work limits, not a finite-termination theorem. Exact
    // arithmetic cannot revisit a face after a strict dual improvement, but the
    // number of distinct faces is not bounded by a polynomial in `p`. Reaching
    // either limit therefore surfaces an explicit refusal without diagnosing
    // its cause as floating-point breakdown.
    let max_transitions = 8usize
        .saturating_mul(p.saturating_add(2))
        .saturating_mul(p.saturating_add(2))
        .saturating_add(64);
    let max_refills = 4usize.saturating_mul(p).saturating_add(32);
    let mut transitions = 0usize;
    let mut refills = 0usize;

    let (candidate, refined_multipliers) = loop {
        'dual: loop {
            let Some(entering) = queue.pop_front() else {
                let values = ops.values(&beta)?;
                let scan = scan_operator_violations(ops, &values, &is_active)?;
                if scan.inactive.is_empty() {
                    // No row remains that this phase can admit. An active row
                    // may have accumulated forward-error drift, so this is a
                    // transition to original-metric face conditioning, not a
                    // claim that the all-row primal certificate passed.
                    break 'dual;
                }
                refills += 1;
                if refills > max_refills {
                    return Err(EstimationError::ParameterConstraintViolation(format!(
                        "operator metric projection reached its bounded-work limit of \
                         {max_refills} separator scans with {} rows still violated \
                         (worst {:.3e})",
                        scan.inactive.len(),
                        scan.inactive[0].violation,
                    )));
                }
                // Prefer a batch of mutually independent separators: each is
                // admissible without an intervening drop, so one scan can rebuild
                // a whole face. When the face already spans every violated normal
                // the batch is empty and plain most-violated order is queued —
                // those rows are dependent, and the dual drop rule makes room.
                let batch = independent_violated_operator_rows(
                    ops,
                    &active,
                    &scan.inactive,
                    p.saturating_sub(active.len()),
                )?;
                if batch.is_empty() {
                    queue.extend(
                        scan.inactive
                            .iter()
                            .take(p.saturating_add(8))
                            .map(|entry| entry.row),
                    );
                } else {
                    queue.extend(batch);
                }
                continue 'dual;
            };
            if is_active[entering] || ops.norms[entering] <= 0.0 {
                continue 'dual;
            }
            let entering_rows = ops.gather_unit_rows(&[entering])?;
            let normal = entering_rows.a.row(0).to_owned();
            let bound = entering_rows.b[0];
            let whitened_normal = forward_substitution_lower_vector(lower.view(), normal.view());
            let whitened_scale = whitened_normal.dot(&whitened_normal).sqrt();
            if !(array_is_finite(&whitened_normal) && whitened_scale > 0.0) {
                crate::bail_invalid_estim!(
                    "operator metric projection whitened entering row {entering} to a degenerate \
                     normal (scale {whitened_scale:.3e})"
                );
            }

            // Inner dual loop: hold `entering` fixed and take dual steps until it
            // is admitted (full step) or proven inadmissible (no drop available).
            //
            // A partial step already adds a positive multiplier for `entering`
            // to the primal representation while releasing one old row. The
            // separator must therefore remain pending across every partial
            // drop, even if its remaining violation falls inside the public
            // primal tolerance. Abandoning it there leaves `beta` carrying an
            // unrecorded normal component; terminal face conditioning erases
            // that component and recreates the same violation (#979).
            let mut remaining_violation = bound - normal.dot(&beta);
            if remaining_violation <= ACTIVE_SET_PRIMAL_FEASIBILITY_TOL {
                // The iterate moved since this row was queued; no dual step
                // for this separator has begun, so it is safe to discard.
                continue 'dual;
            }
            let mut entering_multiplier = 0.0_f64;
            loop {
                let (dual_direction, tangent) = if active.is_empty() {
                    (Array1::<f64>::zeros(0), whitened_normal.clone())
                } else {
                    let Some((q, r)) = thin_qr_reorthogonalized(&whitened_active) else {
                        crate::bail_invalid_estim!(
                            "operator metric projection lost independence of its {} active normals",
                            active.len()
                        );
                    };
                    let projections =
                        Array1::from_iter(q.iter().map(|basis| basis.dot(&whitened_normal)));
                    let Some(dual_direction) = upper_triangular_back_substitution(&r, &projections)
                    else {
                        crate::bail_invalid_estim!(
                            "operator metric projection could not solve its {}-row dual direction",
                            active.len()
                        );
                    };
                    let mut tangent = whitened_normal.clone();
                    for (basis, projection) in q.iter().zip(projections.iter()) {
                        tangent.scaled_add(-projection, basis);
                    }
                    (dual_direction, tangent)
                };

                // `n_pᵀ z = ‖tangent‖²`: the rate at which a unit dual step
                // closes this row's violation, zero exactly on a dependent normal.
                let rate = tangent.dot(&tangent);
                let dependence_floor = ACTIVE_SET_DUAL_DEPENDENCE_TOL * whitened_scale;
                let full_step = if rate > dependence_floor * dependence_floor {
                    remaining_violation / rate
                } else {
                    f64::INFINITY
                };

                // Largest step preserving `μ ≥ 0`, with the lowest constraint id
                // breaking exact ties so the drop rule is deterministic.
                let mut partial_step = f64::INFINITY;
                let mut blocking: Option<usize> = None;
                for (position, &direction) in dual_direction.iter().enumerate() {
                    if !(direction > 0.0) {
                        continue;
                    }
                    let ratio = (multipliers[position] / direction).max(0.0);
                    let replaces = match blocking {
                        None => true,
                        Some(current) => {
                            ratio < partial_step
                                || (ratio == partial_step && active[position] < active[current])
                        }
                    };
                    if replaces {
                        partial_step = ratio;
                        blocking = Some(position);
                    }
                }

                if !full_step.is_finite() && blocking.is_none() {
                    return Err(EstimationError::ParameterConstraintViolation(format!(
                        "operator metric projection proved its constraint set infeasible: row \
                         {entering} is violated by {remaining_violation:.3e} and lies in the span \
                         of the {} active normals with no releasable multiplier",
                        active.len(),
                    )));
                }
                let step = full_step.min(partial_step);
                if !step.is_finite() {
                    crate::bail_invalid_estim!(
                        "operator metric projection produced a non-finite dual step for row \
                         {entering}"
                    );
                }
                if step > 0.0 {
                    let primal_direction =
                        back_substitution_lower_transpose(lower.view(), tangent.view());
                    beta.scaled_add(step, &primal_direction);
                    if !array_is_finite(&beta) {
                        crate::bail_invalid_estim!(
                            "operator metric projection iterate left the finite range"
                        );
                    }
                    for (multiplier, direction) in multipliers.iter_mut().zip(dual_direction.iter())
                    {
                        *multiplier = (*multiplier - step * direction).max(0.0);
                    }
                }
                entering_multiplier += step;
                if !entering_multiplier.is_finite() {
                    crate::bail_invalid_estim!(
                        "operator metric projection accumulated a non-finite multiplier for \
                         entering row {entering}"
                    );
                }

                transitions += 1;
                if transitions > max_transitions {
                    return Err(EstimationError::ParameterConstraintViolation(format!(
                        "operator metric projection reached its bounded-work limit of \
                         {max_transitions} active-set transitions with {} active rows",
                        active.len(),
                    )));
                }

                if full_step <= partial_step {
                    active.push(entering);
                    is_active[entering] = true;
                    whitened_active.push(whitened_normal);
                    multipliers.push(entering_multiplier);
                    continue 'dual;
                }
                // For a partial step, `step < remaining_violation / rate`,
                // hence this quantity is strictly positive in exact
                // arithmetic. Track that algebraic residual instead of
                // re-reading a cancellation-prone row dot-product; terminal
                // original-metric conditioning owns the forward-error repair.
                remaining_violation = (-step).mul_add(rate, remaining_violation).max(0.0);
                let leaving = blocking.expect("a finite partial step names a blocking row");
                let leaving_row = active.remove(leaving);
                whitened_active.remove(leaving);
                multipliers.remove(leaving);
                is_active[leaving_row] = false;
            }
        }

        // Terminal conditioning. Every dual step preserved `Nβ = b_N` in exact
        // arithmetic, so re-deriving the endpoint from the face's KKT system in
        // the ORIGINAL metric changes nothing mathematically — it removes only
        // the drift accumulated along the step path, which is exactly what an
        // absolute feasibility certificate stated in un-whitened row units
        // measures. The refinement also releases any multiplier that
        // conditioning pushed materially negative; a release re-enters the dual
        // iteration from the conditioned face rather than being certified.
        let refined = refine_operator_metric_face(
            hessian,
            rhs,
            unconstrained,
            ops,
            &mut active,
            &mut is_active,
            &mut released,
            &mut transitions,
        )?;
        if transitions > max_transitions {
            return Err(EstimationError::ParameterConstraintViolation(format!(
                "operator metric projection reached its bounded-work limit of \
                 {max_transitions} active-set transitions during original-metric face \
                 conditioning with {} active rows",
                active.len(),
            )));
        }
        if !active.is_empty() {
            let active_rows = ops.gather_unit_rows(&active)?;
            let equality = certify_active_equalities(&active_rows.a, &active_rows.b, &refined.0);
            if !equality.is_certified() {
                return Err(EstimationError::ParameterConstraintViolation(format!(
                    "operator metric projection conditioned face failed its active-equality \
                     certificate at constraint row {} (active position {}): absolute residual \
                     {:.3e} exceeds roundoff bound {:.3e} over {} active rows",
                    active[equality.worst_row],
                    equality.worst_row,
                    equality.residual,
                    equality.allowed,
                    active.len(),
                )));
            }
        }
        let values = ops.values(&refined.0)?;
        let scan = scan_operator_violations(ops, &values, &is_active)?;
        if scan.is_primal_feasible() {
            break refined;
        }
        if scan.inactive.is_empty() {
            return Err(EstimationError::ParameterConstraintViolation(format!(
                "operator metric projection found all-row scaled violation {:.3e} at row {} \
                 after certifying {} active equalities, but found no inactive separator",
                scan.worst.violation,
                scan.worst.row,
                active.len(),
            )));
        }
        // The conditioned face solve is itself a valid dual state — `β` is the
        // exact equality-constrained minimizer and every multiplier is
        // nonnegative — so the dual iteration resumes from it directly. There
        // is no separate conditioning-round budget: every nonterminal scan now
        // contains an inactive separator, and the pending-separator invariant
        // guarantees that processing it records a transition or returns a typed
        // refusal. The counters above bound operational work; they are not the
        // exact-arithmetic finite-termination proof.
        beta = refined.0;
        multipliers = refined.1.to_vec();
        whitened_active.clear();
        if !active.is_empty() {
            let face_rows = ops.gather_unit_rows(&active)?;
            for position in 0..active.len() {
                whitened_active.push(forward_substitution_lower_vector(
                    lower.view(),
                    face_rows.a.row(position),
                ));
            }
        }
        queue.clear();
        queue.extend(scan.inactive.iter().map(|entry| entry.row));
    };

    let active_ids = active.clone();
    let gradient = hessian.dot(&candidate) - rhs;
    let (residual, complementarity, dual_violation) = if active_ids.is_empty() {
        (gradient.clone(), 0.0, 0.0)
    } else {
        let rows = ops.gather_unit_rows(&active_ids)?;
        let residual = &gradient - &rows.a.t().dot(&refined_multipliers);
        let complementarity = refined_multipliers
            .iter()
            .enumerate()
            .map(|(position, multiplier)| {
                let slack = rows.a.row(position).dot(&candidate) - rows.b[position];
                (multiplier * slack).abs()
            })
            .fold(0.0_f64, f64::max);
        let dual_violation = refined_multipliers
            .iter()
            .map(|multiplier| (-multiplier).max(0.0))
            .fold(0.0_f64, f64::max);
        (residual, complementarity, dual_violation)
    };
    let stationarity = gradient_inf_norm(&residual);
    // The gradient `Hβ − rhs` is a cancellation of its two operands, and their
    // magnitude is its natural scale: scaling the objective by `c` scales `H`,
    // `rhs`, `g` and `μ` by `c` and leaves `β` alone, so every residual below is
    // judged by a ratio that `c` does not move. `‖g‖∞` itself is no such scale,
    // since it vanishes at the very optimum this certifies.
    let gradient_scale = gradient_inf_norm(&hessian.dot(&candidate)) + gradient_inf_norm(rhs);
    // A residual that no evaluation of its own operands can resolve is not
    // evidence against the face (#1561): only the part above that floor counts.
    let roundoff = if exceeds_at_gradient_scale(
        stationarity,
        ACTIVE_SET_KKT_STATIONARITY_TOL,
        gradient_scale,
    ) {
        let rows = if active_ids.is_empty() {
            None
        } else {
            Some(ops.gather_unit_rows(&active_ids)?)
        };
        // `residual` forms each `(Hβ)_i` as a length-`p` inner product and
        // subtracts `rhs_i`, then subtracts the length-`m` inner product
        // `(A_Aᵀμ)_i`. The deepest rounding path is a Hessian term's: `p + 1`
        // with no active rows, `p + 2` with them, and a row term's is `m + 1`.
        let accumulation_depth = match rows.as_ref() {
            None => p.saturating_add(1),
            Some(rows) => p.saturating_add(2).max(rows.a.nrows().saturating_add(1)),
        };
        Some(stationarity_roundoff_excess(
            hessian,
            rhs,
            &candidate,
            rows.as_ref().map(|rows| &rows.a),
            &refined_multipliers,
            &residual,
            accumulation_depth,
        ))
    } else {
        None
    };
    if let Some(roundoff) = roundoff
        && exceeds_at_gradient_scale(
            roundoff.excess,
            ACTIVE_SET_KKT_STATIONARITY_TOL,
            gradient_scale,
        )
    {
        // WHICH of the two things failed is not recoverable from `residual`
        // alone, and they need opposite repairs (#2592).
        //
        // Stationarity here is `|| g - A_Aᵀ μ ||` for the multipliers this walk
        // recovered. That number is large either because
        //
        //   (a) the point is not stationary on its own face -- `g` has real
        //       mass in the face TANGENT, which no multipliers can absorb, so
        //       the solve stopped somewhere that is not the constrained
        //       minimizer; or
        //   (b) the point IS stationary and the MULTIPLIERS are wrong -- `g`
        //       lies (nearly) in the row space of `A_A`, and the walk simply
        //       failed to recover the `μ` that represents it, e.g. on a
        //       rank-deficient face.
        //
        // The discriminator is the smallest residual ANY multipliers could
        // achieve, `min_μ || g - A_Aᵀ μ ||`, which is exactly the norm of `g`
        // projected onto the face tangent. Report it beside the achieved one:
        // near zero means (b), near `residual` means (a). The face rows' thin SVD
        // gives their row space at its own rounding band, which stays defined on
        // a rank-deficient face, the very case this diagnostic exists to name.
        // A singular value inside the band counts as absent, and that can only
        // enlarge the complement, so the reported achievable residual is an
        // UPPER bound and can never turn (a) into (b) (#2469).
        let achievable = if active_ids.is_empty() {
            Some(gradient_inf_norm(&gradient))
        } else {
            ops.gather_unit_rows(&active_ids).ok().and_then(|rows| {
                let (_, tangent) = null_space_of_rows(&rows.a)?;
                Some(gradient_inf_norm(&tangent.dot(&tangent.t().dot(&gradient))))
            })
        };
        let achievable_report =
            achievable.map_or_else(|| "unmeasured".to_string(), |value| format!("{value:.3e}"));
        let verdict = match achievable {
            Some(value) if value > 0.5 * stationarity => {
                "the face TANGENT carries the residual, so this point is not the \
                 constrained minimizer of its own face"
            }
            Some(_) => {
                "the residual lies in the face ROW SPACE, so the point is stationary \
                 and the recovered multipliers do not represent its gradient"
            }
            None => "achievable residual unmeasured (face gram not factorizable)",
        };
        return Err(EstimationError::ParameterConstraintViolation(format!(
            "operator metric projection failed stationarity certification: \
             residual={stationarity:.3e}, relative={:.3e}, active={}, transitions={transitions}, \
             achievable={achievable_report} (best over all multipliers), gradient_scale={gradient_scale:.3e}, \
             beyond_roundoff={:.3e} (coordinate {}, roundoff floor {:.3e}); {verdict}",
            stationarity / gradient_scale,
            active_ids.len(),
            roundoff.excess,
            roundoff.coordinate,
            roundoff.floor,
        )));
    }
    // The multipliers carry the gradient's units: `μ` solves `g − A_Aᵀ μ = 0`
    // on unit rows, so a penalty-dominated system (`‖g‖∞ ≈ 1e9` at a high-λ
    // seed, `β ≈ 1`) has `μ ≈ 1e9` and a roundoff slack of `1e-15` on a
    // certified-active row reads as `|μ·slack| ≈ 1e-6` — the absolute bar,
    // met by exact arithmetic on that very face. Stationarity above is
    // already judged relative to `gradient_scale`; the two dual
    // channels are certified in the same units so the three KKT residuals
    // share one scale (gam#2695, gam#2714: every seed of the survival
    // location-scale fits was refused here with `dual = 0`, `complementarity
    // ≈ 1e-6`, `rhs_inf ≈ 1.9e9`, and the outer search never started).
    let (dual_infeasible, complementarity_violated) =
        kkt_dual_channel_violations(dual_violation, complementarity, gradient_scale);
    if dual_infeasible || complementarity_violated {
        return Err(EstimationError::ParameterConstraintViolation(format!(
            "operator metric projection failed dual/complementarity certification: \
             dual={dual_violation:.3e}, complementarity={complementarity:.3e} \
             (relative to gradient_scale={gradient_scale:.3e}: dual={:.3e}, \
             complementarity={:.3e}), active={}",
            dual_violation / gradient_scale,
            complementarity / gradient_scale,
            active_ids.len(),
        )));
    }
    Ok((candidate, active_ids))
}

/// Constrained quadratic solve: minimize `½ βᵀHβ − rhsᵀβ` subject to the
/// [`ConstraintSet`]. Dense and factored carriers use the same dual active-set
/// metric projection; only row products and row gathering differ.
///
/// Same public feasibility contract as
/// [`solve_quadratic_with_linear_constraints`]: the returned point is feasible
/// to [`ACTIVE_SET_PRIMAL_FEASIBILITY_TOL`] or the solve errors. For an operator
/// carrier the Hessian must be strictly positive definite; the unique minimizer
/// then satisfies
///
/// ```text
/// β = u + H⁻¹ Cᵀ μ,   Cβ − d ≥ 0,   μ ≥ 0,   μ ⊙ (Cβ − d) = 0
/// ```
///
/// for `u = H⁻¹rhs` and unit-scaled rows `C` with bounds `d`, and
/// [`solve_operator_metric_projection_dual_active_set`] computes it exactly.
/// This is also a semantic boundary: a quadratic-projection API either returns
/// the certified minimizer or an error. It never substitutes a generic feasible
/// descent direction after exhausting a working-set path (#979).
fn solve_strictly_convex_quadratic_with_constraint_set_dual(
    hessian: &Array2<f64>,
    rhs: &Array1<f64>,
    beta_start: &Array1<f64>,
    set: &ConstraintSet,
    warm_active_set: Option<&[usize]>,
) -> Result<(Array1<f64>, Vec<usize>), EstimationError> {
    let p = rhs.len();
    if p == 0
        || hessian.nrows() != p
        || hessian.ncols() != p
        || beta_start.len() != p
        || set.ncols() != p
        || hessian.iter().any(|value| !value.is_finite())
        || rhs.iter().any(|value| !value.is_finite())
        || beta_start.iter().any(|value| !value.is_finite())
    {
        crate::bail_invalid_estim!("operator metric-projection dimension/finite contract failed");
    }
    let factor = hessian.cholesky(Side::Lower).map_err(|error| {
        EstimationError::InvalidInput(format!(
            "operator metric projection requires a strictly positive-definite Hessian: {error}"
        ))
    })?;
    let unconstrained = factor.solvevec(rhs);
    if !array_is_finite(&unconstrained) {
        crate::bail_invalid_estim!("operator metric-projection free solve is non-finite");
    }

    let ops = ConstraintSetOps::new(set, 0.0)?;
    // Warm faces are point-local: globalization may accept only part of the
    // previous QP chord, so retain only cached rows that remain tight at this
    // cycle's accepted `beta_start`. They are an ENTERING ORDER, not a preset
    // basis — the dual solve admits each through the same certified step as any
    // other row, so a stale hint costs a skipped queue pop and nothing else.
    let warm_tight =
        constraint_set_rows_tight_at_point(set, beta_start, warm_active_set.unwrap_or(&[]))?;
    let (candidate, mut face) = solve_operator_metric_projection_dual_active_set(
        hessian,
        rhs,
        &unconstrained,
        &factor,
        &ops,
        &warm_tight,
    )?;

    // The walk admits a row only when its candidate violates it, so a row of the
    // caller's face that the answer still lies on is missing from `face`. Callers
    // read this set as the face of the answer: they free every direction it does not
    // pin, and a dropped row turns into a phantom saddle (#2589). Add the caller's
    // rows that are tight at the ANSWER, not at `beta_start`. A scan of all rows would
    // instead gather thousands of equivalent rows of a Khatri-Rao cone.
    let dual_basis_rows = face.len();
    for row in constraint_set_rows_tight_at_point(set, &candidate, warm_active_set.unwrap_or(&[]))?
    {
        if !face.contains(&row) {
            face.push(row);
        }
    }
    if face.len() > dual_basis_rows {
        let gathered = ops.gather_unit_rows(&face)?;
        face = independent_row_positions(gathered.a.view())
            .into_iter()
            .map(|position| face[position])
            .collect();
        face.sort_unstable();
    }
    Ok((candidate, face))
}

pub fn solve_quadratic_with_constraint_set(
    hessian: &Array2<f64>,
    rhs: &Array1<f64>,
    beta_start: &Array1<f64>,
    set: &ConstraintSet,
    warm_active_set: Option<&[usize]>,
) -> Result<(Array1<f64>, Vec<usize>), EstimationError> {
    match set {
        ConstraintSet::Dense(dense) => solve_quadratic_with_linear_constraints(
            hessian,
            rhs,
            beta_start,
            dense,
            warm_active_set,
        ),
        _ => {
            if hessian.ncols() != hessian.nrows()
                || rhs.len() != hessian.nrows()
                || beta_start.len() != hessian.nrows()
                || set.ncols() != hessian.nrows()
            {
                crate::bail_invalid_estim!(
                    "operator-constrained quadratic solve: system dimension mismatch"
                );
            }
            solve_strictly_convex_quadratic_with_constraint_set_dual(
                hessian,
                rhs,
                beta_start,
                set,
                warm_active_set,
            )
        }
    }
}

pub(crate) fn solve_newton_direction_with_linear_constraints(
    hessian: &Array2<f64>,
    gradient: &Array1<f64>,
    beta: &Array1<f64>,
    constraints: &LinearInequalityConstraints,
    direction_out: &mut Array1<f64>,
    active_hint: Option<&mut Vec<usize>>,
) -> Result<(), EstimationError> {
    if hessian.nrows() != hessian.ncols()
        || gradient.len() != hessian.nrows()
        || beta.len() != hessian.nrows()
        || constraints.a.ncols() != hessian.nrows()
    {
        crate::bail_invalid_estim!("linear-constrained Newton system dimension mismatch");
    }
    // `gradient = H·beta - rhs` for the local quadratic model, hence
    // `rhs = H·beta - gradient`. Solve the strict-convex QP itself rather than
    // asking the legacy primal face walk for a merely feasible descent chord:
    // a Newton-step API that returns before KKT stationarity makes the outer
    // solver optimize a different object on the next cycle (#2366/#2432).
    let rhs = hessian.dot(beta) - gradient;
    let warm_active = active_hint.as_ref().map(|hint| hint.as_slice());
    let (candidate, active) =
        solve_quadratic_with_linear_constraints(hessian, &rhs, beta, constraints, warm_active)?;
    if direction_out.len() != beta.len() {
        *direction_out = Array1::zeros(beta.len());
    }
    direction_out.assign(&(&candidate - beta));
    if let Some(hint) = active_hint {
        hint.clear();
        hint.extend(active);
    }
    Ok(())
}

pub fn solve_quadratic_with_linear_constraints(
    hessian: &Array2<f64>,
    rhs: &Array1<f64>,
    beta_start: &Array1<f64>,
    constraints: &LinearInequalityConstraints,
    warm_active_set: Option<&[usize]>,
) -> Result<(Array1<f64>, Vec<usize>), EstimationError> {
    if hessian.ncols() != hessian.nrows()
        || rhs.len() != hessian.nrows()
        || beta_start.len() != hessian.nrows()
        || constraints.a.ncols() != hessian.nrows()
    {
        crate::bail_invalid_estim!("constrained quadratic solve: system dimension mismatch");
    }
    // Canonicalize at the chokepoint: reject non-finite / infeasible-zero rows
    // and unit-normalize every row, so all downstream slack, activation, and
    // rank tolerances are geometric (scale-free) regardless of the units the
    // caller expressed the constraints in. Row order is preserved, so
    // `warm_active_set` indices and the returned active ids stay valid.
    let constraints = constraints.canonicalized().map_err(|e| {
        EstimationError::ParameterConstraintViolation(format!(
            "constrained quadratic solve: invalid constraint system: {e}"
        ))
    })?;
    // Dense and factored carriers are the same mathematical problem. The old
    // Dense arm used a separate primal add/drop walk with no monotone merit
    // function and, on the competing-risks fixture, stopped on a feasible but
    // nonstationary 3/332 face. Route it through the finite dual metric
    // projection already used by operator carriers: every admitted face is an
    // exact equality-constrained minimizer, multipliers remain nonnegative, and
    // a full pivot strictly increases the dual objective. Warm rows affect
    // ordering only, never the unique answer.
    let set = ConstraintSet::Dense(constraints);
    solve_strictly_convex_quadratic_with_constraint_set_dual(
        hessian,
        rhs,
        beta_start,
        &set,
        warm_active_set,
    )
}

#[cfg(test)]
mod tests {

    /// A gradient-unit KKT residual is judged at the gradient's own scale.
    ///
    /// The captured cell is a monotone smooth on 300 rows with `y` scaled by
    /// `1e6`: its solver-certified vertex carried complementarity `9.65e-5`
    /// against `‖g‖∞ = 1.52e6`, a relative residual of `6e-11`, and the
    /// absolute `1e-7` gate refused it. The same geometry at every response
    /// scale must get the same verdict, and a residual that is a genuine
    /// violation relative to the gradient must stay one at EVERY scale — there
    /// is no unit floor below which a violation is forgiven.
    #[test]
    fn gradient_unit_kkt_residual_verdict_is_invariant_to_response_scale() {
        use super::exceeds_at_gradient_scale;
        let tolerance = 1.0e-7;
        let (roundoff, gradient) = (9.650e-5_f64, 1.519e6_f64);
        let violation = 1.0e-3 * gradient;
        for scale in [1.0e-12, 1.0e-6, 1.0e-3, 1.0, 1.0e3, 1.0e6, 1.0e12] {
            assert!(
                !exceeds_at_gradient_scale(roundoff * scale, tolerance, gradient * scale),
                "scale {scale}: a residual at 6e-11 of the gradient is roundoff, not a violation"
            );
            assert!(
                exceeds_at_gradient_scale(violation * scale, tolerance, gradient * scale),
                "scale {scale}: a residual at 1e-3 of the gradient is a violation"
            );
        }
        assert!(
            exceeds_at_gradient_scale(f64::NAN, tolerance, gradient),
            "a non-finite residual is never within tolerance"
        );
        assert!(
            exceeds_at_gradient_scale(1.0e-6, tolerance, f64::NAN),
            "an unknown scale certifies nothing"
        );
        assert!(
            exceeds_at_gradient_scale(1.0e-6, tolerance, f64::INFINITY),
            "an overflowed scale certifies nothing"
        );
        assert!(
            exceeds_at_gradient_scale(1.0e-300, tolerance, 0.0),
            "a vanishing scale certifies only an exactly zero residual"
        );
        assert!(!exceeds_at_gradient_scale(0.0, tolerance, 0.0));
    }

    /// Rescaling the objective `½βᵀHβ − rhsᵀβ` by `c` leaves its constrained
    /// minimizer, its active face and every KKT verdict unchanged, so the
    /// solver and the diagnostics must decide identically at every `c`. A unit
    /// floor under the gradient scale broke that: at `c = 1e-6` a genuinely
    /// non-stationary point whose residual had shrunk below the absolute
    /// tolerance was certified, and at `c = 1e6` the same point was refused.
    #[test]
    fn kkt_decisions_do_not_move_when_the_objective_is_rescaled() {
        use super::{exceeds_at_gradient_scale, gradient_inf_norm};
        let hessian = array![
            [4.0, 1.0, 0.5, 0.0],
            [1.0, 3.0, 0.25, 0.5],
            [0.5, 0.25, 2.0, 0.75],
            [0.0, 0.5, 0.75, 5.0],
        ];
        let rhs = array![-2.0, 1.0, -1.5, 3.0];
        // β₀ ≥ 0, β₀ + β₂ ≥ 0.25, β₃ ≤ 0.4: the free minimizer violates the
        // first two, so the solved face is non-empty.
        let constraints = LinearInequalityConstraints::new(
            array![
                [1.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, -1.0],
            ],
            array![0.0, 0.25, -0.4],
        )
        .expect("constraints");
        let start = array![1.0, 0.0, 1.0, 0.0];

        let (reference_beta, reference_active) =
            solve_quadratic_with_linear_constraints(&hessian, &rhs, &start, &constraints, None)
                .expect("unit-scale solve");
        assert!(!reference_active.is_empty(), "the fixture must bind a face");
        let reference_gradient = hessian.dot(&reference_beta) - &rhs;
        let reference_scale =
            gradient_inf_norm(&hessian.dot(&reference_beta)) + gradient_inf_norm(&rhs);

        // A point off the optimum, stepped along a free tangent direction of
        // the reference face: a real stationarity violation at every scale.
        let off_optimum = &reference_beta + &array![0.0, 1.0e-3, 0.0, 0.0];
        let off_gradient = hessian.dot(&off_optimum) - &rhs;
        let off_scale = gradient_inf_norm(&hessian.dot(&off_optimum)) + gradient_inf_norm(&rhs);

        for c in [1.0e-6, 1.0, 1.0e6] {
            let scaled_hessian = hessian.mapv(|v| v * c);
            let scaled_rhs = rhs.mapv(|v| v * c);
            let (beta, mut active) = solve_quadratic_with_linear_constraints(
                &scaled_hessian,
                &scaled_rhs,
                &start,
                &constraints,
                None,
            )
            .unwrap_or_else(|error| panic!("c = {c}: solve refused: {error}"));
            let mut expected_active = reference_active.clone();
            active.sort_unstable();
            expected_active.sort_unstable();
            assert_eq!(active, expected_active, "c = {c}: the active face moved");
            for (got, want) in beta.iter().zip(reference_beta.iter()) {
                assert_relative_eq!(*got, *want, epsilon = 1e-12, max_relative = 1e-10);
            }

            let certified = compute_constraint_kkt_diagnostics(
                &reference_beta,
                &reference_gradient.mapv(|v| v * c),
                reference_scale * c,
                &constraints,
            );
            assert!(
                !exceeds_at_gradient_scale(
                    certified.stationarity,
                    super::ACTIVE_SET_KKT_STATIONARITY_TOL,
                    certified.gradient_scale,
                ),
                "c = {c}: the optimum must be certified (stat={:.3e}, scale={:.3e})",
                certified.stationarity,
                certified.gradient_scale,
            );

            let refused = compute_constraint_kkt_diagnostics(
                &off_optimum,
                &off_gradient.mapv(|v| v * c),
                off_scale * c,
                &constraints,
            );
            assert!(
                exceeds_at_gradient_scale(
                    refused.stationarity,
                    super::ACTIVE_SET_KKT_STATIONARITY_TOL,
                    refused.gradient_scale,
                ),
                "c = {c}: a point off the optimum must be refused (stat={:.3e}, scale={:.3e})",
                refused.stationarity,
                refused.gradient_scale,
            );
        }
    }

    /// #2469: a direction joins the active set's Gram–Schmidt bases when
    /// `ReorthogonalizedRowBasis` resolves its residual. Against `e₁` in three
    /// dimensions, `(1, 1e-14, 0)` leaves a residual of `1e-14`. That is above the band
    /// (`≈1.6e-15`) and below the `100·p·ε ≈ 6.7e-14` cutoff both appends used
    /// before. A vector already in the span is refused. On the #2600 face the
    /// dual's thin QR refuses the fourth-difference column that the band alone
    /// would admit, and factors the six rows it is a difference of.
    #[test]
    fn gram_schmidt_appends_admit_a_residual_resolved_above_their_band_2469() {
        use ndarray::array;
        let gap = 1.0e-14_f64;
        let band = gam_math::roundoff::gram_schmidt_residual_band(
            gam_math::roundoff::GRAM_SCHMIDT_PASSES,
            1,
            3,
            1.0,
        );
        assert!(
            gap > band && gap < 100.0 * 3.0 * f64::EPSILON,
            "fixture premise: the residual {gap:.1e} sits between the band {band:.3e} and the \
             replaced cutoff {:.3e}",
            100.0 * 3.0 * f64::EPSILON
        );
        let mut basis = super::ReorthogonalizedRowBasis::new();
        assert!(basis.admit(array![1.0_f64, 0.0, 0.0].view()));
        assert!(basis.admit(array![1.0_f64, gap, 0.0].view()));
        assert_eq!(basis.len(), 2);
        assert!(!basis.admit(array![0.6_f64, 0.8, 0.0].view()));
        assert_eq!(basis.len(), 2);

        let face = ill_conditioned_face_2600();
        let columns: Vec<Array1<f64>> = face.rows().into_iter().map(|row| row.to_owned()).collect();
        assert!(
            super::thin_qr_reorthogonalized(&columns[..6]).is_some(),
            "the six near-collinear rows are independent"
        );
        assert!(
            super::thin_qr_reorthogonalized(&columns).is_none(),
            "their fourth difference is in their span"
        );

        let columns = vec![array![2.0_f64, 0.0, 0.0], array![2.0_f64, 2.0 * gap, 0.0]];
        let (q, r) = super::thin_qr_reorthogonalized(&columns)
            .expect("a column resolved above its band is independent");
        assert_eq!(q.len(), 2);
        assert!(
            (r[[1, 1]] - 2.0 * gap).abs()
                <= gam_math::roundoff::gram_schmidt_residual_band(
                    gam_math::roundoff::GRAM_SCHMIDT_PASSES,
                    1,
                    3,
                    2.0
                )
        );
        assert!(
            super::thin_qr_reorthogonalized(&[
                array![2.0_f64, 0.0, 0.0],
                array![3.0_f64, 0.0, 0.0]
            ])
            .is_none(),
            "a column in its predecessors' span is dependent"
        );

        // A zero vector is never admitted: it adds no direction to a basis, and a
        // thin QR over it is the dependent-column refusal. Upstream,
        // `gather_unit_rows` refuses a zero-norm row typed before either append
        // sees it.
        let mut empty = super::ReorthogonalizedRowBasis::new();
        assert!(!empty.admit(array![0.0_f64, 0.0, 0.0].view()));
        assert!(empty.is_empty());
        assert!(super::thin_qr_reorthogonalized(&[array![0.0_f64, 0.0, 0.0]]).is_none());
    }

    /// #2469: batch separation adds a violated row only when it adds a resolved
    /// normal direction to the active face. With the six near-collinear #2600 rows
    /// active and all eight rows violated at the origin, their fourth difference is
    /// in the face's span and is not selected, though its residual clears its own
    /// band. `e₈` is resolved and is selected.
    #[test]
    fn batch_separation_skips_a_violated_row_in_a_near_collinear_face_span_2469() {
        let face = ill_conditioned_face_2600();
        let mut a = Array2::<f64>::zeros((8, 8));
        a.slice_mut(ndarray::s![..7, ..]).assign(&face);
        a[[7, 7]] = 1.0;
        let set = ConstraintSet::Dense(
            LinearInequalityConstraints::new(a, Array1::<f64>::ones(8)).expect("dense"),
        );
        let ops = ConstraintSetOps::new(&set, 0.0).expect("operator geometry");
        let values = ops
            .values(&Array1::<f64>::zeros(8))
            .expect("values at the origin");
        let active: Vec<usize> = (0..6).collect();
        let mut is_active = vec![false; 8];
        for &row in &active {
            is_active[row] = true;
        }
        let scan = scan_operator_violations(&ops, &values, &is_active).expect("scan");
        let selected = independent_violated_operator_rows(&ops, &active, &scan.inactive, 2)
            .expect("batch separation");
        assert_eq!(
            selected,
            vec![7],
            "the fourth difference is in the active face's span and e₈ is not"
        );
    }

    /// Six unit rows of `(1, x, …, x⁷)` at nodes `1, 1.05, …, 1.25`, then their
    /// unit-normalized fourth difference, which is in their span by construction
    /// (#2600).
    fn ill_conditioned_face_2600() -> Array2<f64> {
        const NODE_SPACING: f64 = 0.05;
        let p = 8usize;
        let independent = 6usize;
        let mut rows = Array2::<f64>::zeros((independent + 1, p));
        for index in 0..independent {
            let node = 1.0 + NODE_SPACING * index as f64;
            let mut power = 1.0_f64;
            for column in 0..p {
                rows[[index, column]] = power;
                power *= node;
            }
            let norm = rows.row(index).dot(&rows.row(index)).sqrt();
            let normalized = &rows.row(index).to_owned() / norm;
            rows.row_mut(index).assign(&normalized);
        }
        // Fourth finite difference of the first five rows: coefficients
        // 1, -4, 6, -4, 1 — exactly in the span, with an O(1e-3) norm.
        let difference_weights = [1.0_f64, -4.0, 6.0, -4.0, 1.0];
        let mut combination = Array1::<f64>::zeros(p);
        for (index, weight) in difference_weights.iter().enumerate() {
            combination.scaled_add(*weight, &rows.row(index));
        }
        let combination_norm = combination.dot(&combination).sqrt();
        rows.row_mut(independent)
            .assign(&(&combination / combination_norm));
        rows
    }

    /// The metric projection's stationarity is judged above its operands'
    /// roundoff floor (#1561). The measured refusal, one unit in the last place
    /// of `(Hβ)_0 ≈ rhs_0 ≈ 5.566932e12`, is certified. The same residual under
    /// unit operands is not, a residual far above the floor at the same
    /// operands is not, the active rows' products count toward the floor, and a
    /// non-finite residual never certifies. With no active rows a length-2
    /// inner product minus `rhs` is a depth-3 accumulation; one active row
    /// deepens the Hessian terms' path to 4.
    #[test]
    fn stationarity_is_judged_above_its_operands_roundoff_floor_1561() {
        use ndarray::array;
        let no_rows = ndarray::Array1::<f64>::zeros(0);
        let stiff = array![[4.289375e23, 0.0], [0.0, 1.0]];
        let stiff_beta = array![5.566932e12 / 4.289375e23, 0.5];
        let stiff_rhs = array![5.566932e12, 0.5];
        let one_unit = array![-9.765625e-4, 0.0];
        let measured = super::stationarity_roundoff_excess(
            &stiff,
            &stiff_rhs,
            &stiff_beta,
            None,
            &no_rows,
            &one_unit,
            3,
        );
        assert_eq!(
            measured.excess, 0.0,
            "one unit in the last place of 5.6e12 is roundoff (floor {:.3e})",
            measured.floor
        );

        let unit = array![[1.0, 0.0], [0.0, 1.0]];
        let unit_state = array![0.5, 0.5];
        let at_unit_scale = super::stationarity_roundoff_excess(
            &unit,
            &unit_state,
            &unit_state,
            None,
            &no_rows,
            &one_unit,
            3,
        );
        assert!(
            at_unit_scale.excess > super::ACTIVE_SET_KKT_STATIONARITY_TOL
                && at_unit_scale.coordinate == 0,
            "the same residual under unit operands is real: excess {:.3e} at {}",
            at_unit_scale.excess,
            at_unit_scale.coordinate
        );

        let far_above = super::stationarity_roundoff_excess(
            &stiff,
            &stiff_rhs,
            &stiff_beta,
            None,
            &no_rows,
            &array![1.0, 0.0],
            3,
        );
        assert!(
            far_above.excess > 0.5 && far_above.coordinate == 0,
            "a residual far above its floor is refused: excess {:.3e} over floor {:.3e}",
            far_above.excess,
            far_above.floor
        );

        // `(Hβ)_1 = 4e12` cancels against `(A_Aᵀμ)_1 = 4e12 − ½`: the floor is
        // about 1.3e-3 from the Hessian and rhs terms alone and about 3.6e-3
        // once the row product joins, so a 2.5e-3 residual separates them.
        let tall_beta = array![0.5, 4.0e12];
        let small_rhs = array![0.5, 0.5];
        let rows = array![[0.0, 1.0]];
        let multipliers = array![4.0e12 - 0.5];
        let tangent_residual = array![0.0, 2.5e-3];
        let with_rows = super::stationarity_roundoff_excess(
            &unit,
            &small_rhs,
            &tall_beta,
            Some(&rows),
            &multipliers,
            &tangent_residual,
            4,
        );
        let without_rows = super::stationarity_roundoff_excess(
            &unit,
            &small_rhs,
            &tall_beta,
            None,
            &no_rows,
            &tangent_residual,
            3,
        );
        assert!(
            with_rows.excess == 0.0 && without_rows.excess > super::ACTIVE_SET_KKT_STATIONARITY_TOL,
            "row products count toward the floor: with rows {:.3e} (floor {:.3e}), without {:.3e} (floor {:.3e})",
            with_rows.excess,
            with_rows.floor,
            without_rows.excess,
            without_rows.floor
        );

        let non_finite = super::stationarity_roundoff_excess(
            &stiff,
            &stiff_rhs,
            &stiff_beta,
            None,
            &no_rows,
            &array![f64::NAN, 0.0],
            3,
        );
        assert!(
            non_finite.excess.is_infinite() && non_finite.coordinate == 0,
            "a non-finite residual never certifies"
        );
    }

    /// The dual KKT channels are judged relative to the gradient scale, as the
    /// stationarity channel is (gam#2695, gam#2714): the measured refusal —
    /// `dual = 0`, `|μ·slack| = 4.778e-6` under `‖g‖∞ = 1.913580e9` — is a
    /// certified face, the same product at unit scale is a real violation, and
    /// a violation that is material at the gradient's own scale is refused.
    #[test]
    fn dual_kkt_channels_are_judged_at_the_gradient_scale_2695() {
        let (dual, complementarity) = super::kkt_dual_channel_violations(0.0, 4.778e-6, 1.913580e9);
        assert!(
            !dual && !complementarity,
            "a roundoff slack under a 2e9 multiplier is certified"
        );
        let (dual, complementarity) = super::kkt_dual_channel_violations(0.0, 4.778e-6, 1.0);
        assert!(
            !dual && complementarity,
            "the same product at unit gradient scale is refused"
        );
        let (dual, complementarity) =
            super::kkt_dual_channel_violations(0.0, 1.0e-4 * 1.913580e9, 1.913580e9);
        assert!(
            !dual && complementarity,
            "a material relative complementarity is refused"
        );
        let (dual, complementarity) = super::kkt_dual_channel_violations(0.0, 0.0, 1.0);
        assert!(
            !dual && !complementarity,
            "a zero dual violation is certified"
        );
        let (dual, complementarity) = super::kkt_dual_channel_violations(3.0e-8, 0.0, 1.0);
        assert!(
            dual && !complementarity,
            "a negative multiplier at unit scale is refused"
        );
        let (dual, complementarity) = super::kkt_dual_channel_violations(3.0e-8, 0.0, 1.0e9);
        assert!(
            !dual && !complementarity,
            "the same multiplier under a 1e9 gradient is roundoff"
        );
    }
    #[test]
    fn a_metric_projection_lands_on_the_binding_face_and_names_it_2695() {
        use ndarray::array;
        // x >= 0, y >= 0, x + y >= 1, written as A·β >= b.
        let set = ConstraintSet::Dense(
            LinearInequalityConstraints::new(
                array![[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
                array![0.0, 0.0, 1.0],
            )
            .expect("constraint construction"),
        );
        // Euclidean projection of the origin onto x + y >= 1 is (½, ½); only the
        // diagonal row binds there, and it binds exactly — no interior margin.
        let (euclid, face) =
            super::project_point_onto_constraint_set_in_metric(&array![0.0, 0.0], None, &set, None)
                .expect("euclidean projection");
        assert!(
            (euclid[0] - 0.5).abs() <= 1e-12 && (euclid[1] - 0.5).abs() <= 1e-12,
            "{euclid:?}"
        );
        assert_eq!(face, vec![2], "the binding row is reported exactly");
        assert!(
            (euclid[0] + euclid[1] - 1.0).abs() <= 1e-12,
            "the point sits ON the face"
        );
        // In the metric diag(1, 4) the same projection minimises x² + 4y² on the
        // face, which is (4/5, 1/5): the metric is honoured, not merely accepted.
        let (metric, face) = super::project_point_onto_constraint_set_in_metric(
            &array![0.0, 0.0],
            Some(&array![1.0, 4.0]),
            &set,
            None,
        )
        .expect("metric projection");
        assert!(
            (metric[0] - 0.8).abs() <= 1e-12 && (metric[1] - 0.2).abs() <= 1e-12,
            "{metric:?}"
        );
        assert_eq!(face, vec![2]);
        // A feasible interior point is returned unchanged with an empty face.
        let (same, face) = super::project_point_onto_constraint_set_in_metric(
            &array![0.7, 0.9],
            Some(&array![3.0, 0.5]),
            &set,
            None,
        )
        .expect("interior projection");
        assert!((same[0] - 0.7).abs() <= 1e-12 && (same[1] - 0.9).abs() <= 1e-12);
        assert!(
            face.is_empty(),
            "no row binds at an interior point: {face:?}"
        );
        // (-1, 0.2) projects onto the line x + y = 1 at x = -0.1, outside the
        // quadrant, so the true projection is the vertex (0, 1) where x >= 0 and
        // x + y >= 1 bind together — both are named.
        let (vertex, mut face) = super::project_point_onto_constraint_set_in_metric(
            &array![-1.0, 0.2],
            None,
            &set,
            None,
        )
        .expect("vertex projection");
        face.sort_unstable();
        assert!(
            vertex[0].abs() <= 1e-12 && (vertex[1] - 1.0).abs() <= 1e-12,
            "{vertex:?}"
        );
        assert_eq!(face, vec![0, 2], "both rows bind at the vertex");
    }

    use super::{
        ACTIVE_SET_INTERIOR_SEED_MARGIN, ACTIVE_SET_KKT_DUAL_FEASIBILITY_TOL,
        ACTIVE_SET_PRIMAL_FEASIBILITY_TOL, ConstraintSet, ConstraintSetOps,
        LinearInequalityConstraints, array_is_finite,
        certify_active_equalities, compute_constraint_kkt_diagnostics,
        constraint_set_rows_tight_at_point, independent_row_positions, independent_tight_rows,
        independent_violated_operator_rows, least_squares,
        nonnegative_cone_multipliers, project_point_strictly_into_feasible_cone,
        project_point_strictly_into_feasible_constraint_set,
        project_stationarity_residual_on_constraint_cone,
        project_stationarity_residual_on_constraint_set,
        scaled_constraint_slack,
        scan_operator_violations, solve_kkt_direction,
        solve_newton_direction_with_linear_constraints, solve_quadratic_with_constraint_set,
        solve_quadratic_with_linear_constraints,
    };
    use crate::estimate::EstimationError;
    use approx::assert_relative_eq;
    use gam_linalg::faer_ndarray::FaerCholesky;
    use gam_problem::KhatriRaoConeConstraints;
    use ndarray::{Array1, Array2, array};

    fn gather_linear_constraint_rows(
        constraints: &LinearInequalityConstraints,
        rows: &[usize],
    ) -> Result<LinearInequalityConstraints, EstimationError> {
        let p = constraints.a.ncols();
        let mut a = Array2::<f64>::zeros((rows.len(), p));
        let mut b = Array1::<f64>::zeros(rows.len());
        for (out, &row) in rows.iter().enumerate() {
            if row >= constraints.a.nrows() {
                crate::bail_invalid_estim!(
                    "active constraint row {} out of bounds for {} rows",
                    row,
                    constraints.a.nrows()
                );
            }
            a.row_mut(out).assign(&constraints.a.row(row));
            b[out] = constraints.b[row];
        }
        LinearInequalityConstraints::new(a, b)
            .map_err(|error| EstimationError::ParameterConstraintViolation(error.to_string()))
    }

    fn moreau_projection_via_strict_qp(
        residual: &Array1<f64>,
        active_a: &Array2<f64>,
    ) -> Option<(Array1<f64>, Array1<f64>)> {
        let p = residual.len();
        let m = active_a.nrows();
        let constraints =
            LinearInequalityConstraints::new(active_a.clone(), Array1::<f64>::zeros(m))
                .ok()?
                .canonicalized()
                .ok()?;

        // Independent oracle: solve the strictly convex primal tangent-cone QP
        // and reconstruct its canonical-face multipliers.
        let identity = Array2::<f64>::eye(p);
        let origin = Array1::<f64>::zeros(p);
        let rhs = -residual;
        let (tangent_direction, tangent_active) =
            solve_quadratic_with_linear_constraints(&identity, &rhs, &origin, &constraints, None)
                .ok()?;
        if !array_is_finite(&tangent_direction) {
            return None;
        }
        let projected = -&tangent_direction;

        let mut lambda_canonical = Array1::<f64>::zeros(m);
        if !tangent_active.is_empty() {
            let gathered = gather_linear_constraint_rows(&constraints, &tangent_active).ok()?;
            let design = gathered.a.t().to_owned();
            let solved =
                least_squares(&design, &(residual + &tangent_direction))?;
            let scale = residual
                .iter()
                .fold(0.0_f64, |acc, &value| acc.max(value.abs()));
            let tol = 100.0 * f64::EPSILON * (p.max(m) as f64) * scale;
            for (position, &row) in tangent_active.iter().enumerate() {
                let value = solved[position];
                if !value.is_finite() || value < -tol {
                    return None;
                }
                lambda_canonical[row] = value.max(0.0);
            }
        }
        let reconstructed = residual - &constraints.a.t().dot(&lambda_canonical);
        let reconstruction_error = reconstructed
            .iter()
            .zip(projected.iter())
            .fold(0.0_f64, |acc, (&left, &right)| {
                acc.max((left - right).abs())
            });
        // Relative to the residual being projected, so the oracle's verdict
        // does not move when the residual is rescaled.
        let scale = residual
            .iter()
            .fold(0.0_f64, |acc, &value| acc.max(value.abs()));
        if reconstruction_error > 1e-8 * scale || !array_is_finite(&lambda_canonical) {
            return None;
        }

        let mut lambda = Array1::<f64>::zeros(m);
        for row in 0..m {
            let norm = active_a.row(row).dot(&active_a.row(row)).sqrt();
            if norm > 0.0 {
                lambda[row] = lambda_canonical[row] / norm;
            }
        }
        Some((projected, lambda))
    }

    #[test]
    fn active_equality_certificate_rejects_public_tolerance_band_drift() {
        // The #979 production endpoint was accepted by the public 1e-8 primal
        // gate while carrying this much active-equality drift. Against a
        // unit-normalized active row, that is many orders above representational
        // roundoff and must not seed the next reduced-face quadratic.
        let active_a = array![[1.0, 0.0]];
        let rhs = array![0.0];
        let direction = array![8.604942e-9, 0.0];
        let certificate = certify_active_equalities(&active_a, &rhs, &direction);
        assert!(
            !certificate.is_certified(),
            "a tolerance-band endpoint is not a roundoff-resolved active equality"
        );
        assert_eq!(certificate.worst_row, 0);
        assert_relative_eq!(certificate.residual, 8.604942e-9, epsilon = 0.0);
        assert!(certificate.residual > 1.0e6 * certificate.allowed);
    }

    #[test]
    fn active_equality_certificate_uses_the_solve_scale_not_the_collapsed_row_scale() {
        // A degenerate face: row 0 is supported only on coordinate 2, and the
        // solve drove that coordinate to a pure-underflow residue while the rest
        // of the direction stayed O(1). This is the ordinary state of a factored
        // cone whose coefficient block has gone to zero — every observation row
        // over that block is tight at once.
        //
        // Bounding the row by `sum_j |a_ij d_j|` alone makes the tolerance
        // collapse WITH the coordinate (~1e-48 here), so the certificate demands
        // an equality residual no f64 arithmetic can produce and the face can
        // never be certified. That is the observed #979 refusal signature:
        // residual/allowed pinned at ~1/eps regardless of the actual geometry.
        let active_a = array![[0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]];
        let rhs = array![0.0, 0.5];
        let collapsed = array![0.5, 0.3, 1.0e-33, 0.0];
        let certificate = certify_active_equalities(&active_a, &rhs, &collapsed);
        assert!(
            certificate.is_certified(),
            "an equality residual {:.3e} that is 1e-33 of the solve scale is \
             roundoff-resolved, not a face defect (allowed {:.3e})",
            certificate.residual,
            certificate.allowed
        );

        // …and the ambient scale does NOT become a blanket loosening: a drift in
        // the public tolerance band on the same face is still refused, because
        // `gamma · ||a_i||_1 · ||d||_inf` is ~1e-16 here, not ~1e-9.
        let drifted = array![0.5, 0.3, 1.0e-9, 0.0];
        let certificate = certify_active_equalities(&active_a, &rhs, &drifted);
        assert!(
            !certificate.is_certified(),
            "a 1e-9 equality drift against an O(1) solve scale is a real defect"
        );
        assert_eq!(certificate.worst_row, 0);
    }

    #[test]
    fn stiff_null_space_solve_returns_roundoff_resolved_active_equality() {
        // A strongly anisotropic SPD metric coupled to an oblique equality.
        // Normwise backward stability against the 1e16 Hessian entry alone is
        // insufficient: the active equality itself must resolve to its
        // length-p dot-product floor.
        let hessian = array![[1.0e16, 1.0e8], [1.0e8, 2.0]];
        let gradient = array![1.0e8, -3.0];
        let active_a = array![[0.6, 0.8]];
        let active_residual = array![1.0e-4];
        let (direction, multiplier) =
            solve_kkt_direction(&hessian, &gradient, &active_a, &active_residual)
                .expect("stiff null-space constrained solve");

        let certificate = certify_active_equalities(&active_a, &active_residual, &direction);
        assert!(
            certificate.is_certified(),
            "active equality residual {:.3e} exceeds its roundoff bound {:.3e}",
            certificate.residual,
            certificate.allowed,
        );
        assert!(multiplier.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn dependent_active_equalities_share_one_null_space() {
        // Two scaled copies of one equality describe one geometric face. The
        // SVD must retain that rank-one row space, optimize in its orthogonal
        // complement, and return a direction satisfying both original rows.
        let hessian = array![[1.0e12, 0.0, 0.0], [0.0, 3.0, 0.5], [0.0, 0.5, 2.0],];
        let gradient = array![2.0e5, -4.0, 1.0];
        let active_a = array![[1.0, 2.0, 0.0], [2.0, 4.0, 0.0]];
        let active_residual = array![1.0e-4, 2.0e-4];
        let (direction, multiplier) =
            solve_kkt_direction(&hessian, &gradient, &active_a, &active_residual)
                .expect("rank-deficient active face must have one certified null space");

        let residual = &active_a.dot(&direction) - &active_residual;
        assert!(
            residual.iter().all(|value| value.abs() <= 1.0e-14),
            "dependent active equations were not resolved: {residual:?}"
        );
        assert!(multiplier.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn warm_face_rows_are_point_local_for_dense_and_operator_constraints() {
        // The previous QP endpoint was x=0, where x>=0 binds, but a trust
        // step accepted only an interior point x=1. Reusing row 0 as an
        // equality at x=1 would solve the wrong problem and drive x back to
        // the stale boundary. The actual quadratic has its feasible minimizer
        // at x=2, so both carriers must discard the slack warm row and return
        // the unconstrained interior minimizer with an empty face.
        let hessian = array![[1.0_f64]];
        let rhs = array![2.0_f64];
        let interior = array![1.0_f64];
        let dense = LinearInequalityConstraints::new(array![[1.0]], array![0.0])
            .expect("one-dimensional half-line");
        let (dense_solution, dense_active) =
            solve_quadratic_with_linear_constraints(&hessian, &rhs, &interior, &dense, Some(&[0]))
                .expect("dense stale-face solve");
        assert_relative_eq!(dense_solution[0], 2.0, epsilon = 1e-12);
        assert!(dense_active.is_empty());

        let factor = std::sync::Arc::new(array![[1.0_f64]]);
        let cone = KhatriRaoConeConstraints::new(factor, vec![0], 1)
            .expect("one-dimensional factored half-line");
        let operator = ConstraintSet::KhatriRaoCone(cone);
        let stale_terminal_face = constraint_set_rows_tight_at_point(&operator, &interior, &[0])
            .expect("terminal face classification");
        assert!(stale_terminal_face.is_empty());
        let (operator_solution, operator_active) =
            solve_quadratic_with_constraint_set(&hessian, &rhs, &interior, &operator, Some(&[0]))
                .expect("operator stale-face solve");
        assert_relative_eq!(operator_solution[0], 2.0, epsilon = 1e-12);
        assert!(operator_active.is_empty());
    }

    /// A `β = 0` seed sits on the boundary of EVERY row of a homogeneous
    /// (`b = 0`) convex/concave second-difference cone — it is the cone vertex.
    /// The strict-interior projection must move it to a point with a strictly
    /// positive scaled slack on every row, so the inner active-set QP starts
    /// from an EMPTY working set rather than an all-rows-active degenerate face
    /// (the #873 cache-dependence root cause). The zero seed is the worst case:
    /// the nearest interior point is unique up to the margin, and a buggy
    /// "min-norm" feasibility fallback would return `0` again.
    #[test]
    fn strict_interior_projection_lifts_vertex_seed_off_every_constraint_row() {
        // Signed second-difference rows of a 5-coefficient concave smooth:
        // -(β_{i+2} - 2β_{i+1} + β_i) ≥ 0 for i = 0..3.
        let p = 5usize;
        let rows = p - 2;
        let mut a = Array2::<f64>::zeros((rows, p));
        for i in 0..rows {
            a[[i, i]] = -1.0;
            a[[i, i + 1]] = 2.0;
            a[[i, i + 2]] = -1.0;
        }
        let constraints = LinearInequalityConstraints::new(a, Array1::zeros(rows))
            .expect("test constraint shape invariant");

        let vertex = Array1::<f64>::zeros(p);
        // The vertex is feasible (all rows exactly tight) but on every boundary.
        for i in 0..rows {
            assert!(
                scaled_constraint_slack(&vertex, &constraints, i).abs() < 1e-12,
                "vertex seed should sit exactly on row {i}"
            );
        }

        let interior = project_point_strictly_into_feasible_cone(&vertex, &constraints)
            .expect("strict-interior projection of the vertex must succeed");
        let min_slack = (0..rows)
            .map(|i| scaled_constraint_slack(&interior, &constraints, i))
            .fold(f64::INFINITY, f64::min);
        assert!(
            min_slack >= 0.5 * ACTIVE_SET_INTERIOR_SEED_MARGIN,
            "projected seed must be strictly interior on every row; min scaled slack = {min_slack:.3e}"
        );
    }

    /// Mirrors `s(x, shape=concave, bc=clamped)`: shape curvature reparameterized
    /// to independent coordinate lower bounds `γ_j ≥ 0` (genuine one-sided rows),
    /// MERGED with a boundary condition encoded as an anti-parallel inequality
    /// PAIR `{r·β ≥ t, −r·β ≥ −t}` (an equality `r·β = t`). A naive
    /// shift-every-row-inward projection turns that pair into the empty set
    /// `t+δ ≤ r·β ≤ t−δ`, fails, and the caller falls back to the cone vertex —
    /// silently reintroducing the #873 seed for the combined case. The
    /// anti-parallel-aware margin must leave the equality pair tight while still
    /// pushing the genuine shape rows strictly interior.
    #[test]
    fn strict_interior_projection_keeps_equality_pairs_tight_with_shape_bounds() {
        let p = 5usize;
        // Rows 0..3: shape lower bounds γ_2,γ_3,γ_4 ≥ 0 (homogeneous, b = 0).
        // Rows 3,4: endpoint equality β_0 = 0 as {e_0·β ≥ 0, −e_0·β ≥ 0}.
        let m = 3 + 2;
        let mut a = Array2::<f64>::zeros((m, p));
        a[[0, 2]] = 1.0;
        a[[1, 3]] = 1.0;
        a[[2, 4]] = 1.0;
        a[[3, 0]] = 1.0;
        a[[4, 0]] = -1.0;
        let constraints = LinearInequalityConstraints::new(a, Array1::zeros(m))
            .expect("test constraint shape invariant");

        // A seed that violates the shape bounds (negative curvature coords) and
        // the equality (β_0 ≠ 0).
        let point = Array1::from_vec(vec![0.7, -0.2, -0.5, -0.3, -0.1]);
        let seed = project_point_strictly_into_feasible_cone(&point, &constraints).expect(
            "strict-interior projection must succeed when an equality pair is present, \
             not collapse to the empty set and fall back to the vertex",
        );

        // Genuine one-sided shape rows are pushed strictly interior.
        for i in 0..3 {
            assert!(
                scaled_constraint_slack(&seed, &constraints, i)
                    >= 0.4 * ACTIVE_SET_INTERIOR_SEED_MARGIN,
                "shape row {i} not strictly interior: scaled slack = {:.3e}",
                scaled_constraint_slack(&seed, &constraints, i)
            );
        }
        // The equality pair stays tight (β_0 ≈ 0), i.e. the seed is projected
        // onto the boundary hyperplane rather than shifted off it.
        assert!(
            seed[0].abs() <= 1e-6,
            "boundary equality must be enforced, got β_0 = {:.3e}",
            seed[0]
        );
    }

    /// A seed that already carries genuine (concave) curvature and clears the
    /// interior margin is returned essentially unchanged — the projection only
    /// nudges boundary/violating seeds, it does not discard usable curvature.
    #[test]
    fn strict_interior_projection_preserves_a_curvature_carrying_seed() {
        let p = 5usize;
        let rows = p - 2;
        let mut a = Array2::<f64>::zeros((rows, p));
        for i in 0..rows {
            a[[i, i]] = -1.0;
            a[[i, i + 1]] = 2.0;
            a[[i, i + 2]] = -1.0;
        }
        let constraints = LinearInequalityConstraints::new(a, Array1::zeros(rows))
            .expect("test constraint shape invariant");
        // A strictly concave coefficient profile (-(j-2)^2): every second
        // difference is -(-2) = +2 > 0 after the concave sign flip, well above
        // the interior margin.
        let seed = Array1::from_iter((0..p).map(|j| -((j as f64 - 2.0).powi(2))));
        let projected = project_point_strictly_into_feasible_cone(&seed, &constraints)
            .expect("already-interior seed must project");
        let max_move = seed
            .iter()
            .zip(projected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_move < 1e-3,
            "strictly-interior curvature-carrying seed should be preserved; max move = {max_move:.3e}"
        );
    }

    #[test]
    fn dense_dual_newton_returns_the_exact_boundary_solution() {
        let hessian = array![[1.0]];
        let gradient = array![-1.0];
        let beta = array![0.0];
        let constraints = LinearInequalityConstraints {
            a: array![[-1.0]],
            b: array![-0.1],
        };
        let mut direction = Array1::zeros(1);
        let mut active_hint = Vec::new();

        solve_newton_direction_with_linear_constraints(
            &hessian,
            &gradient,
            &beta,
            &constraints,
            &mut direction,
            Some(&mut active_hint),
        )
        .expect("finite dual solve should return the unique boundary solution");

        assert_relative_eq!(direction[0], 0.1, epsilon = 1e-12);
        assert_eq!(active_hint, vec![0]);
    }

    #[test]
    fn dense_dual_releases_a_boundary_with_negative_multiplier() {
        // At x=0 under x>=0, gradient=-1 points toward increasing x: the
        // equality multiplier is negative and the exact constrained minimizer
        // leaves the face. A warm row is an ordering hint, not permission to
        // retain that non-KKT boundary.
        let hessian = array![[1.0_f64]];
        let beta = array![0.0_f64];
        let gradient = array![-1.0_f64];
        let constraints =
            LinearInequalityConstraints::new(array![[1.0]], array![0.0]).expect("one-sided bound");
        let mut direction = Array1::<f64>::zeros(1);
        let mut active = vec![0];
        solve_newton_direction_with_linear_constraints(
            &hessian,
            &gradient,
            &beta,
            &constraints,
            &mut direction,
            Some(&mut active),
        )
        .expect("negative-multiplier face must be released");

        assert_relative_eq!(direction[0], 1.0, epsilon = 1e-12);
        assert!(gradient.dot(&direction) < 0.0);
        assert!(active.is_empty(), "descent moves strictly into the cone");
    }

    #[test]
    fn rank_reduce_agrees_with_a_rank_revealing_factorization_on_an_ill_conditioned_face_2600() {
        // Six unit rows sampled from a smooth basis at closely spaced nodes —
        // the shape a spline/Khatri-Rao constraint face actually has — plus one
        // row that is EXACTLY their fourth finite difference. The block's rank
        // is six and the seventh row is redundant by construction, not by
        // tolerance: it is a linear combination of rows already present.
        //
        // What makes it a gate is the SIZE of that combination's coefficients.
        // The kept six run `sigma` from `2.8` down to `3.6e-7`, and a fourth
        // difference of near-collinear rows cancels down to `2e-3`, so
        // Gram-Schmidt subtracts O(1) projections to leave an O(1e-3) residual
        // and then has to see that the rest is zero. A single modified sweep
        // left contamination above the scan's then-tolerance
        // `100*eps*8 = 1.78e-13`, so the row cleared the floor and the scan
        // reported rank SEVEN. Reorthogonalizing once brought it back under.
        // The row's own Gram–Schmidt band (`≈ 1.6e-14`) alone would still keep
        // it (#2469). Its weights on the kept rows sum to about 8000, so the
        // kept directions are only good to about `4e-11` for it, and
        // `ReorthogonalizedRowBasis` calls it dependent.
        //
        // That is #2600's pit arm in miniature: `face_rows = rank + 1` on 90
        // consecutive reduced-face solves, handed to a factorization that
        // refused the block as a singular affine system and ended the fit.
        //
        // The assertion is deliberately NOT a hardcoded six. It is that this
        // scan and a rank-revealing factorization of the same block agree,
        // which is the invariant the physical reduced face needs and the one
        // that was violated.
        use gam_linalg::faer_ndarray::FaerSvd;

        let p = 8usize;
        let independent = 6usize;
        let rows = ill_conditioned_face_2600();

        let (_u, singular, _vt) = rows.svd(false, false).expect("face SVD");
        let singular_max = singular.iter().copied().fold(0.0_f64, f64::max);
        let svd_floor = 100.0 * f64::EPSILON * (rows.nrows().max(p) as f64) * singular_max;
        let svd_rank = singular.iter().filter(|&&s| s > svd_floor).count();
        assert_eq!(
            svd_rank, independent,
            "the fixture must be rank-deficient by construction, not by tolerance \
             (singular values {singular:?})"
        );

        let kept = independent_row_positions(rows.view());
        assert_eq!(
            kept.len(),
            svd_rank,
            "the scan kept rows {kept:?} where the SVD of the same block finds rank {svd_rank}"
        );
    }

    #[test]
    fn zero_rows_add_no_direction() {
        assert!(independent_row_positions(Array2::zeros((2, 2)).view()).is_empty());
    }

    #[test]
    fn cone_projection_solves_nonnegative_least_squares_not_one_way_pruning() {
        let active_a = array![
            [0.85258593, -0.77270261],
            [-1.22152485, 2.05129351],
            [0.22794844, 1.56987265],
        ];
        let residual = array![-0.50524761, -1.10104911];

        let (projected, multipliers) =
            project_stationarity_residual_on_constraint_cone(&residual, &active_a)
                .expect("cone projection should solve");

        let row0 = active_a.row(0);
        let expected_mu0 = row0.dot(&residual) / row0.dot(&row0);
        assert_relative_eq!(multipliers[0], expected_mu0, epsilon = 1e-8);
        assert_relative_eq!(multipliers[1], 0.0, epsilon = 1e-10);
        assert_relative_eq!(multipliers[2], 0.0, epsilon = 1e-10);

        let raw_norm2 = residual.dot(&residual);
        let projected_norm2 = projected.dot(&projected);
        assert!(
            projected_norm2 < raw_norm2 - 0.1,
            "NNLS projection should keep the improving active row: raw={raw_norm2:.6e}, projected={projected_norm2:.6e}"
        );
        let dual = active_a.dot(&projected);
        for (idx, (&mu, &w)) in multipliers.iter().zip(dual.iter()).enumerate() {
            if mu <= 1e-10 {
                assert!(
                    w <= 1e-8,
                    "inactive cone generator {idx} has positive reduced gradient {w:.3e}"
                );
            }
        }
    }

    /// The direct Lawson–Hanson route must agree with the strict-QP Moreau
    /// projection wherever the latter succeeds: both compute the projection
    /// of `residual` onto the polar of the generated cone.
    #[test]
    fn nnls_moreau_projection_matches_strict_qp_route() {
        let cases: Vec<(Array2<f64>, Array1<f64>)> = vec![
            (
                array![
                    [0.85258593, -0.77270261],
                    [-1.22152485, 2.05129351],
                    [0.22794844, 1.56987265],
                ],
                array![-0.50524761, -1.10104911],
            ),
            (array![[1.0, 0.0], [0.0, 1.0]], array![3.0, -2.0]),
            (
                array![[1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [2.0, 2.0, 0.0]],
                array![1.5, 0.25, -0.75],
            ),
        ];
        for (rows, target) in cases {
            let qp = moreau_projection_via_strict_qp(&target, &rows)
                .expect("strict QP route must solve these well-posed instances");
            let (lambda, projected) = nonnegative_cone_multipliers(&rows, &target)
                .expect("LH route must solve the same instances");
            for (left, right) in qp.0.iter().zip(projected.iter()) {
                assert_relative_eq!(left, right, epsilon = 1e-8);
            }
            // λ ≥ 0 and exact reconstruction by construction.
            assert!(lambda.iter().all(|&v| v >= 0.0));
            let reconstructed = &target - &rows.t().dot(&lambda);
            for (left, right) in reconstructed.iter().zip(projected.iter()) {
                assert_relative_eq!(left, right, epsilon = 1e-12);
            }
        }
    }

    /// #2469: the cone projection enters, and certifies polarity for, every
    /// correlation resolved above its own rounding band `γ_p·‖r‖ + ‖band‖`, not
    /// above `1e-10·‖t‖∞`.
    /// - Target `(1e-11, 1)` against the generator `e₁` has correlation `1e-11`: far
    ///   above the band (`≈ 2.2e-16`) and below the replaced `1e-10` cutoff. That
    ///   cutoff returned `λ = 0` with `(1e-11, 1)` as the "projection", which is
    ///   not polar, since `e₁` still has positive correlation with it. The
    ///   projection is `(0, 1)` with `λ = 1e-11`.
    /// - A correlation at rounding level is not entered: the target `e₂` against
    ///   `e₁` is already polar.
    #[test]
    fn nnls_enters_every_correlation_resolved_above_its_band_2469() {
        let rows = array![[1.0, 0.0]];
        let gap = 1.0e-11_f64;
        let band = gam_math::roundoff::accumulation_growth(2) * (1.0 + gap * gap).sqrt();
        assert!(
            gap > band && gap < 1.0e-10,
            "fixture premise: the correlation {gap:.1e} sits between the band {band:.3e} and the \
             replaced 1e-10 cutoff"
        );
        let (lambda, projected) = nonnegative_cone_multipliers(&rows, &array![gap, 1.0])
            .expect("a resolved correlation is projected");
        assert!(
            (lambda[0] - gap).abs() <= band,
            "the resolved correlation enters with its multiplier: {lambda:?}"
        );
        assert!(
            projected[0].abs() <= band,
            "the projection is polar: {projected:?}"
        );
        assert_eq!(projected[1], 1.0);

        let (lambda, projected) =
            nonnegative_cone_multipliers(&rows, &array![0.0, 1.0]).expect("already polar");
        assert_eq!(lambda[0], 0.0);
        assert_eq!(projected, array![0.0, 1.0]);
    }

    #[test]
    fn nnls_projects_axis_cone_exactly() {
        let rows = array![[1.0, 0.0], [0.0, 1.0]];
        let target = array![3.0, -2.0];
        let (lambda, projected) =
            nonnegative_cone_multipliers(&rows, &target).expect("axis cone NNLS");
        assert_relative_eq!(lambda[0], 3.0, epsilon = 1e-10);
        assert_relative_eq!(lambda[1], 0.0, epsilon = 1e-10);
        assert_relative_eq!(projected[0], 0.0, epsilon = 1e-10);
        assert_relative_eq!(projected[1], -2.0, epsilon = 1e-10);
    }

    /// A dependent active row that is weakly aligned with every kept row
    /// individually (`a3 = (a1 + a2)/(2ε)`, pairwise alignment ≈ ε) breaks the
    /// single-target multiplier attribution: `λ/coeff` explodes by `1/ε` and
    /// manufactures phantom huge duals. The existence-form certificate sees the
    /// exact nonnegative closure `g = 1·a3` and must certify stationarity.
    #[test]
    fn nnls_closes_stationarity_on_weakly_aligned_dependent_face() {
        let eps = 1e-8_f64;
        let rows = array![[1.0, eps], [-1.0, eps], [0.0, 1.0]];
        let target = array![0.0, 1.0];
        let (lambda, projected) =
            nonnegative_cone_multipliers(&rows, &target).expect("dependent-face NNLS");
        let closure = projected.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        assert!(
            closure <= 1e-10,
            "λ = e3 closes stationarity exactly; got closure {closure:.3e}"
        );
        assert!(lambda.iter().all(|&v| v >= 0.0));
    }

    /// End-to-end: the constrained Newton solve on the same weakly-aligned
    /// degenerate face must certify the vertex instead of chasing phantom
    /// negative duals into a working-set cycle and refusing (#2298 survival
    /// monotonicity faces, #979 CTN faces).
    #[test]
    fn degenerate_face_with_weak_alignment_certifies_instead_of_cycling() {
        let eps = 1e-8_f64;
        let a = array![[1.0, eps], [-1.0, eps], [0.0, 1.0]];
        let b = array![0.0, 0.0, 0.0];
        let constraints = LinearInequalityConstraints::new(a.clone(), b).expect("constraints");
        let hessian = Array2::<f64>::eye(2);
        // KKT at d* = 0 with λ = e3 ≥ 0: gradient = A^T e3 = a3.
        let gradient = array![0.0, 1.0];
        let beta = array![0.0, 0.0];
        let mut direction = Array1::<f64>::zeros(2);
        solve_newton_direction_with_linear_constraints(
            &hessian,
            &gradient,
            &beta,
            &constraints,
            &mut direction,
            None,
        )
        .expect("the vertex is a certified KKT point; refusal is the #2298 defect");
        let step = direction.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        assert!(
            step <= 1e-8,
            "optimum is the vertex itself; got |d|∞ = {step:.3e}"
        );
    }

    #[test]
    fn cone_projection_preserves_original_multiplier_units_after_row_canonicalization() {
        let residual = array![2.0, -1.0];
        let unit_row = array![[1.0, 0.0]];
        let scaled_row = array![[4.0, 0.0]];

        let (projected_unit, multiplier_unit) =
            project_stationarity_residual_on_constraint_cone(&residual, &unit_row)
                .expect("unit-row cone projection should solve");
        let (projected_scaled, multiplier_scaled) =
            project_stationarity_residual_on_constraint_cone(&residual, &scaled_row)
                .expect("scaled-row cone projection should solve");

        assert_relative_eq!(projected_unit[0], 0.0, epsilon = 1e-12);
        assert_relative_eq!(projected_unit[1], -1.0, epsilon = 1e-12);
        assert_relative_eq!(projected_scaled[0], projected_unit[0], epsilon = 1e-12);
        assert_relative_eq!(projected_scaled[1], projected_unit[1], epsilon = 1e-12);
        assert_relative_eq!(multiplier_unit[0], 2.0, epsilon = 1e-12);
        assert_relative_eq!(multiplier_scaled[0], 0.5, epsilon = 1e-12);

        let reconstructed_unit = &residual - &unit_row.t().dot(&multiplier_unit);
        let reconstructed_scaled = &residual - &scaled_row.t().dot(&multiplier_scaled);
        assert_relative_eq!(reconstructed_unit[0], projected_unit[0], epsilon = 1e-12);
        assert_relative_eq!(
            reconstructed_scaled[0],
            projected_scaled[0],
            epsilon = 1e-12
        );
    }

    // #2601 — a cone-projection REFUSAL must be visible in what a reader is
    // shown, not only in a field nobody rendered.
    //
    // `project_stationarity_residual_on_constraint_cone` returns `None` on a
    // non-finite target, so a non-finite gradient on a fully active face drives
    // the production diagnostic down the real refusal path. Both facts then have
    // to hold: the flag is set, and the note that carries it into a rendered
    // verdict is non-empty and says the residual is unprojected.
    #[test]
    fn a_refused_cone_projection_is_named_in_the_rendered_verdict_2601() {
        // β on the boundary of both rows, so the face is fully active and the
        // projector is actually reached (it is skipped on an empty face).
        let beta = array![0.0, 0.0];
        let constraints = LinearInequalityConstraints {
            a: array![[1.0, 0.0], [0.0, 1.0]],
            b: array![0.0, 0.0],
        };

        let finite =
            compute_constraint_kkt_diagnostics(&beta, &array![1.0, 2.0], 2.0, &constraints);
        assert!(
            !finite.cone_projection_refused,
            "a finite gradient on a full-rank active face must be projected, not refused"
        );
        assert_eq!(
            finite.cone_projection_note(),
            "",
            "a projection that happened must contribute no note"
        );

        let refused = compute_constraint_kkt_diagnostics(
            &beta,
            &array![f64::NAN, 2.0],
            f64::NAN,
            &constraints,
        );
        assert_eq!(
            refused.n_active, 2,
            "the fixture must reach the projector: an empty active face skips it entirely"
        );
        assert!(
            refused.cone_projection_refused,
            "a non-finite target is one of the projector's documented refusals"
        );
        assert!(
            refused.cone_projection_note().contains("REFUSED"),
            "the rendered note must name the refusal; got {:?}",
            refused.cone_projection_note()
        );
        assert!(
            refused.cone_projection_note().contains("UNPROJECTED"),
            "the note must say the reported stat was never projected; got {:?}",
            refused.cone_projection_note()
        );
    }

    // #500: the KKT primal residual must be the *geometric* distance to the
    // constraint hyperplane — invariant to how the constraint row is scaled.
    // A B-spline endpoint-derivative clamp carries a large row norm, so the
    // raw slack `a·β − b` of a near-feasible iterate is inflated by ‖a‖ and a
    // downstream raw primal gate would spuriously refuse it. The same geometry
    // expressed with a unit-norm row must yield the same primal.
    #[test]
    fn kkt_primal_is_per_row_scale_invariant() {
        // β sits 2.071e-8 on the infeasible side of the hyperplane `row·β ≥ 0`
        // (the exact geometric residual reported in #500's startup abort).
        let geometric_violation = 2.071e-8_f64;
        let gradient = Array1::<f64>::zeros(2);

        // Unit-norm row: raw slack == geometric distance.
        let beta_unit = array![-geometric_violation, 0.0];
        let unit = LinearInequalityConstraints {
            a: array![[1.0, 0.0]],
            b: array![0.0],
        };
        let diag_unit = compute_constraint_kkt_diagnostics(&beta_unit, &gradient, 0.0, &unit);

        // Same hyperplane, row scaled ×1000: raw slack would be 2.071e-5, but
        // the *scaled* primal must still equal the geometric distance.
        let beta_big = array![-geometric_violation, 0.0];
        let big = LinearInequalityConstraints {
            a: array![[1000.0, 0.0]],
            b: array![0.0],
        };
        let diag_big = compute_constraint_kkt_diagnostics(&beta_big, &gradient, 0.0, &big);

        assert_relative_eq!(
            diag_unit.primal_feasibility,
            geometric_violation,
            epsilon = 1e-14
        );
        assert_relative_eq!(
            diag_big.primal_feasibility,
            geometric_violation,
            epsilon = 1e-14
        );
        // The scaled diagnostic must NOT report the ‖a‖-inflated raw slack.
        assert!(
            diag_big.primal_feasibility < 1e-7,
            "scaled primal {:.3e} should pass a 1e-7 gate; raw slack would be {:.3e}",
            diag_big.primal_feasibility,
            1000.0 * geometric_violation
        );
    }

    // A B-spline `bc=clamped`/`bc=anchored` constraint is an EQUALITY
    // `a·β = b` encoded as two opposing inequalities `a·β ≥ b` and
    // `−a·β ≥ −b`. The active-set solver must drive the unconstrained
    // optimum back onto the hyperplane `a·β = b`. This is the isolated
    // analogue of the `bc=clamped` startup-validation abort: the exact
    // validation solve left `a·β ≈ 7.76` instead of 0, so the KKT primal
    // residual blew past tolerance and every seed was refused.
    #[test]
    fn opposing_inequality_pair_pins_equality_to_target() {
        // Minimize ½‖β‖² − rhs·β  (H = I) ⇒ unconstrained optimum β* = rhs.
        // rhs = [5,5,0,0] ⇒ a·β* = 10 with a = [1,1,0,0].
        // The opposing pair must pull a·β back to the target 0.
        let hessian = array![
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let rhs = array![5.0, 5.0, 0.0, 0.0];
        let beta_start = Array1::<f64>::zeros(4);
        let constraints = LinearInequalityConstraints {
            a: array![[1.0, 1.0, 0.0, 0.0], [-1.0, -1.0, 0.0, 0.0]],
            b: array![0.0, 0.0],
        };

        let (beta, _active) = solve_quadratic_with_linear_constraints(
            &hessian,
            &rhs,
            &beta_start,
            &constraints,
            None,
        )
        .expect("opposing-inequality equality QP must solve");

        let a_dot_beta = beta[0] + beta[1];
        assert!(
            a_dot_beta.abs() < 1e-8,
            "opposing inequalities must pin a·β to 0, got {a_dot_beta:.6e} (β = {beta:?})"
        );
    }

    // Same as above but with a non-zero target and a large row norm — the
    // exact shape of a B-spline endpoint-derivative clamp, whose rows carry
    // ‖a‖ ≫ 1. The equality must still be pinned in geometric coordinates.
    #[test]
    fn opposing_inequality_pair_pins_scaled_equality_to_nonzero_target() {
        let hessian = array![
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let rhs = array![5.0, 5.0, 0.0, 0.0];
        let beta_start = Array1::<f64>::zeros(4);
        // Row scaled ×1000 (mimics a derivative-clamp row norm) with target 3000
        // ⇒ geometric target a·β = 3.0 in unit coordinates.
        let constraints = LinearInequalityConstraints {
            a: array![[1000.0, 1000.0, 0.0, 0.0], [-1000.0, -1000.0, 0.0, 0.0]],
            b: array![3000.0, -3000.0],
        };

        let (beta, _active) = solve_quadratic_with_linear_constraints(
            &hessian,
            &rhs,
            &beta_start,
            &constraints,
            None,
        )
        .expect("scaled opposing-inequality equality QP must solve");

        let a_dot_beta = 1000.0 * (beta[0] + beta[1]);
        assert!(
            (a_dot_beta - 3000.0).abs() < 1e-5,
            "opposing inequalities must pin a·β to 3000, got {a_dot_beta:.6e} (β = {beta:?})"
        );
    }

    // `bc=clamped` at BOTH ends produces TWO opposing-inequality equalities
    // (4 rows total). The real abort reports `active=2/4` — only ONE of the
    // two equalities is being pinned. Reproduce two independent equalities
    // and require BOTH to be driven to their targets.
    #[test]
    fn two_opposing_inequality_equalities_both_pinned() {
        let hessian = array![
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let rhs = array![5.0, 5.0, 5.0, 5.0];
        let beta_start = Array1::<f64>::zeros(4);
        // Equality A: β0 + β1 = 0 (rows 0,1). Equality B: β2 + β3 = 0 (rows 2,3).
        let constraints = LinearInequalityConstraints {
            a: array![
                [1.0, 1.0, 0.0, 0.0],
                [-1.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 1.0],
                [0.0, 0.0, -1.0, -1.0],
            ],
            b: array![0.0, 0.0, 0.0, 0.0],
        };

        let (beta, _active) = solve_quadratic_with_linear_constraints(
            &hessian,
            &rhs,
            &beta_start,
            &constraints,
            None,
        )
        .expect("two-equality QP must solve");

        assert!(
            (beta[0] + beta[1]).abs() < 1e-8,
            "equality A not pinned: β0+β1 = {:.6e}",
            beta[0] + beta[1]
        );
        assert!(
            (beta[2] + beta[3]).abs() < 1e-8,
            "equality B not pinned: β2+β3 = {:.6e}",
            beta[2] + beta[3]
        );
    }

    // Faithful to the failing fit: the penalized IRLS Hessian `X'WX + λS`
    // with λ at the over-smoothing ceiling is severely ill-conditioned — the
    // penalty `S` is rank-deficient (null space = the unpenalized polynomial
    // part), so directions in null(S) are governed by a tiny `X'WX` block
    // while penalized directions carry a huge λ. The opposing-inequality
    // equalities must STILL be pinned under this conditioning.
    #[test]
    fn opposing_inequality_equalities_pinned_under_ill_conditioned_penalty() {
        // H = diag(1, 1, λ, λ) with λ = 1e8 — penalized directions 2,3 are
        // ~1e8 stiffer than the data directions 0,1.
        let lam = 1.0e8_f64;
        let hessian = array![
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, lam, 0.0],
            [0.0, 0.0, 0.0, lam],
        ];
        let rhs = array![5.0, 5.0, 5.0, 5.0];
        let beta_start = Array1::<f64>::zeros(4);
        // Two equalities that COUPLE a stiff and a soft coordinate, like a
        // B-spline derivative row spanning penalized and unpenalized parts:
        // A: β0 + β2 = 0, B: β1 + β3 = 0.
        let constraints = LinearInequalityConstraints {
            a: array![
                [1.0, 0.0, 1.0, 0.0],
                [-1.0, 0.0, -1.0, 0.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, -1.0, 0.0, -1.0],
            ],
            b: array![0.0, 0.0, 0.0, 0.0],
        };

        let (beta, _active) = solve_quadratic_with_linear_constraints(
            &hessian,
            &rhs,
            &beta_start,
            &constraints,
            None,
        )
        .expect("ill-conditioned two-equality QP must solve");

        assert!(
            (beta[0] + beta[2]).abs() < 1e-6,
            "equality A not pinned under ill-conditioning: β0+β2 = {:.6e}",
            beta[0] + beta[2]
        );
        assert!(
            (beta[1] + beta[3]).abs() < 1e-6,
            "equality B not pinned under ill-conditioning: β1+β3 = {:.6e}",
            beta[1] + beta[3]
        );
    }

    /// A row violated by `δ` at the free minimizer has the multiplier
    /// `δ / nᵀH⁻¹n`. With curvatures from `1e-3` to `1e9` that is below the
    /// rounding of the gradient, about `1e-7`, so its recomputed sign is noise.
    /// Releasing the row on that sign puts it back in violation, and the solve
    /// used to alternate between the two faces until its work limit refused it.
    #[test]
    fn a_weakly_active_row_on_a_stiff_quadratic_does_not_cycle() {
        let normal = Array1::<f64>::from_elem(3, 3.0_f64.sqrt().recip());
        let target = array![1.0, -0.5, 0.7];
        for step in 0..40 {
            let (sin, cos) = (0.1 + 0.07 * f64::from(step)).sin_cos();
            let turn = array![[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]]
                .dot(&array![[1.0, 0.0, 0.0], [0.0, cos, -sin], [0.0, sin, cos]]);
            let scaled = &turn * &array![1.0e9, 1.0, 1.0e-3];
            let hessian = scaled.dot(&turn.t());
            let hessian = 0.5 * (&hessian + &hessian.t());
            let rhs = hessian.dot(&target);
            for violation in [1.0e-6, 1.0e-5, 1.0e-4] {
                let bound = normal.dot(&target) + violation;
                let constraints = LinearInequalityConstraints {
                    a: normal.clone().insert_axis(ndarray::Axis(0)),
                    b: array![bound],
                };
                let (beta, _) = solve_quadratic_with_linear_constraints(
                    &hessian,
                    &rhs,
                    &target,
                    &constraints,
                    None,
                )
                .unwrap_or_else(|error| {
                    panic!("step {step}, violation {violation:e}: {error}")
                });
                assert!(
                    normal.dot(&beta) >= bound - ACTIVE_SET_PRIMAL_FEASIBILITY_TOL,
                    "step {step}, violation {violation:e}: row left at {:e} below its bound",
                    bound - normal.dot(&beta)
                );
            }
        }
    }

    // ==== gam#2306: operator (ConstraintSet) solver vs dense oracle ====

    /// Small Khatri-Rao cone whose dense materialization is exact: Ψ is
    /// 4 × 2, coefficient block is 3 × 2 (row 0 unconstrained location,
    /// rows 1–2 coupled), so p = 6 and the cone has 8 rows.
    fn small_cone() -> KhatriRaoConeConstraints {
        let psi = array![[1.0_f64, 0.2], [1.0, -0.4], [1.0, 1.3], [1.0, 0.8],];
        KhatriRaoConeConstraints::new(std::sync::Arc::new(psi), vec![1, 2], 3).expect("small cone")
    }

    fn rows_at_origin(set: &ConstraintSet) -> Vec<usize> {
        independent_tight_rows(set, Array1::zeros(set.ncols()).view(), 1e-8).expect("reduce")
    }

    fn dense_set(a: Array2<f64>) -> ConstraintSet {
        let bounds = Array1::zeros(a.nrows());
        ConstraintSet::Dense(LinearInequalityConstraints::new(a, bounds).expect("dense"))
    }

    fn cone_set(psi: Array2<f64>, coupled: Vec<usize>) -> ConstraintSet {
        let blocks = coupled.len() + 1;
        ConstraintSet::KhatriRaoCone(
            KhatriRaoConeConstraints::new(std::sync::Arc::new(psi), coupled, blocks).expect("cone"),
        )
    }

    /// Every row binds at the origin, so what is left is the first row of each
    /// direction. #2469: after `e₁`, the residual `3e-14` is above the Gram–Schmidt
    /// band (`≈1.6e-15`) and is a direction of its own.
    #[test]
    fn tight_rows_reduce_to_the_first_row_of_each_direction() {
        for (rows, expected) in [
            (array![[1.0_f64, 0.0], [0.0, 1.0]], vec![0, 1]),
            (array![[1.0, 0.0], [0.0, 1.0], [2.0, 0.0]], vec![0, 1]),
            (array![[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], vec![0, 1]),
            (array![[1.0, 0.0], [2.0, 0.0], [1.0, 1.0]], vec![0, 2]),
            (array![[0.0, 0.0], [0.0, 1.0]], vec![1]),
            (array![[1.0, 0.0, 0.0], [1.0, 3.0e-14, 0.0]], vec![0, 1]),
            (
                array![[1.0, 0.0, 0.0], [1.0, 1.0e-10, 0.0], [3.0, 3.0e-10, 0.0]],
                vec![0, 1],
            ),
        ] {
            assert_eq!(rows_at_origin(&dense_set(rows.clone())), expected, "{rows:?}");
            assert_eq!(rows_at_origin(&cone_set(rows.clone(), vec![1])), expected, "{rows:?}");
        }
    }

    #[test]
    fn a_slack_row_is_not_on_the_face() {
        let set = dense_set(array![[1.0_f64, 0.0], [0.0, 1.0]]);
        let rows = independent_tight_rows(&set, array![1.0, 0.0].view(), 1e-8).expect("reduce");
        assert_eq!(rows, vec![1]);
    }

    /// Slots of a cone have disjoint support, and ids run `slot·n + row`.
    #[test]
    fn each_cone_slot_is_reduced_on_its_own() {
        let set = cone_set(array![[1.0_f64, 0.0], [0.0, 1.0]], vec![1, 2]);
        assert_eq!(rows_at_origin(&set), vec![0, 1, 2, 3]);
    }

    /// The first member has one row over three columns, so the row offset of the
    /// second (1) and its coefficient offset (3) differ (#2368).
    #[test]
    fn block_diagonal_rows_are_numbered_by_rows_and_not_by_columns() {
        let place = |col_start, a| gam_problem::PlacedConstraintBlock {
            col_start,
            set: dense_set(a),
        };
        let set = ConstraintSet::block_diagonal(
            vec![
                place(0, array![[1.0_f64, 0.0, 0.0]]),
                place(3, array![[1.0, 0.0], [2.0, 0.0], [0.0, 1.0]]),
            ],
            5,
        )
        .expect("block-diagonal");
        assert_eq!(rows_at_origin(&set), vec![0, 1, 3]);
    }

    /// Deterministic PD Hessian with off-diagonal coupling so active-set
    /// choices are not axis-trivial.
    fn coupled_pd_hessian(p: usize) -> Array2<f64> {
        let mut h = Array2::<f64>::eye(p) * 2.0;
        for i in 0..p {
            for j in 0..p {
                if i != j {
                    h[[i, j]] = 0.3 / (1.0 + (i as f64 - j as f64).abs());
                }
            }
        }
        h
    }

    #[test]
    fn operator_cone_qp_matches_dense_oracle_when_constraints_bind() {
        let cone = small_cone();
        let set = ConstraintSet::KhatriRaoCone(cone.clone());
        let dense = cone.to_dense().expect("dense oracle");
        let p = set.ncols();
        let hessian = coupled_pd_hessian(p);
        // rhs pulls the coupled rows negative so the unconstrained optimum
        // violates the cone and several rows must bind.
        let rhs = array![0.5_f64, -0.3, -2.0, 1.0, -1.5, -0.7];
        // Feasible start: coupled coefficient rows give strictly positive
        // functionals under every Ψ row (constant 1 with small slope loads).
        let beta_start = array![0.0_f64, 0.0, 1.0, 0.1, 1.0, 0.1];

        let (beta_op, mut active_op) =
            solve_quadratic_with_constraint_set(&hessian, &rhs, &beta_start, &set, None)
                .expect("operator solve");
        let (beta_dense, mut active_dense) =
            solve_quadratic_with_linear_constraints(&hessian, &rhs, &beta_start, &dense, None)
                .expect("dense solve");

        for j in 0..p {
            assert!(
                (beta_op[j] - beta_dense[j]).abs() < 1e-7,
                "operator/dense coefficient {j} mismatch: {} vs {}",
                beta_op[j],
                beta_dense[j]
            );
        }
        // The binding face must agree GEOMETRICALLY: both carriers land on the
        // same point (asserted above), so every reported active row must be
        // tight there, and both must carry the same number of independent
        // rows. Exact row-id equality is too strong — the fixture's coupled
        // rows admit alternate representations of the same face, and which
        // redundant row a carrier keeps is a tie-break, not semantics.
        active_op.sort_unstable();
        active_dense.sort_unstable();
        let values_at_solution = set.values(beta_op.view()).expect("values at solution");
        let tight_at_solution: Vec<usize> = (0..set.nrows())
            .filter(|&row| {
                let norm = set.row_norm(row).expect("norm");
                norm > 0.0 && values_at_solution[row] / norm <= 1e-7
            })
            .collect();
        for &row in active_op.iter().chain(active_dense.iter()) {
            assert!(
                tight_at_solution.contains(&row),
                "reported active row {row} is not tight at the common solution \
                 (op face {active_op:?}, dense face {active_dense:?}, tight {tight_at_solution:?})"
            );
        }
        assert_eq!(
            active_op.len(),
            active_dense.len(),
            "carriers disagree on the face dimension: op {active_op:?} vs dense {active_dense:?}"
        );
        assert!(
            !active_op.is_empty(),
            "fixture must actually bind at least one cone row"
        );
        // And the operator answer must be feasible on the full cone.
        let values = set.values(beta_op.view()).expect("values");
        let (worst, _) = set.max_scaled_violation(beta_op.view()).expect("violation");
        assert!(worst <= 1e-8, "operator answer infeasible: {worst:.3e}");
        assert_eq!(values.len(), 8);
    }

    #[test]
    fn operator_metric_dual_solves_the_non_diagonal_projection() {
        // Nonnegative quadrant with a genuinely coupled metric. The free
        // solution violates x>=0. On the binding face x=0, the exact minimizer
        // is y=1 and its row multiplier is 2:
        //
        // H [0,1]' - rhs = [2,0]'.
        //
        // An identity-metric Moreau projection would return a different point,
        // so this pins the H-metric dual rather than only cone feasibility.
        let psi = array![[1.0_f64, 0.0], [0.0, 1.0]];
        let cone = KhatriRaoConeConstraints::new(std::sync::Arc::new(psi), vec![0], 1)
            .expect("nonnegative quadrant");
        let set = ConstraintSet::KhatriRaoCone(cone);
        let hessian = array![[4.0_f64, 1.0], [1.0, 2.0]];
        let rhs = array![-1.0_f64, 2.0];
        let beta_start = array![0.0_f64, 0.0];

        let (candidate, active) =
            solve_quadratic_with_constraint_set(&hessian, &rhs, &beta_start, &set, None)
                .expect("strict metric projection");

        assert_relative_eq!(candidate[0], 0.0, epsilon = 1e-12);
        assert_relative_eq!(candidate[1], 1.0, epsilon = 1e-12);
        assert_eq!(active, vec![0]);
        let gradient = hessian.dot(&candidate) - rhs;
        assert_relative_eq!(gradient[0], 2.0, epsilon = 1e-12);
        assert_relative_eq!(gradient[1], 0.0, epsilon = 1e-12);
    }

    /// A KKT tolerance is an acceptance bound, not permission for a warm face to
    /// change the unique minimizer of a strictly convex QP. Here the free
    /// optimum is `epsilon` inside the cone while the warm boundary face has a
    /// negative multiplier whose magnitude is only half the dual tolerance.
    /// The history-independent Moreau solve must return the interior optimum,
    /// not retain the numerically admissible but suboptimal boundary point.
    #[test]
    fn operator_metric_dual_uses_the_certificate_multiplier_cone_2432() {
        let psi = array![[1.0_f64, 0.0], [0.0, 1.0]];
        let cone = KhatriRaoConeConstraints::new(std::sync::Arc::new(psi), vec![0], 1)
            .expect("nonnegative quadrant");
        let set = ConstraintSet::KhatriRaoCone(cone);
        let hessian = Array2::<f64>::eye(2);
        let epsilon = 0.5 * ACTIVE_SET_KKT_DUAL_FEASIBILITY_TOL;
        let rhs = array![epsilon, 1.0];
        let beta_start = array![0.0_f64, 0.0];

        let (candidate, active) =
            solve_quadratic_with_constraint_set(&hessian, &rhs, &beta_start, &set, Some(&[0]))
                .expect("warm face must not perturb the unique cone projection");

        assert!(
            active.is_empty(),
            "the exact interior optimum has no active cone row"
        );
        assert_relative_eq!(candidate[0], epsilon, epsilon = 1e-14);
        assert_relative_eq!(candidate[1], 1.0, epsilon = 1e-14);
        let gradient = hessian.dot(&candidate) - rhs;
        assert_relative_eq!(gradient[0], 0.0, epsilon = 1e-14);
        assert_relative_eq!(gradient[1], 0.0, epsilon = 1e-14);
    }

    /// Exact reduced analogue of the public competing-risks failure shared by
    /// #2366/#2432. The supplied point is feasible and exactly three of 332 rows
    /// are tight, but its face certificate has the observed signature:
    /// negative dual `6.987e-1` and tangential stationarity residual `1.130e1`.
    /// Feasibility is therefore not a QP solution. Both a cold solve and a warm
    /// solve seeded with that wrong face must return the same unique KKT point,
    /// with strictly-positive multipliers on the two rows that truly bind.
    #[test]
    fn dense_metric_dual_leaves_feasible_nonstationary_three_of_332_face_2432() {
        let p = 5usize;
        let m = 332usize;
        let mut a = Array2::<f64>::zeros((m, p));
        let mut b = Array1::<f64>::from_elem(m, -100.0);
        for row in 0..3 {
            a[[row, row]] = 1.0;
            b[row] = 0.0;
        }
        // The remaining rows are deliberately slack but non-vacuous. They pin
        // the production cardinality without changing the five-dimensional
        // geometry of the bad face.
        for row in 3..m {
            a[[row, (row - 3) % p]] = 1.0;
        }
        let constraints =
            LinearInequalityConstraints::new(a, b).expect("332-row dense constraint system");
        let hessian = Array2::from_diag(&array![1.0_f64, 2.0, 3.0, 1.0, 4.0]);
        let rhs = array![0.6987_f64, -2.0, -3.0, -11.3, 0.0];
        let wrong_face_point = Array1::<f64>::zeros(p);

        let (cold, cold_active) = solve_quadratic_with_linear_constraints(
            &hessian,
            &rhs,
            &wrong_face_point,
            &constraints,
            None,
        )
        .expect("cold finite dual solve");
        let (warm, warm_active) = solve_quadratic_with_linear_constraints(
            &hessian,
            &rhs,
            &wrong_face_point,
            &constraints,
            Some(&[0, 1, 2]),
        )
        .expect("wrong-face warm hint must affect ordering only");

        assert!(
            cold.iter()
                .zip(warm.iter())
                .all(|(&left, &right)| left.to_bits() == right.to_bits()),
            "strictly-convex QP answer must be bitwise warm-history independent: \
             cold={cold:?}, warm={warm:?}"
        );
        assert_eq!(cold_active, vec![1, 2]);
        assert_eq!(warm_active, vec![1, 2]);
        let expected = array![0.6987_f64, 0.0, 0.0, -11.3, 0.0];
        for (&actual, &target) in cold.iter().zip(expected.iter()) {
            assert_relative_eq!(actual, target, epsilon = 1e-13);
        }

        let gradient = hessian.dot(&cold) - &rhs;
        let active_rows = LinearInequalityConstraints::new(
            constraints.a.select(ndarray::Axis(0), &[1, 2]),
            constraints.b.select(ndarray::Axis(0), &[1, 2]),
        )
        .expect("true active face");
        let (_, system_multipliers) =
            solve_kkt_direction(&hessian, &gradient, &active_rows.a, &Array1::zeros(2))
                .expect("true-face multiplier reconstruction");
        let multipliers = -system_multipliers;
        assert_relative_eq!(multipliers[0], 2.0, epsilon = 1e-13);
        assert_relative_eq!(multipliers[1], 3.0, epsilon = 1e-13);
        assert!(
            multipliers.iter().all(|&value| value > 0.0),
            "the returned face must carry nonnegative KKT multipliers"
        );
        let certified = compute_constraint_kkt_diagnostics(
            &cold,
            &gradient,
            super::gradient_inf_norm(&gradient),
            &constraints,
        );
        assert!(certified.primal_feasibility <= 1e-14);
        assert!(certified.dual_feasibility <= 1e-14);
        assert!(certified.complementarity <= 1e-14);
        assert!(certified.stationarity <= 1e-13);
    }

    /// A globalized CTN step can retain only a small subset of the previous
    /// endpoint face. The next H-metric projection must recover every missing
    /// independent normal direction in one separator batch, not pay one dense
    /// face solve per observation-row id.
    #[test]
    fn operator_metric_projection_batches_a_partial_warm_face_979() {
        let rows = 24_000;
        let p = 24;
        let psi = Array2::from_shape_fn(
            (rows, p),
            |(row, column)| {
                if column == row % p { 1.0 } else { 0.0 }
            },
        );
        let cone = KhatriRaoConeConstraints::new(std::sync::Arc::new(psi), vec![0], 1)
            .expect("many-row coordinate cone");
        let set = ConstraintSet::KhatriRaoCone(cone);
        let hessian = Array2::<f64>::eye(p);
        let rhs = Array1::<f64>::from_elem(p, -1.0);
        let beta_start = Array1::<f64>::zeros(p);
        let warm = [0usize, 1, 2, 3];

        let ops = ConstraintSetOps::new(&set, 0.0).expect("operator geometry");
        let unconstrained = rhs.clone();
        let values = ops.values(&unconstrained).expect("free values");
        let mut is_active = vec![false; rows];
        for &row in &warm {
            is_active[row] = true;
        }
        let scan = scan_operator_violations(&ops, &values, &is_active).expect("scan");
        let selected =
            independent_violated_operator_rows(&ops, &warm, &scan.inactive, p - warm.len())
                .expect("batch separation");
        assert_eq!(
            selected.len(),
            p - warm.len(),
            "one scan must recover every coefficient-space direction missing from the warm face"
        );

        let (candidate, active) =
            solve_quadratic_with_constraint_set(&hessian, &rhs, &beta_start, &set, Some(&warm))
                .expect("batched metric projection");
        assert!(
            candidate.iter().all(|value| value.abs() <= 1e-12),
            "projection onto the repeated coordinate cone must be the origin: {candidate:?}"
        );
        assert_eq!(
            active.len(),
            p,
            "the returned face must contain one representative per independent coordinate"
        );
    }

    /// The strict-interior repair is an identity-metric projection, so a
    /// carrier with many repeated observation rows must cost one finite dual
    /// face in coefficient space. Row cardinality may increase operator-scan
    /// work; it must never restore the retired row-count pivot budget that made
    /// the 320k-row CTN repair grind until the command timeout.
    #[test]
    fn operator_strict_interior_projection_is_coefficient_bounded_on_repeated_rows_979() {
        let rows = 24_000;
        let p = 24;
        let psi = Array2::from_shape_fn(
            (rows, p),
            |(row, column)| {
                if column == row % p { 1.0 } else { 0.0 }
            },
        );
        let cone = KhatriRaoConeConstraints::new(std::sync::Arc::new(psi), vec![0], 1)
            .expect("many-row coordinate cone");
        let set = ConstraintSet::KhatriRaoCone(cone);
        let point = Array1::<f64>::from_elem(p, -1.0);

        let projected = project_point_strictly_into_feasible_constraint_set(&point, &set)
            .expect("finite dual strict-interior projection");
        let values = set.values(projected.view()).expect("projected values");
        for row in 0..set.nrows() {
            let norm = set.row_norm(row).expect("row norm");
            let scaled_slack = values[row] / norm;
            assert!(
                scaled_slack >= 0.5 * ACTIVE_SET_INTERIOR_SEED_MARGIN - 1e-9,
                "row {row} missed the certified interior: {scaled_slack:.3e}"
            );
        }
        for (column, value) in projected.iter().enumerate() {
            assert!(
                *value < ACTIVE_SET_INTERIOR_SEED_MARGIN + 1e-8,
                "identity projection moved coordinate {column} past its nearest interior face: {value:.3e}"
            );
        }
    }

    #[test]
    fn operator_scan_separates_primal_feasibility_from_active_equality_979() {
        let psi = array![[1.0_f64, 0.0], [0.0, 1.0]];
        let cone = KhatriRaoConeConstraints::new(std::sync::Arc::new(psi), vec![0], 1)
            .expect("two-row operator cone");
        let set = ConstraintSet::KhatriRaoCone(cone);
        let ops = ConstraintSetOps::new(&set, 0.0).expect("operator geometry");
        // Row zero has drifted to the feasible side of its nominal equality.
        // This is public-primal feasible but not a certified active face: the
        // two contracts must remain distinct.
        let beta = array![2.0 * ACTIVE_SET_PRIMAL_FEASIBILITY_TOL, 1.0];
        let values = ops.values(&beta).expect("operator values");
        let scan = scan_operator_violations(&ops, &values, &[true, false])
            .expect("full-set violation scan");

        assert!(
            scan.inactive.is_empty(),
            "an active equality is not an admissible entering separator"
        );
        assert!(
            scan.is_primal_feasible(),
            "positive active-row slack is feasible for the one-sided public contract"
        );
        assert_relative_eq!(scan.worst.violation, 0.0, epsilon = 0.0);

        let active_rows = ops.gather_unit_rows(&[0]).expect("one-row active equality");
        let equality = certify_active_equalities(&active_rows.a, &active_rows.b, &beta);
        assert_eq!(
            equality.worst_row, 0,
            "the only active row must own the equality residual"
        );
        assert!(
            !equality.is_certified(),
            "feasible-side drift must still fail the two-sided active-equality certificate"
        );
        assert!(
            equality.residual > equality.allowed,
            "active equality residual {:.3e} must exceed its roundoff bound {:.3e}",
            equality.residual,
            equality.allowed,
        );
    }

    #[test]
    fn operator_metric_projection_finishes_a_separator_after_partial_drop_979() {
        // Unit normals n0=(1,0) and n1=(c,s), with H=I. The free point is
        // chosen so admitting n0 first and then pivoting toward n1 releases n0
        // with only half the public feasibility tolerance left on n1.
        //
        // The pre-fix dual loop abandoned n1 at that point. Its partial step
        // had already added a positive n1 multiplier to beta, but n1 was not
        // recorded in the active state; terminal conditioning therefore reset
        // to the free point and row-order refill repeated the same two pivots
        // through every conditioning round. The true unique optimum has only
        // n1 active and n0 strictly feasible.
        let sine = 0.1_f64;
        let cosine = (1.0 - sine * sine).sqrt();
        let residual_after_drop = 0.5 * ACTIVE_SET_PRIMAL_FEASIBILITY_TOL;
        let psi = array![[1.0_f64, 0.0], [cosine, sine]];
        let cone = KhatriRaoConeConstraints::new(std::sync::Arc::new(psi), vec![0], 1)
            .expect("partial-drop operator cone");
        let set = ConstraintSet::KhatriRaoCone(cone);
        let hessian = Array2::<f64>::eye(2);
        let unconstrained = array![-1.0_f64, -sine / cosine - residual_after_drop / sine];
        let beta_start = Array1::<f64>::zeros(2);

        let (candidate, active) = solve_quadratic_with_constraint_set(
            &hessian,
            &unconstrained,
            &beta_start,
            &set,
            Some(&[0]),
        )
        .expect("a pending separator must survive its partial dual drop");

        let normal = array![cosine, sine];
        let multiplier = -normal.dot(&unconstrained);
        let expected = &unconstrained + &(&normal * multiplier);
        assert!(
            residual_after_drop <= ACTIVE_SET_PRIMAL_FEASIBILITY_TOL,
            "the fixture must leave the pending separator inside the public tolerance after \
             its partial drop"
        );
        assert!(
            multiplier > 1.0,
            "the true multiplier must be cumulative, not the tolerance-sized final step: \
             {multiplier:.3e}"
        );
        for (&actual, &oracle) in candidate.iter().zip(expected.iter()) {
            assert_relative_eq!(actual, oracle, epsilon = 5e-14);
        }
        let gradient = &candidate - &unconstrained;
        let expected_gradient = &normal * multiplier;
        for (&actual, &oracle) in gradient.iter().zip(expected_gradient.iter()) {
            assert_relative_eq!(actual, oracle, epsilon = 5e-14);
        }
        assert_eq!(
            active,
            vec![1],
            "the unique optimum is supported by the second normal only"
        );
        let values = set.values(candidate.view()).expect("candidate values");
        let scan = scan_operator_violations(
            &ConstraintSetOps::new(&set, 0.0).expect("operator geometry"),
            &values,
            &[false, true],
        )
        .expect("candidate feasibility");
        assert!(scan.is_primal_feasible());
        assert!(
            candidate[0] > 0.0,
            "released row zero must be strictly feasible at the optimum"
        );
    }

    #[test]
    fn operator_cone_qp_takes_unconstrained_path_when_interior() {
        let cone = small_cone();
        let set = ConstraintSet::KhatriRaoCone(cone);
        let p = set.ncols();
        let hessian = coupled_pd_hessian(p);
        // rhs pushing every coupled functional UP: unconstrained optimum is
        // strictly interior, so the operator path must equal the plain solve.
        let rhs = array![0.2_f64, 0.1, 3.0, 0.2, 2.5, 0.1];
        let beta_start = array![0.0_f64, 0.0, 1.0, 0.0, 1.0, 0.0];
        let (beta_op, active_op) =
            solve_quadratic_with_constraint_set(&hessian, &rhs, &beta_start, &set, None)
                .expect("operator solve");
        // Dense unconstrained oracle: H β = rhs.
        let beta_unconstrained = hessian
            .cholesky(faer::Side::Lower)
            .expect("positive definite")
            .solvevec(&rhs);
        for j in 0..p {
            assert!(
                (beta_op[j] - beta_unconstrained[j]).abs() < 1e-8,
                "interior operator solve must match unconstrained optimum at {j}"
            );
        }
        assert!(
            active_op.is_empty(),
            "interior optimum must have empty face"
        );
    }

    #[test]
    fn operator_projection_returns_strictly_interior_point() {
        let cone = small_cone();
        let set = ConstraintSet::KhatriRaoCone(cone);
        // Infeasible point: coupled row 1 loaded negative everywhere.
        let point = array![0.4_f64, -0.2, -1.0, -0.5, 0.3, 0.05];
        let projected = project_point_strictly_into_feasible_constraint_set(&point, &set)
            .expect("projection must succeed on a one-sided homogeneous cone");
        let values = set.values(projected.view()).expect("values");
        for row in 0..set.nrows() {
            let norm = set.row_norm(row).expect("norm");
            if norm <= 0.0 {
                continue;
            }
            let slack = values[row] / norm;
            assert!(
                slack >= 0.5 * ACTIVE_SET_INTERIOR_SEED_MARGIN - 1e-9,
                "projected point not strictly interior on row {row}: slack {slack:.3e}"
            );
        }
        // The location coordinates (unconstrained) must be untouched by the
        // projection objective's optimum only if already optimal; at minimum
        // they must remain finite and close to the input (they carry no
        // constraint rows, and the identity-Hessian QP has no incentive to
        // move them).
        assert!((projected[0] - point[0]).abs() < 1e-8);
        assert!((projected[1] - point[1]).abs() < 1e-8);
    }

    /// #2378 regression, independent oracle. The operator strict-interior
    /// projection onto an OVER-COMPLETE cone face (three of a 2-D block's four
    /// half-spaces try to bind — rank 2) must not merely land on *a* feasible
    /// point; it must be the correct Euclidean projection. The former loose
    /// rank-reduction truncated the true binding extreme (row 2) out of the
    /// enforced face and refused the fit; a regression in the over-complete-face
    /// exchange would release the wrong representative and land on a different
    /// feasible vertex. Both are caught by matching the dense oracle over the
    /// same materialized rows AND by pinning which pair binds ({1,2}, not {1,3}).
    #[test]
    fn operator_projection_adjudicates_the_over_complete_face_2378() {
        let cone = small_cone();
        let set = ConstraintSet::KhatriRaoCone(cone.clone());
        // The #2378 witness point: coupled block 1 = coords[2..4] = (-1, -0.5)
        // is over-complete; block 2 is left feasible.
        let point = array![0.4_f64, -0.2, -1.0, -0.5, 0.3, 0.05];
        let projected = project_point_strictly_into_feasible_constraint_set(&point, &set)
            .expect("operator projection must certify the over-complete-face vertex");

        // Ground-truth oracle: the SAME projection over the dense materialization
        // of the cone rows, through the independent dense arm.
        let dense = ConstraintSet::Dense(cone.to_dense().expect("dense oracle"));
        let dense_proj = project_point_strictly_into_feasible_constraint_set(&point, &dense)
            .expect("dense projection oracle");
        for j in 0..point.len() {
            assert!(
                (projected[j] - dense_proj[j]).abs() < 1e-7,
                "operator projection diverged from the dense oracle at {j}: \
                 op={:.9e} dense={:.9e}",
                projected[j],
                dense_proj[j]
            );
        }

        // The correct binding pair is block-1 rows {1,2} (flat ids 1 and 2 in
        // slot 0). Row 2 — the extreme the old code truncated — must be TIGHT,
        // not violated. Rows are `slot*n + obs`, n = 4 Ψ rows, coupled slot 0.
        let values = set.values(projected.view()).expect("values");
        let scaled = |row: usize| values[row] / set.row_norm(row).expect("norm");
        // Rows 1 and 2 bind at (near) the strict-interior margin floor…
        for row in [1usize, 2] {
            assert!(
                scaled(row) < ACTIVE_SET_INTERIOR_SEED_MARGIN + 1e-7,
                "block-1 row {row} should bind, scaled slack {:.3e}",
                scaled(row)
            );
        }
        // …while rows 0 and 3 stay strictly slacker than the binding pair.
        for row in [0usize, 3] {
            assert!(
                scaled(row) > scaled(2) + 1e-9,
                "non-binding row {row} (slack {:.3e}) must exceed the binding \
                 row 2 (slack {:.3e})",
                scaled(row),
                scaled(2)
            );
        }
    }

    /// #2378 regression at the QP level (non-identity Hessian): operator-native
    /// metric projection must reach the same constrained minimizer as the dense
    /// oracle when a coupled block is loaded so that three of its half-spaces
    /// contend at the optimum.
    #[test]
    fn operator_cone_qp_over_complete_face_matches_dense_oracle_2378() {
        let cone = small_cone();
        let set = ConstraintSet::KhatriRaoCone(cone.clone());
        let dense = cone.to_dense().expect("dense oracle");
        let p = set.ncols();
        let hessian = coupled_pd_hessian(p);
        // Drive block-1's unconstrained optimum deep into the infeasible corner
        // where the extreme Ψ rows 1 and 2 both contend (the over-complete face),
        // and pin block-2 with its own mild load.
        let rhs = array![0.3_f64, -0.1, -2.5, -1.2, -0.4, 0.2];
        let beta_start = array![0.0_f64, 0.0, 1.0, 0.1, 1.0, 0.1];

        let (beta_op, active_op) =
            solve_quadratic_with_constraint_set(&hessian, &rhs, &beta_start, &set, None)
                .expect("operator QP solve over an over-complete face");
        let (beta_dense, _active_dense) =
            solve_quadratic_with_linear_constraints(&hessian, &rhs, &beta_start, &dense, None)
                .expect("dense QP oracle");

        for j in 0..p {
            assert!(
                (beta_op[j] - beta_dense[j]).abs() < 1e-7,
                "operator/dense coefficient {j} mismatch: {} vs {}",
                beta_op[j],
                beta_dense[j]
            );
        }
        // The operator answer is feasible on the full factored cone.
        let values = set.values(beta_op.view()).expect("values");
        for row in 0..set.nrows() {
            let norm = set.row_norm(row).expect("norm");
            if norm > 0.0 {
                assert!(
                    values[row] / norm >= -ACTIVE_SET_PRIMAL_FEASIBILITY_TOL,
                    "row {row} violated at the operator optimum: {:.3e}",
                    values[row] / norm
                );
            }
        }
        assert!(
            active_op.len() <= p,
            "operator passive face must contain at most one row per coefficient-space direction: \
             active={}, p={p}",
            active_op.len()
        );
    }

    #[test]
    fn operator_cone_does_not_materialize_a_whole_tight_face() {
        // All 4,096 observation rows describe the same half-space.  At the
        // cone vertex every row is tight, but one generator completely
        // describes the dual support. The operator solver must return that
        // compact support instead of gathering/rank-reducing all 4,096
        // redundant rows (the large-scale CTN cycle-2 stall from #979).
        let mut psi = Array2::<f64>::zeros((4096, 2));
        psi.column_mut(0).fill(1.0);
        let cone = KhatriRaoConeConstraints::new(std::sync::Arc::new(psi), vec![1], 2)
            .expect("repeated-row cone");
        let set = ConstraintSet::KhatriRaoCone(cone);
        let hessian = Array2::<f64>::eye(4);
        let rhs = array![0.3_f64, -0.2, -1.0, 0.0];
        let beta_start = Array1::<f64>::zeros(4);

        // Seed a non-first representative. The operator arm must consume this
        // point-tight warm face instead of rescanning 4,096 equivalent rows and
        // deterministically rediscovering row zero.
        let warm_row = 2048usize;
        let (beta, active) = solve_quadratic_with_constraint_set(
            &hessian,
            &rhs,
            &beta_start,
            &set,
            Some(&[warm_row]),
        )
        .expect("vertex solve");

        assert_eq!(
            active,
            vec![warm_row],
            "the compact point-tight warm representative was discarded or redundant rows entered"
        );
        assert!(beta[2].abs() <= ACTIVE_SET_PRIMAL_FEASIBILITY_TOL);
        assert!((beta[0] - 0.3).abs() < 1e-10);
        assert!((beta[1] + 0.2).abs() < 1e-10);
    }

    /// The KKT diagnostic's sign convention, pinned on the exact face that
    /// produces `stat_rel = 1.000e0` in #2601.
    ///
    /// `[convex]` on clean linear data reports `primal=8.4e-13`,
    /// `comp=4.4e-16`, `active=10/10`, every multiplier zero, and a
    /// stationarity residual equal to the whole gradient. Multipliers
    /// identically zero on a fully active face is not "slightly off": NNLS
    /// leaves `λ ≡ 0` exactly when NO active row has positive correlation with
    /// the target, so all ten rows failed the entry test at once. A gradient
    /// merely falling outside a pointed cone would normally still recruit some
    /// rows and leave `stat_rel < 1`. All of them failing together is what a
    /// gradient sitting in the POLAR cone looks like — i.e. a flipped sign.
    ///
    /// Before hunting the sign at the four call sites, establish which sign the
    /// projector itself expects. Constraints are `A β ≥ b`, so for a MINIMISED
    /// objective the Lagrangian is `f − λᵀ(Aβ − b)` and stationarity is
    /// `∇f = Aᵀλ, λ ≥ 0`. This test asserts exactly that, and asserts the
    /// negation produces the observed pathology — so if the projector is ever
    /// "fixed" by flipping it, this fails and says which direction is which.
    ///
    /// The face is the #2601 face: second-difference (convexity) rows, β
    /// affine so every row is tight to the last bit and `A_active` is
    /// rank-deficient by construction.
    #[test]
    fn the_kkt_cone_convention_is_grad_equals_a_transpose_lambda_2601() {
        let p = 6usize;
        let m = p - 2;
        let mut a = Array2::<f64>::zeros((m, p));
        for i in 0..m {
            a[[i, i]] = 1.0;
            a[[i, i + 1]] = -2.0;
            a[[i, i + 2]] = 1.0;
        }
        // Affine β has exactly zero second differences, so all m rows are
        // tight and the active face is the whole constraint set.
        let beta = Array1::from_shape_fn(p, |j| 0.5 + 2.0 * (j as f64));
        let constraints = LinearInequalityConstraints::new(a.clone(), Array1::<f64>::zeros(m))
            .expect("second-difference constraints");

        // The diagnostic works in per-row-normalised units, so build the
        // gradient from the SAME scaled rows its λ will be expressed in.
        let row_norm = 6.0_f64.sqrt(); // ‖[1, −2, 1]‖
        let a_scaled = a.mapv(|v| v / row_norm);
        let lambda_true = Array1::from_vec(vec![0.25, 1.5, 0.0, 3.0]);
        assert_eq!(lambda_true.len(), m);

        let aligned = a_scaled.t().dot(&lambda_true);
        let diag = compute_constraint_kkt_diagnostics(
            &beta,
            &aligned,
            super::gradient_inf_norm(&aligned),
            &constraints,
        );
        assert_eq!(
            diag.n_active, m,
            "an affine β must make every second-difference row tight"
        );
        assert!(
            diag.stationarity <= 1e-12 * diag.gradient_scale,
            "∇f = Aᵀλ with λ ≥ 0 IS the stationarity condition for A β ≥ b; the cone \
             projector must absorb it entirely (stat={:.6e}, ‖g‖∞={:.6e}, active={}/{})",
            diag.stationarity,
            diag.gradient_scale,
            diag.n_active,
            diag.n_constraints,
        );
        assert!(
            diag.dual_feasibility <= 1e-12,
            "recovered multipliers must stay nonnegative (dual={:.6e})",
            diag.dual_feasibility,
        );

        // Now the negation, which is what a flipped sign would look like.
        //
        // I expected `λ ≡ 0` and `stat_rel = 1.0` here -- the #2601 signature --
        // and the measurement said otherwise: `stat = 1.224745` against
        // `‖g‖∞ = 2.449490`, exactly HALF absorbed. A gradient in the polar
        // cone still recruits rows on this face, because the cone generated by
        // second-difference rows is not self-polar: some `−a_iᵀ(Aᵀλ_true)` are
        // still positive and enter the passive set.
        //
        // That refutes the sign explanation for #2601. A flipped sign cannot
        // produce a stationarity residual EQUAL to the gradient on this face,
        // so whatever leaves `λ ≡ 0` there is not a convention error. What
        // remains is a refusal: `project_stationarity_residual_on_constraint_cone`
        // returns `None` on a non-finite target, a width mismatch, or the
        // Lawson-Hanson guard, and the caller then leaves `λ` at its zeros --
        // which IS exactly `stat_rel = 1.0`. Hence `cone_projection_refused`.
        //
        // The `0.5` is asserted as a fact about this face, not as a target: it
        // is what makes the sign hypothesis untenable, and if it ever moves,
        // the reasoning above needs redoing.
        let opposed = aligned.mapv(|v| -v);
        let flipped = compute_constraint_kkt_diagnostics(
            &beta,
            &opposed,
            super::gradient_inf_norm(&opposed),
            &constraints,
        );
        let opposed_scale = opposed.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        assert!(
            !flipped.cone_projection_refused,
            "the projector answered for the negated gradient; it did not refuse"
        );
        let absorbed_fraction = 1.0 - flipped.stationarity / opposed_scale;
        assert!(
            absorbed_fraction > 0.25,
            "a polar-cone gradient still recruits rows on this face -- it does NOT \
             reproduce #2601's stat_rel = 1.0, which is why a flipped sign cannot be \
             the explanation there (stat={:.6e}, ‖g‖∞={:.6e}, absorbed={:.6e})",
            flipped.stationarity,
            opposed_scale,
            absorbed_fraction,
        );
        assert_eq!(
            flipped.n_active, m,
            "the face is a property of β, not of the gradient's sign"
        );
    }
    /// #979 CTN plateau regression: the operator-native Lawson-Hanson Moreau
    /// solve must certify a degenerate fully-pinned vertex directly instead of
    /// spending a primal-QP iteration budget on one-row blocker exchanges.
    #[test]
    fn operator_nnls_certifies_pinned_degenerate_vertex_projection_979() {
        // Four generators in R^3 (degenerate: a4 = a1 + a2), all tight at the
        // origin. The stationarity residual is a nonnegative combination, so
        // the projected residual is exactly zero.
        let a = array![
            [1.0_f64, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
        ];
        let b = array![0.0_f64, 0.0, 0.0, 0.0];
        let set = ConstraintSet::Dense(
            LinearInequalityConstraints::new(a, b).expect("degenerate vertex cone"),
        );
        let beta = array![0.0_f64, 0.0, 0.0];
        let residual = array![3.0_f64, 2.0, 0.0]; // = a1 + 2·a4
        let (projected, active) =
            project_stationarity_residual_on_constraint_set(&residual, &beta, &set, &[0, 1])
                .expect("operator NNLS must solve the degenerate vertex");
        let closure = projected.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        assert!(
            closure <= 1e-9,
            "residual is in the cone; projection must close to zero, got {closure:.3e}"
        );
        assert!(!active.is_empty(), "a supported face must be reported");

        // A component outside the cone must survive the projection exactly.
        let outside = array![1.0_f64, 0.0, -1.0];
        let (projected_outside, _) =
            project_stationarity_residual_on_constraint_set(&outside, &beta, &set, &[])
                .expect("operator NNLS must solve the outside-component case");
        assert_relative_eq!(projected_outside[0], 0.0, epsilon = 1e-9);
        assert_relative_eq!(projected_outside[1], 0.0, epsilon = 1e-9);
        assert_relative_eq!(projected_outside[2], -1.0, epsilon = 1e-9);
    }

    /// The projector is a KKT certificate input, so a row that is NOT tight at
    /// `beta` must never enter the generator set: a residual
    /// aligned with a slack row must stay unprojected rather than be absorbed
    /// by a constraint that is not active at the iterate.
    #[test]
    fn operator_nnls_excludes_rows_not_tight_at_beta() {
        let a = array![[1.0_f64, 0.0], [0.0, 1.0]];
        let b = array![0.0_f64, -1.0]; // row 1 has slack 1 at the origin
        let set = ConstraintSet::Dense(
            LinearInequalityConstraints::new(a, b).expect("half-tight system"),
        );
        let beta = array![0.0_f64, 0.0];
        let residual = array![0.0_f64, 1.0];
        let (projected, active) =
            project_stationarity_residual_on_constraint_set(&residual, &beta, &set, &[])
                .expect("operator NNLS must solve the half-tight system");
        assert_relative_eq!(projected[1], 1.0, epsilon = 1e-12);
        assert!(
            !active.contains(&1),
            "slack row 1 must not appear in the certified face"
        );
    }

    #[test]
    fn separable_khatri_rao_tangent_projection_matches_dense_oracle() {
        let cone = small_cone();
        let set = ConstraintSet::KhatriRaoCone(cone.clone());
        let dense = cone.to_dense().expect("dense projection oracle");
        let beta = Array1::<f64>::zeros(set.ncols());
        let residual = array![0.4_f64, -0.2, 1.1, -0.7, -0.9, 0.8];

        let (operator_projected, _) =
            project_stationarity_residual_on_constraint_set(&residual, &beta, &set, &[])
                .expect("separable operator projection");
        let (dense_projected, _) =
            project_stationarity_residual_on_constraint_cone(&residual, &dense.a)
                .expect("dense cone projection");

        for index in 0..residual.len() {
            assert_relative_eq!(
                operator_projected[index],
                dense_projected[index],
                epsilon = 1e-8
            );
        }
    }

    /// The current #979 production shape has hundreds of thousands of
    /// factored rows over only 24 coefficients. Projection work must scale
    /// with batched row products plus the coefficient-dimensional passive
    /// set, not with one primal-QP transition per row id.
    #[test]
    fn operator_moreau_projection_has_coefficient_sized_support_979() {
        let rows = 24_000;
        let psi = Array2::from_shape_fn((rows, 3), |(row, column)| {
            let axis = (row % 6) / 2;
            if column == axis {
                if row % 2 == 0 { 1.0 } else { -1.0 }
            } else {
                0.0
            }
        });
        let cone = KhatriRaoConeConstraints::new(std::sync::Arc::new(psi), vec![0], 1)
            .expect("many-row low-dimensional cone");
        let dense = cone.to_dense().expect("dense parity oracle");
        let set = ConstraintSet::KhatriRaoCone(cone);
        let beta = Array1::<f64>::zeros(3);
        let residual = array![3.0_f64, -2.0, 1.0];

        let (operator_projected, active) =
            project_stationarity_residual_on_constraint_set(&residual, &beta, &set, &[])
                .expect("operator Moreau projection");
        let (_, dense_projected) =
            nonnegative_cone_multipliers(&dense.a, &residual).expect("dense NNLS oracle");

        for index in 0..residual.len() {
            assert_relative_eq!(
                operator_projected[index],
                dense_projected[index],
                epsilon = 1e-10
            );
            assert_relative_eq!(operator_projected[index], 0.0, epsilon = 1e-10);
        }
        assert!(
            active.len() <= residual.len(),
            "a three-dimensional cone projection gathered {} supported rows",
            active.len()
        );
    }

    #[test]
    fn operator_tangent_projection_does_not_constrain_interior_rows() {
        let psi = array![[1.0_f64, 0.0], [1.0, 1.0], [1.0, -1.0]];
        let cone = KhatriRaoConeConstraints::new(std::sync::Arc::new(psi), vec![1], 2)
            .expect("interior tangent cone");
        let set = ConstraintSet::KhatriRaoCone(cone);
        // The shaped response row is strictly positive for every observation,
        // so its tangent cone is the complete coefficient space. A projection
        // against the original cone at the origin would incorrectly erase the
        // shaped constant component of this residual.
        let beta = array![0.0_f64, 0.0, 1.0, 0.0];
        let residual = array![0.0_f64, 0.0, 1.0, 0.0];
        let (projected, active) =
            project_stationarity_residual_on_constraint_set(&residual, &beta, &set, &[])
                .expect("interior tangent projection");

        for index in 0..residual.len() {
            assert_relative_eq!(projected[index], residual[index], epsilon = 1e-12);
        }
        assert!(active.is_empty(), "interior rows entered the tangent face");
    }

    #[test]
    fn operator_tangent_projection_homogenizes_an_affine_boundary() {
        let set = ConstraintSet::Dense(
            LinearInequalityConstraints::new(array![[1.0_f64, 0.0]], array![2.0])
                .expect("affine half-space"),
        );
        let beta = array![2.0_f64, 0.0];
        let residual = array![1.0_f64, -1.0];
        let (projected, active) =
            project_stationarity_residual_on_constraint_set(&residual, &beta, &set, &[0])
                .expect("affine-boundary tangent projection");

        assert_relative_eq!(projected[0], 0.0, epsilon = 1e-12);
        assert_relative_eq!(projected[1], -1.0, epsilon = 1e-12);
        assert_eq!(active, vec![0]);
    }
}
