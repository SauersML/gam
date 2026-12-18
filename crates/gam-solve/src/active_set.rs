use crate::estimate::EstimationError;
use faer::Side;
use gam_linalg::faer_ndarray::{
    FaerArrayView, FaerCholesky, FaerSvd, col_piv_qr_solve_lstsq,
};
use gam_linalg::gram_schmidt::ReorthogonalizedRowBasis;
use gam_linalg::roundoff::{factor_singular_band, resolved_singular_count};
use gam_linalg::utils::array_is_finite;
use gam_math::sparse_grid::CompensatedSum;
use gam_problem::{ConstraintSet, LinearInequalityConstraints};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, s};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::HashSet;

/// Primal-feasibility tolerance the inequality-constrained active-set Newton solver guarantees
/// on its returned iterate, in the unit-normalized constraint-row metric `(b_i − a_i·β)/‖a_i‖`
/// that [`ConstraintSet::max_scaled_violation`] computes.
///
/// It is defined beside that metric. Every gate, validator and step rule that decides "is this
/// feasible" must read this one value (gam#2719).
pub use gam_problem::PRIMAL_FEASIBILITY_TOL as ACTIVE_SET_PRIMAL_FEASIBILITY_TOL;

/// Scaled slack tolerance for membership in an active working face.
///
/// This is intentionally tighter than the public primal-feasibility contract:
/// a row may be numerically feasible without being an equality at the current
/// point. Warm-start and terminal face provenance both use this value so a QP
/// endpoint row cannot remain active after globalization accepts an interior
/// subsegment of the endpoint chord.
pub const ACTIVE_SET_WORKING_FACE_TOL: f64 = 1e-10;

/// Stationarity tolerance of the strong-KKT acceptance gate: the projected (working-set)
/// gradient residual ‖∇L − Aᵀλ‖∞ relative to the gradient's scale must fall below this to
/// certify a constrained stationary point. The metric projection compares only the part of that
/// residual above its componentwise roundoff floor (`stationarity_roundoff_excess`, #1561).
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
    /// `true` when the cone projector REFUSED rather than returning multipliers. `lambda` is
    /// then zero because it was never computed, and `stationarity` is the raw gradient (#2601).
    pub cone_projection_refused: bool,
    /// The natural scale of the gradient at `beta`: the magnitude of the operands whose
    /// cancellation forms it (for a P-IRLS gradient `g = S_λβ − score`, `‖score‖₂ + ‖S_λβ‖₂`),
    /// supplied by the caller that formed `g`. Every gradient-unit channel (stationarity, a
    /// negative multiplier, `|λ·slack|`) is certified relative to this scale and only relative
    /// to it (`exceeds_at_gradient_scale`).
    ///
    /// The scale is the OPERANDS', not `‖g‖∞` itself: rescaling the objective by `c` scales the
    /// operands, `g` and `λ` by `c` and leaves the minimizer unchanged, so the ratio is
    /// invariant, and it stays small at a genuine optimum where `g` cancels. The inner solver
    /// and the outer gate [`crate::estimate::reml::outer_eval`]`::enforce_constraint_kkt` read
    /// this one field, so the two stop on the same contract (#879, #989).
    pub gradient_scale: f64,
}

impl ConstraintKktDiagnostics {
    /// The note a rendered KKT verdict must carry when the cone projector REFUSED instead of
    /// returning multipliers: the number in the stationarity slot is then the raw gradient,
    /// which says nothing about the point (#2601). Starts with its separator, and is empty
    /// without a refusal.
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
    let solution = if a.ncols() <= a.nrows() {
        let rhs = b.view().insert_axis(Axis(1));
        let solved = col_piv_qr_solve_lstsq(
            FaerArrayView::new(a).as_ref(),
            FaerArrayView::new(&rhs).as_ref(),
        );
        Array1::from_shape_fn(a.ncols(), |column| solved[(column, 0)])
    } else {
        shortest_solution(a, b)?
    };
    array_is_finite(&solution).then_some(solution)
}

/// The shortest `z` that minimizes `‖A z − b‖`, over the directions of `A` whose singular value its
/// decomposition resolves from zero.
fn shortest_solution(a: &Array2<f64>, b: &Array1<f64>) -> Option<Array1<f64>> {
    let (u, singular, vt) = a.svd(true, true).ok()?;
    let band = factor_singular_band(a.nrows(), a.ncols(), singular.iter().copied().fold(0.0, f64::max));
    let mut along = u?.t().dot(b);
    for (value, &size) in along.iter_mut().zip(&singular) {
        *value = if size > band { *value / size } else { 0.0 };
    }
    Some(vt?.t().dot(&along))
}

/// How much of a refused stationarity residual `‖grad − Aᵀλ‖∞` a multiplier could close.
///
/// * **Unreachable**: the residual has a component ORTHOGONAL to `span(A_activeᵀ)`. No
///   multiplier vector can remove it; the inner solve has not converged.
/// * **Blocked**: the residual lies inside `span(A_activeᵀ)` but cannot be written with
///   `λ ≥ 0`. The point is stationary in the free directions and is pressed against the wrong
///   side of the cone: the working face is wrong.
///
/// Computed only for a refusal's message. Returns `(unreachable_inf, blocked_inf)`; `None` when
/// the geometry cannot be formed (dimension mismatch, no active rows).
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

/// Orthonormal basis of the directions that `rows`, each of norm one, leave free, or `None`
/// without a row.
pub(crate) fn free_basis_of_rows(
    rows: &Array2<f64>,
) -> Result<Option<Array2<f64>>, EstimationError> {
    if rows.nrows() == 0 {
        return Ok(None);
    }
    let (rank, free) = null_space_of_rows(rows).ok_or_else(|| {
        EstimationError::RemlOptimizationFailed(format!(
            "the null space of {} active constraint rows could not be computed",
            rows.nrows()
        ))
    })?;
    Ok((rank > 0).then_some(free))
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

/// Lawson–Hanson nonnegative least squares onto a dense finitely generated cone.
///
/// Solves `min_{λ ≥ 0} ‖rowsᵀ λ − target‖₂` for a row block `rows` (`m × p`, original row
/// units) and returns `(λ, projected)` with `projected = target − rowsᵀ λ`. By the Moreau
/// decomposition `rowsᵀ λ` is the Euclidean projection of `target` onto the cone generated by
/// the rows, so `projected` is the projection onto that cone's polar.
///
/// Multipliers on a rank-deficient face are not unique, and any single reconstruction can carry
/// huge canceling components. This asks whether ANY nonnegative multiplier closes stationarity
/// (#2298, #979).
///
/// Rows are unit-normalized internally, so pivot ordering and tolerances are scale-invariant;
/// the returned `λ` is in original row units, zero for a zero row. The terminal full-row
/// polarity check refuses rather than returning a non-KKT iterate (#2469).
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
    // Projection onto a finitely generated cone IS nonnegative least squares (Moreau).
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
    let dual = shortest_solution(&gram, &constraints.b)?;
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

/// The point of `{β : A·β ≥ b}` nearest to `point`, which is `point` itself where it satisfies
/// the rows. Refused when no point does.
pub(crate) fn nearest_feasible_point(
    point: &Array1<f64>,
    constraints: &LinearInequalityConstraints,
) -> Result<Array1<f64>, EstimationError> {
    let distance = Array2::eye(point.len());
    let (nearest, _) =
        solve_quadratic_with_linear_constraints(&distance, point, point, constraints, None)?;
    Ok(nearest)
}

/// Project `point` to a *strictly interior* feasible point of the polyhedron `{β : A·β ≥ b}`:
/// the solution of `min_β ½‖β − point‖²` subject to the margin-shifted system
/// `A·β ≥ b + δ·‖a_i‖`, with `δ = ACTIVE_SET_INTERIOR_SEED_MARGIN`.
///
/// This is the feasible cold-start seed of a shape-constrained smooth. The minimum-norm
/// feasible point (`feasible_point_for_linear_constraints`) of a homogeneous cone is its vertex
/// `β = 0`, where every row is tight, and an active-set solve launched there starts on a
/// degenerate face (#873). From this seed it starts with an empty active set and adds only the
/// rows that bind.
///
/// It is the identity-Hessian instance of [`solve_quadratic_with_linear_constraints`], so the
/// seed is also the nearest point to `point` that keeps the margin. Returns `None` if the
/// constraints are malformed or the QP cannot certify a feasible solution.
pub fn project_point_strictly_into_feasible_cone(
    point: &Array1<f64>,
    constraints: &LinearInequalityConstraints,
) -> Option<Array1<f64>> {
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
    for (i, j) in antiparallel_rows(&constraints.a, &norms) {
        let width = -constraints.b[j] / norms[j] - constraints.b[i] / norms[i];
        let cap = (width / 3.0).max(0.0);
        margin[i] = margin[i].min(cap);
        margin[j] = margin[j].min(cap);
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

/// Every pair `(i, j)`, `i < j`, of rows that point in opposite directions.
///
/// Unit rows `u`, `w` with `uᵀw ≤ −1 + τ` have `‖u + w‖ ≤ √(2τ)`, so along any unit axis their
/// positions cancel to within that. The rows are sorted by their position along their mean
/// direction and only those at the opposite position are compared. A cone with one row per
/// observation has all its rows on one side of that axis, and then none are.
fn antiparallel_rows(rows: &Array2<f64>, norms: &[f64]) -> Vec<(usize, usize)> {
    const COS_TOL: f64 = 1e-9;
    let mut axis = Array1::<f64>::zeros(rows.ncols());
    for (row, &norm) in rows.rows().into_iter().zip(norms) {
        if norm > 0.0 {
            axis.scaled_add(norm.recip(), &row);
        }
    }
    let length = axis.dot(&axis).sqrt();
    if length > 0.0 {
        axis /= length;
    }
    let mut along: Vec<(f64, usize)> = (0..norms.len())
        .filter(|&i| norms[i] > 0.0)
        .map(|i| (rows.row(i).dot(&axis) / norms[i], i))
        .collect();
    along.sort_by(|a, b| a.0.total_cmp(&b.0));
    // Twice the bound leaves room for the rounding of the positions.
    let reach = 2.0 * (2.0 * COS_TOL).sqrt();
    let mut pairs = Vec::new();
    for &(position, i) in &along {
        let first = along.partition_point(|&(other, _)| other < -position - reach);
        for &(other, j) in &along[first..] {
            if other > -position + reach {
                break;
            }
            if i < j && rows.row(i).dot(&rows.row(j)) <= (COS_TOL - 1.0) * norms[i] * norms[j] {
                pairs.push((i, j));
            }
        }
    }
    pairs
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

/// Certify an active affine face in the normalized geometry in which it was solved.
///
/// The bottom block is `a_i' d = r_i`. Its representable residual is governed by the standard
/// length-`p` dot-product roundoff bound
///
/// `gamma_(p+1) * (sum_j |a_ij d_j| + |r_i|)`,
///
/// where the extra operation is the final subtraction. This is a forward equality certificate:
/// an O(1e-8) equality drift can be backward-stable against a huge Hessian block while still
/// moving the constrained quadratic by O(1e-3).
///
/// `direction` comes out of a linear solve, so each component carries an absolute error of
/// order `eps·‖direction‖`, never `eps·|d_j|`. The `‖a_i‖₁·‖direction‖_∞` term carries it: on a
/// face where one coefficient block goes to zero, every row over that block is tight while its
/// products underflow, and `sum_j |a_ij d_j|` alone would demand a residual no arithmetic can
/// produce.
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

/// The minimizer of `½βᵀHβ − rhsᵀβ` on the face `Aβ = b`, for `H = LLᵀ`, and the multipliers of
/// `Hβ − rhs = Aᵀμ`.
///
/// In `y = Lᵀβ` it is the point of the face nearest to `f = L⁻¹rhs`. With the whitened rows
/// `L⁻¹Aᵀ = QR` this is `y = QR⁻ᵀb + (I − QQᵀ)f`, and `μ = R⁻¹(R⁻ᵀb − Qᵀf)`. A row that depends on
/// the rows before it adds nothing to the face and has the multiplier 0.
///
/// The dual walk works with the same factor, so its last face gives its own end point again.
/// `ZᵀHZ` on the null space of `A` would round at `ε‖H‖`, which on a stiff `H` reaches the
/// softest curvature (#4567).
fn solve_on_face(
    lower: ArrayView2<'_, f64>,
    whitened_rhs: &Array1<f64>,
    face: &LinearInequalityConstraints,
) -> Result<(Array1<f64>, Array1<f64>), EstimationError> {
    use gam_linalg::triangular::{
        back_substitution_lower_transpose, forward_substitution_lower_vector,
    };

    let mut basis = ReorthogonalizedRowBasis::new();
    let held: Vec<usize> = (0..face.a.nrows())
        .filter(|&row| {
            basis.admit(forward_substitution_lower_vector(lower, face.a.row(row)).view())
        })
        .collect();
    let r = basis.triangular_factor();
    // `R⁻ᵀ` of the held entries: the coordinates in `Q` of the shortest `y` with these row values.
    let coordinates = |values: &Array1<f64>| {
        forward_substitution_lower_vector(r.t(), &values.select(Axis(0), &held))
    };
    let add = |y: &mut Array1<f64>, coordinates: &Array1<f64>| {
        for (direction, &coordinate) in basis.directions().iter().zip(coordinates) {
            y.scaled_add(coordinate, direction);
        }
    };

    let target = coordinates(&face.b);
    let mut free = whitened_rhs.clone();
    let mut along = Array1::<f64>::zeros(held.len());
    let mut leave_rows = |free: &mut Array1<f64>| {
        for (direction, along) in basis.directions().iter().zip(along.iter_mut()) {
            let part = direction.dot(&*free);
            free.scaled_add(-part, direction);
            *along += part;
        }
        free.dot(&*free)
    };
    // Twice is enough: what a second pass halves again was the rounding of the first one, and
    // then `f` has no part off the rows. Kept, it would be judged by its own size, which no
    // further pass can satisfy.
    let once = leave_rows(&mut free);
    if leave_rows(&mut free) < 0.25 * once {
        free.fill(0.0);
    }
    add(&mut free, &target);
    let mut beta = back_substitution_lower_transpose(lower, &free);
    // `L⁻ᵀ` carries its own rounding into the rows. What is missing on them is small, and so is
    // the error of adding it.
    for _ in 0..2 {
        let mut missing = Array1::<f64>::zeros(beta.len());
        add(&mut missing, &coordinates(&compensated_active_residual(&face.a, &face.b, &beta)));
        beta += &back_substitution_lower_transpose(lower, &missing);
    }

    let mut multipliers = Array1::<f64>::zeros(face.a.nrows());
    let Some(solved) = upper_triangular_back_substitution(&r, &(target - along)) else {
        crate::bail_invalid_estim!("the multipliers of a {}-row face are not finite", held.len());
    };
    for (&row, &value) in held.iter().zip(&solved) {
        multipliers[row] = value;
    }
    if !(array_is_finite(&beta) && array_is_finite(&multipliers)) {
        crate::bail_invalid_estim!("the minimizer on a {}-row face is not finite", held.len());
    }
    Ok((beta, multipliers))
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
            let slack = cone
                .values(beta)
                .map_err(EstimationError::ParameterConstraintViolation)?
                - cone.all_bounds();
            let psi = cone.factor();
            let n = psi.nrows();
            let mut rows = Vec::new();
            for start in (0..cone.coupled_rows().len()).map(|slot| slot * n) {
                let slot_rows = reduce(psi.view(), slack.slice(s![start..start + n]));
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
// `p_resp · p_cov` coefficients, and its dense form is gigabytes. Every sweep over
// all rows runs on batched constraint values through the `n × p_cov` covariate
// design; only the rows of a working face are ever gathered.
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

/// Add every geometrically independent violated separator available at one operator iterate, in
/// descending scaled-violation order.
///
/// A factored cone can expose `m ≫ p` violated observation rows after a globalized Newton step
/// leaves the previous endpoint face; adding one row per solve would cost `O(p)` dense
/// factorizations (#979). This takes the violated rows of the caller's scan, worst first, and
/// streams their unit normals in coefficient-sized chunks. Modified Gram--Schmidt extends the
/// current active normal basis until no coefficient-space direction remains or the rank reaches
/// `p`. At most `p` dense rows are retained and no `m × p` matrix is materialized.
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
    // The projection is Euclidean, so pieces over disjoint columns project on their
    // own, each at its own small size, and columns outside every piece keep their
    // residual. `(first column, first row, piece)`:
    let pieces: Vec<(usize, usize, Cow<'_, ConstraintSet>)> = match set {
        ConstraintSet::KhatriRaoCone(cone) if cone.p_left() != 1 || cone.coupled_rows() != &[0] => {
            let (n, p_cov) = cone.factor().dim();
            let mut slots = Vec::with_capacity(cone.coupled_rows().len());
            for (slot, &coefficient_row) in cone.coupled_rows().iter().enumerate() {
                let piece = ConstraintSet::KhatriRaoCone(cone.single_coupled_slot(slot).ok()?);
                slots.push((coefficient_row * p_cov, slot * n, Cow::Owned(piece)));
            }
            slots
        }
        ConstraintSet::BlockDiagonal { blocks, .. } => {
            let mut first_row = 0;
            blocks
                .iter()
                .map(|block| {
                    let piece = (block.col_start, first_row, Cow::Borrowed(&block.set));
                    first_row += block.set.nrows();
                    piece
                })
                .collect()
        }
        _ => {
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
            return Some((projected, active));
        }
    };
    let mut projected = residual.clone();
    let mut active = Vec::new();
    for (first_column, first_row, piece) in pieces {
        let columns = first_column..first_column + piece.ncols();
        let rows = first_row..first_row + piece.nrows();
        let seed: Vec<usize> = seed_active
            .iter()
            .filter(|&row| rows.contains(row))
            .map(|row| row - first_row)
            .collect();
        let (piece_projected, piece_active) = project_stationarity_residual_on_constraint_set(
            &residual.slice(s![columns.clone()]).to_owned(),
            &beta.slice(s![columns.clone()]).to_owned(),
            &piece,
            &seed,
        )?;
        projected.slice_mut(s![columns]).assign(&piece_projected);
        active.extend(piece_active.into_iter().map(|row| first_row + row));
    }
    Some((projected, active))
}

/// Strictly-interior projection onto a [`ConstraintSet`]:
/// [`project_point_strictly_into_feasible_cone`] for dense rows, and the same
/// quadratic program on the shifted operator rows otherwise. Those are homogeneous
/// and one-sided, so every row keeps the full margin.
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
            // The solver leaves each shifted row violated by at most
            // `ACTIVE_SET_PRIMAL_FEASIBILITY_TOL`, so a row keeps the rest of its margin.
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

/// Project `point` onto the feasible polyhedron of `set` in the diagonal metric `metric_diag`
/// (the Euclidean metric when `None`), landing ON the face that binds, and return the rows that
/// bind there.
///
/// This is the projection of a trial step.
/// [`project_point_strictly_into_feasible_constraint_set`] retreats
/// `ACTIVE_SET_INTERIOR_SEED_MARGIN` into the interior to seed a solve; applied to a trial step
/// it would move the iterate off the row that clipped it, so the accepted face would stay empty
/// and the next step be clipped on the same row again (gam#2695, gam#2714).
///
/// It is the same strictly convex QP the constrained Newton step solves (`½‖β − point‖²_D`
/// subject to the rows), so it has no margin to choose. `warm_active_set` seeds the dual active
/// set; rows in it that are not tight at `point` are ignored.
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

/// Re-derive the face's minimizer without the drift of the walk's steps, releasing rows whose
/// multiplier comes out negative.
///
/// The dual walk hands over nonnegative multipliers, so a negative one is the
/// difference between two roundings of the same number. Where the released row
/// is then violated and comes back, the same rounding would release it again
/// without end: a row in `released` is therefore kept, and the caller's
/// certificate judges its multiplier at the gradient's scale.
fn refine_operator_metric_face(
    lower: ArrayView2<'_, f64>,
    whitened_rhs: &Array1<f64>,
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
        let (candidate, refined_multipliers) =
            solve_on_face(lower, whitened_rhs, &ops.gather_unit_rows(active)?)?;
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

/// The two dual KKT channels of the metric projection, judged in the same units as its
/// stationarity channel: relative to `gradient_scale`, the natural scale of the gradient
/// (`exceeds_at_gradient_scale`). The multipliers solve `g − A_Aᵀμ = 0` on unit rows, so they
/// carry the gradient's scale and so does `|μ·slack|` (gam#2695, gam#2714).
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

/// Whether a gradient-unit KKT residual (stationarity `‖g − Aᵀλ‖∞`, a negative multiplier, or
/// `|λ·slack|`) exceeds `tolerance` relative to `gradient_scale`, the magnitude of the operands
/// whose cancellation forms the gradient ([`ConstraintKktDiagnostics::gradient_scale`]).
///
/// Rescaling the objective by `c` scales the operands, `g`, `λ` and every one of these
/// residuals by `c` and leaves the constrained minimizer unchanged, so only the ratio gives the
/// same verdict at every `c`; an absolute branch or a floor on the scale would not. The inner
/// active-set solver and the outer REML startup gate both judge by this, so a point the solver
/// certifies is never one the gate refuses. A non-finite residual or scale is never within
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

/// Componentwise roundoff floor of the stationarity residual `r = H·β − rhs − A_Aᵀμ`, and how
/// far `r` rises above it.
///
/// Every `r_i` is a cancellation: `(Hβ)_i`, `rhs_i` and `(A_Aᵀμ)_i` are each as large as the
/// products that form them while their sum is meant to vanish. The Wilkinson bound of
/// `gam_linalg::roundoff` limits what the evaluation of `r_i` can deliver to
///
/// `floor_i = γ_k · (Σ_j |H_ij β_j| + |rhs_i| + Σ_k |A_ki μ_k|)`,
///
/// with `k = accumulation_depth`, the deepest rounding path the caller's evaluation of `r`
/// took. This is the Oettli–Prager componentwise backward-error scale of the stationarity
/// equation, and it also covers `β`'s own representability: one unit in the last place of `β_j`
/// moves `r_i` by `|H_ij|·ulp(β_j) ≤ 2u·|H_ij β_j|`.
///
/// The solve-scale term `‖H_i‖₁·‖β‖∞` that `certify_active_equalities` adds is deliberately
/// absent, because it is not componentwise: with one Hessian entry of `4e23` it would certify
/// any residual up to about `2e9` (#1561).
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

/// Goldfarb--Idnani dual active-set solve of the strictly convex operator metric projection
///
/// ```text
/// minimize  ½ βᵀHβ − rhsᵀβ    subject to   Aβ ≥ b,   H ≻ 0.
/// ```
///
/// # Termination
///
/// * Between separators, `(β, μ)` is the exact minimizer subject to the active rows held as
///   EQUALITIES, with `μ ≥ 0`; during a separator pivot, its cumulative pending multiplier is
///   part of that same primal/dual representation until the row is fully admitted.
/// * An entering row is closed by a step `t = min(t₁, t₂)` along `z = H⁻¹(n_p − Nᵀr)`, where
///   `t₂` reaches that row's boundary and `t₁` is the largest step keeping every multiplier
///   nonnegative.
/// * A **full** step (`t = t₂ > 0`) strictly increases the dual objective, so no active set can
///   ever be revisited.
/// * A **partial** step (`t = t₁ < t₂`) drops exactly one row and keeps the same entering row,
///   so at most `|A| ≤ p` of them can occur consecutively without an intervening strict increase.
///
/// So no cycle is possible, degenerate faces included, and no anti-cycling rule is needed
/// (#2432). Linear independence of the active normals is maintained rather than assumed: a row
/// dependent on the face (`‖z_w‖ ≈ 0`) can only be admitted after a dual drop makes room for
/// it, and if no drop is available the feasible set is empty and the solve refuses with that
/// diagnosis.
///
/// # Operator-native cost
///
/// Full constraint scans (`ops.values`) happen only when the candidate queue empties; an
/// individual entering row costs one single-row gather plus an `O(p·k²)` face factorization
/// with `k ≤ p`. Observation-row cardinality therefore affects linear scans only (#979). The
/// caller's warm active set and the batched independent-separator scan feed the queue as
/// *ordering hints only*: the returned minimizer is a function of `(H, rhs, A, b)` alone.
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
    let whitened_rhs = forward_substitution_lower_vector(lower.view(), rhs);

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

            // Inner dual loop: hold `entering` fixed and take dual steps until it is admitted
            // (full step) or proven inadmissible (no drop available).
            //
            // A partial step already adds a positive multiplier for `entering` to the primal
            // representation while releasing one old row, so the separator stays pending across
            // every partial drop, even if its remaining violation falls inside the public
            // primal tolerance: abandoned there, `beta` would carry an unrecorded normal
            // component (#979).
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
        // arithmetic, so solving the face once more changes nothing mathematically —
        // it removes only the drift accumulated along the step path, which is exactly
        // what an absolute feasibility certificate stated in un-whitened row units
        // measures. The refinement also releases any multiplier that
        // conditioning pushed materially negative; a release re-enters the dual
        // iteration from the conditioned face rather than being certified.
        let refined = refine_operator_metric_face(
            lower.view(),
            &whitened_rhs,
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
                 {max_transitions} active-set transitions during face \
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
        // The conditioned face solve is itself a valid dual state (`β` is the exact
        // equality-constrained minimizer and no multiplier is materially negative), so the dual
        // iteration resumes from it. Every nonterminal scan contains an inactive separator, and
        // processing it records a transition or returns a typed refusal; the counters above
        // only measure the work.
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
        // The refusal reports, beside `|| g - A_Aᵀ μ ||` for the recovered multipliers, the
        // smallest residual ANY multipliers could achieve, the norm of `g` projected onto the
        // face tangent (#2592). Near zero, the point is stationary and the multipliers are
        // wrong; near `residual`, the point is not the constrained minimizer.
        //
        // The face rows' thin SVD gives their row space at its own rounding band, also on a
        // rank-deficient face. A singular value inside the band counts as absent, which can
        // only enlarge the complement, so the reported value is an UPPER bound (#2469).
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
    // The multipliers carry the gradient's units, so the two dual channels are judged relative
    // to `gradient_scale` as stationarity is: at `‖g‖∞ ≈ 1e9` a roundoff slack of `1e-15` on an
    // active row reads as `|μ·slack| ≈ 1e-6` (gam#2695, gam#2714).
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

/// Constrained quadratic solve: minimize `½ βᵀHβ − rhsᵀβ` subject to the [`ConstraintSet`].
/// Dense and factored carriers use the same dual active-set metric projection; only row
/// products and row gathering differ.
///
/// Same public feasibility contract as [`solve_quadratic_with_linear_constraints`]: the
/// returned point is feasible to [`ACTIVE_SET_PRIMAL_FEASIBILITY_TOL`] or the solve errors. The
/// Hessian must be strictly positive definite; the unique minimizer then satisfies
///
/// ```text
/// β = u + H⁻¹ Cᵀ μ,   Cβ − d ≥ 0,   μ ≥ 0,   μ ⊙ (Cβ − d) = 0
/// ```
///
/// for `u = H⁻¹rhs` and unit-scaled rows `C` with bounds `d`, and
/// [`solve_operator_metric_projection_dual_active_set`] computes it exactly.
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
    // `gradient = H·beta - rhs` for the local quadratic model, hence `rhs = H·beta - gradient`.
    // The step solves the strictly convex QP itself: one that stopped before KKT stationarity
    // would make the outer solver optimize a different object on the next cycle (#2366, #2432).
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
    // Dense and factored carriers are the same mathematical problem; warm rows affect the
    // ordering only, never the answer.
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
    use super::*;
    use approx::assert_relative_eq;
    use gam_problem::KhatriRaoConeConstraints;
    use ndarray::{array, concatenate};
    use std::sync::Arc;

    fn half_spaces(a: Array2<f64>, b: Array1<f64>) -> LinearInequalityConstraints {
        LinearInequalityConstraints::new(a, b).expect("finite rows")
    }

    fn dense_set(a: Array2<f64>) -> ConstraintSet {
        let bounds = Array1::zeros(a.nrows());
        ConstraintSet::Dense(half_spaces(a, bounds))
    }

    fn cone_set(psi: Array2<f64>, coupled: Vec<usize>, blocks: usize) -> ConstraintSet {
        ConstraintSet::KhatriRaoCone(
            KhatriRaoConeConstraints::new(Arc::new(psi), coupled, blocks).expect("cone"),
        )
    }

    /// The rows `A·β ≥ 0` once written out and once as a cone of one slot.
    fn both_carriers(a: &Array2<f64>) -> [ConstraintSet; 2] {
        [dense_set(a.clone()), cone_set(a.clone(), vec![0], 1)]
    }

    /// Four rows over two columns, an unconstrained block and two coupled ones: `p = 6` and
    /// eight rows.
    fn small_cone() -> KhatriRaoConeConstraints {
        let psi = array![[1.0_f64, 0.2], [1.0, -0.4], [1.0, 1.3], [1.0, 0.8]];
        KhatriRaoConeConstraints::new(Arc::new(psi), vec![1, 2], 3).expect("small cone")
    }

    fn assert_near(got: &Array1<f64>, want: &Array1<f64>, tolerance: f64) {
        assert_eq!(got.len(), want.len());
        assert!(
            got.iter().zip(want).all(|(got, want)| (got - want).abs() <= tolerance),
            "{got} is not {want}"
        );
    }

    fn rows_at_origin(set: &ConstraintSet) -> Vec<usize> {
        independent_tight_rows(set, Array1::zeros(set.ncols()).view(), 1e-8).expect("reduce")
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
        let mut combination = Array1::<f64>::zeros(p);
        for (index, weight) in [1.0_f64, -4.0, 6.0, -4.0, 1.0].iter().enumerate() {
            combination.scaled_add(*weight, &rows.row(index));
        }
        let combination_norm = combination.dot(&combination).sqrt();
        rows.row_mut(independent)
            .assign(&(&combination / combination_norm));
        rows
    }

    // ---- The verdict on a point ----

    /// Rescaling the objective `½βᵀHβ − rhsᵀβ` by `c` leaves its constrained minimizer, its
    /// active face and every KKT verdict unchanged, so the solver and the diagnostics decide
    /// identically at every `c`.
    #[test]
    fn kkt_decisions_do_not_move_when_the_objective_is_rescaled() {
        let hessian = array![
            [4.0, 1.0, 0.5, 0.0],
            [1.0, 3.0, 0.25, 0.5],
            [0.5, 0.25, 2.0, 0.75],
            [0.0, 0.5, 0.75, 5.0],
        ];
        let rhs = array![-2.0, 1.0, -1.5, 3.0];
        // The free minimizer violates the first two rows.
        let constraints = half_spaces(
            array![[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, -1.0]],
            array![0.0, 0.25, -0.4],
        );
        let solve = |c: f64| {
            let start = array![1.0, 0.0, 1.0, 0.0];
            let (hessian, rhs) = (&hessian * c, &rhs * c);
            let (beta, mut active) =
                solve_quadratic_with_linear_constraints(&hessian, &rhs, &start, &constraints, None)
                    .unwrap_or_else(|error| panic!("c = {c}: {error}"));
            active.sort_unstable();
            (beta, active)
        };
        let (optimum, face) = solve(1.0);
        assert!(!face.is_empty());
        // One step along a direction the face leaves free.
        let beside = &optimum + &array![0.0, 1.0e-3, 0.0, 0.0];
        for c in [1.0e-6, 1.0, 1.0e6] {
            let (beta, active) = solve(c);
            assert_eq!(active, face, "c = {c}");
            assert_near(&beta, &optimum, 1e-10);
            for (point, refused) in [(&optimum, false), (&beside, true)] {
                let curved = hessian.dot(point);
                let gradient = (&curved - &rhs) * c;
                let scale = c * (gradient_inf_norm(&curved) + gradient_inf_norm(&rhs));
                let verdict =
                    compute_constraint_kkt_diagnostics(point, &gradient, scale, &constraints);
                assert_eq!(
                    exceeds_at_gradient_scale(
                        verdict.stationarity,
                        ACTIVE_SET_KKT_STATIONARITY_TOL,
                        verdict.gradient_scale,
                    ),
                    refused,
                    "c = {c}: stationarity {:e} at scale {:e}",
                    verdict.stationarity,
                    verdict.gradient_scale
                );
            }
        }
    }

    /// A multiplier and its complementarity are judged at the gradient's scale. A slack of
    /// rounding under a multiplier of `2e9` is a certified face (#2695, #2714), and what is not
    /// finite certifies nothing.
    #[test]
    fn dual_kkt_channels_are_judged_at_the_gradient_scale_2695() {
        let large = 1.913580e9;
        for (dual, complementarity, scale, refused) in [
            (0.0, 4.778e-6, large, (false, false)),
            (0.0, 4.778e-6, 1.0, (false, true)),
            (0.0, 1.0e-4 * large, large, (false, true)),
            (3.0e-8, 0.0, 1.0, (true, false)),
            (3.0e-8, 0.0, large, (false, false)),
            (0.0, 0.0, 0.0, (false, false)),
            (f64::NAN, 0.0, 1.0, (true, false)),
            (0.0, 0.0, f64::INFINITY, (true, true)),
        ] {
            assert_eq!(
                kkt_dual_channel_violations(dual, complementarity, scale),
                refused,
                "dual {dual:e}, complementarity {complementarity:e}, scale {scale:e}"
            );
        }
    }

    /// Stationarity is judged above the rounding of the products that cancel in it (#1561). One
    /// unit in the last place of `(Hβ)₀ ≈ rhs₀ ≈ 5.6e12` is certified, the same residual under
    /// unit operands is not, and the products of the active rows count.
    #[test]
    fn stationarity_is_judged_above_its_operands_roundoff_floor_1561() {
        let excess = |hessian: &Array2<f64>,
                      rhs: &Array1<f64>,
                      beta: &Array1<f64>,
                      face: Option<(&Array2<f64>, &Array1<f64>)>,
                      residual: Array1<f64>| {
            let none = Array1::zeros(0);
            let (rows, multipliers) = match face {
                Some((rows, multipliers)) => (Some(rows), multipliers),
                None => (None, &none),
            };
            // Two products and `rhs` are three terms, and an active row is a fourth.
            let depth = if rows.is_some() { 4 } else { 3 };
            stationarity_roundoff_excess(hessian, rhs, beta, rows, multipliers, &residual, depth)
                .excess
        };
        let stiff = array![[4.289375e23, 0.0], [0.0, 1.0]];
        let stiff_beta = array![5.566932e12 / 4.289375e23, 0.5];
        let stiff_rhs = array![5.566932e12, 0.5];
        let one_unit = array![-9.765625e-4, 0.0];
        assert_eq!(excess(&stiff, &stiff_rhs, &stiff_beta, None, one_unit.clone()), 0.0);
        assert!(excess(&stiff, &stiff_rhs, &stiff_beta, None, array![1.0, 0.0]) > 0.5);
        assert!(
            excess(&stiff, &stiff_rhs, &stiff_beta, None, array![f64::NAN, 0.0]).is_infinite()
        );

        let unit = Array2::eye(2);
        let half = array![0.5, 0.5];
        assert!(excess(&unit, &half, &half, None, one_unit) > ACTIVE_SET_KKT_STATIONARITY_TOL);

        // `(Hβ)₁ = 4e12` cancels against `(Aᵀμ)₁ = 4e12 − ½`: the floor is about 1.3e-3 without
        // the row's product and 3.6e-3 with it.
        let tall = array![0.5, 4.0e12];
        let (rows, multipliers) = (array![[0.0, 1.0]], array![4.0e12 - 0.5]);
        let residual = array![0.0, 2.5e-3];
        let with_row = excess(&unit, &half, &tall, Some((&rows, &multipliers)), residual.clone());
        assert_eq!(with_row, 0.0);
        assert!(excess(&unit, &half, &tall, None, residual) > ACTIVE_SET_KKT_STATIONARITY_TOL);
    }

    /// An equality of a face holds when its residual is the rounding of its products and of the
    /// solve that made the point. A drift that the public feasibility tolerance accepts is
    /// neither, and a face that carries it moves the next step (#979).
    #[test]
    fn a_face_equality_is_judged_by_its_rounding_979() {
        let face = array![[0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]];
        for (point, holds) in [
            // Row 0 multiplies underflow only, while the point stays `O(1)`.
            (array![0.5, 0.3, 1.0e-33, 0.0], true),
            (array![0.5, 0.3, 1.0e-9, 0.0], false),
            (array![0.5, 0.3, -8.604942e-9, 0.0], false),
        ] {
            let certificate = certify_active_equalities(&face, &array![0.0, 0.5], &point);
            assert_eq!(
                certificate.is_certified(),
                holds,
                "{point}: residual {:e}, allowed {:e}",
                certificate.residual,
                certificate.allowed
            );
            assert!(holds || certificate.worst_row == 0);
        }
    }

    /// For a minimised objective under `A β ≥ b`, `∇f = Aᵀλ` with `λ ≥ 0` is stationary. An
    /// affine `β` has every second difference tight to the last bit, on dependent rows (#2601).
    #[test]
    fn the_kkt_cone_convention_is_grad_equals_a_transpose_lambda_2601() {
        let constraints = half_spaces(-concave_rows(6), Array1::zeros(4));
        let beta = Array1::from_shape_fn(6, |j| 0.5 + 2.0 * (j as f64));
        let gradient = constraints.a.t().dot(&array![0.25, 1.5, 0.0, 3.0]);
        let scale = gradient_inf_norm(&gradient);
        let verdict = compute_constraint_kkt_diagnostics(&beta, &gradient, scale, &constraints);
        assert_eq!(verdict.n_active, 4);
        assert!(verdict.stationarity <= 1e-12 * scale, "{:e}", verdict.stationarity);
        assert!(verdict.dual_feasibility <= 1e-12, "{:e}", verdict.dual_feasibility);
    }

    /// A refused projection leaves the residual as it was, and a reader of the verdict is told
    /// so (#2601).
    #[test]
    fn a_refused_cone_projection_is_named_in_the_rendered_verdict_2601() {
        let constraints = half_spaces(Array2::eye(2), Array1::zeros(2));
        let origin = Array1::zeros(2);
        let verdict = |gradient: Array1<f64>, scale: f64| {
            compute_constraint_kkt_diagnostics(&origin, &gradient, scale, &constraints)
        };
        let projected = verdict(array![1.0, 2.0], 2.0);
        assert!(!projected.cone_projection_refused);
        assert_eq!(projected.cone_projection_note(), "");

        let refused = verdict(array![f64::NAN, 2.0], f64::NAN);
        assert_eq!(refused.n_active, 2);
        assert!(refused.cone_projection_refused);
        let note = refused.cone_projection_note();
        assert!(note.contains("REFUSED") && note.contains("UNPROJECTED"), "{note}");
    }

    /// The primal residual is the distance to the hyperplane, at any length of its row. The row
    /// of a clamped spline end is long, and its raw slack is no distance (#500).
    #[test]
    fn the_primal_residual_is_a_distance_at_any_row_length_500() {
        let distance = 2.071e-8;
        for length in [1.0, 1000.0] {
            let row = half_spaces(array![[length, 0.0]], array![0.0]);
            let beta = array![-distance, 0.0];
            let verdict = compute_constraint_kkt_diagnostics(&beta, &Array1::zeros(2), 0.0, &row);
            assert_relative_eq!(verdict.primal_feasibility, distance, epsilon = 1e-14);
        }
    }

    // ---- Which rows make a face ----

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
            for set in [dense_set(rows.clone()), cone_set(rows.clone(), vec![1], 2)] {
                assert_eq!(rows_at_origin(&set), expected, "{rows:?}");
            }
        }
    }

    /// Neither at a point nor at the zero step from it, whose bounds are the slacks there.
    #[test]
    fn a_slack_row_is_not_on_the_face() {
        let rows = array![[1.0_f64, 0.0], [0.0, 1.0]];
        for (set, beta) in [
            (dense_set(rows.clone()), array![1.0, 0.0]),
            (cone_set(rows, vec![1], 2), array![0.0, 0.0, 1.0, 0.0]),
        ] {
            let tight = independent_tight_rows(&set, beta.view(), 1e-8).expect("reduce");
            assert_eq!(tight, vec![1]);
            let steps = set.shifted_to_delta(beta.view()).expect("the set of steps");
            assert_eq!(rows_at_origin(&steps), vec![1]);
        }
    }

    /// Slots of a cone have disjoint support, and ids run `slot·n + row`.
    #[test]
    fn each_cone_slot_is_reduced_on_its_own() {
        let set = cone_set(array![[1.0_f64, 0.0], [0.0, 1.0]], vec![1, 2], 3);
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

    /// Rows of a smooth basis at close nodes, and one that is their fourth difference and cancels
    /// to `2e-3`. Its weights on the kept rows sum to about 8000, so they are good to `4e-11` for
    /// it, far above its own Gram–Schmidt band of `1.6e-14`. A rank of seven would hand a singular
    /// system to the solve on the face (#2600, #2469).
    #[test]
    fn a_face_keeps_as_many_rows_as_its_singular_values_resolve_2600() {
        let rows = ill_conditioned_face_2600();
        let (_, singular, _) = rows.svd(false, false).expect("face SVD");
        let largest = singular.iter().copied().fold(0.0_f64, f64::max);
        let rank = singular
            .iter()
            .filter(|&&value| value > 100.0 * f64::EPSILON * 8.0 * largest)
            .count();
        assert_eq!(rank, 6, "{singular:?}");
        assert_eq!(independent_row_positions(rows.view()).len(), rank);
    }

    /// One scan brings in every direction the active rows lack and no row that lies in their
    /// span: the fourth difference of #2600, or a repeated row of a cone with one row per
    /// observation (#2469, #979).
    #[test]
    fn a_batch_of_violated_rows_adds_every_missing_direction_once() {
        let mut near_collinear = Array2::<f64>::zeros((8, 8));
        near_collinear.slice_mut(s![..7, ..]).assign(&ill_conditioned_face_2600());
        near_collinear[[7, 7]] = 1.0;
        let repeated = Array2::from_shape_fn((12, 3), |(row, column)| {
            if column == row % 3 { 1.0 } else { 0.0 }
        });
        for (rows, held, directions) in [(near_collinear, 6, vec![7]), (repeated, 1, vec![1, 2])] {
            let (m, p) = rows.dim();
            let set = ConstraintSet::Dense(half_spaces(rows, Array1::ones(m)));
            let ops = ConstraintSetOps::new(&set, 0.0).expect("operator geometry");
            let values = ops.values(&Array1::zeros(p)).expect("values at the origin");
            let active: Vec<usize> = (0..held).collect();
            let is_active: Vec<bool> = (0..m).map(|row| row < held).collect();
            let scan = scan_operator_violations(&ops, &values, &is_active).expect("scan");
            let mut entering =
                independent_violated_operator_rows(&ops, &active, &scan.inactive, p - held)
                    .expect("batch separation");
            entering.sort_unstable();
            assert_eq!(entering, directions);
        }
    }

    /// The sorted search finds the pairs a comparison of every two rows finds: exact and nearly
    /// opposite ones at any scale, never a zero row, also where the mean direction is zero.
    #[test]
    fn opposite_rows_are_the_ones_a_comparison_of_every_pair_finds() {
        let mut a = Array2::<f64>::zeros((60, 4));
        for i in 0..60 {
            for j in 0..4 {
                a[[i, j]] = ((i * 7 + j * 13) as f64 * 0.731).sin();
            }
        }
        for (copy, of, scale) in [(3, 11, -2.5), (40, 5, -1e-3), (41, 5, -7.0), (59, 0, -1.0)] {
            let row = &a.row(of) * scale;
            a.row_mut(copy).assign(&row);
        }
        a[[41, 2]] += 1e-6;
        a.row_mut(20).fill(0.0);
        let centred = concatenate![Axis(0), a, -&a];
        for rows in [a, centred] {
            let norms = row_norms(&rows);
            let mut expected = Vec::new();
            for i in 0..rows.nrows() {
                for j in (i + 1)..rows.nrows() {
                    let scale = norms[i] * norms[j];
                    if scale > 0.0 && rows.row(i).dot(&rows.row(j)) <= (1e-9 - 1.0) * scale {
                        expected.push((i, j));
                    }
                }
            }
            let mut found = antiparallel_rows(&rows, &norms);
            found.sort_unstable();
            assert!(expected.len() >= 4, "{expected:?}");
            assert_eq!(found, expected);
        }
    }

    // ---- Multipliers of a point ----

    /// `r = Aᵀλ + q` with `λ ≥ 0`, `A q ≤ 0` and `λᵢ (A q)ᵢ = 0` is the one split of `r` into its
    /// projections on the cone of the rows and on that cone's polar (Moreau).
    #[test]
    fn a_residual_splits_into_its_projections_on_the_cone_and_its_polar() {
        let weak = 1.0e-8;
        let vertex = array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.0]];
        for (a, residual) in [
            // Dropping rows and never taking one back ends on a wrong face.
            (
                array![
                    [0.85258593, -0.77270261],
                    [-1.22152485, 2.05129351],
                    [0.22794844, 1.56987265],
                ],
                array![-0.50524761, -1.10104911],
            ),
            (Array2::eye(2), array![3.0, -2.0]),
            (
                array![[1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [2.0, 2.0, 0.0]],
                array![1.5, 0.25, -0.75],
            ),
            // The multiplier belongs to the row at its own length.
            (array![[4.0, 0.0]], array![2.0, -1.0]),
            // `λ = e₃` closes this. Multipliers made from the first two rows are `1/ε` (#2298).
            (array![[1.0, weak], [-1.0, weak], [0.0, 1.0]], array![0.0, 1.0]),
            // A correlation of `1e-11` is far above its rounding, so its row enters (#2469).
            (array![[1.0, 0.0]], array![1.0e-11, 1.0]),
            // Four rows meet in three dimensions (#979).
            (vertex.clone(), array![3.0, 2.0, 0.0]),
            (vertex, array![1.0, 0.0, -1.0]),
        ] {
            let (polar, lambda) = project_stationarity_residual_on_constraint_cone(&residual, &a)
                .expect("a projection");
            assert_near(&(&polar + &a.t().dot(&lambda)), &residual, 1e-12);
            for (&multiplier, &slope) in lambda.iter().zip(&a.dot(&polar)) {
                assert!(
                    multiplier >= 0.0 && slope <= 1e-12 && (multiplier * slope).abs() <= 1e-12,
                    "{a}: multiplier {multiplier:e} with slope {slope:e}"
                );
            }
            let origin = Array1::zeros(residual.len());
            for set in both_carriers(&a) {
                let (carried, _) =
                    project_stationarity_residual_on_constraint_set(&residual, &origin, &set, &[])
                        .expect("a projection");
                assert_near(&carried, &polar, 1e-12);
            }
        }
    }

    /// Only a row that is tight at the point has a multiplier there, and directions along it obey
    /// `aᵀd ≥ 0` whatever its bound is.
    #[test]
    fn only_tight_rows_shape_the_projection_at_a_point() {
        let fan = array![[1.0, 0.0], [1.0, 1.0], [1.0, -1.0]];
        for (set, beta, residual, projected, face) in [
            (
                ConstraintSet::Dense(half_spaces(Array2::eye(2), array![0.0, -1.0])),
                array![0.0, 0.0],
                array![0.0, 1.0],
                array![0.0, 1.0],
                vec![],
            ),
            (
                cone_set(fan, vec![1], 2),
                array![0.0, 0.0, 1.0, 0.0],
                array![0.0, 0.0, 1.0, 0.0],
                array![0.0, 0.0, 1.0, 0.0],
                vec![],
            ),
            (
                ConstraintSet::Dense(half_spaces(array![[1.0, 0.0]], array![2.0])),
                array![2.0, 0.0],
                array![1.0, -1.0],
                array![0.0, -1.0],
                vec![0],
            ),
        ] {
            let (rest, active) =
                project_stationarity_residual_on_constraint_set(&residual, &beta, &set, &[])
                    .expect("a projection");
            assert_near(&rest, &projected, 1e-12);
            assert_eq!(active, face);
        }
    }

    /// Three equations in four unknowns, the third twice the first: the solution fits them and has
    /// nothing along the two directions the equations do not see.
    #[test]
    fn a_wide_system_gets_its_shortest_solution() {
        let a = array![[1.0, 0.0, 1.0, 0.0], [0.0, 2.0, 0.0, -1.0], [2.0, 0.0, 2.0, 0.0]];
        let z = least_squares(&a, &array![3.0, 5.0, 6.0]).expect("a solution");
        assert_near(&z, &array![1.5, 2.0, 1.5, -1.0], 1e-12);
    }

    // ---- The minimizer of a quadratic ----

    fn on_face(
        hessian: &Array2<f64>,
        rhs: &Array1<f64>,
        a: &Array2<f64>,
        b: &Array1<f64>,
    ) -> Array1<f64> {
        let lower = hessian
            .cholesky(Side::Lower)
            .expect("a definite metric")
            .lower_triangular();
        let whitened_rhs = gam_linalg::triangular::forward_substitution_lower_vector(&lower, rhs);
        let face = half_spaces(a.clone(), b.clone());
        let (point, multipliers) =
            solve_on_face(lower.view(), &whitened_rhs, &face).expect("the minimizer on the face");
        assert!(array_is_finite(&multipliers));
        point
    }

    /// A solve that is backward stable against the `1e16` entry of the Hessian may still leave the
    /// face. Its equality has to hold to the rounding of its own products.
    #[test]
    fn the_minimizer_on_a_stiff_face_is_on_the_face() {
        let hessian = array![[1.0e16, 1.0e8], [1.0e8, 2.0]];
        let (a, b) = (array![[0.6, 0.8]], array![1.0e-4]);
        let point = on_face(&hessian, &array![-1.0e8, 3.0], &a, &b);
        assert!(certify_active_equalities(&a, &b, &point).is_certified(), "{point}");
    }

    #[test]
    fn dependent_active_equalities_are_one_face() {
        let hessian = array![[1.0e12, 0.0, 0.0], [0.0, 3.0, 0.5], [0.0, 0.5, 2.0]];
        let (a, b) = (array![[1.0, 2.0, 0.0], [2.0, 4.0, 0.0]], array![1.0e-4, 2.0e-4]);
        let point = on_face(&hessian, &array![-2.0e5, 4.0, -1.0], &a, &b);
        assert_near(&a.dot(&point), &b, 1.0e-14);
    }

    /// `½(x² + y² + 10¹⁴z²) + x + 3y` on `x + y + 2z ≥ 0` has its minimum at `x = 1`, `y = −1` and
    /// `z = 4·10⁻¹⁴`, each up to `10⁻¹³`. An orthonormal basis of the face mixes `z` into `x` and
    /// `y`, and `10¹⁴` rounds away their digits (#4567).
    #[test]
    fn stiff_projection_keeps_the_soft_directions_4567() {
        let hessian = Array2::from_diag(&array![1.0, 1.0, 1.0e14]);
        let rhs = array![-1.0, -3.0, 0.0];
        let half_space = half_spaces(array![[1.0, 1.0, 2.0]], array![0.0]);
        let start = Array1::zeros(3);
        let (point, face) =
            solve_quadratic_with_linear_constraints(&hessian, &rhs, &start, &half_space, None)
                .expect("the projection onto one half-space");
        assert_eq!(face, vec![0]);
        assert_relative_eq!(point[0], 1.0, epsilon = 1e-12);
        assert_relative_eq!(point[1], -1.0, epsilon = 1e-12);
        let off_face = point[0] + point[1] + 2.0 * point[2];
        assert!(off_face.abs() <= 1e-14, "the end point left its face: {point:?}");
    }

    /// A strictly convex quadratic has one minimizer on a cone. The rows handed over from an
    /// earlier solve order the search and never move its end (#2366, #2432).
    #[test]
    fn warm_rows_never_move_the_minimizer_2432() {
        let quadrant = Array2::<f64>::eye(2);
        let inside = 0.5 * ACTIVE_SET_KKT_DUAL_FEASIBILITY_TOL;
        let (sine, cosine) = (0.1_f64, 0.99_f64.sqrt());
        let oblique = array![cosine, sine];
        let free = array![
            -1.0,
            -sine / cosine - 0.5 * ACTIVE_SET_PRIMAL_FEASIBILITY_TOL / sine
        ];
        let landed = &free - &(&oblique * oblique.dot(&free));
        for (a, hessian, rhs, start, warm, minimizer, face) in [
            // The metric is not diagonal, so the nearest point of the cone is another one.
            (
                quadrant.clone(),
                array![[4.0, 1.0], [1.0, 2.0]],
                array![-1.0, 2.0],
                array![0.0, 0.0],
                vec![],
                array![0.0, 1.0],
                vec![0],
            ),
            // The multiplier of the warm row is negative by less than its tolerance.
            (
                quadrant.clone(),
                quadrant.clone(),
                array![inside, 1.0],
                array![0.0, 0.0],
                vec![0],
                array![inside, 1.0],
                vec![],
            ),
            // The warm row is not tight at the start.
            (
                array![[1.0]],
                array![[1.0]],
                array![2.0],
                array![1.0],
                vec![0],
                array![2.0],
                vec![],
            ),
            // Releasing row 0 leaves row 1 violated by half the feasibility tolerance, and row 1
            // still has to be recorded (#979).
            (
                array![[1.0, 0.0], [cosine, sine]],
                quadrant,
                free,
                array![0.0, 0.0],
                vec![0],
                landed,
                vec![1],
            ),
            // The start is feasible on the warm face and is no minimizer there: row 0 has a
            // multiplier of −0.7 and the fourth coordinate a slope of 11.
            (
                Array2::from_shape_fn((3, 5), |(row, column)| f64::from(u8::from(row == column))),
                Array2::from_diag(&array![1.0, 2.0, 3.0, 1.0, 4.0]),
                array![0.6987, -2.0, -3.0, -11.3, 0.0],
                Array1::zeros(5),
                vec![0, 1, 2],
                array![0.6987, 0.0, 0.0, -11.3, 0.0],
                vec![1, 2],
            ),
        ] {
            for set in both_carriers(&a) {
                let (point, mut active) =
                    solve_quadratic_with_constraint_set(&hessian, &rhs, &start, &set, Some(&warm))
                        .expect("a minimizer");
                active.sort_unstable();
                assert_near(&point, &minimizer, 1e-13);
                assert_eq!(active, face, "{a}");
            }
        }
    }

    /// Inside the cone, on a face, and where more rows contend than a block has columns, the
    /// factored cone and its rows written out have one minimizer, and it is a KKT point (#2378).
    #[test]
    fn a_factored_cone_and_its_written_rows_have_one_minimizer_2378() {
        let written = ConstraintSet::Dense(small_cone().to_dense().expect("rows"));
        let set = ConstraintSet::KhatriRaoCone(small_cone());
        let hessian = Array2::from_shape_fn((6, 6), |(i, j)| {
            if i == j { 2.0 } else { 0.3 / (1.0 + i.abs_diff(j) as f64) }
        });
        let start = array![0.0, 0.0, 1.0, 0.1, 1.0, 0.1];
        for (rhs, inside) in [
            (array![0.5, -0.3, -2.0, 1.0, -1.5, -0.7], false),
            (array![0.3, -0.1, -2.5, -1.2, -0.4, 0.2], false),
            (array![0.2, 0.1, 3.0, 0.2, 2.5, 0.1], true),
        ] {
            let solve = |set: &ConstraintSet| {
                solve_quadratic_with_constraint_set(&hessian, &rhs, &start, set, None)
                    .expect("a minimizer")
            };
            let (point, active) = solve(&set);
            assert_near(&point, &solve(&written).0, 1e-7);
            assert_eq!(active.is_empty(), inside);
            let (violation, _) = set.max_scaled_violation(point.view()).expect("violation");
            assert!(violation <= ACTIVE_SET_PRIMAL_FEASIBILITY_TOL, "{violation:e}");
            let gradient = hessian.dot(&point) - &rhs;
            let (rest, _) =
                project_stationarity_residual_on_constraint_set(&gradient, &point, &set, &active)
                    .expect("multipliers");
            assert_near(&rest, &Array1::zeros(6), 1e-7);
        }
    }

    /// 4,096 observations say the same half-space. One row carries its multiplier, and it is the
    /// one handed over (#979).
    #[test]
    fn one_of_many_equal_rows_carries_the_face_979() {
        let mut psi = Array2::<f64>::zeros((4096, 2));
        psi.column_mut(0).fill(1.0);
        let set = cone_set(psi, vec![1], 2);
        let rhs = array![0.3, -0.2, -1.0, 0.0];
        let start = Array1::zeros(4);
        let (beta, active) =
            solve_quadratic_with_constraint_set(&Array2::eye(4), &rhs, &start, &set, Some(&[2048]))
                .expect("the vertex");
        assert_eq!(active, vec![2048]);
        assert_near(&beta, &array![0.3, -0.2, 0.0, 0.0], ACTIVE_SET_PRIMAL_FEASIBILITY_TOL);
    }

    /// A clamped or anchored end of a spline is an equality, written as two opposite rows. It is
    /// met at any length of its row and where the penalty is `1e8` times stiffer than the data.
    #[test]
    fn opposite_rows_pin_their_equality() {
        for (stiffness, a, b, tolerance) in [
            (1.0, array![[1000.0, 1000.0, 0.0, 0.0]], array![3000.0], 1e-8),
            (1.0, array![[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]], array![0.0, 0.0], 1e-8),
            (1.0e8, array![[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]], array![0.0, 0.0], 1e-6),
        ] {
            let pairs = half_spaces(concatenate![Axis(0), a, -&a], concatenate![Axis(0), b, -&b]);
            let hessian = Array2::from_diag(&array![1.0, 1.0, stiffness, stiffness]);
            let (rhs, start) = (Array1::from_elem(4, 5.0), Array1::zeros(4));
            let (beta, _) =
                solve_quadratic_with_linear_constraints(&hessian, &rhs, &start, &pairs, None)
                    .expect("a minimizer");
            for ((got, want), length) in a.dot(&beta).iter().zip(&b).zip(row_norms(&a)) {
                assert!((got - want).abs() <= tolerance * length, "{got} is not {want}");
            }
        }
    }

    /// A row violated by `δ` at the free minimizer has the multiplier `δ / nᵀH⁻¹n`. With
    /// curvatures from `1e-3` to `1e9` that is below the rounding of the gradient, about
    /// `1e-7`, so its recomputed sign is noise. Releasing the row on that sign would put it
    /// back in violation, without end.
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
                let row = half_spaces(normal.clone().insert_axis(Axis(0)), array![bound]);
                let (beta, _) =
                    solve_quadratic_with_linear_constraints(&hessian, &rhs, &target, &row, None)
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

    /// A step ends on the row it meets and names it, leaves a row that descent leaves, and stays
    /// at a vertex that is the minimizer. Rows that oppose each other up to `ε` there once gave
    /// multipliers of `±1/ε` and a search without end (#2298, #979).
    #[test]
    fn a_newton_step_names_the_rows_it_ends_on_2298() {
        let weak = 1.0e-8;
        for (a, b, gradient, mut hint, step, face) in [
            (array![[-1.0]], array![-0.1], array![-1.0], vec![], array![0.1], Some(vec![0])),
            (array![[1.0]], array![0.0], array![-1.0], vec![0], array![1.0], Some(vec![])),
            (
                array![[1.0, weak], [-1.0, weak], [0.0, 1.0]],
                Array1::zeros(3),
                array![0.0, 1.0],
                vec![],
                array![0.0, 0.0],
                None,
            ),
        ] {
            let p = gradient.len();
            let mut direction = Array1::zeros(p);
            solve_newton_direction_with_linear_constraints(
                &Array2::eye(p),
                &gradient,
                &Array1::zeros(p),
                &half_spaces(a, b),
                &mut direction,
                Some(&mut hint),
            )
            .expect("a step");
            assert_near(&direction, &step, 1e-8);
            assert!(face.is_none_or(|face| face == hint), "{hint:?}");
        }
    }

    // ---- The point a solve starts from ----

    /// A step cut short by a row has to land on that row and name it, or the next one is cut
    /// short there again (#2695).
    #[test]
    fn a_metric_projection_lands_on_the_binding_face_and_names_it_2695() {
        let rows = array![[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let set = ConstraintSet::Dense(half_spaces(rows, array![0.0, 0.0, 1.0]));
        for (point, metric, landed, face) in [
            (array![0.0, 0.0], None, array![0.5, 0.5], vec![2]),
            (array![0.0, 0.0], Some(array![1.0, 4.0]), array![0.8, 0.2], vec![2]),
            (array![0.7, 0.9], Some(array![3.0, 0.5]), array![0.7, 0.9], vec![]),
            (array![-1.0, 0.2], None, array![0.0, 1.0], vec![0, 2]),
        ] {
            let (nearest, mut bound) =
                project_point_onto_constraint_set_in_metric(&point, metric.as_ref(), &set, None)
                    .expect("a projection");
            bound.sort_unstable();
            assert_near(&nearest, &landed, 1e-12);
            assert_eq!(bound, face, "{point}");
        }
    }

    /// The rows `β₁ ≥ 0`, `β₂ ≥ 0`, `β₁ + β₂ ≤ 0` leave the origin alone, so nothing keeps a
    /// margin from them and a start moved inside does not exist. The nearest point does.
    #[test]
    fn the_nearest_feasible_point_exists_where_no_interior_does() {
        let constraints =
            half_spaces(array![[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]], Array1::zeros(3));
        let outside = array![0.4, -0.3];
        assert!(project_point_strictly_into_feasible_cone(&outside, &constraints).is_none());
        let nearest = nearest_feasible_point(&outside, &constraints).expect("the origin");
        assert_near(&nearest, &array![0.0, 0.0], 1e-12);

        let half_plane = half_spaces(array![[1.0, 0.0]], array![0.25]);
        let inside = array![0.7, -0.3];
        assert_eq!(nearest_feasible_point(&inside, &half_plane).unwrap(), inside);
        let moved = nearest_feasible_point(&array![-1.0, -0.3], &half_plane).unwrap();
        assert_near(&moved, &array![0.25, -0.3], 1e-12);
    }

    /// `−(β_{i+2} − 2β_{i+1} + β_i)`, which is positive for a concave smooth.
    fn concave_rows(p: usize) -> Array2<f64> {
        Array2::from_shape_fn((p - 2, p), |(i, j)| match j.checked_sub(i) {
            Some(0 | 2) => -1.0,
            Some(1) => 2.0,
            _ => 0.0,
        })
    }

    /// `β = 0` lies on every row of a concave smooth, and a solve that starts there starts with
    /// all of them bound (#873). A start that has curvature keeps it.
    #[test]
    fn a_start_is_moved_off_every_row_and_no_further_873() {
        let constraints = half_spaces(concave_rows(5), Array1::zeros(3));
        let curved = Array1::from_shape_fn(5, |j| -(j as f64 - 2.0).powi(2));
        for start in [Array1::zeros(5), curved] {
            let moved = project_point_strictly_into_feasible_cone(&start, &constraints)
                .expect("a point inside");
            assert_near(&moved, &start, 1e-3);
            for row in 0..3 {
                let slack = scaled_constraint_slack(&moved, &constraints, row);
                assert!(slack >= 0.5 * ACTIVE_SET_INTERIOR_SEED_MARGIN, "row {row}: {slack:e}");
            }
        }
    }

    /// Two opposite rows are the equality `β₀ = 0`. Moving both inwards would leave no point at
    /// all, so they stay tight while the shape rows get their margin.
    #[test]
    fn a_start_stays_on_an_equality_and_inside_the_shape_rows() {
        let mut a = Array2::<f64>::zeros((5, 5));
        for (row, column, value) in
            [(0, 2, 1.0), (1, 3, 1.0), (2, 4, 1.0), (3, 0, 1.0), (4, 0, -1.0)]
        {
            a[[row, column]] = value;
        }
        let constraints = half_spaces(a, Array1::zeros(5));
        let start = array![0.7, -0.2, -0.5, -0.3, -0.1];
        let moved = project_point_strictly_into_feasible_cone(&start, &constraints)
            .expect("a point on the equality");
        for row in 0..3 {
            let slack = scaled_constraint_slack(&moved, &constraints, row);
            assert!(slack >= 0.4 * ACTIVE_SET_INTERIOR_SEED_MARGIN, "row {row}: {slack:e}");
        }
        assert!(moved[0].abs() <= 1e-6, "{moved}");
    }

    /// Three of a block's four rows contend for this start and only rows 1 and 2 bind (#2378).
    /// The block without rows stays where it is.
    #[test]
    fn a_start_lands_on_the_right_pair_of_contending_rows_2378() {
        let start = array![0.4, -0.2, -1.0, -0.5, 0.3, 0.05];
        let set = ConstraintSet::KhatriRaoCone(small_cone());
        let written = ConstraintSet::Dense(small_cone().to_dense().expect("rows"));
        let moved = project_point_strictly_into_feasible_constraint_set(&start, &set)
            .expect("a point inside");
        let same = project_point_strictly_into_feasible_constraint_set(&start, &written)
            .expect("a point inside");
        assert_near(&moved, &same, 1e-7);
        assert_near(&moved.slice(s![..2]).to_owned(), &array![0.4, -0.2], 1e-8);
        let values = set.values(moved.view()).expect("values");
        let slack = |row: usize| values[row] / set.row_norm(row).expect("norm");
        for row in 0..set.nrows() {
            assert!(slack(row) >= 0.5 * ACTIVE_SET_INTERIOR_SEED_MARGIN - 1e-9, "row {row}");
        }
        for (bound, free) in [(1, 0), (2, 3)] {
            assert!(slack(bound) < ACTIVE_SET_INTERIOR_SEED_MARGIN + 1e-7, "row {bound}");
            assert!(slack(free) > slack(2) + 1e-9, "row {free}");
        }
    }
}
