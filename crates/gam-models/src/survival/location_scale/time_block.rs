use super::*;
use gam_solve::gauge::Gauge;

pub(crate) fn time_derivative_guard_rows(
    design_derivative_exit: &DesignMatrix,
    derivative_offset_exit: &Array1<f64>,
    derivative_guard: f64,
) -> Result<Option<TimeDerivativeGuardRows>, String> {
    build_time_derivative_guard_constraints(
        design_derivative_exit,
        derivative_offset_exit,
        derivative_guard,
        LOCATION_SCALE_GUARD_POLICY,
    )
    .map_err(map_guard_constraint_failure)
}

/// Render a shared guard-constraint failure into the location-scale error
/// vocabulary, preserving the family's historical wording.
pub(crate) fn map_guard_constraint_failure(failure: GuardConstraintFailure) -> String {
    match failure {
        GuardConstraintFailure::RowOffsetMismatch { rows, offsets } => {
            SurvivalLocationScaleError::InvalidConfiguration {
                reason: format!(
                    "time derivative guard constraints require matching rows/offsets: rows={rows}, offsets={offsets}"
                ),
            }
            .into()
        }
        GuardConstraintFailure::GuardOutOfRange { guard, range } => {
            SurvivalLocationScaleError::ConstraintViolation {
                reason: format!(
                    "time derivative guard must be finite and {range}, got {guard}"
                ),
            }
            .into()
        }
        GuardConstraintFailure::NonFiniteOffset { row, offset } => {
            SurvivalLocationScaleError::ConstraintViolation {
                reason: format!(
                    "time derivative guard constraints require finite derivative offsets; found offset[{row}]={offset}"
                ),
            }
            .into()
        }
        GuardConstraintFailure::NonFiniteDesign { row, col } => {
            SurvivalLocationScaleError::ConstraintViolation {
                reason: format!(
                    "time derivative guard constraints require finite derivative design entries; found row {row}, column {col}"
                ),
            }
            .into()
        }
        GuardConstraintFailure::InfeasibleRow {
            row,
            offset,
            guard,
            no_time_coefficients,
        } => {
            let detail = if no_time_coefficients {
                "with no time coefficients"
            } else {
                "zero derivative design row"
            };
            let reason = if no_time_coefficients {
                format!(
                    "time derivative guard is infeasible at row {row}: offset={offset:.3e} < guard={guard:.3e} {detail}"
                )
            } else {
                format!(
                    "time derivative guard is infeasible at row {row}: {detail} with offset={offset:.3e} < guard={guard:.3e}"
                )
            };
            SurvivalLocationScaleError::ConstraintViolation { reason }.into()
        }
    }
}

pub(crate) fn structural_time_initial_beta_guess(
    design_derivative_exit: &Array2<f64>,
    derivative_offset_exit: &Array1<f64>,
    age_exit: &Array1<f64>,
    derivative_guard: f64,
    coefficient_lower_bounds: Option<&Array1<f64>>,
) -> Option<Array1<f64>> {
    let n = design_derivative_exit.nrows();
    let p = design_derivative_exit.ncols();
    if p == 0 || n == 0 || derivative_offset_exit.len() != n || age_exit.len() != n {
        return None;
    }

    let mut target = Array1::<f64>::zeros(n);
    for i in 0..n {
        // An exit at age 0 has no finite `1/age` target: the warm start is
        // unavailable rather than built on a floored age.
        if !(age_exit[i] > 0.0) {
            return None;
        }
        let desired = 1.0 / age_exit[i];
        target[i] = (desired - derivative_offset_exit[i]).max(0.0);
    }

    // Minimum-norm least squares `β = (XᵀX)⁺ Xᵀt`: the unique solution with no
    // component along a direction the derivative design does not observe. The
    // pseudo-inverse drops exactly the eigen-directions of XᵀX indistinguishable
    // from zero in floating point — `|λ_i|` within the accumulated rounding of
    // forming XᵀX (`n` products per entry) and of the eigensolve (`p` sweeps),
    // relative to `λ_max` — so no ridge biases the identified directions.
    use gam_linalg::faer_ndarray::strict_symmetric_eigh;
    use gam_linalg::roundoff::accumulation_growth;
    let xtx = gam_linalg::faer_ndarray::fast_ata(design_derivative_exit);
    let xty = fast_atv(design_derivative_exit, &target);
    // `fast_ata` accumulates one triangle and mirrors it.
    let (eigenvalues, eigenvectors) = strict_symmetric_eigh(
        &xtx,
        gam_linalg::roundoff::SymmetricAssembly::Mirrored,
        faer::Side::Lower,
    )
    .ok()?;
    let lambda_max = eigenvalues.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    if !(lambda_max > 0.0) {
        return None;
    }
    let rank_band = accumulation_growth(n + p) * lambda_max;
    let mut beta_init = Array1::<f64>::zeros(p);
    for (k, &lambda) in eigenvalues.iter().enumerate() {
        if lambda > rank_band {
            let q = eigenvectors.column(k);
            beta_init.scaled_add(q.dot(&xty) / lambda, &q);
        }
    }
    if let Some(lower_bounds) = coefficient_lower_bounds
        && let Some(constraints) = lower_bound_constraints(lower_bounds)
    {
        // `beta_init` is the length-`p` minimum-norm solution and `constraints` is
        // derived from the same `p`-column derivative design, so the projection
        // is dimensionally consistent by construction. If a future refactor
        // breaks that invariant, abandon the structural guess rather than
        // propagate a hard error out of this best-effort warm start.
        beta_init = project_onto_linear_constraints(p, &constraints, Some(&beta_init)).ok()?;
    }

    let d_raw_init = fast_av(design_derivative_exit, &beta_init) + derivative_offset_exit;
    if d_raw_init
        .iter()
        .all(|v| v.is_finite() && *v >= derivative_guard)
    {
        Some(beta_init)
    } else {
        None
    }
}

#[derive(Clone, Debug)]
pub(crate) struct TimeIdentifiabilityTransform {
    /// Maps the inner solver's reduced (active) time coefficients back to the
    /// raw I-spline layout through the canonical Gauge-owned affine section:
    /// `β_time_raw = T · θ + a`.
    pub(crate) gauge: Gauge,
}

#[derive(Clone, Debug)]
pub(crate) struct TimeBlockPrepared {
    pub(crate) design_entry: Array2<f64>,
    pub(crate) design_exit: Array2<f64>,
    pub(crate) design_derivative_exit: Array2<f64>,
    pub(crate) coefficient_lower_bounds: Option<Array1<f64>>,
    pub(crate) linear_constraints: Option<LinearInequalityConstraints>,
    pub(crate) penalties: Vec<Array2<f64>>,
    /// Structural null-space dimension of each (possibly reduced) penalty,
    /// aligned with `penalties`. Carries the reduced count when the block has
    /// been collapsed to its identifiable parametric form so the REML log-det
    /// accounting matches the actual `zᵀ S z` rank rather than the raw basis.
    pub(crate) nullspace_dims: Vec<usize>,
    pub(crate) initial_beta: Option<Array1<f64>>,
    pub(crate) transform: TimeIdentifiabilityTransform,
    /// The offsets of the time transform: the input's own, or zero where the warp is absent.
    pub(crate) offset_entry: Array1<f64>,
    pub(crate) offset_exit: Array1<f64>,
    pub(crate) derivative_offset_exit: Array1<f64>,
}

pub(crate) fn lower_bound_constraints(
    lower_bounds: &Array1<f64>,
) -> Option<LinearInequalityConstraints> {
    LinearInequalityConstraints::from_per_coordinate_lower_bounds(lower_bounds)
}

pub(crate) fn structural_time_coefficient_lower_bounds(
    design_value_entry: &DesignMatrix,
    design_value_exit: &DesignMatrix,
    design_derivative_exit: &DesignMatrix,
    derivative_offset_exit: &Array1<f64>,
    lower_bound: f64,
) -> Result<Option<Array1<f64>>, String> {
    if design_derivative_exit.nrows() != derivative_offset_exit.len() {
        return Err(SurvivalLocationScaleError::InvalidConfiguration { reason: format!(
            "structural time coefficient bounds require matching rows/offsets: rows={}, offsets={}",
            design_derivative_exit.nrows(),
            derivative_offset_exit.len()
        ) }.into());
    }
    let p = design_derivative_exit.ncols();
    let nrows = design_derivative_exit.nrows();
    if design_value_entry.ncols() != p
        || design_value_exit.ncols() != p
        || design_value_entry.nrows() != nrows
        || design_value_exit.nrows() != nrows
    {
        return Err(SurvivalLocationScaleError::DimensionMismatch { reason: format!(
            "structural time coefficient bounds require entry/exit/derivative designs of the same shape: \
             derivative={nrows}x{p}, value_entry={}x{}, value_exit={}x{}",
            design_value_entry.nrows(),
            design_value_entry.ncols(),
            design_value_exit.nrows(),
            design_value_exit.ncols(),
        ) }.into());
    }
    if p == 0 {
        return Ok(None);
    }
    if !lower_bound.is_finite() || lower_bound <= 0.0 {
        return Err(SurvivalLocationScaleError::ConstraintViolation {
            reason: format!(
                "structural time coefficient lower bound must be finite and > 0, got {lower_bound}"
            ),
        }
        .into());
    }

    const DERIVATIVE_TOL: f64 = 1e-12;
    // A time column is a monotone I-spline SHAPE column — bounded `β ≥ 0`, the
    // exact domain-wide monotonicity certificate — iff it either VARIES IN VALUE
    // across the observed entry∪exit domain OR has POSITIVE DERIVATIVE SUPPORT at
    // some training row. The unique column that satisfies NEITHER is the free
    // level/intercept column (value-constant everywhere AND derivative ≡ 0),
    // whose coefficient is the any-sign baseline level; it stays `NEG_INFINITY`.
    //
    // The value clause is what closes the #2332 gap: a genuine tail I-spline
    // column whose M-spline derivative support sits beyond the largest training
    // exit time is ≈0 at every training row (so the old derivative-only clause
    // missed it) yet still varies in value — which is EXACTLY why `keep_cols`
    // retained it (`ispline_columns_varying_on` in `construction.rs`, the same
    // geometric criterion applied here at the point of use). The derivative
    // clause is retained so a minimal warp column that carries derivative
    // structure without a materialized value spread (e.g. an anchor-centered
    // `log t` stand-in whose exit value design is 0 but whose derivative is
    // active) is still correctly bound. The two clauses are a strict SUPERSET of
    // the old derivative-only rule, so no already-bound column ever loses its
    // constraint.
    // Diagnostics only: nonzero entries at or below the derivative-activity
    // tolerance above are reported as "sub-tolerance nonzeros" to explain a
    // missing structural lower bound. An exact zero is a hard zero, not round-off.

    let mut lower_bounds = Array1::from_elem(p, f64::NEG_INFINITY);
    let mut has_shape_column = false;
    for (row, &offset) in derivative_offset_exit.iter().enumerate() {
        if !offset.is_finite() {
            return Err(SurvivalLocationScaleError::ConstraintViolation { reason: format!(
                "structural time coefficient bounds require finite derivative offsets; found offset[{row}]={offset}"
            ) }.into());
        }
        // A shortfall inside the rounding band `γ₂·(|guard| + |offset|)` of the
        // subtraction that compares them still encodes the guard.
        if lower_bound - offset
            > gam_linalg::roundoff::accumulation_band(2, lower_bound.abs() + offset.abs())
        {
            return Err(SurvivalLocationScaleError::ConstraintViolation { reason: format!(
                "structural time coefficient bounds require derivative offsets to encode the derivative guard at row {row}: offset={offset:.3e} < guard={lower_bound:.3e}"
            ) }.into());
        }
    }
    // Stream column-by-column so operator-backed (Lazy) designs never have to
    // materialize as a single nrows×ncols dense buffer. `extract_column` is
    // O(n) for dense, O(nnz_j) for sparse, and O(matvec_n) for lazy operators
    // — the operator-form path the strict policy demands.
    let mut col_maxes: Vec<(usize, f64)> = Vec::new();
    let mut total_subtol_nonzeros = 0_usize;
    for col in 0..p {
        // Derivative pass: (1) integrity — the M-spline derivative basis must be
        // finite and NON-NEGATIVE at every training row (a monotone I-spline's
        // derivative is an M-spline, ≥ 0 everywhere); (2) `has_positive_support`,
        // one half of the OR sign-cone decision below. On its own the derivative
        // pass is INSUFFICIENT to classify: a genuine tail shape column whose
        // M-spline support sits beyond the largest training exit time is ≈0 at
        // every training row yet still varies in value, so the value pass below is
        // what actually catches it (#2332). Bounding by derivative activity alone
        // left it unconstrained and the penalized fit drove it negative, producing
        // a non-monotone warp at prediction horizons in that column's support.
        let column = design_derivative_exit.extract_column(col);
        if column.len() != nrows {
            return Err(SurvivalLocationScaleError::DimensionMismatch { reason: format!(
                "structural time coefficient bounds: extract_column returned {} entries for column {col}, expected {nrows}",
                column.len()
            ) }.into());
        }
        let mut col_max = 0.0_f64;
        let mut col_subtol_nonzeros = 0_usize;
        let mut has_positive_support = false;
        for (row, &value) in column.iter().enumerate() {
            if !value.is_finite() {
                return Err(SurvivalLocationScaleError::ConstraintViolation { reason: format!(
                    "structural time coefficient bounds require finite derivative design entries; found row {row}, column {col}"
                ) }.into());
            }
            if value < -DERIVATIVE_TOL {
                return Err(SurvivalLocationScaleError::ConstraintViolation { reason: format!(
                    "structural time coefficient bounds require a non-negative derivative basis at row {row}, column {col}; found {value:.3e}"
                ) }.into());
            }
            if value > DERIVATIVE_TOL {
                has_positive_support = true;
            }
            let abs_value = value.abs();
            if abs_value > col_max {
                col_max = abs_value;
            }
            if abs_value > 0.0 && abs_value <= DERIVATIVE_TOL {
                col_subtol_nonzeros += 1;
            }
        }

        // Value-space classification. A column whose value varies across
        // entry∪exit is a monotone I-spline shape column and must satisfy
        // `β ≥ 0` over the WHOLE axis — not only where its derivative happens to
        // be active at a training row (the #2332 tail case). Combined with the
        // derivative clause below via OR.
        let entry_col = design_value_entry.extract_column(col);
        let exit_col = design_value_exit.extract_column(col);
        if entry_col.len() != nrows || exit_col.len() != nrows {
            return Err(SurvivalLocationScaleError::DimensionMismatch { reason: format!(
                "structural time coefficient bounds: value extract_column returned entry={} exit={} entries for column {col}, expected {nrows}",
                entry_col.len(),
                exit_col.len()
            ) }.into());
        }
        let mut vmin = f64::INFINITY;
        let mut vmax = f64::NEG_INFINITY;
        for &value in entry_col.iter().chain(exit_col.iter()) {
            if !value.is_finite() {
                return Err(SurvivalLocationScaleError::ConstraintViolation { reason: format!(
                    "structural time coefficient bounds require finite value design entries in column {col}"
                ) }.into());
            }
            vmin = vmin.min(value);
            vmax = vmax.max(value);
        }
        // Each value is a sum over the `p` partition-of-unity basis functions; a spread
        // inside that sum's rounding band `γ_p·max|value|` is arithmetic, not variation.
        let value_varies =
            (vmax - vmin) > gam_linalg::roundoff::accumulation_growth(p) * vmin.abs().max(vmax.abs());
        if value_varies || has_positive_support {
            lower_bounds[col] = 0.0;
            has_shape_column = true;
        }
        if col_subtol_nonzeros > 0 {
            total_subtol_nonzeros += col_subtol_nonzeros;
            col_maxes.push((col, col_max));
        }
    }

    if !has_shape_column {
        // No value-varying (monotone I-spline) shape column on this candidate's
        // time design.
        //
        // Two distinct regimes reach this branch and only one of them is
        // surprising:
        //
        // 1. `learn_timewiggle = true` (the large-scale survival
        //    marginal-slope path). `main.rs:3846` deliberately routes to
        //    `SurvivalTimeBasisConfig::None`, which produces an `(n, 0)`
        //    empty time-basis: the parametric baseline plus the timewiggle
        //    block carry the entire time structure, and the exit-time
        //    derivative information lives in `derivative_offset_exit`,
        //    not in any basis column. `prepare_survival_time_stack` then
        //    appends `tw.ncols` **exactly zero** tail columns to keep
        //    shapes aligned with the timewiggle-extended coefficient
        //    vector. Those tail zeros are value-constant (all zero) and carry
        //    no shape signal, there is nothing to constrain with a structural
        //    lower-bound ridge, and the right answer is `Ok(None)`.
        //
        // 2. `--time-basis ispline` without timewiggle. Here
        //    the basis was *intended* to span exit-time variation; a
        //    degenerate build that produces only sub-tolerance entries
        //    points at a real numerical bug upstream (knot inference,
        //    cell-moment construction, derivative formula, etc.).
        //
        // The two regimes differentiate by whether the design has any
        // derivative entry that is nonzero but stays at or below
        // `DERIVATIVE_TOL`. Regime 1 leaves the tail columns at exact
        // zero; regime 2 leaves residual
        // float-scale entries from the upstream basis builder. We log
        // warn-level only in the surprising regime.
        if total_subtol_nonzeros > 0 {
            log::debug!(
                "structural time coefficient bounds: no value-varying shape column on this candidate's time design ({} rows × {} cols, sub-tolerance derivative nonzero entries (0 < |v| ≤ {:.0e}): {}, max(|.|) of the columns carrying them: {:?}); skipping the structural lower-bound ridge — fit may converge to a non-monotone-in-time hazard",
                nrows,
                p,
                DERIVATIVE_TOL,
                total_subtol_nonzeros,
                col_maxes,
            );
        }
        return Ok(None);
    }
    Ok(Some(lower_bounds))
}

pub(crate) fn structural_time_coefficient_lower_bounds_with_monotone_time_wiggle(
    design_value_entry: &DesignMatrix,
    design_value_exit: &DesignMatrix,
    design_derivative_exit: &DesignMatrix,
    derivative_offset_exit: &Array1<f64>,
    lower_bound: f64,
    monotone_time_wiggle_ncols: usize,
) -> Result<Option<Array1<f64>>, String> {
    let mut lower_bounds = structural_time_coefficient_lower_bounds(
        design_value_entry,
        design_value_exit,
        design_derivative_exit,
        derivative_offset_exit,
        lower_bound,
    )?;
    let Some(bounds) = lower_bounds.as_mut() else {
        return Ok(None);
    };
    if monotone_time_wiggle_ncols == 0 {
        return Ok(lower_bounds);
    }
    if monotone_time_wiggle_ncols > bounds.len() {
        return Err(SurvivalLocationScaleError::DimensionMismatch { reason: format!(
            "structural time coefficient bounds cannot reserve {monotone_time_wiggle_ncols} monotone wiggle columns from {} coefficients",
            bounds.len()
        ) }.into());
    }

    // Time wiggle columns are appended as zero-derivative tail columns in the
    // linear time block, but they re-enter through a monotone I-spline
    // composition h = h_base + I(h_base) @ beta_w. For that composition,
    // beta_w >= 0 implies dq/dh_base = 1 + I'(h_base) @ beta_w >= 1 because
    // I' is an M-spline and therefore non-negative. The sign of the baseline
    // hazard trend does not change this requirement: negative beta_w is the
    // wrong monotonicity direction for the time wiggle in every case.
    let tail_start = bounds.len() - monotone_time_wiggle_ncols;
    for col in tail_start..bounds.len() {
        if !bounds[col].is_finite() || bounds[col] < 0.0 {
            bounds[col] = 0.0;
        }
    }
    Ok(lower_bounds)
}

/// Project `beta0` (or the origin when `beta0` is `None`) onto the feasible
/// polytope `{x : A x >= b}`.
///
/// Rows are one-sided half-spaces. An equality `cᵀx = d` must therefore be
/// supplied as the opposing pair `cᵀx >= d` and `-cᵀx >= -d`; a single
/// zero-right-hand-side row such as `cᵀx >= 0` remains a genuine inequality, so
/// projecting an already-feasible seed against that row is intentionally a
/// no-op.
///
/// The geometry only makes sense when every operand lives in the same
/// `dim`-dimensional space, so the function validates its three independent
/// dimensions up front rather than letting an ndarray broadcast mismatch
/// `unwrap()` into a process-wide panic (see issue #374: a stale, lower-
/// dimensional warm-start hint reached this projection with `beta0.len() !=
/// dim` and the `&beta + &corrections.row(i)` add panicked with
/// `IncompatibleShape`). A length mismatch is a caller contract violation,
/// so it is surfaced as a structured `Result::Err` that the marginal-slope /
/// location-scale pipelines turn into a clean `GamfitError` instead of a panic
/// crossing the Rust/Python boundary.
pub fn project_onto_linear_constraints(
    dim: usize,
    constraints: &LinearInequalityConstraints,
    beta0: Option<&Array1<f64>>,
) -> Result<Array1<f64>, String> {
    if let Some(b0) = beta0
        && b0.len() != dim
    {
        return Err(SurvivalLocationScaleError::DimensionMismatch {
            reason: format!(
                "project_onto_linear_constraints: beta0 length {} does not match dim {dim}",
                b0.len()
            ),
        }
        .into());
    }
    if constraints.a.nrows() != constraints.b.len() {
        return Err(SurvivalLocationScaleError::DimensionMismatch {
            reason: format!(
                "project_onto_linear_constraints: constraint A has {} rows but b has length {}",
                constraints.a.nrows(),
                constraints.b.len()
            ),
        }
        .into());
    }
    let beta0_vec = beta0.cloned().unwrap_or_else(|| Array1::zeros(dim));
    if constraints.a.ncols() != dim || constraints.a.nrows() == 0 {
        return Ok(beta0_vec);
    }

    // EXACT projection of the seed onto the feasible polytope `{β : Aβ ≥ b}`.
    //
    // The monotone time-derivative guard emits ONE constraint row per
    // observation, so a survival fit on a discrete / tied inspection grid (the
    // interval-censored `SurvInterval(L, R, event)` path) hands this O(n)
    // heavily near-parallel rows — and they are NOT bit-identical (per-row
    // offsets / covariate-dependent derivative designs make tied-time rows
    // distinct but nearly collinear). Dykstra alternating projection over such
    // a system converges only LINEARLY and, at any finite sweep cap, stalls far
    // above tolerance (5e-3..2e-2 at 100 sweeps); the previous implementation
    // then SILENTLY returned that infeasible point, which the downstream
    // active-set QP entry gate (`check_linear_feasibility`, `tol = 1e-8`)
    // rejected as an "infeasible iterate" — aborting the whole interval
    // warm start (#1108).
    //
    // The active-set QP solves the projection `min ½‖β − β0‖²  s.t.  Aβ ≥ b`
    // EXACTLY in a single solve, rank-reducing the dependent guard rows
    // internally (pivoted QR + Bland anti-cycling), so it does not stall on
    // redundancy. Take the STRICTLY-INTERIOR projection first: it returns the
    // nearest point whose every row clears the `1e-6` scaled interior margin,
    // so the seed clears the downstream raw `1e-8` gate with ~100× room. If the
    // margin-shifted system has empty interior, fall back to the exact boundary
    // projection (`H = I`). If BOTH exact solves refuse, the constraint system
    // has no certified feasible point and we return a HARD ERROR with the
    // residual — never a silently-accepted infeasible seed.
    let n_rows = constraints.a.nrows();
    // Accept a candidate projection iff it clears the downstream feasibility
    // gate (`check_linear_feasibility`, raw absolute `1e-8`) — the exact
    // contract the consumer enforces. The strict-interior projection clears it
    // by orders of magnitude; the boundary projection sits at the gate, so we
    // accept it only when it genuinely lands inside.
    const DOWNSTREAM_FEASIBILITY_GATE_TOL: f64 = MONOTONE_CONE_FEASIBILITY_GATE_TOL;
    let worst_raw_violation = |b: &Array1<f64>| -> (f64, usize) {
        let mut worst = 0.0_f64;
        let mut worst_row = 0usize;
        for i in 0..n_rows {
            let slack = constraints.a.row(i).dot(b) - constraints.b[i];
            let viol = (-slack).max(0.0);
            if viol > worst {
                worst = viol;
                worst_row = i;
            }
        }
        (worst, worst_row)
    };

    if let Some(interior) =
        gam_solve::active_set::project_point_strictly_into_feasible_cone(&beta0_vec, constraints)
        && worst_raw_violation(&interior).0 <= DOWNSTREAM_FEASIBILITY_GATE_TOL
    {
        return Ok(interior);
    }
    let identity = Array2::<f64>::eye(dim);
    let boundary_refusal = match gam_solve::active_set::solve_quadratic_with_linear_constraints(
        &identity,
        &beta0_vec,
        &beta0_vec,
        constraints,
        None,
    ) {
        Ok((boundary, _active)) => {
            let (worst, worst_row) = worst_raw_violation(&boundary);
            if worst <= DOWNSTREAM_FEASIBILITY_GATE_TOL {
                return Ok(boundary);
            }
            format!("its solution violates row {worst_row} by {worst:.3e}")
        }
        Err(error) => format!("it refused: {error}"),
    };
    Err(SurvivalLocationScaleError::ConstraintViolation {
        reason: format!(
            "project_onto_linear_constraints could not certify a feasible projection of the \
             seed onto the monotone time-derivative cone ({n_rows} guard rows): the \
             strict-interior projection found no interior point clearing the downstream gate \
             tol={DOWNSTREAM_FEASIBILITY_GATE_TOL:.1e}, and the exact boundary projection \
             {boundary_refusal}. This is a genuine feasibility failure of the constraint \
             system, surfaced rather than silently returning an infeasible seed."
        ),
    }
    .into())
}

/// The ONE round-off allowance every post-update feasibility check in this
/// family uses, given the scale of the quantity being thresholded.
///
/// A post-update sanity check must accept any β the DOWNSTREAM consumer gates
/// (`check_linear_feasibility` / `project_onto_linear_constraints`, both at
/// [`MONOTONE_CONE_FEASIBILITY_GATE_TOL`]) already certify as feasible, or it
/// hard-errors a round-off-feasible iterate the rest of the pipeline treats as
/// feasible (#1569: the survival-LS final-refit cone-projected β at slack
/// ~-6.6e-9). So the relative allowance
/// [`CONSTRAINT_NONNEGATIVITY_REL_TOL`]·scale is FLOORED at that gate.
///
/// This exists as a function rather than as an expression repeated at each call
/// site because #1569 was landed on the time block's
/// [`validate_linear_constraints`] alone while the link-wiggle arm of
/// `post_update_block_beta` — the other half of the same `if`/`else if` — kept
/// rejecting at the unfloored `1e-10`, two orders TIGHTER than the gate its own
/// consumers certify to (#2722). Both arms now derive the tolerance here, so
/// the asymmetry cannot be reintroduced by editing one of them.
///
/// `scale` is the caller's problem scale (a constraint row's magnitude, or the
/// coefficient's own magnitude for the identity-row nonnegativity cone); it is
/// floored at 1 so the allowance is never SMALLER than the absolute gate for a
/// vanishing scale.
#[inline]
pub(crate) fn roundoff_feasible_slack_tol(scale: f64) -> f64 {
    (CONSTRAINT_NONNEGATIVITY_REL_TOL * scale.max(1.0)).max(MONOTONE_CONE_FEASIBILITY_GATE_TOL)
}

pub(crate) fn validate_linear_constraints(
    label: &str,
    beta: &Array1<f64>,
    constraints: &LinearInequalityConstraints,
) -> Result<(), String> {
    if beta.len() != constraints.a.ncols() {
        return Err(SurvivalLocationScaleError::DimensionMismatch { reason: format!(
            "survival location-scale {label} constraint dimension mismatch: beta={}, constraints={}",
            beta.len(),
            constraints.a.ncols()
        ) }.into());
    }
    if constraints.a.nrows() != constraints.b.len() {
        return Err(SurvivalLocationScaleError::DimensionMismatch {
            reason: format!(
                "survival location-scale {label} constraint row mismatch: A rows={}, b len={}",
                constraints.a.nrows(),
                constraints.b.len()
            ),
        }
        .into());
    }

    let mut worst_row = None;
    let mut worst_slack = 0.0_f64;
    let mut worst_tol = 0.0_f64;
    for row in 0..constraints.a.nrows() {
        let a_row = constraints.a.row(row);
        let slack = a_row.dot(beta) - constraints.b[row];
        let scale = a_row
            .iter()
            .zip(beta.iter())
            .map(|(a, b)| (a * b).abs())
            .sum::<f64>()
            .max(constraints.b[row].abs());
        // #1569's floored allowance, derived in ONE place shared with the
        // link-wiggle arm of `post_update_block_beta` (#2722).
        let tol = roundoff_feasible_slack_tol(scale);
        if slack < -tol && (worst_row.is_none() || slack < worst_slack) {
            worst_row = Some(row);
            worst_slack = slack;
            worst_tol = tol;
        }
    }
    if let Some(row) = worst_row {
        return Err(SurvivalLocationScaleError::ConstraintViolation { reason: format!(
            "survival location-scale {label} violates represented linear constraint at row {row}: slack={worst_slack:.3e}, tol={worst_tol:.3e}"
        ) }.into());
    }
    Ok(())
}

/// Whether the model has no time warp and `log t` rides the location instead.
///
/// With one scale for every row the model is the parametric AFT `u = (log t − μ)/σ` of
/// `survreg` and `lifelines`: a single σ does not identify any other shape of the clock
/// (#736, #892). The formula decides it, by a scale block without a penalty, no time wiggle and
/// a time basis; every basis that has columns contains `log t`. Without a time basis the clock
/// is the baseline's own offset, and it stays.
///
/// The block preparation, the layout of the smoothing parameters and the baseline search all
/// ask here, so that they agree on whether the time block has any.
pub(crate) fn log_time_rides_the_location(
    constant_scale: bool,
    protected_timewiggle_cols: usize,
    time_ncols: usize,
) -> bool {
    constant_scale && protected_timewiggle_cols == 0 && time_ncols > 0
}

/// Whether this fit is the reduced, fully PARAMETRIC constant-scale AFT regime,
/// in which the location and scale carry no genuine smoothing — only (at most)
/// full-rank parametric shrinkage ridges (`nullspace_dim == 0`, e.g. the
/// linear-term `LinearTermRidge` gam places on a non-intercept covariate such as
/// `age` in `Surv(time,event) ~ age`) — and so must be fit as a plain
/// few-parameter AFT MLE (loglogistic / lognormal), exactly like
/// `survreg`/`lifelines` (issue #736/#735/#721).
///
/// The conditions are:
///   * the time block has no smoothing parameter (`k_time == 0`);
///   * there is no link-wiggle and no monotone time-wiggle;
///   * every threshold and every log-σ penalty is a full-rank parametric ridge
///     (`nullspace_dim == 0`) — NEVER a wiggliness/smoothing penalty, whose
///     structural null space (the unpenalized polynomial/affine subspace) is
///     always nonzero.
///
/// In this regime those parametric ridges are dropped from BOTH the inner
/// prepared model and the outer ρ layout (mirroring how the reduced time block
/// drops its projected-to-zero penalties): the affine time-warp plus the
/// location intercept already identify the location/scale, the ridge has no
/// smoothing parameter worth a vacuous outer ρ coordinate (its default λ would
/// merely bias the parametric coefficient away from the `survreg`/`lifelines`
/// MLE), so the fit becomes an unpenalized direct parametric-AFT Newton MLE
/// (`fit_parametric_aft_direct_mle`) with zero outer coordinates — converging in
/// milliseconds instead of stalling the coupled exact-joint REML optimizer on a
/// flat, vacuous ρ surface.
///
/// Certification is conservative: if either block's `nullspace_dims` metadata is
/// absent or length-mismatched (so a null space cannot be certified zero) the
/// regime is NOT recognized and the fit stays on the full coupled path. A
/// genuinely flexible fit (smooth mean `~ s(z)`, smooth scale
/// `noise_formula = s(...)`, a link-wiggle, an active timewiggle, or a varying
/// scale) carries a wiggliness penalty with `nullspace_dim > 0` or a surviving
/// time ρ, so it never matches here.
pub(crate) fn survival_reduced_parametric_aft_regime(
    k_time: usize,
    protected_timewiggle_cols: usize,
    threshold_nullspace_dims: &[usize],
    threshold_npenalties: usize,
    log_sigma_nullspace_dims: &[usize],
    log_sigma_npenalties: usize,
    has_linkwiggle: bool,
) -> bool {
    if has_linkwiggle || protected_timewiggle_cols > 0 || k_time != 0 {
        return false;
    }
    block_penalties_all_parametric_ridges(threshold_nullspace_dims, threshold_npenalties)
        && block_penalties_all_parametric_ridges(log_sigma_nullspace_dims, log_sigma_npenalties)
}

/// True iff a block's `npenalties` penalties are all full-rank parametric ridges
/// — every certified structural null-space dimension is zero. A block with no
/// penalties trivially passes. When the `nullspace_dims` metadata is absent or
/// length-mismatched the null space cannot be certified, so this conservatively
/// returns `false` (treat as potentially smoothing).
pub(crate) fn block_penalties_all_parametric_ridges(
    nullspace_dims: &[usize],
    npenalties: usize,
) -> bool {
    if npenalties == 0 {
        return true;
    }
    nullspace_dims.len() == npenalties && nullspace_dims.iter().all(|&d| d == 0)
}

/// The time block of a model whose `log t` rides the location ([`log_time_rides_the_location`]):
/// `h ≡ 0`, with no coefficient, penalty or constraint, for `n` rows and `p` raw columns. The
/// event Jacobian then has `log g = −log σ − log t`, and its `−log σ` identifies the scale.
pub(crate) fn log_time_location_block(n: usize, p: usize) -> TimeBlockPrepared {
    TimeBlockPrepared {
        design_entry: Array2::<f64>::zeros((n, 0)),
        design_exit: Array2::<f64>::zeros((n, 0)),
        design_derivative_exit: Array2::<f64>::zeros((n, 0)),
        coefficient_lower_bounds: None,
        linear_constraints: None,
        penalties: Vec::new(),
        nullspace_dims: Vec::new(),
        initial_beta: Some(Array1::<f64>::zeros(0)),
        transform: TimeIdentifiabilityTransform {
            gauge: Gauge::from_block_transforms(&[Array2::<f64>::zeros((p, 0))]),
        },
        offset_entry: Array1::zeros(n),
        offset_exit: Array1::zeros(n),
        derivative_offset_exit: Array1::zeros(n),
    }
}

pub(crate) fn prepare_identified_time_block(
    input: &TimeBlockInput,
    derivative_guard: f64,
    monotone_time_wiggle_ncols: usize,
) -> Result<TimeBlockPrepared, String> {
    let p = input.design_exit.ncols();
    // Materialize to dense at the location-scale boundary — the hot path
    // uses dense matrix operations (scale_dense_rows, weighted_crossprod_dense_with_parallelism).
    let design_entry = input.design_entry.to_dense();
    let design_exit = input.design_exit.to_dense();
    let design_derivative_exit = input.design_derivative_exit.to_dense();

    let penalties = input.penalties.clone();
    let coefficient_lower_bounds = structural_time_coefficient_lower_bounds_with_monotone_time_wiggle(
        &input.design_entry,
        &input.design_exit,
        &input.design_derivative_exit,
        &input.derivative_offset_exit,
        derivative_guard,
        monotone_time_wiggle_ncols,
    )?
    .ok_or_else(|| {
        "structural time block requires derivative offsets to encode the derivative guard and a non-negative derivative basis"
            .to_string()
    })?;
    // The coordinate cone is this block's whole constraint set, declared once.
    // Every training row's derivative guard `D_i β + o_i ≥ guard` already holds
    // on it. The I-spline derivative design is non-negative entrywise (the
    // builder zeroes round-off negatives and refuses the rest). Every column
    // that carries it is bounded `β_k ≥ 0` above, and the offsets encode the
    // guard, so on the cone `D_i β + o_i ≥ o_i ≥ guard`. Declaring those `n`
    // rows as well wrote the same set with `p + n` rows (gam#3037). Where one
    // bound (`o_i = guard` under the default linear baseline), the cone rows on
    // `supp(D_i)` bound with it, so the active normals were dependent and LICQ
    // failed at that vertex, and the constrained Laplace normalizer priced all
    // `p + n` rows.
    let linear_constraints = lower_bound_constraints(&coefficient_lower_bounds);
    let initial_beta = match (linear_constraints.as_ref(), input.initial_beta.as_ref()) {
        (Some(constraints), Some(beta0)) => {
            let mut clipped = beta0.clone();
            for (value, &lower) in clipped.iter_mut().zip(coefficient_lower_bounds.iter()) {
                if lower.is_finite() && *value < lower {
                    *value = lower;
                }
            }
            if validate_linear_constraints("time initial beta", &clipped, constraints).is_ok() {
                Some(clipped)
            } else {
                Some(project_onto_linear_constraints(
                    p,
                    constraints,
                    Some(beta0),
                )?)
            }
        }
        (_, Some(beta0)) => Some(beta0.clone()),
        _ => None,
    };

    Ok(TimeBlockPrepared {
        design_entry,
        design_exit,
        design_derivative_exit,
        coefficient_lower_bounds: Some(coefficient_lower_bounds),
        linear_constraints,
        penalties,
        nullspace_dims: input.nullspace_dims.clone(),
        initial_beta,
        transform: TimeIdentifiabilityTransform {
            gauge: Gauge::identity(&[p]),
        },
        offset_entry: input.offset_entry.clone(),
        offset_exit: input.offset_exit.clone(),
        derivative_offset_exit: input.derivative_offset_exit.clone(),
    })
}
