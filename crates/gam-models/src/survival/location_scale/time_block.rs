use super::*;
use gam_problem::gauge::Gauge;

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
    // A column is a monotone I-spline shape, bounded `β ≥ 0`, if it varies in value over the observed
    // entries and exits or has a positive derivative at a training row. Only the level column does
    // neither, and its coefficient may have any sign.
    //
    // Each clause binds columns that the other misses. An I-spline whose derivative support lies beyond
    // the largest training exit has a derivative of about 0 at every row and still varies in value, which
    // is why `ispline_columns_varying_on` kept it (#2332). A `log t` centred at its anchor can have an
    // exit value of 0 and an active derivative.
    //
    // Nonzero derivatives of at most `DERIVATIVE_TOL` are only counted, to explain a missing bound.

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
        // The derivative of a monotone I-spline is an M-spline, so it must be finite and not negative at
        // every training row. A positive entry is the second clause of the rule above.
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
        // No column has a shape to bound. Two cases come here:
        //
        // * Without a time basis the baseline and the time wiggle carry all of time. The wiggle's tail
        //   columns are exactly zero in this design, so there is nothing to bound.
        // * A time basis that was meant to span the exits came out with derivatives of at most
        //   `DERIVATIVE_TOL`, which points at a fault in how it was built.
        //
        // Only the second leaves nonzero entries, so only the second is logged.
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

/// The start nearest to `beta0` (or to the origin) that lies inside `{x : A x ≥ b}`.
///
/// Every row keeps a small margin, so that a solve from this start begins with an empty active
/// set and clears the feasibility gate of the solver. An equality `cᵀx = d` is the opposing pair
/// `cᵀx ≥ d`, `−cᵀx ≥ −d`; such a pair stays tight. The derivative guard has one row per
/// observation, and rows of tied times are nearly parallel, which the solver's own rank
/// reduction handles (#1108).
///
/// A `beta0` of another length is refused: it once reached the arithmetic below and ended the
/// process (#374).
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

    gam_solve::active_set::project_point_strictly_into_feasible_cone(&beta0_vec, constraints)
        .ok_or_else(|| {
            SurvivalLocationScaleError::ConstraintViolation {
                reason: format!(
                    "no start lies inside the {} monotonicity constraints of the time block",
                    constraints.a.nrows()
                ),
            }
            .into()
        })
}

/// The round-off that this family's feasibility checks after an update allow, for a quantity of size
/// `scale`.
///
/// `check_linear_feasibility` and `project_onto_linear_constraints` certify β to
/// [`MONOTONE_CONE_FEASIBILITY_GATE_TOL`]. A tighter check here would refuse an iterate that they accept
/// (#1569, #2722), so the relative allowance [`CONSTRAINT_NONNEGATIVITY_REL_TOL`]`·scale` never falls
/// below that gate.
///
/// `scale` is the size of the constraint row, or of the coefficient itself for the cone `β ≥ 0`. It
/// counts as at least 1.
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
        // The link wiggle's check allows the same (#2722).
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

/// Whether nothing in the model is smoothed, so that it is the parametric AFT of `survreg` and
/// `lifelines` and is fitted as one (#721, #735, #736).
///
/// That needs a time block without smoothing parameters, no link wiggle, no time wiggle, and only
/// full-rank ridges (`nullspace_dim == 0`) on the location and on log σ, such as the `LinearTermRidge`
/// of a linear covariate. A smoothing penalty always leaves a null space, so a smooth never matches.
///
/// These ridges are then dropped from the prepared model and from the layout of ρ. Location and scale
/// are identified without them, and their default λ would only pull the coefficients away from the
/// maximum of the likelihood, while an outer search over their ρ stalls on a flat surface. With no ρ
/// left, `fit_parametric_aft_direct_mle` does the whole fit by Newton steps.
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

/// Whether each of a block's penalties is certified to have no null space. A block without penalties
/// passes. `nullspace_dims` that are missing or do not match the penalties certify nothing, so the
/// block counts as smoothed.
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
    // Dense from here on: the family keeps the time designs as dense matrices.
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
    // The cone is the block's whole constraint set. On it every row's derivative guard
    // `D_i β + o_i ≥ guard` holds already: `D_i ≥ 0` entrywise (the builder zeroes round-off below 0 and
    // refuses the rest), every column that carries it has `β_k ≥ 0`, and `o_i ≥ guard`. With those rows
    // declared as well, the active normals were dependent wherever a guard row bound, and the
    // constrained Laplace normalizer priced all `p + n` rows (#3037).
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
