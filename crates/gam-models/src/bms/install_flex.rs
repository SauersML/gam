use super::family::{
    append_deviation_function_penalty, require_probit_marginal_slope_link,
    resolve_deviation_operator_orders,
};
use super::*;
use gam_identifiability::residual::directions_beyond_anchors;

/// Outcome of [`install_bms_flex_block_on_total_jacobian`].
///
/// * `Reparameterised` — the candidate was reparameterised in place onto the
///   directions the anchor union does not reproduce. Kept/dropped direction
///   counts are emitted via the `[BMS cross-block identifiability]` log;
///   callers only need to know which branch they're in to decide whether to
///   keep the prepared block.
/// * `FullyAliased` — every direction of the candidate is reproducible by the
///   anchor union. The candidate is left in its pre-call state (the
///   reparameterisation is never applied) so the caller can safely discard it.
#[derive(Debug)]
pub enum FlexCompileOutcome {
    Reparameterised,
    FullyAliased { reason: String },
}

/// Structured warning surfaced by the BMS family when a candidate flex
/// block is fully aliased by its anchor union and gets dropped.
#[derive(Clone, Debug)]
pub struct CrossBlockIdentifiabilityWarning {
    pub candidate_label: &'static str,
    pub anchor_summary: String,
    pub reason: String,
}

impl CrossBlockIdentifiabilityWarning {
    /// The advisory of a fit that is smaller than the requested one.
    pub(crate) fn advisory(&self) -> String {
        format!(
            "the {} block was dropped from the fit, because {} already reproduce it: {}",
            self.candidate_label, self.anchor_summary, self.reason
        )
    }
}

/// Rebuild a reparameterised candidate block's design, penalties and seed.
fn rebuild_reparameterised_block(
    candidate: &mut DeviationPrepared,
    candidate_cfg: &DeviationBlockConfig,
    new_design: Array2<f64>,
) -> Result<usize, String> {
    let new_p = new_design.ncols();
    candidate.block.design =
        DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(new_design));
    candidate.block.penalties.clear();
    candidate.block.nullspace_dims.clear();
    let penalty_orders = resolve_deviation_operator_orders(candidate_cfg)?;
    for order in penalty_orders {
        append_deviation_function_penalty(&mut candidate.block, &candidate.runtime, order)?;
    }
    if candidate_cfg.double_penalty {
        append_deviation_function_penalty(&mut candidate.block, &candidate.runtime, 0)?;
    }
    candidate.block.initial_beta = Some(Array1::zeros(new_p));
    Ok(new_p)
}

/// Enforce identifiability of a flex block on the model's own information
/// geometry: its total η-Jacobian at a calibrated pilot (gam#3320).
///
/// The BMS row predictor is `η_i = s·[a_i + b_i·z_i + b_i·h(z_i) + w(a_i + b_i·z_i)]`
/// with the intercept `a_i` solved from the calibration
/// `E_u[Φ(s·(a_i + b_i·(u + h(u)) + w(a_i + b_i·u)))] = Φ(q_i)` over the latent
/// measure. A flex coefficient therefore moves η twice: directly at the row's
/// own argument, and through `a_i`, which averages the same basis over the
/// whole latent measure. The Fisher information of the likelihood is
/// `JᵀWJ` with `J` this total Jacobian (`BmsCalibratedPilot`), so a basis
/// direction is unidentified exactly when its total Jacobian column is in the
/// W-span of the anchors' total Jacobian columns — not when its raw values at
/// the training rows are. A ramp flat over every training row but live over
/// the latent measure has a nonzero total column and is kept.
///
/// The kept directions `V` are installed as a plain reparameterisation of the
/// runtime (no anchor correction `M`): the BMS row kernels evaluate the basis
/// inside the calibration integral at latent nodes, where no anchor row exists,
/// so a basis carrying a per-row anchor subtraction would not be the function
/// the objective evaluates. Identifiability of the kept directions against the
/// anchors is the rank statement of the residual, not a subtraction. The survival
/// marginal-slope rows read the basis the same way; that family passes the
/// basis at the pilot's own arguments as the Jacobian.
///
/// * `candidate_jacobian` — `∂η/∂β_candidate` at the training rows (n × p).
/// * `anchor_jacobians` — the same for every anchor block.
/// * `fisher_row_metric` — the Bernoulli-probit Fisher weight at the pilot η.
/// * `design_argument` — the argument the block's training design is
///   evaluated at (z for the score warp, the pre-scale link argument for the
///   link deviation).
pub(crate) fn install_bms_flex_block_on_total_jacobian(
    candidate: &mut DeviationPrepared,
    candidate_cfg: &DeviationBlockConfig,
    candidate_jacobian: &Array2<f64>,
    anchor_jacobians: &[Array2<f64>],
    fisher_row_metric: &Array1<f64>,
    design_argument: &Array1<f64>,
) -> Result<FlexCompileOutcome, String> {
    let p_candidate = candidate.runtime.basis_dim();
    if p_candidate == 0 {
        return Ok(FlexCompileOutcome::Reparameterised);
    }
    if candidate_jacobian.ncols() != p_candidate {
        return Err(format!(
            "cross-block identifiability: candidate Jacobian has {} columns, runtime basis has {p_candidate}",
            candidate_jacobian.ncols(),
        ));
    }
    let rows = candidate_jacobian.nrows();
    let views: Vec<ArrayView2<'_, f64>> =
        anchor_jacobians.iter().map(|block| block.view()).collect();
    let anchors = if views.is_empty() {
        Array2::zeros((rows, 0))
    } else {
        ndarray::concatenate(ndarray::Axis(1), &views)
            .map_err(|error| format!("cross-block identifiability: anchor Jacobians: {error}"))?
    };
    let directions = directions_beyond_anchors(&anchors, candidate_jacobian, fisher_row_metric)?;
    if directions.ncols() == 0 {
        return Ok(FlexCompileOutcome::FullyAliased {
            reason: format!(
                "the flex basis has zero directions remaining: the {} anchor columns reproduce \
                 its whole η-Jacobian ({p_candidate} columns) at the {rows} training rows. Drop \
                 the flex block or the anchor term that reproduces its argument; the number of \
                 knots does not change this",
                anchors.ncols(),
            ),
        });
    }
    candidate.runtime.select_directions(&directions)?;
    let new_design = candidate.runtime.design(design_argument)?;
    let new_p = rebuild_reparameterised_block(candidate, candidate_cfg, new_design)?;
    log::debug!(
        "[BMS cross-block identifiability] flex block reparameterised on its total η-Jacobian: \
         kept {new_p}/{p_candidate} directions (anchor cols={}, training rows={rows})",
        anchors.ncols(),
    );
    Ok(FlexCompileOutcome::Reparameterised)
}

pub(crate) fn project_monotone_feasible_beta(
    runtime: &DeviationRuntime,
    current: &Array1<f64>,
    proposed: &Array1<f64>,
    label: &str,
) -> Result<Array1<f64>, String> {
    if current.len() != runtime.basis_dim() {
        return Err(format!(
            "{label} monotone projection current length mismatch: current={}, expected={}",
            current.len(),
            runtime.basis_dim()
        ));
    }
    if proposed.len() != runtime.basis_dim() {
        return Err(format!(
            "{label} monotone projection length mismatch: proposed={}, expected={}",
            proposed.len(),
            runtime.basis_dim()
        ));
    }
    for (idx, value) in current.iter().enumerate() {
        if !value.is_finite() {
            return Err(format!("{label} current coefficient {idx} is non-finite"));
        }
    }
    for (idx, value) in proposed.iter().enumerate() {
        if !value.is_finite() {
            return Err(format!("{label} coefficient {idx} is non-finite"));
        }
    }
    runtime.monotonicity_feasible(current, &format!("{label} current beta"))?;
    if runtime
        .monotonicity_feasible(proposed, &format!("{label} proposed beta"))
        .is_ok()
    {
        return Ok(proposed.clone());
    }

    let constraints = runtime.structural_monotonicity_constraints();
    let alpha = max_linear_constraint_segment_alpha(current, proposed, &constraints, label)?;
    let direction = proposed - current;
    let candidate = current + &direction.mapv(|value| value * alpha);
    validate_monotone_structural_feasible(runtime, &candidate, &format!("{label} projected beta"))?;
    Ok(candidate)
}

pub(crate) fn validate_monotone_structural_feasible(
    runtime: &DeviationRuntime,
    beta: &Array1<f64>,
    label: &str,
) -> Result<(), String> {
    let constraints = runtime.structural_monotonicity_constraints();
    if beta.len() != constraints.a.ncols() {
        return Err(format!(
            "{label} structural monotonicity length mismatch: beta={}, expected={}",
            beta.len(),
            constraints.a.ncols()
        ));
    }
    if beta.iter().any(|value| !value.is_finite()) {
        let bad = beta
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
            .map(|(idx, value)| format!("{label} coefficient {idx} is non-finite ({value})"))
            .unwrap_or_else(|| format!("{label} coefficient is non-finite"));
        return Err(bad);
    }
    // The carrier's own feasibility verdict: the largest scaled violation
    // `(b − a·β)/‖a‖`, feasible at or below the QP's primal feasibility contract.
    let (violation, worst_row) = gam_solve::pirls::ConstraintSet::from(constraints)
        .max_scaled_violation(beta.view())
        .map_err(|error| format!("{label} structural monotonicity: {error}"))?;
    if violation > gam_solve::pirls::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL {
        let row = worst_row.map_or_else(|| "none".to_string(), |row| row.to_string());
        return Err(format!(
            "{label} violates structural monotonicity row {row}: scaled violation={violation:.3e}; \
             deviation monotonicity must be enforced by analytic linear constraints, not post-update projection"
        ));
    }
    runtime.monotonicity_feasible(beta, label)
}

pub(crate) fn max_linear_constraint_segment_alpha(
    current: &Array1<f64>,
    proposed: &Array1<f64>,
    constraints: &LinearInequalityConstraints,
    label: &str,
) -> Result<f64, String> {
    if current.len() != proposed.len() || current.len() != constraints.a.ncols() {
        return Err(format!(
            "{label} linear-constraint segment dimension mismatch: current={}, proposed={}, constraints={}",
            current.len(),
            proposed.len(),
            constraints.a.ncols()
        ));
    }
    if constraints.a.nrows() != constraints.b.len() {
        return Err(format!(
            "{label} linear-constraint segment row mismatch: A rows={}, b len={}",
            constraints.a.nrows(),
            constraints.b.len()
        ));
    }
    let direction = proposed - current;
    let mut alpha = 1.0_f64;
    for row in 0..constraints.a.nrows() {
        let a_row = constraints.a.row(row);
        let slack = a_row.dot(current) - constraints.b[row];
        let drift = a_row.dot(&direction);
        let row_norm = a_row.dot(&a_row).sqrt();
        // Decide the row only if it CAN be decided (gam#2721). `NaN` fails the
        // scaled-slack violation test and fails `drift < 0.0`, so a non-finite
        // iterate or segment would pass the violation check and then
        // contribute nothing to the minimum — this cap would return the
        // maximal `alpha = 1.0`, "take the whole segment", for a segment that
        // is not a segment. The predicate is the one the constraint carrier
        // itself uses, so the two cannot drift apart.
        if !gam_problem::feasibility_quantities_are_finite(&[slack, drift, row_norm]) {
            return Err(format!(
                "{label} linear-constraint segment row {row} cannot be decided: \
                 slack={slack:.3e}, drift={drift:.3e}; every comparison in the \
                 fraction-to-boundary rule is false for NaN, so skipping the row \
                 would report the whole segment feasible (gam#2721)"
            ));
        }
        // The carrier's feasibility metric, row by row: violated when the scaled
        // slack `slack/‖a‖` is below `−PRIMAL_FEASIBILITY_TOL`. A zero row with a
        // positive bound has a negative slack and is refused, as the metric does.
        if slack < -gam_solve::pirls::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL * row_norm {
            return Err(format!(
                "{label} current beta violates structural monotonicity row {row}: slack={slack:.3e}"
            ));
        }
        if drift < 0.0 {
            alpha = alpha.min((slack / -drift).clamp(0.0, 1.0));
        }
    }
    Ok(alpha.clamp(0.0, 1.0))
}

pub(super) fn validate_spec(
    data: ArrayView2<'_, f64>,
    spec: &BernoulliMarginalSlopeTermSpec,
) -> Result<(), String> {
    let n = data.nrows();
    if spec.y.len() != n
        || spec.weights.len() != n
        || spec.z.len() != n
        || spec.marginal_offset.len() != n
        || spec.slope_offset.len() != n
    {
        return Err(format!(
            "bernoulli-marginal-slope row mismatch: data={}, y={}, weights={}, z={}, marginal_offset={}, slope_offset={}",
            n,
            spec.y.len(),
            spec.weights.len(),
            spec.z.len(),
            spec.marginal_offset.len(),
            spec.slope_offset.len()
        ));
    }
    // Exact membership: a response within some distance of 0 or 1 is still not
    // an outcome, and the likelihood would read the value it carries.
    if spec.y.iter().any(|&yi| !(yi == 0.0 || yi == 1.0)) {
        return Err("bernoulli-marginal-slope requires binary y in {0,1}".to_string());
    }
    if spec.weights.iter().any(|&w| !w.is_finite() || w < 0.0) {
        return Err("bernoulli-marginal-slope requires finite non-negative weights".to_string());
    }
    if spec.z.iter().any(|&zi| !zi.is_finite()) {
        return Err("bernoulli-marginal-slope requires finite z values".to_string());
    }
    if spec.marginal_offset.iter().any(|&value| !value.is_finite()) {
        return Err("bernoulli-marginal-slope requires finite marginal offsets".to_string());
    }
    if spec.slope_offset.iter().any(|&value| !value.is_finite()) {
        return Err("bernoulli-marginal-slope requires finite slope offsets".to_string());
    }
    if let Some(jac) = spec.score_influence_jacobian.as_ref() {
        // #461: the absorbed Stage-1 influence Jacobian J = ∂z/∂θ₁ must be an
        // n×p₁ matrix of finite entries co-indexed with the training rows.
        if jac.nrows() != n {
            return Err(format!(
                "bernoulli-marginal-slope score_influence_jacobian has {} rows, expected {n}",
                jac.nrows()
            ));
        }
        if jac.iter().any(|&value| !value.is_finite()) {
            return Err(
                "bernoulli-marginal-slope score_influence_jacobian must be finite".to_string(),
            );
        }
    }
    require_probit_marginal_slope_link(&spec.base_link, "bernoulli-marginal-slope")?;
    spec.frailty.validate_for_marginal_slope()?;
    match &spec.frailty {
        FrailtySpec::None => {}
        FrailtySpec::GaussianShift { .. } => {}
        FrailtySpec::HazardMultiplier { .. } => {
            return Err(
                "bernoulli-marginal-slope does not support FrailtySpec::HazardMultiplier"
                    .to_string(),
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod segment_alpha_2721_tests {
    use super::max_linear_constraint_segment_alpha;
    use gam_problem::LinearInequalityConstraints;
    use ndarray::{Array1, array};

    fn unit_box() -> LinearInequalityConstraints {
        LinearInequalityConstraints::new(array![[1.0_f64, 0.0], [0.0, 1.0]], Array1::zeros(2))
            .expect("unit box")
    }

    /// gam#2721 on the fourth copy of the fraction-to-boundary rule: a segment
    /// that is not a number must be refused, not capped at the maximal
    /// `alpha = 1.0`.
    ///
    /// The positive control comes first, so a green cannot come from the
    /// fixture never reaching the rule: a finite BINDING segment must still be
    /// evaluated and clipped, at its exact ratio.
    #[test]
    fn a_segment_that_is_not_a_number_is_refused_not_capped_at_one() {
        let constraints = unit_box();
        let current = array![1.0_f64, 1.0];

        let clipped = max_linear_constraint_segment_alpha(
            &current,
            &array![-1.0_f64, 1.0],
            &constraints,
            "control",
        )
        .expect("a finite binding segment must be evaluated");
        assert!(
            (clipped - 0.5).abs() < 1e-15,
            "positive control: expected the exact ratio 0.5, got {clipped}"
        );

        // The defect: `drift < 0.0` is false for NaN, so the row contributed
        // nothing to the minimum and this returned Ok(1.0) — "take the whole
        // segment" — for a segment that is not a segment.
        let refusal = max_linear_constraint_segment_alpha(
            &current,
            &array![f64::NAN, f64::NAN],
            &constraints,
            "witness",
        )
        .expect_err("a non-finite segment must be refused");
        assert!(
            refusal.contains("cannot be decided") && refusal.contains("witness"),
            "the refusal must name the condition and the segment, got: {refusal}"
        );
    }
}
