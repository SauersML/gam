//! Feasibility and monotonicity enforcement: maximum feasible time step,
//! the time-derivative and score-warp linear constraints, and validation
//! that a candidate beta keeps the time derivative / monotonicity feasible.

use super::*;

/// Render a shared barrier-step refusal into the marginal-slope error
/// vocabulary. A width disagreement is a dimension fault; everything else is a
/// statement about the derivative guard's geometry at the current iterate.
fn map_time_barrier_step_error(error: gam_problem::ContractFeasibleStepError) -> String {
    let reason = format!("survival marginal-slope time-block step: {error}");
    match error {
        gam_problem::ContractFeasibleStepError::Dimension { .. } => {
            SurvivalMarginalSlopeError::IncompatibleDimensions { reason }.into()
        }
        _ => SurvivalMarginalSlopeError::MonotonicityViolation { reason }.into(),
    }
}

impl SurvivalMarginalSlopeFamily {
    pub(crate) fn max_feasible_time_step(
        &self,
        beta: &Array1<f64>,
        delta: &Array1<f64>,
    ) -> Result<Option<f64>, String> {
        let Some(constraints) = self.effective_time_linear_constraints()? else {
            return Ok(None);
        };
        crate::marginal_slope_shared::feasible_step_fraction(&constraints, beta, delta)
            .map(Some)
            .map_err(map_time_barrier_step_error)
    }

    pub(crate) fn effective_time_linear_constraints(
        &self,
    ) -> Result<Option<LinearInequalityConstraints>, String> {
        if let Some(constraints) = self.time_linear_constraints.as_ref() {
            return Ok(Some(constraints.clone()));
        }
        append_timewiggle_tail_nonnegative_constraints(
            time_derivative_guard_constraints(
                &self.design_derivative_exit,
                self.derivative_offset_exit.as_ref(),
                self.derivative_guard,
            )?,
            self.design_exit.ncols(),
            self.time_wiggle_ncols,
        )
    }

    pub(crate) fn score_warp_linear_constraints(
        &self,
        runtime: &DeviationRuntime,
    ) -> Result<LinearInequalityConstraints, String> {
        let scalar = runtime.structural_monotonicity_constraints();
        let basis_dim = runtime.basis_dim();
        if scalar.a.ncols() != basis_dim {
            return Err(SurvivalMarginalSlopeError::IncompatibleDimensions {
                reason: format!(
                    "survival score-warp scalar constraint width mismatch: constraints={}, basis={basis_dim}",
                    scalar.a.ncols()
                ),
            }
            .into());
        }
        let score_dim = self.score_dim();
        let rows_per_coord = scalar.a.nrows();
        let total_rows = rows_per_coord * score_dim;
        let total_cols = basis_dim * score_dim;
        let mut a = Array2::<f64>::zeros((total_rows, total_cols));
        let mut b = Array1::<f64>::zeros(total_rows);
        for coord in 0..score_dim {
            let row_start = coord * rows_per_coord;
            let col_range = score_warp_component_range(runtime, coord);
            a.slice_mut(s![row_start..row_start + rows_per_coord, col_range])
                .assign(&scalar.a);
            b.slice_mut(s![row_start..row_start + rows_per_coord])
                .assign(&scalar.b);
        }
        LinearInequalityConstraints::new(a, b)
    }

    pub(crate) fn validate_time_qd1_feasible(
        &self,
        beta: &Array1<f64>,
        label: &str,
    ) -> Result<(), String> {
        if beta.is_empty() {
            return Ok(());
        }
        if beta.len() != self.design_derivative_exit.ncols() {
            return Err(SurvivalMarginalSlopeError::IncompatibleDimensions {
                reason: format!(
                    "survival marginal-slope time-block {label} length mismatch: beta={}, derivative columns={}",
                    beta.len(),
                    self.design_derivative_exit.ncols()
                ),
            }
            .into());
        }
        let n_rows = self.derivative_offset_exit.len();
        if n_rows == 0 {
            return Ok(());
        }
        let qd_design = self.design_derivative_exit.matrixvectormultiply(beta);
        if qd_design.len() != n_rows {
            return Err(SurvivalMarginalSlopeError::IncompatibleDimensions {
                reason: format!(
                    "survival marginal-slope time-block {label} row count mismatch: design rows={} vs offset rows={n_rows}",
                    qd_design.len()
                ),
            }
            .into());
        }
        let guard = self.derivative_guard;
        // The active-set solver meets `qd1 ≥ guard` to its primal tolerance in
        // the row scaling of `time_derivative_guard_constraints`. This check
        // uses that same scaling, so the solver and the validator call the same
        // points feasible.
        let derivative_dense = self.design_derivative_exit.to_dense_cow();
        let mut worst_scaled_violation = 0.0_f64;
        let mut worst_row = 0usize;
        let mut worst_qd1 = f64::INFINITY;
        let mut worst_scale = 1.0_f64;
        for row in 0..n_rows {
            let offset = self.derivative_offset_exit[row];
            let qd1 = qd_design[row] + offset;
            if !qd1.is_finite() || !offset.is_finite() {
                return Err(SurvivalMarginalSlopeError::MonotonicityViolation {
                    reason: format!(
                        "survival marginal-slope time-block {label} produced non-finite baseline \
                         derivative at row {row}: qd1={qd1:.3e}, offset={offset:.3e}"
                    ),
                }
                .into());
            }
            // Per-row normalization identical to the constraint builder.
            let mut row_norm_sq = 0.0_f64;
            for col in 0..derivative_dense.ncols() {
                let v = derivative_dense[[row, col]];
                row_norm_sq += v * v;
            }
            let row_norm = row_norm_sq.sqrt();
            let rhs = guard - offset;
            let scale = row_norm.max(rhs.abs()).max(1.0);
            // Scaled violation = max(0, (guard - qd1) / scale); immovable rows
            // contribute no constraint (the bound is then carried by the offset
            // alone and checked at constraint-build time), so they cannot be
            // repaired by `beta` and are excluded from the scaled metric. The
            // predicate is the builder's own.
            let shortfall = guard - qd1;
            if shortfall > 0.0 && !derivative_row_is_immovable(derivative_dense.row(row)) {
                let scaled = shortfall / scale;
                if scaled > worst_scaled_violation {
                    worst_scaled_violation = scaled;
                    worst_row = row;
                    worst_qd1 = qd1;
                    worst_scale = scale;
                }
            }
        }
        // A safety factor of 4 absorbs accumulation of the solver's per-row
        // tolerance and the small projection drift in the unconstrained
        // re-evaluation of `qd1` here versus the scaled constraint residual;
        // it stays far below any value that would admit a genuine monotonicity
        // violation (which is O(1e-3..1e0) when the fit truly diverges).
        let feasibility_band = 4.0 * gam_solve::pirls::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL;
        if worst_scaled_violation > feasibility_band {
            return Err(SurvivalMarginalSlopeError::MonotonicityViolation {
                reason: format!(
                    "survival marginal-slope time-block {label} beta violates monotonicity at row {worst_row}: \
                     qd1={worst_qd1:.3e} < guard={guard:.3e} (scaled violation {worst_scaled_violation:.3e} \
                     exceeds solver feasibility band {feasibility_band:.3e}; row scale {worst_scale:.3e}); \
                     the derivative guard must be represented in time_linear_constraints, not repaired by \
                     post-update projection"
                ),
            }
            .into());
        }
        Ok(())
    }

    pub(crate) fn validate_exact_monotonicity(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<(), String> {
        if let Some(runtime) = &self.score_warp {
            let beta_h = self
                .flex_score_beta(block_states)?
                .ok_or_else(|| "missing survival score-warp coefficients".to_string())?;
            let expected = runtime.basis_dim() * self.score_dim();
            if beta_h.len() != expected {
                return Err(SurvivalMarginalSlopeError::IncompatibleDimensions {
                    reason: format!(
                        "survival score-warp beta length mismatch: got {}, expected {expected} for K={} and basis dim {}",
                        beta_h.len(),
                        self.score_dim(),
                        runtime.basis_dim()
                    ),
                }
                .into());
            }
            for coord in 0..self.score_dim() {
                let local_beta = self.score_warp_beta_for_coord(beta_h, coord)?;
                runtime.monotonicity_feasible(
                    &local_beta,
                    &format!("survival marginal-slope score-warp[z{coord}]"),
                )?;
            }
        }
        if let Some(runtime) = &self.link_dev {
            let beta_w = self
                .flex_link_beta(block_states)?
                .ok_or_else(|| "missing survival link-deviation coefficients".to_string())?;
            runtime.monotonicity_feasible(beta_w, "survival marginal-slope link deviation")?;
        }
        Ok(())
    }
}

// ── The follow-up-varying likelihood domain (gam#2765, gam#2767) ────────────
//
// The row log-density carries `log η′₁`, so the domain is
//
//     η′₁(t) = q′(t)·c(t) + q(t)·c′(t) + b′(t)ᵀz > 0   at every EVENT row,
//
// with `c = √(1 + bᵀΣb)`. A time-constant slope has `η′₁ = q′·c ≥ q′`, so the
// time block's linear guard `q′ ≥ derivative_guard > 0` implies it. With a
// follow-up-varying slope the last two terms have no sign and read the marginal
// and slope blocks, so the domain needs a joint step limit. The limit reads the
// witness the row program admits on, so the two cannot disagree.
impl SurvivalMarginalSlopeFamily {
    /// `min η′₁` over the rows whose likelihood contains `log η′₁` — the EVENT
    /// rows — at the given coefficients.
    ///
    /// `None` on the time-constant frame: there the quantity is implied by the
    /// time block's linear guard and this rule has nothing to add.
    ///
    /// The witness is read through [`rigid_row_admission_witnesses`], the same
    /// call the row evaluator's own admission uses, at primaries built by the
    /// same [`rigid_row_kernel_primaries`]. That is deliberate and load-bearing:
    /// a step limiter that computed `η′₁` its own way would be a second copy of
    /// the model, and the two copies would eventually disagree about which side
    /// of the boundary a coefficient is on.
    pub(crate) fn follow_up_domain_margin(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<f64>, String> {
        if !self.slope_is_follow_up_varying() {
            return Ok(None);
        }
        let margin = (0..self.n)
            .into_par_iter()
            .map(|row| -> Result<f64, String> {
                // A censored row's density has no `log η′₁` factor, so it
                // imposes no domain condition. Mirrors the `di != 0.0` gate in
                // `validate_rigid_row_admission` exactly.
                if self.event[row] == 0.0 {
                    return Ok(f64::INFINITY);
                }
                let inputs = rigid_row_inputs(
                    self,
                    block_states,
                    row,
                    "survival marginal-slope follow-up domain margin",
                )?;
                let primaries = rigid_row_kernel_primaries::<
                    DYNAMIC_SLOPE_PRIMARIES,
                    DynamicSlopeGeometry,
                >(self, block_states, row)?;
                let [_, _, adjusted_derivative] = rigid_row_admission_witnesses::<
                    DYNAMIC_SLOPE_PRIMARIES,
                    DynamicSlopeGeometry,
                >(&primaries, &inputs);
                // A NaN witness is not "a large margin": report it as the worst
                // possible value so a step that produces one is never taken.
                Ok(if adjusted_derivative.is_nan() {
                    f64::NEG_INFINITY
                } else {
                    adjusted_derivative
                })
            })
            .try_reduce(|| f64::INFINITY, |a, b| Ok(a.min(b)))?;
        Ok(Some(margin))
    }

    /// The largest `α ∈ [0, 1]` for which `β + α·δ` is strictly inside the
    /// follow-up-varying likelihood domain, or `None` when the rule does not
    /// apply (time-constant slope, or the whole step is already inside).
    ///
    /// There is no safety fraction: the limit and the row program evaluate the
    /// same function at the same primaries, so the row program admits the
    /// returned endpoint, and a step that lands close to the boundary is the
    /// trust region's to judge.
    ///
    /// `η′₁(α)` is smooth but not monotone, so the bracket `[feasible,
    /// infeasible]` is bisected and its FEASIBLE end returned. The bracket stops
    /// at `α·‖δ‖∞ ≲ ε·‖β‖∞`, below which `β + α·δ` is not a different point.
    pub(crate) fn max_feasible_follow_up_joint_step(
        &self,
        block_states: &[ParameterBlockState],
        delta: &Array1<f64>,
    ) -> Result<Option<f64>, String> {
        if !self.slope_is_follow_up_varying() {
            return Ok(None);
        }
        let Some(base_margin) = self.follow_up_domain_margin(block_states)? else {
            return Ok(None);
        };
        let margin_at = |alpha: f64| -> Result<f64, String> {
            let states = self.displaced_block_states(block_states, delta, alpha)?;
            Ok(self
                .follow_up_domain_margin(&states)?
                .expect("the follow-up frame is what this rule is gated on"))
        };

        if margin_at(1.0)? > 0.0 {
            return Ok(None);
        }
        if !(base_margin > 0.0) {
            // The rule has no bracket: the CURRENT iterate is already outside
            // the domain, which is a statement about how it got there and not
            // about this step. Decline rather than invent an answer — the row
            // program refuses at `β` itself and names the row.
            log::trace!(
                "[survival-marginal-slope/follow-up-domain] declining a joint step limit: the \
                 base iterate is already outside the domain (min η′₁ = {base_margin:.6e})"
            );
            return Ok(None);
        }

        let step_scale = delta.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        let beta_scale = block_states
            .iter()
            .flat_map(|state| state.beta.iter())
            .fold(0.0_f64, |acc, v| acc.max(v.abs()))
            .max(1.0);
        // Below this the displaced coefficients are not a different f64 point,
        // so no finer bracket can change which side of the boundary they sit on.
        let resolution = if step_scale > 0.0 {
            (beta_scale * f64::EPSILON) / step_scale
        } else {
            return Ok(None);
        };

        let mut feasible = 0.0_f64;
        let mut infeasible = 1.0_f64;
        while infeasible - feasible > resolution {
            let midpoint = 0.5 * (feasible + infeasible);
            if midpoint <= feasible || midpoint >= infeasible {
                break;
            }
            if margin_at(midpoint)? > 0.0 {
                feasible = midpoint;
            } else {
                infeasible = midpoint;
            }
        }
        log::trace!(
            "[survival-marginal-slope/follow-up-domain] joint step limited to α={feasible:.6e} \
             (base min η′₁ = {base_margin:.6e}, |δ|∞ = {step_scale:.6e})"
        );
        Ok(Some(feasible))
    }

    /// `(β + α·δ, η + α·Xδ)` for every block. `η = X·β + offset` is affine in
    /// `β`, so the update is exact and needs no block specs. A stale `η` would
    /// evaluate the domain at a mixture of two coefficient vectors.
    ///
    /// The follow-up-varying frame refuses every optional block at construction,
    /// so the blocks are exactly `[time, marginal, slope]`.
    pub(crate) fn displaced_block_states(
        &self,
        block_states: &[ParameterBlockState],
        delta: &Array1<f64>,
        alpha: f64,
    ) -> Result<Vec<ParameterBlockState>, String> {
        let designs: [&DesignMatrix; 3] = [
            &self.design_exit,
            &self.marginal_design,
            self.slope_layout.coefficient_design(),
        ];
        if block_states.len() != designs.len() {
            return Err(SurvivalMarginalSlopeError::IncompatibleDimensions {
                reason: format!(
                    "a follow-up-varying survival marginal-slope fit carries exactly {} \
                     coefficient blocks (time, marginal, slope); got {}",
                    designs.len(),
                    block_states.len(),
                ),
            }
            .into());
        }
        let total: usize = block_states.iter().map(|state| state.beta.len()).sum();
        if delta.len() != total {
            return Err(SurvivalMarginalSlopeError::IncompatibleDimensions {
                reason: format!(
                    "survival marginal-slope joint feasibility step has {} entries for {total} \
                     coefficients",
                    delta.len(),
                ),
            }
            .into());
        }
        let mut offset = 0usize;
        let mut out = Vec::with_capacity(block_states.len());
        for (state, design) in block_states.iter().zip(designs) {
            let width = state.beta.len();
            let block_delta = delta.slice(s![offset..offset + width]).to_owned();
            let mut moved = state.clone();
            moved.beta = &state.beta + &(&block_delta * alpha);
            let eta_step = design.matrixvectormultiply(&block_delta);
            if eta_step.len() != state.eta.len() {
                return Err(SurvivalMarginalSlopeError::IncompatibleDimensions {
                    reason: format!(
                        "survival marginal-slope joint feasibility predictor step has {} rows \
                         against a block predictor of {}",
                        eta_step.len(),
                        state.eta.len(),
                    ),
                }
                .into());
            }
            moved.eta = &state.eta + &(&eta_step * alpha);
            out.push(moved);
            offset += width;
        }
        Ok(out)
    }


    /// Bring a warm-start coefficient vector back inside the follow-up-varying
    /// likelihood domain by retreating the slope block toward its own origin.
    ///
    /// `η′₁ > 0` reads the baseline chart, which the outer search moves while
    /// the warm start carries β unchanged, so a β inside the domain at one θ can
    /// be outside at the next. The refused evaluation would give the outer line
    /// search nothing to work with. The time block's warm start is projected
    /// onto `q′ ≥ derivative_guard` for the same reason.
    ///
    /// At `β_g = 0` the slope has no rate, so `η′₁ = q′·c ≥ q′ ≥
    /// derivative_guard`: the retreat has an interior endpoint, the block's own
    /// cold start, and the bisection terminates.
    ///
    /// The retreat stops at the smallest fraction with `min η′₁ ≥
    /// derivative_guard`, not at `η′₁ > 0`: next to the boundary the gradient
    /// grows as `1/η′₁` and the curvature as `1/η′₁²`, and the inner solve
    /// refuses the seed (gam#2627). The time seed meets its guard only to the
    /// active-set tolerance, so the retreat asks for no more than the origin
    /// provides. The step limit itself keeps the domain `η′₁ > 0`.
    ///
    /// Returns the retreat fraction applied, `0.0` when the seed already met
    /// the guard and nothing is written.
    pub(crate) fn retreat_seed_into_follow_up_domain(
        &self,
        blocks: &mut [ParameterBlockSpec],
    ) -> Result<f64, String> {
        if !self.slope_is_follow_up_varying() {
            return Ok(0.0);
        }
        let states: Vec<ParameterBlockState> = blocks
            .iter()
            .map(|block| {
                let width = block.design.ncols();
                let beta = block
                    .initial_beta
                    .as_ref()
                    .filter(|seed| seed.len() == width)
                    .cloned()
                    .unwrap_or_else(|| Array1::<f64>::zeros(width));
                let eta = block.solver_design().matrixvectormultiply(&beta)
                    + block.solver_offset();
                ParameterBlockState { beta, eta }
            })
            .collect();
        let Some(margin) = self.follow_up_domain_margin(&states)? else {
            return Ok(0.0);
        };
        if margin >= self.derivative_guard {
            return Ok(0.0);
        }
        // The retreat direction: the slope block's own coefficients, pointing
        // at the origin. Every other block is held, because they are not what
        // made the domain condition non-trivial.
        let slope = 2usize;
        let total: usize = states.iter().map(|state| state.beta.len()).sum();
        let mut direction = Array1::<f64>::zeros(total);
        let start: usize = states[..slope]
            .iter()
            .map(|state| state.beta.len())
            .sum();
        let width = states[slope].beta.len();
        for column in 0..width {
            direction[start + column] = -states[slope].beta[column];
        }
        let margin_at = |fraction: f64| -> Result<f64, String> {
            let moved = self.displaced_block_states(&states, &direction, fraction)?;
            Ok(self
                .follow_up_domain_margin(&moved)?
                .expect("the follow-up frame is what this rule is gated on"))
        };
        let origin_margin = margin_at(1.0)?;
        if !(origin_margin > 0.0) {
            // The origin is interior whenever the time block's own guard holds,
            // so reaching here means the time seed is itself infeasible. That is
            // a different defect and this rule must not paper over it: leave the
            // seed alone and let the row evaluator refuse and name its row.
            log::debug!(
                "[survival-marginal-slope/follow-up-domain] the slope origin does not \
                 restore the domain (min η′₁ = {origin_margin:.6e} there, {margin:.6e} at the \
                 seed); the time block's derivative guard must be violated at this theta",
            );
            return Ok(0.0);
        }
        let target = self.derivative_guard.min(origin_margin);
        // Smallest retreat that reaches the target. `interior` is always a
        // fraction this rule has EVALUATED, never an interpolated one.
        let mut exterior = 0.0_f64;
        let mut interior = 1.0_f64;
        let seed_scale = states[slope]
            .beta
            .iter()
            .fold(0.0_f64, |acc, v| acc.max(v.abs()));
        let resolution = if seed_scale > 0.0 {
            f64::EPSILON * seed_scale.max(1.0) / seed_scale
        } else {
            return Ok(0.0);
        };
        while interior - exterior > resolution {
            let midpoint = 0.5 * (exterior + interior);
            if midpoint <= exterior || midpoint >= interior {
                break;
            }
            if margin_at(midpoint)? >= target {
                interior = midpoint;
            } else {
                exterior = midpoint;
            }
        }
        let retreated = &states[slope].beta * (1.0 - interior);
        log::debug!(
            "[survival-marginal-slope/follow-up-domain] warm-start slope seed was short of \
             the derivative guard (min η′₁ = {margin:.6e}, guard {:.6e}); retreated {:.4}% \
             toward the block origin",
            self.derivative_guard,
            100.0 * interior,
        );
        blocks[slope].initial_beta = Some(retreated);
        Ok(interior)
    }

}
