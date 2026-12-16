//! `CustomFamily` implementations for the latent-survival and latent-binary
//! families.
//!
//! Carved out of `survival.rs` under #2601 only because that file reached the
//! repository's 10,000-line ceiling and no build in the workspace could run.
//! The two `impl` blocks moved here verbatim; they are a natural unit (the
//! solver-facing trait surface of the two latent families) and they reference
//! the module's private machinery through `use super::*`, exactly as they did
//! when they were lexically inside it.

use super::*;

impl crate::custom_family::JeffreysArming for LatentSurvivalFamily {
    fn with_jeffreys_armed(
        &self,
        evidence: Option<&gam_problem::jeffreys_arming::JeffreysArmingEvidence>,
    ) -> Self {
        Self {
            jeffreys_armed: evidence.is_some(),
            ..self.clone()
        }
    }
}

/// The latent-survival Jeffreys information is the observed joint Hessian (trait
/// default), so its third information derivative is `{D³H[u, v, e_a]}` (#2677).
impl crate::custom_family::JeffreysThirdInformationDerivative for LatentSurvivalFamily {
    fn third_directional_all_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        if specs.len() != block_states.len() {
            return Err(format!(
                "third_directional_all_axes: {} parameter-block specs for {} block states",
                specs.len(),
                block_states.len()
            ));
        }
        self.exact_newton_joint_hessian_third_directional_derivative_all_axes_dense(
            block_states,
            d_beta_u_flat,
            d_beta_v_flat,
        )
        .map(Some)
    }

    /// The rows `vec(sym(Uᵀ D³H[u, v, e_a] U))` from each row's fifth-order primary lifts,
    /// without the `p` dense axis matrices (#2992).
    fn third_directional_rotated_all_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
        basis: ndarray::ArrayView2<'_, f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        if specs.len() != block_states.len() {
            return Err(format!(
                "third_directional_rotated_all_axes: {} parameter-block specs for {} block states",
                specs.len(),
                block_states.len()
            ));
        }
        self.third_directional_rotated_axis_rows(block_states, d_beta_u_flat, d_beta_v_flat, basis)
            .map(Some)
    }
}

impl CustomFamily for LatentSurvivalFamily {
    // The self-limiting Jeffreys/Firth curvature bounds a direction the data do
    // not, but it is armed only when the unarmed fit proves it is needed (#979).
    fn joint_jeffreys_term_required(&self) -> bool {
        self.jeffreys_armed
    }

    fn jeffreys_third_information_derivative(
        &self,
    ) -> Option<&dyn crate::custom_family::JeffreysThirdInformationDerivative> {
        Some(self)
    }

    /// The latent-survival Jeffreys term, its drift base and its gate read the first
    /// information derivative as rotated rows formed in one row pass (#2992).
    fn jeffreys_rotated_first_derivative(
        &self,
    ) -> Option<&dyn crate::custom_family::JeffreysRotatedFirstDerivative> {
        Some(self)
    }

    /// Every direction's rotated second information rows from one row pass that builds each row
    /// once, in place of the trait default's `p` row passes per direction (#2992).
    fn joint_jeffreys_information_second_directional_rotated_all_axes_each_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        directions: &[Array1<f64>],
        basis: ndarray::ArrayView2<'_, f64>,
        consume: &mut dyn FnMut(usize, Array2<f64>) -> Result<(), String>,
    ) -> Result<bool, String> {
        if specs.len() != block_states.len() {
            return Err(format!(
                "joint_jeffreys_information_second_directional_rotated_all_axes_each_with_specs: {} \
                 parameter-block specs for {} block states",
                specs.len(),
                block_states.len()
            ));
        }
        let all_rows = self.second_directional_rotated_axis_rows_each(block_states, directions, basis)?;
        for (index, rows) in all_rows.into_iter().enumerate() {
            consume(index, rows)?;
        }
        Ok(true)
    }

    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        true
    }

    fn has_explicit_joint_hessian(&self) -> bool {
        true
    }

    /// Route the pre-fit identifiability audit CHANNEL-AWARE across the latent
    /// survival blocks. The time-transform baseline `q(a)`, the frailty mean
    /// `μ = Xβ`, and the learnable log-σ scale are three STRUCTURALLY DISTINCT
    /// outputs — block-diagonal entries of the true joint Jacobian
    /// `blkdiag(X_time, X_mean, X_logσ)`, full rank `Σ p_b`. The blocks are
    /// hand-built (no `jacobian_callback`), so without this the flat single-
    /// channel audit runs.
    ///
    /// That flat audit is fatal for a learnable scale: the `log_sigma` block's
    /// design is a single structural constant-of-ones column (`eta = design·β`
    /// broadcasts the scalar log-σ to every row — see `build_log_sigma_blockspec`).
    /// The flat RRQR sees that constant as a repeated shared basis and mistakes
    /// it for a cross-block ALIAS with the `mean` intercept, then — because the
    /// log-σ block carries the lowest gauge priority — attributes the drop to
    /// `log_sigma[0]` and demotes it below the rank tolerance. That both FREEZES
    /// the frailty scale at its seed (the only handle on σ is deleted) and leaves
    /// the reduced spec width one short of the family's raw joint Hessian, so the
    /// outer LAML logdet aborts with `joint exact-newton Hessian validation …:
    /// got (p+1)×(p+1), expected p×p`. The mean intercept and log-σ are NOT
    /// aliased: they parameterise the frailty MEAN and VARIANCE respectively and
    /// are jointly identified; the collinearity is an artefact of auditing a
    /// nonlinear scale channel as if it were a linear predictor. Placing each
    /// block on its own output channel makes the audit see the genuine
    /// block-diagonal structure. Mirrors
    /// `SurvivalLocationScaleFamily::output_channel_assignment`.
    fn output_channel_assignment(&self, specs: &[ParameterBlockSpec]) -> Option<Vec<usize>> {
        Some(
            specs
                .iter()
                .map(|spec| match spec.name.as_str() {
                    "time_transform" => 0,
                    "mean" => 1,
                    "log_sigma" => 2,
                    _ => 0,
                })
                .collect(),
        )
    }

    /// Engage the inner self-vanishing Levenberg–Marquardt μ on a full-rank but
    /// indefinite / ill-conditioned penalized joint Hessian, mirroring the
    /// sibling `SurvivalMarginalSlopeFamily`. Interval-censored rows contribute
    /// `ℓ = log[S(L) − S(R)]`, the log of a DIFFERENCE of two survival kernels:
    /// unlike the log-concave exact-event / right-censored contributions, its
    /// per-row Hessian is legitimately INDEFINITE away from the optimum, so the
    /// coupled exact-joint penalized Hessian on the constrained (monotone-cone)
    /// time block can be full-rank (`nullity == 0`) yet indefinite or severely
    /// ill-conditioned at the cold-start seed. The constrained-QP path already
    /// REFLECTS negative-curvature modes to `|λ|` (a convex modified-Newton
    /// model), but with this gate OFF it adds NO diagonal floor on a full-rank
    /// ill-conditioned reflected model, so the trust-region Newton oscillates on
    /// the near-singular mode and stalls out the inner budget before any KKT
    /// snapshot is taken ("exited the joint Newton path before convergence — no
    /// math snapshot"). Arming the gate adds the SAME self-vanishing μ
    /// (∝ the projected KKT residual `‖∇ℓ − Sβ + ∇Φ‖` → 0 at the fixed point) the
    /// marginal-slope survival inner relies on, so the step is a well-damped
    /// modified-Newton descent that converges, while the converged β̂ is the
    /// EXACT unconditioned optimum (μ → 0 there) — zero REML/LAML bias, exact
    /// gradient unchanged.
    fn levenberg_on_ill_conditioning(&self) -> bool {
        true
    }

    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        self.evaluate_blocks(block_states)
    }

    /// The scalar the joint-Newton accept test evaluates at the TRIAL β.
    ///
    /// # This must be the same function as the gradient hook's, not a second
    /// implementation of it (#2714)
    ///
    /// The trust ratio's numerator is `old_objective − trial_objective`, and the
    /// two ends are produced by different hooks: `old_objective` is built from
    /// `current_log_likelihood`, which `load_joint_gradient_evaluation` reads off
    /// [`Self::exact_newton_joint_gradient_evaluation`], while `trial_objective`
    /// is built from here. Writing `b(β)` for the gap between them, and noting
    /// that the base point does not move across a backtracking ladder,
    ///
    /// ```text
    /// actual_reduction = −[ℓ(β+δ) − ℓ(β)] − b(β) + (penalty terms),
    /// ```
    ///
    /// so `b` is a CONSTANT of the ladder: shrinking the radius shrinks the
    /// bracket and leaves `b` alone, and `actual_reduction → −b` instead of
    /// `→ 0`. Below the radius where the true reduction falls under `|b|` the
    /// sign of `b` decides every attempt outright — `b > 0` refuses all of them,
    /// which is the `rejects[model,likelihood,objective,feasibility] = [0,0,2,0]`
    /// partition at trust radius `1e-12` this family was filed on.
    ///
    /// So it evaluates the row expression of the gradient hook
    /// ([`LatentRowFamily::row_value`]) and sums it through the same deterministic
    /// reduction: the two scalars are bit-identical and `b ≡ 0`. The value backend
    /// builds the gradient hook's kernel bundle and evaluates one term list instead
    /// of `K + K(K+1)/2` normalised moments.
    fn log_likelihood_only(&self, block_states: &[ParameterBlockState]) -> Result<f64, String> {
        self.summed_log_likelihood(block_states)
    }

    fn block_linear_constraints(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        block_spec: &ParameterBlockSpec,
    ) -> Result<Option<ConstraintSet>, String> {
        assert!(!block_spec.name.is_empty());
        // Constraints are requested per block, so the index must address a
        // block that actually carries state.
        if block_idx >= block_states.len() {
            return Err(format!(
                "block_linear_constraints: block {block_idx} ({}) is outside the {} \
                 parameter blocks carrying state",
                block_spec.name,
                block_states.len()
            ));
        }
        if block_idx == Self::BLOCK_TIME {
            Ok(self
                .time_derivative_guard_rows
                .as_ref()
                .map(|rows| ConstraintSet::Dense(rows.constraints.clone())))
        } else {
            Ok(None)
        }
    }

    /// A chart axis moves the guard's offsets `o_D`, and with them the bounds alone.
    fn block_linear_constraint_psi_derivative(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        block_index: usize,
        psi_index: usize,
    ) -> Result<Option<ConstraintSet>, String> {
        let (geometry, axis) = self.baseline_theta_family_axis(hyper_layout, psi_index)?;
        latent_time_guard_motion(
            self.time_derivative_guard_rows.as_ref(),
            block_states,
            specs,
            block_index == Self::BLOCK_TIME,
            geometry.derivative_offset_exit_theta.column(axis),
        )
    }

    fn block_linear_constraint_psi_second_derivative(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        block_index: usize,
        psi_index_i: usize,
        psi_index_j: usize,
    ) -> Result<Option<ConstraintSet>, String> {
        let (geometry, axis_i) = self.baseline_theta_family_axis(hyper_layout, psi_index_i)?;
        let (_, axis_j) = self.baseline_theta_family_axis(hyper_layout, psi_index_j)?;
        latent_time_guard_motion(
            self.time_derivative_guard_rows.as_ref(),
            block_states,
            specs,
            block_index == Self::BLOCK_TIME,
            geometry
                .derivative_offset_exit_theta_theta
                .slice(s![.., axis_i, axis_j]),
        )
    }

    fn exact_newton_joint_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        self.evaluate_exact_newton_joint_dense(block_states)
            .map(|(_, _, hessian)| Some(hessian))
    }

    fn exact_newton_joint_hessian_workspace(
        &self,
        block_states: &[ParameterBlockState],
        block_specs: &[ParameterBlockSpec],
    ) -> Result<Option<Arc<dyn ExactNewtonJointHessianWorkspace>>, String> {
        // States and specs are parallel per-block arrays; a length mismatch
        // means the caller assembled an inconsistent parameter partition.
        if block_specs.len() != block_states.len() {
            return Err(format!(
                "exact_newton_joint_hessian_workspace: {} parameter-block specs for {} \
                 block states",
                block_specs.len(),
                block_states.len()
            ));
        }
        Ok(Some(Arc::new(LatentSurvivalHessianWorkspace::new(
            self.clone(),
            block_states.to_vec(),
        ))))
    }

    fn exact_newton_joint_gradient_evaluation(
        &self,
        block_states: &[ParameterBlockState],
        block_specs: &[ParameterBlockSpec],
    ) -> Result<Option<ExactNewtonJointGradientEvaluation>, String> {
        // Same parallel-array precondition as the workspace hook above.
        if block_specs.len() != block_states.len() {
            return Err(format!(
                "exact_newton_joint_gradient_evaluation: {} parameter-block specs for {} \
                 block states",
                block_specs.len(),
                block_states.len()
            ));
        }
        self.evaluate_exact_newton_joint_gradient_dense(block_states)
            .map(|(log_likelihood, gradient)| {
                Some(ExactNewtonJointGradientEvaluation {
                    log_likelihood,
                    gradient,
                })
            })
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.exact_newton_joint_hessian_directional_derivative_dense(block_states, d_beta_flat)
            .map(Some)
    }

    fn exact_newton_joint_hessiansecond_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.exact_newton_joint_hessian_second_directional_derivative_dense(
            block_states,
            d_beta_u_flat,
            d_beta_v_flat,
        )
        .map(Some)
    }

    /// All `p` axes of `exact_newton_joint_hessian_directional_derivative` from
    /// one build of the row lifts (#2714). The trait default sweeps that hook
    /// once per axis, and every sweep step is a full row pass.
    fn joint_jeffreys_information_directional_derivative_all_axes_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        // Same parallel-array precondition as the workspace hooks above.
        if specs.len() != block_states.len() {
            return Err(format!(
                "joint_jeffreys_information_directional_derivative_all_axes_with_specs: {} \
                 parameter-block specs for {} block states",
                specs.len(),
                block_states.len()
            ));
        }
        self.exact_newton_joint_hessian_directional_derivative_all_axes_dense(block_states)
            .map(Some)
    }

    /// One-pass Jeffreys completion (#2714). The latent-survival Jeffreys
    /// information is the observed joint Hessian (trait default), so the
    /// contracted second derivative is `∇²_β tr(W · H(β))`, the object the
    /// pairwise `H''[e_a, e_b]` fallback assembles in `p(p+1)/2` full-data
    /// passes. Gated exactly as that fallback's delegate is.
    fn joint_jeffreys_information_contracted_trace_hessian_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        weight: &Array2<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        if !self.outer_default_trustworthy_for_joint_hessian(specs)
            && !self.joint_hessian_is_structurally_coupled(block_states)?
        {
            return Ok(None);
        }
        self.jeffreys_information_contracted_trace_hessian_dense(block_states, weight)
            .map(Some)
    }

    fn joint_jeffreys_information_contracted_trace_hessian_available(&self) -> bool {
        true
    }

    /// Fixed-β first-order terms of a baseline-chart hyper axis (#2714).
    fn exact_newton_joint_psi_terms(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        psi_index: usize,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiTerms>, String> {
        if specs.len() != block_states.len() {
            return Err(format!(
                "exact_newton_joint_psi_terms: {} parameter-block specs for {} block states",
                specs.len(),
                block_states.len()
            ));
        }
        let (rows, axis) = self.baseline_theta_family_axis(hyper_layout, psi_index)?;
        self.baseline_theta_psi_terms_dense(block_states, &rows, axis)
            .map(Some)
    }

    /// `D_β H_θ[u]` of a baseline-chart hyper axis (#2714).
    fn exact_newton_joint_psihessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        psi_index: usize,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        if specs.len() != block_states.len() {
            return Err(format!(
                "exact_newton_joint_psihessian_directional_derivative: {} parameter-block specs for {} block states",
                specs.len(),
                block_states.len()
            ));
        }
        let (rows, axis) = self.baseline_theta_family_axis(hyper_layout, psi_index)?;
        self.baseline_theta_hessian_directional_derivative_dense(
            block_states,
            &rows,
            axis,
            d_beta_flat,
        )
        .map(Some)
    }

    /// Fixed-β second-order terms of a pair of baseline-chart hyper axes (#2677).
    fn exact_newton_joint_psisecond_order_terms(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        psi_index_i: usize,
        psi_index_j: usize,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiSecondOrderTerms>, String> {
        if specs.len() != block_states.len() {
            return Err(format!(
                "exact_newton_joint_psisecond_order_terms: {} parameter-block specs for {} block states",
                specs.len(),
                block_states.len()
            ));
        }
        let (rows, axis_i) = self.baseline_theta_family_axis(hyper_layout, psi_index_i)?;
        let (_, axis_j) = self.baseline_theta_family_axis(hyper_layout, psi_index_j)?;
        self.baseline_theta_psisecond_order_terms_dense(block_states, &rows, axis_i, axis_j)
            .map(Some)
    }

    /// `{D_β ∂²_{ψ_iψ_j}H[e_a]}` over every coefficient axis (#4510): the
    /// coefficient motion of [`Self::exact_newton_joint_psisecond_order_terms`]'s
    /// information derivative. An armed Jeffreys curvature over the chart axes
    /// differentiates the term it prices, so the pair that supplies `∂²_{ψψ}H` also
    /// supplies that matrix's β-derivative; a chart whose pairs are exact has no
    /// axis on which this is unavailable.
    fn exact_newton_joint_psisecond_order_hessian_directional_derivative_all_beta_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        if specs.len() != block_states.len() {
            return Err(format!(
                "exact_newton_joint_psisecond_order_hessian_directional_derivative_all_beta_axes: {} parameter-block specs for {} block states",
                specs.len(),
                block_states.len()
            ));
        }
        let (rows, axis_i) = self.baseline_theta_family_axis(hyper_layout, psi_i)?;
        let (_, axis_j) = self.baseline_theta_family_axis(hyper_layout, psi_j)?;
        self.baseline_theta_psisecond_order_hessian_axes_dense(block_states, &rows, axis_i, axis_j)
            .map(Some)
    }

    /// `{∂_ψ D²_βH[v, e_a]}` over every coefficient axis (#4510): the mixed third
    /// information derivative the ψ-moving Jeffreys completion reads, on the same
    /// chart axis whose first-order terms
    /// [`Self::exact_newton_joint_psi_terms`] serves.
    fn exact_newton_joint_psihessian_second_directional_derivative_all_beta_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        psi_index: usize,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        if specs.len() != block_states.len() {
            return Err(format!(
                "exact_newton_joint_psihessian_second_directional_derivative_all_beta_axes: {} parameter-block specs for {} block states",
                specs.len(),
                block_states.len()
            ));
        }
        let (rows, axis) = self.baseline_theta_family_axis(hyper_layout, psi_index)?;
        self.baseline_theta_psihessian_second_directional_axes_dense(
            block_states,
            &rows,
            axis,
            d_beta_flat,
        )
        .map(Some)
    }

    fn requires_joint_outer_hyper_path(&self) -> bool {
        true
    }
}

impl crate::custom_family::JeffreysArming for LatentBinaryFamily {
    fn with_jeffreys_armed(
        &self,
        evidence: Option<&gam_problem::jeffreys_arming::JeffreysArmingEvidence>,
    ) -> Self {
        Self {
            jeffreys_armed: evidence.is_some(),
            ..self.clone()
        }
    }
}

/// The latent-binary Jeffreys information is the observed joint Hessian (trait
/// default), so its third information derivative is `{D³H[u, v, e_a]}` (#2677).
impl crate::custom_family::JeffreysThirdInformationDerivative for LatentBinaryFamily {
    fn third_directional_all_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        if specs.len() != block_states.len() {
            return Err(format!(
                "third_directional_all_axes: {} parameter-block specs for {} block states",
                specs.len(),
                block_states.len()
            ));
        }
        self.exact_newton_joint_hessian_third_directional_derivative_all_axes_dense(
            block_states,
            d_beta_u_flat,
            d_beta_v_flat,
        )
        .map(Some)
    }
}

impl CustomFamily for LatentBinaryFamily {
    // Latent binary fits have a separation regime. The self-limiting
    // Jeffreys/Firth curvature bounds it there, but it is armed only when the
    // unarmed fit proves it is needed (#979).
    fn joint_jeffreys_term_required(&self) -> bool {
        self.jeffreys_armed
    }

    fn jeffreys_third_information_derivative(
        &self,
    ) -> Option<&dyn crate::custom_family::JeffreysThirdInformationDerivative> {
        Some(self)
    }

    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        true
    }

    fn has_explicit_joint_hessian(&self) -> bool {
        true
    }

    /// Same self-vanishing Levenberg–Marquardt gate as
    /// [`LatentSurvivalFamily`]: the latent-binary deployment shares the
    /// constrained (monotone-cone) coupled time block, so a full-rank but
    /// ill-conditioned penalized joint Hessian at the cold-start seed must get
    /// the self-vanishing μ floor rather than oscillating the constrained-QP
    /// trust region into a snapshot-less stall. μ → 0 at the fixed point, so the
    /// converged β̂ is exact (no REML/LAML bias).
    fn levenberg_on_ill_conditioning(&self) -> bool {
        true
    }

    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        self.evaluate_blocks(block_states)
    }

    /// Same contract as [`LatentSurvivalFamily::log_likelihood_only`] (#2714): the
    /// trial end of the trust ratio's numerator reads the row function and the
    /// summation order of its base end.
    fn log_likelihood_only(&self, block_states: &[ParameterBlockState]) -> Result<f64, String> {
        self.summed_log_likelihood(block_states)
    }

    fn block_linear_constraints(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        block_spec: &ParameterBlockSpec,
    ) -> Result<Option<ConstraintSet>, String> {
        assert!(!block_spec.name.is_empty());
        // Constraints are requested per block, so the index must address a
        // block that actually carries state.
        if block_idx >= block_states.len() {
            return Err(format!(
                "block_linear_constraints: block {block_idx} ({}) is outside the {} \
                 parameter blocks carrying state",
                block_spec.name,
                block_states.len()
            ));
        }
        if block_idx == Self::BLOCK_TIME {
            Ok(self
                .time_derivative_guard_rows
                .as_ref()
                .map(|rows| ConstraintSet::Dense(rows.constraints.clone())))
        } else {
            Ok(None)
        }
    }

    /// A chart axis moves the guard's offsets `o_D`, and with them the bounds alone.
    fn block_linear_constraint_psi_derivative(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        block_index: usize,
        psi_index: usize,
    ) -> Result<Option<ConstraintSet>, String> {
        let (geometry, axis) = self.baseline_theta_family_axis(hyper_layout, psi_index)?;
        latent_time_guard_motion(
            self.time_derivative_guard_rows.as_ref(),
            block_states,
            specs,
            block_index == Self::BLOCK_TIME,
            geometry.derivative_offset_exit_theta.column(axis),
        )
    }

    fn block_linear_constraint_psi_second_derivative(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        block_index: usize,
        psi_index_i: usize,
        psi_index_j: usize,
    ) -> Result<Option<ConstraintSet>, String> {
        let (geometry, axis_i) = self.baseline_theta_family_axis(hyper_layout, psi_index_i)?;
        let (_, axis_j) = self.baseline_theta_family_axis(hyper_layout, psi_index_j)?;
        latent_time_guard_motion(
            self.time_derivative_guard_rows.as_ref(),
            block_states,
            specs,
            block_index == Self::BLOCK_TIME,
            geometry
                .derivative_offset_exit_theta_theta
                .slice(s![.., axis_i, axis_j]),
        )
    }

    fn exact_newton_joint_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        self.evaluate_exact_newton_joint_dense(block_states)
            .map(|(_, _, hessian)| Some(hessian))
    }

    fn exact_newton_joint_hessian_workspace(
        &self,
        block_states: &[ParameterBlockState],
        block_specs: &[ParameterBlockSpec],
    ) -> Result<Option<Arc<dyn ExactNewtonJointHessianWorkspace>>, String> {
        // States and specs are parallel per-block arrays; a length mismatch
        // means the caller assembled an inconsistent parameter partition.
        if block_specs.len() != block_states.len() {
            return Err(format!(
                "exact_newton_joint_hessian_workspace: {} parameter-block specs for {} \
                 block states",
                block_specs.len(),
                block_states.len()
            ));
        }
        Ok(Some(Arc::new(LatentBinaryHessianWorkspace::new(
            self.clone(),
            block_states.to_vec(),
        ))))
    }

    fn exact_newton_joint_gradient_evaluation(
        &self,
        block_states: &[ParameterBlockState],
        block_specs: &[ParameterBlockSpec],
    ) -> Result<Option<ExactNewtonJointGradientEvaluation>, String> {
        // Same parallel-array precondition as the workspace hook above.
        if block_specs.len() != block_states.len() {
            return Err(format!(
                "exact_newton_joint_gradient_evaluation: {} parameter-block specs for {} \
                 block states",
                block_specs.len(),
                block_states.len()
            ));
        }
        self.evaluate_exact_newton_joint_gradient_dense(block_states)
            .map(|(log_likelihood, gradient)| {
                Some(ExactNewtonJointGradientEvaluation {
                    log_likelihood,
                    gradient,
                })
            })
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.exact_newton_joint_hessian_directional_derivative_dense(block_states, d_beta_flat)
            .map(Some)
    }

    fn exact_newton_joint_hessiansecond_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.exact_newton_joint_hessian_second_directional_derivative_dense(
            block_states,
            d_beta_u_flat,
            d_beta_v_flat,
        )
        .map(Some)
    }

    /// All `p` axes of `exact_newton_joint_hessian_directional_derivative` from one
    /// build of the row lifts (#2714). The latent-binary Jeffreys information is the
    /// observed joint Hessian (trait default), so its all-axes derivative is exactly
    /// this batch; the trait default sweeps the per-axis hook, one full row pass per
    /// axis.
    fn joint_jeffreys_information_directional_derivative_all_axes_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        // Same parallel-array precondition as the workspace hooks above.
        if specs.len() != block_states.len() {
            return Err(format!(
                "joint_jeffreys_information_directional_derivative_all_axes_with_specs: {} \
                 parameter-block specs for {} block states",
                specs.len(),
                block_states.len()
            ));
        }
        self.exact_newton_joint_hessian_directional_derivative_all_axes_dense(block_states)
            .map(Some)
    }

    /// Fixed-β first-order terms of a baseline-chart hyper axis (#2714).
    fn exact_newton_joint_psi_terms(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        psi_index: usize,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiTerms>, String> {
        if specs.len() != block_states.len() {
            return Err(format!(
                "exact_newton_joint_psi_terms: {} parameter-block specs for {} block states",
                specs.len(),
                block_states.len()
            ));
        }
        let (rows, axis) = self.baseline_theta_family_axis(hyper_layout, psi_index)?;
        self.baseline_theta_psi_terms_dense(block_states, &rows, axis)
            .map(Some)
    }

    /// `D_β H_θ[u]` of a baseline-chart hyper axis (#2714).
    fn exact_newton_joint_psihessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        psi_index: usize,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        if specs.len() != block_states.len() {
            return Err(format!(
                "exact_newton_joint_psihessian_directional_derivative: {} parameter-block specs for {} block states",
                specs.len(),
                block_states.len()
            ));
        }
        let (rows, axis) = self.baseline_theta_family_axis(hyper_layout, psi_index)?;
        self.baseline_theta_hessian_directional_derivative_dense(
            block_states,
            &rows,
            axis,
            d_beta_flat,
        )
        .map(Some)
    }

    /// Fixed-β second-order terms of a pair of baseline-chart hyper axes (#2677).
    fn exact_newton_joint_psisecond_order_terms(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        psi_index_i: usize,
        psi_index_j: usize,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiSecondOrderTerms>, String> {
        if specs.len() != block_states.len() {
            return Err(format!(
                "exact_newton_joint_psisecond_order_terms: {} parameter-block specs for {} block states",
                specs.len(),
                block_states.len()
            ));
        }
        let (rows, axis_i) = self.baseline_theta_family_axis(hyper_layout, psi_index_i)?;
        let (_, axis_j) = self.baseline_theta_family_axis(hyper_layout, psi_index_j)?;
        self.baseline_theta_psisecond_order_terms_dense(block_states, &rows, axis_i, axis_j)
            .map(Some)
    }

    /// `{D_β ∂²_{ψ_iψ_j}H[e_a]}` over every coefficient axis (#4510): the
    /// coefficient motion of [`Self::exact_newton_joint_psisecond_order_terms`]'s
    /// information derivative. An armed Jeffreys curvature over the chart axes
    /// differentiates the term it prices, so the pair that supplies `∂²_{ψψ}H` also
    /// supplies that matrix's β-derivative; a chart whose pairs are exact has no
    /// axis on which this is unavailable.
    fn exact_newton_joint_psisecond_order_hessian_directional_derivative_all_beta_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        if specs.len() != block_states.len() {
            return Err(format!(
                "exact_newton_joint_psisecond_order_hessian_directional_derivative_all_beta_axes: {} parameter-block specs for {} block states",
                specs.len(),
                block_states.len()
            ));
        }
        let (rows, axis_i) = self.baseline_theta_family_axis(hyper_layout, psi_i)?;
        let (_, axis_j) = self.baseline_theta_family_axis(hyper_layout, psi_j)?;
        self.baseline_theta_psisecond_order_hessian_axes_dense(block_states, &rows, axis_i, axis_j)
            .map(Some)
    }

    /// `{∂_ψ D²_βH[v, e_a]}` over every coefficient axis (#4510): the mixed third
    /// information derivative the ψ-moving Jeffreys completion reads, on the same
    /// chart axis whose first-order terms
    /// [`Self::exact_newton_joint_psi_terms`] serves.
    fn exact_newton_joint_psihessian_second_directional_derivative_all_beta_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        psi_index: usize,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        if specs.len() != block_states.len() {
            return Err(format!(
                "exact_newton_joint_psihessian_second_directional_derivative_all_beta_axes: {} parameter-block specs for {} block states",
                specs.len(),
                block_states.len()
            ));
        }
        let (rows, axis) = self.baseline_theta_family_axis(hyper_layout, psi_index)?;
        self.baseline_theta_psihessian_second_directional_axes_dense(
            block_states,
            &rows,
            axis,
            d_beta_flat,
        )
        .map(Some)
    }

    fn requires_joint_outer_hyper_path(&self) -> bool {
        true
    }
}
