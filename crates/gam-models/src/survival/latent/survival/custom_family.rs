//! What the solver asks of the two latent families. [`LatentRowFamily`] holds what differs between them,
//! the row; most hooks are the same for both.

use super::*;
use crate::gamlss::likelihood_rows::{jeffreys_information_forms, jeffreys_information_hooks};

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

// The Jeffreys information of both families is the observed joint Hessian, with the third derivative
// that an outer gradient of its term reads (#2677).
jeffreys_information_forms!(LatentSurvivalFamily, third);
jeffreys_information_forms!(LatentBinaryFamily, third);

/// The hooks of [`CustomFamily`] both latent families answer from their rows. A macro, because a trait of
/// another crate cannot be implemented for every [`LatentRowFamily`] at once.
macro_rules! latent_family_hooks {
    () => {
        // The self-limiting Jeffreys/Firth curvature bounds a direction the data do
        // not, but it is armed only when the unarmed fit proves it is needed (#979).
        fn joint_jeffreys_term_required(&self) -> bool {
            self.jeffreys_armed
        }

        jeffreys_information_hooks!();

        fn jeffreys_third_information_derivative(
            &self,
        ) -> Option<&dyn crate::custom_family::JeffreysThirdInformationDerivative> {
            Some(self)
        }

        /// `∇²_β tr(W · H(β))` in one walk over the rows (#2714). The pairwise fallback assembles
        /// `H''[e_a, e_b]` in `p(p+1)/2` of them.
        fn joint_jeffreys_information_contracted_trace_hessian_with_specs(
            &self,
            block_states: &[ParameterBlockState],
            specs: &[ParameterBlockSpec],
            weight: &Array2<f64>,
        ) -> Result<Option<Array2<f64>>, String> {
            self.jeffreys_information(block_states, specs, 2)?.trace_curvature(weight).map(Some)
        }

        fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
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
        /// `current_log_likelihood`, which the joint solver reads off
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
        /// ([`LatentRowPoint::value`]) and adds it up in the same order: the two scalars are
        /// bit-identical and `b ≡ 0`. A row's value builds the gradient hook's kernel bundle
        /// and evaluates one term list instead of `K + K(K+1)/2` normalised moments.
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
                &guarded_by_time(
                    &self.event_target,
                    geometry.derivative_offset_exit_theta_first.column(axis),
                    geometry.offset_exit_theta_first.column(axis),
                    geometry.offset_right_theta_first.column(axis),
                ),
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
                &guarded_by_time(
                    &self.event_target,
                    geometry.derivative_offset_exit_theta_second.slice(s![.., axis_i, axis_j]),
                    geometry.offset_exit_theta_second.slice(s![.., axis_i, axis_j]),
                    geometry.offset_right_theta_second.slice(s![.., axis_i, axis_j]),
                ),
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
            require_one_spec_per_state(
                "exact_newton_joint_hessian_workspace",
                block_specs,
                block_states,
            )?;
            Ok(Some(Arc::new(LatentHessianWorkspace::new(
                self.clone(),
                block_states.to_vec(),
            ))))
        }

        fn exact_newton_joint_gradient_evaluation(
            &self,
            block_states: &[ParameterBlockState],
            block_specs: &[ParameterBlockSpec],
        ) -> Result<Option<ExactNewtonJointGradientEvaluation>, String> {
            require_one_spec_per_state(
                "exact_newton_joint_gradient_evaluation",
                block_specs,
                block_states,
            )?;
            self.evaluate_exact_newton_joint_dense(block_states)
                .map(|(log_likelihood, gradient, _)| {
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
            self.negative_log_likelihood(block_states)?.hessian_along(d_beta_flat).map(Some)
        }

        fn exact_newton_joint_hessiansecond_directional_derivative(
            &self,
            block_states: &[ParameterBlockState],
            d_beta_u_flat: &Array1<f64>,
            d_beta_v_flat: &Array1<f64>,
        ) -> Result<Option<Array2<f64>>, String> {
            self.negative_log_likelihood(block_states)?
                .hessian_along_both(d_beta_u_flat, d_beta_v_flat)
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
            require_one_spec_per_state("exact_newton_joint_psi_terms", specs, block_states)?;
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
            require_one_spec_per_state(
                "exact_newton_joint_psihessian_directional_derivative",
                specs,
                block_states,
            )?;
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
            require_one_spec_per_state(
                "exact_newton_joint_psisecond_order_terms",
                specs,
                block_states,
            )?;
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
            require_one_spec_per_state(
                "exact_newton_joint_psisecond_order_hessian_directional_derivative_all_beta_axes",
                specs,
                block_states,
            )?;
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
            require_one_spec_per_state(
                "exact_newton_joint_psihessian_second_directional_derivative_all_beta_axes",
                specs,
                block_states,
            )?;
            let (rows, axis) = self.baseline_theta_family_axis(hyper_layout, psi_index)?;
            self.baseline_theta_psihessian_second_directional_axes_dense(
                block_states,
                &rows,
                axis,
                d_beta_flat,
            )
            .map(Some)
        }
    };
}

impl CustomFamily for LatentSurvivalFamily {
    latent_family_hooks!();

    /// The time baseline `q(a)`, the frailty mean `μ = Xβ` and the learnable log σ
    /// are three separate outputs. The log-σ design is one column of ones, which on
    /// a shared channel would read as an alias of the mean intercept and be dropped,
    /// freezing the frailty scale at its seed.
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

impl CustomFamily for LatentBinaryFamily {
    latent_family_hooks!();
}
