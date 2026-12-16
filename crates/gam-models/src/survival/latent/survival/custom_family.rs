//! The solver-facing traits of the two latent window families.
//!
//! Both families assemble every quantity through [`LatentWindowFamily`] and
//! [`LatentRotatedJeffreys`], so one macro implements the traits for both. The traits belong to
//! other crates, which rules out a blanket `impl` over `F: LatentWindowFamily`.

use super::jeffreys_rotated::{LatentRotatedJeffreys, directions_per_pass};
use super::*;
use crate::custom_family::{
    CustomFamilyHyperLayout, JeffreysArming, JeffreysRotatedFirstDerivative,
    JeffreysThirdInformationDerivative,
};
use gam_problem::jeffreys_arming::JeffreysArmingEvidence;
use gam_problem::{ExactNewtonJointPsiSecondOrderTerms, ExactNewtonJointPsiTerms};

/// Specs and states are parallel per-block arrays: a length mismatch means the caller assembled
/// an inconsistent parameter partition.
fn require_parallel_blocks(
    hook: &str,
    specs: &[ParameterBlockSpec],
    block_states: &[ParameterBlockState],
) -> Result<(), String> {
    if specs.len() == block_states.len() {
        return Ok(());
    }
    Err(format!(
        "{hook}: {} parameter-block specs for {} block states",
        specs.len(),
        block_states.len()
    ))
}

/// Implements the solver traits for one latent window family; items after the family's name join
/// its `CustomFamily` implementation.
macro_rules! latent_window_solver_traits {
    ($family:ty; $($own:tt)*) => {
        impl JeffreysArming for $family {
            fn with_jeffreys_armed(&self, evidence: Option<&JeffreysArmingEvidence>) -> Self {
                Self {
                    jeffreys_armed: evidence.is_some(),
                    ..self.clone()
                }
            }
        }

        /// The rows `vec(sym(Uᵀ Hdot[e_a] U))` from each row's third-order primary lifts, so the
        /// `p` dense axis matrices are never formed (#2992).
        impl JeffreysRotatedFirstDerivative for $family {
            fn first_directional_rotated_all_axes(
                &self,
                block_states: &[ParameterBlockState],
                specs: &[ParameterBlockSpec],
                basis: ArrayView2<'_, f64>,
            ) -> Result<Array2<f64>, String> {
                require_parallel_blocks("first_directional_rotated_all_axes", specs, block_states)?;
                self.first_directional_rotated_axis_rows(block_states, basis)
            }
        }

        /// The Jeffreys information is the observed joint Hessian (trait default), so its third
        /// information derivative is `{D³H[u, v, e_a]}` (#2677).
        impl JeffreysThirdInformationDerivative for $family {
            fn third_directional_all_axes(
                &self,
                block_states: &[ParameterBlockState],
                specs: &[ParameterBlockSpec],
                d_beta_u_flat: &Array1<f64>,
                d_beta_v_flat: &Array1<f64>,
            ) -> Result<Option<Vec<Array2<f64>>>, String> {
                require_parallel_blocks("third_directional_all_axes", specs, block_states)?;
                self.exact_newton_joint_hessian_third_directional_derivative_all_axes_dense(
                    block_states,
                    d_beta_u_flat,
                    d_beta_v_flat,
                )
                .map(Some)
            }

            /// The rows `vec(sym(Uᵀ D³H[u, v, e_a] U))` from each row's fifth-order primary
            /// lifts, without the `p` dense axis matrices (#2992).
            fn third_directional_rotated_all_axes(
                &self,
                block_states: &[ParameterBlockState],
                specs: &[ParameterBlockSpec],
                d_beta_u_flat: &Array1<f64>,
                d_beta_v_flat: &Array1<f64>,
                basis: ArrayView2<'_, f64>,
            ) -> Result<Option<Array2<f64>>, String> {
                require_parallel_blocks("third_directional_rotated_all_axes", specs, block_states)?;
                self.third_directional_rotated_axis_rows(
                    block_states,
                    d_beta_u_flat,
                    d_beta_v_flat,
                    basis,
                )
                .map(Some)
            }
        }

        impl CustomFamily for $family {
            // The self-limiting Jeffreys/Firth curvature bounds a direction the data do not,
            // such as one of a separated binary fit, but it is armed only when the unarmed fit
            // proves it is needed (#979).
            fn joint_jeffreys_term_required(&self) -> bool {
                self.jeffreys_armed
            }

            fn jeffreys_third_information_derivative(
                &self,
            ) -> Option<&dyn JeffreysThirdInformationDerivative> {
                Some(self)
            }

            fn jeffreys_rotated_first_derivative(
                &self,
            ) -> Option<&dyn JeffreysRotatedFirstDerivative> {
                Some(self)
            }

            /// Every direction's rotated second information rows from row passes that build each
            /// row once for as many directions as are held at a time, in place of the trait
            /// default's `p` row passes per direction (#2992).
            fn joint_jeffreys_information_second_directional_rotated_all_axes_each_with_specs(
                &self,
                block_states: &[ParameterBlockState],
                specs: &[ParameterBlockSpec],
                directions: &[Array1<f64>],
                basis: ArrayView2<'_, f64>,
                consume: &mut dyn FnMut(usize, Array2<f64>) -> Result<(), String>,
            ) -> Result<bool, String> {
                require_parallel_blocks(
                    "joint_jeffreys_information_second_directional_rotated_all_axes_each_with_specs",
                    specs,
                    block_states,
                )?;
                self.second_directional_rotated_axis_rows_each(
                    block_states,
                    directions,
                    basis,
                    directions_per_pass(basis.dim()),
                    consume,
                )?;
                Ok(true)
            }

            fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
                true
            }

            fn has_explicit_joint_hessian(&self) -> bool {
                true
            }

            /// The monotone-cone time block and, on interval-censored rows, the log of a
            /// difference of survival kernels leave the penalized joint Hessian full rank yet
            /// indefinite or ill-conditioned at a cold seed, where the trust region would
            /// oscillate on the near-singular mode (#1108). The Levenberg–Marquardt floor is
            /// proportional to the projected KKT residual, so it vanishes at the fixed point and
            /// the converged β̂ is the unconditioned optimum.
            fn levenberg_on_ill_conditioning(&self) -> bool {
                true
            }

            fn evaluate(
                &self,
                block_states: &[ParameterBlockState],
            ) -> Result<FamilyEvaluation, String> {
                let (log_likelihood, gradient, hessian) =
                    self.evaluate_exact_newton_joint_dense(block_states)?;
                let slices = self.joint_slices();
                let blockworking_sets = [Some(slices.time), Some(slices.mean), slices.log_sigma]
                    .into_iter()
                    .flatten()
                    .map(|block| BlockWorkingSet::ExactNewton {
                        gradient: gradient.slice(s![block.clone()]).to_owned(),
                        hessian: SymmetricMatrix::Dense(
                            hessian.slice(s![block.clone(), block]).to_owned(),
                        ),
                    })
                    .collect();
                Ok(FamilyEvaluation {
                    log_likelihood,
                    blockworking_sets,
                })
            }

            /// The scalar the joint-Newton accept test evaluates at the trial β.
            ///
            /// It must be the same function as the one
            /// [`Self::exact_newton_joint_gradient_evaluation`] reports at the base point
            /// (#2714). A gap `b(β)` between the two is a constant of the backtracking ladder:
            ///
            /// ```text
            /// actual_reduction = −[ℓ(β+δ) − ℓ(β)] − b(β) + (penalty terms),
            /// ```
            ///
            /// so below the radius where the true reduction falls under `|b|` its sign decides
            /// every attempt. Both evaluate one row expression and sum it through one reduction,
            /// so the scalars are bit-identical and `b ≡ 0`.
            fn log_likelihood_only(
                &self,
                block_states: &[ParameterBlockState],
            ) -> Result<f64, String> {
                self.joint_log_likelihood(block_states)
            }

            fn block_linear_constraints(
                &self,
                block_states: &[ParameterBlockState],
                block_idx: usize,
                block_spec: &ParameterBlockSpec,
            ) -> Result<Option<ConstraintSet>, String> {
                if block_idx >= block_states.len() {
                    return Err(format!(
                        "block_linear_constraints: block {block_idx} ({}) is outside the {} \
                         parameter blocks carrying state",
                        block_spec.name,
                        block_states.len()
                    ));
                }
                if block_idx != Self::BLOCK_TIME {
                    return Ok(None);
                }
                Ok(self.time_linear_constraints.clone().map(ConstraintSet::Dense))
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
                specs: &[ParameterBlockSpec],
            ) -> Result<Option<Arc<dyn ExactNewtonJointHessianWorkspace>>, String> {
                require_parallel_blocks("exact_newton_joint_hessian_workspace", specs, block_states)?;
                Ok(Some(Arc::new(LatentHessianWorkspace::new(
                    self.clone(),
                    block_states.to_vec(),
                ))))
            }

            fn exact_newton_joint_gradient_evaluation(
                &self,
                block_states: &[ParameterBlockState],
                specs: &[ParameterBlockSpec],
            ) -> Result<Option<ExactNewtonJointGradientEvaluation>, String> {
                require_parallel_blocks(
                    "exact_newton_joint_gradient_evaluation",
                    specs,
                    block_states,
                )?;
                let (log_likelihood, gradient) =
                    self.evaluate_exact_newton_joint_gradient_dense(block_states)?;
                Ok(Some(ExactNewtonJointGradientEvaluation {
                    log_likelihood,
                    gradient,
                }))
            }

            fn exact_newton_joint_hessian_directional_derivative(
                &self,
                block_states: &[ParameterBlockState],
                d_beta_flat: &Array1<f64>,
            ) -> Result<Option<Array2<f64>>, String> {
                self.exact_newton_joint_hessian_directional_derivative_dense(
                    block_states,
                    d_beta_flat,
                )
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
            /// build of the row lifts (#2714). The trait default sweeps that hook once per axis,
            /// and every sweep step is a full row pass.
            fn joint_jeffreys_information_directional_derivative_all_axes_with_specs(
                &self,
                block_states: &[ParameterBlockState],
                specs: &[ParameterBlockSpec],
            ) -> Result<Option<Vec<Array2<f64>>>, String> {
                require_parallel_blocks(
                    "joint_jeffreys_information_directional_derivative_all_axes_with_specs",
                    specs,
                    block_states,
                )?;
                self.exact_newton_joint_hessian_directional_derivative_all_axes_dense(block_states)
                    .map(Some)
            }

            /// The contracted second derivative `∇²_β tr(W · H(β))` in one row pass (#2714),
            /// where the pairwise `H''[e_a, e_b]` fallback takes `p(p+1)/2`. Gated exactly as
            /// that fallback's delegate is.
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
                hyper_layout: &CustomFamilyHyperLayout,
                psi_index: usize,
            ) -> Result<Option<ExactNewtonJointPsiTerms>, String> {
                require_parallel_blocks("exact_newton_joint_psi_terms", specs, block_states)?;
                let (rows, axis) = self.baseline_theta_family_axis(hyper_layout, psi_index)?;
                self.baseline_theta_psi_terms_dense(block_states, &rows, axis)
                    .map(Some)
            }

            /// `D_β H_θ[u]` of a baseline-chart hyper axis (#2714).
            fn exact_newton_joint_psihessian_directional_derivative(
                &self,
                block_states: &[ParameterBlockState],
                specs: &[ParameterBlockSpec],
                hyper_layout: &CustomFamilyHyperLayout,
                psi_index: usize,
                d_beta_flat: &Array1<f64>,
            ) -> Result<Option<Array2<f64>>, String> {
                require_parallel_blocks(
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
                hyper_layout: &CustomFamilyHyperLayout,
                psi_index_i: usize,
                psi_index_j: usize,
            ) -> Result<Option<ExactNewtonJointPsiSecondOrderTerms>, String> {
                require_parallel_blocks(
                    "exact_newton_joint_psisecond_order_terms",
                    specs,
                    block_states,
                )?;
                let (rows, axis_i) = self.baseline_theta_family_axis(hyper_layout, psi_index_i)?;
                let (_, axis_j) = self.baseline_theta_family_axis(hyper_layout, psi_index_j)?;
                self.baseline_theta_psisecond_order_terms_dense(block_states, &rows, axis_i, axis_j)
                    .map(Some)
            }

            /// `{D_β ∂²_{ψ_iψ_j}H[e_a]}` over every coefficient axis (#4510): the coefficient
            /// motion of [`Self::exact_newton_joint_psisecond_order_terms`]'s information
            /// derivative, which an armed Jeffreys curvature over the chart axes reads.
            fn exact_newton_joint_psisecond_order_hessian_directional_derivative_all_beta_axes(
                &self,
                block_states: &[ParameterBlockState],
                specs: &[ParameterBlockSpec],
                hyper_layout: &CustomFamilyHyperLayout,
                psi_i: usize,
                psi_j: usize,
            ) -> Result<Option<Vec<Array2<f64>>>, String> {
                require_parallel_blocks(
                    "exact_newton_joint_psisecond_order_hessian_directional_derivative_all_beta_axes",
                    specs,
                    block_states,
                )?;
                let (rows, axis_i) = self.baseline_theta_family_axis(hyper_layout, psi_i)?;
                let (_, axis_j) = self.baseline_theta_family_axis(hyper_layout, psi_j)?;
                self.baseline_theta_psisecond_order_hessian_axes_dense(
                    block_states,
                    &rows,
                    axis_i,
                    axis_j,
                )
                .map(Some)
            }

            /// `{∂_ψ D²_βH[v, e_a]}` over every coefficient axis (#4510): the mixed third
            /// information derivative the ψ-moving Jeffreys completion reads, on the chart axis
            /// whose first-order terms [`Self::exact_newton_joint_psi_terms`] serves.
            fn exact_newton_joint_psihessian_second_directional_derivative_all_beta_axes(
                &self,
                block_states: &[ParameterBlockState],
                specs: &[ParameterBlockSpec],
                hyper_layout: &CustomFamilyHyperLayout,
                psi_index: usize,
                d_beta_flat: &Array1<f64>,
            ) -> Result<Option<Vec<Array2<f64>>>, String> {
                require_parallel_blocks(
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

            fn requires_joint_outer_hyper_path(&self) -> bool {
                true
            }

            $($own)*
        }
    };
}

latent_window_solver_traits! {
    LatentSurvivalFamily;

    /// The time baseline `q(a)`, the frailty mean `μ = Xβ` and the learnable log σ
    /// are three separate outputs. The log-σ design is one column of ones, which on
    /// a shared channel would read as an alias of the mean intercept and be dropped,
    /// freezing the frailty scale at its seed.
    fn output_channel_assignment(&self, specs: &[ParameterBlockSpec]) -> Option<Vec<usize>> {
        Some(
            specs
                .iter()
                .map(|spec| match spec.name.as_str() {
                    "mean" => 1,
                    "log_sigma" => 2,
                    _ => 0,
                })
                .collect(),
        )
    }
}

latent_window_solver_traits! { LatentBinaryFamily; }
