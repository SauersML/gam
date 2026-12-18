//! The joint-Hessian workspace of the composed frames and the ψ workspace of every single-slope
//! frame. Every derivative in them is one call of [`RowComposition`] under the row measure of the
//! workspace's options.

use super::*;
use gam_problem::{DenseMatrixHyperOperator, HyperOperator};

pub(crate) struct SurvivalMarginalSlopePsiWorkspace {
    family: SurvivalMarginalSlopeFamily,
    block_states: Vec<ParameterBlockState>,
    hyper_layout: crate::custom_family::CustomFamilyHyperLayout,
    options: BlockwiseFitOptions,
}

/// The joint terms at one coefficient state from one pass over the rows, and the state their
/// derivatives are taken at.
pub(crate) struct SurvivalMarginalSlopeExactNewtonJointHessianWorkspace {
    family: SurvivalMarginalSlopeFamily,
    block_states: Vec<ParameterBlockState>,
    joint: JointTerms,
    options: BlockwiseFitOptions,
}

impl SurvivalMarginalSlopeExactNewtonJointHessianWorkspace {
    pub(crate) fn new(
        family: SurvivalMarginalSlopeFamily,
        block_states: Vec<ParameterBlockState>,
        options: BlockwiseFitOptions,
    ) -> Result<Self, String> {
        let joint = family.row_composition(&block_states)?.joint(&options)?;
        Ok(Self {
            family,
            block_states,
            joint,
            options,
        })
    }
}

impl ExactNewtonJointHessianWorkspace for SurvivalMarginalSlopeExactNewtonJointHessianWorkspace {
    fn joint_log_likelihood_evaluation(&self) -> Result<Option<f64>, String> {
        Ok(Some(self.joint.0))
    }

    fn joint_gradient_evaluation(
        &self,
    ) -> Result<Option<ExactNewtonJointGradientEvaluation>, String> {
        Ok(Some(ExactNewtonJointGradientEvaluation {
            log_likelihood: self.joint.0,
            gradient: self.joint.1.clone(),
        }))
    }

    fn hessian_dense(&self) -> Result<Option<Array2<f64>>, String> {
        Ok(Some(self.joint.2.clone()))
    }

    fn hessian_matvec_available(&self) -> bool {
        true
    }

    fn hessian_matvec(&self, v: &Array1<f64>) -> Result<Option<Array1<f64>>, String> {
        Ok(Some(self.joint.2.dot(v)))
    }

    fn hessian_matvec_into(&self, v: &Array1<f64>, out: &mut Array1<f64>) -> Result<bool, String> {
        ndarray::linalg::general_mat_vec_mul(1.0, &self.joint.2, v, 0.0, out);
        Ok(true)
    }

    fn hessian_diagonal(&self) -> Result<Option<Array1<f64>>, String> {
        Ok(Some(self.joint.2.diag().to_owned()))
    }

    fn directional_derivative(
        &self,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let terms = self
            .family
            .row_composition(&self.block_states)?
            .axis_terms(JointAxis::Coefficients(d_beta_flat), &self.options)?;
        Ok(terms.map(|(_, _, hessian)| hessian))
    }

    fn directional_derivative_operators(
        &self,
        d_beta_flats: &[Array1<f64>],
    ) -> Result<Vec<Option<Arc<dyn HyperOperator>>>, String> {
        let axes: Vec<_> = d_beta_flats.iter().map(JointAxis::Coefficients).collect();
        let composition = self.family.row_composition(&self.block_states)?;
        let Some(terms) = composition.terms(&axes, &self.options)? else {
            return Ok(vec![None; axes.len()]);
        };
        let operator = |(_, _, matrix): JointTerms| -> Option<Arc<dyn HyperOperator>> {
            Some(Arc::new(DenseMatrixHyperOperator { matrix }))
        };
        Ok(terms.into_iter().map(operator).collect())
    }

    fn directional_derivative_all_axes(&self) -> Result<Option<Vec<Array2<f64>>>, String> {
        self.family
            .row_composition(&self.block_states)?
            .sweep(&[], &self.options)
    }

    fn second_directional_derivative(
        &self,
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let axes = [d_beta_u_flat, d_beta_v_flat].map(JointAxis::Coefficients);
        let terms = self
            .family
            .row_composition(&self.block_states)?
            .pair_terms(axes, &self.options)?;
        Ok(terms.map(|(_, _, hessian)| hessian))
    }

    fn projected_second_correction_traces(
        &self,
        factor: &Array2<f64>,
        second_modes: &Array2<f64>,
        directions: &Array2<f64>,
        pairs: &[(usize, usize)],
    ) -> Result<Option<Array1<f64>>, String> {
        self.family
            .row_composition(&self.block_states)?
            .second_correction_traces(factor, second_modes, directions, pairs, &self.options)
            .map(Some)
    }
}

impl SurvivalMarginalSlopePsiWorkspace {
    pub(crate) fn new(
        family: SurvivalMarginalSlopeFamily,
        block_states: Vec<ParameterBlockState>,
        hyper_layout: crate::custom_family::CustomFamilyHyperLayout,
        options: BlockwiseFitOptions,
    ) -> Result<Self, String> {
        family.family_hyper.validate_layout(&hyper_layout)?;
        Ok(Self {
            family,
            block_states,
            hyper_layout,
            options,
        })
    }

    fn composition(&self) -> Result<RowComposition<'_>, String> {
        self.family.row_composition(&self.block_states)
    }

    /// The axis of ψ coordinate `psi_index`, or `None` for the log frailty scale, which moves the
    /// row program itself.
    fn axis(&self, psi_index: usize) -> Result<Option<JointAxis<'_>>, String> {
        let role = self.family.family_hyper_role(&self.hyper_layout, psi_index)?;
        Ok(match role {
            None => Some(PsiAxis::Design {
                blocks: self.hyper_layout.design_derivative_blocks(),
                index: psi_index,
            }),
            Some(SurvivalMarginalSlopeFamilyHyperAxis::Baseline(axis)) => {
                Some(PsiAxis::BaselineChart(axis))
            }
            Some(SurvivalMarginalSlopeFamilyHyperAxis::LogSigma) => None,
        }
        .map(JointAxis::Psi))
    }

    /// The axis of `psi_index` for a derivative the log frailty scale does not have.
    fn composed_axis(&self, psi_index: usize) -> Result<JointAxis<'_>, String> {
        self.axis(psi_index)?.ok_or_else(|| {
            format!(
                "survival marginal-slope ψ coordinate {psi_index} is the log frailty scale, which \
                 has no derivative mixed with another ψ coordinate and no third information \
                 derivative"
            )
        })
    }

    /// `∂_ψ` of the joint Hessian's derivative along every coefficient axis.
    pub(crate) fn hessian_drifts(&self, psi_index: usize) -> Result<Option<Vec<Array2<f64>>>, String> {
        if let Some(axis) = self.axis(psi_index)? {
            return self.composition()?.sweep(&[axis], &self.options);
        }
        unit_vectors(block_slices(&self.family, &self.block_states).total)
            .map(|direction| {
                self.family
                    .sigma_joint_hessian_drift(&self.block_states, &direction, &self.options)
            })
            .collect::<Result<Vec<_>, _>>()
            .map(Some)
    }

    /// `∂_ψ` of the joint Hessian's derivative along the coefficient direction `d_beta_flat`.
    pub(crate) fn hessian_drift(
        &self,
        psi_index: usize,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let Some(axis) = self.axis(psi_index)? else {
            return self
                .family
                .sigma_joint_hessian_drift(&self.block_states, d_beta_flat, &self.options)
                .map(Some);
        };
        let terms = self
            .composition()?
            .pair_terms([axis, JointAxis::Coefficients(d_beta_flat)], &self.options)?;
        Ok(terms.map(|(_, _, hessian)| hessian))
    }

    /// `⟨W, ∂_ψ H²⟩`, or `⟨W, ∂_ψ H³[v]⟩` along a coefficient direction `v`.
    fn contracted_trace_hessian_psi_along(
        &self,
        psi_index: usize,
        weight: &Array2<f64>,
        direction: Option<&Array1<f64>>,
    ) -> Result<Option<Array2<f64>>, String> {
        match self
            .family
            .family_hyper_role(&self.hyper_layout, psi_index)?
        {
            Some(SurvivalMarginalSlopeFamilyHyperAxis::Baseline(axis)) => self
                .family
                .baseline_contracted_trace_hessian_psi_with_options(
                    &self.block_states,
                    axis,
                    weight,
                    direction,
                    &self.options,
                ),
            None => self
                .family
                .design_contracted_trace_hessian_psi_with_options(
                    &self.block_states,
                    self.hyper_layout.design_derivative_blocks(),
                    psi_index,
                    weight,
                    direction,
                    &self.options,
                ),
            Some(SurvivalMarginalSlopeFamilyHyperAxis::LogSigma) => Ok(None),
        }
    }
}

fn first_order_psi_terms((objective_psi, score_psi, hessian_psi): JointTerms) -> ExactNewtonJointPsiTerms {
    ExactNewtonJointPsiTerms {
        objective_psi,
        score_psi,
        hessian_psi,
        hessian_psi_operator: None,
    }
}

impl ExactNewtonJointPsiWorkspace for SurvivalMarginalSlopePsiWorkspace {
    fn first_order_terms(
        &self,
        psi_index: usize,
    ) -> Result<Option<ExactNewtonJointPsiTerms>, String> {
        let terms = match self.axis(psi_index)? {
            Some(axis) => self.composition()?.axis_terms(axis, &self.options)?,
            None => Some(self.family.sigma_joint_terms(&self.block_states, false, &self.options)?),
        };
        Ok(terms.map(first_order_psi_terms))
    }

    fn first_order_terms_all(&self) -> Result<Option<Vec<ExactNewtonJointPsiTerms>>, String> {
        let axes: Option<Vec<_>> = (0..self.hyper_layout.len())
            .map(|psi_index| self.axis(psi_index))
            .collect::<Result<_, _>>()?;
        let Some(axes) = axes else {
            return Ok(None);
        };
        if axes.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let terms = self.composition()?.terms(&axes, &self.options)?;
        Ok(terms.map(|terms| terms.into_iter().map(first_order_psi_terms).collect()))
    }

    fn second_order_terms(
        &self,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<Option<ExactNewtonJointPsiSecondOrderTerms>, String> {
        let terms = match (self.axis(psi_i)?, self.axis(psi_j)?) {
            (None, None) => {
                Some(self.family.sigma_joint_terms(&self.block_states, true, &self.options)?)
            }
            _ => self.composition()?.pair_terms(
                [self.composed_axis(psi_i)?, self.composed_axis(psi_j)?],
                &self.options,
            )?,
        };
        Ok(terms.map(|(objective_psi_psi, score_psi_psi, hessian_psi_psi)| {
            ExactNewtonJointPsiSecondOrderTerms {
                objective_psi_psi,
                score_psi_psi,
                hessian_psi_psi,
                hessian_psi_psi_operator: None,
            }
        }))
    }

    fn hessian_directional_derivatives_all_beta_axes(
        &self,
        psi_index: usize,
        total: usize,
    ) -> Result<Option<Vec<gam_problem::DriftDerivResult>>, String> {
        let drifts = self.hessian_drifts(psi_index)?;
        if let Some(drifts) = drifts.as_ref().filter(|drifts| drifts.len() != total) {
            return Err(format!(
                "survival marginal-slope ψ Hessian sweep has {} coefficient axes, asked for {total}",
                drifts.len()
            ));
        }
        Ok(drifts.map(|drifts| {
            drifts
                .into_iter()
                .map(gam_problem::DriftDerivResult::Dense)
                .collect()
        }))
    }

    fn hessian_directional_derivative(
        &self,
        psi_index: usize,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<gam_problem::DriftDerivResult>, String> {
        let drift = self.hessian_drift(psi_index, d_beta_flat)?;
        Ok(drift.map(gam_problem::DriftDerivResult::Dense))
    }

    fn hessian_second_directional_derivative_all_beta_axes(
        &self,
        psi_index: usize,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        let axes = [self.composed_axis(psi_index)?, JointAxis::Coefficients(d_beta_flat)];
        self.composition()?.sweep(&axes, &self.options)
    }

    fn contracted_trace_hessian_psi_axes(&self) -> Result<Vec<usize>, String> {
        let mut served = Vec::new();
        for psi_index in 0..self.hyper_layout.len() {
            let available = match self
                .family
                .family_hyper_role(&self.hyper_layout, psi_index)?
            {
                Some(SurvivalMarginalSlopeFamilyHyperAxis::Baseline(_)) => self
                    .family
                    .baseline_contracted_trace_hessian_psi_available(&self.block_states)?,
                None => self.family.design_contracted_trace_hessian_psi_available(
                    &self.block_states,
                    self.hyper_layout.design_derivative_blocks(),
                    psi_index,
                )?,
                Some(SurvivalMarginalSlopeFamilyHyperAxis::LogSigma) => false,
            };
            if available {
                served.push(psi_index);
            }
        }
        Ok(served)
    }

    fn contracted_trace_hessian_psi(
        &self,
        psi_index: usize,
        weight: &Array2<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.contracted_trace_hessian_psi_along(psi_index, weight, None)
    }

    fn contracted_trace_hessian_psi_directional(
        &self,
        psi_index: usize,
        weight: &Array2<f64>,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.contracted_trace_hessian_psi_along(psi_index, weight, Some(d_beta_flat))
    }

    fn contracted_trace_hessian_psi_pair(
        &self,
        psi_i: usize,
        psi_j: usize,
        weight: &Array2<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let axis_i = self.family.family_hyper_role(&self.hyper_layout, psi_i)?;
        let axis_j = self.family.family_hyper_role(&self.hyper_layout, psi_j)?;
        match (axis_i, axis_j) {
            (
                Some(SurvivalMarginalSlopeFamilyHyperAxis::Baseline(axis)),
                Some(SurvivalMarginalSlopeFamilyHyperAxis::Baseline(other_axis)),
            ) => self
                .family
                .baseline_contracted_trace_hessian_psi_pair_with_options(
                    &self.block_states,
                    axis,
                    other_axis,
                    weight,
                    &self.options,
                ),
            (None, None) => self
                .family
                .design_contracted_trace_hessian_psi_pair_with_options(
                    &self.block_states,
                    self.hyper_layout.design_derivative_blocks(),
                    psi_i,
                    psi_j,
                    weight,
                    &self.options,
                ),
            _ => Ok(None),
        }
    }

    fn second_order_hessian_directional_derivative_all_beta_axes(
        &self,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        let axes = [self.composed_axis(psi_i)?, self.composed_axis(psi_j)?];
        self.composition()?.sweep(&axes, &self.options)
    }
}
