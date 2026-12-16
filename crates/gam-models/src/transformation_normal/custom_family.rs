use super::*;
use gam_problem::{ConstraintSet, KhatriRaoConeConstraints};

// ---------------------------------------------------------------------------
// CustomFamily implementation
// ---------------------------------------------------------------------------

impl TransformationNormalFamily {
    /// The ψ-derivative operator and covariate axis behind global ψ index `psi_index`, or `None`
    /// when that axis does not move this block's covariate design (gam#3171).
    ///
    /// The cone lives on block 0, so an axis owned by any other block moves no row of it. An axis
    /// that IS this block's and carries no operator is refused rather than reported as motionless:
    /// the CTN ψ route requires operator-backed derivatives, and silently returning `None` here
    /// would restore exactly the missing term this hook exists to supply.
    fn covariate_cone_axis<'a>(
        &self,
        hyper_layout: &'a CustomFamilyHyperLayout,
        block_index: usize,
        psi_index: usize,
    ) -> Result<Option<(&'a TensorKroneckerPsiOperator, usize)>, String> {
        if block_index != 0 {
            return Ok(None);
        }
        let Some((axis_block, _, deriv)) = hyper_layout.design_derivative(psi_index) else {
            return Ok(None);
        };
        if axis_block != 0 {
            return Ok(None);
        }
        Ok(Some((
            TensorKroneckerPsiOperator::of(deriv)?,
            deriv.implicit_axis,
        )))
    }

    /// The cone carrier over a covariate factor RATE: the same coupled response rows and the same
    /// `p_left` as the value, so `to_dense()` of the two agree row for row and column for column,
    /// and `ḃ = 0` because the value's cone is homogeneous (gam#3171).
    fn covariate_cone_from_factor(
        &self,
        factor: Arc<Array2<f64>>,
    ) -> Result<Option<ConstraintSet>, String> {
        let p_resp = self.p_resp();
        let cone = KhatriRaoConeConstraints::new(factor, (1..p_resp).collect(), p_resp)?;
        Ok(Some(ConstraintSet::KhatriRaoCone(cone)))
    }

    /// The cone's ψ rates constrain the coefficients of exactly `block_index`, so the state the
    /// active-set solve carries and the spec it was built from must agree on that block's width
    /// before a rate is published against it — the same check `block_linear_constraints` makes
    /// for the value (gam#3171).
    fn check_cone_block_width(
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        block_index: usize,
        what: &str,
    ) -> Result<(), String> {
        if block_states.len() != specs.len() {
            return Err(format!(
                "CTN {what}: {} parameter block state(s) against {} spec(s)",
                block_states.len(),
                specs.len(),
            ));
        }
        let (Some(state), Some(spec)) = (block_states.get(block_index), specs.get(block_index))
        else {
            return Err(format!(
                "CTN {what}: block index {block_index} out of range for {} parameter block(s)",
                specs.len(),
            ));
        };
        if state.beta.len() != spec.design.ncols() {
            return Err(format!(
                "CTN {what}: block '{}' state width {} != spec design width {}",
                spec.name,
                state.beta.len(),
                spec.design.ncols(),
            ));
        }
        Ok(())
    }
}

impl CustomFamily for TransformationNormalFamily {
    /// The direct-α chart makes `h'` affine in β, so the change-of-variables
    /// Jacobian `−log h'` is a canonical self-concordant barrier (the `−½h²`
    /// Gaussian kernel and the quadratic penalty are trivially self-concordant).
    /// The inner Newton may therefore globalize with the self-concordant damped
    /// step, which converges to the tiny-positive-`h'` interior optimum instead
    /// of the trust-region metric's `1/h'²` linear-rate crawl (gam#979).
    ///
    /// There is no fitted-endpoint normalizer: the MLT negative log-likelihood
    /// is a quadratic in `h` plus this barrier. The damped step keys its
    /// decrement on the barrier, whose `1/h'²` curvature is the term that
    /// otherwise stalls the trust-region crawl, so flagging the family
    /// self-concordant is the correct trigger for that step.
    fn inner_objective_is_self_concordant(&self) -> bool {
        true
    }

    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let row = self.row_quantities(single_block_beta(block_states)?)?;
        Ok(FamilyEvaluation {
            log_likelihood: row.log_likelihood,
            blockworking_sets: vec![BlockWorkingSet::ExactNewton {
                gradient: self.log_likelihood_gradient(&row),
                hessian: SymmetricMatrix::Dense(self.hessian(&row)),
            }],
        })
    }

    /// A β outside the likelihood's domain is `−∞`: the line search reads that
    /// as a barrier violation and backtracks.
    fn log_likelihood_only(&self, block_states: &[ParameterBlockState]) -> Result<f64, String> {
        let beta = single_block_beta(block_states)?;
        Ok(self
            .row_quantities(beta)
            .map_or(f64::NEG_INFINITY, |row| row.log_likelihood))
    }

    fn exact_newton_joint_gradient_evaluation(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<ExactNewtonJointGradientEvaluation>, String> {
        let row = self.joint_row(block_states, specs)?;
        Ok(Some(ExactNewtonJointGradientEvaluation {
            log_likelihood: row.log_likelihood,
            gradient: self.log_likelihood_gradient(&row),
        }))
    }

    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        // The Hessian depends on β through 1/h'² where h' = X_deriv · β.
        true
    }

    /// The CTN coefficient objective is `Σ_i w_i(½h_i² − ln h'_i) + ½βᵀS_λβ`. In the direct-α
    /// chart `h` and `h'` are affine in β ([`ctn_row_geometry`]), so each row adds a square and a
    /// negative logarithm of an affine map, both convex because the constructor refuses negative weights. The
    /// penalty is a positive semidefinite quadratic, and the feasible set, cut by the linear
    /// monotonicity cone and the open half-spaces `h'_i > 0`, is convex. No likelihood correction
    /// is enabled: `joint_jeffreys_term_required` is false. So every ρ has one coefficient mode,
    /// and a branch-selection continuation (#2366, #2661) has no branch to select. On the gam#4567
    /// fixture that continuation ran two refinements, for 1.5 minutes of a release fit and most of
    /// the 15 minutes a debug fit spent before its outer search began, to certify a mode the
    /// objective's convexity already made unique.
    ///
    /// [`ctn_row_geometry`]: super::chart::ctn_row_geometry
    fn inner_coefficient_objective_is_globally_convex(&self) -> bool {
        true
    }

    fn joint_jeffreys_term_required(&self) -> bool {
        // CTN models a continuous response through a monotone transformation
        // `h(Y|x) ~ N(0,1)`; there is no separation/under-identification
        // regime to bound. The Fisher information is `O(n)` on every
        // identified direction at every working point, so the conditioning
        // gate inside `joint_jeffreys_term` smooth-steps the contribution to
        // zero as soon as `λ_min ≥ 16`. The construction up to that gate is
        // not free though: each evaluation runs `p` SCOP directional
        // derivatives of the joint Hessian, called three times per inner
        // cycle (head-KKT gradient, joint Newton step RHS, post-step KKT
        // residual) and once per outer evaluation. At large scale —
        // `bench/large_scale` `rust_margslope_aniso_duchon16d_*` with
        // `p=144`, `n=20000` — that single source dominates each inner
        // cycle (~230 s/cycle observed in CI; ~5 700 cycles × 5.7 min
        // ⇒ multi-hour hang) and exhausts the 40-minute CI budget before
        // the inner solve converges. Disabling the term here keeps the
        // un-augmented inner Newton path (still consistent with the
        // outer LAML logdet, which also drops the `H_Φ` contribution
        // through the same family gate).
        false
    }

    fn max_feasible_step_size(
        &self,
        block_states: &[ParameterBlockState],
        block_index: usize,
        delta: &Array1<f64>,
    ) -> Result<Option<f64>, String> {
        if block_index != 0 {
            return Ok(None);
        }
        crate::block_layout::block_count::validate_block_count::<TransformationNormalError>(
            "TransformationNormalFamily",
            1,
            block_states.len(),
        )?;
        if delta.len() != block_states[0].beta.len() {
            return Err(TransformationNormalError::InvalidInput {
                reason: format!(
                    "CTN line-search step length {} != beta length {}",
                    delta.len(),
                    block_states[0].beta.len()
                ),
            }
            .into());
        }
        // Feasibility is owned by the factored Khatri-Rao cone returned from
        // `block_linear_constraints`. The active-set solve computes a feasible
        // delta before globalization, so a second derivative-grid scan here
        // would repeat the same cone work on every line-search attempt.
        Ok(None)
    }

    fn block_linear_constraints(
        &self,
        block_states: &[ParameterBlockState],
        block_index: usize,
        block_spec: &ParameterBlockSpec,
    ) -> Result<Option<ConstraintSet>, String> {
        assert!(!block_spec.name.is_empty());
        if block_index != 0 {
            return Ok(None);
        }
        // The cone built below constrains the coefficients of exactly this
        // block, so its width has to agree with the state the active-set solve
        // will carry, not only with the spec's design.
        let Some(state) = block_states.get(block_index) else {
            return Err(format!(
                "CTN linear constraints: block index {block_index} out of range for {} parameter block state(s)",
                block_states.len(),
            ));
        };
        if state.beta.len() != block_spec.design.ncols() {
            return Err(format!(
                "CTN linear constraints: block '{}' state width {} != spec design width {}",
                block_spec.name,
                state.beta.len(),
                block_spec.design.ncols(),
            ));
        }
        // Direct-alpha CTN is linear in the coefficient matrix A. The response
        // derivative basis is non-negative, so global monotonicity on the
        // realized covariate rows is exactly the factored cone
        //
        //     alpha_k(x_i) = psi_i^T A[k,:] >= 0,
        //     i = 1..n, k = 1..p_resp-1.
        //
        // Row zero is the unconstrained location field. Keep the cone factored:
        // materializing n*(p_resp-1) by p_resp*p_cov would turn the large-scale
        // CTN preprocessor into a multi-gigabyte dense constraint matrix.
        self.covariate_cone_from_factor(Arc::clone(&self.covariate_rows))
    }

    /// The monotonicity cone is `α_k(x_i) = ψ_iᵀA[k,:] ≥ 0` over the covariate design rows, so
    /// its rows ARE `Ψ` and its rate along a ψ axis is the same Khatri-Rao cone on
    /// `∂Ψ/∂ψ_e` — the same coupled rows, the same `p_left`, and `ḃ = 0` because the cone is
    /// homogeneous (gam#3171).
    ///
    /// `∂Ψ/∂ψ_e` is the matrix the ψ derivatives of the likelihood use.
    fn block_linear_constraint_psi_derivative(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &CustomFamilyHyperLayout,
        block_index: usize,
        psi_index: usize,
    ) -> Result<Option<ConstraintSet>, String> {
        Self::check_cone_block_width(block_states, specs, block_index, "monotonicity cone psi rate")?;
        let Some((op, axis)) =
            self.covariate_cone_axis(hyper_layout, block_index, psi_index)?
        else {
            return Ok(None);
        };
        let factor = op.covariate_first(axis).map_err(|error| {
            format!("CTN monotonicity cone psi rate: covariate first-axis rows failed: {error}")
        })?;
        self.covariate_cone_from_factor(factor)
    }

    /// The same cone on `∂²Ψ/∂ψ_e∂ψ_f`, which
    /// `TensorKroneckerPsiOperator::covariate_second` forms and which is zero for a pair of axes
    /// that move different terms (gam#3171).
    fn block_linear_constraint_psi_second_derivative(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &CustomFamilyHyperLayout,
        block_index: usize,
        psi_index_i: usize,
        psi_index_j: usize,
    ) -> Result<Option<ConstraintSet>, String> {
        Self::check_cone_block_width(
            block_states,
            specs,
            block_index,
            "monotonicity cone psi pair rate",
        )?;
        let Some((op, axis_i)) =
            self.covariate_cone_axis(hyper_layout, block_index, psi_index_i)?
        else {
            return Ok(None);
        };
        let Some((_, axis_j)) =
            self.covariate_cone_axis(hyper_layout, block_index, psi_index_j)?
        else {
            return Ok(None);
        };
        let factor = op
            .covariate_second(axis_i, axis_j)
            .map_err(|error| {
                format!("CTN monotonicity cone psi pair rate: covariate second-axis rows failed: {error}")
            })?
            .unwrap_or_else(|| Array2::zeros(self.covariate_rows.raw_dim()));
        self.covariate_cone_from_factor(Arc::new(factor))
    }

    fn exact_newton_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        block_index: usize,
        d_beta: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        if block_index != 0 {
            return Ok(None);
        }
        let row = self.row_quantities(single_block_beta(block_states)?)?;
        self.hessian_derivative(&row, d_beta).map(Some)
    }

    fn exact_newton_joint_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        let row = self.row_quantities(single_block_beta(block_states)?)?;
        Ok(Some(self.hessian(&row)))
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.exact_newton_hessian_directional_derivative(block_states, 0, d_beta_flat)
    }

    fn exact_newton_joint_hessiansecond_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let row = self.row_quantities(single_block_beta(block_states)?)?;
        self.hessian_second_derivative(&row, d_beta_u_flat, d_beta_v_flat)
            .map(Some)
    }

    fn exact_newton_joint_psi_terms(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &CustomFamilyHyperLayout,
        psi_index: usize,
    ) -> Result<Option<ExactNewtonJointPsiTerms>, String> {
        self.psi_workspace(block_states, specs, hyper_layout)?
            .first_order_terms(psi_index)
    }

    fn exact_newton_joint_psisecond_order_terms(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &CustomFamilyHyperLayout,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<Option<ExactNewtonJointPsiSecondOrderTerms>, String> {
        self.psi_workspace(block_states, specs, hyper_layout)?
            .second_order_terms(psi_i, psi_j)
    }

    fn exact_newton_joint_psihessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &CustomFamilyHyperLayout,
        psi_index: usize,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.psi_workspace(block_states, specs, hyper_layout)?
            .hessian_drift(psi_index, d_beta_flat)
    }

    fn exact_newton_joint_hessian_workspace(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Arc<dyn ExactNewtonJointHessianWorkspace>>, String> {
        let row = self.joint_row(block_states, specs)?;
        Ok(Some(Arc::new(CtnHessianWorkspace::new(self.clone(), row))))
    }

    fn exact_newton_joint_psi_workspace(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &CustomFamilyHyperLayout,
    ) -> Result<Option<Arc<dyn ExactNewtonJointPsiWorkspace>>, String> {
        let workspace = self.psi_workspace(block_states, specs, hyper_layout)?;
        Ok(Some(Arc::new(workspace)))
    }

    /// The workspace keeps each axis's row rates, which the first- and
    /// second-order terms share.
    fn exact_newton_joint_psi_workspace_for_first_order_terms(&self) -> bool {
        true
    }

    fn inner_coefficient_hessian_hvp_available(&self, specs: &[ParameterBlockSpec]) -> bool {
        matches!(specs, [spec] if spec.design.ncols() == self.p_total())
    }

    fn outer_hyper_hessian_hvp_available(&self, specs: &[ParameterBlockSpec]) -> bool {
        self.inner_coefficient_hessian_hvp_available(specs)
    }

    fn outer_hyper_hessian_dense_available(&self, specs: &[ParameterBlockSpec]) -> bool {
        self.inner_coefficient_hessian_hvp_available(specs)
    }
}

fn single_block_beta(block_states: &[ParameterBlockState]) -> Result<&Array1<f64>, String> {
    crate::block_layout::block_count::validate_block_count::<TransformationNormalError>(
        "TransformationNormalFamily",
        1,
        block_states.len(),
    )?;
    Ok(&block_states[0].beta)
}

impl TransformationNormalFamily {
    /// The row quantities at the joint state, once `specs` describes this family's one block.
    fn joint_row(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<RowQuantities, String> {
        if !self.inner_coefficient_hessian_hvp_available(specs) {
            return Err(TransformationNormalError::InvalidInput {
                reason: format!(
                    "TransformationNormalFamily expects one block of {} coefficients",
                    self.p_total()
                ),
            }
            .into());
        }
        self.row_quantities(single_block_beta(block_states)?)
    }

    fn psi_workspace(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &CustomFamilyHyperLayout,
    ) -> Result<CtnPsiWorkspace, String> {
        let row = self.joint_row(block_states, specs)?;
        CtnPsiWorkspace::new(self.clone(), row, hyper_layout)
    }
}
