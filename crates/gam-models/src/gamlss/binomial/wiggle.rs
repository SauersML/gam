// Real concern-organized submodule of the gamlss family stack.
// Cross-module items are re-exported flat through the parent (`gamlss.rs`),
// so `use super::*;` makes the sibling-concern symbols this module references
// resolve through the parent namespace.
use super::*;

use gam_row_macros::row_program;

// Expected information `f(q)·q_a·q_b` of one row and its directional
// derivatives (#932). At one row a wiggle coefficient vector `w` moves `q` by
// the function `Σ_j w_j B_j(q0)`, of which only the Taylor coefficients at the
// row's `q0` matter: `wiggle_d` moves the `d`th. They are zero at the row, so
// their supplied stacks are `(0, 1, 0, …)`. A coefficient direction `u_w` moves
// `wiggle_d` by `B^{(d)}(q0)·u_w`, and the matrix column of `wiggle_d` belongs
// to the design `B^{(d)}(q0)`. `slope` and `warp_d` are the derivatives of `q` in
// `q0`.
row_program! {
    pub(crate) fn binomial_ls_wiggle_information(
        eta_t, eta_ls, wiggle_0, wiggle_1, wiggle_2;
        inv_sigma, slope, warp_2, warp_3, f, f1, f2
    )
    emit [order2, third, fourth];
    leaves { taylor => supplied }
    witnesses [];
    {
        let log_inv_sigma = neg(eta_ls);
        let inv = compose(
            taylor, log_inv_sigma, inv_sigma, inv_sigma, inv_sigma, inv_sigma, inv_sigma
        );
        let q0 = neg(mul(eta_t, inv));
        let warped = compose(taylor, q0, 0.0, slope, warp_2, warp_3, 0.0);
        let w0 = compose(taylor, wiggle_0, 0.0, 1.0, 0.0, 0.0, 0.0);
        let w1 = compose(taylor, wiggle_1, 0.0, 1.0, 0.0, 0.0, 0.0);
        let w2 = compose(taylor, wiggle_2, 0.0, 1.0, 0.0, 0.0, 0.0);
        let linear = compose(taylor, q0, 0.0, 1.0, 0.0, 0.0, 0.0);
        let quadratic = compose(taylor, q0, 0.0, 0.0, 1.0, 0.0, 0.0);
        let bent = add(mul(w1, linear), mul(w2, quadratic));
        let q = add(warped, add(w0, bent));
        return information(taylor, q, f, f1, f2, 0.0, 0.0);
    }
}

// The row loss `ℓ(q)` in the same coordinates, one Taylor order further because
// the loss contributes a derivative of its own. `m_k` are the derivatives of `ℓ`
// in `q`.
row_program! {
    pub(crate) fn binomial_ls_wiggle_loss(
        eta_t, eta_ls, wiggle_0, wiggle_1, wiggle_2, wiggle_3;
        inv_sigma, slope, warp_2, warp_3, warp_4, m1, m2, m3, m4
    )
    emit [order2, third, fourth];
    leaves { taylor => supplied }
    witnesses [];
    {
        let log_inv_sigma = neg(eta_ls);
        let inv = compose(
            taylor, log_inv_sigma, inv_sigma, inv_sigma, inv_sigma, inv_sigma, inv_sigma
        );
        let q0 = neg(mul(eta_t, inv));
        let warped = compose(taylor, q0, 0.0, slope, warp_2, warp_3, warp_4);
        let w0 = compose(taylor, wiggle_0, 0.0, 1.0, 0.0, 0.0, 0.0);
        let w1 = compose(taylor, wiggle_1, 0.0, 1.0, 0.0, 0.0, 0.0);
        let w2 = compose(taylor, wiggle_2, 0.0, 1.0, 0.0, 0.0, 0.0);
        let w3 = compose(taylor, wiggle_3, 0.0, 1.0, 0.0, 0.0, 0.0);
        let linear = compose(taylor, q0, 0.0, 1.0, 0.0, 0.0, 0.0);
        let quadratic = compose(taylor, q0, 0.0, 0.0, 1.0, 0.0, 0.0);
        let cubic = compose(taylor, q0, 0.0, 0.0, 0.0, 1.0, 0.0);
        let bent = add(mul(w2, quadratic), mul(w3, cubic));
        let q = add(warped, add(w0, add(mul(w1, linear), bent)));
        return compose(taylor, q, 0.0, m1, m2, m3, m4);
    }
}

/// One row of [`binomial_ls_wiggle_loss`] at the current coefficients, where
/// the wiggle channels are zero.
#[derive(Clone, Copy)]
pub(crate) struct BinomialLsWiggleRow {
    pub(crate) eta_t: f64,
    pub(crate) eta_ls: f64,
    inv_sigma: f64,
    /// Derivatives one to four of `q` in `q0`.
    warp: [f64; 4],
    /// Derivatives one to four of the loss in `q`.
    loss: [f64; 4],
}

impl BinomialLsWiggleRow {
    /// A row without loss contributes nothing, even where `1/σ` overflowed.
    fn is_void(&self) -> bool {
        self.loss == [0.0; 4]
    }
}

impl channel_rows::ChannelRow<6> for BinomialLsWiggleRow {
    const TAYLOR_ORDER: [i32; 6] = [-1, -1, 0, 1, 2, 3];

    fn gradient_hessian(&self) -> ([f64; 6], [[f64; 6]; 6]) {
        if self.is_void() {
            return ([0.0; 6], [[0.0; 6]; 6]);
        }
        let ([d1, d2, d3, d4], [m1, m2, m3, m4]) = (self.warp, self.loss);
        let (_, gradient, hessian, _) = binomial_ls_wiggle_loss_order2(
            self.eta_t, self.eta_ls, 0.0, 0.0, 0.0, 0.0, self.inv_sigma, d1, d2, d3, d4, m1, m2,
            m3, m4,
        );
        (gradient, hessian)
    }

    fn third(&self, z: &[f64; 6]) -> [[f64; 6]; 6] {
        if self.is_void() {
            return [[0.0; 6]; 6];
        }
        let ([d1, d2, d3, d4], [m1, m2, m3, m4]) = (self.warp, self.loss);
        binomial_ls_wiggle_loss_third_contracted(
            self.eta_t, self.eta_ls, 0.0, 0.0, 0.0, 0.0, self.inv_sigma, d1, d2, d3, d4, m1, m2,
            m3, m4, z,
        )
    }

    fn fourth(&self, z: &[f64; 6], w: &[f64; 6]) -> [[f64; 6]; 6] {
        if self.is_void() {
            return [[0.0; 6]; 6];
        }
        let ([d1, d2, d3, d4], [m1, m2, m3, m4]) = (self.warp, self.loss);
        binomial_ls_wiggle_loss_fourth_contracted(
            self.eta_t, self.eta_ls, 0.0, 0.0, 0.0, 0.0, self.inv_sigma, d1, d2, d3, d4, m1, m2,
            m3, m4, z, w,
        )
    }
}

/// One row of the expected information, in the place of the loss's Hessian.
#[derive(Clone, Copy)]
struct BinomialLsWiggleInformationRow {
    eta_t: f64,
    eta_ls: f64,
    inv_sigma: f64,
    /// Derivatives one to three of `q` in `q0`.
    warp: [f64; 3],
    /// The information in `q` and its first two derivatives.
    information: [f64; 3],
}

impl BinomialLsWiggleInformationRow {
    /// Zero weight or a saturated tail.
    fn is_void(&self) -> bool {
        self.information == [0.0; 3]
    }
}

impl channel_rows::ChannelRow<5> for BinomialLsWiggleInformationRow {
    /// Every entry is a product of two first derivatives of `q`.
    const TAYLOR_ORDER: [i32; 5] = [0, 0, 0, 1, 2];

    /// No loss has this Hessian, so there is no gradient to report.
    fn gradient_hessian(&self) -> ([f64; 5], [[f64; 5]; 5]) {
        if self.is_void() {
            return ([0.0; 5], [[0.0; 5]; 5]);
        }
        let ([d1, d2, d3], [f, f1, f2]) = (self.warp, self.information);
        let (_, _, information, _) = binomial_ls_wiggle_information_order2(
            self.eta_t, self.eta_ls, 0.0, 0.0, 0.0, self.inv_sigma, d1, d2, d3, f, f1, f2,
        );
        ([0.0; 5], information)
    }

    fn third(&self, z: &[f64; 5]) -> [[f64; 5]; 5] {
        if self.is_void() {
            return [[0.0; 5]; 5];
        }
        let ([d1, d2, d3], [f, f1, f2]) = (self.warp, self.information);
        binomial_ls_wiggle_information_third_contracted(
            self.eta_t, self.eta_ls, 0.0, 0.0, 0.0, self.inv_sigma, d1, d2, d3, f, f1, f2, z,
        )
    }

    fn fourth(&self, z: &[f64; 5], w: &[f64; 5]) -> [[f64; 5]; 5] {
        if self.is_void() {
            return [[0.0; 5]; 5];
        }
        let ([d1, d2, d3], [f, f1, f2]) = (self.warp, self.information);
        binomial_ls_wiggle_information_fourth_contracted(
            self.eta_t, self.eta_ls, 0.0, 0.0, 0.0, self.inv_sigma, d1, d2, d3, f, f1, f2, z, w,
        )
    }
}

#[derive(Clone)]
pub struct BinomialLocationScaleWiggleFamily {
    pub y: Array1<f64>,
    pub weights: Array1<f64>,
    pub link_kind: InverseLink,
    pub threshold_design: Option<DesignMatrix>,
    pub log_sigma_design: Option<DesignMatrix>,
    pub wiggle_knots: Array1<f64>,
    pub wiggle_degree: usize,
    /// Resource policy threaded into PsiDesignMap construction (and any other
    /// per-call materialization decision) made during exact-Newton joint psi
    /// derivative evaluation. Defaults to `ResourcePolicy::default_library()`
    /// when the family is built without an explicit policy.
    pub policy: gam_runtime::resource::ResourcePolicy,
    /// Whether this member's Jeffreys/Firth prior is armed. A fit arms it only
    /// on the unarmed fit's own evidence, through
    /// `fit_custom_family_arming_on_evidence` (#979).
    pub jeffreys_armed: bool,
}

impl MonotoneWiggleFamily for BinomialLocationScaleWiggleFamily {
    fn wiggle_knots(&self) -> &Array1<f64> {
        &self.wiggle_knots
    }

    fn wiggle_degree(&self) -> usize {
        self.wiggle_degree
    }
}

impl BinomialLocationScaleWiggleFamily {
    pub const BLOCK_T: usize = 0;
    pub const BLOCK_LOG_SIGMA: usize = 1;
    pub const BLOCK_WIGGLE: usize = 2;

    pub(crate) fn exact_joint_supported(&self) -> bool {
        self.threshold_design.is_some() && self.log_sigma_design.is_some()
    }

    /// Validate that `block_states` carries exactly the three BLS-wiggle blocks
    /// (threshold, log-sigma, wiggle) with `η` slices all sized to `n = y.len()`
    /// and matching `weights`, then return `(n, η_t, η_ls, η_w)`.
    ///
    /// This is the shared entry guard for every per-row BLS-wiggle evaluator
    /// (log-likelihood, core, joint psi, directional operators). Hoisting it
    /// keeps the block-count contract and the dimension-mismatch error message
    /// identical across all call sites.
    pub(crate) fn validated_block_etas<'a>(
        &self,
        block_states: &'a [ParameterBlockState],
    ) -> Result<(usize, &'a Array1<f64>, &'a Array1<f64>, &'a Array1<f64>), String> {
        validate_block_count::<GamlssError>(
            "BinomialLocationScaleWiggleFamily",
            3,
            block_states.len(),
        )?;
        let n = self.y.len();
        let eta_t = &block_states[Self::BLOCK_T].eta;
        let eta_ls = &block_states[Self::BLOCK_LOG_SIGMA].eta;
        let etaw = &block_states[Self::BLOCK_WIGGLE].eta;
        if eta_t.len() != n || eta_ls.len() != n || etaw.len() != n || self.weights.len() != n {
            return Err(GamlssError::DimensionMismatch {
                reason: "BinomialLocationScaleWiggleFamily input size mismatch".to_string(),
            }
            .into());
        }
        Ok((n, eta_t, eta_ls, etaw))
    }

    pub(super) fn core(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<BinomialLocationScaleCore, String> {
        let (_, eta_t, eta_ls, etaw) = self.validated_block_etas(block_states)?;
        binomial_location_scale_core(
            &self.y,
            &self.weights,
            eta_t,
            eta_ls,
            Some(etaw),
            &self.link_kind,
        )
    }

    /// [`WiggleRowFamily::likelihood_rows`] over the core at `block_states`.
    pub(super) fn likelihood_rows_over(
        &self,
        core: &BinomialLocationScaleCore,
        block_states: &[ParameterBlockState],
        directions: usize,
    ) -> Result<WiggleRows<BinomialLsWiggleRow>, String> {
        let (n, eta_t, eta_ls, etaw) = self.validated_block_etas(block_states)?;
        let beta_w = &block_states[Self::BLOCK_WIGGLE].beta;
        let (basis, warp) = self.wiggle_taylor(core.q0.view(), beta_w.view(), directions + 2)?;
        let rows = (0..n).into_par_iter().map(|i| {
            Ok(BinomialLsWiggleRow {
                eta_t: eta_t[i],
                eta_ls: eta_ls[i],
                inv_sigma: core.sigma[i].recip(),
                warp: warp[i],
                loss: core.loss_derivatives(
                    i,
                    self.y[i],
                    self.weights[i],
                    core.q0[i] + etaw[i],
                    &self.link_kind,
                    directions == 2,
                )?,
            })
        });
        Ok(WiggleRows {
            rows: rows.collect::<Result<_, String>>()?,
            basis,
        })
    }

    /// The expected information in the rows' coordinates, deep enough for its
    /// derivatives along up to `directions` directions.
    fn information_rows(
        &self,
        block_states: &[ParameterBlockState],
        directions: usize,
    ) -> Result<WiggleRows<BinomialLsWiggleInformationRow>, String> {
        let core = self.core(block_states)?;
        let (n, eta_t, eta_ls, etaw) = self.validated_block_etas(block_states)?;
        let beta_w = &block_states[Self::BLOCK_WIGGLE].beta;
        let (basis, warp) = self.wiggle_taylor(core.q0.view(), beta_w.view(), directions + 1)?;
        let rows = (0..n).into_par_iter().map(|i| {
            let (f, f1, f2) = binomial_expected_q_information_derivatives(
                self.weights[i],
                core.q0[i] + etaw[i],
                &self.link_kind,
                core.mu[i],
                core.dmu_dq[i],
                core.d2mu_dq2[i],
                core.d3mu_dq3[i],
            )?;
            let [d1, d2, d3, _] = warp[i];
            Ok(BinomialLsWiggleInformationRow {
                eta_t: eta_t[i],
                eta_ls: eta_ls[i],
                inv_sigma: core.sigma[i].recip(),
                warp: [d1, d2, d3],
                information: [f, f1, f2],
            })
        });
        Ok(WiggleRows {
            rows: rows.collect::<Result<_, String>>()?,
            basis,
        })
    }

    pub(crate) fn dense_block_designs(
        &self,
    ) -> Result<(Cow<'_, Array2<f64>>, Cow<'_, Array2<f64>>), String> {
        dense_locscale_block_designs_cached(
            self.threshold_design.as_ref(),
            self.log_sigma_design.as_ref(),
            "BinomialLocationScaleWiggleFamily",
            "BinomialLocationScaleWiggle",
            "threshold",
            &self.policy.material_policy(),
        )
    }

    pub(crate) fn exact_joint_dense_block_designs<'a>(
        &'a self,
        specs: Option<&'a [ParameterBlockSpec]>,
    ) -> Result<Option<(Cow<'a, Array2<f64>>, Cow<'a, Array2<f64>>)>, String> {
        exact_joint_locscale_block_designs(
            (self.threshold_design.as_ref(), self.log_sigma_design.as_ref()),
            specs,
            3,
            "BinomialLocationScaleWiggleFamily",
            "BinomialLocationScaleWiggle",
            Self::BLOCK_T,
            Self::BLOCK_LOG_SIGMA,
            "threshold",
            &self.policy.material_policy(),
        )
    }

    pub(crate) fn shadow_with_exact_joint_designs(
        &self,
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Self>, String> {
        let Some((x_t, x_ls)) = self.exact_joint_dense_block_designs(Some(specs))? else {
            return Ok(None);
        };
        Ok(Some(Self {
            y: self.y.clone(),
            weights: self.weights.clone(),
            link_kind: self.link_kind.clone(),
            threshold_design: Some(DesignMatrix::Dense(
                gam_linalg::matrix::DenseDesignMatrix::from(x_t.into_owned()),
            )),
            log_sigma_design: Some(DesignMatrix::Dense(
                gam_linalg::matrix::DenseDesignMatrix::from(x_ls.into_owned()),
            )),
            wiggle_knots: self.wiggle_knots.clone(),
            wiggle_degree: self.wiggle_degree,
            policy: self.policy.clone(),
            jeffreys_armed: self.jeffreys_armed,
        }))
    }

    pub(crate) fn exact_newton_joint_psi_terms_for_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        derivative_blocks: &[Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        psi_index: usize,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiTerms>, String> {
        let Some((x_t, x_ls)) = self.exact_joint_dense_block_designs(Some(specs))? else {
            return Ok(None);
        };
        self.exact_newton_joint_psi_terms_from_designs(
            block_states,
            derivative_blocks,
            psi_index,
            &x_t,
            &x_ls,
        )
    }

    pub(crate) fn exact_newton_joint_psisecond_order_terms_for_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        derivative_blocks: &[Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        psi_i: usize,
        psi_j: usize,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiSecondOrderTerms>, String> {
        let Some((x_t, x_ls)) = self.exact_joint_dense_block_designs(Some(specs))? else {
            return Ok(None);
        };
        self.exact_newton_joint_psisecond_order_terms_from_designs(
            block_states,
            derivative_blocks,
            psi_i,
            psi_j,
            &x_t,
            &x_ls,
        )
    }

    pub(crate) fn exact_newton_joint_psi_terms_from_designs(
        &self,
        block_states: &[ParameterBlockState],
        derivative_blocks: &[Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        psi_index: usize,
        x_t: &Array2<f64>,
        x_ls: &Array2<f64>,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiTerms>, String> {
        let Some(dir_a) = self.exact_newton_joint_psi_direction(
            block_states,
            derivative_blocks,
            psi_index,
            x_t,
            x_ls,
            &self.policy,
        )?
        else {
            return Ok(None);
        };
        let wiggle = self.likelihood_rows(block_states, 1)?;
        channel_rows::first_order(
            &wiggle.channels(&[x_t, x_ls]),
            dir_a.motion(),
            None,
            wiggle.row(),
        )
        .map(Some)
    }

    pub(crate) fn exact_newton_joint_psisecond_order_terms_from_designs(
        &self,
        block_states: &[ParameterBlockState],
        derivative_blocks: &[Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        psi_i: usize,
        psi_j: usize,
        x_t: &Array2<f64>,
        x_ls: &Array2<f64>,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiSecondOrderTerms>, String> {
        let Some(dir_a) = self.exact_newton_joint_psi_direction(
            block_states,
            derivative_blocks,
            psi_i,
            x_t,
            x_ls,
            &self.policy,
        )?
        else {
            return Ok(None);
        };
        let Some(dir_b) = self.exact_newton_joint_psi_direction(
            block_states,
            derivative_blocks,
            psi_j,
            x_t,
            x_ls,
            &self.policy,
        )?
        else {
            return Ok(None);
        };
        Ok(Some(
            self.exact_newton_joint_psisecond_order_terms_from_parts(
                block_states,
                derivative_blocks,
                &dir_a,
                &dir_b,
                x_t,
                x_ls,
            )?,
        ))
    }

    pub(crate) fn exact_newton_joint_psisecond_order_terms_from_parts(
        &self,
        block_states: &[ParameterBlockState],
        derivative_blocks: &[Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        dir_a: &LocationScaleJointPsiDirection,
        dir_b: &LocationScaleJointPsiDirection,
        x_t: &Array2<f64>,
        x_ls: &Array2<f64>,
    ) -> Result<gam_problem::ExactNewtonJointPsiSecondOrderTerms, String> {
        let second_drifts = self.exact_newton_joint_psisecond_design_drifts(
            block_states,
            derivative_blocks,
            dir_a,
            dir_b,
            x_t,
            x_ls,
        )?;
        let wiggle = self.likelihood_rows(block_states, 2)?;
        channel_rows::second_order(
            &wiggle.channels(&[x_t, x_ls]),
            dir_a.motion(),
            dir_b.motion(),
            second_drifts.motion(x_t, x_ls),
            None,
            wiggle.row(),
        )
    }

    pub(crate) fn exact_newton_joint_psihessian_directional_derivative_from_parts(
        &self,
        block_states: &[ParameterBlockState],
        dir_a: &LocationScaleJointPsiDirection,
        d_beta_flat: &Array1<f64>,
        x_t: &Array2<f64>,
        x_ls: &Array2<f64>,
    ) -> Result<Array2<f64>, String> {
        let wiggle = self.likelihood_rows(block_states, 2)?;
        channel_rows::hessian_drift(
            &wiggle.channels(&[x_t, x_ls]),
            dir_a.motion(),
            d_beta_flat,
            None,
            wiggle.row(),
        )
    }

    pub(crate) fn expected_wiggle_information_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Array2<f64>>, String> {
        let Some((x_t, x_ls)) = self.exact_joint_dense_block_designs(Some(specs))? else {
            return Ok(None);
        };
        let rows = self.information_rows(block_states, 0)?;
        let (_, information) = rows.gradient_hessian(&[&x_t, &x_ls])?;
        Ok(Some(information))
    }

    pub(crate) fn expected_wiggle_information_directional_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let Some((x_t, x_ls)) = self.exact_joint_dense_block_designs(Some(specs))? else {
            return Ok(None);
        };
        self.information_rows(block_states, 1)?
            .hessian_along(&[&x_t, &x_ls], d_beta_flat)
            .map(Some)
    }

    pub(crate) fn expected_wiggle_information_second_directional_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let Some((x_t, x_ls)) = self.exact_joint_dense_block_designs(Some(specs))? else {
            return Ok(None);
        };
        self.information_rows(block_states, 2)?
            .hessian_along_both(&[&x_t, &x_ls], d_beta_u_flat, d_beta_v_flat)
            .map(Some)
    }
}

impl BinomialLocationScaleWiggleFamily {
    pub(super) fn hessian_workspace(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        subsample: Option<&[crate::outer_subsample::WeightedOuterRow]>,
    ) -> Result<Option<Arc<dyn ExactNewtonJointHessianWorkspace>>, String> {
        let Some((x_t, x_ls)) = self.exact_joint_dense_block_designs(Some(specs))? else {
            return Ok(None);
        };
        Ok(Some(Arc::new(WiggleHessianWorkspace::<6, _>::new(
            self.clone(),
            block_states,
            specs,
            vec![x_t.into_owned(), x_ls.into_owned()],
            subsample,
        )?)))
    }
}

impl WiggleRowFamily<6> for BinomialLocationScaleWiggleFamily {
    type Row = BinomialLsWiggleRow;

    fn likelihood_rows(
        &self,
        block_states: &[ParameterBlockState],
        directions: usize,
    ) -> Result<WiggleRows<BinomialLsWiggleRow>, String> {
        self.likelihood_rows_over(&self.core(block_states)?, block_states, directions)
    }
}

#[cfg(test)]
mod test_support {
    use super::*;

    impl BinomialLocationScaleWiggleFamily {
        /// Build a turnkey wiggle block from a q-seed vector and knot settings.
        /// Returns both the block input and the generated knot vector.
        pub(crate) fn buildwiggle_block_input(
            q_seed: ArrayView1<'_, f64>,
            degree: usize,
            num_internal_knots: usize,
            penalty_order: usize,
            double_penalty: bool,
        ) -> Result<(ParameterBlockInput, Array1<f64>), String> {
            let knots =
                gam_terms::basis::initializewiggle_knots_from_seed(q_seed, degree, num_internal_knots)?;
            let block = crate::wiggle::buildwiggle_block_input_from_orders(
                q_seed,
                &knots,
                degree,
                &[penalty_order],
                double_penalty,
            )?;
            Ok((block, knots))
        }
    }
}
