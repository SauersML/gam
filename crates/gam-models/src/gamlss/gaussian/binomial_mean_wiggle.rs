// Real concern-organized submodule of the gamlss family stack.
// Cross-module items are re-exported flat through the parent (`gamlss.rs`),
// so `use super::*;` makes the sibling-concern symbols this module references
// resolve through the parent namespace.
use super::*;

use gam_row_macros::row_program;

#[derive(Clone)]
pub struct BinomialMeanWiggleFamily {
    pub y: Array1<f64>,
    pub weights: Array1<f64>,
    pub link_kind: InverseLink,
    pub wiggle_knots: Array1<f64>,
    pub wiggle_degree: usize,
    /// Resource policy threaded into PsiDesignMap construction during
    /// exact-Newton joint psi evaluation. Defaults to
    /// `ResourcePolicy::default_library()` when the family is built without
    /// an explicit policy.
    pub policy: gam_runtime::resource::ResourcePolicy,
    /// The **frozen, identifiable** warp design
    /// `B⊥ = (I - P_X) B(η̂)` used for the duration of one inner joint-Newton
    /// solve (#1596). `None` preserves the original dynamic-basis behaviour;
    /// `Some(B⊥)` switches the family into the
    /// frozen-basis Gauss-Newton mode.
    ///
    /// **Why frozen.** The fully-coupled `q = η + B(η)·β_w` model regenerates the
    /// monotone I-spline basis at the *moving* `η` every cycle. The trust-region
    /// quadratic model freezes `B` at the cycle-start `η`, but the line search
    /// re-evaluates the objective with `B` rebuilt at the trial `η`; for any step
    /// that moves `η` the actual reduction diverges from the model, the trust
    /// radius collapses, and the constrained KKT certificate refuses every
    /// iterate (`active_set_incomplete`) even when the optimal warp is flat.
    /// Freezing `B(η̂)` makes `q = η + B⊥·β_w` linear in `(β_η, β_w)` with
    /// `∂q/∂η = 1` and no `∂B/∂η` chain term — a well-conditioned two-block GLM
    /// that certifies. The caller re-freezes at the refit `η̂` and returns only
    /// after the caller-supplied outer convergence policy certifies the resulting
    /// Gauss-Newton fixed point (`fit_binomial_mean_wiggle`).
    ///
    /// **Why observation-space residualized (identifiable).** A monotone
    /// I-spline of the linear predictor `η` can represent mean-block directions,
    /// so the raw `B(η̂)` columns alias `X`. The caller fits
    /// `B⊥ = B - X A`, with `A = (XᵀX)^+XᵀB`, removing only that aliased
    /// observation-space component while preserving the standard I-spline
    /// coefficient coordinate. Consequently the exact structural constraint is
    /// still simply `β_w ≥ 0`; prediction reconstructs `B(η_new)·β_w` and
    /// compensates the saved mean coefficient by `-Aβ_w`.
    pub frozen_warp_design: Option<Arc<Array2<f64>>>,
}

impl MonotoneWiggleFamily for BinomialMeanWiggleFamily {
    fn wiggle_knots(&self) -> &Array1<f64> {
        &self.wiggle_knots
    }

    fn wiggle_degree(&self) -> usize {
        self.wiggle_degree
    }
}

// The row loss `ℓ(q)` with `q = η + w(η)`, in the Taylor coordinates of the wiggle
// at the row's `η` (see [`binomial_ls_wiggle_loss`]). `slope` and `warp_d` are the
// derivatives of `q` in `η`, `m_k` those of `ℓ` in `q`.
row_program! {
    pub(crate) fn mean_wiggle_loss(
        eta, wiggle_0, wiggle_1, wiggle_2, wiggle_3;
        slope, warp_2, warp_3, warp_4, m1, m2, m3, m4
    )
    emit [order2, third, fourth];
    leaves { taylor => supplied }
    witnesses [];
    {
        let warped = compose(taylor, eta, 0.0, slope, warp_2, warp_3, warp_4);
        let w0 = compose(taylor, wiggle_0, 0.0, 1.0, 0.0, 0.0, 0.0);
        let w1 = compose(taylor, wiggle_1, 0.0, 1.0, 0.0, 0.0, 0.0);
        let w2 = compose(taylor, wiggle_2, 0.0, 1.0, 0.0, 0.0, 0.0);
        let w3 = compose(taylor, wiggle_3, 0.0, 1.0, 0.0, 0.0, 0.0);
        let linear = compose(taylor, eta, 0.0, 1.0, 0.0, 0.0, 0.0);
        let quadratic = compose(taylor, eta, 0.0, 0.0, 1.0, 0.0, 0.0);
        let cubic = compose(taylor, eta, 0.0, 0.0, 0.0, 1.0, 0.0);
        let bent = add(mul(w2, quadratic), mul(w3, cubic));
        let q = add(warped, add(w0, add(mul(w1, linear), bent)));
        return compose(taylor, q, 0.0, m1, m2, m3, m4);
    }
}

/// One row of [`mean_wiggle_loss`] at the current coefficients, where the wiggle
/// channels are zero.
#[derive(Clone, Copy)]
pub(crate) struct MeanWiggleRow {
    /// Derivatives one to four of `q` in `η`.
    warp: [f64; 4],
    /// Derivatives one to four of the loss in `q`.
    loss: [f64; 4],
}

impl ChannelRow<5> for MeanWiggleRow {
    const TAYLOR_ORDER: [i32; 5] = [-1, 0, 1, 2, 3];

    fn gradient_hessian(&self) -> ([f64; 5], [[f64; 5]; 5]) {
        let ([d1, d2, d3, d4], [m1, m2, m3, m4]) = (self.warp, self.loss);
        let (_, gradient, hessian, _) =
            mean_wiggle_loss_order2(0.0, 0.0, 0.0, 0.0, 0.0, d1, d2, d3, d4, m1, m2, m3, m4);
        (gradient, hessian)
    }

    fn third(&self, z: &[f64; 5]) -> [[f64; 5]; 5] {
        let ([d1, d2, d3, d4], [m1, m2, m3, m4]) = (self.warp, self.loss);
        mean_wiggle_loss_third_contracted(
            0.0, 0.0, 0.0, 0.0, 0.0, d1, d2, d3, d4, m1, m2, m3, m4, z,
        )
    }

    fn fourth(&self, z: &[f64; 5], w: &[f64; 5]) -> [[f64; 5]; 5] {
        let ([d1, d2, d3, d4], [m1, m2, m3, m4]) = (self.warp, self.loss);
        mean_wiggle_loss_fourth_contracted(
            0.0, 0.0, 0.0, 0.0, 0.0, d1, d2, d3, d4, m1, m2, m3, m4, z, w,
        )
    }
}

impl WiggleRowFamily<5> for BinomialMeanWiggleFamily {
    type Row = MeanWiggleRow;

    fn likelihood_rows(
        &self,
        block_states: &[ParameterBlockState],
        directions: usize,
    ) -> Result<WiggleRows<MeanWiggleRow>, String> {
        validate_block_count::<GamlssError>("BinomialMeanWiggleFamily", 2, block_states.len())?;
        let eta = &block_states[Self::BLOCK_ETA].eta;
        let etaw = &block_states[Self::BLOCK_WIGGLE].eta;
        let betaw = &block_states[Self::BLOCK_WIGGLE].beta;
        let n = self.y.len();
        if eta.len() != n || etaw.len() != n || self.weights.len() != n {
            return Err(GamlssError::DimensionMismatch {
                reason: "BinomialMeanWiggleFamily input size mismatch".to_string(),
            }
            .into());
        }
        let (basis, warp) = match self.frozen_warp_design.as_ref() {
            // The pinned warp design does not move with the live `η`, so
            // `q = η + B⊥·β_w` has slope one and no basis derivative (#1596).
            Some(frozen) => (vec![frozen.as_ref().clone()], vec![[1.0, 0.0, 0.0, 0.0]; n]),
            None => self.wiggle_taylor(eta.view(), betaw.view(), directions + 2)?,
        };
        let rows = (0..n).into_par_iter().map(|i| {
            let q = eta[i] + etaw[i];
            Ok(MeanWiggleRow {
                warp: warp[i],
                loss: self.loss_derivatives(self.y[i], self.weights[i], q, directions == 2)?,
            })
        });
        Ok(WiggleRows {
            rows: rows.collect::<Result<_, String>>()?,
            basis,
        })
    }
}

impl BinomialMeanWiggleFamily {
    /// Check a caller-supplied block-state set against this family's fixed
    /// two-block layout (η, wiggle).
    ///
    /// The per-block hooks are handed the whole state set alongside a
    /// `block_idx` into it, so a set of the wrong length means `block_idx` is
    /// indexing a layout this family does not own. Callers are permitted to
    /// pass an empty slice when they have no states to offer (the constraint
    /// cone and the non-negativity projection are both β-local), and an empty
    /// slice makes no layout claim to check.
    fn check_supplied_block_states(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<(), String> {
        if block_states.is_empty() {
            return Ok(());
        }
        validate_block_count::<String>("BinomialMeanWiggleFamily", 2, block_states.len())
    }

    pub const BLOCK_ETA: usize = 0;
    pub(crate) const BLOCK_WIGGLE: usize = 1;

    /// Derivatives one to four of a row's loss in the index, at index `q`. The
    /// fourth is zero unless `fourth` asks for it.
    pub(crate) fn loss_derivatives(
        &self,
        y: f64,
        weight: f64,
        q: f64,
        fourth: bool,
    ) -> Result<[f64; 4], String> {
        let jet = inverse_link_jet_for_inverse_link(&self.link_kind, q)
            .map_err(|e| format!("fixed-link wiggle inverse-link evaluation failed: {e}"))?;
        let (mu, d1, d2, d3) = (jet.mu, jet.d1, jet.d2, jet.d3);
        // `mu` goes in as it is: the dispatch is exact for every representable
        // value in (0, 1) and handles the saturated boundary itself (#948).
        let (m1, m2, m3) =
            binomial_neglog_q_derivatives_dispatch(y, weight, q, mu, d1, d2, d3, &self.link_kind);
        let m4 = if fourth {
            binomial_neglog_q_fourth_derivative_dispatch(
                y, weight, q, mu, d1, d2, d3, &self.link_kind,
            )?
        } else {
            0.0
        };
        Ok([m1, m2, m3, m4])
    }

    pub(crate) fn dense_eta_design_fromspecs<'a>(
        &self,
        specs: &'a [ParameterBlockSpec],
    ) -> Result<Cow<'a, Array2<f64>>, String> {
        if specs.len() != 2 {
            return Err(GamlssError::DimensionMismatch {
                reason: format!(
                    "BinomialMeanWiggleFamily expects 2 specs, got {}",
                    specs.len()
                ),
            }
            .into());
        }
        Ok(match specs[Self::BLOCK_ETA].design.as_dense_ref() {
            Some(d) => Cow::Borrowed(d),
            None => Cow::Owned(
                specs[Self::BLOCK_ETA]
                    .design
                    .try_to_dense_with_policy(
                        &self.policy.material_policy(),
                        "BinomialMeanWiggle dense_eta_design_fromspecs eta",
                    )
                    .map_err(|e| e.to_string())?
                    .as_ref()
                    .clone(),
            ),
        })
    }

    /// The derivative of the mean design along ψ, and that derivative applied to
    /// the mean coefficients. `None` for a ψ of another block.
    fn psi_motion(
        &self,
        block_states: &[ParameterBlockState],
        derivative_blocks: &[Vec<CustomFamilyBlockPsiDerivative>],
        psi_index: usize,
        p_eta: usize,
    ) -> Result<Option<(PsiDesignMap, Array1<f64>)>, String> {
        if derivative_blocks.len() != 2 {
            return Err(GamlssError::DimensionMismatch { reason: format!(
                "BinomialMeanWiggleFamily joint psi terms expect 2 derivative block lists, got {}",
                derivative_blocks.len()
            ) }.into());
        }
        // The blocks' ψ are numbered in order, so those of the mean block come first.
        let Some(derivative) = derivative_blocks[Self::BLOCK_ETA].get(psi_index) else {
            return Ok(None);
        };
        let n = self.y.len();
        let map = resolve_custom_family_x_psi_map(
            derivative,
            n,
            p_eta,
            0..n,
            "BinomialMeanWiggleFamily eta",
            &self.policy,
        )
        .map_err(|error| error.to_string())?;
        let along = map
            .forward_mul(block_states[Self::BLOCK_ETA].beta.view())
            .map_err(|error| error.to_string())?;
        Ok(Some((map, along)))
    }
}

impl CustomFamily for BinomialMeanWiggleFamily {
    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        true
    }


    fn block_linear_constraints(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        spec: &ParameterBlockSpec,
    ) -> Result<Option<ConstraintSet>, String> {
        self.check_supplied_block_states(block_states)?;
        if block_idx != Self::BLOCK_WIGGLE {
            return Ok(None);
        }
        // Frozen-basis residualization preserves the original I-spline
        // coefficient coordinate, so the same exact non-negative cone applies
        // in both dynamic and frozen modes. For β_w ≥ 0, the M-spline
        // derivative gives dq/dη = 1 + B'(η)·β_w ≥ 1 everywhere.
        Ok(monotone_wiggle_nonnegative_constraints(spec.design.ncols()))
    }

    fn post_update_block_beta(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        block_spec: &ParameterBlockSpec,
        beta: Array1<f64>,
    ) -> Result<Array1<f64>, String> {
        self.check_supplied_block_states(block_states)?;
        assert!(!block_spec.name.is_empty());
        if block_idx != Self::BLOCK_WIGGLE {
            return Ok(beta);
        }
        let beta = project_monotone_wiggle_beta_nonnegative(beta);
        validate_monotone_wiggle_beta_nonnegative(&beta, "BinomialMeanWiggleFamily post-update")?;
        Ok(beta)
    }

    /// The classical binomial deviance at the wiggled probabilities
    /// `g⁻¹(η + η_w)` (#2786).
    fn classical_deviance(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<f64>, String> {
        validate_block_count::<GamlssError>("BinomialMeanWiggleFamily", 2, block_states.len())?;
        let eta = &block_states[Self::BLOCK_ETA].eta;
        let etaw = &block_states[Self::BLOCK_WIGGLE].eta;
        let n = self.y.len();
        if eta.len() != n || etaw.len() != n || self.weights.len() != n {
            return Err(GamlssError::DimensionMismatch {
                reason: "BinomialMeanWiggleFamily deviance input size mismatch".to_string(),
            }
            .into());
        }
        let mut mu = Array1::<f64>::zeros(n);
        for i in 0..n {
            let q = eta[i] + etaw[i];
            mu[i] = inverse_link_jet_for_inverse_link(&self.link_kind, q)
                .map_err(|e| format!("fixed-link wiggle inverse-link evaluation failed: {e}"))?
                .mu;
        }
        crate::gamlss::binomial::binomial_classical_deviance(&self.y, &self.weights, &mu).map(Some)
    }

    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        validate_block_count::<GamlssError>("BinomialMeanWiggleFamily", 2, block_states.len())?;
        let eta = &block_states[Self::BLOCK_ETA].eta;
        let etaw = &block_states[Self::BLOCK_WIGGLE].eta;
        let betaw = &block_states[Self::BLOCK_WIGGLE].beta;
        let n = self.y.len();
        if eta.len() != n || etaw.len() != n || self.weights.len() != n {
            return Err(GamlssError::DimensionMismatch {
                reason: "BinomialMeanWiggleFamily input size mismatch".to_string(),
            }
            .into());
        }
        // Frozen-basis (#1596): with `B⊥` pinned, `q = η + B⊥·β_w` so
        // `∂q/∂η = 1` exactly (the warp offset is constant in the live `η`).
        // Otherwise `∂q/∂η = 1 + B'(η)·β_w`, the dynamic warp slope.
        let dq_dq0 = if self.frozen_warp_design.is_some() {
            Array1::<f64>::ones(n)
        } else {
            self.wiggle_dq_dq0(eta.view(), betaw.view())?
        };
        if dq_dq0.len() != n {
            return Err(GamlssError::DimensionMismatch {
                reason: format!(
                    "BinomialMeanWiggleFamily dq/dq0 length mismatch: got {}, expected {}",
                    dq_dq0.len(),
                    n
                ),
            }
            .into());
        }

        // Certify the entire batch before constructing any working array.  The
        // q-space NLL derivative stack is the single source of truth for both
        // the objective and the working geometry; probability/variance and
        // derivative floors would define a different loss in the tails.
        let mut rows = Vec::with_capacity(n);
        for i in 0..n {
            let q = eta[i] + etaw[i];
            if !eta[i].is_finite() || !etaw[i].is_finite() || !q.is_finite() {
                return Err(GamlssError::row_geometry_unrepresentable(i, "binomial mean-wiggle predictor q", eta[i], q));
            }
            let yi = self.y[i];
            let wi = self.weights[i];
            if !yi.is_finite() || !(0.0..=1.0).contains(&yi) {
                return Err(GamlssError::InvalidInput {
                    reason: format!(
                        "BinomialMeanWiggleFamily requires y in [0, 1]; found y[{i}]={yi}"
                    ),
                }
                .into());
            }
            if !wi.is_finite() || wi < 0.0 {
                return Err(GamlssError::InvalidInput {
                    reason: format!(
                        "BinomialMeanWiggleFamily requires finite non-negative weights; found weight[{i}]={wi}"
                    ),
                }
                .into());
            }
            let slope = dq_dq0[i];
            if !slope.is_finite() {
                return Err(GamlssError::row_geometry_unrepresentable(i, "binomial mean-wiggle warp slope", eta[i], slope));
            }
            if wi == 0.0 {
                rows.push((0.0, 0.0, 0.0, 0.0, 0.0));
                continue;
            }
            let jet = inverse_link_jet_for_inverse_link(&self.link_kind, q)
                .map_err(|e| format!("fixed-link wiggle inverse-link evaluation failed: {e}"))?;
            let row_ll =
                binomial_location_scale_log_likelihood(yi, wi, q, &self.link_kind, jet.mu)?;
            // The objective and its gradient stay EXACT: `row_ll` is the true
            // NLL and `m1` its exact q-space score. The working *curvature*,
            // however, is the EXPECTED Fisher information
            //   f = w·(μ'(q))² / (μ(1−μ)) ≥ 0,
            // NOT the observed second derivative
            //   m2 = −(ℓ''(μ)·μ'² + ℓ'(μ)·μ'').
            // For a non-canonical binomial link (cauchit / loglog / …) the
            // observed `m2` can go NEGATIVE at a row whose fitted probability
            // disagrees with its response — cauchit at q≈1.248 with y=0 gives
            // m2=−0.23 — because the ℓ'·μ'' term is unbounded below there. That
            // is a genuine property of the observed Hessian, not an
            // unrepresentable row, so keying representability off `m2 > 0`
            // wrongly refused every such link (gam#2155). Fisher scoring uses the
            // expected information, which is ≥ 0 for every interior μ, so the
            // per-block working weight `X'WX` is PSD by construction and the
            // inner solve and the outer REML `log|X'WX + S|` term are
            // well-defined for every binomial link. This mirrors the
            // location-scale sibling's expected-information choice
            // (gam#1020 / gam#2353); the fixed point (score = 0) is identical to
            // the observed-Newton one, only the iteration geometry changes.
            let (m1, _, _) = binomial_neglog_q_derivatives_dispatch(
                yi,
                wi,
                q,
                jet.mu,
                jet.d1,
                jet.d2,
                jet.d3,
                &self.link_kind,
            );
            let (fisher, _, _) = binomial_expected_q_information_derivatives(
                wi,
                q,
                &self.link_kind,
                jet.mu,
                jet.d1,
                jet.d2,
                jet.d3,
            )?;
            for (quantity, value, nonnegative) in [
                ("binomial mean-wiggle row log likelihood", row_ll, false),
                ("binomial mean-wiggle q score", m1, false),
                ("binomial mean-wiggle expected q information", fisher, true),
            ] {
                if !value.is_finite() || (nonnegative && value < 0.0) {
                    return Err(GamlssError::row_geometry_unrepresentable(i, quantity, q, value));
                }
            }
            // Natural-coordinate working geometry. The row score is carried
            // directly rather than as an IRLS pseudo-response
            // `z = η − m1/(f·slope)`: in a saturated tail the expected
            // information `f` underflows to 0 (probit y=0 at q ≳ 8.3 gives
            // μ == 1.0 in double; logit at q ≳ 36.7) while the exact score
            // `−m1` stays finite and non-zero, so the pseudo-response does not
            // exist and a `(z=η, w=0)` placeholder would silently drop the
            // score from the joint gradient (`Xᵀ(w⊙(z−η)) = 0`), disagreeing
            // with the log-likelihood the objective still reports. See
            // `BlockWorkingSet::NaturalDiagonal`.
            //
            // η block: `∂q/∂η = slope`, so score `−m1·slope`, curvature `f·slope²`.
            let score_eta_i = -m1 * slope;
            let curv_eta_i = fisher * slope * slope;
            if !score_eta_i.is_finite() {
                return Err(GamlssError::row_geometry_unrepresentable(i, "binomial mean-wiggle eta score", eta[i], score_eta_i));
            }
            if !curv_eta_i.is_finite() {
                return Err(GamlssError::row_geometry_unrepresentable(i, "binomial mean-wiggle eta curvature", eta[i], curv_eta_i));
            }
            // wiggle block: `∂q/∂η_w = 1`, so score `−m1`, curvature `f`.
            rows.push((row_ll, score_eta_i, curv_eta_i, -m1, fisher));
        }

        let mut ll = 0.0;
        for (i, row) in rows.iter().enumerate() {
            ll += row.0;
            if !ll.is_finite() {
                return Err(GamlssError::row_geometry_unrepresentable(i, "binomial mean-wiggle cumulative log likelihood", eta[i], ll));
            }
        }
        let score_eta = Array1::from_iter(rows.iter().map(|row| row.1));
        let curv_eta = Array1::from_iter(rows.iter().map(|row| row.2));
        let score_wiggle = Array1::from_iter(rows.iter().map(|row| row.3));
        let curv_wiggle = Array1::from_iter(rows.iter().map(|row| row.4));

        Ok(FamilyEvaluation {
            log_likelihood: ll,
            blockworking_sets: vec![
                BlockWorkingSet::NaturalDiagonal {
                    score: score_eta,
                    observed_curvature: curv_eta,
                },
                BlockWorkingSet::NaturalDiagonal {
                    score: score_wiggle,
                    observed_curvature: curv_wiggle,
                },
            ],
        })
    }

    fn exact_newton_joint_gradient_evaluation(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<ExactNewtonJointGradientEvaluation>, String> {
        // Assemble the exact joint score from the per-block natural working
        // sets (X_bᵀ score per block), the same source of truth the inner
        // joint-Newton RHS uses — consistent with the family's explicit joint
        // Hessian and matching FD of the log-likelihood.
        let eval = self.evaluate(block_states)?;
        gamlss_joint_gradient_from_working_sets(&eval, specs, block_states).map(Some)
    }

    fn block_geometry(
        &self,
        block_states: &[ParameterBlockState],
        spec: &ParameterBlockSpec,
    ) -> Result<(DesignMatrix, Array1<f64>), String> {
        if spec.name != "wiggle" {
            return Ok((spec.design.clone(), spec.offset.clone()));
        }
        if block_states.is_empty() {
            return Err(GamlssError::UnsupportedConfiguration {
                reason: "wiggle geometry requires eta block".to_string(),
            }
            .into());
        }
        let eta = &block_states[Self::BLOCK_ETA].eta;
        if eta.len() != self.y.len() {
            return Err(GamlssError::DimensionMismatch {
                reason: "BinomialMeanWiggleFamily eta size mismatch".to_string(),
            }
            .into());
        }
        // Frozen-basis (#1596): return the pinned, identifiable warp design
        // `B⊥ = (I-P_X)B(η̂)` rather than the live `B(η)`. `B⊥` is constant across
        // inner cycles, so the engine rebuilds the *same* matrix every cycle —
        // the death-spiral source (a basis that moves under the line search) is
        // gone, while the dynamic-geometry plumbing is preserved unchanged.
        let x = match self.frozen_warp_design.as_ref() {
            Some(frozen) => frozen.as_ref().clone(),
            None => self.wiggle_design(eta.view())?,
        };
        if x.ncols() != spec.design.ncols() {
            return Err(GamlssError::DimensionMismatch {
                reason: format!(
                    "dynamic wiggle design col mismatch: got {}, expected {}",
                    x.ncols(),
                    spec.design.ncols()
                ),
            }
            .into());
        }
        let nrows = x.nrows();
        Ok((
            DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(x)),
            Array1::zeros(nrows),
        ))
    }

    fn block_geometry_is_dynamic(&self) -> bool {
        true
    }

    fn exact_newton_joint_hessian_workspace(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Arc<dyn ExactNewtonJointHessianWorkspace>>, String> {
        let x_eta = self.dense_eta_design_fromspecs(specs)?.into_owned();
        Ok(Some(Arc::new(WiggleHessianWorkspace::<5, _>::new(
            self.clone(),
            block_states,
            specs,
            vec![x_eta],
            None,
        )?)))
    }

    fn inner_coefficient_hessian_hvp_available(&self, specs: &[ParameterBlockSpec]) -> bool {
        self.dense_eta_design_fromspecs(specs).is_ok()
    }

    fn exact_newton_joint_hessian_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Array2<f64>>, String> {
        let x_eta = self.dense_eta_design_fromspecs(specs)?;
        let rows = self.likelihood_rows(block_states, 0)?;
        let (_, hessian) = rows.gradient_hessian(&[&x_eta])?;
        Ok(Some(hessian))
    }

    fn exact_newton_joint_hessian_directional_derivative_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let x_eta = self.dense_eta_design_fromspecs(specs)?;
        self.likelihood_rows(block_states, 1)?
            .hessian_along(&[&x_eta], d_beta_flat)
            .map(Some)
    }

    fn exact_newton_joint_hessian_second_directional_derivative_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let x_eta = self.dense_eta_design_fromspecs(specs)?;
        self.likelihood_rows(block_states, 2)?
            .hessian_along_both(&[&x_eta], d_beta_u_flat, d_beta_v_flat)
            .map(Some)
    }

    fn exact_newton_joint_psi_terms(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        psi_index: usize,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiTerms>, String> {
        if hyper_layout.family_axis_count() != 0 {
            return Err("BinomialMeanWiggleFamily does not declare family-owned hyper axes"
                .to_string());
        }
        let x_eta = self.dense_eta_design_fromspecs(specs)?;
        let derivative_blocks = hyper_layout.design_derivative_blocks();
        let Some((map, along)) =
            self.psi_motion(block_states, derivative_blocks, psi_index, x_eta.ncols())?
        else {
            return Ok(None);
        };
        let wiggle = self.likelihood_rows(block_states, 1)?;
        let motion = channel_rows::Motion {
            designs: [map.as_linear_map_ref()],
            values: [&along],
        };
        channel_rows::first_order(&wiggle.channels(&[&x_eta]), motion, None, wiggle.row()).map(Some)
    }
}

impl CustomFamilyGenerative for BinomialMeanWiggleFamily {
    fn generativespec(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<GenerativeSpec, String> {
        validate_block_count::<GamlssError>("BinomialMeanWiggleFamily", 2, block_states.len())?;
        let eta = &block_states[Self::BLOCK_ETA].eta;
        let etaw = &block_states[Self::BLOCK_WIGGLE].eta;
        if eta.len() != self.y.len() || etaw.len() != self.y.len() {
            return Err(GamlssError::DimensionMismatch {
                reason: "BinomialMeanWiggleFamily generative size mismatch".to_string(),
            }
            .into());
        }
        let mean = gamlss_rowwise_map_result(self.y.len(), |i| {
            let jet = inverse_link_jet_for_inverse_link(&self.link_kind, eta[i] + etaw[i])
                .map_err(|e| format!("fixed-link wiggle inverse-link evaluation failed: {e}"))?;
            Ok(jet.mu)
        })?;
        Ok(GenerativeSpec {
            mean,
            noise: NoiseModel::Bernoulli,
        })
    }
}

#[cfg(test)]
mod exact_frozen_monotonicity_tests {
    use super::*;

    fn frozen_family_and_wiggle_spec() -> (BinomialMeanWiggleFamily, ParameterBlockSpec) {
        let n = 4;
        let p = 3;
        let frozen = Array2::<f64>::zeros((n, p));
        let family = BinomialMeanWiggleFamily {
            y: Array1::zeros(n),
            weights: Array1::ones(n),
            link_kind: InverseLink::Standard(StandardLink::Logit),
            wiggle_knots: Array1::linspace(-1.0, 1.0, 8),
            wiggle_degree: 3,
            policy: gam_runtime::resource::ResourcePolicy::default_library(),
            frozen_warp_design: Some(Arc::new(frozen.clone())),
        };
        let spec = ParameterBlockSpec {
            name: "wiggle".to_string(),
            design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(frozen)),
            offset: Array1::zeros(n),
            penalties: vec![],
            nullspace_dims: vec![],
            initial_log_lambdas: Array1::zeros(0),
            initial_beta: None,
            gauge_priority: 100,
            jacobian_callback: None,
            stacked_design: None,
            stacked_offset: None,
        };
        (family, spec)
    }

    /// A row whose fitted probability rounds to exactly 1 while `y = 0` is a
    /// valid likelihood tail: the expected information `w·μ'²/(μ(1−μ))`
    /// underflows to 0 but the score `∂ℓ/∂q` is finite and far from 0 (probit
    /// `≈ −q`, logit `−1`). The joint gradient assembled from `evaluate`'s
    /// working sets must still equal the central difference of the
    /// log-likelihood that `evaluate` reports, row by row. A `(z = η, w = 0)`
    /// pseudo-response placeholder drops those scores to 0.
    #[test]
    fn saturated_rows_keep_their_score_in_the_joint_gradient() {
        let n = 4;
        let etaw = Array1::from(vec![0.3, -0.5, 9.0, 40.0]);
        for link in [StandardLink::Probit, StandardLink::Logit] {
            let (mut family, wiggle_spec) = frozen_family_and_wiggle_spec();
            family.link_kind = InverseLink::Standard(link);
            let mut eta_spec = wiggle_spec.clone();
            eta_spec.name = "eta".to_string();
            eta_spec.design = DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
                Array2::<f64>::eye(n),
            ));
            let specs = vec![eta_spec, wiggle_spec];
            let states = vec![
                ParameterBlockState {
                    beta: Array1::zeros(n),
                    eta: Array1::zeros(n),
                },
                ParameterBlockState {
                    beta: Array1::zeros(specs[1].design.ncols()),
                    eta: etaw.clone(),
                },
            ];
            let gradient = family
                .exact_newton_joint_gradient_evaluation(&states, &specs)
                .expect("joint gradient")
                .expect("the family supplies a joint gradient")
                .gradient;
            let ll_at = |row: usize, delta: f64| {
                let mut shifted = states.clone();
                shifted[BinomialMeanWiggleFamily::BLOCK_ETA].eta[row] += delta;
                family.evaluate(&shifted).expect("evaluate").log_likelihood
            };
            let h = 1e-5;
            for row in 0..n {
                let fd = (ll_at(row, h) - ll_at(row, -h)) / (2.0 * h);
                let tol = 1e-6 * (1.0 + fd.abs());
                assert!(
                    (gradient[row] - fd).abs() <= tol,
                    "{link:?} row {row} (q = {}): joint gradient {} but the log-likelihood \
                     central difference is {fd}",
                    etaw[row],
                    gradient[row],
                );
            }
            // NON-VACUITY: the saturated rows carry a real score.
            assert!(gradient[3].abs() > 0.5, "{link:?}: q = 40 row score {}", gradient[3]);
        }
    }

    /// The two blocks' COEFFICIENT COORDINATES, as this family answers for them
    /// (gam#2748), at the probe state `pre_fit_coefficient_coordinates` builds:
    /// warm start or zeros, at RAW block width.
    ///
    /// The warp coordinate is structural and the mean coordinate is not, and
    /// nothing declares that twice — `block_coefficient_coordinate`'s default
    /// derives it from `block_linear_constraints`, the very hook a
    /// reparameterisation would misread. So this test pins the DERIVATION
    /// against the constraint beside it: if the cone ever moves off the wiggle
    /// block, or onto the eta block, the declaration moves with it and this test
    /// keeps holding for the right reason rather than by coincidence.
    #[test]
    fn the_warp_coordinate_is_structural_and_the_mean_coordinate_is_not_2748() {
        let (family, wiggle_spec) = frozen_family_and_wiggle_spec();
        let n = family.y.len();
        let p_eta = 2;
        let mut eta_spec = wiggle_spec.clone();
        eta_spec.name = "eta".to_string();
        eta_spec.design = DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
            Array2::<f64>::zeros((n, p_eta)),
        ));
        let specs = [eta_spec, wiggle_spec];
        let states: Vec<ParameterBlockState> = specs
            .iter()
            .map(|spec| ParameterBlockState {
                beta: Array1::zeros(spec.design.ncols()),
                eta: Array1::zeros(n),
            })
            .collect();

        for (index, spec) in specs.iter().enumerate() {
            let cone = family
                .block_linear_constraints(&states, index, spec)
                .expect("constraint query at the probe state");
            let coordinate = family.block_coefficient_coordinate(&states, index, spec);
            assert_eq!(
                coordinate.is_structural(),
                cone.is_some(),
                "block '{}' declares coordinate {coordinate:?} while its cone is {}: the \
                 declaration and the constraint it is about must be one statement",
                spec.name,
                if cone.is_some() { "present" } else { "absent" },
            );
        }

        // NON-VACUITY: the pair must actually differ, or the loop above would
        // pass on a family that answered the same way for both blocks.
        assert!(
            family
                .block_coefficient_coordinate(
                    &states,
                    BinomialMeanWiggleFamily::BLOCK_WIGGLE,
                    &specs[1]
                )
                .is_structural(),
            "the monotone warp coordinate carries the beta_w >= 0 cone",
        );
        assert_eq!(
            family.block_coefficient_coordinate(
                &states,
                BinomialMeanWiggleFamily::BLOCK_ETA,
                &specs[0]
            ),
            gam_problem::CoefficientCoordinate::Spanning,
            "the mean block is an ordinary basis and must stay reparameterisable",
        );
    }

    #[test]
    fn frozen_warp_keeps_exact_nonnegative_i_spline_cone() {
        let (family, spec) = frozen_family_and_wiggle_spec();
        let constraints = family
            .block_linear_constraints(&[], BinomialMeanWiggleFamily::BLOCK_WIGGLE, &spec)
            .expect("frozen constraint construction")
            .expect("wiggle block must be constrained")
            .to_dense()
            .expect("wiggle cone is a small dense system");
        assert_eq!(constraints.a, Array2::<f64>::eye(3));
        assert_eq!(constraints.b, Array1::<f64>::zeros(3));

        let solver_slop = Array1::from_vec(vec![
            -0.5 * gam_solve::pirls::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL,
            0.2,
            0.0,
        ]);
        let projected = family
            .post_update_block_beta(
                &[],
                BinomialMeanWiggleFamily::BLOCK_WIGGLE,
                &spec,
                solver_slop,
            )
            .expect("active-set slop projects onto the exact cone");
        assert_eq!(projected[0], 0.0);

        let material_violation = Array1::from_vec(vec![
            -2.0 * gam_solve::pirls::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL,
            0.2,
            0.0,
        ]);
        assert!(
            family
                .post_update_block_beta(
                    &[],
                    BinomialMeanWiggleFamily::BLOCK_WIGGLE,
                    &spec,
                    material_violation,
                )
                .is_err(),
            "a material negative I-spline coefficient must be rejected"
        );
    }

    /// WHY THE OUTER `[rho, psi]` SEARCH MUST RUN ON THE FROZEN ARM (gam#2748).
    ///
    /// The exact-joint spatial driver used to hand its outer evaluator this
    /// family with `frozen_warp_design = None`, while the baseline it starts from
    /// and the refit it mints are both the FROZEN arm. Two properties separate
    /// them, and both are read straight off the likelihood rows, whose curvature
    /// in the mean predictor is `coeff_eta = m2*a^2 + m1*b` with `a = dq/dq0`,
    /// `b = d2q/dq0^2`.
    ///
    /// **Convexity.** Frozen, `a = 1` and `b = 0` for every row, so `coeff_eta`
    /// collapses to `m2 = w*mu*(1-mu) >= 0` and the joint Hessian is
    /// `[X B_perp]' diag(m2) [X B_perp] + S`, positive semidefinite by
    /// construction. Dynamic, `b = B''(q0)*beta_w` is signed and `m1 = mu - y` is
    /// signed, so `coeff_eta` goes NEGATIVE on real rows — the arm is genuinely
    /// indefinite, which is what `resolvable_negative_curvature=true` on every
    /// seed of `papuan_oce4_matern_k6` was.
    ///
    /// **psi-independence.** The driver declares
    /// `CustomFamilyHyperLayout::new(vec![eta_derivs, Vec::new()], ..)`, i.e. that
    /// the wiggle block's design does not move with psi. Frozen, `block_geometry`
    /// returns the same matrix whatever the eta state is, so that is exactly
    /// true. Dynamic, it returns `B(eta)` and moves — so the declaration was
    /// false and the analytic outer gradient was missing
    /// `dB/dpsi = B'(eta)*(dX/dpsi)*beta`.
    ///
    /// Asserted here rather than argued in a comment, and asserted as a PAIR so
    /// neither half can pass by the fixture going quiet.
    #[test]
    fn the_frozen_arm_is_convex_and_psi_independent_and_the_dynamic_arm_is_neither_2748() {
        let n = 64;
        let knots = Array1::linspace(-3.0, 3.0, 10);
        let degree = 3;
        let dynamic = BinomialMeanWiggleFamily {
            y: Array1::from_shape_fn(n, |i| if i % 2 == 0 { 1.0 } else { 0.0 }),
            weights: Array1::ones(n),
            link_kind: InverseLink::Standard(StandardLink::Logit),
            wiggle_knots: knots.clone(),
            wiggle_degree: degree,
            policy: gam_runtime::resource::ResourcePolicy::default_library(),
            frozen_warp_design: None,
        };
        // An index that spans the knot range, and a SUPERCRITICAL warp: every
        // coefficient positive and large enough that `max_i B'(q0)_i . beta_w`
        // exceeds one, which is the regime `papuan_oce4_matern_k6` sits in
        // (`max_warp_slope` 4.5-9.0 on every pass of its baseline loop).
        let q0 = Array1::linspace(-2.5, 2.5, n);
        let basis_width = dynamic
            .wiggle_design(q0.view())
            .expect("value basis at the probe index")
            .ncols();
        let beta_w = Array1::from_elem(basis_width, 1.5);

        let states_at = |eta: Array1<f64>| {
            vec![
                ParameterBlockState {
                    beta: Array1::zeros(1),
                    eta,
                },
                ParameterBlockState {
                    beta: beta_w.clone(),
                    eta: Array1::zeros(n),
                },
            ]
        };
        // The smallest curvature any row gives the mean predictor.
        let least_mean_curvature = |family: &BinomialMeanWiggleFamily| {
            family
                .likelihood_rows(&states_at(q0.clone()), 0)
                .expect("rows")
                .rows
                .iter()
                .map(|row| row.gradient_hessian().1[0][0])
                .fold(f64::MAX, f64::min)
        };
        let steepest = dynamic
            .wiggle_dq_dq0(q0.view(), beta_w.view())
            .expect("warp slope")
            .fold(f64::MIN, |most, &slope| most.max(slope));
        assert!(
            steepest > 1.0,
            "NON-VACUITY: the fixture must be in the supercritical warp regime, else the \
             dynamic arm has nothing to be non-convex about (max dq/dq0 = {steepest})",
        );
        let dynamic_min_coeff = least_mean_curvature(&dynamic);
        assert!(
            dynamic_min_coeff < 0.0,
            "the dynamic arm's own eta row coefficient must go negative -- that IS the \
             indefiniteness the outer search could not solve through (min = {dynamic_min_coeff:.6e})"
        );

        // The frozen arm, on the same data and the same warp.
        let frozen_basis = dynamic
            .wiggle_design(q0.view())
            .expect("frozen basis is the value basis at the frozen index");
        let frozen = BinomialMeanWiggleFamily {
            frozen_warp_design: Some(Arc::new(frozen_basis.clone())),
            ..dynamic.clone()
        };
        let frozen_min_coeff = least_mean_curvature(&frozen);
        assert!(
            frozen_min_coeff >= 0.0,
            "frozen, every row coefficient is `m2 = w*mu*(1-mu) >= 0`, so the joint Hessian \
             is a Gram plus penalties (min = {frozen_min_coeff:.6e})"
        );

        // psi-independence: `block_geometry` is a constant function of the eta
        // state when frozen, and is not when dynamic.
        let spec = ParameterBlockSpec {
            name: "wiggle".to_string(),
            design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
                frozen_basis.clone(),
            )),
            offset: Array1::zeros(n),
            penalties: vec![],
            nullspace_dims: vec![],
            initial_log_lambdas: Array1::zeros(0),
            initial_beta: None,
            gauge_priority: 100,
            jacobian_callback: None,
            stacked_design: None,
            stacked_offset: None,
        };
        let shifted = &q0 + 0.75;
        let geometry_of = |fam: &BinomialMeanWiggleFamily, eta: Array1<f64>| {
            fam.block_geometry(&states_at(eta), &spec)
                .expect("wiggle block geometry")
                .0
                .to_dense()
        };
        let frozen_here = geometry_of(&frozen, q0.clone());
        let frozen_there = geometry_of(&frozen, shifted.clone());
        assert_eq!(
            frozen_here, frozen_there,
            "frozen, the wiggle geometry does not move with the index, which is what the \
             driver's `vec![eta_derivs, Vec::new()]` psi layout asserts"
        );
        let dynamic_here = geometry_of(&dynamic, q0.clone());
        let dynamic_there = geometry_of(&dynamic, shifted);
        assert_ne!(
            dynamic_here, dynamic_there,
            "NON-VACUITY: dynamic, it MUST move -- otherwise the psi-layout claim would have \
             been true on that arm too and there would be nothing to repair"
        );
    }
    /// The third derivative of [`mean_wiggle_loss`] along `z` by the strongest
    /// hand factorization known: the entries it can move, by Taylor order.
    #[inline(never)]
    fn hand_third(row: &MeanWiggleRow, z: &[f64; 5]) -> [f64; 6] {
        let ([a, b, c, _], [m1, m2, m3, _]) = (row.warp, row.loss);
        let [xi, w0, w1, w2, _] = *z;
        let (q_u, a_u, b_u) = (a * xi + w0, b * xi + w1, c * xi + w2);
        let ww_bb = m3 * q_u;
        let eta_w_b = ww_bb * a + m2 * a_u;
        [
            eta_w_b * a + m2 * (a * a_u + q_u * b) + m1 * b_u,
            eta_w_b,
            m2 * (a * xi + q_u),
            m1 * xi,
            ww_bb,
            m2 * xi,
        ]
    }

    /// The fourth derivative along `u` and `v` by the strongest hand
    /// factorization known.
    #[inline(never)]
    fn hand_fourth(row: &MeanWiggleRow, u: &[f64; 5], v: &[f64; 5]) -> [f64; 9] {
        let ([a, b, c, d], [m1, m2, m3, m4]) = (row.warp, row.loss);
        let ([xi_u, u0, u1, u2, u3], [xi_v, v0, v1, v2, v3]) = (*u, *v);
        let xi_uv = xi_u * xi_v;
        let (q_u, a_u, b_u) = (a * xi_u + u0, b * xi_u + u1, c * xi_u + u2);
        let (q_v, a_v, b_v) = (a * xi_v + v0, b * xi_v + v1, c * xi_v + v2);
        let q_uv = b * xi_uv + u1 * xi_v + v1 * xi_u;
        let a_uv = c * xi_uv + u2 * xi_v + v2 * xi_u;
        let b_uv = d * xi_uv + u3 * xi_v + v3 * xi_u;
        let ww_bb = m4 * q_u * q_v + m3 * q_uv;
        let ww_db = m3 * (xi_u * q_v + xi_v * q_u);
        let ww_ddb = m2 * xi_uv;
        let eta_w_b = ww_bb * a + m3 * (a_u * q_v + a_v * q_u) + m2 * a_uv;
        [
            eta_w_b * a
                + m3 * (a * (q_u * a_v + q_v * a_u) + q_u * q_v * b)
                + m2 * (a * a_uv + 2.0 * a_u * a_v + q_uv * b + q_u * b_v + q_v * b_u)
                + m1 * b_uv,
            eta_w_b,
            ww_db * a + m3 * q_u * q_v + m2 * (q_uv + a_u * xi_v + a_v * xi_u),
            ww_ddb * a + m2 * (q_u * xi_v + q_v * xi_u),
            m1 * xi_uv,
            ww_bb,
            ww_db,
            ww_ddb,
            2.0 * ww_ddb,
        ]
    }

    #[inline(never)]
    fn row_third(row: &MeanWiggleRow, z: &[f64; 5]) -> [f64; 6] {
        let t = row.third(z);
        [t[0][0], t[0][1], t[0][2], t[0][3], t[1][1], t[1][2]]
    }

    #[inline(never)]
    fn row_fourth(row: &MeanWiggleRow, u: &[f64; 5], v: &[f64; 5]) -> [f64; 9] {
        let t = row.fourth(u, v);
        [
            t[0][0], t[0][1], t[0][2], t[0][3], t[0][4], t[1][1], t[1][2], t[1][3], t[2][2],
        ]
    }

    /// The row's third and fourth derivatives against the hand factorizations
    /// they replaced, in value and in speed (#932). The entries that
    /// `TAYLOR_ORDER` rules out are exactly zero.
    #[test]
    fn mean_wiggle_rows_match_and_are_not_slower_than_hand_932() {
        let mut state = 0x9324_BA7C_u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        let mut draw = || {
            let row = MeanWiggleRow {
                warp: std::array::from_fn(|_| next()),
                loss: std::array::from_fn(|_| next()),
            };
            let u: [f64; 5] = std::array::from_fn(|_| next());
            let v: [f64; 5] = std::array::from_fn(|_| next());
            (row, u, v)
        };
        let agree = |derived: &[f64], hand: &[f64]| {
            for (channel, (derived, hand)) in derived.iter().zip(hand).enumerate() {
                assert!(
                    (derived - hand).abs() <= 1e-13,
                    "channel {channel}: derived {derived:e}, hand {hand:e}"
                );
            }
        };
        let order = MeanWiggleRow::TAYLOR_ORDER;
        for _ in 0..500 {
            let (row, u, v) = draw();
            agree(&row_third(&row, &u), &hand_third(&row, &u));
            agree(&row_fourth(&row, &u, &v), &hand_fourth(&row, &u, &v));
            let along = [row.gradient_hessian().1, row.third(&u), row.fourth(&u, &v)];
            for (directions, matrix) in (0i32..).zip(along) {
                for c in 0..5 {
                    for d in 0..5 {
                        assert_eq!(matrix[c][d], matrix[d][c]);
                        assert!(order[c] + order[d] <= directions || matrix[c][d] == 0.0);
                    }
                }
            }
        }

        if cfg!(debug_assertions) {
            return;
        }
        use gam_math::paired_timing::{SpeedGate, batched, paired_interleaved};
        let (row, u, v) = draw();
        let nudged = |nudge: f64| {
            let mut row = row;
            row.loss[0] += nudge;
            row
        };
        let mut gate = SpeedGate::open("MEAN-WIGGLE-ROW-932");
        let third = paired_interleaved(
            15,
            3_000,
            0x9320_3C03,
            batched(64, |nudge| row_third(&nudged(nudge), &u).iter().sum()),
            batched(64, |nudge| hand_third(&nudged(nudge), &u).iter().sum()),
        );
        gate.not_slower("third", &third, "derived", "strongest_hand");
        let fourth = paired_interleaved(
            15,
            1_500,
            0x9320_3C04,
            batched(64, |nudge| row_fourth(&nudged(nudge), &u, &v).iter().sum()),
            batched(64, |nudge| hand_fourth(&nudged(nudge), &u, &v).iter().sum()),
        );
        gate.not_slower("fourth", &fourth, "derived", "strongest_hand");
        gate.finish();
    }
}
