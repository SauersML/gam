// Real concern-organized submodule of the gamlss family stack.
// Cross-module items are re-exported flat through the parent (`gamlss.rs`),
// so `use super::*;` makes the sibling-concern symbols this module references
// resolve through the parent namespace.
use super::*;

use crate::gamlss::channel_rows::dot;
use gam_row_macros::row_program;

/// A binomial response with a learned link, `g(μ) = q = η + h(η)` for the warp `h` of a
/// [`CentredWarp`]. The index `η` and the warp are solved for together, so the warp's columns
/// move with the index.
#[derive(Clone)]
pub struct BinomialMeanWiggleFamily {
    pub y: Array1<f64>,
    pub weights: Array1<f64>,
    pub link_kind: InverseLink,
    pub warp: CentredWarp,
    /// The memory policy of the designs that the length scales move.
    pub policy: gam_runtime::resource::ResourcePolicy,
    /// Whether the joint Hessian takes `q` as straight in the coefficients. See
    /// [`CustomFamily::criterion_curvature_family`].
    pub(crate) straight: bool,
}

/// The least squares model of a fit's rows in its linear predictor.
pub struct WorkingRows {
    /// What the working response lies above the predictor by.
    pub missed: Array1<f64>,
    pub weights: Array1<f64>,
}

impl MonotoneWiggleFamily for BinomialMeanWiggleFamily {
    fn wiggle_knots(&self) -> &Array1<f64> {
        self.warp.knots()
    }

    fn wiggle_degree(&self) -> usize {
        self.warp.degree()
    }

    fn wiggle_basiswith_options(
        &self,
        q0: ArrayView1<'_, f64>,
        options: BasisOptions,
    ) -> Result<Array2<f64>, String> {
        self.warp.basis(q0, options.derivative_order)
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
    /// Whether the matrices leave out `ℓ′∇²q`.
    straight: bool,
}

impl MeanWiggleRow {
    /// `∇²q z`.
    fn slope_along(&self, z: &[f64; 5]) -> [f64; 5] {
        [self.warp[1] * z[0] + z[2], 0.0, z[0], 0.0, 0.0]
    }
}

/// `Σ w (l rᵀ + r lᵀ)` over `(w, l, r)`.
fn symmetric_products<const N: usize>(terms: [(f64, [f64; 5], [f64; 5]); N]) -> [[f64; 5]; 5] {
    let entry = |c: usize, d: usize| terms.iter().map(|(w, l, r)| w * (l[c] * r[d] + r[c] * l[d])).sum();
    std::array::from_fn(|c| std::array::from_fn(|d| entry(c, d)))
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

    /// `G = ℓ″ ∇q ∇qᵀ` and its derivatives.
    fn straight(&self, along: &[&[f64; 5]]) -> Option<[[f64; 5]; 5]> {
        if !self.straight {
            return None;
        }
        let ([d1, _, d3, _], [_, m2, m3, m4]) = (self.warp, self.loss);
        let slope = [d1, 1.0, 0.0, 0.0, 0.0];
        Some(match *along {
            [] => symmetric_products([(0.5 * m2, slope, slope)]),
            [z] => symmetric_products([
                (0.5 * m3 * dot(&slope, z), slope, slope),
                (m2, self.slope_along(z), slope),
            ]),
            [z, w, ..] => {
                let (q_z, q_w) = (dot(&slope, z), dot(&slope, w));
                let (slope_z, slope_w) = (self.slope_along(z), self.slope_along(w));
                let both = z[0] * w[0];
                let slope_zw = [d3 * both + z[0] * w[3] + z[3] * w[0], 0.0, 0.0, both, 0.0];
                symmetric_products([
                    (0.5 * (m4 * q_z * q_w + m3 * dot(z, &slope_w)), slope, slope),
                    (m3 * q_z, slope_w, slope),
                    (m3 * q_w, slope_z, slope),
                    (m2, slope_zw, slope),
                    (m2, slope_z, slope_w),
                ])
            }
        })
    }
}

impl ChannelRowFamily<5> for BinomialMeanWiggleFamily {
    type Row = MeanWiggleRow;
    const PREDICTORS: usize = 1;

    fn likelihood_rows(
        &self,
        block_states: &[ParameterBlockState],
        directions: usize,
    ) -> Result<LikelihoodRows<MeanWiggleRow>, String> {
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
        let (basis, warp) = self.wiggle_taylor(eta.view(), betaw.view(), directions + 2)?;
        let rows = (0..n).into_par_iter().map(|i| {
            let q = eta[i] + etaw[i];
            Ok(MeanWiggleRow {
                warp: warp[i],
                loss: self.loss_derivatives(self.y[i], self.weights[i], q, directions == 2)?,
                straight: self.straight,
            })
        });
        Ok(LikelihoodRows {
            rows: rows.collect::<Result<_, String>>()?,
            basis,
        })
    }
}

impl BinomialMeanWiggleFamily {
    pub const BLOCK_ETA: usize = 0;
    pub(crate) const BLOCK_WIGGLE: usize = 1;

    /// The rows in the index at `states`, with the warp held as it is there. The weights are the
    /// expected ones, which no link makes negative. A row without information has weight zero.
    pub(crate) fn index_rows(&self, states: &[ParameterBlockState]) -> Result<WorkingRows, String> {
        validate_block_count::<GamlssError>("BinomialMeanWiggleFamily", 2, states.len())?;
        let index = &states[Self::BLOCK_ETA].eta;
        let warp = &states[Self::BLOCK_WIGGLE].beta;
        let slopes = self.wiggle_dq_dq0(index.view(), warp.view())?;
        let q = index + &self.wiggle_design(index.view())?.dot(warp);
        let rows = (0..self.y.len()).into_par_iter().map(|i| {
            let jet = inverse_link_jet_for_inverse_link(&self.link_kind, q[i])
                .map_err(|e| format!("a learned link's inverse at row {i}: {e}"))?;
            let slope = jet.d1 * slopes[i];
            let weight = self.weights[i] * slope * slope / (jet.mu * (1.0 - jet.mu));
            Ok(if weight.is_finite() && weight > 0.0 {
                ((self.y[i] - jet.mu) / slope, weight)
            } else {
                (0.0, 0.0)
            })
        });
        let (missed, weights): (Vec<f64>, Vec<f64>) =
            rows.collect::<Result<Vec<_>, String>>()?.into_iter().unzip();
        Ok(WorkingRows { missed: missed.into(), weights: weights.into() })
    }

    /// Derivatives one to four of a row's loss in the index, at index `q`. The
    /// fourth is there only if `fourth` asks for it.
    pub(crate) fn loss_derivatives(
        &self,
        y: f64,
        weight: f64,
        q: f64,
        fourth: bool,
    ) -> Result<[f64; 4], String> {
        let jet = inverse_link_jet_for_inverse_link(&self.link_kind, q)
            .map_err(|e| format!("fixed-link wiggle inverse-link evaluation failed: {e}"))?;
        let jet = [jet.mu, jet.d1, jet.d2, jet.d3];
        binomial_neglog_q_derivative_stack(y, weight, q, jet, &self.link_kind, fourth)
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
}

impl CustomFamily for BinomialMeanWiggleFamily {
    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        true
    }

    /// The row Hessian is `ℓ″ ∇q ∇qᵀ + ℓ′ ∇²q`. The second part, the bending of `q` in the index
    /// and the warp, has the sign of the row's residual. It can cancel the first at the mode, but
    /// not in a neighbourhood of it: the loss keeps rising there, and a determinant of the sum
    /// falls without limit while the integral it stands for does not (gam#2748). The criterion
    /// therefore reads the first part alone. That part is never negative for the log-concave
    /// links (all but cauchit), and for cauchit it is what a fit with the link fixed at `q` has.
    fn criterion_curvature_family(&self) -> Option<Self> {
        Some(Self { straight: true, ..self.clone() })
    }

    fn block_linear_constraints(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        spec: &ParameterBlockSpec,
    ) -> Result<Option<ConstraintSet>, String> {
        // An empty set of states makes no claim about the blocks: the bound needs none.
        if !block_states.is_empty() {
            validate_block_count::<GamlssError>("BinomialMeanWiggleFamily", 2, block_states.len())?;
        }
        if block_idx != Self::BLOCK_WIGGLE {
            return Ok(None);
        }
        let bound = self.warp.never_falling();
        if bound.a.ncols() != spec.design.ncols() {
            return Err(GamlssError::DimensionMismatch {
                reason: format!(
                    "the warp has {} coefficients but its block has {} columns",
                    bound.a.ncols(),
                    spec.design.ncols()
                ),
            }
            .into());
        }
        Ok(Some(ConstraintSet::Dense(bound)))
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
        let dq_dq0 = self.wiggle_dq_dq0(eta.view(), betaw.view())?;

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
            let [fisher, ..] = binomial_expected_q_information(
                wi,
                q,
                &self.link_kind,
                jet.mu,
                jet.d1,
                jet.d2,
                jet.d3,
                false,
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
        //
        // The warp's columns move with the index. `specs` keep them at the starting index, so
        // its score goes through the columns at these states.
        let eval = self.evaluate(block_states)?;
        let mut specs = specs.to_vec();
        let warp = self.block_geometry(block_states, &specs[Self::BLOCK_WIGGLE])?;
        specs[Self::BLOCK_WIGGLE].design = warp.0;
        gamlss_joint_gradient_from_working_sets(&eval, &specs, block_states).map(Some)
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
        let x = self.wiggle_design(eta.view())?;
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

    design_motion_hooks!();
}

#[cfg(test)]
mod learned_link_tests {
    use super::*;

    fn family_and_wiggle_spec() -> (BinomialMeanWiggleFamily, ParameterBlockSpec) {
        let n = 4;
        let knots = gam_terms::basis::monotone_warp_knots(-1.0, 1.0, 4, 3).expect("knots");
        let warp = CentredWarp::new(&knots, 4).expect("warp");
        let design = warp.basis(Array1::zeros(n).view(), 0).expect("warp basis");
        let family = BinomialMeanWiggleFamily {
            y: Array1::zeros(n),
            weights: Array1::ones(n),
            link_kind: InverseLink::Standard(StandardLink::Logit),
            warp,
            policy: gam_runtime::resource::ResourcePolicy::default_library(),
            straight: false,
        };
        let spec = ParameterBlockSpec {
            name: "wiggle".to_string(),
            design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(design)),
            offset: Array1::zeros(n),
            ..ParameterBlockSpec::defaults()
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
            let (mut family, wiggle_spec) = family_and_wiggle_spec();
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
    /// (gam#2748), at the blocks' seeded coefficients:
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
        let (family, wiggle_spec) = family_and_wiggle_spec();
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
            "the warp coordinate carries the bound that keeps the link from falling",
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

    /// Rows with two directions, all entries between -1 and 1.
    fn random_rows() -> impl FnMut() -> (MeanWiggleRow, [f64; 5], [f64; 5]) {
        let mut state = 0x9324_BA7C_u64;
        let mut next = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        move || {
            let row = MeanWiggleRow {
                warp: std::array::from_fn(|_| next()),
                loss: std::array::from_fn(|_| next()),
                straight: false,
            };
            let u: [f64; 5] = std::array::from_fn(|_| next());
            let v: [f64; 5] = std::array::from_fn(|_| next());
            (row, u, v)
        }
    }

    /// The curvature the criterion reads, and its derivatives, are the row's less those of
    /// `ℓ′ ∇²q`. The derivatives of `q` are the row's own at the loss `ℓ(q) = q`.
    #[test]
    fn the_criterion_leaves_out_the_bending_of_the_predictor_alone_2748() {
        let mut draw = random_rows();
        for _ in 0..500 {
            let (mut row, u, v) = draw();
            assert!(row.straight(&[]).is_none(), "the likelihood's own rows are whole");
            row.straight = true;
            let [m1, m2, m3, _] = row.loss;
            let predictor = MeanWiggleRow { loss: [1.0, 0.0, 0.0, 0.0], ..row };
            let (slope, bending) = predictor.gradient_hessian();
            let (bending_u, bending_v) = (predictor.third(&u), predictor.third(&v));
            let (q_u, q_v) = (dot(&slope, &u), dot(&slope, &v));
            let q_uv = dot(&u, &bending.map(|line| dot(&line, &v)));
            let orders = [
                (row.straight(&[]), row.gradient_hessian().1, vec![(m1, bending)]),
                (row.straight(&[&u]), row.third(&u), vec![(m2 * q_u, bending), (m1, bending_u)]),
                (
                    row.straight(&[&u, &v]),
                    row.fourth(&u, &v),
                    vec![
                        (m3 * q_u * q_v + m2 * q_uv, bending),
                        (m2 * q_u, bending_v),
                        (m2 * q_v, bending_u),
                        (m1, predictor.fourth(&u, &v)),
                    ],
                ),
            ];
            for (directions, (straight, whole, bent)) in orders.into_iter().enumerate() {
                let straight = straight.expect("a straight row");
                for c in 0..5 {
                    for d in 0..5 {
                        let bent: f64 = bent.iter().map(|(weight, part)| weight * part[c][d]).sum();
                        let (got, want) = (straight[c][d], whole[c][d] - bent);
                        assert!(
                            (got - want).abs() <= 1e-13,
                            "{directions} directions, entry {c}, {d}: {got:e} against {want:e}"
                        );
                    }
                }
            }
        }
    }

    /// One walk over the rows gives each pair the trace that its two operators give, for the whole
    /// rows, for those of the criterion, and with rows outside the sample.
    #[test]
    fn one_walk_over_the_rows_answers_the_traces_of_every_pair() {
        use crate::gamlss::channel_rows::SharedChannels;
        use gam_problem::HyperOperator;
        let mut draw = random_rows();
        for straight in [false, true] {
            let rows: Vec<MeanWiggleRow> =
                (0..60).map(|_| MeanWiggleRow { straight, ..draw().0 }).collect();
            let row = |i: usize| Ok::<_, String>(rows[i]);
            let mut matrix =
                |lines: usize, columns: usize| Array2::from_shape_fn((lines, columns), |_| draw().1[0]);
            let block = SharedDesign::new(matrix(60, 3));
            let wiggle = (0..4).map(|_| matrix(60, 4)).collect();
            let channels = SharedChannels::new(vec![block], wiggle);
            let (factor, second_modes, directions) = (matrix(7, 5), matrix(7, 6), matrix(7, 3));
            let sample = matrix(60, 1).column(0).mapv(|value| value.max(0.0));
            let pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];
            let traces = channels
                .second_correction_traces::<5, MeanWiggleRow>(
                    &factor,
                    &second_modes,
                    &directions,
                    &pairs,
                    Some(&sample),
                    row,
                )
                .expect("the traces of all pairs");
            let modes: Vec<Array1<f64>> =
                second_modes.columns().into_iter().map(|mode| mode.to_owned()).collect();
            let both = pairs
                .map(|(a, b)| (directions.column(a).to_owned(), directions.column(b).to_owned()));
            let first = channels
                .hessians_along::<5, MeanWiggleRow>(&modes, Some(&sample), row)
                .expect("the drifts along the second modes");
            let second = channels
                .hessians_along_both::<5, MeanWiggleRow>(&both, Some(&sample), row)
                .expect("the drifts along both directions");
            for (index, (first, second)) in first.iter().zip(&second).enumerate() {
                let parts = [first, second].map(|part| part.trace_projected_factor(&factor));
                let expected: f64 = parts.iter().sum();
                let scale = parts[0].abs() + parts[1].abs();
                assert!(scale > 0.0, "pair {index} compares nothing");
                assert!(
                    (traces[index] - expected).abs() <= 1e-10 * scale,
                    "straight {straight}, pair {index}: {:e} for {expected:e}",
                    traces[index]
                );
            }
        }
    }

    /// The row's third and fourth derivatives against the hand factorizations
    /// they replaced, in value and in speed (#932). The entries that
    /// `TAYLOR_ORDER` rules out are exactly zero.
    #[test]
    fn mean_wiggle_rows_match_and_are_not_slower_than_hand_932() {
        let mut draw = random_rows();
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
