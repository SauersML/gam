// Real concern-organized submodule of the gamlss family stack.
// Cross-module items are re-exported flat through the parent (`gamlss.rs`),
// so `use super::*;` makes the sibling-concern symbols this module references
// resolve through the parent namespace.
use super::*;
use gam_problem::HyperOperator;

#[derive(Clone)]
pub struct BinomialLocationScaleFamily {
    pub y: Array1<f64>,
    pub weights: Array1<f64>,
    pub link_kind: InverseLink,
    pub threshold_design: Option<DesignMatrix>,
    pub log_sigma_design: Option<DesignMatrix>,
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

impl BinomialLocationScaleFamily {
    pub(crate) const BLOCK_T: usize = 0;
    pub const BLOCK_LOG_SIGMA: usize = 1;

    /// The rows of the expected joint information at `block_states`, deep enough for its
    /// derivatives along up to `directions` coefficient directions.
    pub(crate) fn information_rows(
        &self,
        block_states: &[ParameterBlockState],
        directions: usize,
    ) -> Result<LikelihoodRows<BinomialLsInformationRow>, String> {
        let core = self.core(block_states)?;
        let rows = (0..self.y.len()).into_par_iter().map(|i| {
            let q0 = core.q0[i];
            let stack = binomial_expected_q_information(
                self.weights[i],
                q0,
                &self.link_kind,
                core.mu[i],
                core.dmu_dq[i],
                core.d2mu_dq2[i],
                core.d3mu_dq3[i],
                directions > 2,
            )
            .map_err(|error| format!("binomial location-scale row {i}: {error}"))?;
            Ok(BinomialLsInformationRow { q0, inv_sigma: core.sigma[i].recip(), stack })
        });
        Ok(LikelihoodRows {
            rows: rows.collect::<Result<_, String>>()?,
            basis: Vec::new(),
        })
    }

    fn core(&self, block_states: &[ParameterBlockState]) -> Result<BinomialLocationScaleCore, String> {
        validate_block_count::<GamlssError>("BinomialLocationScaleFamily", 2, block_states.len())?;
        binomial_location_scale_core(
            &self.y,
            &self.weights,
            &block_states[Self::BLOCK_T].eta,
            &block_states[Self::BLOCK_LOG_SIGMA].eta,
            None,
            &self.link_kind,
        )
    }
}

impl ChannelRowFamily<2> for BinomialLocationScaleFamily {
    type Row = BinomialLsRow;
    const PREDICTORS: usize = 2;

    fn likelihood_rows(
        &self,
        block_states: &[ParameterBlockState],
        directions: usize,
    ) -> Result<LikelihoodRows<BinomialLsRow>, String> {
        let core = self.core(block_states)?;
        let rows = (0..self.y.len()).into_par_iter().map(|i| {
            Ok(BinomialLsRow {
                q0: core.q0[i],
                inv_sigma: core.sigma[i].recip(),
                loss: core.loss_derivatives(
                    i,
                    self.y[i],
                    self.weights[i],
                    core.q0[i],
                    &self.link_kind,
                    directions == 2,
                )?,
            })
        });
        Ok(LikelihoodRows {
            rows: rows.collect::<Result<_, String>>()?,
            basis: Vec::new(),
        })
    }
}

impl crate::custom_family::JeffreysThirdInformationDerivative for BinomialLocationScaleFamily {
    /// `{D³I[u, v, e_a]}` of the expected joint information the Jeffreys term reads (#2677).
    fn third_directional_all_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        let designs = likelihood_rows::predictor_designs(self, specs)?;
        let rows = self.information_rows(block_states, 3)?;
        let channels = rows.channels(&designs)?;
        let axes = channels.hessians_along_both_and_each::<2, _>(
            d_beta_u_flat,
            d_beta_v_flat,
            &rows.rows,
        )?;
        Ok(Some(axes.iter().map(RowCoeffOperator::to_dense).collect()))
    }
}

impl crate::custom_family::JeffreysArming for BinomialLocationScaleFamily {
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

impl CustomFamily for BinomialLocationScaleFamily {
    // The self-limiting Jeffreys/Firth curvature bounds a coefficient the data do
    // not, but it is armed only when the unarmed fit proves it is needed (#979).
    // The threshold/log-σ map `q = −η_t/σ` has an exact likelihood gauge
    // (`δη_t = η_t, δη_ls = 1` gives `q̇ = 0`) whenever the log-σ span contains
    // the constant. The term builders remove that constant from the log-σ
    // design (`binomial_log_sigma_gauge_spec`, #3879), so on a fitted model the
    // gauge is outside the coefficient span and the expected information is not
    // singular along it. Which span the armed refit uses is open in the #932
    // audit's constrained Firth/Jeffreys row.
    fn joint_jeffreys_term_required(&self) -> bool {
        self.jeffreys_armed
    }

    /// The Binomial location-scale joint Hessian depends on β because the
    /// Hessian blocks are functions of q = -t/σ and the link derivatives,
    /// all of which change when β_t or β_{log σ} move.
    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        true
    }

    // OUTER-REML CURVATURE: use the OBSERVED joint Hessian (the trait default),
    // NOT the EXPECTED (Fisher) information (#1607, Cluster 2 — gamlss batched
    // gradient). The outer LAML criterion the value path evaluates is
    // `½ log|H + S_λ (+ H_Φ)|`, and its analytic ρ-gradient contracts that same
    // operator's inverse `K` against the mode-response drift `dH/dβ[v_k]`, where
    // `v_k = ∂β̂/∂ρ_k`. But `β̂(ρ)` is the stationary point of the inner
    // penalized (Firth-augmented) objective, so implicit differentiation of the
    // inner score `∇_β L(β̂,ρ)=0` gives `v_k = −(∇²_β L)⁻¹ A_k β̂` with `∇²_β L`
    // the OBSERVED penalized Hessian — the SAME object the inner exact-Newton
    // solve and the value's logdet use. Overriding this with the EXPECTED
    // information makes the mode-response solve (and the Jeffreys `H_Φ` drift it
    // feeds) differentiate a DIFFERENT operator than the value, so the finite
    // difference of the cost — which sees the true observed-Hessian `β̂` motion —
    // disagreed with the analytic gradient by ~1% (logdet trace) and ~5.5% (with
    // the Jeffreys curvature), exactly the batched-gradient FD mismatch. Falling
    // back to the observed joint Hessian keeps value, gradient, and mode-response
    // on one operator (matching the survival/NB/Gamma location-scale families),
    // so the analytic outer gradient is the exact derivative of the cost it
    // reports. The expected `information_rows` remain in use for the
    // Jeffreys/Firth prior, which is defined on the Fisher information by
    // construction (#1020).

    /// The threshold/log-σ map `q = −η_t/σ` carries an EXACT gauge null whenever
    /// the log-σ design spans the constant: the direction
    /// `(δη_t = η_t, δη_ls = 1)` gives `q̇ = q_t·η_t + q_ls = 0`, so the
    /// likelihood joint Hessian is singular along it. The term builders pin that
    /// gauge structurally (no log-σ intercept, `binomial_log_sigma_gauge_spec`,
    /// #3879); a family assembled directly from a design that spans the constant
    /// still carries it, and for that design under the default `Smooth`
    /// pseudo-logdet the near-zero eigenvalue contributes a first-order
    /// `φ'(σ_min)·dσ_min/dρ` term to `d log|H|/dρ` that the analytic
    /// `u⊤(dH/dρ)u` formula cannot match (the eigenvector `u` is numerically
    /// arbitrary inside the null space), so the outer trace blows up to
    /// `O(1/floor)` and the envelope-consistency tripwire suppresses the analytic
    /// gradient to zero — the Cluster 2 symptom (#1607). `HardPseudo` excludes
    /// `σ ≤ ε` from BOTH `log|H|` and its ρ-gradient consistently, so the gauge
    /// direction drops out of the analytic geometry and the outer gradient
    /// matches the finite difference of the same pseudo-logdet cost. This mirrors
    /// the `BinomialLocationScaleWiggleFamily` treatment of its structural gauge.
    fn pseudo_logdet_mode(&self) -> crate::custom_family::PseudoLogdetMode {
        crate::custom_family::PseudoLogdetMode::HardPseudo
    }

    /// The classical binomial deviance at the location-scale fitted
    /// probabilities (#2786).
    fn classical_deviance(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<f64>, String> {
        let core = self.core(block_states)?;
        super::kernel::binomial_classical_deviance(&self.y, &self.weights, &core.mu).map(Some)
    }

    /// Each block's exact curvature within itself is `X_bᵀ diag(c_bb) X_b`, with
    /// `c_bb` the diagonal of the joint rowwise curvature. The block working sets carry
    /// the row score and that curvature, and the caller contracts them with the designs
    /// it solves on. So they hold at any identifiability reduction of those designs,
    /// and read no design copy of the family's own (#3015).
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let rows = self.likelihood_rows(block_states, 0)?.rows;
        let loss: Vec<_> = rows.par_iter().map(|row| row.gradient_hessian()).collect();
        let block = |c: usize| BlockWorkingSet::NaturalDiagonal {
            score: loss.iter().map(|(gradient, _)| -gradient[c]).collect(),
            observed_curvature: loss.iter().map(|(_, hessian)| hessian[c][c]).collect(),
        };
        Ok(FamilyEvaluation {
            log_likelihood: self.log_likelihood_only(block_states)?,
            blockworking_sets: vec![block(Self::BLOCK_T), block(Self::BLOCK_LOG_SIGMA)],
        })
    }

    fn log_likelihood_only(&self, block_states: &[ParameterBlockState]) -> Result<f64, String> {
        validate_block_count::<GamlssError>("BinomialLocationScaleFamily", 2, block_states.len())?;
        let n = self.y.len();
        let eta_t = &block_states[Self::BLOCK_T].eta;
        let eta_ls = &block_states[Self::BLOCK_LOG_SIGMA].eta;
        if eta_t.len() != n || eta_ls.len() != n || self.weights.len() != n {
            return Err(GamlssError::DimensionMismatch {
                reason: "BinomialLocationScaleFamily input size mismatch".to_string(),
            }
            .into());
        }
        // Zero-allocation O(n) scalar loop — no working sets, no n-vector intermediates.
        binomial_location_scale_ll_only(
            &self.y,
            &self.weights,
            eta_t,
            eta_ls,
            None,
            &self.link_kind,
        )
    }

    /// Outer-only log-likelihood with optional row subsample.
    ///
    /// When `options.outer_score_subsample` is `Some`, only the sampled rows
    /// contribute; each row's per-row log-likelihood term is multiplied by
    /// `WeightedOuterRow.weight`, the Horvitz–Thompson inverse-inclusion
    /// factor 1/π_i (uniform or stratified sampling both supported), so the
    /// partial sum is an unbiased estimator of the full-data log-likelihood.
    /// When `None`, this returns the full-data `log_likelihood_only`. Inner
    /// PIRLS line searches never install the subsample option, so they
    /// continue to score the exact full-data log-likelihood.
    fn log_likelihood_only_with_options(
        &self,
        block_states: &[ParameterBlockState],
        options: &BlockwiseFitOptions,
    ) -> Result<f64, String> {
        let Some(subsample) = options.outer_score_subsample.as_ref() else {
            return self.log_likelihood_only(block_states);
        };
        validate_block_count::<GamlssError>("BinomialLocationScaleFamily", 2, block_states.len())?;
        let n = self.y.len();
        let eta_t = &block_states[Self::BLOCK_T].eta;
        let eta_ls = &block_states[Self::BLOCK_LOG_SIGMA].eta;
        if eta_t.len() != n || eta_ls.len() != n || self.weights.len() != n {
            return Err(GamlssError::DimensionMismatch {
                reason: "BinomialLocationScaleFamily input size mismatch".to_string(),
            }
            .into());
        }
        let link_kind = &self.link_kind;
        let rows = &subsample.rows;
        let ll = gam_linalg::pairwise_reduce::par_deterministic_try_block_fold(
            rows.len(),
            |range| -> Result<f64, String> {
                let mut acc = 0.0_f64;
                for k in range {
                    let row = &rows[k];
                    let i = row.index;
                    let wi = self.weights[i];
                    if wi == 0.0 {
                        continue;
                    }
                    let SigmaJet1 { sigma, .. } = exp_sigma_jet1_scalar(eta_ls[i]);
                    let q = binomial_location_scale_q0(eta_t[i], sigma);
                    let mu = if matches!(link_kind, InverseLink::Standard(StandardLink::Probit)) {
                        0.5
                    } else {
                        let jet = inverse_link_jet_for_inverse_link(link_kind, q).map_err(|e| {
                            format!("location-scale inverse-link evaluation failed: {e}")
                        })?;
                        jet.mu
                    };
                    let term =
                        binomial_location_scale_log_likelihood(self.y[i], wi, q, link_kind, mu)?;
                    acc += row.weight * term;
                }
                Ok(acc)
            },
            |a, b| Ok(a + b),
        )?;
        Ok(ll.unwrap_or(0.0))
    }

    design_motion_hooks!();

    fn has_explicit_joint_hessian(&self) -> bool {
        true
    }

    joint_hessian_hooks!(stored: threshold_design, log_sigma_design);

    fn joint_jeffreys_information_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Array2<f64>>, String> {
        let designs = likelihood_rows::predictor_designs(self, specs)?;
        self.information_rows(block_states, 0)?.hessian(&designs).map(Some)
    }

    fn joint_jeffreys_information_directional_derivative_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let designs = likelihood_rows::predictor_designs(self, specs)?;
        self.information_rows(block_states, 1)?.hessian_along(&designs, d_beta_flat).map(Some)
    }

    fn joint_jeffreys_information_second_directional_derivative_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_u_flat: &Array1<f64>,
        d_betav_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let designs = likelihood_rows::predictor_designs(self, specs)?;
        self.information_rows(block_states, 2)?
            .hessian_along_both(&designs, d_beta_u_flat, d_betav_flat)
            .map(Some)
    }

    fn joint_jeffreys_information_contracted_trace_hessian_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        weight: &Array2<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let designs = likelihood_rows::predictor_designs(self, specs)?;
        let rows = self.information_rows(block_states, 2)?;
        let channels = rows.channels(&designs)?;
        Ok(Some(channels.trace_curvature::<2, _>(weight, &rows.rows)?.to_dense()))
    }

    fn jeffreys_third_information_derivative(
        &self,
    ) -> Option<&dyn crate::custom_family::JeffreysThirdInformationDerivative> {
        Some(self)
    }

    fn joint_jeffreys_information_matches_observed_hessian(&self) -> bool {
        // The Jeffreys information above is the EXPECTED Fisher information,
        // not the observed Hessian: for probit-class likelihoods the observed
        // information grows on saturated misclassified rows exactly where the
        // expected information collapses and the prior must act (gam#1020).
        false
    }
}
