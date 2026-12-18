use super::*;

#[derive(Clone)]
pub struct BinomialLocationScaleFamily {
    pub y: Array1<f64>,
    pub weights: Array1<f64>,
    pub link_kind: InverseLink,
    pub threshold_design: Option<DesignMatrix>,
    pub log_sigma_design: Option<DesignMatrix>,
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

    /// The expected information. The observed one grows on saturated misclassified rows exactly
    /// where the expected one collapses and the prior must act (gam#1020).
    fn jeffreys_information(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        directions: usize,
    ) -> Result<Box<dyn PointDerivatives>, String> {
        let designs = likelihood_rows::predictor_designs(self, specs)?;
        self.information_rows(block_states, directions)?.derivatives(&designs)
    }
}

jeffreys_information_forms!(BinomialLocationScaleFamily, third);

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
    fn observation_count(&self, _: &[ParameterBlockSpec]) -> f64 {
        self.weights.sum()
    }

    // Armed only when the unarmed fit proves the prior is needed (#979). The map `q = −η_t/σ` has an exact
    // gauge wherever the log-σ span contains the constant. The term builders take that constant out
    // (`binomial_log_sigma_gauge_spec`, #3879), so on a fitted model the expected information is not
    // singular along it. Which span the armed refit uses is open in the #932 audit's constrained
    // Firth/Jeffreys row.
    fn joint_jeffreys_term_required(&self) -> bool {
        self.jeffreys_armed
    }

    /// The blocks are functions of `q = −η_t/σ`, which moves with both coefficient blocks.
    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        true
    }

    // The outer criterion keeps the observed joint Hessian, the trait's default (#1607). The gradient of
    // its `½ log|H + S_λ (+ H_Φ)|` follows the mode along `∂β̂/∂ρ_k = −(∇²_β L)⁻¹ A_k β̂`, and that `∇²_β
    // L` is the observed penalized Hessian, as `β̂` is a stationary point of the inner objective. With the
    // expected information in its place the analytic gradient missed the finite difference of the cost by
    // about 1 %, and by about 5.5 % with the Jeffreys curvature. The prior itself is defined on the
    // expected information (#1020).

    /// `HardPseudo` leaves eigenvalues `σ ≤ ε` out of `log|H|` and out of its ρ-gradient alike. A family
    /// built directly on a log-σ design that spans the constant has an exact null direction, `(δη_t = η_t,
    /// δη_ls = 1)` with `q̇ = 0`; the term builders remove it (#3879). Under `Smooth` its near-zero
    /// eigenvalue would add `φ′(σ_min)·dσ_min/dρ` to the gradient, which `uᵀ(dH/dρ)u` cannot match, because
    /// `u` is arbitrary within the null space (#1607).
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

    design_motion_hooks!();

    joint_hessian_hooks!(stored: threshold_design, log_sigma_design);

    jeffreys_information_hooks!();

    fn joint_jeffreys_information_contracted_trace_hessian_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        weight: &Array2<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.jeffreys_information(block_states, specs, 2)?.trace_curvature(weight).map(Some)
    }

    fn jeffreys_third_information_derivative(
        &self,
    ) -> Option<&dyn crate::custom_family::JeffreysThirdInformationDerivative> {
        Some(self)
    }

    fn joint_jeffreys_information_matches_observed_hessian(&self) -> bool {
        // The prior reads the expected information, see `jeffreys_information` (gam#1020).
        false
    }
}
