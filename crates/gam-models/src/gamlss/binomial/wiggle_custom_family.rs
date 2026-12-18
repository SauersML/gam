use super::*;
use gam_linalg::matrix::LinearOperator;

jeffreys_information_forms!(BinomialLocationScaleWiggleFamily);

impl crate::custom_family::JeffreysArming for BinomialLocationScaleWiggleFamily {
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

impl CustomFamily for BinomialLocationScaleWiggleFamily {
    fn observation_count(&self, _: &[ParameterBlockSpec]) -> f64 {
        self.weights.sum()
    }

    // Armed only when the unarmed fit proves the prior is needed (#979). Always on, it stalled the
    // constrained binomial-wiggle + Matérn refit: the warp's linear element rescales `q₀`, which is nearly
    // a gauge of the likelihood, and the prior turned its small information into a wall of curvature. The
    // penalty on that element (#2647) makes `H_L + S` nonsingular, but not the information. Which span the
    // armed refit uses is open in the #932 audit's constrained Firth/Jeffreys row.
    fn joint_jeffreys_term_required(&self) -> bool {
        self.jeffreys_armed
    }

    /// The blocks are functions of the combined predictor, which moves with all three coefficient blocks.
    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        true
    }

    /// `HardPseudo` leaves eigenvalues `σ ≤ ε` out of `log|H|` and out of its gradient alike. The threshold
    /// and the constant that the wiggle `β_wᵀB(q₀)` can form both shift `q` additively, so the penalized
    /// joint Hessian is nearly singular along one combination of them (`σ_min` near `1e-10`). Under
    /// `Smooth` that eigenvalue would add `φ′(σ_min)·dσ_min/dρ` to the gradient, which `uᵀ(dH/dρ)u` cannot
    /// match, because `u` is arbitrary within the null space.
    fn pseudo_logdet_mode(&self) -> crate::custom_family::PseudoLogdetMode {
        crate::custom_family::PseudoLogdetMode::HardPseudo
    }

    fn post_update_block_beta(
        &self,
        _: &[ParameterBlockState],
        block: usize,
        _: &ParameterBlockSpec,
        beta: Array1<f64>,
    ) -> Result<Array1<f64>, String> {
        if block == Self::BLOCK_WIGGLE { onto_monotone_wiggle_cone(beta) } else { Ok(beta) }
    }

    /// The classical binomial deviance at the wiggled location-scale fitted
    /// probabilities (#2786).
    fn classical_deviance(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<f64>, String> {
        let core = self.core(block_states)?;
        super::kernel::binomial_classical_deviance(&self.y, &self.weights, &core.mu).map(Some)
    }

    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let core = self.core(block_states)?;
        let LikelihoodRows { rows, basis } = self.likelihood_rows_over(&core, block_states, 0)?;
        // The rows differentiate the loss `−ℓ`. The threshold and log-σ blocks
        // carry their row score and within-block curvature, which the caller
        // contracts with the designs it solves on (#3015). The wiggle block's
        // design is the basis at this state's `q0`, so it stays in coefficient
        // space.
        let mut score: [Array1<f64>; 3] = std::array::from_fn(|_| Array1::zeros(rows.len()));
        let mut curvature = score.clone();
        for (i, row) in rows.iter().enumerate() {
            let (gradient, hessian) = row.gradient_hessian();
            for c in 0..3 {
                score[c][i] = -gradient[c];
                curvature[c][i] = hessian[c][c];
            }
        }
        let [score_t, score_ls, score_w] = score;
        let [curvature_t, curvature_ls, curvature_w] = curvature;
        Ok(FamilyEvaluation {
            log_likelihood: core.log_likelihood,
            blockworking_sets: vec![
                BlockWorkingSet::NaturalDiagonal {
                    score: score_t,
                    observed_curvature: curvature_t,
                },
                BlockWorkingSet::NaturalDiagonal {
                    score: score_ls,
                    observed_curvature: curvature_ls,
                },
                BlockWorkingSet::ExactNewton {
                    gradient: fast_atv(&basis[0], &score_w),
                    hessian: SymmetricMatrix::Dense(
                        DesignMatrix::from(basis[0].clone()).diag_xtw_x(&curvature_w)?,
                    ),
                },
            ],
        })
    }

    fn log_likelihood_only(&self, block_states: &[ParameterBlockState]) -> Result<f64, String> {
        let (_n, eta_t, eta_ls, etaw) = self.validated_block_etas(block_states)?;
        binomial_location_scale_ll_only(
            &self.y,
            &self.weights,
            eta_t,
            eta_ls,
            Some(etaw),
            &self.link_kind,
        )
    }

    joint_hessian_hooks!(stored: threshold_design, log_sigma_design);

    jeffreys_information_hooks!();

    fn joint_jeffreys_information_matches_observed_hessian(&self) -> bool {
        // The prior reads the expected information, see `jeffreys_information` (gam#1020).
        false
    }

    design_motion_hooks!();

    fn block_geometry(
        &self,
        block_states: &[ParameterBlockState],
        spec: &crate::custom_family::ParameterBlockSpec,
    ) -> Result<(DesignMatrix, Array1<f64>), String> {
        if spec.name != "wiggle" {
            return Ok((spec.design.clone(), spec.offset.clone()));
        }
        if block_states.len() < 2 {
            return Err(GamlssError::UnsupportedConfiguration {
                reason: "wiggle geometry requires threshold and log-sigma blocks".to_string(),
            }
            .into());
        }
        let eta_t = &block_states[Self::BLOCK_T].eta;
        let eta_ls = &block_states[Self::BLOCK_LOG_SIGMA].eta;
        if eta_t.len() != self.y.len() || eta_ls.len() != self.y.len() {
            return Err(GamlssError::DimensionMismatch {
                reason: "wiggle geometry input size mismatch".to_string(),
            }
            .into());
        }
        let mut q0 = Array1::<f64>::zeros(eta_t.len());
        for i in 0..q0.len() {
            let sigma = exp_sigma_from_eta_scalar(eta_ls[i]);
            q0[i] = binomial_location_scale_q0(eta_t[i], sigma);
        }
        self.warp_geometry(spec, q0.view())
    }

    fn block_geometry_is_dynamic(&self) -> bool {
        true
    }
}
