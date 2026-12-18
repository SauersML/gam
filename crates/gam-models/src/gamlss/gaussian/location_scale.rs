use super::*;

pub struct GaussianLocationScaleFamily {
    pub y: Array1<f64>,
    pub weights: Array1<f64>,
    pub mu_design: Option<DesignMatrix>,
    pub log_sigma_design: Option<DesignMatrix>,
    /// Lower bound b on σ in the units of `y`, for the noise link
    /// σ = b + exp(η): the Sheppard bound δ/√12 of the response's measurement
    /// resolution δ (`gaussian_resolution_sigma_floor`).
    pub sigma_floor: f64,
    /// The row scalars at the last predictor pair `(η_μ, η_logσ)`. One outer evaluation asks for them many
    /// times at the same predictors. The key is both whole vectors: a digest could serve another
    /// predictor's scalars, and comparing costs far less than the transcendentals of a recompute.
    pub cached_row_scalars:
        std::sync::RwLock<Option<(Array1<f64>, Array1<f64>, Arc<GaussianJointRowScalars>)>>,
}

impl Clone for GaussianLocationScaleFamily {
    fn clone(&self) -> Self {
        Self {
            y: self.y.clone(),
            weights: self.weights.clone(),
            mu_design: self.mu_design.clone(),
            log_sigma_design: self.log_sigma_design.clone(),
            sigma_floor: self.sigma_floor,
            cached_row_scalars: std::sync::RwLock::new(
                self.cached_row_scalars
                    .read()
                    .expect("lock poisoned")
                    .clone(),
            ),
        }
    }
}

impl GaussianLocationScaleFamily {
    pub const BLOCK_MU: usize = 0;
    pub const BLOCK_LOG_SIGMA: usize = 1;

    /// Bitwise equality of two predictors, so a NaN matches only the same NaN and `±0.0` stay apart.
    #[inline]
    fn eta_keys_match(stored: &Array1<f64>, query: &Array1<f64>) -> bool {
        stored.len() == query.len()
            && stored
                .iter()
                .zip(query.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
    }

    pub(crate) fn get_or_compute_row_scalars(
        &self,
        etamu: &Array1<f64>,
        eta_ls: &Array1<f64>,
    ) -> Result<Arc<GaussianJointRowScalars>, String> {
        // Fast path: full-key hit under a shared read lock. A cached entry is
        // only reused when BOTH eta vectors match the query bit-for-bit, so a
        // distinct predictor can never be served stale scalars.
        if let Ok(guard) = self.cached_row_scalars.read() {
            if let Some((cmu, cls, rows)) = guard.as_ref() {
                if Self::eta_keys_match(cmu, etamu) && Self::eta_keys_match(cls, eta_ls) {
                    return Ok(Arc::clone(rows));
                }
            }
        }
        // Two threads may both compute a missing entry. Equal inputs give equal bits, so the last writer
        // may win.
        let rows = Arc::new(gaussian_jointrow_scalars(
            &self.y,
            etamu,
            eta_ls,
            &self.weights,
            self.sigma_floor,
        )?);
        if let Ok(mut guard) = self.cached_row_scalars.write() {
            *guard = Some((etamu.clone(), eta_ls.clone(), Arc::clone(&rows)));
        }
        Ok(rows)
    }
}

impl ChannelRowFamily<2> for GaussianLocationScaleFamily {
    type Row = GaussianLsRow;
    const PREDICTORS: usize = 2;
    const MEASURES_SCORE_TERMS: bool = true;

    fn likelihood_rows(
        &self,
        block_states: &[ParameterBlockState],
        directions: usize,
    ) -> Result<LikelihoodRows<GaussianLsRow>, String> {
        if directions > 2 {
            return Err("the Gaussian location-scale row ends at its fourth derivative".to_string());
        }
        validate_block_count::<GamlssError>("GaussianLocationScaleFamily", 2, block_states.len())?;
        let scalars = self.get_or_compute_row_scalars(
            &block_states[Self::BLOCK_MU].eta,
            &block_states[Self::BLOCK_LOG_SIGMA].eta,
        )?;
        Ok(LikelihoodRows {
            rows: (0..self.y.len()).map(|i| scalars.row(i)).collect(),
            basis: Vec::new(),
        })
    }
}

/// Weighted residual sum of squares `Σ wᵢ (yᵢ − μᵢ)²` at the fitted means —
/// the classical Gaussian deviance, shared by the location-scale family and
/// its link-wiggle form (#2786). Zero-weight rows are inert, as they are in
/// the likelihood.
pub(crate) fn gaussian_weighted_rss(
    y: &Array1<f64>,
    weights: &Array1<f64>,
    mean: impl Fn(usize) -> f64,
) -> Result<f64, String> {
    let mut total = 0.0_f64;
    for i in 0..y.len() {
        let w = weights[i];
        if w == 0.0 {
            continue;
        }
        let residual = y[i] - mean(i);
        total += w * residual * residual;
        if !total.is_finite() {
            return Err(GamlssError::row_geometry_unrepresentable(i, "Gaussian classical deviance", mean(i), total));
        }
    }
    Ok(total)
}

impl CustomFamily for GaussianLocationScaleFamily {
    fn observation_count(&self, _: &[ParameterBlockSpec]) -> f64 {
        self.weights.sum()
    }

    /// The joint curvature is the observed Hessian (Wood, Pya and Säfken 2016; #1561): `(μ,μ)` weight `w =
    /// a/σ²`, cross weight `2κm`, `(log σ, log σ)` weight `κ′(a−n) + 2κ²n`, see [`GaussianLsRow`]. They
    /// read the residual and `σ`, so they move with both blocks. Blockwise Fisher weights (#684, #566) lack
    /// the residual's part, which biased `λ̂_σ` upward on flat scale surfaces.
    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        true
    }

    /// Two independent linear predictors: block 0 → μ channel, block 1 → log σ
    /// channel. Declaring the channels keeps a covariate basis shared by μ and
    /// log σ from reading as an alias when a caller builds the blocks by hand (#558).
    fn output_channel_assignment(&self, specs: &[ParameterBlockSpec]) -> Option<Vec<usize>> {
        // Two-channel families: `[mu, log_sigma]`. The optional trailing
        // zero-channel wiggle block (when present) also drives channel 0.
        Some(
            (0..specs.len())
                .map(|i| usize::from(i == Self::BLOCK_LOG_SIGMA))
                .collect(),
        )
    }

    /// `D = Σ wᵢ (yᵢ − μ̂ᵢ)²`: the weighted residual sum of squares every
    /// standard Gaussian fit reports — no `σ̂ᵢ` factor, no `ln 2π` (#2786).
    fn classical_deviance(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<f64>, String> {
        validate_block_count::<GamlssError>("GaussianLocationScaleFamily", 2, block_states.len())?;
        let eta_mu = &block_states[Self::BLOCK_MU].eta;
        if eta_mu.len() != self.y.len() || self.weights.len() != self.y.len() {
            return Err(GamlssError::DimensionMismatch {
                reason: "GaussianLocationScaleFamily deviance input size mismatch".to_string(),
            }
            .into());
        }
        gaussian_weighted_rss(&self.y, &self.weights, |i| eta_mu[i]).map(Some)
    }

    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        validate_block_count::<GamlssError>("GaussianLocationScaleFamily", 2, block_states.len())?;
        let n = self.y.len();
        let etamu = &block_states[Self::BLOCK_MU].eta;
        let eta_log_sigma = &block_states[Self::BLOCK_LOG_SIGMA].eta;
        if etamu.len() != n || eta_log_sigma.len() != n || self.weights.len() != n {
            return Err(GamlssError::DimensionMismatch {
                reason: "GaussianLocationScaleFamily input size mismatch".to_string(),
            }
            .into());
        }

        // Fisher weights for the inner iteration, with `a` the prior weight: `a/σ²` for the location, whose
        // link is the identity, and `2a(dσ/dη)²/σ²` for log σ. The outer criterion takes the observed
        // Hessian from `exact_newton_joint_hessian`.
        let ln2pi = (2.0 * std::f64::consts::PI).ln();
        let certified: Vec<Result<GaussianDiagonalRowKernel, String>> = (0..n)
            .into_par_iter()
            .map(|i| {
                gaussian_diagonal_row_kernel(
                    i,
                    self.y[i],
                    etamu[i],
                    eta_log_sigma[i],
                    self.weights[i],
                    self.sigma_floor,
                    ln2pi,
                )
            })
            .collect();
        let mut rows = Vec::with_capacity(n);
        for row in certified {
            rows.push(row?);
        }
        let mut ll = 0.0;
        for (i, row) in rows.iter().enumerate() {
            ll += row.log_likelihood;
            if !ll.is_finite() {
                return Err(GamlssError::row_geometry_unrepresentable(i, "Gaussian cumulative log likelihood", eta_log_sigma[i], ll));
            }
        }
        // The kernel's response is `y`, except in a row without weight, which is inert in its response too.
        let zmu = Array1::from_iter(rows.iter().map(|row| row.location_working_response));
        let wmu = Array1::from_iter(rows.iter().map(|row| row.location_working_weight));
        let z_ls = Array1::from_iter(rows.iter().map(|row| row.log_sigma_working_response));
        let w_ls = Array1::from_iter(rows.iter().map(|row| row.log_sigma_working_weight));

        Ok(FamilyEvaluation {
            log_likelihood: ll,
            blockworking_sets: vec![
                BlockWorkingSet::diagonal_checked(zmu, wmu)?,
                BlockWorkingSet::diagonal_checked(z_ls, w_ls)?,
            ],
        })
    }

    fn log_likelihood_only(&self, block_states: &[ParameterBlockState]) -> Result<f64, String> {
        validate_block_count::<GamlssError>("GaussianLocationScaleFamily", 2, block_states.len())?;
        let n = self.y.len();
        let etamu = &block_states[Self::BLOCK_MU].eta;
        let eta_log_sigma = &block_states[Self::BLOCK_LOG_SIGMA].eta;
        if etamu.len() != n || eta_log_sigma.len() != n || self.weights.len() != n {
            return Err(GamlssError::DimensionMismatch {
                reason: "GaussianLocationScaleFamily input size mismatch".to_string(),
            }
            .into());
        }
        let ln2pi = (2.0 * std::f64::consts::PI).ln();
        let mut ll = 0.0;
        for i in 0..n {
            ll += gaussian_diagonal_row_kernel(
                i,
                self.y[i],
                etamu[i],
                eta_log_sigma[i],
                self.weights[i],
                self.sigma_floor,
                ln2pi,
            )?
            .log_likelihood;
            if !ll.is_finite() {
                return Err(GamlssError::row_geometry_unrepresentable(i, "Gaussian cumulative log likelihood", eta_log_sigma[i], ll));
            }
        }
        Ok(ll)
    }

    joint_hessian_hooks!(stored: mu_design, log_sigma_design);

    design_motion_hooks!();

}
