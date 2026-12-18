// Real concern-organized submodule of the gamlss family stack.
// Cross-module items are re-exported flat through the parent (`gamlss.rs`),
// so `use super::*;` makes the sibling-concern symbols this module references
// resolve through the parent namespace.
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
    /// Resource policy threaded into PsiDesignMap construction (and any other
    /// per-call materialization decision) made during exact-Newton joint psi
    /// derivative evaluation. Defaults to `ResourcePolicy::default_library()`
    /// when the family is built without an explicit policy.
    pub policy: gam_runtime::resource::ResourcePolicy,
    /// Cached per-observation row scalars keyed by the FULL `(η_μ, η_logσ)`
    /// predictor pair the scalars were computed at. The row scalars are a
    /// deterministic function of `(η_μ, η_logσ)` (plus the fixed `y`/`weights`),
    /// so a hit is only valid when both eta vectors match bit-for-bit element by
    /// element — a lossy 3-point fingerprint could collide two genuinely
    /// different predictors and serve STALE scalars, so the key is the whole
    /// vectors. The compare is O(n), far cheaper than the O(n) transcendental
    /// recompute it guards, and is hit K+ times per REML gradient/Hessian
    /// evaluation under the same predictors.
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
            policy: self.policy.clone(),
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

    /// Bit-exact equality of two η vectors as a cache key. Within one outer REML
    /// evaluation η_μ and η_logσ are the fixed inner-converged predictors, so
    /// every exact-joint consumer (Hessian / directional / second-directional /
    /// ψ paths) is handed the identical pair; matching the full vectors lets us
    /// recompute the O(n) transcendental row-scalar stack
    /// (`gaussian_jointrow_scalars`: one `sigma_link` jet + `exp`/reciprocal per
    /// row) ONCE and share an `Arc` across all of them — without ever serving a
    /// stale cache hit to a different predictor. Comparison is on the raw bit
    /// patterns so a stored entry whose key contains any `NaN` (e.g. a degenerate
    /// predictor) never spuriously matches a fresh `NaN`-free key and vice versa,
    /// and `±0.0` are kept distinct; the underlying constructor handles n = 0.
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
        // Miss: compute once and publish under the write lock. A concurrent
        // race recomputing the same (η_μ, η_logσ) is harmless — identical
        // inputs yield bit-identical scalars — so last-writer-wins is safe and
        // every reader observes equal contents.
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
    /// The Gaussian location-scale joint curvature is the OBSERVED joint
    /// Hessian (Wood–Pya–Säfken 2016 LAML object; #1561): (μ,μ) weight `w = a/σ²`,
    /// cross `2κm`, (log σ,log σ) `κ'(a−n)+2κ²n` — see
    /// [`GaussianLsRow`]. Residual-dependent cross /
    /// scale weights supply the Schur deficit and fitted-residual shrinkage the
    /// block-Fisher object (#684/#566) dropped, which had biased λ̂_σ upward on
    /// flat scale surfaces. Both observed weights depend on β through μ (via the
    /// residual in m,n) and through the scale predictor (σ,κ), so the curvature
    /// moves when either block moves — hence this override is `true`. The
    /// β-dependence is essential for correct M_j\[u\] drift corrections when ψ
    /// hyperparameters move the design matrices.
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

        // Diagonal IRLS weights for the inner solver.
        //
        // For the location block (identity link): wmu = pw / sigma^2. Since the
        // location link is identity, observed = Fisher --- no correction needed.
        //
        // For the log-sigma block (log link): w_ls = 2 * pw * (dsigma/deta)^2 / sigma^2.
        // This is the Fisher weight. For the outer REML, the joint
        // `exact_newton_joint_hessian` provides the full observed Hessian directly,
        // so these Diagonal weights are only used for the inner IRLS iteration
        // (where Fisher scoring is fine). See response.md Section 3.
        //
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
        // Take the location working response from the row kernel rather than
        // cloning `y` wholesale, so a zero-weight row is inert in the response
        // channel as well as the weight one — the same neutralization
        // `log_sigma_working_response` has always applied. Rows with positive
        // weight are unchanged (identity link ⇒ z = y exactly).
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
        for sampled in subsample.rows.iter() {
            let i = sampled.index;
            let row_ll = gaussian_diagonal_row_kernel(
                i,
                self.y[i],
                etamu[i],
                eta_log_sigma[i],
                self.weights[i],
                self.sigma_floor,
                ln2pi,
            )?
            .log_likelihood;
            let contribution = scaled_signed_product3(sampled.weight, row_ll, 1.0);
            ll += contribution;
            if !contribution.is_finite() || !ll.is_finite() {
                return Err(GamlssError::row_geometry_unrepresentable(i, "Gaussian subsampled log likelihood", eta_log_sigma[i], if contribution.is_finite() {
                        ll
                    } else {
                        contribution
                    }));
            }
        }
        Ok(ll)
    }

    fn has_explicit_joint_hessian(&self) -> bool {
        true
    }

    joint_hessian_hooks!(stored: mu_design, log_sigma_design);

    design_motion_hooks!();

}
