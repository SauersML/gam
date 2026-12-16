// Real concern-organized submodule of the gamlss family stack.
// Cross-module items are re-exported flat through the parent (`gamlss.rs`),
// so `use super::*;` makes the sibling-concern symbols this module references
// resolve through the parent namespace.
use super::*;
use crate::fit_orchestration::FitFailure;
use gam_problem::FailureCategory;

#[derive(Clone, Copy)]
pub(crate) struct GamlssLambdaLayout {
    pub(crate) k_mean: usize,
    pub(crate) k_noise: usize,
    pub(crate) kwiggle: usize,
}

impl GamlssLambdaLayout {
    pub(crate) fn two_block(k_mean: usize, k_noise: usize) -> Self {
        Self {
            k_mean,
            k_noise,
            kwiggle: 0,
        }
    }

    pub(crate) fn withwiggle(k_mean: usize, k_noise: usize, kwiggle: usize) -> Self {
        Self {
            k_mean,
            k_noise,
            kwiggle,
        }
    }

    pub(crate) fn total(self) -> usize {
        self.k_mean + self.k_noise + self.kwiggle
    }

    pub(crate) fn noise_start(self) -> usize {
        self.k_mean
    }

    pub(crate) fn noise_end(self) -> usize {
        self.k_mean + self.k_noise
    }

    pub(crate) fn wiggle_start(self) -> usize {
        self.k_mean + self.k_noise
    }

    pub(crate) fn wiggle_end(self) -> usize {
        self.k_mean + self.k_noise + self.kwiggle
    }

    pub(crate) fn validate_theta_len(self, theta_len: usize, context: &str) -> Result<(), String> {
        let needed = self.total();
        if theta_len < needed {
            return Err(GamlssError::DimensionMismatch {
                reason: format!(
                    "{context} theta too short: got {}, need at least {}",
                    theta_len, needed
                ),
            }
            .into());
        }
        Ok(())
    }

    pub(crate) fn mean_from(self, theta: &Array1<f64>) -> Array1<f64> {
        theta.slice(s![0..self.k_mean]).to_owned()
    }

    pub(crate) fn noise_from(self, theta: &Array1<f64>) -> Array1<f64> {
        theta
            .slice(s![self.noise_start()..self.noise_end()])
            .to_owned()
    }

    pub(crate) fn wiggle_from(self, theta: &Array1<f64>) -> Array1<f64> {
        theta
            .slice(s![self.wiggle_start()..self.wiggle_end()])
            .to_owned()
    }
}

pub(crate) const DEFAULT_GAUGE_PRIORITY: u8 = 100;

pub(crate) const LINK_WIGGLE_GAUGE_PRIORITY: u8 = 80;

pub(crate) fn initial_log_lambdas_orzeros(
    block: &ParameterBlockInput,
) -> Result<Array1<f64>, String> {
    let k = block.penalties.len();
    let lambdas = block
        .initial_log_lambdas
        .clone()
        .unwrap_or_else(|| Array1::<f64>::zeros(k));
    if lambdas.len() != k {
        return Err(GamlssError::DimensionMismatch {
            reason: format!(
                "initial_log_lambdas length mismatch: got {}, expected {}",
                lambdas.len(),
                k
            ),
        }
        .into());
    }
    gam_problem::validate_log_strengths(lambdas.iter().copied())
        .map_err(|error| format!("initial_log_lambdas: {error}"))?;
    Ok(lambdas)
}

fn fitted_log_lambdas(lambdas: &Array1<f64>, context: &str) -> Result<Array1<f64>, String> {
    lambdas
        .iter()
        .copied()
        .enumerate()
        .map(|(coordinate, value)| {
            gam_problem::checked_log_strength(value)
                .map_err(|error| format!("{context} coordinate {coordinate}: {error}"))
        })
        .collect::<Result<Vec<_>, _>>()
        .map(Array1::from_vec)
}

/// The GAMLSS exact-joint ρ seed in `[mean | noise | extra]` penalty order: the
/// extra coordinates take their own seeds and every penalty coordinate starts at
/// unit strength.
pub(crate) fn two_block_rho_seed(
    mean_penalties: usize,
    noise_penalties: usize,
    extra_rho0: &[f64],
) -> Array1<f64> {
    let mut rho0vec = Array1::<f64>::zeros(mean_penalties + noise_penalties + extra_rho0.len());
    for (i, &rho_init) in extra_rho0.iter().enumerate() {
        rho0vec[mean_penalties + noise_penalties + i] = rho_init;
    }
    rho0vec
}

/// The certified mode of a pilot fit whose model the refit nests (#2940).
///
/// The Gaussian link-wiggle refit adds a third block to the pilot's
/// (mean, log σ) model, and at wiggle coefficients zero its likelihood is the
/// pilot's, so the pilot's certified (ρ, β) of the shared blocks is the nested
/// optimum of the refit's criterion restricted to the wiggle-free face. The
/// refit enters its single outer start (`outer_start_point`) there instead of at
/// unit strength on every shared coordinate.
pub(crate) struct LocationScaleNestedStart {
    /// The pilot's log-strengths in `[mean | noise]` penalty order.
    log_lambdas: Array1<f64>,
    mean_beta: Array1<f64>,
    noise_beta: Array1<f64>,
}

impl LocationScaleNestedStart {
    /// The start carried by a Gaussian location-scale pilot. Its blocks are the
    /// engine's own, so a pilot missing one is an engine defect.
    pub(crate) fn from_gaussian_pilot(pilot: &BlockwiseTermFitResult) -> Result<Self, FitFailure> {
        let block_beta = |index: usize, name: &str| {
            pilot
                .fit
                .block_states
                .get(index)
                .map(|state| state.beta.clone())
                .ok_or_else(|| {
                    assembly_failure(format!("pilot Gaussian fit is missing its {name} block"))
                })
        };
        Ok(Self {
            log_lambdas: pilot.fit.log_lambdas.clone(),
            mean_beta: block_beta(GaussianLocationScaleFamily::BLOCK_MU, "mean")?,
            noise_beta: block_beta(GaussianLocationScaleFamily::BLOCK_LOG_SIGMA, "log-sigma")?,
        })
    }

    /// Overwrite the shared `[mean | noise]` coordinates of `rho_seed` with the
    /// pilot's certified values, leaving the refit's own extra coordinates (the
    /// wiggle's) at their seed.
    ///
    /// A pilot coordinate on a face of the refit's resolvability interval
    /// `[ln(√ε γ_min), ln(γ_max/√ε)]` (#2812) keeps its seed: on either face the
    /// penalized direction is resolved to zero or left unpenalized to working
    /// precision, so the criterion's gradient in that coordinate is flat to
    /// resolution and a start there carries no information the search can move
    /// on. Only the pilot's interior coordinates are informative starts.
    fn warm_rho_seed(
        &self,
        mut rho_seed: Array1<f64>,
        shared_len: usize,
        rho_lower: &Array1<f64>,
        rho_upper: &Array1<f64>,
    ) -> Result<Array1<f64>, FitFailure> {
        if self.log_lambdas.len() != shared_len
            || rho_seed.len() < shared_len
            || rho_lower.len() != rho_seed.len()
            || rho_upper.len() != rho_seed.len()
        {
            return Err(FitFailure::raised(
                FailureCategory::Invariant,
                format!(
                    "nested location-scale start carries {} log-strengths for {} shared \
                     coordinates of a {}-coordinate seed (domain {}/{})",
                    self.log_lambdas.len(),
                    shared_len,
                    rho_seed.len(),
                    rho_lower.len(),
                    rho_upper.len()
                ),
            ));
        }
        for (i, &rho) in self.log_lambdas.iter().enumerate() {
            if rho > rho_lower[i] && rho < rho_upper[i] {
                rho_seed[i] = rho;
            }
        }
        Ok(rho_seed)
    }
}

pub(crate) fn build_two_block_exact_joint_setup(
    data: ArrayView2<'_, f64>,
    meanspec: &TermCollectionSpec,
    noisespec: &TermCollectionSpec,
    rho0: Array1<f64>,
    rho_lower: Array1<f64>,
    rho_upper: Array1<f64>,
) -> Result<ExactJointHyperSetup, gam_terms::basis::BasisError> {
    // Per-block log(kappa) seed/bounds and exact-joint assembly, with the two
    // linear predictors (mean, noise) in theta order and the ρ domain the caller
    // derived over the realized blocks.
    build_location_scale_exact_joint_setup(
        data,
        &[meanspec, noisespec],
        rho0,
        rho_lower,
        rho_upper,
    )
}

pub(crate) fn gaussian_location_scalewarm_start(
    y: &Array1<f64>,
    weights: &Array1<f64>,
    mu_block: &ParameterBlockSpec,
    log_sigma_block: &ParameterBlockSpec,
    ridge_floor: f64,
    mean_beta_hint: Option<&Array1<f64>>,
    noise_beta_hint: Option<&Array1<f64>>,
) -> Result<(Array1<f64>, Array1<f64>, f64), String> {
    let betamu = if let Some(beta) = mean_beta_hint {
        beta.clone()
    } else {
        solve_penalizedweighted_projection(
            &mu_block.design,
            &mu_block.offset,
            y,
            weights,
            &mu_block.penalties,
            &mu_block.initial_log_lambdas,
            ridge_floor,
        )?
    };
    let mut mu_hat = mu_block.solver_design().matrixvectormultiply(&betamu);
    mu_hat += mu_block.solver_offset();
    let mut weighted_ss = 0.0;
    let mut weight_sum = 0.0;
    for i in 0..y.len() {
        let wi = weights[i].max(0.0);
        let resid = y[i] - mu_hat[i];
        weighted_ss += wi * resid * resid;
        weight_sum += wi;
    }
    if !weighted_ss.is_finite() || !weight_sum.is_finite() || weight_sum <= 0.0 {
        return Err(
            "gaussian location-scale warm start could not estimate residual scale".to_string(),
        );
    }
    // The warm start targets η = ln σ̂, i.e. σ₀ = b + σ̂ under σ = b + e^η. The
    // floor b is the recording-grid bound δ/√12 (see `sigma_link`), which for a
    // correctly specified model sits below the residual scale, so σ₀ exceeds σ̂
    // by at most that quantization term; no clamp against b is needed. A zero
    // residual scale means the mean interpolates every row, and there is no
    // noise level to start the scale block from.
    let sigma_hat = (weighted_ss / weight_sum).sqrt();
    if !(sigma_hat > 0.0) {
        return Err(format!(
            "gaussian location-scale warm start: the penalized mean fit leaves no residual \
             spread (σ̂ = {sigma_hat:.3e}), so there is no noise scale to start from"
        ));
    }
    let beta_log_sigma = if let Some(beta) = noise_beta_hint {
        beta.clone()
    } else {
        let eta_sigma = sigma_hat.ln();
        let sigma_target = Array1::from_elem(y.len(), eta_sigma);
        solve_penalizedweighted_projection(
            &log_sigma_block.design,
            &log_sigma_block.offset,
            &sigma_target,
            weights,
            &log_sigma_block.penalties,
            &log_sigma_block.initial_log_lambdas,
            ridge_floor,
        )?
    };
    Ok((betamu, beta_log_sigma, sigma_hat))
}

/// Total output count for every two-block location-scale family in this
/// module (mu/log_sigma or threshold/log_sigma). The wiggle variants add a
/// third zero-channel block but still drive only two output channels.
pub(crate) const LOCATION_SCALE_N_OUTPUTS: usize = 2;

/// Construct a fully wired location-scale parameter block.
///
/// This is the **only** way to build a LocationScale `ParameterBlockSpec` in
/// this module — by construction the `AdditiveBlockJacobian` callback is
/// always installed, so the channel-aware identifiability audit cannot be
/// silently bypassed by a future `build_blocks` impl that forgets to wire
/// the callback at the tail (re-introducing #319).
///
/// `own_output` is the zero-based output channel this block drives
/// (e.g. 0 for `mu`/`threshold`, 1 for `log_sigma`). `n_family_outputs` is
/// fixed at [`LOCATION_SCALE_N_OUTPUTS`] for every two-block family here
/// but is exposed so the helper composes cleanly with any future
/// k-block extension.
pub(crate) fn build_location_scale_block(
    name: impl Into<String>,
    design: DesignMatrix,
    offset: Array1<f64>,
    penalties: Vec<PenaltyMatrix>,
    nullspace_dims: Vec<usize>,
    initial_log_lambdas: Array1<f64>,
    initial_beta: Option<Array1<f64>>,
    own_output: usize,
    n_family_outputs: usize,
    caller: &str,
) -> Result<ParameterBlockSpec, String> {
    if own_output >= n_family_outputs {
        return Err(format!(
            "{caller}: own_output={own_output} >= n_family_outputs={n_family_outputs}"
        ));
    }
    let mut spec = ParameterBlockSpec {
        name: name.into(),
        design,
        offset,
        penalties,
        nullspace_dims,
        initial_log_lambdas,
        initial_beta,
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let dense = spec.effective_design(caller)?;
    spec.jacobian_callback = Some(std::sync::Arc::new(AdditiveBlockJacobian {
        design: std::sync::Arc::new(dense),
        own_output,
        n_family_outputs,
    }));
    Ok(spec)
}

/// Construct the wiggle block that accompanies a two-block location-scale
/// family. The wiggle modulates the inverse link nonlinearly and
/// contributes no linear effective Jacobian — the installed callback
/// therefore exposes a zero `(n × p_w)` design under
/// `n_family_outputs = LOCATION_SCALE_N_OUTPUTS`.
pub(crate) fn build_location_scale_wiggle_block(
    name: impl Into<String>,
    design: DesignMatrix,
    offset: Array1<f64>,
    penalties: Vec<PenaltyMatrix>,
    nullspace_dims: Vec<usize>,
    initial_log_lambdas: Array1<f64>,
    initial_beta: Option<Array1<f64>>,
    n_rows: usize,
) -> Result<ParameterBlockSpec, String> {
    let p_w = design.ncols();
    let mut spec = ParameterBlockSpec {
        name: name.into(),
        design,
        offset,
        penalties,
        nullspace_dims,
        initial_log_lambdas,
        initial_beta,
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    spec.jacobian_callback = Some(std::sync::Arc::new(AdditiveBlockJacobian {
        design: std::sync::Arc::new(ndarray::Array2::<f64>::zeros((n_rows, p_w))),
        own_output: 0,
        n_family_outputs: LOCATION_SCALE_N_OUTPUTS,
    }));
    Ok(spec)
}

/// The log-σ design of a location-scale family: the noise formula's design, raw,
/// for every likelihood.
///
/// Residualizing it against the location design, `X_σ → (I − P_{X_μ}) X_σ`, imposes a
/// constraint the likelihood does not carry, for Gaussian and binomial alike:
///
/// * Gaussian, `L(μ, η) = ½ Σ_i [(y_i − μ_i)² e^{−2η_i} + 2η_i]`: β_μ and β_σ enter
///   through different sufficient statistics (residual and residual²), so a shared
///   basis is identified.
/// * Binomial, `q = −η_t·e^{−η_σ}`: the likelihood sees the blocks only through `q`,
///   whose tangent null space is `{(δη_t, δη_σ) : δη_t = η_t·δη_σ}`. A log-σ direction
///   `f` is unidentified only where `η_t·f` lies in the threshold span. For the
///   intercept that holds at every β (the exact gauge `pseudo_logdet_mode` names),
///   which is why the binomial log-σ design carries no intercept
///   ([`binomial_log_sigma_gauge_spec`]). For any other `f` it holds only at a constant threshold, so a log-σ column the
///   threshold also spans is identified whenever the threshold varies.
///
/// The residualization zeroed every scale column in the location span, so the scale
/// effect it carried could not be fitted. The identifiability audit then dropped the
/// zero column beside a family that kept the full width, and every seed was refused
/// (#3015: noise `x3` beside `duchon(x2, x3)`, truth `σ = e^{0.3·x3}`). Survival
/// location-scale keeps its scale design raw for the same reason.
pub(crate) fn location_scale_log_sigma_design(
    location_design: &DesignMatrix,
    log_sigma_design: &DesignMatrix,
) -> Result<DesignMatrix, String> {
    if location_design.nrows() != log_sigma_design.nrows() {
        return Err(GamlssError::DimensionMismatch {
            reason: format!(
                "location-scale log-sigma design row mismatch: location rows={}, log_sigma rows={}",
                location_design.nrows(),
                log_sigma_design.nrows()
            ),
        }
        .into());
    }
    Ok(log_sigma_design.clone())
}

/// Build the (mean, log-σ) parameter-block pair for a Gaussian location-scale
/// family. Shared verbatim by the non-wiggle and wiggle Gaussian builders so the
/// scale-block construction — prepared log-σ design, formula-native penalties,
/// and the joint Gaussian warm start — lives in exactly one place. Callers
/// supply the per-block log-λ vectors sliced from their own layout (two-block vs
/// with-wiggle) and append any extra blocks.
pub(crate) fn build_gaussian_mean_and_scale_blocks(
    y: &Array1<f64>,
    weights: &Array1<f64>,
    mean_design: &TermCollectionDesign,
    noise_design: &TermCollectionDesign,
    mean_offset: &Array1<f64>,
    noise_offset: &Array1<f64>,
    mean_log_lambdas: Array1<f64>,
    noise_log_lambdas: Array1<f64>,
    mean_beta_hint: Option<Array1<f64>>,
    noise_beta_hint: Option<Array1<f64>>,
    context: &str,
) -> Result<(ParameterBlockSpec, ParameterBlockSpec), String> {
    let mean_offset = mean_design
        .compose_offset(mean_offset.view(), &format!("{context}: mu"))
        .map_err(|error| error.to_string())?;
    let noise_offset = noise_design
        .compose_offset(noise_offset.view(), &format!("{context}: log_sigma"))
        .map_err(|error| error.to_string())?;
    let mut meanspec = build_location_scale_block(
        "mu",
        mean_design.design.clone(),
        mean_offset,
        mean_design.penalties_as_penalty_matrix(),
        mean_design.nullspace_dims.clone(),
        mean_log_lambdas,
        mean_beta_hint,
        0,
        LOCATION_SCALE_N_OUTPUTS,
        &format!("{context}: mu"),
    )?;
    let prepared_noise_design =
        location_scale_log_sigma_design(&mean_design.design, &noise_design.design)?;
    // The formula-native penalty topology is authoritative. Smooth terms carry
    // their own REML-selected null-space penalty when `double_penalty=true`
    // (the default), while an explicit `double_penalty=false` remains a real
    // opt-out. In particular the global log-σ intercept is likelihood-identified
    // and must stay unpenalized: adding a Gaussian-only projector over the joint
    // null space placed a data-scale-dependent prior on the overall σ level and
    // introduced an extra smoothing coordinate absent from the formula (#1561).
    let mut noisespec = build_location_scale_block(
        "log_sigma",
        prepared_noise_design,
        noise_offset,
        noise_design.penalties_as_penalty_matrix(),
        noise_design.nullspace_dims.clone(),
        noise_log_lambdas,
        noise_beta_hint,
        1,
        LOCATION_SCALE_N_OUTPUTS,
        &format!("{context}: log_sigma"),
    )?;
    if meanspec.initial_beta.is_none() || noisespec.initial_beta.is_none() {
        let (betamu0, beta_ls0, _) = gaussian_location_scalewarm_start(
            y,
            weights,
            &meanspec,
            &noisespec,
            1e-10,
            meanspec.initial_beta.as_ref(),
            noisespec.initial_beta.as_ref(),
        )?;
        if meanspec.initial_beta.is_none() {
            meanspec.initial_beta = Some(betamu0);
        }
        if noisespec.initial_beta.is_none() {
            noisespec.initial_beta = Some(beta_ls0);
        }
    }
    Ok((meanspec, noisespec))
}

/// Build the (threshold, log-σ) parameter-block pair for a Binomial
/// location-scale family. Shared by the non-wiggle and wiggle Binomial builders;
/// mirrors [`build_gaussian_mean_and_scale_blocks`], with the same raw log-σ
/// design ([`location_scale_log_sigma_design`]), the link-aware joint warm
/// start, and only the log-σ formula's own penalties.
///
/// The log-σ design reaching this builder carries no free constant: the
/// `q = −η_t·e^{−η_σ}` gauge is pinned structurally by
/// [`binomial_log_sigma_gauge_spec`] (σ = 1 at the reference), so no ridge on
/// the raw log-σ coefficients is needed to hold it.
pub(crate) fn build_binomial_threshold_and_scale_blocks(
    y: &Array1<f64>,
    weights: &Array1<f64>,
    link_kind: &InverseLink,
    mean_design: &TermCollectionDesign,
    noise_design: &TermCollectionDesign,
    mean_offset: &Array1<f64>,
    noise_offset: &Array1<f64>,
    mean_log_lambdas: Array1<f64>,
    noise_log_lambdas: Array1<f64>,
    mean_beta_hint: Option<Array1<f64>>,
    noise_beta_hint: Option<Array1<f64>>,
    context: &str,
) -> Result<(ParameterBlockSpec, ParameterBlockSpec), String> {
    let mean_offset = mean_design
        .compose_offset(mean_offset.view(), &format!("{context}: threshold"))
        .map_err(|error| error.to_string())?;
    let noise_offset = noise_design
        .compose_offset(noise_offset.view(), &format!("{context}: log_sigma"))
        .map_err(|error| error.to_string())?;
    // The invariant above, checked rather than assumed. `q = -eta_t*e^{-eta_s}`
    // is unchanged by `(beta_t, b_0) -> (c*beta_t, b_0 + ln c)`, so a log-sigma
    // intercept is an exact likelihood gauge, and the threshold penalty, which
    // scales as `c^2`, drives it to `sigma -> 0`. Both callers pass their spec
    // through `binomial_log_sigma_gauge_spec`; a third that forgot would
    // otherwise fit that collapse silently instead of being named here.
    if !noise_design.intercept_range.is_empty() {
        return Err(GamlssError::UnsupportedConfiguration {
            reason: format!(
                "{context}: the binomial log_sigma design carries an intercept, which is the \
                 exact scale gauge of q = -threshold / sigma; build it from \
                 binomial_log_sigma_gauge_spec"
            ),
        }
        .into());
    }
    let raw_log_sigma_design =
        location_scale_log_sigma_design(&mean_design.design, &noise_design.design)?;
    let mut thresholdspec = build_location_scale_block(
        "threshold",
        mean_design.design.clone(),
        mean_offset,
        mean_design.penalties_as_penalty_matrix(),
        vec![],
        mean_log_lambdas,
        mean_beta_hint,
        0,
        LOCATION_SCALE_N_OUTPUTS,
        &format!("{context}: threshold"),
    )?;
    let mut log_sigmaspec = build_location_scale_block(
        "log_sigma",
        raw_log_sigma_design,
        noise_offset,
        noise_design.penalties_as_penalty_matrix(),
        vec![],
        noise_log_lambdas,
        noise_beta_hint,
        1,
        LOCATION_SCALE_N_OUTPUTS,
        &format!("{context}: log_sigma"),
    )?;
    if thresholdspec.initial_beta.is_none() || log_sigmaspec.initial_beta.is_none() {
        let (beta_t0, beta_ls0) = binomial_location_scalewarm_start(
            y,
            weights,
            link_kind,
            &thresholdspec,
            &log_sigmaspec,
            thresholdspec.initial_beta.as_ref(),
            log_sigmaspec.initial_beta.as_ref(),
        )?;
        if thresholdspec.initial_beta.is_none() {
            thresholdspec.initial_beta = Some(beta_t0);
        }
        if log_sigmaspec.initial_beta.is_none() {
            log_sigmaspec.initial_beta = Some(beta_ls0);
        }
    }
    Ok((thresholdspec, log_sigmaspec))
}

/// Convert a wiggle block's `PenaltySpec`s into the `PenaltyMatrix` list the
/// location-scale wiggle block expects. Shared by the Gaussian and Binomial
/// wiggle builders, which previously inlined the identical match.
pub(crate) fn wiggle_block_penalty_matrices(
    wiggle_block: &ParameterBlockInput,
) -> Vec<PenaltyMatrix> {
    let p_wiggle = wiggle_block.design.ncols();
    wiggle_block
        .penalties
        .iter()
        .map(|spec| match spec {
            crate::model_types::PenaltySpec::Block {
                local, col_range, ..
            } => PenaltyMatrix::Blockwise {
                local: local.clone(),
                col_range: col_range.clone(),
                total_dim: p_wiggle,
            },
            crate::model_types::PenaltySpec::Dense(m) => {
                PenaltyMatrix::Dense(m.clone())
            }
        })
        .collect()
}

/// The unit-scale threshold `eta_t` whose fitted probability is `probability`.
///
/// The family maps a threshold to its linear predictor through
/// `binomial_location_scale_q0`, `q = -eta_t / sigma`, and then sets
/// `mu = F(q)`. At the neutral scale `sigma = 1`, the threshold that
/// reproduces `probability` is therefore the negated link quantile,
/// `eta_t = -F^{-1}(probability)`, not the quantile itself. Seeding with the
/// quantile itself would start every row at the mirrored prevalence (#3526).
pub(crate) fn binomial_location_scale_threshold_from_probability(
    link_kind: &InverseLink,
    probability: f64,
) -> Result<f64, String> {
    // The link quantile of the weighted prevalence is finite only strictly
    // inside (0, 1): a response whose weight sits on one outcome has no finite
    // threshold, and a clamped probability would seed one.
    if !(probability > 0.0 && probability < 1.0) {
        return Err(GamlssError::InvalidInput {
            reason: format!(
                "binomial location-scale warm start requires a weighted prevalence strictly \
                 inside (0, 1); got {probability}"
            ),
        }
        .into());
    }
    let q_target = match link_kind {
        InverseLink::Standard(StandardLink::Logit) => (probability / (1.0 - probability)).ln(),
        InverseLink::Standard(StandardLink::Probit) => standard_normal_quantile(probability)
            .map_err(|err| format!("failed to invert probit warm-start probability: {err}"))?,
        // ln(-ln(1 - p)), with ln(1 - p) formed as ln_1p(-p) so a rare
        // prevalence keeps its digits instead of rounding 1 - p first.
        InverseLink::Standard(StandardLink::CLogLog) => (-(-probability).ln_1p()).ln(),
        other => {
            return Err(GamlssError::UnsupportedConfiguration {
                reason: format!(
                    "binomial location-scale warm start requires logit, probit, or cloglog link, got {other:?}"
                ),
            }
            .into());
        }
    };
    // Invert `q = -eta_t / sigma` at sigma = 1.
    Ok(-q_target)
}

#[cfg(test)]
mod warm_start_prevalence_tests {
    use super::*;

    #[test]
    fn a_prevalence_on_one_outcome_has_no_warm_start_threshold() {
        let logit = InverseLink::Standard(StandardLink::Logit);
        for probability in [0.0, 1.0] {
            let error = binomial_location_scale_threshold_from_probability(&logit, probability)
                .expect_err("a single-outcome prevalence has no finite threshold");
            assert!(error.contains("strictly inside (0, 1)"), "{error}");
        }
        // Non-vacuity: an interior prevalence below the retired `1e-6` clamp
        // maps verbatim to the negated logit, i.e. logit(1 - p).
        let rare = 1.0e-9;
        let eta_t = binomial_location_scale_threshold_from_probability(&logit, rare)
            .expect("an interior prevalence has a threshold");
        assert_eq!(eta_t, -(rare / (1.0 - rare)).ln());
    }

    /// The warm-start threshold must reproduce the prevalence through the
    /// family's own map `mu = F(binomial_location_scale_q0(eta_t, 1))`, not
    /// its mirror image (#3526). The round trip is one link quantile followed
    /// by one inverse link, each accurate to a few ulps in `mu` on this
    /// interior range, so `64 * EPSILON` in absolute `mu` bounds it.
    #[test]
    fn warm_start_threshold_reproduces_the_prevalence_through_the_family_map() {
        let links = [
            InverseLink::Standard(StandardLink::Logit),
            InverseLink::Standard(StandardLink::Probit),
            InverseLink::Standard(StandardLink::CLogLog),
        ];
        for link in &links {
            for probability in [0.01, 0.2, 0.5, 0.85] {
                let eta_t = binomial_location_scale_threshold_from_probability(link, probability)
                    .expect("interior prevalence has a threshold");
                let q = binomial_location_scale_q0(eta_t, 1.0);
                let mu = inverse_link_jet_for_inverse_link(link, q)
                    .expect("inverse-link jet")
                    .mu;
                assert!(
                    (mu - probability).abs() <= 64.0 * f64::EPSILON,
                    "{link:?}: seeded threshold {eta_t} gives mu={mu}, prevalence {probability}"
                );
            }
        }
    }
}

pub(crate) fn weighted_binomial_prevalence(
    y: &Array1<f64>,
    weights: &Array1<f64>,
) -> Result<f64, String> {
    if y.len() != weights.len() {
        return Err(GamlssError::DimensionMismatch { reason: format!(
            "binomial location-scale warm start dimension mismatch: y has length {}, weights have length {}",
            y.len(),
            weights.len()
        ) }.into());
    }
    let mut weight_sum = 0.0;
    let mut success_sum = 0.0;
    for (&yi, &wi) in y.iter().zip(weights.iter()) {
        if !yi.is_finite() {
            return Err(GamlssError::NonFinite {
                reason: format!(
                    "binomial location-scale warm start encountered non-finite response {yi}"
                ),
            }
            .into());
        }
        if !wi.is_finite() || wi < 0.0 {
            return Err(GamlssError::InvalidInput {
                reason: format!(
                    "binomial location-scale warm start requires finite non-negative weights; weight={wi}"
                ),
            }
            .into());
        }
        if wi > 0.0 {
            weight_sum += wi;
            success_sum += wi * yi;
        }
    }
    if !weight_sum.is_finite() || weight_sum <= 0.0 {
        return Err(
            "binomial location-scale warm start requires positive total weight".to_string(),
        );
    }
    Ok(success_sum / weight_sum)
}

pub(crate) fn project_constant_eta_into_block(
    block: &ParameterBlockSpec,
    weights: &Array1<f64>,
    eta: f64,
) -> Result<Array1<f64>, String> {
    // A zero-width block (the intercept-only binomial log-σ once its gauge
    // constant is removed) has no coefficient to project onto.
    if block.design.ncols() == 0 {
        return Ok(Array1::zeros(0));
    }
    let target_eta = Array1::from_elem(block.design.nrows(), eta);
    solve_penalizedweighted_projection(
        &block.design,
        &block.offset,
        &target_eta,
        weights,
        &block.penalties,
        &block.initial_log_lambdas,
        1e-10,
    )
}

// Deterministic warm start for the binomial location-scale model. This stays
// out of the optimizer: it projects a prevalence-matched threshold and neutral
// log-sigma value into the actual penalized block spaces.
pub(crate) fn binomial_location_scalewarm_start(
    y: &Array1<f64>,
    weights: &Array1<f64>,
    link_kind: &InverseLink,
    threshold_block: &ParameterBlockSpec,
    log_sigma_block: &ParameterBlockSpec,
    mean_beta_hint: Option<&Array1<f64>>,
    noise_beta_hint: Option<&Array1<f64>>,
) -> Result<(Array1<f64>, Array1<f64>), String> {
    if let (Some(mean_beta), Some(noise_beta)) = (mean_beta_hint, noise_beta_hint) {
        return Ok((mean_beta.clone(), noise_beta.clone()));
    }

    let beta_threshold = match mean_beta_hint {
        Some(beta) => beta.clone(),
        None => {
            let prevalence = weighted_binomial_prevalence(y, weights)?;
            let eta_t = binomial_location_scale_threshold_from_probability(link_kind, prevalence)?;
            project_constant_eta_into_block(threshold_block, weights, eta_t)?
        }
    };
    let beta_log_sigma = match noise_beta_hint {
        Some(beta) => beta.clone(),
        None => project_constant_eta_into_block(log_sigma_block, weights, 0.0)?,
    };
    Ok((beta_threshold, beta_log_sigma))
}

#[derive(Clone)]
pub struct GaussianLocationScaleTermSpec {
    pub y: Array1<f64>,
    pub weights: Array1<f64>,
    pub meanspec: TermCollectionSpec,
    pub log_sigmaspec: TermCollectionSpec,
    pub mean_offset: Array1<f64>,
    pub log_sigma_offset: Array1<f64>,
}

#[derive(Clone)]
pub(crate) struct GaussianLocationScaleWiggleTermSpec {
    pub y: Array1<f64>,
    pub weights: Array1<f64>,
    pub meanspec: TermCollectionSpec,
    pub log_sigmaspec: TermCollectionSpec,
    pub mean_offset: Array1<f64>,
    pub log_sigma_offset: Array1<f64>,
    pub wiggle_knots: Array1<f64>,
    pub wiggle_degree: usize,
    pub wiggle_block: ParameterBlockInput,
}

#[derive(Clone)]
pub struct BinomialLocationScaleTermSpec {
    pub y: Array1<f64>,
    pub weights: Array1<f64>,
    pub link_kind: InverseLink,
    pub thresholdspec: TermCollectionSpec,
    pub log_sigmaspec: TermCollectionSpec,
    pub threshold_offset: Array1<f64>,
    pub log_sigma_offset: Array1<f64>,
}

#[derive(Clone)]
pub(crate) struct BinomialLocationScaleWiggleTermSpec {
    pub y: Array1<f64>,
    pub weights: Array1<f64>,
    pub link_kind: InverseLink,
    pub thresholdspec: TermCollectionSpec,
    pub log_sigmaspec: TermCollectionSpec,
    pub threshold_offset: Array1<f64>,
    pub log_sigma_offset: Array1<f64>,
    pub wiggle_knots: Array1<f64>,
    pub wiggle_degree: usize,
    pub wiggle_block: ParameterBlockInput,
}

#[derive(Clone, Debug)]
pub struct BlockwiseTermFitResult {
    pub fit: UnifiedFitResult,
    pub meanspec_resolved: TermCollectionSpec,
    pub noisespec_resolved: TermCollectionSpec,
    pub mean_design: TermCollectionDesign,
    pub noise_design: TermCollectionDesign,
}

pub(crate) struct BlockwiseTermWiggleFitResult {
    pub fit: BlockwiseTermFitResult,
    pub wiggle_knots: Array1<f64>,
    pub wiggle_degree: usize,
}

pub(crate) struct BinomialMeanWiggleTermFitResult {
    pub fit: UnifiedFitResult,
    pub resolvedspec: TermCollectionSpec,
    pub design: TermCollectionDesign,
    pub wiggle_knots: Array1<f64>,
    pub wiggle_degree: usize,
}

fn validate_term_collection_design(
    label: &str,
    design: &TermCollectionDesign,
) -> Result<(), String> {
    let p = design.design.ncols();
    let n = design.design.nrows();
    for rows in exact_design_row_chunks(n, p) {
        let chunk = design
            .design
            .try_row_chunk(rows)
            .map_err(|e| format!("{label}.design row chunk materialization failed: {e}"))?;
        validate_all_finite_estimation(&format!("{label}.design"), chunk.iter().copied())
            .map_err(|e| e.to_string())?;
    }
    if design.nullspace_dims.len() != design.penalties.len() {
        return Err(GamlssError::DimensionMismatch {
            reason: format!(
                "{label}.nullspace_dims length mismatch: got {}, expected {}",
                design.nullspace_dims.len(),
                design.penalties.len()
            ),
        }
        .into());
    }
    if design.penaltyinfo.len() != design.penalties.len() {
        return Err(GamlssError::DimensionMismatch {
            reason: format!(
                "{label}.penaltyinfo length mismatch: got {}, expected {}",
                design.penaltyinfo.len(),
                design.penalties.len()
            ),
        }
        .into());
    }
    for (idx, bp) in design.penalties.iter().enumerate() {
        validate_all_finite_estimation(
            &format!("{label}.penalties[{idx}]"),
            bp.local.iter().copied(),
        )
        .map_err(|e| e.to_string())?;
        if bp.col_range.end > p {
            return Err(GamlssError::DimensionMismatch {
                reason: format!(
                    "{label}.penalties[{idx}] col_range {}..{} exceeds design width {}",
                    bp.col_range.start, bp.col_range.end, p
                ),
            }
            .into());
        }
    }
    if let Some(bounds) = design.coefficient_lower_bounds.as_ref() {
        if bounds.len() != p {
            return Err(GamlssError::ConstraintViolation {
                reason: format!(
                    "{label}.coefficient_lower_bounds length mismatch: got {}, expected {p}",
                    bounds.len()
                ),
            }
            .into());
        }
        for (idx, &bound) in bounds.iter().enumerate() {
            if !(bound.is_finite() || bound == f64::NEG_INFINITY) {
                return Err(GamlssError::NonFinite { reason: format!(
                    "{label}.coefficient_lower_bounds[{idx}] must be finite or -inf, got {bound}",
                ) }.into());
            }
        }
    }
    if let Some(constraints) = design.linear_constraints.as_ref() {
        validate_all_finite_estimation(
            &format!("{label}.linear_constraints.a"),
            constraints.a.iter().copied(),
        )
        .map_err(|e| e.to_string())?;
        validate_all_finite_estimation(
            &format!("{label}.linear_constraints.b"),
            constraints.b.iter().copied(),
        )
        .map_err(|e| e.to_string())?;
        if constraints.a.ncols() != p {
            return Err(GamlssError::DimensionMismatch {
                reason: format!(
                    "{label}.linear_constraints.a column mismatch: got {}, expected {p}",
                    constraints.a.ncols()
                ),
            }
            .into());
        }
        if constraints.a.nrows() != constraints.b.len() {
            return Err(GamlssError::DimensionMismatch {
                reason: format!(
                    "{label}.linear_constraints row mismatch: a has {}, b has {}",
                    constraints.a.nrows(),
                    constraints.b.len()
                ),
            }
            .into());
        }
    }
    if design.intercept_range.start > design.intercept_range.end || design.intercept_range.end > p {
        return Err(GamlssError::ConstraintViolation {
            reason: format!(
                "{label}.intercept_range out of bounds: {:?} for {} columns",
                design.intercept_range, p
            ),
        }
        .into());
    }
    Ok(())
}

impl BlockwiseTermFitResult {
    /// Refuses a fit whose numbers are not finite or whose first two blocks do
    /// not have the shape of their designs.
    pub(crate) fn validated(self) -> Result<Self, String> {
        self.fit
            .validate_numeric_finiteness()
            .map_err(|e| e.to_string())?;
        let [mean, noise, ..] = self.fit.block_states.as_slice() else {
            return Err(GamlssError::DimensionMismatch {
                reason: format!(
                    "BlockwiseTermFitResult requires at least 2 block states, got {}",
                    self.fit.block_states.len()
                ),
            }
            .into());
        };
        let n = self.mean_design.design.nrows();
        for (label, state, design) in [
            ("mean", mean, &self.mean_design),
            ("noise", noise, &self.noise_design),
        ] {
            validate_term_collection_design(&format!("blockwise_term.{label}_design"), design)?;
            let (rows, columns) = (design.design.nrows(), design.design.ncols());
            if rows != n || state.eta.len() != n || state.beta.len() != columns {
                return Err(GamlssError::DimensionMismatch {
                    reason: format!(
                        "BlockwiseTermFitResult {label} block has {} rows and {} coefficients for a \
                         {rows}x{columns} design on {n} mean rows",
                        state.eta.len(),
                        state.beta.len()
                    ),
                }
                .into());
            }
        }
        Ok(self)
    }
}

pub struct BinomialLocationScaleFitResult {
    pub fit: BlockwiseTermFitResult,
    pub wiggle_knots: Option<Array1<f64>>,
    pub wiggle_degree: Option<usize>,
    pub beta_link_wiggle: Option<Vec<f64>>,
}

pub struct GaussianLocationScaleFitResult {
    pub fit: BlockwiseTermFitResult,
    pub wiggle_knots: Option<Array1<f64>>,
    pub wiggle_degree: Option<usize>,
    pub beta_link_wiggle: Option<Vec<f64>>,
    /// Response standardization factor applied internally during fitting.
    ///
    /// The Gaussian location-scale path fits on `y / response_scale`. The
    /// returned coefficient `blocks`, `beta`, and link-wiggle knots/coefficients
    /// are already mapped back to **raw response units** (the Location/Mean
    /// block scaled by `response_scale`, the Scale block intercept shifted by
    /// `+ln(response_scale)`), so downstream reconstruction `μ = X_mean·β` comes
    /// out in raw units with no further rescaling.
    ///
    /// The σ reconstruction must scale the floor too to stay
    /// response-scale-equivariant (#884):
    ///
    /// ```text
    /// σ = response_scale·sigma_floor + exp(X_scale·β)
    ///   = response_scale·(sigma_floor + exp(η_internal)).
    /// ```
    ///
    /// The intercept shift carries only the `exp(η)` term; the floor sits
    /// outside the exponential, so it is carried by this factor instead.
    pub response_scale: f64,
    /// The σ floor `b` of the link σ = b + exp(η), in standardized response
    /// units: the recording-grid bound δ/√12 of the standardized response
    /// (`sigma_link::gaussian_resolution_sigma_floor`). It is a property of the
    /// data, so the raw-unit floor `response_scale·sigma_floor` is exactly the
    /// raw grid bound δ_raw/√12.
    pub sigma_floor: f64,
}

/// Fit the index and the warp of a learned link together (#4630).
///
/// Both blocks start where the caller put them, the warp at zero, which is the pilot's fit.
fn fit_binomial_mean_wiggle(
    family: &BinomialMeanWiggleFamily,
    eta_block: ParameterBlockInput,
    wiggle_block: ParameterBlockInput,
    options: &BlockwiseFitOptions,
) -> Result<UnifiedFitResult, String> {
    let blocks = mean_wiggle_specs(eta_block, wiggle_block)?;
    let mut fit = fit_custom_family(family, &blocks, options).map_err(|e| e.to_string())?;
    // The solver does not know the family. Prediction needs its response scale (#2748).
    let likelihood = gam_problem::inverse_link_to_binomial_spec(&family.link_kind)
        .map_err(|error| error.to_string())?;
    fit.likelihood_scale = likelihood.default_scale_metadata();
    fit.likelihood_family = Some(likelihood);
    Ok(fit)
}

/// The blocks of a learned link. The warp ranks below the index: a direction that both can
/// describe on these rows is then not an ambiguity that stops the fit (#2748).
fn mean_wiggle_specs(
    eta_block: ParameterBlockInput,
    wiggle_block: ParameterBlockInput,
) -> Result<Vec<ParameterBlockSpec>, String> {
    Ok(vec![
        eta_block.intospec("eta")?,
        wiggle_block.intospec_with_gauge_priority("wiggle", LINK_WIGGLE_GAUGE_PRIORITY)?,
    ])
}

pub(crate) trait LocationScaleFamilyBuilder {
    type Family: CustomFamily + Clone + Send + Sync + 'static;

    fn meanspec(&self) -> &TermCollectionSpec;
    fn noisespec(&self) -> &TermCollectionSpec;

    fn build_blocks(
        &self,
        theta: &Array1<f64>,
        mean_design: &TermCollectionDesign,
        noise_design: &TermCollectionDesign,
        mean_beta_hint: Option<Array1<f64>>,
        noise_beta_hint: Option<Array1<f64>>,
    ) -> Result<Vec<ParameterBlockSpec>, String>;

    fn build_family(
        &self,
        mean_design: &TermCollectionDesign,
        noise_design: &TermCollectionDesign,
    ) -> Self::Family;

    /// Fit this builder's family over `blocks` at the caller's options. A family
    /// whose Jeffreys/Firth prior arms on evidence overrides this with
    /// `fit_custom_family_arming_on_evidence` (#979). The solver's
    /// `CustomFamilyError` is carried whole (#2937).
    fn fit_blocks(
        &self,
        family: &Self::Family,
        blocks: &[ParameterBlockSpec],
        options: &BlockwiseFitOptions,
    ) -> Result<UnifiedFitResult, FitFailure> {
        fit_custom_family(family, blocks, options).map_err(FitFailure::from)
    }

    fn exact_spatial_joint_supported(&self) -> bool {
        false
    }

    fn require_exact_spatial_joint(&self) -> bool {
        false
    }

    /// The link-wiggle block this model carries after its two primary blocks.
    fn wiggle_block(&self) -> Option<&ParameterBlockInput> {
        None
    }

    /// The certified pilot mode a refit of a nested model enters from (#2940).
    fn nested_start(&self) -> Option<&LocationScaleNestedStart> {
        None
    }

    /// Each block's spatial ψ derivatives. The wiggle block contributes none of
    /// its own: ψ moves it only through the realized mean and noise designs, which
    /// perturb the index and so the basis `B(q)`, and the families' joint ψ hooks
    /// rebuild that from the two primary payloads.
    fn build_psiderivative_blocks(
        &self,
        data: ndarray::ArrayView2<'_, f64>,
        meanspec: &TermCollectionSpec,
        noisespec: &TermCollectionSpec,
        mean_design: &TermCollectionDesign,
        noise_design: &TermCollectionDesign,
    ) -> Result<Vec<Vec<CustomFamilyBlockPsiDerivative>>, String> {
        let mut blocks = vec![
            build_block_spatial_psi_derivatives(data, meanspec, mean_design)?
                .ok_or("missing location-scale mean spatial psi derivatives")?,
            build_block_spatial_psi_derivatives(data, noisespec, noise_design)?
                .ok_or("missing location-scale noise spatial psi derivatives")?,
        ];
        blocks.extend(self.wiggle_block().map(|_| Vec::new()));
        Ok(blocks)
    }
}

/// Append the link-wiggle block to a model's two primary blocks.
///
/// The dynamic monotone wiggle basis is regenerated at full raw width every inner
/// iteration and asserts `x.ncols() == spec.design.ncols()` in `block_geometry`, so
/// it cannot tolerate a canonical-gauge column drop. The level direction the
/// I-spline shares with the primary blocks is therefore routed onto them: their
/// static designs are column-reducible and lifted back via the canonical per-block
/// transform `T`. Both get a lower gauge priority than the wiggle block's, which
/// `build_location_scale_wiggle_block` fixes at 100.
fn append_link_wiggle_block(
    (mut mean, mut noise): (ParameterBlockSpec, ParameterBlockSpec),
    wiggle: &ParameterBlockInput,
    log_lambdas: Array1<f64>,
) -> Result<Vec<ParameterBlockSpec>, String> {
    mean.gauge_priority = LINK_WIGGLE_GAUGE_PRIORITY;
    noise.gauge_priority = LINK_WIGGLE_GAUGE_PRIORITY;
    let wiggle = build_location_scale_wiggle_block(
        "wiggle",
        wiggle.design.clone(),
        wiggle.offset.clone(),
        wiggle_block_penalty_matrices(wiggle),
        wiggle.nullspace_dims.clone(),
        log_lambdas,
        wiggle.initial_beta.clone(),
        mean.design.nrows(),
    )?;
    Ok(vec![mean, noise, wiggle])
}

pub(crate) fn fit_location_scale_terms<B: LocationScaleFamilyBuilder>(
    data: ndarray::ArrayView2<'_, f64>,
    builder: B,
    options: &BlockwiseFitOptions,
    kappa_options: &SpatialLengthScaleOptimizationOptions,
) -> Result<BlockwiseTermFitResult, FitFailure> {
    // Large-n location-scale fits keep the caller's explicit Hessian request.
    // The unified REML evaluator chooses a dense or matrix-free exact
    // representation from the realized (n, p, K) work model, so there is no
    // large-scale downgrade to BFGS here.

    // A refit of a nested model starts its coefficients at the pilot's mode.
    let nested_start = builder.nested_start();
    let mean_beta_hint =
        std::cell::RefCell::new(nested_start.map(|start| start.mean_beta.clone()));
    let noise_beta_hint =
        std::cell::RefCell::new(nested_start.map(|start| start.noise_beta.clone()));
    // The only extra seeds are the selected link-wiggle block's, which the
    // engine built itself, so a refusal here is an engine defect.
    let extra_rho0 = builder
        .wiggle_block()
        .map_or_else(|| Ok(Array1::zeros(0)), initial_log_lambdas_orzeros)
        .map_err(|reason| FitFailure::raised(FailureCategory::Invariant, reason))?;

    let mean_boot_design = build_term_collection_design(data, builder.meanspec())?;
    let noise_boot_design = build_term_collection_design(data, builder.noisespec())?;
    let mean_bootspec =
        freeze_term_collection_from_design(builder.meanspec(), &mean_boot_design)?;
    let noise_bootspec =
        freeze_term_collection_from_design(builder.noisespec(), &noise_boot_design)?;

    let require_exact_spatial_joint = builder.require_exact_spatial_joint();
    let analytic_joint_derivatives_check = if builder.exact_spatial_joint_supported() {
        builder
            .build_psiderivative_blocks(
                data,
                &mean_bootspec,
                &noise_bootspec,
                &mean_boot_design,
                &noise_boot_design,
            )
            .and_then(|blocks| {
                if blocks.is_empty() {
                    Err("analytic psi derivative construction produced no parameter blocks"
                        .to_string())
                } else {
                    Ok(())
                }
            })
    } else {
        Err(
            "analytic spatial psi derivatives are unavailable for this location-scale family"
                .to_string(),
        )
    };
    let analytic_joint_derivatives_available = analytic_joint_derivatives_check.is_ok();
    if require_exact_spatial_joint {
        // A family that requires the exact path declares its ψ derivatives, and
        // they differentiate designs built above, so failing to build them is
        // an engine defect.
        analytic_joint_derivatives_check.map_err(|err| {
            FitFailure::raised(
                FailureCategory::Invariant,
                format!("exact two-block spatial path requires analytic psi derivatives: {err}"),
            )
        })?;
    }
    let mean_penalty_count = mean_boot_design.penalties.len();
    let noise_penalty_count = noise_boot_design.penalties.len();

    // The exact path evaluates the full profiled/Laplace objective over
    // theta = [rho, psi] with the joint Hessian ARC and the mint require.
    let rho_seed = two_block_rho_seed(
        mean_penalty_count,
        noise_penalty_count,
        extra_rho0.as_slice().unwrap_or(&[]),
    );
    // The blocks realized at the seed: every block that owns a ρ
    // coordinate, the noise ridge and the link wiggle included. The
    // family reports its capability on them, and the search takes its ρ
    // domain from them by the #2812 law `fit_custom_family` applies to
    // the same blocks (#2902 item 15). Neither depends on ρ: the domain
    // is a function of each block's design and penalties only.
    let seed_blocks = builder
        .build_blocks(
            &rho_seed,
            &mean_boot_design,
            &noise_boot_design,
            mean_beta_hint.borrow().clone(),
            noise_beta_hint.borrow().clone(),
        )
        .map_err(|reason| FitFailure::raised(FailureCategory::Invariant, reason))?;
    let (rho_lower, rho_upper) =
        crate::fit_orchestration::drivers::realized_blocks_rho_domain(
            &seed_blocks,
            options,
            rho_seed.len(),
        )?;
    let rho_seed = match builder.nested_start() {
        Some(start) => start.warm_rho_seed(
            rho_seed,
            mean_penalty_count + noise_penalty_count,
            &rho_lower,
            &rho_upper,
        )?,
        None => rho_seed,
    };
    let joint_setup = build_two_block_exact_joint_setup(
        data,
        builder.meanspec(),
        builder.noisespec(),
        rho_seed,
        rho_lower,
        rho_upper,
    )?;
    let mean_terms = spatial_length_scale_term_indices(builder.meanspec());
    let noise_terms = spatial_length_scale_term_indices(builder.noisespec());
    // The blocks at ρ, entered from the last mode; the first blocks' own starts
    // become the hints where nothing better is known yet.
    let hinted_blocks = |rho: &Array1<f64>,
                         designs: &[TermCollectionDesign]|
     -> Result<Vec<ParameterBlockSpec>, String> {
        let blocks = builder.build_blocks(
            rho,
            &designs[0],
            &designs[1],
            mean_beta_hint.borrow().clone(),
            noise_beta_hint.borrow().clone(),
        )?;
        for (hint, block) in [&mean_beta_hint, &noise_beta_hint].into_iter().zip(&blocks) {
            let mut hint = hint.borrow_mut();
            if hint.is_none() {
                hint.clone_from(&block.initial_beta);
            }
        }
        Ok(blocks)
    };
    // Every evaluation starts from the certified mode of the accepted outer iterate, never from
    // the last trial's: a trial the optimizer rejected would otherwise choose the inner mode of
    // the next one, and the criterion would depend on the order of the search.
    let walk_signals = crate::exact_mode_branch::OuterWalkSignals::default();
    let exact_mode_branch = std::cell::RefCell::new(
        crate::exact_mode_branch::ExactCoefficientModeBranch::new(walk_signals.clone()),
    );
    let outer_policy = {
        // The family reports its capability on the seed blocks.
        let policy_family = builder.build_family(&mean_boot_design, &noise_boot_design);
        let mut policy = crate::custom_family::CustomFamily::outer_derivative_policy(
            &policy_family,
            &seed_blocks,
            options,
        );
        if !analytic_joint_derivatives_available {
            // Capability must not exceed what the analytic derivatives path can
            // supply: the evaluation below refuses otherwise.
            policy.capability =
                crate::custom_family::ExactOuterDerivativeOrder::First;
        }
        policy
    };
    let mut solved = optimize_spatial_length_scale_exact_joint_typed(
        data,
        &[builder.meanspec().clone(), builder.noisespec().clone()],
        &[mean_terms, noise_terms],
        kappa_options,
        &joint_setup,
        analytic_joint_derivatives_available,
        analytic_joint_derivatives_available,
        Some(walk_signals),
        outer_policy,
        // The final coefficient fit: the solver's error is carried whole
        // (#2937). Its blocks are built from designs the engine built
        // from a validated spec, so failing to build them, or a fit
        // missing its own blocks, is an engine defect.
        |theta,
         specs: &[TermCollectionSpec],
         designs: &[TermCollectionDesign],
         provenance| {
            assert_eq!(
                specs.len(),
                2,
                "joint spatial closure expects exactly two block specs (mean, noise); got {}",
                specs.len(),
            );
            assert_eq!(
                designs.len(),
                2,
                "joint spatial closure expects exactly two block designs (mean, noise); got {}",
                designs.len(),
            );
            let rho = theta.slice(s![..joint_setup.rho_dim()]).to_owned();
            let fit = {
                let blocks = hinted_blocks(&rho, designs)
                    .map_err(|reason| FitFailure::raised(FailureCategory::Invariant, reason))?;
                let family = builder.build_family(&designs[0], &designs[1]);
                // Branch on whether the κ optimizer drives rho.
                //
                // * `log_kappa_dim() > 0 && kappa_options.enabled` ⇒
                //   the outer (ρ, ψ) optimizer is active and
                //   passes each candidate ρ to this closure;
                //   the inner fit must hold log-lambdas fixed
                //   at the supplied ρ so the outer derivative
                //   has a well-defined directional gradient.
                //
                // * Otherwise (κ disabled via the locked-κ
                //   short-circuit, or no spatial terms at all)
                //   the fast path in
                //   `optimize_spatial_length_scale_exact_joint_typed`
                //   calls this closure exactly once at
                //   `theta = theta0`; ρ must still be optimized
                //   from data because the user never pinned it.
                //   `fit_custom_family` performs the joint
                //   ρ + coefficient REML fit at the user's
                //   (now-fixed) kernel scale, which is the
                //   intended behaviour when `length_scale=…` is
                //   set on every spatial term.
                if joint_setup.log_kappa_dim() > 0 && kappa_options.enabled {
                    let (certified_outer, mode) = match provenance {
                        SpatialFitProvenance::Certified { outer, mode } => (outer, mode),
                        SpatialFitProvenance::NoOuterOptimization => {
                            return Err(FitFailure::raised(
                                FailureCategory::Invariant,
                                "active GAMLSS spatial optimization returned no certified outer provenance",
                            ));
                        }
                    };
                    let exact_options = crate::outer_subsample::exact_outer_options(options);
                    fit_custom_family_fixed_log_lambdas_from_owned_mode(
                        &family,
                        &blocks,
                        &exact_options,
                        mode,
                        theta,
                        certified_outer,
                    )?
                } else {
                    builder.fit_blocks(&family, &blocks, options)?
                }
            };
            // Every location-scale family orders its blocks [mean, noise, ...].
            for (index, hint) in [&mean_beta_hint, &noise_beta_hint].into_iter().enumerate() {
                let state = fit.block_states.get(index).ok_or_else(|| {
                    assembly_failure(format!("location-scale fit is missing block {index}"))
                })?;
                *hint.borrow_mut() = Some(state.beta.clone());
            }
            Ok(fit)
        },
        |theta,
         specs: &[TermCollectionSpec],
         designs: &[TermCollectionDesign],
         eval_mode,
         _| {
            use gam_problem::EvalMode;
            if !analytic_joint_derivatives_available {
                return Err(
                    "analytic spatial psi derivatives are unavailable for this exact two-block path"
                        .to_string().into(),
                );
            }
            let rho = theta.slice(s![..joint_setup.rho_dim()]).to_owned();
            let blocks = hinted_blocks(&rho, designs)?;
            let family = builder.build_family(&designs[0], &designs[1]);
            let psiderivative_blocks = builder.build_psiderivative_blocks(
                data,
                &specs[0],
                &specs[1],
                &designs[0],
                &designs[1],
            )?;
            let hyper_layout = crate::custom_family::CustomFamilyHyperLayout::new(
                psiderivative_blocks,
                Vec::new(),
                theta.slice(s![joint_setup.rho_dim()..]).to_owned(),
            )?;
            let start = exact_mode_branch.borrow_mut().candidates(eval_mode, theta, &rho).1;
            // The spatial driver evaluates every row, so the family sees
            // no inherited pilot mask and no automatic sample.
            let eval_options = crate::outer_subsample::exact_outer_options(options);
            let owned = evaluate_custom_family_joint_hyper_owned(
                &family,
                &blocks,
                &eval_options,
                &rho,
                &hyper_layout,
                start[0].as_ref(),
                eval_mode,
            )?;
            exact_mode_branch.borrow_mut().record_value(
                eval_mode,
                theta,
                owned.result.warm_start.clone(),
                owned.result.inner_converged,
            );
            // An unconverged inner state is neither a fit nor a seed (#2902).
            if !owned.result.inner_converged {
                return Err(
                    "exact two-block spatial inner solve did not converge".to_string().into(),
                );
            }
            if matches!(eval_mode, EvalMode::ValueGradientHessian)
                && !owned.result.outer_hessian.is_analytic()
            {
                return Err(
                    "exact two-block spatial objective requires a full joint [rho, psi] hessian"
                    .to_string().into(),
                );
            }
            Ok(ExactJointEvaluation {
                objective: owned.result.objective,
                gradient: owned.result.gradient,
                hessian: owned.result.outer_hessian,
                mode: owned.mode,
            })
        },
        |_: &Array1<f64>| Ok(gam_solve::rho_optimizer::SeedOutcome::NoSlot),
    )
    .map_err(|failure| failure.context("exact two-block spatial optimization failed"))?;

    BlockwiseTermFitResult {
        fit: solved.fit,
        meanspec_resolved: solved.resolved_specs.remove(0),
        noisespec_resolved: solved.resolved_specs.remove(0),
        mean_design: solved.designs.remove(0),
        noise_design: solved.designs.remove(0),
    }
    .validated()
    .map_err(assembly_failure)
}

/// A fit result that failed its own assembly checks (finiteness, block count,
/// shapes against its designs): an engine defect (#2937).
pub(crate) fn assembly_failure(reason: String) -> FitFailure {
    FitFailure::raised(FailureCategory::Invariant, reason)
}

/// A caller's spec or data refused by this module's validators, which only
/// check what the caller supplied (#2937).
pub(crate) fn input_failure(reason: String) -> FitFailure {
    FitFailure::raised(FailureCategory::Input, reason)
}

/// The requested link wiggle (its degree, knot count and penalty orders) could
/// not be built on the pilot's predictor (#2937).
pub(crate) fn wiggle_basis_failure(reason: String) -> FitFailure {
    FitFailure::raised(FailureCategory::Input, reason)
}

pub(crate) struct GaussianLocationScaleTermBuilder {
    pub(crate) y: Array1<f64>,
    pub(crate) weights: Array1<f64>,
    /// σ floor of the fitted response, `gaussian_resolution_sigma_floor(y, weights)`.
    pub(crate) sigma_floor: f64,
    pub(crate) meanspec: TermCollectionSpec,
    pub(crate) noisespec: TermCollectionSpec,
    pub(crate) mean_offset: Array1<f64>,
    pub(crate) noise_offset: Array1<f64>,
}

impl LocationScaleFamilyBuilder for GaussianLocationScaleTermBuilder {
    type Family = GaussianLocationScaleFamily;

    fn meanspec(&self) -> &TermCollectionSpec {
        &self.meanspec
    }

    fn noisespec(&self) -> &TermCollectionSpec {
        &self.noisespec
    }

    fn exact_spatial_joint_supported(&self) -> bool {
        true
    }

    fn build_blocks(
        &self,
        theta: &Array1<f64>,
        mean_design: &TermCollectionDesign,
        noise_design: &TermCollectionDesign,
        mean_beta_hint: Option<Array1<f64>>,
        noise_beta_hint: Option<Array1<f64>>,
    ) -> Result<Vec<ParameterBlockSpec>, String> {
        let layout = GamlssLambdaLayout::two_block(
            mean_design.penalties.len(),
            noise_design.penalties.len(),
        );
        layout.validate_theta_len(theta.len(), "gaussian location-scale")?;
        let (meanspec, noisespec) = build_gaussian_mean_and_scale_blocks(
            &self.y,
            &self.weights,
            mean_design,
            noise_design,
            &self.mean_offset,
            &self.noise_offset,
            layout.mean_from(theta),
            layout.noise_from(theta),
            mean_beta_hint,
            noise_beta_hint,
            "GaussianLocationScale::build_blocks",
        )?;
        Ok(vec![meanspec, noisespec])
    }

    fn build_family(
        &self,
        mean_design: &TermCollectionDesign,
        noise_design: &TermCollectionDesign,
    ) -> Self::Family {
        let preparednoise_design =
            location_scale_log_sigma_design(&mean_design.design, &noise_design.design)
                .expect("the location-scale log-sigma design should match block construction");
        GaussianLocationScaleFamily {
            y: self.y.clone(),
            weights: self.weights.clone(),
            mu_design: Some(mean_design.design.clone()),
            log_sigma_design: Some(preparednoise_design),
            sigma_floor: self.sigma_floor,
            policy: gam_runtime::resource::ResourcePolicy::default_library(),
            cached_row_scalars: std::sync::RwLock::new(None),
        }
    }
}

pub(crate) struct GaussianLocationScaleWiggleTermBuilder {
    pub(crate) y: Array1<f64>,
    pub(crate) weights: Array1<f64>,
    /// σ floor of the fitted response, `gaussian_resolution_sigma_floor(y, weights)`.
    pub(crate) sigma_floor: f64,
    pub(crate) meanspec: TermCollectionSpec,
    pub(crate) noisespec: TermCollectionSpec,
    pub(crate) mean_offset: Array1<f64>,
    pub(crate) noise_offset: Array1<f64>,
    pub(crate) wiggle_knots: Array1<f64>,
    pub(crate) wiggle_degree: usize,
    pub(crate) wiggle_block: ParameterBlockInput,
    /// The wiggle-free pilot's certified mode, which this model nests.
    pub(crate) nested_start: LocationScaleNestedStart,
}

impl LocationScaleFamilyBuilder for GaussianLocationScaleWiggleTermBuilder {
    type Family = GaussianLocationScaleWiggleFamily;

    fn fit_blocks(
        &self,
        family: &Self::Family,
        blocks: &[ParameterBlockSpec],
        options: &BlockwiseFitOptions,
    ) -> Result<UnifiedFitResult, FitFailure> {
        crate::custom_family::fit_custom_family_arming_on_evidence(family, blocks, options)
            .map_err(FitFailure::from)
    }

    fn meanspec(&self) -> &TermCollectionSpec {
        &self.meanspec
    }

    fn noisespec(&self) -> &TermCollectionSpec {
        &self.noisespec
    }

    fn exact_spatial_joint_supported(&self) -> bool {
        true
    }

    fn require_exact_spatial_joint(&self) -> bool {
        true
    }

    fn wiggle_block(&self) -> Option<&ParameterBlockInput> {
        Some(&self.wiggle_block)
    }

    fn nested_start(&self) -> Option<&LocationScaleNestedStart> {
        Some(&self.nested_start)
    }

    fn build_blocks(
        &self,
        theta: &Array1<f64>,
        mean_design: &TermCollectionDesign,
        noise_design: &TermCollectionDesign,
        mean_beta_hint: Option<Array1<f64>>,
        noise_beta_hint: Option<Array1<f64>>,
    ) -> Result<Vec<ParameterBlockSpec>, String> {
        let layout = GamlssLambdaLayout::withwiggle(
            mean_design.penalties.len(),
            noise_design.penalties.len(),
            self.wiggle_block.penalties.len(),
        );
        layout.validate_theta_len(theta.len(), "gaussian location-scale wiggle")?;
        let primary = build_gaussian_mean_and_scale_blocks(
            &self.y,
            &self.weights,
            mean_design,
            noise_design,
            &self.mean_offset,
            &self.noise_offset,
            layout.mean_from(theta),
            layout.noise_from(theta),
            mean_beta_hint,
            noise_beta_hint,
            "GaussianLocationScaleWiggle::build_blocks",
        )?;
        append_link_wiggle_block(primary, &self.wiggle_block, layout.wiggle_from(theta))
    }

    fn build_family(
        &self,
        mean_design: &TermCollectionDesign,
        noise_design: &TermCollectionDesign,
    ) -> Self::Family {
        let preparednoise_design =
            location_scale_log_sigma_design(&mean_design.design, &noise_design.design).expect(
                "the location-scale log-sigma design should match wiggle block construction",
            );
        GaussianLocationScaleWiggleFamily {
            y: self.y.clone(),
            weights: self.weights.clone(),
            mu_design: Some(mean_design.design.clone()),
            log_sigma_design: Some(preparednoise_design),
            sigma_floor: self.sigma_floor,
            wiggle_knots: self.wiggle_knots.clone(),
            wiggle_degree: self.wiggle_degree,
            policy: gam_runtime::resource::ResourcePolicy::default_library(),
            jeffreys_armed: true,
        }
    }
}

pub(crate) struct BinomialLocationScaleTermBuilder {
    pub(crate) y: Array1<f64>,
    pub(crate) weights: Array1<f64>,
    pub(crate) link_kind: InverseLink,
    pub(crate) meanspec: TermCollectionSpec,
    pub(crate) noisespec: TermCollectionSpec,
    pub(crate) mean_offset: Array1<f64>,
    pub(crate) noise_offset: Array1<f64>,
}

impl LocationScaleFamilyBuilder for BinomialLocationScaleTermBuilder {
    type Family = BinomialLocationScaleFamily;

    fn fit_blocks(
        &self,
        family: &Self::Family,
        blocks: &[ParameterBlockSpec],
        options: &BlockwiseFitOptions,
    ) -> Result<UnifiedFitResult, FitFailure> {
        crate::custom_family::fit_custom_family_arming_on_evidence(family, blocks, options)
            .map_err(FitFailure::from)
    }

    fn meanspec(&self) -> &TermCollectionSpec {
        &self.meanspec
    }

    fn noisespec(&self) -> &TermCollectionSpec {
        &self.noisespec
    }

    fn exact_spatial_joint_supported(&self) -> bool {
        true
    }

    fn require_exact_spatial_joint(&self) -> bool {
        true
    }

    fn build_blocks(
        &self,
        theta: &Array1<f64>,
        mean_design: &TermCollectionDesign,
        noise_design: &TermCollectionDesign,
        mean_beta_hint: Option<Array1<f64>>,
        noise_beta_hint: Option<Array1<f64>>,
    ) -> Result<Vec<ParameterBlockSpec>, String> {
        let layout = GamlssLambdaLayout::two_block(
            mean_design.penalties.len(),
            noise_design.penalties.len(),
        );
        layout.validate_theta_len(theta.len(), "binomial location-scale")?;
        let (thresholdspec, log_sigmaspec) = build_binomial_threshold_and_scale_blocks(
            &self.y,
            &self.weights,
            &self.link_kind,
            mean_design,
            noise_design,
            &self.mean_offset,
            &self.noise_offset,
            layout.mean_from(theta),
            layout.noise_from(theta),
            mean_beta_hint,
            noise_beta_hint,
            "BinomialLocationScale::build_blocks",
        )?;
        Ok(vec![thresholdspec, log_sigmaspec])
    }

    fn build_family(
        &self,
        mean_design: &TermCollectionDesign,
        noise_design: &TermCollectionDesign,
    ) -> Self::Family {
        let raw_log_sigma_design =
            location_scale_log_sigma_design(&mean_design.design, &noise_design.design)
                .expect("the location-scale log-sigma design should match block construction");
        BinomialLocationScaleFamily {
            y: self.y.clone(),
            weights: self.weights.clone(),
            link_kind: self.link_kind.clone(),
            threshold_design: Some(mean_design.design.clone()),
            log_sigma_design: Some(raw_log_sigma_design),
            policy: gam_runtime::resource::ResourcePolicy::default_library(),
            jeffreys_armed: false,
        }
    }
}

pub(crate) struct BinomialLocationScaleWiggleTermBuilder {
    pub(crate) y: Array1<f64>,
    pub(crate) weights: Array1<f64>,
    pub(crate) link_kind: InverseLink,
    pub(crate) meanspec: TermCollectionSpec,
    pub(crate) noisespec: TermCollectionSpec,
    pub(crate) mean_offset: Array1<f64>,
    pub(crate) noise_offset: Array1<f64>,
    pub(crate) wiggle_knots: Array1<f64>,
    pub(crate) wiggle_degree: usize,
    pub(crate) wiggle_block: ParameterBlockInput,
}

impl LocationScaleFamilyBuilder for BinomialLocationScaleWiggleTermBuilder {
    type Family = BinomialLocationScaleWiggleFamily;

    fn fit_blocks(
        &self,
        family: &Self::Family,
        blocks: &[ParameterBlockSpec],
        options: &BlockwiseFitOptions,
    ) -> Result<UnifiedFitResult, FitFailure> {
        crate::custom_family::fit_custom_family_arming_on_evidence(family, blocks, options)
            .map_err(FitFailure::from)
    }

    fn meanspec(&self) -> &TermCollectionSpec {
        &self.meanspec
    }

    fn noisespec(&self) -> &TermCollectionSpec {
        &self.noisespec
    }

    fn exact_spatial_joint_supported(&self) -> bool {
        true
    }

    fn require_exact_spatial_joint(&self) -> bool {
        true
    }

    fn wiggle_block(&self) -> Option<&ParameterBlockInput> {
        Some(&self.wiggle_block)
    }

    fn build_blocks(
        &self,
        theta: &Array1<f64>,
        mean_design: &TermCollectionDesign,
        noise_design: &TermCollectionDesign,
        mean_beta_hint: Option<Array1<f64>>,
        noise_beta_hint: Option<Array1<f64>>,
    ) -> Result<Vec<ParameterBlockSpec>, String> {
        let layout = GamlssLambdaLayout::withwiggle(
            mean_design.penalties.len(),
            noise_design.penalties.len(),
            self.wiggle_block.penalties.len(),
        );
        layout.validate_theta_len(theta.len(), "wiggle location-scale")?;
        let primary = build_binomial_threshold_and_scale_blocks(
            &self.y,
            &self.weights,
            &self.link_kind,
            mean_design,
            noise_design,
            &self.mean_offset,
            &self.noise_offset,
            layout.mean_from(theta),
            layout.noise_from(theta),
            mean_beta_hint,
            noise_beta_hint,
            "BinomialLocationScaleWiggle::build_blocks",
        )?;
        append_link_wiggle_block(primary, &self.wiggle_block, layout.wiggle_from(theta))
    }

    fn build_family(
        &self,
        mean_design: &TermCollectionDesign,
        noise_design: &TermCollectionDesign,
    ) -> Self::Family {
        let raw_log_sigma_design =
            location_scale_log_sigma_design(&mean_design.design, &noise_design.design)
                .expect("the location-scale log-sigma design should match block construction");
        BinomialLocationScaleWiggleFamily {
            y: self.y.clone(),
            weights: self.weights.clone(),
            link_kind: self.link_kind.clone(),
            threshold_design: Some(mean_design.design.clone()),
            log_sigma_design: Some(raw_log_sigma_design),
            wiggle_knots: self.wiggle_knots.clone(),
            wiggle_degree: self.wiggle_degree,
            policy: gam_runtime::resource::ResourcePolicy::default_library(),
            jeffreys_armed: false,
        }
    }
}

pub(crate) fn fit_gaussian_location_scale_terms(
    data: ndarray::ArrayView2<'_, f64>,
    spec: GaussianLocationScaleTermSpec,
    options: &BlockwiseFitOptions,
    kappa_options: &SpatialLengthScaleOptimizationOptions,
) -> Result<BlockwiseTermFitResult, FitFailure> {
    validate_gaussian_location_scale_termspec(data, &spec, "fit_gaussian_location_scale_terms")
        .map_err(input_failure)?;
    let sigma_floor = gaussian_resolution_sigma_floor(spec.y.view(), spec.weights.view())
        .map_err(input_failure)?;
    fit_location_scale_terms(
        data,
        GaussianLocationScaleTermBuilder {
            y: spec.y,
            weights: spec.weights,
            sigma_floor,
            meanspec: spec.meanspec,
            noisespec: spec.log_sigmaspec,
            mean_offset: spec.mean_offset,
            noise_offset: spec.log_sigma_offset,
        },
        options,
        kappa_options,
    )
}

pub(crate) fn fit_gaussian_location_scalewiggle_terms(
    data: ndarray::ArrayView2<'_, f64>,
    spec: GaussianLocationScaleWiggleTermSpec,
    nested_start: LocationScaleNestedStart,
    options: &BlockwiseFitOptions,
    kappa_options: &SpatialLengthScaleOptimizationOptions,
) -> Result<BlockwiseTermFitResult, FitFailure> {
    validate_gaussian_location_scalewiggle_termspec(
        data,
        &spec,
        "fit_gaussian_location_scalewiggle_terms",
    )
    .map_err(input_failure)?;
    let sigma_floor = gaussian_resolution_sigma_floor(spec.y.view(), spec.weights.view())
        .map_err(input_failure)?;
    fit_location_scale_terms(
        data,
        GaussianLocationScaleWiggleTermBuilder {
            y: spec.y,
            weights: spec.weights,
            sigma_floor,
            meanspec: spec.meanspec,
            noisespec: spec.log_sigmaspec,
            mean_offset: spec.mean_offset,
            noise_offset: spec.log_sigma_offset,
            wiggle_knots: spec.wiggle_knots,
            wiggle_degree: spec.wiggle_degree,
            wiggle_block: spec.wiggle_block,
            nested_start,
        },
        options,
        kappa_options,
    )
}

pub(crate) fn select_gaussian_location_scale_link_wiggle_basis_from_pilot(
    pilot: &BlockwiseTermFitResult,
    wiggle_cfg: &WiggleBlockConfig,
    wiggle_penalty_orders: &[usize],
) -> Result<SelectedWiggleBasis, FitFailure> {
    let q_seed = pilot
        .fit
        .block_states
        .first()
        .ok_or_else(|| {
            assembly_failure("pilot Gaussian wiggle fit is missing mean block".to_string())
        })?
        .eta
        .view();
    select_wiggle_basis_from_seed(q_seed, wiggle_cfg, wiggle_penalty_orders)
        .map_err(wiggle_basis_failure)
}

/// Refit the Gaussian location-scale model with the link wiggle selected on
/// `pilot`'s predictor, entering from the pilot's certified mode of the mean and
/// log-σ blocks (`LocationScaleNestedStart`, #2940).
pub(crate) fn fit_gaussian_location_scale_terms_with_selected_wiggle(
    data: ndarray::ArrayView2<'_, f64>,
    spec: GaussianLocationScaleTermSpec,
    pilot: &BlockwiseTermFitResult,
    selected_wiggle_basis: SelectedWiggleBasis,
    options: &BlockwiseFitOptions,
    kappa_options: &SpatialLengthScaleOptimizationOptions,
) -> Result<BlockwiseTermWiggleFitResult, FitFailure> {
    let nested_start = LocationScaleNestedStart::from_gaussian_pilot(pilot)?;
    let SelectedWiggleBasis {
        knots: wiggle_knots,
        degree: wiggle_degree,
        block: wiggle_block,
        ..
    } = selected_wiggle_basis;
    let solved = fit_gaussian_location_scalewiggle_terms(
        data,
        GaussianLocationScaleWiggleTermSpec {
            y: spec.y,
            weights: spec.weights,
            meanspec: spec.meanspec,
            log_sigmaspec: spec.log_sigmaspec,
            mean_offset: spec.mean_offset,
            log_sigma_offset: spec.log_sigma_offset,
            wiggle_knots: wiggle_knots.clone(),
            wiggle_degree,
            wiggle_block,
        },
        nested_start,
        options,
        kappa_options,
    )?;

    Ok(BlockwiseTermWiggleFitResult {
        fit: solved,
        wiggle_knots,
        wiggle_degree,
    })
}

/// Pin the exact likelihood gauge of the binomial location-scale predictor in
/// the log-σ formula itself.
///
/// The likelihood sees the threshold and log-σ blocks only through
/// `q = −η_t·e^{−η_σ}`, so for any `c > 0` the move
/// `(η_t, η_σ) → (c·η_t, η_σ + log c)` leaves every row's `q` unchanged. The
/// constant log-σ direction therefore carries no information: it is the
/// overall scale of `q`, which the threshold coefficients already own. Worse,
/// the threshold penalty scales as `c²·β_tᵀS_tβ_t` along that move, so a free
/// log-σ constant is a descent direction of the penalized objective toward
/// `η_t → 0, σ → 0` that no likelihood term stops.
///
/// The standard heteroskedastic-probit normalization removes the direction
/// instead of shrinking it: σ = 1 at the reference point (`η_σ = 0` there),
/// i.e. the log-σ block has no free intercept. Every fitted `q` of the full
/// model is still reachable (pick `c = e^{b_0}`), so nothing identified is
/// lost, and the block keeps only its formula-native penalties — no ridge on
/// raw coefficients whose metric, and so whose fitted σ(x), would depend on
/// the covariates' units (#3879).
///
/// The level is stored on the spec, so the saved model and every prediction
/// rebuild the same intercept-free log-σ design. The log-σ formulas that reach
/// here are parametric-linear (`validate_binomial_log_sigma_identifiable`
/// refuses smooth and random-effect scale formulas), and a linear block never
/// re-spans the constant once the intercept is gone: a pure-indicator
/// interaction already drops its reference cell, which is exactly the σ = 1
/// reference. An intercept-only log-σ with a known, varying offset therefore
/// becomes a zero-width block, σ = e^{offset}.
pub(crate) fn binomial_log_sigma_gauge_spec(mut spec: TermCollectionSpec) -> TermCollectionSpec {
    spec.level = gam_terms::smooth::ModelLevel::NoIntercept;
    spec
}

pub(crate) fn fit_binomial_location_scale_terms(
    data: ndarray::ArrayView2<'_, f64>,
    spec: BinomialLocationScaleTermSpec,
    options: &BlockwiseFitOptions,
    kappa_options: &SpatialLengthScaleOptimizationOptions,
) -> Result<BlockwiseTermFitResult, FitFailure> {
    validate_binomial_location_scale_termspec(data, &spec, "fit_binomial_location_scale_terms")
        .map_err(input_failure)?;
    let noisespec = binomial_log_sigma_gauge_spec(spec.log_sigmaspec);
    fit_location_scale_terms(
        data,
        BinomialLocationScaleTermBuilder {
            y: spec.y,
            weights: spec.weights,
            link_kind: spec.link_kind,
            meanspec: spec.thresholdspec,
            noisespec,
            mean_offset: spec.threshold_offset,
            noise_offset: spec.log_sigma_offset,
        },
        options,
        kappa_options,
    )
}

pub(crate) fn fit_binomial_location_scalewiggle_terms(
    data: ndarray::ArrayView2<'_, f64>,
    spec: BinomialLocationScaleWiggleTermSpec,
    options: &BlockwiseFitOptions,
    kappa_options: &SpatialLengthScaleOptimizationOptions,
) -> Result<BlockwiseTermFitResult, FitFailure> {
    validate_binomial_location_scalewiggle_termspec(
        data,
        &spec,
        "fit_binomial_location_scalewiggle_terms",
    )
    .map_err(input_failure)?;
    let noisespec = binomial_log_sigma_gauge_spec(spec.log_sigmaspec);
    fit_location_scale_terms(
        data,
        BinomialLocationScaleWiggleTermBuilder {
            y: spec.y,
            weights: spec.weights,
            link_kind: spec.link_kind,
            meanspec: spec.thresholdspec,
            noisespec,
            mean_offset: spec.threshold_offset,
            noise_offset: spec.log_sigma_offset,
            wiggle_knots: spec.wiggle_knots,
            wiggle_degree: spec.wiggle_degree,
            wiggle_block: spec.wiggle_block,
        },
        options,
        kappa_options,
    )
}

pub(crate) fn select_binomial_location_scale_link_wiggle_basis_from_pilot(
    pilot: &BlockwiseTermFitResult,
    wiggle_cfg: &WiggleBlockConfig,
    wiggle_penalty_orders: &[usize],
) -> Result<SelectedWiggleBasis, FitFailure> {
    let eta_t = pilot
        .fit
        .block_states
        .first()
        .ok_or_else(|| assembly_failure("pilot fit is missing threshold block".to_string()))?
        .eta
        .view();
    let eta_ls = pilot
        .fit
        .block_states
        .get(1)
        .ok_or_else(|| assembly_failure("pilot fit is missing log_sigma block".to_string()))?
        .eta
        .view();
    let sigma = eta_ls.mapv(safe_exp);
    let q_seed = Array1::from_iter(eta_t.iter().zip(sigma.iter()).map(|(&t, &s)| -t / s));
    select_wiggle_basis_from_seed(q_seed.view(), wiggle_cfg, wiggle_penalty_orders)
        .map_err(wiggle_basis_failure)
}

pub(crate) fn fit_binomial_location_scale_terms_with_selected_wiggle(
    data: ndarray::ArrayView2<'_, f64>,
    spec: BinomialLocationScaleTermSpec,
    selected_wiggle_basis: SelectedWiggleBasis,
    options: &BlockwiseFitOptions,
    kappa_options: &SpatialLengthScaleOptimizationOptions,
) -> Result<BlockwiseTermWiggleFitResult, FitFailure> {
    let SelectedWiggleBasis {
        knots: wiggle_knots,
        degree: wiggle_degree,
        block: wiggle_block,
        ..
    } = selected_wiggle_basis;
    let solved = fit_binomial_location_scalewiggle_terms(
        data,
        BinomialLocationScaleWiggleTermSpec {
            y: spec.y,
            weights: spec.weights,
            link_kind: spec.link_kind,
            thresholdspec: spec.thresholdspec,
            log_sigmaspec: spec.log_sigmaspec,
            threshold_offset: spec.threshold_offset,
            log_sigma_offset: spec.log_sigma_offset,
            wiggle_knots: wiggle_knots.clone(),
            wiggle_degree,
            wiggle_block,
        },
        options,
        kappa_options,
    )?;

    Ok(BlockwiseTermWiggleFitResult {
        fit: solved,
        wiggle_knots,
        wiggle_degree,
    })
}

pub(crate) fn select_binomial_mean_link_wiggle_basis_from_pilot(
    pilot_design: &TermCollectionDesign,
    pilot_fit: &UnifiedFitResult,
    wiggle_cfg: &WiggleBlockConfig,
    wiggle_penalty_orders: &[usize],
) -> Result<SelectedWiggleBasis, FitFailure> {
    let q_seed = pilot_design
        .apply(pilot_fit.beta.view())
        .map_err(|error| assembly_failure(error.to_string()))?;
    select_centred_warp_from_seed(q_seed.view(), wiggle_cfg, wiggle_penalty_orders)
        .map_err(wiggle_basis_failure)
}

pub(crate) fn fit_binomial_mean_wiggle_terms_with_selected_basis(
    data: ndarray::ArrayView2<'_, f64>,
    pilot_spec: &TermCollectionSpec,
    pilot_design: &TermCollectionDesign,
    pilot_fit: &UnifiedFitResult,
    y: &Array1<f64>,
    weights: &Array1<f64>,
    link_kind: InverseLink,
    selected_wiggle_basis: SelectedWiggleBasis,
    options: &BlockwiseFitOptions,
) -> Result<BinomialMeanWiggleTermFitResult, String> {
    // The joint `[rho, psi]` box rule, shared with the standard spatial route
    // (`spatial_optimization.rs` is `include!`d into `drivers`, so it lives at
    // the module root).
    use crate::fit_orchestration::drivers::joint_rho_resolvability_domain;

    validate_term_weights(
        data,
        y.len(),
        weights,
        "fit_binomial_mean_wiggle_terms_with_selected_basis",
    )?;
    validate_binomial_response(y, "fit_binomial_mean_wiggle_terms_with_selected_basis")?;

    if matches!(link_kind, InverseLink::Standard(StandardLink::Identity)) {
        return Err(GamlssError::UnsupportedConfiguration {
            reason: "a binomial fit with a learned link cannot start from the identity link"
                .to_string(),
        }
        .into());
    }
    gam_terms::inference::formula_dsl::require_binomial_inverse_link_supports_joint_wiggle(
        &link_kind,
        "fit_binomial_mean_wiggle_terms_with_selected_basis",
    )?;
    let SelectedWiggleBasis {
        knots: wiggle_knots,
        degree: wiggle_degree,
        block: wiggle_block,
        ..
    } = selected_wiggle_basis;
    let family = BinomialMeanWiggleFamily {
        y: y.clone(),
        weights: weights.clone(),
        link_kind,
        warp: CentredWarp::new(&wiggle_knots, wiggle_degree)?,
        policy: gam_runtime::resource::ResourcePolicy::default_library(),
    };
    let pilot_log_lambdas =
        fitted_log_lambdas(&pilot_fit.lambdas, "binomial mean-wiggle pilot lambda")?;
    let eta_block = |design: &TermCollectionDesign, log_lambdas: Array1<f64>| ParameterBlockInput {
        design: design.design.clone(),
        offset: design.affine_offset.clone(),
        penalties: design
            .penalties
            .iter()
            .map(crate::model_types::PenaltySpec::from_blockwise_ref)
            .collect(),
        nullspace_dims: design.nullspace_dims.clone(),
        initial_log_lambdas: Some(log_lambdas),
        initial_beta: Some(pilot_fit.beta.clone()),
    };

    let spatial_terms = spatial_length_scale_term_indices(pilot_spec);
    if spatial_terms.is_empty() {
        let eta_block = eta_block(pilot_design, pilot_log_lambdas);
        return Ok(BinomialMeanWiggleTermFitResult {
            fit: fit_binomial_mean_wiggle(&family, eta_block, wiggle_block, options)?,
            resolvedspec: pilot_spec.clone(),
            design: pilot_design.clone(),
            wiggle_knots,
            wiggle_degree,
        });
    }

    let dims_per_term = spatial_dims_per_term(pilot_spec, &spatial_terms);
    let log_kappa0 = SpatialLogKappaCoords::from_length_scales_aniso(pilot_spec, &spatial_terms)
        .reseed_from_data(data, pilot_spec, &spatial_terms)
        .map_err(|error| error.to_string())?;
    let log_kappa_lower = SpatialLogKappaCoords::lower_bounds_aniso_from_data(
        data,
        pilot_spec,
        &spatial_terms,
        &dims_per_term,
    )
    .map_err(|error| error.to_string())?;
    let log_kappa_upper = SpatialLogKappaCoords::upper_bounds_aniso_from_data(
        data,
        pilot_spec,
        &spatial_terms,
        &dims_per_term,
    )
    .map_err(|error| error.to_string())?;
    // Project seed onto bounds; spec.length_scale is a hint, not a constraint.
    let log_kappa0 = log_kappa0.clamp_to_bounds(&log_kappa_lower, &log_kappa_upper);

    let eta_penalty_count = pilot_design.penalties.len();
    let wiggle_log_lambdas = initial_log_lambdas_orzeros(&wiggle_block)?;
    let rho_dim = eta_penalty_count + wiggle_log_lambdas.len();
    if pilot_log_lambdas.len() != eta_penalty_count {
        return Err(GamlssError::DimensionMismatch {
            reason: format!(
                "the pilot fit has {} smoothing parameters for {eta_penalty_count} penalties",
                pilot_log_lambdas.len()
            ),
        }
        .into());
    }
    let start_spec = log_kappa0
        .apply_tospec(pilot_spec, &spatial_terms)
        .map_err(|e| e.to_string())?;
    let start_design =
        build_term_collection_design(data, &start_spec).map_err(|e| e.to_string())?;
    let theta_dim = rho_dim + log_kappa0.len();

    // The domain of every smoothing parameter follows from its penalty and the design (#2812).
    let (rho_lower, rho_upper) =
        joint_rho_resolvability_domain(&start_design.design, &start_design.penalties, rho_dim);
    let [lower, upper] = [(&rho_lower, &log_kappa_lower), (&rho_upper, &log_kappa_upper)]
        .map(|(rho, log_kappa)| Array1::from_iter(rho.iter().chain(log_kappa.as_array()).copied()));
    let start = pilot_log_lambdas.iter().chain(&wiggle_log_lambdas).chain(log_kappa0.as_array());
    let theta0: Array1<f64> = start
        .zip(lower.iter().zip(&upper))
        .map(|(&start, (&low, &high))| start.clamp(low, high))
        .collect();

    let blocks_at = |theta: &Array1<f64>, design: &TermCollectionDesign| {
        let wiggle_block = ParameterBlockInput {
            initial_log_lambdas: Some(theta.slice(s![eta_penalty_count..rho_dim]).to_owned()),
            ..wiggle_block.clone()
        };
        (eta_block(design, theta.slice(s![..eta_penalty_count]).to_owned()), wiggle_block)
    };
    struct MeanWiggleOuterState {
        pub(crate) warm_cache: Option<crate::custom_family::CustomFamilyWarmStart>,
        pub(crate) last_eval: Option<(
            Array1<f64>,
            f64,
            Array1<f64>,
            gam_problem::HessianValue,
            crate::custom_family::CustomFamilyWarmStart,
        )>,
    }

    let build_eval = |theta: &Array1<f64>,
                      warm_cache: Option<&crate::custom_family::CustomFamilyWarmStart>,
                      need_hessian: bool|
     -> Result<crate::custom_family::CustomFamilyJointHyperResult, String> {
        let resolvedspec =
            SpatialLogKappaCoords::from_theta_tail_with_dims(theta, rho_dim, dims_per_term.clone())
                .apply_tospec(pilot_spec, &spatial_terms)
                .map_err(|e| e.to_string())?;
        let design =
            build_term_collection_design(data, &resolvedspec).map_err(|e| e.to_string())?;
        let eta_derivs = build_block_spatial_psi_derivatives(data, &resolvedspec, &design)?
            .ok_or("missing eta spatial psi derivatives for binomial mean wiggle")?;
        let (eta_block, wiggle_block) = blocks_at(theta, &design);
        let blocks = mean_wiggle_specs(eta_block, wiggle_block)?;
        // A length scale moves the warp's columns only through the index. The family's own
        // derivatives carry that, so the warp's block declares none.
        let hyper_layout = crate::custom_family::CustomFamilyHyperLayout::new(
            vec![eta_derivs, Vec::new()],
            Vec::new(),
            theta.slice(s![rho_dim..]).to_owned(),
        )?;
        evaluate_custom_family_joint_hyper(
            &family,
            &blocks,
            options,
            &theta.slice(s![0..rho_dim]).to_owned(),
            &hyper_layout,
            warm_cache,
            if need_hessian {
                gam_problem::EvalMode::ValueGradientHessian
            } else {
                gam_problem::EvalMode::ValueAndGradient
            },
        )
        .map_err(|error| error.to_string())
    };

    use crate::model_types::EstimationError;
    use gam_problem::{DeclaredHessianForm, Derivative, OuterEval};
    use gam_solve::rho_optimizer::OuterEvalOrder;

    // Exact first-order AND second-order [rho, psi] calculus is available
    // for all inverse links via the shared jet formulas plus the generic
    // exact-Newton D_βH / D²_βH closures routed through
    // evaluate_custom_family_joint_hyper -> joint_outer_evaluate ->
    // BorrowedJointDerivProvider. Search consumes the exact first-order lane;
    // the terminal certificate alone consumes the exact Hessian.
    //
    // Spatial log-kappa coordinates are ψ (design-moving) dimensions because
    // they rebuild the spatial basis and penalties at each outer proposal.
    let problem = gam_solve::rho_optimizer::OuterProblem::new(theta_dim)
        .with_problem_size(
            y.len(),
            start_design.design.ncols() + wiggle_block.design.ncols(),
        )
        // Binomial prior weights are replication weights: a row of weight c
        // is c Bernoulli rows and the criterion is identical under both
        // encodings, so the statistical resolution counts Σw, not rows (#3192).
        .with_information_count(weights.sum())
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Either)
        // #2359: the family gradient consumes derivatives through order three;
        // reserve its order-four Hessian for the terminal mint certificate.
        .with_prefer_gradient_only(true)
        .with_psi_dim(theta_dim - rho_dim)
        .with_tolerance(options.outer_tol)
        .with_max_iter(options.outer_max_iter)
        .with_bounds(lower.clone(), upper.clone())
        .with_initial_rho(theta0.clone())
        // The start is read in the outer coordinate, log λ (#1340); an exp(ρ₀)
        // anchor clamps to the domain's upper face (#2902 row 9).
        .with_heuristic_log_lambdas(theta0.to_vec());

    let eval_outer = |state: &mut MeanWiggleOuterState,
                      theta: &Array1<f64>,
                      order: OuterEvalOrder|
     -> Result<OuterEval, EstimationError> {
        if let Some((cached_theta, cached_cost, cached_grad, cached_hess, cached_warm)) =
            &state.last_eval
            && cached_theta == theta
            && (!matches!(order, OuterEvalOrder::ValueGradientHessian)
                || matches!(
                    cached_hess,
                    gam_problem::HessianValue::Dense(_) | gam_problem::HessianValue::Operator(_)
                ))
        {
            state.warm_cache = Some(cached_warm.clone());
            return Ok(OuterEval {
                cost: *cached_cost,
                gradient: cached_grad.clone(),
                hessian: cached_hess.clone(),
                inner_beta_hint: None,
            });
        }
        let need_hessian = matches!(order, OuterEvalOrder::ValueGradientHessian);
        // The evaluator's contract is "produce the criterion at THIS theta",
        // so its refusals are per-theta refusals. `InvalidInput` says the
        // opposite to `is_trial_point_infeasible`, and the outer boundary then
        // graded them Fatal and killed the fit (#2627).
        let eval = build_eval(theta, state.warm_cache.as_ref(), need_hessian)
            .map_err(|reason| EstimationError::TrialPointRefused { reason })?;
        if !eval.inner_converged {
            state.warm_cache = Some(eval.warm_start);
            return Err(EstimationError::TrialPointRefused {
                reason: "binomial mean-wiggle exact spatial inner solve did not converge"
                    .to_string(),
            });
        }
        let hessian_result = eval.outer_hessian.clone();
        state.last_eval = Some((
            theta.clone(),
            eval.objective,
            eval.gradient.clone(),
            eval.outer_hessian.clone(),
            eval.warm_start.clone(),
        ));
        state.warm_cache = Some(eval.warm_start);
        Ok(OuterEval {
            cost: eval.objective,
            gradient: eval.gradient,
            hessian: hessian_result,
            inner_beta_hint: None,
        })
    };

    let mut obj = problem.build_objective_with_eval_order(
        MeanWiggleOuterState {
            warm_cache: None,
            last_eval: None,
        },
        |state: &mut MeanWiggleOuterState, theta: &Array1<f64>| {
            if let Some((cached_theta, cached_cost, _, _, cached_warm)) = &state.last_eval
                && cached_theta == theta
            {
                state.warm_cache = Some(cached_warm.clone());
                return Ok(*cached_cost);
            }
            let eval = build_eval(theta, state.warm_cache.as_ref(), false)
                .map_err(|reason| EstimationError::TrialPointRefused { reason })?;
            if !eval.inner_converged {
                state.warm_cache = Some(eval.warm_start);
                return Err(EstimationError::TrialPointRefused {
                    reason: "binomial mean-wiggle exact spatial cost inner solve did not converge"
                        .to_string(),
                });
            }
            state.warm_cache = Some(eval.warm_start);
            Ok(eval.objective)
        },
        |state: &mut MeanWiggleOuterState, theta: &Array1<f64>| {
            eval_outer(state, theta, OuterEvalOrder::ValueGradientHessian)
        },
        |state: &mut MeanWiggleOuterState, theta: &Array1<f64>, order: OuterEvalOrder| {
            eval_outer(state, theta, order)
        },
        Some(|state: &mut MeanWiggleOuterState| {
            state.warm_cache = None;
            state.last_eval = None;
        }),
        None::<
            fn(
                &mut MeanWiggleOuterState,
                &Array1<f64>,
            ) -> Result<gam_problem::EfsEval, EstimationError>,
        >,
    );

    let outer = problem
        .run(&mut obj, "binomial mean wiggle exact spatial hyper")
        .map_err(|e| e.to_string())?;
    if !outer.converged() {
        return Err(GamlssError::NumericalFailure { reason: format!(
            "binomial mean wiggle exact spatial hyper did not converge after {} iterations (final_objective={:.6e}, final_grad_norm={})",
            outer.iterations,
            outer.final_value,
            outer.final_grad_norm_report(),
        ) }.into());
    }
    let theta_star = outer.rho;

    let log_kappa =
        SpatialLogKappaCoords::from_theta_tail_with_dims(&theta_star, rho_dim, dims_per_term);
    let resolvedspec = log_kappa
        .apply_tospec(pilot_spec, &spatial_terms)
        .map_err(|e| e.to_string())?;
    let design = build_term_collection_design(data, &resolvedspec).map_err(|e| e.to_string())?;
    let resolvedspec =
        freeze_term_collection_from_design(&resolvedspec, &design).map_err(|e| e.to_string())?;
    let (eta_block, wiggle_block) = blocks_at(&theta_star, &design);
    Ok(BinomialMeanWiggleTermFitResult {
        fit: fit_binomial_mean_wiggle(&family, eta_block, wiggle_block, options)?,
        resolvedspec,
        design,
        wiggle_knots,
        wiggle_degree,
    })
}
