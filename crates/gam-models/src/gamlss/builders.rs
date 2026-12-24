use super::*;
use crate::fit_orchestration::FitFailure;
use crate::inference::model::SavedLinkWiggleRuntime;
use gam_problem::FailureCategory;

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

/// The mode of a fitted model that the refit nests (#2940).
///
/// The Gaussian link-wiggle refit adds a third block to the pilot's (mean, log σ) model, and at
/// wiggle coefficients zero its likelihood is the pilot's. So the pilot's (ρ, β) is the optimum of
/// the refit's criterion on the wiggle-free face, and the refit enters its one outer start there
/// instead of at unit strengths.
pub(crate) struct LocationScaleNestedStart {
    /// The pilot's log strengths, `[mean | noise]`.
    log_lambdas: Array1<f64>,
    betas: [Array1<f64>; 2],
}

impl LocationScaleNestedStart {
    pub(crate) fn from_pilot(pilot: &BlockwiseTermFitResult) -> Result<Self, FitFailure> {
        Ok(Self {
            log_lambdas: pilot.fit.log_lambdas.clone(),
            betas: primary_states(&pilot.fit)?.map(|state| state.beta.clone()),
        })
    }

    /// `rho_seed` with the pilot's values in its first coordinates ([`enter_at_pilot`]); the wiggle's
    /// keep their seed.
    fn warm_rho_seed(
        &self,
        mut rho_seed: Array1<f64>,
        shared: usize,
        rho_lower: &Array1<f64>,
        rho_upper: &Array1<f64>,
    ) -> Result<Array1<f64>, FitFailure> {
        if self.log_lambdas.len() != shared {
            return Err(assembly_failure(format!(
                "nested location-scale start carries {} log-strengths for {shared} shared \
                 coordinates",
                self.log_lambdas.len()
            )));
        }
        enter_at_pilot(&mut rho_seed, self.log_lambdas.view(), rho_lower, rho_upper);
        Ok(rho_seed)
    }
}

/// Puts a pilot's log strengths in the first coordinates of `rho_seed`.
///
/// A pilot coordinate on a face of the model's resolvability interval `[ln(√ε γ_min),
/// ln(γ_max/√ε)]` (#2812) keeps its seed. On either face the penalized direction is resolved to
/// zero or left unpenalized to working precision, so the criterion is flat there and a search that
/// starts on it has nothing to move on.
fn enter_at_pilot(
    rho_seed: &mut Array1<f64>,
    pilot: ArrayView1<'_, f64>,
    rho_lower: &Array1<f64>,
    rho_upper: &Array1<f64>,
) {
    for (i, &rho) in pilot.iter().enumerate() {
        if rho > rho_lower[i] && rho < rho_upper[i] {
            rho_seed[i] = rho;
        }
    }
}

/// The states of the location block and of the scale block, which every location-scale fit has
/// first.
fn primary_states(fit: &UnifiedFitResult) -> Result<[&ParameterBlockState; 2], FitFailure> {
    match fit.block_states.as_slice() {
        [mean, noise, ..] => Ok([mean, noise]),
        states => Err(assembly_failure(format!(
            "a location-scale fit has {} block states, but needs its location and its scale",
            states.len()
        ))),
    }
}

/// Total output count for every two-block location-scale family in this
/// module (mu/log_sigma or threshold/log_sigma). The wiggle variants add a
/// third zero-channel block but still drive only two output channels.
pub(crate) const LOCATION_SCALE_N_OUTPUTS: usize = 2;

/// `block` with the callback that names the output channel it drives, 0 for the location and 1 for
/// the scale. The identifiability audit needs it (#319).
pub(crate) fn driving_output(
    mut block: ParameterBlockSpec,
    output: usize,
) -> Result<ParameterBlockSpec, String> {
    let design = Arc::new(block.effective_design(&block.name)?);
    block.jacobian_callback = Some(Arc::new(AdditiveBlockJacobian {
        design,
        own_output: output,
        n_family_outputs: LOCATION_SCALE_N_OUTPUTS,
    }));
    Ok(block)
}

/// The coefficients of `block` whose predictor is nearest to `target`, by weighted and penalized
/// least squares.
pub(super) fn project_into_block(
    block: &ParameterBlockSpec,
    target: &Array1<f64>,
    weights: &Array1<f64>,
) -> Result<Array1<f64>, String> {
    // The log-σ block of a binomial model with an offset alone has no column, since its constant
    // is a gauge.
    if block.design.ncols() == 0 {
        return Ok(Array1::zeros(0));
    }
    solve_penalizedweighted_projection(
        &block.design,
        &block.offset,
        target,
        weights,
        &block.penalties,
        &block.initial_log_lambdas,
        1e-10,
    )
}

/// The start of a Gaussian model: the penalized regression of `y` on the mean's terms, and the
/// logarithm of its residual scale as a constant.
fn gaussian_location_scale_start(
    spec: &LocationScaleTermSpec,
    mean: &ParameterBlockSpec,
    noise: &ParameterBlockSpec,
) -> Result<[Array1<f64>; 2], String> {
    let (y, weights) = (&spec.y, &spec.weights);
    let mean_beta = project_into_block(mean, y, weights)?;
    let mut mu_hat = mean.solver_design().matrixvectormultiply(&mean_beta);
    mu_hat += mean.solver_offset();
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
    let log_sigma = Array1::from_elem(y.len(), sigma_hat.ln());
    Ok([mean_beta, project_into_block(noise, &log_sigma, weights)?])
}

/// The start of a binomial model: the constant threshold that gives the weighted prevalence, and
/// `σ = 1`.
fn binomial_location_scale_start(
    link_kind: &InverseLink,
    spec: &LocationScaleTermSpec,
    threshold: &ParameterBlockSpec,
    log_sigma: &ParameterBlockSpec,
) -> Result<[Array1<f64>; 2], String> {
    let (y, weights) = (&spec.y, &spec.weights);
    let weight_sum: f64 = weights.iter().sum();
    if !(weight_sum > 0.0) {
        return Err(
            "binomial location-scale warm start requires positive total weight".to_string(),
        );
    }
    let successes: f64 = y.iter().zip(weights).map(|(&yi, &wi)| wi * yi).sum();
    let eta_t = binomial_location_scale_threshold_from_probability(
        link_kind,
        successes / weight_sum,
    )?;
    let constant = |eta: f64| Array1::from_elem(y.len(), eta);
    Ok([
        project_into_block(threshold, &constant(eta_t), weights)?,
        project_into_block(log_sigma, &constant(0.0), weights)?,
    ])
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

/// What every location-scale model is made of, whatever its likelihood: a response with its prior
/// weights, and a formula with its offset for the location and for the scale. The scale is on its
/// logarithm; a dispersion family has the logarithm of the precision there.
#[derive(Clone)]
pub struct LocationScaleTermSpec {
    pub y: Array1<f64>,
    pub weights: Array1<f64>,
    pub meanspec: TermCollectionSpec,
    pub noisespec: TermCollectionSpec,
    pub mean_offset: Array1<f64>,
    pub noise_offset: Array1<f64>,
}

#[derive(Clone, Debug)]
pub struct BlockwiseTermFitResult {
    pub fit: UnifiedFitResult,
    pub meanspec_resolved: TermCollectionSpec,
    pub noisespec_resolved: TermCollectionSpec,
    pub mean_design: TermCollectionDesign,
    pub noise_design: TermCollectionDesign,
}

pub(crate) struct BinomialMeanWiggleTermFitResult {
    pub fit: UnifiedFitResult,
    /// [`BinomialMeanWiggleFamily::index_rows`] at the fit.
    pub index_rows: WorkingRows,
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
    pub wiggle: Option<SavedLinkWiggleRuntime>,
}

pub struct GaussianLocationScaleFitResult {
    pub fit: BlockwiseTermFitResult,
    pub wiggle: Option<SavedLinkWiggleRuntime>,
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
) -> Result<(UnifiedFitResult, WorkingRows), String> {
    let blocks = mean_wiggle_specs(&family.warp, eta_block, wiggle_block)?;
    let mut fit = fit_custom_family(family, &blocks, options).map_err(|e| e.to_string())?;
    // The solver does not know the family. Prediction needs its response scale (#2748).
    let likelihood = gam_problem::inverse_link_to_binomial_spec(&family.link_kind)
        .map_err(|error| error.to_string())?;
    fit.likelihood_scale = likelihood.default_scale_metadata();
    fit.likelihood_family = Some(likelihood);
    let index_rows = family.index_rows(&fit.block_states)?;
    Ok((fit, index_rows))
}

/// The blocks of a learned link, the warp's with the bound that keeps the link from falling. The warp
/// ranks below the index: a direction that both can describe on these rows is then not an ambiguity
/// that stops the fit (#2748).
pub(super) fn mean_wiggle_specs(
    warp: &CentredWarp,
    eta_block: ParameterBlockInput,
    wiggle_block: ParameterBlockInput,
) -> Result<Vec<ParameterBlockSpec>, String> {
    let index = eta_block.intospec("eta")?;
    let wiggle = wiggle_block.intospec_with_gauge_priority("wiggle", LINK_WIGGLE_GAUGE_PRIORITY)?;
    let linear_constraints = Some(warp.never_falling());
    Ok(vec![index, ParameterBlockSpec { linear_constraints, ..wiggle }])
}

/// A solver for the blocks of `F`.
pub(crate) type FitBlocks<F> = fn(
    &F,
    &[ParameterBlockSpec],
    &BlockwiseFitOptions,
) -> Result<UnifiedFitResult, CustomFamilyError>;

/// What a likelihood adds to the two formulas of a [`LocationScaleTermSpec`].
pub(crate) trait LocationScaleLikelihood {
    type Family: CustomFamily + Clone + Send + Sync + 'static;

    /// The names of the location block and of the scale block.
    const BLOCK_NAMES: [&'static str; 2];

    /// Whether a constant on the scale block leaves the likelihood unchanged. Its formula must then
    /// have no intercept ([`binomial_log_sigma_gauge_spec`]).
    const SCALE_LEVEL_IS_GAUGE: bool = false;

    /// `fit_custom_family`, or `fit_custom_family_arming_on_evidence` for a family with a
    /// Jeffreys/Firth prior (#979).
    const FIT: FitBlocks<Self::Family>;

    /// The family over the realized designs of the location and of the scale.
    fn family(&self, spec: &LocationScaleTermSpec, designs: [&DesignMatrix; 2]) -> Self::Family;

    /// The coefficients at which the first fit of both blocks starts.
    fn start(
        &self,
        spec: &LocationScaleTermSpec,
        mean: &ParameterBlockSpec,
        noise: &ParameterBlockSpec,
    ) -> Result<[Array1<f64>; 2], String>;

    /// The link wiggle, the model's third block.
    fn wiggle(&self) -> Option<&SelectedWiggleBasis> {
        None
    }
}

/// The blocks of a location-scale model at the log strengths `rho`, in the order
/// `[location | scale | wiggle]` for both. They start at `mode` if one is known, else where the
/// likelihood puts them.
///
/// The scale block takes its formula's design raw. Residualizing it against the location design,
/// `X_σ → (I − P_{X_μ}) X_σ`, would impose a constraint that the likelihood does not carry:
///
/// * Gaussian, `L(μ, η) = ½ Σ_i [(y_i − μ_i)² e^{−2η_i} + 2η_i]`: β_μ and β_σ enter
///   through different sufficient statistics (residual and residual²), so a shared
///   basis is identified.
/// * Binomial, `q = −η_t·e^{−η_σ}`: the likelihood sees the blocks only through `q`,
///   whose tangent null space is `{(δη_t, δη_σ) : δη_t = η_t·δη_σ}`. A log-σ direction
///   `f` is unidentified only where `η_t·f` lies in the threshold span. For the
///   intercept that holds at every β ([`LocationScaleLikelihood::SCALE_LEVEL_IS_GAUGE`]). For any
///   other `f` it holds only at a constant threshold, so a log-σ column the threshold also spans is
///   identified whenever the threshold varies.
///
/// A scale column in the location's span would become zero, and its effect could not be fitted
/// (#3015: noise `x3` beside `duchon(x2, x3)`, truth `σ = e^{0.3·x3}`).
///
/// Both blocks carry their formula's own penalties and no other. A likelihood that identifies the
/// scale's intercept leaves it unpenalized: a ridge on it, or on the whole block, would be a prior on
/// the level of σ in the units of the data, and a smoothing coordinate that the formula does not
/// have (#1561).
pub(crate) fn location_scale_blocks<L: LocationScaleLikelihood>(
    spec: &LocationScaleTermSpec,
    likelihood: &L,
    rho: &Array1<f64>,
    designs: [&TermCollectionDesign; 2],
    mode: Option<[Array1<f64>; 2]>,
) -> Result<Vec<ParameterBlockSpec>, String> {
    // `q = -eta_t*e^{-eta_s}` is unchanged by `(beta_t, b_0) -> (c*beta_t, b_0 + ln c)`, and the
    // threshold's penalty, which scales as `c^2`, drives such an intercept to `sigma -> 0`. A
    // caller that forgot the gauge would fit that collapse in silence.
    if L::SCALE_LEVEL_IS_GAUGE && !designs[1].intercept_range.is_empty() {
        return Err(GamlssError::UnsupportedConfiguration {
            reason: format!(
                "the {} design carries an intercept, which is the exact scale gauge of \
                 q = -threshold / sigma; build it from binomial_log_sigma_gauge_spec",
                L::BLOCK_NAMES[1]
            ),
        }
        .into());
    }
    let wiggle = likelihood.wiggle().map(|wiggle| &wiggle.block);
    let [k_mean, k_noise] = designs.map(|design| design.penalties.len());
    let primary = k_mean + k_noise;
    let expected = primary + wiggle.map_or(0, |block| block.penalties.len());
    if rho.len() != expected {
        return Err(GamlssError::DimensionMismatch {
            reason: format!(
                "location-scale blocks with {expected} penalties got {} log strengths",
                rho.len()
            ),
        }
        .into());
    }
    let block = |output: usize,
                 offset: &Array1<f64>,
                 log_lambdas: ArrayView1<'_, f64>|
     -> Result<ParameterBlockSpec, String> {
        let (name, design) = (L::BLOCK_NAMES[output], designs[output]);
        driving_output(
            ParameterBlockSpec {
                name: name.to_string(),
                design: design.design.clone(),
                offset: design
                    .compose_offset(offset.view(), name)
                    .map_err(|error| error.to_string())?,
                penalties: design.penalties_as_penalty_matrix(),
                nullspace_dims: design.nullspace_dims.clone(),
                initial_log_lambdas: log_lambdas.to_owned(),
                linear_constraints: design.linear_constraints.clone(),
                ..ParameterBlockSpec::defaults()
            },
            output,
        )
    };
    let mut mean = block(0, &spec.mean_offset, rho.slice(s![..k_mean]))?;
    let mut noise = block(1, &spec.noise_offset, rho.slice(s![k_mean..primary]))?;
    let [mean_beta, noise_beta] = match mode {
        Some(mode) => mode,
        None => likelihood.start(spec, &mean, &noise)?,
    };
    mean.initial_beta = Some(mean_beta);
    noise.initial_beta = Some(noise_beta);
    let Some(wiggle) = wiggle else {
        return Ok(vec![mean, noise]);
    };

    // The dynamic monotone wiggle basis is regenerated at full raw width every inner iteration and
    // asserts `x.ncols() == spec.design.ncols()` in `block_geometry`, so it cannot tolerate a
    // canonical-gauge column drop. The level direction the I-spline shares with the primary blocks
    // is therefore routed onto them: their static designs are column-reducible and lifted back via
    // the canonical per-block transform `T`. Both get a lower gauge priority than the wiggle's.
    mean.gauge_priority = LINK_WIGGLE_GAUGE_PRIORITY;
    noise.gauge_priority = LINK_WIGGLE_GAUGE_PRIORITY;
    let mut wiggle = ParameterBlockInput {
        initial_log_lambdas: Some(rho.slice(s![primary..]).to_owned()),
        ..wiggle.clone()
    }
    .intospec("wiggle")?;
    // The wiggle bends the inverse link and has no linear effect of its own on either output.
    wiggle.jacobian_callback = Some(Arc::new(AdditiveBlockJacobian {
        design: Arc::new(Array2::zeros((mean.design.nrows(), wiggle.design.ncols()))),
        own_output: 0,
        n_family_outputs: LOCATION_SCALE_N_OUTPUTS,
    }));
    wiggle.linear_constraints = monotone_wiggle_nonnegative_system(wiggle.design.ncols());
    Ok(vec![mean, noise, wiggle])
}

/// The log strengths of the location's penalties beside the scale that `blocks` start with: those of
/// the weighted regression that the location is there. `None` if it has no optimum.
pub(super) fn strengths_beside_the_scale<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    blocks: &[ParameterBlockSpec],
) -> Result<Option<Array1<f64>>, FitFailure> {
    let location = &blocks[0];
    let Some([response, weights]) =
        gam_custom_family::working_regression_at_start(family, blocks, 0)?
    else {
        return Ok(None);
    };
    let problem = GaussianRemlMultiPenaltyProblem::from_weighted_rows(
        &location.design,
        response.view(),
        weights.view(),
        family.observation_count(blocks),
        &location.penalties.iter().map(|penalty| penalty.to_dense()).collect::<Vec<_>>(),
    );
    match problem.and_then(|problem| problem.fit(None)) {
        Ok(GaussianRemlMultiPenaltyFit { evaluation, .. }) => {
            Ok(Some(evaluation.lambdas.mapv(|lambda| (lambda / evaluation.sigma2).ln())))
        }
        Err(error) => {
            log::debug!("[location-scale] the location has no strengths of its own: {error}");
            Ok(None)
        }
    }
}

/// A point that the search over the strengths can start from.
struct SearchStart {
    criterion: f64,
    rho: Array1<f64>,
    /// The coefficients of the location and of the scale at the criterion's mode.
    mode: [Array1<f64>; 2],
}

/// Where the search over the strengths starts: at the lowest criterion of three points. `None` if
/// it has no value at any of them.
///
/// The criterion of a location-scale model can have several optima. In a poor one the location runs
/// through some of the rows and the scale vanishes there (#4665); in another the scale takes a wave
/// of the location for noise. Which one a search ends in depends on its start, and no single rule
/// for the start avoids both:
///
/// - `balance`, where each penalty weighs as much as the data, has a flexible location.
/// - The location's own strengths beside the scale of `blocks`, which is constant or nearly so, show
///   how much of the response the location explains. They miss a wave that is small beside the
///   loudest noise.
/// - Its strengths beside the scale at the mode of `balance` show such a wave.
fn lowest_search_start<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    blocks: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    balance: &Array1<f64>,
    rho_lower: &Array1<f64>,
    rho_upper: &Array1<f64>,
) -> Result<Option<SearchStart>, FitFailure> {
    let layout = crate::custom_family::CustomFamilyHyperLayout::new(
        vec![Vec::new(); blocks.len()],
        Vec::new(),
        Array1::zeros(0),
    )
    .map(Arc::new)
    .map_err(assembly_failure)?;
    let start_at = |blocks: &[ParameterBlockSpec],
                    rho: Array1<f64>|
     -> Result<Option<SearchStart>, FitFailure> {
        let found = JointPoint::new(family, blocks, options, &rho, layout.clone())
            .and_then(|point| point.lowest_mode(&[], gam_problem::EvalMode::ValueOnly));
        match found.map(|found| found.result) {
            Ok(found) => {
                let beta = |block| found.warm_start.block_beta_view(block).map(|b| b.to_owned());
                let mode = beta(0).zip(beta(1)).ok_or_else(|| {
                    assembly_failure("a location-scale mode lacks one of its blocks".to_string())
                })?;
                log::debug!("[location-scale] criterion {} at the start {rho:.3}", found.objective);
                Ok(Some(SearchStart { criterion: found.objective, rho, mode: mode.into() }))
            }
            Err(refusal) if refusal.is_trial_point_infeasible() => {
                log::debug!("[location-scale] no criterion at a start: {refusal}");
                Ok(None)
            }
            Err(error) => Err(error.into()),
        }
    };
    let start_beside_the_scale = |blocks: &[ParameterBlockSpec]| {
        let Some(own) = strengths_beside_the_scale(family, blocks)? else {
            return Ok(None);
        };
        let mut rho = balance.clone();
        enter_at_pilot(&mut rho, own.view(), rho_lower, rho_upper);
        start_at(blocks, rho)
    };

    let mut starts = vec![start_beside_the_scale(blocks)?];
    if let Some(balanced) = start_at(blocks, balance.clone())? {
        let mut there = blocks.to_vec();
        for (block, beta) in there.iter_mut().zip(&balanced.mode) {
            block.initial_beta = Some(beta.clone());
        }
        starts.extend([start_beside_the_scale(&there)?, Some(balanced)]);
    }
    Ok(starts.into_iter().flatten().min_by(|a, b| a.criterion.total_cmp(&b.criterion)))
}

/// Fits a location-scale model: its coefficients, its smoothing strengths and the length scales it
/// learns. A refit starts at `nested_start`, the mode of the model it nests.
pub(crate) fn fit_location_scale_terms<L: LocationScaleLikelihood>(
    data: ndarray::ArrayView2<'_, f64>,
    spec: LocationScaleTermSpec,
    likelihood: L,
    nested_start: Option<LocationScaleNestedStart>,
    options: &BlockwiseFitOptions,
    kappa_options: &SpatialLengthScaleOptimizationOptions,
) -> Result<BlockwiseTermFitResult, FitFailure> {
    // The mode that the next fit of the coefficients starts from.
    let last_mode = std::cell::RefCell::new(nested_start.as_ref().map(|start| start.betas.clone()));
    // The wiggle block is the engine's own, so a refusal here is an engine defect.
    let wiggle_rho0 = likelihood
        .wiggle()
        .map_or_else(|| Ok(Array1::zeros(0)), |wiggle| initial_log_lambdas_orzeros(&wiggle.block))
        .map_err(assembly_failure)?;

    let term_specs = [spec.meanspec.clone(), spec.noisespec.clone()];
    let spatial_terms = term_specs.each_ref().map(spatial_length_scale_term_indices);
    let length_scales_are_searched =
        kappa_options.enabled && spatial_terms.iter().any(|terms| !terms.is_empty());
    // Smooths of both formulas can share their centers, so the two designs are built together.
    let (boot_designs, _) = build_term_collection_designs_and_freeze_joint(data, &term_specs)?;
    let [mean_boot_design, noise_boot_design] = [&boot_designs[0], &boot_designs[1]];
    let shared = mean_boot_design.penalties.len() + noise_boot_design.penalties.len();
    let mut rho_seed = Array1::<f64>::zeros(shared + wiggle_rho0.len());
    rho_seed.slice_mut(s![shared..]).assign(&wiggle_rho0);
    // The search takes its ρ domain from the blocks realized at the seed, every block that owns a ρ
    // coordinate, by the #2812 law `fit_custom_family` applies to the same blocks (#2902 item 15).
    // It doesn't depend on ρ: it is a function of each block's design and penalties only.
    let seed_blocks = location_scale_blocks(
        &spec,
        &likelihood,
        &rho_seed,
        [mean_boot_design, noise_boot_design],
        last_mode.borrow().clone(),
    )
    .map_err(assembly_failure)?;
    let (rho_lower, rho_upper) = crate::fit_orchestration::drivers::realized_blocks_rho_domain(
        &seed_blocks,
        options,
        rho_seed.len(),
    )?;
    if let Some(start) = &nested_start {
        rho_seed = start.warm_rho_seed(rho_seed, shared, &rho_lower, &rho_upper)?;
    } else if wiggle_rho0.is_empty() && !length_scales_are_searched {
        // A model that learns its link or a length scale keeps unit strengths: the starts below are
        // priced at the link and the length scales that its search then leaves, and from them it
        // ended without an optimum twice as often.
        let seed_family =
            likelihood.family(&spec, [&mean_boot_design.design, &noise_boot_design.design]);
        let mut balanced = gam_custom_family::balanced_block_start(&seed_family, &seed_blocks, 0)?;
        balanced.extend(gam_custom_family::balanced_block_start(&seed_family, &seed_blocks, 1)?);
        for (i, start) in balanced.into_iter().enumerate() {
            rho_seed[i] = start.unwrap_or(rho_seed[i]).clamp(rho_lower[i], rho_upper[i]);
        }
        if !seed_blocks[0].penalties.is_empty()
            && let Some(start) = lowest_search_start(
                &seed_family,
                &seed_blocks,
                options,
                &rho_seed,
                &rho_lower,
                &rho_upper,
            )?
        {
            rho_seed = start.rho;
            *last_mode.borrow_mut() = Some(start.mode);
        }
    }
    let joint_setup = build_location_scale_exact_joint_setup(
        data,
        &[&spec.meanspec, &spec.noisespec],
        rho_seed,
        rho_lower,
        rho_upper,
    )?;

    // The blocks at ρ, entered from the last mode; the first blocks' own start is the first mode.
    let blocks_at = |rho: &Array1<f64>,
                     designs: &[TermCollectionDesign]|
     -> Result<Vec<ParameterBlockSpec>, String> {
        let known = last_mode.borrow().clone();
        let first = known.is_none();
        let blocks =
            location_scale_blocks(&spec, &likelihood, rho, [&designs[0], &designs[1]], known)?;
        if first {
            let started = blocks[0].initial_beta.clone().zip(blocks[1].initial_beta.clone());
            *last_mode.borrow_mut() = started.map(|(mean, noise)| [mean, noise]);
        }
        Ok(blocks)
    };
    let family_at = |designs: &[TermCollectionDesign]| {
        likelihood.family(&spec, [&designs[0].design, &designs[1].design])
    };
    // Every evaluation starts from the certified mode of the accepted outer iterate, never from
    // the last trial's: a trial the optimizer rejected would otherwise choose the inner mode of
    // the next one, and the criterion would depend on the order of the search.
    let walk_signals = crate::exact_mode_branch::OuterWalkSignals::default();
    let exact_mode_branch = std::cell::RefCell::new(
        crate::exact_mode_branch::ExactCoefficientModeBranch::new(walk_signals.clone()),
    );
    let mut solved = optimize_spatial_length_scale_exact_joint_typed(
        data,
        &term_specs,
        &spatial_terms,
        kappa_options,
        &joint_setup,
        true,
        walk_signals,
        // The final coefficient fit: the solver's error is carried whole (#2937). Its blocks are
        // built from designs the engine built from a validated spec, so failing to build them is an
        // engine defect.
        |theta,
         _: &[TermCollectionSpec],
         designs: &[TermCollectionDesign],
         provenance: SpatialFitProvenance<'_, CustomFamilyJointHyperModeSelection>| {
            let rho = theta.slice(s![..joint_setup.rho_dim()]).to_owned();
            let blocks = blocks_at(&rho, designs).map_err(assembly_failure)?;
            let family = family_at(designs);
            // With length scales to learn, the outer search over (ρ, ψ) has chosen ρ, and the fit
            // holds it. Without, this runs once, at the seed, and the fit still has to choose ρ.
            let fit = if length_scales_are_searched {
                let SpatialFitProvenance::Certified { outer, mode } = provenance else {
                    return Err(assembly_failure(
                        "active GAMLSS spatial optimization returned no certified outer provenance"
                            .to_string(),
                    ));
                };
                let mode = mode.into_posterior(&family, &blocks, options)?;
                fit_custom_family_fixed_log_lambdas_from_owned_mode(
                    &family, &blocks, options, mode, theta, outer,
                )?
            } else {
                (L::FIT)(&family, &blocks, options)?
            };
            let found = primary_states(&fit)?.map(|state| state.beta.clone());
            *last_mode.borrow_mut() = Some(found);
            Ok(fit)
        },
        |theta,
         specs: &[TermCollectionSpec],
         designs: &[TermCollectionDesign],
         eval_mode,
         value_mode| {
            let rho = theta.slice(s![..joint_setup.rho_dim()]).to_owned();
            let blocks = blocks_at(&rho, designs)?;
            let family = family_at(designs);
            let hyper_layout = crate::custom_family::CustomFamilyHyperLayout::new(
                location_scale_psi_blocks(data, specs, designs, likelihood.wiggle().is_some())?,
                Vec::new(),
                theta.slice(s![joint_setup.rho_dim()..]).to_owned(),
            )?;
            let point =
                JointPoint::new(&family, &blocks, options, &rho, Arc::new(hyper_layout))?;
            Ok(exact_mode_branch.borrow_mut().evaluate(&point, theta, eval_mode, value_mode)?)
        },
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

/// Each block's spatial ψ derivatives. The wiggle block contributes none of its own: ψ moves it
/// only through the realized mean and noise designs, which perturb the index and so the basis
/// `B(q)`, and the families' joint ψ hooks rebuild that from the two primary payloads.
fn location_scale_psi_blocks(
    data: ndarray::ArrayView2<'_, f64>,
    specs: &[TermCollectionSpec],
    designs: &[TermCollectionDesign],
    has_wiggle: bool,
) -> Result<Vec<Vec<CustomFamilyBlockPsiDerivative>>, String> {
    let mut blocks = Vec::with_capacity(3);
    for ((spec, design), name) in specs.iter().zip(designs).zip(["location", "scale"]) {
        blocks.push(
            build_block_spatial_psi_derivatives(data, spec, design)?
                .ok_or_else(|| format!("missing {name} spatial psi derivatives"))?,
        );
    }
    if has_wiggle {
        blocks.push(Vec::new());
    }
    Ok(blocks)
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

/// `σ = sigma_floor + e^{η}` around a mean on the response's scale. The floor is that of the fitted
/// response, `gaussian_resolution_sigma_floor(y, weights)`.
pub(crate) struct GaussianLocationScale {
    pub(crate) sigma_floor: f64,
}

impl LocationScaleLikelihood for GaussianLocationScale {
    type Family = GaussianLocationScaleFamily;
    const BLOCK_NAMES: [&'static str; 2] = ["mu", "log_sigma"];
    const FIT: FitBlocks<Self::Family> = fit_custom_family;

    fn family(
        &self,
        spec: &LocationScaleTermSpec,
        [mean, noise]: [&DesignMatrix; 2],
    ) -> Self::Family {
        GaussianLocationScaleFamily {
            y: spec.y.clone(),
            weights: spec.weights.clone(),
            mu_design: Some(mean.clone()),
            log_sigma_design: Some(noise.clone()),
            sigma_floor: self.sigma_floor,
            cached_row_scalars: std::sync::RwLock::new(None),
        }
    }

    fn start(
        &self,
        spec: &LocationScaleTermSpec,
        mean: &ParameterBlockSpec,
        noise: &ParameterBlockSpec,
    ) -> Result<[Array1<f64>; 2], String> {
        gaussian_location_scale_start(spec, mean, noise)
    }
}

/// [`GaussianLocationScale`] with a link wiggle on the mean.
pub(crate) struct GaussianLocationScaleWiggle {
    pub(crate) sigma_floor: f64,
    pub(crate) wiggle: SelectedWiggleBasis,
}

impl LocationScaleLikelihood for GaussianLocationScaleWiggle {
    type Family = GaussianLocationScaleWiggleFamily;
    const BLOCK_NAMES: [&'static str; 2] = GaussianLocationScale::BLOCK_NAMES;
    const FIT: FitBlocks<Self::Family> =
        crate::custom_family::fit_custom_family_arming_on_evidence;

    fn family(
        &self,
        spec: &LocationScaleTermSpec,
        [mean, noise]: [&DesignMatrix; 2],
    ) -> Self::Family {
        GaussianLocationScaleWiggleFamily {
            y: spec.y.clone(),
            weights: spec.weights.clone(),
            mu_design: Some(mean.clone()),
            log_sigma_design: Some(noise.clone()),
            sigma_floor: self.sigma_floor,
            wiggle_knots: self.wiggle.knots.clone(),
            wiggle_degree: self.wiggle.degree,
            jeffreys_armed: true,
        }
    }

    fn start(
        &self,
        spec: &LocationScaleTermSpec,
        mean: &ParameterBlockSpec,
        noise: &ParameterBlockSpec,
    ) -> Result<[Array1<f64>; 2], String> {
        gaussian_location_scale_start(spec, mean, noise)
    }

    fn wiggle(&self) -> Option<&SelectedWiggleBasis> {
        Some(&self.wiggle)
    }
}

/// A response in `[0, 1]` with probability `F(−threshold / σ)`.
pub(crate) struct BinomialLocationScale {
    pub(crate) link_kind: InverseLink,
}

impl LocationScaleLikelihood for BinomialLocationScale {
    type Family = BinomialLocationScaleFamily;
    const BLOCK_NAMES: [&'static str; 2] = ["threshold", "log_sigma"];
    const SCALE_LEVEL_IS_GAUGE: bool = true;
    const FIT: FitBlocks<Self::Family> =
        crate::custom_family::fit_custom_family_arming_on_evidence;

    fn family(
        &self,
        spec: &LocationScaleTermSpec,
        [threshold, log_sigma]: [&DesignMatrix; 2],
    ) -> Self::Family {
        BinomialLocationScaleFamily {
            y: spec.y.clone(),
            weights: spec.weights.clone(),
            link_kind: self.link_kind.clone(),
            threshold_design: Some(threshold.clone()),
            log_sigma_design: Some(log_sigma.clone()),
            jeffreys_armed: false,
        }
    }

    fn start(
        &self,
        spec: &LocationScaleTermSpec,
        mean: &ParameterBlockSpec,
        noise: &ParameterBlockSpec,
    ) -> Result<[Array1<f64>; 2], String> {
        binomial_location_scale_start(&self.link_kind, spec, mean, noise)
    }
}

/// [`BinomialLocationScale`] with a link wiggle on `−threshold / σ`.
pub(crate) struct BinomialLocationScaleWiggle {
    pub(crate) link_kind: InverseLink,
    pub(crate) wiggle: SelectedWiggleBasis,
}

impl LocationScaleLikelihood for BinomialLocationScaleWiggle {
    type Family = BinomialLocationScaleWiggleFamily;
    const BLOCK_NAMES: [&'static str; 2] = BinomialLocationScale::BLOCK_NAMES;
    const SCALE_LEVEL_IS_GAUGE: bool = true;
    const FIT: FitBlocks<Self::Family> =
        crate::custom_family::fit_custom_family_arming_on_evidence;

    fn family(
        &self,
        spec: &LocationScaleTermSpec,
        [threshold, log_sigma]: [&DesignMatrix; 2],
    ) -> Self::Family {
        BinomialLocationScaleWiggleFamily {
            y: spec.y.clone(),
            weights: spec.weights.clone(),
            link_kind: self.link_kind.clone(),
            threshold_design: Some(threshold.clone()),
            log_sigma_design: Some(log_sigma.clone()),
            wiggle_knots: self.wiggle.knots.clone(),
            wiggle_degree: self.wiggle.degree,
            jeffreys_armed: false,
        }
    }

    fn start(
        &self,
        spec: &LocationScaleTermSpec,
        mean: &ParameterBlockSpec,
        noise: &ParameterBlockSpec,
    ) -> Result<[Array1<f64>; 2], String> {
        binomial_location_scale_start(&self.link_kind, spec, mean, noise)
    }

    fn wiggle(&self) -> Option<&SelectedWiggleBasis> {
        Some(&self.wiggle)
    }
}

/// Refuses a Gaussian spec that cannot be fitted, and gives the σ floor of its response.
fn gaussian_sigma_floor(
    data: ndarray::ArrayView2<'_, f64>,
    spec: &LocationScaleTermSpec,
    context: &str,
) -> Result<f64, FitFailure> {
    validate_location_scale_terms(data, spec, context).map_err(input_failure)?;
    gaussian_resolution_sigma_floor(spec.y.view(), spec.weights.view()).map_err(input_failure)
}

pub(crate) fn fit_gaussian_location_scale_terms(
    data: ndarray::ArrayView2<'_, f64>,
    spec: LocationScaleTermSpec,
    options: &BlockwiseFitOptions,
    kappa_options: &SpatialLengthScaleOptimizationOptions,
) -> Result<BlockwiseTermFitResult, FitFailure> {
    let sigma_floor = gaussian_sigma_floor(data, &spec, "fit_gaussian_location_scale_terms")?;
    let likelihood = GaussianLocationScale { sigma_floor };
    fit_location_scale_terms(data, spec, likelihood, None, options, kappa_options)
}

pub(crate) fn select_gaussian_location_scale_link_wiggle_basis_from_pilot(
    pilot: &BlockwiseTermFitResult,
    wiggle_cfg: &WiggleBlockConfig,
    wiggle_penalty_orders: &[usize],
) -> Result<SelectedWiggleBasis, FitFailure> {
    let [mean, _] = primary_states(&pilot.fit)?;
    select_wiggle_basis_from_seed(mean.eta.view(), wiggle_cfg, wiggle_penalty_orders)
        .map_err(wiggle_basis_failure)
}

/// Refit the Gaussian location-scale model with the link wiggle selected on
/// `pilot`'s predictor, entering from the pilot's certified mode of the mean and
/// log-σ blocks (`LocationScaleNestedStart`, #2940).
pub(crate) fn fit_gaussian_location_scale_terms_with_selected_wiggle(
    data: ndarray::ArrayView2<'_, f64>,
    spec: LocationScaleTermSpec,
    pilot: &BlockwiseTermFitResult,
    wiggle: SelectedWiggleBasis,
    options: &BlockwiseFitOptions,
    kappa_options: &SpatialLengthScaleOptimizationOptions,
) -> Result<BlockwiseTermFitResult, FitFailure> {
    let context = "fit_gaussian_location_scale_terms_with_selected_wiggle";
    let start = LocationScaleNestedStart::from_pilot(pilot)?;
    validate_selected_wiggle(spec.y.len(), &wiggle, context).map_err(input_failure)?;
    let sigma_floor = gaussian_sigma_floor(data, &spec, context)?;
    let likelihood = GaussianLocationScaleWiggle { sigma_floor, wiggle };
    fit_location_scale_terms(data, spec, likelihood, Some(start), options, kappa_options)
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

/// The binomial spec, checked, with its scale's gauge pinned.
fn binomial_terms(
    data: ndarray::ArrayView2<'_, f64>,
    mut spec: LocationScaleTermSpec,
    context: &str,
) -> Result<LocationScaleTermSpec, FitFailure> {
    validate_binomial_location_scale_terms(data, &spec, context).map_err(input_failure)?;
    spec.noisespec = binomial_log_sigma_gauge_spec(spec.noisespec);
    Ok(spec)
}

pub(crate) fn fit_binomial_location_scale_terms(
    data: ndarray::ArrayView2<'_, f64>,
    spec: LocationScaleTermSpec,
    link_kind: InverseLink,
    options: &BlockwiseFitOptions,
    kappa_options: &SpatialLengthScaleOptimizationOptions,
) -> Result<BlockwiseTermFitResult, FitFailure> {
    let spec = binomial_terms(data, spec, "fit_binomial_location_scale_terms")?;
    let likelihood = BinomialLocationScale { link_kind };
    fit_location_scale_terms(data, spec, likelihood, None, options, kappa_options)
}

pub(crate) fn select_binomial_location_scale_link_wiggle_basis_from_pilot(
    pilot: &BlockwiseTermFitResult,
    wiggle_cfg: &WiggleBlockConfig,
    wiggle_penalty_orders: &[usize],
) -> Result<SelectedWiggleBasis, FitFailure> {
    let [threshold, log_sigma] = primary_states(&pilot.fit)?;
    let index = threshold.eta.iter().zip(&log_sigma.eta).map(|(&t, &eta)| -t / safe_exp(eta));
    let q_seed = Array1::from_iter(index);
    select_wiggle_basis_from_seed(q_seed.view(), wiggle_cfg, wiggle_penalty_orders)
        .map_err(wiggle_basis_failure)
}

pub(crate) fn fit_binomial_location_scale_terms_with_selected_wiggle(
    data: ndarray::ArrayView2<'_, f64>,
    spec: LocationScaleTermSpec,
    link_kind: InverseLink,
    wiggle: SelectedWiggleBasis,
    options: &BlockwiseFitOptions,
    kappa_options: &SpatialLengthScaleOptimizationOptions,
) -> Result<BlockwiseTermFitResult, FitFailure> {
    let context = "fit_binomial_location_scale_terms_with_selected_wiggle";
    gam_terms::inference::formula_dsl::require_binomial_inverse_link_supports_joint_wiggle(
        &link_kind,
        context,
    )
    .map_err(input_failure)?;
    validate_selected_wiggle(spec.y.len(), &wiggle, context).map_err(input_failure)?;
    let spec = binomial_terms(data, spec, context)?;
    let likelihood = BinomialLocationScaleWiggle { link_kind, wiggle };
    fit_location_scale_terms(data, spec, likelihood, None, options, kappa_options)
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
        straight: false,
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
        let (fit, index_rows) = fit_binomial_mean_wiggle(&family, eta_block, wiggle_block, options)?;
        return Ok(BinomialMeanWiggleTermFitResult {
            fit,
            index_rows,
            resolvedspec: pilot_spec.clone(),
            design: pilot_design.clone(),
            wiggle_knots,
            wiggle_degree,
        });
    }

    let search = SpatialSearchBox::new(data, &[(pilot_spec, &spatial_terms[..])])
        .map_err(|error| error.to_string())?;
    let dims_per_term = search.start.dims_per_term().to_vec();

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
    let start_spec = search
        .start
        .apply_tospec(pilot_spec, &spatial_terms)
        .map_err(|e| e.to_string())?;
    let start_design =
        build_term_collection_design(data, &start_spec).map_err(|e| e.to_string())?;
    let theta_dim = rho_dim + search.start.len();

    // The domain of every smoothing parameter follows from its penalty and the design (#2812).
    let (rho_lower, rho_upper) =
        joint_rho_resolvability_domain(&start_design.design, &start_design.penalties, rho_dim);
    let [lower, upper] = [(&rho_lower, &search.lower), (&rho_upper, &search.upper)]
        .map(|(rho, log_kappa)| Array1::from_iter(rho.iter().chain(log_kappa).copied()));
    let start = pilot_log_lambdas.iter().chain(&wiggle_log_lambdas).chain(search.start.as_array());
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
            Option<Array2<f64>>,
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
        let blocks = mean_wiggle_specs(&family.warp, eta_block, wiggle_block)?;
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
    use gam_problem::{Derivative, OuterEval};
    use gam_solve::rho_optimizer::OuterEvalOrder;

    // Exact first-order AND second-order [rho, psi] calculus is available
    // for all inverse links via the shared jet formulas plus the generic
    // exact-Newton D_βH / D²_βH closures routed through
    // evaluate_custom_family_joint_hyper -> joint_outer_evaluate. Search consumes the exact first-order lane;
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
        .with_hessian(Derivative::Analytic)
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
                || cached_hess.is_some())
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

    let start = MeanWiggleOuterState { warm_cache: None, last_eval: None };
    let mut obj = problem
        .objective(start, eval_outer)
        .with_reset(|state: &mut MeanWiggleOuterState| {
            state.warm_cache = None;
            state.last_eval = None;
        });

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
    let (fit, index_rows) = fit_binomial_mean_wiggle(&family, eta_block, wiggle_block, options)?;
    Ok(BinomialMeanWiggleTermFitResult {
        fit,
        index_rows,
        resolvedspec,
        design,
        wiggle_knots,
        wiggle_degree,
    })
}
