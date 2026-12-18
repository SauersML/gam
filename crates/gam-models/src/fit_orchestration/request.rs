use super::*;

/// The link wiggle that a second fit adds to a binomial-mean pilot, with that fit's options: one
/// value, because neither can be without the other (#320).
#[derive(Clone)]
pub struct StandardBinomialWiggleConfig {
    pub link_kind: InverseLink,
    pub wiggle: LinkWiggleFormulaSpec,
    pub refit_options: BlockwiseFitOptions,
}

pub struct StandardFitRequest<'a> {
    pub data: ArrayView2<'a, f64>,
    /// Clone-cheap immutable response backing. Iterative estimators retain one
    /// allocation while issuing multiple standard-fit requests.
    pub y: Arc<Array1<f64>>,
    /// Clone-cheap prior/working-weight backing. A new allocation is made only
    /// when an estimator actually changes the weights.
    pub weights: Arc<Array1<f64>>,
    /// Clone-cheap immutable offset backing.
    pub offset: Arc<Array1<f64>>,
    pub spec: TermCollectionSpec,
    pub family: LikelihoodSpec,
    pub options: FitOptions,
    pub kappa_options: SpatialLengthScaleOptimizationOptions,
    pub wiggle: Option<StandardBinomialWiggleConfig>,
    pub penalty_block_gamma_priors: Vec<(String, f64, f64)>,
}

pub struct GaussianLocationScaleFitRequest<'a> {
    pub data: ArrayView2<'a, f64>,
    pub spec: LocationScaleTermSpec,
    pub wiggle: Option<LinkWiggleFormulaSpec>,
    pub options: BlockwiseFitOptions,
    pub kappa_options: SpatialLengthScaleOptimizationOptions,
}

pub struct BinomialLocationScaleFitRequest<'a> {
    pub data: ArrayView2<'a, f64>,
    pub spec: LocationScaleTermSpec,
    pub link_kind: InverseLink,
    pub wiggle: Option<LinkWiggleFormulaSpec>,
    pub options: BlockwiseFitOptions,
    pub kappa_options: SpatialLengthScaleOptimizationOptions,
}

pub struct DispersionLocationScaleFitRequest<'a> {
    pub data: ArrayView2<'a, f64>,
    pub kind: DispersionFamilyKind,
    pub spec: LocationScaleTermSpec,
    pub options: BlockwiseFitOptions,
    pub kappa_options: SpatialLengthScaleOptimizationOptions,
}

pub struct SurvivalLocationScaleFitRequest<'a> {
    pub data: ArrayView2<'a, f64>,
    pub spec: SurvivalLocationScaleTermSpec,
    pub wiggle: Option<LinkWiggleFormulaSpec>,
    pub kappa_options: SpatialLengthScaleOptimizationOptions,
}

pub struct SurvivalTransformationFitRequest<'a> {
    pub data: ArrayView2<'a, f64>,
    pub spec: SurvivalTransformationTermSpec,
}

#[derive(Clone)]
pub struct SurvivalTransformationTermSpec {
    pub age_entry: Array1<f64>,
    pub age_exit: Array1<f64>,
    pub event_target: Array1<u8>,
    pub weights: Array1<f64>,
    pub covariate_spec: TermCollectionSpec,
    pub covariate_offset: Array1<f64>,
    pub baseline_cfg: crate::survival::SurvivalBaselineConfig,
    pub likelihood_mode: crate::survival::SurvivalLikelihoodMode,
    pub time_anchor: f64,
    pub time_build: crate::survival::SurvivalTimeBuildOutput,
    pub weibull_seed: Option<(f64, f64)>,
    pub penalty_block_gamma_priors: Vec<(String, f64, f64)>,
}
pub struct BernoulliMarginalSlopeFitRequest<'a> {
    pub data: ArrayView2<'a, f64>,
    pub spec: BernoulliMarginalSlopeTermSpec,
    pub options: BlockwiseFitOptions,
    pub kappa_options: SpatialLengthScaleOptimizationOptions,
}

pub struct SurvivalMarginalSlopeFitRequest<'a> {
    pub data: ArrayView2<'a, f64>,
    pub spec: SurvivalMarginalSlopeTermSpec,
    pub options: BlockwiseFitOptions,
    pub kappa_options: SpatialLengthScaleOptimizationOptions,
}
pub struct LatentSurvivalFitRequest<'a> {
    pub data: ArrayView2<'a, f64>,
    pub spec: LatentSurvivalTermSpec,
    pub frailty: FrailtySpec,
    pub options: BlockwiseFitOptions,
}

pub struct TransformationNormalFitRequest<'a> {
    pub data: ArrayView2<'a, f64>,
    pub response: Array1<f64>,
    pub weights: Array1<f64>,
    pub offset: Array1<f64>,
    pub covariate_spec: TermCollectionSpec,
    pub config: TransformationNormalConfig,
    pub options: BlockwiseFitOptions,
    pub kappa_options: SpatialLengthScaleOptimizationOptions,
}
pub enum FitRequest<'a> {
    Standard(StandardFitRequest<'a>),
    GaussianLocationScale(GaussianLocationScaleFitRequest<'a>),
    BinomialLocationScale(BinomialLocationScaleFitRequest<'a>),
    DispersionLocationScale(DispersionLocationScaleFitRequest<'a>),
    SurvivalLocationScale(SurvivalLocationScaleFitRequest<'a>),
    SurvivalTransformation(SurvivalTransformationFitRequest<'a>),
    BernoulliMarginalSlope(BernoulliMarginalSlopeFitRequest<'a>),
    SurvivalMarginalSlope(SurvivalMarginalSlopeFitRequest<'a>),
    LatentSurvival(LatentSurvivalFitRequest<'a>),
    TransformationNormal(TransformationNormalFitRequest<'a>),
}

pub struct StandardFitResult {
    pub fit: UnifiedFitResult,
    pub design: TermCollectionDesign,
    pub resolvedspec: TermCollectionSpec,
    /// For each smooth term whether its basis is large enough (#2774): the lack-of-fit verdict on the
    /// residuals, or why there is none. `fit_model` leaves it empty, because it doesn't know which
    /// columns a smooth reads; the formula workflow fills it.
    pub basis_adequacy: Vec<crate::fit_orchestration::drivers::BasisAdequacyRow>,
    /// Aligned with `resolvedspec.smooth_terms`: the basis before freezing of every smooth term whose
    /// resolution nobody chose, `None` where the user did. Freezing replaces the rules for centers and
    /// knots with their results, and the resolution loop needs the rules
    /// ([`gam_terms::smooth::AdaptiveResolution`]).
    pub adaptive_bases: Vec<Option<gam_terms::smooth::SmoothBasisSpec>>,
    /// The fit stopped at its Laplace evidence ([`FitOptions::evidence_only`]).
    pub evidence_only: bool,
    pub kappa_timing: Option<SpatialLengthScaleOptimizationTiming>,
    pub saved_link_state: FittedLinkState,
    pub wiggle_knots: Option<Array1<f64>>,
    pub wiggle_degree: Option<usize>,
    /// Exact canonical function-penalty semantics and smoothing-parameter
    /// order used by the fitted link-wiggle block.
    pub wiggle_penalty_metadata: Option<WigglePenaltyMetadata>,
    /// The working rows of a fit that keeps no P-IRLS state: those of a learned link in its
    /// index, and those beside a bounded slope.
    pub working_rows: Option<crate::gamlss::WorkingRows>,
    /// How much more the rows can vary than the law of the response says, where that law has no
    /// scale of its own. A row of several trials varies at most once more for each of them, and
    /// does where all agree. A yes/no row is one trial, and a Poisson count the limit of ever more.
    pub row_scale: gam_terms::smooth::Scale,
    /// How often each row was seen, where its weight says that and its law has no scale of its
    /// own. Once without.
    pub row_copies: Option<Arc<Array1<f64>>>,
}

impl StandardFitResult {
    /// What each row's working response lies above the linear predictor by.
    pub(super) fn working_misses(&self) -> Option<Array1<f64>> {
        if let Some(rows) = &self.working_rows {
            return Some(rows.missed.clone());
        }
        let mode = self.fit.artifacts.pirls.as_ref()?;
        Some(&mode.solveworking_response - &mode.final_eta)
    }

    /// The weight of each row beside [`Self::working_misses`].
    pub(super) fn working_weights(&self) -> Option<ArrayView1<'_, f64>> {
        if let Some(rows) = &self.working_rows {
            return Some(rows.weights.view());
        }
        Some(self.fit.artifacts.pirls.as_ref()?.solveweights.view())
    }

    /// The strengths the fit ended at ([`FitOptions::start_log_strengths`]),
    /// where its smoothing parameters are those of its design's penalty blocks.
    pub(super) fn log_strengths(&self) -> Option<Vec<f64>> {
        let blocks = &self.design.penaltyinfo;
        let log_lambdas = &self.fit.log_lambdas;
        (log_lambdas.len() == blocks.len()).then(|| {
            log_lambdas
                .iter()
                .zip(blocks)
                .map(|(log_lambda, block)| log_lambda - block.penalty.normalization_scale.ln())
                .collect()
        })
    }

    /// The length that the fit learned for the kernel of smooth `term`.
    pub(super) fn learned_length(&self, term: usize) -> Option<f64> {
        use gam_terms::smooth::{get_spatial_length_scale, spatial_term_supports_hyper_optimization};
        spatial_term_supports_hyper_optimization(&self.resolvedspec, term)
            .then(|| get_spatial_length_scale(&self.resolvedspec, term))
            .flatten()
    }

    /// [`Self::learned_length`] of every smooth, for [`FitConfig::start_lengths`].
    pub(super) fn learned_lengths(&self) -> Vec<Option<f64>> {
        let terms = 0..self.resolvedspec.smooth_terms.len();
        terms.map(|term| self.learned_length(term)).collect()
    }
}

/// The basis of every smooth term of `spec` that carries an adaptive
/// resolution ([`gam_terms::smooth::adaptive_resolution_of`]), aligned with
/// `spec.smooth_terms`.
pub(crate) fn adaptive_bases(
    spec: &TermCollectionSpec,
) -> Vec<Option<gam_terms::smooth::SmoothBasisSpec>> {
    spec.smooth_terms
        .iter()
        .map(|term| {
            gam_terms::smooth::adaptive_resolution_of(&term.basis).map(|_| term.basis.clone())
        })
        .collect()
}

pub struct SurvivalLocationScaleFitResult {
    pub fit: SurvivalLocationScaleTermFitResult,
    pub inverse_link: InverseLink,
    pub wiggle_knots: Option<Array1<f64>>,
    pub wiggle_degree: Option<usize>,
}

pub struct SurvivalTransformationFitResult {
    pub fit: UnifiedFitResult,
    pub resolvedspec: TermCollectionSpec,
    pub baseline_cfg: crate::survival::SurvivalBaselineConfig,
    pub likelihood_mode: crate::survival::SurvivalLikelihoodMode,
    /// The time basis of the fit, as the saved model keeps it.
    pub time_basis: crate::survival::SavedSurvivalTimeBasis,
    pub time_base_ncols: usize,
}

pub enum FitResult {
    /// Complete CTN/outcome predictor with frozen native transformation state.
    Ctn(Box<crate::inference::model::FittedModelPayload>),
    Standard(StandardFitResult),
    GaussianLocationScale(GaussianLocationScaleFitResult),
    /// Joint non-crossing multi-level expectile fit: a Gaussian location-scale
    /// GAM plus one standardized expectile per requested level.
    ExpectileLocationScale(ExpectileLocationScaleFitResult),
    BinomialLocationScale(BinomialLocationScaleFitResult),
    DispersionLocationScale(DispersionLocationScaleFitResult),
    SurvivalLocationScale(SurvivalLocationScaleFitResult),
    SurvivalTransformation(SurvivalTransformationFitResult),
    BernoulliMarginalSlope(BernoulliMarginalSlopeFitResult),
    SurvivalMarginalSlope(SurvivalMarginalSlopeFitResult),
    LatentSurvival(LatentSurvivalTermFitResult),
    TransformationNormal(TransformationNormalFitResult),
    /// The multiresolution residual cascade (#1032), `O(n log n)`. Its posterior is not the one of the
    /// Duchon or Matérn term it stands for, because its finite basis is another, a frame of Wendland
    /// functions. So it is taken only where [`residual_cascade_fast_path`] finds an eligible Gaussian
    /// fit of scattered points in few dimensions that is too large for the dense kernel, and once
    /// it is taken its refusals are the fit's.
    ResidualCascade(gam_solve::residual_cascade::ResidualCascadeFit),
}

impl FitResult {
    /// What the fit itself found to differ from the request, for the reader of its notes.
    pub(crate) fn advisories(&self) -> Vec<String> {
        let dropped = match self {
            Self::BernoulliMarginalSlope(result) => &result.cross_block_warnings,
            Self::SurvivalMarginalSlope(result) => &result.cross_block_warnings,
            _ => return Vec::new(),
        };
        dropped.iter().map(|warning| warning.advisory()).collect()
    }
}

/// Joint multi-level expectile fit `e_τ(x) = μ(x) + c_τ·E[σ(x)]`.
///
/// `location_scale` is the REML/LAML-certified Gaussian location-scale GAM in
/// raw response units; `standardized_expectiles[k]` is the prior-weighted
/// empirical `levels[k]`-expectile `c_τ` of the standardized residuals
/// `(yᵢ − μᵢ)/E[σᵢ]`. Levels are strictly increasing and so are the `c_τ`,
/// which with `σ > 0` makes the curves ordered at every covariate value.
pub struct ExpectileLocationScaleFitResult {
    pub location_scale: GaussianLocationScaleFitResult,
    pub levels: Vec<f64>,
    pub standardized_expectiles: Vec<f64>,
}

/// The fit of a mean and a log-precision block for a family with a dispersion channel (#913), and
/// which family it is.
pub struct DispersionLocationScaleFitResult {
    pub fit: BlockwiseTermFitResult,
    pub kind: DispersionFamilyKind,
}

/// Native cross-fitted conditional score recipe. Each fold learns its own
/// geometry; a full-training CTN is saved for deployment. No influence absorber.
#[derive(Clone, Debug)]
pub struct CtnStage1Recipe {
    /// Explicit nuisance-fold column, optionally checked against groups.
    pub fold_column: Option<String>,
    /// Independent groups used for reproducible whole-group folds.
    pub group_column: Option<String>,
    /// Number of generated group folds.
    pub folds: usize,
    /// Reproducible group-fold seed.
    pub seed: u64,
    /// Stage-1 response column name (the `y` the CTN transforms).
    pub response_column: String,
    /// Covariate formula RHS. Each nuisance fold learns its own geometry.
    pub covariate_formula_rhs: String,
    /// Existing CTN response basis and function-penalty configuration.
    pub config: TransformationNormalConfig,
    /// Optional Stage-1 weight column name.
    pub weight_column: Option<String>,
    /// Optional Stage-1 offset column name.
    pub offset_column: Option<String>,
}

/// A declared finite law of a latent score: ascending nodes and positive
/// weights summing to one (gam#2923).
#[derive(Clone, Debug, PartialEq)]
pub struct DeclaredLatentLaw {
    pub nodes: Vec<f64>,
    pub weights: Vec<f64>,
}

impl CtnStage1Recipe {
    /// A Stage-1 recipe for [`FitConfig::ctn_stage1`]. `response` is the Stage-1 response column and
    /// `covariates` the right-hand side of its formula, such as `"s(pc1) + s(pc2)"`; both are checked.
    /// For the whole predictor give fold and group columns too and call [`fit_from_formula`].
    /// Cross-fitting installs no influence absorber and makes nothing orthogonal.
    pub fn new(
        response: &str,
        covariates: &str,
        config: TransformationNormalConfig,
        weight_column: Option<&str>,
        offset_column: Option<&str>,
    ) -> Result<Self, String> {
        let response_column = response.trim().to_string();
        if response_column.is_empty() {
            return Err("CtnStage1Recipe requires a non-empty Stage-1 response column".to_string());
        }
        let covariate_formula_rhs = covariates.trim().to_string();
        if covariate_formula_rhs.is_empty() {
            return Err(
                "CtnStage1Recipe requires a non-empty Stage-1 covariate formula RHS".to_string(),
            );
        }
        if covariate_formula_rhs.contains('~') {
            return Err(
                "CtnStage1Recipe covariates is a right-hand side only; pass 's(pc1) + s(pc2)', \
                 not 'score ~ s(pc1) + s(pc2)'"
                    .to_string(),
            );
        }
        Ok(Self {
            fold_column: None,
            group_column: None,
            folds: 5,
            seed: 0,
            response_column,
            covariate_formula_rhs,
            config,
            weight_column: weight_column
                .map(str::to_string)
                .filter(|s| !s.trim().is_empty()),
            offset_column: offset_column
                .map(str::to_string)
                .filter(|s| !s.trim().is_empty()),
        })
    }
}
#[derive(Clone, Debug)]
pub struct FitConfig {
    /// Family: "gaussian", "binomial", "poisson", "negative-binomial",
    /// "gamma", "tweedie" (variance power written as `tweedie(p)`), or
    /// None for auto-detect.
    pub family: Option<String>,
    /// Fixed size/overdispersion parameter for `family="negative-binomial"`.
    pub negative_binomial_theta: Option<f64>,
    /// Link: "identity", "logit", "probit", "cloglog", "beta-logistic", or None.
    pub link: Option<String>,
    /// Optional additive offset column for the primary linear predictor.
    pub offset_column: Option<String>,
    /// Optional additive offset column for the noise/log-scale predictor.
    pub noise_offset_column: Option<String>,
    /// Family-level frailty. `None` is represented only by
    /// [`FrailtySpec::None`]; an outer `Option` would create two null states.
    pub frailty: FrailtySpec,

    // Survival-specific
    /// Baseline target: "linear", "weibull", "gompertz", "gompertz-makeham".
    pub baseline_target: String,
    pub baseline_scale: Option<f64>,
    pub baseline_shape: Option<f64>,
    pub baseline_rate: Option<f64>,
    pub baseline_makeham: Option<f64>,
    /// Time basis: "ispline" or "none".
    pub time_basis: String,
    pub time_degree: usize,
    pub time_num_internal_knots: usize,
    /// `"transformation"`, `"location-scale"`, `"weibull"`, `"marginal-slope"`, `"latent"` or
    /// `"latent-binary"`. `None` is `"transformation"` for a `Surv(...)` response
    /// ([`FitConfig::resolved_survival_likelihood`]); with any other response a value is refused.
    pub survival_likelihood: Option<String>,
    /// Residual distribution: "gaussian", "logistic", "gumbel".
    pub survival_distribution: String,
    pub threshold_time_k: Option<usize>,
    pub threshold_time_degree: usize,
    pub sigma_time_k: Option<usize>,
    pub sigma_time_degree: usize,
    /// The number of B-splines in `log t` that the slope of a survival marginal-slope fit varies in
    /// (gam#2765, gam#2767). With `None` the slope does not move along follow-up. With one it is a
    /// surface in `(x, t)`, read at each row's entry and exit, and its rate enters the event density.
    pub slope_time_k: Option<usize>,
    /// Polynomial degree of that margin. Shares the default (`3`) and the
    /// `k >= degree + 1` admission rule with the threshold and sigma margins.
    pub slope_time_degree: usize,

    // Location-scale (GAMLSS)
    /// If set, fit a location-scale model with this formula for the noise parameter.
    pub noise_formula: Option<String>,

    // Marginal-slope
    /// Formula for the slope model (survival marginal-slope or Bernoulli marginal-slope).
    pub slope_formula: Option<String>,
    /// Column name for the z (exposure/dose) variable in marginal-slope models.
    pub z_column: Option<String>,
    /// Columns of genetic residual features `r = φ − E_ref[φ | S, A]`, centred by the caller
    /// (gam#2924). Each enters a Bernoulli marginal slope beside the score with one ridge-shrunk
    /// constant coefficient, and the marginal anchor integrates the joint law of `(z, r)`.
    pub residual_columns: Vec<String>,
    /// Consume an externally fitted latent score without fitting another
    /// conditional or rank-based transform. This assumes a standard-normal
    /// latent law; freezing an input does not certify its conditional law.
    pub frozen_score: bool,
    /// The law of the score that a marginal slope integrates over (gam#2923): `"standard-normal"`,
    /// `"global-empirical"`, or `"auto"`, which is the default and takes the first where the score is
    /// normal enough and its empirical law where no transform makes it so. `frozen_score` pins
    /// `"standard-normal"`.
    pub latent_measure: Option<String>,
    /// A finite law of the score for a survival marginal slope (gam#2923): the index is anchored on
    /// exactly these nodes and weights, the score is taken as supplied, and the saved model keeps it.
    pub declared_latent_law: Option<DeclaredLatentLaw>,
    /// The common log-smoothing levels a Bernoulli marginal-slope fit's
    /// multistart searches from beside its derived start (gnomon#2359); `None`
    /// is the family's own set `[0, +inf, 2, 4, -2]`.
    pub outer_start_levels: Option<Vec<f64>>,
    /// Standalone CTN response-basis options, also used by predictive cross-fitting.
    pub transformation_normal_config: Option<TransformationNormalConfig>,
    /// Optional non-negative per-row training weights column.
    pub weight_column: Option<String>,
    /// The levels `τ ∈ (0, 1)` of `family = "expectile"`, `[0.5]` without any; refused for every other
    /// family. The `τ`-expectile minimizes `Σ wᵢ(τ)·(yᵢ − μᵢ)²` with `wᵢ(τ) = τ` where `yᵢ > μᵢ` and
    /// `1 − τ` elsewhere, so `0.5` is the mean.
    ///
    /// One level is fitted by asymmetrically weighted least squares. Several, strictly increasing, are
    /// one location-scale fit `e_τ(x) = μ(x) + c_τ·σ(x)`, whose curves cannot cross. They can also be
    /// written as `family = "expectile(0.1, 0.9)"`; both spellings together must agree.
    pub expectile_tau: Option<Vec<f64>>,
    /// Cross-fitted predictive CTN, saved with an ordinary marginal-slope outcome.
    pub ctn_stage1: Option<CtnStage1Recipe>,
    /// A previously fitted CTN, applied unchanged to training and prediction.
    /// Mutually exclusive with cross-fitting and an external latent-score column.
    pub frozen_ctn: Option<crate::inference::ctn::FrozenCtn>,

    // Fitting options
    pub scale_dimensions: bool,
    /// Spatial length-scale/anisotropy optimization policy shared by every
    /// formula family. Front ends must set model-wide spatial knobs here rather
    /// than mutating a request after materialization.
    pub spatial_optimization: SpatialLengthScaleOptimizationOptions,
    /// Enable Firth bias reduction for standard single-parameter families.
    pub firth: bool,

    /// GPU backend selection policy. `Auto` uses supported device kernels for
    /// large workloads, `Off` pins execution to CPU kernels, and `Required` fails
    /// loudly when a requested GPU kernel has no compiled backend.
    pub gpu_policy: gam_gpu::GpuPolicy,

    /// Optional per-group metadata supplied by the caller. Fitting ignores this
    /// field; saved-model builders pass it through so deployment consumers can
    /// recover group provenance.
    pub group_metadata: Option<BTreeMap<String, JsonValue>>,

    /// The kind of the caller's table: `"pandas"`, `"polars"`, `"pyarrow"`, `"numpy"`, or
    /// `"unknown"`. The fit ignores it and the saved model keeps it.
    pub training_table_kind: String,

    /// Gamma(shape, rate) priors on the precisions of penalties, each with the
    /// label of its penalty.
    pub penalty_block_gamma_priors: Vec<(String, f64, f64)>,

    /// Settings for smooths of the main, noise and slope formulas, by the columns of the term.
    pub smooths: Vec<SmoothOverride>,
    /// The resolution of each smooth, set by the loop that fits, refines and fits again, never by a
    /// user. The outer `None` builds every smooth at its full basis. An inner `None` takes the starting
    /// resolution that the data give, `Some(r)` the one the last fit asked for.
    pub adaptive_resolution: Option<Vec<Option<gam_terms::smooth::AdaptiveResolution>>>,
    /// Whether that loop still compares sizes, so the fit needs its evidence
    /// alone ([`FitOptions::evidence_only`]).
    pub evidence_only: bool,
    /// The strengths that loop's last fit ended at
    /// ([`FitOptions::start_log_strengths`]).
    pub start_log_strengths: Option<Vec<f64>>,
    /// The likelihood of that fit, with the shape of its link
    /// ([`FitOptions::start_likelihood`]).
    pub start_likelihood: Option<LikelihoodSpec>,
    /// The length that the kernel of each smooth had in that fit, where it was learned: the
    /// search for it starts there. Empty without such a fit.
    pub start_lengths: Vec<Option<f64>>,
    /// Whether the fit computes a coefficient covariance and the standard errors from it. `None` is
    /// each family's default, which is yes. `Some(false)` asks for point estimates only and saves the
    /// time (gam#2718); a fit that has to withhold its covariance does so and says why either way.
    pub compute_covariance: Option<bool>,
    /// A saved model's certified outer point to start from (`warm_start_from`,
    /// gam#3002). Runtime only: the request document cannot carry a model, so the
    /// front ends resolve one with
    /// [`resolve_warm_start`](crate::fit_orchestration::resolve_warm_start).
    pub warm_start: Option<gam_problem::custom_family::WarmStart>,
}

impl Default for FitConfig {
    fn default() -> Self {
        Self {
            compute_covariance: None,
            warm_start: None,
            family: None,
            negative_binomial_theta: None,
            link: None,
            offset_column: None,
            noise_offset_column: None,
            frailty: FrailtySpec::None,
            baseline_target: "linear".into(),
            baseline_scale: None,
            baseline_shape: None,
            baseline_rate: None,
            baseline_makeham: None,
            time_basis: "ispline".into(),
            time_degree: 3,
            time_num_internal_knots: 8,
            survival_likelihood: None,
            survival_distribution: "gaussian".into(),
            threshold_time_k: None,
            threshold_time_degree: 3,
            sigma_time_k: None,
            sigma_time_degree: 3,
            slope_time_k: None,
            slope_time_degree: 3,
            noise_formula: None,
            slope_formula: None,
            z_column: None,
            residual_columns: Vec::new(),
            frozen_score: false,
            latent_measure: None,
            declared_latent_law: None,
            outer_start_levels: None,
            transformation_normal_config: None,
            weight_column: None,
            expectile_tau: None,
            ctn_stage1: None,
            frozen_ctn: None,
            scale_dimensions: false,
            spatial_optimization: SpatialLengthScaleOptimizationOptions::default(),
            firth: false,
            gpu_policy: gam_gpu::GpuPolicy::Auto,
            group_metadata: None,
            training_table_kind: "unknown".to_string(),
            penalty_block_gamma_priors: Vec::new(),
            smooths: Vec::new(),
            adaptive_resolution: None,
            evidence_only: false,
            start_log_strengths: None,
            start_likelihood: None,
            start_lengths: Vec::new(),
        }
    }
}
/// A formula scalar term the training rows cannot identify, removed before
/// fitting: its realized column lies within the rank tolerance of the span of the
/// implicit intercept and the scalar terms kept before it. It is published on the
/// fitted model, so a user sees which term was removed and why (#2627).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct UnidentifiedScalarTerm {
    /// The formula the term was written in, e.g. the marginal or slope formula.
    pub formula: String,
    /// The term as named in that formula.
    pub term: String,
    /// Norm of the term's column after projecting out the intercept and the
    /// scalar terms kept before it.
    pub residual_norm: f64,
    /// The rank tolerance that residual fell inside.
    pub tolerance: f64,
}

/// The result of materializing a formula + config against a dataset.
pub struct MaterializedModel<'a> {
    pub request: FitRequest<'a>,
    pub inference_notes: FitNotes,
    /// Scalar terms materialization removed as unidentified. Empty for every
    /// request that does not prune scalar terms.
    pub unidentified_scalar_terms: Vec<UnidentifiedScalarTerm>,
    /// The survival time basis that this materialization built, with the anchor it was centred at, so
    /// that the saved model records the basis the fit used (#2470). `None` for any other response.
    pub survival_time_basis: Option<crate::survival::SavedSurvivalTimeBasis>,
}
pub struct ResidualCascadeInputs {
    /// One slice per coordinate axis (2 or 3) of the single scattered smooth.
    pub coords: Vec<Vec<f64>>,
    /// Gaussian response.
    pub y: Vec<f64>,
    /// Observation weights (variance is `σ²/w`).
    pub w: Vec<f64>,
    /// Per-axis positive metric scaling `diag(metric)` of `z = diag(metric)·x`.
    pub metric: Vec<f64>,
    /// Sobolev smoothness order `s` of the multilevel Wendland-(3,1) prior,
    /// clamped into the native-space window `(d/2, (d+3)/2]` (issue caveat 1).
    pub sobolev_s: f64,
}

#[cfg(test)]
mod default_workflow_policy_tests {
    use super::*;

    #[test]
    fn raw_materialization_does_not_activate_adaptive_spatial_resolution() {
        assert!(
            FitConfig::default().adaptive_resolution.is_none(),
            "raw materialization must not activate a grow loop it does not own"
        );
    }

}
