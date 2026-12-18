use crate::bms::{
    BernoulliMarginalSlopePosterior, BernoulliMarginalSlopeSavedAloReplay,
    BernoulliMarginalSlopeSavedRows, DeviationRuntime, EmpiricalZGrid, LatentMeasureKind,
    LatentZConditionalCalibration,
    bernoulli_marginal_link_map, replay_saved_bernoulli_marginal_slope_alo,
};
use crate::inference::model::{FittedModel, PredictModelClass, SavedLatentZNormalization};
use crate::latent_anchor::{
    AnchorGridOwned, anchor_first_derivatives, gaussian_anchor, solve_anchor_from,
};
use crate::marginal_slope_shared::probit_frailty_scale as marginal_slope_probit_frailty_scale;
use crate::probability::signed_probit_logcdf_and_mills_ratio;
use crate::survival::lognormal_kernel::FrailtySpec;
use crate::bms::flex_index::{CalibrationLaw, Deviations, FlexIndex};
use crate::survival::marginal_slope::timepoint_exact::flex_row::TERMS;
use gam_linalg::matrix::DesignMatrix;
use gam_problem::types::{InverseLink, LikelihoodSpec};
use gam_runtime::resource::prediction_chunk_rows;
use gam_solve::estimate::{EstimationError, UnifiedFitResult};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, s};
use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};
use std::sync::atomic::{AtomicU64, Ordering};

pub struct PredictResult {
    pub eta: Array1<f64>,
    pub mean: Array1<f64>,
}

/// Input to prediction routines. Contains the design matrix and metadata
/// needed for point prediction plus uncertainty quantification.
pub struct PredictInput {
    /// Design matrix for the primary (mean/location) block.
    pub design: DesignMatrix,
    /// Offset vector for the primary block.
    pub offset: Array1<f64>,
    /// Optional design matrix for the noise/scale block (GAMLSS/survival).
    pub design_noise: Option<DesignMatrix>,
    /// Optional offset vector for the noise/scale block.
    pub offset_noise: Option<Array1<f64>>,
    /// Optional auxiliary scalar covariate used by specialized predictors.
    pub auxiliary_scalar: Option<Array1<f64>>,
    /// Optional auxiliary matrix used by specialized predictors.
    pub auxiliary_matrix: Option<Array2<f64>>,
}

/// Where the conditional latent calibration's conditioning span `a(C)` lives
/// inside a [`PredictInput`] for a given host family (gam#2768).
///
/// The fit regressed z on the *marginal-index* design and prediction must
/// reproduce that exact span — a different set of columns is a different map, and
/// silently applying it would evaluate a different model from the one that was
/// fitted. The two marginal-slope hosts package that span differently:
///
/// * the Bernoulli predictor's primary design **is** the marginal design;
/// * the survival predictor's primary design is the q-design
///   `[time | timewiggle | marginal]`, because q is a function of time as well as
///   of the covariates. Its marginal-index span is therefore the trailing block,
///   not the whole design.
///
/// Naming that difference here is what lets one predictor serve both without
/// either guessing. The width is cross-checked against the calibration's own
/// `basis_ncols` on every application, so a host that names the wrong block is
/// refused rather than silently mis-conditioned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LatentConditioningSpan {
    /// The whole primary design is the conditioning span.
    PrimaryDesign,
    /// The conditioning span is the trailing `ncols` columns of the primary
    /// design.
    PrimaryDesignTail { ncols: usize },
}

/// The maps a fit applied to its latent score before any kernel read it: the
/// saved normalisation, then the conditional location-scale calibration
/// `ζ = (z − m(a))/√v(a)` (#905, gam#2926) if the fit has one.
///
/// This is the one owner of that composition (gam#3016). The fit computes the
/// score its kernel is fitted on through it ([`Self::apply_on_span`] on the
/// training rows, [`Self::calibrate`] wherever the fit applies a calibration it
/// just estimated), the saved marginal-slope predictor reads its kernel score
/// through it, and so does `FittedModel::latent_conditional_residual`, which
/// returns ζ for new rows.
#[derive(Clone, Copy)]
pub(crate) struct FittedLatentScoreMap<'a> {
    pub(crate) normalization: &'a SavedLatentZNormalization,
    pub(crate) conditional: Option<&'a LatentZConditionalCalibration>,
    /// Where `primary_design` carries the conditioning span `a`.
    pub(crate) span: LatentConditioningSpan,
}

/// The normalisation of a score that is already on its fitted scale.
static IDENTITY_NORMALIZATION: SavedLatentZNormalization =
    SavedLatentZNormalization { mean: 0.0, sd: 1.0 };

impl<'a> FittedLatentScoreMap<'a> {
    /// The conditional location-scale step alone, for a fit applying the
    /// calibration it just estimated to scores it has already normalised.
    pub(crate) fn conditional_only(conditional: &'a LatentZConditionalCalibration) -> Self {
        Self {
            normalization: &IDENTITY_NORMALIZATION,
            conditional: Some(conditional),
            span: LatentConditioningSpan::PrimaryDesign,
        }
    }
}

impl FittedLatentScoreMap<'_> {
    /// The fitted latent score of each row: `z_raw` normalised, then calibrated.
    pub(crate) fn apply(
        &self,
        z_raw: &Array1<f64>,
        primary_design: &DesignMatrix,
        context: &str,
    ) -> Result<Array1<f64>, EstimationError> {
        let design = self.conditional.map(|_| primary_design.to_dense());
        let a_block = design
            .as_ref()
            .map(|design| self.conditioning_span(design.view()))
            .transpose()?;
        self.apply_on_span(z_raw, a_block, context)
    }

    /// The fitted latent score of each row with the conditioning span `a`
    /// already in hand, as the fit has it on its training rows. `a_block` is
    /// read only by a conditional calibration, which refuses its absence.
    pub(crate) fn apply_on_span(
        &self,
        z_raw: &Array1<f64>,
        a_block: Option<ArrayView2<'_, f64>>,
        context: &str,
    ) -> Result<Array1<f64>, EstimationError> {
        let normalized = self
            .normalization
            .apply(z_raw, context)
            .map_err(EstimationError::from)?;
        self.calibrate(normalized.view(), a_block)
            .map_err(EstimationError::InvalidInput)
    }

    /// `∂ζ/∂z_raw` of each row, the latent score `ζ` against the score column as
    /// supplied: `1/sd` from the normalisation, times `1/√v(a)` under a
    /// conditional location-scale calibration.
    pub(crate) fn raw_score_derivative(
        &self,
        primary_design: &DesignMatrix,
    ) -> Result<Array1<f64>, EstimationError> {
        let normalised = 1.0 / self.normalization.sd;
        let Some(cal) = self.conditional else {
            return Ok(Array1::from_elem(primary_design.nrows(), normalised));
        };
        let design = primary_design.to_dense();
        let a_block = self.conditioning_span(design.view())?;
        Ok(a_block
            .rows()
            .into_iter()
            .map(|a_row| normalised / cal.conditional_var(a_row).sqrt())
            .collect())
    }

    /// The conditional location-scale calibration on normalised scores, or the
    /// identity when the fit has none.
    pub(crate) fn calibrate(
        &self,
        z: ArrayView1<'_, f64>,
        a_block: Option<ArrayView2<'_, f64>>,
    ) -> Result<Array1<f64>, String> {
        let Some(cal) = self.conditional else {
            return Ok(z.to_owned());
        };
        let a_block = a_block.ok_or_else(|| {
            "conditional latent calibration needs its conditioning span a, and none was supplied"
                .to_string()
        })?;
        cal.apply(z, a_block)
    }

    /// The columns of the dense primary design that carry `a`.
    fn conditioning_span<'d>(
        &self,
        design: ArrayView2<'d, f64>,
    ) -> Result<ArrayView2<'d, f64>, EstimationError> {
        match self.span {
            LatentConditioningSpan::PrimaryDesign => Ok(design),
            LatentConditioningSpan::PrimaryDesignTail { ncols } => {
                let width = design.ncols();
                if ncols > width {
                    return Err(EstimationError::InvalidInput(format!(
                        "conditional latent calibration names the trailing {ncols} columns of the \
                         primary design as its conditioning span, but that design has only \
                         {width} columns"
                    )));
                }
                Ok(design.slice_move(ndarray::s![.., width - ncols..]))
            }
        }
    }
}

/// One prediction row's anchored marginal-slope kernel: everything the rigid
/// (standard-normal) or declared-law (empirical) intercept calibration needs
/// besides the two primaries `(q, b)` it is anchored on.
///
/// [`Self::eta`] re-solves the anchor at the supplied primaries, so a caller
/// integrating over the coefficient posterior evaluates the *anchored* model at
/// every node instead of linearising it at `θ̂`. Built by
/// [`BernoulliMarginalSlopePredictor::anchored_row_kernels`].
pub struct AnchoredRowKernel {
    z: f64,
    /// `∂z/∂z_raw`, the latent score against the score column as supplied.
    z_per_raw_score: f64,
    probit_scale: f64,
    base_link: InverseLink,
    /// `None` is the rigid standard-normal law; `Some` is the declared
    /// empirical law (global, or this row's local mixture), prepared once for
    /// every root this kernel solves.
    grid: Option<AnchorGridOwned>,
    /// The last root solved on this kernel, as `f64` bits (`NaN` before the
    /// first), the seed of the next solve. A posterior rule visits nodes a
    /// few standard deviations apart, so the previous root is within a Halley
    /// step or two of the next; the Gaussian closed form is several. The root
    /// is a function of the equation alone, whatever the seed
    /// ([`crate::latent_anchor::solve_log_tail_root`]), so the seed changes
    /// the work and not the value. Atomic so the kernel stays `Sync` for the
    /// row-parallel callers; a stale seed under contention costs iterations,
    /// never correctness.
    warm_root: AtomicU64,
}

impl AnchoredRowKernel {
    /// The calibrated latent score of this row.
    pub fn latent_z(&self) -> f64 {
        self.z
    }

    /// The probit frailty scale `s` multiplying the slope in the kernel.
    pub fn probit_scale(&self) -> f64 {
        self.probit_scale
    }

    /// The empirical anchor `a(q, b)` at the probit marginal `q` and observed
    /// slope `s·b`, solved from the last root this kernel found.
    fn empirical_anchor(&self, grid: &AnchorGridOwned, q: f64, observed_slope: f64) -> Result<f64, EstimationError> {
        let warm = f64::from_bits(self.warm_root.load(Ordering::Relaxed));
        let seed = if warm.is_finite() { warm } else { gaussian_anchor(q, observed_slope) };
        let root = solve_anchor_from(q, observed_slope, grid.view(), seed)
            .map_err(EstimationError::InvalidInput)?;
        self.warm_root.store(root.to_bits(), Ordering::Relaxed);
        Ok(root)
    }

    /// The base-scale linear predictor at primaries `(q, b)`, with the anchor
    /// re-solved there: `η = c(b)·q + s·b·z` under the standard-normal law and
    /// `η = a(q, b) + s·b·z` under an empirical law, `a` being the root of
    /// `Σ wᵢ Φ(a + s·b·zᵢ) = Φ(q)`. The same formulas
    /// [`BernoulliMarginalSlopePredictor::final_eta_from_theta`] evaluates at
    /// `θ̂`. A posterior node can sit several standard deviations into the tail
    /// of `q`; the root is solved from `q` in log space on the smaller tail, so
    /// it resolves there like anywhere else (gam#2978).
    pub fn eta(&self, q: f64, b: f64) -> Result<f64, EstimationError> {
        let sb = self.probit_scale * b;
        match &self.grid {
            None => Ok((1.0 + sb * sb).sqrt() * q + sb * self.z),
            Some(grid) => {
                let marginal = bernoulli_marginal_link_map(&self.base_link, q)
                    .map_err(EstimationError::InvalidInput)?;
                let intercept = self.empirical_anchor(grid, marginal.q, sb)?;
                Ok(intercept + sb * self.z)
            }
        }
    }

    /// `(∂η/∂z_raw)/b`, the score column as supplied: `s·∂z/∂z_raw`. The anchor
    /// integrates the latent law and never reads this row's score, so the
    /// direct `s·b·z` term carries the whole dependence and `∂η/∂z_raw` is this
    /// times the slope `b`.
    pub fn eta_raw_score_derivative_per_slope(&self) -> f64 {
        self.probit_scale * self.z_per_raw_score
    }

    /// [`Self::eta`] together with its partials `(η, ∂η/∂q, ∂η/∂b)` at the
    /// same primaries, the anchor re-solved there: `∂η/∂q = c(b)` and
    /// `∂η/∂b = s²·b·q/c(b) + s·z` under the standard-normal law, and the
    /// implicit-function derivatives `a_q = μ′(q)/F_a`, `a_b = −F_b/F_a` of the
    /// calibrated intercept (plus `s·z` on `b`) under an empirical law.
    pub fn eta_and_partials(&self, q: f64, b: f64) -> Result<(f64, f64, f64), EstimationError> {
        let scale = self.probit_scale;
        let sb = scale * b;
        match &self.grid {
            None => {
                let c = (1.0 + sb * sb).sqrt();
                Ok((
                    c * q + sb * self.z,
                    c,
                    scale * scale * b * q / c + scale * self.z,
                ))
            }
            Some(grid) => {
                let marginal = bernoulli_marginal_link_map(&self.base_link, q)
                    .map_err(EstimationError::InvalidInput)?;
                let intercept = self.empirical_anchor(grid, marginal.q, sb)?;
                let (a_q, a_b) = anchor_first_derivatives(intercept, marginal.q, sb, grid.view())
                    .map_err(EstimationError::InvalidInput)?;
                Ok((intercept + sb * self.z, a_q * marginal.q1, a_b * scale + scale * self.z))
            }
        }
    }
}

/// The empirical-law intercept `a`, the root of `Σ wᵢ Φ(a + s·b·zᵢ) = Φ(q)`,
/// with its partials `(∂a/∂η, ∂a/∂b)` in the marginal index `η` (through
/// `q′(η) = marginal_q1`) and the slope `b`. The root is the latent anchor's
/// log-space solve at the observed slope `s·b`; the partials are its implicit
/// derivatives there ([`anchor_first_derivatives`]), normalized by the grid
/// density, so a tail index keeps its exact partials (gam#2978).
fn empirical_intercept_and_partials(
    q: f64,
    marginal_q1: f64,
    slope: f64,
    probit_scale: f64,
    nodes: &[f64],
    weights: &[f64],
) -> Result<(f64, f64, f64), EstimationError> {
    let observed_slope = probit_scale * slope;
    let grid = AnchorGridOwned::new(nodes.to_vec(), weights.to_vec());
    let alpha = crate::latent_anchor::solve_anchor(q, observed_slope, grid.view())
        .map_err(EstimationError::InvalidInput)?;
    let (a_q, a_b) = anchor_first_derivatives(alpha, q, observed_slope, grid.view())
        .map_err(EstimationError::InvalidInput)?;
    Ok((alpha, a_q * marginal_q1, a_b * probit_scale))
}

pub struct BernoulliMarginalSlopePredictor {
    pub beta_marginal: Array1<f64>,
    pub beta_slope: Array1<f64>,
    pub beta_score_warp: Option<Array1<f64>>,
    pub beta_link_dev: Option<Array1<f64>>,
    pub base_link: InverseLink,
    pub z_column: String,
    pub latent_z_normalization: SavedLatentZNormalization,
    pub latent_measure: LatentMeasureKind,
    pub baseline_marginal: f64,
    pub baseline_slope: f64,
    pub score_warp_runtime: Option<DeviationRuntime>,
    pub link_deviation_runtime: Option<DeviationRuntime>,
    pub gaussian_frailty_sd: Option<f64>,
    pub latent_z_conditional_calibration: Option<LatentZConditionalCalibration>,
    /// Which block of [`PredictInput::design`] carries the conditioning span the
    /// conditional calibration was fit against. Ignored when
    /// `latent_z_conditional_calibration` is `None`.
    pub latent_conditioning_span: LatentConditioningSpan,
    /// The residual genetic repair block (gam#2924): the fitted geometry that
    /// replays the joint `(z, r)` anchor, and its coefficients (block 2 of the
    /// fit). `None` is the single-score predictor unchanged. The prediction
    /// rows' residual features arrive in [`PredictInput::auxiliary_matrix`].
    pub residual_repair: Option<crate::bms::ResidualRepairGeometry>,
    pub beta_residual: Option<Array1<f64>>,
}

/// Saved marginal-slope affine row coordinates after replaying every fitted
/// latent-score transformation.
struct BernoulliMarginalSlopeSavedAloAffineState {
    marginal_eta: Array1<f64>,
    slope: Array1<f64>,
    latent_z: Array1<f64>,
}

/// What a flexible index reads of its rows, whatever the primaries and the blocks' coefficients
/// ([`BernoulliMarginalSlopePredictor::flexible_rows`]).
pub(crate) struct FlexibleRows {
    score: Array1<f64>,
    laws: Vec<Option<AnchorGridOwned>>,
}

/// A row's index under a score warp or a link deviation, with its derivatives in the primaries and
/// in the blocks' coefficients, the score warp's first. The coefficients' are empty where they were
/// not asked for.
struct FlexibleRow {
    index: f64,
    by_q: f64,
    by_b: f64,
    by_coefficients: Array1<f64>,
}

impl FittedModel {
    /// The predictor of a saved Bernoulli marginal-slope model, or why it has none.
    pub fn bernoulli_marginal_slope_predictor(
        &self,
    ) -> Result<BernoulliMarginalSlopePredictor, String> {
        if !matches!(
            self.predict_model_class(),
            PredictModelClass::BernoulliMarginalSlope
        ) {
            return Err(format!(
                "bernoulli_marginal_slope_predictor: model is not a bernoulli marginal-slope \
                 model (class {:?})",
                self.predict_model_class()
            ));
        }
        let runtime = self
            .saved_prediction_runtime()
            .map_err(|err| format!("bernoulli marginal-slope predictor runtime: {err}"))?;
        let unified = self.unified().ok_or_else(|| {
            "bernoulli marginal-slope predictor requires a unified fit".to_string()
        })?;
        let payload = self.payload();
        let z_column = payload.z_column().cloned().ok_or_else(|| {
            "bernoulli marginal-slope predictor requires a saved z column".to_string()
        })?;
        BernoulliMarginalSlopePredictor::from_unified(
            unified,
            z_column,
            payload.latent_z_normalization.ok_or_else(|| {
                "marginal-slope predictor requires saved latent-z normalization".to_string()
            })?,
            payload.latent_measure.clone().ok_or_else(|| {
                "marginal-slope predictor requires a saved latent measure".to_string()
            })?,
            payload.marginal_baseline.ok_or_else(|| {
                "marginal-slope predictor requires a saved marginal baseline".to_string()
            })?,
            payload.baseline_slope.ok_or_else(|| {
                "marginal-slope predictor requires a saved slope baseline".to_string()
            })?,
            runtime.inverse_link.clone().ok_or_else(|| {
                "marginal-slope predictor requires a resolved inverse link".to_string()
            })?,
            self.family_state
                .frailty()
                .ok_or_else(|| {
                    "marginal-slope predictor requires a saved frailty spec".to_string()
                })?
                .clone(),
            runtime.score_warp,
            runtime.link_deviation,
            runtime.latent_z_conditional_calibration,
            // The Bernoulli predictor's primary design IS the marginal design.
            LatentConditioningSpan::PrimaryDesign,
            runtime.residual_repair,
        )
    }
}

impl BernoulliMarginalSlopePredictor {
    pub fn likelihood_family(&self) -> LikelihoodSpec {
        LikelihoodSpec::binomial_probit()
    }

    pub(crate) fn probit_frailty_scale(&self) -> f64 {
        marginal_slope_probit_frailty_scale(self.gaussian_frailty_sd)
    }

    /// Reconstruct the affine row coordinates consumed by the fitted
    /// likelihood, including the exact saved latent-score calibration.
    fn saved_alo_affine_state(
        &self,
        input: &PredictInput,
    ) -> Result<BernoulliMarginalSlopeSavedAloAffineState, EstimationError> {
        let latent_z_raw = input.auxiliary_scalar.as_ref().ok_or_else(|| {
            EstimationError::InvalidInput(format!(
                "a saved marginal-slope model requires auxiliary z column '{}'",
                self.z_column
            ))
        })?;
        let secondary_design = input.design_noise.as_ref().ok_or_else(|| {
            EstimationError::InvalidInput(
                "a saved marginal-slope model requires the fitted slope design".to_string(),
            )
        })?;
        let n = input.design.nrows();
        if latent_z_raw.len() != n
            || secondary_design.nrows() != n
            || input.offset.len() != n
            || input
                .offset_noise
                .as_ref()
                .is_some_and(|offset| offset.len() != n)
        {
            return Err(EstimationError::InvalidInput(format!(
                "saved marginal-slope row mismatch: primary={n}, slope={}, z={}, primary_offset={}, slope_offset={}",
                secondary_design.nrows(),
                latent_z_raw.len(),
                input.offset.len(),
                input.offset_noise.as_ref().map_or(n, Array1::len),
            )));
        }
        if input.design.ncols() != self.beta_marginal.len()
            || secondary_design.ncols() != self.beta_slope.len()
        {
            return Err(EstimationError::InvalidInput(format!(
                "saved marginal-slope coefficient mismatch: marginal design/beta={}/{}, slope design/beta={}/{}",
                input.design.ncols(),
                self.beta_marginal.len(),
                secondary_design.ncols(),
                self.beta_slope.len(),
            )));
        }

        let latent_z = self.latent_score_map().apply(
            latent_z_raw,
            &input.design,
            "saved marginal-slope",
        )?;
        let marginal_eta = input
            .design
            .dot(&self.beta_marginal)
            .mapv(|value| value + self.baseline_marginal)
            + &input.offset;
        let slope_offset = input
            .offset_noise
            .as_ref()
            .map_or_else(|| Array1::zeros(n), Clone::clone);
        let slope = secondary_design
            .dot(&self.beta_slope)
            .mapv(|value| value + self.baseline_slope)
            + &slope_offset;
        Ok(BernoulliMarginalSlopeSavedAloAffineState {
            marginal_eta,
            slope,
            latent_z,
        })
    }

    fn saved_alo_latent_measure(
        &self,
        input: &PredictInput,
        n_rows: usize,
    ) -> Result<LatentMeasureKind, EstimationError> {
        match &self.latent_measure {
            LatentMeasureKind::StandardNormal => Ok(LatentMeasureKind::StandardNormal),
            LatentMeasureKind::GlobalEmpirical { grid } => {
                Ok(LatentMeasureKind::GlobalEmpirical { grid: grid.clone() })
            }
            LatentMeasureKind::LocalEmpirical { centers, .. } => {
                let conditioning = self.local_conditioning_view(input).ok_or_else(|| {
                    EstimationError::InvalidInput(
                        "a saved marginal-slope model with a local empirical latent measure requires the persisted conditioning matrix"
                            .to_string(),
                    )
                })?;
                let expected_dimension = centers.first().map_or(0, Vec::len);
                if conditioning.dim() != (n_rows, expected_dimension) {
                    return Err(EstimationError::InvalidInput(format!(
                        "saved marginal-slope local empirical conditioning is {}x{}; expected {n_rows}x{expected_dimension}",
                        conditioning.nrows(),
                        conditioning.ncols(),
                    )));
                }
                // One rule rebuilds a saved local law's training mixtures
                // (gam#2929): this route and the survival marginal-slope ALO
                // replay call it, so neither can compose a row's weights
                // differently from the fit that minted them.
                self.latent_measure
                    .with_rebuilt_training_mixtures(conditioning)
                    .map_err(EstimationError::InvalidInput)
            }
        }
    }

    /// Replay the exact fitted row likelihood and observed Hessian for saved-H
    /// ALO.  This is the sole BMS saved-row authority for rigid, flexible,
    /// standard-normal, global-empirical, and local-empirical fits.
    pub fn saved_alo_replay(
        &self,
        input: &PredictInput,
        response: &Array1<f64>,
        prior_weights: &Array1<f64>,
    ) -> Result<BernoulliMarginalSlopeSavedAloReplay, EstimationError> {
        let replay = replay_saved_bernoulli_marginal_slope_alo;
        self.on_saved_rows(input, response, prior_weights, replay)
    }

    /// The posterior of `fit`, which this predictor was made of, on the rows it was fitted to.
    pub fn saved_posterior(
        &self,
        fit: &UnifiedFitResult,
        input: &PredictInput,
        response: &Array1<f64>,
        prior_weights: &Array1<f64>,
    ) -> Result<BernoulliMarginalSlopePosterior, EstimationError> {
        self.on_saved_rows(input, response, prior_weights, |rows| {
            BernoulliMarginalSlopePosterior::of_saved(fit, rows)
        })
    }

    /// What `read` makes of the fitted likelihood on these rows.
    fn on_saved_rows<T>(
        &self,
        input: &PredictInput,
        response: &Array1<f64>,
        prior_weights: &Array1<f64>,
        read: impl FnOnce(BernoulliMarginalSlopeSavedRows<'_>) -> Result<T, String>,
    ) -> Result<T, EstimationError> {
        let affine = self.saved_alo_affine_state(input)?;
        let slope_design = input.design_noise.as_ref().ok_or_else(|| {
            EstimationError::InvalidInput(
                "a saved marginal-slope model requires the persisted slope design".to_string(),
            )
        })?;
        let latent_measure = self.saved_alo_latent_measure(input, response.len())?;
        let residual_features = match self.residual_repair.as_ref() {
            Some(geometry) => Some(self.residual_feature_view(input, geometry)?.to_owned()),
            None => None,
        };
        read(BernoulliMarginalSlopeSavedRows {
            base_link: &self.base_link,
            marginal_design: &input.design,
            slope_design,
            marginal_beta: &self.beta_marginal,
            slope_beta: &self.beta_slope,
            score_warp_beta: self.beta_score_warp.as_ref(),
            link_deviation_beta: self.beta_link_dev.as_ref(),
            marginal_eta: &affine.marginal_eta,
            slope: &affine.slope,
            latent_z: &affine.latent_z,
            response,
            prior_weights,
            latent_measure,
            gaussian_frailty_sd: self.gaussian_frailty_sd,
            score_warp_runtime: self.score_warp_runtime.as_ref(),
            link_deviation_runtime: self.link_deviation_runtime.as_ref(),
            residual_geometry: self.residual_repair.as_ref(),
            residual_beta: self.beta_residual.as_ref(),
            residual_features: residual_features.as_ref(),
        })
        .map_err(EstimationError::InvalidInput)
    }

    /// This predictor's fitted latent-score maps, borrowed.
    pub(crate) fn latent_score_map(&self) -> FittedLatentScoreMap<'_> {
        FittedLatentScoreMap {
            normalization: &self.latent_z_normalization,
            conditional: self.latent_z_conditional_calibration.as_ref(),
            span: self.latent_conditioning_span,
        }
    }

    fn empirical_rigid_intercept_and_gradient(
        &self,
        marginal_eta: f64,
        slope: f64,
        nodes: &[f64],
        weights: &[f64],
    ) -> Result<(f64, f64, f64), EstimationError> {
        let marginal = bernoulli_marginal_link_map(&self.base_link, marginal_eta)
            .map_err(EstimationError::InvalidInput)?;
        let scale = self.probit_frailty_scale();
        empirical_intercept_and_partials(marginal.q, marginal.q1, slope, scale, nodes, weights)
    }

    fn empirical_grid_for_prediction_row(
        &self,
        input: &PredictInput,
        row: usize,
    ) -> Result<Option<EmpiricalZGrid>, EstimationError> {
        match &self.latent_measure {
            LatentMeasureKind::StandardNormal => Ok(None),
            LatentMeasureKind::GlobalEmpirical { grid } => Ok(Some(grid.clone())),
            LatentMeasureKind::LocalEmpirical {
                centers,
                grids,
                top_k,
                bandwidth,
                floor,
                ..
            } => {
                let conditioning = self.local_conditioning_view(input).ok_or_else(|| {
                    EstimationError::InvalidInput(
                        "bernoulli marginal-slope local empirical prediction requires auxiliary conditioning matrix"
                            .to_string(),
                    )
                })?;
                if row >= conditioning.nrows() {
                    return Err(EstimationError::InvalidInput(format!(
                        "local empirical latent prediction row {row} is out of bounds for {} conditioning rows",
                        conditioning.nrows()
                    )));
                }
                let expected_dim = centers.first().map_or(0, Vec::len);
                if conditioning.ncols() != expected_dim {
                    return Err(EstimationError::InvalidInput(format!(
                        "local empirical latent prediction conditioning dimension mismatch: got {}, expected {expected_dim}",
                        conditioning.ncols()
                    )));
                }
                let point = conditioning.row(row).to_vec();
                // The fit mixes and combines every training row's grids with the
                // same two functions (gam#2926), so a row's fitted law and its
                // predicted law are one object.
                let mixture = crate::bms::estimated_latent_law::local_empirical_mixture_for_point(
                    &point,
                    centers,
                    *top_k,
                    crate::bms::estimated_latent_law::LocalLawResolution {
                        bandwidth: *bandwidth,
                        floor: *floor,
                    },
                )
                .map_err(EstimationError::InvalidInput)?;
                crate::bms::combine_empirical_grids(grids, &mixture)
                    .map(Some)
                    .map_err(EstimationError::InvalidInput)
            }
        }
    }

    /// The residual repair features of a prediction input: the trailing block of
    /// `auxiliary_matrix`, after any local-empirical conditioning columns.
    fn residual_feature_view<'a>(
        &self,
        input: &'a PredictInput,
        geometry: &crate::bms::ResidualRepairGeometry,
    ) -> Result<ndarray::ArrayView2<'a, f64>, EstimationError> {
        let matrix = input.auxiliary_matrix.as_ref().ok_or_else(|| {
            EstimationError::InvalidInput(format!(
                "bernoulli marginal-slope prediction requires the residual columns {:?}",
                geometry.columns
            ))
        })?;
        let width = geometry.width();
        if matrix.ncols() < width {
            return Err(EstimationError::InvalidInput(format!(
                "bernoulli marginal-slope prediction auxiliary matrix has {} columns; the residual \
                 repair block needs {width}",
                matrix.ncols()
            )));
        }
        Ok(matrix.slice(ndarray::s![.., matrix.ncols() - width..]))
    }

    /// The local-empirical conditioning columns of `auxiliary_matrix`: its
    /// leading block, followed by the residual repair features when a block is
    /// present.
    fn local_conditioning_view<'a>(
        &self,
        input: &'a PredictInput,
    ) -> Option<ndarray::ArrayView2<'a, f64>> {
        let matrix = input.auxiliary_matrix.as_ref()?;
        let residual_width = self
            .residual_repair
            .as_ref()
            .map_or(0, crate::bms::ResidualRepairGeometry::width);
        Some(matrix.slice(ndarray::s![.., ..matrix.ncols().saturating_sub(residual_width)]))
    }

    /// The residual block's slice of a flat coefficient vector: after the
    /// marginal and slope surfaces.
    fn residual_theta_slice<'a>(
        &self,
        theta: &'a Array1<f64>,
    ) -> Result<ArrayView1<'a, f64>, EstimationError> {
        let beta = self.beta_residual.as_ref().ok_or_else(|| {
            EstimationError::InvalidInput(
                "bernoulli marginal-slope residual repair coefficients are missing".to_string(),
            )
        })?;
        let start = self.beta_marginal.len() + self.beta_slope.len();
        if theta.len() < start + beta.len() {
            return Err(EstimationError::InvalidInput(format!(
                "bernoulli marginal-slope theta length {} cannot hold the residual block at {start}..{}",
                theta.len(),
                start + beta.len()
            )));
        }
        Ok(theta.slice(ndarray::s![start..start + beta.len()]))
    }

    /// The residual genetic repair row index (gam#2924) and its gradient with
    /// respect to every coefficient: `η = c·q + s(g z + βᵀr)` with the anchor
    /// `c = √(1 + s² b̃ᵀ Σ(a) b̃)` replayed from the saved joint covariance —
    /// the pooled matrix, or the conditional model evaluated on the prediction
    /// rows' marginal design. Plug-in and posterior-mean prediction both read
    /// this one function; the coefficient-uncertainty integration of the
    /// posterior mean therefore carries `∂η/∂β` through the anchor, not only
    /// through the linear read `s·r`.
    fn residual_eta_and_gradient(
        &self,
        input: &PredictInput,
        theta: &Array1<f64>,
        need_gradient: bool,
        geometry: &crate::bms::ResidualRepairGeometry,
        z: &Array1<f64>,
        design_slope: &DesignMatrix,
        marginal_eta: &Array1<f64>,
        slope_eta: &Array1<f64>,
    ) -> Result<(Array1<f64>, Option<Array2<f64>>), EstimationError> {
        let n = z.len();
        let width = geometry.width();
        let features = self.residual_feature_view(input, geometry)?;
        if features.nrows() != n || features.ncols() != width {
            return Err(EstimationError::InvalidInput(format!(
                "bernoulli marginal-slope residual features are {}x{} but the prediction has {n} rows and the saved block {width} columns",
                features.nrows(),
                features.ncols()
            )));
        }
        let beta_residual = self.residual_theta_slice(theta)?;
        let beta_residual = beta_residual.to_vec();
        // The joint covariance field on the prediction rows: pooled, or the
        // conditional model on the marginal-index span exactly as at fit time.
        let a_block = input
            .design
            .try_to_dense_arc("bernoulli marginal-slope residual repair conditioning span")
            .map_err(EstimationError::InvalidInput)?;
        let field = geometry
            .covariance_field(a_block.view())
            .map_err(EstimationError::InvalidInput)?;
        let scale = self.probit_frailty_scale();
        let marginal_dim = self.beta_marginal.len();
        let slope_dim = self.beta_slope.len();
        let residual_offset = marginal_dim + slope_dim;
        let mut eta = Array1::<f64>::zeros(n);
        let mut grad = need_gradient.then(|| Array2::<f64>::zeros((n, theta.len())));
        let chunk_size = prediction_chunk_rows(theta.len(), 1, n);
        let mut start = 0usize;
        while start < n {
            let end = (start + chunk_size).min(n);
            let (mc, lc) = if need_gradient {
                (
                    Some(
                        input
                            .design
                            .try_row_chunk(start..end)
                            .map_err(|e| EstimationError::InvalidInput(e.to_string()))?,
                    ),
                    Some(
                        design_slope
                            .try_row_chunk(start..end)
                            .map_err(|e| EstimationError::InvalidInput(e.to_string()))?,
                    ),
                )
            } else {
                (None, None)
            };
            // Each row's anchor replay reads only that row, so the rows run on
            // the pool and scatter in index order: bit for bit the serial loop.
            let rows = (start..end)
                .into_par_iter()
                .map(|i| {
                    let marginal = bernoulli_marginal_link_map(&self.base_link, marginal_eta[i])
                        .map_err(EstimationError::InvalidInput)?;
                    let r = features.row(i);
                    let r = r.as_slice().ok_or_else(|| {
                        EstimationError::InvalidInput(
                            "residual feature row is not contiguous".to_string(),
                        )
                    })?;
                    let grid = self.empirical_grid_for_prediction_row(input, i)?;
                    crate::bms::residual_row_index(
                        &marginal,
                        slope_eta[i],
                        &beta_residual,
                        z[i],
                        r,
                        field.at_row(i),
                        grid.as_ref(),
                        scale,
                    )
                    .map_err(EstimationError::InvalidInput)
                })
                .collect::<Result<Vec<_>, EstimationError>>()?;
            for (li, (eta_i, d_q, d_g, d_beta)) in rows.into_iter().enumerate() {
                let i = start + li;
                eta[i] = eta_i;
                if let (Some(grad), Some(mc), Some(lc)) = (grad.as_mut(), mc.as_ref(), lc.as_ref())
                {
                    let mut row = grad.row_mut(i);
                    for j in 0..marginal_dim {
                        row[j] = d_q * mc[[li, j]];
                    }
                    for j in 0..slope_dim {
                        row[marginal_dim + j] = d_g * lc[[li, j]];
                    }
                    for (j, value) in d_beta.iter().enumerate() {
                        row[residual_offset + j] = *value;
                    }
                }
            }
            start = end;
        }
        Ok((eta, grad))
    }

    pub fn from_unified(
        unified: &UnifiedFitResult,
        z_column: String,
        latent_z_normalization: SavedLatentZNormalization,
        latent_measure: LatentMeasureKind,
        baseline_marginal: f64,
        baseline_slope: f64,
        base_link: InverseLink,
        frailty: FrailtySpec,
        score_warp_runtime: Option<DeviationRuntime>,
        link_deviation_runtime: Option<DeviationRuntime>,
        latent_z_conditional_calibration: Option<crate::bms::LatentZConditionalCalibration>,
        latent_conditioning_span: LatentConditioningSpan,
        residual_repair: Option<crate::bms::ResidualRepairGeometry>,
    ) -> Result<Self, String> {
        let gaussian_frailty_sd = frailty.fixed_gaussian_shift_sd()?;
        if !matches!(
            base_link,
            InverseLink::Standard(gam_problem::types::StandardLink::Probit)
        ) {
            return Err(
                "bernoulli marginal-slope predictor requires a saved probit link".to_string(),
            );
        }
        latent_z_normalization
            .validate("bernoulli marginal-slope predictor")
            .map_err(|e| {
                format!("bernoulli marginal-slope predictor latent z normalization is invalid: {e}")
            })?;
        latent_measure
            .validate("bernoulli marginal-slope predictor latent measure")
            .map_err(|e| {
                format!("bernoulli marginal-slope predictor latent measure is invalid: {e}")
            })?;
        let blocks = &unified.blocks;
        if residual_repair.is_some()
            && (score_warp_runtime.is_some() || link_deviation_runtime.is_some())
        {
            return Err(crate::bms::ResidualRepairRefusal::FlexBlocksUnsupported.to_string());
        }
        let expected_blocks = 2
            + usize::from(residual_repair.is_some())
            + usize::from(score_warp_runtime.is_some())
            + usize::from(link_deviation_runtime.is_some());
        if blocks.len() != expected_blocks {
            return Err(format!(
                "bernoulli marginal-slope predictor requires exactly {expected_blocks} coefficient blocks under the current exact de-nested semantics, got {}",
                blocks.len()
            ));
        }
        let mut cursor = 2usize;
        let beta_residual = match residual_repair.as_ref() {
            Some(geometry) => {
                let beta = blocks
                    .get(cursor)
                    .ok_or_else(|| "missing residual repair coefficient block".to_string())?
                    .beta
                    .clone();
                if beta.len() != geometry.width() {
                    return Err(format!(
                        "bernoulli marginal-slope residual repair block has {} coefficients but \
                         the saved geometry names {} columns",
                        beta.len(),
                        geometry.width()
                    ));
                }
                cursor += 1;
                Some(beta)
            }
            None => None,
        };
        let beta_score_warp = if score_warp_runtime.is_some() {
            let beta = blocks
                .get(cursor)
                .ok_or_else(|| "missing score-warp coefficient block".to_string())?
                .beta
                .clone();
            cursor += 1;
            Some(beta)
        } else {
            None
        };
        let beta_link_dev = if link_deviation_runtime.is_some() {
            Some(
                blocks
                    .get(cursor)
                    .ok_or_else(|| "missing link-deviation coefficient block".to_string())?
                    .beta
                    .clone(),
            )
        } else {
            None
        };
        Ok(Self {
            beta_marginal: blocks[0].beta.clone(),
            beta_slope: blocks[1].beta.clone(),
            beta_score_warp,
            beta_link_dev,
            base_link,
            z_column,
            latent_z_normalization,
            latent_measure,
            baseline_marginal,
            baseline_slope,
            score_warp_runtime,
            link_deviation_runtime,
            gaussian_frailty_sd,
            latent_z_conditional_calibration,
            latent_conditioning_span,
            residual_repair,
            beta_residual,
        })
    }

    pub fn theta(&self) -> Array1<f64> {
        let total = self.beta_marginal.len()
            + self.beta_slope.len()
            + self.beta_residual.as_ref().map_or(0, |b| b.len())
            + self.beta_score_warp.as_ref().map_or(0, |b| b.len())
            + self.beta_link_dev.as_ref().map_or(0, |b| b.len());
        let mut theta = Array1::<f64>::zeros(total);
        let mut cursor = 0usize;
        theta
            .slice_mut(ndarray::s![cursor..cursor + self.beta_marginal.len()])
            .assign(&self.beta_marginal);
        cursor += self.beta_marginal.len();
        theta
            .slice_mut(ndarray::s![cursor..cursor + self.beta_slope.len()])
            .assign(&self.beta_slope);
        cursor += self.beta_slope.len();
        if let Some(beta) = self.beta_residual.as_ref() {
            theta
                .slice_mut(ndarray::s![cursor..cursor + beta.len()])
                .assign(beta);
            cursor += beta.len();
        }
        if let Some(beta) = self.beta_score_warp.as_ref() {
            theta
                .slice_mut(ndarray::s![cursor..cursor + beta.len()])
                .assign(beta);
            cursor += beta.len();
        }
        if let Some(beta) = self.beta_link_dev.as_ref() {
            theta
                .slice_mut(ndarray::s![cursor..cursor + beta.len()])
                .assign(beta);
        }
        theta
    }

    fn split_theta<'a>(
        &'a self,
        theta: &'a Array1<f64>,
    ) -> Result<
        (
            ArrayView1<'a, f64>,
            ArrayView1<'a, f64>,
            Option<ArrayView1<'a, f64>>,
            Option<ArrayView1<'a, f64>>,
        ),
        EstimationError,
    > {
        let expected = self.theta().len();
        if theta.len() != expected {
            return Err(EstimationError::InvalidInput(format!(
                "bernoulli marginal-slope theta length mismatch: expected {expected}, got {}",
                theta.len()
            )));
        }
        let mut cursor = 0usize;
        let marginal = theta.slice(ndarray::s![cursor..cursor + self.beta_marginal.len()]);
        cursor += self.beta_marginal.len();
        let slope = theta.slice(ndarray::s![cursor..cursor + self.beta_slope.len()]);
        cursor += self.beta_slope.len();
        if let Some(beta) = self.beta_residual.as_ref() {
            // The residual block sits between the slope surface and the flex
            // blocks; its slice is read by `residual_theta_slice`.
            cursor += beta.len();
        }
        let score_warp = self.beta_score_warp.as_ref().map(|beta| {
            let view = theta.slice(ndarray::s![cursor..cursor + beta.len()]);
            cursor += beta.len();
            view
        });
        let link_dev = self
            .beta_link_dev
            .as_ref()
            .map(|beta| theta.slice(ndarray::s![cursor..cursor + beta.len()]));
        Ok((marginal, slope, score_warp, link_dev))
    }

    /// Both deviations at the blocks' coefficients, the score warp's first.
    fn flex_deviations<'a>(
        &'a self,
        [score_warp, link_deviation]: [Option<&'a Array1<f64>>; 2],
    ) -> Result<Deviations<'a, TERMS>, EstimationError> {
        Deviations::new(
            self.probit_frailty_scale(),
            self.score_warp_runtime.as_ref().zip(score_warp),
            self.link_deviation_runtime.as_ref().zip(link_deviation),
        )
        .map_err(EstimationError::InvalidInput)
    }

    /// The intercept that calibrates `index` to `Φ(q)` on `law`. The fit solves the same equation
    /// to the same resolution, so the root is the fitted one whatever the start.
    fn flexible_intercept(
        &self,
        index: &FlexIndex<'_, TERMS>,
        law: CalibrationLaw<'_>,
        q: f64,
    ) -> Result<f64, String> {
        index.solve(law, q, index.cold_start(q)).map(|(intercept, _)| intercept)
    }

    /// The row's index at the score `z` and its derivatives, through the intercept `a` its
    /// calibration `ln T(a, b, β) = ln Φ(±q)` determines:
    ///
    /// ```text
    /// a_q = (ln Φ(±q))'/(ln T)_a,   a_b = −(ln T)_b/(ln T)_a,   a_β = −(ln T)_β/(ln T)_a.
    /// ```
    ///
    /// Both sides are the smaller tail in log units, so no derivative underflows with it.
    fn flexible_row(
        &self,
        index: &FlexIndex<'_, TERMS>,
        law: CalibrationLaw<'_>,
        q: f64,
        z: f64,
        coefficients: bool,
    ) -> Result<FlexibleRow, String> {
        let intercept = self.flexible_intercept(index, law, q)?;
        let sign = if q >= 0.0 { -1.0 } else { 1.0 };
        let [log_tail, tail_by_a, .., tail_by_b, _] = index.log_tail(law, intercept, sign)?;
        let [value, by_a, by_b] = index.at(intercept, z);
        let by_tail = by_a / tail_by_a;
        let (_, mills) = signed_probit_logcdf_and_mills_ratio(sign * q);
        let by_coefficients = if coefficients {
            index.by_coefficients(intercept, z)?
                - index.log_tail_by_coefficients(law, intercept, sign, log_tail)? * by_tail
        } else {
            Array1::zeros(0)
        };
        Ok(FlexibleRow {
            index: value,
            by_q: by_tail * sign * mills,
            by_b: by_b - by_tail * tail_by_b,
            by_coefficients,
        })
    }

    pub fn final_eta_and_gradient_from_theta(
        &self,
        input: &PredictInput,
        theta: &Array1<f64>,
        need_gradient: bool,
    ) -> Result<(Array1<f64>, Option<Array2<f64>>), EstimationError> {
        let z = self.prediction_latent_z(input)?;
        let design_slope = input.design_noise.as_ref().ok_or_else(|| {
            EstimationError::InvalidInput(
                "bernoulli marginal-slope prediction requires slope design".to_string(),
            )
        })?;
        let (beta_marginal, beta_slope, beta_score_warp, beta_link_dev) =
            self.split_theta(theta)?;
        if self.score_warp_runtime.is_some() != beta_score_warp.is_some() {
            return Err(EstimationError::InvalidInput(
                "bernoulli marginal-slope saved score-warp runtime/coefficients are inconsistent"
                    .to_string(),
            ));
        }
        if self.link_deviation_runtime.is_some() != beta_link_dev.is_some() {
            return Err(EstimationError::InvalidInput(
                "bernoulli marginal-slope saved link-deviation runtime/coefficients are inconsistent"
                    .to_string(),
            ));
        }
        let n = z.len();
        if input.offset.len() != n {
            return Err(EstimationError::InvalidInput(format!(
                "bernoulli marginal-slope prediction primary offset length mismatch: rows={n}, offset={}",
                input.offset.len()
            )));
        }
        let slope_offset = input
            .offset_noise
            .as_ref()
            .map_or_else(|| Array1::zeros(n), Clone::clone);
        if slope_offset.len() != n {
            return Err(EstimationError::InvalidInput(format!(
                "bernoulli marginal-slope prediction slope offset length mismatch: rows={n}, offset_noise={}",
                slope_offset.len()
            )));
        }
        let marginal_eta = input
            .design
            .dot(&beta_marginal.to_owned())
            .mapv(|v| v + self.baseline_marginal)
            + &input.offset;
        let slope_eta = design_slope
            .dot(&beta_slope.to_owned())
            .mapv(|v| v + self.baseline_slope)
            + &slope_offset;
        if let Some(geometry) = self.residual_repair.as_ref() {
            return self.residual_eta_and_gradient(
                input,
                theta,
                need_gradient,
                geometry,
                &z,
                design_slope,
                &marginal_eta,
                &slope_eta,
            );
        }
        let flex_active =
            self.score_warp_runtime.is_some() || self.link_deviation_runtime.is_some();
        let marginal_dim = self.beta_marginal.len();
        let slope_dim = self.beta_slope.len();
        let slope_offset = marginal_dim;
        let chunk_size = prediction_chunk_rows(theta.len(), 1, n);
        let scale = self.probit_frailty_scale();
        for &eta in &marginal_eta {
            bernoulli_marginal_link_map(&self.base_link, eta)
                .map_err(EstimationError::InvalidInput)?;
        }

        if !flex_active {
            let (final_eta_internal, marginal_scales, slope_scales) = match &self.latent_measure
            {
                LatentMeasureKind::StandardNormal => {
                    let sb_vec = slope_eta.mapv(|b| scale * b);
                    let c_vec = sb_vec.mapv(|sb| (1.0 + sb * sb).sqrt());
                    let final_eta_internal = Array1::from_iter(
                        (0..n).map(|i| c_vec[i] * marginal_eta[i] + sb_vec[i] * z[i]),
                    );
                    let marginal_scales = c_vec;
                    let slope_scales = Array1::from_iter((0..n).map(|i| {
                        marginal_eta[i] * (scale * scale) * slope_eta[i] / marginal_scales[i]
                            + scale * z[i]
                    }));
                    (final_eta_internal, marginal_scales, slope_scales)
                }
                LatentMeasureKind::GlobalEmpirical { .. } | LatentMeasureKind::LocalEmpirical { .. } => {
                    // Each row takes its own law and solves its own anchor with no
                    // warm start shared across rows, so the rows run in parallel and
                    // every value is the one the serial loop computed.
                    let rows = (0..n)
                        .into_par_iter()
                        .map(|i| {
                            let grid = self
                                .empirical_grid_for_prediction_row(input, i)?
                                .ok_or_else(|| {
                                    EstimationError::InvalidInput(
                                        "empirical latent prediction did not produce a row grid"
                                            .to_string(),
                                    )
                                })?;
                            self.empirical_rigid_intercept_and_gradient(
                                marginal_eta[i],
                                slope_eta[i],
                                &grid.nodes,
                                &grid.weights,
                            )
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    let final_eta = Array1::from_iter(
                        rows.iter()
                            .enumerate()
                            .map(|(i, &(intercept, _, _))| intercept + scale * slope_eta[i] * z[i]),
                    );
                    let marginal_scales = Array1::from_iter(rows.iter().map(|&(_, a_marginal, _)| a_marginal));
                    let slope_scales = Array1::from_iter(
                        rows.iter()
                            .enumerate()
                            .map(|(i, &(_, _, a_slope))| a_slope + scale * z[i]),
                    );
                    (final_eta, marginal_scales, slope_scales)
                }
            };

            if !need_gradient {
                return Ok((final_eta_internal, None));
            }

            // Chunk Jacobian: one pass per row fills both blocks.
            let mut grad_internal = Array2::<f64>::zeros((n, theta.len()));
            let mut start = 0usize;
            while start < n {
                let end = (start + chunk_size).min(n);
                let mc = input
                    .design
                    .try_row_chunk(start..end)
                    .map_err(|e| EstimationError::InvalidInput(e.to_string()))?;
                let lc = design_slope
                    .try_row_chunk(start..end)
                    .map_err(|e| EstimationError::InvalidInput(e.to_string()))?;

                for li in 0..(end - start) {
                    let i = start + li;
                    let c = marginal_scales[i];
                    let g_scale = slope_scales[i];
                    let mut row = grad_internal.row_mut(i);
                    for j in 0..marginal_dim {
                        row[j] = c * mc[[li, j]];
                    }
                    for j in 0..slope_dim {
                        row[slope_offset + j] = g_scale * lc[[li, j]];
                    }
                }

                start = end;
            }
            return Ok((final_eta_internal, Some(grad_internal)));
        }

        let [score_warp, link_deviation] =
            [beta_score_warp, beta_link_dev].map(|beta| beta.map(|beta| beta.to_owned()));
        let coefficients = [score_warp.as_ref(), link_deviation.as_ref()];
        let refused = |i: usize, reason: String| {
            EstimationError::InvalidInput(format!("marginal-slope prediction row {i}: {reason}"))
        };
        let deviations = self.flex_deviations(coefficients)?;
        if !need_gradient {
            let eta = (0..n)
                .into_par_iter()
                .map(|i| {
                    let grid = self.prediction_row_law(input, i)?;
                    let law = CalibrationLaw::declared(grid.as_ref().map(AnchorGridOwned::view));
                    let index = deviations.at_slope(slope_eta[i]);
                    self.flexible_intercept(&index, law, marginal_eta[i])
                        .map(|intercept| index.at(intercept, z[i])[0])
                        .map_err(|reason| refused(i, reason))
                })
                .collect::<Result<Vec<_>, _>>()?;
            return Ok((eta.into(), None));
        }

        // A row's solve is far dearer than its Jacobian, so the chunks are also small enough to
        // give every worker several. No row reads another, so the chunk size changes no value.
        let chunk_size = chunk_size.min(n.div_ceil(4 * rayon::current_num_threads()).max(1));
        let mut gradient = Array2::<f64>::zeros((n, theta.len()));
        let eta = gradient
            .axis_chunks_iter_mut(Axis(0), chunk_size)
            .into_par_iter()
            .enumerate()
            .map(|(chunk, mut gradient)| {
                let start = chunk * chunk_size;
                let rows = start..start + gradient.nrows();
                let [marginal, slope] = [&input.design, design_slope].map(|design| {
                    design
                        .try_row_chunk(rows.clone())
                        .map_err(|e| EstimationError::InvalidInput(e.to_string()))
                });
                let (marginal, slope) = (marginal?, slope?);
                let mut eta = Vec::with_capacity(rows.len());
                for (local, i) in rows.enumerate() {
                    let grid = self.prediction_row_law(input, i)?;
                    let law = CalibrationLaw::declared(grid.as_ref().map(AnchorGridOwned::view));
                    let index = deviations.at_slope(slope_eta[i]);
                    let row = self
                        .flexible_row(&index, law, marginal_eta[i], z[i], true)
                        .map_err(|reason| refused(i, reason))?;
                    let mut gradient = gradient.row_mut(local);
                    gradient
                        .slice_mut(s![..slope_offset])
                        .scaled_add(row.by_q, &marginal.row(local));
                    gradient
                        .slice_mut(s![slope_offset..slope_offset + slope_dim])
                        .scaled_add(row.by_b, &slope.row(local));
                    gradient.slice_mut(s![slope_offset + slope_dim..]).assign(&row.by_coefficients);
                    eta.push(row.index);
                }
                Ok(eta)
            })
            .collect::<Result<Vec<_>, EstimationError>>()?;
        Ok((eta.concat().into(), Some(gradient)))
    }

    /// Per-row final (base-scale) linear predictor for an arbitrary
    /// coefficient vector `theta` in the saved `[marginal | slope |
    /// score_warp? | link_dev?]` block order. The marginal-slope rigid
    /// kernel is applied exactly per row, so the returned η is the same
    /// object the point predictor consumes — only parameterised by an
    /// external draw instead of `self.theta()`. Used by the posterior
    /// predictive path (#1049) to map each Laplace draw to its η surface
    /// before the shared eta→bands collapse; the response scale is the
    /// probit inverse link `μ = Φ(η)`.
    pub fn final_eta_from_theta(
        &self,
        input: &PredictInput,
        theta: &Array1<f64>,
    ) -> Result<Array1<f64>, EstimationError> {
        let (eta, _) = self.final_eta_and_gradient_from_theta(input, theta, false)?;
        Ok(eta)
    }

    /// Length of the concatenated coefficient vector this predictor
    /// consumes (`marginal + slope + residual? + score_warp? + link_dev?`). The
    /// posterior predictive path validates each saved draw against this
    /// before mapping it through [`Self::final_eta_from_theta`].
    pub fn theta_len(&self) -> usize {
        self.beta_marginal.len()
            + self.beta_slope.len()
            + self.beta_residual.as_ref().map_or(0, Array1::len)
            + self.beta_score_warp.as_ref().map_or(0, Array1::len)
            + self.beta_link_dev.as_ref().map_or(0, Array1::len)
    }

    /// Whether a score-warp or link-deviation runtime is active. With either,
    /// the calibrated intercept depends on that runtime's whole coefficient
    /// vector, so η is not a function of the two primaries `(q, b)` alone and
    /// [`Self::anchored_row_kernels`] is unavailable.
    pub fn has_flexible_runtime(&self) -> bool {
        self.score_warp_runtime.is_some() || self.link_deviation_runtime.is_some()
    }

    /// Whether a residual repair block (gam#2924) is present. With one, η reads
    /// `βᵀr` and the anchor reads the whole residual coefficient vector through
    /// `b̃ᵀΣb̃`, so η is not a function of `(q, b)` alone and
    /// [`Self::anchored_row_kernels`] is unavailable.
    pub fn has_residual_repair(&self) -> bool {
        self.residual_repair.is_some()
    }

    /// The latent score every kernel evaluation consumes: the saved
    /// normalisation, then the conditional calibration, exactly as the fit
    /// applied them.
    fn prediction_latent_z(&self, input: &PredictInput) -> Result<Array1<f64>, EstimationError> {
        let z_raw = input.auxiliary_scalar.as_ref().ok_or_else(|| {
            EstimationError::InvalidInput(format!(
                "bernoulli marginal-slope prediction requires auxiliary z column '{}'",
                self.z_column
            ))
        })?;
        self.latent_score_map()
            .apply(z_raw, &input.design, "bernoulli marginal-slope prediction")
    }

    /// The two primaries the anchored kernel is a function of, at `theta`:
    /// the marginal index `q = X·β_q + q₀ + offset` and the slope
    /// `b = W·β_b + b₀ + offset_b`, one entry per prediction row. Both are
    /// affine in `theta`, which is what lets a coefficient posterior be
    /// pushed onto `(q, b)` exactly.
    pub fn anchored_primaries(
        &self,
        input: &PredictInput,
        theta: &Array1<f64>,
    ) -> Result<(Array1<f64>, Array1<f64>), EstimationError> {
        let (beta_marginal, beta_slope, _, _) = self.split_theta(theta)?;
        let design_slope = input.design_noise.as_ref().ok_or_else(|| {
            EstimationError::InvalidInput(
                "bernoulli marginal-slope prediction requires slope design".to_string(),
            )
        })?;
        let n = input.design.nrows();
        if input.offset.len() != n {
            return Err(EstimationError::InvalidInput(format!(
                "bernoulli marginal-slope prediction primary offset length mismatch: rows={n}, offset={}",
                input.offset.len()
            )));
        }
        let slope_offset = input
            .offset_noise
            .as_ref()
            .map_or_else(|| Array1::zeros(n), Clone::clone);
        if slope_offset.len() != n {
            return Err(EstimationError::InvalidInput(format!(
                "bernoulli marginal-slope prediction slope offset length mismatch: rows={n}, offset_noise={}",
                slope_offset.len()
            )));
        }
        let marginal_eta = input
            .design
            .dot(&beta_marginal.to_owned())
            .mapv(|v| v + self.baseline_marginal)
            + &input.offset;
        let slope_eta = design_slope
            .dot(&beta_slope.to_owned())
            .mapv(|v| v + self.baseline_slope)
            + &slope_offset;
        Ok((marginal_eta, slope_eta))
    }

    /// One [`AnchoredRowKernel`] per prediction row: the latent score and the
    /// declared latent law the intercept is anchored against, so a caller can
    /// re-solve the anchor at any `(q, b)` — every node of a posterior
    /// integration, not only `θ̂`. Refused while a flexible runtime is active
    /// (see [`Self::has_flexible_runtime`]).
    pub fn anchored_row_kernels(
        &self,
        input: &PredictInput,
    ) -> Result<Vec<AnchoredRowKernel>, EstimationError> {
        if self.has_flexible_runtime() {
            return Err(EstimationError::InvalidInput(
                "bernoulli marginal-slope anchored row kernels are only defined for the rigid \
                 and declared-law latent measures; a score-warp or link-deviation runtime \
                 anchors the intercept on its own coefficient vector"
                    .to_string(),
            ));
        }
        if self.has_residual_repair() {
            return Err(EstimationError::InvalidInput(
                "bernoulli marginal-slope anchored row kernels are functions of (q, b) alone; a \
                 residual repair block (gam#2924) moves the index through its coefficients and \
                 the anchor through the joint (z, r) quadratic form"
                    .to_string(),
            ));
        }
        let z = self.prediction_latent_z(input)?;
        let z_per_raw_score = self
            .latent_score_map()
            .raw_score_derivative(&input.design)?;
        let probit_scale = self.probit_frailty_scale();
        (0..z.len())
            .map(|row| {
                Ok(AnchoredRowKernel {
                    z: z[row],
                    z_per_raw_score: z_per_raw_score[row],
                    probit_scale,
                    base_link: self.base_link.clone(),
                    grid: self.prediction_row_law(input, row)?,
                    warm_root: AtomicU64::new(f64::NAN.to_bits()),
                })
            })
            .collect()
    }

    /// The declared latent law of one prediction row, none on the standard normal.
    fn prediction_row_law(
        &self,
        input: &PredictInput,
        row: usize,
    ) -> Result<Option<AnchorGridOwned>, EstimationError> {
        let grid = self.empirical_grid_for_prediction_row(input, row)?;
        Ok(grid.as_ref().map(AnchorGridOwned::from_grid))
    }

    /// What a score warp or a link deviation reads of the rows of `input`.
    pub(crate) fn flexible_rows(&self, input: &PredictInput) -> Result<FlexibleRows, EstimationError> {
        let score = self.prediction_latent_z(input)?;
        let laws = (0..score.len())
            .map(|row| self.prediction_row_law(input, row))
            .collect::<Result<_, _>>()?;
        Ok(FlexibleRows { score, laws })
    }

    /// `(η, η')` of every row under a score warp or a link deviation, at the primaries `[q, b]`,
    /// their time derivatives and the blocks' coefficients, the score warp's first.
    pub(crate) fn flexible_index_and_rate(
        &self,
        rows: &FlexibleRows,
        [q, b]: [&Array1<f64>; 2],
        [q_rate, b_rate]: [&Array1<f64>; 2],
        [score_warp, link_deviation]: [Option<&Array1<f64>>; 2],
    ) -> Result<(Array1<f64>, Array1<f64>), EstimationError> {
        let deviations = self.flex_deviations([score_warp, link_deviation])?;
        let rows = (0..rows.score.len())
            .into_par_iter()
            .map(|row| {
                let law = rows.laws[row].as_ref().map(AnchorGridOwned::view);
                let index = deviations.at_slope(b[row]);
                let law = CalibrationLaw::declared(law);
                self.flexible_row(&index, law, q[row], rows.score[row], false)
                    .map(|at| (at.index, at.by_q * q_rate[row] + at.by_b * b_rate[row]))
                    .map_err(|reason| {
                        EstimationError::InvalidInput(format!(
                            "marginal-slope prediction row {row}: {reason}"
                        ))
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (index, rate): (Vec<_>, Vec<_>) = rows.into_iter().unzip();
        Ok((index.into(), rate.into()))
    }
}
