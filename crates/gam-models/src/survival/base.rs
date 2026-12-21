use super::hazard_row::{ENTRY, EXIT, HazardRow, SLOPE};
use crate::custom_family::projected_linear_constraint_stationarity_vector;
use crate::gamlss::SharedDesign;
use crate::gamlss::channel_rows::{Channels, RowLoss};
use crate::gamlss::likelihood_rows::{PointDerivatives, PointRows};
use crate::model_types::EstimationError;
use gam_linalg::faer_ndarray::{fast_atv, fast_av, fast_av_into};
use gam_problem::{Coefficients, HyperOperator, LinearPredictor};
use gam_solve::pirls::{
    ConstraintSet, LinearInequalityConstraints, WorkingModel as PirlsWorkingModel, WorkingState,
    array1_l2_norm,
};
use ndarray::{Array1, Array2, ArrayView1, Axis};
use smallvec::smallvec;
use std::ops::Range;
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SurvivalError {
    #[error("input dimensions are inconsistent")]
    DimensionMismatch,
    #[error("inputs contain non-finite values")]
    NonFiniteInput,
    #[error("survival time grid must be finite, non-negative, and strictly increasing")]
    InvalidTimeGrid,
    #[error("cumulative hazard must be nondecreasing")]
    NonMonotoneCumulativeHazard,
    #[error("{reason}")]
    InvalidInput { reason: String },
    #[error("{reason}")]
    NumericalFailure { reason: String },
    #[error("{reason}")]
    EventCodeInvalid { reason: String },
}

impl From<SurvivalError> for String {
    fn from(err: SurvivalError) -> Self {
        err.to_string()
    }
}

impl SurvivalError {
    /// The fixed category of this refusal, so a fit that stops on it raises the
    /// class that names what failed (#2937).
    #[must_use]
    pub fn failure_category(&self) -> gam_problem::FailureCategory {
        use gam_problem::FailureCategory;
        match self {
            // The one-hazard engine's contract on the arrays it is handed.
            Self::DimensionMismatch
            | Self::NonFiniteInput
            | Self::InvalidTimeGrid
            | Self::InvalidInput { .. }
            | Self::EventCodeInvalid { .. } => FailureCategory::Input,
            Self::NonMonotoneCumulativeHazard
            | Self::NumericalFailure { .. } => FailureCategory::Numerical,
        }
    }
}

/// The rows and designs of a fit on `[time | covariates]`. The covariates do not enter the
/// time derivative. The time designs are moved in and the covariate design is shared, so
/// the working model holds no second row-scaled copy of either.
pub struct SurvivalTimeCovarInputs<'a> {
    pub age_entry: ArrayView1<'a, f64>,
    pub age_exit: ArrayView1<'a, f64>,
    /// 1 for an event of any cause, 0 for a censored row.
    pub event_target: ArrayView1<'a, u8>,
    pub sampleweight: ArrayView1<'a, f64>,
    pub time_entry: Array2<f64>,
    pub time_exit: Array2<f64>,
    pub time_derivative: Array2<f64>,
    pub covariates: Arc<Array2<f64>>,
}

#[derive(Debug, Clone)]
pub struct SurvivalBaselineOffsets<'a> {
    /// Baseline target contribution to eta at entry time: eta_target(t_entry).
    pub eta_entry: ArrayView1<'a, f64>,
    /// Baseline target contribution to eta at exit time: eta_target(t_exit).
    pub eta_exit: ArrayView1<'a, f64>,
    /// Baseline target contribution to d eta / d t at exit: eta_target'(t_exit).
    ///
    /// This is used in event terms where log-hazard requires
    /// log(d eta / d t). By threading this as an explicit offset, we get
    /// "parametric default + spline deviation" behavior:
    /// - strong penalty => deviation ~ 0 => model collapses to baseline target,
    /// - weak penalty   => deviation can bend away where data supports it.
    pub derivative_exit: ArrayView1<'a, f64>,
}

#[derive(Debug, Clone)]
pub struct PenaltyBlock {
    pub matrix: Array2<f64>,
    pub lambda: f64,
    pub range: Range<usize>,
    /// Structural nullspace dimension of this penalty matrix.
    /// Used for exact pseudo-logdet computation. 0 means full rank.
    pub nullspace_dim: usize,
}

/// One covariate smoothing block of a flattened survival fit: its local matrix, the joint
/// coefficient range it penalizes, and its structural nullspace dimension.
#[derive(Debug, Clone)]
pub struct CovariatePenaltyBlock<'a> {
    pub matrix: &'a Array2<f64>,
    pub range: Range<usize>,
    pub nullspace_dim: usize,
}

/// The covariate term collection's smoothing blocks a flattened survival fit penalizes, placed
/// at `offset + col_range` in the joint coefficient vector: every non-empty block inside the
/// covariate width, each a plain quadratic `λ βᵀSβ`. The fit and the saved-model sampler both
/// read the penalty set from here, so a rebuild carries exactly the covariate blocks the fit
/// optimized, in the fit's order.
pub(crate) fn covariate_penalty_blocks<'a>(
    penalties: &'a [gam_terms::smooth::BlockwisePenalty],
    nullspace_dims: &[usize],
    p_cov: usize,
    offset: usize,
) -> Vec<CovariatePenaltyBlock<'a>> {
    penalties
        .iter()
        .enumerate()
        .filter(|(_, penalty)| {
            let block_dim = penalty.col_range.len();
            block_dim > 0
                && penalty.local.nrows() == block_dim
                && penalty.local.ncols() == block_dim
                && penalty.col_range.end <= p_cov
        })
        .map(|(penalty_idx, penalty)| CovariatePenaltyBlock {
            matrix: &penalty.local,
            range: (offset + penalty.col_range.start)..(offset + penalty.col_range.end),
            nullspace_dim: nullspace_dims.get(penalty_idx).copied().unwrap_or(0),
        })
        .collect()
}

#[derive(Debug, Clone)]
pub struct PenaltyBlocks {
    pub blocks: Vec<PenaltyBlock>,
}

impl PenaltyBlock {
    /// `S·b` for this block's part of `beta`, each entry summed in twice the precision.
    ///
    /// A strong penalty holds the curve near the null space of `S`. There the terms of `λSb` are
    /// far larger than their sum. Rounded one by one, they moved the objective by more than the
    /// last Newton steps lower it, so the solve refused those steps and ended short of its mode.
    fn times(&self, beta: &Array1<f64>) -> Array1<f64> {
        fast_av(&self.matrix.as_standard_layout(), &beta.slice(ndarray::s![self.range.clone()]))
    }
}

impl PenaltyBlocks {
    pub fn new(blocks: Vec<PenaltyBlock>) -> Self {
        Self { blocks }
    }

    pub fn gradient(&self, beta: &Array1<f64>) -> Array1<f64> {
        let mut grad = Array1::zeros(beta.len());
        for block in &self.blocks {
            if block.lambda == 0.0 {
                continue;
            }
            let mut dst = grad.slice_mut(ndarray::s![block.range.clone()]);
            dst += &(block.lambda * block.times(beta));
        }
        grad
    }

    pub fn hessian(&self, dim: usize) -> Array2<f64> {
        let mut h = Array2::zeros((dim, dim));
        self.addhessian_inplace(&mut h);
        h
    }

    pub fn deviance(&self, beta: &Array1<f64>) -> f64 {
        let mut value = 0.0;
        for block in &self.blocks {
            if block.lambda == 0.0 {
                continue;
            }
            let b = beta.slice(ndarray::s![block.range.clone()]);
            value += 0.5 * block.lambda * b.dot(&block.times(beta));
        }
        value
    }

    pub(crate) fn addhessian_inplace(&self, h: &mut Array2<f64>) {
        for block in &self.blocks {
            if block.lambda == 0.0 {
                continue;
            }
            let start = block.range.start;
            let end = block.range.end;
            h.slice_mut(ndarray::s![start..end, start..end])
                .scaled_add(block.lambda, &block.matrix);
        }
    }
}

/// An entry age at or below this value is an entry at the time origin: the row has no delayed-entry
/// interval. There `H(0) = 0`, so the term `exp(η_entry)` drops, and `η = log H` itself diverges.
///
/// Every place that detects delayed entry reads this constant. It is public so that the fit
/// orchestration picks its time anchor for left-truncated data by the same rule (#1790).
pub const ENTRY_AT_ORIGIN_THRESHOLD: f64 = 1e-8;

/// Relative projected-KKT accuracy required before evaluating survival LAML.
///
/// LAML is an envelope at the fitted inner mode. A looser or decrement-only
/// certificate is not sufficient: differentiating the criterion away from the
/// mode requires higher-order residual-response terms that the survival family
/// deliberately does not approximate.
pub(crate) const SURVIVAL_LAML_STATIONARITY_RELATIVE_TOL: f64 = 1.0e-8;

/// Frozen local coordinates for exact saved-model ALO replay of one
/// cause-specific transformation/Weibull survival row.
pub struct CauseSpecificSurvivalAloRowInput {
    pub eta_exit: f64,
    pub eta_entry: f64,
    pub derivative_exit: f64,
    pub prior_weight: f64,
    pub entry_active: bool,
    pub event: bool,
}

/// Negative-log-likelihood geometry in local coordinates
/// `[eta_exit, eta_entry, derivative_exit]`.
#[derive(Clone, Debug, PartialEq)]
pub struct CauseSpecificSurvivalAloRowGeometry {
    pub nll_score: [f64; 3],
    pub observed_hessian: [[f64; 3]; 3],
}

/// The score and the curvature of the row that the fit takes its own from. The predictor of a part
/// that the row does not have is not read.
pub fn cause_specific_survival_alo_row_geometry(
    input: CauseSpecificSurvivalAloRowInput,
) -> Result<CauseSpecificSurvivalAloRowGeometry, String> {
    if !input.prior_weight.is_finite() || input.prior_weight < 0.0 {
        return Err(format!(
            "cause-specific saved ALO prior weight must be finite and non-negative, got {}",
            input.prior_weight
        ));
    }
    // The live fit drops zero-weight rows before it evaluates any predictor
    // channel. Saved replay must preserve that exact measure: a structurally
    // invalid derivative or overflowing inactive predictor on a row carrying
    // no likelihood mass is irrelevant, and must not turn an exact zero
    // score/curvature row into a diagnostic failure.
    if input.prior_weight == 0.0 {
        return Ok(CauseSpecificSurvivalAloRowGeometry {
            nll_score: [0.0; 3],
            observed_hessian: [[0.0; 3]; 3],
        });
    }
    if !input.eta_exit.is_finite() {
        return Err(format!(
            "cause-specific saved ALO exit index must be finite, got {}",
            input.eta_exit
        ));
    }
    if input.entry_active && !input.eta_entry.is_finite() {
        return Err(format!(
            "cause-specific saved ALO active entry index must be finite, got {}",
            input.eta_entry
        ));
    }
    if input.event && !(input.derivative_exit.is_finite() && input.derivative_exit > 0.0) {
        return Err(format!(
            "cause-specific saved ALO event derivative must be positive and finite, got {}",
            input.derivative_exit
        ));
    }
    let weight = input.prior_weight;
    let mut row = HazardRow { exit: weight * input.eta_exit.exp(), ..HazardRow::default() };
    if input.entry_active {
        row.entry = weight * input.eta_entry.exp();
    }
    if input.event {
        (row.event, row.per_slope) = (weight, input.derivative_exit.recip());
    }
    let (nll_score, observed_hessian) = (row.gradient()?, row.curvature(&[])?);
    if !nll_score.iter().chain(observed_hessian.iter().flatten()).all(|value| value.is_finite()) {
        return Err(format!(
            "cause-specific saved ALO row geometry is non-finite: score={nll_score:?}, \
             hessian={observed_hessian:?}"
        ));
    }
    Ok(CauseSpecificSurvivalAloRowGeometry { nll_score, observed_hessian })
}

pub fn survival_event_code_from_value(value: f64, row_index: usize) -> Result<u8, String> {
    const MAX_AUTO_CAUSES: u8 = 32;
    if !value.is_finite() {
        return Err(SurvivalError::EventCodeInvalid {
            reason: format!(
                "survival event value at row {} is non-finite",
                row_index + 1
            ),
        }
        .into());
    }
    if value < 0.0 {
        return Err(SurvivalError::EventCodeInvalid {
            reason: format!(
                "survival event value at row {} is negative: {value}",
                row_index + 1
            ),
        }
        .into());
    }
    // An event code is an integer; a value that is not one is not a code.
    let rounded = value.round();
    if value != rounded {
        return Err(SurvivalError::EventCodeInvalid {
            reason: format!(
                "survival event value at row {} must be an integer code with 0=censored, got {value}",
                row_index + 1
            ),
        }
        .into());
    }
    if rounded > f64::from(MAX_AUTO_CAUSES) {
        return Err(SurvivalError::EventCodeInvalid {
            reason: format!(
                "survival event value at row {} has code {rounded}; automatic competing-risks detection supports codes 0..={MAX_AUTO_CAUSES}",
                row_index + 1
            ),
        }
        .into());
    }
    Ok(rounded as u8)
}

pub fn cause_count_from_event_codes(
    event_codes: ArrayView1<'_, u8>,
) -> Result<usize, SurvivalError> {
    let max_code = event_codes.iter().copied().max().map_or(0, usize::from);
    if max_code == 0 {
        return Ok(1);
    }

    let mut present = vec![false; max_code + 1];
    for code in event_codes.iter().copied() {
        present[usize::from(code)] = true;
    }
    if (1..=max_code).any(|code| !present[code]) {
        let actual = present
            .iter()
            .enumerate()
            .skip(1)
            .filter_map(|(code, &seen)| seen.then_some(code.to_string()))
            .collect::<Vec<_>>()
            .join(", ");
        return Err(SurvivalError::EventCodeInvalid {
            reason: format!(
                "survival competing-risks event codes must use contiguous positive codes; observed nonzero codes are {{{actual}}}. Remap event codes contiguously (for example, {{0,1,3}} -> {{0,1,2}}), otherwise a phantom cause is fit with no events and pollutes CIF assembly."
            ),
        });
    }

    Ok(max_code)
}

/// The designs of a [`SurvivalTimeCovarInputs`]. The covariates enter both hazard predictors and not
/// the derivative.
#[derive(Debug, Clone)]
struct SurvivalDesign {
    time_entry: Arc<Array2<f64>>,
    time_exit: Arc<Array2<f64>>,
    time_derivative: Arc<Array2<f64>>,
    covariates: Arc<Array2<f64>>,
}

impl SurvivalDesign {
    fn p_total(&self) -> usize {
        self.time_exit.ncols() + self.covariates.ncols()
    }

    /// `[time | covariates]·beta`, for the time design at entry or at exit.
    fn predictor(&self, time: &Array2<f64>, beta: &Array1<f64>) -> Array1<f64> {
        let p_time = time.ncols();
        let mut out = time.dot(&beta.slice(ndarray::s![..p_time]));
        if self.covariates.ncols() > 0 {
            out += &self.covariates.dot(&beta.slice(ndarray::s![p_time..]));
        }
        out
    }

    /// Row `i` of `[time | covariates]`, for the time design at entry or at exit.
    fn fill_row(&self, time: &Array2<f64>, i: usize, out: &mut [f64]) {
        let row = time.row(i).into_iter().chain(self.covariates.row(i));
        for (dst, &src) in out.iter_mut().zip(row) {
            *dst = src;
        }
    }
}

/// Buffers of [`WorkingModelSurvival::log_posterior_and_gradient`]. Each thread
/// that evaluates the posterior owns one.
#[derive(Debug)]
pub struct SurvivalPosteriorWorkspace {
    rows: Vec<HazardRow>,
    covariate_predictor: Array1<f64>,
    eta_entry: Array1<f64>,
    eta_exit: Array1<f64>,
    derivative: Array1<f64>,
    bands: PredictorBands,
    /// The score of the events in the level of their predictors, the same at every `β`.
    event_score: Array1<f64>,
    exposure: f64,
    exposure_gradient: Array1<f64>,
}

impl SurvivalPosteriorWorkspace {
    /// The [exposure](WorkingModelSurvival::exposure) and its gradient where the posterior was
    /// evaluated last.
    pub(crate) fn exposure(&self) -> (f64, &Array1<f64>) {
        (self.exposure, &self.exposure_gradient)
    }
}

/// The accumulated rounding of each row's exit, entry and derivative predictor.
#[derive(Debug)]
struct PredictorBands {
    exit: Array1<f64>,
    entry: Array1<f64>,
    derivative: Array1<f64>,
}

impl PredictorBands {
    fn new(n: usize) -> Self {
        Self {
            exit: Array1::zeros(n),
            entry: Array1::zeros(n),
            derivative: Array1::zeros(n),
        }
    }
}

/// `Σ_j |x_j β_j|`, summed in eight lanes so the loop vectorizes.
fn absolute_dot(row: ArrayView1<'_, f64>, beta: ArrayView1<'_, f64>) -> f64 {
    let (Some(row), Some(beta)) = (row.as_slice(), beta.as_slice()) else {
        return row.iter().zip(beta).map(|(x, b)| (x * b).abs()).sum();
    };
    const LANES: usize = 8;
    let mut lanes = [0.0_f64; LANES];
    let row_chunks = row.chunks_exact(LANES);
    let beta_chunks = beta.chunks_exact(LANES);
    let tail: f64 = row_chunks
        .remainder()
        .iter()
        .zip(beta_chunks.remainder())
        .map(|(x, b)| (x * b).abs())
        .sum();
    for (x, b) in row_chunks.zip(beta_chunks) {
        for lane in 0..LANES {
            lanes[lane] += (x[lane] * b[lane]).abs();
        }
    }
    lanes.iter().sum::<f64>() + tail
}

/// Per-observation gradients of the unpenalized survival NLL in each additive offset channel, at a
/// given β; [`WorkingModelSurvival::offset_channel_residuals`] has the algebra.
///
/// Every array has one entry per observation, 0 in rows whose sample weight is not positive. The
/// baseline-θ chain rule contracts `right` against the η-partial at `age_right`.
#[derive(Clone, Debug)]
pub struct OffsetChannelResiduals {
    /// ∂NLL/∂o_X: w·(exp(η_exit) − δ) per row.
    pub exit: Array1<f64>,
    /// ∂NLL/∂o_E: −w·exp(η_entry) if row has a positive entry interval else 0.
    pub entry: Array1<f64>,
    /// ∂NLL/∂o_D: −w·δ / s (event-row only).
    pub derivative: Array1<f64>,
    /// ∂NLL/∂o_R: interval upper-bound (`R`) η-offset sensitivity,
    /// `−w·∂(log-lik)/∂q_right`. Nonzero only for interval-censored latent
    /// rows; exactly 0 for every other channel/model.
    pub right: Array1<f64>,
}

/// Per-observation Hessians of the unpenalized survival NLL with respect
/// to additive offset channels in `(entry, exit, derivative)` order.
#[derive(Clone, Debug)]
pub struct OffsetChannelCurvatures {
    pub rows: Vec<[[f64; 3]; 3]>,
}

#[derive(Clone, Debug)]
pub struct WorkingModelSurvival {
    age_entry: Array1<f64>,
    age_exit: Array1<f64>,
    entry_at_origin: Array1<bool>,
    event_target: Array1<u8>,
    sampleweight: Array1<f64>,
    design: SurvivalDesign,
    offset_eta_entry: Array1<f64>,
    offset_eta_exit: Array1<f64>,
    offset_derivative_exit: Array1<f64>,
    penalties: PenaltyBlocks,
    structurally_monotonic: bool,
    structural_time_columns: usize,
    /// `κ` of the term `½κ(Σθ − 1)²` over the structural time coefficients, for
    /// a model made by [`Self::with_rise_held`].
    rise_stiffness: Option<f64>,
}

impl WorkingModelSurvival {
    /// `base·e^{log_scale}`, which can be in the range of `f64` when `e^{log_scale}` is not.
    #[inline]
    fn scaled_exp_component(log_scale: f64, base: f64) -> f64 {
        if base == 0.0 {
            return 0.0;
        }
        base.signum() * (log_scale + base.abs().ln()).exp()
    }

    pub(crate) fn coefficient_dim(&self) -> usize {
        self.design.p_total()
    }

    fn nrows(&self) -> usize {
        self.sampleweight.len()
    }

    fn entry_dot(&self, beta: &Array1<f64>) -> Array1<f64> {
        self.design.predictor(&self.design.time_entry, beta)
    }

    fn exit_dot(&self, beta: &Array1<f64>) -> Array1<f64> {
        self.design.predictor(&self.design.time_exit, beta)
    }

    fn derivative_dot(&self, beta: &Array1<f64>) -> Array1<f64> {
        let derivative = &self.design.time_derivative;
        derivative.dot(&beta.slice(ndarray::s![..derivative.ncols()]))
    }

    /// `η` at entry, `η` at exit and `dη/dt` at exit, one value per row.
    fn row_predictors(&self, beta: &Array1<f64>) -> (Array1<f64>, Array1<f64>, Array1<f64>) {
        (
            self.entry_dot(beta) + &self.offset_eta_entry,
            self.exit_dot(beta) + &self.offset_eta_exit,
            self.derivative_dot(beta) + &self.offset_derivative_exit,
        )
    }

    fn fill_entry_row(&self, i: usize, out: &mut [f64]) {
        self.design.fill_row(&self.design.time_entry, i, out);
    }

    fn fill_exit_row(&self, i: usize, out: &mut [f64]) {
        self.design.fill_row(&self.design.time_exit, i, out);
    }

    fn fill_derivative_row(&self, i: usize, out: &mut [f64]) {
        let row = self.design.time_derivative.row(i);
        let (time, covariates) = out.split_at_mut(row.len());
        for (dst, &src) in time.iter_mut().zip(row) {
            *dst = src;
        }
        covariates.fill(0.0);
    }

    /// The loss of `rows` in the coefficients. The covariates move the hazard at entry and at exit.
    fn loss(&self, rows: Vec<HazardRow>) -> PointRows<3, HazardRow> {
        let SurvivalDesign { time_entry, time_exit, time_derivative, covariates } = &self.design;
        let shared = |design: &Arc<Array2<f64>>| SharedDesign::new(Arc::clone(design));
        let channels = Channels::moving([
            (0, shared(time_exit), smallvec![EXIT]),
            (0, shared(time_entry), smallvec![ENTRY]),
            (0, shared(time_derivative), smallvec![SLOPE]),
            (time_exit.ncols(), shared(covariates), smallvec![EXIT, ENTRY]),
        ]);
        PointRows { channels, rows }
    }

    /// The loss at `beta`, the size of its pieces, the predictor at exit and the rows.
    fn rows_at(
        &self,
        beta: &Array1<f64>,
    ) -> Result<(f64, f64, Array1<f64>, Vec<HazardRow>), EstimationError> {
        if beta.len() != self.coefficient_dim() {
            crate::bail_invalid_estim!("survival beta dimension mismatch");
        }
        let (eta_entry, eta_exit, derivative) = self.row_predictors(beta);
        let bands = self.predictor_bands(beta);
        let mut rows = Vec::new();
        let (nll, magnitude) =
            self.accumulate_rows(&eta_entry, &eta_exit, &derivative, &bands, &mut rows)?;
        Ok((nll, magnitude, eta_exit, rows))
    }

    /// The structural derivative `dη/dt` of a row whose rounding band is `band` (see
    /// [`Self::predictor_bands`]), as `(value, slope)`. `None` outside structural monotonicity, or
    /// for a derivative that is negative beyond rounding.
    ///
    /// The derivative is `Σ_j γ_j·M_j(t)` with `γ_j ≥ 0` and M-splines `M_j ≥ 0`, so a negative value
    /// is rounding. Inside the band the baseline is flat: the value is the band, the smallest
    /// derivative the arithmetic tells from zero (#2469), and `slope` is 0, because the clamp is
    /// locally constant in β. Whatever differentiates through the derivative scales its terms by
    /// `slope`, so `ln(value)` and `1/value` carry no gradient or curvature there.
    fn stabilized_structural_derivative(&self, deriv: f64, band: f64) -> Option<(f64, f64)> {
        if !self.structurally_monotonic {
            return None;
        }
        if deriv > band {
            return Some((deriv, 1.0));
        }
        if deriv >= -band {
            return Some((band, 0.0));
        }
        None
    }

    /// Per-row rounding bands of the three linear predictors at `beta`:
    /// `(exit, entry, derivative)`, each `γ_{p+1}·(Σ_j |x_ij·β_j| + |offset_i|)`
    /// — the accumulated rounding of the dot product and its offset, the
    /// quantity every monotonicity and increment guard below is stated
    /// against. `γ_{p+1} = (p+1)·u/(1−(p+1)·u)` already carries the unit
    /// roundoff; multiplying it by `u` again made every band `~u²·magnitude`,
    /// so each guard compared against zero. One `O(n·p)` pass per state
    /// evaluation, the cost of one more design product.
    fn predictor_bands(&self, beta: &Array1<f64>) -> PredictorBands {
        let mut bands = PredictorBands::new(self.nrows());
        self.predictor_bands_into(beta, &mut bands);
        bands
    }

    fn predictor_bands_into(&self, beta: &Array1<f64>, bands: &mut PredictorBands) {
        let growth = gam_linalg::roundoff::accumulation_growth(self.coefficient_dim() + 1);
        let SurvivalDesign { time_entry, time_exit, time_derivative, covariates } = &self.design;
        let (time_beta, covariate_beta) = beta.view().split_at(Axis(0), time_exit.ncols());
        for i in 0..self.nrows() {
            let shared = absolute_dot(covariates.row(i), covariate_beta);
            bands.exit[i] = growth
                * (absolute_dot(time_exit.row(i), time_beta)
                    + shared
                    + self.offset_eta_exit[i].abs());
            bands.entry[i] = growth
                * (absolute_dot(time_entry.row(i), time_beta)
                    + shared
                    + self.offset_eta_entry[i].abs());
            bands.derivative[i] = growth
                * (absolute_dot(time_derivative.row(i), time_beta)
                    + self.offset_derivative_exit[i].abs());
        }
    }

    /// The floor an observed derivative must clear at a row with rounding band `band`: an event
    /// row needs a hazard the arithmetic resolves as positive (`ln(deriv)` and `1/deriv` enter its
    /// likelihood), a censored row only a derivative not negative beyond rounding. The floor is a
    /// `<` test, so an event row additionally needs a strictly positive derivative: a zero band
    /// with a zero derivative clears a zero floor.
    fn derivative_floor(event: bool, band: f64) -> f64 {
        if event { band } else { -band }
    }

    fn validate_penalties(
        penalties: &PenaltyBlocks,
        coefficient_dim: usize,
    ) -> Result<(), SurvivalError> {
        for block in &penalties.blocks {
            if !block.lambda.is_finite() || block.lambda < 0.0 {
                return Err(SurvivalError::NonFiniteInput);
            }
            if block.range.start > block.range.end || block.range.end > coefficient_dim {
                return Err(SurvivalError::DimensionMismatch);
            }
            let block_dim = block.range.end - block.range.start;
            if block.matrix.nrows() != block_dim || block.matrix.ncols() != block_dim {
                return Err(SurvivalError::DimensionMismatch);
            }
            if block.matrix.iter().any(|v| !v.is_finite()) {
                return Err(SurvivalError::NonFiniteInput);
            }
        }
        Ok(())
    }

    pub(crate) fn monotonicity_linear_constraints(&self) -> Option<LinearInequalityConstraints> {
        if !self.structurally_monotonic {
            return None;
        }
        let p = self.coefficient_dim();
        let time_columns = self.structural_time_columns.min(p);
        if time_columns == 0 {
            return None;
        }
        // Every time coefficient is constrained to `γ_j ≥ 0`, also one whose derivative basis is
        // zero at every training row. The derivative basis is a non-negative M-spline
        // (`set_structural_monotonicity` checks each element), so `γ ≥ 0` makes the cumulative hazard
        // monotone at every time, beyond the last training exit too. A tail column left free can
        // turn negative without any training row noticing, and the hazard then decreases at
        // prediction times, which the predictor refuses.
        let mut a = Array2::<f64>::zeros((time_columns, p));
        let b = Array1::<f64>::zeros(time_columns);
        for j in 0..time_columns {
            a[[j, j]] = 1.0;
        }
        Some(LinearInequalityConstraints { a, b })
    }

    fn validate_offsets(
        offsets: SurvivalBaselineOffsets<'_>,
        n: usize,
    ) -> Result<(Array1<f64>, Array1<f64>, Array1<f64>), SurvivalError> {
        let SurvivalBaselineOffsets { eta_entry, eta_exit, derivative_exit } = offsets;
        for offset in [&eta_entry, &eta_exit, &derivative_exit] {
            if offset.len() != n {
                return Err(SurvivalError::DimensionMismatch);
            }
        }
        for offset in [&eta_entry, &eta_exit, &derivative_exit] {
            if offset.iter().any(|v| !v.is_finite()) {
                return Err(SurvivalError::NonFiniteInput);
            }
        }
        Ok((eta_entry.to_owned(), eta_exit.to_owned(), derivative_exit.to_owned()))
    }

    fn validate_common_inputs(
        age_entry: &ArrayView1<f64>,
        age_exit: &ArrayView1<f64>,
        event_target: &ArrayView1<u8>,
        sampleweight: &ArrayView1<f64>,
    ) -> Result<(), SurvivalError> {
        if age_entry.iter().any(|v| !v.is_finite())
            || age_exit.iter().any(|v| !v.is_finite())
            || sampleweight.iter().any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(SurvivalError::NonFiniteInput);
        }
        // A code above 1 is a valid multi-cause label that must be projected first, so it gets its
        // own error and not the one for non-finite inputs.
        if let Some(&label) = event_target.iter().find(|&&v| v > 1) {
            return Err(SurvivalError::EventCodeInvalid {
                reason: format!(
                    "single-hazard survival engine requires a binary {{0, 1}} event_target, got multi-cause label {label}; project competing-risks codes before construction: code > 0 for the pooled any-event baseline, code == k for cause k's block"
                ),
            });
        }
        // Whether there is a target event at all is not checked here. All-censored data have no
        // event score, so no fit can identify the hazard, but the model's guards and its state are
        // well defined on them. The fit orchestration refuses such data before it optimizes.
        if age_entry
            .iter()
            .zip(age_exit.iter())
            .any(|(&entry, &exit)| entry < 0.0 || exit <= 0.0)
        {
            return Err(SurvivalError::NonFiniteInput);
        }
        Ok::<(), _>(())
    }

    fn finish_construction(
        age_entry: ArrayView1<f64>,
        age_exit: ArrayView1<f64>,
        event_target: ArrayView1<u8>,
        sampleweight: ArrayView1<f64>,
        design: SurvivalDesign,
        offset_eta_entry: Array1<f64>,
        offset_eta_exit: Array1<f64>,
        offset_derivative_exit: Array1<f64>,
        penalties: PenaltyBlocks,
    ) -> Self {
        Self {
            age_entry: age_entry.to_owned(),
            age_exit: age_exit.to_owned(),
            entry_at_origin: age_entry.mapv(|t| t <= ENTRY_AT_ORIGIN_THRESHOLD),
            event_target: event_target.to_owned(),
            sampleweight: sampleweight.to_owned(),
            design,
            offset_eta_entry,
            offset_eta_exit,
            offset_derivative_exit,
            penalties,
            structurally_monotonic: false,
            structural_time_columns: 0,
            rise_stiffness: None,
        }
    }

    /// The model with one hazard for an event of any cause.
    pub fn from_time_and_covariates(
        inputs: SurvivalTimeCovarInputs<'_>,
        offsets: SurvivalBaselineOffsets<'_>,
        penalties: PenaltyBlocks,
    ) -> Result<Self, SurvivalError> {
        let n = inputs.age_entry.len();
        let time_shape = inputs.time_exit.dim();
        if inputs.age_exit.len() != n
            || inputs.event_target.len() != n
            || inputs.sampleweight.len() != n
            || time_shape.0 != n
            || inputs.time_entry.dim() != time_shape
            || inputs.time_derivative.dim() != time_shape
            || inputs.covariates.nrows() != n
        {
            return Err(SurvivalError::DimensionMismatch);
        }
        Self::validate_penalties(&penalties, time_shape.1 + inputs.covariates.ncols())?;
        Self::validate_common_inputs(
            &inputs.age_entry,
            &inputs.age_exit,
            &inputs.event_target,
            &inputs.sampleweight,
        )?;
        let designs = [
            &inputs.time_entry,
            &inputs.time_exit,
            &inputs.time_derivative,
            &*inputs.covariates,
        ];
        if designs.iter().any(|design| design.iter().any(|v| !v.is_finite())) {
            return Err(SurvivalError::NonFiniteInput);
        }
        let (offset_eta_entry, offset_eta_exit, offset_derivative_exit) =
            Self::validate_offsets(offsets, n)?;
        Ok(Self::finish_construction(
            inputs.age_entry,
            inputs.age_exit,
            inputs.event_target,
            inputs.sampleweight,
            SurvivalDesign {
                time_entry: Arc::new(inputs.time_entry),
                time_exit: Arc::new(inputs.time_exit),
                time_derivative: Arc::new(inputs.time_derivative),
                covariates: inputs.covariates,
            },
            offset_eta_entry,
            offset_eta_exit,
            offset_derivative_exit,
            penalties,
        ))
    }

    /// Replace the fixed part of the time predictor. A baseline search moves it while the
    /// designs and the penalties stay.
    pub(crate) fn set_baseline_offsets(
        &mut self,
        offsets: SurvivalBaselineOffsets<'_>,
    ) -> Result<(), EstimationError> {
        let (entry, exit, derivative) = Self::validate_offsets(offsets, self.nrows())
            .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
        if self.structurally_monotonic {
            Self::require_nonnegative_derivative_offsets(&derivative)?;
        }
        self.offset_eta_entry = entry;
        self.offset_eta_exit = exit;
        self.offset_derivative_exit = derivative;
        Ok(())
    }

    /// The sign is decided outside the rounding band `γ_n·max|offset|` of the arithmetic
    /// that formed the offsets.
    fn require_nonnegative_derivative_offsets(offsets: &Array1<f64>) -> Result<(), EstimationError> {
        let band = gam_linalg::roundoff::accumulation_growth(offsets.len())
            * offsets.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        if let Some((i, offset)) = offsets.iter().enumerate().find(|(_, offset)| **offset < -band) {
            crate::bail_invalid_estim!(
                "structural monotonicity requires nonnegative derivative offsets; found offset_derivative_exit[{i}]={offset:.3e}"
            );
        }
        Ok(())
    }

    /// Sets the smoothing parameters `λ_k`, one per penalty block. The REML selection of a
    /// transformation survival fit proposes `ρ = log λ`, sets it here and runs the inner constrained
    /// PIRLS again (#563).
    pub fn set_penalty_lambdas(&mut self, lambdas: &[f64]) -> Result<(), EstimationError> {
        if lambdas.len() != self.penalties.blocks.len() {
            crate::bail_invalid_estim!(
                "set_penalty_lambdas expects {} lambdas, got {}",
                self.penalties.blocks.len(),
                lambdas.len()
            );
        }
        for (block, &lambda) in self.penalties.blocks.iter_mut().zip(lambdas.iter()) {
            if !lambda.is_finite() || lambda < 0.0 {
                crate::bail_invalid_estim!("penalty lambda must be finite and >= 0, got {lambda}");
            }
            block.lambda = lambda;
        }
        Ok(())
    }

    /// Declare the first `time_columns` coefficients a monotone time block: its derivative
    /// basis and offsets must be nonnegative and every other column's zero, and the fit keeps
    /// these coefficients nonnegative.
    pub fn set_structural_monotonicity(
        &mut self,
        time_columns: usize,
    ) -> Result<(), EstimationError> {
        let p = self.coefficient_dim();
        if time_columns > p {
            crate::bail_invalid_estim!(
                "structural time columns {} exceed coefficient dimension {}",
                time_columns,
                p
            );
        }
        if time_columns == 0 {
            crate::bail_invalid_estim!("structural monotonicity requires at least one time column");
        }
        Self::require_nonnegative_derivative_offsets(&self.offset_derivative_exit)?;
        // A basis entry's sign or zero is decided outside the rounding band
        // `γ_p·max|entry|` across its row.
        let mut derivative_row = vec![0.0_f64; p];
        for i in 0..self.nrows() {
            self.fill_derivative_row(i, &mut derivative_row);
            let row_band = gam_linalg::roundoff::accumulation_growth(p)
                * derivative_row.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            for j in 0..time_columns {
                let v = derivative_row[j];
                if v < -row_band {
                    crate::bail_invalid_estim!(
                        "structural monotonicity requires nonnegative time-derivative basis entries; found x_derivative[{i},{j}]={v:.3e}"
                    );
                }
            }
            for j in time_columns..p {
                let v = derivative_row[j];
                if v.abs() > row_band {
                    crate::bail_invalid_estim!(
                        "structural monotonicity requires zero derivative contribution outside the time block; found x_derivative[{i},{j}]={v:.3e}"
                    );
                }
            }
        }
        self.structurally_monotonic = true;
        self.structural_time_columns = time_columns;
        Ok(())
    }

    /// The number of survival records the likelihood sums over.
    pub fn n_observations(&self) -> usize {
        self.age_exit.len()
    }

    /// This model with other event indicators, one per row: a competing-risks fit takes
    /// one cause's events and treats the rest as censored.
    pub(crate) fn with_events(mut self, event_target: Array1<u8>) -> Self {
        self.event_target = event_target;
        self
    }

    /// Whether every weighted row enters after the time origin.
    ///
    /// The likelihood then has only differences of the cumulative hazard. A
    /// baseline that hardly rises, at a level that makes up for it, fits the rows
    /// about as well as any other, and the total rise can run to zero with the
    /// level to infinity (#4593).
    pub(crate) fn every_row_enters_late(&self) -> bool {
        self.entry_at_origin
            .iter()
            .zip(self.sampleweight.iter())
            .all(|(&at_origin, &w)| w <= 0.0 || !at_origin)
    }

    /// The weighted number of events.
    pub(crate) fn weighted_events(&self) -> f64 {
        self.sampleweight
            .iter()
            .zip(self.event_target.iter())
            .map(|(&w, &event)| w.max(0.0) * f64::from(event))
            .sum()
    }

    /// The number of leading time coefficients the monotonicity cone is over.
    pub(crate) fn structural_time_columns(&self) -> usize {
        self.structural_time_columns
    }

    /// This model with the total rise of its baseline held near `rise` (#4593).
    ///
    /// The total rise is the sum of the structural time coefficients `γ`. The new
    /// model's time coefficients are `θ = γ/rise`: its time columns are multiplied
    /// by `rise` and the penalties on them by its square, so it has the same
    /// likelihood and the same penalties at `γ = rise·θ`, and it is as well
    /// conditioned for a baseline that hardly rises as for any other. Its
    /// objective has the term `½·stiffness·(Σθ − 1)²` on top. It is quadratic, so
    /// the Hessian's derivatives do not change.
    pub(crate) fn with_rise_held(&self, rise: f64, stiffness: f64) -> Self {
        let mut held = self.clone();
        let columns = self.structural_time_columns;
        let SurvivalDesign { time_entry, time_exit, time_derivative, .. } = &mut held.design;
        for design in [time_entry, time_exit, time_derivative] {
            let mut time = Arc::make_mut(design).slice_mut(ndarray::s![.., ..columns]);
            time.mapv_inplace(|value| value * rise);
        }
        for block in &mut held.penalties.blocks {
            let shared = columns.saturating_sub(block.range.start).min(block.range.len());
            block.matrix.slice_mut(ndarray::s![..shared, ..]).mapv_inplace(|value| value * rise);
            block.matrix.slice_mut(ndarray::s![.., ..shared]).mapv_inplace(|value| value * rise);
        }
        held.rise_stiffness = Some(stiffness);
        held
    }

    /// Whether any weighted row enters after the time origin (left truncation).
    /// Such a row adds `−w·exp(η_entry)·x_entry x_entryᵀ` to the Hessian, so
    /// the inner penalized objective need not be convex and can have more than
    /// one mode at one ρ (#4589).
    pub(crate) fn has_delayed_entry(&self) -> bool {
        self.entry_at_origin
            .iter()
            .zip(self.sampleweight.iter())
            .any(|(&at_origin, &w)| w > 0.0 && !at_origin)
    }

    /// The exponential-baseline start of a structurally monotone time block: a
    /// constant hazard at its maximum-likelihood rate, with every other
    /// coefficient at zero (#4589).
    ///
    /// The time coefficients `a` give the log cumulative hazard a unit slope in
    /// `log t`: they are the least-squares solution of `t·(D a + o_D) = 1` over
    /// the weighted exit rows, with `D` the exit derivative design of the time
    /// block and `o_D` its offset. The solution is exact when the block
    /// reproduces `1/t − o_D` on those rows. With no offset that is a block that
    /// spans `log t`, as the structural I-spline block does. Otherwise the
    /// hazard at the start is the nearest to constant in that least-squares
    /// sense.
    ///
    /// `intercept_column` must be a column of ones in the entry and exit
    /// designs. It takes [`Self::stationary_level`] at `a` alone.
    ///
    /// `None` when the block has no such start: it is not structurally
    /// monotone, the structural columns are not the time block, the
    /// least-squares system is singular, a component of `a` is not strictly
    /// inside the cone, or the data hold no event or no exposure. The rows are
    /// not checked one by one: the solve that takes the start rejects one whose
    /// cumulative hazard decreases over a row.
    pub(crate) fn exponential_baseline_start(
        &self,
        intercept_column: usize,
    ) -> Option<Array1<f64>> {
        use gam_linalg::faer_ndarray::FaerCholesky;
        let p = self.coefficient_dim();
        let p_time = self.structural_time_columns;
        if !self.structurally_monotonic || !(p_time..p).contains(&intercept_column) {
            return None;
        }
        let time_derivative = &self.design.time_derivative;
        if p_time > time_derivative.ncols() {
            return None;
        }
        // Rows the likelihood skips take no part: their row and target are zero.
        let row_scale = Array1::from_shape_fn(self.nrows(), |i| {
            if self.sampleweight[i] > 0.0 {
                self.age_exit[i]
            } else {
                0.0
            }
        });
        let mut log_time_slope = time_derivative.slice(ndarray::s![.., ..p_time]).to_owned();
        for (mut row, &scale) in log_time_slope.outer_iter_mut().zip(row_scale.iter()) {
            row *= scale;
        }
        let target = Array1::from_shape_fn(self.nrows(), |i| {
            if self.sampleweight[i] > 0.0 {
                1.0 - row_scale[i] * self.offset_derivative_exit[i]
            } else {
                0.0
            }
        });
        let direction = log_time_slope
            .t()
            .dot(&log_time_slope)
            .cholesky(faer::Side::Lower)
            .ok()?
            .solvevec(&log_time_slope.t().dot(&target));
        if !direction.iter().all(|&a| a.is_finite() && a > 0.0) {
            return None;
        }
        let mut start = Array1::<f64>::zeros(p);
        start.slice_mut(ndarray::s![..p_time]).assign(&direction);
        start[intercept_column] = self.stationary_level(&start)?;
        Some(start)
    }

    /// The constant that, added to the predictor at `beta`, makes the likelihood
    /// stationary in it: `exp(c) = Σ w δ / Σ w (exp(u_exit) − exp(u_entry))`, the
    /// events over the exposure, with the entry term on the delayed-entry rows only.
    /// `None` without an event or without exposure.
    pub(crate) fn stationary_level(&self, beta: &Array1<f64>) -> Option<f64> {
        let eta_exit = self.exit_dot(beta) + &self.offset_eta_exit;
        let eta_entry = self.entry_dot(beta) + &self.offset_eta_entry;
        // The exposure is taken relative to the largest exit predictor, so a
        // large common offset neither overflows nor underflows the exponentials.
        let reference = (0..self.nrows())
            .filter(|&i| self.sampleweight[i] > 0.0)
            .fold(f64::NEG_INFINITY, |acc, i| acc.max(eta_exit[i]));
        let mut events = 0.0;
        let mut exposure = 0.0;
        for i in 0..self.nrows() {
            let w = self.sampleweight[i];
            if w <= 0.0 {
                continue;
            }
            events += w * f64::from(self.event_target[i]);
            // `exp(exit) − exp(entry)`, without cancellation on a short row. Neither factor exceeds
            // one, however steep the predictor is.
            let since_entry =
                if self.entry_at_origin[i] { 1.0 } else { -(eta_entry[i] - eta_exit[i]).exp_m1() };
            exposure += w * (eta_exit[i] - reference).exp() * since_entry;
        }
        let level = events.ln() - exposure.ln() - reference;
        level.is_finite().then_some(level)
    }

    /// The λ-selection domain of the active penalty blocks (#2812): per block,
    /// the resolvability interval of the block's penalty against the exit
    /// design's Gram on the block's columns. Below the lower edge the block is
    /// unpenalized to working precision, above the upper edge it sits on its
    /// null space to working precision.
    pub fn resolvability_rho_domain(&self) -> (Array1<f64>, Array1<f64>) {
        // The Gram of `[time | covariates]` block by block, without concatenating the two
        // designs into one more row-scaled copy.
        let SurvivalDesign { time_exit, covariates, .. } = &self.design;
        let p = self.coefficient_dim();
        let p_time = time_exit.ncols();
        let mut gram = Array2::<f64>::zeros((p, p));
        gram.slice_mut(ndarray::s![..p_time, ..p_time]).assign(&time_exit.t().dot(&**time_exit));
        let cross = time_exit.t().dot(&**covariates);
        gram.slice_mut(ndarray::s![..p_time, p_time..]).assign(&cross);
        gram.slice_mut(ndarray::s![p_time.., ..p_time]).assign(&cross.t());
        gram.slice_mut(ndarray::s![p_time.., p_time..])
            .assign(&covariates.t().dot(&**covariates));
        let active: Vec<&PenaltyBlock> = self
            .penalties
            .blocks
            .iter()
            .filter(|b| b.lambda > 0.0)
            .collect();
        gam_solve::estimate::rho_domain::resolvability_domain_from_gram_blocks(
            &gram,
            active.iter().map(|b| (b.range.clone(), &b.matrix)),
            active.len(),
        )
    }

    /// The unpenalized NLL at one set of row predictors, and the absolute sum of
    /// its pieces before they cancel: the `w·exp(η)` cumulative-hazard pieces and
    /// each event row's log terms. `rows` is overwritten. A row whose hazard or
    /// cumulative hazard is not one of a survival function is refused.
    fn accumulate_rows(
        &self,
        eta_entry: &Array1<f64>,
        eta_exit: &Array1<f64>,
        derivative_raw: &Array1<f64>,
        bands: &PredictorBands,
        rows: &mut Vec<HazardRow>,
    ) -> Result<(f64, f64), EstimationError> {
        let n = self.nrows();
        let mut nll = 0.0;
        let mut nll_magnitude = 0.0_f64;
        rows.clear();
        rows.resize(n, HazardRow::default());
        for i in 0..n {
            let w = self.sampleweight[i];
            if w <= 0.0 {
                continue;
            }
            let entry_age = self.age_entry[i];
            let exit_age = self.age_exit[i];
            if !entry_age.is_finite() || !exit_age.is_finite() || exit_age < entry_age {
                crate::bail_invalid_estim!(
                    "survival ages must be finite with age_exit >= age_entry"
                );
            }
            let d = f64::from(self.event_target[i]);

            let has_entry_interval = !self.entry_at_origin[i];
            let interval_scale = if has_entry_interval {
                eta_exit[i].max(eta_entry[i])
            } else {
                eta_exit[i]
            };
            let h_e_scaled = (eta_exit[i] - interval_scale).exp();
            let h_s_scaled = if has_entry_interval {
                (eta_entry[i] - interval_scale).exp()
            } else {
                0.0
            };
            let interval_scaled = h_e_scaled - h_s_scaled;
            let interval = Self::scaled_exp_component(interval_scale, interval_scaled);
            if !interval.is_finite() {
                return Err(EstimationError::pirls_row_geometry_unrepresentable(
                    i,
                    "the cumulative hazard from entry to exit",
                    interval_scale,
                    interval,
                ));
            }
            let (deriv, deriv_slope) = self
                .stabilized_structural_derivative(derivative_raw[i], bands.derivative[i])
                .unwrap_or((derivative_raw[i], 1.0));
            // A negative dη/dt at an exit time is a decreasing cumulative hazard, and `S(t)` is then
            // no survival function: event and censored rows both refuse it. An event row also takes
            // `ln(deriv)` and `1/deriv`, so it needs a derivative the arithmetic resolves as
            // positive; in a censored row zero to within rounding is feasible. The floors are the
            // row's own rounding band (#2469).
            let mono_floor = Self::derivative_floor(d > 0.0, bands.derivative[i]);
            // With a zero band a zero derivative clears the floor. In an event row that is a
            // likelihood of `−∞`, refused here rather than turned into `ln 0` and `0/0` below.
            if !deriv.is_finite() || deriv < mono_floor || (d > 0.0 && !(deriv > 0.0)) {
                return Err(EstimationError::ParameterConstraintViolation(format!(
                    "survival monotonicity violated at row {}: d_eta/dt={:.3e} <= tolerance={:.3e} \
                     (band {:.3e})",
                    i, deriv, mono_floor, bands.derivative[i]
                )));
            }
            if has_entry_interval {
                // `H(exit) − H(entry)` is `exp(η_exit) − exp(η_entry)` up to the
                // shared scale; each exponential carries its argument's rounding
                // band times its value, plus one rounding of its own. A
                // decrease inside that band is arithmetic, beyond it the
                // cumulative hazard genuinely decreased and S(t) is not a
                // survival function (#2469; this was a `1e-10·scale` constant).
                let increment_guard = h_e_scaled * bands.exit[i]
                    + h_s_scaled * bands.entry[i]
                    + gam_linalg::roundoff::UNIT_ROUNDOFF * (h_e_scaled + h_s_scaled);
                if interval_scaled + increment_guard < 0.0 {
                    return Err(EstimationError::ParameterConstraintViolation(format!(
                        "survival cumulative hazard decreased over row {}: H(exit)-H(entry)={:.6e}",
                        i, interval
                    )));
                }
            }
            nll += w * interval;

            let w_exit_i = w * eta_exit[i].exp();
            let w_entry_i = if has_entry_interval {
                w * eta_entry[i].exp()
            } else {
                0.0
            };
            if !w_exit_i.is_finite() {
                return Err(EstimationError::pirls_row_geometry_unrepresentable(
                    i,
                    "the weighted cumulative hazard at exit",
                    eta_exit[i],
                    w_exit_i,
                ));
            }
            rows[i].exit = w_exit_i;
            rows[i].entry = w_entry_i;
            nll_magnitude += w_exit_i + w_entry_i;

            if d > 0.0 {
                // `deriv_slope` is the derivative of the structural clamp: on
                // the floored branch the NLL's `ln(deriv)` term is locally
                // constant in β, so its score and curvature channels vanish.
                rows[i].event = w;
                rows[i].per_slope = deriv_slope / deriv;
                nll += -w * (eta_exit[i] + deriv.ln());
                nll_magnitude += w * (eta_exit[i].abs() + deriv.ln().abs());
            }
        }
        Ok((nll, nll_magnitude))
    }

    /// Buffers for [`Self::log_posterior_and_gradient`].
    pub(crate) fn posterior_workspace(&self) -> SurvivalPosteriorWorkspace {
        let n = self.nrows();
        let events = Array1::from_shape_fn(n, |i| {
            self.sampleweight[i].max(0.0) * f64::from(self.event_target[i])
        });
        let mut event_score = Array1::zeros(self.coefficient_dim());
        let (mut time, mut covariates) =
            event_score.view_mut().split_at(Axis(0), self.design.time_exit.ncols());
        time.assign(&self.design.time_exit.t().dot(&events));
        covariates.assign(&self.design.covariates.t().dot(&events));
        SurvivalPosteriorWorkspace {
            rows: Vec::with_capacity(n),
            covariate_predictor: Array1::zeros(n),
            eta_entry: Array1::zeros(n),
            eta_exit: Array1::zeros(n),
            derivative: Array1::zeros(n),
            bands: PredictorBands::new(n),
            exposure: 0.0,
            exposure_gradient: Array1::zeros(event_score.len()),
            event_score,
        }
    }

    /// The predictors at entry and at exit and the time derivative of `beta`, row by row.
    fn predict_into(&self, beta: ArrayView1<'_, f64>, workspace: &mut SurvivalPosteriorWorkspace) {
        let SurvivalDesign { time_entry, time_exit, time_derivative, covariates } = &self.design;
        let (time_beta, covariate_beta) = beta.split_at(Axis(0), time_exit.ncols());
        fast_av_into(time_entry, &time_beta, &mut workspace.eta_entry);
        fast_av_into(time_exit, &time_beta, &mut workspace.eta_exit);
        fast_av_into(time_derivative, &time_beta, &mut workspace.derivative);
        if covariates.ncols() > 0 {
            fast_av_into(covariates, &covariate_beta, &mut workspace.covariate_predictor);
            workspace.eta_entry += &workspace.covariate_predictor;
            workspace.eta_exit += &workspace.covariate_predictor;
        }
        workspace.eta_entry += &self.offset_eta_entry;
        workspace.eta_exit += &self.offset_eta_exit;
        workspace.derivative += &self.offset_derivative_exit;
    }

    /// `G(β) = Σ w·(e^{η_exit} − e^{η_entry})`, the cumulative hazard the rows collect, which the
    /// log likelihood subtracts. It is not a number where an event has no hazard.
    pub(crate) fn exposure(
        &self,
        beta: ArrayView1<'_, f64>,
        workspace: &mut SurvivalPosteriorWorkspace,
    ) -> f64 {
        self.predict_into(beta, workspace);
        (0..self.nrows())
            .filter(|&i| self.sampleweight[i] > 0.0)
            .map(|i| {
                if self.event_target[i] > 0 && workspace.derivative[i] <= 0.0 {
                    return f64::NAN;
                }
                let before =
                    if self.entry_at_origin[i] { 0.0 } else { workspace.eta_entry[i].exp() };
                self.sampleweight[i] * (workspace.eta_exit[i].exp() - before)
            })
            .sum()
    }

    /// `log π(β | λ, y)` up to its normalizing constant, the log likelihood less
    /// the penalty energy `½βᵀS_λβ`, with its gradient written into `gradient`.
    ///
    /// The likelihood is the one [`Self::update_state`] fits. That method also
    /// forms the `O(n·p²)` curvature; a sampler needs only the value and the
    /// gradient, `O(n·p)`, at each step. A `β` at which the model is not a
    /// survival function is refused with the error `update_state` gives.
    pub(crate) fn log_posterior_and_gradient(
        &self,
        beta: &Array1<f64>,
        workspace: &mut SurvivalPosteriorWorkspace,
        gradient: &mut Array1<f64>,
    ) -> Result<f64, EstimationError> {
        let p = self.coefficient_dim();
        if beta.len() != p || gradient.len() != p {
            crate::bail_invalid_estim!("survival beta dimension mismatch");
        }
        self.predict_into(beta.view(), workspace);
        self.predictor_bands_into(beta, &mut workspace.bands);
        let (nll, _) = self.accumulate_rows(
            &workspace.eta_entry,
            &workspace.eta_exit,
            &workspace.derivative,
            &workspace.bands,
            &mut workspace.rows,
        )?;

        // `log L = Σ δw·(η_exit + ln s) − G`, with `∂G/∂η_exit = w·e^{η_exit}` and
        // `∂G/∂η_entry = −w·e^{η_entry}`. The predictors are read no more, and their buffers take
        // these derivatives.
        let SurvivalDesign { time_entry, time_exit, time_derivative, covariates } = &self.design;
        let SurvivalPosteriorWorkspace {
            rows,
            covariate_predictor: collected,
            eta_exit: after,
            eta_entry: before,
            derivative: events,
            event_score,
            exposure,
            exposure_gradient,
            ..
        } = workspace;
        for (i, row) in rows.iter().enumerate() {
            (after[i], before[i], events[i]) = (row.exit, row.entry, -row.slope_score());
            collected[i] = row.exit - row.entry;
        }
        *exposure = collected.sum();
        let (mut time, mut levels) =
            exposure_gradient.view_mut().split_at(Axis(0), time_exit.ncols());
        time.assign(&fast_atv(time_exit, after));
        time -= &fast_atv(time_entry, before);
        if covariates.ncols() > 0 {
            levels.assign(&fast_atv(covariates, collected));
        }
        gradient.assign(event_score);
        *gradient -= &*exposure_gradient;
        let mut time = gradient.slice_mut(ndarray::s![..time_exit.ncols()]);
        time += &fast_atv(time_derivative, events);
        let (penalty_energy, penalty_gradient) = self.penalty_energy_and_gradient(beta);
        *gradient -= &penalty_gradient;
        Ok(-nll - penalty_energy)
    }

    /// `½βᵀSβ` and `Sβ`, with the term that holds the total rise where there is one.
    fn penalty_energy_and_gradient(&self, beta: &Array1<f64>) -> (f64, Array1<f64>) {
        let mut energy = self.penalties.deviance(beta);
        let mut gradient = self.penalties.gradient(beta);
        if let Some(stiffness) = self.rise_stiffness {
            let time = ndarray::s![..self.structural_time_columns];
            let excess = beta.slice(time).sum() - 1.0;
            energy += 0.5 * stiffness * excess * excess;
            gradient.slice_mut(time).mapv_inplace(|value| value + stiffness * excess);
        }
        (energy, gradient)
    }

    pub fn update_state(&self, beta: &Array1<f64>) -> Result<WorkingState, EstimationError> {
        let p = self.coefficient_dim();

        // `η(t) = log H(t)`. With the rows `a1`, `a0` and `d` of the exit, entry and derivative
        // designs, `η1 = a1ᵀβ`, `η0 = a0ᵀβ` and `s = dᵀβ`, each plus its offset, and the event `δ`,
        // a row of weight 1 has
        //   NLL  = exp(η1) − exp(η0) − δ·(η1 + log s)
        //   grad = exp(η1)·a1 − exp(η0)·a0 − δ·(a1 + d/s)
        //   Hess = exp(η1)·a1·a1ᵀ − exp(η0)·a0·a0ᵀ + δ·d·dᵀ/s²
        // and the penalties are added after the rows. Monotonicity comes from linear constraints on
        // the derivative design, so the penalty stays on the spline's own coefficients and `β = 0` is
        // no deviation from the offset.
        let (nll, nll_magnitude, eta_exit, rows) = self.rows_at(beta)?;

        // At large smoothing penalties the event-Jacobian score nearly cancels
        // the interval score. Compensated row accumulation keeps the final KKT
        // residual accurate enough for the outer LAML envelope check.
        let mut grad = Array1::<f64>::zeros(p);
        let mut grad_comp = Array1::<f64>::zeros(p);
        // The score is the difference of two sums that each keep the data's
        // magnitude at the optimum: the cumulative-hazard (risk-set) term
        // `X_exitᵀw_exit − X_entryᵀw_entry` and the event term
        // `X_exitᵀw_event + X_derivᵀ(w_event/η′)`. Their norms, not the
        // cancelled score's, are the certificate's natural scale (gam#3451).
        let mut interval_score = Array1::<f64>::zeros(p);
        let mut event_score = Array1::<f64>::zeros(p);
        let mut row_exit = vec![0.0_f64; p];
        let mut row_entry = vec![0.0_f64; p];
        let mut row_derivative = vec![0.0_f64; p];
        for (i, row) in rows.iter().enumerate() {
            if *row == HazardRow::default() {
                continue;
            }
            let per_slope = -row.slope_score();
            self.fill_exit_row(i, &mut row_exit);
            self.fill_entry_row(i, &mut row_entry);
            self.fill_derivative_row(i, &mut row_derivative);
            for j in 0..p {
                let interval_part = row.exit * row_exit[j] - row.entry * row_entry[j];
                let event_part = row.event * row_exit[j] + per_slope * row_derivative[j];
                interval_score[j] += interval_part;
                event_score[j] += event_part;
                let contribution = interval_part - event_part;
                let t = grad[j] + contribution;
                if grad[j].abs() >= contribution.abs() {
                    grad_comp[j] += (grad[j] - t) + contribution;
                } else {
                    grad_comp[j] += (contribution - t) + grad[j];
                }
                grad[j] = t;
            }
        }
        grad += &grad_comp;

        let mut h = self.loss(rows).hessian().map_err(EstimationError::InvalidInput)?;

        // The score's operands, for the scale-invariant convergence
        // certificate (||interval||_2 + ||event||_2 + ||S*beta||_2).
        let score_operand_norm = array1_l2_norm(&interval_score) + array1_l2_norm(&event_score);

        let (penalty_energy, penaltygrad) = self.penalty_energy_and_gradient(beta);
        // `WorkingState::penalty_term` is the full `βᵀSβ`, twice the energy: the solver's
        // objective is `½(deviance + penalty_term)`, and it must be the one whose gradient
        // is below (#2301).
        let penalty_quadratic_form = 2.0 * penalty_energy;
        let penaltygrad_norm = array1_l2_norm(&penaltygrad);

        let mut totalgrad = grad;
        totalgrad += &penaltygrad;

        self.penalties.addhessian_inplace(&mut h);
        if let Some(stiffness) = self.rise_stiffness {
            let time = ..self.structural_time_columns;
            h.slice_mut(ndarray::s![time, time]).mapv_inplace(|value| value + stiffness);
        }
        // No coefficient ridge is fused into this objective. Indefinite or
        // rank-deficient curvature along the Newton path is the SOLVER's
        // problem: the working-model driver applies Levenberg–Marquardt
        // damping (H + λD²)δ = −g that vanishes at convergence, so the
        // converged estimator is a stationary point of the exact penalized
        // likelihood and is invariant under coefficient rescaling.
        let log_likelihood = -nll;
        let deviance = 2.0 * nll;

        Ok(WorkingState {
            eta: LinearPredictor::new(eta_exit),
            gradient: totalgrad,
            hessian: gam_linalg::matrix::SymmetricMatrix::Dense(h),
            log_likelihood,
            deviance,
            deviance_magnitude: 2.0 * nll_magnitude,
            penalty_term: penalty_quadratic_form,
            firth: gam_solve::pirls::FirthDiagnostics::Inactive,
            hessian_curvature: gam_solve::pirls::HessianCurvatureKind::Observed,
            gradient_natural_scale: score_operand_norm + penaltygrad_norm,
        })
    }

    /// The derivative of the unpenalized NLL Hessian in β: `D_β H[u]` along one
    /// direction, `D²_β H[u, v]` along two (#2912).
    pub(crate) fn hessian_drift(
        &self,
        beta: &Array1<f64>,
        u: &Array1<f64>,
        v: Option<&Array1<f64>>,
    ) -> Result<Array2<f64>, EstimationError> {
        let (.., rows) = self.rows_at(beta)?;
        let along: Vec<&Array1<f64>> = std::iter::once(u).chain(v).collect();
        let drift = self.loss(rows).drift(&along).map_err(EstimationError::InvalidInput)?;
        Ok(drift.to_dense())
    }

    /// Per-observation gradients of the unpenalized survival NLL in each additive offset channel, at
    /// the given β. With `η = log H(t)`, `η1 = a1ᵀβ + o_X`, `η0 = a0ᵀβ + o_E` and `s = dᵀβ + o_D`,
    ///
    /// ```text
    ///   NLL       = w·[exp(η1) − 1{has_entry}·exp(η0) − δ·(η1 + log s)]
    ///   ∂NLL/∂o_X = w·(exp(η1) − δ)
    ///   ∂NLL/∂o_E = −w·exp(η0)·1{has_entry}
    ///   ∂NLL/∂o_D = −w·δ/s
    /// ```
    ///
    /// At the converged β* these chain to a baseline's θ without a back-solve: β* is stationary for
    /// the penalized objective and the penalty does not depend on θ, so
    /// `d[½·(deviance + β*ᵀS_λβ*)]/dθ = Σ_i Σ_c r_c·∂o_c/∂θ` (see `baseline_offset_theta_partials`).
    ///
    /// Rows without a positive weight are zero, and so is `∂NLL/∂o_D` in rows without an event.
    pub fn offset_channel_residuals(
        &self,
        beta: &Array1<f64>,
    ) -> Result<OffsetChannelResiduals, EstimationError> {
        Ok(self.offset_channel_derivatives(beta)?.0)
    }

    /// First AND second derivatives of the unpenalized NLL in the additive
    /// offset channels at `beta`: the residuals of
    /// [`Self::offset_channel_residuals`] and, per row, the channel Hessian in
    /// `(entry, exit, derivative)` order.
    ///
    /// The row's NLL `w·[e^{η_X} − 1{entry}·e^{η_E} − δ·(η_X + ln s)]` is a sum
    /// of one function per channel, so its channel Hessian is diagonal:
    /// `∂²/∂o_E² = −w·e^{η_E}·1{entry}`, `∂²/∂o_X² = w·e^{η_X}` (the event
    /// term is linear in `η_X`), and `∂²/∂o_D² = w·δ·(slope/s)²` for the
    /// structural clamp's slope, which is 0 on the floored branch where
    /// `ln s` is locally constant. These are the weights `update_state`
    /// forms the score and the β-Hessian from, read in the offset coordinates.
    pub fn offset_channel_derivatives(
        &self,
        beta: &Array1<f64>,
    ) -> Result<(OffsetChannelResiduals, OffsetChannelCurvatures), EstimationError> {
        let (.., rows) = self.rows_at(beta)?;
        let scores: Vec<[f64; 3]> = rows
            .iter()
            .map(RowLoss::<3>::gradient)
            .collect::<Result<_, _>>()
            .map_err(EstimationError::InvalidInput)?;
        let score = |primary: usize| scores.iter().map(|score| score[primary]).collect();
        let curvatures = rows.iter().map(|row| {
            let [[exit, ..], [_, entry, _], [.., slope]] = row.curvature(&[])?;
            Ok::<_, String>([[entry, 0.0, 0.0], [0.0, exit, 0.0], [0.0, 0.0, slope]])
        });
        Ok((
            OffsetChannelResiduals {
                exit: score(EXIT),
                entry: score(ENTRY),
                derivative: score(SLOPE),
                right: Array1::zeros(rows.len()),
            },
            OffsetChannelCurvatures {
                rows: curvatures.collect::<Result<_, _>>().map_err(EstimationError::InvalidInput)?,
            },
        ))
    }

    /// The exact θ-Hessian of the PROFILE criterion
    /// `V(θ) = NLL(β̂(θ); o(θ)) + ½·β̂ᵀSβ̂` at its certified inner optimum
    /// `beta`, for offsets `o(θ)` whose per-age θ-jets `offset_jets(age)`
    /// returns as `(first, second)`: `first[k] = (∂o_η/∂θ_k, ∂o_D/∂θ_k)` and
    /// `second[k][l]` the same pair for `∂²/∂θ_k∂θ_l`. The η pair is read at the
    /// exit age for the exit channel and at the entry age for the entry channel;
    /// the derivative channel reads the exit age's `o_D` pair (#3201).
    ///
    /// `β̂` moves with θ, so the second derivative is not the explicit partial:
    ///
    /// ```text
    ///   d²V/dθ_k dθ_l = V_θθ[k,l] − G_Fᵀ[k,:] · H_FF⁻¹ · G_F[:,l]
    ///   V_θθ[k,l]     = Σ_i Σ_c r_c·∂²o_c/∂θ_k∂θ_l + C_c·∂o_c/∂θ_k·∂o_c/∂θ_l
    ///   G[:,k]        = Σ_i Σ_c x_c·C_c·∂o_c/∂θ_k
    /// ```
    ///
    /// with `r_c`, `C_c` the channel residuals and (diagonal) curvatures of
    /// [`Self::offset_channel_derivatives`], `x_c` the channel's design row (each
    /// offset adds to its channel's predictor, so `∂²NLL/∂β∂o_c = x_c·C_c`), and
    /// `H` the penalized β-Hessian `update_state` returns. A coefficient whose
    /// lower bound binds (the rule PIRLS certifies its face by,
    /// [`gam_solve::pirls::lower_bound_binds`]) stays on the bound as θ moves,
    /// so the response `dβ̂/dθ = −H_FF⁻¹G_F` lives on the free set `F` alone.
    pub fn baseline_profile_theta_hessian<F>(
        &self,
        beta: &Array1<f64>,
        lower_bounds: Option<&Array1<f64>>,
        offset_jets: F,
    ) -> Result<Array2<f64>, EstimationError>
    where
        F: Fn(f64) -> Result<(Vec<(f64, f64)>, Vec<Vec<(f64, f64)>>), String>,
    {
        use gam_linalg::faer_ndarray::FaerCholesky;
        let p = self.coefficient_dim();
        let n = self.nrows();
        let state = self.update_state(beta)?;
        let (residuals, curvatures) = self.offset_channel_derivatives(beta)?;
        let jets = |age: f64| offset_jets(age).map_err(EstimationError::InvalidInput);
        let mut dim: Option<usize> = None;
        let mut explicit = Array2::<f64>::zeros((0, 0));
        let mut cross = Array2::<f64>::zeros((0, 0));
        let mut row = vec![0.0_f64; p];
        for i in 0..n {
            if self.sampleweight[i] <= 0.0 {
                continue;
            }
            let exit = jets(self.age_exit[i])?;
            let entry = if self.entry_at_origin[i] {
                None
            } else {
                Some(jets(self.age_entry[i])?)
            };
            let k_dim = exit.0.len();
            match dim {
                None => {
                    dim = Some(k_dim);
                    explicit = Array2::zeros((k_dim, k_dim));
                    cross = Array2::zeros((p, k_dim));
                }
                Some(expected) if expected != k_dim => crate::bail_invalid_estim!(
                    "survival baseline θ-jet dimension drifted ({k_dim} != {expected}) at row {i}"
                ),
                Some(_) => {}
            }
            // (residual, curvature, first partials, second partials, design row filler)
            let pick = |pair: &(f64, f64), derivative: bool| if derivative { pair.1 } else { pair.0 };
            let mut channels: Vec<(f64, f64, &(Vec<(f64, f64)>, Vec<Vec<(f64, f64)>>), bool, usize)> =
                vec![
                    (residuals.exit[i], curvatures.rows[i][1][1], &exit, false, 1),
                    (residuals.derivative[i], curvatures.rows[i][2][2], &exit, true, 2),
                ];
            if let Some(entry) = entry.as_ref() {
                channels.push((residuals.entry[i], curvatures.rows[i][0][0], entry, false, 0));
            }
            for (residual, curvature, (first, second), derivative, channel) in channels {
                if residual == 0.0 && curvature == 0.0 {
                    continue;
                }
                for k in 0..k_dim {
                    let a_k = pick(&first[k], derivative);
                    for l in 0..k_dim {
                        explicit[[k, l]] += residual * pick(&second[k][l], derivative)
                            + curvature * a_k * pick(&first[l], derivative);
                    }
                }
                if curvature == 0.0 {
                    continue;
                }
                match channel {
                    0 => self.fill_entry_row(i, &mut row),
                    1 => self.fill_exit_row(i, &mut row),
                    _ => self.fill_derivative_row(i, &mut row),
                }
                for k in 0..k_dim {
                    let weight = curvature * pick(&first[k], derivative);
                    for (j, &x) in row.iter().enumerate() {
                        cross[[j, k]] += x * weight;
                    }
                }
            }
        }
        let Some(k_dim) = dim else {
            crate::bail_invalid_estim!(
                "survival baseline θ-Hessian has no positively weighted row to read its dimension from"
            );
        };
        let free: Vec<usize> = (0..p)
            .filter(|&j| {
                !lower_bounds.is_some_and(|lb| {
                    gam_solve::pirls::lower_bound_binds(state.gradient[j], beta[j], lb[j])
                })
            })
            .collect();
        let hessian = state.hessian.to_dense();
        let mut hessian_free = Array2::<f64>::zeros((free.len(), free.len()));
        let mut cross_free = Array2::<f64>::zeros((free.len(), k_dim));
        for (a, &ja) in free.iter().enumerate() {
            for (b, &jb) in free.iter().enumerate() {
                hessian_free[[a, b]] = hessian[[ja, jb]];
            }
            cross_free.row_mut(a).assign(&cross.row(ja));
        }
        let mut profile = explicit;
        if !free.is_empty() {
            // A certified inner minimum has a positive-definite Hessian on its
            // free face; one that is not has no local response `dβ̂/dθ`.
            let factor = hessian_free.cholesky(faer::Side::Lower).map_err(|error| {
                EstimationError::InvalidInput(format!(
                    "survival baseline θ-Hessian: the penalized Hessian on the free face is not positive definite at the inner optimum ({error:?}), so β̂ has no θ-response"
                ))
            })?;
            let response = factor.solve_mat(&cross_free);
            profile -= &cross_free.t().dot(&response);
        }
        let symmetric = (&profile + &profile.t()) * 0.5;
        if symmetric.iter().any(|value| !value.is_finite()) {
            crate::bail_invalid_estim!("survival baseline θ-Hessian is non-finite");
        }
        Ok(symmetric)
    }

    /// Refuses `beta` unless it is a mode of the penalized likelihood on the
    /// monotonicity face, to the digits the arithmetic has.
    ///
    /// The Laplace envelope is defined at the inner mode alone. A one-step Newton
    /// correction for the residual is no substitute: the likelihood's Hessian moves
    /// with β, so the correction's own ρ-derivative needs higher orders than the
    /// provider has, and value and gradient would be of different functions (#2491).
    ///
    /// The test accepts what the inner solver certifies, by the solver's own rules:
    /// a stricter one would refuse, fatally, a mode the solver was right to return.
    /// - The projected gradient is small against its natural scale.
    /// - It is inside its own rounding band (#2668, #2812).
    /// - The exact Newton decrement `gᵀH⁻¹g` on the face is inside the objective's
    ///   rounding band. At a large λ the Hessian is stiff, and a residual the
    ///   objective cannot act on stays above every gradient band (#2705). The
    ///   decrement is also what the envelope depends on: the value's error is
    ///   `½·gᵀH⁻¹g`, and the error `gᵀH⁻¹(λ_k S_k β)` of a ρ-gradient is at most
    ///   `√(gᵀH⁻¹g)·√((λ_k S_k β)ᵀH⁻¹(λ_k S_k β))`, by Cauchy–Schwarz.
    fn certify_inner_mode(
        &self,
        beta: &Array1<f64>,
        state: &WorkingState,
        active_penalty_blocks: &[&PenaltyBlock],
        monotonicity: Option<&LinearInequalityConstraints>,
    ) -> Result<(), EstimationError> {
        // A binding constraint contributes `Aᵀλ` to the gradient, which is no residual.
        let projected_norm = match monotonicity {
            Some(constraints) => array1_l2_norm(
                &projected_linear_constraint_stationarity_vector(
                    &state.gradient,
                    beta,
                    &ConstraintSet::Dense(constraints.clone()),
                )
                .ok_or_else(|| {
                    EstimationError::InvalidInput(
                        "survival LAML could not project the monotonicity KKT residual".to_string(),
                    )
                })?,
            ),
            None => array1_l2_norm(&state.gradient),
        };
        let rounding_band = Self::residual_rounding_band(beta, state, active_penalty_blocks);
        let decrement = gam_solve::pirls::exact_newton_decrement_evidence(
            state,
            beta,
            monotonicity,
            PirlsWorkingModel::penalized_deviance_scale(self)?,
        );
        if projected_norm.is_finite()
            && (state.certifies_kkt(projected_norm, SURVIVAL_LAML_STATIONARITY_RELATIVE_TOL)
                || projected_norm <= rounding_band
                || decrement.certifies())
        {
            return Ok(());
        }
        let decrement_note = match decrement.decrement_sq {
            Some(decrement_sq) => format!("{decrement_sq:.3e}"),
            None => "unavailable (the face curvature did not factorize)".to_string(),
        };
        Err(EstimationError::TrialPointRefused {
            reason: format!(
                "survival LAML requires a stationary inner mode: projected KKT residual \
                 {projected_norm:.3e} (relative {:.3e}) is not certified by the inner \
                 solver's convergence test at tolerance \
                 {SURVIVAL_LAML_STATIONARITY_RELATIVE_TOL:.3e}, sits above the \
                 residual's own rounding band {rounding_band:.3e}, and its exact \
                 Newton decrement gᵀH⁻¹g = {decrement_note} is above the objective's \
                 rounding threshold {:.3e}; a one-step residual surrogate is not a \
                 differentiable substitute for the Laplace mode",
                state.relative_gradient_norm(projected_norm),
                decrement.threshold,
            ),
        })
    }

    /// The rounding band of the penalized gradient at a mode: the penalty gradient
    /// `Σ_k λ_k S_k β_k`, which there equals the data score, accumulated over the
    /// rows, and each block's `|λ_k S_k|·|β_k|` over its `p_k + 1` products.
    fn residual_rounding_band(
        beta: &Array1<f64>,
        state: &WorkingState,
        active_penalty_blocks: &[&PenaltyBlock],
    ) -> f64 {
        let mut penalty_gradient_inf = 0.0_f64;
        let mut penalty_band = 0.0_f64;
        for block in active_penalty_blocks {
            let p_k = block.range.len();
            if p_k == 0 || block.matrix.nrows() != p_k || block.matrix.ncols() != p_k {
                continue;
            }
            let growth = gam_linalg::roundoff::accumulation_growth(p_k + 1);
            for j in 0..p_k {
                let mut signed = 0.0_f64;
                let mut magnitude = 0.0_f64;
                for l in 0..p_k {
                    let product = block.lambda * block.matrix[[j, l]] * beta[block.range.start + l];
                    signed += product;
                    magnitude += product.abs();
                }
                penalty_gradient_inf = penalty_gradient_inf.max(signed.abs());
                penalty_band = penalty_band.max(growth * magnitude);
            }
        }
        gam_linalg::roundoff::accumulation_growth(state.eta.len().max(1)) * penalty_gradient_inf
            + penalty_band
    }

    /// The survival LAML objective at `rho` and its inner mode `beta`, from the
    /// unified REML/LAML evaluator: `(cost, ∂cost/∂ρ, ∂²cost/∂ρ², resolution)`.
    /// The resolution is the criterion's round-off band, machine precision times the
    /// sum of the magnitudes of its additive terms (#2812). The ρ-Hessian is there
    /// when `mode` requests it.
    ///
    /// A model with its total rise held (#4593) is priced on the monotonicity
    /// cone, by the constrained Laplace term (#2765): along the line of rises the
    /// shares of the time coefficients come to their bounds and leave them, and a
    /// bound may hold a direction of negative curvature.
    pub(crate) fn unified_lamlobjective_and_rhogradient(
        &self,
        beta: &Array1<f64>,
        state: &WorkingState,
        rho: &Array1<f64>,
        mode: gam_problem::EvalMode,
    ) -> Result<(f64, Array1<f64>, Option<Array2<f64>>, f64), EstimationError> {
        use gam_problem::PseudoLogdetMode;
        use gam_solve::estimate::reml::assembly::InnerAssembly;
        use gam_solve::estimate::reml::penalty_logdet::PenaltyPseudologdet;
        use gam_solve::estimate::reml::reml_outer_engine::{
            ConeNormalizerInput, DenseSpectralOperator, DispersionHandling, HessianFactorization,
            InnerSolution,
        };
        use gam_terms::construction::{
            PenaltyFrame, canonicalize_penalty_specs, stable_reparameterization,
        };
        use gam_terms::penalty_spec::PenaltySpec;

        let p = beta.len();
        let active_penalty_blocks: Vec<&PenaltyBlock> = self
            .penalties
            .blocks
            .iter()
            .filter(|b| b.lambda > 0.0)
            .collect();
        if rho.len() != active_penalty_blocks.len() {
            crate::bail_invalid_estim!(
                "survival LAML rho dimension {} does not match active penalty block count {}",
                rho.len(),
                active_penalty_blocks.len()
            );
        }
        let k_count = active_penalty_blocks.len();

        // Before any factorization: a point off the mode may be indefinite too, and that
        // refusal would hide this one.
        let monotonicity_constraints = self.monotonicity_linear_constraints();
        self.certify_inner_mode(
            beta,
            state,
            &active_penalty_blocks,
            monotonicity_constraints.as_ref(),
        )?;

        // In the order of the active blocks, which is that of ρ, as everything below.
        let lambdas: Vec<f64> = rho.iter().map(|&r| r.exp()).collect();

        let h_dense = state.hessian.to_dense();

        // Wood's (2011) stable reparameterization, an orthogonal `Q_s` from the same
        // penalties (#2331). Only a block of numerical rank zero is dropped from it; the
        // penalty coordinates would then no longer line up with ρ, which is refused below.
        let penalty_specs: Vec<PenaltySpec> = active_penalty_blocks
            .iter()
            .map(|b| PenaltySpec::Block {
                local: b.matrix.clone(),
                col_range: b.range.clone(),
                structure_hint: None,
            })
            .collect();
        let nullspace_dims: Vec<usize> = active_penalty_blocks
            .iter()
            .map(|b| b.nullspace_dim)
            .collect();
        let canonical_penalties = canonicalize_penalty_specs(
            &penalty_specs,
            &nullspace_dims,
            p,
            "survival LAML seam-A reparameterization",
        )
        .map_err(|e| EstimationError::InvalidInput(e.to_string()))?;
        if canonical_penalties.len() != k_count {
            return Err(EstimationError::InvalidInput(format!(
                "survival LAML reparameterization dropped {} of {} active (λ>0) penalty \
                 block(s) as numerically rank-0; cannot align transformed penalty \
                 coordinates with ρ",
                k_count - canonical_penalties.len(),
                k_count
            )));
        }
        let reparam = stable_reparameterization(
            &canonical_penalties,
            &lambdas,
            p,
            None,
            PenaltyFrame::Transformed,
        )
        .map_err(|e| EstimationError::InvalidInput(e.to_string()))?;

        // The inner solution in the frame of `Q_s`. That is orthogonal, so no determinant and no
        // trace changes, and that of the penalties is taken where they are.
        let qs = &reparam.qs;
        let turned_hessian = qs.t().dot(&h_dense).dot(qs);
        let turned_beta = qs.t().dot(beta);
        // `log|Σ_k λ_k S_k|₊` is of the blocks together, because their coefficients may overlap
        // (#2331).
        let penalty_logdet = PenaltyPseudologdet::from_penalties(&canonical_penalties, &lambdas, p)
            .map_err(EstimationError::InvalidInput)?
            .log_strength_derivatives(&canonical_penalties, &lambdas);

        // The mode moves only along the monotonicity face as ρ changes, so the gradient
        // differentiates along the same face, or it is not the derivative of the value where
        // a time coefficient binds. The binding rows are those with a positive multiplier, as
        // in the inner solver's certificate, in the frame of `Q_s`.
        let active_constraints = match monotonicity_constraints.as_ref() {
            Some(inequalities) => {
                let rows = gam_solve::active_set::binding_constraint_rows(
                    beta,
                    &state.gradient,
                    inequalities,
                )
                .ok_or_else(|| EstimationError::TrialPointRefused {
                    reason: "survival LAML could not resolve the multipliers of its binding \
                             monotonicity face at this rho"
                        .to_string(),
                })?;
                (rows.nrows() > 0).then(|| {
                    std::sync::Arc::new(gam_solve::model_types::ActiveLinearConstraintBlock {
                        a: rows.dot(qs),
                        sources: None,
                    })
                })
            }
            None => None,
        };

        let cone_normalizer = monotonicity_constraints
            .as_ref()
            .filter(|_| self.rise_stiffness.is_some())
            .map(|inequalities| {
                // A coefficient on its bound has no slack in its own coordinates. In the frame of
                // `Q_s` it has the rounding of `Q_s` for one, which the term would take for a row
                // off its bound, whose multiplier it does not read. So the bounds are set there to
                // the slack the mode has here.
                let rows = inequalities.a.dot(qs);
                let slack = inequalities.a.dot(beta) - &inequalities.b;
                let bounds = rows.dot(&turned_beta) - slack;
                std::sync::Arc::new(ConeNormalizerInput {
                    rows,
                    bounds,
                    gradient: qs.t().dot(&state.gradient),
                    constraint_motion: None,
                    profiled_scale: None,
                })
            });
        // The constrained term certifies the curvature on the cone itself, and `H′` is then
        // only the system the mode moves by along the binding face.
        let hessian_logdet_mode = if cone_normalizer.is_some() && active_constraints.is_some() {
            PseudoLogdetMode::Smooth
        } else {
            PseudoLogdetMode::PositiveDefinite
        };

        // Late entry can make the Hessian indefinite at a trial ρ. That is no Laplace mode and is
        // refused, never priced on its positive part (#2491). It is a property of this ρ, not
        // of the problem: another λ adds curvature. So the search is told to step away, where
        // `InvalidInput` would end the fit (#2531).
        let hop = DenseSpectralOperator::from_symmetric_with_mode(
            &turned_hessian,
            hessian_logdet_mode,
        )
        .map_err(|reason| EstimationError::TrialPointRefused {
            reason: format!(
                "survival LAML requires a positive-definite inner Hessian at this rho: {reason}"
            ),
        })?
        // A large smoothing strength grades H' by orders of magnitude; the
        // eigensolver's normwise error then moves `log|H'|` by up to 1e-7 at a
        // fixed mode, which the LLT's componentwise error does not (#1561).
        .with_cholesky_logdet(&turned_hessian);
        let logdet_forward_error = hop.logdet_forward_error();

        let penalty_coords = reparam
            .canonical_transformed
            .iter()
            .map(|cp| cp.to_penalty_coordinate())
            .collect::<Vec<_>>();

        let solution = InnerSolution {
            deriv_provider: std::sync::Arc::new(SurvivalDerivProvider {
                model: self.clone(),
                beta: beta.clone(),
                frame: qs.clone(),
            }),
            active_constraints,
            // The mode is certified above, so the envelope has no residual term. The determinant is
            // priced on the operator the inner solve converged against (#2612).
            ..InnerSolution::new(
                state.log_likelihood,
                // The full `βᵀSβ` in both contracts, and the same in either frame (#2301).
                state.penalty_term,
                turned_beta,
                self.nrows(),
                std::sync::Arc::new(hop),
                penalty_coords,
                penalty_logdet,
                DispersionHandling::Fixed {
                    phi: 1.0,
                    include_logdet_h: true,
                    include_logdet_s: true,
                },
            )
        };
        let mut result = InnerAssembly { solution, cone: cone_normalizer }
        .evaluate(
            rho.as_slice().expect("rho must be contiguous"),
            mode,
            None,
        )
        .map_err(|error| match error {
            // gam#2765: an inner mode at a fold refuses this trial point by its typed verdict.
            gam_solve::estimate::reml::reml_outer_engine::RemlLamlError::InnerModeFold(fold) => {
                EstimationError::TrialPointRefused {
                    reason: format!("the {mode:?} survival evaluation refused this trial point: {fold}"),
                }
            }
            gam_solve::estimate::reml::reml_outer_engine::RemlLamlError::ConeNormalizer(refusal) => {
                EstimationError::TrialPointRefused {
                    reason: format!("the {mode:?} survival evaluation refused this trial point: {refusal}"),
                }
            }
            gam_solve::estimate::reml::reml_outer_engine::RemlLamlError::Failed(reason) => {
                EstimationError::InvalidInput(reason)
            }
        })?;

        let gradient = result
            .gradient_for_mode(mode, rho.len())
            .map_err(|reason| EstimationError::TrialPointRefused { reason })?;
        // The value's resolution: the rounding of the summed components, plus
        // the forward error of the `½·log|H'|` term the operator certifies.
        let resolution = f64::EPSILON
            * (1.0
                + result.criterion_components.fixed_beta.abs()
                + result.criterion_components.logdet_h.abs()
                + result.criterion_components.logdet_s.abs()
                + result.criterion_components.kkt.abs())
            + 0.5 * logdet_forward_error.unwrap_or(f64::INFINITY);
        Ok((result.cost, gradient, result.hessian, resolution))
    }
}

/// [`WorkingModelSurvival::hessian_drift`] at the inner mode, for the unified
/// REML/LAML evaluator.
struct SurvivalDerivProvider {
    model: WorkingModelSurvival,
    beta: Array1<f64>,
    /// The orthogonal `Q` of the frame the evaluator works in: `D_βH′[v′] = Qᵀ D_βH[Qv′] Q`.
    frame: Array2<f64>,
}

impl SurvivalDerivProvider {
    /// Every matrix as a drift in the frame of the evaluator, or the first refusal.
    fn in_frame(
        &self,
        matrices: impl Iterator<Item = Result<Array2<f64>, EstimationError>>,
    ) -> Result<Vec<Option<gam_problem::DriftDerivResult>>, String> {
        let turned = |matrix: Array2<f64>| {
            let matrix = self.frame.t().dot(&matrix).dot(&self.frame);
            Some(gam_problem::DriftDerivResult::Dense(matrix))
        };
        matrices
            .map(|matrix| matrix.map(turned))
            .collect::<Result<_, _>>()
            .map_err(|error| error.to_string())
    }
}

impl gam_solve::estimate::reml::reml_outer_engine::HessianDerivativeProvider
    for SurvivalDerivProvider
{
    fn has_corrections(&self) -> bool {
        true
    }

    fn first(
        &self,
        responses: &[Array1<f64>],
    ) -> Result<Vec<Option<gam_problem::DriftDerivResult>>, String> {
        let drift = |response: &Array1<f64>| {
            self.model.hessian_drift(&self.beta, &-self.frame.dot(response), None)
        };
        self.in_frame(responses.iter().map(drift))
    }

    /// `D_βH[u_kl]` plus `D²_βH[−v_l, −v_k] = D²_βH[v_k, v_l]`, the same two terms the joint
    /// custom-family providers assemble (#2912).
    fn second(
        &self,
        pairs: &[gam_solve::estimate::reml::reml_outer_engine::PairResponse],
    ) -> Result<Vec<Option<gam_problem::DriftDerivResult>>, String> {
        self.in_frame(pairs.iter().map(|(v_k, v_l, u_kl)| {
            let [v_k, v_l, u_kl] = [v_k, v_l, u_kl].map(|response| self.frame.dot(response));
            let along_both = self.model.hessian_drift(&self.beta, &v_k, Some(&v_l))?;
            Ok(self.model.hessian_drift(&self.beta, &u_kl, None)? + &along_both)
        }))
    }
}

#[derive(Debug, Clone)]
pub struct CompetingRisksCifResult {
    /// Cumulative incidence per endpoint. `cif[ep][[row, time_idx]]` is the
    /// probability that cause `ep` occurred by `times[time_idx]` for sample `row`.
    /// Stored one matrix per endpoint so it is ergonomic to index per-cause and
    /// natural to construct from the per-endpoint cumulative-hazard inputs.
    pub cif: Vec<Array2<f64>>,
    pub overall_survival: Array2<f64>,
}

/// Below this many subjects the competing-risks CIF is assembled serially: a row is little work, so
/// a small panel would pay more for the fan-out than it gains (#1082).
///
/// Work bound (#2469): result-invariant. Both sides run `assemble_row` for every subject and collect
/// the rows in index order. When several subjects fail, which one's error comes back can differ.
const COMPETING_RISKS_CIF_PARALLEL_ROW_MIN: usize = 256;

/// Aalen-Johansen CIF assembly from per-endpoint cumulative hazards.
///
/// Every value must be `>= 0` and every endpoint's cumulative hazard nondecreasing along each row,
/// or the assembly is refused with [`SurvivalError::NonMonotoneCumulativeHazard`]. Plateaus (equal
/// consecutive values) are accepted.
pub fn assemble_competing_risks_cif_from_endpoints(
    times: ArrayView1<'_, f64>,
    cumulative_hazards: &[Array2<f64>],
) -> Result<CompetingRisksCifResult, SurvivalError> {
    let n_endpoints = cumulative_hazards.len();
    if n_endpoints == 0 {
        return Err(SurvivalError::InvalidInput {
            reason: "a cumulative incidence needs at least one endpoint".to_string(),
        });
    }
    let (n_rows, n_times) = cumulative_hazards[0].dim();
    if n_rows == 0 || n_times == 0 || times.len() != n_times {
        return Err(SurvivalError::DimensionMismatch);
    }
    if times.iter().any(|time| !time.is_finite() || *time < 0.0) {
        return Err(SurvivalError::InvalidTimeGrid);
    }
    if times
        .iter()
        .zip(times.iter().skip(1))
        .any(|(previous, current)| current <= previous)
    {
        return Err(SurvivalError::InvalidTimeGrid);
    }
    for endpoint_hazard in cumulative_hazards {
        if endpoint_hazard.dim() != (n_rows, n_times) {
            return Err(SurvivalError::InvalidInput {
                reason: "every endpoint must have the same rows and times".to_string(),
            });
        }
        if endpoint_hazard.iter().any(|value| !value.is_finite()) {
            return Err(SurvivalError::NonFiniteInput);
        }
    }

    let mut cif: Vec<Array2<f64>> = (0..n_endpoints)
        .map(|_| Array2::<f64>::zeros((n_rows, n_times)))
        .collect();
    let mut overall_survival = Array2::<f64>::zeros((n_rows, n_times));

    // A row's CIF is a prefix sum along time, so the time loop stays serial and in order. The rows
    // share no state: they may run in parallel, are written back in row order, and the result is the
    // same bit for bit.
    //
    // `cif_flat` is endpoint-major: `cif_flat[endpoint * n_times + time_idx]`.
    let assemble_row = |row: usize| -> Result<(Vec<f64>, Vec<f64>), SurvivalError> {
        let mut cif_flat = vec![0.0_f64; n_endpoints * n_times];
        let mut surv_row = vec![0.0_f64; n_times];
        let mut previous_cif = vec![0.0_f64; n_endpoints];
        let mut previous_cumulative = vec![0.0_f64; n_endpoints];
        let mut increments = vec![0.0_f64; n_endpoints];
        let mut previous_total_cumulative = 0.0_f64;
        for time_idx in 0..n_times {
            let mut total_increment = 0.0_f64;
            for endpoint in 0..n_endpoints {
                let current = cumulative_hazards[endpoint][[row, time_idx]];
                let increment = current - previous_cumulative[endpoint];
                if increment < 0.0 {
                    return Err(SurvivalError::NonMonotoneCumulativeHazard);
                }
                increments[endpoint] = increment;
                total_increment += increment;
                previous_cumulative[endpoint] = current;
            }

            let survival_left = (-previous_total_cumulative).exp();
            let interval_failure = -(-total_increment).exp_m1();
            for endpoint in 0..n_endpoints {
                if total_increment > 0.0 {
                    previous_cif[endpoint] +=
                        survival_left * interval_failure * increments[endpoint] / total_increment;
                }
                cif_flat[endpoint * n_times + time_idx] = previous_cif[endpoint].clamp(0.0, 1.0);
            }
            previous_total_cumulative += total_increment;
            // From the total hazard itself: `1 − Σ F_k` is zero once that hazard passes about 37.
            surv_row[time_idx] = (-previous_total_cumulative).exp();
        }
        Ok((cif_flat, surv_row))
    };

    // Nesting guard (`gam_runtime::parallel::at_top_level()`) keeps us from
    // oversubscribing when this routine is itself called from inside a
    // parallel region, and the row-count gate keeps small inputs on the serial path.
    let rows: Vec<(Vec<f64>, Vec<f64>)> = if n_rows >= COMPETING_RISKS_CIF_PARALLEL_ROW_MIN
        && gam_runtime::parallel::at_top_level()
    {
        use rayon::prelude::*;
        gam_runtime::parallel::fan_out(|| {
            (0..n_rows)
                .into_par_iter()
                .map(assemble_row)
                .collect::<Result<_, _>>()
        })?
    } else {
        (0..n_rows).map(assemble_row).collect::<Result<_, _>>()?
    };

    for (row, (cif_flat, surv_row)) in rows.into_iter().enumerate() {
        for endpoint in 0..n_endpoints {
            for time_idx in 0..n_times {
                cif[endpoint][[row, time_idx]] = cif_flat[endpoint * n_times + time_idx];
            }
        }
        for time_idx in 0..n_times {
            overall_survival[[row, time_idx]] = surv_row[time_idx];
        }
    }

    Ok(CompetingRisksCifResult {
        cif,
        overall_survival,
    })
}

impl PirlsWorkingModel for WorkingModelSurvival {
    /// Under left truncation the exact Hessian differs from any positive
    /// definite stepping curvature — the per-row term is
    /// `exp(η_exit)·a₁a₁ᵀ − exp(η_entry)·a₀a₀ᵀ + δ·ddᵀ/s²`, a DIFFERENCE of
    /// positive semidefinite terms — so the exported Laplace curvature must be
    /// certified at β̂ rather than assumed (#2814).
    fn supports_observed_information_curvature(&self) -> bool {
        true
    }

    /// `Observed` is the exact Hessian of the penalized negative log-likelihood, the matrix the LAML
    /// criterion takes `log|H|` of. It is the inner loop's Newton system at every iterate, definite
    /// or not (#3962): the loop takes its direction on the descent curvature of the block it
    /// factorises (`newton_solve::descent_curvature`: the block itself where it is positive definite,
    /// its Gill–Murray modification otherwise).
    ///
    /// The model must not make the full matrix definite itself. A floor on the full space puts
    /// curvature into a face of the active-set step whose true curvature is about zero, and the
    /// projected Newton step then crawls. At the certified mode the loop's export certifies the
    /// inertia of this matrix, and an indefinite one is exported as `InvalidObservedCurvature`.
    fn update(
        &mut self,
        beta: &Coefficients,
        _: gam_solve::pirls::HessianCurvatureKind,
    ) -> Result<WorkingState, EstimationError> {
        self.update_state(beta)
    }
}

#[cfg(test)]
mod tests;
