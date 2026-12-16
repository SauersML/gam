use crate::custom_family::{
    BlockWorkingSet, CustomFamily, FamilyEvaluation, ParameterBlockState,
    projected_linear_constraint_stationarity_vector,
};
use crate::model_types::EstimationError;
use gam_linalg::faer_ndarray::{fast_atv, fast_av, fast_av_into, fast_xt_diag_x, fast_xt_diag_y};
use gam_linalg::matrix::SymmetricMatrix;
use gam_problem::{Coefficients, LinearPredictor};
use gam_row_macros::row_atom;
use gam_solve::pirls::{
    ConstraintSet, LinearInequalityConstraints, WorkingModel as PirlsWorkingModel, WorkingState,
    array1_l2_norm,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayView3, Axis};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SurvivalError {
    #[error("input dimensions are inconsistent")]
    DimensionMismatch,
    #[error("inputs contain non-finite values")]
    NonFiniteInput,
    #[error("survival spec '{0}' is not supported by the one-hazard survival engine")]
    UnsupportedSpec(&'static str),
    #[error("crude risk integration setup is invalid")]
    InvalidIntegrationSetup,
    #[error("survival time grid must be finite, non-negative, and strictly increasing")]
    InvalidTimeGrid,
    #[error("cumulative hazard must be nondecreasing")]
    NonMonotoneCumulativeHazard,
    #[error("instantaneous hazard must stay strictly positive during integration")]
    NonPositiveHazard,
    #[error("{reason}")]
    InvalidInput { reason: String },
    #[error("{reason}")]
    CauseSpecificDimensionMismatch { reason: String },
    #[error("{reason}")]
    NumericalFailure { reason: String },
    #[error("{reason}")]
    EventCodeInvalid { reason: String },
    #[error("cause-specific survival block {block}: {source}")]
    CauseSpecificBlock {
        block: usize,
        #[source]
        source: Box<SurvivalError>,
    },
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
            | Self::UnsupportedSpec(_)
            | Self::InvalidIntegrationSetup
            | Self::InvalidTimeGrid
            | Self::InvalidInput { .. }
            | Self::EventCodeInvalid { .. } => FailureCategory::Input,
            // The cause-specific blocks are assembled by the fit from one
            // validated dataset, so their layouts disagreeing is an internal
            // inconsistency.
            Self::CauseSpecificDimensionMismatch { .. } => FailureCategory::Invariant,
            Self::NonMonotoneCumulativeHazard
            | Self::NonPositiveHazard
            | Self::NumericalFailure { .. } => FailureCategory::Numerical,
            Self::CauseSpecificBlock { source, .. } => source.failure_category(),
        }
    }
}

impl From<crate::block_layout::block_count::BlockCountMismatch> for SurvivalError {
    fn from(err: crate::block_layout::block_count::BlockCountMismatch) -> SurvivalError {
        SurvivalError::CauseSpecificDimensionMismatch {
            reason: err.message(),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum SurvivalSpec {
    #[default]
    Net,
    Crude,
}

#[derive(Debug, Clone)]
pub struct SurvivalEngineInputs<'a> {
    pub age_entry: ArrayView1<'a, f64>,
    pub age_exit: ArrayView1<'a, f64>,
    pub event_target: ArrayView1<'a, u8>,
    pub event_competing: ArrayView1<'a, u8>,
    pub sampleweight: ArrayView1<'a, f64>,
    pub x_entry: ArrayView2<'a, f64>,
    pub x_exit: ArrayView2<'a, f64>,
    pub x_derivative: ArrayView2<'a, f64>,
    /// Optional global monotonicity collocation rows for the full coefficient vector.
    /// Non-structural survival models should pass these explicitly instead of
    /// relying on observed derivative rows.
    pub monotonicity_constraint_rows: Option<ArrayView2<'a, f64>>,
    /// Baseline offsets corresponding to `monotonicity_constraint_rows`.
    pub monotonicity_constraint_offsets: Option<ArrayView1<'a, f64>>,
}

#[derive(Debug, Clone)]
pub(crate) struct SurvivalTimeCovarInputs<'a> {
    pub age_entry: ArrayView1<'a, f64>,
    pub age_exit: ArrayView1<'a, f64>,
    pub event_target: ArrayView1<'a, u8>,
    pub event_competing: ArrayView1<'a, u8>,
    pub sampleweight: ArrayView1<'a, f64>,
    /// The time designs are moved in and the covariate design is shared, so the
    /// working model holds no second row-scaled copy of either.
    pub time_entry: Array2<f64>,
    pub time_exit: Array2<f64>,
    pub time_derivative: Array2<f64>,
    pub covariates: Arc<Array2<f64>>,
    /// Optional global monotonicity collocation rows for the full coefficient vector.
    /// Non-structural survival models should pass these explicitly instead of
    /// relying on observed derivative rows.
    pub monotonicity_constraint_rows: Option<ArrayView2<'a, f64>>,
    /// Baseline offsets corresponding to `monotonicity_constraint_rows`.
    pub monotonicity_constraint_offsets: Option<ArrayView1<'a, f64>>,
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
pub fn covariate_penalty_blocks<'a>(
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
            let b = beta.slice(ndarray::s![block.range.clone()]);
            let g = block.matrix.dot(&b);
            let mut dst = grad.slice_mut(ndarray::s![block.range.clone()]);
            dst += &(block.lambda * g);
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
            value += 0.5 * block.lambda * b.dot(&block.matrix.dot(&b));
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

/// Entry ages at or below this value are treated as left-truncation at the time
/// origin, i.e. "no delayed-entry interval" — the cumulative-hazard term
/// `exp(η_entry)` is dropped because `H(0) = 0`. The Royston-Parmar baseline is
/// `η(t) = log H(t)` with `H(t) → 0` as `t → 0`, so `log H` diverges at the
/// origin; this small positive floor lets a row that genuinely enters at time
/// zero skip the entry contribution instead of evaluating `log H` at a
/// degenerate point. Shared so every entry-detection site stays in lockstep.
///
/// Public so the fit-orchestration layer can classify a dataset as genuinely
/// left-truncated (`entry > threshold`) with the SAME origin convention the
/// likelihood engines use, and pick the left-truncation-robust time anchor
/// accordingly (issue #1790).
pub const ENTRY_AT_ORIGIN_THRESHOLD: f64 = 1e-8;

/// Relative projected-KKT accuracy required before evaluating survival LAML.
///
/// LAML is an envelope at the fitted inner mode. A looser or decrement-only
/// certificate is not sufficient: differentiating the criterion away from the
/// mode requires higher-order residual-response terms that the survival family
/// deliberately does not approximate.
pub(crate) const SURVIVAL_LAML_STATIONARITY_RELATIVE_TOL: f64 = 1.0e-8;

#[derive(Debug, Clone)]
pub struct CauseSpecificRoystonParmarBlock {
    pub age_entry: Array1<f64>,
    pub age_exit: Array1<f64>,
    pub event_target: Array1<u8>,
    pub sampleweight: Array1<f64>,
    /// The three designs are shared: every cause of one fit reads the same
    /// `n × p` allocation instead of holding a copy of its own.
    pub x_entry: Arc<Array2<f64>>,
    pub x_exit: Arc<Array2<f64>>,
    pub x_derivative: Arc<Array2<f64>>,
    pub offset_eta_entry: Array1<f64>,
    pub offset_eta_exit: Array1<f64>,
    pub offset_derivative_exit: Array1<f64>,
    pub derivative_floor: f64,
    /// Number of leading columns that are structural monotone-I-spline time
    /// columns (`0` for a non-structural block, e.g. a parametric Weibull
    /// `log t` baseline). When `> 0`, `block_linear_constraints` emits the
    /// coefficient cone `β_j ≥ 0` for `j in 0..structural_time_columns` in
    /// addition to the per-row derivative guard. Each such column is a monotone
    /// non-decreasing I-spline basis (its M-spline derivative is non-negative
    /// everywhere), so the cone is the exact DOMAIN-WIDE monotonicity
    /// certificate — the per-row guard only pins `q'(t_i) ≥ floor` at the
    /// training rows and leaves tail columns (M-spline support beyond the
    /// largest training exit time, ≈0 at every training row) free to go
    /// negative, producing a non-monotone `q'(t)` at prediction horizons the
    /// Royston-Parmar predictor then refuses. Covariate columns
    /// (`structural_time_columns..p`) are excluded — their coefficients carry
    /// covariate effects and legitimately take any sign; the constant column is
    /// already dropped by the I-spline `keep_cols` at construction, so every
    /// column in `0..structural_time_columns` is a genuine shape column.
    pub structural_time_columns: usize,
}

/// Cause-specific competing-risks survival as a blockwise custom family.
///
/// Each cause is represented by one `ParameterBlockState`, so endpoint-specific
/// coefficients, shared smoothing labels, and user-defined coefficient groups
/// stay on the existing `CustomFamily` / `BlockwiseFitOptions` joint-fit path.
#[derive(Debug, Clone)]
pub struct CauseSpecificRoystonParmarFamily {
    blocks: Vec<CauseSpecificRoystonParmarBlock>,
    /// Each block's inequality system (`time_block_linear_constraint_system`), built
    /// once at construction and charged on the memory governor's ledger for the life
    /// of the family. The feasible-step ratio test borrows it on every trial step, and
    /// the constrained solve's owned copy is taken from it, instead of each call copying
    /// the block's `n × p` derivative design again (#2900 row 10.3).
    constraint_systems:
        Vec<std::sync::Arc<gam_runtime::resource::Governed<LinearInequalityConstraints>>>,
    /// Whether this member's Jeffreys/Firth prior is armed. A fit arms it only
    /// on the unarmed fit's own evidence, through
    /// `fit_custom_family_arming_on_evidence_with_rho_prior` (#979).
    jeffreys_armed: bool,
}

impl CauseSpecificRoystonParmarFamily {
    pub fn new(blocks: Vec<CauseSpecificRoystonParmarBlock>) -> Result<Self, String> {
        if blocks.is_empty() {
            return Err(SurvivalError::InvalidInput {
                reason: "cause-specific survival family requires at least one endpoint".to_string(),
            }
            .into());
        }
        for (idx, block) in blocks.iter().enumerate() {
            validate_cause_specific_block(block).map_err(|err| {
                SurvivalError::CauseSpecificBlock {
                    block: idx + 1,
                    source: Box::new(err),
                }
                .to_string()
            })?;
        }
        let mut constraint_systems = Vec::with_capacity(blocks.len());
        for (idx, block) in blocks.iter().enumerate() {
            let cols = block.x_derivative.ncols();
            let rows = block.x_derivative.nrows() + block.structural_time_columns.min(cols);
            let charge = gam_runtime::resource::MemoryGovernor::global()
                .try_reserve_dense_f64(
                    rows,
                    cols,
                    "cause-specific survival time-block constraint system",
                )
                .map_err(|error| {
                    format!(
                        "cause-specific survival block {}: refusing the {rows}x{cols} constraint \
                         system: {error}",
                        idx + 1
                    )
                })?;
            constraint_systems.push(std::sync::Arc::new(
                charge.bind(time_block_linear_constraint_system(block)),
            ));
        }
        Ok(Self {
            blocks,
            constraint_systems,
            jeffreys_armed: true,
        })
    }

}

fn validate_cause_specific_block(
    block: &CauseSpecificRoystonParmarBlock,
) -> Result<(), SurvivalError> {
    let n = block.event_target.len();
    let p = block.x_exit.ncols();
    if n == 0 || p == 0 {
        bail_invalid_surv!("empty event vector or coefficient block");
    }
    if block.age_entry.len() != n
        || block.age_exit.len() != n
        || block.sampleweight.len() != n
        || block.x_entry.nrows() != n
        || block.x_exit.nrows() != n
        || block.x_derivative.nrows() != n
        || block.x_entry.ncols() != p
        || block.x_derivative.ncols() != p
        || block.offset_eta_entry.len() != n
        || block.offset_eta_exit.len() != n
        || block.offset_derivative_exit.len() != n
    {
        return Err(SurvivalError::CauseSpecificDimensionMismatch {
            reason: "dimension mismatch".to_string(),
        });
    }
    // A cause-specific block's `event_target` is the binary cause-k indicator.
    // The fit projects it per cause as `code == cause_code`, in
    // `fit_cause_specific_survival_transformation_custom`
    // (fit_orchestration/fit.rs). A label > 1 here means the caller passed raw
    // multi-cause codes instead of projecting per cause. That is a valid finite
    // label, not non-finite input, so it gets its own clear error rather than
    // the misleading "non-finite input".
    if let Some(&label) = block.event_target.iter().find(|&&v| v > 1) {
        return Err(SurvivalError::EventCodeInvalid {
            reason: format!(
                "cause-specific block event_target must be the binary cause indicator {{0, 1}}, got multi-cause label {label}; project raw codes per cause first (1 where the code equals the block's cause, 0 otherwise)"
            ),
        });
    }
    if block.age_entry.iter().any(|v| !v.is_finite())
        || block.age_exit.iter().any(|v| !v.is_finite())
        || block
            .sampleweight
            .iter()
            .any(|v| !v.is_finite() || *v < 0.0)
        || block.x_entry.iter().any(|v| !v.is_finite())
        || block.x_exit.iter().any(|v| !v.is_finite())
        || block.x_derivative.iter().any(|v| !v.is_finite())
        || block.offset_eta_entry.iter().any(|v| !v.is_finite())
        || block.offset_eta_exit.iter().any(|v| !v.is_finite())
        || block.offset_derivative_exit.iter().any(|v| !v.is_finite())
        || !block.derivative_floor.is_finite()
        || block.derivative_floor < 0.0
    {
        bail_invalid_surv!("non-finite input");
    }
    Ok(())
}

row_atom! {
    fn cause_specific_row [generic, order2, third, fourth](
        eta_exit,
        eta_entry,
        derivative;
        weight: scale,
        entry_active: bool,
        event: bool
    ) {
        weight
            * (exp(eta_exit)
                - entry_active * exp(eta_entry)
                - event * (eta_exit + ln(derivative)))
    }
}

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
    pub negative_log_likelihood: f64,
    pub nll_score: [f64; 3],
    pub observed_hessian: [[f64; 3]; 3],
}

/// Evaluate the exact order-two row atom shared with survival fitting.
///
/// Inactive entry/event channels are canonicalised before evaluation so their
/// score and curvature are exactly zero and cannot form `0 * overflow` or
/// `0 * log(nonpositive)` intermediates.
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
            negative_log_likelihood: 0.0,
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
    let eta_entry = if input.entry_active {
        if !input.eta_entry.is_finite() {
            return Err(format!(
                "cause-specific saved ALO active entry index must be finite, got {}",
                input.eta_entry
            ));
        }
        input.eta_entry
    } else {
        0.0
    };
    let derivative_exit = if input.event {
        if !input.derivative_exit.is_finite() || input.derivative_exit <= 0.0 {
            return Err(format!(
                "cause-specific saved ALO event derivative must be positive and finite, got {}",
                input.derivative_exit
            ));
        }
        input.derivative_exit
    } else {
        1.0
    };
    let atom = cause_specific_row_order2(
        input.eta_exit,
        eta_entry,
        derivative_exit,
        input.prior_weight,
        input.entry_active,
        input.event,
    );
    let gradient = atom.gradient();
    let observed_hessian =
        std::array::from_fn(|row| std::array::from_fn(|column| atom.hessian_at(row, column)));
    if !atom.value().is_finite()
        || gradient.iter().any(|value| !value.is_finite())
        || observed_hessian
            .iter()
            .flatten()
            .any(|value| !value.is_finite())
    {
        return Err(format!(
            "cause-specific saved ALO row geometry is non-finite: nll={}, score={gradient:?}, hessian={observed_hessian:?}",
            atom.value(),
        ));
    }
    Ok(CauseSpecificSurvivalAloRowGeometry {
        negative_log_likelihood: atom.value(),
        nll_score: gradient,
        observed_hessian,
    })
}

#[derive(Clone, Copy)]
struct CauseSpecificAtomInput {
    primary: [f64; 3],
    weight: f64,
    entry_active: bool,
    event: bool,
}

/// Production [`gam_math::jet_tower::RowProgram`] for one cause-specific
/// Royston-Parmar row.
///
/// The generic evaluator and the live specialized order-2/third/fourth
/// lowerings are all emitted from `cause_specific_row`. Predictor values are
/// ordered as exit index, entry index, and positive spline derivative; entry
/// and event activity remain row constants.
pub struct CauseSpecificRowProgram {
    primary: [f64; 3],
    weight: f64,
    entry_active: bool,
    event: bool,
}

impl CauseSpecificRowProgram {
    /// Construct one canonical predictor-space row program.
    pub fn new(primary: [f64; 3], weight: f64, entry_active: bool, event: bool) -> Self {
        Self {
            primary,
            weight,
            entry_active,
            event,
        }
    }

    fn require_row(row: usize) -> Result<(), String> {
        if row != 0 {
            return Err(format!(
                "CauseSpecificRowProgram holds exactly one row; got row {row}"
            ));
        }
        Ok(())
    }
}

impl gam_math::jet_tower::RowProgram<3> for CauseSpecificRowProgram {
    fn n_rows(&self) -> usize {
        1
    }

    fn primaries(&self, row: usize) -> Result<[f64; 3], String> {
        Self::require_row(row)?;
        Ok(self.primary)
    }

    fn eval<S: gam_math::jet_scalar::JetScalar<3>>(
        &self,
        row: usize,
        p: &[S; 3],
    ) -> Result<S, String> {
        Self::require_row(row)?;
        Ok(cause_specific_row(
            &p[0],
            &p[1],
            &p[2],
            self.weight,
            self.entry_active,
            self.event,
        ))
    }
}

/// Validate one live row and canonicalise inactive entry/event primaries to
/// finite neutral values. The symbolic atom still receives the activity flags,
/// so every derivative of an inactive term is exactly zero without evaluating
/// `0 * exp(overflow)` or `0 * ln(nonpositive)`.
fn cause_specific_atom_input(
    block: &CauseSpecificRoystonParmarBlock,
    row: usize,
    eta_entry: f64,
    eta_exit: f64,
    derivative: f64,
) -> Result<Option<CauseSpecificAtomInput>, SurvivalError> {
    let weight = block.sampleweight[row];
    if weight <= 0.0 {
        return Ok(None);
    }
    if block.age_exit[row] < block.age_entry[row] {
        bail_invalid_surv!("age_exit < age_entry at row {row}");
    }
    let entry_active = block.age_entry[row] > ENTRY_AT_ORIGIN_THRESHOLD;
    let event = block.event_target[row] > 0;
    let eta_entry = if entry_active { eta_entry } else { 0.0 };
    let derivative = if event {
        if !(derivative.is_finite() && derivative > 0.0) {
            return Err(SurvivalError::NumericalFailure {
                reason: format!(
                    "cause-specific survival derivative must be positive at row {row}, got {derivative}"
                ),
            });
        }
        derivative
    } else {
        1.0
    };
    let h_exit = eta_exit.exp();
    let h_entry = eta_entry.exp();
    if !(h_exit.is_finite() && h_entry.is_finite()) {
        return Err(SurvivalError::NumericalFailure {
            reason: format!("non-finite cumulative hazard at row {row}"),
        });
    }
    Ok(Some(CauseSpecificAtomInput {
        primary: [eta_exit, eta_entry, derivative],
        weight,
        entry_active,
        event,
    }))
}

const CAUSE_SPECIFIC_PRIMARY_PAIRS: [(usize, usize); 6] =
    [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];

/// Pull all six primary-Hessian channels through the three coefficient-design
/// Jacobians. Current cross channels are symbolically zero, so their matrix
/// products are skipped; if the row expression later gains a coupling, that
/// generated channel becomes live automatically rather than being dropped by a
/// hand-maintained diagonal assumption.
fn cause_specific_pullback_hessian(
    block: &CauseSpecificRoystonParmarBlock,
    weights: &[Array1<f64>; 6],
) -> Array2<f64> {
    let designs = [&*block.x_exit, &*block.x_entry, &*block.x_derivative];
    let p = block.x_exit.ncols();
    let mut hessian = Array2::<f64>::zeros((p, p));
    for (slot, &(left, right)) in CAUSE_SPECIFIC_PRIMARY_PAIRS.iter().enumerate() {
        let channel = &weights[slot];
        if channel.iter().all(|&value| value == 0.0) {
            continue;
        }
        if left == right {
            hessian += &fast_xt_diag_x(designs[left], channel);
        } else {
            let cross = fast_xt_diag_y(designs[left], channel, designs[right]);
            hessian += &cross;
            hessian += &cross.t();
        }
    }
    hessian
}

/// The block's log-likelihood at `beta`, with the row weights of its score and of its
/// negative Hessian on the three primary channels ([`CAUSE_SPECIFIC_PRIMARY_PAIRS`]).
fn cause_specific_block_rows(
    block: &CauseSpecificRoystonParmarBlock,
    beta: &Array1<f64>,
) -> Result<(f64, [Array1<f64>; 3], [Array1<f64>; 6]), SurvivalError> {
    let n = block.event_target.len();
    let p = block.x_exit.ncols();
    if beta.len() != p {
        return Err(SurvivalError::CauseSpecificDimensionMismatch {
            reason: format!("beta length mismatch: got {}, expected {p}", beta.len()),
        });
    }
    let eta_entry = fast_av(&*block.x_entry, beta) + &block.offset_eta_entry;
    let eta_exit = fast_av(&*block.x_exit, beta) + &block.offset_eta_exit;
    let derivative = fast_av(&*block.x_derivative, beta) + &block.offset_derivative_exit;
    let mut log_likelihood = 0.0;
    let mut gradient_weights: [Array1<f64>; 3] = std::array::from_fn(|_| Array1::<f64>::zeros(n));
    let mut hessian_weights: [Array1<f64>; 6] = std::array::from_fn(|_| Array1::<f64>::zeros(n));

    for i in 0..n {
        let Some(input) =
            cause_specific_atom_input(block, i, eta_entry[i], eta_exit[i], derivative[i])?
        else {
            continue;
        };
        let atom = cause_specific_row_order2(
            input.primary[0],
            input.primary[1],
            input.primary[2],
            input.weight,
            input.entry_active,
            input.event,
        );
        log_likelihood -= atom.value();
        let gradient = atom.gradient();
        for axis in 0..3 {
            gradient_weights[axis][i] = -gradient[axis];
        }
        for (slot, &(left, right)) in CAUSE_SPECIFIC_PRIMARY_PAIRS.iter().enumerate() {
            hessian_weights[slot][i] = atom.hessian_at(left, right);
        }
    }
    Ok((log_likelihood, gradient_weights, hessian_weights))
}

fn evaluate_cause_specific_block(
    block: &CauseSpecificRoystonParmarBlock,
    beta: &Array1<f64>,
) -> Result<(f64, Array1<f64>, Array2<f64>), SurvivalError> {
    let (log_likelihood, gradient_weights, hessian_weights) =
        cause_specific_block_rows(block, beta)?;
    let designs = [&*block.x_exit, &*block.x_entry, &*block.x_derivative];
    let mut gradient = Array1::<f64>::zeros(block.x_exit.ncols());
    for axis in 0..3 {
        gradient += &fast_atv(designs[axis], &gradient_weights[axis]);
    }
    let hessian = cause_specific_pullback_hessian(block, &hessian_weights);
    Ok((log_likelihood, gradient, hessian))
}

/// The linear inequality system `A·β ≥ b` a cause-specific time block imposes:
/// the per-row derivative guard `q'(t_i) ≥ floor` at every training row, plus
/// the coefficient cone `β_j ≥ 0` on the structural monotone-I-spline columns.
///
/// ONE producer for two consumers. The constrained joint Newton solves its
/// QP against these rows (`block_linear_constraints`), and the feasible-step
/// ratio test clips a trial step against them (`max_feasible_step_size`). The
/// two used to be assembled separately — the ratio test skipped zero-weight
/// rows and the structural cone, and stopped `0.5%` short of the face — so a
/// row the QP held could be one the clamp never landed on, and the active-set
/// solver's working face could not converge to the QP's (gam#2695, gam#2714).
fn time_block_linear_constraint_system(
    block: &CauseSpecificRoystonParmarBlock,
) -> LinearInequalityConstraints {
    let rhs = block
        .offset_derivative_exit
        .mapv(|offset| block.derivative_floor - offset);
    let p = block.x_derivative.ncols();
    let n_rows = block.x_derivative.nrows();
    // Structural monotone-I-spline time columns get the coefficient cone
    // `β_j ≥ 0` appended to the per-row derivative guard. The per-row guard
    // only pins `q'(t_i) ≥ floor` at training rows; a tail I-spline column
    // whose M-spline support sits beyond the largest training exit time is
    // ≈0 at every training row and so escapes it, letting the penalized fit
    // drive its coefficient negative and make `q'(t)` negative at a
    // prediction horizon in that column's support (the Royston-Parmar
    // predictor then refuses the invalid log-cumulative-hazard derivative).
    // Because each such column is monotone non-decreasing over the whole
    // axis, `β_j ≥ 0` is the exact domain-wide monotonicity certificate.
    let structural_cols = block.structural_time_columns.min(p);
    if structural_cols == 0 {
        return LinearInequalityConstraints {
            a: (*block.x_derivative).clone(),
            b: rhs,
        };
    }
    let mut a = Array2::<f64>::zeros((n_rows + structural_cols, p));
    a.slice_mut(ndarray::s![..n_rows, ..])
        .assign(&*block.x_derivative);
    for j in 0..structural_cols {
        a[[n_rows + j, j]] = 1.0;
    }
    let mut b = Array1::<f64>::zeros(n_rows + structural_cols);
    b.slice_mut(ndarray::s![..n_rows]).assign(&rhs);
    LinearInequalityConstraints { a, b }
}

impl crate::custom_family::JeffreysThirdInformationDerivative for CauseSpecificRoystonParmarFamily {
    fn third_directional_all_axes(
        &self,
        states: &[ParameterBlockState],
        specs: &[crate::custom_family::ParameterBlockSpec],
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        let p: usize = self.blocks.iter().map(|block| block.x_exit.ncols()).sum();
        if states.len() != self.blocks.len() || specs.len() != self.blocks.len()
            || u.len() != p || v.len() != p
        {
            return Err("cause-specific third information derivative dimension mismatch".to_string());
        }
        let mut axes = vec![Array2::zeros((p, p)); p];
        let mut offset = 0;
        for (block, state) in self.blocks.iter().zip(states) {
            let width = block.x_exit.ncols();
            let local_u = u.slice(ndarray::s![offset..offset + width]).to_owned();
            let local_v = v.slice(ndarray::s![offset..offset + width]).to_owned();
            let local = cause_specific_hessian_third_directional_all_axes(
                block, &state.beta, &local_u, &local_v,
            ).map_err(|e| e.to_string())?;
            for (axis, matrix) in local.into_iter().enumerate() {
                axes[offset + axis].slice_mut(ndarray::s![offset..offset + width, offset..offset + width])
                    .assign(&matrix);
            }
            offset += width;
        }
        Ok(Some(axes))
    }
}

impl crate::custom_family::JeffreysArming for CauseSpecificRoystonParmarFamily {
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

impl CustomFamily for CauseSpecificRoystonParmarFamily {
    // The self-limiting Jeffreys/Firth curvature bounds a direction the data do
    // not, but it is armed only when the unarmed fit proves it is needed (#979).
    fn joint_jeffreys_term_required(&self) -> bool {
        self.jeffreys_armed
    }

    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        crate::block_layout::block_count::validate_block_count::<SurvivalError>(
            "cause-specific survival",
            self.blocks.len(),
            block_states.len(),
        )?;
        let mut log_likelihood = 0.0;
        let mut blockworking_sets = Vec::with_capacity(self.blocks.len());
        for (block, state) in self.blocks.iter().zip(block_states.iter()) {
            let (ll, gradient, hessian) = evaluate_cause_specific_block(block, &state.beta)?;
            log_likelihood += ll;
            blockworking_sets.push(BlockWorkingSet::ExactNewton {
                gradient,
                hessian: SymmetricMatrix::Dense(hessian),
            });
        }
        Ok(FamilyEvaluation {
            log_likelihood,
            blockworking_sets,
        })
    }

    fn log_likelihood_only(&self, block_states: &[ParameterBlockState]) -> Result<f64, String> {
        crate::block_layout::block_count::validate_block_count::<SurvivalError>(
            "cause-specific survival",
            self.blocks.len(),
            block_states.len(),
        )?;
        let mut log_likelihood = 0.0;
        for (block, state) in self.blocks.iter().zip(block_states.iter()) {
            log_likelihood += cause_specific_block_rows(block, &state.beta)?.0;
        }
        Ok(log_likelihood)
    }

    fn likelihood_blocks_uncoupled(&self) -> bool {
        true
    }

    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        true
    }

    fn output_channel_assignment(
        &self,
        specs: &[crate::custom_family::ParameterBlockSpec],
    ) -> Option<Vec<usize>> {
        if specs.len() != self.blocks.len() {
            return Some((0..self.blocks.len()).collect());
        }
        Some((0..specs.len()).collect())
    }

    fn block_linear_constraints(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        spec: &crate::custom_family::ParameterBlockSpec,
    ) -> Result<Option<ConstraintSet>, String> {
        // The constraint rows built below live in block `block_idx`'s coefficient
        // space, so the index and the spec must agree on which block that is —
        // otherwise the returned cone would be imposed on the wrong coordinates.
        let state = block_states.get(block_idx).ok_or_else(|| {
            SurvivalError::CauseSpecificDimensionMismatch {
                reason: format!(
                    "cause-specific survival expected block index < {}, got {block_idx}",
                    block_states.len()
                ),
            }
            .to_string()
        })?;
        if state.beta.len() != spec.design.ncols() {
            return Err(SurvivalError::CauseSpecificDimensionMismatch {
                reason: format!(
                    "cause-specific survival block {block_idx} carries {} coefficient(s) but spec \
                     '{}' has {} design column(s)",
                    state.beta.len(),
                    spec.name,
                    spec.design.ncols()
                ),
            }
            .into());
        }
        let block = self.blocks.get(block_idx).ok_or_else(|| {
            SurvivalError::CauseSpecificDimensionMismatch {
                reason: format!(
                    "cause-specific survival expected block index < {}, got {block_idx}",
                    self.blocks.len()
                ),
            }
            .to_string()
        })?;
        if block.x_derivative.ncols() != spec.design.ncols() {
            return Err(SurvivalError::CauseSpecificDimensionMismatch {
                reason: format!(
                    "cause-specific survival derivative design has {} columns but block '{}' has {}",
                    block.x_derivative.ncols(),
                    spec.name,
                    spec.design.ncols()
                ),
            }
            .into());
        }
        // The constrained solve takes an owned system; it is copied from the one built
        // and charged at construction.
        Ok(Some(ConstraintSet::Dense(
            (**self.constraint_systems[block_idx]).clone(),
        )))
    }

    fn max_feasible_step_size(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        delta: &Array1<f64>,
    ) -> Result<Option<f64>, String> {
        let block = self.blocks.get(block_idx).ok_or_else(|| {
            SurvivalError::CauseSpecificDimensionMismatch {
                reason: format!(
                    "cause-specific survival expected block index < {}, got {block_idx}",
                    self.blocks.len()
                ),
            }
            .to_string()
        })?;
        let state = block_states.get(block_idx).ok_or_else(|| {
            SurvivalError::CauseSpecificDimensionMismatch {
                reason: format!(
                    "cause-specific survival expected {} block states, got {}",
                    self.blocks.len(),
                    block_states.len()
                ),
            }
            .to_string()
        })?;
        if delta.len() != state.beta.len() || block.x_derivative.ncols() != delta.len() {
            return Err(SurvivalError::CauseSpecificDimensionMismatch {
                reason: "cause-specific survival feasible-step dimension mismatch".to_string(),
            }
            .into());
        }
        // The same rows the constrained joint Newton solves against, judged by
        // the same contract (unit-row-scaled ratio test at the primal-feasibility
        // tolerance) and landing ON the blocking face so the row can enter the
        // working face — see `time_block_linear_constraint_system`. The system is the one
        // built and charged at construction, borrowed on every trial step.
        crate::marginal_slope_shared::feasible_step_fraction(
            &self.constraint_systems[block_idx],
            &state.beta,
            delta,
        )
            .map(Some)
            .map_err(|error| {
                SurvivalError::InvalidInput {
                    reason: format!("cause-specific survival feasible step: {error}"),
                }
                .to_string()
            })
    }

    fn exact_newton_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        d_beta: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let block = self.blocks.get(block_idx).ok_or_else(|| {
            SurvivalError::CauseSpecificDimensionMismatch {
                reason: format!(
                    "cause-specific survival expected block index < {}, got {block_idx}",
                    self.blocks.len()
                ),
            }
            .to_string()
        })?;
        let state = block_states.get(block_idx).ok_or_else(|| {
            SurvivalError::CauseSpecificDimensionMismatch {
                reason: format!(
                    "cause-specific survival expected {} block states, got {}",
                    self.blocks.len(),
                    block_states.len()
                ),
            }
            .to_string()
        })?;
        Ok(Some(cause_specific_hessian_directional_derivative(
            block,
            &state.beta,
            d_beta,
        )?))
    }

    fn exact_newton_hessian_second_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        d_beta_u: &Array1<f64>,
        d_beta_v: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let block = self.blocks.get(block_idx).ok_or_else(|| {
            SurvivalError::CauseSpecificDimensionMismatch {
                reason: format!(
                    "cause-specific survival expected block index < {}, got {block_idx}",
                    self.blocks.len()
                ),
            }
            .to_string()
        })?;
        let state = block_states.get(block_idx).ok_or_else(|| {
            SurvivalError::CauseSpecificDimensionMismatch {
                reason: format!(
                    "cause-specific survival expected {} block states, got {}",
                    self.blocks.len(),
                    block_states.len()
                ),
            }
            .to_string()
        })?;
        Ok(Some(cause_specific_hessian_second_directional_derivative(
            block,
            &state.beta,
            d_beta_u,
            d_beta_v,
        )?))
    }

    fn jeffreys_third_information_derivative(
        &self,
    ) -> Option<&dyn crate::custom_family::JeffreysThirdInformationDerivative> {
        Some(self)
    }
}

fn cause_specific_hessian_third_directional_all_axes(
    block: &CauseSpecificRoystonParmarBlock,
    beta: &Array1<f64>,
    u: &Array1<f64>,
    v: &Array1<f64>,
) -> Result<Vec<Array2<f64>>, SurvivalError> {
    let p = block.x_exit.ncols();
    if beta.len() != p || u.len() != p || v.len() != p {
        return Err(SurvivalError::CauseSpecificDimensionMismatch {
            reason: "cause-specific third Hessian derivative dimension mismatch".to_string(),
        });
    }
    let entry = fast_av(&*block.x_entry, beta) + &block.offset_eta_entry;
    let exit = fast_av(&*block.x_exit, beta) + &block.offset_eta_exit;
    let derivative = fast_av(&*block.x_derivative, beta) + &block.offset_derivative_exit;
    let designs = [&*block.x_exit, &*block.x_entry, &*block.x_derivative];
    let du = designs.map(|design| fast_av(design, u));
    let dv = designs.map(|design| fast_av(design, v));
    let n = block.event_target.len();
    let mut row_factors: [Array1<f64>; 3] = std::array::from_fn(|_| Array1::zeros(n));
    for row in 0..n {
        let Some(input) = cause_specific_atom_input(block, row, entry[row], exit[row], derivative[row])? else { continue; };
        // The canonical row atom is additive in its three primaries. Every
        // mixed primary derivative vanishes; its fifth diagonal derivatives
        // are exp(exit), -exp(entry), and -24 / derivative^5 for an event.
        // Activity is tested before evaluating a masked channel.
        row_factors[0][row] = input.weight * input.primary[0].exp() * du[0][row] * dv[0][row];
        if input.entry_active {
            row_factors[1][row] = -input.weight * input.primary[1].exp() * du[1][row] * dv[1][row];
        }
        if input.event {
            row_factors[2][row] = -24.0 * input.weight * input.primary[2].recip().powi(5)
                * du[2][row] * dv[2][row];
        }
    }
    let mut axes = Vec::with_capacity(p);
    for axis in 0..p {
        let mut matrix = Array2::zeros((p, p));
        for channel in 0..3 {
            let weights = &row_factors[channel] * &designs[channel].column(axis);
            matrix += &fast_xt_diag_x(designs[channel], &weights);
        }
        axes.push(matrix);
    }
    Ok(axes)
}

/// The live third-order coefficient Hessian, lowered at build time from the same
/// [`cause_specific_row`] expression as value/gradient/Hessian.
fn cause_specific_hessian_directional_derivative(
    block: &CauseSpecificRoystonParmarBlock,
    beta: &Array1<f64>,
    d_beta: &Array1<f64>,
) -> Result<Array2<f64>, SurvivalError> {
    let p = block.x_exit.ncols();
    if beta.len() != p || d_beta.len() != p {
        return Err(SurvivalError::CauseSpecificDimensionMismatch {
            reason: "cause-specific survival Hessian derivative dimension mismatch".to_string(),
        });
    }
    let eta_entry = fast_av(&*block.x_entry, beta) + &block.offset_eta_entry;
    let eta_exit = fast_av(&*block.x_exit, beta) + &block.offset_eta_exit;
    let derivative = fast_av(&*block.x_derivative, beta) + &block.offset_derivative_exit;
    let d_eta_entry = fast_av(&*block.x_entry, d_beta);
    let d_eta_exit = fast_av(&*block.x_exit, d_beta);
    let d_derivative = fast_av(&*block.x_derivative, d_beta);
    let n = block.event_target.len();
    let mut weights: [Array1<f64>; 6] = std::array::from_fn(|_| Array1::zeros(n));

    for i in 0..n {
        let Some(input) =
            cause_specific_atom_input(block, i, eta_entry[i], eta_exit[i], derivative[i])?
        else {
            continue;
        };
        let direction = [
            d_eta_exit[i],
            d_eta_entry[i] * f64::from(input.entry_active),
            d_derivative[i] * f64::from(input.event),
        ];
        let matrix = cause_specific_row_third_contracted(
            input.primary[0],
            input.primary[1],
            input.primary[2],
            input.weight,
            input.entry_active,
            input.event,
            &direction,
        );
        for (slot, &(left, right)) in CAUSE_SPECIFIC_PRIMARY_PAIRS.iter().enumerate() {
            weights[slot][i] = matrix[left][right];
        }
    }
    Ok(cause_specific_pullback_hessian(block, &weights))
}

/// The live fourth-order coefficient Hessian, lowered at build time from the
/// same [`cause_specific_row`] expression as every lower channel.
fn cause_specific_hessian_second_directional_derivative(
    block: &CauseSpecificRoystonParmarBlock,
    beta: &Array1<f64>,
    d_beta_u: &Array1<f64>,
    d_beta_v: &Array1<f64>,
) -> Result<Array2<f64>, SurvivalError> {
    let p = block.x_exit.ncols();
    if beta.len() != p || d_beta_u.len() != p || d_beta_v.len() != p {
        return Err(SurvivalError::CauseSpecificDimensionMismatch {
            reason: "cause-specific survival second Hessian derivative dimension mismatch"
                .to_string(),
        });
    }
    let eta_entry = fast_av(&*block.x_entry, beta) + &block.offset_eta_entry;
    let eta_exit = fast_av(&*block.x_exit, beta) + &block.offset_eta_exit;
    let derivative = fast_av(&*block.x_derivative, beta) + &block.offset_derivative_exit;
    let u_eta_entry = fast_av(&*block.x_entry, d_beta_u);
    let u_eta_exit = fast_av(&*block.x_exit, d_beta_u);
    let u_derivative = fast_av(&*block.x_derivative, d_beta_u);
    let v_eta_entry = fast_av(&*block.x_entry, d_beta_v);
    let v_eta_exit = fast_av(&*block.x_exit, d_beta_v);
    let v_derivative = fast_av(&*block.x_derivative, d_beta_v);
    let n = block.event_target.len();
    let mut weights: [Array1<f64>; 6] = std::array::from_fn(|_| Array1::zeros(n));

    for i in 0..n {
        let Some(input) =
            cause_specific_atom_input(block, i, eta_entry[i], eta_exit[i], derivative[i])?
        else {
            continue;
        };
        let direction_u = [
            u_eta_exit[i],
            u_eta_entry[i] * f64::from(input.entry_active),
            u_derivative[i] * f64::from(input.event),
        ];
        let direction_v = [
            v_eta_exit[i],
            v_eta_entry[i] * f64::from(input.entry_active),
            v_derivative[i] * f64::from(input.event),
        ];
        let matrix = cause_specific_row_fourth_contracted(
            input.primary[0],
            input.primary[1],
            input.primary[2],
            input.weight,
            input.entry_active,
            input.event,
            &direction_u,
            &direction_v,
        );
        for (slot, &(left, right)) in CAUSE_SPECIFIC_PRIMARY_PAIRS.iter().enumerate() {
            weights[slot][i] = matrix[left][right];
        }
    }
    Ok(cause_specific_pullback_hessian(block, &weights))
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

fn compress_positive_collinear_constraints(
    a: &Array2<f64>,
    b: &Array1<f64>,
) -> LinearInequalityConstraints {
    // Rows merge only when their normalized normals are bit-identical: exactly
    // proportional constraints collapse to the tightest right-hand side, while a
    // merely near-collinear pair stays two constraints, which is the safe side.
    let mut grouped: BTreeMap<Vec<u64>, (Vec<f64>, f64)> = BTreeMap::new();
    let mut fallbackrows: Vec<(Vec<f64>, f64)> = Vec::new();

    for i in 0..a.nrows() {
        let row = a.row(i);
        let scale = row.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        if !scale.is_finite() || scale == 0.0 {
            if b[i] > 0.0 {
                fallbackrows.push((row.to_vec(), b[i]));
            }
            continue;
        }

        let normalizedrow: Vec<f64> = row.iter().map(|&v| v / scale).collect();
        let normalized_rhs = b[i] / scale;
        let key: Vec<u64> = normalizedrow.iter().map(|&v| (v + 0.0).to_bits()).collect();

        match grouped.get_mut(&key) {
            Some((_, rhs_max)) => {
                if normalized_rhs > *rhs_max {
                    *rhs_max = normalized_rhs;
                }
            }
            None => {
                grouped.insert(key, (normalizedrow, normalized_rhs));
            }
        }
    }

    let nrows = grouped.len() + fallbackrows.len();
    let n_cols = a.ncols();
    let mut a_out = Array2::<f64>::zeros((nrows, n_cols));
    let mut b_out = Array1::<f64>::zeros(nrows);

    let mut outrow = 0usize;
    for (_, (row, rhs)) in grouped {
        for (j, value) in row.into_iter().enumerate() {
            a_out[[outrow, j]] = value;
        }
        b_out[outrow] = rhs;
        outrow += 1;
    }
    for (row, rhs) in fallbackrows {
        for (j, value) in row.into_iter().enumerate() {
            a_out[[outrow, j]] = value;
        }
        b_out[outrow] = rhs;
        outrow += 1;
    }

    LinearInequalityConstraints { a: a_out, b: b_out }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SurvivalMonotonicityPenalty {
    pub tolerance: f64,
}

#[derive(Debug, Clone)]
enum SurvivalDesign {
    Flat {
        x_entry: Array2<f64>,
        x_exit: Array2<f64>,
        x_derivative: Array2<f64>,
    },
    TimeCovariateShared {
        time_entry: Array2<f64>,
        time_exit: Array2<f64>,
        time_derivative: Array2<f64>,
        covariates: Arc<Array2<f64>>,
    },
}

impl SurvivalDesign {
    fn p_total(&self) -> usize {
        match self {
            Self::Flat { x_exit, .. } => x_exit.ncols(),
            Self::TimeCovariateShared {
                time_exit,
                covariates,
                ..
            } => time_exit.ncols() + covariates.ncols(),
        }
    }

    fn design_dot(&self, time_mat: &Array2<f64>, beta: &Array1<f64>) -> Array1<f64> {
        match self {
            Self::Flat { .. } => time_mat.dot(beta),
            Self::TimeCovariateShared { covariates, .. } => {
                let p_time = time_mat.ncols();
                let mut out = time_mat.dot(&beta.slice(ndarray::s![..p_time]));
                if covariates.ncols() > 0 {
                    out += &covariates.dot(&beta.slice(ndarray::s![p_time..]));
                }
                out
            }
        }
    }

    fn fill_row(&self, time_mat: &Array2<f64>, i: usize, out: &mut [f64]) {
        match self {
            Self::Flat { .. } => {
                for (dst, &src) in out.iter_mut().zip(time_mat.row(i).iter()) {
                    *dst = src;
                }
            }
            Self::TimeCovariateShared { covariates, .. } => {
                let p_time = time_mat.ncols();
                for j in 0..p_time {
                    out[j] = time_mat[[i, j]];
                }
                for j in 0..covariates.ncols() {
                    out[p_time + j] = covariates[[i, j]];
                }
            }
        }
    }
}

/// Pre-allocated workspace buffers for `update_state` to avoid per-iteration allocations.
#[derive(Debug, Clone)]
struct SurvivalWorkspace {
    w_event: Array1<f64>,
    w_event_inv_deriv: Array1<f64>,
    w_event_outer: Array1<f64>,
    w_hess_exit: Array1<f64>,
    w_hess_entry: Array1<f64>,
}

impl SurvivalWorkspace {
    fn new(n: usize) -> Self {
        Self {
            w_event: Array1::zeros(n),
            w_event_inv_deriv: Array1::zeros(n),
            w_event_outer: Array1::zeros(n),
            w_hess_exit: Array1::zeros(n),
            w_hess_entry: Array1::zeros(n),
        }
    }

    fn reset(&mut self, n: usize) {
        if self.w_event.len() != n {
            *self = Self::new(n);
        } else {
            self.w_event.fill(0.0);
            self.w_event_inv_deriv.fill(0.0);
            self.w_event_outer.fill(0.0);
            self.w_hess_exit.fill(0.0);
            self.w_hess_entry.fill(0.0);
        }
    }
}

/// Buffers of [`WorkingModelSurvival::log_posterior_and_gradient`]. Each thread
/// that evaluates the posterior owns one.
#[derive(Debug)]
pub struct SurvivalPosteriorWorkspace {
    rows: SurvivalWorkspace,
    covariate_predictor: Array1<f64>,
    eta_entry: Array1<f64>,
    eta_exit: Array1<f64>,
    derivative: Array1<f64>,
    bands: PredictorBands,
    exit_score: Array1<f64>,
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

/// Per-observation gradients of the unpenalized survival NLL with respect
/// to each additive offset channel, at a given β. See
/// [`WorkingModelSurvival::offset_channel_residuals`] for the algebra.
///
/// Contract: all four arrays have length `n` = number of observations.
/// Rows with non-positive sampleweight are 0 in every channel. The
/// `derivative` channel is 0 in all non-event rows. The `right` channel is
/// the interval upper-bound (`R`) η-offset sensitivity and is exactly 0 for
/// every NON-interval-censored model and every non-interval row of the latent
/// interval model (only the dedicated `SurvInterval(L, R, event)` latent fit
/// populates it); the baseline-θ chain rule contracts it against the
/// `age_right`-evaluated η-partial.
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

#[derive(Debug)]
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
    monotonicity: SurvivalMonotonicityPenalty,
    structurally_monotonic: bool,
    structural_time_columns: usize,
    monotonicity_constraint_rows: Option<Array2<f64>>,
    monotonicity_constraint_offsets: Option<Array1<f64>>,
    /// `κ` of the term `½κ(Σθ − 1)²` over the structural time coefficients, for
    /// a model made by [`Self::with_rise_held`].
    rise_stiffness: Option<f64>,
    workspace: std::sync::Mutex<SurvivalWorkspace>,
}

impl Clone for WorkingModelSurvival {
    fn clone(&self) -> Self {
        let workspace = self
            .workspace
            .lock()
            .expect("survival workspace mutex was not poisoned by a panicking holder")
            .clone();
        Self {
            age_entry: self.age_entry.clone(),
            age_exit: self.age_exit.clone(),
            entry_at_origin: self.entry_at_origin.clone(),
            event_target: self.event_target.clone(),
            sampleweight: self.sampleweight.clone(),
            design: self.design.clone(),
            offset_eta_entry: self.offset_eta_entry.clone(),
            offset_eta_exit: self.offset_eta_exit.clone(),
            offset_derivative_exit: self.offset_derivative_exit.clone(),
            penalties: self.penalties.clone(),
            monotonicity: self.monotonicity,
            structurally_monotonic: self.structurally_monotonic,
            structural_time_columns: self.structural_time_columns,
            monotonicity_constraint_rows: self.monotonicity_constraint_rows.clone(),
            monotonicity_constraint_offsets: self.monotonicity_constraint_offsets.clone(),
            rise_stiffness: self.rise_stiffness,
            workspace: std::sync::Mutex::new(workspace),
        }
    }
}

impl WorkingModelSurvival {
    /// Derived (#2469): `ln(f64::MAX)`, the largest exponent `exp` returns finite
    /// for (`f64::ln` is not a `const fn`, so the value is written out).
    const LOG_F64_MAX: f64 = 709.782712893384;

    #[inline]
    fn scaled_exp_component(log_scale: f64, base: f64) -> Result<f64, EstimationError> {
        if base == 0.0 {
            return Ok(0.0);
        }
        let log_abs = log_scale + base.abs().ln();
        if !log_abs.is_finite() {
            crate::bail_invalid_estim!("survival interval term produced non-finite log-magnitude");
        }
        if log_abs > Self::LOG_F64_MAX {
            crate::bail_invalid_estim!(
                "survival interval term exceeds f64 range (log-magnitude={log_abs:.3e})"
            );
        }
        Ok(base.signum() * log_abs.exp())
    }

    fn coefficient_dim(&self) -> usize {
        self.design.p_total()
    }

    fn nrows(&self) -> usize {
        self.sampleweight.len()
    }

    fn entry_dot(&self, beta: &Array1<f64>) -> Array1<f64> {
        let time_mat = match &self.design {
            SurvivalDesign::Flat { x_entry, .. } => x_entry,
            SurvivalDesign::TimeCovariateShared { time_entry, .. } => time_entry,
        };
        self.design.design_dot(time_mat, beta)
    }

    fn exit_dot(&self, beta: &Array1<f64>) -> Array1<f64> {
        let time_mat = match &self.design {
            SurvivalDesign::Flat { x_exit, .. } => x_exit,
            SurvivalDesign::TimeCovariateShared { time_exit, .. } => time_exit,
        };
        self.design.design_dot(time_mat, beta)
    }

    fn derivative_dot(&self, beta: &Array1<f64>) -> Array1<f64> {
        match &self.design {
            SurvivalDesign::Flat { x_derivative, .. } => x_derivative.dot(beta),
            SurvivalDesign::TimeCovariateShared {
                time_derivative, ..
            } => time_derivative.dot(&beta.slice(ndarray::s![..time_derivative.ncols()])),
        }
    }

    fn fill_entry_row(&self, i: usize, out: &mut [f64]) {
        let time_mat = match &self.design {
            SurvivalDesign::Flat { x_entry, .. } => x_entry,
            SurvivalDesign::TimeCovariateShared { time_entry, .. } => time_entry,
        };
        self.design.fill_row(time_mat, i, out);
    }

    fn fill_exit_row(&self, i: usize, out: &mut [f64]) {
        let time_mat = match &self.design {
            SurvivalDesign::Flat { x_exit, .. } => x_exit,
            SurvivalDesign::TimeCovariateShared { time_exit, .. } => time_exit,
        };
        self.design.fill_row(time_mat, i, out);
    }

    fn fill_derivative_row(&self, i: usize, out: &mut [f64]) {
        match &self.design {
            SurvivalDesign::Flat { x_derivative, .. } => {
                for (dst, &src) in out.iter_mut().zip(x_derivative.row(i).iter()) {
                    *dst = src;
                }
            }
            SurvivalDesign::TimeCovariateShared {
                time_derivative, ..
            } => {
                let p_time = time_derivative.ncols();
                for j in 0..p_time {
                    out[j] = time_derivative[[i, j]];
                }
                for dst in out.iter_mut().skip(p_time) {
                    *dst = 0.0;
                }
            }
        }
    }

    fn derivative_xt_diag_x(&self, weights: &Array1<f64>) -> Array2<f64> {
        match &self.design {
            SurvivalDesign::Flat { x_derivative, .. } => fast_xt_diag_x(x_derivative, weights),
            SurvivalDesign::TimeCovariateShared {
                time_derivative,
                covariates,
                ..
            } => {
                let p_time = time_derivative.ncols();
                let p_cov = covariates.ncols();
                let mut out = Array2::<f64>::zeros((p_time + p_cov, p_time + p_cov));
                let time_block = fast_xt_diag_x(time_derivative, weights);
                out.slice_mut(ndarray::s![..p_time, ..p_time])
                    .assign(&time_block);
                out
            }
        }
    }

    /// Compute the full p×p Hessian contribution for the interval terms:
    ///   H = X_exit^T diag(w_exit) X_exit - X_entry^T diag(w_entry) X_entry
    /// using faer-accelerated BLAS on the stored design matrix blocks.
    fn interval_hessian_blas(&self, w_exit: &Array1<f64>, w_entry: &Array1<f64>) -> Array2<f64> {
        match &self.design {
            SurvivalDesign::Flat {
                x_entry, x_exit, ..
            } => {
                let mut h = fast_xt_diag_x(x_exit, w_exit);
                h -= &fast_xt_diag_x(x_entry, w_entry);
                h
            }
            SurvivalDesign::TimeCovariateShared {
                time_entry,
                time_exit,
                covariates,
                ..
            } => {
                let p_time = time_exit.ncols();
                let p_cov = covariates.ncols();
                let p = p_time + p_cov;
                let mut h = Array2::<f64>::zeros((p, p));
                // time-time block: T_exit^T W_exit T_exit - T_entry^T W_entry T_entry
                let tt = {
                    let mut block = fast_xt_diag_x(time_exit, w_exit);
                    block -= &fast_xt_diag_x(time_entry, w_entry);
                    block
                };
                h.slice_mut(ndarray::s![..p_time, ..p_time]).assign(&tt);
                if p_cov > 0 {
                    // time-cov block: T_exit^T W_exit C - T_entry^T W_entry C
                    let tc = {
                        let mut block = fast_xt_diag_y(time_exit, w_exit, &**covariates);
                        block -= &fast_xt_diag_y(time_entry, w_entry, &**covariates);
                        block
                    };
                    h.slice_mut(ndarray::s![..p_time, p_time..]).assign(&tc);
                    h.slice_mut(ndarray::s![p_time.., ..p_time]).assign(&tc.t());
                    // cov-cov block: C^T (W_exit - W_entry) C
                    let w_diff = w_exit - w_entry;
                    let cc = fast_xt_diag_x(&**covariates, &w_diff);
                    h.slice_mut(ndarray::s![p_time.., p_time..]).assign(&cc);
                }
                h
            }
        }
    }

    /// The structural derivative `dη/dt` against its own rounding band, for a
    /// row whose band is `band` (see [`Self::derivative_bands`]): `None`
    /// outside structural monotonicity or for a derivative that is negative
    /// beyond rounding; otherwise `(value, slope)`.
    ///
    /// The structural derivative is `Σ_j γ_j·M_j(t)` with `γ_j ≥ 0` and an
    /// M-spline basis `M_j ≥ 0`, so in exact arithmetic it is non-negative and
    /// a negative value is rounding. A derivative inside the band is a flat
    /// baseline at that time: the value is reported as the band (the smallest
    /// derivative the arithmetic distinguishes from zero) with `slope = 0`,
    /// because the clamp is locally constant in β there — every consumer that
    /// differentiates through the structural derivative scales its
    /// derivative-channel terms by `slope`, so `ln(value)` and `1/value` carry
    /// no gradient or curvature on that branch. Until #2469 the floor was the
    /// constant `1e-12` and the tolerated negativity `1e-7`, neither of which
    /// was the arithmetic's.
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

    /// The entry, exit and derivative designs of the leading coefficients, and the
    /// covariate design of the rest when entry and exit share one.
    fn design_blocks(
        &self,
    ) -> (&Array2<f64>, &Array2<f64>, &Array2<f64>, Option<&Array2<f64>>) {
        match &self.design {
            SurvivalDesign::Flat {
                x_entry,
                x_exit,
                x_derivative,
            } => (x_entry, x_exit, x_derivative, None),
            SurvivalDesign::TimeCovariateShared {
                time_entry,
                time_exit,
                time_derivative,
                covariates,
            } => (time_entry, time_exit, time_derivative, Some(covariates)),
        }
    }

    fn predictor_bands_into(&self, beta: &Array1<f64>, bands: &mut PredictorBands) {
        let growth = gam_linalg::roundoff::accumulation_growth(self.coefficient_dim() + 1);
        let (x_entry, x_exit, x_derivative, covariates) = self.design_blocks();
        let (time_beta, covariate_beta) = beta.view().split_at(Axis(0), x_exit.ncols());
        for i in 0..self.nrows() {
            // The covariates enter both hazard predictors and not the derivative.
            let shared =
                covariates.map_or(0.0, |design| absolute_dot(design.row(i), covariate_beta));
            bands.exit[i] = growth
                * (absolute_dot(x_exit.row(i), time_beta)
                    + shared
                    + self.offset_eta_exit[i].abs());
            bands.entry[i] = growth
                * (absolute_dot(x_entry.row(i), time_beta)
                    + shared
                    + self.offset_eta_entry[i].abs());
            bands.derivative[i] = growth
                * (absolute_dot(x_derivative.row(i), time_beta)
                    + self.offset_derivative_exit[i].abs());
        }
    }

    /// The floor an observed derivative must clear at a row with band `band`
    /// for the monotonicity rule: an event row needs a hazard the arithmetic
    /// resolves as positive (`ln(deriv)` and `1/deriv` enter its likelihood),
    /// a censored row only a derivative not negative beyond rounding. A
    /// user-supplied monotonicity tolerance is honoured to within the band. The
    /// floor is a `<` test, so an event row additionally needs a strictly positive
    /// derivative: a zero band with a zero derivative clears a zero floor.
    fn derivative_floor(&self, event: bool, band: f64) -> f64 {
        let tolerance = self.derivative_guard();
        if event {
            (tolerance - band).max(band)
        } else {
            tolerance - band
        }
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

    fn derivative_guard(&self) -> f64 {
        if self.structurally_monotonic {
            // I-spline basis is monotone by construction when coefficients ≥ 0.
            // A derivative of zero (flat hazard) is valid, so the guard only
            // rejects genuinely negative derivatives from floating-point noise.
            return 0.0;
        }
        self.monotonicity.tolerance.max(0.0)
    }

    fn structural_time_coefficient_constraints(&self) -> Option<LinearInequalityConstraints> {
        if !self.structurally_monotonic {
            return None;
        }
        let p = self.coefficient_dim();
        let time_columns = self.structural_time_columns.min(p);
        if time_columns == 0 {
            return None;
        }
        // Constrain EVERY time-block coefficient `γ_j ≥ 0`, not only the columns
        // whose derivative basis is active at a training row. Each I-spline time
        // column is monotone non-decreasing across the whole log-time axis (its
        // derivative basis is a non-negative M-spline, verified element-wise in
        // `set_structural_monotonicity`), so the cumulative hazard is monotone at
        // EVERY evaluation time — including prediction horizons beyond the training
        // exit times — iff every time coefficient is non-negative. This whole-block
        // constraint is therefore the exact domain-wide structural-monotonicity
        // certificate.
        //
        // An earlier version restricted the constraint to columns with
        // `derivative_row[j] > tol` at some training row. Tail I-spline columns —
        // whose M-spline support sits beyond the largest training exit time — are
        // ≈0 at every training row and were left UNCONSTRAINED. The penalized fit
        // could then drive those `γ_j < 0`: monotonicity still held at every
        // training row (their basis is ≈0 there) but broke at prediction times in
        // the tail column's support, yielding a negative log-cumulative-hazard
        // derivative `d(logΛ)/dt` that the Royston-Parmar predictor correctly
        // refuses. Constraining the full block closes that tail blind spot at the
        // fit rather than clamping the derivative at predict time.
        let mut a = Array2::<f64>::zeros((time_columns, p));
        let b = Array1::<f64>::zeros(time_columns);
        for j in 0..time_columns {
            a[[j, j]] = 1.0;
        }
        Some(LinearInequalityConstraints { a, b })
    }

    pub(crate) fn monotonicity_linear_constraints(&self) -> Option<LinearInequalityConstraints> {
        let p = self.coefficient_dim();
        if p == 0 {
            return None;
        }
        if self.structurally_monotonic {
            return self.structural_time_coefficient_constraints();
        }
        if let (Some(rows), Some(offsets)) = (
            self.monotonicity_constraint_rows.as_ref(),
            self.monotonicity_constraint_offsets.as_ref(),
        ) {
            // A collocation row whose derivative normal is exactly zero states no
            // constraint on the coefficients.
            let activerows: Vec<usize> = (0..rows.nrows())
                .filter(|&i| rows.row(i).iter().any(|&v| v != 0.0))
                .collect();
            if activerows.is_empty() {
                return None;
            }
            let mut a = Array2::<f64>::zeros((activerows.len(), p));
            let mut b = Array1::<f64>::zeros(activerows.len());
            for (r, &i) in activerows.iter().enumerate() {
                a.row_mut(r).assign(&rows.row(i));
                b[r] = self.derivative_guard() - offsets[i];
            }
            return Some(compress_positive_collinear_constraints(&a, &b));
        }
        None
    }

    fn validate_offsets(
        offsets: Option<SurvivalBaselineOffsets<'_>>,
        n: usize,
    ) -> Result<(Array1<f64>, Array1<f64>, Array1<f64>), SurvivalError> {
        if let Some(off) = offsets {
            if off.eta_entry.len() != n || off.eta_exit.len() != n || off.derivative_exit.len() != n
            {
                return Err(SurvivalError::DimensionMismatch);
            }
            if off.eta_entry.iter().any(|v| !v.is_finite())
                || off.eta_exit.iter().any(|v| !v.is_finite())
                || off.derivative_exit.iter().any(|v| !v.is_finite())
            {
                return Err(SurvivalError::NonFiniteInput);
            }
            Ok((
                off.eta_entry.to_owned(),
                off.eta_exit.to_owned(),
                off.derivative_exit.to_owned(),
            ))
        } else {
            Ok((Array1::zeros(n), Array1::zeros(n), Array1::zeros(n)))
        }
    }

    fn validate_common_inputs(
        age_entry: &ArrayView1<f64>,
        age_exit: &ArrayView1<f64>,
        event_target: &ArrayView1<u8>,
        event_competing: &ArrayView1<u8>,
        sampleweight: &ArrayView1<f64>,
    ) -> Result<(), SurvivalError> {
        if age_entry.iter().any(|v| !v.is_finite())
            || age_exit.iter().any(|v| !v.is_finite())
            || sampleweight.iter().any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err(SurvivalError::NonFiniteInput);
        }
        // The single-hazard engine's `event_target` contract is binary {0, 1}.
        // A code > 1 is a *valid finite multi-cause label* that simply must be
        // projected first (any-event for the pooled baseline, cause-specific for
        // each block); it is NOT a non-finite input. Report it as such so the
        // failure is actionable and never surfaces as the misleading "inputs
        // contain non-finite values".
        if let Some(&label) = event_target.iter().find(|&&v| v > 1) {
            return Err(SurvivalError::EventCodeInvalid {
                reason: format!(
                    "single-hazard survival engine requires a binary {{0, 1}} event_target, got multi-cause label {label}; project competing-risks codes before construction: code > 0 for the pooled any-event baseline, code == k for cause k's block"
                ),
            });
        }
        if let Some(&label) = event_competing.iter().find(|&&v| v > 1) {
            return Err(SurvivalError::EventCodeInvalid {
                reason: format!(
                    "single-hazard survival engine requires a binary {{0, 1}} event_competing, got multi-cause label {label}"
                ),
            });
        }
        if event_target
            .iter()
            .zip(event_competing.iter())
            .any(|(&target, &competing)| target > 0 && competing > 0)
        {
            return Err(SurvivalError::EventCodeInvalid {
                reason: "a row cannot be simultaneously a target event and a competing event"
                    .to_string(),
            });
        }
        // The "must have at least one target event" requirement is a
        // *fittability* check, not a structural one: with all rows censored the
        // likelihood has no event score, so any subsequent fit cannot identify
        // the hazard and the optimizer spins on a flat landscape.  But the
        // structural integrity of the engine — its derivative-guard rejection
        // of decreasing cumulative hazards, its monotonicity-collocation
        // bookkeeping, its update_state numerics — is well-defined on
        // all-censored inputs, and unit tests legitimately exercise those
        // structural paths on censored fixtures.  Move the fittability check
        // out of construction; production fit dispatchers (e.g.
        // `solver::fit_orchestration::materialize_survival`) enforce it on the
        // single chokepoint that actually starts an optimization, where
        // the failure mode it guards against is reachable.
        if age_entry
            .iter()
            .zip(age_exit.iter())
            .any(|(&entry, &exit)| entry < 0.0 || exit <= 0.0)
        {
            return Err(SurvivalError::NonFiniteInput);
        }
        Ok::<(), _>(())
    }

    fn validate_monotonicity_constraints(
        rows: Option<ArrayView2<'_, f64>>,
        offsets: Option<ArrayView1<'_, f64>>,
        coefficient_dim: usize,
    ) -> Result<(Option<Array2<f64>>, Option<Array1<f64>>), SurvivalError> {
        match (rows, offsets) {
            (None, None) => Ok((None, None)),
            (Some(rows), Some(offsets)) => {
                if rows.ncols() != coefficient_dim
                    || rows.nrows() != offsets.len()
                    || rows.iter().any(|v| !v.is_finite())
                    || offsets.iter().any(|v| !v.is_finite())
                {
                    return Err(SurvivalError::DimensionMismatch);
                }
                Ok((Some(rows.to_owned()), Some(offsets.to_owned())))
            }
            _ => Err(SurvivalError::DimensionMismatch),
        }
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
        monotonicity: SurvivalMonotonicityPenalty,
        monotonicity_constraint_rows: Option<Array2<f64>>,
        monotonicity_constraint_offsets: Option<Array1<f64>>,
    ) -> Self {
        let n = age_entry.len();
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
            monotonicity,
            structurally_monotonic: false,
            structural_time_columns: 0,
            monotonicity_constraint_rows,
            monotonicity_constraint_offsets,
            rise_stiffness: None,
            workspace: std::sync::Mutex::new(SurvivalWorkspace::new(n)),
        }
    }

    pub fn from_engine_inputswith_offsets(
        inputs: SurvivalEngineInputs<'_>,
        offsets: Option<SurvivalBaselineOffsets<'_>>,
        penalties: PenaltyBlocks,
        monotonicity: SurvivalMonotonicityPenalty,
        spec: SurvivalSpec,
    ) -> Result<Self, SurvivalError> {
        if spec == SurvivalSpec::Crude {
            return Err(SurvivalError::UnsupportedSpec("crude"));
        }
        let n = inputs.age_entry.len();
        let p = inputs.x_entry.ncols();
        if inputs.age_exit.len() != n
            || inputs.event_target.len() != n
            || inputs.event_competing.len() != n
            || inputs.sampleweight.len() != n
            || inputs.x_entry.nrows() != n
            || inputs.x_exit.nrows() != n
            || inputs.x_derivative.nrows() != n
            || inputs.x_entry.ncols() != inputs.x_exit.ncols()
            || inputs.x_entry.ncols() != inputs.x_derivative.ncols()
        {
            return Err(SurvivalError::DimensionMismatch);
        }
        Self::validate_penalties(&penalties, p)?;
        Self::validate_common_inputs(
            &inputs.age_entry,
            &inputs.age_exit,
            &inputs.event_target,
            &inputs.event_competing,
            &inputs.sampleweight,
        )?;
        if inputs.x_entry.iter().any(|v| !v.is_finite())
            || inputs.x_exit.iter().any(|v| !v.is_finite())
            || inputs.x_derivative.iter().any(|v| !v.is_finite())
        {
            return Err(SurvivalError::NonFiniteInput);
        }
        let (offset_eta_entry, offset_eta_exit, offset_derivative_exit) =
            Self::validate_offsets(offsets, n)?;
        let (monotonicity_constraint_rows, monotonicity_constraint_offsets) =
            Self::validate_monotonicity_constraints(
                inputs.monotonicity_constraint_rows,
                inputs.monotonicity_constraint_offsets,
                p,
            )?;

        Ok(Self::finish_construction(
            inputs.age_entry,
            inputs.age_exit,
            inputs.event_target,
            inputs.sampleweight,
            SurvivalDesign::Flat {
                x_entry: inputs.x_entry.to_owned(),
                x_exit: inputs.x_exit.to_owned(),
                x_derivative: inputs.x_derivative.to_owned(),
            },
            offset_eta_entry,
            offset_eta_exit,
            offset_derivative_exit,
            penalties,
            monotonicity,
            monotonicity_constraint_rows,
            monotonicity_constraint_offsets,
        ))
    }

    pub(crate) fn from_time_covariate_inputswith_offsets(
        inputs: SurvivalTimeCovarInputs<'_>,
        offsets: Option<SurvivalBaselineOffsets<'_>>,
        penalties: PenaltyBlocks,
        monotonicity: SurvivalMonotonicityPenalty,
        spec: SurvivalSpec,
    ) -> Result<Self, SurvivalError> {
        if spec == SurvivalSpec::Crude {
            return Err(SurvivalError::UnsupportedSpec("crude"));
        }
        let n = inputs.age_entry.len();
        let p_time = inputs.time_entry.ncols();
        let p_cov = inputs.covariates.ncols();
        let p = p_time + p_cov;
        if inputs.age_exit.len() != n
            || inputs.event_target.len() != n
            || inputs.event_competing.len() != n
            || inputs.sampleweight.len() != n
            || inputs.time_entry.nrows() != n
            || inputs.time_exit.nrows() != n
            || inputs.time_derivative.nrows() != n
            || inputs.covariates.nrows() != n
            || inputs.time_entry.ncols() != inputs.time_exit.ncols()
            || inputs.time_entry.ncols() != inputs.time_derivative.ncols()
        {
            return Err(SurvivalError::DimensionMismatch);
        }
        Self::validate_penalties(&penalties, p)?;
        Self::validate_common_inputs(
            &inputs.age_entry,
            &inputs.age_exit,
            &inputs.event_target,
            &inputs.event_competing,
            &inputs.sampleweight,
        )?;
        if inputs.time_entry.iter().any(|v| !v.is_finite())
            || inputs.time_exit.iter().any(|v| !v.is_finite())
            || inputs.time_derivative.iter().any(|v| !v.is_finite())
            || inputs.covariates.iter().any(|v| !v.is_finite())
        {
            return Err(SurvivalError::NonFiniteInput);
        }
        let (offset_eta_entry, offset_eta_exit, offset_derivative_exit) =
            Self::validate_offsets(offsets, n)?;
        let (monotonicity_constraint_rows, monotonicity_constraint_offsets) =
            Self::validate_monotonicity_constraints(
                inputs.monotonicity_constraint_rows,
                inputs.monotonicity_constraint_offsets,
                p,
            )?;

        Ok(Self::finish_construction(
            inputs.age_entry,
            inputs.age_exit,
            inputs.event_target,
            inputs.sampleweight,
            SurvivalDesign::TimeCovariateShared {
                time_entry: inputs.time_entry,
                time_exit: inputs.time_exit,
                time_derivative: inputs.time_derivative,
                covariates: inputs.covariates,
            },
            offset_eta_entry,
            offset_eta_exit,
            offset_derivative_exit,
            penalties,
            monotonicity,
            monotonicity_constraint_rows,
            monotonicity_constraint_offsets,
        ))
    }

    /// Enable/disable monotonic time-block enforcement metadata.
    ///
    /// Monotonicity is enforced through linear inequality constraints on the
    /// derivative design; enabling this records how many leading time columns
    /// belong to that constrained block.
    /// Overwrite the per-block smoothing parameters `λ_k` in place.
    ///
    /// Used by the REML smoothing-parameter selection for transformation
    /// survival fits (issue #563): the outer optimizer proposes a `ρ = log λ`
    /// vector, sets the smoothing blocks' `λ_k` here, and re-runs the inner
    /// constrained PIRLS, so the monotone I-spline baseline can adapt its
    /// wiggliness instead of being pinned at a fixed seed. `lambdas` must have
    /// one entry per penalty block.
    pub(crate) fn set_penalty_lambdas(&mut self, lambdas: &[f64]) -> Result<(), EstimationError> {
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

    pub fn set_structural_monotonicity(
        &mut self,
        enabled: bool,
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
        if enabled && time_columns == 0 {
            crate::bail_invalid_estim!("structural monotonicity requires at least one time column");
        }
        if enabled {
            // Offsets and basis entries are formed by arithmetic, so a sign or zero
            // is decided outside each quantity's own rounding band: `γ_n·max|offset|`
            // across the rows for an offset, `γ_p·max|entry|` across the row for a
            // basis entry.
            let offset_band = gam_linalg::roundoff::accumulation_growth(self.offset_derivative_exit.len())
                * self
                    .offset_derivative_exit
                    .iter()
                    .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            for (i, &offset) in self.offset_derivative_exit.iter().enumerate() {
                if offset < -offset_band {
                    crate::bail_invalid_estim!(
                        "structural monotonicity requires nonnegative derivative offsets; found offset_derivative_exit[{i}]={offset:.3e}"
                    );
                }
            }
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
            if let (Some(rows), Some(offsets)) = (
                self.monotonicity_constraint_rows.as_ref(),
                self.monotonicity_constraint_offsets.as_ref(),
            ) {
                let collocation_offset_band = gam_linalg::roundoff::accumulation_growth(offsets.len())
                    * offsets.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
                for (i, &offset) in offsets.iter().enumerate() {
                    if offset < -collocation_offset_band {
                        crate::bail_invalid_estim!(
                            "structural monotonicity requires nonnegative collocation derivative offsets; found monotonicity_constraint_offsets[{i}]={offset:.3e}"
                        );
                    }
                }
                for i in 0..rows.nrows() {
                    let row_band = gam_linalg::roundoff::accumulation_growth(p)
                        * rows.row(i).iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
                    for j in 0..time_columns {
                        let v = rows[[i, j]];
                        if v < -row_band {
                            crate::bail_invalid_estim!(
                                "structural monotonicity requires nonnegative collocation derivative basis entries; found monotonicity_constraint_rows[{i},{j}]={v:.3e}"
                            );
                        }
                    }
                    for j in time_columns..p {
                        let v = rows[[i, j]];
                        if v.abs() > row_band {
                            crate::bail_invalid_estim!(
                                "structural monotonicity requires zero collocation derivative contribution outside the time block; found monotonicity_constraint_rows[{i},{j}]={v:.3e}"
                            );
                        }
                    }
                }
            }
        }
        self.structurally_monotonic = enabled;
        self.structural_time_columns = if enabled { time_columns } else { 0 };
        Ok(())
    }

    /// The number of survival records the likelihood sums over.
    pub fn n_observations(&self) -> usize {
        self.age_exit.len()
    }

    /// This model with other event indicators, one per row: a competing-risks fit takes
    /// one cause's events and treats the rest as censored.
    pub(crate) fn with_events(&self, event_target: Array1<u8>) -> Self {
        let mut model = self.clone();
        model.event_target = event_target;
        model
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
        let designs = match &mut held.design {
            SurvivalDesign::Flat {
                x_entry,
                x_exit,
                x_derivative,
            } => [x_entry, x_exit, x_derivative],
            SurvivalDesign::TimeCovariateShared {
                time_entry,
                time_exit,
                time_derivative,
                ..
            } => [time_entry, time_exit, time_derivative],
        };
        for design in designs {
            design.slice_mut(ndarray::s![.., ..columns]).mapv_inplace(|value| value * rise);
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
        let time_derivative = match &self.design {
            SurvivalDesign::Flat { x_derivative, .. } => x_derivative,
            SurvivalDesign::TimeCovariateShared {
                time_derivative, ..
            } => time_derivative,
        };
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
            exposure += w * if self.entry_at_origin[i] {
                (eta_exit[i] - reference).exp()
            } else {
                // `exp(exit) − exp(entry)`, without cancellation on a short row.
                (eta_entry[i] - reference).exp() * (eta_exit[i] - eta_entry[i]).exp_m1()
            };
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
        let gram = match &self.design {
            SurvivalDesign::Flat { x_exit, .. } => x_exit.t().dot(x_exit),
            SurvivalDesign::TimeCovariateShared {
                time_exit,
                covariates,
                ..
            } => {
                // The Gram of `[time | covariates]` block by block, without
                // concatenating the two designs into one more row-scaled copy.
                let p_time = time_exit.ncols();
                let p = p_time + covariates.ncols();
                let mut gram = Array2::<f64>::zeros((p, p));
                gram.slice_mut(ndarray::s![..p_time, ..p_time])
                    .assign(&time_exit.t().dot(time_exit));
                let cross = time_exit.t().dot(&**covariates);
                gram.slice_mut(ndarray::s![..p_time, p_time..]).assign(&cross);
                gram.slice_mut(ndarray::s![p_time.., ..p_time]).assign(&cross.t());
                gram.slice_mut(ndarray::s![p_time.., p_time..])
                    .assign(&covariates.t().dot(&**covariates));
                gram
            }
        };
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
    /// each event row's log terms. The per-row weights of the score and of the
    /// curvature are left in `rows`. A row whose hazard or cumulative hazard is
    /// not one of a survival function is refused.
    fn accumulate_rows(
        &self,
        eta_entry: &Array1<f64>,
        eta_exit: &Array1<f64>,
        derivative_raw: &Array1<f64>,
        bands: &PredictorBands,
        rows: &mut SurvivalWorkspace,
    ) -> Result<(f64, f64), EstimationError> {
        let n = self.nrows();
        let mut nll = 0.0;
        let mut nll_magnitude = 0.0_f64;
        let derivative_guard = self.derivative_guard();
        rows.reset(n);
        let SurvivalWorkspace {
            w_event,
            w_event_inv_deriv,
            w_event_outer,
            w_hess_exit,
            w_hess_entry,
        } = rows;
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
            let interval = Self::scaled_exp_component(interval_scale, interval_scaled)?;
            let (deriv, deriv_slope) = self
                .stabilized_structural_derivative(derivative_raw[i], bands.derivative[i])
                .unwrap_or((derivative_raw[i], 1.0));
            // Monotonicity of η(t) = log H(t) is a structural property of the
            // whole Royston-Parmar spline. If d_eta/dt is *strictly negative*
            // at any observed exit time, the cumulative hazard H(t) decreases
            // there and S(t) is not a valid survival function — both event
            // and censored rows have to refuse that case. Event rows further
            // need a derivative the arithmetic resolves as positive because
            // their NLL contains `deriv.ln()` and `1.0 / deriv`; censored rows
            // do not, so a value that is zero to within rounding is feasible
            // there. The floors are the row's own rounding band (#2469).
            let mono_floor = self.derivative_floor(d > 0.0, bands.derivative[i]);
            // An event row takes `ln(deriv)` and `1/deriv`, so a derivative that
            // is not strictly positive (a zero band with a zero derivative clears a
            // zero floor) is an event of likelihood `−∞`, refused here rather than
            // turned into `ln 0` and `0/0` below.
            if !deriv.is_finite() || deriv < mono_floor || (d > 0.0 && !(deriv > 0.0)) {
                return Err(EstimationError::ParameterConstraintViolation(format!(
                    "survival monotonicity violated at row {}: d_eta/dt={:.3e} <= tolerance={:.3e} \
                     (band {:.3e})",
                    i, deriv, derivative_guard, bands.derivative[i]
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

            // Per-observation weights for BLAS phase.
            // scaled_exp_component(interval_scale, h_e_scaled * x[r]) = exp(interval_scale) * h_e_scaled * x[r]
            // so the Hessian weight is w * exp(interval_scale) * h_e_scaled = w * exp(eta_exit).
            let w_exit_i = w * eta_exit[i].exp();
            let w_entry_i = if has_entry_interval {
                w * eta_entry[i].exp()
            } else {
                0.0
            };
            if !w_exit_i.is_finite() {
                crate::bail_invalid_estim!(
                    "survival interval term exceeds f64 range at row {i} (w*exp(eta_exit)={w_exit_i:.3e})"
                );
            }
            w_hess_exit[i] = w_exit_i;
            w_hess_entry[i] = w_entry_i;
            nll_magnitude += w_exit_i + w_entry_i;

            if d > 0.0 {
                // `deriv_slope` is the derivative of the structural clamp: on
                // the floored branch the NLL's `ln(deriv)` term is locally
                // constant in β, so its score and curvature channels vanish.
                let inv_deriv = deriv_slope / deriv;
                nll += -w * (eta_exit[i] + deriv.ln());
                nll_magnitude += w * (eta_exit[i].abs() + deriv.ln().abs());
                w_event[i] = w;
                w_event_inv_deriv[i] = w * inv_deriv;
                w_event_outer[i] = w * inv_deriv * inv_deriv;
            }
        }
        Ok((nll, nll_magnitude))
    }

    /// Buffers for [`Self::log_posterior_and_gradient`].
    pub fn posterior_workspace(&self) -> SurvivalPosteriorWorkspace {
        let n = self.nrows();
        SurvivalPosteriorWorkspace {
            rows: SurvivalWorkspace::new(n),
            covariate_predictor: Array1::zeros(n),
            eta_entry: Array1::zeros(n),
            eta_exit: Array1::zeros(n),
            derivative: Array1::zeros(n),
            bands: PredictorBands::new(n),
            exit_score: Array1::zeros(n),
        }
    }

    /// `log π(β | λ, y)` up to its normalizing constant, the log likelihood less
    /// the penalty energy `½βᵀS_λβ`, with its gradient written into `gradient`.
    ///
    /// The likelihood is the one [`Self::update_state`] fits. That method also
    /// forms the `O(n·p²)` curvature; a sampler needs only the value and the
    /// gradient, `O(n·p)`, at each step. A `β` at which the model is not a
    /// survival function is refused with the error `update_state` gives.
    pub fn log_posterior_and_gradient(
        &self,
        beta: &Array1<f64>,
        workspace: &mut SurvivalPosteriorWorkspace,
        gradient: &mut Array1<f64>,
    ) -> Result<f64, EstimationError> {
        let p = self.coefficient_dim();
        if beta.len() != p || gradient.len() != p {
            crate::bail_invalid_estim!("survival beta dimension mismatch");
        }
        let (x_entry, x_exit, x_derivative, covariates) = self.design_blocks();
        let p_time = x_exit.ncols();
        let (time_beta, covariate_beta) = beta.view().split_at(Axis(0), p_time);
        fast_av_into(x_entry, &time_beta, &mut workspace.eta_entry);
        fast_av_into(x_exit, &time_beta, &mut workspace.eta_exit);
        fast_av_into(x_derivative, &time_beta, &mut workspace.derivative);
        if let Some(design) = covariates.filter(|design| design.ncols() > 0) {
            fast_av_into(design, &covariate_beta, &mut workspace.covariate_predictor);
            workspace.eta_entry += &workspace.covariate_predictor;
            workspace.eta_exit += &workspace.covariate_predictor;
        }
        workspace.eta_entry += &self.offset_eta_entry;
        workspace.eta_exit += &self.offset_eta_exit;
        workspace.derivative += &self.offset_derivative_exit;
        self.predictor_bands_into(beta, &mut workspace.bands);
        let (nll, _) = self.accumulate_rows(
            &workspace.eta_entry,
            &workspace.eta_exit,
            &workspace.derivative,
            &workspace.bands,
            &mut workspace.rows,
        )?;

        // ∂ log L/∂η_exit = δw − w·e^{η_exit}, ∂ log L/∂η_entry = w·e^{η_entry},
        // ∂ log L/∂s = δw/s.
        let rows = &workspace.rows;
        workspace.exit_score.assign(&rows.w_event);
        workspace.exit_score -= &rows.w_hess_exit;
        let mut time_score = fast_atv(x_exit, &workspace.exit_score);
        time_score += &fast_atv(x_entry, &rows.w_hess_entry);
        time_score += &fast_atv(x_derivative, &rows.w_event_inv_deriv);
        gradient
            .slice_mut(ndarray::s![..p_time])
            .assign(&time_score);
        if let Some(design) = covariates.filter(|design| design.ncols() > 0) {
            workspace.exit_score += &rows.w_hess_entry;
            gradient
                .slice_mut(ndarray::s![p_time..])
                .assign(&fast_atv(design, &workspace.exit_score));
        }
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
        if beta.len() != self.coefficient_dim() {
            crate::bail_invalid_estim!("survival beta dimension mismatch");
        }

        let n = self.nrows();
        let p = self.coefficient_dim();

        // Royston-Parmar contract used throughout the engine:
        //   eta(t) = log(H(t)), where H(t) is cumulative hazard.
        //
        // With row-vectors (per subject i):
        //   a1_i^T := x_exit_i^T,  a0_i^T := x_entry_i^T,  d_i^T := x_derivative_i^T
        // and scalars:
        //   eta1_i = a1_i^T beta,  eta0_i = a0_i^T beta,  s_i = d_i^T beta.
        //
        // The per-subject negative log-likelihood used below is
        //   NLL_i(beta) = exp(eta1_i) - exp(eta0_i) - delta_i * (eta1_i + log(s_i)),
        // with delta_i = event_target_i.
        //
        // This is exactly the form whose derivatives are:
        //   grad_i = exp(eta1_i) a1_i - exp(eta0_i) a0_i - delta_i * (a1_i + d_i / s_i)
        //   Hess_i = exp(eta1_i) a1_i a1_i^T - exp(eta0_i) a0_i a0_i^T
        //            + delta_i * (d_i d_i^T) / s_i^2.
        //
        // Monotonicity is enforced through linear inequality constraints on the
        // derivative design. This keeps the baseline smoothing penalty on the
        // actual spline coefficients and preserves zero-deviation as beta=0.
        //
        // The loop below computes exact beta-space derivatives and then adds penalties.
        // Total predictor = target offset + learned deviation.
        // This is the same architecture used for flexible binary links:
        // principled default, plus penalized wiggle/deviation.
        let eta_entry = self.entry_dot(beta) + &self.offset_eta_entry;
        let eta_exit = self.exit_dot(beta) + &self.offset_eta_exit;
        let derivative_raw = self.derivative_dot(beta) + &self.offset_derivative_exit;

        let bands = self.predictor_bands(beta);
        let mut workspace = self
            .workspace
            .lock()
            .expect("survival workspace mutex was not poisoned by a panicking holder");
        let (nll, nll_magnitude) = self.accumulate_rows(
            &eta_entry,
            &eta_exit,
            &derivative_raw,
            &bands,
            &mut workspace,
        )?;
        let SurvivalWorkspace {
            w_event,
            w_event_inv_deriv,
            w_event_outer,
            w_hess_exit,
            w_hess_entry,
        } = &mut *workspace;

        // Phase 2: BLAS-accelerated Hessian and gradient via faer.
        //   H_interval = X_exit^T diag(w_exit) X_exit - X_entry^T diag(w_entry) X_entry
        //   grad_interval = X_exit^T w_exit - X_entry^T w_entry
        let mut h = self.interval_hessian_blas(w_hess_exit, w_hess_entry);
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
        for i in 0..n {
            let w_interval_exit = w_hess_exit[i];
            let w_interval_entry = w_hess_entry[i];
            let w_event_exit = w_event[i];
            let w_event_derivative = w_event_inv_deriv[i];
            if w_interval_exit == 0.0
                && w_interval_entry == 0.0
                && w_event_exit == 0.0
                && w_event_derivative == 0.0
            {
                continue;
            }
            self.fill_exit_row(i, &mut row_exit);
            self.fill_entry_row(i, &mut row_entry);
            self.fill_derivative_row(i, &mut row_derivative);
            for j in 0..p {
                let interval_part =
                    w_interval_exit * row_exit[j] - w_interval_entry * row_entry[j];
                let event_part =
                    w_event_exit * row_exit[j] + w_event_derivative * row_derivative[j];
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

        h += &self.derivative_xt_diag_x(w_event_outer);

        // The score's operands, for the scale-invariant convergence
        // certificate (||interval||_2 + ||event||_2 + ||S*beta||_2).
        let score_operand_norm = array1_l2_norm(&interval_score) + array1_l2_norm(&event_score);

        let (penalty_energy, penaltygrad) = self.penalty_energy_and_gradient(beta);
        // The WorkingState contract (`gam_solve::pirls::WorkingState`) defines
        // `penalty_term` as the FULL quadratic form βᵀSβ: the shared LM objective
        // is `½(deviance + penalty_term)` (reweight.rs), so the penalty ENERGY is
        // `½·penalty_term`. `penalty_energy_and_gradient` returns the energy, so
        // the full quadratic is twice it. Storing the energy directly here (as this
        // path historically did) made the LM's accept/reject objective read
        // `½·deviance + ¼βᵀSβ` — under-penalized by 2× against the `Sβ` step gradient
        // in `gradient` below — desyncing objective and step into a non-convergent
        // Levenberg–Marquardt crawl at large λ (#2301 defect B). Downstream survival
        // consumers that want the energy read `½·penalty_term`.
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

    /// Directional derivative `D_β H[u_k]` of the unpenalized NLL Hessian along
    /// the mode response `u_k = -H^{-1} A_k beta_hat`. The returned matrix B
    /// satisfies `dH/drho_k = A_k + B`.
    ///
    /// On the linear Royston-Parmar row
    /// `w·[exp(η1) − 1{has_entry}·exp(η0) − δ·(η1 + log s)]` the Hessian is
    /// `exp(η1)·a1a1ᵀ − 1{has_entry}·exp(η0)·a0a0ᵀ + δ·ddᵀ/s²`, so
    /// `D H[u] = exp(η1)(a1ᵀu)·a1a1ᵀ − 1{has_entry}·exp(η0)(a0ᵀu)·a0a0ᵀ
    /// − 2δ·(dᵀu)·ddᵀ/s³`. On the floored clamp branch (slope 0) the event
    /// Hessian block is identically zero in a neighborhood of β, so its
    /// directional derivative vanishes and the event term is absent.
    ///
    /// Called via [`SurvivalDerivProvider`] which adapts the sign convention
    /// from the unified `HessianDerivativeProvider` trait (positive `v_k`) to
    /// the negated `u_k` used here.
    pub(crate) fn survival_hessian_derivative_correction(
        &self,
        beta: &Array1<f64>,
        u_k: &Array1<f64>,
    ) -> Result<Array2<f64>, EstimationError> {
        let p = beta.len();
        let n = self.nrows();

        let eta_entry = self.entry_dot(beta) + &self.offset_eta_entry;
        let eta_exit = self.exit_dot(beta) + &self.offset_eta_exit;
        let deriv_raw = self.derivative_dot(beta) + &self.offset_derivative_exit;
        let guard = self.derivative_guard();
        let derivative_band = self.predictor_bands(beta).derivative;

        let mut row_exit = vec![0.0_f64; p];
        let mut row_entry = vec![0.0_f64; p];
        let mut row_derivative = vec![0.0_f64; p];
        let mut b_dir = Array2::<f64>::zeros((p, p));

        for i in 0..n {
            let w_i = self.sampleweight[i];
            if w_i <= 0.0 {
                continue;
            }
            self.fill_exit_row(i, &mut row_exit);
            self.fill_entry_row(i, &mut row_entry);
            self.fill_derivative_row(i, &mut row_derivative);

            let exit_scale = w_i * eta_exit[i].exp() * survival_row_dot(&row_exit, u_k);
            add_scaled_row_outer(&mut b_dir, &row_exit, exit_scale);
            if !self.entry_at_origin[i] {
                let entry_scale = w_i * eta_entry[i].exp() * survival_row_dot(&row_entry, u_k);
                add_scaled_row_outer(&mut b_dir, &row_entry, -entry_scale);
            }

            let (s_i, s_slope) = self
                .stabilized_structural_derivative(deriv_raw[i], derivative_band[i])
                .unwrap_or((deriv_raw[i], 1.0));
            if !s_i.is_finite() {
                return Err(EstimationError::ParameterConstraintViolation(format!(
                    "survival monotonicity violated in unified trace contraction at row {i}: \
                     d_eta/dt={s_i:.3e} <= tolerance={guard:.3e}",
                )));
            }
            if self.event_target[i] > 0 && s_slope != 0.0 {
                if s_i < self.derivative_floor(true, derivative_band[i]) {
                    return Err(EstimationError::ParameterConstraintViolation(format!(
                        "survival monotonicity violated in unified trace contraction at row {i}: \
                         d_eta/dt={s_i:.3e} <= tolerance={guard:.3e} (band {:.3e})",
                        derivative_band[i]
                    )));
                }
                let inv_s = 1.0 / s_i;
                let event_scale =
                    -2.0 * w_i * survival_row_dot(&row_derivative, u_k) * inv_s * inv_s * inv_s;
                add_scaled_row_outer(&mut b_dir, &row_derivative, event_scale);
            }
        }

        Ok(b_dir)
    }

    /// Second directional derivative `D²_β H[u, v]` of the unpenalized NLL
    /// Hessian: the survival term of the outer LAML ρ-Hessian (#2912).
    ///
    /// On the linear Royston-Parmar row
    /// `w·[exp(η1) − 1{has_entry}·exp(η0) − δ·(η1 + log s)]` the Hessian is
    /// `exp(η1)·a1a1ᵀ − 1{has_entry}·exp(η0)·a0a0ᵀ + δ·ddᵀ/s²`, so
    /// `D²H[u, v] = exp(η1)(a1ᵀu)(a1ᵀv)·a1a1ᵀ − 1{has_entry}·exp(η0)(a0ᵀu)(a0ᵀv)·a0a0ᵀ
    /// + 6δ·(dᵀu)(dᵀv)·ddᵀ/s⁴`. The event term is absent on the floored clamp
    /// branch, exactly as in [`Self::survival_hessian_derivative_correction`].
    pub(crate) fn survival_hessian_second_derivative_correction(
        &self,
        beta: &Array1<f64>,
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Array2<f64>, EstimationError> {
        let p = beta.len();
        let n = self.nrows();

        let eta_entry = self.entry_dot(beta) + &self.offset_eta_entry;
        let eta_exit = self.exit_dot(beta) + &self.offset_eta_exit;
        let deriv_raw = self.derivative_dot(beta) + &self.offset_derivative_exit;
        let guard = self.derivative_guard();
        let derivative_band = self.predictor_bands(beta).derivative;

        let mut row_exit = vec![0.0_f64; p];
        let mut row_entry = vec![0.0_f64; p];
        let mut row_derivative = vec![0.0_f64; p];
        let mut d2h = Array2::<f64>::zeros((p, p));

        for i in 0..n {
            let w_i = self.sampleweight[i];
            if w_i <= 0.0 {
                continue;
            }
            self.fill_exit_row(i, &mut row_exit);
            self.fill_entry_row(i, &mut row_entry);
            self.fill_derivative_row(i, &mut row_derivative);

            let exit_scale = w_i
                * eta_exit[i].exp()
                * survival_row_dot(&row_exit, u)
                * survival_row_dot(&row_exit, v);
            add_scaled_row_outer(&mut d2h, &row_exit, exit_scale);
            if !self.entry_at_origin[i] {
                let entry_scale = w_i
                    * eta_entry[i].exp()
                    * survival_row_dot(&row_entry, u)
                    * survival_row_dot(&row_entry, v);
                add_scaled_row_outer(&mut d2h, &row_entry, -entry_scale);
            }

            let (s_i, s_slope) = self
                .stabilized_structural_derivative(deriv_raw[i], derivative_band[i])
                .unwrap_or((deriv_raw[i], 1.0));
            if !s_i.is_finite() {
                return Err(EstimationError::ParameterConstraintViolation(format!(
                    "survival monotonicity violated in unified second-order contraction at row {i}: \
                     d_eta/dt={s_i:.3e} <= tolerance={guard:.3e}",
                )));
            }
            if self.event_target[i] > 0 && s_slope != 0.0 {
                if s_i < self.derivative_floor(true, derivative_band[i]) {
                    return Err(EstimationError::ParameterConstraintViolation(format!(
                        "survival monotonicity violated in unified second-order contraction at row {i}: \
                         d_eta/dt={s_i:.3e} <= tolerance={guard:.3e} (band {:.3e})",
                        derivative_band[i]
                    )));
                }
                let inv_s2 = 1.0 / (s_i * s_i);
                let event_scale = 6.0
                    * w_i
                    * survival_row_dot(&row_derivative, u)
                    * survival_row_dot(&row_derivative, v)
                    * inv_s2
                    * inv_s2;
                add_scaled_row_outer(&mut d2h, &row_derivative, event_scale);
            }
        }

        Ok(d2h)
    }

    /// Per-observation gradients of the unpenalized survival NLL with respect
    /// to each additive offset channel, at the given β.
    ///
    /// Contract (Royston-Parmar, eta = log H(t)):
    ///
    ///   NLL_i(β; o_E, o_X, o_D) = w_i · [
    ///       exp(η1_i) − 1{has_entry}·exp(η0_i)
    ///       − δ_i · (η1_i + log s_i)
    ///   ]
    ///
    /// with η1_i = a1_iᵀβ + o_X\[i\], η0_i = a0_iᵀβ + o_E\[i\],
    ///      s_i  = d_iᵀβ + o_D\[i\].
    ///
    /// The additive offsets enter each of the three η channels linearly, so
    ///   ∂NLL_i/∂o_X\[i\] = w_i · (exp(η1_i) − δ_i)
    ///   ∂NLL_i/∂o_E\[i\] = −w_i · exp(η0_i) · 1{has_entry_interval}
    ///   ∂NLL_i/∂o_D\[i\] = −w_i · δ_i / s_i         (event-row only)
    ///
    /// These three arrays are the sampleweight-scaled residuals used to chain
    /// `∂NLL/∂offset` into `∂NLL/∂θ` via any closed-form `∂offset/∂θ` map
    /// (see `baseline_offset_theta_partials` for parametric baselines). At
    /// converged β*, the envelope theorem on the penalized objective gives
    ///
    ///   d[0.5·(deviance + β*ᵀS_λβ*)] / dθ
    ///     = Σᵢ r_X_i·∂o_X_i/∂θ + r_E_i·∂o_E_i/∂θ + r_D_i·∂o_D_i/∂θ
    ///
    /// exactly (no IFT back-solve required), because β* is a stationary point
    /// of the penalized objective wrt β and the penalty has no θ dependence.
    ///
    /// Rows with `sampleweight[i] ≤ 0` and non-event rows for `r_D` are
    /// returned as exact 0.0 so the output can be dot-producted against a
    /// per-obs baseline-partials array without a mask.
    ///
    /// Structural-monotonicity stabilization on `s_i` (see
    /// `stabilized_structural_derivative`) is applied identically to the
    /// existing `update_state` path so the residual agrees with the
    /// NLL that `update_state` evaluates.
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
    /// forms the β-Hessian from, read in the offset coordinates.
    pub fn offset_channel_derivatives(
        &self,
        beta: &Array1<f64>,
    ) -> Result<(OffsetChannelResiduals, OffsetChannelCurvatures), EstimationError> {
        if beta.len() != self.coefficient_dim() {
            crate::bail_invalid_estim!(
                "survival beta dimension mismatch in offset_channel_derivatives"
            );
        }
        let n = self.nrows();
        let eta_entry = self.entry_dot(beta) + &self.offset_eta_entry;
        let eta_exit = self.exit_dot(beta) + &self.offset_eta_exit;
        let derivative_raw = self.derivative_dot(beta) + &self.offset_derivative_exit;

        let derivative_band = self.predictor_bands(beta).derivative;
        let mut r_exit = Array1::<f64>::zeros(n);
        let mut r_entry = Array1::<f64>::zeros(n);
        let mut r_deriv = Array1::<f64>::zeros(n);
        let mut curvatures = vec![[[0.0_f64; 3]; 3]; n];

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
            let has_entry_interval = !self.entry_at_origin[i];
            let d = f64::from(self.event_target[i]);
            // Phase-1 values matching update_state:
            //   w_exit_i  = w · exp(eta_exit)                    → ∂NLL/∂o_X before − δ·w term
            //   w_entry_i = w · exp(eta_entry) · 1{has_entry}    → matches −∂NLL/∂o_E sign
            let w_exit_i = w * eta_exit[i].exp();
            let w_entry_i = if has_entry_interval {
                w * eta_entry[i].exp()
            } else {
                0.0
            };
            if !w_exit_i.is_finite() {
                crate::bail_invalid_estim!(
                    "offset_channel_derivatives: w*exp(eta_exit)={w_exit_i:.3e} non-finite at row {i}"
                );
            }
            r_exit[i] = w_exit_i - d * w;
            r_entry[i] = -w_entry_i;
            curvatures[i][0][0] = -w_entry_i;
            curvatures[i][1][1] = w_exit_i;
            // Same per-row monotonicity rule as `update_state`: a strictly
            // negative derivative at any observed exit time (event or
            // censored) falsifies S(t); event rows additionally need
            // `deriv > guard` because `1/deriv` enters their score.
            let deriv_raw = derivative_raw[i];
            let (deriv, deriv_slope) = self
                .stabilized_structural_derivative(deriv_raw, derivative_band[i])
                .unwrap_or((deriv_raw, 1.0));
            let mono_floor = self.derivative_floor(d > 0.0, derivative_band[i]);
            if !deriv.is_finite() || deriv < mono_floor || (d > 0.0 && !(deriv > 0.0)) {
                return Err(EstimationError::ParameterConstraintViolation(format!(
                    "offset_channel_derivatives: derivative ≤ numerical guard at row {i}: {deriv:.3e}"
                )));
            }
            if d > 0.0 {
                // The clamp slope zeroes the residual on the floored branch,
                // matching update_state's flat `ln(deriv)` value there.
                let inv_deriv = deriv_slope / deriv;
                r_deriv[i] = -w * d * inv_deriv;
                curvatures[i][2][2] = w * d * inv_deriv * inv_deriv;
            }
        }

        let right = Array1::<f64>::zeros(r_exit.len());
        Ok((
            OffsetChannelResiduals {
                exit: r_exit,
                entry: r_entry,
                derivative: r_deriv,
                right,
            },
            OffsetChannelCurvatures { rows: curvatures },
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

    /// Build an [`InnerSolution`](gam_solve::estimate::reml::reml_outer_engine::InnerSolution) from
    /// the survival working state, suitable for the unified REML/LAML evaluator.
    ///
    /// Evaluate the survival outer objective and gradient via the unified REML/LAML
    /// evaluator, using the canonical assembly module.
    /// Returns `(cost, ∂cost/∂ρ, ∂²cost/∂ρ², resolution)`, where the resolution
    /// is the criterion's round-off band — machine precision times the sum of
    /// the magnitudes of its four additive terms (#2812). The ρ-Hessian is the
    /// evaluator's analytic one when `mode` requests it, assembled from the
    /// provider's second-order drift (#2912).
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
    ) -> Result<(f64, Array1<f64>, gam_problem::HessianValue, f64), EstimationError> {
        use gam_problem::PseudoLogdetMode;
        use gam_solve::estimate::reml::assembly::InnerAssembly;
        use gam_solve::estimate::reml::reml_outer_engine::{
            ConeGradientMotion, ConeNormalizerInput, DenseSpectralOperator, DispersionHandling,
            HessianFactorization,
        };
        use gam_solve::estimate::reml::reparameterized_inner::{
            RawInnerReparamContext, assemble_reparameterized_inner,
        };
        use gam_terms::construction::{
            canonicalize_penalty_specs, precompute_reparam_invariant_from_canonical,
            stable_reparameterizationwith_invariant,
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

        // The Laplace/LAML envelope is defined at a stationary inner mode.
        // Certify that primary precondition before constructing penalty roots,
        // reparameterizing, or factorizing the observed Hessian. An arbitrary
        // off-mode point can also be indefinite, but it is not yet a candidate
        // Laplace mode; reporting or computing the secondary spectral condition
        // first both obscures the root refusal and wastes the expensive setup. A
        // one-step Newton residual surrogate is not an interchangeable
        // criterion when the likelihood Hessian moves with beta: its scalar
        // moving-Hessian response requires higher-order rho derivatives that
        // the survival provider does not emit. Attaching that partial surrogate
        // made the value and gradient different functions at rho=4 (#2491).
        //
        // Certify the active-set-projected KKT condition in the RAW frame. A
        // binding monotonicity constraint contributes r = A^T lambda and must
        // be projected out before the stationarity decision. Once certified,
        // the exact envelope has no residual term; the transformed assembly
        // therefore carries kkt_residual=None deliberately.
        let projected_norm = {
            let raw = state.gradient.clone();
            let projected = match self.monotonicity_linear_constraints() {
                Some(constraints) => {
                    let constraints = ConstraintSet::Dense(constraints);
                    projected_linear_constraint_stationarity_vector(&raw, beta, &constraints)
                        .ok_or_else(|| {
                            EstimationError::InvalidInput(
                                "survival LAML could not project the monotonicity KKT residual"
                                    .to_string(),
                            )
                        })?
                }
                None => raw,
            };
            array1_l2_norm(&projected)
        };
        // Accept exactly what the inner solver certified. `certifies_kkt` is the
        // producer's own convergence predicate on the dimensionless residual
        // `‖g‖/‖g‖_scale`. Re-deriving a different bound here would make this
        // gate disagree with the contract PIRLS was run under, so a mode the
        // solver certified would be refused here, fatally. Same tolerance,
        // same rule, one owner.
        // The residual's own rounding band: the penalty gradient `Σ_k λ_k S_k β_k`
        // accumulated over n rows (it equals the data score at the mode, up to
        // the residual) plus each block's `|λ_k S_k|·|β_k|` over its `p_k + 1`
        // products. A residual inside it is stationary to the digits the
        // arithmetic has; asking for `1e-8` relative below that asks the inner
        // solve for digits it cannot produce (#2668, #2812), and the inner's
        // own certificate — a Newton decrement under the objective's rounding
        // band — is exactly what says so.
        let residual_rounding_band = {
            let mut penalty_gradient_inf = 0.0_f64;
            let mut penalty_band = 0.0_f64;
            for block in &active_penalty_blocks {
                let p_k = block.range.len();
                if p_k == 0 || block.matrix.nrows() != p_k || block.matrix.ncols() != p_k {
                    continue;
                }
                let growth = gam_linalg::roundoff::accumulation_growth(p_k + 1);
                for j in 0..p_k {
                    let mut signed = 0.0_f64;
                    let mut magnitude = 0.0_f64;
                    for l in 0..p_k {
                        let product =
                            block.lambda * block.matrix[[j, l]] * beta[block.range.start + l];
                        signed += product;
                        magnitude += product.abs();
                    }
                    penalty_gradient_inf = penalty_gradient_inf.max(signed.abs());
                    penalty_band = penalty_band.max(growth * magnitude);
                }
            }
            let data_band = gam_linalg::roundoff::accumulation_growth(state.eta.len().max(1))
                * penalty_gradient_inf;
            data_band + penalty_band
        };
        // The inner certificate's other half. P-IRLS mints `Converged` under strict
        // KKT OR an exact Newton decrement inside the objective's rounding band,
        // and this gate re-checked only the gradient half. On a smoothing block
        // railed at a large λ the penalized Hessian is stiff, so a residual the
        // objective cannot act on stays above every gradient band. Measured on
        // the #2705 fixture: ‖Pg‖ = 2.267e-6 (relative 8.061e-8 against 1e-8,
        // band 1.747e-7) with gᵀH⁻¹g = 1.536e-13 against a threshold of
        // 1.730e-10. The solve certified the mode, this gate refused it, and the
        // whole fit was refused with it.
        //
        // The decrement is also what the envelope depends on. The Laplace mode's
        // value error is ½·gᵀH⁻¹g, and each ρ-gradient error gᵀH⁻¹(λ_k S_k β) is
        // at most √(gᵀH⁻¹g)·√((λ_k S_k β)ᵀH⁻¹(λ_k S_k β)), by Cauchy–Schwarz in the
        // H⁻¹ inner product. Both are first order in the decrement, not in ‖g‖.
        // The system and curvature are the ones the solve ran under: the
        // monotonicity rows the projection above uses, and the model's own
        // curvature correction and deviance scale.
        let monotonicity_constraints = self.monotonicity_linear_constraints();
        let decrement = gam_solve::pirls::exact_newton_decrement_evidence(
            state,
            beta,
            monotonicity_constraints.as_ref(),
            PirlsWorkingModel::objective_hessian_matrix_correction(self),
            PirlsWorkingModel::penalized_deviance_scale(self)?,
        );
        let stationary_to_resolution = projected_norm.is_finite()
            && (state.certifies_kkt(projected_norm, SURVIVAL_LAML_STATIONARITY_RELATIVE_TOL)
                || projected_norm <= residual_rounding_band
                || decrement.certifies());
        if !stationary_to_resolution {
            let decrement_note = match decrement.decrement_sq {
                Some(decrement_sq) => format!("{decrement_sq:.3e}"),
                None => "unavailable (the face curvature did not factorize)".to_string(),
            };
            return Err(EstimationError::TrialPointRefused {
                reason: format!(
                    "survival LAML requires a stationary inner mode: projected KKT residual \
                     {projected_norm:.3e} (relative {:.3e}) is not certified by the inner \
                     solver's convergence test at tolerance \
                     {SURVIVAL_LAML_STATIONARITY_RELATIVE_TOL:.3e}, sits above the \
                     residual's own rounding band {residual_rounding_band:.3e}, and its exact \
                     Newton decrement gᵀH⁻¹g = {decrement_note} is above the objective's \
                     rounding threshold {:.3e}; a one-step residual surrogate is not a \
                     differentiable substitute for the Laplace mode",
                    state.relative_gradient_norm(projected_norm),
                    decrement.threshold,
                ),
            });
        }

        // λ_k = e^{ρ_k}, in active-block (== ρ) order. Shared by the joint
        // normalizer and the Wood reparameterization below.
        let lambdas: Vec<f64> = rho.iter().map(|&r| r.exp()).collect();

        // --- Raw penalized Hessian + its LAML logdet mode -------------------
        // Survival LAML is a Laplace approximation at the fitted inner mode.
        // Its observed penalized Hessian must therefore be positive definite on
        // the fitted coefficient space. Delayed entry can make trial Hessians
        // indefinite; such a trial is not a Laplace mode and is refused instead
        // of being converted into a positive-subspace pseudo-objective. The
        // exact positive spectrum is also the full IFT system for beta_rho, so
        // value, trace, and mode response now use one Hessian (#2491).
        let h_dense = state.hessian.to_dense();

        // --- Raw per-block penalties, embedded p×p, in ρ order --------------
        // Feeds the joint pseudo-logdet `log|Σ_k λ_k S_k|₊` (frame-invariant,
        // computed INSIDE the reparam helper from these raw blocks — #2331 R7:
        // value/det1/det2 from a single W-factor eigendecomposition, not a
        // per-block sum; blocks may overlap in coefficient range, so the joint
        // normalizer is the real objective, #2331 Finding 3a).
        let s_k_embedded: Vec<Array2<f64>> = active_penalty_blocks
            .iter()
            .map(|b| {
                let mut s = Array2::<f64>::zeros((p, p));
                let (rs, re) = (b.range.start, b.range.end);
                s.slice_mut(ndarray::s![rs..re, rs..re]).assign(&b.matrix);
                s
            })
            .collect();

        // --- Wood (2011) stable reparameterization at the outer LAML seam ---
        // (#2331 Inc 2). Build the orthogonal Q_s from the SAME active penalty
        // set, in ρ order, so `canonical_transformed[k] ↔ ρ[k]`.
        //
        // λ-DEPENDENCE / recompute policy:
        //   * `canonical_penalties` and `reparam_invariant` (the subspace split /
        //     q_pen|q_null basis `qs_base`) depend ONLY on the penalty block
        //     matrices+ranges — λ-INDEPENDENT, fixed across the whole outer loop
        //     (a future WorkingModelSurvival cache can memoize them; see the cost
        //     note in the Inc-2 handoff).
        //   * `stable_reparameterizationwith_invariant` embeds λ = e^{ρ} into
        //     `e_transformed` / `canonical_transformed`, so it MUST be recomputed
        //     at every outer iterate. This is the only λ-dependent piece here.
        //
        // canonicalize_penalty_spec drops a block only when it is numerically
        // rank-0; a λ>0 survival penalty (I-spline 2nd-difference, incl. the
        // rank-deficient nullspace ones) is rank>0, so no active block drops. A
        // drop would desync the transformed penalty coordinates from ρ, so we
        // assert the count is preserved rather than let it slip silently.
        let penalty_specs: Vec<PenaltySpec> = active_penalty_blocks
            .iter()
            .map(|b| PenaltySpec::Block {
                local: b.matrix.clone(),
                col_range: b.range.clone(),
                structure_hint: None,
                op: None,
            })
            .collect();
        let nullspace_dims: Vec<usize> = active_penalty_blocks
            .iter()
            .map(|b| b.nullspace_dim)
            .collect();
        let (canonical_penalties, _canonical_nullspace) = canonicalize_penalty_specs(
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
        let reparam_invariant =
            precompute_reparam_invariant_from_canonical(&canonical_penalties, p)
                .map_err(|e| EstimationError::InvalidInput(e.to_string()))?;
        let reparam = stable_reparameterizationwith_invariant(
            &canonical_penalties,
            &lambdas,
            p,
            &reparam_invariant,
        )
        .map_err(|e| EstimationError::InvalidInput(e.to_string()))?;

        // --- Conjugate the raw inner solution into the Q_s frame ------------
        // H′ = Q_sᵀ H Q_s, β̂′ = Q_sᵀ β̂, the joint logdet triple (value/det1/det2),
        // and the SurvivalDerivProvider conjugated into the transformed frame.
        // The provider is built on the RAW β̂ (it evaluates raw-frame family
        // curvature); the helper wraps it so every consumed trace is invariant.
        let provider = SurvivalDerivProvider::new(self.clone(), beta.clone());
        let ctx = RawInnerReparamContext {
            hessian: &h_dense,
            beta,
            penalties_embedded: &s_k_embedded,
            lambdas: &lambdas,
        };
        let reparam_inner = assemble_reparameterized_inner(
            &ctx,
            Some(Box::new(provider)),
            &reparam,
        )
        .map_err(EstimationError::InvalidInput)?;

        // The inner P-IRLS minimizes on the monotonicity face, so the mode moves
        // only along that face as rho changes. The mode response the LAML
        // gradient differentiates through must be restricted to the same face
        // (`try_tangent_projected_evaluate`), or the gradient is not the derivative
        // of the value whenever a time coefficient binds. The binding rows are
        // the ones carrying a positive multiplier at this mode, the rule the
        // inner certificate's exact decrement above already uses, mapped into
        // the Qs frame as `A·Qs`.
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
                        a: rows.dot(&reparam_inner.qs),
                    })
                })
            }
            None => None,
        };

        let cone_normalizer = monotonicity_constraints
            .as_ref()
            .filter(|_| self.rise_stiffness.is_some())
            .map(|inequalities| {
                std::sync::Arc::new(ConeNormalizerInput {
                    rows: inequalities.a.dot(&reparam_inner.qs),
                    bounds: inequalities.b.clone(),
                    gradient: reparam_inner.qs.t().dot(&state.gradient),
                    // The evaluator reads the motion off the binding face.
                    gradient_motion: ConeGradientMotion::Stationary,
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

        // Hessian operator on the transformed H′. Orthogonal similarity
        // preserves strict positive definiteness and the exact spectrum.
        // An indefinite inner Hessian here is a property of THIS rho, not of the
        // problem: `H_pen = H + S(lambda)`, so a neighbouring lambda adds PSD
        // curvature on a penalized offending direction and the same design
        // evaluates fine. `InvalidInput` is classified FATAL by `is_trial_point_infeasible`,
        // so raising it aborted the entire fit at the first indefinite trial
        // instead of letting the outer lambda-search mark the point infeasible
        // and step away -- on a 6-row delayed-entry design that is the whole
        // difference between a fit and
        //
        //   positive-definite Hessian required for Laplace evaluation:
        //   eigenvalue 0 is -1.034960e-2
        //
        // The sibling refusal 130 lines above already draws this distinction for
        // exactly the same reason (#2531); this call site was left behind. The
        // positive-definiteness REQUIREMENT is unchanged -- a saddle is still not
        // a Laplace mode and is still refused. Only the blast radius of the
        // refusal is corrected.
        let hop = DenseSpectralOperator::from_symmetric_with_mode(
            &reparam_inner.hessian_transformed,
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
        .with_cholesky_logdet(&reparam_inner.hessian_transformed);
        let logdet_forward_error = hop.logdet_forward_error();

        // Penalty coordinates: the per-block TRANSFORMED roots (Q_s frame), the
        // single source of truth for penalty roots there. One coordinate per ρ
        // block, in order (canonical_transformed is built root-by-root from the
        // input penalties, so its order matches ρ). This is exactly the standard
        // lane's `reparam_result.canonical_transformed → to_penalty_coordinate`
        // path (gam-solve reml/objective.rs build_penalty_coords).
        let penalty_coords = reparam
            .canonical_transformed
            .iter()
            .map(|cp| cp.to_penalty_coordinate())
            .collect::<Vec<_>>();

        // `penalty_term` is the full quadratic βᵀSβ (WorkingState contract),
        // which IS the unified evaluator's `penalty_quadratic` (#2301 defect B).
        // It is a scalar and invariant under the orthogonal transform
        // (β′ᵀS′β′ = βᵀSβ), so it carries over unchanged.
        let penalty_quadratic = state.penalty_term;

        let mut result = InnerAssembly {
            cone_normalizer,
            log_likelihood: state.log_likelihood,
            penalty_quadratic,
            beta: reparam_inner.beta_transformed,
            n_observations: self.nrows(),
            hessian_op: std::sync::Arc::new(hop),
            // The survival lane prices its logdet on the operator its inner
            // solve converged against (#2612).
            mode_response_op: None,
            penalty_coords,
            penalty_logdet: reparam_inner.penalty_logdet,
            dispersion: DispersionHandling::Fixed {
                phi: 1.0,
                include_logdet_h: true,
                include_logdet_s: true,
            },
            rho_curvature_scale: 1.0,
            rho_prior: gam_problem::RhoPrior::Flat,
            hessian_logdet_correction: 0.0,
            penalty_subspace_trace: None,
            deriv_provider: reparam_inner.deriv_provider,
            firth: None,
            nullspace_dim: None,
            barrier_config: None,
            ext_coords: Vec::new(),
            ext_coord_pair_fn: None,
            rho_ext_pair_fn: None,
            fixed_drift_deriv: None,
            contracted_psi_second_order: None,
            kkt_residual: None,
            active_constraints,
        }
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

/// Derivative provider that adapts survival third-derivative Hessian corrections
/// to the unified [`HessianDerivativeProvider`](gam_solve::estimate::reml::reml_outer_engine::HessianDerivativeProvider)
/// trait.
///
/// The unified trait supplies `v_k = H^{-1}(A_k beta_hat)` (positive sign),
/// whereas the survival engine's
/// [`survival_hessian_derivative_correction`](WorkingModelSurvival::survival_hessian_derivative_correction)
/// expects `u_k = -v_k`. This provider handles the sign conversion.
pub(crate) struct SurvivalDerivProvider {
    model: WorkingModelSurvival,
    beta: Array1<f64>,
}

impl SurvivalDerivProvider {
    pub(crate) fn new(model: WorkingModelSurvival, beta: Array1<f64>) -> Self {
        Self { model, beta }
    }
}

impl gam_solve::estimate::reml::reml_outer_engine::HessianDerivativeProvider
    for SurvivalDerivProvider
{
    fn hessian_derivative_correction(
        &self,
        v_k: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        // The trait provides v_k = H^{-1}(A_k beta_hat) (positive).
        // The survival method expects u_k = -H^{-1} A_k beta_hat = -v_k.
        let u_k = -v_k;
        match self
            .model
            .survival_hessian_derivative_correction(&self.beta, &u_k)
        {
            Ok(correction) => Ok(Some(correction)),
            Err(e) => Err(e.to_string()),
        }
    }

    /// The outer-Hessian drift for the ρ pair `(k, l)`: `D_β H[u_kl]` plus
    /// `D²_β H[−v_l, −v_k] = D²_β H[v_k, v_l]`, the same two terms the joint
    /// custom-family providers assemble (#2912).
    fn hessian_second_derivative_correction(
        &self,
        v_k: &Array1<f64>,
        v_l: &Array1<f64>,
        u_kl: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let mut correction = self
            .model
            .survival_hessian_derivative_correction(&self.beta, u_kl)
            .map_err(|e| e.to_string())?;
        correction += &self
            .model
            .survival_hessian_second_derivative_correction(&self.beta, v_k, v_l)
            .map_err(|e| e.to_string())?;
        Ok(Some(correction))
    }

    fn has_corrections(&self) -> bool {
        true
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

/// Subject-count threshold below which competing-risks CIF assembly stays on the
/// serial path. The per-row work (a `n_times`-long prefix-sum recurrence with a
/// handful of `exp`/`exp_m1` per element) is cheap, so small panels avoid rayon
/// fan-out overhead; large panels (the #1082 quality-test sizes) amortize it.
///
/// Work bound (#2469): result-invariant. Both sides run `assemble_row` for every
/// subject and collect the rows in index order, so the assembled CIF is identical.
/// When several subjects fail, which one's error comes back can differ.
const COMPETING_RISKS_CIF_PARALLEL_ROW_MIN: usize = 256;

pub fn assemble_competing_risks_cif(
    times: ArrayView1<'_, f64>,
    cumulative_hazard: ArrayView3<'_, f64>,
) -> Result<CompetingRisksCifResult, SurvivalError> {
    let (n_endpoints, n_rows, n_times) = cumulative_hazard.dim();
    if n_endpoints == 0 {
        return Err(SurvivalError::DimensionMismatch);
    }
    let endpoint_hazards = cumulative_hazard
        .axis_iter(Axis(0))
        .map(|view| view.to_owned())
        .collect::<Vec<_>>();
    assemble_competing_risks_cif_from_endpoints(times, &endpoint_hazards).and_then(|result| {
        if result.overall_survival.dim() != (n_rows, n_times) {
            Err(SurvivalError::DimensionMismatch)
        } else {
            Ok(result)
        }
    })
}

/// Aalen-Johansen CIF assembly from per-endpoint cumulative hazards that carry
/// no rounding band.
///
/// Without a band there is no scale on which a decrease could be rounding, so
/// the check is exact: every value must be `>= 0` and every endpoint's
/// cumulative hazard must be nondecreasing along each row, or the assembly is
/// refused with [`SurvivalError::NonMonotoneCumulativeHazard`]. Plateaus
/// (equal consecutive values) are accepted. A producer that knows the rounding
/// of its own evaluations passes it to
/// [`assemble_competing_risks_cif_from_endpoints_with_rounding`] instead.
pub fn assemble_competing_risks_cif_from_endpoints(
    times: ArrayView1<'_, f64>,
    cumulative_hazards: &[Array2<f64>],
) -> Result<CompetingRisksCifResult, SurvivalError> {
    assemble_competing_risks_cif_banded(times, cumulative_hazards, None)
}

/// Aalen-Johansen CIF assembly from per-endpoint cumulative hazards, each entry
/// carrying the producer's certified rounding band.
///
/// `rounding_bands[k][[row, j]] >= 0` bounds `|computed - exact|` for
/// `cumulative_hazards[k][[row, j]]`. The exact cumulative hazard is
/// nondecreasing, so two computed values can read as a decrease only by the
/// sum of their bands. For one row and one endpoint, the value `H_j` is
/// compared with the running maximum `H_m` (the value the recurrence carries
/// forward) and refused when
///
/// ```text
/// H_j - H_m < -(band_j + band_m)      or      H_j < -band_j
/// ```
///
/// A decrease inside the band is clamped to a zero increment. The band is per
/// entry, so whether one subject's curve is accepted never depends on the
/// other subjects in the batch (#3529).
pub fn assemble_competing_risks_cif_from_endpoints_with_rounding(
    times: ArrayView1<'_, f64>,
    cumulative_hazards: &[Array2<f64>],
    rounding_bands: &[Array2<f64>],
) -> Result<CompetingRisksCifResult, SurvivalError> {
    assemble_competing_risks_cif_banded(times, cumulative_hazards, Some(rounding_bands))
}

fn assemble_competing_risks_cif_banded(
    times: ArrayView1<'_, f64>,
    cumulative_hazards: &[Array2<f64>],
    rounding_bands: Option<&[Array2<f64>]>,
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

    if let Some(bands) = rounding_bands {
        if bands.len() != n_endpoints {
            return Err(SurvivalError::DimensionMismatch);
        }
        for band in bands {
            if band.dim() != (n_rows, n_times) {
                return Err(SurvivalError::DimensionMismatch);
            }
            if band.iter().any(|value| !value.is_finite()) {
                return Err(SurvivalError::NonFiniteInput);
            }
            if band.iter().any(|value| *value < 0.0) {
                return Err(SurvivalError::InvalidInput {
                    reason: "competing-risks cumulative-hazard rounding bands must be nonnegative"
                        .to_string(),
                });
            }
        }
    }
    let band_at = |endpoint: usize, row: usize, time_idx: usize| -> f64 {
        rounding_bands.map_or(0.0, |bands| bands[endpoint][[row, time_idx]])
    };
    let mut cif: Vec<Array2<f64>> = (0..n_endpoints)
        .map(|_| Array2::<f64>::zeros((n_rows, n_times)))
        .collect();
    let mut overall_survival = Array2::<f64>::zeros((n_rows, n_times));

    // Per-row CIF assembly. The TIME axis is a sequential prefix-sum recurrence
    // (`previous_*` carry forward across `time_idx`) and MUST stay ordered, so it
    // is left as the inner serial loop. The ROW (subject) axis is fully
    // independent: every `previous_*`/`increments` buffer is allocated fresh per
    // row, no state crosses rows, and each row writes only its own disjoint
    // output slices. The per-row result is byte-identical regardless of which
    // thread runs it, so we fan the outer row loop out over rayon and write the
    // owned per-row buffers back serially in row order (deterministic, bit-exact
    // vs. the serial implementation).
    //
    // `cif_flat` is endpoint-major: `cif_flat[endpoint * n_times + time_idx]`.
    let assemble_row = |row: usize| -> Result<(Vec<f64>, Vec<f64>), SurvivalError> {
        let mut cif_flat = vec![0.0_f64; n_endpoints * n_times];
        let mut surv_row = vec![0.0_f64; n_times];
        let mut previous_cif = vec![0.0_f64; n_endpoints];
        // `previous_cumulative` is the running maximum the recurrence carries
        // forward (it starts at the exact origin `H(0) = 0`, band 0), and
        // `previous_band` is the band of the entry that set it.
        let mut previous_cumulative = vec![0.0_f64; n_endpoints];
        let mut previous_band = vec![0.0_f64; n_endpoints];
        let mut increments = vec![0.0_f64; n_endpoints];
        let mut previous_total_cumulative = 0.0_f64;
        for time_idx in 0..n_times {
            let mut total_increment = 0.0_f64;
            for endpoint in 0..n_endpoints {
                let current = cumulative_hazards[endpoint][[row, time_idx]];
                let band = band_at(endpoint, row, time_idx);
                if current < -band {
                    return Err(SurvivalError::NonMonotoneCumulativeHazard);
                }
                let raw_increment = current - previous_cumulative[endpoint];
                if raw_increment < -(band + previous_band[endpoint]) {
                    return Err(SurvivalError::NonMonotoneCumulativeHazard);
                }
                if raw_increment >= 0.0 {
                    previous_band[endpoint] = band;
                }
                let increment = raw_increment.max(0.0);
                increments[endpoint] = increment;
                total_increment += increment;
                previous_cumulative[endpoint] += increment;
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
            // Derive `S(t)` from the stored cause-specific CIFs at this time so
            // that the competing-risks closure identity
            //   Σ_k F_k(t) + S(t) = 1
            // holds bit-exactly. Computing `S` independently as
            // `exp(-Σ_k H_k(t))` and then comparing against the (clamped, ratio-
            // split) Σ F_k introduces O(machine-eps) closure error because the
            // float increments
            //   ΔF_k = S_left·(1-exp(-ΔH))·ΔH_k/ΔH_total
            // do not sum to `S_left - S_new` bit-exactly. By summing the stored
            // CIFs in the same left-fold order as `slice.iter().sum::<f64>()`
            // and defining `S := 1.0 - Σ F_k`, the IEEE-754 round-trip
            //   (1.0 - f) + f
            // restores the identity for finite f ∈ [0, 1]. The mathematically
            // consistent survival value `exp(-H_total)` is still tracked up to
            // ulp-level precision because the ΔF_k construction matches
            // `S_left - S_new` to leading order.
            let mut fsum_at_t = 0.0_f64;
            for endpoint in 0..n_endpoints {
                fsum_at_t += cif_flat[endpoint * n_times + time_idx];
            }
            surv_row[time_idx] = (1.0_f64 - fsum_at_t).clamp(0.0, 1.0);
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
    fn update(&mut self, beta: &Coefficients) -> Result<WorkingState, EstimationError> {
        self.update_state(beta)
    }

    /// Under left truncation the exact Hessian differs from any positive
    /// definite stepping curvature — the per-row term is
    /// `exp(η_exit)·a₁a₁ᵀ − exp(η_entry)·a₀a₀ᵀ + δ·ddᵀ/s²`, a DIFFERENCE of
    /// positive semidefinite terms — so the exported Laplace curvature must be
    /// certified at β̂ rather than assumed (#2814).
    fn supports_observed_information_curvature(&self) -> bool {
        true
    }

    /// `Observed` is the exact Hessian of the penalized negative log-likelihood,
    /// the matrix the LAML criterion's `log|H|` is taken of, and it is the
    /// inner loop's Newton system at every iterate, definite or not (#3962).
    /// The loop's Newton solves take their direction on the descent curvature
    /// of the block they factorise (`newton_solve::descent_curvature` — the
    /// exact block where it is positive definite, its Gill–Murray modification
    /// otherwise), which is what turned the heterogeneous-entry Weibull cohort
    /// that crawled at `|g| ≈ 1.3` on saddle steps into a converging fit. The
    /// model must not pre-modify the full matrix: doing so was measured to
    /// pollute the free block of the active-set step once the concave direction
    /// was blocked by a structural bound — the full-space floor mixed `+10³` of
    /// curvature into a face whose true curvature was `≈ 0`, and the projected
    /// Newton step crawled at `10⁻⁵`. At the certified mode the loop's export
    /// certifies the inertia of this matrix, and an indefinite answer there is
    /// exported as `InvalidObservedCurvature`, never relabelled.
    ///
    /// `Fisher` is the SAME exact Hessian carrying the `Fisher` label; this
    /// model has no separate expected-information surface.
    fn update_with_curvature(
        &mut self,
        beta: &Coefficients,
        curvature: gam_solve::pirls::HessianCurvatureKind,
    ) -> Result<WorkingState, EstimationError> {
        let mut state = self.update_state(beta)?;
        if curvature == gam_solve::pirls::HessianCurvatureKind::Fisher
            && state.hessian.as_dense().is_some()
        {
            state.hessian_curvature = gam_solve::pirls::HessianCurvatureKind::Fisher;
        }
        Ok(state)
    }
}

/// `rowᵀ direction` for one dense design row of the survival working model.
fn survival_row_dot(row: &[f64], direction: &Array1<f64>) -> f64 {
    row.iter().zip(direction.iter()).map(|(a, b)| a * b).sum::<f64>()
}

/// `target += scale · row rowᵀ` for one dense design row.
fn add_scaled_row_outer(target: &mut Array2<f64>, row: &[f64], scale: f64) {
    for (r, &row_r) in row.iter().enumerate() {
        let scaled = scale * row_r;
        if scaled == 0.0 {
            continue;
        }
        for (c, &row_c) in row.iter().enumerate() {
            target[[r, c]] += scaled * row_c;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array1, Array2, Array3, array, s};

    /// #2937: a fit that stops on a `SurvivalError` raises the class of the
    /// refusal's category, and a cause-specific wrapper raises its source's.
    #[test]
    fn survival_error_failure_categories_2937() {
        use gam_problem::FailureCategory;
        let numerical = || SurvivalError::NumericalFailure {
            reason: "hazard overflow".to_string(),
        };
        let cases = [
            (SurvivalError::DimensionMismatch, FailureCategory::Input),
            (SurvivalError::NonFiniteInput, FailureCategory::Input),
            (SurvivalError::UnsupportedSpec("crude"), FailureCategory::Input),
            (SurvivalError::InvalidIntegrationSetup, FailureCategory::Input),
            (SurvivalError::InvalidTimeGrid, FailureCategory::Input),
            (
                SurvivalError::InvalidInput {
                    reason: "negative weight".to_string(),
                },
                FailureCategory::Input,
            ),
            (
                SurvivalError::EventCodeInvalid {
                    reason: "multi-cause label 3".to_string(),
                },
                FailureCategory::Input,
            ),
            (
                SurvivalError::CauseSpecificDimensionMismatch {
                    reason: "beta length mismatch".to_string(),
                },
                FailureCategory::Invariant,
            ),
            (SurvivalError::NonMonotoneCumulativeHazard, FailureCategory::Numerical),
            (SurvivalError::NonPositiveHazard, FailureCategory::Numerical),
            (numerical(), FailureCategory::Numerical),
            (
                SurvivalError::CauseSpecificBlock {
                    block: 1,
                    source: Box::new(numerical()),
                },
                FailureCategory::Numerical,
            ),
        ];
        for (error, expected) in cases {
            assert_eq!(error.failure_category(), expected, "{error}");
        }
    }

    /// #2900 row 10.3 — the family builds each block's inequality system once, on the
    /// memory governor, and both consumers read it. The constrained solve's rows must be
    /// `[x_derivative ; I_s | 0]` with `b = [floor − offset ; 0]`, and the feasible-step
    /// fraction must equal the ratio test over those explicit rows on a step a row clips.
    #[test]
    fn constraint_system_built_once_matches_the_explicit_rows_2900() {
        let (n, p, structural) = (6usize, 3usize, 2usize);
        let x_derivative =
            Array2::from_shape_fn((n, p), |(i, j)| 0.2 + 0.1 * ((i + 2 * j) % 5) as f64);
        let offset_derivative = Array1::from_shape_fn(n, |i| 0.05 * i as f64);
        let floor = 1.0e-3;
        let block = CauseSpecificRoystonParmarBlock {
            age_entry: Array1::zeros(n),
            age_exit: Array1::ones(n),
            event_target: Array1::from_shape_fn(n, |i| u8::from(i % 2 == 0)),
            sampleweight: Array1::ones(n),
            x_entry: Arc::new(Array2::ones((n, p))),
            x_exit: Arc::new(Array2::ones((n, p))),
            x_derivative: Arc::new(x_derivative.clone()),
            offset_eta_entry: Array1::zeros(n),
            offset_eta_exit: Array1::zeros(n),
            offset_derivative_exit: offset_derivative.clone(),
            derivative_floor: floor,
            structural_time_columns: structural,
        };
        let family =
            CauseSpecificRoystonParmarFamily::new(vec![block]).expect("cause-specific family");
        let spec = crate::custom_family::ParameterBlockSpec {
            name: "time_cause_1".to_string(),
            design: gam_linalg::matrix::DesignMatrix::from(Array2::<f64>::ones((n, p))),
            offset: Array1::zeros(n),
            penalties: Vec::new(),
            nullspace_dims: Vec::new(),
            initial_log_lambdas: Array1::zeros(0),
            initial_beta: None,
            gauge_priority: 0,
            jacobian_callback: None,
            stacked_design: None,
            stacked_offset: None,
        };
        let states = vec![ParameterBlockState {
            beta: array![0.5, 0.4, 0.3],
            eta: Array1::zeros(n),
        }];

        let mut a = Array2::<f64>::zeros((n + structural, p));
        a.slice_mut(s![..n, ..]).assign(&x_derivative);
        for j in 0..structural {
            a[[n + j, j]] = 1.0;
        }
        let mut b = Array1::<f64>::zeros(n + structural);
        for i in 0..n {
            b[i] = floor - offset_derivative[i];
        }
        let Some(ConstraintSet::Dense(shared)) = family
            .block_linear_constraints(&states, 0, &spec)
            .expect("time-block constraints")
        else {
            panic!("the time block must carry explicit rows");
        };
        assert_eq!(shared.a, a, "the solve's rows must be [x_derivative ; I_s | 0]");
        assert_eq!(shared.b, b, "the solve's bounds must be [floor − offset ; 0]");

        let delta = array![-0.9, -0.1, 0.2];
        let explicit = LinearInequalityConstraints { a, b };
        let expected =
            crate::marginal_slope_shared::feasible_step_fraction(&explicit, &states[0].beta, &delta)
                .expect("explicit ratio test");
        let got = family
            .max_feasible_step_size(&states, 0, &delta)
            .expect("family ratio test")
            .expect("a step fraction");
        assert_eq!(got, expected, "the step fraction must come from the same rows");
        assert!(expected < 1.0, "a row must clip this step, got fraction {expected}");
    }

    #[test]
    fn saved_cause_specific_alo_matches_independent_closed_form() {
        let eta_exit = 0.4_f64;
        let eta_entry = -0.3_f64;
        let derivative_exit = 1.7_f64;
        let weight = 2.2_f64;
        let geometry = cause_specific_survival_alo_row_geometry(CauseSpecificSurvivalAloRowInput {
            eta_exit,
            eta_entry,
            derivative_exit,
            prior_weight: weight,
            entry_active: true,
            event: true,
        })
        .expect("valid cause-specific row");
        let expected_nll =
            weight * (eta_exit.exp() - eta_entry.exp() - eta_exit - derivative_exit.ln());
        let expected_score = [
            weight * (eta_exit.exp() - 1.0),
            -weight * eta_entry.exp(),
            -weight / derivative_exit,
        ];
        let expected_hessian = [
            [weight * eta_exit.exp(), 0.0, 0.0],
            [0.0, -weight * eta_entry.exp(), 0.0],
            [0.0, 0.0, weight / derivative_exit.powi(2)],
        ];
        assert!((geometry.negative_log_likelihood - expected_nll).abs() <= 2.0e-14);
        for row in 0..3 {
            assert!((geometry.nll_score[row] - expected_score[row]).abs() <= 2.0e-14);
            for column in 0..3 {
                assert!(
                    (geometry.observed_hessian[row][column] - expected_hessian[row][column]).abs()
                        <= 2.0e-14
                );
            }
        }
        let score_meat = geometry.nll_score[0] * geometry.nll_score[0];
        assert!(
            (geometry.observed_hessian[0][0] - score_meat).abs() > 1.0e-2,
            "survival observed W and empirical score meat C must remain separate"
        );
    }

    /// #932 production single-source parity for the cause-specific Royston-Parmar
    /// derivative tower. The earlier cutover added only a gam-math oracle that
    /// replicated the production `w_exit`/`w_entry`/`w_derivative` weight formulas
    /// verbatim; this module INVOKES production
    /// (`evaluate_cause_specific_block`, `cause_specific_hessian_directional_derivative`,
    /// `cause_specific_hessian_second_directional_derivative`) and pins each
    /// channel against the universal gam-math jet at ≤1e-9, plus an independent
    /// central-difference witness of the live third/fourth against the live lower
    /// order. The generic production program and every specialized channel are
    /// emitted from the same row declaration.
    mod jet_cause_specific_production_parity {
        use super::*;
        use gam_math::jet_tower::{
            program_fourth_contracted, program_row_kernel, program_third_contracted,
        };

        /// A single-row cause-specific block with the design collapsed to the 3×3
        /// identity (`x_exit = e0`, `x_entry = e1`, `x_derivative = e2`, zero
        /// offsets), so β directly parameterises `(η1, η0, s)` and a coefficient
        /// direction IS the predictor-space direction — pinning the per-row
        /// β-space kernels against the jet's predictor-space contractions with no
        /// design projection in the way.
        fn identity_block(w: f64, has_entry: bool, event: bool) -> CauseSpecificRoystonParmarBlock {
            let age_entry = if has_entry { 1.0 } else { 0.0 };
            CauseSpecificRoystonParmarBlock {
                age_entry: array![age_entry],
                age_exit: array![2.0],
                event_target: array![if event { 1u8 } else { 0u8 }],
                sampleweight: array![w],
                x_entry: Arc::new(array![[0.0, 1.0, 0.0]]),
                x_exit: Arc::new(array![[1.0, 0.0, 0.0]]),
                x_derivative: Arc::new(array![[0.0, 0.0, 1.0]]),
                offset_eta_entry: array![0.0],
                offset_eta_exit: array![0.0],
                offset_derivative_exit: array![0.0],
                derivative_floor: 0.0,
                structural_time_columns: 0,
            }
        }

        fn close(hand: f64, jet: f64, tol: f64, label: &str) {
            let band = tol + tol * hand.abs().max(jet.abs());
            assert!(
                (hand - jet).abs() <= band,
                "{label}: hand {hand:+.15e} vs jet {jet:+.15e} (|Δ|={:.3e} band {band:.3e})",
                (hand - jet).abs()
            );
        }

        const JET_TOL: f64 = 1e-9;

        fn run_corner(has_entry: bool, event: bool) {
            // β = (η1, η0, s); s > 0 for the event ln-derivative term.
            let beta = array![0.4_f64, -0.3_f64, 1.3_f64];
            let d_beta = array![0.7_f64, -0.5_f64, 0.6_f64];
            let v_beta = array![-0.2_f64, 0.8_f64, -0.4_f64];
            let w = 1.4_f64;
            let block = identity_block(w, has_entry, event);
            let prog = crate::survival::CauseSpecificRowProgram::new(
                [beta[0], beta[1], beta[2]],
                w,
                has_entry,
                event,
            );
            let label = format!("entry={has_entry} event={event}");

            // ── Value / gradient / Hessian: LIVE evaluate vs jet ──────────────
            let (ll, grad, hess) =
                evaluate_cause_specific_block(&block, &beta).expect("evaluate block");
            let (jet_v, jet_g, jet_h) = program_row_kernel(&prog, 0).expect("jet kernel");
            close(jet_v, -ll, JET_TOL, &format!("{label} value"));
            for a in 0..3 {
                close(jet_g[a], -grad[a], JET_TOL, &format!("{label} grad[{a}]"));
                for b in 0..3 {
                    close(
                        jet_h[a][b],
                        hess[[a, b]],
                        JET_TOL,
                        &format!("{label} H[{a}][{b}]"),
                    );
                }
            }

            // ── Third: LIVE directional derivative vs jet ─────────────────────
            let dh = cause_specific_hessian_directional_derivative(&block, &beta, &d_beta)
                .expect("live third");
            let dir = [d_beta[0], d_beta[1], d_beta[2]];
            let jet_t3 = program_third_contracted(&prog, 0, &dir).expect("jet third");
            for a in 0..3 {
                for b in 0..3 {
                    close(
                        jet_t3[a][b],
                        dh[[a, b]],
                        JET_TOL,
                        &format!("{label} third[{a}][{b}]"),
                    );
                }
            }

            // ── Fourth: LIVE second directional derivative vs jet ─────────────
            let d2h = cause_specific_hessian_second_directional_derivative(
                &block, &beta, &d_beta, &v_beta,
            )
            .expect("live fourth");
            let uu = [d_beta[0], d_beta[1], d_beta[2]];
            let vv = [v_beta[0], v_beta[1], v_beta[2]];
            let jet_t4 = program_fourth_contracted(&prog, 0, &uu, &vv).expect("jet fourth");
            for a in 0..3 {
                for b in 0..3 {
                    close(
                        jet_t4[a][b],
                        d2h[[a, b]],
                        JET_TOL,
                        &format!("{label} fourth[{a}][{b}]"),
                    );
                }
            }

            // ── Independent FD witness (NO jet) ───────────────────────────────
            // ∂_d_beta H via central difference of the LIVE evaluate Hessian.
            let h_fd = 1e-5;
            let bp = &beta + &(&d_beta * h_fd);
            let bm = &beta - &(&d_beta * h_fd);
            let (_, _, hp) = evaluate_cause_specific_block(&block, &bp).expect("evaluate +");
            let (_, _, hm) = evaluate_cause_specific_block(&block, &bm).expect("evaluate -");
            for a in 0..3 {
                for b in 0..3 {
                    let fd = (hp[[a, b]] - hm[[a, b]]) / (2.0 * h_fd);
                    close(dh[[a, b]], fd, 1e-5, &format!("{label} FD third[{a}][{b}]"));
                }
            }
            // ∂_v of the LIVE third (fixed direction d_beta) vs the LIVE fourth.
            let dhp = cause_specific_hessian_directional_derivative(
                &block,
                &bp_along(&beta, &v_beta, h_fd),
                &d_beta,
            )
            .expect("live third +");
            let dhm = cause_specific_hessian_directional_derivative(
                &block,
                &bm_along(&beta, &v_beta, h_fd),
                &d_beta,
            )
            .expect("live third -");
            for a in 0..3 {
                for b in 0..3 {
                    let fd = (dhp[[a, b]] - dhm[[a, b]]) / (2.0 * h_fd);
                    close(
                        d2h[[a, b]],
                        fd,
                        1e-5,
                        &format!("{label} FD fourth[{a}][{b}]"),
                    );
                }
            }
        }

        fn bp_along(beta: &Array1<f64>, v: &Array1<f64>, h: f64) -> Array1<f64> {
            beta + &(v * h)
        }
        fn bm_along(beta: &Array1<f64>, v: &Array1<f64>, h: f64) -> Array1<f64> {
            beta - &(v * h)
        }

        /// The LIVE cause-specific value / gradient / Hessian / third / fourth hand
        /// tower reproduces the universal gam-math jet at ≤1e-9, and the live
        /// third/fourth reproduce an independent central-difference of the live
        /// lower order — across all four (event × entry) corners that gate the
        /// entry and event predictor channels on and off.
        #[test]
        fn cause_specific_live_tower_matches_jet_and_fd() {
            for &has_entry in &[false, true] {
                for &event in &[false, true] {
                    run_corner(has_entry, event);
                }
            }
        }

        #[test]
        fn cause_specific_fifth_information_matches_fourth_fd_979() {
            for has_entry in [false, true] {
                for event in [false, true] {
                    let block = identity_block(0.8, has_entry, event);
                    let beta = array![0.4, -0.3, 1.2];
                    let u = array![0.2, -0.4, 0.3];
                    let v = array![-0.1, 0.5, -0.2];
                    let exact = cause_specific_hessian_third_directional_all_axes(&block, &beta, &u, &v).unwrap();
                    for axis in 0..3 {
                        let h = 1.0e-5;
                        let mut plus = beta.clone();
                        let mut minus = beta.clone();
                        plus[axis] += h;
                        minus[axis] -= h;
                        let fp = cause_specific_hessian_second_directional_derivative(&block, &plus, &u, &v).unwrap();
                        let fm = cause_specific_hessian_second_directional_derivative(&block, &minus, &u, &v).unwrap();
                        for a in 0..3 { for b in 0..3 {
                            let fd = (fp[[a,b]] - fm[[a,b]]) / (2.0*h);
                            assert!((exact[axis][[a,b]] - fd).abs() < 2.0e-8*(1.0+fd.abs()),
                                "entry={has_entry} event={event} axis={axis} row={a} col={b}: exact={} fd={fd}", exact[axis][[a,b]]);
                        }}
                    }
                }
            }
        }

        /// Diagnostic throughput comparison for the cause-specific
        /// Royston-Parmar row. The
        /// production structure-compiled order-2/third/fourth lowerings
        /// ([`cause_specific_row_order2`] / [`cause_specific_row_third_contracted`]
        /// / [`cause_specific_row_fourth_contracted`], all emitted from the one
        /// [`cause_specific_row`] declaration) are timed against the generic
        /// gam-math forward-mode jet tower ([`program_row_kernel`] /
        /// [`program_third_contracted`] / [`program_fourth_contracted`]) — the
        /// generic automatic-differentiation implementation. This is not the
        /// #932 strongest-hand acceptance gate; that independent, semantically
        /// identical comparison lives in `cause_specific_codegen_perf`.
        /// The third/fourth contracted directional channels feed the live
        /// exact-Newton HVP (`exact_newton_hessian_*directional_derivative`), so
        /// timing only order-2 left the higher-order production jets unmeasured.
        /// Emits the generic-tower time over production time per derivative
        /// channel.
        ///
        /// The batch mixes all four (entry × event) activity corners with distinct
        /// per-row predictors, so the optimizer cannot hoist the pure row call out
        /// of the sweep, and the finite checksum over every returned channel keeps
        /// the whole sweep live without `std::hint::black_box`.
        #[test]
        fn release_measure_cause_specific_vs_generic_tower_diagnostic() {
            use gam_math::paired_timing::{SpeedGate, paired_interleaved};

            const ROWS: usize = 512;
            let mut rows: Vec<([f64; 3], f64, bool, bool)> = Vec::with_capacity(ROWS);
            for idx in 0..ROWS {
                let f = idx as f64;
                let eta_exit = 1.6 * (f * 0.17 + 0.3).sin() - 0.4 * (f * 0.09).cos();
                let eta_entry = 1.1 * (f * 0.13 + 0.7).cos() + 0.35 * (f * 0.05).sin();
                // Strictly positive spline derivative for the event ln-derivative term.
                let derivative = 0.5 + 0.45 * (f * 0.31 + 0.2).sin().abs();
                let weight = 0.6 + 0.4 * (f * 0.07 + 1.0).sin().abs();
                let entry_active = idx % 2 == 0;
                let event = (idx / 2) % 2 == 0;
                rows.push((
                    [eta_exit, eta_entry, derivative],
                    weight,
                    entry_active,
                    event,
                ));
            }
            let programs: Vec<crate::survival::CauseSpecificRowProgram> = rows
                .iter()
                .map(|&(primary, weight, entry_active, event)| {
                    crate::survival::CauseSpecificRowProgram::new(
                        primary,
                        weight,
                        entry_active,
                        event,
                    )
                })
                .collect();
            // Distinct per-row contraction directions for the third/fourth
            // channels, kept off the primary axes so no direction degenerates.
            let dir_u: Vec<[f64; 3]> = (0..ROWS)
                .map(|idx| {
                    let f = idx as f64;
                    [
                        0.7 * (f * 0.23 + 0.4).cos() - 0.2 * (f * 0.03).sin(),
                        -0.6 * (f * 0.29 + 0.1).sin() + 0.25 * (f * 0.15).cos(),
                        0.5 * (f * 0.19 + 0.6).cos() - 0.3 * (f * 0.08).sin(),
                    ]
                })
                .collect();
            let dir_v: Vec<[f64; 3]> = (0..ROWS)
                .map(|idx| {
                    let f = idx as f64;
                    [
                        -0.5 * (f * 0.21 + 0.9).sin() + 0.3 * (f * 0.06).cos(),
                        0.8 * (f * 0.27 + 0.5).cos() - 0.15 * (f * 0.04).sin(),
                        0.4 * (f * 0.13 + 0.3).sin() - 0.2 * (f * 0.11).cos(),
                    ]
                })
                .collect();

            // Warm both paths and pin equal V/G/H plus equal contracted
            // third/fourth so each timed pair measures equal work.
            for (idx, (row, program)) in rows.iter().zip(programs.iter()).enumerate() {
                let (primary, weight, entry_active, event) = *row;
                let atom = cause_specific_row_order2(
                    primary[0],
                    primary[1],
                    primary[2],
                    weight,
                    entry_active,
                    event,
                );
                let (tower_value, tower_gradient, tower_hessian) =
                    program_row_kernel(program, 0).expect("tower warm kernel");
                close(
                    atom.value(),
                    tower_value,
                    JET_TOL,
                    "release-measure value parity",
                );
                let production_gradient = atom.gradient();
                for a in 0..3 {
                    close(
                        production_gradient[a],
                        tower_gradient[a],
                        JET_TOL,
                        "release-measure gradient parity",
                    );
                    for b in 0..3 {
                        close(
                            atom.hessian_at(a, b),
                            tower_hessian[a][b],
                            JET_TOL,
                            "release-measure hessian parity",
                        );
                    }
                }
                let production_third = cause_specific_row_third_contracted(
                    primary[0],
                    primary[1],
                    primary[2],
                    weight,
                    entry_active,
                    event,
                    &dir_u[idx],
                );
                let tower_third =
                    program_third_contracted(program, 0, &dir_u[idx]).expect("tower warm third");
                let production_fourth = cause_specific_row_fourth_contracted(
                    primary[0],
                    primary[1],
                    primary[2],
                    weight,
                    entry_active,
                    event,
                    &dir_u[idx],
                    &dir_v[idx],
                );
                let tower_fourth = program_fourth_contracted(program, 0, &dir_u[idx], &dir_v[idx])
                    .expect("tower warm fourth");
                for a in 0..3 {
                    for b in 0..3 {
                        close(
                            production_third[a][b],
                            tower_third[a][b],
                            JET_TOL,
                            "release-measure third parity",
                        );
                        close(
                            production_fourth[a][b],
                            tower_fourth[a][b],
                            JET_TOL,
                            "release-measure fourth parity",
                        );
                    }
                }
            }

            // Speed contract, release profile only (`SpeedGate::open` documents
            // why): on every channel the structure-compiled lowering must beat
            // the generic tower it specialises. One arm call is one sweep over
            // the batch; the nudge perturbs each row's exit predictor, so no
            // sweep is loop-invariant across calls. The generic tower reads
            // its row from the program, which is why its exit predictor is
            // nudged through the fold instead.
            if cfg!(debug_assertions) {
                return;
            }
            let mut gate = SpeedGate::open("CAUSE-SPECIFIC-RELEASE-932");
            let reps = 15usize;
            let sweeps = 20usize;
            let order2 = paired_interleaved(
                reps,
                sweeps,
                0x9320_CA05_0002,
                |nudge| {
                    let mut checksum = 0.0_f64;
                    for &(primary, weight, entry_active, event) in &rows {
                        let atom = cause_specific_row_order2(
                            primary[0] + nudge,
                            primary[1],
                            primary[2],
                            weight,
                            entry_active,
                            event,
                        );
                        checksum += atom.value() + atom.gradient()[0] + atom.hessian_at(0, 0);
                    }
                    checksum
                },
                |nudge| {
                    let mut checksum = nudge;
                    for program in &programs {
                        let (value, gradient, hessian) =
                            program_row_kernel(program, 0).expect("tower kernel");
                        checksum += value + gradient[0] + hessian[0][0];
                    }
                    checksum
                },
            );
            gate.faster(
                &format!("channel=order2 rows={ROWS}"),
                &order2,
                "production",
                "generic_tower",
            );
            let third = paired_interleaved(
                reps,
                sweeps,
                0x9320_CA05_0003,
                |nudge| {
                    let mut checksum = 0.0_f64;
                    for (idx, &(primary, weight, entry_active, event)) in rows.iter().enumerate() {
                        let mut direction = dir_u[idx];
                        direction[0] += nudge;
                        let third = cause_specific_row_third_contracted(
                            primary[0],
                            primary[1],
                            primary[2],
                            weight,
                            entry_active,
                            event,
                            &direction,
                        );
                        checksum += third[0][0] + third[0][1] + third[1][1];
                    }
                    checksum
                },
                |nudge| {
                    let mut checksum = 0.0_f64;
                    for (idx, program) in programs.iter().enumerate() {
                        let mut direction = dir_u[idx];
                        direction[0] += nudge;
                        let third = program_third_contracted(program, 0, &direction)
                            .expect("tower third kernel");
                        checksum += third[0][0] + third[0][1] + third[1][1];
                    }
                    checksum
                },
            );
            gate.faster(
                &format!("channel=third rows={ROWS}"),
                &third,
                "production",
                "generic_tower",
            );
            let fourth = paired_interleaved(
                reps,
                sweeps,
                0x9320_CA05_0004,
                |nudge| {
                    let mut checksum = 0.0_f64;
                    for (idx, &(primary, weight, entry_active, event)) in rows.iter().enumerate() {
                        let mut direction = dir_u[idx];
                        direction[0] += nudge;
                        let fourth = cause_specific_row_fourth_contracted(
                            primary[0],
                            primary[1],
                            primary[2],
                            weight,
                            entry_active,
                            event,
                            &direction,
                            &dir_v[idx],
                        );
                        checksum += fourth[0][0] + fourth[0][1] + fourth[1][1];
                    }
                    checksum
                },
                |nudge| {
                    let mut checksum = 0.0_f64;
                    for (idx, program) in programs.iter().enumerate() {
                        let mut direction = dir_u[idx];
                        direction[0] += nudge;
                        let fourth = program_fourth_contracted(program, 0, &direction, &dir_v[idx])
                            .expect("tower fourth kernel");
                        checksum += fourth[0][0] + fourth[0][1] + fourth[1][1];
                    }
                    checksum
                },
            );
            gate.faster(
                &format!("channel=fourth rows={ROWS}"),
                &fourth,
                "production",
                "generic_tower",
            );
            gate.finish();
        }
    }

    #[test]
    fn competing_risks_cif_constant_hazard_matches_closed_form() {
        let times = array![0.0, 2.0, 5.0, 10.0];
        let disease_rates = [0.12, 0.06];
        let death_rates = [0.05, 0.02];
        let cumulative = Array3::from_shape_fn((2, 2, times.len()), |(endpoint, row, time_idx)| {
            let rate = if endpoint == 0 {
                disease_rates[row]
            } else {
                death_rates[row]
            };
            rate * times[time_idx]
        });

        let result =
            assemble_competing_risks_cif(times.view(), cumulative.view()).expect("assemble CIF");

        for row in 0..2 {
            let total_rate = disease_rates[row] + death_rates[row];
            for time_idx in 0..times.len() {
                let failure = 1.0 - (-total_rate * times[time_idx]).exp();
                let expected_disease = disease_rates[row] / total_rate * failure;
                let expected_death = death_rates[row] / total_rate * failure;
                assert!((result.cif[0][[row, time_idx]] - expected_disease).abs() < 1e-12);
                assert!((result.cif[1][[row, time_idx]] - expected_death).abs() < 1e-12);
                assert!(
                    (result.cif[0][[row, time_idx]]
                        + result.cif[1][[row, time_idx]]
                        + result.overall_survival[[row, time_idx]]
                        - 1.0)
                        .abs()
                        < 1e-12
                );
            }
        }
    }

    #[test]
    fn competing_risks_cif_rejects_nonmonotone_hazards() {
        let times = array![0.0, 1.0, 2.0];
        let cumulative = Array3::from_shape_vec((1, 1, 3), vec![0.0, 0.2, 0.1]).expect("shape");
        let err = assemble_competing_risks_cif(times.view(), cumulative.view())
            .expect_err("nonmonotone cumulative hazard should be rejected");
        assert!(matches!(err, SurvivalError::NonMonotoneCumulativeHazard));
    }

    /// #3529: whether a row's decrease is refused depends only on that row's
    /// own values and bands. Row 0 carries `H ~ 1e3`, row 1 a genuine relative
    /// decrease of `1e-5` at `H ~ 1e-3`. The old batch-wide tolerance
    /// `1e-10 * max|H| = 1e-7` let row 1's `1e-8` decrease through as a zero
    /// increment.
    #[test]
    fn competing_risks_cif_refuses_a_small_row_decrease_beside_a_large_row_3529() {
        let times = array![1.0, 2.0, 3.0];
        let row1_peak = 1.0e-3_f64;
        let row1_after = row1_peak * (1.0 - 1.0e-5);
        let cumulative = vec![array![[500.0, 900.0, 1000.0], [0.5e-3, row1_peak, row1_after]]];
        let err = assemble_competing_risks_cif_from_endpoints(times.view(), &cumulative)
            .expect_err("a 1e-5 relative decrease is not rounding");
        assert!(matches!(err, SurvivalError::NonMonotoneCumulativeHazard));

        // Rounding bands of `8ε|H|` per entry, the scale of an f64 evaluation, sit
        // far below the decrease, so the banded assembly refuses it too.
        let bands = vec![cumulative[0].mapv(|value| 8.0 * f64::EPSILON * value.abs())];
        let err = assemble_competing_risks_cif_from_endpoints_with_rounding(
            times.view(),
            &cumulative,
            &bands,
        )
        .expect_err("a decrease above the entries' rounding bands is refused");
        assert!(matches!(err, SurvivalError::NonMonotoneCumulativeHazard));

        // Removing row 1's decrease leaves row 0 unchanged and assembles.
        let mut monotone = cumulative.clone();
        monotone[0][[1, 2]] = row1_peak;
        assemble_competing_risks_cif_from_endpoints(times.view(), &monotone)
            .expect("nondecreasing rows assemble");
    }

    /// #3529: a decrease within the sum of the two entries' bands is rounding;
    /// it is clamped to a zero increment, so the CIF is flat across it. The
    /// same values without a band are refused, and a decrease just past the
    /// band is refused with it.
    #[test]
    fn competing_risks_cif_clamps_a_decrease_inside_its_rounding_band_3529() {
        let times = array![1.0, 2.0, 3.0, 4.0];
        let peak = 0.25_f64;
        let band_value = 4.0 * f64::EPSILON * peak;
        let dip = peak - band_value;
        let cumulative = vec![array![[0.1, peak, dip, 0.4]], array![[0.05, 0.1, 0.2, 0.3]]];
        let bands: Vec<Array2<f64>> = cumulative
            .iter()
            .map(|hazard| hazard.mapv(|_| band_value))
            .collect();

        let result = assemble_competing_risks_cif_from_endpoints_with_rounding(
            times.view(),
            &cumulative,
            &bands,
        )
        .expect("a decrease inside the rounding band assembles");
        assert!(result.cif[0][[0, 2]] >= result.cif[0][[0, 1]]);
        for time_idx in 0..times.len() {
            let total = result.cif[0][[0, time_idx]]
                + result.cif[1][[0, time_idx]]
                + result.overall_survival[[0, time_idx]];
            assert_eq!(total, 1.0, "closure at time_idx={time_idx}");
        }

        let err = assemble_competing_risks_cif_from_endpoints(times.view(), &cumulative)
            .expect_err("without a band any strict decrease is refused");
        assert!(matches!(err, SurvivalError::NonMonotoneCumulativeHazard));

        let mut past_band = cumulative.clone();
        past_band[0][[0, 2]] = peak - 4.0 * band_value;
        let err = assemble_competing_risks_cif_from_endpoints_with_rounding(
            times.view(),
            &past_band,
            &bands,
        )
        .expect_err("a decrease past both bands is refused");
        assert!(matches!(err, SurvivalError::NonMonotoneCumulativeHazard));

        let mut negative_band = bands.clone();
        negative_band[1][[0, 0]] = -1.0;
        assert!(
            assemble_competing_risks_cif_from_endpoints_with_rounding(
                times.view(),
                &cumulative,
                &negative_band,
            )
            .is_err()
        );
    }

    #[test]
    fn competing_risks_cif_plateaus_and_three_causes_conserve_probability() {
        let times = array![0.0, 1.0, 3.0, 7.0, 12.0];
        let cumulative = Array3::from_shape_vec(
            (3, 2, 5),
            vec![
                // cause 1
                0.0, 0.2, 0.2, 0.5, 1.1, 0.0, 0.0, 0.4, 0.4, 0.9, // cause 2
                0.0, 0.1, 0.3, 0.3, 0.7, 0.0, 0.2, 0.2, 0.8, 0.8, // cause 3
                0.0, 0.0, 0.2, 0.6, 0.6, 0.0, 0.1, 0.5, 0.5, 1.5,
            ],
        )
        .expect("shape");

        let result =
            assemble_competing_risks_cif(times.view(), cumulative.view()).expect("assemble CIF");

        for row in 0..2 {
            for time_idx in 0..times.len() {
                let total_cif = result.cif[0][[row, time_idx]]
                    + result.cif[1][[row, time_idx]]
                    + result.cif[2][[row, time_idx]];
                assert!(
                    (total_cif + result.overall_survival[[row, time_idx]] - 1.0).abs() < 1e-12,
                    "probability mass mismatch at row={row}, time_idx={time_idx}"
                );
                assert!((0.0..=1.0).contains(&result.overall_survival[[row, time_idx]]));
                for cause in 0..3 {
                    assert!((0.0..=1.0).contains(&result.cif[cause][[row, time_idx]]));
                    if time_idx > 0 {
                        assert!(
                            result.cif[cause][[row, time_idx]] + 1e-12
                                >= result.cif[cause][[row, time_idx - 1]],
                            "CIF decreased for cause={cause}, row={row}, time_idx={time_idx}"
                        );
                    }
                }
            }
        }

        // Cause 1 is flat between t=1 and t=3 for row 0, but other causes
        // fail in that interval; its CIF must remain exactly flat.
        assert_eq!(result.cif[0][[0, 1]], result.cif[0][[0, 2]]);
        // All causes are flat between t=3 and t=7 for row 1 except cause 2;
        // causes 1 and 3 must not move.
        assert_eq!(result.cif[0][[1, 2]], result.cif[0][[1, 3]]);
        assert_eq!(result.cif[2][[1, 2]], result.cif[2][[1, 3]]);
    }

    #[test]
    fn competing_risks_cif_rejects_bad_time_grids_and_nonfinite_hazards() {
        let cumulative = Array3::zeros((2, 1, 2));

        for times in [array![0.0, 0.0], array![1.0, 0.5], array![-1.0, 1.0]] {
            let err = assemble_competing_risks_cif(times.view(), cumulative.view())
                .expect_err("bad time grid should be rejected");
            assert!(matches!(err, SurvivalError::InvalidTimeGrid));
        }

        let times = array![0.0, 1.0];
        let nonfinite = Array3::from_shape_vec((1, 1, 2), vec![0.0, f64::NAN]).expect("shape");
        let err = assemble_competing_risks_cif(times.view(), nonfinite.view())
            .expect_err("nonfinite hazard should be rejected");
        assert!(matches!(err, SurvivalError::NonFiniteInput));
    }

    #[test]
    fn competing_risks_cif_extreme_hazards_remain_bounded() {
        let times = array![0.0, 1.0, 2.0];
        let cumulative =
            Array3::from_shape_vec((2, 1, 3), vec![0.0, 500.0, 1000.0, 0.0, 250.0, 1000.0])
                .expect("shape");

        let result =
            assemble_competing_risks_cif(times.view(), cumulative.view()).expect("assemble CIF");

        for value in result
            .cif
            .iter()
            .flat_map(|m| m.iter())
            .chain(result.overall_survival.iter())
        {
            assert!(value.is_finite());
            assert!((0.0..=1.0).contains(value));
        }
        assert!((result.cif[0][[0, 2]] + result.cif[1][[0, 2]] - 1.0).abs() < 1e-12);
        assert_eq!(result.overall_survival[[0, 2]], 0.0);
    }

    fn toy_penalties() -> PenaltyBlocks {
        let s = array![[2.0, 0.5], [0.5, 3.0]];
        PenaltyBlocks::new(vec![PenaltyBlock {
            matrix: s,
            lambda: 1.7,
            range: 1..3,
            nullspace_dim: 0,
        }])
    }

    fn survival_inputs<'a>(
        age_entry: &'a Array1<f64>,
        age_exit: &'a Array1<f64>,
        event_target: &'a Array1<u8>,
        event_competing: &'a Array1<u8>,
        sampleweight: &'a Array1<f64>,
        x_entry: &'a Array2<f64>,
        x_exit: &'a Array2<f64>,
        x_derivative: &'a Array2<f64>,
    ) -> SurvivalEngineInputs<'a> {
        SurvivalEngineInputs {
            age_entry: age_entry.view(),
            age_exit: age_exit.view(),
            event_target: event_target.view(),
            event_competing: event_competing.view(),
            sampleweight: sampleweight.view(),
            x_entry: x_entry.view(),
            x_exit: x_exit.view(),
            x_derivative: x_derivative.view(),
            monotonicity_constraint_rows: None,
            monotonicity_constraint_offsets: None,
        }
    }

    fn survival_model_with_offsets(
        inputs: SurvivalEngineInputs<'_>,
        offsets: Option<SurvivalBaselineOffsets<'_>>,
        penalties: PenaltyBlocks,
        monotonicity: SurvivalMonotonicityPenalty,
        spec: SurvivalSpec,
    ) -> Result<WorkingModelSurvival, SurvivalError> {
        WorkingModelSurvival::from_engine_inputswith_offsets(
            inputs,
            offsets,
            penalties,
            monotonicity,
            spec,
        )
    }

    #[test]
    fn penaltyhessian_matchesgradient_jacobian() {
        let penalties = toy_penalties();
        let beta = array![10.0, -0.3, 1.2, 7.0];

        let grad = penalties.gradient(&beta);
        let h = penalties.hessian(beta.len());
        let b_block = beta.slice(s![1..3]).to_owned();
        let expected = 1.7 * array![[2.0, 0.5], [0.5, 3.0]].dot(&b_block);

        assert!((grad[1] - expected[0]).abs() < 1e-12);
        assert!((grad[2] - expected[1]).abs() < 1e-12);
        assert!((h[[1, 1]] - 1.7 * 2.0).abs() < 1e-12);
        assert!((h[[1, 2]] - 1.7 * 0.5).abs() < 1e-12);
        assert!((h[[2, 1]] - 1.7 * 0.5).abs() < 1e-12);
        assert!((h[[2, 2]] - 1.7 * 3.0).abs() < 1e-12);
    }

    #[test]
    fn penaltygradient_matches_deviance_finite_difference() {
        let penalties = toy_penalties();
        let beta = array![10.0, -0.3, 1.2, 7.0];
        let grad = penalties.gradient(&beta);
        let eps = 1e-7;

        for idx in 0..beta.len() {
            let mut plus = beta.clone();
            let mut minus = beta.clone();
            plus[idx] += eps;
            minus[idx] -= eps;
            let fd = (penalties.deviance(&plus) - penalties.deviance(&minus)) / (2.0 * eps);
            assert_eq!(
                grad[idx].signum(),
                fd.signum(),
                "gradient/deviance sign mismatch at idx={idx}: grad={} fd={fd}",
                grad[idx]
            );
            assert!(
                (grad[idx] - fd).abs() < 1e-6,
                "gradient/deviance mismatch at idx={idx}: grad={} fd={fd}",
                grad[idx]
            );
        }
    }


    /// An event at a time where the structural hazard derivative is exactly zero
    /// has a likelihood of `−∞`: the row's derivative predictor is `0` with no
    /// rounding accumulated, so its band is `0` and the band clamp reports a value
    /// of `0`. `update_state` must refuse it as a typed constraint violation
    /// instead of forming `ln 0` and `0/0`. A censored row with the same zero
    /// derivative stays feasible, because its likelihood never takes the
    /// derivative's logarithm.
    #[test]
    fn event_at_zero_structural_derivative_is_a_typed_refusal_not_nan() {
        let age_entry = array![0.0_f64];
        let age_exit = array![1.0_f64];
        let event_competing = array![0u8];
        let sampleweight = array![1.0_f64];
        let x_entry = array![[1.0_f64, 0.0]];
        let x_exit = array![[1.0_f64, 0.0]];
        let x_derivative = array![[0.0_f64, 0.0]];
        let beta = array![-0.2_f64, 0.4];
        let build = |event_target: &Array1<u8>| {
            survival_model_with_offsets(
                survival_inputs(
                    &age_entry,
                    &age_exit,
                    event_target,
                    &event_competing,
                    &sampleweight,
                    &x_entry,
                    &x_exit,
                    &x_derivative,
                ),
                None,
                PenaltyBlocks::new(Vec::new()),
                SurvivalMonotonicityPenalty { tolerance: 0.0 },
                SurvivalSpec::Net,
            )
            .expect("model build")
        };
        let event_model = build(&array![1u8]);
        match event_model.update_state(&beta) {
            Err(EstimationError::ParameterConstraintViolation(message)) => assert!(
                message.contains("row 0"),
                "the refusal must name the event row: {message}"
            ),
            other => assert!(
                false,
                "an event at a zero structural derivative must be a typed refusal, got {:?}",
                other.map(|state| state.deviance)
            ),
        }
        let censored_model = build(&array![0u8]);
        let state = censored_model
            .update_state(&beta)
            .expect("a censored row at a zero structural derivative is feasible");
        assert!(state.deviance.is_finite(), "deviance {}", state.deviance);
    }

    /// A structural model on the time block `[log(t/(1+t)), log(1+t)]`, whose
    /// columns sum to `log t`, with an intercept in column 2 and a covariate in
    /// column 3. The derivative offset `0.1/t` leaves the block a slope of `0.9`
    /// in `log t`. The last row has weight zero, and its derivative offset is
    /// off that curve. `eta_offset_shift` moves every predictor offset.
    fn log_time_block_model(
        age_entry: Array1<f64>,
        event_target: Array1<u8>,
        structural: bool,
        eta_offset_shift: f64,
    ) -> WorkingModelSurvival {
        let age_exit = array![1.4_f64, 1.0, 2.0, 1.1, 40.0];
        let event_competing = Array1::<u8>::zeros(5);
        let sampleweight = array![1.0_f64, 2.5, 0.7, 1.3, 0.0];
        let covariate = array![0.4_f64, -1.1, 0.8, 0.2, 3.0];
        let mut x_entry = Array2::<f64>::zeros((5, 4));
        let mut x_exit = Array2::<f64>::zeros((5, 4));
        let mut x_derivative = Array2::<f64>::zeros((5, 4));
        for i in 0..5 {
            let entry = age_entry[i].max(1e-8);
            let exit = age_exit[i];
            x_entry.row_mut(i).assign(&array![
                (entry / (1.0 + entry)).ln(),
                entry.ln_1p(),
                1.0,
                covariate[i]
            ]);
            x_exit.row_mut(i).assign(&array![
                (exit / (1.0 + exit)).ln(),
                exit.ln_1p(),
                1.0,
                covariate[i]
            ]);
            x_derivative[[i, 0]] = 1.0 / (exit * (1.0 + exit));
            x_derivative[[i, 1]] = 1.0 / (1.0 + exit);
        }
        let o_entry = array![0.2_f64, 0.0, 0.1, 0.05, 0.3] + eta_offset_shift;
        let o_exit = array![0.4_f64, 0.5, 0.7, 0.3, 0.9] + eta_offset_shift;
        let mut o_deriv = age_exit.mapv(|t| 0.1 / t);
        o_deriv[4] = 0.5;
        let mut model = survival_model_with_offsets(
            survival_inputs(
                &age_entry,
                &age_exit,
                &event_target,
                &event_competing,
                &sampleweight,
                &x_entry,
                &x_exit,
                &x_derivative,
            ),
            Some(SurvivalBaselineOffsets {
                eta_entry: o_entry.view(),
                eta_exit: o_exit.view(),
                derivative_exit: o_deriv.view(),
            }),
            PenaltyBlocks::new(Vec::new()),
            SurvivalMonotonicityPenalty { tolerance: 0.0 },
            SurvivalSpec::Net,
        )
        .expect("model build");
        if structural {
            model
                .set_structural_monotonicity(true, 2)
                .expect("structural monotonicity");
        }
        model
    }

    /// The exponential-baseline start gives the log cumulative hazard a unit
    /// slope in `log t`, and its level is the one where the model's own gradient
    /// is zero in the intercept. The zero-weight row, an event with a long
    /// exposure and its own derivative offset, moves neither. A common predictor
    /// offset that would overflow or underflow `exp` moves only the level
    /// (#4589).
    #[test]
    fn exponential_baseline_start_is_a_unit_log_time_slope_at_its_stationary_level_4589() {
        for eta_offset_shift in [0.0, -744.0, 800.0] {
            let model = log_time_block_model(
                array![0.5, 0.0, 0.3, 0.9, 0.2],
                array![1u8, 1u8, 0u8, 1u8, 1u8],
                true,
                eta_offset_shift,
            );
            assert!(model.has_delayed_entry());
            let start = model.exponential_baseline_start(2).expect("start");
            assert!((start[0] - 0.9).abs() < 1e-9, "a[0]={:.12e}", start[0]);
            assert!((start[1] - 0.9).abs() < 1e-9, "a[1]={:.12e}", start[1]);
            assert_eq!(start[3], 0.0);
            let state = model.update_state(&start).expect("state");
            assert!(
                state.gradient[2].abs() < 1e-9,
                "intercept gradient at the start, offset shift {eta_offset_shift}: {:.3e}",
                state.gradient[2]
            );
        }
    }

    #[test]
    fn exponential_baseline_start_needs_a_structural_block_an_intercept_and_an_event_4589() {
        let entry = array![0.5, 0.0, 0.3, 0.9, 0.2];
        let events = array![1u8, 1u8, 0u8, 1u8, 1u8];
        let structural = log_time_block_model(entry.clone(), events.clone(), true, 0.0);
        // Column 1 is in the time block and column 4 does not exist.
        assert!(structural.exponential_baseline_start(1).is_none());
        assert!(structural.exponential_baseline_start(4).is_none());
        assert!(
            log_time_block_model(entry.clone(), events, false, 0.0)
                .exponential_baseline_start(2)
                .is_none()
        );
        // The only event left is on the zero-weight row.
        assert!(
            log_time_block_model(entry, array![0u8, 0u8, 0u8, 0u8, 1u8], true, 0.0)
                .exponential_baseline_start(2)
                .is_none()
        );
    }

    /// A delayed entry on a zero-weight row is not in the likelihood (#4589).
    #[test]
    fn delayed_entry_counts_weighted_rows_only_4589() {
        let events = array![1u8, 1u8, 0u8, 1u8, 1u8];
        assert!(
            !log_time_block_model(array![0.0, 0.0, 0.0, 0.0, 0.2], events.clone(), true, 0.0)
                .has_delayed_entry()
        );
        assert!(
            log_time_block_model(array![0.0, 0.0, 0.3, 0.0, 0.0], events, true, 0.0)
                .has_delayed_entry()
        );
    }

    /// The delayed-entry objective's β-gradient and β-Hessian are the
    /// derivatives of the deviance `update_state` reports — checked by central
    /// differences on a fixture with a genuine entry interval, since the
    /// left-truncation Hessian is the one term the right-censored tests never
    /// exercise (#2814).
    #[test]
    fn delayed_entry_gradient_and_hessian_match_finite_differences_2814() {
        let age_entry = array![0.5_f64, 0.0, 0.3, 0.9];
        let age_exit = array![1.4_f64, 1.0, 2.0, 1.1];
        let event_target = array![1u8, 1u8, 0u8, 1u8];
        let event_competing = array![0u8, 0u8, 0u8, 0u8];
        let sampleweight = array![1.0_f64, 2.5, 0.7, 1.3];
        let rows = age_entry.len();
        let mut x_entry = Array2::<f64>::zeros((rows, 2));
        let mut x_exit = Array2::<f64>::zeros((rows, 2));
        let mut x_derivative = Array2::<f64>::zeros((rows, 2));
        for i in 0..rows {
            x_entry[[i, 0]] = 1.0;
            x_entry[[i, 1]] = age_entry[i].max(1e-8).ln();
            x_exit[[i, 0]] = 1.0;
            x_exit[[i, 1]] = age_exit[i].ln();
            x_derivative[[i, 1]] = 1.0 / age_exit[i];
        }
        let o_entry = array![0.2_f64, 0.0, 0.1, 0.05];
        let o_exit = array![0.4_f64, 0.5, 0.7, 0.3];
        let o_deriv = array![0.3_f64, 0.8, 0.5, 0.6];
        let penalties = PenaltyBlocks::new(Vec::new());
        let mono = SurvivalMonotonicityPenalty { tolerance: 1e-8 };
        let model = survival_model_with_offsets(
            survival_inputs(
                &age_entry,
                &age_exit,
                &event_target,
                &event_competing,
                &sampleweight,
                &x_entry,
                &x_exit,
                &x_derivative,
            ),
            Some(SurvivalBaselineOffsets {
                eta_entry: o_entry.view(),
                eta_exit: o_exit.view(),
                derivative_exit: o_deriv.view(),
            }),
            penalties,
            mono,
            SurvivalSpec::Net,
        )
        .expect("model build");
        let beta = array![-0.7_f64, 0.6];
        let state = model.update_state(&beta).expect("state");
        let objective = |b: &Array1<f64>| 0.5 * model.update_state(b).expect("state").deviance;
        let gradient = |b: &Array1<f64>| model.update_state(b).expect("state").gradient;
        let h = 1e-5;
        for j in 0..beta.len() {
            let mut plus = beta.clone();
            let mut minus = beta.clone();
            plus[j] += h;
            minus[j] -= h;
            let fd = (objective(&plus) - objective(&minus)) / (2.0 * h);
            assert!(
                (state.gradient[j] - fd).abs() <= 1e-6 * (1.0 + fd.abs()),
                "∂(½ deviance)/∂β[{j}]: analytic={:.9e} fd={:.9e}",
                state.gradient[j],
                fd
            );
            let fd_row = (gradient(&plus) - gradient(&minus)) / (2.0 * h);
            let hessian = state.hessian.as_dense().expect("dense hessian");
            for k in 0..beta.len() {
                assert!(
                    (hessian[[k, j]] - fd_row[k]).abs() <= 1e-5 * (1.0 + fd_row[k].abs()),
                    "∂²(½ deviance)/∂β[{k}]∂β[{j}]: analytic={:.9e} fd={:.9e}",
                    hessian[[k, j]],
                    fd_row[k]
                );
            }
        }
    }

    /// `D²_β H[u, v]` is the derivative of the first-order Hessian drift along
    /// `v`: central differences of the analytic `D_β H[u]` on the delayed-entry
    /// fixture, which carries entry, exit and event rows (#2912).
    #[test]
    fn survival_hessian_second_derivative_matches_central_difference_of_first_2912() {
        let age_entry = array![0.5_f64, 0.0, 0.3, 0.9];
        let age_exit = array![1.4_f64, 1.0, 2.0, 1.1];
        let event_target = array![1u8, 1u8, 0u8, 1u8];
        let event_competing = array![0u8, 0u8, 0u8, 0u8];
        let sampleweight = array![1.0_f64, 2.5, 0.7, 1.3];
        let rows = age_entry.len();
        let mut x_entry = Array2::<f64>::zeros((rows, 2));
        let mut x_exit = Array2::<f64>::zeros((rows, 2));
        let mut x_derivative = Array2::<f64>::zeros((rows, 2));
        for i in 0..rows {
            x_entry[[i, 0]] = 1.0;
            x_entry[[i, 1]] = age_entry[i].max(1e-8).ln();
            x_exit[[i, 0]] = 1.0;
            x_exit[[i, 1]] = age_exit[i].ln();
            x_derivative[[i, 1]] = 1.0 / age_exit[i];
        }
        let o_entry = array![0.2_f64, 0.0, 0.1, 0.05];
        let o_exit = array![0.4_f64, 0.5, 0.7, 0.3];
        let o_deriv = array![0.3_f64, 0.8, 0.5, 0.6];
        let model = survival_model_with_offsets(
            survival_inputs(
                &age_entry,
                &age_exit,
                &event_target,
                &event_competing,
                &sampleweight,
                &x_entry,
                &x_exit,
                &x_derivative,
            ),
            Some(SurvivalBaselineOffsets {
                eta_entry: o_entry.view(),
                eta_exit: o_exit.view(),
                derivative_exit: o_deriv.view(),
            }),
            PenaltyBlocks::new(Vec::new()),
            SurvivalMonotonicityPenalty { tolerance: 1e-8 },
            SurvivalSpec::Net,
        )
        .expect("model build");
        let beta = array![-0.7_f64, 0.6];
        let u = array![0.3_f64, -0.2];
        let v = array![-0.15_f64, 0.25];
        let analytic = model
            .survival_hessian_second_derivative_correction(&beta, &u, &v)
            .expect("second-order drift");
        let h = 1e-5;
        let plus = model
            .survival_hessian_derivative_correction(&(&beta + &(&v * h)), &u)
            .expect("first-order drift at beta + h v");
        let minus = model
            .survival_hessian_derivative_correction(&(&beta - &(&v * h)), &u)
            .expect("first-order drift at beta - h v");
        let fd = (plus - minus) / (2.0 * h);
        assert!(
            analytic.iter().any(|value| value.abs() > 1e-3),
            "the fixture must exercise a non-zero second-order drift: {analytic:?}"
        );
        for r in 0..beta.len() {
            for c in 0..beta.len() {
                assert!(
                    (analytic[[r, c]] - fd[[r, c]]).abs() <= 1e-6 * (1.0 + fd[[r, c]].abs()),
                    "D²H[u, v][{r},{c}]: analytic={:.9e} fd={:.9e}",
                    analytic[[r, c]],
                    fd[[r, c]]
                );
            }
        }
    }

    /// The survival LAML ρ-Hessian is the derivative of its ρ-gradient: central
    /// differences of the analytic gradient, each side at its own certified
    /// inner mode, on the delayed-entry fixture with one penalty per
    /// coefficient so the mixed ρ-drift is exercised (#2912).
    #[test]
    fn survival_laml_rho_hessian_matches_central_difference_of_rho_gradient_2912() {
        let age_entry = array![0.5_f64, 0.0, 0.3, 0.9];
        let age_exit = array![1.4_f64, 1.0, 2.0, 1.1];
        let event_target = array![1u8, 1u8, 0u8, 1u8];
        let event_competing = array![0u8, 0u8, 0u8, 0u8];
        let sampleweight = array![1.0_f64, 2.5, 0.7, 1.3];
        let rows = age_entry.len();
        let mut x_entry = Array2::<f64>::zeros((rows, 2));
        let mut x_exit = Array2::<f64>::zeros((rows, 2));
        let mut x_derivative = Array2::<f64>::zeros((rows, 2));
        for i in 0..rows {
            x_entry[[i, 0]] = 1.0;
            x_entry[[i, 1]] = age_entry[i].max(1e-8).ln();
            x_exit[[i, 0]] = 1.0;
            x_exit[[i, 1]] = age_exit[i].ln();
            x_derivative[[i, 1]] = 1.0 / age_exit[i];
        }
        let o_entry = array![0.2_f64, 0.0, 0.1, 0.05];
        let o_exit = array![0.4_f64, 0.5, 0.7, 0.3];
        let o_deriv = array![0.3_f64, 0.8, 0.5, 0.6];
        let ridge = |range: std::ops::Range<usize>| PenaltyBlock {
            matrix: array![[1.0_f64]],
            lambda: 1.0,
            range,
            nullspace_dim: 0,
        };
        let model = survival_model_with_offsets(
            survival_inputs(
                &age_entry,
                &age_exit,
                &event_target,
                &event_competing,
                &sampleweight,
                &x_entry,
                &x_exit,
                &x_derivative,
            ),
            Some(SurvivalBaselineOffsets {
                eta_entry: o_entry.view(),
                eta_exit: o_exit.view(),
                derivative_exit: o_deriv.view(),
            }),
            PenaltyBlocks::new(vec![ridge(0..1), ridge(1..2)]),
            SurvivalMonotonicityPenalty { tolerance: 1e-8 },
            SurvivalSpec::Net,
        )
        .expect("model build");
        let options = gam_solve::pirls::WorkingModelPirlsOptions {
            max_iterations: 400,
            convergence_tolerance: crate::survival::SURVIVAL_LAML_STATIONARITY_RELATIVE_TOL,
            max_step_halving: 40,
            firth_bias_reduction: false,
            coefficient_lower_bounds: None,
            linear_constraints: None,
            initial_lm_lambda: None,
        };
        let laml = |rho: &Array1<f64>, mode: gam_problem::EvalMode| {
            let mut candidate = model.clone();
            candidate
                .set_penalty_lambdas(&[rho[0].exp(), rho[1].exp()])
                .expect("penalty lambdas");
            let summary = gam_solve::pirls::runworking_model_pirls(
                &mut candidate,
                gam_problem::Coefficients::new(array![-0.7_f64, 0.6]),
                &options,
                None,
            )
            .expect("inner solve");
            assert!(
                summary.status.is_converged(),
                "inner solve at rho={rho:?} ended {:?}",
                summary.status
            );
            let beta = summary.beta.as_ref().to_owned();
            let state = candidate.update_state(&beta).expect("state");
            candidate
                .unified_lamlobjective_and_rhogradient(&beta, &state, rho, mode)
                .expect("survival LAML")
        };
        let rho = array![0.3_f64, -0.4];
        let (_, _, hessian, _) = laml(&rho, gam_problem::EvalMode::ValueGradientHessian);
        let hessian = hessian
            .materialize_dense()
            .expect("rho-Hessian materializes")
            .expect("the rho-Hessian was requested");
        assert!(
            hessian.iter().any(|value| value.abs() > 1e-3),
            "the fixture must exercise a non-zero rho-Hessian: {hessian:?}"
        );
        let h = 1e-4;
        for j in 0..rho.len() {
            let mut plus = rho.clone();
            let mut minus = rho.clone();
            plus[j] += h;
            minus[j] -= h;
            let (_, gradient_plus, _, _) = laml(&plus, gam_problem::EvalMode::ValueAndGradient);
            let (_, gradient_minus, _, _) = laml(&minus, gam_problem::EvalMode::ValueAndGradient);
            let fd = (gradient_plus - gradient_minus) / (2.0 * h);
            for k in 0..rho.len() {
                assert!(
                    (hessian[[k, j]] - fd[k]).abs() <= 1e-4 * (1.0 + fd[k].abs()),
                    "∂²LAML/∂ρ[{k}]∂ρ[{j}]: analytic={:.9e} fd={:.9e}",
                    hessian[[k, j]],
                    fd[k]
                );
            }
        }
    }

    #[test]
    fn offset_channel_residuals_match_central_fd_of_nll() {
        // Three observations: two events (non-origin entry and origin entry)
        // and one censored row. This exercises every nonzero channel at least
        // once: r_exit from all rows, r_entry only from the first (has entry
        // interval), r_derivative only from events.
        let age_entry = array![0.5_f64, 0.0, 0.3];
        let age_exit = array![1.4_f64, 1.0, 2.0];
        let event_target = array![1u8, 1u8, 0u8];
        let event_competing = array![0u8, 0u8, 0u8];
        let sampleweight = array![1.0_f64, 2.5, 0.7];
        let x_entry = array![
            [1.0, age_entry[0].ln()],
            [1.0, age_entry[1].max(1e-8).ln()],
            [1.0, age_entry[2].ln()]
        ];
        let x_exit = array![
            [1.0, age_exit[0].ln()],
            [1.0, age_exit[1].ln()],
            [1.0, age_exit[2].ln()]
        ];
        let x_derivative = array![
            [0.0, 1.0 / age_exit[0]],
            [0.0, 1.0 / age_exit[1]],
            [0.0, 1.0 / age_exit[2]]
        ];
        // Baseline offsets chosen so η_entry, η_exit, s are all comfortably
        // away from overflow / monotonicity-violation boundaries.
        let o_entry = array![0.2_f64, 0.0, 0.1];
        let o_exit = array![0.4_f64, 0.5, 0.7];
        let o_deriv = array![0.3_f64, 0.8, 0.5];
        let penalties = PenaltyBlocks::new(Vec::new());
        let mono = SurvivalMonotonicityPenalty { tolerance: 1e-8 };
        let beta = array![-0.7_f64, 0.6];

        let build = |o_e: &Array1<f64>, o_x: &Array1<f64>, o_d: &Array1<f64>| {
            survival_model_with_offsets(
                survival_inputs(
                    &age_entry,
                    &age_exit,
                    &event_target,
                    &event_competing,
                    &sampleweight,
                    &x_entry,
                    &x_exit,
                    &x_derivative,
                ),
                Some(SurvivalBaselineOffsets {
                    eta_entry: o_e.view(),
                    eta_exit: o_x.view(),
                    derivative_exit: o_d.view(),
                }),
                penalties.clone(),
                mono,
                SurvivalSpec::Net,
            )
            .expect("model build")
        };

        let base = build(&o_entry, &o_exit, &o_deriv);
        let resid = base
            .offset_channel_residuals(&beta)
            .expect("offset residuals");
        assert_eq!(resid.exit.len(), 3);
        assert_eq!(resid.entry.len(), 3);
        assert_eq!(resid.derivative.len(), 3);

        // NLL equals half the deviance returned by update_state; that is the
        // exact unpenalized loss whose offset partials r_{X,E,D} encode.
        let nll = |m: &WorkingModelSurvival| 0.5 * m.update_state(&beta).expect("state").deviance;
        let h = 1e-6;

        // Row 1 (origin entry, event=1) has no entry interval, so r_entry[1]
        // must be exactly 0. Row 2 (censored) has r_deriv[2] exactly 0. Check
        // those identities before FD comparison on the nonzero elements.
        assert_eq!(resid.entry[1], 0.0);
        assert_eq!(resid.derivative[2], 0.0);

        for i in 0..3 {
            // exit channel: perturb o_exit[i] alone.
            {
                let mut op = o_exit.clone();
                let mut om = o_exit.clone();
                op[i] += h;
                om[i] -= h;
                let fd = (nll(&build(&o_entry, &op, &o_deriv))
                    - nll(&build(&o_entry, &om, &o_deriv)))
                    / (2.0 * h);
                assert!(
                    (resid.exit[i] - fd).abs() < 1e-6,
                    "∂NLL/∂o_X[{i}]: analytic={:.6e} fd={:.6e}",
                    resid.exit[i],
                    fd
                );
            }
            // entry channel: only row 0 has an entry interval; for rows with
            // entry_at_origin the offset contributes nothing to NLL and FD
            // must also be exactly 0 to numerical precision.
            {
                let mut op = o_entry.clone();
                let mut om = o_entry.clone();
                op[i] += h;
                om[i] -= h;
                let fd = (nll(&build(&op, &o_exit, &o_deriv))
                    - nll(&build(&om, &o_exit, &o_deriv)))
                    / (2.0 * h);
                assert!(
                    (resid.entry[i] - fd).abs() < 1e-6,
                    "∂NLL/∂o_E[{i}]: analytic={:.6e} fd={:.6e}",
                    resid.entry[i],
                    fd
                );
            }
            // derivative channel: only event rows contribute.
            {
                let mut op = o_deriv.clone();
                let mut om = o_deriv.clone();
                op[i] += h;
                om[i] -= h;
                let fd = (nll(&build(&o_entry, &o_exit, &op))
                    - nll(&build(&o_entry, &o_exit, &om)))
                    / (2.0 * h);
                assert!(
                    (resid.derivative[i] - fd).abs() < 1e-6,
                    "∂NLL/∂o_D[{i}]: analytic={:.6e} fd={:.6e}",
                    resid.derivative[i],
                    fd
                );
            }
        }
    }

    /// #3201: the survival baseline search's exact profile θ-Hessian against
    /// central differences of its envelope θ-gradient, each re-solved at its
    /// own inner optimum `β̂(θ)`, on a Gompertz baseline with delayed entry,
    /// censoring and weights. The bar is read off the differences: the gap
    /// between the `h` and `2h` differences (their truncation is a third of
    /// it) plus the gradient's accumulation rounding amplified by `1/(2h)`.
    #[test]
    fn baseline_profile_theta_hessian_matches_central_differences_of_its_gradient_3201() {
        use crate::survival::{
            SurvivalBaselineTarget, baseline_chain_rule_gradient, baseline_offset_theta_jets,
            evaluate_survival_baseline, survival_baseline_config_from_theta,
        };
        use gam_linalg::faer_ndarray::FaerCholesky;
        let n = 48usize;
        let age_entry =
            Array1::from_shape_fn(n, |i| if i % 3 == 0 { 0.0 } else { 0.1 + 0.013 * i as f64 });
        let age_exit =
            Array1::from_shape_fn(n, |i| 0.9 + 0.06 * i as f64 + 0.35 * ((i * 7) % 5) as f64);
        let event_target = Array1::from_shape_fn(n, |i| u8::from(i % 4 != 1));
        let event_competing = Array1::<u8>::zeros(n);
        let sampleweight = Array1::from_shape_fn(n, |i| 0.5 + 0.25 * (i % 5) as f64);
        let x_exit = Array2::from_shape_fn((n, 2), |(i, j)| {
            if j == 0 { 1.0 } else { ((i * 13) % 11) as f64 / 11.0 - 0.5 }
        });
        let x_entry = x_exit.clone();
        let x_derivative = Array2::<f64>::zeros((n, 2));
        let mono = SurvivalMonotonicityPenalty { tolerance: 1e-8 };
        // The inner optimum at θ, to rounding, with the model it lives on.
        let solve = |theta: &Array1<f64>| {
            let cfg = survival_baseline_config_from_theta(SurvivalBaselineTarget::Gompertz, theta)
                .expect("gompertz chart");
            let offsets = |age: f64| evaluate_survival_baseline(age, &cfg).expect("baseline");
            let o_entry = age_entry.mapv(|age| if age > 0.0 { offsets(age).0 } else { 0.0 });
            let o_exit = age_exit.mapv(|age| offsets(age).0);
            let o_deriv = age_exit.mapv(|age| offsets(age).1);
            let model = survival_model_with_offsets(
                survival_inputs(
                    &age_entry,
                    &age_exit,
                    &event_target,
                    &event_competing,
                    &sampleweight,
                    &x_entry,
                    &x_exit,
                    &x_derivative,
                ),
                Some(SurvivalBaselineOffsets {
                    eta_entry: o_entry.view(),
                    eta_exit: o_exit.view(),
                    derivative_exit: o_deriv.view(),
                }),
                PenaltyBlocks::new(Vec::new()),
                mono,
                SurvivalSpec::Net,
            )
            .expect("model build");
            let mut beta = Array1::<f64>::zeros(2);
            for _ in 0..100 {
                let state = model.update_state(&beta).expect("state");
                let step = state
                    .hessian
                    .to_dense()
                    .cholesky(faer::Side::Lower)
                    .expect("convex inner problem")
                    .solvevec(&state.gradient);
                beta -= &step;
                if step.iter().all(|v| v.abs() <= f64::EPSILON * (1.0 + beta[0].abs())) {
                    break;
                }
            }
            (model, beta, cfg)
        };
        let gradient = |theta: &Array1<f64>| -> (Array1<f64>, Array1<f64>) {
            let (model, beta, cfg) = solve(theta);
            let residuals = model.offset_channel_residuals(&beta).expect("residuals");
            let g = baseline_chain_rule_gradient(
                age_entry.view(),
                age_exit.view(),
                age_exit.view(),
                &cfg,
                &residuals,
            )
            .expect("gradient")
            .expect("gompertz has θ");
            // The gradient's operand magnitudes, per coordinate.
            let mut magnitude = Array1::<f64>::zeros(theta.len());
            for i in 0..n {
                let (exit, _) = baseline_offset_theta_jets(age_exit[i], &cfg).expect("jets");
                for k in 0..theta.len() {
                    magnitude[k] += (residuals.exit[i] * exit[k].0).abs()
                        + (residuals.derivative[i] * exit[k].1).abs();
                    if residuals.entry[i] != 0.0 {
                        let (entry, _) =
                            baseline_offset_theta_jets(age_entry[i], &cfg).expect("jets");
                        magnitude[k] += (residuals.entry[i] * entry[k].0).abs();
                    }
                }
            }
            (g, magnitude)
        };
        let theta = ndarray::array![0.3_f64.ln(), 0.4];
        let (model, beta, cfg) = solve(&theta);
        let hessian = model
            .baseline_profile_theta_hessian(&beta, None, |age| baseline_offset_theta_jets(age, &cfg))
            .expect("profile Hessian");
        let step = 1e-4;
        let difference = |k: usize, h: f64| {
            let mut up = theta.clone();
            up[k] += h;
            let mut down = theta.clone();
            down[k] -= h;
            let ((g_up, m_up), (g_down, m_down)) = (gradient(&up), gradient(&down));
            ((&g_up - &g_down) / (2.0 * h), (&m_up + &m_down) / (2.0 * h))
        };
        let growth = gam_linalg::roundoff::accumulation_growth(n + beta.len());
        for k in 0..theta.len() {
            let (near, magnitude) = difference(k, step);
            let (far, _) = difference(k, 2.0 * step);
            for l in 0..theta.len() {
                let band = (far[l] - near[l]).abs() + growth * magnitude[l];
                eprintln!(
                    "[3201-SURV-HESS] ({l},{k}) analytic={:.12e} difference={:.12e} band={band:.3e}",
                    hessian[[l, k]],
                    near[l]
                );
                assert!(
                    (hessian[[l, k]] - near[l]).abs() <= band,
                    "profile θ-Hessian entry ({l},{k}): analytic {} vs central difference {} \
                     (at 2h: {}), band {band:e}",
                    hessian[[l, k]],
                    near[l],
                    far[l]
                );
            }
        }
    }

    #[test]
    fn offset_channel_residuals_respect_zero_sampleweight() {
        let age_entry = array![1.0_f64, 2.0];
        let age_exit = array![2.0_f64, 3.5];
        let event_target = array![1u8, 1u8];
        let event_competing = array![0u8, 0u8];
        let sampleweight = array![0.0_f64, 1.2]; // row 0 is excluded by weight
        let x_entry = array![[1.0, age_entry[0].ln()], [1.0, age_entry[1].ln()]];
        let x_exit = array![[1.0, age_exit[0].ln()], [1.0, age_exit[1].ln()]];
        let x_derivative = array![[0.0, 1.0 / age_exit[0]], [0.0, 1.0 / age_exit[1]]];
        let penalties = PenaltyBlocks::new(Vec::new());
        let mono = SurvivalMonotonicityPenalty { tolerance: 1e-8 };
        let beta = array![-1.0_f64, 0.8];

        let model = survival_model_with_offsets(
            survival_inputs(
                &age_entry,
                &age_exit,
                &event_target,
                &event_competing,
                &sampleweight,
                &x_entry,
                &x_exit,
                &x_derivative,
            ),
            Some(SurvivalBaselineOffsets {
                eta_entry: array![0.0_f64, 0.1].view(),
                eta_exit: array![0.0_f64, 0.2].view(),
                derivative_exit: array![0.0_f64, 0.1].view(),
            }),
            penalties,
            mono,
            SurvivalSpec::Net,
        )
        .expect("model");
        let r = model.offset_channel_residuals(&beta).expect("resid");
        // Row 0 (sampleweight=0) must contribute zero in every channel.
        assert_eq!(r.exit[0], 0.0);
        assert_eq!(r.entry[0], 0.0);
        assert_eq!(r.derivative[0], 0.0);
        // Row 1 must still carry a nonzero exit-channel residual.
        assert!(r.exit[1] != 0.0);
    }

    #[test]
    fn derivative_offset_must_clear_nonstructural_monotonicity_threshold() {
        let age_entry = array![1.0_f64];
        let age_exit = array![2.0_f64];
        let event_target = array![1u8];
        let event_competing = array![0u8];
        let sampleweight = array![1.0];
        let x_entry = array![[1.0, 0.0]];
        let x_exit = array![[1.0, 0.0]];
        let x_derivative = array![[0.0, 0.0]];
        let penalties = PenaltyBlocks::new(Vec::new());
        let monotonicity = SurvivalMonotonicityPenalty { tolerance: 3.0 };
        let eta_entry_offset = array![0.0];
        let eta_exit_offset = array![0.0];
        let derivative_offset_below_guard = array![2.0];
        let derivative_offset_above_guard = array![3.1];
        let offsets_below_guard = SurvivalBaselineOffsets {
            eta_entry: eta_entry_offset.view(),
            eta_exit: eta_exit_offset.view(),
            derivative_exit: derivative_offset_below_guard.view(),
        };
        let offsets_above_guard = SurvivalBaselineOffsets {
            eta_entry: eta_entry_offset.view(),
            eta_exit: eta_exit_offset.view(),
            derivative_exit: derivative_offset_above_guard.view(),
        };

        let model_below_guard = survival_model_with_offsets(
            survival_inputs(
                &age_entry,
                &age_exit,
                &event_target,
                &event_competing,
                &sampleweight,
                &x_entry,
                &x_exit,
                &x_derivative,
            ),
            Some(offsets_below_guard),
            penalties.clone(),
            monotonicity,
            SurvivalSpec::Net,
        )
        .expect("construct model with derivative offset below guard");
        let err = model_below_guard
            .update_state(&array![0.0, 0.0])
            .expect_err("derivative offset below guard should be rejected");
        let err_text = err.to_string();
        assert!(
            err_text.contains("d_eta/dt=2.000e0") && err_text.contains("tolerance=3.000e0"),
            "expected derivative guard rejection to report the offset-driven derivative: {err_text}"
        );

        let model_above_guard = survival_model_with_offsets(
            survival_inputs(
                &age_entry,
                &age_exit,
                &event_target,
                &event_competing,
                &sampleweight,
                &x_entry,
                &x_exit,
                &x_derivative,
            ),
            Some(offsets_above_guard),
            penalties,
            SurvivalMonotonicityPenalty { tolerance: 3.0 },
            SurvivalSpec::Net,
        )
        .expect("construct model with derivative offset above guard");
        let state = model_above_guard
            .update_state(&array![0.0, 0.0])
            .expect("derivative offset above guard should remain feasible");
        assert!(state.deviance.is_finite());
    }

    #[test]
    fn structural_monotonicity_rejects_negative_derivative_offsets() {
        let age_entry = array![1.0_f64];
        let age_exit = array![2.0_f64];
        let event_target = array![1u8];
        let event_competing = array![0u8];
        let sampleweight = array![1.0];
        let x_entry = array![[0.0]];
        let x_exit = array![[0.2]];
        let x_derivative = array![[1.0]];
        let eta_entry = array![0.0];
        let eta_exit = array![0.0];
        let derivative_exit = array![-1e-3];
        let offsets = SurvivalBaselineOffsets {
            eta_entry: eta_entry.view(),
            eta_exit: eta_exit.view(),
            derivative_exit: derivative_exit.view(),
        };

        let mut model = survival_model_with_offsets(
            survival_inputs(
                &age_entry,
                &age_exit,
                &event_target,
                &event_competing,
                &sampleweight,
                &x_entry,
                &x_exit,
                &x_derivative,
            ),
            Some(offsets),
            PenaltyBlocks::new(Vec::new()),
            SurvivalMonotonicityPenalty { tolerance: 0.0 },
            SurvivalSpec::Net,
        )
        .expect("construct structural survival model");
        let err = model
            .set_structural_monotonicity(true, 1)
            .expect_err("negative derivative offsets must be rejected");
        assert!(
            err.to_string()
                .contains("structural monotonicity requires nonnegative derivative offsets"),
            "unexpected error: {err}"
        );
    }

    /// The predictor rounding bands are `γ_{p+1}·magnitude`, the Higham bound of a
    /// length-`p` dot product plus its offset. They used to multiply `γ_{p+1}` by `u`
    /// a second time, so every band was `~u²·magnitude` and each monotonicity and
    /// increment guard compared against zero.
    #[test]
    fn predictor_bands_are_the_accumulation_growth_of_the_predictor_magnitude() {
        // p = 2 columns, row magnitudes exact in binary:
        //   exit  |3·10| + |−4·5| + |7|  = 57
        //   entry |1·10| + |2·5|  + |−2| = 22
        //   deriv |1·10| + |0·5|  + |50| = 60
        let age_entry = array![1.0_f64];
        let age_exit = array![2.0_f64];
        let event_target = array![1u8];
        let event_competing = array![0u8];
        let sampleweight = array![1.0];
        let x_entry = array![[1.0, 2.0]];
        let x_exit = array![[3.0, -4.0]];
        let x_derivative = array![[1.0, 0.0]];
        let eta_entry = array![-2.0];
        let eta_exit = array![7.0];
        let derivative_exit = array![50.0];
        let offsets = SurvivalBaselineOffsets {
            eta_entry: eta_entry.view(),
            eta_exit: eta_exit.view(),
            derivative_exit: derivative_exit.view(),
        };
        let mut model = survival_model_with_offsets(
            survival_inputs(
                &age_entry,
                &age_exit,
                &event_target,
                &event_competing,
                &sampleweight,
                &x_entry,
                &x_exit,
                &x_derivative,
            ),
            Some(offsets),
            PenaltyBlocks::new(Vec::new()),
            SurvivalMonotonicityPenalty { tolerance: 0.0 },
            SurvivalSpec::Net,
        )
        .expect("construct structural survival model");
        model
            .set_structural_monotonicity(true, 1)
            .expect("nonnegative derivative design and offsets");
        let beta = array![10.0, 5.0];
        let growth = gam_linalg::roundoff::accumulation_growth(3);
        let PredictorBands {
            exit,
            entry,
            derivative,
        } = model.predictor_bands(&beta);
        for (label, band, magnitude) in [
            ("exit", exit[0], 57.0),
            ("entry", entry[0], 22.0),
            ("derivative", derivative[0], 60.0),
        ] {
            assert!(
                band >= growth * magnitude && band <= 2.0 * growth * magnitude,
                "{label} band {band:.3e} must be γ_3·magnitude = {:.3e}",
                growth * magnitude
            );
        }
        // A structural derivative negative by half the DERIVED band `γ_3·60` is
        // rounding, so the guard resolves it as a flat baseline. The probe value comes
        // from the formula, never from the band under test: a band that is too small
        // would shrink the probe with it and pass.
        let derived_band = growth * 60.0;
        assert_eq!(
            model.stabilized_structural_derivative(-0.5 * derived_band, derivative[0]),
            Some((derivative[0], 0.0)),
            "a derivative inside its band must resolve flat"
        );
        assert_eq!(
            model.stabilized_structural_derivative(-2.0 * derived_band, derivative[0]),
            None,
            "a derivative beyond its band must still be refused"
        );
    }

    /// The sampler's posterior evaluation is the fit's: the value and gradient
    /// `update_state` reports, for the flat and the shared-covariate layouts, with
    /// delayed entry, case weights, offsets and penalties all in force.
    #[test]
    fn log_posterior_and_gradient_is_the_working_state_objective() {
        let n = 23;
        let age_entry = Array1::from_shape_fn(n, |i| if i % 3 == 0 { 0.0 } else { 0.2 + 0.01 * i as f64 });
        let age_exit = Array1::from_shape_fn(n, |i| 0.8 + 0.11 * i as f64);
        let event_target = Array1::from_shape_fn(n, |i| u8::from(i % 2 == 0));
        let event_competing = Array1::<u8>::zeros(n);
        let sampleweight = Array1::from_shape_fn(n, |i| if i == 4 { 0.0 } else { 0.5 + 0.1 * i as f64 });
        let time = |t: f64| [(1.0 + t).ln(), t * t / 10.0];
        let time_entry = Array2::from_shape_fn((n, 2), |(i, j)| time(age_entry[i])[j]);
        let time_exit = Array2::from_shape_fn((n, 2), |(i, j)| time(age_exit[i])[j]);
        let time_derivative = Array2::from_shape_fn((n, 2), |(i, j)| {
            [1.0 / (1.0 + age_exit[i]), age_exit[i] / 5.0][j]
        });
        let covariates = Array2::from_shape_fn((n, 11), |(i, j)| ((i * (j + 2)) as f64).sin());
        let offset_entry = Array1::from_shape_fn(n, |i| -0.3 + 0.02 * i as f64);
        let offset_exit = Array1::from_shape_fn(n, |i| -0.1 + 0.02 * i as f64);
        let offset_derivative = Array1::from_elem(n, 0.05);
        let penalties = || {
            PenaltyBlocks::new(vec![
                PenaltyBlock {
                    matrix: array![[2.0, -1.0], [-1.0, 1.0]],
                    lambda: 0.7,
                    range: 0..2,
                    nullspace_dim: 0,
                },
                PenaltyBlock {
                    matrix: Array2::eye(11),
                    lambda: 1.3,
                    range: 2..13,
                    nullspace_dim: 0,
                },
            ])
        };
        let offsets = || SurvivalBaselineOffsets {
            eta_entry: offset_entry.view(),
            eta_exit: offset_exit.view(),
            derivative_exit: offset_derivative.view(),
        };
        let stack = |time: &Array2<f64>, covariates: &Array2<f64>| {
            ndarray::concatenate(Axis(1), &[time.view(), covariates.view()]).expect("stack")
        };
        let x_entry = stack(&time_entry, &covariates);
        let x_exit = stack(&time_exit, &covariates);
        let x_derivative = stack(&time_derivative, &Array2::zeros((n, 11)));
        let flat = survival_model_with_offsets(
            survival_inputs(
                &age_entry,
                &age_exit,
                &event_target,
                &event_competing,
                &sampleweight,
                &x_entry,
                &x_exit,
                &x_derivative,
            ),
            Some(offsets()),
            penalties(),
            SurvivalMonotonicityPenalty { tolerance: 0.0 },
            SurvivalSpec::Net,
        )
        .expect("flat model");
        let shared = WorkingModelSurvival::from_time_covariate_inputswith_offsets(
            SurvivalTimeCovarInputs {
                age_entry: age_entry.view(),
                age_exit: age_exit.view(),
                event_target: event_target.view(),
                event_competing: event_competing.view(),
                sampleweight: sampleweight.view(),
                time_entry,
                time_exit,
                time_derivative,
                covariates: Arc::new(covariates),
                monotonicity_constraint_rows: None,
                monotonicity_constraint_offsets: None,
            },
            Some(offsets()),
            penalties(),
            SurvivalMonotonicityPenalty { tolerance: 0.0 },
            SurvivalSpec::Net,
        )
        .expect("shared model");
        let beta = Array1::from_shape_fn(13, |j| if j < 2 { 0.4 + j as f64 } else { 0.1 * (j as f64).cos() });
        for model in [&flat, &shared] {
            let state = model.update_state(&beta).expect("working state");
            let mut workspace = model.posterior_workspace();
            let mut gradient = Array1::<f64>::zeros(13);
            // A second evaluation in the same buffers must not see the first.
            for _ in 0..2 {
                let value = model
                    .log_posterior_and_gradient(&beta, &mut workspace, &mut gradient)
                    .expect("log posterior");
                let expected = state.log_likelihood - 0.5 * state.penalty_term;
                assert!((value - expected).abs() <= 1e-12 * expected.abs().max(1.0));
                for (actual, negated) in gradient.iter().zip(&state.gradient) {
                    assert!((actual + negated).abs() <= 1e-11 * negated.abs().max(1.0));
                }
            }
            let mut decreasing = beta.clone();
            decreasing[1] = -5.0;
            assert!(
                model
                    .log_posterior_and_gradient(&decreasing, &mut workspace, &mut gradient)
                    .is_err(),
                "a decreasing cumulative hazard has no posterior density"
            );
        }
    }

    #[test]
    fn monotonicity_constraints_collapse_positive_collinearrows() {
        let a = array![[0.0, 0.5, 0.0], [0.0, 0.25, 0.0], [0.0, 0.125, 0.0]];
        let b = array![1e-8, 1e-8, 1e-8];

        let compressed = compress_positive_collinear_constraints(&a, &b);

        assert_eq!(compressed.a.nrows(), 1);
        assert_eq!(compressed.a.ncols(), 3);
        assert!(compressed.a[[0, 0]].abs() <= 1e-12);
        assert!((compressed.a[[0, 1]] - 1.0).abs() <= 1e-12);
        assert!(compressed.a[[0, 2]].abs() <= 1e-12);
        assert!((compressed.b[0] - 8e-8).abs() <= 1e-18);
    }

    #[test]
    fn monotonicity_constraints_preserve_distinct_directions() {
        let a = array![[1.0, 0.0], [0.0, 1.0], [2.0, 0.0]];
        let b = array![0.2, 0.3, 0.1];

        let compressed = compress_positive_collinear_constraints(&a, &b);

        assert_eq!(compressed.a.nrows(), 2);
        let mut saw_x = false;
        let mut saw_y = false;
        for i in 0..compressed.a.nrows() {
            if (compressed.a[[i, 0]] - 1.0).abs() <= 1e-12 && compressed.a[[i, 1]].abs() <= 1e-12 {
                saw_x = true;
                assert!((compressed.b[i] - 0.2).abs() <= 1e-12);
            }
            if compressed.a[[i, 0]].abs() <= 1e-12 && (compressed.a[[i, 1]] - 1.0).abs() <= 1e-12 {
                saw_y = true;
                assert!((compressed.b[i] - 0.3).abs() <= 1e-12);
            }
        }
        assert!(saw_x);
        assert!(saw_y);
    }

    #[test]
    fn monotonicity_constraints_cluster_near_collinearrows() {
        let a = array![
            [0.0, 0.5, 0.0],
            [0.0, 0.50000000003, 0.0],
            [0.0, 0.49999999997, 0.0]
        ];
        let b = array![1e-8, 1.00000000005e-8, 0.99999999995e-8];

        let compressed = compress_positive_collinear_constraints(&a, &b);

        assert_eq!(compressed.a.nrows(), 1);
        assert_eq!(compressed.a.ncols(), 3);
        assert!(compressed.a[[0, 0]].abs() <= 1e-12);
        assert!((compressed.a[[0, 1]] - 1.0).abs() <= 1e-12);
        assert!(compressed.a[[0, 2]].abs() <= 1e-12);
        assert!((compressed.b[0] - 2.0e-8).abs() <= 1e-18);
    }

    #[test]
    fn monotonicity_constraints_keep_spline_like_near_duplicates_distinct() {
        // Near-duplicate collocation normals are distinct halfspaces: collapsing them
        // to one row with the tightest right-hand side would drop constraints whose
        // normals differ from the kept one, so only bit-identical normalized normals
        // merge.
        let a = array![
            [0.0, 0.401, 0.302, 0.197],
            [0.0, 0.40100000003, 0.30199999998, 0.19700000001],
            [0.0, 0.40099999997, 0.30200000002, 0.19699999999],
            [0.0, 0.125, 0.500, 0.375]
        ];
        let b = array![2.0e-8, 2.00000000004e-8, 1.99999999996e-8, 3.0e-8];

        let compressed = compress_positive_collinear_constraints(&a, &b);

        assert_eq!(compressed.a.nrows(), 4);
        let mut near_duplicate_rhs = Vec::new();
        let mut distinct_face = false;
        for i in 0..compressed.a.nrows() {
            let row = compressed.a.row(i);
            if row[1] > 0.99 && row[2] > 0.7 && row[3] > 0.49 {
                near_duplicate_rhs.push(compressed.b[i]);
            } else {
                distinct_face = true;
                assert!((row[1] - 0.25).abs() <= 1e-12);
                assert!((row[2] - 1.0).abs() <= 1e-12);
                assert!((row[3] - 0.75).abs() <= 1e-12);
                assert!((compressed.b[i] - 6.0e-8).abs() <= 1e-18);
            }
        }
        // Each near-duplicate face keeps its own right-hand side on its own
        // normalization.
        let mut expected = vec![
            2.0e-8 / 0.401,
            2.00000000004e-8 / 0.40100000003,
            1.99999999996e-8 / 0.40099999997,
        ];
        expected.sort_by(f64::total_cmp);
        near_duplicate_rhs.sort_by(f64::total_cmp);
        assert_eq!(near_duplicate_rhs, expected);
        assert!(distinct_face);
    }

    #[test]
    fn compressed_monotonicity_constraints_preserve_uncompressed_feasible_region() {
        let uncompressed_constraints = LinearInequalityConstraints {
            a: array![
                [0.0, 0.5, 0.0],
                [0.0, 1.0 / 3.0, 0.0],
                [0.0, 0.2, 0.0],
                [0.0, 0.125, 0.0]
            ],
            b: Array1::from_elem(4, 1e-8),
        };
        let compressed_constraints = compress_positive_collinear_constraints(
            &uncompressed_constraints.a,
            &uncompressed_constraints.b,
        );

        let candidates = [
            array![0.0, 1e-9, 0.0],
            array![0.0, 4e-8, 0.0],
            array![0.0, 8e-8, 0.0],
            array![0.0, 2e-7, 1.5],
        ];
        for beta in candidates {
            let uncompressed_ok = (0..uncompressed_constraints.a.nrows()).all(|i| {
                uncompressed_constraints.a.row(i).dot(&beta) >= uncompressed_constraints.b[i]
            });
            let compressed_ok = (0..compressed_constraints.a.nrows())
                .all(|i| compressed_constraints.a.row(i).dot(&beta) >= compressed_constraints.b[i]);
            assert_eq!(compressed_ok, uncompressed_ok);
        }
    }

    /// gam#3451: at an interior optimum of an unpenalised survival fit the score
    /// cancels to rounding, so a scale built from that score reads the certificate
    /// as about 1 on a fully converged fit. The scale is the norm of the operands
    /// the score is a difference of; the event operand's intercept entry alone is
    /// the weighted event count, so the scale can never fall below it.
    #[test]
    fn unpenalised_survival_optimum_certifies_on_the_score_operands_3451() {
        let age_entry = Array1::<f64>::zeros(10);
        let age_exit = array![0.3_f64, 0.5, 0.7, 0.9, 1.1, 1.3, 1.6, 1.9, 2.2, 2.5];
        let event_target = array![1u8, 1, 0, 1, 0, 1, 1, 0, 1, 1];
        let event_competing = Array1::<u8>::zeros(10);
        let sampleweight = Array1::<f64>::ones(10);
        let rows = age_exit.len();
        let mut x_entry = Array2::<f64>::zeros((rows, 2));
        let mut x_exit = Array2::<f64>::zeros((rows, 2));
        let mut x_derivative = Array2::<f64>::zeros((rows, 2));
        for i in 0..rows {
            x_exit[[i, 0]] = 1.0;
            x_exit[[i, 1]] = age_exit[i].ln();
            x_derivative[[i, 1]] = 1.0 / age_exit[i];
        }
        // No delayed entry: the entry rows are left at zero.
        x_entry.fill(0.0);
        let model = survival_model_with_offsets(
            survival_inputs(
                &age_entry,
                &age_exit,
                &event_target,
                &event_competing,
                &sampleweight,
                &x_entry,
                &x_exit,
                &x_derivative,
            ),
            None,
            PenaltyBlocks::new(Vec::new()),
            SurvivalMonotonicityPenalty { tolerance: 1e-8 },
            SurvivalSpec::Net,
        )
        .expect("model build");

        // Damped Newton on the (unpenalised) Weibull likelihood to its optimum.
        let mut beta = array![0.0_f64, 1.0];
        for _ in 0..100 {
            let state = model.update_state(&beta).expect("state");
            let h = state.hessian.to_dense();
            let g = &state.gradient;
            let det = h[[0, 0]] * h[[1, 1]] - h[[0, 1]] * h[[1, 0]];
            let step = array![
                (h[[1, 1]] * g[0] - h[[0, 1]] * g[1]) / det,
                (h[[0, 0]] * g[1] - h[[1, 0]] * g[0]) / det,
            ];
            let mut t = 1.0_f64;
            loop {
                let trial = &beta - &(t * &step);
                match model.update_state(&trial) {
                    Ok(next) if next.deviance <= state.deviance => {
                        beta = trial;
                        break;
                    }
                    _ if t < f64::EPSILON => break,
                    _ => t *= 0.5,
                }
            }
        }

        let state = model.update_state(&beta).expect("state at the optimum");
        let g_norm = state.gradient.dot(&state.gradient).sqrt();
        let weighted_events: f64 = event_target
            .iter()
            .zip(sampleweight.iter())
            .map(|(&d, &w)| f64::from(d) * w)
            .sum();
        assert!(
            state.gradient_natural_scale >= weighted_events,
            "the stationarity scale {:.3e} fell below the weighted event count {weighted_events}: \
             it is built from the cancelled score, not from its operands",
            state.gradient_natural_scale
        );
        assert!(
            state.certifies_kkt(g_norm, 1e-12),
            "a converged unpenalised survival fit must certify: |g|={g_norm:.3e}, \
             scale={:.3e}",
            state.gradient_natural_scale
        );
    }
}
