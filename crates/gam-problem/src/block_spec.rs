//! What a family tells the solver about one parameter block: its specification, its Jacobian where
//! that depends on β, its working quantities at the current β, and whether its coefficients may be
//! reparameterised.

use std::ops::Range;
use std::sync::Arc;

use ndarray::{Array1, Array2};

use crate::{LinearInequalityConstraints, PenaltyMatrix};
use gam_linalg::matrix::{DesignMatrix, SymmetricMatrix};

/// The point at which [`BlockEffectiveJacobian::effective_jacobian_at`] linearizes.
///
/// Before the fit, pass `beta` empty or zero and `family_scalars = None`.
pub struct FamilyLinearizationState<'a> {
    pub beta: &'a [f64],
    /// Family scalars that depend on β (e.g. survival marginal-slope's q0, q1, g, c, z), as a
    /// concrete type. Read them with
    /// `state.family_scalars.as_ref().and_then(|a| a.downcast_ref::<T>())`.
    pub family_scalars: Option<Arc<dyn std::any::Any + Send + Sync>>,
    /// Probit frailty scale `s_f = 1/√(1+σ²)`; `1.0` without frailty.
    ///
    /// In the survival marginal-slope families the slope contributes `s_f · g · z` to η. A callback
    /// that depends on g or z reads `s_f` here and does not capture it at construction, so it
    /// follows the outer loop's σ. σ is fixed during an inner fit, so `∂s_f/∂σ` never enters the
    /// β-Jacobian.
    pub probit_frailty_scale: f64,
}

/// How a parameter block moves the stacked linear predictor at a given β: `J(β) = ∂η/∂β_block`, of
/// shape `(n_rows · n_outputs) × p_block`.
///
/// Rows are **channel-major**: rows `r * n_rows .. (r + 1) * n_rows` belong to output `r`, so
/// `J[r * n_rows + i, j]` is observation `i`'s entry for output `r` and coefficient `j`. Every
/// consumer that takes the matrix apart (audit, canonicaliser, fit) relies on this layout. A linear
/// block with one output returns its design.
pub trait BlockEffectiveJacobian: Send + Sync {
    /// The Jacobian of a contiguous range of observations, shape
    /// `(rows.len() * n_outputs, p_block)`: row `channel * rows.len() + local_row` is observation
    /// `rows.start + local_row`.
    ///
    /// The row formula lives here alone, so an audit can stream chunks and never hold all
    /// `n * p * K` entries at once.
    fn effective_jacobian_rows(
        &self,
        state: &FamilyLinearizationState<'_>,
        rows: Range<usize>,
    ) -> Result<Array2<f64>, String>;

    /// The Jacobian of all observations.
    fn effective_jacobian_at(
        &self,
        state: &FamilyLinearizationState<'_>,
    ) -> Result<Array2<f64>, String> {
        let full = self.effective_jacobian_rows(state, 0..usize::MAX)?;
        Ok(full)
    }

    /// Number of stacked output channels. 1 for most blocks.
    fn n_outputs(&self) -> usize {
        1
    }

    /// Whether the identifiability canonicaliser must keep this block at its raw column width.
    ///
    /// The canonicaliser reduces a callback block by wrapping it in [`GaugeComposedJacobian`]
    /// (#933). That is sound only when the family takes its geometry from the callback. Return
    /// `true` when the likelihood reads a design of raw width by another way and expects
    /// `beta.len() == p_raw`:
    /// - a fixed nonlinear basis recomputed at raw width on every evaluation (the survival
    ///   marginal-slope monotone time-wiggle block);
    /// - a callback that only declares an output channel for a family with its own raw design (the
    ///   multinomial softmax, #2744).
    ///
    /// Such a block's penalty regularises its weak directions instead.
    fn locks_raw_width_reduction(&self) -> bool {
        false
    }
}

/// The Jacobian of a block that contributes linearly to exactly one output of a multi-output
/// family: `design` in the rows of output `own_output` (zero-based), zero in all others.
///
/// `design` is shared, so blocks that drive different outputs through one design (the causes of a
/// competing-risks fit, the classes of a multinomial fit) hold one allocation.
pub struct AdditiveBlockJacobian {
    pub design: Arc<Array2<f64>>,
    pub own_output: usize,
    pub n_family_outputs: usize,
}

impl BlockEffectiveJacobian for AdditiveBlockJacobian {
    fn effective_jacobian_rows(
        &self,
        state: &FamilyLinearizationState<'_>,
        rows: Range<usize>,
    ) -> Result<Array2<f64>, String> {
        let n = self.design.nrows();
        let p = self.design.ncols();
        let rows = clamp_jacobian_rows(rows, n);
        // The Jacobian does not depend on β; a NaN in it is still refused.
        if !state.beta.is_empty() && state.beta.iter().any(|v| v.is_nan()) {
            return Err(
                "AdditiveBlockJacobian::effective_jacobian_at: beta contains NaN".to_string(),
            );
        }
        let chunk = rows.end - rows.start;
        let total_rows = self.n_family_outputs * chunk;
        let mut jac = Array2::<f64>::zeros((total_rows, p));
        let row_start = self.own_output * chunk;
        jac.slice_mut(ndarray::s![row_start..row_start + chunk, ..])
            .assign(&self.design.slice(ndarray::s![rows.start..rows.end, ..]));
        Ok(jac)
    }

    fn n_outputs(&self) -> usize {
        self.n_family_outputs
    }
}

pub(crate) fn clamp_jacobian_rows(rows: Range<usize>, n: usize) -> Range<usize> {
    let start = rows.start.min(n);
    let end = rows.end.min(n);
    start..end.max(start)
}

/// An inner callback's Jacobian in the reduced coordinates of a gauge (#933): `J_raw · T_b`.
///
/// With `β_raw = T_b · θ`, `η = J_raw · β_raw = (J_raw · T_b) · θ`, so this is the Jacobian for the
/// reduced coefficients `θ`. The family lifts `θ` back through the same `T_b` in
/// [`Gauge`](crate::Gauge). Wrapping the callback gives the family a design of the reduced width; a
/// raw-width callback beside a reduced spec would fail its column checks. A zero/one `T_b` drops
/// columns, an orthonormal one is any other section of the gauge.
///
/// `state.beta` is this block's own, of raw or reduced width, or empty for zero. Any other length
/// is refused; a joint coefficient vector cannot be cut to the block here.
pub struct GaugeComposedJacobian {
    inner: Arc<dyn BlockEffectiveJacobian>,
    /// Shape `(p_raw × r_reduced)`.
    t_block: Arc<Array2<f64>>,
}

impl GaugeComposedJacobian {
    /// `t_block.nrows()` must equal the raw column count of `inner`.
    pub fn new(inner: Arc<dyn BlockEffectiveJacobian>, t_block: Arc<Array2<f64>>) -> Self {
        Self { inner, t_block }
    }
}

impl BlockEffectiveJacobian for GaugeComposedJacobian {
    fn effective_jacobian_rows(
        &self,
        state: &FamilyLinearizationState<'_>,
        rows: Range<usize>,
    ) -> Result<Array2<f64>, String> {
        let raw_width = self.t_block.nrows();
        let reduced_width = self.t_block.ncols();
        let lifted_beta;
        let lifted_state;
        let zero_raw_beta;
        let delegate_state = if state.beta.len() == raw_width {
            state
        } else if state.beta.len() == reduced_width {
            lifted_beta = self.t_block.dot(&ndarray::ArrayView1::from(state.beta));
            lifted_state = FamilyLinearizationState {
                beta: lifted_beta
                    .as_slice()
                    .expect("GaugeComposedJacobian lifted beta is contiguous"),
                family_scalars: state.family_scalars.clone(),
                probit_frailty_scale: state.probit_frailty_scale,
            };
            &lifted_state
        } else if state.beta.is_empty() {
            zero_raw_beta = ndarray::Array1::<f64>::zeros(raw_width);
            lifted_state = FamilyLinearizationState {
                beta: zero_raw_beta
                    .as_slice()
                    .expect("GaugeComposedJacobian zero raw beta is contiguous"),
                family_scalars: state.family_scalars.clone(),
                probit_frailty_scale: state.probit_frailty_scale,
            };
            &lifted_state
        } else {
            return Err(format!(
                "GaugeComposedJacobian: beta has length {}, expected raw width {} \
                 or reduced width {}; this wrapper cannot infer a block slice from a joint \
                 coefficient vector",
                state.beta.len(),
                raw_width,
                reduced_width,
            ));
        };
        let j_raw = self.inner.effective_jacobian_rows(delegate_state, rows)?;
        if j_raw.ncols() != self.t_block.nrows() {
            return Err(format!(
                "GaugeComposedJacobian: inner Jacobian has {} columns but T_b has {} rows",
                j_raw.ncols(),
                self.t_block.nrows(),
            ));
        }
        // (rows·k × p_raw) · (p_raw × r_reduced) = (rows·k × r_reduced).
        Ok(j_raw.dot(self.t_block.as_ref()))
    }

    fn n_outputs(&self) -> usize {
        self.inner.n_outputs()
    }
}

#[cfg(test)]
mod gauge_composed_jacobian_tests {
    use super::*;
    use ndarray::array;

    /// Takes raw coefficients only, and depends on them.
    struct BetaScaledJacobian {
        design: Array2<f64>,
    }

    impl BlockEffectiveJacobian for BetaScaledJacobian {
        fn effective_jacobian_rows(
            &self,
            state: &FamilyLinearizationState<'_>,
            rows: Range<usize>,
        ) -> Result<Array2<f64>, String> {
            if state.beta.len() != self.design.ncols() {
                return Err(format!("expected a raw beta, got length {}", state.beta.len()));
            }
            let mut out = self.design.slice(ndarray::s![rows, ..]).to_owned();
            for (mut column, &beta) in out.columns_mut().into_iter().zip(state.beta) {
                column.mapv_inplace(|v| v * (1.0 + beta));
            }
            Ok(out)
        }

        fn n_outputs(&self) -> usize {
            1
        }
    }

    /// The inner callback sees `T·θ`, also where the reduced coefficients are
    /// zero; coefficients of neither width are refused, not guessed at.
    #[test]
    fn gauge_composed_jacobian_lifts_reduced_block_beta_before_delegating() {
        let inner: Arc<dyn BlockEffectiveJacobian> = Arc::new(BetaScaledJacobian {
            design: array![[2.0, 3.0], [5.0, 7.0]],
        });
        let wrapped = GaugeComposedJacobian::new(inner, Arc::new(array![[0.0], [1.0]]));
        let at = |beta: &[f64]| {
            wrapped.effective_jacobian_rows(
                &FamilyLinearizationState {
                    beta,
                    family_scalars: None,
                    probit_frailty_scale: 1.0,
                },
                0..2,
            )
        };
        assert_eq!(at(&[4.0]).expect("reduced beta"), array![[15.0], [35.0]]);
        assert_eq!(at(&[0.0, 4.0]).expect("raw beta"), array![[15.0], [35.0]]);
        assert_eq!(at(&[0.0]).expect("zero reduced beta"), array![[3.0], [7.0]]);
        let err = at(&[1.0, 0.0, 0.0]).expect_err("a joint-layout beta");
        assert!(err.contains("cannot infer a block slice"), "{err}");
    }
}

/// One parameter block of a custom family, as it is before the fit.
///
/// `design` has one row per training observation, always. The identifiability audit, the shape
/// policy and every reader of the block's shape look at it. A block with several channels gives the
/// solver a second operator in `stacked_design`; code that forms η goes through
/// [`Self::solver_design`] and [`Self::solver_offset`], everything else reads `design`.
#[derive(Clone)]
pub struct ParameterBlockSpec {
    pub name: String,
    pub design: DesignMatrix,
    pub offset: Array1<f64>,
    /// Penalty matrices, each `p_block × p_block`.
    pub penalties: Vec<PenaltyMatrix>,
    /// Nullspace dimension of each penalty, known from its construction, so that the pseudo-logdet
    /// needs no numerical threshold for the rank. If empty, the rank is read from the eigenvalues.
    pub nullspace_dims: Vec<usize>,
    /// Initial log-smoothing parameters, one per penalty.
    pub initial_log_lambdas: Array1<f64>,
    /// Initial coefficients; zeros when `None`.
    pub initial_beta: Option<Array1<f64>>,
    /// Which block keeps a direction that several share: the higher priority, default 100. Raise it
    /// for a block that should own shared affine or null-space directions, such as the baseline
    /// time in survival.
    pub gauge_priority: u8,
    /// The block's Jacobian where it isn't `design`; it then decides
    /// [`Self::effective_jacobian_at`].
    pub jacobian_callback: Option<Arc<dyn BlockEffectiveJacobian>>,
    /// The operator that produces η when the block has several channels: `(k·n × p)`, e.g.
    /// survival's `[exit; entry; deriv]` with `k = 3`, so that one product gives all of them.
    /// `None` for a single-channel block.
    ///
    /// Read it through [`Self::solver_design`]. When it is `Some`, `stacked_offset` must be `Some`
    /// too, with `stacked_design.nrows()` entries.
    pub stacked_design: Option<DesignMatrix>,
    /// The offset of `stacked_design`; `Some` exactly when that is. Read it through
    /// [`Self::solver_offset`].
    pub stacked_offset: Option<Array1<f64>>,
    /// The rows `Aβ ≥ b` that the block's terms ask for: a coefficient's bound, a smooth's
    /// shape. A family with rows of its own answers `block_linear_constraints` itself.
    pub linear_constraints: Option<LinearInequalityConstraints>,
}

impl std::fmt::Debug for ParameterBlockSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParameterBlockSpec")
            .field("name", &self.name)
            .field("design", &self.design)
            .field("offset", &self.offset)
            .field("penalties", &self.penalties)
            .field("nullspace_dims", &self.nullspace_dims)
            .field("initial_log_lambdas", &self.initial_log_lambdas)
            .field("initial_beta", &self.initial_beta)
            .field("gauge_priority", &self.gauge_priority)
            .field(
                "jacobian_callback",
                &self
                    .jacobian_callback
                    .as_ref()
                    .map(|_| "<BlockEffectiveJacobian>"),
            )
            .finish()
    }
}

impl ParameterBlockSpec {
    /// An empty block with every optional field at its default, for
    /// `..ParameterBlockSpec::defaults()` in a struct literal.
    pub fn defaults() -> Self {
        Self {
            name: String::new(),
            design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
                ndarray::Array2::<f64>::zeros((0, 0)),
            )),
            offset: ndarray::Array1::<f64>::zeros(0),
            penalties: Vec::new(),
            nullspace_dims: Vec::new(),
            initial_log_lambdas: ndarray::Array1::<f64>::zeros(0),
            initial_beta: None,
            gauge_priority: 100,
            jacobian_callback: None,
            stacked_design: None,
            stacked_offset: None,
            linear_constraints: None,
        }
    }

    /// The operator `D` of `η = D · β + solver_offset()`: `stacked_design` if there is one, else
    /// `design`.
    ///
    /// Solver code must use this and not `design`, whose row count is `n_obs` even for a block with
    /// several channels.
    pub fn solver_design(&self) -> &DesignMatrix {
        self.stacked_design.as_ref().unwrap_or(&self.design)
    }

    /// The offset that belongs to [`Self::solver_design`].
    pub fn solver_offset(&self) -> &Array1<f64> {
        self.stacked_offset.as_ref().unwrap_or(&self.offset)
    }

    /// [`Self::effective_jacobian_at`] at β = 0, without family scalars or frailty.
    pub fn effective_design(&self, caller: &str) -> Result<ndarray::Array2<f64>, String> {
        let p = self.design.ncols();
        let zeros = vec![0.0f64; p];
        let state = FamilyLinearizationState {
            beta: &zeros,
            family_scalars: None,
            probit_frailty_scale: 1.0,
        };
        self.effective_jacobian_at(caller, &state)
    }

    /// The block's Jacobian at `state`, in the layout of [`BlockEffectiveJacobian`]: the callback's
    /// if there is one, else `design`.
    ///
    /// # Errors
    ///
    /// When the callback fails or the design cannot be densified; `caller` names the asker.
    pub fn effective_jacobian_at(
        &self,
        caller: &str,
        state: &FamilyLinearizationState<'_>,
    ) -> Result<ndarray::Array2<f64>, String> {
        if let Some(cb) = self.jacobian_callback.as_ref() {
            return cb.effective_jacobian_at(state);
        }
        self.design
            .try_to_dense_arc(&format!(
                "{caller}::effective_jacobian_at block '{}'",
                self.name
            ))
            .map(|arc| arc.as_ref().clone())
    }
}

/// Current state for a parameter block.
#[derive(Clone, Debug)]
pub struct ParameterBlockState {
    pub beta: Array1<f64>,
    pub eta: Array1<f64>,
}

#[derive(Clone)]
pub struct BlockGeometryDirectionalDerivative {
    /// Derivative of the block's design along a direction in coefficient space.
    pub d_design: Option<Array2<f64>>,
    /// Derivative of the block's offset along the same direction.
    pub d_offset: Array1<f64>,
}

/// The score and curvature of one block at the current β, as the family supplies them.
///
/// The curvature must be the **observed** information, not the expected (Fisher) one: the `log|H|`
/// and trace terms of the REML/LAML criterion are a Laplace approximation, which takes the Hessian
/// at the mode. The two agree for canonical links (logit-binomial, log-Poisson).
#[derive(Clone, Debug)]
pub enum BlockWorkingSet {
    /// Diagonal IRLS form: the block's Hessian is `XᵀWX`.
    Diagonal {
        /// IRLS pseudo-response for this block's linear predictor.
        working_response: Array1<f64>,
        /// Finite signed values, length `n`.
        ///
        /// For a non-canonical link this is `W_obs = W_Fisher − (y−μ)·B`. Fisher weights would find
        /// the same mode but turn the outer criterion into a PQL-type surrogate.
        /// `CustomFamily::diagonalworking_weights_directional_derivative` must differentiate these
        /// same weights.
        working_weights: Array1<f64>,
    },
    /// Row score and observed curvature with respect to η, for a separable likelihood:
    ///
    /// ```text
    /// gradient = Xᵀ score
    /// hessian  = Xᵀ diag(observed_curvature) X.
    /// ```
    ///
    /// Unlike [`Self::Diagonal`] it does not divide the score by the curvature. In a likelihood
    /// tail where `−d²ℓ/dη² = 0` and `dℓ/dη ≠ 0` this pair is finite, while the pseudo-response
    /// `z = η + score / curvature` does not exist.
    ///
    /// The curvature is signed, because a non-canonical link need not be log-concave everywhere.
    /// Stabilization and saddle handling belong to the solver.
    NaturalDiagonal {
        score: Array1<f64>,
        observed_curvature: Array1<f64>,
    },
    /// `gradient = ∇ log L` and `hessian = −∇² log L` in the block's coefficients: the observed
    /// information, positive semidefinite near the optimum.
    ExactNewton {
        gradient: Array1<f64>,
        hessian: SymmetricMatrix,
    },
}

impl BlockWorkingSet {
    /// A `Diagonal` working set whose two vectors have equal length and finite values. The sign of
    /// the curvature is kept; stabilization belongs to the assembled matrix.
    #[inline]
    pub fn diagonal_checked(
        working_response: Array1<f64>,
        working_weights: Array1<f64>,
    ) -> Result<Self, String> {
        if working_response.len() != working_weights.len() {
            return Err(format!(
                "BlockWorkingSet::Diagonal length mismatch: working_response={}, working_weights={}",
                working_response.len(),
                working_weights.len(),
            ));
        }
        if let Some((row, value)) = working_response
            .iter()
            .chain(working_weights.iter())
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(format!(
                "BlockWorkingSet::Diagonal contains a non-finite value at flattened index {row}: {value}"
            ));
        }
        Ok(Self::Diagonal {
            working_response,
            working_weights,
        })
    }
}

/// Whether a block's coefficients may be reparameterised (#2748).
///
/// For most blocks the coefficients are an arbitrary basis: any `V` with `X V` spanning `range(X)`
/// gives the same model. The identifiability canonicaliser may then change `β ↦ Vᵀβ`, pull the
/// penalties back as `VᵀSV`, and let [`crate::Gauge`] lift the answer home. That removes a confound
/// between blocks exactly, without a ridge.
///
/// Other blocks fix the coordinate. The monotone link-wiggle warp imposes `β_w ≥ 0` on its own
/// coefficients, because an I-spline with non-negative coefficients is monotone. `β ↦ Vᵀβ` maps
/// that cone to `{V β̃ ≥ 0}`, but the family builds its constraints
/// (`CustomFamily::block_linear_constraints`) and its projection (`post_update_block_beta`) from
/// the block's width alone. They would constrain the rotated coefficients, and the link would
/// silently stop being monotone.
///
/// [`ParameterBlockSpec::gauge_priority`] does not answer this question. It is an order among
/// blocks, which says who gives up a shared direction; it is no licence to rotate a block.
///
/// When in doubt, choose [`Structural`](Self::Structural): declining a reparameterisation always
/// preserves the model, while performing one on a structural coordinate silently changes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CoefficientCoordinate {
    /// Only the column space matters: a change of basis, with the penalties and the warm start
    /// pulled back, is exact.
    #[default]
    Spanning,
    /// The coordinates themselves matter: a componentwise sign cone, a monotone ordering, a box the
    /// family projects onto, or a geometry it rebuilds at this width. No change of basis or width
    /// preserves the model.
    Structural,
}

impl CoefficientCoordinate {

    pub fn is_structural(self) -> bool {
        matches!(self, Self::Structural)
    }
}
