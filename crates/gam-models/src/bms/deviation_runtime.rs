use crate::cubic_cell_kernel as exact_kernel;
use gam_runtime::span::span_index_for_breakpoints;
use gam_linalg::faer_ndarray::{FaerEigh, fast_ab};
use gam_solve::pirls::LinearInequalityConstraints;
use gam_terms::basis::ispline_ramp_basis_dense;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

/// Require a breakpoint sequence suitable for BMS span lookup: finite,
/// strictly increasing, and long enough to define at least one span.
fn validate_breakpoints(breakpoints: &[f64], label: &str) -> Result<(), String> {
    if breakpoints.len() < 2 {
        return Err(format!("{label} requires at least two breakpoints"));
    }
    if let Some((idx, window)) = breakpoints.windows(2).enumerate().find(|(_, window)| {
        !window[0].is_finite() || !window[1].is_finite() || window[0] >= window[1]
    }) {
        return Err(format!(
            "{label} requires strictly increasing finite breakpoints; breakpoints[{idx}]={:.6}, breakpoints[{}]={:.6}",
            window[0],
            idx + 1,
            window[1]
        ));
    }
    Ok::<(), _>(())
}

/// Deduplicate an ordered BMS knot sequence into strictly increasing
/// breakpoints.
///
/// A repeated knot is a stored copy of the same value, and the B-spline basis
/// opens a span between any two knots that differ at all. So a knot is merged
/// only when it equals its predecessor exactly; a tolerance would merge a real
/// span the basis still has.
fn breakpoints_from_knots(knots: &[f64], label: &str) -> Result<Vec<f64>, String> {
    let mut breakpoints = Vec::new();
    for &knot in knots {
        if breakpoints.last().is_none_or(|prev: &f64| knot != *prev) {
            breakpoints.push(knot);
        }
    }
    validate_breakpoints(&breakpoints, label)?;
    Ok(breakpoints)
}

/// Typed errors emitted by the deviation runtime construction and evaluation
/// helpers in this module.
///
/// Each variant carries a pre-formatted `reason` string so `Display` is
/// byte-equivalent to the original `format!(...)` outputs the module used
/// before the typed-error migration. The category split lets callers
/// pattern-match on the failure kind without parsing the message.
#[derive(Debug, Clone)]
pub enum DeviationRuntimeError {
    /// A scalar configuration value, index, derivative order, runtime value,
    /// or required metadata bundle did not satisfy the contract (out-of-range
    /// index, non-finite value, missing support points, span width <= 0).
    InvalidInput { reason: String },
    /// A matrix / vector shape did not match an expected dimension while
    /// composing transforms, validating anchors, or accepting beta vectors.
    DimensionMismatch { reason: String },
    /// A numerical kernel (eigendecomposition, I-spline construction,
    /// monotonicity slack search) failed or produced no usable output.
    NumericalFailure { reason: String },
}

gam_linalg::impl_reason_error_boilerplate! {
    DeviationRuntimeError {
        InvalidInput,
        DimensionMismatch,
        NumericalFailure,
    }
}

/// The anchor correction a saved model carries.
///
/// `anchor_correction` is a d × k matrix M, and
/// `anchor_components` = the per-anchor predict-time tags (the parent
/// predictor uses them to rebuild `n_row` at predict-time rows). The
/// post-residualisation row evaluator is
///
///   design_row(x) = pure_span_row(x) − n_row · M
///
/// M already contains the orthonormalising rotation, so no
/// separate rotation matrix is stored on the install state.
#[derive(Clone, Debug)]
pub(crate) struct InstalledFlexBlock {
    /// Anchor correction matrix `M ∈ R^{d × k}`. The design evaluator subtracts
    /// `n_row · M` per row.
    pub anchor_correction: Array2<f64>,
    /// Per-anchor predict-time tags, in the order the anchors were stacked
    /// (parametric before flex). `sum(ncols)` equals the row dimension of
    /// `anchor_correction`.
    pub anchor_components: Vec<AnchorComponentTag>,
}

#[derive(Clone, Debug)]
pub(crate) enum AnchorComponentTag {
    /// Parametric anchor — at predict time the parent predictor reconstructs
    /// the per-row vector from the saved marginal/slope blocks; the
    /// runtime only needs to know which block and how many columns. The
    /// `block` tag is consumed by the serde plumbing in
    /// `inference::model::SavedAnchorComponent`.
    Parametric {
        block: ParametricAnchorBlock,
        ncols: usize,
    },
    /// Flex-evaluation anchor — a sibling flex block's design at training
    /// rows (post-reparameterisation, in the same coordinate frame the
    /// predictor will use at predict time). The number of columns equals
    /// the sibling block's reparameterised basis dimension.
    FlexEvaluation { ncols: usize },
}

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub enum ParametricAnchorBlock {
    Marginal,
    Slope,
}

pub(crate) fn integrate_polynomial_product(left: &[f64], right: &[f64], width: f64) -> f64 {
    let mut total = 0.0;
    for (left_power, &left_coeff) in left.iter().enumerate() {
        for (right_power, &right_coeff) in right.iter().enumerate() {
            let power = left_power + right_power + 1;
            total += left_coeff * right_coeff * width.powi(power as i32) / power as f64;
        }
    }
    total
}

/// Precomputed per-span polynomial coefficient matrices for a structurally
/// monotone anchored deviation basis.
///
/// Raw coefficients are monotone I-spline ramp coefficients
/// ([`ispline_ramp_basis_dense`]). At degree `d` the deviation derivative `w'(x)` is a
/// B-spline combination of degree `d − 1`, so `w(x)` is an I-spline combination of degree `d`,
/// constant outside the union of the ramps' supports and `C^{d−1}` at every simple
/// knot. On a warp (simple-ended) knot vector that makes `w` one `C^{d−1}` function
/// on all of `ℝ`, the two support ends included. A clamped vector's end knots have
/// multiplicity `d + 1`, where every derivative jumps, so a clamped
/// deviation is only `C0` at its support ends. That is admissible only for a
/// deviation evaluated at fixed arguments (the score warp, at the data's `z`);
/// a deviation whose argument moves with β (the link deviation, at `a + b·z`)
/// is built on simple ends (gam#2695, gam#3011). Zero coefficients still mean
/// the identity map. The fitted coefficients live in the configured
/// moment-anchor nullspace and are mapped back to these raw coefficients for
/// monotonicity.
///
/// Monotonicity of the full transform `x + w(x)` is enforced by lower bounds
/// on each span's Bernstein controls for `w'(x)`.
#[derive(Clone, Debug)]
pub struct DeviationRuntime {
    basis_dim: usize,
    monotonicity_eps: f64,
    endpoint_points: Array1<f64>,
    /// `span_coefficients[m][[s, k]]` is the coefficient of `(x − left_s)^m` of basis function `k`
    /// on span `s`, for `m` from zero to the degree.
    span_coefficients: Vec<Array2<f64>>,
    /// The Bernstein controls of `w'`, one row each ([`derivative_controls`]).
    monotonicity_constraint_rows: Array2<f64>,
    /// Deviation basis values at the rightmost breakpoint (1 × basis_dim).
    /// Used for constant-tail continuation outside support: the deviation
    /// saturates at this value for all z > right endpoint.
    pub(crate) right_boundary_value_row: Array1<f64>,
    /// The anchor correction of a saved model that carries one.
    pub(crate) installed_flex_block: Option<InstalledFlexBlock>,
    /// Stacked parametric-anchor rows at training rows (n × d). Used by
    /// `design_at_training_with_residual` to rebuild `block.design` after
    /// orthogonalisation. Dropped before serialisation; predict-time
    /// reconstruction rebuilds anchor rows fresh at the predict-time
    /// feature rows.
    pub(crate) anchor_rows_at_training: Option<Array2<f64>>,
}

/// `Σ_m coefficients[m]·(x − left)^m`: a deviation, or one of its basis functions, on the span from
/// `left` to `right`. Coefficients above the deviation's degree are zero.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LocalPolynomial<const N: usize> {
    pub(crate) left: f64,
    pub(crate) right: f64,
    pub(crate) coefficients: [f64; N],
}

impl From<LocalPolynomial<4>> for exact_kernel::LocalSpanCubic {
    fn from(local: LocalPolynomial<4>) -> Self {
        let LocalPolynomial { left, right, coefficients: [c0, c1, c2, c3] } = local;
        Self { left, right, c0, c1, c2, c3 }
    }
}

/// The rows of the span tables that hold at a value, by power. A power without a row is zero for
/// every basis function.
struct SpanRows<'a, const N: usize> {
    left: f64,
    right: f64,
    powers: [Option<ArrayView1<'a, f64>>; N],
}

impl<const N: usize> SpanRows<'_, N> {
    fn read(&self, entry: impl Fn(&ArrayView1<'_, f64>) -> f64) -> LocalPolynomial<N> {
        LocalPolynomial {
            left: self.left,
            right: self.right,
            coefficients: self.powers.each_ref().map(|row| row.as_ref().map_or(0.0, &entry)),
        }
    }
}

/// `power·(power − 1)⋯`, `order` factors: what `t^power` carries in its `order`-th derivative.
fn falling_factorial(power: usize, order: usize) -> f64 {
    (power + 1 - order..=power).map(|factor| factor as f64).product()
}

/// The coefficients in `t = x − left` of the `order`-th derivative of one basis function on one
/// span, none where the order exceeds the degree.
fn span_derivative(tables: &[Array2<f64>], span: usize, basis: usize, order: usize) -> Vec<f64> {
    (order..tables.len())
        .map(|power| falling_factorial(power, order) * tables[power][[span, basis]])
        .collect()
}

/// `P_{ij} = ∫ b_i^(k)(x) b_j^(k)(x) dx` over the support of the basis in `tables`. Its null space
/// are the polynomials of degree `< k` that the basis represents. Dropping these directions
/// at construction time is what gives the link-deviation block
/// β-independent identifiability (the location block's intercept and any
/// unpenalized location-linear absorb constants/linears in η; β_dev contains
/// only the wiggle).
fn integrated_derivative_penalty(
    endpoints: &Array1<f64>,
    tables: &[Array2<f64>],
    order: usize,
) -> Array2<f64> {
    let basis_dim = tables[0].ncols();
    let mut penalty = Array2::<f64>::zeros((basis_dim, basis_dim));
    for span in 0..endpoints.len() - 1 {
        let width = endpoints[span + 1] - endpoints[span];
        let derivatives: Vec<Vec<f64>> =
            (0..basis_dim).map(|basis| span_derivative(tables, span, basis, order)).collect();
        for (i, left) in derivatives.iter().enumerate() {
            for (j, right) in derivatives.iter().enumerate().skip(i) {
                let share = integrate_polynomial_product(left, right, width);
                penalty[[i, j]] += share;
                if i != j {
                    penalty[[j, i]] += share;
                }
            }
        }
    }
    penalty
}

/// Compute `Z` = orthonormal columns spanning the orthogonal complement of
/// the null space of `P_raw` (the integrated derivative penalty in raw
/// coordinates). Eigenvectors with strictly-positive eigenvalues are taken;
/// near-zero eigenvalues correspond to functions with zero `derivative_order`-
/// th derivative, i.e., polynomials of degree `< derivative_order` evaluated
/// in the raw basis.
///
/// Returned `Z` has shape `raw_dim × (raw_dim − nullity)`. After applying it
/// (`raw_basis · Z`), the transformed basis cannot represent any polynomial
/// of degree < `derivative_order` — that direction is structurally absent
/// from the parameterization. This is the β-independent identifiability
/// constraint that replaces the data-distribution-dependent moment anchor.
///
/// A null space can be empty. A ramp basis on simple ends is flat to second
/// order at both support ends, so it represents no polynomial at all: a
/// quadratic with `w = w' = w'' = 0` at one end is zero. Every direction is
/// then penalized, nothing is dropped, and `Z` is the identity, which keeps
/// each coefficient a local ramp and each monotonicity row sparse.
pub(crate) fn smoothness_nullspace_orthogonal_complement(
    raw_penalty: &Array2<f64>,
) -> Result<Array2<f64>, String> {
    let n = raw_penalty.nrows();
    if raw_penalty.ncols() != n {
        return Err("smoothness penalty matrix must be square for null-space drop".to_string());
    }
    let (eigenvalues, eigenvectors) = raw_penalty
        .eigh(faer::Side::Lower)
        .map_err(|e| format!("raw smoothness penalty eigendecomposition failed: {e}"))?;
    let evals = eigenvalues
        .as_slice()
        .ok_or_else(|| "raw smoothness penalty eigenvalues are not contiguous".to_string())?;
    let threshold =
        gam_solve::estimate::reml::reml_outer_engine::positive_eigenvalue_threshold(evals);
    let kept: Vec<usize> = evals
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| (v > threshold).then_some(i))
        .collect();
    if kept.is_empty() {
        return Err(
            "smoothness penalty has no positive eigenvalues; basis is entirely in the penalty's \
             null space and cannot be identified after the smoothness null-space drop"
                .to_string(),
        );
    }
    if kept.len() == n {
        return Ok(Array2::eye(n));
    }
    let mut z = Array2::<f64>::zeros((n, kept.len()));
    for (col_out, &col_in) in kept.iter().enumerate() {
        z.column_mut(col_out).assign(&eigenvectors.column(col_in));
    }
    Ok(z)
}

/// The Bernstein controls of every basis function's derivative, as many per span as the degree.
///
/// On a span of width `h` the derivative `Σ_j p_j t^j` of degree `n` has the controls
/// `b_k = Σ_{j≤k} C(k, j)/C(n, j)·p_j·h^j`. The Bernstein polynomials are not negative and
/// sum to one, so `b_k ≥ ε − 1` for all `k` certifies `1 + w' ≥ ε` on the span, by linear rows.
/// The first and last control are the derivative at the span's ends.
fn derivative_controls(endpoints: &Array1<f64>, tables: &[Array2<f64>]) -> Array2<f64> {
    let (degree, spans) = (tables.len() - 1, endpoints.len() - 1);
    let mut rows = Array2::<f64>::zeros((degree * spans, tables[0].ncols()));
    for span in 0..spans {
        let width = endpoints[span + 1] - endpoints[span];
        for basis in 0..rows.ncols() {
            let powers = span_derivative(tables, span, basis, 1);
            for control in 0..degree {
                let (mut value, mut weight) = (powers[0], 1.0);
                for (power, coefficient) in powers.iter().enumerate().take(control + 1).skip(1) {
                    weight *= (control + 1 - power) as f64 / (degree - power) as f64 * width;
                    value += weight * coefficient;
                }
                rows[[degree * span + control, basis]] = value;
            }
        }
    }
    rows
}

impl DeviationRuntime {
    /// Rehydrate the exact post-compilation tables carried by a saved
    /// model for likelihood replay.
    ///
    /// This is deliberately not a spline constructor: rebuilding a runtime
    /// from knots would rerun rank selection and cross-block
    /// orthogonalisation, potentially changing both the coefficient frame and
    /// the function.  Saved-model inference must instead consume the frozen
    /// span coefficients and anchor map byte-for-byte.  The caller is
    /// responsible for validating the saved schema marker before entering
    /// this constructor.
    pub(crate) fn from_saved_tables(
        breakpoints: Array1<f64>,
        span_coefficients: Vec<Array2<f64>>,
        installed_flex_block: Option<InstalledFlexBlock>,
        anchor_rows_at_training: Option<Array2<f64>>,
    ) -> Result<Self, String> {
        validate_breakpoints(
            breakpoints.as_slice().ok_or_else(|| {
                String::from(DeviationRuntimeError::InvalidInput {
                    reason: "saved deviation breakpoints are not contiguous".to_string(),
                })
            })?,
            "saved deviation replay breakpoints",
        )?;
        let n_spans = breakpoints.len() - 1;
        let basis_dim = span_coefficients.first().map_or(0, Array2::ncols);
        if basis_dim == 0 || span_coefficients.len() < 2 {
            return Err(DeviationRuntimeError::DimensionMismatch {
                reason: "saved deviation replay requires a basis column and a derivative"
                    .to_string(),
            }
            .into());
        }
        for (power, table) in span_coefficients.iter().enumerate() {
            if table.dim() != (n_spans, basis_dim) {
                return Err(DeviationRuntimeError::DimensionMismatch {
                    reason: format!(
                        "saved deviation replay table {power} is {}x{}; expected \
                         {n_spans}x{basis_dim}",
                        table.nrows(),
                        table.ncols(),
                    ),
                }
                .into());
            }
            if let Some(((row, column), value)) =
                table.indexed_iter().find(|(_, value)| !value.is_finite())
            {
                return Err(DeviationRuntimeError::InvalidInput {
                    reason: format!(
                        "saved deviation replay table {power} [{row},{column}] is non-finite \
                         ({value})"
                    ),
                }
                .into());
            }
        }

        let width = breakpoints[n_spans] - breakpoints[n_spans - 1];
        let right_boundary_value_row = span_coefficients
            .iter()
            .rev()
            .fold(Array1::<f64>::zeros(basis_dim), |sum, table| {
                sum * width + &table.row(n_spans - 1)
            });
        if let Some((basis, value)) =
            right_boundary_value_row.iter().enumerate().find(|(_, value)| !value.is_finite())
        {
            return Err(DeviationRuntimeError::InvalidInput {
                reason: format!(
                    "saved deviation replay right-boundary value[{basis}] is non-finite ({value})"
                ),
            }
            .into());
        }
        let monotonicity_constraint_rows = derivative_controls(&breakpoints, &span_coefficients);
        match (&installed_flex_block, &anchor_rows_at_training) {
            (Some(installed), Some(rows)) => {
                if rows.ncols() != installed.anchor_correction.nrows() {
                    return Err(DeviationRuntimeError::DimensionMismatch {
                        reason: format!(
                            "saved deviation replay anchor rows have {} columns; anchor correction requires {}",
                            rows.ncols(),
                            installed.anchor_correction.nrows(),
                        ),
                    }
                    .into());
                }
                if installed.anchor_correction.ncols() != basis_dim {
                    return Err(DeviationRuntimeError::DimensionMismatch {
                        reason: format!(
                            "saved deviation replay anchor correction has {} columns; basis has {basis_dim}",
                            installed.anchor_correction.ncols(),
                        ),
                    }
                    .into());
                }
            }
            (Some(_), None) => {
                return Err(DeviationRuntimeError::DimensionMismatch {
                    reason: "saved deviation replay has an anchor correction but no row-aligned anchor design"
                        .to_string(),
                }
                .into());
            }
            (None, Some(rows)) if rows.ncols() != 0 => {
                return Err(DeviationRuntimeError::DimensionMismatch {
                    reason: format!(
                        "saved deviation replay has {} anchor columns but no anchor correction",
                        rows.ncols()
                    ),
                }
                .into());
            }
            // No anchor correction was saved, so a zero-column anchor design
            // (or no anchor design at all) is the consistent no-anchor replay
            // and needs no cross-check.
            (None, None) | (None, Some(_)) => {}
        }

        Ok(Self {
            basis_dim,
            // The persisted tables are already the fitted constrained
            // function.  Replay never re-solves feasibility, so there is no
            // configuration-space epsilon to reconstruct here.
            monotonicity_eps: 0.0,
            endpoint_points: breakpoints,
            span_coefficients,
            monotonicity_constraint_rows,
            right_boundary_value_row,
            installed_flex_block,
            anchor_rows_at_training,
        })
    }

    /// Construct the link-deviation runtime with a smoothness-null-space-drop
    /// basis transform, of the given `degree`. `max_penalty_derivative_order` is the highest
    /// derivative order of any penalty that will subsequently be applied to
    /// this block (computed by the caller from its `DeviationBlockConfig`).
    /// The returned basis structurally excludes polynomials of degree
    /// `< max_penalty_derivative_order`, so the configured smoothness
    /// penalties have no null space on the transformed basis and the
    /// joint Hessian + penalty system is well-conditioned at every PIRLS
    /// iteration regardless of how β shifts the linear predictor distribution.
    ///
    /// This replaces the previous data-distribution moment anchor (at the
    /// rigid-pilot η₀), which gave a β-dependent identifiability constraint
    /// that drifted out of alignment with η_current during PIRLS and produced
    /// near-singular joint Hessians (σ_min ≈ ridge_floor).
    pub(crate) fn try_new(
        knots: Array1<f64>,
        degree: usize,
        monotonicity_eps: f64,
        max_penalty_derivative_order: usize,
    ) -> Result<Self, String> {
        if !monotonicity_eps.is_finite() || monotonicity_eps < 0.0 {
            return Err(DeviationRuntimeError::InvalidInput {
                reason: format!(
                    "DeviationRuntime monotonicity_eps must be finite and non-negative, got {monotonicity_eps}"
                ),
            }
            .into());
        }
        // An order-0 (mass) penalty alone has no null space and would not require any drop.
        if !(1..=degree).contains(&max_penalty_derivative_order) || degree < 2 {
            return Err(format!(
                "DeviationRuntime needs a degree of at least two and a highest penalty derivative \
                 order between one and the degree, got degree {degree} and order \
                 {max_penalty_derivative_order}"
            ));
        }

        // The spans are the union of the ramps' supports, `[t₁, t_{len−2}]`: ramp
        // `c` rises on `[t_{c+1}, t_{c+1+degree}]`, so outside that hull every column is
        // exactly flat and the constant tails below represent it. On a clamped
        // vector the hull is the whole knot range.
        let knot_slice = knots.as_slice().ok_or_else(|| {
            String::from(DeviationRuntimeError::InvalidInput {
                reason: "DeviationRuntime knots are not contiguous".to_string(),
            })
        })?;
        if knot_slice.len() < 3 {
            return Err(DeviationRuntimeError::InvalidInput {
                reason: format!(
                    "DeviationRuntime needs at least three knots, got {}",
                    knot_slice.len()
                ),
            }
            .into());
        }
        let bkpts = breakpoints_from_knots(
            &knot_slice[1..knot_slice.len() - 1],
            "DeviationRuntime breakpoints",
        )?;
        let endpoint_points = Array1::from_vec(bkpts);
        if endpoint_points.len() < 3 {
            return Err(DeviationRuntimeError::InvalidInput {
                reason:
                    "DeviationRuntime requires at least two active knot spans and one interior node"
                        .to_string(),
            }
            .into());
        }
        // The ramp evaluator reads each column as the one function it is on all
        // of ℝ for any knot vector, and reproduces the clamped convention there,
        // so a clamped runtime's tables are unchanged.
        let ramps = |points: Array1<f64>, order: usize| {
            ispline_ramp_basis_dense(points.view(), knots.view(), degree - 1, order).map_err(|e| {
                String::from(DeviationRuntimeError::NumericalFailure {
                    reason: format!("DeviationRuntime I-spline derivative {order} failed: {e}"),
                })
            })
        };
        let n_spans = endpoint_points.len() - 1;
        let raw_span_coefficients = (0..=degree)
            .map(|power| {
                // The highest derivative is constant on a span and jumps at its ends, so it is
                // read inside.
                let points = if power < degree {
                    endpoint_points.slice(ndarray::s![..n_spans]).to_owned()
                } else {
                    Array1::from_shape_fn(n_spans, |span| {
                        0.5 * (endpoint_points[span] + endpoint_points[span + 1])
                    })
                };
                Ok(ramps(points, power)? / falling_factorial(power, power))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let raw_right_boundary_value_row =
            ramps(Array1::from_elem(1, endpoint_points[n_spans]), 0)?.row(0).to_owned();
        let raw_smoothness_penalty = integrated_derivative_penalty(
            &endpoint_points,
            &raw_span_coefficients,
            max_penalty_derivative_order,
        );
        let coefficient_transform =
            smoothness_nullspace_orthogonal_complement(&raw_smoothness_penalty)?;
        let basis_dim = coefficient_transform.ncols();
        let span_coefficients: Vec<_> = raw_span_coefficients
            .iter()
            .map(|table| fast_ab(table, &coefficient_transform))
            .collect();
        let right_boundary_value_row = raw_right_boundary_value_row.dot(&coefficient_transform);
        let monotonicity_constraint_rows =
            derivative_controls(&endpoint_points, &span_coefficients);

        Ok(Self {
            basis_dim,
            monotonicity_eps,
            endpoint_points,
            span_coefficients,
            monotonicity_constraint_rows,
            right_boundary_value_row,
            installed_flex_block: None,
            anchor_rows_at_training: None,
        })
    }

    // The per-block `smoothness_nullspace_orthogonal_complement` transform
    // above eliminates within-block polynomial aliasing (constants/linears in
    // η_pilot) so the location block can carry the intercept. That handles
    // single-flex-block configurations. When two flex blocks of η_pilot are
    // simultaneously active (score-warp + linkwiggle), each is individually
    // orthogonal to constants, but their column spans still overlap inside
    // the orthogonal complement of constants — both are I-spline bases
    // of the same scalar argument. The overlap manifests as a near-null
    // direction in the joint penalized Hessian: a linear combination of
    // β_score_warp and β_link_dev that produces zero net η-contribution at
    // the rigid-pilot training points yet costs only the (penalised) basis
    // norm, so Newton steps along that direction blow up.
    //
    // Compose an external column transform `T` (shape `basis_dim × new_dim`)
    // into the span tables and monotonicity constraints. After this
    // call every `design(...)`-style method returns matrices in the new
    // `new_dim`-column parameterisation: `runtime.design(values) ==
    // old_runtime.design(values) · T`. Penalties built later via
    // `integrated_derivative_penalty_with_nullity` are also expressed in
    // the new parameterisation.
    //
    // The cross-block install picks T as the directions the anchors do not
    // reproduce in the W-metric.
    pub(crate) fn select_directions(&mut self, right_selector: &Array2<f64>) -> Result<(), String> {
        let old_dim = self.basis_dim;
        if right_selector.nrows() != old_dim {
            return Err(DeviationRuntimeError::DimensionMismatch {
                reason: format!(
                    "DeviationRuntime cross-block transform shape mismatch: \
                     transform rows={}, expected basis_dim={}",
                    right_selector.nrows(),
                    old_dim,
                ),
            }
            .into());
        }
        let new_dim = right_selector.ncols();
        if new_dim == 0 {
            return Err(DeviationRuntimeError::DimensionMismatch {
                reason: "DeviationRuntime cross-block transform reduces basis dim to 0; \
                 the candidate's column span is fully aliased by the anchor block"
                    .to_string(),
            }
            .into());
        }
        if new_dim > old_dim {
            return Err(DeviationRuntimeError::DimensionMismatch {
                reason: format!(
                    "DeviationRuntime cross-block transform must not increase basis dim; \
                     got new_dim={} from old_dim={}",
                    new_dim, old_dim,
                ),
            }
            .into());
        }
        for table in &mut self.span_coefficients {
            *table = fast_ab(table, right_selector);
        }
        // `right_boundary_value_row` is a 1-D row vector of length basis_dim;
        // right-multiplying by V (basis_dim × new_dim) gives the new row.
        self.right_boundary_value_row = self.right_boundary_value_row.dot(right_selector);
        // Monotonicity rows (n_constraints × basis_dim) follow the same
        // right-multiplication. The constraint inequality `A β ≥ ε - 1`
        // becomes `(A · V) β_new ≥ ε - 1` under the reparameterisation
        // β = V β_new, so the row matrix is right-multiplied directly.
        self.monotonicity_constraint_rows =
            fast_ab(&self.monotonicity_constraint_rows, right_selector);
        self.basis_dim = new_dim;
        Ok(())
    }

    /// The anchor correction a saved model carries, if any.
    pub(crate) fn installed_flex_block(&self) -> Option<&InstalledFlexBlock> {
        self.installed_flex_block.as_ref()
    }

    /// Evaluate `design(values) - anchor_rows · M` where `anchor_rows` is
    /// the n × d parametric-anchor matrix at the same rows as `values`.
    /// Mandatory when an installed flex block is present; for runtimes
    /// without one this is equivalent to `design(values)` and `anchor_rows`
    /// must be `n × 0`.
    pub(crate) fn design_with_anchor_rows(
        &self,
        values: &Array1<f64>,
        anchor_rows: ArrayView2<f64>,
    ) -> Result<Array2<f64>, String> {
        let mut out = self.evaluate_span_polynomial_design_raw(values, 0)?;
        if let Some(installed) = &self.installed_flex_block {
            if anchor_rows.nrows() != values.len() {
                return Err(DeviationRuntimeError::DimensionMismatch {
                    reason: format!(
                        "design_with_anchor_rows: anchor_rows has {} rows, expected {} (matching values)",
                        anchor_rows.nrows(),
                        values.len(),
                    ),
                }
                .into());
            }
            if anchor_rows.ncols() != installed.anchor_correction.nrows() {
                return Err(DeviationRuntimeError::DimensionMismatch {
                    reason: format!(
                        "design_with_anchor_rows: anchor_rows has {} cols, expected {} (sum of component ncols)",
                        anchor_rows.ncols(),
                        installed.anchor_correction.nrows(),
                    ),
                }
                .into());
            }
            let subtract = anchor_rows.dot(&installed.anchor_correction);
            out = out - subtract;
        } else if anchor_rows.ncols() != 0 {
            // Permit empty 0-col anchor rows without complaint; otherwise
            // hard-error so callers don't silently pass mismatched rows.
            return Err(DeviationRuntimeError::DimensionMismatch {
                reason: format!(
                    "design_with_anchor_rows: runtime has no installed flex block but anchor_rows has {} cols",
                    anchor_rows.ncols(),
                ),
            }
            .into());
        }
        Ok(out)
    }

    /// Rebuild the training-row design after orthogonalisation, using
    /// the replayed `anchor_rows_at_training`.
    pub(crate) fn design_at_training_with_residual(
        &self,
        values: &Array1<f64>,
    ) -> Result<Array2<f64>, String> {
        if let Some(rows) = self.anchor_rows_at_training.as_ref() {
            self.design_with_anchor_rows(values, rows.view())
        } else if self.installed_flex_block.is_some() {
            Err(
                "design_at_training_with_residual: runtime has installed_flex_block but no cached training anchor rows"
                    .to_string(),
            )
        } else {
            self.design(values)
        }
    }

    // ── public field accessors ──

    pub fn basis_dim(&self) -> usize {
        self.basis_dim
    }

    pub fn monotonicity_eps(&self) -> f64 {
        self.monotonicity_eps
    }

    /// The degree of `w` on a span.
    pub(crate) fn degree(&self) -> usize {
        self.span_coefficients.len() - 1
    }

    /// The tables of the four powers of a cubic deviation, refused at another degree.
    pub(crate) fn cubic_tables(&self) -> Result<[&Array2<f64>; 4], String> {
        let [c0, c1, c2, c3] = self.span_coefficients.as_slice() else {
            return Err(DeviationRuntimeError::DimensionMismatch {
                reason: format!("a cubic is read from a deviation of degree {}", self.degree()),
            }
            .into());
        };
        Ok([c0, c1, c2, c3])
    }

    // ── design evaluation ──

    pub(super) fn validate_beta_shape(
        &self,
        beta: ArrayView1<'_, f64>,
        label: &str,
    ) -> Result<(), String> {
        if beta.len() != self.basis_dim {
            return Err(DeviationRuntimeError::DimensionMismatch {
                reason: format!(
                    "{label} length mismatch: got {}, expected {}",
                    beta.len(),
                    self.basis_dim
                ),
            }
            .into());
        }
        Ok::<(), _>(())
    }

    /// Raw span polynomial design evaluation, without any
    /// anchor-residual subtraction. Internal — callers that need the
    /// residualised design must go through `design()` (which asserts no
    /// residual) or `design_with_anchor_rows()`.
    pub(super) fn evaluate_span_polynomial_design_raw(
        &self,
        values: &Array1<f64>,
        derivative_order: usize,
    ) -> Result<Array2<f64>, String> {
        let (left_ep, right_ep) = self.support_interval()?;
        let mut out = Array2::<f64>::zeros((values.len(), self.basis_dim));
        for (row_idx, &value) in values.iter().enumerate() {
            if !value.is_finite() {
                return Err(DeviationRuntimeError::InvalidInput {
                    reason: format!(
                        "deviation runtime design value at row {row_idx} is non-finite ({value})"
                    ),
                }
                .into());
            }
            if value < left_ep {
                if derivative_order == 0 {
                    out.row_mut(row_idx).assign(&self.span_coefficients[0].row(0));
                }
                continue;
            }
            if value > right_ep {
                if derivative_order == 0 {
                    out.row_mut(row_idx)
                        .assign(&self.right_boundary_value_row.view());
                }
                continue;
            }
            let span_idx = self.left_biased_span_index_for(value)?;
            let left = self.endpoint_points[span_idx];
            let t = value - left;
            let mut row = out.row_mut(row_idx);
            for (power, table) in self.span_coefficients.iter().enumerate().rev() {
                if power < derivative_order {
                    break;
                }
                let factor = falling_factorial(power, derivative_order);
                row.zip_mut_with(&table.row(span_idx), |sum, coefficient| {
                    *sum = *sum * t + factor * coefficient;
                });
            }
        }
        Ok(out)
    }

    /// Pure-span design (no anchor-residual subtraction). Callers must
    /// ensure the runtime has no anchor residual; otherwise use
    /// `design_with_anchor_rows`. Derivative paths are unaffected: the
    /// residual subtraction `n_row · M` is constant in the candidate
    /// argument, so its derivatives are identically zero.
    pub fn design(&self, values: &Array1<f64>) -> Result<Array2<f64>, String> {
        assert!(
            self.installed_flex_block.is_none(),
            "DeviationRuntime::design called on a runtime with an installed flex block; \
             use design_with_anchor_rows or design_at_training_with_residual instead"
        );
        self.evaluate_span_polynomial_design_raw(values, 0)
    }

    pub fn first_derivative_design(&self, values: &Array1<f64>) -> Result<Array2<f64>, String> {
        self.evaluate_span_polynomial_design_raw(values, 1)
    }

    pub(crate) fn integrated_derivative_penalty_with_nullity(
        &self,
        derivative_order: usize,
    ) -> Result<(Array2<f64>, usize), String> {
        let degree = self.degree();
        if derivative_order > degree {
            return Err(DeviationRuntimeError::InvalidInput {
                reason: format!(
                    "deviation penalty derivative order {derivative_order} exceeds the basis \
                     degree {degree}"
                ),
            }
            .into());
        }
        let penalty = integrated_derivative_penalty(
            &self.endpoint_points,
            &self.span_coefficients,
            derivative_order,
        );
        let (evals, _) = penalty.eigh(faer::Side::Lower).map_err(|e| {
            String::from(DeviationRuntimeError::NumericalFailure {
                reason: format!("deviation integrated penalty eigendecomposition failed: {e}"),
            })
        })?;
        let threshold = gam_solve::estimate::reml::reml_outer_engine::positive_eigenvalue_threshold(
            evals.as_slice().ok_or_else(|| {
                String::from(DeviationRuntimeError::NumericalFailure {
                    reason: "deviation penalty eigenvalues are not contiguous".to_string(),
                })
            })?,
        );
        let rank = evals.iter().filter(|&&value| value > threshold).count();
        let nullity = self.basis_dim.saturating_sub(rank);
        Ok((penalty, nullity))
    }

    pub(crate) fn structural_monotonicity_constraints(&self) -> LinearInequalityConstraints {
        LinearInequalityConstraints {
            a: self.monotonicity_constraint_rows.clone(),
            b: Array1::from_elem(
                self.monotonicity_constraint_rows.nrows(),
                self.monotonicity_eps - 1.0,
            ),
        }
    }

    // ── span geometry ──

    pub(super) fn span_count(&self) -> usize {
        self.endpoint_points.len().saturating_sub(1)
    }

    pub fn breakpoints(&self) -> &Array1<f64> {
        &self.endpoint_points
    }

    pub(super) fn span_interval(&self, span_idx: usize) -> Result<(f64, f64), String> {
        if span_idx >= self.span_count() {
            return Err(DeviationRuntimeError::InvalidInput {
                reason: format!(
                    "deviation span index {} out of range for {} spans",
                    span_idx,
                    self.span_count()
                ),
            }
            .into());
        }
        Ok((
            self.endpoint_points[span_idx],
            self.endpoint_points[span_idx + 1],
        ))
    }

    /// The span holding `value`; an interior breakpoint belongs to the span on
    /// its left (`span_index_for_breakpoints`).
    pub(super) fn left_biased_span_index_for(&self, value: f64) -> Result<usize, String> {
        span_index_for_breakpoints(
            self.endpoint_points.as_slice().ok_or_else(|| {
                String::from(DeviationRuntimeError::InvalidInput {
                    reason: "deviation runtime breakpoints are not contiguous".to_string(),
                })
            })?,
            value,
            "deviation span lookup",
        )
    }

    // ── local polynomials ──

    fn check_basis_index(&self, basis_idx: usize) -> Result<(), String> {
        if basis_idx < self.basis_dim {
            return Ok(());
        }
        Err(DeviationRuntimeError::InvalidInput {
            reason: format!(
                "deviation basis index {basis_idx} out of range for {} coefficients",
                self.basis_dim
            ),
        }
        .into())
    }

    /// The tables' rows on span `span_idx`, refused where `N` coefficients don't hold the degree.
    fn rows_on_span<const N: usize>(&self, span_idx: usize) -> Result<SpanRows<'_, N>, String> {
        if self.degree() >= N {
            return Err(DeviationRuntimeError::DimensionMismatch {
                reason: format!(
                    "a polynomial of {N} coefficients is read from a deviation of degree {}",
                    self.degree()
                ),
            }
            .into());
        }
        let (left, right) = self.span_interval(span_idx)?;
        let powers = std::array::from_fn(|power| {
            self.span_coefficients.get(power).map(|table| table.row(span_idx))
        });
        Ok(SpanRows { left, right, powers })
    }

    /// The tables' rows that hold at `value`. Strictly outside the knot support that is the row of
    /// the saturated tail values alone. An interior breakpoint uses the left span, so span-local
    /// highest derivatives match derivative designs.
    fn rows_at<const N: usize>(&self, value: f64) -> Result<SpanRows<'_, N>, String> {
        let (left_ep, right_ep) = self.support_interval()?;
        let (left, saturated) = if value < left_ep {
            (left_ep, self.span_coefficients[0].row(0))
        } else if value > right_ep {
            (right_ep, self.right_boundary_value_row.view())
        } else {
            return self.rows_on_span(self.left_biased_span_index_for(value)?);
        };
        let powers = std::array::from_fn(|power| (power == 0).then_some(saturated));
        Ok(SpanRows { left, right: left + 1.0, powers })
    }

    /// The deviation's own polynomial at `value`.
    pub(crate) fn local_polynomial_at<const N: usize>(
        &self,
        beta: ArrayView1<'_, f64>,
        value: f64,
    ) -> Result<LocalPolynomial<N>, String> {
        self.validate_beta_shape(beta, "deviation local polynomial")?;
        Ok(self.rows_at(value)?.read(|row| row.dot(&beta)))
    }

    /// Every basis function that is not zero around `value`, with its polynomial there.
    pub(crate) fn for_each_basis_polynomial_at<const N: usize>(
        &self,
        value: f64,
        mut visit: impl FnMut(usize, LocalPolynomial<N>) -> Result<(), String>,
    ) -> Result<(), String> {
        let rows = self.rows_at(value)?;
        for basis_idx in 0..self.basis_dim {
            let local = rows.read(|row| row[basis_idx]);
            if local.coefficients.iter().any(|&coefficient| coefficient != 0.0) {
                visit(basis_idx, local)?;
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn local_cubic_on_span(
        &self,
        beta: ArrayView1<'_, f64>,
        span_idx: usize,
    ) -> Result<exact_kernel::LocalSpanCubic, String> {
        self.validate_beta_shape(beta, "deviation local cubic coefficients")?;
        Ok(self.rows_on_span::<4>(span_idx)?.read(|row| row.dot(&beta)).into())
    }

    pub fn basis_span_cubic(
        &self,
        span_idx: usize,
        basis_idx: usize,
    ) -> Result<exact_kernel::LocalSpanCubic, String> {
        self.check_basis_index(basis_idx)?;
        Ok(self.rows_on_span::<4>(span_idx)?.read(|row| row[basis_idx]).into())
    }

    /// One basis function's cubic at `value`.
    pub fn basis_cubic_at(
        &self,
        basis_idx: usize,
        value: f64,
    ) -> Result<exact_kernel::LocalSpanCubic, String> {
        self.check_basis_index(basis_idx)?;
        Ok(self.rows_at::<4>(value)?.read(|row| row[basis_idx]).into())
    }

    /// [`Self::for_each_basis_polynomial_at`] for a cubic deviation.
    pub(crate) fn for_each_basis_cubic_at<F>(&self, value: f64, mut visit: F) -> Result<(), String>
    where
        F: FnMut(usize, exact_kernel::LocalSpanCubic) -> Result<(), String>,
    {
        self.for_each_basis_polynomial_at::<4>(value, |basis_idx, local| {
            visit(basis_idx, local.into())
        })
    }

    /// The deviation's own cubic at `value`.
    pub(crate) fn local_cubic_at(
        &self,
        beta: ArrayView1<'_, f64>,
        value: f64,
    ) -> Result<exact_kernel::LocalSpanCubic, String> {
        self.local_polynomial_at::<4>(beta, value).map(Into::into)
    }

    // ── tail value helpers ──

    /// Left-tail constant: deviation value at the leftmost breakpoint.
    /// For anchored I-spline bases this is the anchor value (typically 0).
    pub(super) fn left_tail_value(&self, beta: ArrayView1<'_, f64>) -> f64 {
        self.span_coefficients[0].row(0).dot(&beta)
    }

    /// Right-tail constant: deviation value at the rightmost breakpoint.
    /// For I-spline bases this is the saturated integral value.
    pub(super) fn right_tail_value(&self, beta: ArrayView1<'_, f64>) -> f64 {
        self.right_boundary_value_row.dot(&beta)
    }

    // ── monotonicity enforcement ──

    pub(super) fn support_interval(&self) -> Result<(f64, f64), String> {
        match (self.endpoint_points.first(), self.endpoint_points.last()) {
            (Some(&left), Some(&right)) => Ok((left, right)),
            _ => Err(DeviationRuntimeError::InvalidInput {
                reason: "deviation runtime is missing monotonicity support points".to_string(),
            }
            .into()),
        }
    }

    /// Whether `beta` meets every row of [`Self::structural_monotonicity_constraints`] to the
    /// tolerance the constrained solve enforces them to.
    pub(crate) fn monotonicity_feasible(
        &self,
        beta: &Array1<f64>,
        context: &str,
    ) -> Result<(), String> {
        self.validate_beta_shape(beta.view(), context)?;
        let rows = self.structural_monotonicity_constraints();
        let (violation, row) = gam_solve::pirls::ConstraintSet::from(rows)
            .max_scaled_violation(beta.view())
            .map_err(|error| format!("{context} monotonicity: {error}"))?;
        let tolerance = gam_solve::pirls::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL;
        let Some(row) = row.filter(|_| violation > tolerance) else {
            return Ok(());
        };
        let (left, right) = self.span_interval(row / self.degree())?;
        Err(DeviationRuntimeError::NumericalFailure {
            reason: format!(
                "{context} violates monotonicity on [{left:.6}, {right:.6}] (scaled violation \
                 {violation:.3e}, eps={:.3e})",
                self.monotonicity_eps
            ),
        }
        .into())
    }
}

#[cfg(test)]
mod breakpoint_tests {
    use super::breakpoints_from_knots;

    #[test]
    fn breakpoints_merge_only_exactly_repeated_knots_2469() {
        // 0.25 + 2⁻⁵⁰ is a distinct knot the basis opens a span at, closer to
        // 0.25 than any fixed tolerance would allow; exact repeats collapse.
        let near = 0.25 + 2.0_f64.powi(-50);
        let knots = [0.0, 0.0, 0.25, 0.25, near, 1.0, 1.0];
        let breakpoints = breakpoints_from_knots(&knots, "test").unwrap();
        assert_eq!(breakpoints, vec![0.0, 0.25, near, 1.0]);
    }
}

#[cfg(test)]
mod degree_tests {
    use super::*;

    fn runtime(degree: usize) -> DeviationRuntime {
        let knots = gam_terms::basis::monotone_warp_knots(-2.0, 1.0, degree, 2).expect("knots");
        DeviationRuntime::try_new(knots, degree, 0.0, degree).expect("runtime")
    }

    /// At degree `d` a deviation on simple knots has `d − 1` continuous derivatives on the whole
    /// line. The next one is a step: a link deviation's enters the row Hessian of a survival
    /// event at order three (gam#4592).
    #[test]
    fn the_degree_sets_the_smoothness_at_every_breakpoint_4592() {
        for degree in [3, 5] {
            let runtime = runtime(degree);
            let step = 1e-9;
            for (index, &knot) in runtime.breakpoints().iter().enumerate() {
                let sides = Array1::from(vec![knot - step, knot + step]);
                for order in 0..=degree {
                    let sides = runtime
                        .evaluate_span_polynomial_design_raw(&sides, order)
                        .expect("derivative");
                    let jump = (&sides.row(1) - &sides.row(0))
                        .iter()
                        .fold(0.0_f64, |largest, value| largest.max(value.abs()));
                    // Next to a jump of order one, a continuous derivative moves by its slope.
                    assert_eq!(
                        jump > 1e-3,
                        order == degree,
                        "degree {degree}, breakpoint {index}, order {order}: jump {jump:.3e}"
                    );
                }
            }
        }
    }

    /// The controls bound the derivative from below, meet it at both ends of a span, and mean the
    /// same function: `Σ_k b_k·C(n, k)·s^k·(1 − s)^{n−k}` is `w'`.
    #[test]
    fn the_controls_are_the_derivative_in_bernstein_form() {
        for degree in [3, 5] {
            let runtime = runtime(degree);
            let beta = Array1::from_shape_fn(runtime.basis_dim(), |k| (1.0 + k as f64).sin());
            let controls = runtime.monotonicity_constraint_rows.dot(&beta);
            for span in 0..runtime.span_count() {
                let (left, right) = runtime.span_interval(span).expect("span");
                let own = controls.slice(ndarray::s![degree * span..degree * (span + 1)]);
                for s in [0.0, 0.3, 0.5, 0.9, 1.0] {
                    let mut binomial = 1.0_f64;
                    let mut expected = 0.0_f64;
                    for (k, control) in own.iter().enumerate() {
                        let rest = (degree - 1 - k) as i32;
                        let share = f64::powi(s, k as i32) * f64::powi(1.0 - s, rest);
                        expected += binomial * control * share;
                        binomial *= (degree - 1 - k) as f64 / (k + 1) as f64;
                    }
                    let actual: f64 = (0..runtime.basis_dim())
                        .map(|basis| {
                            let t = s * (right - left);
                            let tables = &runtime.span_coefficients;
                            let powers = span_derivative(tables, span, basis, 1);
                            beta[basis] * powers.iter().rev().fold(0.0_f64, |sum, c| sum * t + c)
                        })
                        .sum();
                    assert!(
                        (actual - expected).abs() <= 1e-12,
                        "degree {degree}, span {span} at {s}: {actual} against {expected}"
                    );
                }
            }
        }
    }

    /// The local polynomials are the design: past both ends, inside, and at a breakpoint. A reader
    /// with too few coefficients is refused.
    #[test]
    fn the_local_polynomials_sum_to_the_design_at_any_degree() {
        for degree in [3, 5] {
            let runtime = runtime(degree);
            let beta = Array1::from_shape_fn(runtime.basis_dim(), |k| (1.0 + k as f64).sin());
            let (first, last) = runtime.support_interval().expect("support");
            let values = Array1::from(vec![first - 3.0, first, first + 0.4, -1.0, 0.7, last + 2.0]);
            let expected = runtime.design(&values).expect("design").dot(&beta);
            for (&value, expected) in values.iter().zip(expected) {
                let at = |local: &LocalPolynomial<6>| {
                    let t = value - local.left;
                    local.coefficients.iter().rev().fold(0.0_f64, |sum, c| sum * t + c)
                };
                let own = runtime.local_polynomial_at(beta.view(), value).expect("polynomial");
                let mut sum = 0.0;
                runtime
                    .for_each_basis_polynomial_at(value, |basis, local| {
                        sum += beta[basis] * at(&local);
                        Ok(())
                    })
                    .expect("basis polynomials");
                assert!((at(&own) - expected).abs() <= 1e-12, "degree {degree} at {value}");
                assert!((sum - expected).abs() <= 1e-12, "degree {degree} at {value}");
            }
            assert_eq!(runtime.local_cubic_at(beta.view(), 0.0).is_ok(), degree == 3);
            assert_eq!(runtime.cubic_tables().is_ok(), degree == 3);
        }
    }

    /// `∫(w^(k))²` by the tables against the sum over a fine midpoint grid of the design.
    #[test]
    fn a_penalty_is_the_integral_of_the_squared_derivative_at_any_degree() {
        for degree in [3, 5] {
            let runtime = runtime(degree);
            let beta = Array1::from_shape_fn(runtime.basis_dim(), |k| (2.0 + k as f64).cos());
            let (first, last) = runtime.support_interval().expect("support");
            let nodes = 40_000;
            let width = (last - first) / nodes as f64;
            let grid = Array1::from_shape_fn(nodes, |i| first + (i as f64 + 0.5) * width);
            for order in 0..=degree {
                let (penalty, _) =
                    runtime.integrated_derivative_penalty_with_nullity(order).expect("penalty");
                let exact = beta.dot(&penalty.dot(&beta));
                let curve = runtime
                    .evaluate_span_polynomial_design_raw(&grid, order)
                    .expect("derivative")
                    .dot(&beta);
                let sum = curve.dot(&curve) * width;
                assert!(exact > 0.0, "degree {degree}, order {order}");
                assert!(
                    (exact - sum).abs() <= 1e-3 * exact,
                    "degree {degree}, order {order}: {exact} against {sum}"
                );
            }
        }
    }
}
