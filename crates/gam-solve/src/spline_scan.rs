//! Exact O(n) state-space polynomial smoothing spline ("the scan").
//!
//! The order-`m` intrinsic Gaussian prior whose penalized posterior mean is the
//! degree-`(2m−1)` smoothing spline (penalty `λ∫(f^{(m)})²`) is a Markov process
//! in the state `α(x) = (f, f′, …, f^{(m−1)})`: an `m`-fold integrated Wiener
//! process. A Kalman filter and a backward smoother over the x-sorted
//! observations therefore compute the exact smoothing-spline posterior (mean,
//! derivatives, pointwise variance), and the filter's innovations compute the
//! exact restricted (REML) likelihood, both in O(n) (Wahba 1978; Kohn and Ansley
//! 1987; Durbin and Koopman).
//!
//! Supported orders are `m ∈ {1, 2, 3}` (`MAX_ORDER`): the linear (`λ∫f′²`),
//! cubic (`λ∫f″²`) and quintic (`λ∫(f‴)²`) smoothing splines.
//!
//! Model, after sorting and pooling tied abscissae (precision-weighted):
//!
//! ```text
//! α_{t+1} = T(δ_t) α_t + η_t,   η_t ~ N(0, σ² q Q̄(δ_t)),   q = 1/λ,
//! y_t     = f(x_t) + ε_t,       ε_t ~ N(0, σ²/w_t),
//! ```
//!
//! with a flat prior on the degree-`<m` polynomials the penalty leaves alone.
//!
//! - `filter` runs the recursion with the exact derivatives of the restricted
//!   likelihood in `log λ`, for several `λ` in one pass.
//! - `select` finds the global maximum of that likelihood over `log λ`, with
//!   `σ²` profiled out, in a number of passes that does not grow with `n`.
//! - This module pools the data, smooths at the selected `λ`, and predicts.
//!
//! The smoother and the off-knot prediction are one operation: the law of a
//! state given one side of it and the state at the next knot
//! (`filter::Conditional`). It conditions a triangular factor on scalar
//! observations and inverts nothing, so nearly coincident abscissae and extreme
//! `λ` cost no accuracy in the covariances.

use std::num::{NonZeroU64, NonZeroUsize};

mod filter;
mod select;

use filter::{Conditional, Matrix, Moments};

/// The largest supported smoothing-spline order. The coefficient tables in
/// `filter` stop here; no result depends on it beyond which orders are accepted.
const MAX_ORDER: usize = 3;

/// Why the scan returned no fit.
#[derive(Clone, Debug, PartialEq)]
pub enum SplineScanError {
    /// The data or the order violate the scan's contract.
    InvalidInput(String),
    /// A polynomial of degree below the order reproduces the response to
    /// rounding, so neither the noise variance nor `λ` is estimable.
    NoResidual {
        log_lambda: f64,
        residual: f64,
        resolution: f64,
    },
    /// A quantity that must be finite, or finite and positive, was not.
    Arithmetic {
        log_lambda: f64,
        quantity: &'static str,
    },
    /// The first abscissae are so tightly clustered against the gap that
    /// follows them that double precision cannot resolve the posterior mean.
    UnresolvedSpacing { standard_errors: f64 },
}

impl std::fmt::Display for SplineScanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInput(reason) => f.write_str(reason),
            Self::NoResidual {
                log_lambda,
                residual,
                resolution,
            } => write!(
                f,
                "spline scan: the residual energy {residual:e} at log lambda {log_lambda} is \
                 within the rounding of the response ({resolution:e}), so the noise variance is \
                 not estimable"
            ),
            Self::Arithmetic {
                log_lambda,
                quantity,
            } => write!(
                f,
                "spline scan: the {quantity} is not a usable number at log lambda {log_lambda}"
            ),
            Self::UnresolvedSpacing { standard_errors } => write!(
                f,
                "spline scan: the leading abscissae are too unevenly spaced to resolve the \
                 fitted curve (rounding error of {standard_errors:e} posterior standard \
                 deviations)"
            ),
        }
    }
}

impl std::error::Error for SplineScanError {}

/// One pooled (distinct-abscissa) observation node.
#[derive(Clone, Copy, Debug)]
struct PooledNode {
    x: f64,
    /// Precision-weighted mean of the tied responses.
    y: f64,
    /// Total weight of the pooled ties (observation variance is `σ²/w`).
    w: f64,
}

impl PooledNode {
    /// Pool another observation at this abscissa. Returns the weighted scatter
    /// the merge moves inside the tie.
    fn absorb(&mut self, y: f64, w: f64) -> f64 {
        let total = self.w + w;
        let step = y - self.y;
        let scatter = self.w * w / total * step * step;
        self.y = (self.y * self.w + y * w) / total;
        self.w = total;
        scatter
    }
}

/// The training data as the filter reads them.
struct PooledData {
    nodes: Vec<PooledNode>,
    /// Weighted scatter of the responses within ties, part of the profiled `σ²`.
    within_ties: f64,
    /// Original row count.
    rows: usize,
    /// The response value subtracted from every `y`.
    origin: f64,
}

impl PooledData {
    /// Sort, centre the response, and pool tied abscissae.
    ///
    /// Centring must precede pooling. A weighted tied-row mean formed from the
    /// absolute response level leaks that level through floating-point products
    /// before the filter sees the data.
    fn new(x: &[f64], y: &[f64], w: &[f64], order: usize) -> Result<Self, SplineScanError> {
        let rows = x.len();
        let invalid =
            |reason: String| SplineScanError::InvalidInput(format!("spline scan: {reason}"));
        if y.len() != rows || w.len() != rows {
            return Err(invalid(format!(
                "length mismatch x={rows}, y={}, w={}",
                y.len(),
                w.len()
            )));
        }
        for i in 0..rows {
            // A weight whose reciprocal is subnormal has no usable variance.
            if !(x[i].is_finite() && y[i].is_finite() && w[i] > 0.0 && w[i].recip().is_normal()) {
                return Err(invalid(format!(
                    "unusable input at row {i} (x={}, y={}, w={})",
                    x[i], y[i], w[i]
                )));
            }
        }
        let mut sorted: Vec<usize> = (0..rows).collect();
        sorted.sort_by(|&i, &j| x[i].total_cmp(&x[j]));
        let origin = sorted.first().map_or(0.0, |&i| y[i]);
        let mut nodes: Vec<PooledNode> = Vec::new();
        let mut within_ties = 0.0;
        for i in sorted {
            let centred = y[i] - origin;
            if !centred.is_finite() {
                return Err(invalid(format!(
                    "the centred response overflows at row {i}"
                )));
            }
            match nodes.last_mut() {
                Some(last) if last.x == x[i] => within_ties += last.absorb(centred, w[i]),
                _ => nodes.push(PooledNode {
                    x: x[i],
                    y: centred,
                    w: w[i],
                }),
            }
        }
        // The null space takes `order` abscissae; σ² needs one more.
        if nodes.len() <= order {
            return Err(invalid(format!(
                "order {order} needs at least {} distinct abscissae, got {}",
                order + 1,
                nodes.len()
            )));
        }
        within_ties += pool_leading_near_ties(&mut nodes, order);
        Ok(Self {
            nodes,
            within_ties,
            rows,
            origin,
        })
    }
}

/// Pool near-coincident abscissae among the first `order + 1`, which fix the
/// polynomial null space. Returns the scatter the merges move inside ties.
///
/// Two of them `δ` apart inside a stretch of length `D` fix a slope of size
/// `y/δ` that the rest of the stretch must cancel, which costs the fitted mean
/// `ε D/δ` of relative accuracy. Merging them moves an observation by the
/// fraction `δ/D` of the stretch instead. The two errors are equal at
/// `δ/D = √ε`, and below that the merge is the smaller one. Later near-ties
/// meet a proper state and cost nothing.
fn pool_leading_near_ties(nodes: &mut Vec<PooledNode>, order: usize) -> f64 {
    let mut leading: Vec<PooledNode> = nodes[..=order].to_vec();
    let mut taken = leading.len();
    let mut scatter = 0.0;
    while taken < nodes.len() {
        let stretch = leading[order].x - leading[0].x;
        let tight =
            (0..order).find(|&i| leading[i + 1].x - leading[i].x < f64::EPSILON.sqrt() * stretch);
        let Some(i) = tight else { break };
        let merged = leading.remove(i + 1);
        scatter += leading[i].absorb(merged.y, merged.w);
        leading.push(nodes[taken]);
        taken += 1;
    }
    nodes.splice(..taken, leading);
    scatter
}

/// Fitted exact smoothing-spline posterior on the pooled knots.
#[derive(Clone, Debug)]
pub struct SplineScanFit {
    /// Smoothing-spline order `m` (penalize `∫(f^{(m)})²`); state dimension.
    /// `m = 1` is the random-walk/linear smoother, `m = 2` the cubic smoother,
    /// `m = 3` the quintic smoother.
    pub order: usize,
    /// Distinct sorted abscissae (pooled knots).
    pub knots: Vec<f64>,
    /// Smoothed posterior mean of `f` at each knot.
    pub mean: Vec<f64>,
    /// Smoothed posterior mean of `f′` at each knot, present only for order
    /// `m ≥ 2`. At `m = 1` the latent process is Brownian motion, which has NO
    /// pointwise derivative state (it is a.s. nondifferentiable), so this is
    /// `None` rather than a fabricated zero.
    pub deriv: Option<Vec<f64>>,
    /// Posterior variance of `f` at each knot (scaled by `sigma2`).
    pub var: Vec<f64>,
    /// Selected (or supplied) log smoothing parameter `log λ`.
    log_lambda: f64,
    /// Profiled (or supplied) observation variance σ².
    pub sigma2: f64,
    /// Concentrated diffuse restricted log-likelihood at the optimum, up to a
    /// λ- and data-independent additive constant. Differences across λ are
    /// exact REML criterion differences.
    pub restricted_loglik: f64,
    /// Ordinary fully normalized Gaussian log-likelihood at the fitted mean
    /// and profiled observation variance. Unlike `restricted_loglik`, this is
    /// on the common data-likelihood scale consumed by conditional AIC.
    pub log_likelihood: f64,
    /// Original training row count (pre-pooling; ties collapse to fewer
    /// knots), retained for every sample-size-based post-fit calculation.
    training_sample_size: NonZeroUsize,
    /// Weighted DATA residual sum of squares `Σ wᵢ (yᵢ − f̂(xᵢ))²` at the
    /// smoothed posterior mean. Stored explicitly because the profiled
    /// innovations quadratic `σ̂²·(n − order)` is the REML objective's
    /// quadratic — data residual energy PLUS process/roughness energy at the
    /// posterior mode — and is therefore NOT the Gaussian deviance.
    pub data_sse: f64,
    /// Smoothed states `(f, …, f^{(m−1)})`, `m` per knot.
    state: Vec<f64>,
    /// Smoothed state covariances at unit `σ²`, upper triangle row by row,
    /// `m(m+1)/2` per knot.
    cov: Vec<f64>,
    /// `G_t`, `m²` per knot row by row, with `Cov(α_t, α_{t+1} | y) =
    /// G_t Cov(α_{t+1} | y)`. The last knot has none and stores zeros.
    gain: Vec<f64>,
    /// Pooled observation weight per knot (sum of tied raw weights).
    node_weight: Vec<f64>,
}

/// Fit at a fixed `log λ` and order `m ∈ {1, 2, 3}`, with `σ²` supplied or
/// profiled.
pub fn fit_spline_scan_at(
    x: &[f64],
    y: &[f64],
    w: &[f64],
    log_lambda: f64,
    sigma2: Option<f64>,
    order: usize,
) -> Result<SplineScanFit, SplineScanError> {
    fn at<const M: usize>(
        x: &[f64],
        y: &[f64],
        w: &[f64],
        log_lambda: f64,
        sigma2: Option<f64>,
    ) -> Result<SplineScanFit, SplineScanError> {
        smooth::<M>(&PooledData::new(x, y, w, M)?, w, log_lambda, sigma2)
    }
    match order {
        1 => at::<1>(x, y, w, log_lambda, sigma2),
        2 => at::<2>(x, y, w, log_lambda, sigma2),
        3 => at::<3>(x, y, w, log_lambda, sigma2),
        _ => Err(unsupported_order(order)),
    }
}

/// Fit with `log λ` at the global maximum of the concentrated diffuse
/// restricted likelihood over its resolvable domain.
pub fn fit_spline_scan(
    x: &[f64],
    y: &[f64],
    w: &[f64],
    order: usize,
) -> Result<SplineScanFit, SplineScanError> {
    fn selected<const M: usize>(
        x: &[f64],
        y: &[f64],
        w: &[f64],
    ) -> Result<SplineScanFit, SplineScanError> {
        let data = PooledData::new(x, y, w, M)?;
        let selection = select::Criterion::<M> { data: &data }.maximize()?;
        log::debug!(
            "spline scan: order {M}, {} knots, log lambda {} after {} likelihood evaluations",
            data.nodes.len(),
            selection.point.rho,
            selection.evaluations
        );
        smooth::<M>(&data, w, selection.point.rho, None)
    }
    match order {
        1 => selected::<1>(x, y, w),
        2 => selected::<2>(x, y, w),
        3 => selected::<3>(x, y, w),
        _ => Err(unsupported_order(order)),
    }
}

fn unsupported_order(order: usize) -> SplineScanError {
    SplineScanError::InvalidInput(format!(
        "spline scan: order must be in 1..={MAX_ORDER}, got {order}"
    ))
}

/// The posterior at one `λ`: a filter pass forward and a smoothing pass back.
fn smooth<const M: usize>(
    data: &PooledData,
    row_weights: &[f64],
    log_lambda: f64,
    sigma2: Option<f64>,
) -> Result<SplineScanFit, SplineScanError> {
    let q = gam_problem::checked_exp_log_strength(-log_lambda)
        .map_err(|error| SplineScanError::InvalidInput(format!("spline scan: {error}")))?;
    let nodes = &data.nodes;
    let mut moments = Moments::<M>::with_capacity(nodes.len());
    let sums = filter::run::<M, 1>(nodes, [q], Some(&mut moments));
    let residual_dof = (data.rows - M) as f64;
    let energy = sums.energy.0[0] + data.within_ties;
    let sigma2 = sigma2.unwrap_or(energy / residual_dof);
    if !(sigma2.is_finite() && sigma2 > 0.0) {
        return Err(SplineScanError::Arithmetic {
            log_lambda,
            quantity: "noise variance",
        });
    }
    // The filter's covariance is at σ² = 1. Squared, this limit is √ε of a
    // posterior variance.
    let standard_errors = moments.mean_rounding / sigma2.sqrt();
    if standard_errors > f64::EPSILON.powf(0.25) {
        return Err(SplineScanError::UnresolvedSpacing { standard_errors });
    }
    // Up to λ- and σ-free constants. At the profiled σ² the last term is the
    // constant `residual_dof`.
    let restricted_loglik =
        -0.5 * (sums.log_variance[0] + residual_dof * sigma2.ln() + energy / sigma2);

    let gain = smooth_backwards(nodes, q, &mut moments);
    let Moments {
        mean: mut state,
        factor: cov,
        ..
    } = moments;

    // Rows within a tie scatter about the tie's mean, which misses the curve by
    // one amount.
    let data_sse = data.within_ties
        + nodes
            .iter()
            .zip(state.chunks_exact(M))
            .map(|(node, state)| node.w * (node.y - state[0]) * (node.y - state[0]))
            .sum::<f64>();
    // The normalizer needs the raw weights: a tie's summed weight does not
    // carry the sum of their logarithms.
    let sum_log_weights = row_weights.iter().map(|weight| weight.ln()).sum::<f64>();
    let log_likelihood = -0.5
        * (data_sse / sigma2 + data.rows as f64 * (std::f64::consts::TAU.ln() + sigma2.ln())
            - sum_log_weights);
    // Everything invariant to the response's origin is formed; restore it.
    for level in state.iter_mut().step_by(M) {
        *level += data.origin;
    }
    if !(restricted_loglik.is_finite()
        && log_likelihood.is_finite()
        && state
            .iter()
            .chain(&cov)
            .chain(&gain)
            .all(|value| value.is_finite()))
    {
        return Err(SplineScanError::Arithmetic {
            log_lambda,
            quantity: "smoothed posterior",
        });
    }
    Ok(SplineScanFit {
        order: M,
        knots: nodes.iter().map(|node| node.x).collect(),
        mean: column(&state, M, 0),
        deriv: (M >= 2).then(|| column(&state, M, 1)),
        var: level_variances(&cov, M, sigma2),
        log_lambda,
        sigma2,
        restricted_loglik,
        log_likelihood,
        training_sample_size: NonZeroUsize::new(data.rows)
            .expect("pooled data hold at least one row"),
        data_sse,
        state,
        cov,
        gain,
        node_weight: nodes.iter().map(|node| node.w).collect(),
    })
}

/// Replace the filtered moments by smoothed ones, last node first, and return
/// the lag-one gains.
///
/// Given the state at node `t + 1`, the later data say nothing more about node
/// `t`. So each step conditions the filtered law of node `t` on that state and
/// then averages over the state's own smoothed law. The first `M − 1` nodes
/// have no proper filtered law; theirs is built from the next state backwards,
/// through the increment and the observations up to `t`.
fn smooth_backwards<const M: usize>(
    nodes: &[PooledNode],
    q: f64,
    moments: &mut Moments<M>,
) -> Vec<f64> {
    let last = nodes.len() - 1;
    let mut gains = vec![0.0; M * M * nodes.len()];
    let mut level = [0.0; M];
    level[0] = 1.0;
    let mut next_mean: [f64; M] = std::array::from_fn(|i| moments.mean[last * M + i]);
    let mut next_covariance = scalars(&moments.factor_at(last));
    store_symmetric(&mut moments.factor, last, &next_covariance);
    for t in (0..last).rev() {
        let node = nodes[t];
        let delta = nodes[t + 1].x - node.x;
        let conditional = if t + 1 >= M {
            let mut conditional = Conditional::<M, 1> {
                factor: moments.factor_at(t),
                known: std::array::from_fn(|i| [moments.mean[t * M + i]]),
                next: [[0.0; M]; M],
            };
            conditional.observe_next(delta, q);
            conditional
        } else {
            let mut conditional = Conditional::<M, 1>::from_next(delta, q);
            conditional.observe(&level, node.w.recip(), &[node.y], &[0.0; M]);
            // At most one node is earlier here, so its increment to node `t` is
            // independent of everything already conditioned on.
            for earlier in &nodes[..t] {
                let reach = node.x - earlier.x;
                let back = filter::shift_matrix::<M>(&filter::TRANSITION, -reach);
                let spread = q * filter::unit_level_variance(M) * reach.powi(2 * M as i32 - 1);
                conditional.observe(
                    &back[0],
                    earlier.w.recip() + spread,
                    &[earlier.y],
                    &[0.0; M],
                );
            }
            conditional
        };
        let gain = conditional.next;
        let mut covariance = scalars(&conditional.factor);
        let carried = product(&gain, &next_covariance);
        for i in 0..M {
            for j in 0..M {
                covariance[i][j] += dot(&carried[i], &gain[j]);
            }
        }
        next_mean = std::array::from_fn(|i| conditional.known[i][0] + dot(&gain[i], &next_mean));
        next_covariance = covariance;
        moments.mean[t * M..(t + 1) * M].copy_from_slice(&next_mean);
        store_symmetric(&mut moments.factor, t, &next_covariance);
        gains[t * M * M..(t + 1) * M * M].copy_from_slice(gain.as_flattened());
    }
    gains
}

fn dot<const M: usize>(left: &[f64; M], right: &[f64; M]) -> f64 {
    (0..M).map(|k| left[k] * right[k]).sum()
}

fn product<const M: usize>(left: &Matrix<M>, right: &Matrix<M>) -> Matrix<M> {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..M).map(|k| left[i][k] * right[k][j]).sum()))
}

/// `rowᵀ S row`.
fn quadratic<const M: usize>(row: &[f64; M], symmetric: &Matrix<M>) -> f64 {
    (0..M).map(|i| row[i] * dot(&symmetric[i], row)).sum()
}

fn scalars<const M: usize>(factor: &filter::Factor<M, 1>) -> Matrix<M> {
    factor.dense().map(|row| row.map(|entry| entry.0[0]))
}

/// Write a symmetric matrix as the `node`-th upper triangle of `packed`.
fn store_symmetric<const M: usize>(packed: &mut [f64], node: usize, symmetric: &Matrix<M>) {
    let mut at = node * Moments::<M>::PACKED;
    for i in 0..M {
        packed[at..at + M - i].copy_from_slice(&symmetric[i][i..]);
        at += M - i;
    }
}

/// Read back what [`store_symmetric`] wrote.
fn load_symmetric<const M: usize>(packed: &[f64], node: usize) -> Matrix<M> {
    let mut symmetric = [[0.0; M]; M];
    let mut at = node * Moments::<M>::PACKED;
    for i in 0..M {
        for j in i..M {
            symmetric[i][j] = packed[at + j - i];
            symmetric[j][i] = packed[at + j - i];
        }
        at += M - i;
    }
    symmetric
}

fn column(state: &[f64], order: usize, index: usize) -> Vec<f64> {
    state.iter().skip(index).step_by(order).copied().collect()
}

fn level_variances(cov: &[f64], order: usize, sigma2: f64) -> Vec<f64> {
    cov.iter()
        .step_by(order * (order + 1) / 2)
        .map(|variance| variance * sigma2)
        .collect()
}

/// Lossless serializable snapshot of a [`SplineScanFit`] (#1034).
///
/// Carries exactly the smoother state the Gaussian-bridge `predict` replays:
/// pooled knots, smoothed `(f, f′, …, f^{(m−1)})` states (`m` per knot),
/// smoothed state covariances (unit-σ² scale, symmetric — stored as the
/// upper triangle row-major, `m(m+1)/2` per knot), lag-one gains (full
/// `m×m` row-major — gains are NOT symmetric), pooled node weights, and the
/// required fit scalars. `q = e^{−log λ}` and the public `mean`/`deriv`/`var`
/// views are derived on restore rather than stored, so a snapshot cannot go
/// internally inconsistent. Every field is required: a snapshot that predates
/// the current statistical contract must be regenerated rather than guessed.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct SplineScanState {
    /// Smoothing-spline order `m ∈ {1, 2, 3}`.
    pub order: usize,
    pub knots: Vec<f64>,
    /// Smoothed `(f, f′, …, f^{(m−1)})` per knot, row-major (`m` per knot).
    pub state: Vec<f64>,
    /// Smoothed covariance per knot at unit-σ² scale, upper triangle row-major
    /// (`m(m+1)/2` per knot): `[c00, c01, …, c0,m−1, c11, …, c_{m−1,m−1}]`.
    pub cov: Vec<f64>,
    /// Lag-one gain per knot, full `m×m` row-major (`m²` per knot); the
    /// last knot's gain is structurally unused and stored as written.
    pub gain: Vec<f64>,
    /// Pooled (tied-abscissa summed) observation weight per knot.
    pub node_weight: Vec<f64>,
    pub log_lambda: f64,
    pub sigma2: f64,
    pub restricted_loglik: f64,
    /// Ordinary fully normalized weighted Gaussian log-likelihood. Required on
    /// the wire because the raw per-row weights needed for its normalizer are
    /// deliberately not retained after tied abscissae are pooled.
    pub log_likelihood: f64,
    /// Original training row count. Required on the wire.
    pub training_sample_size: NonZeroU64,
    /// Weighted data residual sum of squares `Σ wᵢ (yᵢ − f̂(xᵢ))²` at the
    /// smoothed mean — the Gaussian deviance. Stored because it cannot be
    /// recovered from the profiled σ² (whose quadratic also carries
    /// process/roughness energy) and the raw rows are not retained.
    pub data_sse: f64,
}

impl SplineScanFit {
    /// Snapshot the full smoother state for persistence (#1034).
    pub fn to_state(&self) -> SplineScanState {
        SplineScanState {
            order: self.order,
            knots: self.knots.clone(),
            state: self.state.clone(),
            cov: self.cov.clone(),
            gain: self.gain.clone(),
            node_weight: self.node_weight.clone(),
            log_lambda: self.log_lambda,
            sigma2: self.sigma2,
            restricted_loglik: self.restricted_loglik,
            log_likelihood: self.log_likelihood,
            training_sample_size: NonZeroU64::new(
                u64::try_from(self.training_sample_size.get())
                    .expect("SplineScanFit row count exceeds the persistence format"),
            )
            .expect("SplineScanFit construction requires training rows"),
            data_sse: self.data_sse,
        }
    }

    /// Rebuild the exact in-memory fit from a persisted snapshot (#1034).
    ///
    /// Validates shape, finiteness, strict knot ordering, positive weights and
    /// σ², so a corrupt payload fails loudly here instead of inside a later
    /// `predict`. The restored fit replays the Gaussian bridge bit-for-bit:
    /// every field `predict`/`edf` reads is either stored
    /// verbatim or derived by the same expressions the fitter uses.
    pub fn from_state(state: &SplineScanState) -> Result<Self, String> {
        let order = state.order;
        if order == 0 || order > MAX_ORDER {
            return Err(format!(
                "spline scan state: order must be in 1..={MAX_ORDER}, got {order}"
            ));
        }
        let m = state.knots.len();
        if m < order + 1 {
            return Err(format!(
                "spline scan state: order {order} needs at least {} knots, got {m}",
                order + 1
            ));
        }
        let tri = order * (order + 1) / 2;
        if state.state.len() != order * m
            || state.cov.len() != tri * m
            || state.gain.len() != order * order * m
            || state.node_weight.len() != m
        {
            return Err(format!(
                "spline scan state: inconsistent lengths (order={order}, m={m}, state={}, cov={}, gain={}, weights={})",
                state.state.len(),
                state.cov.len(),
                state.gain.len(),
                state.node_weight.len()
            ));
        }
        let all = state
            .state
            .iter()
            .chain(&state.cov)
            .chain(&state.gain)
            .chain(&state.knots)
            .chain(&state.node_weight);
        for (i, v) in all.enumerate() {
            if !v.is_finite() {
                return Err(format!("spline scan state: non-finite entry at {i}"));
            }
        }
        gam_problem::validate_log_strength(state.log_lambda)
            .map_err(|error| format!("spline scan state: {error}"))?;
        if !(state.restricted_loglik.is_finite()
            && state.log_likelihood.is_finite()
            && state.sigma2.is_finite()
            && state.sigma2 > 0.0)
        {
            return Err(format!(
                "spline scan state: invalid scalars (log_lambda={}, sigma2={}, \
                 restricted_loglik={}, log_likelihood={})",
                state.log_lambda, state.sigma2, state.restricted_loglik, state.log_likelihood
            ));
        }
        if !(state.data_sse.is_finite() && state.data_sse >= 0.0) {
            return Err(format!(
                "spline scan state: invalid data_sse {}",
                state.data_sse
            ));
        }
        if state.knots.windows(2).any(|kk| !(kk[0] < kk[1])) {
            return Err("spline scan state: knots must be strictly increasing".to_string());
        }
        if state.node_weight.iter().any(|&w| w <= 0.0) {
            return Err("spline scan state: node weights must be positive".to_string());
        }
        let sigma2 = state.sigma2;
        let training_sample_size =
            usize::try_from(state.training_sample_size.get()).map_err(|_| {
                format!(
                    "spline scan state: training_sample_size {} exceeds this platform's usize",
                    state.training_sample_size
                )
            })?;
        Ok(Self {
            order,
            knots: state.knots.clone(),
            mean: column(&state.state, order, 0),
            deriv: (order >= 2).then(|| column(&state.state, order, 1)),
            var: level_variances(&state.cov, order, sigma2),
            log_lambda: state.log_lambda,
            sigma2,
            restricted_loglik: state.restricted_loglik,
            log_likelihood: state.log_likelihood,
            training_sample_size: NonZeroUsize::new(training_sample_size)
                .expect("nonzero wire count remains nonzero after conversion"),
            data_sse: state.data_sse,
            state: state.state.clone(),
            cov: state.cov.clone(),
            gain: state.gain.clone(),
            node_weight: state.node_weight.clone(),
        })
    }

    /// Exact posterior `(mean, variance)` of `f` at an arbitrary abscissa.
    ///
    /// Between two knots this is the Gaussian bridge given both flanking states,
    /// averaged over their joint smoothed law. Outside the knots it extrapolates
    /// the boundary state: a polynomial mean, and a variance that grows with the
    /// distance.
    pub fn predict(&self, x_new: f64) -> Result<(f64, f64), String> {
        if !x_new.is_finite() {
            return Err("spline scan: non-finite prediction abscissa".to_string());
        }
        let (mean, variance) = match self.order {
            1 => self.level_at::<1>(x_new),
            2 => self.level_at::<2>(x_new),
            3 => self.level_at::<3>(x_new),
            order => return Err(unsupported_order(order).to_string()),
        };
        Ok((mean, variance * self.sigma2))
    }

    /// Mean, and variance at unit `σ²`, of `f(x_new)`.
    fn level_at<const M: usize>(&self, x_new: f64) -> (f64, f64) {
        let state = |knot: usize| -> [f64; M] { std::array::from_fn(|i| self.state[knot * M + i]) };
        let q = (-self.log_lambda).exp();
        let after = self.knots.partition_point(|&knot| knot <= x_new);
        if after == 0 || after == self.knots.len() {
            let end = after.saturating_sub(1);
            let step = x_new - self.knots[end];
            let row = filter::shift_matrix::<M>(&filter::TRANSITION, step)[0];
            let spread = q * filter::unit_level_variance(M) * step.abs().powi(2 * M as i32 - 1);
            return (
                dot(&row, &state(end)),
                quadratic(&row, &load_symmetric(&self.cov, end)) + spread,
            );
        }
        let before = after - 1;
        let behind = x_new - self.knots[before];
        if behind == 0.0 {
            return (
                state(before)[0],
                load_symmetric::<M>(&self.cov, before)[0][0],
            );
        }
        let mut bridge = Conditional::<M, M> {
            factor: filter::noise_factor(behind, filter::noise_pivots(behind), q),
            known: filter::shift_matrix(&filter::TRANSITION, behind),
            next: [[0.0; M]; M],
        };
        bridge.observe_next(self.knots[after] - x_new, q);
        let (left, right) = (bridge.known[0], bridge.next[0]);
        let right_covariance = load_symmetric::<M>(&self.cov, after);
        let gain: Matrix<M> =
            std::array::from_fn(|i| std::array::from_fn(|j| self.gain[(before * M + i) * M + j]));
        let lag_one = product(&gain, &right_covariance);
        let across: f64 = (0..M).map(|i| left[i] * dot(&lag_one[i], &right)).sum();
        (
            dot(&left, &state(before)) + dot(&right, &state(after)),
            scalars(&bridge.factor)[0][0]
                + quadratic(&left, &load_symmetric(&self.cov, before))
                + quadratic(&right, &right_covariance)
                + 2.0 * across,
        )
    }

    /// Exact effective degrees of freedom of the fitted smoother.
    ///
    /// For a Gaussian smoother the influence (hat) matrix is
    /// `S = Cov_post · W / σ²` (posterior mean is linear in `y` with that
    /// exact coefficient matrix), so
    /// `EDF = tr(S) = tr(W · Cov_post) / σ² = Σ_t w_t · Var_smoothed(f_t) / σ²`.
    /// This is the standard Gaussian-process identity — no second smoother
    /// pass and no approximation. Tied abscissae pool exactly: each raw row
    /// `i` in tie-group `k` contributes `∂f̂(x_k)/∂y_i = C̃_kk · w_i` (the
    /// pooled mean `ȳ_k` is precision-weighted), so the raw-row trace
    /// `Σ_i w_i · C̃_{k(i),k(i)}` collapses to `Σ_k W_k · C̃_kk` with the
    /// pooled weights `W_k`. The covariance is stored at unit-σ² scale
    /// (`C̃ = Cov_post / σ²`), so the σ² factors cancel exactly.
    pub fn edf(&self) -> f64 {
        self.node_weight
            .iter()
            .zip(self.cov.iter().step_by(self.order * (self.order + 1) / 2))
            .map(|(weight, variance)| weight * variance)
            .sum()
    }

    /// Selected smoothing parameter `λ = e^{log λ}` (#1046).
    pub fn lambda(&self) -> f64 {
        gam_problem::checked_exp_log_strength(self.log_lambda)
            .expect("SplineScanFit construction validates its private log strength")
    }

    pub fn log_lambda(&self) -> f64 {
        self.log_lambda
    }

    /// Number of original training rows / experimental units.
    pub fn training_sample_size(&self) -> usize {
        self.training_sample_size.get()
    }

    /// Restricted degrees of freedom `n − order` that the profiled `σ̂²`
    /// divides the innovations quadratic by.
    ///
    /// Every posterior covariance of the scan scales with `σ²` at fixed `λ`,
    /// and the diffuse restricted likelihood is `∝ σ^{−(n−order)}·
    /// exp(−RSS/(2σ²))`, so under the scale-invariant reference prior the
    /// posterior of `f(x*)` (and of a new response) is Student-t on exactly
    /// these degrees of freedom with scale `σ̂²·c(x*)`: the interval reference
    /// of every band read off this fit.
    pub fn residual_degrees_of_freedom(&self) -> f64 {
        self.training_sample_size().saturating_sub(self.order) as f64
    }

    /// Gaussian deviance — the weighted DATA residual sum of squares
    /// `Σ wᵢ(yᵢ − f̂ᵢ)²` at the smoothed mean (#1046). This is the stored
    /// `data_sse`, computed against the fitted values at fit time. It is NOT
    /// `σ̂²·(n − order)`: the profiled σ² divides the REML innovations
    /// quadratic, which is data residual energy PLUS process/roughness energy
    /// at the posterior mode (for order 1 on `x = (0,1)`, `y = (0,1)`, unit
    /// weights and λ = 1 the posterior mean is `(1/3, 2/3)`; the data SSE is
    /// 2/9 while `σ̂²·(n − order) = 1/3`, the extra 1/9 being penalty energy).
    pub fn deviance(&self) -> f64 {
        self.data_sse
    }
}

#[cfg(test)]
mod tests;
