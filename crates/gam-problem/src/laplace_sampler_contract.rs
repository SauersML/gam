//! The types and traits of the #784 block-local correction to the Laplace approximation.
//!
//! Along a curvature direction where the posterior is far from Gaussian, the Laplace term is wrong
//! by `O(1/n_eff)`. The correction is `Δ_b = ln E_q[e^{−ΔF(t)}]`, where `q` is the block's Laplace
//! Gaussian and `ΔF` the non-Gaussian remainder of the local log-posterior. It is integrated by a
//! deterministic rule.
//!
//! gam-solve implements both sides: the target whose remainder is integrated
//! ([`BlockExcessTarget`]) and the rules that integrate it ([`LaplaceMarginalCorrector`]). They
//! live here because `EstimationError` reports a refused order search in these terms.

use std::collections::BTreeMap;

use gam_linalg::matrix::DesignMatrix;
use ndarray::{Array1, Array2};

/// Which curvature directions are too non-Gaussian for the plain Laplace approximation.
#[derive(Clone, Debug)]
pub struct LaplaceTrustworthiness {
    /// The directions whose `|γ_r|` exceeds `threshold`, increasing.
    pub untrustworthy_directions: Vec<usize>,
    /// [`laplace_skewness_threshold`] at the fit's `n_eff`.
    pub threshold: f64,
    /// `max_r |γ_r|` over all directions; a non-finite `γ_r` counts as zero.
    pub max_abs_skewness: f64,
}

impl LaplaceTrustworthiness {
    /// Whether any direction needs the block correction.
    pub fn fallback_required(&self) -> bool {
        !self.untrustworthy_directions.is_empty()
    }
}

/// Moments of the per-node gradient channels under `p ∝ q·e^{−ΔF}`.
///
/// They are taken over the nodes that produced the value, so the gradient assembled from them is
/// that value's derivative (#901).
#[derive(Clone, Debug)]
pub struct BlockQuadratureMoments {
    /// `E_p[t]`, length `m`.
    pub e_t: Array1<f64>,
    /// `E_p[t tᵀ]`, shape `m × m`.
    pub e_tt: Array2<f64>,
    /// `E_p[ngs(η̂+s)]`, length `n`, with `ngs` = [`BlockExcessTarget::displaced_neg_score`].
    pub e_neg_score: Array1<f64>,
    /// Column `r` = `E_p[t_r · ngs(η̂+s)]`, shape `n × m`.
    pub e_t_neg_score: Array2<f64>,
}

/// The integrated correction `Δ_b` of one block, with its certificate and gradient parts.
///
/// `Δ_b` depends on ρ through four channels: the integrand's explicit ρ (a), and the nodes
/// `t = z/√λ_r`, which move with the block eigenvalues (b), the eigenvectors (c) and the mode (d).
/// `rho_gradient` is channel (a) alone; gam-solve assembles (b)–(d) from `moments` and the fields
/// it owns. Only the four together are the gradient.
#[derive(Clone, Debug)]
pub struct BlockQuadratureMarginal {
    /// `Δ_b`: added to the block's marginal log-likelihood, subtracted from the REML/LAML cost.
    pub value: f64,
    /// Channel (a) of `∂Δ_b/∂ρ`, length `rho_dim()`.
    pub rho_gradient: Array1<f64>,
    /// Gauss–Hermite order of each axis of the product rule.
    pub axis_orders: Vec<usize>,
    /// For each axis `r`, the larger `|Δ_b − Δ_b⁽ʳ⁾|` over the integrals repeated with axis `r` one
    /// and two orders lower, in the units of `value`. Two lower rules, because the same-parity
    /// rules follow a sequence that the next lower rule can cross. `+∞` at order one, which has no
    /// lower rule.
    pub axis_quadrature_errors: Vec<f64>,
    /// The largest entry of `axis_quadrature_errors`, `0` for an empty block.
    pub quadrature_error: f64,
    /// `Π_r axis_orders[r]`.
    pub node_count: usize,
    /// Nodes per target batch: the largest chunk the memory governor admitted, at most
    /// `node_count`. `0` for an empty block.
    pub chunk_nodes: usize,
    /// Bytes reserved on the memory governor during the evaluation: one chunk's target working set,
    /// the accumulators and the rule tables. `0` for an empty block.
    pub reservation_bytes: usize,
    /// `None` only for an empty block, whose correction is zero.
    pub moments: Option<BlockQuadratureMoments>,
}

/// Why a block could not be integrated at the orders asked for.
#[derive(Clone, Debug)]
pub enum BlockQuadratureRefusal {
    /// The memory governor did not admit a one-node chunk of the product rule (accumulators, rule
    /// tables and one node's target working set), or its size overflows `usize`. The rule is
    /// streamed, so the node count itself never meets the budget.
    WorkingMemory {
        axis_orders: Vec<usize>,
        /// `None` when the node count itself overflows `usize`.
        node_count: Option<usize>,
        reason: String,
    },
    /// The Gauss–Hermite rule of this order has a weight that underflows to zero.
    UnrepresentableOrder { axis: usize, order: usize },
    /// The axis was evaluated at every order through `max_representable_order` and is unresolved
    /// there, so no order is left to raise it to (#784). It is measured at that ceiling, not
    /// projected from a rate. `running_minimum` is the axis's smallest paired difference at any
    /// order.
    UnresolvableAtRepresentableOrders {
        order: usize,
        running_minimum: f64,
        max_representable_order: usize,
    },
    /// A cell of the one-axis composite rule had to be bisected, but its midpoint rounds onto an
    /// endpoint (#784). `lower_z` and `upper_z` are the cell's ends in the standard-normal
    /// coordinate, `cell_error` its Gauss–Kronrod error share.
    IndivisibleCompositeCell {
        lower_z: f64,
        upper_z: f64,
        cell_error: f64,
    },
    /// The one-axis composite rule misses what its caller resolves, but every cell's error share
    /// is inside its own rounding band: the spread that the arithmetic of the node masses and the
    /// target's excess can leave. The estimate is then noise, and bisecting would chase it without
    /// end (#784).
    /// `rounding_floor` is the sum of the cells' bands.
    CompositeRoundingFloor { cells: usize, rounding_floor: f64 },
    /// Any other failure: non-positive curvature, infeasible nodes, non-finite output, a malformed
    /// order list.
    Integration(String),
}

impl std::fmt::Display for BlockQuadratureRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::WorkingMemory {
                axis_orders,
                node_count,
                reason,
            } => match node_count {
                Some(nodes) => write!(
                    f,
                    "the {nodes}-node product rule at axis orders {axis_orders:?} is not admitted by \
                     the memory budget: {reason}"
                ),
                None => write!(
                    f,
                    "the product rule at axis orders {axis_orders:?} has a node count that \
                     overflows usize: {reason}"
                ),
            },
            Self::UnrepresentableOrder { axis, order } => write!(
                f,
                "axis {axis} at Gauss–Hermite order {order} carries a weight that underflows to \
                 zero"
            ),
            Self::UnresolvableAtRepresentableOrders {
                order,
                running_minimum,
                max_representable_order,
            } => write!(
                f,
                "unresolved through the largest representable Gauss–Hermite order: the axis \
                 reached order {order} (of {max_representable_order}), and its smallest paired \
                 difference at any order was {running_minimum:.4e}"
            ),
            Self::IndivisibleCompositeCell {
                lower_z,
                upper_z,
                cell_error,
            } => write!(
                f,
                "the composite Gauss–Kronrod cell z ∈ [{lower_z:.6e}, {upper_z:.6e}] carries \
                 error {cell_error:.4e} and its midpoint rounds onto an endpoint, so it cannot \
                 be bisected"
            ),
            Self::CompositeRoundingFloor {
                cells,
                rounding_floor,
            } => write!(
                f,
                "every cell of the {cells}-cell composite Gauss–Kronrod partition carries an \
                 error share inside its rounding band (the bands sum to {rounding_floor:.4e}), \
                 so the remaining error is not measurable at working precision"
            ),
            Self::Integration(reason) => f.write_str(reason),
        }
    }
}

/// An order search that stopped with an axis still unresolved.
#[derive(Clone, Debug)]
pub struct BlockQuadratureOrderRefusal {
    /// The unresolved axis the search was raising when it stopped.
    pub axis: usize,
    /// The orders at which it stopped.
    pub axis_orders: Vec<usize>,
    /// That axis's paired difference there; `+∞` when no rule was evaluated.
    pub paired_error: f64,
    /// `min(|Δ_b|, next-order remainder)` there.
    pub resolution_target: f64,
    /// Why the next orders could not be evaluated.
    pub cause: BlockQuadratureRefusal,
}

impl std::fmt::Display for BlockQuadratureOrderRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "axis {} stayed unresolved at axis orders {:?} (paired difference {:.4e} against \
             resolution target {:.4e}): {}",
            self.axis, self.axis_orders, self.paired_error, self.resolution_target, self.cause
        )
    }
}

/// An interior breakpoint of a one-axis composite partition (#784), in the logistic coordinate
/// `v ∈ (0, 1)` of the standard-normal axis `z = ln v − ln(1 − v)`.
///
/// `v` and `1 − v` are both carried to full relative precision, so a cell deep in either tail keeps
/// its width: `1 − v` formed from a `v` near one would round it away.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AxisBreakpoint {
    pub v: f64,
    pub one_minus_v: f64,
}

/// A one-axis composite Gauss–Kronrod correction and the partition it adapted.
#[derive(Clone, Debug)]
pub struct CompositeAxisMarginal {
    /// Here `axis_orders` is `[node_count]`, and `axis_quadrature_errors` is the Gauss–Kronrod
    /// error of the final partition.
    pub marginal: BlockQuadratureMarginal,
    /// Increasing.
    pub breakpoints: Vec<AxisBreakpoint>,
    /// Cell by cell, so a second-order pass differentiates the rule that gave this value and
    /// gradient.
    pub nodes: Vec<CompositeNode>,
}

/// One node of a composite axis rule (#784): its position `z = √λ·t` on the standardized axis and
/// `ln(w_K ψ)`, its Kronrod weight times the standard-normal mass `h·φ(z)·dz/dv` it carries on its
/// cell.
///
/// The value is `ln Σ w_K ψ e^{−ΔF(z/√λ)} − ln Σ w_K ψ`. A latched partition fixes every `z` and
/// weight, so they do not move with ρ.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompositeNode {
    pub z: f64,
    pub ln_weight: f64,
}

/// The skewness `|γ_r|` above which a direction needs the block correction.
///
/// It is where the skewness term of the Laplace expansion reaches the size of the `1/n_eff` term:
/// `(5/24)γ_r² > 1/n_eff ⇔ |γ_r| > sqrt((24/5)/n_eff)`. `+∞` when `n_eff` is not positive.
pub fn laplace_skewness_threshold(n_eff: f64) -> f64 {
    if !(n_eff > 0.0) {
        return f64::INFINITY;
    }
    ((24.0 / 5.0) / n_eff).sqrt()
}

/// Flag the directions whose standardized skewness exceeds [`laplace_skewness_threshold`].
pub fn laplace_trustworthiness_from_skewness(
    directional_skewness: &Array1<f64>,
    n_eff: f64,
) -> LaplaceTrustworthiness {
    let threshold = laplace_skewness_threshold(n_eff);
    let mut untrustworthy_directions = Vec::new();
    let mut max_abs_skewness = 0.0_f64;
    for (r, &gamma) in directional_skewness.iter().enumerate() {
        let abs_gamma = if gamma.is_finite() { gamma.abs() } else { 0.0 };
        max_abs_skewness = max_abs_skewness.max(abs_gamma);
        if abs_gamma > threshold {
            untrustworthy_directions.push(r);
        }
    }
    LaplaceTrustworthiness {
        untrustworthy_directions,
        threshold,
        max_abs_skewness,
    }
}

/// A paired difference of exactly zero is an exact rule on that axis, which resolves any target.
fn axis_resolved(paired_error: f64, resolution_target: f64) -> bool {
    paired_error == 0.0 || paired_error < resolution_target
}

/// Choose each axis's Gauss–Hermite order, once, at admission (#2623).
///
/// The correction removes the `O(1/n_eff)` Laplace error, so its own quadrature error must sit
/// below the next-order remainder. An axis is resolved when its paired difference with the two next
/// lower rules is below `min(|Δ_b|, next_order_remainder)`, with `next_order_remainder = 1/n_eff²`.
///
/// Every axis starts at order four. At orders two and three one of the lower rules is the single
/// node at the mode, where `ΔF = 0`, so the paired difference is `|Δ_b|` itself and cannot resolve
/// `min(|Δ_b|, ·)`.
///
/// Each step raises ONE unresolved axis by one order (#784), because raising all of them would
/// multiply the node count by every axis's factor. It takes the axis with the most raises still
/// projected (`projected_remaining_raises`), then the higher order (the smaller node growth
/// `(o+1)/o`), then the lower index. Every step is published through
/// [`LaplaceMarginalCorrector::publish_order_search_step`].
///
/// # Errors
///
/// The refusal names the unresolved axis:
/// - the axis to raise already sits at the largest representable order
///   ([`BlockQuadratureRefusal::UnresolvableAtRepresentableOrders`]). The search learns that
///   ceiling by reaching it: it asks [`LaplaceMarginalCorrector::is_representable_order`] only of
///   the order it would raise to. It makes at most `m·(max_representable_order − 3)` requests;
/// - or the corrector refuses the next orders.
///
/// No refusal is projected from a measured rate. The paired difference at order `o` is
/// `max(|Q_o − Q_{o−1}|, |Q_o − Q_{o−2}|)`, and a Gauss–Hermite rule of order `k` is exact only
/// through degree `2k − 1`. Through the first orders the paired difference therefore has the size
/// of the lower rules' own errors, and a ratio of two of them measures which degrees those rules
/// integrate, not how fast the axis contracts: a first ratio of 0.45 to 0.94 (order 4 → 5) can be
/// followed by one of 0.044 to 0.14.
pub fn select_block_quadrature_orders(
    corrector: &dyn LaplaceMarginalCorrector,
    target: &dyn BlockExcessTarget,
    next_order_remainder: f64,
) -> Result<BlockQuadratureMarginal, BlockQuadratureOrderRefusal> {
    let m = target.block_dim();
    let mut axis_orders = vec![4usize; m];
    // Each axis's paired difference at every order evaluated, for its contraction rate.
    let mut errors_by_order = vec![BTreeMap::<usize, f64>::new(); m];
    // The axis raised on the last step, with its paired difference and target, for a refusal.
    let mut raising: Option<(usize, f64, f64)> = None;
    loop {
        let marginal = match corrector.block_quadrature_marginal_correction(target, &axis_orders)
        {
            Ok(marginal) => marginal,
            Err(cause) => {
                let (axis, paired_error, resolution_target) =
                    raising.unwrap_or((0, f64::INFINITY, next_order_remainder));
                return Err(BlockQuadratureOrderRefusal {
                    axis,
                    axis_orders,
                    paired_error,
                    resolution_target,
                    cause,
                });
            }
        };
        let resolution_target = marginal.value.abs().min(next_order_remainder);
        for (axis, &error) in marginal.axis_quadrature_errors.iter().enumerate() {
            errors_by_order[axis].insert(axis_orders[axis], error);
        }
        let mut next: Option<(usize, f64)> = None;
        let mut projected_nodes = Some(1usize);
        let mut unmeasured = Vec::new();
        for (axis, &error) in marginal.axis_quadrature_errors.iter().enumerate() {
            let order = axis_orders[axis];
            if axis_resolved(error, resolution_target) {
                projected_nodes = projected_nodes.and_then(|nodes| nodes.checked_mul(order));
                continue;
            }
            let remaining =
                projected_remaining_raises(&errors_by_order[axis], order, error, resolution_target);
            if remaining.is_finite() {
                // `as` saturates a projection past `usize`; the checked arithmetic reports it.
                projected_nodes = projected_nodes.and_then(|nodes| {
                    order
                        .checked_add(remaining.ceil() as usize)
                        .and_then(|projected_order| nodes.checked_mul(projected_order))
                });
            } else {
                unmeasured.push(axis);
            }
            let raises_first = match next {
                None => true,
                Some((incumbent, incumbent_remaining)) => {
                    remaining > incumbent_remaining
                        || (remaining == incumbent_remaining && order > axis_orders[incumbent])
                }
            };
            if raises_first {
                next = Some((axis, remaining));
            }
        }
        let Some((axis, remaining)) = next else {
            return Ok(marginal);
        };
        let projected_node_count = if unmeasured.is_empty() {
            projected_nodes.map_or(ProjectedNodeCount::Overflow, ProjectedNodeCount::Nodes)
        } else {
            ProjectedNodeCount::Unmeasured { axes: unmeasured }
        };
        corrector.publish_order_search_step(&BlockQuadratureOrderStep {
            axis_orders: axis_orders.clone(),
            node_count: marginal.node_count,
            chunk_nodes: marginal.chunk_nodes,
            reservation_bytes: marginal.reservation_bytes,
            axis_quadrature_errors: marginal.axis_quadrature_errors.clone(),
            abs_value: marginal.value.abs(),
            resolution_target,
            raised_axis: axis,
            projected_remaining_raises: remaining,
            projected_node_count,
        });
        if !corrector.is_representable_order(axis_orders[axis] + 1) {
            let running_minimum = errors_by_order[axis]
                .values()
                .copied()
                .fold(f64::INFINITY, f64::min);
            return Err(BlockQuadratureOrderRefusal {
                axis,
                paired_error: marginal.axis_quadrature_errors[axis],
                resolution_target,
                cause: BlockQuadratureRefusal::UnresolvableAtRepresentableOrders {
                    order: axis_orders[axis],
                    running_minimum,
                    max_representable_order: axis_orders[axis],
                },
                axis_orders,
            });
        }
        raising = Some((axis, marginal.axis_quadrature_errors[axis], resolution_target));
        axis_orders[axis] += 1;
    }
}

/// How many raises an unresolved axis still needs, from its own measured contraction rate (#784):
/// `ln(e/τ) / ln(1/q̂)`, where `q̂` is the slower of its last two measured ratios `e(o)/e(o−1)` and
/// `e(o−1)/e(o−2)`. `+∞` when no ratio is measured or one does not contract.
///
/// It only orders the raises and is published; it never refuses an axis (see
/// [`select_block_quadrature_orders`]).
fn projected_remaining_raises(
    errors_by_order: &BTreeMap<usize, f64>,
    order: usize,
    error: f64,
    resolution_target: f64,
) -> f64 {
    let ratio_at = |upper: usize| -> Option<f64> {
        let lower = upper.checked_sub(1)?;
        Some(errors_by_order.get(&upper)? / errors_by_order.get(&lower)?)
    };
    let ratios: Vec<f64> = [Some(order), order.checked_sub(1)]
        .into_iter()
        .flatten()
        .filter_map(ratio_at)
        .collect();
    let Some(rate) = ratios.iter().copied().reduce(f64::max) else {
        return f64::INFINITY;
    };
    if ratios.iter().all(|&ratio| ratio > 0.0 && ratio < 1.0) {
        (error / resolution_target).ln() / rate.recip().ln()
    } else {
        f64::INFINITY
    }
}

/// The product rule's node count at the orders where every unresolved axis is projected to resolve
/// (#784).
#[derive(Clone, Debug)]
pub enum ProjectedNodeCount {
    Nodes(usize),
    /// It overflows `usize`.
    Overflow,
    /// These unresolved axes have no measured contracting rate, so no order is projected for them.
    Unmeasured { axes: Vec<usize> },
}

impl std::fmt::Display for ProjectedNodeCount {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Nodes(nodes) => write!(f, "{nodes}"),
            Self::Overflow => f.write_str("overflows usize"),
            Self::Unmeasured { axes } => {
                write!(f, "unprojected (axes {axes:?} have no contracting measured rate)")
            }
        }
    }
}

/// One step of [`select_block_quadrature_orders`]: the rule it evaluated and the
/// unresolved axis it raises next.
#[derive(Clone, Debug)]
pub struct BlockQuadratureOrderStep {
    /// The orders of the evaluated rule.
    pub axis_orders: Vec<usize>,
    pub node_count: usize,
    pub chunk_nodes: usize,
    pub reservation_bytes: usize,
    pub axis_quadrature_errors: Vec<f64>,
    /// `|Δ_b|` at `axis_orders`.
    pub abs_value: f64,
    /// `min(|Δ_b|, next-order remainder)` at `axis_orders`.
    pub resolution_target: f64,
    /// The unresolved axis the search raises by one order next.
    pub raised_axis: usize,
    /// `projected_remaining_raises` of that axis.
    pub projected_remaining_raises: f64,
    pub projected_node_count: ProjectedNodeCount,
}

impl std::fmt::Display for BlockQuadratureOrderStep {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "orders {:?}: {} nodes in chunks of {} ({} bytes reserved), paired errors {:?} \
             against target {:.4e} (|Δ_b| {:.4e}); raising axis {} with {:.3} projected raises \
             left; nodes at the projected resolving orders: {}",
            self.axis_orders,
            self.node_count,
            self.chunk_nodes,
            self.reservation_bytes,
            self.axis_quadrature_errors,
            self.resolution_target,
            self.abs_value,
            self.raised_axis,
            self.projected_remaining_raises,
            self.projected_node_count,
        )
    }
}

/// The non-Gaussian remainder `ΔF(t)` of the local log-posterior on the block of flagged curvature
/// directions (#784), as gam-solve's `Gam784BlockTarget` evaluates it for a
/// [`LaplaceMarginalCorrector`].
///
/// `t` is the displacement from the mode in the block's eigenvector coordinates, length
/// [`Self::block_dim`]; `s(t)` is the change it makes to the linear predictor `η̂`.
pub trait BlockExcessTarget {
    /// The number `m` of directions integrated.
    fn block_dim(&self) -> usize;
    /// The number of ρ coordinates the gradient is reported against.
    fn rho_dim(&self) -> usize;
    /// The eigenvalues `λ_r` of `H` along the integrated directions, length `block_dim()`.
    fn block_curvatures(&self) -> &Array1<f64>;
    /// `ΔF(t)`; non-finite where `t` leaves the likelihood's domain.
    fn excess(&self, t: &Array1<f64>) -> f64;
    /// How far the computed [`Self::excess`] at `t` can sit from the exact one, from the magnitudes
    /// its sums accumulate. `ΔF` is a cancellation of like-sized terms at small `t`, so a
    /// difference of `ΔF` values means something only above this band (#784).
    fn excess_rounding_band(&self, t: &Array1<f64>) -> f64;
    /// `∂ΔF/∂ρ_k` at fixed `t`, length `rho_dim()`: channel (a) of [`BlockQuadratureMarginal`].
    fn excess_rho_gradient(&self, t: &Array1<f64>) -> Array1<f64>;
    /// The per-row score `∂(D/2φ)/∂η` at `η̂ + s(t)`, one entry per observation. It is the only
    /// per-node ingredient of the gradient channels (b)–(d) that the assembly cannot rebuild. A
    /// failure in one row rejects the whole score.
    fn displaced_neg_score(&self, t: &Array1<f64>) -> Result<Array1<f64>, String>;
    /// The same score at the mode `η̂`.
    fn base_neg_score(&self) -> Result<Array1<f64>, String>;

    /// The most bytes one node holds live inside a batch evaluation: everything the implementor
    /// allocates per node (displacements, the returned score and its entry, row transients).
    ///
    /// The corrector reserves `B` times this on the memory governor before it evaluates a batch of
    /// `B` nodes, so an implementor that changes what a batch allocates changes this with it.
    /// `None` when the count overflows `usize`.
    fn node_working_bytes(&self) -> Option<usize>;

    /// `excess(t)` and `displaced_neg_score(t)` together, so an implementor can share the
    /// displacement and the row jet. The score is `None` exactly when the excess is non-finite.
    fn excess_with_displaced_neg_score(&self, t: &Array1<f64>) -> (f64, Option<Array1<f64>>) {
        let excess = self.excess(t);
        if excess.is_finite() {
            match self.displaced_neg_score(t) {
                Ok(score) => (excess, Some(score)),
                Err(_) => (f64::INFINITY, None),
            }
        } else {
            (excess, None)
        }
    }

    /// [`Self::excess_with_displaced_neg_score`] at every COLUMN of `draws`, shape
    /// `block_dim() × n_draws`. An override may share the linear algebra (one BLAS-3 product over
    /// all columns); the values must be those of the single calls.
    fn excess_with_displaced_neg_score_batch(
        &self,
        draws: &Array2<f64>,
    ) -> Vec<(f64, Option<Array1<f64>>)> {
        let n_draws = draws.ncols();
        let mut out = Vec::with_capacity(n_draws);
        let mut t = Array1::<f64>::zeros(draws.nrows());
        for s in 0..n_draws {
            t.assign(&draws.column(s));
            out.push(self.excess_with_displaced_neg_score(&t));
        }
        out
    }

    /// [`Self::excess`] at every column of `nodes`, for the error rules, which read no score.
    fn excess_batch(&self, nodes: &Array2<f64>) -> Vec<f64> {
        let mut out = Vec::with_capacity(nodes.ncols());
        let mut t = Array1::<f64>::zeros(nodes.nrows());
        for column in nodes.columns() {
            t.assign(&column);
            out.push(self.excess(&t));
        }
        out
    }

    /// [`Self::excess_with_displaced_neg_score_batch`] with each node's
    /// [`Self::excess_rounding_band`]: what an adaptive rule needs to decide a node's cell and to
    /// integrate its moments, from one evaluation. An infeasible node has no score and a zero band.
    /// An override can form the band in the same row sweep.
    fn excess_band_and_displaced_neg_score_batch(
        &self,
        draws: &Array2<f64>,
    ) -> Vec<BlockNodeEvaluation> {
        let mut t = Array1::<f64>::zeros(draws.nrows());
        self.excess_with_displaced_neg_score_batch(draws)
            .into_iter()
            .zip(draws.columns())
            .map(|((excess, displaced_neg_score), column)| {
                let rounding_band = if excess.is_finite() && displaced_neg_score.is_some() {
                    t.assign(&column);
                    self.excess_rounding_band(&t)
                } else {
                    0.0
                };
                BlockNodeEvaluation {
                    excess,
                    rounding_band,
                    displaced_neg_score,
                }
            })
            .collect()
    }

    /// The feasible interval of a one-axis block, when the likelihood is defined only on part of
    /// the axis. `None` means every `t` is in the domain, or that the target does not describe it.
    ///
    /// An integrand cut off inside the Laplace Gaussian's mass has a jump or a root-type kink at
    /// the cut, and a Gauss–Hermite rule over the whole line then converges only algebraically in
    /// its order. With the interval, the corrector integrates the truncated Gaussian through a rule
    /// transported onto `(t_lo, t_hi)`, on which the integrand is smooth.
    fn axis_truncation(&self) -> Option<Box<dyn BlockAxisTruncation + '_>> {
        None
    }
}

/// One node of [`BlockExcessTarget::excess_band_and_displaced_neg_score_batch`].
#[derive(Clone, Debug)]
pub struct BlockNodeEvaluation {
    /// `ΔF(t)`; non-finite for an infeasible node.
    pub excess: f64,
    /// [`BlockExcessTarget::excess_rounding_band`] at `t`; zero for an infeasible node.
    pub rounding_band: f64,
    /// [`BlockExcessTarget::displaced_neg_score`] at `t`; `None` exactly when the node
    /// is infeasible.
    pub displaced_neg_score: Option<Array1<f64>>,
}

/// One end of a one-axis block's feasible interval ([`BlockExcessTarget::axis_truncation`]).
///
/// Row `row` leaves the likelihood's domain when `η̂_row + s_row(t)` crosses a constant, with
/// `s_row(t) = row_slope · t`. The cut therefore moves only through `η̂_row`, the block curvature
/// and the block direction. The corrector carries that motion in the per-row moment channels at
/// `row`, so the gradient assembly needs no extra channel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockAxisCut {
    /// The block displacement at which the domain ends.
    pub t: f64,
    pub row: usize,
    /// `∂s_row/∂t`, nonzero.
    pub row_slope: f64,
}

/// The feasible interval `(lower.t, upper.t)` of a one-axis block, and the slope of its excess,
/// which the cut's derivative needs at every node.
pub trait BlockAxisTruncation {
    /// `None` when the domain is unbounded below.
    fn lower(&self) -> Option<BlockAxisCut>;
    /// `None` when the domain is unbounded above.
    fn upper(&self) -> Option<BlockAxisCut>;
    /// `∂ΔF/∂t` at `t`, given [`BlockExcessTarget::displaced_neg_score`] there.
    fn excess_slope(&self, t: f64, displaced_neg_score: &Array1<f64>) -> f64;
}

/// The rules the #784 block-local Laplace correction is integrated with.
pub trait LaplaceMarginalCorrector: Send + Sync {
    /// The standardized cubic skewness `γ_r` of the local posterior along each eigenpair
    /// `(eigenvalues[r], eigenvectors[:, r])` of the Hessian: `(max_r |γ_r|, γ)`.
    ///
    /// The caller supplies the eigensystem so that `γ` is indexed by the pairs it builds its block
    /// from, and so that they can be the criterion's own spectral operator, not a second
    /// eigendecomposition of the assembled `H`.
    fn directional_cubic_diagnostic(
        &self,
        eigenvalues: &Array1<f64>,
        eigenvectors: &Array2<f64>,
        design: &DesignMatrix,
        c_weights: &Array1<f64>,
    ) -> Result<(f64, Array1<f64>), String>;

    /// Integrate `Δ_b` and its gradient parts with the product Gauss–Hermite rule of these orders.
    fn block_quadrature_marginal_correction(
        &self,
        target: &dyn BlockExcessTarget,
        axis_orders: &[usize],
    ) -> Result<BlockQuadratureMarginal, BlockQuadratureRefusal>;

    /// [`Self::block_quadrature_marginal_correction`] at orders an admission has certified, with
    /// `certified_axis_errors`, the paired errors measured there, as the result's certificate.
    ///
    /// Once the orders are latched the paired error decides nothing (#2748), so an implementation
    /// may integrate the fine rule alone; on a three-axis block the paired lower rules are five
    /// times its nodes. The default measures them again.
    fn block_quadrature_marginal_correction_at_certified_orders(
        &self,
        target: &dyn BlockExcessTarget,
        axis_orders: &[usize],
        _certified_axis_errors: &[f64],
    ) -> Result<BlockQuadratureMarginal, BlockQuadratureRefusal> {
        self.block_quadrature_marginal_correction(target, axis_orders)
    }

    /// Integrate a ONE-axis block `Δ = ln E_z[e^{−ΔF(z/√λ)}]` by an adaptive composite
    /// Gauss–Kronrod rule over the logistic image `v ∈ (0, 1)` of the standard-normal axis (#784).
    ///
    /// A Gauss–Hermite rule of order `o` is exact through degree `2o − 1`, so it resolves only an
    /// integrand that is close to a polynomial. Along a quasi-separated direction the likelihood is
    /// flat on one side of the mode and `e^{−ΔF}` has a wall. On the binomial `adult` fit the
    /// paired difference is still `1.6e-3` at order 388, the largest representable, against a
    /// target of `1.5e-9`. A composite rule puts its nodes where the error is, so the wall costs a
    /// few bisections.
    ///
    /// The partition starts as the whole axis, and the cell with the largest error share is
    /// bisected until the axis error resolves `min(|Δ|, next_order_remainder)`. The returned
    /// partition is latched: every later evaluation uses
    /// [`Self::composite_axis_marginal_correction_on_partition`], so the criterion is one fixed
    /// rule's value, smooth in ρ, and its gradient is that rule's derivative.
    ///
    /// The error is each cell's difference between the Kronrod rule and its embedded Gauss rule,
    /// taken on the self-normalised value, so a Gaussian axis (`ΔF ≡ 0`) gives `Δ = 0` with error
    /// exactly `0`. The refusal carries `axis 0` and `axis_orders = [node count]`.
    fn composite_axis_marginal_correction(
        &self,
        target: &dyn BlockExcessTarget,
        next_order_remainder: f64,
    ) -> Result<CompositeAxisMarginal, BlockQuadratureOrderRefusal>;

    /// The composite rule on the interior `breakpoints` of a latched admission. No cell is
    /// bisected; the Gauss–Kronrod error is measured and reported, not acted on.
    ///
    /// The breakpoints are in the logistic image of `z = √λ·t`, so the rule moves with the axis's
    /// curvature and mode exactly as a latched Gauss–Hermite order does. They are returned
    /// unchanged.
    fn composite_axis_marginal_correction_on_partition(
        &self,
        target: &dyn BlockExcessTarget,
        breakpoints: &[AxisBreakpoint],
    ) -> Result<CompositeAxisMarginal, BlockQuadratureOrderRefusal>;

    /// Report one step of [`select_block_quadrature_orders`]. The standard corrector logs it at
    /// info, so a slow search names the axis it is raising (#784).
    fn publish_order_search_step(&self, step: &BlockQuadratureOrderStep);

    /// Whether every weight of the Gauss–Hermite rule of `order` is positive, so that
    /// [`Self::block_quadrature_marginal_correction`] admits it. The order search asks it only of
    /// the next order, and stops at the first one refused (#784).
    fn is_representable_order(&self, order: usize) -> bool;
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn the_skewness_threshold_is_the_root_of_24_over_5_n_eff() {
        // n_eff = 24/5 → sqrt((24/5) / (24/5)) = 1.0
        assert!((laplace_skewness_threshold(24.0 / 5.0) - 1.0).abs() < 1e-14);
        assert_eq!(laplace_skewness_threshold(0.0), f64::INFINITY);
        assert_eq!(laplace_skewness_threshold(-5.0), f64::INFINITY);
    }

    #[test]
    fn directions_above_the_threshold_are_untrustworthy() {
        // With n_eff=1000, threshold ≈ 0.069; all |γ| < that.
        let result = laplace_trustworthiness_from_skewness(&array![0.01, -0.02, 0.005], 1000.0);
        assert!(result.untrustworthy_directions.is_empty());
        assert!(!result.fallback_required());
        // With n_eff=10, threshold ≈ 0.693; |γ|=2 exceeds it.
        let result = laplace_trustworthiness_from_skewness(&array![0.1, -2.0, 1.5], 10.0);
        assert_eq!(result.untrustworthy_directions, vec![1, 2]);
        assert!(result.fallback_required());
        assert!((result.max_abs_skewness - 2.0).abs() < 1e-14);
    }

    #[test]
    fn non_finite_skewness_treated_as_zero_for_max_abs() {
        let result = laplace_trustworthiness_from_skewness(&array![f64::NAN, 1.0], 1.0);
        assert!((result.max_abs_skewness - 1.0).abs() < 1e-14);
    }
}
