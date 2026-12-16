//! The certified cubature over the constraint-normal coordinates `u` of a
//! constrained posterior: the nodes, the replicate lattices, and the certificate
//! that stops it. `u` is a Gaussian `N(m, W)` either truncated to the box
//! `0 ≤ u ≤ upper` or moved to its nearest feasible point ([`ProjectedFace`]).
//!
//! # How a node is made
//!
//! A projected node is a draw of `N(m, W)` moved to its nearest feasible point,
//! and all of them weigh the same.
//!
//! For the truncated Gaussian, with `W = LLᵀ` and `u = m + Lz`, Genz's
//! separation of variables draws `z_i` from the standard normal restricted to the
//! interval the walls leave it given `z_1..z_{i−1}`, and weights the node by the
//! product of those intervals' masses. Every moment is then an integral of one
//! integrand over the unit cube, so a single cubature delivers the normalizing
//! probability, the mean and the second moment together, and a finite upper limit
//! changes only where each interval ends.
//!
//! # What it costs
//!
//! Nodes are made and folded in blocks ([`NodeBlock`]). The two dense passes, the
//! walls `m + Lz` and the second moment `Σ w·uuᵀ`, are then matrix products over
//! the block, and the scalar work left per coordinate is one normal tail and one
//! quantile. A tail is read as a probability while it is representable and
//! through its logarithm only past [`LINEAR_TAIL_REACH`].

use super::projected_face::{HeldRows, ProjectedFace};
use super::{
    ORTHANT_MOMENT_INITIAL_POINTS, ORTHANT_MOMENT_MAXIMUM_POINTS,
    ORTHANT_MOMENT_RELATIVE_TOLERANCE, ORTHANT_MOMENT_REPLICATES, log1mexp_of_log_removed_mass,
    scalar_truncated_moments,
};
use gam_linalg::faer_ndarray::{FaerArrayView, FaerLu, array1_to_col_matmut};
use gam_linalg::utils::splitmix64_hash;
use gam_math::probability::{
    normal_cdf_and_pdf, normal_logsf, standard_normal_quantile_from_log_cdf,
    standard_normal_quantile_from_tails,
};
use ndarray::linalg::general_mat_mul;
use ndarray::{Array1, Array2, Axis, s};
use rayon::prelude::*;

/// Nodes per block: the unit the dense passes run over. A pass over a replicate
/// is a whole number of blocks, so the arithmetic of a node does not depend on
/// how the pass was split between threads.
const BLOCK_NODES: usize = 256;

/// Coordinates per panel of the wall recursion: the walls of a panel read the
/// panels before it in one matrix product and each other in place.
const PANEL_COORDINATES: usize = 16;

const _: () = assert!(ORTHANT_MOMENT_INITIAL_POINTS % BLOCK_NODES == 0);

/// Wall depth, in standard deviations, up to which an upper tail is handled as a
/// probability. `Φ̄(35) ≈ 1e-268`, and its product with a lattice coordinate no
/// smaller than `f64::EPSILON` is a normal `f64`; a deeper wall goes through
/// logarithms.
const LINEAR_TAIL_REACH: f64 = 35.0;

/// A node's running product of interval masses is folded into its log weight
/// once it falls below this, which leaves room for one more factor of
/// `Φ̄(LINEAR_TAIL_REACH)` above the subnormal range.
const MASS_FOLD: f64 = 1e-30;

/// Consecutive nodes of one replicate lattice, in the CALLER's coordinate order.
pub(super) struct NodeBlock {
    /// Unnormalized log weight per node; `−∞` where the node's feasible mass
    /// underflowed or its walls crossed, whose coordinates mean nothing.
    log_weight: Vec<f64>,
    /// `u`, one row per coordinate and one column per node.
    point: Array2<f64>,
    /// Independent standard normals drawn from the lattice dimensions past the
    /// constraint-normal block, one row per tangent coordinate.
    tangent: Array2<f64>,
}

impl NodeBlock {
    pub(super) fn log_weight(&self) -> &[f64] {
        &self.log_weight
    }

    pub(super) fn point(&self) -> &Array2<f64> {
        &self.point
    }

    pub(super) fn tangent(&self) -> &Array2<f64> {
        &self.tangent
    }
}

/// One coordinate drawn from the standard normal restricted to an interval, with
/// the interval's mass as `mass·e^{log_mass}`.
struct IntervalDraw {
    mass: f64,
    log_mass: f64,
    value: f64,
}

/// `(P(Z ≤ x), P(Z ≥ x))`, the smaller one evaluated directly.
#[inline]
fn normal_tails(x: f64) -> (f64, f64) {
    let small = normal_cdf_and_pdf(-x.abs()).0;
    if x < 0.0 { (small, 1.0 - small) } else { (1.0 - small, small) }
}

/// Draw from `[wall, ceiling]` (`ceiling = +∞` is the half-line) at the fraction
/// `lattice` of its mass, `remaining = 1 − lattice`. `None` when the interval
/// carries no representable mass or its walls crossed, which is a property of
/// the region at this node and not a failure.
///
/// An interval that sits in the LOWER tail is reflected first. Both its tail
/// probabilities are otherwise within rounding of one, and their difference, the
/// interval's entire mass, would be a cancellation. That is the regime a
/// two-sided bound reaches whenever the unconstrained fit lands beyond the far
/// wall, which is exactly when such a bound is worth declaring.
#[inline]
fn draw_interval(
    wall: f64,
    ceiling: f64,
    lattice: f64,
    remaining: f64,
) -> Result<Option<IntervalDraw>, String> {
    if !(ceiling > wall) {
        return Ok(None);
    }
    let reflect = wall + ceiling < 0.0;
    let (low, high) = if reflect { (-ceiling, -wall) } else { (wall, ceiling) };
    // The lattice coordinate is resolved no finer than this, and both ends of its
    // cell keep a representable probability.
    let lattice = lattice.max(f64::EPSILON);
    let remaining = remaining.max(f64::EPSILON);
    let (mass, log_mass, sampled) = if low < LINEAR_TAIL_REACH {
        let (below, above) = normal_tails(low);
        let beyond = if high.is_finite() { normal_tails(high).1 } else { 0.0 };
        let mass = above - beyond;
        if !(mass > 0.0) {
            return Ok(None);
        }
        let sampled = standard_normal_quantile_from_tails(
            below + lattice * mass,
            beyond + remaining * mass,
        );
        (mass, 0.0, sampled)
    } else {
        let log_tail = normal_logsf(low);
        // `removed ≤ 0` is the log of the fraction of the half-line's mass that
        // the far wall takes away, `−∞` on a half-line.
        let removed = normal_logsf(high) - log_tail;
        let log_mass = log_tail + log1mexp_of_log_removed_mass(removed);
        if !log_mass.is_finite() {
            return Ok(None);
        }
        // `Φ̄(z) = Φ̄(low)·(1 − x(1 − e^removed))`, inverted on the upper tail.
        let log_upper_tail = log_tail
            + if high.is_finite() {
                (lattice * removed.exp_m1()).ln_1p()
            } else {
                remaining.ln()
            };
        (1.0, log_mass, -standard_normal_quantile_from_log_cdf(log_upper_tail)?)
    };
    // The inversion is exact in probability space, so an excursion past either
    // endpoint is rounding in the quantile alone.
    let inside = sampled.max(low).min(high);
    Ok(Some(IntervalDraw {
        mass,
        log_mass,
        value: if reflect { -inside } else { inside },
    }))
}

/// First two moments of `u ~ N(mean, covariance)` restricted to the box
/// `0 ≤ u ≤ upper`, where `upper_i = f64::INFINITY` makes coordinate `i` the
/// half-line the orthant is built from, certified to `accuracy`. One dimension
/// has the closed form and is evaluated exactly.
pub(super) fn box_truncated_moments(
    mean: &Array1<f64>,
    upper: &[f64],
    covariance: &Array2<f64>,
    accuracy: MomentAccuracy,
) -> Result<(Array1<f64>, Array2<f64>), String> {
    let q = mean.len();
    if covariance.nrows() != q || covariance.ncols() != q {
        return Err(format!(
            "truncated moments: mean has length {q} but the covariance is {}x{}",
            covariance.nrows(),
            covariance.ncols()
        ));
    }
    if upper.len() != q {
        return Err(format!(
            "truncated moments: mean has length {q} but {} upper limits were supplied",
            upper.len()
        ));
    }
    if upper.iter().any(|limit| !(*limit > 0.0)) {
        return Err(format!(
            "truncated moments: every upper limit must sit strictly above its wall, got {upper:?}"
        ));
    }
    if q == 1 {
        return scalar_truncated_moments(mean[0], covariance[[0, 0]], upper[0]);
    }
    let rule = OrthantRule::new(mean, upper, covariance, 0, accuracy)?;
    let certified = certified_orthant_moments(&rule, covariance)?;
    Ok((certified.mean, certified.covariance))
}

/// What a set of truncated moments is certified to.
#[derive(Clone, Copy, Debug)]
pub(super) struct MomentAccuracy {
    /// Largest admitted replicate standard error of a moment entry, in the
    /// pre-truncation metric `sd_i = sqrt(W_ii)`.
    pub(super) standard_error: f64,
    /// Which block of lattice shifts the replicates run. Laws whose errors are
    /// averaged take different streams, so the errors are independent.
    pub(super) stream: usize,
    /// Independently shifted lattices the standard error is read from.
    pub(super) replicates: usize,
}

impl MomentAccuracy {
    /// One law, published on its own: `averaged(0, 1)`.
    pub(super) const SINGLE: Self = Self {
        standard_error: ORTHANT_MOMENT_RELATIVE_TOLERANCE,
        stream: 0,
        replicates: ORTHANT_MOMENT_REPLICATES,
    };

    /// Law `index` of `count` whose equally weighted average is what is
    /// published. The average of `count` independent errors of standard error
    /// `e` has standard error `e/√count`, so each law is certified to `√count`
    /// times what the average has to meet.
    pub(super) fn averaged(index: usize, count: usize) -> Self {
        Self {
            standard_error: ORTHANT_MOMENT_RELATIVE_TOLERANCE * (count as f64).sqrt(),
            stream: index,
            ..Self::SINGLE
        }
    }
}

/// The moments a certified run of the orthant rule delivers.
pub(super) struct CertifiedOrthantMoments {
    pub(super) mean: Array1<f64>,
    pub(super) covariance: Array2<f64>,
    /// Nodes each replicate lattice was run to.
    pub(super) nodes_per_replicate: usize,
}

/// Run `rule` on every replicate lattice until the replicate standard error of
/// every moment entry is within the accuracy the rule was built for.
///
/// The replicates run in parallel and each is accumulated sequentially, so the
/// result does not depend on the thread count.
///
/// The certificate is the spread of INDEPENDENT replicates, not the movement
/// between consecutive passes of one lattice, because movement cannot see bias:
/// a proposal whose weights are dominated by a handful of nodes moves slowly
/// between passes while being nowhere near the answer.
///
/// A pass extends every replicate, since the Kronecker sequence is a prefix
/// sequence, to at most twice its length, and to less when the error, which
/// falls no slower than `N^{−1/2}`, says less is enough.
pub(super) fn certified_orthant_moments(
    rule: &OrthantRule,
    covariance: &Array2<f64>,
) -> Result<CertifiedOrthantMoments, String> {
    let q = rule.dimension();
    let standard_error = rule.accuracy.standard_error;
    if covariance.dim() != (q, q) {
        return Err(format!(
            "orthant certificate: the rule has {q} coordinates but the covariance is {:?}",
            covariance.dim()
        ));
    }
    let scale: Vec<f64> = (0..q).map(|i| covariance[[i, i]].sqrt()).collect();
    let mut replicates: Vec<OrthantAccumulator> = (0..rule.replicates())
        .map(|_| OrthantAccumulator::new(q))
        .collect();
    let mut evaluated = 0usize;
    let mut target = ORTHANT_MOMENT_INITIAL_POINTS;
    loop {
        replicates.par_iter_mut().enumerate().try_for_each(|(replicate, accumulator)| {
            rule.for_each_block(replicate, evaluated, target, |block| {
                accumulator.fold(&block);
                Ok(())
            })
        })?;
        evaluated = target;
        let nodes = evaluated * rule.replicates();
        let per_replicate = replicates
            .iter()
            .map(OrthantAccumulator::moments)
            .collect::<Result<Vec<_>, String>>()?;
        let mut pooled = OrthantAccumulator::new(q);
        for replicate in &replicates {
            pooled.absorb(replicate);
        }
        let (mean, pooled_covariance) = pooled.moments()?;
        let error = replicate_error(&per_replicate, &scale);
        let efficiency = pooled.effective_sample_size() / nodes as f64;
        if error <= standard_error {
            log::trace!(
                "[orthant-cubature] q={q} certified at {nodes} nodes over \
                 {} replicate lattices: replicate standard error {error:.3e} (target \
                 {standard_error:.1e}), effective nodes {:.3}%",
                rule.replicates(),
                100.0 * efficiency
            );
            return Ok(CertifiedOrthantMoments {
                mean,
                covariance: pooled_covariance,
                nodes_per_replicate: evaluated,
            });
        }
        if nodes >= ORTHANT_MOMENT_MAXIMUM_POINTS {
            return Err(rule.refusal(covariance, error, nodes, efficiency));
        }
        let growth = (error / standard_error).powi(2).min(2.0);
        target = ((evaluated as f64 * growth) as usize / BLOCK_NODES + 1) * BLOCK_NODES;
        target = target.min(2 * evaluated);
    }
}

/// Replicate standard error of every moment entry, in the pre-truncation metric,
/// maximized over the entries.
///
/// Each replicate is one shifted lattice's estimate of the same moments, so
/// the spread of the replicate estimates is the spread of the estimator at
/// this node count. The mean entries are measured against `sd_i` and the
/// covariance entries against `sd_i·sd_j`, exactly the metric the tolerance
/// is stated in.
fn replicate_error(per_replicate: &[(Array1<f64>, Array2<f64>)], scale: &[f64]) -> f64 {
    let replicates = per_replicate.len() as f64;
    let q = scale.len();
    let mut worst = 0.0f64;
    for i in 0..q {
        let mean_i = per_replicate.iter().map(|(m, _)| m[i]).sum::<f64>() / replicates;
        let spread_i = per_replicate
            .iter()
            .map(|(m, _)| (m[i] - mean_i) * (m[i] - mean_i))
            .sum::<f64>()
            / (replicates - 1.0);
        worst = worst.max((spread_i / replicates).sqrt() / scale[i]);
        for j in 0..=i {
            let mean_ij = per_replicate.iter().map(|(_, c)| c[[i, j]]).sum::<f64>() / replicates;
            let spread_ij = per_replicate
                .iter()
                .map(|(_, c)| (c[[i, j]] - mean_ij) * (c[[i, j]] - mean_ij))
                .sum::<f64>()
                / (replicates - 1.0);
            worst = worst.max((spread_ij / replicates).sqrt() / (scale[i] * scale[j]));
        }
    }
    worst
}

/// Running log-scaled first and second moment accumulator for the cubature.
///
/// Node weights span hundreds of decades between a barely-truncated face and a
/// deeply pinned one, so the accumulators carry an explicit log scale and are
/// rescaled whenever a heavier node arrives. Accumulating the weights directly
/// would underflow the whole face to zero and leave the normalized moments as
/// `0/0`.
pub(super) struct OrthantAccumulator {
    log_scale: f64,
    weight_sum: f64,
    /// `Σ w²` on the same log scale (squared), for the effective sample size.
    weight_square_sum: f64,
    weighted_mean: Array1<f64>,
    weighted_second: Array2<f64>,
}

impl OrthantAccumulator {
    pub(super) fn new(q: usize) -> Self {
        Self {
            log_scale: f64::NEG_INFINITY,
            weight_sum: 0.0,
            weight_square_sum: 0.0,
            weighted_mean: Array1::zeros(q),
            weighted_second: Array2::zeros((q, q)),
        }
    }

    fn rescale_to(&mut self, log_scale: f64) {
        if log_scale > self.log_scale {
            let rescale = (self.log_scale - log_scale).exp();
            self.weight_sum *= rescale;
            self.weight_square_sum *= rescale * rescale;
            self.weighted_mean *= rescale;
            self.weighted_second *= rescale;
            self.log_scale = log_scale;
        }
    }

    /// Fold every node of `block` in.
    pub(super) fn fold(&mut self, block: &NodeBlock) {
        let heaviest = block.log_weight.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if heaviest == f64::NEG_INFINITY {
            return;
        }
        self.rescale_to(heaviest);
        let weight: Array1<f64> =
            block.log_weight.iter().map(|log_weight| (log_weight - self.log_scale).exp()).collect();
        self.weight_sum += weight.sum();
        self.weight_square_sum += weight.dot(&weight);
        let weighted = &block.point * &weight;
        self.weighted_mean += &weighted.sum_axis(Axis(1));
        general_mat_mul(1.0, &weighted, &block.point.t(), 1.0, &mut self.weighted_second);
    }

    /// Fold in the nodes `part` was folded from, on the two parts' common scale.
    pub(super) fn absorb(&mut self, part: &OrthantAccumulator) {
        if part.log_scale == f64::NEG_INFINITY {
            return;
        }
        self.rescale_to(part.log_scale);
        let factor = (part.log_scale - self.log_scale).exp();
        self.weight_sum += factor * part.weight_sum;
        self.weight_square_sum += factor * factor * part.weight_square_sum;
        self.weighted_mean.scaled_add(factor, &part.weighted_mean);
        self.weighted_second.scaled_add(factor, &part.weighted_second);
    }

    /// `(Σw)² / Σw²`: the number of equally weighted nodes this weight set is
    /// worth.
    pub(super) fn effective_sample_size(&self) -> f64 {
        if !(self.weight_square_sum > 0.0) {
            return 0.0;
        }
        self.weight_sum * self.weight_sum / self.weight_square_sum
    }

    pub(super) fn moments(&self) -> Result<(Array1<f64>, Array2<f64>), String> {
        if !(self.weight_sum.is_finite() && self.weight_sum > 0.0) {
            return Err(format!(
                "orthant cubature accumulated no feasible mass (weight sum {:?}); the \
                 constraint face has no representable interior",
                self.weight_sum
            ));
        }
        let q = self.weighted_mean.len();
        let mean = &self.weighted_mean / self.weight_sum;
        let mut covariance = Array2::<f64>::zeros((q, q));
        for i in 0..q {
            for j in 0..=i {
                let centered = self.weighted_second[[i, j]] / self.weight_sum - mean[i] * mean[j];
                covariance[[i, j]] = centered;
                covariance[[j, i]] = centered;
            }
        }
        Ok((mean, covariance))
    }
}

/// Log mass, mean and wall sensitivity of a standard normal restricted to
/// `[low, high]`, with `high = +∞` the half-line.
struct TruncatedStandardNormal {
    /// `ln P(low ≤ Z ≤ high)`.
    log_mass: f64,
    /// `E[Z | low ≤ Z ≤ high] = (φ(low) − φ(high)) / P`.
    mean: f64,
    /// `d mean / dt` when BOTH walls move by `t`: `mean² − (low·φ(low) −
    /// high·φ(high)) / P`, which is `ρ(ρ − low)` on the half-line with
    /// `ρ = φ/Φ̄` the normal hazard.
    mean_wall_derivative: f64,
    /// Rounding `mean` carries from its own formation. Each density term is
    /// `exp(ln φ(t) − ln P)`, so the exponent's absolute rounding — three
    /// operations over `½t²`, `ln √(2π)` and `|ln P|` (`ln P` is itself read to
    /// its magnitude's rounding) — is the term's RELATIVE error, plus the `exp`.
    /// Far in a tail `½t²` dominates, and the mean is resolved to
    /// `ε·t²/2` of itself, not to `ε`.
    mean_band: f64,
}

/// Relative rounding of `exp(ln φ(t) − log_mass)`: the exponent's absolute
/// rounding, which `exp` turns into a relative one, and the `exp`'s own.
fn density_ratio_relative_band(t: f64, log_mass: f64) -> f64 {
    const LOG_SQRT_2PI: f64 = 0.918_938_533_204_672_7;
    gam_linalg::roundoff::accumulation_band(3, 0.5 * t * t + LOG_SQRT_2PI + log_mass.abs())
        + gam_linalg::roundoff::accumulation_growth(1)
}

/// `ln φ(t)`; `−∞` at `t = ±∞`, which is the limit `φ` has there.
fn standard_normal_log_density(t: f64) -> f64 {
    const LOG_SQRT_2PI: f64 = 0.918_938_533_204_672_7;
    -0.5 * t * t - LOG_SQRT_2PI
}

/// The conditional law every coordinate of the separation of variables draws
/// from, evaluated entirely through the upper tail so a wall thirty standard
/// deviations out is as exact as one at the origin.
///
/// A slab in the lower tail is reflected onto the upper tail first — both of
/// its endpoint tails are otherwise within rounding of one and the slab's mass
/// would be their cancellation — and the reflection maps the mean to its
/// negative and leaves the wall derivative unchanged.
///
/// `None` when the interval carries no representable mass: the tail underflowed
/// the log, or the walls crossed.
fn truncated_standard_normal(low: f64, high: f64) -> Option<TruncatedStandardNormal> {
    if !high.is_finite() {
        let log_mass = normal_logsf(low);
        if !log_mass.is_finite() {
            return None;
        }
        let mean = (standard_normal_log_density(low) - log_mass).exp();
        // A wall at `−∞` truncates nothing: mean `0`, and no sensitivity to a
        // wall that is not there.
        let (mean_wall_derivative, mean_band) = if low.is_finite() {
            (mean * (mean - low), mean.abs() * density_ratio_relative_band(low, log_mass))
        } else {
            (0.0, 0.0)
        };
        return Some(TruncatedStandardNormal {
            log_mass,
            mean,
            mean_wall_derivative,
            mean_band,
        });
    }
    if !(high > low) {
        return None;
    }
    let reflect = low + high < 0.0;
    let (a, b) = if reflect { (-high, -low) } else { (low, high) };
    let log_tail_a = normal_logsf(a);
    let log_tail_b = normal_logsf(b);
    if !log_tail_a.is_finite() {
        return None;
    }
    let log_mass = log_tail_a + log1mexp_of_log_removed_mass(log_tail_b - log_tail_a);
    if !log_mass.is_finite() {
        return None;
    }
    let density_a = (standard_normal_log_density(a) - log_mass).exp();
    let density_b = (standard_normal_log_density(b) - log_mass).exp();
    let reflected_mean = density_a - density_b;
    let mean_wall_derivative =
        reflected_mean * reflected_mean - (a * density_a - b * density_b);
    // The two density terms round independently; the difference adds one more.
    let mean_band = density_a * density_ratio_relative_band(a, log_mass)
        + if b.is_finite() { density_b * density_ratio_relative_band(b, log_mass) } else { 0.0 }
        + gam_linalg::roundoff::accumulation_band(1, density_a + density_b);
    Some(TruncatedStandardNormal {
        log_mass,
        mean: if reflect { -reflected_mean } else { reflected_mean },
        mean_wall_derivative,
        mean_band,
    })
}

/// The constraint-normal coordinates of one face, in the order the separation
/// of variables integrates them, with the Cholesky factor of the covariance in
/// that order.
///
/// # Why the order is not the caller's
///
/// The Genz transformation draws coordinate `i` from the standard normal
/// conditioned on the coordinates before it and weights the node by that
/// conditional interval's mass. Which coordinates come first therefore decides
/// how much the later walls swing from node to node, and with correlated
/// normals the swing decides everything: on the face #979 produces (120 rows,
/// correlations to 0.96) the order the retention walk delivers — ascending
/// standardized slack — gives an estimator whose effective sample size is 0.02%
/// of its nodes untilted and 0.65% at the exact saddle-point tilt, while the
/// order below gives 0.65% untilted and 25% tilted. Same nodes, same
/// arithmetic, a thousandfold in efficiency.
///
/// # The order
///
/// Gibson, Glasbey and Elston's greedy rule, as Botev's `cholperm`: with the
/// coordinates already placed held at the conditional truncated MEANS of their
/// own draws, place next the remaining coordinate whose conditional interval
/// carries the least mass. The most constraining wall is integrated first, and
/// every later wall is measured given the walls that constrain it most. The
/// Cholesky factor is built column by column in the same sweep — the
/// conditional variances the rule needs are exactly the pivots — so the face is
/// factorized once, in the order it is integrated in.
struct OrderedFace {
    /// `order[position]` is the caller's index of the coordinate integrated at
    /// `position`.
    order: Vec<usize>,
    /// Centre, upper limits and lower Cholesky factor, all in integration order.
    mean: Array1<f64>,
    upper: Vec<f64>,
    factor: Array2<f64>,
}

fn ordered_face(
    mean: &Array1<f64>,
    upper: &[f64],
    covariance: &Array2<f64>,
) -> Result<OrderedFace, String> {
    let q = mean.len();
    let mut order: Vec<usize> = (0..q).collect();
    let mut permuted_covariance = covariance.clone();
    let mut permuted_mean = mean.clone();
    let mut permuted_upper = upper.to_vec();
    let mut factor = Array2::<f64>::zeros((q, q));
    // Conditional truncated mean of each placed coordinate's standardized draw.
    let mut placed = Array1::<f64>::zeros(q);
    for position in 0..q {
        let mut best: Option<(usize, f64)> = None;
        for candidate in position..q {
            let mut conditional_variance = permuted_covariance[[candidate, candidate]];
            for k in 0..position {
                conditional_variance -= factor[[candidate, k]] * factor[[candidate, k]];
            }
            if !(conditional_variance.is_finite() && conditional_variance > 0.0) {
                return Err(format!(
                    "the constraint-normal covariance is not positive definite: coordinate {} \
                     has conditional variance {conditional_variance:.3e} given {position} \
                     retained coordinate(s)",
                    order[candidate]
                ));
            }
            let conditional_sd = conditional_variance.sqrt();
            let mut conditional_mean = permuted_mean[candidate];
            for k in 0..position {
                conditional_mean += factor[[candidate, k]] * placed[k];
            }
            let low = -conditional_mean / conditional_sd;
            let high = if permuted_upper[candidate].is_finite() {
                (permuted_upper[candidate] - conditional_mean) / conditional_sd
            } else {
                f64::INFINITY
            };
            let log_mass = truncated_standard_normal(low, high)
                .map_or(f64::NEG_INFINITY, |law| law.log_mass);
            if best.is_none_or(|(_, current)| log_mass < current) {
                best = Some((candidate, log_mass));
            }
        }
        let (pick, _) = best.expect("a non-empty candidate range always yields a pick");
        if pick != position {
            order.swap(position, pick);
            permuted_mean.swap(position, pick);
            permuted_upper.swap(position, pick);
            for k in 0..q {
                let swapped = permuted_covariance[[position, k]];
                permuted_covariance[[position, k]] = permuted_covariance[[pick, k]];
                permuted_covariance[[pick, k]] = swapped;
            }
            for k in 0..q {
                let swapped = permuted_covariance[[k, position]];
                permuted_covariance[[k, position]] = permuted_covariance[[k, pick]];
                permuted_covariance[[k, pick]] = swapped;
            }
            for k in 0..position {
                let swapped = factor[[position, k]];
                factor[[position, k]] = factor[[pick, k]];
                factor[[pick, k]] = swapped;
            }
        }
        let mut pivot = permuted_covariance[[position, position]];
        for k in 0..position {
            pivot -= factor[[position, k]] * factor[[position, k]];
        }
        if !(pivot.is_finite() && pivot > 0.0) {
            return Err(format!(
                "the constraint-normal covariance is not positive definite at coordinate {} \
                 (pivot {pivot:.3e})",
                order[position]
            ));
        }
        let diagonal = pivot.sqrt();
        factor[[position, position]] = diagonal;
        for i in (position + 1)..q {
            let mut value = permuted_covariance[[i, position]];
            for k in 0..position {
                value -= factor[[i, k]] * factor[[position, k]];
            }
            factor[[i, position]] = value / diagonal;
        }
        let mut conditional_mean = permuted_mean[position];
        for k in 0..position {
            conditional_mean += factor[[position, k]] * placed[k];
        }
        let low = -conditional_mean / diagonal;
        let high = if permuted_upper[position].is_finite() {
            (permuted_upper[position] - conditional_mean) / diagonal
        } else {
            f64::INFINITY
        };
        // A coordinate whose conditional mass underflowed is placed at its
        // wall: that is where all of its representable mass sits.
        placed[position] = truncated_standard_normal(low, high).map_or(low, |law| law.mean);
    }
    Ok(OrderedFace {
        order,
        mean: permuted_mean,
        upper: permuted_upper,
        factor,
    })
}

/// How the tilt solve ended, carried into the certificate's log line and into
/// a refusal so a reader sees which proposal was actually run.
#[derive(Clone, Debug)]
pub(super) enum TiltStatus {
    /// Newton reached the saddle point.
    Converged { iterations: usize, residual: f64 },
    /// Newton did not reach it and the rule runs untilted — still an unbiased
    /// estimator, only a less efficient one.
    Untilted { reason: String },
}

impl std::fmt::Display for TiltStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TiltStatus::Converged {
                iterations,
                residual,
            } => write!(
                f,
                "converged to the saddle point in {iterations} Newton step(s) (residual {residual:.1e})"
            ),
            TiltStatus::Untilted { reason } => write!(f, "untilted ({reason})"),
        }
    }
}

/// Exponential tilt of the separation-of-variables proposal, at the saddle
/// point of the log-weight.
///
/// ## Why a tilt at all
///
/// The Genz estimator draws `z_i` from the standard normal truncated to its
/// conditional interval and weights the node by that interval's mass. When the
/// constraint normals are CORRELATED, the interval depends strongly on the
/// coordinates drawn before it, so the product of masses swings from node to
/// node and the estimator degenerates into plain Monte Carlo with an effective
/// sample size far below its node count. Drawing `z_i ~ N(μ_i, 1)` truncated to
/// the same interval and reweighting by `exp(μ_i²/2 − μ_i z_i)` leaves the
/// estimator EXACTLY unbiased for any `μ`, so the tilt is a pure conditioning
/// decision carrying no correctness risk — only variance.
///
/// ## Which tilt
///
/// The weight is `exp ψ(z; μ)` with
///
/// ```text
/// ψ(z, μ) = Σ_i [ ln P_i(z_<i, μ_i) + μ_i²/2 − μ_i z_i ],
/// ```
///
/// `P_i` the mass of coordinate `i`'s conditional interval under the tilted
/// law. Botev's minimax tilt (JRSS-B 2017) is the `μ` that minimizes the
/// maximum of `ψ` over `z`: the saddle point, where with `ρ_i` the interval's
/// truncated mean (the normal hazard on a half-line)
///
/// ```text
/// (A)   z_i  =  μ_i + ρ_i                        for every i,
/// (B)   μ_k  =  Σ_{i>k} ρ_i · L_ik / L_ii         for k < q,   μ_q = 0.
/// ```
///
/// (A) places each coordinate at the conditional mean its own tilted law would
/// give; (B) sets each tilt to cancel, to first order, the movement that
/// coordinate induces in every LATER wall — the correlation-driven fluctuation
/// that destroys the effective sample size.
///
/// ## How it is solved
///
/// `ψ` is concave in `z` (a log-concave mass composed with an affine map) and
/// convex in `μ`, so the saddle point is unique and the stationarity system
/// (A)+(B) has a nonsingular symmetric Jacobian. It is solved by Newton's
/// method on that system with the analytic Jacobian and a backtracking line
/// search on the residual. Alternating (A) and (B) as sweeps does not work:
/// alternating a maximization with a minimization is not a contraction near a
/// saddle, and it diverges on the #979 face.
///
/// ## Two-sided coordinates
///
/// A coordinate with a finite upper limit has an interval mass, not a tail
/// mass; its truncated mean `(φ(a) − φ(b))/P` and the wall derivative that
/// enters the Jacobian are the interval forms [`truncated_standard_normal`]
/// carries, so a box face is tilted the same way an orthant is.
///
/// Returns the tilt with `μ_q = 0` and the solve's status; on a failed solve the
/// tilt is `None` and the status names why, so the certificate can report which
/// proposal actually ran.
fn saddle_point_tilt(
    mean: &Array1<f64>,
    upper: &[f64],
    factor: &Array2<f64>,
) -> (Option<Array1<f64>>, TiltStatus) {
    let q = mean.len();
    if q == 0 || factor.dim() != (q, q) || upper.len() != q {
        return (
            None,
            TiltStatus::Untilted {
                reason: "the face geometry is inconsistent".to_string(),
            },
        );
    }
    for i in 0..q {
        if !(factor[[i, i]] > 0.0) {
            return (
                None,
                TiltStatus::Untilted {
                    reason: format!("Cholesky pivot {i} is not positive"),
                },
            );
        }
    }
    let diagonal: Vec<f64> = (0..q).map(|i| factor[[i, i]]).collect();
    let unknowns = 2 * q - 1;
    // Residual of the stationarity system at `v = (z, μ_1..μ_{q−1})`, with the
    // truncated means `ρ` and wall derivatives `D` the Jacobian reuses.
    // The residual's entries, the truncated means and wall derivatives the
    // Jacobian reuses, and the band each entry's own evaluation carries. The band
    // travels with the residual because only the loop that forms an entry can see
    // the magnitudes it accumulated and cancelled.
    let residual = |v: &[f64]| -> Option<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> {
        let (z, mu) = v.split_at(q);
        let tilt_at = |i: usize| if i + 1 < q { mu[i] } else { 0.0 };
        let mut rho = vec![0.0f64; q];
        let mut wall_derivative = vec![0.0f64; q];
        // Rounding each wall carries, which `ρ[i]` inherits scaled by the wall
        // derivative the same call returns.
        let mut wall_band = vec![0.0f64; q];
        let mut mean_band = vec![0.0f64; q];
        for i in 0..q {
            let mut bound = -mean[i];
            let mut bound_magnitude = mean[i].abs();
            for j in 0..i {
                let term = factor[[i, j]] * z[j];
                bound -= term;
                bound_magnitude += term.abs();
            }
            let low = bound / diagonal[i] - tilt_at(i);
            // `low` costs `i` products and `i` subtractions to reach `bound`, one
            // division, and the tilt subtraction.
            wall_band[i] = gam_linalg::roundoff::accumulation_band(
                2 * i + 2,
                bound_magnitude / diagonal[i] + tilt_at(i).abs(),
            );
            let high = if upper[i].is_finite() {
                low + upper[i] / diagonal[i]
            } else {
                f64::INFINITY
            };
            let law = truncated_standard_normal(low, high)?;
            rho[i] = law.mean;
            wall_derivative[i] = law.mean_wall_derivative;
            mean_band[i] = law.mean_band;
        }
        let mut f = vec![0.0f64; unknowns];
        let mut band = vec![0.0f64; unknowns];
        for i in 0..q {
            f[i] = z[i] - tilt_at(i) - rho[i];
            // The entry is exactly zero at the root, so what is left there is the
            // arithmetic that formed it, denominated in the SUMMANDS and not in
            // the vanishing difference: the two subtractions over these three
            // magnitudes, plus `ρ[i]`'s own formation. `ρ[i]` is the truncated
            // mean `E[Z | low ≤ Z ≤ high]`, which moves with its wall at exactly
            // the `mean_wall_derivative` the same call returns, so the wall's
            // rounding reaches the entry scaled by that derivative.
            band[i] = gam_linalg::roundoff::accumulation_band(
                2,
                z[i].abs() + tilt_at(i).abs() + rho[i].abs(),
            ) + wall_derivative[i].abs() * wall_band[i]
                + mean_band[i];
        }
        for k in 0..(q - 1) {
            let mut coupling = 0.0;
            let mut coupling_magnitude = mu[k].abs();
            // Each `ρ[i]` enters scaled by `L_ik/L_ii`, so its own rounding and its
            // wall's reach the entry at that scale.
            let mut inherited = 0.0;
            for i in (k + 1)..q {
                let scale = factor[[i, k]] / diagonal[i];
                let term = rho[i] * scale;
                coupling += term;
                coupling_magnitude += term.abs();
                inherited += scale.abs() * (mean_band[i] + wall_derivative[i].abs() * wall_band[i]);
            }
            f[q + k] = mu[k] - coupling;
            // Two multiplies and one addition per coupled row, and the final
            // subtraction, over the same magnitude sum.
            band[q + k] = gam_linalg::roundoff::accumulation_band(
                3 * (q - k - 1) + 1,
                coupling_magnitude,
            ) + inherited;
        }
        if f.iter().any(|value| !value.is_finite()) {
            return None;
        }
        Some((f, rho, wall_derivative, band))
    };
    let infinity_norm = |f: &[f64]| f.iter().fold(0.0f64, |worst, value| worst.max(value.abs()));

    let mut v = vec![0.0f64; unknowns];
    let Some((mut f, _, mut wall_derivative, mut evaluation_band)) = residual(&v) else {
        return (
            None,
            TiltStatus::Untilted {
                reason: "the untilted rule has no representable conditional mass at the origin"
                    .to_string(),
            },
        );
    };
    const MAX_NEWTON_STEPS: usize = 200;
    for iteration in 0..=MAX_NEWTON_STEPS {
        let norm = infinity_norm(&f);
        // The stationarity system is solved when its residual is inside the band
        // the residual's OWN evaluation leaves. Every entry is a cancelling
        // difference that is exactly zero at the root, so what a converged
        // iterate reads is the accumulation of the summands it differenced —
        // `accumulation_band` at those magnitudes, formed beside each entry. A
        // bar denominated in `1 + max|v|` measures the ITERATE, which is not the
        // quantity being driven to zero and shares none of its units.
        let band = infinity_norm(&evaluation_band);
        if norm <= band {
            let mut tilt = Array1::<f64>::zeros(q);
            for k in 0..(q - 1) {
                tilt[k] = v[q + k];
            }
            return (
                Some(tilt),
                TiltStatus::Converged {
                    iterations: iteration,
                    residual: norm,
                },
            );
        }
        if iteration == MAX_NEWTON_STEPS {
            break;
        }
        // Jacobian of the residual, symmetric: it is minus the Hessian of ψ.
        let mut jacobian = Array2::<f64>::zeros((unknowns, unknowns));
        for i in 0..q {
            jacobian[[i, i]] += 1.0;
            for j in 0..i {
                jacobian[[i, j]] += wall_derivative[i] * factor[[i, j]] / diagonal[i];
            }
            if i + 1 < q {
                jacobian[[i, q + i]] = -(1.0 - wall_derivative[i]);
            }
        }
        for k in 0..(q - 1) {
            let row = q + k;
            jacobian[[row, row]] += 1.0;
            for j in 0..q {
                let mut value = 0.0;
                for i in (k.max(j) + 1)..q {
                    value += wall_derivative[i] * factor[[i, j]] * factor[[i, k]]
                        / (diagonal[i] * diagonal[i]);
                }
                jacobian[[row, j]] = value;
            }
            for j in (k + 1)..(q - 1) {
                jacobian[[row, q + j]] += wall_derivative[j] * factor[[j, k]] / diagonal[j];
            }
        }
        let mut step: Array1<f64> = f.iter().map(|value| -value).collect();
        let solved = FaerLu::new(FaerArrayView::new(&jacobian).as_ref())
            .map(|lu| lu.solve_in_place(array1_to_col_matmut(&mut step)));
        if solved.is_err() || step.iter().any(|value| !value.is_finite()) {
            return (
                None,
                TiltStatus::Untilted {
                    reason: format!("the saddle-point Jacobian is singular at Newton step {iteration}"),
                },
            );
        }
        // Backtracking on the residual norm: the Jacobian is nonsingular, so a
        // stationary point of the residual norm is a root, and monotone descent
        // of the norm cannot stall short of one.
        let mut alpha = 1.0f64;
        let mut accepted = false;
        loop {
            let trial: Vec<f64> = v
                .iter()
                .zip(step.iter())
                .map(|(value, delta)| value + alpha * delta)
                .collect();
            // Halve until the step no longer moves the iterate: past that point every
            // trial is the point already judged, so the search has stalled (#2469).
            if trial == v {
                break;
            }
            if let Some((trial_f, _, trial_derivative, trial_band)) = residual(&trial)
                && infinity_norm(&trial_f) <= (1.0 - opt::constants::ARMIJO_C1 * alpha) * norm
            {
                v = trial;
                f = trial_f;
                wall_derivative = trial_derivative;
                // The band belongs to the residual it was formed beside, so it
                // travels with it: the next iteration judges this `f` against
                // this evaluation's rounding, not the previous one's.
                evaluation_band = trial_band;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            return (
                None,
                TiltStatus::Untilted {
                    reason: format!(
                        "the saddle-point line search stalled at Newton step {iteration} \
                         (residual {norm:.3e})"
                    ),
                },
            );
        }
    }
    (
        None,
        TiltStatus::Untilted {
            reason: format!(
                "the saddle point was not reached in {MAX_NEWTON_STEPS} Newton steps (residual \
                 {:.3e})",
                infinity_norm(&f)
            ),
        },
    )
}

/// The cubature rule for one constraint face: the integration order, the
/// factor, the tilt and the lattices, built once and evaluated on any node
/// range.
///
/// Nodes come from a tent-periodized Kronecker lattice. Replicate `r` is the
/// same lattice under a shift of its own ([`lattice_shift`]), so the replicates
/// are distinct equidistributed point sets whose spread measures the estimator's
/// error. The whole rule is a function of the face geometry and the accuracy
/// alone and regenerates identically wherever it is evaluated.
pub(super) struct OrthantRule {
    nodes: NodeLaw,
    /// `q + tangent_dimension` lattice generators.
    generator: Vec<f64>,
    /// shifts of the same length, one per replicate.
    shifts: Vec<Vec<f64>>,
    tangent_dimension: usize,
    accuracy: MomentAccuracy,
}

/// The law whose nodes a rule makes.
enum NodeLaw {
    Truncated(TiltedFace),
    Projected(ProjectedFace),
}

/// The box-truncated Gaussian, ordered and tilted for the separation of variables.
struct TiltedFace {
    face: OrderedFace,
    /// Per-coordinate tilt in integration order, zero for the untilted rule.
    tilt: Array1<f64>,
    tilt_status: TiltStatus,
}

impl TiltedFace {
    /// The log weights and the points of `nodes` nodes at the lattice's `coordinate`s.
    fn nodes(
        &self,
        nodes: usize,
        coordinate: impl Fn(usize, usize) -> (f64, f64),
    ) -> Result<(Vec<f64>, Array2<f64>), String> {
        let q = self.face.mean.len();
        let factor = &self.face.factor;
        let mut log_weight = vec![0.0f64; nodes];
        let mut mass = vec![1.0f64; nodes];
        let mut z = Array2::<f64>::zeros((q, nodes));
        // `−m_i − Σ_{j<i} L_ij z_j`: coordinate `i`'s wall before its own scale.
        let mut bound = Array2::<f64>::zeros((q, nodes));
        let mut point = Array2::<f64>::zeros((q, nodes));
        for start in (0..q).step_by(PANEL_COORDINATES) {
            let end = (start + PANEL_COORDINATES).min(q);
            for i in start..end {
                bound.row_mut(i).fill(-self.face.mean[i]);
            }
            if start > 0 {
                general_mat_mul(
                    -1.0,
                    &factor.slice(s![start..end, ..start]),
                    &z.slice(s![..start, ..]),
                    1.0,
                    &mut bound.slice_mut(s![start..end, ..]),
                );
            }
            for i in start..end {
                let mut bound = bound.row_mut(i);
                for k in start..i {
                    bound.scaled_add(-factor[[i, k]], &z.row(k));
                }
                let diagonal = factor[[i, i]];
                let tilt = self.tilt[i];
                // `ceiling − wall = upper_i / L_ii` exactly, so the width never
                // goes through a subtraction of two conditional means.
                let width = self.face.upper[i] / diagonal;
                let mut z = z.row_mut(i);
                let mut point = point.row_mut(self.face.order[i]);
                for node in 0..nodes {
                    if log_weight[node] == f64::NEG_INFINITY {
                        continue;
                    }
                    // The draw runs in the TILTED coordinate `z_i − μ_i`: the
                    // conditional interval shifts down by `μ_i` and nothing else
                    // changes.
                    let wall = bound[node] / diagonal - tilt;
                    let (lattice, remaining) = coordinate(i, node);
                    let Some(draw) = draw_interval(wall, wall + width, lattice, remaining)
                        .map_err(|error| format!("orthant cubature coordinate {i}: {error}"))?
                    else {
                        log_weight[node] = f64::NEG_INFINITY;
                        continue;
                    };
                    let value = draw.value + tilt;
                    z[node] = value;
                    point[node] = diagonal * value - bound[node];
                    // Likelihood ratio of the standard normal to the tilted one:
                    // `φ(z)/φ(z − μ) = exp(μ²/2 − μz)`.
                    log_weight[node] += draw.log_mass + tilt * (0.5 * tilt - value);
                    mass[node] *= draw.mass;
                    if mass[node] < MASS_FOLD {
                        log_weight[node] += mass[node].ln();
                        mass[node] = 1.0;
                    }
                }
            }
        }
        for (log_weight, mass) in log_weight.iter_mut().zip(&mass) {
            *log_weight += mass.ln();
        }
        Ok((log_weight, point))
    }

    /// What governs this integrand's difficulty: the efficiency of the proposal,
    /// which tilt ran, how deep the walls sit and how correlated the normals are.
    fn difficulty(&self, covariance: &Array2<f64>, efficiency: f64) -> String {
        let q = self.face.mean.len();
        let depth: Vec<f64> = (0..q)
            .map(|position| {
                let original = self.face.order[position];
                -self.face.mean[position] / covariance[[original, original]].sqrt()
            })
            .collect();
        let depth_min = depth.iter().copied().fold(f64::INFINITY, f64::min);
        let depth_max = depth.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut corr_max: f64 = 0.0;
        for i in 0..q {
            for j in 0..i {
                let denominator = (covariance[[i, i]] * covariance[[j, j]]).sqrt();
                if denominator > 0.0 {
                    corr_max = corr_max.max((covariance[[i, j]] / denominator).abs());
                }
            }
        }
        let mut original_mean = Array1::<f64>::zeros(q);
        for (position, &original) in self.face.order.iter().enumerate() {
            original_mean[original] = self.face.mean[position];
        }
        log::trace!(
            "[orthant-face] q={q} mean={:?} covariance={:?}",
            original_mean.as_slice().map(<[f64]>::to_vec),
            covariance.as_slice().map(<[f64]>::to_vec),
        );
        format!(
            "; the proposal's effective sample size is {:.4}% of its nodes and its tilt {} (wall \
             depth {depth_min:.2}..{depth_max:.2} sd, max |correlation| between constraint \
             normals {corr_max:.3})",
            100.0 * efficiency,
            self.tilt_status
        )
    }
}

impl OrthantRule {
    pub(super) fn new(
        mean: &Array1<f64>,
        upper: &[f64],
        covariance: &Array2<f64>,
        tangent_dimension: usize,
        accuracy: MomentAccuracy,
    ) -> Result<Self, String> {
        let q = mean.len();
        if q == 0 {
            return Err("the orthant rule needs at least one constraint normal".to_string());
        }
        if covariance.dim() != (q, q) || upper.len() != q {
            return Err(format!(
                "orthant rule geometry mismatch: centre={q}, covariance={:?}, upper limits={}",
                covariance.dim(),
                upper.len()
            ));
        }
        let face = ordered_face(mean, upper, covariance)?;
        let (tilt, tilt_status) = saddle_point_tilt(&face.mean, &face.upper, &face.factor);
        if let TiltStatus::Untilted { reason } = &tilt_status {
            log::trace!("[orthant-cubature] q={q} runs untilted: {reason}");
        }
        let tilt = tilt.unwrap_or_else(|| Array1::zeros(q));
        let nodes = NodeLaw::Truncated(TiltedFace { face, tilt, tilt_status });
        Ok(Self::over(nodes, q, tangent_dimension, accuracy))
    }

    /// The rule of a Gaussian moved to its nearest feasible point.
    pub(super) fn projected(face: ProjectedFace) -> Self {
        let q = face.dimension();
        Self::over(NodeLaw::Projected(face), q, 0, MomentAccuracy::SINGLE)
    }

    fn over(
        nodes: NodeLaw,
        coordinates: usize,
        tangent_dimension: usize,
        accuracy: MomentAccuracy,
    ) -> Self {
        let dimension = coordinates + tangent_dimension;
        let first_replicate = accuracy.stream * accuracy.replicates;
        Self {
            nodes,
            generator: kronecker_generator(dimension),
            shifts: (first_replicate..first_replicate + accuracy.replicates)
                .map(|replicate| lattice_shift(replicate, dimension))
                .collect(),
            tangent_dimension,
            accuracy,
        }
    }

    pub(super) fn replicates(&self) -> usize {
        self.shifts.len()
    }

    pub(super) fn dimension(&self) -> usize {
        self.generator.len() - self.tangent_dimension
    }

    /// Make nodes `first..last` of replicate lattice `replicate` and hand them
    /// over in blocks.
    pub(super) fn for_each_block(
        &self,
        replicate: usize,
        first: usize,
        last: usize,
        mut visit: impl FnMut(NodeBlock) -> Result<(), String>,
    ) -> Result<(), String> {
        let shift = self.shifts.get(replicate).ok_or_else(|| {
            format!(
                "the orthant rule carries {} replicate lattices; replicate {replicate} does \
                 not exist",
                self.replicates()
            )
        })?;
        for start in (first..last).step_by(BLOCK_NODES) {
            visit(self.block(shift, start, (last - start).min(BLOCK_NODES))?)?;
        }
        Ok(())
    }

    fn block(&self, shift: &[f64], first: usize, nodes: usize) -> Result<NodeBlock, String> {
        let q = self.dimension();
        let coordinate = |dimension: usize, node: usize| {
            folded_lattice_coordinate(
                (first + node) as f64 + 0.5,
                self.generator[dimension],
                shift[dimension],
            )
        };
        let normal = |dimension: usize, node: usize| {
            let (lattice, remaining) = coordinate(dimension, node);
            standard_normal_quantile_from_tails(
                lattice.max(f64::EPSILON),
                remaining.max(f64::EPSILON),
            )
        };
        let (log_weight, point) = match &self.nodes {
            NodeLaw::Truncated(face) => face.nodes(nodes, &coordinate)?,
            NodeLaw::Projected(face) => {
                let mut point = Array2::<f64>::zeros((q, nodes));
                let mut held = HeldRows::default();
                for (node, values) in point.columns_mut().into_iter().enumerate() {
                    let mut drawn: Vec<f64> = (0..q).map(|i| normal(i, node)).collect();
                    face.nearest(&mut drawn, &mut held, values)?;
                }
                (vec![0.0; nodes], point)
            }
        };
        // The tent fold preserves the uniform measure, so `Φ⁻¹` of a folded
        // coordinate is standard normal.
        let tangent = Array2::from_shape_fn((self.tangent_dimension, nodes), |(slot, node)| {
            normal(q + slot, node)
        });
        Ok(NodeBlock { log_weight, point, tangent })
    }

    /// The refusal of a rule that does not reach its certificate within
    /// [`ORTHANT_MOMENT_MAXIMUM_POINTS`].
    fn refusal(
        &self,
        covariance: &Array2<f64>,
        error: f64,
        nodes: usize,
        efficiency: f64,
    ) -> String {
        let difficulty = match &self.nodes {
            NodeLaw::Truncated(face) => face.difficulty(covariance, efficiency),
            NodeLaw::Projected(_) => String::new(),
        };
        format!(
            "the moments of a {}-dimensional constraint face did not reach the certified \
             accuracy: the replicate standard error {error:.3e} still exceeds {:.1e} at {nodes} \
             cubature nodes over {} replicate lattices{difficulty}",
            self.dimension(),
            self.accuracy.standard_error,
            self.replicates()
        )
    }
}

/// One coordinate of the tent-periodized, shifted Kronecker lattice, as
/// `(folded, 1 − folded)` with the second formed without a subtraction.
///
/// The raw sequence leaves the integrand non-periodic across the cube face,
/// which costs the lattice rule most of its rate; folding `x ↦ 1 − |2x − 1|`
/// preserves the uniform measure and periodizes it.
fn folded_lattice_coordinate(offset: f64, generator: f64, shift: f64) -> (f64, f64) {
    let raw = offset * generator + shift;
    let fractional = raw - raw.floor();
    let upper_side = (2.0 * fractional - 1.0).abs();
    (1.0 - upper_side, upper_side)
}

/// Kronecker (Richtmyer) lattice generator `α_i = frac(√p_i)` over the primes.
/// Deterministic and table-free: the sequence is reproduced from the primes
/// themselves, so the reported covariance does not depend on a stored vector of
/// magic direction numbers or on any random seed.
fn kronecker_generator(dimension: usize) -> Vec<f64> {
    let mut generator = Vec::with_capacity(dimension);
    let mut candidate = 2u64;
    while generator.len() < dimension {
        if is_prime(candidate) {
            let root = (candidate as f64).sqrt();
            generator.push(root - root.floor());
        }
        candidate += 1;
    }
    generator
}

/// The shift of one replicate lattice: a fixed hash of the replicate and the
/// dimension, uniform on `[0, 1)`, which is what makes the replicates' errors
/// independent draws of one distribution (Cranley-Patterson).
fn lattice_shift(replicate: usize, dimension: usize) -> Vec<f64> {
    let base = splitmix64_hash(replicate as u64);
    (0..dimension as u64)
        .map(|index| {
            let bits = splitmix64_hash(base.wrapping_add(index));
            (bits >> 11) as f64 / (1u64 << f64::MANTISSA_DIGITS) as f64
        })
        .collect()
}

fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    let mut divisor = 2u64;
    while divisor * divisor <= value {
        if value % divisor == 0 {
            return false;
        }
        divisor += 1;
    }
    true
}

#[cfg(test)]
mod tests;
