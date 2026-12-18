//! The certified cubature over a Gaussian `u ~ N(m, W)` restricted to `u ≥ 0` and to any
//! further walls `C u ≥ t`: the order of integration, the saddle-point tilt, the replicate
//! sequences, and the certificate that stops it.
//!
//! # How a node is made
//!
//! Every coordinate `u_k` and every wall is a row with a value linear in `u`. The values are
//! written in independent standard normals `z_1, z_2, …`, each the part of one row's value that
//! the ones before leave free, until no row has a part of its own left. A row then bounds the
//! last `z_i` it reads. Genz's separation of variables draws `z_i` from the standard normal on
//! the interval its rows leave it given `z_1..z_{i−1}`, and weights the node by the product of
//! those intervals' masses. Every moment is an integral of one integrand over the unit cube, so
//! a single cubature delivers the normalizing probability, the mean and the second moment
//! together, however many rows meet in a corner.
//!
//! # What it costs
//!
//! Nodes are made and folded in blocks ([`NodeBlock`]). The two dense passes, the
//! rows' values and the second moment `Σ w·uuᵀ`, are then matrix products over
//! the block, and the scalar work left per coordinate is one normal tail and one
//! quantile. A tail is read as a probability while it is representable and
//! through its logarithm only past [`LINEAR_TAIL_REACH`].

use super::{
    ORTHANT_MOMENT_INITIAL_POINTS, ORTHANT_MOMENT_MAXIMUM_POINTS,
    ORTHANT_MOMENT_RELATIVE_TOLERANCE, ORTHANT_MOMENT_REPLICATES, log1mexp_of_log_removed_mass,
    scalar_truncated_moments,
};
use faer::Side;
use gam_linalg::faer_ndarray::{FaerArrayView, FaerCholesky, FaerLu, array1_to_col_matmut};
use gam_linalg::utils::splitmix64_hash;
use gam_math::probability::{
    normal_cdf_and_pdf, normal_logsf, standard_normal_quantile_from_log_cdf,
    standard_normal_quantile_from_tails,
};
use gam_math::special::HALF_LN_TWO_PI;
use gam_problem::LinearInequalityConstraints;
use ndarray::linalg::general_mat_mul;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayViewMut2, Axis, Zip, s};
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
/// probability. `Φ̄(35) ≈ 1e-268`, and its product with a sequence's coordinate no
/// smaller than `f64::EPSILON` is a normal `f64`; a deeper wall goes through
/// logarithms.
const LINEAR_TAIL_REACH: f64 = 35.0;

/// A node's running product of interval masses is folded into its log weight
/// once it falls below this, which leaves room for one more factor of
/// `Φ̄(LINEAR_TAIL_REACH)` above the subnormal range.
const MASS_FOLD: f64 = 1e-30;

/// Consecutive nodes of one replicate, in the CALLER's coordinate order.
pub(super) struct NodeBlock {
    /// Unnormalized log weight per node; `−∞` where the node's feasible mass
    /// underflowed or its walls crossed, whose coordinates mean nothing.
    log_weight: Vec<f64>,
    /// `u`, one row per coordinate and one column per node.
    point: Array2<f64>,
    /// Independent standard normals drawn from the sequence's dimensions past the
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

/// `share` and what is left beside it. A sequence's coordinate is resolved no finer than
/// `f64::EPSILON`, and both ends of its range keep a representable probability.
#[inline]
fn both_shares(share: f64) -> [f64; 2] {
    [share.max(f64::EPSILON), (1.0 - share).max(f64::EPSILON)]
}

/// Draw from `[wall, ceiling]` (`ceiling = +∞` is the half-line) at the fraction
/// `share` of its mass. `None` when the interval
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
    share: f64,
) -> Result<Option<IntervalDraw>, String> {
    if !(ceiling > wall) {
        return Ok(None);
    }
    let reflect = wall + ceiling < 0.0;
    let (low, high) = if reflect { (-ceiling, -wall) } else { (wall, ceiling) };
    let [share, remaining] = both_shares(share);
    let (mass, log_mass, sampled) = if low < LINEAR_TAIL_REACH {
        let (below, above) = normal_tails(low);
        let beyond = if high.is_finite() { normal_tails(high).1 } else { 0.0 };
        let mass = above - beyond;
        if !(mass > 0.0) {
            return Ok(None);
        }
        let sampled = standard_normal_quantile_from_tails(
            below + share * mass,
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
                (share * removed.exp_m1()).ln_1p()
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

/// First two moments of `u ~ N(mean, covariance)` restricted to `u ≥ 0` and `walls`. One
/// dimension has the closed form and is evaluated exactly.
pub(super) fn truncated_moments(
    mean: &Array1<f64>,
    walls: &LinearInequalityConstraints,
    covariance: &Array2<f64>,
) -> Result<(Array1<f64>, Array2<f64>), String> {
    if mean.len() == 1 {
        let (low, high) = interval_on_a_line(walls)?;
        let (moment, variance) =
            scalar_truncated_moments(mean[0] - low, covariance[[0, 0]], high - low)?;
        return Ok((moment + low, variance));
    }
    let rule = OrthantRule::new(mean, walls, covariance)?;
    let certified = certified_orthant_moments(&rule, covariance)?;
    Ok((certified.mean, certified.covariance))
}

/// Walls that may hold the moments of a face, and the constraint rows they are made of: the slopes
/// `walls.a` are `rows·lift`.
pub(super) struct CandidateWalls<'a> {
    pub(super) walls: LinearInequalityConstraints,
    pub(super) rows: Array2<f64>,
    pub(super) lift: &'a Array2<f64>,
}

/// Candidate walls at unit spread, put together by what they read.
///
/// A wall reads every coordinate of the face. The row it is made of may read few coefficients, 13
/// of 156 in a transformation-normal monotonicity system, and then a node is lifted to the
/// coefficients once and each wall is asked there.
struct StandardizedWalls<'a> {
    candidates: &'a CandidateWalls<'a>,
    /// Takes a node to what the groups read, where that is not the node itself.
    lift: Option<&'a Array2<f64>>,
    groups: Vec<WallGroup>,
}

/// Walls that read the same entries.
struct WallGroup {
    /// The places among the candidates.
    places: Vec<usize>,
    support: Vec<usize>,
    reads: Array2<f64>,
    heights: Vec<f64>,
}

impl<'a> StandardizedWalls<'a> {
    fn new(candidates: &'a CandidateWalls<'a>, covariance: &Array2<f64>) -> Self {
        let slopes = &candidates.walls.a;
        let deviations = (&slopes.dot(covariance) * slopes).sum_axis(Axis(1)).mapv(f64::sqrt);
        // The multiplications that one node costs on either way.
        let read = |matrix: &Array2<f64>| matrix.iter().filter(|&&value| value != 0.0).count();
        let (matrix, lift) = if read(&candidates.rows) + candidates.lift.len() < read(slopes) {
            (&candidates.rows, Some(candidates.lift))
        } else {
            (slopes, None)
        };
        let mut alike = std::collections::BTreeMap::<Vec<usize>, Vec<usize>>::new();
        for (place, row) in matrix.rows().into_iter().enumerate() {
            let support = (0..row.len()).filter(|&entry| row[entry] != 0.0).collect();
            alike.entry(support).or_default().push(place);
        }
        let groups = alike
            .into_iter()
            .map(|(support, places)| {
                let mut reads = matrix.select(Axis(0), &places).select(Axis(1), &support);
                for (mut row, &place) in reads.rows_mut().into_iter().zip(&places) {
                    row /= deviations[place];
                }
                let heights =
                    places.iter().map(|&at| candidates.walls.b[at] / deviations[at]).collect();
                WallGroup { places, support, reads, heights }
            })
            .collect();
        Self { candidates, lift, groups }
    }

    /// How far each node, a column of `point`, lies outside the wall it is furthest outside of,
    /// and that wall's place. The distance is zero for a node inside all of them.
    fn furthest(&self, point: ArrayView2<'_, f64>) -> (Array1<f64>, Vec<usize>) {
        let lifted = self.lift.map(|lift| lift.dot(&point));
        let read = lifted.as_ref().map_or(point, |lifted| lifted.view());
        let mut furthest = Array1::<f64>::zeros(point.ncols());
        let mut places = vec![0; point.ncols()];
        for group in &self.groups {
            let own = read.select(Axis(0), &group.support);
            for first in (0..group.places.len()).step_by(BLOCK_NODES) {
                let part = first..(first + BLOCK_NODES).min(group.places.len());
                let values = group.reads.slice(s![part.clone(), ..]).dot(&own);
                for (at, values) in part.zip(values.rows()) {
                    let height = group.heights[at];
                    // Nearly every wall has no node further outside, which needs no branch per node.
                    let any = Zip::from(values)
                        .and(&furthest)
                        .fold(false, |any, &value, &most| any | (height - value > most));
                    if !any {
                        continue;
                    }
                    for (node, &value) in values.iter().enumerate() {
                        if height - value > furthest[node] {
                            furthest[node] = height - value;
                            places[node] = group.places[at];
                        }
                    }
                }
            }
        }
        (furthest, places)
    }
}

/// The walls among `candidates` that hold the moments of `N(mean, covariance)` on `u ≥ 0`: beside
/// them, leaving out what lies outside the others moves none by more than
/// [`ORTHANT_MOMENT_RELATIVE_TOLERANCE`].
///
/// A rule's work grows with the square of its walls, and a bound on a derivative at each of
/// 20,000 times has as many. The rule starts without any, takes up the ones that its nodes lie
/// furthest outside of, and is made again; on one replicate while much is missing, then on all.
pub(super) fn holding_walls(
    mean: &Array1<f64>,
    candidates: CandidateWalls<'_>,
    covariance: &Array2<f64>,
) -> Result<LinearInequalityConstraints, String> {
    // As many walls as coordinates cost about what the coordinates do.
    if candidates.walls.b.len() <= mean.len() {
        return Ok(candidates.walls);
    }
    let standardized = StandardizedWalls::new(&candidates, covariance);
    let mut taken: Vec<usize> = Vec::new();
    let mut replicates = 1;
    loop {
        let walls = LinearInequalityConstraints {
            a: candidates.walls.a.select(Axis(0), &taken),
            b: candidates.walls.b.select(Axis(0), &taken),
        };
        let rule = OrthantRule::new(mean, &walls, covariance)?;
        let mut missing = rule.missing_walls(&standardized, covariance, replicates)?;
        // Rounding can leave a node outside a wall that made it.
        missing.retain(|row| !taken.contains(row));
        if !missing.is_empty() {
            taken.extend(missing);
        } else if replicates < rule.replicates() {
            replicates = rule.replicates();
        } else {
            return Ok(walls);
        }
    }
}

/// The interval on which every `value + step·z` of `rows` is non-negative.
fn interval(rows: impl Iterator<Item = (f64, f64)>) -> (f64, f64) {
    rows.fold((f64::NEG_INFINITY, f64::INFINITY), |(low, high), (value, step)| {
        let edge = -value / step;
        if step > 0.0 {
            (low.max(edge), high)
        } else if step < 0.0 {
            (low, high.min(edge))
        } else {
            (low, high)
        }
    })
}

/// What `u ≥ 0` and `walls` leave of a single coordinate.
pub(super) fn interval_on_a_line(
    walls: &LinearInequalityConstraints,
) -> Result<(f64, f64), String> {
    let walls = walls.a.column(0).into_iter().zip(&walls.b).map(|(&step, &bound)| (-bound, step));
    let (low, high) = interval(std::iter::once((0.0, 1.0)).chain(walls));
    if high > low {
        Ok((low, high))
    } else {
        Err(format!(
            "constraint rows bound one coefficient direction from opposite sides with no width \
             between them ({low:.6e} to {high:.6e} above the nearest): an equality, whose \
             posterior has no density on them"
        ))
    }
}

/// The moments a certified run of the orthant rule delivers.
pub(super) struct CertifiedOrthantMoments {
    pub(super) mean: Array1<f64>,
    pub(super) covariance: Array2<f64>,
    /// Nodes each replicate was run to.
    pub(super) nodes_per_replicate: usize,
}

/// Run `rule` on every replicate until the replicate standard error of
/// every moment entry is within [`ORTHANT_MOMENT_RELATIVE_TOLERANCE`].
///
/// The replicates run in parallel and each is accumulated sequentially, so the
/// result does not depend on the thread count.
///
/// The certificate is the spread of INDEPENDENT replicates, not the movement
/// between consecutive passes of one of them, because movement cannot see bias:
/// a proposal whose weights are dominated by a handful of nodes moves slowly
/// between passes while being nowhere near the answer.
///
/// A pass extends every replicate, since each is a prefix
/// sequence, to at most twice its length, and to less when the error, which
/// falls no slower than `N^{−1/2}`, says less is enough.
pub(super) fn certified_orthant_moments(
    rule: &OrthantRule,
    covariance: &Array2<f64>,
) -> Result<CertifiedOrthantMoments, String> {
    let q = rule.dimension();
    let standard_error = ORTHANT_MOMENT_RELATIVE_TOLERANCE;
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
                 {} replicates: standard error {error:.3e} (target \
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
/// Each replicate is one permuted sequence's estimate of the same moments, so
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

/// A standard normal restricted to `[low, high]`, with `high = +∞` the half-line.
struct TruncatedStandardNormal {
    /// `ln P(low ≤ Z ≤ high)`.
    log_mass: f64,
    /// `E[Z | low ≤ Z ≤ high] = (φ(low) − φ(high)) / P`.
    mean: f64,
    /// `φ(low)/P` and `φ(high)/P`: how fast `ln P` falls with the one end and rises with the
    /// other.
    density: [f64; 2],
    /// Rounding `mean` carries from its own formation. Each density term is
    /// `exp(ln φ(t) − ln P)`, so the exponent's absolute rounding — three
    /// operations over `½t²`, `ln √(2π)` and `|ln P|` (`ln P` is itself read to
    /// its magnitude's rounding) — is the term's RELATIVE error, plus the `exp`.
    /// Far in a tail `½t²` dominates, and the mean is resolved to
    /// `ε·t²/2` of itself, not to `ε`.
    mean_band: f64,
}

impl TruncatedStandardNormal {
    /// How fast the mean follows each end of `[low, high]`, the interval this law is on.
    fn end_derivatives(&self, low: f64, high: f64) -> [f64; 2] {
        let [at_low, at_high] = self.density;
        let follow = |density: f64, distance: f64| {
            if density > 0.0 { (density * distance).max(0.0) } else { 0.0 }
        };
        [follow(at_low, self.mean - low), follow(at_high, high - self.mean)]
    }
}

/// Relative rounding of `exp(ln φ(t) − log_mass)`: the exponent's absolute
/// rounding, which `exp` turns into a relative one, and the `exp`'s own.
fn density_ratio_relative_band(t: f64, log_mass: f64) -> f64 {
    gam_linalg::roundoff::accumulation_band(3, 0.5 * t * t + HALF_LN_TWO_PI + log_mass.abs())
        + gam_linalg::roundoff::accumulation_growth(1)
}

/// `ln φ(t)`; `−∞` at `t = ±∞`, which is the limit `φ` has there.
fn standard_normal_log_density(t: f64) -> f64 {
    -0.5 * t * t - HALF_LN_TWO_PI
}

/// The conditional law every coordinate of the separation of variables draws
/// from, evaluated entirely through the upper tail so a wall thirty standard
/// deviations out is as exact as one at the origin.
///
/// A slab in the lower tail is reflected onto the upper tail first — both of
/// its endpoint tails are otherwise within rounding of one and the slab's mass
/// would be their cancellation — and the reflection maps the mean to its
/// negative and exchanges the ends.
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
        // A wall at `−∞` truncates nothing: mean `0`, exactly.
        let mean_band = if low.is_finite() {
            mean.abs() * density_ratio_relative_band(low, log_mass)
        } else {
            0.0
        };
        return Some(TruncatedStandardNormal { log_mass, mean, density: [mean, 0.0], mean_band });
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
    // The two density terms round independently; the difference adds one more.
    let mean_band = density_a * density_ratio_relative_band(a, log_mass)
        + if b.is_finite() { density_b * density_ratio_relative_band(b, log_mass) } else { 0.0 }
        + gam_linalg::roundoff::accumulation_band(1, density_a + density_b);
    Some(TruncatedStandardNormal {
        log_mass,
        mean: if reflect { -reflected_mean } else { reflected_mean },
        density: if reflect { [density_b, density_a] } else { [density_a, density_b] },
        mean_band,
    })
}

/// The rows of one face, written in the independent directions `z` in the order the separation
/// of variables integrates them: `offset + rows·z ≥ 0`.
///
/// # The order
///
/// A row depends on the directions before its own, so how much its wall swings from node to
/// node, and with it how many nodes count, is decided by the order. The next direction is the
/// one that settles the most rows, and among those the one whose interval has the least mass,
/// with the directions already placed held at the means of their own draws.
///
/// Where every row has a direction of its own this is the greedy rule of Gibson, Glasbey and
/// Elston. On 120 rows with correlations to 0.96 it makes 25% of the nodes count after the
/// tilt, against 0.65% in the order of the rows' distances. Where more rows than directions
/// meet, as at a corner of a surface that rises both ways, a row that is settled late finds its
/// interval already closed by the others: with 84 rows over 48 directions, the least mass alone
/// leaves 97% of the nodes without any, and settling the most rows leaves none so.
struct OrderedFace {
    /// One row per coordinate and per wall, sorted by the last direction it reads.
    rows: Array2<f64>,
    offset: Array1<f64>,
    /// The rows that read no direction after `i` end at `ends[i]`.
    ends: Vec<usize>,
    /// The row that is the caller's coordinate `k`.
    coordinate: Vec<usize>,
    /// The mean of each direction's own draw, given the ones before at theirs.
    start: Array1<f64>,
}

impl OrderedFace {
    fn directions(&self) -> usize {
        self.ends.len()
    }

    /// The rows that bound direction `i`.
    fn walls(&self, i: usize) -> std::ops::Range<usize> {
        let first = if i == 0 { 0 } else { self.ends[i - 1] };
        first..self.ends[i]
    }
}

/// Reflects the directions that `rows` read, so that `row` reads the first of them alone and with a
/// positive step.
fn turn_onto(mut rows: ArrayViewMut2<'_, f64>, row: usize) {
    let mut mirror = rows.row(row).to_owned();
    let length = mirror.dot(&mirror).sqrt();
    let side = if mirror[0] < 0.0 { -1.0 } else { 1.0 };
    mirror[0] += side * length;
    let along = rows.dot(&mirror) * (2.0 / mirror.dot(&mirror));
    for (mut other, along) in rows.outer_iter_mut().zip(along) {
        other.scaled_add(-along, &mirror);
    }
    // The reflection has taken the row to `−side·length`.
    rows.column_mut(0).mapv_inplace(|step| -side * step);
}

fn ordered_face(
    mean: &Array1<f64>,
    walls: &LinearInequalityConstraints,
    covariance: &Array2<f64>,
) -> Result<OrderedFace, String> {
    let q = mean.len();
    let root = match covariance.cholesky(Side::Lower) {
        Ok(factor) if factor.diag().iter().all(|pivot| pivot.is_finite()) => factor.lower_triangular(),
        _ => return Err("the constraint-normal covariance is not positive definite".to_string()),
    };
    let axes = Array2::<f64>::eye(q);
    let normals = ndarray::concatenate![Axis(0), axes.view(), walls.a.view()];
    let beyond = walls.a.dot(mean) - &walls.b;
    let offset = ndarray::concatenate![Axis(0), mean.view(), beyond.view()];
    // Every row in independent standard normals. A step turns the ones left so that the row taken
    // reads one of them alone, which keeps the rows' covariance to rounding. Reducing the covariance
    // itself divides by what the row has left, and a wall can have next to nothing.
    let mut rows = normals.dot(&root);
    // A row is settled when what is left of its variance is less than its terms resolve, by the
    // rule that admits a row as a coordinate.
    let sizes = normals.mapv(f64::abs);
    let resolved = (&sizes.dot(&covariance.mapv(f64::abs)) * &sizes).sum_axis(Axis(1))
        * (q as f64 * f64::EPSILON / ORTHANT_MOMENT_RELATIVE_TOLERANCE);
    let mut open: Vec<usize> = (0..offset.len())
        .filter(|&row| rows.row(row).dot(&rows.row(row)) > resolved[row])
        .collect();
    let mut value = offset.clone();
    let (mut sorted, mut ends, mut start) = (Vec::new(), Vec::new(), Vec::new());
    while !open.is_empty() {
        let direction = ends.len();
        // The covariance that the directions so far leave of the open rows, which go by their place
        // in `open` here.
        let unread = rows.slice(s![.., direction..]).select(Axis(0), &open);
        let left = unread.dot(&unread.t());
        // The share of `row`'s own direction in `other`.
        let share = |row: usize, other: usize| {
            let scale = left[[row, row]].sqrt();
            if other == row { scale } else { left[[other, row]] / scale }
        };
        let settled_by = |row: usize| -> Vec<usize> {
            let settles = |&other: &usize| {
                other == row
                    || direction + 1 == q
                    || left[[other, other]] - share(row, other).powi(2) <= resolved[open[other]]
            };
            (0..open.len()).filter(settles).collect()
        };
        let bounds = |row: usize, settled: &[usize]| {
            interval(settled.iter().map(|&other| (value[open[other]], share(row, other))))
        };
        let mut best: Option<(usize, usize, f64)> = None;
        for row in 0..open.len() {
            let settled = settled_by(row);
            let (low, high) = bounds(row, &settled);
            let log_mass = truncated_standard_normal(low, high)
                .map_or(f64::NEG_INFINITY, |law| law.log_mass);
            if best.is_none_or(|(_, most, least)| {
                settled.len() > most || (settled.len() == most && log_mass < least)
            }) {
                best = Some((row, settled.len(), log_mass));
            }
        }
        let (row, _, _) = best.expect("an open row to take a direction from");
        let settled = settled_by(row);
        let (low, high) = bounds(row, &settled);
        // A direction whose interval has no representable mass is placed at its wall: that is
        // where all of its mass sits.
        let place = truncated_standard_normal(low, high)
            .map_or(low, |law| law.mean);
        let settled: Vec<usize> = settled.into_iter().map(|other| open[other]).collect();
        turn_onto(rows.slice_mut(s![.., direction..]), open[row]);
        for &other in &open {
            value[other] += rows[[other, direction]] * place;
        }
        for &other in &settled {
            rows.slice_mut(s![other, direction + 1..]).fill(0.0);
        }
        open.retain(|other| !settled.contains(other));
        sorted.extend(settled);
        ends.push(sorted.len());
        start.push(place);
    }
    let place_of = |k: usize| sorted.iter().position(|&row| row == k);
    Ok(OrderedFace {
        rows: rows.select(Axis(0), &sorted).slice_move(s![.., ..ends.len()]),
        offset: offset.select(Axis(0), &sorted),
        coordinate: (0..q).map(|k| place_of(k).expect("a coordinate has a variance")).collect(),
        ends,
        start: Array1::from_vec(start),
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

/// The temperatures of [`SmoothWall`] that the tilt is solved at, in standard deviations of a
/// direction, each from the solution of the last. At the first, walls that would close an
/// interval at the starting point still leave it open; the last is close to the walls.
const TILT_TEMPERATURES: [f64; 4] = [4.0, 1.0, 0.25, 0.0625];

/// The residual at which a tilt is solved. It decides only how many nodes count, and the spread
/// of the weights moves with the square of its error.
const TILT_RESIDUAL: f64 = 1e-8;

/// One end of a direction's interval as a smooth function of the directions before it.
///
/// The end is the highest of several walls, and the tilt's saddle point likes to sit where two
/// of them cross, which no Newton step finds. The logarithm of the mean of `exp(wall/τ)` is
/// convex like the maximum, never above it, and the wall itself where there is only one.
struct SmoothWall {
    position: f64,
    /// `−∂position/∂z`.
    slope: Array1<f64>,
    /// Rows whose Gram matrix is the size of `∂²position/∂z²`.
    bend: Vec<Array1<f64>>,
}

impl SmoothWall {
    /// The lower end of direction `i` for `side = 1`, the upper for `side = −1`.
    fn new(
        face: &OrderedFace,
        i: usize,
        z: ArrayView1<'_, f64>,
        side: f64,
        temperature: f64,
    ) -> Self {
        let mut walls: Vec<(f64, Array1<f64>)> = Vec::new();
        for row in face.walls(i) {
            let step = face.rows[[row, i]];
            if step * side > 0.0 {
                let mut slope = &face.rows.row(row) / step;
                slope[i] = 0.0;
                walls.push((side * (-face.offset[row] / step - slope.dot(&z)), slope));
            }
        }
        let mut slope = Array1::zeros(face.directions());
        if walls.is_empty() {
            return Self { position: -side * f64::INFINITY, slope, bend: Vec::new() };
        }
        let highest = walls.iter().fold(f64::NEG_INFINITY, |highest, wall| highest.max(wall.0));
        let weights: Vec<f64> =
            walls.iter().map(|wall| ((wall.0 - highest) / temperature).exp()).collect();
        let total: f64 = weights.iter().sum();
        for (wall, weight) in walls.iter().zip(&weights) {
            slope.scaled_add(weight / total, &wall.1);
        }
        let bend = if walls.len() == 1 {
            Vec::new()
        } else {
            let away = |(wall, weight): (&(f64, Array1<f64>), &f64)| {
                (&wall.1 - &slope) * (weight / (total * temperature)).sqrt()
            };
            walls.iter().zip(&weights).map(away).collect()
        };
        let position = side * (highest + temperature * (total / walls.len() as f64).ln());
        Self { position, slope, bend }
    }
}

/// The stationarity system (A), (B) of [`saddle_point_tilt`] at one `(z, μ)`.
struct Stationarity {
    residual: Array1<f64>,
    /// What the rounding of the means leaves of `residual` at its root.
    resolution: f64,
    /// `−∂ρ_i/∂z_j`, strictly lower triangular.
    pull: Array2<f64>,
    /// `−∂ρ_i/∂μ_i`.
    give: Array1<f64>,
    /// Rows whose Gram matrix is `−∂²ψ/∂z²`.
    curvature: Vec<Array1<f64>>,
}

impl Stationarity {
    /// `None` where a direction's interval has no representable mass.
    fn at(face: &OrderedFace, point: &Array1<f64>, temperature: f64) -> Option<Self> {
        let q = face.directions();
        let (z, tilt) = point.view().split_at(Axis(0), q);
        let mut residual = point.clone();
        let mut resolution = 0.0;
        let mut pull = Array2::<f64>::zeros((q, q));
        let mut give = Array1::<f64>::zeros(q);
        let mut curvature = Vec::new();
        for i in 0..q {
            let near = SmoothWall::new(face, i, z, 1.0, temperature);
            let far = SmoothWall::new(face, i, z, -1.0, temperature);
            let (low, high) = (near.position - tilt[i], far.position - tilt[i]);
            let law = truncated_standard_normal(low, high)?;
            let [at_low, at_high] = law.density;
            let [with_low, with_high] = law.end_derivatives(low, high);
            residual[i] -= tilt[i] + law.mean;
            let mut forces = residual.slice_mut(s![q..]);
            forces.scaled_add(-at_low, &near.slope);
            forces.scaled_add(at_high, &far.slope);
            let steepest = near.slope.iter().chain(&far.slope);
            resolution += law.mean_band * steepest.fold(1.0_f64, |most, slope| most.max(slope.abs()));
            pull.row_mut(i).scaled_add(with_low, &near.slope);
            pull.row_mut(i).scaled_add(with_high, &far.slope);
            give[i] = with_low + with_high;
            curvature.push((&near.slope - &far.slope) * (at_low * at_high).sqrt());
            curvature.extend(near.bend.into_iter().map(|row| row * at_low.sqrt()));
            curvature.extend(far.bend.into_iter().map(|row| row * at_high.sqrt()));
            curvature.push(near.slope * with_low.sqrt());
            curvature.push(far.slope * with_high.sqrt());
        }
        let finite = residual.iter().all(|value| value.is_finite());
        finite.then_some(Self { residual, resolution, pull, give, curvature })
    }

    fn size(&self) -> f64 {
        self.residual.iter().fold(0.0, |most, value| most.max(value.abs()))
    }

    fn jacobian(&self) -> Array2<f64> {
        let q = self.give.len();
        let mut jacobian = Array2::<f64>::eye(2 * q);
        for i in 0..q {
            jacobian[[i, q + i]] = self.give[i] - 1.0;
            for j in 0..i {
                jacobian[[i, j]] = self.pull[[i, j]];
                jacobian[[q + j, q + i]] = self.pull[[i, j]];
            }
        }
        let rows: Vec<ArrayView1<'_, f64>> = self.curvature.iter().map(|row| row.view()).collect();
        let rows = ndarray::stack(Axis(0), &rows).expect("rows over the same directions");
        jacobian.slice_mut(s![q.., ..q]).assign(&rows.t().dot(&rows));
        jacobian
    }
}

/// The saddle point at one temperature by Newton's method from `point`, with the steps it took
/// and the residual it left.
fn saddle_point(
    face: &OrderedFace,
    mut point: Array1<f64>,
    temperature: f64,
) -> Result<(Array1<f64>, usize, f64), String> {
    const MAX_NEWTON_STEPS: usize = 200;
    let mut here = Stationarity::at(face, &point, temperature)
        .ok_or("the untilted rule has no representable conditional mass where it starts")?;
    for iteration in 0..MAX_NEWTON_STEPS {
        let size = here.size();
        if size <= TILT_RESIDUAL.max(here.resolution) {
            return Ok((point, iteration, size));
        }
        let jacobian = here.jacobian();
        let mut step = -&here.residual;
        let solved = FaerLu::new(FaerArrayView::new(&jacobian).as_ref())
            .map(|lu| lu.solve_in_place(array1_to_col_matmut(&mut step)));
        if solved.is_err() || step.iter().any(|value| !value.is_finite()) {
            return Err(format!("the saddle-point Jacobian is singular at Newton step {iteration}"));
        }
        // The Jacobian is nonsingular, so a stationary point of the residual norm is a root, and
        // monotone descent of the norm cannot stall short of one.
        let mut alpha = 1.0_f64;
        loop {
            let trial = &point + &(&step * alpha);
            // Past the last bit every trial is the point already judged (#2469).
            if trial == point {
                return Err(format!(
                    "the saddle-point line search stalled at Newton step {iteration} (residual \
                     {size:.3e})"
                ));
            }
            if let Some(next) = Stationarity::at(face, &trial, temperature)
                && next.size() <= (1.0 - opt::constants::ARMIJO_C1 * alpha) * size
            {
                point = trial;
                here = next;
                break;
            }
            alpha *= 0.5;
        }
    }
    Err(format!(
        "the saddle point was not reached in {MAX_NEWTON_STEPS} Newton steps (residual {:.3e})",
        here.size()
    ))
}

/// Exponential tilt of the separation-of-variables proposal, at the saddle
/// point of the log-weight.
///
/// ## Why a tilt at all
///
/// The Genz estimator draws `z_i` from the standard normal truncated to its
/// conditional interval and weights the node by that interval's mass. When the
/// constraint normals are CORRELATED, the interval depends strongly on the
/// directions drawn before it, so the product of masses swings from node to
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
/// `P_i` the mass of direction `i`'s conditional interval under the tilted
/// law. Botev's minimax tilt (JRSS-B 2017) is the `μ` that minimizes the
/// maximum of `ψ` over `z`: the saddle point, where with `ρ_i` the interval's
/// truncated mean
///
/// ```text
/// (A)   z_i  =  μ_i + ρ_i                        for every i,
/// (B)   μ_k  =  Σ_{i>k} ∂ ln P_i / ∂z_k           for every k.
/// ```
///
/// (A) places each direction at the conditional mean its own tilted law would
/// give; (B) sets each tilt to cancel, to first order, the movement that
/// direction induces in every LATER wall — the correlation-driven fluctuation
/// that destroys the effective sample size.
///
/// ## How it is solved
///
/// `ψ` is concave in `z` (a log-concave mass composed with a convex lower and a concave upper
/// end) and convex in `μ`, so the saddle point is unique and the stationarity system has a
/// nonsingular Jacobian. It is solved by Newton's method with the analytic Jacobian and a
/// backtracking line search on the residual, with every end a [`SmoothWall`]. Alternating (A)
/// and (B) as sweeps does not work: alternating a maximization with a minimization is not a
/// contraction near a saddle, and it diverges on the #979 face.
///
/// A zero tilt when the solve fails, whose status names why, so the certificate can report which
/// proposal actually ran.
fn saddle_point_tilt(face: &OrderedFace) -> (Array1<f64>, TiltStatus) {
    let q = face.directions();
    let level = Array1::<f64>::zeros(q);
    let mut point = ndarray::concatenate![Axis(0), face.start.view(), level.view()];
    let mut status = None;
    let mut taken = 0;
    for temperature in TILT_TEMPERATURES {
        match saddle_point(face, point.clone(), temperature) {
            Ok((root, steps, residual)) => {
                point = root;
                taken += steps;
                status = Some(TiltStatus::Converged { iterations: taken, residual });
            }
            Err(reason) => {
                // The solution at the temperature before is a tilt too.
                let status = status.unwrap_or(TiltStatus::Untilted { reason });
                return (point.slice(s![q..]).to_owned(), status);
            }
        }
    }
    let status = status.expect("a temperature to solve at");
    (point.slice(s![q..]).to_owned(), status)
}

/// The cubature rule for one constraint face: the integration order, the tilt and
/// the sequences, built once and evaluated on any node range.
///
/// Nodes come from a Halton sequence. Each replicate permutes its digits in a way of its
/// own ([`PermutedDigits`]), so the replicates are distinct equidistributed point sets
/// whose spread measures the estimator's error. The whole rule is a function of the face
/// geometry alone and regenerates identically wherever it is evaluated.
///
/// The certificate reads the worst entry of a covariance, so the sequence is chosen by its worst
/// pair of coordinates. A lattice on the fractional parts of `√p` always has pairs whose
/// generators nearly add up to an integer, and these stay correlated for as many nodes as the
/// rest is small. Among 96 coordinates the mean product of the worst pair was off by 11 to 30
/// times the error of independent draws, between 512 and 32,768 nodes. With permuted digits it is
/// off by no more than those draws are, and with 3 or 12 coordinates by less than on the lattice.
pub(super) struct OrthantRule {
    nodes: TiltedFace,
    /// A prime for each of the `q + tangent_dimension` coordinates of a node.
    bases: Vec<usize>,
    replicates: usize,
}

/// The truncated Gaussian, ordered and tilted for the separation of variables.
struct TiltedFace {
    face: OrderedFace,
    /// The tilt of each direction, zero for the untilted rule.
    tilt: Array1<f64>,
    tilt_status: TiltStatus,
}

impl TiltedFace {
    /// The log weights and the points of `nodes` nodes, for which `coordinates` writes out one
    /// coordinate of the sequence.
    fn nodes(
        &self,
        nodes: usize,
        coordinates: impl Fn(usize, &mut [f64]),
    ) -> Result<(Vec<f64>, Array2<f64>), String> {
        let face = &self.face;
        let q = face.directions();
        let mut log_weight = vec![0.0f64; nodes];
        let mut mass = vec![1.0f64; nodes];
        let mut z = Array2::<f64>::zeros((q, nodes));
        // `offset + rows·z` over the directions drawn so far.
        let mut value = Array2::from_shape_fn((face.offset.len(), nodes), |(row, _)| face.offset[row]);
        let mut low = vec![0.0f64; nodes];
        let mut high = vec![0.0f64; nodes];
        let mut shares = vec![0.0f64; nodes];
        for start in (0..q).step_by(PANEL_COORDINATES) {
            let end = (start + PANEL_COORDINATES).min(q);
            let panel = face.walls(start).start..face.ends[end - 1];
            if start > 0 {
                general_mat_mul(
                    1.0,
                    &face.rows.slice(s![panel.clone(), ..start]),
                    &z.slice(s![..start, ..]),
                    1.0,
                    &mut value.slice_mut(s![panel, ..]),
                );
            }
            for i in start..end {
                let tilt = self.tilt[i];
                low.fill(f64::NEG_INFINITY);
                high.fill(f64::INFINITY);
                for row in face.walls(i) {
                    let mut value = value.row_mut(row);
                    for k in start..i {
                        value.scaled_add(face.rows[[row, k]], &z.row(k));
                    }
                    // The draw runs in the TILTED coordinate `z_i − μ_i`: the conditional
                    // interval shifts down by `μ_i` and nothing else changes.
                    let step = face.rows[[row, i]];
                    if step > 0.0 {
                        for (low, value) in low.iter_mut().zip(&value) {
                            *low = low.max(-value / step - tilt);
                        }
                    } else if step < 0.0 {
                        for (high, value) in high.iter_mut().zip(&value) {
                            *high = high.min(-value / step - tilt);
                        }
                    }
                }
                coordinates(i, &mut shares);
                let mut z = z.row_mut(i);
                for node in 0..nodes {
                    if log_weight[node] == f64::NEG_INFINITY {
                        continue;
                    }
                    let Some(draw) = draw_interval(low[node], high[node], shares[node])
                        .map_err(|error| format!("orthant cubature direction {i}: {error}"))?
                    else {
                        log_weight[node] = f64::NEG_INFINITY;
                        continue;
                    };
                    let place = draw.value + tilt;
                    z[node] = place;
                    // Likelihood ratio of the standard normal to the tilted one:
                    // `φ(z)/φ(z − μ) = exp(μ²/2 − μz)`.
                    log_weight[node] += draw.log_mass + tilt * (0.5 * tilt - place);
                    mass[node] *= draw.mass;
                    if mass[node] < MASS_FOLD {
                        log_weight[node] += mass[node].ln();
                        mass[node] = 1.0;
                    }
                }
                for row in face.walls(i) {
                    value.row_mut(row).scaled_add(face.rows[[row, i]], &z);
                }
            }
        }
        for (log_weight, mass) in log_weight.iter_mut().zip(&mass) {
            *log_weight += mass.ln();
        }
        Ok((log_weight, value.select(Axis(0), &face.coordinate)))
    }

    /// What governs this integrand's difficulty: the efficiency of the proposal,
    /// which tilt ran, how deep the walls sit and how correlated the normals are.
    fn difficulty(&self, covariance: &Array2<f64>, efficiency: f64) -> String {
        let q = self.face.coordinate.len();
        let mean = self.face.offset.select(Axis(0), &self.face.coordinate);
        let depth: Vec<f64> = (0..q).map(|k| -mean[k] / covariance[[k, k]].sqrt()).collect();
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
        log::trace!(
            "[orthant-face] q={q} mean={:?} covariance={:?}",
            mean.to_vec(),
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
        walls: &LinearInequalityConstraints,
        covariance: &Array2<f64>,
    ) -> Result<Self, String> {
        Self::with_tangent(mean, walls, covariance, 0, ORTHANT_MOMENT_REPLICATES)
    }

    /// The rule with independent standard normals beside the truncated coordinates.
    pub(super) fn with_tangent(
        mean: &Array1<f64>,
        walls: &LinearInequalityConstraints,
        covariance: &Array2<f64>,
        tangent_dimension: usize,
        replicates: usize,
    ) -> Result<Self, String> {
        let q = mean.len();
        if covariance.dim() != (q, q) || walls.a.dim() != (walls.b.len(), q) {
            return Err(format!(
                "orthant rule geometry mismatch: centre={q}, covariance={:?}, walls={:?} with {} \
                 bounds",
                covariance.dim(),
                walls.a.dim(),
                walls.b.len()
            ));
        }
        let face = ordered_face(mean, walls, covariance)?;
        let (tilt, tilt_status) = saddle_point_tilt(&face);
        if let TiltStatus::Untilted { reason } = &tilt_status {
            log::trace!("[orthant-cubature] q={q} runs untilted: {reason}");
        }
        let dimension = q + tangent_dimension;
        Ok(Self {
            nodes: TiltedFace { face, tilt, tilt_status },
            bases: (2..).filter(|&number| is_prime(number)).take(dimension).collect(),
            replicates,
        })
    }

    pub(super) fn replicates(&self) -> usize {
        self.replicates
    }

    pub(super) fn dimension(&self) -> usize {
        self.nodes.face.coordinate.len()
    }

    /// Make nodes `first..last` of replicate `replicate` and hand them over in blocks.
    pub(super) fn for_each_block(
        &self,
        replicate: usize,
        first: usize,
        last: usize,
        mut visit: impl FnMut(NodeBlock) -> Result<(), String>,
    ) -> Result<(), String> {
        if replicate >= self.replicates {
            return Err(format!(
                "the orthant rule has {} replicates; replicate {replicate} does not exist",
                self.replicates
            ));
        }
        let seed = splitmix64_hash(replicate as u64);
        let sequence: Vec<PermutedDigits> = (0u64..)
            .zip(&self.bases)
            .map(|(dimension, &base)| {
                PermutedDigits::new(base, splitmix64_hash(seed.wrapping_add(dimension)), last)
            })
            .collect();
        for start in (first..last).step_by(BLOCK_NODES) {
            visit(self.block(&sequence, start, (last - start).min(BLOCK_NODES))?)?;
        }
        Ok(())
    }

    fn block(
        &self,
        sequence: &[PermutedDigits],
        first: usize,
        nodes: usize,
    ) -> Result<NodeBlock, String> {
        let (normals, free) = sequence.split_at(self.dimension());
        let (log_weight, point) =
            self.nodes.nodes(nodes, |i, shares| normals[i].write(first, shares))?;
        let mut tangent = Vec::with_capacity(free.len() * nodes);
        let mut shares = vec![0.0; nodes];
        for digits in free {
            digits.write(first, &mut shares);
            tangent.extend(shares.iter().map(|&share| {
                let [below, above] = both_shares(share);
                standard_normal_quantile_from_tails(below, above)
            }));
        }
        let tangent = Array2::from_shape_vec((free.len(), nodes), tangent)
            .map_err(|error| error.to_string())?;
        Ok(NodeBlock { log_weight, point, tangent })
    }

    /// Rows of `walls`, each in its own standard deviations, that between them exclude every node
    /// outside `walls` on the first `replicates` replicates. None when those nodes move no moment by
    /// more than [`ORTHANT_MOMENT_RELATIVE_TOLERANCE`].
    fn missing_walls(
        &self,
        walls: &StandardizedWalls<'_>,
        covariance: &Array2<f64>,
        replicates: usize,
    ) -> Result<Vec<usize>, String> {
        let q = self.dimension();
        let parts = (0..replicates)
            .into_par_iter()
            .map(|replicate| -> Result<_, String> {
                let (mut all, mut inside) = (OrthantAccumulator::new(q), OrthantAccumulator::new(q));
                let mut outside: Vec<(f64, usize, Array1<f64>)> = Vec::new();
                self.for_each_block(replicate, 0, ORTHANT_MOMENT_INITIAL_POINTS, |mut block| {
                    all.fold(&block);
                    let (furthest, places) = walls.furthest(block.point.view());
                    for (node, (&beyond, &row)) in furthest.iter().zip(&places).enumerate() {
                        let log_weight = block.log_weight[node];
                        if beyond > 0.0 && log_weight > f64::NEG_INFINITY {
                            outside.push((log_weight, row, block.point.column(node).to_owned()));
                            block.log_weight[node] = f64::NEG_INFINITY;
                        }
                    }
                    inside.fold(&block);
                    Ok(())
                })?;
                Ok((all, inside, outside))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let (mut all, mut inside) = (OrthantAccumulator::new(q), OrthantAccumulator::new(q));
        let mut outside = Vec::new();
        for (part, part_inside, part_outside) in parts {
            all.absorb(&part);
            inside.absorb(&part_inside);
            outside.extend(part_outside);
        }
        if outside.is_empty() {
            return Ok(Vec::new());
        }
        let deviations = covariance.diag().mapv(f64::sqrt).to_vec();
        if let Ok(kept) = inside.moments() {
            // The standard error of two estimates is half their difference.
            let moved = 2.0 * replicate_error(&[all.moments()?, kept], &deviations);
            if moved <= ORTHANT_MOMENT_RELATIVE_TOLERANCE {
                return Ok(Vec::new());
            }
        }
        outside.sort_by(|left, right| right.0.total_cmp(&left.0));
        let asked = &walls.candidates.walls;
        let mut missing = Vec::new();
        while !outside.is_empty() {
            let (_, row, _) = outside.remove(0);
            // A node on a wall may be outside by one product and inside by the other.
            if !missing.contains(&row) {
                missing.push(row);
            }
            outside.retain(|(_, _, point)| asked.a.row(row).dot(point) >= asked.b[row]);
        }
        Ok(missing)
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
        let difficulty = self.nodes.difficulty(covariance, efficiency);
        format!(
            "the moments of a {}-dimensional constraint face did not reach the certified \
             accuracy: the replicate standard error {error:.3e} still exceeds \
             {ORTHANT_MOMENT_RELATIVE_TOLERANCE:.1e} at {nodes} \
             cubature nodes over {} replicates{difficulty}",
            self.dimension(),
            self.replicates()
        )
    }
}

/// One coordinate of a Halton sequence with permuted digits.
///
/// Digit `d` in place `k` of a node's index, written in the base `p`, adds `π_k(d)·p^{−k−1}`. The
/// permutations `π_k` are drawn from a seed, uniformly and one for each place, so the coordinate is
/// uniform on `[0, 1)` at every node. Any `p^k` consecutive nodes still have one in each of `p^k`
/// equal parts of it, as in the sequence itself (Owen, A randomized Halton algorithm in R, 2017).
struct PermutedDigits {
    base: usize,
    /// What a digit adds, for every place and each digit an index has there.
    places: Vec<Vec<f64>>,
    /// What the places add in which every index has a zero.
    rest: f64,
}

impl PermutedDigits {
    /// The coordinate at the nodes before `nodes`. A longer sequence begins with the same values.
    fn new(base: usize, seed: u64, nodes: usize) -> Self {
        let (mut places, mut rest) = (Vec::new(), 0.0);
        let (mut unit, mut period) = (1.0 / base as f64, 1_usize);
        for place in 0_u64.. {
            if unit < f64::EPSILON / 2.0 {
                break;
            }
            let seed = splitmix64_hash(seed.wrapping_add(place));
            let below = |draw: usize, count: usize| {
                let bits = splitmix64_hash(seed.wrapping_add(draw as u64));
                ((u128::from(bits) * count as u128) >> 64) as usize
            };
            let digits = nodes.div_ceil(period).min(base);
            if digits > 1 || place == 0 {
                let mut order: Vec<usize> = (0..base).collect();
                for digit in 0..digits {
                    order.swap(digit, digit + below(digit, base - digit));
                }
                places.push(order[..digits].iter().map(|&digit| digit as f64 * unit).collect());
            } else {
                rest += below(0, base) as f64 * unit;
            }
            unit /= base as f64;
            period = period.saturating_mul(base);
        }
        Self { base, places, rest }
    }

    /// Write the coordinate at the nodes from `first` on.
    fn write(&self, first: usize, values: &mut [f64]) {
        let (lowest, higher) = self.places.split_first().expect("the lowest place is always kept");
        let mut index = first;
        let mut values = values.iter_mut().peekable();
        // The higher digits stay as they are until the lowest one starts again.
        while values.peek().is_some() {
            let mut left = index / self.base;
            let mut above = self.rest;
            for place in higher {
                above += place[left % self.base];
                left /= self.base;
            }
            for (share, value) in lowest[index % self.base..].iter().zip(values.by_ref()) {
                *value = share + above;
            }
            index += self.base - index % self.base;
        }
    }
}

fn is_prime(value: usize) -> bool {
    if value < 2 {
        return false;
    }
    let mut divisor = 2;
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
