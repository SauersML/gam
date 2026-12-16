//! Every scalar projection `cᵀβ` of an inequality-constrained Gaussian posterior,
//! prepared once and read for many contrasts.
//!
//! # The law of one projection
//!
//! With the lift `L` and the moved coordinates `x` of the parent module
//!
//! ```text
//! cᵀβ = cᵀc₀ + (Lᵀc)ᵀx + cᵀr,
//! ```
//!
//! `c₀` being the centre of the Gaussian and `cᵀr` an independent scalar normal. An
//! interval comes from the quantiles of that convolution, not from
//! `posterior_mean ± z·posterior_sd`.
//!
//! # How many contrasts share one pass
//!
//! Only `c` varies between the rows of a prediction. The nodes of `x` are a property of the
//! fit, but holding them takes `nodes × q` numbers, which is gigabytes under a hundred
//! constraints. So nothing is held: the rule makes its nodes again, every contrast of a
//! group projects each block as it is made, and what is kept per contrast is the
//! [`NodeHistogram`] of `(Lᵀc)ᵀx`. Peak storage is [`ROWS_PER_GROUP`]`·`[`BINS`] numbers,
//! independent of the node count and of the number of prediction rows.

use super::node_rule::NodeRule;
use super::{
    ConstrainedPosteriorCorrection, ConstrainedPosteriorGeometry, MOMENT_RELATIVE_TOLERANCE,
};
use gam_linalg::roundoff::accumulation_growth;
use gam_math::probability::{normal_cdf_and_pdf, standard_normal_quantile};
use ndarray::{Array1, Array2, ArrayView2, Axis};
use rayon::prelude::*;

/// Contrasts that share one pass over the nodes.
pub(super) const ROWS_PER_GROUP: usize = 256;

/// Bins of a [`NodeHistogram`]. Over its `2·HISTOGRAM_REACH` standard deviations
/// a bin is `0.016 sd` wide. The histogram's CDF is the nodes' own at every bin
/// edge and linear between edges, so inside the law's support it is off by at most
/// `h²/8·max|f′|`, under `1e-5` for a normal density, a hundredth of what the moments are
/// certified to. A bound holds mass, so the two outermost occupied bins end at the
/// outermost nodes.
const BINS: usize = 2048;

/// Below this fraction of the residual standard deviation a bin convolves as a
/// point mass at its middle: that is off by `(w/sd)²/24`, while the difference of
/// two edge integrals loses `ε·sd/w`.
const POINT_BIN: f64 = 1e-3;

/// Half-width of a [`NodeHistogram`] in the standard deviations of
/// [`ProjectedFace::deviation`](super::projected_face::ProjectedFace::deviation), which bound
/// the tails of the law. No node lies outside; one that did would be counted in an end bin.
const HISTOGRAM_REACH: f64 = 16.0;

/// Every scalar projection of one constrained posterior (see the module doc).
pub struct ConstrainedProjectionLaw<'a> {
    ambient_covariance: &'a Array2<f64>,
    unconstrained_center: &'a Array1<f64>,
    moves: Option<Moves<'a>>,
}

/// What the constraints near the law do to its draws.
struct Moves<'a> {
    correction: &'a ConstrainedPosteriorCorrection,
    /// `D`, as the parent module writes it.
    drawn: Array2<f64>,
    rule: NodeRule,
    /// The wider Gaussian's largest step in the metric.
    width: f64,
}

/// What is kept of the nodes' values of one projection, each relative to its mean.
pub(super) trait NodeSums: Clone + Send + Sync {
    /// Nothing yet of a projection whose values have the standard deviation `spread`, inside
    /// tails no wider than those of a normal with the standard deviation `bound`.
    fn empty(spread: f64, bound: f64) -> Self;
    fn push(&mut self, value: f64);
    fn absorb(&mut self, part: &Self);
}

/// The law of one projection.
pub(super) enum ProjectedLaw<S> {
    /// `N(mean, sd²)`; `sd = 0` is a point mass.
    Normal { mean: f64, sd: f64 },
    /// The nodes' values convolved with an independent `N(0, residual_sd²)`. A value within
    /// a bin of an end of their range is that end, where the law puts mass on its bounds.
    Nodes { sums: S, residual_sd: f64, mean: f64, variance: f64 },
}

impl<'a> ConstrainedProjectionLaw<'a> {
    /// The law whose Gaussian has the covariance `ambient_covariance`. The affine shift
    /// of a saved coefficient gauge is not part of it, so callers add that shift to both
    /// endpoints.
    pub fn new(
        ambient_covariance: &'a Array2<f64>,
        geometry: &'a ConstrainedPosteriorGeometry,
    ) -> Result<Self, String> {
        let p = ambient_covariance.nrows();
        if ambient_covariance.ncols() != p {
            return Err(format!(
                "constrained projection needs a square ambient covariance, got {:?}",
                ambient_covariance.dim()
            ));
        }
        geometry.validate_for_dimension(p)?;
        if ambient_covariance.iter().any(|value| !value.is_finite()) {
            return Err(
                "constrained projection received a non-finite covariance".to_string(),
            );
        }
        let moves = match geometry.correction()? {
            None => None,
            Some(correction) => {
                let face = geometry.face(correction)?;
                Some(Moves {
                    correction,
                    drawn: correction.drawn(),
                    width: face.widening()?,
                    rule: NodeRule::new(face),
                })
            }
        };
        let unconstrained_center = geometry.unconstrained_center()?;
        Ok(Self { ambient_covariance, unconstrained_center, moves })
    }

    /// Equal-tailed intervals for the projections `contrasts.row(r)ᵀβ`, one per
    /// row, at `level`.
    pub fn equal_tailed_intervals(
        &self,
        contrasts: ArrayView2<'_, f64>,
        level: f64,
    ) -> Result<Vec<(f64, f64)>, String> {
        if !(level.is_finite() && level > 0.0 && level < 1.0) {
            return Err(format!(
                "constrained projection interval level must lie in (0, 1), got {level}"
            ));
        }
        let alpha = 0.5 * (1.0 - level);
        let z = standard_normal_quantile(1.0 - alpha)
            .map_err(|error| format!("constrained projection normal quantile: {error}"))?;
        let mut intervals = Vec::with_capacity(contrasts.nrows());
        for group in contrasts.axis_chunks_iter(Axis(0), ROWS_PER_GROUP) {
            let settled = self
                .project::<NodeHistogram>(group)?
                .par_iter()
                .map(|law| law.equal_tailed_interval(alpha, z))
                .collect::<Result<Vec<_>, String>>()?;
            intervals.extend(settled);
        }
        Ok(intervals)
    }

    /// The law of each row of `contrasts`.
    pub(super) fn project<S: NodeSums>(
        &self,
        contrasts: ArrayView2<'_, f64>,
    ) -> Result<Vec<ProjectedLaw<S>>, String> {
        let p = self.ambient_covariance.nrows();
        if contrasts.ncols() != p {
            return Err(format!(
                "constrained projection needs contrasts of length {p}, got {}",
                contrasts.ncols()
            ));
        }
        if contrasts.iter().any(|value| !value.is_finite()) {
            return Err("constrained projection received a non-finite contrast".to_string());
        }
        let means = contrasts.dot(self.unconstrained_center);
        let removable = match &self.moves {
            None => Array1::zeros(contrasts.nrows()),
            Some(moves) => row_squares(&contrasts.dot(&moves.drawn)),
        };
        let untouched = self.untouched_variances(contrasts, &removable)?;
        let Some(moves) = &self.moves else {
            return Ok(means
                .iter()
                .zip(untouched)
                .map(|(&mean, variance)| ProjectedLaw::Normal { mean, sd: variance.sqrt() })
                .collect());
        };
        let loads = contrasts.dot(&moves.correction.lift);
        let shifts = contrasts.dot(&moves.correction.shift);
        let variances = row_squares(&contrasts.dot(&moves.correction.moved));
        let laws = moves
            .sums(&loads, &shifts, &variances)?
            .into_iter()
            .enumerate()
            .map(|(row, sums)| ProjectedLaw::Nodes {
                sums,
                residual_sd: untouched[row].sqrt(),
                mean: means[row] + shifts[row],
                variance: variances[row] + untouched[row],
            })
            .collect();
        Ok(laws)
    }

    /// `Var(cᵀr)` of each contrast, `removable` being the variance of the rest: zero where it
    /// is below what the subtraction resolves.
    ///
    /// Both variances are sums of rounded products, within `γ` of the same sums of absolute
    /// values. Those are at most `(Σ_i |c_i|·sd_i)²`, since `|Σ_ij| ≤ sd_i·sd_j` and
    /// `DDᵀ ≤ Σ`. So a contrast that the moves carry entirely has a difference within that
    /// floor on either side of zero (#3229). The lift itself is known to
    /// [`MOMENT_RELATIVE_TOLERANCE`] where constraints nearly depend on each other.
    fn untouched_variances(
        &self,
        contrasts: ArrayView2<'_, f64>,
        removable: &Array1<f64>,
    ) -> Result<Vec<f64>, String> {
        let sds = self.ambient_covariance.diag().mapv(|variance| variance.max(0.0).sqrt());
        let reach = contrasts.mapv(f64::abs).dot(&sds).mapv(|reach| reach * reach);
        let rounding = 2.0 * accumulation_growth(2 * contrasts.ncols());
        (&contrasts.dot(self.ambient_covariance) * &contrasts)
            .sum_axis(Axis(1))
            .iter()
            .zip(removable)
            .zip(reach)
            .map(|((ambient, removable), reach)| {
                let residual = ambient - removable;
                if residual >= -MOMENT_RELATIVE_TOLERANCE * reach && residual.is_finite() {
                    Ok(if residual <= rounding * reach { 0.0 } else { residual })
                } else {
                    Err(format!(
                        "constrained projection has a residual variance {residual:.6e} from the \
                         ambient {ambient:.6e}"
                    ))
                }
            })
            .collect()
    }
}

fn row_squares(rows: &Array2<f64>) -> Array1<f64> {
    (rows * rows).sum_axis(Axis(1))
}

impl Moves<'_> {
    /// What `S` keeps of `lᵀx − E[lᵀx]` over the nodes for every row `l` of `loads`. The means
    /// are in `shifts` and the variances in `variances`.
    ///
    /// The replicates run in parallel, each into sums of its own, and are absorbed in
    /// replicate order, so the result does not depend on the thread count. As many are alive
    /// at once as there are threads.
    fn sums<S: NodeSums>(
        &self,
        loads: &Array2<f64>,
        shifts: &Array1<f64>,
        variances: &Array1<f64>,
    ) -> Result<Vec<S>, String> {
        let nodes = self.correction.nodes_per_replicate;
        let empty: Vec<S> = loads
            .outer_iter()
            .zip(variances)
            .map(|(load, variance)| {
                S::empty(variance.sqrt(), self.rule.face().deviation(load, self.width))
            })
            .collect();
        let mut total = empty.clone();
        let replicates: Vec<usize> = (0..self.rule.replicates()).collect();
        for wave in replicates.chunks(rayon::current_num_threads()) {
            let parts = wave
                .par_iter()
                .map(|&replicate| {
                    let mut part = empty.clone();
                    self.rule.for_each_block(replicate, 0, nodes, |points| {
                        let values = loads.dot(points);
                        for ((sums, row), shift) in
                            part.iter_mut().zip(values.outer_iter()).zip(shifts)
                        {
                            row.iter().for_each(|value| sums.push(value - shift));
                        }
                    })?;
                    Ok(part)
                })
                .collect::<Result<Vec<_>, String>>()?;
            for part in parts {
                total.iter_mut().zip(&part).for_each(|(total, part)| total.absorb(part));
            }
        }
        Ok(total)
    }
}

/// The nodes' values of one projection, binned. They are relative to its mean, so a
/// projection the constraints hardly move keeps its resolution however large its mean is.
#[derive(Clone)]
struct NodeHistogram {
    /// Bin width; zero when the nodes share one value.
    width: f64,
    /// Nodes in each bin, and in all of them.
    counts: Vec<f64>,
    nodes: f64,
    /// Smallest and largest node.
    support: (f64, f64),
}

impl NodeSums for NodeHistogram {
    fn empty(_: f64, bound: f64) -> Self {
        Self {
            width: 2.0 * HISTOGRAM_REACH * bound / BINS as f64,
            counts: vec![0.0; BINS],
            nodes: 0.0,
            support: (f64::INFINITY, f64::NEG_INFINITY),
        }
    }

    #[inline]
    fn push(&mut self, value: f64) {
        // A float-to-integer cast saturates, so a node past either end is counted
        // in the end bin.
        let bin = (value / self.width + (BINS / 2) as f64) as usize;
        self.counts[bin.min(BINS - 1)] += 1.0;
        self.nodes += 1.0;
        self.support = (self.support.0.min(value), self.support.1.max(value));
    }

    fn absorb(&mut self, part: &Self) {
        for (count, added) in self.counts.iter_mut().zip(&part.counts) {
            *count += added;
        }
        self.nodes += part.nodes;
        self.support = (self.support.0.min(part.support.0), self.support.1.max(part.support.1));
    }
}

impl NodeHistogram {
    /// Left edge of bin `index`.
    fn edge(&self, index: usize) -> f64 {
        (index as f64 - (BINS / 2) as f64) * self.width
    }

    /// `(F(t), f(t))` of the histogram, uniform within each bin, convolved with
    /// `N(0, sd²)`, `point` being `t` away from the mean.
    ///
    /// The convolved CDF of a unit step is `Φ(d/sd)`, so a bin `[a, b]` contributes
    /// `(J(t − a) − J(t − b))/(b − a)` with
    /// `J(d) = ∫_{−∞}^d Φ(x/sd)dx = d·Φ(d/sd) + sd·φ(d/sd)`, which is `max(d, 0)`
    /// at `sd = 0`.
    fn convolved(&self, point: f64, sd: f64) -> (f64, f64) {
        let (mut cdf, mut density) = (0.0, 0.0);
        for (index, &count) in self.counts.iter().enumerate() {
            if count == 0.0 {
                continue;
            }
            let low = self.edge(index).max(self.support.0);
            let high = self.edge(index + 1).min(self.support.1);
            let (bin_cdf, bin_density) = if high - low > POINT_BIN * sd {
                let integral = |distance: f64| {
                    let (cdf, density) = normal_or_step(distance, sd);
                    (distance * cdf + sd * sd * density, cdf)
                };
                let (left, right) = (integral(point - low), integral(point - high));
                ((left.0 - right.0) / (high - low), (left.1 - right.1) / (high - low))
            } else {
                normal_or_step(point - (low + 0.5 * (high - low)), sd)
            };
            cdf += count * bin_cdf;
            density += count * bin_density;
        }
        (cdf / self.nodes, density / self.nodes)
    }
}

/// `(F(d), f(d))` of `N(0, sd²)`, the unit step without a density at `sd = 0`.
fn normal_or_step(distance: f64, sd: f64) -> (f64, f64) {
    if sd > 0.0 {
        let (cdf, density) = normal_cdf_and_pdf(distance / sd);
        (cdf, density / sd)
    } else {
        (if distance >= 0.0 { 1.0 } else { 0.0 }, 0.0)
    }
}

impl ProjectedLaw<NodeHistogram> {
    /// Both equal-tailed quantiles, `alpha` of the mass beyond each and `z` a standard
    /// normal's.
    fn equal_tailed_interval(&self, alpha: f64, z: f64) -> Result<(f64, f64), String> {
        match self {
            Self::Normal { mean, sd } => Ok((mean - z * sd, mean + z * sd)),
            Self::Nodes { sums: histogram, residual_sd, mean, variance } => {
                let sd = variance.max(0.0).sqrt();
                if sd == 0.0 {
                    return Ok((*mean, *mean));
                }
                // Without a residual the law lies between its outermost nodes.
                let (low, high) = if *residual_sd == 0.0 {
                    histogram.support
                } else {
                    (f64::NEG_INFINITY, f64::INFINITY)
                };
                let quantile = |probability: f64, start: f64| -> Result<f64, String> {
                    let mut quantile = NodeQuantile::new(probability, start, sd);
                    let value = loop {
                        if let Some(value) = quantile.value {
                            break value;
                        }
                        let (cdf, density) = histogram.convolved(quantile.point, *residual_sd);
                        quantile.advance(cdf, density)?;
                    };
                    Ok(mean
                        + if value < low + histogram.width {
                            low
                        } else if value > high - histogram.width {
                            high
                        } else {
                            value
                        })
                };
                Ok((quantile(alpha, -z * sd)?, quantile(1.0 - alpha, z * sd)?))
            }
        }
    }
}

/// Safeguarded Newton iteration for one quantile of [`ProjectedLaw::Nodes`].
///
/// The CDF is increasing, and one pass over the histogram returns it with its
/// derivative, so Newton from the moment-matched normal quantile converges
/// quadratically where the law has a density. Every pass also tightens a bracket
/// `[lower, upper]` around the root. A Newton step that leaves it, or that fails to halve
/// the step before it, is replaced by bisection, and an unbracketed side is approached by
/// doubling steps. The iteration stops at the resolution `√ε·sd`.
struct NodeQuantile {
    probability: f64,
    point: f64,
    lower: f64,
    upper: f64,
    previous_step: f64,
    expansion: f64,
    resolution: f64,
    value: Option<f64>,
}

impl NodeQuantile {
    fn new(probability: f64, start: f64, scale: f64) -> Self {
        Self {
            probability,
            point: start,
            lower: f64::NEG_INFINITY,
            upper: f64::INFINITY,
            previous_step: f64::INFINITY,
            expansion: scale,
            resolution: f64::EPSILON.sqrt() * scale,
            value: None,
        }
    }

    /// Fold the CDF and density at `self.point` into the bracket and
    /// choose the next point, or settle the quantile.
    fn advance(&mut self, cdf: f64, density: f64) -> Result<(), String> {
        let point = self.point;
        if cdf == self.probability {
            self.value = Some(point);
            return Ok(());
        }
        let below = cdf < self.probability;
        if below {
            self.lower = point;
        } else {
            self.upper = point;
        }
        if self.upper - self.lower <= self.resolution {
            self.value = Some(self.lower + 0.5 * (self.upper - self.lower));
            return Ok(());
        }
        let newton = point - (cdf - self.probability) / density;
        let newton = if density > 0.0 && newton.is_finite() {
            Some(newton)
        } else {
            None
        };
        let unbracketed = if below {
            self.upper == f64::INFINITY
        } else {
            self.lower == f64::NEG_INFINITY
        };
        let next = if unbracketed {
            match newton {
                Some(newton) if (newton - point).abs() < self.expansion => newton,
                _ => {
                    let direction = if below { 1.0 } else { -1.0 };
                    let next = point + direction * self.expansion;
                    self.expansion *= 2.0;
                    next
                }
            }
        } else {
            match newton {
                Some(newton)
                    if newton > self.lower
                        && newton < self.upper
                        && (newton - point).abs() <= 0.5 * self.previous_step =>
                {
                    newton
                }
                _ => self.lower + 0.5 * (self.upper - self.lower),
            }
        };
        if !next.is_finite() {
            return Err(format!(
                "a constrained projection could not bracket the probability {}",
                self.probability
            ));
        }
        let step = (next - point).abs();
        if step <= self.resolution || next == self.lower || next == self.upper {
            self.value = Some(next);
            return Ok(());
        }
        self.previous_step = step;
        self.point = next;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_problem::LinearInequalityConstraints;
    use ndarray::array;

    /// Three independent unit normals about `center`, the first two kept
    /// non-negative, read at each row of `contrasts`.
    fn intervals(center: Array1<f64>, contrasts: Array2<f64>, level: f64) -> Vec<(f64, f64)> {
        let covariance = Array2::<f64>::eye(3);
        let constraints = LinearInequalityConstraints::new(
            array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            array![0.0, 0.0],
        )
        .expect("two non-negativity rows");
        let normals = constraints.a.t().to_owned();
        let mode = array![center[0].max(0.0), center[1].max(0.0), center[2]];
        let geometry = ConstrainedPosteriorGeometry::new(constraints, mode, center, normals)
            .expect("the moments");
        ConstrainedProjectionLaw::new(&covariance, &geometry)
            .expect("projection law")
            .equal_tailed_intervals(contrasts.view(), level)
            .expect("intervals")
    }

    /// A term that is orthogonal to the constrained one up to rounding has a lift
    /// near `1e-16`, and its interval is the unconstrained normal's.
    #[test]
    fn a_projection_the_constraint_hardly_moves_keeps_its_normal_interval() {
        let z = standard_normal_quantile(0.975).expect("quantile");
        for lift in [1e-16, 1e-15, 1e-13, 1e-12, 1e-9, 1e-6] {
            let (lower, upper) =
                intervals(array![0.1, -0.2, 50.0], array![[lift, 0.0, 1.0]], 0.95)[0];
            assert!(
                (lower - (50.0 - z)).abs() < 1e-5 && (upper - (50.0 + z)).abs() < 1e-5,
                "lift {lift:e}: [{lower}, {upper}] against 50 -+ {z}"
            );
        }
    }

    /// Where a bound holds more of the draws than a tail does, it is that end of the
    /// interval. The other ends are the unconstrained normal's.
    #[test]
    fn the_interval_of_a_coordinate_on_its_wall_leaves_the_stated_tails() {
        for center in [0.0, -3.0] {
            for level in [0.95, 0.99, 0.999] {
                let (lower, upper) =
                    intervals(array![center, -0.2, 0.0], array![[1.0, 0.0, 0.0]], level)[0];
                let tail = 0.5 * (1.0 - level);
                for (end, wanted) in [(lower, tail), (upper, 1.0 - tail)] {
                    let below = normal_cdf_and_pdf(end - center).0;
                    let held = normal_cdf_and_pdf(-center).0;
                    assert!(
                        if held >= wanted { end.abs() < 1e-12 } else { (below - wanted).abs() < 2e-4 },
                        "centre {center}, level {level}: {end} leaves {below}, not {wanted}, below"
                    );
                }
            }
        }
    }
}
