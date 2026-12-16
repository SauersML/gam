//! The quasi-Monte-Carlo rule of a constrained posterior: its nodes, its replicate
//! lattices, and the certificate that stops it.
//!
//! A node is a draw of the Gaussian moved to its nearest feasible point
//! ([`ProjectedFace`]), so all nodes weigh the same.
//!
//! The draws come from a tent-periodized Kronecker lattice. Replicate `r` is the same
//! lattice under a shift of its own, so the replicates are equidistributed point sets with
//! independent errors, and the spread of their estimates measures the error of a rule, its
//! bias included. The sequence is a prefix sequence: a consumer extends a replicate from
//! `N` to `2N` nodes by visiting `N..2N` alone. The rule is a function of the geometry and
//! regenerates identically wherever it is evaluated.

use super::MOMENT_RELATIVE_TOLERANCE;
use super::projected_face::{HeldRows, ProjectedFace};
use gam_linalg::utils::splitmix64_hash;
use gam_math::probability::standard_normal_quantile_from_tails;
use ndarray::linalg::general_mat_mul;
use ndarray::{Array1, Array2, ArrayView1, Axis};
use rayon::prelude::*;

/// Nodes per block. A pass over a replicate is a whole number of blocks, so the arithmetic
/// of a node does not depend on how the pass was split between threads.
const BLOCK_NODES: usize = 256;

/// Nodes per replicate of the first pass over the moments, a starting point.
const MOMENT_INITIAL_NODES: usize = 1 << 9;
const _: () = assert!(MOMENT_INITIAL_NODES % BLOCK_NODES == 0);

/// Replicates the certificate of the moments is read from. It is the largest standard error
/// over the `O(q²)` moments, so it reads the upper tail of a `χ` on one degree of freedom
/// less than this. On 7 degrees of freedom the largest of 7,380 entries reads 1.6 times the
/// largest true standard error, which costs 2.5 times the nodes, and on 31 it reads 1.3
/// times.
const MOMENT_REPLICATES: usize = 32;

/// Replicates of a rule with tangent coordinates, and the nodes each starts from. Fewer and
/// longer than those of the moments: a consumer keeps one accumulator per replicate for
/// every row it predicts.
const JOINT_REPLICATES: usize = 8;
const JOINT_INITIAL_NODES: usize = 1 << 11;

/// Nodes over all replicates past which a rule refuses to go on doubling.
const MAXIMUM_NODES: usize = 1 << 25;

/// Consecutive nodes of one replicate.
pub(super) struct NodeBlock {
    /// One row per coordinate of the correction and one column per node.
    pub(super) point: Array2<f64>,
    /// Independent standard normals beside them, one row per tangent coordinate.
    tangent: Array2<f64>,
}

/// The nodes of a constrained posterior, and standard normals for the part of the
/// coefficients that no constraint moves.
pub struct NodeRule {
    face: ProjectedFace,
    generator: Vec<f64>,
    shifts: Vec<Vec<f64>>,
    tangent_dimension: usize,
}

impl NodeRule {
    fn new(face: ProjectedFace, tangent_dimension: usize, replicates: usize) -> Self {
        let dimension = face.dimension() + tangent_dimension;
        Self {
            face,
            generator: kronecker_generator(dimension),
            shifts: (0..replicates)
                .map(|replicate| lattice_shift(replicate, dimension))
                .collect(),
            tangent_dimension,
        }
    }

    /// The rule the moments are taken with.
    pub(super) fn of_moments(face: ProjectedFace) -> Self {
        Self::new(face, 0, MOMENT_REPLICATES)
    }

    /// The rule for a functional of whole coefficient vectors.
    pub(super) fn joint(face: ProjectedFace, tangent_dimension: usize) -> Self {
        Self::new(face, tangent_dimension, JOINT_REPLICATES)
    }

    pub(super) fn face(&self) -> &ProjectedFace {
        &self.face
    }

    pub fn replicates(&self) -> usize {
        self.shifts.len()
    }

    /// Nodes per replicate for the first pass of a consumer that certifies its own
    /// functional.
    pub fn initial_points(&self) -> usize {
        JOINT_INITIAL_NODES
    }

    /// Nodes over all replicates past which such a consumer refuses.
    pub fn maximum_points(&self) -> usize {
        MAXIMUM_NODES
    }

    /// The relative accuracy the moments of the law are certified to, below which no
    /// functional of it is resolved.
    pub fn relative_tolerance(&self) -> f64 {
        MOMENT_RELATIVE_TOLERANCE
    }

    /// Visit the nodes `first..last` of one replicate: the coordinates `x` that the lift of
    /// the correction multiplies, and the tangent's standard normals. The first error
    /// `visit` returns ends the visit.
    pub fn visit_nodes(
        &self,
        replicate: usize,
        first: usize,
        last: usize,
        mut visit: impl FnMut(ArrayView1<'_, f64>, ArrayView1<'_, f64>) -> Result<(), String>,
    ) -> Result<(), String> {
        self.for_each_block(replicate, first, last, |block| {
            block
                .point
                .columns()
                .into_iter()
                .zip(block.tangent.columns())
                .try_for_each(|(point, tangent)| visit(point, tangent))
        })
    }

    /// Make the nodes `first..last` of one replicate and hand them over in blocks.
    pub(super) fn for_each_block(
        &self,
        replicate: usize,
        first: usize,
        last: usize,
        mut visit: impl FnMut(NodeBlock) -> Result<(), String>,
    ) -> Result<(), String> {
        let shift = self.shifts.get(replicate).ok_or_else(|| {
            format!("the rule has {} replicates and not number {replicate}", self.replicates())
        })?;
        for start in (first..last).step_by(BLOCK_NODES) {
            visit(self.block(shift, start, (last - start).min(BLOCK_NODES))?)?;
        }
        Ok(())
    }

    fn block(&self, shift: &[f64], first: usize, nodes: usize) -> Result<NodeBlock, String> {
        let q = self.face.dimension();
        // The tent fold preserves the uniform measure, so `Φ⁻¹` of a folded coordinate is
        // standard normal.
        let normal = |dimension: usize, node: usize| {
            let (below, above) = folded_lattice_coordinate(
                (first + node) as f64 + 0.5,
                self.generator[dimension],
                shift[dimension],
            );
            standard_normal_quantile_from_tails(below.max(f64::EPSILON), above.max(f64::EPSILON))
        };
        let mut point = Array2::<f64>::zeros((self.face.readings(), nodes));
        let mut held = HeldRows::default();
        for (node, values) in point.columns_mut().into_iter().enumerate() {
            self.face.node((0..q).map(|i| normal(i, node)).collect(), &mut held, values)?;
        }
        let tangent = Array2::from_shape_fn((self.tangent_dimension, nodes), |(slot, node)| {
            normal(q + slot, node)
        });
        Ok(NodeBlock { point, tangent })
    }
}

/// The mean and the covariance of the nodes' coordinates.
pub(super) struct CertifiedMoments {
    pub(super) mean: Array1<f64>,
    pub(super) covariance: Array2<f64>,
    /// Nodes each replicate was run to.
    pub(super) nodes_per_replicate: usize,
}

/// Run every replicate of `rule` until the standard error of each moment, in standard
/// deviations of the Gaussian, is within [`MOMENT_RELATIVE_TOLERANCE`].
///
/// The replicates run in parallel and each is summed in order, so the result does not depend
/// on the number of threads.
pub(super) fn certified_moments(rule: &NodeRule) -> Result<CertifiedMoments, String> {
    let scale = rule.face.scales();
    let mut replicates = vec![MomentSums::new(scale.len()); rule.replicates()];
    let mut evaluated = 0usize;
    let mut target = MOMENT_INITIAL_NODES;
    loop {
        replicates.par_iter_mut().enumerate().try_for_each(|(replicate, sums)| {
            rule.for_each_block(replicate, evaluated, target, |block| {
                sums.fold(&block.point);
                Ok(())
            })
        })?;
        evaluated = target;
        let nodes = evaluated * rule.replicates();
        let per_replicate: Vec<_> = replicates.iter().map(MomentSums::moments).collect();
        let error = replicate_error(&per_replicate, &scale);
        if error <= MOMENT_RELATIVE_TOLERANCE {
            let mut pooled = MomentSums::new(scale.len());
            replicates.iter().for_each(|sums| pooled.absorb(sums));
            let (mean, covariance) = pooled.moments();
            return Ok(CertifiedMoments { mean, covariance, nodes_per_replicate: evaluated });
        }
        if !(error.is_finite() && nodes < MAXIMUM_NODES) {
            return Err(format!(
                "the moments of a constrained posterior under {} constraints in {} directions \
                 did not reach their accuracy: the standard error {error:.3e} still exceeds \
                 {MOMENT_RELATIVE_TOLERANCE:.1e} at {nodes} nodes",
                rule.face.constraints(),
                rule.face.dimension(),
            ));
        }
        // The error falls no slower than `N^{−1/2}`.
        let growth = (error / MOMENT_RELATIVE_TOLERANCE).powi(2).min(2.0);
        target = ((evaluated as f64 * growth) as usize / BLOCK_NODES + 1) * BLOCK_NODES;
        target = target.min(2 * evaluated);
    }
}

/// The largest standard error of the replicates' mean over all moments, `scale` being the
/// standard deviations of the coordinates before the move.
fn replicate_error(per_replicate: &[(Array1<f64>, Array2<f64>)], scale: &[f64]) -> f64 {
    let count = per_replicate.len() as f64;
    let standard_error = |entry: &dyn Fn(&(Array1<f64>, Array2<f64>)) -> f64| {
        let mean = per_replicate.iter().map(entry).sum::<f64>() / count;
        let squares: f64 = per_replicate.iter().map(|one| (entry(one) - mean).powi(2)).sum();
        (squares / (count * (count - 1.0))).sqrt()
    };
    let mut worst = 0.0f64;
    for i in 0..scale.len() {
        worst = worst.max(standard_error(&|(mean, _)| mean[i]) / scale[i]);
        for j in 0..=i {
            let error = standard_error(&|(_, covariance)| covariance[[i, j]]);
            worst = worst.max(error / (scale[i] * scale[j]));
        }
    }
    worst
}

/// Sums over the nodes of one replicate.
#[derive(Clone)]
struct MomentSums {
    nodes: f64,
    first: Array1<f64>,
    second: Array2<f64>,
}

impl MomentSums {
    fn new(dimension: usize) -> Self {
        Self {
            nodes: 0.0,
            first: Array1::zeros(dimension),
            second: Array2::zeros((dimension, dimension)),
        }
    }

    fn fold(&mut self, point: &Array2<f64>) {
        self.nodes += point.ncols() as f64;
        self.first += &point.sum_axis(Axis(1));
        general_mat_mul(1.0, point, &point.t(), 1.0, &mut self.second);
    }

    fn absorb(&mut self, part: &Self) {
        self.nodes += part.nodes;
        self.first += &part.first;
        self.second += &part.second;
    }

    fn moments(&self) -> (Array1<f64>, Array2<f64>) {
        let mean = &self.first / self.nodes;
        let covariance = Array2::from_shape_fn(self.second.dim(), |(i, j)| {
            self.second[[i.max(j), i.min(j)]] / self.nodes - mean[i] * mean[j]
        });
        (mean, covariance)
    }
}

/// One coordinate of the shifted Kronecker lattice as `(folded, 1 − folded)`, the second
/// formed without a subtraction. The fold `x ↦ 1 − |2x − 1|` preserves the uniform measure
/// and makes the integrand periodic, which the lattice needs for its rate.
fn folded_lattice_coordinate(offset: f64, generator: f64, shift: f64) -> (f64, f64) {
    let raw = offset * generator + shift;
    let fractional = raw - raw.floor();
    let upper_side = (2.0 * fractional - 1.0).abs();
    (1.0 - upper_side, upper_side)
}

/// The Kronecker (Richtmyer) generator `α_i = frac(√p_i)` over the primes.
fn kronecker_generator(dimension: usize) -> Vec<f64> {
    (2u64..)
        .filter(|&candidate| {
            (2..).take_while(|divisor| divisor * divisor <= candidate).all(|d| candidate % d != 0)
        })
        .map(|prime| (prime as f64).sqrt().fract())
        .take(dimension)
        .collect()
}

/// The shift of one replicate: a fixed hash of the replicate and the dimension, uniform on
/// `[0, 1)` (Cranley and Patterson).
fn lattice_shift(replicate: usize, dimension: usize) -> Vec<f64> {
    let base = splitmix64_hash(replicate as u64);
    (0..dimension as u64)
        .map(|index| {
            let bits = splitmix64_hash(base.wrapping_add(index));
            (bits >> 11) as f64 / (1u64 << f64::MANTISSA_DIGITS) as f64
        })
        .collect()
}
