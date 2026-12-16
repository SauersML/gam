//! Every scalar projection `cᵀβ` of an inequality-constrained Gaussian posterior,
//! or of an equally weighted mixture of them, prepared once and read for many
//! contrasts.
//!
//! # The law of one projection
//!
//! `Σ` is the pre-truncation covariance in the active coefficient frame. The
//! decomposition in the parent module makes the projection
//!
//! ```text
//! cᵀβ = cᵀβ_unc + cᵀt + (Gᵀc)ᵀ(u − E_untrunc[u]),
//! ```
//!
//! where `cᵀt` is an independent scalar Gaussian and `u` are the retained
//! constraint normals under the posterior's [`ConstraintLaw`]. An interval comes from the quantiles of that
//! convolution, not from `posterior_mean ± z·posterior_sd`. A mixture's CDF is
//! the mean of its components' CDFs, so its quantiles are settled on that mean.
//!
//! # How many contrasts share one cubature
//!
//! Only `c` varies between the rows of a prediction. The certified node set over
//! `u` is a property of the fit, but holding it takes `nodes × q` numbers, which
//! is gigabytes on a hundred-row face. So nothing is held: the rule regenerates
//! its nodes, every contrast of a group projects each block as it is made, and
//! what is kept per contrast is the [`NodeHistogram`] of `(Gᵀc)ᵀ(u − E_untrunc[u])`.
//! Peak storage is [`ROWS_PER_GROUP`]`·`[`BINS`] numbers per component,
//! independent of the node count and of the number of prediction rows.

use super::orthant_rule::{MomentAccuracy, OrthantRule, certified_orthant_moments};
use super::{
    ConstrainedPosteriorCorrection, ConstrainedPosteriorGeometry, ConstraintLaw, ProjectedFace,
    constraint_face_candidates, scalar_truncated_moments, scalar_truncated_quantile,
};
use gam_math::probability::{normal_cdf_and_pdf, normal_logsf, standard_normal_quantile};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rayon::prelude::*;
use std::sync::OnceLock;

/// Contrasts that share one pass over the nodes.
const ROWS_PER_GROUP: usize = 256;

/// Bins of a [`NodeHistogram`]. Over its `2·HISTOGRAM_REACH` standard deviations
/// a bin is `0.016 sd` wide. The histogram's CDF is the nodes' own at every bin
/// edge and linear between edges, so inside the law's support it is off by at most
/// `h²/8·max|f′|`, under `1e-5` for a log-concave law, a hundredth of what the
/// cubature certifies. The density jumps at a wall, so the two outermost occupied
/// bins end at the outermost nodes.
const BINS: usize = 2048;

/// Below this fraction of the residual standard deviation a bin convolves as a
/// point mass at its middle: that is off by `(w/sd)²/24`, while the difference of
/// two edge integrals loses `ε·sd/w`.
const POINT_BIN: f64 = 1e-3;

/// Half-width of a [`NodeHistogram`] in standard deviations of what it bins. A
/// log-concave law, which every projection of a truncated Gaussian is, keeps at
/// most `e^{1−16} < 4e-7` of its mass outside; it is counted in the end bins.
const HISTOGRAM_REACH: f64 = 16.0;

/// Every scalar projection of one truncated law or of an equally weighted
/// mixture of them (see the module doc).
pub struct ConstrainedProjectionLaw<'a> {
    components: Vec<TruncatedLaw<'a>>,
}

/// One inequality-constrained Gaussian, as its projections read it.
struct TruncatedLaw<'a> {
    ambient_covariance: &'a Array2<f64>,
    unconstrained_center: &'a Array1<f64>,
    /// `max_i |Σ_ii|`, the scale the ambient-variance floor is stated in.
    covariance_scale: f64,
    truncation: Option<ProjectionTruncation<'a>>,
}

/// The retained constraint-normal coordinates `u` of a constrained law.
struct ProjectionTruncation<'a> {
    geometry: &'a ConstrainedPosteriorGeometry,
    ambient_covariance: &'a Array2<f64>,
    correction: &'a ConstrainedPosteriorCorrection,
    normal_center: Array1<f64>,
    normal_covariance: Array2<f64>,
    upper_limits: Vec<f64>,
    /// Built on the first contrast that needs it.
    cubature: OnceLock<Result<ProjectionCubature, String>>,
}

/// The rule over `u`, with the node count it certifies at.
struct ProjectionCubature {
    rule: OrthantRule,
    nodes_per_replicate: usize,
    /// Certified covariance of `u`.
    covariance: Array2<f64>,
}

/// The law of one projection under one component.
enum ProjectedLaw {
    /// `N(mean, sd²)`; `sd = 0` is a point mass.
    Normal { mean: f64, sd: f64 },
    /// `ambient_mean + lift·(u − center)`, `u ~ TN(center, variance)` on
    /// `[0, upper]`: a projection carried entirely by the one retained normal.
    Scalar { ambient_mean: f64, lift: f64, center: f64, variance: f64, upper: f64 },
    /// The orthant nodes' conditional means convolved with an independent
    /// `N(0, residual_sd²)`. A value within `end_resolution` of an end of the nodes'
    /// range is that end, where the law puts mass on its bounds.
    Nodes {
        histogram: NodeHistogram,
        residual_sd: f64,
        mean: f64,
        variance: f64,
        end_resolution: f64,
    },
}

/// A projection that still has to be read off the nodes.
struct PendingProjection {
    row: usize,
    lift: Array1<f64>,
    residual_sd: f64,
    mean: f64,
    /// `Var((Gᵀc)ᵀu)`.
    node_variance: f64,
}

impl<'a> ConstrainedProjectionLaw<'a> {
    /// The law of one truncated posterior: `ambient_covariance` is `Σ`, and the
    /// affine shift of a saved coefficient gauge is not part of it, so callers
    /// add that deterministic shift to both endpoints.
    pub fn new(
        ambient_covariance: &'a Array2<f64>,
        geometry: &'a ConstrainedPosteriorGeometry,
    ) -> Result<Self, String> {
        Ok(Self { components: vec![TruncatedLaw::new(ambient_covariance, geometry)?] })
    }

    /// The equally weighted mixture of `laws`, at least one: the
    /// smoothing-corrected law of a constrained fit, one component per θ node.
    pub fn mixture(laws: Vec<Self>) -> Result<Self, String> {
        let components: Vec<_> = laws.into_iter().flat_map(|law| law.components).collect();
        if components.is_empty() {
            return Err("a mixture projection law needs at least one component".to_string());
        }
        Ok(Self { components })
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
            let projected = self
                .components
                .iter()
                .enumerate()
                .map(|(index, component)| {
                    component.project(group, MomentAccuracy::averaged(index, self.components.len()))
                })
                .collect::<Result<Vec<_>, String>>()?;
            let settled = (0..group.nrows())
                .into_par_iter()
                .map(|row| {
                    let laws: Vec<&ProjectedLaw> =
                        projected.iter().map(|component| &component[row]).collect();
                    equal_tailed_interval(&laws, alpha, z)
                })
                .collect::<Result<Vec<_>, String>>()?;
            intervals.extend(settled);
        }
        Ok(intervals)
    }
}

/// Both equal-tailed quantiles of the equally weighted mixture of `laws`. A
/// single law with a closed-form quantile reads it.
fn equal_tailed_interval(
    laws: &[&ProjectedLaw],
    alpha: f64,
    z: f64,
) -> Result<(f64, f64), String> {
    if let [ProjectedLaw::Normal { mean, sd }] = laws {
        return Ok((mean - z * sd, mean + z * sd));
    }
    if let [ProjectedLaw::Scalar { ambient_mean, lift, center, variance, upper }] = laws {
        let quantile = |probability: f64| -> Result<f64, String> {
            let probability = if *lift > 0.0 { probability } else { 1.0 - probability };
            let value = scalar_truncated_quantile(*center, *variance, *upper, probability)?;
            Ok(ambient_mean + lift * (value - center))
        };
        return Ok((quantile(alpha)?, quantile(1.0 - alpha)?));
    }
    let weight = 1.0 / laws.len() as f64;
    let mut mean = 0.0;
    let mut second = 0.0;
    let mut support = (f64::INFINITY, f64::NEG_INFINITY);
    let mut resolution = 0.0f64;
    for law in laws {
        let (law_mean, variance) = law.mean_and_variance()?;
        mean += weight * law_mean;
        second += weight * (variance + law_mean * law_mean);
        let (low, high) = law.support();
        if let ProjectedLaw::Nodes { end_resolution, .. } = law {
            resolution = resolution.max(*end_resolution);
        }
        support = (support.0.min(low), support.1.max(high));
    }
    // The moment-matched normal's quantiles start the iteration; its spread sets
    // the resolution.
    let spread = (second - mean * mean).max(0.0).sqrt();
    if spread == 0.0 {
        return Ok((mean, mean));
    }
    let quantile = |probability: f64, start: f64| -> Result<f64, String> {
        let mut quantile = MixtureQuantile::new(probability, start, spread);
        loop {
            if let Some(value) = quantile.value {
                return Ok(if value < support.0 + resolution {
                    support.0
                } else if value > support.1 - resolution {
                    support.1
                } else {
                    value
                });
            }
            let (mut cdf, mut density) = (0.0, 0.0);
            for law in laws {
                let (law_cdf, law_density) = law.cdf_and_density(quantile.point);
                cdf += weight * law_cdf;
                density += weight * law_density;
            }
            quantile.advance(cdf, density)?;
        }
    };
    Ok((quantile(alpha, mean - z * spread)?, quantile(1.0 - alpha, mean + z * spread)?))
}

impl<'a> TruncatedLaw<'a> {
    fn new(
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
        let unconstrained_center = geometry.unconstrained_center()?;
        let covariance_scale =
            ambient_covariance.diag().iter().map(|value| value.abs()).fold(0.0, f64::max);
        let truncation = match geometry.correction()? {
            None => None,
            Some(correction) => {
                let q = correction.rows.len();
                let rows = geometry.constraints.a.select(Axis(0), &correction.rows);
                let bounds = geometry.constraints.b.select(Axis(0), &correction.rows);
                let normal_center = rows.dot(unconstrained_center) - bounds;
                let mut normal_covariance = rows.dot(&ambient_covariance.dot(&rows.t()));
                gam_linalg::matrix::symmetrize_in_place(&mut normal_covariance);
                let upper_limits = correction.upper_limits();
                if upper_limits.len() != q {
                    return Err(format!(
                        "constrained projection: {q} retained rows carry {} upper limits",
                        upper_limits.len()
                    ));
                }
                Some(ProjectionTruncation {
                    geometry,
                    ambient_covariance,
                    correction,
                    normal_center,
                    normal_covariance,
                    upper_limits,
                    cubature: OnceLock::new(),
                })
            }
        };
        Ok(Self { ambient_covariance, unconstrained_center, covariance_scale, truncation })
    }

    /// The law of each row of `contrasts` under this component, `accuracy` being
    /// what its cubature is certified to.
    fn project(
        &self,
        contrasts: ArrayView2<'_, f64>,
        accuracy: MomentAccuracy,
    ) -> Result<Vec<ProjectedLaw>, String> {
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
        let variances = row_quadratic_forms(contrasts, self.ambient_covariance);
        let lifts = self.truncation.as_ref().map(|truncation| {
            let lifts = contrasts.dot(&truncation.correction.lift);
            let removable = row_quadratic_forms(lifts.view(), &truncation.normal_covariance);
            (lifts, removable)
        });
        let mut laws = Vec::with_capacity(contrasts.nrows());
        let mut pending = Vec::new();
        for (row, contrast) in contrasts.outer_iter().enumerate() {
            let ambient_mean = means[row];
            let floor = (p.max(1) as f64)
                * f64::EPSILON
                * self.covariance_scale
                * contrast.dot(&contrast);
            if variances[row] < -floor || !variances[row].is_finite() {
                return Err(format!(
                    "constrained projection has invalid ambient variance {:.6e}",
                    variances[row]
                ));
            }
            let ambient_variance = variances[row].max(0.0);
            let (Some(truncation), Some((lifts, removable))) = (&self.truncation, &lifts) else {
                // No truncation is visible at f64 resolution: the ambient normal.
                laws.push(ProjectedLaw::Normal {
                    mean: ambient_mean,
                    sd: ambient_variance.sqrt(),
                });
                continue;
            };
            let lift = lifts.row(row);
            let residual_variance = self.residual_variance(
                truncation,
                contrast,
                lift,
                ambient_variance,
                removable[row],
            )?;
            if truncation.geometry.law == ConstraintLaw::Truncated
                && lift.len() == 1
                && residual_variance == 0.0
                && lift[0] != 0.0
            {
                laws.push(ProjectedLaw::Scalar {
                    ambient_mean,
                    lift: lift[0],
                    center: truncation.normal_center[0],
                    variance: truncation.normal_covariance[[0, 0]],
                    upper: truncation.upper_limits[0],
                });
                continue;
            }
            // Replaced below, once the group's nodes have been read.
            laws.push(ProjectedLaw::Normal { mean: f64::NAN, sd: f64::NAN });
            pending.push(PendingProjection {
                row,
                mean: ambient_mean + lift.dot(&truncation.correction.normal_mean_shift),
                lift: lift.to_owned(),
                residual_sd: residual_variance.sqrt(),
                node_variance: f64::NAN,
            });
        }
        if let (Some(truncation), false) = (&self.truncation, pending.is_empty()) {
            let cubature = truncation.cubature(accuracy)?;
            for projection in &mut pending {
                projection.node_variance =
                    projection.lift.dot(&cubature.covariance.dot(&projection.lift));
            }
            let normal_mean =
                &truncation.normal_center + &truncation.correction.normal_mean_shift;
            let histograms = cubature.histograms(&normal_mean, &pending)?;
            for (projection, histogram) in pending.into_iter().zip(histograms) {
                laws[projection.row] = ProjectedLaw::Nodes {
                    end_resolution: match truncation.geometry.law {
                        ConstraintLaw::Truncated => 0.0,
                        ConstraintLaw::Projected => histogram.width,
                    },
                    histogram,
                    residual_sd: projection.residual_sd,
                    mean: projection.mean,
                    variance: projection.node_variance
                        + projection.residual_sd * projection.residual_sd,
                };
            }
        }
        Ok(laws)
    }

    /// The variance of `cᵀt`, the part of a projection the retained normals do
    /// not carry, zero where it is below what the subtraction resolves.
    ///
    /// Both variances are rounded quadratic forms of one quantity. `cᵀ(Σc)` is two
    /// `p`-term inner products, within `γ_{2p}·|c|ᵀ|Σ||c|`; `lᵀ(Wl)` is two `q`-term
    /// ones on a lift `l = Gᵀc` that is itself a `p`-term inner product per entry,
    /// whose rounding enters the square twice, within `γ_{2q + 2p}·|l|ᵀ|W||l|`. Each
    /// absolute form is at most `(Σ_i |c_i|·sd_i)²`, since a covariance obeys
    /// `|Σ_ij| ≤ sd_i·sd_j`. The residual is therefore known only to that floor on
    /// EITHER side of zero, and a contrast carried entirely by the retained normals
    /// has none (#3229).
    fn residual_variance(
        &self,
        truncation: &ProjectionTruncation<'_>,
        contrast: ArrayView1<'_, f64>,
        lift: ArrayView1<'_, f64>,
        ambient_variance: f64,
        removable_variance: f64,
    ) -> Result<f64, String> {
        let absolute = |vector: ArrayView1<'_, f64>, matrix: &Array2<f64>| {
            let reach: f64 = vector
                .iter()
                .zip(matrix.diag())
                .map(|(value, variance)| value.abs() * variance.max(0.0).sqrt())
                .sum();
            reach * reach
        };
        let (p, q) = (contrast.len(), lift.len());
        let residual = ambient_variance - removable_variance;
        let floor = gam_linalg::roundoff::accumulation_growth(2 * p)
            * absolute(contrast, self.ambient_covariance)
            + gam_linalg::roundoff::accumulation_growth(2 * q + 2 * p)
                * absolute(lift, &truncation.normal_covariance);
        if residual < -floor || !residual.is_finite() {
            return Err(format!(
                "constrained projection decomposition produced residual variance {residual:.6e} \
                 from ambient {ambient_variance:.6e}"
            ));
        }
        Ok(if residual <= floor { 0.0 } else { residual })
    }
}

/// `c_rᵀ M c_r` for every row `c_r`.
fn row_quadratic_forms(rows: ArrayView2<'_, f64>, matrix: &Array2<f64>) -> Array1<f64> {
    (&rows.dot(matrix) * &rows).sum_axis(Axis(1))
}

impl ProjectionTruncation<'_> {
    fn cubature(&self, accuracy: MomentAccuracy) -> Result<&ProjectionCubature, String> {
        self.cubature
            .get_or_init(|| {
                let rule = match self.geometry.law {
                    ConstraintLaw::Truncated => OrthantRule::new(
                        &self.normal_center,
                        &self.upper_limits,
                        &self.normal_covariance,
                        0,
                        accuracy,
                    )?,
                    ConstraintLaw::Projected => {
                        OrthantRule::projected(self.geometry.projected_face(
                            self.ambient_covariance,
                            &self.correction.rows,
                        )?)
                    }
                };
                let certified = certified_orthant_moments(&rule, &self.normal_covariance)?;
                Ok(ProjectionCubature {
                    rule,
                    nodes_per_replicate: certified.nodes_per_replicate,
                    covariance: certified.covariance,
                })
            })
            .as_ref()
            .map_err(|error| {
                format!(
                    "orthant projection for a {}-dimensional constraint face: {error}",
                    self.normal_center.len()
                )
            })
    }
}

impl ProjectionCubature {
    /// The histogram of `ambient_mean + lᵀ(u − E_untrunc[u])` over the nodes, for
    /// every projection `l`, centred on its mean.
    ///
    /// The replicates run in parallel, each into histograms of its own, and are
    /// absorbed in replicate order, so the result does not depend on the thread
    /// count. As many are alive at once as there are threads.
    fn histograms(
        &self,
        normal_mean: &Array1<f64>,
        projections: &[PendingProjection],
    ) -> Result<Vec<NodeHistogram>, String> {
        let mut lifts = Array2::<f64>::zeros((projections.len(), normal_mean.len()));
        for (mut row, projection) in lifts.outer_iter_mut().zip(projections) {
            row.assign(&projection.lift);
        }
        let offsets = lifts.dot(normal_mean);
        let empty: Vec<NodeHistogram> = projections
            .iter()
            .map(|projection| {
                NodeHistogram::empty(projection.mean, projection.node_variance.max(0.0).sqrt())
            })
            .collect();
        let mut total = empty.clone();
        let mut total_log_scale = f64::NEG_INFINITY;
        let replicates: Vec<usize> = (0..self.rule.replicates()).collect();
        for wave in replicates.chunks(rayon::current_num_threads()) {
            let parts = wave
                .par_iter()
                .map(|&replicate| {
                    let mut part = empty.clone();
                    let mut log_scale = f64::NEG_INFINITY;
                    self.rule.for_each_block(replicate, 0, self.nodes_per_replicate, |block| {
                        let heaviest =
                            block.log_weight().iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        if heaviest > log_scale {
                            let rescale = (log_scale - heaviest).exp();
                            part.iter_mut().for_each(|histogram| histogram.rescale(rescale));
                            log_scale = heaviest;
                        }
                        let weights: Vec<f64> = block
                            .log_weight()
                            .iter()
                            .map(|log_weight| (log_weight - log_scale).exp())
                            .collect();
                        let values = lifts.dot(block.point());
                        for ((histogram, row), &offset) in
                            part.iter_mut().zip(values.outer_iter()).zip(&offsets)
                        {
                            for (&value, &weight) in row.iter().zip(&weights) {
                                if weight > 0.0 {
                                    histogram.push(value - offset, weight);
                                }
                            }
                        }
                        Ok(())
                    })?;
                    Ok((log_scale, part))
                })
                .collect::<Result<Vec<_>, String>>()?;
            for (log_scale, part) in parts {
                if log_scale == f64::NEG_INFINITY {
                    continue;
                }
                if log_scale > total_log_scale {
                    let rescale = (total_log_scale - log_scale).exp();
                    total.iter_mut().for_each(|histogram| histogram.rescale(rescale));
                    total_log_scale = log_scale;
                }
                let factor = (log_scale - total_log_scale).exp();
                for (total, part) in total.iter_mut().zip(&part) {
                    total.absorb(part, factor);
                }
            }
        }
        for histogram in &mut total {
            let sum: f64 = histogram.mass.iter().sum();
            if !(sum.is_finite() && sum > 0.0) {
                return Err(format!(
                    "orthant projection cubature has invalid node weight sum {sum:?}"
                ));
            }
            histogram.rescale(1.0 / sum);
        }
        Ok(total)
    }
}

/// A weighted node set on the line, binned. Everything but `center` is relative to
/// it, so a projection the constraint hardly moves keeps its resolution however
/// large its mean is.
#[derive(Clone)]
struct NodeHistogram {
    center: f64,
    /// Bin width; zero when the nodes share one value.
    width: f64,
    mass: Vec<f64>,
    /// Smallest and largest node.
    support: (f64, f64),
}

impl NodeHistogram {
    fn empty(center: f64, sd: f64) -> Self {
        Self {
            center,
            width: 2.0 * HISTOGRAM_REACH * sd / BINS as f64,
            mass: vec![0.0; BINS],
            support: (f64::INFINITY, f64::NEG_INFINITY),
        }
    }

    /// Left edge of bin `index`.
    fn edge(&self, index: usize) -> f64 {
        (index as f64 - (BINS / 2) as f64) * self.width
    }

    /// Count a node `value` away from the centre.
    #[inline]
    fn push(&mut self, value: f64, weight: f64) {
        // A float-to-integer cast saturates, so a node past either end is counted
        // in the end bin.
        let bin = (value / self.width + (BINS / 2) as f64) as usize;
        self.mass[bin.min(BINS - 1)] += weight;
        self.support = (self.support.0.min(value), self.support.1.max(value));
    }

    fn rescale(&mut self, factor: f64) {
        self.mass.iter_mut().for_each(|mass| *mass *= factor);
    }

    fn absorb(&mut self, part: &Self, factor: f64) {
        for (mass, &added) in self.mass.iter_mut().zip(&part.mass) {
            *mass += factor * added;
        }
        self.support = (self.support.0.min(part.support.0), self.support.1.max(part.support.1));
    }

    /// `(F(t), f(t))` of the histogram, uniform within each bin, convolved with
    /// `N(0, sd²)`.
    ///
    /// The convolved CDF of a unit step is `Φ(d/sd)`, so a bin `[a, b]` contributes
    /// `(J(t − a) − J(t − b))/(b − a)` with
    /// `J(d) = ∫_{−∞}^d Φ(x/sd)dx = d·Φ(d/sd) + sd·φ(d/sd)`, which is `max(d, 0)`
    /// at `sd = 0`.
    fn convolved(&self, point: f64, sd: f64) -> (f64, f64) {
        let point = point - self.center;
        let (mut cdf, mut density) = (0.0, 0.0);
        for (index, &mass) in self.mass.iter().enumerate() {
            if mass == 0.0 {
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
            cdf += mass * bin_cdf;
            density += mass * bin_density;
        }
        (cdf, density)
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

impl ProjectedLaw {
    fn mean_and_variance(&self) -> Result<(f64, f64), String> {
        Ok(match *self {
            Self::Normal { mean, sd } => (mean, sd * sd),
            Self::Scalar { ambient_mean, lift, center, variance, upper } => {
                let (mean, covariance) = scalar_truncated_moments(center, variance, upper)?;
                (ambient_mean + lift * (mean[0] - center), lift * lift * covariance[[0, 0]])
            }
            Self::Nodes { mean, variance, .. } => (mean, variance),
        })
    }

    /// Bounds the law puts all of its mass between, as far as they are known.
    fn support(&self) -> (f64, f64) {
        match self {
            Self::Nodes { histogram, residual_sd, .. } if *residual_sd == 0.0 => {
                let (low, high) = histogram.support;
                (histogram.center + low, histogram.center + high)
            }
            _ => (f64::NEG_INFINITY, f64::INFINITY),
        }
    }

    /// `(F(t), f(t))`, with `f = 0` where the law has no density.
    fn cdf_and_density(&self, point: f64) -> (f64, f64) {
        match *self {
            Self::Normal { mean, sd } => normal_or_step(point - mean, sd),
            Self::Scalar { ambient_mean, lift, center, variance, upper } => {
                let value = center + (point - ambient_mean) / lift;
                let (cdf, density) = scalar_truncated_cdf_and_density(center, variance, upper, value);
                if lift > 0.0 { (cdf, density / lift) } else { (1.0 - cdf, density / -lift) }
            }
            Self::Nodes { ref histogram, residual_sd, .. } => histogram.convolved(point, residual_sd),
        }
    }
}

/// `(F(v), f(v))` of `N(center, variance)` restricted to `[0, upper]`, in
/// survival space so a deeply truncated face never forms `1 − Φ` of a tail.
fn scalar_truncated_cdf_and_density(
    center: f64,
    variance: f64,
    upper: f64,
    value: f64,
) -> (f64, f64) {
    if value <= 0.0 {
        return (0.0, 0.0);
    }
    if value >= upper {
        return (1.0, 0.0);
    }
    let sd = variance.sqrt();
    let wall = -center / sd;
    let at = (value - center) / sd;
    let log_mass_above_wall = normal_logsf(wall);
    // `P(wall ≤ Z ≤ at) / P(wall ≤ Z ≤ top)`, each a difference of tail masses
    // formed as `Φ̄(wall)·(1 − e^{ln Φ̄(x) − ln Φ̄(wall)})`.
    let retained_to = -(normal_logsf(at) - log_mass_above_wall).exp_m1();
    let retained_total = if upper.is_finite() {
        -(normal_logsf((upper - center) / sd) - log_mass_above_wall).exp_m1()
    } else {
        1.0
    };
    let density_at = normal_cdf_and_pdf(at).1;
    let density = (density_at.ln() - log_mass_above_wall).exp() / (retained_total * sd);
    (retained_to / retained_total, density)
}

/// Safeguarded Newton iteration for one quantile of a node mixture.
///
/// The mixture CDF is smooth and strictly increasing, and its derivative is the
/// mixture density, which the same pass over the nodes returns, so Newton from
/// the moment-matched normal quantile converges quadratically. Every pass also
/// tightens a bracket `[lower, upper]` around the root; a Newton step that leaves
/// it, or that fails to halve the step before it, is replaced by bisection, and
/// an unbracketed side is approached by doubling steps. The iteration stops at
/// the resolution `√ε·max(ambient sd, residual sd)`, which is the resolution the
/// quantile is stated at.
struct MixtureQuantile {
    probability: f64,
    point: f64,
    lower: f64,
    upper: f64,
    previous_step: f64,
    expansion: f64,
    resolution: f64,
    value: Option<f64>,
}

impl MixtureQuantile {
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

    /// Fold the mixture's CDF and density at `self.point` into the bracket and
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
                "orthant projection quantile could not bracket probability {}",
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
    use super::super::constrained_posterior_correction_from_covariance;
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
        let correction =
            constrained_posterior_correction_from_covariance(&covariance, &center, &constraints)
                .expect("correction")
                .expect("both walls bind");
        assert_eq!(correction.rows.len(), 2, "one retained row has a closed form of its own");
        let geometry = ConstrainedPosteriorGeometry::with_moments(
            constraints,
            center.mapv(|value| value.max(0.0)),
            center,
            Some(correction),
        );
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

    /// The density jumps at a wall. With independent normals the constrained
    /// coordinate's law is a scalar truncated normal, so its CDF at the reported
    /// ends has a closed form.
    #[test]
    fn the_interval_of_a_coordinate_on_its_wall_leaves_the_stated_tails() {
        for center in [0.0, -3.0] {
            for level in [0.95, 0.99, 0.999] {
                let (lower, upper) =
                    intervals(array![center, -0.2, 0.0], array![[1.0, 0.0, 0.0]], level)[0];
                let tail = 0.5 * (1.0 - level);
                for (end, wanted) in [(lower, tail), (upper, 1.0 - tail)] {
                    let (cdf, _) = scalar_truncated_cdf_and_density(center, 1.0, f64::INFINITY, end);
                    assert!(
                        (cdf - wanted).abs() < 2e-4,
                        "centre {center}, level {level}: the CDF at {end} is {cdf}, not {wanted}"
                    );
                }
            }
        }
    }
}
