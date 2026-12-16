//! The coefficient posterior of a fit as one law, and the certified posterior moments and
//! central bands of any functional of the coefficients under it.
//!
//! A fit reports one of these laws:
//!
//! | Law | When |
//! |---|---|
//! | `N(β̂, V)` | no inequality constraint is active |
//! | the nearest feasible point to a draw of `N(β_unc, Σ)` | a constraint near the law (gam#3575, gam#3038); the smoothing-corrected law widens `Σ` and keeps the metric (gam#3229) |
//! | exponential constraint normals beside a Gaussian face | the certified boundary-mode law (gam#979) |
//!
//! [`CoefficientLaw::of_fit`] selects it, and [`CoefficientLaw::integrate`] sums functionals over
//! it. Every node of its rule is a coefficient vector the fit admits, so a functional defined only
//! on the cone, as a hazard is, is never evaluated off it. The moment-matched normal has no such
//! property: a coefficient resting on its bound has mass on both sides of it there. Nor has it the
//! shape of the law, which puts mass on the bound itself (gam#2679).

use std::sync::OnceLock;

use gam_linalg::roundoff::accumulation_growth;
use gam_math::probability::normal_logsf;
use gam_problem::gauge::Gauge;
use gam_solve::constrained_posterior::{
    ConstrainedPosteriorGeometry, ConstrainedPosteriorMomentStatus, NormalLattice,
};
use gam_solve::model_types::{EstimationError, InferenceCovarianceMode, UnifiedFitResult};
use ndarray::{Array1, Array2, ArrayView2, Axis, concatenate, s};
use rayon::iter::{
    IndexedParallelIterator, IntoParallelIterator, IntoParallelRefIterator,
    IntoParallelRefMutIterator, ParallelIterator,
};

use crate::survival::location_scale::factorize_psd_covariance;
use crate::survival::predict::PosteriorMoment;

/// The accuracy every integrated functional is certified to, as a fraction of its own posterior
/// standard deviation: the replicate standard error of its mean and of its standard deviation. For
/// the standard deviation of a probability in its tail see [`FunctionalScale::Bounded`].
/// For a band end of tail level `p` it is the replicate standard error of the level the end
/// attains, as a fraction of `sqrt(p(1 − p))`; at 95% that is a tail of 2.5% ± 0.16%. A hundredth
/// of the reported uncertainty is below what the uncertainty itself resolves.
pub(crate) const RELATIVE_ACCURACY: f64 = 1e-2;

/// Replicate lattices. A caller keeps one accumulator per replicate for every row it predicts, so
/// they are few and long.
const REPLICATES: usize = 8;

/// Nodes per replicate lattice of the first pass: a starting point that the certificate doubles
/// from.
const INITIAL_NODES: usize = 1 << 8;

/// Nodes over all replicates past which a functional is refused rather than doubled again.
/// Independent sampling alone resolves a level to a tenth of [`RELATIVE_ACCURACY`] here, so a
/// functional that has not settled by then is not going to.
const MAXIMUM_NODES: usize = 1 << 19;

/// Passes whose coefficient nodes are kept, so that callers integrating rows chunk by chunk do not
/// regenerate them.
const CACHED_PASSES: usize = 4;

/// Nodes taken together through a caller's node tables.
const NODE_BLOCK: usize = 128;

/// Functionals, over all its rows, that one call of [`CoefficientLaw::integrate`] should take
/// together, and the banded ones among them that keep node values at once. Each of those holds one
/// value per node until its band certifies, so this bounds the memory of a band.
pub(crate) const NODE_CHUNK_FUNCTIONALS: usize = 256;

/// What turns the standard normals of a node into coefficients.
enum Shape {
    /// `center + factor·z`.
    Normal,
    /// `center + factor·z` moved to its nearest feasible point, in the active coordinates that
    /// `gauge` lifts. `precision` is the metric of the move up to a factor.
    Moved {
        law: ConstrainedPosteriorGeometry,
        precision: Array2<f64>,
        gauge: Gauge,
    },
    /// `center + factor·(e − 1, z)` with this many independent unit exponentials `e`.
    Boundary { exponentials: usize },
}

/// The nodes of a [`CoefficientLaw`].
struct Nodes {
    center: Array1<f64>,
    factor: Array2<f64>,
    lattice: NormalLattice,
    shape: Shape,
}

impl Nodes {
    fn new(center: Array1<f64>, factor: Array2<f64>, shape: Shape) -> Self {
        let lattice = NormalLattice::new(factor.ncols(), REPLICATES);
        Self { center, factor, lattice, shape }
    }

    fn normal(center: Array1<f64>, covariance: &Array2<f64>) -> Result<Self, String> {
        let factor = leading_first(covariance, "coefficient covariance")?;
        Ok(Self::new(center, factor, Shape::Normal))
    }

    /// The nodes of `law`, whose Gaussian has the covariance `ambient`. The lattice's first
    /// coordinates take the directions the constraints move.
    fn moved(
        law: ConstrainedPosteriorGeometry,
        ambient: &Array2<f64>,
        precision: Array2<f64>,
        gauge: Gauge,
    ) -> Result<Self, String> {
        let (drawn, rest) = law.split(ambient)?;
        let rest = leading_first(&rest, "covariance beside the constraints")?;
        let center = law.unconstrained_center()?.clone();
        let factor = concatenate![Axis(1), drawn, rest];
        Ok(Self::new(center, factor, Shape::Moved { law, precision, gauge }))
    }

    /// The coefficients at the nodes `range` of one replicate, one node per row.
    fn coefficients(
        &self,
        replicate: usize,
        range: std::ops::Range<usize>,
    ) -> Result<Array2<f64>, String> {
        let mut normals = self.lattice.nodes(replicate, range);
        if let Shape::Boundary { exponentials } = self.shape {
            // `−log Φ̄(z)` is a unit exponential for standard normal `z`.
            normals
                .slice_mut(s![.., ..exponentials])
                .mapv_inplace(|normal| -normal_logsf(normal) - 1.0);
        }
        let mut nodes = normals.dot(&self.factor.t()) + &self.center;
        if let Shape::Moved { law, precision, gauge } = &self.shape {
            law.project_draws(precision, &mut nodes)?;
            nodes = nodes.dot(&gauge.t_full.t()) + &gauge.affine_shift;
        }
        Ok(nodes)
    }
}

/// A factor of `covariance`, its columns in descending variance. A lattice is most uniform in its
/// first coordinates, so the directions that carry the most variance take them.
fn leading_first(covariance: &Array2<f64>, name: &str) -> Result<Array2<f64>, String> {
    Ok(factorize_psd_covariance(covariance, name)?.slice(s![.., ..;-1]).to_owned())
}

/// The law of the coefficients a prediction integrates, in the fit's reported coefficient frame.
pub struct CoefficientLaw {
    mean: Array1<f64>,
    covariance: Array2<f64>,
    nodes: Nodes,
    /// The first [`CACHED_PASSES`] passes, the coefficients of each replicate's nodes.
    passes: [OnceLock<Result<Vec<Array2<f64>>, String>>; CACHED_PASSES],
}

impl CoefficientLaw {
    /// The posterior `fit` reports under `mode`. A covariance definition the fit does not carry is
    /// an error, never a substitution.
    pub fn of_fit(
        fit: &UnifiedFitResult,
        mode: InferenceCovarianceMode,
    ) -> Result<Self, EstimationError> {
        let invalid = |reason: String| EstimationError::InvalidInput(reason);
        fit.require_posterior_mean("posterior-mean prediction")?;
        let covariance = match mode {
            InferenceCovarianceMode::Conditional => fit.beta_covariance(),
            InferenceCovarianceMode::SmoothingCorrected => fit.beta_covariance_corrected(),
        }
        .ok_or_else(|| {
            invalid(format!("fit result does not contain {} covariance", mode.as_str()))
        })?
        .clone();
        let p = fit.beta.len();
        if covariance.dim() != (p, p) {
            return Err(invalid(format!(
                "the fit's {} covariance is {:?} but it has {p} coefficients",
                mode.as_str(),
                covariance.dim()
            )));
        }
        // A fit whose smoothing was fixed reports one posterior under both names.
        let mode = if fit.beta_covariance() == Some(&covariance) {
            InferenceCovarianceMode::Conditional
        } else {
            mode
        };
        let mut mean = fit.beta.clone();
        let constrained = fit
            .geometry
            .as_ref()
            .and_then(|geometry| Some((geometry, geometry.constrained_posterior.as_ref()?)));
        let nodes = match constrained {
            None => Nodes::normal(mean.clone(), &covariance),
            Some((geometry, posterior)) => {
                let gauge = &geometry.coefficient_gauge;
                match (&posterior.moment_status, mode) {
                    (
                        ConstrainedPosteriorMomentStatus::BoundaryApproximation {
                            approximation, ..
                        },
                        InferenceCovarianceMode::Conditional,
                    ) => {
                        let lift = gauge.t_full.dot(&approximation.face_covariance);
                        let rates = &approximation.certificate.rates;
                        leading_first(&lift.dot(&gauge.t_full.t()), "boundary-mode face covariance")
                            .map(|face| {
                                let along = gauge.t_full.dot(&approximation.lift) / rates;
                                let factor = concatenate![Axis(1), along, face];
                                let shape = Shape::Boundary { exponentials: rates.len() };
                                Nodes::new(mean.clone(), factor, shape)
                            })
                    }
                    _ => {
                        let (ambient, law) = fit.constrained_law(mode)?;
                        let active = law.posterior_mean().map_err(invalid)?;
                        mean = gauge.t_full.dot(&active) + &gauge.affine_shift;
                        if law.correction().map_err(invalid)?.is_some() {
                            let precision = geometry.penalized_hessian.as_array().clone();
                            Nodes::moved(law, &ambient, precision, gauge.clone())
                        } else {
                            Nodes::normal(mean.clone(), &covariance)
                        }
                    }
                }
            }
        }
        .map_err(invalid)?;
        Ok(Self {
            mean,
            covariance,
            nodes,
            passes: std::array::from_fn(|_| OnceLock::new()),
        })
    }

    /// `E[β]`.
    pub fn mean(&self) -> &Array1<f64> {
        &self.mean
    }

    /// `Cov[β]`.
    pub fn covariance(&self) -> &Array2<f64> {
        &self.covariance
    }

    /// Whether the law is `N(mean, covariance)`, so that a functional of a few linear projections
    /// has its exact low-dimensional Gaussian law.
    pub fn is_normal(&self) -> bool {
        matches!(self.nodes.shape, Shape::Normal)
    }

    /// Nodes per replicate after pass `pass`.
    fn nodes_after(&self, pass: usize) -> usize {
        INITIAL_NODES << pass
    }

    /// The coefficients at the nodes pass `pass` adds to one replicate lattice.
    fn node_set(&self, pass: usize, replicate: usize) -> Result<Array2<f64>, String> {
        let first = if pass == 0 { 0 } else { self.nodes_after(pass - 1) };
        self.nodes.coefficients(replicate, first..self.nodes_after(pass))
    }

    /// The posterior moments, and the central bands `functionals` asks for, of
    /// `functionals.scales.len()` functionals of the coefficients at each of `rows` rows.
    ///
    /// `tables` turns a block of coefficient nodes (one per row) into whatever `evaluate` reads;
    /// `evaluate(tables, node, row, values)` then writes the functionals of one row at one node of
    /// that block. Splitting them lets a caller share the work a whole block or a whole time grid
    /// has in common.
    ///
    /// Each replicate lattice of the rule is doubled until every functional of a row is within
    /// [`RELATIVE_ACCURACY`] on the spread of the replicates, and a certified row is not evaluated
    /// again. The nodes are consumed in one fixed order, so the result does not depend on the
    /// thread count.
    pub(crate) fn integrate<T: Send + Sync>(
        &self,
        rows: usize,
        functionals: &Functionals,
        tables: &(dyn Fn(ArrayView2<'_, f64>) -> Result<T, String> + Sync),
        evaluate: &(dyn Fn(&T, usize, usize, &mut [f64]) + Sync),
    ) -> Result<Vec<IntegratedRow>, String> {
        let mut groups = functionals.banded.chunks(NODE_CHUNK_FUNCTIONALS.div_ceil(rows.max(1)));
        let mut out = self.integrate_group(
            rows,
            functionals,
            true,
            groups.next().unwrap_or(&[]),
            tables,
            evaluate,
        )?;
        for banded in groups {
            let bands = self.integrate_group(rows, functionals, false, banded, tables, evaluate)?;
            for (row, group) in out.iter_mut().zip(bands) {
                row.bands.extend(group.bands);
            }
        }
        Ok(out)
    }

    /// [`Self::integrate`] with the bands of `banded` alone, and the moments only `with_moments`.
    fn integrate_group<T: Send + Sync>(
        &self,
        rows: usize,
        functionals: &Functionals,
        with_moments: bool,
        banded: &[usize],
        tables: &(dyn Fn(ArrayView2<'_, f64>) -> Result<T, String> + Sync),
        evaluate: &(dyn Fn(&T, usize, usize, &mut [f64]) + Sync),
    ) -> Result<Vec<IntegratedRow>, String> {
        let width = functionals.scales.len();
        let pending_moments: Vec<usize> = if with_moments { (0..width).collect() } else { Vec::new() };
        let mut states: Vec<RowState> = (0..rows)
            .map(|_| RowState {
                sums: vec![PosteriorMoment::EMPTY; REPLICATES * width],
                values: vec![Vec::new(); REPLICATES * banded.len()],
                pending_moments: pending_moments.clone(),
                pending_bands: (0..banded.len()).collect(),
                out: IntegratedRow {
                    moments: vec![PosteriorMoment::EMPTY; pending_moments.len()],
                    bands: vec![(0.0, 0.0); banded.len()],
                },
            })
            .collect();
        let mut pass = 0usize;
        while states.iter().any(|state| !state.finished()) {
            let generated;
            let sets = match self.passes.get(pass) {
                // Built on one thread: a caller may integrate from inside a parallel loop, and a
                // worker that stole another of its iterations while it held this cell would wait
                // on itself.
                Some(cache) => cache
                    .get_or_init(|| (0..REPLICATES).map(|one| self.node_set(pass, one)).collect())
                    .as_ref()
                    .map_err(Clone::clone)?,
                None => {
                    generated = (0..REPLICATES)
                        .into_par_iter()
                        .map(|one| self.node_set(pass, one))
                        .collect::<Result<Vec<_>, String>>()?;
                    &generated
                }
            };
            let blocks: Vec<(usize, std::ops::Range<usize>)> = sets
                .iter()
                .enumerate()
                .flat_map(|(replicate, set)| {
                    let count = set.nrows();
                    (0..count)
                        .step_by(NODE_BLOCK)
                        .map(move |start| (replicate, start..(start + NODE_BLOCK).min(count)))
                })
                .collect();
            for wave in blocks.chunks(rayon::current_num_threads()) {
                let prepared = wave
                    .into_par_iter()
                    .map(|(replicate, range)| tables(sets[*replicate].slice(s![range.clone(), ..])))
                    .collect::<Result<Vec<T>, String>>()?;
                states
                    .par_iter_mut()
                    .enumerate()
                    .filter(|(_, state)| !state.finished())
                    .for_each(|(row, state)| {
                        let pending: &RowState = state;
                        let sums: Vec<BlockSums> = prepared
                            .par_iter()
                            .zip(wave.par_iter())
                            .map(|(table, (_, range))| {
                                BlockSums::of(pending, width, banded, range.len(), |node, values| {
                                    evaluate(table, node, row, values)
                                })
                            })
                            .collect();
                        for (sums, (replicate, _)) in sums.into_iter().zip(wave) {
                            for (&functional, block) in state.pending_moments.iter().zip(sums.moments)
                            {
                                state.sums[replicate * width + functional].merge(1.0, block);
                            }
                            for (&band, block) in state.pending_bands.iter().zip(sums.values) {
                                state.values[band * REPLICATES + replicate].extend(block);
                            }
                        }
                    });
            }
            let rounding = accumulation_growth(self.mean.len() + 2);
            let last_pass = REPLICATES * self.nodes_after(pass) >= MAXIMUM_NODES;
            states
                .par_iter_mut()
                .enumerate()
                .filter(|(_, state)| !state.finished())
                .try_for_each(|(row, state)| {
                    let (functional, error) = state
                        .certify(functionals, banded, rounding)
                        .map_err(|reason| format!("coefficient law: row {row}: {reason}"))?;
                    if last_pass && !state.finished() {
                        return Err(format!(
                            "coefficient law: functional {functional} of row {row} did not \
                             certify: after {} nodes its replicate standard error is {error:.3e} \
                             of its posterior standard deviation, above {RELATIVE_ACCURACY:.1e}",
                            REPLICATES * self.nodes_after(pass),
                        ));
                    }
                    Ok(())
                })?;
            pass += 1;
        }
        Ok(states.into_iter().map(|state| state.out).collect())
    }
}

/// How a functional's error is judged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FunctionalScale {
    /// Its mean and its standard deviation are both certified.
    ///
    /// A probability whose posterior standard deviation exceeds its distance from 0 or 1, such as
    /// a survival of 1e-6 far in the tail, owes that deviation to a few nodes, and no node count
    /// settles it to a hundredth of itself. There its error is asked to be a hundredth of the
    /// largest spread a probability with its mean `m` can have, `sqrt(m(1 − m))`. That makes it
    /// right as a probability and not relative to itself: where no node reaches the coefficients
    /// that carry the tail, its mean and deviation come out too small. A surface of a normal law
    /// that reads a few projections is integrated over those instead, tail included.
    Bounded,
    /// Only its mean is certified, against its standard deviation: an unbounded functional, such
    /// as a hazard, can have a tail so heavy that the replicate spread of its standard deviation
    /// does not settle.
    Unbounded,
}

/// What [`CoefficientLaw::integrate`] reports for one row.
pub(crate) struct Functionals {
    /// One entry per functional.
    pub(crate) scales: Vec<FunctionalScale>,
    /// The functionals whose central band is wanted.
    pub(crate) banded: Vec<usize>,
    /// The level of those bands, strictly inside `(0, 1)`.
    pub(crate) level: f64,
    /// Functionals with a constant sum. Their means are taken at the first pass that certifies all
    /// of them, so the reported means have that sum too.
    pub(crate) sums: Vec<Vec<usize>>,
}

/// One row's certified posterior moments and bands.
pub(crate) struct IntegratedRow {
    /// One per functional.
    pub(crate) moments: Vec<PosteriorMoment>,
    /// `(lower, upper)`, one per entry of [`Functionals::banded`].
    pub(crate) bands: Vec<(f64, f64)>,
}

/// What a row still needs, over one block of nodes.
struct BlockSums {
    /// One per entry of [`RowState::pending_moments`].
    moments: Vec<PosteriorMoment>,
    /// One per entry of [`RowState::pending_bands`]: the functional's value at every node.
    values: Vec<Vec<f64>>,
}

impl BlockSums {
    fn of(
        row: &RowState,
        width: usize,
        banded: &[usize],
        nodes: usize,
        evaluate: impl Fn(usize, &mut [f64]),
    ) -> Self {
        let mut sums = Self {
            moments: vec![PosteriorMoment::EMPTY; row.pending_moments.len()],
            values: vec![Vec::with_capacity(nodes); row.pending_bands.len()],
        };
        let mut values = vec![0.0_f64; width];
        for node in 0..nodes {
            evaluate(node, &mut values);
            for (moment, &functional) in sums.moments.iter_mut().zip(&row.pending_moments) {
                moment.merge(1.0, PosteriorMoment::point(values[functional]));
            }
            for (kept, &band) in sums.values.iter_mut().zip(&row.pending_bands) {
                kept.push(values[banded[band]]);
            }
        }
        sums
    }
}

/// One row on its way to its certificate.
///
/// Each result is taken at the first pass that certifies it, so it does not depend on which others
/// are integrated beside it: asking for a band or a further surface never moves a reported mean.
struct RowState {
    /// `replicate · width + functional`.
    sums: Vec<PosteriorMoment>,
    /// Each band's functional at every node, until the band certifies: `band · REPLICATES +
    /// replicate`.
    values: Vec<Vec<f64>>,
    /// The functionals whose moments are not certified yet.
    pending_moments: Vec<usize>,
    /// The bands that are not certified yet.
    pending_bands: Vec<usize>,
    out: IntegratedRow,
}

impl RowState {
    fn finished(&self) -> bool {
        self.pending_moments.is_empty() && self.pending_bands.is_empty()
    }

    /// Record what this pass certifies, and return the functional with the largest error left and
    /// that error. A functional that is not finite over the nodes so far stays so, and is refused.
    fn certify(
        &mut self,
        functionals: &Functionals,
        banded: &[usize],
        rounding: f64,
    ) -> Result<(usize, f64), String> {
        let mut worst = (0usize, 0.0_f64);
        let mut certified = |functional: usize, error: f64| {
            if error > worst.1 {
                worst = (functional, error);
            }
            error <= RELATIVE_ACCURACY
        };
        let (mut pending, mut settled) = (Vec::new(), Vec::new());
        for functional in std::mem::take(&mut self.pending_moments) {
            let (moment, error) =
                self.pooled(functional, functionals.scales[functional], rounding);
            if !(moment.mean().is_finite() && moment.variance().is_finite()) {
                return Err(format!(
                    "functional {functional} has no finite posterior moments (mean {}, variance {})",
                    moment.mean(),
                    moment.variance()
                ));
            }
            if certified(functional, error) {
                settled.push((functional, moment));
            } else {
                pending.push(functional);
            }
        }
        let waits = |functional: usize| {
            let mut sums = functionals.sums.iter().filter(|sum| sum.contains(&functional));
            sums.any(|sum| sum.iter().any(|term| pending.contains(term)))
        };
        let (waiting, settled): (Vec<_>, Vec<_>) =
            settled.into_iter().partition(|&(functional, _)| waits(functional));
        for (functional, moment) in settled {
            self.out.moments[functional] = moment;
        }
        pending.extend(waiting.into_iter().map(|(functional, _)| functional));
        self.pending_moments = pending;
        let mut pending = Vec::new();
        for band in std::mem::take(&mut self.pending_bands) {
            let values = &mut self.values[band * REPLICATES..(band + 1) * REPLICATES];
            let (ends, error) = central_band(values, functionals.level, rounding);
            if certified(banded[band], error) {
                self.out.bands[band] = ends;
                values.iter_mut().for_each(|kept| *kept = Vec::new());
            } else {
                pending.push(band);
            }
        }
        self.pending_bands = pending;
        Ok(worst)
    }

    /// One functional's moments over all replicates, and the error of them that the spread between
    /// the replicates shows.
    fn pooled(
        &self,
        functional: usize,
        scale: FunctionalScale,
        rounding: f64,
    ) -> (PosteriorMoment, f64) {
        let width = self.out.moments.len();
        let mut pooled = PosteriorMoment::EMPTY;
        let mut means = Vec::with_capacity(REPLICATES);
        let mut deviations = Vec::with_capacity(REPLICATES);
        for replicate in 0..REPLICATES {
            let law = self.sums[replicate * width + functional].normalized();
            means.push(law.mean());
            deviations.push(law.variance().sqrt());
            pooled.merge(1.0, law);
        }
        // A functional is `f64` arithmetic on inner products of the coefficients, so a spread
        // within their rounding is not integration error.
        let (mean, deviation) = (pooled.mean(), pooled.variance().sqrt());
        let rounding = rounding * (1.0 + mean.abs());
        let share = |estimates: &[f64], of: f64| {
            let excess = replicate_standard_error(estimates) - rounding;
            if excess <= 0.0 { 0.0 } else { excess / of }
        };
        let mut error = share(&means, deviation);
        if scale == FunctionalScale::Bounded {
            let in_tail = deviation > mean.min(1.0 - mean);
            let largest = if in_tail { (mean * (1.0 - mean)).max(0.0).sqrt() } else { 0.0 };
            error = error.max(share(&deviations, deviation.max(largest)));
        }
        (pooled, error)
    }
}

/// Standard error of the mean of independent replicate estimates of one quantity.
fn replicate_standard_error(estimates: &[f64]) -> f64 {
    let replicates = estimates.len() as f64;
    let mean = estimates.iter().sum::<f64>() / replicates;
    let squares: f64 = estimates.iter().map(|value| (value - mean).powi(2)).sum();
    (squares / (replicates * (replicates - 1.0))).sqrt()
}

/// The central interval at `level` of the node values of all replicates, and the larger replicate
/// standard error of the two levels its ends attain, as a fraction of `sqrt(p(1 − p))`.
///
/// Each end is the least node value whose cumulative share reaches its level, so it is a value the
/// functional attains. Values within `rounding` of an end are that end: the nodes a constraint
/// holds share one value up to it.
fn central_band(values: &[Vec<f64>], level: f64, rounding: f64) -> ((f64, f64), f64) {
    let tail = 0.5 * (1.0 - level);
    let mut pooled = values.concat();
    let mut quantile = |probability: f64| {
        let rank = (probability * pooled.len() as f64).ceil() as usize;
        *pooled.select_nth_unstable_by(rank.saturating_sub(1), f64::total_cmp).1
    };
    let ends = [quantile(tail), quantile(1.0 - tail)];
    let mut error = 0.0_f64;
    if ends[0] != ends[1] {
        for end in ends {
            let reach = end + rounding * (1.0 + end.abs());
            let attained: Vec<f64> = values
                .iter()
                .map(|values| {
                    values.iter().filter(|&&value| value <= reach).count() as f64
                        / values.len() as f64
                })
                .collect();
            error = error.max(replicate_standard_error(&attained) / (tail * (1.0 - tail)).sqrt());
        }
    }
    ((ends[0], ends[1]), error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_linalg::faer_ndarray::FaerCholesky;
    use gam_math::probability::{normal_cdf, normal_pdf};
    use gam_problem::LinearInequalityConstraints;
    use ndarray::array;

    fn normal_law(mean: Array1<f64>, covariance: Array2<f64>) -> CoefficientLaw {
        let nodes = Nodes::normal(mean.clone(), &covariance).expect("a normal law");
        CoefficientLaw {
            mean,
            covariance,
            nodes,
            passes: std::array::from_fn(|_| OnceLock::new()),
        }
    }

    /// `exp(aᵀβ)` under a correlated normal law has a closed-form mean, standard deviation and
    /// quantiles; the rule reaches them within its stated accuracy. A constant functional has
    /// exactly zero spread, and `0.75 + 2⁻³⁰β₀`, whose variance is below the last bit of its squared
    /// mean, keeps its own (gam#4086).
    #[test]
    fn a_lognormal_functional_matches_its_closed_form() {
        let mean = array![0.3, -0.2, 0.1];
        let covariance = array![[0.20, 0.05, 0.0], [0.05, 0.10, -0.02], [0.0, -0.02, 0.05]];
        let law = normal_law(mean.clone(), covariance.clone());
        let contrast = array![1.0, -0.5, 2.0];
        let functionals = Functionals {
            scales: vec![FunctionalScale::Bounded; 3],
            banded: vec![0],
            level: 0.9,
            sums: Vec::new(),
        };
        let rows = law
            .integrate(
                1,
                &functionals,
                &|nodes| Ok((nodes.dot(&contrast), nodes.column(0).to_owned())),
                &|(projection, first), node, _, values| {
                    values[0] = projection[node].exp();
                    values[1] = 4.0;
                    values[2] = 0.75 + first[node] / f64::from(1 << 30);
                },
            )
            .expect("certified");
        let location = contrast.dot(&mean);
        let variance = contrast.dot(&covariance.dot(&contrast));
        let exact_mean = (location + 0.5 * variance).exp();
        let exact_sd = exact_mean * variance.exp_m1().sqrt();
        let row = &rows[0];
        assert!((row.moments[0].mean() - exact_mean).abs() <= 4.0 * RELATIVE_ACCURACY * exact_sd);
        assert!(
            (row.moments[0].variance().sqrt() - exact_sd).abs()
                <= 4.0 * RELATIVE_ACCURACY * exact_sd
        );
        assert_eq!(row.moments[1].variance(), 0.0);
        let small_sd = covariance[[0, 0]].sqrt() / f64::from(1 << 30);
        assert!(
            (row.moments[2].variance().sqrt() - small_sd).abs()
                <= 4.0 * RELATIVE_ACCURACY * small_sd
        );
        let z = gam_math::probability::standard_normal_quantile(0.95).expect("quantile");
        for (end, sign) in [(row.bands[0].0, -1.0), (row.bands[0].1, 1.0)] {
            let attained = gam_math::probability::normal_cdf(
                (end.ln() - location) / variance.sqrt(),
            );
            let wanted = gam_math::probability::normal_cdf(sign * z);
            assert!(
                (attained - wanted).abs() <= 4.0 * RELATIVE_ACCURACY * (0.05_f64 * 0.95).sqrt(),
                "band end {end} attains level {attained}, wanted {wanted}"
            );
        }
    }

    /// More bands than are kept at once are integrated in groups, each exactly as it is alone; a
    /// functional that is infinite at a node is refused at the first pass, not at the last.
    #[test]
    fn bands_do_not_depend_on_their_group_and_an_infinite_functional_is_refused() {
        let law = normal_law(array![0.2], array![[0.3]]);
        let width = NODE_CHUNK_FUNCTIONALS + 3;
        let integrate = |banded: Vec<usize>| {
            law.integrate(
                1,
                &Functionals {
                    scales: vec![FunctionalScale::Bounded; width],
                    banded,
                    level: 0.9,
                    sums: Vec::new(),
                },
                &|nodes| Ok(nodes.column(0).to_owned()),
                &|beta, node, _, values| {
                    for (power, value) in values.iter_mut().enumerate() {
                        *value = (-(power as f64) / width as f64 * beta[node].exp()).exp();
                    }
                },
            )
            .expect("certified")
            .remove(0)
        };
        let together = integrate((0..width).collect());
        assert_eq!(together.bands.len(), width);
        for functional in [1, width - 1] {
            let alone = integrate(vec![functional]);
            assert_eq!(alone.bands[0], together.bands[functional]);
            assert_eq!(alone.moments[functional], together.moments[functional]);
        }
        let refused = law.integrate(
            1,
            &Functionals {
                scales: vec![FunctionalScale::Unbounded],
                banded: Vec::new(),
                level: 0.9,
                sums: Vec::new(),
            },
            &|nodes| Ok(nodes.column(0).to_owned()),
            &|beta, node, _, values| values[0] = if beta[node] > 0.2 { f64::INFINITY } else { 1.0 },
        );
        assert!(refused.is_err_and(|reason| reason.contains("no finite posterior moments")));
    }

    /// gam#2679: the posterior mean and spread of a response are integrated against the law of the
    /// fit, not against the normal that carries its first two moments.
    ///
    /// The index is `η = s·(aᵀβ_h + o) + q₀ + bᵀβ_w` with two `β_w ≥ 0` whose Gaussian is centred
    /// between their bounds. The reference moves each point of a tensor rule over `β_w` to the
    /// nearest feasible one, by the four faces of a quadrant, and takes the normal law of
    /// `h | β_w` in closed form for the mean and by Simpson's rule for the spread.
    #[test]
    fn response_moments_beat_the_moment_matched_normal_2679() {
        let root = array![
            [0.30, 0.00, 0.00, 0.00],
            [0.10, 0.25, 0.00, 0.00],
            [0.22, 0.12, 0.26, 0.00],
            [0.18, 0.14, 0.10, 0.24],
        ];
        let ambient = root.dot(&root.t());
        let center = array![0.40, -0.10, 0.04, -0.09];
        let precision =
            ambient.cholesky(faer::Side::Lower).expect("definite").solve_mat(&Array2::eye(4));
        let constraints = LinearInequalityConstraints::new(
            array![[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            array![0.0, 0.0],
        )
        .expect("two bounds");
        let normals = ambient.dot(&constraints.a.t());
        let gram = constraints.a.dot(&normals);
        // The multipliers of the nearest point to one with these two values.
        let multipliers = |values: [f64; 2]| -> [f64; 2] {
            let det = gram[[0, 0]] * gram[[1, 1]] - gram[[0, 1]] * gram[[1, 0]];
            let both = [
                -(gram[[1, 1]] * values[0] - gram[[0, 1]] * values[1]) / det,
                -(gram[[0, 0]] * values[1] - gram[[1, 0]] * values[0]) / det,
            ];
            let first = [-values[0] / gram[[0, 0]], 0.0];
            let second = [0.0, -values[1] / gram[[1, 1]]];
            [[0.0, 0.0], first, second, both]
                .into_iter()
                .find(|held| {
                    (0..2).all(|row| {
                        let value =
                            values[row] + gram[[row, 0]] * held[0] + gram[[row, 1]] * held[1];
                        held[row] >= 0.0 && value >= -1e-12
                    })
                })
                .expect("one of the four faces holds the nearest point")
        };
        let mode = &center + &normals.dot(&Array1::from(multipliers([0.04, -0.09]).to_vec()));
        let law = ConstrainedPosteriorGeometry::new(constraints, mode, center.clone(), normals.clone())
            .expect("the law");
        let mean = law.posterior_mean().expect("its mean");
        let covariance = law.covariance(&ambient).expect("its covariance");
        let nodes = Nodes::moved(law, &ambient, precision, Gauge::identity(&[4])).expect("nodes");
        let moved = CoefficientLaw {
            mean: mean.clone(),
            covariance: covariance.clone(),
            nodes,
            passes: std::array::from_fn(|_| OnceLock::new()),
        };

        let (scale, q0, contrast) = (1.2, -0.7, array![1.2, 0.6, 0.35, 0.60]);
        let offsets = [0.2, -2.5, -4.5, -6.5];
        let survival = |eta: f64| normal_cdf(-eta);
        let index = |beta: &Array1<f64>| contrast.dot(beta) + scale * offsets[0] + q0;
        // `β_w = c_w + L z`, and the rest of the index given it.
        let factor = {
            let first = gram[[0, 0]].sqrt();
            let cross = gram[[1, 0]] / first;
            [[first, 0.0], [cross, (gram[[1, 1]] - cross * cross).sqrt()]]
        };
        // `(Σc)_w = L·v` makes `v` the regression of the index on `z`.
        let regression = {
            let along = contrast.dot(&normals);
            let first = along[0] / factor[0][0];
            [first, (along[1] - factor[1][0] * first) / factor[1][1]]
        };
        let rest = (contrast.dot(&ambient.dot(&contrast))
            - regression[0].powi(2)
            - regression[1].powi(2))
        .sqrt();
        let step = 0.04;
        let axis = || (-200..=200).map(|node| step * f64::from(node));
        let mut sums = [0.0; 3];
        for first in axis() {
            for second in axis() {
                let values = [
                    center[2] + factor[0][0] * first,
                    center[3] + factor[1][0] * first + factor[1][1] * second,
                ];
                let push = contrast.dot(&normals.dot(&Array1::from(multipliers(values).to_vec())));
                let eta = index(&center) + regression[0] * first + regression[1] * second + push;
                let mass = normal_pdf(first) * normal_pdf(second);
                sums[0] += mass;
                sums[1] += mass * survival(eta / (1.0 + rest * rest).sqrt());
                let square: f64 = (-40..=40)
                    .map(|node| 0.2 * f64::from(node))
                    .map(|z| 0.2 * normal_pdf(z) * survival(eta + rest * z).powi(2))
                    .sum();
                sums[2] += mass * square;
            }
        }
        let reference_mean = sums[1] / sums[0];
        let reference_sd = (sums[2] / sums[0] - reference_mean * reference_mean).sqrt();

        // The survival at each offset, then the two bounded coefficients themselves.
        let moments = |law: &CoefficientLaw| {
            let functionals = Functionals {
                scales: vec![FunctionalScale::Bounded; 6],
                banded: Vec::new(),
                level: 0.5,
                sums: Vec::new(),
            };
            law.integrate(1, &functionals, &|nodes| Ok(nodes.to_owned()), &|nodes, node, _, values| {
                let eta = contrast.dot(&nodes.row(node)) + q0;
                for (value, offset) in values.iter_mut().zip(offsets) {
                    *value = survival(eta + scale * offset);
                }
                values[4] = nodes[[node, 2]];
                values[5] = nodes[[node, 3]];
            })
            .expect("certified moments")
            .remove(0)
            .moments
        };
        let normal = moments(&normal_law(mean.clone(), covariance.clone()));
        let found = moments(&moved);
        let mean_error = |law: &[PosteriorMoment]| (law[0].mean() - reference_mean).abs();
        let sd_error = |law: &[PosteriorMoment]| (law[0].variance().sqrt() - reference_sd).abs();
        let certified = RELATIVE_ACCURACY * reference_sd;
        assert!(mean_error(&found) <= certified, "mean off by {:.3e}", mean_error(&found));
        assert!(sd_error(&found) <= certified, "sd off by {:.3e}", sd_error(&found));
        assert!(sd_error(&normal) > 2.0 * certified, "the normal is only {:.3e} off", sd_error(&normal));
        for (k, moment) in found[4..].iter().enumerate() {
            let sd = covariance[[2 + k, 2 + k]].sqrt();
            assert!((moment.mean() - mean[2 + k]).abs() <= 0.04 * sd);
            assert!((moment.variance().sqrt() - sd).abs() <= 0.04 * sd);
        }
        // The tail rows certify, and each is at least as sure to survive as the row before it.
        for pair in found[..4].windows(2) {
            assert!(pair[0].mean() < pair[1].mean() && pair[1].mean() <= 1.0);
        }
    }
}
