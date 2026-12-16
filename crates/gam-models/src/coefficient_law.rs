//! The coefficient posterior of a fit as one law, and the certified posterior moments and
//! central bands of any functional of the coefficients under it.
//!
//! A fit reports one of these laws:
//!
//! | Law | When |
//! |---|---|
//! | `N(β̂, V)` | no inequality constraint is active |
//! | `N(β_unc, Σ)` truncated to the fit's cone | an active cone (gam#3575, gam#3038) |
//! | the equally weighted mixture of truncated node laws | the smoothing-corrected law of a cone fit (gam#3229) |
//! | exponential constraint normals beside a Gaussian face | the certified boundary-mode law (gam#979) |
//!
//! [`CoefficientLaw::of_fit`] selects it, and [`CoefficientLaw::integrate`] sums functionals over
//! it. Every node of its rule is a coefficient vector the fit admits, so a functional defined only
//! on the cone, as a hazard is, is never evaluated off it. The moment-matched normal has no such
//! property: a coefficient resting on its bound has mass on both sides of it there.

use std::sync::OnceLock;

use gam_linalg::roundoff::accumulation_growth;
use gam_math::probability::normal_logsf;
use gam_solve::constrained_posterior::{
    ConstrainedPosteriorJointRule, ConstrainedPosteriorMomentStatus,
};
use gam_solve::model_types::{EstimationError, InferenceCovarianceMode, UnifiedFitResult};
use ndarray::{Array1, Array2, ArrayView2};
use rayon::iter::{
    IndexedParallelIterator, IntoParallelIterator, IntoParallelRefIterator,
    IntoParallelRefMutIterator, ParallelIterator,
};

use crate::survival::location_scale::{
    TruncatedCoefficientDraws, build_node_coefficient_draws, build_truncated_coefficient_draws,
    factorize_psd_covariance, leading_first, replicate_standard_error,
};
use crate::survival::predict::PosteriorMoment;

/// The accuracy every integrated functional is certified to, as a fraction of its own posterior
/// standard deviation: the replicate standard error of its mean and of its standard deviation. For
/// the standard deviation of a probability in its tail see [`FunctionalScale::Bounded`].
/// For a band end of tail level `p` it is the replicate standard error of the level the end
/// attains, as a fraction of `sqrt(p(1 − p))`; at 95% that is a tail of 2.5% ± 0.16%. A hundredth
/// of the reported uncertainty is below what the uncertainty itself resolves.
pub(crate) const RELATIVE_ACCURACY: f64 = 1e-2;

/// Nodes per replicate lattice of the first pass, over all components: a starting point that the
/// certificate doubles from.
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

/// One equally weighted component of a [`CoefficientLaw`].
enum Component {
    /// `center + factor·z`.
    Normal {
        center: Array1<f64>,
        factor: Array2<f64>,
        rule: ConstrainedPosteriorJointRule,
    },
    Truncated(TruncatedCoefficientDraws),
    /// `mean + lift·(e − 1/rates) + factor·z` with independent `e_j ~ Exp(rates_j)`.
    Boundary {
        mean: Array1<f64>,
        lift: Array2<f64>,
        rates: Array1<f64>,
        factor: Array2<f64>,
        rule: ConstrainedPosteriorJointRule,
    },
}

/// A rule of `dimension` independent standard normals.
fn gaussian_rule(dimension: usize) -> Result<ConstrainedPosteriorJointRule, String> {
    ConstrainedPosteriorJointRule::new(&Array1::zeros(0), &Array2::zeros((0, 0)), &[], dimension)
}

impl Component {
    fn normal(center: Array1<f64>, covariance: &Array2<f64>) -> Result<Self, String> {
        let factor = leading_first(factorize_psd_covariance(covariance, "coefficient covariance")?);
        let rule = gaussian_rule(factor.ncols())?;
        Ok(Self::Normal {
            center,
            factor,
            rule,
        })
    }

    fn rule(&self) -> &ConstrainedPosteriorJointRule {
        match self {
            Self::Normal { rule, .. } | Self::Boundary { rule, .. } => rule,
            Self::Truncated(draws) => draws.rule(),
        }
    }

    /// The coefficient vector at one node, or `None` where the law has no density.
    fn coefficients(
        &self,
        normal_coordinates: &Array1<f64>,
        tangent: &[f64],
    ) -> Result<Option<Array1<f64>>, String> {
        let tangent_view = ndarray::ArrayView1::from(tangent);
        match self {
            Self::Normal { center, factor, .. } => Ok(Some(center + &factor.dot(&tangent_view))),
            Self::Truncated(draws) => {
                let coefficients = draws.coefficients(normal_coordinates, tangent)?;
                Ok(draws.inside_cone(&coefficients).then_some(coefficients))
            }
            Self::Boundary {
                mean,
                lift,
                rates,
                factor,
                ..
            } => {
                let (normals, face) = tangent_view.split_at(ndarray::Axis(0), rates.len());
                // `−log Φ̄(z)` is a unit exponential for standard normal `z`.
                let displacement = Array1::from_shape_fn(rates.len(), |j| {
                    (-normal_logsf(normals[j]) - 1.0) / rates[j]
                });
                Ok(Some(mean + &lift.dot(&displacement) + &factor.dot(&face)))
            }
        }
    }
}

/// The nodes one pass adds to one replicate lattice of one component.
struct NodeSet {
    log_weight: Vec<f64>,
    /// Nodes × coefficients.
    coefficients: Array2<f64>,
}

/// The law of the coefficients a prediction integrates, in the fit's reported coefficient frame.
pub struct CoefficientLaw {
    mean: Array1<f64>,
    covariance: Array2<f64>,
    components: Vec<Component>,
    /// The first [`CACHED_PASSES`] passes, each `component · replicates + replicate`.
    passes: [OnceLock<Result<Vec<NodeSet>, String>>; CACHED_PASSES],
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
        let components = match constrained {
            None => vec![Component::normal(mean.clone(), &covariance).map_err(invalid)?],
            Some((geometry, posterior)) => {
                let gauge = &geometry.coefficient_gauge;
                match (&posterior.moment_status, mode, posterior.smoothing_mixture()) {
                    (_, InferenceCovarianceMode::SmoothingCorrected, Some(mixture)) => {
                        mean = gauge.t_full.dot(mixture.mean()) + &gauge.affine_shift;
                        mixture
                            .node_laws(geometry.penalized_hessian.as_array().view(), posterior)
                            .map_err(invalid)?
                            .iter()
                            .map(|(ambient, node)| {
                                if let Some(draws) = build_node_coefficient_draws(fit, ambient, node)? {
                                    return Ok(Component::Truncated(draws));
                                }
                                let center = gauge.t_full.dot(node.unconstrained_center()?)
                                    + &gauge.affine_shift;
                                let raw = gauge.t_full.dot(ambient).dot(&gauge.t_full.t());
                                Component::normal(center, &raw)
                            })
                            .collect::<Result<Vec<_>, String>>()
                            .map_err(invalid)?
                    }
                    (
                        ConstrainedPosteriorMomentStatus::BoundaryApproximation {
                            approximation, ..
                        },
                        InferenceCovarianceMode::Conditional,
                        _,
                    ) => {
                        let face = gauge
                            .t_full
                            .dot(&approximation.face_covariance)
                            .dot(&gauge.t_full.t());
                        let factor = leading_first(
                            factorize_psd_covariance(&face, "boundary-mode face covariance")
                                .map_err(invalid)?,
                        );
                        let rates = approximation.certificate.rates.clone();
                        let rule = gaussian_rule(rates.len() + factor.ncols()).map_err(invalid)?;
                        vec![Component::Boundary {
                            mean: mean.clone(),
                            lift: gauge.t_full.dot(&approximation.lift),
                            rates,
                            factor,
                            rule,
                        }]
                    }
                    (_, _, _) => {
                        let truncated = posterior.correction().map_err(invalid)?.is_some();
                        match (truncated, mode) {
                            (false, _) => {
                                vec![Component::normal(mean.clone(), &covariance).map_err(invalid)?]
                            }
                            (true, InferenceCovarianceMode::Conditional) => {
                                let draws = build_truncated_coefficient_draws(fit, &covariance)
                                    .map_err(invalid)?
                                    .ok_or_else(|| {
                                        invalid(
                                            "the fit's truncation retains no constraint row"
                                                .to_string(),
                                        )
                                    })?;
                                vec![Component::Truncated(draws)]
                            }
                            (true, InferenceCovarianceMode::SmoothingCorrected) => {
                                return Err(invalid(match fit.smoothing_correction_absence() {
                                    Some(absence) => format!(
                                        "fit result does not contain a smoothing-corrected \
                                         constrained law: {absence}"
                                    ),
                                    None => "fit result does not contain a smoothing-corrected \
                                             constrained law"
                                        .to_string(),
                                }));
                            }
                        }
                    }
                }
            }
        };
        Ok(Self {
            mean,
            covariance,
            components,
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
        matches!(self.components.as_slice(), [Component::Normal { .. }])
    }

    fn replicates(&self) -> usize {
        self.components[0].rule().replicates()
    }

    /// Nodes per component and replicate after pass `pass`.
    fn nodes_after(&self, pass: usize) -> usize {
        INITIAL_NODES.div_ceil(self.components.len()).next_power_of_two() << pass
    }

    /// The nodes pass `pass` adds to `stratum`, one replicate lattice of one component.
    fn node_set(&self, pass: usize, stratum: usize) -> Result<NodeSet, String> {
        let first = if pass == 0 { 0 } else { self.nodes_after(pass - 1) };
        let last = self.nodes_after(pass);
        let replicates = self.replicates();
        let component = &self.components[stratum / replicates];
        let mut log_weight = Vec::with_capacity(last - first);
        let mut flat = Vec::with_capacity((last - first) * self.mean.len());
        component.rule().visit_nodes(
            stratum % replicates,
            first,
            last,
            |node_log_weight, normal_coordinates, tangent| {
                if let Some(beta) = component.coefficients(normal_coordinates, tangent)? {
                    log_weight.push(node_log_weight);
                    flat.extend(beta.iter().copied());
                }
                Ok(())
            },
        )?;
        let coefficients = Array2::from_shape_vec((log_weight.len(), self.mean.len()), flat)
            .map_err(|error| format!("coefficient node layout: {error}"))?;
        Ok(NodeSet {
            log_weight,
            coefficients,
        })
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
        let replicates = self.replicates();
        let strata = self.components.len() * replicates;
        let pending_moments: Vec<usize> = if with_moments { (0..width).collect() } else { Vec::new() };
        let mut states: Vec<RowState> = (0..rows)
            .map(|_| RowState {
                sums: vec![PosteriorMoment::EMPTY; strata * width],
                values: vec![Vec::new(); banded.len()],
                pending_moments: pending_moments.clone(),
                pending_bands: (0..banded.len()).collect(),
                out: IntegratedRow {
                    moments: vec![PosteriorMoment::EMPTY; pending_moments.len()],
                    bands: vec![(0.0, 0.0); banded.len()],
                },
            })
            .collect();
        // Every row reads the same nodes, so the weights are kept once.
        let mut weights = NodeWeights {
            log_scale: vec![f64::NEG_INFINITY; strata],
            nodes: Vec::new(),
        };
        let mut pass = 0usize;
        while states.iter().any(|state| !state.finished()) {
            let generated;
            let sets = match self.passes.get(pass) {
                // Built on one thread: a caller may integrate from inside a parallel loop, and a
                // worker that stole another of its iterations while it held this cell would wait
                // on itself.
                Some(cache) => cache
                    .get_or_init(|| (0..strata).map(|s| self.node_set(pass, s)).collect())
                    .as_ref()
                    .map_err(Clone::clone)?,
                None => {
                    generated = (0..strata)
                        .into_par_iter()
                        .map(|s| self.node_set(pass, s))
                        .collect::<Result<Vec<_>, String>>()?;
                    &generated
                }
            };
            let blocks: Vec<(usize, std::ops::Range<usize>)> = sets
                .iter()
                .enumerate()
                .flat_map(|(stratum, set)| {
                    let count = set.log_weight.len();
                    (0..count)
                        .step_by(NODE_BLOCK)
                        .map(move |start| (stratum, start..(start + NODE_BLOCK).min(count)))
                })
                .collect();
            for wave in blocks.chunks(rayon::current_num_threads()) {
                let prepared = wave
                    .into_par_iter()
                    .map(|(stratum, range)| {
                        tables(
                            sets[*stratum]
                                .coefficients
                                .slice(ndarray::s![range.clone(), ..]),
                        )
                    })
                    .collect::<Result<Vec<T>, String>>()?;
                let weighted: Vec<(usize, f64, Vec<f64>)> = wave
                    .iter()
                    .map(|(stratum, range)| {
                        let block = &sets[*stratum].log_weight[range.clone()];
                        let (rescale, weight) = weights.admit(*stratum, block);
                        (*stratum, rescale, weight)
                    })
                    .collect();
                states
                    .par_iter_mut()
                    .enumerate()
                    .filter(|(_, state)| !state.finished())
                    .for_each(|(row, state)| {
                        let pending: &RowState = state;
                        let sums: Vec<BlockSums> = prepared
                            .par_iter()
                            .zip(weighted.par_iter())
                            .map(|(table, (_, _, weight))| {
                                BlockSums::of(pending, width, banded, weight, |node, values| {
                                    evaluate(table, node, row, values)
                                })
                            })
                            .collect();
                        for (sums, (stratum, rescale, _)) in sums.into_iter().zip(&weighted) {
                            for (&functional, block) in state.pending_moments.iter().zip(sums.moments)
                            {
                                let kept = &mut state.sums[stratum * width + functional];
                                if *rescale != 1.0 {
                                    *kept = kept.scaled(*rescale);
                                }
                                kept.merge(1.0, block);
                            }
                            for (&band, block) in state.pending_bands.iter().zip(sums.values) {
                                state.values[band].extend(block);
                            }
                        }
                    });
            }
            if let Some(empty) = weights.log_scale.iter().position(|scale| !scale.is_finite()) {
                return Err(format!(
                    "coefficient law: replicate lattice {} of component {} accumulated no node \
                     inside the fit's cone",
                    empty % replicates,
                    empty / replicates
                ));
            }
            let node_weights =
                (!banded.is_empty()).then(|| weights.normalized(self.components.len()));
            let rounding = accumulation_growth(self.mean.len() + 2);
            let last_pass = strata * self.nodes_after(pass) >= MAXIMUM_NODES;
            states
                .par_iter_mut()
                .enumerate()
                .filter(|(_, state)| !state.finished())
                .try_for_each(|(row, state)| {
                    let (functional, error) = state
                        .certify(functionals, banded, replicates, node_weights.as_ref(), rounding)
                        .map_err(|reason| format!("coefficient law: row {row}: {reason}"))?;
                    if last_pass && !state.finished() {
                        return Err(format!(
                            "coefficient law: functional {functional} of row {row} did not \
                             certify: after {} nodes its replicate standard error is {error:.3e} \
                             of its posterior standard deviation, above {RELATIVE_ACCURACY:.1e}",
                            strata * self.nodes_after(pass),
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
        weights: &[f64],
        evaluate: impl Fn(usize, &mut [f64]),
    ) -> Self {
        let mut sums = Self {
            moments: vec![PosteriorMoment::EMPTY; row.pending_moments.len()],
            values: vec![Vec::with_capacity(weights.len()); row.pending_bands.len()],
        };
        let mut values = vec![0.0_f64; width];
        for (node, &weight) in weights.iter().enumerate() {
            evaluate(node, &mut values);
            for (moment, &functional) in sums.moments.iter_mut().zip(&row.pending_moments) {
                moment.merge(weight, PosteriorMoment::point(values[functional]));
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
    /// `stratum · width + functional`, each stratum on its own weight scale.
    sums: Vec<PosteriorMoment>,
    /// Each band's functional at every admitted node, until the band certifies.
    values: Vec<Vec<f64>>,
    /// The functionals whose moments are not certified yet.
    pending_moments: Vec<usize>,
    /// The bands that are not certified yet.
    pending_bands: Vec<usize>,
    out: IntegratedRow,
}

/// The weights of the nodes admitted so far. A stratum is one replicate lattice of one component.
struct NodeWeights {
    /// The largest log weight of each stratum, the scale its moments are kept on.
    log_scale: Vec<f64>,
    /// `(stratum, log weight)` in the order rows see the nodes.
    nodes: Vec<(usize, f64)>,
}

/// Every admitted node's share of the pooled law, and of its own replicate.
struct NormalizedWeights {
    replicate: Vec<usize>,
    weight: Vec<f64>,
}

impl NodeWeights {
    /// Admit a block of one stratum: the factor its kept sums are rescaled by, and the block's
    /// weights on the new scale.
    fn admit(&mut self, stratum: usize, block: &[f64]) -> (f64, Vec<f64>) {
        let before = self.log_scale[stratum];
        let scale = block.iter().copied().fold(before, f64::max);
        self.log_scale[stratum] = scale;
        self.nodes.extend(block.iter().map(|&log_weight| (stratum, log_weight)));
        let rescale = if before == scale { 1.0 } else { (before - scale).exp() };
        (rescale, block.iter().map(|log_weight| (log_weight - scale).exp()).collect())
    }

    /// Every component carries equal mass in every replicate, and each replicate sums to one.
    fn normalized(&self, components: usize) -> NormalizedWeights {
        let strata = self.log_scale.len();
        let replicates = strata / components;
        let mut mass = vec![0.0_f64; strata];
        for &(stratum, log_weight) in &self.nodes {
            mass[stratum] += (log_weight - self.log_scale[stratum]).exp();
        }
        NormalizedWeights {
            replicate: self.nodes.iter().map(|(stratum, _)| stratum % replicates).collect(),
            weight: self
                .nodes
                .iter()
                .map(|&(stratum, log_weight)| {
                    (log_weight - self.log_scale[stratum]).exp()
                        / (mass[stratum] * components as f64)
                })
                .collect(),
        }
    }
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
        replicates: usize,
        weights: Option<&NormalizedWeights>,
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
                self.pooled(functional, functionals.scales[functional], replicates, rounding);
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
        if let Some(weights) = weights {
            let mut pending = Vec::new();
            for band in std::mem::take(&mut self.pending_bands) {
                let (ends, error) = weighted_central_band(
                    &self.values[band],
                    weights,
                    replicates,
                    functionals.level,
                );
                if certified(banded[band], error) {
                    self.out.bands[band] = ends;
                    self.values[band] = Vec::new();
                } else {
                    pending.push(band);
                }
            }
            self.pending_bands = pending;
        }
        Ok(worst)
    }

    /// One functional's moments over all replicates, and the error of them that the spread between
    /// the replicates shows.
    fn pooled(
        &self,
        functional: usize,
        scale: FunctionalScale,
        replicates: usize,
        rounding: f64,
    ) -> (PosteriorMoment, f64) {
        let width = self.out.moments.len();
        let components = self.sums.len() / (width * replicates);
        let mut pooled = PosteriorMoment::EMPTY;
        let mut means = Vec::with_capacity(replicates);
        let mut deviations = Vec::with_capacity(replicates);
        for replicate in 0..replicates {
            let mut law = PosteriorMoment::EMPTY;
            for component in 0..components {
                let stratum = component * replicates + replicate;
                law.merge(1.0, self.sums[stratum * width + functional].normalized());
            }
            let law = law.normalized();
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

/// The central interval of the node law at `level`, and the larger replicate standard error of the
/// two levels its ends attain, as a fraction of `sqrt(p(1 − p))`.
///
/// Each end is the least node value whose cumulative share reaches its level, so it is a value the
/// functional attains.
fn weighted_central_band(
    values: &[f64],
    weights: &NormalizedWeights,
    replicates: usize,
    level: f64,
) -> ((f64, f64), f64) {
    let tail = 0.5 * (1.0 - level);
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_unstable_by(|&left, &right| values[left].total_cmp(&values[right]));
    let quantile = |probability: f64| {
        let mut cumulative = 0.0;
        for &node in &order {
            cumulative += weights.weight[node] / replicates as f64;
            if cumulative >= probability {
                return values[node];
            }
        }
        values[order[order.len() - 1]]
    };
    let ends = [quantile(tail), quantile(1.0 - tail)];
    let mut error = 0.0_f64;
    if ends[0] != ends[1] {
        for end in ends {
            let mut attained = vec![0.0_f64; replicates];
            for ((&value, &weight), &replicate) in
                values.iter().zip(&weights.weight).zip(&weights.replicate)
            {
                if value <= end {
                    attained[replicate] += weight;
                }
            }
            error = error.max(
                replicate_standard_error(&attained) / (tail * (1.0 - tail)).sqrt(),
            );
        }
    }
    ((ends[0], ends[1]), error)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn normal_law(mean: Array1<f64>, covariance: Array2<f64>) -> CoefficientLaw {
        let component = Component::normal(mean.clone(), &covariance).expect("normal component");
        CoefficientLaw {
            mean,
            covariance,
            components: vec![component],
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
}
