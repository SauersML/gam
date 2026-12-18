//! Where the whole of a subject's history puts the latent state at each of its nodes, and
//! the quadrature grids that follow it.
//!
//! A grid placed by the history *up to* a node resolves the density there, but the
//! likelihood reads that density where later events put the state. A run of events moves the
//! state by several spreads, into the wall that the compensators before them have cut. There
//! the grid has few points or none, and the next kernel reads a polynomial through values
//! that fall by hundreds between two nodes. With twelve events in one time unit at loadings
//! of 1 and 0.7, nine points an axis left the log-likelihood off by 0.046. On grids that
//! follow the whole history five points leave it off by 0.0009, and nine by 0.000004.
//!
//! The normalisers of the filter's nodes telescope, so an intermediate grid needs to hold
//! the mass that reaches the later nodes, and not the filtered mass at its own.
//!
//! The grids follow the Gaussian law of the whole path around its most likely value. The
//! atoms are Gaussian and every node's term is log-concave in the state, so there is one
//! most likely path. A Newton step towards it replaces each term by its quadratic at the
//! path so far and smooths the Gaussian chain exactly: Kalman's filter forward and the
//! Rauch-Tung-Striebel recursion back.

use crate::chain::{
    AtomTransition, Envelope, Grid, Readings, SourceGivenTarget, axis_order, covariance_factor,
    precision_factor, predicted_covariance, product, transposed,
};
use crate::cohort::{EventHistoryError, SubjectNodes};
use crate::marginal::{FilteredNode, SubjectInputs, centred_baseline, posterior_moments, transitions_across};
use crate::scalar::{Jet, add_real, exp};
use gam_math::jet_scalar::JetField;
use std::sync::Arc;

/// Newton steps to the most likely path. Each one is damped so that it raises the path's
/// density, and from far off it still moves a log-intensity by at least about 0.7. A
/// path that needs more starts from intensities beyond `e^700`.
const NEWTON_STEPS: usize = 1000;

/// The Gaussian law of the atoms at one node.
struct Law<S> {
    mean: Vec<S>,
    /// Atoms by atoms.
    covariance: Vec<S>,
}

/// What the most likely path reads of a subject.
struct History<'a, S> {
    nodes: &'a SubjectNodes,
    compensated: &'a [bool],
    /// The order in which a grid's axes take the atoms.
    axes: Vec<usize>,
    /// The first node's state before its own term.
    start: Law<S>,
    /// `transitions[n]` leads from node `n` to the next.
    transitions: Vec<Vec<AtomTransition<S>>>,
    /// The log-intensities at state zero, index `n * marks + d`.
    baselines: Vec<S>,
    loadings: Vec<S>,
    readings: Vec<Option<Readings<S>>>,
}

/// One grid per node of the subject, each where the whole history puts the state there, with
/// the Gaussian next to the density filtered up to that node.
///
/// The filter starts from the stationary law or, across `inputs.continuation_gap`, from the
/// filtered node `initial`. A jet carries the derivatives of the placement exactly, because
/// a Newton step from an exact value doubles the number of orders that are exact.
pub(crate) fn whole_history_grids<S: Jet>(
    inputs: &SubjectInputs<'_, S>,
    initial: Option<&FilteredNode<S>>,
    compensated: &[bool],
) -> Result<Vec<(Arc<Grid<S>>, Envelope<S>)>, EventHistoryError> {
    let (gh, nodes, atoms) = (inputs.gh, inputs.nodes, inputs.rates.len());
    let standard = Grid::standard(gh, axis_order(inputs.rates), &inputs.eta0[0]);
    if atoms == 0 {
        let envelope = standard.envelope();
        return Ok(vec![(Arc::new(standard), envelope); nodes.len()]);
    }
    let marks = nodes.counts.ncols();
    let zero = inputs.eta0[0].constant_like(0.0);
    let start = match initial {
        None => Law {
            mean: vec![zero.clone(); atoms],
            covariance: (0..atoms * atoms)
                .map(|at| zero.constant_like(if at / atoms == at % atoms { 1.0 } else { 0.0 }))
                .collect(),
        },
        Some(from) => {
            let transitions = transitions_across(inputs.rates, inputs.continuation_gap, inputs.time_scale)?;
            let (mean, covariance) = posterior_moments(&from.grid, &from.alpha, "the state a history goes on from")?;
            Law { mean: carried(&mean, &transitions), covariance: predicted_covariance(&covariance, &transitions) }
        }
    };
    let history = History {
        nodes,
        compensated,
        axes: standard.atoms.clone(),
        start,
        transitions: nodes
            .gaps
            .iter()
            .map(|&gap| transitions_across(inputs.rates, gap, inputs.time_scale))
            .collect::<Result<_, _>>()?,
        baselines: (0..nodes.len() * marks)
            .map(|at| {
                let d = at % marks;
                let loadings = &inputs.loadings[d * atoms..(d + 1) * atoms];
                centred_baseline(&inputs.eta0[at], loadings, inputs.log_normaliser.map(|m| &m[at]))
            })
            .collect(),
        loadings: inputs.loadings.to_vec(),
        readings: (0..nodes.len()).map(|n| inputs.readings_at(n)).collect(),
    };
    let mut path: Vec<Vec<S>> = history
        .values()
        .most_likely_path()?
        .iter()
        .map(|state| state.iter().map(|&z| zero.constant_like(z)).collect())
        .collect();
    for _ in 0..(S::ORDER + 1).next_power_of_two().trailing_zeros() {
        path = history.smoothed_around(&path).0.into_iter().map(|law| law.mean).collect();
    }
    let (laws, filtered) = history.smoothed_around(&path);
    let grids = laws.into_iter().map(|law| Arc::new(standard.at(gh, law.mean, &law.covariance)));
    Ok(grids.zip(filtered).collect())
}

/// `Φ m`: a mean across one gap.
fn carried<S: JetField>(mean: &[S], transitions: &[AtomTransition<S>]) -> Vec<S> {
    transitions.iter().zip(mean).map(|(t, m)| t.phi.mul(m)).collect()
}

/// `F Fᵀ`.
fn squared<S: JetField>(factor: &[S], width: usize) -> Vec<S> {
    product(factor, &transposed(factor, width), width)
}

/// `a + b`, entry by entry.
fn sum<S: JetField>(a: &[S], b: &[S]) -> Vec<S> {
    a.iter().zip(b).map(|(a, b)| a.add(b)).collect()
}

/// `a − b`, entry by entry.
fn difference<S: JetField>(a: &[S], b: &[S]) -> Vec<S> {
    a.iter().zip(b).map(|(a, b)| a.sub(b)).collect()
}

impl<'a, S: JetField> History<'a, S> {
    /// The same history without derivatives.
    fn values(&self) -> History<'a, f64> {
        let plain = |entries: &[S]| -> Vec<f64> { entries.iter().map(JetField::value).collect() };
        History {
            nodes: self.nodes,
            compensated: self.compensated,
            axes: self.axes.clone(),
            start: Law { mean: plain(&self.start.mean), covariance: plain(&self.start.covariance) },
            transitions: self
                .transitions
                .iter()
                .map(|gap| {
                    gap.iter()
                        .map(|t| AtomTransition { phi: t.phi.value(), innovation: t.innovation.value() })
                        .collect()
                })
                .collect(),
            baselines: plain(&self.baselines),
            loadings: plain(&self.loadings),
            readings: self
                .readings
                .iter()
                .map(|read| {
                    read.as_ref().map(|read| Readings {
                        residuals: plain(&read.residuals),
                        loadings: plain(&read.loadings),
                        constant: read.constant.value(),
                    })
                })
                .collect(),
        }
    }

    /// The slope of node `n`'s log-likelihood at `state` and its negative Hessian.
    fn quadratic(&self, n: usize, state: &[S]) -> (Vec<S>, Vec<S>) {
        let atoms = state.len();
        let zero = state[0].constant_like(0.0);
        let mut slope = vec![zero.clone(); atoms];
        let mut curvature = vec![zero.clone(); atoms * atoms];
        let mut along = |a: &[S], score: &S, information: &S| {
            for (k, a_k) in a.iter().enumerate() {
                slope[k] = slope[k].add(&a_k.mul(score));
                let weighted = a_k.mul(information);
                for (entry, a_j) in curvature[k * atoms..(k + 1) * atoms].iter_mut().zip(a) {
                    *entry = entry.add(&weighted.mul(a_j));
                }
            }
        };
        let at_state = |start: &S, a: &[S]| a.iter().zip(state).fold(start.clone(), |sum, (a, z)| sum.add(&a.mul(z)));
        let marks = self.compensated.len();
        for (d, a) in self.loadings.chunks_exact(atoms).enumerate() {
            let (count, exposure) = (self.nodes.counts[[n, d]], self.exposure(n, d));
            let rate = if exposure > 0.0 {
                exp(&add_real(&at_state(&self.baselines[n * marks + d], a), exposure.ln()))
            } else {
                zero.clone()
            };
            if count != 0.0 || exposure > 0.0 {
                along(a, &add_real(&rate.neg(), count), &rate);
            }
        }
        if let Some(read) = &self.readings[n] {
            for (residual, a) in read.residuals.iter().zip(read.loadings.chunks_exact(atoms)) {
                along(a, &residual.sub(&at_state(&zero, a)), &zero.constant_like(1.0));
            }
        }
        (slope, curvature)
    }

    /// The exposure of mark `d` that node `n`'s compensator counts.
    fn exposure(&self, n: usize, d: usize) -> f64 {
        if self.compensated[d] { self.nodes.exposures[[n, d]] } else { 0.0 }
    }

    /// Every node's law given the whole history, with each node's term replaced by its
    /// quadratic at `path`, and its law given only the history up to it. The means of the
    /// first are the path one Newton step on.
    fn smoothed_around(&self, path: &[Vec<S>]) -> (Vec<Law<S>>, Vec<Envelope<S>>) {
        let atoms = self.axes.len();
        // Every node's law given the history up to it: its mean and a factor of its covariance.
        let mut filtered: Vec<(Vec<S>, Vec<S>)> = Vec::with_capacity(path.len());
        for (n, state) in path.iter().enumerate() {
            let (mean, covariance) = match filtered.last() {
                None => (self.start.mean.clone(), self.start.covariance.clone()),
                Some((mean, factor)) => {
                    let transitions = &self.transitions[n - 1];
                    (carried(mean, transitions), predicted_covariance(&squared(factor, atoms), transitions))
                }
            };
            let factor = covariance_factor(&covariance, &self.axes);
            let (slope, curvature) = self.quadratic(n, state);
            // `I + Fᵀ H F`, the precision in the whitened coordinates of the prediction.
            let mut precision = product(&transposed(&factor, atoms), &product(&curvature, &factor, atoms), atoms);
            for c in 0..atoms {
                precision[c * atoms + c] = add_real(&precision[c * atoms + c], 1.0);
            }
            let factor = product(&factor, &precision_factor(&precision, atoms), atoms);
            // The quadratic's slope at the predicted mean.
            let pull = sum(&slope, &product(&curvature, &difference(state, &mean), atoms));
            let step = product(&factor, &product(&transposed(&factor, atoms), &pull, atoms), atoms);
            filtered.push((sum(&mean, &step), factor));
        }
        let mut laws: Vec<Law<S>> = Vec::with_capacity(path.len());
        for (n, (mean, factor)) in filtered.iter().enumerate().rev() {
            let law = match laws.last() {
                None => Law { mean: mean.clone(), covariance: squared(factor, atoms) },
                Some(next) => {
                    // `z | z' ~ N(m + J (z' − Φ m), C)`: `m_s = m + J (m'_s − Φ m)` and
                    // `V_s = C + J V'_s Jᵀ`.
                    let transitions = &self.transitions[n];
                    let given = SourceGivenTarget::new(factor, &self.axes, transitions);
                    let gain = product(factor, &given.gain, atoms);
                    let rest = product(factor, &given.factor, atoms);
                    let ahead = difference(&next.mean, &carried(mean, transitions));
                    let spread = product(&product(&gain, &next.covariance, atoms), &transposed(&gain, atoms), atoms);
                    Law {
                        mean: sum(mean, &product(&gain, &ahead, atoms)),
                        covariance: sum(&squared(&rest, atoms), &spread),
                    }
                }
            };
            laws.push(law);
        }
        laws.reverse();
        (laws, filtered.into_iter().map(|(centre, factor)| Envelope { centre, factor }).collect())
    }
}

impl History<'_, f64> {
    /// The most likely path given the whole history, one state per node.
    ///
    /// Along a step that changes no compensated log-intensity by more than `g`, the third
    /// derivative of the path's log-density is at most `g` times the second. The share
    /// `ln(1 + g)/g` of such a step always raises the density, and it tends to the full
    /// Newton step as `g` goes to zero.
    fn most_likely_path(&self) -> Result<Vec<Vec<f64>>, EventHistoryError> {
        let atoms = self.axes.len();
        let mut path = vec![vec![0.0; atoms]; self.nodes.len()];
        for _ in 0..NEWTON_STEPS {
            let (laws, _) = self.smoothed_around(&path);
            let steps: Vec<Vec<f64>> = laws.iter().zip(&path).map(|(law, state)| difference(&law.mean, state)).collect();
            let (mut growth, mut moved) = (0.0_f64, 0.0_f64);
            for (n, (step, law)) in steps.iter().zip(&laws).enumerate() {
                for (d, a) in self.loadings.chunks_exact(atoms).enumerate() {
                    if self.exposure(n, d) > 0.0 {
                        growth = growth.max(a.iter().zip(step).map(|(a, s)| a * s).sum::<f64>().abs());
                    }
                }
                for (k, s) in step.iter().enumerate() {
                    let spreads = s.abs() / law.covariance[k * atoms + k].sqrt();
                    if !spreads.is_finite() {
                        return Err(EventHistoryError::NumericalFailure {
                            reason: format!("node {n}: the most likely path moves by {spreads} spreads in one step"),
                        });
                    }
                    moved = moved.max(spreads);
                }
            }
            let share = if growth > 0.0 { growth.ln_1p() / growth } else { 1.0 };
            for (state, step) in path.iter_mut().zip(&steps) {
                state.iter_mut().zip(step).for_each(|(z, s)| *z += share * s);
            }
            if moved.max(growth) < 1e-8 {
                return Ok(path);
            }
        }
        Err(EventHistoryError::NumericalFailure {
            reason: format!("the most likely path of a history isn't found in {NEWTON_STEPS} steps"),
        })
    }
}
