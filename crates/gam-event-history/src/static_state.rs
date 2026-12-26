//! Adaptive integration for genuinely static Gaussian frailties.
//!
//! A static factor's likelihood over a run of nodes depends on the state only
//! through [`Statistics`]. Two calculations read it, on different grids:
//! - The whole-history integral ([`filter`]) places one grid from the whole
//!   observed likelihood. The chronological updates on that grid telescope to
//!   the same integral for every event placement, so the pass's total and its
//!   final state are resolved. Its intermediate normalisers and densities are
//!   not: a grid that resolves the final posterior need not resolve the broad
//!   posterior of an early prefix, so those partial products are not filtering
//!   probabilities (#2962).
//! - The chronological predictive quantities ([`spells`]) are ratios of prefix
//!   integrals, each resolved on a grid placed from its own prefix, with the
//!   prior's absolute mass intact.

use crate::chain::{Grid, SplitDensity, log_standard_prior, log_sum_exp, precision_factor};
use crate::cohort::EventHistoryError;
use crate::marginal::{FilteredNode, Spell, SubjectInputs, centred_baseline, condition};
use crate::scalar::{add_real, div, exp, ln, sqrt};
use gam_linalg::roundoff::accumulation_growth;
use gam_math::jet_scalar::{JET_ORDER_CAP, JetField};
use std::sync::Arc;

/// Newton steps that carry every derivative order a jet holds from a converged
/// value: a step squares the error's order, so `k` steps from an exact value
/// are exact through order `2^k − 1`, and no jet is exact past
/// [`JET_ORDER_CAP`]. `⌈log₂(JET_ORDER_CAP + 1)⌉`.
const IMPLICIT_STEPS: usize = (JET_ORDER_CAP + 1).next_power_of_two().trailing_zeros() as usize;

fn failure(reason: &str) -> EventHistoryError {
    EventHistoryError::NumericalFailure { reason: reason.to_string() }
}

/// Whether every atom is a genuinely static frailty: a zero rate, whose
/// transition across any gap is the identity.
pub(crate) fn is_static<S: JetField>(rates: &[S]) -> bool {
    !rates.is_empty() && rates.iter().all(|r| r.value() == 0.0)
}

/// The static case of [`crate::marginal::forward_filter`]: every node is
/// conditioned on the one grid the pass starts with.
pub(crate) fn filter<S: JetField>(
    inputs: &SubjectInputs<'_, S>,
    initial: Option<&FilteredNode<S>>,
    compensated: &[bool],
    derivatives: bool,
    visit: &mut dyn FnMut(&Arc<FilteredNode<S>>),
) -> Result<(), EventHistoryError> {
    let (grid, mut log_predicted) = match initial {
        Some(from) => (Arc::clone(&from.grid), from.log_alpha.clone()),
        None => {
            let grid = posterior_grid(inputs, compensated)?;
            let log_prior = log_standard_prior(&grid, &inputs.eta0[0]);
            (Arc::new(grid), log_prior)
        }
    };
    for n in 0..inputs.nodes.len() {
        let likelihood = inputs.node_likelihood(&grid, n, compensated, derivatives);
        let state = condition(&grid, &log_predicted, &likelihood.ell, likelihood.shift, "static frailty")?;
        let next = state.log_alpha.clone();
        visit(&Arc::new(FilteredNode {
            grid: Arc::clone(&grid),
            transitions: Vec::new(),
            log_predicted,
            // No gap moves a static frailty, so no kernel ever reads a split.
            density: SplitDensity::whole(&grid, &state.log_alpha),
            log_alpha: state.log_alpha,
            alpha: state.alpha,
            log_normaliser: state.log_normaliser,
            likelihood,
        }));
        log_predicted = next;
    }
    Ok(())
}

/// The spells of a static factor's follow-up (see [`crate::marginal::spells`]).
/// With `Z` the integral `∫ φ L` over a prefix of nodes, a spell's survival is
/// `Z(before its end) / Z(through its start)`, and at an event the expected
/// intensity of mark `d` is `exp(η⁰_d − log M_d) Z_d / Z(before the event)`,
/// where `Z_d` adds one event of mark `d`. Every integral is placed and resolved
/// from its own prefix, so no later node enters a spell.
pub(crate) fn spells(inputs: &SubjectInputs<'_, f64>, compensated: &[bool]) -> Result<Vec<Spell>, EventHistoryError> {
    let nodes = inputs.nodes;
    let marks = nodes.counts.ncols();
    let atoms = inputs.rates.len();
    let mut statistics = Statistics::empty(inputs);
    let known = nodes.known_nodes();
    (0..known).for_each(|n| statistics.push(inputs, compensated, n));
    let mut opened = statistics.log_integral(inputs)?;
    let mut spells = Vec::new();
    let mut open = false;
    // `before − opened` is off by at most both integrals' bounds plus
    // `ε (|before| + |opened|)` for the subtraction.
    let spell = |node: usize, before: (f64, f64), opened: (f64, f64), intensities: Option<Vec<f64>>| Spell {
        node,
        log_survival: before.0 - opened.0,
        log_survival_roundoff: before.1 + opened.1 + f64::EPSILON * (before.0.abs() + opened.0.abs()),
        intensities,
    };
    // A reading's own density enters no survival: the spell's integrals close before
    // it and open again after it.
    let mut read = (0.0, 0.0);
    for n in known..nodes.len() {
        if nodes.only_reads(n) {
            let before = statistics.log_integral(inputs)?;
            statistics.push(inputs, compensated, n);
            let after = statistics.log_integral(inputs)?;
            read = (read.0 + after.0 - before.0, read.1 + after.1 + before.1);
            continue;
        }
        if !nodes.is_event(n) {
            statistics.push(inputs, compensated, n);
            open = true;
            continue;
        }
        let before = statistics.log_integral(inputs)?;
        let mut intensities = Vec::with_capacity(marks);
        for d in 0..marks {
            let base = centred_baseline(&inputs.eta0[n * marks + d], &inputs.loadings[d * atoms..(d + 1) * atoms],
                inputs.log_normaliser.map(|m| &m[n * marks + d]));
            intensities.push((base + statistics.with_event(inputs, d).log_integral(inputs)?.0 - before.0).exp());
        }
        spells.push(spell(n, before, (opened.0 + read.0, opened.1 + read.1), Some(intensities)));
        statistics.push(inputs, compensated, n);
        opened = statistics.log_integral(inputs)?;
        read = (0.0, 0.0);
        open = false;
    }
    if open {
        let opened = (opened.0 + read.0, opened.1 + read.1);
        spells.push(spell(nodes.len() - 1, statistics.log_integral(inputs)?, opened, None));
    }
    Ok(spells)
}

fn solve<S: JetField>(matrix: &[S], rhs: &[S]) -> Result<Vec<S>, EventHistoryError> {
    let n = rhs.len();
    let zero = rhs[0].constant_like(0.0);
    let mut lower = vec![zero.clone(); n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut value = matrix[i * n + j].clone();
            for k in 0..j { value = value.sub(&lower[i * n + k].mul(&lower[j * n + k])); }
            lower[i * n + j] = if i == j {
                if !(value.value().is_finite() && value.value() > 0.0) {
                    return Err(failure("static posterior precision is not positive definite"));
                }
                sqrt(&value)
            } else { div(&value, &lower[j * n + j]) };
        }
    }
    let mut out = rhs.to_vec();
    for i in 0..n {
        for j in 0..i { out[i] = out[i].sub(&lower[i * n + j].mul(&out[j])); }
        out[i] = div(&out[i], &lower[i * n + i]);
    }
    for i in (0..n).rev() {
        for j in i + 1..n { out[i] = out[i].sub(&lower[j * n + i].mul(&out[j])); }
        out[i] = div(&out[i], &lower[i * n + i]);
    }
    Ok(out)
}

/// What a static factor's prior and likelihood over a run of nodes depend on the
/// state through. Up to a constant, `ln φ L(z) = linear · z − ½ zᵀ precision z −
/// Σ_d exp(log_hazard_d + a_d · z)`. An event of mark `d` adds `a_d` to `linear`, a
/// reading `−½ (r − b · z)²` adds `r b` to it and `b bᵀ` to `precision`, which
/// starts as the prior's identity, and `log_hazard_d` is the log of
/// `Σ_n w_{nd} exp(η⁰_{nd} − log M_{nd})` over the nodes where mark `d` is
/// compensated and exposed. The constant moves no grid and cancels from every ratio
/// of integrals over the same events and readings.
#[derive(Clone)]
struct Statistics<S> {
    linear: Vec<S>,
    /// Row-major, atoms by atoms.
    precision: Vec<S>,
    log_hazards: Vec<Option<S>>,
}

/// `ln w_{nd} + η⁰_{nd} − log M_{nd}` when mark `d` is compensated and exposed
/// at node `n`.
fn hazard_term<S: JetField>(inputs: &SubjectInputs<'_, S>, compensated: &[bool], n: usize, d: usize) -> Option<S> {
    let marks = inputs.nodes.counts.ncols();
    let atoms = inputs.rates.len();
    let exposure = inputs.nodes.exposures[[n, d]];
    (compensated[d] && exposure > 0.0).then(|| add_real(&centred_baseline(&inputs.eta0[n * marks + d],
        &inputs.loadings[d * atoms..(d + 1) * atoms], inputs.log_normaliser.map(|m| &m[n * marks + d])), exposure.ln()))
}

impl<S: JetField> Statistics<S> {
    /// No nodes: the prior alone.
    fn empty(inputs: &SubjectInputs<'_, S>) -> Self {
        let atoms = inputs.rates.len();
        let entry = |at: usize| inputs.eta0[0].constant_like(if at % (atoms + 1) == 0 { 1.0 } else { 0.0 });
        Statistics {
            linear: vec![inputs.eta0[0].constant_like(0.0); atoms],
            precision: (0..atoms * atoms).map(entry).collect(),
            log_hazards: vec![None; inputs.nodes.counts.ncols()],
        }
    }

    /// Append the readings of node `n`.
    fn read(&mut self, inputs: &SubjectInputs<'_, S>, n: usize) {
        let atoms = inputs.rates.len();
        let Some(readings) = inputs.readings_at(n) else { return };
        for (residual, b) in readings.residuals.iter().zip(readings.loadings.chunks_exact(atoms)) {
            for k in 0..atoms {
                self.linear[k] = self.linear[k].add(&residual.mul(&b[k]));
                for j in 0..atoms {
                    self.precision[k * atoms + j] = self.precision[k * atoms + j].add(&b[k].mul(&b[j]));
                }
            }
        }
    }

    /// Every node of the history at once.
    fn whole(inputs: &SubjectInputs<'_, S>, compensated: &[bool]) -> Self {
        let atoms = inputs.rates.len();
        let mut statistics = Self::empty(inputs);
        for d in 0..inputs.nodes.counts.ncols() {
            let loadings = &inputs.loadings[d * atoms..(d + 1) * atoms];
            let mut terms = Vec::new();
            for n in 0..inputs.nodes.len() {
                for k in 0..atoms {
                    statistics.linear[k] = statistics.linear[k].add(&loadings[k].scale(inputs.nodes.counts[[n, d]]));
                }
                terms.extend(hazard_term(inputs, compensated, n, d));
            }
            if !terms.is_empty() {
                statistics.log_hazards[d] = Some(log_sum_exp(&terms));
            }
        }
        (0..inputs.nodes.len()).for_each(|n| statistics.read(inputs, n));
        statistics
    }

    /// Append node `n`.
    fn push(&mut self, inputs: &SubjectInputs<'_, S>, compensated: &[bool], n: usize) {
        let atoms = inputs.rates.len();
        self.read(inputs, n);
        for d in 0..inputs.nodes.counts.ncols() {
            for k in 0..atoms {
                self.linear[k] = self.linear[k].add(&inputs.loadings[d * atoms + k].scale(inputs.nodes.counts[[n, d]]));
            }
            if let Some(term) = hazard_term(inputs, compensated, n, d) {
                self.log_hazards[d] = Some(match self.log_hazards[d].take() {
                    Some(log_hazard) => log_sum_exp(&[log_hazard, term]),
                    None => term,
                });
            }
        }
    }

    /// The same nodes with one more event of mark `d`, which carries no exposure.
    fn with_event(&self, inputs: &SubjectInputs<'_, S>, d: usize) -> Self {
        let atoms = inputs.rates.len();
        let mut out = self.clone();
        for k in 0..atoms {
            out.linear[k] = out.linear[k].add(&inputs.loadings[d * atoms + k]);
        }
        out
    }

    /// `(precision z)_k`.
    fn pull<'a>(&self, k: usize, z: impl Fn(usize) -> &'a S) -> S
    where
        S: 'a,
    {
        let row = &self.precision[k * self.linear.len()..(k + 1) * self.linear.len()];
        row.iter().enumerate().fold(row[0].constant_like(0.0), |sum, (j, p)| sum.add(&p.mul(z(j))))
    }

    /// `ln φ L` at `z` up to a constant, with its gradient and its negative
    /// Hessian in `z`, for the loadings `loadings`.
    fn objective(&self, loadings: &[S], z: &[S]) -> (S, Vec<S>, Vec<S>) {
        let atoms = z.len();
        let mut value = z[0].constant_like(0.0);
        let mut gradient = self.linear.to_vec();
        let mut precision = self.precision.clone();
        for k in 0..atoms {
            let pull = self.pull(k, |j| &z[j]);
            value = value.add(&self.linear[k].mul(&z[k])).sub(&z[k].mul(&pull).scale(0.5));
            gradient[k] = gradient[k].sub(&pull);
        }
        for (d, log_hazard) in self.log_hazards.iter().enumerate() {
            if let Some(log_hazard) = log_hazard {
                let a = &loadings[d * atoms..(d + 1) * atoms];
                let log_rate = a.iter().zip(z).fold(log_hazard.clone(), |acc, (a, z)| acc.add(&a.mul(z)));
                let rate = exp(&log_rate);
                value = value.sub(&rate);
                for k in 0..atoms {
                    gradient[k] = gradient[k].sub(&rate.mul(&a[k]));
                    for j in 0..atoms {
                        precision[k * atoms + j] = precision[k * atoms + j].add(&rate.mul(&a[k]).mul(&a[j]));
                    }
                }
            }
        }
        (value, gradient, precision)
    }

    /// The rounding floor of every score component at `z`, given the negative
    /// Hessian `precision` there.
    ///
    /// Component `k` of the score is `linear_k − Σ_j precision_kj z_j − Σ_d rate_d
    /// a_dk`, a product and `marks + atoms + 1` terms accumulated in turn, so one
    /// evaluation rounds it by `γ_(marks+atoms+2)` of its terms' magnitudes. Each
    /// `rate_d` is `exp` of
    /// `log_hazard_d + a_d · z`, `2·atoms` operations whose absolute rounding
    /// `exp` turns into a relative one, plus the `exp` itself. And the point is
    /// held to one representable step in each coordinate, which moves the score
    /// by the precision row times that step. A Newton step from a score read to
    /// this floor lands within it of the mode (the landing point's own rounding
    /// is one more such step), and the score there is read with the same floor
    /// again, so a converged mode is held to twice one evaluation's floor.
    ///
    /// Relative rounding ends at the smallest normal number. A loading in the thirties puts
    /// the rate of a mark without events below it, so a score smaller than that is zero.
    fn score_floor(&self, loadings: &[S], z: &[S], precision: &[S]) -> Vec<f64> {
        let atoms = z.len();
        let summation = accumulation_growth(self.log_hazards.len() + atoms + 2);
        let exponent = accumulation_growth(2 * atoms + 1);
        (0..atoms)
            .map(|k| {
                let mut magnitude = self.linear[k].value().abs()
                    + (0..atoms).map(|j| (self.precision[k * atoms + j].value() * z[j].value()).abs()).sum::<f64>();
                let mut rate_rounding = 0.0;
                for (d, log_hazard) in self.log_hazards.iter().enumerate() {
                    if let Some(log_hazard) = log_hazard {
                        let a = &loadings[d * atoms..(d + 1) * atoms];
                        let (log_rate, spread) = a.iter().zip(z).fold(
                            (log_hazard.value(), log_hazard.value().abs()),
                            |(sum, spread), (a, z)| {
                                let term = a.value() * z.value();
                                (sum + term, spread + term.abs())
                            },
                        );
                        let term = log_rate.exp() * a[k].value().abs();
                        magnitude += term;
                        rate_rounding += term * (exponent * spread + f64::EPSILON);
                    }
                }
                let representable = f64::EPSILON
                    * (0..atoms)
                        .map(|j| precision[k * atoms + j].value().abs() * z[j].value().abs())
                        .sum::<f64>();
                2.0 * (summation * magnitude + rate_rounding + 2.0 * representable) + f64::MIN_POSITIVE
            })
            .collect()
    }

    /// The largest ratio of a score component to its rounding floor
    /// ([`Statistics::score_floor`]): at most one exactly at a resolved mode,
    /// and infinite for a score or floor that is not finite.
    fn score_excess(&self, loadings: &[S], z: &[S], gradient: &[S], precision: &[S]) -> f64 {
        let floor = self.score_floor(loadings, z, precision);
        gradient.iter().zip(&floor).fold(0.0, |excess, (g, floor)| {
            let g = g.value().abs();
            if !g.is_finite() || !floor.is_finite() {
                f64::INFINITY
            } else if g == 0.0 {
                excess
            } else {
                excess.max(g / floor)
            }
        })
    }

    /// The mode of `ln φ L`, from `start`, to the score's rounding floor.
    ///
    /// `ln φ L` is strictly concave (its negative Hessian is at least the prior's
    /// identity), so the Newton direction ascends. Each step
    /// is halved until it strictly raises the objective; the objective takes
    /// finitely many values, so this damped ascent ends, at the latest where
    /// no halving raises it before the halved step stops moving the point:
    /// there the gain left is below the objective's own rounding. Full Newton
    /// steps then carry the score to its rounding floor, each required to
    /// shrink it; one that does not before the floor is reached is a placement
    /// that did not converge, reported as such.
    fn ascend(&self, loadings: &[S], start: Vec<S>) -> Result<Vec<S>, EventHistoryError> {
        let mut means = start;
        'damped: loop {
            let (value, gradient, precision) = self.objective(loadings, &means);
            if !value.value().is_finite() {
                return Err(failure("static posterior grid placement met a non-finite objective"));
            }
            if self.score_excess(loadings, &means, &gradient, &precision) <= 1.0 {
                return Ok(means);
            }
            let step = solve(&precision, &gradient)?;
            if step.iter().any(|d| !d.value().is_finite()) {
                return Err(failure("static posterior grid placement met a non-finite Newton step"));
            }
            let mut scale = 1.0;
            loop {
                let next: Vec<S> = means.iter().zip(&step).map(|(z, d)| z.add(&d.scale(scale))).collect();
                if next.iter().zip(&means).all(|(next, z)| next.value() == z.value()) {
                    break 'damped;
                }
                let proposed = self.objective(loadings, &next).0.value();
                if proposed.is_finite() && proposed > value.value() {
                    means = next;
                    continue 'damped;
                }
                scale *= 0.5;
            }
        }
        let mut previous = f64::INFINITY;
        loop {
            let (_, gradient, precision) = self.objective(loadings, &means);
            let excess = self.score_excess(loadings, &means, &gradient, &precision);
            if excess <= 1.0 {
                return Ok(means);
            }
            if excess >= previous {
                return Err(failure(
                    "static posterior grid placement did not converge: Newton steps stopped shrinking the score above its rounding floor",
                ));
            }
            previous = excess;
            let step = solve(&precision, &gradient)?;
            means = means.iter().zip(&step).map(|(z, d)| z.add(d)).collect();
        }
    }

    /// The product grid at the mode of `φ L`, on the axes of its curvature.
    ///
    /// The mode is searched on the values alone. The coefficient channels then
    /// follow it by the implicit function theorem: from the converged value,
    /// [`IMPLICIT_STEPS`] Newton steps over `S`, each with the Hessian at the
    /// current jet, carry every channel. A search in `S` itself would need a
    /// jet-valued solve at each of its steps (#2965).
    fn place(&self, inputs: &SubjectInputs<'_, S>) -> Result<Grid<S>, EventHistoryError> {
        let like = &inputs.eta0[0];
        let values = Statistics {
            linear: self.linear.iter().map(JetField::value).collect(),
            precision: self.precision.iter().map(JetField::value).collect(),
            log_hazards: self.log_hazards.iter().map(|h| h.as_ref().map(JetField::value)).collect(),
        };
        let loadings: Vec<f64> = inputs.loadings.iter().map(JetField::value).collect();
        let mode = values.ascend(&loadings, vec![0.0; inputs.rates.len()])?;
        let start = mode.iter().map(|z| like.constant_like(*z)).collect();
        self.grid_at(inputs, self.implicit_steps(inputs.loadings, start, IMPLICIT_STEPS)?)
    }

    /// `steps` full Newton steps from the converged value `start`, each solving
    /// with the gradient and Hessian at the current jet, so every step squares
    /// the error's order in the channels.
    fn implicit_steps(&self, loadings: &[S], start: Vec<S>, steps: usize) -> Result<Vec<S>, EventHistoryError> {
        let mut means = start;
        for _ in 0..steps {
            let (_, gradient, precision) = self.objective(loadings, &means);
            let step = solve(&precision, &gradient)?;
            means = means.iter().zip(&step).map(|(z, d)| z.add(d)).collect();
        }
        Ok(means)
    }

    /// The grid centred at `means`, which must be the mode, with the covariance
    /// its curvature gives. The mode is held to the score's rounding floor
    /// ([`Statistics::score_floor`]), the resolution the placement reaches.
    fn grid_at(&self, inputs: &SubjectInputs<'_, S>, means: Vec<S>) -> Result<Grid<S>, EventHistoryError> {
        let atoms = inputs.rates.len();
        let like = &inputs.eta0[0];
        let (value, gradient, precision) = self.objective(inputs.loadings, &means);
        if !value.value().is_finite() || self.score_excess(inputs.loadings, &means, &gradient, &precision) > 1.0 {
            return Err(failure("static posterior grid placement has an unresolved score"));
        }
        Ok(Grid::new(inputs.gh, means, precision_factor(&precision, atoms), (0..atoms).collect(), like))
    }

    /// `ln ∫ (2π)^{−K/2} exp(linear · z − ½ zᵀ precision z − Σ_d exp(log_hazard_d + a_d · z)) dz`
    /// on the grid placed from these statistics, and the roundoff bound of its value
    /// (Higham, *Accuracy and Stability*, ch. 3), accumulated as it is formed:
    /// - A log term `t_i` is off by at most `ε m_i`, with `m_i` the summed
    ///   magnitudes of the operands and partial results it forms; a rate
    ///   `exp(r)` carries relative error `ε (1 + m_r)` from its exponent.
    /// - `u_i = exp(t_i − shift)` has relative error at most `ε r_i`, with
    ///   `r_i = 1 + m_i + |t_i| + |shift|`, and adding it to the partial sum
    ///   `s_i` adds `ε s_i`, so the sum is off by at most `Σ_i ε (u_i r_i + s_i)`.
    /// - The logarithm divides that by the sum, and restoring the shift adds
    ///   `ε (|ln s| + |shift|)`.
    fn log_integral(&self, inputs: &SubjectInputs<'_, S>) -> Result<(S, f64), EventHistoryError> {
        let grid = self.place(inputs)?;
        let atoms = grid.dimension();
        let half_log_tau = 0.5 * (2.0 * std::f64::consts::PI).ln();
        let (terms, magnitudes): (Vec<S>, Vec<f64>) = (0..grid.size()).map(|i| {
            let mut value = ln(&grid.weights[i]);
            let mut magnitude = value.value().abs();
            for k in 0..atoms {
                let z = grid.coordinate(i, k);
                let (linear, quadratic) = (self.linear[k].mul(z), z.mul(&self.pull(k, |j| grid.coordinate(i, j))).scale(0.5));
                value = add_real(&value.add(&linear).sub(&quadratic), -half_log_tau);
                let pulled: f64 = (0..atoms)
                    .map(|j| (self.precision[k * atoms + j].value() * grid.coordinate(i, j).value()).abs())
                    .sum();
                magnitude += linear.value().abs() + atoms as f64 * (z.value() * pulled).abs() + half_log_tau + value.value().abs();
            }
            for (d, log_hazard) in self.log_hazards.iter().enumerate() {
                if let Some(log_hazard) = log_hazard {
                    let mut exponent = log_hazard.value().abs();
                    let log_rate = (0..atoms).fold(log_hazard.clone(), |acc, k| {
                        let step = acc.add(&inputs.loadings[d * atoms + k].mul(grid.coordinate(i, k)));
                        exponent += step.value().abs()
                            + (inputs.loadings[d * atoms + k].value() * grid.coordinate(i, k).value()).abs();
                        step
                    });
                    let rate = exp(&log_rate);
                    value = value.sub(&rate);
                    magnitude += rate.value() * (1.0 + exponent) + value.value().abs();
                }
            }
            (value, magnitude)
        }).unzip();
        let shift = terms.iter().map(|t| t.value()).fold(f64::NEG_INFINITY, f64::max);
        let (mut sum, mut error) = (0.0_f64, 0.0_f64);
        for (t, magnitude) in terms.iter().zip(&magnitudes) {
            let u = (t.value() - shift).exp();
            sum += u;
            error += f64::EPSILON * (u * (1.0 + magnitude + t.value().abs() + shift.abs()) + sum);
        }
        let value = log_sum_exp(&terms);
        let roundoff = error / sum + f64::EPSILON * (sum.ln().abs() + shift.abs());
        Ok((value, roundoff))
    }
}

pub(crate) fn posterior_grid<S: JetField>(
    inputs: &SubjectInputs<'_, S>, compensated: &[bool],
) -> Result<Grid<S>, EventHistoryError> {
    Statistics::whole(inputs, compensated).place(inputs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chain::GaussHermite;
    use crate::cohort::{CovariateSegment, Event, EventHistoryCohort, MarkKind, SubjectHistory, expand_nodes};
    use crate::marginal::spells;
    use ndarray::Array2;

    /// The first event of the #2962 fixture; the later ones follow 0.05 apart.
    const FIRST: f64 = 0.0005;

    /// The fit's Gauss-Hermite order and the two orders its certificate steps
    /// to, `2G − 1`.
    const ORDERS: [usize; 3] = [9, 17, 33];

    fn event_time(k: usize) -> f64 {
        FIRST + 0.05 * k as f64
    }

    /// The fixture's first `events` events, all of mark 0, followed to `exit`.
    fn history(events: usize, exit: f64) -> SubjectHistory {
        SubjectHistory {
            readings: Vec::new(),
            id: "2962".to_string(),
            entry: 0.0,
            history_start: None,
            exit,
            events: (0..events).map(|k| Event { time: event_time(k), mark: 0 }).collect(),
            segments: vec![CovariateSegment { start: 0.0, row: 0 }],
        }
    }

    /// Every spell's PIT and mark probabilities as `predictive_pit` reads them:
    /// one static standard-normal factor, marks `(η⁰_d, a_d)` at rate
    /// `exp(η⁰_d − a_d²/2 + a_d z)`, no risk-set normaliser.
    fn native(marks: &[(f64, f64)], subject: SubjectHistory, order: usize) -> Vec<(f64, Vec<f64>)> {
        let count = marks.len();
        let cohort = EventHistoryCohort {
            mark_names: (0..count).map(|d| format!("m{d}")).collect(),
            mark_kinds: vec![MarkKind::Recurrent; count],
            covariate_names: Vec::new(),
            covariate_levels: Vec::new(),
            covariates: Array2::zeros((1, 0)),
            subjects: vec![subject],
        };
        let nodes = expand_nodes(&cohort, 9, 0).expect("nodes");
        let subject = &nodes.subjects[0];
        let eta0: Vec<f64> = marks.iter().map(|m| m.0).cycle().take(subject.len() * count).collect();
        let loadings: Vec<f64> = marks.iter().map(|m| m.1).collect();
        let gh = GaussHermite::new(order).expect("rule");
        let inputs = SubjectInputs {
            log_noise: &[],
            nodes: subject,
            eta0: &eta0,
            loadings: &loadings,
            rates: &[0.0],
            time_scale: 1.0,
            gh: &gh,
            continuation_gap: 0.0,
            log_normaliser: None,
        };
        spells(&inputs, &vec![true; count])
            .expect("spells")
            .into_iter()
            .map(|spell| {
                // The survival is at most one to within the roundoff the spell
                // carries, and that bound is a finite positive charge.
                assert!(spell.log_survival_roundoff.is_finite() && spell.log_survival_roundoff > 0.0,
                    "spell at node {}: log survival roundoff {}", spell.node, spell.log_survival_roundoff);
                assert!(spell.log_survival <= spell.log_survival_roundoff,
                    "spell at node {}: log survival {} above its roundoff {}", spell.node, spell.log_survival,
                    spell.log_survival_roundoff);
                let probabilities = spell.intensities.map_or_else(Vec::new, |intensities| {
                    let total: f64 = intensities.iter().sum();
                    intensities.iter().map(|v| v / total).collect()
                });
                (-spell.log_survival.exp_m1(), probabilities)
            })
            .collect()
    }

    /// Every spell at each order in [`ORDERS`], from the fixture's first
    /// `events` events followed to `exit`.
    fn at_orders(marks: &[(f64, f64)], events: usize, exit: f64) -> Vec<Vec<(f64, Vec<f64>)>> {
        ORDERS.iter().map(|&order| native(marks, history(events, exit), order)).collect()
    }

    /// A value at the orders in [`ORDERS`] against `exact`: at the top order within the last
    /// refinement change, at the fit's order within both changes. Each bounds that order's error
    /// where a refinement doesn't grow it.
    fn assert_resolved(what: &str, values: [f64; 3], exact: f64) {
        let first = (values[0] - values[1]).abs();
        let last = (values[1] - values[2]).abs();
        for (order, value, bar) in [(33, values[2], last), (9, values[0], first + 2.0 * last)] {
            assert!((value - exact).abs() <= bar + 1e-11, "{what} at order {order}: {value:e} vs {exact:e}, bar {bar:e}");
        }
    }

    /// `ln ∫ exp(f(z)) dz` by the trapezoidal rule. The integrands are entire and fall at least like
    /// a Gaussian, so at this step the rule's error is below rounding.
    fn log_integral(f: impl Fn(f64) -> f64) -> f64 {
        let step = 0.01_f64;
        let terms: Vec<f64> = (-1400..=1400).map(|i| f(step * f64::from(i))).collect();
        let top = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        top + (step * terms.iter().map(|t| (t - top).exp()).sum::<f64>()).ln()
    }

    /// The spell over `(start, end]` after `events` events of mark 0, by integration over the
    /// factor: its PIT and the mark probabilities at `end`.
    fn exact_spell(marks: &[(f64, f64)], events: usize, start: f64, end: f64) -> (f64, Vec<f64>) {
        let log_rate = |d: usize, z: f64| marks[d].0 - 0.5 * marks[d].1 * marks[d].1 + marks[d].1 * z;
        let survived = |exposure: f64, z: f64| {
            let rate: f64 = (0..marks.len()).map(|d| log_rate(d, z).exp()).sum();
            -0.5 * z * z + events as f64 * log_rate(0, z) - exposure * rate
        };
        let opened = log_integral(|z| survived(start, z));
        let closed = log_integral(|z| survived(end, z));
        let intensities: Vec<f64> = (0..marks.len())
            .map(|d| (log_integral(|z| survived(end, z) + log_rate(d, z)) - closed).exp())
            .collect();
        let total: f64 = intensities.iter().sum();
        (-(closed - opened).exp_m1(), intensities.iter().map(|v| v / total).collect())
    }

    /// One static factor and a recurrent mark at rate `20 exp(z − ½)`, twenty events in a unit
    /// window; then the same with a mark that never fires, so that the mark probabilities aren't
    /// all one. A spell of the full history is, bit for bit, the spell of the history known at its
    /// end, and of that history censored at 1. It also agrees with integration over the factor.
    #[test]
    fn static_spells_do_not_depend_on_later_history_2962() {
        let one = [(20.0_f64.ln(), 1.0)];
        let two = [(20.0_f64.ln(), 1.0), (0.0, -1.0)];
        for marks in [&one[..], &two[..]] {
            let full = at_orders(marks, 20, 1.0);
            assert!(full.iter().all(|order| order.len() == 21), "twenty event spells and the censored tail");
            for k in 0..21 {
                let start = if k == 0 { 0.0 } else { event_time(k - 1) };
                let end = if k == 20 { 1.0 } else { event_time(k) };
                let what = format!("{} marks, spell {k}", marks.len());
                let (pit, probabilities) = exact_spell(marks, k, start, end);
                assert_resolved(&format!("{what}: PIT"), [full[0][k].0, full[1][k].0, full[2][k].0], pit);
                for d in 0..full[0][k].1.len() {
                    let values = [full[0][k].1[d], full[1][k].1[d], full[2][k].1[d]];
                    assert_resolved(&format!("{what}: mark {d}"), values, probabilities[d]);
                }
                if k < 20 {
                    for exit in [end, 1.0] {
                        for (ours, known) in full.iter().zip(at_orders(marks, k + 1, exit)) {
                            assert_eq!(ours[k], known[k], "{what}, known until {exit}");
                        }
                    }
                }
            }
        }
    }

    /// The mode is searched on the values alone, and [`IMPLICIT_STEPS`] Newton steps carry every
    /// derivative a jet holds by the implicit function theorem (#2965). So at the placed mode one
    /// more Newton step moves no channel. A step fewer leaves the order-4 channel unconverged.
    #[test]
    fn placement_carries_every_jet_order_by_the_implicit_function_2965() {
        use crate::cohort::SubjectNodes;
        use crate::scalar::Rows;
        type Jet = Rows<Rows<Rows<Rows<f64, 1>, 1>, 1>, 1>;
        fn channels(x: &Jet) -> Vec<f64> {
            let mut out = Vec::with_capacity(16);
            for a in [&x.base, &x.rows[0]] {
                for b in [&a.base, &a.rows[0]] {
                    for c in [&b.base, &b.rows[0]] {
                        out.extend([c.base, c.rows[0]]);
                    }
                }
            }
            out
        }
        // Coefficient `q` seeded at every level whose direction is `q`: the
        // order-4 channel is `∂⁴/∂a₀² ∂a₁ ∂η⁰`.
        let directions = [0usize, 1, 2, 0];
        let seed = |value: f64, q: usize| -> Jet {
            let t = |level: usize| [f64::from(directions[level] == q)];
            Rows::seed(Rows::seed(Rows::seed(Rows::seed(value, t(3)), t(2)), t(1)), t(0))
        };
        let times = [0.0, 0.25, 0.5, 0.75, 1.0];
        let events = [0.0, 1.0, 0.0, 1.0, 1.0];
        let n_nodes = times.len();
        let nodes = SubjectNodes {
            first_row: 0,
            times: times.to_vec(),
            gaps: times.windows(2).map(|w| w[1] - w[0]).collect(),
            weights: vec![0.2; n_nodes],
            exposures: Array2::from_elem((n_nodes, 1), 0.2),
            counts: Array2::from_shape_fn((n_nodes, 1), |(n, _)| events[n]),
            covariate_rows: vec![0; n_nodes],
            readings: vec![Vec::new(); n_nodes],
            known: None,
        };
        let gh = GaussHermite::new(9).unwrap();
        let eta0: Vec<Jet> = times.iter().map(|t| seed(-0.3 + 0.2 * t, 2)).collect();
        let loadings = [seed(0.8, 0), seed(0.5, 1)];
        let rates = [seed(0.0, 3), seed(0.0, 3)];
        let inputs = SubjectInputs {
            log_noise: &[],
            nodes: &nodes, eta0: &eta0, loadings: &loadings, rates: &rates, time_scale: 1.0, gh: &gh,
            continuation_gap: 0.0, log_normaliser: None,
        };
        let statistics = Statistics::whole(&inputs, &[true]);
        let grid = statistics.place(&inputs).unwrap();
        let (_, gradient, precision) = statistics.objective(inputs.loadings, &grid.centre);
        let step = solve(&precision, &gradient).unwrap();
        for (k, (mean, step)) in grid.centre.iter().zip(&step).enumerate() {
            for (c, (at, moved)) in channels(mean).into_iter().zip(channels(step)).enumerate() {
                assert!(moved.abs() <= 1e-10 * (1.0 + at.abs()), "atom {k} channel {c:04b}: {at:e} moves by {moved:e}");
            }
        }
    }
}
