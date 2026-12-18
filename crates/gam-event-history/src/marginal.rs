//! Marginal likelihood of one subject's event history over its latent chain, with its
//! node scores and its Hessian in the coefficients its node terms read: the per-mark
//! coefficients `β_d` (through the design rows of its nodes), the loadings `a` and the log
//! noise scales. A rate enters through the gaps, and its row of the Hessian is the change of
//! the computed slope (`super::family`).
//!
//! The log-intensity of mark `d` at a node is
//!
//! ```text
//! η_d(z) = η⁰_d − ½ Σ_k a_{dk}² + Σ_k a_{dk} z_k
//! ```
//!
//! The atoms are stationary and standard at every time, so
//! `E_z exp(Σ_k a_{dk} z_k) = exp(½ Σ_k a_{dk}²)` and the shift cancels it:
//! `exp(η⁰_d)` is the population-average intensity whatever the loadings, and the latent
//! term is the individual deviation from it. Without the shift, more heterogeneity would
//! raise the population rate unless the baseline moved to compensate.
//!
//! A measured mark is a reading of the state instead of a rate: its value at a node
//! is `y = η⁰_d + a_d · z + σ_d ε` with standard normal `ε`, whose mean over the
//! atoms is `η⁰_d` without a shift. Its node term is Gaussian in the state, and the
//! grids and kernels integrate it exactly ([`super::chain::Readings`]).
//!
//! The chain is marginalised by forward filtering on the adaptive product Gauss-Hermite
//! grid of [`super::chain`]. Derivatives come from two identities that hold for any
//! latent-variable model with the complete-data log-likelihood `L_c`:
//!
//! ```text
//! ∂ℓ/∂θ     = E[∂L_c/∂θ | y]                                   (Fisher)
//! ∂²ℓ/∂θ∂θᵀ = E[∂²L_c/∂θ∂θᵀ | y] + Cov(∂L_c/∂θ | y)             (Louis)
//! ```
//!
//! The covariance is of the complete-data score `g = Σ_n v_n(z_n)`. Its second moment is
//! accumulated in one forward sweep. Given `z_m`, the past of the chain is independent of
//! the data after `m`, so the running conditional expectation
//! `C_m(z) = E[Σ_{n<m} v_n | z_m = z, y_{≤m}]` is enough to form
//! `E[(Σ_{n<m} v_n) v_mᵀ | y]` as an expectation under the smoothed marginal at `m`. It
//! moves forward through the transition kernel of the filter, under the kernel's
//! normalised inner weights ([`ForwardKernel`]):
//! `C_{m+1}(z') = E[C_m(z) + v_m(z) | z_{m+1} = z', y_{≤m}]`.
//! Nothing of size `S × S` is stored per gap and no pair table over nodes is formed: the
//! work on the grids is linear in the node count and in the coefficient count, and the
//! Hessian is assembled in coefficient space.
//!
//! Every function the sweep carries is bounded: a score or a smoothed conditional
//! expectation. The Hessian is Louis' identity evaluated by the same quadrature as the
//! value, so it agrees with the second derivative of the computed value to the quadrature
//! error the fit's certificate bounds. The gradient the inner Newton uses is the exact
//! derivative of the computed value (see [`super::family`]).

use super::chain::{
    AtomTransition, BackwardKernel, FactorMark, ForwardKernel, GaussHermite, Grid, LogFactor, Readings,
    SourceGivenTarget, SplitDensity, axis_order, covariance_factor, log_standard_prior, log_sum_exp,
    log_sums_exp, predicted_covariance, product, stands_still, transposed,
};
use super::cohort::{EventHistoryError, SubjectNodes};
use super::scalar::{Jet, add_real, exp, ln, square};
use gam_math::jet_scalar::JetField;
use gam_math::roundoff::accumulation_growth;
use ndarray::ArrayView2;
use std::sync::Arc;

/// Everything one subject's marginal needs, in the caller's scalar type.
pub(crate) struct SubjectInputs<'a, S> {
    pub nodes: &'a SubjectNodes,
    /// Population node log-intensities `η⁰`, index `n * marks + d`.
    pub eta0: &'a [S],
    /// Loadings, index `d * atoms + k`.
    pub loadings: &'a [S],
    /// The dimensionless rate `ν = rate · time_scale` per atom, the coefficient the fit
    /// carries. Near zero the likelihood is smooth in it with finite curvature, where its
    /// logarithm would be flat: a static frailty is a wall the coefficient can sit on, not
    /// a plateau it runs along.
    pub rates: &'a [S],
    pub time_scale: f64,
    pub gh: &'a GaussHermite,
    /// Elapsed time between a supplied filtered state and the first node;
    /// zero unless [`forward_filter`] continues from an earlier state.
    pub continuation_gap: f64,
    /// The risk-set normaliser `log M_d(t)` at every node, index `n * marks + d`; `None`
    /// centres on the stationary prior ([`centred_baseline`]).
    pub log_normaliser: Option<&'a [S]>,
    /// Every measured mark, in mark order, with the log `ln σ_d` of its noise scale.
    pub log_noise: &'a [(usize, S)],
}

impl<S: JetField> SubjectInputs<'_, S> {
    /// The slot of the measured mark `d` in `log_noise`.
    fn noise_slot(&self, d: usize) -> usize {
        self.log_noise
            .iter()
            .position(|(mark, _)| *mark == d)
            .expect("only a measured mark is read, and every one has a noise scale")
    }

    /// Node `n`'s likelihood pieces on `grid`, with the compensators of the
    /// `compensated` marks.
    pub fn node_likelihood(&self, grid: &Grid<S>, n: usize, compensated: &[bool], derivatives: bool) -> NodeLikelihood<S> {
        let mut node = self.count_likelihood(grid, n, compensated, derivatives);
        if let Some(readings) = self.readings_at(n) {
            self.read(&mut node, readings, grid, n, derivatives);
        }
        node
    }

    /// The readings of node `n`, each divided by its noise scale.
    pub fn readings_at(&self, n: usize) -> Option<Readings<S>> {
        let read = &self.nodes.readings[n];
        let (marks, atoms) = (self.nodes.counts.ncols(), self.rates.len());
        let mut constant = self.eta0[0].constant_like(-0.5 * read.len() as f64 * (2.0 * std::f64::consts::PI).ln());
        let mut residuals = Vec::with_capacity(read.len());
        let mut loadings = Vec::with_capacity(read.len() * atoms);
        for &(d, value) in read {
            let log_noise = &self.log_noise[self.noise_slot(d)].1;
            let root_precision = exp(&log_noise.neg());
            residuals.push(add_real(&self.eta0[n * marks + d].neg(), value).mul(&root_precision));
            loadings.extend(self.loadings[d * atoms..(d + 1) * atoms].iter().map(|a| a.mul(&root_precision)));
            constant = constant.sub(log_noise);
        }
        (!read.is_empty()).then_some(Readings { residuals, loadings, constant })
    }

    /// Adds node `n`'s `readings` to its likelihood pieces on `grid`.
    fn read(&self, node: &mut NodeLikelihood<S>, readings: Readings<S>, grid: &Grid<S>, n: usize, derivatives: bool) {
        let size = grid.size();
        let rules = grid.rules();
        let states = grid.states(&rules);
        let zero = self.eta0[0].constant_like(0.0);
        let differentiated = if derivatives { self.nodes.readings[n].as_slice() } else { &[] };
        for (r, &(d, _)) in differentiated.iter().enumerate() {
            let slot = self.noise_slot(d);
            let root_precision = exp(&self.log_noise[slot].1.neg());
            let precision = square(&root_precision);
            let at = node.noise.iter().position(|noise| noise.slot == slot).unwrap_or_else(|| {
                let zeros = || vec![zero.clone(); size];
                node.noise.push(NoiseTerms { slot, mark: d, score: zeros(), mixed: zeros(), curvature: zeros() });
                node.noise.len() - 1
            });
            let noise = &mut node.noise[at];
            for (i, error) in readings.remainders(r, &states).enumerate() {
                let (scaled, squared) = (error.mul(&root_precision), square(&error));
                node.score[d * size + i] = node.score[d * size + i].add(&scaled);
                node.curvature[d * size + i] = node.curvature[d * size + i].add(&precision);
                noise.score[i] = noise.score[i].add(&add_real(&squared, -1.0));
                noise.mixed[i] = noise.mixed[i].add(&scaled.scale(2.0));
                noise.curvature[i] = noise.curvature[i].add(&squared.scale(2.0));
            }
            node.informative[d] = true;
        }
        let values = readings.log_likelihood(&states);
        for (ell, value) in node.ell.iter_mut().zip(&values) {
            *ell = ell.add(value);
        }
        node.shift = node.ell.iter().map(|v| v.value()).fold(f64::NEG_INFINITY, f64::max);
        node.read = Some((readings, values));
    }

    fn count_likelihood(&self, grid: &Grid<S>, n: usize, compensated: &[bool], derivatives: bool) -> NodeLikelihood<S> {
        let marks = self.nodes.counts.ncols();
        let row = n * marks..(n + 1) * marks;
        node_likelihood(
            grid,
            &self.eta0[row.clone()],
            self.loadings,
            &self.nodes.counts.row(n).to_vec(),
            &self.nodes.exposure_row(n),
            Some(compensated),
            self.log_normaliser.map(|m| &m[row]),
            marks,
            self.rates.len(),
            derivatives,
        )
    }
}

/// The coefficients a subject's derivatives are taken in: every mark's block in
/// mark order, then the loadings (`marks × atoms`), then the log noise scales of
/// [`SubjectInputs::log_noise`].
pub(crate) struct Coefficients<'a, S> {
    /// Per mark, the design rows of this subject's nodes (`n × p_d`).
    pub designs: &'a [ArrayView2<'a, f64>],
    /// `∂ log M_d/∂θ_q` at every node, index `(n * marks + d) * total + q` over
    /// all `total` coefficients; given with [`SubjectInputs::log_normaliser`].
    pub normaliser_slopes: Option<&'a [S]>,
}

/// Marginal log-likelihood and what [`Evaluation::Derivatives`] adds to it, empty when not
/// requested. The gradient is not among it: a fit takes it from an evaluation in jets.
pub(crate) struct SubjectOutput<S> {
    pub loglik: S,
    /// Row-major `P × P` log-likelihood Hessian in [`Coefficients`]. Under a reference
    /// population's normaliser it lacks `−Σ_{n,d} E[s_{nd} | y] ∂²log M_{nd}`,
    /// which [`Self::scores`] and the reference law give.
    pub hessian: Vec<S>,
    /// The posterior mean `E[y − w e^η | y]` of every node's score in the
    /// log-intensity, index `n * marks + d`: zero for a measured mark, which has none.
    pub scores: Vec<S>,
}

/// What [`subject_marginal`] evaluates.
pub(crate) enum Evaluation<'a, S> {
    /// The marginal log-likelihood alone.
    Value,
    /// The log-likelihood with its node scores and Louis Hessian. Both read the backward
    /// smoother, whose every marginal is certified against `tolerance`
    /// ([`smoothed_marginal`]), the relative accuracy the fit's quadrature is certified to
    /// (`super::family::EventHistorySpec::quadrature_tolerance`).
    Derivatives { tolerance: f64, coefficients: Coefficients<'a, S> },
}

/// A coefficient's part in one basis function of an argument of a node's term: a
/// design entry, or a number that moves with the coefficients.
enum Slope<S> {
    Known(f64),
    Moving(S),
}

impl<S: JetField> Slope<S> {
    fn times(&self, value: &S) -> S {
        match self {
            Self::Known(slope) => value.scale(*slope),
            Self::Moving(slope) => value.mul(slope),
        }
    }
}

/// The slopes of one argument of a node's term: coefficient, basis function,
/// slope.
type Slopes<S> = Vec<(usize, usize, Slope<S>)>;

/// The share of its peak above which a density that reached its grid through
/// `operators` forward kernels is resolved to `tolerance`: the noise in its
/// logarithm at `f` of the peak is [`GaussHermite::rounding_noise`] over `√f`.
fn resolved_share(gh: &GaussHermite, axes: usize, operators: usize, tolerance: f64) -> f64 {
    (gh.rounding_noise(axes, operators) / tolerance).powi(2)
}

fn numerical(reason: impl Into<String>) -> EventHistoryError {
    EventHistoryError::NumericalFailure {
        reason: reason.into(),
    }
}

/// `−½ Σ_k a_{dk}²` for one mark's loadings: the shift that makes
/// `exp(η⁰_d)` the population-average intensity (see the module docs).
pub(crate) fn marginal_shift<S: JetField>(loadings_d: &[S], like: &S) -> S {
    loadings_d.iter().fold(like.constant_like(0.0), |acc, a| {
        acc.sub(&square(a).scale(0.5))
    })
}

/// The centred baseline of mark `d`: `η⁰ − log M_d`, with `log M_d` the normaliser that
/// makes `exp(η⁰)` the intensity averaged over the declared population. Without one the
/// population is the stationary prior and `log M_d = ½|a_d|²`; with one it is the risk
/// set and `log M_d` a function of time (see `super::preserve`).
pub(crate) fn centred_baseline<S: JetField>(
    eta0: &S,
    loadings_d: &[S],
    log_normaliser: Option<&S>,
) -> S {
    match log_normaliser {
        Some(shift) => eta0.sub(shift),
        None => eta0.add(&marginal_shift(loadings_d, eta0)),
    }
}

/// The log-intensity of mark `d` at latent state `z`: `η⁰ − log M_d + a_d · z`.
pub(crate) fn log_intensity<S: JetField>(
    eta0: &S,
    loadings_d: &[S],
    z: &[S],
    log_normaliser: Option<&S>,
) -> S {
    let mut eta = centred_baseline(eta0, loadings_d, log_normaliser);
    for (a, zk) in loadings_d.iter().zip(z.iter()) {
        eta = eta.add(&a.mul(zk));
    }
    eta
}

/// The transitions of every atom across a gap of `gap` time units.
///
/// A `κ = ν · gap / T` that is not positive would make the innovation variance zero and
/// the transition a singular Gaussian. The fit keeps `ν` inside the band its breakpoints
/// resolve, so this is a numerical failure to report, not a limit to take.
pub(crate) fn transitions_across<S: JetField>(
    rates: &[S],
    gap: f64,
    time_scale: f64,
) -> Result<Vec<AtomTransition<S>>, EventHistoryError> {
    rates
        .iter()
        .map(|nu| {
            let kappa = nu.scale(gap / time_scale);
            if !(kappa.value().is_finite() && kappa.value() >= 0.0) {
                return Err(numerical(format!(
                    "atom transition across a gap of {gap}: rate · gap = {} is not nonnegative and finite (rate {})",
                    kappa.value(),
                    nu.value()
                )));
            }
            Ok(AtomTransition::new(&kappa))
        })
        .collect()
}

/// Pairwise (tree) sum of `terms`: its rounding error grows like `log₂ n`, not `n`, which
/// keeps a log-likelihood of thousands of node terms resolvable at the level a Newton
/// acceptance test needs.
pub(crate) fn pairwise_sum<S: JetField>(terms: &[S], zero: &S) -> S {
    match terms.len() {
        0 => zero.clone(),
        1 => terms[0].clone(),
        2 => terms[0].add(&terms[1]),
        n => {
            let (left, right) = terms.split_at(n / 2);
            pairwise_sum(left, zero).add(&pairwise_sum(right, zero))
        }
    }
}

/// Node log-likelihood pieces at one grid.
pub(crate) struct NodeLikelihood<S> {
    /// The node term's score in `η_d` at every grid point, index
    /// `d * size + i`: `∂/∂η_d` of the mark's contribution, which for a
    /// counting mark is `y − w e^{η}` and for a measured one `(y − η)/σ²`.
    pub score: Vec<S>,
    /// Its curvature in `η_d`, `−∂²/∂η_d²`, at every grid point: `w e^{η}` for a counting
    /// mark, `1/σ²` for a reading, zero where the mark contributes nothing at this node.
    pub curvature: Vec<S>,
    /// Whether each mark carries any curvature at this node; the others are skipped.
    pub informative: Vec<bool>,
    /// `Σ_d` of the mark contributions at every grid point.
    pub ell: Vec<S>,
    /// `max_i ell[i].value()`.
    pub shift: f64,
    /// The counting marks' share of the node term as an explicit function of the
    /// latent state, for the kernels to evaluate off the grid.
    pub factor: LogFactor<S>,
    /// The readings at this node and their log-likelihood at every grid point,
    /// which `ell` includes.
    pub read: Option<(Readings<S>, Vec<S>)>,
    /// What the noise scale of every mark read here adds to the derivatives.
    noise: Vec<NoiseTerms<S>>,
}

impl<S> NodeLikelihood<S> {
    /// The scores on a grid of `size` points in every argument of the node's term:
    /// the `η` of every mark, then the noise scale of every mark read here.
    fn scores(&self, size: usize) -> Vec<&[S]> {
        self.score.chunks_exact(size).chain(self.noise.iter().map(|noise| noise.score.as_slice())).collect()
    }

    /// The arguments `b` with which argument `a` of [`Self::scores`] has a curvature
    /// `−∂²/∂a∂b`, and that curvature.
    fn curvatures(&self, a: usize, size: usize) -> Vec<(usize, &[S])> {
        let marks = self.informative.len();
        if let Some(noise) = a.checked_sub(marks).map(|at| &self.noise[at]) {
            return vec![(a, noise.curvature.as_slice()), (noise.mark, noise.mixed.as_slice())];
        }
        let own = self.informative[a].then(|| (a, &self.curvature[a * size..(a + 1) * size]));
        let read = self.noise.iter().enumerate().filter(|(_, noise)| noise.mark == a);
        own.into_iter().chain(read.map(|(at, noise)| (marks + at, noise.mixed.as_slice()))).collect()
    }
}

/// The derivatives in `τ = ln σ` of one measured mark's readings at a node, at every
/// grid point, over their standardised errors `e`.
struct NoiseTerms<S> {
    /// The scale's slot in [`SubjectInputs::log_noise`].
    slot: usize,
    mark: usize,
    /// `Σ (e² − 1)`.
    score: Vec<S>,
    /// `−∂²/∂η∂τ = Σ 2e/σ`.
    mixed: Vec<S>,
    /// `−∂²/∂τ² = Σ 2e²`.
    curvature: Vec<S>,
}

pub(crate) fn node_likelihood<S: JetField>(
    grid: &Grid<S>,
    eta0: &[S],
    loadings: &[S],
    counts: &[f64],
    exposures: &[f64],
    compensated: Option<&[bool]>,
    log_normaliser: Option<&[S]>,
    marks: usize,
    atoms: usize,
    derivatives: bool,
) -> NodeLikelihood<S> {
    let size = grid.size();
    let zero = eta0[0].constant_like(0.0);
    // The score and curvature are `marks × size` of the caller's scalar, for a seeded
    // dual the largest thing the node touches. A grid placement or a forecast's filter
    // needs the node's value alone and does not form them.
    let width = if derivatives { marks * size } else { 0 };
    let mut score = vec![zero.clone(); width];
    let mut curvature = vec![zero.clone(); width];
    let mut informative = Vec::with_capacity(marks);
    let mut ell = vec![zero.clone(); size];
    let mut factor = LogFactor::zero(&zero);
    let rules = grid.rules();
    let states = grid.states(&rules);
    for d in 0..marks {
        let exposure = if compensated.is_none_or(|mask| mask[d]) {
            exposures[d]
        } else {
            0.0
        };
        let y = counts[d];
        // A mark with no exposure at this node has no compensator and so no curvature,
        // and its intensity is not formed.
        informative.push(exposure != 0.0);
        if y == 0.0 && exposure == 0.0 {
            continue;
        }
        let loadings_d = &loadings[d * atoms..(d + 1) * atoms];
        let mark = FactorMark {
            count: y,
            log_exposure: (exposure != 0.0).then(|| exposure.ln()),
            base: centred_baseline(&eta0[d], loadings_d, log_normaliser.map(|m| &m[d])),
            loadings: loadings_d.to_vec(),
        };
        for (i, eta) in mark.log_rates(&states).enumerate() {
            let (term, compensator) = mark.term(&eta);
            ell[i] = ell[i].add(&term);
            if derivatives {
                let slot = d * size + i;
                match compensator {
                    Some(c) => {
                        score[slot] = add_real(&c.neg(), y);
                        curvature[slot] = c;
                    }
                    None => score[slot] = zero.constant_like(y),
                }
            }
        }
        factor.marks.push(mark);
    }
    let shift = ell
        .iter()
        .map(|v| v.value())
        .fold(f64::NEG_INFINITY, f64::max);
    NodeLikelihood {
        score,
        curvature,
        informative,
        ell,
        shift,
        factor,
        read: None,
        noise: Vec::new(),
    }
}

/// Posterior mean of every atom and row-major covariance of the atoms under
/// `alpha` on `grid`.
///
/// The densities and the grid weights are positive, so the exact variance of the
/// quadrature law is positive. A non-positive or non-finite one is reported as a numerical
/// failure, not floored into a plausible small number.
fn posterior_moments<S: JetField>(
    grid: &Grid<S>,
    alpha: &[S],
    label: &str,
) -> Result<(Vec<S>, Vec<S>), EventHistoryError> {
    let atoms = grid.dimension();
    let zero = alpha[0].constant_like(0.0);
    let mass: Vec<S> = grid.weights.iter().zip(alpha).map(|(w, a)| w.mul(a)).collect();
    let means: Vec<S> = (0..atoms)
        .map(|k| mass.iter().enumerate().fold(zero.clone(), |sum, (i, m)| sum.add(&m.mul(grid.coordinate(i, k)))))
        .collect();
    let mut covariance = vec![zero.clone(); atoms * atoms];
    for k in 0..atoms {
        for j in 0..=k {
            let value = mass.iter().enumerate().fold(zero.clone(), |sum, (i, m)| {
                let (a, b) = (grid.coordinate(i, k).sub(&means[k]), grid.coordinate(i, j).sub(&means[j]));
                sum.add(&m.mul(&a.mul(&b)))
            });
            covariance[j * atoms + k] = value.clone();
            covariance[k * atoms + j] = value;
        }
        let variance = covariance[k * atoms + k].value();
        if !(variance.is_finite() && variance > 0.0) {
            return Err(numerical(format!("{label}: posterior variance of atom {k} is {variance} on the grid")));
        }
    }
    Ok((means, covariance))
}

/// A conditioned density on one grid, carried by its logarithm.
pub(crate) struct Conditioned<S> {
    pub log_alpha: Vec<S>,
    /// `exp(log_alpha)`, the density values the quadrature integrates.
    pub alpha: Vec<S>,
    /// `ln c`, the log normaliser of the node factor `exp(ell − shift)`.
    pub log_normaliser: S,
}

/// Multiply a predicted density on `grid`, given by its logarithm, by the node factor
/// `exp(ell − shift)` and normalise: `ln c = lse_i(ln p̂_i + ell_i − shift + ln w_i)` and
/// `ln α_i = ln p̂_i + ell_i − shift − ln c`. In the log domain nothing underflows before
/// it is normalised.
pub(crate) fn condition<S: JetField>(
    grid: &Grid<S>,
    log_predicted: &[S],
    ell: &[S],
    shift: f64,
    label: &str,
) -> Result<Conditioned<S>, EventHistoryError> {
    let raw: Vec<S> = log_predicted
        .iter()
        .zip(ell.iter())
        .map(|(p, e)| add_real(&p.add(e), -shift))
        .collect();
    let terms: Vec<S> = raw
        .iter()
        .zip(grid.weights.iter())
        .map(|(r, w)| r.add(&ln(w)))
        .collect();
    let log_normaliser = log_sum_exp(&terms);
    if !log_normaliser.value().is_finite() {
        // The refusal names which of the terms `ln p̂_i`, `ell_i − shift` and `ln w_i`
        // carried no mass: how many of each are not finite, and the largest finite value.
        let census = |values: &mut dyn Iterator<Item = f64>| {
            let (mut non_finite, mut largest) = (0usize, f64::NEG_INFINITY);
            for value in values {
                if value.is_finite() {
                    largest = largest.max(value);
                } else {
                    non_finite += 1;
                }
            }
            format!("{non_finite} not finite, largest finite {largest:e}")
        };
        return Err(numerical(format!(
            "{label}: log normaliser is not finite ({}) over {} grid point(s) at centre {:?} with \
             covariance factor {:?}: log predicted density {}; node log-likelihood {} (shift \
             {shift:e}); log weights {}",
            log_normaliser.value(),
            terms.len(),
            grid.centre.iter().map(JetField::value).collect::<Vec<_>>(),
            grid.factor.iter().map(JetField::value).collect::<Vec<_>>(),
            census(&mut log_predicted.iter().map(|p| p.value())),
            census(&mut ell.iter().map(|e| e.value())),
            census(&mut grid.weights.iter().map(|w| ln(w).value())),
        )));
    }
    // The density has mass one and `exp(ell − shift)` is at most one on the grid, so
    // their integral is at most one, to the rule's error. An integral of two is no
    // rule's error: the density did not come from a filter that worked.
    if log_normaliser.value() > std::f64::consts::LN_2 {
        return Err(numerical(format!(
            "{label}: the predicted density holds exp({:e}) times its own mass over {} grid point(s) at centre {:?}",
            log_normaliser.value(),
            terms.len(),
            grid.centre.iter().map(JetField::value).collect::<Vec<_>>(),
        )));
    }
    let log_alpha: Vec<S> = raw.iter().map(|r| r.sub(&log_normaliser)).collect();
    let alpha = log_alpha.iter().map(exp).collect();
    Ok(Conditioned {
        log_alpha,
        alpha,
        log_normaliser,
    })
}

/// One filtered node: its grid, the transitions that reached it, the
/// predicted and filtered densities on it, and the node's likelihood pieces.
pub(crate) struct FilteredNode<S> {
    /// Shared, not copied: a static frailty's nodes all live on one grid.
    pub grid: Arc<Grid<S>>,
    /// Transitions across the gap that led here; empty at the first node.
    pub transitions: Vec<AtomTransition<S>>,
    pub log_predicted: Vec<S>,
    pub log_alpha: Vec<S>,
    pub alpha: Vec<S>,
    /// `ln c`, the log normaliser before the node's shift is added back.
    pub log_normaliser: S,
    pub likelihood: NodeLikelihood<S>,
    /// `log_alpha` split into its smooth part and the explicit node factors
    /// conditioned on since the last gap, for the kernel out of this node. At an event
    /// it lives on a grid of its own ([`node_grids`]).
    pub density: SplitDensity<S>,
}

impl FilteredNode<f64> {
    /// Of a node filtered with derivatives, every measured mark read here with the
    /// score of the readings' joint predictive density in its predictor `η`, and the
    /// information matrix there, which is the scores' covariance: `(mark, score,
    /// variance)` and, for each two of the marks, `(mark, mark, covariance)`. A score is
    /// the posterior mean of the complete-data score; by Louis' identity the information
    /// is that score's curvature, which is diagonal, less its posterior covariance.
    pub fn reading_scores(&self) -> (Vec<(usize, f64, f64)>, Vec<(usize, usize, f64)>) {
        let size = self.grid.size();
        let mass: Vec<f64> = self.grid.weights.iter().zip(&self.alpha).map(|(w, a)| w * a).collect();
        let marks: Vec<usize> = self.likelihood.noise.iter().map(|noise| noise.mark).collect();
        let score = |r: usize| &self.likelihood.score[marks[r] * size..(marks[r] + 1) * size];
        let means: Vec<f64> =
            (0..marks.len()).map(|r| mass.iter().zip(score(r)).map(|(m, s)| m * s).sum()).collect();
        let covariance = |a: usize, b: usize| -> f64 {
            let both = score(a).iter().zip(score(b));
            mass.iter().zip(both).map(|(m, (s, t))| m * (s - means[a]) * (t - means[b])).sum()
        };
        let (mut own, mut pairs) = (Vec::with_capacity(marks.len()), Vec::new());
        for r in 0..marks.len() {
            own.push((marks[r], means[r], self.likelihood.curvature[marks[r] * size] - covariance(r, r)));
            pairs.extend((0..r).map(|q| (marks[q], marks[r], -covariance(q, r))));
        }
        (own, pairs)
    }
}

impl<S: JetField> FilteredNode<S> {
    /// The log predictive density of the node's counts and readings given the history
    /// before it.
    pub fn log_evidence(&self) -> S {
        add_real(&self.log_normaliser, self.likelihood.shift)
    }
}

/// The node's own term `ell − shift − ln c`, as a function of the state.
fn normalised_factor<S: JetField>(likelihood: &NodeLikelihood<S>, log_normaliser: &S) -> LogFactor<S> {
    likelihood.factor.shifted(&add_real(&log_normaliser.neg(), -likelihood.shift))
}

/// The split of a density conditioned on a node:
/// `ln α = s + f_prior + (ell − shift − ln c)`, with `s` the smooth part on
/// `grid`, `f_prior` the factors the conditioned-on density already
/// carried explicitly (across a gap of zero length), and the counting marks' term
/// kept as the function it is. A reading joins `s`: the grid already
/// follows it, so against that grid's Gaussian `s` stays as smooth as it was.
pub(crate) fn conditioned_density<S: JetField>(
    grid: Arc<Grid<S>>,
    smooth: Vec<S>,
    prior: Option<&LogFactor<S>>,
    likelihood: &NodeLikelihood<S>,
    log_normaliser: &S,
) -> SplitDensity<S> {
    let node = normalised_factor(likelihood, log_normaliser);
    let factor = match prior {
        Some(prior) => prior.joined(&node),
        None => node,
    };
    SplitDensity { smooth: with_readings(&grid, smooth, likelihood), grid, factor }
}

/// `smooth` on `grid` plus the node's readings there.
fn with_readings<S: JetField>(grid: &Grid<S>, smooth: Vec<S>, likelihood: &NodeLikelihood<S>) -> Vec<S> {
    let Some((readings, _)) = &likelihood.read else { return smooth };
    let values = readings.log_likelihood(&grid.states(&grid.rules()));
    smooth.iter().zip(&values).map(|(s, value)| s.add(value)).collect()
}

/// The first node: the stationary law conditioned on the node's own term.
fn filter_start<S: JetField>(
    gh: &GaussHermite,
    like: &S,
    rates: &[S],
    node_terms: &dyn Fn(&Grid<S>, bool) -> NodeLikelihood<S>,
    derivatives: bool,
    label: &str,
) -> Result<FilteredNode<S>, EventHistoryError> {
    let prior = Grid::standard(gh, axis_order(rates), like);
    filtered_node(gh, prior, &[], &|grid| log_standard_prior(grid, like), node_terms, derivatives, label)
}

/// The grid a node conditions on, and the one it hands its density on.
///
/// It conditions at the posterior mean, with the spread of the `predictive` grid. The mean is
/// the one the node's factor gives the Gaussian envelope of `predictive`, which has the
/// predicted density's own mean and covariance. Any centre near the posterior mean serves,
/// because the density is evaluated on this grid through the forward kernel, not through the
/// envelope. Readings of the state come first: they narrow the envelope itself, exactly.
///
/// The Gauss-Hermite rule integrates the filtered density against the grid's envelope,
/// exactly when their ratio is a polynomial of degree below twice the order. The Poisson
/// node factor is not: after an event the log ratio is the log-intensity `a z` minus its
/// exposure-weighted exponential, and on a grid at the *predicted* mean the posterior mass
/// sits off the envelope's centre. A tilted Gaussian is a shifted Gaussian, so moving the
/// grid to the posterior mean absorbs the tilt and leaves a ratio that is flat where the
/// mass is.
///
/// The spread stays the predictive one. The Poisson node factor is log-concave with at most
/// linear growth in `z`, so a shifted Gaussian of the predictive variance dominates the
/// posterior, and the ratio to it is a bounded, mild tilt that any order integrates. An
/// envelope of the posterior variance would leave the integrand's Gaussian tails outside it
/// and break the quadrature (a survival forecast above one is the symptom). The variance
/// still narrows across nodes, through the predictive recursion. A node factor much sharper
/// than the predictive spread (a large integrated intensity at one node) makes the ratio a
/// narrow bump that only a high order resolves; the mesh refinement of the fit keeps every
/// node mildly informative.
///
/// The next kernel interpolates the predicted density, and that is smooth over its own
/// spread, not over the posterior's. An event moves the mean by its loadings, up to several
/// spreads, and a grid that followed it would reach far into the wall the compensators before
/// it have cut: no polynomial passes through values that fall by hundreds between two nodes,
/// and what it does between the others is noise that changes with every coefficient. The
/// event's own term is exact at every inner point wherever the grid lies. So an event's
/// density stays on the predictive grid, given the node's readings.
fn node_grids<S: JetField>(
    gh: &GaussHermite,
    predictive: Grid<S>,
    node_terms: &dyn Fn(&Grid<S>, bool) -> NodeLikelihood<S>,
    label: &str,
) -> Result<(Arc<Grid<S>>, Arc<Grid<S>>), EventHistoryError> {
    let mut envelope = predictive;
    let mut node = node_terms(&envelope, false);
    if let Some((readings, _)) = node.read.take() {
        envelope = envelope.given(gh, &readings);
        node = node_terms(&envelope, false);
        // The envelope holds the readings already, so they leave the node.
        // `condition` relies on an envelope of mass one.
        if let Some((_, values)) = node.read.take() {
            for (ell, value) in node.ell.iter_mut().zip(&values) {
                *ell = ell.sub(value);
            }
            node.shift = node.ell.iter().map(|v| v.value()).fold(f64::NEG_INFINITY, f64::max);
        }
    }
    let state = condition(&envelope, &envelope.log_envelope(), &node.ell, node.shift, label)?;
    let (means, _) = posterior_moments(&envelope, &state.alpha, label)?;
    let own = Arc::new(envelope.recentred(gh, means));
    let event = node.factor.marks.iter().any(|mark| mark.count != 0.0);
    let handed_on = if event { Arc::new(envelope) } else { Arc::clone(&own) };
    Ok((own, handed_on))
}

/// The node conditioned on its grid ([`node_grids`]), which `transitions` reached with the
/// law of the grid `predictive` and the log density `predicted`.
fn filtered_node<S: JetField>(
    gh: &GaussHermite,
    predictive: Grid<S>,
    transitions: &[AtomTransition<S>],
    predicted: &dyn Fn(&Grid<S>) -> Vec<S>,
    node_terms: &dyn Fn(&Grid<S>, bool) -> NodeLikelihood<S>,
    derivatives: bool,
    label: &str,
) -> Result<FilteredNode<S>, EventHistoryError> {
    let (grid, handed_on) = node_grids(gh, predictive, node_terms, label)?;
    let log_predicted = predicted(&grid);
    let likelihood = node_terms(&grid, derivatives);
    let state = condition(&grid, &log_predicted, &likelihood.ell, likelihood.shift, label)?;
    let smooth = if Arc::ptr_eq(&grid, &handed_on) { log_predicted.clone() } else { predicted(&handed_on) };
    let density = conditioned_density(handed_on, smooth, None, &likelihood, &state.log_normaliser);
    Ok(FilteredNode {
        grid,
        transitions: transitions.to_vec(),
        log_predicted,
        log_alpha: state.log_alpha,
        alpha: state.alpha,
        log_normaliser: state.log_normaliser,
        likelihood,
        density,
    })
}

/// The grid across one gap at the moments of the predicted density: centre
/// `φ · mean`, covariance `Φ V Φ + Q`.
fn predictive_grid<S: JetField>(
    gh: &GaussHermite,
    previous_grid: &Grid<S>,
    previous_alpha: &[S],
    transitions: &[AtomTransition<S>],
    label: &str,
) -> Result<Grid<S>, EventHistoryError> {
    let (means, covariance) = posterior_moments(previous_grid, previous_alpha, label)?;
    let centre = transitions.iter().zip(&means).map(|(t, mean)| t.phi.mul(mean)).collect();
    Ok(previous_grid.at(gh, centre, &predicted_covariance(&covariance, transitions)))
}

/// The predictive grid across one gap and the log predicted density on it, from
/// the filtered log density on `previous_grid`.
pub(crate) fn predict<S: Jet>(
    gh: &GaussHermite,
    previous_grid: &Arc<Grid<S>>,
    previous_log_alpha: &[S],
    previous_density: &SplitDensity<S>,
    transitions: &[AtomTransition<S>],
    label: &str,
) -> Result<(Arc<Grid<S>>, Vec<S>), EventHistoryError> {
    if stands_still(transitions) {
        return Ok((Arc::clone(previous_grid), previous_log_alpha.to_vec()));
    }
    let alpha: Vec<S> = previous_log_alpha.iter().map(exp).collect();
    let grid = predictive_grid(gh, previous_grid, &alpha, transitions, label)?;
    let log_predicted = ForwardKernel::new(gh, previous_density, &grid, transitions).log_predicted();
    Ok((Arc::new(grid), log_predicted))
}

/// Predict the filtered node `from` across one gap and condition on the next.
fn filter_step<S: Jet>(
    gh: &GaussHermite,
    from: &FilteredNode<S>,
    transitions: Vec<AtomTransition<S>>,
    node_terms: &dyn Fn(&Grid<S>, bool) -> NodeLikelihood<S>,
    derivatives: bool,
    label: &str,
) -> Result<FilteredNode<S>, EventHistoryError> {
    if stands_still(&transitions) {
        let likelihood = node_terms(&from.grid, derivatives);
        let state = condition(&from.grid, &from.log_alpha, &likelihood.ell, likelihood.shift, label)?;
        // The state does not move: the density conditioned on is the previous
        // one, whose explicit factors stay explicit.
        let density = conditioned_density(Arc::clone(&from.density.grid), from.density.smooth.clone(),
            Some(&from.density.factor), &likelihood, &state.log_normaliser);
        return Ok(FilteredNode { grid: Arc::clone(&from.grid), transitions,
            log_predicted: from.log_alpha.clone(), log_alpha: state.log_alpha,
            alpha: state.alpha, log_normaliser: state.log_normaliser, likelihood, density });
    }
    let predictive = predictive_grid(gh, &from.grid, &from.alpha, &transitions, label)?;
    let predicted = |to: &Grid<S>| ForwardKernel::new(gh, &from.density, to, &transitions).log_predicted();
    filtered_node(gh, predictive, &transitions, &predicted, node_terms, derivatives, label)
}

/// The forward filter: a subject's nodes conditioned in time order, from the
/// stationary law or, across `inputs.continuation_gap`, from the filtered node
/// `initial`. `visit` is handed each one, and only the last is held here.
///
/// The compensator is restricted to the `compensated` marks (a forecast conditions
/// on the absorbing marks not having fired), and `derivatives` keeps every node's
/// scores and curvatures. A static frailty's nodes share one whole-history grid
/// (`super::static_state`): only its total and its final state are resolved, so
/// chronological quantities come from [`spells`].
pub(crate) fn forward_filter<S: Jet>(
    inputs: &SubjectInputs<'_, S>,
    initial: Option<&FilteredNode<S>>,
    compensated: &[bool],
    derivatives: bool,
    visit: &mut dyn FnMut(&Arc<FilteredNode<S>>),
) -> Result<(), EventHistoryError> {
    let nodes = inputs.nodes;
    let marks = nodes.counts.ncols();
    if nodes.len() == 0 || marks == 0 || compensated.len() != marks {
        return Err(numerical("a forward filter needs nodes, marks and a compensator mask"));
    }
    if crate::static_state::is_static(inputs.rates) {
        return crate::static_state::filter(inputs, initial, compensated, derivatives, visit);
    }
    let gh = inputs.gh;
    let mut previous: Option<Arc<FilteredNode<S>>> = None;
    for n in 0..nodes.len() {
        let label = format!("node {n}");
        let node_terms =
            |grid: &Grid<S>, derivatives: bool| inputs.node_likelihood(grid, n, compensated, derivatives);
        let node = match previous.as_deref().or(initial) {
            None => filter_start(gh, &inputs.eta0[0], inputs.rates, &node_terms, derivatives, &label)?,
            Some(from) => {
                let gap = if n == 0 { inputs.continuation_gap } else { nodes.gaps[n - 1] };
                let transitions = transitions_across(inputs.rates, gap, inputs.time_scale)?;
                filter_step(gh, from, transitions, &node_terms, derivatives, &label)?
            }
        };
        let node = Arc::new(node);
        visit(&node);
        previous = Some(node);
    }
    Ok(())
}

/// Every node of a [`forward_filter`] from the stationary law.
pub(crate) fn filter_nodes<S: Jet>(
    inputs: &SubjectInputs<'_, S>,
    compensated: &[bool],
    derivatives: bool,
) -> Result<Vec<Arc<FilteredNode<S>>>, EventHistoryError> {
    let mut nodes = Vec::with_capacity(inputs.nodes.len());
    forward_filter(inputs, None, compensated, derivatives, &mut |node| nodes.push(Arc::clone(node)))?;
    Ok(nodes)
}

/// The log predictive density of all of a chain's counts and readings, and its last
/// filtered node, for a caller that reads no node between.
pub(crate) fn filter_to_end<S: Jet>(
    inputs: &SubjectInputs<'_, S>,
    initial: Option<&FilteredNode<S>>,
    compensated: &[bool],
) -> Result<(S, Arc<FilteredNode<S>>), EventHistoryError> {
    let mut evidence = Vec::with_capacity(inputs.nodes.len());
    let mut last = None;
    forward_filter(inputs, initial, compensated, false, &mut |node| {
        evidence.push(node.log_evidence());
        last = Some(Arc::clone(node));
    })?;
    let last = last.ok_or_else(|| numerical("a forward filter visited no node"))?;
    Ok((total_evidence(&evidence)?, last))
}

fn total_evidence<S: JetField>(evidence: &[S]) -> Result<S, EventHistoryError> {
    let total = pairwise_sum(evidence, &evidence[0].constant_like(0.0));
    if total.value().is_finite() {
        Ok(total)
    } else {
        Err(numerical("subject marginal log-likelihood is not finite"))
    }
}

/// One subject's marginal log-likelihood and, when requested, its node scores and Louis
/// Hessian in coefficient space.
pub(crate) fn subject_marginal<S: Jet>(
    inputs: &SubjectInputs<'_, S>,
    evaluation: Evaluation<'_, S>,
) -> Result<SubjectOutput<S>, EventHistoryError> {
    let nodes = inputs.nodes;
    let n_nodes = nodes.len();
    let marks = nodes.counts.ncols();
    let atoms = inputs.rates.len();
    if n_nodes == 0 || marks == 0 {
        return Err(numerical(
            "subject marginal needs at least one node and one mark",
        ));
    }
    if inputs.eta0.len() != n_nodes * marks || inputs.loadings.len() != marks * atoms {
        return Err(numerical(
            "subject marginal received mismatched parameter slices",
        ));
    }
    let zero = inputs.eta0[0].constant_like(0.0);
    let compensated = vec![true; marks];
    let Evaluation::Derivatives { tolerance, coefficients } = evaluation else {
        let (loglik, _) = filter_to_end(inputs, None, &compensated)?;
        return Ok(SubjectOutput { loglik, hessian: Vec::new(), scores: Vec::new() });
    };
    let Coefficients { designs, normaliser_slopes } = coefficients;
    let loading_start: usize = designs.iter().map(|design| design.ncols()).sum();
    let noise_start = loading_start + marks * atoms;
    let total = noise_start + inputs.log_noise.len();
    if designs.len() != marks
        || designs.iter().any(|design| design.nrows() != n_nodes)
        || normaliser_slopes.map(<[S]>::len) != inputs.log_normaliser.map(|_| n_nodes * marks * total)
    {
        return Err(numerical("subject marginal received coefficients of the wrong shape"));
    }
    let filtered = filter_nodes(inputs, &compensated, true)?;
    let evidence: Vec<S> = filtered.iter().map(|node| node.log_evidence()).collect();
    let loglik = total_evidence(&evidence)?;

    // Static atoms put every node on the one whole-history grid of `static_state::filter`.
    let is_static = crate::static_state::is_static(inputs.rates);
    let smoothed_chain = backward_smoother(inputs, &filtered, &compensated, tolerance)?;

    // The complete-data node term is `y η − w e^η` with
    // `η = η⁰ − log M_d + a_d · z`, so with `s = y − w e^η` and `c = w e^η`
    //   ∂L/∂θ_q = s ∂η/∂θ_q,
    //   ∂²L/∂θ_q∂θ_r = −c ∂η/∂θ_q ∂η/∂θ_r + s ∂²η/∂θ_q∂θ_r.
    // Every slope of `η` is `x_{q,c} ψ_c(z)` over the basis `ψ_0 = 1` and
    // `ψ_{k+1} = ζ_{dk}`, the derivative of `η` in the loading `a_{dk}`.
    //
    // The centring decides the slopes and the second derivative. Under the stationary
    // prior's `log M_d = ½|a_d|²`, `ζ_{dk} = z_k − a_{dk}` and
    // `∂²η/∂a_{dk}∂a_{dj} = −δ_{kj}`. Under a reference population's normaliser
    // (`super::preserve`), `log M_d` is a function of every coefficient that does not
    // read the state: `ζ_{dk} = z_k`, every slope takes `−∂log M_d/∂θ_q` in the constant
    // function, and the term `−s ∂²log M_d` needs only the posterior mean of `s`, which
    // `scores` returns for the caller to contract with the reference law's second
    // derivatives.
    //
    // A reading's term is `−½e² − τ` with `e = (y − η)/σ` and `τ = ln σ`. Its `η` has
    // no centring under either, so `ζ_{dk} = z_k`, and `τ` is one more argument of the
    // node's term beside the `η` of the marks: one coefficient, of slope one in the
    // constant function.
    let measured: Vec<bool> = (0..marks).map(|d| inputs.log_noise.iter().any(|(mark, _)| *mark == d)).collect();
    let prior_centred = |d: usize| inputs.log_normaliser.is_none() && !measured[d];
    let basis = atoms + 1;
    let slopes_at = |n: usize, d: usize| -> Slopes<S> {
        let start: usize = designs[..d].iter().map(|design| design.ncols()).sum();
        let row = designs[d].row(n);
        let mut slopes: Slopes<S> = match normaliser_slopes.filter(|_| !measured[d]) {
            None => row
                .iter()
                .enumerate()
                .filter(|(_, x)| **x != 0.0)
                .map(|(j, x)| (start + j, 0, Slope::Known(*x)))
                .collect(),
            Some(along) => along[(n * marks + d) * total..][..total]
                .iter()
                .enumerate()
                .map(|(q, shift)| {
                    let x = q.checked_sub(start).and_then(|j| row.get(j)).copied().unwrap_or(0.0);
                    (q, 0, Slope::Moving(add_real(&shift.neg(), x)))
                })
                .collect(),
        };
        slopes.extend((0..atoms).map(|k| (loading_start + d * atoms + k, k + 1, Slope::Known(1.0))));
        slopes
    };
    // `values · ψ_c` for argument `d` at every point of a grid.
    let on_basis = |values: &[S], grid: &Grid<S>, d: usize, c: usize| -> Vec<S> {
        let Some(k) = c.checked_sub(1) else { return values.to_vec() };
        let a = &inputs.loadings[d * atoms + k];
        values
            .iter()
            .enumerate()
            .map(|(i, value)| {
                let z = grid.coordinate(i, k);
                if prior_centred(d) { value.mul(&z.sub(a)) } else { value.mul(z) }
            })
            .collect()
    };
    // `s_d ψ_c` per argument and basis function at every point of a grid.
    let scores_on = |grid: &Grid<S>, likelihood: &NodeLikelihood<S>| -> Vec<Vec<Vec<S>>> {
        let functions = |d: usize| 0..if d < marks { basis } else { 1 };
        let scores = likelihood.scores(grid.size()).into_iter().enumerate();
        scores.map(|(d, score)| functions(d).map(|c| on_basis(score, grid, d, c)).collect()).collect()
    };
    // The node's score in every coefficient, added to a function per
    // coefficient on a grid of `size` points.
    let absorb = |target: &mut [S], slopes: &[Slopes<S>], scores: &[Vec<Vec<S>>], size: usize| {
        for (slopes, scores) in slopes.iter().zip(scores) {
            for (q, c, slope) in slopes {
                for (to, score) in target[q * size..(q + 1) * size].iter_mut().zip(&scores[*c]) {
                    *to = to.add(&slope.times(score));
                }
            }
        }
    };
    let dot = |a: &[S], b: &[S]| -> S {
        a.iter().zip(b).fold(zero.clone(), |sum, (x, y)| sum.add(&x.mul(y)))
    };

    // The forward sweep. `carried[q * size + i]` is `C_m(z_i)[q]` of the module docs on
    // the grid of the density node `m` hands on, and on the last node's own grid.
    // `carried_smoothed` is the same function on the node's smoothed grid, where it has
    // one (see [`backward_smoother`]) and the expectations of node `m` are summed.
    //
    // `mean` is `E[g | y]`. `hessian` collects `E[∂²L_c + g gᵀ | y]` up to its
    // antisymmetric part: with `v` the score of node `m`, the products
    // `C vᵀ + v Cᵀ + v vᵀ` are the symmetric part of `v (2C + v)ᵀ`, which one
    // contraction forms.
    let mut mean = vec![zero.clone(); total];
    let mut hessian = vec![zero.clone(); total * total];
    let mut scores = Vec::with_capacity(n_nodes * marks);
    // Without atoms the complete-data likelihood is the observed one and its score has
    // no posterior spread, so only the expected curvature and the mean are formed.
    let latent_variance = atoms > 0;
    let nothing_on = |size: usize| vec![zero.clone(); if latent_variance { total * size } else { 0 }];
    let carrier = |m: usize| if m + 1 == n_nodes { &filtered[m].grid } else { &filtered[m].density.grid };
    let mut carried: Vec<S> = nothing_on(carrier(0).size());
    let mut carried_smoothed: Option<Vec<S>> =
        smoothed_chain.densities[0].as_ref().map(|density| nothing_on(density.grid.size()));
    for m in 0..n_nodes {
        let grid = smoothed_chain.grid(m, &filtered);
        let size = grid.size();
        // `W(i) = w_i s(i)`: the smoothed probability of grid point `i`.
        let w: Vec<S> =
            grid.weights.iter().zip(&smoothed_chain.marginals[m]).map(|(w, density)| w.mul(density)).collect();
        // The node's scores and curvatures on the smoothed grid.
        let own_likelihood =
            smoothed_chain.densities[m].as_ref().map(|_| inputs.node_likelihood(grid, m, &compensated, true));
        let node = own_likelihood.as_ref().unwrap_or(&filtered[m].likelihood);
        let mut slopes: Vec<Slopes<S>> = (0..marks).map(|d| slopes_at(m, d)).collect();
        slopes.extend(node.noise.iter().map(|noise| vec![(noise_start + noise.slot, 0, Slope::Known(1.0))]));
        let node_scores = scores_on(grid, node);
        let mut own = nothing_on(size);
        if latent_variance {
            absorb(&mut own, &slopes, &node_scores, size);
        }
        // `2 C_m + v_m`.
        let pairing: Vec<S> = own
            .iter()
            .zip(carried_smoothed.as_ref().unwrap_or(&carried))
            .map(|(own, before)| own.add(&before.scale(2.0)))
            .collect();
        for d in 0..node_scores.len() {
            // `E[s ψ_c]`, and `E[s ψ_c (2C + v)_r] + E[Σ_b ∂²L/∂d∂b ψ_c ∂b/∂θ_r]` over
            // the arguments `b`, for every coefficient `r`.
            let weighted: Vec<Vec<S>> = node_scores[d]
                .iter()
                .map(|function| w.iter().zip(function).map(|(w, value)| w.mul(value)).collect())
                .collect();
            let means: Vec<S> =
                weighted.iter().map(|function| function.iter().fold(zero.clone(), |sum, x| sum.add(x))).collect();
            let mut against = vec![zero.clone(); weighted.len() * total];
            if latent_variance {
                for (entry, slot) in against.iter_mut().enumerate() {
                    let r = entry % total;
                    *slot = dot(&weighted[entry / total], &pairing[r * size..(r + 1) * size]);
                }
            }
            for (b, curvature) in node.curvatures(d, size) {
                let curvature: Vec<S> = w.iter().zip(curvature).map(|(w, value)| w.mul(value)).collect();
                for (c, against) in against.chunks_exact_mut(total).enumerate() {
                    let along = on_basis(&curvature, grid, d, c);
                    let expected: Vec<S> = (0..node_scores[b].len())
                        .map(|c2| on_basis(&along, grid, b, c2).iter().fold(zero.clone(), |sum, x| sum.add(x)))
                        .collect();
                    for (r, c2, slope) in &slopes[b] {
                        against[*r] = against[*r].sub(&slope.times(&expected[*c2]));
                    }
                }
            }
            if d < marks && prior_centred(d) {
                for k in 0..atoms {
                    let slot = &mut against[(k + 1) * total + loading_start + d * atoms + k];
                    *slot = slot.sub(&means[0]);
                }
            }
            for (q, c, slope) in &slopes[d] {
                mean[*q] = mean[*q].add(&slope.times(&means[*c]));
                for (entry, value) in hessian[q * total..(q + 1) * total].iter_mut().zip(&against[c * total..]) {
                    *entry = entry.add(&slope.times(value));
                }
            }
            if d < marks {
                scores.push(if measured[d] { zero.clone() } else { means[0].clone() });
            }
        }
        // Without atoms nothing is carried.
        if !latent_variance {
            continue;
        }
        // `C_m` becomes `C_m + v_m`.
        match carried_smoothed.as_mut() {
            Some(on_smoothed) => {
                on_smoothed.iter_mut().zip(&own).for_each(|(to, own)| *to = to.add(own));
                let grid = carrier(m);
                let scores = if Arc::ptr_eq(grid, &filtered[m].grid) {
                    scores_on(grid, &filtered[m].likelihood)
                } else {
                    scores_on(grid, &inputs.node_likelihood(grid, m, &compensated, true))
                };
                absorb(&mut carried, &slopes, &scores, grid.size());
            }
            None => carried.iter_mut().zip(&own).for_each(|(to, own)| *to = to.add(own)),
        }
        // The gap moves the carried functions. Static atoms do not move: on the one
        // whole-history grid `z_{m+1} = z_m`, so `E[C_m(z_m) | z_{m+1} = z]` is `C_m(z)`
        // itself.
        if m + 1 == n_nodes || is_static {
            continue;
        }
        let next = &filtered[m + 1];
        let transitions = &next.transitions;
        // Carry the functions to node m+1's grids: C_{m+1}(z') =
        // E[C_m(z) + v_m(z) | z', y_{≤m}], under the forward kernel's normalised inner
        // weights at every target point. The carried functions go through their Lagrange
        // interpolant on the source grid. The weights are positive and sum to one, so each
        // value is a bounded average of bounded functions wherever the predicted density is.
        //
        // The carrier is read on node m's smoothed grid where it has one. The conditional
        // `p(z_m | z_{m+1}, y_{≤m}) ∝ α_m(z)·f(z'|z)` is the same on either grid, but on a
        // slow atom's early nodes the filtered grid is as wide as the prior, and the
        // truncation of `C_m(z) ≈ e^{a z}` there, `(a·hull)^G / G!`, stops the Hessian from
        // converging in `G`. The mass for a `z'` in node m+1's smoothed region sits on the
        // smoothed grid. The kernel is built from the filtered density either way, read at
        // the source grid's points (`Smoothed::densities`).
        //
        // `carried` still moves on the filtered chain: the last node has no smoothed grid
        // of its own, and its expectations contract against that carrier.
        //
        // Across a gap of zero length `z' = z`: the carried functions pass through
        // unchanged. Where the grid does not move, `carried` stays as it is. Node m+1's
        // smoothed grid is a grid of its own, and the kernel, whose inner rule collapses
        // onto `z = z'/φ` at `q = 0`, carries the functions to it.
        let propagate = |density: &SplitDensity<S>, values: &[S], target: &Grid<S>| -> Vec<S> {
            let kernel = ForwardKernel::new(inputs.gh, density, target, transitions);
            let mut propagated = nothing_on(target.size());
            for rows in kernel.rows() {
                let batch = rows.targets.len();
                let transfer = rows.transfer();
                for (values, to) in
                    values.chunks_exact(density.grid.size()).zip(propagated.chunks_exact_mut(target.size()))
                {
                    for (value, shares) in values.iter().zip(transfer.chunks_exact(batch)) {
                        for (to, share) in to[rows.targets.clone()].iter_mut().zip(shares) {
                            *to = to.add(&share.mul(value));
                        }
                    }
                }
            }
            propagated
        };
        let source = &filtered[m].density;
        carried_smoothed = smoothed_chain.densities[m + 1].as_ref().map(|target| {
            match (carried_smoothed.as_ref(), smoothed_chain.densities[m].as_ref()) {
                (Some(values), Some(density)) => propagate(density, values, &target.grid),
                _ => propagate(source, &carried, &target.grid),
            }
        });
        if !Arc::ptr_eq(carrier(m), carrier(m + 1)) {
            carried = propagate(source, &carried, carrier(m + 1));
        }
    }

    for q in 0..total {
        for r in q..total {
            let mut value = hessian[q * total + r].add(&hessian[r * total + q]).scale(0.5);
            if latent_variance {
                value = value.sub(&mean[q].mul(&mean[r]));
            }
            hessian[r * total + q] = value.clone();
            hessian[q * total + r] = value;
        }
    }
    Ok(SubjectOutput { loglik, hessian, scores })
}

/// What the backward pass yields: every node's smoothed marginal, normalised to a
/// probability, with its grid.
struct Smoothed<S> {
    /// The filtered density on the node's own smoothed grid, or `None` where the smoothed
    /// marginal lives on the filtered grid: at the last node and at every node of a static
    /// chain.
    densities: Vec<Option<SplitDensity<S>>>,
    marginals: Vec<Vec<S>>,
}

impl<S> Smoothed<S> {
    /// The grid node `n`'s smoothed marginal lives on.
    fn grid<'a>(&'a self, n: usize, filtered: &'a [Arc<FilteredNode<S>>]) -> &'a Grid<S> {
        self.densities[n].as_ref().map_or(&filtered[n].grid, |density| &density.grid)
    }
}

/// A density `exp(log raw + log β)` on `grid`, normalised to a probability,
/// with the mass its unresolved points carry certified against `tolerance`.
///
/// `β` is a future-likelihood ratio, astronomically large where `raw` is astronomically
/// small, and overflows on a wide hull. So each point's mass `ln w_i + ln raw_i + ln β_i`
/// is summed by [`log_sum_exp`] and divided by the total in the log, which bounds each
/// normalised value by `1/w_i` before anything is exponentiated.
///
/// What the log domain cannot repair is a point whose `raw` is only the noise the
/// `operators` interpolating kernels left in the density: the product there is a number
/// that stands on nothing. If the points under [`resolved_share`] of the peak hold more
/// than `tolerance` of the marginal's mass, the marginal is refused, not renormalised.
fn smoothed_marginal<S: JetField>(
    grid: &Grid<S>,
    log_raw: &[S],
    log_beta: &[S],
    gh: &GaussHermite,
    operators: usize,
    tolerance: f64,
    label: &str,
) -> Result<Vec<S>, EventHistoryError> {
    let log_peak = log_raw
        .iter()
        .map(|v| v.value())
        .fold(f64::NEG_INFINITY, f64::max);
    if !log_peak.is_finite() {
        return Err(numerical(format!(
            "{label}: the smoothed marginal's filtered density peaks at exp({log_peak}) on the grid"
        )));
    }
    let log_mass: Vec<S> = grid
        .weights
        .iter()
        .zip(log_raw.iter())
        .zip(log_beta.iter())
        .map(|((w, a), b)| ln(w).add(a).add(b))
        .collect();
    let log_total = log_sum_exp(&log_mass);
    if !log_total.value().is_finite() {
        return Err(numerical(format!(
            "{label}: smoothed marginal has log mass {} on the grid",
            log_total.value()
        )));
    }
    let share = resolved_share(gh, grid.dimension(), operators, tolerance);
    let resolved_above = log_peak + share.ln();
    // `log_total` dominates each term, so every share is at most one and the sum
    // cannot overflow.
    let mut unresolved_points = 0usize;
    let mut unresolved_share = 0.0_f64;
    for (mass, density) in log_mass.iter().zip(log_raw.iter()) {
        if density.value() <= resolved_above {
            unresolved_points += 1;
            unresolved_share += (mass.value() - log_total.value()).exp();
        }
    }
    if !(unresolved_share <= tolerance) {
        return Err(numerical(format!(
            "{label}: {unresolved_share:.3e} of the smoothed marginal's mass sits on {unresolved_points} of \
             {} grid points whose filtered density is under {share:.3e} of the grid's peak, where the \
             rounding of {operators} interpolating forward kernels exceeds {tolerance:.3e}",
            grid.size()
        )));
    }
    Ok(log_raw
        .iter()
        .zip(log_beta.iter())
        .map(|(a, b)| exp(&a.add(b).sub(&log_total)))
        .collect())
}

/// The backward pass over a filtered chain.
///
/// The future likelihood `lik_{n+1} β_{n+1}` is an exponential in the state after an event,
/// so it is never interpolated as a value: `lik_{n+1}` is an explicit formula, evaluated
/// exactly at every inner point, and of `β_{n+1}` the logarithm is interpolated. Carried
/// backward is `log β_n = log E[lik_{n+1} β_{n+1} / c_{n+1} | z_n]`, a bounded smooth
/// function. Kernel rows are streamed; no `S × S` allocation is formed.
///
/// Each node's smoothed marginal gets a grid of its own. The filtered grid is placed where
/// the data up to the node put the state, the smoothed marginal is where the whole history
/// puts it, and for a slow atom the two part: at an early node the filtered density is as
/// wide as the prior and the smoothed one as narrow as every later event makes it. A
/// degree-`G−1` interpolant on the filtered grid resolves that bump only at high order. So
/// the smoothed grid is placed at the Rauch-Tung-Striebel moments: the node's filtered
/// moments `m_f, V_f` combined with the next node's smoothed moments `m', V'` through the
/// law `z | z' ~ N(m_f + J (z' − Φ m_f), C)` of the node's state given the next
/// ([`SourceGivenTarget`]):
///   `m_s = m_f + J (m' − Φ m_f)`,  `V_s = C + J V' Jᵀ`,
/// exact for a Gaussian chain and a close envelope otherwise. On it `p̂_n` comes through the
/// forward operator from the previous node's filtered grid (the prior at the first node),
/// `lik_n` is exact, and `β_n` comes by the inner Gauss-Hermite rule over the innovation from
/// `log β_{n+1}` on the next node's smoothed grid. The last node's smoothed marginal is its
/// filtered one.
fn backward_smoother<S: Jet>(
    inputs: &SubjectInputs<'_, S>,
    filtered: &[Arc<FilteredNode<S>>],
    compensated: &[bool],
    tolerance: f64,
) -> Result<Smoothed<S>, EventHistoryError> {
    let n_nodes = filtered.len();
    let last = &filtered[n_nodes - 1];
    if crate::static_state::is_static(inputs.rates) {
        return Ok(Smoothed { densities: vec![None; n_nodes], marginals: vec![last.alpha.clone(); n_nodes] });
    }
    let atoms = inputs.rates.len();
    let gh = inputs.gh;
    let like = &inputs.eta0[0];
    let zero = like.constant_like(0.0);
    let n_gaps = n_nodes.saturating_sub(1);
    // How many interpolating forward kernels each node's filtered density came through,
    // which sets the noise it carries ([`resolved_share`]). The first node's density is
    // the prior evaluated on its own grid, and across a gap whose atoms all have zero
    // innovation [`filter_step`] carries the density unchanged: neither interpolates.
    let mut filter_operators = Vec::with_capacity(n_nodes);
    let mut through = 0usize;
    for node in filtered {
        if !node.transitions.is_empty() && !stands_still(&node.transitions) {
            through += 1;
        }
        filter_operators.push(through);
    }
    let mut densities: Vec<Option<SplitDensity<S>>> = vec![None; n_nodes];
    let mut marginals: Vec<Vec<S>> = vec![Vec::new(); n_nodes];
    let mut log_beta: Vec<Vec<S>> = vec![Vec::new(); n_nodes];
    log_beta[n_nodes - 1] = vec![zero.clone(); last.grid.size()];
    // The last node's marginal carries the filter's own kernels and no further one.
    marginals[n_nodes - 1] = smoothed_marginal(&last.grid, &last.log_alpha, &log_beta[n_nodes - 1],
        gh, filter_operators[n_nodes - 1], tolerance, &format!("node {}", n_nodes - 1))?;
    for n in (0..n_gaps).rev() {
        let label = format!("node {n}");
        let transitions = &filtered[n + 1].transitions;
        let next = densities[n + 1].as_ref().map_or(&filtered[n + 1].grid, |density| &density.grid);
        let (filtered_means, filtered_covariance) =
            posterior_moments(&filtered[n].grid, &filtered[n].alpha, &label)?;
        let (next_means, next_covariance) = posterior_moments(next, &marginals[n + 1], &label)?;
        let axes = &filtered[n].grid.atoms;
        let factor = covariance_factor(&filtered_covariance, axes);
        let given = SourceGivenTarget::new(&factor, axes, transitions);
        let gain = product(&factor, &given.gain, atoms);
        let rest = product(&factor, &given.factor, atoms);
        let ahead: Vec<S> = (0..atoms)
            .map(|k| next_means[k].sub(&transitions[k].phi.mul(&filtered_means[k])))
            .collect();
        let centre = filtered_means.iter().zip(product(&gain, &ahead, atoms)).map(|(m, step)| m.add(&step)).collect();
        let carried = product(&product(&gain, &next_covariance, atoms), &transposed(&gain, atoms), atoms);
        let covariance: Vec<S> =
            product(&rest, &transposed(&rest, atoms), atoms).iter().zip(&carried).map(|(c, j)| c.add(j)).collect();
        let grid = filtered[n].grid.at(gh, centre, &covariance);
        let size = grid.size();
        // `p̂_n lik_n` on the smoothed grid: one more interpolating kernel than the
        // previous node's filtered density came through, except at node 0, where the
        // prior is evaluated exactly.
        let (log_predicted, operators) = if n == 0 {
            (log_standard_prior(&grid, like), 0)
        } else {
            let previous = &filtered[n - 1];
            (
                ForwardKernel::new(gh, &previous.density, &grid, &filtered[n].transitions).log_predicted(),
                filter_operators[n - 1] + 1,
            )
        };
        let likelihood = inputs.node_likelihood(&grid, n, compensated, false);
        let log_raw: Vec<S> = log_predicted
            .iter()
            .zip(likelihood.ell.iter())
            .map(|(p, e)| p.add(&add_real(e, -likelihood.shift)))
            .collect();
        let arriving = &filtered[n + 1].likelihood;
        let kernel = BackwardKernel::new(gh, next, transitions, arriving.read.as_ref().map(|(readings, _)| readings));
        let factor =
            kernel.around(&normalised_factor(arriving, &filtered[n + 1].log_normaliser));
        let mut log_beta_n = Vec::with_capacity(size);
        let starts: Vec<Vec<S>> = (0..size).map(|i| grid.state(i)).collect();
        for starts in starts.chunks(kernel.batch()) {
            log_beta_n.extend(log_sums_exp(&kernel.terms(starts, &factor, &log_beta[n + 1]), starts.len()));
        }
        marginals[n] =
            smoothed_marginal(&grid, &log_raw, &log_beta_n, gh, operators, tolerance, &label)?;
        log_beta[n] = log_beta_n;
        // The Louis carried vector is propagated from this grid, not from the filtered
        // one (#3013).
        densities[n] = Some(SplitDensity {
            smooth: with_readings(&grid, log_predicted, &likelihood),
            grid: Arc::new(grid),
            factor: filtered[n].density.factor.clone(),
        });
    }
    Ok(Smoothed { densities, marginals })
}

/// The posterior mean and covariance of the latent state at every node of a subject given
/// its whole history. Per node, the mean over the atoms and the row-major `atoms × atoms`
/// covariance, both of the smoothed marginal on the node's smoothed grid.
///
/// `tolerance` is the relative accuracy the fit's quadrature is certified to; a marginal
/// that rests on more unresolved mass than that is refused ([`smoothed_marginal`]).
pub(crate) fn latent_state_moments(
    inputs: &SubjectInputs<'_, f64>,
    tolerance: f64,
) -> Result<Vec<(Vec<f64>, Vec<f64>)>, EventHistoryError> {
    let nodes = inputs.nodes;
    let n_nodes = nodes.len();
    let marks = nodes.counts.ncols();
    let atoms = inputs.rates.len();
    if n_nodes == 0 || marks == 0 {
        return Err(numerical(
            "latent state moments need at least one node and one mark",
        ));
    }
    if inputs.eta0.len() != n_nodes * marks || inputs.loadings.len() != marks * atoms {
        return Err(numerical(
            "latent state moments received mismatched parameter slices",
        ));
    }
    let compensated = vec![true; marks];
    let filtered = filter_nodes(inputs, &compensated, false)?;
    let smoothed = backward_smoother(inputs, &filtered, &compensated, tolerance)?;
    let marginals = smoothed.marginals.iter().enumerate();
    marginals.map(|(n, density)| posterior_moments(smoothed.grid(n, &filtered), density, &format!("node {n}"))).collect()
}

/// One spell of a subject's follow-up as a chronological diagnostic reads it:
/// from the previous event (or the entry) to the next event, or to the last
/// node for the open tail.
pub(crate) struct Spell {
    /// The node that closes the spell.
    pub node: usize,
    /// `ln P(no event across the spell | the history before it)`.
    pub log_survival: f64,
    /// The roundoff bound of [`Self::log_survival`] as it was formed, which
    /// scales with the log integrals or normalisers it is assembled from.
    pub log_survival_roundoff: f64,
    /// `E[λ_d(t) | the history before t]` for every mark when an event closes
    /// the spell at `t`; `None` for the open tail.
    pub intensities: Option<Vec<f64>>,
}

/// The spells of a subject's follow-up in time order: one per event node, and
/// the open tail when exposure follows the last event. A reading moves the state a
/// spell conditions on from there, and its own density enters no survival.
///
/// Every value conditions on the history before the spell's end alone, so appending later
/// nodes cannot change it. A dynamic factor's filter places every node's grid from the
/// history before it, so its running normalisers and predicted densities are these
/// quantities. A static factor's [`forward_filter`] resolves only the whole history, so
/// its spells are ratios of prefix integrals (`super::static_state::spells`).
pub(crate) fn spells(
    inputs: &SubjectInputs<'_, f64>,
    compensated: &[bool],
) -> Result<Vec<Spell>, EventHistoryError> {
    let nodes = inputs.nodes;
    let n_nodes = nodes.len();
    let marks = nodes.counts.ncols();
    let atoms = inputs.rates.len();
    if n_nodes == 0 || marks == 0 || compensated.len() != marks {
        return Err(numerical(
            "spells need nodes, marks and a compensator mask",
        ));
    }
    if crate::static_state::is_static(inputs.rates) {
        return crate::static_state::spells(inputs, compensated);
    }
    let filtered = filter_nodes(inputs, compensated, false)?;
    let mut spells = Vec::new();
    // A node's normaliser `ln c + shift` sums `size` positive terms (relative
    // error `γ_{size+2}` with the weight and exponential), and the logarithm,
    // the shift and the running sum each add `ε` of their magnitudes.
    let (mut log_survival, mut log_survival_roundoff) = (0.0_f64, 0.0_f64);
    let mut open = false;
    for n in 0..n_nodes {
        if nodes.only_reads(n) {
            continue;
        }
        if !nodes.is_event(n) {
            let log_evidence = filtered[n].log_evidence();
            log_survival += log_evidence;
            log_survival_roundoff += accumulation_growth(filtered[n].grid.size() + 2)
                + f64::EPSILON * (2.0 * log_evidence.abs() + log_survival.abs());
            open = true;
            continue;
        }
        // A node's grid follows its own readings, and the density before them is wider.
        let before_reading = match (nodes.readings[n].is_empty(), n) {
            (false, 1..) => {
                let from = &filtered[n - 1];
                let label = format!("node {n}");
                Some(predict(inputs.gh, &from.grid, &from.log_alpha, &from.density, &filtered[n].transitions, &label)?)
            }
            _ => None,
        };
        let (grid, log_predicted) =
            before_reading.as_ref().map_or((&filtered[n].grid, &filtered[n].log_predicted), |(grid, log)| (grid, log));
        let intensities = expected_intensities(
            grid,
            log_predicted,
            &inputs.eta0[n * marks..(n + 1) * marks],
            inputs.loadings,
            inputs
                .log_normaliser
                .map(|m| &m[n * marks..(n + 1) * marks]),
            marks,
            atoms,
        );
        spells.push(Spell {
            node: n,
            log_survival,
            log_survival_roundoff,
            intensities: Some(intensities),
        });
        (log_survival, log_survival_roundoff) = (0.0, 0.0);
        open = false;
    }
    if open {
        spells.push(Spell {
            node: n_nodes - 1,
            log_survival,
            log_survival_roundoff,
            intensities: None,
        });
    }
    Ok(spells)
}

/// The expected intensity `E[λ_d(z)]` of every mark under a density on a grid, given by
/// its logarithm.
pub(crate) fn expected_intensities<S: JetField>(
    grid: &Grid<S>,
    log_density: &[S],
    eta0: &[S],
    loadings: &[S],
    log_normaliser: Option<&[S]>,
    marks: usize,
    atoms: usize,
) -> Vec<S> {
    let mut z = vec![eta0[0].constant_like(0.0); atoms];
    (0..marks)
        .map(|d| {
            let loadings_d = &loadings[d * atoms..(d + 1) * atoms];
            let mut acc = eta0[0].constant_like(0.0);
            for i in 0..grid.size() {
                for (k, zk) in z.iter_mut().enumerate() {
                    *zk = grid.coordinate(i, k).clone();
                }
                let eta = log_intensity(&eta0[d], loadings_d, &z, log_normaliser.map(|m| &m[d]));
                acc = acc.add(&grid.weights[i].mul(&exp(&log_density[i].add(&eta))));
            }
            acc
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The relative accuracy a fit certifies its quadrature to, which the
    /// smoother reads its own certificate against.
    fn default_quadrature_tolerance() -> f64 {
        crate::family::EventHistorySpec::new(Vec::new()).quadrature_tolerance
    }

    /// A node factor is at most one after its shift, so it cannot leave a density of
    /// mass one with more. One that gained mass on its way is refused: its normaliser
    /// would pass for evidence (gam#4594).
    #[test]
    fn a_density_that_gained_mass_is_refused_4594() {
        let gh = GaussHermite::new(9).expect("rule");
        let grid = Grid::standard(&gh, vec![0], &0.0_f64);
        let quiet = vec![0.0; grid.size()];
        let mass = |gained: f64| {
            let density: Vec<f64> = grid.log_envelope().iter().map(|p| p + gained).collect();
            condition(&grid, &density, &quiet, 0.0, "node 3").map(|state| state.log_normaliser)
        };
        assert!(mass(0.0).expect("a density of mass one").abs() < 1e-14);
        let refusal = mass(1.0).expect_err("a density of mass e").to_string();
        assert!(refusal.contains("node 3"), "{refusal}");
    }

    /// A constant `log β = c` cancels in the normalisation however large it is. Formed as
    /// a value, `exp(log raw + 800)` overflows at every point (#4559). Six roundings fall
    /// on an exponent of magnitude `c`, so the two marginals agree to `expm1(γ₆ c)`.
    #[test]
    fn a_constant_smoother_residual_cancels_however_large_it_is_4559() {
        let gh = GaussHermite::new(9).expect("rule");
        let grid = Grid::standard(&gh, vec![0], &0.0_f64);
        let size = grid.size();
        // The standard Gaussian's log density up to its constant, which cancels too.
        let log_raw: Vec<f64> = (0..size)
            .map(|i| {
                let z = *grid.coordinate(i, 0);
                -0.5 * z * z
            })
            .collect();
        let residual = 800.0_f64;
        let tolerance = default_quadrature_tolerance();
        let unit_residual = vec![0.0; size];
        let large_residual = vec![residual; size];
        let plain =
            smoothed_marginal(&grid, &log_raw, &unit_residual, &gh, 1, tolerance, "plain")
                .expect("a Gaussian marginal under a unit residual");
        let shifted =
            smoothed_marginal(&grid, &log_raw, &large_residual, &gh, 1, tolerance, "shifted")
                .expect("the same marginal under a residual no value-domain product can hold");
        let band = (accumulation_growth(6) * residual).exp_m1();
        for (i, (p, s)) in plain.iter().zip(shifted.iter()).enumerate() {
            assert!((s - p).abs() <= band * p, "point {i}: {s:e} under log β = {residual}, {p:e} under 0");
        }
        // The weights go through `ln` and `exp`, and `size` terms are summed twice.
        let mass: f64 = grid.weights.iter().zip(plain.iter()).map(|(w, p)| w * p).sum();
        assert!((mass - 1.0).abs() <= accumulation_growth(3 * size + 5), "the marginal's mass is {mass}");
    }

    /// A marginal is refused when points that the grid does not resolve carry more of its
    /// mass than the quadrature's tolerance, and accepted when the same points are resolved
    /// (#4559, #3998). One off-peak point holds as much mass as the peak, once at a tenth
    /// of the resolution bar ([`resolved_share`]) and once at ten times it.
    #[test]
    fn a_marginal_resting_on_unresolved_points_is_refused_4559() {
        let gh = GaussHermite::new(9).expect("rule");
        let grid = Grid::standard(&gh, vec![0], &0.0_f64);
        let size = grid.size();
        let operators = 3;
        let tolerance = default_quadrature_tolerance();
        let bar = resolved_share(&gh, grid.dimension(), operators, tolerance);
        let (peak, carrier) = (size / 2, 0);
        let marginal = |factor: f64| {
            let log_raw: Vec<f64> = (0..size).map(|i| if i == peak { 0.0 } else { factor.ln() }).collect();
            // `w_c f e^B = w_p` for the residual `B` at the carrier.
            let residual = (grid.weights[peak] / (grid.weights[carrier] * factor)).ln();
            let log_beta: Vec<f64> = (0..size).map(|i| if i == carrier { residual } else { 0.0 }).collect();
            smoothed_marginal(&grid, &log_raw, &log_beta, &gh, operators, tolerance, "carrier")
        };
        let resolved = marginal(10.0 * bar).expect("every point is resolved");
        let share = |i: usize| grid.weights[i] * resolved[i];
        assert!((share(carrier) / share(peak) - 1.0).abs() < 1e-12);
        let refusal = marginal(0.1 * bar).expect_err("half the mass is unresolved").to_string();
        assert!(refusal.contains("smoothed marginal's mass"), "{refusal}");
    }

    /// Two events close together move the state by more than two of its spreads each, right
    /// after nodes whose compensators cut its density off on that side. The value and its
    /// curvature in the loading are held to a fine even grid's, at the fit's order and at the
    /// next: on the grid that follows the event the value was off by 5e-2 and the curvature
    /// of the computed value was twenty times the true one.
    ///
    /// At a loading of 8.8 the wall is more than 1e12 deep. The density read beside it must
    /// not gain from that depth: it once gained `exp(1e12)`.
    #[test]
    fn two_events_in_a_row_leave_the_value_and_its_curvature_right() {
        use crate::cohort::{CovariateSegment, Event, EventHistoryCohort, MarkKind, SubjectHistory, expand_nodes};
        let cohort = EventHistoryCohort {
            mark_names: vec!["a".to_string(), "b".to_string()],
            mark_kinds: vec![MarkKind::Recurrent; 2],
            covariate_names: Vec::new(),
            covariate_levels: Vec::new(),
            covariates: ndarray::Array2::zeros((1, 0)),
            subjects: vec![SubjectHistory {
                readings: Vec::new(),
                id: "two in a row".to_string(),
                entry: 0.0,
                exit: 1.0,
                events: vec![Event { time: 1.0 / 83.0, mark: 0 }, Event { time: 2.0 / 83.0, mark: 1 }],
                segments: vec![CovariateSegment { start: 0.0, row: 0 }],
            }],
        };
        let nodes = expand_nodes(&cohort, 9, 0).expect("nodes");
        let subject = &nodes.subjects[0];
        let value = |gh: &GaussHermite, eta0: [f64; 2], loadings: [f64; 2]| {
            let inputs = SubjectInputs {
                log_noise: &[],
                nodes: subject,
                eta0: &eta0.repeat(subject.len()),
                loadings: &loadings,
                rates: &[1.0],
                time_scale: 1.0,
                gh,
                continuation_gap: 0.0,
                log_normaliser: None,
            };
            subject_marginal(&inputs, Evaluation::Value).expect("value").loglik
        };
        let (loading, step) = (2.418155684083, 1e-3);
        for (order, off, bent) in [(9, 4e-3, 0.05), (17, 2e-5, 5e-3)] {
            let gh = GaussHermite::new(order).expect("rule");
            let [below, at, above] = [-step, 0.0, step]
                .map(|by| value(&gh, [-2.322849441915, -2.453600823990], [loading + by, 2.141150411301]));
            let curvature = (2.0 * at - below - above) / (step * step);
            assert!((at + 3.582438385).abs() < off, "order {order}: value {at}");
            assert!((curvature - 0.41928).abs() < bent, "order {order}: curvature {curvature}");
        }
        let steep = value(&GaussHermite::new(33).expect("rule"), [-2.5; 2], [8.8; 2]);
        assert!((steep + 11.124552).abs() < 0.1, "at a loading of 8.8: value {steep}");
    }

    /// A slow atom's first smoothed marginal is right although it is far narrower than its
    /// filtered density (#3013): after 41 events at a rate of 0.0026 node 0's filtered law is
    /// nearly the prior, and its smoothed law has mean 1.95 and standard deviation 0.21. On the
    /// filtered grid it is lost between the nodes. The reference is a forward-backward pass
    /// on a uniform grid, where the trapezoid rule is exact to rounding for densities this smooth.
    #[test]
    fn slow_atom_first_smoothed_marginal_is_resolved_at_the_filter_accuracy_3013() {
        use ndarray::Array2;
        let n_nodes = 41;
        let spacing = 0.15;
        let (rate, loading, eta) = (2.6e-3, 0.845, 0.53);
        let nodes = SubjectNodes {
            first_row: 0,
            times: (0..n_nodes).map(|n| n as f64 * spacing).collect(),
            gaps: vec![spacing; n_nodes - 1],
            weights: vec![spacing; n_nodes],
            exposures: Array2::from_elem((n_nodes, 1), spacing),
            counts: Array2::from_elem((n_nodes, 1), 1.0),
            covariate_rows: vec![0; n_nodes],
            readings: vec![Vec::new(); n_nodes],
        };

        let states: Vec<f64> = (-300..=300).map(|i| f64::from(i) * 0.02).collect();
        let phi = (-rate * spacing).exp();
        let innovation = 1.0 - phi * phi;
        let likelihood: Vec<f64> = states
            .iter()
            .map(|&z| {
                let eta = log_intensity(&eta, &[loading], &[z], None);
                (eta - spacing * eta.exp()).exp()
            })
            .collect();
        // `β_n(z) = E[lik_{n+1} β_{n+1} | z_n = z]` up to a constant, from the last node back.
        let mut beta = vec![1.0; states.len()];
        for _ in 1..n_nodes {
            let next: Vec<f64> = states
                .iter()
                .map(|z| {
                    states
                        .iter()
                        .zip(likelihood.iter().zip(&beta))
                        .map(|(to, (l, b))| (-(to - phi * z).powi(2) / (2.0 * innovation)).exp() * l * b)
                        .sum()
                })
                .collect();
            let top = next.iter().copied().fold(0.0, f64::max);
            beta = next.iter().map(|b| b / top).collect();
        }
        let density: Vec<f64> = states
            .iter()
            .zip(likelihood.iter().zip(&beta))
            .map(|(z, (l, b))| (-0.5 * z * z).exp() * l * b)
            .collect();
        let mass: f64 = density.iter().sum();
        let mean = density.iter().zip(&states).map(|(d, z)| d * z).sum::<f64>() / mass;
        let variance = density.iter().zip(&states).map(|(d, z)| d * (z - mean).powi(2)).sum::<f64>() / mass;
        assert!(mean > 1.5, "the smoothed law must sit off the prior");

        let eta0 = vec![eta; n_nodes];
        for order in [9, 17] {
            let gh = GaussHermite::new(order).unwrap();
            let inputs = SubjectInputs {
                log_noise: &[],
                nodes: &nodes, eta0: &eta0, loadings: &[loading], rates: &[rate], time_scale: 1.0,
                gh: &gh, continuation_gap: 0.0, log_normaliser: None,
            };
            let moments = latent_state_moments(&inputs, default_quadrature_tolerance()).unwrap();
            let (found_mean, found_sd) = (moments[0].0[0], moments[0].1[0].sqrt());
            assert!(
                (found_mean - mean).abs() < 1e-5 && (found_sd - variance.sqrt()).abs() < 1e-5,
                "order {order}: N({found_mean}, {found_sd}²) against N({mean}, {}²)", variance.sqrt()
            );
        }
    }
}
