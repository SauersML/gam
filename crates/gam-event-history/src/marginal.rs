//! Marginal likelihood of one subject's event history over its latent chain,
//! with its gradient and Hessian in the coefficient space the subject sees:
//! the per-mark coefficients `β_d` (through the design rows of its nodes),
//! the loadings `a`, and the coefficients of the fitted rates.
//!
//! The log-intensity of mark `d` at a node is
//!
//! ```text
//! η_d(z) = η⁰_d − ½ Σ_k a_{dk}² + Σ_k a_{dk} z_k
//! ```
//!
//! The atoms are stationary and standard at every time, so
//! `E_z exp(Σ_k a_{dk} z_k) = exp(½ Σ_k a_{dk}²)` and the shift cancels it:
//! `exp(η⁰_d)` is the population-average intensity whatever the loadings,
//! and the latent term is the individual deviation from it. Without the
//! shift, raising the heterogeneity would raise the population rate unless
//! the baseline moved to compensate.
//!
//! A measured mark is a reading of the state instead of a rate: its value at a node
//! is `y = η⁰_d + a_d · z + σ_d ε` with standard normal `ε`, whose mean over the
//! atoms is `η⁰_d` without a shift. Its node term is Gaussian in the state, and the
//! grids and kernels integrate it exactly ([`super::chain::Readings`]).
//!
//! The chain is marginalised by forward filtering on the adaptive product
//! Gauss-Hermite grid of [`super::chain`]; derivatives come from the two
//! identities that hold for any latent-variable model whose complete-data
//! log-likelihood `L_c` is a sum of node terms and gap terms:
//!
//! ```text
//! ∂ℓ/∂θ     = E[∂L_c/∂θ | y]                                   (Fisher)
//! ∂²ℓ/∂θ∂θᵀ = E[∂²L_c/∂θ∂θᵀ | y] + Cov(∂L_c/∂θ | y)             (Louis)
//! ```
//!
//! The covariance is of the complete-data score `g = Σ_n v_n(z_n) + Σ_g
//! t_g(z_g, z_{g+1})`, a sum of node and gap functions. Its second moment is
//! accumulated in one forward sweep: by the Markov property, the past of the
//! chain given `z_m` is independent of the data after `m`, so the running
//! conditional expectation `C_m(z) = E[Σ_{n≤m} v_n + Σ_{g<m} t_g | z_m = z,
//! y_{≤m}]` is enough to form `E[(Σ_{n<m} v_n) v_mᵀ | y]` as an expectation
//! under the smoothed marginal at `m`, and it propagates forward through
//! the same transition kernel the filter uses:
//! `C_{m+1}(z') = E[C_m(z) + t_m(z, z') | z_{m+1} = z', y_{≤m}]`, an
//! expectation under the kernel's normalised inner weights
//! ([`ForwardKernel`]). Nothing of size `S × S` is ever stored
//! per gap and no pair table over nodes is formed: the cost is linear in the
//! node count and in the coefficient count, and the Hessian is assembled in
//! coefficient space directly.
//!
//! Every function this pass carries is bounded: a score, a smoothed
//! conditional expectation, or a polynomial moment of the transition. Only
//! the smoother residual `log β` is interpolated, on cubic splines, and only
//! its expectations under the smoothed marginal enter. The Hessian is
//! therefore Louis' identity evaluated by the same quadrature as the value:
//! it agrees with the second derivative of the computed value to the
//! quadrature error the fit's certificate bounds, while the gradient the
//! inner Newton uses is the exact derivative of the computed value (see
//! [`super::family`]).

use super::chain::{
    AtomTransition, BackwardKernel, FactorMark, ForwardKernel, GaussHermite, Grid, LogFactor, Readings,
    SourceGivenTarget, SplitDensity, axis_order, covariance_factor, log_standard_prior, log_sum_exp,
    log_sums_exp, predicted_covariance, product, transposed,
};
use super::cohort::{EventHistoryError, SubjectNodes};
use super::scalar::{Jet, add_real, exp, ln, recip, sqrt, square};
use gam_math::nested_dual::JetField;
use gam_math::roundoff::accumulation_growth;
use ndarray::ArrayView2;
use std::collections::HashMap;
use std::sync::Arc;

/// Everything one subject's marginal needs, in the caller's scalar type.
pub(crate) struct SubjectInputs<'a, S> {
    pub nodes: &'a SubjectNodes,
    /// Population node log-intensities `η⁰`, index `n * marks + d`.
    pub eta0: &'a [S],
    /// Loadings, index `d * atoms + k`.
    pub loadings: &'a [S],
    /// The dimensionless rate `ν = rate · time_scale` per atom. This is the
    /// coefficient the fit carries: near zero the likelihood is smooth in it
    /// with finite curvature, where its logarithm would be flat, so a static
    /// frailty is a wall the coefficient can sit on rather than a plateau it
    /// runs along.
    pub rates: &'a [S],
    pub time_scale: f64,
    pub gh: &'a GaussHermite,
    /// Elapsed time between a supplied filtered state and the first node;
    /// zero unless [`forward_filter`] continues from an earlier state.
    pub continuation_gap: f64,
    /// The risk-set normaliser `log M_d(t)` at every node, index
    /// `n * marks + d`. `None` centres on the stationary prior instead, the
    /// constant `½|a_d|²` (see `super::preserve`).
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
/// mark order, then the loadings (`marks × atoms`), then the fitted rates in
/// atom order, then the log noise scales of [`SubjectInputs::log_noise`].
pub(crate) struct Coefficients<'a, S> {
    /// Per mark, the design rows of this subject's nodes (`n × p_d`).
    pub designs: &'a [ArrayView2<'a, f64>],
    /// Per atom, the first and second derivative of its rate `ν` in the rate's
    /// coefficient; `None` where the rate is held.
    pub charts: &'a [Option<[S; 2]>],
    /// `∂ log M_d/∂θ_q` at every node, index `(n * marks + d) * total + q` over
    /// all `total` coefficients; given with [`SubjectInputs::log_normaliser`].
    pub normaliser_slopes: Option<&'a [S]>,
}

/// Marginal log-likelihood and what [`Evaluation::Derivatives`] adds to it, empty
/// when not requested. The gradient is not among it: a fit takes the exact derivative
/// of the computed value, from an evaluation in jets.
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
    /// The log-likelihood with its node scores and Louis Hessian. Both
    /// read the backward smoother, whose every marginal is certified against
    /// `tolerance`, the relative accuracy the fit's quadrature is certified
    /// to (`super::family::EventHistorySpec::quadrature_tolerance`): the
    /// derivative pass inherits the forward pass's certificate instead of
    /// silently dropping mass ([`smoothed_marginal`]).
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

/// The centred baseline of mark `d`: `η⁰ − log M_d`, with `log M_d` the
/// normaliser that makes `exp(η⁰)` the intensity averaged over the declared
/// population. Without one the population is the stationary prior and the
/// normaliser is the constant `½|a_d|²`; with one it is the risk set's, and
/// it is a function of time (see `super::preserve`).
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
/// A rate whose `κ = ν · gap / T` is not positive would make the innovation
/// variance zero and the transition a singular Gaussian; the fit keeps `ν`
/// inside the band its breakpoints resolve, so reaching it is a numerical failure
/// to report, not a limit to take.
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

/// A bivariate polynomial in the start and end coordinates of one atom
/// across one gap, degree at most four in each variable.
#[derive(Clone)]
struct GapPolynomial<S> {
    /// `c[a * 5 + b]` multiplies `z^a u^b`.
    c: Vec<S>,
    /// Structural support: which coefficients were ever set. A coefficient
    /// whose value happens to be zero may still carry derivative channels,
    /// so sparsity is tracked by construction, never read off the value.
    present: Vec<bool>,
}

impl<S: JetField> GapPolynomial<S> {
    fn zero(like: &S) -> Self {
        Self {
            c: vec![like.constant_like(0.0); 25],
            present: vec![false; 25],
        }
    }

    fn set(&mut self, a: usize, b: usize, value: S) {
        self.c[a * 5 + b] = value;
        self.present[a * 5 + b] = true;
    }

    /// The terms ever set: the powers of `z` and `u`, and the coefficient.
    fn terms(&self) -> impl Iterator<Item = (usize, usize, &S)> {
        self.c
            .iter()
            .zip(&self.present)
            .enumerate()
            .filter(|(_, (_, present))| **present)
            .map(|(at, (coefficient, _))| (at / 5, at % 5, coefficient))
    }

    /// The value at `(z, u)` of a polynomial of degree at most two in each.
    fn quadratic(&self, z: &S, u: &S) -> S {
        let powers = |x: &S| [x.constant_like(1.0), x.clone(), square(x)];
        let (z, u) = (powers(z), powers(u));
        self.terms().fold(z[0].constant_like(0.0), |sum, (a, b, coefficient)| {
            sum.add(&coefficient.mul(&z[a]).mul(&u[b]))
        })
    }

    fn scaled(&self, factor: &S) -> Self {
        Self {
            c: self.c.iter().map(|v| v.mul(factor)).collect(),
            present: self.present.clone(),
        }
    }

    fn add(&self, other: &Self) -> Self {
        Self {
            c: self
                .c
                .iter()
                .zip(other.c.iter())
                .map(|(x, y)| x.add(y))
                .collect(),
            present: self
                .present
                .iter()
                .zip(other.present.iter())
                .map(|(x, y)| x | y)
                .collect(),
        }
    }

    /// The product, whose degree must stay at most four in each variable.
    fn mul(&self, other: &Self) -> Self {
        let mut out = Self::zero(&self.c[0]);
        for (a, b, x) in self.terms() {
            for (a2, b2, y) in other.terms() {
                let sum = out.c[(a + a2) * 5 + b + b2].add(&x.mul(y));
                out.set(a + a2, b + b2, sum);
            }
        }
        out
    }
}

/// The score `t = ∂ ln p(z'|z) / ∂θ` of one atom across one gap in the
/// coefficient `θ` of its rate, and `∂t/∂θ`, as polynomials in the start state
/// `z` and the standardised innovation `u = (z' − φz)/√(1 − φ²)`. `gap` is the
/// elapsed time in units of the time scale, so `φ = e^{−ν gap}`, and `chart`
/// holds `ν'(θ)` and `ν''(θ)`.
///
/// In these coordinates every coefficient stays bounded as the gap shrinks
/// (`φ → 1`, `q → 0`): each is a product of a `1/q` power with the matching
/// power of `dφ/dθ = −gap ν' φ ∝ q`, and products lose no precision. The
/// monomial expansion in `(z, z')` carries coefficients of order `1/q²` that
/// cancel to `O(1)` and destroy the quadrature moments in floating point. Where
/// the state does not move across the gap both are zero.
fn gap_score_polynomials<S: JetField>(
    transition: &AtomTransition<S>,
    gap: f64,
    chart: &[S; 2],
) -> (GapPolynomial<S>, GapPolynomial<S>) {
    let phi = &transition.phi;
    let v = &transition.innovation;
    if v.value() == 0.0 {
        return (GapPolynomial::zero(phi), GapPolynomial::zero(phi));
    }
    let along = chart[0].scale(-gap);
    let dphi = phi.mul(&along);
    let d2phi = phi.mul(&square(&along).add(&chart[1].scale(-gap)));
    let inv_v = recip(v);
    let inv_root_v = sqrt(&inv_v);
    let inv_v2 = square(&inv_v);
    let phi2 = square(phi);
    // dL/dφ = (φ/v)(1 − u²) + z u / √v
    let mut dl = GapPolynomial::zero(phi);
    dl.set(0, 0, phi.mul(&inv_v));
    dl.set(0, 2, phi.mul(&inv_v).neg());
    dl.set(1, 1, inv_root_v.clone());
    // d²L/dφ² = (1+φ²)/v² − z²/v + 4φ z u / v^{3/2} − (1+3φ²) u²/v²
    let mut d2l = GapPolynomial::zero(phi);
    d2l.set(0, 0, add_real(&phi2, 1.0).mul(&inv_v2));
    d2l.set(2, 0, inv_v.neg());
    d2l.set(1, 1, phi.mul(&inv_v).mul(&inv_root_v).scale(4.0));
    d2l.set(0, 2, add_real(&phi2.scale(3.0), 1.0).mul(&inv_v2).neg());
    (dl.scaled(&dphi), d2l.scaled(&square(&dphi)).add(&dl.scaled(&d2phi)))
}

/// Pairwise (tree) sum of `terms`: rounding error grows like `log₂ n`
/// rather than `n`, which keeps a log-likelihood summed over thousands of
/// node terms resolvable at the level a Newton acceptance test needs.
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
    /// Its curvature in `η_d`, `−∂²/∂η_d²`, at every grid point: `w e^{η}`
    /// for a counting mark, `1/σ²` for a reading. Zero exactly where the mark
    /// contributes nothing at this node.
    pub curvature: Vec<S>,
    /// Whether each mark's curvature is anything but zero at this node, so
    /// the accumulation can skip the marks that carry no term.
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
    // The score and curvature are read only by the accumulation that forms
    // the gradient and Hessian. A grid placement pass, or a filter run for a
    // forecast, needs the node's value alone — and these two vectors are
    // `marks × size` of the caller's scalar, which for a seeded dual is the
    // largest thing the node touches.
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
        // A mark with no exposure at this node has no compensator and so no
        // curvature: its intensity is never formed, which is the work the risk
        // sets save.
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
/// Every filtered density is the exponential of its log and every grid
/// weight is positive, so the exact variance of the quadrature law is
/// positive; a non-positive or non-finite one is a numerical failure,
/// reported as such rather than floored into a plausible small number.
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

/// Multiply a predicted density on `grid`, given by its logarithm, by the node
/// factor `exp(ell − shift)` and normalise, all in the log domain:
/// `ln c = lse_i(ln p̂_i + ell_i − shift + ln w_i)` and
/// `ln α_i = ln p̂_i + ell_i − shift − ln c`. Nothing is formed that can
/// underflow to a zero or a subnormal before it is normalised.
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
        // Every term is `ln p̂_i + ell_i − shift + ln w_i`, so the refusal names
        // which of the three carried no mass: how many of each are not finite, and
        // the largest finite value each reached.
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
    /// conditioned on since the last gap, for the kernel out of this node.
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
    /// The log predictive probability of the node's counts given the history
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
/// the node's grid, `f_prior` the factors the conditioned-on density already
/// carried explicitly (across a gap of zero length), and the counting marks' term
/// kept as the function it is. A reading joins `s`: the node's grid already
/// follows it, so against that grid's Gaussian `s` stays as smooth as it was.
pub(crate) fn conditioned_density<S: JetField>(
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
    SplitDensity { smooth: with_readings(smooth, likelihood), factor }
}

/// `smooth` plus the node's readings, on the grid `likelihood` was formed on.
fn with_readings<S: JetField>(smooth: Vec<S>, likelihood: &NodeLikelihood<S>) -> Vec<S> {
    match &likelihood.read {
        Some((_, values)) => smooth.iter().zip(values).map(|(s, value)| s.add(value)).collect(),
        None => smooth,
    }
}

/// Where a node's grid goes: at the posterior mean, with the predictive
/// spread.
///
/// The grid's Gauss-Hermite rule integrates the filtered density against the
/// grid's Gaussian envelope, exactly when their ratio is a polynomial of
/// degree below twice the order. The Poisson node factor is not: after an
/// event the log ratio is the log-intensity `a z` minus its exposure-weighted
/// exponential, and on a grid placed at the *predicted* moments the posterior
/// mass sits off the envelope's centre. Re-centring the grid on the posterior
/// mean absorbs the tilt into the envelope (a tilted Gaussian is a shifted
/// Gaussian) and leaves a ratio that is flat where the mass is. The forward
/// kernel out of the node interpolates only the smooth part of the density
/// and evaluates the node factor exactly ([`SplitDensity`]).
///
/// The spread stays the predictive one. The Poisson node factor is
/// log-concave with at most linear growth in `z`, so the posterior is
/// dominated by a shifted Gaussian of the predictive variance: against that
/// envelope the ratio is a bounded, mild tilt, and the quadrature is benign
/// at any order. Scaling the envelope down to the posterior variance would
/// leave the integrand's Gaussian tails outside it and break the quadrature
/// instead (a survival forecast above one is the symptom). The variance still
/// narrows across nodes, through the predictive recursion. A node whose
/// likelihood factor is much sharper than the predictive spread (a large
/// integrated intensity at one node) makes the ratio a narrow bump that the
/// rule resolves only at high order; the mesh refinement of the fit is what
/// keeps every node mildly informative.
fn filter_start<S: JetField>(
    gh: &GaussHermite,
    like: &S,
    rates: &[S],
    node_terms: &dyn Fn(&Grid<S>, bool) -> NodeLikelihood<S>,
    derivatives: bool,
    label: &str,
) -> Result<FilteredNode<S>, EventHistoryError> {
    let grid = placed_grid(gh, &Grid::standard(gh, axis_order(rates), like), node_terms, label)?;
    let log_predicted = log_standard_prior(&grid, like);
    filtered_node(grid, Vec::new(), log_predicted, node_terms, derivatives, label)
}

/// The grid a node conditions on: at the posterior mean its factor gives the
/// Gaussian envelope of the `predictive` grid, with that grid's spread. Readings of
/// the state come first: they narrow the envelope itself, exactly. The
/// envelope has the predicted density's own mean and covariance, and any centre
/// near the posterior mean serves: the density is evaluated on this grid through
/// the forward kernel, not through the envelope.
fn placed_grid<S: JetField>(
    gh: &GaussHermite,
    predictive: &Grid<S>,
    node_terms: &dyn Fn(&Grid<S>, bool) -> NodeLikelihood<S>,
    label: &str,
) -> Result<Grid<S>, EventHistoryError> {
    let node = node_terms(predictive, false);
    let Some((readings, _)) = &node.read else {
        return centred_grid(gh, predictive, &predictive.log_envelope(), &node, label);
    };
    let given = predictive.given(gh, readings);
    let mut node = node_terms(&given, false);
    // The envelope of `given` holds the readings already. They leave the node, not the
    // envelope, whose mass of one `condition` relies on.
    if let Some((_, values)) = node.read.take() {
        for (ell, value) in node.ell.iter_mut().zip(&values) {
            *ell = ell.sub(value);
        }
        node.shift = node.ell.iter().map(|v| v.value()).fold(f64::NEG_INFINITY, f64::max);
    }
    centred_grid(gh, &given, &given.log_envelope(), &node, label)
}

/// `grid` moved to the mean of the density `log_density` on it given `node`.
fn centred_grid<S: JetField>(
    gh: &GaussHermite,
    grid: &Grid<S>,
    log_density: &[S],
    node: &NodeLikelihood<S>,
    label: &str,
) -> Result<Grid<S>, EventHistoryError> {
    let state = condition(grid, log_density, &node.ell, node.shift, label)?;
    let (means, _) = posterior_moments(grid, &state.alpha, label)?;
    Ok(grid.recentred(gh, means))
}

/// The node conditioned on `grid`, which `transitions` reached with the
/// density `log_predicted`.
fn filtered_node<S: JetField>(
    grid: Grid<S>,
    transitions: Vec<AtomTransition<S>>,
    log_predicted: Vec<S>,
    node_terms: &dyn Fn(&Grid<S>, bool) -> NodeLikelihood<S>,
    derivatives: bool,
    label: &str,
) -> Result<FilteredNode<S>, EventHistoryError> {
    let likelihood = node_terms(&grid, derivatives);
    let state = condition(&grid, &log_predicted, &likelihood.ell, likelihood.shift, label)?;
    let density =
        conditioned_density(log_predicted.clone(), None, &likelihood, &state.log_normaliser);
    Ok(FilteredNode {
        grid: Arc::new(grid),
        transitions,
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
    previous_grid: &Grid<S>,
    previous_log_alpha: &[S],
    previous_density: &SplitDensity<S>,
    transitions: &[AtomTransition<S>],
    label: &str,
) -> Result<(Grid<S>, Vec<S>), EventHistoryError> {
    if !transitions.is_empty() && transitions.iter().all(|t| t.innovation.value() == 0.0) {
        return Ok((previous_grid.clone(), previous_log_alpha.to_vec()));
    }
    let alpha: Vec<S> = previous_log_alpha.iter().map(exp).collect();
    let grid = predictive_grid(gh, previous_grid, &alpha, transitions, label)?;
    let log_predicted =
        ForwardKernel::new(gh, previous_grid, previous_density, &grid, transitions).log_predicted();
    Ok((grid, log_predicted))
}

/// Predict the filtered node `from` across one gap and condition on the next, on a
/// grid placed at the posterior mean with the predictive spread (see
/// [`filter_start`]).
fn filter_step<S: Jet>(
    gh: &GaussHermite,
    from: &FilteredNode<S>,
    transitions: Vec<AtomTransition<S>>,
    node_terms: &dyn Fn(&Grid<S>, bool) -> NodeLikelihood<S>,
    derivatives: bool,
    label: &str,
) -> Result<FilteredNode<S>, EventHistoryError> {
    if !transitions.is_empty() && transitions.iter().all(|t| t.innovation.value() == 0.0) {
        let likelihood = node_terms(&from.grid, derivatives);
        let state = condition(&from.grid, &from.log_alpha, &likelihood.ell, likelihood.shift, label)?;
        // The state does not move: the density conditioned on is the previous
        // one, whose explicit factors stay explicit.
        let density = conditioned_density(from.density.smooth.clone(), Some(&from.density.factor),
            &likelihood, &state.log_normaliser);
        return Ok(FilteredNode { grid: Arc::clone(&from.grid), transitions,
            log_predicted: from.log_alpha.clone(), log_alpha: state.log_alpha,
            alpha: state.alpha, log_normaliser: state.log_normaliser, likelihood, density });
    }
    let predictive = predictive_grid(gh, &from.grid, &from.alpha, &transitions, label)?;
    let grid = placed_grid(gh, &predictive, node_terms, label)?;
    let log_predicted =
        ForwardKernel::new(gh, &from.grid, &from.density, &grid, &transitions).log_predicted();
    filtered_node(grid, transitions, log_predicted, node_terms, derivatives, label)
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

/// The log predictive probability of all of a chain's counts and its last filtered
/// node, for a caller that reads no node between.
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

/// Evaluate one subject's marginal log-likelihood and, when requested, its
/// Fisher gradient and Louis Hessian in coefficient space.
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
    // ---- forward filter ------------------------------------------------
    let compensated = vec![true; marks];
    let Evaluation::Derivatives { tolerance, coefficients } = evaluation else {
        let (loglik, _) = filter_to_end(inputs, None, &compensated)?;
        return Ok(SubjectOutput { loglik, hessian: Vec::new(), scores: Vec::new() });
    };
    let Coefficients { designs, charts, normaliser_slopes } = coefficients;
    let loading_start: usize = designs.iter().map(|design| design.ncols()).sum();
    let rate_start = loading_start + marks * atoms;
    let noise_start = rate_start + charts.iter().flatten().count();
    let total = noise_start + inputs.log_noise.len();
    if designs.len() != marks
        || designs.iter().any(|design| design.nrows() != n_nodes)
        || charts.len() != atoms
        || normaliser_slopes.map(<[S]>::len) != inputs.log_normaliser.map(|_| n_nodes * marks * total)
    {
        return Err(numerical("subject marginal received coefficients of the wrong shape"));
    }
    let filtered = filter_nodes(inputs, &compensated, true)?;
    let evidence: Vec<S> = filtered.iter().map(|node| node.log_evidence()).collect();
    let loglik = total_evidence(&evidence)?;

    // ---- backward pass: smoother residual and innovation moments ----------
    // Static atoms put every node on the one whole-history grid of
    // `static_state::filter`, with no gap between nodes to score.
    let is_static = crate::static_state::is_static(inputs.rates);
    let rated: Vec<(usize, usize, &[S; 2])> = charts
        .iter()
        .enumerate()
        .filter_map(|(k, chart)| chart.as_ref().map(|chart| (k, chart)))
        .enumerate()
        .map(|(i, (k, chart))| (k, rate_start + i, chart))
        .collect();
    let rated_atoms: Vec<usize> = rated.iter().map(|(k, _, _)| *k).collect();
    let smoothed_chain = backward_smoother(inputs, &filtered, &compensated, &rated_atoms, tolerance)?;

    // ---- the complete-data score of a node -------------------------------
    // The complete-data node term is `y η − w e^η` with
    // `η = η⁰ − log M_d + a_d · z`, so with `s = y − w e^η` and `c = w e^η`
    //   ∂L/∂θ_q = s ∂η/∂θ_q,
    //   ∂²L/∂θ_q∂θ_r = −c ∂η/∂θ_q ∂η/∂θ_r + s ∂²η/∂θ_q∂θ_r.
    // Every slope of `η` is `x_{q,c} ψ_c(z)` over the basis `ψ_0 = 1` and
    // `ψ_{k+1} = ζ_{dk}`, the derivative of `η` in the loading `a_{dk}`.
    //
    // Which centring is in force decides the slopes and the second derivative.
    // Under the stationary prior's `log M_d = ½|a_d|²`, `ζ_{dk} = z_k − a_{dk}`
    // and `∂²η/∂a_{dk}∂a_{dj} = −δ_{kj}`. Under a reference population's
    // normaliser (`super::preserve`), `log M_d` is a function of every
    // coefficient that does not read the state: `ζ_{dk} = z_k`, every slope
    // takes `−∂log M_d/∂θ_q` in the constant function, and the term
    // `−s ∂²log M_d` needs only the posterior mean of `s`, which is returned
    // in `scores` for the caller to contract with the reference law's own
    // second derivatives.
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

    // ---- forward sweep: Fisher mean and Louis second moment ---------------
    // `carried[q * size + i]` is `C_m(z_i)[q]`, the conditional expectation
    // given `z_m = z_i` and the data up to `m` of the complete-data score
    // accumulated over the nodes and gaps before `m`, on node `m`'s filtered
    // grid; `carried_smoothed` is the same function on the node's smoothed
    // grid, where it has one (see [`backward_smoother`]). Every expectation
    // of node `m` is a sum over the smoothed grid, so it contracts against
    // `carried_smoothed`; `carried` is what moves to the next node, because
    // `C_{m+1} = F[α_m C_m] / p̂_{m+1}` needs its operand beside `α_m`, and
    // the forward operator then evaluates it on both of node `m+1`'s grids.
    // Neither is ever interpolated without the filtered envelope.
    //
    // `mean` is `E[g | y]`. `hessian` collects `E[∂²L_c + g gᵀ | y]` up to its
    // antisymmetric part: with `v` the score of node `m`, the products
    // `C vᵀ + v Cᵀ + v vᵀ` are the symmetric part of `v (2C + v)ᵀ`, which one
    // contraction forms.
    let mut mean = vec![zero.clone(); total];
    let mut hessian = vec![zero.clone(); total * total];
    let mut scores = Vec::with_capacity(n_nodes * marks);
    // Without atoms there is no latent state to be uncertain about: the
    // complete-data likelihood *is* the observed one and its score has no
    // posterior spread, so only the expected curvature and the mean are formed.
    let latent_variance = atoms > 0;
    let nothing_on = |size: usize| vec![zero.clone(); if latent_variance { total * size } else { 0 }];
    let mut carried: Vec<S> = nothing_on(filtered[0].grid.size());
    let mut carried_smoothed: Option<Vec<S>> =
        smoothed_chain.grids[0].as_ref().map(|grid| nothing_on(grid.size()));
    for m in 0..n_nodes {
        let grid = smoothed_chain.grid(m, &filtered);
        let size = grid.size();
        // `W(i) = w_i s(i)`: the smoothed probability of grid point `i`.
        let w: Vec<S> =
            grid.weights.iter().zip(&smoothed_chain.marginals[m]).map(|(w, density)| w.mul(density)).collect();
        // The node's scores and curvatures, formed once with the node factor
        // itself, on the smoothed grid.
        let own_likelihood =
            smoothed_chain.grids[m].as_ref().map(|grid| inputs.node_likelihood(grid, m, &compensated, true));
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
        // Without atoms nothing is carried and no gap has a score.
        if !latent_variance {
            continue;
        }
        // The node's functions join the carried vectors.
        match carried_smoothed.as_mut() {
            Some(on_smoothed) => {
                on_smoothed.iter_mut().zip(&own).for_each(|(to, own)| *to = to.add(own));
                let filtered_grid = &filtered[m].grid;
                absorb(&mut carried, &slopes, &scores_on(filtered_grid, &filtered[m].likelihood), filtered_grid.size());
            }
            None => carried.iter_mut().zip(&own).for_each(|(to, own)| *to = to.add(own)),
        }
        // The gap carries the latent moments across it and scores the fitted
        // rates. Static atoms do not move: on the one whole-history grid
        // `z_{m+1} = z_m`, so `E[C_m(z_m) | z_{m+1} = z]` is `C_m(z)` itself.
        if m + 1 == n_nodes || is_static {
            continue;
        }
        // ---- gap m: (m, m+1) ------------------------------------------------
        let next = &filtered[m + 1];
        let transitions = &next.transitions;
        let moments = &smoothed_chain.innovation_moments[m];
        let gap = nodes.gaps[m] / inputs.time_scale;
        let polys: Vec<(GapPolynomial<S>, GapPolynomial<S>)> =
            rated.iter().map(|(k, _, chart)| gap_score_polynomials(&transitions[*k], gap, chart)).collect();
        // Powers `z_k^a`, `a ≤ 4`, of the start coordinate of each atom with a
        // fitted rate on node m's smoothed grid, where the gap's expectations
        // are taken.
        let powers: Vec<Vec<Vec<S>>> = rated_atoms
            .iter()
            .map(|&k| {
                let mut powers = vec![vec![zero.constant_like(1.0); size]];
                for a in 0..4 {
                    powers.push((0..size).map(|i| powers[a][i].mul(grid.coordinate(i, k))).collect());
                }
                powers
            })
            .collect();
        let exponents = |innovations: &[(usize, usize)]| -> Vec<u8> {
            let mut exponents = vec![0u8; atoms];
            for &(atom, power) in innovations {
                exponents[atom] = power as u8;
            }
            exponents
        };
        // Σ_{a,b} c[a][b] z_k^a E[u_k^b | z, data] on grid m, weighted.
        let start_function = |i: usize, poly: &GapPolynomial<S>| -> Vec<S> {
            let mut out = vec![zero.clone(); size];
            for (a, b, coefficient) in poly.terms() {
                let moment = &moments[&exponents(&[(rated_atoms[i], b)])];
                for (g, slot) in out.iter_mut().enumerate() {
                    *slot = slot.add(&coefficient.mul(&powers[i][a][g]).mul(&moment[g]));
                }
            }
            out.iter().zip(&w).map(|(value, w)| w.mul(value)).collect()
        };
        let contracted = carried_smoothed.as_ref().unwrap_or(&carried);
        for (i, (k, slot, _)) in rated.iter().enumerate() {
            let (t, dt) = &polys[i];
            let score = start_function(i, t);
            mean[*slot] = score.iter().fold(mean[*slot].clone(), |sum, x| sum.add(x));
            hessian[slot * total + slot] = start_function(i, &dt.add(&t.mul(t)))
                .iter()
                .fold(hessian[slot * total + slot].clone(), |sum, x| sum.add(x));
            // E[C_m t_k]: the gap score against everything carried so far
            // (nodes ≤ m and gaps < m), by the Markov property through z_m.
            for r in 0..total {
                let value = dot(&score, &contracted[r * size..(r + 1) * size]);
                hessian[slot * total + r] = hessian[slot * total + r].add(&value.scale(2.0));
            }
            // E[t_k t_j] for the other fitted rates of the same gap.
            for (i2, (j, slot2, _)) in rated.iter().enumerate().skip(i + 1) {
                let mut value = zero.clone();
                for (a, b, ck) in t.terms() {
                    for (a2, b2, cj) in polys[i2].0.terms() {
                        let moment = &moments[&exponents(&[(*k, b), (*j, b2)])];
                        let coefficient = ck.mul(cj);
                        for g in 0..size {
                            value = value.add(
                                &w[g].mul(&coefficient).mul(&powers[i][a][g]).mul(&powers[i2][a2][g]).mul(&moment[g]),
                            );
                        }
                    }
                }
                hessian[slot * total + slot2] = hessian[slot * total + slot2].add(&value.scale(2.0));
            }
        }
        // ---- propagate the carried vector to node m+1's grids ------------------
        // C_{m+1}(z') = E[C_m(z) | z', y_{≤m}], plus the gap score's own
        // expectation E[t_g | z', y_{≤m}] in its rate's slot, both under the
        // forward kernel's normalised inner weights at every target point: the
        // carried functions through their Lagrange interpolant on the SOURCE
        // grid, the gap polynomial exactly at the inner points. Every weight is
        // positive and sums to one, so each propagated value is a bounded
        // average of bounded functions wherever the predicted density is.
        //
        // The carrier is read on node m's smoothed grid where it has one. The
        // conditional `p(z_m | z_{m+1}, y_{≤m}) ∝ α_m(z)·f(z'|z)` is the same on
        // either grid, but on a slow atom's early nodes the filtered grid is as
        // wide as the prior, and the truncation of `C_m(z) ≈ e^{a z}` there,
        // `(a·hull)^G / G!`, stops the Hessian from converging in `G`. The mass
        // for a `z'` in node m+1's smoothed region sits on the smoothed grid.
        //
        // The density the kernel is built from is the filtered one either way:
        // `ln α_m = ln p̂_m + f_m`, with the smooth half read at the source
        // grid's points (`Smoothed::predicted`) and `f_m` the explicit node
        // factor, which is a function and not grid values, so it travels
        // unchanged. Nothing about the conditional changes — only where it is
        // sampled.
        //
        // `carried` still moves on the filtered chain: the last node has no
        // smoothed grid of its own, and its expectations contract against that
        // carrier.
        //
        // A gap of zero length leaves the state where it is: `z' = z`, the
        // carried functions pass through unchanged, and the gap's score is
        // identically zero (its `κ` does not depend on the rate). The filtered
        // grid does not move across it, so `carried` stays as it is; node
        // m+1's smoothed grid is a grid of its own, and the kernel, whose
        // inner rule collapses onto `z = z'/φ` at `q = 0`, carries the
        // functions to it.
        let propagate = |from: &Grid<S>, density: &SplitDensity<S>, values: &[S], target: &Grid<S>| -> Vec<S> {
            let kernel = ForwardKernel::new(inputs.gh, from, density, target, transitions);
            let mut propagated = nothing_on(target.size());
            for rows in kernel.rows() {
                let batch = rows.targets.len();
                let transfer = rows.transfer();
                for (values, to) in
                    values.chunks_exact(from.size()).zip(propagated.chunks_exact_mut(target.size()))
                {
                    for (value, shares) in values.iter().zip(transfer.chunks_exact(batch)) {
                        for (to, share) in to[rows.targets.clone()].iter_mut().zip(shares) {
                            *to = to.add(&share.mul(value));
                        }
                    }
                }
                for ((k, slot, _), (t, _)) in rated.iter().zip(&polys) {
                    let (innovations, states) = kernel.innovations(&rows.targets, *k);
                    let mut expected = vec![zero.clone(); batch];
                    for (at, (w, (u, z))) in rows.weights.iter().zip(innovations.iter().zip(&states)).enumerate() {
                        let sum = &mut expected[at % batch];
                        *sum = sum.add(&w.mul(&t.quadratic(z, u)));
                    }
                    let to = &mut propagated[slot * target.size()..][rows.targets.clone()];
                    to.iter_mut().zip(&expected).for_each(|(to, expected)| *to = to.add(expected));
                }
            }
            propagated
        };
        let source = &filtered[m];
        carried_smoothed = smoothed_chain.grids[m + 1].as_ref().map(|target| {
            match (carried_smoothed.as_ref(), smoothed_chain.predicted[m].as_ref()) {
                (Some(values), Some(smooth)) => {
                    let density = SplitDensity { smooth: smooth.clone(), factor: source.density.factor.clone() };
                    propagate(grid, &density, values, target)
                }
                _ => propagate(&source.grid, &source.density, &carried, target),
            }
        });
        if transitions.iter().any(|t| t.innovation.value() != 0.0) {
            carried = propagate(&source.grid, &source.density, &carried, &next.grid);
        }
    }

    // ---- assemble ----------------------------------------------------------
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

/// What the backward pass yields: the grid every node's smoothed marginal
/// lives on, that marginal (normalised to a probability), and the smoothed
/// innovation moments every gap's rate scores need, on the grid of the gap's
/// start node.
struct Smoothed<S> {
    /// A node's own smoothed grid, or `None` where the smoothed marginal
    /// lives on the node's filtered grid: the last node, whose smoothed
    /// marginal is its filtered one, and every node of a static chain.
    grids: Vec<Option<Grid<S>>>,
    /// `ln p̂_n` and the node's readings on the node's own smoothed grid: the SMOOTH
    /// half of the filtered log density `ln α_n = ln p̂_n + f_n`, and the only half that is
    /// bound to a grid. `f_n` is a [`LogFactor`], the explicit node function the
    /// kernel evaluates wherever it needs it, so the filtered density on the
    /// smoothed grid is `SplitDensity { smooth: predicted[n], factor:
    /// filtered[n].density.factor }` — the same density the filtered grid
    /// carries, read at the smoothed grid's points. `None` exactly where
    /// `grids[n]` is.
    predicted: Vec<Option<Vec<S>>>,
    marginals: Vec<Vec<S>>,
    innovation_moments: Vec<HashMap<Vec<u8>, Vec<S>>>,
}

impl<S> Smoothed<S> {
    /// The grid node `n`'s smoothed marginal lives on.
    fn grid<'a>(&'a self, n: usize, filtered: &'a [Arc<FilteredNode<S>>]) -> &'a Grid<S> {
        self.grids[n].as_ref().unwrap_or(&filtered[n].grid)
    }
}

/// A density `exp(log raw + log β)` on `grid`, normalised to a probability,
/// with the mass its unresolved points carry certified against `tolerance`.
///
/// `β` alone overflows on a wide hull (it is a future-likelihood ratio,
/// astronomically large where `raw` is astronomically small), so the product
/// is never formed as a value. Each point's mass `ln w_i + ln raw_i + ln β_i`
/// is summed by [`log_sum_exp`] and every point is divided by that total in
/// the log, which bounds each normalised value by `1/w_i` before anything is
/// exponentiated.
///
/// What the log domain cannot repair is a point whose `raw` is the noise the
/// `operators` interpolating kernels left in the density: `β` there is finite
/// and the product is a number, but the number stands on nothing. The mass on
/// points under [`resolved_share`] of the peak is measured, and a share of the
/// marginal's mass above `tolerance` is refused: a smoothed marginal most of
/// whose mass is roundoff is a typed failure, not a renormalised answer.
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
    // Every share is at most one, since `log_total` dominates each term, so
    // the sum needs no shift and cannot overflow.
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
/// The future likelihood `lik_{n+1} β_{n+1}` is an exponential in the state
/// after an event, so it is never interpolated as a value: its logarithm
/// is interpolated (relative accuracy), and what is carried backward is
/// `log β_n = log E[lik_{n+1} β_{n+1} / c_{n+1} | z_n]`, a bounded smooth
/// function, plus the smoothed innovation moments
/// `E[Π_k u_k^{e_k} | z_n, data]` of every gap over the atoms `rated`, whose
/// gap scores the caller forms.
/// Kernel rows are streamed and reduced to those moments; no `S × S`
/// allocation is formed.
///
/// Each node's smoothed marginal gets a grid of its own. The filtered grid
/// is placed where the data up to the node put the state; the smoothed
/// marginal is where the whole history puts it, and for a slow atom the two
/// part: the filtered density at an early node is as wide as the prior, the
/// smoothed one is as narrow as every later event makes it, and a
/// degree-`G−1` interpolant on the filtered grid resolves that narrow bump
/// only at high order. So the node's smoothed grid is placed one-shot at the
/// Rauch-Tung-Striebel moments — the node's filtered moments `m_f, V_f`
/// combined with the next node's smoothed moments `m', V'` through the law
/// `z | z' ~ N(m_f + J (z' − Φ m_f), C)` of the node's state given the next
/// ([`SourceGivenTarget`]):
///   `m_s = m_f + J (m' − Φ m_f)`,  `V_s = C + J V' Jᵀ`,
/// exact for a Gaussian chain and a close envelope otherwise. The density
/// `p̂_n lik_n β_n` is then evaluated on it: `p̂_n` through the forward
/// operator from the previous node's filtered grid (the prior at the first
/// node), `lik_n` exactly, and `β_n` by the inner Gauss-Hermite rule over
/// the innovation, with `log β_{n+1}` interpolated on the next node's
/// smoothed grid. The last node's smoothed marginal is its filtered one.
fn backward_smoother<S: Jet>(
    inputs: &SubjectInputs<'_, S>,
    filtered: &[Arc<FilteredNode<S>>],
    compensated: &[bool],
    rated: &[usize],
    tolerance: f64,
) -> Result<Smoothed<S>, EventHistoryError> {
    let n_nodes = filtered.len();
    let last = &filtered[n_nodes - 1];
    if crate::static_state::is_static(inputs.rates) {
        return Ok(Smoothed { grids: vec![None; n_nodes], predicted: vec![None; n_nodes],
            marginals: vec![last.alpha.clone(); n_nodes], innovation_moments: Vec::new() });
    }
    let atoms = inputs.rates.len();
    let gh = inputs.gh;
    let like = &inputs.eta0[0];
    let zero = like.constant_like(0.0);
    let n_gaps = n_nodes.saturating_sub(1);
    // How many interpolating forward kernels each node's FILTERED density
    // came through, so the smoother can say what noise it carries
    // ([`resolved_share`]). The first node's density is the
    // standard prior evaluated on its own grid, which interpolates nothing,
    // and a gap whose atoms all have zero innovation is one [`filter_step`]
    // carries the previous density across unchanged.
    let mut filter_operators = Vec::with_capacity(n_nodes);
    let mut through = 0usize;
    for node in filtered {
        if !node.transitions.is_empty()
            && node.transitions.iter().any(|t| t.innovation.value() != 0.0)
        {
            through += 1;
        }
        filter_operators.push(through);
    }
    let mut innovation_exponents: Vec<Vec<u8>> = Vec::new();
    for (i, &k) in rated.iter().enumerate() {
        for b in 0..=4u8 {
            let mut e = vec![0u8; atoms];
            e[k] = b;
            innovation_exponents.push(e);
        }
        for &j in &rated[i + 1..] {
            for b in 1..=2u8 {
                for b2 in 1..=2u8 {
                    let mut e = vec![0u8; atoms];
                    e[k] = b;
                    e[j] = b2;
                    innovation_exponents.push(e);
                }
            }
        }
    }
    let mut grids: Vec<Option<Grid<S>>> = vec![None; n_nodes];
    let mut predicted: Vec<Option<Vec<S>>> = vec![None; n_nodes];
    let mut marginals: Vec<Vec<S>> = vec![Vec::new(); n_nodes];
    let mut log_beta: Vec<Vec<S>> = vec![Vec::new(); n_nodes];
    log_beta[n_nodes - 1] = vec![zero.clone(); last.grid.size()];
    // The last node's smoothed marginal is its filtered one, so it carries
    // the filter's own kernels and no further one.
    marginals[n_nodes - 1] = smoothed_marginal(&last.grid, &last.log_alpha, &log_beta[n_nodes - 1],
        gh, filter_operators[n_nodes - 1], tolerance, &format!("node {}", n_nodes - 1))?;
    let mut innovation_moments: Vec<HashMap<Vec<u8>, Vec<S>>> = vec![HashMap::new(); n_gaps];
    for n in (0..n_gaps).rev() {
        let label = format!("node {n}");
        let transitions = &filtered[n + 1].transitions;
        let next = grids[n + 1].as_ref().unwrap_or(&filtered[n + 1].grid);
        // ---- the node's smoothed grid, at the Rauch-Tung-Striebel moments --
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
        // ---- `p̂_n lik_n` on it -------------------------------------------
        // One more interpolating kernel than the previous node's filtered
        // density came through, except at node 0, where the prior is
        // evaluated on the smoothed grid exactly.
        let (log_predicted, operators) = if n == 0 {
            (log_standard_prior(&grid, like), 0)
        } else {
            let previous = &filtered[n - 1];
            (
                ForwardKernel::new(gh, &previous.grid, &previous.density, &grid,
                    &filtered[n].transitions)
                    .log_predicted(),
                filter_operators[n - 1] + 1,
            )
        };
        let likelihood = inputs.node_likelihood(&grid, n, compensated, false);
        let log_raw: Vec<S> = log_predicted
            .iter()
            .zip(likelihood.ell.iter())
            .map(|(p, e)| p.add(&add_real(e, -likelihood.shift)))
            .collect();
        // `log_predicted` is kept whole below: it is the smooth half of this
        // node's filtered density, and the Louis carried vector is propagated
        // from this grid rather than the filtered one (#3013 slice 2).
        // ---- `log β_n` on it ----------------------------------------------
        // The node's log-likelihood is an explicit formula, so it is
        // evaluated exactly at every inner point; only the smoother residual
        // `log β_{n+1}` is interpolated.
        let arriving = &filtered[n + 1].likelihood;
        let kernel = BackwardKernel::new(gh, next, transitions, arriving.read.as_ref().map(|(readings, _)| readings));
        let factor =
            kernel.around(&normalised_factor(arriving, &filtered[n + 1].log_normaliser));
        let mut log_beta_n = Vec::with_capacity(size);
        let mut moments: Vec<(&Vec<u8>, Vec<f64>, Vec<S>)> = innovation_exponents
            .iter()
            .map(|e| (e, kernel.innovation_power(e), vec![zero.clone(); size]))
            .collect();
        let starts: Vec<Vec<S>> = (0..size).map(|i| grid.state(i)).collect();
        for starts in starts.chunks(kernel.batch()) {
            let batch = starts.len();
            let terms = kernel.terms(starts, &factor, &log_beta[n + 1]);
            let log_totals = log_sums_exp(&terms, batch);
            if !moments.is_empty() {
                let weights: Vec<S> = terms
                    .iter()
                    .enumerate()
                    .map(|(at, term)| exp(&term.sub(&log_totals[at % batch])))
                    .collect();
                let innovations: Vec<Option<Vec<Vec<S>>>> = starts.iter().map(|start| kernel.innovations(start)).collect();
                for (e, powers, moment) in &mut moments {
                    let moment = &mut moment[log_beta_n.len()..][..batch];
                    for (p, (weights, power)) in weights.chunks_exact(batch).zip(powers.iter()).enumerate() {
                        for ((moment, w), innovations) in moment.iter_mut().zip(weights).zip(&innovations) {
                            *moment = moment.add(&match innovations {
                                None => w.scale(*power),
                                Some(by_atom) => {
                                    let powers =
                                        e.iter().zip(by_atom).flat_map(|(&e, u)| std::iter::repeat_n(&u[p], usize::from(e)));
                                    powers.fold(w.clone(), |product, u| product.mul(u))
                                }
                            });
                        }
                    }
                }
            }
            log_beta_n.extend(log_totals);
        }
        marginals[n] =
            smoothed_marginal(&grid, &log_raw, &log_beta_n, gh, operators, tolerance, &label)?;
        log_beta[n] = log_beta_n;
        innovation_moments[n] = moments.into_iter().map(|(e, _, moment)| (e.clone(), moment)).collect();
        grids[n] = Some(grid);
        predicted[n] = Some(with_readings(log_predicted, &likelihood));
    }
    Ok(Smoothed {
        grids,
        predicted,
        marginals,
        innovation_moments,
    })
}

/// The posterior mean and covariance of the latent state at every node of a
/// subject given its whole history: the moments of the smoothed marginal on
/// each node's smoothed grid. Per node, the mean over the atoms and the row-major
/// `atoms × atoms` covariance.
///
/// `tolerance` is the relative accuracy the fit's quadrature is certified to;
/// a node whose smoothed marginal rests on more than that share of
/// unresolved mass is refused rather than reported ([`smoothed_marginal`]).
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
    let smoothed = backward_smoother(inputs, &filtered, &compensated, &[], tolerance)?;
    Ok(smoothed
        .marginals
        .iter()
        .enumerate()
        .map(|(n, density)| {
            let grid = smoothed.grid(n, &filtered);
            let mut mean = vec![0.0; atoms];
            for i in 0..grid.size() {
                let w = grid.weights[i] * density[i];
                for k in 0..atoms {
                    mean[k] += w * grid.coordinate(i, k);
                }
            }
            let mut covariance = vec![0.0; atoms * atoms];
            for i in 0..grid.size() {
                let w = grid.weights[i] * density[i];
                for k in 0..atoms {
                    let dk = grid.coordinate(i, k) - mean[k];
                    for j in 0..atoms {
                        covariance[k * atoms + j] += w * dk * (grid.coordinate(i, j) - mean[j]);
                    }
                }
            }
            (mean, covariance)
        })
        .collect())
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
/// Every value conditions on the history before the spell's end alone, so
/// appending later nodes cannot change it. A dynamic factor's filter places
/// every node's grid from the history before it, so its running normalisers
/// and predicted densities are these quantities. A static factor's
/// [`forward_filter`] resolves only the whole history, so its spells are
/// ratios of prefix integrals (`super::static_state::spells`).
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
            before_reading.as_ref().map_or((&*filtered[n].grid, &filtered[n].log_predicted), |(grid, log)| (grid, log));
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

/// `E[λ_d(z)]` for every mark under a density on a grid, given by its
/// logarithm: the expected intensity of each mark at a node.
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

    /// A constant future-likelihood ratio cancels in the normalisation, so a
    /// smoothed marginal under `log β = c` is the one under `log β = 0`
    /// however large `c` is. That is the property the value-domain
    /// normalisation did not have: it formed `exp(log raw + log β)` before
    /// dividing, so at `c = 800` every point overflowed to infinity and the
    /// whole marginal was refused for having infinite mass, while the
    /// exponent `log raw + c − (c + ln Σ …)` is representable throughout
    /// (#4559).
    ///
    /// The bar is the arithmetic. Four roundings fall on an exponent of
    /// magnitude `c`: adding `c` to each point's log mass, adding it back
    /// after the log-sum-exp, and the same two on the returned point; the
    /// largest log mass carries its own into the shift and into the total,
    /// so six is the count, and the two marginals agree to `expm1(γ₆ c)`
    /// relatively.
    #[test]
    fn a_constant_smoother_residual_cancels_however_large_it_is_4559() {
        let gh = GaussHermite::new(9).expect("rule");
        let grid = Grid::standard(&gh, vec![0], &0.0_f64);
        let size = grid.size();
        // Any constant in `log_raw` cancels too, so the prior's normalising
        // constant is left off: this is the standard Gaussian's log density
        // up to it.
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
            assert!(
                (s - p).abs() <= band * p,
                "point {i}: the marginal under log β = {residual} reads {s:e}, the one under \
                 log β = 0 reads {p:e}, apart by {:.3e} relative, past the {band:.3e} that six \
                 roundings of an exponent of magnitude {residual} carry",
                (s - p).abs() / p
            );
        }
        // The normalised marginal integrates to one over the grid. The
        // weights make the round trip `ln` then `exp` inside the normaliser,
        // each of the `size` log masses is exponentiated and summed, its
        // logarithm is taken, each point is exponentiated again, and this
        // sum multiplies and adds `size` terms of its own.
        let mass: f64 = grid.weights.iter().zip(plain.iter()).map(|(w, p)| w * p).sum();
        assert!(
            (mass - 1.0).abs() <= accumulation_growth(3 * size + 5),
            "the normalised marginal integrates to {mass}, not to one within the {:.3e} that \
             {} roundings carry",
            accumulation_growth(3 * size + 5),
            3 * size + 5
        );
    }

    /// The smoother refuses a marginal whose unresolved points carry more
    /// than the quadrature's own tolerance of its mass, and accepts the same
    /// mass distribution when those points are resolved (#4559, #3998).
    ///
    /// Both arms put one point of an otherwise flat grid at the peak and
    /// every other point at a density `f` of it; the residual `log β` at one
    /// off-peak point is set so that point carries exactly the peak's mass,
    /// which is half the total — ten times the tolerance. The arms differ
    /// only in `f`: a tenth of the resolution bar ([`resolved_share`]) in the
    /// first and ten times it in the second. So the refusal is about what the
    /// representation resolves, not about where the mass sits.
    #[test]
    fn a_marginal_resting_on_unresolved_points_is_refused_4559() {
        let gh = GaussHermite::new(9).expect("rule");
        let grid = Grid::standard(&gh, vec![0], &0.0_f64);
        let size = grid.size();
        let operators = 3;
        let tolerance = default_quadrature_tolerance();
        let bar = resolved_share(&gh, grid.dimension(), operators, tolerance);
        assert!(
            bar > 0.0 && bar < 1.0,
            "the resolution bar {bar:e} must sit between the grid's noise and its peak"
        );
        // Order nine puts the peak at the middle node; the carrier is the
        // first, which the fixture drives with the residual.
        let (peak, carrier) = (size / 2, 0);
        let mut refusal_message = None;
        for (factor, resolved) in [(0.1 * bar, false), (10.0 * bar, true)] {
            let log_factor = factor.ln();
            let log_raw: Vec<f64> = (0..size)
                .map(|i| if i == peak { 0.0 } else { log_factor })
                .collect();
            // The carrier point holds exactly the peak's mass:
            // `w_c f e^B = w_p`, so `B = ln(w_p / (w_c f))`.
            let carrier_residual = (grid.weights[peak] / (grid.weights[carrier] * factor)).ln();
            let log_beta: Vec<f64> = (0..size)
                .map(|i| if i == carrier { carrier_residual } else { 0.0 })
                .collect();
            let outcome =
                smoothed_marginal(&grid, &log_raw, &log_beta, &gh, operators, tolerance, "carrier");
            match (resolved, outcome) {
                (true, Ok(marginal)) => {
                    let carried = grid.weights[carrier] * marginal[carrier];
                    let at_peak = grid.weights[peak] * marginal[peak];
                    // Both masses are rebuilt from exponents of magnitude
                    // `|ln f| + |B|`, six roundings apart (as above).
                    let band = accumulation_growth(6) * (log_factor.abs() + carrier_residual.abs());
                    assert!(
                        (carried - at_peak).abs() <= band * at_peak,
                        "the resolved carrier holds {carried:e} of the mass against the peak's \
                         {at_peak:e}, apart by more than the {band:.3e} the fixture's own \
                         exponents carry; it is built to hold exactly as much"
                    );
                }
                (true, Err(error)) => panic!(
                    "a marginal whose every point stands above {bar:e} of the peak was refused: {error}"
                ),
                (false, Ok(_)) => panic!(
                    "half the marginal's mass sits on a point at {factor:e} of the peak, under the \
                     resolution bar {bar:e}, and it was accepted"
                ),
                (false, Err(error)) => refusal_message = Some(error.to_string()),
            }
        }
        let refusal = refusal_message.expect("the unresolved arm must refuse");
        assert!(
            refusal.contains("smoothed marginal's mass"),
            "the refusal must name the mass the unresolved points hold: {refusal}"
        );
    }

    #[test]
    fn transition_polynomials_are_exact_scores_of_the_log_density() {
        // Finite differences are permitted in tests: the gap polynomial must
        // equal the derivative of the log transition density in the rate's
        // coefficient, here `ν = e^θ`.
        let z = 0.4;
        let zp = -0.2;
        let gap = 0.6;
        let log_density = |theta: f64| {
            let phi = (-(theta.exp() * gap)).exp();
            let v = 1.0 - phi * phi;
            -0.5 * (2.0 * std::f64::consts::PI * v).ln() - (zp - phi * z).powi(2) / (2.0 * v)
        };
        let theta = -0.3;
        let h = 1e-5;
        let fd1 = (log_density(theta + h) - log_density(theta - h)) / (2.0 * h);
        let fd2 =
            (log_density(theta + h) - 2.0 * log_density(theta) + log_density(theta - h)) / (h * h);
        let rate = theta.exp();
        let kappa = rate * gap;
        let transition = AtomTransition::new(&kappa);
        let (t, dt) = gap_score_polynomials(&transition, gap, &[rate, rate]);
        let phi = (-kappa).exp();
        let u = (zp - phi * z) / (1.0 - phi * phi).sqrt();
        let evaluate = |c: &[f64]| -> f64 {
            let mut total = 0.0;
            for a in 0..5 {
                for b in 0..5 {
                    total += c[a * 5 + b] * z.powi(a as i32) * u.powi(b as i32);
                }
            }
            total
        };
        assert!(
            (evaluate(&t.c) - fd1).abs() < 1e-7,
            "score {} vs fd {fd1}",
            evaluate(&t.c)
        );
        assert!(
            (evaluate(&dt.c) - fd2).abs() < 1e-5,
            "score derivative {} vs fd {fd2}",
            evaluate(&dt.c)
        );
    }

    /// The Louis sweep and a nested jet of the computed value read one grid at
    /// every node (#2965). `subject_marginal` places a subject's grids through
    /// `filter_nodes`, with derivatives at the scalar for the one and without
    /// them for the other. The tests comparing the two take the grids' positions
    /// and weights as the rule both evaluate, so a route that placed its own grid
    /// would owe their rounding. For static and dynamic atoms at two orders,
    /// every node's positions and weights must be the same doubles.
    #[test]
    fn the_louis_sweep_and_a_jet_read_bit_identical_grids_2965() {
        use crate::scalar::{Rows, TANGENT_WIDTH};
        use ndarray::Array2;
        type Block = Rows<Rows<f64, TANGENT_WIDTH>, TANGENT_WIDTH>;
        fn grid_bits<S: JetField>(grid: &Grid<S>) -> Vec<u64> {
            let mut bits: Vec<u64> = grid.weights.iter().map(|w| w.value().to_bits()).collect();
            bits.extend(grid.centre.iter().chain(&grid.factor).map(|x| x.value().to_bits()));
            bits.extend((0..grid.size()).flat_map(|i| grid.state(i)).map(|z| z.value().to_bits()));
            bits
        }
        let times = [0.0, 0.3, 0.7, 1.0];
        let events = [0.0, 1.0, 0.0, 1.0];
        let n_nodes = times.len();
        let nodes = SubjectNodes {
            first_row: 0,
            times: times.to_vec(),
            gaps: times.windows(2).map(|w| w[1] - w[0]).collect(),
            weights: vec![0.25; n_nodes],
            exposures: Array2::from_elem((n_nodes, 1), 0.25),
            counts: Array2::from_shape_fn((n_nodes, 1), |(n, _)| events[n]),
            covariate_rows: vec![0; n_nodes],
            readings: vec![Vec::new(); n_nodes],
        };
        let beta = [-0.4, 0.3];
        let loadings = [0.8, 0.5];
        // Coordinate `q` of `[β | a]` seeded on both levels of the block jet;
        // a `q` past the width seeds a constant.
        let seed = |value: f64, q: usize| -> Block {
            let tangent: [f64; TANGENT_WIDTH] = std::array::from_fn(|k| f64::from(k == q));
            Rows::seed(Rows::seed(value, tangent), tangent)
        };
        let eta0: Vec<f64> = times.iter().map(|t| beta[0] + beta[1] * t).collect();
        let block_eta0: Vec<Block> = times.iter().zip(&eta0)
            .map(|(t, eta)| seed(beta[0], 0).add(&seed(beta[1], 1).scale(*t)).with_value(*eta))
            .collect();
        let block_loadings = [seed(loadings[0], 2), seed(loadings[1], 3)];
        let mut compared = 0;
        for rates in [[0.0, 0.0], [0.6, 1.1]] {
            let block_rates = [seed(rates[0], TANGENT_WIDTH), seed(rates[1], TANGENT_WIDTH)];
            for order in [9, 17] {
                let gh = GaussHermite::new(order).unwrap();
                let louis_inputs = SubjectInputs {
                    log_noise: &[],
                    nodes: &nodes, eta0: &eta0, loadings: &loadings, rates: &rates, time_scale: 1.0,
                    gh: &gh, continuation_gap: 0.0, log_normaliser: None,
                };
                let block_inputs = SubjectInputs {
                    log_noise: &[],
                    nodes: &nodes, eta0: &block_eta0, loadings: &block_loadings, rates: &block_rates,
                    time_scale: 1.0, gh: &gh, continuation_gap: 0.0, log_normaliser: None,
                };
                let louis = filter_nodes(&louis_inputs, &[true], true).unwrap();
                let block = filter_nodes(&block_inputs, &[true], false).unwrap();
                for (n, (l, b)) in louis.iter().zip(&block).enumerate() {
                    let (l, b) = (grid_bits(&l.grid), grid_bits(&b.grid));
                    compared += l.len();
                    assert_eq!(l, b, "rates {rates:?}, order {order}, node {n}: the Louis sweep and the jet read different grids");
                }
            }
        }
        eprintln!("compared {compared} grid positions and weights");
        assert!(compared > 0, "no grid was compared");
    }

    /// A slow atom's first smoothed marginal is resolved at the forward
    /// filter's own accuracy (#3013). The fixture is the issue's: 41 evenly
    /// spaced recurrent events on [0, 6], η = 0.53, loading 0.845, rate
    /// 2.6e-3. Node 0's filtered density there is essentially the N(0, 1)
    /// prior, while its smoothed marginal has seen every event and sits near
    /// z ≈ 1.95 with σ ≈ 0.21, two filtered σ off centre and five times
    /// narrower. The reference is a dense forward-backward pass on a uniform
    /// grid; the trapezoid rule is spectrally accurate for these analytic
    /// integrands, and the reference's own error is measured by doubling
    /// its spacing.
    ///
    /// The bar is derived, not chosen. The smoothed marginal at node 0 is
    /// built from the forward filter, whose own error at order G is visible
    /// at the last node, where smoothed and filtered coincide. So at every
    /// order node 0's smoothed mean and standard deviation must be within the
    /// larger of that last-node error and the reference's own error. On the
    /// filtered grid (the smoother before this issue) node 0 misses by
    /// orders of magnitude more than the filter's error.
    #[test]
    fn slow_atom_first_smoothed_marginal_is_resolved_at_the_filter_accuracy_3013() {
        use ndarray::Array2;
        let n_nodes = 41;
        let spacing = 0.15;
        let rate = 2.6e-3;
        let loading = 0.845;
        let eta0_value = 0.53;
        let times: Vec<f64> = (0..n_nodes).map(|n| n as f64 * spacing).collect();
        let nodes = SubjectNodes {
            first_row: 0,
            times: times.clone(),
            gaps: times.windows(2).map(|w| w[1] - w[0]).collect(),
            weights: vec![spacing; n_nodes],
            exposures: Array2::from_elem((n_nodes, 1), spacing),
            counts: Array2::from_elem((n_nodes, 1), 1.0),
            covariate_rows: vec![0; n_nodes],
            readings: vec![Vec::new(); n_nodes],
        };
        let eta0 = vec![eta0_value; n_nodes];
        let loadings = [loading];
        let rates = [rate];
        let phi = (-rate * spacing).exp();
        let q = 1.0 - phi * phi;
        // (mean, sd) of node 0's smoothed marginal and of the last node's
        // filtered one, by dense forward-backward at spacing `h` over ±8.
        let dense = |h: f64| -> [(f64, f64); 2] {
            let half = (8.0 / h).round() as i64;
            let zs: Vec<f64> = (-half..=half).map(|i| i as f64 * h).collect();
            let size = zs.len();
            let likelihood: Vec<f64> = {
                let log: Vec<f64> = zs
                    .iter()
                    .map(|&z| {
                        let eta = log_intensity(&eta0_value, &loadings, &[z], None);
                        eta - spacing * eta.exp()
                    })
                    .collect();
                let top = log.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                log.iter().map(|l| (l - top).exp()).collect()
            };
            let normalise = |v: Vec<f64>| -> Vec<f64> {
                let top = v.iter().cloned().fold(0.0_f64, f64::max);
                v.into_iter().map(|x| x / top).collect()
            };
            // The kernel is negligible past 12 innovation σ.
            let reach = (12.0 * q.sqrt() / h).ceil() as i64;
            let kernel = |from: f64, to: f64| (-(to - phi * from).powi(2) / (2.0 * q)).exp();
            let moments = |density: &[f64]| -> (f64, f64) {
                let mass: f64 = density.iter().sum();
                let mean = density.iter().zip(&zs).map(|(d, z)| d * z).sum::<f64>() / mass;
                let variance = density
                    .iter()
                    .zip(&zs)
                    .map(|(d, z)| d * (z - mean).powi(2))
                    .sum::<f64>()
                    / mass;
                (mean, variance.sqrt())
            };
            let first: Vec<f64> = zs
                .iter()
                .zip(&likelihood)
                .map(|(&z, l)| (-0.5 * z * z).exp() * l)
                .collect();
            let mut forward = normalise(first.clone());
            let mut beta = vec![1.0; size];
            for _ in 1..n_nodes {
                // Forward: from `from` to every `to` in reach of φ·from.
                let mut predicted = vec![0.0; size];
                // Backward: to every `from` whose φ·from reaches `to`.
                let carried: Vec<f64> = likelihood.iter().zip(&beta).map(|(l, b)| l * b).collect();
                let mut backward = vec![0.0; size];
                for i in 0..size {
                    let centre = (phi * zs[i] / h).round() as i64 + half;
                    let lo = (centre - reach).max(0) as usize;
                    let hi = ((centre + reach) as usize).min(size - 1);
                    for j in lo..=hi {
                        let k = kernel(zs[i], zs[j]);
                        predicted[j] += forward[i] * k;
                        backward[i] += k * carried[j];
                    }
                }
                forward = normalise(predicted.iter().zip(&likelihood).map(|(p, l)| p * l).collect());
                beta = normalise(backward);
            }
            let smoothed: Vec<f64> = first.iter().zip(&beta).map(|(a, b)| a * b).collect();
            [moments(&smoothed), moments(&forward)]
        };
        let [smoothed, last] = dense(0.002);
        let [coarse_smoothed, coarse_last] = dense(0.004);
        let reference_error = [
            (smoothed.0 - coarse_smoothed.0).abs(),
            (smoothed.1 - coarse_smoothed.1).abs(),
            (last.0 - coarse_last.0).abs(),
            (last.1 - coarse_last.1).abs(),
        ]
        .into_iter()
        .fold(0.0_f64, f64::max);
        eprintln!(
            "dense: node 0 smoothed N({:.8}, {:.8}²), last filtered N({:.8}, {:.8}²), reference error {reference_error:.2e}",
            smoothed.0, smoothed.1, last.0, last.1
        );
        assert!(smoothed.0 > 1.5, "the fixture's smoothed marginal must sit off the prior");
        // Two quantities, measured at every order: node 0's SMOOTHED marginal,
        // which the backward pass makes, and the last node's, which is its
        // filtered one and so is the forward filter's.
        let orders = [9usize, 17, 33];
        let mut measured: Vec<((f64, f64), (f64, f64))> = Vec::with_capacity(orders.len());
        for &order in &orders {
            let gh = GaussHermite::new(order).unwrap();
            let inputs = SubjectInputs {
                log_noise: &[],
                nodes: &nodes, eta0: &eta0, loadings: &loadings, rates: &rates, time_scale: 1.0,
                gh: &gh, continuation_gap: 0.0, log_normaliser: None,
            };
            let moments = latent_state_moments(&inputs, default_quadrature_tolerance()).unwrap();
            measured.push((
                (moments[0].0[0], moments[0].1[0].sqrt()),
                (moments[n_nodes - 1].0[0], moments[n_nodes - 1].1[0].sqrt()),
            ));
        }
        // Each claim is read against ITS OWN convergence in the Gauss-Hermite
        // order. The error of order `o` telescopes onto the finest order's,
        // `|e_o| ≤ Σ_{k ≥ o} |m_k − m_{k+1}| + |e_finest|`, and the finest is
        // bounded by the move into it under the halving premise every ladder
        // here rests on (`|e_finest| ≤ |e_prev|/2` gives `|e_finest| ≤ |m_prev −
        // m_finest|`; Gauss-Hermite convergence on this smooth integrand is far
        // faster). A single move is not a bound on an order's error: order 9
        // missed by 3.73e-6 against a largest move of 3.57e-6. Every bar is
        // floored by the dense reference's own error, since nothing here
        // resolves below that.
        let bars = |pick: &dyn Fn(&((f64, f64), (f64, f64))) -> (f64, f64)| -> Vec<f64> {
            let moves: Vec<f64> = measured
                .windows(2)
                .map(|pair| {
                    let (coarse, fine) = (pick(&pair[0]), pick(&pair[1]));
                    (coarse.0 - fine.0).abs().max((coarse.1 - fine.1).abs())
                })
                .collect();
            let finest = moves.last().copied().unwrap_or(0.0);
            (0..measured.len())
                .map(|o| (moves[o..].iter().sum::<f64>() + finest).max(reference_error))
                .collect()
        };
        let smoother_bars = bars(&|m| m.0);
        let filter_bars = bars(&|m| m.1);
        eprintln!(
            "bars by order: smoother {smoother_bars:.3?}, forward filter {filter_bars:.3?}, \
             dense reference {reference_error:.3e}"
        );
        for ((&order, &(node_0, final_node)), (&smoother_bar, &filter_bar)) in orders
            .iter()
            .zip(&measured)
            .zip(smoother_bars.iter().zip(&filter_bars))
        {
            let (mean_error, sd_error) = (node_0.0 - smoothed.0, node_0.1 - smoothed.1);
            let (last_mean, last_sd) = (final_node.0 - last.0, final_node.1 - last.1);
            eprintln!(
                "order {order}: node 0 error ({mean_error:+.3e}, {sd_error:+.3e}) against {smoother_bar:.3e}; \
                 last node error ({last_mean:+.3e}, {last_sd:+.3e}) against {filter_bar:.3e}"
            );
            assert!(
                mean_error.abs() <= smoother_bar && sd_error.abs() <= smoother_bar,
                "order {order}: node 0's smoothed marginal N({:.6}, {:.6}²) misses the dense N({:.6}, {:.6}²) by \
                 ({mean_error:+.3e}, {sd_error:+.3e}), past the {smoother_bar:.3e} its moves across the finer \
                 orders bound",
                node_0.0, node_0.1, smoothed.0, smoothed.1
            );
            assert!(
                last_mean.abs() <= filter_bar && last_sd.abs() <= filter_bar,
                "order {order}: the last node's filtered marginal N({:.6}, {:.6}²) misses the dense \
                 N({:.6}, {:.6}²) by ({last_mean:+.3e}, {last_sd:+.3e}), past the {filter_bar:.3e} the \
                 forward filter's moves across the finer orders bound",
                final_node.0, final_node.1, last.0, last.1
            );
        }
    }
}
