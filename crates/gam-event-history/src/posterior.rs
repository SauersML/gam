//! Forecasts averaged over the posterior of the model's coefficients.
//!
//! A forecast probability is nonlinear in the coefficients `θ`, so its
//! posterior mean `E_θ[P(· | data, θ)]` is not the probability at the fitted
//! `θ̂`, nor at any averaged coefficient. The final probabilities are averaged
//! over draws from the posterior ([`CoefficientPosterior`]), and every draw
//! carries its own reference evolution and refilters the history.
//!
//! A forecast is accurate enough when its numerical error is small beside its
//! own posterior standard deviation: within the fit's `quadrature_tolerance`
//! of it, the unit the fit certifies its coefficients in. Three errors are held
//! to that. The window's mesh and its Gauss-Hermite rule are shared by every
//! draw, and each is read against the next finer one at `θ̂`; while either does
//! not pass, the worse of the two is refined. Refining one until it passes
//! before looking at the other does not end: at too low an order the rule's
//! error changes with the mesh, and halves at best when the cells do. The third
//! is the standard error of the average.
//!
//! Draws come in pairs, at a standard normal point `u` and at `−u`, so what is odd
//! in `u` cancels from the mean, and pairs are added until the standard error
//! passes, and with it the standard error of the reported standard deviation. The
//! mean of a pair varies no more than a single draw does, so `1 + tolerance⁻²`
//! pairs always resolve the mean, whatever the number of coefficients, and no more
//! are drawn. A pair is seeded by its number: a forecast is reproducible, and
//! forecasts of different subjects are averaged over the same coefficients.
//!
//! Most of a forecast's spread is what each direction of the posterior does alone,
//! and two pairs along a direction give that without any sampling
//! ([`along_axes`]). The draws then only have to supply what the directions do
//! together. For the standard deviation this decides: the rate of a mark with hardly
//! an event behind it is so skewed that draws alone would need far more than
//! `tolerance⁻²` pairs.

use super::chain::GaussHermite;
use super::cohort::EventHistoryError;
use super::covariance::eigenmodes;
use super::forecast::Forecast;
use super::predictor::{EventHistoryPredictor, ParameterState};
use super::window::{Window, WindowSpec};
use gam_linalg::roundoff::SymmetricAssembly;
use ndarray::{Array1, Array2, Array3, Axis, Zip, s};
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, StandardNormal};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f64::consts::FRAC_1_SQRT_2;
use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError};

/// Pairs in the first batch, which the mesh and the rule are judged by. A
/// standard deviation read from `n` pairs is uncertain by about `1/√(2n)`: 18 %
/// here.
const FIRST_PAIRS: usize = 16;

/// Pairs a mean rate is summed over at once.
const BATCH: usize = 64;

/// Pairs along each direction of the posterior ([`axis_rule`]).
const AXIS_PAIRS: usize = 2;

/// The positive points of the five-point Gauss-Hermite rule for a standard normal
/// variable, with their weights. The rule integrates polynomials of degree nine, and a
/// mark's rate is one of degree three along a direction of its own ([`MarkSkew`]).
fn axis_rule() -> [(f64, f64); AXIS_PAIRS] {
    let root = 10.0_f64.sqrt();
    [((5.0 - root).sqrt(), (7.0 + 2.0 * root) / 60.0), ((5.0 + root).sqrt(), (7.0 - 2.0 * root) / 60.0)]
}

/// The Hermite polynomials of degree one to three: under a standard normal `u` each has
/// mean zero and variance one, and no two of them are correlated.
fn hermite(u: f64) -> [f64; 3] {
    [u, (u * u - 1.0) * FRAC_1_SQRT_2, u * (u * u - 3.0) / 6.0_f64.sqrt()]
}

/// Which points `u` a pair of states is at: [`AXIS_PAIRS`] along each direction of the
/// posterior in turn, or independent normal draws.
#[derive(Clone, Copy)]
enum Points {
    Axes,
    Drawn,
}

/// A point `u` and the parameter states at `±u`.
struct StatePair {
    point: Array1<f64>,
    states: [ParameterState; 2],
}

/// A window's values at `±u`: half their sum and half their difference.
struct TablePair {
    point: Array1<f64>,
    even: Array2<f64>,
    odd: Array2<f64>,
}

/// The parameter states read from the posterior so far.
#[derive(Default)]
pub(crate) struct PosteriorStates {
    axes: Mutex<Vec<Arc<StatePair>>>,
    drawn: Mutex<Vec<Arc<StatePair>>>,
}

/// How much of the way to an unbounded move the bend of a draw may go ([`stretch`]):
/// a single log-rate then stands at a thousandth of its fitted rate.
const MOST_BEND: f64 = 0.9;

/// The posterior of the coefficients, as a forecast reads it and a saved model
/// carries it: a map from a standard normal point `u` to the coefficients.
///
/// Its spread is that of the Gaussian `N(θ̂, V)` the fit publishes, and the map to
/// that is `θ̂ + steps · u`. The posterior of a rare mark's log-rate is not symmetric,
/// though: with `y` events behind it the rate is Gamma(`y`), and the Gaussian puts
/// its mean too high by a factor `e^{1/(2y)}`, two thirds at one event and a tenth at
/// five. So the coefficients of every mark follow a curve instead of a line
/// ([`MarkSkew`]).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct CoefficientPosterior {
    /// `D C^{1/2}` as columns, with `C` the coefficients' posterior correlations and `D`
    /// their standard deviations. The symmetric root gives coefficients that hardly
    /// depend on each other a direction each, so that little is left for the directions
    /// to do together. A coefficient without variance has no direction.
    pub(crate) steps: Array2<f64>,
    /// One per mark, whose blocks come first among the coefficients.
    marks: Vec<MarkSkew>,
}

/// How the draws of one mark's coefficients follow the third derivative `T` of their
/// log posterior.
///
/// Take coordinates `x` in which the coefficients' Gaussian is standard. The curve
/// that starts at the mode with velocity `y` and turns by `x″ = T[x′, x′, ·]/3` has,
/// at time one and to the first order in `T`, the density of the posterior when `y`
/// is `N(b, I)` with `b_k = Σ_j T_kjj/3`. For one log-rate with `y` events it is
/// `3 ln(1 + u/(3√y) − 1/(9y))`, the cube-root law of Wilson and Hilferty: the mean
/// and the standard deviation of the rate are then right to a few thousandths at one
/// event and to a hundredth at half an event. Marks are treated one by one, so what
/// a mark gets does not depend on how many others are rare.
///
/// `T` is the log-likelihood's at the population intensity, and exact for people of whom
/// something was known at entry ([`EventHistoryFamily::rate_skew`]). The smoothing priors have
/// none, and neither has Jeffreys' prior along a single log-rate.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct MarkSkew {
    /// The coefficients less their mode, `root · x`.
    root: Array2<f64>,
    /// `x` from the coefficients less their mode.
    inverse: Array2<f64>,
    /// `T/3`.
    third: Array3<f64>,
}

/// The scales `D` of a covariance `D C D`, as one column, the roots `√λ_k` of the
/// eigenvalues of its correlations `C` that the decomposition resolves, and their
/// eigenvectors `v_k`, as columns. The correlations are decomposed, not the covariances:
/// which directions are resolved must not depend on the units of the covariates.
fn resolved_modes(covariance: &Array2<f64>) -> Result<(Array2<f64>, Array1<f64>, Array2<f64>), EventHistoryError> {
    let scales = covariance.diag().mapv(|variance| if variance > 0.0 { variance.sqrt() } else { 1.0 });
    let correlation = Array2::from_shape_fn(covariance.dim(), |(i, j)| covariance[[i, j]] / (scales[i] * scales[j]));
    let (values, vectors) = eigenmodes(&correlation, SymmetricAssembly::Mirrored)?;
    // The eigensolver's backward error; the values are descending.
    let floor = values.len() as f64 * f64::EPSILON * values.first().copied().unwrap_or(0.0);
    let resolved = values.iter().take_while(|value| **value > floor).count();
    let roots = values.slice(s![..resolved]).mapv(f64::sqrt);
    Ok((scales.insert_axis(Axis(1)), roots, vectors.slice_move(s![.., ..resolved])))
}

/// The standard normal point of a pair of draws.
fn drawn(pair: usize, directions: usize) -> Array1<f64> {
    let mut rng = StdRng::seed_from_u64(pair as u64);
    (0..directions).map(|_| StandardNormal.sample(&mut rng)).collect()
}

/// `−ln(1 − x)/x`: how much longer than its start `y` a curve is along a direction
/// that `T[y, ·, ·]/3` bends by `x`.
fn stretch(bend: f64) -> f64 {
    let bend = bend.min(MOST_BEND);
    if bend == 0.0 { 1.0 } else { -(-bend).ln_1p() / bend }
}

impl MarkSkew {
    /// The coefficients less their mode at the point `x`.
    ///
    /// The curve's velocity is `(I − t B)⁻¹ y` to the second order in `B = T[y, ·, ·]/3`,
    /// and exactly so where `T` is diagonal, as it is for the log-rates of separate
    /// groups of people. `B` is symmetric, so its integral over the unit time is
    /// [`stretch`] on the eigenvalues.
    fn curved(&self, x: Array1<f64>) -> Result<Array1<f64>, EventHistoryError> {
        let start = x + self.third.outer_iter().map(|slice| slice.diag().sum()).collect::<Array1<f64>>();
        let mut bend = Array2::zeros((start.len(), start.len()));
        for (y, slice) in start.iter().zip(self.third.outer_iter()) {
            bend.scaled_add(*y, &slice);
        }
        let (bends, axes) = eigenmodes(&bend, SymmetricAssembly::Mirrored)?;
        Ok(self.root.dot(&axes.dot(&(axes.t().dot(&start) * bends.mapv(stretch)))))
    }
}

impl CoefficientPosterior {
    /// The posterior with `covariance` of coefficients whose first blocks, of the
    /// given `widths`, are the marks'. `third(j)` is the derivative `D³ log p[e_j, ·, ·]`
    /// at the mode along coefficient `j` of every mark's block at once.
    pub(crate) fn of(
        covariance: &Array2<f64>,
        widths: &[usize],
        third: impl Fn(usize) -> Result<Array2<f64>, EventHistoryError>,
    ) -> Result<Self, EventHistoryError> {
        let (scales, roots, vectors) = resolved_modes(covariance)?;
        let moving: Vec<usize> = (0..covariance.nrows()).filter(|&k| covariance[[k, k]] > 0.0).collect();
        let steps = ((&vectors * &roots).dot(&vectors.t()) * &scales).select(Axis(1), &moving);
        let mut end = 0;
        let blocks: Vec<Range<usize>> = widths
            .iter()
            .map(|width| {
                end += width;
                end - width..end
            })
            .collect();
        let mut marks = Vec::with_capacity(blocks.len());
        for block in &blocks {
            let (scales, roots, vectors) = resolved_modes(&covariance.slice(s![block.clone(), block.clone()]).to_owned())?;
            let root = &vectors * &roots * &scales;
            let inverse = (vectors / &roots / &scales).reversed_axes();
            let width = root.ncols();
            marks.push(MarkSkew { root, inverse, third: Array3::zeros((width, width, width)) });
        }
        for j in 0..widths.iter().copied().max().unwrap_or(0) {
            let along = third(j)?;
            for (mark, block) in marks.iter_mut().zip(&blocks).filter(|(_, block)| j < block.len()) {
                let within = mark.root.t().dot(&along.slice(s![block.clone(), block.clone()])).dot(&mark.root);
                let within = (&within + &within.t()) / 6.0;
                for (mut slice, weight) in mark.third.outer_iter_mut().zip(mark.root.row(j)) {
                    slice.scaled_add(*weight, &within);
                }
            }
        }
        Ok(Self { steps, marks })
    }

    /// Whether this can be the posterior of coefficients whose first blocks, of the
    /// given `widths`, are the marks', and which number `total`.
    pub(crate) fn fits(&self, widths: &[usize], total: usize) -> bool {
        self.steps.nrows() == total
            && self.steps.iter().all(|x| x.is_finite())
            && self.marks.len() == widths.len()
            && self.marks.iter().zip(widths).all(|(mark, width)| {
                let own = mark.root.ncols();
                mark.root.nrows() == *width
                    && mark.inverse.dim() == (own, *width)
                    && mark.third.dim() == (own, own, own)
                    && mark.root.iter().chain(&mark.inverse).chain(&mark.third).all(|x| x.is_finite())
            })
    }

    /// The number of pairs of draws that resolves every mean to `tolerance`.
    fn pairs(&self, tolerance: f64) -> usize {
        if self.steps.ncols() == 0 { 0 } else { 1 + (1.0 / (tolerance * tolerance)).ceil() as usize }
    }

    /// The coefficients less their mode at the point `u`.
    pub(crate) fn step(&self, u: &Array1<f64>) -> Result<Array1<f64>, EventHistoryError> {
        let mut step = self.steps.dot(u);
        let mut end = 0;
        for mark in &self.marks {
            let start = end;
            end += mark.root.nrows();
            let curved = mark.curved(mark.inverse.dot(&step.slice(s![start..end])))?;
            step.slice_mut(s![start..end]).assign(&curved);
        }
        Ok(step)
    }

    /// The posterior mean of `e^{c · θ}` over its value at the mode, for every row `c`
    /// of `rows` on the coefficients of `mark`. The Gaussian's mean is known, so the
    /// draws only have to supply how far the curve moves it.
    pub(crate) fn mean_exponentials(
        &self,
        mark: usize,
        rows: &Array2<f64>,
        tolerance: f64,
    ) -> Result<Array1<f64>, EventHistoryError> {
        let mark = &self.marks[mark];
        let pairs = self.pairs(tolerance);
        // Everything is `e^x − 1`, whose spread survives where `x` hardly moves.
        let sums = (0..pairs.div_ceil(BATCH))
            .into_par_iter()
            .map(|batch| {
                let mut sums = [(); 4].map(|()| Array1::<f64>::zeros(rows.nrows()));
                for pair in batch * BATCH..((batch + 1) * BATCH).min(pairs) {
                    let x = drawn(pair, mark.root.ncols());
                    let mean = |a: Array1<f64>, b: Array1<f64>| 0.5 * (rows.dot(&a).mapv(f64::exp_m1) + rows.dot(&b).mapv(f64::exp_m1));
                    let line = mark.root.dot(&x);
                    let line = mean(-&line, line);
                    let curve = mean(mark.curved(-&x)?, mark.curved(x)?);
                    for (sum, term) in sums.iter_mut().zip([&curve, &line, &(&curve * &line), &(&line * &line)]) {
                        *sum += term;
                    }
                }
                Ok(sums)
            })
            .collect::<Result<Vec<_>, EventHistoryError>>()?;
        let [curve, line, product, square] = [0, 1, 2, 3].map(|which| {
            sums.iter().fold(Array1::<f64>::zeros(rows.nrows()), |total, sums| total + &sums[which]) / pairs.max(1) as f64
        });
        let variance = (square - &line * &line).mapv(|variance| if variance > 0.0 { variance } else { 1.0 });
        let slope = (product - &curve * &line) / variance;
        let known = rows.dot(&mark.root).map_axis(Axis(1), |moves| (0.5 * moves.dot(&moves)).exp_m1());
        Ok(1.0 + curve + slope * (known - line))
    }
}

impl EventHistoryPredictor {
    /// The first `count` pairs of posterior states at `points`.
    fn state_pairs(&self, points: Points, count: usize) -> Result<Vec<Arc<StatePair>>, EventHistoryError> {
        let held = match points {
            Points::Axes => &self.states.axes,
            Points::Drawn => &self.states.drawn,
        };
        let lock = || held.lock().unwrap_or_else(PoisonError::into_inner);
        // The states are built outside the lock: a thread that waits for them
        // may be handed another forecast of the same predictor to run.
        let known = lock().len();
        if known < count {
            let posterior = &self.document.posterior;
            let directions = posterior.steps.ncols();
            let built = (known..count)
                .into_par_iter()
                .map(|pair| {
                    let point = match points {
                        Points::Axes => {
                            let mut point = Array1::zeros(directions);
                            point[pair / AXIS_PAIRS] = axis_rule()[pair % AXIS_PAIRS].0;
                            point
                        }
                        Points::Drawn => drawn(pair, directions),
                    };
                    let at = |u: &Array1<f64>| -> Result<ParameterState, EventHistoryError> {
                        let step = posterior.step(u)?;
                        self.state_at(&self.coefficients().iter().zip(&step).map(|(c, s)| c + s).collect::<Vec<_>>())
                    };
                    let states = [at(&point)?, at(&-&point)?];
                    Ok(Arc::new(StatePair { point, states }))
                })
                .collect::<Result<Vec<_>, EventHistoryError>>()?;
            let mut pairs = lock();
            let added = pairs.len() - known;
            pairs.extend(built.into_iter().skip(added));
        }
        Ok(lock()[..count].to_vec())
    }

    /// `window` at the pairs `range` of `points`.
    fn table_pairs(
        &self,
        window: &Window<'_>,
        gh: &GaussHermite,
        points: Points,
        range: Range<usize>,
    ) -> Result<Vec<TablePair>, EventHistoryError> {
        self.state_pairs(points, range.end)?[range]
            .par_iter()
            .map(|pair| {
                let (plus, minus) = (window.evaluate(&pair.states[0], gh)?, window.evaluate(&pair.states[1], gh)?);
                let (even, odd) = (0.5 * (&plus + &minus), 0.5 * (plus - minus));
                Ok(TablePair { point: pair.point.clone(), even, odd })
            })
            .collect()
    }

    /// The posterior mean of a forecast window, on a mesh and Gauss-Hermite rule
    /// that resolve it.
    pub(crate) fn posterior_mean(&self, spec: &WindowSpec<'_>) -> Result<Forecast, EventHistoryError> {
        let directions = self.document.posterior.steps.ncols();
        let tolerance = self.quadrature_tolerance();
        // The mean of a pair varies no more than one draw, so all of them
        // resolve every mean.
        let most = self.document.posterior.pairs(tolerance);
        let first = FIRST_PAIRS.min(most);
        let mut refinement = 0;
        let mut raised: Option<GaussHermite> = None;
        let mut window = spec.on_mesh(self, refinement)?;
        let mut fitted = window.evaluate(&self.fitted, &self.gh)?;
        let mut pairs = self.table_pairs(&window, &self.gh, Points::Drawn, 0..first)?;
        let mut average = Average::of(&pairs, &[], &fitted);
        // Whether the setting has changed since the pairs were evaluated. Until it
        // settles they supply only the scale its errors are judged by.
        let mut moved = false;
        loop {
            let gh = raised.as_ref().unwrap_or(&self.gh);
            let finer = spec.on_mesh(self, refinement + 1)?;
            let on_finer = finer.evaluate(&self.fitted, gh)?;
            let mesh_gap = (&on_finer - &fitted).mapv(f64::abs);
            let next = if self.rank() > 0 {
                let rule = GaussHermite::new(2 * gh.order - 1)?;
                let table = window.evaluate(&self.fitted, &rule)?;
                Some((rule, table))
            } else {
                None
            };
            let rule_gap = match &next {
                Some((_, table)) => (table - &fitted).mapv(f64::abs),
                None => Array2::zeros(fitted.dim()),
            };
            let excesses = |average: &Average| (average.excess(&mesh_gap, tolerance), average.excess(&rule_gap, tolerance));
            let (mut mesh, mut rule) = excesses(&average);
            if moved && mesh.max(rule) <= 1.0 {
                pairs = self.table_pairs(&window, gh, Points::Drawn, 0..first)?;
                average = Average::of(&pairs, &[], &fitted);
                (mesh, rule) = excesses(&average);
            }
            log::debug!(
                "[event-history] forecast: 2^{refinement} cells per interval leave {mesh:.2e} of the allowed error, Gauss-Hermite order {} {rule:.2e}",
                gh.order
            );
            if mesh.max(rule) <= 1.0 {
                let mut alone = Vec::new();
                loop {
                    let excess = average.excess(&average.sd_error, tolerance).max(average.excess(&average.standard_error, tolerance));
                    if pairs.len() >= most || excess <= 1.0 {
                        break;
                    }
                    // An error falls with the root of the number of draws.
                    let needed = (pairs.len() as f64 * excess * excess).min(most as f64);
                    if alone.is_empty() && (pairs.len() + AXIS_PAIRS * directions) as f64 <= needed {
                        alone = along_axes(&self.table_pairs(&window, gh, Points::Axes, 0..AXIS_PAIRS * directions)?, &fitted);
                    } else {
                        let next = pairs.len()..(2 * pairs.len()).min(most);
                        pairs.extend(self.table_pairs(&window, gh, Points::Drawn, next)?);
                    }
                    average = Average::of(&pairs, &alone, &fitted);
                }
                let error = Zip::from(&(mesh_gap + rule_gap))
                    .and(&average.standard_error)
                    .and(&average.mean)
                    .map_collect(|gap, sampling, mean| (gap + sampling).max(finest(*mean)));
                return Ok(Forecast::new(spec.horizons, average.mean, average.sd, error));
            }
            moved = true;
            match next {
                Some((next_rule, table)) if rule > mesh => {
                    raised = Some(next_rule);
                    fitted = table;
                }
                _ => {
                    refinement += 1;
                    window = finer;
                    fitted = on_finer;
                }
            }
        }
    }
}

/// The finest error a forecast is resolved to, `√ε` of its value.
fn finest(value: f64) -> f64 {
    f64::EPSILON.sqrt() * value.abs()
}

/// The coefficients of the [`hermite`] polynomials in a window's values along every
/// direction alone, from their pairs on the axes and their values `fitted` in the middle.
fn along_axes(axes: &[TablePair], fitted: &Array2<f64>) -> Vec<[Array2<f64>; 3]> {
    axes.chunks_exact(AXIS_PAIRS)
        .map(|pairs| {
            let mut terms = [(); 3].map(|()| Array2::<f64>::zeros(fitted.dim()));
            for (pair, (point, weight)) in pairs.iter().zip(axis_rule()) {
                let [first, second, third] = hermite(point);
                terms[0].scaled_add(2.0 * weight * first, &pair.odd);
                terms[1].scaled_add(2.0 * weight * second, &(&pair.even - fitted));
                terms[2].scaled_add(2.0 * weight * third, &pair.odd);
            }
            terms
        })
        .collect()
}

/// The posterior mean and standard deviation of a window's values, and the
/// standard errors of both.
struct Average {
    mean: Array2<f64>,
    sd: Array2<f64>,
    standard_error: Array2<f64>,
    sd_error: Array2<f64>,
}

impl Average {
    /// Over pairs of draws, or at the fitted coefficients alone where the
    /// posterior spreads along no direction.
    ///
    /// With `e` and `o` a pair's even and odd part, its mean is `e` and its mean
    /// squared deviation from `m` is `(e − m)² + o²`. What the directions do `alone`
    /// ([`along_axes`]) has an even part `a` of mean zero and an odd part `b`, and the
    /// mean of `a² + b²` is the sum of its squared coefficients. So `a`, and `a² + b²`
    /// less that sum, tell how far these very draws are off. The first is taken off
    /// whole, which keeps every sum: survival and incidences add up to one in each draw
    /// and have to on average. The second is taken off as far as the draws follow it.
    fn of(pairs: &[TablePair], alone: &[[Array2<f64>; 3]], fitted: &Array2<f64>) -> Self {
        let zero = || Array2::<f64>::zeros(fitted.dim());
        if pairs.is_empty() {
            return Self { mean: fitted.clone(), sd: zero(), standard_error: zero(), sd_error: zero() };
        }
        let count = pairs.len() as f64;
        let freedom = count - if alone.is_empty() { 1.0 } else { 2.0 };
        // The mean of the draws and its standard error, given beside each a number of mean zero.
        let average = |draws: &[Array2<f64>], beside: &[Array2<f64>]| -> [Array2<f64>; 2] {
            let mean = |values: &[Array2<f64>]| values.iter().fold(zero(), |sum, value| sum + value) / count;
            let (centre, off) = (mean(draws), mean(beside));
            let products = |a: &[Array2<f64>], at: &Array2<f64>, b: &[Array2<f64>], bt: &Array2<f64>| {
                a.iter().zip(b).fold(zero(), |sum, (a, b)| sum + (a - at) * (b - bt))
            };
            let spread = products(beside, &off, beside, &off);
            let share = products(draws, &centre, beside, &off) / spread.mapv(|spread| if spread > 0.0 { spread } else { 1.0 });
            let left = products(draws, &centre, draws, &centre) - &share * &share * &spread;
            [centre - share * off, left.mapv(|left| (left.max(0.0) / (count * freedom)).sqrt())]
        };
        let (evens, odds): (Vec<_>, Vec<_>) = pairs
            .iter()
            .map(|pair| {
                let (mut even, mut odd) = (zero(), zero());
                for (u, [first, second, third]) in pair.point.iter().zip(alone) {
                    let at = hermite(*u);
                    odd.scaled_add(at[0], first);
                    even.scaled_add(at[1], second);
                    odd.scaled_add(at[2], third);
                }
                (even, odd)
            })
            .unzip();
        let known = alone.iter().flatten().fold(zero(), |sum, term| sum + term * term);
        let draws: Vec<_> = pairs.iter().zip(&evens).map(|(pair, even)| &pair.even - even).collect();
        let [mean, standard_error] = average(&draws, &vec![zero(); pairs.len()]);
        let squares: Vec<_> = pairs
            .iter()
            .map(|pair| (&pair.even - &mean).mapv(|x| x * x) + &pair.odd * &pair.odd)
            .collect();
        let beside: Vec<_> = evens.iter().zip(&odds).map(|(even, odd)| even * even + odd * odd - &known).collect();
        let [variance, variance_error] = average(&squares, &beside);
        let sd = variance.mapv(|variance| variance.max(0.0).sqrt());
        let sd_error = Zip::from(&variance_error)
            .and(&sd)
            .map_collect(|error, sd| if *sd > 0.0 { 0.5 * error / sd } else { error.sqrt() });
        Self { mean, sd, standard_error, sd_error }
    }

    /// The largest ratio of an error to what may be left of it: `tolerance`
    /// posterior standard deviations of its value, or the [`finest`] the value is
    /// resolved to.
    fn excess(&self, error: &Array2<f64>, tolerance: f64) -> f64 {
        Zip::from(error).and(&self.sd).and(&self.mean).fold(0.0, |worst: f64, error, sd, mean| {
            if *error == 0.0 { worst } else { worst.max(error / (tolerance * sd).max(finest(*mean))) }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// Values that are cubic along each direction, with nothing the directions do
    /// together, have their exact mean and standard deviation from the first draws.
    #[test]
    fn what_a_direction_does_alone_is_not_left_to_the_draws() {
        let value = |u: &Array1<f64>| array![[3.0 + u[0] + 0.7 * u[0] * u[0] - 0.5 * u[1] * u[1] + 0.2 * u[1].powi(3)]];
        let pair = |point: Array1<f64>| {
            let (plus, minus) = (value(&point), value(&-&point));
            TablePair { point, even: 0.5 * (&plus + &minus), odd: 0.5 * (plus - minus) }
        };
        let fitted = value(&array![0.0, 0.0]);
        let on_axis = |index: usize| {
            let mut point = Array1::zeros(2);
            point[index / AXIS_PAIRS] = axis_rule()[index % AXIS_PAIRS].0;
            pair(point)
        };
        let axes: Vec<_> = (0..2 * AXIS_PAIRS).map(on_axis).collect();
        let draws: Vec<_> = (0..FIRST_PAIRS).map(|index| pair(drawn(index, 2))).collect();
        let average = Average::of(&draws, &along_axes(&axes, &fitted), &fitted);
        // `E u² = 1`, `Var(u + 0.7 u²) = 1 + 2·0.49`, `Var(0.2 u³ − 0.5 u²) = 15·0.04 + 2·0.25`.
        let (mean, variance) = (average.mean[[0, 0]], average.sd[[0, 0]].powi(2));
        assert!((mean - 3.2).abs() < 1e-12, "mean {mean}");
        assert!((variance - 3.08).abs() < 1e-11, "variance {variance}");
        // What is left of the draws is rounding, and its root is what the errors read.
        assert!(average.standard_error[[0, 0]].max(average.sd_error[[0, 0]]) < 1e-6);
    }
}
