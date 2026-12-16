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
//! A standard deviation read from pairs alone needs `tolerance⁻²/2` of them.
//! Most of a forecast's variance is that of its linear part, which one pair
//! along each direction of the posterior gives without any sampling, so the
//! draws only have to supply the remainder ([`Average`]).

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
use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError};

/// Pairs in the first batch, which the mesh and the rule are judged by. A
/// standard deviation read from `n` pairs is uncertain by about `1/√(2n)`: 18 %
/// here.
const FIRST_PAIRS: usize = 16;

/// Pairs a mean rate is summed over at once.
const BATCH: usize = 64;

/// Which points `u` a pair of states is at: one unit along each direction of the
/// posterior, or independent normal draws.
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
    /// `√λ_k D v_k` per eigenvalue `λ_k` of the posterior correlation matrix
    /// the decomposition resolves, as columns, with `D` the coefficients'
    /// posterior standard deviations.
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
/// `T` is the log-likelihood's at the population intensity. The smoothing priors have
/// none, and neither has Jeffreys' prior along a single log-rate.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct MarkSkew {
    /// The coordinates of the point `u`: `x = axes · u` before the curve.
    axes: Array2<f64>,
    /// The coefficients less their mode, `root · x`.
    root: Array2<f64>,
    /// `T/3`.
    third: Array3<f64>,
}

/// The columns `√λ_k D v_k` of a covariance `D C D` with the eigenpairs `λ_k`, `v_k`
/// of its correlations `C`, and the rows `v_kᵀ D⁻¹/√λ_k` that undo them. The
/// correlations are decomposed, not the covariances: which directions are resolved
/// must not depend on the units of the covariates.
fn whitened(covariance: &Array2<f64>) -> Result<(Array2<f64>, Array2<f64>), EventHistoryError> {
    let scales = covariance.diag().mapv(|variance| if variance > 0.0 { variance.sqrt() } else { 1.0 });
    let correlation = Array2::from_shape_fn(covariance.dim(), |(i, j)| covariance[[i, j]] / (scales[i] * scales[j]));
    let (values, vectors) = eigenmodes(&correlation, SymmetricAssembly::Mirrored)?;
    // The eigensolver's backward error; the values are descending.
    let floor = values.len() as f64 * f64::EPSILON * values.first().copied().unwrap_or(0.0);
    let resolved = values.iter().take_while(|value| **value > floor).count();
    let mut root = vectors.slice_move(s![.., ..resolved]);
    let mut inverse = root.t().to_owned();
    for ((mut column, mut row), value) in root.columns_mut().into_iter().zip(inverse.rows_mut()).zip(&values) {
        column *= value.sqrt();
        column *= &scales;
        row /= value.sqrt();
        row /= &scales;
    }
    Ok((root, inverse))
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
        let (steps, _) = whitened(covariance)?;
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
            let (root, inverse) = whitened(&covariance.slice(s![block.clone(), block.clone()]).to_owned())?;
            let axes = inverse.dot(&steps.slice(s![block.clone(), ..]));
            let width = root.ncols();
            marks.push(MarkSkew { axes, root, third: Array3::zeros((width, width, width)) });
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
                    && mark.axes.dim() == (own, self.steps.ncols())
                    && mark.third.dim() == (own, own, own)
                    && mark.root.iter().chain(&mark.axes).chain(&mark.third).all(|x| x.is_finite())
            })
    }

    /// The number of pairs of draws that resolves every mean to `tolerance`.
    fn pairs(&self, tolerance: f64) -> usize {
        if self.steps.ncols() == 0 { 0 } else { 1 + (1.0 / (tolerance * tolerance)).ceil() as usize }
    }

    /// The point `u` of a pair of draws.
    fn point(&self, pair: usize) -> Array1<f64> {
        let mut rng = StdRng::seed_from_u64(pair as u64);
        (0..self.steps.ncols()).map(|_| StandardNormal.sample(&mut rng)).collect()
    }

    /// The coefficients less their mode at the point `u`.
    pub(crate) fn step(&self, u: &Array1<f64>) -> Result<Array1<f64>, EventHistoryError> {
        let mut step = self.steps.dot(u);
        let mut end = 0;
        for mark in &self.marks {
            let start = end;
            end += mark.root.nrows();
            step.slice_mut(s![start..end]).assign(&mark.curved(mark.axes.dot(u))?);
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
                    let x = mark.axes.dot(&self.point(pair));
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
                        Points::Axes => Array1::from_shape_fn(directions, |k| f64::from(k == pair)),
                        Points::Drawn => posterior.point(pair),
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
        // resolve every mean, and about half as many a standard deviation.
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
                let mut slopes = Vec::new();
                loop {
                    let deviation = average.excess(&average.sd_error, tolerance);
                    if pairs.len() >= most || deviation.max(average.excess(&average.standard_error, tolerance)) <= 1.0 {
                        break;
                    }
                    if deviation > 1.0 && slopes.is_empty() && directions < most / 2 {
                        let axes = self.table_pairs(&window, gh, Points::Axes, 0..directions)?;
                        slopes = axes.into_iter().map(|pair| pair.odd).collect();
                    } else {
                        let next = pairs.len()..(2 * pairs.len()).min(most);
                        pairs.extend(self.table_pairs(&window, gh, Points::Drawn, next)?);
                    }
                    average = Average::of(&pairs, &slopes, &fitted);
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
    /// squared deviation from `m` is `(e − m)² + o²`. Given the `slopes` `c` of the odd
    /// part along the directions of the posterior, the variance `|c|²` of `c · u` is known, so
    /// `(c · u)² − |c|²` is taken off: its mean is zero, whatever the slopes, and
    /// what is left to sample is small where the forecast is nearly linear.
    fn of(pairs: &[TablePair], slopes: &[Array2<f64>], fitted: &Array2<f64>) -> Self {
        let zero = || Array2::<f64>::zeros(fitted.dim());
        if pairs.is_empty() {
            return Self { mean: fitted.clone(), sd: zero(), standard_error: zero(), sd_error: zero() };
        }
        let count = pairs.len() as f64;
        let average = |of: &dyn Fn(&TablePair) -> Array2<f64>| -> [Array2<f64>; 2] {
            let mut mean = zero();
            for pair in pairs {
                mean.scaled_add(1.0 / count, &of(pair));
            }
            let mut square = zero();
            for pair in pairs {
                square += &(of(pair) - &mean).mapv(|x| x * x / (count * (count - 1.0)));
            }
            [mean, square.mapv(f64::sqrt)]
        };
        let [mean, standard_error] = average(&|pair| pair.even.clone());
        let known = slopes.iter().fold(zero(), |sum, slope| sum + slope * slope);
        let [variance, variance_error] = average(&|pair| {
            let mut linear = zero();
            for (u, slope) in pair.point.iter().zip(slopes) {
                linear.scaled_add(*u, slope);
            }
            let curved = &pair.even - &mean;
            &curved * &curved + &pair.odd * &pair.odd - &linear * &linear + &known
        });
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
