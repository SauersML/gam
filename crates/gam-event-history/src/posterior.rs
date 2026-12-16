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
//! Draws come in pairs `θ̂ ± s`, so what is odd in `θ − θ̂` cancels from the mean
//! as far as the posterior is symmetric, and pairs are added until the standard
//! error passes, and with it the standard error of the reported standard
//! deviation. The mean of a pair varies no more than a single draw does, so
//! `1 + tolerance⁻²` pairs always resolve the mean, whatever the number of
//! coefficients, and no more are drawn. The model carries its draws: a forecast
//! is reproducible, and forecasts of different subjects are averaged over the
//! same coefficients.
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
use ndarray::{Array1, Array2, Zip, s};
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

/// Which points `u` of the standardised posterior `θ = θ̂ + steps · u` a pair of
/// states is at: one unit along each direction, or independent normal draws.
#[derive(Clone, Copy)]
enum Points {
    Axes,
    Drawn,
}

/// A point `u`, by how much more probable `+u` is than `−u`, and the parameter
/// states at `±u`.
struct StatePair {
    point: Array1<f64>,
    tilt: f64,
    states: [ParameterState; 2],
}

/// A window's values at `±u`: half their sum and half their difference.
struct TablePair {
    point: Array1<f64>,
    tilt: f64,
    even: Array2<f64>,
    odd: Array2<f64>,
}

/// The parameter states read from the posterior so far.
#[derive(Default)]
pub(crate) struct PosteriorStates {
    axes: Mutex<Vec<Arc<StatePair>>>,
    drawn: Mutex<Vec<Arc<StatePair>>>,
}

/// The posterior of the coefficients, as a forecast reads it and a saved model
/// carries it.
///
/// Its spread is that of the Gaussian `N(θ̂, V)` the fit publishes. The posterior
/// of a rare mark's log-rate is not symmetric, though: with `y` events behind it
/// the Gaussian puts the mean rate too high by a factor of about `e^{1/(2y)}`, by
/// two fifths at one event and by a tenth at five. Any density is a symmetric one
/// whose pairs `θ̂ ± s` are weighted by the density at their two ends. So the pairs
/// are drawn from the Gaussian, and `θ̂ + s` counts more than `θ̂ − s` by
///
/// ```text
/// (p(θ̂+s) − p(θ̂−s)) / (p(θ̂+s) + p(θ̂−s)) = tanh(D³ log p[s, s, s] / 6)
/// ```
///
/// to third order in `s`. At one event that leaves the mean rate a twentieth too
/// high, at five a hundredth. The smoothing priors have no third derivative, and
/// Jeffreys' prior has none along a single log-rate and is left out.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct CoefficientPosterior {
    /// `√λ_k D v_k` per eigenvalue `λ_k` of the posterior correlation matrix
    /// the decomposition resolves, as columns, with `D` the coefficients'
    /// posterior standard deviations.
    pub(crate) steps: Array2<f64>,
    /// One pair of draws per row: `s = steps · u` at the row `u`.
    points: Array2<f64>,
    tilts: Array1<f64>,
}

impl CoefficientPosterior {
    /// The posterior with `covariance`, drawn as often as `tolerance` can ask
    /// for, with `third(v)` the derivative `D³ log p[v, ·, ·]` at the mode.
    pub(crate) fn of(
        covariance: &Array2<f64>,
        tolerance: f64,
        third: impl Fn(&Array1<f64>) -> Result<Array2<f64>, EventHistoryError>,
    ) -> Result<Self, EventHistoryError> {
        // The correlations are decomposed, not the covariances: which directions
        // are resolved must not depend on the units of the covariates.
        let scales = covariance.diag().mapv(|variance| if variance > 0.0 { variance.sqrt() } else { 1.0 });
        let correlation = Array2::from_shape_fn(covariance.dim(), |(i, j)| covariance[[i, j]] / (scales[i] * scales[j]));
        let (values, vectors) = eigenmodes(&correlation, SymmetricAssembly::Mirrored)?;
        // The eigensolver's backward error; the values are descending.
        let floor = values.len() as f64 * f64::EPSILON * values.first().copied().unwrap_or(0.0);
        let resolved = values.iter().take_while(|value| **value > floor).count();
        let mut steps = vectors.slice_move(s![.., ..resolved]);
        for (mut step, value) in steps.columns_mut().into_iter().zip(&values) {
            step *= value.sqrt();
            step *= &scales;
        }
        let pairs = if resolved == 0 { 0 } else { 1 + (1.0 / (tolerance * tolerance)).ceil() as usize };
        let mut points = Array2::<f64>::zeros((pairs, resolved));
        for (pair, mut point) in points.rows_mut().into_iter().enumerate() {
            let mut rng = StdRng::seed_from_u64(pair as u64);
            point.mapv_inplace(|_: f64| StandardNormal.sample(&mut rng));
        }
        let mut cubes = Array1::<f64>::zeros(pairs);
        for (k, step) in steps.columns().into_iter().enumerate() {
            let along = steps.t().dot(&third(&step.to_owned())?).dot(&steps);
            for (cube, point) in cubes.iter_mut().zip(points.rows()) {
                *cube += point[k] * point.dot(&along.dot(&point));
            }
        }
        Ok(Self { steps, points, tilts: cubes.mapv(|cube| (cube / 6.0).tanh()) })
    }

    /// Whether this can be the posterior of `width` coefficients.
    pub(crate) fn fits(&self, width: usize) -> bool {
        self.steps.nrows() == width
            && self.points.ncols() == self.steps.ncols()
            && self.points.nrows() == self.tilts.len()
            && self.steps.iter().chain(&self.points).all(|x| x.is_finite())
            && self.tilts.iter().all(|tilt| tilt.abs() <= 1.0)
    }

    /// The posterior mean of `e^{c · θ}` over its value at the mode, for the
    /// moves `v = stepsᵀ c`. It is log-normal under the Gaussian; the weights of
    /// the pairs change it by a ratio that cannot reach minus one.
    pub(crate) fn mean_exponential(&self, moves: &Array1<f64>) -> f64 {
        let (mut odd, mut even) = (0.0, 0.0);
        for (at, tilt) in self.points.dot(moves).iter().zip(&self.tilts) {
            odd += tilt * at.sinh();
            even += at.cosh();
        }
        (0.5 * moves.dot(moves)).exp() * (1.0 + if even > 0.0 { odd / even } else { 0.0 })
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
                    let (point, tilt) = match points {
                        Points::Axes => (Array1::from_shape_fn(directions, |k| f64::from(k == pair)), 0.0),
                        Points::Drawn => (posterior.points.row(pair).to_owned(), posterior.tilts[pair]),
                    };
                    let step = posterior.steps.dot(&point);
                    let at = |sign: f64| -> Result<ParameterState, EventHistoryError> {
                        let coefficients: Vec<f64> =
                            self.coefficients().iter().zip(&step).map(|(c, s)| c + sign * s).collect();
                        self.state_at(&coefficients)
                    };
                    let states = [at(1.0)?, at(-1.0)?];
                    Ok(Arc::new(StatePair { point, tilt, states }))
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
                Ok(TablePair { point: pair.point.clone(), tilt: pair.tilt, even, odd })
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
        let most = self.document.posterior.points.nrows();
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
    /// With `e` and `o` a pair's even and odd part and `t` its tilt, its mean is
    /// `e + t o` and its mean squared deviation from `m` is
    /// `(e − m)² + 2t(e − m)o + o²`. Given the `slopes` `c` of the odd part along the
    /// directions of the posterior, the variance `|c|²` of `c · u` is known, so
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
        let [mean, standard_error] = average(&|pair| &pair.even + &(pair.tilt * &pair.odd));
        let known = slopes.iter().fold(zero(), |sum, slope| sum + slope * slope);
        let [variance, variance_error] = average(&|pair| {
            let mut linear = zero();
            for (u, slope) in pair.point.iter().zip(slopes) {
                linear.scaled_add(*u, slope);
            }
            let curved = &pair.even - &mean;
            let crossed = 2.0 * pair.tilt * &curved * &pair.odd;
            &curved * &curved + &crossed + &pair.odd * &pair.odd - &linear * &linear + &known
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
