//! Forecasts averaged over the posterior of the model's coefficients.
//!
//! A forecast probability is nonlinear in the coefficients `θ`, so its
//! posterior mean `E_θ[P(· | data, θ)]` is not the probability at the fitted
//! `θ̂`, nor at any averaged coefficient. The final probabilities are averaged
//! over draws from the Gaussian posterior `N(θ̂, V)` the fit publishes, and
//! every draw carries its own reference evolution and refilters the history.
//!
//! A forecast is accurate enough when its numerical error is small beside its
//! own posterior standard deviation: within the fit's `quadrature_tolerance`
//! of it, the unit the fit certifies its coefficients in. Three errors are held
//! to that. The window's mesh and its Gauss-Hermite rule are shared by every
//! draw, and each is read once against the next finer one at `θ̂`; the one that
//! does not pass is refined. The third is the standard error of the average.
//!
//! Draws come in pairs `θ̂ ± s`, so whatever is odd in `θ − θ̂` cancels, and
//! pairs are added until the standard error passes, and with it the standard
//! error of the reported standard deviation. The mean of a pair varies no more
//! than a single draw does, so `1 + tolerance⁻²` pairs always resolve the mean,
//! whatever the number of coefficients, and no more are drawn. Draw `j` is seeded by `j`: a forecast
//! is reproducible, and forecasts of different subjects are averaged over the
//! same coefficients.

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
use std::sync::{Arc, Mutex, PoisonError};

/// Pairs in the first batch, which the mesh and the rule are judged by. A
/// standard deviation read from `n` pairs is uncertain by about `1/√(2n)`: 18 %
/// here.
const FIRST_PAIRS: usize = 16;

/// The coefficient posterior, and the parameter states drawn from it so far.
pub(crate) struct PosteriorDraws {
    /// `√λ_k D v_k` per eigenvalue `λ_k` of the posterior correlation matrix
    /// the decomposition resolves, as columns, with `D` the coefficients'
    /// posterior standard deviations.
    pub(crate) steps: Array2<f64>,
    pairs: Mutex<Vec<Arc<[ParameterState; 2]>>>,
}

impl PosteriorDraws {
    pub(crate) fn of(covariance: &Array2<f64>) -> Result<Self, EventHistoryError> {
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
        Ok(Self { steps, pairs: Mutex::new(Vec::new()) })
    }
}

impl EventHistoryPredictor {
    /// The first `count` pairs of posterior states.
    fn posterior_pairs(&self, count: usize) -> Result<Vec<Arc<[ParameterState; 2]>>, EventHistoryError> {
        let lock = || self.draws.pairs.lock().unwrap_or_else(PoisonError::into_inner);
        // The states are built outside the lock: a thread that waits for them
        // may be handed another forecast of the same predictor to run.
        let known = lock().len();
        if known < count {
            let centre = self.coefficients();
            let drawn = (known..count)
                .into_par_iter()
                .map(|pair| {
                    let mut rng = StdRng::seed_from_u64(pair as u64);
                    let normal: Array1<f64> =
                        (0..self.draws.steps.ncols()).map(|_| StandardNormal.sample(&mut rng)).collect();
                    let step = self.draws.steps.dot(&normal);
                    let at = |sign: f64| -> Result<ParameterState, EventHistoryError> {
                        let coefficients: Vec<f64> =
                            centre.iter().zip(&step).map(|(c, s)| c + sign * s).collect();
                        self.state_at(&coefficients)
                    };
                    Ok(Arc::new([at(1.0)?, at(-1.0)?]))
                })
                .collect::<Result<Vec<_>, EventHistoryError>>()?;
            let mut pairs = lock();
            let added = pairs.len() - known;
            pairs.extend(drawn.into_iter().skip(added));
        }
        Ok(lock()[..count].to_vec())
    }

    /// Evaluate `window` at posterior states until `tables` holds `count` pairs.
    fn draw(
        &self,
        window: &Window<'_>,
        gh: &GaussHermite,
        count: usize,
        tables: &mut Vec<[Array2<f64>; 2]>,
    ) -> Result<(), EventHistoryError> {
        let drawn = self.posterior_pairs(count)?[tables.len()..]
            .par_iter()
            .map(|pair| {
                let at = |state: &ParameterState| -> Result<Array2<f64>, EventHistoryError> {
                    let table = window.evaluate(state, gh)?;
                    if table.iter().all(|value| value.is_finite()) {
                        return Ok(table);
                    }
                    Err(EventHistoryError::NumericalFailure {
                        reason: "a forecast is not finite at a draw from the coefficients' posterior".to_string(),
                    })
                };
                Ok([at(&pair[0])?, at(&pair[1])?])
            })
            .collect::<Result<Vec<_>, EventHistoryError>>()?;
        tables.extend(drawn);
        Ok(())
    }

    /// The posterior mean of a forecast window, on the coarsest mesh and
    /// Gauss-Hermite rule that resolve it.
    pub(crate) fn posterior_mean(&self, spec: &WindowSpec<'_>) -> Result<Forecast, EventHistoryError> {
        let first = if self.draws.steps.ncols() == 0 { 0 } else { FIRST_PAIRS };
        let tolerance = self.quadrature_tolerance();
        // The mean of a pair varies no more than one draw, so this many pairs
        // resolve every mean.
        let most = 1 + (1.0 / (tolerance * tolerance)).ceil() as usize;
        let mut refinement = 0;
        let mut window = spec.on_mesh(self, refinement)?;
        let mut raised: Option<GaussHermite> = None;
        loop {
            let gh = raised.as_ref().unwrap_or(&self.gh);
            let fitted = window.evaluate(&self.fitted, gh)?;
            let mut tables = Vec::new();
            self.draw(&window, gh, first, &mut tables)?;
            let mut average = Average::of(&tables, &fitted);
            let finer = spec.on_mesh(self, refinement + 1)?;
            let mesh_gap = (finer.evaluate(&self.fitted, gh)? - &fitted).mapv(f64::abs);
            if !average.resolves(&mesh_gap, tolerance) {
                refinement += 1;
                window = finer;
                continue;
            }
            let mut gap = mesh_gap;
            if self.rank() > 0 {
                let next = GaussHermite::new(2 * gh.order - 1)?;
                let order_gap = (window.evaluate(&self.fitted, &next)? - &fitted).mapv(f64::abs);
                if !average.resolves(&order_gap, tolerance) {
                    raised = Some(next);
                    continue;
                }
                gap += &order_gap;
            }
            while tables.len() < most
                && !(average.resolves(&average.standard_error, tolerance) && average.resolves(&average.sd_error, tolerance))
            {
                self.draw(&window, gh, (2 * tables.len()).min(most), &mut tables)?;
                average = Average::of(&tables, &fitted);
            }
            let error = Zip::from(&gap)
                .and(&average.standard_error)
                .and(&average.mean)
                .map_collect(|gap, sampling, mean| (gap + sampling).max(finest(*mean)));
            return Ok(Forecast::new(spec.horizons, average.mean, average.sd, error));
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
    fn of(pairs: &[[Array2<f64>; 2]], fitted: &Array2<f64>) -> Self {
        let zero = || Array2::<f64>::zeros(fitted.dim());
        if pairs.is_empty() {
            return Self { mean: fitted.clone(), sd: zero(), standard_error: zero(), sd_error: zero() };
        }
        let count = pairs.len() as f64;
        let average = |of: &dyn Fn(&[Array2<f64>; 2]) -> Array2<f64>| -> [Array2<f64>; 2] {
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
        let [mean, standard_error] = average(&|[plus, minus]| 0.5 * (plus + minus));
        let squared = |table: &Array2<f64>| (table - &mean).mapv(|x| x * x);
        let [variance, variance_error] = average(&|[plus, minus]| 0.5 * (squared(plus) + squared(minus)));
        let sd = variance.mapv(f64::sqrt);
        let sd_error = Zip::from(&variance_error)
            .and(&sd)
            .map_collect(|error, sd| if *sd > 0.0 { 0.5 * error / sd } else { 0.0 });
        Self { mean, sd, standard_error, sd_error }
    }

    /// Whether an error is within `tolerance` posterior standard deviations of
    /// every value, or at the [`finest`] it is resolved to. A value that is not
    /// finite is not resolved.
    fn resolves(&self, error: &Array2<f64>, tolerance: f64) -> bool {
        Zip::from(error)
            .and(&self.sd)
            .and(&self.mean)
            .all(|error, sd, mean| *error <= (tolerance * sd).max(finest(*mean)))
    }
}
