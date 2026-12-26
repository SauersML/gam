//! History-conditioned forecasting, the population tier of the same
//! forecast, and the predictive probability integral transform.
//!
//! A forecast is the posterior mean of its probabilities: it integrates the
//! subject's latent state and averages over the posterior of the model's
//! coefficients (`super::posterior`). The other readings here, the smoothed
//! latent state, the PIT and the baseline surfaces, integrate the latent state
//! at the fitted coefficients, and say so.
//!
//! A forecast filters the subject's own history into its latent state and
//! then integrates the killed process forward: the survival to a horizon is
//! `E[exp(−∫ Λ_T(t) dt)]` with `Λ_T` the total intensity of the terminal
//! marks, and the expected count of a mark by a horizon is the chronological
//! integral of the sub-density `m_d(t) = E[S(t) λ_d(t)]`, where `S(t)` is the
//! survival of the killed process up to `t` along the same latent path.
//! For a terminal mark that integral is its cumulative incidence; for a
//! once-only mark it is the probability of a first occurrence before
//! termination, with the mark's own hazard added to the killing; for a
//! recurrent mark it is the expected number of events before termination.
//!
//! The chronology is real: the survival at an interior quadrature time is a
//! Gauss-Legendre integral over the elapsed time up to that point, computed
//! by its own filter chain from the state at the start of the mesh cell, so
//! every reported probability is a proper quadrature of a well-defined
//! integral. The terminal marks share each cell's survival decrement in
//! proportion to their sub-densities, so survival and terminal incidence are
//! one evolution and `Σ_{d terminal} F_d(h) = 1 − S(h)` holds to roundoff.
//!
//! A window's accuracy is its own, not the fit's: a training certificate says
//! nothing about a different integral over a future window. So the window's
//! mesh and its Gauss-Hermite rule are each checked against the next finer one
//! at the fitted coefficients, and refined until the difference is small beside
//! the posterior uncertainty of what is returned (`super::posterior`).
//!
//! The same window run from the stationary prior instead of a filtered state
//! ([`EventHistoryPredictor::population_forecast`]) gives the lower tiers of
//! the information hierarchy: with population covariate values it is the population risk;
//! with a subject's own covariates (a risk score) it is what the model says
//! before any history is observed; the history-conditioned forecast updates
//! it. No weight between the tiers is chosen by hand — each is the same
//! probability model conditioned on more.
//!
//! The predictive PIT of a spell — the follow-up from one event (or the
//! entry) to the next event or to the exit — is `1 − P(no event of any mark
//! in the spell | history before it)`. It conditions on nothing recorded after
//! the spell, so appending later records cannot change it: a dynamic factor's
//! filter yields it as the product of the normalisers of the zero-count nodes
//! in the spell, and a static factor as a ratio of prefix integrals, each on
//! its own grid (`super::static_state`). Under the model, the
//! PIT of a spell that ends in an event is a uniform, and the sequence over
//! a subject's spells is a Rosenblatt transform of its event times:
//! independent uniforms across events and across subjects (the
//! time-rescaling theorem). A spell that ends at the exit without an event
//! is a censored draw of that uniform: all the model says is that its PIT
//! exceeds the value emitted. Dropping those spells and comparing the event
//! PITs alone to the uniform law is wrong under censoring — with a constant
//! hazard `λ` observed to `c`, the event PITs are uniform on `[0, 1 − e^{−λc}]`,
//! and their distance from the uniform law on `[0, 1]` tends to `e^{−λc}`
//! under a perfectly specified model. [`pit_uniform_distance`] therefore
//! estimates the PIT distribution by Kaplan–Meier over event and censored
//! spells alike and measures its distance from the uniform law, which
//! reduces to the ordinary Kolmogorov–Smirnov distance when nothing is
//! censored. The predictive mark probabilities at each event complete the
//! diagnostic for marked processes.
//!
//! What was known of a subject at entry is part of the history a forecast filters: the once-only
//! diagnoses before it, and from `history_start` on every event and the time without any. The fit conditions on the same
//! nodes ([`super::cohort::SubjectNodes::known`]).
//!
//! Readings of the measured marks move the latent state a forecast opens with, as the
//! subject's events do, and enter no survival. A measured mark never fires, so its own
//! expected count is zero.
//!
//! A forecast can be made for any history, not only a training subject's: the
//! request brings its own covariate rows, and [`SubjectHistory::prefix`] cuts a
//! history at an assessment time, so that a forecast made at a cutoff sees
//! exactly what was known then and cannot change when later records are
//! appended.

use super::cohort::{CovariateSegment, EventHistoryError, MarkKind, SubjectHistory};
use super::marginal::{latent_state_moments, spells};
use super::predictor::EventHistoryPredictor;
use super::window::{HistoryNodes, IntensityRows, Opening, WindowSpec};
use ndarray::{Array2, ArrayView2, s};

/// One piece of a forecast window during which the covariates are
/// constant: from `start` until the next segment's start (or the last
/// horizon). `covariates` holds one value per covariate column, with
/// categorical covariates as their level codes.
#[derive(Clone, Debug, PartialEq)]
pub struct FutureSegment {
    pub start: f64,
    pub covariates: Vec<f64>,
}

/// A forecast request for one history: a training subject's, its
/// [`SubjectHistory::prefix`] at an assessment time, or a new one.
pub struct ForecastRequest<'a> {
    pub history: &'a SubjectHistory,
    /// The covariate rows the history's segments index, in the model's columns
    /// with categorical covariates as level codes.
    pub covariates: ArrayView2<'a, f64>,
    /// Which reference stratum this person belongs to, when the fit's
    /// baselines are the risk sets' rates. Zero otherwise.
    pub stratum: usize,
    /// Absolute horizon times, strictly increasing and after the exit time.
    pub horizons: &'a [f64],
    /// The covariate path over the forecast window. Empty holds the row in
    /// force at exit; otherwise a first segment starting after exit is
    /// preceded by that row.
    pub future: &'a [FutureSegment],
}

/// A forecast for a subject with no observed history: the latent state
/// starts at its stationary prior at `start`, so this is the population
/// tier when the covariates are population values and the covariate-only
/// tier (a new subject with a risk score) otherwise.
pub struct PopulationForecastRequest<'a> {
    /// Time the forecast window opens.
    pub start: f64,
    /// Which reference stratum the window's population belongs to, when the
    /// fit's baselines are the risk sets' rates. Ignored otherwise.
    pub stratum: usize,
    /// Absolute horizon times, strictly increasing and after `start`.
    pub horizons: &'a [f64],
    /// The covariate path over the window; the first segment must start at
    /// or before `start`.
    pub future: &'a [FutureSegment],
}

/// A forecast: per horizon, the probability that no terminal event has
/// fired, and the expected count of every mark (its cumulative incidence
/// when terminal, its first-occurrence probability when once-only). Each is a
/// posterior mean, with the posterior standard deviation the coefficients'
/// uncertainty gives it and its numerical error.
#[derive(Clone, Debug)]
pub struct Forecast {
    pub horizons: Vec<f64>,
    pub survival: Vec<f64>,
    pub expected_counts: Array2<f64>,
    /// The posterior standard deviation of `survival`.
    pub survival_sd: Vec<f64>,
    /// The same for every entry of `expected_counts`.
    pub expected_count_sds: Array2<f64>,
    /// The checked numerical error of `survival`: its change on the next finer
    /// mesh and Gauss-Hermite rule, and the standard error of the average over
    /// the posterior.
    pub survival_error: Vec<f64>,
    /// The same for every entry of `expected_counts`.
    pub expected_count_errors: Array2<f64>,
}

impl Forecast {
    /// A forecast from its values, posterior standard deviations and numerical
    /// errors, each with one row per horizon: the survival, then every mark's
    /// expected count.
    pub(crate) fn new(horizons: &[f64], mean: Array2<f64>, sd: Array2<f64>, error: Array2<f64>) -> Self {
        let split = |table: Array2<f64>| (table.column(0).to_vec(), table.slice_move(s![.., 1..]));
        let (survival, expected_counts) = split(mean);
        let (survival_sd, expected_count_sds) = split(sd);
        let (survival_error, expected_count_errors) = split(error);
        Self {
            horizons: horizons.to_vec(),
            survival,
            expected_counts,
            survival_sd,
            expected_count_sds,
            survival_error,
            expected_count_errors,
        }
    }
}

/// The predictive PIT of one spell of a subject's follow-up: from the
/// previous event (or the entry) to the next event, or to the exit when no
/// further event was observed.
#[derive(Clone, Debug)]
pub struct SpellPit {
    /// When the spell ended: the event time, or the exit of a censored spell.
    pub time: f64,
    /// Whether the spell ended with an event. A censored spell's `pit` is a
    /// lower bound of the uniform the model assigns to it, not a draw.
    pub observed: bool,
    /// `1 − P(no event of any mark in the spell | history)`.
    pub pit: f64,
    /// The marks that fired at the spell's end, one entry per event (empty
    /// for a censored spell).
    pub marks: Vec<usize>,
    /// The predictive probability of each mark given that an event happened
    /// at the spell's end.
    pub mark_probabilities: Vec<f64>,
}

/// The smoothed latent state of one subject: at every node of its history,
/// the posterior mean of the atoms and their posterior covariance given the
/// whole history. This is the quantity a discovery analysis wants — with its
/// covariance, so that a fitted path is propagated as the uncertain object
/// it is rather than read as observed.
///
/// Both are taken at the fitted coefficients: the covariance does not carry
/// their uncertainty.
#[derive(Clone, Debug)]
pub struct SmoothedLatentState {
    /// The node times, entry to exit.
    pub times: Vec<f64>,
    /// `E[z(t) | history]`, `nodes × atoms`.
    pub mean: Array2<f64>,
    /// `Cov[z(t) | history]`, one `atoms × atoms` matrix per node.
    pub covariance: Vec<Array2<f64>>,
}

fn validate_horizons(horizons: &[f64], start: f64) -> Result<(), EventHistoryError> {
    if horizons.is_empty()
        || !start.is_finite()
        || horizons.iter().any(|h| !h.is_finite())
        || horizons.windows(2).any(|w| !(w[1] > w[0]))
        || !(horizons[0] > start)
    {
        return Err(EventHistoryError::InvalidInput {
            reason: format!(
                "horizons must be finite, strictly increasing and later than the window's finite start {start}"
            ),
        });
    }
    Ok(())
}

fn validate_future(
    model: &EventHistoryPredictor,
    future: &[FutureSegment],
    last_horizon: f64,
) -> Result<(), EventHistoryError> {
    let n_cov = model.covariate_names().len();
    for (i, segment) in future.iter().enumerate() {
        if !segment.start.is_finite() || segment.covariates.len() != n_cov {
            return Err(EventHistoryError::InvalidInput {
                reason: format!(
                    "future segment {i} needs a finite start and {n_cov} covariate values, got start {} and {} values",
                    segment.start,
                    segment.covariates.len()
                ),
            });
        }
        if i > 0 && !(segment.start > future[i - 1].start) {
            return Err(EventHistoryError::InvalidInput {
                reason: "future segments must have strictly increasing starts".to_string(),
            });
        }
        if segment.start >= last_horizon {
            return Err(EventHistoryError::InvalidInput {
                reason: format!(
                    "future segment {i} starts at {}, at or after the last horizon",
                    segment.start
                ),
            });
        }
        for (j, value) in segment.covariates.iter().enumerate() {
            if !value.is_finite() {
                return Err(EventHistoryError::InvalidInput {
                    reason: format!(
                        "future segment {i} has a non-finite covariate value at column {j}"
                    ),
                });
            }
            let levels = &model.covariate_levels()[j];
            if !levels.is_empty()
                && (value.fract() != 0.0 || *value < 0.0 || *value >= levels.len() as f64)
            {
                return Err(EventHistoryError::InvalidInput {
                    reason: format!(
                        "future segment {i} has code {value} for categorical covariate {:?} with {} levels",
                        model.covariate_names()[j],
                        levels.len()
                    ),
                });
            }
        }
    }
    Ok(())
}

/// The covariate table `base` extended by the future segments' rows, and
/// the segments as rows of that table starting at `window_start` (with
/// `initial_row` in force before the first future segment, if any).
fn future_table(
    base: ArrayView2<'_, f64>,
    future: &[FutureSegment],
    window_start: f64,
    initial_row: Option<usize>,
) -> Result<(Array2<f64>, Vec<CovariateSegment>), EventHistoryError> {
    let n_cov = base.ncols();
    let base_rows = base.nrows();
    let mut table = Array2::<f64>::zeros((base_rows + future.len(), n_cov));
    table.slice_mut(ndarray::s![..base_rows, ..]).assign(&base);
    let mut segments: Vec<CovariateSegment> = Vec::new();
    if future.first().is_none_or(|s| s.start > window_start) {
        let row = initial_row.ok_or_else(|| EventHistoryError::InvalidInput {
            reason: format!(
                "the covariate path must cover the window from its start {window_start}: the first future segment starts at {:?}",
                future.first().map(|s| s.start)
            ),
        })?;
        segments.push(CovariateSegment {
            start: window_start,
            row,
        });
    }
    for (i, segment) in future.iter().enumerate() {
        for (j, value) in segment.covariates.iter().enumerate() {
            table[[base_rows + i, j]] = *value;
        }
        let start = segment.start.max(window_start);
        // Two segments at or before the start collapse onto the later one.
        if let Some(last) = segments.last_mut()
            && last.start == start
        {
            last.row = base_rows + i;
        } else {
            segments.push(CovariateSegment {
                start,
                row: base_rows + i,
            });
        }
    }
    Ok((table, segments))
}

/// The covariate path of a window from `start` to its last horizon.
fn covariate_path(start: f64, horizons: &[f64], segments: Vec<CovariateSegment>) -> SubjectHistory {
    SubjectHistory {
        readings: Vec::new(),
        id: "forecast".to_string(),
        entry: start,
        history_start: None,
        exit: horizons[horizons.len() - 1],
        events: Vec::new(),
        segments,
    }
}

impl EventHistoryPredictor {
    /// Forecast a history beyond its exit.
    pub fn forecast(&self, request: &ForecastRequest<'_>) -> Result<Forecast, EventHistoryError> {
        let ForecastRequest { history, covariates, stratum, horizons, future } = *request;
        validate_horizons(horizons, history.exit)?;
        validate_future(self, future, horizons[horizons.len() - 1])?;
        let kinds = self.mark_kinds();
        // A subject whose follow-up ended with a terminal event has no future:
        // its survival is zero and nothing more can happen.
        if history.terminal_event(kinds).is_some() {
            let none = Array2::<f64>::zeros((horizons.len(), 1 + kinds.len()));
            return Ok(Forecast::new(horizons, none.clone(), none.clone(), none));
        }
        let (table, segments) = future_table(
            covariates,
            future,
            history.exit,
            Some(history.covariate_row_at(history.exit, false)),
        )?;
        self.posterior_mean(&WindowSpec {
            stratum,
            opening: Some(Opening { covariates, history: history.clone(), compensated: vec![true; kinds.len()] }),
            path: covariate_path(history.exit, horizons, segments),
            table,
            horizons,
            at_risk: (0..kinds.len())
                .map(|d| match kinds[d] {
                    MarkKind::Recurrent | MarkKind::Terminal => true,
                    MarkKind::Once => !history.events.iter().any(|e| e.mark == d),
                    MarkKind::Measured => false,
                })
                .collect(),
        })
    }

    /// Forecast a subject with no observed history from covariate values alone.
    pub fn population_forecast(&self, request: &PopulationForecastRequest<'_>) -> Result<Forecast, EventHistoryError> {
        let PopulationForecastRequest { start, stratum, horizons, future } = *request;
        validate_horizons(horizons, start)?;
        validate_future(self, future, horizons[horizons.len() - 1])?;
        let kinds = self.mark_kinds();
        // The window's covariate path is the request's own segments: a
        // population forecast reads no training row.
        let base = Array2::<f64>::zeros((0, self.covariate_names().len()));
        let (table, segments) = future_table(base.view(), future, start, None)?;
        // Population forecasts describe people alive and free of once-only
        // diagnoses at start. Under reference centring they enter from that
        // selected reference law, not a fresh stationary draw at the late time.
        // Recurrent events are unobserved here and are integrated out.
        let opening = match &self.fitted.centring {
            Some(snapshot) if start > snapshot.grid.times[0] => {
                let origin = snapshot.grid.times[0];
                Some(Opening {
                    covariates: snapshot.profiles.view(),
                    history: SubjectHistory {
                        readings: Vec::new(),
                        id: "reference::entry".to_string(),
                        entry: origin,
                        history_start: None,
                        exit: start,
                        events: Vec::new(),
                        segments: vec![CovariateSegment { start: origin, row: stratum }],
                    },
                    compensated: kinds.iter().map(|kind| *kind != MarkKind::Recurrent).collect(),
                })
            }
            _ => None,
        };
        self.posterior_mean(&WindowSpec {
            stratum,
            opening,
            path: covariate_path(start, horizons, segments),
            table,
            horizons,
            at_risk: kinds.iter().map(|kind| *kind != MarkKind::Measured).collect(),
        })
    }

    /// The posterior mean of every mark's baseline rate `exp(η⁰)`, `rows ×
    /// marks`; for a measured mark, of its mean reading in its own unit. A row is one
    /// value per covariate column, then the time. The
    /// centring law defines what population the rate averages over; a stratum
    /// that law does not hold, or a time outside it, is refused.
    pub fn baseline_rates(&self, rows: ArrayView2<'_, f64>, stratum: usize) -> Result<Array2<f64>, EventHistoryError> {
        let refused = |reason: &str| EventHistoryError::InvalidInput { reason: reason.to_string() };
        if rows.ncols() != self.document.time_column + 1 || rows.iter().any(|x| !x.is_finite()) {
            return Err(refused("baseline rows need finite covariates followed by time"));
        }
        for &t in rows.column(self.document.time_column) {
            self.fitted.risk_set_normaliser_at(stratum, t)?;
        }
        let rates = IntensityRows::new(self, rows)?.mean_rates(self)?;
        if rates.iter().any(|rate| !rate.is_finite()) {
            return Err(refused("a baseline rate exceeds the floating-point range"));
        }
        Ok(rates)
    }

    /// The smoothed latent state of a subject over its observed history, whose
    /// segments index `covariates`.
    pub fn latent_state(
        &self,
        covariates: ArrayView2<'_, f64>,
        history: &SubjectHistory,
        stratum: usize,
    ) -> Result<SmoothedLatentState, EventHistoryError> {
        let atoms = self.rank();
        let observed = HistoryNodes::new(self, covariates, history, 0)?;
        let intensities = observed.rows.at(&self.fitted, stratum)?;
        let moments = latent_state_moments(
            &intensities.inputs(self, &self.fitted, &self.gh, observed.subject()),
            self.quadrature_tolerance(),
        )?;
        // The nodes before entry hold what was known then, and are no part of the follow-up.
        let times = &observed.subject().times;
        let before = times.partition_point(|&t| t < history.entry);
        let mut mean = Array2::<f64>::zeros((moments.len() - before, atoms));
        let mut covariance = Vec::with_capacity(moments.len() - before);
        for (n, (node_mean, node_covariance)) in moments[before..].iter().enumerate() {
            mean.row_mut(n).assign(&ndarray::aview1(node_mean));
            covariance.push(Array2::from_shape_fn((atoms, atoms), |(k, j)| node_covariance[k * atoms + j]));
        }
        Ok(SmoothedLatentState { times: times[before..].to_vec(), mean, covariance })
    }

    /// Predictive PIT of every spell of a subject's follow-up, in time order:
    /// one per event, and one for the censored tail when the follow-up did not
    /// end with an event. The event spells carry the predictive mark
    /// probabilities at the event.
    ///
    /// It is taken at the fitted coefficients, where it is uniform when the
    /// model AND its coefficients are right, so a departure from uniformity
    /// does not separate a wrong model from uncertain coefficients.
    pub fn predictive_pit(
        &self,
        covariates: ArrayView2<'_, f64>,
        history: &SubjectHistory,
        stratum: usize,
    ) -> Result<Vec<SpellPit>, EventHistoryError> {
        let kinds = self.mark_kinds();
        let marks = kinds.len();
        let observed = HistoryNodes::new(self, covariates, history, 0)?;
        let subject = observed.subject();
        let intensities = observed.rows.at(&self.fitted, stratum)?;
        let chronology = spells(&intensities.inputs(self, &self.fitted, &self.gh, subject), &vec![true; marks])?;
        // The survival carries its log's roundoff scaled by the survival, and
        // `expm1` adds `ε` of its own result; a PIT below zero by more than that
        // is a survival above one that the arithmetic cannot account for. `−expm1`
        // never exceeds one.
        let spell_pit = |log_survival: f64, log_survival_roundoff: f64, t: f64| -> Result<f64, EventHistoryError> {
            let pit = -log_survival.exp_m1();
            let roundoff = log_survival.exp() * log_survival_roundoff + f64::EPSILON * pit.abs();
            if !pit.is_finite() || roundoff.is_nan() || pit < -roundoff || pit > 1.0 {
                return Err(EventHistoryError::NumericalFailure {
                    reason: format!(
                        "subject {:?}: predictive survival to {t} is {}, outside [0, 1]",
                        history.id,
                        log_survival.exp()
                    ),
                });
            }
            Ok(pit.clamp(0.0, 1.0))
        };
        let mut pits = Vec::with_capacity(chronology.len());
        for spell in chronology {
            // The tail: exposure after the last event (or the whole follow-up of a
            // subject without events) that ended at the exit without an event. Its
            // PIT is a censored draw — the uniform the model assigns to the spell
            // exceeds this value — and it is what makes the distance below a
            // statement about the model rather than about the censoring.
            let Some(intensities) = spell.intensities else {
                pits.push(SpellPit {
                    time: history.exit,
                    observed: false,
                    pit: spell_pit(spell.log_survival, spell.log_survival_roundoff, history.exit)?,
                    marks: Vec::new(),
                    mark_probabilities: vec![0.0; marks],
                });
                continue;
            };
            let n = spell.node;
            let t = subject.times[n];
            let pit = spell_pit(spell.log_survival, spell.log_survival_roundoff, t)?;
            let at_risk: Vec<f64> = (0..marks)
                .map(|d| {
                    if history.at_risk(d, t, kinds) {
                        intensities[d]
                    } else {
                        0.0
                    }
                })
                .collect();
            let total: f64 = at_risk.iter().sum();
            let mark_probabilities: Vec<f64> = if total > 0.0 {
                at_risk.iter().map(|v| v / total).collect()
            } else {
                vec![0.0; marks]
            };
            let mut fired = Vec::new();
            for d in 0..marks {
                let copies = subject.counts[[n, d]].round() as usize;
                fired.extend(std::iter::repeat_n(d, copies));
            }
            pits.push(SpellPit {
                time: t,
                observed: true,
                pit,
                marks: fired,
                mark_probabilities,
            });
        }
        Ok(pits)
    }
}

/// Distance of the predictive PIT distribution from the uniform law,
/// estimated over event and censored spells alike: the largest gap between
/// the Kaplan–Meier estimate of the PIT distribution — an event spell is an
/// observation of its uniform, a censored spell is that uniform observed to
/// exceed the value emitted — and the uniform law, over the range the spells
/// cover. Under the model a spell's uniform exceeds its censored value
/// independently of the uniform itself given the history (the censoring on
/// the PIT scale is a function of the history and the exit alone), which is
/// what makes the estimate consistent. Without censoring it is the ordinary
/// Kolmogorov–Smirnov distance. `None` for
/// no spells. With parameters estimated from the same data it is a summary,
/// not a calibrated test.
pub fn pit_uniform_distance(pits: &[SpellPit]) -> Option<f64> {
    if pits.is_empty() {
        return None;
    }
    // Ties: an event at a value is counted before a censoring at the same
    // value, which leaves the censored spell in the risk set of the event.
    let mut spells: Vec<(f64, bool)> = pits.iter().map(|p| (p.pit, p.observed)).collect();
    spells.sort_by(|a, b| a.0.total_cmp(&b.0).then(b.1.cmp(&a.1)));
    let n = spells.len();
    let last_value = spells[n - 1].0;
    let mut distance = 0.0_f64;
    let mut survival = 1.0_f64;
    let mut i = 0usize;
    while i < n {
        let value = spells[i].0;
        let at_risk = (n - i) as f64;
        let mut events = 0usize;
        let mut j = i;
        while j < n && spells[j].0 == value {
            events += usize::from(spells[j].1);
            j += 1;
        }
        if events > 0 {
            let before = 1.0 - survival;
            survival *= 1.0 - events as f64 / at_risk;
            let after = 1.0 - survival;
            distance = distance
                .max((before - value).abs())
                .max((after - value).abs());
        }
        i = j;
    }
    // Between the last jump and the largest value the estimate is flat while
    // the uniform keeps rising: the gap at the end of the covered range.
    distance = distance.max((1.0 - survival - last_value).abs());
    Some(distance)
}
