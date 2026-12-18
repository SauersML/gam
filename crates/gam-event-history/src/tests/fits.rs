//! Whole fits: what they recover, what they refuse to grow, and where they are certified.

use super::*;
use crate::cohort::design_rows;
use crate::family::{
    Admitted, EvaluationSize, RankOutcome, certifiable, fit_at_rank, latent_block_spec, mark_block_spec, rate_chart,
    rate_from_chart,
};
use crate::forecast::pit_uniform_distance;
use crate::formula::covariate_spec_from_formula;
use gam_terms::FitNotes;
use gam_terms::smooth::build_term_collection_design;

/// A path that stopped on an unresolved decision stopped at the order the model is certified at,
/// with no certifiable rung above it.
pub(super) fn assert_rank_stop_explained(fit: &EventHistoryFit) {
    if let Some(growth) = fit.unresolved_growth() {
        let order = fit.quadrature.gauss_hermite_order;
        assert_eq!(growth.gauss_hermite_order, order);
        assert!(!certifiable(2 * order - 1, EvaluationSize::grown(&fit.family)), "order {} is certifiable", 2 * order - 1);
    }
}

/// One baseline `s(time)` for every mark.
pub(super) fn baseline_in_time(cohort: &EventHistoryCohort) -> EventHistorySpec {
    let mut spec = EventHistorySpec::new(Vec::new());
    let rows = design_rows(cohort, spec.quadrature_order).expect("design rows");
    let terms = covariate_spec_from_formula("s(time)", rows.view(), cohort, &mut FitNotes::default());
    spec.covariates = vec![terms.expect("baseline formula")];
    spec
}

fn exposure(cohort: &EventHistoryCohort) -> f64 {
    cohort.subjects.iter().map(|s| s.exit - s.entry).sum()
}

fn events_of(cohort: &EventHistoryCohort, mark: usize) -> f64 {
    cohort.subjects.iter().flat_map(|s| &s.events).filter(|event| event.mark == mark).count() as f64
}

/// The number of events at which Jeffreys' prior has a group fitted that had `events`: the root
/// of `m = events + ½x/(eˣ − 1)`, `x = m/4`. Without an event it is `4 ln(9/8)`.
fn events_with_prior(events: f64) -> f64 {
    (0..100).fold(events + 0.5, |m, _| events + 0.5 * (m / 4.0) / (m / 4.0).exp_m1())
}

/// Eighty people of one shared risk: the slope, the loading, the evidence that bought the atom,
/// the certificate of the quadrature, and the predictive law of the event times.
#[test]
fn fit_recovers_the_covariate_effect_and_a_positive_shared_risk_loading() {
    let (fitted, _) = &*SHARED_RISK;
    let fit = &fitted.fit;
    assert_rank_stop_explained(fit);
    let beta = fit.mark_coefficients(0);
    assert_eq!(beta.len(), 2, "intercept and slope");
    // The baseline is the average over the stationary state, `−0.8 + ½ · 1²`.
    assert_near("the population log-rate", beta[0], -0.3, 0.25);
    assert_near("the slope", beta[1], 0.5, 0.25);
    assert!(fit.rank() >= 1 && fit.atom_evidence()[0] > 0.0, "no atom was grown: {:?}", fit.rank_path);
    // The reported evidence is read from the exact profile along the direction, so it cannot
    // exceed the realised gain of the candidate, which re-optimises everything the profile held,
    // and it is closer to that gain than the score's second-order statistic.
    let step = &fit.rank_path[0];
    let short = step.log_likelihood_gain - step.evidence_gain;
    assert!(short >= -1e-9 && short.abs() < (step.standardised_gain - step.log_likelihood_gain).abs(), "{step:?}");
    // The gauge signs the loading positive. The covariance is its square plus its spread.
    let (loading, covariance) = (fit.loadings[[0, 0]], fit.covariance[[0, 0]]);
    assert!(loading > 0.4 && covariance >= loading * loading, "loading {loading}, covariance {covariance}");
    assert_near("the eigenvalue", fit.eigenvalues[0], covariance, 1e-12);
    assert!(fit.eigenvalue_sd[0].is_finite() && fit.eigenvalue_sd[0] > 0.0);
    assert_near("the effective rank", fit.effective_rank, 1.0, 1e-12);
    assert!(fit.atom_log_lambdas[0].is_finite() && fit.rates[0] > 0.0 && fit.rates[0].is_finite());
    // Doubling the Gauss-Hermite order and halving the mesh each move the coefficients by less
    // than the tolerance, in posterior standard deviations.
    let quadrature = &fit.quadrature;
    let tolerance = fit.family.quadrature_tolerance();
    assert!(quadrature.gauss_hermite.coefficient_shift <= tolerance && quadrature.mesh.coefficient_shift <= tolerance);
    assert_eq!(quadrature.gauss_hermite.candidate, 2 * quadrature.gauss_hermite_order - 1);
    assert_eq!(quadrature.mesh.candidate, quadrature.mesh_refinement + 1);
    let predictor = fitted.predictor();
    let forecast = fitted.forecast(&predictor, &fitted.cohort.subjects[0], &[6.5, 7.0, 8.0]);
    let counts = forecast.expected_counts.column(0).to_vec();
    assert!(counts[0] > 0.0 && counts.is_sorted(), "{counts:?}");
    assert_near("survival without a terminal mark", forecast.survival[0], 1.0, 1e-12);
    let mut spells = Vec::new();
    for subject in &fitted.cohort.subjects {
        let own = predictor.predictive_pit(fitted.cohort.covariates.view(), subject, 0).expect("spells");
        // A recurrent mark never ends follow-up, so the last spell is the censored tail.
        let (tail, observed) = own.split_last().expect("a tail");
        assert!(!tail.observed && tail.time == subject.exit && tail.marks.is_empty());
        assert_eq!(observed.len(), subject.events.len());
        for spell in observed {
            assert!(spell.observed && spell.marks == [0]);
            assert_near("the only mark's probability", spell.mark_probabilities[0], 1.0, 1e-12);
        }
        spells.extend(own);
    }
    assert!(spells.iter().all(|s| (0.0..=1.0).contains(&s.pit)));
    // Under the model these are independent uniforms with the tails censored. The parameters are
    // fitted, so this is a band around the Kolmogorov 95 % quantile, not a test.
    let distance = pit_uniform_distance(&spells).expect("spells");
    let events = spells.iter().filter(|s| s.observed).count() as f64;
    assert!(distance < 1.63 / events.sqrt() + 0.05, "distance {distance} over {events} events");
}

/// The smoothed latent state is the posterior of the simulated path: its mean tracks the path
/// the events were generated from, and its variance is the prior's narrowed by the history.
#[test]
fn the_smoothed_latent_state_tracks_the_simulated_path() {
    let (fitted, paths) = &*SHARED_RISK;
    let predictor = fitted.predictor();
    let mut pairs = Vec::new();
    for (subject, path) in fitted.cohort.subjects.iter().zip(paths) {
        let state = predictor.latent_state(fitted.cohort.covariates.view(), subject, 0).expect("latent state");
        assert_eq!((state.mean.nrows(), state.covariance.len()), (state.times.len(), state.times.len()));
        for (n, &t) in state.times.iter().enumerate() {
            let variance = state.covariance[n][[0, 0]];
            assert!(variance > 0.0 && variance <= 1.0 + 1e-9, "the prior's variance one is narrowed to {variance}");
            let step = ((t / 6.0 * path.nrows() as f64) as usize).min(path.nrows() - 1);
            pairs.push((state.mean[[n, 0]], path[[step, 0]]));
        }
    }
    let mean = |f: &dyn Fn(&(f64, f64)) -> f64| pairs.iter().map(f).sum::<f64>() / pairs.len() as f64;
    let (fitted_mean, truth) = (mean(&|p| p.0), mean(&|p| p.1));
    let covariance = mean(&|p| (p.0 - fitted_mean) * (p.1 - truth));
    let correlation = covariance / (mean(&|p| (p.0 - fitted_mean).powi(2)) * mean(&|p| (p.1 - truth).powi(2))).sqrt();
    assert!(correlation > 0.5, "the smoothed state's correlation with its path is {correlation}");
}

/// Nothing was shared, so the evidence refuses the first atom from its score, without a fit.
#[test]
fn a_cohort_without_shared_risk_grows_no_atom() {
    let fit = Fitted::new(recurrent(80, 0.0, 3).0, &spec(linear(), 11)).fit;
    let [step] = &fit.rank_path[..] else { panic!("one proposal is judged: {:?}", fit.rank_path) };
    assert!(matches!(step.outcome, RankOutcome::Refused), "{step:?}");
    assert_eq!((fit.rank(), fit.atom_evidence().len(), fit.loadings.len(), fit.rates.len()), (0, 0, 0, 0));
    assert_eq!((fit.covariance.sum(), fit.effective_rank), (0.0, 0.0));
}

/// The exact engine on the cohort that ran away under the Laplace engine (#2808): four marks,
/// three once-only diseases and death, a rank-two latent covariance with loadings at most 0.9.
/// The failure there was a fitted `C(0)` diagonal of `[0.0013, 398, 0.0033, 0.15]` against a
/// simulated `[0.81, 0.61, 0.64, 0.09]`. The exactly marginalised engine has no such corner —
/// with the population centring an event node's `−y a²/2` cancels the `exp(y² a²/2)` the
/// stationary state returns — so its `C(0)` sits within its own uncertainty of the truth.
#[test]
fn a_multi_mark_rank_two_cohort_does_not_run_away() {
    let marks: &[(f64, &[f64], MarkKind)] = &[
        (-1.2, &[0.9, 0.0], MarkKind::Once),
        (-1.5, &[0.6, 0.5], MarkKind::Once),
        (-1.3, &[0.0, 0.8], MarkKind::Once),
        (-2.2, &[0.3, 0.0], MarkKind::Terminal),
    ];
    let (cohort, _) = Simulation { people: 150, follow_up: 4.0, marks, slope: 0.3, rates: &[0.3, 1.5], seed: 61 }.run();
    let spec = spec(linear(), 9);
    let Fitted { cohort, fit } = Fitted::new(cohort, &spec);
    assert!(fit.rank() >= 1, "no atom was grown: {:?}", fit.rank_path);
    // The larger root of the loadings' Gram matrix [[1.26, 0.3], [0.3, 0.89]].
    let largest = 1.075 + 0.185_f64.hypot(0.3);
    assert_near("the top eigenvalue", fit.eigenvalues[0], largest, 3.0 * fit.eigenvalue_sd[0]);
    for (value, sd) in fit.eigenvalues.iter().zip(&fit.eigenvalue_sd) {
        assert!(*value <= largest + 3.0 * sd, "eigenvalue {value} ± {sd} exceeds the largest simulated one {largest}");
    }
    for (d, simulated) in [0.81_f64, 0.61, 0.64, 0.09].into_iter().enumerate() {
        let fitted = fit.covariance[[d, d]];
        assert!(fitted < 4.0 * simulated.max(0.25), "mark {d}: variance {fitted} ran away from {simulated}");
    }
    // #2627: the rank is decided, and every free rate fitted, on a mesh that resolves them. On
    // the coarsest mesh this cohort's likelihood has no interior rate maximum, and a rate fitted
    // there runs to the band's fast wall, where the likelihood is flat, and follows the mesh.
    let marks = fit.marks();
    let (order, refinement) = (fit.quadrature.gauss_hermite_order, fit.quadrature.mesh_refinement);
    assert!(refinement >= 1, "the rank was decided on the coarsest mesh");
    let band = fit.family.rate_band();
    let latent = marks * fit.rank()..fit.fit.block_states[marks].beta.len();
    let at_mode = fit.family.log_likelihood(&fit.fit.block_states).expect("likelihood at the mode");
    for slot in latent {
        let mut wall = fit.fit.block_states.clone();
        wall[marks].beta[slot] = rate_chart(band, band.1);
        let at_wall = fit.family.log_likelihood(&wall).expect("likelihood at the wall");
        assert!(at_mode - at_wall > 1e-6, "slot {slot}: {at_mode} at the fitted rate, {at_wall} at the fast wall");
    }
    // Every quantity no gauge touches, with its posterior sd: the marks' coefficients, the
    // eigenvalues of `C(0)` the rank carries and the free rates in order.
    let width: usize = fit.fit.block_states[..marks].iter().map(|s| s.beta.len()).sum();
    let quantities = |model: &EventHistoryFit| -> Vec<(f64, f64)> {
        let covariance = model.fit.beta_covariance().expect("posterior covariance");
        let sd = |q: usize| covariance[[q, q]].sqrt();
        let coefficients = model.fit.block_states[..marks].iter().flat_map(|s| s.beta.iter());
        let mut out: Vec<(f64, f64)> = coefficients.enumerate().map(|(q, &beta)| (beta, sd(q))).collect();
        out.extend((0..model.rank()).map(|j| (model.eigenvalues[j], model.eigenvalue_sd[j])));
        let mut rates: Vec<(f64, f64)> = (marks * model.rank()..model.fit.block_states[marks].beta.len())
            .map(|slot| {
                let rate = rate_from_chart(band, &OneSeed::seed(model.fit.block_states[marks].beta[slot], [1.0]));
                (rate.base, rate.rows[0].abs() * sd(width + slot))
            })
            .collect();
        rates.sort_by(|a, b| a.0.total_cmp(&b.0));
        out.extend(rates);
        out
    };
    // The certificate puts the fit within 0.05 posterior sd of the next mesh. A mesh two
    // halvings finer moves nothing by more than twice that.
    let mesh = refinement + 2;
    assert!(mesh <= cohort.mesh_refinement_ceiling(), "no mesh two rungs above {refinement}");
    let start = RankStart::of(&fit, None);
    let finer = fit_at_rank(&cohort, &spec, fit.rank(), Some(&start), Some((order, mesh)), None, mesh, 2)
        .expect("the certified model refitted on the finer mesh");
    let (certified, finer) = (quantities(&fit), quantities(&finer));
    assert_eq!(certified.len(), finer.len(), "the refit carries a different set of free rates");
    for (at, ((value, sd), (refitted, _))) in certified.iter().zip(&finer).enumerate() {
        assert_near(format_args!("quantity {at} on mesh {refinement} and {mesh}"), *value, *refitted, 0.1 * sd);
    }
}

/// People whose one recurrent mark has log-intensity `−0.5 + slope(t) · x`, by thinning under
/// `|slope| ≤ bound`.
fn varying_slope_cohort(people: usize, slope: &dyn Fn(f64) -> f64, bound: f64, seed: u64) -> EventHistoryCohort {
    let mut rng = Rng(seed);
    let mut covariates = Array2::<f64>::zeros((people, 1));
    let mut subjects = Vec::new();
    for s in 0..people {
        let x = rng.normal();
        covariates[[s, 0]] = x;
        let most = (-0.5 + bound * x.abs()).exp();
        let (mut events, mut time) = (Vec::new(), 0.0);
        loop {
            time -= rng.uniform().max(1e-300).ln() / most;
            if time >= 6.0 {
                break;
            }
            if rng.uniform() * most < (-0.5 + slope(time) * x).exp() {
                events.push(Event { time, mark: 0 });
            }
        }
        subjects.push(person(s, s, 6.0, events));
    }
    cohort_of(&[MarkKind::Recurrent], covariates, subjects)
}

/// An observed subject-level score enters the intensity as one penalised slope surface
/// `b(t) · x`: a continuous by-smooth keeps its constant, so its wiggliness ridge decides how
/// much the score's effect bends with time and its null-space ridge whether the effect exists at
/// all, both selected by REML. A declining effect is recovered as a decline; a score carrying
/// nothing collapses to zero.
#[test]
fn an_observed_score_enters_as_a_penalised_slope_surface() {
    let times = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5];
    let slopes = |cohort: EventHistoryCohort| -> Vec<f64> {
        let fit = Fitted::from_formulas(cohort, &["s(time, by=x)"], None).fit;
        let rows = Array2::from_shape_fn((2 * times.len(), 2), |(row, column)| {
            if column == 0 { f64::from(row % 2 == 0) } else { times[row / 2] }
        });
        let design = build_term_collection_design(rows.view(), &fit.frozen_specs[0]).expect("prediction design");
        let dense = design.design.try_to_dense_arc("score slope design").expect("dense design");
        let eta = &design.affine_offset + &dense.dot(fit.mark_coefficients(0));
        (0..times.len()).map(|i| eta[2 * i] - eta[2 * i + 1]).collect()
    };
    let truth = |t: f64| 1.0 - 0.15 * t;
    let declining = slopes(varying_slope_cohort(300, &truth, 1.0, 19));
    assert!(declining[0] - declining[5] > 0.35, "the effect declines by 0.75, the fit's by {declining:?}");
    for (&t, slope) in times.iter().zip(declining) {
        assert_near(format_args!("the slope at {t}"), slope, truth(t), 0.3);
    }
    for slope in slopes(varying_slope_cohort(300, &|_| 0.0, 0.0, 23)) {
        assert_near("the slope of an uninformative score", slope, 0.0, 0.15);
    }
}

/// Constant rates against their exact posterior, with one mark nobody had.
///
/// The exact model gives every rate the prior `Exponential(c)` at the strength `c` that maximises
/// the evidence. All marks share the exposure `E` here, so `c = DE/Y` for `D` marks with `Y`
/// events between them, and a rate with `y` events is Gamma(`y + 1`, `E + c`) afterwards. The
/// mark without events has no finite likelihood estimate: Jeffreys' prior fits it at about half
/// an event, and adds next to nothing to a mark with many ([`events_with_prior`]). So the two
/// models differ by what their priors count, half an event for the empty mark and one for the
/// others.
#[test]
fn constant_rates_match_their_exact_posterior_with_a_mark_nobody_had() {
    let mut cohort = competing_risks(66);
    for subject in &mut cohort.subjects {
        subject.events.retain(|event| event.mark != 2);
    }
    let fitted = Fitted::new(cohort, &spec(intercept(), 9));
    assert_eq!(fitted.fit.rank(), 0, "{:?}", fitted.fit.rank_path);
    let exposure = exposure(&fitted.cohort);
    let counts = [0, 1, 2].map(|mark| events_of(&fitted.cohort, mark));
    let strength = 3.0 * exposure / counts.iter().sum::<f64>();
    let shrunk = exposure / (exposure + strength);
    let predictor = fitted.predictor();
    let rates = predictor.baseline_rates(array![[0.0, 1.0]].view(), 0).expect("baseline rates");
    for (d, mode) in fitted.rates().into_iter().enumerate() {
        let own = events_with_prior(counts[d]);
        assert_near(format_args!("mark {d}'s mode in events"), mode * exposure, own, 1e-3 * own);
        // This model's draws are held to a twentieth of a standard deviation.
        let mean = rates[[0, d]] * exposure;
        assert_near(format_args!("mark {d}'s mean in events"), mean, own, 0.1 * own.sqrt());
        let shape = counts[d] + 1.0;
        assert_near(format_args!("mark {d}'s exact mean"), mean, shape * shrunk, 0.6 * shape.sqrt() * shrunk);
    }
    // The other two marks are absorbing, so it is expected less often than its rate says.
    let forecast = population(&predictor, 0.0, 0.0, &[1.0]);
    let (count, sd) = (forecast.expected_counts[[0, 2]], forecast.expected_count_sds[[0, 2]]);
    assert!(count > 0.0 && count < rates[[0, 2]], "the unseen mark is expected {count} times");
    assert!(sd > 0.5 * count && sd < 3.0 * count, "the unseen mark's count is {count} ± {sd}");
}

/// Forty people followed for one unit of time, with `counts[d]` of them having mark `d` once. The
/// people of each mark are spread over those of the mark before, and as many people have two
/// marks as would by chance.
fn small_cohort(counts: &[usize]) -> EventHistoryCohort {
    let steps = [1, 7, 11];
    let people = (0..40).map(|s| {
        let had = (0..counts.len()).filter(|&mark| (steps[mark] * s + 2 * mark) % 40 < counts[mark]);
        person(s, s, 1.0, had.map(|mark| Event { time: (2 * s + 1 + mark) as f64 / 83.0, mark }).collect())
    });
    let covariates = Array2::from_shape_fn((40, 1), |(s, _)| (s % 2) as f64);
    cohort_of(&vec![MarkKind::Recurrent; counts.len()], covariates, people.collect())
}

/// Small cohorts are fitted, whatever number of events each mark had, each mark as if it were
/// alone, and with no step between one that nobody had and one that somebody did.
#[test]
fn small_cohorts_are_fitted_at_their_event_counts() {
    let cohorts: [&[usize]; 20] = [
        &[0], &[1], &[2], &[3], &[5], &[8], &[12], &[16], &[20],
        &[0, 0], &[0, 1], &[0, 5], &[0, 30], &[1, 1], &[2, 2], &[5, 5], &[8, 8], &[12, 12], &[30, 30], &[0, 2, 9],
    ];
    for counts in cohorts {
        let fit = Fitted::new(small_cohort(counts), &spec(intercept(), 9)).fit;
        assert_eq!(fit.rank(), 0, "{counts:?} events");
        for (d, &count) in counts.iter().enumerate() {
            let own = events_with_prior(count as f64);
            let fitted = fit.mark_coefficients(d)[0].exp() * 40.0;
            assert_near(format_args!("mark {d} of {counts:?}"), fitted, own, 1e-3 * own);
        }
    }
}

/// A model of one mark, at a covariate level nobody had it at: the prior counts the level's own
/// rows, whether half of the people are there or one in ten, and in whatever unit the covariate
/// is.
#[test]
fn one_mark_with_a_level_nobody_had_it_at_is_fitted() {
    for (every, unit) in [(2, 1.0), (2, 10.0), (10, 1.0), (10, 10.0)] {
        let mut cohort = small_cohort(&[20]);
        let at_level = |s: usize| s % every == every - 1;
        for (s, subject) in cohort.subjects.iter_mut().enumerate() {
            cohort.covariates[[s, 0]] = if at_level(s) { unit } else { 0.0 };
            subject.events.retain(|_| !at_level(s));
        }
        let (events, people) = (events_of(&cohort, 0), 40.0 / every as f64);
        let fit = Fitted::from_formulas(cohort, &["linear(x, double_penalty=false)"], None).fit;
        let beta = fit.mark_coefficients(0);
        for (level, exposed, had) in [(0.0, 40.0 - people, events), (unit, people, 0.0)] {
            let own = events_with_prior(had);
            let fitted = (beta[0] + level * beta[1]).exp() * exposed;
            assert_near(format_args!("1 in {every} at {unit}, level {level}"), fitted, own, 1e-3 * own);
        }
    }
}

/// A covariate level at which nobody had an event, under a term no penalty reaches.
///
/// The two levels share no coefficient but the intercept, so the likelihood sends the effect to
/// minus infinity. Jeffreys' prior counts about half an event at the empty level, and next to
/// nothing at the other ([`events_with_prior`]).
#[test]
fn a_level_without_events_is_fitted_at_half_an_event() {
    let mut cohort = competing_risks(66);
    let (mut events, mut exposure) = ([0.0; 2], [0.0; 2]);
    for (s, subject) in cohort.subjects.iter_mut().enumerate() {
        let level = s % 2;
        cohort.covariates[[s, 0]] = level as f64;
        subject.events.retain(|event| level == 0 || event.mark != 2);
        events[level] += subject.events.iter().filter(|event| event.mark == 2).count() as f64;
        exposure[level] += subject.exit - subject.entry;
    }
    let fitted = Fitted::from_formulas(cohort, &["linear(x, double_penalty=false)"], None);
    let predictor = fitted.predictor();
    let beta = fitted.fit.mark_coefficients(2);
    let rates = predictor.baseline_rates(array![[0.0, 1.0], [1.0, 1.0]].view(), 0).expect("baseline rates");
    for level in 0..2 {
        let own = events_with_prior(events[level]);
        let mode = (beta[0] + level as f64 * beta[1]).exp() * exposure[level];
        assert_near(format_args!("the mode at level {level}, in events"), mode, own, 1e-3 * own);
        assert_near(format_args!("the mean at level {level}"), rates[[level, 2]] * exposure[level], own, 0.1 * own.sqrt());
    }
    let forecast = population(&predictor, 0.0, 1.0, &[1.0]);
    let (count, sd) = (forecast.expected_counts[[0, 2]], forecast.expected_count_sds[[0, 2]]);
    assert!(count > 0.0 && sd > 0.5 * count && sd < 3.0 * count, "the empty level's count is {count} ± {sd}");
}

/// The rate of a rare mark has the mean and the standard deviation of its own posterior, whatever
/// the other marks are.
///
/// With `y` events in each of several groups of people, a flat prior on the log-rates and one
/// coefficient per group, the rate of a group is Gamma(`y`) over its exposure: mean `y`, standard
/// deviation `√y`. The first mark's coefficients are an intercept and the difference between its
/// two groups, so its third derivative is not diagonal. The map is integrated on a product rule,
/// no draws. The Gaussian has these means 65, 18 and 10 % too high at 1, 3 and 5 events.
#[test]
fn a_rare_rate_has_the_moments_of_its_gamma_posterior() {
    let events = array![1.0, 5.0, 3.0, 0.5];
    let design = array![[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
    // The transposed inverse of the design.
    let back = array![[1.0, -1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
    let gram = |x: &Array2<f64>, weights: Array1<f64>| x.t().dot(&Array2::from_diag(&weights)).dot(x);
    let covariance = gram(&back, events.mapv(f64::recip));
    // What the first, and what the second coefficient of every mark adds to each log-rate.
    let along = [array![1.0, 1.0, 1.0, 1.0], array![0.0, 1.0, 0.0, 0.0]];
    let posterior = CoefficientPosterior::of(&covariance, &[2, 1, 1], |j| Ok(-gram(&design, &events * &along[j])));
    let posterior = posterior.expect("a posterior");
    let gh = GaussHermite::new(11).expect("rule");
    let (nodes, weights) = &gh.normal_rules[10];
    let (mut first, mut second) = (Array1::<f64>::zeros(4), Array1::<f64>::zeros(4));
    for flat in 0..11_usize.pow(4) {
        let at = [0, 1, 2, 3].map(|axis| flat / 11_usize.pow(axis) % 11);
        let weight: f64 = at.iter().map(|&i| weights[i]).product();
        let step = posterior.step(&at.map(|i| SQRT_2 * nodes[i]).to_vec().into()).expect("a step");
        let ratio = design.dot(&step).mapv(f64::exp);
        first.scaled_add(weight, &ratio);
        second.scaled_add(weight, &(&ratio * &ratio));
    }
    for (group, &y) in events.iter().enumerate() {
        let bar = if y < 1.0 { 0.02 } else { 0.005 };
        assert_near(format_args!("the mean over {y} events"), first[group], 1.0, bar);
        let sd = (second[group] - first[group].powi(2)).sqrt();
        assert_near(format_args!("the sd over √{y}"), sd * y.sqrt(), 1.0, bar);
    }
}

/// A mark seen three times over an exposure `E` has the baseline rate its exact posterior
/// expects. In units of `1/E` the rate `m` has the density `m² e^{−m}` times Jeffreys' prior
/// `√(1 − e^{−m/4})`, whose slope is the prior's share in [`events_with_prior`]. The Gaussian at
/// the mode expects about 15 % more. The model's draws are held to a twentieth of the standard
/// deviation.
#[test]
fn a_rare_marks_forecast_has_the_mean_of_its_rates_posterior() {
    let mut cohort = competing_risks(66);
    let mut seen = 0;
    for subject in &mut cohort.subjects {
        subject.events.retain(|event| {
            seen += usize::from(event.mark == 2);
            event.mark != 2 || seen <= 3
        });
    }
    let fitted = Fitted::new(cohort, &spec(intercept(), 9));
    assert_eq!((fitted.fit.rank(), events_of(&fitted.cohort, 2)), (0, 3.0));
    let exposure = exposure(&fitted.cohort);
    let mode = events_with_prior(3.0);
    assert_near("the mode in events", fitted.rates()[2] * exposure, mode, 1e-3 * mode);
    let moment = |power: i32| -> f64 {
        let density = |m: f64| m.powi(2) * (-m).exp() * (-(-m / 4.0).exp_m1()).sqrt();
        (1..60_000).map(|i| f64::from(i) * 1e-3).map(|m| m.powi(power) * density(m)).sum()
    };
    let exact = moment(1) / moment(0);
    let sd = (moment(2) / moment(0) - exact * exact).sqrt();
    let rates = fitted.predictor().baseline_rates(array![[0.0, 1.0]].view(), 0).expect("baseline rates");
    assert_near("the mean in events", rates[[0, 2]] * exposure, exact, 0.1 * sd);
}

#[test]
fn per_mark_formulas_give_each_mark_its_own_terms() {
    let mut fitted = Fitted::from_formulas(competing_risks(65), &["x", "1", "x"], None);
    let widths = [0, 1, 2].map(|d| fitted.fit.mark_coefficients(d).len());
    assert_eq!(widths, [2, 1, 2], "an intercept each, and x where the formula names it");
    assert!(fitted.fit.inference_notes.advisories.is_empty(), "{:?}", fitted.fit.inference_notes);
    let refused = fit_event_history_formulas(&mut fitted.cohort, &["x", "1"], BlockwiseFitOptions::default(), None)
        .err()
        .expect("two formulas for three marks must be refused");
    assert!(refused.to_string().contains("one per mark"), "{refused}");
}

/// Each atom's loadings carry the prior the evidence chose, held fixed, and its log-rate is an
/// unpenalised structural coordinate, the chart's of the dimensionless rate. A rate held at a
/// limit of the mesh's resolution has no coefficient, and the free one keeps its slot.
#[test]
fn the_latent_block_carries_fixed_loading_priors_and_free_rates() {
    let loadings = vec![0.8, -0.3, 0.1, 0.5];
    let band = (1e-6, 100.0);
    for (held, free) in [([false, false], &[-0.2_f64, 0.9][..]), ([true, false], &[0.9])] {
        let start = atoms_start(loadings.clone(), vec![-0.2, 0.9], vec![1.5, -0.4], held.to_vec());
        let latent = latent_block_spec(400, 2, 2, &start, band).expect("latent spec");
        let initial = latent.initial_beta.expect("initial").to_vec();
        assert_eq!(initial[..4], loadings);
        assert_eq!(initial.len(), 4 + free.len());
        for (chart, log_rate) in initial[4..].iter().zip(free) {
            assert_near("a rate from its chart", rate_from_chart(band, chart), log_rate.exp(), 1e-12 * log_rate.exp());
        }
        let fixed: Vec<Option<f64>> = latent.penalties.iter().map(|penalty| penalty.fixed_log_lambda()).collect();
        assert_eq!(fixed, [Some(1.5), Some(-0.4)], "one loading prior per atom");
        assert_eq!(latent.nullspace_dims, vec![2 + free.len(); 2], "the rates lie in every prior's null space");
    }
}

#[test]
fn the_fixed_lambda_inner_solve_converges_with_and_without_shared_risk() {
    for (loading, seed) in [(0.0, 3), (1.0, 7)] {
        let (cohort, _) = recurrent(80, loading, seed);
        let family = OneMark::new(&cohort, 9, 1, 11).family;
        let nodes = family.nodes();
        let design = build_term_collection_design(nodes.node_data.view(), &linear()).expect("design");
        let start = atoms_start(vec![1.0], vec![0.0], vec![0.0], vec![false]);
        let latent = latent_block_spec(nodes.total_nodes, 1, 1, &start, family.rate_band()).expect("latent spec");
        let specs = [mark_block_spec("event", &design), latent];
        gam_custom_family::fit_custom_family_fixed_log_lambdas(&family, &specs, &BlockwiseFitOptions::default())
            .unwrap_or_else(|error| panic!("loading {loading}: the inner solve did not converge: {error}"));
    }
}

/// Certifying an accepted candidate admits the candidate's converged fit as the ladder's first
/// rung instead of solving the same objective again (#2627, #2986).
///
/// The candidate is a rank-one model with a static frailty, the atom the rank path accepts on
/// this cohort, pinned at the setting the ladder starts from. The marks carry free `s(time)`
/// smoothing strengths, so a ladder that re-solved would walk its own outer path from the reset
/// strengths, to its own coefficients and solve counts; with none, a re-solve from the
/// candidate's mode could return it bit for bit, and this could not tell the two apart. A ladder
/// whose atom carries another loading prior, or whose first rung is another Gauss-Hermite order,
/// defines another objective, so it solves its own fit there.
#[test]
fn a_certified_rank_is_the_admitted_candidate_2627() {
    let cohort = shared_state();
    let mut spec = baseline_in_time(&cohort);
    let loadings = [1.4, 1.1, 1.2];
    // The loading prior's variance is the simulated loadings' mean square.
    let mean_square = loadings.iter().map(|a| a * a).sum::<f64>() / 3.0;
    let start = atoms_start(loadings.to_vec(), vec![f64::NEG_INFINITY], vec![-mean_square.ln()], vec![true]);
    let solved = |model: &EventHistoryFit| {
        let fit = &model.fit;
        let coefficients: Vec<Vec<f64>> = fit.block_states.iter().map(|state| state.beta.to_vec()).collect();
        let solves = (fit.outer_iterations, fit.outer_cost_evals, fit.inner_cycles, fit.inner_pirls_solves);
        (coefficients, fit.log_lambdas.to_vec(), solves)
    };
    let ladder = |spec: &EventHistorySpec, start: &RankStart, offered: EventHistoryFit| {
        fit_at_rank(&cohort, spec, 1, Some(start), None, Some(Admitted::of(offered)), 0, 2).expect("the ladder")
    };
    let candidate = fit_at_rank(&cohort, &spec, 1, Some(&start), Some((spec.gauss_hermite_order, 0)), None, 0, 2)
        .expect("the candidate at the ladder's first setting");
    let admitted = solved(&candidate);
    let certified = ladder(&spec, &RankStart::of(&candidate, None), candidate);
    let published = solved(&certified);
    assert_eq!(published, admitted, "the certified model must be the admitted candidate");
    // The prior's precision doubled.
    let mut other_prior = RankStart::of(&certified, None);
    other_prior.log_lambdas[0] += 2.0_f64.ln();
    let reprior = ladder(&spec, &other_prior, certified);
    let solved_reprior = solved(&reprior);
    assert!(solved_reprior != published, "a ladder under another loading prior read the candidate fitted under its own");
    spec.gauss_hermite_order = 2 * spec.gauss_hermite_order - 1;
    let elsewhere = ladder(&spec, &RankStart::of(&reprior, None), reprior);
    assert!(solved(&elsewhere) != solved_reprior, "a ladder from another order read the candidate as its fit");
}

/// Where every cell has one width the mesh ceiling is level 1. The step from there to level 2 is
/// checked like any other: a fit that level 1 resolves is returned, and one it does not resolve
/// is refused with the move it still makes. A hundred people move the slope by 0.29 posterior sd
/// from level 0 to 1 and by 0.019 from 1 to 2; forty times as many by `√40` times that.
#[test]
fn a_fit_at_the_mesh_ceiling_is_checked_before_it_is_refused() {
    let fitted = |scale: usize| {
        let people = (0..100 * scale).map(|s| {
            let time = if s < 40 * scale { 1.0 } else { 2.0 };
            let mut history = person(s, 0, 2.0, vec![Event { time, mark: 0 }]);
            history.segments.push(CovariateSegment { start: 1.0, row: 0 });
            history
        });
        let cohort = cohort_of(&[MarkKind::Recurrent], Array2::zeros((1, 0)), people.collect());
        assert_eq!(cohort.mesh_refinement_ceiling(), 1);
        // Without covariates, the linear term's column is time.
        let mut spec = spec(linear(), 9);
        spec.quadrature_order = 2;
        fit_at_rank(&cohort, &spec, 0, None, None, None, 0, 2)
    };
    let resolved = fitted(1).expect("level 1 resolves the slope").quadrature;
    assert_eq!((resolved.mesh_refinement, resolved.mesh.candidate), (1, 2));
    assert!(resolved.mesh.coefficient_shift <= 0.05, "{:?}", resolved.mesh);
    let refusal = fitted(40).err().expect("level 1 does not resolve the slope").to_string();
    assert!(refusal.contains("mesh refinement 1 still moves"), "{refusal}");
}
