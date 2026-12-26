//! What is known of a person at entry shapes the latent state they enter with, by one rule in the
//! fit and in the forecasts (gam#4635).

use super::derivatives::TwoMarks;
use super::forecasts::{LOADINGS, Spectral, assert_atom_covered, moving_reference, with_one_atom};
use super::*;
use crate::Reading;
use crate::covariance::{SubjectResiduals, best_new_atom, covariance_score, direction_information};
use crate::family::{Proposal, RankStart, Rung, certified_rank, propose_atom};

/// The times of the recurrent mark's events before [`late`]'s entry at 3.
const EARLIER: [f64; 3] = [1.0, 2.2, 2.9];

/// The time of the one diagnosis before the same entry of somebody whose record is not known.
const DIAGNOSED: f64 = 1.0;

/// Somebody followed from 3 to 3.5 with these events of the recurrent mark, whose record is
/// complete from `history_start` on.
fn late(events: &[f64], history_start: Option<f64>) -> SubjectHistory {
    let events = events.iter().map(|&time| Event { time, mark: 2 }).collect();
    SubjectHistory { entry: 3.0, history_start, ..person(0, 0, 3.5, events) }
}

/// Somebody brought to entry: with a complete record from time zero [`EARLIER`]'s events and
/// everything that did not happen in between, and otherwise with [`DIAGNOSED`] alone.
fn brought_in(complete: bool) -> impl Fn(&mut Spectral, usize) {
    move |state, steps| {
        let gaps: &[f64] = if complete { &[1.0, 1.2, 0.7, 0.1] } else { &[DIAGNOSED, 3.0 - DIAGNOSED] };
        for (i, &gap) in gaps.iter().enumerate() {
            if i > 0 {
                state.event(2);
            }
            state.run(gap, [complete; 3], steps);
        }
    }
}

/// The history [`brought_in`] stands for.
fn known_as(complete: bool) -> SubjectHistory {
    if complete { late(&EARLIER, Some(0.0)) } else { late(&[DIAGNOSED], None) }
}

/// `predictor` with its third mark a diagnosis that is made once, unless the record is `complete`.
fn with_a_diagnosis(mut predictor: EventHistoryPredictor, complete: bool) -> EventHistoryPredictor {
    if !complete {
        predictor.document.mark_kinds[2] = MarkKind::Once;
    }
    predictor
}

/// The constant hazards with one atom of [`LOADINGS`] and rate `kappa`, read by a rule and on a
/// mesh fine enough to be compared with an integral. A forecast finds its own.
fn trait_of_rate(kappa: f64) -> EventHistoryPredictor {
    let mut predictor = with_one_atom(&CONSTANT, kappa * CONSTANT.fit.time_scale);
    predictor.gh = GaussHermite::new(17).expect("rule");
    predictor.document.mesh_refinement += if kappa > 0.0 { 5 } else { 0 };
    predictor
}

/// The posterior mean and variance of the latent state as somebody comes in.
fn state_at_entry(predictor: &EventHistoryPredictor, history: &SubjectHistory) -> [f64; 2] {
    let just_in = SubjectHistory { exit: history.entry + 1e-7, ..history.clone() };
    let state = predictor.latent_state(CONSTANT.cohort.covariates.view(), &just_in, 0).expect("a state");
    assert!(state.times.iter().all(|&t| t >= history.entry), "the follow-up begins at entry");
    [state.mean[[0, 0]], state.covariance[0][[0, 0]]]
}

/// Earlier diagnoses open the latent state where a dense integral puts it, under a static and
/// under a moving trait, and the forecast follows. So does what did not happen, where the record
/// is said to be complete.
#[test]
fn earlier_diagnoses_open_the_state_and_the_forecast_a_dense_integral_gives_4635() {
    let rates = CONSTANT.rates();
    for (kappa, hazards) in [(0.0, &[2.0, 10.0][..]), (0.4, &[1.0])] {
        for complete in [false, true] {
            let predictor = with_a_diagnosis(trait_of_rate(kappa), complete);
            let what = format!("rate {kappa}, complete {complete}");
            let history = known_as(complete);
            let mut entry = Spectral::new(rates, LOADINGS, kappa, 56);
            brought_in(complete)(&mut entry, 1600);
            let mass = entry.sum(|_| 1.0);
            let mean = entry.sum(|z| z) / mass;
            let variance = entry.sum(|z| (z - mean).powi(2)) / mass;
            if !complete {
                // The diagnosis moves the mean by its loading, which the trait then forgets.
                let shift = LOADINGS[2] * (-kappa * (3.0 - DIAGNOSED)).exp();
                assert_near(format_args!("the oracle's mean, {what}"), mean, shift, 1e-9);
                assert_near(format_args!("the oracle's variance, {what}"), variance, 1.0, 1e-9);
            }
            let [own_mean, own_variance] = state_at_entry(&predictor, &history);
            assert_near(format_args!("the mean at entry, {what}"), own_mean, mean, 1e-6);
            assert_near(format_args!("the variance at entry, {what}"), own_variance, variance, 1e-6);
            let followed = |state: &mut Spectral, steps: usize| {
                brought_in(complete)(state, steps);
                state.run(0.5, [true, true, complete], steps);
            };
            let offsets: Vec<f64> = hazards.iter().map(|hazard| hazard / (rates[0] + rates[1])).collect();
            let horizons: Vec<f64> = offsets.iter().map(|offset| 3.5 + offset).collect();
            let own = with_a_diagnosis(with_one_atom(&CONSTANT, kappa * CONSTANT.fit.time_scale), complete);
            let forecast = CONSTANT.forecast(&own, &history, &horizons);
            for (i, &h) in offsets.iter().enumerate() {
                let mut reference = moving_reference(rates, LOADINGS, kappa, &followed, h);
                if !complete {
                    // Nobody is diagnosed twice.
                    (reference.0[3], reference.1[3]) = (0.0, 0.0);
                }
                assert_atom_covered(&what, &forecast, i, h, rates, reference);
            }
        }
    }
}

/// "Nothing happened before" and "nobody knows what happened before" are different claims. The
/// second leaves somebody without a listed event at the stationary law.
#[test]
fn no_earlier_diagnosis_is_not_an_unknown_history_4635() {
    let predictor = trait_of_rate(0.4);
    let nodes = |history: SubjectHistory| {
        let cohort = cohort_of(&CONSTANT.cohort.mark_kinds, Array2::zeros((1, 0)), vec![history]);
        expand_nodes(&cohort, 5, 0).expect("nodes").subjects.remove(0)
    };
    assert!(nodes(late(&[], None)).known.is_none(), "an unknown history adds nothing");
    assert!(nodes(late(&EARLIER, None)).known.is_none(), "three events in an unknown time say nothing of their rate");
    let [mean, variance] = state_at_entry(&predictor, &late(&[], None));
    assert_near("the mean of an unknown history", mean, 0.0, 1e-6);
    assert_near("its variance", variance, 1.0, 1e-6);
    let known = nodes(late(&[], Some(0.0))).known.expect("three years without an event");
    for d in 0..3 {
        assert_near(format_args!("the exposure of mark {d} before entry"), known.exposures.column(d).sum(), 3.0, 1e-12);
    }
    let [quiet, _] = state_at_entry(&predictor, &late(&[], Some(0.0)));
    assert!(quiet < -0.1, "three years without an event leave the state at {quiet}");
    let [forecast, unknown] =
        [Some(0.0), None].map(|start| CONSTANT.forecast(&predictor, &late(&[], start), &[4.5]).expected_counts[[0, 2]]);
    assert!(forecast < 0.95 * unknown, "{forecast} events after a quiet record, {unknown} after an unknown one");
}

/// A diagnosis says nothing about an event with which it shares no trait: the event's rate is
/// the same with and without it. Its forecast moves only where the diagnosis moves the risk of
/// dying first.
#[test]
fn an_unrelated_diagnosis_leaves_a_rate_and_moves_a_forecast_through_death_alone_4635() {
    // The deaths `0` and the event of interest `1`, which ends follow-up as well, beside the
    // diagnosis `2`.
    let expected = |loadings: [f64; 6], earlier: &[f64], after: f64| -> (f64, f64) {
        let mut predictor = with_a_diagnosis(CONSTANT.predictor_at_the_fit(), false);
        predictor.fitted.loadings = loadings.to_vec();
        predictor.fitted.rates = vec![0.0; 2];
        let forecast = CONSTANT.forecast(&predictor, &late(earlier, None), &[3.5 + after]);
        (forecast.expected_counts[[0, 1]], forecast.expected_count_errors[[0, 1]])
    };
    let (soon, later) = (1e-5, 4.0);
    let moves = |loadings: [f64; 6], after: f64| {
        let ((with, _), (without, _)) = (expected(loadings, &[DIAGNOSED], after), expected(loadings, &[], after));
        with / without - 1.0
    };
    let (alone, through_death, shared) =
        ([0.0, 0.0, 0.0, 0.7, 0.9, 0.0], [0.8, 0.0, 0.0, 0.7, 0.9, 0.0], [0.0, 0.0, 0.8, 0.7, 0.9, 0.0]);
    for after in [soon, later] {
        let ((with, error), (without, other)) = (expected(alone, &[DIAGNOSED], after), expected(alone, &[], after));
        assert_near(format_args!("an unrelated event {after} on"), with, without, error + other);
    }
    assert!(moves(through_death, soon).abs() < 1e-4, "the rate itself moved by {}", moves(through_death, soon));
    assert!(moves(through_death, later) < -0.1, "more deaths left the event as likely: {}", moves(through_death, later));
    assert!(moves(shared, soon) > 0.5, "a shared trait moved the rate by only {}", moves(shared, soon));
}

/// The likelihood is that of all nodes over that of the known ones, by the dense integral, and
/// its derivatives follow it. The known nodes' own log-intensities cancel where they carry an
/// event alone.
#[test]
fn the_likelihood_is_given_what_was_known_at_entry_4635() {
    let mut nodes = subject(2, &[0.0, 0.4, 1.1, 1.6], &[0.0, 0.3, 0.5, 0.2], &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0]);
    let free = TwoMarks { nodes: &nodes.clone(), atoms: 1, measured: &[], gh: GaussHermite::new(21).expect("rule") }
        .at(&[0.2, 0.4, -0.3, 0.1, -0.1, 0.0, 0.5, 0.2, 0.8, -0.4, 0.9], loglik);
    nodes.known = Some(Box::new(nodes.before_entry(2)));
    let subject = TwoMarks { nodes: &nodes, atoms: 1, measured: &[], gh: GaussHermite::new(21).expect("rule") };
    let theta = [0.2, 0.4, -0.3, 0.1, -0.1, 0.0, 0.5, 0.2, 0.8, -0.4, 0.9];
    let exact = subject.at(&theta, |inputs| {
        let known = nodes.known.as_deref().expect("known nodes");
        dense_loglik(inputs, 1401) - dense_loglik(&SubjectInputs { nodes: known, ..*inputs }, 1401)
    });
    let value = subject.at(&theta, loglik);
    assert_near("the conditional log-likelihood", value, exact, 1e-8);
    assert!((value - free).abs() > 0.1, "conditioning changed nothing: {value} against {free}");
    assert_eq!(subject.mismatches::<11>(&theta, 1e-6), Vec::<String>::new());
    let slopes = subject.slopes::<11>(&theta).rows;
    for at in [0, 4] {
        assert_near("the slope in the log-intensity at an earlier event", slopes[at], 0.0, 1e-12);
    }
}

/// The spells of a late entrant begin at entry, in the state their history left them in.
#[test]
fn the_first_spell_begins_at_entry_given_the_history_4635() {
    let rates = CONSTANT.rates();
    for kappa in [0.0, 0.4] {
        for complete in [false, true] {
            let predictor = with_a_diagnosis(trait_of_rate(kappa), complete);
            // Somebody with the diagnosis dies at 3.4, and the others have one more event then.
            let (mut history, fired) = (known_as(complete), if complete { 2 } else { 0 });
            history.events.push(Event { time: 3.4, mark: fired });
            if !complete {
                history.exit = 3.4;
            }
            let at_risk = [true, true, complete];
            let spells = predictor.predictive_pit(CONSTANT.cohort.covariates.view(), &history, 0).expect("spells");
            assert_eq!(spells.len(), if complete { 2 } else { 1 }, "the event at 3.4 and the censored tail");
            let mut state = Spectral::new(rates, LOADINGS, kappa, 56);
            brought_in(complete)(&mut state, 1600);
            let opened = state.sum(|_| 1.0);
            state.run(0.4, at_risk, 1600);
            let survived = state.sum(|_| 1.0);
            assert_near(format_args!("the PIT at 3.4, rate {kappa}"), spells[0].pit, 1.0 - survived / opened, 1e-6);
            if let Some(tail) = spells.get(1) {
                state.event(2);
                let reopened = state.sum(|_| 1.0);
                state.run(0.1, at_risk, 1600);
                assert_near("the PIT of the tail", tail.pit, 1.0 - state.sum(|_| 1.0) / reopened, 1e-6);
            }
        }
    }
}

/// The score of a further factor has mean zero given what was known at entry, and twice its
/// variance is the information a proposal reads, both summed over every pair of counts at two
/// nodes of two marks. The information's slope follows its differences.
#[test]
fn a_new_factor_is_scored_given_what_was_known_at_entry_4635() {
    let means = [0.3, 0.7, 0.5, 0.2];
    let (time_scale, log_rate) = (1.0, -0.4_f64);
    let person = |counts: [f64; 4]| {
        let mut scores = vec![1.0, -0.2, -0.1, 0.9];
        scores.extend((0..4).map(|i| counts[i] - means[i]));
        let curvatures = [&[0.0, 0.2, 0.1, 0.1], &means[..]].concat();
        let times = vec![0.0, 0.8, 1.5, 2.1];
        [SubjectResiduals { times, known: 2, scores, fourth_cumulants: curvatures.clone(), curvatures, pairs: Vec::new() }]
    };
    let direction = |angle: f64| [angle.cos(), angle.sin()];
    let v = direction(0.7);
    let (mut mean, mut square) = (0.0, 0.0);
    let poisson = |mean: f64, count: usize| -> f64 {
        (1..=count).fold((-mean).exp(), |term, i| term * mean / i as f64)
    };
    let most = 11_usize;
    for at in 0..most.pow(4) {
        let counts: [usize; 4] = std::array::from_fn(|i| at / most.pow(i as u32) % most);
        let weight: f64 = (0..4).map(|i| poisson(means[i], counts[i])).product();
        let [score, ..] = covariance_score(&person(counts.map(|count| count as f64)), 2, log_rate, time_scale);
        let u = 0.5 * (0..4).map(|i| v[i / 2] * v[i % 2] * score[[i / 2, i % 2]]).sum::<f64>();
        mean += weight * u;
        square += weight * u * u;
    }
    let information = |log_rate: f64, angle: f64| {
        let turned = [-angle.sin(), angle.cos()];
        direction_information(&person([0.0; 4]), 2, log_rate.exp() / time_scale, &direction(angle), Some(&turned))
    };
    let (value, slope) = information(log_rate, 0.7);
    assert_near("the score's mean", mean, 0.0, 1e-6);
    assert_near("the information", value, 2.0 * square, 1e-5);
    // Along the path on which the direction turns by one radian per unit of log rate.
    let h = 1e-5;
    let difference = (information(log_rate + h, 0.7 + h).0 - information(log_rate - h, 0.7 - h).0) / (2.0 * h);
    assert_near("its slope", slope, difference, 1e-8);
}

/// A mark's log-rate is skewed by the third derivative of the likelihood given what was known at
/// entry, and at the population intensity for people of whom nothing was.
#[test]
fn the_skew_of_a_rate_is_that_of_the_conditional_likelihood_4635() {
    let rates = [-1.0, -1.4, -0.3];
    let family = |starts: &[Option<f64>]| {
        let histories: [&[f64]; 3] = [&[1.2, 2.5, 3.2], &[], &[3.1, 3.3]];
        let people = starts.iter().flat_map(|&start| {
            histories.iter().filter(move |events| start.is_some() || events.iter().all(|&t| t > 3.0)).map(move |events| late(events, start))
        });
        let people = people.enumerate().map(|(i, one)| SubjectHistory { id: i.to_string(), ..one }).collect();
        let nodes = expand_nodes(&cohort_of(&CONSTANT.cohort.mark_kinds, Array2::zeros((1, 1)), people), 9, 1);
        let nodes = Arc::new(nodes.expect("nodes"));
        let designs = vec![Arc::new(Array2::ones((nodes.total_nodes, 1))); 3];
        let tolerance = spec(intercept(), 9).quadrature_tolerance;
        EventHistoryFamily::new(nodes, designs, 1, 17, 1.0, vec![Some(0.0)], tolerance).expect("a family")
    };
    let states = |family: &EventHistoryFamily, rates: [f64; 3]| -> Vec<ParameterBlockState> {
        let blocks = rates.map(|rate| (array![rate], rate)).into_iter().chain([(Array1::from(LOADINGS.to_vec()), 0.0)]);
        blocks.map(|(beta, eta)| ParameterBlockState { beta, eta: Array1::from_elem(family.nodes().total_nodes, eta) }).collect()
    };
    let skew = |family: &EventHistoryFamily| family.rate_skew(&states(family, rates), 0).expect("a skew");
    let (known, unknown, both) = (family(&[Some(1.0)]), family(&[None]), family(&[Some(1.0), None]));
    let h = 1e-4;
    for d in 0..3 {
        let hessian = |by: f64| {
            let mut moved = rates;
            moved[d] += by;
            known.joint_evaluation(&states(&known, moved)).expect("an evaluation").hessian[[d, d]]
        };
        let exact = (hessian(-h) - hessian(h)) / (2.0 * h);
        assert_near("the third derivative", skew(&known)[[d, d]], exact, 1e-6);
        let exposure: f64 = unknown.nodes().subjects.iter().flat_map(|subject| subject.exposures.column(d).to_vec()).sum();
        assert_near("the population's", skew(&unknown)[[d, d]], -exposure * rates[d].exp(), 1e-12);
        assert_near("the sum", skew(&both)[[d, d]], skew(&known)[[d, d]] + skew(&unknown)[[d, d]], 1e-12);
    }
}

/// A forecast for somebody with a complete record is the posterior mean over the coefficients of
/// the likelihood given such records, by an integral over a lasting trait, its loading and the rate.
#[test]
fn a_forecast_averages_over_the_posterior_given_the_history_4635() {
    let marks: &[(f64, &[f64], MarkKind)] = &[(-0.7, &[1.0], MarkKind::Recurrent)];
    let (cohort, _) = Simulation { people: 800, follow_up: 4.0, marks, slope: 0.0, rates: &[0.0], seed: 4635 }.run();
    let people = cohort.subjects.into_iter().map(|subject| SubjectHistory { entry: 2.0, history_start: Some(0.0), ..subject });
    let fitted = Fitted::new(cohort_of(&[MarkKind::Recurrent], Array2::zeros((800, 1)), people.collect()), &spec(intercept(), 9));
    assert_eq!((fitted.fit.rank(), &fitted.predictor().fitted.rates[..]), (1, &[0.0][..]));
    let mut counts = std::collections::BTreeMap::new();
    for subject in &fitted.cohort.subjects {
        let before = subject.events.iter().filter(|event| event.time <= 2.0).count();
        *counts.entry((before, subject.events.len())).or_insert(0.0) += 1.0;
    }
    let trait_grid: Vec<f64> = (-160..=160).map(|i| 0.05 * f64::from(i)).collect();
    // `Σ_z e^{k ln λ(z) − E λ(z) − z²/2}` for `k` events over the time `E`.
    let weigh = |events: usize, time: f64, rate: f64, loading: f64| -> f64 {
        let weight = |z: &f64| {
            let log_rate = rate - 0.5 * loading * loading + loading * z;
            (events as f64 * log_rate - time * log_rate.exp() - 0.5 * z * z).exp()
        };
        trait_grid.iter().map(weight).sum()
    };
    let prior = fitted.fit.atom_log_lambdas[0].exp();
    let mut posterior = Vec::new();
    for rate in (0..60).map(|i| -2.0 + 0.05 * f64::from(i)) {
        for loading in (0..50).map(|i| 0.04 * (f64::from(i) + 0.5)) {
            let term = |(&(before, all), people): (&(usize, usize), &f64)| {
                people * (weigh(all, 4.0, rate, loading) / weigh(before, 2.0, rate, loading)).ln()
            };
            posterior.push((counts.iter().map(term).sum::<f64>() - 0.5 * prior * loading * loading, rate, loading));
        }
    }
    let top = posterior.iter().map(|point| point.0).fold(f64::NEG_INFINITY, f64::max);
    let predictor = fitted.predictor();
    for events in 0..5 {
        let (mut mass, mut mean) = (0.0, 0.0);
        for &(value, rate, loading) in posterior.iter().filter(|point| point.0 > top - 20.0) {
            let weight = (value - top).exp();
            mass += weight;
            mean += weight * weigh(events + 1, 2.0, rate, loading) / weigh(events, 2.0, rate, loading);
        }
        let earlier = (0..events).map(|i| Event { time: 0.5 + 0.1 * i as f64, mark: 0 }).collect();
        let just_in = SubjectHistory { entry: 2.0, history_start: Some(0.0), ..person(0, 0, 2.0 + 1e-7, earlier) };
        let forecast = fitted.forecast(&predictor, &just_in, &[3.0]).expected_counts[[0, 0]];
        let what = format!("the expected count after {events} events, relative");
        assert_near(what, forecast * mass / mean, 1.0, 0.02);
    }
}

/// People who come in at 2 out of a population followed from birth to 5, with one lasting trait
/// behind an illness that comes back and death. The record of the illness is complete.
fn late_entrants(people: usize, seed: u64) -> Vec<SubjectHistory> {
    let marks: &[(f64, &[f64], MarkKind)] = &[(-1.2, &[1.0], MarkKind::Recurrent), (-2.4, &[0.9], MarkKind::Terminal)];
    let (cohort, _) = Simulation { people, follow_up: 5.0, marks, slope: 0.0, rates: &[0.0], seed }.run();
    let alive = cohort.subjects.into_iter().filter(|subject| subject.exit > 2.0);
    alive.map(|subject| SubjectHistory { entry: 2.0, history_start: Some(0.0), ..subject }).collect()
}

/// Forecasts for late entrants hold what happens to them, for those with earlier diagnoses and for
/// those without: at the coefficients the people were made from, and at a fit's own to within its
/// posterior. Blind to what was known at entry, the true coefficients miss both groups.
#[test]
fn forecasts_for_late_entrants_are_calibrated_with_and_without_earlier_diagnoses_4635() {
    let trained = late_entrants(400, 4635);
    let covariates = Array2::zeros((400, 1));
    let cohort = cohort_of(&[MarkKind::Recurrent, MarkKind::Terminal], covariates, trained);
    let fitted = Fitted::new(cohort, &spec(intercept(), 9));
    let predictor = fitted.predictor();
    // A lasting trait reads how many events there were and not when.
    assert_eq!(predictor.fitted.rates, [0.0], "{:?}", fitted.fit.rank_path);
    let mut truth = fitted.predictor_at_the_fit();
    truth.fitted.loadings = vec![1.0, 0.9];
    truth.fitted.mark_betas = vec![array![-1.2 + 0.5], array![-2.4 + 0.405]];
    let tested = late_entrants(20_000, 5364);
    let earlier = |subject: &SubjectHistory| subject.events.iter().filter(|event| event.time <= 2.0).count();
    let most = tested.iter().map(earlier).max().expect("people");
    // Every mark's expected count from entry to 5 and its posterior standard deviation, by the
    // number of events before entry.
    let forecasts = |predictor: &EventHistoryPredictor, blind: bool| -> Vec<[(f64, f64); 2]> {
        let after = |events: usize| {
            let events = if blind { 0 } else { events };
            let events = (0..events).map(|i| Event { time: 1.0 + 0.01 * i as f64, mark: 0 }).collect();
            let history_start = (!blind).then_some(0.0);
            let just_in = SubjectHistory { entry: 2.0, history_start, ..person(0, 0, 2.0 + 1e-7, events) };
            let forecast = fitted.forecast(predictor, &just_in, &[5.0]);
            std::array::from_fn(|d| (forecast.expected_counts[[0, d]], forecast.expected_count_sds[[0, d]]))
        };
        (0..=most).map(after).collect()
    };
    let [known, blind, own] = [forecasts(&truth, false), forecasts(&truth, true), forecasts(&predictor, false)];
    let saved = predictor.saved_text().expect("saved");
    let reloaded = EventHistoryPredictor::from_saved_bytes(saved.as_bytes()).expect("reloaded");
    assert_eq!(forecasts(&reloaded, false), own, "a reloaded model forecasts something else");
    for with in [false, true] {
        let group: Vec<&SubjectHistory> = tested.iter().filter(|subject| (earlier(subject) > 0) == with).collect();
        for d in 0..2 {
            // What happened less what was forecast, in standard errors. The coefficients' share of
            // the error is common to everybody.
            let miss = |forecasts: &[[(f64, f64); 2]]| {
                let (mut sum, mut squares, mut shared) = (0.0, 0.0, 0.0);
                for subject in &group {
                    let happened = subject.events.iter().filter(|event| event.time > 2.0 && event.mark == d).count();
                    let (expected, sd) = forecasts[earlier(subject)][d];
                    let difference = happened as f64 - expected;
                    sum += difference;
                    squares += difference * difference;
                    shared += sd;
                }
                sum / (squares + shared * shared).sqrt()
            };
            let what = format!("mark {d}, earlier diagnoses {with}");
            let [known, blind, own] = [&known, &blind, &own].map(|forecasts| miss(forecasts));
            assert!(known.abs() < 3.0, "{what}: {known} standard errors off at the true coefficients");
            assert!(own.abs() < 3.0, "{what}: {own} standard errors off at the fitted ones");
            assert!(blind.abs() > 5.0, "{what}: only {blind} standard errors off without the history");
        }
    }
}

/// Where everybody who has an event after entry had one in their known record, the likelihood rises
/// with a trait's strength to a finite limit and no prior of it is best. The search says so and ends,
/// where it used to widen the prior for ever. A few first events after entry bound it.
#[test]
fn a_trait_whose_strength_nothing_bounds_ends_the_search_4635() {
    let somebody = |i: usize, times: &[f64]| {
        let events = times.iter().map(|&time| Event { time, mark: 0 }).collect();
        SubjectHistory { entry: 2.0, history_start: Some(0.0), ..person(i, 0, 4.0, events) }
    };
    let often = [0.2, 0.7, 1.2, 1.7, 2.2, 2.7, 3.2, 3.7];
    let mut subjects: Vec<SubjectHistory> =
        (0..40).map(|i| somebody(i, if i % 2 == 0 { &often } else { &[] })).collect();
    let fit = |subjects: Vec<SubjectHistory>| {
        let covariates = Array2::zeros((subjects.len(), 1));
        Fitted::new(cohort_of(&[MarkKind::Recurrent], covariates, subjects), &spec(intercept(), 9)).fit
    };
    let unbounded = fit(subjects.clone());
    assert_eq!(unbounded.rank(), 0);
    let growth = unbounded.unresolved_growth().expect("the growth that no prior is best for");
    assert!(growth.reason.contains("no finite prior"), "{}", growth.reason);
    for i in (1..16).step_by(2) {
        subjects[i] = somebody(i, &[2.5]);
    }
    let bounded = fit(subjects);
    assert_eq!(bounded.rank(), 1, "{:?}", bounded.rank_path);
}

/// The rate of the first trait of `cohort`, fitted from where the search proposes it.
fn first_rate(cohort: &EventHistoryCohort) -> f64 {
    let spec = spec(intercept(), 9);
    let mut refinement = 0;
    loop {
        let fit = certified_rank(cohort, &spec, 0, None, None, refinement, 0).expect("a fit without traits");
        let residuals = fit.family.residuals(&fit.fit.block_states).expect("residuals");
        let resolution = fit.family.criterion_resolution();
        let atom = best_new_atom(&residuals, fit.marks(), cohort.time_scale(), fit.family.rate_band(), resolution);
        let atom = atom.expect("a rate").expect("a proposal");
        match propose_atom(&fit, cohort, &spec, atom, spec.quadrature_tolerance, 0).expect("a proposal") {
            Proposal::Resolved(atom) => {
                assert!(atom.ridge.accepted, "no trait");
                let start = RankStart::of(&fit, Some(atom));
                let grown = certified_rank(cohort, &spec, 1, Some(&start), None, refinement, 0).expect("a fit with a trait");
                return grown.log_rates[0].exp() / cohort.time_scale();
            }
            Proposal::Unresolved(_, Rung::Mesh, _) => refinement += 1,
            Proposal::Unresolved(_, Rung::GaussHermite, reason) | Proposal::Unbounded(reason) => panic!("{reason}"),
        }
    }
}

/// Late entrants get a trait that lasts or changes as theirs does. The scores in the known record
/// of somebody with a lasting trait are far larger than chance makes them, so the search can
/// propose too fast a rate, and the fit from there has to find the slow one. The time before entry
/// must not pass for a lasting trait either: events were rarer in it than the rates of the
/// follow-up say, or death is a mark that nobody in the cohort can have met before entry.
#[test]
fn late_entrants_get_a_trait_that_lasts_or_changes_as_theirs_does_4635() {
    let late = |cohort: EventHistoryCohort, entry: f64, kept: f64| {
        let mut rng = Rng(4635);
        let mut subjects: Vec<SubjectHistory> = cohort.subjects.into_iter().filter(|subject| subject.exit > entry).collect();
        for subject in &mut subjects {
            (subject.entry, subject.history_start) = (entry, Some(0.0));
            subject.events.retain(|event| event.time > entry || rng.uniform() < kept);
        }
        EventHistoryCohort { subjects, ..cohort }
    };
    let made = |people: usize, follow_up: f64, marks: &[(f64, &[f64], MarkKind)], rate: f64, seed: u64| {
        Simulation { people, follow_up, marks, slope: 0.0, rates: &[rate], seed }.run().0
    };
    let one: &[(f64, &[f64], MarkKind)] = &[(0.0, &[1.0], MarkKind::Recurrent)];
    let mortal: &[(f64, &[f64], MarkKind)] = &[(-0.4, &[0.9], MarkKind::Recurrent), (-0.5, &[0.0], MarkKind::Terminal)];
    let rarer: &[(f64, &[f64], MarkKind)] = &[(-0.4, &[0.9], MarkKind::Recurrent)];
    let lasting = first_rate(&late(made(30, 6.0, one, 0.0, 5), 4.0, 1.0));
    assert!(lasting < 0.01, "a lasting trait changes at rate {lasting}");
    for (what, truth, cohort) in [
        ("a slow trait", 0.15, late(made(40, 6.0, one, 0.15, 5), 4.0, 1.0)),
        ("rarer events before entry", 1.0, late(made(50, 6.0, rarer, 1.0, 3), 4.0, 0.4)),
        ("deaths", 1.0, late(made(300, 5.0, mortal, 1.0, 5), 3.0, 1.0)),
    ] {
        let rate = first_rate(&cohort);
        assert!((rate / truth).ln().abs() < 3.0_f64.ln(), "{what}: rate {rate} where {truth} is true");
    }
}

/// A coefficient that only the time before entry could tell is refused: that time is given and
/// not fitted. How large the covariate was in it does not matter.
#[test]
fn a_term_that_differs_only_before_entry_is_refused_4635() {
    let switched = |i: usize, at: f64| {
        let segments = vec![CovariateSegment { start: 0.0, row: 0 }, CovariateSegment { start: at, row: 1 }];
        let events = [0.4, 1.3, 2.6, 3.1].map(|t| Event { time: t + 0.01 * i as f64, mark: 0 }).to_vec();
        SubjectHistory { entry: 2.0, history_start: Some(0.0), segments, ..person(i, 0, 4.0, events) }
    };
    let cohort = |at: f64| {
        let subjects = (0..12).map(|i| switched(i, if i % 2 == 0 { at } else { 2.0 })).collect();
        cohort_of(&[MarkKind::Recurrent], array![[0.0], [1.0]], subjects)
    };
    let fit = |mut cohort: EventHistoryCohort| {
        fit_event_history_formulas(&mut cohort, &["linear(x, double_penalty=false)"], BlockwiseFitOptions::default(), None)
    };
    let untold = "tells the unpenalized terms of its formula apart";
    let refusal = |cohort: EventHistoryCohort| fit(cohort).err().expect("a refusal");
    let refused = refusal(cohort(1.0));
    assert!(matches!(&refused, EventHistoryError::InvalidInput { reason } if reason.contains(untold)), "{refused}");
    // A measurement is fitted where it is read, and its terms are told apart by nothing else.
    let mut measured = cohort(1.0);
    measured.mark_kinds[0] = MarkKind::Measured;
    for (i, subject) in measured.subjects.iter_mut().enumerate() {
        subject.events.clear();
        subject.readings = [2.5, 3.5].map(|time| Reading { time, mark: 0, value: time + (i % 5) as f64 }).to_vec();
    }
    measured.mark_names.push("m1".to_string());
    measured.mark_kinds.push(MarkKind::Once);
    measured.subjects.iter_mut().step_by(3).for_each(|subject| subject.events = vec![Event { time: 1.5, mark: 1 }]);
    measured.subjects[1].events = vec![Event { time: 3.0, mark: 1 }];
    let refused = refusal(measured);
    assert!(matches!(&refused, EventHistoryError::InvalidInput { reason } if reason.contains(untold) && reason.contains("read")), "{refused}");
    assert!(fit(cohort(3.0)).is_ok(), "a covariate that changes after entry was refused");
    let mut far = cohort(3.0);
    far.covariates = array![[0.0], [1.0], [5e7]];
    for subject in &mut far.subjects {
        subject.segments[0].row = 2;
        subject.segments.insert(1, CovariateSegment { start: 1.5, row: 0 });
    }
    // Rates over a covariate like that can overflow in the fit, which is another matter.
    let refused = matches!(fit(far), Err(EventHistoryError::InvalidInput { .. }));
    assert!(!refused, "a covariate that was far larger before entry was refused");
    let mut nobody = cohort(3.0);
    nobody.mark_kinds[0] = MarkKind::Once;
    nobody.subjects.iter_mut().for_each(|subject| subject.events.truncate(1));
    let refused = refusal(nobody);
    assert!(matches!(&refused, EventHistoryError::InvalidData { reason } if reason.contains("nobody is at risk")), "{refused}");
}

/// What `history_start` may be, and what a person's nodes are then read at.
#[test]
fn a_history_start_is_checked_and_opens_the_record_4635() {
    let segments = [(1.0, 0), (2.0, 1), (3.2, 0)].map(|(start, row)| CovariateSegment { start, row }).to_vec();
    let known = SubjectHistory { segments, ..late(&[0.5, 1.5, 3.0], Some(1.0)) };
    let cohort = cohort_of(&CONSTANT.cohort.mark_kinds, array![[10.0], [20.0]], vec![known.clone()]);
    let nodes = expand_nodes(&cohort, 5, 0).expect("nodes");
    let own = &nodes.subjects[0];
    let before = own.known.as_ref().expect("a known history");
    assert_eq!(before.len(), own.known_nodes());
    assert_eq!(before.times[before.len() - 1], 3.0, "the event at entry is known");
    assert!(before.times[0] > 1.0, "an event before the record has no time to be read against");
    assert_eq!(before.counts.column(2).sum(), 2.0);
    // The record begins after `history_start`.
    let at_the_start = late(&[1.0, 1.5, 3.0], Some(1.0));
    let at_the_start = SubjectHistory { segments: known.segments.clone(), ..at_the_start };
    let other = cohort_of(&CONSTANT.cohort.mark_kinds, array![[10.0], [20.0]], vec![at_the_start]);
    assert_eq!(expand_nodes(&other, 5, 0).expect("nodes").subjects[0].times, own.times);
    assert_near("the exposure before entry", before.exposures.column(2).sum(), 2.0, 1e-12);
    assert_near("the exposure of the follow-up", own.followed_exposures(2).iter().sum(), 0.5, 1e-12);
    for (n, &t) in own.times.iter().enumerate() {
        let row = usize::from((2.0..3.2).contains(&t));
        assert_eq!(nodes.node_data.row(n).to_vec(), [cohort.covariates[[row, 0]], t]);
    }
    // A diagnosis counts from before the record too, and is read where the record begins.
    let mut diagnosed = cohort.clone();
    diagnosed.mark_kinds[2] = MarkKind::Once;
    diagnosed.subjects[0].events.truncate(1);
    let nodes = expand_nodes(&diagnosed, 5, 0).expect("nodes");
    assert_eq!((nodes.subjects[0].times[0], nodes.node_data.row(0).to_vec()), (0.5, vec![10.0, 1.0]));
    assert_eq!(known.prefix(3.1, &cohort.mark_kinds).expect("a prefix").history_start, Some(1.0));
    for (start, reason) in [(3.1, "history_start"), (f64::NAN, "history_start"), (0.9, "at or before history_start")] {
        let mut wrong = cohort.clone();
        wrong.subjects[0].history_start = Some(start);
        let error = wrong.validate().expect_err("a history start that is not one").to_string();
        assert!(error.contains(reason), "{error}");
    }
    let mut unknown = cohort.clone();
    unknown.subjects[0].history_start = None;
    assert!(unknown.validate().is_err(), "a covariate change before an unknown record's entry was accepted");
}
