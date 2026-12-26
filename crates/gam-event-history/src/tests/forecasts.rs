//! What a fit says of people and populations, and the error it reports for it.

use super::fits::assert_rank_stop_explained;
use super::*;
use crate::cohort::mesh_cells;
use crate::forecast::{SpellPit, pit_uniform_distance};
use crate::predictor::{EVENT_HISTORY_MODEL_KIND, EVENT_HISTORY_MODEL_VERSION};
use crate::window::WindowSpec;

/// Survival and the three expected counts `h` into a window at constant rates `r`: `e^{−Λh}` and
/// `(r_d/Λ)(1 − e^{−Λh})`, with `Λ` the total rate of the two causes of death.
fn at_constant_rates(rates: [f64; 3], h: f64) -> [f64; 4] {
    let total = rates[0] + rates[1];
    let decrement = -(-total * h).exp_m1() / total;
    [(-total * h).exp(), rates[0] * decrement, rates[1] * decrement, rates[2] * decrement]
}

/// The same four of a forecast at horizon `i`, and their checked errors.
pub(super) fn quantities(f: &Forecast, i: usize) -> ([f64; 4], [f64; 4]) {
    let [survival, first, second, third] = [f.survival[i], f.expected_counts[[i, 0]], f.expected_counts[[i, 1]], f.expected_counts[[i, 2]]];
    let errors = std::array::from_fn(|q| if q == 0 { f.survival_error[i] } else { f.expected_count_errors[[i, q - 1]] });
    ([survival, first, second, third], errors)
}

/// A forecast is within its checked error of an independent `exact`, known to `known`. The
/// quantities lie further from what they would be `otherwise` than that, so agreement is not
/// agreement with a simpler model, and an error inflated past the effect fails here.
pub(super) fn assert_covered(what: &str, f: &Forecast, i: usize, exact: [f64; 4], known: [f64; 4], otherwise: [f64; 4]) {
    let (forecast, errors) = quantities(f, i);
    for q in 0..4 {
        let bar = errors[q] + known[q];
        assert!((exact[q] - otherwise[q]).abs() > bar, "{what}, {q}: {} and {} are within {bar:e}", exact[q], otherwise[q]);
        assert_near(format_args!("{what}, {q}"), forecast[q], exact[q], bar);
    }
}

/// Everything a forecast says, bit for bit.
pub(super) fn bits(f: &Forecast) -> Vec<u64> {
    let survival = f.survival.iter().chain(&f.survival_sd).chain(&f.survival_error);
    let counts = f.expected_counts.iter().chain(&f.expected_count_sds).chain(&f.expected_count_errors);
    survival.chain(counts).map(|value| value.to_bits()).collect()
}

/// The fitted rates are events over exposure, the closed form's maximiser, to the inner solve's
/// own tolerance. Whoever died has no future.
#[test]
fn constant_rates_are_events_over_exposure_and_the_dead_have_no_future() {
    let exposure: f64 = CONSTANT.cohort.subjects.iter().map(|s| s.exit - s.entry).sum();
    for (d, rate) in CONSTANT.rates().into_iter().enumerate() {
        let events = CONSTANT.cohort.subjects.iter().flat_map(|s| &s.events).filter(|event| event.mark == d).count();
        let exact = events as f64 / exposure;
        assert_near(format_args!("the rate of mark {d}"), rate, exact, 1e-4 * exact);
    }
    let dead = CONSTANT.dead();
    let gone = CONSTANT.forecast(&CONSTANT.predictor_at_the_fit(), dead, &[dead.exit + 1.0]);
    assert_eq!((gone.survival[0], gone.expected_counts.sum()), (0.0, 0.0));
}

/// Forecasts at constant hazards are their closed forms, seven operations deep, within the
/// checked error: from a history, for a population that starts late, and over a window whose
/// integrated hazard of death is one hundred, where only the counts are above their error.
#[test]
fn constant_hazard_forecasts_are_exact_at_every_horizon() {
    let predictor = CONSTANT.predictor_at_the_fit();
    let rates = CONSTANT.rates();
    let total = rates[0] + rates[1];
    let rounding = |values: [f64; 4]| values.map(|value| 7.0 * f64::EPSILON * value);
    let hazards = [0.5, 2.0, 10.0];
    let censored = CONSTANT.censored();
    let from = |start: f64| hazards.map(|hazard| start + hazard / total);
    let history = CONSTANT.forecast(&predictor, censored, &from(censored.exit));
    let late = population(&predictor, 1.0, 0.0, &from(1.0));
    for (what, forecast, start) in [("a history", history, censored.exit), ("a population", late, 1.0)] {
        for (i, horizon) in from(start).into_iter().enumerate() {
            let exact = at_constant_rates(rates, horizon - start);
            assert_covered(&format!("{what} at {horizon}"), &forecast, i, exact, rounding(exact), [0.0; 4]);
        }
    }
    let horizon = 100.0 / total;
    let long = population(&predictor, 0.0, 0.0, &[horizon]);
    let (forecast, errors) = quantities(&long, 0);
    let exact = at_constant_rates(rates, horizon);
    for q in 1..4 {
        let bar = errors[q] + rounding(exact)[q];
        assert!(exact[q] > bar, "count {q}: {} is not above its bar {bar:e}", exact[q]);
        assert_near(format_args!("count {q} at hazard 100"), forecast[q], exact[q], bar);
    }
    // Survival and the two causes of death account for everyone.
    let bar = errors[0] + errors[1] + errors[2] + 2.0 * f64::EPSILON;
    assert!(bar < 1.0, "the checked error {bar} does not resolve a probability");
    assert_near("everyone at hazard 100", forecast[0] + forecast[1] + forecast[2], 1.0, bar);
}

/// Requests that end at one horizon integrate one mesh, so every horizon they share is the same
/// bit for bit. A window that ends at a shared horizon is another integration, and agrees within
/// the two checked errors.
#[test]
fn reporting_horizons_do_not_change_an_existing_forecast() {
    let predictor = CONSTANT.predictor_at_the_fit();
    let total = CONSTANT.rates()[0] + CONSTANT.rates()[1];
    let dense: Vec<f64> = (1..=100).map(|k| f64::from(k) / total).collect();
    let full = population(&predictor, 0.0, 0.0, &dense);
    let sparse = population(&predictor, 0.0, 0.0, &[dense[49], dense[99]]);
    for (i, k) in [(0, 49), (1, 99)] {
        let [few, many] = [quantities(&sparse, i).0, quantities(&full, k).0].map(|values| values.map(f64::to_bits));
        assert_eq!(few, many, "at integrated hazard {}", k + 1);
    }
    let alone = population(&predictor, 0.0, 0.0, &dense[49..50]);
    let ((ends, own), (among, theirs)) = (quantities(&alone, 0), quantities(&full, 49));
    for q in 1..4 {
        assert!(among[q] > own[q] + theirs[q], "count {q} is below its bar");
        assert_near(format_args!("count {q} at integrated hazard 50"), ends[q], among[q], own[q] + theirs[q]);
    }
}

/// With constant hazards the PIT of an event at `t` after the last one at `s` is
/// `1 − exp(−Λ (t − s))` with the total rate of all marks, and a mark's probability its share of
/// it.
#[test]
fn predictive_spells_follow_the_exponential_law_of_constant_hazards() {
    let predictor = CONSTANT.predictor_at_the_fit();
    let rates = CONSTANT.rates();
    let total: f64 = rates.iter().sum();
    let subject = CONSTANT.cohort.subjects.iter().max_by_key(|s| s.events.len()).expect("a subject");
    let spells = predictor.predictive_pit(CONSTANT.cohort.covariates.view(), subject, 0).expect("spells");
    let ended_by_event = subject.events.last().is_some_and(|event| event.time == subject.exit);
    assert_eq!(spells.len(), subject.events.len() + usize::from(!ended_by_event), "an event each, and a censored tail");
    let mut previous = subject.entry;
    for (event, spell) in subject.events.iter().zip(&spells) {
        assert!(spell.observed && spell.marks == [event.mark]);
        assert_near(format_args!("the PIT at {}", event.time), spell.pit, -(-total * (event.time - previous)).exp_m1(), 1e-8);
        for d in 0..3 {
            assert_near(format_args!("the share of mark {d}"), spell.mark_probabilities[d], rates[d] / total, 1e-12);
        }
        previous = event.time;
    }
}

/// Two terminal log rates known to within a factor of `e^{±5}` only: at some draws nobody
/// survives the first node of the window's mesh, at others nobody dies. The forecast is still a
/// number, and survival and the two causes of death still account for everyone.
#[test]
fn a_forecast_under_a_very_wide_posterior_accounts_for_everyone() {
    let mut predictor = CONSTANT.predictor();
    predictor.document.posterior = gaussian_posterior(&Array2::from_diag(&array![25.0, 25.0, 0.0]), &[1, 1, 1]);
    let f = population(&predictor, 0.0, 0.0, &[1.0 / (CONSTANT.rates()[0] + CONSTANT.rates()[1])]);
    let ([survival, first, second, _], _) = quantities(&f, 0);
    assert_near("everyone", survival + first + second, 1.0, 1e-12);
    assert!(f.survival_sd[0] > 0.3, "survival is nearly unknown, and its sd is {}", f.survival_sd[0]);
}

/// Which directions of the posterior are drawn does not depend on the units of a covariate: a
/// coefficient whose standard deviation is `1e-9` keeps its direction beside one of standard
/// deviation one.
#[test]
fn a_coefficient_in_small_units_keeps_its_posterior_direction() {
    let draws = |unit: f64| {
        gaussian_posterior(&array![[1.0, 0.5 * unit], [0.5 * unit, unit * unit]], &[1, 1]).steps
    };
    let (small, one) = (draws(1e-9), draws(1.0));
    assert_eq!(small.ncols(), 2);
    for ((row, column), exact) in one.indexed_iter() {
        assert_near(format_args!("{row}, {column}"), small[[row, column]] * [1.0, 1e9][row], *exact, 1e-14);
    }
}

/// A forecast is the posterior mean of the final probability, not the probability at a mean
/// coefficient (gam#2964).
///
/// The survival at one parameter state is `exp(−(λ₀ + λ₁) t)`. With independent normal posteriors
/// of the two terminal log-rates its mean is the product of two one-dimensional Gaussian
/// integrals, and so is its second moment. The average moves away from the survival at the fitted
/// rates in opposite directions on the two sides of `t λ = 1`, and both sides are read.
#[test]
fn a_forecast_is_the_posterior_mean_of_its_probability_2964() {
    let mut predictor = CONSTANT.predictor();
    let rates = CONSTANT.rates();
    let sds = [1.0, 0.5];
    predictor.document.posterior = gaussian_posterior(&Array2::from_diag(&array![1.0, 0.25, 0.0]), &[1, 1, 1]);
    // A log-rate with posterior sd s has mean rate `r exp(s²/2)`.
    let baseline = predictor.baseline_rates(array![[0.0, 1.0]].view(), 0).expect("baseline rates");
    for d in 0..2 {
        assert_near(format_args!("mark {d}"), baseline[[0, d]] / (rates[d] * (0.5_f64 * sds[d] * sds[d]).exp()), 1.0, 1e-12);
    }
    let total = rates[0] + rates[1];
    let elapsed = [1.0 / total, 4.0 / total];
    let f = population(&predictor, 0.0, 0.0, &elapsed);
    let survival_mean = |t: f64| -> f64 {
        let factor = |d: usize| integral(12.0, 0.01, |x| gaussian(x, 0.0, 1.0) * (-rates[d] * (sds[d] * x).exp() * t).exp());
        factor(0) * factor(1)
    };
    let tolerance = predictor.quadrature_tolerance();
    for (i, &t) in elapsed.iter().enumerate() {
        let (mean, at_the_fitted_rates) = (survival_mean(t), (-total * t).exp());
        let sd = (survival_mean(2.0 * t) - mean * mean).sqrt();
        let error = f.survival_error[i];
        // The mesh, the rule and the average are each within the tolerance.
        assert!(error <= 3.0 * tolerance * f.survival_sd[i], "error {error} with sd {}", f.survival_sd[i]);
        // The draws are fixed; four standard errors is the bar of one look.
        assert_near(format_args!("survival at {t}"), f.survival[i], mean, 4.0 * error);
        assert_near(format_args!("its sd at {t}"), f.survival_sd[i] / sd, 1.0, 4.0 * tolerance);
        let off = (f.survival[i] - mean).abs();
        assert!(2.0 * off < (at_the_fitted_rates - mean).abs(), "{} is as near the fitted rates' {at_the_fitted_rates}", f.survival[i]);
        assert_eq!(at_the_fitted_rates < mean, i == 1, "the average moves the other way on the other side");
        let ([survival, first, second, _], _) = quantities(&f, i);
        assert_near("everyone", survival + first + second, 1.0, 1e-12);
    }
}

/// A saved predictor forecasts what the fit it came from forecasts, bit for bit, out of an
/// artifact that names no training participant (gam#2966).
///
/// The one thing the artifact does not carry verbatim is the reference population's designs,
/// rebuilt from the saved profiles, grid times and frozen specifications. The second fixture is
/// centred, so that every posterior draw evolves the rebuilt population.
#[test]
fn a_saved_predictor_forecasts_what_its_fit_forecasts_2966() {
    for (label, fitted) in [("prior-centred", &*CONSTANT), ("risk-set centred", &*KINKED)] {
        let total = fitted.rates()[0] + fitted.rates()[1];
        let censored = fitted.censored();
        let horizons = [0.5, 1.0, 2.0].map(|hazard| censored.exit + hazard / total);
        let predictor = fitted.predictor();
        let text = predictor.saved_text().expect("a saved document");
        assert!(!text.contains(&censored.id), "{label}: the saved document names {:?}", censored.id);
        let reloaded = EventHistoryPredictor::from_saved_bytes(text.as_bytes()).expect("a reloaded predictor");
        let [served, own] = [&reloaded, &predictor].map(|predictor| {
            // The population opens at the reference law rather than at a history.
            [fitted.forecast(predictor, censored, &horizons), population(predictor, 0.0, 0.0, &horizons)].map(|f| bits(&f))
        });
        assert_eq!(served, own, "{label}");
    }
}

/// A payload of another kind, another version, or one whose schema and law disagree — here one
/// coefficient too few in the first block — is refused, and never migrated (gam#2966).
#[test]
fn a_saved_predictor_refuses_a_payload_it_cannot_rebuild_2966() {
    let text = CONSTANT.predictor().saved_text().expect("a saved document");
    assert!(EventHistoryPredictor::from_saved_bytes(text.as_bytes()).is_ok(), "the document this fit wrote must load");
    let version = |number: u64| format!("\"version\":{number}");
    let kind = |name: &str| format!("\"kind\":\"{name}\"");
    for (what, from, to) in [
        ("another version", version(EVENT_HISTORY_MODEL_VERSION), version(EVENT_HISTORY_MODEL_VERSION + 1)),
        ("another kind", kind(EVENT_HISTORY_MODEL_KIND), kind("another")),
        ("a widened block", "\"block_widths\":[1,1,1]".to_string(), "\"block_widths\":[2,1,1]".to_string()),
    ] {
        let damaged = text.replace(&from, &to);
        assert_ne!(damaged, text, "nothing was rewritten for {what}");
        assert!(EventHistoryPredictor::from_saved_bytes(damaged.as_bytes()).is_err(), "{what} was accepted");
    }
}

/// The information hierarchy is three conditionings of one model. The population tier is the
/// zero-count filter from the stationary prior at the population score; the score-only tier the
/// same filter at the subject's own score; the history tier continues from the subject's filtered
/// state. A positive score effect orders the first two by the score's sign.
///
/// Two history tiers are compared with each other, not with the score-only one. Observing a
/// history moves the latent mean, and it narrows the latent variance, which alone lowers
/// `E[exp(a z)]` for anybody. Between two subjects of about the same score, both narrowed, what
/// remains is the information their histories carry.
#[test]
fn forecast_tiers_population_score_and_history_are_one_model_conditioned_on_more() {
    let fitted = Fitted::new(recurrent(40, 1.0, 5).0, &spec(linear(), 11));
    assert_rank_stop_explained(&fitted.fit);
    let slope = fitted.fit.mark_coefficients(0)[1];
    assert!(slope > 0.0, "the score effect was simulated positive; fitted {slope}");
    let predictor = fitted.predictor();
    let horizons = [7.0, 8.0];
    let score_only = |start: f64, score: f64| population(&predictor, start, score, &horizons);
    let average = score_only(6.0, 0.0);
    assert_near("survival without a terminal mark", average.survival[1], 1.0, 1e-12);
    let average = average.expected_counts[[1, 0]];
    // The widest scores, which order the score-only tier against the population, and a band of
    // near-population scores, where the histories do the ordering.
    let score = |s: usize| fitted.cohort.covariates[[s, 0]];
    let mut by_size: Vec<usize> = (0..40).collect();
    by_size.sort_by(|&a, &b| score(a).abs().total_cmp(&score(b).abs()));
    for &s in by_size[..8].iter().chain(&by_size[36..]) {
        let alone = score_only(fitted.cohort.subjects[s].exit, score(s)).expected_counts[[1, 0]];
        assert_eq!(score(s) > 0.0, alone > average, "score {}: {alone} against the population's {average}", score(s));
    }
    let mut band: Vec<&SubjectHistory> =
        by_size[..8].iter().filter(|&&s| score(s).abs() < 0.5).map(|&s| &fitted.cohort.subjects[s]).collect();
    assert!(band.len() >= 4, "too few near-population scores to compare histories");
    band.sort_by_key(|subject| subject.events.len());
    let (poorest, richest) = (band[0], band[band.len() - 1]);
    assert!(richest.events.len() > poorest.events.len(), "the band must contain unequal histories");
    let [poor, rich] = [poorest, richest].map(|s| fitted.forecast(&predictor, s, &horizons).expected_counts[[1, 0]]);
    assert!(rich > poor, "{} events forecast {rich}, {} events {poor}", richest.events.len(), poorest.events.len());
}

/// Under a fitted latent state every forecast is a coherent set of probabilities, and the mark
/// probabilities of a spell that an event ended sum to one.
#[test]
fn forecast_probabilities_are_coherent_under_a_latent_state() {
    let fitted = Fitted::new(shared_state(), &spec(linear(), 9));
    assert!(fitted.fit.rank() >= 1, "no atom was grown: {:?}", fitted.fit.rank_path);
    let predictor = fitted.predictor();
    for subject in &fitted.cohort.subjects[..12] {
        let spells = predictor.predictive_pit(fitted.cohort.covariates.view(), subject, 0).expect("spells");
        let observed = spells.iter().filter(|spell| spell.observed).count();
        assert_eq!(observed, subject.events.len(), "one observed spell per event");
        for spell in &spells {
            assert!((0.0..=1.0).contains(&spell.pit) && spell.marks.is_empty() == !spell.observed);
            // The spell that ends at the exit has no mark to give a probability to.
            assert!(spell.observed || spell.time == subject.exit);
            assert_near("the mark probabilities", spell.mark_probabilities.iter().sum(), f64::from(spell.observed), 1e-9);
        }
        if subject.terminal_event(&fitted.cohort.mark_kinds).is_some() {
            continue;
        }
        let had_once = subject.events.iter().any(|event| event.mark == 1);
        let f = fitted.forecast(&predictor, subject, &[0.5, 1.5, 3.0].map(|after| subject.exit + after));
        let mut previous = [1.0, 0.0, 0.0, 0.0];
        for i in 0..3 {
            let (now @ [survival, died, once, _], _) = quantities(&f, i);
            assert!((0.0..=previous[0] + 1e-12).contains(&survival), "survival {survival} after {}", previous[0]);
            assert!((1..4).all(|q| now[q] >= previous[q] - 1e-12), "an expected count fell: {now:?} after {previous:?}");
            assert_near("the one terminal mark's incidence", died, 1.0 - survival, 1e-4);
            // A once-only mark has a probability, zero if it already fired. It ends no follow-up,
            // and whoever dies first never has it.
            assert!(!had_once || once == 0.0, "a second occurrence with probability {once}");
            assert!(once + died <= 1.0 + 1e-6, "first occurrence {once} beside death {died}");
            previous = now;
        }
    }
}

/// Kolmogorov-Smirnov distance of an uncensored PIT sample from the uniform law, to which
/// `pit_uniform_distance` must reduce when nothing is censored.
fn kolmogorov_smirnov(pits: &[f64]) -> f64 {
    let mut sorted = pits.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len() as f64;
    let gaps = sorted.iter().enumerate().map(|(i, u)| (u - i as f64 / n).abs().max(((i + 1) as f64 / n - u).abs()));
    gaps.fold(0.0, f64::max)
}

/// One terminal mark with a constant hazard, observed over a follow-up short against it: most
/// subjects are censored. The event PITs alone are uniform on `[0, 1 − e^{−λc}]`, so their
/// distance from the uniform law sits near `e^{−λc}` however right the model is. The Kaplan-Meier
/// distance over event and censored spells has no such floor.
#[test]
fn a_censored_tail_is_a_spell_and_the_distance_is_read_off_the_kaplan_meier_curve() {
    let marks: &[(f64, &[f64], MarkKind)] = &[(-2.3, &[0.0], MarkKind::Terminal)];
    let (cohort, _) = Simulation { people: 400, follow_up: 1.0, marks, slope: 0.0, rates: &[1.0], seed: 77 }.run();
    let fitted = Fitted::new(cohort, &spec(intercept(), 9));
    let predictor = fitted.predictor();
    let mut spells = Vec::new();
    for subject in &fitted.cohort.subjects {
        let own = predictor.predictive_pit(fitted.cohort.covariates.view(), subject, 0).expect("a spell");
        assert_eq!(own.len(), 1, "one spell per subject: its death, or its censored tail");
        let died = subject.terminal_event(&fitted.cohort.mark_kinds).is_some();
        assert_eq!((own[0].observed, own[0].time), (died, subject.exit));
        spells.extend(own);
    }
    let events: Vec<f64> = spells.iter().filter(|s| s.observed).map(|s| s.pit).collect();
    assert!((21..100).contains(&events.len()), "{} deaths among 400", events.len());
    let (event_only, floor) = (kolmogorov_smirnov(&events), (-fitted.fit.mark_coefficients(0)[0].exp()).exp());
    assert!(event_only > floor - 0.1, "the events alone are at {event_only}, their censoring floor is {floor}");
    let overall = pit_uniform_distance(&spells).expect("spells");
    assert!(overall < 0.1, "the distance {overall} of a right model must be at sampling size");
}

/// Four events alone; by hand, events at 0.2 and 0.6 with a censoring at 0.4: the estimate steps
/// to 1/3 at 0.2, stays there past the censoring, and steps to 1 at 0.6, so the largest gap is
/// 1 − 0.6. Censored spells alone never raise it, so the gap is the largest value itself.
#[test]
fn the_pit_distance_is_the_kaplan_meier_gap_and_reduces_to_kolmogorov_smirnov_without_censoring() {
    let uncensored = [0.1, 0.35, 0.6, 0.8];
    assert_near("the classical distance", kolmogorov_smirnov(&uncensored), 0.2, 1e-12);
    for (spells, distance) in [
        (uncensored.map(|pit| (pit, true)).to_vec(), 0.2),
        (vec![(0.2, true), (0.4, false), (0.6, true)], 0.4),
        (vec![(0.3, false), (0.5, false)], 0.5),
    ] {
        let spell = |(pit, observed)| SpellPit { time: 0.0, observed, pit, marks: Vec::new(), mark_probabilities: Vec::new() };
        let spells: Vec<SpellPit> = spells.into_iter().map(spell).collect();
        assert_near("the distance", pit_uniform_distance(&spells).expect("spells"), distance, 1e-12);
    }
    assert!(pit_uniform_distance(&[]).is_none());
}

/// A history cut at a time forecasts as if nothing later had been recorded, in the cohort's
/// covariate table and in one of its own. A cut past the exit of somebody still followed would
/// make up exposure, and one at the entry leaves nothing to condition on; after a death nothing
/// more could have been seen, so that history is returned whole.
#[test]
fn a_prefix_forecast_sees_only_what_was_known_at_the_cutoff() {
    let kinds = &CONSTANT.cohort.mark_kinds;
    let predictor = CONSTANT.predictor();
    let cutoff = 2.0;
    let subject = CONSTANT
        .cohort
        .subjects
        .iter()
        .find(|s| s.exit > 3.0 && s.terminal_event(kinds).is_none() && s.events.iter().any(|event| event.time > cutoff))
        .expect("somebody still followed, with events after the cutoff");
    let prefix = subject.prefix(cutoff, kinds).expect("prefix");
    assert!(prefix.exit == cutoff && prefix.events.iter().all(|event| event.time <= cutoff));
    let mut extended = subject.clone();
    extended.events.push(Event { time: 2.7, mark: 2 });
    let mut own = prefix.clone();
    own.segments.iter_mut().for_each(|segment| segment.row = 0);
    let horizons = [2.5, 3.0];
    let forecast = CONSTANT.forecast(&predictor, &prefix, &horizons);
    let again = CONSTANT.forecast(&predictor, &extended.prefix(cutoff, kinds).expect("prefix"), &horizons);
    assert_eq!(bits(&forecast), bits(&again));
    let in_table = |covariates: &Array2<f64>| {
        let request = ForecastRequest { history: &own, covariates: covariates.view(), stratum: 0, horizons: &horizons, future: &[] };
        predictor.forecast(&request)
    };
    let row = CONSTANT.cohort.covariates.row(subject.segments[0].row).to_owned().insert_axis(ndarray::Axis(0));
    assert_eq!(bits(&forecast), bits(&in_table(&row).expect("a forecast in its own table")));
    assert!(in_table(&Array2::zeros((1, 2))).is_err(), "a row of the wrong width was accepted");
    assert!(subject.prefix(subject.exit + 1.0, kinds).is_err() && subject.prefix(subject.entry, kinds).is_err());
    let dead = CONSTANT.dead();
    for after in [0.0, 0.5, 5.0] {
        assert_eq!(dead.prefix(dead.exit + after, kinds).expect("the end of the record"), *dead);
    }
}

/// `λ_d(z) = r_d exp(a_d z − a_d²/2)`: the intensities of a fit with one atom at state `z`.
pub(super) fn at_state(rates: [f64; 3], loadings: [f64; 3], z: f64) -> [f64; 3] {
    std::array::from_fn(|d| rates[d] * (loadings[d] * z - 0.5 * loadings[d] * loadings[d]).exp())
}

/// The forecast `h` after a history under a static atom: the constant-rate forecast averaged over
/// the state's posterior `φ(z) Π_e λ_{m_e}(z) exp(−Σ_d λ_d(z) T)`, with `events` the marks of the
/// history's events and `T` its follow-up. The error is what halving the step of the trapezoid
/// rule changes and the rounding of its sums, whose terms are all positive. What lies beyond
/// ±20 is below `e^{−100}`.
fn static_reference(rates: [f64; 3], loadings: [f64; 3], events: &[usize], follow_up: f64, h: f64) -> ([f64; 4], [f64; 4]) {
    let at = |step: f64| -> [f64; 4] {
        let average = |q: Option<usize>| {
            integral(20.0, step, |z| {
                let intensities = at_state(rates, loadings, z);
                let history: f64 = events.iter().map(|&mark| intensities[mark]).product();
                let weight = gaussian(z, 0.0, 1.0) * history * (-intensities.iter().sum::<f64>() * follow_up).exp();
                weight * q.map_or(1.0, |q| at_constant_rates(intensities, h)[q])
            })
        };
        std::array::from_fn(|q| average(Some(q)) / average(None))
    };
    let (coarse, value) = (at(0.01), at(0.005));
    let rounding = 2.0 * 8001.0 * f64::EPSILON;
    (value, std::array::from_fn(|q| (coarse[q] - value[q]).abs() + rounding * value[q]))
}

/// A latent state's density through time, by a route independent of the filter. The density
/// relative to the standard normal is held on the orthonormal Hermite basis of degree below
/// `order`, where the Ornstein-Uhlenbeck transition is diagonal (`e^{−nκ}`). The killing acts at
/// the Gauss-Hermite nodes by Strang splitting over equal steps, and the sub-densities are summed
/// by the trapezoid rule on those steps. Both are second order.
pub(super) struct Spectral {
    kappa: f64,
    /// The nodes and the roots of their weights.
    z: Vec<f64>,
    root: Vec<f64>,
    /// `√v ψ_n` at the nodes, orthonormal rows, with `ψ_{n+1} = (z ψ_n − √n ψ_{n−1}) / √(n+1)`.
    basis: Array2<f64>,
    intensities: Vec<[f64; 3]>,
    /// The density at the nodes, times `√v`: the stationary law to begin with.
    p: Array1<f64>,
}

impl Spectral {
    pub fn new(rates: [f64; 3], loadings: [f64; 3], kappa: f64, order: usize) -> Self {
        let rule = gam_math::quadrature::standard_normal_gauss_hermite_rule(order).expect("Gauss-Hermite rule");
        let (z, v): (Vec<f64>, Vec<f64>) = rule.into_iter().unzip();
        let root: Vec<f64> = v.iter().map(|v| v.sqrt()).collect();
        let mut basis = Array2::<f64>::zeros((order, order));
        for i in 0..order {
            basis[[0, i]] = root[i];
            basis[[1, i]] = z[i] * basis[[0, i]];
            for n in 1..order - 1 {
                let next = z[i] * basis[[n, i]] - (n as f64).sqrt() * basis[[n - 1, i]];
                basis[[n + 1, i]] = next / ((n + 1) as f64).sqrt();
            }
        }
        let intensities = z.iter().map(|&z| at_state(rates, loadings, z)).collect();
        Self { kappa, p: Array1::from(root.clone()), z, root, basis, intensities }
    }

    /// `E[f(z)]` under the density, times its mass.
    pub fn sum(&self, f: impl Fn(f64) -> f64) -> f64 {
        (0..self.z.len()).map(|i| self.root[i] * self.p[i] * f(self.z[i])).sum()
    }

    /// An event of mark `d`.
    pub fn event(&mut self, d: usize) {
        self.p.iter_mut().zip(&self.intensities).for_each(|(p, rates)| *p *= rates[d]);
    }

    /// `h` units of time in `steps` steps, killed by the `exposed` marks. Returns
    /// `∫ E[λ_d; alive] dt` of every mark.
    pub fn run(&mut self, h: f64, exposed: [bool; 3], steps: usize) -> [f64; 3] {
        let order = self.z.len();
        let dt = h / steps as f64;
        let decay = Array1::from_shape_fn(order, |n| (-(n as f64) * self.kappa * dt).exp());
        let hazard = |i: usize| (0..3).filter(|&d| exposed[d]).map(|d| self.intensities[i][d]).sum::<f64>();
        let half = Array2::from_diag(&Array1::from_shape_fn(order, |i| (-hazard(i) * 0.5 * dt).exp()));
        // One step on the density times `√v`.
        let step = half.dot(&self.basis.t()).dot(&Array2::from_diag(&decay)).dot(&self.basis).dot(&half);
        let mut counts = [0.0; 3];
        for at in 0..=steps {
            let weight = if at == 0 || at == steps { 0.5 * dt } else { dt };
            for (d, count) in counts.iter_mut().enumerate() {
                *count += weight * (0..order).map(|i| self.root[i] * self.p[i] * self.intensities[i][d]).sum::<f64>();
            }
            if at < steps {
                self.p = step.dot(&self.p);
            }
        }
        counts
    }
}

/// The forecast `h` ahead under a moving atom that `opened` leaves where it is from the stationary
/// law, in steps of which it is told how many. One Richardson step between `steps` and
/// `2 · steps` leaves a fourth-order value.
fn spectral(
    rates: [f64; 3], loadings: [f64; 3], kappa: f64, opened: &dyn Fn(&mut Spectral, usize), h: f64, order: usize, steps: usize,
) -> [f64; 4] {
    let run = |steps: usize| -> [f64; 4] {
        let mut state = Spectral::new(rates, loadings, kappa, order);
        opened(&mut state, steps);
        let alive = state.sum(|_| 1.0);
        let counts = state.run(h, [true, true, false], steps);
        [state.sum(|_| 1.0), counts[0], counts[1], counts[2]].map(|value| value / alive)
    };
    let (coarse, fine) = (run(steps), run(2 * steps));
    std::array::from_fn(|q| (4.0 * fine[q] - coarse[q]) / 3.0)
}

/// [`spectral`] at 56 basis functions and 800 steps, and the change across three resolutions,
/// both consecutive changes summed: they sit at the rounding floor, so the finer one being the
/// closer is not assumed.
pub(super) fn moving_reference(
    rates: [f64; 3], loadings: [f64; 3], kappa: f64, opened: &dyn Fn(&mut Spectral, usize), h: f64,
) -> ([f64; 4], [f64; 4]) {
    let [coarse, value, fine] = [(40, 400), (56, 800), (72, 1600)]
        .map(|(order, steps)| spectral(rates, loadings, kappa, opened, h, order, steps));
    (value, std::array::from_fn(|q| (coarse[q] - value[q]).abs() + (value[q] - fine[q]).abs()))
}

/// The loadings the atom tests give the constant hazards.
pub(super) const LOADINGS: [f64; 3] = [0.8, -0.5, 0.6];

/// The predictor at the fitted rates with one atom of [`LOADINGS`] and dimensionless rate `nu`
/// put into it. Every parameter it reads is then known exactly.
pub(super) fn with_one_atom(fitted: &Fitted, nu: f64) -> EventHistoryPredictor {
    let mut predictor = fitted.predictor_at_the_fit();
    predictor.fitted.loadings = LOADINGS.to_vec();
    predictor.fitted.rates = vec![nu];
    assert_eq!(predictor.rank(), 1);
    predictor
}

/// [`assert_covered`] for an atom's forecast, which must differ from the one without the atom,
/// with an error that the mesh and the rule each resolved to `√ε` of the value.
pub(super) fn assert_atom_covered(what: &str, f: &Forecast, i: usize, h: f64, rates: [f64; 3], (exact, known): ([f64; 4], [f64; 4])) {
    let (forecast, errors) = quantities(f, i);
    let resolved = |q: usize| errors[q] <= 2.0 * f64::EPSILON.sqrt() * forecast[q].abs();
    assert!((0..4).all(resolved), "{what} at {h}: {forecast:?} with unresolved errors {errors:?}");
    assert_covered(&format!("{what} at {h}"), f, i, exact, known, at_constant_rates(rates, h));
}

/// Under a static atom, from the stationary law and from a history. The second forecast opens at
/// the state the history implies, so the error must cover what filtering it contributed.
#[test]
fn a_static_factor_forecast_is_covered_by_its_reported_error() {
    let predictor = with_one_atom(&CONSTANT, 0.0);
    let rates = CONSTANT.rates();
    let offsets = [2.0, 10.0].map(|hazard| hazard / (rates[0] + rates[1]));
    let kinds = &CONSTANT.cohort.mark_kinds;
    let mut subjects = CONSTANT.cohort.subjects.iter();
    let subject = subjects.find(|s| s.terminal_event(kinds).is_none() && !s.events.is_empty()).expect("censored, with events");
    let marks: Vec<usize> = subject.events.iter().map(|event| event.mark).collect();
    let prior = population(&predictor, 0.0, 0.0, &offsets);
    let history = CONSTANT.forecast(&predictor, subject, &offsets.map(|offset| subject.exit + offset));
    for (what, forecast, marks, follow_up) in [("prior", prior, &[][..], 0.0), ("history", history, &marks, subject.exit)] {
        for (i, &h) in offsets.iter().enumerate() {
            let reference = static_reference(rates, LOADINGS, marks, follow_up, h);
            assert_atom_covered(what, &forecast, i, h, rates, reference);
        }
    }
}

/// Whichever Gauss-Hermite rule the fit was certified at, a window under a moving factor is
/// refined until its reported error is `√ε` and covers it.
#[test]
fn a_dynamic_factor_forecast_is_covered_by_its_reported_error() {
    for (order, fitted) in [(9, &*CONSTANT), (17, &constant_hazards(17))] {
        let rates = fitted.rates();
        let horizons = [2.0, 10.0].map(|hazard| hazard / (rates[0] + rates[1]));
        // The factor decorrelates about three times over the window.
        let kappa = 3.0 / horizons[1];
        let f = population(&with_one_atom(fitted, kappa * fitted.fit.time_scale), 0.0, 0.0, &horizons);
        for (i, &h) in horizons.iter().enumerate() {
            let reference = moving_reference(rates, LOADINGS, kappa, &|_, _| {}, h);
            assert_atom_covered(&format!("moving, from order {order}"), &f, i, h, rates, reference);
        }
    }
}

/// Every reference-grid time strictly inside a window is one of its mesh's breakpoints, beside
/// its start, its covariate changes and its last horizon. A grid time outside the window is not,
/// and no other horizon is.
#[test]
fn every_reference_grid_time_inside_a_window_is_a_breakpoint_of_its_mesh() {
    let segments = [1.0, 2.5].map(|start| CovariateSegment { start, row: 0 }).to_vec();
    let window = WindowSpec {
        stratum: 0,
        opening: None,
        path: SubjectHistory { entry: 1.0, segments, ..person(0, 0, 3.5, Vec::new()) },
        table: Array2::zeros((1, 1)),
        horizons: &[2.2, 3.5],
        at_risk: vec![true; 3],
    };
    let cells = mesh_cells(&window.path_with_kinks(&KINKED.predictor()), false, 0);
    assert_eq!(cells, vec![(1.0, 1.9), (1.9, 2.5), (2.5, 3.1), (3.1, 3.5)]);
}

/// A window across the reference grid's kinks is its closed form to the checked error: all marks
/// share the normaliser, so the forecast is the constant rates' one at the time
/// `∫₀ʰ e^{−log M(t)} dt`, which each linear piece gives as `(e^{−m₀} − e^{−m₁}) / slope`.
#[test]
fn a_centred_forecast_across_its_reference_grid_matches_its_closed_form() {
    let rates = KINKED.rates();
    let horizons = [1.3, 2.6, 4.4];
    let f = population(&KINKED.predictor_at_the_fit(), 0.0, 0.0, &horizons);
    for (i, &h) in horizons.iter().enumerate() {
        let pieces = KINKS.windows(2).filter(|piece| piece[0].0 < h).map(|piece| {
            let ((start, first), (end, last)) = (piece[0], piece[1]);
            let slope = (last - first) / (end - start);
            ((-first).exp() - (-first - slope * (end.min(h) - start)).exp()) / slope
        });
        let exact = at_constant_rates(rates, pieces.sum());
        // Some fifty operations deep.
        let known = exact.map(|value| 50.0 * f64::EPSILON * value);
        assert_covered(&format!("kinked at {h}"), &f, i, exact, known, at_constant_rates(rates, h));
    }
}
