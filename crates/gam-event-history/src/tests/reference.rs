//! Risk-set centring: the reference population, the grid it is evolved on and that grid's
//! certificate.

use super::fits::baseline_in_time;
use super::*;
use crate::family::{Shift, reference_tail, refinement_shift, select_reference_grid};
use crate::preserve::{Normalisers, killing_masks, stratum_normalisers};
use gam_math::roundoff::{UNIT_ROUNDOFF, accumulation_growth};

fn even_grid(span: f64, intervals: usize) -> ReferenceGrid {
    let times: Vec<f64> = (0..=intervals).map(|n| span * n as f64 / intervals as f64).collect();
    ReferenceGrid { gaps: times.windows(2).map(|w| w[1] - w[0]).collect(), times }
}

/// One once-only mark with a constant log-baseline and one atom, over six units of time.
fn once<S: Jet>(
    intervals: usize, baseline: S, loading: S, rate: S, order: usize,
) -> Result<Normalisers<S>, EventHistoryError> {
    let gh = GaussHermite::new(order).expect("rule");
    let eta0 = vec![baseline; intervals + 1];
    stratum_normalisers(&even_grid(6.0, intervals), &eta0, &[loading], &[rate], 1.0, &gh, &[MarkKind::Once], 1)
}

/// The normaliser under a static factor by another road, without a recurrence in time. The
/// survival is `e^{−e^{η⁰} t}`, so inverting `E[exp(−h e^{az})]` there gives the accumulated
/// hazard `h`, and the normaliser is the mean activity `e^{az}` of those still at risk.
fn static_normaliser(eta0: f64, loading: f64, t: f64) -> f64 {
    let surviving = (-eta0.exp() * t).exp();
    let moment = |h: f64, power: i32| {
        integral(9.0, 0.009, |z| {
            let activity = (loading * z).exp();
            gaussian(z, 0.0, 1.0) * activity.powi(power) * (-h * activity).exp()
        })
    };
    let (mut lower, mut upper) = (0.0, 1.0);
    while moment(upper, 0) > surviving {
        upper *= 2.0;
    }
    for _ in 0..55 {
        let middle = 0.5 * (lower + upper);
        if moment(middle, 0) > surviving {
            lower = middle;
        } else {
            upper = middle;
        }
    }
    (moment(upper, 1) / surviving).ln()
}

/// A first-occurrence mark, a static frailty and a constant baseline: the case an independent
/// one-dimensional quadrature settles.
#[test]
fn the_risk_set_normaliser_matches_an_independent_quadrature_of_the_population() {
    let (eta0, loading, horizon) = (-1.2_f64, 0.9_f64, 6.0);
    let out = once(480, eta0, loading, 1e-6, 15).expect("reference population");
    let normaliser = &out.log_normaliser;
    for (n, value) in normaliser.iter().enumerate().step_by(20) {
        let t = horizon * n as f64 / 480.0;
        assert_near(format_args!("log M at {t}"), *value, static_normaliser(eta0, loading, t), 5e-5);
    }
    // At time zero the risk set is the whole population, where the normaliser is the stationary
    // prior's own `½a²`. It falls from there: the survivors are the low activities.
    assert_near("log M at time zero", normaliser[0], 0.5 * loading * loading, 1e-9);
    assert!(normaliser[480] < normaliser[0] - 0.15, "the normaliser must fall: {} to {}", normaliser[0], normaliser[480]);
    // What the centring is for: the marginal survival of the reference population is the integral
    // of its own baseline. Centred on the prior, the population outlives it.
    let claimed = (-horizon * eta0.exp()).exp();
    assert_near("the survival", out.log_risk_mass[480].exp(), claimed, 5e-3);
    let prior_centred = integral(9.0, 0.009, |z| {
        gaussian(z, 0.0, 1.0) * (-horizon * (eta0 - 0.5 * loading * loading + loading * z).exp()).exp()
    });
    assert!(prior_centred > claimed + 0.02, "centred on the prior {prior_centred} survive, the baseline says {claimed}");
}

/// The production grid's initial resolution and two refinements.
#[test]
fn production_reference_grid_converges_to_the_survival_identity() {
    let baseline = -1.2_f64;
    let errors = [36, 72, 144].map(|intervals| {
        let out = once(intervals, baseline, 0.9, 1e-8, 15).expect("reference population");
        (out.log_risk_mass[intervals].exp() - (-6.0 * baseline.exp()).exp()).abs()
    });
    assert!(errors[1] < 0.4 * errors[0] && errors[2] < 0.4 * errors[1] && errors[2] < 2e-5, "{errors:?}");
}

#[test]
fn without_loadings_the_two_centrings_are_the_same_model() {
    let gh = GaussHermite::new(9).expect("rule");
    let eta0: Vec<f64> = (0..18).map(|i| -1.0 - 0.01 * f64::from(i)).collect();
    let kinds = [MarkKind::Once, MarkKind::Terminal];
    let out = stratum_normalisers(&even_grid(4.0, 8), &eta0, &[0.0, 0.0], &[0.5], 1.0, &gh, &kinds, 1);
    let out = out.expect("reference population");
    assert!(out.log_normaliser.iter().all(|value| value.abs() < 1e-12), "{:?}", out.log_normaliser);
    assert_eq!(out.masks, 2, "a once-only mark and a terminal one have different risk sets");
}

/// A recurrent mark and a terminal one are both at risk while alive, so they share the living's
/// killing; each once-only mark adds itself.
#[test]
fn every_mark_kind_gets_the_risk_set_its_kind_defines() {
    let (masks, of_mark) = killing_masks(&[MarkKind::Once, MarkKind::Recurrent, MarkKind::Terminal, MarkKind::Once]);
    assert_eq!(masks.len(), 3);
    for (mark, mask) in [
        (0, [true, false, true, false]),
        (1, [false, false, true, false]),
        (2, [false, false, true, false]),
        (3, [false, false, true, true]),
    ] {
        assert_eq!(masks[of_mark[mark]], mask, "mark {mark}");
    }
}

/// Two first-occurrence marks sharing one frailty. Two, because a frailty is identified across
/// marks: with a single mark its only signature is a marginal rate that falls with time, which a
/// baseline free to follow time already explains, and the evidence rightly buys no atom.
///
/// The survivors are the low activities, so the incidence among those still at risk falls, and
/// the fitted `exp(η⁰(t))` of the risk-set centring tracks that curve. The stationary prior's
/// centring reads the same surface as a rate over the cohort as it started, above the late risk
/// sets' rate.
#[test]
fn a_risk_set_centred_fit_reads_its_baseline_as_the_marginal_incidence() {
    let marks: &[(f64, &[f64], MarkKind)] = &[(-1.3, &[0.9], MarkKind::Once), (-1.5, &[0.8], MarkKind::Once)];
    let (cohort, _) = Simulation { people: 600, follow_up: 5.0, marks, slope: 0.0, rates: &[0.05], seed: 4242 }.run();
    // The first mark's events and its own risk set's exposure in five bins of one time unit.
    let (mut events, mut exposure) = ([0.0; 5], [0.0; 5]);
    for subject in &cohort.subjects {
        let first = subject.events.iter().find(|event| event.mark == 0).map(|event| event.time);
        let stop = first.unwrap_or(subject.exit);
        for (bin, exposed) in exposure.iter_mut().enumerate() {
            *exposed += (stop - bin as f64).clamp(0.0, 1.0);
        }
        if let Some(time) = first {
            events[time as usize] += 1.0;
        }
    }
    let empirical: [f64; 5] = std::array::from_fn(|bin| events[bin] / exposure[bin]);
    assert!(empirical[4] < 0.8 * empirical[0], "the fixture's risk set must be visibly selected: {empirical:?}");
    // The mean of `exp(η⁰)` over the training nodes of each bin.
    let baseline = |fit: &EventHistoryFit| -> [f64; 5] {
        let (mut total, mut count) = ([0.0; 5], [0.0; 5]);
        for subject in &fit.nodes.subjects {
            for (n, &t) in subject.times.iter().enumerate() {
                let bin = (t as usize).min(4);
                total[bin] += fit.fit.block_states[0].eta[subject.first_row + n].exp();
                count[bin] += 1.0;
            }
        }
        std::array::from_fn(|bin| total[bin] / count[bin])
    };
    let mut spec = baseline_in_time(&cohort);
    let prior = Fitted::new(cohort.clone(), &spec).fit;
    spec.reference = Some(ReferenceStrata::single(0, cohort.subjects.len()));
    let centred = Fitted::new(cohort, &spec).fit;
    assert!(centred.rank() > 0, "the fixture must buy a latent direction for the centrings to differ");
    let (centred_rate, prior_rate) = (baseline(&centred), baseline(&prior));
    for bin in 0..5 {
        // The sampling error of a rate from that bin's own events.
        let bar = 4.0 / events[bin].sqrt() * empirical[bin];
        assert_near(format_args!("the baseline in bin {bin}"), centred_rate[bin], empirical[bin], bar);
    }
    assert!(prior_rate[4] > centred_rate[4], "the prior's baseline {prior_rate:?} against {centred_rate:?}");
    // The fit publishes the reference population of its own coefficients, on a certified grid.
    assert!(!centred.reference_refinements.is_empty());
    assert!(centred.reference_certificate.is_some_and(|certificate| certificate <= spec.quadrature_tolerance));
    let own = centred.centring.as_ref().expect("a centring");
    let again = centred.family.refresh_normaliser(&centred.fit.block_states).expect("the same evolution");
    assert_eq!((&own.log_normaliser, &own.log_risk_mass), (&again.log_normaliser, &again.log_risk_mass));
    assert!(!own.log_risk_mass.is_empty() && own.masks > 0);
}

#[test]
fn reference_endpoints_are_supported_and_extrapolation_is_rejected() {
    let grid = even_grid(1.0, 1);
    assert_eq!(grid.locate(0.0).expect("the start"), (0, 0.0));
    assert_eq!(grid.locate(1.0).expect("the end"), (0, 1.0));
    for t in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
        assert!(grid.locate(t).is_err(), "{t} is off the grid");
    }
    assert!(ReferenceGrid { times: vec![], gaps: vec![] }.locate(0.0).is_err());
}

#[test]
fn reference_grid_and_strata_round_trip_without_changing_positions() {
    let grid = ReferenceGrid { times: vec![0.1, 1.7, 2.9], gaps: vec![1.7 - 0.1, 2.9 - 1.7] };
    let strata = ReferenceStrata { rows: (0..12).rev().collect(), subject: vec![10, 2, 11, 0] };
    let text = serde_json::to_string(&(&grid, &strata)).expect("saved");
    let (grid_again, strata_again): (ReferenceGrid, ReferenceStrata) = serde_json::from_str(&text).expect("reloaded");
    assert_eq!((&grid_again.times, &grid_again.gaps, &strata_again), (&grid.times, &grid.gaps, &strata));
    strata_again.validate(4, 12).expect("valid strata");
}

/// The documented cohort (docs/event-history.md) fits under risk-set centring (#2627). A fixed
/// cap of twelve midpoint iterations with a literal tolerance refused it where the map contracts.
#[test]
fn reference_midpoint_resolves_the_documented_cohort_2627() {
    let mut state = 0x2627_0000_0000_0001_u64;
    let mut uniform = move || {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    };
    let mut covariates = Array2::<f64>::zeros((200, 1));
    let subjects = (0..200)
        .map(|i| {
            let (u1, u2) = (uniform(), uniform());
            let x = (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos();
            covariates[[i, 0]] = x;
            let death = -uniform().ln() / 0.15;
            let disease = -uniform().ln() / (0.25 * (0.5 * x).exp());
            let exit = death.min(4.0);
            let events = [(disease, 0, disease < exit), (death, 1, death < 4.0)];
            let events = events.into_iter().filter(|event| event.2).map(|(time, mark, _)| Event { time, mark });
            person(i, i, exit, events.collect())
        })
        .collect();
    let cohort = cohort_of(&[MarkKind::Once, MarkKind::Terminal], covariates, subjects);
    let fitted = Fitted::from_formulas(cohort, &["s(time, by=x)", "s(time)"], Some(ReferenceStrata::single(0, 200)));
    assert!(fitted.fit.reference_certificate.is_some(), "a risk-set centred fit publishes its reference certificate");
}

/// The midpoint step refuses exactly where its map does not contract (#2627). At step 3 a loading
/// of 2 makes successive changes of the midpoint shift grow (ratio 1.302), while a loading of 1
/// contracts there, and a loading of 2 at steps 1 and 0.5.
#[test]
fn reference_midpoint_refuses_only_a_step_that_does_not_contract_2627() {
    match once(2, 0.0, 2.0, 1e-6, 9).map(|out| out.log_risk_mass) {
        Err(EventHistoryError::ReferenceStep { interval, change, contraction, band }) => {
            assert_eq!(interval, 0, "the first step is the one that does not contract");
            assert!(contraction >= 1.0 && change > 2.0 * band, "ratio {contraction}, change {change}, band {band}");
        }
        other => panic!("a midpoint step that does not contract must be refused as one: {other:?}"),
    }
    for (intervals, loading) in [(2, 1.0), (6, 2.0), (12, 2.0)] {
        let out = once(intervals, 0.0, loading, 1e-6, 9)
            .unwrap_or_else(|error| panic!("{intervals} steps at loading {loading} contract: {error}"));
        assert!(out.log_normaliser.iter().chain(&out.log_risk_mass).all(|x| x.is_finite()));
    }
}

/// The midpoint iteration stops on the value, and the derivatives it carries have converged with
/// it (#2627): the tangent of every log normaliser against its central difference, at step 1 and
/// a loading of 2. The bar is `|D(h) − D(h/2)|`, three times the truncation error of `D(h/2)`,
/// plus the rounding of `D(h/2)`: two values, each resolved to the midpoint map's rounding band on
/// every interval, divided by `h`.
#[test]
fn reference_midpoint_derivative_channels_converge_with_the_value_2627() {
    let evolve = |baseline: OneSeed, loading: OneSeed| {
        once(6, baseline, loading, constant(1e-6), 9).expect("a loading of 2 contracts at step 1").log_normaliser
    };
    let at = |baseline: f64, loading: f64| evolve(constant(baseline), constant(loading));
    let h = 1e-3;
    for (name, along) in [("baseline", [1.0, 0.0]), ("loading", [0.0, 1.0])] {
        let jets = evolve(Rows::seed(0.0, [along[0]]), Rows::seed(2.0, [along[1]]));
        let central = |step: f64| -> Vec<f64> {
            let plus = at(step * along[0], 2.0 + step * along[1]);
            let minus = at(-step * along[0], 2.0 - step * along[1]);
            plus.iter().zip(&minus).map(|(p, m)| (p.base - m.base) / (2.0 * step)).collect()
        };
        let (coarse, fine) = (central(h), central(0.5 * h));
        let mut moves = false;
        for (n, jet) in jets.iter().enumerate() {
            let band = 4.0 * accumulation_growth(9 + 1) + UNIT_ROUNDOFF * (1.0 + jet.base.abs());
            let bar = (coarse[n] - fine[n]).abs() + 2.0 * (2.0 * 6.0 * band) / h;
            assert_near(format_args!("the slope of log normaliser {n} along the {name}"), jet.rows[0], fine[n], bar);
            moves |= jet.rows[0].abs() > bar;
        }
        assert!(moves, "no log normaliser moves along the {name} by more than its bar");
    }
}

fn exact(value: f64) -> Shift {
    Shift { value, band: 0.0 }
}

/// A reference grid is certified by the geometric tail of its fixed-coefficient refinement steps
/// (#2986): `d₁ + d₂/(1 − q)`, `q = d₂/d₁`, with each step at the edge of its rounding band. The
/// steps are dyadic, so every certificate is exact. Steps that do not contract have no tail, two
/// exact zeros are a grid the objective does not read, and a first step inside its band leaves
/// the ratio unresolved, which is refused.
#[test]
fn a_reference_grid_is_certified_by_the_geometric_tail_of_its_steps_2986() {
    let banded = |value: f64| Shift { value, band: 0.25 };
    for (first, second, certificate) in [
        // 1 + (1/2)/(1/2).
        (exact(1.0), exact(0.5), Some(2.0)),
        // (5/4 + 1/4) + (1/4 + 1/4)/(1 − (1/2)/(5/4 − 1/4)).
        (banded(1.25), banded(0.25), Some(2.5)),
        (exact(0.5), exact(0.5), None),
        (exact(0.0), exact(0.0), Some(0.0)),
    ] {
        assert_eq!(reference_tail(first, second).expect("a resolved pair"), certificate, "{first:?}, {second:?}");
    }
    for first in [Shift { value: 1e-3, band: 1e-3 }, exact(0.0)] {
        let refusal = reference_tail(first, exact(1e-4));
        assert!(matches!(refusal, Err(EventHistoryError::NumericalFailure { .. })), "{first:?}: {refusal:?}");
    }
}

/// The reference grid is chosen from fixed-coefficient steps, not by refitting rung by rung
/// (#2986): the coarsest grid whose own steps up to a finer one, plus that one's tail, are within
/// the tolerance. Every step is asked once, in order, and none past the one after the grid whose
/// tail certifies.
#[test]
fn the_reference_grid_is_the_coarsest_its_steps_certify_2986() {
    let tail = |first: f64, second: f64| {
        reference_tail(exact(first), exact(second)).expect("a resolved first step").expect("contracting steps")
    };
    let (small, large) = (1.0 / 64.0, 1.0 / 32.0);
    let cases: [(&[f64], usize, f64); 3] = [
        // Grid 3's first step alone is within the tolerance, but its steps contract too slowly
        // for their tail to be: `0.04 + 0.03/0.25 = 0.16`.
        (&[0.5, 0.04, 0.03, 0.001], 4, tail(0.03, 0.001)),
        // Grid 2's steps do not contract. It is charged its step and certified by grid 3's tail,
        // `1/64 + (1/128)/(1/2)`, not refitted there.
        (&[small, small, 1.0 / 128.0], 2, 3.0 / 64.0),
        // The charge `1/32` takes grid 2 past the tolerance.
        (&[large, large, 1.0 / 128.0], 3, tail(large, 1.0 / 128.0)),
    ];
    for (steps, grid, certificate) in cases {
        let mut asked = Vec::new();
        let (chosen, certified, read) = select_reference_grid(2, 0.05, |level| {
            asked.push(level);
            Ok(exact(*steps.get(level - 2).unwrap_or_else(|| panic!("{steps:?}: grid {level} was asked for"))))
        })
        .expect("a grid certifies within the steps");
        assert_eq!((chosen, certified), (grid, certificate), "{steps:?}");
        assert_eq!(asked, (2..2 + steps.len()).collect::<Vec<_>>(), "{steps:?}");
        assert_eq!(read.iter().map(|step| step.value).collect::<Vec<_>>(), steps);
    }
}

/// A refinement's coefficient move is `max_q |(V (g′ − g))_q| / sd_q` with its rounding band
/// `γ_{p+3} max_q Σ_r |V_qr| |g′_r − g_r| / sd_q`, on a posterior whose arithmetic is exact
/// (#2986). A gradient that is not finite is a typed failure, never a move a maximum skips, and
/// one of the wrong length is refused.
#[test]
fn a_refinement_shift_is_the_posterior_move_with_its_rounding_band_2986() {
    let shift = |refined: &[f64]| refinement_shift(&array![[4.0, 2.0], [2.0, 9.0]], &[2.0, 3.0], &[0.0, 0.0], refined);
    let moved = shift(&[0.5, -0.25]).expect("a finite move");
    // V δ = (3/2, −5/4): 3/4 and 5/12 posterior sd. Σ |V δ| / sd = (5/2)/2 and (13/4)/3.
    assert_eq!((moved.value, moved.band), (0.75, 1.25 * accumulation_growth(5)));
    let poisoned = shift(&[f64::NAN, -0.25]);
    assert!(matches!(poisoned, Err(EventHistoryError::NumericalFailure { .. })), "{poisoned:?}");
    let short = shift(&[0.5]);
    assert!(matches!(short, Err(EventHistoryError::Fit { .. })), "{short:?}");
}
