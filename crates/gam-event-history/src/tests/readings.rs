//! Measured marks: laboratory values read at chosen times off the latent state (gam#2961).

use super::derivatives::TwoMarks;
use super::*;
use crate::cohort::Reading;
use crate::covariance::{SubjectResiduals, covariance_score, direction_information};
use crate::marginal::{forward_filter, spells};

/// Two measured marks read at irregular times through two atoms, with no events, and
/// `[η⁰ of mark 0 | η⁰ of mark 1 | a | ν | ln σ]`.
fn reading_chain(log_noise: f64) -> (SubjectNodes, [f64; 18]) {
    let mut nodes = subject(2, &[0.0, 0.3, 0.35, 1.2, 2.0], &[0.0; 5], &[0.0; 10]);
    nodes.readings = vec![vec![(0, 0.6), (1, -0.3)], vec![(0, 0.9)], vec![(1, -0.2)], vec![], vec![(1, 0.5), (1, 0.55)]];
    let theta = [
        0.1, 0.2, 0.1, 0.0, -0.1, -0.1, 0.0, 0.1, 0.0, 0.2, 0.8, 0.3, -0.4, 0.7, 0.7, 2.5, log_noise, log_noise + 0.3,
    ];
    (nodes, theta)
}

/// The log density of [`reading_chain`]'s readings: they are jointly Gaussian, with covariance
/// `Σ_k a_dk a_ek e^{−ν_k |s − t|}` and the noise on the diagonal.
fn reading_chain_density(nodes: &SubjectNodes, theta: &[f64; 18]) -> f64 {
    let (a, rates, log_noise) = (&theta[10..14], &theta[14..16], &theta[16..]);
    let read: Vec<(usize, usize, f64)> =
        (0..nodes.len()).flat_map(|n| nodes.readings[n].iter().map(move |&(d, value)| (n, d, value))).collect();
    let mut factor = Array2::<f64>::zeros((read.len(), read.len()));
    let mut whitened = vec![0.0; read.len()];
    let mut density = 0.0;
    for (i, &(n, d, value)) in read.iter().enumerate() {
        for (j, &(l, e, _)) in read[..=i].iter().enumerate() {
            let lag = nodes.times[n] - nodes.times[l];
            let shared: f64 = (0..2).map(|k| a[2 * d + k] * a[2 * e + k] * (-rates[k] * lag).exp()).sum();
            let explained: f64 = (0..j).map(|k| factor[[i, k]] * factor[[j, k]]).sum();
            factor[[i, j]] = if i == j {
                (shared + (2.0 * log_noise[d]).exp() - explained).sqrt()
            } else {
                (shared - explained) / factor[[j, j]]
            };
        }
        let carried: f64 = (0..i).map(|k| factor[[i, k]] * whitened[k]).sum();
        whitened[i] = (value - theta[5 * d + n] - carried) / factor[[i, i]];
        density -= factor[[i, i]].ln() + 0.5 * whitened[i] * whitened[i] + 0.5 * (2.0 * PI).ln();
    }
    density
}

/// Readings alone leave every density Gaussian, and the grids follow it exactly: the smallest
/// rule gives the exact likelihood, for a noise far wider than the latent state's spread and for
/// one ten thousand times narrower.
#[test]
fn readings_alone_give_the_exact_gaussian_likelihood_at_any_order_2961() {
    for log_noise in [1.0, -0.7, -9.0] {
        let (nodes, theta) = reading_chain(log_noise);
        let exact = reading_chain_density(&nodes, &theta);
        for order in [3, 9] {
            let gh = GaussHermite::new(order).expect("rule");
            let value = TwoMarks { nodes: &nodes, atoms: 2, measured: &[0, 1], gh }.at(&theta, loglik);
            // A residual divided by σ carries its rounding `ε/σ`, squared with it.
            assert!(apart(value, exact) < 1e-9, "ln σ {log_noise}, order {order}: {value} against {exact}");
        }
    }
}

/// The slopes against differences of the exact Gaussian likelihood in every predictor, loading,
/// rate and noise scale, and the derivative pass's Hessian in all but the rates.
#[test]
fn reading_derivatives_match_the_exact_gaussian_likelihood_2961() {
    let (nodes, theta) = reading_chain(-0.7);
    let gh = GaussHermite::new(21).expect("rule");
    let subject = TwoMarks { nodes: &nodes, atoms: 2, measured: &[0, 1], gh };
    let (slopes, hessian, curved) = (subject.slopes::<18>(&theta).rows, subject.derivatives(&theta).hessian, subject.curved(18));
    let at = |steps: &[(usize, f64)]| {
        let mut moved = theta;
        for &(i, step) in steps {
            moved[i] += step;
        }
        reading_chain_density(&nodes, &moved)
    };
    let (h, g) = (1e-5, 1e-3);
    for (i, slope) in slopes.into_iter().enumerate() {
        let exact = (at(&[(i, h)]) - at(&[(i, -h)])) / (2.0 * h);
        assert!(apart(slope, exact) < 1e-6, "slope {i}: {slope} against {exact}");
    }
    for (row, &i) in curved.iter().enumerate() {
        for (column, &j) in curved[..=row].iter().enumerate() {
            let exact = (at(&[(i, g), (j, g)]) - at(&[(i, g), (j, -g)]) - at(&[(i, -g), (j, g)]) + at(&[(i, -g), (j, -g)]))
                / (4.0 * g * g);
            let value = hessian[row * curved.len() + column];
            assert!(apart(value, exact) < 1e-4, "Hessian {i}, {j}: {value} against {exact}");
        }
    }
}

/// One counting and one measured mark on one atom, with a precise reading in the middle: the
/// value against the integral over the states, the derivatives against differences of the value.
#[test]
fn readings_beside_events_match_the_dense_integral_2961() {
    let mut nodes = subject(2, &[0.0, 0.5, 0.9], &[0.6, 0.0, 0.8], &[1.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
    nodes.exposures.column_mut(1).fill(0.0);
    nodes.readings[1] = vec![(1, 1.3)];
    let theta = [-0.2, 0.0, 0.3, 0.1, 0.2, 0.0, 0.9, 0.8, 1.1, 0.06_f64.ln()];
    let gh = GaussHermite::new(31).expect("rule");
    let subject = TwoMarks { nodes: &nodes, atoms: 1, measured: &[1], gh };
    let exact = subject.at(&theta, |inputs| dense_loglik(inputs, 1401));
    assert_near("the log-likelihood", subject.at(&theta, loglik), exact, 1e-6);
    assert_eq!(subject.mismatches::<10>(&theta, 1e-5), Vec::<String>::new());
}

/// A reading conditions the survival after it and adds nothing to it. Under a static factor
/// every spell is a ratio of one-dimensional integrals.
#[test]
fn a_reading_moves_the_survival_after_it_and_adds_no_factor_2961() {
    let mut nodes = subject(2, &[0.5, 1.0, 1.5, 2.0], &[0.7, 0.0, 0.9, 0.0], &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    nodes.exposures.column_mut(1).fill(0.0);
    nodes.readings[1] = vec![(1, 1.4)];
    let (base, a, b, noise) = (-0.4, 0.8, 0.9, 0.3_f64);
    let gh = GaussHermite::new(33).expect("rule");
    let (eta0, loadings) = ([base, 0.0].repeat(4), [a, b]);
    let inputs = SubjectInputs { log_noise: &[(1, noise.ln())], ..inputs_of(&nodes, &eta0, &loadings, &[0.0], &gh) };
    let spells = spells(&inputs, &[true, true]).expect("spells");
    assert_eq!(spells.len(), 1);
    let rate = |z: f64| (base - 0.5 * a * a + a * z).exp();
    let read = |z: f64| gaussian(1.4, b * z, noise * noise);
    let over = |f: &dyn Fn(f64) -> f64| integral(10.0, 0.01, |z| gaussian(z, 0.0, 1.0) * f(z));
    let before = over(&|z| (-0.7 * rate(z)).exp());
    let at_reading = over(&|z| (-0.7 * rate(z)).exp() * read(z));
    let after = over(&|z| (-1.6 * rate(z)).exp() * read(z));
    assert_near("the log survival", spells[0].log_survival, (before * after / at_reading).ln(), 1e-7);
    let hazard = over(&|z| (-1.6 * rate(z)).exp() * read(z) * rate(z)) / after;
    let intensity = spells[0].intensities.as_ref().expect("an event closes the spell")[0];
    assert_near("the intensity", intensity, hazard, 1e-6 * hazard);
}

/// Two marks read at one time covary through the fitted factor, which is no evidence for
/// another. The readings `√2 L e_i`, with `L Lᵀ` the predictive covariance `S`, have covariance
/// `S` over the two subjects, so the covariance score is zero in every entry.
#[test]
fn marks_read_together_leave_no_covariance_score_2961() {
    let (loadings, noise) = ([0.8, -0.5], [0.6_f64, 0.9]);
    let s: [[f64; 2]; 2] = [[0.64 + 0.36, -0.4], [-0.4, 0.25 + 0.81]];
    let first = s[0][0].sqrt();
    let factor = [[first, s[1][0] / first], [0.0, (s[1][1] - s[1][0] * s[1][0] / s[0][0]).sqrt()]];
    let gh = GaussHermite::new(9).expect("rule");
    let subjects = factor.map(|column| {
        let mut nodes = subject(2, &[0.0], &[0.0], &[0.0, 0.0]);
        nodes.readings[0] = (0..2).map(|d| (d, SQRT_2 * column[d])).collect();
        let log_noise = [(0, noise[0].ln()), (1, noise[1].ln())];
        let inputs = SubjectInputs { log_noise: &log_noise, ..inputs_of(&nodes, &[0.0, 0.0], &loadings, &[0.7], &gh) };
        let mut read = None;
        forward_filter(&inputs, &[true, true], true, &mut |node| read = Some(node.reading_scores())).expect("filter");
        let (own, pairs) = read.expect("one node");
        SubjectResiduals {
            times: vec![0.0],
            known: 0,
            scores: own.iter().map(|&(_, score, _)| score).collect(),
            curvatures: own.iter().map(|&(_, _, variance)| variance).collect(),
            fourth_cumulants: vec![0.0; 2],
            pairs: pairs.iter().map(|&(d, e, covariance)| (0, d, e, covariance)).collect(),
        }
    });
    let determinant = s[0][0] * s[1][1] - s[0][1] * s[1][0];
    let information = [[s[1][1] / determinant, -s[0][1] / determinant], [-s[1][0] / determinant, s[0][0] / determinant]];
    let [score, ..] = covariance_score(&subjects, 2, 0.0, 1.0);
    assert!(score.iter().all(|entry| entry.abs() < 1e-12), "{score:?}, where a pair adds {}", information[0][1]);
    let form = |v: &[f64; 2], w: &[f64; 2]| -> f64 {
        (0..2).map(|d| (0..2).map(|e| v[d] * information[d][e] * w[e]).sum::<f64>()).sum()
    };
    let (v, v_slope) = ([0.6, 0.8], [-0.8, 0.6]);
    let (value, slope) = direction_information(&subjects, 2, 1.0, &v, Some(&v_slope));
    assert_near("the information along a direction", value, 2.0 * form(&v, &v).powi(2), 1e-12);
    assert_near("its slope", slope, 8.0 * form(&v, &v) * form(&v, &v_slope), 1e-12);
}

/// People whose first diagnosis and laboratory value share an Ornstein-Uhlenbeck state `z`:
/// `value = 120 + 15 (0.8 z + 0.5 ε)` twice a year for three years.
fn measured_cohort(people: usize, seed: u64) -> EventHistoryCohort {
    let mut rng = Rng(seed);
    let step = 0.02;
    let phi = (-0.4_f64 * step).exp();
    let subjects = (0..people)
        .map(|s| {
            let mut z = rng.normal();
            let mut history = person(s, 0, 3.0, Vec::new());
            for i in 0..150 {
                let time = step * f64::from(i);
                if i % 25 == 0 {
                    let value = 120.0 + 15.0 * (0.8 * z + 0.5 * rng.normal());
                    history.readings.push(Reading { time, mark: 1, value });
                }
                let hazard = (-1.6 + 1.1 * z).exp();
                if history.events.is_empty() && rng.uniform() < 1.0 - (-hazard * step).exp() {
                    history.events.push(Event { time: time + 0.5 * step, mark: 0 });
                }
                z = phi * z + (1.0 - phi * phi).sqrt() * rng.normal();
            }
            history
        })
        .collect();
    cohort_of(&[MarkKind::Once, MarkKind::Measured], Array2::zeros((1, 0)), subjects)
}

/// A laboratory value and a diagnosis that share a latent state: the fit finds the noise of the
/// assay and the shared state, a high value raises the forecast risk, a reading after the cutoff
/// changes nothing, and the reloaded model forecasts the same.
#[test]
fn a_measured_mark_moves_the_risk_it_shares_a_state_with_2961() {
    let fitted = Fitted::from_formulas(measured_cohort(60, 5), &["1"], None);
    let noise = fitted.fit.measurement_noise();
    assert_eq!(noise.len(), 1);
    assert_near("the assay's noise", noise[0].1, 7.5, 2.0);
    let shared = fitted.fit.covariance[[0, 1]];
    assert!(fitted.fit.rank() >= 1 && shared > 0.0, "rank {}, shared covariance {shared}", fitted.fit.rank());
    let predictor = fitted.predictor();
    let baseline = predictor.baseline_rates(array![[1.0]].view(), 0).expect("baseline");
    assert_near("the mean value", baseline[[0, 1]], 120.0, 6.0);
    let kinds = &fitted.cohort.mark_kinds;
    let history = |exit: f64, values: &[(f64, f64)]| {
        let mut history = person(1000, 0, exit, Vec::new());
        for &(time, value) in values {
            history.record(kinds, time, 1, Some(value)).expect("a reading");
        }
        history
    };
    let risk = |predictor: &EventHistoryPredictor, history: &SubjectHistory| {
        let forecast = fitted.forecast(predictor, history, &[2.0]);
        assert_eq!(forecast.expected_counts[[0, 1]], 0.0, "a measured mark never fires");
        forecast.expected_counts[[0, 0]]
    };
    let unread = risk(&predictor, &history(1.0, &[]));
    let low = risk(&predictor, &history(1.0, &[(0.4, 100.0), (0.9, 102.0)]));
    let high_values = history(1.0, &[(0.4, 140.0), (0.9, 143.0)]);
    let high = risk(&predictor, &high_values);
    assert!(low < 0.8 * unread && high > 1.2 * unread, "low {low}, unread {unread}, high {high}");
    let longer = history(1.5, &[(0.4, 140.0), (0.9, 143.0), (1.4, 90.0)]);
    assert_eq!(risk(&predictor, &longer.prefix(1.0, kinds).expect("prefix")), high);
    let text = predictor.saved_text().expect("saved");
    let reloaded = EventHistoryPredictor::from_saved_bytes(text.as_bytes()).expect("reloaded");
    assert_eq!(risk(&reloaded, &high_values), high);
}

/// What a measured mark's rows may be, and where they land.
#[test]
fn readings_are_checked_and_become_nodes_of_their_own_2961() {
    let mut cohort = measured_cohort(2, 1);
    let kinds = cohort.mark_kinds.clone();
    let history = &mut cohort.subjects[0];
    assert!(history.record(&kinds, 1.0, 1, None).is_err(), "a reading needs its value");
    assert!(history.record(&kinds, 1.0, 0, Some(2.0)).is_err(), "an event has none");
    let nodes = expand_nodes(&cohort, 3, 0).expect("nodes");
    let (unit, first) = (&nodes.units[0], &nodes.subjects[0]);
    let read: Vec<usize> = (0..first.len()).filter(|&n| first.only_reads(n)).collect();
    assert_eq!(read.len(), cohort.subjects[0].readings.len());
    for (n, given) in read.into_iter().zip(&cohort.subjects[0].readings) {
        assert_eq!(first.times[n], given.time);
        assert_near("a reading", unit.centre + unit.scale * first.readings[n][0].1, given.value, 1e-9 * given.value.abs());
    }
    assert!(first.exposures.column(1).iter().all(|&w| w == 0.0), "a measured mark has no compensator");
    for (time, mark) in [(3.5, 1), (-0.1, 1), (1.0, 0)] {
        let mut wrong = cohort.clone();
        wrong.subjects[0].readings.push(Reading { time, mark, value: 1.0 });
        assert!(wrong.validate().is_err(), "a reading of mark {mark} at {time} is accepted");
    }
    cohort.subjects[0].events = vec![Event { time: 1.0, mark: 1 }];
    assert!(cohort.validate().is_err(), "an event of a measured mark is accepted");
}
