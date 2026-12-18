//! Repeated simulation that holds reported intervals to the probability they
//! claim. Too many hits fail as well as too few.

use gam::test_support::calibration::{CalibrationRng, audit_coverage};
pub(crate) use gam::test_support::calibration::COVERAGE_NOMINAL_LEVELS as LEVELS;
use gam::test_support::rng::Distributions;
use std::f64::consts::TAU;
use std::ops::Range;

/// An interval and the probability it claims to hold.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Interval {
    pub lower: f64,
    pub upper: f64,
    pub claim: f64,
}

/// `replicate` simulates, fits, and returns one value with the intervals that
/// should hold it, the same number each time. The hits of each interval must fit
/// its average claim. The output has the misses of each side: an interval that is too low can
/// still have the right number of hits.
pub(crate) fn assert_coverage(
    what: &str,
    seed: u64,
    replications: usize,
    mut replicate: impl FnMut(&mut CalibrationRng) -> (f64, Vec<Interval>),
) {
    let mut rng = CalibrationRng::new(seed);
    let mut totals = Vec::new();
    for _ in 0..replications {
        let (truth, intervals) = replicate(&mut rng);
        totals.resize(intervals.len(), ([0; 2], 0.0));
        for ((missed, claimed), interval) in totals.iter_mut().zip(intervals) {
            let Interval { lower, upper, claim } = interval;
            assert!(
                lower.is_finite() && upper.is_finite() && lower <= upper,
                "{what}: {interval:?}"
            );
            assert!((0.0..=1.0).contains(&claim), "{what}: {interval:?}");
            missed[0] += usize::from(truth < lower);
            missed[1] += usize::from(truth > upper);
            *claimed += claim;
        }
    }
    let failures: Vec<String> = totals
        .into_iter()
        .filter_map(|([below, above], claimed)| {
            let claim = claimed / replications as f64;
            eprintln!("{what}, {claim:.3}: of {replications} {below} below, {above} above");
            let hits = replications - below - above;
            if claim >= 1.0 {
                // Each interval held everything that can happen, so no miss is luck.
                return (hits < replications)
                    .then(|| format!("only {hits} of {replications} hits for a claim of one"));
            }
            let verdict = audit_coverage(hits, replications, claim);
            (!verdict.passed).then(|| verdict.describe())
        })
        .collect();
    assert!(failures.is_empty(), "{what}:\n{}", failures.join("\n"));
}

pub(crate) fn between(rng: &mut CalibrationRng, range: Range<f64>) -> f64 {
    range.start + (range.end - range.start) * rng.unit()
}

pub(crate) fn pick(rng: &mut CalibrationRng, n: usize) -> usize {
    (rng.unit() * n as f64) as usize % n
}

/// A row of a sorted grid away from the outer tenths, where a smooth is biased.
pub(crate) fn interior_row(rng: &mut CalibrationRng, n: usize) -> usize {
    n / 10 + pick(rng, n - 2 * (n / 10))
}

/// A random sine, slow enough on [0, 1] for a penalized smooth to follow.
pub(crate) fn wave(
    rng: &mut CalibrationRng,
    amplitude: Range<f64>,
    frequency: Range<f64>,
) -> impl Fn(f64) -> f64 + use<> {
    let amplitude = between(rng, amplitude);
    let frequency = between(rng, frequency);
    let phase = rng.unit();
    move |x| amplitude * (TAU * (frequency * x + phase)).sin()
}

/// A `wave` around a random center.
pub(crate) fn smooth(
    rng: &mut CalibrationRng,
    center: Range<f64>,
    amplitude: Range<f64>,
    frequency: Range<f64>,
) -> impl Fn(f64) -> f64 + use<> {
    let center = between(rng, center);
    let wave = wave(rng, amplitude, frequency);
    move |x| center + wave(x)
}
