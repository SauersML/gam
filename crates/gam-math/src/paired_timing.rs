//! One way to measure whether A is faster than B, for every speed gate of the workspace.
//!
//! It is test code in a library because the tests of other crates measure with it. No artifact
//! links it; the example `paired_timing_report` keeps it reachable and shows what a host resolves.
//!
//! # What makes a ratio of two timings mean something
//!
//! * **The arms alternate within each repetition.** Load, clock frequency and warm caches drift. In
//!   two separate blocks that drift lands in the ratio, and taking each block's minimum removes
//!   spikes but keeps the offset. Two neighbouring timings share it, and it divides out.
//! * **Which arm goes first is random.** An advantage of position then cancels, and
//!   `first_position_bias` reports what is left of it.
//! * **The estimate is the median of the paired ratios**, and their spread is the resolution. A
//!   margin below it can't be asserted.
//! * **Each iteration takes the result of the one before.** `black_box` alone lets the optimizer
//!   hoist and vectorize across iterations.
//!
//! Two timings from different moments of a machine whose load moves can't be normalized afterwards.
//! Divided by the parallel speed the machine delivered at that moment, a serial solve passed a gate
//! for parallel ones, and with the best of five such samples a parallel one failed it. Arms that
//! need different machines, such as different numbers of threads, run alone instead
//! (`threads-required` in `.config/nextest.toml`).
//!
//! # What a gate asserts
//!
//! The median ratio, and nothing else. The share of repetitions A won is a sign test that needs no
//! resolution, so it is good evidence that a difference is real. It isn't a bar: on a busy machine
//! it falls while the median stays, and the same code gave .67, .87 and 1.00 in three runs. A bar
//! gets no margin of its own either, because a chosen tolerance lets through regressions that the
//! measurement resolves.
//!
//! # The size of an arm
//!
//! An iteration costs a closure call on each side, and two closures needn't be inlined alike. That
//! leaves a few nanoseconds of difference, enough to turn the verdict on an arm of 43 ns. So an arm
//! does a batch ([`batched`]) that is about a hundred times as long as a call. The summary prints
//! the time per iteration for this check.

use std::hint::black_box;
use std::time::Instant;

use crate::quantile::quantile_from_sorted;

/// Timings of two implementations of one computation, a neighbouring pair per repetition. A ratio is
/// B's time over A's, so above 1 A is faster.
#[derive(Clone, Debug)]
pub struct PairedTiming {
    /// Nanoseconds per iteration of A in each repetition.
    pub a_ns: Vec<f64>,
    pub b_ns: Vec<f64>,
    pub ratios: Vec<f64>,
    pub a_went_first: Vec<bool>,
}

impl PairedTiming {
    /// The estimate. One interrupted repetition moves a mean far, and a minimum keeps every offset.
    pub fn median_ratio(&self) -> f64 {
        median(&self.ratios)
    }

    /// The share of repetitions in which A was faster. A median of 1.06 is an effect where this is 1,
    /// and rests on a few draws where it is about a half.
    pub fn wins_fraction(&self) -> f64 {
        if self.ratios.is_empty() {
            return f64::NAN;
        }
        let wins = self
            .a_ns
            .iter()
            .zip(self.b_ns.iter())
            .filter(|(a, b)| a < b)
            .count();
        wins as f64 / self.a_ns.len() as f64
    }

    /// Half the span of the middle 90% of the ratios, relative to their median. A smaller margin is
    /// noise.
    pub fn ratio_resolution(&self) -> f64 {
        if self.ratios.len() < 2 {
            return f64::NAN;
        }
        let mut sorted = self.ratios.clone();
        sorted.sort_by(f64::total_cmp);
        let lo = quantile_from_sorted(&sorted, 0.05);
        let hi = quantile_from_sorted(&sorted, 0.95);
        let med = median(&self.ratios);
        if !med.is_finite() || med == 0.0 {
            return f64::NAN;
        }
        ((hi - lo) / 2.0 / med).abs()
    }

    /// The median ratio where A ran first, less the one where B did. Far from zero, the measurement is
    /// about the order. `NaN` if one order never occurred.
    pub(crate) fn first_position_bias(&self) -> f64 {
        let a_first: Vec<f64> = self
            .ratios
            .iter()
            .zip(self.a_went_first.iter())
            .filter(|(_, first)| **first)
            .map(|(r, _)| *r)
            .collect();
        let b_first: Vec<f64> = self
            .ratios
            .iter()
            .zip(self.a_went_first.iter())
            .filter(|(_, first)| !**first)
            .map(|(r, _)| *r)
            .collect();
        if a_first.is_empty() || b_first.is_empty() {
            return f64::NAN;
        }
        median(&a_first) - median(&b_first)
    }

    /// The verdict's number in one line with those that could overturn it.
    pub fn summary(&self, a_label: &str, b_label: &str) -> String {
        format!(
            "{a_label}={:.2} ns/iter {b_label}={:.2} ns/iter \
             median_ratio={:.6} wins={:.2} resolution={:.4} position_bias={:.4} reps={}",
            median(&self.a_ns),
            median(&self.b_ns),
            self.median_ratio(),
            self.wins_fraction(),
            self.ratio_resolution(),
            self.first_position_bias(),
            self.ratios.len(),
        )
    }
}

/// Time two implementations against each other.
///
/// An arm takes a tiny perturbation that comes from the results so far, and returns a value that
/// goes into them. Both must compute the same quantity, which a test of its own has to show. `seed`
/// fixes the sequence of orders.
///
/// # Panics
///
/// Without repetitions or iterations, and if the sum of an arm's results isn't finite: a body that
/// runs into NaN is often much faster, and its time says nothing.
pub fn paired_interleaved<A, B>(
    reps: usize,
    iterations: usize,
    seed: u64,
    mut arm_a: A,
    mut arm_b: B,
) -> PairedTiming
where
    A: FnMut(f64) -> f64,
    B: FnMut(f64) -> f64,
{
    assert!(reps > 0, "paired_interleaved needs at least one repetition");
    assert!(
        iterations > 0,
        "paired_interleaved needs at least one iteration per repetition"
    );

    let mut a_ns = Vec::with_capacity(reps);
    let mut b_ns = Vec::with_capacity(reps);
    let mut ratios = Vec::with_capacity(reps);
    let mut a_went_first = Vec::with_capacity(reps);
    let mut rng = SplitMix64::new(seed);

    for _ in 0..reps {
        let a_first = rng.next_bool();
        let (ta, tb) = if a_first {
            let ta = time_arm(iterations, &mut arm_a);
            let tb = time_arm(iterations, &mut arm_b);
            (ta, tb)
        } else {
            let tb = time_arm(iterations, &mut arm_b);
            let ta = time_arm(iterations, &mut arm_a);
            (ta, tb)
        };
        ratios.push(tb / ta);
        a_ns.push(ta);
        b_ns.push(tb);
        a_went_first.push(a_first);
    }

    PairedTiming {
        a_ns,
        b_ns,
        ratios,
        a_went_first,
    }
}

/// A named set of paired cells, each printed when it is measured and all asserted at the end.
///
/// ```text
/// // What the arms compute is compared in every build, before the gate opens.
/// if cfg!(debug_assertions) {
///     return;
/// }
/// let mut gate = SpeedGate::open("RIGID-BERNOULLI-VGH-932");
/// let timing = paired_interleaved(15, 300_000, seed, production_arm, hand_arm);
/// gate.faster("y=1", &timing, "production", "hand");
/// gate.finish();
/// ```
///
/// A gate opens only in a release build. The test profile optimizes too, but with sixteen codegen
/// units and without link-time optimization, and inlining across units can be the whole margin of a
/// row kernel. The test decides this, because library code must not depend on how it was built.
///
/// `scripts/speed_gates.py` finds the gates by their call of `SpeedGate::open` in a `#[test]`, runs
/// exactly those, and refuses a run in which one didn't execute. No workflow starts it on its own,
/// so a comment at each gate has the last times with their date and processor. A gate that is
/// dropped unfinished, or finished without a cell, has verified nothing and panics.
pub struct SpeedGate {
    token: &'static str,
    cells: usize,
    losses: Vec<String>,
    finished: bool,
}

impl SpeedGate {
    /// `token` starts every line the gate prints.
    #[must_use]
    pub fn open(token: &'static str) -> Self {
        Self {
            token,
            cells: 0,
            losses: Vec::new(),
            finished: false,
        }
    }

    fn record(&mut self, verdict: &str, cell: &str, timing: &PairedTiming, a: &str, b: &str) {
        self.cells += 1;
        eprintln!(
            "{} {cell} {} verdict={verdict}",
            self.token,
            timing.summary(a, b),
        );
        if verdict != "pass" {
            self.losses
                .push(format!("{cell}: {} ({verdict})", timing.summary(a, b)));
        }
    }

    /// A is strictly faster than B.
    pub fn faster(&mut self, cell: &str, timing: &PairedTiming, a: &str, b: &str) {
        let verdict = if timing.median_ratio() > 1.0 {
            "pass"
        } else {
            "FAIL: A must be faster than B"
        };
        self.record(verdict, cell, timing, a, b);
    }

    /// A isn't slower than B by more than the measurement resolves. This is for two arms that do the
    /// same work, where nothing says that A should win.
    pub fn not_slower(&mut self, cell: &str, timing: &PairedTiming, a: &str, b: &str) {
        let verdict = if timing.median_ratio() + timing.ratio_resolution() >= 1.0 {
            "pass"
        } else {
            "FAIL: A is slower than B beyond the measurement's resolution"
        };
        self.record(verdict, cell, timing, a, b);
    }

    /// Fail with every cell that broke its contract.
    pub fn finish(mut self) {
        self.finished = true;
        assert!(
            self.cells > 0,
            "{}: a speed gate finished with no measured cell verifies nothing",
            self.token
        );
        assert!(
            self.losses.is_empty(),
            "{}: {} of {} cell(s) failed their speed contract:\n{}",
            self.token,
            self.losses.len(),
            self.cells,
            self.losses.join("\n"),
        );
    }
}

impl Drop for SpeedGate {
    fn drop(&mut self) {
        // Otherwise the test would print `ok`. A second panic while one unwinds would abort.
        if !self.finished && !std::thread::panicking() {
            panic!(
                "{}: a speed gate was opened and dropped without `finish()`; it asserted nothing",
                self.token
            );
        }
    }
}

/// An arm of `rows` calls, so that the harness's own cost is small beside it.
///
/// The rows don't depend on each other, as in a loop over data, where the processor overlaps them.
/// Chained, they would measure the latency of one input's path through the arm: a pruned formula with
/// strictly less arithmetic then lost to the full one. Each row's perturbation is its own, so calls
/// can't be merged. Work that doesn't depend on it can still be hoisted out of an inlined arm, so a
/// timed arm is `#[inline(never)]` or takes its fixture through `black_box`.
pub fn batched<F: FnMut(f64) -> f64>(rows: usize, mut arm: F) -> impl FnMut(f64) -> f64 {
    assert!(rows > 0, "a batched arm needs at least one row");
    move |nudge| {
        let mut fold = 0.0_f64;
        for row in 0..rows {
            fold += arm(nudge + row as f64 * 1e-18);
        }
        fold
    }
}

/// Nanoseconds per iteration.
fn time_arm<F: FnMut(f64) -> f64>(iterations: usize, arm: &mut F) -> f64 {
    let mut checksum = 0.0_f64;
    let started = Instant::now();
    for _ in 0..iterations {
        checksum += arm(black_box(checksum * 1e-18));
    }
    let elapsed = started.elapsed().as_secs_f64();
    assert!(
        black_box(checksum).is_finite(),
        "timed arm accumulated a non-finite checksum, so the loop it timed is \
         not the computation being compared"
    );
    elapsed * 1e9 / iterations as f64
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    quantile_from_sorted(&sorted, 0.5)
}

/// A reproducible sequence of orders that neither allocates nor calls through a pointer.
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_bool(&mut self) -> bool {
        self.next_u64() & 1 == 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Equal arms have a ratio near 1 and win about half the time each.
    #[test]
    fn identical_arms_report_no_winner() {
        let work = |x: f64| {
            let mut acc = x;
            for i in 0..64 {
                acc = acc.mul_add(1.000_001, (i as f64) * 1e-9);
            }
            acc
        };
        let timing = paired_interleaved(21, 2_000, 0xA5A5_1234, work, work);
        let median = timing.median_ratio();
        assert!(
            (median - 1.0).abs() < 0.35,
            "identical arms should sit near ratio 1: {}",
            timing.summary("a", "b")
        );
        let wins = timing.wins_fraction();
        assert!(
            (0.15..=0.85).contains(&wins),
            "identical arms should win about half the repetitions: {}",
            timing.summary("a", "b")
        );
    }

    /// A real difference shows in every repetition.
    #[test]
    fn a_large_real_difference_is_detected_unanimously() {
        let fast = |x: f64| {
            let mut acc = x;
            for i in 0..16 {
                acc = acc.mul_add(1.000_001, (i as f64) * 1e-9);
            }
            acc
        };
        let slow = |x: f64| {
            let mut acc = x;
            for i in 0..256 {
                acc = acc.mul_add(1.000_001, (i as f64) * 1e-9);
            }
            acc
        };
        let timing = paired_interleaved(15, 2_000, 0x5EED, fast, slow);
        assert!(
            timing.median_ratio() > 2.0,
            "a 16x work difference must show as a large ratio: {}",
            timing.summary("fast", "slow")
        );
        assert_eq!(
            timing.wins_fraction(),
            1.0,
            "a large real difference must win EVERY repetition: {}",
            timing.summary("fast", "slow")
        );
    }

    /// With one order only, the bias would be `NaN` and the order unseen.
    #[test]
    fn both_orders_occur_and_position_bias_is_reportable() {
        let work = |x: f64| x.mul_add(1.000_001, 1e-9);
        let timing = paired_interleaved(20, 500, 7, work, work);
        let a_first = timing.a_went_first.iter().filter(|f| **f).count();
        assert!(
            a_first > 0 && a_first < timing.a_went_first.len(),
            "both arm orders must occur across repetitions, got {a_first} of {}",
            timing.a_went_first.len()
        );
        assert!(
            timing.first_position_bias().is_finite(),
            "position bias must be reportable once both orders occur"
        );
    }

    /// Without a resolution a gate can't know that it asserts noise.
    #[test]
    fn resolution_is_reported_and_positive() {
        let work = |x: f64| x.mul_add(1.000_001, 1e-9);
        let timing = paired_interleaved(15, 500, 99, work, work);
        let resolution = timing.ratio_resolution();
        assert!(
            resolution.is_finite() && resolution > 0.0,
            "resolution must be a usable number: {}",
            timing.summary("a", "b")
        );
    }

    /// A ratio of 1.03 printed without its resolution of .06 reads as established.
    #[test]
    fn summary_carries_the_overturning_numbers() {
        let work = |x: f64| x.mul_add(1.000_001, 1e-9);
        let timing = paired_interleaved(9, 500, 3, work, work);
        let line = timing.summary("production", "hand");
        for field in [
            "production=",
            "hand=",
            "median_ratio=",
            "wins=",
            "resolution=",
            "position_bias=",
            "reps=",
        ] {
            assert!(line.contains(field), "summary is missing {field}: {line}");
        }
    }

    /// A timing whose every repetition reads `ratio`, so its median is `ratio` and
    /// its resolution is zero.
    fn constant_timing(ratio: f64, reps: usize) -> PairedTiming {
        PairedTiming {
            a_ns: vec![1.0; reps],
            b_ns: vec![ratio; reps],
            ratios: vec![ratio; reps],
            a_went_first: (0..reps).map(|rep| rep % 2 == 0).collect(),
        }
    }

    /// A gate for the tests of the grading rule. They time nothing, and opening it
    /// here keeps them out of the gates `scripts/speed_gates.py` finds.
    fn ungated(token: &'static str) -> SpeedGate {
        SpeedGate::open(token)
    }

    /// A cell that is slower by less than its resolution passes `not_slower`, and
    /// one that is slower beyond it fails.
    #[test]
    fn not_slower_grades_against_the_resolution_932() {
        let mut gate = ungated("NOT-SLOWER-CONTROL");
        gate.not_slower("equal", &constant_timing(1.0, 15), "a", "b");
        assert!(gate.losses.is_empty(), "{:?}", gate.losses);
        gate.not_slower("slower", &constant_timing(0.996, 15), "a", "b");
        assert_eq!(gate.losses.len(), 1, "{:?}", gate.losses);
        gate.finished = true;
    }

    #[test]
    #[should_panic(expected = "at least one repetition")]
    fn zero_repetitions_is_refused_not_silently_empty() {
        let work = |x: f64| x;
        paired_interleaved(0, 10, 1, work, work);
    }
}
