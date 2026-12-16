//! Report one paired speed measurement the way every #932 gate reports it.
//!
//! Races `normal_cdf` against a second outlined copy of itself with
//! `paired_timing`: interleaved per repetition, order randomised, ratios kept
//! per repetition, and the summary line carrying `median_ratio`, `wins`,
//! `resolution` and `position_bias`. The two arms do the same work, so what the
//! line shows is the resolution of the host. Read it before any gate's verdict
//! from that host:
//!
//! ```text
//! cargo run --release -p gam-math --example paired_timing_report
//! ```
//!
//! This example is also the harness's reachability root: `paired_timing` is
//! linked by no shipped artifact (tests measure with it), and a kept example
//! is what a dead-code sweep keyed on artifact symbol tables honours.

use gam_math::paired_timing::{SpeedGate, batched, paired_interleaved};
use gam_math::probability::normal_cdf;

#[inline(never)]
fn first(x: f64) -> f64 {
    normal_cdf(x)
}

#[inline(never)]
fn second(x: f64) -> f64 {
    normal_cdf(x)
}

fn main() {
    let timing = paired_interleaved(
        15,
        2_000,
        0x9320_AB,
        batched(64, |nudge| first(0.7 + nudge)),
        batched(64, |nudge| second(0.7 + nudge)),
    );
    eprintln!("{}", timing.summary("first", "second"));
    let mut gate = SpeedGate::open("PAIRED-TIMING-REPORT");
    gate.not_slower("normal_cdf", &timing, "first", "second");
    gate.finish();
}
