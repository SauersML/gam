//! The screen in front of the closed form (#2926): a normal score fails it at most at the design
//! rate however many rows there are, and what is not normal fails it once the rows show that.

use super::super::test_support::count_band;
use super::*;
use gam_test_support::rng::TestRng;

/// The screen of normal draws through `plant`.
fn screen(rows: usize, seed: u64, plant: fn(f64) -> f64) -> LatentNormalAdequacy {
    let mut rng = TestRng::new(seed);
    let z = Array1::from_shape_simple_fn(rows, || plant(rng.normal()));
    latent_z_normal_adequacy(&z, &Array1::ones(rows)).expect("a screen")
}

#[test]
fn a_normal_score_fails_the_screen_at_most_at_the_design_rate_2926() {
    const TRIALS: u32 = 40;
    let most = *count_band(TRIALS, AUTO_Z_NORMAL_SCREEN_ALPHA).end();
    for rows in [2_000, 100_000] {
        let passes = |trial| screen(rows, 0x2926_5C4E_0000 + u64::from(trial), |x| x).passes();
        let failed = (0..TRIALS).filter(|&trial| !passes(trial)).count() as u32;
        assert!(failed <= most, "{failed} of {TRIALS} with {rows} rows, more than {most}");
    }
}

/// No bound is a constant: those of the moments and of the distance shrink as `1/√n`, and the
/// largest score grows. At these levels Kolmogorov's survival function is its first term, so the
/// bound of the distance is `√(ln(16/α)/2)` over Stephens' `√n + 0.12 + 0.11/√n`.
#[test]
fn the_bounds_of_the_screen_follow_the_number_of_rows_2926() {
    let [small, large] = [2_000.0, 100_000.0].map(|n| normal_screen_bounds(n).expect("bounds"));
    for (small, large) in
        [(small.mean, large.mean), (small.skew, large.skew), (small.ks, large.ks)]
    {
        let ratio = small / large / 50.0_f64.sqrt();
        assert!((ratio - 1.0).abs() < 0.02, "{small:e} at 2000 rows, {large:e} at 100 000");
    }
    assert!(large.max_abs > small.max_abs);
    let level = ((16.0 / AUTO_Z_NORMAL_SCREEN_ALPHA).ln() / 2.0).sqrt();
    for (n, bounds) in [(2_000.0_f64, small), (100_000.0, large)] {
        let ratio = bounds.ks * (n.sqrt() + 0.12 + 0.11 / n.sqrt()) / level;
        assert!((ratio - 1.0).abs() < 1e-6, "{ratio} with {n} rows");
    }
}

/// Two departures that are small in every measure and that 100 000 rows show: lighter tails beyond
/// 1.8 deviations, and a wave in the bulk, which only the distance sees.
#[test]
fn a_small_departure_fails_the_screen_of_many_rows_2926() {
    let tails = screen(100_000, 0x2926_5C4E_2000, |x| {
        if x.abs() > 1.8 { x.signum() * (1.8 + 0.5 * (x.abs() - 1.8)) } else { x }
    });
    assert!(tails.ks < 0.02 && !tails.passes(), "{}", tails.ledger());
    let bulk = screen(100_000, 0x2926_5C4E_3000, |x| x + 0.03 * (2.0 * x).sin());
    let small = bulk.ks < 0.025 && bulk.skew.abs() < 0.1 && bulk.excess_kurtosis.abs() < 0.25;
    assert!(small && bulk.ks > bulk.ks_tol && !bulk.passes(), "{}", bulk.ledger());
}
