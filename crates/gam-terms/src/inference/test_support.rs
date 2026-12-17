//! What the tests of p-values share.

use rand::RngExt;
use rand::rngs::StdRng;

pub(super) fn standard_normal(rng: &mut StdRng) -> f64 {
    let u1 = 1.0 - rng.random::<f64>();
    let u2 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// The p-values of a whole null law are uniform: they pass a Kolmogorov-Smirnov test at level
/// 0.001, and the size at 10, 5 and 1% is within three standard errors of the level on both
/// sides, so that a conservative test fails as an anti-conservative one does.
pub(super) fn assert_uniform(label: &str, mut p_values: Vec<f64>) {
    p_values.sort_by(f64::total_cmp);
    let n = p_values.len() as f64;
    let distance = p_values
        .iter()
        .enumerate()
        .map(|(i, p)| ((i + 1) as f64 / n - p).max(p - i as f64 / n))
        .fold(0.0, f64::max);
    let critical = (-0.5 * 0.0005_f64.ln() / n).sqrt();
    assert!(distance <= critical, "{label}: KS distance {distance} above {critical}");
    for level in [0.10, 0.05, 0.01] {
        let size = p_values.iter().filter(|&&p| p <= level).count() as f64 / n;
        let error = (level * (1.0 - level) / n).sqrt();
        assert!((size - level).abs() <= 3.0 * error, "{label}: size {size} at level {level}");
    }
}
