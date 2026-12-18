//! Seeded synthetic data for tests: a population-structured binomial panel.
//!
//! Every draw goes through [`SplitMixNormalRng`], which is seeded SplitMix64
//! ([`gam_linalg::utils::splitmix64`]), so the panel is reproducible from its seed alone.

use gam_linalg::utils::splitmix64;
use ndarray::{Array1, Array2};

/// Logistic link, used by every Bernoulli response below.
pub fn sigmoid(value: f64) -> f64 {
    1.0 / (1.0 + (-value).exp())
}

/// Deterministic fixture RNG built on the canonical SplitMix64 stream.
pub struct SplitMixNormalRng {
    state: u64,
    spare_normal: Option<f64>,
}

impl SplitMixNormalRng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare_normal: None,
        }
    }

    /// A uniform draw on the open interval `(0, 1)`.
    pub fn uniform_open01(&mut self) -> f64 {
        let bits = splitmix64(&mut self.state) >> 11;
        (bits as f64 + 0.5) / ((1_u64 << 53) as f64)
    }

    pub fn uniform_range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uniform_open01()
    }

    /// A standard-normal draw via the Box-Muller transform.
    pub fn standard_normal(&mut self) -> f64 {
        if let Some(value) = self.spare_normal.take() {
            return value;
        }
        let radius = (-2.0 * self.uniform_open01().ln()).sqrt();
        let angle = std::f64::consts::TAU * self.uniform_open01();
        let first = radius * angle.cos();
        self.spare_normal = Some(radius * angle.sin());
        first
    }

    pub fn normal(&mut self, mean: f64, sd: f64) -> f64 {
        mean + sd * self.standard_normal()
    }

    pub fn bernoulli(&mut self, p: f64) -> bool {
        self.uniform_open01() < p
    }
}

/// A latitude/longitude disease surface observed through 16 noisy principal
/// components, with heteroscedastic noise increasing toward the south.
pub fn geo_disease_columns(n: usize, seed: u64) -> (Array2<f64>, Array1<f64>) {
    let n = n.max(500);
    let mut rng = SplitMixNormalRng::new(seed);
    let mut x = Array2::<f64>::zeros((n, 16));
    let mut y = Array1::<f64>::zeros(n);
    for i in 0..n {
        let lat = rng.uniform_range(-1.0, 1.0);
        let lon = rng.uniform_range(-1.0, 1.0);
        let equator = 1.0 - lat.abs();
        let geo_signal = -1.0
            + 2.20 * equator
            + 0.55 * (std::f64::consts::PI * lon).sin()
            + 0.35 * (2.25 * std::f64::consts::PI * lon).cos()
            + 0.30 * (2.0 * std::f64::consts::PI * equator * lon).sin();
        let southness = (-lat).clamp(0.0, 1.0);
        let eta = geo_signal + rng.normal(0.0, 0.20 + 0.85 * southness.powf(1.35));
        y[i] = if rng.bernoulli(sigmoid(eta)) { 1.0 } else { 0.0 };
        for j in 0..16 {
            let jf = j as f64;
            let a = 0.95 - 0.045 * jf;
            let b = 0.25 + 0.035 * jf;
            let c = if j % 2 == 0 { 1.0 } else { -1.0 } * (0.10 + 0.01 * jf);
            let noise_sd = 0.15 + 0.015 * jf;
            x[[i, j]] = a * lat + b * lon + c * lat * lon + rng.normal(0.0, noise_sd);
        }
    }
    (x, y)
}

/// `values` less their mean, over their standard deviation.
pub fn standardized(values: &Array1<f64>) -> Array1<f64> {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let variance = values.iter().map(|&value| (value - mean) * (value - mean)).sum::<f64>() / n;
    let sd = variance.sqrt();
    values.mapv(|value| (value - mean) / sd)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_seed_reproduces_the_same_panel() {
        let (x1, y1) = geo_disease_columns(64, 7);
        let (x2, y2) = geo_disease_columns(64, 7);
        assert_eq!(x1, x2);
        assert_eq!(y1, y2);
        let (x3, _) = geo_disease_columns(64, 8);
        assert_ne!(x1, x3, "a different seed must give a different panel");
    }
}
