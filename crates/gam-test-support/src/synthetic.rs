//! Seeded synthetic data for tests and examples: two population-structured binomial panels.
//!
//! Every draw goes through [`SplitMixNormalRng`], which is seeded SplitMix64
//! ([`gam_linalg::utils::splitmix64`]), so a panel is reproducible from its seed alone.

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

/// Center and scale in place. A degenerate or non-finite spread leaves the
/// scale at 1 rather than dividing by (nearly) zero.
fn standardize_vector(values: &mut [f64]) {
    if values.is_empty() {
        return;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let sd = (values
        .iter()
        .map(|value| {
            let d = *value - mean;
            d * d
        })
        .sum::<f64>()
        / values.len() as f64)
        .sqrt();
    let denom = if sd.is_finite() && sd >= 1.0e-12 {
        sd
    } else {
        1.0
    };
    for value in values {
        *value = (*value - mean) / denom;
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

/// A ten-cluster population mixture in PC space where the first five clusters
/// carry a much higher event rate. Columns are standardized on the way out.
pub fn papuan_oce_columns(n: usize, seed: u64, n_pcs: usize) -> (Array2<f64>, Array1<f64>) {
    let n = n.max(1200);
    let n_pcs = n_pcs.max(3);
    let mut rng = SplitMixNormalRng::new(seed);
    let centers = [
        [2.7, -0.8, 1.7, 0.7],
        [3.0, -0.6, 1.5, 0.8],
        [2.9, -0.3, 1.9, 0.4],
        [3.1, -0.5, 1.6, 0.8],
        [2.5, -1.0, 1.8, 0.5],
        [0.4, 2.0, -0.1, 0.2],
        [0.7, 1.8, -0.2, 0.1],
        [-2.1, 0.4, 0.1, -0.2],
        [-1.9, -2.2, 0.5, 0.0],
        [-0.3, -0.9, -1.6, 0.4],
    ];
    let probs = [0.12, 0.08, 0.06, 0.06, 0.08, 0.17, 0.10, 0.14, 0.11, 0.08];
    let mut x = Array2::<f64>::zeros((n, n_pcs));
    let mut y = Array1::<f64>::zeros(n);
    for i in 0..n {
        let draw = rng.uniform_open01();
        let mut cum = 0.0;
        let mut group = 0usize;
        for (idx, prob) in probs.iter().enumerate() {
            cum += prob;
            if draw <= cum {
                group = idx;
                break;
            }
        }
        let mut z = [0.0; 4];
        for d in 0..4 {
            z[d] = centers[group][d] + rng.normal(0.0, 0.55);
        }
        for j in 0..n_pcs {
            let d = j % 4;
            let mix = z[d] + 0.35 * z[(d + 1) % 4] - 0.18 * z[(d + 2) % 4];
            x[[i, j]] = mix + rng.normal(0.0, 0.20 + 0.02 * j as f64);
        }
        let high_risk = group <= 4;
        y[i] = if rng.bernoulli(if high_risk { 0.40 } else { 0.02 }) {
            1.0
        } else {
            0.0
        };
    }
    for j in 0..n_pcs {
        let mut col: Vec<f64> = (0..n).map(|i| x[[i, j]]).collect();
        standardize_vector(&mut col);
        for i in 0..n {
            x[[i, j]] = col[i];
        }
    }
    (x, y)
}

/// The fit-weighted latent-z policy the marginal-slope fixtures fit under:
/// warn-only adequacy checks, the latent score normalized by its own
/// fit-weighted mean and sd, and 8x mean/sd tolerance multipliers.
pub fn exploratory_fit_weighted_latent_z_policy() -> gam_models::bms::LatentZPolicy {
    use gam_models::bms::{
        LatentMeasureSpec, LatentZCheckMode, LatentZNormalizationMode, LatentZPolicy,
    };
    LatentZPolicy {
        check_mode: LatentZCheckMode::WarnOnly,
        normalization: LatentZNormalizationMode::FitWeighted,
        latent_measure: LatentMeasureSpec::auto_default(),
        mean_tol_multiplier: 8.0,
        sd_tol_multiplier: 8.0,
        max_abs_skew: 4.0,
        max_abs_excess_kurtosis: 20.0,
    }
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

    #[test]
    fn papuan_columns_are_standardized() {
        let (x, _) = papuan_oce_columns(1200, 3, 4);
        for col in x.columns() {
            let mean = col.iter().sum::<f64>() / col.len() as f64;
            assert!(mean.abs() < 1.0e-9, "column mean {mean} is not centered");
        }
    }
}
