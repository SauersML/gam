//! The seeded generator test data is drawn from.

use crate::calibration::CalibrationRng;
use gam_linalg::utils::splitmix64;
use std::f64::consts::TAU;

/// SplitMix64. One seed gives the same data on every platform.
#[derive(Clone, Debug)]
pub struct TestRng {
    state: u64,
}

impl TestRng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        splitmix64(&mut self.state)
    }

    /// Uniform on the open interval (0, 1).
    pub fn unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    /// Standard normal: the cosine half of one Box–Muller pair.
    pub fn normal(&mut self) -> f64 {
        let radius = (-2.0 * self.unit().ln()).sqrt();
        radius * (TAU * self.unit()).cos()
    }
}

/// The distributions the tests need, from any source of uniforms and normals.
pub trait Distributions {
    /// Uniform on the open interval (0, 1).
    fn unit(&mut self) -> f64;

    /// Standard normal.
    fn normal(&mut self) -> f64;

    /// Exponential with mean 1.
    fn exponential(&mut self) -> f64 {
        -(1.0 - self.unit()).ln()
    }

    /// Poisson by Knuth's product of uniforms, so for small rates only.
    fn poisson(&mut self, rate: f64) -> u64 {
        let floor = (-rate).exp();
        let mut product = self.unit();
        let mut count = 0;
        while product > floor {
            product *= self.unit();
            count += 1;
        }
        count
    }

    /// Gamma(shape, scale) by Marsaglia–Tsang.
    fn gamma(&mut self, shape: f64, scale: f64) -> f64 {
        if shape < 1.0 {
            let boosted = self.gamma(shape + 1.0, scale);
            return boosted * self.unit().powf(1.0 / shape);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.normal();
            let v = (1.0 + c * x).powi(3);
            if v > 0.0 && self.unit().ln() < 0.5 * x * x + d - d * v + d * v.ln() {
                return d * v * scale;
            }
        }
    }

    fn beta(&mut self, a: f64, b: f64) -> f64 {
        let (left, right) = (self.gamma(a, 1.0), self.gamma(b, 1.0));
        left / (left + right)
    }

    /// Tweedie with mean `mu`, power `p` in (1, 2) and dispersion `phi`: a
    /// Poisson number of Gamma jumps.
    fn tweedie(&mut self, mu: f64, p: f64, phi: f64) -> f64 {
        let jumps = self.poisson(mu.powf(2.0 - p) / (phi * (2.0 - p)));
        let shape = (2.0 - p) / (p - 1.0);
        let scale = phi * (p - 1.0) * mu.powf(p - 1.0);
        (0..jumps).map(|_| self.gamma(shape, scale)).sum()
    }
}

impl Distributions for TestRng {
    fn unit(&mut self) -> f64 {
        TestRng::unit(self)
    }

    fn normal(&mut self) -> f64 {
        TestRng::normal(self)
    }
}

impl Distributions for CalibrationRng {
    fn unit(&mut self) -> f64 {
        self.uniform_open01()
    }

    fn normal(&mut self) -> f64 {
        self.standard_normal()
    }
}

#[cfg(test)]
mod tests {
    use super::{Distributions, TestRng};

    fn mean_and_variance(seed: u64, mut draw: impl FnMut(&mut TestRng) -> f64) -> (f64, f64) {
        const N: usize = 40_000;
        let mut rng = TestRng::new(seed);
        let draws: Vec<f64> = (0..N).map(|_| draw(&mut rng)).collect();
        let mean = draws.iter().sum::<f64>() / N as f64;
        let variance = draws.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / N as f64;
        (mean, variance)
    }

    #[test]
    fn draws_have_the_mean_and_variance_of_their_distribution() {
        let (mu, p, phi) = (2.0_f64, 1.5, 0.6);
        let cases = [
            ("unit", mean_and_variance(1, TestRng::unit), 0.5, 1.0 / 12.0),
            ("normal", mean_and_variance(2, TestRng::normal), 0.0, 1.0),
            ("exponential", mean_and_variance(3, TestRng::exponential), 1.0, 1.0),
            ("poisson", mean_and_variance(4, |r| r.poisson(3.0) as f64), 3.0, 3.0),
            ("gamma 2.5", mean_and_variance(5, |r| r.gamma(2.5, 0.4)), 1.0, 0.4),
            ("gamma 0.5", mean_and_variance(6, |r| r.gamma(0.5, 2.0)), 1.0, 2.0),
            ("beta", mean_and_variance(7, |r| r.beta(2.0, 3.0)), 0.4, 0.04),
            ("tweedie", mean_and_variance(8, |r| r.tweedie(mu, p, phi)), mu, phi * mu.powf(p)),
        ];
        for (name, (mean, variance), want_mean, want_variance) in cases {
            assert!((mean - want_mean).abs() < 0.03, "{name}: mean {mean}");
            assert!(
                (variance / want_variance - 1.0).abs() < 0.05,
                "{name}: variance {variance}"
            );
        }
    }
}
