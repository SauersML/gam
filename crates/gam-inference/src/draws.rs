//! What every posterior sampler shares: how much it draws, what it returns, and when its
//! chains count as mixed.

use gam_solve::model_types::InferenceCovarianceMode;
use ndarray::{Array1, Array2, ArrayView1, Axis};

/// Chains per sampler run: two, the fewest from which a between-chain variance
/// exists, which split R-hat needs to tell chains that sample different regions
/// apart from one posterior.
pub const CHAINS: usize = 2;

/// The fewest draws per chain for which split R-hat and ESS are defined: each chain
/// is split in half, and each half needs two draws.
pub(crate) const MIN_DRAWS_PER_CHAIN: usize = 4;

/// Every coordinate's split R-hat below this and its ESS above [`MIN_ESS`]: when a
/// sampler run counts as converged, and when its burn-in hands over to collecting draws.
pub(crate) const MAX_RHAT: f64 = 1.1;
pub(crate) const MIN_ESS: f64 = 100.0;

pub(crate) fn mixing_converged(rhat: f64, ess: f64) -> bool {
    rhat < MAX_RHAT && ess > MIN_ESS
}

/// How much to sample. It carries no warmup count and no chain count: warmup ends
/// when the chains agree, and every run uses [`CHAINS`] chains.
#[derive(Clone, Debug)]
pub struct SamplingConfig {
    /// Draws to collect per chain after warmup.
    pub n_samples: usize,
    /// The same seed gives the same draws.
    pub seed: u64,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self { n_samples: 1000, seed: 42 }
    }
}

impl SamplingConfig {
    /// Refuse a draw count the diagnostics are not defined at.
    pub(crate) fn validate(&self) -> Result<(), String> {
        if self.n_samples < MIN_DRAWS_PER_CHAIN {
            return Err(format!(
                "n_samples must be >= {MIN_DRAWS_PER_CHAIN} so split-R-hat / ESS diagnostics are \
                 defined, got {}",
                self.n_samples
            ));
        }
        Ok(())
    }
}

pub(crate) const fn chain_stream_seed(seed: u64, chain: usize, stream: u64) -> u64 {
    gam_linalg::utils::splitmix64_hash(
        seed ^ stream ^ ((chain as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)),
    )
}

/// The sampler that actually produced a [`PosteriorSamples`].
///
/// Every constructor of a draw set stamps its own variant here, so the public
/// `method` badge is a property of the draws and can never be re-derived from
/// the model class by a downstream consumer (#2778).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PosteriorSampler {
    /// HMC split around the Gaussian (Laplace) approximation, corrected by a
    /// Metropolis test to the exact posterior. The counts are the kept
    /// transitions' accepted proposals out of all; `rhat` / `ess` are measured.
    ReflectiveHmc { accepted: usize, proposals: usize },
    /// Independent draws from the Gaussian (Laplace) posterior
    /// approximation, including its exact rejection-truncated and
    /// latent-chart forms; `rhat = 1.0` and `ess = n_draws` hold by
    /// construction and diagnose nothing.
    Laplace,
    /// Reflective HMC on the inequality-truncated Gaussian posterior
    /// approximation; `rhat` / `ess` are measured.
    TruncatedLaplaceHmc,
}

impl PosteriorSampler {
    /// The public badge (`PosteriorSamples.method` in Python).
    pub const fn label(self) -> &'static str {
        match self {
            Self::ReflectiveHmc { .. } => "hmc",
            Self::Laplace => "laplace",
            Self::TruncatedLaplaceHmc => "truncated-laplace",
        }
    }

    /// The fraction of Metropolis proposals the draws accepted, for the
    /// samplers that make an accept/reject decision per draw.
    pub fn acceptance_rate(self) -> Option<f64> {
        match self {
            Self::ReflectiveHmc {
                accepted,
                proposals,
            } => Some(accepted as f64 / proposals as f64),
            Self::Laplace | Self::TruncatedLaplaceHmc => None,
        }
    }

    /// Whether the draws target the model's exact posterior rather than a
    /// Gaussian approximation of it, however the draws are produced.
    pub const fn targets_exact_posterior(self) -> bool {
        matches!(self, Self::ReflectiveHmc { .. })
    }
}

/// Draws of a model's coefficients from their posterior.
#[derive(Clone, Debug)]
pub struct PosteriorSamples {
    /// A row for each draw and a column for each coefficient, in the original basis.
    pub samples: Array2<f64>,
    /// The mean of the draws.
    pub posterior_mean: Array1<f64>,
    /// The standard deviation of the draws.
    pub posterior_std: Array1<f64>,
    /// The largest split R-hat of a coefficient.
    pub rhat: f64,
    /// The smallest effective sample size of a coefficient.
    pub ess: f64,
    /// Whether the chains mixed: split R-hat below 1.1 and ESS above 100.
    pub converged: bool,
    /// Burn-in transitions per chain before the draws, 0 for independent draws.
    pub warmup_transitions: usize,
    /// Which sampler produced the draws.
    pub sampler: PosteriorSampler,
    /// Which coefficient covariance the draws describe. MCMC on the exact
    /// likelihood is conditional on the fitted smoothing parameters; the
    /// standard-GAM sampler then maps its draws through the linear transport
    /// `Vb → V_c` so they describe the smoothing-corrected `V_c`, and
    /// the Laplace path draws from the fit's PUBLISHED covariance, which is
    /// the smoothing-corrected `Vp` whenever the fit carries one (gam#2777).
    pub covariance: InferenceCovarianceMode,
}

impl PosteriorSamples {
    /// Independent draws from the Gaussian approximation: there is nothing to diagnose.
    pub(crate) fn independent(samples: Array2<f64>, covariance: InferenceCovarianceMode) -> Self {
        let mut result = Self {
            rhat: 1.0,
            ess: samples.nrows() as f64,
            converged: true,
            warmup_transitions: 0,
            sampler: PosteriorSampler::Laplace,
            covariance,
            samples: Array2::zeros((0, 0)),
            posterior_mean: Array1::zeros(0),
            posterior_std: Array1::zeros(0),
        };
        result.set_samples(samples);
        result
    }

    /// Replace the draws, with the mean and standard deviation they have.
    pub(crate) fn set_samples(&mut self, samples: Array2<f64>) {
        self.posterior_mean = samples
            .mean_axis(Axis(0))
            .unwrap_or_else(|| Array1::zeros(samples.ncols()));
        self.posterior_std = samples.std_axis(Axis(0), 1.0);
        self.samples = samples;
    }

    /// Computes the posterior mean of a function applied to coefficients.
    /// Returns 0.0 if samples is empty to avoid divide-by-zero.
    pub fn posterior_mean_of<F>(&self, f: F) -> f64
    where
        F: Fn(ArrayView1<f64>) -> f64 + Sync,
    {
        let n = self.samples.nrows();
        if n == 0 {
            return 0.0;
        }
        // Posterior mean of a sample-function: deterministic parallel reduction over rows.
        // `f: Fn(ArrayView1) -> f64` is shared-access so safe across threads.
        let sum: f64 = gam_linalg::pairwise_reduce::par_pairwise_sum(n, |i| f(self.samples.row(i)));
        sum / n as f64
    }

    /// Computes percentiles of a function applied to coefficients.
    pub fn posterior_interval_of<F>(&self, f: F, lower_pct: f64, upper_pct: f64) -> (f64, f64)
    where
        F: Fn(ArrayView1<f64>) -> f64,
    {
        let n = self.samples.nrows();
        if n == 0 {
            return (0.0, 0.0);
        }
        let mut values: Vec<f64> = (0..n).map(|i| f(self.samples.row(i))).collect();
        values.sort_by(f64::total_cmp);

        (
            gam_math::quantile::quantile_from_sorted(&values, lower_pct / 100.0),
            gam_math::quantile::quantile_from_sorted(&values, upper_pct / 100.0),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::PosteriorSamples;
    use gam_solve::model_types::InferenceCovarianceMode;
    use ndarray::array;

    #[test]
    fn posterior_interval_uses_shared_linear_quantiles() {
        let result = PosteriorSamples::independent(
            array![[0.0], [1.0], [2.0], [3.0]],
            InferenceCovarianceMode::Conditional,
        );

        let (lower, upper) = result.posterior_interval_of(|row| row[0], 25.0, 75.0);

        assert!((lower - 0.75).abs() < 1e-12, "lower = {lower}");
        assert!((upper - 2.25).abs() < 1e-12, "upper = {upper}");
    }
}
