//! What every posterior sampler shares: its configuration, its result, and the mixing
//! that ends its burn-in.

use gam_solve::model_types::InferenceCovarianceMode;
use ndarray::{Array1, Array2, ArrayView1, Axis};
use serde::{Deserialize, Serialize};
use std::fmt;

/// Typed error variants for the HMC / NUTS sampling module.
///
/// External-facing helpers in this module continue to return
/// `Result<_, String>`; this enum is materialized internally and converted
/// at the public boundary via `.map_err(String::from)` so that the error
/// text remains byte-identical to the previous `format!` output.
#[derive(Debug, Clone)]
pub enum HmcError {
    /// Sampler state (penalty / Hessian / mode / posterior values) contains
    /// NaN or Inf where finiteness is required.
    NonFiniteState { reason: String },
    /// Configuration value (e.g. draw count)
    /// is out of range or otherwise invalid.
    InvalidConfig { reason: String },
    /// Dimensions of the supplied matrices / vectors are inconsistent.
    DimensionMismatch { reason: String },
    /// Firth/Jeffreys correction was requested for a family that does not
    /// support it.
    FirthUnsupported { reason: String },
}

impl fmt::Display for HmcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HmcError::NonFiniteState { reason }
            | HmcError::InvalidConfig { reason }
            | HmcError::DimensionMismatch { reason }
            | HmcError::FirthUnsupported { reason } => f.write_str(reason),
        }
    }
}

impl From<HmcError> for String {
    fn from(err: HmcError) -> String {
        err.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::NutsResult;
    use crate::sample::PosteriorSampler;
    use gam_solve::model_types::InferenceCovarianceMode;
    use ndarray::array;

    #[test]
    fn posterior_interval_uses_shared_linear_quantiles() {
        let result = NutsResult {
            samples: array![[0.0], [1.0], [2.0], [3.0]],
            posterior_mean: array![1.5],
            posterior_std: array![1.0],
            rhat: 1.0,
            ess: 4.0,
            converged: true,
            warmup_transitions: 0,
            sampler: PosteriorSampler::Laplace,
            covariance: InferenceCovarianceMode::Conditional,
        };

        let (lower, upper) = result.posterior_interval_of(|row| row[0], 25.0, 75.0);

        assert!((lower - 0.75).abs() < 1e-12, "lower = {lower}");
        assert!((upper - 2.25).abs() < 1e-12, "upper = {upper}");
    }

    #[test]
    fn generated_standard_normal_rule_integrates_its_polynomial_degree() {
        // Golub–Welsch replaces the tabulated 3/5-node rules (#2623). A five-node
        // standard-normal rule carries unit mass and integrates z⁸ exactly
        // (E[z⁸] = 105), which is the degree-nine exactness the correction's
        // five-node arm always had.
        let rule =
            gam_math::quadrature::standard_normal_gauss_hermite_rule(5).expect("five-node rule");
        let mass: f64 = rule.iter().map(|&(_, weight)| weight).sum();
        let eighth: f64 = rule.iter().map(|&(node, weight)| weight * node.powi(8)).sum();
        assert!((mass - 1.0).abs() < 1e-14, "rule mass {mass}");
        assert!((eighth - 105.0).abs() < 1e-11, "E[z^8] by the rule {eighth}");
    }

}

/// How much to sample. It carries no warmup count and no chain count: warmup ends
/// when the chains agree, and every run uses [`NUTS_CHAINS`] chains.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NutsConfig {
    /// Draws to collect per chain after warmup
    pub n_samples: usize,
    /// Seed for deterministic chain initialization
    #[serde(default = "default_nuts_seed")]
    pub seed: u64,
}

fn default_nuts_seed() -> u64 {
    42
}

/// The fewest draws per chain for which split R-hat and ESS are defined: each chain
/// is split in half, and each half needs two draws.
pub(crate) const MIN_NUTS_SAMPLES: usize = 4;

/// Chains per sampler run: two, the fewest from which a between-chain variance
/// exists, which split R-hat needs to tell chains that sample different regions
/// apart from one posterior.
pub const NUTS_CHAINS: usize = 2;

/// Refuse a draw count the diagnostics are not defined at. Every sampling entry
/// point checks it before it samples.
pub(crate) fn validate_nuts_config(config: &NutsConfig) -> Result<(), HmcError> {
    if config.n_samples < MIN_NUTS_SAMPLES {
        return Err(HmcError::InvalidConfig {
            reason: format!(
                "n_samples must be >= {MIN_NUTS_SAMPLES} so split-R-hat / ESS diagnostics are \
                 defined, got {}",
                config.n_samples
            ),
        });
    }
    Ok(())
}

#[inline]
pub(crate) const fn chain_stream_seed(seed: u64, chain: usize, stream: u64) -> u64 {
    gam_linalg::utils::splitmix64_hash(
        seed ^ stream ^ ((chain as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)),
    )
}

impl Default for NutsConfig {
    fn default() -> Self {
        Self {
            n_samples: 1000,
            seed: 42,
        }
    }
}

/// The sampler that actually produced a [`NutsResult`].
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
    /// Slice sampling of the curves of a shape nearest to the free fit, zeros included.
    NearestCurve,
}

impl PosteriorSampler {
    /// The public badge (`PosteriorSamples.method` in Python).
    pub const fn label(self) -> &'static str {
        match self {
            Self::ReflectiveHmc { .. } => "hmc",
            Self::Laplace => "laplace",
            Self::TruncatedLaplaceHmc => "truncated-laplace",
            Self::NearestCurve => "nearest-curve",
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
            Self::Laplace | Self::TruncatedLaplaceHmc | Self::NearestCurve => None,
        }
    }

    /// Whether the draws target the model's exact posterior rather than a
    /// Gaussian approximation of it, however the draws are produced.
    pub const fn targets_exact_posterior(self) -> bool {
        matches!(self, Self::ReflectiveHmc { .. })
    }
}

/// Result of posterior sampling.
#[derive(Clone, Debug)]
pub struct NutsResult {
    /// Coefficient samples in ORIGINAL space: shape (n_total_samples, n_coeffs)
    pub samples: Array2<f64>,
    /// Posterior mean
    pub posterior_mean: Array1<f64>,
    /// Posterior standard deviation
    pub posterior_std: Array1<f64>,
    /// R-hat convergence diagnostic
    pub rhat: f64,
    /// Effective sample size
    pub ess: f64,
    /// Whether sampling converged (split R-hat below 1.1 and ESS above 100)
    pub converged: bool,
    /// Burn-in transitions per chain before the draws, 0 for independent draws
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

/// Every coordinate's split R-hat below this and its ESS above [`MIN_ESS`]: when a
/// sampler run counts as converged, and when its burn-in hands over to collecting draws.
pub(crate) const MAX_RHAT: f64 = 1.1;
pub(crate) const MIN_ESS: f64 = 100.0;

#[inline]
pub(crate) fn mixing_converged(rhat: f64, ess: f64) -> bool {
    rhat < MAX_RHAT && ess > MIN_ESS
}

impl NutsResult {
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
