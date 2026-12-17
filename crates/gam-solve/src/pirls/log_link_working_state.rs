//! Exact PIRLS rows of the log-link exponential families.
//!
//! The statistical map is `mu = exp(eta)`, `z = eta + (y - mu) / mu`, and each
//! family's analytic Fisher-weight jet. There is no projection of `eta` and no
//! floor on `mu` or the weight: a row whose exact state is not representable is
//! refused through a typed [`EstimationError`] instead of being changed into a
//! different model.

use super::{WorkingRow, certify_edm_response, finite_row_value, positive_row_value};
use crate::estimate::EstimationError;
use gam_math::edm_row::EdmVariance;

/// A log-link family with its nuisance parameters.
#[derive(Clone, Copy, Debug)]
pub(crate) enum LogLinkRule {
    Poisson,
    Gamma { shape: f64 },
    /// `V(mu) = mu^p`, `1 < p < 2`.
    Tweedie { p: f64, phi: f64 },
    /// `V(mu) = mu + mu^2 / theta`.
    NegativeBinomial { theta: f64 },
    /// `V(mu) = mu^3`.
    InverseGaussian { phi: f64 },
}

impl LogLinkRule {
    /// `(W, W'/W, W''/W')` of the Fisher weight at prior weight one. For a
    /// weight proportional to `mu^k` both ratios are `k`.
    #[inline]
    fn unit_weight_jet(&self, mu: f64) -> (f64, f64, f64) {
        match *self {
            Self::Poisson => (mu, 1.0, 1.0),
            Self::Gamma { shape } => (shape, 0.0, 0.0),
            Self::Tweedie { p, phi } => (mu.powf(2.0 - p) / phi, 2.0 - p, 2.0 - p),
            Self::InverseGaussian { phi } => (1.0 / mu / phi, -1.0, -1.0),
            Self::NegativeBinomial { theta } => {
                let (r, s) = negative_binomial_shares(theta, mu);
                (if theta >= mu { mu * r } else { theta * s }, r, r - s)
            }
        }
    }

    #[inline]
    pub(crate) fn row(
        &self,
        row: usize,
        eta: f64,
        y: f64,
        prior_weight: f64,
    ) -> Result<WorkingRow, EstimationError> {
        let mu = crate::mixture_link::log_link_solver_exp(eta)?;
        let link = [mu; 3];
        if prior_weight == 0.0 {
            return Ok(WorkingRow::weightless(eta, mu, link));
        }
        if let Self::InverseGaussian { .. } = self {
            certify_edm_response(EdmVariance::InverseGaussian, row, eta, y)?;
        }
        let (unit_weight, c_ratio, d_ratio) = self.unit_weight_jet(mu);
        positive_row_value(row, "unit Fisher weight", eta, unit_weight)?;
        let weight = positive_row_value(row, "Fisher weight", eta, prior_weight * unit_weight)?;
        let c = finite_row_value(row, "dW/deta", eta, c_ratio * weight)?;
        Ok(WorkingRow {
            mu,
            weight,
            // `y / mu - 1` keeps the residual that `y - mu` loses when both are large.
            z: finite_row_value(row, "working response", eta, eta + y / mu - 1.0)?,
            c,
            d: finite_row_value(row, "d2W/deta2", eta, d_ratio * c)?,
            link,
        })
    }

    /// `[W, W′, W″, W‴]` of the observed information `W = −ℓ″`.
    ///
    /// Under `V(mu) = mu^p`, with `s = prior / phi`, the weight is a sum of two
    /// exponentials of `eta`,
    ///
    /// ```text
    /// W = s (p-1) y mu^(1-p) + s (2-p) mu^(2-p),
    /// ```
    ///
    /// so a derivative multiplies each term by its own rate. The equal form
    /// `W_Fisher - (y - mu) (h'/V)'` cancels at `y = 0` and overflows for a large
    /// `mu`. For the negative binomial, with shares `r = theta/(theta+mu)` and
    /// `s = 1 - r`, `W = prior (y + theta) r s`. Everything is read from `eta`, so
    /// a row keeps its curvature where `mu` has left the range of a double.
    #[inline]
    pub(crate) fn observed_information(&self, y: f64, eta: f64, prior_weight: f64) -> [f64; 4] {
        let (p, scale) = match *self {
            Self::Poisson => (1.0, prior_weight),
            Self::Gamma { shape } => (2.0, prior_weight * shape),
            Self::Tweedie { p, phi } => (p, prior_weight / phi),
            Self::InverseGaussian { phi } => (3.0, prior_weight / phi),
            Self::NegativeBinomial { theta } => {
                let (r, s) = negative_binomial_shares(theta, eta.exp());
                let weight = prior_weight * (y + theta) * r * s;
                let (tilt, spread) = (r - s, r * s);
                return [
                    weight,
                    weight * tilt,
                    weight * (tilt * tilt - 2.0 * spread),
                    weight * tilt * (tilt * tilt - 8.0 * spread),
                ];
            }
        };
        let (rate_y, rate_mu) = (1.0 - p, 2.0 - p);
        // A zero response has no first term, whose power can overflow.
        let mut term_y = if y == 0.0 { 0.0 } else { -rate_y * scale * y * (rate_y * eta).exp() };
        let mut term_mu = if rate_mu == 0.0 { 0.0 } else { rate_mu * scale * (rate_mu * eta).exp() };
        std::array::from_fn(|_| {
            let value = term_y + term_mu;
            term_y *= rate_y;
            term_mu *= rate_mu;
            value
        })
    }
}

/// `(theta, mu) / (theta + mu)`, each formed from the smaller ratio so that
/// neither the sum overflows nor one share is a cancelled complement.
#[inline]
fn negative_binomial_shares(theta: f64, mu: f64) -> (f64, f64) {
    if theta >= mu {
        let ratio = mu / theta;
        (1.0 / (1.0 + ratio), ratio / (1.0 + ratio))
    } else {
        let ratio = theta / mu;
        (ratio / (1.0 + ratio), 1.0 / (1.0 + ratio))
    }
}
