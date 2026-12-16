//! Exact PIRLS rows of the log-link exponential families.
//!
//! The statistical map is `mu = exp(eta)`, `z = eta + (y - mu) / mu`, and each
//! family's analytic Fisher-weight jet. There is no projection of `eta` and no
//! floor on `mu` or the weight: a row whose exact state is not representable is
//! refused through a typed [`EstimationError`] instead of being changed into a
//! different model.

use super::{PowerVarianceEdm, WorkingRow, finite_row_value, positive_row_value};
use crate::estimate::EstimationError;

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
                // `W = mu r` with `r = theta / (theta + mu)`, written without the
                // sum, which can overflow.
                let (weight, r) = if theta >= mu {
                    let share = 1.0 + mu / theta;
                    (mu / share, 1.0 / share)
                } else {
                    let ratio = theta / mu;
                    (theta / (1.0 + ratio), ratio / (1.0 + ratio))
                };
                (weight, r, 2.0 * r - 1.0)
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
            PowerVarianceEdm::InverseGaussian.certify_response(row, eta, y)?;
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
}
