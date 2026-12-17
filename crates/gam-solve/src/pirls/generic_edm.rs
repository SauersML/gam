//! Rows of the exponential-dispersion families under a link that has no
//! dedicated kernel: the reciprocal links, the square root, identity-Poisson,
//! log-Gaussian, the log-binomial relative risk, …
//!
//! Every quantity is read off [`gam_math::edm_row::EdmRow`], which composes the
//! variance function with the inverse link once, so the Fisher working state,
//! the observed information and their `η`-derivatives are exact.
//!
//! A row whose `η` leaves the cell's feasible half-line reports
//! [`EstimationError::InverseLinkDomainViolation`], which the inner solver damps
//! as an infeasible trial step. `η` is never projected and `μ` never floored.

use super::*;
use gam_math::edm_row::{EdmRow, EdmVariance};
use gam_problem::EtaFeasibility;

/// A variance function composed with a link of the power/log ladder.
#[derive(Clone, Copy, Debug)]
pub(crate) struct EdmCell {
    pub(crate) variance: EdmVariance,
    pub(crate) link: StandardLink,
    pub(crate) feasibility: EtaFeasibility,
}

impl EdmCell {
    /// The cell of a family and link served here, or `None` for a pair with a
    /// dedicated kernel.
    #[inline]
    pub(crate) fn classify(response: &ResponseFamily, inverse_link: &InverseLink) -> Option<Self> {
        use EtaFeasibility::{Negative, Positive, Unrestricted};
        use StandardLink::{Identity, Inverse, InverseSquared, Log, Sqrt};
        let InverseLink::Standard(link) = *inverse_link else {
            return None;
        };
        let (variance, feasibility) = match (response, link) {
            (ResponseFamily::Gaussian, Log) => (EdmVariance::Gaussian, Unrestricted),
            (ResponseFamily::Gaussian, Sqrt | Inverse | InverseSquared) => {
                (EdmVariance::Gaussian, Positive)
            }
            (ResponseFamily::Poisson, Identity | Sqrt | Inverse | InverseSquared) => {
                (EdmVariance::Poisson, Positive)
            }
            (ResponseFamily::Gamma, Identity | Sqrt | Inverse | InverseSquared) => {
                (EdmVariance::Gamma, Positive)
            }
            (ResponseFamily::InverseGaussian, Identity | Sqrt | Inverse | InverseSquared) => {
                (EdmVariance::InverseGaussian, Positive)
            }
            (ResponseFamily::Binomial, Log) => (EdmVariance::Bernoulli, Negative),
            _ => return None,
        };
        Some(Self { variance, link, feasibility })
    }

    /// One row at a feasible `η`, with likelihood scale `s = w/φ`.
    #[inline]
    fn row(self, row: usize, y: f64, eta: f64, scale: f64) -> Result<EdmRow, EstimationError> {
        if !self.feasibility.admits(eta) {
            let (lower, upper) = self.feasibility.interval();
            return Err(EstimationError::InverseLinkDomainViolation {
                link: self.link.name(),
                eta,
                lower: lower.max(-f64::MAX),
                upper: upper.min(f64::MAX),
            });
        }
        let link: [f64; 6] = crate::mixture_link::standard_ladder_link_jet6(self.link, eta)
            .expect("every cell's link is on the power/log ladder")?;
        // The one saturating mean here is the relative risk `μ = e^η < 1`.
        let one_minus_mu = match self.variance {
            EdmVariance::Bernoulli => -eta.exp_m1(),
            _ => 1.0 - link[0],
        };
        if !self.variance.mean_in_domain(link[0], one_minus_mu) || !link.iter().all(|v| v.is_finite()) {
            return Err(EstimationError::pirls_row_geometry_unrepresentable(
                row,
                "generic-link mean",
                eta,
                link[0],
            ));
        }
        Ok(EdmRow { variance: self.variance, y, scale, eta, link, one_minus_mu })
    }

    fn tower_error(self, row: usize, message: String) -> EstimationError {
        EstimationError::InvalidInput(format!(
            "{:?}-{} tower at row {row}: {message}",
            self.variance,
            self.link.name()
        ))
    }

    /// Fisher row: `W = w h′²/(φ V(μ))`, `z = η + (y − μ)/h′`.
    pub(crate) fn fisher_row(
        self,
        phi: f64,
        row: usize,
        y: f64,
        eta: f64,
        prior_weight: f64,
    ) -> Result<WorkingRow, EstimationError> {
        let edm = self.row(row, y, eta, prior_weight / phi)?;
        let [mu, h1, h2, h3, ..] = edm.link;
        let link = [h1, h2, h3];
        if prior_weight == 0.0 {
            return Ok(WorkingRow::weightless(eta, mu, link));
        }
        certify_edm_response(self.variance, row, eta, y)?;
        if h1 == 0.0 {
            return Err(EstimationError::pirls_row_geometry_unrepresentable(row, "dmu/deta", eta, h1));
        }
        let fisher = edm.fisher_tower().map_err(|message| self.tower_error(row, message))?;
        Ok(WorkingRow {
            mu,
            weight: positive_row_value(row, "Fisher weight", eta, fisher.w)?,
            z: finite_row_value(row, "working response", eta, eta + edm.residual() / h1)?,
            c: finite_row_value(row, "dW/deta", eta, fisher.c)?,
            d: finite_row_value(row, "d2W/deta2", eta, fisher.d)?,
            link,
        })
    }

    /// `[W, W′, W″, W‴]` of the observed information `W = −ℓ″`.
    pub(crate) fn observed_row(
        self,
        phi: f64,
        row: usize,
        y: f64,
        eta: f64,
        prior_weight: f64,
    ) -> Result<[f64; 4], EstimationError> {
        certify_edm_response(self.variance, row, eta, y)?;
        let tower = self
            .row(row, y, eta, prior_weight / phi)?
            .observed_tower()
            .map_err(|message| self.tower_error(row, message))?;
        Ok([tower.w, tower.c, tower.d, tower.e])
    }

    /// Half-deviance `½ w d(y, μ)` and its `η`-score `w (μ − y) h′/V(μ)`.
    pub(crate) fn deviance_row(
        self,
        row: usize,
        y: f64,
        eta: f64,
        weight: f64,
    ) -> Result<(f64, f64), EstimationError> {
        certify_edm_response(self.variance, row, eta, y)?;
        let edm = self.row(row, y, eta, weight)?;
        let [mu, h1, ..] = edm.link;
        let variance = self.variance.jet(mu, edm.one_minus_mu)[0];
        let half = finite_row_value(row, "generic-link half-deviance", eta, 0.5 * weight * edm.unit_deviance())?;
        let score = finite_row_value(row, "generic-link eta score", eta, -weight * edm.residual() * (h1 / variance))?;
        Ok((half, score))
    }

    /// The mean at a feasible `η`.
    #[inline]
    pub(crate) fn mean(self, row: usize, eta: f64) -> Result<f64, EstimationError> {
        self.row(row, f64::NAN, eta, 1.0).map(|edm| edm.mu())
    }
}

/// The response support of an exponential-dispersion family.
#[inline]
pub(crate) fn certify_edm_response(
    variance: EdmVariance,
    row: usize,
    eta: f64,
    y: f64,
) -> Result<(), EstimationError> {
    let (in_support, quantity) = match variance {
        EdmVariance::Gaussian => (y.is_finite(), "Gaussian response"),
        EdmVariance::Poisson => (gam_problem::is_poisson_response(y), "Poisson response"),
        EdmVariance::Gamma => (y.is_finite() && y > 0.0, "Gamma response"),
        EdmVariance::InverseGaussian => (y.is_finite() && y > 0.0, "inverse-Gaussian response"),
        EdmVariance::Bernoulli => ((0.0..=1.0).contains(&y), "binomial response"),
    };
    if in_support {
        Ok(())
    } else {
        Err(EstimationError::pirls_row_geometry_unrepresentable(row, quantity, eta, y))
    }
}
