//! The posterior of a constrained fit under either covariance definition, as its intervals and its
//! draws read it.

use super::{EstimationError, FitGeometry, InferenceCovarianceMode, UnifiedFitResult};
use crate::constrained_posterior::{ConstrainedPosteriorGeometry, ConstrainedPosteriorMomentStatus};
use faer::Side;
use gam_linalg::faer_ndarray::FaerCholesky;
use gam_linalg::matrix::{SymmetricMatrix, symmetrize_in_place};
use gam_linalg::roundoff::SymmetricAssembly;
use gam_problem::gauge::Gauge;
use ndarray::Array2;

/// A matrix whose columns are coefficient vectors of the saved frame, in the active coordinates
/// `gauge` lifts them from.
pub fn reduced_factor(gauge: &Gauge, raw: &Array2<f64>) -> Result<Array2<f64>, EstimationError> {
    if raw.nrows() != gauge.raw_total() {
        return Err(EstimationError::InvalidInput(format!(
            "raw-frame factor has {} rows but the coefficient gauge lifts {} rows",
            raw.nrows(),
            gauge.raw_total()
        )));
    }
    if gauge.is_identity() {
        return Ok(raw.clone());
    }
    let t = &gauge.t_full;
    let factor = t.t().dot(t).cholesky(Side::Lower).map_err(|error| {
        EstimationError::InvalidInput(format!(
            "coefficient gauge Gram matrix is not positive definite: {error:?}"
        ))
    })?;
    Ok(gam_linalg::triangular::cholesky_solve_matrix(
        factor.lower_triangular().view(),
        t.t().dot(raw).view(),
    ))
}

/// A covariance of saved coefficients in the active coordinates `gauge` lifts them from, whose lift
/// it is.
pub(crate) fn reduced_covariance(gauge: &Gauge, raw: &Array2<f64>) -> Result<Array2<f64>, EstimationError> {
    let half = reduced_factor(gauge, raw)?.reversed_axes();
    reduced_factor(gauge, &half)
}

/// What the Hessian of a constrained fit says of its coefficients, in the active coordinates.
struct SolvedLaw<'a> {
    geometry: &'a FitGeometry,
    posterior: &'a ConstrainedPosteriorGeometry,
    /// `scale·H⁻¹`, the covariance of the Gaussian the constraints act on.
    gaussian: Array2<f64>,
    scale: f64,
}

/// The published covariance and the one its Hessian gives are one where they differ by less than this
/// part of the standard deviations, a tenth of the accuracy of the truncated moments in them.
const SAME_COVARIANCE: f64 = 1e-4;

impl UnifiedFitResult {
    /// What the fit added to its covariance after the solve: a sandwich estimator's difference from
    /// the inverse Hessian, or the uncertainty of an estimated score. The Hessian doesn't have it.
    fn added_covariance(
        &self,
        gauge: &Gauge,
        ambient: &Array2<f64>,
        posterior: &ConstrainedPosteriorGeometry,
    ) -> Result<Option<Array2<f64>>, EstimationError> {
        let Some(published) = self.beta_covariance() else {
            return Ok(None);
        };
        let solved = posterior.covariance(ambient).map_err(EstimationError::InvalidInput)?;
        let added = reduced_covariance(gauge, published)? - solved;
        let deviation = ambient.diag().mapv(f64::sqrt);
        let differs = added.indexed_iter().any(|((row, column), value)| {
            value.abs() > SAME_COVARIANCE * deviation[row] * deviation[column]
        });
        Ok(differs.then_some(added))
    }

    fn solved_law(&self) -> Result<SolvedLaw<'_>, EstimationError> {
        self.require_posterior_mean("the law of a constrained fit")?;
        let geometry = self.geometry.as_ref();
        let (Some(geometry), Some(posterior)) =
            (geometry, geometry.and_then(|held| held.constrained_posterior.as_ref()))
        else {
            return Err(EstimationError::InvalidInput(
                "this fit carries no constrained posterior".to_string(),
            ));
        };
        geometry.coefficient_gauge.validate().map_err(EstimationError::InvalidInput)?;
        let p = geometry.coefficient_gauge.reduced_total();
        posterior.validate_for_dimension(p).map_err(EstimationError::InvalidInput)?;
        let hessian = SymmetricMatrix::Dense(geometry.penalized_hessian.as_array().clone());
        let scale = self.coefficient_covariance_scale()?;
        let mut gaussian = hessian
            .factorize(SymmetricAssembly::penalized_gram(0, p))
            .and_then(|factor| factor.solvemulti(&Array2::eye(p)))
            .map_err(EstimationError::InvalidInput)?
            * scale;
        symmetrize_in_place(&mut gaussian);
        Ok(SolvedLaw { geometry, posterior, gaussian, scale })
    }

    /// The covariance of a constrained fit's posterior at unit dispersion, in the active coordinates
    /// and from its Hessian alone: the law each row had its part in, without what the fit added to
    /// the covariance it reports. `None` for a fit without constraints.
    pub fn solved_constrained_covariance(&self) -> Result<Option<Array2<f64>>, EstimationError> {
        if self.geometry.as_ref().is_none_or(|held| held.constrained_posterior.is_none()) {
            return Ok(None);
        }
        let SolvedLaw { posterior, gaussian, scale, .. } = self.solved_law()?;
        let covariance = match &posterior.moment_status {
            ConstrainedPosteriorMomentStatus::BoundaryApproximation { approximation, .. } => {
                approximation.covariance()
            }
            _ => posterior.covariance(&gaussian).map_err(EstimationError::InvalidInput)?,
        };
        Ok(Some(covariance / scale))
    }

    /// The constrained posterior in the active coefficient frame, with the covariance of the
    /// Gaussian its constraints act on.
    ///
    /// The conditional law is the saved one, at `Vb` and what the fit added to it. The
    /// smoothing-corrected one is that posterior at `C` more, by the call the fit published its
    /// covariance with.
    ///
    /// What the fit added is there as published only in the directions its active bounds leave free.
    /// The exact law would be the mixture of the truncated laws over the error of the added part, and
    /// one truncated normal is narrower. For a coefficient centred on its bound, of variance one and
    /// with `d` added, its standard deviation is 0.613 where the exact one is 0.643 at `d = 0.25`, and
    /// 0.641 against 0.767 at `d = 1`.
    pub fn constrained_law(
        &self,
        mode: InferenceCovarianceMode,
    ) -> Result<(Array2<f64>, ConstrainedPosteriorGeometry), EstimationError> {
        let SolvedLaw { geometry, posterior, gaussian: conditional, scale } = self.solved_law()?;
        let gauge = &geometry.coefficient_gauge;
        let added = self.added_covariance(gauge, &conditional, posterior)?;
        // `C`, kept whole or as its factor `B` (#3283).
        let smoothing = if mode == InferenceCovarianceMode::Conditional {
            None
        } else if let Some(correction) = self.smoothing_correction() {
            Some(reduced_covariance(gauge, correction)?)
        } else if let Some(factorized) = self.smoothing_correction_factorized() {
            let factor = reduced_factor(gauge, &factorized.factor)?;
            Some(factor.dot(&factor.t()))
        } else if self.has_smoothing_coordinate() {
            let reason = self
                .smoothing_correction_absence()
                .map_or_else(String::new, |absence| format!(": {absence}"));
            return Err(EstimationError::InvalidInput(format!(
                "fit result does not contain a smoothing-corrected constrained law{reason}"
            )));
        } else {
            None
        };
        let correction = match (added, smoothing) {
            (Some(added), Some(smoothing)) => added + smoothing,
            (Some(one), None) | (None, Some(one)) => one,
            (None, None) => return Ok((conditional, posterior.clone())),
        };
        posterior
            .slope_at_mode(geometry.penalized_hessian.as_array(), scale)
            .and_then(|slope| posterior.smoothing_corrected(&conditional, &correction, &slope))
            .map_err(EstimationError::InvalidInput)
    }
}
