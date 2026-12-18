//! The Gaussian prior that a saved fit has at its smoothing parameters.

use faer::Side;
use gam_linalg::faer_ndarray::FaerCholesky;
use gam_solve::model_types::UnifiedFitResult;
use ndarray::{Array1, Array2};

/// The log prior `−½ (β − a)ᵀ P (β − a)` of the saved coefficients `β = Tθ + a`.
///
/// On the active coordinates `θ` its precision is what the saved penalized Hessian has beyond the
/// curvature of the likelihood and what the fit says came from elsewhere. It saves them all in the
/// same coordinates and units, so neither the penalties nor their strengths are needed here. `P` is
/// that precision on the range of `T`, where every coefficient vector of the fit lies.
pub(crate) struct SavedPrior {
    precision: Array2<f64>,
    center: Array1<f64>,
}

impl SavedPrior {
    pub(crate) fn of_fit(fit: &UnifiedFitResult) -> Result<Self, String> {
        let geometry = fit
            .geometry
            .as_ref()
            .ok_or("the fit saved no curvature at its coefficients; refit")?;
        let likelihood = fit
            .inference
            .as_ref()
            .and_then(|inference| inference.weighted_gram.as_ref())
            .ok_or("the fit did not save the curvature of its likelihood; refit")?;
        let hessian = &geometry.penalized_hessian.0;
        let gauge = &geometry.coefficient_gauge;
        gauge.validate()?;
        let map = &gauge.t_full;
        let active = map.ncols();
        let beside = fit.artifacts.curvature_beside_penalties.as_ref();
        if hessian.dim() != (active, active)
            || likelihood.dim() != (active, active)
            || beside.is_some_and(|beside| beside.dim() != (active, active))
            || fit.beta.len() != map.nrows()
        {
            return Err(format!(
                "the fit saved {} coefficients, a map from {active} to {}, and curvatures of \
                 {:?} and {:?}",
                fit.beta.len(),
                map.nrows(),
                hessian.dim(),
                likelihood.dim()
            ));
        }
        let to_active = map
            .t()
            .dot(map)
            .cholesky(Side::Lower)
            .map_err(|error| format!("the map to the saved coefficients loses some: {error}"))?
            .solve_mat(&map.t().to_owned());
        let mut penalty = hessian - likelihood;
        if let Some(beside) = beside {
            penalty -= beside;
        }
        let precision = to_active.t().dot(&penalty).dot(&to_active);
        Ok(Self {
            precision: (&precision + &precision.t()) / 2.0,
            center: gauge.affine_shift.clone(),
        })
    }

    /// The log posterior at `beta` up to a constant, with its gradient, from the value and the
    /// slopes of the log likelihood. `None` where it has no finite value.
    pub(crate) fn log_posterior(
        &self,
        beta: &Array1<f64>,
        (value, slopes): (f64, Array1<f64>),
        gradient: &mut Array1<f64>,
    ) -> Option<f64> {
        let step = beta - &self.center;
        let pull = self.precision.dot(&step);
        gradient.assign(&(slopes - &pull));
        let value = value - 0.5 * step.dot(&pull);
        (value.is_finite() && gradient.iter().all(|slope| slope.is_finite())).then_some(value)
    }
}

/// At the mode of a fit its posterior has the saved penalized Hessian `H` as curvature and points
/// to the saved centre `c` with the slope `H (c - mode)`, which is zero where no constraint holds
/// the mode. An offset, a weight or a row in other units than the fit's breaks this.
#[cfg(test)]
pub(crate) fn assert_posterior_of_fit(
    name: &str,
    fit: &UnifiedFitResult,
    log_density: impl Fn(&Array1<f64>, &mut Array1<f64>) -> Option<f64>,
) {
    let geometry = fit.geometry.as_ref().expect("a saved geometry");
    let gauge = &geometry.coefficient_gauge;
    let hessian = &geometry.penalized_hessian.0;
    let (mode, center) = match &geometry.constrained_posterior {
        None => {
            let kept = |row: &usize| gauge.t_full.row(*row).iter().any(|&entry| entry != 0.0);
            let mode: Array1<f64> = (0..fit.beta.len())
                .filter(kept)
                .map(|row| fit.beta[row])
                .collect();
            let back = gauge.t_full.dot(&mode) + &gauge.affine_shift;
            assert_eq!(back, fit.beta, "{name}: a map that does more than drop columns");
            (mode.clone(), mode)
        }
        Some(law) => {
            assert!(law.added_curvature.is_none(), "{name}: a raised law");
            let center = law.unconstrained_center().expect("a centre");
            (law.mode.clone(), center.clone())
        }
    };
    let spread = hessian.diag().mapv(|curvature| curvature.sqrt().recip());
    let slopes = |active: &Array1<f64>| {
        let beta = gauge.t_full.dot(active) + &gauge.affine_shift;
        let mut gradient = Array1::zeros(beta.len());
        let density = log_density(&beta, &mut gradient);
        assert!(density.is_some(), "{name}: no density near the mode, at {beta}");
        gauge.t_full.t().dot(&gradient)
    };
    let slope_error = (slopes(&mode) - hessian.dot(&(&center - &mode))) * &spread;
    assert!(
        slope_error.iter().all(|error| error.abs() < 1e-3),
        "{name}: the slopes at the mode are off by {slope_error:.2e}"
    );
    for j in 0..mode.len() {
        let step = 1e-3 * spread[j];
        let [mut ahead, mut behind] = [mode.clone(), mode.clone()];
        ahead[j] += step;
        behind[j] -= step;
        let column = (slopes(&behind) - slopes(&ahead)) / (2.0 * step);
        for i in 0..mode.len() {
            let error = (column[i] - hessian[[i, j]]) * spread[i] * spread[j];
            assert!(
                error.abs() < 1e-3,
                "{name}: curvature [{i}, {j}] is off by {error:.2e}"
            );
        }
    }
}
