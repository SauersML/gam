//! Coordinates in which the log exposure of a hazard is linear.
//!
//! The log likelihood of a hazard is `Σ δw·(η + ln η′) − G(β)`, with the exposure
//! `G(β) = Σ w·(e^{η(exit)} − e^{η(entry)})`. The events fix `ln G`. When the rows enter late, `G`
//! falls to zero with the rise of the baseline, and the level takes up what it loses. The
//! posterior then keeps its density up to a rise of zero, along a curve on which the level goes to
//! infinity. The curve bends as the inverse square of the rise. A step that suits the rest of the
//! posterior leaves it at once, and chains that never followed it agree with each other.
//!
//! For a point `v₀` let `r(v) = ln G(v) − ln G(v₀) − ∇ln G(v₀)ᵀ(v − v₀)`, and let the coefficients
//! be `v` with `r(v)` taken off the level. A step of the level is the same step of `ln G`, so `r`
//! does not depend on the level. The map therefore keeps volumes, and
//! `ln G(β) = ln G(v₀) + ∇ln G(v₀)ᵀ(v − v₀)`: the curve is straight. To first order the map is the
//! identity at `v₀`, where a Gaussian reference in `β` serves as it is.

use gam_models::survival::{SurvivalPosteriorWorkspace, WorkingModelSurvival};
use ndarray::{Array1, ArrayViewMut1};

/// One hazard's posterior in the coordinates `v`.
pub(crate) struct LinearExposure<'a> {
    hazard: &'a WorkingModelSurvival,
    level: Option<usize>,
    events: f64,
    /// `ln G(β) = origin + slopeᵀv`.
    origin: f64,
    slope: Array1<f64>,
}

impl<'a> LinearExposure<'a> {
    /// The coordinates that agree with the coefficients at `center`. `level` is the column of
    /// ones, which no penalty may hold. Without one they are the coefficients everywhere.
    pub(crate) fn at(
        hazard: &'a WorkingModelSurvival,
        level: Option<usize>,
        center: &Array1<f64>,
    ) -> Result<Self, String> {
        let mut workspace = hazard.posterior_workspace();
        hazard
            .log_posterior_and_gradient(center, &mut workspace, &mut Array1::zeros(center.len()))
            .map_err(|error| format!("the saved survival coefficients: {error}"))?;
        let (exposure, gradient) = workspace.exposure();
        let slope = gradient / exposure;
        let origin = exposure.ln() - slope.dot(center);
        Ok(Self { hazard, level, events: hazard.weighted_events(), origin, slope })
    }

    pub(crate) fn workspace(&self) -> SurvivalPosteriorWorkspace {
        self.hazard.posterior_workspace()
    }

    /// The log posterior at `v` and its gradient in `v`, `None` where there is none.
    pub(crate) fn log_density(
        &self,
        v: &Array1<f64>,
        workspace: &mut SurvivalPosteriorWorkspace,
        gradient: &mut Array1<f64>,
    ) -> Option<f64> {
        let value = self.hazard.log_posterior_and_gradient(v, workspace, gradient).ok()?;
        let Some(level) = self.level else {
            return Some(value);
        };
        let (exposure, exposure_gradient) = workspace.exposure();
        let excess = exposure.ln() - self.origin - self.slope.dot(v);
        // Taking `r` off the level leaves `e^{−r}` of the exposure.
        let lost = -(-excess).exp_m1();
        gradient.scaled_add(lost, exposure_gradient);
        let along = gradient[level];
        gradient.scaled_add(-along / exposure, exposure_gradient);
        gradient.scaled_add(along, &self.slope);
        Some(value + lost * exposure - self.events * excess)
    }

    /// Replace `v` by the coefficients there.
    pub(crate) fn to_coefficients(
        &self,
        mut v: ArrayViewMut1<'_, f64>,
        workspace: &mut SurvivalPosteriorWorkspace,
    ) {
        if let Some(level) = self.level {
            let exposure = self.hazard.exposure(v.view(), workspace);
            v[level] -= exposure.ln() - self.origin - self.slope.dot(&v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_models::survival::{
        PenaltyBlock, PenaltyBlocks, SurvivalBaselineOffsets, SurvivalTimeCovarInputs,
    };
    use ndarray::{Array2, Axis, array};
    use std::sync::Arc;

    /// The density in `v` is the posterior at the coefficients of `v`, whose log exposure is
    /// linear in `v`, and its gradient is the slope of its values, near the centre and at a
    /// shape close to zero alike.
    #[test]
    fn the_density_is_the_posterior_at_the_coefficients() {
        let age_entry = array![0.5, 0.0, 0.3, 0.9, 0.7];
        let age_exit = array![1.4, 0.8, 2.6, 1.7, 3.1];
        let column = |values: Array1<f64>| values.insert_axis(Axis(1));
        let zeros = Array1::<f64>::zeros(5);
        let hazard = WorkingModelSurvival::from_time_and_covariates(
            SurvivalTimeCovarInputs {
                age_entry: age_entry.view(),
                age_exit: age_exit.view(),
                event_target: array![1_u8, 1, 0, 1, 1].view(),
                // The row that enters at the origin has no weight: every other one enters late.
                sampleweight: array![1.0, 0.0, 2.0, 0.5, 1.5].view(),
                time_entry: column(age_entry.mapv(|t| f64::max(t, 0.1).ln())),
                time_exit: column(age_exit.mapv(f64::ln)),
                time_derivative: column(age_exit.mapv(f64::recip)),
                covariates: Arc::new(array![
                    [1.0, 0.3],
                    [1.0, -1.1],
                    [1.0, 0.8],
                    [1.0, 0.1],
                    [1.0, -0.6]
                ]),
            },
            SurvivalBaselineOffsets {
                eta_entry: zeros.view(),
                eta_exit: zeros.view(),
                derivative_exit: zeros.view(),
            },
            PenaltyBlocks::new(vec![PenaltyBlock {
                matrix: Array2::eye(1),
                lambda: 0.7,
                range: 2..3,
                nullspace_dim: 0,
            }]),
        )
        .expect("a hazard");
        let center = array![0.9, -0.4, 0.2];
        let chart = LinearExposure::at(&hazard, Some(1), &center).expect("coordinates");
        let mut workspace = chart.workspace();
        let mut unused = Array1::zeros(3);
        for v in [center.clone(), array![1.6, 0.5, -0.7], array![1e-3, -0.9, 0.4]] {
            let mut beta = v.clone();
            chart.to_coefficients(beta.view_mut(), &mut workspace);
            if v == center {
                assert!((&beta - &center).iter().all(|gap| gap.abs() < 1e-14), "{beta}");
            }
            let expected = hazard
                .log_posterior_and_gradient(&beta, &mut workspace, &mut unused)
                .expect("inside the support");
            let log_exposure = workspace.exposure().0.ln();
            assert!((log_exposure - chart.origin - chart.slope.dot(&v)).abs() < 1e-10);

            let mut gradient = Array1::zeros(3);
            let value = chart.log_density(&v, &mut workspace, &mut gradient).expect("a value");
            assert!((value - expected).abs() < 1e-9, "{value} at {v}, not {expected}");
            for j in 0..3 {
                let step = 1e-3 * v[j].abs();
                let mut at = |sign: f64| {
                    let mut moved = v.clone();
                    moved[j] += sign * step;
                    chart.log_density(&moved, &mut workspace, &mut unused).expect("a value")
                };
                let slope = (at(1.0) - at(-1.0)) / (2.0 * step);
                assert!(
                    (gradient[j] - slope).abs() < 1e-5 * (1.0 + slope.abs()),
                    "coordinate {j} of {v}: gradient {}, slope {slope}",
                    gradient[j]
                );
            }
        }
    }
}
