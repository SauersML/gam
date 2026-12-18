//! The parametric baseline's shape θ as outer hyperparameters of the family (#3413).
//!
//! A nonlinear baseline (Weibull, Gompertz, Gompertz–Makeham) enters the likelihood only through
//! the time block's offsets at entry, at exit and of the rate, `offset(θ) = fixed + b(θ)`. So θ moves
//! the values of the three time channels by the partials of `b`, with every design at rest, and the
//! terms of the criterion are those of any [`Motion`] of the channels, with a wiggle or without.

use super::*;
use crate::gamlss::channel_rows::Motion;
use ndarray::Array3;

/// The partials of the baseline's time offsets in its shape, by row.
#[derive(Clone, Debug)]
pub struct SurvivalBaselineThetaTangents {
    /// `∂b/∂θ_k` at entry, one column per shape axis; zero for a row that enters at the origin.
    pub entry: Array2<f64>,
    /// The same at exit.
    pub exit: Array2<f64>,
    /// The same of the rate at exit.
    pub deriv: Array2<f64>,
    /// `∂²b/∂θ_j∂θ_k` at entry, at exit and of the rate.
    pub second: [Array3<f64>; 3],
}

impl SurvivalBaselineThetaTangents {
    pub fn axis_count(&self) -> usize {
        self.exit.ncols()
    }

    /// The partials at entry, at exit and of the rate along the shape axis `axes`, or along two.
    pub(crate) fn along(&self, axes: &[usize]) -> Result<[Array1<f64>; 3], String> {
        let count = self.axis_count();
        match *axes {
            [axis] if axis < count => Ok([&self.entry, &self.exit, &self.deriv]
                .map(|partials| partials.column(axis).to_owned())),
            [i, j] if i.max(j) < count => Ok(self
                .second
                .each_ref()
                .map(|partials| partials.slice(s![.., i, j]).to_owned())),
            _ => Err(SurvivalLocationScaleError::DimensionMismatch {
                reason: format!(
                    "no first or second derivative along the shape axes {axes:?} of a baseline \
                     with {count} shape parameters"
                ),
            }
            .into()),
        }
    }
}

impl SurvivalLocationScaleFamily {
    /// Number of free inverse-link shape parameters, the leading family-owned
    /// hyper axes (#2904). The baseline θ axes follow them.
    pub(crate) fn link_param_axis_count(&self) -> usize {
        self.inverse_link.shape_dim()
    }

    /// The motion of the time channels along one shape axis of the baseline or along two.
    pub(super) fn baseline_motion(&self, axes: &[usize]) -> Result<Motion, String> {
        let tangents = self.baseline_theta_tangents.as_ref().ok_or_else(|| {
            String::from(SurvivalLocationScaleError::InvalidConfiguration {
                reason: format!("the family has no baseline with the shape axes {axes:?}"),
            })
        })?;
        Ok(Motion::of_values(tangents.along(axes)?.into()))
    }
}
