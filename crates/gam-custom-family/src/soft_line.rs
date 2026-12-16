//! The criterion where one inner solution misrepresents the fit: an average over its softest
//! direction.
//!
//! The Laplace criterion `F(β̂) + ½log|H|` falls without bound where two inner solutions meet and
//! the softest curvature of `H` vanishes, and it jumps where the lower of the two changes. For any
//! direction `v` and strength `τ`,
//!
//! `e^{−F(β)} = ∫ √(τ/2π)·exp(−F(β) − ½τ(vᵀβ − c)²) dc`,
//!
//! so the marginal likelihood is an average over the places `c` of ordinary fits, each held near
//! its place by one more penalty. A held fit has a curvature of at least about `τ` along `v`, and
//! its own Laplace criterion `V(c)` is sound. The criterion is `T = −ln ∫ e^{−V} dc − ½ln(τ/2π)`,
//! in the convention of `V`.
//!
//! # Derivatives
//! With weights `w ∝ e^{−V}`, `T_i = E[V_i]` and `T_ij = E[V_ij] − Cov(V_i, V_j)`. They belong to
//! one function only while `v` and `τ` stay the same, so a search holds them from start to end.

use crate::*;
use gam_solve::line_average::{Line, LineError, LinePoint, average_over_line};

/// The line an average runs over, as `vᵀβ = c`.
#[derive(Clone, Debug)]
pub(crate) struct SoftLine {
    /// `v`, over the concatenated coefficients, of length one.
    pub(crate) direction: Array1<f64>,
    /// `τ`.
    pub(crate) strength: f64,
}

/// The criterion at one point of the outer search, with the derivatives that were asked for.
#[derive(Clone, Debug)]
pub(crate) struct Criterion {
    pub(crate) cost: f64,
    /// The parts of `cost`, in the order of the evaluator's own.
    pub(crate) components: [f64; 4],
    pub(crate) gradient: Array1<f64>,
    pub(crate) hessian: Option<Array2<f64>>,
    /// Kept rank of the log-determinant. Fits with different ranks price different criteria.
    pub(crate) rank: Option<usize>,
}

/// A fit held at one place.
pub(crate) struct HeldFit<S> {
    pub(crate) criterion: Criterion,
    pub(crate) coefficients: Array1<f64>,
    /// What the fit at the next place starts from.
    pub(crate) start: S,
}

impl SoftLine {
    /// The average over the line, and the mean of the coefficients, with an error of the criterion
    /// below `resolution`. `centre` and `scale` say where along `vᵀβ` the fit has its weight, and
    /// `reach` holds the places of all inner solutions known. A place without a fit, or fits that
    /// price different criteria, refuse the point.
    pub(crate) fn average<S>(
        &self,
        centre: f64,
        scale: f64,
        reach: [f64; 2],
        resolution: f64,
        mut fit_at: impl FnMut(HeldDirection, Option<&S>) -> Result<HeldFit<S>, CustomFamilyError>,
    ) -> Result<(Criterion, Array1<f64>), CustomFamilyError> {
        let line = Line::Whole { centre, scale, reach };
        let average = average_over_line(line, resolution, |place, neighbour: Option<&LinePoint<HeldFit<S>>>| {
            let held = HeldDirection {
                direction: self.direction.clone(),
                strength: self.strength,
                place,
            };
            let fit = fit_at(held, neighbour.map(|point| &point.carried.start))?;
            Ok(LinePoint {
                cost: fit.criterion.cost,
                mean: Array1::from_elem(1, self.direction.dot(&fit.coefficients)),
                variance: Array1::from_elem(1, self.strength.recip()),
                carried: fit,
            })
        })
        .map_err(refused)?;

        let fits = || average.nodes.iter().map(|node| (node.weight, &node.point.carried));
        let (_, first) = fits().next().expect("an average has nodes");
        let rank = first.criterion.rank;
        if fits().any(|(_, fit)| fit.criterion.rank != rank) {
            return Err(CustomFamilyError::trial_point(
                "the fits held along the softest direction keep different ranks",
            ));
        }
        let mut components = [0.0; 4];
        let mut gradient = Array1::zeros(first.criterion.gradient.len());
        let mut coefficients = Array1::zeros(first.coefficients.len());
        for (weight, fit) in fits() {
            for (total, part) in components.iter_mut().zip(fit.criterion.components) {
                *total += weight * part;
            }
            gradient.scaled_add(weight, &fit.criterion.gradient);
            coefficients.scaled_add(weight, &fit.coefficients);
        }
        let hessian = fits()
            .map(|(weight, fit)| Some((weight, fit.criterion.hessian.as_ref()?, &fit.criterion.gradient)))
            .collect::<Option<Vec<_>>>()
            .map(|parts| {
                let mut total = Array2::zeros((gradient.len(), gradient.len()));
                for (weight, hessian, slope) in parts {
                    total.scaled_add(weight, hessian);
                    let away = slope - &gradient;
                    for (mut row, &offset) in total.rows_mut().into_iter().zip(&away) {
                        row.scaled_add(-weight * offset, &away);
                    }
                }
                total
            });
        let cost = average.cost - 0.5 * (self.strength / std::f64::consts::TAU).ln();
        components[0] += cost - components.iter().sum::<f64>();
        Ok((Criterion { cost, components, gradient, hessian, rank }, coefficients))
    }
}

/// How far the Laplace criterion is off along one direction: `−ln ∫ e^{−r(t)} dt` less the value of
/// the Gaussian with the same `curvature` at 0, for the rise `r` of the objective above its value
/// at the inner solution. It needs values of the objective only, so it tells at the price of a few
/// steps of a line search whether the average is worth its fits.
pub(crate) fn correction_along(
    curvature: f64,
    scale: f64,
    reach: [f64; 2],
    resolution: f64,
    mut rise: impl FnMut(f64) -> Result<f64, CustomFamilyError>,
) -> Result<f64, CustomFamilyError> {
    let line = Line::Whole { centre: 0.0, scale, reach };
    let average = average_over_line(line, resolution, |t, _: Option<&LinePoint<()>>| {
        Ok(LinePoint {
            cost: rise(t)?,
            mean: Array1::zeros(0),
            variance: Array1::zeros(0),
            carried: (),
        })
    })
    .map_err(refused)?;
    Ok(average.cost - 0.5 * (curvature / std::f64::consts::TAU).ln())
}

/// The distance at which the objective has risen by ½ to both sides, to within a factor of two: one
/// standard deviation of a Gaussian. `None` where it never rises. A place without a value counts as
/// risen.
pub(crate) fn one_deviation(guess: f64, rise: impl Fn(f64) -> f64) -> Option<f64> {
    let risen = |distance: f64| !(rise(distance) < 0.5 || rise(-distance) < 0.5);
    let mut distance = guess;
    if risen(distance) {
        while distance > 0.0 && risen(0.5 * distance) {
            distance *= 0.5;
        }
    } else {
        while distance.is_finite() && !risen(distance) {
            distance *= 2.0;
        }
    }
    (distance > 0.0 && distance.is_finite()).then_some(distance)
}

fn refused(error: LineError<CustomFamilyError>) -> CustomFamilyError {
    match error {
        LineError::Point(error) => error,
        error => CustomFamilyError::trial_point(format!("the softest direction has no average: {error}")),
    }
}

#[cfg(test)]
#[path = "soft_line_tests.rs"]
mod soft_line_tests;
