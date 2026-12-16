//! Central posterior bands of the survival surfaces (gam#3560): each band is the pair of
//! quantiles `(1 ∓ level)/2` of the posterior law the published mean integrates, never
//! `mean ± z·sd` clamped to the surface's range. [`super::predict_survival_with_band`] and
//! [`super::predict_competing_risks_with_band`] publish them; this module forms them.
//!
//! - The exact anchored marginal-slope rule inverts the bivariate Gaussian law of its primaries
//!   ([`probit_survival_band`]).
//! - The sigma-point rule carries each marginal-slope cell's probit index at its posterior mean
//!   and standard deviation and publishes the image of the index's interval
//!   ([`SurvivalIndexCell`]).
//! - A cone-truncated location-scale posterior is a mixture over its joint rule's nodes, and its
//!   band is that mixture's certified central interval
//!   ([`location_scale_truncated_surface_band`]).
//! - The transformation and Weibull bands, single-event and competing-risks, come from
//!   [`super::log_hazard`].

use super::*;

/// The central interval of the marginal-slope survival `S = Φ(−η(x₀, x₁))` for
/// `(x₀, x₁) ~ N(mu, cov)` at `level` (gam#3560). It is taken on the index `η`
/// and carried through the decreasing `S = Φ(−η)`, which maps the index's
/// quantiles onto the survival's in reverse order and keeps both ends resolved
/// where `S` is within rounding of a rail.
pub(super) fn probit_survival_band(
    quadctx: &gam_solve::quadrature::QuadratureContext,
    mu: [f64; 2],
    cov: [[f64; 2]; 2],
    level: f64,
    index: impl Fn(f64, f64) -> Result<f64, String>,
) -> Result<(f64, f64), String> {
    let (eta_low, eta_high) = bivariate_central_interval(quadctx, mu, cov, level, index)?;
    Ok((probit_survival(eta_high), probit_survival(eta_low)))
}

/// The central interval of `g(x₀, x₁)` for `(x₀, x₁) ~ N(mu, cov)` at `level`,
/// on the support [`gam_solve::quadrature::normal_expectation_2d_projected_result`]
/// integrates the same law over (gam#3560): the two-coordinate rule on the
/// plane, the one-coordinate rule along the major axis of a rank-one
/// covariance, and the point at a point mass. So a band and the mean beside it
/// describe one law.
pub(super) fn bivariate_central_interval(
    quadctx: &gam_solve::quadrature::QuadratureContext,
    mu: [f64; 2],
    cov: [[f64; 2]; 2],
    level: f64,
    g: impl Fn(f64, f64) -> Result<f64, String>,
) -> Result<(f64, f64), String> {
    let interval = match gam_solve::quadrature::BivariateNormalSupport::of(cov) {
        gam_solve::quadrature::BivariateNormalSupport::Plane => {
            gam_solve::quadrature::central_response_interval_on_a_monotone_axis::<2, _, String>(
                quadctx,
                mu,
                cov,
                21,
                level,
                |x| g(x[0], x[1]),
            )?
        }
        gam_solve::quadrature::BivariateNormalSupport::Axis { axis, variance } => {
            gam_solve::quadrature::central_response_interval::<1, _, String>(
                quadctx,
                [0.0],
                [[variance]],
                0,
                21,
                level,
                |t| g(mu[0] + axis[0] * t[0], mu[1] + axis[1] * t[0]),
            )?
        }
        gam_solve::quadrature::BivariateNormalSupport::Point => None,
    };
    match interval {
        Some(interval) => Ok(interval),
        None => {
            let value = g(mu[0], mu[1])?;
            Ok((value, value))
        }
    }
}

/// `S = Φ(−η)`, the marginal-slope survival at index `η`, from the stable
/// signed-probit log-CDF.
pub(super) fn probit_survival(eta: f64) -> f64 {
    signed_probit_logcdf_and_mills_ratio(-eta).0.exp()
}

/// The probit index `η` of a marginal-slope survival cell `S = Φ(−η)`, read back
/// from its cumulative hazard so that it keeps the resolution `H` carries in
/// either tail; `None` at a rail, `H = 0` (`S = 1`) or `H = ∞` (`S = 0`).
pub(super) fn probit_index(cumulative_hazard: f64) -> Result<Option<f64>, SurvivalPredictError> {
    if cumulative_hazard == 0.0 || cumulative_hazard == f64::INFINITY {
        return Ok(None);
    }
    if !(cumulative_hazard.is_finite() && cumulative_hazard > 0.0) {
        return Err(SurvivalPredictError::NumericalFailure {
            reason: format!(
                "survival band index needs a cumulative hazard in [0, ∞]; got {cumulative_hazard}"
            ),
        });
    }
    // `log Φ(−η) = −H`, so `−η` is the normal quantile of log-CDF `−H`.
    Ok(Some(
        -gam_math::probability::standard_normal_quantile_from_log_cdf(-cumulative_hazard)?,
    ))
}

/// One cell's index over the sigma-point nodes: the moments of the nodes whose
/// index is finite, and whether any node sat at either rail.
#[derive(Clone, Copy, Debug)]
pub(super) struct SurvivalIndexCell {
    pub(super) moment: PosteriorMoment,
    pub(super) resolved: bool,
    pub(super) at_one: bool,
    pub(super) at_zero: bool,
}

impl SurvivalIndexCell {
    pub(super) const EMPTY: Self = Self {
        moment: PosteriorMoment::EMPTY,
        resolved: false,
        at_one: false,
        at_zero: false,
    };

    /// The central interval of the cell's survival at the normal quantile `z`:
    /// the image of the index's interval, or the rail every node sat at. A cell
    /// whose nodes are split between a rail and finite indices has an atom at
    /// the rail that no normal law of the index carries, and it is refused.
    pub(super) fn band(
        self,
        z: f64,
        cell: (usize, usize),
    ) -> Result<(f64, f64), SurvivalPredictError> {
        match (self.resolved, self.at_one, self.at_zero) {
            (true, false, false) => {
                let (mean, variance) = (self.moment.mean(), self.moment.variance());
                if !(mean.is_finite() && variance.is_finite()) {
                    return Err(SurvivalPredictError::NumericalFailure {
                        reason: format!(
                            "survival band index moments are not finite at row {}, time column {}: \
                             mean={mean}, variance={variance}",
                            cell.0, cell.1
                        ),
                    });
                }
                let spread = z * variance.sqrt();
                Ok((probit_survival(mean + spread), probit_survival(mean - spread)))
            }
            (false, true, false) => Ok((1.0, 1.0)),
            (false, false, true) => Ok((0.0, 0.0)),
            _ => Err(SurvivalPredictError::NumericalFailure {
                reason: format!(
                    "survival band at row {}, time column {}: some posterior nodes put the survival \
                     at a rail and others inside (0, 1), so the index has an atom no normal law \
                     carries and the band is not the image of an index interval (gam#3560)",
                    cell.0, cell.1
                ),
            }),
        }
    }
}

/// Central posterior intervals of the competing-risks surfaces (gam#3560): per
/// cell, the quantiles `(1 ∓ level)/2` of the surface's posterior law, not
/// `mean ± z·sd` clamped to the surface's range.
///
/// Each is read off the coefficient posterior itself. `H_k(t) = exp(w_k(t))`
/// and `S_k = exp(−H_k)` are monotone in one linear projection of the
/// coefficients; the hazard, the overall survival and the cumulative incidence
/// `CIF_k(t) = ∫_0^t h_k(u)·S(u) du`, which reads every cause's whole curve,
/// are evaluated at the nodes of the posterior's certified rule
/// ([`crate::coefficient_law::CoefficientLaw`]).
#[derive(Clone, Debug)]
pub struct CompetingRisksBands {
    pub hazard_lower: Vec<Array2<f64>>,
    pub hazard_upper: Vec<Array2<f64>>,
    pub survival_lower: Vec<Array2<f64>>,
    pub survival_upper: Vec<Array2<f64>>,
    pub cumulative_hazard_lower: Vec<Array2<f64>>,
    pub cumulative_hazard_upper: Vec<Array2<f64>>,
    pub cif_lower: Vec<Array2<f64>>,
    pub cif_upper: Vec<Array2<f64>>,
    pub overall_survival_lower: Array2<f64>,
    pub overall_survival_upper: Array2<f64>,
}

impl CompetingRisksBands {
    /// The bands of the state at the time origin, where no event has happened
    /// under any coefficient vector.
    pub(super) fn origin(causes: usize, rows: usize, columns: usize) -> Self {
        let zeros = || vec![Array2::<f64>::zeros((rows, columns)); causes];
        let ones = || vec![Array2::<f64>::ones((rows, columns)); causes];
        Self {
            hazard_lower: zeros(),
            hazard_upper: zeros(),
            survival_lower: ones(),
            survival_upper: ones(),
            cumulative_hazard_lower: zeros(),
            cumulative_hazard_upper: zeros(),
            cif_lower: zeros(),
            cif_upper: zeros(),
            overall_survival_lower: Array2::ones((rows, columns)),
            overall_survival_upper: Array2::ones((rows, columns)),
        }
    }

    /// Record one cell's cumulative-hazard interval, and the survival interval
    /// that is its image under the decreasing `S = exp(−H)`.
    pub(super) fn set_cumulative_hazard(
        &mut self,
        cause: usize,
        cell: [usize; 2],
        (lower, upper): (f64, f64),
    ) {
        self.cumulative_hazard_lower[cause][cell] = lower;
        self.cumulative_hazard_upper[cause][cell] = upper;
        self.survival_lower[cause][cell] = (-upper).exp();
        self.survival_upper[cause][cell] = (-lower).exp();
    }
}

/// The central survival band of every published location-scale cell under the
/// truncated law (gam#3560): the flattened prediction input's rows are the
/// cells, and each row's band is the certified central interval of its index
/// mixture ([`crate::survival::location_scale::truncated_survival_response_bands`]).
/// A cell at the time origin is `S = 1` under every coefficient vector, so its
/// band is that point.
pub(super) fn location_scale_truncated_surface_band(
    pred_input: &crate::survival::location_scale::SurvivalLocationScalePredictInput,
    fit: &UnifiedFitResult,
    covariance_mode: SurvivalPredictionCovarianceMode,
    level: f64,
    surface_cells: &[(usize, usize, usize)],
    n_rows: usize,
    t_cols: usize,
) -> Result<Array2<(f64, f64)>, String> {
    let covariance = select_survival_prediction_covariance(
        fit.beta_covariance(),
        fit.beta_covariance_corrected(),
        covariance_mode,
    )
    .map_err(String::from)?;
    let x_threshold_dense = pred_input.x_threshold.to_dense_arc();
    let x_log_sigma_dense = pred_input.x_log_sigma.to_dense_arc();
    let (lower, upper) = crate::survival::location_scale::truncated_survival_response_bands(
        pred_input,
        fit,
        covariance,
        &x_threshold_dense,
        &x_log_sigma_dense,
        level,
    )?
    .ok_or_else(|| {
        "survival location-scale band: the truncated posterior's covariance retains no \
         constraint row"
            .to_string()
    })?;
    let mut band = Array2::from_elem((n_rows, t_cols), (1.0, 1.0));
    for &(row, time, k) in surface_cells {
        band[[row, time]] = (lower[k], upper[k]);
    }
    Ok(band)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The old band this issue retires, `mean ± z·sd` clamped to the surface's
    /// range, kept here only as the control the new bands are compared with.
    fn clamped_symmetric_band(moment: PosteriorMoment, z: f64, range: (f64, f64)) -> (f64, f64) {
        let spread = z * moment.variance().sqrt();
        (
            (moment.mean() - spread).clamp(range.0, range.1),
            (moment.mean() + spread).clamp(range.0, range.1),
        )
    }

    /// A band on a response that saturates at a rail: inside the open range,
    /// around its mean, skewed away from the rail the response is near, and
    /// different from the clamped symmetric band, whose clamp binds at that rail
    /// in the regimes these tests pick (the control that the regime is one where
    /// the old band was wrong).
    fn assert_skewed_band_against_clamp(
        band: (f64, f64),
        moment: PosteriorMoment,
        z: f64,
        range: (f64, f64),
        near_upper_rail: bool,
        label: &str,
    ) {
        let (lower, upper) = band;
        let mean = moment.mean();
        let (clamped_lower, clamped_upper) = clamped_symmetric_band(moment, z, range);
        assert!(
            lower < mean && mean < upper,
            "{label}: band ({lower}, {upper}) does not contain its mean {mean}"
        );
        assert!(
            range.0 < lower && upper < range.1,
            "{label}: band ({lower}, {upper}) reaches a rail of {range:?}"
        );
        if near_upper_rail {
            assert_eq!(
                clamped_upper, range.1,
                "{label}: control — the clamped band's upper end must bind at the rail here"
            );
            assert!(
                upper - mean < mean - lower,
                "{label}: near the upper rail the band must reach further below its mean \
                 than above it: ({lower}, {mean}, {upper})"
            );
        } else {
            assert_eq!(
                clamped_lower, range.0,
                "{label}: control — the clamped band's lower end must bind at the rail here"
            );
            assert!(
                upper - mean > mean - lower,
                "{label}: near the lower rail the band must reach further above its mean \
                 than below it: ({lower}, {mean}, {upper})"
            );
        }
        assert!(
            (lower, upper) != (clamped_lower, clamped_upper),
            "{label}: the central band must not be the clamped symmetric one"
        );
    }

    /// gam#3560: the exact-anchor marginal-slope band is the central interval
    /// of `S = Φ(−η(q, b))` over the Gaussian law of the primaries the posterior
    /// mean integrates. `η = q + b` has unit variance here, at a high-survival
    /// index (`S ≈ Φ(2.5)`) and a low-survival one (`S ≈ Φ(−2.5)`), where `Φ`
    /// is curved and the old band clamped.
    #[test]
    fn marginal_slope_survival_band_is_the_central_interval_not_the_clamped_one_3560() {
        let quadctx = gam_solve::quadrature::QuadratureContext::new();
        let level = 0.95;
        let z = gam_math::probability::standard_normal_quantile(0.5 + 0.5 * level)
            .expect("normal quantile");
        let cov = [[0.5, 0.1], [0.1, 0.3]];
        for (eta_mean, near_upper_rail) in [(-2.5, true), (2.5, false)] {
            let mu = [eta_mean, 0.0];
            let band = probit_survival_band(&quadctx, mu, cov, level, |q, b| Ok(q + b))
                .expect("marginal-slope band");
            let moment = gam_solve::quadrature::normal_expectation_2d_projected_result(
                &quadctx,
                mu,
                cov,
                |q, b| -> Result<PosteriorMoment, String> {
                    Ok(PosteriorMoment::point(probit_survival(q + b)))
                },
            )
            .expect("marginal-slope moments");
            assert_skewed_band_against_clamp(
                band,
                moment,
                z,
                (0.0, 1.0),
                near_upper_rail,
                &format!("marginal slope at eta {eta_mean}"),
            );
        }
    }

    /// gam#3560: on the sigma-point rule the survival band is the image of the
    /// index interval under the decreasing survival map, read from the nodes'
    /// cumulative hazards. A cell every node puts at `S = 1` is that point, and a
    /// cell split between the rail and the interior is refused by name.
    #[test]
    fn sigma_point_survival_band_is_the_image_of_the_index_interval_3560() {
        let level = 0.95;
        let z = gam_math::probability::standard_normal_quantile(0.5 + 0.5 * level)
            .expect("normal quantile");
        for (eta_mean, near_upper_rail) in [(-2.5, true), (2.5, false)] {
            let mut cell = SurvivalIndexCell::EMPTY;
            let mut survival = PosteriorMoment::EMPTY;
            for eta in [eta_mean - 1.0, eta_mean + 1.0] {
                let cumulative_hazard = -signed_probit_logcdf_and_mills_ratio(-eta).0;
                let value = probit_index(cumulative_hazard)
                    .expect("index")
                    .expect("an interior survival has a finite index");
                cell.moment.merge(0.5, PosteriorMoment::point(value));
                cell.resolved = true;
                survival.merge(0.5, PosteriorMoment::point(probit_survival(eta)));
            }
            let band = cell.band(z, (0, 0)).expect("sigma-point band");
            assert_skewed_band_against_clamp(
                band,
                survival,
                z,
                (0.0, 1.0),
                near_upper_rail,
                &format!("sigma point at eta {eta_mean}"),
            );
        }
        let origin = SurvivalIndexCell {
            at_one: true,
            ..SurvivalIndexCell::EMPTY
        };
        assert_eq!(
            origin
                .band(z, (0, 0))
                .expect("a point mass at S = 1"),
            (1.0, 1.0)
        );
        let split = SurvivalIndexCell {
            resolved: true,
            at_one: true,
            ..SurvivalIndexCell::EMPTY
        };
        assert!(
            split
                .band(z, (0, 0))
                .is_err(),
            "a cell split between the rail and the interior has no normal index law"
        );
    }
}
