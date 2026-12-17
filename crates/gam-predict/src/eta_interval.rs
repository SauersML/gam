//! The response-scale image of an interval of the linear predictor.

use gam_problem::{EstimationError, EtaFeasibility, InverseLink, LikelihoodSpec, StandardLink};
use ndarray::Array1;

/// The feasible argument set of a response map, with the map's limit at the
/// set's finite boundary.
///
/// A cell whose mean map is defined on a half-line only (`√`, `1/η`, `η^{-1/2}`,
/// identity on a positive family, `exp(η) < 1` for a log-link probability; see
/// [`LikelihoodSpec::eta_feasibility`]) has an η interval that may cross the
/// origin although its point is feasible. The mean band is the image of the
/// feasible part of that interval, so the infeasible part is cut at the
/// boundary and the boundary endpoint takes the map's limit there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum EtaDomain {
    /// The map is defined on every finite argument.
    Unrestricted,
    /// The map is defined on the open half-line `feasibility` (never
    /// [`EtaFeasibility::Unrestricted`]); `boundary_mean` is its limit as the
    /// argument tends to the half-line's finite end `0` from inside.
    HalfLine {
        feasibility: EtaFeasibility,
        boundary_mean: f64,
    },
}

impl EtaDomain {
    /// The feasible argument set of `spec`'s inverse link over its family.
    ///
    /// Every restricted cell changes admissibility at `η = 0`, and the limit
    /// of its inverse link there is read off the link itself: `0` for the
    /// identity and `η²`, `1` for `exp`, and `+∞` for `1/η` and `η^{-1/2}`.
    pub(crate) fn of_spec(spec: &LikelihoodSpec) -> Result<Self, EstimationError> {
        let feasibility = spec.eta_feasibility();
        if feasibility == EtaFeasibility::Unrestricted {
            return Ok(Self::Unrestricted);
        }
        let boundary_mean = match &spec.link {
            InverseLink::Standard(StandardLink::Identity | StandardLink::Sqrt) => 0.0,
            InverseLink::Standard(StandardLink::Log) => 1.0,
            InverseLink::Standard(StandardLink::Inverse | StandardLink::InverseSquared) => {
                f64::INFINITY
            }
            other => {
                return Err(EstimationError::InvalidInput(format!(
                    "response-scale interval: the {} cell restricts η to {feasibility:?} but its \
                     link {other:?} has no boundary limit on record",
                    spec.response.name()
                )));
            }
        };
        Ok(Self::HalfLine {
            feasibility,
            boundary_mean,
        })
    }
}

/// The image of the index interval `[lower, upper]` under a monotone response map, restricted to the
/// map's feasible arguments.
///
/// Every inverse link is monotone on its domain, and a link warp already sits inside `η`, so the
/// image is the span of the two endpoint images. It lies in the map's range, so it lies in the
/// response's support and nothing clamps it (gam#3140). On a half-line an endpoint at or past the
/// boundary is cut there and takes the map's limit, which may be infinite: the image of `(0, u]`
/// under `1/η` is `[1/u, ∞)`. An interval wholly outside the domain has no feasible point, and an
/// image that is not finite inside it is no interval; both are errors.
pub(crate) fn transform_eta_interval<F>(
    eta_lower: &Array1<f64>,
    eta_upper: &Array1<f64>,
    domain: EtaDomain,
    response_map: F,
) -> Result<(Array1<f64>, Array1<f64>), EstimationError>
where
    F: Fn(&Array1<f64>) -> Result<Array1<f64>, EstimationError>,
{
    // A cut endpoint is evaluated at the row's other end, which is feasible, and then replaced by
    // the limit: a half-line has one finite end, so at most one side of a row is cut.
    let (mut lower, mut upper) = (eta_lower.clone(), eta_upper.clone());
    let mut cut = Vec::new();
    if let EtaDomain::HalfLine {
        feasibility,
        boundary_mean,
    } = domain
    {
        let (start, end) = feasibility.interval();
        for (row, (&lo, &hi)) in eta_lower.iter().zip(eta_upper).enumerate() {
            if !(lo <= hi && hi > start && lo < end) {
                return Err(EstimationError::InvalidInput(format!(
                    "response-scale interval: row {row} has the index interval [{lo}, {hi}], \
                     which does not meet the feasible set ({start}, {end}) of the response map"
                )));
            }
            if lo <= start {
                lower[row] = hi;
                cut.push((row, true, boundary_mean));
            }
            if hi >= end {
                upper[row] = lo;
                cut.push((row, false, boundary_mean));
            }
        }
    }
    let (mut lower, mut upper) = (response_map(&lower)?, response_map(&upper)?);
    if let Some(row) =
        (0..lower.len()).find(|&row| !(lower[row].is_finite() && upper[row].is_finite()))
    {
        return Err(EstimationError::InvalidInput(format!(
            "response-scale interval transform produced a non-finite value at row {row}"
        )));
    }
    for (row, at_lower, limit) in cut {
        if at_lower {
            lower[row] = limit;
        } else {
            upper[row] = limit;
        }
    }
    // A decreasing map swaps the ends.
    for (lower, upper) in lower.iter_mut().zip(upper.iter_mut()) {
        if *lower > *upper {
            std::mem::swap(lower, upper);
        }
    }
    Ok((lower, upper))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_problem::ResponseFamily;
    use ndarray::array;

    fn assert_close(found: &Array1<f64>, expected: &Array1<f64>, what: &str) {
        assert_eq!(found.len(), expected.len(), "{what}");
        for (row, (found, expected)) in found.iter().zip(expected).enumerate() {
            assert!((found - expected).abs() < 1e-12, "{what} at row {row}");
        }
    }

    /// The image of a saturated interval stays inside `(0, 1)`, and a decreasing map keeps its ends
    /// in order.
    #[test]
    fn logistic_images_are_ordered_and_inside_the_support() {
        let rising = |e: &Array1<f64>| Ok(e.mapv(|x| 1.0 / (1.0 + (-x).exp())));
        let falling = |e: &Array1<f64>| Ok(e.mapv(|x| 1.0 / (1.0 + x.exp())));
        let (low, high) = (array![0.1, -15.3], array![11.9, 0.3]);
        let domain = EtaDomain::Unrestricted;
        let (lower, upper) = transform_eta_interval(&low, &high, domain, rising).expect("rising");
        assert_close(&lower, &rising(&low).unwrap(), "lower is the image");
        assert_close(&upper, &rising(&high).unwrap(), "upper is the image");
        let (down, up) = transform_eta_interval(&low, &high, domain, falling).expect("falling");
        for row in 0..2 {
            assert!(0.0 < lower[row] && lower[row] < upper[row] && upper[row] < 1.0);
            assert!(0.0 < down[row] && down[row] < up[row] && up[row] < 1.0);
        }
    }

    #[test]
    fn transform_eta_nonfinite_image_is_a_typed_error() {
        let eta_lower = array![0.0_f64];
        let eta_upper = array![800.0_f64];
        let exponential =
            |eta: &Array1<f64>| -> Result<Array1<f64>, EstimationError> { Ok(eta.mapv(f64::exp)) };
        let error =
            transform_eta_interval(&eta_lower, &eta_upper, EtaDomain::Unrestricted, exponential)
                .expect_err("a non-finite transformed interval must not switch estimands");
        assert!(
            error.to_string().contains("non-finite value at row 0"),
            "unexpected error: {error}"
        );
    }

    /// The inverse link's jet refuses a non-positive argument, as the real
    /// reciprocal-power jets do, so a boundary endpoint must never reach it.
    fn reciprocal(e: &Array1<f64>) -> Result<Array1<f64>, EstimationError> {
        if e.iter().any(|&x| x <= 0.0) {
            return Err(EstimationError::InvalidInput(
                "reciprocal evaluated off its half-line".to_string(),
            ));
        }
        Ok(e.mapv(|x| 1.0 / x))
    }

    /// An inverse-link Gamma η interval that crosses the origin is cut at the
    /// boundary: the band is the image `[1/u, ∞)` of its feasible part `(0, u]`,
    /// never a negative mean.
    #[test]
    fn half_line_inverse_link_band_crossing_origin_is_unbounded_above() {
        let domain = EtaDomain::of_spec(&LikelihoodSpec {
            response: ResponseFamily::Gamma,
            link: InverseLink::Standard(StandardLink::Inverse),
        })
        .expect("inverse link has a boundary limit");
        assert_eq!(
            domain,
            EtaDomain::HalfLine {
                feasibility: EtaFeasibility::Positive,
                boundary_mean: f64::INFINITY,
            }
        );
        let (lower, upper) =
            transform_eta_interval(&array![-0.5, 0.5], &array![2.0, 4.0], domain, reciprocal)
                .expect("feasible part of each row is non-empty");
        assert_close(&lower, &array![0.5, 0.25], "lower is 1/u");
        assert_eq!(upper[0], f64::INFINITY);
        assert!((upper[1] - 2.0).abs() < 1e-12);
    }

    /// A log-link probability interval crossing `η = 0` is cut at the boundary,
    /// where `exp(η)` tends to `1`, so the band stays inside `[0, 1]`.
    #[test]
    fn half_line_log_link_probability_band_stops_at_one() {
        let domain = EtaDomain::of_spec(&LikelihoodSpec {
            response: ResponseFamily::Binomial,
            link: InverseLink::Standard(StandardLink::Log),
        })
        .expect("log link has a boundary limit");
        let exp_below_zero = |e: &Array1<f64>| -> Result<Array1<f64>, EstimationError> {
            if e.iter().any(|&x| x >= 0.0) {
                return Err(EstimationError::InvalidInput(
                    "log-link probability evaluated at η ≥ 0".to_string(),
                ));
            }
            Ok(e.mapv(f64::exp))
        };
        let (lower, upper) =
            transform_eta_interval(&array![-0.5], &array![0.3], domain, exp_below_zero)
                .expect("the lower endpoint is feasible");
        assert!((lower[0] - (-0.5_f64).exp()).abs() < 1e-12);
        assert_eq!(upper[0], 1.0);
    }

    /// An interval with no feasible part has no feasible point, which is a
    /// typed error rather than a band.
    #[test]
    fn half_line_interval_outside_the_domain_is_a_typed_error() {
        let domain = EtaDomain::HalfLine {
            feasibility: EtaFeasibility::Positive,
            boundary_mean: f64::INFINITY,
        };
        let error = transform_eta_interval(&array![-3.0], &array![-1.0], domain, reciprocal)
            .expect_err("an infeasible interval has no image");
        assert!(
            error.to_string().contains("does not meet the feasible set"),
            "unexpected error: {error}"
        );
    }
}
