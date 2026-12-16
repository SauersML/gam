//! The centre of a curved-link fit's posterior.
//!
//! The mode of a skewed posterior is not its mean: with one event in forty-eight, a mean response
//! averaged over a normal at the mode is half again too large. The gradient of a log posterior
//! has mean zero under that posterior. With the normal `N(m, Σ)` in its place, `Σ` the covariance
//! at the mode, this reads
//!
//! ```text
//! Xᵀ E[u(η)] = S·m,    η_i ~ N(x_iᵀm + o_i, x_iᵀΣx_i),
//! ```
//!
//! `u` the score of a row, and determines `m`: the centre of the normal nearest to the posterior
//! among those with covariance `Σ`. Under a canonical link and an unpenalized intercept the
//! averaged means then add up to the response exactly.

use super::inference::{AcceptedFit, ModeFactors};
use super::*;
use crate::model_types::PosteriorCenter;
use gam_linalg::matrix::DenseDesignOperator;
use gam_math::probability::normal_pdf;
use gam_problem::EtaFeasibility;

/// A step this short against the posterior's own spread ends the iteration.
const SETTLED: f64 = 1e-3;

/// The widest linear predictor averaged over, in its own units: a mean known to no better than a
/// factor `e⁸ ≈ 3000` either way is not known.
const WIDEST: f64 = 8.0;

/// Where the posterior of an unconstrained fit with a curved mean is centred, `conditional` its
/// covariance where the fit formed one.
pub(super) fn posterior_center(
    fit: &AcceptedFit<'_, '_>,
    factors: &ModeFactors<'_>,
    conditional: Option<&Array2<f64>>,
    covariance_scale: f64,
) -> PosteriorCenter {
    let state = fit.state;
    let found = row_spreads(fit, factors, conditional, covariance_scale)
        .map_err(|error| error.to_string())
        .and_then(|spread| {
            let widest = spread.iter().copied().fold(0.0, f64::max);
            if !(widest <= WIDEST) {
                return Err(format!(
                    "the linear predictor of a training row has a posterior standard deviation of \
                     {widest:.3}"
                ));
            }
            shift_from_mode(fit, factors, spread, covariance_scale)
        });
    match found {
        Ok(shift) => PosteriorCenter::Shifted(shift),
        Err(reason) => PosteriorCenter::NotFound(format!(
            "no posterior mean can be computed from {}: {reason}",
            evidence(&fit.pirls.likelihood.spec.response, state.y, state.weights)
        )),
    }
}

/// What the data of a fit amount to, in the unit that limits it.
fn evidence(response: &ResponseFamily, y: ArrayView1<'_, f64>, w: ArrayView1<'_, f64>) -> String {
    let rows = w.iter().filter(|&&weight| weight > 0.0).count();
    let total = y.dot(&w);
    let events = match response {
        ResponseFamily::Binomial => total.min(w.sum() - total),
        ResponseFamily::Poisson | ResponseFamily::NegativeBinomial { .. } => total,
        _ => return format!("{rows} rows"),
    };
    let noun = if events == 1.0 { "event" } else { "events" };
    format!("{} {noun} in {rows} rows", (1e3 * events).round() / 1e3)
}

/// The posterior standard deviation of every training row's linear predictor, zero for a row
/// without weight.
fn row_spreads(
    fit: &AcceptedFit<'_, '_>,
    factors: &ModeFactors<'_>,
    conditional: Option<&Array2<f64>>,
    covariance_scale: f64,
) -> Result<Array1<f64>, EstimationError> {
    let x = fit.state.x();
    let mut variance = match conditional {
        Some(covariance) => DenseDesignOperator::quadratic_form_diag(x, covariance)
            .map_err(EstimationError::InvalidInput)?,
        None => {
            let (rows, columns) = (x.nrows(), x.ncols());
            let mut variance = Array1::zeros(rows);
            let chunk = gam_runtime::resource::prediction_chunk_rows(columns, 1, rows);
            for start in (0..rows).step_by(chunk) {
                let end = (start + chunk).min(rows);
                let block = x
                    .try_row_chunk(start..end)
                    .map_err(|error| EstimationError::InvalidInput(error.to_string()))?
                    .dot(&fit.pirls.reparam_result.qs);
                let solved = factors.transformed.certified_solve(
                    &fit.pirls.stabilizedhessian_transformed,
                    &block.t().to_owned(),
                    "posterior spread of the training rows",
                )?;
                variance
                    .slice_mut(s![start..end])
                    .assign(&((block * solved.t()).sum_axis(Axis(1)) * covariance_scale));
            }
            variance
        }
    };
    variance.zip_mut_with(&fit.state.weights, |variance, &weight| {
        *variance = if weight > 0.0 { variance.max(0.0).sqrt() } else { 0.0 };
    });
    Ok(variance)
}

/// The centre less the mode, in the basis of the fit's design.
fn shift_from_mode(
    fit: &AcceptedFit<'_, '_>,
    factors: &ModeFactors<'_>,
    spread: Array1<f64>,
    covariance_scale: f64,
) -> Result<Array1<f64>, String> {
    let (state, pirls) = (fit.state, fit.pirls);
    let (x, qs) = (state.x(), &pirls.reparam_result.qs);
    let root = &pirls.reparam_result.e_transformed;
    let link = state.runtime_inverse_link();
    let score = |eta: &Array1<f64>| {
        let (weights, response) =
            pirls::working_rows(state.y, eta, state.weights, &pirls.likelihood, &link)?;
        Ok(weights * (response - eta))
    };
    let mode = pirls.final_eta.to_owned();
    // The mode's own gradient is zero, so only the change of each score enters.
    let at_mode = score(&mode).map_err(|error: EstimationError| error.to_string())?;
    let law = RowLaw::new(spread, pirls.likelihood.spec.eta_feasibility());
    let shift = shift_to_center(
        qs.ncols(),
        |shift| {
            let center = &mode + &x.dot(&qs.dot(shift));
            let change = law.average(&center, &score)? - &at_mode;
            let gradient = qs.t().dot(&x.transpose_vector_multiply(&change));
            Ok((gradient - root.t().dot(&root.dot(shift))) / covariance_scale)
        },
        |gradient| {
            let solved = factors.transformed.certified_solve(
                &pirls.stabilizedhessian_transformed,
                &gradient.clone().insert_axis(Axis(1)),
                "posterior centre",
            )?;
            Ok(&solved.column(0) * covariance_scale)
        },
    )?;
    Ok(qs.dot(&shift))
}

/// The displacement at which `gradient`, that of the averaged log posterior, vanishes, found by
/// steps of the `covariance` at the mode.
///
/// The averaged curvature can be many times the mode's, where a level has no events, or a fraction
/// of it. The length of a step is therefore the inverse curvature that the one before it showed.
/// Where the averaged log posterior is concave a step that is short enough always closes in, so a
/// centre that exists is found. No step is longer than one posterior spread, so none moves a
/// row's linear predictor by more than its own spread: a level without events would otherwise
/// carry the others to where their scores no longer change.
fn shift_to_center(
    coefficients: usize,
    gradient: impl Fn(&Array1<f64>) -> Result<Array1<f64>, EstimationError>,
    covariance: impl Fn(&Array1<f64>) -> Result<Array1<f64>, EstimationError>,
) -> Result<Array1<f64>, String> {
    let step_at = |shift: &Array1<f64>| {
        let gradient = gradient(shift)?;
        let step = covariance(&gradient)?;
        let square = gradient.dot(&step);
        if !square.is_finite() {
            crate::bail_invalid_estim!("the averaged log posterior is not finite");
        }
        Ok((gradient, step, square.max(0.0).sqrt()))
    };
    let mut shift = Array1::<f64>::zeros(coefficients);
    let (mut slope, mut step, mut distance) =
        step_at(&shift).map_err(|error: EstimationError| error.to_string())?;
    let mut length = 1.0_f64;
    while distance > SETTLED {
        length = length.min(1.0 / distance);
        let trial = &shift + &(&step * length);
        match step_at(&trial) {
            Ok((next_slope, next_step, left)) if left < distance => {
                let kept = slope.dot(&next_step);
                let lost = distance * distance - kept;
                let change = lost - kept + left * left;
                if lost > 0.0 && change > 0.0 {
                    length *= lost / change;
                }
                (shift, slope, step, distance) = (trial, next_slope, next_step, left);
            }
            refused if length * distance < SETTLED * SETTLED => {
                return Err(match refused {
                    Ok(_) => "the averaged log posterior has no maximum near the mode".to_string(),
                    Err(error) => error.to_string(),
                });
            }
            _ => length *= 0.5,
        }
    }
    Ok(shift + step * length)
}

/// The posterior law of every row's linear predictor around a centre, as nodes at which all rows
/// are evaluated together: the normal one, or the half-line law a prediction averages over
/// ([`gam_math::half_line_normal`]) where the link has a wall at `η = 0`.
struct RowLaw {
    spread: Array1<f64>,
    feasibility: EtaFeasibility,
    /// The distance between two nodes, in standard deviations.
    step: f64,
    /// The nodes on either side of the centre.
    side: i32,
}

impl RowLaw {
    /// The trapezoidal rule. Nodes a standard deviation apart give a smooth average eight digits.
    /// A mean bends over one or two units of `η`, which the nodes of a wide row must resolve, and
    /// a wall cuts the law off within a standard deviation.
    fn new(spread: Array1<f64>, feasibility: EtaFeasibility) -> Self {
        let widest = spread.iter().copied().fold(0.0, f64::max);
        let finest = match feasibility {
            EtaFeasibility::Unrestricted => 1.0,
            EtaFeasibility::Positive | EtaFeasibility::Negative => 0.25,
        };
        let step = f64::min(finest, 1.5 / widest);
        // Under `e^η` the mass moves out by the spread itself.
        let side = ((4.5 + widest) / step).ceil() as i32;
        Self {
            spread,
            feasibility,
            step,
            side,
        }
    }

    /// `E[value(η)]` at every row.
    fn average(
        &self,
        center: &Array1<f64>,
        value: impl Fn(&Array1<f64>) -> Result<Array1<f64>, EstimationError>,
    ) -> Result<Array1<f64>, EstimationError> {
        let inward = match self.feasibility {
            EtaFeasibility::Unrestricted | EtaFeasibility::Positive => 1.0,
            EtaFeasibility::Negative => -1.0,
        };
        let walled = self.feasibility != EtaFeasibility::Unrestricted;
        if walled && center.iter().any(|&eta| inward * eta <= 0.0) {
            crate::bail_invalid_estim!("a linear predictor leaves the domain of the link");
        }
        let reach = self.step * f64::from(self.side);
        let mut total = Array1::<f64>::zeros(center.len());
        let mut mass = total.clone();
        for node in -self.side..=self.side {
            let mut eta = center.clone();
            let mut weight = Array1::<f64>::zeros(center.len());
            ndarray::Zip::from(&mut eta)
                .and(&mut weight)
                .and(&self.spread)
                .par_for_each(|eta, weight, &spread| {
                    let wall = if walled { inward * *eta / spread } else { f64::INFINITY };
                    let mut z = self.step * f64::from(node);
                    if wall < reach {
                        // Midway between two nodes, the rule keeps its order at the wall.
                        z += self.step * (0.5 - wall / self.step).rem_euclid(1.0);
                    }
                    let room = wall + z;
                    if room > 0.0 {
                        *weight = -(-2.0 * wall * room).exp_m1() * normal_pdf(z);
                        *eta += inward * spread * z;
                    }
                });
            total += &(value(&eta)? * &weight);
            mass += &weight;
        }
        Ok(total / mass)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_linalg::faer_ndarray::FaerCholesky;
    use ndarray::array;

    fn row(value: f64) -> Array1<f64> {
        array![value]
    }

    /// Intercept-only fits whose posterior is known: the mean response averaged over it is the
    /// mean of the data, for a flat prior on `η`.
    #[test]
    fn an_intercept_reproduces_the_mean_response() {
        // One event in forty-eight, and three counts in ten rows.
        for (rows, mean, logit) in [(48.0, 1.0 / 48.0, true), (10.0, 0.3, false)] {
            let inverse_link = |eta: f64| {
                if logit { 1.0 / (1.0 + (-eta).exp()) } else { eta.exp() }
            };
            let (mode, variance) = if logit {
                (f64::ln(mean / (1.0 - mean)), 1.0 / (rows * mean * (1.0 - mean)))
            } else {
                (f64::ln(mean), 1.0 / (rows * mean))
            };
            let law = RowLaw::new(row(variance.sqrt()), EtaFeasibility::Unrestricted);
            let averaged = |shift: f64| {
                law.average(&row(mode + shift), |eta| Ok(eta.mapv(inverse_link)))
                    .expect("an average")[0]
            };
            let shift = shift_to_center(
                1,
                |shift| Ok(row(rows * (mean - averaged(shift[0])))),
                |gradient| Ok(gradient * variance),
            )
            .expect("a centre");
            let predicted = averaged(shift[0]);
            assert!((predicted / mean - 1.0).abs() < 1e-3, "{predicted} against {mean}");
            assert!(averaged(0.0) > 1.1 * mean, "at the mode the average is too large");
        }
    }

    /// Whole steps of the mode's covariance overshoot from twice its curvature on.
    #[test]
    fn a_centre_is_found_at_any_curvature_and_refused_without_one() {
        let steps = |curvature: f64| {
            shift_to_center(1, |at| Ok(at.mapv(|at| 0.5 - curvature * at)), |step| Ok(step.clone()))
        };
        for curvature in [0.01, 1.8, 3.0, 1e4] {
            let shift = steps(curvature).expect("a centre")[0];
            assert!((shift * curvature / 0.5 - 1.0).abs() < 1e-2, "{shift} at {curvature}");
        }
        let reason = steps(0.0).expect_err("no centre");
        assert!(reason.contains("no maximum"), "{reason}");
    }

    /// Two levels around a free intercept, 2 events in 100 rows and none in 5, under a normal prior of
    /// deviation 5 on each. At the mode the level without events averages 266, at the centre 0.039,
    /// and its first step is thousands of spreads long.
    #[test]
    fn a_level_without_events_has_a_centre_beside_one_with_events() {
        let x = array![[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]];
        let (rows, events) = (array![100.0, 5.0], array![2.0, 0.0]);
        let prior = array![0.0, 0.04, 0.04];
        let slope = |at: &Array1<f64>, mean: &Array1<f64>| {
            x.t().dot(&(&events - &(&rows * mean))) - &prior * at
        };
        let mut mode = array![-4.0, 0.0, 0.0];
        let mut covariance = Array2::<f64>::eye(3);
        for _ in 0..30 {
            let mean = x.dot(&mode).mapv(f64::exp);
            let curvature =
                x.t().dot(&Array2::from_diag(&(&rows * &mean)).dot(&x)) + Array2::from_diag(&prior);
            covariance = curvature
                .cholesky(faer::Side::Lower)
                .expect("a positive definite curvature")
                .solve_mat(&Array2::eye(3));
            mode = &mode + &covariance.dot(&slope(&mode, &mean));
        }
        let law = RowLaw::new(x.dot(&covariance).dot(&x.t()).diag().mapv(f64::sqrt), EtaFeasibility::Unrestricted);
        let averaged = |shift: &Array1<f64>| {
            law.average(&x.dot(&(&mode + shift)), |eta| Ok(eta.mapv(f64::exp)))
        };
        let shift = shift_to_center(
            3,
            |shift| Ok(slope(&(&mode + shift), &averaged(shift)?)),
            |gradient| Ok(covariance.dot(gradient)),
        )
        .expect("a centre");
        let at_mode = averaged(&Array1::zeros(3)).expect("an average");
        assert!(at_mode[1] > 100.0, "{at_mode}");
        let found = averaged(&shift).expect("an average");
        for (found, wanted) in found.iter().zip([0.01804, 0.0391]) {
            assert!((found / wanted - 1.0).abs() < 1e-2, "{found} against {wanted}");
        }
    }

    /// Outside the domain a step is shortened, and it never ends there.
    #[test]
    fn a_step_stays_in_the_domain() {
        // The centre is at 0.9 and the wall at one; the first two whole steps pass it.
        let gradient = |at: &Array1<f64>| {
            if at[0] >= 1.0 {
                crate::bail_invalid_estim!("past the wall");
            }
            Ok(row(0.9 - at[0]))
        };
        let shift = shift_to_center(1, gradient, |step| Ok(step * 1.5)).expect("a centre");
        assert!((shift[0] - 0.9).abs() < SETTLED, "{shift}");
    }

    #[test]
    fn averages_match_their_closed_forms() {
        let spread = array![0.0, 0.1, 1.0, 3.0];
        let center = array![0.4, -2.0, 0.3, 1.0];
        let found = RowLaw::new(spread.clone(), EtaFeasibility::Unrestricted)
            .average(&center, |eta| Ok(eta.mapv(f64::exp)))
            .expect("an average");
        for ((found, center), spread) in found.iter().zip(&center).zip(&spread) {
            let exact = (center + 0.5 * spread * spread).exp();
            assert!((found / exact - 1.0).abs() < 1e-5, "{found} against {exact}");
        }
        // Beside a wall, on either side of it.
        let spread = array![1.0, 1.0, 0.1, 0.0];
        let center = array![0.5, 1.7, 0.9, 2.0];
        for (feasibility, inward) in
            [(EtaFeasibility::Positive, 1.0), (EtaFeasibility::Negative, -1.0)]
        {
            let found = RowLaw::new(spread.clone(), feasibility)
                .average(&(&center * inward), |eta| Ok(eta.mapv(|eta| inward / eta)))
                .expect("an average");
            for ((found, &center), &spread) in found.iter().zip(&center).zip(&spread) {
                let exact = gam_math::half_line_normal::inverse_mean_jet(center, spread)[0];
                assert!((found / exact - 1.0).abs() < 5e-3, "{found} against {exact}");
            }
        }
    }

    #[test]
    fn a_refusal_names_the_events() {
        let y = array![0.0, 1.0, 1.0, 1.0, 5.0];
        let w = array![1.0, 1.0, 1.0, 1.0, 0.0];
        for (response, expected) in [
            (ResponseFamily::Binomial, "1 event in 4 rows"),
            (ResponseFamily::Poisson, "3 events in 4 rows"),
            (ResponseFamily::Gamma, "4 rows"),
        ] {
            assert_eq!(evidence(&response, y.view(), w.view()), expected);
        }
    }
}
