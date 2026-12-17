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

/// A Newton step this short against the posterior's own spread is the last one.
const SETTLED: f64 = 1e-3;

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
        .and_then(|spread| shift_from_mode(fit, factors, spread, covariance_scale));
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
    let phi = pirls::fixed_glm_dispersion(&pirls.likelihood).map_err(|error| error.to_string())?;
    // The slope of the log likelihood itself: a working response divides by a variance that
    // underflows in the tails, where a node of a wide row lies.
    let score = |eta: &Array1<f64>| {
        let rows = pirls::deviance_eta_rows_with_log_measure_scale(
            state.y,
            eta,
            &pirls.likelihood,
            &link,
            state.weights,
            -phi.ln(),
        )?;
        Ok(rows.into_iter().map(|row| -row.eta_score).collect::<Array1<f64>>())
    };
    let mode = pirls.final_eta.to_owned();
    // The mode's own gradient is zero, so only the change of each score enters.
    let at_mode = score(&mode).map_err(|error: EstimationError| error.to_string())?;
    let family = &pirls.likelihood.spec;
    let law =
        RowLaw::new(spread, PosteriorCenter::widest_averaged(family), family.eta_feasibility())?;
    let weights_at_mode = pirls.finalweights.to_owned();
    let shift = shift_to_center(
        qs.ncols(),
        |shift| {
            let center = &mode + &x.dot(&qs.dot(shift));
            let [mean, slope] = law.averages(&center, &score)?;
            let gradient = qs.t().dot(&x.transpose_vector_multiply(&(mean - &at_mode)));
            let gradient = (gradient - root.t().dot(&root.dot(shift))) / covariance_scale;
            Ok([gradient, law.weights(slope, &weights_at_mode)])
        },
        |weights, way| {
            let rows = x.dot(&qs.dot(way)) * weights;
            let likelihood = qs.t().dot(&x.transpose_vector_multiply(&rows));
            (likelihood + root.t().dot(&root.dot(way))) / covariance_scale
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

/// The displacement at which the gradient of the averaged log posterior vanishes, by Newton's method.
///
/// `averaged` gives that gradient and the weights of its curvature, `curvature` the product of the
/// curvature with a direction, `covariance` that of the inverse curvature at the mode.
///
/// The averaged curvature can be many times the mode's along one direction, where a level has no
/// events, and a fraction of it along another, so each step solves for all of them. It shortens the
/// gradient in every metric, and a step that is short enough is therefore always taken. The first one
/// is no longer than one posterior spread: a level without events would otherwise carry the others to
/// where their scores no longer change. The next may be twice as long as the last.
fn shift_to_center(
    coefficients: usize,
    averaged: impl Fn(&Array1<f64>) -> Result<[Array1<f64>; 2], EstimationError>,
    curvature: impl Fn(&Array1<f64>, &Array1<f64>) -> Array1<f64>,
    covariance: impl Fn(&Array1<f64>) -> Result<Array1<f64>, EstimationError>,
) -> Result<Array1<f64>, String> {
    let look_at = |shift: &Array1<f64>| {
        let [gradient, weights] = averaged(shift)?;
        let solved = covariance(&gradient)?;
        let square = gradient.dot(&solved);
        if !square.is_finite() {
            crate::bail_invalid_estim!("the averaged log posterior is not finite");
        }
        Ok((gradient, weights, solved, square.max(0.0).sqrt()))
    };
    let said = |error: EstimationError| error.to_string();
    let mut shift = Array1::<f64>::zeros(coefficients);
    let (mut gradient, mut weights, mut solved, mut distance) = look_at(&shift).map_err(said)?;
    let mut reach = 1.0_f64;
    loop {
        let NewtonStep { step, width, left } =
            newton_step(gradient, solved, |way| curvature(&weights, way), &covariance).map_err(said)?;
        if width <= SETTLED {
            return Ok(shift + step);
        }
        let mut length = f64::min(1.0, reach / width);
        loop {
            let trial = &shift + &(&step * length);
            match look_at(&trial) {
                // A tenth of what the step would gain on a straight gradient.
                Ok(next) if next.3 < (1.0 - 0.1 * length * (1.0 - left)) * distance => {
                    shift = trial;
                    (gradient, weights, solved, distance) = next;
                    break;
                }
                refused if length * width < SETTLED * SETTLED => {
                    return Err(match refused {
                        Ok(_) => "the averaged log posterior has no maximum near the mode".to_string(),
                        Err(error) => error.to_string(),
                    });
                }
                _ => length *= 0.5,
            }
        }
        reach = f64::max(1.0, 2.0 * length * width);
    }
}

struct NewtonStep {
    step: Array1<f64>,
    /// Its length in posterior spreads at the mode.
    width: f64,
    /// The share of the gradient that it leaves where the curvature stays as it is.
    left: f64,
}

/// The step that `curvature` answers `gradient` with, by conjugate residuals under the mode's
/// `covariance`, `solved` being its product with the gradient. It takes as many of them as there are
/// curvatures that differ from the mode's. Each shortens what is left of the gradient, so the step
/// leads towards the centre wherever they stop.
fn newton_step(
    gradient: Array1<f64>,
    solved: Array1<f64>,
    curvature: impl Fn(&Array1<f64>) -> Array1<f64>,
    covariance: impl Fn(&Array1<f64>) -> Result<Array1<f64>, EstimationError>,
) -> Result<NewtonStep, EstimationError> {
    let whole = gradient.dot(&solved);
    let mut remaining = whole;
    let mut turned = curvature(&solved);
    let mut bend = solved.dot(&turned);
    let mut step = Array1::<f64>::zeros(gradient.len());
    if bend > 0.0 {
        // The images are products with the curvature at the mode, whose inverse is at hand.
        let mut step_image = step.clone();
        let (mut way, mut way_image) = (solved.clone(), gradient.clone());
        let (mut residual, mut solved) = (gradient, solved);
        for _ in 0..2 * step.len() {
            let answered = covariance(&turned)?;
            let length = bend / turned.dot(&answered);
            step.scaled_add(length, &way);
            step_image.scaled_add(length, &way_image);
            residual.scaled_add(-length, &turned);
            solved.scaled_add(-length, &answered);
            remaining = residual.dot(&solved);
            if !(remaining > SETTLED * SETTLED * whole) {
                break;
            }
            let image = curvature(&solved);
            let next = solved.dot(&image);
            if !(next > 0.0) {
                break;
            }
            way = &solved + &(way * (next / bend));
            way_image = &residual + &(way_image * (next / bend));
            turned = image + turned * (next / bend);
            bend = next;
        }
        let square = step.dot(&step_image);
        if !square.is_finite() {
            crate::bail_invalid_estim!("a step towards the posterior's centre is not finite");
        }
        let left = (remaining.max(0.0) / whole).sqrt();
        return Ok(NewtonStep { step, width: square.max(0.0).sqrt(), left });
    }
    // Without a curvature ahead, the one at the mode sets the length.
    Ok(NewtonStep { step: solved, width: whole.max(0.0).sqrt(), left: 0.0 })
}

/// The posterior law of every row's linear predictor around a centre, as nodes at which all rows
/// are evaluated together: the normal one, or the half-line law a prediction averages over
/// ([`gam_math::half_line_normal`]) where the link has a wall at `η = 0`.
struct RowLaw {
    spread: Array1<f64>,
    widest: f64,
    feasibility: EtaFeasibility,
    /// The distance between two nodes, in standard deviations.
    step: f64,
    /// The nodes on either side of the centre.
    side: i32,
}

impl RowLaw {
    /// The trapezoidal rule. Nodes a standard deviation apart give a smooth average eight digits.
    /// A mean bends over one or two units of `η`, which the nodes of a wide row must resolve, and
    /// under `e^η` the mass moves out by the spread itself. A wall cuts the law off within a standard
    /// deviation, the unit in which a mean bends beside it.
    ///
    /// A row wider than `limit` enters by its score at the centre itself, as it does at the mode. Its
    /// data say next to nothing about the coefficients it shares with the others, so their centre
    /// stays where it is without it.
    fn new(
        mut spread: Array1<f64>,
        limit: f64,
        feasibility: EtaFeasibility,
    ) -> Result<Self, String> {
        let (mut widest, mut refused) = (0.0_f64, false);
        for spread in &mut spread {
            if *spread > limit {
                (*spread, refused) = (0.0, true);
            }
            widest = widest.max(*spread);
        }
        if refused && widest == 0.0 {
            return Err(format!(
                "the linear predictor of every training row has a posterior standard deviation \
                 above {limit}"
            ));
        }
        let (step, reach) = match feasibility {
            EtaFeasibility::Unrestricted => (f64::min(1.0, 1.5 / widest), 4.5 + widest),
            EtaFeasibility::Positive | EtaFeasibility::Negative => (0.25, 5.5),
        };
        Ok(Self {
            spread,
            widest,
            feasibility,
            step,
            side: (reach / step).ceil() as i32,
        })
    }

    /// The curvature of every averaged row, less the `slope` of its score. A row without a spread
    /// keeps the weight it has at the mode.
    fn weights(&self, slope: Array1<f64>, at_mode: &Array1<f64>) -> Array1<f64> {
        ndarray::Zip::from(&slope)
            .and(&self.spread)
            .and(at_mode)
            .map_collect(|&slope, &spread, &weight| if spread > 0.0 { -slope } else { weight })
    }

    /// `E[value(η)]` at every row, and its derivative in the row's centre `m`.
    ///
    /// The derivative is the covariance of the value with `∂ ln p(η; m)/∂m`, the pull of a node, so
    /// it needs no derivative of the value. It is zero for a row without a spread.
    fn averages(
        &self,
        center: &Array1<f64>,
        value: impl Fn(&Array1<f64>) -> Result<Array1<f64>, EstimationError>,
    ) -> Result<[Array1<f64>; 2], EstimationError> {
        let inward = match self.feasibility {
            EtaFeasibility::Unrestricted | EtaFeasibility::Positive => 1.0,
            EtaFeasibility::Negative => -1.0,
        };
        let walled = self.feasibility != EtaFeasibility::Unrestricted;
        if !walled && self.widest > PosteriorCenter::WIDEST {
            return self.averages_of_wide_rows(center, value);
        }
        if walled && center.iter().any(|&eta| inward * eta <= 0.0) {
            crate::bail_invalid_estim!("a linear predictor leaves the domain of the link");
        }
        let reach = self.step * f64::from(self.side);
        let mut sums = Sums::new(center.len());
        for node in -self.side..=self.side {
            let mut eta = center.clone();
            let mut weight = Array1::<f64>::zeros(center.len());
            let mut pull = weight.clone();
            ndarray::Zip::from(&mut eta)
                .and(&mut weight)
                .and(&mut pull)
                .and(&self.spread)
                .par_for_each(|eta, weight, pull, &spread| {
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
                        if spread > 0.0 {
                            let away =
                                if walled { 2.0 * room / (2.0 * wall * room).exp_m1() } else { 0.0 };
                            *pull = inward * (z + away) / spread;
                        }
                    }
                });
            sums.add(value(&eta)?, &weight, &pull);
        }
        Ok(sums.averages())
    }

    /// The averages where a row is too wide for even nodes. The value bends within a unit of `η = 0`
    /// and is nearly straight elsewhere, the density bends over the row's own spread. Nodes that are
    /// even in `asinh η` resolve both, at any spread.
    fn averages_of_wide_rows(
        &self,
        center: &Array1<f64>,
        value: impl Fn(&Array1<f64>) -> Result<Array1<f64>, EstimationError>,
    ) -> Result<[Array1<f64>; 2], EstimationError> {
        const SIDE: i32 = 80;
        const REACH: f64 = 9.0;
        let mut sums = Sums::new(center.len());
        for node in -SIDE..=SIDE {
            let share = 0.5 + 0.5 * f64::from(node) / f64::from(SIDE);
            let mut eta = center.clone();
            let mut weight = Array1::<f64>::ones(center.len());
            let mut pull = Array1::<f64>::zeros(center.len());
            ndarray::Zip::from(&mut eta)
                .and(&mut weight)
                .and(&mut pull)
                .and(&self.spread)
                .par_for_each(|eta, weight, pull, &spread| {
                    if spread > 0.0 {
                        let [low, high] = [-REACH, REACH].map(|z| (*eta + z * spread).asinh());
                        let at = (low + share * (high - low)).sinh();
                        let z = (at - *eta) / spread;
                        *weight = normal_pdf(z) * at.hypot(1.0);
                        *pull = z / spread;
                        *eta = at;
                    }
                });
            sums.add(value(&eta)?, &weight, &pull);
        }
        Ok(sums.averages())
    }
}

/// The sums over the nodes behind an average and its derivative.
struct Sums {
    total: Array1<f64>,
    mass: Array1<f64>,
    pulled: Array1<f64>,
    pull: Array1<f64>,
}

impl Sums {
    fn new(rows: usize) -> Self {
        let zero = Array1::<f64>::zeros(rows);
        Self {
            total: zero.clone(),
            mass: zero.clone(),
            pulled: zero.clone(),
            pull: zero,
        }
    }

    fn add(&mut self, value: Array1<f64>, weight: &Array1<f64>, pull: &Array1<f64>) {
        let value = value * weight;
        self.pulled += &(&value * pull);
        self.pull += &(weight * pull);
        self.total += &value;
        self.mass += weight;
    }

    fn averages(self) -> [Array1<f64>; 2] {
        let mean = self.total / &self.mass;
        let slope = (self.pulled - &mean * &self.pull) / &self.mass;
        [mean, slope]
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

    fn unrestricted(spread: Array1<f64>) -> Result<RowLaw, String> {
        RowLaw::new(spread, PosteriorCenter::WIDEST, EtaFeasibility::Unrestricted)
    }

    fn averages(
        law: &RowLaw,
        center: &Array1<f64>,
        value: impl Fn(f64) -> f64,
    ) -> [Array1<f64>; 2] {
        law.averages(center, |eta| Ok(eta.mapv(&value))).expect("an average")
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
            let law = unrestricted(row(variance.sqrt())).expect("a law");
            let averaged = |shift: f64| averages(&law, &row(mode + shift), inverse_link);
            let shift = shift_to_center(
                1,
                |shift| {
                    let [found, slope] = averaged(shift[0]);
                    Ok([(mean - found) * rows, slope * rows])
                },
                |weights, way| weights * way,
                |gradient| Ok(gradient * variance),
            )
            .expect("a centre");
            let predicted = averaged(shift[0])[0][0];
            assert!((predicted / mean - 1.0).abs() < 1e-5, "{predicted} against {mean}");
            assert!(averaged(0.0)[0][0] > 1.1 * mean, "at the mode the average is too large");
        }
    }

    /// Along one direction the curvature is a thousandth of the mode's, along another ten thousand
    /// times it. Steps of one length for all would take tens of thousands.
    #[test]
    fn a_centre_is_found_at_any_curvature_and_refused_without_one() {
        let search = |curvatures: Array1<f64>| {
            let looks = std::cell::Cell::new(0);
            let found = shift_to_center(
                curvatures.len(),
                |at| {
                    looks.set(looks.get() + 1);
                    Ok([0.5 - &curvatures * at, curvatures.clone()])
                },
                |weights, way| weights * way,
                |step| Ok(step.clone()),
            );
            (found, looks.get())
        };
        let curvatures = array![1e-3, 0.1, 1.0, 1.8, 50.0, 1e4];
        let (found, looks) = search(curvatures.clone());
        for (shift, curvature) in found.expect("a centre").iter().zip(&curvatures) {
            assert!((shift * curvature / 0.5 - 1.0).abs() < 1e-2, "{shift} at {curvature}");
        }
        assert!(looks < 30, "{looks} averages");
        let reason = search(array![0.0]).0.expect_err("no centre");
        assert!(reason.contains("no maximum"), "{reason}");
    }

    /// Poisson counts of two levels around a free intercept, `events` in `rows`, under a normal prior
    /// of precision `prior` on each coefficient: the spreads at the mode, and the averaged means there
    /// and at the centre.
    fn level_means([rows, events, prior]: [Array1<f64>; 3]) -> [Array1<f64>; 3] {
        let x = array![[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]];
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
        let spread = x.dot(&covariance).dot(&x.t()).diag().mapv(f64::sqrt);
        let law = unrestricted(spread.clone()).expect("a law");
        let averaged = |shift: &Array1<f64>| averages(&law, &x.dot(&(&mode + shift)), f64::exp);
        let weights_at_mode = &rows * &x.dot(&mode).mapv(f64::exp);
        let shift = shift_to_center(
            3,
            |shift| {
                let [mean, turned] = averaged(shift);
                let weights = law.weights(-&rows * turned, &weights_at_mode);
                Ok([slope(&(&mode + shift), &mean), weights])
            },
            |weights, way| x.t().dot(&(x.dot(way) * weights)) + &prior * way,
            |gradient| Ok(covariance.dot(gradient)),
        )
        .expect("a centre");
        let [at_mode, found] = [Array1::zeros(3), shift].map(|shift| {
            let [mean, _] = averaged(&shift);
            mean
        });
        [spread, at_mode, found]
    }

    /// 2 events in 100 rows and none in 5, under a prior of deviation 5 on each level. At the mode the
    /// level without events averages 266, at the centre 0.039, and its first step is thousands of
    /// spreads long.
    #[test]
    fn a_level_without_events_has_a_centre_beside_one_with_events() {
        let [_, at_mode, found] =
            level_means([array![100.0, 5.0], array![2.0, 0.0], array![0.0, 0.04, 0.04]]);
        assert!(at_mode[1] > 100.0, "{at_mode}");
        for (found, wanted) in found.iter().zip([0.01804, 0.0391]) {
            assert!((found / wanted - 1.0).abs() < 1e-2, "{found} against {wanted}");
        }
    }

    /// The same level under a prior of deviation 100 says nothing, and the other one keeps its mean.
    /// A law in which every row is that wide is refused.
    #[test]
    fn a_level_that_says_nothing_leaves_the_others_their_centre() {
        let [spread, _, found] =
            level_means([array![100.0, 5.0], array![2.0, 0.0], array![0.0, 0.04, 1e-4]]);
        assert!(spread[1] > 8.0 && spread[0] < 1.0, "{spread}");
        assert!((found[0] / 0.02 - 1.0).abs() < 1e-2, "{found}");
        let reason = unrestricted(array![0.0, 9.0]).err().expect("no row is averaged");
        assert!(reason.contains("every training row"), "{reason}");
    }

    /// Outside the domain a step is shortened, and it never ends there.
    #[test]
    fn a_step_stays_in_the_domain() {
        // The centre is at 0.9 and the wall at one; a step at half the curvature passes it.
        let averaged = |at: &Array1<f64>| {
            if at[0] >= 1.0 {
                crate::bail_invalid_estim!("past the wall");
            }
            Ok([row(0.9 - at[0]), row(0.5)])
        };
        let shift =
            shift_to_center(1, averaged, |weights, way| weights * way, |step| Ok(step.clone()))
                .expect("a centre");
        assert!((shift[0] - 0.9).abs() < SETTLED, "{shift}");
    }

    #[test]
    fn averages_match_their_closed_forms() {
        let spread = array![0.0, 0.1, 1.0, 3.0];
        let center = array![0.4, -2.0, 0.3, 1.0];
        let law = unrestricted(spread.clone()).expect("a law");
        let [found, slope] = averages(&law, &center, f64::exp);
        for (row, (center, &spread)) in center.iter().zip(&spread).enumerate() {
            let exact = (center + 0.5 * spread * spread).exp();
            assert!((found[row] / exact - 1.0).abs() < 1e-5, "{} against {exact}", found[row]);
            // The average is its own derivative.
            let exact = if spread > 0.0 { exact } else { 0.0 };
            assert!((slope[row] - exact).abs() <= 1e-4 * exact, "{} against {exact}", slope[row]);
        }
        // Beside a wall, on either side of it, and in small units.
        let spread = array![1.0, 1.0, 0.1, 0.0, 200.0];
        let center = array![0.5, 1.7, 0.9, 2.0, 340.0];
        for (feasibility, inward) in
            [(EtaFeasibility::Positive, 1.0), (EtaFeasibility::Negative, -1.0)]
        {
            let law = RowLaw::new(spread.clone(), f64::INFINITY, feasibility).expect("a law");
            let at = |shift: f64| {
                averages(&law, &((&center + &(&spread * shift)) * inward), |eta| inward / eta)
            };
            let [found, slope] = at(0.0);
            let [[above, _], [below, _]] = [at(0.01), at(-0.01)];
            for (row, (&center, &spread)) in center.iter().zip(&spread).enumerate() {
                let exact = gam_math::half_line_normal::inverse_mean_jet(center, spread)[0];
                let found = found[row];
                assert!((found / exact - 1.0).abs() < 5e-3, "{found} against {exact}");
                if spread > 0.0 {
                    let exact = inward * (above[row] - below[row]) / (0.02 * spread);
                    let found = slope[row];
                    assert!((found / exact - 1.0).abs() < 5e-2, "{found} against {exact}");
                }
            }
        }
    }

    /// `E Φ(η) = Φ(m/√(1 + s²))`, and a softplus for a score that grows with the predictor, as the
    /// probit's does. The softplus exceeds `max(η, 0)` by an area of `π²/6` around zero.
    #[test]
    fn a_probability_is_averaged_at_any_spread() {
        let spread = array![0.0, 0.3, 9.0, 40.0, 40.0, 1e3, 1e6];
        let center = array![-0.7, 2.0, -3.0, 0.0, -200.0, 1.5, 2e6];
        let law = RowLaw::new(spread.clone(), f64::INFINITY, EtaFeasibility::Unrestricted)
            .expect("a law");
        let cdf = gam_math::probability::normal_cdf;
        let [means, turned] = averages(&law, &center, cdf);
        let softplus = |eta: f64| eta.max(0.0) + (-eta.abs()).exp().ln_1p();
        let [slopes, _] = averages(&law, &center, softplus);
        for (row, (&center, &spread)) in center.iter().zip(&spread).enumerate() {
            let exact = cdf(center / spread.hypot(1.0));
            assert!((means[row] - exact).abs() < 1e-7 * exact, "{} against {exact}", means[row]);
            if spread > 0.0 {
                let exact = normal_pdf(center / spread.hypot(1.0)) / spread.hypot(1.0);
                let found = turned[row];
                assert!((found - exact).abs() < 1e-6 * exact, "{found} against {exact}");
            }
            if spread >= 40.0 {
                let z = center / spread;
                let ramp = center * cdf(z) + spread * normal_pdf(z);
                let exact = ramp + std::f64::consts::PI.powi(2) / 6.0 * normal_pdf(z) / spread;
                let found = slopes[row];
                assert!((found - exact).abs() < 1e-6 * spread, "{found} against {exact}");
            }
        }
    }

    /// 32 rows without an event, their level a normal with mean `logit 0.2` and deviation 119. At the
    /// mode its predictor has a deviation of tens and an average near a half. The exact posterior
    /// mean is the prior's density over 32 and over its share without events, `2.1e-4`.
    #[test]
    fn a_level_without_events_has_a_small_probability() {
        let (rows, prior_mean, precision) = (32.0, f64::ln(0.25), 119.0_f64.powi(-2));
        let chance = |eta: f64| 1.0 / (1.0 + (-eta).exp());
        let mut mode = prior_mean;
        for _ in 0..200 {
            let p = chance(mode);
            let slope = -rows * p - precision * (mode - prior_mean);
            mode += slope / (rows * p * (1.0 - p) + precision);
        }
        let p = chance(mode);
        let variance = 1.0 / (rows * p * (1.0 - p) + precision);
        let law = RowLaw::new(row(variance.sqrt()), f64::INFINITY, EtaFeasibility::Unrestricted)
            .expect("a law");
        let averaged = |at: f64| averages(&law, &row(at), chance).map(|value| value[0]);
        let looks = std::cell::Cell::new(0);
        let shift = shift_to_center(
            1,
            |shift| {
                looks.set(looks.get() + 1);
                let at = mode + shift[0];
                let [mean, slope] = averaged(at);
                Ok([row(-rows * mean - precision * (at - prior_mean)), row(rows * slope + precision)])
            },
            |weights, way| weights * way,
            |gradient| Ok(gradient * variance),
        )
        .expect("a centre");
        assert!(looks.get() < 30, "{} averages", looks.get());
        let ([at_mode, _], [found, _]) = (averaged(mode), averaged(mode + shift[0]));
        assert!(variance > 100.0 && at_mode > 0.2, "{variance}, {at_mode}");
        assert!((1.0e-4..4.0e-4).contains(&found), "{found}");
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
