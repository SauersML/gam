//! Posterior mean class probabilities of the penalized multinomial logit, as a ratio of
//! normalising constants.
//!
//! The published estimand is `E[softmax(xᵀθ) | data]`. Integrating `softmax` over the Laplace
//! Gaussian `N(θ̂, H⁻¹)` does not approximate it: that keeps the curvature half of the `O(n⁻¹)`
//! correction to a posterior mean and drops the skewness half. On a (quasi-)separated fit the two
//! are large and of opposite sign. The likelihood is flat toward more separation and steep away
//! from it, while a symmetric Gaussian puts half its mass where the likelihood has excluded it,
//! and `softmax` turns that mass into flattened probabilities.
//!
//! A class probability is itself a likelihood factor, so its posterior mean is exactly the ratio
//!
//! ```text
//!     E[p_c(x)] = Z(D ∪ {(x, c)}) / Z(D)
//!               ≈ exp(L⁺(θ̂⁺) − L(θ̂)) · sqrt(det H / det H⁺)
//! ```
//!
//! with each `Z` by Laplace at its own mode. The `O(n⁻¹)` errors cancel between the two and leave
//! `O(n⁻²)` (the fully exponential form of Tierney and Kadane). Two more rows instead of one give
//! `E[p_c(x)·p_d(x)]`. `Σ_c E[p_c(x)] = 1` holds for the integrals, so what the computed sum
//! misses of one is an error every prediction row measures of itself
//! ([`MultinomialPredictiveMoments::mass_defect`]).
//!
//! # The prior is weight on the rows
//!
//! The fit maximises `ℓ(θ) − ½θᵀS_λθ + Φ(θ)`, with `Φ = ½ log det ZᵀXᵀW(θ)XZ` the Jeffreys prior
//! on the directions `Z` that no penalty reaches. The curvature of `Φ` at the mode is indefinite
//! on ordinary data, so its quadratic model is no density and has no normalising constant. Its
//! gradient is that of observations. With `H_i` the covariance of row `i`'s logits along `Z`, and
//! `h_i = tr(W_iH_i)` its leverage, `∇Φ(θ̂)` is the score of
//!
//! ```text
//!     ½ p_a (e_a − p)ᵀH_i(e_a − p) + ½ h_i p_a / (K − 1)   observations of class a at row i.
//! ```
//!
//! Two classes get `h_i/2` each, Firth's correction. Where the rows are groups with their own
//! parameters every class of a group gets one half, and `Φ` is exactly the log likelihood of these
//! observations. Row `i` has `h_i·K/(2(K − 1))` of them, and with the prior carried as that weight
//! every objective below is concave and has a proper posterior. The prior of the fit fades where the
//! data say enough about a direction, and `H_i` with it.
//!
//! # No label enters
//!
//! `θ̂` is stationary, so in the offset `o = θ − θ̂` the linear terms cancel:
//!
//! ```text
//!     L(θ̂ + o) − L(θ̂) = −Σ_i v_i·[log Σ_k p_ik e^{δ_ik} − Σ_k p_ik δ_ik] − ½ oᵀS_λo,
//! ```
//!
//! with `δ_i` the change of row `i`'s logits, `p_i` its probabilities at the mode and `v_i` its
//! weight. Every term is of the size of the difference itself, so a large `S_λ` or a large
//! likelihood leaves no rounding in the ratio.
//!
//! One Newton solve per (row, class) costs `O(n·M²P² + (MP)³)` an iteration, with `M = K − 1`, and
//! second moments take `K(K + 1)/2` more solves a row. The prediction rows run in parallel.

use crate::model_types::EstimationError;
use crate::vector_response::MultinomialLogitLikelihood;
use gam_linalg::faer_ndarray::{FaerCholesky, FaerCholeskyFactor};
use gam_linalg::roundoff::accumulation_growth;
use gam_solve::pirls::dense_block_xtwx;
use ndarray::{Array1, Array2, Array3, ArrayView1, ArrayView2, ArrayViewMut1, Axis, s};
use rayon::prelude::*;

/// What a posterior mean needs of a fit. The likelihood itself is among it, and so are the training
/// rows: the summary `(θ̂, H⁻¹)` is the quadratic model whose inadequacy is the matter.
#[derive(Debug, Clone, Copy)]
pub struct MultinomialPredictiveModel<'a> {
    /// Training design in the basis of the coefficients, `(n, P)`.
    pub training_design: ArrayView2<'a, f64>,
    /// The weight of each training row and the prior's on it, `v_i` above.
    pub row_weights: ArrayView1<'a, f64>,
    /// `S_λ` at the selected smoothing parameters, `(M·P, M·P)`.
    pub joint_penalty: ArrayView2<'a, f64>,
    /// The coefficients `θ̂[a·P + i]` of column `i` for the active class `a`. The logit of the last
    /// class is zero.
    pub mode: ArrayView1<'a, f64>,
}

/// Posterior-predictive moments at a block of prediction rows.
#[derive(Debug, Clone)]
pub struct MultinomialPredictiveMoments {
    /// `E[p_c(x)]`, `(R, K)`, rows summing to one.
    pub class_mean: Array2<f64>,
    /// `E[p_c(x)·p_d(x)]`, `(R, K, K)`, where second moments were requested.
    pub class_second_moment: Option<Array3<f64>>,
    /// `|Σ_c E[p_c] − 1|` of each row before its mean is divided by the sum. No row is refused on
    /// it. A `(1 − α)` interval cannot be certified on a row that misses more than `α`, so that
    /// row's interval is declined and every other row's is published (#1082).
    pub mass_defect: Array1<f64>,
}

impl MultinomialPredictiveModel<'_> {
    /// The moments at each row of `x_new`.
    pub fn predictive_moments(
        &self,
        x_new: ArrayView2<'_, f64>,
        want_second_moments: bool,
    ) -> Result<MultinomialPredictiveMoments, EstimationError> {
        let posterior = Posterior::new(self)?;
        if x_new.ncols() != self.training_design.ncols() {
            crate::bail_invalid_estim!(
                "multinomial predictive design has {} columns, training design has {}",
                x_new.ncols(),
                self.training_design.ncols(),
            );
        }
        let (rows, k) = (x_new.nrows(), posterior.probabilities.ncols());
        let per_row: Vec<_> = (0..rows)
            .into_par_iter()
            .map(|row| posterior.moments_at(x_new.row(row), want_second_moments))
            .collect();
        let mut moments = MultinomialPredictiveMoments {
            class_mean: Array2::zeros((rows, k)),
            class_second_moment: want_second_moments.then(|| Array3::zeros((rows, k, k))),
            mass_defect: Array1::zeros(rows),
        };
        for (row, found) in per_row.into_iter().enumerate() {
            let (mean, second, defect) = found.map_err(|error| {
                EstimationError::InvalidInput(format!(
                    "multinomial predictive: row {row} of its block: {error}"
                ))
            })?;
            moments.class_mean.row_mut(row).assign(&mean);
            moments.mass_defect[row] = defect;
            if let (Some(all), Some(second)) = (&mut moments.class_second_moment, second) {
                all.index_axis_mut(Axis(0), row).assign(&second);
            }
        }
        Ok(moments)
    }
}

/// The posterior around its mode, which every ratio shares.
struct Posterior<'m, 'a> {
    model: &'m MultinomialPredictiveModel<'a>,
    /// Of the training rows at the mode, `(n, K)`.
    probabilities: Array2<f64>,
    precision: Array2<f64>,
    log_determinant: f64,
}

/// A point `θ̂ + o`: the probabilities of the training rows and of the new row there, and how far
/// the log posterior lies above its value at the mode, with the size of the terms that make it up.
struct Moved {
    probabilities: Array2<f64>,
    of_new_row: Array1<f64>,
    value: f64,
    size: f64,
}

impl<'m, 'a> Posterior<'m, 'a> {
    fn new(model: &'m MultinomialPredictiveModel<'a>) -> Result<Self, EstimationError> {
        let (n, p) = model.training_design.dim();
        let d = model.mode.len();
        if d == 0 || p == 0 || d % p != 0 || model.row_weights.len() != n {
            crate::bail_invalid_estim!(
                "multinomial predictive has {d} coefficients over a {n}x{p} training design with \
                 {} weights",
                model.row_weights.len(),
            );
        }
        if model.joint_penalty.dim() != (d, d) {
            crate::bail_invalid_estim!(
                "multinomial predictive joint penalty is {:?}, expected {d}x{d}",
                model.joint_penalty.dim(),
            );
        }
        if model.row_weights.iter().any(|weight| !weight.is_finite() || *weight < 0.0) {
            crate::bail_invalid_estim!(
                "multinomial predictive row weights must be finite and non-negative"
            );
        }
        let numbers = model.training_design.iter().chain(&model.joint_penalty).chain(&model.mode);
        if numbers.copied().any(|value| !value.is_finite()) {
            crate::bail_invalid_estim!(
                "multinomial predictive design, penalty and coefficients must be finite"
            );
        }
        let probabilities = probabilities(model.training_design, model.mode)?;
        let precision = precision(model, &probabilities)?;
        let log_determinant = factorized(&precision)?.1;
        Ok(Self { model, probabilities, precision, log_determinant })
    }

    /// The class means at one row, its second moments where they are wanted, and its mass defect.
    fn moments_at(
        &self,
        x: ArrayView1<'_, f64>,
        want_second_moments: bool,
    ) -> Result<(Array1<f64>, Option<Array2<f64>>, f64), EstimationError> {
        let at_mode = probabilities(x.insert_axis(Axis(0)), self.model.mode)?;
        let k = at_mode.ncols();
        let ratio = |observed: &[usize]| self.log_ratio(x, at_mode.row(0), observed).map(f64::exp);
        let mut mean = Array1::<f64>::zeros(k);
        for class in 0..k {
            mean[class] = ratio(&[class])?;
        }
        let total = positive(mean.sum())?;
        mean /= total;
        let second = if want_second_moments {
            let mut second = Array2::<f64>::zeros((k, k));
            for one in 0..k {
                for other in one..k {
                    let moment = ratio(&[one, other])?;
                    second[[one, other]] = moment;
                    second[[other, one]] = moment;
                }
            }
            // `Σ_{c,d} E[p_c p_d] = E[(Σ_c p_c)²] = 1`, the same identity one order up.
            let total = positive(second.sum())?;
            second /= total;
            Some(second)
        } else {
            None
        };
        Ok((mean, second, (total - 1.0).abs()))
    }

    /// `log Z(D ∪ {(x, c) : c ∈ observed}) − log Z(D)`, both by Laplace.
    ///
    /// Newton on a strictly concave objective from the mode of `D`. The exponential of its value
    /// is the answer, so the search ends where no step can raise the value by more than the
    /// rounding of `1 + size`: along the Newton direction a concave function gains at most
    /// `t·gᵀs = 2t·(½gᵀH⁻¹g)` over a step `t·s`. Each step that is taken gains more than that, and
    /// the objective is bounded, so the search ends by itself.
    fn log_ratio(
        &self,
        x: ArrayView1<'_, f64>,
        at_mode: ArrayView1<'_, f64>,
        observed: &[usize],
    ) -> Result<f64, EstimationError> {
        let (n, p) = self.model.training_design.dim();
        let d = self.model.mode.len();
        let rounding = accumulation_growth(n + d * d + observed.len());
        let mut offset = Array1::<f64>::zeros(d);
        let mut here = self.moved(&offset, x, at_mode, observed);
        let mut curvature = self.precision.clone();
        loop {
            let mut gradient = -self.model.joint_penalty.dot(&offset);
            for a in 0..d / p {
                let mut block = gradient.slice_mut(s![a * p..(a + 1) * p]);
                let residual = (&self.probabilities.column(a) - &here.probabilities.column(a))
                    * self.model.row_weights;
                block += &self.model.training_design.t().dot(&residual);
                let seen = observed.iter().filter(|&&class| class == a).count() as f64;
                block.scaled_add(seen - observed.len() as f64 * here.of_new_row[a], &x);
            }
            for i in 0..d {
                for j in 0..d {
                    curvature[[i, j]] += observed.len() as f64
                        * softmax_curvature(here.of_new_row.view(), i / p, j / p)
                        * x[i % p]
                        * x[j % p];
                }
            }
            let (factor, log_determinant) = factorized(&curvature)?;
            let step = factor.solvevec(&gradient);
            let slope = gradient.dot(&step);
            if !slope.is_finite() {
                crate::bail_invalid_estim!("the Newton step of an added observation is not finite");
            }
            let band = |point: &Moved| rounding * (1.0 + point.size);
            let mut length = 1.0;
            let next = loop {
                if length * slope <= band(&here) {
                    return Ok(here.value + 0.5 * (self.log_determinant - log_determinant));
                }
                let trial = &offset + &(&step * length);
                let there = self.moved(&trial, x, at_mode, observed);
                if there.value - here.value > band(&here) + band(&there) {
                    break (trial, there);
                }
                length *= 0.5;
            };
            (offset, here) = next;
            curvature = precision(self.model, &here.probabilities)?;
        }
    }

    fn moved(
        &self,
        offset: &Array1<f64>,
        x: ArrayView1<'_, f64>,
        at_mode: ArrayView1<'_, f64>,
        observed: &[usize],
    ) -> Moved {
        let shifts = logits(self.model.training_design, offset.view());
        let mut probabilities = Array2::<f64>::zeros(shifts.dim());
        let penalty = 0.5 * offset.dot(&self.model.joint_penalty.dot(offset));
        let (mut value, mut size) = (-penalty, penalty.abs());
        for (row, shift) in shifts.rows().into_iter().enumerate() {
            let p = self.probabilities.row(row);
            let (top, partition) = shifted(p, shift, probabilities.row_mut(row));
            let linear: f64 = p.iter().zip(shift).map(|(p, along)| p * (along - shift[top])).sum();
            let weight = self.model.row_weights[row];
            value -= weight * (partition - linear);
            size += weight * (partition.abs() + linear.abs());
        }
        let shifts = logits(x.insert_axis(Axis(0)), offset.view());
        let shift = shifts.row(0);
        let mut of_new_row = Array1::<f64>::zeros(shift.len());
        let (top, partition) = shifted(at_mode, shift, of_new_row.view_mut());
        for &class in observed {
            let term = at_mode[class].ln() + (shift[class] - shift[top]) - partition;
            value += term;
            size += term.abs();
        }
        Moved { probabilities, of_new_row, value, size }
    }
}

/// `Xθ` of every class, `(n, K)`, with zeros for the last one.
fn logits(design: ArrayView2<'_, f64>, stacked: ArrayView1<'_, f64>) -> Array2<f64> {
    let (n, p) = design.dim();
    let active = stacked.len() / p;
    let mut out = Array2::<f64>::zeros((n, active + 1));
    for a in 0..active {
        out.column_mut(a).assign(&design.dot(&stacked.slice(s![a * p..(a + 1) * p])));
    }
    out
}

fn probabilities(
    design: ArrayView2<'_, f64>,
    stacked: ArrayView1<'_, f64>,
) -> Result<Array2<f64>, EstimationError> {
    let logits = logits(design, stacked);
    let active = logits.ncols() - 1;
    let softmax = MultinomialLogitLikelihood::with_classes(active + 1)?;
    Ok(softmax.probabilities(logits.slice(s![.., ..active])))
}

/// Moves the probabilities `p` by the shift `δ` of their logits into `moved`. Returns the most
/// probable class `t` of `p` and `log Σ_k p_k e^{δ_k − δ_t}`. The share of `t` itself, at least
/// `1/K`, stays under the logarithm, so no shift cancels it.
fn shifted(
    p: ArrayView1<'_, f64>,
    shift: ArrayView1<'_, f64>,
    mut moved: ArrayViewMut1<'_, f64>,
) -> (usize, f64) {
    let top = (1..p.len()).fold(0, |top, class| if p[class] > p[top] { class } else { top });
    let mut growth = 0.0_f64;
    for class in 0..p.len() {
        let along = shift[class] - shift[top];
        growth += p[class] * along.exp_m1();
        moved[class] = p[class] * along.exp();
    }
    moved /= 1.0 + growth;
    (top, growth.ln_1p())
}

/// `∂²(−log p_c)/∂η_a∂η_b` of a softmax row, which is the same for every class `c`.
fn softmax_curvature(p: ArrayView1<'_, f64>, a: usize, b: usize) -> f64 {
    p[a] * (f64::from(u8::from(a == b)) - p[b])
}

/// `Σ_i v_i·W(p_i) ⊗ x_ix_iᵀ + S_λ`.
fn precision(
    model: &MultinomialPredictiveModel<'_>,
    probabilities: &Array2<f64>,
) -> Result<Array2<f64>, EstimationError> {
    let active = probabilities.ncols() - 1;
    let blocks = Array3::from_shape_fn((probabilities.nrows(), active, active), |(row, a, b)| {
        softmax_curvature(probabilities.row(row), a, b)
    });
    let information = dense_block_xtwx(model.training_design, blocks.view(), Some(model.row_weights))?;
    Ok(information + model.joint_penalty)
}

/// The Cholesky factor of a precision and the logarithm of its determinant.
fn factorized(
    precision: &Array2<f64>,
) -> Result<(FaerCholeskyFactor, f64), EstimationError> {
    let factor = precision.cholesky(faer::Side::Lower).map_err(|error| {
        EstimationError::InvalidInput(format!(
            "the precision of the posterior is not positive definite ({error}), so it has no \
             Laplace approximation"
        ))
    })?;
    let log_determinant = 2.0 * factor.diag().iter().map(|pivot| pivot.ln()).sum::<f64>();
    Ok((factor, log_determinant))
}

fn positive(total: f64) -> Result<f64, EstimationError> {
    if total.is_finite() && total > 0.0 {
        return Ok(total);
    }
    Err(EstimationError::InvalidInput(format!("the total predictive mass is {total}")))
}

/// Per-class posterior standard deviation of the probability, from the moments
/// above: `sd(p_c) = sqrt(E[p_c²] − E[p_c]²)`, with the typed reason at each row
/// that has none.
///
/// A materially negative variance is declined rather than clamped: `E[p_c²]` and
/// `E[p_c]` come from two different ratios, so a negative difference means the
/// two expansions disagree by more than the quantity being reported, which is
/// exactly the situation in which a clamped `sd = 0` would be a lie. The decision
/// is the row's own: that row returns its decline, and every other row returns
/// its standard deviations.
pub(crate) fn predictive_standard_deviation(
    moments: &MultinomialPredictiveMoments,
) -> Result<Vec<Result<Array1<f64>, crate::multinomial::MultinomialSpreadDecline>>, EstimationError>
{
    let second = moments.class_second_moment.as_ref().ok_or_else(|| {
        EstimationError::InvalidInput(
            "multinomial predictive standard deviation requires second moments".to_string(),
        )
    })?;
    let (rows, k) = moments.class_mean.dim();
    let mut out = Vec::with_capacity(rows);
    for row in 0..rows {
        let mut deviation = Array1::<f64>::zeros(k);
        let mut declined = None;
        for class in 0..k {
            let mean = moments.class_mean[[row, class]];
            let variance = second[[row, class, class]] - mean * mean;
            // `E[p²]` and `E[p]²` are two different ratios, so their difference
            // is only resolvable down to the accuracy of the ratios themselves —
            // and that accuracy is MEASURED at this row by the mass defect, not
            // guessed. A probability's variance is bounded by `mean(1 − mean)`,
            // so the envelope is that scale times the row's own measured error,
            // floored at round-off. Anything more negative than that is not
            // cancellation: it is the two expansions disagreeing by more than the
            // quantity being reported, which is exactly the case where a clamped
            // `sd = 0` would be a lie.
            let bound = (mean * (1.0 - mean)).max(f64::EPSILON);
            let envelope =
                bound * moments.mass_defect[row].max(16.0 * f64::EPSILON);
            if variance < -envelope {
                declined = Some(crate::multinomial::MultinomialSpreadDecline {
                    class,
                    variance,
                    envelope,
                });
                break;
            }
            deviation[class] = variance.max(0.0).sqrt();
        }
        out.push(match declined {
            Some(decline) => Err(decline),
            None => Ok(deviation),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #1082: a row whose second moments disagree with its mean beyond its own
    /// envelope declines alone, and the rows around it publish their standard
    /// deviations.
    #[test]
    fn a_negative_variance_row_declines_only_its_own_spread_1082() {
        let class_mean = ndarray::array![[0.3, 0.7], [0.5, 0.5], [0.9, 0.1]];
        let mut second = Array3::<f64>::zeros((3, 2, 2));
        second[[0, 0, 0]] = 0.3 * 0.3 + 0.01;
        second[[0, 1, 1]] = 0.7 * 0.7 + 0.01;
        second[[1, 0, 0]] = 0.5 * 0.5 - 0.02;
        second[[1, 1, 1]] = 0.5 * 0.5 + 0.01;
        second[[2, 0, 0]] = 0.9 * 0.9 + 4.0e-4;
        second[[2, 1, 1]] = 0.1 * 0.1 + 4.0e-4;
        let moments = MultinomialPredictiveMoments {
            class_mean,
            class_second_moment: Some(second),
            mass_defect: ndarray::array![1.0e-4, 1.0e-3, 1.0e-4],
        };
        let rows = predictive_standard_deviation(&moments).unwrap();
        assert_eq!(rows.len(), 3);
        let first = rows[0].as_ref().unwrap();
        assert!((first[0] - 0.1).abs() < 1e-12 && (first[1] - 0.1).abs() < 1e-12, "{first}");
        let decline = rows[1].as_ref().unwrap_err();
        assert_eq!(decline.class, 0);
        assert!((decline.variance + 0.02).abs() < 1e-12, "{decline}");
        assert!((decline.envelope - 0.25 * 1.0e-3).abs() < 1e-18, "{decline}");
        let third = rows[2].as_ref().unwrap();
        assert!((third[0] - 0.02).abs() < 1e-12 && (third[1] - 0.02).abs() < 1e-12, "{third}");
    }
}
