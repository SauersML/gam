//! The multinomial-logit likelihood row by row, and the validation of its inputs.

use crate::model_types::EstimationError;
use crate::multinomial_reml::{MultinomialLogitRow, multinomial_logit_probabilities_into};
use ndarray::{Array1, Array2, Array3, ArrayView2};

/// Refuses a response `(N, K)` with a row that is no point of the simplex. For a row that sums to `s`
/// the derivatives of `Σ_c y_c log p_c` are `y_a − s p_a` and `s (p_a δ_ab − p_a p_b)`, and the
/// likelihood has them for `s = 1`. The band admits the rounding of a sum of `K` shares, no counts.
pub(crate) fn validate_multinomial_simplex(
    y: ArrayView2<f64>,
    context: &str,
) -> Result<(), EstimationError> {
    let (n, k) = y.dim();
    for row in 0..n {
        let mut row_sum = 0.0_f64;
        for c in 0..k {
            let v = y[[row, c]];
            if !v.is_finite() {
                crate::bail_invalid_estim!("{context}: y[{row},{c}] must be finite (got {v})");
            }
            if v < 0.0 {
                crate::bail_invalid_estim!(
                    "{context}: multinomial target must be a probability vector \
                     (y_c ≥ 0); got y[{row},{c}] = {v}"
                );
            }
            row_sum += v;
        }
        // Every entry is non-negative, so `row_sum` is also the absolute sum.
        if (row_sum - 1.0).abs() > gam_linalg::roundoff::accumulation_growth(k) * row_sum {
            crate::bail_invalid_estim!(
                "{context}: multinomial target rows must sum to 1 (one-hot for \
                 hard labels, or a label-smoothed probability vector); row {row} \
                 sums to {row_sum}. The softmax residual gradient y_a − p_a and \
                 Fisher block p_a δ_ab − p_a p_b are the derivatives of \
                 Σ_c y_c log p_c only when the row mass is 1."
            );
        }
    }
    Ok(())
}

fn validate_row_weights(weights: &Array1<f64>, n: usize) -> Result<(), EstimationError> {
    if weights.len() != n {
        crate::bail_invalid_estim!("row_weights length {} ≠ N={n}", weights.len());
    }
    for (idx, weight) in weights.iter().copied().enumerate() {
        if !(weight.is_finite() && weight >= 0.0) {
            crate::bail_invalid_estim!(
                "row_weights[{idx}] must be finite and non-negative (got {weight})"
            );
        }
    }
    Ok(())
}

/// `log L = Σ_n w_n Σ_c y_nc log p_nc` with `p = softmax(η)` over `K` classes, of which the last is the
/// reference with `η = 0`. The predictors `eta` are `(N, M)`, `M = K − 1`, and the response `y` is
/// `(N, K)` with rows on the simplex ([`validate_multinomial_simplex`]).
///
/// ```text
/// ∂ log L / ∂η_na = w_n (y_na − p_na),     −∂² log L / ∂η_na ∂η_nb = w_n (p_na δ_ab − p_na p_nb)
/// ```
#[derive(Clone, Debug)]
pub struct MultinomialLogitLikelihood {
    /// `M = K − 1`.
    pub active_classes: usize,
    /// `None` where every row counts once.
    pub row_weights: Option<Array1<f64>>,
}

impl MultinomialLogitLikelihood {
    /// `total_classes` counts the reference.
    pub(crate) fn with_classes(total_classes: usize) -> Result<Self, EstimationError> {
        if total_classes < 2 {
            crate::bail_invalid_estim!(
                "MultinomialLogitLikelihood requires K ≥ 2 classes (got {total_classes})"
            );
        }
        Ok(Self {
            active_classes: total_classes - 1,
            row_weights: None,
        })
    }

    /// One weight per row, finite and not negative.
    pub fn with_row_weights(mut self, w: Array1<f64>) -> Result<Self, EstimationError> {
        validate_row_weights(&w, w.len())?;
        self.row_weights = Some(w);
        Ok(self)
    }

    #[inline]
    pub(crate) fn total_classes(&self) -> usize {
        self.active_classes + 1
    }

    #[inline]
    fn row_weight(&self, n: usize) -> f64 {
        self.row_weights.as_ref().map_or(1.0, |w| w[n])
    }

    /// The probabilities `(N, K)` at the predictors `eta`, the reference last.
    pub fn probabilities(&self, eta: ArrayView2<f64>) -> Array2<f64> {
        let n = eta.nrows();
        let m = self.active_classes;
        assert_eq!(eta.ncols(), m, "η must have K-1 columns");
        let k = self.total_classes();
        let eta = eta.as_standard_layout();
        let eta_values = eta
            .as_slice()
            .expect("standard-layout multinomial logits are contiguous");
        let mut probs = Array2::<f64>::zeros((n, k));
        let probs_values = probs
            .as_slice_mut()
            .expect("fresh multinomial probabilities are contiguous");
        for row in 0..n {
            multinomial_logit_probabilities_into(
                &eta_values[row * m..(row + 1) * m],
                &mut probs_values[row * k..(row + 1) * k],
            );
        }
        probs
    }

    /// The log-likelihood and its gradient in `eta`, for callers that do not need the curvature.
    pub(crate) fn value_gradient(
        &self,
        eta: ArrayView2<f64>,
        y: ArrayView2<f64>,
    ) -> Result<(f64, Array2<f64>), EstimationError> {
        self.evaluate_rows(eta, y, None)
    }

    fn evaluate_rows(
        &self,
        eta: ArrayView2<f64>,
        y: ArrayView2<f64>,
        hessian: Option<&mut Array3<f64>>,
    ) -> Result<(f64, Array2<f64>), EstimationError> {
        let n = eta.nrows();
        let m = self.active_classes;
        let k = self.total_classes();
        if y.dim() != (n, k) {
            crate::bail_invalid_estim!(
                "MultinomialLogitLikelihood: response shape {:?} must be ({n}, {k})",
                y.dim()
            );
        }
        if eta.ncols() != m {
            crate::bail_invalid_estim!(
                "MultinomialLogitLikelihood: eta has {} columns; expected {m}",
                eta.ncols()
            );
        }
        for (name, values) in [("eta", eta), ("response", y)] {
            if let Some(((row, column), value)) =
                values.indexed_iter().find(|(_, value)| !value.is_finite())
            {
                crate::bail_invalid_estim!(
                    "MultinomialLogitLikelihood: {name}[{row},{column}] must be finite, got {value}"
                );
            }
        }
        let eta = eta.as_standard_layout();
        let eta_values = eta
            .as_slice()
            .expect("standard-layout multinomial logits are contiguous");
        let y = y.as_standard_layout();
        let response_values = y
            .as_slice()
            .expect("standard-layout multinomial responses are contiguous");
        let mut gradient_log_likelihood = Array2::<f64>::zeros((n, m));
        let gradient_values = gradient_log_likelihood
            .as_slice_mut()
            .expect("fresh multinomial gradient is contiguous");
        let mut hessian_values = hessian.map(|hessian| {
            hessian
                .as_slice_mut()
                .expect("fresh multinomial Hessian is contiguous")
        });
        let mut probabilities = vec![0.0_f64; k];
        let mut gradient_nll = vec![0.0_f64; m];
        let mut negative_log_likelihood = 0.0_f64;
        for row in 0..n {
            let one = MultinomialLogitRow {
                eta: &eta_values[row * m..(row + 1) * m],
                response: &response_values[row * k..(row + 1) * k],
                weight: self.row_weight(row),
            };
            negative_log_likelihood += match &mut hessian_values {
                Some(values) => one.value_gradient_hessian_into(
                    &mut probabilities,
                    &mut gradient_nll,
                    &mut values[row * m * m..(row + 1) * m * m],
                ),
                None => one.value_gradient_into(&mut probabilities, &mut gradient_nll),
            };
            for axis in 0..m {
                gradient_values[row * m + axis] = -gradient_nll[axis];
            }
        }
        Ok((-negative_log_likelihood, gradient_log_likelihood))
    }

    pub(crate) fn log_lik(&self, eta: ArrayView2<f64>, y: ArrayView2<f64>) -> Result<f64, EstimationError> {
        Ok(self.value_gradient(eta, y)?.0)
    }

    pub(crate) fn value_gradient_hessian(
        &self,
        eta: ArrayView2<f64>,
        y: ArrayView2<f64>,
    ) -> Result<(f64, Array2<f64>, Array3<f64>), EstimationError> {
        let m = self.active_classes;
        let mut hessian = Array3::<f64>::zeros((eta.nrows(), m, m));
        let (value, gradient) = self.evaluate_rows(eta, y, Some(&mut hessian))?;
        Ok((value, gradient, hessian))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    // A macro, so that a failure reports the line of the calling test.
    macro_rules! expect_invalid_input {
        ($result:expr, $needle:expr $(,)?) => {{
            let needle: &str = $needle;
            match $result {
                Ok(_) => {
                    panic!("expected EstimationError::InvalidInput containing `{needle}`, got Ok")
                }
                Err(EstimationError::InvalidInput(msg)) => {
                    assert!(
                        msg.contains(needle),
                        "InvalidInput message `{msg}` does not contain `{needle}`"
                    );
                    msg
                }
                Err(other) => panic!(
                    "expected EstimationError::InvalidInput containing `{needle}`, got {other:?}"
                ),
            }
        }};
    }

    #[test]
    fn multinomial_row_validation_propagates_as_typed_likelihood_error_932() {
        let likelihood = MultinomialLogitLikelihood::with_classes(3)
            .expect("three-class reference-coded likelihood");
        let eta =
            Array2::from_shape_vec((1, 2), vec![f64::INFINITY, 0.0]).expect("active eta shape");
        let response =
            Array2::from_shape_vec((1, 3), vec![1.0, 0.0, 0.0]).expect("simplex response shape");
        expect_invalid_input!(
            likelihood.log_lik(eta.view(), response.view()),
            "eta[0,0] must be finite",
        );
    }

    /// gam#932. A non-finite optimizer state arrives at the vector likelihood
    /// as DATA, not as a bug in the caller: the row loop must refuse it with the
    /// offending index named, rather than panicking or returning a NaN
    /// objective that the line search would then read as an improvement.
    #[test]
    fn vector_likelihood_rejects_nonfinite_optimizer_state_without_panicking_932() {
        let likelihood = MultinomialLogitLikelihood::with_classes(3)
            .expect("three-class reference-coded likelihood");
        let response =
            Array2::from_shape_vec((1, 3), vec![0.0, 1.0, 0.0]).expect("simplex response shape");
        // Positive control: the same fixture with a finite state is evaluated,
        // so the refusal below is about the NaN and not about this fixture
        // failing to reach the validation at all.
        let finite = Array2::from_shape_vec((1, 2), vec![0.0, 0.0]).expect("finite eta shape");
        let value = likelihood
            .log_lik(finite.view(), response.view())
            .expect("a finite optimizer state must be evaluated");
        assert!(
            value.is_finite(),
            "the finite control must produce a finite objective, got {value}"
        );
        let eta = Array2::from_shape_vec((1, 2), vec![0.0, f64::NAN]).expect("eta shape");
        expect_invalid_input!(
            likelihood.log_lik(eta.view(), response.view()),
            "eta[0,1] must be finite",
        );
        expect_invalid_input!(
            likelihood.value_gradient_hessian(eta.view(), response.view()),
            "eta[0,1] must be finite",
        );
    }
}
