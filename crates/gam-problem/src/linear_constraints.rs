use ndarray::{Array1, Array2, s};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LinearInequalityConstraints {
    pub a: Array2<f64>,
    pub b: Array1<f64>,
}

impl LinearInequalityConstraints {
    /// The system `Aβ ≥ b`. `a` and `b` must have the same number of rows and finite entries; every
    /// active-set routine relies on both.
    #[inline]
    pub fn new(a: Array2<f64>, b: Array1<f64>) -> Result<Self, String> {
        if a.nrows() != b.len() {
            return Err(format!(
                "LinearInequalityConstraints: row count mismatch (A has {} rows, b has length {})",
                a.nrows(),
                b.len(),
            ));
        }
        if a.iter().any(|v| !v.is_finite()) || b.iter().any(|v| !v.is_finite()) {
            return Err(
                "LinearInequalityConstraints: A and b must be finite (a NaN row silently \
                 evades every feasibility comparison downstream)"
                    .to_string(),
            );
        }
        Ok(Self { a, b })
    }

    /// The same half-spaces with rows of unit norm, on which every later tolerance is a distance.
    /// The number and order of the rows stay, so cached active-set indices remain valid.
    ///
    /// * A nonzero row becomes `(a_i, b_i)/‖a_i‖`, and `b_i` the signed distance of its hyperplane
    ///   from the origin. `1e-20·β ≥ 1e-20` and `β ≥ 1` give the same row. The row is divided by
    ///   its largest entry before the norm is taken, so squaring neither underflows nor overflows.
    /// * A zero row `0ᵀβ ≥ b_i` with `b_i ≤ 0` is vacuous and stays as it is; its slack is `+∞`, so
    ///   it is never active.
    ///
    /// # Errors
    ///
    /// For a non-finite entry, for a zero row with `b_i > 0` (no `β` satisfies it), and for a bound
    /// that leaves the finite range after scaling.
    pub fn canonicalized(&self) -> Result<Self, String> {
        let m = self.a.nrows();
        if self.b.len() != m {
            return Err(format!(
                "LinearInequalityConstraints: row count mismatch (A has {m} rows, b has length {})",
                self.b.len(),
            ));
        }
        if self.a.iter().any(|v| !v.is_finite()) || self.b.iter().any(|v| !v.is_finite()) {
            return Err("LinearInequalityConstraints: A and b must be finite".to_string());
        }
        let mut a = self.a.clone();
        let mut b = self.b.clone();
        for i in 0..m {
            let row_scale = a.row(i).iter().fold(0.0_f64, |s, &v| s.max(v.abs()));
            if row_scale > 0.0 {
                a.row_mut(i).mapv_inplace(|v| v / row_scale);
                let norm = a.row(i).dot(&a.row(i)).sqrt();
                a.row_mut(i).mapv_inplace(|v| v / norm);
                b[i] = b[i] / row_scale / norm;
                if !b[i].is_finite() {
                    return Err(format!(
                        "LinearInequalityConstraints: row {i} has bound {:.3e} against row \
                         magnitude {row_scale:.3e}; its unit-normal offset is not finite",
                        self.b[i],
                    ));
                }
            } else if b[i] > 0.0 {
                return Err(format!(
                    "LinearInequalityConstraints: row {i} is zero with positive bound \
                     b = {:.3e}; the constraint 0ᵀβ ≥ b is infeasible",
                    b[i],
                ));
            }
        }
        Ok(Self { a, b })
    }

    /// The system `β_i ≥ lower_bounds[i]`. A non-finite entry means no bound; `None` when no entry
    /// is finite.
    pub fn from_per_coordinate_lower_bounds(lower_bounds: &Array1<f64>) -> Option<Self> {
        let active_rows: Vec<usize> = (0..lower_bounds.len())
            .filter(|&i| lower_bounds[i].is_finite())
            .collect();
        if active_rows.is_empty() {
            return None;
        }
        let p = lower_bounds.len();
        let mut a = Array2::<f64>::zeros((active_rows.len(), p));
        let mut b = Array1::<f64>::zeros(active_rows.len());
        for (r, &idx) in active_rows.iter().enumerate() {
            a[[r, idx]] = 1.0;
            b[r] = lower_bounds[idx];
        }
        Some(Self { a, b })
    }

    /// The rows of `blocks` as one system on `width` coefficients, each block starting at its given
    /// column. `None` when no block has a row.
    pub fn embed_blocks<'a>(
        width: usize,
        blocks: impl IntoIterator<Item = (usize, &'a Self)>,
    ) -> Option<Self> {
        let blocks: Vec<(usize, &Self)> = blocks.into_iter().collect();
        let rows: usize = blocks.iter().map(|(_, block)| block.a.nrows()).sum();
        if rows == 0 {
            return None;
        }
        let mut a = Array2::<f64>::zeros((rows, width));
        let mut b = Array1::<f64>::zeros(rows);
        let mut row = 0;
        for (start, block) in blocks {
            let (height, columns) = block.a.dim();
            a.slice_mut(s![row..row + height, start..start + columns]).assign(&block.a);
            b.slice_mut(s![row..row + height]).assign(&block.b);
            row += height;
        }
        Some(Self { a, b })
    }

    /// The largest part of the step `direction` from `beta` that stays feasible at
    /// [`crate::PRIMAL_FEASIBILITY_TOL`], in the unit-row metric.
    ///
    /// With `slack = (a·β − b)/‖a‖` and `drift = a·δ/‖a‖`, a row with `slack + drift ≥ −tol` does
    /// not limit the step. Any other row allows the fraction `max(slack, 0)/(−drift)`, which stops
    /// at the constraint itself, not at the tolerance beyond it.
    ///
    /// # Errors
    ///
    /// When a precondition fails: see [`crate::ContractFeasibleStepError`].
    pub fn max_contract_feasible_step(
        &self,
        beta: ndarray::ArrayView1<'_, f64>,
        direction: ndarray::ArrayView1<'_, f64>,
    ) -> Result<crate::ContractFeasibleStep, crate::ContractFeasibleStepError> {
        if beta.len() != self.a.ncols() || direction.len() != self.a.ncols() {
            return Err(crate::ContractFeasibleStepError::Dimension {
                beta: beta.len(),
                direction: direction.len(),
                expected: self.a.ncols(),
            });
        }
        let values = self.a.dot(&beta);
        let directional = self.a.dot(&direction);
        crate::constraint_set::contract_feasible_step_over_rows(
            &values,
            &directional,
            |row| Ok(self.b[row]),
            |row| {
                let r = self.a.row(row);
                Ok(r.dot(&r).sqrt())
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array1, Array2, array};

    #[test]
    fn new_refuses_a_row_count_mismatch_and_non_finite_entries() {
        let new = LinearInequalityConstraints::new;
        assert!(new(Array2::eye(3), Array1::zeros(3)).is_ok());
        assert!(new(Array2::eye(3), Array1::zeros(2)).is_err());
        assert!(new(array![[f64::NAN]], array![0.0]).is_err());
    }

    #[test]
    fn lower_bounds_make_one_row_per_finite_bound() {
        let rows = LinearInequalityConstraints::from_per_coordinate_lower_bounds;
        assert!(rows(&array![f64::NAN, f64::INFINITY, f64::NEG_INFINITY]).is_none());
        let c = rows(&array![0.5, f64::NAN, -1.0]).unwrap();
        assert_eq!(c.a, array![[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]);
        assert_eq!(c.b, array![0.5, -1.0]);
    }

    #[test]
    fn canonicalized_keeps_rows_whose_squares_leave_the_float_range() {
        // `1e-200²` underflows to 0 and `1e200²` overflows to ∞; either way a
        // norm taken on the raw row would drop `β ≥ 1` from the system.
        for scale in [1e-200_f64, 1e200] {
            let c = LinearInequalityConstraints {
                a: array![[scale, -scale]],
                b: array![scale],
            }
            .canonicalized()
            .unwrap();
            let unit = std::f64::consts::FRAC_1_SQRT_2;
            assert!((c.a[[0, 0]] - unit).abs() < 1e-15, "scale {scale}: {}", c.a);
            assert!((c.a[[0, 1]] + unit).abs() < 1e-15, "scale {scale}: {}", c.a);
            assert!((c.b[0] - unit).abs() < 1e-15, "scale {scale}: {}", c.b);
        }
    }

    #[test]
    fn canonicalized_rejects_an_infeasible_zero_row_and_a_nan_row() {
        // 0·β ≥ 1 is impossible and must fail loudly, not vanish.
        for (a, b) in [
            (array![[0.0_f64, 0.0]], array![1.0_f64]),
            (array![[f64::NAN, 0.0]], array![0.0]),
        ] {
            assert!(LinearInequalityConstraints { a, b }.canonicalized().is_err());
        }
    }

    #[test]
    fn canonicalized_keeps_row_indices_and_normalizes_nonzero_rows() {
        // Row order/count are preserved (warm active-set ids stay valid); the
        // vacuous zero row is kept verbatim, the real row is unit-normalized.
        let c = LinearInequalityConstraints {
            a: array![[0.0_f64, 0.0], [3.0, 4.0]],
            b: array![-2.0_f64, 10.0],
        };
        let canon = c.canonicalized().unwrap();
        assert_eq!(canon.a.nrows(), 2);
        assert_eq!(canon.a[[0, 0]], 0.0);
        assert_eq!(canon.b[0], -2.0);
        assert!((canon.a[[1, 0]] - 0.6).abs() < 1e-15);
        assert!((canon.a[[1, 1]] - 0.8).abs() < 1e-15);
        assert!((canon.b[1] - 2.0).abs() < 1e-15);
    }
}
