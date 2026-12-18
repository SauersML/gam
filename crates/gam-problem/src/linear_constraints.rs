use crate::{PRIMAL_FEASIBILITY_TOL, feasibility_quantities_are_finite};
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
    /// [`PRIMAL_FEASIBILITY_TOL`], in the unit-row metric. `1.0` means that no row limits the step.
    ///
    /// With `slack = (a·β − b)/‖a‖` and `drift = a·δ/‖a‖`, a row with `slack + drift ≥ −tol` does
    /// not limit the step. Any other row allows the fraction `max(slack, 0)/(−drift)`.
    ///
    /// So a step that is cut short ends on the constraint that cut it, not a little before it. The
    /// active-set solver takes a row into its working face only when the row is tight at the
    /// accepted point. A step that always stopped short would never activate the row, and the
    /// solver would run into it again and again (#2695, #2714).
    ///
    /// `0.0` is an ordinary answer: `β` is on a row, and `δ` points out of it by more than the
    /// tolerance. The remedy is a projection onto the active face. A shorter `δ` does not help,
    /// because `0/(−drift)` stays zero (#2719).
    pub fn feasible_step_fraction(
        &self,
        beta: &Array1<f64>,
        direction: &Array1<f64>,
    ) -> Result<f64, ContractFeasibleStepError> {
        let expected = self.a.ncols();
        if beta.len() != expected || direction.len() != expected {
            return Err(ContractFeasibleStepError::Dimension {
                beta: beta.len(),
                direction: direction.len(),
                expected,
            });
        }
        let (values, directional) = (self.a.dot(beta), self.a.dot(direction));
        let mut limit = 1.0_f64;
        for (row, a) in self.a.rows().into_iter().enumerate() {
            let (norm, bound) = (a.dot(&a).sqrt(), self.b[row]);
            let (slack, drift) = ((values[row] - bound) / norm, directional[row] / norm);
            // Skipping an undecidable row would certify the whole step (#2721). It isn't an
            // infeasible iterate either, so it has its own variant.
            if !feasibility_quantities_are_finite(&[norm, bound, values[row], directional[row]]) {
                return Err(ContractFeasibleStepError::NonFinite {
                    row,
                    scaled_slack: slack,
                    scaled_drift: drift,
                });
            }
            if norm <= 0.0 {
                // A vacuous row constrains nothing, unless its bound is positive: then the feasible
                // set is empty and no step fraction exists.
                if bound > 0.0 {
                    return Err(ContractFeasibleStepError::InfeasibleIterate {
                        row,
                        scaled_slack: f64::NEG_INFINITY,
                    });
                }
                continue;
            }
            if slack < -PRIMAL_FEASIBILITY_TOL {
                return Err(ContractFeasibleStepError::InfeasibleIterate { row, scaled_slack: slack });
            }
            if drift < 0.0 && slack + drift < -PRIMAL_FEASIBILITY_TOL {
                limit = limit.min((slack.max(0.0) / -drift).clamp(0.0, 1.0));
            }
        }
        Ok(limit)
    }
}

/// Why [`LinearInequalityConstraints::feasible_step_fraction`] has no answer.
#[derive(Clone, Debug, PartialEq)]
pub enum ContractFeasibleStepError {
    /// The width of `beta` or `direction` differs from the constraints'.
    Dimension {
        beta: usize,
        direction: usize,
        expected: usize,
    },
    /// The current iterate violates a row by more than [`PRIMAL_FEASIBILITY_TOL`], so there is no
    /// feasible point to step from.
    InfeasibleIterate { row: usize, scaled_slack: f64 },
    /// A row norm, bound, `a·β` or `a·δ` is not finite, so the row cannot be decided
    /// ([`feasibility_quantities_are_finite`]). The slack and drift are as computed, so the
    /// offending one is visible.
    NonFinite {
        row: usize,
        scaled_slack: f64,
        scaled_drift: f64,
    },
}

impl std::fmt::Display for ContractFeasibleStepError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Dimension {
                beta,
                direction,
                expected,
            } => write!(
                f,
                "constraint step dimension mismatch: beta={beta}, direction={direction}, constraints={expected}"
            ),
            Self::InfeasibleIterate { row, scaled_slack } => write!(
                f,
                "current iterate violates constraint row {row}: scaled slack={scaled_slack:.3e} \
                 below the primal-feasibility contract {PRIMAL_FEASIBILITY_TOL:.3e}"
            ),
            Self::NonFinite {
                row,
                scaled_slack,
                scaled_drift,
            } => write!(
                f,
                "constraint row {row} has a non-finite ratio test: scaled slack={scaled_slack:.3e}, \
                 scaled drift={scaled_drift:.3e}"
            ),
        }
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

    fn quadrant() -> LinearInequalityConstraints {
        LinearInequalityConstraints::new(Array2::eye(2), Array1::zeros(2)).unwrap()
    }

    /// The next step finds the row tight, so the solver can activate it. It once stopped short of
    /// the row each time, and one coefficient walked from 1e-3 to 1e-163 in 400 steps (#2695).
    #[test]
    fn a_step_that_is_cut_short_ends_on_its_constraint_2695() {
        for (start, step) in [(1.0, -2.0), (1.0, -2.0e3), (1.0e-3, -1.0e-2)] {
            let (beta, direction) = (array![start, 1.0], array![step, 0.0]);
            let fraction = quadrant().feasible_step_fraction(&beta, &direction).unwrap();
            let landed = beta + fraction * &direction;
            assert!(fraction > 0.0 && landed[0].abs() <= 1.0e-15, "{fraction}: {landed}");
            assert_eq!(quadrant().feasible_step_fraction(&landed, &direction), Ok(0.0));
        }
    }

    /// From a point on a row, a step out of it by more than the tolerance is blocked, however short
    /// it is. A step out of it by less is taken whole (#2719), whatever the length of the row.
    #[test]
    fn a_step_out_of_an_active_row_is_judged_by_the_tolerance_2719() {
        for scale in [1.0, 1.0e6] {
            let a = array![[scale, 0.0], [0.0, 1.0]];
            let constraints = LinearInequalityConstraints::new(a, Array1::zeros(2)).unwrap();
            for (drift, fraction) in [(-1.0, 0.0), (-1.5e-8, 0.0), (-0.5e-8, 1.0), (-3.3e-18, 1.0)] {
                let answer = constraints.feasible_step_fraction(&array![0.0, 1.0], &array![drift, 0.5]);
                assert_eq!(answer, Ok(fraction), "drift {drift:e}, scale {scale:e}");
            }
        }
    }

    #[test]
    fn a_step_without_an_answer_is_refused_by_the_row_2721() {
        type Refusal = ContractFeasibleStepError;
        let step = |beta: Array1<f64>, direction: Array1<f64>| quadrant().feasible_step_fraction(&beta, &direction).unwrap_err();
        let undecidable = step(array![1.0, 1.0], array![f64::NAN, 0.0]);
        assert!(matches!(undecidable, Refusal::NonFinite { row: 0, .. }), "{undecidable}");
        let outside = step(array![1.0, -1.0e-6], array![0.0, 1.0]);
        assert!(matches!(outside, Refusal::InfeasibleIterate { row: 1, .. }), "{outside}");
        let wide = step(array![1.0, 1.0], array![1.0]);
        assert!(matches!(wide, Refusal::Dimension { expected: 2, .. }), "{wide}");
        let empty = LinearInequalityConstraints::new(Array2::zeros((1, 2)), array![1.0]).unwrap();
        let empty = empty.feasible_step_fraction(&array![1.0, 1.0], &array![1.0, 0.0]);
        assert!(matches!(empty, Err(Refusal::InfeasibleIterate { row: 0, .. })), "{empty:?}");
    }
}
