//! What the penalties of a fit spend of its degrees of freedom, read off its penalized Hessian.

use super::active_face::penalty_root_on_face;
use super::edf_accounting::{EdfBundle, numerical_rank_bound, penalized_edf_bundle_within_bands};
use super::reml::reml_outer_engine::penalty_matrix_root;
use gam_linalg::faer_ndarray::{FaerArrayView, factorize_signed_symmetric};
use ndarray::{Array1, Array2, s};
use std::borrow::Cow;
use std::ops::Range;

/// A penalty with its strength, on the coefficients it acts on.
pub struct ChargedPenalty {
    pub columns: Range<usize>,
    pub strength: f64,
    /// `R` with `S = RᵀR`. Its number of rows is the rank the criterion counts for the penalty. The
    /// block's width and a declared null space are not.
    pub root: Array2<f64>,
    /// `λS`.
    pub scaled: Array2<f64>,
    /// `S`, or `Σ_j S_j` of penalties that spend together. The directions it leaves alone do not
    /// depend on a strength.
    pub shape: Array2<f64>,
}

impl ChargedPenalty {
    /// `strength·shape` on the coefficients from `start` on.
    pub fn new(start: usize, strength: f64, shape: Array2<f64>) -> Result<Self, String> {
        Ok(Self {
            columns: start..start + shape.ncols(),
            strength,
            root: penalty_matrix_root(&shape)?,
            scaled: &shape * strength,
            shape,
        })
    }
}

/// What penalties spend under one curvature: the accounts per penalty, and what one of them spends
/// on each coefficient.
pub struct PenaltySpending {
    pub accounts: EdfBundle,
    pub split: Array1<f64>,
}

impl PenaltySpending {
    /// Penalty `k` spends `λ_k·tr(H⁻¹S_k)`. With `free`, orthonormal columns `Z` for the directions
    /// that bounds leave free, `Z(ZᵀHZ)⁻¹Zᵀ` takes the place of `H⁻¹`. The spending of the penalty
    /// `split` is also given on each coefficient, as the diagonal of that trace.
    ///
    /// The trace is `λ_k·Σ_c r_cᵀH⁻¹r_c` over the rows of the root, each solved for. A finished
    /// inverse can't give it: beside `1/λ_k` it has the large eigenvalues of the directions no
    /// penalty holds, rounds on their scale, and `λ_k` multiplies that. A block of rank 12 spent
    /// `12 + 2.6e-6` that way.
    pub fn of(
        penalized_hessian: &Array2<f64>,
        free: Option<&Array2<f64>>,
        penalties: &[ChargedPenalty],
        split: Option<usize>,
    ) -> Result<Self, String> {
        let p = penalized_hessian.nrows();
        let on_face = free.map(|free| free.t().dot(penalized_hessian).dot(free));
        let hessian = on_face.as_ref().unwrap_or(penalized_hessian);
        let directions = hessian.nrows();

        // Observed information may be indefinite, and so may the Hessian of a mode held by bounds
        // across them (#2635, #3696), so the factor is not a Cholesky one. Every trace takes its
        // band from the residual of its own solve.
        let symmetric_part = (hessian + &hessian.t()) * 0.5;
        let factor = (directions > 0)
            .then(|| factorize_signed_symmetric(&symmetric_part))
            .transpose()
            .map_err(|error| format!("the penalized Hessian does not factor: {error}"))?;
        let solve_columns = |rhs: &Array2<f64>| -> Result<Array2<f64>, String> {
            let Some(factor) = &factor else {
                return Ok(Array2::zeros(rhs.dim()));
            };
            let solved = factor.solve(FaerArrayView::new(rhs).as_ref());
            let solved = Array2::from_shape_fn(rhs.dim(), |(row, column)| solved[(row, column)]);
            if solved.iter().all(|value| value.is_finite()) {
                Ok(solved)
            } else {
                Err("the penalized Hessian is singular".to_string())
            }
        };
        let solve = |values: &mut [f64]| -> Result<(), String> {
            let rhs = Array2::from_shape_fn((values.len(), 1), |(row, _)| values[row]);
            for (slot, value) in values.iter_mut().zip(&solve_columns(&rhs)?) {
                *slot = *value;
            }
            Ok(())
        };
        let inverse_one_norm =
            gam_linalg::condition::estimate_inverse_one_norm(directions, solve, solve)
                .map_err(|error| format!("inverse norm: {error}"))?;

        let (mut traces, mut bands) = (Vec::new(), Vec::new());
        let (mut ranks, mut rank_bounds) = (Vec::new(), Vec::new());
        let mut shapes = Array2::<f64>::zeros((p, p));
        let mut spent = Array1::<f64>::zeros(p);
        for (k, penalty) in penalties.iter().enumerate() {
            let refused = |error: String| format!("penalty {k}: {error}");
            let ChargedPenalty { columns, strength, root, scaled, shape } = penalty;
            shapes.slice_mut(s![columns.clone(), columns.clone()]).scaled_add(1.0, shape);
            // The root's rows as columns, and `λS` with the first coordinate it acts on.
            let (root_columns, start, scaled) = match free {
                Some(free) => {
                    let root =
                        penalty_root_on_face(root.view(), free.slice(s![columns.clone(), ..]))
                            .map_err(|error| refused(error.to_string()))?;
                    let scaled = root.t().dot(&root) * *strength;
                    (root.reversed_axes(), 0, Cow::Owned(scaled))
                }
                None => {
                    let mut embedded = Array2::<f64>::zeros((p, root.nrows()));
                    embedded.slice_mut(s![columns.clone(), ..]).assign(&root.t());
                    (embedded, columns.start, Cow::Borrowed(scaled))
                }
            };
            rank_bounds.push(
                numerical_rank_bound(
                    hessian.view(),
                    scaled.view(),
                    start,
                    gam_runtime::resource::MemoryGovernor::global(),
                )
                .map_err(|error| refused(error.to_string()))?,
            );
            let solution = solve_columns(&root_columns).map_err(refused)?;
            let (trace, band) = gam_linalg::roundoff::solved_penalty_trace(
                *strength,
                root_columns.view(),
                solution.view(),
                hessian.view(),
                inverse_one_norm,
            )
            .map_err(refused)?;
            traces.push(trace);
            bands.push(band);
            ranks.push(root_columns.ncols().min(directions));
            if split == Some(k) {
                let (root_columns, solution) = match free {
                    Some(free) => (free.dot(&root_columns), free.dot(&solution)),
                    None => (root_columns, solution),
                };
                spent = (root_columns * solution).sum_axis(ndarray::Axis(1)) * *strength;
            }
        }
        let root = penalty_matrix_root(&shapes).map_err(|error| format!("penalty sum: {error}"))?;
        let rank = match free {
            Some(free) => penalty_root_on_face(root.view(), free.view())
                .map_err(|error| format!("penalty sum: {error}"))?
                .nrows(),
            None => root.nrows(),
        };
        let accounts = penalized_edf_bundle_within_bands(
            &traces,
            &bands,
            &rank_bounds,
            &ranks,
            directions,
            directions.saturating_sub(rank) as f64,
        )
        .map_err(|error| format!("accounting: {error}"))?;
        Ok(Self { accounts, split: spent })
    }
}

#[cfg(test)]
mod tests {
    use super::super::{EdfRankBound, EdfRankCertificate};
    use super::*;
    use ndarray::array;

    /// `strength·I` on the first two of three coefficients under `hessian`.
    fn spent(hessian: &Array2<f64>, strength: f64) -> EdfBundle {
        let ridge = ChargedPenalty::new(0, strength, Array2::eye(2)).expect("a ridge has a root");
        PenaltySpending::of(hessian, None, &[ridge], None).expect("the Hessian is regular").accounts
    }

    /// `H − S` is positive definite, so the rank bounds the trace. By hand, the inverse of
    /// `[[4, 1], [1, 3]]` is `[[3, −1], [−1, 4]]/11` with trace 7/11.
    #[test]
    fn a_penalty_spends_its_trace() {
        let edf = spent(&array![[4.0, 1.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 2.0]], 1.0);
        assert!(
            matches!(edf.rank_bound[0], EdfRankBound::Certified(EdfRankCertificate::Numerical { .. })),
            "{:?}",
            edf.rank_bound
        );
        let trace = 7.0 / 11.0;
        assert!((edf.penalty_block_trace[0] - trace).abs() < 1e-9, "{:?}", edf.penalty_block_trace);
        assert!((edf.edf_by_block[0] - (2.0 - trace)).abs() < 1e-9, "{:?}", edf.edf_by_block);
        assert!((edf.edf_total - (3.0 - trace)).abs() < 1e-9, "{}", edf.edf_total);
    }

    /// A penalty that shrinks its block away leaves no degree of freedom in it, only those of the
    /// straight line that it doesn't hold, and the number keeps its digits at every strength.
    #[test]
    fn a_strong_penalty_spends_its_rank_to_the_last_digits() {
        let bend = Array2::from_shape_fn((12, 14), |(row, col)| match col.checked_sub(row) {
            Some(0 | 2) => 1.0,
            Some(1) => -2.0,
            _ => 0.0,
        });
        let rows = Array2::from_shape_fn((60, 14), |(row, col)| {
            (0.21 * ((row + 1) * (col + 1)) as f64).sin()
        });
        let shape = bend.t().dot(&bend);
        for strength in [1e6, 1e8, 1e10, 1e12] {
            let hessian = rows.t().dot(&rows) + &shape * strength;
            let penalty = ChargedPenalty::new(0, strength, shape.clone()).expect("a root");
            let edf = PenaltySpending::of(&hessian, None, &[penalty], None)
                .expect("the Hessian is regular")
                .accounts;
            let curve = edf.edf_by_block[0];
            assert!((0.0..1e5 / strength + 1e-9).contains(&curve), "{strength:e}: {curve:e}");
            assert!((edf.edf_total - 2.0 - curve).abs() < 1e-9, "{strength:e}: {edf:?}");
        }
    }

    /// `H ⪰ λS` is what bounds a trace by the penalty's rank (#2901). `λS = 4I` is not below `H = ±I`,
    /// so its traces `±8` stand as they are.
    #[test]
    fn a_trace_without_its_bound_is_not_clamped_2901() {
        for sign in [1.0, -1.0] {
            let edf = spent(&(Array2::eye(3) * sign), 4.0);
            assert!(
                matches!(edf.rank_bound[0], EdfRankBound::Uncertified { smallest_pivot, band }
                    if smallest_pivot < -band),
                "{:?}",
                edf.rank_bound
            );
            assert!((edf.penalty_block_trace[0] - 8.0 * sign).abs() < 1e-12, "{edf:?}");
            assert!((edf.edf_by_block[0] - (2.0 - 8.0 * sign)).abs() < 1e-12, "{edf:?}");
            assert!((edf.edf_total - (3.0 - 8.0 * sign)).abs() < 1e-12, "{edf:?}");
        }
    }
}
