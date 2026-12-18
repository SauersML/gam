//! Refits of the augmented rows, the test row last: what the conformal sets are held to.

use super::*;

/// `x` with `row` below it.
pub(super) fn with_row(x: &Array2<f64>, row: &Array1<f64>) -> Array2<f64> {
    let n = x.nrows();
    Array2::from_shape_fn((n + 1, x.ncols()), |(i, j)| if i < n { x[[i, j]] } else { row[j] })
}

/// `y` with `value` after it.
pub(super) fn with_value(y: &Array1<f64>, value: f64) -> Array1<f64> {
    y.iter().copied().chain([value]).collect()
}

/// `argmin ‖y − Xβ‖² + βᵀSβ`.
pub(super) fn penalized_fit(x: &Array2<f64>, y: &Array1<f64>, s: &Array2<f64>) -> Array1<f64> {
    let normal = x.t().dot(x) + s;
    normal.cholesky(Side::Lower).expect("an SPD normal matrix").solvevec(&x.t().dot(y))
}

/// Whether the last row is kept at `α`: the rank of its absolute residual at `beta` among all rows,
/// its own tie and every other weighted by `u`.
pub(super) fn keeps_last_row(
    x: &Array2<f64>,
    y: &Array1<f64>,
    beta: &Array1<f64>,
    alpha: f64,
    u: f64,
) -> bool {
    let scores = (y - &x.dot(beta)).mapv_into(f64::abs);
    let test = scores[scores.len() - 1];
    let greater = scores.iter().filter(|&&score| score > test).count();
    let tied = scores.iter().filter(|&&score| score == test).count();
    greater as f64 + u * tied as f64 > alpha * scores.len() as f64
}

pub(super) fn contains(set: &FullConformalSet, z: f64) -> bool {
    set.intervals.iter().any(|piece| piece.contains(z))
}
