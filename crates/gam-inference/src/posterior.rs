use gam_math::quantile::quantile_from_sorted;
use gam_models::fit_orchestration::{FitFailure, WorkflowError};
use ndarray::{Array2, ArrayView2};

/// The equal-tailed posterior credible interval of every coefficient, its lower and its upper end
/// in a row, from a matrix with one draw per row.
///
/// A draw that is not finite is a failed step of the sampler and no value of the posterior, so it
/// is refused with its place: among sorted draws it would shift every quantile.
pub fn credible_interval(
    draws: ArrayView2<'_, f64>,
    level: f64,
) -> Result<Array2<f64>, WorkflowError> {
    if !(level > 0.0 && level < 1.0) {
        return Err(format!("interval level must lie in (0, 1); got {level}").into());
    }
    if draws.nrows() == 0 {
        let reason = "a credible interval needs at least one posterior draw";
        return Err(FitFailure::input(reason).into());
    }
    if let Some(((draw, coefficient), value)) =
        draws.indexed_iter().find(|(_, value)| !value.is_finite())
    {
        return Err(FitFailure::input(format!(
            "coefficient {coefficient} of posterior draw {draw} is not finite: {value}"
        ))
        .into());
    }
    let tail = (1.0 - level) / 2.0;
    let mut intervals = Array2::zeros((draws.ncols(), 2));
    for (column, mut ends) in draws.columns().into_iter().zip(intervals.rows_mut()) {
        let mut column = column.to_vec();
        column.sort_unstable_by(f64::total_cmp);
        ends[0] = quantile_from_sorted(&column, tail);
        ends[1] = quantile_from_sorted(&column, 1.0 - tail);
    }
    Ok(intervals)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn zero_draws_rejects_credible_interval() {
        let none = Array2::zeros((0, 2));
        let err = credible_interval(none.view(), 0.95).expect_err("zero draws must fail");
        assert!(err.to_string().contains("at least one posterior draw"), "{err}");
    }

    #[test]
    fn credible_interval_brackets_sample_mean_with_draws() {
        let draws = array![[-2.0, 1.0], [-1.0, 2.0], [0.0, 3.0], [1.0, 4.0], [2.0, 5.0]];
        let ends = credible_interval(draws.view(), 0.80).expect("interval");
        for (ends, mean) in ends.rows().into_iter().zip([0.0, 3.0]) {
            assert!(ends[0] < mean && mean < ends[1], "{ends} around {mean}");
        }
    }

    /// A NaN or ±inf coefficient draw used to go through a comparator that
    /// ties NaN with every value, so the "sorted" column was in an arbitrary
    /// order and the interval was silent garbage. It is refused, naming the
    /// draw and coefficient.
    #[test]
    fn credible_interval_refuses_non_finite_draws_naming_the_cell() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut draws = Array2::from_shape_fn((40, 2), |(draw, j)| (2 * draw + j) as f64);
            draws[[17, 1]] = bad;
            let err = credible_interval(draws.view(), 0.9)
                .expect_err("a non-finite coefficient draw must be refused");
            assert!(
                err.to_string().contains("coefficient 1 of posterior draw 17"),
                "the error must name the offending cell: {err}"
            );
        }
    }

    /// Draws arriving in reverse order give the same interval as sorted draws.
    #[test]
    fn credible_interval_is_order_invariant() {
        let forward = Array2::from_shape_fn((101, 1), |(draw, _)| draw as f64 * 0.5);
        let reversed = Array2::from_shape_fn((101, 1), |(draw, _)| (100 - draw) as f64 * 0.5);
        let a = credible_interval(forward.view(), 0.9).expect("forward");
        let b = credible_interval(reversed.view(), 0.9).expect("reversed");
        assert_eq!(a, b);
        // numpy.quantile(linspace(0, 50, 101), [0.05, 0.95]) = [2.5, 47.5].
        assert!((a[[0, 0]] - 2.5).abs() < 1e-9 && (a[[0, 1]] - 47.5).abs() < 1e-9, "{a:?}");
    }
}
