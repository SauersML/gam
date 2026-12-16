use gam_linalg::matrix::DesignMatrix;
use gam_runtime::resource::LIBRARY_ROW_CHUNK_TARGET_BYTES;
use ndarray::Array1;

/// The number of leading columns of `design` that are constant over the rows of
/// positive weight, the intercept among them.
///
/// A column is constant when its centred sum of squares `Σ w d² − (Σ w d)²/Σ w`,
/// `d = x − x₀` with `x₀` the column's first contributing entry, is within its
/// round-off. Forming it costs Wilkinson's band on the two terms: six operations
/// for each contributing row and three for the correction. The entries carry one
/// rounding each, which leaves at most `ε² Σ w x²`. Measured from `x₀` neither grows
/// with the distance of the column from zero.
pub fn infer_non_intercept_start_design(
    design: &DesignMatrix,
    weights: &Array1<f64>,
) -> Result<usize, String> {
    let (n, p) = (design.nrows(), design.ncols());
    if n != weights.len() {
        return Err(format!(
            "scale design has {n} rows, weights have {} entries",
            weights.len()
        ));
    }
    if let Some((row, weight)) = weights
        .iter()
        .enumerate()
        .find(|(_, weight)| !(weight.is_finite() && **weight >= 0.0))
    {
        return Err(format!(
            "scale design weight {row} must be finite and non-negative, got {weight}"
        ));
    }
    let total_weight = weights.sum();
    if !(total_weight.is_finite() && total_weight > 0.0) {
        return Err("scale design requires a positive finite total weight".to_string());
    }
    let mut origin: Option<Array1<f64>> = None;
    let mut raw_sum_sq = Array1::<f64>::zeros(p);
    let mut weighted_sum = Array1::<f64>::zeros(p);
    let mut weighted_sum_sq = Array1::<f64>::zeros(p);
    let mut contributing_rows = 0usize;
    let chunk_rows =
        (LIBRARY_ROW_CHUNK_TARGET_BYTES / (p.max(1) * std::mem::size_of::<f64>())).max(1);
    for start in (0..n).step_by(chunk_rows) {
        let rows = start..(start + chunk_rows).min(n);
        let chunk = design
            .try_row_chunk(rows.clone())
            .map_err(|error| format!("scale design rows {rows:?}: {error}"))?;
        for (row, &w) in chunk.rows().into_iter().zip(weights.slice(ndarray::s![rows])) {
            if w == 0.0 {
                continue;
            }
            contributing_rows += 1;
            let origin = origin.get_or_insert_with(|| row.to_owned());
            for (j, &x) in row.iter().enumerate() {
                let d = x - origin[j];
                raw_sum_sq[j] += w * x * x;
                weighted_sum[j] += w * d;
                weighted_sum_sq[j] += w * d * d;
            }
        }
    }
    Ok(weighted_sum
        .iter()
        .zip(&weighted_sum_sq)
        .zip(&raw_sum_sq)
        .take_while(|&((&sum, &shifted_ss), &raw_ss)| {
            let mean_ss = sum * sum / total_weight;
            shifted_ss - mean_ss
                <= gam_linalg::roundoff::accumulation_band(
                    6 * contributing_rows + 3,
                    shifted_ss + mean_ss,
                ) + f64::EPSILON * f64::EPSILON * raw_ss
        })
        .count())
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_linalg::matrix::DenseDesignMatrix;
    use ndarray::Array2;

    /// A constant column of any size counts, also with rounding noise in it. A small
    /// column that varies does not, nor does a time in seconds that varies by a part
    /// in 10⁸. A row of zero weight does not make a column vary.
    #[test]
    fn leading_constant_columns_are_counted_at_every_scale() {
        for (offset, step) in [(0.0, 1.0e-7), (1.7e9, 1.0e-2)] {
            leading_constant_columns_before(offset, step);
        }
    }

    fn leading_constant_columns_before(offset: f64, step: f64) {
        let n = 1000;
        let mut design = Array2::<f64>::ones((n, 4));
        design.column_mut(1).fill(1.0e6);
        design[[0, 1]] = -3.0;
        design[[7, 1]] = 1.0e6_f64.next_up();
        for (i, x) in design.column_mut(2).iter_mut().enumerate() {
            *x = offset + step * i as f64;
        }
        let mut weights = Array1::<f64>::ones(n);
        weights[0] = 0.0;
        let design = DesignMatrix::Dense(DenseDesignMatrix::from(design));
        assert_eq!(infer_non_intercept_start_design(&design, &weights), Ok(2));
        weights[1] = -1.0;
        assert!(infer_non_intercept_start_design(&design, &weights).is_err());
    }
}
