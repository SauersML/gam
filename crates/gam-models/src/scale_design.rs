use gam_linalg::matrix::DesignMatrix;
use gam_runtime::resource::LIBRARY_ROW_CHUNK_TARGET_BYTES;
use ndarray::Array1;

/// The number of leading columns of `design` that are constant over the rows of
/// positive weight, the intercept among them.
///
/// A column is constant when its centred sum of squares `Σ w x² − (Σ w x)²/Σ w`
/// is within the round-off of forming it. Both terms are sums of non-negative
/// numbers, so that round-off is Wilkinson's band on their sum: five operations
/// for each contributing row and three for the correction.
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
            for (j, &x) in row.iter().enumerate() {
                weighted_sum[j] += w * x;
                weighted_sum_sq[j] += w * x * x;
            }
        }
    }
    Ok(weighted_sum
        .iter()
        .zip(&weighted_sum_sq)
        .take_while(|&(&sum, &raw_ss)| {
            let mean_ss = sum * sum / total_weight;
            raw_ss - mean_ss
                <= gam_linalg::roundoff::accumulation_band(
                    5 * contributing_rows + 3,
                    raw_ss + mean_ss,
                )
        })
        .count())
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_linalg::matrix::DenseDesignMatrix;
    use ndarray::Array2;

    /// A constant column of any size counts, a column varying by one part in ten
    /// million does not, and a row of zero weight does not make a column vary.
    #[test]
    fn leading_constant_columns_are_counted_at_every_scale() {
        let n = 1000;
        let mut design = Array2::<f64>::ones((n, 4));
        design.column_mut(1).fill(1.0e6);
        design[[0, 1]] = -3.0;
        for (i, x) in design.column_mut(2).iter_mut().enumerate() {
            *x = 1.0e-7 * i as f64;
        }
        let mut weights = Array1::<f64>::ones(n);
        weights[0] = 0.0;
        let design = DesignMatrix::Dense(DenseDesignMatrix::from(design));
        assert_eq!(infer_non_intercept_start_design(&design, &weights), Ok(2));
        weights[1] = -1.0;
        assert!(infer_non_intercept_start_design(&design, &weights).is_err());
    }
}
