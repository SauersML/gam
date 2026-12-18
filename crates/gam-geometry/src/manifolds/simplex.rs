use ndarray::{Array2, ArrayView1, ArrayView2, Axis};

use crate::normalize_weights;

pub(crate) fn validate_simplex_array(points: ArrayView2<'_, f64>) -> Result<(), String> {
    let (n, d) = points.dim();
    if n == 0 || d < 2 {
        return Err(
            "simplex values must have at least one row and at least two columns".to_string(),
        );
    }
    if let Some(((row, col), value)) = points.indexed_iter().find(|(_, v)| !v.is_finite()) {
        return Err(format!(
            "simplex values must contain only finite values; got {value} at ({row}, {col})"
        ));
    }
    Ok(())
}

pub fn closure(points: ArrayView2<'_, f64>) -> Result<Array2<f64>, String> {
    validate_simplex_array(points)?;
    let (n, d) = points.dim();
    let mut out = Array2::<f64>::zeros((n, d));
    for row in 0..n {
        let mut scale = 0.0_f64;
        for col in 0..d {
            let v = points[[row, col]];
            if v < 0.0 {
                return Err("simplex values must be non-negative".to_string());
            }
            scale = scale.max(v);
        }
        if scale <= 0.0 {
            return Err("simplex rows must have positive total mass".to_string());
        }
        // Closure is homogeneous of degree zero. Scaling first keeps a finite
        // positive row normalizable even when its unscaled sum overflows.
        let total = points.row(row).iter().map(|v| v / scale).sum::<f64>();
        for col in 0..d {
            out[[row, col]] = (points[[row, col]] / scale) / total;
        }
    }
    Ok(out)
}

fn require_positive(comp: ArrayView2<'_, f64>, label: &str) -> Result<(), String> {
    for value in comp.iter() {
        if *value <= 0.0 {
            return Err(format!("{label} require strictly positive simplex values"));
        }
    }
    Ok(())
}

pub fn simplex_frechet_mean(
    points: ArrayView2<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
) -> Result<Vec<f64>, String> {
    let coords = clr(points)?;
    let (n, d) = coords.dim();
    let w = normalize_weights(n, weights)?;
    let mut mean_log = vec![0.0_f64; d];
    for row in 0..n {
        for col in 0..d {
            mean_log[col] += w[row] * coords[[row, col]];
        }
    }
    let mut max_v = f64::NEG_INFINITY;
    for &v in mean_log.iter() {
        if v > max_v {
            max_v = v;
        }
    }
    let mut total = 0.0_f64;
    let mut out = vec![0.0_f64; d];
    for col in 0..d {
        let e = (mean_log[col] - max_v).exp();
        out[col] = e;
        total += e;
    }
    for value in out.iter_mut() {
        *value /= total;
    }
    Ok(out)
}

/// Centered log-ratio coordinates: `clr(x)_j = ln x_j - mean_k ln x_k` after
/// closure. Requires strictly positive compositions.
pub fn clr(values: ArrayView2<'_, f64>) -> Result<Array2<f64>, String> {
    validate_simplex_array(values)?;
    require_positive(values, "CLR coordinates")?;
    let (n, d) = values.dim();
    let mut out = Array2::<f64>::zeros((n, d));
    for row in 0..n {
        let mut sum_log = 0.0_f64;
        for col in 0..d {
            // The closure's common log normalizer cancels under centering.
            // Taking logs first also preserves parts that underflow on closure.
            let lg = values[[row, col]].ln();
            out[[row, col]] = lg;
            sum_log += lg;
        }
        let mean = sum_log / (d as f64);
        for col in 0..d {
            out[[row, col]] -= mean;
        }
    }
    Ok(out)
}

/// The logarithm at `base` in Aitchison geometry, as centred log-ratios.
pub fn simplex_log_map(
    values: ArrayView2<'_, f64>,
    base: ArrayView1<'_, f64>,
) -> Result<Array2<f64>, String> {
    if values.ncols() != base.len() {
        return Err("simplex values and base point have different dimensions".to_string());
    }
    Ok(clr(values)? - &clr(base.insert_axis(Axis(0)))?)
}

/// The composition each row of centred log-ratios `tangent` leads to from `base`, the
/// inverse of [`simplex_log_map`].
pub fn simplex_exp_map(
    tangent: ArrayView2<'_, f64>,
    base: ArrayView1<'_, f64>,
) -> Result<Array2<f64>, String> {
    let base_row = base.insert_axis(Axis(0));
    validate_simplex_array(base_row)?;
    require_positive(base_row, "simplex exp map")?;
    if tangent.ncols() != base.len() {
        return Err("CLR tangent dimension must equal simplex dimension".to_string());
    }
    if let Some(((row, col), value)) = tangent.indexed_iter().find(|(_, v)| !v.is_finite()) {
        return Err(format!(
            "simplex exp map tangent must contain only finite values; got {value} at ({row}, {col})"
        ));
    }
    let mut out = &tangent + &base_row.mapv(f64::ln);
    for mut row in out.rows_mut() {
        let largest = row.fold(f64::NEG_INFINITY, |largest, &value| largest.max(value));
        row.mapv_inplace(|value| (value - largest).exp());
        let total = row.sum();
        row /= total;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn what_is_not_a_composition_is_refused() {
        let base = array![0.25, 0.45, 0.30];
        let boundary = array![1.0, 0.0, 0.0];
        for (error, reason) in [
            (closure(Array2::zeros((0, 3)).view()).unwrap_err(), "at least one row"),
            (closure(array![[0.5]].view()).unwrap_err(), "at least two columns"),
            (closure(array![[0.5, f64::NAN]].view()).unwrap_err(), "finite"),
            (closure(array![[1.0, -0.5]].view()).unwrap_err(), "non-negative"),
            (closure(array![[0.0, 0.0]].view()).unwrap_err(), "positive total mass"),
            (clr(array![[0.0, 1.0]].view()).unwrap_err(), "strictly positive"),
            (
                simplex_exp_map(array![[0.1, -0.05, -0.05]].view(), boundary.view()).unwrap_err(),
                "strictly positive",
            ),
            (
                simplex_exp_map(array![[f64::INFINITY, 0.0, 0.0]].view(), base.view()).unwrap_err(),
                "finite",
            ),
        ] {
            assert!(error.contains(reason), "{error}");
        }
    }

    #[test]
    fn closure_is_scale_invariant_when_the_row_sum_overflows() {
        let m = array![[f64::MAX, f64::MAX], [f64::MAX, 0.5 * f64::MAX]];
        let c = closure(m.view()).unwrap();
        assert_eq!(c[[0, 0]], 0.5);
        assert_eq!(c[[0, 1]], 0.5);
        assert!((c[[1, 0]] - 2.0 / 3.0).abs() < f64::EPSILON);
        assert!((c[[1, 1]] - 1.0 / 3.0).abs() < f64::EPSILON);
    }

    #[test]
    fn log_ratios_preserve_positive_parts_that_underflow_under_closure() {
        let m = array![[1.0e-300_f64, 1.0e300]];
        let expected = 300.0 * 10.0_f64.ln();
        let centered = clr(m.view()).unwrap();
        assert!((centered[[0, 0]] + expected).abs() < 2.0e-13);
        assert!((centered[[0, 1]] - expected).abs() < 2.0e-13);
    }

    #[test]
    fn frechet_mean_preserves_extreme_compositions_and_weight_scale() {
        // Componentwise geometric means are both one, so their closure is
        // uniform even though closing each input loses one positive part.
        let m = array![[1.0e-300_f64, 1.0e300], [1.0e300, 1.0e-300]];
        let weights = array![f64::MAX, f64::MAX];
        let mean = simplex_frechet_mean(m.view(), Some(weights.view())).unwrap();
        assert_eq!(mean, vec![0.5, 0.5]);

        let unequal = array![[0.8_f64, 0.2], [0.6, 0.4]];
        let mean = simplex_frechet_mean(unequal.view(), Some(weights.view())).unwrap();
        let expected = 6.0_f64.sqrt() / (6.0_f64.sqrt() + 1.0);
        assert!((mean[0] - expected).abs() < 2.0 * f64::EPSILON);
    }

    #[test]
    fn simplex_log_exp_uses_logarithmic_base_without_closure_underflow() {
        let base = array![1.0e-300_f64, 1.0e300];
        let point = array![[0.5_f64, 0.5]];
        let tangent = simplex_log_map(point.view(), base.view()).unwrap();
        let recovered = simplex_exp_map(tangent.view(), base.view()).unwrap();
        assert!((recovered[[0, 0]] - 0.5).abs() < 1.0e-13);
        assert!((recovered[[0, 1]] - 0.5).abs() < 1.0e-13);
    }
}
