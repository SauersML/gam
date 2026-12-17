//! The directions of a candidate block that its anchors miss.

use faer::Side;
use gam_linalg::decision::equilibrate_gram;
use gam_linalg::faer_ndarray::{FaerEigh, fast_ab, fast_ata, fast_atb};
use gam_linalg::roundoff::{
    resolved_eigenvalue_band, resolved_eigenvalue_count, weighted_gram_assembly_band,
};
use ndarray::{Array1, Array2, Axis};

/// Orthonormal coefficient directions of `candidate` that the span of `anchors` does not
/// reproduce: those whose residual in the metric `diag(row_metric)` has resolved curvature.
pub fn directions_beyond_anchors(
    anchors: &Array2<f64>,
    candidate: &Array2<f64>,
    row_metric: &Array1<f64>,
) -> Result<Array2<f64>, String> {
    let rows = candidate.nrows();
    if row_metric.len() != rows || anchors.nrows() != rows {
        return Err(format!(
            "residual block: the candidate has {rows} rows, the row metric {} and the anchors {}",
            row_metric.len(),
            anchors.nrows()
        ));
    }
    let counts = |weight: &f64| weight.is_finite() && *weight >= 0.0;
    if let Some(row) = row_metric.iter().position(|weight| !counts(weight)) {
        return Err(format!(
            "residual block: row metric [{row}] = {} is not finite and nonnegative",
            row_metric[row]
        ));
    }
    let width = candidate.ncols();
    let root = row_metric.mapv(f64::sqrt).insert_axis(Axis(1));
    let anchors = anchors * &root;
    let candidate = candidate * &root;
    if width == 0 {
        return Ok(Array2::zeros((0, 0)));
    }

    let mut residual = candidate.clone();
    if !anchors.is_empty() {
        let (gram, scale) = equilibrate_gram(&fast_ata(&anchors));
        let (values, vectors) = eigensystem(&gram)?;
        let band =
            resolved_eigenvalue_band(&values.to_vec(), assembly_band(rows, gram.diag().sum()));
        let resolved: Vec<usize> = (0..values.len()).filter(|&i| values[i] > band).collect();
        let mut basis = vectors.select(Axis(1), &resolved);
        for (mut column, &index) in basis.columns_mut().into_iter().zip(&resolved) {
            column /= values[index].sqrt();
        }
        basis /= &scale.insert_axis(Axis(1));
        // The second pass removes what rounding left of the anchors in the first.
        for _ in 0..2 {
            let step = fast_ab(&basis, &fast_atb(&basis, &fast_atb(&anchors, &residual)));
            residual -= &fast_ab(&anchors, &step);
        }
    }

    // A direction is kept when its curvature is resolved relative to the
    // candidate's own columns, which have unit norm after `scale`.
    let scale = equilibrate_gram(&fast_ata(&candidate)).1;
    let gram = fast_ata(&residual);
    let relative = Array2::from_shape_fn(gram.dim(), |(i, j)| gram[[i, j]] / (scale[i] * scale[j]));
    let rank = resolved_eigenvalue_count(
        &eigensystem(&relative)?.0.to_vec(),
        assembly_band(rows, width as f64),
    );
    let (values, vectors) = eigensystem(&gram)?;
    let mut order: Vec<usize> = (0..width).collect();
    order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
    Ok(vectors.select(Axis(1), &order[..rank]))
}

/// Each summand of an equilibrated Gram rounds in one product and two scalings.
fn assembly_band(rows: usize, trace: f64) -> f64 {
    weighted_gram_assembly_band(rows, 3, trace)
}

fn eigensystem(gram: &Array2<f64>) -> Result<(Array1<f64>, Array2<f64>), String> {
    gram.eigh(Side::Lower)
        .map_err(|error| format!("residual block: Gram spectrum: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wave(rows: usize, frequency: f64) -> Array1<f64> {
        Array1::from_shape_fn(rows, |row| (row as f64 * frequency + 0.3).sin())
    }

    fn stack(columns: &[Array1<f64>]) -> Array2<f64> {
        let views: Vec<_> = columns.iter().map(|column| column.view()).collect();
        ndarray::stack(Axis(1), &views).expect("equal lengths")
    }

    /// The second candidate column is a combination of dependent anchors wherever a row counts, so
    /// the kept direction is the first one. Once every row counts, both are kept.
    #[test]
    fn the_row_metric_decides_what_the_anchors_reproduce() {
        let (a, b) = (wave(64, 0.07), wave(64, 0.13));
        let anchors = stack(&[a.clone(), b.clone(), 2.0 * &a - 0.5 * &b]);
        let mut nearly = 0.4 * &a - 0.7 * &b;
        nearly[5] += 1.0;
        let candidate = stack(&[wave(64, 0.31), nearly]);
        let mut metric = wave(64, 0.17).mapv(|value| 0.3 + value.abs());
        let kept = directions_beyond_anchors(&anchors, &candidate, &metric).expect("every row");
        assert_eq!(kept.dim(), (2, 2));
        metric[5] = 0.0;
        let kept = directions_beyond_anchors(&anchors, &candidate, &metric).expect("without row 5");
        assert_eq!(kept.dim(), (2, 1));
        assert!((kept[[0, 0]].abs() - 1.0).abs() < 1e-12 && kept[[1, 0]].abs() < 1e-6, "{kept}");
    }

    #[test]
    fn only_directions_the_anchors_miss_are_kept() {
        let anchors = stack(&[wave(40, 0.11), wave(40, 0.23)]);
        let metric = Array1::ones(40);
        let kept = |candidate: &Array2<f64>, anchors: &Array2<f64>| {
            directions_beyond_anchors(anchors, candidate, &metric).expect("residual").ncols()
        };
        assert_eq!(kept(&anchors, &anchors), 0);
        assert_eq!(kept(&stack(&[wave(40, 0.11), wave(40, 0.71)]), &anchors), 1);
        assert_eq!(kept(&anchors, &Array2::zeros((40, 0))), 2);
        assert_eq!(kept(&Array2::zeros((40, 0)), &anchors), 0);
    }

    #[test]
    fn invalid_row_metrics_are_refused() {
        let column = stack(&[wave(4, 0.5)]);
        for invalid in [-1.0, f64::NAN, f64::INFINITY] {
            let metric = ndarray::array![1.0, invalid, 1.0, 1.0];
            let error = directions_beyond_anchors(&column, &column, &metric).expect_err("metric");
            assert!(error.contains("[1]"), "{error}");
        }
    }
}
