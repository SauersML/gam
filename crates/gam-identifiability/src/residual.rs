//! Reparameterise a candidate block onto the directions its anchors miss.

use faer::Side;
use gam_linalg::decision::equilibrate_gram;
use gam_linalg::faer_ndarray::{FaerEigh, fast_ab, fast_ata, fast_atb};
use gam_linalg::roundoff::{
    resolved_eigenvalue_band, resolved_eigenvalue_count, weighted_gram_assembly_band,
};
use ndarray::{Array1, Array2, Axis};

/// The part `candidate·directions − anchors·anchor_correction` of a candidate
/// that is orthogonal to its anchors in the row metric.
#[derive(Clone, Debug)]
pub struct ResidualBlock {
    /// Orthonormal coefficient directions the anchors do not reproduce.
    pub directions: Array2<f64>,
    /// What each kept direction subtracts, per anchor column.
    pub anchor_correction: Array2<f64>,
}

/// Residualise `candidate` against the span of `anchors` in the metric
/// `diag(row_metric)`, keeping the directions whose curvature is resolved.
pub fn residualize_against_anchors(
    anchors: &Array2<f64>,
    candidate: &Array2<f64>,
    row_metric: &Array1<f64>,
) -> Result<ResidualBlock, String> {
    let rows = candidate.nrows();
    if row_metric.len() != rows || anchors.nrows() != rows {
        return Err(format!(
            "residual block: the candidate has {rows} rows, the row metric {} and the anchors {}",
            row_metric.len(),
            anchors.nrows()
        ));
    }
    if let Some(row) = row_metric.iter().position(|weight| !(weight.is_finite() && *weight >= 0.0)) {
        return Err(format!(
            "residual block: row metric [{row}] = {} is not finite and nonnegative",
            row_metric[row]
        ));
    }
    let width = candidate.ncols();
    let root = row_metric.mapv(f64::sqrt).insert_axis(Axis(1));
    let anchors = anchors * &root;
    let candidate = candidate * &root;
    let mut correction = Array2::<f64>::zeros((anchors.ncols(), width));
    if width == 0 {
        return Ok(ResidualBlock {
            directions: Array2::zeros((0, 0)),
            anchor_correction: correction,
        });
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
            correction += &step;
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
    let directions = vectors.select(Axis(1), &order[..rank]);
    Ok(ResidualBlock {
        anchor_correction: correction.dot(&directions),
        directions,
    })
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

    /// The correction is in raw anchor columns even when the anchors are rank
    /// deficient, so a caller can subtract `anchors(x)·correction` at new rows (#372).
    #[test]
    fn residual_is_orthogonal_to_every_raw_anchor_column() {
        let (a, b) = (wave(64, 0.07), wave(64, 0.13));
        let anchors = stack(&[a.clone(), b.clone(), 2.0 * &a - 0.5 * &b]);
        let candidate = stack(&[0.4 * &a + wave(64, 0.31), 0.7 * &b + wave(64, 0.53)]);
        let metric = wave(64, 0.17).mapv(|value| 0.3 + value.abs());
        let block = residualize_against_anchors(&anchors, &candidate, &metric).expect("residual");
        assert_eq!(block.directions.dim(), (2, 2));
        assert_eq!(block.anchor_correction.dim(), (3, 2));
        let residual = candidate.dot(&block.directions) - anchors.dot(&block.anchor_correction);
        let cross = anchors.t().dot(&(residual * &metric.insert_axis(Axis(1))));
        assert!(cross.iter().all(|value| value.abs() < 1e-10), "{cross:?}");
    }

    #[test]
    fn one_column_correction_is_the_weighted_projection() {
        let anchor = wave(32, 0.4);
        let candidate = 0.7 * &anchor + wave(32, 0.05);
        let metric = wave(32, 0.2).mapv(|value| 0.5 + value.abs());
        let block = residualize_against_anchors(
            &stack(&[anchor.clone()]),
            &stack(&[candidate.clone()]),
            &metric,
        )
        .expect("residual");
        let projection =
            (&metric * &anchor * &candidate).sum() / (&metric * &anchor * &anchor).sum();
        let coefficient = block.anchor_correction[[0, 0]] / block.directions[[0, 0]];
        assert!((coefficient - projection).abs() < 1e-12, "{coefficient} vs {projection}");
    }

    #[test]
    fn only_directions_the_anchors_miss_are_kept() {
        let anchors = stack(&[wave(40, 0.11), wave(40, 0.23)]);
        let metric = Array1::ones(40);
        let kept = |candidate: &Array2<f64>, anchors: &Array2<f64>| {
            residualize_against_anchors(anchors, candidate, &metric)
                .expect("residual")
                .directions
                .ncols()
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
            let error = residualize_against_anchors(&column, &column, &metric).expect_err("metric");
            assert!(error.contains("[1]"), "{error}");
        }
    }
}
