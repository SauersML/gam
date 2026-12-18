//! Random-intercept design held as group labels.

use super::gram::certify_signed_weights;
use super::operator::{DenseDesignOperator, LinearOperator, certified_quadratic_form_diag};
use super::sparse_factor::SparseFactor;
use gam_runtime::resource::MatrixMaterializationError;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayViewMut2};
use std::ops::Range;
use std::sync::Arc;

/// Implicit design operator for random-intercept effects.
///
/// Instead of materializing an n × q one-hot matrix, stores only the O(n)
/// integer group-label vector.  All matvecs and Gram assembly operate in O(n)
/// time and O(n + q) memory.
#[derive(Clone)]
pub struct RandomEffectOperator {
    /// For each observation, the column index of its group (0..num_groups),
    /// or `None` if the observation's level was not in the kept set (prediction
    /// with unseen levels).
    pub group_ids: Vec<Option<usize>>,
    /// Number of observations.
    pub n: usize,
    /// Number of groups (columns).
    pub num_groups: usize,
}

impl RandomEffectOperator {
    pub fn new(group_ids: Vec<Option<usize>>, num_groups: usize) -> Self {
        let n = group_ids.len();
        Self {
            group_ids,
            n,
            num_groups,
        }
    }

    /// `out += Yᵀ·diag(weights)·X` over the rows `rows`, the ones `y` and `weights` hold, in
    /// `O(rows × columns of Y)`.
    pub(super) fn add_weighted_cross(
        &self,
        rows: Range<usize>,
        y: ArrayView2<'_, f64>,
        weights: ArrayView1<'_, f64>,
        out: &mut Array2<f64>,
    ) {
        for ((level, y), &weight) in self.group_ids[rows].iter().zip(y.rows()).zip(weights) {
            if let &Some(g) = level
                && weight != 0.0
            {
                out.column_mut(g).scaled_add(weight, &y);
            }
        }
    }

    /// `Xᵀ·diag(weights)·Z` with the levels `Z` of another factor on the same rows: the weight of
    /// the rows that each pair of levels shares.
    pub(super) fn weighted_cross_with_levels(&self, other: &Self, weights: &Array1<f64>) -> Array2<f64> {
        let mut cross = Array2::<f64>::zeros((self.num_groups, other.num_groups));
        for ((a, b), &weight) in self.group_ids.iter().zip(&other.group_ids).zip(weights) {
            if let (&Some(a), &Some(b)) = (a, b) {
                cross[[a, b]] += weight;
            }
        }
        cross
    }
}

impl LinearOperator for RandomEffectOperator {
    fn nrows(&self) -> usize {
        self.n
    }

    fn ncols(&self) -> usize {
        self.num_groups
    }

    /// Forward: out\[i\] = β[group\[i\]], or 0 if unmatched.
    fn apply(&self, vector: &Array1<f64>) -> Array1<f64> {
        use rayon::prelude::*;
        let out: Vec<f64> = self
            .group_ids
            .par_iter()
            .map(|g| g.map(|g| vector[g]).unwrap_or(0.0))
            .collect();
        Array1::from(out)
    }

    /// Transpose: out\[g\] = Σ_{i: group\[i\]=g} v\[i\].
    fn apply_transpose(&self, vector: &Array1<f64>) -> Array1<f64> {
        let mut out = Array1::<f64>::zeros(self.num_groups);
        for i in 0..self.n {
            if let Some(g) = self.group_ids[i] {
                out[g] += vector[i];
            }
        }
        out
    }

    /// X'WX for a one-hot design is diagonal: D\[g,g\] = Σ_{i: group\[i\]=g} w\[i\].
    fn diag_xtw_x(&self, weights: &Array1<f64>) -> Result<Array2<f64>, String> {
        certify_signed_weights("RandomEffectOperator::diag_xtw_x", weights, self.n)?;
        let q = self.num_groups;
        let mut xtwx = Array2::<f64>::zeros((q, q));
        for i in 0..self.n {
            if let Some(g) = self.group_ids[i] {
                xtwx[[g, g]] += weights[i];
            }
        }
        Ok(xtwx)
    }

    /// Diagonal of X'WX: per-group weight sums.
    fn diag_gram(&self, weights: &Array1<f64>) -> Result<Array1<f64>, String> {
        certify_signed_weights("RandomEffectOperator::diag_gram", weights, self.n)?;
        let mut diag = Array1::<f64>::zeros(self.num_groups);
        for i in 0..self.n {
            if let Some(g) = self.group_ids[i] {
                diag[g] += weights[i];
            }
        }
        Ok(diag)
    }
}

impl DenseDesignOperator for RandomEffectOperator {
    fn sparse_factor(&self) -> Option<SparseFactor> {
        Some(SparseFactor::levels(Arc::new(self.clone())))
    }

    fn row_chunk_into(
        &self,
        rows: Range<usize>,
        mut out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), MatrixMaterializationError> {
        if out.nrows() != rows.end - rows.start || out.ncols() != self.num_groups {
            return Err(MatrixMaterializationError::MissingRowChunk {
                context: "RandomEffectOperator::row_chunk_into shape mismatch",
            });
        }
        out.fill(0.0);
        for (local, global) in rows.enumerate() {
            if let Some(g) = self.group_ids[global] {
                out[[local, g]] = 1.0;
            }
        }
        Ok(())
    }

    /// diag(X M X') for one-hot X: out\[i\] = M[group\[i\], group\[i\]].
    fn quadratic_form_diag(&self, middle: &Array2<f64>) -> Result<Array1<f64>, String> {
        use rayon::prelude::*;
        let out: Vec<f64> = self
            .group_ids
            .par_iter()
            .map(|g| g.map(|g| middle[[g, g]]).unwrap_or(0.0))
            .collect();
        certified_quadratic_form_diag("RandomEffectOperator", Array1::from(out))
    }
}
