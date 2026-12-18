//! The derivatives of a design as matrices, and those of a design some of whose columns are one
//! smooth's and some another's.

use crate::{BasisError, CustomFamilyPsiDerivativeOperator, PsiDerivative};
use gam_linalg::faer_ndarray::fast_atv;
use ndarray::{Array1, Array2, ArrayView1, ArrayViewMut1, s};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

/// Derivatives of one design as matrices.
#[derive(Clone, Debug)]
pub struct PsiDerivativeMatrices {
    rows: usize,
    columns: usize,
    matrices: HashMap<PsiDerivative, Array2<f64>>,
}

/// The order of the two coordinates makes no other derivative.
fn in_order(derivative: PsiDerivative) -> PsiDerivative {
    match derivative {
        PsiDerivative::Second(a, b) => PsiDerivative::Second(a.min(b), a.max(b)),
        first => first,
    }
}

impl PsiDerivativeMatrices {
    pub fn new(
        rows: usize,
        columns: usize,
        matrices: impl IntoIterator<Item = (PsiDerivative, Array2<f64>)>,
    ) -> Result<Self, BasisError> {
        let matrices: HashMap<_, _> =
            matrices.into_iter().map(|(which, matrix)| (in_order(which), matrix)).collect();
        if let Some((which, matrix)) =
            matrices.iter().find(|(_, matrix)| matrix.dim() != (rows, columns))
        {
            crate::bail_dim_basis!(
                "the derivative {which:?} of a {rows}x{columns} design is {:?}",
                matrix.dim()
            );
        }
        Ok(Self { rows, columns, matrices })
    }

    pub fn get(&self, derivative: PsiDerivative) -> Option<&Array2<f64>> {
        self.matrices.get(&in_order(derivative))
    }

    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut Array2<f64>> {
        self.matrices.values_mut()
    }

    fn known(&self, derivative: PsiDerivative) -> Result<&Array2<f64>, BasisError> {
        self.get(derivative).ok_or_else(|| {
            BasisError::Other(format!("there is no matrix of the derivative {derivative:?}"))
        })
    }
}

impl CustomFamilyPsiDerivativeOperator for PsiDerivativeMatrices {
    fn n_data(&self) -> usize {
        self.rows
    }

    fn p_out(&self) -> usize {
        self.columns
    }

    fn forward(
        &self,
        derivative: PsiDerivative,
        u: &ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>, BasisError> {
        Ok(self.known(derivative)?.dot(u))
    }

    fn transpose(
        &self,
        derivative: PsiDerivative,
        v: &ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>, BasisError> {
        Ok(fast_atv(self.known(derivative)?, v))
    }

    fn row_chunk(
        &self,
        derivative: PsiDerivative,
        rows: Range<usize>,
    ) -> Result<Array2<f64>, BasisError> {
        Ok(self.known(derivative)?.slice(s![rows, ..]).to_owned())
    }

    fn row_into(
        &self,
        derivative: PsiDerivative,
        row: usize,
        mut out: ArrayViewMut1<'_, f64>,
    ) -> Result<(), BasisError> {
        out.assign(&self.known(derivative)?.row(row));
        Ok(())
    }
}

/// How the columns of one smooth move with the coordinates of several.
#[derive(Clone)]
pub enum PsiDerivativePart {
    /// With its own, which are `axes` among all of them.
    Own { operator: Arc<dyn CustomFamilyPsiDerivativeOperator>, axes: Range<usize> },
    /// With those of others too. A derivative without a matrix is zero.
    Matrices(PsiDerivativeMatrices),
}

impl PsiDerivativePart {
    /// The operator that has `derivative`, and its name there. `None` where the columns stand still.
    fn moved_by(
        &self,
        derivative: PsiDerivative,
    ) -> Option<(&dyn CustomFamilyPsiDerivativeOperator, PsiDerivative)> {
        match self {
            Self::Own { operator, axes } => {
                let own = |axis: usize| axes.contains(&axis).then(|| axis - axes.start);
                let derivative = match derivative {
                    PsiDerivative::First(a) => PsiDerivative::First(own(a)?),
                    PsiDerivative::Second(a, b) => PsiDerivative::Second(own(a)?, own(b)?),
                };
                Some((operator.as_ref(), derivative))
            }
            Self::Matrices(matrices) => {
                matrices.get(derivative)?;
                Some((matrices, derivative))
            }
        }
    }

    /// The derivative as a matrix, or `None` where the columns stand still.
    pub fn matrix(&self, derivative: PsiDerivative) -> Result<Option<Array2<f64>>, BasisError> {
        self.moved_by(derivative)
            .map(|(operator, derivative)| operator.row_chunk(derivative, 0..operator.n_data()))
            .transpose()
    }
}

/// The derivatives of a design that has the columns of several smooths.
pub struct JointPsiDerivatives {
    rows: usize,
    columns: usize,
    parts: Vec<(Range<usize>, PsiDerivativePart)>,
}

impl JointPsiDerivatives {
    /// `parts` with the columns that each has among the `columns` of the design.
    pub fn new(rows: usize, columns: usize, parts: Vec<(Range<usize>, PsiDerivativePart)>) -> Self {
        Self { rows, columns, parts }
    }

    fn moved_by(
        &self,
        derivative: PsiDerivative,
    ) -> impl Iterator<Item = (Range<usize>, &dyn CustomFamilyPsiDerivativeOperator, PsiDerivative)>
    {
        self.parts.iter().filter_map(move |(columns, part)| {
            let (operator, derivative) = part.moved_by(derivative)?;
            Some((columns.clone(), operator, derivative))
        })
    }
}

impl CustomFamilyPsiDerivativeOperator for JointPsiDerivatives {
    fn n_data(&self) -> usize {
        self.rows
    }

    fn p_out(&self) -> usize {
        self.columns
    }

    fn forward(
        &self,
        derivative: PsiDerivative,
        u: &ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>, BasisError> {
        assert_eq!(u.len(), self.columns);
        let mut out = Array1::zeros(self.rows);
        for (columns, operator, derivative) in self.moved_by(derivative) {
            out += &operator.forward(derivative, &u.slice(s![columns]))?;
        }
        Ok(out)
    }

    fn transpose(
        &self,
        derivative: PsiDerivative,
        v: &ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>, BasisError> {
        let mut out = Array1::zeros(self.columns);
        for (columns, operator, derivative) in self.moved_by(derivative) {
            out.slice_mut(s![columns]).assign(&operator.transpose(derivative, v)?);
        }
        Ok(out)
    }

    fn row_chunk(
        &self,
        derivative: PsiDerivative,
        rows: Range<usize>,
    ) -> Result<Array2<f64>, BasisError> {
        let mut out = Array2::zeros((rows.len(), self.columns));
        for (columns, operator, derivative) in self.moved_by(derivative) {
            out.slice_mut(s![.., columns]).assign(&operator.row_chunk(derivative, rows.clone())?);
        }
        Ok(out)
    }

    fn row_into(
        &self,
        derivative: PsiDerivative,
        row: usize,
        mut out: ArrayViewMut1<'_, f64>,
    ) -> Result<(), BasisError> {
        out.fill(0.0);
        for (columns, operator, derivative) in self.moved_by(derivative) {
            operator.row_into(derivative, row, out.slice_mut(s![columns]))?;
        }
        Ok(())
    }
}
