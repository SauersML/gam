//! How a family's designs and penalties move with the hyperparameters `ψ`: the derivatives of one
//! block, the order of all outer coordinates that are not `ρ`, and the operator that gives a design
//! derivative without forming it.

use crate::{BasisError, PenaltyMatrix, PenaltyPsiDerivative};
use ndarray::{Array1, Array2, ArrayView1, ArrayViewMut1};
use std::any::Any;
use std::ops::Range;
use std::sync::Arc;

#[derive(Clone)]
pub struct CustomFamilyBlockPsiDerivative {
    pub penalty_index: Option<usize>,
    pub x_psi: Array2<f64>,
    pub s_psi: Array2<f64>,
    pub s_psi_components: Option<Vec<(usize, PenaltyPsiDerivative)>>,
    pub s_psi_penalty_components: Option<Vec<(usize, PenaltyMatrix)>>,
    pub x_psi_psi: Option<Vec<Array2<f64>>>,
    pub s_psi_psi: Option<Vec<Array2<f64>>>,
    pub s_psi_psi_components: Option<Vec<Vec<(usize, PenaltyPsiDerivative)>>>,
    pub s_psi_psi_penalty_components: Option<Vec<Vec<(usize, PenaltyMatrix)>>>,
    pub implicit_operator: Option<Arc<dyn CustomFamilyPsiDerivativeOperator>>,
    pub implicit_axis: usize,
    pub implicit_group_id: Option<usize>,
}

/// What one hyperparameter coordinate is.
///
/// The global order is: first the design and penalty coordinates, grouped by block; then the
/// family's own, in its local order. `derivative_index` counts within `block` in
/// [`CustomFamilyHyperLayout::design_derivative_blocks`]. A family coordinate has no block, so it
/// never enters the assembly of `X_psi` and `S_psi`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CustomFamilyHyperAxis {
    DesignPenalty {
        block: usize,
        derivative_index: usize,
    },
    Family {
        family_axis: usize,
    },
}

/// The order and the values of all hyperparameter coordinates, checked at construction.
///
/// The kind of a coordinate is stated, never inferred: one with empty `X_psi` and `S_psi` is still
/// a design/penalty coordinate.
#[derive(Clone)]
pub struct CustomFamilyHyperLayout {
    /// Shared between the clones of a layout, which a ψ workspace keeps.
    design_derivative_blocks: Arc<[Vec<CustomFamilyBlockPsiDerivative>]>,
    family_axes: Vec<usize>,
    values: Array1<f64>,
    design_axis_count: usize,
    axis_count: usize,
}

impl CustomFamilyHyperLayout {
    /// `family_axes` must be exactly `0..family_axes.len()`. The caller writes the list out, so
    /// that a new family parameter must be added at every call site and cannot be missing, doubled
    /// or out of order.
    pub fn new(
        design_derivative_blocks: Vec<Vec<CustomFamilyBlockPsiDerivative>>,
        family_axes: Vec<usize>,
        values: Array1<f64>,
    ) -> Result<Self, String> {
        for (expected, &actual) in family_axes.iter().enumerate() {
            if actual != expected {
                return Err(format!(
                    "custom-family hyper layout family axes must be contiguous and ordered: \
                     position {expected} carries family axis {actual}"
                ));
            }
        }
        let design_axis_count =
            design_derivative_blocks
                .iter()
                .try_fold(0usize, |count, derivatives| {
                    count.checked_add(derivatives.len()).ok_or_else(|| {
                        "custom-family hyper layout design-axis count exceeds usize".to_string()
                    })
                })?;
        let axis_count = design_axis_count
            .checked_add(family_axes.len())
            .ok_or_else(|| "custom-family hyper layout axis count exceeds usize".to_string())?;
        if values.len() != axis_count {
            return Err(format!(
                "custom-family hyper layout value length mismatch: got {}, expected {axis_count}",
                values.len()
            ));
        }
        if let Some((axis, value)) = values
            .iter()
            .copied()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(format!(
                "custom-family hyper layout axis {axis} has non-finite value {value}"
            ));
        }
        Ok(Self {
            design_derivative_blocks: design_derivative_blocks.into(),
            family_axes,
            values,
            design_axis_count,
            axis_count,
        })
    }

    pub fn block_count(&self) -> usize {
        self.design_derivative_blocks.len()
    }

    pub fn design_axis_count(&self) -> usize {
        self.design_axis_count
    }

    pub fn family_axis_count(&self) -> usize {
        self.family_axes.len()
    }

    pub fn len(&self) -> usize {
        self.axis_count
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn design_derivative_blocks(&self) -> &[Vec<CustomFamilyBlockPsiDerivative>] {
        &self.design_derivative_blocks
    }

    /// The value of each coordinate, in the order of [`Self::axis`].
    pub fn values(&self) -> &Array1<f64> {
        &self.values
    }

    /// What the coordinate at `global_index` is; `None` past the last one.
    pub fn axis(&self, global_index: usize) -> Option<CustomFamilyHyperAxis> {
        if global_index < self.design_axis_count {
            let mut remaining = global_index;
            return self.design_derivative_blocks.iter().enumerate().find_map(
                |(block, derivatives)| {
                    if remaining < derivatives.len() {
                        Some(CustomFamilyHyperAxis::DesignPenalty {
                            block,
                            derivative_index: remaining,
                        })
                    } else {
                        remaining -= derivatives.len();
                        None
                    }
                },
            );
        }
        let family_offset = global_index.checked_sub(self.design_axis_count)?;
        self.family_axes
            .get(family_offset)
            .copied()
            .map(|family_axis| CustomFamilyHyperAxis::Family { family_axis })
    }

    pub fn design_derivative(
        &self,
        global_index: usize,
    ) -> Option<(usize, usize, &CustomFamilyBlockPsiDerivative)> {
        match self.axis(global_index)? {
            CustomFamilyHyperAxis::DesignPenalty {
                block,
                derivative_index,
            } => self
                .design_derivative_blocks
                .get(block)?
                .get(derivative_index)
                .map(|derivative| (block, derivative_index, derivative)),
            CustomFamilyHyperAxis::Family { .. } => None,
        }
    }

    pub fn family_axis(&self, global_index: usize) -> Option<usize> {
        match self.axis(global_index)? {
            CustomFamilyHyperAxis::Family { family_axis } => Some(family_axis),
            CustomFamilyHyperAxis::DesignPenalty { .. } => None,
        }
    }
}

pub type SharedCustomFamilyHyperLayout = Arc<CustomFamilyHyperLayout>;

impl CustomFamilyBlockPsiDerivative {
    /// A derivative given by dense matrices, without an implicit operator.
    pub fn new(
        penalty_index: Option<usize>,
        x_psi: Array2<f64>,
        s_psi: Array2<f64>,
        s_psi_components: Option<Vec<(usize, Array2<f64>)>>,
        x_psi_psi: Option<Vec<Array2<f64>>>,
        s_psi_psi: Option<Vec<Array2<f64>>>,
        s_psi_psi_components: Option<Vec<Vec<(usize, Array2<f64>)>>>,
    ) -> Self {
        let derivatives = |parts: Vec<(usize, Array2<f64>)>| -> Vec<(usize, PenaltyPsiDerivative)> {
            parts.into_iter().map(|(penalty, matrix)| (penalty, matrix.into())).collect()
        };
        Self {
            penalty_index,
            x_psi,
            s_psi,
            s_psi_components: s_psi_components.map(derivatives),
            s_psi_penalty_components: None,
            x_psi_psi,
            s_psi_psi,
            s_psi_psi_components: s_psi_psi_components
                .map(|rows| rows.into_iter().map(derivatives).collect()),
            s_psi_psi_penalty_components: None,
            implicit_operator: None,
            implicit_axis: 0,
            implicit_group_id: None,
        }
    }
}

/// A derivative of a design in the coordinates `ψ` that move it, by their places among the axes of
/// one operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PsiDerivative {
    First(usize),
    /// In two coordinates, or twice in one.
    Second(usize, usize),
}

/// The derivatives `∂X` of a design, as products and rows.
pub trait CustomFamilyPsiDerivativeOperator: Send + Sync + Any {
    fn n_data(&self) -> usize;
    fn p_out(&self) -> usize;
    /// `(∂X)u`.
    fn forward(
        &self,
        derivative: PsiDerivative,
        u: &ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>, BasisError>;
    /// `(∂X)ᵀv`.
    fn transpose(
        &self,
        derivative: PsiDerivative,
        v: &ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>, BasisError>;
    /// Some rows of `∂X`.
    fn row_chunk(
        &self,
        derivative: PsiDerivative,
        rows: Range<usize>,
    ) -> Result<Array2<f64>, BasisError>;
    /// One row of `∂X`. Override it where that needs no matrix of one row.
    fn row_into(
        &self,
        derivative: PsiDerivative,
        row: usize,
        mut out: ArrayViewMut1<'_, f64>,
    ) -> Result<(), BasisError> {
        out.assign(&self.row_chunk(derivative, row..row + 1)?.row(0));
        Ok(())
    }
    /// `∂X` as a matrix, for small data. Fits use the products and the rows.
    fn matrix(&self, derivative: PsiDerivative) -> Result<Array2<f64>, BasisError> {
        self.row_chunk(derivative, 0..self.n_data())
    }
}
