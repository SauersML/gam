use crate::custom_family::family_trait::CustomFamily;
use gam_linalg::faer_ndarray::fast_atb;
use gam_linalg::matrix::{FiniteSignedWeightsView, LinearOperator};
use crate::{BlockWorkingSet, CustomFamilyError, ParameterBlockSpec, ParameterBlockState};
use ndarray::{Array1, Array2, Axis, s};
use std::ops::Range;

fn beta_widths(block_states: &[ParameterBlockState]) -> Vec<usize> {
    block_states.iter().map(|state| state.beta.len()).collect()
}

/// The widths of the blocks, whose specs have to agree with their coefficients.
fn checked_widths(
    block_states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    context: &str,
) -> Result<Vec<usize>, String> {
    let widths = beta_widths(block_states);
    let declared = specs.iter().map(|spec| spec.design.ncols()).collect::<Vec<_>>();
    if widths != declared {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "{context}: the designs have {declared:?} columns, the coefficients {widths:?}"
            ),
        }
        .to_string());
    }
    Ok(widths)
}

/// The block-diagonal matrix of `local(index, columns)` over blocks of these widths, or
/// `None` as soon as one block has no matrix.
fn block_diagonal(
    context: &str,
    widths: &[usize],
    mut local: impl FnMut(usize, Range<usize>) -> Result<Option<Array2<f64>>, String>,
) -> Result<Option<Array2<f64>>, String> {
    let total = widths.iter().sum::<usize>();
    let mut joint = Array2::<f64>::zeros((total, total));
    let mut start = 0;
    for (index, &width) in widths.iter().enumerate() {
        let block = start..start + width;
        let Some(matrix) = local(index, block.clone())? else {
            return Ok(None);
        };
        if matrix.dim() != (width, width) {
            return Err(CustomFamilyError::DimensionMismatch {
                reason: format!(
                    "{context}: block {index} is {}x{}, expected {width}x{width}",
                    matrix.nrows(),
                    matrix.ncols()
                ),
            }
            .to_string());
        }
        joint.slice_mut(s![block.clone(), block]).assign(&matrix);
        start += width;
    }
    Ok(Some(joint))
}

/// The working sets of the family at `block_states`, one per block.
fn working_sets<F: CustomFamily + ?Sized>(
    family: &F,
    block_states: &[ParameterBlockState],
    context: &str,
) -> Result<Vec<BlockWorkingSet>, String> {
    let sets = family.evaluate(block_states)?.blockworking_sets;
    if sets.len() != block_states.len() {
        return Err(format!(
            "{context}: {} working sets for {} blocks",
            sets.len(),
            block_states.len()
        ));
    }
    Ok(sets)
}

/// The joint Hessian that the working sets of uncoupled blocks make up.
pub(crate) fn block_diagonal_hessian<F: CustomFamily + ?Sized>(
    family: &F,
    block_states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
) -> Result<Option<Array2<f64>>, String> {
    let context = "the joint Hessian of uncoupled blocks";
    let sets = working_sets(family, block_states, context)?;
    let widths = checked_widths(block_states, specs, context)?;
    block_diagonal(context, &widths, |index, _| {
        Ok(Some(match &sets[index] {
            BlockWorkingSet::ExactNewton { hessian, .. } => hessian.to_dense(),
            BlockWorkingSet::Diagonal {
                working_weights, ..
            }
            | BlockWorkingSet::NaturalDiagonal {
                observed_curvature: working_weights,
                ..
            } => specs[index]
                .design
                .xt_diag_x_signed_op(FiniteSignedWeightsView::try_from_array(working_weights)?)?,
        }))
    })
}

/// The first or second drift of a joint Hessian that does not depend on `β`: zero. `None` where it
/// does.
pub(crate) fn constant_hessian_drift<F: CustomFamily + ?Sized>(
    family: &F,
    block_states: &[ParameterBlockState],
    directions: &[&Array1<f64>],
) -> Result<Option<Array2<f64>>, String> {
    let total = beta_widths(block_states).iter().sum::<usize>();
    for direction in directions {
        validate_flat_direction_length(direction, total, "drift of the joint Hessian")?;
    }
    let constant = !family.exact_newton_joint_hessian_beta_dependent();
    Ok(constant.then(|| Array2::zeros((total, total))))
}

/// The second drift of the joint Hessian of uncoupled blocks, from each block's `D²H_b[u_b, v_b]`.
pub(crate) fn block_diagonal_second_hessian_drift<F: CustomFamily + ?Sized>(
    family: &F,
    block_states: &[ParameterBlockState],
    d_beta_u_flat: &Array1<f64>,
    d_betav_flat: &Array1<f64>,
) -> Result<Option<Array2<f64>>, String> {
    let context = "the second drift of uncoupled blocks";
    block_diagonal(context, &beta_widths(block_states), |index, block| {
        family.exact_newton_hessian_second_directional_derivative(
            block_states,
            index,
            &d_beta_u_flat.slice(s![block.clone()]).to_owned(),
            &d_betav_flat.slice(s![block]).to_owned(),
        )
    })
}

/// The drift of the joint Hessian of uncoupled blocks along `d_beta_flat`: what the family gives
/// for a block's own Hessian, else the motion of the block's working weights and design.
pub(crate) fn block_diagonal_hessian_drift<F: CustomFamily + ?Sized>(
    family: &F,
    block_states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    d_beta_flat: &Array1<f64>,
) -> Result<Option<Array2<f64>>, String> {
    let context = "the drift of uncoupled blocks";
    let widths = checked_widths(block_states, specs, context)?;
    let mut sets = None;
    block_diagonal(context, &widths, |index, block| {
        let direction = d_beta_flat.slice(s![block]).to_owned();
        let supplied =
            family.exact_newton_hessian_directional_derivative(block_states, index, &direction)?;
        if supplied.is_some() {
            return Ok(supplied);
        }
        if sets.is_none() {
            sets = Some(working_sets(family, block_states, context)?);
        }
        match sets.as_ref().map(|sets| &sets[index]) {
            Some(
                BlockWorkingSet::Diagonal { working_weights: weights, .. }
                | BlockWorkingSet::NaturalDiagonal { observed_curvature: weights, .. },
            ) => {
                let spec = &specs[index];
                weighted_block_drift(family, block_states, index, spec, weights, &direction)
            }
            Some(BlockWorkingSet::ExactNewton { .. }) | None => Ok(None),
        }
    })
}

/// `D_β(XᵀWX)` of block `index` along `direction`, where the weights and the design of the block
/// can both move. `None` where the family does not say how the weights move.
fn weighted_block_drift<F: CustomFamily + ?Sized>(
    family: &F,
    block_states: &[ParameterBlockState],
    index: usize,
    spec: &ParameterBlockSpec,
    weights: &Array1<f64>,
    direction: &Array1<f64>,
) -> Result<Option<Array2<f64>>, String> {
    let design = spec.solver_design();
    let mut d_eta = design.apply(direction);
    let mut moved_design = None;
    if let Some(geometry) =
        family.block_geometry_directional_derivative(block_states, index, spec, direction)?
    {
        let shape = (design.nrows(), direction.len());
        if geometry.d_offset.len() != shape.0
            || geometry.d_design.as_ref().is_some_and(|moved| moved.dim() != shape)
        {
            return Err(CustomFamilyError::DimensionMismatch {
                reason: format!(
                    "block {index}: the motion of its geometry has {} offsets and a design of \
                     {:?}, expected {shape:?}",
                    geometry.d_offset.len(),
                    geometry.d_design.as_ref().map(Array2::dim)
                ),
            }
            .to_string());
        }
        d_eta += &geometry.d_offset;
        moved_design = geometry.d_design;
        if let Some(moved) = moved_design.as_ref() {
            d_eta += &moved.dot(&block_states[index].beta);
        }
    }
    let Some(d_weights) =
        family.diagonalworking_weights_directional_derivative(block_states, index, &d_eta)?
    else {
        return Ok(None);
    };
    let mut drift =
        design.xt_diag_x_signed_op(FiniteSignedWeightsView::try_from_array(&d_weights)?)?;
    if let Some(moved) = moved_design {
        let weighted = design.to_dense() * &weights.view().insert_axis(Axis(1));
        let half = fast_atb(&moved, &weighted);
        drift += &half;
        drift += &half.t();
    }
    Ok(Some(drift))
}

pub(crate) fn validate_flat_direction_length(
    direction: &Array1<f64>,
    expected: usize,
    context: &str,
) -> Result<(), String> {
    if direction.len() != expected {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "{context}: direction length mismatch: got {}, expected {expected}",
                direction.len()
            ),
        }
        .to_string());
    }
    Ok::<(), _>(())
}
