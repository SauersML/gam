use crate::custom_family::family_trait::CustomFamily;
use crate::{BlockWorkingSet, CustomFamilyError, ParameterBlockSpec, ParameterBlockState};
use gam_linalg::matrix::LinearOperator;
use ndarray::{Array1, Array2, s};

/// The joint Hessian that the working sets of uncoupled blocks make up.
pub(crate) fn block_diagonal_hessian<F: CustomFamily + ?Sized>(
    family: &F,
    block_states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
) -> Result<Array2<f64>, String> {
    let mismatch = |reason: String| {
        let reason = format!("the joint Hessian of uncoupled blocks: {reason}");
        CustomFamilyError::DimensionMismatch { reason }.to_string()
    };
    let sets = family.evaluate(block_states)?.blockworking_sets;
    if [sets.len(), specs.len()] != [block_states.len(); 2] {
        return Err(mismatch(format!(
            "{} working sets and {} specs for {} blocks",
            sets.len(),
            specs.len(),
            block_states.len()
        )));
    }
    let total = coefficient_count(block_states);
    let mut joint = Array2::<f64>::zeros((total, total));
    let mut start = 0;
    for (index, ((set, spec), state)) in sets.iter().zip(specs).zip(block_states).enumerate() {
        let hessian = match set {
            BlockWorkingSet::ExactNewton { hessian, .. } => hessian.to_dense(),
            BlockWorkingSet::Diagonal { working_weights: weights, .. }
            | BlockWorkingSet::NaturalDiagonal { observed_curvature: weights, .. } => {
                spec.design.diag_xtw_x(weights)?
            }
        };
        let width = state.beta.len();
        if hessian.dim() != (width, width) {
            return Err(mismatch(format!(
                "block {index} has {width} coefficients and a Hessian of {:?}",
                hessian.dim()
            )));
        }
        let block = start..start + width;
        joint.slice_mut(s![block.clone(), block]).assign(&hessian);
        start += width;
    }
    Ok(joint)
}

/// The first or second drift of a joint Hessian that does not depend on `β`: zero. `None` where it
/// does.
pub(crate) fn constant_hessian_drift<F: CustomFamily + ?Sized>(
    family: &F,
    block_states: &[ParameterBlockState],
    directions: &[&Array1<f64>],
) -> Result<Option<Array2<f64>>, String> {
    let total = coefficient_count(block_states);
    for direction in directions {
        validate_flat_direction_length(direction, total, "drift of the joint Hessian")?;
    }
    let constant = !family.exact_newton_joint_hessian_beta_dependent();
    Ok(constant.then(|| Array2::zeros((total, total))))
}

fn coefficient_count(block_states: &[ParameterBlockState]) -> usize {
    block_states.iter().map(|state| state.beta.len()).sum()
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
    Ok(())
}
