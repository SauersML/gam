//! The blocks' coefficients with their predictors, and the linear constraints they keep.

use super::*;

pub(crate) fn buildblock_states<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
) -> Result<Vec<ParameterBlockState>, CustomFamilyError> {
    let mut states = Vec::with_capacity(specs.len());
    for (b, spec) in specs.iter().enumerate() {
        let p = spec.design.ncols();
        let beta = spec
            .initial_beta
            .clone()
            .unwrap_or_else(|| Array1::<f64>::zeros(p));
        let eta = with_block_geometry(family, &states, spec, b, |x, off| {
            let mut eta = x.matrixvectormultiply(&beta);
            eta += off;
            Ok(eta)
        })?;
        states.push(ParameterBlockState { beta, eta });
    }
    // The family's own projection reads the state of the block it projects, so it follows once
    // every state exists. The caller refreshes the predictors at the projected β.
    for b in 0..specs.len() {
        let raw = states[b].beta.clone();
        let projected = family.post_update_block_beta(&states, b, &specs[b], raw)?;
        states[b].beta.assign(&projected);
    }
    Ok(states)
}

pub(crate) fn refresh_all_block_etas<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    states: &mut [ParameterBlockState],
) -> Result<(), CustomFamilyError> {
    if family.block_geometry_is_dynamic() {
        for b in 0..specs.len() {
            refresh_single_block_eta(family, specs, states, b)?;
        }
        return Ok(());
    }

    use rayon::iter::{IntoParallelIterator, ParallelIterator};

    let refreshed_etas: Vec<Array1<f64>> = (0..specs.len())
        .into_par_iter()
        .map(|b| {
            specs[b]
                .solver_design()
                .matrixvectormultiply(&states[b].beta)
                + specs[b].solver_offset()
        })
        .collect();

    for (state, eta) in states.iter_mut().zip(refreshed_etas) {
        state.eta = eta;
    }
    Ok(())
}

fn refresh_single_block_eta<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    states: &mut [ParameterBlockState],
    block_idx: usize,
) -> Result<(), CustomFamilyError> {
    let spec = &specs[block_idx];
    let beta = states[block_idx].beta.clone();
    states[block_idx].eta = with_block_geometry(family, states, spec, block_idx, |x, off| {
        Ok(x.matrixvectormultiply(&beta) + off)
    })?;
    Ok(())
}

pub(crate) fn collect_block_linear_constraints<F: CustomFamily + ?Sized>(
    family: &F,
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
) -> Result<Vec<Option<ConstraintSet>>, CustomFamilyError> {
    let mut constraints = Vec::with_capacity(specs.len());
    for (block_idx, spec) in specs.iter().enumerate() {
        constraints.push(family.block_linear_constraints(states, block_idx, spec)?);
    }
    Ok(constraints)
}

/// Every inequality row of the family over all coefficients: the rows of each block in turn, then
/// those that read several blocks ([`CustomFamily::joint_linear_constraints`]).
pub(crate) fn joint_constraint_set<F: CustomFamily + ?Sized>(
    family: &F,
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
) -> Result<Option<ConstraintSet>, CustomFamilyError> {
    let ranges = block_param_ranges(specs);
    let total = ranges.last().map_or(0, |(_, end)| *end);
    let blocks = collect_block_linear_constraints(family, states, specs)?;
    let of_blocks = assemble_joint_linear_constraints(&blocks, &ranges, total)?;
    let Some(joint) = family.joint_linear_constraints(states, specs)? else {
        return Ok(of_blocks);
    };
    if joint.a.dim() != (joint.b.len(), total) {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "joint linear constraints of shape {:?} with {} bounds for {total} coefficients",
                joint.a.dim(),
                joint.b.len(),
            ),
        });
    }
    let Some(of_blocks) = of_blocks else {
        return Ok(Some(ConstraintSet::Dense(joint)));
    };
    let of_blocks = of_blocks.to_dense()?;
    Ok(Some(ConstraintSet::Dense(LinearInequalityConstraints {
        a: ndarray::concatenate![ndarray::Axis(0), of_blocks.a, joint.a],
        b: ndarray::concatenate![ndarray::Axis(0), of_blocks.b, joint.b],
    })))
}

/// Refuse a `change` by the family ([`CustomFamily::post_update_block_beta`]) that moves what a
/// constraint row reads. `largest` is the largest coefficient of the blocks it changed.
///
/// Such a repair hides a constraint from the solve, which takes its step under the rows of
/// [`CustomFamily::block_linear_constraints`]. The solve holds a binding row only up to its own
/// feasibility tolerance, so a change within it repairs nothing. A coefficient that no row reads is
/// the family's to choose, as in a block without rows.
pub(crate) fn reject_constrained_post_update_repair(
    constraints: &ConstraintSet,
    change: &Array1<f64>,
    largest: f64,
) -> Result<(), CustomFamilyError> {
    let worst = constraints
        .values(change.view())?
        .iter()
        .zip(&constraints.all_row_norms())
        .filter(|(_, norm)| **norm > 0.0)
        .fold(0.0_f64, |worst, (moved, norm)| worst.max(moved.abs() / norm));
    let tolerance = gam_solve::active_set::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL * (1.0 + largest);
    if worst > tolerance {
        return Err(CustomFamilyError::ConstraintViolation {
            reason: format!(
                "the family's update of a step moves a constraint row by {worst:.3e}, more than \
                 {tolerance:.3e}: a constraint belongs in block_linear_constraints, where the step \
                 is solved under it"
            ),
        });
    }
    Ok(())
}

pub(crate) fn assemble_joint_linear_constraints(
    block_constraints: &[Option<ConstraintSet>],
    ranges: &[(usize, usize)],
    total_p: usize,
) -> Result<Option<ConstraintSet>, CustomFamilyError> {
    if block_constraints.len() != ranges.len() {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "joint linear constraint assembly mismatch: {} blocks but {} ranges",
                block_constraints.len(),
                ranges.len()
            ),
        });
    }
    let total_rows = block_constraints
        .iter()
        .map(|constraints| constraints.as_ref().map_or(0, ConstraintSet::nrows))
        .sum::<usize>();
    if total_rows == 0 {
        return Ok(None);
    }
    for (block_idx, constraints_opt) in block_constraints.iter().enumerate() {
        let Some(constraints) = constraints_opt else {
            continue;
        };
        let (start, end) = ranges[block_idx];
        if constraints.ncols() != end - start {
            return Err(CustomFamilyError::DimensionMismatch { reason: format!(
                "joint linear constraint assembly mismatch for block {block_idx}: {} constraint columns, block width is {}",
                constraints.ncols(),
                end - start
            ) });
        }
    }
    let all_dense = block_constraints
        .iter()
        .all(|constraints| matches!(constraints, None | Some(ConstraintSet::Dense(_))));
    if all_dense {
        let mut a = Array2::<f64>::zeros((total_rows, total_p));
        let mut b = Array1::<f64>::zeros(total_rows);
        let mut row_offset = 0usize;
        for (block_idx, constraints_opt) in block_constraints.iter().enumerate() {
            let Some(ConstraintSet::Dense(constraints)) = constraints_opt else {
                continue;
            };
            let (start, end) = ranges[block_idx];
            let rows = constraints.a.nrows();
            a.slice_mut(s![row_offset..(row_offset + rows), start..end])
                .assign(&constraints.a);
            b.slice_mut(s![row_offset..(row_offset + rows)])
                .assign(&constraints.b);
            row_offset += rows;
        }
        return Ok(Some(ConstraintSet::Dense(LinearInequalityConstraints {
            a,
            b,
        })));
    }
    // One factored member keeps the joint system factored.
    let mut placed = Vec::new();
    for (block_idx, constraints_opt) in block_constraints.iter().enumerate() {
        let Some(constraints) = constraints_opt else {
            continue;
        };
        placed.push(gam_problem::PlacedConstraintBlock {
            col_start: ranges[block_idx].0,
            set: constraints.clone(),
        });
    }
    Ok(Some(ConstraintSet::block_diagonal(placed, total_p)?))
}

/// The rows of a tight face that carry a positive KKT multiplier at this mode (gam#2695).
///
/// At a constrained mode `∇E = Σ μᵢaᵢ` with `μ ≥ 0` over the active rows. A tight row with
/// `μᵢ = 0` touches the mode without holding it, and leaves it a half-space and not its own
/// hyperplane. The multipliers are the projection of `∇E` onto the cone the rows generate.
///
/// `rows` are the tight face's rows over the joint coefficients, at any row scale, and
/// `gradient` is `∇E(β̂)`. `None` where the projection cannot be certified, which is a refusal
/// and not an empty face.
pub(crate) fn positive_multiplier_face(
    rows: &Array2<f64>,
    gradient: &Array1<f64>,
) -> Option<Vec<usize>> {
    let (m, p) = (rows.nrows(), rows.ncols());
    if m == 0 || p != gradient.len() || rows.iter().chain(gradient.iter()).any(|v| !v.is_finite()) {
        return None;
    }
    let norms: Vec<f64> = (0..m)
        .map(|row| rows.row(row).dot(&rows.row(row)).sqrt())
        .collect();
    let projection = gam_solve::active_set::nonnegative_cone_projection_by_rows(
        &norms,
        gradient,
        |candidate| Some(rows.dot(candidate)),
        |ids| {
            let mut gathered = Array2::<f64>::zeros((ids.len(), p));
            for (out, &id) in ids.iter().enumerate() {
                if id >= m {
                    return None;
                }
                gathered.row_mut(out).assign(&rows.row(id));
            }
            Some(gathered)
        },
    )?;
    let mut face: Vec<usize> = projection.multipliers.into_iter().map(|(row, _)| row).collect();
    face.sort_unstable();
    face.dedup();
    Some(face)
}

/// Whether `beta` satisfies `constraints` to the active-set solver's own contract
/// ([`gam_solve::active_set::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL`]), which is stated on
/// unit-normalized rows: a step the solver returns as feasible passes here (#2719).
pub(crate) fn check_linear_feasibility(
    beta: &Array1<f64>,
    constraints: &ConstraintSet,
) -> Result<(), CustomFamilyError> {
    let violation = |reason: String| CustomFamilyError::ConstraintViolation { reason };
    if constraints.ncols() != beta.len() {
        return Err(violation("linear constraints: shape mismatch".to_string()));
    }
    let (worst, row) = constraints
        .max_scaled_violation(beta.view())
        .map_err(|error| violation(format!("linear constraints: {error}")))?;
    let tolerance = gam_solve::active_set::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL;
    if worst > tolerance {
        return Err(violation(format!(
            "infeasible iterate: scaled violation={worst:.3e} exceeds the primal-feasibility \
             contract {tolerance:.3e} at constraint row {} of {}",
            row.unwrap_or(0),
            constraints.nrows()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// A row on the first coefficient: the family may still choose the second, as the bounded
    /// coefficient does whose logit has left the range that its interval map can tell apart.
    #[test]
    fn a_family_may_update_what_no_row_reads() {
        let rows = LinearInequalityConstraints { a: array![[2.0, 0.0]], b: array![0.0] };
        let rows = ConstraintSet::Dense(rows);
        let raw = array![0.5, 40.0];
        let check = |updated: Array1<f64>| {
            reject_constrained_post_update_repair(&rows, &(updated - &raw), 40.0)
        };
        assert!(check(raw.clone()).is_ok());
        assert!(check(array![0.5, 36.7]).is_ok(), "no row reads the second coefficient");
        assert!(matches!(
            check(array![0.501, 40.0]),
            Err(CustomFamilyError::ConstraintViolation { .. })
        ));
    }
}
