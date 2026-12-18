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

pub(crate) fn shift_linear_constraints_to_delta(
    constraints: &ConstraintSet,
    beta: &Array1<f64>,
) -> Result<ConstraintSet, CustomFamilyError> {
    if constraints.ncols() != beta.len() {
        return Err(CustomFamilyError::ConstraintViolation {
            reason: "linear constraints: shape mismatch".to_string(),
        });
    }
    constraints
        .shifted_to_delta(beta.view())
        .map_err(|error| CustomFamilyError::trial_point(error.to_string()))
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

pub(crate) fn reject_constrained_post_update_repair(
    block_idx: usize,
    spec: &ParameterBlockSpec,
    raw_beta: &Array1<f64>,
    updated_beta: &Array1<f64>,
    constraints: Option<&ConstraintSet>,
) -> Result<(), CustomFamilyError> {
    let Some(constraints) = constraints else {
        return Ok(());
    };
    if raw_beta.len() != updated_beta.len() {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "post-update beta length changed for constrained block '{}' (idx {block_idx}): raw={}, updated={}",
                spec.name,
                raw_beta.len(),
                updated_beta.len(),
            ),
        });
    }
    if raw_beta.len() != constraints.ncols() {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "post-update constrained block '{}' (idx {block_idx}) width mismatch: beta={}, constraints={}",
                spec.name,
                raw_beta.len(),
                constraints.ncols(),
            ),
        });
    }
    let max_change = raw_beta
        .iter()
        .zip(updated_beta.iter())
        .map(|(left, right)| (left - right).abs())
        .fold(0.0_f64, f64::max);
    let raw_scale = raw_beta.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let updated_scale = updated_beta.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    // The solve holds a binding coordinate at its wall only up to its own feasibility
    // tolerance. A hook that snaps such a coordinate onto the wall repairs nothing.
    let tol = gam_solve::active_set::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL
        * (1.0 + raw_scale.max(updated_scale));
    if max_change > tol {
        return Err(CustomFamilyError::ConstraintViolation {
            reason: format!(
                "post-update hook materially changed constrained block '{}' (idx {block_idx}): \
                 max |β_post - β_qp|={max_change:.3e} > tol={tol:.3e}; \
                 constraints must be represented analytically in block_linear_constraints, not repaired after the Newton/QP solve",
                spec.name,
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
    let (multipliers, _) = gam_solve::active_set::nonnegative_cone_projection_by_rows(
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
    let mut face: Vec<usize> = multipliers.into_iter().map(|(row, _)| row).collect();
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
