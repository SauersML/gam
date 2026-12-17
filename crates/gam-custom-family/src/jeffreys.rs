//! The Jeffreys prior in the joint objective: its span, its value and its derivatives in the
//! coefficients.

use super::*;
use gam_solve::estimate::reml::jeffreys_subspace::{
    JointJeffreysPlan, JointJeffreysTerm, jeffreys_subspace_from_penalty,
};

pub(crate) fn block_param_ranges(specs: &[ParameterBlockSpec]) -> Vec<(usize, usize)> {
    block_offsets_from_specs(specs)
        .iter()
        .map(|r| (r.start, r.end))
        .collect()
}

/// A basis `Z_J` of the directions the Jeffreys prior acts on, or `None` where there are none:
/// those that no smoothing strength reaches. A penalized direction has a proper prior already,
/// whose strength the outer search chooses.
///
/// A family that measured the directions it fails to bound states them
/// ([`CustomFamily::jeffreys_span_basis`]). One whose smoothing rides on joint penalties states
/// their sum, and the span is its kernel ([`CustomFamily::jeffreys_span_aggregate_penalty`]).
/// Every other one has the kernels of its blocks' penalties ([`unpenalized_directions`]). All are
/// constant in `β` and `ρ`, so every derivative of `Φ` holds `Z_J` fixed (gam#2612).
pub(crate) fn build_joint_jeffreys_subspace<F: CustomFamily + ?Sized>(
    family: &F,
    specs: &[ParameterBlockSpec],
) -> Result<Option<Array2<f64>>, CustomFamilyError> {
    let refuse = |reason: String| CustomFamilyError::DimensionMismatch { reason };
    let total_p: usize = specs.iter().map(|spec| spec.design.ncols()).sum();
    let basis = if let Some(measured) = family.jeffreys_span_basis().map_err(refuse)? {
        measured
    } else if let Some(penalty) = family.jeffreys_span_aggregate_penalty().map_err(refuse)? {
        jeffreys_subspace_from_penalty(penalty.view()).map_err(refuse)?
    } else {
        unpenalized_directions(specs).map_err(refuse)?
    };
    if basis.nrows() != total_p {
        return Err(refuse(format!(
            "the family's Jeffreys span has {} rows, expected the raw joint width {total_p}",
            basis.nrows()
        )));
    }
    Ok((basis.ncols() > 0).then_some(basis))
}

/// `ker(S_b)` of every block `b`, with `Zᵀ·(X_bᵀX_b/n_b)·Z = I`.
///
/// A unit step along such a direction moves the block's predictor by one in root mean square over
/// its `n_b` rows, so the information on it counts observations, in whatever units the covariates
/// are. With a smooth whose kernel is a fixed set of functions of the data the span does not move
/// with the smooth's own hyperparameters either. A direction the design does not move carries no
/// predictor and is left out.
pub(crate) fn unpenalized_directions(specs: &[ParameterBlockSpec]) -> Result<Array2<f64>, String> {
    let ranges = block_param_ranges(specs);
    let total_p = ranges.last().map_or(0, |range| range.1);
    let mut columns: Vec<Array1<f64>> = Vec::new();
    for (spec, &(start, end)) in specs.iter().zip(&ranges) {
        let mut penalty = Array2::<f64>::zeros((end - start, end - start));
        for part in &spec.penalties {
            // Each at unit size, so that no penalty is rounded away beside another.
            let part = part.as_dense_cow();
            let size = part.iter().map(|value| value * value).sum::<f64>().sqrt();
            if size > 0.0 {
                penalty.scaled_add(1.0 / size, &*part);
            }
        }
        let mut kernel = jeffreys_subspace_from_penalty(penalty.view())?;
        let rows = spec.design.nrows();
        let mut moved = Array2::<f64>::zeros((rows, kernel.ncols()));
        for (mut direction, mut image) in kernel.columns_mut().into_iter().zip(moved.columns_mut()) {
            spec.design.apply_view_into(direction.view(), image.view_mut());
            // Units first: the Gram matrix below then holds correlations.
            let size = (image.dot(&image) / rows as f64).sqrt();
            if size > 0.0 {
                image /= size;
                direction /= size;
            }
        }
        if kernel.ncols() == 0 || rows == 0 {
            continue;
        }
        let gram = moved.t().dot(&moved) / rows as f64;
        let (sizes, rotation) = gram
            .eigh(faer::Side::Lower)
            .map_err(|error| format!("the Gram matrix of the unpenalized directions: {error}"))?;
        let largest = sizes.iter().fold(0.0_f64, |largest, &size| largest.max(size));
        // The rule by which a penalty's eigenvalue counts as zero.
        let zero = 100.0 * sizes.len() as f64 * f64::EPSILON * largest;
        for (&size, axis) in sizes.iter().zip(rotation.columns()).filter(|(size, _)| **size > zero) {
            let mut column = Array1::zeros(total_p);
            column.slice_mut(s![start..end]).assign(&(kernel.dot(&axis) / size.sqrt()));
            columns.push(column);
        }
    }
    let mut basis = Array2::zeros((total_p, columns.len()));
    for (mut target, column) in basis.columns_mut().into_iter().zip(&columns) {
        target.assign(column);
    }
    Ok(basis)
}

/// `strength · Φ` at one coefficient vector, and the rounding one evaluation of it carries
/// (gam#2718), which the solve's objective-resolution ceiling admits.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct JointJeffreysValue {
    pub(crate) phi: f64,
    pub(crate) roundoff: f64,
}

/// The information at one coefficient vector and its spectrum, which every part of the
/// Jeffreys term there reads.
pub(crate) struct JeffreysInformation {
    pub(crate) matrix: Array2<f64>,
    plan: JointJeffreysPlan,
    strength: f64,
}

/// The Jeffreys term with its coefficient derivatives, from one information matrix and one
/// sweep over its coefficient axes. Every part carries the family's strength.
#[derive(Clone)]
pub(crate) struct JeffreysTerm {
    pub(crate) plan: JointJeffreysPlan,
    pub(crate) strength: f64,
    /// `{Uᵀ D I[e_a] U}` in the information's eigenbasis.
    pub(crate) rows: Array2<f64>,
    /// The value, the score and `H_Φ`, the divided-difference part of `−∇²Φ`.
    pub(crate) term: JointJeffreysTerm,
    /// The rest of `−∇²Φ`.
    pub(crate) completion: Array2<f64>,
}

impl JeffreysInformation {
    /// `None` where the family states no information.
    ///
    /// A point where the family cannot form it is an error and not `Φ = 0`: `−ℓ + ½βᵀSβ − Φ`
    /// does not exist there, and zero would compare another objective with the incumbent's
    /// (#2765). A trial step takes the error as it takes a refused likelihood.
    pub(crate) fn at<F: CustomFamily + ?Sized>(
        family: &F,
        states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        basis: &Array2<f64>,
    ) -> Result<Option<Self>, CustomFamilyError> {
        family
            .joint_jeffreys_information_with_specs(states, specs)?
            .map(|matrix| Self::of(matrix, family, states, specs, basis))
            .transpose()
    }

    pub(crate) fn of<F: CustomFamily + ?Sized>(
        matrix: Array2<f64>,
        family: &F,
        states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        basis: &Array2<f64>,
    ) -> Result<Self, CustomFamilyError> {
        let matrix = symmetrized_square_matrix(matrix, basis.nrows(), "joint Jeffreys information")?;
        let band = family.joint_jeffreys_information_assembly_band_with_specs(states, specs)?;
        let plan = JointJeffreysPlan::prepare_with_assembly_band(
            matrix.view(),
            basis.view(),
            band.as_ref().map(|band| band.view()),
        )?;
        Ok(Self { matrix, plan, strength: family.joint_jeffreys_term_strength() })
    }

    /// Whether the data leave some direction to the prior here.
    pub(crate) fn is_active(&self) -> bool {
        self.plan.is_active()
    }

    pub(crate) fn value(&self) -> JointJeffreysValue {
        JointJeffreysValue {
            phi: self.plan.value() * self.strength,
            roundoff: self.plan.value_roundoff_bound() * self.strength.abs(),
        }
    }

    /// `None` where the term is zero to rounding. `workspace` is the full-data workspace at
    /// `states`, whose rows it may read.
    pub(crate) fn term<F: CustomFamily + Clone + Send + Sync + 'static>(
        &self,
        family: &F,
        states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        workspace: Option<&Arc<dyn ExactNewtonJointHessianWorkspace>>,
    ) -> Result<Option<JeffreysTerm>, CustomFamilyError> {
        let &Self { ref plan, strength, .. } = self;
        if !plan.is_active() {
            return Ok(None);
        }
        let rows = jeffreys_first_rotated_rows(
            family,
            states,
            specs,
            plan.ambient_eigenbasis().view(),
            workspace,
        )?;
        let completion = jeffreys_completion(family, states, specs, plan)?;
        let term = plan.term_from_rotated_rows(&rows)?.scaled(strength);
        Ok(Some(JeffreysTerm { plan: plan.clone(), strength, rows, term, completion }))
    }
}

/// The part of `−∇²Φ` that reads the information's second derivatives, from the spectrum of the
/// value.
///
/// A family with the fused contracted-trace hook supplies it in one pass. Otherwise it is
/// assembled: one pass per open direction when the information is the observed Hessian, one per
/// coefficient pair otherwise. Every consumer (returned-mode certification, the inner Newton
/// endgame, the outer mode response) reads the Hessian of one objective, so no route may omit a
/// term (#3444).
pub(crate) fn jeffreys_completion<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    plan: &JointJeffreysPlan,
) -> Result<Array2<f64>, CustomFamilyError> {
    let contracted = family.joint_jeffreys_information_contracted_trace_hessian_with_specs(
        states,
        specs,
        &plan.contracted_trace_weight(),
    )?;
    let completion = match contracted {
        Some(contracted) => {
            let p = plan.ambient_eigenbasis().nrows();
            if contracted.dim() != (p, p) {
                return Err(CustomFamilyError::trial_point(format!(
                    "the contracted trace Hessian has shape {:?}, expected ({p}, {p})",
                    contracted.dim()
                )));
            }
            Some(contracted * -0.5)
        }
        None => {
            let second = |u: &Array1<f64>, v: &Array1<f64>| {
                family.joint_jeffreys_information_second_directional_derivative_with_specs(
                    states, specs, u, v,
                )
            };
            if family.joint_jeffreys_information_matches_observed_hessian() {
                plan.observed_hessian_completion(second)?
            } else {
                plan.pairwise_completion(second)?
            }
        }
    };
    // Without it the term has no Hessian: solving its mode response or certifying its mode on
    // `H_Φ` alone would read another objective.
    let completion = completion.ok_or_else(|| {
        CustomFamilyError::trial_point(
            "the active Jeffreys term requires the information's exact second derivatives",
        )
    })?;
    Ok(completion * family.joint_jeffreys_term_strength())
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_problem::test_support::spec_from_dense;
    use ndarray::array;

    /// The span is each block's own kernel, whatever the units of its columns, and it leaves out
    /// what the design does not move.
    #[test]
    fn the_span_counts_observations_in_any_unit() {
        let rows = 50;
        let x = |row: usize| row as f64 / rows as f64 - 0.4;
        for unit in [1e-9, 1.0, 1e7] {
            let smooth = Array2::from_shape_fn((rows, 3), |(row, column)| match column {
                0 => 1.0,
                1 => unit * x(row),
                _ => (9.0 * x(row)).sin(),
            });
            let bent = ParameterBlockSpec {
                penalties: vec![PenaltyMatrix::Dense(Array2::from_diag(&array![0.0, 0.0, 3.0]))],
                ..spec_from_dense("bent", smooth.clone())
            };
            let still = spec_from_dense(
                "still",
                Array2::from_shape_fn((rows, 2), |(row, column)| x(row) * column as f64),
            );
            let span = unpenalized_directions(&[bent, still]).expect("span");
            assert_eq!(span.dim(), (5, 3));
            let predictors = smooth.dot(&span.slice(s![..3, ..2]));
            let gram = predictors.t().dot(&predictors) / rows as f64;
            let error = (gram - Array2::<f64>::eye(2)).iter().fold(0.0_f64, |e, v| e.max(v.abs()));
            assert!(error < 1e-10, "unit {unit}: {error}");
            assert!(span.row(2).iter().chain(span.row(3)).all(|value| value.abs() < 1e-12));
        }
    }
}
