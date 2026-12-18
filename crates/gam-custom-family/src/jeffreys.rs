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
pub fn build_joint_jeffreys_subspace<F: CustomFamily + ?Sized>(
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

/// `ker(S_b)` of every block `b`, scaled so that the information on it counts the observations
/// that inform each direction: `Zᵀ·M_b·Z = I`.
///
/// `M_b = Σ_i h_i·x_i x_iᵀ` over the block's rows on that kernel, with `h_i` the leverage of row
/// `i`. Along one direction it is `Σv⁴/Σv²`, the squared size of the predictor `v` where the
/// direction moves it. The level of a factor counts the rows it has and an intercept counts all
/// of them, under any coding of the factor and in any unit of a covariate. The mean square over
/// all rows, `X_bᵀX_b/n_b`, would count every row for a level that only a few have.
///
/// `M_b` follows a linear change of the coefficients, so with a smooth whose kernel is a fixed set
/// of functions of the data the span does not move with the smooth's own hyperparameters. A
/// direction the design does not move carries no predictor and is left out.
pub fn unpenalized_directions(specs: &[ParameterBlockSpec]) -> Result<Array2<f64>, String> {
    let ranges = block_param_ranges(specs);
    let total_p = ranges.last().map_or(0, |range| range.1);
    let mut blocks: Vec<(usize, Array2<f64>)> = Vec::new();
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
        if kernel.ncols() == 0 {
            continue;
        }
        let mut moved = Array2::<f64>::zeros((spec.design.nrows(), kernel.ncols()));
        for (mut direction, mut image) in kernel.columns_mut().into_iter().zip(moved.columns_mut()) {
            image.assign(&spec.design.apply_view(direction.view()));
            // Units first: the Gram matrix below then holds correlations.
            let size = image.dot(&image).sqrt();
            if size > 0.0 {
                image /= size;
                direction /= size;
            }
        }
        // The rule by which a penalty's eigenvalue counts as zero.
        let zero = 100.0 * kernel.ncols() as f64 * f64::EPSILON;
        let orthonormal = inverse_root(&moved.t().dot(&moved), zero)?;
        if orthonormal.ncols() == 0 {
            continue;
        }
        let predictors = moved.dot(&orthonormal);
        let mut weighted = predictors.clone();
        for (mut row, predictor) in weighted.rows_mut().into_iter().zip(predictors.rows()) {
            row *= predictor.dot(&predictor);
        }
        let counted = inverse_root(&predictors.t().dot(&weighted), 0.0)?;
        blocks.push((start, kernel.dot(&orthonormal).dot(&counted)));
    }
    let width = blocks.iter().map(|(_, block)| block.ncols()).sum();
    let mut basis = Array2::zeros((total_p, width));
    let mut column = 0;
    for (start, block) in blocks {
        let (rows, columns) = block.dim();
        basis
            .slice_mut(s![start..start + rows, column..column + columns])
            .assign(&block);
        column += columns;
    }
    Ok(basis)
}

/// `R` with `Rᵀ·A·R = I` on the eigenvectors of the positive semidefinite `A` whose eigenvalue
/// exceeds `zero` of the largest.
fn inverse_root(matrix: &Array2<f64>, zero: f64) -> Result<Array2<f64>, String> {
    let (values, vectors) = matrix
        .eigh(faer::Side::Lower)
        .map_err(|error| format!("a Gram matrix of the unpenalized directions: {error}"))?;
    let largest = values.iter().fold(0.0_f64, |largest, &value| largest.max(value));
    let kept: Vec<usize> = (0..values.len()).filter(|&i| values[i] > zero * largest).collect();
    Ok(Array2::from_shape_fn((vectors.nrows(), kept.len()), |(row, column)| {
        vectors[[row, kept[column]]] / values[kept[column]].sqrt()
    }))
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

/// The Jeffreys prior of a finished fit at any coefficients, for a sampler of its posterior.
pub struct FittedJeffreysPrior {
    /// The blocks of the saved coefficients. A family reads their designs.
    specs: Vec<ParameterBlockSpec>,
    /// `Z_J` in the saved coefficients, `None` for a fit that did not arm the prior.
    span: Option<Array2<f64>>,
}

impl FittedJeffreysPrior {
    /// `designs` are those of the fit's blocks, with the columns of the saved coefficients.
    pub fn of_fit(
        fit: &gam_solve::model_types::UnifiedFitResult,
        designs: Vec<DesignMatrix>,
    ) -> Result<Self, String> {
        let span = match (&fit.artifacts.jeffreys_arming_evidence, &fit.artifacts.jeffreys_span) {
            (None, _) => None,
            (Some(_), Some(span)) => Some(match &fit.geometry {
                Some(geometry) => geometry.coefficient_gauge.t_full.dot(span),
                None => span.clone(),
            }),
            (Some(_), None) => {
                return Err("the fit did not save the span of its Jeffreys prior; refit".to_string());
            }
        };
        let block = |design| ParameterBlockSpec { design, ..ParameterBlockSpec::defaults() };
        Ok(Self { specs: designs.into_iter().map(block).collect(), span })
    }

    /// `ℓ + Φ` and its slopes at `states`, from those of the log likelihood `ℓ`. `None` where the
    /// posterior has no density ([`JointJeffreysPlan::density`]).
    pub fn add_to<F: CustomFamily + Sync>(
        &self,
        family: &F,
        states: &[ParameterBlockState],
        (value, slopes): (f64, Array1<f64>),
    ) -> Result<Option<(f64, Array1<f64>)>, CustomFamilyError> {
        let Some(span) = &self.span else {
            return Ok(Some((value, slopes)));
        };
        let refused = |reason: &str| CustomFamilyError::InvalidInput {
            context: "the Jeffreys prior of a saved fit",
            reason: reason.to_string(),
        };
        if !family.joint_jeffreys_term_required() {
            return Err(refused("the family was built without it"));
        }
        let information = family
            .joint_jeffreys_information_with_specs(states, &self.specs)?
            .ok_or_else(|| refused("the family states no information"))?;
        let information =
            symmetrized_square_matrix(information, span.nrows(), "joint Jeffreys information")?;
        let band =
            family.joint_jeffreys_information_assembly_band_with_specs(states, &self.specs)?;
        let plan = JointJeffreysPlan::diagnose_with_assembly_band(
            information.view(),
            span.view(),
            band.as_ref().map(|band| band.view()),
        )?;
        if !plan.is_active() {
            return Ok(Some((value, slopes)));
        }
        let Some((prior, weight)) = plan.density() else {
            return Ok(None);
        };
        let own =
            family.joint_jeffreys_information_trace_slope_with_specs(states, &self.specs, &weight)?;
        let slope = match own {
            None if family.joint_jeffreys_information_matches_observed_hessian() => plan
                .observed_hessian_slope(|u| {
                    family.joint_jeffreys_information_directional_derivative_with_specs(
                        states,
                        &self.specs,
                        u,
                    )
                })?,
            own => own,
        }
        .ok_or_else(|| refused("the information of the family has no slope"))?;
        let strength = family.joint_jeffreys_term_strength();
        Ok(Some((value + strength * prior, slopes + slope * (0.5 * strength))))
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

    /// `Zᵀ XᵀX Z` in ascending order: the information of unit weights on one block's span.
    fn counts(spec: ParameterBlockSpec, design: &Array2<f64>) -> Vec<f64> {
        let span = unpenalized_directions(&[spec]).expect("span");
        let predictors = design.dot(&span);
        let (values, _) = predictors.t().dot(&predictors).eigh(faer::Side::Lower).expect("spectrum");
        values.to_vec()
    }

    fn assert_counts(what: &str, actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len(), "{what}");
        for (actual, expected) in actual.iter().zip(expected) {
            assert!((actual / expected - 1.0).abs() < 1e-9, "{what}: {actual} for {expected}");
        }
    }

    /// Levels with 3, 7 and 40 rows count 3, 7 and 40 observations, coded as indicators or as an
    /// intercept with two contrasts, and in any unit.
    #[test]
    fn a_level_counts_its_own_rows() {
        let level = |row: usize| if row < 3 { 0 } else if row < 10 { 1 } else { 2 };
        let is = |row: usize, column: usize| f64::from(u8::from(level(row) == column));
        for unit in [1e-7, 1.0, 1e7] {
            let indicators = Array2::from_shape_fn((50, 3), |(row, column)| unit * is(row, column));
            let contrasts = Array2::from_shape_fn((50, 3), |(row, column)| match column {
                2 => 1.0,
                _ => unit * is(row, column),
            });
            for (coding, design) in [("indicators", indicators), ("contrasts", contrasts)] {
                let counts = counts(spec_from_dense(coding, design.clone()), &design);
                assert_counts(&format!("{coding}, unit {unit}"), &counts, &[3.0, 7.0, 40.0]);
            }
        }
    }

    /// A smooth's own line and constant: the penalized column is left out, the unit of the line
    /// does not matter, and twice the data count twice.
    #[test]
    fn the_span_counts_observations_in_any_unit() {
        let x = |row: usize| row as f64 / 50.0 - 0.4;
        let of = |rows: usize, unit: f64| {
            let design = Array2::from_shape_fn((rows, 3), |(row, column)| match column {
                0 => 1.0,
                1 => unit * x(row % 50),
                _ => (9.0 * x(row % 50)).sin(),
            });
            let spec = ParameterBlockSpec {
                penalties: vec![PenaltyMatrix::Dense(Array2::from_diag(&array![0.0, 0.0, 3.0]))],
                ..spec_from_dense("bent", design.clone())
            };
            counts(spec, &design)
        };
        let once = of(50, 1.0);
        assert!(once.len() == 2 && once.iter().all(|&count| count > 1.0 && count <= 50.0));
        for unit in [1e-7, 1e7] {
            assert_counts("another unit", &of(50, unit), &once);
        }
        let twice: Vec<f64> = once.iter().map(|count| 2.0 * count).collect();
        assert_counts("twice the data", &of(100, 1.0), &twice);
    }

    /// Every block keeps its own rows of the basis, and a column of zeros has no direction.
    #[test]
    fn blocks_stand_beside_each_other() {
        let first = spec_from_dense("first", array![[1.0], [1.0]]);
        let still = spec_from_dense("still", array![[0.0, 2.0], [0.0, -2.0]]);
        let span = unpenalized_directions(&[first, still]).expect("span");
        assert_eq!(span.dim(), (3, 2));
        let expected = array![[1.0, 0.0], [0.0, 0.0], [0.0, 0.5]];
        assert!((span.mapv(f64::abs) - expected).iter().all(|value| value.abs() < 1e-12));
    }
}
