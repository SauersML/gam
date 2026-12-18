//! The outer coordinates of the search. Penalties that share a label share one strength, and a fixed
//! penalty has none ([`PenaltyLabelLayout`]). What the evaluator returns per penalty is summed per
//! label here, and the prior on the strengths is added once.

use super::*;
use ndarray::{Array1, Array2};
use std::collections::BTreeMap;

/// Stable physical-penalty label used by every custom-family layout producer.
/// Explicit labels are preserved; unlabeled slots receive a collision-visible
/// name derived from their authoritative flattened block position.
pub(crate) fn resolved_physical_penalty_label(
    penalty: &PenaltyMatrix,
    block_idx: usize,
    penalty_idx: usize,
) -> String {
    penalty
        .precision_label()
        .map(str::to_owned)
        .unwrap_or_else(|| format!("__block_{block_idx}_penalty_{penalty_idx}"))
}

pub(crate) fn flatten_log_lambdas(specs: &[ParameterBlockSpec]) -> Array1<f64> {
    let total = specs
        .iter()
        .map(|s| s.initial_log_lambdas.len())
        .sum::<usize>();
    let mut out = Array1::<f64>::zeros(total);
    let mut at = 0usize;
    for spec in specs {
        let len = spec.initial_log_lambdas.len();
        if len > 0 {
            out.slice_mut(ndarray::s![at..at + len])
                .assign(&spec.initial_log_lambdas);
        }
        at += len;
    }
    out
}

#[derive(Clone, Debug)]
pub(crate) struct PenaltyLabelLayout {
    pub(crate) penalty_counts: Vec<usize>,
    pub(crate) physical_to_outer: Vec<Option<usize>>,
    pub(crate) fixed_log_lambdas: Vec<Option<f64>>,
    /// Where the search starts: the labeled strengths, then the family's own parameters.
    pub(crate) initial_rho: Array1<f64>,
    /// How many of the outer coordinates are parameters of the family. They come last.
    pub(crate) family_parameters: usize,
    /// Full-width cross-block joint penalties (gam#1587: the reference-symmetric
    /// `M⊗S_t` multinomial penalty). Empty for every family whose
    /// `joint_penalty_specs()` returns no specs (all paths below are then
    /// byte-identical to the per-block-only layout). When non-empty, each joint
    /// spec is tied to an outer ρ coordinate by its `label` (sharing the
    /// coordinate with any per-block penalty carrying the same label), recorded
    /// in `joint_to_outer` parallel to this vector.
    pub(crate) joint_specs: std::sync::Arc<Vec<gam_problem::JointPenaltySpec>>,
    /// Thin spectral roots parallel to `joint_specs`, validated once when the
    /// label layout is compiled and reused by every rho-specific bundle.
    pub(crate) joint_roots: std::sync::Arc<Vec<Array2<f64>>>,
    /// Outer ρ coordinate each joint spec maps to, parallel to `joint_specs`.
    pub(crate) joint_to_outer: Vec<usize>,
}

impl PenaltyLabelLayout {
    /// Number of per-block physical penalty slots (the per-block contribution to
    /// the evaluator's positional penalty list / gradient). The joint coords are
    /// appended AFTER these in the assembly, so the full evaluator-gradient
    /// length is `physical_count() + joint_specs.len()`.
    pub(crate) fn physical_count(&self) -> usize {
        self.physical_to_outer.len()
    }

    /// The outer coordinate of everything the evaluator counts: the strengths of the blocks, then
    /// the joint ones, then the family's parameters. A fixed strength has none.
    pub(crate) fn all_to_outer(&self) -> Vec<Option<usize>> {
        let joint = self.joint_to_outer.iter().map(|&outer| Some(outer));
        let parameters = (self.strengths()..self.initial_rho.len()).map(Some);
        self.physical_to_outer.iter().copied().chain(joint).chain(parameters).collect()
    }

    /// How many of the outer coordinates are smoothing strengths. They come first.
    pub(crate) fn strengths(&self) -> usize {
        self.initial_rho.len() - self.family_parameters
    }

    /// Let the search move the family's own parameters too, from `start`.
    pub(crate) fn append_family_parameters(&mut self, start: &Array1<f64>) {
        self.initial_rho = self.initial_rho.iter().chain(start).copied().collect();
        self.family_parameters = start.len();
    }

    /// The family's parameters in an outer point.
    pub(crate) fn parameters_of(&self, theta: &Array1<f64>) -> Array1<f64> {
        theta.slice(ndarray::s![self.strengths()..]).to_owned()
    }

    /// The family at an outer point.
    pub(crate) fn family_at<'a, F: CustomFamily + Clone>(
        &self,
        family: &'a F,
        theta: &Array1<f64>,
    ) -> Result<std::borrow::Cow<'a, F>, CustomFamilyError> {
        use std::borrow::Cow;
        match family.outer_parameters().filter(|_| self.family_parameters > 0) {
            None => Ok(Cow::Borrowed(family)),
            Some(parameters) => parameters
                .at(self.parameters_of(theta).view())
                .map(Cow::Owned)
                .map_err(CustomFamilyError::trial_point),
        }
    }

    /// The outer coordinates that move the given strengths, each once and in order.
    pub(crate) fn outer_coordinates(&self, strengths: &[usize]) -> Vec<usize> {
        let to_outer = self.all_to_outer();
        let outer: std::collections::BTreeSet<usize> =
            strengths.iter().filter_map(|&strength| to_outer[strength]).collect();
        outer.into_iter().collect()
    }

    /// Joint-penalty `log λ` values for the current outer ρ, parallel to
    /// `joint_specs` (each pulled from its tied outer coordinate). Empty when no
    /// joint penalties are present.
    pub(crate) fn joint_log_lambdas(&self, rho: &Array1<f64>) -> Vec<f64> {
        self.joint_to_outer.iter().map(|&o| rho[o]).collect()
    }
}

pub(crate) fn penalty_label_layout_with_joint(
    specs: &[ParameterBlockSpec],
    penalty_counts: Vec<usize>,
    joint_specs: Vec<gam_problem::JointPenaltySpec>,
) -> Result<PenaltyLabelLayout, CustomFamilyError> {
    let mut label_to_outer = BTreeMap::<String, usize>::new();
    let mut physical_to_outer = Vec::<Option<usize>>::new();
    let mut fixed_log_lambdas = Vec::<Option<f64>>::new();
    let mut initial = Vec::<f64>::new();

    for (block_idx, spec) in specs.iter().enumerate() {
        for penalty_idx in 0..spec.penalties.len() {
            if let Some(fixed) = spec.penalties[penalty_idx].fixed_log_lambda() {
                if let Err(error) = gam_problem::validate_log_strength(fixed) {
                    return Err(CustomFamilyError::ConstraintViolation {
                        reason: format!(
                            "block {block_idx} penalty {penalty_idx} fixed log-precision: {error}"
                        ),
                    });
                }
                physical_to_outer.push(None);
                fixed_log_lambdas.push(Some(fixed));
                continue;
            }
            let label = resolved_physical_penalty_label(
                &spec.penalties[penalty_idx],
                block_idx,
                penalty_idx,
            );
            let rho0 = spec.initial_log_lambdas[penalty_idx];
            gam_problem::validate_log_strength(rho0).map_err(|error| {
                CustomFamilyError::ConstraintViolation {
                    reason: format!(
                        "block {block_idx} penalty {penalty_idx} initial log-precision: {error}"
                    ),
                }
            })?;
            let outer = if let Some(&outer) = label_to_outer.get(&label) {
                let first = initial[outer];
                if first != rho0 {
                    return Err(CustomFamilyError::ConstraintViolation { reason: format!(
                        "precision label '{label}' has inconsistent initial log-precisions: {first} and {rho0}"
                    ) });
                }
                outer
            } else {
                let outer = initial.len();
                label_to_outer.insert(label, outer);
                initial.push(rho0);
                outer
            };
            physical_to_outer.push(Some(outer));
            fixed_log_lambdas.push(None);
        }
    }

    // gam#1587: tie each full-width joint penalty to an outer ρ coordinate by
    // its label. A joint spec carrying a label already seen on a per-block
    // penalty shares that coordinate (the multinomial centered penalty shares
    // `multinomial_term_{t}` with — now empty — per-block slots, so one shared
    // λ_t smooths every class). A new label creates a fresh coordinate.
    let mut joint_to_outer = Vec::<usize>::with_capacity(joint_specs.len());
    let mut joint_roots = Vec::<Array2<f64>>::with_capacity(joint_specs.len());
    for (joint_idx, spec) in joint_specs.iter().enumerate() {
        let root = spec
            .validated_root()
            .map_err(|error| CustomFamilyError::ConstraintViolation {
                reason: format!("joint penalty {joint_idx}: {error}"),
            })?;
        let label = spec
            .label
            .clone()
            .unwrap_or_else(|| format!("__joint_penalty_{joint_idx}"));
        let rho0 = spec.initial_log_lambda;
        let outer = if let Some(&outer) = label_to_outer.get(&label) {
            let first = initial[outer];
            if first.is_finite() && rho0.is_finite() && first != rho0 {
                return Err(CustomFamilyError::ConstraintViolation {
                    reason: format!(
                        "joint penalty label '{label}' has inconsistent initial log-precisions: {first} and {rho0}"
                    ),
                });
            }
            outer
        } else {
            let outer = initial.len();
            label_to_outer.insert(label, outer);
            initial.push(rho0);
            outer
        };
        joint_to_outer.push(outer);
        joint_roots.push(root);
    }

    Ok(PenaltyLabelLayout {
        penalty_counts,
        physical_to_outer,
        fixed_log_lambdas,
        initial_rho: Array1::from_vec(initial),
        family_parameters: 0,
        joint_specs: std::sync::Arc::new(joint_specs),
        joint_roots: std::sync::Arc::new(joint_roots),
        joint_to_outer,
    })
}

pub(crate) fn expand_labeled_log_lambdas(
    rho: &Array1<f64>,
    layout: &PenaltyLabelLayout,
) -> Result<Array1<f64>, CustomFamilyError> {
    if rho.len() != layout.initial_rho.len() {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "log-lambda label coordinate mismatch: got {}, expected {}",
                rho.len(),
                layout.initial_rho.len()
            ),
        });
    }
    let mut expanded = Array1::<f64>::zeros(layout.physical_count());
    for (physical, outer) in layout.physical_to_outer.iter().enumerate() {
        expanded[physical] = match *outer {
            Some(outer) => rho[outer],
            None => layout.fixed_log_lambdas[physical].ok_or_else(|| {
                CustomFamilyError::ConstraintViolation {
                    reason: format!(
                        "fixed penalty layout missing value at physical slot {physical}"
                    ),
                }
            })?,
        };
    }
    Ok(expanded)
}

pub(crate) fn aggregate_labeled_gradient(
    gradient: &Array1<f64>,
    layout: &PenaltyLabelLayout,
) -> Result<Array1<f64>, CustomFamilyError> {
    let to_outer = layout.all_to_outer();
    if gradient.len() != to_outer.len() {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "the evaluator's gradient has {} coordinates for a layout of {}",
                gradient.len(),
                to_outer.len(),
            ),
        });
    }
    let mut out = Array1::<f64>::zeros(layout.initial_rho.len());
    for (&value, outer) in gradient.iter().zip(to_outer) {
        if let Some(outer) = outer {
            out[outer] += value;
        }
    }
    Ok(out)
}

/// `exp` of each log-strength. One that does not give a finite strength is an error.
pub(crate) fn exact_lambdas_from_log_strengths(
    log_strengths: &Array1<f64>,
    label: &str,
) -> Result<Array1<f64>, CustomFamilyError> {
    gam_problem::checked_exp_log_strengths(log_strengths.iter().copied())
        .map(Array1::from_vec)
        .map_err(|error| CustomFamilyError::ConstraintViolation {
            reason: format!("{label}: {error}"),
        })
}

pub(crate) fn aggregate_labeled_hessian(
    hessian: &Array2<f64>,
    layout: &PenaltyLabelLayout,
) -> Result<Array2<f64>, CustomFamilyError> {
    let to_outer = layout.all_to_outer();
    if hessian.dim() != (to_outer.len(), to_outer.len()) {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "the evaluator's Hessian is {:?} for a layout of {} coordinates",
                hessian.dim(),
                to_outer.len(),
            ),
        });
    }
    let mut out = Array2::<f64>::zeros((layout.initial_rho.len(), layout.initial_rho.len()));
    for (i, oi) in to_outer.iter().enumerate() {
        let Some(oi) = *oi else { continue };
        for (j, oj) in to_outer.iter().enumerate() {
            if let Some(oj) = *oj {
                out[[oi, oj]] += hessian[[i, j]];
            }
        }
    }
    Ok(out)
}

/// Adapter over the shared [`rho_prior_eval`](gam_solve::rho_prior_eval)
/// engine using the custom-family invalid-prior policy
/// (`HardError`): the prior math is shared with the REML/LAML runtime, and a
/// malformed prior surfaces as a structured [`CustomFamilyError`] rather than
/// being folded into the objective.
pub(crate) fn rho_prior_cost_gradient_hessian(
    prior: &gam_problem::RhoPrior,
    rho: &Array1<f64>,
) -> Result<(f64, Array1<f64>, Option<Array2<f64>>), CustomFamilyError> {
    use gam_solve::rho_prior_eval::{InvalidPriorPolicy, RhoPriorError};
    match gam_solve::rho_prior_eval::evaluate(prior, rho, InvalidPriorPolicy::HardError) {
        Ok(eval) => Ok((eval.cost, eval.gradient, eval.hessian)),
        Err(RhoPriorError::DimensionMismatch { reason }) => {
            Err(CustomFamilyError::DimensionMismatch { reason })
        }
        Err(RhoPriorError::ConstraintViolation { reason }) => {
            Err(CustomFamilyError::ConstraintViolation { reason })
        }
    }
}

pub(crate) fn add_labeled_rho_prior_to_outer_eval(
    mut result: OuterObjectiveEvalResult,
    rho: &Array1<f64>,
    rho_prior: &gam_problem::RhoPrior,
    eval_mode: EvalMode,
) -> Result<OuterObjectiveEvalResult, CustomFamilyError> {
    // The prior is on the labeled strength, so it is added once, after the pullback from the
    // physical penalties: `V_label(ρ) = V_base(Eρ) + π(ρ)`. A family's own parameters, which
    // follow the strengths, have none.
    if matches!(rho_prior, gam_problem::RhoPrior::Flat) {
        return Ok(result);
    }
    let strengths = rho.slice(ndarray::s![..rho.len() - result.hyper_values.len()]).to_owned();
    let (cost, gradient, hessian) = rho_prior_cost_gradient_hessian(rho_prior, &strengths)?;
    result.objective += cost;
    result.criterion_components[0] += cost;
    if eval_mode != EvalMode::ValueOnly {
        if gradient.len() != strengths.len() {
            return Err(CustomFamilyError::DimensionMismatch {
                reason: format!(
                    "rho prior gradient length mismatch: got {}, expected {}",
                    gradient.len(),
                    strengths.len()
                ),
            });
        }
        let mut own = result.gradient.slice_mut(ndarray::s![..strengths.len()]);
        own += &gradient;
    }
    if eval_mode == EvalMode::ValueGradientHessian
        && let Some(prior_hessian) = hessian
    {
        gam_solve::objective_base::add_rho_block_dense_to_hessian(
            &mut result.outer_hessian,
            &prior_hessian,
        )?;
    }
    Ok(result)
}

pub(crate) fn pullback_labeled_outer_eval(
    mut result: OuterObjectiveEvalResult,
    rho: &Array1<f64>,
    layout: &PenaltyLabelLayout,
    rho_prior: &gam_problem::RhoPrior,
    eval_mode: EvalMode,
) -> Result<OuterObjectiveEvalResult, CustomFamilyError> {
    if eval_mode == EvalMode::ValueOnly {
        result.gradient = Array1::<f64>::zeros(layout.initial_rho.len());
    } else {
        result.gradient = aggregate_labeled_gradient(&result.gradient, layout)?;
        gam_solve::estimate::outer_eval_capture::fold_certificate_parts(
            &layout.all_to_outer(),
            layout.initial_rho.len(),
        );
    }
    if let Some(hessian) = &mut result.outer_hessian {
        *hessian = aggregate_labeled_hessian(hessian, layout)?;
    }
    result.warm_start.rho = rho.clone();
    add_labeled_rho_prior_to_outer_eval(result, rho, rho_prior, eval_mode)
}

/// `options` with the joint penalties at the strengths `rho` gives them.
pub(crate) fn labeled_options_for_rho<'a>(
    options: &'a BlockwiseFitOptions,
    specs: &[ParameterBlockSpec],
    layout: &PenaltyLabelLayout,
    rho: &Array1<f64>,
) -> Result<std::borrow::Cow<'a, BlockwiseFitOptions>, CustomFamilyError> {
    if layout.joint_specs.is_empty() {
        return Ok(std::borrow::Cow::Borrowed(options));
    }
    let total_compiled: usize = specs.iter().map(|spec| spec.design.ncols()).sum();
    let joint_log_lambdas = layout.joint_log_lambdas(rho);
    let mut bundle = gam_problem::JointPenaltyBundle::from_validated_geometry(
        std::sync::Arc::clone(&layout.joint_specs),
        std::sync::Arc::clone(&layout.joint_roots),
        joint_log_lambdas,
        total_compiled,
    )?;
    let given = options.joint_penalties.as_deref();
    if let Some(held) = given.and_then(|given| given.held()) {
        bundle = bundle.holding(held.clone())?;
    }
    if let Some(volume) = given.and_then(|given| given.volume()) {
        bundle = bundle.beside(volume.clone())?;
    }
    let mut owned = options.clone();
    owned.joint_penalties = Some(std::sync::Arc::new(bundle));
    Ok(std::borrow::Cow::Owned(owned))
}

/// The certified coefficient mode at a labeled ρ, and the warm start it leaves.
pub(crate) fn correct_labeled_mode<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    layout: &PenaltyLabelLayout,
    rho: &Array1<f64>,
    warm_start: Option<&ConstrainedWarmStart>,
) -> Result<(BlockwiseInnerResult, ConstrainedWarmStart), CustomFamilyError> {
    let physical_rho = expand_labeled_log_lambdas(rho, layout)?;
    let per_block = split_log_lambdas(&physical_rho, &layout.penalty_counts)?;
    let labeled_options = labeled_options_for_rho(options, specs, layout, rho)?;
    let inner = inner_blockwise_fit(
        &*layout.family_at(family, rho)?,
        specs,
        &per_block,
        labeled_options.as_ref(),
        warm_start,
    )?;
    if !inner.converged {
        let mut refusal = inner_solve_not_converged_error(
            &inner,
            labeled_options.as_ref(),
            physical_rho.len(),
            layout.family_parameters,
        );
        refusal.restate_descending_ray(&|ray| {
            ray.rho_indices = layout.outer_coordinates(&ray.rho_indices);
        });
        return Err(refusal);
    }
    checked_penalizedobjective(
        inner.log_likelihood,
        inner.penalty_value,
        0.0,
        "continuation coefficient corrector",
    )?;
    let warm_start = constrained_warm_start_from_inner(rho, &inner);
    Ok((inner, warm_start))
}

/// The criterion at `rho` in `eval_mode`, at a mode solved there.
pub(crate) fn outerobjective_from_coefficient_mode_labeled<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    layout: &PenaltyLabelLayout,
    rho: &Array1<f64>,
    rho_prior: &gam_problem::RhoPrior,
    inner: BlockwiseInnerResult,
    eval_mode: EvalMode,
) -> Result<OuterObjectiveEvalResult, CustomFamilyError> {
    let physical_rho = expand_labeled_log_lambdas(rho, layout)?;
    let labeled_options = labeled_options_for_rho(options, specs, layout, rho)?;
    let base = evaluate_custom_family_hyper_from_coefficient_mode(
        &*layout.family_at(family, rho)?,
        specs,
        labeled_options.as_ref(),
        &layout.penalty_counts,
        &physical_rho,
        layout.parameters_of(rho),
        inner,
        eval_mode,
    )?;
    pullback_labeled_outer_eval(base, rho, layout, rho_prior, eval_mode)
}

pub(crate) fn split_log_lambdas(
    flat: &Array1<f64>,
    penalty_counts: &[usize],
) -> Result<Vec<Array1<f64>>, CustomFamilyError> {
    let expected: usize = penalty_counts.iter().sum();
    if flat.len() != expected {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "log-lambda length mismatch: got {}, expected {expected}",
                flat.len()
            ),
        });
    }
    gam_problem::validate_log_strengths(flat.iter().copied()).map_err(|error| {
        CustomFamilyError::ConstraintViolation {
            reason: format!("log-smoothing vector: {error}"),
        }
    })?;
    let mut out = Vec::with_capacity(penalty_counts.len());
    let mut at = 0usize;
    for &k in penalty_counts {
        out.push(flat.slice(ndarray::s![at..at + k]).to_owned());
        at += k;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    fn one_block(
        penalties: Vec<PenaltyMatrix>,
        initial_log_lambdas: Vec<f64>,
    ) -> ParameterBlockSpec {
        let penalty_count = penalties.len();
        ParameterBlockSpec {
            penalties,
            nullspace_dims: vec![0; penalty_count],
            initial_log_lambdas: Array1::from_vec(initial_log_lambdas),
            ..gam_problem::test_support::spec_from_dense("layout", Array2::<f64>::eye(2))
        }
    }

    fn joint_penalty(label: &str, initial_log_lambda: f64) -> gam_problem::JointPenaltySpec {
        gam_problem::JointPenaltySpec {
            label: Some(label.to_string()),
            matrix: Array2::<f64>::eye(2),
            initial_log_lambda,
            nullspace_dim: 0,
            group: None,
        }
    }

    #[test]
    fn a_fixed_and_a_joint_penalty_cancel_in_the_count_but_not_in_the_map_2315() {
        let specs = vec![one_block(
            vec![
                PenaltyMatrix::Dense(Array2::<f64>::eye(2)).with_fixed_log_lambda(2.0),
                PenaltyMatrix::Dense(Array2::<f64>::eye(2)),
            ],
            vec![0.5, -1.0],
        )];
        let layout = penalty_label_layout_with_joint(
            &specs,
            vec![2],
            vec![joint_penalty("new_joint", -2.0)],
        )
        .expect("fixed plus joint layout must be valid");

        // One fixed physical slot removes an outer coordinate and the joint
        // penalty adds one: equal counts are not an identity.
        assert_eq!(layout.initial_rho.len(), layout.physical_count());
        assert_eq!(layout.physical_to_outer, vec![None, Some(0)]);
        assert_eq!(layout.joint_to_outer, vec![1]);
    }

    #[test]
    fn strengths_are_named_by_the_coordinates_that_move_them() {
        let eye = || PenaltyMatrix::Dense(Array2::<f64>::eye(2));
        let specs = vec![one_block(
            vec![
                eye().with_fixed_log_lambda(2.0),
                eye().with_precision_label("shared"),
                eye().with_precision_label("shared"),
            ],
            vec![2.0, -1.0, -1.0],
        )];
        let layout =
            penalty_label_layout_with_joint(&specs, vec![3], vec![joint_penalty("own", -2.0)])
                .expect("a fixed, two tied and one joint strength");
        assert_eq!(layout.all_to_outer(), vec![None, Some(0), Some(0), Some(1)]);
        assert_eq!(layout.outer_coordinates(&[0, 1, 2]), vec![0]);
        assert_eq!(layout.outer_coordinates(&[3]), vec![1]);
        assert!(layout.outer_coordinates(&[0]).is_empty());
    }

    #[test]
    fn a_joint_penalty_may_share_a_physical_label_2315() {
        let specs = vec![one_block(
            vec![PenaltyMatrix::Dense(Array2::<f64>::eye(2)).with_precision_label("shared")],
            vec![-1.0],
        )];
        let with_joint =
            penalty_label_layout_with_joint(&specs, vec![1], vec![joint_penalty("shared", -1.0)])
                .expect("joint penalty may share an existing physical precision label");

        // The joint penalty adds no outer coordinate of its own.
        assert_eq!(with_joint.initial_rho.len(), with_joint.physical_count());
        assert_eq!(with_joint.physical_to_outer, vec![Some(0)]);
        assert_eq!(with_joint.joint_to_outer, vec![0]);
    }

    #[test]
    fn a_shared_label_takes_one_initial_log_precision_2469() {
        // A label names one outer coordinate, which has one initial value: two that
        // differ in the last bit are refused, and neither is silently kept.
        let rho0 = -1.0_f64;
        let next = f64::from_bits(rho0.to_bits() + 1);
        assert!(next != rho0 && (next - rho0).abs() <= f64::EPSILON);
        let shared = |seeds: Vec<f64>| {
            vec![one_block(
                vec![
                    PenaltyMatrix::Dense(Array2::<f64>::eye(2)).with_precision_label("shared"),
                    PenaltyMatrix::Dense(Array2::<f64>::eye(2)).with_precision_label("shared"),
                ],
                seeds,
            )]
        };
        let copied =
            penalty_label_layout_with_joint(&shared(vec![rho0, rho0]), vec![2], Vec::new())
                .expect("two penalties sharing a label and one initial value form a valid layout");
        assert_eq!(copied.physical_to_outer, vec![Some(0), Some(0)]);
        assert!(
            penalty_label_layout_with_joint(&shared(vec![rho0, next]), vec![2], Vec::new()).is_err()
        );
        let physical = vec![one_block(
            vec![PenaltyMatrix::Dense(Array2::<f64>::eye(2)).with_precision_label("shared")],
            vec![rho0],
        )];
        assert!(
            penalty_label_layout_with_joint(&physical, vec![1], vec![joint_penalty("shared", next)])
                .is_err()
        );
    }
}
