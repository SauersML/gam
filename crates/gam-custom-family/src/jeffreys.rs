//! The Jeffreys-prior contribution to the joint objective: subspace construction,
//! skippability gating, conditioning-gate weights, the value/term assembly and the
//! second-order completion.

use super::*;
use gam_solve::estimate::reml::jeffreys_subspace::{
    JointJeffreysHessianMotion, JointJeffreysPlan, JointJeffreysTerm,
};

pub(crate) fn block_param_ranges(specs: &[ParameterBlockSpec]) -> Vec<(usize, usize)> {
    block_offsets_from_specs(specs)
        .iter()
        .map(|r| (r.start, r.end))
        .collect()
}

/// Build the joint Jeffreys/Firth basis `Z_J` for the universal robustness
/// term — the directions the term is allowed to act on.
///
/// Three routes, in precedence order:
///
/// * a family that has MEASURED the directions it fails to bound states them
///   directly through [`CustomFamily::jeffreys_span_basis`] (gam#2612);
/// * a family whose smoothing rides on a JOINT penalty bundle (gam#1587) leaves
///   every per-block `penalties` list empty, so it states the aggregate whose
///   kernel is the span through
///   [`CustomFamily::jeffreys_span_aggregate_penalty`] (gam#2612);
/// * otherwise each block contributes its FULL identifiable span, `Z_J = I_p`,
///   and the bases are embedded block-diagonally into the joint
///   `total_p x m_total` matrix.
///
/// The last route is not `ker(S)`. The Jeffreys penalty is self-limiting: its
/// score is `O(1)` against the data's `O(n)` Fisher information, so on a
/// data-identified direction its only effect is the `O(1/n)` Firth correction.
/// It bites only where `I(β)` is near-singular, whether that direction lies in
/// `ker(S)` or in `range(S)`, and a `ker(S)` span could not reach a
/// near-separation along a penalized spline direction (see
/// `jeffreys_subspace_from_penalty` in gam-solve).
///
/// Returns `None` for an empty system, and when a family's measured or aggregate
/// route leaves nothing for the term to bound.
///
/// The Jeffreys conditioning gate then decides whether this basis contributes
/// at the current iterate.
pub(crate) fn build_joint_jeffreys_subspace<F: CustomFamily + ?Sized>(
    family: &F,
    specs: &[ParameterBlockSpec],
    ranges: &[(usize, usize)],
) -> Result<Option<Array2<f64>>, CustomFamilyError> {
    let total_p = ranges.last().map(|(_, e)| *e).unwrap_or(0);
    if total_p == 0 {
        return Ok(None);
    }
    // gam#2612: a family that has MEASURED the directions it fails to bound
    // states them directly, and that statement wins over anything derived from a
    // penalty's kernel — see `CustomFamily::jeffreys_span_basis` for why a kernel
    // is the wrong object to derive the span from, and for the constancy contract
    // the family is promising by returning `Some` here.
    if let Some(basis) = family
        .jeffreys_span_basis()
        .map_err(|reason| CustomFamilyError::DimensionMismatch { reason })?
    {
        if basis.nrows() != total_p {
            return Err(CustomFamilyError::DimensionMismatch {
                reason: format!(
                    "jeffreys span basis has {} rows, expected the raw joint width {total_p}",
                    basis.nrows()
                ),
            });
        }
        if basis.ncols() == 0 {
            // The model bounds every direction at the smoothing it selected, so
            // there is nothing for this term to bound — the same exit the
            // aggregate route takes when every direction is penalised.
            return Ok(None);
        }
        return Ok(Some(basis));
    }
    // gam#2612: a family whose smoothing rides on a JOINT penalty bundle
    // (gam#1587) leaves every per-block `penalties` list empty, so the
    // block-diagonal assembly below sees no penalty and hands back the full
    // identifiable span — and the term then acts on every direction the joint
    // penalty already bounds. `jeffreys_span_aggregate_penalty` is that family's
    // own statement of which directions its penalty reaches. It is λ-free (any
    // positive combination of the joint specs has the same kernel), hence
    // constant in `β` and `ρ`, so every `Φ` derivative formula below and
    // downstream is unchanged in form: they all differentiate through `H` with
    // `Z_J` held fixed.
    if let Some(aggregate) = family
        .jeffreys_span_aggregate_penalty()
        .map_err(|reason| CustomFamilyError::DimensionMismatch { reason })?
    {
        if aggregate.dim() != (total_p, total_p) {
            return Err(CustomFamilyError::DimensionMismatch {
                reason: format!(
                    "jeffreys span aggregate penalty is {:?}, expected ({total_p}, {total_p})",
                    aggregate.dim()
                ),
            });
        }
        let subspace =
            gam_solve::estimate::reml::jeffreys_subspace::jeffreys_subspace_from_penalty(
                aggregate.view(),
            )?;
        if subspace.span_dim() == 0 {
            // Every direction is reached by some smoothing parameter, so the
            // model already carries a proper prior everywhere and there is
            // nothing for this term to bound.
            return Ok(None);
        }
        return Ok(Some(subspace.columns));
    }
    let mut per_block: Vec<Array2<f64>> = Vec::with_capacity(specs.len());
    let mut m_total = 0usize;
    for (b, _spec) in specs.iter().enumerate() {
        let (start, end) = ranges[b];
        let p_block = end - start;
        // Full identifiable-span Jeffreys: `Z_J = I_{p_block}` over the entire
        // reduced block coefficient space. The aggregate penalty only fixes the
        // block dimension; the span no longer depends on `ker(S)`.
        let aggregate = Array2::<f64>::zeros((p_block, p_block));
        let subspace =
            gam_solve::estimate::reml::jeffreys_subspace::jeffreys_subspace_from_penalty(
                aggregate.view(),
            )?;
        m_total += subspace.span_dim();
        per_block.push(subspace.columns);
    }
    if m_total == 0 {
        return Ok(None);
    }
    let mut z_joint = Array2::<f64>::zeros((total_p, m_total));
    let mut col_cursor = 0usize;
    for (b, columns) in per_block.iter().enumerate() {
        let (start, _) = ranges[b];
        let m_block = columns.ncols();
        let p_block = columns.nrows();
        for j in 0..m_block {
            for i in 0..p_block {
                z_joint[[start + i, col_cursor + j]] = columns[[i, j]];
            }
        }
        col_cursor += m_block;
    }
    Ok(Some(z_joint))
}

/// Whether the Hessian at an iterate proves that the conditioning gate holds the Jeffreys term
/// at zero there, for a family whose Jeffreys information is that Hessian. Another information
/// (gam#1020) has another spectrum.
///
/// Products with `H` bound its extreme eigenvalues first, so a well-conditioned fit on a
/// matrix-free source forms nothing dense. Where the bounds decide nothing, `H` is formed and
/// its own spectrum decides (#1389). `false` proves nothing, and the term is then formed.
pub(crate) fn jeffreys_term_skippable_for_source(
    source: &JointHessianSource,
    total_p: usize,
) -> Result<bool, CustomFamilyError> {
    // `gam-solve` states the pre-check over rendered errors (gam#2689).
    let hv = |v: &Array1<f64>| -> Result<Array1<f64>, String> {
        match source {
            JointHessianSource::Dense(matrix) => Ok(matrix.dot(v)),
            JointHessianSource::Operator(operator) => {
                operator.apply(v).map_err(|error| error.to_string())
            }
        }
    };
    // A formation the dense budget or a non-finite entry refuses decides nothing.
    let dense = || -> Result<Option<Array2<f64>>, String> {
        crate::joint_newton::materialize_joint_hessian_source(
            source,
            total_p,
            "Jeffreys exact conditioning pre-check",
        )
        .map(Some)
        .map_err(|error| error.to_string())
    };
    gam_solve::estimate::reml::jeffreys_subspace::jeffreys_term_skippable(hv, total_p, dense)
        .map_err(CustomFamilyError::trial_point)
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

    /// Whether the conditioning gate lets the term act here.
    pub(crate) fn is_active(&self) -> bool {
        self.plan.is_active()
    }

    pub(crate) fn value(&self) -> JointJeffreysValue {
        JointJeffreysValue {
            phi: self.plan.value() * self.strength,
            roundoff: self.plan.value_roundoff_bound() * self.strength.abs(),
        }
    }

    /// `None` where the gate holds the term at zero. `workspace` is the full-data workspace at
    /// `states`, whose rows it may read.
    pub(crate) fn into_term<F: CustomFamily + Clone + Send + Sync + 'static>(
        self,
        family: &F,
        states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        basis: &Array2<f64>,
        workspace: Option<&Arc<dyn ExactNewtonJointHessianWorkspace>>,
    ) -> Result<Option<JeffreysTerm>, CustomFamilyError> {
        let Self { matrix, plan, strength } = self;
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
        let motion = if plan.hessian_motion_active() {
            Some(plan.hessian_motion_from_rotated_rows(&rows)?)
        } else {
            None
        };
        let completion = jeffreys_completion_on_plan(
            family,
            states,
            specs,
            &matrix,
            basis,
            &plan,
            motion.as_ref(),
        )?;
        let term = plan.term_from_rotated_rows(&rows)?.scaled(strength);
        Ok(Some(JeffreysTerm { plan, strength, rows, term, completion }))
    }
}

/// The completion of an active term, from the spectrum its value gates and floors on.
///
/// `−½·G·⟨Z_J K Z_Jᵀ, H''⟩` is the whole second-directional remainder of `−∇²Φ` only while the
/// conditioning gate is saturated and no eigenvalue feels the relative floor move. Elsewhere
/// `Φ = G·U` also carries `∇G⊗∇U + ∇U⊗∇G + U·∇²G` and the floor's own motion, which `motion`
/// holds (gam#1082).
///
/// A family with the fused contracted-trace hook supplies it in one pass. Otherwise the
/// identical second-directional form is assembled: one pass per span direction when the
/// information is the observed Hessian, one per coefficient pair otherwise. Every consumer
/// (returned-mode certification, the inner Newton endgame, the outer mode response) reads the
/// Hessian of one objective, so no route may omit a term (#3444).
pub(crate) fn jeffreys_completion_on_plan<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    information: &Array2<f64>,
    basis: &Array2<f64>,
    plan: &JointJeffreysPlan,
    motion: Option<&JointJeffreysHessianMotion>,
) -> Result<Array2<f64>, CustomFamilyError> {
    let p = information.nrows();
    let gate_weight = plan.conditioning_gate_weight();
    let trace_weight = plan.contracted_trace_weight();
    // The contracted hook is linear in its weight and the completion keeps the
    // hook's `−½·G` convention, so the motion's H''-linear part rides in the same
    // single pass as `(2/G)·extra_trace_weight`.
    let hook_weight = match motion {
        Some(motion) => {
            let mut weight = trace_weight.clone();
            weight.scaled_add(2.0 / gate_weight, &motion.extra_trace_weight);
            weight
        }
        None => trace_weight,
    };
    let mut completion = match family.joint_jeffreys_information_contracted_trace_hessian_with_specs(
        states,
        specs,
        &hook_weight,
    )? {
        Some(mut contracted) => {
            if contracted.dim() != (p, p) {
                return Err(CustomFamilyError::trial_point(format!(
                    "the contracted trace Hessian has shape {:?}, expected ({p}, {p})",
                    contracted.dim()
                )));
            }
            contracted.mapv_inplace(|value| -0.5 * gate_weight * value);
            if let Some(motion) = motion {
                contracted -= &motion.remainder;
            }
            contracted
        }
        None => {
            let second_direction = |u: &Array1<f64>, v: &Array1<f64>| {
                family.joint_jeffreys_information_second_directional_derivative_with_specs(
                    states, specs, u, v,
                )
            };
            let assembled = if family.joint_jeffreys_information_matches_observed_hessian() {
                // The observed Hessian's fourth derivative is fully symmetric, so one pass per
                // span direction replaces one per coefficient pair (#2893).
                gam_solve::estimate::reml::jeffreys_subspace::joint_jeffreys_observed_hessian_completion(
                    information.view(),
                    basis.view(),
                    second_direction,
                    motion,
                )?
            } else {
                match motion {
                    Some(motion) => {
                        gam_solve::estimate::reml::jeffreys_subspace::joint_jeffreys_second_order_completion_with_motion(
                            information.view(),
                            basis.view(),
                            second_direction,
                            motion,
                        )?
                    }
                    None => {
                        gam_solve::estimate::reml::jeffreys_subspace::joint_jeffreys_second_order_completion(
                            information.view(),
                            basis.view(),
                            second_direction,
                        )?
                    }
                }
            };
            // An active term whose completion cannot be formed has no Hessian: solving its
            // mode response or certifying its mode on `M_DD` would read another objective.
            assembled.ok_or_else(|| {
                CustomFamilyError::trial_point(
                    "active Jeffreys term requires exact second directional information \
                     derivatives for its second-order completion"
                        .to_string(),
                )
            })?
        }
    };
    let strength = family.joint_jeffreys_term_strength();
    if strength != 1.0 {
        completion *= strength;
    }
    Ok(completion)
}
