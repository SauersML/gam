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

/// Conditioning pre-check: can the always-on Jeffreys term be PROVABLY skipped
/// at this working point, before the `custom_family_joint_jeffreys_*` formation?
///
/// On the FULL span (`Z_J = I`) the reduced information is `H_id = H`, so the
/// conditioning gate only needs `H`'s extreme eigenvalues. They are first bounded
/// conservatively from a few Hessian-vector products against the SAME
/// `joint_hessian_source` operator the inner Newton already built (matrix-free on
/// the large-`p` path, dense otherwise). When the bounds clear both gates with a
/// safe margin (see `jeffreys_term_skippable_via_matvec`), the exact gate is
/// CERTAIN to return the zero term, so the caller skips the dense `H`
/// materialization, the `Z_JᵀHZ_J` build, the eigendecomposition, the `∇Φ`/`H_Φ`
/// assembly, and the Q1 outer drift entirely — returning the EXACT-ZERO term,
/// byte-identical to the gated-off dense path.
///
/// When the bounds do not certify, `H` is formed once (a clone for the dense
/// source, `total_p` products for the operator) and its exact spectrum decides,
/// so a well-conditioned cycle the bounds' margin refuses still skips the
/// formation and all-axes sweep a non-skipped cycle pays (#1389). No joint
/// dimension selects between the two (#2900): a `false` from both flows to the
/// exact formation, which forms and eigendecomposes the same information anyway.
///
/// Matrix-free preservation: the bounds issue only `O(p·k)` (`k≤12`) matvecs
/// through `source` and form nothing dense at `p`-scale; on a well-conditioned
/// large-`p` matrix-free fit (the common case) they certify and NOTHING dense is
/// ever built.
pub(crate) fn jeffreys_term_skippable_for_source(
    source: &JointHessianSource,
    total_p: usize,
) -> Result<bool, CustomFamilyError> {
    // Matrix-free Hessian-vector product against the OBSERVED joint information.
    // For families whose Jeffreys information IS the observed Hessian (the trait
    // default), `joint_jeffreys_term`'s reduced information is `Z_JᵀHZ_J` with
    // `Z_J = I`, i.e. exactly the UNRIDGED likelihood joint Hessian `H` that
    // `exact_newton_joint_hessian_with_specs` materializes; the `Operator::apply`
    // / `Dense` here is that SAME `H` (the workspace's `hessian_matvec`, which the
    // dense source also reconstructs). So the pre-check estimates the spectrum of
    // precisely the matrix the dense path eigendecomposes — the skip decision and
    // the exact gate are consistent by construction, with no ridge discrepancy
    // (the solver's separate ridged solve operator is not involved here).
    //
    // EXPECTED-INFORMATION CAVEAT (gam#1020): when the family overrides
    // `joint_jeffreys_information_with_specs` with the expected Fisher
    // information, the gate eigendecomposes a DIFFERENT matrix than this matvec
    // probes, and the certificate does not transfer (observed information grows
    // on saturated misclassified rows where the expected information decays).
    // Callers must gate this pre-check on
    // `family.joint_jeffreys_information_matches_observed_hessian()`.
    // Display boundary (gam#2689): the gam-solve pre-check is declared over
    // `Result<_, String>`, so the typed operator error is rendered here rather
    // than by a silent blanket `From`.
    let hv = |v: &Array1<f64>| -> Result<Array1<f64>, String> {
        match source {
            JointHessianSource::Dense(matrix) => Ok(matrix.dot(v)),
            JointHessianSource::Operator(operator) => {
                operator.apply(v).map_err(|error| error.to_string())
            }
        }
    };
    // The exact spectrum's `H`, built as the dense Newton step builds it: a clone
    // for the dense source, and for the operator the workspace's structural dense
    // build or one batched multi-RHS sweep, never `total_p` single products that
    // each re-walk every row. A formation the dense budget or a non-finite entry
    // refuses cannot certify, so the exact term runs.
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

/// The Jeffreys objective contribution at one working point together with the
/// rounding one evaluation of it carries (gam#2718). The trust-region ratio
/// test compares two of these; the second field is what lets the solve's
/// objective-resolution ceiling admit a discrepancy the log-determinant's own
/// arithmetic produced instead of refusing it as model error.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct JointJeffreysValue {
    /// `strength · Φ`, the value folded into the inner objective.
    pub(crate) phi: f64,
    /// `strength · ` the plan's `value_roundoff_bound`.
    pub(crate) roundoff: f64,
}

/// Evaluate ONLY the Jeffreys objective value `Phi = 1/2 log|Z_J^T H Z_J|` at
/// the current working point, with its round-off bound. Cheaper than the full
/// term (no directional derivatives), used to keep the trust-region
/// accept/reject objective consistent with the Jeffreys-modified Newton step.
/// Returns a zero value when there is no coefficient system or the family
/// exposes no exact joint Hessian (the term is inapplicable, exactly as
/// [`custom_family_joint_jeffreys_term`] reports `None`).
///
/// A point where the family CANNOT form its information (an infeasible trial
/// point — on the survival marginal-slope families a row whose transformed
/// time derivative is not positive — or a reduced spectrum the eigensolver
/// refuses) is an error, not a zero: the objective `−ℓ + ½βᵀSβ − Φ` does not
/// exist there. Returning `0.0` instead evaluated a DIFFERENT objective at that
/// trial point, off from the incumbent's by `|Φ|`, and the #2765 replays show
/// that arm firing thousands of times per solve. The trial loop routes this
/// error through the same refusal a likelihood failure takes.
pub(crate) fn custom_family_joint_jeffreys_value<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    ranges: &[(usize, usize)],
    z_joint: &Array2<f64>,
) -> Result<JointJeffreysValue, CustomFamilyError> {
    let total_p = ranges.last().map(|(_, e)| *e).unwrap_or(0);
    if total_p == 0 || z_joint.ncols() == 0 {
        return Ok(JointJeffreysValue::default());
    }
    let h_joint = match family.joint_jeffreys_information_with_specs(states, specs)? {
        None => return Ok(JointJeffreysValue::default()),
        Some(h) if h.nrows() == total_p && h.ncols() == total_p => h,
        Some(h) => {
            return Err(CustomFamilyError::trial_point(format!(
                "joint Jeffreys information has shape {:?}, expected ({total_p},{total_p})",
                h.dim()
            )));
        }
    };
    let assembly_band = family.joint_jeffreys_information_assembly_band_with_specs(states, specs)?;
    let plan =
        gam_solve::estimate::reml::jeffreys_subspace::JointJeffreysPlan::prepare_with_assembly_band(
            h_joint.view(),
            z_joint.view(),
            assembly_band.as_ref().map(|band| band.view()),
        )
        .map_err(|error| {
            CustomFamilyError::trial_point(format!(
                "Jeffreys value unavailable at this point: {error}"
            ))
        })?;
    let strength = family.joint_jeffreys_term_strength();
    Ok(JointJeffreysValue {
        phi: plan.value() * strength,
        roundoff: plan.value_roundoff_bound() * strength.abs(),
    })
}

/// Evaluate the family-general Jeffreys term `(Phi, grad, H_Phi)` at the current
/// working point from the coupled joint Hessian (Tier-B path). Returns `None`
/// when there is no coefficient system or the family does not expose an
/// exact joint Hessian (in which case the term is inapplicable and the caller
/// proceeds unchanged).
pub(crate) fn custom_family_joint_jeffreys_term<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    ranges: &[(usize, usize)],
    z_joint: &Array2<f64>,
) -> Result<Option<(f64, Array1<f64>, Array2<f64>)>, CustomFamilyError> {
    custom_family_joint_jeffreys_term_with_score_band(family, states, specs, ranges, z_joint)
        .map(|term| term.map(JointJeffreysTerm::into_triple))
}

/// [`custom_family_joint_jeffreys_term`] with the score's rounding band
/// ([`JointJeffreysTerm::score_rounding_band`]) from the same spectrum, for a
/// certificate that settles the Jeffreys-augmented score against its rounding (#3345).
pub(crate) fn custom_family_joint_jeffreys_term_with_score_band<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    ranges: &[(usize, usize)],
    z_joint: &Array2<f64>,
) -> Result<Option<JointJeffreysTerm>, CustomFamilyError> {
    let total_p = ranges.last().map(|(_, e)| *e).unwrap_or(0);
    if total_p == 0 || z_joint.ncols() == 0 {
        return Ok(None);
    }
    let h_joint = match family.joint_jeffreys_information_with_specs(states, specs)? {
        Some(h) => h,
        None => return Ok(None),
    };
    if h_joint.nrows() != total_p || h_joint.ncols() != total_p {
        return Ok(None);
    }
    custom_family_joint_jeffreys_term_from_information(family, states, specs, &h_joint, z_joint)
        .map(Some)
}

fn custom_family_joint_jeffreys_term_from_information<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    h_joint: &Array2<f64>,
    z_joint: &Array2<f64>,
) -> Result<JointJeffreysTerm, CustomFamilyError> {
    // The reduced information and its conditioning gate are authoritative and
    // are prepared before either lazy provider can run.  A gated-off term therefore
    // performs ZERO all-axes builds.  When active, a family that forms the rotated
    // rows supplies them and no `p × p` axis matrix is built (#1082); otherwise the
    // dense provider is called once and returns the canonical `{Hdot[e_a]}` batch.
    let assembly_band = family.joint_jeffreys_information_assembly_band_with_specs(states, specs)?;
    let term = gam_solve::estimate::reml::jeffreys_subspace::joint_jeffreys_term_batched_rotated(
        h_joint.view(),
        z_joint.view(),
        assembly_band.as_ref().map(|band| band.view()),
        |basis| {
            family
                .jeffreys_rotated_first_derivative()
                .map(|rotated| rotated.first_directional_rotated_all_axes(states, specs, basis))
                .transpose()
        },
        || {
            family.joint_jeffreys_information_directional_derivative_all_axes_with_specs(
                states, specs,
            )
        },
    )?;
    Ok(term.scaled(family.joint_jeffreys_term_strength()))
}

/// Evaluate the accepted-mode Jeffreys term (with its score rounding band) directly
/// from the exact Newton workspace that was built at that same beta.
///
/// The generic family route reconstructs an information source and its
/// all-axes derivatives from `(family, states)`. After an accepted fused trial,
/// however, the retained workspace already owns the authoritative current-beta
/// row cache and Hessian. Using it avoids a second cache/Hessian construction
/// and lets row-kernel workspaces dispatch their build-once all-axes hook.
/// `None` is a typed capability result: the caller may use the family route
/// only when the concrete workspace does not expose a batched derivative.
/// `assembly_band` is the family's bound on the rounding of the information at this
/// beta ([`CustomFamily::joint_jeffreys_information_assembly_band_with_specs`]).
pub(crate) fn custom_family_joint_jeffreys_term_from_workspace(
    workspace: &dyn ExactNewtonJointHessianWorkspace,
    total_p: usize,
    z_joint: &Array2<f64>,
    strength: f64,
    assembly_band: Option<&Array2<f64>>,
) -> Result<Option<JointJeffreysTerm>, CustomFamilyError> {
    if total_p == 0 || z_joint.ncols() == 0 {
        return Ok(None);
    }
    let Some(h_joint) = workspace.hessian_dense_forced()? else {
        return Ok(None);
    };
    if h_joint.dim() != (total_p, total_p) {
        return Err(CustomFamilyError::trial_point(format!(
            "accepted workspace Jeffreys Hessian shape {:?}, expected ({total_p}, {total_p})",
            h_joint.dim(),
        )));
    }
    let Some(directional_derivatives) = workspace.directional_derivative_all_axes()? else {
        return Ok(None);
    };
    if directional_derivatives.len() != total_p {
        return Err(CustomFamilyError::trial_point(format!(
            "accepted workspace Jeffreys derivative count {}, expected {total_p}",
            directional_derivatives.len(),
        )));
    }
    gam_solve::estimate::reml::jeffreys_subspace::joint_jeffreys_term_batched(
        h_joint.view(),
        z_joint.view(),
        assembly_band.map(|band| band.view()),
        || Ok(Some(directional_derivatives)),
    )
    .map_err(CustomFamilyError::trial_point)
    .map(|term| Some(term.scaled(strength)))
}

/// Evaluate the Jeffreys term and the exact remainder of its coefficient
/// Hessian from one information-matrix snapshot.
///
/// The divided-difference matrix returned by
/// [`custom_family_joint_jeffreys_term`] is only the first-derivative part of
/// `-∇²Φ`. The true inner-objective precision also contains
/// `-½ tr(K H''[e_a,e_b])`. Consumers that invert the coefficient objective
/// (terminal covariance and returned-mode certification) must use both pieces;
/// omitting the completion silently widens the posterior. Keeping this
/// operation here ensures the term and completion share the same information
/// matrix even for a stateful family.
pub(crate) fn custom_family_joint_jeffreys_term_with_exact_completion<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    ranges: &[(usize, usize)],
    z_joint: &Array2<f64>,
) -> Result<Option<(f64, Array1<f64>, Array2<f64>, Array2<f64>)>, CustomFamilyError> {
    let total_p = ranges.last().map(|(_, end)| *end).unwrap_or(0);
    if total_p == 0 || z_joint.ncols() == 0 {
        return Ok(None);
    }
    let Some(h_joint) = family.joint_jeffreys_information_with_specs(states, specs)? else {
        return Ok(None);
    };
    if h_joint.dim() != (total_p, total_p) {
        return Ok(None);
    }
    let (phi, gradient, hphi) = custom_family_joint_jeffreys_term_from_information(
        family, states, specs, &h_joint, z_joint,
    )?
    .into_triple();
    // An inactive plan has a vanishing completion.
    let completion =
        custom_family_joint_jeffreys_second_order_completion(family, states, specs, &h_joint, z_joint)?
            .unwrap_or_else(|| Array2::zeros((total_p, total_p)));
    if completion.dim() != (total_p, total_p) || completion.iter().any(|value| !value.is_finite()) {
        return Err(CustomFamilyError::trial_point(format!(
            "exact Jeffreys completion is non-finite or has shape {:?}, expected ({total_p}, {total_p})",
            completion.dim(),
        )));
    }
    Ok(Some((phi, gradient, hphi, completion)))
}

/// The exact second-order Jeffreys completion `−½·G·⟨Z_J K Z_Jᵀ, H''⟩` plus the gate and floor
/// motion, at one information snapshot. `None` while the reduced-information plan is inactive:
/// `Φ` is flat there and the completion vanishes.
pub(crate) fn custom_family_joint_jeffreys_second_order_completion<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    information: &Array2<f64>,
    basis: &Array2<f64>,
) -> Result<Option<Array2<f64>>, CustomFamilyError> {
    let plan = JointJeffreysPlan::prepare(information.view(), basis.view())?;
    if !plan.is_active() {
        return Ok(None);
    }
    let motion = if plan.hessian_motion_active() {
        let eigenbasis = plan.ambient_eigenbasis();
        let rows = jeffreys_first_rotated_rows(family, states, specs, eigenbasis.view())?;
        Some(plan.hessian_motion_from_rotated_rows(&rows)?)
    } else {
        None
    };
    jeffreys_completion_on_plan(family, states, specs, information, basis, &plan, motion.as_ref())
        .map(Some)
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

pub(crate) fn batched_outer_gradient_contract_allows_override(
    robust_jeffreys_hphi: Option<&Array2<f64>>,
) -> bool {
    match robust_jeffreys_hphi {
        None => true,
        Some(hphi) => hphi.iter().all(|value| *value == 0.0),
    }
}
