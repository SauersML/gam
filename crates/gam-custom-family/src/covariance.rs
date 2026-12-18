//! Joint covariance/geometry and the stationarity/KKT-residual machinery in the
//! flattened joint coefficient space: joint penalty
//! application + preconditioner, flat-beta state sync, projected-stationarity and
//! KKT-residual-for-IFT computations, and the joint covariance/geometry assembly.

use super::*;
use gam_terms::construction::CanonicalPenalty;

pub(crate) fn joint_observation_count(states: &[ParameterBlockState]) -> usize {
    states
        .iter()
        .map(|state| state.eta.len())
        .max()
        .unwrap_or(0)
}

/// The gradient of the whole penalty at the coefficients `beta`.
pub(crate) fn joint_penalty_gradient(
    ranges: &[(usize, usize)],
    s_lambdas: &[Array2<f64>],
    beta: &Array1<f64>,
    joint_full_width: Option<&gam_problem::JointPenaltyBundle>,
) -> Array1<f64> {
    assert!(s_lambdas.len() <= ranges.len());
    let mut out = Array1::<f64>::zeros(beta.len());
    for (s_lambda, &(start, end)) in s_lambdas.iter().zip(ranges) {
        gam_linalg::faer_ndarray::fast_av_view_into(
            s_lambda,
            &beta.slice(s![start..end]),
            out.slice_mut(s![start..end]),
        );
    }
    if let Some(bundle) = joint_full_width {
        bundle.add_curvature_into(beta.view(), &mut out);
        bundle.add_pull_into(&mut out);
    }
    out
}

/// The positive diagonal metric of the penalized Hessian: `|diag(H)|` plus the absolute
/// row sums of the penalty blocks. It is the trust-region metric.
///
/// A symmetric decomposition resolves the metric only to `p·ε·‖D‖₂`, so an entry at or below
/// that band is indistinguishable from zero and is raised to it. The band scales with the
/// metric. A metric without a positive entry has no scale, and is the Euclidean one.
///
/// A negative diagonal of an observed Hessian is real curvature scale, so its magnitude
/// enters. The row sum bounds the action of a penalty whose mass lies off its diagonal,
/// as that of a high-order difference penalty does. `diag(S)` understates its scale,
/// and conjugate gradients then crawl where the likelihood curvature vanishes (#715).
pub(crate) fn joint_penalty_preconditioner_diag(
    base_diagonal: &Array1<f64>,
    ranges: &[(usize, usize)],
    s_lambdas: &[Array2<f64>],
    joint_full_width: Option<&gam_problem::JointPenaltyBundle>,
) -> Array1<f64> {
    assert!(s_lambdas.len() <= ranges.len());
    let mut diag = base_diagonal.mapv(f64::abs);
    for (s_lambda, &(start, end)) in s_lambdas.iter().zip(ranges) {
        assert_eq!(s_lambda.dim(), (end - start, end - start));
        for (entry, row) in diag.slice_mut(s![start..end]).iter_mut().zip(s_lambda.rows()) {
            *entry += row.iter().map(|value| value.abs()).sum::<f64>();
        }
    }
    if let Some(bundle) = joint_full_width
        && !bundle.is_empty()
    {
        bundle.add_diag(&mut diag);
    }
    let largest =
        diag.iter().filter(|value| value.is_finite()).fold(0.0_f64, |size, value| size.max(*value));
    let floor = if largest > 0.0 {
        2.0 * diag.len() as f64 * gam_linalg::roundoff::UNIT_ROUNDOFF * largest
    } else {
        1.0
    };
    diag.mapv(|value| if value.is_finite() && value > floor { value } else { floor })
}

pub(crate) fn add_joint_penalty_to_matrix(
    matrix: &mut Array2<f64>,
    ranges: &[(usize, usize)],
    s_lambdas: &[Array2<f64>],
    joint_full_width: Option<&gam_problem::JointPenaltyBundle>,
) {
    for (s_lambda, &(start, end)) in s_lambdas.iter().zip(ranges) {
        let mut block = matrix.slice_mut(s![start..end, start..end]);
        block += s_lambda;
    }
    if let Some(bundle) = joint_full_width
        && !bundle.is_empty()
    {
        bundle.add_to_matrix(matrix);
    }
}

pub(crate) fn flatten_state_betas(
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
) -> Array1<f64> {
    let total = specs.iter().map(|s| s.design.ncols()).sum::<usize>();
    let mut beta = Array1::<f64>::zeros(total);
    let ranges = block_param_ranges(specs);
    for (b, (start, end)) in ranges.into_iter().enumerate() {
        beta.slice_mut(ndarray::s![start..end])
            .assign(&states[b].beta);
    }
    beta
}

pub(crate) fn set_states_from_flat_beta(
    states: &mut [ParameterBlockState],
    specs: &[ParameterBlockSpec],
    beta_flat: &Array1<f64>,
) -> Result<(), CustomFamilyError> {
    let ranges = block_param_ranges(specs);
    let total = ranges.last().map(|(_, e)| *e).unwrap_or(0);
    if beta_flat.len() != total {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "flat beta length mismatch: got {}, expected {}",
                beta_flat.len(),
                total
            ),
        });
    }
    for (b, (start, end)) in ranges.into_iter().enumerate() {
        states[b]
            .beta
            .assign(&beta_flat.slice(ndarray::s![start..end]).to_owned());
    }
    Ok(())
}

/// `residual` without the nonnegative multipliers of the rows of `constraints` tight at
/// `beta`. A slack row carries no multiplier, so a residual along it stays (#3513).
/// `None` when the projection cannot be certified.
pub fn projected_linear_constraint_stationarity_vector(
    residual: &Array1<f64>,
    beta: &Array1<f64>,
    constraints: &ConstraintSet,
) -> Option<Array1<f64>> {
    let p = beta.len();
    if residual.len() != p || constraints.ncols() != p {
        return None;
    }
    gam_solve::active_set::project_stationarity_residual_on_constraint_set(
        residual,
        beta,
        constraints,
        &[],
    )
    .map(|(projected, _active)| projected)
}

/// The gradient `residual` of the penalized objective without the multipliers of each
/// block's tight rows.
///
/// At a minimum over `Aβ ≥ b` that gradient is `Aᵀλ` with `λ ≥ 0` and `λᵢ(Aᵢβ − bᵢ) = 0`,
/// so the part it removes is no convergence defect. A block whose projection fails keeps
/// its raw gradient, which is the stricter reading (#1025).
pub(crate) fn projected_stationarity(
    mut residual: Array1<f64>,
    states: &[ParameterBlockState],
    block_constraints: &[Option<ConstraintSet>],
) -> Array1<f64> {
    let mut start = 0;
    for (state, constraints) in states.iter().zip(block_constraints) {
        let end = start + state.beta.len();
        if let Some(constraints) = constraints
            && let Some(projected) = projected_linear_constraint_stationarity_vector(
                &residual.slice(s![start..end]).to_owned(),
                &state.beta,
                constraints,
            )
        {
            residual.slice_mut(s![start..end]).assign(&projected);
        }
        start = end;
    }
    residual
}

/// The joint log-likelihood score `∇ℓ` that per-block working sets hold.
///
/// A diagonal working set stores `z = η + (∂ℓ/∂η)/w`, so its block's score is
/// `Xᵀ(w ⊙ (z − η))`.
pub(crate) fn exact_newton_joint_gradient_from_eval(
    working_sets: &[BlockWorkingSet],
    specs: &[ParameterBlockSpec],
    states: &[ParameterBlockState],
) -> Result<Array1<f64>, CustomFamilyError> {
    let mismatch = |reason: String| CustomFamilyError::DimensionMismatch {
        reason: format!("joint score: {reason}"),
    };
    if working_sets.len() != specs.len() || states.len() != specs.len() {
        return Err(mismatch(format!(
            "{} working sets and {} states for {} blocks",
            working_sets.len(),
            states.len(),
            specs.len(),
        )));
    }
    let mut score = Vec::with_capacity(specs.iter().map(|spec| spec.design.ncols()).sum());
    for ((work, spec), state) in working_sets.iter().zip(specs).zip(states) {
        let design = spec.solver_design();
        let rows = design.nrows();
        let block_score = match work {
            BlockWorkingSet::ExactNewton { gradient, .. } => gradient.clone(),
            BlockWorkingSet::Diagonal { working_response, working_weights }
                if [working_response.len(), working_weights.len(), state.eta.len()]
                    == [rows; 3] =>
            {
                design.apply_transpose(&(working_weights * &(working_response - &state.eta)))
            }
            BlockWorkingSet::NaturalDiagonal { score, .. } if score.len() == rows => {
                design.apply_transpose(score)
            }
            _ => {
                return Err(mismatch(format!(
                    "a working vector of block `{}` does not have its {rows} rows",
                    spec.name
                )));
            }
        };
        if block_score.len() != spec.design.ncols() {
            return Err(mismatch(format!(
                "block `{}` has {} coefficients and a gradient of {}",
                spec.name,
                spec.design.ncols(),
                block_score.len()
            )));
        }
        score.extend(block_score);
    }
    Ok(Array1::from_vec(score))
}

/// The gradient `residual` of the penalized objective at a mode, projected
/// ([`projected_stationarity`]) for the implicit-function correction.
pub(crate) fn exact_newton_joint_kkt_residual_for_ift(
    residual: Array1<f64>,
    states: &[ParameterBlockState],
    block_constraints: &[Option<ConstraintSet>],
) -> Result<ProjectedKktResidual, CustomFamilyError> {
    let residual = projected_stationarity(residual, states, block_constraints);
    if let Some((index, value)) = residual.indexed_iter().find(|(_, value)| !value.is_finite()) {
        return Err(CustomFamilyError::NumericalFailure {
            reason: format!("the projected KKT residual has {value} at coefficient {index}"),
        });
    }
    Ok(ProjectedKktResidual::from_active_projected(residual))
}

/// Positive-definite gate + exact inverse of a converged posterior precision.
///
/// Inequality constraints restrict support; they do not remove coefficient
/// directions. Their Laplace posterior therefore needs a proper ambient
/// Gaussian before it can be truncated. An indefinite or singular ambient
/// precision cannot be rescued by projecting onto the optimizer's active face:
/// that projection changes an inequality into an equality and manufactures
/// zero variance in every constraint-normal direction.
fn spd_covariance_from_precision(
    precision: &Array2<f64>,
    face: &str,
) -> Result<Array2<f64>, CustomFamilyError> {
    // Small positive curvature is not a structural null: its units depend on
    // the coefficient chart. Use the existing strict, unjittered Cholesky
    // and inverse backward-error certificate, not a spectral rank cutoff.
    // The precision is exactly mirrored, so its triangles owe no rounding band.
    gam_linalg::utils::certified_spd_inverse(
        precision,
        gam_linalg::roundoff::SymmetricAssembly::Mirrored,
        face,
    )
        .map(|certified| certified.into_inverse())
        .map_err(|error| CustomFamilyError::trial_point(format!(
            "joint posterior precision is non-PD at the converged optimum or its inverse could not be certified on the {face}: {error}"
        )))
}

/// `Debug` is derived because the assembly is named in test panic messages that
/// report which variant a refusal produced; every field already derives it.
#[derive(Debug)]
pub(crate) struct JointPosteriorAssembly {
    pub(crate) covariance_conditional: Option<Array2<f64>>,
    pub(crate) geometry: FitGeometry,
    pub(crate) reported_beta: Option<Array1<f64>>,
    /// [`improper_penalty_null_posterior`] of the unarmed, unconstrained
    /// precision this assembly publishes; `None` for an armed or constrained
    /// mode, whose properness is decided elsewhere.
    pub(crate) improper_penalty_null_posterior:
        Option<gam_problem::jeffreys_arming::JeffreysArmingEvidence>,
    pub(crate) likelihood: LikelihoodQuadratic,
}

/// The likelihood as a quadratic at the mode `β̂`, with the Jeffreys term `Φ` in it:
/// `G = −∇²(ℓ + Φ)` and `r = Gβ̂ + ∇(ℓ + Φ)`. They come from the likelihood and are not what the
/// penalties leave of the precision, where a strength at its limit would cost digits.
#[derive(Clone, Debug)]
pub(crate) struct LikelihoodQuadratic {
    pub(crate) mode: Array1<f64>,
    pub(crate) gram: Array2<f64>,
    pub(crate) response: Array1<f64>,
    /// The curvature the criterion reads, where the family has another for it
    /// ([`CustomFamily::criterion_curvature_family`]).
    pub(crate) criterion_gram: Option<Array2<f64>>,
}

/// Whether a certified mode without a Jeffreys term has an improper Laplace posterior on
/// `ker(S_λ)` (#3164, #979).
///
/// On that kernel `precision = H + S_λ` is the likelihood information for every `λ`. Where it is
/// singular there, no smoothing parameter supplies the curvature, and the mode is a point on a
/// likelihood ray where the Newton decrement fell below the objective's resolution. A separated
/// binary likelihood does that along an unpenalized coefficient.
///
/// The kernel and the singularity verdict are those of the Jeffreys term itself, as in the
/// multinomial separation certificate. The numerical rank of the penalized Hessian does not
/// serve: its zero scales with the largest penalized eigenvalue.
fn improper_penalty_null_posterior(
    penalty: &Array2<f64>,
    precision: &Array2<f64>,
) -> Result<Option<gam_problem::jeffreys_arming::JeffreysArmingEvidence>, CustomFamilyError> {
    let unreached =
        gam_solve::estimate::reml::jeffreys_subspace::jeffreys_subspace_from_penalty(
            penalty.view(),
        )
        .map_err(CustomFamilyError::trial_point)?;
    if unreached.ncols() == 0 {
        return Ok(None);
    }
    let plan = gam_solve::estimate::reml::jeffreys_subspace::JointJeffreysPlan::diagnose(
        precision.view(),
        unreached.view(),
    )
    .map_err(CustomFamilyError::trial_point)?;
    if !plan.reduced_information_is_singular() {
        return Ok(None);
    }
    let (information_min, _) = plan.information_extrema();
    Ok(Some(
        gam_problem::jeffreys_arming::JeffreysArmingEvidence::ImproperPenaltyNullPosterior {
            unreached_dim: unreached.ncols(),
            information_min,
            information_floor: plan.numerical_zero(),
        },
    ))
}

/// The Gaussian of precision `ambient⁻¹` truncated to `constraints`: its covariance, geometry
/// and mean. `gradient` is `∇F` at `mode`, so the ambient centre is the Newton point from there.
fn truncated_posterior(
    ambient: Array2<f64>,
    mode: Array1<f64>,
    gradient: &Array1<f64>,
    constraints: LinearInequalityConstraints,
) -> Result<
    (Array2<f64>, gam_solve::constrained_posterior::ConstrainedPosteriorGeometry, Array1<f64>),
    CustomFamilyError,
> {
    use gam_solve::constrained_posterior::{
        ConstrainedPosteriorGeometry, constrained_posterior_correction_from_covariance,
    };
    let center = &mode - &ambient.dot(gradient);
    let correction =
        constrained_posterior_correction_from_covariance(&ambient, &center, &constraints)?;
    let geometry =
        ConstrainedPosteriorGeometry::with_moments(constraints, mode, center, correction);
    let mean = geometry.posterior_mean()?;
    let covariance = match geometry.correction()? {
        Some(correction) => correction.apply_to_covariance(&ambient),
        None => ambient,
    };
    Ok((covariance, geometry, mean))
}

/// What the quadratic at a constrained mode is on the feasible cone, where its precision is not
/// positive definite for `reason`: proper, improper or undecided, and which rows hold the mode.
fn cone_evidence(
    precision: &Array2<f64>,
    constraints: &LinearInequalityConstraints,
    mode: &Array1<f64>,
    reason: String,
) -> Result<gam_solve::constrained_posterior::ConePosteriorMomentDecline, CustomFamilyError> {
    let evidence = gam_solve::constrained_posterior::ConePosteriorMomentDecline::at_converged_mode(
        precision.view(),
        constraints,
        mode,
        reason,
    )
    .map_err(CustomFamilyError::trial_point)?;
    log::debug!(
        "[custom-family covariance] the precision of a constrained mode is not positive definite \
         (#2635, #979): {}",
        evidence.summary()
    );
    Ok(evidence)
}

/// The posterior of a certified mode, which reporting, prediction, sampling and saved models all
/// read, and the degrees of freedom where the criterion has no curvature of its own: its precision `H + S_λ − ∇²Φ`, its covariance, and under inequality
/// constraints the law truncated to them. A posterior mean that is not the mode is
/// `reported_beta`.
pub(crate) fn compute_joint_posterior<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    inner: &BlockwiseInnerResult,
    options: &BlockwiseFitOptions,
) -> Result<JointPosteriorAssembly, CustomFamilyError> {
    let states = &inner.block_states;
    let ranges = block_param_ranges(specs);
    let mode = flatten_state_betas(states, specs);
    let p = mode.len();
    let certified = inner.certified_curvature()?;
    // Not `precision − H`: that carries `ε·‖H‖`, which can hide the null space of `S_λ`.
    let mut penalty = Array2::<f64>::zeros((p, p));
    add_joint_penalty_to_matrix(
        &mut penalty,
        &ranges,
        inner.penalties.s_lambdas(),
        options.joint_penalties.as_deref(),
    );
    symmetrize_dense_in_place(&mut penalty);
    let mut gram = certified.likelihood.clone();
    if let Some(jeffreys) = certified.jeffreys.as_ref() {
        gram += jeffreys;
        symmetrize_dense_in_place(&mut gram);
    }
    let mut precision = &gram + &penalty;
    symmetrize_dense_in_place(&mut precision);
    let penalty_gradient = joint_penalty_gradient(
        &ranges,
        inner.penalties.s_lambdas(),
        &mode,
        options.joint_penalties.as_deref(),
    );
    let criterion_gram = family
        .criterion_curvature_family()
        .map(|criterion| {
            let context = "the criterion's curvature at the mode";
            exact_newton_joint_hessian_symmetrized(&criterion, states, specs, p, context)
        })
        .transpose()?;
    let mut likelihood = LikelihoodQuadratic {
        response: gram.dot(&mode) + penalty_gradient - &inner.gradient,
        mode: mode.clone(),
        gram,
        criterion_gram,
    };

    let block_constraints = collect_block_linear_constraints(family, states, specs)?;
    let constraints =
        crate::blockwise_solve::assemble_joint_linear_constraints(&block_constraints, &ranges, p)?;
    let mut improper_posterior = None;
    let (covariance, constrained_posterior, reported_beta) = match constraints {
        None => {
            if !family.joint_jeffreys_term_required() {
                improper_posterior = improper_penalty_null_posterior(&penalty, &precision)?;
            }
            let covariance = options
                .compute_covariance
                .then(|| {
                    spd_covariance_from_precision(
                        &precision,
                        "full posterior precision H + S_λ + H_Φ + H_completion",
                    )
                })
                .transpose()?;
            (covariance, None, None)
        }
        Some(constraints) => {
            let constraints = constraints.to_dense()?;
            // A constrained mode is only bound to have positive curvature on the face of its binding
            // rows: across them the multipliers hold it. There a negative curvature is left out,
            // which leaves the law of the multipliers, and the posterior is cut off at the
            // constraints like every other (#979, #4638). The active face alone is no substitute: it
            // has zero variance along every constraint normal (#748).
            let mut added = None;
            let mut not_raised = String::new();
            match gam_solve::constrained_posterior::raised_precision(
                &constraints.a,
                &constraints.b,
                &mode,
                &inner.gradient,
                &precision,
            ) {
                Ok(None) => {}
                Ok(Some(raised)) => {
                    let evidence = cone_evidence(
                        &precision,
                        &constraints,
                        &mode,
                        format!(
                            "its curvature across the binding constraints is negative, down to \
                             {:.3e} of the squared multipliers",
                            raised.lowest
                        ),
                    )?;
                    let shift = &raised.precision - &precision;
                    likelihood.response += &shift.dot(&mode);
                    likelihood.gram += &shift;
                    precision = raised.precision;
                    added = Some(gam_solve::constrained_posterior::AddedCurvature {
                        lowest: raised.lowest,
                        evidence,
                    });
                }
                Err(refusal) => {
                    not_raised = format!("; its curvature could not be raised: {refusal}");
                }
            }
            let (covariance, geometry, mean) = match spd_covariance_from_precision(
                &precision,
                "ambient constrained-posterior precision H + S_λ + H_Φ + H_completion",
            ) {
                Ok(ambient) => {
                    let (covariance, geometry, mean) =
                        truncated_posterior(ambient, mode, &inner.gradient, constraints)?;
                    (Some(covariance), geometry.with_added_curvature(added), Some(mean))
                }
                // The mode is honest and is kept, without a covariance.
                Err(reason) => {
                    let decline =
                        cone_evidence(&precision, &constraints, &mode, format!("{reason}{not_raised}"))?;
                    let geometry =
                        gam_solve::constrained_posterior::ConstrainedPosteriorGeometry::with_decline(
                            constraints,
                            mode,
                            decline,
                        );
                    (None, geometry, None)
                }
            };
            geometry.validate_for_dimension(p)?;
            (covariance.filter(|_| options.compute_covariance), Some(geometry), mean)
        }
    };
    Ok(JointPosteriorAssembly {
        covariance_conditional: covariance,
        geometry: FitGeometry {
            coefficient_gauge: gam_problem::gauge::Gauge::identity(
                &ranges.iter().map(|(start, end)| end - start).collect::<Vec<_>>(),
            ),
            penalized_hessian: precision.into(),
            constrained_posterior,
            working: inner.working.clone(),
        },
        reported_beta,
        improper_penalty_null_posterior: improper_posterior,
        likelihood,
    })
}

/// Publish the constrained posterior mean as the returned coefficients, with the
/// log-likelihood at them (gam#2921).
///
/// The profiled objective stays the certified criterion at the mode. The mode's log-likelihood
/// is kept on the constrained-posterior geometry, for the statistics that belong to the mode.
pub(crate) fn install_reported_posterior_mean<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    inner: &mut BlockwiseInnerResult,
    geometry: &mut FitGeometry,
    reported_beta: Option<&Array1<f64>>,
) -> Result<(), CustomFamilyError> {
    let Some(reported_beta) = reported_beta else {
        return Ok(());
    };
    let constrained = geometry.constrained_posterior.as_mut().ok_or_else(|| {
        CustomFamilyError::Optimization {
            context: "reported posterior mean",
            reason: "a published posterior mean carries no constrained-posterior geometry"
                .to_string(),
        }
    })?;
    constrained.mode_log_likelihood = Some(inner.log_likelihood);
    set_states_from_flat_beta(&mut inner.block_states, specs, reported_beta)?;
    refresh_all_block_etas(family, specs, &mut inner.block_states)?;
    inner.log_likelihood = family
        .log_likelihood_only(&inner.block_states)
        .map_err(|reason| CustomFamilyError::Optimization {
            context: "reported posterior mean log-likelihood",
            reason,
        })?;
    Ok(())
}

/// `log|M|₊` of a penalized curvature `M` over its identified subspace `range(M)`, and the kernel
/// that differentiates it; `None` where no penalty is active, whose criterion has no `log|S_λ|₊`
/// to pair it with.
///
/// The determinant is taken over `range(M)`, not over `range(S_λ)`: the latter drops the
/// likelihood curvature of the unpenalized trend, whose growth under shrinkage then drives λ to
/// infinity (gh#752). The kernel is the pseudo-inverse `M⁺` from the same decomposition.
/// `tr(M⁺ Ṁ)` is the exact derivative for every drift on a constant-rank stratum, including the
/// drifts of ψ coordinates and of the GLM curvature that leave `range(S_λ)` (#901).
///
/// `face_tangent` is an orthonormal basis `Z` of an active constraint face's tangent. The Laplace
/// normalizer of a constrained mode integrates the face alone, so there value and kernel are those
/// of `Zᵀ M Z` (gam#2894); with `Z = I` they are the full-space ones bit for bit.
///
/// Where the factor of its parts proves `M` positive definite, every direction counts and value and
/// kernel come from that factor (#3209). Elsewhere they come from the eigenpairs of the sum, of
/// which at least the penalty's rank on the same geometry is kept, since `Zᵀ M Z ⪰ Zᵀ S_λ Z`.
pub(crate) fn projected_log_determinant(
    precision: &PenalizedCurvature,
    penalty: &Array2<f64>,
    face_tangent: Option<&Array2<f64>>,
) -> Result<Option<(f64, PenaltySubspaceTrace)>, CustomFamilyError> {
    if penalty.iter().all(|entry| *entry == 0.0) {
        return Ok(None);
    }
    let on_face = face_tangent.map(|z| precision.on_tangent(z));
    let precision = on_face.as_ref().unwrap_or(precision);
    let in_full_space = |basis: Array2<f64>| match face_tangent {
        Some(z) => z.dot(&basis),
        None => basis,
    };
    if let Some((log_determinant, mut kernel)) = precision.resolved_kernel() {
        kernel.u_s = in_full_space(kernel.u_s);
        kernel.dropped_basis = in_full_space(kernel.dropped_basis);
        return Ok(Some((log_determinant, kernel)));
    }
    let penalty_rank = match face_tangent {
        Some(z) => penalty_rank_at_rounding_band(&z.t().dot(penalty).dot(z)),
        None => penalty_rank_at_rounding_band(penalty),
    }
    .map_err(|error| CustomFamilyError::trial_point(format!("projected penalty: {error}")))?;
    let (eigenvalues, eigenvectors) = precision
        .sum()
        .eigh(Side::Lower)
        .map_err(|error| format!("projected log-determinant: {error}"))?;
    let spectrum = eigenvalues.as_slice().expect("eigh returns contiguous eigenvalues");
    let kept = laplace_precision_kept_eigenpairs(spectrum, penalty_rank).map_err(|reason| {
        CustomFamilyError::trial_point(format!("joint penalty subspace: {reason}"))
    })?;
    if kept.is_empty() {
        return Ok(None);
    }
    // The derivative of the kernel couples the eigenpairs it drops to the kept ones
    // (`PenaltySubspaceTrace::pseudo_inverse_rotation`).
    let dropped: Vec<usize> = (0..spectrum.len()).filter(|index| !kept.contains(index)).collect();
    let basis = |indices: &[usize]| in_full_space(eigenvectors.select(ndarray::Axis(1), indices));
    let kept_eigenvalues = eigenvalues.select(ndarray::Axis(0), &kept);
    Ok(Some((
        kept_eigenvalues.iter().map(|value| value.ln()).sum(),
        PenaltySubspaceTrace {
            u_s: basis(&kept),
            h_proj_inverse: Array2::from_diag(&kept_eigenvalues.mapv(f64::recip)),
            dropped_basis: basis(&dropped),
            dropped_eigenvalues: eigenvalues.select(ndarray::Axis(0), &dropped),
            // The caller holds the operator whose log-determinant this one replaces.
            logdet_correction: 0.0,
        },
    )))
}

/// A fit's covariance corrected for the uncertainty of its outer coordinates.
#[derive(Clone, Debug)]
pub struct SmoothingCorrected {
    /// What the strengths, each averaged over, and the family's own coordinates add to `Σ`.
    pub correction: Array2<f64>,
    pub method: gam_solve::model_types::SmoothingCorrectionMethod,
    /// `J·V_θ·Jᵀ` with `J = ∂β̂/∂θ` beside an averaged `correction`, for the corrected degrees of
    /// freedom.
    pub first_order: Option<Array2<f64>>,
    /// See [`gam_solve::model_types::FitArtifacts::criterion_correction_trace`].
    pub criterion_trace: Option<f64>,
    /// `Σ + correction`, truncated to the constraints of a constrained fit.
    pub covariance: Array2<f64>,
}

/// A certified optimum over the outer coordinates `θ = [ρ | ψ]`: the log strengths, and the
/// family's own hyperparameters.
pub(crate) struct OuterOptimum<'a> {
    pub(crate) specs: &'a [ParameterBlockSpec],
    pub(crate) penalties: &'a BlockPenaltyRoots,
    /// The coordinate of `rho` that is the strength of each penalty, in the order of
    /// [`BlockPenaltyRoots::terms`]. `None`, or no entry, for one that is fixed.
    pub(crate) strength_of: &'a [Option<usize>],
    pub(crate) rho: &'a Array1<f64>,
    /// `∂_ψ∇_βF` at fixed `β̂`, one column for every hyperparameter (#2677).
    pub(crate) psi_scores: Option<&'a Array2<f64>>,
    pub(crate) hessian: &'a Array2<f64>,
    /// Empty where the search measured none.
    pub(crate) gradient: &'a Array1<f64>,
    /// The coordinates at a rail, which have no finite variance (#2337 Thm 2.3).
    pub(crate) excluded: &'a [usize],
}

impl OuterOptimum<'_> {
    /// Every strength with its penalty, and the fixed strengths with theirs after them. Penalties
    /// tied to one strength are one penalty.
    fn penalties(&self) -> Result<(Array1<f64>, Vec<CanonicalPenalty>), CustomFamilyError> {
        let ranges = block_param_ranges(self.specs);
        let total = ranges.last().map_or(0, |range| range.1);
        let mut strengths =
            exact_lambdas_from_log_strengths(self.rho, "smoothing correction")?.to_vec();
        let mut tied = vec![Vec::new(); self.rho.len()];
        for (slot, term) in self.penalties.terms().iter().enumerate() {
            let start = term.block.map_or(0, |block| ranges[block].0);
            let columns = start + term.columns.start..start + term.columns.end;
            match self.strength_of.get(slot).copied().flatten() {
                Some(strength) => tied[strength].push((columns, &term.root)),
                None => {
                    strengths.push(term.lambda);
                    tied.push(vec![(columns, &term.root)]);
                }
            }
        }
        let penalty = |terms: &Vec<(std::ops::Range<usize>, &Arc<Array2<f64>>)>| {
            let start = terms.iter().map(|(columns, _)| columns.start).min().unwrap_or(0);
            let end = terms.iter().map(|(columns, _)| columns.end).max().unwrap_or(0);
            let rows = terms.iter().map(|(_, root)| root.nrows()).sum();
            let mut stacked = Array2::<f64>::zeros((rows, end - start));
            let mut first = 0;
            for (columns, root) in terms {
                let last = first + root.nrows();
                stacked
                    .slice_mut(s![first..last, columns.start - start..columns.end - start])
                    .assign(root.as_ref());
                first = last;
            }
            // Roots on the same columns share directions, and an average needs a row for each once.
            let root = if terms.len() > 1 {
                let sum = stacked.t().dot(&stacked);
                gam_problem::structural_penalty_root(&sum, None, 0.0)
                    .map_err(|error| CustomFamilyError::trial_point(error.to_string()))?
            } else {
                stacked
            };
            Ok::<_, CustomFamilyError>(CanonicalPenalty {
                local: root.t().dot(&root).into_shared(),
                col_range: start..end,
                total_dim: total,
                nullity: end - start - root.nrows(),
                root: root.into_shared(),
                positive_eigenvalues: Vec::new(),
            })
        };
        let penalties = tied.iter().map(penalty).collect::<Result<_, _>>()?;
        Ok((strengths.into(), penalties))
    }
}

/// Correct a fit's covariance for the uncertainty of its outer coordinates.
///
/// Every strength is averaged over, with the others and `ψ` at their optimum
/// ([`gam_solve::strength_average`]). A strength without an average, and `ψ`, keep their part of
/// the first-order correction `J·V_θ·Jᵀ`, `J = −Σ·∂_θ∇_βF` (#2346). So do the strengths of
/// constrained coefficients where a draw meets a constraint
/// ([`gam_solve::constrained_posterior::ConstrainedPosteriorGeometry::averaged_correction`]).
///
/// `Σ` is always the inverse of the penalized Hessian, which a constrained fit's reported
/// covariance is not: that one is already truncated, and both the coefficients' response and the
/// corrected law are those of the Gaussian before the truncation.
pub(crate) fn smoothing_corrected(
    geometry: &FitGeometry,
    covariance_conditional: &Array2<f64>,
    likelihood: LikelihoodQuadratic,
    outer: &OuterOptimum<'_>,
) -> Result<
    Result<SmoothingCorrected, gam_solve::model_types::SmoothingCorrectionAbsence>,
    CustomFamilyError,
> {
    use gam_solve::model_types::{SmoothingCorrectionAbsence, SmoothingCorrectionMethod};
    use gam_solve::strength_average::{NoiseVariance, QuadraticFit, Walls};

    let posterior = geometry.constrained_posterior.as_ref();
    let ambient = match posterior.map(|posterior| posterior.unconstrained_center()) {
        None => covariance_conditional.clone(),
        Some(Ok(_)) => spd_covariance_from_precision(
            geometry.penalized_hessian.as_array(),
            "constrained fit's penalized Hessian",
        )?,
        Some(Err(detail)) => {
            return Ok(Err(
                SmoothingCorrectionAbsence::ConstrainedTruncationRefused { detail },
            ));
        }
    };
    let LikelihoodQuadratic { mode, gram, response, criterion_gram } = likelihood;
    let (strengths, penalties) = outer.penalties()?;
    let (p, count) = (mode.len(), outer.rho.len());
    let no_scores = Array2::<f64>::zeros((p, 0));
    let psi_scores = outer.psi_scores.unwrap_or(&no_scores);
    let dimension = count + psi_scores.ncols();
    if psi_scores.nrows() != p || outer.hessian.dim() != (dimension, dimension) {
        return Err(CustomFamilyError::trial_point(format!(
            "smoothing correction: {count} strengths, psi scores of shape {:?} and an outer \
             Hessian of shape {:?} for {p} coefficients",
            psi_scores.dim(),
            outer.hessian.dim(),
        )));
    }
    let inverted = match gam_solve::estimate::invert_identified_rho_hessian(
        outer.hessian,
        0,
        outer.gradient,
        None,
        outer.excluded,
        &[],
    ) {
        Ok(inverted) => inverted,
        Err(refusal) => {
            return Ok(Err(SmoothingCorrectionAbsence::InteriorRhoHessianRefused { refusal }));
        }
    };
    let theta_covariance = inverted.inverse();

    let mut scores = Array2::<f64>::zeros((p, dimension));
    for (index, penalty) in penalties.iter().enumerate().take(count) {
        let columns = penalty.col_range.clone();
        let force = penalty.local.dot(&mode.slice(s![columns.clone()]));
        scores.slice_mut(s![columns, index]).scaled_add(strengths[index], &force);
    }
    scores.slice_mut(s![.., count..]).assign(psi_scores);
    let slopes = -ambient.dot(&scores);
    let mut first_order = slopes.dot(&theta_covariance).dot(&slopes.t());
    symmetrize_dense_in_place(&mut first_order);
    let criterion_trace = criterion_gram
        .map(|gram| {
            gam_solve::inference::information_criteria::wps_correction_term(
                gram.view(),
                first_order.view(),
                1.0,
            )
        })
        .transpose()
        .map_err(|error| CustomFamilyError::trial_point(error.to_string()))?;

    // `V_θ = Var(ρ | ψ) + Var(ψ, with ρ following)`. The average takes the place of the first.
    let mut rho_covariance = theta_covariance.slice(s![..count, ..count]).to_owned();
    let mut own = Array2::<f64>::zeros((p, p));
    if dimension > count {
        let columns = theta_covariance.slice(s![.., count..]);
        let (variances, axes) = columns
            .slice(s![count.., ..])
            .to_owned()
            .eigh(Side::Lower)
            .map_err(|error| CustomFamilyError::trial_point(format!("Var(psi): {error}")))?;
        let rounding = gam_linalg::roundoff::accumulation_growth(dimension)
            * variances.iter().copied().fold(0.0, f64::max);
        let scales = variances.mapv(|variance| {
            if variance > rounding { variance.sqrt().recip() } else { 0.0 }
        });
        let deviations = columns.dot(&axes) * &scales;
        let following = deviations.slice(s![..count, ..]);
        rho_covariance -= &following.dot(&following.t());
        let shifts = slopes.dot(&deviations);
        own = shifts.dot(&shifts.t());
    }
    let inverse_root = gam_linalg::utils::certified_spd_factorize(
        geometry.penalized_hessian.as_array(),
        gam_linalg::roundoff::SymmetricAssembly::Mirrored,
        "penalized Hessian of the averaged strengths",
    )
    .map_err(|error| CustomFamilyError::trial_point(error.to_string()))?
    .inverse_root();
    let average = |walls: Option<&Walls>| {
        QuadraticFit {
            gram: &gram,
            response: &response,
            penalties: &penalties,
            strengths: &strengths,
            noise: NoiseVariance::Known(1.0),
        }
        .averaged_correction(&inverse_root, &rho_covariance, &slopes, walls)
    };
    let averaged = match posterior {
        Some(posterior) => posterior.averaged_correction(&ambient, average),
        None => average(None),
    }
    .map_err(CustomFamilyError::trial_point)?;
    let (mut correction, method, first_order) = match averaged {
        Some(averaged) if count > 0 => (own + &averaged.matrix, averaged.method, Some(first_order)),
        _ => {
            let method = SmoothingCorrectionMethod::FirstOrderIdentifiedSubspace {
                active_rank: inverted.root.ncols(),
                rho_dimension: dimension,
            };
            (first_order, method, None)
        }
    };
    symmetrize_dense_in_place(&mut correction);

    let truncated = match posterior {
        Some(posterior) => posterior
            .slope_at_mode(geometry.penalized_hessian.as_array(), 1.0)
            .and_then(|slope| posterior.smoothing_corrected(&ambient, &correction, &slope))
            .and_then(|(ambient, law)| law.covariance(&ambient)),
        None => Ok(ambient + &correction),
    };
    Ok(truncated
        .map(|covariance| SmoothingCorrected {
            correction,
            method,
            first_order,
            criterion_trace,
            covariance,
        })
        .map_err(|detail| SmoothingCorrectionAbsence::ConstrainedTruncationRefused { detail }))
}

#[cfg(test)]
mod required_covariance_tests {
    //! Pins the #2299 posterior-completeness invariant at its production seam.
    //! A converged mode whose joint posterior precision `M = H + S_λ` is
    //! singular cannot define the required posterior mean. Covariance
    //! factorization must therefore refuse fit assembly, never mint a
    //! mode-only artifact. The fixture is genuinely singular (not a marginal
    //! knife-edge), so the assertion is deterministic and load-independent.
    use super::*;
    use crate::test_support::exact_newton_block;
    use gam_problem::test_support::spec_from_dense;
    use ndarray::array;

    #[test]
    fn posterior_inverse_preserves_small_positive_curvature() {
        let precision = array![[1.0e-12, 2.0e-7], [2.0e-7, 1.0]];
        let covariance = spd_covariance_from_precision(&precision, "small score units").unwrap();
        let expected = array![[1.0e12, -2.0e5], [-2.0e5, 1.0]] / 0.96;
        for (&actual, &expected) in covariance.iter().zip(expected.iter()) {
            assert!((actual - expected).abs() <= 1e-12 * expected.abs());
        }
        for precision in [array![[1., 1.], [1., 1.]], array![[1., 2.], [2., 1.]]] {
            assert!(spd_covariance_from_precision(&precision, "invalid precision").is_err());
        }
    }

    #[derive(Clone)]
    struct TrivialFamily;

    impl CustomFamily for TrivialFamily {
        fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
            if states.len() != 1 {
                return Err(format!(
                    "TrivialFamily is a single-block fixture; got {} blocks",
                    states.len()
                ));
            }
            Ok(FamilyEvaluation {
                log_likelihood: 0.0,
                blockworking_sets: vec![],
            })
        }
    }

    /// One-dimensional Jeffreys fixture whose information is locally
    /// `I(beta) = 0.5 - 2 beta²` at `beta = 0`. Its first derivative vanishes,
    /// so the divided-difference `H_Phi` is exactly zero, while the omitted
    /// second-directional completion is
    /// `-0.5 * I'' / I = 4`. This isolates the terminal-covariance seam: a
    /// precision assembled from only `H + H_Phi` is 1, while the true
    /// inner-objective precision is 5.
    #[derive(Clone)]
    struct CompletionOnlyJeffreysFamily;

    impl CustomFamily for CompletionOnlyJeffreysFamily {
        fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
            if states.len() != 1 {
                return Err(format!(
                    "CompletionOnlyJeffreysFamily is a single-block fixture; got {} blocks",
                    states.len()
                ));
            }
            Ok(FamilyEvaluation {
                log_likelihood: -0.5 * states[0].beta[0].powi(2),
                blockworking_sets: vec![exact_newton_block(
                    array![-states[0].beta[0]],
                    array![[1.0]],
                )],
            })
        }

        fn joint_jeffreys_term_required(&self) -> bool {
            true
        }

        fn joint_jeffreys_information_matches_observed_hessian(&self) -> bool {
            false
        }

        fn joint_jeffreys_information_with_specs(
            &self,
            states: &[ParameterBlockState],
            specs: &[ParameterBlockSpec],
        ) -> Result<Option<Array2<f64>>, String> {
            assert_eq!(states.len(), 1);
            assert_eq!(specs.len(), 1);
            Ok(Some(array![[0.5]]))
        }

        fn joint_jeffreys_information_directional_derivative_all_axes_with_specs(
            &self,
            states: &[ParameterBlockState],
            specs: &[ParameterBlockSpec],
        ) -> Result<Option<Vec<Array2<f64>>>, String> {
            assert_eq!(states.len(), 1);
            assert_eq!(specs.len(), 1);
            Ok(Some(vec![array![[0.0]]]))
        }

        fn joint_jeffreys_information_contracted_trace_hessian_with_specs(
            &self,
            states: &[ParameterBlockState],
            specs: &[ParameterBlockSpec],
            weight: &Array2<f64>,
        ) -> Result<Option<Array2<f64>>, String> {
            assert_eq!(states.len(), 1);
            assert_eq!(specs.len(), 1);
            Ok(Some(array![[-4.0 * weight[[0, 0]]]]))
        }
    }

    #[test]
    fn terminal_covariance_includes_exact_jeffreys_completion_2612() {
        let spec = ParameterBlockSpec {
            initial_beta: Some(array![0.0]),
            ..spec_from_dense("completion-only-jeffreys", array![[1.0]])
        };
        let options =
            BlockwiseFitOptions { compute_covariance: true, ..BlockwiseFitOptions::default() };
        let family = CompletionOnlyJeffreysFamily;
        let mode =
            inner_blockwise_fit(&family, &[spec.clone()], &[Array1::zeros(0)], &options, None)
                .expect("the coefficient solve");
        let posterior = compute_joint_posterior(&family, &[spec], &mode, &options)
        .expect("completion-augmented posterior");
        // `H = 1`, `H_Φ = 0`, and the completion is `−½·K·(−4)`.
        let weight = gam_solve::estimate::reml::jeffreys_subspace::JointJeffreysPlan::prepare(
            array![[0.5]].view(),
            array![[1.0]].view(),
        )
        .expect("the information's spectrum")
        .contracted_trace_weight()[[0, 0]];
        let precision = 1.0 + 2.0 * weight;
        assert!(weight > 1.0, "the prior acts at half an observation");
        let published = posterior.geometry.penalized_hessian.as_array()[[0, 0]];
        assert!(
            (published - precision).abs() <= 1.0e-12,
            "terminal geometry must expose H + H_Phi + H_completion: {published} vs {precision}"
        );
        let covariance = posterior
            .covariance_conditional
            .expect("requested covariance");
        assert!(
            (covariance[[0, 0]] - 1.0 / precision).abs() <= 1.0e-12,
            "the covariance must invert the true precision {precision}, got {}",
            covariance[[0, 0]]
        );
    }

    #[derive(Clone)]
    struct LowerBoundedQuadratic;

    impl CustomFamily for LowerBoundedQuadratic {
        fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
            let beta = states[0].beta[0];
            Ok(FamilyEvaluation {
                log_likelihood: -0.5 * (beta + 1.0).powi(2),
                blockworking_sets: vec![exact_newton_block(array![-1.0 - beta], array![[1.0]])],
            })
        }

        fn block_linear_constraints(
            &self,
            states: &[ParameterBlockState],
            block_idx: usize,
            spec: &ParameterBlockSpec,
        ) -> Result<Option<ConstraintSet>, String> {
            assert_eq!(block_idx, 0);
            assert_eq!(
                states[block_idx].beta.len(),
                1,
                "block `{}` must carry the single bounded coefficient this constraint row addresses",
                spec.name
            );
            Ok(Some(ConstraintSet::Dense(LinearInequalityConstraints {
                a: array![[1.0]],
                b: array![0.0],
            })))
        }
    }

    /// The posterior of a certified mode whose likelihood Hessian and `∇F` are given.
    pub(super) fn posterior_at<F: CustomFamily + Clone + Send + Sync + 'static>(
        family: &F,
        specs: &[ParameterBlockSpec],
        states: &[ParameterBlockState],
        log_lambdas: &[Array1<f64>],
        likelihood: &Array2<f64>,
        gradient: Array1<f64>,
        compute_covariance: bool,
    ) -> Result<JointPosteriorAssembly, CustomFamilyError> {
        compute_joint_posterior(
            family,
            specs,
            &crate::test_support::certified_mode(
                states.to_vec(),
                BlockPenaltyRoots::new(specs, log_lambdas, None)?,
                likelihood.clone(),
                gradient,
            ),
            &BlockwiseFitOptions { compute_covariance, ..BlockwiseFitOptions::default() },
        )
    }

    /// One 3-coefficient block whose unpenalized Hessian and penalty share the
    /// null direction `e3`, so `M = H + S_λ` (at λ = e^0 = 1) is
    /// `[[5, 0.2, 0], [0.2, 11, 0], [0, 0, 0]]` -- singular along `e3`, i.e. the
    /// posterior is improper and no finite covariance exists.
    fn singular_joint_fixture() -> (
        Vec<ParameterBlockSpec>,
        Vec<ParameterBlockState>,
        Vec<Array1<f64>>,
        Array2<f64>,
    ) {
        let s = array![[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]];
        let unpenalized = array![[4.0, 0.2, 0.0], [0.2, 9.0, 0.0], [0.0, 0.0, 0.0]];
        let beta = array![1.0, -1.0, 3.0];
        let spec = ParameterBlockSpec {
            penalties: vec![PenaltyMatrix::Dense(s)],
            nullspace_dims: vec![1],
            initial_log_lambdas: array![0.0],
            initial_beta: Some(beta.clone()),
            ..spec_from_dense("degenerate", Array2::zeros((1, 3)))
        };
        let state = ParameterBlockState {
            beta,
            eta: Array1::zeros(1),
        };
        (vec![spec], vec![state], vec![array![0.0]], unpenalized)
    }

    /// One 2-coefficient block with a lower bound on the first coordinate and an
    /// unpenalized Hessian whose ambient form is INDEFINITE. `H + S_λ` is
    /// `[[1, 0], [0, -2]]`: strictly positive along the constrained coordinate
    /// and negative along the free one, which is the shape a constrained
    /// optimum takes when curvature is blocked by an active bound (#2387's
    /// Gaussian location-scale case, whose per-row information has determinant
    /// `−2r²κ² < 0`).
    fn indefinite_ambient_constrained_fixture() -> (
        Vec<ParameterBlockSpec>,
        Vec<ParameterBlockState>,
        Vec<Array1<f64>>,
        Array2<f64>,
    ) {
        // `[[1, 3], [3, 1]]` has eigenvalues `-2` and `4`, so the AMBIENT
        // precision is indefinite and the SPD gate must refuse it — and it is
        // strictly copositive on the nonnegative orthant, so the posterior
        // truncated to `{beta >= 0}` is PROPER. Both halves are load-bearing:
        // the test's whole claim is that a proper-but-unreachable law costs the
        // covariance channel and nothing else, and a fixture whose law does not
        // exist cannot exhibit that.
        //
        // TWO constraint rows are not a stylistic choice. With one inequality
        // the recession cone is a half-space, which contains a full line
        // through the origin, so it contains `d` or `-d` for EVERY direction —
        // an indefinite `H` is then improper on it no matter which coordinate
        // the row touches. Properness with an indefinite ambient needs a cone
        // salient enough to exclude the negative direction together with its
        // negation, and that takes at least two rows.
        let unpenalized = array![[1.0, 3.0], [3.0, 1.0]];
        let beta = array![0.25, 0.5];
        let spec = ParameterBlockSpec {
            penalties: vec![PenaltyMatrix::Dense(Array2::zeros((2, 2)))],
            nullspace_dims: vec![2],
            initial_log_lambdas: array![0.0],
            initial_beta: Some(beta.clone()),
            ..spec_from_dense("indefinite-ambient", Array2::zeros((1, 2)))
        };
        let state = ParameterBlockState {
            beta,
            eta: Array1::zeros(1),
        };
        (vec![spec], vec![state], vec![array![0.0]], unpenalized)
    }

    #[derive(Clone)]
    struct TwoCoefficientLowerBounded;

    impl CustomFamily for TwoCoefficientLowerBounded {
        fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
            let beta = states[0].beta.clone();
            Ok(FamilyEvaluation {
                log_likelihood: 0.0,
                blockworking_sets: vec![exact_newton_block(
                    array![-beta[0] - 3.0 * beta[1], -3.0 * beta[0] - beta[1]],
                    array![[1.0, 3.0], [3.0, 1.0]],
                )],
            })
        }

        fn block_linear_constraints(
            &self,
            states: &[ParameterBlockState],
            block_idx: usize,
            spec: &ParameterBlockSpec,
        ) -> Result<Option<ConstraintSet>, String> {
            assert_eq!(block_idx, 0);
            assert_eq!(
                states[block_idx].beta.len(),
                2,
                "block `{}` must carry both coefficients the constraint row spans",
                spec.name
            );
            Ok(Some(ConstraintSet::Dense(LinearInequalityConstraints {
                a: array![[1.0, 0.0], [0.0, 1.0]],
                b: array![0.0, 0.0],
            })))
        }
    }

    /// #2442, and the executable form of a boundary that a comment could not
    /// hold: an indefinite AMBIENT precision must cost the covariance channel
    /// and nothing else.
    ///
    /// Two ways to break this, and the test fails on both.
    ///
    /// * Propagate the SPD refusal (a bare `?` on the ambient inverse) and the
    ///   whole fit disappears. The optimization converged; a derived quantity
    ///   being unreachable by one route is not a fit-quality failure, and
    ///   #2387 already showed what refusing here costs — one Gaussian
    ///   location-scale wiggle configuration stopped assembling.
    /// * Substitute the active-face reduction and a covariance comes back that
    ///   reports exactly zero variance in every constraint-normal direction.
    ///   That is the `λ → ∞` endpoint of the truncated formula and the #748
    ///   fabrication this path exists to remove.
    ///
    /// The honest answer is neither: report the fit, decline the covariance,
    /// and leave the estimand gap visible until the cone-truncated moments can
    /// be reached without inverting an indefinite `H`.
    ///
    /// The fixture was replaced rather than tuned. It used to be
    /// `H = diag(1, -2)` under the single row `beta_0 >= 0`, whose cone-truncated
    /// posterior is IMPROPER — `d = (0, 1)` is feasible with `d'Hd = -2` — so the
    /// `expect` message below was asserting the opposite of what its own fixture
    /// exhibited, and the test passed only because a declined covariance channel
    /// looked the same either way. That fixture now has its own test, directly
    /// below, asserting that the fit keeps its mode under a decline naming the
    /// impropriety (#979). See
    /// `a_cone_improper_posterior_keeps_the_mode_under_a_named_decline`.
    #[test]
    fn indefinite_ambient_precision_declines_the_covariance_and_keeps_the_fit() {
        let (specs, states, per_block, unpenalized) = indefinite_ambient_constrained_fixture();
        let assembly = posterior_at(
            &TwoCoefficientLowerBounded,
            &specs,
            &states,
            &per_block,
            &unpenalized,
            Array1::zeros(2),
            true,
        )
        .expect(
            "a converged constrained fit whose ambient precision is indefinite must still \
             assemble: the posterior is proper on the feasible cone and only this ROUTE to \
             its moments is unavailable",
        );
        assert!(
            assembly.covariance_conditional.is_none(),
            "the covariance channel must be declined, not filled with the active-face \
             answer: a zero-variance constraint-normal direction is the #748 fabrication, \
             got {:?}",
            assembly.covariance_conditional,
        );
        let constrained = assembly
            .geometry
            .constrained_posterior
            .as_ref()
            .expect("the fitted cone identity must survive the moment decline");
        let decline = constrained
            .decline()
            .expect("an ambient-indefinite proper cone must carry a typed moment decline");
        assert_eq!(
            decline.properness.is_proper(),
            Some(true),
            "the decline must preserve the live proof that the cone posterior exists",
        );
        assert_eq!(
            constrained.constraints.a,
            Array2::<f64>::eye(2),
            "the declaration that makes the indefinite posterior proper must not be erased",
        );
        assert!(
            assembly.reported_beta.is_none(),
            "the posterior mean is a function of the same unreachable ambient covariance, so \
             the caller must keep the converged mode rather than receive a fabricated centre",
        );
        assert_eq!(
            assembly.geometry.penalized_hessian.as_array(),
            &array![[1.0, 3.0], [3.0, 1.0]],
            "the full-space precision is still the honest curvature of the fit and must be \
             reported unchanged",
        );
    }

    /// The fixture the test above used to carry, kept because it is a
    /// counterexample rather than a variant: `H = diag(1, -2)` with the single
    /// row `beta_0 >= 0`. The recession cone is the half-space `{d_0 >= 0}`,
    /// which contains the whole `d_0 = 0` line, so `d = (0, 1)` is feasible with
    /// `d'Hd = -2`. The cone-truncated posterior is IMPROPER — its mass diverges
    /// along a direction the constraint does not touch.
    ///
    /// It sat under an assertion that the posterior "is proper on the feasible
    /// cone and only this ROUTE to its moments is unavailable". That reading is
    /// false here by one line of arithmetic, and the decline must say so: its
    /// certificate proves the quadratic approximation IMPROPER.
    ///
    /// #979: that proof says nothing against the converged mode, so the fit keeps
    /// the mode. What it may not do is publish covariance, and it may not be a
    /// silent absence either: the decline carries the verdict, the inertia that
    /// decided it, the ambient gate's reason and the rows the mode binds, and
    /// every moment consumer refuses by that summary.
    #[test]
    fn a_cone_improper_posterior_keeps_the_mode_under_a_named_decline() {
        let (specs, states, per_block, unpenalized) = cone_improper_constrained_fixture();
        let assembly = posterior_at(
            &OneCoefficientLowerBoundedIndefinite,
            &specs,
            &states,
            &per_block,
            &unpenalized,
            Array1::zeros(2),
            true,
        )
        .expect("a proved-improper cone keeps its converged mode under a typed decline");
        assert!(
            assembly.covariance_conditional.is_none(),
            "an improper quadratic approximation has no covariance to publish, got {:?}",
            assembly.covariance_conditional,
        );
        assert!(
            assembly.reported_beta.is_none(),
            "no posterior mean exists to report, so the caller keeps the converged mode",
        );
        let constrained = assembly
            .geometry
            .constrained_posterior
            .as_ref()
            .expect("the fitted cone identity must survive the moment decline");
        let decline = constrained
            .decline()
            .expect("a proved-improper cone must carry a typed moment decline");
        assert_eq!(
            decline.properness.is_proper(),
            Some(false),
            "the decline must preserve the proof that the quadratic approximation is improper",
        );
        assert_eq!(
            decline.active_rows,
            vec![0],
            "the mode binds the single lower bound beta_0 >= 0",
        );
        let summary = decline.summary();
        for needle in [
            "IMPROPER",
            "In(ZᵀHZ)",
            "non-PD at the converged optimum",
            "binds constraint row(s) [0]",
        ] {
            assert!(
                summary.contains(needle),
                "the decline must name {needle:?}, got: {summary}"
            );
        }
        let refusals = [
            constrained.posterior_mean().err(),
            constrained.unconstrained_center().err(),
            constrained.correction().err(),
        ];
        for refusal in refusals {
            let reason = refusal.expect("a declined posterior has no moments to hand out");
            assert!(
                reason.contains("IMPROPER"),
                "every moment consumer must refuse by the decline's summary, got: {reason}"
            );
        }
    }

    /// Where the quadratic is proved improper but the multiplier holds the bound coordinate
    /// (`M = diag(−1, 2)` under `β₀ ≥ 0` at `(0, 0.5)`, score `(−100, 0)` so `μ = 100`), the law
    /// is that of the multiplier: it leaves the negative curvature out and is cut off at the bound
    /// (#979, #4638). Its mean and covariance are what the assembly reports, the saved precision is
    /// the law's own, and the evidence that arms the Jeffreys refit stays with it.
    #[test]
    fn a_mode_held_by_its_multiplier_reports_a_mean_and_covariance_not_the_mode() {
        let (specs, states, per_block, unpenalized_indefinite_on_the_face) =
            cone_improper_constrained_fixture();
        assert_eq!(
            unpenalized_indefinite_on_the_face[[1, 1]],
            -2.0,
            "the shared fixture is the face-indefinite one; this test swaps in its own curvature"
        );
        let unpenalized = array![[-1.0, 0.0], [0.0, 2.0]];
        let assembly = posterior_at(
            &OneCoefficientLowerBoundedIndefinite,
            &specs,
            &states,
            &per_block,
            &unpenalized,
            array![100.0, 0.0],
            true,
        )
        .expect("a multiplier of 100 holds the bound coordinate against a curvature of -1");
        let constrained = assembly
            .geometry
            .constrained_posterior
            .as_ref()
            .expect("the fitted cone identity must survive");
        assert!(constrained.decline().is_none(), "the law is a reportable posterior");
        let added = constrained
            .added_curvature
            .as_ref()
            .expect("the posterior says that its curvature was raised");
        assert!((added.lowest + 1e-4).abs() <= 1e-15, "-1 against 100², got {}", added.lowest);
        assert_eq!(added.evidence.properness.is_proper(), Some(false));
        assert!(constrained.moment_evidence().is_some(), "the Jeffreys refit reads the evidence here");
        let precision = assembly.geometry.penalized_hessian.as_array();
        assert!(precision[[0, 0]] > 0.0 && precision[[0, 1]] == 0.0 && precision[[1, 1]] == 2.0, "{precision:?}");

        // `t ≥ 0` with density `e^{−100t − ht²/2}`. In units of `1/√h`, with `a = 100/√h`, the mean is
        // `1/(a + 2/(a + 3/(a + …)))` and the variance `1 − a·mean − mean²`.
        let unit = precision[[0, 0]].sqrt().recip();
        let rate = 100.0 * unit;
        let tail = (2..40).rev().fold(rate, |inner, k| rate + f64::from(k) / inner);
        let mean = unit / tail;
        let variance = unit * unit * (1.0 - rate / tail - tail.powi(-2));
        let reported = assembly.reported_beta.as_ref().expect("the law has a mean");
        assert_eq!(Some(reported), constrained.posterior_mean().ok().as_ref());
        assert!(
            (reported[0] - mean).abs() <= 1e-9 && (reported[1] - 0.5).abs() <= 1e-14,
            "E[β] = ({mean}, 0.5), got {reported:?}"
        );
        // The multiplier alone is an exponential of mean and spread 1/100. The raised curvature is a
        // thousandth of 100², a third of the moments' accuracy, and moves them by 0.2 % and 0.3 %.
        assert!((mean - 0.01).abs() <= 2e-5 && (variance.sqrt() - 0.01).abs() <= 3e-5, "{mean}, {variance:e}");
        let covariance = assembly
            .covariance_conditional
            .as_ref()
            .expect("compute_covariance publishes the law's covariance");
        assert!(
            (covariance[[0, 0]] - variance).abs() <= 1e-8
                && (covariance[[1, 1]] - 0.5).abs() <= 1e-14
                && covariance[[0, 1]].abs() <= 1e-14,
            "Cov[β] = diag({variance:e}, 1/2), got {covariance:?}"
        );
    }

    fn cone_improper_constrained_fixture() -> (
        Vec<ParameterBlockSpec>,
        Vec<ParameterBlockState>,
        Vec<Array1<f64>>,
        Array2<f64>,
    ) {
        let unpenalized = array![[1.0, 0.0], [0.0, -2.0]];
        let beta = array![0.0, 0.5];
        let spec = ParameterBlockSpec {
            penalties: vec![PenaltyMatrix::Dense(Array2::zeros((2, 2)))],
            nullspace_dims: vec![2],
            initial_log_lambdas: array![0.0],
            initial_beta: Some(beta.clone()),
            ..spec_from_dense("cone-improper", Array2::zeros((1, 2)))
        };
        let state = ParameterBlockState {
            beta,
            eta: Array1::zeros(1),
        };
        (vec![spec], vec![state], vec![array![0.0]], unpenalized)
    }

    #[derive(Clone)]
    struct OneCoefficientLowerBoundedIndefinite;

    impl CustomFamily for OneCoefficientLowerBoundedIndefinite {
        fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
            let beta = states[0].beta.clone();
            Ok(FamilyEvaluation {
                log_likelihood: 0.0,
                blockworking_sets: vec![exact_newton_block(
                    array![-beta[0], 2.0 * beta[1]],
                    array![[1.0, 0.0], [0.0, -2.0]],
                )],
            })
        }

        fn block_linear_constraints(
            &self,
            states: &[ParameterBlockState],
            block_idx: usize,
            spec: &ParameterBlockSpec,
        ) -> Result<Option<ConstraintSet>, String> {
            assert_eq!(block_idx, 0);
            assert_eq!(
                states[block_idx].beta.len(),
                2,
                "block `{}` must carry both coefficients the constraint row spans",
                spec.name
            );
            Ok(Some(ConstraintSet::Dense(LinearInequalityConstraints {
                a: array![[1.0, 0.0]],
                b: array![0.0],
            })))
        }
    }

    #[test]
    fn required_covariance_errors_on_singular_posterior_precision() {
        let (specs, states, per_block, unpenalized) = singular_joint_fixture();
        let result = posterior_at(
            &TrivialFamily,
            &specs,
            &states,
            &per_block,
            &unpenalized,
            Array1::zeros(3),
            true,
        );
        assert!(
            result.is_err(),
            "a singular joint posterior must refuse fit assembly; got {result:?}"
        );
    }

    /// A comfortably positive-definite joint precision must yield a finite
    /// covariance (the ordinary success path), so the singular-case tests above
    /// are pinning the degenerate branch and not a blanket refusal.
    #[test]
    fn well_conditioned_covariance_is_computed() {
        // M = H + S_lambda = diag(5, 11, 4): strictly PD, invertible.
        let s = array![[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]];
        let unpenalized = array![[4.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 3.0]];
        let beta = array![0.5, -0.5, 0.25];
        let spec = ParameterBlockSpec {
            penalties: vec![PenaltyMatrix::Dense(s)],
            nullspace_dims: vec![0],
            initial_log_lambdas: array![0.0],
            initial_beta: Some(beta.clone()),
            ..spec_from_dense("identified", Array2::zeros((1, 3)))
        };
        let states = vec![ParameterBlockState {
            beta,
            eta: Array1::zeros(1),
        }];
        let result = posterior_at(
            &TrivialFamily,
            &[spec],
            &states,
            &[array![0.0]],
            &unpenalized,
            Array1::zeros(3),
            true,
        );
        match result {
            Ok(JointPosteriorAssembly {
                covariance_conditional: Some(cov),
                ..
            }) => {
                assert_eq!(cov.dim(), (3, 3));
                assert!(cov.iter().all(|v| v.is_finite()));
                // Σ = M⁻¹ = diag(1/5, 1/11, 1/4).
                assert!((cov[[0, 0]] - 0.2).abs() < 1e-9);
                assert!((cov[[2, 2]] - 0.25).abs() < 1e-9);
            }
            other => panic!("a PD joint precision must yield a finite covariance; got {other:?}"),
        }
    }

    /// #3164: an unpenalized direction the likelihood carries no information
    /// along is an improper posterior, recorded as arming evidence; the same
    /// direction with information, a zero-information direction the penalty
    /// reaches, and a full-rank penalty are not.
    #[test]
    fn improper_penalty_null_posterior_reads_information_on_the_penalty_null_space_3164() {
        let null_penalty = array![[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]];
        let saturated = array![[4.0, 0.2, 0.0], [0.2, 9.0, 0.0], [0.0, 0.0, 0.0]];
        match improper_penalty_null_posterior(&null_penalty, &(&null_penalty + &saturated))
            .expect("diagnosis")
        {
            Some(gam_problem::jeffreys_arming::JeffreysArmingEvidence::ImproperPenaltyNullPosterior {
                unreached_dim,
                information_min,
                information_floor,
            }) => {
                assert_eq!(unreached_dim, 1);
                assert!(information_min <= information_floor);
            }
            other => panic!("zero information on ker(S_λ) is an improper posterior; got {other:?}"),
        }

        let informed = array![[4.0, 0.2, 0.0], [0.2, 9.0, 0.0], [0.0, 0.0, 3.0]];
        assert!(
            improper_penalty_null_posterior(&null_penalty, &(&null_penalty + &informed))
                .expect("diagnosis")
                .is_none(),
            "likelihood information on ker(S_λ) makes the posterior proper there"
        );

        let full_penalty = array![[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(
            improper_penalty_null_posterior(&full_penalty, &(&full_penalty + &saturated))
                .expect("diagnosis")
                .is_none(),
            "a direction the penalty reaches is closed by the penalty"
        );
    }

    /// The null space of `S_λ` is read off `S_λ`. Read off `(H + S_λ) − H`, the
    /// rounding of an `H` this large passes for curvature along it.
    #[test]
    fn a_large_likelihood_curvature_does_not_hide_the_penalty_null_space() {
        let p = 8;
        let mut differences = Array2::<f64>::zeros((p - 2, p));
        for row in 0..p - 2 {
            for (offset, weight) in [1.0, -2.0, 1.0].into_iter().enumerate() {
                differences[[row, row + offset]] = weight;
            }
        }
        // No information along the constant, which the penalty does not reach.
        let unpenalized =
            1.0e6 * (Array2::<f64>::eye(p) - Array2::<f64>::from_elem((p, p), 1.0 / p as f64));
        let spec = ParameterBlockSpec {
            penalties: vec![PenaltyMatrix::Dense(differences.t().dot(&differences))],
            nullspace_dims: vec![2],
            initial_log_lambdas: array![0.01_f64.ln()],
            initial_beta: Some(Array1::zeros(p)),
            ..spec_from_dense("second-difference", Array2::zeros((1, p)))
        };
        let posterior = posterior_at(
            &TrivialFamily,
            &[spec],
            &[ParameterBlockState { beta: Array1::zeros(p), eta: Array1::zeros(1) }],
            &[array![0.01_f64.ln()]],
            &unpenalized,
            Array1::zeros(p),
            false,
        )
        .expect("posterior assembly");
        assert!(
            matches!(
                posterior.improper_penalty_null_posterior,
                Some(gam_problem::jeffreys_arming::JeffreysArmingEvidence::ImproperPenaltyNullPosterior {
                    unreached_dim: 2,
                    ..
                })
            ),
            "got {:?}",
            posterior.improper_penalty_null_posterior
        );
    }

    #[test]
    fn covariance_disabled_returns_none_before_any_factorization() {
        let (specs, states, per_block, unpenalized) = singular_joint_fixture();
        let result = posterior_at(
            &TrivialFamily,
            &specs,
            &states,
            &per_block,
            &unpenalized,
            Array1::zeros(3),
            false,
        );
        assert!(matches!(
            result,
            Ok(JointPosteriorAssembly {
                covariance_conditional: None,
                ..
            })
        ));
    }

    #[test]
    fn inequality_reports_the_truncated_mean_and_nonzero_normal_variance() {
        let spec = ParameterBlockSpec {
            initial_beta: Some(array![0.0]),
            ..spec_from_dense("lower-bounded", Array2::zeros((1, 1)))
        };
        let states = vec![ParameterBlockState {
            beta: array![0.0],
            eta: array![0.0],
        }];
        let posterior = posterior_at(
            &LowerBoundedQuadratic,
            &[spec],
            &states,
            &[Array1::<f64>::zeros(0)],
            &array![[1.0]],
            array![1.0],
            true,
        )
        .expect("proper lower-truncated Gaussian posterior");
        let constrained = posterior
            .geometry
            .constrained_posterior
            .as_ref()
            .expect("exact inequality geometry");
        assert_eq!(constrained.mode, array![0.0]);
        assert_eq!(
            constrained
                .unconstrained_center()
                .expect("available constrained posterior centre"),
            array![-1.0]
        );
        let reported = posterior.reported_beta.expect("posterior mean");
        assert!(
            reported[0] > 0.0,
            "posterior mean must lie strictly inside the half-line, got {}",
            reported[0],
        );
        let variance = posterior
            .covariance_conditional
            .expect("requested truncated covariance")[[0, 0]];
        assert!(
            variance > 0.0 && variance < 1.0,
            "finite inequality multiplier must leave variance strictly between the active-face \
             zero and the ambient variance one, got {variance}",
        );
    }
}

#[cfg(test)]
#[path = "tests/smoothing_corrected.rs"]
mod smoothing_corrected_tests;
