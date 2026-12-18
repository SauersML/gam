use super::*;
use crate::estimate::outer_eval_capture::{
    InnerFactorCondition, InnerResidualCharge, InnerResidualSource,
    certificate_parts_capture_enabled, record_certificate_inner_factor,
    record_certificate_inner_residual, take_certificate_band_residual,
};
use std::borrow::Cow;

/// The REML/LAML criterion at an inner mode, with its gradient and Hessian over `θ = (ρ, ψ)` as
/// `mode` asks. Every family, backend and dispersion comes through here, so a value and its
/// derivatives read the same factorization, penalties and coefficients.
///
/// ```text
///   V = F(β̂) + ½log|H| − ½log|S|₊                       at a fixed dispersion
///   V = D/(2φ̂) + ½log|H| − ½log|S|₊ + ½ν log(2πφ̂)       with φ̂ = D/ν profiled, ν = n − dim null(S)
/// ```
///
/// beside the prior on `ρ`, the Firth term, the constrained Laplace term, the determinant of the
/// free coefficients ([`FreeCurvature`]) and a volume ([`VolumeAtMode`]) where a fit has them.
///
/// `H` must be the **observed** Hessian `∇²F(β̂)`, but for the exceptions that
/// [`InnerSolution::hessian_op`] names. The Laplace approximation expands `F` at its mode, and with
/// the expected information in its place the criterion is a PQL-type surrogate. The inner
/// solver may iterate with either, since both reach the same mode. For a canonical link the two are
/// equal; otherwise the working weight carries `−(y−μ)·(h''V − h'²V')/(φV²)`, and so do its
/// derivatives.
pub(crate) fn reml_laml_evaluate(
    solution: &InnerSolution<'_>,
    rho: &[f64],
    mode: EvalMode,
    prior_cost_gradient: Option<(f64, Array1<f64>, Option<Array2<f64>>)>,
) -> Result<RemlLamlResult, RemlLamlError> {
    // The whole `ρ` is refused here by its smallest bad coordinate, before any work.
    let lambdas = gam_problem::checked_exp_log_strengths(rho.iter().copied())
        .map_err(|error| format!("REML/LAML rho: {error}"))?;
    // On an active face the mode moves only inside it.
    if let Some(result) =
        try_tangent_projected_evaluate(solution, rho, mode, prior_cost_gradient.clone())?
    {
        return Ok(result);
    }
    let curvature_scale = solution.rho_curvature_scale;
    if !(curvature_scale.is_finite() && curvature_scale > 0.0) {
        return Err(RemlError::NonFiniteValue {
            reason: format!(
                "rho_curvature_scale must be positive and finite, got {curvature_scale} (#200)"
            ),
        }
        .into());
    }
    let curvature_lambdas: Vec<f64> =
        lambdas.iter().map(|&lambda| rho_curvature_lambda(solution, lambda)).collect();
    let mode_kernel = solution.mode_response_operator();
    let profiled = solution.profiled_scale()?;
    let (incl_logdet_h, incl_logdet_s) = solution.priced_determinants();

    let logdet_h = if incl_logdet_h { priced_logdet_h(solution) } else { 0.0 };
    let logdet_s = if incl_logdet_s { solution.penalty_logdet.value } else { 0.0 };
    // The two determinants move together at a rank-deficient optimum, so they are subtracted before
    // anything else is added.
    let determinants = 0.5 * (logdet_h - logdet_s);
    // `½β̂ᵀSβ̂` comes from the inner solve's stable basis: the sum over the penalties cancels at a
    // large `λ`.
    let mut cost = match &profiled {
        // `−½Σlog wᵢ` belongs to the density of a weighted observation. Without it the value, though
        // not its minimum, would move when all weights are rescaled (#877).
        Some(profile) => {
            profile.deviance / (2.0 * profile.scale)
                + determinants
                + 0.5 * profile.residual_dof * (2.0 * std::f64::consts::PI * profile.scale).ln()
                - solution.gaussian_weight_log_sum_half
        }
        None => {
            let firth = solution.firth.as_ref().filter(|_| incl_logdet_h);
            determinants - solution.log_likelihood
                + 0.5 * solution.penalty_quadratic
                + firth.map_or(0.0, ExactJeffreysTerm::cost)
        }
    };
    if let Some((prior, _, _)) = &prior_cost_gradient {
        cost += prior;
    }
    let volume = solution.deriv_provider.volume().filter(|_| incl_logdet_h);
    cost += volume.map_or(0.0, VolumeAtMode::value);

    let inner_mode_fold = grade_inner_mode(solution, mode_kernel, &curvature_lambdas)?;
    let residual = reduced_kkt_residual(solution)?.filter(|_| profiled.is_none());
    let residual_shift = match residual.as_deref() {
        Some(residual) => Some(inner_residual_shift(solution, mode_kernel, residual)?),
        None => None,
    };
    let kkt = residual_shift.as_ref().map_or(0.0, |(shift, _)| *shift);
    cost += kkt;
    let ift_residual_energy = residual_shift.as_ref().map(|(shift, _)| -shift);
    // A step solved against a residual that was first reduced to the kernel's range does not refine
    // the whole mode.
    let inner_polish_step = residual_shift
        .map(|(_, step)| step)
        .filter(|_| solution.penalty_subspace_trace.is_none());
    record_certificate_inputs(solution, mode_kernel, ift_residual_energy, profiled.as_ref());

    let cone_term = solution.cone_normalizer.as_deref().filter(|_| incl_logdet_h);
    if let Some(term) = cone_term {
        cost += term.laplace.share();
    }
    let (logdet_h_part, logdet_s_part) = (0.5 * logdet_h, -0.5 * logdet_s);
    let criterion_components = RemlCriterionComponents {
        fixed_beta: cost - logdet_h_part - logdet_s_part - kkt,
        logdet_h: logdet_h_part,
        logdet_s: logdet_s_part,
        kkt,
    };
    if !cost.is_finite() {
        return Err(RemlError::NonFiniteValue {
            reason: format!(
                "REML/LAML cost is non-finite ({cost}); check inner solver convergence"
            ),
        }
        .into());
    }
    let mut result = RemlLamlResult {
        cost,
        criterion_components,
        ift_residual_energy,
        inner_polish_step,
        gradient: None,
        hessian: None,
        hessian_absence: Some(OuterHessianAbsence::NotRequested),
        ext_mode_response_cols: None,
        inner_mode_fold,
    };
    if mode == EvalMode::ValueOnly {
        return Ok(result);
    }

    let with_hessian = mode == EvalMode::ValueGradientHessian;
    let first = OuterFirstOrder::new(solution, &lambdas, &curvature_lambdas, profiled.as_ref())?;
    let k = lambdas.len();
    let total = first.scores.len();
    let logdet_rates = first.logdet_rates();
    let mut gradient = Array1::from_shape_fn(total, |idx| {
        let rates = &logdet_rates[idx];
        first.data_fit_rate(idx) + 0.5 * rates.curvature - 0.5 * rates.penalty
    });
    let firth_laplace = solution
        .firth
        .as_ref()
        .filter(|_| incl_logdet_h)
        .and_then(|term| term.laplace.as_deref())
        .map(|laplace| {
            let modes: Vec<&Array1<f64>> = first.mode_responses.iter().collect();
            laplace.derivatives(&solution.penalty_coords, &lambdas, &modes, with_hessian)
        })
        .transpose()?;
    if let Some(terms) = &firth_laplace {
        gradient += &terms.gradient;
    }
    let volume = volume.map(|volume| (volume, volume.derivatives(&first.mode_responses)));
    if let Some((_, (rates, _))) = &volume {
        gradient += rates;
    }
    // The derivative of the inner residual's shift. Its scores and drifts are those of the terms
    // above: another `H` here would part the gradient from the value wherever the residual is not
    // zero.
    let kkt_theta_corrections = match residual.as_deref() {
        Some(residual) => {
            let log_strengths: Vec<bool> = (0..total).map(|idx| idx < k).collect();
            Some(compute_kkt_residual_theta_corrections(
                mode_kernel,
                &first.face_scores(),
                |idx, v| first.drift(idx).apply(v),
                residual,
                with_hessian,
                &log_strengths,
            )?)
        }
        None => None,
    };
    if let Some(corrections) = &kkt_theta_corrections {
        gradient += &corrections.gradient;
    }
    let remainder_rates = [
        firth_laplace.as_ref().map(|terms| &terms.gradient),
        volume.as_ref().map(|(_, (rates, _))| rates),
    ]
    .into_iter()
    .flatten()
    .cloned()
    .reduce(|sum, rates| sum + rates);
    first.record_rho_parts(
        &logdet_rates,
        &gradient,
        remainder_rates.as_ref(),
    );
    if let Some((_, prior, _)) = &prior_cost_gradient {
        let mut rho_block = gradient.slice_mut(ndarray::s![..k]);
        rho_block += prior;
    }
    let cone = cone_term.map(|term| ConeDerivatives::new(&first, term)).transpose()?;
    if let Some(cone) = &cone {
        gradient += &cone.gradient;
    }
    if let Some((idx, value)) = gradient.iter().enumerate().find(|(_, value)| !value.is_finite()) {
        return Err(RemlError::NonFiniteValue {
            reason: format!("REML/LAML gradient contains non-finite entry at index {idx}: {value}"),
        }
        .into());
    }
    result.ext_mode_response_cols = first.ext_mode_response_columns();

    if let Some(violation) = envelope_violation(&gradient, cost) {
        if profiled.is_none() && solution.kkt_residual.is_none() {
            return Err(RemlError::ContractViolation {
                reason: format!(
                    "REML/LAML fixed-dispersion derivative contract violated: {violation}, and the \
                     mode came without the projected KKT residual a converged inner solve hands \
                     over (BlockwiseInnerResult::kkt_residual)"
                ),
            }
            .into());
        }
        // The Hessian would be built on the same mode, so neither goes out.
        log::debug!("[reml_laml envelope-gradient consistency] {violation}");
        result.hessian_absence = Some(OuterHessianAbsence::EnvelopeSuppressed);
        return Ok(result);
    }
    result.gradient = Some(gradient);
    if !with_hessian {
        return Ok(result);
    }

    let started = std::time::Instant::now();
    let remainder = [
        firth_laplace.as_ref().and_then(|terms| Some((terms.pairs.as_ref()?, &terms.beta_slope))),
        volume.as_ref().map(|(volume, (_, pairs))| (pairs, volume.slope())),
    ]
    .into_iter()
    .flatten()
    .map(|(pairs, slope)| (pairs.clone(), slope.clone()))
    .reduce(|(pairs, slope), (other_pairs, other_slope)| (pairs + other_pairs, slope + other_slope));
    let remainder = remainder.as_ref().map(|(pairs, slope)| (pairs, slope));
    let mut hessian = compute_outer_hessian(&first, remainder)?;
    let addends = [
        kkt_theta_corrections.and_then(|corrections| corrections.hessian),
        prior_cost_gradient.and_then(|(_, _, hessian)| hessian),
        cone.map(|cone| cone.hessian()).transpose()?,
    ];
    for addend in addends.into_iter().flatten() {
        let width = addend.nrows();
        let mut block = hessian.slice_mut(ndarray::s![..width, ..width]);
        block += &addend;
    }
    log::debug!(
        "[OUTER hessian-elapsed] n={} p={} k={total} elapsed={:.3}s",
        solution.n_observations,
        mode_kernel.dim(),
        started.elapsed().as_secs_f64(),
    );
    result.hessian = Some(hessian);
    result.hessian_absence = None;
    Ok(result)
}

/// `log|H|` as the criterion prices it.
///
/// `hessian_logdet_correction` undoes a uniform rescaling of `H` and belongs to the solution. The
/// correction of a pseudo-determinant belongs to the kernel that differentiates it and is read from
/// there, so nothing can drop the kernel and keep its value (#2765).
fn priced_logdet_h(solution: &InnerSolution<'_>) -> f64 {
    let kernel = solution.penalty_subspace_trace.as_ref();
    solution.hessian_op.logdet()
        + solution.hessian_logdet_correction
        + kernel.map_or(0.0, |kernel| kernel.logdet_correction)
        - solution.free_curvature.as_ref().map_or(0.0, |free| free.logdet())
}

/// Refuse a mode that is at a fold, before anything is built on it (gam#2765, gam#979).
///
/// The normalizer is the Gaussian integral of the quadratic model at the mode. Where the softest
/// curvature is within its rounding band, or the mode moves along a direction whose curvature is
/// unresolved, that integral approximates nothing, however well the mode is solved. The record of
/// a valid mode also holds the third derivative along the softest direction, which places the saddle
/// bounding its basin (gam#3173).
fn grade_inner_mode(
    solution: &InnerSolution<'_>,
    mode_kernel: &dyn HessianFactorization,
    curvature_lambdas: &[f64],
) -> Result<Option<InnerModeFold>, RemlLamlError> {
    let refuse = |fold: InnerModeFold| {
        log::debug!("[inner-mode fold] refusing this trial point: {fold}");
        Err(RemlLamlError::InnerModeFold(fold))
    };
    let mut grade = None;
    if let Some(span) = mode_kernel.inverted_span() {
        let third_along = |direction: &Array1<f64>| {
            inner_mode_third_derivative(solution.deriv_provider.as_ref(), direction)
        };
        let fold = grade_inner_mode_fold(&span, solution.rho_curvature_scale, Some(&third_along))
            .map_err(|reason| RemlError::ContractViolation {
                reason: format!("inner-mode fold verdict (gam#2765): {reason}"),
            })?;
        if !fold.is_valid() {
            return refuse(fold);
        }
        log::debug!("[inner-mode fold] {fold}");
        grade = Some(fold);
    }
    if let Some(unresolved) = mode_kernel.unresolved_tangent() {
        let energies =
            PenaltyEnergies::new(curvature_lambdas, &solution.penalty_coords, &solution.beta)?;
        let mut pulls = energies.scores;
        pulls.extend(solution.ext_coords.iter().map(|coord| coord.g.clone()));
        if let Some(face) = FaceMotion::new(solution)? {
            for (ext, pull) in pulls[curvature_lambdas.len()..].iter_mut().enumerate() {
                face.shift_score(ext, pull);
            }
        }
        if let Some(fold) =
            pulls.iter().find_map(|pull| unresolved.exposed_by(pull, &mode_kernel.solve(pull)))
        {
            return refuse(fold);
        }
    }
    Ok(grade)
}

/// The inner residual `r = ∇F(β̂)` the solve stopped at, reduced to the range of the kernel where
/// the criterion prices a projected determinant. `None` for a mode presented as exact.
fn reduced_kkt_residual<'a>(
    solution: &'a InnerSolution<'_>,
) -> Result<Option<Cow<'a, Array1<f64>>>, RemlError> {
    let Some(residual) = solution.kkt_residual.as_ref() else {
        return Ok(None);
    };
    let dim = solution.hessian_op.dim();
    if residual.as_array().len() != dim {
        return Err(RemlError::DimensionMismatch {
            reason: format!(
                "projected KKT residual length mismatch: got {}, expected {dim}",
                residual.as_array().len()
            ),
        });
    }
    let Some(kernel) = solution.penalty_subspace_trace.as_deref() else {
        return Ok(Some(Cow::Borrowed(residual.as_array())));
    };
    let reduced = residual
        .projected_into_reduced_range(kernel)
        .map_err(|reason| RemlError::ContractViolation { reason })?;
    Ok(Some(Cow::Owned(reduced.as_array().clone())))
}

/// What the criterion changes by from the returned `β̂` to the exact mode `β* = β̂ − w`, and the
/// step `w = K r`:
///
/// ```text
///   V(β*) − V(β̂) = −½rᵀw − ½tr(G·D_βH[w])
/// ```
///
/// and `−aᵀw` where a volume adds a term of slope `a` ([`VolumeAtMode`]).
///
/// `K` inverts the system the inner solve iterated, which need not be the operator the determinant
/// is priced on: with the latter the step missed the true displacement by a factor of ten on a
/// Jeffreys-armed fit (#2695). The trace is the log-determinant's motion with `β` (gam#1395), zero
/// for a Gaussian fit; the provider's first-order drift of `w` is `−D_βH[w]`.
fn inner_residual_shift(
    solution: &InnerSolution<'_>,
    mode_kernel: &dyn HessianFactorization,
    residual: &Array1<f64>,
) -> Result<(f64, Array1<f64>), RemlError> {
    let step = mode_kernel.solve(residual);
    let drift = solution
        .deriv_provider
        .first_along(&step)
        .map_err(|reason| RemlError::ContractViolation {
            reason: format!("log-determinant response to the inner residual failed: {reason}"),
        })?;
    let logdet_motion = drift.map_or(0.0, |drift| criterion_logdet_trace(solution, &drift));
    let volume_motion =
        solution.deriv_provider.volume().map_or(0.0, |volume| volume.slope().dot(&step));
    let shift = 0.5 * (logdet_motion - residual.dot(&step)) - volume_motion;
    log::debug!("[inner residual] criterion shift {shift:.3e}");
    Ok((shift, step))
}

/// Hand an armed certificate the two errors the value carries (#2954): that of the factor
/// `log|H|` is read from, and the energy `½rᵀH⁻¹r` of a mode that stopped at a residual.
///
/// `energy` is the shift the value already holds. Without one, the residual handed over for the
/// certificate alone is priced the same way and not added to the value. A profiled criterion reads
/// the penalized deviance through `½ν log D`, which turns an excess in `D` into `D'/φ̂` times as much.
/// The rounding of a deviance that was read off the factor is such an excess, of either sign.
fn record_certificate_inputs(
    solution: &InnerSolution<'_>,
    mode_kernel: &dyn HessianFactorization,
    energy: Option<f64>,
    profiled: Option<&ProfiledGaussianScale>,
) {
    if !certificate_parts_capture_enabled() {
        return;
    }
    let kernel = solution.penalty_subspace_trace.as_deref();
    let operator_error = solution.hessian_op.logdet_forward_error();
    let forward_error = match kernel {
        Some(kernel) => kernel.determinant_forward_error(operator_error),
        None => operator_error,
    };
    let forward_error = match &solution.free_curvature {
        Some(free) => forward_error.zip(free.forward_error()).map(|(whole, free)| whole + free),
        None => forward_error,
    };
    if let Some(logdet_forward_error) = forward_error {
        record_certificate_inner_factor(InnerFactorCondition {
            logdet_forward_error,
            penalty_forward_error: solution.penalty_logdet.value_error,
        });
    }
    let handed = take_certificate_band_residual();
    let source =
        handed.as_ref().map_or(InnerResidualSource::InnerGradient, |(_, source)| *source);
    let in_the_value =
        |half_excess: f64| profiled.map_or(half_excess, |profile| profile.data_fit_rate(half_excess));
    let energy = energy.or_else(|| {
        let (residual, _) = handed?;
        if residual.as_array().len() != mode_kernel.dim() {
            return None;
        }
        let reduced = match kernel {
            Some(kernel) => residual.projected_into_reduced_range(kernel).ok()?,
            None => residual,
        };
        let half_energy = 0.5 * reduced.as_array().dot(&mode_kernel.solve(reduced.as_array()));
        Some(in_the_value(half_energy))
    });
    let rounding = in_the_value(0.5 * solution.hessian_op.deviance_rounding());
    if let Some(energy) =
        energy.map(|energy| energy.abs() + rounding).filter(|energy| energy.is_finite())
    {
        record_certificate_inner_residual(InnerResidualCharge { energy, source });
    }
}

/// Why the finished gradient cannot be the criterion's slope: a step of `√ε` along its largest entry
/// would change the cost by more than four times its size. A healthy gradient near an optimum has a
/// ratio near one.
fn envelope_violation(gradient: &Array1<f64>, cost: f64) -> Option<String> {
    let (idx, largest) = gradient
        .iter()
        .map(|value| value.abs())
        .enumerate()
        .reduce(|left, right| if left.1 >= right.1 { left } else { right })?;
    let predicted = largest * f64::EPSILON.sqrt();
    (predicted > 4.0 * cost.abs().max(1.0)).then(|| {
        format!(
            "envelope gradient is inconsistent: |g| = {largest:.3e} at coordinate {idx} predicts a \
             cost change of {predicted:.3e} over a √ε step, against a cost of {cost:.3e}"
        )
    })
}
