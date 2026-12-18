//! The mint's Newton polish (#2954): which verdicts it polishes, the damped step
//! on the free coordinates, the settling step where the decrease left is
//! resolvable but a step's is not, when it tries a limit face first (#3012), and
//! the coordinate a stopped polish rails at a limit-model bound.

use super::capability::OuterThetaLayout;
use super::decrement_bands::OuterDecrementDecision;
use super::run::{
    CertificationFidelity, OuterConfig, StationarityBound, StationarityBoundSource,
    certify_outer_optimality_at_terminal_fidelity, outer_nonconvergence_error,
};
use super::{OuterEvalOrder, OuterObjective, OuterResult, native_coordinate};
use crate::estimate::EstimationError;
use crate::model_types::{NewtonPolishRecord, OuterCriterionCertificate, RailFaceKind};
use ndarray::{Array1, Array2};

/// What the mint's Newton polish reads from the certificate that decided to
/// take it (#2954).
pub(super) struct MintPolish<'a> {
    pub(super) allow_certify_reseed: bool,
    pub(super) fidelity: CertificationFidelity,
    /// The polish this walk has taken so far, `None` on the first verdict.
    pub(super) polish: Option<PolishWalk>,
    pub(super) decision: &'a OuterDecrementDecision,
    pub(super) evidence: &'a opt::DecrementEvidence,
    /// The criterion at the judged point.
    pub(super) cost: f64,
    pub(super) analytic_hessian: &'a Option<Array2<f64>>,
    pub(super) projected_gradient: &'a Array1<f64>,
    pub(super) projected_grad_norm: f64,
    pub(super) bounds: &'a (Array1<f64>, Array1<f64>),
    pub(super) layout: OuterThetaLayout,
    pub(super) stationarity_bound: f64,
    pub(super) bound_source: StationarityBoundSource,
}

/// Take the Newton steps a refused point still has in it, and return the certificate at the point
/// they reach (#2954).
///
/// A search stops on a band of the gradient. The decrement is stricter and may resolve a decrease
/// that is left. The Hessian is at hand, so a step is taken on the free coordinates within the
/// model's box, and the point it reaches is judged by the same rule, in recursion. A step is kept
/// only where it lowers the criterion by more than `band_f`, and is damped where the full one does
/// not (`damped_newton_step`). Where the decrease left, `λ̂²`, is resolvable but the full step's
/// `½λ̂²` is not, it is a settling step, whose point must certify. The walk ends because the
/// criterion is bounded below, not because the decrement shrinks: a kept step is progress even
/// where `λ̂²` grew after it.
///
/// The optimum may also lie on the box. Along a tail `V ≈ V∞ + a·e^{−ρ}` every Newton step moves ρ
/// by one and `λ̂²` falls by `e^{−1}` only. So where the decrement falls slower than quadratically,
/// the limit faces the step heads to are tried first (#3012). A coordinate is railed where that
/// lowers the criterion by more than `band_f`; the recursion then judges it by the sign of its
/// slope at the bound and releases it if it can still descend (`outer_decrement_verdict`).
///
/// Called where a decrease is resolvable ([`resolvable_decrease_evidence`]). An error is a refusal
/// by name. `None` says that the criterion contradicts the decrement, and the first-order rules
/// decide.
pub(super) fn polish_the_mint(
    obj: &mut dyn OuterObjective,
    config: &OuterConfig,
    context: &str,
    result: &mut OuterResult,
    inputs: MintPolish<'_>,
) -> Result<Option<OuterCriterionCertificate>, EstimationError> {
    let MintPolish {
        allow_certify_reseed,
        fidelity,
        polish,
        decision,
        evidence,
        cost,
        analytic_hessian,
        projected_gradient,
        projected_grad_norm,
        bounds,
        layout,
        stationarity_bound,
        bound_source,
    } = inputs;
    let mut record = match polish {
        Some(walk) => walk.record,
        None => crate::model_types::NewtonPolishRecord {
            lambda_sq_before: evidence.lambda_sq,
            lambda_sq_after: evidence.lambda_sq,
            decreases: Vec::new(),
            settled: false,
            rails: Vec::new(),
            entry: result.rho.to_vec(),
        },
    };
    // A rail changes the face, so the rate is measured from the first verdict on
    // the new face.
    let face_start = record.rails.last().map_or(0, |rail| rail.steps_before);
    // The decrement before the last Newton step on this face. If it grew after that step, the step
    // has still lowered the criterion, and the walk goes on (#3012).
    let previous_lambda_sq =
        (record.decreases.len() > face_start).then_some(record.lambda_sq_after);
    // Newton's quadratic rate `λ₊ ≤ 2λ²`, which holds for `λ ≤ ¼` where `|V'''| ≤ 2·V''^{3/2}`
    // (Boyd & Vandenberghe, *Convex Optimization*, §9.6.3), measured on the step just taken. On a
    // tail `V∞ + a·e^{−ρ}` that ratio is `V''^{−1/2}`, large where the tail is flat, and the rate
    // is linear.
    let quadratic = previous_lambda_sq
        .is_none_or(|previous| evidence.lambda_sq.sqrt() <= 2.0 * previous);
    let settled = record.settled;
    record.lambda_sq_after = evidence.lambda_sq;
    record.settled = false;
    let newton_step = analytic_hessian
        .as_ref()
        .and_then(|hessian| free_newton_step(hessian, &projected_gradient, &decision.face));
    let mut trial_ran = false;
    // Whether no step along Newton's direction lowered the criterion by more than `band_f` (#3012).
    let mut backtrack_unresolved = false;
    let mut stopped = if settled {
        format!(
            "the settling step's point does not certify (λ̂² {:.3e} there, {:.3e} before it)",
            evidence.lambda_sq,
            previous_lambda_sq.unwrap_or(f64::NAN),
        )
    } else if !quadratic {
        format!(
            "the Newton decrement contracted slower than Newton's quadratic rate λ₊ ≤ 2λ² \
             (λ̂² {:.3e} after the last step, {:.3e} before it)",
            evidence.lambda_sq,
            previous_lambda_sq.unwrap_or(f64::NAN),
        )
    } else if let Some(step) = newton_step.as_ref() {
        trial_ran = true;
        match damped_newton_step(obj, config, &result.rho, step, bounds, cost, evidence) {
            Ok(taken) => {
                return take_polish_step(
                    obj,
                    config,
                    context,
                    result,
                    allow_certify_reseed,
                    fidelity,
                    record,
                    taken,
                    cost,
                    evidence,
                )
                .map(Some);
            }
            Err(reason) => {
                backtrack_unresolved = true;
                reason
            }
        }
    } else {
        "the free Hessian is not positive definite".to_string()
    };
    let mut refusal_source = bound_source;
    let plan = newton_step.as_ref().map_or(RailPlan::None, |step| {
        polish_rail_plan(
            &result.rho,
            &projected_gradient,
            step,
            &bounds,
            &decision.face,
            &record.rails,
            layout,
            config,
        )
    });
    match plan {
        RailPlan::Faces(faces) => {
            for (face, path) in faces {
                let mut railed = path.unwrap_or_else(|| result.rho.clone());
                for &(k, bound) in &face {
                    railed[k] = bound;
                }
                trial_ran = true;
                let natives = face
                    .iter()
                    .map(|&(k, _)| native_coordinate(config.native_coordinate_order.as_deref(), k))
                    .collect::<Vec<_>>();
                match judged_cost(obj, &railed) {
                    Ok((rail_cost, judged))
                        if rail_cost.is_finite() && cost - rail_cost > evidence.band_f =>
                    {
                        log::debug!(
                            "[CERTIFICATE] {context}: Newton-decrement polish rails coordinate(s) \
                             {natives:?} at their limit-model bounds ({stopped}); the criterion \
                             there is {rail_cost:.9e} against {cost:.9e}, and the railed point is \
                             judged instead (#2954)",
                        );
                        for &(k, bound) in &face {
                            record.rails.push(crate::model_types::NewtonPolishRail {
                                index: k,
                                from: result.rho[k],
                                to: bound,
                                decrease: cost - rail_cost,
                                steps_before: record.decreases.len(),
                                face: RailFaceKind::LimitModel,
                            });
                        }
                        result.rho = railed;
                        result.final_value = rail_cost;
                        return certify_outer_optimality_at_terminal_fidelity(
                            obj,
                            config,
                            context,
                            result,
                            allow_certify_reseed,
                            fidelity,
                            Some(PolishWalk { record, judged }),
                        )
                        .map(Some);
                    }
                    Ok((rail_cost, _)) => {
                        stopped = format!(
                            "{stopped}; railing coordinate(s) {natives:?} at their bounds changes \
                             the criterion by {:.3e}",
                            rail_cost - cost,
                        );
                    }
                    Err(error) => {
                        stopped = format!(
                            "{stopped}; railing coordinate(s) {natives:?} at their bounds failed \
                             to evaluate ({error})"
                        );
                    }
                }
            }
        }
        RailPlan::Representability { index, bound } => {
            // A bound certifies only where it is the limit of the term. A literal one says where
            // the arithmetic ends (#2627).
            let native = native_coordinate(config.native_coordinate_order.as_deref(), index);
            refusal_source = StationarityBoundSource::RepresentabilityFace;
            stopped = format!(
                "{stopped}; coordinate {native} heads to its bound {bound:.6e}, a \
                 representability face rather than the term's derived limit model, so it \
                 is not railed"
            );
        }
        RailPlan::None => {}
    }
    // Where no limit face is lower, a linear rate does not end the polish (#3012): an exact fit of
    // `y ~ s(x)` certified after one more step. Each step has to lower the criterion by more than
    // `band_f`, or settle, so the walk ends. Along a tail `λ̂²` is the whole decrease left, and the
    // walk certifies once that is below the band. No step enters a face that only keeps numbers
    // representable.
    if !quadratic
        && !settled
        && let Some(step) = newton_step.as_ref()
    {
        trial_ran = true;
        match damped_newton_step(obj, config, &result.rho, step, bounds, cost, evidence) {
            Ok(taken) => {
                log::debug!(
                    "[CERTIFICATE] {context}: Newton-decrement polish continues past a \
                     sub-quadratic rate ({stopped}): λ̂² went from {:.3e} to {:.3e} on this \
                     face (#3012)",
                    previous_lambda_sq.unwrap_or(f64::NAN),
                    evidence.lambda_sq,
                );
                return take_polish_step(
                    obj,
                    config,
                    context,
                    result,
                    allow_certify_reseed,
                    fidelity,
                    record,
                    taken,
                    cost,
                    evidence,
                )
                .map(Some);
            }
            Err(reason) => {
                backtrack_unresolved = true;
                stopped = format!("{stopped}; continuing past it, {reason}");
            }
        }
    }
    if trial_ran {
        // The trial moved the evaluator off the judged point. Re-own it, so
        // the checkpoint this refusal carries is the point it judged.
        obj.eval_with_order(&result.rho, OuterEvalOrder::ValueGradientHessian)
            .map_err(|err| {
                EstimationError::RemlOptimizationFailed(format!(
                    "{context}: failed to re-own the judged point after a stopped Newton \
                     polish: {err}"
                ))
            })?;
    }
    result.final_hessian = analytic_hessian.clone();
    if backtrack_unresolved && refusal_source != StationarityBoundSource::RepresentabilityFace {
        // The decrement promised a decrease that the criterion does not have along Newton's
        // direction, so it says nothing about this point, and the caller's first-order rules
        // decide (#3228). In one fit it promised 0.499, and the full step raised the criterion by
        // 0.731. A point that is not stationary is still refused there, by its gradient.
        log::debug!(
            "[CERTIFICATE] {context}: the Newton decrement is not evidence here \
             (λ̂²={:.3e} > tolerance={:.3e}, band_f={:.3e}, {} step(s) on this face, \
             ΔV {:?}): {stopped}. Deferring to the first-order ladder (#3228).",
            evidence.lambda_sq,
            evidence.tolerance,
            evidence.band_f,
            record.decreases.len() - face_start,
            record.decreases,
        );
        return Ok(None);
    }
    Err(outer_nonconvergence_error(
        context,
        &format!(
            "Newton-decrement above tolerance after polish: λ̂²={:.3e} > tolerance={:.3e} \
             (rounding band_f={:.3e}) after {} Newton step(s) on the current face (ΔV per \
             step {:?}; {} rail(s) {:?}; λ̂² {:.3e} before, {:.3e} now): {stopped}",
            evidence.lambda_sq,
            evidence.tolerance,
            evidence.band_f,
            record.decreases.len() - face_start,
            record.decreases,
            record.rails.len(),
            record
                .rails
                .iter()
                .map(|rail| rail.index)
                .collect::<Vec<_>>(),
            record.lambda_sq_before,
            evidence.lambda_sq,
        ),
        result,
        Some(projected_grad_norm),
        StationarityBound::from_ladder(stationarity_bound, refusal_source),
    ))
}

/// The Newton steps a certified point still has in it, and the certificate at the point they
/// reach.
///
/// A certificate leaves a decrease of up to `τ_stat = 1/(2n)` to the minimum. Two searches of
/// one problem may stop anywhere inside that, so a row of weight `k` and `k` copies of it, or
/// two starts, published fits that differed in the fourth digit. In Newton's quadratic region
/// a step or two removes the difference. So the mint takes full Newton steps while `λ̂²` is
/// above the criterion's own rounding `band_f` and falls at the quadratic rate. On an
/// exponential tail it does not: one step of one e-fold shows that, and it is the last. The
/// point is certified already: where a step raises the criterion, enters a rail margin or does
/// not certify, the point stays (`None`), and `probes_ran` says that the evaluator has left it.
pub(super) fn settle_the_mint(
    obj: &mut dyn OuterObjective,
    config: &OuterConfig,
    context: &str,
    result: &mut OuterResult,
    inputs: MintPolish<'_>,
    probes_ran: &mut bool,
) -> Result<Option<OuterCriterionCertificate>, EstimationError> {
    let MintPolish { polish, decision, evidence, cost, bounds: (lower, upper), .. } = inputs;
    let mut record = polish.map_or_else(
        || NewtonPolishRecord {
            lambda_sq_before: evidence.lambda_sq,
            lambda_sq_after: f64::INFINITY,
            decreases: Vec::new(),
            settled: false,
            rails: Vec::new(),
            entry: result.rho.to_vec(),
        },
        |walk| walk.record,
    );
    // The rate `polish_the_mint` measures.
    if !(evidence.lambda_sq.sqrt() <= 2.0 * record.lambda_sq_after) {
        return Ok(None);
    }
    record.lambda_sq_after = evidence.lambda_sq;
    let Some(step) = inputs
        .analytic_hessian
        .as_ref()
        .and_then(|hessian| free_newton_step(hessian, inputs.projected_gradient, &decision.face))
    else {
        return Ok(None);
    };
    let point = &result.rho + &step;
    let inside = (0..point.len()).all(|k| {
        let margin = super::bridges::coordinate_rail_margin(lower[k], upper[k]);
        step[k] == 0.0 || (point[k] > lower[k] + margin && point[k] < upper[k] - margin)
    });
    if !inside {
        return Ok(None);
    }
    *probes_ran = true;
    // Each point is judged from the reset state, not from the inner mode of the one before: the
    // value published there is the one a fit resumed at that point evaluates again.
    let from_reset = super::run::terminal_state_is_reset(obj, config);
    if from_reset {
        obj.reset();
    }
    if let Ok((trial_cost, judged)) = judged_cost(obj, &point)
        && trial_cost - cost <= evidence.band_f
    {
        let taken = DampedNewtonStep { point, cost: trial_cost, judged, t: 1.0, settling: true };
        let mut settled = result.clone();
        match take_polish_step(
            obj,
            config,
            context,
            &mut settled,
            false,
            inputs.fidelity,
            record,
            taken,
            cost,
            evidence,
        ) {
            Ok(certificate) => {
                *result = settled;
                return Ok(Some(certificate));
            }
            Err(error) if error.is_fatal_outer_evaluation() => return Err(error),
            Err(error) => log::debug!(
                "[CERTIFICATE] {context}: the certified point stays, because the Newton step \
                 from it does not certify: {error}"
            ),
        }
    }
    if from_reset {
        obj.reset();
    }
    Ok(None)
}

/// The evidence of a verdict with a decrease still to gain (#2954): a decrement above the
/// tolerance, or an undecided one whose `λ̂²` exceeds its own rounding by more than the tolerance.
/// The second certifies nothing, but more than the tolerance is left either way, and that is never
/// below `band_f`.
pub(super) fn resolvable_decrease_evidence(
    verdict: &opt::DecrementVerdict,
) -> Option<&opt::DecrementEvidence> {
    match verdict {
        opt::DecrementVerdict::DecrementAboveTolerance(evidence) => Some(evidence),
        opt::DecrementVerdict::DecrementUnresolved(evidence)
            if evidence.lambda_sq - evidence.band_lambda_sq > evidence.tolerance =>
        {
            Some(evidence)
        }
        _ => None,
    }
}

/// An accepted step: the point `t·p` it reached, the criterion and its evidence there, and whether
/// it was a settling step.
struct DampedNewtonStep {
    point: Array1<f64>,
    cost: f64,
    judged: JudgedEvidence,
    t: f64,
    settling: bool,
}

/// The first step `t·p`, with `t` halved from one, that lowers the criterion by more than `band_f`
/// (#3012).
///
/// The verdict refuses on the decrease left, `λ̂²`, and the full step promises `½λ̂²`. Where
/// `½λ̂² ≤ band_f` no step can show that it gains anything. The full step is then taken as a
/// settling step if it does not raise the criterion by more than `band_f`, and `polish_the_mint`
/// refuses its point unless it certifies.
///
/// Outside the quadratic region the full step can raise the criterion. The model promises
/// `t·(1 − t/2)·λ̂²` for a shorter one, and the halving ends where that reaches `band_f`. Each
/// trial is evaluated at the certificate's order ([`judged_cost`]). One that fails, or that would
/// enter a face which only keeps numbers representable (#2627), is too long and is halved as well.
fn damped_newton_step(
    obj: &mut dyn OuterObjective,
    config: &OuterConfig,
    rho: &Array1<f64>,
    step: &Array1<f64>,
    bounds: &(Array1<f64>, Array1<f64>),
    cost: f64,
    evidence: &opt::DecrementEvidence,
) -> Result<DampedNewtonStep, String> {
    let (lower, upper) = bounds;
    let settling = !(0.5 * evidence.lambda_sq > evidence.band_f);
    let mut t = 1.0_f64;
    let mut full_step = None;
    loop {
        let unclamped = rho + &(step * t);
        let point =
            Array1::from_iter((0..rho.len()).map(|k| unclamped[k].max(lower[k]).min(upper[k])));
        // Within the rail margin (`coordinate_rail_margin`) the certificate takes the coordinate as
        // railed.
        let literal = (0..rho.len()).find(|&k| {
            let margin = super::bridges::coordinate_rail_margin(lower[k], upper[k]);
            let toward_upper = step[k] > 0.0;
            let reaches = if toward_upper {
                unclamped[k] >= upper[k] - margin
            } else {
                step[k] < 0.0 && unclamped[k] <= lower[k] + margin
            };
            reaches && rail_face_kind(config, k, toward_upper) == RailFaceKind::Representability
        });
        let outcome = if let Some(k) = literal {
            format!(
                "reaches coordinate {}'s representability face",
                native_coordinate(config.native_coordinate_order.as_deref(), k),
            )
        } else {
            match judged_cost(obj, &point) {
                Ok((trial_cost, judged))
                    if trial_cost.is_finite()
                        && if settling {
                            trial_cost - cost <= evidence.band_f
                        } else {
                            cost - trial_cost > evidence.band_f
                        } =>
                {
                    return Ok(DampedNewtonStep {
                        point,
                        cost: trial_cost,
                        judged,
                        t,
                        settling,
                    });
                }
                Ok((trial_cost, _)) => {
                    format!("changes the criterion by {:.3e}", trial_cost - cost)
                }
                Err(error) => format!("fails to evaluate ({error})"),
            }
        };
        if settling {
            return Err(format!(
                "the settling step, where λ̂²={:.3e} is above the tolerance {:.3e} but the \
                 full step's own ½λ̂² is not resolvable against band_f={:.3e}, {outcome}",
                evidence.lambda_sq, evidence.tolerance, evidence.band_f,
            ));
        }
        let full = full_step.get_or_insert(outcome);
        let next = 0.5 * t;
        if !(next * (1.0 - 0.5 * next) * evidence.lambda_sq > evidence.band_f) {
            return Err(format!(
                "no step along the Newton step lowers the criterion by more than band_f: \
                 the full step {full}, and halving it to t={t:.3e} brings the quadratic \
                 model's own decrease t(1 − t/2)·λ̂² to band_f"
            ));
        }
        t = next;
    }
}

/// Take an accepted polish step and re-certify the point it reaches (#2954): the
/// recursion re-owns that point with a value, gradient and Hessian evaluation.
fn take_polish_step(
    obj: &mut dyn OuterObjective,
    config: &OuterConfig,
    context: &str,
    result: &mut OuterResult,
    allow_certify_reseed: bool,
    fidelity: CertificationFidelity,
    mut record: NewtonPolishRecord,
    taken: DampedNewtonStep,
    cost: f64,
    evidence: &opt::DecrementEvidence,
) -> Result<OuterCriterionCertificate, EstimationError> {
    let DampedNewtonStep {
        point,
        cost: trial_cost,
        judged,
        t,
        settling,
    } = taken;
    log::debug!(
        "[CERTIFICATE] {context}: Newton-decrement polish {} {}: λ̂²={:.3e} against \
         the tolerance {:.3e}; the Newton step at t={t:.3e} moves the \
         criterion from {cost:.9e} to {trial_cost:.9e}, and the point it reaches is judged \
         instead (#2954)",
        if settling { "settling step" } else { "step" },
        record.decreases.len() + 1,
        evidence.lambda_sq,
        evidence.tolerance,
    );
    record.decreases.push(cost - trial_cost);
    record.settled = settling;
    result.rho = point;
    result.final_value = trial_cost;
    certify_outer_optimality_at_terminal_fidelity(
        obj,
        config,
        context,
        result,
        allow_certify_reseed,
        fidelity,
        Some(PolishWalk { record, judged }),
    )
}

/// The Newton step `−H_F⁻¹·g_F` on the free coordinates and zero on the railed ones (#2954). `None`
/// where the free block is empty, not positive definite or not finite.
pub(super) fn free_newton_step(
    hessian: &Array2<f64>,
    gradient: &Array1<f64>,
    railed: &[usize],
) -> Option<Array1<f64>> {
    let n = gradient.len();
    if hessian.nrows() != n || hessian.ncols() != n {
        return None;
    }
    let free: Vec<usize> = (0..n).filter(|k| !railed.contains(k)).collect();
    let q = free.len();
    if q == 0 {
        return None;
    }
    let mut factor = Array2::<f64>::zeros((q, q));
    for (a, &i) in free.iter().enumerate() {
        for (b, &j) in free.iter().enumerate() {
            factor[[a, b]] = 0.5 * (hessian[[i, j]] + hessian[[j, i]]);
        }
    }
    for j in 0..q {
        let mut pivot = factor[[j, j]];
        for k in 0..j {
            pivot -= factor[[j, k]] * factor[[j, k]];
        }
        if !(pivot.is_finite() && pivot > 0.0) {
            return None;
        }
        let root = pivot.sqrt();
        factor[[j, j]] = root;
        for i in (j + 1)..q {
            let mut value = factor[[i, j]];
            for k in 0..j {
                value -= factor[[i, k]] * factor[[j, k]];
            }
            factor[[i, j]] = value / root;
        }
    }
    let mut forward = Array1::<f64>::zeros(q);
    for a in 0..q {
        let mut value = -gradient[free[a]];
        for k in 0..a {
            value -= factor[[a, k]] * forward[k];
        }
        forward[a] = value / factor[[a, a]];
    }
    let mut reduced = Array1::<f64>::zeros(q);
    for a in (0..q).rev() {
        let mut value = forward[a];
        for k in (a + 1)..q {
            value -= factor[[k, a]] * reduced[k];
        }
        reduced[a] = value / factor[[a, a]];
    }
    let mut step = Array1::<f64>::zeros(n);
    for (a, &i) in free.iter().enumerate() {
        step[i] = reduced[a];
    }
    step.iter().all(|value| value.is_finite()).then_some(step)
}

/// The faces a stopped Newton polish tries to rail, in order (#2954).
pub(super) enum RailPlan {
    /// No free ρ coordinate's step heads to a bound it descends toward.
    None,
    /// The coordinate carrying the largest share of the step heads to a
    /// representability face.
    Representability { index: usize, bound: f64 },
    /// Sets of coordinates to move to their limit-model bounds together, each
    /// with the point the other coordinates move to (`None`: they stay).
    Faces(Vec<(Vec<(usize, f64)>, Option<Array1<f64>>)>),
}

/// Which faces a stopped polish tries (#2954): of the free log strengths not railed before, those
/// whose step heads to a bound while the criterion falls that way, `−g_k·p_k > 0`. The one with the
/// largest share of `λ̂² = −gᵀp` leads, and if its bound only keeps numbers representable, the
/// polish refuses by that name. Otherwise, in this order:
///
/// - the leader alone;
/// - the path `P[ρ + t·p]` to the first limit face that one of them reaches;
/// - all that head to λ → ∞ together, and the same without the leader.
///
/// Several penalties can carry one tail, as the margins of a tensor term do, and railing one alone
/// leaves it (#2349). An interior coordinate with a large share can lead while the others are the
/// tail. Each face costs one evaluation, and the recursion releases what its bound does not hold.
///
/// A ψ is never tried: its box is a real constraint, which the projection decides (#2453). A
/// coordinate is railed once only, so that a released one cannot cycle.
pub(super) fn polish_rail_plan(
    rho: &Array1<f64>,
    projected_gradient: &Array1<f64>,
    step: &Array1<f64>,
    bounds: &(Array1<f64>, Array1<f64>),
    face: &[usize],
    rails: &[crate::model_types::NewtonPolishRail],
    layout: OuterThetaLayout,
    config: &OuterConfig,
) -> RailPlan {
    let (lower, upper) = bounds;
    let eligible: Vec<(usize, f64, bool, f64, RailFaceKind)> = (0..rho.len())
        .filter(|&k| {
            layout.coordinate_is_log_smoothing(k)
                && !face.contains(&k)
                && !rails.iter().any(|rail| rail.index == k)
                && k < lower.len()
                && k < upper.len()
                && k < step.len()
                && k < projected_gradient.len()
        })
        .filter_map(|k| {
            let share = -projected_gradient[k] * step[k];
            let (bound, at_upper) = if step[k] > 0.0 {
                (upper[k], true)
            } else if step[k] < 0.0 {
                (lower[k], false)
            } else {
                return None;
            };
            (share.is_finite() && share > 0.0 && bound.is_finite() && bound != rho[k]).then(|| {
                (
                    k,
                    bound,
                    at_upper,
                    share,
                    rail_face_kind(config, k, at_upper),
                )
            })
        })
        .collect();
    let Some(&(leader, leader_bound, _, _, leader_face)) =
        eligible.iter().max_by(|a, b| a.3.total_cmp(&b.3))
    else {
        return RailPlan::None;
    };
    if leader_face != RailFaceKind::LimitModel {
        return RailPlan::Representability {
            index: leader,
            bound: leader_bound,
        };
    }
    let infinite: Vec<(usize, f64)> = eligible
        .iter()
        .filter(|&&(_, _, at_upper, _, kind)| at_upper && kind == RailFaceKind::LimitModel)
        .map(|&(k, bound, ..)| (k, bound))
        .collect();
    let without_leader: Vec<(usize, f64)> = infinite
        .iter()
        .copied()
        .filter(|&(k, _)| k != leader)
        .collect();
    // Every coordinate moves along the step to where the first one reaches its limit face, and
    // those that reach theirs there are railed.
    let limit_faces: Vec<(usize, f64)> = eligible
        .iter()
        .filter(|&&(.., kind)| kind == RailFaceKind::LimitModel)
        .map(|&(k, bound, ..)| (k, bound))
        .collect();
    let reach = limit_faces
        .iter()
        .map(|&(k, bound)| (bound - rho[k]) / step[k])
        .filter(|t| t.is_finite() && *t > 0.0)
        .fold(f64::INFINITY, f64::min);
    let path = reach.is_finite().then(|| {
        let point = Array1::from_iter(
            (0..rho.len()).map(|k| (rho[k] + reach * step[k]).max(lower[k]).min(upper[k])),
        );
        let reached: Vec<(usize, f64)> = limit_faces
            .iter()
            .copied()
            .filter(|&(k, bound)| (bound - rho[k]) / step[k] <= reach)
            .collect();
        (reached, Some(point))
    });
    let mut faces = vec![(vec![(leader, leader_bound)], None)];
    let candidates = path.into_iter().chain(
        [infinite, without_leader]
            .into_iter()
            .map(|face| (face, None)),
    );
    for candidate in candidates {
        if !candidate.0.is_empty() && !faces.contains(&candidate) {
            faces.push(candidate);
        }
    }
    RailPlan::Faces(faces)
}

/// One walk's polish so far (#2954): the record for the certificate and the evidence of the trial
/// that reached the current point. The recursion owns it, so that no other walk can read it.
#[derive(Clone)]
pub(super) struct PolishWalk {
    pub(super) record: NewtonPolishRecord,
    judged: JudgedEvidence,
}

/// The certificate evidence a polish trial's evaluation published, with the
/// point it was published at.
#[derive(Clone)]
struct JudgedEvidence {
    point: Array1<u64>,
    evidence: crate::estimate::outer_eval_capture::CertificateEvidence,
}

/// The criterion at a trial, evaluated at the order the certificate judged the current point at
/// (#2954). `band_f` bounds the error of that kind of evaluation. A value alone may take another
/// path, whose error it does not bound, so only values of one kind are compared.
///
/// The evidence comes with it, since an objective that keeps its evaluations answers the
/// certificate's own request from there and publishes nothing the second time
/// ([`terminal_certificate_evidence`]).
fn judged_cost(
    obj: &mut dyn OuterObjective,
    point: &Array1<f64>,
) -> Result<(f64, JudgedEvidence), EstimationError> {
    crate::estimate::outer_eval_capture::begin_certificate_parts_capture();
    let evaluation = obj.eval_with_order(point, OuterEvalOrder::ValueGradientHessian);
    let evidence = crate::estimate::outer_eval_capture::take_certificate_evidence();
    evaluation.map(|evaluation| {
        (
            evaluation.cost,
            JudgedEvidence {
                point: point.mapv(f64::to_bits),
                evidence,
            },
        )
    })
}

/// The evidence of the certificate's own evaluation at `rho`, or, where that was answered from a
/// stored one, of the trial that evaluated the same point at the same order (#2954).
pub(super) fn terminal_certificate_evidence(
    rho: &Array1<f64>,
    walk: Option<&PolishWalk>,
    published: crate::estimate::outer_eval_capture::CertificateEvidence,
) -> crate::estimate::outer_eval_capture::CertificateEvidence {
    let published_nothing = published.parts.is_empty()
        && published.criterion.is_none()
        && published.inner_factor.is_none()
        && published.inner_residual.is_none();
    match walk.map(|walk| &walk.judged) {
        Some(judged) if published_nothing && judged.point == rho.mapv(f64::to_bits) => {
            judged.evidence.clone()
        }
        _ => published,
    }
}

/// The kind of face coordinate `k` sits on at its `upper` or lower bound
/// (#2954): the route's declared limit model, or a representability face.
pub(crate) fn rail_face_kind(config: &OuterConfig, k: usize, upper: bool) -> RailFaceKind {
    let is_limit = config
        .model_domain_limit_faces
        .as_ref()
        .and_then(|(lower_faces, upper_faces)| {
            if upper {
                upper_faces.get(k)
            } else {
                lower_faces.get(k)
            }
        })
        .copied()
        .unwrap_or(false);
    if is_limit {
        RailFaceKind::LimitModel
    } else {
        RailFaceKind::Representability
    }
}
