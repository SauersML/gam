//! The published inner mode at an outer point (gam#3173).
//!
//! `V(θ) = ℓ_p(β̂(θ), θ)` is a function of θ only once a rule names `β̂(θ)`, and the inner
//! objective `f(β; θ) = −ℓ(β) + ½βᵀS_λβ − Φ(β)` of a family whose Hessian depends on β can have
//! several local minima at one θ. The rule: `β̂(θ)` is the certified minimum with the lowest `f`
//! among the modes reached from the evaluation's starts. It compares `f` and not `V`, because the
//! Laplace approximation behind `V` is taken at the posterior mode, and that mode minimizes `f`.
//!
//! The starts are the accepted incumbent's mode and the fit's fixed starts, in every evaluation of
//! a search. The modes the fixed starts reach at θ are a function of θ; the incumbent's depends on
//! the iterates the search accepted before. So `V(θ)` has one value unless an incumbent reaches a
//! mode below all of them. One more start lies past the saddle of the mode they give, where that
//! saddle is nearly at the mode ([`fold_crossing_seed`]): a search that follows a mode into its fold
//! prices `½log σ` without bound, at a θ that no longer moves (gam#3209, gam#3005).
//!
//! On one measured fit the anchored start's branch had `f = 2356.81` and the caller's seed's
//! `f = 2330.28` at the same ρ. A search that carried only the first ran into its fold and ended
//! uncertified after 130 iterations; from the second it certified in 9.
//!
//! An evaluation refuses only when no start certified a mode. Where two branches' `f` cross, the
//! published mode changes branch. `f` is continuous there and `V` is not: the two modes have
//! different curvatures, and `V` jumps by the difference of their `½log|H|`.
//!
//! Where every start certifies one mode, the starts beside the incumbent's cost a solve each and
//! change nothing. A search then follows that mode for a while and solves the others only at
//! checks ([`StartAgreement`]).
use super::*;
use gam_solve::estimate::outer_eval_capture::{
    LikelierOptimum, OptimumSummary, certificate_parts_capture_enabled, peek_certificate_evidence,
    record_likelier_optimum, republish_certificate_evidence,
};

/// What a published mode knows about the evaluation's other starts: at the last check all of them
/// certified the mode the search carries.
///
/// The steps between two checks double, from one, so a search of `n` accepted steps makes about
/// `log₂ n` of them, and an evaluation at the followed mode's own θ, as a certificate asks for,
/// is one more. That one lengthens the next stretch only by the steps it covered. In between, a θ where another start would reach a lower mode prices the followed
/// one. A check where the starts part ends the following, and so do a refused solve and a lower
/// mode past the saddle: every later evaluation solves from every start until they agree again.
///
/// Nothing is followed between a reset and the walk's next accepted step. The certificate moves
/// its point after the last reset, and the fit is built from the mode found there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct StartAgreement {
    /// The accepted steps since the last check.
    pub(crate) followed: usize,
    /// How many steps may follow it.
    pub(crate) span: usize,
}

impl StartAgreement {
    /// The agreement of a mode solved at `rho` from `incumbent` alone. `None` where the other
    /// starts must be solved as well. A start names its ρ and not its ψ, so an evaluation at a
    /// checked mode's own ρ counts as a step: the length scales may have moved.
    fn followed_to(incumbent: &ConstrainedWarmStart, rho: &Array1<f64>) -> Option<Self> {
        let Self { followed, span } = incumbent.agreement?;
        let checks_its_own_theta = followed > 0 && same_bits(&incumbent.rho, rho);
        (followed < span && !checks_its_own_theta)
            .then_some(Self { followed: followed + 1, span })
    }

    /// The agreement after a check that found one mode, `last` being the one before it.
    fn renewed(last: Option<Self>) -> Self {
        Self { followed: 0, span: last.map_or(1, |last| last.span + last.followed) }
    }
}

/// The inner objective `f = −ℓ + ½βᵀS_λβ − Φ` at a mode, with what its evaluation accumulated, so
/// that two modes are compared to the rounding the comparison can carry.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PenalizedObjective {
    pub(crate) value: f64,
    pub(crate) likelihood_rows: usize,
    /// The depth of the penalty's root-form accumulation ([`PenaltyValue::depth`]).
    pub(crate) penalty_entries: usize,
    /// What the penalty's root-form evaluation summed ([`PenaltyValue::magnitude`], #2954).
    pub(crate) penalty_accumulation: f64,
    /// The Jeffreys log-determinant's certified rounding; zero without the term.
    pub(crate) jeffreys_roundoff: f64,
}

impl PenalizedObjective {
    pub(crate) fn new(
        log_likelihood: f64,
        likelihood_rows: usize,
        penalty: &PenaltyValue,
        jeffreys: JointJeffreysValue,
    ) -> Self {
        Self {
            value: -log_likelihood + penalty.value - jeffreys.phi,
            likelihood_rows,
            penalty_entries: penalty.depth,
            penalty_accumulation: penalty.magnitude,
            jeffreys_roundoff: jeffreys.roundoff,
        }
    }

    /// What comparing this value with `other` accumulates.
    pub(crate) fn accumulation_with(&self, other: &Self) -> ObjectiveAccumulation {
        ObjectiveAccumulation::between_endpoints(
            self.likelihood_rows.max(other.likelihood_rows),
            self.penalty_entries.max(other.penalty_entries),
            [self.value, other.value],
            [self.penalty_accumulation, other.penalty_accumulation],
            [self.jeffreys_roundoff, other.jeffreys_roundoff],
        )
    }

    /// Whether this value is below `incumbent` by more than comparing the two can round by.
    /// Two starts that certify one mode differ in `f` only by rounding, and inside that band a
    /// comparison would choose on noise.
    pub(crate) fn resolvably_below(&self, incumbent: &Self) -> bool {
        self.value < incumbent.value - self.accumulation_with(incumbent).roundoff_ceiling()
    }
}

/// Whether the family's inner objective may have more than one local minimum: its Hessian depends
/// on β and the family does not certify the objective globally convex. One mode needs one start.
pub(crate) fn inner_objective_may_have_several_modes<F: CustomFamily + ?Sized>(family: &F) -> bool {
    family.exact_newton_joint_hessian_beta_dependent()
        && !family.inner_coefficient_objective_is_globally_convex()
}

/// One point of a search: the objective of the coefficients there, how a mode of it is solved, and
/// what the criterion is at a mode.
///
/// A fit whose only outer coordinates are smoothing strengths and the family's own parameters
/// searches [`LabeledPoint`]s, a driver with length scales or other parameters of its own
/// [`JointPoint`]s. The rule that publishes a mode and the average over two are the same for both.
pub(crate) trait SearchPoint {
    /// The blocks as the search has them. Their strengths are the point's only in a joint search.
    fn specs(&self) -> &[ParameterBlockSpec];

    fn rho(&self) -> &Array1<f64>;

    /// The options of a solve here, with the joint penalties at this point's strengths.
    fn options(&self) -> &BlockwiseFitOptions;

    fn may_have_several_modes(&self) -> bool;

    /// How many observations the criterion sums over ([`CustomFamily::observation_count`]).
    fn observations(&self) -> f64;

    /// The certified mode that `options` solve from `start`. [`Self::options`] are as strict as the
    /// criterion needs it.
    fn certified_mode(
        &self,
        options: &BlockwiseFitOptions,
        start: Option<&ConstrainedWarmStart>,
    ) -> Result<BlockwiseInnerResult, CustomFamilyError>;

    /// The criterion in `eval_mode` at a mode that `options` solved here.
    fn price(
        &self,
        options: &BlockwiseFitOptions,
        inner: BlockwiseInnerResult,
        eval_mode: EvalMode,
    ) -> Result<OuterObjectiveEvalResult, CustomFamilyError>;

    /// The criterion at the mode that `start` leads to.
    fn evaluated_from(
        &self,
        start: Option<&ConstrainedWarmStart>,
        eval_mode: EvalMode,
    ) -> Result<OuterObjectiveEvalResult, CustomFamilyError> {
        let mode = self.certified_mode(self.options(), start)?;
        self.price(self.options(), mode, eval_mode)
    }
}

/// An evaluation at the published mode.
pub(crate) struct PublishedMode {
    pub(crate) evaluation: OuterObjectiveEvalResult,
    /// The distinct start the mode came from. The starts past a saddle follow the given ones.
    pub(crate) start: usize,
    /// Why each distinct start certified no mode.
    pub(crate) refusals: Vec<Option<CustomFamilyError>>,
}

/// Solve a mode of `point` from each distinct start, publish the one the rule names, and price it.
///
/// The first of `starts` is the incumbent's, the walk's own mode, and `None` is the blocks' own
/// coefficients. The others are left out while the incumbent's agreement with them lasts
/// ([`StartAgreement`]). A tie within rounding keeps the earlier start. A published mode that cannot
/// be priced refuses the evaluation, since a higher mode in its place would change the criterion.
///
/// The crossing repeats until the start past the published mode's saddle leads nowhere lower. An
/// evaluation that begins at the published mode therefore publishes it again, and the criterion
/// does not change when a search returns to a θ it has seen.
pub(crate) fn evaluate_lowest_mode<P: SearchPoint>(
    point: &P,
    starts: &[Option<&ConstrainedWarmStart>],
    eval_mode: EvalMode,
) -> Result<PublishedMode, CustomFamilyError> {
    let rho = point.rho();
    let certify = |start: Option<&ConstrainedWarmStart>| {
        point.certified_mode(point.options(), start)
    };
    let price = |inner| point.price(point.options(), inner, eval_mode);
    let mut identities = Vec::with_capacity(starts.len());
    let mut objectives: Vec<Option<PenalizedObjective>> = Vec::with_capacity(starts.len());
    let mut refusals = Vec::with_capacity(starts.len());
    let mut lowest: Option<(usize, BlockwiseInnerResult)> = None;
    let mut higher: Vec<(usize, BlockwiseInnerResult)> = Vec::new();
    let walk = starts.first().copied().flatten();
    let followed = walk.and_then(|walk| StartAgreement::followed_to(walk, rho));
    for &start in starts {
        if followed.is_some() && matches!(objectives[..], [Some(_)]) {
            break;
        }
        let identity = SeedIdentity::of(start);
        if identities.contains(&identity) {
            continue;
        }
        identities.push(identity);
        match certify(start) {
            Ok(inner) => {
                let objective = inner.objective;
                let solved = (objectives.len(), inner);
                if lowest
                    .as_ref()
                    .is_none_or(|(_, held)| objective.resolvably_below(&held.objective))
                {
                    higher.extend(lowest.replace(solved));
                } else {
                    higher.push(solved);
                }
                objectives.push(Some(objective));
                refusals.push(None);
            }
            Err(refusal) => {
                objectives.push(None);
                refusals.push(Some(refusal));
            }
        }
    }
    let Some((mut start, inner)) = lowest else {
        return Err(no_certified_mode(refusals));
    };
    let mut agreement = if objectives.len() == 1 {
        followed
    } else {
        objectives
            .iter()
            .all(|other| other.is_some_and(|other| !inner.objective.resolvably_below(&other)))
            .then(|| StartAgreement::renewed(walk.and_then(|walk| walk.agreement)))
    };
    let mut evaluation = price(inner)?;
    while point.may_have_several_modes()
        && let Some(seed) = fold_crossing_seed(rho, &evaluation)
    {
        let inner = match certify(Some(&seed)) {
            Ok(inner) => inner,
            Err(refusal) => {
                log::debug!("[mode selection] no mode past the saddle at rho={rho:.6e}: {refusal}");
                break;
            }
        };
        let objective = inner.objective;
        let lower = objective.resolvably_below(&evaluation.inner.objective);
        objectives.push(Some(objective));
        refusals.push(None);
        if !lower {
            break;
        }
        let left = std::mem::replace(&mut evaluation, price(inner)?);
        higher.push((start, left.inner));
        start = objectives.len() - 1;
        agreement = None;
    }
    evaluation.warm_start.agreement = agreement;
    let published = evaluation.inner.objective;
    evaluation.incumbent_mode_excess = objectives[0]
        .filter(|incumbent| start != 0 && published.resolvably_below(incumbent))
        .map(|incumbent| incumbent.value - published.value);
    if evaluation.incumbent_mode_excess.is_some()
        && certificate_parts_capture_enabled()
        && let Some((_, mode)) = higher.into_iter().find(|(place, _)| *place == 0)
    {
        name_a_likelier_incumbent(point, &evaluation, mode);
    }
    if objectives.len() > 1 {
        log::debug!(
            "[mode selection] rho={rho:.6e}: published start {start}; f per start: {:?}",
            objectives
                .iter()
                .map(|objective| objective.map(|objective| objective.value))
                .collect::<Vec<_>>()
        );
    }
    Ok(PublishedMode {
        evaluation,
        start,
        refusals,
    })
}

/// Price the incumbent's own `mode` beside the `published` one, and name it to the search where it
/// has the lower Laplace value. Near its fold a mode's Laplace value falls without bound and says
/// nothing about its mass, so such a mode is not named. The published mode's evidence stays.
fn name_a_likelier_incumbent<P: SearchPoint>(
    point: &P,
    published: &OuterObjectiveEvalResult,
    mode: BlockwiseInnerResult,
) {
    let evidence = peek_certificate_evidence();
    let priced = point.price(point.options(), mode, EvalMode::ValueOnly);
    if let Some(evidence) = evidence.as_ref() {
        republish_certificate_evidence(evidence);
    }
    let Ok(incumbent) = priced else {
        return;
    };
    let near_its_fold = incumbent
        .inner_mode_fold
        .as_ref()
        .is_some_and(InnerModeFold::barrier_is_below_its_own_correction);
    if near_its_fold || !(incumbent.objective < published.objective) {
        return;
    }
    let summary = |evaluation: &OuterObjectiveEvalResult| OptimumSummary {
        penalized_objective: evaluation.inner.objective.value,
        criterion: evaluation.objective,
        predictors: evaluation
            .inner
            .block_states
            .iter()
            .map(|state| {
                state.eta.iter().fold([f64::INFINITY, f64::NEG_INFINITY], |[low, high], &eta| {
                    [low.min(eta), high.max(eta)]
                })
            })
            .collect(),
    };
    record_likelier_optimum(LikelierOptimum {
        blocks: point.specs().iter().map(|spec| spec.name.clone()).collect(),
        priced: summary(published),
        likelier: summary(&incumbent),
    });
}

/// Why an evaluation has no mode. A refusal that no step in θ repairs outranks the others, so that
/// the search stops on it; otherwise the first start's is the evaluation's, and the search steps
/// away (gam#979).
fn no_certified_mode(refusals: Vec<Option<CustomFamilyError>>) -> CustomFamilyError {
    let mut refusals: Vec<CustomFamilyError> = refusals.into_iter().flatten().collect();
    let first = refusals
        .iter()
        .position(|refusal| !refusal.is_trial_point_infeasible())
        .unwrap_or(0);
    refusals.swap_remove(first)
}

/// The start past the saddle that the published mode's own fold record names (gam#3173).
///
/// It is read off the mode the rule would publish among the evaluation's starts, and off no other.
/// A fold reaches the criterion only through the mode it publishes, so that is the one mode whose
/// fold needs a way out. A losing mode is the incumbent's more often than not, and which basin the
/// incumbent sits in is the walk's choice: a probe seeded off it hands the selection a mode that
/// only walks carrying that incumbent ever see, so two walks whose starts published the same mode
/// at one θ would publish different values there — the criterion gam#3173 reports as not a
/// function of θ. It also spends a solve where nothing folds: on the double well at ρ = 0.5 the
/// shallow incumbent's share is 1.46 and the published deep mode's 0.42, so the probe re-solved
/// the deep mode the fit's fixed start had already certified.
///
/// A mode whose Laplace series' leading correction along its softest direction is not below the
/// term it corrects sits within `5/36` of a log-likelihood unit of the saddle bounding its basin
/// ([`InnerModeFold::barrier_is_below_its_own_correction`]), and the cubic model places that saddle
/// at `s* = −2σ/t₃`. This is `β̂ + 2s*·v`: past it, so an inner solve started there descends into
/// the neighbouring basin where one exists and returns to `β̂` where it does not. At a saddle-node
/// fold the vanishing minimum and the saddle coincide, and the mountain-pass inequality then puts
/// the rival basin strictly below, which is why a probe is worth a solve there and nowhere else.
///
/// The displacement is in the stacked coefficient frame the mode-response operator acts on, so it
/// is split across the blocks by their own widths, and a displacement of any other length names no
/// start. The probe carries NO active set: it is aimed at another basin, and this mode's active
/// constraints are this basin's.
pub(crate) fn fold_crossing_seed(
    rho_current: &Array1<f64>,
    published: &OuterObjectiveEvalResult,
) -> Option<ConstrainedWarmStart> {
    let fold = published.inner_mode_fold.as_ref()?;
    if !fold.barrier_is_below_its_own_correction() {
        return None;
    }
    start_past_the_saddle(rho_current, published)
}

/// A start past the saddle that the cubic model of `published` places next to that mode.
pub(crate) fn start_past_the_saddle(
    rho_current: &Array1<f64>,
    published: &OuterObjectiveEvalResult,
) -> Option<ConstrainedWarmStart> {
    let displacement = published.inner_mode_fold.as_ref()?.saddle_crossing_displacement()?;
    let width: usize = published
        .inner
        .block_states
        .iter()
        .map(|state| state.beta.len())
        .sum();
    if displacement.len() != width || displacement.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let mut offset = 0usize;
    let mut block_beta = Vec::with_capacity(published.inner.block_states.len());
    for state in &published.inner.block_states {
        let end = offset + state.beta.len();
        let mut beta = state.beta.clone();
        beta += &displacement.slice(s![offset..end]);
        offset = end;
        block_beta.push(beta);
    }
    Some(ConstrainedWarmStart {
        rho: rho_current.clone(),
        block_beta,
        agreement: None,
        along: Vec::new(),
    })
}

#[cfg(test)]
mod no_certified_mode_tests {
    use super::*;

    /// gam#979. When every start refused this θ, the search must be able to step away; one refusal
    /// that no θ repairs must stop it instead of being met again at every seed.
    #[test]
    fn a_refusal_that_no_theta_repairs_outranks_the_others_979() {
        let here = |reason: &str| Some(CustomFamilyError::trial_point(reason.to_string()));
        let structural = Some(CustomFamilyError::UnsupportedConfiguration {
            reason: "the block layout is over-parameterized".to_string(),
        });
        let refusal = no_certified_mode(vec![here("h' <= 0"), here("not converged")]);
        assert!(refusal.is_trial_point_infeasible(), "{refusal}");
        assert!(refusal.to_string().contains("h' <= 0"), "{refusal}");
        let refusal = no_certified_mode(vec![here("h' <= 0"), structural]);
        assert!(!refusal.is_trial_point_infeasible(), "{refusal}");
    }
}
