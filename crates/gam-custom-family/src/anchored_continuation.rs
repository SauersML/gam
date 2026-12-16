//! The coefficient mode the outer search starts from, for a nonconvex inner objective (#2366).
//!
//! The criterion is profiled: `V(ρ) = ℓ_p(θ̂(ρ), ρ)` with `θ̂(ρ) ∈ argmin_θ ℓ_p(θ, ρ)`. It is
//! a function of ρ only where that argmin is one point, or where a rule picks one. A link
//! wiggle, an I-spline cone or a nonlinear warp can leave several modes. Without a rule the
//! same data fit differently depending on cache state (#2363), the gradient describes one
//! branch while the values walk another (#2349, #1561, #2298), and `‖Pg‖` stalls at the gap
//! between the branches.
//!
//! The rule: `θ̂(ρ)` is the endpoint of the continuation along `ρ(t) = ρ_A + t (ρ − ρ_A)`
//! from the most smoothed point `ρ_A` of [`resolvability_rho_domain`]. There every penalized
//! term has collapsed onto its penalty null space, so the mode is unique and the caller's
//! coefficients cannot choose it. The path is refined in 1, 2, 4, … uniform steps until its
//! endpoint stops moving ([`certify_refined_continuation`]). A path that does not settle is
//! a typed [`AnchoredContinuationRefusal`], and the fit then keeps the start it had.

use super::*;

/// How many CONSECUTIVE refinements must name the same mode before the ladder
/// calls it the limit.
///
/// One agreement is provably not enough, and the counterexample is measured
/// rather than imagined. On the #2612 penguins stride-4 armed refit the ladder's
/// endpoint-criterion trail is
///
/// ```text
///   steps  2 -> 4    agree to 9.0e-7   <- and BOTH are on a mode the next
///   steps  4 -> 8    differ by 6.4e-2     refinement leaves
///   steps  8 -> 16   agree to 5.0e-7
/// ```
///
/// so a ladder that certified on the first agreement would have stopped at 4
/// steps and returned a mode the exact path does not reach. A dyadic sweep at
/// `2k` steps visits every waypoint of the `k`-step sweep and inserts one
/// midpoint between each pair, so an agreement says "inserting midpoints once
/// did not change the branch" and two consecutive agreements say it at two
/// levels.
///
/// There is no finite certificate that a mode-valued sequence has reached its
/// limit — this is an evidence standard, not a theorem, and it is set one level
/// above the measured failure. The count reached is recorded in the certificate
/// so that a future fixture which defeats it changes one number with its
/// evidence attached rather than a rule with none.
pub(crate) const REQUIRED_CONSECUTIVE_AGREEMENTS: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AnchoredContinuationCertificate {
    pub(crate) steps: usize,
    /// The state-space discrepancy (linear predictors, log-likelihood, penalty)
    /// at the certifying refinement. Reported as evidence; it is NOT the
    /// certifying quantity — see [`certify_refined_continuation`].
    pub(crate) endpoint_discrepancy: f64,
    pub(crate) inner_tolerance: f64,
    pub(crate) observed_contraction_factor: Option<f64>,
    /// Absolute agreement `|V_coarse − V_fine|` of the criterion the seed exists
    /// to make well defined, between this refinement's endpoint and the previous
    /// one's. This is what the certificate is taken on.
    pub(crate) criterion_agreement: f64,
    /// The resolution `criterion_agreement` was required to clear: the outer
    /// search's own criterion resolution `τ_stat = 1/(2n)`, in the criterion's
    /// own absolute units ([`continuation_criterion_resolution`]).
    pub(crate) criterion_resolution: f64,
    /// How many consecutive refinements agreed, at least
    /// [`REQUIRED_CONSECUTIVE_AGREEMENTS`].
    pub(crate) consecutive_agreements: usize,
}

pub(crate) struct CertifiedAnchoredContinuationSeed {
    pub(crate) warm_start: ConstrainedWarmStart,
    pub(crate) certificate: AnchoredContinuationCertificate,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum AnchoredContinuationRefusal {
    EndpointDimensionMismatch {
        anchor_dim: usize,
        target_dim: usize,
    },
    WaypointEvaluationFailed {
        steps: usize,
        waypoint_index: usize,
        reason: String,
    },
    WaypointNotCertified {
        steps: usize,
        waypoint_index: usize,
        inner_converged: bool,
        objective: f64,
    },
    EmptySweep {
        steps: usize,
    },
    EndpointBlockCountMismatch {
        steps: usize,
        coarser_blocks: usize,
        finer_blocks: usize,
    },
    EndpointBlockWidthMismatch {
        steps: usize,
        block_index: usize,
        coarser_width: usize,
        finer_width: usize,
    },
    EndpointCoordinateNotFinite {
        steps: usize,
        block_index: usize,
        coordinate_index: usize,
        coarser: f64,
        finer: f64,
    },
    InvalidInnerTolerance {
        tolerance: f64,
    },
    InvalidEndpointDiscrepancy {
        steps: usize,
        role: &'static str,
        discrepancy: f64,
    },
    /// The ladder spent its whole refinement budget without the endpoint
    /// settling on one mode. Carries the full trail, because the two shapes a
    /// non-settling ladder can have need different repairs and are opposites:
    /// a trail that alternates between `O(1)` and the corrector's floor is a
    /// path oscillating between branches, while one that sits just above the
    /// resolution throughout is a path whose criterion never resolves.
    RefinementBudgetExhausted {
        steps: usize,
        refinements: usize,
        max_refinements: usize,
        criterion_resolution: f64,
        /// `(steps, endpoint discrepancy, criterion agreement)` per refinement.
        trail: Vec<(usize, f64, f64)>,
    },
    StepCountOverflow {
        steps: usize,
    },
    PathResolutionExhausted {
        steps: usize,
        refined_steps: usize,
    },
    HomotopyMemberConstructionFailed {
        steps: usize,
        waypoint_index: usize,
        progress: f64,
        reason: String,
    },
    HomotopyMemberUnavailable {
        steps: usize,
        waypoint_index: usize,
        progress: f64,
    },
}

impl std::fmt::Display for AnchoredContinuationRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EndpointDimensionMismatch {
                anchor_dim,
                target_dim,
            } => write!(
                f,
                "anchor dimension {anchor_dim} differs from target dimension {target_dim}"
            ),
            Self::WaypointEvaluationFailed {
                steps,
                waypoint_index,
                reason,
            } => write!(
                f,
                "{steps}-step sweep failed at waypoint {waypoint_index}: {reason}"
            ),
            Self::WaypointNotCertified {
                steps,
                waypoint_index,
                inner_converged,
                objective,
            } => write!(
                f,
                "{steps}-step sweep waypoint {waypoint_index} was not a certified finite mode \
                 (inner_converged={inner_converged}, objective={objective})"
            ),
            Self::EmptySweep { steps } => {
                write!(f, "{steps}-step sweep produced no endpoint")
            }
            Self::EndpointBlockCountMismatch {
                steps,
                coarser_blocks,
                finer_blocks,
            } => write!(
                f,
                "{steps}-step endpoint has {finer_blocks} blocks but its coarser endpoint has \
                 {coarser_blocks}"
            ),
            Self::EndpointBlockWidthMismatch {
                steps,
                block_index,
                coarser_width,
                finer_width,
            } => write!(
                f,
                "{steps}-step endpoint block {block_index} has width {finer_width} but its \
                 coarser endpoint has width {coarser_width}"
            ),
            Self::EndpointCoordinateNotFinite {
                steps,
                block_index,
                coordinate_index,
                coarser,
                finer,
            } => write!(
                f,
                "{steps}-step endpoint comparison is non-finite at block {block_index}, \
                 coordinate {coordinate_index} (coarser={coarser}, finer={finer})"
            ),
            Self::InvalidInnerTolerance { tolerance } => {
                write!(f, "inner continuation tolerance is invalid ({tolerance})")
            }
            Self::InvalidEndpointDiscrepancy {
                steps,
                role,
                discrepancy,
            } => write!(
                f,
                "{steps}-step {role} endpoint discrepancy is invalid ({discrepancy})"
            ),
            Self::RefinementBudgetExhausted {
                steps,
                refinements,
                max_refinements,
                criterion_resolution,
                trail,
            } => write!(
                f,
                "the continuation endpoint had not settled on one mode after {refinements} of \
                 {max_refinements} refinement(s), the last at {steps} steps: no \
                 {REQUIRED_CONSECUTIVE_AGREEMENTS} consecutive refinements agreed on the \
                 criterion to within its resolution {criterion_resolution:.6e}. Trail \
                 (steps, endpoint discrepancy, criterion agreement): {}",
                trail
                    .iter()
                    .map(|(steps, discrepancy, agreement)| format!(
                        "({steps}, {discrepancy:.6e}, {agreement:.6e})"
                    ))
                    .collect::<Vec<_>>()
                    .join(" "),
            ),
            Self::StepCountOverflow { steps } => {
                write!(
                    f,
                    "doubling the {steps}-step refinement would overflow usize"
                )
            }
            Self::PathResolutionExhausted {
                steps,
                refined_steps,
            } => write!(
                f,
                "endpoint still moves at {steps} steps, but {refined_steps} steps are below the \
                 continuation path's floating-point resolution"
            ),
            Self::HomotopyMemberConstructionFailed {
                steps,
                waypoint_index,
                progress,
                reason,
            } => write!(
                f,
                "{steps}-step coefficient-objective homotopy failed to construct waypoint \
                 {waypoint_index} at progress {progress:.17}: {reason}"
            ),
            Self::HomotopyMemberUnavailable {
                steps,
                waypoint_index,
                progress,
            } => write!(
                f,
                "{steps}-step coefficient-objective homotopy omitted waypoint {waypoint_index} \
                 at progress {progress:.17} after declaring an anchor"
            ),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum ContinuationRefinement {
    Certified(AnchoredContinuationCertificate),
    Refine,
}

/// Everything one refinement of the ladder knows about itself.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ContinuationRefinementReading {
    pub(crate) steps: usize,
    /// State-space distance between this endpoint and the coarser one.
    pub(crate) discrepancy: f64,
    /// The same for the previous refinement, if there was one.
    pub(crate) previous_discrepancy: Option<f64>,
    /// Absolute distance between the two endpoints' criterion values.
    pub(crate) criterion_agreement: f64,
    /// How many consecutive refinements — INCLUDING this one — agreed.
    pub(crate) consecutive_agreements: usize,
}

/// The verdict on one refinement, given the resolutions it is judged against.
///
/// The certifying quantity is `criterion_agreement`, not `discrepancy`. Both are
/// carried, because the certificate reports both.
pub(crate) fn continuation_refinement_decision(
    reading: ContinuationRefinementReading,
    inner_tolerance: f64,
    criterion_resolution: f64,
) -> Result<ContinuationRefinement, AnchoredContinuationRefusal> {
    let ContinuationRefinementReading {
        steps,
        discrepancy,
        previous_discrepancy,
        criterion_agreement,
        consecutive_agreements,
    } = reading;
    if !inner_tolerance.is_finite() || inner_tolerance < 0.0 {
        return Err(AnchoredContinuationRefusal::InvalidInnerTolerance {
            tolerance: inner_tolerance,
        });
    }
    if !criterion_resolution.is_finite() || criterion_resolution < 0.0 {
        return Err(AnchoredContinuationRefusal::InvalidInnerTolerance {
            tolerance: criterion_resolution,
        });
    }
    if !discrepancy.is_finite() || discrepancy < 0.0 {
        return Err(AnchoredContinuationRefusal::InvalidEndpointDiscrepancy {
            steps,
            role: "current",
            discrepancy,
        });
    }
    if !criterion_agreement.is_finite() || criterion_agreement < 0.0 {
        return Err(AnchoredContinuationRefusal::InvalidEndpointDiscrepancy {
            steps,
            role: "criterion",
            discrepancy: criterion_agreement,
        });
    }
    let observed_contraction_factor = match previous_discrepancy {
        Some(previous) => {
            if !previous.is_finite() || previous < 0.0 {
                return Err(AnchoredContinuationRefusal::InvalidEndpointDiscrepancy {
                    steps,
                    role: "previous",
                    discrepancy: previous,
                });
            }
            Some(if previous == 0.0 {
                if discrepancy == 0.0 {
                    0.0
                } else {
                    f64::INFINITY
                }
            } else {
                discrepancy / previous
            })
        }
        None => None,
    };
    if consecutive_agreements >= REQUIRED_CONSECUTIVE_AGREEMENTS {
        return Ok(ContinuationRefinement::Certified(
            AnchoredContinuationCertificate {
                steps,
                endpoint_discrepancy: discrepancy,
                inner_tolerance,
                observed_contraction_factor,
                criterion_agreement,
                criterion_resolution,
                consecutive_agreements,
            },
        ));
    }
    Ok(ContinuationRefinement::Refine)
}

/// The record a declined #2661 continuation leaves on the fit: the mode is the
/// one the caller's seed reached, for the reason the continuation refused.
pub(crate) fn declined_continuation_selection(
    refusal: &AnchoredContinuationRefusal,
) -> gam_solve::model_types::CoefficientModeSelection {
    gam_solve::model_types::CoefficientModeSelection::SeedSelected {
        reason: refusal.to_string(),
    }
}

pub(crate) fn anchored_continuation_seed<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    layout: &PenaltyLabelLayout,
    rho_prior: &gam_problem::RhoPrior,
    rho_anchor: &Array1<f64>,
    rho_target: &Array1<f64>,
) -> Result<CertifiedAnchoredContinuationSeed, AnchoredContinuationRefusal> {
    if rho_anchor.len() != rho_target.len() {
        return Err(AnchoredContinuationRefusal::EndpointDimensionMismatch {
            anchor_dim: rho_anchor.len(),
            target_dim: rho_target.len(),
        });
    }
    let path = ContinuationPath {
        family,
        specs,
        options,
        layout,
        rho_prior,
        rho_anchor,
        rho_target,
        anchor_mode: std::cell::OnceCell::new(),
    };
    certify_refined_continuation(&path, options, false)
}

/// One sweep's endpoint, together with the value of the criterion the seed
/// exists to make well defined, evaluated at it.
///
/// The pair travels together because the ladder judges endpoints by the
/// criterion and reports them by their state; separating them is how one of them
/// gets compared at the wrong ρ.
pub(crate) struct SweptEndpoint {
    pub(crate) warm_start: ConstrainedWarmStart,
    pub(crate) criterion_value: f64,
}

pub(crate) trait RefinedContinuationPath {
    fn sweep(&self, steps: usize) -> Result<SweptEndpoint, AnchoredContinuationRefusal>;
    fn resolves_steps(&self, refined_steps: usize) -> bool;
    fn endpoint_discrepancy(
        &self,
        steps: usize,
        coarser: &ConstrainedWarmStart,
        finer: &ConstrainedWarmStart,
    ) -> Result<f64, AnchoredContinuationRefusal>;
    /// What this path is a continuation IN, for the refinement trail below.
    fn label(&self) -> &'static str;
    /// The number of observations the criterion `V(ρ)` sums over — the same
    /// count the outer search declares as its problem size
    /// ([`criterion_observation_count`]).
    fn observation_count(&self) -> usize;

    /// How many dyadic refinements THIS path may be spent on.
    ///
    /// The default is [`continuation_refinement_budget`], the corrector budget every real
    /// path is priced by, and every production path takes it. It is a property of the path
    /// rather than a constant read at the loop because what it bounds is the path's own
    /// correctors: a path that runs none is not priced by a corrector budget, and a
    /// scripted witness runs none (gam#2612).
    ///
    /// `ecfd2c33ee` gave the #2612 witness its depth by passing `outer_max_iter` to the
    /// then-parameterized budget; `c21ae3add1` made the budget parameterless and the
    /// witness lost the only knob it had. This is that knob, in the place the quantity
    /// belongs, and it leaves [`CONTINUATION_SEED_CORRECTOR_BUDGET`] alone.
    fn refinement_budget(&self) -> usize {
        continuation_refinement_budget()
    }
}

/// The number of observations the custom-family criterion sums over: the row
/// count of the first block's design, which every block shares. The outer search
/// declares this as its problem size and the continuation ladder reads its
/// resolution from it, so both take it from here.
pub(crate) fn criterion_observation_count(specs: &[ParameterBlockSpec]) -> usize {
    specs.first().map_or(0, |spec| spec.design.nrows())
}

/// The resolution two continuation endpoints' criterion values must agree to:
/// the outer search's own criterion resolution `τ_stat = 1/(2n)` in the
/// criterion's absolute units (#2954, #4053).
///
/// The seed exists so that `V(ρ) = ℓ_p(θ̂(ρ), ρ)` is a function of ρ; the search
/// that consumes it reads `V` to `τ_stat` and no finer — a decrease below
/// `τ_stat` moves no reported quantity by more than the `n^{-1/2}` sampling
/// error the inference built on the optimum already carries (the derivation is
/// on `OuterProblemSize::statistical_resolution` in the outer optimizer). Two
/// endpoints closer than that are therefore the same seed for every purpose the
/// caller has. It is absolute rather than relative for the same reason the
/// outer's is: it does not move with an additive constant in `V`.
///
/// `0.0` when the criterion declares no observations: nothing is then waived as
/// unresolvable, and only bitwise-equal criterion values agree.
pub(crate) fn continuation_criterion_resolution(observation_count: usize) -> f64 {
    if observation_count == 0 {
        0.0
    } else {
        0.5 / observation_count as f64
    }
}

/// Absolute distance between two criterion values, in the criterion's own units
/// — the units its resolution [`continuation_criterion_resolution`] is in.
fn criterion_agreement(coarser: f64, finer: f64) -> f64 {
    if !coarser.is_finite() || !finer.is_finite() {
        return f64::INFINITY;
    }
    (coarser - finer).abs()
}

/// How many dyadic refinements the ladder may spend: the default every real path takes,
/// through [`RefinedContinuationPath::refinement_budget`].
///
/// A path that runs no correctors is not priced by a corrector budget and declares its own
/// depth there instead; every production path runs them and takes this one (gam#2612).
///
/// #2661 established the requirement this answers: accepting arbitrarily slow
/// progress makes the loop operationally unbounded, and each refinement DOUBLES
/// the number of full corrector solves. That is a statement about a resource, so
/// it is bounded as one rather than smuggled into a convergence ratio (which is
/// what it was, and which #2612 measured cannot read this ladder — see
/// [`certify_refined_continuation`]).
///
/// The bound is derived, not chosen: **the seed may not cost more correctors
/// than the fit is willing to spend seeding itself.** A ladder through `D`
/// refinements runs `1 + 2 + 4 + … + 2^D = 2^{D+1} − 1` correctors, so
/// `2^{D+1} ≤ CONTINUATION_SEED_CORRECTOR_BUDGET`, i.e.
/// `D = ⌊log₂(CONTINUATION_SEED_CORRECTOR_BUDGET)⌋ − 1`.
///
/// # Why the budget is declared here and not read off the outer search
///
/// This used to read `outer_max_iter`, on the argument that the outer search is
/// allowed that many iterations each paying at least one corrector. That was
/// sound only while the outer search was bounded by a count. It no longer is:
/// #2817 replaced the count with progress certificates on every route, and
/// `DEFAULT_CUSTOM_FAMILY_OUTER_MAX_ITER` is now the engine's unbounded value.
/// Read through the old expression that yields `D = 62` — a ladder of `2^63`
/// correctors, which is the operationally unbounded loop #2661 closed, reopened
/// by a change to an unrelated stop.
///
/// The two bounds answer different questions and are now stated separately: the
/// outer search terminates on measured progress, and the seed ladder terminates
/// on a resource it declares. A resource cap is the right shape for this one
/// because the endpoint sequence is MODE-VALUED — refining does not shrink an
/// error, it changes which mode the path arrives at (see
/// [`certify_refined_continuation`]) — so there is no error law from which a
/// depth could be derived, and #2612 measured that no convergence ratio reads
/// this ladder.
pub(crate) fn continuation_refinement_budget() -> usize {
    let from_corrector_budget = usize::BITS
        .saturating_sub(CONTINUATION_SEED_CORRECTOR_BUDGET.leading_zeros())
        .saturating_sub(2) as usize;
    from_corrector_budget.max(REQUIRED_CONSECUTIVE_AGREEMENTS + 1)
}

/// The corrector solves the #2661 continuation seed may spend, as a resource.
///
/// `32` is what the retired coupling to `outer_max_iter` allowed at the shipped
/// default: `outer_max_iter = 60` gave `D = ⌊log₂60⌋ − 1 = 4`, a ladder of
/// `2^5 − 1 = 31` correctors. Declaring `32` holds the ladder's depth at that
/// same `D = 4`, so removing the outer count moves the outer search and nothing
/// else. Any change to the seed's depth is then a change to this number, argued
/// on the seed's own cost, rather than a side effect of the outer stop.
pub(crate) const CONTINUATION_SEED_CORRECTOR_BUDGET: usize = 32;

/// Refine the continuation's discretization until its endpoint settles on one
/// mode, and certify that it did.
///
/// # The endpoint sequence is MODE-VALUED, and everything here follows from it
///
/// Every sweep's LAST waypoint corrects at the target family and the target ρ,
/// to the inner solver's own KKT tolerance. So each endpoint is an *exact* mode
/// of the *same* function — not a discretization-perturbed approximation of one.
/// Refining the path does not shrink an error; it changes WHICH mode the path
/// arrives at. The measured trail on the #2612 penguins stride-4 armed refit
/// says exactly that:
///
/// ```text
///   steps  1 -> 2    endpoint discrepancy 1.521120e0
///   steps  2 -> 4                         3.328619e-5
///   steps  4 -> 8                         1.695145e0
///   steps  8 -> 16                        5.413481e-5
/// ```
///
/// Two values, four orders apart, alternating: `O(1)` when the two sweeps land
/// on different modes, `O(5e-5)` — the corrector's own reproducibility — when
/// they land on the same one. There is no `O(hᑫ)` decay to observe.
///
/// ## Consequence 1: the contraction premise cannot read this ladder
///
/// `d_k ≤ ½ d_{k−1}` is the signature of a smoothly convergent discretization.
/// On the trail above it fires at `steps = 8` — the FIRST refinement that
/// actually tracks the branch — using as its baseline the `3.328619e-5`
/// agreement of two coarse sweeps that had both jumped to the same wrong mode.
/// The premise is retained only as reported evidence
/// ([`AnchoredContinuationCertificate::observed_contraction_factor`]).
///
/// ## Consequence 2: one agreement is not evidence of a limit
///
/// The `2 → 4` agreement above is a full agreement on a mode the next refinement
/// leaves. [`REQUIRED_CONSECUTIVE_AGREEMENTS`] carries that reasoning.
///
/// ## Consequence 3: the yardstick has to be the criterion, not the coefficients
///
/// The old bar compared a relative sup-norm over linear predictors against
/// `options.inner_tol` — a KKT-RESIDUAL tolerance. Those are different
/// quantities, and on this fixture the mismatch is fatal rather than cosmetic:
/// two sweeps reaching the SAME mode differ by `3.3e-5` and `5.4e-5` in that
/// norm against a `1e-5` bar, so "the same mode, reached twice" could not be
/// certified at any refinement depth. The reason is physical: the armed mode is
/// nearly flat in one direction (`λ_min ≈ 4.7e-7` on this fixture), so `β̂` is
/// poorly determined by a KKT residual while the criterion built from it is
/// well determined — the same two endpoints agree to `5.0e-7` in the criterion.
///
/// And the criterion is what the seed exists for. `V(ρ) = ℓ_p(θ̂(ρ), ρ)` is a
/// function of ρ only once a selection rule fixes `θ̂`; the rule is this
/// continuation; so two endpoints that the criterion cannot tell apart are the
/// same seed for every purpose the caller has. The bar is therefore the outer
/// search's own criterion resolution `τ_stat = 1/(2n)`, in the criterion's own
/// units ([`continuation_criterion_resolution`]).
///
/// The state discrepancy is still computed and still reported — it is what makes
/// a branch change visible in the trail — it simply is not the verdict.
pub(crate) fn certify_refined_continuation<P: RefinedContinuationPath>(
    path: &P,
    options: &BlockwiseFitOptions,
    refine_uncertified_waypoints: bool,
) -> Result<CertifiedAnchoredContinuationSeed, AnchoredContinuationRefusal> {
    let inner_tolerance = options.inner_tol;
    // The outer search's own criterion resolution: two criterion values closer
    // than this are values the search that consumes them cannot separate.
    let criterion_resolution = continuation_criterion_resolution(path.observation_count());
    let max_refinements = path.refinement_budget();
    let mut coarser: Option<SweptEndpoint> = None;
    let mut previous_discrepancy: Option<f64> = None;
    let mut consecutive_agreements = 0usize;
    let mut refinements = 0usize;
    let mut trail: Vec<(usize, f64, f64)> = Vec::new();
    let mut steps = 1usize;
    loop {
        let endpoint = match path.sweep(steps) {
            Ok(endpoint) => endpoint,
            Err(
                refusal @ AnchoredContinuationRefusal::WaypointNotCertified {
                    waypoint_index, ..
                },
            ) if refine_uncertified_waypoints && waypoint_index > 0 => {
                let refined = steps
                    .checked_mul(2)
                    .ok_or(AnchoredContinuationRefusal::StepCountOverflow { steps })?;
                if !path.resolves_steps(refined) {
                    return Err(refusal);
                }
                // Charged against the same budget as a comparison refinement:
                // it doubles the same corrector count, so exempting it would
                // reopen the unbounded loop by another door.
                if refinements >= max_refinements {
                    return Err(AnchoredContinuationRefusal::RefinementBudgetExhausted {
                        steps,
                        refinements,
                        max_refinements,
                        criterion_resolution,
                        trail,
                    });
                }
                refinements += 1;
                log::debug!(
                    "[OUTER] {} continuation refining {steps}→{refined} steps after waypoint \
                     {waypoint_index} did not certify",
                    path.label(),
                );
                steps = refined;
                continue;
            }
            Err(refusal) => return Err(refusal),
        };
        if let Some(previous) = coarser.as_ref() {
            let discrepancy =
                path.endpoint_discrepancy(steps, &previous.warm_start, &endpoint.warm_start)?;
            let agreement =
                criterion_agreement(previous.criterion_value, endpoint.criterion_value);
            if agreement <= criterion_resolution {
                consecutive_agreements += 1;
            } else {
                consecutive_agreements = 0;
            }
            trail.push((steps, discrepancy, agreement));
            // The refinement TRAIL, not just the pair the verdict is taken on.
            // A mode-valued ladder's discrepancy sequence alternates between two
            // scales; printing one ratio out of it reads as a convergence rate
            // and is not one.
            log::debug!(
                "[OUTER] {} continuation refinement: steps={steps} discrepancy={discrepancy:.6e} \
                 previous={} criterion={:.9e} -> {:.9e} (agreement={agreement:.6e} vs resolution \
                 {criterion_resolution:.6e}, consecutive={consecutive_agreements}/{}) \
                 inner_tolerance={inner_tolerance:.6e}",
                path.label(),
                previous_discrepancy
                    .map(|value| format!("{value:.6e}"))
                    .unwrap_or_else(|| "none".to_string()),
                previous.criterion_value,
                endpoint.criterion_value,
                REQUIRED_CONSECUTIVE_AGREEMENTS,
            );
            match continuation_refinement_decision(
                ContinuationRefinementReading {
                    steps,
                    discrepancy,
                    previous_discrepancy,
                    criterion_agreement: agreement,
                    consecutive_agreements,
                },
                inner_tolerance,
                criterion_resolution,
            )? {
                ContinuationRefinement::Certified(certificate) => {
                    return Ok(CertifiedAnchoredContinuationSeed {
                        warm_start: endpoint.warm_start,
                        certificate,
                    });
                }
                ContinuationRefinement::Refine => {}
            }
            previous_discrepancy = Some(discrepancy);
        }
        let refined = steps
            .checked_mul(2)
            .ok_or(AnchoredContinuationRefusal::StepCountOverflow { steps })?;
        if !path.resolves_steps(refined) {
            return Err(AnchoredContinuationRefusal::PathResolutionExhausted {
                steps,
                refined_steps: refined,
            });
        }
        // `refinements` counts refinements PERFORMED, so the check comes before
        // the increment and the refusal reports what was actually spent.
        if refinements >= max_refinements {
            return Err(AnchoredContinuationRefusal::RefinementBudgetExhausted {
                steps,
                refinements,
                max_refinements,
                criterion_resolution,
                trail,
            });
        }
        refinements += 1;
        coarser = Some(endpoint);
        steps = refined;
    }
}

/// The segment in ρ that the continuation follows, together with everything
/// needed to solve at a point on it.
///
/// This exists so a sweep is `path.sweep(steps)` rather than an eight-argument
/// call: the seven parts are one object — a path — not seven independent knobs,
/// and naming it that way keeps the endpoints from being transposed.
struct ContinuationPath<'a, F> {
    family: &'a F,
    specs: &'a [ParameterBlockSpec],
    options: &'a BlockwiseFitOptions,
    layout: &'a PenaltyLabelLayout,
    rho_prior: &'a gam_problem::RhoPrior,
    rho_anchor: &'a Array1<f64>,
    rho_target: &'a Array1<f64>,
    /// The anchor waypoint's corrected mode, once a sweep has solved it.
    anchor_mode: std::cell::OnceCell<AnchorWaypointMode>,
}

/// The corrected mode at the continuation's anchor, kept for the ladder's
/// later sweeps (gam#2928).
///
/// Every sweep's first corrector solves the inner problem at `ρ_A` from the
/// caller's coefficients, and the mode there is unique by construction (see
/// [`ContinuationPath::sweep`]). Each refinement therefore repeated one
/// deterministic computation on the same inputs: 3 of a 4-step ladder's 13
/// inner solves, 21 s of a 125 s fit at n = 300,000. The ladder now solves it
/// once. Every later waypoint is still corrected afresh in each refinement, so
/// the refinements stay independent wherever a branch can be chosen.
///
/// The solve reads the family, the options, the layout, `ρ_A` and the specs,
/// whose `initial_beta` are the caller's coefficients it starts from (a cold
/// start, `buildblock_states`). Every one of them is a shared borrow of the
/// path and cannot change under it. The mode is still keyed by `ρ_A`'s bits,
/// so an anchor that does not match them is solved, never read.
pub(crate) struct AnchorWaypointMode {
    rho_bits: Vec<u64>,
    mode: ConstrainedWarmStart,
}

impl AnchorWaypointMode {
    pub(crate) fn new(rho: &Array1<f64>, mode: ConstrainedWarmStart) -> Self {
        Self {
            rho_bits: rho.iter().map(|value| value.to_bits()).collect(),
            mode,
        }
    }

    /// The kept mode, only for the anchor it was solved at.
    pub(crate) fn at(&self, rho: &Array1<f64>) -> Option<&ConstrainedWarmStart> {
        (self.rho_bits.len() == rho.len()
            && self
                .rho_bits
                .iter()
                .zip(rho.iter())
                .all(|(&bits, value)| bits == value.to_bits()))
        .then_some(&self.mode)
    }
}

impl<F: CustomFamily + Clone + Send + Sync + 'static> ContinuationPath<'_, F> {
    /// The corrected mode at `ρ_A` from the caller's coefficients: solved by
    /// the first sweep, read by the rest.
    fn anchor_waypoint_mode(
        &self,
        steps: usize,
    ) -> Result<ConstrainedWarmStart, AnchoredContinuationRefusal> {
        if let Some(mode) = self
            .anchor_mode
            .get()
            .and_then(|kept| kept.at(self.rho_anchor))
        {
            return Ok(mode.clone());
        }
        let (_, warm_start) = correct_labeled_coefficient_mode(
            self.family,
            self.specs,
            self.options,
            self.layout,
            self.rho_anchor,
            None,
        )
        .map_err(
            |error| AnchoredContinuationRefusal::WaypointEvaluationFailed {
                steps,
                waypoint_index: 0,
                reason: error.to_string(),
            },
        )?;
        self.anchor_mode
            .get_or_init(|| AnchorWaypointMode::new(self.rho_anchor, warm_start.clone()));
        Ok(warm_start)
    }
}

impl<F: CustomFamily + Clone + Send + Sync + 'static> RefinedContinuationPath
    for ContinuationPath<'_, F>
{
    /// One continuation sweep at a fixed discretization: solve the inner problem
    /// at each waypoint, carrying the previous mode forward as the predictor.
    ///
    /// The sweep starts AT the anchor (`step == 0`). That first solve is the one
    /// that makes the whole construction well defined: it is the only corrector
    /// that runs from the caller's coefficients, and at the anchor every
    /// penalized term sits on its penalty nullspace, so the surviving problem
    /// has a single mode and the caller's seed cannot select anything. Every
    /// later waypoint is warm-started from the previous one, so the branch is
    /// carried forward rather than rediscovered. Because that first solve is the
    /// same computation in every sweep, it runs once per ladder
    /// ([`AnchorWaypointMode`]).
    ///
    /// The final waypoint uses `rho_target` verbatim rather than the
    /// reconstructed `ρ_A + 1·(ρ − ρ_A)`: the endpoint must be the mode *at the
    /// requested ρ* bitwise, because everything downstream binds the mode and
    /// its ρ as one identity.
    fn sweep(&self, steps: usize) -> Result<SweptEndpoint, AnchoredContinuationRefusal> {
        let mut carried: Option<ConstrainedWarmStart> = None;
        for step in 0..=steps {
            if step == 0 && step < steps {
                carried = Some(self.anchor_waypoint_mode(steps)?);
                continue;
            }
            let waypoint = if step == steps {
                self.rho_target.clone()
            } else {
                let t = step as f64 / steps as f64;
                Array1::from_shape_fn(self.rho_target.len(), |j| {
                    self.rho_anchor[j] + t * (self.rho_target[j] - self.rho_anchor[j])
                })
            };
            let (inner, warm_start) = correct_labeled_coefficient_mode(
                self.family,
                self.specs,
                self.options,
                self.layout,
                &waypoint,
                carried.as_ref(),
            )
            .map_err(|error| {
                AnchoredContinuationRefusal::WaypointEvaluationFailed {
                    steps,
                    waypoint_index: step,
                    reason: error.to_string(),
                }
            })?;
            if step < steps {
                carried = Some(warm_start);
                continue;
            }
            let eval = outerobjective_from_coefficient_mode_labeled(
                self.family,
                self.specs,
                self.options,
                self.layout,
                &waypoint,
                self.rho_prior,
                inner,
                EvalMode::ValueOnly,
            )
            .map_err(|error| {
                AnchoredContinuationRefusal::WaypointEvaluationFailed {
                    steps,
                    waypoint_index: step,
                    reason: error.to_string(),
                }
            })?;
            if !eval.inner_converged || !eval.objective.is_finite() {
                return Err(AnchoredContinuationRefusal::WaypointNotCertified {
                    steps,
                    waypoint_index: step,
                    inner_converged: eval.inner_converged,
                    objective: eval.objective,
                });
            }
            return Ok(SweptEndpoint {
                warm_start: eval.warm_start,
                criterion_value: eval.objective,
            });
        }
        Err(AnchoredContinuationRefusal::EmptySweep { steps })
    }

    fn resolves_steps(&self, refined_steps: usize) -> bool {
        continuation_path_resolves_steps(self.rho_anchor, self.rho_target, refined_steps)
    }

    fn endpoint_discrepancy(
        &self,
        steps: usize,
        coarser: &ConstrainedWarmStart,
        finer: &ConstrainedWarmStart,
    ) -> Result<f64, AnchoredContinuationRefusal> {
        continuation_endpoint_discrepancy(steps, coarser, finer)
    }

    fn label(&self) -> &'static str {
        "#2661 anchored"
    }

    fn observation_count(&self) -> usize {
        criterion_observation_count(self.specs)
    }
}

/// Follow a family-declared coefficient-objective homotopy at one fixed `ρ`.
///
/// The zero member must have a uniquely selected coefficient mode; each
/// waypoint is then corrected exactly and carried into the next member. The
/// target waypoint always uses `family` itself, so the seed is bitwise attached
/// to the production objective rather than to a reconstructed approximation at
/// progress one.
pub(crate) fn coefficient_objective_homotopy_seed<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    layout: &PenaltyLabelLayout,
    rho_prior: &gam_problem::RhoPrior,
    rho: &Array1<f64>,
) -> Result<Option<CertifiedAnchoredContinuationSeed>, AnchoredContinuationRefusal> {
    match family.coefficient_mode_homotopy_member(0.0) {
        Ok(Some(_)) => {}
        Ok(None) => return Ok(None),
        Err(reason) => {
            return Err(
                AnchoredContinuationRefusal::HomotopyMemberConstructionFailed {
                    steps: 0,
                    waypoint_index: 0,
                    progress: 0.0,
                    reason,
                },
            );
        }
    }
    let path = CoefficientObjectiveHomotopyPath {
        family,
        specs,
        options,
        layout,
        rho_prior,
        rho,
        zero_member: std::cell::OnceCell::new(),
    };
    certify_refined_continuation(&path, options, true).map(Some)
}

struct CoefficientObjectiveHomotopyPath<'a, F> {
    family: &'a F,
    specs: &'a [ParameterBlockSpec],
    options: &'a BlockwiseFitOptions,
    layout: &'a PenaltyLabelLayout,
    rho_prior: &'a gam_problem::RhoPrior,
    rho: &'a Array1<f64>,
    /// The zero member's corrected mode, once a sweep has solved it.
    zero_member: std::cell::OnceCell<HomotopyZeroMemberWaypoint>,
}

/// The corrected mode at the homotopy's zero member, kept for the ladder's later
/// sweeps (gam#2661), with the values its trail line reports.
///
/// This is the sibling of [`AnchorWaypointMode`], for the sibling ladder, and it
/// exists for the identical reason. Every sweep's step 0 corrects the SAME family
/// member — [`CustomFamily::coefficient_mode_homotopy_member`] at progress `0.0` —
/// at the SAME `ρ`, from the SAME cold start, because step 0 carries no predecessor.
/// Those are all the inputs the solve reads, and every one of them is a shared borrow
/// of the path or a constant, so each refinement repeated one deterministic
/// computation. A ladder that spends its whole budget repeats it five times.
///
/// Uniqueness is not what makes this safe, although the contract supplies it
/// (`coefficient_mode_homotopy_member`'s zero member "must have a uniquely selected
/// coefficient mode"). Determinism on identical inputs is: the kept mode is the one
/// a re-solve would return, bit for bit. Every LATER waypoint is still corrected
/// afresh in each refinement, so the refinements stay independent wherever a branch
/// can be chosen — which is what the ladder's agreement test is about.
///
/// The mode is keyed by `ρ`'s bits through [`AnchorWaypointMode`], so a path at a `ρ`
/// that does not match them solves rather than reads.
struct HomotopyZeroMemberWaypoint {
    mode: AnchorWaypointMode,
    log_likelihood: f64,
    penalty_value: f64,
    cycles: usize,
    converged: bool,
}

impl<F: CustomFamily + Clone + Send + Sync + 'static> CoefficientObjectiveHomotopyPath<'_, F> {
    /// The zero member's corrected mode at `ρ`: solved by the first sweep, read by the
    /// rest, with the trail line reported either way so the per-waypoint trail reads the
    /// same on every sweep.
    fn zero_member_waypoint(
        &self,
        steps: usize,
    ) -> Result<ConstrainedWarmStart, AnchoredContinuationRefusal> {
        let kept = self.zero_member.get().and_then(|kept| {
            kept.mode.at(self.rho).map(|mode| HomotopyZeroMemberTrail {
                warm_start: mode.clone(),
                log_likelihood: kept.log_likelihood,
                penalty_value: kept.penalty_value,
                cycles: kept.cycles,
                converged: kept.converged,
            })
        });
        let solved = match kept {
            Some(kept) => kept,
            None => {
                let member = self
                    .family
                    .coefficient_mode_homotopy_member(0.0)
                    .map_err(|reason| {
                        AnchoredContinuationRefusal::HomotopyMemberConstructionFailed {
                            steps,
                            waypoint_index: 0,
                            progress: 0.0,
                            reason,
                        }
                    })?
                    .ok_or(AnchoredContinuationRefusal::HomotopyMemberUnavailable {
                        steps,
                        waypoint_index: 0,
                        progress: 0.0,
                    })?;
                let (inner, warm_start) = correct_labeled_coefficient_mode(
                    &member,
                    self.specs,
                    self.options,
                    self.layout,
                    self.rho,
                    None,
                )
                .map_err(|error| {
                    AnchoredContinuationRefusal::WaypointEvaluationFailed {
                        steps,
                        waypoint_index: 0,
                        reason: error.to_string(),
                    }
                })?;
                let solved = HomotopyZeroMemberTrail {
                    warm_start,
                    log_likelihood: inner.log_likelihood,
                    penalty_value: inner.penalty_value,
                    cycles: inner.cycles,
                    converged: inner.converged,
                };
                // The solve above is what this sweep returns, whether or not it is the
                // one that gets published: a cell already holding a mode keeps it, and
                // this path's `ρ` is one immutable borrow for the path's whole life, so
                // a filled cell that did not answer above cannot arise here.
                if self
                    .zero_member
                    .set(HomotopyZeroMemberWaypoint {
                        mode: AnchorWaypointMode::new(self.rho, solved.warm_start.clone()),
                        log_likelihood: solved.log_likelihood,
                        penalty_value: solved.penalty_value,
                        cycles: solved.cycles,
                        converged: solved.converged,
                    })
                    .is_err()
                {
                    log::trace!(
                        "[2661] the homotopy ladder's zero member was already published for \
                         another rho; this sweep uses the mode it solved"
                    );
                }
                solved
            }
        };
        log::debug!(
            "[OUTER] coefficient-objective homotopy: steps={steps} waypoint=0 \
             progress=0.000000 inner_merit={:.9e} |eta|inf={:.6e} \
             inner(loglik={} penalty={} cycles={} converged={}) \
             (zero member, solved once per ladder)",
            -solved.log_likelihood + solved.penalty_value,
            waypoint_eta_sup_norm(self.specs, &solved.warm_start),
            solved.log_likelihood,
            solved.penalty_value,
            solved.cycles,
            solved.converged,
        );
        Ok(solved.warm_start)
    }
}

/// One zero-member waypoint's mode and the values its trail line reports, as the sweep
/// returns them whether it solved them or read them.
struct HomotopyZeroMemberTrail {
    warm_start: ConstrainedWarmStart,
    log_likelihood: f64,
    penalty_value: f64,
    cycles: usize,
    converged: bool,
}

impl<F: CustomFamily + Clone + Send + Sync + 'static> RefinedContinuationPath
    for CoefficientObjectiveHomotopyPath<'_, F>
{
    fn sweep(&self, steps: usize) -> Result<SweptEndpoint, AnchoredContinuationRefusal> {
        let mut carried: Option<ConstrainedWarmStart> = None;
        for step in 0..=steps {
            let progress = step as f64 / steps as f64;
            // Step 0 corrects the zero member at `ρ` from a cold start, the same
            // computation in every sweep, so it runs once per ladder
            // ([`HomotopyZeroMemberWaypoint`]). It is always interior: the ladder starts
            // at `steps = 1` and doubles, so `0 < steps` on every sweep.
            if step == 0 && step < steps {
                carried = Some(self.zero_member_waypoint(steps)?);
                continue;
            }
            let member = if step == steps {
                self.family.clone()
            } else {
                self.family
                    .coefficient_mode_homotopy_member(progress)
                    .map_err(|reason| {
                        AnchoredContinuationRefusal::HomotopyMemberConstructionFailed {
                            steps,
                            waypoint_index: step,
                            progress,
                            reason,
                        }
                    })?
                    .ok_or(AnchoredContinuationRefusal::HomotopyMemberUnavailable {
                        steps,
                        waypoint_index: step,
                        progress,
                    })?
            };
            let (inner, warm_start) = correct_labeled_coefficient_mode(
                &member,
                self.specs,
                self.options,
                self.layout,
                self.rho,
                carried.as_ref(),
            )
            .map_err(|error| {
                AnchoredContinuationRefusal::WaypointEvaluationFailed {
                    steps,
                    waypoint_index: step,
                    reason: error.to_string(),
                }
            })?;
            // The per-waypoint trail. The endpoint discrepancy compares two
            // sweeps at their LAST waypoint only, so a path that changed branch
            // partway is indistinguishable from one that landed differently by
            // accumulation. `|eta|inf` is the coordinate the discrepancy is
            // taken in, so the two readings are the same instrument.
            log::debug!(
                "[OUTER] coefficient-objective homotopy: steps={steps} waypoint={step} \
                 progress={progress:.6} inner_merit={:.9e} |eta|inf={:.6e} \
                 inner(loglik={} penalty={} cycles={} converged={})",
                -inner.log_likelihood + inner.penalty_value,
                waypoint_eta_sup_norm(self.specs, &warm_start),
                inner.log_likelihood,
                inner.penalty_value,
                inner.cycles,
                inner.converged,
            );
            if step < steps {
                carried = Some(warm_start);
                continue;
            }
            let eval = outerobjective_from_coefficient_mode_labeled(
                &member,
                self.specs,
                self.options,
                self.layout,
                self.rho,
                self.rho_prior,
                inner,
                EvalMode::ValueOnly,
            )
            .map_err(|error| {
                AnchoredContinuationRefusal::WaypointEvaluationFailed {
                    steps,
                    waypoint_index: step,
                    reason: error.to_string(),
                }
            })?;
            if !eval.inner_converged || !eval.objective.is_finite() {
                return Err(AnchoredContinuationRefusal::WaypointNotCertified {
                    steps,
                    waypoint_index: step,
                    inner_converged: eval.inner_converged,
                    objective: eval.objective,
                });
            }
            return Ok(SweptEndpoint {
                warm_start: eval.warm_start,
                criterion_value: eval.objective,
            });
        }
        Err(AnchoredContinuationRefusal::EmptySweep { steps })
    }

    fn resolves_steps(&self, refined_steps: usize) -> bool {
        1.0 / refined_steps as f64 > f64::EPSILON
    }

    fn endpoint_discrepancy(
        &self,
        steps: usize,
        coarser: &ConstrainedWarmStart,
        finer: &ConstrainedWarmStart,
    ) -> Result<f64, AnchoredContinuationRefusal> {
        coefficient_objective_endpoint_discrepancy(steps, self.specs, coarser, finer)
    }

    fn label(&self) -> &'static str {
        "coefficient-objective"
    }

    fn observation_count(&self) -> usize {
        criterion_observation_count(self.specs)
    }
}

/// Compare two coefficient modes in the coordinates the model objective can
/// observe: fitted linear predictors plus the cached likelihood and penalty
/// values at the common target family/rho.
///
/// Raw coefficient distance is not invariant to basis scaling and treats drift
/// along a design-null or nearly-null direction as a different mode even when
/// the family and penalty see the same fitted function. That is exactly the
/// quasi-separated multinomial geometry for which the Jeffreys homotopy is
/// needed. The solver design (including stacked multi-channel designs) is the
/// authoritative map from coefficients to family state, while the cached
/// likelihood/penalty pair catches any objective-relevant penalty motion not
/// visible in eta.
/// `‖η‖∞` over every block of a waypoint, in the same linear-predictor
/// coordinates [`coefficient_objective_endpoint_discrepancy`] compares. Purely
/// diagnostic; a block whose design cannot be applied contributes nothing rather
/// than turning a log line into a failure.
fn waypoint_eta_sup_norm(specs: &[ParameterBlockSpec], warm: &ConstrainedWarmStart) -> f64 {
    let mut worst = 0.0_f64;
    for (beta, spec) in warm.block_beta.iter().zip(specs.iter()) {
        if beta.len() != spec.solver_design().ncols() {
            continue;
        }
        let eta = spec.solver_design().matrixvectormultiply(beta) + spec.solver_offset();
        for value in eta.iter() {
            worst = worst.max(value.abs());
        }
    }
    worst
}

fn coefficient_objective_endpoint_discrepancy(
    steps: usize,
    specs: &[ParameterBlockSpec],
    coarser: &ConstrainedWarmStart,
    finer: &ConstrainedWarmStart,
) -> Result<f64, AnchoredContinuationRefusal> {
    if coarser.block_beta.len() != finer.block_beta.len() {
        return Err(AnchoredContinuationRefusal::EndpointBlockCountMismatch {
            steps,
            coarser_blocks: coarser.block_beta.len(),
            finer_blocks: finer.block_beta.len(),
        });
    }
    if coarser.block_beta.len() != specs.len() {
        return Err(AnchoredContinuationRefusal::EndpointBlockCountMismatch {
            steps,
            coarser_blocks: coarser.block_beta.len(),
            finer_blocks: specs.len(),
        });
    }
    let mut worst = 0.0_f64;
    for (block_index, ((a, b), spec)) in coarser
        .block_beta
        .iter()
        .zip(finer.block_beta.iter())
        .zip(specs.iter())
        .enumerate()
    {
        if a.len() != b.len() {
            return Err(AnchoredContinuationRefusal::EndpointBlockWidthMismatch {
                steps,
                block_index,
                coarser_width: a.len(),
                finer_width: b.len(),
            });
        }
        let eta_a = spec.solver_design().matrixvectormultiply(a) + spec.solver_offset();
        let eta_b = spec.solver_design().matrixvectormultiply(b) + spec.solver_offset();
        for (coordinate_index, (x, y)) in eta_a.iter().zip(eta_b.iter()).enumerate() {
            if !x.is_finite() || !y.is_finite() {
                return Err(AnchoredContinuationRefusal::EndpointCoordinateNotFinite {
                    steps,
                    block_index,
                    coordinate_index,
                    coarser: *x,
                    finer: *y,
                });
            }
            worst = worst.max((x - y).abs() / (1.0 + x.abs().max(y.abs())));
        }
    }
    if let (Some(a), Some(b)) = (&coarser.cached_inner, &finer.cached_inner) {
        for (x, y) in [
            (a.log_likelihood, b.log_likelihood),
            (a.penalty_value, b.penalty_value),
        ] {
            if !x.is_finite() || !y.is_finite() {
                return Err(AnchoredContinuationRefusal::InvalidEndpointDiscrepancy {
                    steps,
                    role: "objective-state",
                    discrepancy: f64::NAN,
                });
            }
            worst = worst.max((x - y).abs() / (1.0 + x.abs().max(y.abs())));
        }
    }
    Ok(worst)
}

/// How far apart two continuation endpoints are, relative to each coefficient's
/// own magnitude.
///
/// The measure is scale-free so it is invariant to the units of a block, and it
/// is compared against the inner solve's own convergence tolerance rather than
/// against a separate constant: two endpoints closer than what the corrector
/// itself resolves are not evidence that the discretization still matters.
/// Endpoints with different structures or non-finite coordinates produce a
/// typed refusal, because they cannot furnish a meaningful discrepancy.
fn continuation_endpoint_discrepancy(
    steps: usize,
    coarser: &ConstrainedWarmStart,
    finer: &ConstrainedWarmStart,
) -> Result<f64, AnchoredContinuationRefusal> {
    if coarser.block_beta.len() != finer.block_beta.len() {
        return Err(AnchoredContinuationRefusal::EndpointBlockCountMismatch {
            steps,
            coarser_blocks: coarser.block_beta.len(),
            finer_blocks: finer.block_beta.len(),
        });
    }
    let mut worst = 0.0_f64;
    for (block_index, (a, b)) in coarser
        .block_beta
        .iter()
        .zip(finer.block_beta.iter())
        .enumerate()
    {
        if a.len() != b.len() {
            return Err(AnchoredContinuationRefusal::EndpointBlockWidthMismatch {
                steps,
                block_index,
                coarser_width: a.len(),
                finer_width: b.len(),
            });
        }
        for (coordinate_index, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            if !x.is_finite() || !y.is_finite() {
                return Err(AnchoredContinuationRefusal::EndpointCoordinateNotFinite {
                    steps,
                    block_index,
                    coordinate_index,
                    coarser: *x,
                    finer: *y,
                });
            }
            worst = worst.max((x - y).abs() / (1.0 + x.abs().max(y.abs())));
        }
    }
    Ok(worst)
}

/// Whether a `steps`-way uniform split of the continuation path is still
/// resolvable in floating point.
///
/// Once a step is smaller than the spacing of the ρ values it separates, the
/// waypoints collapse onto each other and refining further cannot change the
/// endpoint — the loop must stop rather than spin.
fn continuation_path_resolves_steps(
    rho_anchor: &Array1<f64>,
    rho_target: &Array1<f64>,
    steps: usize,
) -> bool {
    rho_anchor
        .iter()
        .zip(rho_target.iter())
        .any(|(anchor, target)| {
            let span = (target - anchor).abs();
            let scale = anchor.abs().max(target.abs()).max(1.0);
            span / steps as f64 > f64::EPSILON * scale
        })
}
