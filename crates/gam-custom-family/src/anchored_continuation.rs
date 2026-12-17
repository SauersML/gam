//! The coefficient mode the outer search starts from, for a nonconvex inner objective (#2366).
//!
//! The criterion is profiled: `V(ρ) = ℓ_p(θ̂(ρ), ρ)` with `θ̂(ρ) ∈ argmin_θ ℓ_p(θ, ρ)`. It is
//! a function of ρ only where that argmin is one point, or where a rule picks one. A link
//! wiggle, an I-spline cone or a nonlinear warp can leave several modes. Without a rule the
//! same data fit differently depending on cache state (#2363), the gradient describes one
//! branch while the values walk another (#2349, #1561, #2298), and `‖Pg‖` stalls at the gap
//! between the branches.
//!
//! The rule: `θ̂(ρ)` is the endpoint of a continuation that starts where the mode is unique, so
//! that the caller's coefficients cannot choose it. The usual start is the most smoothed point
//! `ρ_A` of [`resolvability_rho_domain`], where every penalized term has collapsed onto its
//! penalty null space, and the path is `ρ_A + t (ρ − ρ_A)`. A family with a homotopy of its own
//! starts at that homotopy's zero member and keeps ρ. The path is followed in 1, 2, 4, …
//! uniform steps until its endpoint stays on one mode ([`settle_on_one_mode`]). A step can be too
//! long for the solve at its end, so losing the mode refines the path as well. If the path does
//! not settle, the fit keeps the start it had and records why.

use super::*;
use std::borrow::Cow;

/// How many consecutive refinements must agree before their endpoint is the path's.
///
/// One is not enough: two coarse sweeps can jump to the same wrong branch. A measured path
/// (#2612) agreed to 9e-7 between 2 and 4 steps, then moved by 6e-2 at 8.
const REQUIRED_AGREEMENTS: usize = 2;

/// The refinements a path may spend. Each doubles the solves, so a path costs at most
/// `1 + 2 + 4 + 8 + 16 = 31` of them after its start (#2661).
pub(crate) const MAX_REFINEMENTS: usize = 4;

#[derive(Debug)]
pub(crate) enum AnchoredContinuationRefusal {
    WaypointFailed {
        steps: usize,
        waypoint: usize,
        cause: CustomFamilyError,
    },
    /// The endpoint kept moving between modes. `trail` holds the steps, `endpoint_discrepancy`
    /// and the change of the criterion for each refinement.
    NotSettled {
        resolution: f64,
        trail: Vec<(usize, f64, f64)>,
    },
}

impl std::fmt::Display for AnchoredContinuationRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::WaypointFailed {
                steps,
                waypoint,
                cause,
            } => write!(f, "waypoint {waypoint} of {steps} failed: {cause}"),
            Self::NotSettled { resolution, trail } => write!(
                f,
                "the continuation did not settle on one mode: no {REQUIRED_AGREEMENTS} \
                 consecutive refinements agreed on the criterion within {resolution:.3e}; \
                 (steps, change of the predictors, change of the criterion): {trail:?}"
            ),
        }
    }
}

/// The mode a path settled on.
pub(crate) struct ContinuationSeed {
    pub(crate) warm_start: ConstrainedWarmStart,
    pub(crate) steps: usize,
    /// The largest change of a linear predictor in the last refinement, relative to its size.
    pub(crate) endpoint_discrepancy: f64,
}

/// Where one sweep along a path ended.
pub(crate) struct SweptEndpoint {
    pub(crate) warm_start: ConstrainedWarmStart,
    /// The linear predictors of every block.
    pub(crate) predictors: Vec<f64>,
    pub(crate) criterion: f64,
}

/// Follow a path in 1, 2, 4, … steps until its endpoint stays on one mode.
///
/// Every endpoint is an exact mode of the same objective, so a refinement does not shrink an
/// error: it can change which mode the path reaches, and there is no rate to observe. Two
/// endpoints are the same mode when the search that starts there cannot tell their criterion
/// values apart, at its own resolution `1/(2n)` (#2954). The coefficients cannot decide it: a
/// nearly flat direction leaves them poorly determined at a mode whose criterion is well
/// determined (#2612).
///
/// A sweep that loses the mode on its way says nothing against a finer one: the first is a jump
/// from the start to the target, the hardest solve of all. The agreements are counted afresh
/// after it. Any other failure ends the walk.
pub(crate) fn settle_on_one_mode(
    observations: usize,
    max_refinements: usize,
    mut sweep: impl FnMut(usize) -> Result<SweptEndpoint, AnchoredContinuationRefusal>,
) -> Result<ContinuationSeed, AnchoredContinuationRefusal> {
    let resolution = 0.5 / observations as f64;
    let mut trail = Vec::with_capacity(max_refinements);
    let mut agreements = 0;
    let mut coarser: Option<SweptEndpoint> = None;
    for refinement in 0..=max_refinements {
        let steps = 1usize << refinement;
        let endpoint = match sweep(steps) {
            Ok(endpoint) => endpoint,
            Err(AnchoredContinuationRefusal::WaypointFailed { waypoint, cause, .. })
                if refinement < max_refinements && cause.is_trial_point_infeasible() =>
            {
                log::debug!("[OUTER] no mode at waypoint {waypoint} of {steps}: {cause}");
                (coarser, agreements) = (None, 0);
                continue;
            }
            Err(refusal) => return Err(refusal),
        };
        if let Some(coarser) = &coarser {
            let endpoint_discrepancy = coarser
                .predictors
                .iter()
                .zip(&endpoint.predictors)
                .map(|(x, y)| (x - y).abs() / (1.0 + x.abs().max(y.abs())))
                .fold(0.0_f64, f64::max);
            let change = (coarser.criterion - endpoint.criterion).abs();
            trail.push((steps, endpoint_discrepancy, change));
            agreements = if change <= resolution { agreements + 1 } else { 0 };
            if agreements == REQUIRED_AGREEMENTS {
                log::debug!("[OUTER] the continuation settled: {trail:?}");
                return Ok(ContinuationSeed {
                    warm_start: endpoint.warm_start,
                    steps,
                    endpoint_discrepancy,
                });
            }
        }
        coarser = Some(endpoint);
    }
    Err(AnchoredContinuationRefusal::NotSettled { resolution, trail })
}

/// The number of observations the criterion sums over: the rows every block shares.
pub(crate) fn criterion_observation_count(specs: &[ParameterBlockSpec]) -> usize {
    specs.first().map_or(0, |spec| spec.design.nrows())
}

/// A path to the family's own objective at `rho`.
struct ContinuationPath<'a, F> {
    family: &'a F,
    specs: &'a [ParameterBlockSpec],
    options: &'a BlockwiseFitOptions,
    layout: &'a PenaltyLabelLayout,
    rho_prior: &'a gam_problem::RhoPrior,
    /// The start of a path in ρ, or `None` for a path along the family's homotopy at `rho`.
    rho_anchor: Option<&'a Array1<f64>>,
    rho: &'a Array1<f64>,
}

impl<F: CustomFamily + Clone + Send + Sync + 'static> ContinuationPath<'_, F> {
    /// Solve the start once, from the caller's coefficients, and follow the path from its mode.
    fn follow(
        &self,
        family: &F,
        rho: &Array1<f64>,
    ) -> Result<ContinuationSeed, AnchoredContinuationRefusal> {
        let (_, start) = self
            .correct(family, rho, None)
            .map_err(|cause| AnchoredContinuationRefusal::WaypointFailed {
                steps: 1,
                waypoint: 0,
                cause,
            })?;
        settle_on_one_mode(
            criterion_observation_count(self.specs),
            MAX_REFINEMENTS,
            |steps| self.sweep(steps, &start),
        )
    }

    /// Correct the mode at each of `steps` waypoints, each from the one before it.
    fn sweep(
        &self,
        steps: usize,
        start: &ConstrainedWarmStart,
    ) -> Result<SweptEndpoint, AnchoredContinuationRefusal> {
        let failed = |waypoint, cause| AnchoredContinuationRefusal::WaypointFailed {
            steps,
            waypoint,
            cause,
        };
        let mut carried = Cow::Borrowed(start);
        for step in 1..steps {
            let (_, mode) = self
                .waypoint(step as f64 / steps as f64)
                .and_then(|(family, rho)| self.correct(&family, &rho, Some(&carried)))
                .map_err(|cause| failed(step, cause))?;
            carried = Cow::Owned(mode);
        }
        let eval = self
            .correct(self.family, self.rho, Some(&carried))
            .and_then(|(inner, _)| {
                outerobjective_from_coefficient_mode_labeled(
                    self.family,
                    self.specs,
                    self.options,
                    self.layout,
                    self.rho,
                    self.rho_prior,
                    inner,
                    EvalMode::ValueOnly,
                )
            })
            .map_err(|cause| failed(steps, cause))?;
        if !eval.inner_converged || !eval.objective.is_finite() {
            return Err(failed(
                steps,
                CustomFamilyError::trial_point(format!(
                    "the criterion there is {}",
                    eval.objective
                )),
            ));
        }
        let predictors = self
            .specs
            .iter()
            .zip(&eval.warm_start.block_beta)
            .flat_map(|(spec, beta)| {
                spec.solver_design().matrixvectormultiply(beta) + spec.solver_offset()
            })
            .collect();
        Ok(SweptEndpoint {
            warm_start: eval.warm_start,
            predictors,
            criterion: eval.objective,
        })
    }

    /// The objective at `t ∈ (0, 1)` of the path.
    fn waypoint(&self, t: f64) -> Result<(Cow<'_, F>, Cow<'_, Array1<f64>>), CustomFamilyError> {
        if let Some(anchor) = self.rho_anchor {
            let rho = anchor + &((self.rho - anchor) * t);
            return Ok((Cow::Borrowed(self.family), Cow::Owned(rho)));
        }
        let member = self
            .family
            .coefficient_mode_homotopy_member(t)?
            .ok_or_else(|| format!("the family's homotopy has no member at {t}"))?;
        Ok((Cow::Owned(member), Cow::Borrowed(self.rho)))
    }

    fn correct(
        &self,
        family: &F,
        rho: &Array1<f64>,
        start: Option<&ConstrainedWarmStart>,
    ) -> Result<(BlockwiseInnerResult, ConstrainedWarmStart), CustomFamilyError> {
        correct_labeled_mode(family, self.specs, self.options, self.layout, rho, start)
    }
}

/// The mode at `rho` on the path from the most smoothed point `rho_anchor`.
pub(crate) fn anchored_continuation_seed<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    layout: &PenaltyLabelLayout,
    rho_prior: &gam_problem::RhoPrior,
    rho_anchor: &Array1<f64>,
    rho: &Array1<f64>,
) -> Result<ContinuationSeed, AnchoredContinuationRefusal> {
    ContinuationPath {
        family,
        specs,
        options,
        layout,
        rho_prior,
        rho_anchor: Some(rho_anchor),
        rho,
    }
    .follow(family, rho_anchor)
}

/// The mode at `rho` on the path along the family's own homotopy, if it has one.
pub(crate) fn coefficient_objective_homotopy_seed<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    layout: &PenaltyLabelLayout,
    rho_prior: &gam_problem::RhoPrior,
    rho: &Array1<f64>,
) -> Result<Option<ContinuationSeed>, AnchoredContinuationRefusal> {
    let zero = family
        .coefficient_mode_homotopy_member(0.0)
        .map_err(|reason| AnchoredContinuationRefusal::WaypointFailed {
            steps: 1,
            waypoint: 0,
            cause: reason.into(),
        })?;
    let Some(zero) = zero else {
        return Ok(None);
    };
    ContinuationPath {
        family,
        specs,
        options,
        layout,
        rho_prior,
        rho_anchor: None,
        rho,
    }
    .follow(&zero, rho)
    .map(Some)
}
