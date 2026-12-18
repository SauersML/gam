//! Why no start of the outer search was usable.
//!
//! [`StartupStats`] counts the refused starts by the category of their [`InnerFailure`], and
//! [`format_no_seeds_passed`] prints the counts beside every start's own reason. Errors with a type
//! are read by it; text is classified only where a producer gave nothing else.

use std::fmt::Write;

use crate::inner_status::{InnerFailure, classify_estimation_error, classify_inner_error};
use gam_problem::EstimationError;
use opt::ObjectiveEvalError;

/// Records one failed seed candidate along with its structured failure
/// classification, the validation phase tag that produced it, and the
/// 0-based seed index in the candidate list.
#[derive(Clone, Debug)]
pub(crate) struct SeedRejection {
    pub seed_idx: usize,
    pub phase: &'static str,
    pub failure: InnerFailure,
}

impl SeedRejection {
    /// Preserve an objective producer's typed source before any orchestration
    /// layer renders it. `into_objective_error` attaches the originating
    /// [`EstimationError`], so a custom-family
    /// `InnerSolveNotConverged` reaches startup accounting with every terminal
    /// field intact.
    pub(crate) fn from_objective_error(
        seed_idx: usize,
        phase: &'static str,
        error: &ObjectiveEvalError,
    ) -> Self {
        let message = error.message().to_string();
        let failure = error
            .downcast_ref::<EstimationError>()
            .map(|source| classify_estimation_error(source, message.clone()))
            .unwrap_or_else(|| classify_inner_error(message));
        Self {
            seed_idx,
            phase,
            failure,
        }
    }

    /// Preserve a direct engine error at rejection sites that do not cross the
    /// `opt` objective boundary.
    pub(crate) fn from_estimation_error(
        seed_idx: usize,
        phase: &'static str,
        error: &EstimationError,
    ) -> Self {
        Self {
            seed_idx,
            phase,
            failure: classify_estimation_error(error, error.to_string()),
        }
    }
}

/// Per-category counters built from a collection of [`SeedRejection`].
/// All counts are honest: `screened`, `exact_validated`, and
/// `solver_started` are populated by the seed loop directly; the
/// rejection categories are summed from the `InnerFailure` variants.
#[derive(Clone, Debug, Default)]
pub(crate) struct StartupStats {
    pub generated: usize,
    pub screened: usize,
    pub exact_validated: usize,
    pub solver_started: usize,
    pub rejected_by_identifiability: usize,
    pub rejected_by_domain: usize,
    pub rejected_by_nonconvergence: usize,
    pub rejected_by_budget: usize,
    pub rejected_other: usize,
}

impl StartupStats {
    pub(crate) fn from_rejections(
        generated: usize,
        screened: usize,
        exact_validated: usize,
        solver_started: usize,
        rejections: &[SeedRejection],
    ) -> Self {
        let mut stats = Self {
            generated,
            screened,
            exact_validated,
            solver_started,
            ..Self::default()
        };
        for rej in rejections {
            match &rej.failure {
                InnerFailure::InnerSolveNotConverged { .. } => {
                    stats.rejected_by_nonconvergence += 1
                }
                InnerFailure::LikelihoodFailure(_) => stats.rejected_by_domain += 1,
                InnerFailure::BudgetExhausted { .. } | InnerFailure::TrustRegionFloor { .. } => {
                    stats.rejected_by_budget += 1
                }
                InnerFailure::IdentifiabilityFailure { .. } => stats.rejected_by_identifiability += 1,
                // `Other` means that `classify_inner_error` could not name a cause. It is counted
                // as unclassified: a bucket with a cause, chosen from a substring of the message,
                // would be a wrong label (gam#2651).
                InnerFailure::Other(_) => stats.rejected_other += 1,
            }
        }
        stats
    }

    pub(crate) fn total_rejected(&self) -> usize {
        self.rejected_by_identifiability
            + self.rejected_by_domain
            + self.rejected_by_nonconvergence
            + self.rejected_by_budget
            + self.rejected_other
    }
}

/// One line naming the stage that failed, when the counters say it unambiguously.
///
/// "No candidate seeds passed outer startup validation" points a reader at the generation of seeds,
/// the stage that reported the failure and often not the one that caused it. This speaks only when
/// every seed survived to the same stage, none reached the solver, every rejection fell in one
/// category and every seed gives the same reason. Otherwise it says nothing: a summary that guesses
/// is worse than none.
fn uniform_failure_attribution(stats: &StartupStats, rejections: &[SeedRejection]) -> Option<String> {
    if stats.generated == 0 || stats.solver_started > 0 {
        return None;
    }
    // Exactly one non-empty rejection category, holding every rejection.
    let categories: [(&str, usize); 5] = [
        ("identifiability", stats.rejected_by_identifiability),
        ("domain", stats.rejected_by_domain),
        ("non-convergence", stats.rejected_by_nonconvergence),
        ("budget", stats.rejected_by_budget),
        ("other", stats.rejected_other),
    ];
    let mut only: Option<(&str, usize)> = None;
    for (name, count) in categories {
        if count == 0 {
            continue;
        }
        if only.is_some() {
            return None;
        }
        only = Some((name, count));
    }
    let (category, count) = only?;
    if count != stats.total_rejected() {
        return None;
    }
    // Every per-seed reason identical, and every seed accounted for.
    let first = rejections.first()?;
    let reason = first.failure.message();
    if rejections.len() != count
        || rejections.iter().any(|r| r.failure.message() != reason)
    {
        return None;
    }
    // How far the seeds got before the uniform rejection.
    let reached = if stats.exact_validated == stats.generated {
        "generated, screened and exact-validated"
    } else if stats.screened == stats.generated {
        "generated and screened"
    } else {
        "generated"
    };
    Some(format!(
        "attribution: this is NOT a seeding failure. All {} candidate seeds were {}, \
         none reached the solver, and all {count} were rejected in the {category} phase for \
         the SAME reason: {reason}. Look there, not at seed generation.",
        stats.generated, reached,
    ))
}

/// Format the structured "no candidate seeds passed outer startup
/// validation" payload. Returns a single multi-line `String` because
/// `EstimationError::RemlOptimizationFailed` carries a single message
/// field.
pub(crate) fn format_no_seeds_passed(
    context: &str,
    stats: &StartupStats,
    rejections: &[SeedRejection],
) -> String {
    let mut out = String::new();
    writeln!(
        &mut out,
        "no candidate seeds passed outer startup validation ({context}):"
    )
    .expect("writing to String cannot fail");
    writeln!(
        &mut out,
        "  generated={}, screened={}, exact_validated={}, solver_started={}",
        stats.generated, stats.screened, stats.exact_validated, stats.solver_started,
    )
    .expect("writing to String cannot fail");
    writeln!(
        &mut out,
        "  rejection breakdown: rejected_by_identifiability={}, rejected_by_domain={}, \
         rejected_by_nonconvergence={}, rejected_by_budget={}, rejected_other={} (total={})",
        stats.rejected_by_identifiability,
        stats.rejected_by_domain,
        stats.rejected_by_nonconvergence,
        stats.rejected_by_budget,
        stats.rejected_other,
        stats.total_rejected(),
    )
    .expect("writing to String cannot fail");
    if let Some(attribution) = uniform_failure_attribution(stats, rejections) {
        writeln!(&mut out, "  {attribution}").expect("writing to String cannot fail");
    }
    if !rejections.is_empty() {
        writeln!(&mut out, "  per-seed reasons:").expect("writing to String cannot fail");
        for rej in rejections {
            writeln!(
                &mut out,
                "    seed {} ({}): {}",
                rej.seed_idx,
                rej.phase,
                rej.failure.message(),
            )
            .expect("writing to String cannot fail");
        }
    }
    // Trim the trailing newline so the message embeds cleanly inside
    // `EstimationError::RemlOptimizationFailed("...")`.
    while out.ends_with('\n') {
        out.pop();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    impl SeedRejection {
        /// A rejection known only by its prose.
        fn from_message(seed_idx: usize, phase: &'static str, message: String) -> Self {
            Self {
                seed_idx,
                phase,
                failure: classify_inner_error(message),
            }
        }
    }

    /// The refusal names its counters, the category and every start's own reason.
    #[test]
    fn an_identifiability_refusal_is_counted_and_keeps_its_reasons() {
        let refused = |seed_idx, block: &str| {
            SeedRejection::from_message(
                seed_idx,
                "validation",
                format!("identifiability audit: 2 block(s), rank 3 of 4 columns; {block} is aliased"),
            )
        };
        let rejections = vec![refused(0, "marginal"), refused(1, "slope")];
        let stats = StartupStats::from_rejections(5, 5, 2, 0, &rejections);
        assert_eq!(stats.rejected_by_identifiability, 2);
        assert_eq!(stats.total_rejected(), 2);
        let rendered = format_no_seeds_passed("custom family", &stats, &rejections);
        for expected in [
            "generated=5",
            "exact_validated=2",
            "solver_started=0",
            "rejected_by_identifiability=2",
            "seed 0 (validation): identifiability audit",
            "slope is aliased",
        ] {
            assert!(rendered.contains(expected), "{expected:?} is missing from\n{rendered}");
        }
    }

    /// gam#2651: a joint-Newton non-convergence must not be counted under a
    /// bucket that names a cause it cannot know. The message is the real one —
    /// `InnerConvergenceTerminalState::JointNewton`'s Display renders the field
    /// NAME `step_inf=`, which is what the deleted `rejected_by_objective`
    /// substring test matched on every such refusal.
    #[test]
    fn joint_newton_non_convergence_is_unclassified_not_an_objective_failure_2651() {
        // Verbatim shape of the refusal, from the binomial location-scale
        // wiggle spatial fixture at origin/main.
        let message = "custom-family inner solve did not converge after 48 cycle(s)             [joint-Newton terminal cycle 47: stationarity_residual=6.950377e-1             (tol=1.677281e-11), step_inf=1.734422e0 (tol=1.026406e-10),             resolvable_negative_curvature=false, best_stationarity_residual=8.095899e-3             (last improved 4 cycle(s) before this one)]"
            .to_string();

        // The trap must still be present in the input, or this test proves
        // nothing about the classification that has to survive it.
        assert!(
            message.contains("inf"),
            "fixture must still carry the `inf` substring the old test matched;              if the terminal-state field names changed, re-derive this fixture              from a real refusal rather than deleting the assertion"
        );
        assert!(
            !message.contains("non-finite") && !message.contains("NaN"),
            "fixture must NOT claim a non-finite quantity: the point is that a              finite-beta, finite-objective refusal was being counted as one"
        );

        let rejection = SeedRejection::from_message(0, "validation", message);
        assert!(
            matches!(rejection.failure, InnerFailure::Other(_)),
            "a non-convergence with no budget/floor/cert/domain sentinel is              unclassified, got {:?}",
            rejection.failure
        );

        let stats = StartupStats::from_rejections(4, 4, 4, 0, &[rejection]);
        assert_eq!(
            stats.rejected_other, 1,
            "an unclassified refusal belongs in `rejected_other`"
        );
        assert_eq!(
            stats.rejected_by_domain, 0,
            "nothing here reported a domain failure"
        );
        assert_eq!(
            stats.rejected_by_identifiability, 0,
            "no certificate refusal was produced"
        );
        assert_eq!(
            stats.rejected_by_budget, 0,
            "no budget was reported exhausted"
        );
        assert_eq!(stats.total_rejected(), 1);

        // The rendered breakdown must not offer a bucket with no producer.
        let rendered = format_no_seeds_passed(
            "custom family",
            &StartupStats::from_rejections(4, 4, 4, 0, &[]),
            &[],
        );
        assert!(
            !rendered.contains("rejected_by_objective"),
            "the breakdown must not print a bucket nothing can correctly produce, got:
{rendered}"
        );
    }

    /// Non-vacuity for the above: a refusal that genuinely reports a non-finite
    /// quantity is still counted, and still counted as a DOMAIN failure — the
    /// bucket a non-finite objective has always belonged in.
    #[test]
    fn genuinely_non_finite_refusal_is_still_counted_as_domain_2651() {
        let rejection = SeedRejection::from_message(
            0,
            "validation",
            "custom-family objective returned a non-finite cost at the seed".to_string(),
        );
        assert!(
            matches!(rejection.failure, InnerFailure::LikelihoodFailure(_)),
            "a non-finite report is a likelihood/domain failure, got {:?}",
            rejection.failure
        );
        let stats = StartupStats::from_rejections(1, 1, 1, 0, &[rejection]);
        assert_eq!(
            stats.rejected_by_domain, 1,
            "a real non-finite failure must still be counted"
        );
        assert_eq!(
            stats.rejected_other, 0,
            "and must not fall through to unclassified"
        );
        assert_eq!(stats.total_rejected(), 1);
    }

    #[test]
    fn objective_boundary_preserves_typed_joint_newton_terminal_state_2658() {
        let terminal = gam_problem::InnerConvergenceTerminalState::JointNewton {
            cycle: 47,
            stationarity_residual: 6.950377e-1,
            residual_tol: 1.677281e-11,
            // Consistent with the tol above: `tol = 1e-11 · (1 + scale)`.
            stationarity_scale: 0.677281,
            step_inf: 1.734422,
            step_tol: 1.026406e-10,
            resolvable_negative_curvature: false,
            best_stationarity_residual: 8.095899e-3,
            cycles_since_best_residual: 4,
            termination_reason: gam_problem::JointNewtonTerminalReason::CycleBudget,
        };
        let source =
            EstimationError::CustomFamily(gam_problem::CustomFamilyError::InnerSolveNotConverged {
                cycles: 48,
                terminal: Some(terminal.clone()),
                kkt_residual: Some(6.950377e-1),
                kkt_tol: Some(1.677281e-11),
                theta_dim: 7,
                rho_dim: 5,
                psi_dim: 2,
                cycle_budget: None,
                carrying_block: None,
            });
        let objective_error =
            ObjectiveEvalError::recoverable_from(source).with_context("outer eval failed");
        let rejection = SeedRejection::from_objective_error(3, "validation", &objective_error);

        match &rejection.failure {
            InnerFailure::InnerSolveNotConverged { message } => {
                assert!(message.starts_with("outer eval failed:"));
            }
            other => panic!("typed refusal was reclassified: {other:?}"),
        }

        let stats = StartupStats::from_rejections(4, 4, 4, 0, &[rejection.clone()]);
        assert_eq!(stats.rejected_by_nonconvergence, 1);
        assert_eq!(stats.rejected_by_budget, 0);
        assert_eq!(stats.rejected_other, 0);
        assert_eq!(stats.total_rejected(), 1);
    }

    /// Reproduces the exact shape measured in
    /// `bench/gha_results/python-contracts/py1512_junit.xml` (CI run
    /// 33941725421) for the six `test_sae_manifold_regularizer_noops_issue_240`
    /// tests: 13 generated, 13 screened, 13 exact-validated, 0 reaching the
    /// solver, all 13 rejected in the domain phase with one identical reason.
    #[test]
    fn a_uniform_non_seeding_failure_is_attributed_to_the_stage_that_caused_it() {
        let reason = "outer eval failed: objective returned a non-finite cost";
        let rejections: Vec<SeedRejection> = (0..13)
            .map(|i| {
                SeedRejection::from_message(i, "validation", reason.to_string())
            })
            .collect();
        let stats = StartupStats::from_rejections(13, 13, 13, 0, &rejections);
        assert_eq!(
            stats.rejected_by_domain, 13,
            "fixture must place every rejection in one category"
        );

        let rendered = format_no_seeds_passed("SAE manifold", &stats, &rejections);
        assert!(
            rendered.contains("NOT a seeding failure"),
            "a run where every seed was exact-validated and none reached the solver must say so \
             instead of leaving the reader with a headline that names seed generation:\n{rendered}"
        );
        assert!(
            rendered.contains("generated, screened and exact-validated"),
            "the attribution must say HOW FAR the seeds got, not merely that seeding is innocent:\n{rendered}"
        );
        assert!(
            rendered.contains(reason),
            "the attribution must carry the shared reason so the reader has the next question \
             without scrolling:\n{rendered}"
        );
    }

    /// Silence is the correct output when the evidence is mixed. A summary that
    /// guesses is worse than one that is absent, and every one of these cases
    /// is a real shape the seed loop produces.
    #[test]
    fn a_mixed_failure_is_not_attributed_at_all() {
        let uniform = "outer eval failed: objective returned a non-finite cost";

        // (a) Two different reasons in the same category.
        let mixed_reasons = vec![
            SeedRejection::from_message(0, "validation", uniform.to_string()),
            SeedRejection::from_message(1, "validation", "a different refusal".to_string()),
        ];
        let stats = StartupStats::from_rejections(2, 2, 2, 0, &mixed_reasons);
        let rendered = format_no_seeds_passed("ctx", &stats, &mixed_reasons);
        assert!(
            !rendered.contains("NOT a seeding failure"),
            "two distinct reasons is not one cause; the attribution must stay silent:\n{rendered}"
        );

        // (b) A seed DID reach the solver, so seeding is not exonerated.
        let started = vec![SeedRejection::from_message(0, "validation", uniform.to_string())];
        let stats = StartupStats::from_rejections(2, 2, 2, 1, &started);
        let rendered = format_no_seeds_passed("ctx", &stats, &started);
        assert!(
            !rendered.contains("NOT a seeding failure"),
            "solver_started > 0 means the pipeline did reach the solver:\n{rendered}"
        );

        // (c) No rejections recorded at all: nothing to attribute.
        let stats = StartupStats::from_rejections(3, 3, 3, 0, &[]);
        let rendered = format_no_seeds_passed("ctx", &stats, &[]);
        assert!(
            !rendered.contains("NOT a seeding failure"),
            "an empty rejection list carries no evidence:\n{rendered}"
        );
    }

    /// The counters and the per-seed list must agree before anything is
    /// concluded from them: a truncated rejection list beside a larger count is
    /// exactly the shape that would let a summary generalise from a prefix.
    #[test]
    fn a_rejection_list_shorter_than_its_count_is_not_attributed() {
        let reason = "outer eval failed: objective returned a non-finite cost";
        let all: Vec<SeedRejection> = (0..5)
            .map(|i| SeedRejection::from_message(i, "validation", reason.to_string()))
            .collect();
        let stats = StartupStats::from_rejections(5, 5, 5, 0, &all);
        assert_eq!(stats.total_rejected(), 5);

        // Same stats, but only the first two rejections survived to the render.
        let rendered = format_no_seeds_passed("ctx", &stats, &all[..2]);
        assert!(
            !rendered.contains("NOT a seeding failure"),
            "2 listed reasons cannot establish that all 5 shared one cause:\n{rendered}"
        );
    }

}
