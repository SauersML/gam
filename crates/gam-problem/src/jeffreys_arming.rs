//! Why a fit armed its Jeffreys/Firth prior (#979), and which refusals prove that it may.

use serde::{Deserialize, Serialize};

use crate::custom_family_error::{
    CustomFamilyError, InnerConvergenceTerminalState, JointNewtonTerminalReason,
};

/// The proof on which a fit armed its Jeffreys/Firth prior (#979).
///
/// A family whose data may be separated or not identify the model fits without the prior first. It
/// arms once, and only when that fit's own refusal proves that the objective has no finite
/// stationary point with positive-definite information on the identified span. Each variant is one
/// such proof, with the numbers the producing solver decided on; no threshold is chosen here.
///
/// Every field is finite, so the evidence survives a saved model's JSON.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum JeffreysArmingEvidence {
    /// The inner joint Newton stopped while it descended a ray that the penalty of `block`
    /// opposes but does not close at the selected strength.
    DescendingRay {
        block: usize,
        /// `ln r`, how much the block's log strengths would have to rise to close it.
        log_strength_ratio: f64,
        /// `∇(−ℓ)·δ` along the accepted step.
        likelihood_slope: f64,
        /// `(λ_b S_b β)·δ` along the accepted step.
        penalty_slope: f64,
        /// The accepted step `δ` in raw joint coefficient order.
        direction: Vec<f64>,
    },
    /// The inner joint Newton stopped while it descended a step along which no block's penalty
    /// rose, so no `rho` bounds it (#4592).
    UnpenalizedStalledRay {
        /// `∇(−ℓ)·δ` over the whole accepted step.
        likelihood_slope: f64,
        /// `(S_λβ)·δ` over the whole accepted step, at most zero.
        penalty_slope: f64,
    },
    /// The penalized Hessian has `nullity` numerical null directions at the last iterate.
    NullPenalizedHessian { nullity: usize },
    /// The inner state became non-finite. Each flag says whether that value was still finite.
    DivergentInnerState {
        residual_finite: bool,
        objective_finite: bool,
        log_likelihood_finite: bool,
    },
    /// A first-order stationary point whose exact penalized Hessian has negative curvature
    /// beyond its resolution.
    StrictSaddle { stationarity_residual: f64 },
    /// The fit certified a constrained mode, but its posterior, truncated to the cone, is
    /// improper: the precision curves down along a feasible direction that leaves the active
    /// face. The counts are the negative inertia of the precision `H`, of the reduced precision
    /// `M` on the constraint normals, and of `ZᵀHZ` on the lineality space. `copositive_minimum`
    /// is `min wᵀMw` over the simplex, where the certificate computed it.
    ImproperConePosterior {
        ambient_negative: usize,
        reduced_negative: usize,
        lineality_negative: usize,
        copositive_minimum: Option<f64>,
    },
    /// The fit certified an unconstrained mode, but its penalized information is singular on
    /// `ker(S_λ)`, the `unreached_dim` directions that no smoothing parameter reaches (#3164):
    /// the smallest eigenvalue there is at or below the numerical zero `information_floor` of the
    /// Jeffreys plan. The Laplace posterior is improper, and the mode is a point on a likelihood
    /// ray where the solve stopped once its decrement fell below the objective's resolution.
    ImproperPenaltyNullPosterior {
        unreached_dim: usize,
        information_min: f64,
        information_floor: f64,
    },
    /// Before the fit: a threshold on one design column separates the binary outcomes, so the
    /// likelihood has no finite maximizer along that column.
    PrefitColumnSeparation {
        column_index: usize,
        threshold: f64,
        positive_above_threshold: bool,
    },
    /// Before the fit: a direction in the design's parametric columns separates the binary
    /// outcomes with this smallest signed margin, so the likelihood has no finite maximizer
    /// along it.
    PrefitLinearSeparation {
        column_indices: Vec<usize>,
        min_signed_margin: f64,
    },
    /// Before a Bernoulli marginal-slope fit: a threshold on the latent score `z` separates the
    /// binary outcomes, so the pooled probit likelihood of `y` on `z` (the rigid pilot) has no
    /// finite mode.
    PrefitLatentScoreSeparation {
        threshold: f64,
        positive_above_threshold: bool,
    },
}

impl JeffreysArmingEvidence {
    /// Why the prior was armed, in one sentence. Every summary of a fit prints this one.
    #[must_use]
    pub fn reason(&self) -> String {
        match self {
            Self::PrefitColumnSeparation {
                column_index,
                threshold,
                positive_above_threshold,
            } => {
                let side = if *positive_above_threshold { "above" } else { "below" };
                format!(
                    "separation: design column {column_index} puts every success {side} \
                     {threshold:.6e}"
                )
            }
            Self::PrefitLatentScoreSeparation {
                threshold,
                positive_above_threshold,
            } => {
                let side = if *positive_above_threshold { "above" } else { "below" };
                format!(
                    "separation: the latent score puts every success {side} {threshold:.6e}"
                )
            }
            Self::PrefitLinearSeparation {
                column_indices,
                min_signed_margin,
            } => format!(
                "separation: a combination of design columns {column_indices:?} separates \
                 the outcomes with margin {min_signed_margin:.3e}"
            ),
            Self::DescendingRay { block, .. } => format!(
                "the likelihood kept improving along a direction block {block}'s penalty \
                 does not close"
            ),
            Self::UnpenalizedStalledRay { .. } => {
                "the likelihood kept improving along a direction no penalty opposes".to_string()
            }
            Self::NullPenalizedHessian { nullity } => format!(
                "the penalized information is singular at the fitted mode (nullity {nullity})"
            ),
            Self::DivergentInnerState { .. } => {
                "the coefficients diverged without the Jeffreys prior".to_string()
            }
            Self::StrictSaddle { .. } => {
                "the fit without the Jeffreys prior stopped at a saddle point".to_string()
            }
            Self::ImproperConePosterior { .. } => {
                "the constrained posterior without the Jeffreys prior is improper".to_string()
            }
            Self::ImproperPenaltyNullPosterior { .. } => {
                "the posterior without the Jeffreys prior is improper along a direction no \
                 penalty reaches"
                    .to_string()
            }
        }
    }
}

impl crate::EstimationError {
    /// The proof of separation in this refusal, or `None`.
    ///
    /// Only the certificates taken before the fit are proofs. A solve that did not converge, a
    /// smoothing strength at its bound or a refused cubature says that the fit did not finish, not
    /// that the likelihood is unbounded, so none of them may switch the estimator. A wrapper is
    /// read through to the error that decided it, a declined plateau to its terminal refusal.
    #[must_use]
    pub fn separation_arming_evidence(&self) -> Option<JeffreysArmingEvidence> {
        match self.innermost_estimation_error() {
            Self::PrefitPerfectSeparationDetected {
                column_index,
                threshold,
                positive_above_threshold,
            } => Some(JeffreysArmingEvidence::PrefitColumnSeparation {
                column_index: *column_index,
                threshold: *threshold,
                positive_above_threshold: *positive_above_threshold,
            }),
            Self::PrefitLinearSeparationDetected {
                min_signed_margin,
                column_indices,
                ..
            } => Some(JeffreysArmingEvidence::PrefitLinearSeparation {
                column_indices: column_indices.clone(),
                min_signed_margin: *min_signed_margin,
            }),
            Self::PrefitLatentScoreSeparationDetected {
                threshold,
                positive_above_threshold,
            } => Some(JeffreysArmingEvidence::PrefitLatentScoreSeparation {
                threshold: *threshold,
                positive_above_threshold: *positive_above_threshold,
            }),
            Self::DominatedCertifiedPlateau {
                terminal_refusal, ..
            } => terminal_refusal.separation_arming_evidence(),
            _ => None,
        }
    }
}

impl CustomFamilyError {
    /// The proof in this refusal, or `None` if it says nothing about the stationary points of the
    /// objective without the prior. The match over the joint-Newton reasons has no wildcard arm,
    /// so whoever adds one has to grade it.
    ///
    /// A refusal of the whole search ([`CustomFamilyError::OuterSmoothingFailed`]) is read through
    /// its `last_refusal`, because the search stepped away from every earlier one (#2943). If that
    /// proves nothing, `search_inner_refusal` is read. The search certified no point at all, and a
    /// ray at one `rho` it visited is evidence about the family's likelihood, which is what the
    /// prior bounds: moving to another `rho` does not undo a separation. A fit that succeeds
    /// cannot be armed this way, since its search returns `Ok`.
    ///
    /// `FitFailure::terminal_inner_refusal`, which picks the refusal a reader is shown, prefers
    /// the two in the opposite order. The fallback keeps a fit from printing a descending ray that
    /// arming did not see (#4566).
    #[must_use]
    pub fn jeffreys_arming_evidence(&self) -> Option<JeffreysArmingEvidence> {
        let Self::InnerSolveNotConverged {
            terminal:
                Some(InnerConvergenceTerminalState::JointNewton {
                    stationarity_residual,
                    resolvable_negative_curvature,
                    termination_reason,
                    ..
                }),
            ..
        } = self
        else {
            return match self {
                Self::OuterSmoothingFailed {
                    last_refusal,
                    search_inner_refusal,
                    ..
                } => last_refusal
                    .as_deref()
                    .and_then(Self::jeffreys_arming_evidence)
                    .or_else(|| {
                        search_inner_refusal
                            .as_deref()
                            .and_then(Self::jeffreys_arming_evidence)
                    }),
                _ => None,
            };
        };
        let evidence = match termination_reason {
            JointNewtonTerminalReason::StalledOnDescendingRay { ray, .. } => {
                Some(JeffreysArmingEvidence::DescendingRay {
                    block: ray.block,
                    log_strength_ratio: ray.log_strength_ratio,
                    likelihood_slope: ray.likelihood_slope,
                    penalty_slope: ray.penalty_slope,
                    direction: ray.direction.to_vec(),
                })
            }
            JointNewtonTerminalReason::StalledOnUnpenalizedRay {
                likelihood_slope,
                penalty_slope,
                ..
            } => Some(JeffreysArmingEvidence::UnpenalizedStalledRay {
                likelihood_slope: *likelihood_slope,
                penalty_slope: *penalty_slope,
            }),
            JointNewtonTerminalReason::NullPenalizedHessian { nullity, .. } => {
                Some(JeffreysArmingEvidence::NullPenalizedHessian { nullity: *nullity })
            }
            JointNewtonTerminalReason::NonFiniteInnerState {
                residual,
                objective,
                log_likelihood,
            } => Some(JeffreysArmingEvidence::DivergentInnerState {
                residual_finite: residual.is_finite(),
                objective_finite: objective.is_finite(),
                log_likelihood_finite: log_likelihood.is_finite(),
            }),
            // These say that the solve did not finish, not that the objective has no finite
            // stationary point.
            JointNewtonTerminalReason::CycleBudget
            | JointNewtonTerminalReason::FullyRejectedAtTrustRegionFloor { .. }
            | JointNewtonTerminalReason::SlowGeometricRate { .. }
            | JointNewtonTerminalReason::ResidualNotContracting { .. }
            | JointNewtonTerminalReason::NonFiniteCurvature { .. } => None,
        };
        evidence.or_else(|| {
            resolvable_negative_curvature.then_some(JeffreysArmingEvidence::StrictSaddle {
                stationarity_residual: *stationarity_residual,
            })
        })
    }

    /// Rewrite the descending ray in this refusal, or in both refusals of a whole search (#2943).
    /// A refusal without a ray stays.
    ///
    /// The inner solve states its ray in reduced coefficients and one strength per penalty.
    /// Whoever passes the refusal on restates it in the coordinates of the reader (#979).
    pub fn restate_descending_ray(
        &mut self,
        restate: &dyn Fn(&mut crate::custom_family_error::RayRestoration),
    ) {
        if let Self::OuterSmoothingFailed {
            last_refusal,
            search_inner_refusal,
            ..
        } = self
        {
            for refusal in [last_refusal, search_inner_refusal].into_iter().flatten() {
                refusal.restate_descending_ray(restate);
            }
        }
        if let Self::InnerSolveNotConverged {
            terminal:
                Some(InnerConvergenceTerminalState::JointNewton {
                    termination_reason:
                        JointNewtonTerminalReason::StalledOnDescendingRay { ray, .. },
                    ..
                }),
            ..
        } = self
        {
            restate(ray);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::custom_family_error::RayRestoration;

    fn joint_newton_refusal(
        termination_reason: JointNewtonTerminalReason,
        resolvable_negative_curvature: bool,
    ) -> CustomFamilyError {
        CustomFamilyError::InnerSolveNotConverged {
            cycles: 9,
            terminal: Some(InnerConvergenceTerminalState::JointNewton {
                cycle: 8,
                stationarity_residual: 2.5e-2,
                residual_tol: 1.0e-6,
                stationarity_scale: 1.0,
                step_inf: 1.0e-2,
                step_tol: 1.0e-8,
                resolvable_negative_curvature,
                best_stationarity_residual: 2.5e-2,
                cycles_since_best_residual: 0,
                termination_reason,
            }),
            kkt_residual: None,
            kkt_tol: None,
            theta_dim: 3,
            rho_dim: 3,
            psi_dim: 0,
            cycle_budget: Some(9),
            carrying_block: None,
        }
    }

    fn stalled_on_a_ray() -> CustomFamilyError {
        joint_newton_refusal(
            JointNewtonTerminalReason::StalledOnDescendingRay {
                residual: 1.0e-1,
                residual_tol: 1.0e-6,
                cycles: 9,
                ray: RayRestoration {
                    block: 1,
                    rho_indices: vec![2],
                    log_strength_ratio: 0.75,
                    likelihood_slope: -3.0,
                    penalty_slope: 1.4,
                    block_step_inf: 0.2,
                    direction: std::sync::Arc::from(vec![0.1, -0.2, 0.3]),
                },
            },
            false,
        )
    }

    fn ray_evidence(direction: Vec<f64>) -> JeffreysArmingEvidence {
        JeffreysArmingEvidence::DescendingRay {
            block: 1,
            log_strength_ratio: 0.75,
            likelihood_slope: -3.0,
            penalty_slope: 1.4,
            direction,
        }
    }

    fn null_hessian() -> CustomFamilyError {
        joint_newton_refusal(
            JointNewtonTerminalReason::NullPenalizedHessian {
                residual: 1.0e-1,
                residual_tol: 1.0e-6,
                nullity: 2,
            },
            false,
        )
    }

    fn budget_only() -> CustomFamilyError {
        joint_newton_refusal(JointNewtonTerminalReason::CycleBudget, false)
    }

    /// A whole-search refusal with its last refusal and its search record.
    fn search(
        last_refusal: Option<CustomFamilyError>,
        search_inner_refusal: Option<CustomFamilyError>,
    ) -> CustomFamilyError {
        CustomFamilyError::OuterSmoothingFailed {
            reason: "outer smoothing optimization failed".to_string(),
            last_refusal: last_refusal.map(Box::new),
            search_inner_refusal: search_inner_refusal.map(Box::new),
            outer_error: std::sync::Arc::new(crate::EstimationError::RemlOptimizationFailed(
                "outer smoothing optimization failed".to_string(),
            )),
        }
    }

    /// The refusal of the search's last evaluation wins: the search stepped
    /// away from the recorded one, which says nothing about where it ended
    /// (gam#2943). The record is read only when the last refusal proves
    /// nothing, since it is then the only evidence the fit has (gam#4566).
    #[test]
    fn the_last_evaluation_refusal_wins_and_the_search_record_is_the_fallback_2943_4566() {
        let ray = Some(ray_evidence(vec![0.1, -0.2, 0.3]));
        for (last_refusal, record, evidence) in [
            (Some(stalled_on_a_ray()), Some(null_hessian()), ray.clone()),
            (None, Some(stalled_on_a_ray()), ray.clone()),
            (Some(budget_only()), Some(stalled_on_a_ray()), ray.clone()),
            (Some(stalled_on_a_ray()), None, ray),
            (None, None, None),
        ] {
            assert_eq!(search(last_refusal, record).jeffreys_arming_evidence(), evidence);
        }
        assert_eq!(
            CustomFamilyError::fit_ended_without_certified_inner_mode(stalled_on_a_ray())
                .jeffreys_arming_evidence(),
            None,
            "a fit-ending refusal is minted above every arming consumer and never arms"
        );
    }

    #[test]
    fn jeffreys_arming_evidence_reads_each_certified_refusal_979() {
        // gam#4592: a stall whose accepted step still descends with no block's
        // penalty rising along it names the unpenalized ray, and arms on it; the
        // outer seed loop reads it as a ray no strength closes.
        let stalled_unpenalized = joint_newton_refusal(
            JointNewtonTerminalReason::StalledOnUnpenalizedRay {
                residual: 4.83e3,
                residual_tol: 4.83e-3,
                cycles: 47,
                likelihood_slope: -7.26e-3,
                penalty_slope: -5.82e-5,
                step_inf: 6.27e-2,
            },
            false,
        );
        assert_eq!(
            stalled_unpenalized.descending_ray_exit(),
            Some(crate::custom_family_error::DescendingRayExit::Unpenalized)
        );
        assert!(
            stalled_unpenalized
                .to_string()
                .contains("no penalty strength closes this ray"),
            "the refusal names the unpenalized ray: {stalled_unpenalized}"
        );
        let divergent = joint_newton_refusal(
            JointNewtonTerminalReason::NonFiniteInnerState {
                residual: f64::NAN,
                objective: 1.0,
                log_likelihood: f64::NEG_INFINITY,
            },
            false,
        );
        let saddle = joint_newton_refusal(JointNewtonTerminalReason::CycleBudget, true);
        let certified = [
            (stalled_on_a_ray(), ray_evidence(vec![0.1, -0.2, 0.3])),
            (
                stalled_unpenalized,
                JeffreysArmingEvidence::UnpenalizedStalledRay {
                    likelihood_slope: -7.26e-3,
                    penalty_slope: -5.82e-5,
                },
            ),
            (
                null_hessian(),
                JeffreysArmingEvidence::NullPenalizedHessian { nullity: 2 },
            ),
            (
                divergent,
                JeffreysArmingEvidence::DivergentInnerState {
                    residual_finite: false,
                    objective_finite: true,
                    log_likelihood_finite: false,
                },
            ),
            (
                saddle,
                JeffreysArmingEvidence::StrictSaddle {
                    stationarity_residual: 2.5e-2,
                },
            ),
        ];
        let separation = JeffreysArmingEvidence::PrefitLinearSeparation {
            column_indices: vec![0, 2],
            min_signed_margin: 0.125,
        };
        let mut saved = vec![separation];
        for (refusal, evidence) in certified {
            assert_eq!(refusal.jeffreys_arming_evidence(), Some(evidence.clone()), "{refusal}");
            saved.push(evidence);
        }
        // The evidence survives a saved model's JSON round trip.
        for evidence in saved {
            let wire = serde_json::to_string(&evidence).unwrap();
            let restored: JeffreysArmingEvidence = serde_json::from_str(&wire).unwrap();
            assert_eq!(restored, evidence);
        }

        // The prior changes the estimator, so an unfinished solve is not
        // evidence, whichever exit reported it.
        for unfinished in [
            joint_newton_refusal(
                JointNewtonTerminalReason::SlowGeometricRate {
                    rate_per_cycle: 0.9,
                    window_cycles: 4,
                    projected_cycles_to_tolerance: 120,
                    residual: 1.0e-1,
                    residual_tol: 1.0e-6,
                },
                false,
            ),
            joint_newton_refusal(
                JointNewtonTerminalReason::ResidualNotContracting {
                    rate_per_cycle: 1.2,
                    window_cycles: 4,
                    residual: 1.0e-1,
                    residual_tol: 1.0e-6,
                },
                false,
            ),
            budget_only(),
            CustomFamilyError::trial_point("no Laplace mode at this rho"),
        ] {
            assert_eq!(unfinished.jeffreys_arming_evidence(), None, "{unfinished}");
        }
    }

    /// The fit lifts the ray's direction where the refusal leaves it, through the
    /// last refusal of a whole search, and a refusal without a ray is unchanged.
    #[test]
    fn restating_a_descending_ray_reaches_through_a_whole_search_refusal() {
        let double = |ray: &mut RayRestoration| {
            ray.direction = ray.direction.iter().map(|value| 2.0 * value).collect();
        };
        let mut lifted = search(Some(stalled_on_a_ray()), None);
        lifted.restate_descending_ray(&double);
        assert_eq!(
            lifted.jeffreys_arming_evidence(),
            Some(ray_evidence(vec![0.2, -0.4, 0.6]))
        );
        let mut no_ray = budget_only();
        no_ray.restate_descending_ray(&double);
        assert_eq!(no_ray.jeffreys_arming_evidence(), None);
    }

    #[test]
    fn only_a_separation_certificate_switches_the_standard_estimator() {
        use crate::EstimationError;
        let column = EstimationError::PrefitPerfectSeparationDetected {
            column_index: 1,
            threshold: 0.5,
            positive_above_threshold: true,
        };
        let column_evidence = JeffreysArmingEvidence::PrefitColumnSeparation {
            column_index: 1,
            threshold: 0.5,
            positive_above_threshold: true,
        };
        assert_eq!(column.separation_arming_evidence(), Some(column_evidence.clone()));
        assert!(
            column_evidence.reason().contains("design column 1"),
            "{}",
            column_evidence.reason()
        );
        let linear = EstimationError::PrefitLinearSeparationDetected {
            min_signed_margin: 0.25,
            num_unpenalized_columns: 2,
            column_indices: vec![0, 1],
        };
        assert_eq!(
            linear.separation_arming_evidence(),
            Some(JeffreysArmingEvidence::PrefitLinearSeparation {
                column_indices: vec![0, 1],
                min_signed_margin: 0.25,
            })
        );
        // A fit that did not finish proves nothing about the likelihood.
        for unfinished in [
            EstimationError::RemlOptimizationFailed("railed rho".to_string()),
            EstimationError::PerfectSeparationDetected {
                iteration: 4,
                max_abs_eta: 40.0,
            },
            EstimationError::TrialPointRefused {
                reason: "cubature refused".to_string(),
            },
        ] {
            assert_eq!(unfinished.separation_arming_evidence(), None, "{unfinished}");
        }
        // A custom-family whole-search refusal is read through to its outer error.
        let wrapped = EstimationError::CustomFamily(CustomFamilyError::OuterSmoothingFailed {
            reason: "outer smoothing optimization failed".to_string(),
            last_refusal: None,
            search_inner_refusal: None,
            outer_error: std::sync::Arc::new(column),
        });
        assert_eq!(wrapped.separation_arming_evidence(), Some(column_evidence));
    }
}
