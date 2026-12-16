//! The [`WorkingModel`] trait, candidate-screen results, the accepted-state
//! cache key, and the caller-owned derivative buffers of a working state.

use super::*;

pub trait WorkingModel {
    fn update(&mut self, beta: &Coefficients) -> Result<WorkingState, EstimationError>;

    fn update_with_curvature(
        &mut self,
        beta: &Coefficients,
        _: HessianCurvatureKind,
    ) -> Result<WorkingState, EstimationError> {
        self.update(beta)
    }

    fn update_candidate(
        &mut self,
        beta: &Coefficients,
        curvature: HessianCurvatureKind,
    ) -> Result<WorkingState, EstimationError> {
        self.update_with_curvature(beta, curvature)
    }

    fn screen_candidate(
        &mut self,
        beta: &Coefficients,
        arr: &Array1<f64>,
        current_eta: &LinearPredictor,
        curvature: HessianCurvatureKind,
    ) -> Result<CandidateEvaluation, EstimationError> {
        assert!(arr.iter().all(|v| !v.is_nan()));
        // A screen is defined relative to the accepted linear predictor it
        // steps away from. This default impl re-runs a full update rather than
        // stepping η itself, so it would otherwise be the one path that accepts
        // a corrupt base η silently; refuse it here instead.
        if !current_eta.as_ref().iter().all(|v| v.is_finite()) {
            crate::bail_invalid_estim!(
                "PIRLS candidate screen requires a finite current linear predictor"
            );
        }
        self.update_candidate(beta, curvature)
            .map(CandidateEvaluation::Full)
    }

    fn supports_observed_information_curvature(&self) -> bool {
        false
    }

    /// Solve the unconstrained LM system in the model's native numerical
    /// representation.  Generic working models own only an assembled Hessian;
    /// concrete models that retain a better-conditioned square root can
    /// override this atom without changing constraints or trust-region logic.
    fn solve_unconstrained_direction(
        &mut self,
        beta: &Coefficients,
        state: &WorkingState,
        loop_lambda: f64,
        lm_d2: &Array1<f64>,
        regularized_hessian: &Array2<f64>,
        direction_out: &mut Array1<f64>,
    ) -> Result<(), EstimationError> {
        if beta.as_ref().len() != state.gradient.len() {
            crate::bail_invalid_estim!(
                "PIRLS coefficient length {} does not match gradient length {}",
                beta.as_ref().len(),
                state.gradient.len()
            );
        }
        if !(loop_lambda.is_finite() && loop_lambda >= 0.0) {
            crate::bail_invalid_estim!(
                "PIRLS LM damping must be finite and nonnegative, got {loop_lambda}"
            );
        }
        if lm_d2.len() != state.gradient.len() {
            crate::bail_invalid_estim!(
                "PIRLS LM diagonal length {} does not match gradient length {}",
                lm_d2.len(),
                state.gradient.len()
            );
        }
        let curvature = objective_curvature_for_direction(
            regularized_hessian,
            self.objective_hessian_matrix_correction(),
        )?;
        solve_newton_direction_dense(curvature.as_ref(), &state.gradient, direction_out)?;
        Ok(())
    }

    /// Return an exact squared Newton decrement for the supplied coefficient
    /// state when the model owns a numerically stronger representation than
    /// the assembled coefficient-space gradient/Hessian.
    ///
    /// The certificate must describe `beta` and `state` themselves.  A
    /// decrement computed while solving a previous LM step cannot be reused
    /// after that step has changed the coefficients.
    fn exact_unconstrained_decrement_sq(
        &mut self,
        beta: &Coefficients,
        state: &WorkingState,
    ) -> Result<Option<f64>, EstimationError> {
        if beta.as_ref().len() != state.gradient.len() {
            crate::bail_invalid_estim!(
                "PIRLS coefficient length {} does not match gradient length {}",
                beta.as_ref().len(),
                state.gradient.len()
            );
        }
        Ok(None)
    }

    /// Add the model-specific curvature term omitted from `WorkingState`'s
    /// assembled statistical/penalty Hessian when evaluating the bare
    /// objective quadratic `dᵀ H d`.
    ///
    /// Most models store the complete objective Hessian and return zero.  Firth
    /// keeps `HΦ` beside its cancellation-safe root operands because the outer
    /// Laplace layer also consumes `H₀` and `HΦ` separately; its correction is
    /// therefore `-dᵀHΦd`.
    fn objective_hessian_quadratic_correction(
        &self,
        direction: &Array1<f64>,
    ) -> Result<f64, EstimationError> {
        assert!(array_is_finite(direction));
        Ok(0.0)
    }

    /// The same omitted curvature term as a MATRIX, so the linear system the
    /// direction solves can describe the same objective the quadratic model
    /// scores (#2273).
    ///
    /// `objective_hessian_quadratic_correction` corrects `dᵀHd`; this atom
    /// corrects `H` itself. A model that returns `Some(HΦ)` from one must return
    /// the matrix behind it here, or the step direction and the merit test are
    /// built from two different curvatures — which is not a Newton step for
    /// either objective, and converges linearly at best.
    ///
    /// Sign convention, fixed here so it cannot drift: the returned matrix is
    /// SUBTRACTED from the assembled Hessian, matching the `-dᵀHΦd` sign of the
    /// quadratic correction. PIRLS minimizes `-ℓ - Φ + ½βᵀSβ`, whose curvature
    /// is `XᵀWX + S - HΦ`.
    fn objective_hessian_matrix_correction(&self) -> Option<&Array2<f64>> {
        None
    }

    /// Dispersion factor `k` the inner working weight carries but the reported
    /// deviance (`state.deviance` / `CandidateScreen::deviance`) does not, so the
    /// LM gain-ratio / stall-detection objective must be
    /// `½(k·deviance + penalty)`
    /// to stay consistent with the `k`-scaled gradient and Hessian the step is
    /// built from. `1.0` for families whose weight carries no such factor (the
    /// solver objective is already self-consistent there). See
    /// `curvature::penalized_objective_deviance_scale` and issue #2128.
    fn penalized_deviance_scale(&self) -> Result<f64, EstimationError> {
        Ok(1.0)
    }
}

/// Result of a cheap LM-candidate screen: penalized objective + arithmetic
/// finiteness, without the gradient/Hessian needed for an accepted step.
#[derive(Debug, Clone)]
pub struct CandidateScreen {
    pub deviance: f64,
    pub penalty_term: f64,
    pub arithmetic_finite: bool,
}

/// Outcome of `WorkingModel::screen_candidate`: either a cheap screen result
/// (LM loop must upgrade with `update_with_curvature` on acceptance) or the
/// full state when screening was not applicable.
pub enum CandidateEvaluation {
    Screen(CandidateScreen),
    Full(WorkingState),
}

impl CandidateEvaluation {
    /// The penalized objective `½(dev_scale·deviance + penalty)` (minus the Firth
    /// Jeffreys term when active). `dev_scale` is the family dispersion factor
    /// `k` (see `WorkingModel::penalized_deviance_scale`): the trial's deviance
    /// must be scaled by the SAME `k` the accepted state's is, so the LM
    /// gain-ratio compares like with like (issue #2128).
    #[inline]
    pub(crate) fn penalized_objective(&self, firth_bias_reduction: bool, dev_scale: f64) -> f64 {
        match self {
            Self::Screen(s) => 0.5 * (dev_scale * s.deviance + s.penalty_term),
            Self::Full(state) => {
                let mut value = 0.5 * (dev_scale * state.deviance + state.penalty_term);
                if firth_bias_reduction && let Some(j) = state.jeffreys_logdet() {
                    value -= j;
                }
                value
            }
        }
    }

    #[inline]
    pub(crate) fn arithmetic_finite(&self) -> bool {
        match self {
            Self::Screen(s) => s.arithmetic_finite,
            Self::Full(state) => state.gradient.iter().all(|g| g.is_finite()),
        }
    }

    #[inline]
    pub(crate) fn into_full(self) -> Option<WorkingState> {
        match self {
            Self::Full(state) => Some(state),
            Self::Screen(_) => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PirlsAcceptedStateCacheKey {
    curvature: HessianCurvatureKind,
    firth_active: bool,
    beta_bits: Vec<u64>,
}

impl PirlsAcceptedStateCacheKey {
    pub(crate) fn requested(
        beta: &Coefficients,
        curvature: HessianCurvatureKind,
        options: &WorkingModelPirlsOptions,
    ) -> Self {
        Self::new(beta, curvature, options.firth_bias_reduction)
    }

    pub(crate) fn accepted(beta: &Coefficients, state: &WorkingState) -> Self {
        Self::new(
            beta,
            state.hessian_curvature,
            matches!(state.firth, FirthDiagnostics::Active { .. }),
        )
    }

    pub(crate) fn new(
        beta: &Coefficients,
        curvature: HessianCurvatureKind,
        firth_active: bool,
    ) -> Self {
        Self {
            curvature,
            firth_active,
            beta_bits: beta.as_ref().iter().map(|value| value.to_bits()).collect(),
        }
    }
}

pub(crate) struct WorkingDerivativeBuffersMut<'a> {
    pub(crate) c: &'a mut Array1<f64>,
    pub(crate) d: &'a mut Array1<f64>,
    pub(crate) dmu_deta: &'a mut Array1<f64>,
    pub(crate) d2mu_deta2: &'a mut Array1<f64>,
    pub(crate) d3mu_deta3: &'a mut Array1<f64>,
}
